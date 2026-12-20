# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Nemotron Shortcut multi-token prediction (MTP) draft model for EAGLE / NEXTN.

One repeated layer serves every speculative step (``mtp_use_repeated_layer``):
the previous step's final-normed hidden state and the next token's embedding
are RMS-normed, concatenated and projected, run through one attention then
latent-MoE block on a plain residual, then final-normed. That
output both feeds the target's lm_head and is the next step's hidden state.
The draft's attention uses the checkpoint's Sparse-MQA indexer on Mistral 5
and falls back to dense attention on models without an MTP indexer.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutMoEAttentionLayer,
    load_nemotron_shortcut_weight,
    nemotron_shortcut_expert_params_mapping,
    warn_unloaded_params,
)

logger = logging.getLogger(__name__)

# Checkpoint prefix of the one repeated MTP layer.
_MTP_PREFIX = "model.language_model.mtp.layers.0."


class _Fp8ShadowLMHeadMethod:
    """Per-tensor FP8 weight × dynamic per-tensor FP8 activation draft lm_head.

    Uses scalar scales ``(1,)`` so ``torch._scaled_mm`` dispatches to the
    bandwidth-optimal cuBLASLt kernel instead of the slower ``ovscale``
    per-channel epilogue (~70-126 us faster per draft step on H200).
    """

    def apply(
        self,
        layer: Fp8ShadowLMHead,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if x_2d.shape[0] == 0:
            return x.new_empty(
                (*x.shape[:-1], layer.w_fp8.shape[0]), dtype=torch.float32
            )
        x_q, x_s = scaled_fp8_quant(x_2d)
        out = torch._scaled_mm(
            x_q,
            layer.w_fp8_t,
            scale_a=x_s.view(1),
            scale_b=layer.w_scale_scalar,
            out_dtype=torch.float32,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


class Fp8ShadowLMHead(nn.Module):
    """Draft-only FP8 shadow copy of this rank's BF16 lm_head shard.

    Target verify keeps the untouched BF16 ``lm_head``; exact Leviathan
    rejection sampling guarantees zero target distribution bias for any
    draft proposal ``q``.
    """

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self._src = [src]  # unregistered ref so state_dict never duplicates target
        for attr in (
            "num_embeddings_per_partition",
            "shard_indices",
            "org_vocab_size",
            "vocab_start_index",
            "vocab_end_index",
            "padding_size",
            "tp_group",
            "tp_size",
            "tp_rank",
        ):
            if hasattr(src, attr):
                setattr(self, attr, getattr(src, attr))
        w = src.weight
        v_loc, hidden = w.shape
        dev = w.device
        self.register_buffer(
            "w_fp8",
            torch.empty((v_loc, hidden), dtype=torch.float8_e4m3fn, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "w_scale_scalar",
            torch.ones((1,), dtype=torch.float32, device=dev),
            persistent=False,
        )
        # Keep `.weight` so LogitsProcessor.should_apply_lm_head_quant_method
        # routes directly to `quant_method.apply` (zero LogitsProcessor changes).
        self.weight = self.w_fp8
        self.w_fp8_t = self.w_fp8.t()
        self.quant_method = _Fp8ShadowLMHeadMethod()
        self.requantize()

    @torch.no_grad()
    def requantize(self, chunk: int = 8192) -> None:
        """In-place per-tensor FP8 quantization (CUDA-graph pointer safe)."""
        w = self._src[0].weight
        fmax = float(torch.finfo(torch.float8_e4m3fn).max)
        amax = 0.0
        for i in range(0, w.shape[0], chunk):
            amax = max(amax, float(w[i : i + chunk].abs().amax().item()))
        s = max(amax / fmax, 1e-12)
        self.w_scale_scalar.fill_(s)
        inv_s = 1.0 / s
        for i in range(0, w.shape[0], chunk):
            wc = w[i : i + chunk].float()
            self.w_fp8[i : i + chunk].copy_(
                (wc * inv_s).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            )


def maybe_build_fp8_shadow_lm_head(
    target_lm_head: nn.Module,
    existing: Optional[nn.Module] = None,
) -> Optional[Fp8ShadowLMHead]:
    """Create or refresh a draft-only FP8 shadow copy of a BF16 target lm_head."""
    if (
        not envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.get()
        or batch_invariant_or_deterministic()
    ):
        # Per-tensor dynamic activation quantization couples scales across requests
        # in a batch, which would violate batch invariance in deterministic mode.
        return None
    if (
        existing is not None
        and isinstance(existing, Fp8ShadowLMHead)
        and existing._src[0] is target_lm_head
    ):
        existing.requantize()
        return existing
    if (
        hasattr(target_lm_head, "weight")
        and target_lm_head.weight.is_cuda
        and target_lm_head.weight.dtype == torch.bfloat16
        and target_lm_head.weight.ndim == 2
        and target_lm_head.weight.shape[0] % 16 == 0
        and target_lm_head.weight.shape[1] % 16 == 0
        and torch.cuda.get_device_capability(target_lm_head.weight.device)[0] >= 9
    ):
        shadow = Fp8ShadowLMHead(target_lm_head)
        try:
            dev = target_lm_head.weight.device
            probe_x = torch.zeros(
                (1, target_lm_head.weight.shape[1]),
                dtype=torch.bfloat16,
                device=dev,
            )
            shadow.quant_method.apply(shadow, probe_x)
            logger.info_once(
                "Enabled draft-only Fp8ShadowLMHead (shape=%s, out_dtype=fp32).",
                tuple(target_lm_head.weight.shape),
            )
            return shadow
        except Exception as exc:
            logger.warning(
                "Fp8ShadowLMHead probe failed; falling back to BF16 draft lm_head: %s",
                exc,
            )
    return None


class NemotronShortcutMTPLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        shortcut: bool = False,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.enorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("eh_proj", prefix),
        )
        # The draft worker's KV pool holds this one attention layer as layer 0.
        self.block = NemotronShortcutMoEAttentionLayer(
            config, 0, quant_config, add_prefix("block", prefix), shortcut=shortcut
        )
        self.final_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if input_embeds.shape[0] > 0:
            x, _ = self.eh_proj(
                torch.cat((self.enorm(input_embeds), self.hnorm(hidden_states)), dim=-1)
            )
        else:
            x = input_embeds
        # An idle attention-DP rank still runs the block to join the MoE token gather.
        x = self.block(x, forward_batch)
        return self.final_layernorm(x)


class NemotronShortcutForCausalLMMTP(nn.Module):
    # Matches the checkpoint's per-projection quantization ignore entries.
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.image_token_id = config.image_token_id
        self.embed_tokens = VocabParallelEmbedding(
            text_config.vocab_size,
            text_config.hidden_size,
            # Must match the target's layout: set_embed_and_head shares its weight.
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("model.language_model.embed_tokens", prefix),
        )
        self.mtp = NemotronShortcutMTPLayer(
            text_config, quant_config, prefix=add_prefix(_MTP_PREFIX[:-1], prefix)
        )
        # Adopted from the target in set_lm_head_from_target: the head is FP8
        # with per-tensor scales, so sharing only its weight would drop them.
        self.lm_head: Optional[nn.Module] = None
        self.draft_lm_head: Optional[nn.Module] = None
        from sglang.srt.configs.mistral_large_5 import is_mistral_large_5_text_config

        self._is_mistral_large_5 = is_mistral_large_5_text_config(text_config)
        self.logits_processor = LogitsProcessor(text_config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.lm_head is None:
            raise RuntimeError(
                "Nemotron Shortcut MTP needs the target's lm_head (EAGLE v2)."
            )
        if input_embeds is None:
            # Training embeds the image token at image positions; SGLang fills
            # them with per-image pad ids past the vocabulary.
            input_ids = torch.where(
                input_ids >= self.text_config.vocab_size,
                self.image_token_id,
                input_ids,
            )
            input_embeds = self.embed_tokens(input_ids)
        hidden_states = self.mtp(
            input_embeds, forward_batch.spec_info.hidden_states, forward_batch
        )
        head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
        return self.logits_processor(input_ids, hidden_states, head, forward_batch)

    def get_embed_and_head(self):
        return self.embed_tokens.weight, None

    def set_embed_and_head(self, embed, head):
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        torch.cuda.empty_cache()

    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:
        self.lm_head = target_lm_head
        self.draft_lm_head = (
            maybe_build_fp8_shadow_lm_head(target_lm_head, existing=self.draft_lm_head)
            if self._is_mistral_large_5
            else None
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expert_params_mapping = nemotron_shortcut_expert_params_mapping(
            self.text_config.n_routed_experts
        )
        params_dict = {
            name: param
            for name, param in self.named_parameters()
            # Shared with the target in set_embed_and_head.
            if not name.startswith("embed_tokens.")
        }
        loaded: set[str] = set()
        for name, loaded_weight in weights:
            # The draft attention is dense: the MTP indexer is not served. NVFP4
            # KV-cache global scales: an FP8 KV cache runs at scale 1.
            if (
                not name.startswith(_MTP_PREFIX)
                or ".indexer." in name
                or name.endswith((".k_scale", ".v_scale"))
            ):
                continue
            load_nemotron_shortcut_weight(
                params_dict,
                "mtp." + name.removeprefix(_MTP_PREFIX),
                loaded_weight,
                loaded,
                expert_params_mapping,
            )
        warn_unloaded_params(params_dict, loaded)


EntryClass = [NemotronShortcutForCausalLMMTP]
