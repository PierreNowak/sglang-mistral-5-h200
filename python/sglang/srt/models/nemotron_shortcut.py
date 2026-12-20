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
"""Nemotron Shortcut: the GDP / SDSA hybrid text stack and the Pixtral vision tower.

Tensor parallel shards GDP and attention by head and the experts by intermediate
size, or by expert under --ep-size; the SDSA indexer, the MoE router and latent
projections are replicated. Under attention DP, GDP, attention and the dense MLPs
shard over the attention-TP group, and the MoE gathers every DP rank's tokens.
"""

from __future__ import annotations

import functools
import logging
from array import array
from collections.abc import Iterable
from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.configs.mistral_large_5 import is_mistral_large_5_text_config
from sglang.srt.configs.nemotron_shortcut import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    gdp_conv_dim,
    gdp_key_dim,
    gdp_value_dim,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    can_use_dp_reduce_scatter,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_global_dp_buffer,
    get_global_dp_buffer_len,
    get_local_dp_buffer,
    is_dp_attention_enabled,
    world_dp_gather_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer
from sglang.srt.models.nemotron_shortcut_vision import (
    NemotronShortcutMultiModalProjector,
    nemotron_shortcut_image_features,
)
from sglang.srt.models.pixtral import PixtralHFVisionModel
from sglang.srt.runtime_context import get_forward, get_parallel, get_platform

logger = logging.getLogger(__name__)

_AR_WIDE_RESIDUAL_MAX_TOKENS = 384


def _sm90_fusion_enabled(env_var, *, config: Optional[PretrainedConfig] = None) -> bool:
    """Whether an SM90-only Mistral 5 optimization is active (computed in ``__init__``)."""
    if config is not None and not is_mistral_large_5_text_config(config):
        return False
    return (
        bool(get_platform().is_sm90)
        and env_var.get()
        and not batch_invariant_or_deterministic()
    )


def _tiny_latent_gemm_max_tokens(n: int, k: int) -> int:
    """Max token count where ``tiny_gemm_bf16`` beats cuBLAS for replicated
    BF16 latent projections on Hopper (SM90); 0 on other architectures or
    unsupported shapes."""
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

    cuda = current_arch().cuda
    if cuda is None or cuda.sm_version != 90 or not can_use_tiny_gemm(n, k):
        return 0
    kn = k * n
    if kn <= 13_000_000:
        return 32
    return 16


_COMM_ALT_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_comm_alt_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _COMM_ALT_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _COMM_ALT_STREAMS[idx] = stream
    return stream


def _replicated_bf16_max_tokens(
    linear: ReplicatedLinear, *, config: Optional[PretrainedConfig] = None
) -> int:
    """Precompute the ``tiny_gemm_bf16`` token cap for a replicated BF16 linear
    once in ``__init__``; returns 0 when ineligible."""
    if (
        not _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=config)
        or not isinstance(linear, ReplicatedLinear)
        or not isinstance(linear.quant_method, UnquantizedLinearMethod)
        or linear.bias is not None
        or linear.weight.dtype != torch.bfloat16
    ):
        return 0
    return _tiny_latent_gemm_max_tokens(*linear.weight.shape)


def _replicated_bf16_linear(
    linear: ReplicatedLinear,
    x: torch.Tensor,
    *,
    max_tokens: Optional[int] = None,
) -> torch.Tensor:
    """Run a ``ReplicatedLinear`` via ``tiny_gemm_bf16`` for small-M BF16
    batches when enabled and non-deterministic, else standard linear."""
    cap = _replicated_bf16_max_tokens(linear) if max_tokens is None else max_tokens
    if cap > 0 and x.is_cuda and x.dtype == torch.bfloat16 and 0 < x.shape[0] <= cap:
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        return tiny_gemm_bf16(x.contiguous(), linear.weight)
    out, _ = linear(x)
    return out


def _tp_bf16_linear_max_tokens(
    linear: nn.Module,
    *,
    config: PretrainedConfig,
    max_tokens_cap: int,
) -> int:
    """Precompute small-M ``tiny_gemm_bf16`` token cap for a TP-sharded BF16
    Mistral 5 trunk linear on SM90; 0 when ineligible."""
    if (
        max_tokens_cap <= 0
        or not _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=config)
        or not isinstance(linear.quant_method, UnquantizedLinearMethod)
        or linear.bias is not None
        or linear.weight.dtype != torch.bfloat16
    ):
        return 0
    from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

    n, k = linear.weight.shape
    return max_tokens_cap if can_use_tiny_gemm(n, k) else 0


def clamped_relu2(
    x: torch.Tensor,
    clamp_value: float,
    *,
    use_triton: Optional[bool] = None,
) -> torch.Tensor:
    """Soft-clamped squared ReLU, relu(c * tanh(x / c))^2, with the soft clamp
    taken in FP32 as in the reference."""
    if x.is_cuda and (
        use_triton
        if use_triton is not None
        else _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST)
    ):
        from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2_triton

        return clamped_relu2_triton(x, clamp_value)
    x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    # Explicit width: an idle attention-DP rank passes zero rows.
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


class NemotronShortcutWideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; the shortcut-MoE routed read and
    the final readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        # Branches run in the model dtype also when the streams are FP32.
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer(
            "_read_factors",
            torch.empty(self.num_streams, dtype=torch.float32),
            persistent=False,
        )

    def finalize(self) -> None:
        with torch.no_grad():
            self._read_factors.copy_(torch.sigmoid(self.logit.detach()).float())

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)


class NemotronShortcutWideResidualConnection(nn.Module):
    """Branch read with its own coefficients; write Y_k = gamma_k X_k + 2 sigmoid(w_k) U."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()
        self.register_buffer(
            "_read_factors", torch.empty(shape, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_write_scale", torch.empty(shape, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_retention", torch.empty(shape, dtype=torch.float32), persistent=False
        )

    def finalize(self) -> None:
        with torch.no_grad():
            self._read_factors.copy_(torch.sigmoid(self.read_logit.detach()).float())
            self._write_scale.copy_(
                (2.0 * torch.sigmoid(self.write_logit.detach())).float()
            )
            self._retention.copy_(
                (
                    1.0
                    - self.max_forget * torch.sigmoid(-self.retention_logit.detach())
                ).float()
            )

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.read_logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = (2.0 * torch.sigmoid(self.write_logit)).to(streams.dtype)
        retention = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit)
        split = split * retention.to(streams.dtype).view(1, -1, 1)
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


def finalize_wide_residual(model: nn.Module) -> None:
    """Refresh precomputed WideResidual coefficients, packed indexer weights, and fused MoE RS weights after weight load."""
    from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer

    for module in model.modules():
        if isinstance(
            module,
            (
                NemotronShortcutWideResidualRead,
                NemotronShortcutWideResidualConnection,
                MistralLarge5Indexer,
                NemotronShortcutMoE,
                NemotronShortcutGDPMixer,
            ),
        ) and hasattr(module, "finalize"):
            module.finalize()
    for module in model.modules():
        if isinstance(module, NemotronShortcutTextModel):
            module.finalize_wide_residual_reads()


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


def _sp_a2a_full_k_linear(
    x: torch.Tensor,
    full_weight: torch.Tensor,
    *,
    group,
) -> torch.Tensor:
    """Input-side All-to-All + full-K BF16 GEMM for SP prefill RowParallelLinear.

    When ``K_local < H / 2`` (e.g. Flash GDP ``out_proj``: ``K_local=640`` vs
    ``H=5632``), exchanging ``[T, K_local]`` via ``all_to_all_single`` moves
    ``H / K_local`` (8.8x) fewer bytes than an output ``reduce_scatter`` on
    ``[T, H]``, while running the exact same FLOPs with full-K FP32 accumulation.
    Matches ``reduce_scatter_token_rows`` padding when ``T % world_size != 0``.
    """
    world_size = int(group.world_size)
    t_rows, k_local = x.shape
    if k_local * world_size != full_weight.shape[1]:
        raise ValueError(
            f"SP A2A K mismatch: k_local ({k_local}) * world_size ({world_size}) "
            f"!= full_weight.shape[1] ({full_weight.shape[1]})"
        )
    rem = t_rows % world_size
    if rem != 0:
        x_in = F.pad(x, (0, 0, 0, world_size - rem)).contiguous()
        padded_rows = t_rows + (world_size - rem)
    else:
        x_in = x.contiguous()
        padded_rows = t_rows
    t_local = padded_rows // world_size
    recv = x_in.new_empty((world_size, t_local, k_local))
    pynccl = getattr(group, "pynccl_comm", None)
    if pynccl is not None and not getattr(pynccl, "disabled", False):
        pynccl.all_to_all_single(recv.view(-1), x_in.view(-1))
    else:
        pg = group.device_group if hasattr(group, "device_group") else group
        dist.all_to_all_single(recv.view(-1), x_in.view(-1), group=pg)
    x_full = recv.permute(1, 0, 2).contiguous().view(t_local, world_size * k_local)
    return F.linear(x_full, full_weight)


_SP_A2A_WARMED_GROUPS: set[int] = set()


def _can_symm_mem_sp_linear(
    linear: nn.Module,
    tp_group,
    total_rows: Optional[int],
    *,
    min_rows: int = 1024,
    min_k: int = 0,
) -> bool:
    if (
        tp_group is None
        or tp_group.world_size <= 1
        or total_rows is None
        or total_rows < min_rows
        or batch_invariant_or_deterministic()
        or torch.compiler.is_compiling()
    ):
        return False
    from sglang.srt.layers.layernorm_sp import _HAS_TORCH_SYMM_MEM_FUSED

    return (
        _HAS_TORCH_SYMM_MEM_FUSED
        and getattr(linear, "bias", None) is None
        and isinstance(getattr(linear, "quant_method", None), UnquantizedLinearMethod)
        and linear.weight.is_cuda
        and linear.weight.dtype == torch.bfloat16
        and linear.weight.shape[1] >= min_k
    )


def _symm_mem_sp_ag_matmul(
    linear: nn.Module,
    x_shard: torch.Tensor,
    *,
    total_rows: int,
    tp_group,
    return_a: bool = False,
) -> tuple[Optional[torch.Tensor], torch.Tensor]:
    ag_x, mm_outs = torch.ops.symm_mem.fused_all_gather_matmul(
        x_shard.contiguous(),
        [linear.weight.t()],
        gather_dim=0,
        group_name=tp_group.device_group.group_name,
        return_A=return_a,
    )
    out = mm_outs[0][:total_rows]
    return (ag_x[:total_rows] if return_a else None), out


def _symm_mem_sp_matmul_rs(
    linear: nn.Module,
    x: torch.Tensor,
    *,
    tp_group,
) -> torch.Tensor:
    tp_size = tp_group.world_size
    num_tokens = x.shape[0]
    padded = ((num_tokens + tp_size - 1) // tp_size) * tp_size
    if padded != num_tokens:
        x = F.pad(x, (0, 0, 0, padded - num_tokens))
    return torch.ops.symm_mem.fused_matmul_reduce_scatter(
        x.contiguous(),
        linear.weight.t(),
        "sum",
        scatter_dim=0,
        group_name=tp_group.device_group.group_name,
    )


class NemotronShortcutMLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self._use_triton_clamped_relu2 = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_DIST, config=config
        )
        self.up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=intermediate_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            use_dp_attention_reduce=(
                parallel_group == "attn_tp" and is_dp_attention_enabled()
            ),
            prefix=add_prefix("down_proj", prefix),
        )
        up_kn = self.up_proj.weight.shape[0] * self.up_proj.weight.shape[1]
        up_cap = 32 if up_kn <= 6_000_000 else (16 if up_kn <= 11_000_000 else 0)
        self._tiny_up_max_tokens = _tp_bf16_linear_max_tokens(
            self.up_proj, config=config, max_tokens_cap=up_cap
        )
        down_kn = self.down_proj.weight.shape[0] * self.down_proj.weight.shape[1]
        down_cap = 8 if down_kn <= 11_000_000 else 0
        self._tiny_down_max_tokens = _tp_bf16_linear_max_tokens(
            self.down_proj, config=config, max_tokens_cap=down_cap
        )
        parallel = get_parallel()
        self._down_tp_size = (
            parallel.attn_tp_size if parallel_group == "attn_tp" else parallel.tp_size
        )

    def forward_hidden(
        self,
        x: torch.Tensor,
        *,
        sp_ag_group=None,
        sp_total_rows: Optional[int] = None,
    ) -> torch.Tensor:
        if sp_ag_group is not None:
            if _can_symm_mem_sp_linear(self.up_proj, sp_ag_group, sp_total_rows):
                _, x = _symm_mem_sp_ag_matmul(
                    self.up_proj,
                    x,
                    total_rows=sp_total_rows,
                    tp_group=sp_ag_group,
                    return_a=False,
                )
            else:
                from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                x = all_gather_token_rows(
                    x, total_rows=sp_total_rows, group=sp_ag_group
                )
                x, _ = self.up_proj(x)
        elif (
            self._tiny_up_max_tokens > 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= self._tiny_up_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            x = tiny_gemm_bf16(x.contiguous(), self.up_proj.weight)
        else:
            x, _ = self.up_proj(x)
        return clamped_relu2(
            x, self.clamp_value, use_triton=self._use_triton_clamped_relu2
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        skip_all_reduce: bool = False,
        sp_ag_group=None,
        sp_rs_group=None,
        sp_total_rows: Optional[int] = None,
    ) -> torch.Tensor:
        h = self.forward_hidden(x, sp_ag_group=sp_ag_group, sp_total_rows=sp_total_rows)
        if sp_rs_group is not None:
            if _can_symm_mem_sp_linear(
                self.down_proj, sp_rs_group, h.shape[0], min_rows=5120, min_k=1536
            ):
                return _symm_mem_sp_matmul_rs(self.down_proj, h, tp_group=sp_rs_group)
            from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows

            out, _ = self.down_proj(h, skip_all_reduce=True)
            return reduce_scatter_token_rows(out, group=sp_rs_group)
        if (
            (skip_all_reduce or self._down_tp_size == 1)
            and self._tiny_down_max_tokens > 0
            and h.is_cuda
            and h.dtype == torch.bfloat16
            and 0 < h.shape[0] <= self._tiny_down_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            return tiny_gemm_bf16(h.contiguous(), self.down_proj.weight)
        out, _ = self.down_proj(h, skip_all_reduce=skip_all_reduce)
        return out


class _Conv1dWeight(nn.Module):
    """Holds the depthwise conv weight under the checkpoint's `conv1d.weight` name."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


class NemotronShortcutGDPMixer(nn.Module):
    _is_mistral_large_5: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self._is_mistral_large_5 = is_mistral_large_5_text_config(config)
        n = config.gdp_num_householder
        tp_size = get_parallel().attn_tp_size
        # This rank's heads; every per-head block of in_proj and conv1d is
        # sharded on its own (gdp_in_proj_blocks).
        self.num_heads = config.gdp_num_heads // tp_size
        self.value_dim = gdp_value_dim(config) // tp_size
        self.conv_dim = gdp_conv_dim(config) // tp_size
        self.g_clamp_value = config.gdp_g_clamp_value
        self._use_fused_in_proj_split = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_GDP, config=config
        )
        # in_proj rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=sum(rows for rows, _ in gdp_in_proj_blocks(config)),
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("in_proj", prefix),
        )
        self.conv1d = _Conv1dWeight(self.conv_dim, config.gdp_conv_kernel)
        # FP32 so FlashInfer's decode kernel reads them in place.
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.out_proj = RowParallelLinear(
            input_size=gdp_value_dim(config),
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("out_proj", prefix),
        )
        out_kn = self.out_proj.weight.shape[0] * self.out_proj.weight.shape[1]
        self._tiny_out_max_tokens = _tp_bf16_linear_max_tokens(
            self.out_proj,
            config=config,
            max_tokens_cap=16 if out_kn <= 5_000_000 else 0,
        )
        self._out_tp_size = tp_size
        self._out_proj_full_weight: torch.Tensor | None = None
        self._out_proj_tp_group = None
        self._out_proj_a2a_min_rows = 2048
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(self.conv_dim, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )
        self.attn.g_clamp_value = self.g_clamp_value

    def finalize(self) -> None:
        """Assemble full-K BF16 weight for input-side SP All-to-All on narrow out_proj."""
        opt_dist = getattr(envs, "SGLANG_MISTRAL5_OPT_DIST", None)
        if (
            not self._is_mistral_large_5
            or not get_platform().is_sm90
            or opt_dist is None
            or not opt_dist.get()
            or not envs.SGLANG_MISTRAL5_OPT_GDP.get()
            or self._out_tp_size <= 1
            or is_dp_attention_enabled()
            or batch_invariant_or_deterministic()
            or not isinstance(self.out_proj, RowParallelLinear)
            or getattr(self.out_proj, "bias", None) is not None
        ):
            self._out_proj_full_weight = None
            self._out_proj_tp_group = None
            return
        w = getattr(self.out_proj, "weight", None)
        if (
            w is None
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or w.ndim != 2
            or w.shape[1] * 2 >= w.shape[0]
        ):
            self._out_proj_full_weight = None
            self._out_proj_tp_group = None
            return

        tp_group = get_parallel().attn_tp_group
        world_size = int(tp_group.world_size)
        if world_size <= 1:
            self._out_proj_full_weight = None
            self._out_proj_tp_group = None
            return
        h_dim, k_local = w.shape
        gathered = w.new_empty((world_size, h_dim, k_local))
        w_c = w.detach().contiguous()
        if hasattr(tp_group, "all_gather_into_tensor"):
            tp_group.all_gather_into_tensor(gathered.view(-1), w_c.view(-1))
        else:
            dist.all_gather_into_tensor(
                gathered.view(-1), w_c.view(-1), group=tp_group.device_group
            )
        assembled = (
            gathered.permute(1, 0, 2).contiguous().view(h_dim, world_size * k_local)
        )
        if (
            self._out_proj_full_weight is not None
            and self._out_proj_full_weight.shape == assembled.shape
            and self._out_proj_full_weight.dtype == assembled.dtype
            and self._out_proj_full_weight.device == assembled.device
        ):
            self._out_proj_full_weight.copy_(assembled)
        else:
            self._out_proj_full_weight = assembled
        self._out_proj_tp_group = tp_group
        # Warm the active A2A communicator (pynccl if enabled, else torch.distributed)
        # once per process group before first SP prefill.
        pynccl = getattr(tp_group, "pynccl_comm", None)
        if pynccl is not None and not getattr(pynccl, "disabled", False):
            pg_key = id(pynccl)
            if pg_key not in _SP_A2A_WARMED_GROUPS:
                dummy_in = w.new_zeros((world_size,))
                dummy_out = w.new_empty((world_size,))
                pynccl.all_to_all_single(dummy_out, dummy_in)
                _SP_A2A_WARMED_GROUPS.add(pg_key)
        else:
            pg = tp_group.device_group
            pg_key = id(pg)
            if pg_key not in _SP_A2A_WARMED_GROUPS:
                dummy_in = w.new_zeros((world_size,))
                dummy_out = w.new_empty((world_size,))
                dist.all_to_all_single(dummy_out, dummy_in, group=pg)
                _SP_A2A_WARMED_GROUPS.add(pg_key)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
        sp_ag_group=None,
        sp_rs_group=None,
        sp_total_rows: Optional[int] = None,
        overlap_packed: Optional[torch.Tensor] = None,
        overlap_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if sp_ag_group is not None:
            if _can_symm_mem_sp_linear(self.in_proj, sp_ag_group, sp_total_rows):
                _, projected = _symm_mem_sp_ag_matmul(
                    self.in_proj,
                    hidden_states,
                    total_rows=sp_total_rows,
                    tp_group=sp_ag_group,
                    return_a=False,
                )
            else:
                from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                hidden_states = all_gather_token_rows(
                    hidden_states, total_rows=sp_total_rows, group=sp_ag_group
                )
                projected, _ = self.in_proj(hidden_states)
        else:
            projected, _ = self.in_proj(hidden_states)
        if (
            self._use_fused_in_proj_split
            and projected.is_cuda
            and projected.stride(-1) == 1
            and (
                (
                    projected.shape[0] >= 64
                    and forward_batch.forward_mode.is_extend_without_speculative()
                )
                or forward_batch.forward_mode.is_target_verify()
            )
        ):
            # Zero-copy column views on prefill and target verify: causal_conv1d,
            # gdp_conv_split, gdp_verify_replay (fuses g_clamp_value in-register),
            # gdp_gates_triton, and RMSNormGated all accept strided rows.
            z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
            is_verify = forward_batch.forward_mode.is_target_verify()
            self.attn._prefill_needs_decay_clamp = (
                self.g_clamp_value is not None and not is_verify
            )
            self.attn._verify_needs_decay_clamp = (
                self.g_clamp_value is not None and is_verify
            )
        elif self._use_fused_in_proj_split and projected.is_cuda:
            from sglang.kernels.ops.attention.gdp_in_proj_split import (
                gdp_split_in_proj_triton,
            )

            z, mixed_vkq, b, a = gdp_split_in_proj_triton(
                projected,
                value_dim=self.split_sizes[0],
                conv_dim=self.split_sizes[1],
                b_dim=self.split_sizes[2],
                a_dim=self.split_sizes[3],
                a_log=self.A_log,
                dt_bias=self.dt_bias,
                g_clamp_value=self.g_clamp_value,
            )
            self.attn._prefill_needs_decay_clamp = False
            self.attn._verify_needs_decay_clamp = False
        else:
            z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
            if self.g_clamp_value is not None:
                a = self._clamp_decay_input(a)
            mixed_vkq = mixed_vkq.contiguous()
            z = z.contiguous()
            self.attn._prefill_needs_decay_clamp = False
            self.attn._verify_needs_decay_clamp = False
        if overlap_packed is not None and overlap_out is not None:
            core = self.attn(
                forward_batch,
                mixed_qkv=mixed_vkq,
                a=a,
                b=b,
                overlap_packed=overlap_packed,
                overlap_out=overlap_out,
            )
        else:
            core = self.attn(forward_batch, mixed_qkv=mixed_vkq, a=a, b=b)
        core = core.reshape(-1, self.value_dim)
        core = self.norm(core, z)
        if sp_rs_group is not None:
            if (
                self._out_proj_full_weight is not None
                and sp_rs_group is self._out_proj_tp_group
                and core.is_cuda
                and core.dtype == torch.bfloat16
                and core.shape[0] >= self._out_proj_a2a_min_rows
                and not batch_invariant_or_deterministic()
            ):
                return _sp_a2a_full_k_linear(
                    core, self._out_proj_full_weight, group=sp_rs_group
                )
            if _can_symm_mem_sp_linear(
                self.out_proj, sp_rs_group, core.shape[0], min_rows=5120, min_k=1536
            ):
                return _symm_mem_sp_matmul_rs(self.out_proj, core, tp_group=sp_rs_group)
            from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows

            out, _ = self.out_proj(core, skip_all_reduce=True)
            return reduce_scatter_token_rows(out, group=sp_rs_group)
        if (
            (skip_all_reduce or self._out_tp_size == 1)
            and self._tiny_out_max_tokens > 0
            and core.is_cuda
            and core.dtype == torch.bfloat16
            and 0 < core.shape[0] <= self._tiny_out_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            return tiny_gemm_bf16(core.contiguous(), self.out_proj.weight)
        out, _ = self.out_proj(core, skip_all_reduce=skip_all_reduce)
        return out

    def _clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """g.clamp_min(-c) applied through a: the kernels form
        g = -exp(A_log) * softplus(a + dt_bias), so g >= -c is exactly
        a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        return torch.minimum(a.float(), upper - self.dt_bias).to(a.dtype)


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """in_proj's full-size row blocks as (rows, num_householder): each
    householder slot of a block is head-major and sharded on its own."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    return [
        (gdp_value_dim(config), 1),
        (n * gdp_value_dim(config), n),
        (n * gdp_key_dim(config), n),
        (gdp_key_dim(config), 1),
        (n * heads, n),
        (heads, 1),
    ]


def shard_gdp_rows(
    loaded_weight: torch.Tensor, blocks: list[tuple[int, int]], rank: int, size: int
) -> torch.Tensor:
    """This rank's heads from every householder slot of every block."""
    shards = []
    offset = 0
    for rows, householder in blocks:
        per_slot = rows // householder
        shard = per_slot // size
        for slot in range(householder):
            start = offset + slot * per_slot + rank * shard
            shards.append(loaded_weight[start : start + shard])
        offset += rows
    return torch.cat(shards, dim=0)


class NemotronShortcutAttention(nn.Module):
    """NoPE attention: position information only enters the model through the
    GDP mixers."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_indexer: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = config.head_dim
        # This rank's query heads; the one KV head is replicated.
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("o_proj", prefix),
        )
        o_n, o_k = self.o_proj.weight.shape
        self._tiny_o_max_tokens = _tp_bf16_linear_max_tokens(
            self.o_proj,
            config=config,
            max_tokens_cap=8 if (o_k >= 2048 and o_n * o_k <= 12_000_000) else 0,
        )
        self._o_tp_size = tp_size
        # The indexer picks each query's top-k keys: one-head query/key for
        # SDSA (sdsa_backend.py), multi-head FP8 queries with head weights for
        # Mistral 5's sparse MQA (sparse_mqa_backend.py).
        indexer_cls = (
            MistralLarge5Indexer
            if is_mistral_large_5_text_config(config)
            else NemotronShortcutIndexer
        )
        self.indexer = (
            indexer_cls(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_indexer
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_all_reduce: bool = False,
        sp_ag_group=None,
        sp_rs_group=None,
        sp_total_rows: Optional[int] = None,
    ) -> torch.Tensor:
        if sp_ag_group is not None:
            if _can_symm_mem_sp_linear(self.qkv_proj, sp_ag_group, sp_total_rows):
                hidden_states, qkv = _symm_mem_sp_ag_matmul(
                    self.qkv_proj,
                    hidden_states,
                    total_rows=sp_total_rows,
                    tp_group=sp_ag_group,
                    return_a=self.indexer is not None,
                )
            else:
                from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                hidden_states = all_gather_token_rows(
                    hidden_states, total_rows=sp_total_rows, group=sp_ag_group
                )
                qkv, _ = self.qkv_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is None:
            out = self.attn(q, k, v, forward_batch)
        elif isinstance(self.indexer, MistralLarge5Indexer):
            attn_backend = getattr(forward_batch, "attn_backend", None)
            full_backend = getattr(attn_backend, "full_attn_backend", attn_backend)
            fwd_meta = getattr(full_backend, "forward_metadata", None)
            need_q = not (
                fwd_meta is not None
                and getattr(fwd_meta, "causal_slots", None) is not None
            )
            out = self.attn(
                q, k, v, forward_batch, **self.indexer(hidden_states, need_q=need_q)
            )
        else:
            out = self.attn(q, k, v, forward_batch, **self.indexer(hidden_states))
        if sp_rs_group is not None:
            if _can_symm_mem_sp_linear(
                self.o_proj, sp_rs_group, out.shape[0], min_rows=5120, min_k=1024
            ):
                return _symm_mem_sp_matmul_rs(self.o_proj, out, tp_group=sp_rs_group)
            from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows

            out, _ = self.o_proj(out, skip_all_reduce=True)
            return reduce_scatter_token_rows(out, group=sp_rs_group)
        if (
            (skip_all_reduce or self._o_tp_size == 1)
            and self._tiny_o_max_tokens > 0
            and out.is_cuda
            and out.dtype == torch.bfloat16
            and 0 < out.shape[0] <= self._tiny_o_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            return tiny_gemm_bf16(out.contiguous(), self.o_proj.weight)
        out, _ = self.o_proj(out, skip_all_reduce=skip_all_reduce)
        return out


class NemotronShortcutIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.q_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        index_q, _ = self.q_proj(hidden_states)
        index_k, _ = self.k_proj(hidden_states)
        return {"sdsa_index_q": index_q, "sdsa_index_k": index_k}


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    use_triton: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(logits + bias), weight by the unbiased sigmoid scores
    (routed_scaling_factor is applied by the caller)."""
    if gating_output.is_cuda and (
        use_triton
        if use_triton is not None
        else _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST)
    ):
        from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
            nemotron_shortcut_sigmoid_topk_triton,
        )

        return nemotron_shortcut_sigmoid_topk_triton(
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            bias=bias,
            bias_space="logit",
        )
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


def route_score_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
    use_triton: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(sigmoid(logits) + bias), weight by the unbiased sigmoid
    scores (routed_scaling_factor is applied by the caller)."""
    if gating_output.is_cuda and (
        use_triton
        if use_triton is not None
        else _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST)
    ):
        from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
            nemotron_shortcut_sigmoid_topk_triton,
        )

        return nemotron_shortcut_sigmoid_topk_triton(
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            bias=bias,
            bias_space="score",
        )
    scores = gating_output.float().sigmoid()
    topk_ids = torch.topk(scores + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


_ROUTE_BY_BIAS_SPACE = {"logit": route_logit_space, "score": route_score_space}


def _check_clamped_relu2_backend() -> None:
    """The experts' soft-clamped squared ReLU runs on FlashInfer's CuTe-DSL
    NVFP4 / MXFP8 MoE, Humming (Hopper SM90 MXFP4 W4A16), and Triton (BF16
    experts, as in the MTP head)."""
    backend = get_moe_runner_backend()
    if backend.is_flashinfer_cutedsl() or backend.is_humming() or backend.is_triton():
        return
    raise ValueError(
        "Nemotron Shortcut experts use a soft-clamped squared ReLU; launch with "
        "--moe-runner-backend flashinfer_cutedsl (humming on SM90 MXFP4, triton "
        "for BF16 experts)."
    )


class NemotronShortcutMoE(nn.Module):
    """Latent MoE: route at model width, run the experts in the latent space,
    RMSNorm the latent sum, project back; the shared expert reads its own input."""

    _is_mistral_large_5: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self._is_mistral_large_5 = is_mistral_large_5_text_config(config)
        self.layer_id = layer_id
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_router_gemm_max_tokens

        self.tiny_router_gemm_max_tokens = (
            tiny_router_gemm_max_tokens(
                num_experts=config.n_routed_experts,
                hidden_size=config.hidden_size,
                weight_dtype=self.gate.weight.dtype,
            )
            if _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=config)
            and self.gate.weight.dtype == torch.bfloat16
            else 0
        )
        _check_clamped_relu2_backend()
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            layer_id=layer_id,
            is_gated=False,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        self._use_fused_router = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_DIST, config=config
        )
        self._use_fused_ep_routing = self._use_fused_router
        self._bias_space = config.moe_router_bias_space
        self._renormalize = config.num_experts_per_tok > 1
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                _ROUTE_BY_BIAS_SPACE[config.moe_router_bias_space],
                bias=self.gate.e_score_correction_bias,
                use_triton=self._use_fused_router,
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=(
                self.experts.should_fuse_routed_scaling_factor_in_topk
            ),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.fc2_norm = RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
        parallel = get_parallel()
        self.moe_latent_size = config.moe_latent_size
        self.top_k = config.num_experts_per_tok
        self._ep_size = parallel.moe_ep_size
        self._ep_rank = parallel.moe_ep_rank
        self._num_routed_experts = int(config.n_routed_experts)
        self._cached_simple_l2p: Optional[tuple[int, bool, Optional[torch.Tensor]]] = (
            None
        )
        self._pending_loan_ctx = None
        self._num_local_routed = (
            config.n_routed_experts // self._ep_size
            if self._ep_size > 1
            else config.n_routed_experts
        )
        # Each rank's experts give a partial latent sum, reduced before fc2_norm.
        self.reduce_routed = parallel.tp_size > 1
        # The experts and shared expert span the whole TP group, so under
        # attention DP every DP rank's tokens are gathered around them.
        self.gather_tokens = parallel.attn_dp_size > 1
        self._use_latent_dp_moe = (
            self.gather_tokens
            and _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=config)
            and parallel.attn_cp_size == 1
        )
        fc2_group = "attn_tp" if self._use_latent_dp_moe else None
        fc2_tp_size = (
            parallel.attn_tp_size if self._use_latent_dp_moe else parallel.tp_size
        )
        self._fc2_tp_rank = (
            parallel.attn_tp_rank if self._use_latent_dp_moe else parallel.tp_rank
        )
        self._use_row_parallel_fc2 = (
            _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=config)
            and fc2_tp_size > 1
            and config.moe_latent_size % fc2_tp_size == 0
        )
        if self._use_row_parallel_fc2:
            self.fc2_latent_proj = RowParallelLinear(
                input_size=config.moe_latent_size,
                output_size=config.hidden_size,
                bias=False,
                quant_config=quant_config,
                parallel_group=fc2_group,
                use_dp_attention_reduce=self._use_latent_dp_moe,
                input_is_parallel=False,
                reduce_results=False,
                prefix=add_prefix("fc2_latent_proj", prefix),
            )
            self._can_strided_fc2 = (
                self._is_mistral_large_5
                and isinstance(
                    self.fc2_latent_proj.quant_method, UnquantizedLinearMethod
                )
                and self.fc2_latent_proj.bias is None
                and self.fc2_latent_proj.weight.dtype == torch.bfloat16
            )
            self._tiny_fc2_latent_max_tokens = (
                _tiny_latent_gemm_max_tokens(*self.fc2_latent_proj.weight.shape)
                if _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=config)
                and self._can_strided_fc2
                else 0
            )
        else:
            self._can_strided_fc2 = False
            self.fc2_latent_proj = ReplicatedLinear(
                config.moe_latent_size,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("fc2_latent_proj", prefix),
            )
            self._tiny_fc2_latent_max_tokens = _replicated_bf16_max_tokens(
                self.fc2_latent_proj, config=config
            )
        self._use_fused_latent_ar_norm = (
            _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=config)
            and self.reduce_routed
            and not self.gather_tokens
            and config.moe_latent_size % 256 == 0
        )
        if self._use_fused_latent_ar_norm:
            from sglang.srt.layers.communication import ar_fusion

            self._latent_ar_cluster_size = ar_fusion.get_cluster_size(
                config.moe_latent_size
            )
        else:
            self._latent_ar_cluster_size = 0
        self._tiny_fc1_latent_max_tokens = _replicated_bf16_max_tokens(
            self.fc1_latent_proj, config=config
        )
        # Under latent-DP MoE, shared_experts and fc2_latent_proj shard across
        # attn_tp instead of the full tp group (2x local weight footprint at
        # DP=2) so both run locally before a single attn_tp AllReduce.
        self.shared_experts = NemotronShortcutMLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            parallel_group=fc2_group,
        )

    def finalize(self) -> None:
        """Pre-pack replicated fc2_latent_proj^T before KV-cache sizing so SP
        prefill uses Latent ReduceScatter + local fc2_norm + replicated fc2
        with 0 bytes allocated post-init (and saves ~294 MB/GPU vs concat)."""
        self._w_fc2_full_t = None
        if (
            self._use_row_parallel_fc2
            and self._can_strided_fc2
            and not self._use_latent_dp_moe
            and hasattr(self, "shared_experts")
            and hasattr(self.shared_experts, "down_proj")
            and hasattr(self.shared_experts.down_proj, "weight")
            and hasattr(self.fc2_latent_proj, "weight")
            and self.shared_experts.down_proj.weight.is_cuda
            and self.shared_experts.down_proj.weight.dtype == torch.bfloat16
            and self.fc2_latent_proj.weight.dtype == torch.bfloat16
            and get_platform().is_sm90
            and get_parallel().tp_size > 1
            and not batch_invariant_or_deterministic()
        ):
            w_t = self.fc2_latent_proj.weight.t().contiguous()
            self._w_fc2_full_t = (
                get_parallel().tp_group.all_gather(w_t, dim=0).contiguous()
            )

    def _run_router(self, routed_input: torch.Tensor) -> torch.Tensor:
        # Megatron routes in FP32; BF16 operands with FP32 accumulation match it.
        if (
            self.tiny_router_gemm_max_tokens > 0
            and routed_input.is_cuda
            and routed_input.dtype == torch.bfloat16
            and 0 < routed_input.shape[0] <= self.tiny_router_gemm_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            return tiny_gemm_bf16(
                routed_input.contiguous(),
                self.gate.weight,
                out_dtype=torch.float32,
            )
        return torch.mm(routed_input, self.gate.weight.t(), out_dtype=torch.float32)

    def _run_fc2_and_shared(
        self,
        routed: torch.Tensor,
        shared_input: torch.Tensor,
        *,
        skip_all_reduce: bool = False,
        normed: Optional[torch.Tensor] = None,
        shared_partial: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if routed.shape[0] == 0:
            return shared_input.new_empty((0, shared_input.shape[1]))
        if normed is None:
            normed = self.fc2_norm(routed)
        if self._use_row_parallel_fc2:
            if (
                self._can_strided_fc2
                and normed.is_cuda
                and normed.dtype == torch.bfloat16
            ):
                k_local = self.fc2_latent_proj.input_size_per_partition
                start = self._fc2_tp_rank * k_local
                x_slice = normed[:, start : start + k_local]
                if 0 < normed.shape[0] <= self._tiny_fc2_latent_max_tokens:
                    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

                    if x_slice.data_ptr() % 32 != 0:
                        x_slice = x_slice.contiguous()
                    out_partial = tiny_gemm_bf16(
                        x_slice,
                        self.fc2_latent_proj.weight,
                    )
                    if shared_partial is None:
                        shared_partial = self.shared_experts(
                            shared_input, skip_all_reduce=True
                        )
                    shared_partial.add_(out_partial)
                else:
                    if shared_partial is None:
                        shared_partial = self.shared_experts(
                            shared_input, skip_all_reduce=True
                        )
                    # Fuse shared_partial + (x_slice @ W_fc2^T) into cuBLAS beta=1 epilogue.
                    torch.addmm(
                        shared_partial,
                        x_slice,
                        self.fc2_latent_proj.weight.t(),
                        beta=1.0,
                        alpha=1.0,
                        out=shared_partial,
                    )
            else:
                out_partial, _ = self.fc2_latent_proj(normed, skip_all_reduce=True)
                if shared_partial is None:
                    shared_partial = self.shared_experts(
                        shared_input, skip_all_reduce=True
                    )
                shared_partial.add_(out_partial)
            if skip_all_reduce:
                return shared_partial
            if self._use_latent_dp_moe:
                return get_parallel().attn_tp_group.all_reduce(shared_partial)
            return tensor_model_parallel_all_reduce(shared_partial)
        out = _replicated_bf16_linear(
            self.fc2_latent_proj,
            normed,
            max_tokens=self._tiny_fc2_latent_max_tokens,
        )
        return out + self.shared_experts(shared_input)

    def _forward_latent_dp(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_final_all_reduce: bool = False,
    ) -> torch.Tensor:
        local_rows = routed_input.shape[0]
        if local_rows > 0:
            router_logits = self._run_router(routed_input)
            from sglang.srt.eplb.expert_distribution import (
                get_global_expert_distribution_recorder,
            )

            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                local_topk = self.topk(routed_input, router_logits)
            local_weights = local_topk.topk_weights.contiguous()
            local_ids = local_topk.topk_ids.contiguous()
            local_latent = _replicated_bf16_linear(
                self.fc1_latent_proj,
                routed_input,
                max_tokens=self._tiny_fc1_latent_max_tokens,
            ).contiguous()
        else:
            local_weights = routed_input.new_empty((0, self.top_k), dtype=torch.float32)
            local_ids = routed_input.new_empty((0, self.top_k), dtype=torch.int32)
            local_latent = routed_input.new_empty((0, self.moe_latent_size))

        global_rows = get_global_dp_buffer_len()
        global_latent = _gather_dp_tensor(local_latent, global_rows, forward_batch)
        global_weights = _gather_dp_tensor(local_weights, global_rows, forward_batch)
        global_ids = _gather_dp_tensor(local_ids, global_rows, forward_batch)

        global_routed = self.experts(
            global_latent,
            StandardTopKOutput(global_weights, global_ids, global_weights),
        )
        local_routed = torch.empty(
            (local_rows, self.moe_latent_size),
            dtype=global_routed.dtype,
            device=global_routed.device,
        )
        parallel = get_parallel()
        if _can_use_max_len_dp_reduce_scatter(
            forward_batch=forward_batch,
            global_rows=global_rows,
            tp_size=parallel.tp_size,
            reduce_routed=self.reduce_routed,
        ):
            dp_reduce_scatter_tensor(local_routed, global_routed)
        else:
            if self.reduce_routed:
                global_routed = tensor_model_parallel_all_reduce(global_routed)
            dp_scatter(
                local_tokens=local_routed,
                global_tokens=global_routed,
                forward_batch=forward_batch,
            )
        return self._run_fc2_and_shared(
            local_routed, shared_input, skip_all_reduce=skip_final_all_reduce
        )

    def get_overlap_alt_stream(self, device: torch.device) -> torch.cuda.Stream:
        return _get_comm_alt_stream(device)

    def _resolve_simple_l2p_map(
        self, info, device: torch.device
    ) -> tuple[bool, Optional[torch.Tensor]]:
        """Resolve a zero-redundancy static logical->physical permutation LUT.

        Returns ``(supported, l2p_i32_or_none)``. Supports identity (``info is None``)
        and static 1-to-1 expert permutations (``--init-expert-location`` with zero
        redundant experts and ``--enable-eplb`` off). Caches the validated int32 CUDA
        LUT once per layer so forward/CUDA-graph/alt-stream execution does zero
        allocations or dtype conversions.
        """
        if info is None:
            return True, None
        from sglang.srt.runtime_context import get_exec

        moe_exec = get_exec().moe
        if (
            moe_exec.enable_eplb
            or moe_exec.expert_distribution_recorder_mode is not None
        ):
            return False, None
        if (
            info.ep_dispatch_algorithm not in ("static", "dynamic")
            or info.num_physical_experts != self._num_routed_experts
        ):
            return False, None
        all_phys = info.partial_logical_to_all_physical_map
        cached = self._cached_simple_l2p
        if cached is not None and cached[0] is all_phys:
            return cached[1], cached[2]
        if torch.cuda.is_current_stream_capturing():
            return False, None
        num_valid = info.partial_logical_to_all_physical_map_num_valid
        if (
            all_phys.ndim != 2
            or all_phys.shape[0] != self._num_routed_experts
            or all_phys.shape[1] < 1
            or not bool((num_valid == 1).all().item())
        ):
            self._cached_simple_l2p = (all_phys, False, None)
            return False, None
        l2p = all_phys[:, 0].to(dtype=torch.int32, device=device).contiguous()
        expected = torch.arange(
            self._num_routed_experts, dtype=torch.int32, device=device
        )
        if not torch.equal(torch.sort(l2p).values, expected):
            self._cached_simple_l2p = (all_phys, False, None)
            return False, None
        self._cached_simple_l2p = (all_phys, True, l2p)
        return True, l2p

    def _sp_routed_routing_state(
        self,
        routed_input: torch.Tensor,
        *,
        sp_total_rows: Optional[int],
        sp_tp_group,
    ) -> tuple[bool, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single shared predicate for SP-local routing + packed AllGather.

        Returns ``(can_sp_routed, num_token_non_padded, logical_to_physical)`` so
        the overlap path and ``_forward`` can never diverge on collectives. Supports
        breakable prefill CUDA graph padding by masking ``row >= num_token_non_padded``
        in ``_unpack_sp_routed_packed``.
        """
        if (
            self.gather_tokens
            or not self._use_fused_ep_routing
            or not routed_input.is_cuda
            or routed_input.dtype != torch.bfloat16
            or sp_total_rows is None
            or sp_tp_group is None
            or sp_total_rows % sp_tp_group.world_size != 0
            or routed_input.shape[0] != sp_total_rows // sp_tp_group.world_size
            or self.topk.topk_config.shared_experts.num_shared_topk_slots != 0
        ):
            return False, None, None
        if self.experts.__dict__.get("sm90_mxfp4_xdec_state") is None:
            return False, None, None
        from sglang.srt.layers.moe.topk import select_experts_hooks_enabled

        if select_experts_hooks_enabled(self.topk.topk_config):
            return False, None, None
        num_token_non_padded, expert_location_dispatch_info = self.topk.routing_inputs()
        l2p_ok, l2p_map = self._resolve_simple_l2p_map(
            expert_location_dispatch_info, routed_input.device
        )
        if not l2p_ok:
            return False, None, None
        return True, num_token_non_padded, l2p_map

    def can_sp_routed_xdec(
        self,
        routed_input: torch.Tensor,
        *,
        sp_total_rows: Optional[int],
        sp_tp_group,
    ) -> bool:
        can_sp, _, _ = self._sp_routed_routing_state(
            routed_input, sp_total_rows=sp_total_rows, sp_tp_group=sp_tp_group
        )
        return can_sp

    def run_sp_routed_gather(
        self,
        routed_input: torch.Tensor,
        *,
        sp_total_rows: int,
        sp_tp_group,
    ) -> torch.Tensor:
        """Compute local router + fc1_latent and AllGather packed rows on s0."""
        from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
            nemotron_shortcut_sigmoid_topk_triton,
        )
        from sglang.srt.layers.layernorm_sp import all_gather_token_rows

        router_logits = self._run_router(routed_input)
        lat_dim = self.moe_latent_size
        k2 = 2 * self.top_k
        use_zerocopy_pack = (
            self.top_k <= 16
            and routed_input.shape[0] > self._tiny_fc1_latent_max_tokens
            and isinstance(self.fc1_latent_proj.quant_method, UnquantizedLinearMethod)
            and self.fc1_latent_proj.bias is None
            and self.fc1_latent_proj.weight.dtype == torch.bfloat16
        )
        if use_zerocopy_pack:
            packed_local = routed_input.new_empty(
                (routed_input.shape[0], lat_dim + 2 * k2)
            )
            torch.mm(
                routed_input,
                self.fc1_latent_proj.weight.t(),
                out=packed_local[:, :lat_dim],
            )
            nemotron_shortcut_sigmoid_topk_triton(
                gating_output=router_logits,
                topk=self.top_k,
                renormalize=self._renormalize,
                bias=self.gate.e_score_correction_bias,
                bias_space=self._bias_space,
                routed_scaling_factor=self.routed_scaling_factor,
                ep_start=0,
                ep_end=-1,
                num_token_non_padded=None,
                weights_out=packed_local[:, lat_dim : lat_dim + k2].view(torch.float32),
                ids_out=packed_local[:, lat_dim + k2 :].view(torch.int32),
            )
        else:
            local_weights, local_ids = nemotron_shortcut_sigmoid_topk_triton(
                gating_output=router_logits,
                topk=self.top_k,
                renormalize=self._renormalize,
                bias=self.gate.e_score_correction_bias,
                bias_space=self._bias_space,
                routed_scaling_factor=self.routed_scaling_factor,
                ep_start=0,
                ep_end=-1,
                num_token_non_padded=None,
            )
            latent_local = _replicated_bf16_linear(
                self.fc1_latent_proj,
                routed_input,
                max_tokens=self._tiny_fc1_latent_max_tokens,
            )
            packed_local = torch.cat(
                (
                    latent_local,
                    local_weights.contiguous().view(torch.bfloat16),
                    local_ids.contiguous().view(torch.bfloat16),
                ),
                dim=-1,
            )
        return all_gather_token_rows(
            packed_local, total_rows=sp_total_rows, group=sp_tp_group
        )

    def _lookup_ready_ep_loan_manager(self, device: torch.device, num_tokens: int):
        """Return an already-finalized, enabled EpChunkLoanManager for this layer, or None."""
        from sglang.srt.layers.moe.ep_chunk_loan import (
            EP_CHUNK_LOAN_MIN_PREFILL_M,
            ep_chunk_loan_max_l,
            get_ep_chunk_loan_manager,
        )

        if (
            not self._is_mistral_large_5
            or num_tokens < EP_CHUNK_LOAN_MIN_PREFILL_M
            or self._ep_size < 2
            or self.gather_tokens
            or torch.compiler.is_compiling()
            or is_in_full_prefill_graph()
            or ep_chunk_loan_max_l() <= 0
        ):
            return None
        xdec_state = self.experts.__dict__.get("sm90_mxfp4_xdec_state")
        if xdec_state is None or xdec_state.prefill_mod is None:
            return None
        ep_group = getattr(get_parallel(), "moe_ep_group", None)
        if ep_group is None:
            return None
        mgr = get_ep_chunk_loan_manager(
            ep_group=ep_group,
            device=device,
            hidden_size=xdec_state.hidden_size,
            intermediate_size=xdec_state.intermediate_size,
            num_local_experts=xdec_state.num_local_experts,
            num_global_experts=xdec_state.num_global_experts,
            top_k=xdec_state.top_k,
            create=False,
        )
        if mgr is None or not mgr.is_layer_registered(self.layer_id):
            return None
        return mgr

    def _can_enter_eager_ep_loan(self, device: torch.device, num_tokens: int) -> bool:
        """Capture-time and replay-time identical gate for @eager_on_graph EP loan."""
        return self._lookup_ready_ep_loan_manager(device, num_tokens) is not None

    def _get_ep_loan_manager(self, device: torch.device, num_tokens: int):
        if torch.cuda.is_current_stream_capturing():
            return None
        return self._lookup_ready_ep_loan_manager(device, num_tokens)

    @eager_on_graph
    def _eager_sp_routed_loan_xdec(
        self, packed_full: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Run dynamic EP chunk loan (or fallback XDEC MoE) inside an eager break."""
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
            run_sm90_mxfp4_xdec_moe,
        )

        xdec_state = self.experts.__dict__["sm90_mxfp4_xdec_state"]
        num_token_non_padded, expert_location_dispatch_info = self.topk.routing_inputs()
        l2p_ok, simple_l2p_map = self._resolve_simple_l2p_map(
            expert_location_dispatch_info, packed_full.device
        )
        assert l2p_ok, "EP chunk loan requires a validated zero-redundancy L2P map."
        loan_mgr = self._get_ep_loan_manager(packed_full.device, packed_full.shape[0])
        if loan_mgr is not None:
            latent, topk_weights, global_phys_ids = self._unpack_sp_routed_packed(
                packed_full,
                num_token_non_padded=num_token_non_padded,
                logical_to_physical=simple_l2p_map,
                map_ep_local=False,
            )
            plan_dev, parity = loan_mgr.compute_plan_on_main_stream(global_phys_ids)
            loan_mgr.run_moe_with_loan(
                layer_id=self.layer_id,
                xdec_state=xdec_state,
                latent=latent,
                global_phys_ids=global_phys_ids,
                topk_weights=topk_weights,
                plan_dev=plan_dev,
                parity=parity,
                out=out,
            )
            return
        latent, topk_weights, topk_ids = self._unpack_sp_routed_packed(
            packed_full,
            num_token_non_padded=num_token_non_padded,
            logical_to_physical=simple_l2p_map,
        )
        run_sm90_mxfp4_xdec_moe(
            state=xdec_state,
            hidden_states=latent,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            routed_scaling_factor=None,
            out=out,
        )

    def prepare_sp_routed_loan_on_main_stream(
        self,
        packed_full: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> None:
        """Compute and broadcast the 64B EP loan plan on s0 before alt_stream overlap."""
        self._pending_loan_ctx = None
        mgr = self._get_ep_loan_manager(packed_full.device, packed_full.shape[0])
        if mgr is None:
            return
        _, expert_location_dispatch_info = self.topk.routing_inputs()
        l2p_ok, l2p_map = self._resolve_simple_l2p_map(
            expert_location_dispatch_info, packed_full.device
        )
        if not l2p_ok:
            return
        latent, topk_weights, global_phys_ids = self._unpack_sp_routed_packed(
            packed_full,
            num_token_non_padded=num_token_non_padded,
            logical_to_physical=l2p_map,
            map_ep_local=False,
        )
        plan_dev, parity = mgr.compute_plan_on_main_stream(global_phys_ids)
        self._pending_loan_ctx = (
            mgr,
            latent,
            topk_weights,
            global_phys_ids,
            plan_dev,
            parity,
        )

    def _unpack_sp_routed_packed(
        self,
        packed_full: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        logical_to_physical: Optional[torch.Tensor] = None,
        map_ep_local: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Local-only unpack + L2P + EP & padding mask of gathered routed latent + topk rows."""
        from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
            unpack_sp_routed_triton,
        )

        lat_dim = self.moe_latent_size
        k2 = 2 * self.top_k
        ep_start = self._ep_rank * self._num_local_routed if self._ep_size > 1 else 0
        do_map_ep = map_ep_local and (self._ep_size > 1)
        if self.top_k <= 16 and packed_full.stride(1) == 1:
            return unpack_sp_routed_triton(
                packed_full,
                lat_dim=lat_dim,
                topk=self.top_k,
                ep_start=ep_start,
                ep_num_local=self._num_local_routed,
                map_ep_local=do_map_ep,
                num_token_non_padded=num_token_non_padded,
                logical_to_physical=logical_to_physical,
            )
        latent = packed_full[:, :lat_dim].contiguous()
        topk_weights = (
            packed_full[:, lat_dim : lat_dim + k2].contiguous().view(torch.float32)
        )
        topk_ids = packed_full[:, lat_dim + k2 :].contiguous().view(torch.int32)
        if logical_to_physical is not None:
            valid = topk_ids >= 0
            topk_ids = torch.where(
                valid,
                logical_to_physical[torch.where(valid, topk_ids, 0).long()],
                -1,
            )
        if do_map_ep:
            local_id = topk_ids - ep_start
            topk_ids = torch.where(
                (local_id >= 0) & (local_id < self._num_local_routed),
                local_id,
                -1,
            )
        if num_token_non_padded is not None:
            is_pad = torch.arange(
                packed_full.shape[0], device=packed_full.device
            ) >= num_token_non_padded.to(torch.int64)
            latent = torch.where(is_pad[:, None], 0.0, latent)
            topk_weights = torch.where(is_pad[:, None], 0.0, topk_weights)
            topk_ids = torch.where(is_pad[:, None], -1, topk_ids)
        return latent, topk_weights, topk_ids

    def run_sp_routed_unpack_and_xdec(
        self,
        packed_full: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        num_token_non_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Local-only unpack + SM90 MXFP4 MoE (safe on alt_stream)."""
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
            run_sm90_mxfp4_xdec_moe,
        )

        xdec_state = self.experts.__dict__["sm90_mxfp4_xdec_state"]
        loan_ctx = self._pending_loan_ctx
        self._pending_loan_ctx = None
        if loan_ctx is not None:
            mgr, latent, topk_weights, global_phys_ids, plan_dev, parity = loan_ctx
            cur_stream = torch.cuda.current_stream(latent.device)
            if not torch.cuda.is_current_stream_capturing():
                latent.record_stream(cur_stream)
                topk_weights.record_stream(cur_stream)
                global_phys_ids.record_stream(cur_stream)
            return mgr.run_moe_with_loan(
                layer_id=self.layer_id,
                xdec_state=xdec_state,
                latent=latent,
                global_phys_ids=global_phys_ids,
                topk_weights=topk_weights,
                plan_dev=plan_dev,
                parity=parity,
                out=out,
            )
        # Read pre-validated static LUT populated on main stream by can_sp_routed_xdec.
        l2p_map = (
            self._cached_simple_l2p[2]
            if (self._cached_simple_l2p is not None and self._cached_simple_l2p[1])
            else None
        )
        latent, topk_weights, topk_ids = self._unpack_sp_routed_packed(
            packed_full,
            num_token_non_padded=num_token_non_padded,
            logical_to_physical=l2p_map,
        )
        return run_sm90_mxfp4_xdec_moe(
            state=xdec_state,
            hidden_states=latent,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            routed_scaling_factor=None,
            out=out,
        )

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        skip_final_all_reduce: bool = False,
        latent_ar_comm=None,
        sp_routed_input: bool = False,
        sp_shared_input: bool = False,
        sp_total_rows: Optional[int] = None,
        sp_tp_group=None,
        sp_rs_group=None,
        precomputed_routed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.gather_tokens:
            return self._forward(
                routed_input,
                shared_input,
                skip_final_all_reduce=skip_final_all_reduce,
                latent_ar_comm=latent_ar_comm,
                sp_routed_input=sp_routed_input,
                sp_shared_input=sp_shared_input,
                sp_total_rows=sp_total_rows,
                sp_tp_group=sp_tp_group,
                sp_rs_group=sp_rs_group,
                precomputed_routed=precomputed_routed,
            )
        if self._use_latent_dp_moe:
            return self._forward_latent_dp(
                routed_input,
                shared_input,
                forward_batch,
                skip_final_all_reduce=skip_final_all_reduce,
            )
        same_input = shared_input is routed_input
        routed_input = _gather_dp_tokens(routed_input, forward_batch)
        shared_input = (
            routed_input
            if same_input
            else _gather_dp_tokens(shared_input, forward_batch)
        )
        out = self._forward(routed_input, shared_input)
        local = get_local_dp_buffer(get_parallel().tp_group)
        dp_scatter(local_tokens=local, global_tokens=out, forward_batch=forward_batch)
        return local

    def _forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        *,
        skip_final_all_reduce: bool = False,
        latent_ar_comm=None,
        sp_routed_input: bool = False,
        sp_shared_input: bool = False,
        sp_total_rows: Optional[int] = None,
        sp_tp_group=None,
        sp_rs_group=None,
        precomputed_routed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if precomputed_routed is not None:
            routed = precomputed_routed
            use_symm_shared_ag = sp_shared_input and _can_symm_mem_sp_linear(
                self.shared_experts.up_proj, sp_tp_group, sp_total_rows
            )
            if not use_symm_shared_ag and sp_shared_input and sp_tp_group is not None:
                from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                shared_input = all_gather_token_rows(
                    shared_input, total_rows=sp_total_rows, group=sp_tp_group
                )
        else:
            xdec_state = (
                self.experts.__dict__.get("sm90_mxfp4_xdec_state")
                if self._use_fused_ep_routing and routed_input.is_cuda
                else None
            )
            use_fused_ep_xdec = False
            num_token_non_padded = None
            simple_l2p_map = None
            if (
                xdec_state is not None
                and not self.gather_tokens
                and self.topk.topk_config.shared_experts.num_shared_topk_slots == 0
            ):
                from sglang.srt.layers.moe.topk import select_experts_hooks_enabled

                if not select_experts_hooks_enabled(self.topk.topk_config):
                    num_token_non_padded, expert_location_dispatch_info = (
                        self.topk.routing_inputs()
                    )
                    l2p_ok, simple_l2p_map = self._resolve_simple_l2p_map(
                        expert_location_dispatch_info, routed_input.device
                    )
                    if l2p_ok:
                        use_fused_ep_xdec = True

            can_sp_routed = False
            if sp_routed_input:
                can_sp_routed, sp_num_non_padded, sp_l2p_map = (
                    self._sp_routed_routing_state(
                        routed_input,
                        sp_total_rows=sp_total_rows,
                        sp_tp_group=sp_tp_group,
                    )
                )
                if can_sp_routed:
                    num_token_non_padded = sp_num_non_padded
                    simple_l2p_map = sp_l2p_map
            if sp_routed_input and not can_sp_routed:
                from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                routed_input = all_gather_token_rows(
                    routed_input, total_rows=sp_total_rows, group=sp_tp_group
                )

            if use_fused_ep_xdec:
                from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
                    nemotron_shortcut_sigmoid_topk_triton,
                )
                from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
                    run_sm90_mxfp4_xdec_moe,
                )

                ep_start = (
                    self._ep_rank * self._num_local_routed if self._ep_size > 1 else 0
                )
                ep_end = (
                    (self._ep_rank + 1) * self._num_local_routed
                    if self._ep_size > 1
                    else -1
                )
                use_eager_ep_loan = False
                packed_full = None
                if can_sp_routed:
                    packed_full = self.run_sp_routed_gather(
                        routed_input,
                        sp_total_rows=sp_total_rows,
                        sp_tp_group=sp_tp_group,
                    )
                    if self._can_enter_eager_ep_loan(
                        packed_full.device, packed_full.shape[0]
                    ):
                        use_eager_ep_loan = True
                    else:
                        latent, topk_weights, topk_ids = self._unpack_sp_routed_packed(
                            packed_full,
                            num_token_non_padded=num_token_non_padded,
                            logical_to_physical=simple_l2p_map,
                        )
                else:
                    router_logits = self._run_router(routed_input)
                    topk_weights, topk_ids = nemotron_shortcut_sigmoid_topk_triton(
                        gating_output=router_logits,
                        topk=self.top_k,
                        renormalize=self._renormalize,
                        bias=self.gate.e_score_correction_bias,
                        bias_space=self._bias_space,
                        routed_scaling_factor=self.routed_scaling_factor,
                        ep_start=ep_start,
                        ep_end=ep_end,
                        num_token_non_padded=num_token_non_padded,
                        logical_to_physical=simple_l2p_map,
                    )
                    latent = _replicated_bf16_linear(
                        self.fc1_latent_proj,
                        routed_input,
                        max_tokens=self._tiny_fc1_latent_max_tokens,
                    )

                use_symm_shared_ag = sp_shared_input and _can_symm_mem_sp_linear(
                    self.shared_experts.up_proj, sp_tp_group, sp_total_rows
                )
                if use_eager_ep_loan:
                    if (
                        not use_symm_shared_ag
                        and sp_shared_input
                        and sp_tp_group is not None
                    ):
                        from sglang.srt.layers.layernorm_sp import (
                            all_gather_token_rows,
                        )

                        shared_input = all_gather_token_rows(
                            shared_input, total_rows=sp_total_rows, group=sp_tp_group
                        )
                    routed = torch.empty(
                        (packed_full.shape[0], xdec_state.hidden_size),
                        dtype=torch.bfloat16,
                        device=packed_full.device,
                    )
                    self._eager_sp_routed_loan_xdec(packed_full, routed)
                elif use_symm_shared_ag:
                    # Run persistent moe_prefill_kernel uncontended on the main stream;
                    # shared_experts.up_proj will pipeline its copy-engine AllGather
                    # directly inside fused_all_gather_matmul without SM contention.
                    routed = run_sm90_mxfp4_xdec_moe(
                        state=xdec_state,
                        hidden_states=latent,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        routed_scaling_factor=None,
                    )
                elif (
                    sp_shared_input
                    and sp_tp_group is not None
                    and sp_total_rows is not None
                    and sp_total_rows >= 256
                    and not torch.compiler.is_compiling()
                ):
                    # Keep collective (AllGather) on the main stream (required by PyNccl/ca_comm
                    # and CUDA graph capture), and run pure-compute routed MoE on alt_stream.
                    from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                    moe_cur_stream = torch.cuda.current_stream(latent.device)
                    moe_alt_stream = _get_comm_alt_stream(latent.device)
                    moe_alt_stream.wait_stream(moe_cur_stream)
                    with torch.cuda.stream(moe_alt_stream):
                        routed = run_sm90_mxfp4_xdec_moe(
                            state=xdec_state,
                            hidden_states=latent,
                            topk_ids=topk_ids,
                            topk_weights=topk_weights,
                            routed_scaling_factor=None,
                        )
                    if not torch.cuda.is_current_stream_capturing():
                        latent.record_stream(moe_alt_stream)
                        topk_ids.record_stream(moe_alt_stream)
                        topk_weights.record_stream(moe_alt_stream)
                        routed.record_stream(moe_alt_stream)
                    shared_input = all_gather_token_rows(
                        shared_input, total_rows=sp_total_rows, group=sp_tp_group
                    )
                    moe_cur_stream.wait_stream(moe_alt_stream)
                else:
                    if sp_shared_input and sp_tp_group is not None:
                        from sglang.srt.layers.layernorm_sp import (
                            all_gather_token_rows,
                        )

                        shared_input = all_gather_token_rows(
                            shared_input, total_rows=sp_total_rows, group=sp_tp_group
                        )
                    routed = run_sm90_mxfp4_xdec_moe(
                        state=xdec_state,
                        hidden_states=latent,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        routed_scaling_factor=None,
                    )
            else:
                use_symm_shared_ag = False
                if sp_shared_input and sp_tp_group is not None:
                    from sglang.srt.layers.layernorm_sp import all_gather_token_rows

                    shared_input = all_gather_token_rows(
                        shared_input, total_rows=sp_total_rows, group=sp_tp_group
                    )
                router_logits = self._run_router(routed_input)
                from sglang.srt.eplb.expert_distribution import (
                    get_global_expert_distribution_recorder,
                )

                with get_global_expert_distribution_recorder().with_current_layer(
                    self.layer_id
                ):
                    topk_output = self.topk(routed_input, router_logits)
                latent = _replicated_bf16_linear(
                    self.fc1_latent_proj,
                    routed_input,
                    max_tokens=self._tiny_fc1_latent_max_tokens,
                )
                routed = self.experts(latent, topk_output)
        normed = None
        shared_partial = None
        if self.reduce_routed:
            if (
                self._use_fused_latent_ar_norm
                and latent_ar_comm is not None
                and routed.is_cuda
                and routed.dtype == torch.bfloat16
                and 0 < routed.shape[0] <= _AR_WIDE_RESIDUAL_MAX_TOKENS
            ):
                from sglang.kernels.ops.communication.fused_all_reduce import push

                normed = push.all_reduce_norm_prefix(
                    latent_ar_comm,
                    routed.contiguous(),
                    self.fc2_norm.weight,
                    self.fc2_norm.variance_epsilon,
                    num_norm_rows=routed.shape[0],
                    cluster_size=self._latent_ar_cluster_size,
                )
            elif use_symm_shared_ag:
                # SP prefill: ReduceScatter routed latent [M, 1536] -> [M/TP, 1536]
                # (-54us vs AllReduce), run 4x smaller fc2_norm locally, run
                # shared_experts.down_proj via SymmMem fused_matmul_reduce_scatter
                # with zero x_cat copy, and add replicated fc2_latent_proj in-place.
                w_fc2_full_t = getattr(self, "_w_fc2_full_t", None)
                if (
                    sp_rs_group is not None
                    and w_fc2_full_t is not None
                    and routed.is_cuda
                    and routed.dtype == torch.bfloat16
                    and routed.shape[0] > 0
                    and routed.shape[0] % sp_rs_group.world_size == 0
                ):
                    from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows

                    routed_local = reduce_scatter_token_rows(routed, group=sp_rs_group)
                    normed_local = self.fc2_norm(routed_local)
                    if _can_symm_mem_sp_linear(
                        self.shared_experts.down_proj,
                        sp_rs_group,
                        sp_total_rows,
                        min_rows=5120,
                        min_k=1536,
                    ):
                        sh_h = self.shared_experts.forward_hidden(
                            shared_input,
                            sp_ag_group=sp_tp_group,
                            sp_total_rows=sp_total_rows,
                        )
                        shared_out = torch.ops.symm_mem.fused_matmul_reduce_scatter(
                            sh_h.contiguous(),
                            self.shared_experts.down_proj.weight.t(),
                            "sum",
                            scatter_dim=0,
                            group_name=sp_rs_group.device_group.group_name,
                        )
                    else:
                        shared_partial = self.shared_experts(
                            shared_input,
                            skip_all_reduce=True,
                            sp_ag_group=sp_tp_group,
                            sp_total_rows=sp_total_rows,
                        )
                        shared_out = reduce_scatter_token_rows(
                            shared_partial, group=sp_rs_group
                        )
                    return torch.addmm(
                        shared_out,
                        normed_local,
                        w_fc2_full_t,
                        beta=1.0,
                        alpha=1.0,
                        out=shared_out,
                    )
                routed = tensor_model_parallel_all_reduce(routed)
                normed = self.fc2_norm(routed)
                shared_partial = self.shared_experts(
                    shared_input,
                    skip_all_reduce=True,
                    sp_ag_group=sp_tp_group,
                    sp_total_rows=sp_total_rows,
                )
            elif (
                self._use_row_parallel_fc2
                and routed.is_cuda
                and routed.shape[0] >= 256
                and not torch.compiler.is_compiling()
            ):
                # Keep AllReduce (+ fc2_norm) on main stream; run pure-compute
                # shared_experts on alt_stream (identical to deepseek_v2.py).
                sh_cur_stream = torch.cuda.current_stream(shared_input.device)
                sh_alt_stream = _get_comm_alt_stream(shared_input.device)
                sh_alt_stream.wait_stream(sh_cur_stream)
                with torch.cuda.stream(sh_alt_stream):
                    shared_partial = self.shared_experts(
                        shared_input, skip_all_reduce=True
                    )
                if not torch.cuda.is_current_stream_capturing():
                    shared_input.record_stream(sh_alt_stream)
                    shared_partial.record_stream(sh_alt_stream)
                routed = tensor_model_parallel_all_reduce(routed)
                normed = self.fc2_norm(routed)
                sh_cur_stream.wait_stream(sh_alt_stream)
            else:
                routed = tensor_model_parallel_all_reduce(routed)
        out = self._run_fc2_and_shared(
            routed,
            shared_input,
            skip_all_reduce=skip_final_all_reduce,
            normed=normed,
            shared_partial=shared_partial,
        )
        if sp_rs_group is not None:
            from sglang.srt.layers.layernorm_sp import reduce_scatter_token_rows

            return reduce_scatter_token_rows(out, group=sp_rs_group)
        return out


def _can_use_max_len_dp_all_gather(
    *,
    forward_batch: ForwardBatch,
    global_rows: int,
    tp_size: int,
) -> bool:
    """Globally uniform check for MAX_LEN DP all-gather over ``tp_group``."""
    return (
        forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
        and not world_dp_gather_enabled()
        and global_rows > 0
        and global_rows % tp_size == 0
    )


def _can_use_max_len_dp_reduce_scatter(
    *,
    forward_batch: ForwardBatch,
    global_rows: int,
    tp_size: int,
    reduce_routed: bool,
) -> bool:
    """Globally uniform check for MAX_LEN DP reduce-scatter over ``tp_group``."""
    return (
        reduce_routed
        and forward_batch.dp_padding_mode is not None
        and forward_batch.dp_padding_mode.is_max_len()
        and can_use_dp_reduce_scatter()
        and global_rows > 0
        and global_rows % tp_size == 0
    )


def _gather_dp_tensor(
    local_tensor: torch.Tensor, global_rows: int, forward_batch: ForwardBatch
) -> torch.Tensor:
    """Gather a replicated ``attn_tp`` tensor ``[M_local, D]`` across DP ranks."""
    global_tensor = torch.empty(
        (global_rows, local_tensor.shape[1]),
        dtype=local_tensor.dtype,
        device=local_tensor.device,
    )
    parallel = get_parallel()
    if _can_use_max_len_dp_all_gather(
        forward_batch=forward_batch,
        global_rows=global_rows,
        tp_size=parallel.tp_size,
    ):
        chunk = global_rows // parallel.tp_size
        start = parallel.attn_tp_rank * chunk
        local_slice = local_tensor[start : start + chunk].contiguous()
        parallel.tp_group.all_gather_into_tensor(global_tensor, local_slice)
        return global_tensor
    dp_gather_replicate(
        global_tokens=global_tensor,
        local_tokens=local_tensor,
        forward_batch=forward_batch,
    )
    return global_tensor


def _gather_dp_tokens(
    local_tokens: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    global_tokens = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        forward_batch=forward_batch,
    )
    return global_tokens


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _build_mixer(config, layer_type, layer_id, quant_config, prefix) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return NemotronShortcutGDPMixer(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return NemotronShortcutAttention(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


class NemotronShortcutSingleBranchLayer(nn.Module):
    """linear_attention and mlp blocks: read, norm, branch, write."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = NemotronShortcutWideResidualConnection(config)
        self._use_fused_wide_residual = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_DIST, config=config
        )
        self.is_mlp = layer_type == "mlp"
        if self.is_mlp:
            # Local tokens: no DP gather, so the MLP shards over attention TP.
            self.mlp = NemotronShortcutMLP(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.mixer = NemotronShortcutGDPMixer(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        use_fused = streams.is_cuda and self._use_fused_wide_residual
        if use_fused:
            from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
                wide_residual_read_rmsnorm_triton,
                wide_residual_write_triton,
            )

            branch_input = wide_residual_read_rmsnorm_triton(
                streams=streams,
                num_streams=self.residual_connection.num_streams,
                read_logit=self.residual_connection.read_logit,
                norm_weight=self.input_layernorm.weight,
                eps=self.input_layernorm.variance_epsilon,
            )
        else:
            branch_input = self.input_layernorm(self.residual_connection.read(streams))
        if self.is_mlp:
            update = self.mlp(branch_input)
        else:
            update = self.mixer(branch_input, forward_batch)
        if use_fused:
            return wide_residual_write_triton(
                streams=streams,
                update=update,
                num_streams=self.residual_connection.num_streams,
                write_logit=self.residual_connection.write_logit,
                retention_logit=self.residual_connection.retention_logit,
                max_forget=self.residual_connection.max_forget,
            )
        return self.residual_connection.write(streams, update)


class ShortcutMoELayer(nn.Module):
    """Mixer + latent MoE. The routed branch reads the block input (before the
    mixer); the shared branch reads the post-mixer streams."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.shortcut_read = NemotronShortcutWideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = NemotronShortcutWideResidualConnection(config)
        self._use_fused_wide_residual = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_DIST, config=config
        )
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        # Checkpoint names: `mixer` for GDP, `self_attn` for attention.
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
            # Wire unregistered back-reference once at init (avoids nn.Module._modules
            # registration and duplicate state_dict keys).
            object.__setattr__(self.mixer.attn, "_overlap_moe", self.moe)
        else:
            self.self_attn = mixer

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        mixer = self.mixer if self.uses_gdp else self.self_attn
        if streams.is_cuda and self._use_fused_wide_residual:
            from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
                wide_residual_dual_read_rmsnorm_triton,
                wide_residual_read_rmsnorm_triton,
                wide_residual_write_and_read_rmsnorm_triton,
                wide_residual_write_triton,
            )

            routed_input, mixer_input = wide_residual_dual_read_rmsnorm_triton(
                streams=streams,
                num_streams=self.shortcut_read.num_streams,
                r1_logit=self.shortcut_read.logit,
                w1=self.shortcut_input_layernorm.weight,
                eps1=self.shortcut_input_layernorm.variance_epsilon,
                r2_logit=self.mixer_residual_connection.read_logit,
                w2=self.input_layernorm.weight,
                eps2=self.input_layernorm.variance_epsilon,
            )
            # An idle attention-DP rank has no tokens, but joins the MoE gather.
            if not forward_batch.forward_mode.is_idle():
                mixer_update = mixer(mixer_input, forward_batch)
                streams, shared_input, _ = wide_residual_write_and_read_rmsnorm_triton(
                    streams=streams,
                    update=mixer_update,
                    num_streams=self.mixer_residual_connection.num_streams,
                    write_logit=self.mixer_residual_connection.write_logit,
                    retention_logit=self.mixer_residual_connection.retention_logit,
                    max_forget=self.mixer_residual_connection.max_forget,
                    r1_logit=self.moe_residual_connection.read_logit,
                    w1=self.pre_moe_layernorm.weight,
                    eps1=self.pre_moe_layernorm.variance_epsilon,
                )
                assert shared_input is not None
            else:
                shared_input = wide_residual_read_rmsnorm_triton(
                    streams=streams,
                    num_streams=self.moe_residual_connection.num_streams,
                    read_logit=self.moe_residual_connection.read_logit,
                    norm_weight=self.pre_moe_layernorm.weight,
                    eps=self.pre_moe_layernorm.variance_epsilon,
                )
            update = self.moe(routed_input, shared_input, forward_batch)
            return wide_residual_write_triton(
                streams=streams,
                update=update,
                num_streams=self.moe_residual_connection.num_streams,
                write_logit=self.moe_residual_connection.write_logit,
                retention_logit=self.moe_residual_connection.retention_logit,
                max_forget=self.moe_residual_connection.max_forget,
            )

        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams))
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams))
        # An idle attention-DP rank has no tokens, but joins the MoE gather.
        if not forward_batch.forward_mode.is_idle():
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
        shared_input = self.pre_moe_layernorm(
            self.moe_residual_connection.read(streams)
        )
        update = self.moe(routed_input, shared_input, forward_batch)
        return self.moe_residual_connection.write(streams, update)


class NemotronShortcutMoEAttentionLayer(nn.Module):
    """Attention then latent MoE on a plain residual: the MTP block; the
    attention is dense (Nemotron Shortcut) or sparse MQA with the block's own
    indexer (Mistral 5). The shared experts read the post-attention state, and
    so do the routed experts unless ``shortcut``, where they read the block
    input through their own norm."""

    def __init__(self, config, layer_id, quant_config, prefix, shortcut=False):
        super().__init__()
        self.shortcut_input_layernorm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if shortcut else None
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NemotronShortcutAttention(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_indexer=is_mistral_large_5_text_config(config),
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        routed_input = (
            None
            if self.shortcut_input_layernorm is None
            else self.shortcut_input_layernorm(hidden_states)
        )
        if not forward_batch.forward_mode.is_idle():
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), forward_batch
            )
        moe_input = self.pre_moe_layernorm(hidden_states)
        if routed_input is None:
            routed_input = moe_input
        return hidden_states + self.moe(routed_input, moe_input, forward_batch)


def use_replicated_embedding(text_config: PretrainedConfig) -> bool:
    """Single source of truth for full-table replicated embeddings on Mistral 5.

    Shared by ``NemotronShortcutTextModel`` and ``MistralLarge5MTP`` so target
    and draft always instantiate identical ``VocabParallelEmbedding`` shapes.
    """
    return (
        envs.SGLANG_MISTRAL5_OPT_DIST.get()
        and envs.SGLANG_OPT_REPLICATED_EMBEDDING.get()
        and is_mistral_large_5_text_config(text_config)
        and not getattr(text_config, "tie_word_embeddings", False)
        and not is_dp_attention_enabled()
    )


class NemotronShortcutTextModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.num_streams = config.wide_residual_num_streams
        rep_embed = use_replicated_embedding(config)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            enable_tp=not rep_embed,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        layers = []
        for layer_id, layer_type in enumerate(config.layer_types):
            layer_cls = (
                ShortcutMoELayer
                if layer_type in MOE_LAYER_TYPES
                else NemotronShortcutSingleBranchLayer
            )
            layers.append(
                layer_cls(
                    config,
                    layer_type,
                    layer_id,
                    quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = NemotronShortcutWideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_dtype = (
            torch.float32 if config.residual_in_fp32 else torch.get_default_dtype()
        )
        self._use_fused_wide_residual = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_DIST, config=config
        )
        self._use_sp_prefill = self._use_fused_wide_residual
        opt_gdp = getattr(envs, "SGLANG_MISTRAL5_OPT_GDP", None)
        self._use_gdp_moe_prefill_overlap = (
            opt_gdp is not None and _sm90_fusion_enabled(opt_gdp, config=config)
        )
        parallel = get_parallel()
        self._supports_sp_wide_residual = (
            parallel.attn_tp_size == parallel.tp_size
            and parallel.tp_size > 1
            and parallel.attn_cp_size == 1
            and not is_dp_attention_enabled()
            and all(
                layer.moe._use_row_parallel_fc2 and not layer.moe.gather_tokens
                for layer in self.layers
                if isinstance(layer, ShortcutMoELayer)
            )
        )
        self._boundary_reads: Optional[tuple[tuple, ...]] = None
        self._boundary_logits: tuple[tuple, ...] = self._build_boundary_logits()
        self._use_graph_push_flush = _sm90_fusion_enabled(
            envs.SGLANG_MISTRAL5_OPT_INFRA, config=config
        )
        self._graph_flush_events: dict[int, Optional[torch.cuda.Event]] = {}
        self._ar_wide_residual_lease = self._request_ar_wide_residual_lease(config)
        if self._ar_wide_residual_lease is not None:
            self._direct_weight_update_error = (
                "NemotronShortcutTextModel fused push all-reduce WideResidual caches "
                "precomputed FP32 coefficients and boundary reads; reload weights "
                "through load_weights() or post_load_weights() instead of direct tensor update."
            )

    @property
    def supports_hybrid_prefill_graph(self) -> bool:
        return _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=self.config)

    def _request_ar_wide_residual_lease(self, config: PretrainedConfig):
        parallel = get_parallel()
        if (
            not _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=config)
            or not torch.cuda.is_available()
            or parallel.attn_tp_size not in (2, 4, 8)
            or parallel.attn_cp_size != 1
            or self.residual_dtype not in (torch.float32, torch.bfloat16)
            or config.hidden_size % 256 != 0
            or not all(
                layer.moe._use_row_parallel_fc2
                and (not layer.moe.gather_tokens or layer.moe._use_latent_dp_moe)
                for layer in self.layers
                if isinstance(layer, ShortcutMoELayer)
            )
        ):
            return None
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            V2_PUSH_SLOT,
            WorkspaceRequest,
            request_group_workspace,
        )

        lease = request_group_workspace(
            parallel.attn_tp_group,
            WorkspaceRequest(
                owner="nemotron_shortcut_wide_residual",
                push_slot_bytes=V2_PUSH_SLOT,
            ),
        )
        if lease is None:
            logger.info(
                "Fused WideResidual all-reduce: attn_tp group cannot host a "
                "symmetric workspace; keeping unfused all-reduce path"
            )
        return lease

    def finalize_wide_residual_reads(self) -> None:
        reads = []
        for layer in self.layers:
            if isinstance(layer, ShortcutMoELayer):
                reads.append(
                    (
                        layer.shortcut_read._read_factors,
                        layer.shortcut_input_layernorm.weight,
                        layer.shortcut_input_layernorm.variance_epsilon,
                        layer.mixer_residual_connection._read_factors,
                        layer.input_layernorm.weight,
                        layer.input_layernorm.variance_epsilon,
                    )
                )
            else:
                reads.append(
                    (
                        layer.residual_connection._read_factors,
                        layer.input_layernorm.weight,
                        layer.input_layernorm.variance_epsilon,
                        None,
                        None,
                        1e-6,
                    )
                )
        reads.append(
            (
                self.residual_readout._read_factors,
                self.norm.weight,
                self.norm.variance_epsilon,
                None,
                None,
                1e-6,
            )
        )
        self._boundary_reads = tuple(reads)

    def _prepare_ar_wide_residual_comm(
        self, input_embeds: torch.Tensor, forward_batch: ForwardBatch
    ):
        lease = self._ar_wide_residual_lease
        if (
            lease is None
            or self._boundary_reads is None
            or not input_embeds.is_cuda
            or input_embeds.dtype != torch.bfloat16
            or forward_batch.forward_mode.is_idle()
            or get_forward().sp_active
        ):
            return None
        num_tokens, hidden_size = input_embeds.shape
        if not (0 < num_tokens <= _AR_WIDE_RESIDUAL_MAX_TOKENS):
            return None
        from sglang.srt.layers.communication import ar_fusion

        if not ar_fusion.fits_push_slot(
            lease.request.push_slot_bytes, num_tokens, hidden_size
        ):
            return None
        return lease.get_communicator()

    def _maybe_record_graph_flush(self, layer_idx: int) -> None:
        # When a captured decode graph has zero NCCL nodes (all custom SymmMem
        # collectives) after the in-graph metadata external event, CUDA batches
        # all ~1000 remaining kernel nodes into one host push-buffer build
        # (~1.2 ms) before ringing the GPU doorbell. Planting lightweight
        # external-event boundaries at exponentially spaced early layers
        # flushes the first batches immediately so the GPU runs layers 0..11
        # while the host finishes submitting layers 12..N.
        if (
            not self._use_graph_push_flush
            or layer_idx not in (1, 4, 12)
            or torch.compiler.is_compiling()
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        ev = self._graph_flush_events.get(layer_idx)
        if ev is None and layer_idx not in self._graph_flush_events:
            from sglang.srt.model_executor.runner_utils.shared_read_event import (
                make_external_event,
            )

            ev = make_external_event(torch.cuda)
            self._graph_flush_events[layer_idx] = ev
        if ev is not None:
            ev.record()

    def _forward_ar_fused(
        self,
        input_embeds: torch.Tensor,
        forward_batch: ForwardBatch,
        comm,
    ) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
            wide_residual_dual_read_rmsnorm_triton,
            wide_residual_read_rmsnorm_triton,
        )
        from sglang.srt.layers.communication import ar_fusion

        assert self._boundary_reads is not None
        streams = input_embeds.repeat(1, self.num_streams).to(self.residual_dtype)
        first = self.layers[0]
        if isinstance(first, ShortcutMoELayer):
            in1, in2 = wide_residual_dual_read_rmsnorm_triton(
                streams=streams,
                num_streams=first.shortcut_read.num_streams,
                r1_logit=first.shortcut_read.logit,
                w1=first.shortcut_input_layernorm.weight,
                eps1=first.shortcut_input_layernorm.variance_epsilon,
                r2_logit=first.mixer_residual_connection.read_logit,
                w2=first.input_layernorm.weight,
                eps2=first.input_layernorm.variance_epsilon,
            )
        else:
            in1 = wide_residual_read_rmsnorm_triton(
                streams=streams,
                num_streams=first.residual_connection.num_streams,
                read_logit=first.residual_connection.read_logit,
                norm_weight=first.input_layernorm.weight,
                eps=first.input_layernorm.variance_epsilon,
            )
            in2 = None

        for i, layer in enumerate(self.layers):
            self._maybe_record_graph_flush(i)
            nr1, nw1, ne1, nr2, nw2, ne2 = self._boundary_reads[i + 1]
            if isinstance(layer, ShortcutMoELayer):
                assert in2 is not None
                mixer = layer.mixer if layer.uses_gdp else layer.self_attn
                mixer_partial = mixer(in2, forward_batch, skip_all_reduce=True)
                streams, shared_input, _ = ar_fusion.all_reduce_wide_residual(
                    comm,
                    mixer_partial,
                    streams,
                    layer.mixer_residual_connection._write_scale,
                    layer.mixer_residual_connection._retention,
                    layer.moe_residual_connection._read_factors,
                    layer.pre_moe_layernorm.weight,
                    layer.pre_moe_layernorm.variance_epsilon,
                    inplace=True,
                )
                moe_partial = layer.moe(
                    in1,
                    shared_input,
                    forward_batch,
                    skip_final_all_reduce=True,
                    latent_ar_comm=comm,
                )
                streams, in1, in2 = ar_fusion.all_reduce_wide_residual(
                    comm,
                    moe_partial,
                    streams,
                    layer.moe_residual_connection._write_scale,
                    layer.moe_residual_connection._retention,
                    nr1,
                    nw1,
                    ne1,
                    read_weight2=nr2,
                    norm_weight2=nw2,
                    eps2=ne2,
                    inplace=True,
                )
            else:
                if layer.is_mlp:
                    branch_partial = layer.mlp(in1, skip_all_reduce=True)
                else:
                    branch_partial = layer.mixer(
                        in1, forward_batch, skip_all_reduce=True
                    )
                streams, in1, in2 = ar_fusion.all_reduce_wide_residual(
                    comm,
                    branch_partial,
                    streams,
                    layer.residual_connection._write_scale,
                    layer.residual_connection._retention,
                    nr1,
                    nw1,
                    ne1,
                    read_weight2=nr2,
                    norm_weight2=nw2,
                    eps2=ne2,
                    inplace=True,
                )
        return in1

    def _build_boundary_logits(self) -> tuple[tuple, ...]:
        reads = []
        for layer in self.layers:
            if isinstance(layer, ShortcutMoELayer):
                reads.append(
                    (
                        layer.shortcut_read.logit,
                        layer.shortcut_input_layernorm.weight,
                        layer.shortcut_input_layernorm.variance_epsilon,
                        layer.mixer_residual_connection.read_logit,
                        layer.input_layernorm.weight,
                        layer.input_layernorm.variance_epsilon,
                    )
                )
            else:
                reads.append(
                    (
                        layer.residual_connection.read_logit,
                        layer.input_layernorm.weight,
                        layer.input_layernorm.variance_epsilon,
                        None,
                        None,
                        1e-6,
                    )
                )
        reads.append(
            (
                self.residual_readout.logit,
                self.norm.weight,
                self.norm.variance_epsilon,
                None,
                None,
                1e-6,
            )
        )
        return tuple(reads)

    def _forward_sp_prefill(
        self,
        input_embeds: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
            wide_residual_dual_read_rmsnorm_triton,
            wide_residual_read_rmsnorm_triton,
            wide_residual_write_and_read_rmsnorm_triton,
        )
        from sglang.srt.layers.layernorm_sp import (
            all_gather_token_rows,
            reduce_scatter_token_rows,
            shard_token_rows,
        )

        num_tokens = input_embeds.shape[0]
        tp_group = get_parallel().tp_group
        streams = (
            shard_token_rows(input_embeds, group=tp_group)
            .repeat(1, self.num_streams)
            .to(self.residual_dtype)
        )

        sp_moe_input = not batch_invariant_or_deterministic()
        sp_fused_comm = (
            num_tokens >= 256
            and not batch_invariant_or_deterministic()
            and not torch.compiler.is_compiling()
        )
        first = self.layers[0]
        if isinstance(first, ShortcutMoELayer):
            in1, in2 = wide_residual_dual_read_rmsnorm_triton(
                streams=streams,
                num_streams=first.shortcut_read.num_streams,
                r1_logit=first.shortcut_read.logit,
                w1=first.shortcut_input_layernorm.weight,
                eps1=first.shortcut_input_layernorm.variance_epsilon,
                r2_logit=first.mixer_residual_connection.read_logit,
                w2=first.input_layernorm.weight,
                eps2=first.input_layernorm.variance_epsilon,
            )
            if not sp_moe_input:
                in1 = all_gather_token_rows(in1, total_rows=num_tokens, group=tp_group)
            if not sp_fused_comm:
                in2 = all_gather_token_rows(in2, total_rows=num_tokens, group=tp_group)
        else:
            in1 = wide_residual_read_rmsnorm_triton(
                streams=streams,
                num_streams=first.residual_connection.num_streams,
                read_logit=first.residual_connection.read_logit,
                norm_weight=first.input_layernorm.weight,
                eps=first.input_layernorm.variance_epsilon,
            )
            if not sp_fused_comm:
                in1 = all_gather_token_rows(in1, total_rows=num_tokens, group=tp_group)
            in2 = None

        last_idx = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            self._maybe_record_graph_flush(i)
            nr1, nw1, ne1, nr2, nw2, ne2 = self._boundary_logits[i + 1]
            if isinstance(layer, ShortcutMoELayer):
                assert in2 is not None
                mixer = layer.mixer if layer.uses_gdp else layer.self_attn
                precomputed_routed = None
                use_gdp_moe_overlap = (
                    layer.uses_gdp
                    and self._use_gdp_moe_prefill_overlap
                    and sp_fused_comm
                    and sp_moe_input
                    and num_tokens >= 2048
                    and not is_in_full_prefill_graph()
                    and not torch.compiler.is_compiling()
                    and forward_batch.forward_mode.is_extend_without_speculative()
                    and layer.moe.can_sp_routed_xdec(
                        in1, sp_total_rows=num_tokens, sp_tp_group=tp_group
                    )
                )
                if sp_fused_comm:
                    if use_gdp_moe_overlap:
                        # Chunk_h-first GDP-MoE prefill overlap: run router +
                        # fc1_latent + packed AG on the compute stream, then overlap
                        # unpack + MoE prefill on alt_stream with under-occupied
                        # 32-CTA GDP chunk_h inside the eager break (joins before chunk_o).
                        overlap_packed = layer.moe.run_sp_routed_gather(
                            in1, sp_total_rows=num_tokens, sp_tp_group=tp_group
                        )
                        xdec_hidden = layer.moe.experts.__dict__[
                            "sm90_mxfp4_xdec_state"
                        ].hidden_size
                        precomputed_routed = torch.empty(
                            (num_tokens, xdec_hidden),
                            dtype=torch.bfloat16,
                            device=in1.device,
                        )
                        mixer_update = mixer(
                            in2,
                            forward_batch,
                            skip_all_reduce=True,
                            sp_ag_group=tp_group,
                            sp_rs_group=tp_group,
                            sp_total_rows=num_tokens,
                            overlap_packed=overlap_packed,
                            overlap_out=precomputed_routed,
                        )
                    else:
                        mixer_update = mixer(
                            in2,
                            forward_batch,
                            skip_all_reduce=True,
                            sp_ag_group=tp_group,
                            sp_rs_group=tp_group,
                            sp_total_rows=num_tokens,
                        )
                else:
                    mixer_partial = mixer(in2, forward_batch, skip_all_reduce=True)
                    mixer_update = reduce_scatter_token_rows(
                        mixer_partial, group=tp_group
                    )
                streams, shared_input, _ = wide_residual_write_and_read_rmsnorm_triton(
                    streams=streams,
                    update=mixer_update,
                    num_streams=layer.mixer_residual_connection.num_streams,
                    write_logit=layer.mixer_residual_connection.write_logit,
                    retention_logit=layer.mixer_residual_connection.retention_logit,
                    max_forget=layer.mixer_residual_connection.max_forget,
                    r1_logit=layer.moe_residual_connection.read_logit,
                    w1=layer.pre_moe_layernorm.weight,
                    eps1=layer.pre_moe_layernorm.variance_epsilon,
                )
                assert shared_input is not None
                if sp_moe_input:
                    moe_update = layer.moe(
                        in1,
                        shared_input,
                        forward_batch,
                        skip_final_all_reduce=True,
                        sp_routed_input=True,
                        sp_shared_input=True,
                        sp_total_rows=num_tokens,
                        sp_tp_group=tp_group,
                        sp_rs_group=tp_group if sp_fused_comm else None,
                        precomputed_routed=precomputed_routed,
                    )
                    if not sp_fused_comm:
                        moe_update = reduce_scatter_token_rows(
                            moe_update, group=tp_group
                        )
                else:
                    shared_input = all_gather_token_rows(
                        shared_input, total_rows=num_tokens, group=tp_group
                    )
                    moe_partial = layer.moe(
                        in1, shared_input, forward_batch, skip_final_all_reduce=True
                    )
                    moe_update = reduce_scatter_token_rows(moe_partial, group=tp_group)
                streams, in1, in2 = wide_residual_write_and_read_rmsnorm_triton(
                    streams=streams,
                    update=moe_update,
                    num_streams=layer.moe_residual_connection.num_streams,
                    write_logit=layer.moe_residual_connection.write_logit,
                    retention_logit=layer.moe_residual_connection.retention_logit,
                    max_forget=layer.moe_residual_connection.max_forget,
                    r1_logit=nr1,
                    w1=nw1,
                    eps1=ne1,
                    r2_logit=nr2,
                    w2=nw2,
                    eps2=ne2,
                )
            else:
                if sp_fused_comm:
                    if layer.is_mlp:
                        branch_update = layer.mlp(
                            in1,
                            skip_all_reduce=True,
                            sp_ag_group=tp_group,
                            sp_rs_group=tp_group,
                            sp_total_rows=num_tokens,
                        )
                    else:
                        branch_update = layer.mixer(
                            in1,
                            forward_batch,
                            skip_all_reduce=True,
                            sp_ag_group=tp_group,
                            sp_rs_group=tp_group,
                            sp_total_rows=num_tokens,
                        )
                else:
                    if layer.is_mlp:
                        branch_partial = layer.mlp(in1, skip_all_reduce=True)
                    else:
                        branch_partial = layer.mixer(
                            in1, forward_batch, skip_all_reduce=True
                        )
                    branch_update = reduce_scatter_token_rows(
                        branch_partial, group=tp_group
                    )
                streams, in1, in2 = wide_residual_write_and_read_rmsnorm_triton(
                    streams=streams,
                    update=branch_update,
                    num_streams=layer.residual_connection.num_streams,
                    write_logit=layer.residual_connection.write_logit,
                    retention_logit=layer.residual_connection.retention_logit,
                    max_forget=layer.residual_connection.max_forget,
                    r1_logit=nr1,
                    w1=nw1,
                    eps1=ne1,
                    r2_logit=nr2,
                    w2=nw2,
                    eps2=ne2,
                )
            assert in1 is not None
            if i < last_idx:
                if in2 is not None:
                    if not sp_moe_input:
                        in1 = all_gather_token_rows(
                            in1, total_rows=num_tokens, group=tp_group
                        )
                    if not sp_fused_comm:
                        in2 = all_gather_token_rows(
                            in2, total_rows=num_tokens, group=tp_group
                        )
                elif not sp_fused_comm:
                    in1 = all_gather_token_rows(
                        in1, total_rows=num_tokens, group=tp_group
                    )
        return all_gather_token_rows(in1, total_rows=num_tokens, group=tp_group)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(positions, ForwardBatch):
            if forward_batch is not None and input_embeds is None:
                input_embeds = forward_batch
            forward_batch = positions
            positions = None
        assert forward_batch is not None
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        comm = self._prepare_ar_wide_residual_comm(input_embeds, forward_batch)
        if comm is not None:
            return self._forward_ar_fused(input_embeds, forward_batch, comm)
        if (
            self._use_sp_prefill
            and self._supports_sp_wide_residual
            and input_embeds.is_cuda
            and input_embeds.shape[0] >= 256
            and not forward_batch.forward_mode.is_idle()
            and not is_dp_attention_enabled()
        ):
            return self._forward_sp_prefill(input_embeds, forward_batch)
        streams = input_embeds.repeat(1, self.num_streams).to(self.residual_dtype)
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        if streams.is_cuda and self._use_fused_wide_residual:
            from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
                wide_residual_read_rmsnorm_triton,
            )

            return wide_residual_read_rmsnorm_triton(
                streams=streams,
                num_streams=self.residual_readout.num_streams,
                read_logit=self.residual_readout.logit,
                norm_weight=self.norm.weight,
                eps=self.norm.variance_epsilon,
            )
        return self.norm(self.residual_readout(streams))


class NemotronShortcutModel(nn.Module):
    """Mirrors the checkpoint's `model.{language_model,vision_tower,
    multi_modal_projector}` nesting; vision_config None builds the text stack only."""

    def __init__(self, text_config, quant_config, prefix, vision_parent_config=None):
        super().__init__()
        self.language_model = NemotronShortcutTextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )
        if vision_parent_config is not None:
            # The vision tower and projector are unquantized in the checkpoint.
            self.vision_tower = PixtralHFVisionModel(
                vision_parent_config.vision_config,
                None,
                prefix=add_prefix("vision_tower", prefix),
            )
            self.multi_modal_projector = NemotronShortcutMultiModalProjector(
                vision_parent_config
            )


class NemotronShortcutForConditionalGeneration(nn.Module):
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
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = not config.language_model_only
        self.model = NemotronShortcutModel(
            text_config,
            quant_config,
            prefix=add_prefix("model", prefix),
            vision_parent_config=config if self.has_vision else None,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return nemotron_shortcut_image_features(
            vision_tower=self.model.vision_tower,
            projector=self.model.multi_modal_projector,
            items=items,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _skip_weight(self, name: str) -> bool:
        is_vision = name.startswith(
            ("model.vision_tower.", "model.multi_modal_projector.")
        )
        return (
            (is_vision and not self.has_vision)
            or ".mtp." in name
            # NVFP4 KV-cache global scales; an FP8 KV cache runs at scale 1.
            or name.endswith(".k_scale")
            or name.endswith(".v_scale")
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expert_params_mapping = nemotron_shortcut_expert_params_mapping(
            self.text_config.n_routed_experts
        )
        params_dict = dict(self.named_parameters())
        head_sharded = gdp_head_sharded_params(self, self.text_config)
        loaded: set[str] = set()
        vision_tower_weights = []
        for name, loaded_weight in weights:
            if self._skip_weight(name):
                continue
            if name.startswith("model.vision_tower."):
                vision_tower_weights.append(
                    (name.removeprefix("model.vision_tower."), loaded_weight)
                )
                continue
            load_nemotron_shortcut_weight(
                params_dict,
                name,
                loaded_weight,
                loaded,
                expert_params_mapping,
                head_sharded=head_sharded,
            )

        if vision_tower_weights:
            self.model.vision_tower.load_weights(vision_tower_weights)
            loaded.update(
                name for name in params_dict if name.startswith("model.vision_tower.")
            )
        warn_unloaded_params(params_dict, loaded)
        finalize_wide_residual(self)

    def post_load_weights(self) -> None:
        finalize_wide_residual(self)


_STACKED_QKV = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
)

# Experts stacked into one [num_experts, out, in] tensor per projection (the
# MXFP8 checkpoint, and its BF16 MTP experts): FusedMoE param and shard.
_FUSED_EXPERT_TENSORS = {
    "up_proj": ("w13_weight", "w1"),
    "up_proj_scale": ("w13_weight_scale_inv", "w1"),
    "down_proj": ("w2_weight", "w2"),
    "down_proj_scale": ("w2_weight_scale_inv", "w2"),
}


def _check_parallel_layout() -> None:
    """Attention is tensor parallel, optionally with attention DP. The experts
    shard by intermediate size and, with --ep-size, by expert, but every rank
    runs its experts on every token (gathered across attention-DP ranks): the
    routed partial sums then add up in one all-reduce over the TP group."""
    parallel = get_parallel()
    unsupported = []
    if parallel.attn_cp_size != 1:
        unsupported.append("context-parallel attention")
    if parallel.attn_dcp_size != 1:
        unsupported.append("decode context parallel")
    if parallel.moe_dp_size != 1:
        unsupported.append("MoE data parallel")
    if parallel.moe_ep_size > 1 and not get_moe_a2a_backend().is_none():
        unsupported.append("an MoE all-to-all backend")
    if unsupported:
        raise NotImplementedError(
            f"Nemotron Shortcut does not support {', '.join(unsupported)}."
        )


def nemotron_shortcut_expert_params_mapping(num_experts: int):
    # Non-gated experts: the checkpoint's up_proj is FusedMoE's w1.
    return FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="",
        num_experts=num_experts,
    )


def gdp_head_sharded_params(
    model: nn.Module, config: PretrainedConfig
) -> dict[str, list[tuple[int, int]]]:
    """GDP parameters loaded through shard_gdp_rows under TP, with their
    full-size row blocks: in_proj and the block scales that follow its rows,
    conv1d, and the per-head A_log, dt_bias and gated-norm weight."""
    if get_parallel().attn_tp_size == 1:
        return {}
    in_proj_blocks = gdp_in_proj_blocks(config)
    heads = [(config.gdp_num_heads, 1)]
    sharded = {}
    for prefix, module in model.named_modules():
        if not isinstance(module, NemotronShortcutGDPMixer):
            continue
        rows = module.in_proj.weight.shape[0]
        for name, param in module.in_proj.named_parameters():
            if param.dim() == 2 and param.shape[0] == rows:
                sharded[f"{prefix}.in_proj.{name}"] = in_proj_blocks
        sharded[f"{prefix}.conv1d.weight"] = in_proj_blocks[1:4]
        sharded[f"{prefix}.A_log"] = heads
        sharded[f"{prefix}.dt_bias"] = heads
        sharded[f"{prefix}.norm.weight"] = [(gdp_value_dim(config), 1)]
    return sharded


def _fp8_linear_scale_name(params_dict, name: str) -> str:
    """MXFP8 linear block scales: the checkpoint's weight_scale is
    Fp8LinearMethod's weight_scale_inv."""
    if name.endswith(".weight_scale") and name not in params_dict:
        return name + "_inv"
    return name


def load_nemotron_shortcut_weight(
    params_dict,
    name,
    loaded_weight,
    loaded,
    expert_params_mapping,
    head_sharded: Optional[dict[str, list[tuple[int, int]]]] = None,
) -> None:
    """Load one checkpoint tensor whose name already matches the module tree,
    stacking q/k/v into qkv_proj and routing per-expert tensors into FusedMoE."""
    if ".self_attn." in name and ".indexer." not in name:
        for param_name, weight_name, shard_id in _STACKED_QKV:
            if f".{weight_name}." in name:
                mapped = _fp8_linear_scale_name(
                    params_dict, name.replace(weight_name, param_name)
                )
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(mapped)
                return
    if ".moe.experts." in name:
        module, _, tensor = name.rpartition(".moe.experts.")
        if tensor in _FUSED_EXPERT_TENSORS:
            param_suffix, shard_id = _FUSED_EXPERT_TENSORS[tensor]
            mapped = f"{module}.moe.experts.{param_suffix}"
            param = params_dict[mapped]
            for expert_id in range(loaded_weight.shape[0]):
                param.weight_loader(
                    param,
                    loaded_weight[expert_id],
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            loaded.add(mapped)
            return
        for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
            if weight_name in name:
                mapped = name.replace(weight_name, param_name)
                param = params_dict[mapped]
                param.weight_loader(
                    param, loaded_weight, mapped, shard_id=shard_id, expert_id=expert_id
                )
                loaded.add(mapped)
                return
        raise KeyError(f"Unmapped Nemotron Shortcut expert weight: {name}")
    name = _fp8_linear_scale_name(params_dict, name)
    if name not in params_dict:
        raise KeyError(f"Unexpected Nemotron Shortcut checkpoint weight: {name}")
    param = params_dict[name]
    if head_sharded and name in head_sharded:
        param.data.copy_(
            shard_gdp_rows(
                loaded_weight,
                head_sharded[name],
                rank=get_parallel().attn_tp_rank,
                size=get_parallel().attn_tp_size,
            ).view(param.shape)
        )
        loaded.add(name)
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    loaded.add(name)


def warn_unloaded_params(params_dict, loaded) -> None:
    missing = sorted(set(params_dict) - loaded)
    if missing:
        logger.warning(
            "Nemotron Shortcut: %d parameters not loaded from the checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )


class Nemotron4ForConditionalGeneration(NemotronShortcutForConditionalGeneration):
    """The checkpoint's architecture name."""


EntryClass = [Nemotron4ForConditionalGeneration]
