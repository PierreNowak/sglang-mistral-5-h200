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
"""Mistral 5 DSA lightning indexer (NoPE): multi-head FP8 index queries with
per-token head weights against one FP8 index key per token.

score(t, s) = sum_h w[t, h] * relu(q[t, h] . k[s]), with q and k quantized to
E4M3 with power-of-two scales per 128 values; the query scale and
(head_dim * n_heads)^-0.5 fold into w. The sparse MQA attention backend
caches the keys and scores them with DeepGEMM's paged MQA logits.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.environ import envs
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.runtime_context import get_platform

# DeepGEMM's MQA-logits kernels take 32 or 64 query heads.
_DEEP_GEMM_HEADS = (32, 64)
_QUANT_BLOCK = 128


class MistralLarge5Indexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        hidden = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        if self.head_dim != _QUANT_BLOCK:
            raise ValueError(
                f"Mistral 5 index head_dim must be {_QUANT_BLOCK}, got {self.head_dim}"
            )
        self.padded_heads = next(h for h in _DEEP_GEMM_HEADS if h >= self.n_heads)
        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5
        eps = config.index_norm_eps
        self.q_input_norm = nn.LayerNorm(hidden, eps=eps)
        self.wq_b = ReplicatedLinear(
            hidden,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            hidden,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            hidden,
            self.n_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self._use_fused_index_q = (
            bool(get_platform().is_sm90)
            and envs.SGLANG_OPT_SPARSE_MQA_FUSED_STORE.get()
            and not batch_invariant_or_deterministic()
        )
        self._use_fused_indexer = (
            bool(get_platform().is_sm90)
            and envs.SGLANG_OPT_SPARSE_MQA_FUSED_INDEXER.get()
            and not batch_invariant_or_deterministic()
        )
        self._can_pack_wk_weights = (
            self._use_fused_indexer
            and isinstance(self.wk.quant_method, UnquantizedLinearMethod)
            and isinstance(self.weights_proj.quant_method, UnquantizedLinearMethod)
            and self.wk.bias is None
            and self.weights_proj.bias is None
            and self.wk.weight.dtype == torch.bfloat16
            and self.weights_proj.weight.dtype == torch.bfloat16
        )
        self._packed_wk_rows = ((self.head_dim + self.n_heads + 15) // 16) * 16
        self._wk_weights_ready = False
        if self._can_pack_wk_weights:
            self._direct_weight_update_error = (
                "MistralLarge5Indexer packs wk and weights_proj weights into a derived "
                "buffer; reload weights through load_weights() or post_load_weights() "
                "instead of direct tensor update."
            )
            self.register_buffer(
                "_wk_weights_packed",
                torch.zeros(
                    (self._packed_wk_rows, hidden),
                    dtype=torch.bfloat16,
                    device=self.wk.weight.device,
                ),
                persistent=False,
            )
            from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

            self._tiny_wk_weights_max_tokens = (
                32 if can_use_tiny_gemm(self._packed_wk_rows, hidden) else 0
            )
        else:
            self._wk_weights_packed = None
            self._tiny_wk_weights_max_tokens = 0
        self._tiny_wqb_max_tokens = 0
        if (
            self._use_fused_indexer
            and isinstance(self.wq_b.quant_method, UnquantizedLinearMethod)
            and self.wq_b.bias is None
            and self.wq_b.weight.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

            if can_use_tiny_gemm(self.n_heads * self.head_dim, hidden):
                self._tiny_wqb_max_tokens = 16

    def finalize(self) -> None:
        """Pack wk + weights_proj into a single contiguous BF16 matrix after weight load."""
        if not self._can_pack_wk_weights or self._wk_weights_packed is None:
            return
        with torch.no_grad():
            if self._wk_weights_packed.device != self.wk.weight.device:
                self._wk_weights_packed = self._wk_weights_packed.to(
                    self.wk.weight.device
                )
            self._wk_weights_packed.zero_()
            self._wk_weights_packed[: self.head_dim].copy_(self.wk.weight)
            self._wk_weights_packed[self.head_dim : self.head_dim + self.n_heads].copy_(
                self.weights_proj.weight
            )
            self._wk_weights_ready = True

    def forward(
        self, hidden_states: torch.Tensor, *, need_q: bool = True
    ) -> dict[str, Optional[torch.Tensor]]:
        """The sparse MQA backend's index inputs: E4M3 queries [T, padded_heads, 128],
        FP32 head weights [T, padded_heads] and BF16 keys [T, 128].

        When ``need_q=False`` (e.g. short-context eager extend where all causal
        keys fit inside ``index_topk``), only the keys are projected and
        normalized so the index-key cache stays populated for future turns while
        skipping unused query/weight projections.
        """
        if not need_q:
            k_raw, _ = self.wk(hidden_states)
            k = self.k_norm(k_raw)
            return {
                "mqa_index_q": None,
                "mqa_index_k": k,
                "mqa_index_weights": None,
            }

        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        num_tokens = hidden_states.shape[0]
        if self._use_fused_indexer and hidden_states.is_cuda and 0 < num_tokens <= 64:
            from sglang.kernels.ops.attention.dsa.sparse_mqa_store import (
                layernorm_triton,
            )

            q_in = layernorm_triton(
                hidden_states,
                self.q_input_norm.weight,
                self.q_input_norm.bias,
                self.q_input_norm.eps,
            )
        else:
            q_in = self.q_input_norm(hidden_states)

        if (
            self._tiny_wqb_max_tokens > 0
            and q_in.is_cuda
            and q_in.dtype == torch.bfloat16
            and 0 < num_tokens <= self._tiny_wqb_max_tokens
        ):
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            q = tiny_gemm_bf16(q_in.contiguous(), self.wq_b.weight)
        else:
            q, _ = self.wq_b(q_in)

        if (
            self._wk_weights_ready
            and self._wk_weights_packed is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and num_tokens > 0
        ):
            if (
                self._tiny_wk_weights_max_tokens > 0
                and num_tokens <= self._tiny_wk_weights_max_tokens
            ):
                from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

                wk_and_w = tiny_gemm_bf16(
                    hidden_states.contiguous(), self._wk_weights_packed
                )
            else:
                wk_and_w = torch.mm(hidden_states, self._wk_weights_packed.t())
            k_raw = wk_and_w[:, : self.head_dim]
            weights = wk_and_w[:, self.head_dim : self.head_dim + self.n_heads]
        else:
            k_raw, _ = self.wk(hidden_states)
            weights, _ = self.weights_proj(hidden_states)

        q = q.view(num_tokens, self.n_heads, self.head_dim)
        if self._use_fused_index_q and q.is_cuda:
            if self._use_fused_indexer:
                from sglang.kernels.ops.attention.dsa.sparse_mqa_store import (
                    quant_and_pad_index_q_and_k_norm_triton,
                )

                q_fp8, weights, k = quant_and_pad_index_q_and_k_norm_triton(
                    q,
                    weights,
                    k_raw,
                    k_weight=self.k_norm.weight,
                    k_bias=self.k_norm.bias,
                    k_eps=self.k_norm.eps,
                    weights_scale=self.weights_scale,
                    padded_heads=self.padded_heads,
                )
            else:
                from sglang.kernels.ops.attention.dsa.sparse_mqa_store import (
                    quant_and_pad_index_q_triton,
                )

                k = self.k_norm(k_raw)
                q_fp8, weights = quant_and_pad_index_q_triton(
                    q,
                    weights,
                    weights_scale=self.weights_scale,
                    padded_heads=self.padded_heads,
                )
            return {
                "mqa_index_q": q_fp8,
                "mqa_index_k": k,
                "mqa_index_weights": weights,
            }
        k = self.k_norm(k_raw)
        if num_tokens == 0:
            q_fp8 = q.to(torch.float8_e4m3fn)
            q_scale = q.new_empty(num_tokens, self.n_heads, dtype=torch.float32)
        else:
            q_fp8, q_scale = act_quant(q.contiguous(), _QUANT_BLOCK, "ue8m0")
            q_scale = q_scale.view(num_tokens, self.n_heads)
        weights = weights.float() * q_scale * self.weights_scale
        pad = self.padded_heads - self.n_heads
        if pad:
            q_fp8 = F.pad(q_fp8.view(torch.uint8), (0, 0, 0, pad)).view(
                torch.float8_e4m3fn
            )
            weights = F.pad(weights, (0, pad))
        return {
            "mqa_index_q": q_fp8,
            "mqa_index_k": k,
            "mqa_index_weights": weights,
        }
