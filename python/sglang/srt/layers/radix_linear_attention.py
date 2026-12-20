# Copyright 2025-2026 SGLang Team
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
# ==============================================================================
"""Radix linear attention."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch
from torch import nn

from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class RadixLinearAttention(nn.Module):
    """
    The Linear Attention Layer Implementation.
    """

    def __init__(
        self,
        layer_id: int,
        num_q_heads: int,
        num_k_heads: int,
        num_v_heads: int,
        head_q_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        # GDN KDA Shared Weights
        conv_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        activation: str = "silu",
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.num_q_heads = num_q_heads
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_q_dim = head_q_dim
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.q_dim = num_q_heads * head_q_dim
        self.k_dim = num_k_heads * head_k_dim
        self.v_dim = num_v_heads * head_v_dim

        self.conv_weights = conv_weights
        self.bias = bias
        self.activation = activation

        self.A_log = A_log
        self.dt_bias = dt_bias
        self.lower_bound = lower_bound

    def refresh_conv_weights(self, weight: torch.Tensor) -> None:
        """Rebuild the cached convolution view after replacing its parameter."""
        if weight.dim() == 3 and weight.size(1) == 1:
            self.conv_weights = weight.view(weight.size(0), weight.size(2))
        else:
            self.conv_weights = weight.squeeze() if weight.dim() > 2 else weight

    def forward(
        self,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        overlap_packed: Optional[torch.Tensor] = None,
        overlap_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        is_extend = forward_batch.forward_mode.is_extend()
        has_overlap = (
            overlap_packed is not None
            and overlap_out is not None
            and getattr(self, "_overlap_moe", None) is not None
        )
        if (
            is_in_prefill_graph_scope()
            and is_extend
            and (
                is_in_full_prefill_graph()
                or (
                    is_in_breakable_cuda_graph()
                    and forward_batch.forward_mode.is_extend_without_speculative()
                )
            )
        ):
            # Output shape from linear attention: (1, seq_len, num_v_heads, head_v_dim)
            seq_len = mixed_qkv.shape[0]
            output = torch.empty(
                (1, seq_len, self.num_v_heads, self.head_v_dim),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )
            if (
                has_overlap
                and not is_in_full_prefill_graph()
                and not (is_in_breakable_cuda_graph() and _linear_extend_in_graph())
            ):
                self._eager_linear_attention_with_overlap(
                    mixed_qkv, a, b, output, overlap_packed, overlap_out
                )
            else:
                if is_in_breakable_cuda_graph() and _linear_extend_in_graph():
                    _linear_attention_with_output_impl(
                        mixed_qkv, a, b, output, self, forward_batch
                    )
                else:
                    self._eager_linear_attention(mixed_qkv, a, b, output)
                if has_overlap:
                    # Full prefill graph fallback: keep sequential MoE capture-safe.
                    self._overlap_moe.run_sp_routed_unpack_and_xdec(
                        overlap_packed, out=overlap_out
                    )
            return output

        # Target verify rebuilds query_start_loc from the physical padded input,
        # unlike ordinary extend where it retains the logical sequence ends.
        should_trim_padded_extend = (
            is_extend and not forward_batch.forward_mode.is_target_verify()
        )
        real_num_tokens = (
            forward_batch.global_num_token_non_padded_cpu
            if should_trim_padded_extend
            else None
        )
        if has_overlap:
            with _gdp_chunk_h_overlap_scope(
                attention_layer=self,
                forward_batch=forward_batch,
                overlap_packed=overlap_packed,
                overlap_out=overlap_out,
            ):
                if real_num_tokens is not None and real_num_tokens < mixed_qkv.shape[0]:
                    output = torch.empty(
                        (1, mixed_qkv.shape[0], self.num_v_heads, self.head_v_dim),
                        dtype=mixed_qkv.dtype,
                        device=mixed_qkv.device,
                    )
                    _linear_attention_with_output_impl(
                        mixed_qkv=mixed_qkv,
                        a=a,
                        b=b,
                        output=output,
                        attention_layer=self,
                        forward_batch=forward_batch,
                    )
                    return output
                return get_attn_backend().forward(
                    layer=self,
                    forward_batch=forward_batch,
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                )

        if real_num_tokens is not None and real_num_tokens < mixed_qkv.shape[0]:
            # DP synchronization may append physical rows beyond the logical varlen
            # layout; compute its real prefix, then restore the downstream shape.
            output = torch.empty(
                (1, mixed_qkv.shape[0], self.num_v_heads, self.head_v_dim),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )
            _linear_attention_with_output_impl(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                output=output,
                attention_layer=self,
                forward_batch=forward_batch,
            )
            return output

        return get_attn_backend().forward(
            layer=self,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
        )

    @eager_on_graph
    def _eager_linear_attention(self, mixed_qkv, a, b, output):
        forward_batch = get_forward_batch()
        _linear_attention_with_output_impl(mixed_qkv, a, b, output, self, forward_batch)

    @eager_on_graph
    def _eager_linear_attention_with_overlap(
        self, mixed_qkv, a, b, output, overlap_packed, overlap_out
    ):
        forward_batch = get_forward_batch()
        with _gdp_chunk_h_overlap_scope(
            attention_layer=self,
            forward_batch=forward_batch,
            overlap_packed=overlap_packed,
            overlap_out=overlap_out,
        ):
            _linear_attention_with_output_impl(
                mixed_qkv, a, b, output, self, forward_batch
            )


@contextmanager
def _gdp_chunk_h_overlap_scope(
    *,
    attention_layer: RadixLinearAttention,
    forward_batch: ForwardBatch,
    overlap_packed: torch.Tensor,
    overlap_out: torch.Tensor,
):
    """Install one-shot chunk_h callbacks to overlap unpack+moe_prefill on alt_stream.

    Runs strictly in eager mode (or inside a Breakable CUDA Graph eager break),
    never inside CUDA graph capture. All streams join before returning so
    downstream captured segments and collectives remain strictly stream-ordered.
    """
    moe = attention_layer._overlap_moe
    dev = overlap_packed.device
    alt = moe.get_overlap_alt_stream(dev)
    ev_fork = torch.cuda.Event()
    ev_moe = torch.cuda.Event()
    state = {"launched": False, "joined": False}
    num_token_non_padded = forward_batch.moe_num_token_non_padded()
    if hasattr(moe, "prepare_sp_routed_loan_on_main_stream"):
        moe.prepare_sp_routed_loan_on_main_stream(
            overlap_packed, num_token_non_padded=num_token_non_padded
        )

    def _on_before_chunk_h() -> None:
        # Record fork BEFORE launching chunk_h so alt_stream does not wait on
        # chunk_h, while launching chunk_h FIRST on cur lets its 32 CTAs claim
        # SMs before persistent moe_prefill enters the hardware work queue.
        ev_fork.record(torch.cuda.current_stream(dev))

    def _on_after_chunk_h() -> None:
        with torch.cuda.stream(alt):
            alt.wait_event(ev_fork)
            moe.run_sp_routed_unpack_and_xdec(
                overlap_packed,
                out=overlap_out,
                num_token_non_padded=num_token_non_padded,
            )
            ev_moe.record(alt)
        if not torch.cuda.is_current_stream_capturing():
            overlap_packed.record_stream(alt)
            overlap_out.record_stream(alt)
        state["launched"] = True

    forward_batch._gdp_chunk_h_overlap = (_on_before_chunk_h, _on_after_chunk_h)
    exc_raised = False
    try:
        yield
    except BaseException:
        exc_raised = True
        raise
    finally:
        forward_batch._gdp_chunk_h_overlap = None
        if state["launched"] and not state["joined"]:
            torch.cuda.current_stream(dev).wait_event(ev_moe)
            state["joined"] = True
        elif not exc_raised and not state["launched"]:
            moe.run_sp_routed_unpack_and_xdec(
                overlap_packed,
                out=overlap_out,
                num_token_non_padded=num_token_non_padded,
            )
        if hasattr(moe, "_pending_loan_ctx"):
            moe._pending_loan_ctx = None


def _linear_attention_with_output_impl(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    attention_layer: RadixLinearAttention,
    forward_batch: ForwardBatch,
) -> None:
    """Run linear attention on the real prefix and initialize physical padding."""
    real_num_tokens = min(
        forward_batch.global_num_token_non_padded_cpu, mixed_qkv.shape[0]
    )
    if real_num_tokens == 0:
        # A fully masked batch (an idle DP rank) needs no attention or state
        # update, and GDN prefill kernels reject an empty varlen batch.
        output.zero_()
        return

    original_out_cache_loc = forward_batch.out_cache_loc
    # Keep the original ForwardBatch object and only narrow cache locations for
    # this backend call so model/backend state is still written to the same batch.
    forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]
    logical_output = output[:, :real_num_tokens]
    try:
        ret = get_attn_backend().forward(
            layer=attention_layer,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv[:real_num_tokens],
            a=a.narrow(0 if a.ndim == 2 else 1, 0, real_num_tokens),
            b=b.narrow(0 if b.ndim == 2 else 1, 0, real_num_tokens),
            linear_attn_output=logical_output,
        )
    finally:
        forward_batch.out_cache_loc = original_out_cache_loc

    # FlashInfer GDN can write directly into the physical output's logical
    # prefix. Other backends return their own tensor and keep the copy fallback.
    if ret.data_ptr() != logical_output.data_ptr():
        logical_output.copy_(ret)
    # Physical padding participates in following residual, router, expert/MoE,
    # and collective operations. Keep those inputs finite and deterministic.
    output[:, real_num_tokens:].zero_()


def _linear_extend_in_graph() -> bool:
    """Whether the backend runs this breakable prefill capture's linear extend
    on static tables inside the graph (no eager break at the layer)."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    backend = get_attn_backend()
    return (
        isinstance(backend, HybridLinearAttnBackend)
        and backend.linear_extend_in_graph()
    )
