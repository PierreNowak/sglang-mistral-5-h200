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
"""Gated DeltaProduct (GDP) linear-attention backend (Nemotron Shortcut).

Each token applies one per-head decay and then ``n`` beta-gated Householder
updates to an FP32 ``[H, V, K]`` state; its query reads the state after the
last update. The conv input row is packed Householder-major as
``[V_0..V_{n-1}, K_0..K_{n-1}, Q]``; ``b`` is ``[b_0..b_{n-1}]`` per head.
"""

from __future__ import annotations

import itertools
from typing import Optional

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    ArenaVerifyIndices,
    arena_state_pool,
    arena_verify_indices,
)
from sglang.srt.layers.attention.linear.utils import (
    build_verify_intermediate_state_indices,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    mamba_track_aligned_len,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_platform, mamba_cache_chunk_size
from sglang.srt.utils.device import async_h2d, async_h2d_tensor


def gdp_split_conv_output(
    mixed: torch.Tensor,
    *,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Views of a ``[T, conv_dim]`` conv output as q ``[T, H, K]``,
    k ``[T, n, H, K]`` and v ``[T, n, H, V]``."""
    num_tokens = mixed.shape[0]
    value_dim = num_householder * num_heads * head_v_dim
    key_dim = num_householder * num_heads * head_k_dim
    value = mixed[:, :value_dim].view(
        num_tokens, num_householder, num_heads, head_v_dim
    )
    key = mixed[:, value_dim : value_dim + key_dim].view(
        num_tokens, num_householder, num_heads, head_k_dim
    )
    query = mixed[:, value_dim + key_dim :].view(num_tokens, num_heads, head_k_dim)
    return query, key, value


def gdp_gates(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    num_householder: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear-space decay alpha ``[T, H]`` and post-sigmoid beta ``[T * n, H]``,
    both FP32, matching the HF reference's FP32 gate math."""
    log_alpha = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid().reshape(-1, A_log.shape[0])
    assert beta.shape[0] == a.shape[0] * num_householder
    return log_alpha.exp(), beta


def gdp_prefill_flashinfer(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    backend: str,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    """FlashInfer ``chunk_gated_delta_product``; reads and writes the pool
    slots in place."""
    from flashinfer import chunk_gated_delta_product

    num_tokens, n, num_heads, head_k_dim = key.shape
    out = chunk_gated_delta_product(
        q=query,
        k=key.reshape(num_tokens * n, num_heads, head_k_dim),
        v=value.reshape(num_tokens * n, num_heads, value.shape[-1]),
        g=alpha,
        beta=beta,
        num_householder=n,
        initial_state=ssm_states,
        output_final_state=True,
        output_state=ssm_states,
        cu_seqlens=query_start_loc.to(torch.int32),
        cu_seqlens_cpu=cu_seqlens_cpu,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        state_indices=cache_indices.to(torch.int32).contiguous(),
        backend=backend,
    )
    return out[0] if isinstance(out, tuple) else out


def gdp_decode_flashinfer(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """One token per row through FlashInfer's Cake GDP decode kernel, which
    fuses the gates; padding rows carry a negative slot and are skipped."""
    from flashinfer import cake_gated_delta_product_mtp

    batch, n, num_heads, _ = key.shape
    out, _ = cake_gated_delta_product_mtp(
        q=query.unsqueeze(1),
        k=key.unsqueeze(1),
        v=value.unsqueeze(1),
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        A_log=layer.A_log,
        a=a.view(batch, 1, num_heads),
        dt_bias=layer.dt_bias,
        b=b.view(batch, 1, n, num_heads),
        use_qk_l2norm=True,
    )
    return out.squeeze(1)


def _seed_gdp_verify_states(
    ssm_states: torch.Tensor,
    flat: torch.Tensor,
    slots_clamped: torch.Tensor,
    base: torch.Tensor,
) -> None:
    """Bitwise-identical seed copy for ``flat[base] = ssm_states[slots_clamped]``."""
    if base.shape[0] == 0:
        return
    if (
        ssm_states.is_cuda
        and ssm_states.is_contiguous()
        and flat.is_contiguous()
        and bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    ):
        from sglang.kernels.ops.attention.gdp_verify_seed import (
            seed_gdp_verify_states_triton,
        )

        seed_gdp_verify_states_triton(ssm_states, flat, slots_clamped, base)
        return
    flat[base] = ssm_states[slots_clamped]


def _arena_zero_seed_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def _fused_conv_split_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def _verify_vsplit_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def _verify_replay_fold_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def gdp_verify_flashinfer(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_draft_tokens: int,
    precomputed: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    arena_indices: Optional[ArenaVerifyIndices] = None,
    use_vsplit: bool = False,
) -> torch.Tensor:
    """Target verify of ``T`` chained draft tokens per row. The state after
    token ``t`` lands in ``scratch[scratch_rows[b], t]``; the live pool slot is
    left for the post-verify commit of the accepted step."""
    from flashinfer import cake_gated_delta_product_mtp

    num_tokens, n, num_heads, head_k_dim = key.shape
    batch = num_tokens // num_draft_tokens
    head_v_dim = value.shape[-1]
    if arena_indices is not None and num_draft_tokens > 1:
        pool = arena_state_pool(ssm_states, arena_indices.granule)
        q_v = query.view(batch, num_draft_tokens, num_heads, head_k_dim)
        k_v = key.view(batch, num_draft_tokens, n, num_heads, head_k_dim)
        v_v = value.view(batch, num_draft_tokens, n, num_heads, head_v_dim)
        a_v = a.view(batch, num_draft_tokens, num_heads)
        b_v = b.view(batch, num_draft_tokens, n, num_heads)
        if use_vsplit:
            from sglang.kernels.ops.attention.gdp_verify_vsplit import (
                can_use_gdp_verify_vsplit,
                gdp_verify_vsplit_triton,
            )

            if can_use_gdp_verify_vsplit(
                batch=batch,
                num_heads=num_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                num_draft_tokens=num_draft_tokens,
                pool=pool,
                query=q_v,
                key=k_v,
                value=v_v,
            ):
                out = gdp_verify_vsplit_triton(
                    q=q_v,
                    k=k_v,
                    v=v_v,
                    a=a_v,
                    b=b_v,
                    a_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    pool=pool,
                    initial_state_indices=arena_indices.committed,
                    ssm_state_indices=arena_indices.scratch,
                )
                return out.view(num_tokens, num_heads, head_v_dim)
        out, _ = cake_gated_delta_product_mtp(
            q=q_v,
            k=k_v,
            v=v_v,
            initial_state=pool,
            initial_state_indices=arena_indices.committed,
            A_log=layer.A_log,
            a=a_v,
            dt_bias=layer.dt_bias,
            b=b_v,
            ssm_state_indices=arena_indices.scratch,
            disable_state_update=False,
            use_qk_l2norm=True,
        )
        return out.view(num_tokens, num_heads, head_v_dim)
    flat = scratch.view(-1, *scratch.shape[2:])
    if precomputed is not None:
        base, slots_clamped, init_indices, ssm_indices = precomputed
    else:
        base = scratch_rows[:batch].to(torch.int64) * num_draft_tokens
        slots = cache_indices[:batch]
        slots_clamped = slots.clamp(min=0).long()
        steps = torch.arange(num_draft_tokens, device=base.device)
        init_indices = torch.where(slots >= 0, base, -1).to(torch.int32)
        ssm_indices = (base[:, None] + steps).to(torch.int32)
    # Seed step 0 with the live state: the kernel reads a row's state before it
    # writes that row's token-0 state over it.
    _seed_gdp_verify_states(ssm_states, flat, slots_clamped, base)
    out, _ = cake_gated_delta_product_mtp(
        q=query.view(batch, num_draft_tokens, num_heads, head_k_dim),
        k=key.view(batch, num_draft_tokens, n, num_heads, head_k_dim),
        v=value.view(batch, num_draft_tokens, n, num_heads, head_v_dim),
        initial_state=flat,
        initial_state_indices=init_indices,
        A_log=layer.A_log,
        a=a.view(batch, num_draft_tokens, num_heads),
        dt_bias=layer.dt_bias,
        b=b.view(batch, num_draft_tokens, n, num_heads),
        ssm_state_indices=ssm_indices,
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.view(num_tokens, num_heads, head_v_dim)


def _gdp_prefill_backend(device: torch.device) -> str:
    """FlashInfer's GDP prefill engine for this GPU: cuDNN on SM100-family
    parts, Cake on SM90; the Cake decode kernel covers both."""
    major, _ = torch.cuda.get_device_capability(device)
    if major == 10:
        return "cudnn"
    if major == 9:
        return "cake"
    raise NotImplementedError(
        f"Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM{major}x."
    )


class GDPTrackPlan(msgspec.Struct, frozen=True):
    """Extend-time state snapshots for the extra_buffer radix cache. Each tracked
    row snapshots its state after ``T`` extend tokens; a row with 0 < T < len
    runs as two prefill passes split at T, with the snapshot copied in between.
    Slot tensors are pool indices; token tensors index the flattened extend."""

    conv_dst: torch.Tensor
    pre_src: Optional[torch.Tensor]  # T == 0: snapshot is the incoming state
    pre_dst: Optional[torch.Tensor]
    post_src: Optional[torch.Tensor]  # T == len: snapshot is the final state
    post_dst: Optional[torch.Tensor]
    first_tokens: Optional[torch.Tensor]  # None: no split row, one pass
    first_cu_seqlens: Optional[torch.Tensor]
    split_src: Optional[torch.Tensor]
    split_dst: Optional[torch.Tensor]
    second_tokens: Optional[torch.Tensor]
    second_cu_seqlens: Optional[torch.Tensor]
    first_cu_seqlens_cpu: Optional[torch.Tensor] = None
    second_cu_seqlens_cpu: Optional[torch.Tensor] = None
    # One-row extend that splits: the cut, so the two passes read contiguous
    # token slices instead of gathered copies.
    split_cut: Optional[int] = None
    # Multi-row split extend: fused permutation [first_tokens | second_tokens]
    # so gdp_unpack_and_l2norm_triton + gdp_gates_triton write contiguous slices
    # directly, eliminating 10 index_select gathers per layer.
    split_token_order: Optional[torch.Tensor] = None
    split_inv_token_order: Optional[torch.Tensor] = None
    split_perm_cut: Optional[int] = None


def _build_extend_cu_seqlens_cpu(
    forward_batch: ForwardBatch, *, enabled: bool
) -> Optional[torch.Tensor]:
    """Host int32 cumulative sequence lengths for FlashInfer GDP prefill.

    Mirrors ``MambaAttnBackendBase._forward_metadata`` guards: only trusts
    ``extend_seq_lens_cpu`` when length matches ``batch_size``, TBO is not
    splitting the batch, and the CUDA stream is not capturing a graph.
    """
    if not enabled:
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    extend_lens = forward_batch.extend_seq_lens_cpu
    if (
        extend_lens is None
        or len(extend_lens) != forward_batch.batch_size
        or forward_batch.tbo_parent_token_range is not None
    ):
        return None
    return torch.tensor(
        list(itertools.accumulate(extend_lens, initial=0)),
        dtype=torch.int32,
    )


def _cpu_cu_seqlens_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def _fused_prefill_prep_enabled() -> bool:
    return (
        bool(get_platform().is_sm90)
        and envs.SGLANG_MISTRAL5_OPT_GDP.get()
        and not batch_invariant_or_deterministic()
    )


def build_gdp_track_plan(
    *,
    track_rows: list[int],
    track_seqlens: list[int],
    extend_lens: list[int],
    prefix_lens: list[int],
    chunk_size: int,
    cache_indices: torch.Tensor,
    track_dst: torch.Tensor,
) -> GDPTrackPlan:
    device = cache_indices.device

    def rows_tensor(rows: list[int]) -> Optional[torch.Tensor]:
        return async_h2d(rows, dtype=torch.int64, device=device) if rows else None

    def slots(rows):
        idx = rows_tensor(rows)
        if idx is None:
            return None, None
        return cache_indices.index_select(0, idx), track_dst.index_select(0, idx)

    starts = [0]
    for length in extend_lens:
        starts.append(starts[-1] + length)
    pre, post, split = [], [], {}
    for row in track_rows:
        cut = mamba_track_aligned_len(track_seqlens[row], prefix_lens[row], chunk_size)
        if cut <= 0:
            pre.append(row)
        elif cut >= extend_lens[row]:
            post.append(row)
        else:
            split[row] = cut

    first_tokens = first_cu = second_tokens = second_cu = None
    first_cu_cpu = second_cu_cpu = None
    split_token_order = None
    split_inv_token_order = None
    split_perm_cut = None
    split_cut = split[0] if len(extend_lens) == 1 and 0 in split else None
    if split:
        first, first_lens, second, second_lens = [], [], [], []
        for row, length in enumerate(extend_lens):
            cut = split.get(row, length)
            first.append(torch.arange(starts[row], starts[row] + cut))
            first_lens.append(cut)
            if row in split:
                second.append(torch.arange(starts[row] + cut, starts[row + 1]))
                second_lens.append(length - cut)

        first_acc = list(itertools.accumulate(first_lens, initial=0))
        second_acc = list(itertools.accumulate(second_lens, initial=0))
        first_cu_cpu = torch.tensor(first_acc, dtype=torch.int32)
        second_cu_cpu = torch.tensor(second_acc, dtype=torch.int32)
        first_cat = torch.cat(first)
        second_cat = torch.cat(second)
        first_tokens = async_h2d_tensor(first_cat, device)
        first_cu = async_h2d(first_acc, dtype=torch.int32, device=device)
        second_tokens = async_h2d_tensor(second_cat, device)
        second_cu = async_h2d(second_acc, dtype=torch.int32, device=device)
        if split_cut is None:
            split_perm_cut = int(first_cat.numel())
            order_cpu = torch.cat((first_cat, second_cat)).to(torch.int32)
            inv_order_cpu = torch.empty_like(order_cpu)
            inv_order_cpu[order_cpu.long()] = torch.arange(
                order_cpu.numel(), dtype=torch.int32
            )
            split_token_order = async_h2d_tensor(order_cpu, device)
            split_inv_token_order = async_h2d_tensor(inv_order_cpu, device)
    split_rows = list(split)
    pre_src, pre_dst = slots(pre)
    post_src, post_dst = slots(post)
    split_src, split_dst = slots(split_rows)
    return GDPTrackPlan(
        conv_dst=track_dst.index_select(0, rows_tensor(track_rows)),
        pre_src=pre_src,
        pre_dst=pre_dst,
        post_src=post_src,
        post_dst=post_dst,
        first_tokens=first_tokens,
        first_cu_seqlens=first_cu,
        split_src=split_src,
        split_dst=split_dst,
        second_tokens=second_tokens,
        second_cu_seqlens=second_cu,
        first_cu_seqlens_cpu=first_cu_cpu,
        second_cu_seqlens_cpu=second_cu_cpu,
        split_cut=split_cut,
        split_token_order=split_token_order,
        split_inv_token_order=split_inv_token_order,
        split_perm_cut=split_perm_cut,
    )


class GDPAttnBackend(MambaAttnBackendBase):
    """Attention backend for Nemotron Shortcut's Gated DeltaProduct layers."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        text_config = model_runner.model_config.hf_text_config
        self.num_householder = text_config.gdp_num_householder
        self.conv_states_shape = self.state_pool.mamba_cache.conv[0].shape
        self.prefill_backend = _gdp_prefill_backend(torch.device(self.device))
        # Scratch row of each verify batch row (request slot i owns row i).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size, model_runner.device
            )
        )
        self.track_plan: Optional[GDPTrackPlan] = None
        self._extend_cu_seqlens_cpu: Optional[torch.Tensor] = None
        self._verify_index_cache: Optional[tuple] = None
        self._arena_zero_seed_enabled = _arena_zero_seed_enabled()
        self._fused_conv_split_enabled = _fused_conv_split_enabled()
        self._verify_vsplit_enabled = _verify_vsplit_enabled()
        self._verify_replay_fold_enabled = (
            _verify_replay_fold_enabled()
            and self._fused_conv_split_enabled
            and not self.is_draft_worker
        )
        self._use_cpu_cu_seqlens = _cpu_cu_seqlens_enabled()
        self._use_fused_prefill_prep = (
            self.prefill_backend == "cake" and _fused_prefill_prep_enabled()
        )
        self._replay_k: Optional[torch.Tensor] = None
        self._replay_v: Optional[torch.Tensor] = None
        self._replay_a: Optional[torch.Tensor] = None
        self._replay_b: Optional[torch.Tensor] = None
        self._replay_max_draft_tokens: int = 0
        self._replay_layer_params: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._replay_a_log: Optional[torch.Tensor] = None
        self._replay_dt_bias: Optional[torch.Tensor] = None
        self._init_verify_replay_buffers(model_runner)

    def _init_verify_replay_buffers(self, model_runner: ModelRunner) -> None:
        if not self._verify_replay_fold_enabled:
            return
        cache = self.state_pool.mamba_cache
        icw = getattr(cache, "intermediate_conv_window", None)
        temporal = getattr(cache, "temporal", None)
        if not icw or temporal is None or temporal.ndim != 5 or not temporal.is_cuda:
            return
        num_layers, _, num_heads, head_v_dim, head_k_dim = temporal.shape
        num_scratch_rows = icw[0].shape[1]
        max_draft_tokens = icw[0].shape[2]
        if (
            num_layers <= 0
            or num_scratch_rows <= 0
            or max_draft_tokens <= 1
            or head_k_dim not in (64, 128)
            or head_v_dim % 16 != 0
        ):
            return
        dev = temporal.device
        act_dtype = model_runner.dtype
        n_hh = self.num_householder
        self._replay_k = torch.empty(
            (
                num_layers,
                num_scratch_rows,
                max_draft_tokens,
                n_hh,
                num_heads,
                head_k_dim,
            ),
            dtype=act_dtype,
            device=dev,
        )
        self._replay_v = torch.empty(
            (
                num_layers,
                num_scratch_rows,
                max_draft_tokens,
                n_hh,
                num_heads,
                head_v_dim,
            ),
            dtype=act_dtype,
            device=dev,
        )
        self._replay_a = torch.empty(
            (num_layers, num_scratch_rows, max_draft_tokens, num_heads),
            dtype=act_dtype,
            device=dev,
        )
        self._replay_b = torch.empty(
            (num_layers, num_scratch_rows, max_draft_tokens, n_hh, num_heads),
            dtype=act_dtype,
            device=dev,
        )
        self._replay_max_draft_tokens = max_draft_tokens

    def commit_verify_replay_fold(
        self,
        *,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        src_indices: torch.Tensor,
        last_correct_step_indices: torch.Tensor,
        mamba_track_indices: Optional[torch.Tensor],
        mamba_steps_to_track: Optional[torch.Tensor],
    ) -> bool:
        if self._replay_k is None:
            return False
        num_layers = ssm_states.shape[0]
        if len(self._replay_layer_params) != num_layers:
            return False
        if self._replay_a_log is None or self._replay_dt_bias is None:
            self._replay_a_log = torch.stack(
                [self._replay_layer_params[i][0].float() for i in range(num_layers)],
                dim=0,
            ).contiguous()
            self._replay_dt_bias = torch.stack(
                [self._replay_layer_params[i][1].float() for i in range(num_layers)],
                dim=0,
            ).contiguous()
        from sglang.kernels.ops.attention.gdp_verify_replay import (
            commit_gdp_replay_fold_all_layers,
        )

        commit_gdp_replay_fold_all_layers(
            ssm_states=ssm_states,
            replay_k=self._replay_k,
            replay_v=self._replay_v,
            replay_a=self._replay_a,
            replay_b=self._replay_b,
            a_log=self._replay_a_log,
            dt_bias=self._replay_dt_bias,
            state_indices=state_indices,
            src_indices=src_indices,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
        )
        return True

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.track_plan = None
        self._extend_cu_seqlens_cpu = None
        self._verify_index_cache = None

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # Warmup and capture share one metadata object: clear any previous build
        # so graph capture records fresh arena indices.
        super().init_forward_metadata_in_graph(forward_batch)
        self._extend_cu_seqlens_cpu = None
        self._verify_index_cache = None
        if self.forward_metadata is not None:
            self.forward_metadata.arena_verify_indices = None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        self.track_plan = None
        self._extend_cu_seqlens_cpu = None
        self._verify_index_cache = None
        metadata = self.forward_metadata
        mode = forward_batch.forward_mode
        if (
            not self.is_draft_worker
            and mode.is_extend()
            and not mode.is_target_verify()
        ):
            self._extend_cu_seqlens_cpu = _build_extend_cu_seqlens_cpu(
                forward_batch, enabled=self._use_cpu_cu_seqlens
            )
        if (
            self.is_draft_worker
            or not metadata.has_mamba_track_mask
            or not mode.is_extend()
            or mode.is_target_verify()
        ):
            return
        if forward_batch.mamba_prefill_track_mask_cpu is not None:
            mask = forward_batch.mamba_prefill_track_mask_cpu
        else:
            mask = forward_batch.mamba_track_mask.tolist()
        self.track_plan = build_gdp_track_plan(
            track_rows=[i for i, tracked in enumerate(mask) if tracked],
            track_seqlens=(
                forward_batch.mamba_track_seqlens_cpu
                if forward_batch.mamba_track_seqlens_cpu is not None
                else forward_batch.mamba_track_seqlens.tolist()
            ),
            extend_lens=forward_batch.extend_seq_lens_cpu,
            prefix_lens=forward_batch.extend_prefix_lens_cpu,
            chunk_size=mamba_cache_chunk_size(),
            cache_indices=metadata.mamba_cache_indices,
            track_dst=forward_batch.mamba_track_indices,
        )

    def _layer_dims(self, layer: RadixLinearAttention) -> dict:
        return dict(
            num_householder=self.num_householder,
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
        )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = self.forward_metadata.mamba_cache_indices

        mixed = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        out = gdp_decode_flashinfer(
            layer=layer,
            query=query,
            key=key,
            value=value,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
        )
        self.track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return out.unsqueeze(0)

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        g_clamp_value = (
            getattr(layer, "g_clamp_value", None)
            if getattr(layer, "_prefill_needs_decay_clamp", False)
            else None
        )
        if forward_batch.forward_mode.is_target_verify():
            if g_clamp_value is not None and not getattr(
                layer, "_verify_needs_decay_clamp", False
            ):
                bound = torch.expm1(g_clamp_value * torch.exp(-layer.A_log))
                upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                a = torch.minimum(a.float(), upper - layer.dt_bias).to(a.dtype)
            return self._forward_target_verify(
                layer, forward_batch, mixed_qkv, a, b
            ).unsqueeze(0)
        metadata = self.forward_metadata
        plan = self.track_plan
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = metadata.mamba_cache_indices
        query_start_loc = metadata.query_start_loc

        if plan is not None:
            # The conv window ending at each snapshot point, from raw inputs.
            conv_states[plan.conv_dst] = mixed_qkv[
                metadata.track_conv_indices
            ].transpose(1, 2)
            if plan.pre_src is not None:
                # T == 0: no extend token precedes the snapshot, so the window is
                # the incoming one, read before causal_conv1d_fn updates it.
                conv_states[plan.pre_dst] = conv_states[plan.pre_src]
        inputs_prepermuted = False
        has_init = forward_batch.extend_prefix_lens > 0
        if self._use_fused_prefill_prep and mixed_qkv.is_cuda:
            from sglang.kernels.ops.attention.gdp_prefill_prep import (
                can_use_gdp_conv_prefill_sm90,
                gdp_conv1d_unpack_l2norm_prefill_sm90,
                gdp_gates_triton,
                gdp_unpack_and_l2norm_triton,
            )

            dims = self._layer_dims(layer)
            token_order = (
                plan.split_token_order
                if plan is not None and plan.split_token_order is not None
                else None
            )
            inv_token_order = (
                plan.split_inv_token_order
                if plan is not None and plan.split_inv_token_order is not None
                else None
            )
            if can_use_gdp_conv_prefill_sm90(
                x=mixed_qkv,
                weight=layer.conv_weights,
                bias=layer.bias,
                activation=layer.activation,
                conv_states=conv_states,
                cache_indices=cache_indices,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                **dims,
            ):
                query, key, value = gdp_conv1d_unpack_l2norm_prefill_sm90(
                    x=mixed_qkv,
                    weight=layer.conv_weights,
                    bias=layer.bias,
                    conv_states=conv_states,
                    has_initial_state=has_init,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                    inv_token_order=inv_token_order,
                    **dims,
                )
            else:
                mixed = causal_conv1d_fn(
                    mixed_qkv.transpose(0, 1),
                    layer.conv_weights,
                    layer.bias,
                    activation=layer.activation,
                    conv_states=conv_states,
                    has_initial_state=has_init,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                ).transpose(0, 1)[: mixed_qkv.shape[0]]
                query, key, value = gdp_unpack_and_l2norm_triton(
                    mixed, **dims, token_order=token_order
                )
            alpha, beta = gdp_gates_triton(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                a=a,
                b=b,
                num_householder=self.num_householder,
                token_order=token_order,
                g_clamp_value=g_clamp_value,
            )
            use_qk_l2norm_in_kernel = False
            inputs_prepermuted = token_order is not None
        else:
            mixed = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states,
                has_initial_state=has_init,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            ).transpose(0, 1)[: mixed_qkv.shape[0]]
            if g_clamp_value is not None:
                bound = torch.expm1(g_clamp_value * torch.exp(-layer.A_log))
                upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                a = torch.minimum(a.float(), upper - layer.dt_bias).to(a.dtype)
            query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
            alpha, beta = gdp_gates(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                a=a,
                b=b,
                num_householder=self.num_householder,
            )
            use_qk_l2norm_in_kernel = True
        if plan is not None and plan.pre_src is not None:
            ssm_states[plan.pre_dst] = ssm_states[plan.pre_src]
        self._pending_chunk_h_overlap = getattr(
            forward_batch, "_gdp_chunk_h_overlap", None
        )
        try:
            if plan is None or plan.first_tokens is None:
                out = self._prefill(
                    query,
                    key,
                    value,
                    alpha,
                    beta,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    cu_seqlens_cpu=self._extend_cu_seqlens_cpu,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            else:
                out = self._prefill_split(
                    query,
                    key,
                    value,
                    alpha,
                    beta,
                    ssm_states,
                    cache_indices,
                    plan,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    inputs_prepermuted=inputs_prepermuted,
                )
        finally:
            self._pending_chunk_h_overlap = None
        if plan is not None and plan.post_src is not None:
            ssm_states[plan.post_dst] = ssm_states[plan.post_src]
        return out.unsqueeze(0)

    def _arena_verify_indices(
        self,
        layer_id: int,
        cache_indices: torch.Tensor,
        scratch_rows: torch.Tensor,
        batch: int,
        num_draft_tokens: int,
    ) -> Optional[ArenaVerifyIndices]:
        """This layer's arena slots for FlashInfer verify without state seeding,
        built once per forward on ``self.forward_metadata.arena_verify_indices``."""
        if not self._arena_zero_seed_enabled or num_draft_tokens <= 1:
            return None
        metadata = self.forward_metadata
        state = self.state_layer(layer_id)
        if metadata.arena_verify_indices is None:
            cache = state.view.mamba_cache
            if (
                cache.intermediate_ssm is None
                or cache.temporal.untyped_storage().data_ptr()
                != cache.intermediate_ssm.untyped_storage().data_ptr()
                or cache.temporal.dtype != cache.intermediate_ssm.dtype
            ):
                return None
            metadata.arena_verify_indices = arena_verify_indices(
                cache.temporal,
                cache.intermediate_ssm,
                cache_indices[:batch],
                scratch_rows[:batch],
                num_draft_tokens,
                ADDRESS_GRANULE_BYTES,
            )
        return metadata.arena_verify_indices.layer(state.view_layer_id)

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        metadata = self.forward_metadata
        if metadata.retrieve_parent_token is not None:
            raise NotImplementedError("GDP verify supports chain drafts (topk=1) only.")
        layer_cache = self.state_layer_cache(layer.layer_id)
        cache_indices = metadata.mamba_cache_indices
        num_draft_tokens = forward_batch.spec_info.draft_token_num
        batch = mixed_qkv.shape[0] // num_draft_tokens
        precomputed = None
        if (
            bool(get_platform().is_sm90)
            and envs.SGLANG_MISTRAL5_OPT_GDP.get()
            and not batch_invariant_or_deterministic()
        ) or self._arena_zero_seed_enabled:
            cache_key = (
                id(forward_batch),
                batch,
                num_draft_tokens,
                torch.cuda.is_current_stream_capturing()
                if mixed_qkv.is_cuda
                else False,
            )
            cached = self._verify_index_cache
            if (
                cached is not None
                and cached[0] == cache_key
                and layer.layer_id > cached[2]
            ):
                scratch_rows, precomputed = cached[1]
                self._verify_index_cache = (cache_key, cached[1], layer.layer_id)
            else:
                slots = cache_indices[:batch]
                scratch_rows = select_verify_intermediate_state_indices(
                    self.verify_intermediate_state_indices,
                    forward_batch.req_pool_indices,
                    slots >= 0,
                    self.req_to_token_pool.size,
                )
                if self._arena_zero_seed_enabled and num_draft_tokens > 1:
                    precomputed = None
                else:
                    base = scratch_rows[:batch].to(torch.int64) * num_draft_tokens
                    slots_clamped = slots.clamp(min=0).long()
                    steps = torch.arange(num_draft_tokens, device=base.device)
                    init_indices = torch.where(slots >= 0, base, -1).to(torch.int32)
                    ssm_indices = (base[:, None] + steps).to(torch.int32)
                    precomputed = (base, slots_clamped, init_indices, ssm_indices)
                self._verify_index_cache = (
                    cache_key,
                    (scratch_rows, precomputed),
                    layer.layer_id,
                )
        else:
            scratch_rows = select_verify_intermediate_state_indices(
                self.verify_intermediate_state_indices,
                forward_batch.req_pool_indices,
                cache_indices[:batch] >= 0,
                self.req_to_token_pool.size,
            )
        if (
            self._replay_k is not None
            and num_draft_tokens > 1
            and num_draft_tokens <= self._replay_max_draft_tokens
            and mixed_qkv.dtype == self._replay_k.dtype
            and a.dtype == self._replay_a.dtype
            and b.dtype == self._replay_b.dtype
        ):
            from sglang.kernels.ops.attention.gdp_conv_split import (
                can_use_gdp_conv_split,
                causal_conv1d_update_gdp_split,
            )

            if can_use_gdp_conv_split(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                layer_cache.intermediate_conv_window[0],
            ):
                from sglang.kernels.ops.attention.gdp_verify_replay import (
                    gdp_verify_readonly_triton,
                )

                view_layer_id = self.state_layer(layer.layer_id).view_layer_id
                self._replay_layer_params[view_layer_id] = (
                    layer.A_log,
                    layer.dt_bias,
                )
                dims = self._layer_dims(layer)
                rk_layer = self._replay_k[view_layer_id]
                rv_layer = self._replay_v[view_layer_id]
                query, _, _ = causal_conv1d_update_gdp_split(
                    mixed_qkv,
                    layer_cache.conv[0],
                    layer.conv_weights,
                    conv_state_indices=cache_indices[:batch],
                    intermediate_conv_window=layer_cache.intermediate_conv_window[0],
                    intermediate_state_indices=scratch_rows[:batch],
                    batch=batch,
                    num_draft_tokens=num_draft_tokens,
                    replay_v_layer=rv_layer,
                    replay_k_layer=rk_layer,
                    **dims,
                )
                num_heads = dims["num_heads"]
                head_k_dim = dims["head_k_dim"]
                head_v_dim = dims["head_v_dim"]
                n_hh = dims["num_householder"]
                g_clamp_val = (
                    getattr(layer, "g_clamp_value", None)
                    if getattr(layer, "_verify_needs_decay_clamp", False)
                    else None
                )
                out = gdp_verify_readonly_triton(
                    q=query.view(batch, num_draft_tokens, num_heads, head_k_dim),
                    replay_k_layer=rk_layer,
                    replay_v_layer=rv_layer,
                    a=a.view(batch, num_draft_tokens, num_heads),
                    b=b.view(batch, num_draft_tokens, n_hh, num_heads),
                    replay_a_layer=self._replay_a[view_layer_id],
                    replay_b_layer=self._replay_b[view_layer_id],
                    a_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=layer_cache.temporal,
                    initial_state_indices=cache_indices[:batch],
                    inter_state_indices=scratch_rows[:batch],
                    g_clamp_value=g_clamp_val,
                )
                return out.view(mixed_qkv.shape[0], num_heads, head_v_dim)
        if (
            getattr(layer, "_verify_needs_decay_clamp", False)
            and getattr(layer, "g_clamp_value", None) is not None
        ):
            bound = torch.expm1(
                float(layer.g_clamp_value) * torch.exp(-layer.A_log.float())
            )
            upper = (
                torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
                - layer.dt_bias.float()
            )
            a = torch.minimum(a.float(), upper).to(a.dtype)
        arena_indices = self._arena_verify_indices(
            layer.layer_id,
            cache_indices,
            scratch_rows,
            batch,
            num_draft_tokens,
        )
        if self._fused_conv_split_enabled:
            from sglang.kernels.ops.attention.gdp_conv_split import (
                can_use_gdp_conv_split,
                causal_conv1d_update_gdp_split,
            )

            if can_use_gdp_conv_split(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                layer_cache.intermediate_conv_window[0],
            ):
                query, key, value = causal_conv1d_update_gdp_split(
                    mixed_qkv,
                    layer_cache.conv[0],
                    layer.conv_weights,
                    conv_state_indices=cache_indices[:batch],
                    intermediate_conv_window=layer_cache.intermediate_conv_window[0],
                    intermediate_state_indices=scratch_rows[:batch],
                    batch=batch,
                    num_draft_tokens=num_draft_tokens,
                    **self._layer_dims(layer),
                )
            else:
                mixed = causal_conv1d_update(
                    mixed_qkv.view(batch, num_draft_tokens, -1).transpose(1, 2),
                    layer_cache.conv[0],
                    layer.conv_weights,
                    layer.bias,
                    layer.activation,
                    conv_state_indices=cache_indices[:batch],
                    intermediate_conv_window=layer_cache.intermediate_conv_window[0],
                    intermediate_state_indices=scratch_rows[:batch],
                )
                mixed = mixed.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)
                query, key, value = gdp_split_conv_output(
                    mixed, **self._layer_dims(layer)
                )
        else:
            mixed = causal_conv1d_update(
                mixed_qkv.view(batch, num_draft_tokens, -1).transpose(1, 2),
                layer_cache.conv[0],
                layer.conv_weights,
                layer.bias,
                layer.activation,
                conv_state_indices=cache_indices[:batch],
                intermediate_conv_window=layer_cache.intermediate_conv_window[0],
                intermediate_state_indices=scratch_rows[:batch],
            )
            mixed = mixed.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)
            query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        return gdp_verify_flashinfer(
            layer=layer,
            query=query,
            key=key,
            value=value,
            a=a,
            b=b,
            ssm_states=layer_cache.temporal,
            cache_indices=cache_indices,
            scratch=layer_cache.intermediate_ssm,
            scratch_rows=scratch_rows,
            num_draft_tokens=num_draft_tokens,
            precomputed=precomputed,
            arena_indices=arena_indices,
            use_vsplit=self._verify_vsplit_enabled,
        )

    def _prefill(
        self,
        query,
        key,
        value,
        alpha,
        beta,
        ssm_states,
        cache_indices,
        cu_seqlens,
        *,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> torch.Tensor:
        if (
            self._use_fused_prefill_prep
            and bool(get_platform().is_sm90)
            and not batch_invariant_or_deterministic()
        ):
            from sglang.kernels.ops.attention.gdp_prefill_sm90 import (
                can_use_sm90_gdp_prefill,
                gdp_prefill_sm90_fla,
            )

            if can_use_sm90_gdp_prefill(
                query=query,
                key=key,
                value=value,
                alpha=alpha,
                beta=beta,
                ssm_states=ssm_states,
                cu_seqlens_cpu=cu_seqlens_cpu,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            ):
                hooks = getattr(self, "_pending_chunk_h_overlap", None)
                if hooks is not None:
                    self._pending_chunk_h_overlap = None
                    on_before, on_after = hooks
                else:
                    on_before, on_after = None, None
                return gdp_prefill_sm90_fla(
                    query=query,
                    key=key,
                    value=value,
                    alpha=alpha,
                    beta=beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    on_before_chunk_h=on_before,
                    on_after_chunk_h=on_after,
                )
        return gdp_prefill_flashinfer(
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
            backend=self.prefill_backend,
            cu_seqlens_cpu=cu_seqlens_cpu,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    def _prefill_split(
        self,
        query,
        key,
        value,
        alpha,
        beta,
        ssm_states,
        cache_indices,
        plan,
        *,
        use_qk_l2norm_in_kernel: bool = True,
        inputs_prepermuted: bool = False,
    ) -> torch.Tensor:
        beta = beta.view(query.shape[0], self.num_householder, -1)
        use_cpu = self._use_cpu_cu_seqlens and not (
            query.is_cuda and torch.cuda.is_current_stream_capturing()
        )
        first_cu_cpu = plan.first_cu_seqlens_cpu if use_cpu else None
        second_cu_cpu = plan.second_cu_seqlens_cpu if use_cpu else None
        if plan.split_cut is not None or (
            inputs_prepermuted and plan.split_perm_cut is not None
        ):
            cut = plan.split_cut if plan.split_cut is not None else plan.split_perm_cut
            first = self._prefill(
                query[:cut],
                key[:cut],
                value[:cut],
                alpha[:cut],
                beta[:cut].flatten(0, 1),
                ssm_states,
                cache_indices,
                plan.first_cu_seqlens,
                cu_seqlens_cpu=first_cu_cpu,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            ssm_states[plan.split_dst] = ssm_states[plan.split_src]
            second = self._prefill(
                query[cut:],
                key[cut:],
                value[cut:],
                alpha[cut:],
                beta[cut:].flatten(0, 1),
                ssm_states,
                plan.split_src,
                plan.second_cu_seqlens,
                cu_seqlens_cpu=second_cu_cpu,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            if plan.split_cut is not None:
                return torch.cat((first, second))
            from sglang.kernels.ops.attention.gdp_prefill_prep import (
                gdp_scatter_split_output_triton,
            )

            return gdp_scatter_split_output_triton(
                first, second, plan.split_token_order
            )

        def run(tokens, slots, cu_seqlens, cu_seqlens_cpu):
            return self._prefill(
                query.index_select(0, tokens),
                key.index_select(0, tokens),
                value.index_select(0, tokens),
                alpha.index_select(0, tokens),
                beta.index_select(0, tokens).flatten(0, 1),
                ssm_states,
                slots,
                cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        out = query.new_empty(query.shape[0], value.shape[2], value.shape[3])
        out[plan.first_tokens] = run(
            plan.first_tokens, cache_indices, plan.first_cu_seqlens, first_cu_cpu
        )
        ssm_states[plan.split_dst] = ssm_states[plan.split_src]
        out[plan.second_tokens] = run(
            plan.second_tokens, plan.split_src, plan.second_cu_seqlens, second_cu_cpu
        )
        return out
