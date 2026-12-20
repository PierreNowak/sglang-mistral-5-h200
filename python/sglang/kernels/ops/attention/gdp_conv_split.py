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
"""Fused causal_conv1d_update + contiguous (V, K, Q) split for GDP verify on SM90.

Eliminates the two ``direct_copy`` bf16 kernels per GDP layer that FlashInfer's
``cake_gated_delta_product_mtp`` otherwise triggers on ``k.flatten(1, 2)`` and
``v.flatten(1, 2)`` when ``k`` and ``v`` are strided slices of ``[T, conv_dim]``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.mamba.causal_conv1d_triton import PAD_SLOT_ID
from sglang.srt.utils.triton_utils import next_power_of_2


@cache_once
def _jit_sm90_gdp_conv_split():
    return load_jit(
        "sm90_gdp_conv_split",
        cuda_files=["attention/sm90_gdp_conv_split.cuh"],
        cuda_wrappers=[
            (
                "run_t4_s6",
                "sglang::sm90_gdp_conv_split::Sm90GdpConvSplit::run_t4_s6",
            ),
        ],
    )


@triton.jit
def _causal_conv1d_update_gdp_split_kernel(
    x_ptr,
    w_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    intermediate_conv_window_ptr,
    intermediate_state_indices_ptr,
    v_out_ptr,
    k_out_ptr,
    q_out_ptr,
    batch: tl.int32,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines: tl.int32,
    value_dim: tl.constexpr,
    key_dim: tl.constexpr,
    stride_x_seq: tl.int64,
    stride_x_tok: tl.int64,
    stride_x_dim: tl.int64,
    stride_w_dim: tl.int64,
    stride_w_width: tl.int64,
    stride_cs_seq: tl.int64,
    stride_cs_dim: tl.int64,
    stride_cs_tok: tl.int64,
    stride_state_indices: tl.int64,
    stride_inter_seq: tl.int64,
    stride_inter_step: tl.int64,
    stride_inter_dim: tl.int64,
    stride_inter_win: tl.int64,
    stride_inter_indices: tl.int64,
    stride_v_seq: tl.int64,
    stride_v_tok: tl.int64,
    stride_k_seq: tl.int64,
    stride_k_tok: tl.int64,
    stride_q_seq: tl.int64,
    stride_q_tok: tl.int64,
    pad_slot_id: tl.constexpr,
    DEDUP_CONV_WINDOW: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    NP2_WINDOW_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCATTER_KV_BY_INTER_IDX: tl.constexpr,
):
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return

    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim

    conv_state_batch_coord = tl.load(
        conv_state_indices_ptr + idx_seq * stride_state_indices
    ).to(tl.int64)
    if conv_state_batch_coord == pad_slot_id:
        return

    inter_batch_coord = tl.load(
        intermediate_state_indices_ptr + idx_seq * stride_inter_indices
    ).to(tl.int64)
    if SCATTER_KV_BY_INTER_IDX and inter_batch_coord < 0:
        return

    # STEP 1: read prior conv state columns (KERNEL_WIDTH == 4 -> 3 prior cols)
    cs_base = (
        conv_state_ptr
        + conv_state_batch_coord * stride_cs_seq
        + idx_feats * stride_cs_dim
    )
    col0 = tl.load(cs_base + 0 * stride_cs_tok, mask_w, 0.0)
    col1 = tl.load(cs_base + 1 * stride_cs_tok, mask_w, 0.0)
    col2 = tl.load(cs_base + 2 * stride_cs_tok, mask_w, 0.0)

    # STEP 2: shift & update live conv_state
    idx_tokens = tl.arange(0, NP2_STATELEN)
    cs_src = (
        conv_state_ptr
        + conv_state_batch_coord * stride_cs_seq
        + (idx_feats * stride_cs_dim)[None, :]
        + ((idx_tokens + seqlen) * stride_cs_tok)[:, None]
    )
    mask_cs = (
        (conv_state_batch_coord < num_cache_lines)
        & ((idx_tokens + seqlen) < state_len)[:, None]
        & mask_w[None, :]
    )
    conv_state_vals = tl.load(cs_src, mask_cs, other=0.0)

    val_off = state_len - seqlen
    x_base = x_ptr + idx_seq * stride_x_seq + idx_feats * stride_x_dim
    x_ptrs = x_base[None, :] + ((idx_tokens - val_off) * stride_x_tok)[:, None]
    mask_x = (
        (idx_tokens - val_off >= 0)[:, None]
        & (idx_tokens - val_off < seqlen)[:, None]
        & mask_w[None, :]
    )
    loaded_x = tl.load(x_ptrs, mask_x, 0.0)
    tl.debug_barrier()

    new_cs = tl.where(mask_cs, conv_state_vals, loaded_x)
    cs_dst = cs_base[None, :] + (idx_tokens * stride_cs_tok)[:, None]
    tl.store(cs_dst, new_cs, (idx_tokens < state_len)[:, None] & mask_w[None, :])

    # STEP 3: preload width-4 weights
    w_base = w_ptr + idx_feats * stride_w_dim
    w_col0 = tl.load(w_base + 0 * stride_w_width, mask_w, other=0.0)
    w_col1 = tl.load(w_base + 1 * stride_w_width, mask_w, other=0.0)
    w_col2 = tl.load(w_base + 2 * stride_w_width, mask_w, other=0.0)
    w_col3 = tl.load(w_base + 3 * stride_w_width, mask_w, other=0.0)

    # STEP 4: write deduplicated intermediate conv window if active
    if DEDUP_CONV_WINDOW:
        idx_c = tl.arange(0, NP2_WINDOW_COLS)
        x_win = tl.load(
            x_base[:, None] + ((idx_c - 2) * stride_x_tok)[None, :],
            mask_w[:, None] & ((idx_c >= 2) & (idx_c < seqlen + 2))[None, :],
            other=0.0,
        )
        win = tl.where(
            (idx_c == 0)[None, :],
            col1[:, None],
            tl.where((idx_c == 1)[None, :], col2[:, None], x_win),
        )
        tl.store(
            intermediate_conv_window_ptr
            + inter_batch_coord * stride_inter_seq
            + (idx_feats * stride_inter_dim)[:, None]
            + (idx_c * stride_inter_win)[None, :],
            win,
            mask=mask_w[:, None] & (idx_c < seqlen + 2)[None, :],
        )

    # Masks & offsets for splitting into contiguous (V, K, Q) outputs.
    vk_end = value_dim + key_dim
    m_v = idx_feats < value_dim
    m_k = (idx_feats >= value_dim) & (idx_feats < vk_end)
    m_q = (idx_feats >= vk_end) & mask_w
    k_feats = idx_feats - value_dim
    q_feats = idx_feats - vk_end

    # STEP 5: compute each token and store directly into contiguous V / K / Q
    for idx_token in tl.static_range(seqlen):
        x_cur = tl.load(x_base + idx_token * stride_x_tok, mask=mask_w, other=0.0)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += col2 * w_col2
        acc += x_cur * w_col3

        col0 = col1
        col1 = col2
        col2 = x_cur

        if not DEDUP_CONV_WINDOW:
            inter_base = (
                intermediate_conv_window_ptr
                + inter_batch_coord * stride_inter_seq
                + idx_token * stride_inter_step
                + idx_feats * stride_inter_dim
            )
            tl.store(inter_base + 0 * stride_inter_win, col0, mask=mask_w)
            tl.store(inter_base + 1 * stride_inter_win, col1, mask=mask_w)
            tl.store(inter_base + 2 * stride_inter_win, col2, mask=mask_w)

        acc = acc / (1.0 + tl.exp(-acc))

        kv_row = inter_batch_coord if SCATTER_KV_BY_INTER_IDX else idx_seq
        tl.store(
            v_out_ptr + kv_row * stride_v_seq + idx_token * stride_v_tok + idx_feats,
            acc,
            mask=m_v,
        )
        tl.store(
            k_out_ptr + kv_row * stride_k_seq + idx_token * stride_k_tok + k_feats,
            acc,
            mask=m_k,
        )
        tl.store(
            q_out_ptr + idx_seq * stride_q_seq + idx_token * stride_q_tok + q_feats,
            acc,
            mask=m_q,
        )


def can_use_gdp_conv_split(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: object,
    intermediate_conv_window: Optional[torch.Tensor],
) -> bool:
    return (
        mixed_qkv.is_cuda
        and weight.shape[1] == 4
        and bias is None
        and activation in ("silu", "swish", True)
        and intermediate_conv_window is not None
    )


def causal_conv1d_update_gdp_split(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    batch: int,
    num_draft_tokens: int,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    pad_slot_id: int = PAD_SLOT_ID,
    replay_v_layer: Optional[torch.Tensor] = None,
    replay_k_layer: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run width-4 SiLU causal conv1d update and emit contiguous ``(q, k, v)``.

    When ``replay_v_layer`` and ``replay_k_layer`` (shaped ``[R, T, ...]``) are
    provided, V and K are written directly into row ``intermediate_state_indices[b]``
    of those buffers with zero extra memory traffic or launches.
    """
    x = mixed_qkv.view(batch, num_draft_tokens, -1)
    dim = x.shape[2]
    value_dim = num_householder * num_heads * head_v_dim
    key_dim = num_householder * num_heads * head_k_dim
    query_dim = num_heads * head_k_dim
    assert value_dim + key_dim + query_dim == dim

    num_cache_lines, _, state_len = conv_state.shape
    scatter_kv = replay_v_layer is not None and replay_k_layer is not None
    if scatter_kv:
        v_out = replay_v_layer.view(
            replay_v_layer.shape[0], replay_v_layer.shape[1], value_dim
        )
        k_out = replay_k_layer.view(
            replay_k_layer.shape[0], replay_k_layer.shape[1], key_dim
        )
    else:
        v_out = torch.empty(
            (batch, num_draft_tokens, value_dim), dtype=x.dtype, device=x.device
        )
        k_out = torch.empty(
            (batch, num_draft_tokens, key_dim), dtype=x.dtype, device=x.device
        )
    q_out = torch.empty(
        (batch, num_draft_tokens, query_dim), dtype=x.dtype, device=x.device
    )
    if batch == 0 or num_draft_tokens == 0:
        num_tokens = batch * num_draft_tokens
        return (
            q_out.view(num_tokens, num_heads, head_k_dim),
            k_out
            if scatter_kv
            else k_out.view(num_tokens, num_householder, num_heads, head_k_dim),
            v_out
            if scatter_kv
            else v_out.view(num_tokens, num_householder, num_heads, head_v_dim),
        )

    stride_inter_seq, stride_inter_step, stride_inter_dim, stride_inter_win = (
        intermediate_conv_window.stride(0),
        intermediate_conv_window.stride(1),
        intermediate_conv_window.stride(2),
        intermediate_conv_window.stride(3),
    )
    dedup_conv_window = stride_inter_step == stride_inter_win
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.stride(2) == 1
        and x.data_ptr() % 8 == 0
        and (x.stride(1) * 2) % 8 == 0
        and num_draft_tokens == 4
        and state_len == 3
        and dedup_conv_window
        and stride_inter_win == 1
        and stride_inter_dim == 6
        and conv_state.dtype == torch.bfloat16
        and conv_state.stride(2) == 1
        and conv_state.stride(1) == 3
        and weight.dtype in (torch.float32, torch.bfloat16)
        and weight.stride(1) == 1
        and weight.stride(0) == 4
        and value_dim % 128 == 0
        and key_dim % 128 == 0
        and dim % 128 == 0
        and conv_state.data_ptr() % 16 == 0
        and intermediate_conv_window.data_ptr() % 16 == 0
        and conv_state_indices.stride(0) == 1
        and intermediate_state_indices.stride(0) == 1
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        from sglang.srt.layers.quantization.mxfp8_input import (
            batch_invariant_or_deterministic,
        )

        if not batch_invariant_or_deterministic():
            cs_idx_i32 = (
                conv_state_indices
                if conv_state_indices.dtype == torch.int32
                else conv_state_indices.to(torch.int32)
            )
            inter_idx_i32 = (
                intermediate_state_indices
                if intermediate_state_indices.dtype == torch.int32
                else intermediate_state_indices.to(torch.int32)
            )
            _jit_sm90_gdp_conv_split().run_t4_s6(
                x,
                weight,
                conv_state,
                cs_idx_i32,
                intermediate_conv_window,
                inter_idx_i32,
                v_out,
                k_out,
                q_out,
                value_dim,
                key_dim,
                pad_slot_id,
                scatter_kv,
                weight.dtype == torch.float32,
            )
            num_tokens = batch * num_draft_tokens
            if scatter_kv:
                return (
                    q_out.view(num_tokens, num_heads, head_k_dim),
                    replay_k_layer,
                    replay_v_layer,
                )
            return (
                q_out.view(num_tokens, num_heads, head_k_dim),
                k_out.view(num_tokens, num_householder, num_heads, head_k_dim),
                v_out.view(num_tokens, num_householder, num_heads, head_v_dim),
            )

    block_n = 128 if (value_dim % 128 == 0 and key_dim % 128 == 0) else 64
    grid = (batch, triton.cdiv(dim, block_n))
    np2_statelen = next_power_of_2(state_len)
    np2_window_cols = next_power_of_2(num_draft_tokens + 2)

    _causal_conv1d_update_gdp_split_kernel[grid](
        x,
        weight,
        conv_state,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        v_out,
        k_out,
        q_out,
        batch,
        dim,
        num_draft_tokens,
        state_len,
        num_cache_lines,
        value_dim,
        key_dim,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        weight.stride(0),
        weight.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        conv_state_indices.stride(0),
        stride_inter_seq,
        stride_inter_step,
        stride_inter_dim,
        stride_inter_win,
        intermediate_state_indices.stride(0),
        v_out.stride(0),
        v_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        pad_slot_id=pad_slot_id,
        DEDUP_CONV_WINDOW=dedup_conv_window,
        NP2_STATELEN=np2_statelen,
        NP2_WINDOW_COLS=np2_window_cols,
        BLOCK_N=block_n,
        SCATTER_KV_BY_INTER_IDX=scatter_kv,
        num_warps=4,
    )

    num_tokens = batch * num_draft_tokens
    if scatter_kv:
        return (
            q_out.view(num_tokens, num_heads, head_k_dim),
            replay_k_layer,
            replay_v_layer,
        )
    return (
        q_out.view(num_tokens, num_heads, head_k_dim),
        k_out.view(num_tokens, num_householder, num_heads, head_k_dim),
        v_out.view(num_tokens, num_householder, num_heads, head_v_dim),
    )
