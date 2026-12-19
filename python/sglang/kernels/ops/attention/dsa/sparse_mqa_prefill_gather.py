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
"""Triton gather/plan helpers for SM90 contiguous prefill Sparse-MQA.

During long-context prefill (e.g. 8K chunk at 80K context), running paged MQA
logits + top-k in 132-row chunks launches 124+ kernels per layer, and running
FP8 sparse-MQA attention dequantizes the same FP8 KV rows inside the inner loop
for every query token.

Instead, for eager non-speculative extend batches we:
1. Gather the batch's active KV slot IDs once per forward across all layers.
2. Per layer, gather paged FP8 index keys into contiguous ``(k_fp8, k_scale)``
   and score with DeepGEMM's contiguous ``fp8_mqa_logits`` + ``top_k_ragged_transform``
   in large query chunks (1-6 launches instead of 62+).
3. Dequantize the active FP8 KV rows into a contiguous BF16 workspace once per
   layer via ``triton_sparse_mqa_fp8_gather_bf16`` and attend with BF16
   ``triton_sparse_mqa_fwd``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_INDEX_PAGE = 64
_INDEX_HEAD_DIM = 128
_FP8_INDEX_KEY_BYTES = 132


@triton.jit
def _gather_req_kv_slots_kernel(
    req_to_token_ptr,  # [max_reqs, max_ctx] int32
    req_pool_ptr,  # [B] int32
    ws_starts_ptr,  # [B] int32
    seq_lens_ptr,  # [B] int32
    out_slots_ptr,  # [total_kv] int32
    stride_r2t_row: tl.int64,
    BLOCK_N: tl.constexpr,
):
    req_idx = tl.program_id(0)
    tile_idx = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < seq_len
    if tl.sum(mask.to(tl.int32), axis=0) == 0:
        return
    req_pool_id = tl.load(req_pool_ptr + req_idx).to(tl.int64)
    ws_start = tl.load(ws_starts_ptr + req_idx).to(tl.int64)
    slots = tl.load(
        req_to_token_ptr + req_pool_id * stride_r2t_row + offs.to(tl.int64),
        mask=mask,
        other=0,
    )
    tl.store(out_slots_ptr + ws_start + offs.to(tl.int64), slots, mask=mask)


def gather_req_kv_slots_triton(
    req_to_token: torch.Tensor,
    req_pool_i32: torch.Tensor,
    ws_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    total_kv: int,
    max_seq_len: int,
) -> torch.Tensor:
    """Flatten ``req_to_token[req_pool_i32[b], :seq_lens[b]]`` into ``int32[total_kv]``."""
    out = torch.empty((total_kv,), dtype=torch.int32, device=req_to_token.device)
    if total_kv == 0 or max_seq_len == 0:
        return out
    block_n = 256
    grid = (req_pool_i32.shape[0], triton.cdiv(max_seq_len, block_n))
    _gather_req_kv_slots_kernel[grid](
        req_to_token,
        req_pool_i32,
        ws_starts,
        seq_lens,
        out,
        req_to_token.stride(0),
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


@triton.jit
def _gather_paged_index_k_fp8_kernel(
    buf_u8_ptr,  # [num_pages, 64 * 132] uint8
    buf_f32_ptr,  # same storage viewed as float32
    kv_slots_ptr,  # [total_kv] int32
    k_out_u8_ptr,  # [total_kv, 128] uint8 (float8_e4m3fn storage)
    s_out_f32_ptr,  # [total_kv] float32
    total_kv: tl.int32,
    stride_buf_page_u8: tl.int64,
    stride_buf_page_f32: tl.int64,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE_F32_OFF: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= total_kv:
        return
    slot_id = tl.load(kv_slots_ptr + tok).to(tl.int64)
    page = slot_id // PAGE_SIZE
    in_page = slot_id % PAGE_SIZE

    cols = tl.arange(0, HEAD_DIM)
    k_vals = tl.load(
        buf_u8_ptr + page * stride_buf_page_u8 + in_page * HEAD_DIM + cols
    )
    tl.store(k_out_u8_ptr + tok * HEAD_DIM + cols, k_vals)

    scale = tl.load(
        buf_f32_ptr + page * stride_buf_page_f32 + SCALE_F32_OFF + in_page
    )
    tl.store(s_out_f32_ptr + tok, scale)


def gather_paged_index_k_fp8_triton(
    index_k_buf: torch.Tensor,
    kv_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather paged FP8 index keys into contiguous ``(k_fp8 [N, 128], k_scale [N])``."""
    total_kv = kv_slots.shape[0]
    k_out = torch.empty(
        (total_kv, _INDEX_HEAD_DIM),
        dtype=torch.float8_e4m3fn,
        device=index_k_buf.device,
    )
    s_out = torch.empty((total_kv,), dtype=torch.float32, device=index_k_buf.device)
    if total_kv == 0:
        return k_out, s_out
    buf_u8 = index_k_buf.contiguous()
    buf_f32 = buf_u8.view(torch.float32)
    _gather_paged_index_k_fp8_kernel[(total_kv,)](
        buf_u8,
        buf_f32,
        kv_slots,
        k_out.view(torch.uint8),
        s_out,
        total_kv,
        buf_u8.stride(0),
        buf_u8.stride(0) // 4,
        PAGE_SIZE=_INDEX_PAGE,
        HEAD_DIM=_INDEX_HEAD_DIM,
        SCALE_F32_OFF=(_INDEX_PAGE * _INDEX_HEAD_DIM) // 4,
        num_warps=2,
    )
    return k_out, s_out


@triton.jit
def _build_ws_causal_slots_kernel(
    ws_starts_ptr,  # [B] int32
    row_reqs_ptr,  # [num_rows] int32
    context_lens_ptr,  # [num_rows] int32
    out_slots_ptr,  # [num_rows, index_topk] int32
    index_topk: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    offs = tile * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < index_topk
    req = tl.load(row_reqs_ptr + row).to(tl.int64)
    ctx_len = tl.load(context_lens_ptr + row)
    ws_start = tl.load(ws_starts_ptr + req)
    vals = tl.where(offs < ctx_len, ws_start + offs, -1)
    tl.store(out_slots_ptr + row * index_topk + offs, vals, mask=mask)


def build_ws_causal_slots_triton(
    ws_starts: torch.Tensor,
    row_reqs: torch.Tensor,
    context_lens: torch.Tensor,
    index_topk: int,
) -> torch.Tensor:
    """Workspace-local causal slots ``[num_rows, index_topk]`` for ``max_ctx <= index_topk``."""
    num_rows = row_reqs.shape[0]
    out = torch.empty((num_rows, index_topk), dtype=torch.int32, device=row_reqs.device)
    if num_rows == 0:
        return out
    block_k = 256
    grid = (num_rows, triton.cdiv(index_topk, block_k))
    _build_ws_causal_slots_kernel[grid](
        ws_starts,
        row_reqs,
        context_lens,
        out,
        index_topk=index_topk,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out
