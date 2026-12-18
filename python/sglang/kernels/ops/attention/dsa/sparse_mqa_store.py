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
"""Fused Triton kernels for Sparse-MQA FP8 indexer quantization and KV store.

- ``store_fp8_index_k_triton``: block-128 E4M3 + UE8M0 quantization of
  ``index_k`` ``[N, 128]`` directly into the paged FP8 index-key buffer
  ``[num_pages, 64 * 132]``.
- ``quant_and_pad_index_q_triton``: block-128 E4M3 + UE8M0 quantization of
  ``q`` ``[T, H, 128]``, head-weight scaling ``w * q_scale * weights_scale``,
  and zero-padding from ``H`` to ``padded_heads`` (32 or 64).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_INDEX_HEAD_DIM = 128
_INDEX_PAGE = 64


@triton.jit
def _store_fp8_index_k_kernel(
    index_k_ptr,
    loc_ptr,
    buf_fp8_ptr,
    buf_f32_ptr,
    stride_k_row: tl.int64,
    page_stride_bytes: tl.int64,
    page_stride_f32: tl.int64,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, HEAD_DIM)

    x = tl.load(index_k_ptr + row * stride_k_row + offs).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax * (1.0 / 448.0))))
    y = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)

    loc = tl.load(loc_ptr + row).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE

    val_offset = page * page_stride_bytes + slot * HEAD_DIM + offs
    tl.store(buf_fp8_ptr + val_offset, y)

    scale_offset = page * page_stride_f32 + (PAGE_SIZE * HEAD_DIM) // 4 + slot
    tl.store(buf_f32_ptr + scale_offset, scale)


def store_fp8_index_k_triton(
    buffer: torch.Tensor, loc: torch.Tensor, index_k: torch.Tensor
) -> None:
    """Quantize ``[N, 128]`` keys to E4M3 + UE8M0 and scatter into ``buffer``."""
    num_tokens = index_k.shape[0]
    if num_tokens == 0:
        return
    assert index_k.shape[1] == _INDEX_HEAD_DIM
    if index_k.stride(-1) != 1:
        index_k = index_k.contiguous()
    if loc.stride(0) != 1:
        loc = loc.contiguous()
    page_stride_bytes = buffer.shape[1]
    assert page_stride_bytes % 4 == 0
    buf_fp8 = buffer.view(torch.float8_e4m3fn).view(-1)
    buf_f32 = buffer.view(torch.float32).view(-1)
    _store_fp8_index_k_kernel[(num_tokens,)](
        index_k,
        loc,
        buf_fp8,
        buf_f32,
        index_k.stride(0),
        page_stride_bytes,
        page_stride_bytes // 4,
        HEAD_DIM=_INDEX_HEAD_DIM,
        PAGE_SIZE=_INDEX_PAGE,
        num_warps=4,
    )


@triton.jit
def _quant_and_pad_index_q_kernel(
    q_ptr,
    w_ptr,
    out_q_ptr,
    out_w_ptr,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_w_t: tl.int64,
    stride_oq_t: tl.int64,
    stride_oq_h: tl.int64,
    stride_ow_t: tl.int64,
    weights_scale,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, HEAD_DIM)
    oq_base = out_q_ptr + t * stride_oq_t + h * stride_oq_h + offs

    if h < N_HEADS:
        x = tl.load(q_ptr + t * stride_q_t + h * stride_q_h + offs).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
        scale = tl.exp2(tl.ceil(tl.log2(amax * (1.0 / 448.0))))
        y = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(oq_base, y)
        w = tl.load(w_ptr + t * stride_w_t + h).to(tl.float32)
        tl.store(out_w_ptr + t * stride_ow_t + h, w * scale * weights_scale)
    else:
        tl.store(oq_base, tl.zeros([HEAD_DIM], dtype=tl.float8e4nv))
        tl.store(out_w_ptr + t * stride_ow_t + h, tl.full([], 0.0, dtype=tl.float32))


def quant_and_pad_index_q_triton(
    q: torch.Tensor,
    weights: torch.Tensor,
    *,
    weights_scale: float,
    padded_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``q [T, H, 128]`` to E4M3+UE8M0, scale ``weights [T, H]``, and
    zero-pad heads to ``padded_heads`` in one Triton launch."""
    num_tokens, n_heads, head_dim = q.shape
    assert head_dim == _INDEX_HEAD_DIM
    out_q = torch.empty(
        (num_tokens, padded_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    out_w = torch.empty(
        (num_tokens, padded_heads),
        dtype=torch.float32,
        device=q.device,
    )
    if num_tokens == 0:
        return out_q, out_w
    if q.stride(-1) != 1:
        q = q.contiguous()
    if weights.stride(-1) != 1:
        weights = weights.contiguous()
    _quant_and_pad_index_q_kernel[(num_tokens, padded_heads)](
        q,
        weights,
        out_q,
        out_w,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        out_q.stride(0),
        out_q.stride(1),
        out_w.stride(0),
        float(weights_scale),
        N_HEADS=n_heads,
        HEAD_DIM=_INDEX_HEAD_DIM,
        num_warps=4,
    )
    return out_q, out_w
