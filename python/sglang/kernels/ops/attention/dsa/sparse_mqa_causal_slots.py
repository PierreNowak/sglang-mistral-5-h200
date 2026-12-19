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
"""Fused Triton causal KV-slot gather for Sparse-MQA when ``max_ctx <= index_topk``.

When every query row in a non-speculative extend batch has at most
``index_topk`` causal keys, every causal key ``0 .. context_len - 1`` is kept.
Gathering those slots directly from ``req_to_token`` in a single Triton launch
produces the exact causal KV slot set (``-1`` padded past ``context_len``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_mqa_causal_slots_kernel(
    req_to_token_ptr,
    req_pool_indices_ptr,
    requests_ptr,
    context_lens_ptr,
    slots_ptr,
    stride_req: tl.int64,
    stride_slots: tl.int64,
    INDEX_TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_tile = tl.program_id(1).to(tl.int64)
    offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    in_bounds = offs < INDEX_TOPK

    req_idx = tl.load(requests_ptr + row).to(tl.int64)
    pool_row = tl.load(req_pool_indices_ptr + req_idx).to(tl.int64)
    ctx_len = tl.load(context_lens_ptr + row).to(tl.int64)

    valid = in_bounds & (offs < ctx_len)
    vals = tl.load(
        req_to_token_ptr + pool_row * stride_req + offs,
        mask=valid,
        other=-1,
    )
    tl.store(slots_ptr + row * stride_slots + offs, vals, mask=in_bounds)


def sparse_mqa_causal_slots_triton(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    requests: torch.Tensor,
    context_lens: torch.Tensor,
    index_topk: int,
) -> torch.Tensor:
    """Gather exact causal KV slots ``int32 [num_rows, index_topk]`` (``-1`` padded)."""
    num_rows = requests.shape[0]
    slots = torch.empty(
        (num_rows, index_topk), dtype=torch.int32, device=requests.device
    )
    if num_rows == 0:
        return slots
    block_k = min(256, triton.next_power_of_2(index_topk))
    grid = (num_rows, triton.cdiv(index_topk, block_k))
    _sparse_mqa_causal_slots_kernel[grid](
        req_to_token,
        req_pool_indices,
        requests,
        context_lens,
        slots,
        req_to_token.stride(0),
        slots.stride(0),
        INDEX_TOPK=index_topk,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return slots
