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
"""Single-pass bitwise-identical Triton kernel for GDP verify state seeding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _seed_gdp_verify_states_kernel(
    src_ptr,
    dst_ptr,
    src_idx_ptr,
    dst_idx_ptr,
    src_stride,
    dst_stride,
    row_elems,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    s_row = tl.load(src_idx_ptr + b).to(tl.int64)
    d_row = tl.load(dst_idx_ptr + b).to(tl.int64)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < row_elems
    vals = tl.load(src_ptr + s_row * src_stride + offs, mask=mask)
    tl.store(dst_ptr + d_row * dst_stride + offs, vals, mask=mask)


def seed_gdp_verify_states_triton(
    ssm_states: torch.Tensor,
    flat: torch.Tensor,
    slots_clamped: torch.Tensor,
    base: torch.Tensor,
) -> None:
    """Single-launch bitwise-identical copy for ``flat[base] = ssm_states[slots_clamped]``.

    Safely early-returns when ``base.shape[0] == 0``.
    """
    batch = int(base.shape[0])
    if batch == 0:
        return
    assert ssm_states.is_contiguous() and flat.is_contiguous(), (
        "seed_gdp_verify_states_triton requires contiguous ssm_states and flat scratch"
    )
    row_elems = int(ssm_states[0].numel())
    if row_elems == 0:
        return
    block = 1024
    num_chunks = (row_elems + block - 1) // block
    _seed_gdp_verify_states_kernel[(batch, num_chunks)](
        ssm_states,
        flat,
        slots_clamped.contiguous(),
        base.contiguous(),
        ssm_states.stride(0),
        flat.stride(0),
        row_elems,
        BLOCK=block,
        num_warps=4,
    )
