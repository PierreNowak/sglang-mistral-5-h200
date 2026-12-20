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
"""Fused Triton soft-clamped squared ReLU activation."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    clamp_scale,
    inv_clamp_scale,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # Match eager: clamp_scale * tanh(x / clamp_scale) -> model dtype -> relu^2.
    z = x * inv_clamp_scale
    e2z = tl.exp(2.0 * tl.clamp(z, -20.0, 20.0))
    th = (e2z - 1.0) / (e2z + 1.0)
    clamped = (clamp_scale * th).to(out_ptr.dtype.element_ty).to(tl.float32)
    r = tl.maximum(clamped, 0.0)
    y = (r * r).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, y, mask=mask)


def clamped_relu2_triton(
    x: torch.Tensor,
    clamp_value: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Triton ``relu((c * tanh(x.float() / c)).to(dtype)) ** 2``.

    Safely handles ``x.numel() == 0`` and optional preallocated ``out``.
    """
    n = x.numel()
    if out is None:
        target = torch.empty_like(x)
        copy_back = False
    elif out.is_contiguous():
        target = out
        copy_back = False
    else:
        target = torch.empty_like(out)
        copy_back = True
    if n == 0:
        return out if out is not None else target
    xc = x.contiguous()
    block = 1024
    c = float(clamp_value)
    _clamped_relu2_kernel[(triton.cdiv(n, block),)](
        xc,
        target,
        n,
        c,
        1.0 / c,
        BLOCK=block,
        num_warps=4,
    )
    if copy_back:
        assert out is not None
        out.copy_(target)
        return out
    return target
