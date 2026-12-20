# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_sm90_mxfp8_w8a16_gemm(k: int, n: int, use_pdl: bool) -> Module:
    args = make_cpp_args(k, n, use_pdl)
    return load_jit(
        "sm90_mxfp8_w8a16_gemm",
        *args,
        cuda_files=["gemm/sm90_mxfp8_w8a16_gemm.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::SM90Mxfp8W8A16GemmKernel<{args}>::run",
            ),
        ],
    )


def sm90_mxfp8_w8a16_gemm(
    mat_a: torch.Tensor,
    mat_b_fp8: torch.Tensor,
    scales_u8: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Mode-A SM90 W8A16 GEMM on native MXFP8 (E4M3 + [N, K/32] UE8M0 scales)."""
    m, k = mat_a.shape
    n, k_b = mat_b_fp8.shape
    assert k == k_b and k % 128 == 0 and n % 16 == 0
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=mat_a.device)
    if scales_u8.dtype != torch.uint8:
        scales_u8 = scales_u8.view(torch.uint8)
    module = _jit_sm90_mxfp8_w8a16_gemm(k, n, is_arch_support_pdl())
    module.run(mat_a, mat_b_fp8, scales_u8, out)
    return out
