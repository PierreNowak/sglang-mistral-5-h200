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
"""Unit tests for Sparse-MQA widened merge tiling and hoisted forward metadata."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
    _MERGE_BLOCK_DV,
    _sparse_mqa_merge_kernel,
    triton_sparse_mqa_fwd,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestSparseMqaFusionOps(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_widened_merge_bitwise_matches_128_tile(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda")
        head_dim = 256
        num_splits = 32
        for s_q, h_q, block_dv in ((1, 8, 16), (4, 8, 16), (16, 8, 32), (4, 16, 16)):
            mid_out = torch.randn(
                s_q, h_q, num_splits, head_dim, dtype=torch.float32, device=device
            )
            mid_lse = torch.randn(
                s_q, h_q, num_splits, dtype=torch.float32, device=device
            )
            mid_max = mid_lse - 0.5
            block_h = min(16, max(16, h_q))
            num_head_groups = (h_q + block_h - 1) // block_h

            def run_merge(dv_tile: int, warps: int):
                out = torch.empty(
                    s_q, h_q, head_dim, dtype=torch.bfloat16, device=device
                )
                max_l = torch.empty(s_q, h_q, dtype=torch.float32, device=device)
                lse = torch.empty(s_q, h_q, dtype=torch.float32, device=device)
                _sparse_mqa_merge_kernel[(s_q, num_head_groups, head_dim // dv_tile)](
                    mid_out,
                    mid_lse,
                    mid_max,
                    out,
                    max_l,
                    lse,
                    h_q,
                    mid_out.stride(0),
                    mid_out.stride(1),
                    mid_out.stride(2),
                    mid_lse.stride(0),
                    mid_lse.stride(1),
                    mid_lse.stride(2),
                    out.stride(0),
                    out.stride(1),
                    lse.stride(0),
                    lse.stride(1),
                    NUM_KV_SPLITS=num_splits,
                    BLOCK_H=block_h,
                    BLOCK_DV_TILE=dv_tile,
                    num_warps=warps,
                )
                return out, max_l, lse

            out_ref, max_ref, lse_ref = run_merge(_MERGE_BLOCK_DV, 4)
            out_new, max_new, lse_new = run_merge(block_dv, 2)
            self.assertTrue(torch.equal(out_new, out_ref))
            self.assertTrue(torch.equal(max_new, max_ref))
            self.assertTrue(torch.equal(lse_new, lse_ref))

    def test_triton_sparse_mqa_fwd_small_batch_uses_widened_merge(self) -> None:
        torch.manual_seed(17)
        device = torch.device("cuda")
        s_q, h_q, s_kv, topk = 4, 8, 512, 256
        q = torch.randn(s_q, h_q, 256, dtype=torch.bfloat16, device=device)
        kv = torch.randn(s_kv, 1, 512, dtype=torch.bfloat16, device=device)
        indices = torch.randint(
            0, s_kv, (s_q, 1, topk), dtype=torch.int32, device=device
        )
        topk_len = torch.full((s_q,), topk, dtype=torch.int32, device=device)
        out, max_l, lse = triton_sparse_mqa_fwd(
            q, kv, indices, sm_scale=256**-0.5, topk_length=topk_len
        )
        self.assertEqual(tuple(out.shape), (s_q, h_q, 256))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(lse).all())
        self.assertTrue(torch.isfinite(max_l).all())


if __name__ == "__main__":
    unittest.main()
