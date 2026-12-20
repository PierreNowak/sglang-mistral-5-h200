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
"""Unit tests for Sparse-MQA zig-zag SP indexer sharding and union verify."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.layers.attention.sparse_mqa_backend import (
    _zigzag_reassemble_rows,
    _zigzag_row_ranges,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="stage-b", runner_config="1-gpu-large")


class TestSparseMqaZigZagSharding(CustomTestCase):
    def test_zigzag_reassembly_exact_all_shapes(self) -> None:
        for tp_size in (2, 4, 8):
            for num_rows in (
                tp_size * 64,
                tp_size * 64 + 1,
                tp_size * 128,
                tp_size * 128 + 7,
                tp_size * 256 - 3,
                4096,
                6511,
            ):
                src = torch.arange(num_rows * 16, dtype=torch.int32).view(num_rows, 16)
                per_rank = []
                for r in range(tp_size):
                    half, a0, a1, b0, b1 = _zigzag_row_ranges(num_rows, r, tp_size)
                    loc = torch.full((2, half, 16), -1, dtype=torch.int32)
                    if a0 < a1:
                        loc[0, : a1 - a0] = src[a0:a1]
                    if b0 < b1:
                        loc[1, : b1 - b0] = src[b0:b1]
                    per_rank.append(loc.view(2 * half, 16))
                gathered = torch.cat(per_rank, dim=0)
                got = _zigzag_reassemble_rows(gathered, num_rows, tp_size)
                self.assertTrue(
                    torch.equal(got, src),
                    f"Zig-zag mismatch for tp={tp_size}, num_rows={num_rows}",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_union_verify_h16_matches_split_fwd(self) -> None:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
            _jit_sparse_mqa_union_bitplane,
            triton_sparse_mqa_fp8_fwd,
            triton_sparse_mqa_fp8_union_verify_fwd,
        )

        torch.manual_seed(42)
        dev = torch.device("cuda")
        head_dim = 256
        page_size = 64
        kv_len = 4096
        kv_pages = kv_len // page_size
        topk = 512
        k_tok = 4
        h_q = 16

        for bs in (1, 4, 16):
            s_q = bs * k_tok
            max_slots = bs * kv_len + 128
            kv = torch.empty((max_slots, 1, 528), dtype=torch.uint8, device=dev)
            kv[:, 0, :512] = (
                (torch.randn((max_slots, 512), device=dev) * 0.5)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            scales = torch.full((max_slots, 4), 0.1, dtype=torch.float32, device=dev)
            kv[:, 0, 512:528] = scales.view(torch.uint8)

            page_table = torch.arange(
                bs * kv_pages, dtype=torch.int32, device=dev
            ).view(bs, kv_pages)
            seq_lens = torch.full((bs,), kv_len, dtype=torch.int32, device=dev)
            inv_page = torch.full(
                ((max_slots // page_size) + 4,), -1, dtype=torch.int32, device=dev
            )
            _jit_sparse_mqa_union_bitplane().build_inv_page(
                page_table, seq_lens, inv_page
            )

            perm = torch.randperm(kv_len, device=dev, dtype=torch.int32)
            slots = torch.empty((s_q, topk), dtype=torch.int32, device=dev)
            n_common = 420
            n_extra = topk - n_common
            for b in range(bs):
                off = b * kv_len
                common = perm[:n_common] + off
                for k in range(k_tok):
                    extra = (
                        perm[n_common + k * n_extra : n_common + (k + 1) * n_extra]
                        + off
                    )
                    slots[b * k_tok + k] = torch.cat([common, extra])

            q = (
                torch.randn((s_q, h_q, head_dim), dtype=torch.bfloat16, device=dev)
                * 0.2
            )
            topk_lens = torch.full((s_q,), topk, dtype=torch.int32, device=dev)
            sm_scale = head_dim**-0.5

            out_ref = torch.empty_like(q)
            triton_sparse_mqa_fp8_fwd(
                q, kv, slots.unsqueeze(1), sm_scale, None, topk_lens, out_ref
            )
            out_u = torch.empty_like(q)
            triton_sparse_mqa_fp8_union_verify_fwd(
                q,
                kv,
                slots,
                inv_page,
                page_table,
                seq_lens,
                sm_scale,
                topk_lens,
                out_u,
            )
            max_diff = (out_u.float() - out_ref.float()).abs().max().item()
            self.assertLess(
                max_diff,
                2e-3,
                f"H={h_q} bs={bs} union verify max_diff={max_diff:.4e}",
            )


if __name__ == "__main__":
    unittest.main()
