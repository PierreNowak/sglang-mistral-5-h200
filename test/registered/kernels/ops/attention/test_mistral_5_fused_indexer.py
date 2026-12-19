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
"""Unit tests for Mistral 5 SM90 fused Sparse-MQA indexer kernels."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.dsa.sparse_mqa_store import (
    layernorm_triton,
    quant_and_pad_index_q_and_k_norm_triton,
    quant_and_pad_index_q_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestMistral5FusedIndexer(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_layernorm_triton_parity(self) -> None:
        torch.manual_seed(11)
        device = torch.device("cuda")
        for hidden in (128, 3072, 5632):
            w = torch.randn(hidden, dtype=torch.bfloat16, device=device)
            b = torch.randn(hidden, dtype=torch.bfloat16, device=device)
            for m in (0, 1, 4, 16, 64):
                x = torch.randn(m, hidden, dtype=torch.bfloat16, device=device)
                ref = F.layer_norm(x, (hidden,), w, b, 1e-5)
                got = layernorm_triton(x, w, b, 1e-5)
                self.assertEqual(got.shape, ref.shape)
                self.assertEqual(got.dtype, ref.dtype)
                if m > 0:
                    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)

    def test_quant_and_pad_index_q_and_k_norm_parity(self) -> None:
        torch.manual_seed(23)
        device = torch.device("cuda")
        head_dim = 128
        padded_heads = 32
        for n_heads in (4, 8):
            k_w = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
            k_b = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
            w_scale = float((head_dim * n_heads) ** -0.5)
            for m in (0, 1, 4, 16, 64):
                q = torch.randn(
                    m, n_heads, head_dim, dtype=torch.bfloat16, device=device
                )
                packed = torch.randn(m, 144, dtype=torch.bfloat16, device=device)
                k_in = packed[:, :head_dim]
                weights = packed[:, head_dim : head_dim + n_heads]

                ref_q, ref_w = quant_and_pad_index_q_triton(
                    q, weights, weights_scale=w_scale, padded_heads=padded_heads
                )
                ref_k = F.layer_norm(k_in, (head_dim,), k_w, k_b, 1e-5)

                got_q, got_w, got_k = quant_and_pad_index_q_and_k_norm_triton(
                    q,
                    weights,
                    k_in,
                    k_weight=k_w,
                    k_bias=k_b,
                    k_eps=1e-5,
                    weights_scale=w_scale,
                    padded_heads=padded_heads,
                )
                self.assertTrue(
                    torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
                )
                self.assertTrue(torch.equal(got_w, ref_w))
                if m > 0:
                    torch.testing.assert_close(got_k, ref_k, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
