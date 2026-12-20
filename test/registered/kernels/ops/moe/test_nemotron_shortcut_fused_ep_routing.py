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
"""Unit tests for fused EP-local Nemotron Shortcut routing and strided fc2 tiny_gemm."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
    nemotron_shortcut_sigmoid_topk_triton,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    _map_topk_ids_to_local_experts,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestNemotronShortcutFusedEpRouting(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_ep_local_and_scaling_bitwise_parity(self) -> None:
        torch.manual_seed(42)
        device = torch.device("cuda")
        num_experts = 512
        top_k = 10
        scale = 3.16
        for bias_space in ("logit", "score"):
            for m in (0, 1, 4, 16, 64):
                logits = torch.randn(m, num_experts, dtype=torch.float32, device=device)
                bias = (
                    torch.randn(num_experts, dtype=torch.float32, device=device) * 0.1
                )
                ref_w, ref_ids = nemotron_shortcut_sigmoid_topk_triton(
                    gating_output=logits,
                    topk=top_k,
                    renormalize=True,
                    bias=bias,
                    bias_space=bias_space,
                )
                ref_w_scaled = ref_w * scale

                for ep_size in (4, 8):
                    n_local = num_experts // ep_size
                    for ep_rank in (0, ep_size - 1):
                        mapping = torch.full(
                            (num_experts,), -1, dtype=torch.int32, device=device
                        )
                        mapping[ep_rank * n_local : (ep_rank + 1) * n_local] = (
                            torch.arange(n_local, dtype=torch.int32, device=device)
                        )
                        ref_local = _map_topk_ids_to_local_experts(ref_ids, mapping)
                        fused_w, fused_ids = nemotron_shortcut_sigmoid_topk_triton(
                            gating_output=logits,
                            topk=top_k,
                            renormalize=True,
                            bias=bias,
                            bias_space=bias_space,
                            routed_scaling_factor=scale,
                            ep_start=ep_rank * n_local,
                            ep_end=(ep_rank + 1) * n_local,
                        )
                        self.assertEqual(fused_ids.dtype, torch.int32)
                        self.assertEqual(fused_w.dtype, torch.float32)
                        self.assertTrue(torch.equal(fused_ids, ref_local))
                        self.assertTrue(torch.equal(fused_w, ref_w_scaled))

    def test_padded_row_masking_bitwise_parity(self) -> None:
        torch.manual_seed(7)
        device = torch.device("cuda")
        m, num_experts, top_k = 16, 512, 10
        logits = torch.randn(m, num_experts, dtype=torch.float32, device=device)
        bias = torch.randn(num_experts, dtype=torch.float32, device=device) * 0.1
        non_padded = torch.tensor([6], dtype=torch.int32, device=device)

        ref_w, ref_ids = nemotron_shortcut_sigmoid_topk_triton(
            gating_output=logits,
            topk=top_k,
            renormalize=True,
            bias=bias,
            bias_space="logit",
            routed_scaling_factor=3.16,
            ep_start=128,
            ep_end=256,
        )
        ref_ids[6:] = -1

        fused_w, fused_ids = nemotron_shortcut_sigmoid_topk_triton(
            gating_output=logits,
            topk=top_k,
            renormalize=True,
            bias=bias,
            bias_space="logit",
            routed_scaling_factor=3.16,
            ep_start=128,
            ep_end=256,
            num_token_non_padded=non_padded,
        )
        self.assertTrue(torch.equal(fused_ids, ref_ids))
        self.assertTrue(torch.equal(fused_w, ref_w))

    def test_strided_fc2_slice_matches_contiguous_tiny_gemm(self) -> None:
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("SM90+ required for tiny_gemm MMA")
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        torch.manual_seed(99)
        device = torch.device("cuda")
        normed = torch.randn(4, 1536, dtype=torch.bfloat16, device=device)
        w = torch.randn(5632, 384, dtype=torch.bfloat16, device=device)
        for rank in range(4):
            s = rank * 384
            x_view = normed[:, s : s + 384]
            self.assertFalse(x_view.is_contiguous())
            self.assertEqual(x_view.data_ptr() % 32, 0)
            out_view = tiny_gemm_bf16(x_view, w)
            out_contig = tiny_gemm_bf16(x_view.contiguous(), w)
            self.assertTrue(torch.equal(out_view, out_contig))


if __name__ == "__main__":
    unittest.main()
