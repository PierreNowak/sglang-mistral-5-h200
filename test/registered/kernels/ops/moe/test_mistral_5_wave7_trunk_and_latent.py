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
"""Unit tests for Wave 7 Mistral 5 SM90 trunk tiny_gemm and strided fc2 linear."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.nemotron_shortcut import _tp_bf16_linear_max_tokens
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestMistral5Wave7TrunkAndLatent(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_strided_fc2_slice_matches_contiguous(self) -> None:
        torch.manual_seed(3)
        device = torch.device("cuda")
        w = torch.randn(5632, 384, dtype=torch.bfloat16, device=device) * 0.05
        for m in (4, 64, 256):
            normed = torch.randn(m, 1536, dtype=torch.bfloat16, device=device) * 0.1
            for rank in range(4):
                x_slice = normed[:, rank * 384 : (rank + 1) * 384]
                out_strided = F.linear(x_slice, w)
                out_contig = F.linear(x_slice.contiguous(), w)
                torch.testing.assert_close(
                    out_strided, out_contig, atol=1e-3, rtol=1e-3
                )

    def test_tiny_gemm_matches_cublas_on_trunk_shapes(self) -> None:
        torch.manual_seed(5)
        device = torch.device("cuda")
        for n, k, m in (
            (1792, 5632, 4),
            (896, 5632, 16),
            (5632, 640, 16),
            (5632, 1792, 4),
        ):
            x = torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.1
            w = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.05
            out_tiny = tiny_gemm_bf16(x, w)
            out_ref = F.linear(x, w)
            torch.testing.assert_close(out_tiny, out_ref, atol=2e-2, rtol=2e-2)

    def test_tp_bf16_linear_max_tokens_excludes_non_mistral5(self) -> None:
        fake_linear = SimpleNamespace(
            quant_method=UnquantizedLinearMethod(),
            bias=None,
            weight=torch.empty(1792, 5632, dtype=torch.bfloat16),
        )
        non_m5_cfg = SimpleNamespace(model_type="nemotron_shortcut")
        self.assertEqual(
            _tp_bf16_linear_max_tokens(
                fake_linear, config=non_m5_cfg, max_tokens_cap=16
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
