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
"""Unit tests for draft-only scalar Fp8ShadowLMHead."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sglang.srt.models.nemotron_shortcut_mtp import (
    Fp8ShadowLMHead,
    maybe_build_fp8_shadow_lm_head,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestFp8ShadowLMHead(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("SM90+ required for FP8 scaled_mm")
        self.device = torch.device("cuda:0")

    def test_scalar_fp8_shadow_lm_head_accuracy_and_pointer_stability(self):
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(7)
        src = torch.nn.Linear(1024, 2048, bias=False, dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            src.weight.copy_(
                torch.randn(
                    (2048, 1024), dtype=torch.bfloat16, device=dev, generator=gen
                )
                * 0.02
            )
        head = Fp8ShadowLMHead(src)
        self.assertEqual(tuple(head.w_scale_scalar.shape), (1,))
        ptr_w = head.w_fp8.data_ptr()
        ptr_s = head.w_scale_scalar.data_ptr()
        head.requantize()
        self.assertEqual(head.w_fp8.data_ptr(), ptr_w)
        self.assertEqual(head.w_scale_scalar.data_ptr(), ptr_s)

        x = torch.randn((16, 1024), dtype=torch.bfloat16, device=dev, generator=gen)
        ref = torch.nn.functional.linear(x, src.weight).float()
        out = head.quant_method.apply(head, x).float()
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), ref.flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.995)

    def test_disabled_in_deterministic_mode(self):
        src = torch.nn.Linear(
            1024, 2048, bias=False, dtype=torch.bfloat16, device=self.device
        )
        with patch(
            "sglang.srt.models.nemotron_shortcut_mtp.batch_invariant_or_deterministic",
            return_value=True,
        ):
            self.assertIsNone(maybe_build_fp8_shadow_lm_head(src))


if __name__ == "__main__":
    unittest.main()
