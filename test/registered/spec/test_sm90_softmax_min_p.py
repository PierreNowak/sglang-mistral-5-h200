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
"""Unit tests for SM90 cluster-launch JIT softmax + fused min_p renorm."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.layers.sampling_renorm import min_p_renorm_prob
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _ref_softmax_min_p(
    logits: torch.Tensor,
    temperatures: torch.Tensor | None,
    min_ps: torch.Tensor | None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    x = logits.float()
    if temperatures is not None:
        t = temperatures.repeat_interleave(rows_per_request, dim=0)
        x = x / t[:, None]
    probs = torch.softmax(x, dim=-1)
    if min_ps is not None:
        mp = min_ps.repeat_interleave(rows_per_request, dim=0)
        probs = min_p_renorm_prob(probs, mp)
    return probs


class TestSM90SoftmaxMinP(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        major, _ = torch.cuda.get_device_capability()
        if major not in (9, 10):
            self.skipTest("Hopper (SM90) or Blackwell (SM100) required")

    def test_softmax_fused_min_p_accuracy_and_determinism(self) -> None:
        from sglang.kernels.ops.sampling import softmax as sampling_softmax

        torch.manual_seed(0)
        vocab = 262144
        for dtype in (torch.float32, torch.bfloat16):
            for bs, rpr in ((1, 4), (4, 4), (16, 4)):
                rows = bs * rpr
                logits = torch.randn(rows, vocab, dtype=dtype, device="cuda") * 2.5
                temps = torch.linspace(0.7, 1.3, bs, dtype=torch.float32, device="cuda")
                # Mix min_p=0.0 and min_p=0.005 in the same batch when bs > 1.
                min_ps = torch.full((bs,), 0.005, dtype=torch.float32, device="cuda")
                if bs > 1:
                    min_ps[0] = 0.0
                ref = _ref_softmax_min_p(logits, temps, min_ps, rows_per_request=rpr)
                out1 = sampling_softmax(
                    logits,
                    temperatures=temps,
                    min_ps=min_ps,
                    rows_per_request=rpr,
                )
                out2 = sampling_softmax(
                    logits,
                    temperatures=temps,
                    min_ps=min_ps,
                    rows_per_request=rpr,
                )
                # Bitwise deterministic across repeated launches.
                self.assertTrue(torch.equal(out1, out2))
                # Probabilities sum to 1 per row.
                row_sums = out1.sum(dim=-1)
                self.assertLess((row_sums - 1.0).abs().max().item(), 1e-5)
                # Close to PyTorch fp32 reference.
                max_diff = (out1 - ref).abs().max().item()
                self.assertLess(
                    max_diff,
                    2e-5,
                    f"dtype={dtype} bs={bs} rpr={rpr} max_diff={max_diff}",
                )

    def test_softmax_min_p_partial_neg_inf_warps(self) -> None:
        from sglang.kernels.ops.sampling import softmax as sampling_softmax

        # Exercise locally-empty warps inside a non-empty cluster row.
        vocab = 262144
        logits = torch.full(
            (4, vocab), float("-inf"), dtype=torch.float32, device="cuda"
        )
        logits[:, 0:32] = torch.linspace(1.0, 5.0, 32, device="cuda")
        min_ps = torch.tensor([0.05], dtype=torch.float32, device="cuda")
        ref = _ref_softmax_min_p(logits, None, min_ps, rows_per_request=4)
        out = sampling_softmax(logits, None, min_ps=min_ps, rows_per_request=4)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess((out - ref).abs().max().item(), 1e-5)

    def test_softmax_sample_sm90(self) -> None:
        from sglang.kernels.ops.sampling import (
            can_softmax_min_p,
            can_softmax_sample,
        )
        from sglang.kernels.ops.sampling import softmax as sampling_softmax
        from sglang.kernels.ops.sampling import (
            softmax_sample,
        )

        # Cross-vocab SM90 coverage: Llama-128K, DeepSeek-129K, Qwen-152K, Mistral5-262K.
        torch.manual_seed(42)
        for vocab in (128256, 129280, 152064, 262144):
            self.assertTrue(can_softmax_sample(vocab))
            logits = torch.randn(4, vocab, dtype=torch.float32, device="cuda")
            self.assertTrue(can_softmax_min_p(logits))
            temps = torch.ones(4, dtype=torch.float32, device="cuda")
            top_ks = torch.ones(4, dtype=torch.int32, device="cuda")
            probs, topk_p, topk_idx = softmax_sample(logits, temps, top_ks=top_ks)
            ref = torch.softmax(logits, dim=-1)
            self.assertLess((probs - ref).abs().max().item(), 1e-5)
            self.assertTrue(torch.equal(topk_idx.squeeze(-1), logits.argmax(dim=-1)))
            expected_p = probs.gather(1, topk_idx)
            self.assertLess((topk_p - expected_p).abs().max().item(), 1e-6)

        # Adversarial min_p boundary test (SM-4): tokens placed well above, well below,
        # and near log(min_p) around the peak.
        vocab = 262144
        min_p = 0.005
        logits_b = torch.full((4, vocab), -20.0, dtype=torch.float32, device="cuda")
        logits_b[:, 0] = 0.0
        import math

        thr = math.log(min_p)
        logits_b[:, 1] = thr + 0.01  # clearly kept
        logits_b[:, 2] = thr - 0.01  # clearly dropped
        min_ps = torch.full((1,), min_p, dtype=torch.float32, device="cuda")
        got_b = sampling_softmax(logits_b, None, min_ps=min_ps, rows_per_request=4)
        self.assertTrue((got_b[:, 1] > 0.0).all())
        self.assertTrue((got_b[:, 2] == 0.0).all())
        ref_b = _ref_softmax_min_p(logits_b, None, min_ps, rows_per_request=4)
        self.assertLess((got_b - ref_b).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
