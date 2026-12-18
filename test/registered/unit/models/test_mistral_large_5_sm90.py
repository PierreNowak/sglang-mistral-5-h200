"""Hopper (SM90) enablement tests for Mistral 5 (NemoChonk) on top of #59290:
SM90 capability gate, Mxfp8DequantBf16LinearMethod, Humming W4A16 MXFP4
dispatch, non-gated clamped_relu2 activation, SM90 launch defaults, and
SM100-only gating of FlashMLA sparse MQA."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.attention import flash_mla_interface  # noqa: E402
from sglang.srt.layers.moe.moe_runner.humming import HummingRunnerCore  # noqa: E402
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization.mistral5_mx import (  # noqa: E402
    Mistral5MxConfig,
    Mxfp4W4A8CuteDslMoEMethod,
    Mxfp4W4A16HummingMoEMethod,
    Mxfp8DequantBf16LinearMethod,
    _dequantize_mxfp8_to_bf16,
)
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    _check_clamped_relu2_backend,
    clamped_relu2,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestMistral5Sm90Enablement(CustomTestCase):
    def test_min_capability_allows_hopper(self):
        self.assertEqual(Mistral5MxConfig.get_min_capability(), 90)

    def test_sm90_selects_mxfp8_dequant_linear_and_humming_moe(self):
        from unittest.mock import MagicMock

        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        cfg = Mistral5MxConfig(mxfp8_modules=["model.layers.0.self_attn.o_proj"])
        dummy_linear = MagicMock(spec=LinearBase)
        with patch(
            "sglang.srt.layers.quantization.mistral5_mx.get_platform",
            return_value=SimpleNamespace(is_sm90=True),
        ):
            method = cfg.get_quant_method(
                dummy_linear, "model.layers.0.self_attn.o_proj"
            )
        self.assertIsInstance(method, Mxfp8DequantBf16LinearMethod)

        dummy_moe = MagicMock(spec=FusedMoE)
        with patch(
            "sglang.srt.layers.quantization.mistral5_mx.get_moe_runner_backend",
            return_value=MoeRunnerBackend.HUMMING,
        ):
            moe_method = cfg.get_quant_method(dummy_moe, "model.layers.0.mlp.experts")
        self.assertIsInstance(moe_method, Mxfp4W4A16HummingMoEMethod)

        with patch(
            "sglang.srt.layers.quantization.mistral5_mx.get_moe_runner_backend",
            return_value=MoeRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            cutedsl_method = cfg.get_quant_method(
                dummy_moe, "model.layers.0.mlp.experts"
            )
        self.assertIsInstance(cutedsl_method, Mxfp4W4A8CuteDslMoEMethod)

    def test_mxfp8_dequant_linear_method_exact_bf16_and_cleanup(self):
        torch.manual_seed(0)
        qweight = (torch.randn(4, 64) * 2.0).to(torch.float8_e4m3fn)
        # UE8M0 exponents: 125 (2^-2), 128 (2^1)
        scale_ue8m0 = torch.tensor(
            [[125, 128], [126, 127], [127, 125], [128, 126]], dtype=torch.uint8
        )
        expected = _dequantize_mxfp8_to_bf16(qweight, scale_ue8m0)
        self.assertEqual(expected.dtype, torch.bfloat16)

        layer = torch.nn.Module()
        method = Mxfp8DequantBf16LinearMethod()
        method.create_weights(
            layer=layer,
            input_size_per_partition=64,
            output_partition_sizes=[4],
            input_size=64,
            output_size=4,
            params_dtype=torch.bfloat16,
        )
        layer.weight.data.copy_(qweight)
        layer.weight_scale.data.copy_(scale_ue8m0)
        method.process_weights_after_loading(layer)
        self.assertFalse(hasattr(layer, "weight_scale"))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(layer.weight.data, expected))

    def test_humming_non_gated_clamped_relu2_matches_reference(self):
        from sglang.srt.layers.moe import MoeRunnerConfig

        core = HummingRunnerCore(
            MoeRunnerConfig(
                num_experts=4,
                num_local_experts=4,
                activation="relu2",
                is_gated=False,
                swiglu_limit=None,
                gemm1_clamp_limit=16.0,
            )
        )

        torch.manual_seed(7)
        x = torch.randn(8, 32, dtype=torch.bfloat16) * 20.0
        out = torch.empty_like(x)
        core.apply_activation(x, out)
        ref = clamped_relu2(x, 16.0)
        self.assertTrue(torch.equal(out, ref))

    def test_clamped_relu2_backend_accepts_humming(self):
        with patch(
            "sglang.srt.models.nemotron_shortcut.get_moe_runner_backend",
            return_value=MoeRunnerBackend.HUMMING,
        ):
            _check_clamped_relu2_backend()

    def test_has_sparse_mqa_false_on_sm90(self):
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            self.assertFalse(flash_mla_interface.has_sparse_mqa())

    def test_eagle_min_p_scheduler_guard_and_verify_path(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        for allowed in (
            SpeculativeAlgorithm.NONE,
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
        ):
            with self.subTest(allowed=allowed):
                self.assertIsNone(Scheduler._validate_spec_min_p(allowed, 0.005))

        for rejected in (
            SpeculativeAlgorithm.FROZEN_KV_MTP,
            SpeculativeAlgorithm.NGRAM,
        ):
            with self.subTest(rejected=rejected):
                err = Scheduler._validate_spec_min_p(rejected, 0.005)
                self.assertIsNotNone(err)
                self.assertIn("min_p is not supported", err)
                self.assertIn(rejected.name, err)
                self.assertIsNone(Scheduler._validate_spec_min_p(rejected, 0.0))


if __name__ == "__main__":
    unittest.main()
