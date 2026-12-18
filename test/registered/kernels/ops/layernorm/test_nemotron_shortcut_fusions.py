"""GPU unit tests for Nemotron Shortcut / Mistral 5 Triton fusions:
WideResidual read/dual-read/write+read+RMSNorm, sigmoid+bias Top-K routing
(logit and score bias spaces), clamped ReLU^2, M=0 Attn-DP idle safety,
and deterministic auto-fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.moe_runner.humming import HummingRunnerCore
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutSingleBranchLayer,
    NemotronShortcutWideResidualConnection,
    NemotronShortcutWideResidualRead,
    ShortcutMoELayer,
    clamped_relu2,
    route_logit_space,
    route_score_space,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(weight.dtype)


def _eager_clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    clamped = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(clamped))


class TestNemotronShortcutFusions(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Triton kernel tests")
        torch.manual_seed(0)
        self.device = torch.device("cuda")

    def test_wide_residual_read_and_dual_read_rmsnorm(self):
        from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
            wide_residual_dual_read_rmsnorm_triton,
            wide_residual_read_rmsnorm_triton,
        )

        num_streams = 3
        hidden_size = 512
        eps = 1e-6
        cfg = SimpleNamespace(
            wide_residual_num_streams=num_streams,
            wide_residual_retention_max_forget=0.1,
        )
        with torch.device(self.device):
            old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                read1 = NemotronShortcutWideResidualRead(cfg)
                read2 = NemotronShortcutWideResidualRead(cfg)
            finally:
                torch.set_default_dtype(old_dtype)
        read1.logit.data.normal_()
        read2.logit.data.normal_()
        w1 = torch.randn(hidden_size, device=self.device, dtype=torch.bfloat16)
        w2 = torch.randn(hidden_size, device=self.device, dtype=torch.bfloat16)

        for stream_dtype in (torch.float32, torch.bfloat16):
            for num_tokens in (0, 1, 7, 32):
                streams = torch.randn(
                    num_tokens,
                    num_streams * hidden_size,
                    device=self.device,
                    dtype=stream_dtype,
                )
                out1 = wide_residual_read_rmsnorm_triton(
                    streams=streams,
                    num_streams=num_streams,
                    read_logit=read1.logit,
                    norm_weight=w1,
                    eps=eps,
                )
                ref1 = _eager_rmsnorm(read1(streams), w1, eps)
                self.assertEqual(out1.shape, (num_tokens, hidden_size))
                self.assertEqual(out1.dtype, torch.bfloat16)
                if num_tokens > 0:
                    torch.testing.assert_close(out1, ref1, atol=2e-2, rtol=2e-2)

                d1, d2 = wide_residual_dual_read_rmsnorm_triton(
                    streams=streams,
                    num_streams=num_streams,
                    r1_logit=read1.logit,
                    w1=w1,
                    eps1=eps,
                    r2_logit=read2.logit,
                    w2=w2,
                    eps2=eps,
                )
                ref2 = _eager_rmsnorm(read2(streams), w2, eps)
                self.assertEqual(d1.shape, (num_tokens, hidden_size))
                self.assertEqual(d2.shape, (num_tokens, hidden_size))
                if num_tokens > 0:
                    torch.testing.assert_close(d1, ref1, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(d2, ref2, atol=2e-2, rtol=2e-2)

    def test_wide_residual_write_and_fused_write_read_rmsnorm(self):
        from sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual import (
            wide_residual_write_and_read_rmsnorm_triton,
            wide_residual_write_triton,
        )

        num_streams = 3
        hidden_size = 512
        eps = 1e-6
        cfg = SimpleNamespace(
            wide_residual_num_streams=num_streams,
            wide_residual_retention_max_forget=0.25,
        )
        with torch.device(self.device):
            old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                conn = NemotronShortcutWideResidualConnection(cfg)
                read_next = NemotronShortcutWideResidualRead(cfg)
            finally:
                torch.set_default_dtype(old_dtype)
        conn.read_logit.data.normal_()
        conn.write_logit.data.normal_()
        conn.retention_logit.data.normal_()
        read_next.logit.data.normal_()
        w1 = torch.randn(hidden_size, device=self.device, dtype=torch.bfloat16)
        w2 = torch.randn(hidden_size, device=self.device, dtype=torch.bfloat16)

        for num_tokens in (0, 1, 16):
            streams = torch.randn(
                num_tokens,
                num_streams * hidden_size,
                device=self.device,
                dtype=torch.float32,
            )
            update = torch.randn(
                num_tokens, hidden_size, device=self.device, dtype=torch.bfloat16
            )

            ref_streams = conn.write(streams.clone(), update)
            ref_read1 = _eager_rmsnorm(conn.read(ref_streams), w1, eps)
            ref_read2 = _eager_rmsnorm(read_next(ref_streams), w2, eps)

            # Write-only
            s_write = wide_residual_write_triton(
                streams=streams.clone(),
                update=update,
                num_streams=num_streams,
                write_logit=conn.write_logit,
                retention_logit=conn.retention_logit,
                max_forget=conn.max_forget,
            )
            self.assertEqual(s_write.shape, ref_streams.shape)
            if num_tokens > 0:
                torch.testing.assert_close(s_write, ref_streams, atol=1e-5, rtol=1e-5)

            # Write + 2 reads
            s_fused, o1, o2 = wide_residual_write_and_read_rmsnorm_triton(
                streams=streams.clone(),
                update=update,
                num_streams=num_streams,
                write_logit=conn.write_logit,
                retention_logit=conn.retention_logit,
                max_forget=conn.max_forget,
                r1_logit=conn.read_logit,
                w1=w1,
                eps1=eps,
                r2_logit=read_next.logit,
                w2=w2,
                eps2=eps,
            )
            self.assertIsNotNone(o1)
            self.assertIsNotNone(o2)
            self.assertEqual(o1.shape, (num_tokens, hidden_size))
            self.assertEqual(o2.shape, (num_tokens, hidden_size))
            if num_tokens > 0:
                torch.testing.assert_close(s_fused, ref_streams, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(o1, ref_read1, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(o2, ref_read2, atol=2e-2, rtol=2e-2)

    def test_sigmoid_bias_topk_logit_and_score_spaces(self):
        from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
            nemotron_shortcut_sigmoid_topk_triton,
        )

        for num_experts, topk in ((64, 6), (512, 8)):
            bias = torch.randn(num_experts, device=self.device, dtype=torch.float32)
            for bias_space, ref_fn in (
                ("logit", route_logit_space),
                ("score", route_score_space),
            ):
                for renormalize in (True, False):
                    for num_tokens in (0, 1, 7, 32):
                        logits = torch.randn(
                            num_tokens,
                            num_experts,
                            device=self.device,
                            dtype=torch.float32,
                        )
                        w_tri, id_tri = nemotron_shortcut_sigmoid_topk_triton(
                            gating_output=logits,
                            topk=topk,
                            renormalize=renormalize,
                            bias=bias,
                            bias_space=bias_space,
                        )
                        w_ref, id_ref = ref_fn(
                            hidden_states=logits,
                            gating_output=logits,
                            topk=topk,
                            renormalize=renormalize,
                            bias=bias,
                            use_triton=False,
                        )
                        self.assertEqual(w_tri.shape, (num_tokens, topk))
                        self.assertEqual(id_tri.shape, (num_tokens, topk))
                        self.assertEqual(id_tri.dtype, torch.int32)
                        if num_tokens > 0:
                            # Sort by expert id per row to compare independent of topk order.
                            id_tri_s, order_tri = id_tri.sort(dim=-1)
                            id_ref_s, order_ref = id_ref.sort(dim=-1)
                            self.assertTrue(torch.equal(id_tri_s, id_ref_s))
                            torch.testing.assert_close(
                                w_tri.gather(1, order_tri),
                                w_ref.gather(1, order_ref),
                                atol=1e-5,
                                rtol=1e-5,
                            )

    def test_clamped_relu2_triton_and_humming_integration(self):
        from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2_triton
        from sglang.srt.layers.moe import MoeRunnerConfig

        for shape in ((0, 64), (1, 128), (17, 768)):
            x = torch.randn(*shape, device=self.device, dtype=torch.bfloat16) * 20.0
            ref = _eager_clamped_relu2(x, 16.0)
            y_alloc = clamped_relu2_triton(x, 16.0)
            y_out = torch.empty_like(x)
            clamped_relu2_triton(x, 16.0, out=y_out)
            self.assertEqual(y_alloc.shape, shape)
            if x.numel() > 0:
                torch.testing.assert_close(y_alloc, ref, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(y_out, ref, atol=2e-2, rtol=2e-2)

            with (
                patch(
                    "sglang.srt.layers.moe.moe_runner.humming.get_platform",
                    return_value=SimpleNamespace(is_sm90=True),
                ),
                patch(
                    "sglang.srt.layers.moe.moe_runner.humming.batch_invariant_or_deterministic",
                    return_value=False,
                ),
            ):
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
            self.assertTrue(core._use_triton_clamped_relu2)
            h_out = torch.empty_like(x)
            core.apply_activation(x, h_out)
            if x.numel() > 0:
                torch.testing.assert_close(h_out, ref, atol=2e-2, rtol=2e-2)

    def test_deterministic_auto_fallback_bypasses_triton(self):
        from sglang.srt.environ import envs
        from sglang.srt.models.nemotron_shortcut import _sm90_fusion_enabled

        x = torch.randn(4, 64, device=self.device, dtype=torch.bfloat16) * 10.0
        logits = torch.randn(4, 64, device=self.device, dtype=torch.float32)
        bias = torch.randn(64, device=self.device, dtype=torch.float32)

        with (
            patch(
                "sglang.srt.models.nemotron_shortcut.batch_invariant_or_deterministic",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.activation.clamped_relu2.clamped_relu2_triton",
                side_effect=AssertionError(
                    "must not call Triton in deterministic mode"
                ),
            ),
            patch(
                "sglang.kernels.ops.moe.nemotron_shortcut_routing.nemotron_shortcut_sigmoid_topk_triton",
                side_effect=AssertionError(
                    "must not call Triton in deterministic mode"
                ),
            ),
        ):
            self.assertFalse(
                _sm90_fusion_enabled(
                    envs.SGLANG_OPT_NEMOTRON_SHORTCUT_FUSED_WIDE_RESIDUAL
                )
            )
            y = clamped_relu2(x, 16.0)
            self.assertTrue(torch.equal(y, _eager_clamped_relu2(x, 16.0)))
            w_l, id_l = route_logit_space(
                hidden_states=x,
                gating_output=logits,
                topk=6,
                renormalize=True,
                bias=bias,
            )
            w_s, id_s = route_score_space(
                hidden_states=x,
                gating_output=logits,
                topk=6,
                renormalize=True,
                bias=bias,
            )
            self.assertEqual(w_l.shape, (4, 6))
            self.assertEqual(id_l.shape, (4, 6))
            self.assertEqual(w_s.shape, (4, 6))
            self.assertEqual(id_s.shape, (4, 6))

        # Verify HummingRunnerCore.__init__ & apply_activation fall back in deterministic mode.
        from sglang.srt.layers.moe import MoeRunnerConfig

        with patch(
            "sglang.srt.layers.moe.moe_runner.humming.batch_invariant_or_deterministic",
            return_value=True,
        ):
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
        self.assertFalse(core._use_triton_clamped_relu2)
        out = torch.empty_like(x)
        with patch(
            "sglang.kernels.ops.activation.clamped_relu2.clamped_relu2_triton",
            side_effect=AssertionError(
                "must not call Triton when _use_triton_clamped_relu2 is False"
            ),
        ):
            core.apply_activation(x, out)
        self.assertTrue(torch.equal(out, _eager_clamped_relu2(x, 16.0)))

        # Verify SingleBranchLayer and ShortcutMoELayer bypass Triton in deterministic mode
        # and preserve idle Attn-DP safety.
        cfg = SimpleNamespace(
            wide_residual_num_streams=3,
            wide_residual_retention_max_forget=0.1,
        )
        with torch.device(self.device):
            old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                conn = NemotronShortcutWideResidualConnection(cfg)
                short_read = NemotronShortcutWideResidualRead(cfg)
                moe_conn = NemotronShortcutWideResidualConnection(cfg)
            finally:
                torch.set_default_dtype(old_dtype)
        for p in (
            conn.read_logit,
            conn.write_logit,
            conn.retention_logit,
            short_read.logit,
            moe_conn.read_logit,
            moe_conn.write_logit,
            moe_conn.retention_logit,
        ):
            p.data.zero_()

        class _SimpleNorm(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.ones(d, device="cuda", dtype=torch.bfloat16)
                )
                self.variance_epsilon = 1e-6

            def forward(self, t):
                return _eager_rmsnorm(t, self.weight, self.variance_epsilon)

        sb = SimpleNamespace(
            input_layernorm=_SimpleNorm(64),
            residual_connection=conn,
            _use_fused_wide_residual=False,
            is_mlp=True,
            mlp=lambda t: t * 0.5,
        )

        sm = SimpleNamespace(
            shortcut_read=short_read,
            shortcut_input_layernorm=_SimpleNorm(64),
            input_layernorm=_SimpleNorm(64),
            mixer_residual_connection=conn,
            pre_moe_layernorm=_SimpleNorm(64),
            moe_residual_connection=moe_conn,
            _use_fused_wide_residual=False,
            uses_gdp=False,
            self_attn=lambda t, fb: t * 0.25,
            moe=lambda r, s, fb: r + s,
        )

        active_fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        idle_fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: True))
        streams = torch.randn(2, 3 * 64, device=self.device, dtype=torch.float32)
        empty_streams = torch.empty(0, 3 * 64, device=self.device, dtype=torch.float32)

        with (
            patch(
                "sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual.wide_residual_read_rmsnorm_triton",
                side_effect=AssertionError(
                    "must not call Triton in deterministic mode"
                ),
            ),
            patch(
                "sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual.wide_residual_dual_read_rmsnorm_triton",
                side_effect=AssertionError(
                    "must not call Triton in deterministic mode"
                ),
            ),
        ):
            out_sb = NemotronShortcutSingleBranchLayer.forward(
                sb, streams.clone(), active_fb
            )
            self.assertEqual(out_sb.shape, streams.shape)
            out_sm = ShortcutMoELayer.forward(sm, streams.clone(), active_fb)
            self.assertEqual(out_sm.shape, streams.shape)

        # Non-SM90 (e.g., Blackwell SM100) must bypass Triton fusions by default.
        with (
            patch(
                "sglang.srt.models.nemotron_shortcut.get_platform",
                return_value=SimpleNamespace(is_sm90=False),
            ),
            patch(
                "sglang.srt.models.nemotron_shortcut.batch_invariant_or_deterministic",
                return_value=False,
            ),
            patch(
                "sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual.wide_residual_read_rmsnorm_triton",
                side_effect=AssertionError("must not call Triton on non-SM90"),
            ),
            patch(
                "sglang.kernels.ops.layernorm.nemotron_shortcut_wide_residual.wide_residual_dual_read_rmsnorm_triton",
                side_effect=AssertionError("must not call Triton on non-SM90"),
            ),
            patch(
                "sglang.kernels.ops.moe.nemotron_shortcut_routing.nemotron_shortcut_sigmoid_topk_triton",
                side_effect=AssertionError("must not call Triton router on non-SM90"),
            ),
            patch(
                "sglang.kernels.ops.activation.clamped_relu2.clamped_relu2_triton",
                side_effect=AssertionError("must not call Triton relu2 on non-SM90"),
            ),
        ):
            self.assertFalse(
                _sm90_fusion_enabled(
                    envs.SGLANG_OPT_NEMOTRON_SHORTCUT_FUSED_WIDE_RESIDUAL
                )
            )
            self.assertEqual(
                NemotronShortcutSingleBranchLayer.forward(
                    sb, streams.clone(), active_fb
                ).shape,
                streams.shape,
            )
            self.assertEqual(
                ShortcutMoELayer.forward(sm, streams.clone(), active_fb).shape,
                streams.shape,
            )
            logits = torch.randn(4, 16, device=self.device, dtype=torch.bfloat16)
            bias = torch.zeros(16, device=self.device, dtype=torch.float32)
            w, ids = route_logit_space(
                hidden_states=logits,
                gating_output=logits,
                topk=2,
                renormalize=True,
                bias=bias,
            )
            self.assertEqual(w.shape, (4, 2))
            self.assertEqual(ids.shape, (4, 2))
            self.assertEqual(clamped_relu2(logits, 16.0).shape, logits.shape)

        # Idle M=0 batch through fused path (non-deterministic).
        sb._use_fused_wide_residual = True
        sm._use_fused_wide_residual = True
        self.assertEqual(
            NemotronShortcutSingleBranchLayer.forward(sb, empty_streams, idle_fb).shape,
            (0, 3 * 64),
        )
        self.assertEqual(
            ShortcutMoELayer.forward(sm, empty_streams, idle_fb).shape, (0, 3 * 64)
        )


if __name__ == "__main__":
    unittest.main()
