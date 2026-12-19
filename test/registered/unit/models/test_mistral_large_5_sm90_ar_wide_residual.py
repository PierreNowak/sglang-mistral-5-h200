"""Unit tests for SM90 fused push all-reduce + WideResidual epilogue."""

from __future__ import annotations

import unittest

import torch
from transformers import PretrainedConfig

from sglang.srt.layers.communication.ar_fusion import get_cluster_size
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutWideResidualConnection,
    NemotronShortcutWideResidualRead,
    finalize_wide_residual,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class TestWideResidualArFusion(CustomTestCase):
    def test_finalize_updates_buffers_in_place_on_weight_reload(self):
        cfg = PretrainedConfig(
            wide_residual_num_streams=3,
            wide_residual_retention_max_forget=0.2,
        )
        read_mod = NemotronShortcutWideResidualRead(cfg)
        conn_mod = NemotronShortcutWideResidualConnection(cfg)
        wrapper = torch.nn.Module()
        wrapper.r = read_mod
        wrapper.c = conn_mod

        with torch.no_grad():
            read_mod.logit.copy_(torch.tensor([0.5, -0.5, 1.0]))
            conn_mod.read_logit.copy_(torch.tensor([0.1, 0.2, 0.3]))
            conn_mod.write_logit.copy_(torch.tensor([-0.2, 0.4, 0.8]))
            conn_mod.retention_logit.copy_(torch.tensor([1.0, 0.0, -1.0]))

        read_ptr = read_mod._read_factors.data_ptr()
        write_ptr = conn_mod._write_scale.data_ptr()
        ret_ptr = conn_mod._retention.data_ptr()
        finalize_wide_residual(wrapper)

        torch.testing.assert_close(
            read_mod._read_factors, torch.sigmoid(read_mod.logit)
        )
        torch.testing.assert_close(
            conn_mod._write_scale, 2.0 * torch.sigmoid(conn_mod.write_logit)
        )
        torch.testing.assert_close(
            conn_mod._retention,
            1.0 - 0.2 * torch.sigmoid(-conn_mod.retention_logit),
        )

        # In-place weight reload must refresh values without changing buffer addresses.
        with torch.no_grad():
            read_mod.logit.data.copy_(torch.tensor([-1.0, 0.0, 2.0]))
            conn_mod.write_logit.data.copy_(torch.tensor([0.7, -0.3, 0.1]))
            conn_mod.retention_logit.data.copy_(torch.tensor([-2.0, 0.5, 1.5]))
        finalize_wide_residual(wrapper)

        self.assertEqual(read_mod._read_factors.data_ptr(), read_ptr)
        self.assertEqual(conn_mod._write_scale.data_ptr(), write_ptr)
        self.assertEqual(conn_mod._retention.data_ptr(), ret_ptr)
        torch.testing.assert_close(
            read_mod._read_factors, torch.sigmoid(read_mod.logit)
        )
        torch.testing.assert_close(
            conn_mod._write_scale, 2.0 * torch.sigmoid(conn_mod.write_logit)
        )
        torch.testing.assert_close(
            conn_mod._retention,
            1.0 - 0.2 * torch.sigmoid(-conn_mod.retention_logit),
        )
        # Persistent=False ensures precomputed buffers never leak into state_dict.
        self.assertNotIn("r._read_factors", wrapper.state_dict())
        self.assertNotIn("c._write_scale", wrapper.state_dict())

    def test_cluster_size_for_mistral5_flash_and_nano_hidden_dims(self):
        # Flash H=5632 -> 704 vecs -> 2 CTAs/row (352 threads/CTA).
        self.assertEqual(get_cluster_size(5632), 2)
        # Nano H=3072 -> 384 vecs -> 3 CTAs/row (128 threads/CTA).
        self.assertEqual(get_cluster_size(3072), 3)

    def test_wide_residual_epilogue_math_matches_reference(self):
        torch.manual_seed(11)
        cfg = PretrainedConfig(
            wide_residual_num_streams=3,
            wide_residual_retention_max_forget=0.2,
        )
        conn = NemotronShortcutWideResidualConnection(cfg)
        read_next = NemotronShortcutWideResidualRead(cfg)
        with torch.no_grad():
            conn.read_logit.copy_(torch.randn(3))
            conn.write_logit.copy_(torch.randn(3))
            conn.retention_logit.copy_(torch.randn(3))
            read_next.logit.copy_(torch.randn(3))
        conn.finalize()
        read_next.finalize()

        streams = torch.randn(4, 3 * 256, dtype=torch.float32)
        partial = torch.randn(4, 256, dtype=torch.bfloat16)
        ref_streams = conn.write(streams.clone(), partial)
        ref_read = read_next(ref_streams)

        # Simulate epilogue arithmetic: streams = retention * streams + write_scale * partial
        s_view = streams.view(4, 3, 256)
        epi_streams = (
            s_view * conn._retention.view(1, 3, 1)
            + partial.float().unsqueeze(1) * conn._write_scale.view(1, 3, 1)
        ).view(4, 3 * 256)
        epi_read = (
            (epi_streams.view(4, 3, 256) * read_next._read_factors.view(1, 3, 1))
            .sum(dim=1)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(epi_streams, ref_streams, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            epi_read, ref_read.to(torch.bfloat16), atol=1e-2, rtol=1e-2
        )

    def test_bf16_stream_rounding_matches_reference(self):
        torch.manual_seed(17)
        cfg = PretrainedConfig(
            wide_residual_num_streams=3,
            wide_residual_retention_max_forget=0.2,
        )
        conn = NemotronShortcutWideResidualConnection(cfg)
        read_next = NemotronShortcutWideResidualRead(cfg)
        with torch.no_grad():
            conn.read_logit.copy_(torch.randn(3))
            conn.write_logit.copy_(torch.randn(3))
            conn.retention_logit.copy_(torch.randn(3))
            read_next.logit.copy_(torch.randn(3))
        conn.finalize()
        read_next.finalize()

        streams = torch.randn(4, 3 * 256, dtype=torch.bfloat16)
        partial = torch.randn(4, 256, dtype=torch.bfloat16)
        # Reference matches _wide_write_and_read_rmsnorm_kernel: FP32 FMA,
        # round updated stream to BF16 before weighted read accumulation.
        s_view = streams.view(4, 3, 256).float()
        epi_streams_bf16 = (
            s_view * conn._retention.view(1, 3, 1)
            + partial.float().unsqueeze(1) * conn._write_scale.view(1, 3, 1)
        ).to(torch.bfloat16)
        epi_read = (
            (epi_streams_bf16.float() * read_next._read_factors.view(1, 3, 1))
            .sum(dim=1)
            .to(torch.bfloat16)
        )
        ref_streams = conn.write(streams.clone(), partial)
        ref_read = read_next(ref_streams)
        self.assertEqual(epi_streams_bf16.dtype, torch.bfloat16)
        torch.testing.assert_close(
            epi_streams_bf16.view(4, 3 * 256), ref_streams, atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            epi_read, ref_read.to(torch.bfloat16), atol=2e-2, rtol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
