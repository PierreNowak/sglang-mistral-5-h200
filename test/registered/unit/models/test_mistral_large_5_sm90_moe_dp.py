"""Unit tests for SM90 row-parallel fc2_latent_proj and latent Attn-DP MoE."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.nemotron_shortcut import (
    _can_use_max_len_dp_all_gather,
    _can_use_max_len_dp_reduce_scatter,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="stage-a-test-unit")


class TestNemotronShortcutRowParallelFc2AndLatentDp(CustomTestCase):
    def test_row_parallel_fc2_shard_sum_matches_replicated(self):
        torch.manual_seed(7)
        tp_size = 4
        m, latent_dim, hidden_dim, inter_dim = 8, 64, 128, 96
        normed = torch.randn((m, latent_dim), dtype=torch.bfloat16)
        w_fc2 = torch.randn((hidden_dim, latent_dim), dtype=torch.bfloat16)
        shared_act = torch.randn((m, inter_dim), dtype=torch.bfloat16)
        w_down = torch.randn((hidden_dim, inter_dim), dtype=torch.bfloat16)

        ref = (normed.float() @ w_fc2.float().t()).to(torch.bfloat16) + (
            shared_act.float() @ w_down.float().t()
        ).to(torch.bfloat16)

        k_local = latent_dim // tp_size
        i_local = inter_dim // tp_size
        partials = []
        for rank in range(tp_size):
            fc2_p = (
                normed[:, rank * k_local : (rank + 1) * k_local].float()
                @ w_fc2[:, rank * k_local : (rank + 1) * k_local].float().t()
            ).to(torch.bfloat16)
            sh_p = (
                shared_act[:, rank * i_local : (rank + 1) * i_local].float()
                @ w_down[:, rank * i_local : (rank + 1) * i_local].float().t()
            ).to(torch.bfloat16)
            partials.append(sh_p + fc2_p)

        combined = sum(p.float() for p in partials).to(torch.bfloat16)
        torch.testing.assert_close(combined, ref, atol=2e-1, rtol=5e-2)

    def test_max_len_collective_guards_are_global_and_require_reduce_routed(self):
        max_len_mode = SimpleNamespace(is_max_len=lambda: True)
        sum_len_mode = SimpleNamespace(is_max_len=lambda: False)
        fb_max = SimpleNamespace(dp_padding_mode=max_len_mode)
        fb_sum = SimpleNamespace(dp_padding_mode=sum_len_mode)
        fb_none = SimpleNamespace(dp_padding_mode=None)

        with patch(
            "sglang.srt.models.nemotron_shortcut.world_dp_gather_enabled",
            return_value=False,
        ):
            self.assertTrue(
                _can_use_max_len_dp_all_gather(
                    forward_batch=fb_max, global_rows=16, tp_size=8
                )
            )
            self.assertFalse(
                _can_use_max_len_dp_all_gather(
                    forward_batch=fb_max, global_rows=12, tp_size=8
                )
            )
            self.assertFalse(
                _can_use_max_len_dp_all_gather(
                    forward_batch=fb_sum, global_rows=16, tp_size=8
                )
            )
            self.assertFalse(
                _can_use_max_len_dp_all_gather(
                    forward_batch=fb_none, global_rows=16, tp_size=8
                )
            )
            self.assertFalse(
                _can_use_max_len_dp_all_gather(
                    forward_batch=fb_max, global_rows=0, tp_size=8
                )
            )

        with patch(
            "sglang.srt.models.nemotron_shortcut.can_use_dp_reduce_scatter",
            return_value=True,
        ):
            self.assertTrue(
                _can_use_max_len_dp_reduce_scatter(
                    forward_batch=fb_max,
                    global_rows=16,
                    tp_size=8,
                    reduce_routed=True,
                )
            )
            # Must never reduce-scatter if routed outputs are already reduced.
            self.assertFalse(
                _can_use_max_len_dp_reduce_scatter(
                    forward_batch=fb_max,
                    global_rows=16,
                    tp_size=8,
                    reduce_routed=False,
                )
            )
            self.assertFalse(
                _can_use_max_len_dp_reduce_scatter(
                    forward_batch=fb_sum,
                    global_rows=16,
                    tp_size=8,
                    reduce_routed=True,
                )
            )


if __name__ == "__main__":
    unittest.main()
