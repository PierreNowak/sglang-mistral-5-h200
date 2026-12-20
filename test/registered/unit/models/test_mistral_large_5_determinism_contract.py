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
"""Runtime behavioral contract tests for Mistral 5 Hopper (SM90) optimization gates.

Verifies that all six consolidated ``SGLANG_MISTRAL5_OPT_*`` kill-switches:
1. Auto-disable non-deterministic paths under both
   ``--enable-deterministic-inference`` and ``--rl-on-policy-target`` (including
   unmocked real ``ExecDeterministic`` config structs).
2. Re-enable cleanly when deterministic/on-policy modes are inactive on SM90.
3. Disable cleanly when the corresponding env kill-switch is set to ``0``.
4. Never leak onto ``Nemotron4ForConditionalGeneration`` / non-Mistral-5 configs.
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.fields.exec_ import ExecDeterministic  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.quantization import mxfp8_input  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@contextlib.contextmanager
def _deterministic_exec_context(
    *,
    enable_deterministic_inference: bool = False,
    rl_on_policy_target: str | None = None,
):
    """Publish a real ``ExecDeterministic`` struct into ``mxfp8_input`` without mocking the predicate."""
    fake_ctx = SimpleNamespace(is_config_namespace_published=lambda ns: ns == "exec")
    real_det = ExecDeterministic(
        enable_deterministic_inference=enable_deterministic_inference,
        rl_on_policy_target=rl_on_policy_target,
    )
    fake_exec = SimpleNamespace(deterministic=real_det)
    with (
        patch.object(
            mxfp8_input, "is_batch_invariant_mode_enabled", return_value=False
        ),
        patch.object(mxfp8_input, "get_context", return_value=fake_ctx),
        patch.object(mxfp8_input, "get_exec", return_value=fake_exec),
    ):
        yield


_DETERMINISTIC_CASES = (
    ("enable_deterministic_inference", True, None),
    ("rl_on_policy_target", False, "fsdp"),
)


class TestMistralLarge5DeterminismContract(CustomTestCase):
    def _m5_config(self) -> SimpleNamespace:
        return SimpleNamespace(
            model_type="mistral_large_5_text",
            tie_word_embeddings=False,
            lm_head_in_fp32=True,
            dsa_fp8_kv_cache=True,
        )

    def _nem4_config(self) -> SimpleNamespace:
        return SimpleNamespace(
            model_type="nemotron_shortcut",
            tie_word_embeddings=False,
            lm_head_in_fp32=False,
            dsa_fp8_kv_cache=False,
        )

    def test_batch_invariant_or_deterministic_with_real_exec_deterministic(self):
        # Unmocked real ExecDeterministic struct behavior:
        default_det = ExecDeterministic()
        self.assertFalse(default_det.enable_deterministic_inference)
        self.assertIsNone(default_det.rl_on_policy_target)
        with _deterministic_exec_context(
            enable_deterministic_inference=default_det.enable_deterministic_inference,
            rl_on_policy_target=default_det.rl_on_policy_target,
        ):
            self.assertFalse(mxfp8_input.batch_invariant_or_deterministic())

        for label, det_flag, rl_target in _DETERMINISTIC_CASES:
            with self.subTest(mode=label):
                with _deterministic_exec_context(
                    enable_deterministic_inference=det_flag,
                    rl_on_policy_target=rl_target,
                ):
                    self.assertTrue(mxfp8_input.batch_invariant_or_deterministic())

    def test_opt_infra_determinism_and_nemotron4_guard(self):
        from sglang.srt.arg_groups import nemotron_shortcut_hook
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool
        from sglang.srt.mem_cache.unified_cache.components import mamba as mamba_mod
        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
            _is_mistral_large_5_kv_pool,
        )
        from sglang.srt.models.nemotron_shortcut import (
            NemotronShortcutTextModel,
            _sm90_fusion_enabled,
        )
        from sglang.srt.speculative.eagle_worker_v2 import (
            _sparse_mqa_draft_extend_cg_enabled,
        )

        class _StubTextModel(NemotronShortcutTextModel):
            def __init__(self, cfg):
                torch.nn.Module.__init__(self)
                self.config = cfg

        m5_cfg = self._m5_config()
        nem4_cfg = self._nem4_config()
        text_m5 = _StubTextModel(m5_cfg)
        text_nem4 = _StubTextModel(nem4_cfg)

        def _hook_cfg(
            *,
            det_flag: bool = False,
            rl_target: str | None = None,
            checkpoints_level: int | None = 2,
        ):
            return SimpleNamespace(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                enable_fp32_lm_head=False,
                kv_cache_dtype="auto",
                page_size=None,
                mamba_max_states_per_path=None,
                hybrid_cache_checkpoints_level=checkpoints_level,
                enable_deterministic_inference=det_flag,
                rl_on_policy_target=rl_target,
            )

        class _StubSparseMqaPool(SparseMqaTokenToKVPool):
            def __init__(self):
                pass

        class _StubHybridLinearKVPool(HybridLinearKVPool):
            def __init__(self, **attrs):
                for key, val in attrs.items():
                    setattr(self, key, val)

        direct_m5_pool = _StubSparseMqaPool()
        wrapped_full_attn_pool = _StubHybridLinearKVPool(
            full_attention_pool=direct_m5_pool
        )
        wrapped_full_kv_pool = _StubHybridLinearKVPool(full_kv_pool=direct_m5_pool)
        nem4_pool = _StubHybridLinearKVPool(full_kv_pool=object())

        self.assertTrue(_is_mistral_large_5_kv_pool(direct_m5_pool))
        self.assertTrue(_is_mistral_large_5_kv_pool(wrapped_full_attn_pool))
        self.assertTrue(_is_mistral_large_5_kv_pool(wrapped_full_kv_pool))
        self.assertFalse(_is_mistral_large_5_kv_pool(nem4_pool))
        self.assertFalse(_is_mistral_large_5_kv_pool(None))

        def _make_mamba_component(*, kv_pool: object, cap: int) -> MambaComponent:
            slot = SimpleNamespace(component="MAMBA", checkpoint_interval=64)
            params = SimpleNamespace(
                req_to_token_pool=SimpleNamespace(holds_state_slots=True),
                enable_mamba_extra_buffer=True,
                disable=False,
                page_size=64,
                token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kv_pool),
                eviction_policy="lru",
                eviction_policy_config=None,
                tree_slots=(slot,),
            )
            fake_exec = SimpleNamespace(
                mamba=SimpleNamespace(
                    mamba_path_state_cap=cap,
                    hybrid_cache_checkpoints_level=2,
                )
            )
            with (
                patch.object(mamba_mod, "get_exec", return_value=fake_exec),
                patch(
                    "sglang.srt.mem_cache.kv_cache_configurator."
                    "host_only_mamba_checkpoint",
                    return_value=False,
                ),
            ):
                return MambaComponent(
                    SimpleNamespace(is_swa_enabled=False), params, slot
                )

        req = SimpleNamespace(
            shares_history=False,
            mamba_branching_seqlen=None,
            bidir_prefix_len=-1,
            origin_input_ids=[1, 2, 3, 4],
        )

        with (
            patch(
                "sglang.srt.models.nemotron_shortcut.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.arg_groups.nemotron_shortcut_hook.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.mem_cache.unified_cache.components.mamba.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_INFRA.override(True),
            ):
                self.assertTrue(
                    _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=m5_cfg)
                )
                self.assertFalse(
                    _sm90_fusion_enabled(
                        envs.SGLANG_MISTRAL5_OPT_INFRA, config=nem4_cfg
                    )
                )
                self.assertTrue(text_m5.supports_hybrid_prefill_graph)
                self.assertFalse(text_nem4.supports_hybrid_prefill_graph)
                self.assertTrue(_sparse_mqa_draft_extend_cg_enabled())
                defaults_m5 = nemotron_shortcut_hook._mistral_large_5_defaults(
                    _hook_cfg(), m5_cfg
                )
                self.assertEqual(defaults_m5.get("mamba_max_states_per_path"), 2)
                defaults_lvl3 = nemotron_shortcut_hook._mistral_large_5_defaults(
                    _hook_cfg(checkpoints_level=3), m5_cfg
                )
                self.assertNotIn("mamba_max_states_per_path", defaults_lvl3)
                # Mamba prompt-end checkpoint fires for Mistral 5 (direct or wrapped)
                # with cap=2 or cap=-1, but NEVER for Nemotron4 or cap=1.
                for m5_pool in (
                    direct_m5_pool,
                    wrapped_full_attn_pool,
                    wrapped_full_kv_pool,
                ):
                    comp = _make_mamba_component(kv_pool=m5_pool, cap=2)
                    self.assertTrue(comp._is_mistral_large_5)
                    self.assertFalse(comp._defers_checkpoint(req, 4, 4))
                self.assertFalse(
                    _make_mamba_component(
                        kv_pool=direct_m5_pool, cap=-1
                    )._defers_checkpoint(req, 4, 4)
                )
                comp_nem4 = _make_mamba_component(kv_pool=nem4_pool, cap=2)
                self.assertFalse(comp_nem4._is_mistral_large_5)
                self.assertTrue(comp_nem4._defers_checkpoint(req, 4, 4))
                self.assertTrue(
                    _make_mamba_component(
                        kv_pool=direct_m5_pool, cap=1
                    )._defers_checkpoint(req, 4, 4)
                )

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_INFRA.override(False),
            ):
                self.assertFalse(
                    _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_INFRA, config=m5_cfg)
                )
                self.assertFalse(text_m5.supports_hybrid_prefill_graph)
                self.assertFalse(_sparse_mqa_draft_extend_cg_enabled())
                defaults_off = nemotron_shortcut_hook._mistral_large_5_defaults(
                    _hook_cfg(), m5_cfg
                )
                self.assertNotIn("mamba_max_states_per_path", defaults_off)
                self.assertTrue(
                    _make_mamba_component(
                        kv_pool=direct_m5_pool, cap=2
                    )._defers_checkpoint(req, 4, 4)
                )

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_INFRA.override(True),
                ):
                    self.assertFalse(
                        _sm90_fusion_enabled(
                            envs.SGLANG_MISTRAL5_OPT_INFRA, config=m5_cfg
                        )
                    )
                    self.assertFalse(text_m5.supports_hybrid_prefill_graph)
                    self.assertFalse(_sparse_mqa_draft_extend_cg_enabled())
                    defaults_det = nemotron_shortcut_hook._mistral_large_5_defaults(
                        _hook_cfg(det_flag=det_flag, rl_target=rl_target), m5_cfg
                    )
                    self.assertNotIn("mamba_max_states_per_path", defaults_det)
                    self.assertTrue(
                        _make_mamba_component(
                            kv_pool=direct_m5_pool, cap=2
                        )._defers_checkpoint(req, 4, 4)
                    )

    def test_opt_moe_determinism_contract(self):
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import can_use_sm90_mxfp4_xdec
        from sglang.srt.layers.moe.utils import MoeA2ABackend

        layer = SimpleNamespace(
            moe_runner_config=SimpleNamespace(
                is_gated=False,
                activation="relu2",
                gemm1_clamp_limit=16.0,
                top_k=12,
            ),
            params_dtype=torch.bfloat16,
            with_bias=False,
            num_local_experts=128,
            hidden_size=1024,
            intermediate_size_per_partition=7168,
        )

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_MOE.override(True),
            ):
                self.assertTrue(can_use_sm90_mxfp4_xdec(layer))

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_MOE.override(False),
            ):
                self.assertFalse(can_use_sm90_mxfp4_xdec(layer))

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_MOE.override(True),
                ):
                    self.assertFalse(can_use_sm90_mxfp4_xdec(layer))

    def test_opt_dist_determinism_and_nemotron4_guard(self):
        from sglang.srt.layers.moe import MoeRunnerConfig
        from sglang.srt.layers.moe.ep_chunk_loan import ep_chunk_loan_max_l
        from sglang.srt.layers.moe.moe_runner.humming import HummingRunnerCore
        from sglang.srt.models.mistral_large_5 import _load_static_eplb_permutation
        from sglang.srt.models.nemotron_shortcut import (
            _sm90_fusion_enabled,
            use_replicated_embedding,
        )

        m5_cfg = self._m5_config()
        nem4_cfg = self._nem4_config()
        moe_cfg = MoeRunnerConfig(
            num_experts=4,
            num_local_experts=4,
            activation="relu2",
            is_gated=False,
            swiglu_limit=None,
            gemm1_clamp_limit=16.0,
        )

        with (
            patch(
                "sglang.srt.runtime_context.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.moe.moe_runner.humming.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.models.nemotron_shortcut.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.models.nemotron_shortcut.is_dp_attention_enabled",
                return_value=False,
            ),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_DIST.override(True),
                envs.SGLANG_OPT_REPLICATED_EMBEDDING.override(True),
            ):
                self.assertEqual(ep_chunk_loan_max_l(), 4)
                self.assertTrue(HummingRunnerCore(moe_cfg)._use_triton_clamped_relu2)
                self.assertTrue(
                    _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=m5_cfg)
                )
                self.assertFalse(
                    _sm90_fusion_enabled(envs.SGLANG_MISTRAL5_OPT_DIST, config=nem4_cfg)
                )
                self.assertTrue(use_replicated_embedding(m5_cfg))
                self.assertFalse(use_replicated_embedding(nem4_cfg))

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_DIST.override(False),
                envs.SGLANG_OPT_REPLICATED_EMBEDDING.override(True),
                envs.SGLANG_MISTRAL5_STATIC_EPLB_PATH.override("/nonexistent.json"),
            ):
                self.assertEqual(ep_chunk_loan_max_l(), 0)
                self.assertFalse(HummingRunnerCore(moe_cfg)._use_triton_clamped_relu2)
                self.assertFalse(use_replicated_embedding(m5_cfg))
                self.assertIsNone(_load_static_eplb_permutation(1, 4))

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_DIST.override(True),
                    envs.SGLANG_MISTRAL5_STATIC_EPLB_PATH.override("/nonexistent.json"),
                ):
                    self.assertEqual(ep_chunk_loan_max_l(), 0)
                    self.assertFalse(
                        HummingRunnerCore(moe_cfg)._use_triton_clamped_relu2
                    )
                    self.assertIsNone(_load_static_eplb_permutation(1, 4))

    def test_opt_gdp_determinism_contract(self):
        from sglang.kernels.ops.attention import gdp_verify_replay
        from sglang.srt.layers.attention.linear import gdp_backend

        gdp_gates = (
            gdp_backend._arena_zero_seed_enabled,
            gdp_backend._fused_conv_split_enabled,
            gdp_backend._verify_vsplit_enabled,
            gdp_backend._verify_replay_fold_enabled,
            gdp_backend._cpu_cu_seqlens_enabled,
            gdp_backend._fused_prefill_prep_enabled,
        )
        cuda_kwargs = dict(
            device=torch.device("cuda", 0),
            dtype=torch.bfloat16,
            ssm_dtype=torch.float32,
            head_k_dim=128,
            head_v_dim=128,
            max_steps=4,
        )

        with (
            patch.object(
                gdp_backend,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch.object(gdp_verify_replay, "_get_device_major", return_value=9),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_GDP.override(True),
            ):
                for fn in gdp_gates:
                    self.assertTrue(fn(), fn.__name__)
                self.assertTrue(gdp_verify_replay._use_sm90_gdp_cuda(**cuda_kwargs))

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_GDP.override(False),
            ):
                for fn in gdp_gates:
                    self.assertFalse(fn(), fn.__name__)
                self.assertFalse(gdp_verify_replay._use_sm90_gdp_cuda(**cuda_kwargs))

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_GDP.override(True),
                ):
                    for fn in gdp_gates:
                        self.assertFalse(fn(), f"{fn.__name__} ({label})")
                    self.assertFalse(
                        gdp_verify_replay._use_sm90_gdp_cuda(**cuda_kwargs)
                    )

    def test_opt_sparse_mqa_determinism_contract(self):
        from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
            MultimemAllGatherer,
        )
        from sglang.srt.layers.attention import sparse_mqa_backend
        from sglang.srt.mem_cache import sparse_mqa_kv_pool

        class _StubSparseMqaBackend(sparse_mqa_backend.SparseMqaAttnBackend):
            def __init__(self):
                pass

        backend_stub = _StubSparseMqaBackend()
        fake_tp_group = SimpleNamespace(cpu_group=object())

        with (
            patch.object(
                sparse_mqa_backend,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch.object(
                sparse_mqa_kv_pool,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.override(True),
            ):
                self.assertTrue(sparse_mqa_backend._fast_topk_enabled())
                self.assertTrue(sparse_mqa_backend._prefill_contiguous_enabled())
                self.assertTrue(sparse_mqa_kv_pool._fused_index_store_enabled())
                self.assertTrue(MultimemAllGatherer._dtype_supported(torch.float32))

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.override(False),
            ):
                self.assertFalse(sparse_mqa_backend._fast_topk_enabled())
                self.assertFalse(sparse_mqa_backend._prefill_contiguous_enabled())
                self.assertFalse(sparse_mqa_kv_pool._fused_index_store_enabled())
                self.assertIsNone(backend_stub._init_topk_multimem_ag(fake_tp_group))
                # MultimemAllGatherer stays generic for non-Mistral-5 FP32 callers.
                self.assertTrue(MultimemAllGatherer._dtype_supported(torch.float32))

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_SPARSE_MQA.override(True),
                ):
                    self.assertFalse(sparse_mqa_backend._fast_topk_enabled())
                    self.assertFalse(sparse_mqa_backend._prefill_contiguous_enabled())
                    self.assertFalse(sparse_mqa_kv_pool._fused_index_store_enabled())
                    self.assertIsNone(
                        backend_stub._init_topk_multimem_ag(fake_tp_group)
                    )
                    self.assertFalse(
                        MultimemAllGatherer._dtype_supported(torch.float32)
                    )

    def test_opt_spec_sampling_determinism_and_nemotron4_guard(self):
        from sglang.kernels.ops import sampling
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.models.nemotron_shortcut_mtp import (
            NemotronShortcutForCausalLMMTP,
            maybe_build_fp8_shadow_lm_head,
        )
        from sglang.srt.speculative import eagle_utils, spec_utils

        class _StubLogitsProcessor(LogitsProcessor):
            def __init__(self, *, is_m5: bool):
                torch.nn.Module.__init__(self)
                self._is_mistral_large_5 = is_m5
                self._sharded_verify_eligible = True
                self.final_logit_softcapping = None
                self.sharded_verify = False
                self.sharded_draft = False
                self._sharded_verify_temperature_keys = False
                self._sharded_verify_rejection_sampling = False

        lp_m5 = _StubLogitsProcessor(is_m5=True)
        lp_nem4 = _StubLogitsProcessor(is_m5=False)

        with (
            patch.object(
                sampling, "_jit_softmax_hw_supported", return_value=(True, True)
            ),
            patch(
                "sglang.srt.layers.logits_processor._runtime_optimized_vocab_shards_enabled",
                return_value=False,
            ),
        ):
            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.override(True),
            ):
                self.assertTrue(sampling._use_jit_softmax())
                lp_m5.enable_sharded_verify(rejection_sampling=True)
                self.assertTrue(lp_m5.sharded_verify)
                self.assertTrue(lp_m5._sharded_verify_rejection_sampling)
                self.assertTrue(lp_m5.enable_sharded_draft(enabled=True))
                # Nemotron4 must never opt into Mistral 5 sharded verify or draft.
                lp_nem4.enable_sharded_verify(rejection_sampling=True)
                self.assertFalse(lp_nem4.sharded_verify)
                self.assertFalse(lp_nem4._sharded_verify_rejection_sampling)
                self.assertFalse(lp_nem4.enable_sharded_draft(enabled=True))

            with (
                _deterministic_exec_context(),
                envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.override(False),
            ):
                self.assertFalse(sampling._use_jit_softmax())
                lp_m5.enable_sharded_verify(rejection_sampling=True)
                self.assertFalse(lp_m5.sharded_verify)
                self.assertFalse(lp_m5._sharded_verify_rejection_sampling)
                self.assertFalse(lp_m5.enable_sharded_draft(enabled=True))
                self.assertIsNone(
                    maybe_build_fp8_shadow_lm_head(torch.nn.Linear(16, 16))
                )

            for label, det_flag, rl_target in _DETERMINISTIC_CASES:
                with (
                    self.subTest(mode=label),
                    _deterministic_exec_context(
                        enable_deterministic_inference=det_flag,
                        rl_on_policy_target=rl_target,
                    ),
                    envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.override(True),
                ):
                    self.assertFalse(sampling._use_jit_softmax())
                    lp_m5.enable_sharded_verify(rejection_sampling=True)
                    self.assertFalse(lp_m5.sharded_verify)
                    self.assertFalse(lp_m5._sharded_verify_rejection_sampling)
                    self.assertFalse(lp_m5.enable_sharded_draft(enabled=True))
                    self.assertIsNone(
                        maybe_build_fp8_shadow_lm_head(torch.nn.Linear(16, 16))
                    )

        # Even when upstream master switch is ON, OPT_SPEC_SAMPLING=0 disables Mistral 5
        # sharded verify while preserving upstream behavior for non-Mistral-5 models.
        with (
            patch(
                "sglang.srt.layers.logits_processor._runtime_optimized_vocab_shards_enabled",
                return_value=True,
            ),
            _deterministic_exec_context(),
            envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.override(False),
        ):
            lp_m5.enable_sharded_verify(rejection_sampling=True)
            self.assertFalse(lp_m5.sharded_verify)
            lp_nem4.enable_sharded_verify(temperature_keys=True)
            self.assertTrue(lp_nem4.sharded_verify)
            self.assertTrue(lp_nem4._sharded_verify_temperature_keys)
            self.assertFalse(lp_nem4._sharded_verify_rejection_sampling)

        # EAGLE sharded rejection sampling gate rejects Nemotron4 and None (fail-closed)
        # and accepts Mistral 5.
        fake_spec = SimpleNamespace(
            speculative_use_rejection_sampling=True,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        fake_verify = SimpleNamespace(tree_topk=1, draft_probs=torch.empty(1))
        with (
            patch.object(eagle_utils, "_is_cuda", True),
            patch.object(eagle_utils, "_is_hip", False),
            patch.object(eagle_utils, "get_spec", return_value=fake_spec),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", -1),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_group=object()),
            ),
            patch(
                "sglang.srt.speculative.vocab_parallel_spec_sampling."
                "has_spec_tiny_gather_workspace",
                return_value=True,
            ),
            _deterministic_exec_context(),
            envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING.override(True),
        ):
            self.assertTrue(
                eagle_utils._sharded_rejection_sampling_applies(
                    verify_input=fake_verify,
                    watermark=False,
                    simulated_acc_len=None,
                    hf_config=self._m5_config(),
                )
            )
            self.assertFalse(
                eagle_utils._sharded_rejection_sampling_applies(
                    verify_input=fake_verify,
                    watermark=False,
                    simulated_acc_len=None,
                    hf_config=self._nem4_config(),
                )
            )
            self.assertFalse(
                eagle_utils._sharded_rejection_sampling_applies(
                    verify_input=fake_verify,
                    watermark=False,
                    simulated_acc_len=None,
                    hf_config=None,
                )
            )

        # Nemotron4 MTP must never build an Fp8ShadowLMHead.
        class _StubNemotronShortcutMTP(NemotronShortcutForCausalLMMTP):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self._is_mistral_large_5 = False
                self.lm_head = None
                self.draft_lm_head = None

        nem4_mtp = _StubNemotronShortcutMTP()
        with patch(
            "sglang.srt.models.nemotron_shortcut_mtp.maybe_build_fp8_shadow_lm_head",
            side_effect=AssertionError("Nemotron4 MTP must not build Fp8ShadowLMHead"),
        ):
            target_head = torch.nn.Linear(16, 16, bias=False)
            nem4_mtp.set_lm_head_from_target(target_head)
            self.assertIs(nem4_mtp.lm_head, target_head)
            self.assertIsNone(nem4_mtp.draft_lm_head)


if __name__ == "__main__":
    unittest.main()
