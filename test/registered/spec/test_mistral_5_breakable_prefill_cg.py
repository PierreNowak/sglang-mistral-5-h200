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
"""Unit tests for Mistral 5 breakable prefill CUDA graph wiring."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.configs.model_config import (
    is_multimodal_breakable_cuda_graph_supported,
)
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    has_hybrid_graph_handlers,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    _resolve_transformer_layer_model,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubLayer(torch.nn.Module):
    def __init__(self, *, is_mlp: bool = False) -> None:
        super().__init__()
        self.is_mlp = is_mlp


class _StubTextModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                _StubLayer(is_mlp=False),
                _StubLayer(is_mlp=True),
                _StubLayer(is_mlp=False),
            ]
        )


class _StubCompositeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = _StubTextModel()


class _StubVLMWrapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _StubCompositeModel()


class TestMistral5BreakablePrefillCGWiring(unittest.TestCase):
    def test_allowlist_contains_mistral5_archs(self) -> None:
        self.assertTrue(
            is_multimodal_breakable_cuda_graph_supported(
                ["MistralLarge5ForConditionalGeneration"]
            )
        )
        self.assertFalse(
            is_multimodal_breakable_cuda_graph_supported(
                ["NemotronShortcutForConditionalGeneration"]
            )
        )

    def test_resolve_layer_model_descends_model_and_language_model(self) -> None:
        wrapper = _StubVLMWrapper()
        resolved = _resolve_transformer_layer_model(wrapper)
        self.assertIs(resolved, wrapper.model.language_model)

    def test_has_hybrid_graph_handlers_accepts_dense_mlp_layer(self) -> None:
        text = _StubTextModel()
        # Layer 0 has attn, layer 1 is pure dense MLP, layer 2 has MoE.
        self.assertTrue(
            has_hybrid_graph_handlers(
                attention_layers=[object(), None, None],
                moe_layers=[None, None, object()],
                start_layer=0,
                end_layer=3,
                layer_model=text,
            )
        )
        # Missing handler on non-MLP layer still fails.
        self.assertFalse(
            has_hybrid_graph_handlers(
                attention_layers=[None, None, None],
                moe_layers=[None, None, object()],
                start_layer=0,
                end_layer=3,
                layer_model=text,
            )
        )


if __name__ == "__main__":
    unittest.main()
