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
"""Mistral 5 checkpoint quantization: MXFP4 routed experts and MXFP8 trunk.

The routed experts are packed MXFP4 (E2M1 pairs in uint8, UE8M0 block-32
scales) served by FlashInfer's CuTe-DSL MoE in W4A8 mode: MXFP8 activations,
the soft-clamped squared ReLU fused into the GEMM1 epilogue. The trunk modules
listed in ``mxfp8_modules`` are MXFP8 linears: the checkpoint stores them as
BF16 weights with power-of-two block-32 scales, quantized to E4M3 at load.
Every other module is BF16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
from torch.nn import Module, Parameter

from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.mxfp8_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_MX_BLOCK = 32
_UE8M0_ONE = 127
_FUSED_QKV = ("q_proj", "k_proj", "v_proj")


class Mistral5MxConfig(QuantizationConfig):
    def __init__(self, mxfp8_modules: List[str]) -> None:
        super().__init__()
        self.mxfp8_modules = frozenset(mxfp8_modules)
        self.mxfp8_config = Fp8Config(
            is_checkpoint_fp8_serialized=True, use_mxfp8=True, scale_fmt="ue8m0"
        )
        self.sm90_block_fp8_config: Optional[Fp8Config] = None
        if self.mxfp8_modules and get_platform().is_sm90:
            cfg = Fp8Config(
                is_checkpoint_fp8_serialized=True, use_mxfp8=True, scale_fmt=None
            )
            cfg.convert_mxfp8_to_block_fp8 = True
            self.sm90_block_fp8_config = cfg

    @classmethod
    def get_name(cls) -> str:
        return "mistral5_mx"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @staticmethod
    def get_config_filenames() -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> Mistral5MxConfig:
        return cls(mxfp8_modules=config.get("mxfp8_modules", []))

    def is_mxfp8_module(self, prefix: str) -> bool:
        if prefix in self.mxfp8_modules:
            return True
        # q/k/v are listed one by one and quantized together.
        parent, _, leaf = prefix.rpartition(".")
        return leaf == "qkv_proj" and any(
            f"{parent}.{name}" in self.mxfp8_modules for name in _FUSED_QKV
        )

    def get_quant_method(
        self, layer: Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if self.is_mxfp8_module(prefix):
                if get_platform().is_sm90:
                    if (
                        self.sm90_block_fp8_config is not None
                        and envs.SGLANG_OPT_MISTRAL5_SM90_MXFP8_BLOCK_FP8.get()
                        and not batch_invariant_or_deterministic()
                    ):
                        return Fp8LinearMethod(self.sm90_block_fp8_config)
                    return Mxfp8DequantBf16LinearMethod()
                return Fp8LinearMethod(self.mxfp8_config)
            return UnquantizedLinearMethod()
        if isinstance(layer, FusedMoE):
            if get_moe_runner_backend().is_humming():
                return Mxfp4W4A16HummingMoEMethod()
            return Mxfp4W4A8CuteDslMoEMethod()
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


def _dequantize_mxfp8_to_bf16(
    qweight: torch.Tensor, scale_ue8m0: torch.Tensor
) -> torch.Tensor:
    """Dequantize an E4M3 [out, in] weight with UE8M0 [out, in / 32] block scales
    into exact BF16 values."""
    rows, blocks = scale_ue8m0.shape
    scale_f32 = torch.bitwise_left_shift(scale_ue8m0.to(torch.int32), 23).view(
        torch.float32
    )
    return (
        (qweight.to(torch.float32).view(rows, blocks, -1) * scale_f32.unsqueeze(-1))
        .view_as(qweight)
        .to(torch.bfloat16)
    )


class Mxfp8DequantBf16LinearMethod(UnquantizedLinearMethod):
    """Hopper (SM90) linear method for MXFP8 trunk modules: loads the checkpoint's
    E4M3 weight and UE8M0 block-32 scales, then dequantizes once at load time to
    exact BF16 so every trunk shape runs on SM90 cuBLAS with identical weight
    values."""

    def create_weights(
        self,
        layer: Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        if input_size_per_partition % _MX_BLOCK != 0:
            raise ValueError(
                f"MXFP8 linear requires input_size_per_partition "
                f"({input_size_per_partition}) divisible by {_MX_BLOCK}."
            )
        weight = Parameter(
            torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

        scale = Parameter(
            torch.full(
                (output_size_per_partition, input_size_per_partition // _MX_BLOCK),
                _UE8M0_ONE,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        set_weight_attrs(scale, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(scale, extra_weight_attrs)
        layer.register_parameter("weight_scale", scale)

    def process_weights_after_loading(self, layer: Module) -> None:
        qweight = layer.weight.data
        scale_u8 = layer.weight_scale.data
        bf16_weight = _dequantize_mxfp8_to_bf16(qweight, scale_u8)
        use_exact_w8a16 = (
            envs.SGLANG_OPT_MISTRAL5_SM90_MXFP8_W8A16.get()
            and not batch_invariant_or_deterministic()
            and qweight.is_cuda
            and qweight.shape[0] % 16 == 0
            and qweight.shape[1] % 128 == 0
            and int(scale_u8.min().item()) >= 8
            and int(scale_u8.max().item()) <= 134
        )
        if use_exact_w8a16:
            layer._mxfp8_weight = qweight.contiguous()
            layer._mxfp8_scale = scale_u8.contiguous()
        delattr(layer, "weight_scale")
        layer.weight = Parameter(bf16_weight, requires_grad=False)
        super().process_weights_after_loading(layer)

    def apply(
        self,
        layer: Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mxfp8_w = layer.__dict__.get("_mxfp8_weight")
        if (
            mxfp8_w is not None
            and bias is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            x_2d = x.reshape(-1, x.shape[-1])
            if 1 <= x_2d.shape[0] <= 16 and x_2d.stride(-1) == 1:
                from sglang.kernels.ops.gemm.sm90_mxfp8_w8a16_gemm import (
                    sm90_mxfp8_w8a16_gemm,
                )

                out = sm90_mxfp8_w8a16_gemm(x_2d, mxfp8_w, layer._mxfp8_scale)
                return out.reshape(*x.shape[:-1], -1)
        return super().apply(layer, x, bias)


def _mma_layout_scale(scale: torch.Tensor, *, cols: int) -> Parameter:
    """[E, rows, cols / 32] row-major UE8M0 scales swizzled into the CuTe-DSL
    kernel's MMA layout."""
    from flashinfer.cute_dsl.utils import convert_row_major_sf_to_mma_layout

    num_experts, rows, _ = scale.shape
    mma = convert_row_major_sf_to_mma_layout(
        scale.data.view(torch.uint8),
        m=rows,
        k=cols,
        num_groups=num_experts,
        sf_vec_size=_MX_BLOCK,
    )
    # The kernel checks the MMA view's exact strides: keep the view.
    return Parameter(mma, requires_grad=False)


def _create_mxfp4_weights(
    layer: Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    extra_weight_attrs: dict[str, Any],
) -> None:
    if hidden_size % _MX_BLOCK or intermediate_size_per_partition % _MX_BLOCK:
        raise ValueError(
            f"MXFP4 experts need hidden ({hidden_size}) and per-rank "
            f"intermediate ({intermediate_size_per_partition}) sizes that are "
            f"multiples of {_MX_BLOCK}."
        )
    extra_weight_attrs.pop("with_bias", None)
    shapes = {
        "w13": (num_experts, intermediate_size_per_partition, hidden_size),
        "w2": (num_experts, hidden_size, intermediate_size_per_partition),
    }
    for name, (experts, rows, cols) in shapes.items():
        weight = Parameter(
            torch.zeros(experts, rows, cols // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter(f"{name}_weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)
        scale = Parameter(
            torch.full(
                (experts, rows, cols // _MX_BLOCK), _UE8M0_ONE, dtype=torch.uint8
            ),
            requires_grad=False,
        )
        layer.register_parameter(f"{name}_weight_scale", scale)
        set_weight_attrs(scale, extra_weight_attrs)
        scale.quant_method = "group"


class Mxfp4W4A8CuteDslMoEMethod(FusedMoEMethodBase):
    """Packed MXFP4 experts on ``--moe-runner-backend flashinfer_cutedsl``
    (FlashInfer ``quant_mode="w4a8"``), non-gated only."""

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        _create_mxfp4_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        layer.w13_weight_scale = _mma_layout_scale(
            layer.w13_weight_scale, cols=layer.w13_weight.shape[2] * 2
        )
        layer.w2_weight_scale = _mma_layout_scale(
            layer.w2_weight_scale, cols=layer.w2_weight.shape[2] * 2
        )

    def create_moe_runner(
        self, layer: Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if not get_moe_runner_backend().is_flashinfer_cutedsl():
            raise NotImplementedError(
                "MXFP4 W4A8 experts need --moe-runner-backend flashinfer_cutedsl "
                "(and --speculative-moe-runner-backend flashinfer_cutedsl for MTP)."
            )
        if moe_runner_config.is_gated:
            raise NotImplementedError(
                "MXFP4 W4A8 experts support non-gated activations only, got "
                f"{moe_runner_config.activation!r}."
            )
        if not get_moe_a2a_backend().is_none():
            raise NotImplementedError("MXFP4 W4A8 experts need --moe-a2a-backend none.")
        # Registers the ("none", "flashinfer_cutedsl") fused function.
        import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401

        self.moe_runner_config = moe_runner_config
        layer._cutedsl_wrapper = None
        self.runner = MoeRunner(MoeRunnerBackend.FLASHINFER_CUTEDSL, moe_runner_config)

    def apply(
        self, layer: Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
            CuteDslFp4MoeQuantInfo,
            ensure_cutedsl_wrapper,
        )

        ensure_cutedsl_wrapper(layer, quant_mode="w4a8")
        w1_alpha, _, w2_alpha = layer._cutedsl_scales
        quant_info = CuteDslFp4MoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_sf=layer.w13_weight_scale,
            w2_weight_sf=layer.w2_weight_scale,
            w1_alpha=w1_alpha,
            w2_alpha=w2_alpha,
            a1_scale=None,
            a2_scale=None,
            wrapper=layer._cutedsl_wrapper,
            quant_mode="w4a8",
        )
        return self.runner.run(dispatch_output, quant_info)


class Mxfp4W4A16HummingMoEMethod(FusedMoEMethodBase):
    """Packed MXFP4 experts on ``--moe-runner-backend humming`` (W4A16 BF16
    activations for Hopper SM90), non-gated only.

    Uses the persistent SM90 W4A16 MXFP4 fused MoE kernel when supported and
    non-deterministic, falling back to Humming for unlisted shapes or
    deterministic mode (zero dual weight storage).
    """

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        _create_mxfp4_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if not batch_invariant_or_deterministic():
            from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
                can_use_sm90_mxfp4_xdec,
                prepare_sm90_mxfp4_xdec_layer,
            )

            if can_use_sm90_mxfp4_xdec(layer):
                prepare_sm90_mxfp4_xdec_layer(layer)
                return

        from sglang.srt.layers.quantization.humming_utils import (
            prepare_humming_moe_layer,
        )

        for scale_name in ("w13_weight_scale", "w2_weight_scale"):
            scale = getattr(layer, scale_name)
            e8m0_scale = (
                scale.data.view(torch.float8_e8m0fnu)
                if scale.dtype == torch.uint8
                else scale.data.to(torch.float8_e8m0fnu)
            )
            setattr(layer, scale_name, Parameter(e8m0_scale, requires_grad=False))
        prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"}, is_gated=False)

    def create_moe_runner(
        self, layer: Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        if not get_moe_runner_backend().is_humming():
            raise NotImplementedError(
                "MXFP4 W4A16 Humming experts need --moe-runner-backend humming "
                "(and --speculative-moe-runner-backend humming for MTP)."
            )
        if moe_runner_config.is_gated:
            raise NotImplementedError(
                "MXFP4 W4A16 Humming experts support non-gated activations only, got "
                f"{moe_runner_config.activation!r}."
            )
        import sglang.srt.layers.moe.moe_runner.humming  # noqa: F401

        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.HUMMING, moe_runner_config)

    def apply(
        self, layer: Module, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        xdec_state = layer.__dict__.get("sm90_mxfp4_xdec_state")
        if xdec_state is not None and dispatch_output.hidden_states_scale is None:
            from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
                run_sm90_mxfp4_xdec_moe,
            )
            from sglang.srt.layers.moe.token_dispatcher.standard import (
                StandardCombineInput,
            )

            topk_output = dispatch_output.topk_output
            routed_scaling_factor = (
                None
                if getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False)
                else self.moe_runner_config.routed_scaling_factor
            )
            out = run_sm90_mxfp4_xdec_moe(
                state=xdec_state,
                hidden_states=dispatch_output.hidden_states,
                topk_ids=topk_output.topk_ids,
                topk_weights=topk_output.topk_weights,
                routed_scaling_factor=routed_scaling_factor,
            )
            return StandardCombineInput(hidden_states=out)

        from sglang.srt.layers.moe.moe_runner.humming import HummingMoeQuantInfo

        return self.runner.run(dispatch_output, HummingMoeQuantInfo(layer=layer))
