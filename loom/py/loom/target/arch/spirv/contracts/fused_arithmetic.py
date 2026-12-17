# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Scalar and vector FMA contracts.

Native rows emit OpFmaKHR (VK_KHR_shader_fma) and carry the exact
single-rounding contract through RTE rounding, denorm-preserve and
float_controls2 facts. They win whenever the profile admits one.

Every other profile lowers scalar.fmaf/vector.fmaf to GLSL.std.450 Fma, which
any Vulkan device accepts (Float16/Float64 capabilities aside). The Vulkan
spec does not guarantee that Fma rounds once: its precision is that of a
separate multiply and add unless the implementation fuses it. NVIDIA
hardware executes it as one FFMA (single rounding); other drivers may not.
These rows replace the earlier contract-only OpFMul+OpFAdd fallback: they
cover every source that fallback covered, also admit sources without
`contract`, and on NVIDIA give the same fused result the native and amdgpu
paths compute.
"""

from loom.dialect.scalar import math as scalar_math
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
from loom.target.arch.spirv.extended_math import (
    EXTENDED_MATH_INSTRUCTIONS,
    FUSED_MATH_OPERATIONS,
)
from loom.target.arch.spirv.ordinary_vector import OrdinaryVectorType
from loom.target.arch.spirv.ordinary_vector_float import (
    FUSED_MULTIPLY_ADD_INSTRUCTIONS,
    FusedMultiplyAddInstruction,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    ValueRef,
    Vector,
)

# Native fused rows outrank the GLSL.std.450 Fma fallback, which is selected
# only when no native row's guards hold. Within the fallback, the row for
# sources carrying nnan (no NaN quieting) is the more specific one.
_GLSL_FMA_PRIORITY = 0
_GLSL_FMA_NNAN_PRIORITY = 1
_NATIVE_PRIORITY_BASE = 2


def _source_shapes(value_type) -> tuple:
    if isinstance(value_type, OrdinaryVectorType):
        return (
            (
                vector.vector_fmaf,
                Vector(
                    value_type.component_type.source_types[0],
                    lanes=value_type.lane_count,
                ),
            ),
        )
    return (
        (scalar_math.scalar_fmaf, Scalar(value_type.source_types[0])),
        (vector.vector_fmaf, Vector(value_type.source_types[0], lanes=1)),
    )


def _fused_multiply_add_emits(
    instruction: FusedMultiplyAddInstruction,
) -> tuple[EmitDescriptorOp, ...]:
    return _quiet_fused_emits(
        instruction.key,
        instruction.result_type,
        quiet_nan="nnan" not in instruction.required_fastmath_flags,
    )


def _quiet_fused_emits(
    descriptor_key: str, value_type, *, quiet_nan: bool
) -> tuple[EmitDescriptorOp, ...]:
    # Vulkan permits signaling NaNs to survive floating-point instructions.
    # Preserve the fused rounded result, but make arithmetic NaNs quiet.
    result = ValueRef.temporary("fused") if quiet_nan else ValueRef.result("result")
    emits = [
        emit_descriptor_op(
            descriptor=logical_core_descriptor(descriptor_key),
            operands={name: ValueRef.operand(name) for name in ("a", "b", "c")},
            results={"dst": result},
            result_types={"dst": DescriptorResultType()} if quiet_nan else None,
        )
    ]
    if not quiet_nan:
        return tuple(emits)
    scalar = (
        value_type.component_type
        if isinstance(value_type, OrdinaryVectorType)
        else value_type
    )
    nan = ValueRef.temporary("nan")
    quiet = ValueRef.temporary("quiet_nan")
    emits.extend(
        (
            emit_descriptor_op(
                descriptor=logical_core_descriptor(
                    f"spirv.op_f_unord_not_equal.{value_type.suffix}"
                ),
                operands={"lhs": result, "rhs": result},
                results={"dst": nan},
                result_types={"dst": DescriptorResultType()},
            ),
            EmitDescriptorOp(
                descriptor=logical_core_descriptor(
                    f"spirv.op_constant.{scalar.suffix}"
                ),
                results={"dst": quiet},
                result_types={"dst": DescriptorResultType()},
                immediates={
                    f"{scalar.suffix}_bits": {
                        "f16": 0x7E00,
                        "f32": 0x7FC00000,
                        "f64": 0x7FF8000000000000,
                    }[scalar.suffix]
                },
                form=DescriptorEmitForm.CONST,
            ),
        )
    )
    if isinstance(value_type, OrdinaryVectorType):
        lanes = ValueRef.temporary("quiet_nan_lanes")
        emits.append(
            emit_descriptor_op(
                descriptor=logical_core_descriptor(
                    f"spirv.op_composite_construct.{value_type.suffix}"
                ),
                operands={
                    f"component{lane}": quiet for lane in range(value_type.lane_count)
                },
                results={"dst": lanes},
                result_types={"dst": DescriptorResultType()},
            )
        )
        quiet = lanes
    emits.append(
        emit_descriptor_op(
            descriptor=logical_core_descriptor(f"spirv.op_select.{value_type.suffix}"),
            operands={"condition": nan, "true_value": quiet, "false_value": result},
            results={"dst": ValueRef.result("result")},
        )
    )
    return tuple(emits)


def fused_multiply_add_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for instruction in FUSED_MULTIPLY_ADD_INSTRUCTIONS:
        value_type = instruction.result_type
        descriptor = logical_core_descriptor(instruction.key)
        for source_op, source_type in _source_shapes(value_type):
            rules.append(
                DescriptorRule(
                    source_op=source_op,
                    descriptor=descriptor,
                    # Prefer the least restrictive environment allowed by the source.
                    priority=_NATIVE_PRIORITY_BASE
                    + len(instruction.required_fastmath_flags),
                    guards=(
                        # Identify the type family before considering permissions;
                        # then reject inapplicable policies before matching operands.
                        Guard.value_type("a", source_type),
                        *(
                            Guard.instance_flags_has_all("fastmath", flag)
                            for flag in instruction.required_fastmath_flags
                        ),
                        *(
                            Guard.value_type(name, source_type)
                            for name in ("b", "c", "result")
                        ),
                        *descriptor_feature_guards(descriptor),
                    ),
                    emit=_fused_multiply_add_emits(instruction),
                )
            )
    rules.extend(glsl_fma_fallback_rules())
    return tuple(rules)


def glsl_fma_fallback_rules() -> tuple[DescriptorRule, ...]:
    """GLSL.std.450 Fma for every float fmaf source no native row admits."""
    rules = []
    for instruction in EXTENDED_MATH_INSTRUCTIONS:
        if instruction.operation not in FUSED_MATH_OPERATIONS:
            continue
        value_type = instruction.value_type
        descriptor = logical_core_descriptor(instruction.descriptor_key)
        for source_op, source_type in _source_shapes(value_type):
            for quiet_nan in (True, False):
                rules.append(
                    DescriptorRule(
                        source_op=source_op,
                        descriptor=descriptor,
                        priority=(
                            _GLSL_FMA_PRIORITY if quiet_nan else _GLSL_FMA_NNAN_PRIORITY
                        ),
                        guards=(
                            Guard.value_type("a", source_type),
                            *(
                                ()
                                if quiet_nan
                                else (Guard.instance_flags_has_all("fastmath", "nnan"),)
                            ),
                            *(
                                Guard.value_type(name, source_type)
                                for name in ("b", "c", "result")
                            ),
                            *descriptor_feature_guards(descriptor),
                        ),
                        emit=_quiet_fused_emits(
                            instruction.descriptor_key, value_type, quiet_nan=quiet_nan
                        ),
                    )
                )
    return tuple(rules)
