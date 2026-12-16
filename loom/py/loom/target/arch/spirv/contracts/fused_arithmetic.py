# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Capability-qualified, single-rounding scalar and vector FMA contracts.

Sources that carry `contract` declare fusion optional: the separately rounded
multiply and add is an admitted evaluation. When no native single-rounding row
is available for such a source, it lowers to OpFMul and OpFAdd instead of
being rejected. Sources without `contract` keep the exact single-rounding
contract and are rejected when the profile lacks the required features.
"""

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import math as scalar_math
from loom.dialect.vector import defs as vector
from loom.target.arch.spirv.contracts.descriptor_rule import (
    descriptor_feature_guards,
    emit_descriptor_op,
    logical_core_descriptor,
)
from loom.target.arch.spirv.ordinary_vector import (
    ORDINARY_VECTOR_COMPONENT_TYPES,
    ORDINARY_VECTOR_TYPES,
    OrdinaryVectorType,
)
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
    SourceOpProject,
    ValueRef,
    Vector,
)

# Native fused rows outrank the contracted fallback, which is selected only
# when no native row's guards hold for a source that permits it.
_NATIVE_PRIORITY_BASE = 1

# Floating-point permissions projected onto separately rounded fallback steps.
# `contract` is always present on the source, so the steps are not decorated
# NoContraction and the driver may still fuse them.
_FALLBACK_FASTMATH = SourceOpProject.instance_flags(
    mask=sum(
        scalar_arithmetic.FastMathFlags.case(flag).value
        for flag in ("contract", "nnan", "ninf", "nsz")
    )
)

_FLOAT_SUFFIXES = frozenset(("f16", "f32", "f64"))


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
    # Vulkan permits signaling NaNs to survive floating-point instructions.
    # Preserve the native rounded result, but make arithmetic NaNs quiet.
    quiet_nan = "nnan" not in instruction.required_fastmath_flags
    result = ValueRef.temporary("fused") if quiet_nan else ValueRef.result("result")
    emits = [
        emit_descriptor_op(
            descriptor=logical_core_descriptor(instruction.key),
            operands={name: ValueRef.operand(name) for name in ("a", "b", "c")},
            results={"dst": result},
            result_types={"dst": DescriptorResultType()} if quiet_nan else None,
        )
    ]
    if not quiet_nan:
        return tuple(emits)
    value_type = instruction.result_type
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
    rules.extend(contracted_multiply_add_fallback_rules())
    return tuple(rules)


def contracted_multiply_add_fallback_rules() -> tuple[DescriptorRule, ...]:
    """Separately rounded multiply-add for sources that permit contraction."""
    rules = []
    for value_type in (*ORDINARY_VECTOR_COMPONENT_TYPES, *ORDINARY_VECTOR_TYPES):
        scalar = (
            value_type.component_type
            if isinstance(value_type, OrdinaryVectorType)
            else value_type
        )
        if scalar.suffix not in _FLOAT_SUFFIXES:
            continue
        multiply = logical_core_descriptor(f"spirv.op_fmul.{value_type.suffix}")
        add = logical_core_descriptor(f"spirv.op_fadd.{value_type.suffix}")
        product = ValueRef.temporary("product")
        emits = (
            emit_descriptor_op(
                descriptor=multiply,
                operands={"lhs": ValueRef.operand("a"), "rhs": ValueRef.operand("b")},
                results={"dst": product},
                result_types={"dst": DescriptorResultType()},
                immediates={"fastmath": _FALLBACK_FASTMATH},
            ),
            emit_descriptor_op(
                descriptor=add,
                operands={"lhs": product, "rhs": ValueRef.operand("c")},
                results={"dst": ValueRef.result("result")},
                immediates={"fastmath": _FALLBACK_FASTMATH},
            ),
        )
        for source_op, source_type in _source_shapes(value_type):
            rules.append(
                DescriptorRule(
                    source_op=source_op,
                    descriptor=add,
                    priority=0,
                    guards=(
                        Guard.value_type("a", source_type),
                        Guard.instance_flags_has_all("fastmath", "contract"),
                        *(
                            Guard.value_type(name, source_type)
                            for name in ("b", "c", "result")
                        ),
                        *descriptor_feature_guards(multiply, add),
                    ),
                    emit=emits,
                )
            )
    return tuple(rules)
