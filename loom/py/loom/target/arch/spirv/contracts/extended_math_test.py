# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.target.arch.spirv.contracts.extended_math import (
    SPIRV_EXTENDED_MATH_CONTRACT_CASES,
)
from loom.target.arch.spirv.contracts.logical_core import (
    SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT,
)
from loom.target.arch.spirv.extended_math import EXTENDED_MATH_OPERATIONS
from loom.target.contracts import GuardKind, TypePattern, ValueRef

_OPERATIONS_BY_SOURCE_KEY = {
    operation.source_op_key: operation for operation in EXTENDED_MATH_OPERATIONS
}


def _expected_rule_matrix() -> set[tuple[str, TypePattern, str]]:
    expected: set[tuple[str, TypePattern, str]] = set()
    for operation in EXTENDED_MATH_OPERATIONS:
        for source_type in operation.source_types:
            expected.add(
                (
                    f"scalar.{operation.source_op_key}",
                    TypePattern.scalar(source_type),
                    "spirv.op_ext_inst.glsl_std_450."
                    f"{operation.source_op_key}.{source_type}",
                )
            )
            for lane_count in (1, 2, 3, 4):
                suffix = (
                    source_type if lane_count == 1 else f"v{lane_count}{source_type}"
                )
                expected.add(
                    (
                        f"vector.{operation.source_op_key}",
                        TypePattern.vector(source_type, lanes=lane_count),
                        "spirv.op_ext_inst.glsl_std_450."
                        f"{operation.source_op_key}.{suffix}",
                    )
                )
    return expected


def test_extended_math_contract_covers_scalar_and_native_vector_shapes() -> None:
    actual: set[tuple[str, TypePattern, str]] = set()
    for rule in SPIRV_EXTENDED_MATH_CONTRACT_CASES:
        type_guards = {
            guard.field: guard.type_pattern
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE
        }
        operation_key = rule.source_op.name.split(".", 1)[1]
        operation = _OPERATIONS_BY_SOURCE_KEY[operation_key]
        operand_names = operation.operand_names
        assert type_guards.keys() == {*operand_names, "result"}
        assert all(
            type_guards[operand_name] == type_guards["result"]
            for operand_name in operand_names
        )
        actual.add((rule.source_op.name, type_guards["result"], rule.descriptor.key))

        flag_guards = [
            guard
            for guard in rule.guards
            if guard.kind == GuardKind.INSTANCE_FLAGS_HAS_ALL
        ]
        flag_field = "math" if operation_key in ("sinf", "cosf") else "fastmath"
        assert all(guard.field == flag_field for guard in flag_guards)
        assert tuple(guard.enum_keyword for guard in flag_guards) == (
            operation.required_fastmath_flags
        )

        native = [step for step in rule.emit if step.descriptor is rule.descriptor]
        assert len(native) == 1
        if len(rule.emit) == 1:
            assert native[0].operands == {
                operand_name: ValueRef.operand(operand_name)
                for operand_name in operand_names
            }
            assert native[0].results == {"dst": ValueRef.result("result")}
            assert any(
                guard.kind == GuardKind.VALUE_POSITIVE_NORMAL_FINITE
                for guard in rule.guards
            ) == (operation_key in ("logf", "log2f"))
        else:
            assert operation_key in ("logf", "log2f")
            assert rule.emit[-1].results == {"dst": ValueRef.result("result")}

    assert actual == _expected_rule_matrix()


def test_extended_math_contract_is_bound_into_the_shipping_fragment() -> None:
    fragment_case_ids = {
        id(contract_case)
        for contract_case in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases
    }
    assert all(
        id(contract_case) in fragment_case_ids
        for contract_case in SPIRV_EXTENDED_MATH_CONTRACT_CASES
    )


def test_strict_roots_have_no_native_row() -> None:
    # GLSL.std.450 Sqrt and InverseSqrt are not correctly rounded on Vulkan, so
    # only `afn` sources may select them. Strict roots reach SPIR-V through the
    # spirv-math policy's sqrt-rounded-f64 recipe, whose estimate is the
    # binary64 InverseSqrt row.
    root_ops = {
        f"{domain}.{key}"
        for domain in ("scalar", "vector")
        for key in ("sqrtf", "rsqrtf")
    }
    binary64_estimates = set()
    for rule in SPIRV_LOGICAL_CORE_CONTRACT_FRAGMENT.cases:
        if rule.source_op.name not in root_ops:
            continue
        permissions = {
            guard.enum_keyword
            for guard in rule.guards
            if guard.kind == GuardKind.INSTANCE_FLAGS_HAS_ALL
        }
        assert "afn" in permissions, rule.descriptor.key
        result = next(
            guard.type_pattern
            for guard in rule.guards
            if guard.kind == GuardKind.VALUE_TYPE and guard.field == "result"
        )
        if rule.source_op.name.endswith("rsqrtf") and result.elements == ("f64",):
            binary64_estimates.add(rule.descriptor.key)
    assert binary64_estimates == {
        "spirv.op_ext_inst.glsl_std_450.rsqrtf.f64",
        *(
            f"spirv.op_ext_inst.glsl_std_450.rsqrtf.v{lanes}f64"
            for lanes in (2, 3, 4)
        ),
    }
