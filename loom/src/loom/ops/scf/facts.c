// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Fact implementations for the scf dialect.

#include "loom/ir/facts.h"

#include "loom/analysis/condition_facts.h"
#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scf/canonicalize.h"
#include "loom/ops/scf/ops.h"
#include "loom/util/fact_table.h"

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//

static bool loom_scf_lookup_key_is_reachable(loom_value_facts_t selector,
                                             int64_t key) {
  return key >= selector.range_lo && key <= selector.range_hi &&
         (selector.known_divisor == 1 || key % selector.known_divisor == 0);
}

// Each reachable key covers one distinct multiple in the selector range.
// Round the endpoints inward in units of the divisor. The unsigned distance
// between the quotients is one less than the number of possible selectors,
// even for the full signed 64-bit range.
static bool loom_scf_lookup_default_is_reachable(
    loom_value_facts_t selector, iree_host_size_t covered_count) {
  const int64_t divisor = selector.known_divisor;
  int64_t first = selector.range_lo;
  int64_t last = selector.range_hi;
  if (divisor > 1) {
    first = first / divisor + (first % divisor > 0);
    last = last / divisor - (last % divisor < 0);
  }
  return (uint64_t)last - (uint64_t)first >= covered_count;
}

iree_host_size_t loom_scf_lookup_mark_reachable_rows(
    loom_attribute_t keys, loom_value_facts_t selector, bool* reachable_rows,
    iree_host_size_t* out_first_row) {
  iree_host_size_t covered_count = 0;
  *out_first_row = keys.count;
  for (uint16_t i = 0; i < keys.count; ++i) {
    reachable_rows[i] =
        loom_scf_lookup_key_is_reachable(selector, keys.i64_array[i]);
    if (reachable_rows[i]) {
      if (covered_count == 0) {
        *out_first_row = i;
      }
      ++covered_count;
    }
  }
  reachable_rows[keys.count] =
      loom_scf_lookup_default_is_reachable(selector, covered_count);
  return covered_count;
}

static void loom_scf_apply_selector_distribution(
    const loom_module_t* module, const loom_op_t* op, uint16_t result_index,
    loom_value_facts_t selector_facts, loom_value_facts_t* facts) {
  loom_value_facts_propagate_binary_distribution(*facts, selector_facts, facts);
  if (loom_value_facts_is_lane_varying(*facts)) {
    loom_value_facts_mark_lane_distribution_for_type(
        loom_module_value_type(module, loom_op_const_results(op)[result_index]),
        facts);
  }
}

static bool loom_scf_select_arms_are_proven_equal(
    const loom_op_t* op, const loom_value_facts_t* operand_facts) {
  if (loom_scf_select_true_value(op) == loom_scf_select_false_value(op)) {
    return true;
  }
  return loom_value_facts_is_exact(operand_facts[1]) &&
         loom_value_facts_equal(operand_facts[1], operand_facts[2]);
}

static iree_status_t loom_scf_meet_result_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, uint16_t result_index, loom_value_facts_t lhs,
    loom_value_facts_t rhs, loom_value_facts_t* out_facts) {
  const loom_value_id_t* results = loom_op_const_results(op);
  loom_value_id_t result_id = results[result_index];
  return loom_value_fact_table_meet_for_type(
      context->table, module, loom_module_value_type(module, result_id),
      context->table, lhs, context->table, rhs, out_facts);
}

static iree_status_t loom_scf_lookup_meet_row_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, uint16_t result_count, iree_host_size_t row_index,
    const loom_value_facts_t* operand_facts, iree_host_size_t first_row_index,
    loom_value_facts_t* result_facts) {
  iree_host_size_t row_offset = 1 + row_index * result_count;
  for (uint16_t i = 0; i < result_count; ++i) {
    const loom_value_facts_t* candidate = &operand_facts[row_offset + i];
    if (first_row_index == IREE_HOST_SIZE_MAX) {
      result_facts[i] = *candidate;
    } else {
      IREE_RETURN_IF_ERROR(
          loom_scf_meet_result_facts(context, module, op, i, result_facts[i],
                                     *candidate, &result_facts[i]));
      // A different row can select a different value at each invocation.
      // Identical SSA inputs do not depend on the selector's distribution.
      const loom_value_id_t* operands = loom_op_const_operands(op);
      if (operands[row_offset + i] !=
          operands[1 + first_row_index * result_count + i]) {
        loom_scf_apply_selector_distribution(module, op, i, operand_facts[0],
                                             &result_facts[i]);
      }
    }
  }
  return iree_ok_status();
}

// Refines an arm that is the index difference of the comparison operands, as
// in `select(a uge b, a - b, 0)`. The selected edge orders the operands, so
// the difference has a known sign on that arm. The relation must already be
// equivalent in mathematical order under the ambient operand facts, and each
// refined endpoint must be computable without leaving the signed fact
// lattice, mirroring the ordered-operand rule of index.sub itself.
static void loom_scf_select_refine_difference_arm_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_condition_integer_comparison_t* comparison,
    loom_value_id_t lhs_identity, loom_value_id_t rhs_identity,
    loom_value_id_t arm, bool assumed_truth, loom_value_facts_t* arm_facts) {
  const loom_value_t* arm_value = loom_module_value(module, arm);
  if (loom_value_is_block_arg(arm_value)) {
    return;
  }
  const loom_op_t* sub = loom_value_def_op(arm_value);
  if (!loom_index_sub_isa(sub)) {
    return;
  }
  const loom_value_id_t minuend = loom_index_sub_lhs(sub);
  const loom_value_id_t subtrahend = loom_index_sub_rhs(sub);
  const loom_value_id_t minuend_identity =
      loom_value_fact_table_query_identity(context->table, minuend);
  const loom_value_id_t subtrahend_identity =
      loom_value_fact_table_query_identity(context->table, subtrahend);
  const bool swapped =
      minuend_identity == rhs_identity && subtrahend_identity == lhs_identity;
  if (!swapped && (minuend_identity != lhs_identity ||
                   subtrahend_identity != rhs_identity)) {
    return;
  }
  const loom_value_facts_t lhs_facts =
      loom_value_fact_table_lookup(context->table, comparison->lhs);
  const loom_value_facts_t rhs_facts =
      loom_value_fact_table_lookup(context->table, comparison->rhs);
  loom_symbolic_integer_relation_t relation;
  if (!loom_condition_integer_comparison_equivalent_relation(
          comparison, module, context, assumed_truth, &lhs_facts, &rhs_facts,
          &relation)) {
    return;
  }
  // Orient the relation as `minuend <relation> subtrahend`.
  if (swapped) {
    relation = loom_symbolic_integer_relation_swap(relation);
  }
  const loom_value_facts_t minuend_facts =
      loom_value_fact_table_lookup(context->table, minuend);
  const loom_value_facts_t subtrahend_facts =
      loom_value_fact_table_lookup(context->table, subtrahend);
  int64_t lower = arm_facts->range_lo;
  int64_t upper = arm_facts->range_hi;
  int64_t endpoint = 0;
  const bool lower_fits = iree_checked_sub_i64(
      minuend_facts.range_hi, subtrahend_facts.range_lo, &endpoint);
  const bool upper_fits = iree_checked_sub_i64(
      minuend_facts.range_lo, subtrahend_facts.range_hi, &endpoint);
  switch (relation) {
    case LOOM_SYMBOLIC_INTEGER_RELATION_GT:
      if (lower_fits) {
        lower = iree_max(lower, INT64_C(1));
      }
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_GE:
      if (lower_fits) {
        lower = iree_max(lower, INT64_C(0));
      }
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_LT:
      if (upper_fits) {
        upper = iree_min(upper, INT64_C(-1));
      }
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_LE:
      if (upper_fits) {
        upper = iree_min(upper, INT64_C(0));
      }
      break;
    case LOOM_SYMBOLIC_INTEGER_RELATION_EQ:
      if (lower_fits && upper_fits) {
        lower = iree_max(lower, INT64_C(0));
        upper = iree_min(upper, INT64_C(0));
      }
      break;
    default:
      return;
  }
  // An empty interval means this arm is never selected; keep the ambient facts
  // rather than publishing a contradiction.
  if (lower > upper) {
    return;
  }
  arm_facts->range_lo = lower;
  arm_facts->range_hi = upper;
  loom_value_facts_recompute_flags(arm_facts);
}

static void loom_scf_select_refine_arm_facts(loom_fact_context_t* context,
                                             const loom_module_t* module,
                                             const loom_op_t* op,
                                             loom_value_facts_t arm_facts[2]) {
  const loom_type_t type =
      loom_module_value_type(module, loom_scf_select_true_value(op));
  const loom_scalar_type_t scalar_type = loom_type_element_type(type);
  if (!loom_type_is_scalar(type) ||
      !(loom_scalar_type_is_integer(scalar_type) ||
        scalar_type == LOOM_SCALAR_TYPE_INDEX ||
        scalar_type == LOOM_SCALAR_TYPE_OFFSET)) {
    return;
  }
  const loom_value_t* condition = loom_module_value(
      module, loom_value_fact_table_query_identity(
                  context->table, loom_scf_select_condition(op)));
  if (loom_value_is_block_arg(condition)) {
    return;
  }
  loom_condition_integer_comparison_t comparison;
  if (!loom_condition_integer_comparison_describe(
          module, loom_value_def_op(condition), &comparison)) {
    return;
  }
  const loom_value_id_t lhs_identity =
      loom_value_fact_table_query_identity(context->table, comparison.lhs);
  const loom_value_id_t rhs_identity =
      loom_value_fact_table_query_identity(context->table, comparison.rhs);
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0; i < 2; ++i) {
    const loom_value_id_t arm_identity =
        loom_value_fact_table_query_identity(context->table, operands[i + 1]);
    if (arm_identity != lhs_identity && arm_identity != rhs_identity) {
      if (scalar_type == LOOM_SCALAR_TYPE_INDEX) {
        loom_scf_select_refine_difference_arm_facts(
            context, module, &comparison, lhs_identity, rhs_identity,
            operands[i + 1], i == 0, &arm_facts[i]);
      }
      continue;
    }
    loom_value_facts_t lhs =
        arm_identity == lhs_identity
            ? arm_facts[i]
            : loom_value_fact_table_lookup(context->table, comparison.lhs);
    loom_value_facts_t rhs =
        arm_identity == rhs_identity
            ? arm_facts[i]
            : loom_value_fact_table_lookup(context->table, comparison.rhs);
    loom_condition_integer_comparison_refine_facts(&comparison, module, context,
                                                   i == 0, &lhs, &rhs);
    arm_facts[i] = arm_identity == lhs_identity ? lhs : rhs;
  }
}

iree_status_t loom_scf_select_facts(loom_fact_context_t* context,
                                    const loom_module_t* module,
                                    const loom_op_t* op,
                                    const loom_value_facts_t* operand_facts,
                                    loom_value_facts_t* result_facts) {
  if (loom_value_facts_is_exact(operand_facts[0])) {
    result_facts[0] =
        operand_facts[0].range_lo ? operand_facts[1] : operand_facts[2];
    return iree_ok_status();
  }
  if (loom_scf_select_arms_are_proven_equal(op, operand_facts)) {
    result_facts[0] = operand_facts[1];
    return iree_ok_status();
  }
  loom_value_facts_t arm_facts[2] = {operand_facts[1], operand_facts[2]};
  loom_scf_select_refine_arm_facts(context, module, op, arm_facts);
  IREE_RETURN_IF_ERROR(loom_scf_meet_result_facts(
      context, module, op, 0, arm_facts[0], arm_facts[1], &result_facts[0]));
  loom_scf_apply_selector_distribution(module, op, 0, operand_facts[0],
                                       &result_facts[0]);
  return iree_ok_status();
}

iree_status_t loom_scf_lookup_facts(loom_fact_context_t* context,
                                    const loom_module_t* module,
                                    const loom_op_t* op,
                                    const loom_value_facts_t* operand_facts,
                                    loom_value_facts_t* result_facts) {
  const loom_attribute_t case_keys = loom_scf_lookup_case_keys(op);
  const loom_value_facts_t selector = operand_facts[0];
  if (loom_value_facts_is_exact(selector)) {
    const iree_host_size_t row_index =
        loom_attr_find_sorted_i64(case_keys, selector.range_lo);
    for (uint16_t i = 0; i < op->result_count; ++i) {
      result_facts[i] = operand_facts[1 + row_index * op->result_count + i];
    }
    return iree_ok_status();
  }

  iree_host_size_t first_row_index = IREE_HOST_SIZE_MAX;
  iree_host_size_t covered_count = 0;
  for (uint16_t i = 0; i < case_keys.count; ++i) {
    if (!loom_scf_lookup_key_is_reachable(selector, case_keys.i64_array[i])) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_scf_lookup_meet_row_facts(
        context, module, op, op->result_count, i, operand_facts,
        first_row_index, result_facts));
    if (covered_count == 0) {
      first_row_index = i;
    }
    ++covered_count;
  }
  if (loom_scf_lookup_default_is_reachable(selector, covered_count)) {
    IREE_RETURN_IF_ERROR(loom_scf_lookup_meet_row_facts(
        context, module, op, op->result_count, case_keys.count, operand_facts,
        first_row_index, result_facts));
  }
  return iree_ok_status();
}
