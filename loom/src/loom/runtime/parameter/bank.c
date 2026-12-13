// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/parameter/bank.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/runtime/program/sources.h"

struct loom_runtime_parameter_bank_t {
  // Allocator owning this bank and its trailing buffer/plan arrays.
  iree_allocator_t host_allocator;
  // Number of domain slots, including NULL slots during partial construction.
  iree_host_size_t count;
  // Owned physical group; every invocation residency borrows this registration.
  // Borrowed from the donor when shared is non-NULL.
  loom_runtime_residency_group_t* group;
  // KS shared weights: the donor's table entry when this bank borrows its
  // plans, group and root view; NULL for an owned bank.
  void* shared;
  // Owned fixed-root views followed by count owned weight-plan pointers and
  // count alignment exponents (log2 of each root's promised byte alignment).
  iree_hal_buffer_t* buffers[];
};

static loom_runtime_weights_t** loom_runtime_parameter_bank_plans(
    const loom_runtime_parameter_bank_t* bank) {
  return (loom_runtime_weights_t**)(bank->buffers + bank->count);
}

static uint8_t* loom_runtime_parameter_bank_alignments(
    const loom_runtime_parameter_bank_t* bank) {
  return (uint8_t*)(loom_runtime_parameter_bank_plans(bank) + bank->count);
}

static iree_status_t loom_runtime_parameter_bank_allocate_range(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, uint32_t first, uint32_t count,
    loom_runtime_memory_arena_t* arena, iree_allocator_t host_allocator,
    loom_runtime_parameter_bank_t** out_bank) {
  *out_bank = NULL;
  if (!count) {
    return iree_ok_status();
  }
  loom_runtime_parameter_bank_t* bank = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*bank), count,
      sizeof(iree_hal_buffer_t*) + sizeof(loom_runtime_weights_t*) +
          sizeof(uint8_t),
      (void**)&bank));
  bank->host_allocator = host_allocator;
  bank->count = count;
  *out_bank = bank;
  loom_runtime_weights_t** plans = loom_runtime_parameter_bank_plans(bank);
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const loom_cmd_program_parameter_root_t reflected =
        loom_cmd_program_parameter_root_at(program, first + i);
    loom_runtime_parameter_bank_alignments(bank)[i] =
        (uint8_t)iree_math_count_trailing_zeros_u64(
            iree_max(reflected.minimum_alignment, 1));
    const loom_runtime_weight_root_t root = {program, reflected,
                                             &bank->buffers[i]};
    status = loom_runtime_weights_allocate(
        loom_runtime_device_handle(device),
        loom_runtime_device_transfer_queue(device),
        loom_runtime_device_dispatch_queue(device),
        loom_runtime_pool_storage(pool), loom_runtime_pool_memory(pool),
        loom_runtime_pool_weight_geometry(pool), arena,
        loom_runtime_pool_workspace(pool), 0, 1, &root, host_allocator,
        &plans[i]);
  }
  if (iree_status_is_ok(status)) {
    status = loom_runtime_residency_group_allocate(
        loom_runtime_pool_residency_cache(pool), count, plans, host_allocator,
        &bank->group);
  }
  return status;
}

iree_status_t loom_runtime_parameter_bank_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, iree_allocator_t host_allocator,
    loom_runtime_parameter_bank_t** out_bank) {
  return loom_runtime_parameter_bank_allocate_range(
      device, pool, program, 0,
      program ? program->requirements.fixed_buffer_count : 0, NULL,
      host_allocator, out_bank);
}

iree_status_t loom_runtime_parameter_bank_allocate_domain(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, uint32_t domain,
    loom_runtime_memory_arena_t* arena, iree_allocator_t host_allocator,
    loom_runtime_parameter_bank_t** out_bank) {
  return loom_runtime_parameter_bank_allocate_range(
      device, pool, program, domain, 1, arena, host_allocator, out_bank);
}

iree_host_size_t loom_runtime_parameter_bank_count(
    const loom_runtime_parameter_bank_t* bank) {
  return bank ? bank->count : 0;
}

loom_runtime_weights_t* loom_runtime_parameter_bank_weights(
    const loom_runtime_parameter_bank_t* bank, iree_host_size_t index) {
  return loom_runtime_parameter_bank_plans(bank)[index];
}

iree_hal_buffer_t* const* loom_runtime_parameter_bank_buffers(
    const loom_runtime_parameter_bank_t* bank) {
  return bank ? bank->buffers : NULL;
}

loom_runtime_residency_group_t* loom_runtime_parameter_bank_group(
    const loom_runtime_parameter_bank_t* bank) {
  return bank ? bank->group : NULL;
}

static iree_status_t loom_runtime_parameter_bindings_check(
    iree_host_size_t count, const loom_runtime_parameter_binding_t* bindings,
    const loom_cmd_program_t* program, uint32_t* cursors) {
  if (count != (program ? program->requirements.fixed_buffer_count : 0)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stage checkpoint domain count differs");
  }
  if (!count) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_runtime_parameter_binding_t binding = bindings[i];
    const loom_cmd_program_parameter_root_t root =
        loom_cmd_program_parameter_root_at(program, i);
    const uint8_t alignment =
        loom_runtime_parameter_bank_alignments(binding.bank)[binding.domain];
    if (iree_hal_buffer_byte_length(binding.bank->buffers[binding.domain]) !=
            root.required_byte_length ||
        (UINT64_C(1) << alignment) != iree_max(root.minimum_alignment, 1)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "stage parameter root %zu differs", i);
    }
  }
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0;
       i < program->parameters.count && iree_status_is_ok(status); ++i) {
    const loom_cmd_program_parameter_t actual =
        loom_cmd_program_parameter_at(program, i);
    const uint32_t ordinal = actual.fixed_buffer_index;
    const loom_runtime_parameter_binding_t binding = bindings[ordinal];
    const loom_runtime_weights_t* plan =
        loom_runtime_parameter_bank_weights(binding.bank, binding.domain);
    const uint32_t cursor = cursors[ordinal]++;
    if (cursor == loom_runtime_weights_parameter_count(plan)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "stage parameter domain %u has extra rows", ordinal);
    } else {
      const loom_cmd_program_parameter_t expected =
          loom_runtime_weights_parameter_at(plan, cursor);
      if (!iree_string_view_equal(expected.key, actual.key) ||
          expected.byte_offset != actual.byte_offset ||
          expected.byte_length != actual.byte_length ||
          expected.minimum_alignment != actual.minimum_alignment) {
        status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "stage parameter placement %u differs", i);
      }
    }
  }
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const loom_runtime_parameter_binding_t binding = bindings[i];
    if (cursors[i] != loom_runtime_weights_parameter_count(
                          loom_runtime_parameter_bank_weights(
                              binding.bank, binding.domain))) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "stage parameter domain %zu is missing rows", i);
    }
  }
  return status;
}

iree_status_t loom_runtime_parameter_bindings_check_layout(
    iree_host_size_t count, const loom_runtime_parameter_binding_t* bindings,
    const loom_cmd_program_t* program, iree_allocator_t host_allocator) {
  uint32_t inline_cursors[8] = {0};
  uint32_t* cursors = inline_cursors;
  if (count > IREE_ARRAYSIZE(inline_cursors)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, count, sizeof(*cursors), (void**)&cursors));
  }
  iree_status_t status =
      loom_runtime_parameter_bindings_check(count, bindings, program, cursors);
  if (cursors != inline_cursors) {
    iree_allocator_free(host_allocator, cursors);
  }
  return status;
}

iree_status_t loom_runtime_parameter_bank_check_layout(
    const loom_runtime_parameter_bank_t* bank,
    const loom_cmd_program_t* program) {
  const iree_host_size_t count = loom_runtime_parameter_bank_count(bank);
  loom_runtime_parameter_binding_t inline_bindings[8];
  uint32_t inline_cursors[8] = {0};
  loom_runtime_parameter_binding_t* bindings = inline_bindings;
  uint32_t* cursors = inline_cursors;
  if (count > IREE_ARRAYSIZE(inline_bindings)) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        bank->host_allocator, count, sizeof(*bindings) + sizeof(*cursors),
        (void**)&bindings));
    cursors = (uint32_t*)(bindings + count);
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    bindings[i] = (loom_runtime_parameter_binding_t){bank, (uint32_t)i};
  }
  iree_status_t status =
      loom_runtime_parameter_bindings_check(count, bindings, program, cursors);
  if (bindings != inline_bindings) {
    iree_allocator_free(bank->host_allocator, bindings);
  }
  return status;
}

bool loom_runtime_parameter_bank_matches_domain(
    const loom_runtime_parameter_bank_t* bank,
    const loom_cmd_program_t* program, uint32_t domain) {
  const loom_cmd_program_parameter_root_t root =
      loom_cmd_program_parameter_root_at(program, domain);
  if (iree_hal_buffer_byte_length(bank->buffers[0]) !=
          root.required_byte_length ||
      (UINT64_C(1) << loom_runtime_parameter_bank_alignments(bank)[0]) !=
          iree_max(root.minimum_alignment, 1)) {
    return false;
  }
  const loom_runtime_weights_t* weights =
      loom_runtime_parameter_bank_plans(bank)[0];
  const iree_host_size_t count = loom_runtime_weights_parameter_count(weights);
  iree_host_size_t cursor = 0;
  for (uint32_t i = 0; i < program->parameters.count; ++i) {
    const loom_cmd_program_parameter_t actual =
        loom_cmd_program_parameter_at(program, i);
    if (actual.fixed_buffer_index != domain) {
      continue;
    }
    if (cursor == count) {
      return false;
    }
    const loom_cmd_program_parameter_t expected =
        loom_runtime_weights_parameter_at(weights, cursor++);
    if (!iree_string_view_equal(expected.key, actual.key) ||
        expected.byte_offset != actual.byte_offset ||
        expected.byte_length != actual.byte_length ||
        expected.minimum_alignment != actual.minimum_alignment) {
      return false;
    }
  }
  return cursor == count;
}

void loom_runtime_parameter_bank_retire(loom_runtime_parameter_bank_t* bank,
                                        void (*wake)(void* user_data),
                                        void* user_data) {
  if (!bank) {
    return;
  }
  loom_runtime_weights_t** plans = loom_runtime_parameter_bank_plans(bank);
  for (iree_host_size_t i = 0; i < bank->count; ++i) {
    if (!bank->shared) {
      loom_runtime_weights_set_retirement_observer(plans[i], wake, user_data);
    }
    iree_hal_buffer_release(bank->buffers[i]);
    bank->buffers[i] = NULL;
  }
}

bool loom_runtime_parameter_bank_is_retired(
    loom_runtime_parameter_bank_t* bank) {
  if (!bank) {
    return true;
  }
  if (bank->shared) {
    // The donor owns plan retirement; this bank only held root views.
    return true;
  }
  loom_runtime_weights_t** plans = loom_runtime_parameter_bank_plans(bank);
  bool retired = true;
  for (iree_host_size_t i = 0; i < bank->count; ++i) {
    retired &= loom_runtime_weights_is_retired(plans[i]);
  }
  return retired;
}

iree_status_t loom_runtime_parameter_bank_await_retirement(
    loom_runtime_parameter_bank_t* bank) {
  if (!bank || bank->shared) {
    return iree_ok_status();
  }
  loom_runtime_weights_t** plans = loom_runtime_parameter_bank_plans(bank);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < bank->count; ++i) {
    status = iree_status_join(status,
                              loom_runtime_weights_await_retirement(plans[i]));
  }
  return status;
}

static void loom_runtime_shared_weights_release(void* entry);

iree_status_t loom_runtime_parameter_bank_free(
    loom_runtime_parameter_bank_t* bank) {
  if (!bank) {
    return iree_ok_status();
  }
  if (bank->shared) {
    for (iree_host_size_t i = 0; i < bank->count; ++i) {
      iree_hal_buffer_release(bank->buffers[i]);
      bank->buffers[i] = NULL;
    }
    loom_runtime_shared_weights_release(bank->shared);
    iree_allocator_free(bank->host_allocator, bank);
    return iree_ok_status();
  }
  loom_runtime_residency_group_free(bank->group);
  bank->group = NULL;
  loom_runtime_weights_t** plans = loom_runtime_parameter_bank_plans(bank);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < bank->count && iree_status_is_ok(status);
       ++i) {
    status = loom_runtime_weights_free(plans[i]);
    if (iree_status_is_ok(status)) {
      plans[i] = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_allocator_free(bank->host_allocator, bank);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// KS shared weights (ks-loom server/shared_weights.patch)
//===----------------------------------------------------------------------===//

#define KS_SHARED_MAX_ENTRIES 8
#define KS_SHARED_MAX_WAITERS 8

typedef struct ks_shared_entry_t {
  bool used;
  // False once the donor retires: no new borrows.
  bool offered;
  loom_runtime_pool_t* pool;
  char* identity;
  char donor[128];
  loom_runtime_weights_t* plan;
  // Retained while offered; borrowers retain their own reference.
  iree_hal_buffer_t* buffer;
  loom_runtime_residency_group_t* group;
  // Live borrowing banks.
  int borrows;
  void (*donor_wake)(void* user_data);
  void* donor_data;
} ks_shared_entry_t;

typedef struct ks_shared_waiter_t {
  void (*fn)(void* user_data, iree_status_t status);
  void* user_data;
} ks_shared_waiter_t;

static pthread_mutex_t ks_shared_mutex = PTHREAD_MUTEX_INITIALIZER;
static ks_shared_entry_t ks_shared_entries[KS_SHARED_MAX_ENTRIES];
static ks_shared_waiter_t ks_shared_waiters[KS_SHARED_MAX_WAITERS];

bool loom_runtime_shared_weights_enabled(void) {
  const char* value = getenv("LOOM_SHARED_WEIGHTS");
  return value && value[0] && strcmp(value, "0") != 0;
}

typedef struct ks_text_builder_t {
  char* data;
  iree_host_size_t length;
  iree_host_size_t capacity;
  iree_allocator_t allocator;
} ks_text_builder_t;

static iree_status_t ks_text_append(ks_text_builder_t* b, const char* text,
                                    iree_host_size_t length) {
  if (b->length + length + 1 > b->capacity) {
    iree_host_size_t capacity = iree_max(b->capacity * 2, 256);
    while (capacity < b->length + length + 1) capacity *= 2;
    IREE_RETURN_IF_ERROR(
        iree_allocator_realloc(b->allocator, capacity, (void**)&b->data));
    b->capacity = capacity;
  }
  memcpy(b->data + b->length, text, length);
  b->length += length;
  b->data[b->length] = 0;
  return iree_ok_status();
}

static iree_status_t ks_text_append_resolved(ks_text_builder_t* b,
                                             iree_string_view_t base,
                                             iree_string_view_t path,
                                             uint64_t* out_hash) {
  char* joined = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_path_resolve(base, path, b->allocator, &joined));
  char* real = realpath(joined, NULL);
  const char* name = real ? real : joined;
  // A policy is identified by its bytes (copies are equal); a checkpoint
  // source by its resolved file.
  iree_status_t status =
      out_hash ? iree_ok_status() : ks_text_append(b, name, strlen(name));
  if (iree_status_is_ok(status) && out_hash) {
    // FNV-1a over the file's bytes (policy programs are small).
    uint64_t hash = 0xcbf29ce484222325ull;
    FILE* file = fopen(name, "rb");
    if (!file) {
      status = iree_make_status(IREE_STATUS_NOT_FOUND,
                                "KS shared weights: cannot read policy '%s'",
                                name);
    } else {
      unsigned char chunk[65536];
      size_t n = 0;
      while ((n = fread(chunk, 1, sizeof(chunk), file)) > 0) {
        for (size_t i = 0; i < n; ++i) {
          hash = (hash ^ chunk[i]) * 0x100000001b3ull;
        }
      }
      fclose(file);
      *out_hash = hash;
    }
  }
  free(real);
  iree_allocator_free(b->allocator, joined);
  return status;
}

iree_status_t loom_runtime_shared_weights_identity(
    iree_string_view_t base_directory, uint32_t source_count,
    const loom_model_file_list_t* sources, iree_string_view_t policy,
    iree_allocator_t host_allocator, char** out_identity) {
  *out_identity = NULL;
  ks_text_builder_t b = {.allocator = host_allocator};
  iree_status_t status = iree_ok_status();
  for (uint32_t s = 0; s < source_count && iree_status_is_ok(status); ++s) {
    for (iree_host_size_t i = 0;
         i < sources[s].count && iree_status_is_ok(status); ++i) {
      status = ks_text_append(&b, "src=", 4);
      if (iree_status_is_ok(status)) {
        status = ks_text_append_resolved(&b, base_directory,
                                         sources[s].values[i].path, NULL);
      }
      if (iree_status_is_ok(status)) {
        status = ks_text_append(&b, ":", 1);
      }
      if (iree_status_is_ok(status)) {
        status = ks_text_append(&b, sources[s].values[i].format.data,
                                sources[s].values[i].format.size);
      }
      if (iree_status_is_ok(status)) {
        status = ks_text_append(&b, s + 1 < source_count ? ";" : "|", 1);
      }
    }
  }
  uint64_t hash = 0;
  if (iree_status_is_ok(status)) {
    status = ks_text_append(&b, "policy=", 7);
  }
  if (iree_status_is_ok(status)) {
    status = ks_text_append(&b, policy.data, policy.size);
  }
  if (iree_status_is_ok(status)) {
    status = ks_text_append_resolved(&b, base_directory, policy, &hash);
  }
  if (iree_status_is_ok(status)) {
    char text[32];
    int n = snprintf(text, sizeof(text), "#%016" PRIx64, hash);
    status = ks_text_append(&b, text, (iree_host_size_t)n);
  }
  if (iree_status_is_ok(status)) {
    *out_identity = b.data;
  } else {
    iree_allocator_free(host_allocator, b.data);
  }
  return status;
}

iree_status_t loom_runtime_shared_weights_offer(
    loom_runtime_pool_t* pool, const char* identity, iree_string_view_t donor,
    loom_runtime_weights_t* plan, iree_hal_buffer_t* buffer,
    loom_runtime_residency_group_t* group) {
  ks_shared_waiter_t waiters[KS_SHARED_MAX_WAITERS];
  iree_host_size_t waiter_count = 0;
  pthread_mutex_lock(&ks_shared_mutex);
  ks_shared_entry_t* entry = NULL;
  for (int i = 0; i < KS_SHARED_MAX_ENTRIES && !entry; ++i) {
    if (!ks_shared_entries[i].used) entry = &ks_shared_entries[i];
  }
  if (!entry) {
    pthread_mutex_unlock(&ks_shared_mutex);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "KS shared weights: offer table full");
  }
  memset(entry, 0, sizeof(*entry));
  entry->identity = strdup(identity);
  entry->used = true;
  entry->offered = true;
  entry->pool = pool;
  snprintf(entry->donor, sizeof(entry->donor), "%.*s", (int)donor.size,
           donor.data);
  entry->plan = plan;
  entry->buffer = buffer;
  iree_hal_buffer_retain(buffer);
  entry->group = group;
  for (int i = 0; i < KS_SHARED_MAX_WAITERS; ++i) {
    if (ks_shared_waiters[i].fn) {
      waiters[waiter_count++] = ks_shared_waiters[i];
      ks_shared_waiters[i] = (ks_shared_waiter_t){0};
    }
  }
  pthread_mutex_unlock(&ks_shared_mutex);
  fprintf(stderr,
          "KS shared weights: offer donor=%s bytes=%" PRIu64 " identity=%s\n",
          entry->donor, (uint64_t)iree_hal_buffer_byte_length(buffer),
          identity);
  for (iree_host_size_t i = 0; i < waiter_count; ++i) {
    waiters[i].fn(waiters[i].user_data, iree_ok_status());
  }
  return iree_ok_status();
}

static ks_shared_entry_t* ks_shared_find_plan(
    const loom_runtime_weights_t* plan) {
  for (int i = 0; i < KS_SHARED_MAX_ENTRIES; ++i) {
    if (ks_shared_entries[i].used && ks_shared_entries[i].plan == plan) {
      return &ks_shared_entries[i];
    }
  }
  return NULL;
}

static void ks_shared_entry_clear(ks_shared_entry_t* entry) {
  free(entry->identity);
  memset(entry, 0, sizeof(*entry));
}

void loom_runtime_shared_weights_withdraw(loom_runtime_weights_t* plan,
                                          void (*wake)(void* user_data),
                                          void* user_data) {
  if (!plan) return;
  iree_hal_buffer_t* buffer = NULL;
  pthread_mutex_lock(&ks_shared_mutex);
  ks_shared_entry_t* entry = ks_shared_find_plan(plan);
  if (entry) {
    entry->offered = false;
    buffer = entry->buffer;
    entry->buffer = NULL;
    entry->donor_wake = wake;
    entry->donor_data = user_data;
    if (entry->borrows == 0) ks_shared_entry_clear(entry);
  }
  pthread_mutex_unlock(&ks_shared_mutex);
  iree_hal_buffer_release(buffer);
}

bool loom_runtime_shared_weights_is_borrowed(
    const loom_runtime_weights_t* plan) {
  if (!plan) return false;
  pthread_mutex_lock(&ks_shared_mutex);
  ks_shared_entry_t* entry = ks_shared_find_plan(plan);
  const bool borrowed = entry && entry->borrows > 0;
  pthread_mutex_unlock(&ks_shared_mutex);
  return borrowed;
}

static void loom_runtime_shared_weights_release(void* opaque) {
  ks_shared_entry_t* entry = opaque;
  void (*wake)(void*) = NULL;
  void* data = NULL;
  pthread_mutex_lock(&ks_shared_mutex);
  fprintf(stderr, "KS shared weights: release donor=%s borrows=%d\n",
          entry->donor, entry->borrows - 1);
  if (--entry->borrows == 0 && !entry->offered) {
    wake = entry->donor_wake;
    data = entry->donor_data;
    ks_shared_entry_clear(entry);
  }
  pthread_mutex_unlock(&ks_shared_mutex);
  if (wake) wake(data);
}

iree_status_t loom_runtime_parameter_bank_borrow(
    loom_runtime_pool_t* pool, const loom_cmd_program_t* program,
    const char* identity, iree_string_view_t borrower,
    void (*wake)(void* user_data, iree_status_t status), void* wake_data,
    iree_allocator_t host_allocator, loom_runtime_parameter_bank_t** out_bank) {
  *out_bank = NULL;
  if (!program || program->requirements.fixed_buffer_count != 1) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "KS shared weights: borrower must bind exactly one parameter root");
  }
  pthread_mutex_lock(&ks_shared_mutex);
  ks_shared_entry_t* entry = NULL;
  for (int i = 0; i < KS_SHARED_MAX_ENTRIES && !entry; ++i) {
    ks_shared_entry_t* candidate = &ks_shared_entries[i];
    if (candidate->used && candidate->offered && candidate->pool == pool &&
        strcmp(candidate->identity, identity) == 0) {
      entry = candidate;
    }
  }
  if (!entry) {
    iree_status_t status = iree_ok_status();
    int slot = -1;
    for (int i = 0; i < KS_SHARED_MAX_WAITERS && slot < 0; ++i) {
      if (!ks_shared_waiters[i].fn) slot = i;
    }
    if (slot < 0) {
      status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "KS shared weights: waiter table full");
    } else {
      ks_shared_waiters[slot] = (ks_shared_waiter_t){wake, wake_data};
    }
    pthread_mutex_unlock(&ks_shared_mutex);
    if (iree_status_is_ok(status)) {
      fprintf(stderr,
              "KS shared weights: %.*s waiting for a donor, identity=%s\n",
              (int)borrower.size, borrower.data, identity);
    }
    return status;
  }
  loom_runtime_parameter_bank_t* bank = NULL;
  iree_status_t status = iree_allocator_malloc_struct_array(
      host_allocator, sizeof(*bank), 1,
      sizeof(iree_hal_buffer_t*) + sizeof(loom_runtime_weights_t*) +
          sizeof(uint8_t),
      (void**)&bank);
  if (iree_status_is_ok(status)) {
    bank->host_allocator = host_allocator;
    bank->count = 1;
    bank->group = entry->group;
    bank->buffers[0] = entry->buffer;
    loom_runtime_parameter_bank_plans(bank)[0] = entry->plan;
    const loom_cmd_program_parameter_root_t root =
        loom_cmd_program_parameter_root_at(program, 0);
    loom_runtime_parameter_bank_alignments(bank)[0] =
        (uint8_t)iree_math_count_trailing_zeros_u64(
            iree_max(root.minimum_alignment, 1));
    status = loom_runtime_parameter_bank_check_layout(bank, program);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status,
          "KS shared weights: %.*s cannot borrow %s's checkpoint (placement "
          "differs: root %" PRIu64 " bytes, donor %" PRIu64 ")",
          (int)borrower.size, borrower.data, entry->donor,
          (uint64_t)root.required_byte_length,
          (uint64_t)iree_hal_buffer_byte_length(entry->buffer));
      iree_allocator_free(host_allocator, bank);
      bank = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_hal_buffer_retain(bank->buffers[0]);
    bank->shared = entry;
    ++entry->borrows;
    fprintf(stderr,
            "KS shared weights: %.*s borrows donor=%s bytes=%" PRIu64
            " borrows=%d\n",
            (int)borrower.size, borrower.data, entry->donor,
            (uint64_t)iree_hal_buffer_byte_length(bank->buffers[0]),
            entry->borrows);
    *out_bank = bank;
  }
  pthread_mutex_unlock(&ks_shared_mutex);
  return status;
}

bool loom_runtime_shared_weights_cancel_wait(void* wake_data) {
  bool removed = false;
  pthread_mutex_lock(&ks_shared_mutex);
  for (int i = 0; i < KS_SHARED_MAX_WAITERS; ++i) {
    if (ks_shared_waiters[i].fn && ks_shared_waiters[i].user_data == wake_data) {
      ks_shared_waiters[i] = (ks_shared_waiter_t){0};
      removed = true;
    }
  }
  pthread_mutex_unlock(&ks_shared_mutex);
  return removed;
}

bool loom_runtime_parameter_bank_is_borrowed(
    const loom_runtime_parameter_bank_t* bank) {
  return bank && bank->shared;
}
