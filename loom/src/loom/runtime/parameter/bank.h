// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_BANK_H_
#define LOOM_RUNTIME_PARAMETER_BANK_H_

#include "loom/runtime/command/program.h"
#include "loom/model/card.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/parameter/weights.h"

#ifdef __cplusplus
extern "C" {
#endif

// One owned bank of immutable checkpoint roots. Plans and their fixed-buffer
// views belong to the bank; execution residencies borrow its physical group.
// All operations share the pool's serialized parameter owner, except for
// exclusive source preparation of individual plans on the shared cold worker.
typedef struct loom_runtime_parameter_bank_t loom_runtime_parameter_bank_t;

// Allocates roots from a checked command layout without loading checkpoint
// payloads or compiling preparation policy. Parameter-free programs, including
// NULL, return a NULL bank without allocating storage.
// Device and pool outlive the bank and every borrowing residency. Reflection is
// borrowed only during this call. On failure a non-NULL output remains
// caller-owned: fixed backing may already have been accepted and requires
// normal retirement.
iree_status_t loom_runtime_parameter_bank_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, iree_allocator_t host_allocator,
    loom_runtime_parameter_bank_t** out_bank);

// Allocates only the selected domain of a checked program. The resulting bank
// has one domain at index zero, independent of its original binding ordinal.
// The selected ordinal is below fixed_buffer_count. Ownership and partial
// failure follow allocate above; other roots are neither allocated nor
// borrowed. Optional arena selects one independently backed range in its shared
// reservation. The arena outlives this bank; its owner completes asynchronous
// group deactivation before free, or checked whole-arena detach after a failed
// mapping and retirement of every arena consumer.
iree_status_t loom_runtime_parameter_bank_allocate_domain(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, uint32_t domain,
    loom_runtime_memory_arena_t* arena, iree_allocator_t host_allocator,
    loom_runtime_parameter_bank_t** out_bank);

// Domain count and borrowed plans in allocation order.
// A NULL bank has zero domains.
// The caller prepares each plan before admitting any execution of the bank.
iree_host_size_t loom_runtime_parameter_bank_count(
    const loom_runtime_parameter_bank_t* bank);
loom_runtime_weights_t* loom_runtime_parameter_bank_weights(
    const loom_runtime_parameter_bank_t* bank, iree_host_size_t index);

// Borrowed immutable bindings, valid until retirement begins. Recordings retain
// the views independently and must be released before bank retirement can join.
// A NULL bank has no bindings.
iree_hal_buffer_t* const* loom_runtime_parameter_bank_buffers(
    const loom_runtime_parameter_bank_t* bank);

// Borrowed physical ownership shared by invocation/cohort working sets. Every
// borrowing residency is destroyed before freeing the bank. A NULL bank has no
// group and contributes no entry to an invocation's working set.
loom_runtime_residency_group_t* loom_runtime_parameter_bank_group(
    const loom_runtime_parameter_bank_t* bank);

// A command root bound to independently owned parameter storage. The producer
// resolves checkpoint identity before constructing this mapping. Recordings
// retain buffer views; invocation admission covers each distinct bank's group.
typedef struct loom_runtime_parameter_binding_t {
  // Borrowed, unretired owner through layout checking and recording.
  const loom_runtime_parameter_bank_t* bank;
  // Selected domain below the bank's count, not the command's binding ordinal.
  uint32_t domain;
} loom_runtime_parameter_binding_t;

// Checks mapped roots in the candidate's fixed-buffer binding order. The
// source-selected mapping may reuse domains at different command ordinals.
// Every mapping names an existing domain; count must match the candidate.
// Layout compatibility does not establish checkpoint or numerical identity.
iree_status_t loom_runtime_parameter_bindings_check_layout(
    iree_host_size_t count, const loom_runtime_parameter_binding_t* bindings,
    const loom_cmd_program_t* program, iree_allocator_t host_allocator);

// Cache-key comparison for a single-domain bank and one checked command root.
// Same checkpoint contents may need distinct packed placement; incompatible
// layout is a cache miss, not an invalid source declaration.
bool loom_runtime_parameter_bank_matches_domain(
    const loom_runtime_parameter_bank_t* bank,
    const loom_cmd_program_t* program, uint32_t domain);

// Checks a new source program against the bank's retained placement facts.
// Domains, keys, offsets, extents, and alignment must match; row interleaving
// between independent domains is immaterial. This does not establish numerical
// or checkpoint identity, which remains with source preparation. No original
// compiler product is borrowed. NULL denotes a parameter-free bank/program.
iree_status_t loom_runtime_parameter_bank_check_layout(
    const loom_runtime_parameter_bank_t* bank,
    const loom_cmd_program_t* program);

// Begins retirement after preparation and recording consumers relinquish the
// bank. Installs the scheduling-only wake and releases owned root views without
// waiting. Accepted allocation, I/O, and execution retain their own resources.
// Repeated calls update the observer without replaying a release. NULL is
// valid.
void loom_runtime_parameter_bank_retire(loom_runtime_parameter_bank_t* bank,
                                        void (*wake)(void* user_data),
                                        void* user_data);
bool loom_runtime_parameter_bank_is_retired(
    loom_runtime_parameter_bank_t* bank);

// Cold outer-thread join after retire; shared workers use the observer/query.
// Workspace progress failures return only after every plan has retired.
iree_status_t loom_runtime_parameter_bank_await_retirement(
    loom_runtime_parameter_bank_t* bank);

// Destroys a retired bank after all borrowing residencies have been destroyed.
// Native unmapping/release failure preserves the bank and outstanding plans
// for a later cleanup attempt. NULL is accepted.
iree_status_t loom_runtime_parameter_bank_free(
    loom_runtime_parameter_bank_t* bank);

//===----------------------------------------------------------------------===//
// KS shared weights (ks-loom server/shared_weights.patch)
//===----------------------------------------------------------------------===//
//
// One loom-serve process can host a text (chat) deployment and a finite
// (decision) deployment of the same checkpoint. With LOOM_SHARED_WEIGHTS=1 the
// text model offers its prepared primary checkpoint domain (plan, fixed root
// view and residency group) in a process-wide table, and a finite model whose
// cold program binds one root with the same checkpoint identity borrows it
// instead of allocating and loading a second copy. The identity is the
// realpath of every source file plus its format and the policy path plus a
// hash of the policy file's bytes; the borrower's reflected root placement
// (keys, offsets, lengths, alignment) must also equal the plan's, otherwise
// the borrow fails loudly. Both deployments must use the same storage pool.
//
// Lifetime: the donor stops offering when it retires and reports itself
// retired only after every borrowing bank has been freed (the borrower's
// residency links into the donor's group). All calls run on the serialized
// pool owner except the identity helper, which may run on any thread.

// True when LOOM_SHARED_WEIGHTS is set to a value other than "" or "0".
bool loom_runtime_shared_weights_enabled(void);

// Allocates a NUL-terminated identity string for one checkpoint declaration.
// base_directory resolves relative file and policy paths. Free with
// host_allocator.
iree_status_t loom_runtime_shared_weights_identity(
    iree_string_view_t base_directory, uint32_t source_count,
    const loom_model_file_list_t* sources, iree_string_view_t policy,
    iree_allocator_t host_allocator, char** out_identity);

// Offers a prepared plan. buffer is the plan's complete root view (retained
// by each borrower), group the donor's residency group containing the plan.
// Wakes models waiting for this identity. identity is copied.
iree_status_t loom_runtime_shared_weights_offer(
    loom_runtime_pool_t* pool, const char* identity, iree_string_view_t donor,
    loom_runtime_weights_t* plan, iree_hal_buffer_t* buffer,
    loom_runtime_residency_group_t* group);

// Donor retirement: no new borrows; wake is invoked when the last borrower
// releases. NULL plan or a plan never offered is accepted.
void loom_runtime_shared_weights_withdraw(loom_runtime_weights_t* plan,
                                          void (*wake)(void* user_data),
                                          void* user_data);

// Whether a borrowing bank still references the plan's group.
bool loom_runtime_shared_weights_is_borrowed(
    const loom_runtime_weights_t* plan);

// Borrows the offered domain matching identity and program's single root.
// When nothing is offered yet, returns OK with *out_bank NULL after
// registering wake(wake_data, ok) to run once on the next offer. A matching
// offer whose placement differs is an error.
iree_status_t loom_runtime_parameter_bank_borrow(
    loom_runtime_pool_t* pool, const loom_cmd_program_t* program,
    const char* identity, iree_string_view_t borrower,
    void (*wake)(void* user_data, iree_status_t status), void* wake_data,
    iree_allocator_t host_allocator, loom_runtime_parameter_bank_t** out_bank);

// Removes a waiter registered by bank_borrow (cancelled load). Returns true
// when it was still registered, i.e. its wake will never run.
bool loom_runtime_shared_weights_cancel_wait(void* wake_data);

// A borrowed bank's plans belong to another model: the borrower neither
// prepares, observes nor frees them.
bool loom_runtime_parameter_bank_is_borrowed(
    const loom_runtime_parameter_bank_t* bank);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_BANK_H_
