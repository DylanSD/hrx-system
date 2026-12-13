// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared source-defined text model residency and retained row state.

#include "loom/serve/service/text/model.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "iree/async/operations/semaphore.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "loom/serve/service/text/ks_grammar.h"
#include "iree/vm/buffer.h"
#include "iree/vm/sync.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/execution/execution.h"
#include "loom/runtime/execution/workspace.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/parameter/bank.h"
#include "loom/runtime/parameter/weights.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/stage_set.h"
#include "loom/runtime/program/tokenizer_load.h"
#include "loom/serve/service/text/control.h"
#include "loom/serve/service/text/epoch_plan.h"
#include "loom/serve/service/text/epoch_upload.h"
#include "loom/serve/service/text/media_epoch.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/source.h"
#include "loom/serve/service/text/stages.h"
#include "loom/serve/service/text/state.h"
#include "loom/serve/service/text/storage.h"
#include "loom/serve/service/text/variant.h"
#include "loomc/iree.h"

typedef enum loom_serve_text_load_phase_e {
  TEXT_LOAD_PREPARE,
  TEXT_LOAD_COMPILE,
  TEXT_LOAD_BIND,
  TEXT_LOAD_WEIGHTS,
  TEXT_LOAD_RESIDENCY,
  TEXT_LOAD_RECORD,
  TEXT_LOAD_LINK,
  TEXT_LOAD_READY,
  TEXT_LOAD_COMPLETE,
} loom_serve_text_load_phase_t;

struct loom_serve_text_load_t {
  // Private bootstrap task; final release publishes completion to the owner.
  loomc_task_t task;
  // Allocation policy for this operation, independent of its model.
  iree_allocator_t host_allocator;
  // Shared preparation intent through terminal producer retirement.
  loom_runtime_host_t* host;
  // Partial model, transferred on every terminal outcome including failure.
  loom_serve_text_model_t* model;
  // Borrowed source paths, retained through terminal advance.
  loom_serve_text_options_t options;
  // Serialized owner-only phase; callbacks publish results, never transition.
  loom_serve_text_load_phase_t phase;
  // Once cancelled, subsequent advance calls cannot restart preparation.
  bool cancelled;
  // Private task result transferred only by the task's final release.
  iree_status_t task_status;
  // Independent control compilation; its final release publishes readiness.
  struct {
    // Intrusive task borrowing the initialized source and model catalog.
    loomc_task_t task;
    // Private compile result transferred at final task release.
    iree_status_t status;
  } control;
  // Independent tokenizer construction, joined before linking or retirement.
  loom_runtime_tokenizer_load_t* tokenizer_load;
  // Terminal model outcome retained while accepted preparation work retires.
  iree_status_t terminal_status;
  // Joins worker/proactor final publication with the owner's next advance.
  struct {
    // Protects completion publication and its final notification access.
    iree_slim_mutex_t mutex;
    // Accepted foreground callbacks plus any active submission hold.
    iree_host_size_t pending;
    // Native stage compilation may overlap parameter preparation/activation.
    bool stages_compiling;
    // Control bytecode is unavailable until its independent task retires.
    bool control_compiling;
    // Command stages whose early layouts are still needed for weight binding.
    iree_host_size_t pending_layouts;
    // Owned callback outcome, consumed by advance.
    iree_status_t status;
    // Nonblocking serialized-owner notification.
    loom_serve_text_load_wake_fn_t wake;
    // Borrowed notification payload retained through terminal advance.
    void* user_data;
  } event;
  // Initialization upload readiness; failure still requires model retirement.
  struct {
    // Intrusive proactor operation retained through its final callback.
    iree_async_semaphore_wait_operation_t operation;
    // Borrowed semaphores owned by the partial model's execution domain.
    iree_async_semaphore_t* semaphores[2];
    // Captured initialization dependency frontier.
    loom_runtime_execution_frontier_t frontier;
  } readiness;
};

static void loom_serve_text_load_complete(void* user_data,
                                          iree_status_t status) {
  loom_serve_text_load_t* load = user_data;
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status = iree_status_join(load->event.status, status);
  if (--load->event.pending == 0) {
    load->event.wake(load->event.user_data);
  }
  iree_slim_mutex_unlock(&load->event.mutex);
}

// Parameter plans have disjoint preparation state and share immutable source
// catalogs. Preclaim their callbacks and a submission hold so inline completion
// and partial rejection cannot publish readiness before the fanout retires.
static void loom_serve_text_load_prepare_weights(loom_serve_text_load_t* load) {
  loom_serve_text_model_t* model = load->model;
  loom_runtime_host_t* host = loom_runtime_device_host(model->device_owner);
  const iree_host_size_t count = model->parameters.count;
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.pending = count + 1;
  iree_slim_mutex_unlock(&load->event.mutex);
  iree_status_t status = iree_ok_status();
  iree_host_size_t accepted = 0;
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_weights_prepare_async(
        model->parameters.plans[i], host, model->jit, model->command_mode,
        &load->options.sources, model->parameters.sources[i],
        model->source.parameter_sources, loom_serve_text_load_complete, load);
    accepted += iree_status_is_ok(status) ? 1 : 0;
  }
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.pending -= count - accepted;
  iree_slim_mutex_unlock(&load->event.mutex);
  loom_serve_text_load_complete(load, status);
}

static iree_status_t loom_serve_text_load_prepare(
    loom_serve_text_load_t* load) {
  loom_serve_text_model_t* model = load->model;
  const loom_serve_text_options_t* options = &load->options;
  if (options->mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
    IREE_RETURN_IF_ERROR(loom_runtime_tokenizer_load_start(
        loom_runtime_device_tokenizer_cache(model->device_owner),
        loom_runtime_host_compiler_sink(
            loom_runtime_device_host(model->device_owner)),
        &options->sources, iree_string_view_empty(),
        options->sources.card ? IREE_SV("text") : options->tokenizer_path,
        load->event.wake, load->event.user_data, model->host_allocator,
        &load->tokenizer_load));
  }
  model->token_capacity = options->prefill_capacity;
  model->span_capacity = options->span_capacity;
  model->context_capacity = options->context_capacity;
  IREE_RETURN_IF_ERROR(loom_runtime_device_create_jit(
      model->device_owner, &options->sources, &options->kernel_sanitizer,
      &model->compilation, &model->jit));
  IREE_RETURN_IF_ERROR(loom_serve_text_source_initialize(
      model->jit, options, model->host_allocator, &model->source,
      &model->state.storage));
  model->state.cache.capacity = model->source.pool_capacity;
  model->state.checkpoints.capacity =
      (uint32_t)model->source.cache.checkpoint_capacity;
  const iree_host_size_t stage_count =
      loom_runtime_preparation_stage_count(model->source.preparation);
  for (iree_host_size_t i = 0; i < stage_count; ++i) {
    load->event.pending_layouts +=
        loom_runtime_preparation_stage(model->source.preparation, i)->kind ==
        LOOM_RUNTIME_PREPARATION_STAGE_COMMAND;
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      model->host_allocator, stage_count, sizeof(*model->stages),
      (void**)&model->stages));
  model->stage_count = stage_count;
  return iree_ok_status();
}

static void loom_serve_text_load_execute(loomc_task_t* task,
                                         loomc_host_size_t worker_ordinal) {
  loom_serve_text_load_t* load = (loom_serve_text_load_t*)task;
  load->task_status = loom_serve_text_load_prepare(load);
}

static void loom_serve_text_load_release(loomc_task_t* task) {
  loom_serve_text_load_t* load = (loom_serve_text_load_t*)task;
  loom_serve_text_load_complete(load, load->task_status);
}

static const loomc_task_vtable_t text_load_vtable = {
    .execute = loom_serve_text_load_execute,
    .destroy = loom_serve_text_load_release,
};

static void loom_serve_text_load_control_execute(
    loomc_task_t* task, loomc_host_size_t worker_ordinal) {
  loom_serve_text_load_t* load =
      (loom_serve_text_load_t*)((uint8_t*)task -
                                offsetof(loom_serve_text_load_t, control.task));
  load->control.status = loom_serve_text_source_compile_control(
      load->model->jit, &load->options, &load->model->source);
}

static void loom_serve_text_load_control_release(loomc_task_t* task) {
  loom_serve_text_load_t* load =
      (loom_serve_text_load_t*)((uint8_t*)task -
                                offsetof(loom_serve_text_load_t, control.task));
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status =
      iree_status_join(load->event.status, load->control.status);
  load->event.control_compiling = false;
  load->event.wake(load->event.user_data);
  iree_slim_mutex_unlock(&load->event.mutex);
}

static const loomc_task_vtable_t text_load_control_vtable = {
    .execute = loom_serve_text_load_control_execute,
    .destroy = loom_serve_text_load_control_release,
};

static void loom_serve_text_load_layout(void* user_data, iree_host_size_t index,
                                        const loom_cmd_program_t* program) {
  loom_serve_text_load_t* load = user_data;
  iree_slim_mutex_lock(&load->event.mutex);
  load->model->stages[index].program = program;
  if (--load->event.pending_layouts == 0) {
    load->event.wake(load->event.user_data);
  }
  iree_slim_mutex_unlock(&load->event.mutex);
}

static void loom_serve_text_load_compiled(void* user_data, iree_status_t status,
                                          loom_runtime_stage_set_t* compiled) {
  loom_serve_text_load_t* load = user_data;
  for (iree_host_size_t i = 0; i < compiled->count; ++i) {
    load->model->stages[i].compiled = compiled->values[i];
    compiled->values[i] = NULL;
  }
  loom_runtime_stage_set_free(compiled);
  iree_slim_mutex_lock(&load->event.mutex);
  load->event.status = iree_status_join(load->event.status, status);
  load->event.stages_compiling = false;
  load->event.wake(load->event.user_data);
  iree_slim_mutex_unlock(&load->event.mutex);
}

static void loom_serve_text_load_ready(void* user_data,
                                       iree_async_operation_t* operation,
                                       iree_status_t status,
                                       iree_async_completion_flags_t flags) {
  loom_serve_text_load_complete(user_data, status);
}

static iree_status_t loom_serve_text_load_bind(loom_serve_text_model_t* model) {
  IREE_RETURN_IF_ERROR(loom_runtime_device_create_execution(
      model->device_owner, model->pool, &model->execution));
  IREE_RETURN_IF_ERROR(loom_serve_text_stages_bind(
      model->device_owner, model->pool, model->source.preparation,
      model->source.shared_stage_count, model->stage_count, model->stages,
      &model->parameters, model->host_allocator));
  return loom_runtime_residency_group_allocate(
      loom_runtime_pool_residency_cache(model->pool), model->parameters.count,
      model->parameters.plans, model->host_allocator, &model->parameter_group);
}

static iree_status_t loom_serve_text_load_activate(
    loom_serve_text_load_t* load, loom_serve_text_load_flags_t flags) {
  loom_serve_text_model_t* model = load->model;
  if (!model->residency || model->warmup ||
      !iree_any_bit_set(flags, LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_warmup_allocate(
      model->device_owner, model->pool, model->parameter_group,
      load->event.wake, load->event.user_data, load->host_allocator,
      &model->warmup));
  loom_serve_text_warmup_poll(model->warmup);
  return loom_serve_text_warmup_status(model->warmup);
}

static iree_status_t loom_serve_text_load_link(loom_serve_text_load_t* load) {
  loom_serve_text_model_t* model = load->model;
  iree_arena_initialize(loom_runtime_host_block_pool(
                            loom_runtime_device_host(model->device_owner)),
                        &model->row_records);
  iree_status_t status = iree_ok_status();
  IREE_RETURN_IF_ERROR(loom_serve_text_state_allocate(
      &model->state, model->device_owner, model->pool, model->execution));
  IREE_RETURN_IF_ERROR(loom_runtime_storage_initialize(
      model->source.preparation, loom_runtime_device_group(model->device_owner),
      model->execution, loom_runtime_pool_storage(model->pool),
      &model->state.retirement, model->host_allocator,
      &model->state.declared_storage));
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(model->host_allocator, model->row_count,
                                  sizeof(*model->rows), (void**)&model->rows));
  for (iree_host_size_t i = 0;
       i < model->row_count && iree_status_is_ok(status); ++i) {
    status = iree_arena_allocate(&model->row_records, sizeof(**model->rows),
                                 (void**)&model->rows[i]);
    if (iree_status_is_ok(status)) {
      *model->rows[i] = (loom_serve_text_row_t){.model = model,
                                                .state = model->state.rows[i]};
    }
  }
  IREE_RETURN_IF_ERROR(status);
  const iree_host_size_t span_capacity = iree_max(model->span_capacity, 1u);
  iree_host_size_t total = 0, grants_offset = 0, extents_offset = 0;
  iree_host_size_t next_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &total,
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_epoch_grant_t,
                        &grants_offset),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &extents_offset),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &next_offset)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(model->host_allocator, total, (void**)&storage));
  model->invocation.grants =
      (loom_serve_text_epoch_grant_t*)(storage + grants_offset);
  model->invocation.extents = (uint32_t*)(storage + extents_offset);
  model->invocation.next_indices = (uint32_t*)(storage + next_offset);
  if (model->state.checkpoints.capacity) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        model->host_allocator, model->state.checkpoints.capacity,
        sizeof(*model->checkpoints), (void**)&model->checkpoints));
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      model->host_allocator, model->stage_count, sizeof(*model->stage_bindings),
      (void**)&model->stage_bindings));
  for (iree_host_size_t i = 0; i < model->stage_count; ++i) {
    model->stage_bindings[i] = loom_serve_text_stage_binding(&model->stages[i]);
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_control_initialize(
      &model->source, model->execution, model->transfer, &model->state,
      model->token_capacity, model->span_capacity, model->stage_count,
      model->stage_bindings, model->host_allocator, &model->control));
  model->stage_workspace_bytes =
      loom_runtime_module_workspace_requirement(model->control.native_module)
          .allocation_size;
  IREE_RETURN_IF_ERROR(loom_runtime_residency_prepare_working_set(
      model->residency, model->stage_workspace_bytes, 0));
  iree_async_proactor_t* proactor = NULL;
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_get(
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(model->device_owner)),
      0, &proactor));
  load->readiness.frontier = loom_runtime_execution_frontier(model->execution);
  for (iree_host_size_t i = 0; i < 2; ++i) {
    load->readiness.semaphores[i] =
        (iree_async_semaphore_t*)load->readiness.frontier.semaphores[i];
  }
  iree_async_semaphore_wait_operation_t* wait = &load->readiness.operation;
  iree_async_operation_initialize(
      &wait->base, IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
      IREE_ASYNC_OPERATION_FLAG_NONE, loom_serve_text_load_ready, load);
  wait->semaphores = load->readiness.semaphores;
  wait->values = load->readiness.frontier.values;
  wait->count = 2;
  wait->mode = IREE_ASYNC_WAIT_MODE_ALL;
  return iree_async_proactor_submit_one(proactor, &wait->base);
}

iree_status_t loom_serve_text_load_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_text_options_t* options,
    loom_serve_text_load_wake_fn_t wake, void* user_data,
    iree_allocator_t host_allocator, loom_serve_text_load_t** out_load) {
  *out_load = NULL;
  if ((options->mode != LOOM_SERVE_TEXT_MODE_GENERATE &&
       options->mode != LOOM_SERVE_TEXT_MODE_ENCODE) ||
      (options->mode == LOOM_SERVE_TEXT_MODE_ENCODE &&
       (!options->span_capacity || options->draft_depth ||
        !iree_string_view_is_empty(options->tokenizer_path)))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "encoding requires packed epochs without a "
                            "tokenizer or draft stages");
  }
  if (options->row_count < 1 || options->row_count > INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "text resident count must fit a positive i32");
  }
  const iree_host_size_t session_capacity =
      options->cache.session_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC
          ? 0
          : options->cache.session_capacity;
  const iree_host_size_t prefix_capacity =
      options->cache.prefix_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC
          ? 0
          : options->cache.prefix_capacity;
  const bool pooled = options->pool_capacity || options->cache_limit_bytes;
  const bool automatic_cache =
      options->cache.target_bytes &&
      (options->cache.session_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC ||
       options->cache.prefix_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC);
  if (session_capacity >= INT32_MAX || prefix_capacity > INT32_MAX ||
      options->checkpoint_capacity > INT32_MAX ||
      (uint64_t)options->checkpoint_capacity + prefix_capacity +
              (session_capacity ? session_capacity + 1 : 0) >
          INT32_MAX ||
      ((session_capacity || prefix_capacity || automatic_cache) && !pooled)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "cache endpoints require pooled storage and a "
                            "combined capacity fitting i32");
  }
  if (options->prefill_capacity < 1 || options->prefill_capacity > INT32_MAX ||
      options->context_capacity < 1 || options->context_capacity > INT32_MAX ||
      options->span_capacity > options->prefill_capacity ||
      options->draft_depth >= LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS ||
      (options->draft_depth && !options->span_capacity) ||
      (uint64_t)options->pool_capacity > INT64_MAX ||
      options->checkpoint_capacity > INT32_MAX ||
      (options->checkpoint_capacity && !pooled) ||
      (options->cache_reservation_limit_bytes && !pooled) ||
      (options->pool_capacity && options->cache_limit_bytes) ||
      (pooled && !options->span_capacity)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "invalid model capacities; pooled KV and drafting "
        "require a positive span budget, "
        "and draft depth must fit the result token capacity");
  }
  if (options->draft_depth >= options->prefill_capacity) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "prefill_capacity %zu must fit the anchor and %zu draft proposals",
        options->prefill_capacity, options->draft_depth);
  }
  loom_serve_text_load_t* load = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*load), (void**)&load));
  load->host_allocator = host_allocator;
  load->options = *options;
  load->event.wake = wake;
  load->event.user_data = user_data;
  iree_slim_mutex_initialize(&load->event.mutex);
  loomc_task_initialize(&text_load_vtable, &load->task);
  loomc_task_initialize(&text_load_control_vtable, &load->control.task);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, sizeof(*load->model), (void**)&load->model);
  if (iree_status_is_ok(status)) {
    loom_serve_text_model_t* model = load->model;
    model->host_allocator = host_allocator;
    model->device_owner = device;
    model->pool = pool;
    model->device = loom_runtime_device_handle(device);
    model->group = loom_runtime_device_group(device);
    model->dispatch = loom_runtime_device_dispatch_queue(device);
    model->transfer = loom_runtime_device_transfer_queue(device);
    model->row_count = options->row_count;
    model->draft_depth = options->draft_depth;
    model->command_mode = loom_runtime_device_command_mode(device);
    loom_serve_text_state_initialize(options, host_allocator, &model->state);
    load->host = loom_runtime_device_host(device);
    loom_runtime_host_preparation_begin(load->host);
    *out_load = load;
  } else {
    iree_slim_mutex_deinitialize(&load->event.mutex);
    iree_allocator_free(host_allocator, load);
  }
  return status;
}

// KS shared weights: offers the prepared primary checkpoint domain (domain 0,
// bound at stage 0's root 0) to finite models in this process.
static iree_status_t loom_serve_text_offer_weights(
    loom_serve_text_load_t* load) {
  loom_serve_text_model_t* model = load->model;
  if (!model->parameters.count || !model->stage_count ||
      !model->stages[0].fixed_buffer_count ||
      !model->stages[0].fixed_buffers[0]) {
    return iree_ok_status();
  }
  const loom_runtime_preparation_parameter_t* parameter =
      model->parameters.sources[0];
  char* identity = NULL;
  IREE_RETURN_IF_ERROR(loom_runtime_shared_weights_identity(
      load->options.sources.base_directory, parameter->source_count,
      parameter->sources, parameter->policy, model->host_allocator,
      &identity));
  iree_status_t status = loom_runtime_shared_weights_offer(
      model->pool, identity, IREE_SV("text"), model->parameters.plans[0],
      model->stages[0].fixed_buffers[0], model->parameter_group);
  iree_allocator_free(model->host_allocator, identity);
  return status;
}

iree_status_t loom_serve_text_load_advance(loom_serve_text_load_t* load,
                                           loom_serve_text_load_flags_t flags,
                                           bool* out_complete) {
  *out_complete = false;
  load->cancelled |= iree_any_bit_set(flags, LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL);
  iree_slim_mutex_lock(&load->event.mutex);
  const bool pending = load->event.pending != 0;
  iree_status_t status =
      iree_status_join(load->terminal_status, load->event.status);
  load->terminal_status = iree_ok_status();
  load->event.status = iree_ok_status();
  const bool layouts_ready = !pending && load->event.pending_layouts == 0;
  const bool stages_compiling = load->event.stages_compiling;
  const bool control_compiling = load->event.control_compiling;
  iree_slim_mutex_unlock(&load->event.mutex);
  if (iree_status_is_ok(status) && load->cancelled) {
    status = iree_make_status(IREE_STATUS_CANCELLED, "model load cancelled");
  }
  // Demand can arrive after parameter preparation, including while recording
  // or initialization owns a foreground callback. Warmup has independent
  // execution ownership; accepted preparation still joins before retirement.
  if (iree_status_is_ok(status) && load->phase != TEXT_LOAD_COMPLETE) {
    status = loom_serve_text_load_activate(load, flags);
  }
  if (pending) {
    load->terminal_status = status;
    return iree_ok_status();
  }
  loom_serve_text_model_t* model = load->model;
  loom_runtime_host_t* host = loom_runtime_device_host(model->device_owner);
  bool submitted = false;
  while (iree_status_is_ok(status) && !submitted &&
         load->phase != TEXT_LOAD_COMPLETE) {
    switch (load->phase) {
      case TEXT_LOAD_PREPARE:
        load->phase = TEXT_LOAD_COMPILE;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = 1;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = iree_status_from_loomc(loomc_task_sink_submit(
            loom_runtime_host_compiler_sink(host), &load->task));
        submitted = iree_status_is_ok(status);
        break;
      case TEXT_LOAD_COMPILE:
        load->phase = TEXT_LOAD_BIND;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.control_compiling = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = iree_status_from_loomc(loomc_task_sink_submit(
            loom_runtime_host_compiler_sink(host), &load->control.task));
        if (!iree_status_is_ok(status)) {
          iree_slim_mutex_lock(&load->event.mutex);
          load->event.control_compiling = false;
          iree_slim_mutex_unlock(&load->event.mutex);
          break;
        }
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.stages_compiling = true;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = loom_runtime_stage_set_compile_catalog_async(
            model->jit, model->source.preparation, loom_serve_text_load_layout,
            loom_serve_text_load_compiled, load, load->host_allocator);
        submitted = iree_status_is_ok(status);
        if (!submitted) {
          iree_slim_mutex_lock(&load->event.mutex);
          load->event.stages_compiling = false;
          iree_slim_mutex_unlock(&load->event.mutex);
        }
        break;
      case TEXT_LOAD_BIND:
        if (!layouts_ready) {
          return iree_ok_status();
        }
        status = loom_serve_text_load_bind(model);
        load->phase = TEXT_LOAD_WEIGHTS;
        break;
      case TEXT_LOAD_WEIGHTS:
        load->phase = TEXT_LOAD_RESIDENCY;
        loom_serve_text_load_prepare_weights(load);
        submitted = true;
        break;
      case TEXT_LOAD_RESIDENCY:
        // Source preparation defines captured-input lane storage. Register
        // the complete cold working set before optional activation, while
        // device compilation and tokenization can still be running.
        status = loom_runtime_residency_allocate(
            loom_runtime_pool_residency_cache(model->pool), model->execution, 1,
            &model->parameter_group, model->host_allocator, &model->residency);
        if (iree_status_is_ok(status) &&
            loom_runtime_shared_weights_enabled()) {
          status = loom_serve_text_offer_weights(load);
        }
        if (iree_status_is_ok(status)) {
          status = loom_serve_text_load_activate(load, flags);
        }
        load->phase = TEXT_LOAD_RECORD;
        break;
      case TEXT_LOAD_RECORD:
        if (stages_compiling) {
          return iree_ok_status();
        }
        load->phase = TEXT_LOAD_LINK;
        iree_slim_mutex_lock(&load->event.mutex);
        load->event.pending = 1;
        iree_slim_mutex_unlock(&load->event.mutex);
        status = loom_serve_text_stages_record_async(
            loom_runtime_host_preparation_sink(host),
            loomc_task_pool_worker_count(loom_runtime_host_task_pool(host)),
            iree_hal_queue_family(model->dispatch), model->command_mode,
            model->stage_count, model->stages, loom_serve_text_load_complete,
            load, load->host_allocator);
        submitted = iree_status_is_ok(status);
        break;
      case TEXT_LOAD_LINK:
        if (control_compiling) {
          return iree_ok_status();
        }
        if (!loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                              &model->source.tokenizer)) {
          return iree_ok_status();
        }
        if (iree_status_is_ok(status) &&
            model->source.mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
          status = loom_serve_text_source_resolve_tokenizer(&model->source);
        }
        if (iree_status_is_ok(status)) {
          iree_slim_mutex_lock(&load->event.mutex);
          load->event.pending = 1;
          iree_slim_mutex_unlock(&load->event.mutex);
          status = loom_serve_text_load_link(load);
          submitted = iree_status_is_ok(status);
          load->phase = TEXT_LOAD_READY;
        }
        break;
      case TEXT_LOAD_READY:
        loom_serve_text_storage_release_payloads(&model->state.storage);
        load->phase = TEXT_LOAD_COMPLETE;
        break;
      case TEXT_LOAD_COMPLETE:
        break;
    }
  }
  if (!submitted) {
    // Rejected foreground work owes no callback. Independent compilation still
    // owns source, layout, and model borrows until every producer retires.
    iree_slim_mutex_lock(&load->event.mutex);
    load->event.pending = 0;
    const bool compilation_pending =
        load->event.stages_compiling || load->event.control_compiling;
    iree_slim_mutex_unlock(&load->event.mutex);
    load->phase = TEXT_LOAD_COMPLETE;
    if (compilation_pending) {
      load->terminal_status = status;
      return iree_ok_status();
    }
    if (!loom_runtime_tokenizer_load_take(&load->tokenizer_load, &status,
                                          &model->source.tokenizer)) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  if (!submitted) {
    loom_serve_text_warmup_poll(model->warmup);
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_warmup_status(model->warmup);
    }
  }
  if (load->phase == TEXT_LOAD_COMPLETE && model->jit) {
    // Compiled stages retain their images and executable owners independently
    // of the load catalog. Every preparation producer has retired by here.
    loom_runtime_jit_release(model->jit);
    model->jit = NULL;
  }
  if (!iree_status_is_ok(status)) {
    // Binding may already have queued backing allocation. Failure of a later
    // preparation step does not retire that accepted ownership.
    loom_serve_text_model_retire(model, load->event.wake,
                                 load->event.user_data);
    if (!loom_serve_text_model_is_retired(model)) {
      load->terminal_status = status;
      return iree_ok_status();
    }
  }
  *out_complete = load->phase == TEXT_LOAD_COMPLETE;
  return status;
}

const loom_runtime_compilation_report_t* loom_serve_text_load_report(
    const loom_serve_text_load_t* load) {
  return &load->model->compilation;
}

loom_serve_text_model_t* loom_serve_text_load_take_model(
    loom_serve_text_load_t* load) {
  loom_serve_text_model_t* model = load->model;
  loom_serve_text_warmup_set_observer(model->warmup, NULL, NULL);
  load->model = NULL;
  return model;
}

void loom_serve_text_load_free(loom_serve_text_load_t* load) {
  if (!load) {
    return;
  }
  IREE_ASSERT(!load->model);
  loom_runtime_host_t* host = load->host;
  iree_slim_mutex_deinitialize(&load->event.mutex);
  iree_allocator_free(load->host_allocator, load);
  loom_runtime_host_preparation_end(host);
}

static void loom_serve_text_load_notify(void* user_data) {
  iree_notification_post((iree_notification_t*)user_data, IREE_ALL_WAITERS);
}

typedef struct loom_serve_text_load_wait_t {
  // Borrowed cold load, exclusively advanced by this outer owner.
  loom_serve_text_load_t* load;
  // Owned load result, joined with allocation progress before returning.
  iree_status_t status;
} loom_serve_text_load_wait_t;

static bool loom_serve_text_load_wait_complete(void* user_data) {
  loom_serve_text_load_wait_t* wait = user_data;
  bool complete = false;
  wait->status = loom_serve_text_load_advance(wait->load, 0, &complete);
  return complete || !iree_status_is_ok(wait->status);
}

iree_status_t loom_serve_text_model_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_serve_text_options_t* options, iree_allocator_t host_allocator,
    loom_serve_text_model_t** out_model) {
  *out_model = NULL;
  iree_notification_t notification;
  iree_notification_initialize(&notification);
  loom_serve_text_load_t* load = NULL;
  iree_status_t status = loom_serve_text_load_allocate(
      device, pool, options, loom_serve_text_load_notify, &notification,
      host_allocator, &load);
  if (iree_status_is_ok(status)) {
    loom_serve_text_load_wait_t wait = {.load = load};
    status = loom_runtime_workspace_await(
        loom_runtime_pool_workspace(pool), &notification,
        loom_serve_text_load_wait_complete, &wait);
    status = iree_status_join(status, wait.status);
  }
  if (load) {
    loom_serve_text_model_t* model = loom_serve_text_load_take_model(load);
    loom_serve_text_load_free(load);
    if (iree_status_is_ok(status)) {
      *out_model = model;
    } else {
      status = iree_status_join(status, loom_serve_text_model_free(model));
    }
  }
  iree_notification_deinitialize(&notification);
  return status;
}

void loom_serve_text_model_retire(loom_serve_text_model_t* model,
                                  void (*wake)(void* user_data),
                                  void* user_data) {
  loom_serve_text_warmup_set_observer(model->warmup, wake, user_data);
  if (model->execution) {
    loom_runtime_execution_set_retirement_observer(model->execution, wake,
                                                   user_data);
  }
  for (iree_host_size_t i = 0; i < model->parameters.count; ++i) {
    loom_runtime_weights_set_retirement_observer(model->parameters.plans[i],
                                                 wake, user_data);
  }
  if (model->parameters.count) {
    // KS shared weights: stop offering; borrowers wake us when they are gone.
    loom_runtime_shared_weights_withdraw(model->parameters.plans[0], wake,
                                         user_data);
  }
  loom_serve_text_control_unlink(&model->control);
  for (iree_host_size_t i = 0; i < model->stage_count; ++i) {
    iree_hal_command_buffer_release(model->stages[i].command);
    model->stages[i].command = NULL;
    for (iree_host_size_t j = 0; j < model->stages[i].fixed_buffer_count; ++j) {
      iree_hal_buffer_release(model->stages[i].fixed_buffers[j]);
      model->stages[i].fixed_buffers[j] = NULL;
    }
  }
  loom_serve_text_state_retire(&model->state, wake, user_data);
}

bool loom_serve_text_model_is_retired(loom_serve_text_model_t* model) {
  if (!model) {
    return true;
  }
  loom_serve_text_warmup_poll(model->warmup);
  bool retired = !loom_serve_text_warmup_is_pending(model->warmup) &&
                 (!model->execution ||
                  loom_runtime_execution_is_retired(model->execution));
  for (iree_host_size_t i = 0; i < model->parameters.count; ++i) {
    retired &= loom_runtime_weights_is_retired(model->parameters.plans[i]);
  }
  // KS shared weights: a borrowing finite model still links into our group.
  retired &= !model->parameters.count ||
             !loom_runtime_shared_weights_is_borrowed(model->parameters.plans[0]);
  return retired && loom_serve_text_state_is_retired(&model->state);
}

static void loom_serve_text_ks_free(loom_serve_text_model_t* model);

iree_status_t loom_serve_text_model_free_retired(
    loom_serve_text_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  IREE_ASSERT(loom_serve_text_model_is_retired(model));
  loom_serve_text_warmup_free(model->warmup);
  model->warmup = NULL;
  loom_runtime_residency_free(model->residency);
  model->residency = NULL;
  loom_runtime_residency_group_free(model->parameter_group);
  model->parameter_group = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < model->parameters.count && iree_status_is_ok(status); ++i) {
    status = loom_runtime_weights_free(model->parameters.plans[i]);
    if (iree_status_is_ok(status)) {
      model->parameters.plans[i] = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_state_deinitialize(&model->state);
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  for (iree_host_size_t i = 0; i < model->stage_count; ++i) {
    loom_runtime_jit_stage_free(model->stages[i].compiled);
    iree_allocator_free(model->host_allocator, model->stages[i].fixed_buffers);
  }
  iree_allocator_free(model->host_allocator, model->stages);
  iree_allocator_free(model->host_allocator, model->stage_bindings);
  iree_allocator_free(model->host_allocator, model->parameters.plans);
  iree_allocator_free(model->host_allocator, model->parameters.sources);
  loom_runtime_jit_release(model->jit);
  loom_serve_text_media_epoch_deinitialize(&model->invocation.media);
  loom_serve_text_control_deinitialize(&model->control);
  iree_allocator_free(model->host_allocator, model->rows);
  iree_arena_deinitialize(&model->row_records);
  iree_allocator_free(model->host_allocator, model->invocation.grants);
  iree_allocator_free(model->host_allocator, model->checkpoints);
  iree_allocator_free(model->host_allocator, model->logprobs.rows);
  loom_serve_text_ks_free(model);
  loom_runtime_execution_release(model->execution);
  loom_serve_text_source_deinitialize(&model->source);
  iree_allocator_free(model->host_allocator, model);
  return iree_ok_status();
}

static void loom_serve_text_loop_free(loom_serve_text_row_t* row);

iree_status_t loom_serve_text_model_free(loom_serve_text_model_t* model) {
  if (!model) {
    return iree_ok_status();
  }
  loom_serve_text_model_retire(model, NULL, NULL);
  loom_serve_text_warmup_await(model->warmup);
  for (iree_host_size_t i = 0; model->rows && i < model->row_count; ++i) {
    if (model->rows[i]) loom_serve_text_loop_free(model->rows[i]);
  }
  iree_status_t warmup_status = loom_serve_text_warmup_status(model->warmup);
  iree_status_t status = model->execution
                             ? loom_runtime_execution_drain(model->execution)
                             : iree_ok_status();
  for (iree_host_size_t i = 0; i < model->parameters.count; ++i) {
    status = iree_status_join(status, loom_runtime_weights_await_retirement(
                                          model->parameters.plans[i]));
  }
  loom_serve_text_state_await_retirement(&model->state);
  status =
      iree_status_join(status, loom_serve_text_model_collect_reclaim(model));
  status = iree_status_join(status, loom_serve_text_model_free_retired(model));
  return iree_status_join(status, warmup_status);
}

loom_runtime_device_t* loom_serve_text_model_device(
    const loom_serve_text_model_t* model) {
  return model->device_owner;
}

loom_runtime_pool_t* loom_serve_text_model_pool(
    const loom_serve_text_model_t* model) {
  return model->pool;
}

iree_status_t loom_serve_text_model_compile_variant_async(
    loom_serve_text_model_t* model, const loom_runtime_sources_t* sources,
    const loomc_sanitizer_options_t* sanitizer,
    loom_runtime_variant_completion_fn_t completion, void* user_data) {
  return loom_serve_text_variant_compile_async(
      model, model->device_owner, model->source.preparation,
      model->source.shared_stage_count, model->stage_count, model->stages,
      model->command_mode, sources, sanitizer, completion, user_data,
      model->host_allocator);
}

iree_status_t loom_serve_text_model_select_variant(
    loom_serve_text_model_t* model, const loom_serve_text_variant_t* variant) {
  if (variant) {
    return loom_serve_text_variant_bind(
        variant, model, model->control.native_module, model->residency);
  }
  IREE_RETURN_IF_ERROR(loom_runtime_residency_check_private_peak(
      model->residency, model->stage_workspace_bytes));
  IREE_RETURN_IF_ERROR(loom_runtime_module_bind_stages(
      model->control.native_module, model->stage_count, model->stage_bindings));
  loom_runtime_residency_set_private_peak(model->residency,
                                          model->stage_workspace_bytes);
  return iree_ok_status();
}

loom_serve_text_row_t* loom_serve_text_model_row(loom_serve_text_model_t* model,
                                                 iree_host_size_t index) {
  return model->rows[index];
}

loom_runtime_storage_statistics_t loom_serve_text_model_memory_statistics(
    const loom_serve_text_model_t* model) {
  return model->state.memory.statistics;
}

loom_runtime_storage_usage_t loom_serve_text_model_weight_statistics(
    const loom_serve_text_model_t* model) {
  return loom_runtime_residency_group_statistics(model->parameter_group);
}

loom_runtime_parameter_activity_t loom_serve_text_model_parameter_activity(
    const loom_serve_text_model_t* model) {
  return loom_runtime_residency_group_activity(model->parameter_group);
}

loom_runtime_residency_t* loom_serve_text_model_residency(
    const loom_serve_text_model_t* model) {
  return model->residency;
}

loom_serve_text_warmup_t* loom_serve_text_model_warmup(
    const loom_serve_text_model_t* model) {
  return model->warmup;
}

iree_status_t loom_serve_text_model_activate(loom_serve_text_model_t* model) {
  return loom_runtime_residency_activate(model->residency);
}

iree_status_t loom_serve_text_model_deactivate(loom_serve_text_model_t* model,
                                               bool* out_complete) {
  return loom_runtime_residency_deactivate(model->residency, out_complete);
}

const iree_tokenizer_t* loom_serve_text_model_tokenizer(
    loom_serve_text_model_t* model) {
  return loom_runtime_tokenizer_value(model->source.tokenizer);
}

loom_serve_text_mode_t loom_serve_text_model_mode(
    const loom_serve_text_model_t* model) {
  return model->source.mode;
}

iree_status_t loom_serve_text_model_prepare_request(
    loom_serve_text_model_t* model, iree_string_view_t body,
    uint64_t request_id, iree_vm_buffer_t* tokens,
    iree_vm_buffer_t** out_options) {
  return loom_serve_text_control_prepare_request(
      &model->control, &model->source, body, request_id, tokens,
      model->host_allocator, out_options);
}

const loom_serve_text_chat_policy_t* loom_serve_text_model_chat_policy(
    const loom_serve_text_model_t* model) {
  return &model->control.chat_policy;
}

iree_host_size_t loom_serve_text_model_context_capacity(
    const loom_serve_text_model_t* model) {
  return model->context_capacity;
}

iree_host_size_t loom_serve_text_model_draft_depth(
    const loom_serve_text_model_t* model) {
  return model->draft_depth;
}

iree_host_size_t loom_serve_text_model_verification_stop_capacity(
    const loom_serve_text_model_t* model) {
  return model->source.verification_stop_capacity;
}

iree_host_size_t loom_serve_text_model_checkpoint_capacity(
    const loom_serve_text_model_t* model) {
  return model->state.checkpoints.capacity;
}

loom_serve_text_cache_selection_t loom_serve_text_model_cache_selection(
    const loom_serve_text_model_t* model) {
  return model->source.cache;
}

loom_serve_text_pool_usage_t loom_serve_text_model_pool_usage(
    const loom_serve_text_model_t* model) {
  const uint32_t live_blocks =
      model->state.cache.pool.capacity - model->state.cache.pool.available;
  loom_serve_text_pool_usage_t usage = {
      .block_size = model->state.storage.block_size,
      .capacity = model->state.cache.capacity,
      .available =
          model->state.cache.capacity -
          (iree_host_size_t)live_blocks * model->state.storage.block_size,
  };
  for (iree_host_size_t i = 0; usage.capacity && i < model->row_count; ++i) {
    const loom_serve_text_state_row_t* row = model->state.rows[i];
    if (row->reserved_extent) {
      const iree_host_size_t live =
          iree_host_size_ceil_div(row->position, usage.block_size);
      usage.pending += (row->block_count - live) * usage.block_size;
    }
  }
  return usage;
}

iree_host_size_t loom_serve_text_model_prefill_capacity(
    const loom_serve_text_model_t* model) {
  return model->source.prefill_capacity;
}

iree_host_size_t loom_serve_text_model_token_capacity(
    const loom_serve_text_model_t* model) {
  return model->token_capacity;
}

iree_host_size_t loom_serve_text_model_span_capacity(
    const loom_serve_text_model_t* model) {
  return model->span_capacity;
}

bool loom_serve_text_model_prepare_reclaim(loom_serve_text_model_t* model) {
  return loom_serve_text_state_prepare_reclaim(&model->state);
}

loom_runtime_execution_frontier_t loom_serve_text_model_allocation_frontier(
    loom_serve_text_model_t* model) {
  return loom_runtime_execution_allocation_frontier(model->execution);
}

iree_status_t loom_serve_text_model_submit_reclaim(
    loom_serve_text_model_t* model) {
  return loom_serve_text_state_submit_reclaim(&model->state);
}

iree_status_t loom_serve_text_model_collect_reclaim(
    loom_serve_text_model_t* model) {
  return loom_serve_text_state_collect_reclaim(&model->state);
}

bool loom_serve_text_model_is_reclaiming(const loom_serve_text_model_t* model) {
  return model->state.memory.reclaim != NULL;
}

bool loom_serve_text_model_needs_compaction(
    const loom_serve_text_model_t* model) {
  return loom_serve_text_state_needs_compaction(&model->state);
}

iree_status_t loom_serve_text_model_submit_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_state_submit_trim(&model->state, out_result));
  *out_frontier = loom_runtime_execution_frontier(model->execution);
  return iree_ok_status();
}

iree_status_t loom_serve_text_model_complete_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* result,
    bool* out_complete, loom_runtime_execution_frontier_t* out_frontier) {
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  IREE_RETURN_IF_ERROR(
      loom_serve_text_state_complete_trim(&model->state, result, out_complete));
  *out_frontier = loom_runtime_execution_frontier(model->execution);
  return iree_ok_status();
}

iree_status_t loom_serve_text_model_trim(
    loom_serve_text_model_t* model, loom_serve_text_trim_result_t* out_result) {
  IREE_RETURN_IF_ERROR(loom_runtime_execution_drain(model->execution));
  loom_runtime_memory_operation_await(model->state.memory.reclaim);
  IREE_RETURN_IF_ERROR(loom_serve_text_model_collect_reclaim(model));
  loom_runtime_execution_frontier_t frontier;
  iree_status_t status =
      loom_serve_text_model_submit_trim(model, out_result, &frontier);
  bool complete = false;
  do {
    status = iree_status_join(status,
                              loom_runtime_execution_drain(model->execution));
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_model_complete_trim(model, out_result, &complete,
                                                   &frontier);
    }
  } while (iree_status_is_ok(status) && !complete);
  return status;
}

static iree_status_t loom_serve_text_invoke(loom_serve_text_model_t* model,
                                            iree_vm_function_t function,
                                            iree_vm_variant_span_t arguments,
                                            iree_vm_variant_span_t results) {
  if (model->control.storage_module) {
    loom_runtime_storage_module_set_access(model->control.storage_module,
                                           LOOM_RUNTIME_STORAGE_ACCESS_SUBMIT);
  }
  iree_status_t status =
      iree_vm_invoke(loom_runtime_program_invocation(model->control.program),
                     function, arguments, results);
  if (model->control.storage_module) {
    loom_runtime_storage_module_set_access(model->control.storage_module,
                                           LOOM_RUNTIME_STORAGE_ACCESS_NONE);
  }
  iree_vm_variant_span_reset(arguments);
  return status;
}

static iree_status_t loom_serve_text_submit_step(
    loom_serve_text_row_t* row, int32_t initialize,
    loom_runtime_execution_frontier_t* out_frontier) {
  loom_serve_text_model_t* model = row->model;
  iree_vm_variant_t arguments[TEXT_BINDING_COUNT + 4] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_variant_from_i32(initialize),
      iree_vm_variant_from_i32((int32_t)row->state->source_position),
      iree_vm_variant_from_i32((int32_t)row->step.token_count),
  };
  for (iree_host_size_t i = 0; i < TEXT_BINDING_COUNT; ++i) {
    arguments[i + 4] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->source.types, row->state->buffers[i]);
  }
  iree_vm_variant_t results[2] = {0};
  iree_status_t status = loom_serve_text_invoke(
      model, model->control.step, iree_vm_variant_span_from_array(arguments),
      iree_vm_variant_span_from_array(results));
  int32_t source_position = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(results[1], &source_position);
  }
  if (iree_status_is_ok(status)) {
    row->step.source_position = (uint32_t)source_position;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  const iree_hal_transfer_region_t downloads_region_0 = {
      .row_length = sizeof(int32_t),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_region_t downloads_region_1 = {
      .row_length = sizeof(row->transfer.progress),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t downloads[] = {
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
       .download = {.source_buffer = row->state->buffers[TEXT_TOKENS],
                    .target = &row->transfer.token,
                    .region = &downloads_region_0}},
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
       .download = {.source_buffer = row->state->buffers[TEXT_PROGRESS],
                    .target = row->transfer.progress,
                    .region = &downloads_region_1}},
  };
  uint64_t completion = 0;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_execution_feedback(
        model->execution, IREE_ARRAYSIZE(downloads), downloads, &completion);
  }
  if (iree_status_is_ok(status)) {
    *out_frontier = loom_runtime_execution_frontier(model->execution);
  }
  return status;
}

// Only ownership changes visit this path. The source encoder owns device
// record offsets; native state contributes its already validated byte ranges.
static iree_status_t loom_serve_text_publish_state_bindings(
    loom_serve_text_model_t* model) {
  if (!model->state.recurrent.dirty_count) {
    return iree_ok_status();
  }
  uint32_t count = 0;
  for (iree_host_size_t i = 0; i < model->row_count; ++i) {
    loom_serve_text_state_row_t* row = model->state.rows[i];
    if (!row->recurrent.dirty) {
      continue;
    }
    row->recurrent.dirty = false;
    const uint64_t origin =
        iree_hal_buffer_byte_offset(row->buffers[TEXT_RECURRENT]);
    const uint64_t read_origin =
        row->recurrent.anchor == UINT32_MAX
            ? origin
            : iree_hal_buffer_byte_offset(
                  model->state.recurrent.buffers[row->recurrent.anchor]);
    uint8_t* record =
        model->control.host.bytes[TEXT_HOST_STATE_BINDINGS].data + count++ * 32;
    iree_unaligned_store_le_u64(record, i);
    iree_unaligned_store_le_u64(record + 8, read_origin);
    iree_unaligned_store_le_u64(record + 16, origin);
    iree_unaligned_store_le_u64(record + 24, row->position);
  }
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_STATE_BINDINGS]),
      iree_vm_variant_from_i32((int32_t)count),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_STATE_ORIGINS]),
  };
  IREE_RETURN_IF_ERROR(
      loom_serve_text_invoke(model, model->control.encode_state,
                             iree_vm_variant_span_from_array(arguments),
                             iree_vm_variant_span_empty()));
  const iree_byte_span_t origins =
      model->control.host.bytes[TEXT_HOST_STATE_ORIGINS];
  if (origins.data_length) {
    const iree_hal_transfer_region_t upload_region = {
        .row_length = origins.data_length,
        .row_count = 1,
        .slice_count = 1,
    };
    const iree_hal_transfer_operation_t upload = {
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {.source = origins.data,
                   .target_buffer = model->state.epoch.buffers[2],
                   .region = &upload_region},
    };
    uint64_t completion = 0;
    IREE_RETURN_IF_ERROR(loom_runtime_execution_transfer(model->execution, 1,
                                                         &upload, &completion));
  }
  model->state.recurrent.dirty_count = 0;
  return iree_ok_status();
}

iree_status_t loom_serve_text_row_bind_request(loom_serve_text_row_t* row,
                                               iree_vm_buffer_t* options) {
  loom_serve_text_model_t* model = row->model;
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_variant_from_i32((int32_t)row->state->index),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               options)};
  return loom_serve_text_invoke(model, model->control.bind_request,
                                iree_vm_variant_span_from_array(arguments),
                                iree_vm_variant_span_empty());
}

void loom_serve_text_row_set_logprobs(loom_serve_text_row_t* row,
                                      uint32_t logprobs) {
  row->logprobs = logprobs;
}

// ---------------------------------------------------------------------------
// KS structured outputs (ks-loom structured/). A row with a grammar has its
// logits row exported on every constrained step (the same download as
// logprobs). At epoch completion the device's token is kept when the grammar
// allows it; otherwise it is replaced by a token drawn from the grammar-masked
// distribution of that row (the allowed argmax at T <= 0). Keeping allowed
// tokens and redrawing rejected ones from the masked distribution samples the
// masked distribution exactly, and leaves the output unchanged whenever the
// model already complies. The replacement is what the row publishes, appends
// to its transcript and feeds back as its next decode anchor.
typedef struct loom_serve_text_ks_grammar_entry_t {
  uint64_t hash;
  char* text;
  iree_host_size_t length;
  ksg_grammar_t* grammar;
  iree_host_size_t references;
} loom_serve_text_ks_grammar_entry_t;

// Compiled grammars kept for reuse; referenced entries are never evicted.
#define KS_GRAMMAR_CACHE 64
#define KS_STRUCTURED_OFF 0
#define KS_STRUCTURED_WAITING 1
#define KS_STRUCTURED_ACTIVE 2
#define KS_STRUCTURED_CLOSED 3

static void loom_serve_text_ks_entry_free(loom_serve_text_ks_grammar_entry_t* e) {
  if (!e) return;
  ksg_free(e->grammar);
  free(e->text);
  free(e);
}

static void loom_serve_text_ks_free(loom_serve_text_model_t* model) {
  for (iree_host_size_t i = 0; i < model->ks.count; ++i) {
    loom_serve_text_ks_entry_free(model->ks.entries[i]);
  }
  free(model->ks.entries);
  free(model->ks.bytes);
  free(model->ks.offsets);
  free(model->ks.special);
  free(model->ks.candidates);
  free(model->ks.zeros);
  memset(&model->ks, 0, sizeof(model->ks));
}

static iree_status_t loom_serve_text_ks_vocab(loom_serve_text_model_t* model) {
  if (model->ks.vocab) return iree_ok_status();
  const iree_tokenizer_t* tokenizer = loom_serve_text_model_tokenizer(model);
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(tokenizer);
  const int32_t count = (int32_t)iree_tokenizer_vocab_capacity(vocab);
  uint32_t* offsets = (uint32_t*)malloc(sizeof(uint32_t) * ((size_t)count + 1));
  uint8_t* special = (uint8_t*)calloc((size_t)count, 1);
  iree_host_size_t capacity = (iree_host_size_t)count * 8 + 1024, used = 0;
  uint8_t* bytes = (uint8_t*)malloc(capacity);
  void* candidates = malloc(sizeof(ksg_cand_t) * (size_t)count);
  float* zeros = (float*)calloc((size_t)count, sizeof(float));
  if (!offsets || !special || !bytes || !candidates || !zeros) {
    free(offsets); free(special); free(bytes); free(candidates); free(zeros);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "ks vocab");
  }
  int32_t end_message = -1;
  char storage[512];
  for (int32_t t = 0; t < count; ++t) {
    offsets[t] = (uint32_t)used;
    iree_string_view_t raw = iree_tokenizer_vocab_token_text(vocab, t);
    const iree_tokenizer_token_attr_t attrs =
        iree_tokenizer_vocab_token_attrs(vocab, t);
    // Control/special ids and the added "<|...|>" framing ids (Inkling marks
    // several of them non-special) never occur inside grammar text.
    if (iree_any_bit_set(attrs, IREE_TOKENIZER_TOKEN_ATTR_CONTROL |
                                    IREE_TOKENIZER_TOKEN_ATTR_SPECIAL |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNUSED |
                                    IREE_TOKENIZER_TOKEN_ATTR_UNKNOWN) ||
        (raw.size > 4 && raw.data[0] == '<' && raw.data[1] == '|' &&
         raw.data[raw.size - 2] == '|' && raw.data[raw.size - 1] == '>')) {
      special[t] = 1;
      if (iree_string_view_equal(raw, IREE_SV("<|end_message|>"))) {
        end_message = t;
      }
      continue;
    }
    iree_host_size_t length = 0;
    iree_status_t status = iree_tokenizer_decode(
        tokenizer, iree_tokenizer_make_token_id_list(&t, 1),
        IREE_TOKENIZER_DECODE_FLAG_NONE,
        iree_make_mutable_string_view(storage, sizeof(storage)),
        model->host_allocator, &length);
    if (!iree_status_is_ok(status)) {
      iree_status_free(status);
      special[t] = 1;
      continue;
    }
    if (used + length > capacity) {
      capacity = (used + length) * 2;
      uint8_t* grown = (uint8_t*)realloc(bytes, capacity);
      if (!grown) {
        free(offsets); free(special); free(bytes); free(candidates); free(zeros);
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "ks vocab");
      }
      bytes = grown;
    }
    memcpy(bytes + used, storage, length);
    used += length;
  }
  offsets[count] = (uint32_t)used;
  model->ks.vocab = count;
  model->ks.bytes = bytes;
  model->ks.offsets = offsets;
  model->ks.special = special;
  model->ks.candidates = candidates;
  model->ks.zeros = zeros;
  model->ks.end_message = end_message;
  fprintf(stderr, "[ks-structured] vocab %d ids, %zu bytes, end_message %d\n",
          count, (size_t)used, end_message);
  return iree_ok_status();
}

static ksg_vocab_t loom_serve_text_ks_vocab_view(
    const loom_serve_text_model_t* model) {
  return (ksg_vocab_t){.vocab = model->ks.vocab,
                       .bytes = model->ks.bytes,
                       .off = model->ks.offsets,
                       .special = model->ks.special};
}

static void loom_serve_text_ks_release(loom_serve_text_row_t* row) {
  if (row->ks.entry && row->ks.entry->references) --row->ks.entry->references;
  row->ks.entry = NULL;
  row->ks.phase = KS_STRUCTURED_OFF;
}

static iree_status_t loom_serve_text_ks_lookup(
    loom_serve_text_model_t* model, iree_string_view_t text,
    loom_serve_text_ks_grammar_entry_t** out_entry) {
  uint64_t hash = UINT64_C(1469598103934665603);
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    hash ^= (uint8_t)text.data[i];
    hash *= UINT64_C(1099511628211);
  }
  for (iree_host_size_t i = 0; i < model->ks.count; ++i) {
    loom_serve_text_ks_grammar_entry_t* e = model->ks.entries[i];
    if (e->hash == hash && e->length == text.size &&
        memcmp(e->text, text.data, text.size) == 0 && !e->grammar->failed) {
      // Most recently used entries move to the back (evicted last).
      memmove(&model->ks.entries[i], &model->ks.entries[i + 1],
              (model->ks.count - i - 1) * sizeof(*model->ks.entries));
      model->ks.entries[model->ks.count - 1] = e;
      *out_entry = e;
      return iree_ok_status();
    }
  }
  if (!model->ks.entries) {
    model->ks.entries = calloc(KS_GRAMMAR_CACHE, sizeof(*model->ks.entries));
    if (!model->ks.entries) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "ks cache");
    }
    model->ks.capacity = KS_GRAMMAR_CACHE;
  }
  if (model->ks.count == model->ks.capacity) {
    // Evict the least recently used unreferenced entry.
    iree_host_size_t victim = model->ks.count;
    for (iree_host_size_t i = 0; i < model->ks.count && victim == model->ks.count; ++i) {
      if (!model->ks.entries[i]->references) victim = i;
    }
    if (victim == model->ks.count) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "structured_outputs: every cached grammar is in use");
    }
    loom_serve_text_ks_entry_free(model->ks.entries[victim]);
    memmove(&model->ks.entries[victim], &model->ks.entries[victim + 1],
            (model->ks.count - victim - 1) * sizeof(*model->ks.entries));
    --model->ks.count;
  }
  char error[256];
  ksg_grammar_t* grammar = NULL;
  if (!ksg_compile(text.data, text.size, &grammar, error, sizeof(error))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "structured_outputs.grammar: %s", error);
  }
  loom_serve_text_ks_grammar_entry_t* e = calloc(1, sizeof(*e));
  char* copy = (char*)malloc(text.size + 1);
  if (!e || !copy) {
    free(e); free(copy); ksg_free(grammar);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "ks cache");
  }
  memcpy(copy, text.data, text.size);
  copy[text.size] = 0;
  *e = (loom_serve_text_ks_grammar_entry_t){
      .hash = hash, .text = copy, .length = text.size, .grammar = grammar};
  model->ks.entries[model->ks.count++] = e;
  *out_entry = e;
  return iree_ok_status();
}

// KS thinking budget (server/thinking_budget.patch). A thinking-on reply spends at
// most `budget` tokens inside thinking messages: once the count is reached the
// host replaces the next selected tokens with <|end_message|><|message_model|>,
// and the model then opens its answer: text, or a tool call (`<|message_model|>`
// then the tool's name, then <|content_invoke_tool_json|>); a second thinking
// message is turned into text. Only thinking is counted or touched: a long
// answer or tool call (a heredoc writing a whole file) is never cut. Budget
// forcing: no second pass, nothing wasted. The budget is the request's
// "thinking_budget" (-1 = no limit), else LOOM_THINKING_BUDGET, else 512.
static int32_t loom_serve_text_think_default(void) {
  static int32_t value = -2;
  if (value == -2) {
    const char* env = getenv("LOOM_THINKING_BUDGET");
    value = (env && *env) ? (int32_t)atoi(env) : 512;
    if (value < 0) value = -1;
  }
  return value;
}

static void loom_serve_text_think_ids(loom_serve_text_model_t* model) {
  if (model->think_ids.ready) return;
  const iree_tokenizer_vocab_t* vocab =
      iree_tokenizer_vocab(loom_serve_text_model_tokenizer(model));
  const int32_t count = (int32_t)iree_tokenizer_vocab_capacity(vocab);
  int32_t* slots[4] = {&model->think_ids.end_message,
                       &model->think_ids.message_model,
                       &model->think_ids.content_text,
                       &model->think_ids.content_thinking};
  const iree_string_view_t names[4] = {
      IREE_SV("<|end_message|>"), IREE_SV("<|message_model|>"),
      IREE_SV("<|content_text|>"), IREE_SV("<|content_thinking|>")};
  for (int i = 0; i < 4; ++i) *slots[i] = -1;
  for (int32_t t = 0; t < count; ++t) {
    const iree_string_view_t raw = iree_tokenizer_vocab_token_text(vocab, t);
    if (raw.size < 4 || raw.data[0] != '<' || raw.data[1] != '|') continue;
    for (int i = 0; i < 4; ++i) {
      if (*slots[i] < 0 && iree_string_view_equal(raw, names[i])) *slots[i] = t;
    }
  }
  model->think_ids.ready = true;
  fprintf(stderr,
          "[ks-think] default budget %d; ids end_message %d message_model %d "
          "content_text %d content_thinking %d\n",
          loom_serve_text_think_default(), model->think_ids.end_message,
          model->think_ids.message_model, model->think_ids.content_text,
          model->think_ids.content_thinking);
}

static void loom_serve_text_think_begin(loom_serve_text_row_t* row,
                                        const loom_serve_text_chat_t* chat) {
  row->think.phase = 0;
  row->think.count = 0;
  row->think.budget = -1;
  row->think.in_thinking = false;
  if (!chat) return;
  const int32_t budget = chat->ks_sampling.has_thinking_budget
                             ? chat->ks_sampling.thinking_budget
                             : loom_serve_text_think_default();
  if (budget < 0) return;
  loom_serve_text_model_t* model = row->model;
  loom_serve_text_think_ids(model);
  if (model->think_ids.end_message < 0 || model->think_ids.message_model < 0 ||
      model->think_ids.content_text < 0 || model->think_ids.content_thinking < 0) {
    return;
  }
  // A prompt that already opened the thinking message starts inside it.
  const iree_string_view_t prompt = iree_string_builder_view(&chat->prompt);
  const iree_string_view_t open = IREE_SV("<|content_thinking|>");
  row->think.in_thinking =
      prompt.size >= open.size &&
      memcmp(prompt.data + prompt.size - open.size, open.data, open.size) == 0;
  row->think.phase = 1;
  row->think.budget = budget;
}

// Before the grammar hook, so a constrained answer sees the forced header.
static void loom_serve_text_think_apply(loom_serve_text_model_t* model,
                                        loom_serve_text_row_t* row,
                                        loom_serve_text_result_t* result) {
  const int32_t token = result->tokens[0];
  int32_t out = token;
  switch (row->think.phase) {
    case 1:
      if (token == model->think_ids.content_thinking) {
        row->think.in_thinking = true;
        break;
      }
      if (!row->think.in_thinking) break;  // text, a tool call: never counted
      if (token == model->think_ids.end_message) {
        row->think.in_thinking = false;  // the model closed its thinking itself
        break;
      }
      row->think.count += (int32_t)result->output_count;
      if (row->think.count > row->think.budget) {
        out = model->think_ids.end_message;
        row->think.in_thinking = false;
        row->think.phase = 2;
        fprintf(stderr, "[ks-think] budget %d reached: closing the thinking message\n",
                row->think.budget);
      }
      break;
    case 2:
      out = model->think_ids.message_model;
      row->think.phase = 3;
      break;
    case 3:
      // The model opens its answer as it likes (text, or a tool's name then the
      // call), except with more thinking.
      if (token == model->think_ids.content_thinking) {
        out = model->think_ids.content_text;
      }
      row->think.phase = 0;
      break;
    default:
      return;
  }
  if (out != token) {
    result->tokens[0] = out;
    result->output_count = 1;
  }
}

// KS loop guard (server/loop_guard.patch). Small models can fall into
// repeating themselves (seen 2026-12-12: Inkling at temperature 0.2 rewrote the
// same paragraphs of a story inside a tool call until its 8000-token limit, and
// the cut-off call came back blank). Every generated token is checked against
// an index of this reply's 8-token sequences: `run` counts consecutive tokens
// that continue an earlier stretch of the same reply verbatim, and `next` is
// the token that came next there. Past LOOP_ACT copied tokens the reply is
// looping: the host downloads the row's logits and, whenever the model picks
// `next`, redraws from its own distribution without that token (the idea of
// the DRY sampler), at the request's temperature. For LOOP_COOLDOWN tokens
// after a loop, shorter copies (LOOP_COOLDOWN_ACT) are steered too, so it does
// not slide straight back. A reply that still loops (LOOP_MAX_EPISODES loops,
// or a copy of LOOP_HARD tokens) is ended. Only this reply's own output is
// indexed: copying from the prompt (quoting a file it read) is never touched.
// LOOM_LOOP_GUARD=0 turns it off.
#define LOOP_N 8
#define LOOP_TABLE (1 << 14)
#define LOOP_WATCH 48
#define LOOP_ACT 64
#define LOOP_COOLDOWN 512
#define LOOP_COOLDOWN_ACT 4
// A steered token is drawn at least this hot: at a low request temperature the
// runner-up is usually a synonym that slides straight back into the loop.
#define LOOP_REDRAW_MIN_T 1.0f
#define LOOP_MAX_EPISODES 6
#define LOOP_HARD 512

static bool loom_serve_text_loop_enabled(void) {
  static int value = -1;
  if (value < 0) {
    const char* env = getenv("LOOM_LOOP_GUARD");
    value = !(env && env[0] == '0');
  }
  return value == 1;
}

static void loom_serve_text_loop_begin(loom_serve_text_row_t* row,
                                       const loom_serve_text_chat_t* chat,
                                       uint64_t serial) {
  row->loop.on = false;
  row->loop.count = row->loop.run = row->loop.cooldown = 0;
  row->loop.episodes = row->loop.steered = 0;
  row->loop.next = -1;
  row->loop.wants = false;
  row->loop.step = 0;
  if (!chat || !loom_serve_text_loop_enabled()) return;
  // The redraw's scratch (ks.candidates) comes with the grammar's vocabulary.
  iree_status_t vocab_status = loom_serve_text_ks_vocab(row->model);
  if (!iree_status_is_ok(vocab_status)) {
    iree_status_free(vocab_status);
    return;
  }
  if (!row->loop.keys) {
    row->loop.keys = (uint64_t*)calloc(LOOP_TABLE, sizeof(uint64_t));
    row->loop.ends = (int32_t*)calloc(LOOP_TABLE, sizeof(int32_t));
    if (!row->loop.keys || !row->loop.ends) {
      free(row->loop.keys); free(row->loop.ends);
      row->loop.keys = NULL; row->loop.ends = NULL;
      return;
    }
  } else {
    memset(row->loop.keys, 0, LOOP_TABLE * sizeof(uint64_t));
  }
  row->loop.temperature = chat->ks_sampling.temperature;
  row->loop.top_p = chat->ks_sampling.top_p;
  row->loop.top_k = chat->ks_sampling.top_k;
  row->loop.seed = chat->ks_sampling.has_seed
                       ? chat->ks_sampling.seed
                       : ksg_mix64(serial ^ (uint64_t)iree_time_now() ^ 0x5bd1e995ull);
  row->loop.on = true;
}

static void loom_serve_text_loop_free(loom_serve_text_row_t* row) {
  free(row->loop.tokens); free(row->loop.keys); free(row->loop.ends);
  row->loop.tokens = NULL; row->loop.keys = NULL; row->loop.ends = NULL;
  row->loop.capacity = 0;
  row->loop.on = false;
}

static uint64_t loom_serve_text_loop_hash(const int32_t* t) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 0; i < LOOP_N; ++i) {
    h ^= (uint32_t)t[i];
    h *= 1099511628211ull;
  }
  return h ? h : 1;
}

// LOOM_LOOP_DEBUG=1: prints tokens [from, to) of this reply as text (special
// tokens by name), to see what a long reply is made of.
static void loom_serve_text_loop_dump(loom_serve_text_row_t* row, int32_t from, int32_t to) {
  static int debug = -1;
  if (debug < 0) { const char* e = getenv("LOOM_LOOP_DEBUG"); debug = e && e[0] == '1'; }
  if (!debug) return;
  loom_serve_text_model_t* model = row->model;
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(loom_serve_text_model_tokenizer(model));
  fprintf(stderr, "[ks-loop-debug] tokens %d-%d: ", from, to);
  for (int32_t i = from; i < to && i < row->loop.count; ++i) {
    const int32_t t = row->loop.tokens[i];
    if (t >= 0 && t < model->ks.vocab && !model->ks.special[t]) {
      fwrite(model->ks.bytes + model->ks.offsets[t], 1, model->ks.offsets[t + 1] - model->ks.offsets[t], stderr);
    } else {
      const iree_string_view_t raw = t >= 0 ? iree_tokenizer_vocab_token_text(vocab, t) : iree_string_view_empty();
      fprintf(stderr, "[%.*s#%d]", (int)raw.size, raw.data, t);
    }
  }
  fprintf(stderr, "\n");
}

// Records `token` and updates the copy run.
static void loom_serve_text_loop_push(loom_serve_text_row_t* row, int32_t token) {
  if (row->loop.count == row->loop.capacity) {
    const int32_t grown = row->loop.capacity ? row->loop.capacity * 2 : 1024;
    int32_t* tokens = (int32_t*)realloc(row->loop.tokens, sizeof(int32_t) * (size_t)grown);
    if (!tokens) { row->loop.on = false; return; }
    row->loop.tokens = tokens;
    row->loop.capacity = grown;
  }
  int32_t* t = row->loop.tokens;
  t[row->loop.count++] = token;
  if (row->loop.count == 400) loom_serve_text_loop_dump(row, 0, 400);
  if (row->loop.count == 3000) loom_serve_text_loop_dump(row, 2600, 3000);
  if (row->loop.count < LOOP_N) return;
  const int32_t end = row->loop.count - 1;
  const uint64_t h = loom_serve_text_loop_hash(t + end - LOOP_N + 1);
  uint32_t slot = (uint32_t)h & (LOOP_TABLE - 1);
  int32_t earlier = -1;
  for (int probe = 0; probe < LOOP_TABLE; ++probe, slot = (slot + 1) & (LOOP_TABLE - 1)) {
    if (row->loop.keys[slot] == 0) break;
    if (row->loop.keys[slot] == h) {
      const int32_t e = row->loop.ends[slot];
      if (memcmp(t + e - LOOP_N + 1, t + end - LOOP_N + 1, sizeof(int32_t) * LOOP_N) == 0) earlier = e;
      break;
    }
  }
  if (earlier >= 0 && earlier < end) {
    ++row->loop.run;
    row->loop.next = t[earlier + 1];  // earlier < end, so it exists
  } else {
    row->loop.run = 0;
    row->loop.next = -1;
  }
  // Remember the latest end of this sequence (a fresh slot, or the matched one).
  row->loop.keys[slot] = h;
  row->loop.ends[slot] = end;
}

// Draws from logits x without `banned`: argmax at temperature 0, otherwise a
// softmax sample over the tokens within 30*T of the best, then top_k / top_p.
static int32_t loom_serve_text_loop_redraw(loom_serve_text_model_t* model,
                                           loom_serve_text_row_t* row,
                                           const float* x, int32_t banned) {
  const int32_t vocab = (int32_t)model->logprobs.vocab;
  ksg_cand_t* cand = (ksg_cand_t*)model->ks.candidates;
  if (!cand || vocab <= 0) return -1;
  float best = -3.0e38f;
  int32_t best_id = -1;
  for (int32_t v = 0; v < vocab; ++v) {
    if (v != banned && x[v] > best) { best = x[v]; best_id = v; }
  }
  const float temperature = row->loop.temperature > LOOP_REDRAW_MIN_T ? row->loop.temperature : LOOP_REDRAW_MIN_T;
  if (best_id < 0) return best_id;
  int n = 0;
  for (int32_t v = 0; v < vocab; ++v) {
    if (v != banned && x[v] >= best - 30.0f * temperature) { cand[n].x = x[v]; cand[n].id = v; ++n; }
  }
  qsort(cand, (size_t)n, sizeof(ksg_cand_t), ksg_cand_cmp);
  if (row->loop.top_k > 0 && n > row->loop.top_k) n = row->loop.top_k;
  double sum = 0;
  for (int k = 0; k < n; ++k) sum += exp((double)(cand[k].x - best) / temperature);
  if (row->loop.top_p > 0.0f && row->loop.top_p < 1.0f) {
    double acc = 0;
    int keep = n;
    for (int k = 0; k < n; ++k) {
      acc += exp((double)(cand[k].x - best) / temperature) / sum;
      if (acc >= row->loop.top_p) { keep = k + 1; break; }
    }
    n = keep;
    sum = 0;
    for (int k = 0; k < n; ++k) sum += exp((double)(cand[k].x - best) / temperature);
  }
  const double r = (double)(ksg_mix64(row->loop.seed + row->loop.step) >> 11) * (1.0 / 9007199254740992.0) * sum;
  double acc = 0;
  for (int k = 0; k < n; ++k) {
    acc += exp((double)(cand[k].x - best) / temperature);
    if (acc >= r) return cand[k].id;
  }
  return cand[n - 1].id;
}

// True when `x` holds real logits. The package writes a span's row only for
// requests whose options ask for logits (logprobs, grammar); for any other
// request the downloaded row is all zeros, and a redraw from it would pick a
// token uniformly from the whole vocabulary (seen 2026-12-12: a stray escape
// inside a tool call's JSON, Loom 500). Without real logits the guard only
// reports a loop: it never steers or ends the reply.
static bool loom_serve_text_loop_has_logits(loom_serve_text_model_t* model, const float* x) {
  if (!x) return false;
  const int32_t vocab = (int32_t)model->logprobs.vocab;
  for (int32_t v = 0; v < vocab; ++v) {
    if (x[v] != 0.0f) return true;
  }
  return false;
}

// After the thinking budget, before the grammar: steers the selected token out
// of a loop (logits is the span's exported row, or NULL), then records it.
static void loom_serve_text_loop_apply(loom_serve_text_model_t* model,
                                       loom_serve_text_row_t* row,
                                       const float* logits,
                                       loom_serve_text_result_t* result) {
  int32_t token = result->tokens[0];
  ++row->loop.step;
  const bool looping = row->loop.run >= LOOP_ACT ||
                       (row->loop.cooldown > 0 && row->loop.run >= LOOP_COOLDOWN_ACT);
  if (row->loop.run >= LOOP_ACT && (row->loop.cooldown == 0 || row->loop.run == LOOP_ACT)) {
    ++row->loop.episodes;
    row->loop.cooldown = LOOP_COOLDOWN;
    fprintf(stderr, "[ks-loop] loop %d: the last %d tokens repeat an earlier stretch of this reply; steering out\n",
            row->loop.episodes, row->loop.run);
  }
  const bool can_steer = looping && loom_serve_text_loop_has_logits(model, logits);
  if (looping && !can_steer && row->loop.run == LOOP_ACT) {
    fprintf(stderr, "[ks-loop] no logits for this request: reporting only, not steering\n");
  }
  if (can_steer && (row->loop.episodes > LOOP_MAX_EPISODES || row->loop.run >= LOOP_HARD)) {
    fprintf(stderr, "[ks-loop] gave up: %d loops, %d tokens steered; ending the reply\n",
            row->loop.episodes, row->loop.steered);
    result->tokens[0] = model->source.eos_token;
    result->output_count = 1;
    row->loop.on = false;
    row->loop.wants = false;
    return;
  }
  if (can_steer && token == row->loop.next) {
    const int32_t chosen = loom_serve_text_loop_redraw(model, row, logits, row->loop.next);
    if (chosen >= 0 && chosen != token) {
      token = chosen;
      result->tokens[0] = token;
      result->output_count = 1;
      ++row->loop.steered;
    }
  }
  // From the second loop on, steering lasts to the end of the reply.
  if (row->loop.cooldown > 0 && row->loop.episodes < 2) --row->loop.cooldown;
  loom_serve_text_loop_push(row, token);
  row->loop.wants = row->loop.on && (row->loop.run >= LOOP_WATCH || row->loop.cooldown > 0);
}

iree_status_t loom_serve_text_row_set_structured(
    loom_serve_text_row_t* row, const loom_serve_text_chat_t* chat,
    uint64_t serial) {
  loom_serve_text_ks_release(row);
  loom_serve_text_think_begin(row, chat);
  loom_serve_text_loop_begin(row, chat, serial);
  if (!chat || !iree_string_builder_size(&chat->grammar)) return iree_ok_status();
  loom_serve_text_model_t* model = row->model;
  IREE_RETURN_IF_ERROR(loom_serve_text_ks_vocab(model));
  if (model->ks.end_message < 0) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "structured_outputs: tokenizer has no <|end_message|>");
  }
  loom_serve_text_ks_grammar_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_text_ks_lookup(
      model, iree_string_builder_view(&chat->grammar), &entry));
  ++entry->references;
  row->ks.entry = entry;
  // Thinking off: the prompt already opened the answer message, possibly
  // followed by continue_final_message text (no framing token after the
  // header), which the grammar has already consumed (checked at render).
  const iree_string_view_t prompt = iree_string_builder_view(&chat->prompt);
  const iree_string_view_t header = IREE_SV("<|message_model|><|content_text|>");
  row->ks.phase = KS_STRUCTURED_WAITING;
  row->ks.state = ksg_start(entry->grammar);
  for (iree_host_size_t at = prompt.size >= header.size ? prompt.size - header.size + 1 : 0;
       at-- > 0;) {
    if (memcmp(prompt.data + at, header.data, header.size) != 0) continue;
    const iree_string_view_t tail =
        iree_string_view_remove_prefix(prompt, at + header.size);
    if (iree_string_view_find(tail, IREE_SV("<|"), 0) == IREE_STRING_VIEW_NPOS) {
      row->ks.phase = KS_STRUCTURED_ACTIVE;
      row->ks.state = ksg_walk(entry->grammar, row->ks.state,
                               (const uint8_t*)tail.data, tail.size);
      if (row->ks.state < 0) {
        loom_serve_text_ks_release(row);
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "structured_outputs.grammar: the continued "
                                "assistant text is not a prefix the grammar "
                                "allows");
      }
    }
    break;
  }
  row->ks.previous = -1;
  row->ks.temperature = chat->ks_sampling.temperature;
  row->ks.top_p = chat->ks_sampling.top_p;
  row->ks.top_k = chat->ks_sampling.top_k;
  row->ks.seed = chat->ks_sampling.has_seed
                     ? chat->ks_sampling.seed
                     : ksg_mix64(serial ^ (uint64_t)iree_time_now());
  row->ks.step = 0;
  row->ks.steps = row->ks.overrides = row->ks.unexported = 0;
  row->ks.check_ns = row->ks.redraw_ns = 0;
  return iree_ok_status();
}

static bool loom_serve_text_ks_wants_row(const loom_serve_text_row_t* row) {
  return row->ks.phase == KS_STRUCTURED_ACTIVE;
}

static bool loom_serve_text_ks_token_is(loom_serve_text_model_t* model,
                                        int32_t token, iree_string_view_t text) {
  const iree_tokenizer_vocab_t* vocab =
      iree_tokenizer_vocab(loom_serve_text_model_tokenizer(model));
  return token >= 0 && token < model->ks.vocab &&
         iree_string_view_equal(iree_tokenizer_vocab_token_text(vocab, token), text);
}

// Applies the grammar to the span's selected token (tokens[0]); logits is the
// span's exported row or NULL when the package exported none for it.
static void loom_serve_text_ks_apply(loom_serve_text_model_t* model,
                                     loom_serve_text_row_t* row,
                                     const float* logits,
                                     loom_serve_text_result_t* result) {
  int32_t token = result->tokens[0];
  const int32_t end_message = model->ks.end_message;
  switch (row->ks.phase) {
    case KS_STRUCTURED_WAITING:
      // Thinking on: the answer message opens with
      // <|message_model|><|content_text|>; constrain from the next token.
      if (loom_serve_text_ks_token_is(model, row->ks.previous,
                                      IREE_SV("<|message_model|>")) &&
          loom_serve_text_ks_token_is(model, token, IREE_SV("<|content_text|>"))) {
        row->ks.phase = KS_STRUCTURED_ACTIVE;
        row->ks.state = ksg_start(row->ks.entry->grammar);
      }
      row->ks.previous = token;
      return;
    case KS_STRUCTURED_ACTIVE: {
      ksg_grammar_t* g = row->ks.entry->grammar;
      const ksg_vocab_t vocab = loom_serve_text_ks_vocab_view(model);
      ++row->ks.steps;
      const iree_time_t check_start = iree_time_now();
      const bool allowed =
          ksg_token_ok(g, &vocab, row->ks.state, token, end_message);
      row->ks.check_ns += iree_time_now() - check_start;
      if (!allowed) {
        const iree_time_t redraw_start = iree_time_now();
        const float* x = logits ? logits : model->ks.zeros;
        if (!logits) ++row->ks.unexported;  // lowest-id allowed token
        const int32_t chosen = ksg_select(
            g, &vocab, row->ks.state, end_message, x,
            logits ? row->ks.temperature : 0.0f, row->ks.top_p, row->ks.top_k,
            row->ks.seed + row->ks.step, (ksg_cand_t*)model->ks.candidates);
        if (chosen >= 0) {
          token = chosen;
          ++row->ks.overrides;
        }
        row->ks.redraw_ns += iree_time_now() - redraw_start;
      }
      ++row->ks.step;
      if (token == end_message) {
        row->ks.phase = KS_STRUCTURED_CLOSED;
      } else if (token >= 0 && token < vocab.vocab && !vocab.special[token]) {
        row->ks.state =
            ksg_walk(g, row->ks.state, vocab.bytes + vocab.off[token],
                     vocab.off[token + 1] - vocab.off[token]);
        if (row->ks.state < 0) loom_serve_text_ks_release(row);  // DFA limit
      } else {
        loom_serve_text_ks_release(row);
      }
      break;
    }
    case KS_STRUCTURED_CLOSED:
      // The answer message is closed: the turn ends here.
      token = model->source.eos_token;
      fprintf(stderr,
              "[ks-structured] done: %u constrained steps, %u replaced, %u "
              "without an exported row, check %.1f us/step, redraw %.3f "
              "ms/replacement\n",
              row->ks.steps, row->ks.overrides, row->ks.unexported,
              row->ks.steps ? row->ks.check_ns / 1e3 / row->ks.steps : 0.0,
              row->ks.overrides ? row->ks.redraw_ns / 1e6 / row->ks.overrides
                                : 0.0);
      loom_serve_text_ks_release(row);
      break;
    default:
      return;
  }
  result->tokens[0] = token;
}

// KS logprobs: the package's logits export (loom-skills LOGITS.md) writes one
// full-vocabulary f32 row per selecting span i < slots into state allocation 5
// at 32768 + i * row_bytes, row_bytes = ceil(vocab / 128) * 512. Downloads the
// rows of spans whose request asked for logprobs on the feedback branch, so the
// epoch frontier covers them. Nothing is enqueued when no span asks.
#define KS_LOGITS_REGION 32768
static iree_status_t loom_serve_text_logprobs_submit(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans) {
  model->logprobs.pending = 0;
  iree_hal_buffer_t* outputs = model->state.epoch.buffers[5];
  bool wanted = false;
  for (iree_host_size_t i = 0; i < span_count && !wanted; ++i) {
    wanted = (model->rows[spans[i].row_index]->logprobs ||
              model->rows[spans[i].row_index]->loop.wants ||
              loom_serve_text_ks_wants_row(model->rows[spans[i].row_index])) &&
             iree_any_bit_set(spans[i].flags,
                              LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT);
  }
  if (!wanted || !outputs) return iree_ok_status();
  if (!model->logprobs.row_floats) {
    model->logprobs.vocab = iree_tokenizer_vocab_capacity(
        iree_tokenizer_vocab(loom_serve_text_model_tokenizer(model)));
    model->logprobs.row_floats = (model->logprobs.vocab + 127) / 128 * 128;
  }
  const iree_host_size_t row_bytes = model->logprobs.row_floats * 4;
  const iree_device_size_t length = iree_hal_buffer_byte_length(outputs);
  if (length < KS_LOGITS_REGION + row_bytes) {
    return iree_ok_status();  // The package was loaded without llm.logits.
  }
  const iree_host_size_t slots =
      iree_min((length - KS_LOGITS_REGION) / row_bytes, 64);
  if (model->logprobs.capacity < slots * row_bytes) {
    iree_allocator_free(model->host_allocator, model->logprobs.rows);
    model->logprobs.rows = NULL;
    model->logprobs.capacity = 0;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(model->host_allocator,
                                               slots * row_bytes,
                                               (void**)&model->logprobs.rows));
    model->logprobs.capacity = slots * row_bytes;
  }
  const iree_hal_transfer_region_t region = {
      .row_length = row_bytes, .row_count = 1, .slice_count = 1};
  iree_hal_transfer_operation_t downloads[64];
  iree_host_size_t count = 0;
  uint64_t pending = 0;
  for (iree_host_size_t i = 0; i < span_count && i < slots; ++i) {
    if (!(model->rows[spans[i].row_index]->logprobs ||
          model->rows[spans[i].row_index]->loop.wants ||
          loom_serve_text_ks_wants_row(model->rows[spans[i].row_index])) ||
        !iree_any_bit_set(spans[i].flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT)) {
      continue;
    }
    downloads[count++] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {.source_buffer = outputs,
                     .source_offset = KS_LOGITS_REGION + i * row_bytes,
                     .target = model->logprobs.rows + i * model->logprobs.row_floats,
                     .region = &region}};
    pending |= 1ull << i;
  }
  if (!count) return iree_ok_status();
  uint64_t completion = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_execution_feedback(
      model->execution, count, downloads, &completion));
  model->logprobs.pending = pending;
  return iree_ok_status();
}

// KS logprobs: log-softmax of the downloaded row; the chosen token's value
// and the top entries (ties keep the lowest id, as the device argmax does).
static void loom_serve_text_logprobs_complete(loom_serve_text_model_t* model,
                                              iree_host_size_t span_index,
                                              uint32_t logprobs,
                                              loom_serve_text_result_t* result) {
  const float* x =
      model->logprobs.rows + span_index * model->logprobs.row_floats;
  const iree_host_size_t vocab = model->logprobs.vocab;
  const uint32_t top = iree_min(logprobs - 1, LOOM_SERVE_TEXT_MAX_TOP_LOGPROBS);
  // Always find the argmax so top_ids[0] is available for checking.
  const uint32_t keep = top ? top : 1;
  float max_value = -INFINITY;
  for (iree_host_size_t v = 0; v < vocab; ++v) {
    if (x[v] > max_value) max_value = x[v];
  }
  // expf terms, double partial sums: matches a double-exp sum to ~1e-9 in the
  // log-sum-exp at about two thirds of its cost (~0.9 ms per row here).
  double partial[8] = {0};
  iree_host_size_t v = 0;
  for (; v + 8 <= vocab; v += 8) {
    for (int j = 0; j < 8; ++j) partial[j] += expf(x[v + j] - max_value);
  }
  double sum = 0.0;
  for (int j = 0; j < 8; ++j) sum += partial[j];
  for (; v < vocab; ++v) sum += expf(x[v] - max_value);
  uint32_t filled = 0;
  for (iree_host_size_t v = 0; v < vocab; ++v) {
    const float value = x[v];
    if (filled == keep && value <= result->top_logprobs[keep - 1]) continue;
    uint32_t at = filled < keep ? filled++ : keep - 1;
    while (at > 0 && result->top_logprobs[at - 1] < value) {
      result->top_logprobs[at] = result->top_logprobs[at - 1];
      result->top_ids[at] = result->top_ids[at - 1];
      --at;
    }
    result->top_logprobs[at] = value;
    result->top_ids[at] = (int32_t)v;
  }
  const double lse = (double)max_value + log(sum);
  for (uint32_t k = 0; k < filled; ++k) {
    result->top_logprobs[k] = (float)((double)result->top_logprobs[k] - lse);
  }
  const int32_t token = result->tokens[0];
  result->logprob = token >= 0 && (iree_host_size_t)token < vocab
                        ? (float)((double)x[token] - lse)
                        : -INFINITY;
  result->top_count = top;
  result->has_logprob = true;
}

enum {
  TEXT_VERIFICATION_STOP_FIELD_COUNT =
      1 + LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY,
};

static iree_status_t loom_serve_text_validate_verification_stops(
    const loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_verification_stops_t* verification_stops,
    bool* out_has_stops) {
  *out_has_stops = false;
  if (!verification_stops) {
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < span_count; ++i) {
    const loom_serve_text_verification_stops_t* stops = &verification_stops[i];
    if (stops->count > LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "verification stop count for span %zu exceeds capacity %d", i,
          LOOM_SERVE_TEXT_VERIFICATION_STOP_CAPACITY);
    }
    *out_has_stops |= stops->count != 0;
    for (uint32_t j = 0; j < stops->count; ++j) {
      const int32_t token = stops->token_ids[j];
      if (token < 0 || token == model->source.eos_token) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid verification stop token for span %zu",
                                i);
      }
      for (uint32_t k = 0; k < j; ++k) {
        if (token == stops->token_ids[k]) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "duplicate verification stop token for span %zu", i);
        }
      }
    }
  }
  return iree_ok_status();
}

static void loom_serve_text_write_verification_stops(
    iree_host_size_t span_count,
    const loom_serve_text_verification_stops_t* verification_stops,
    iree_byte_span_t target) {
  const iree_host_size_t record_bytes =
      TEXT_VERIFICATION_STOP_FIELD_COUNT * sizeof(uint32_t);
  memset(target.data, 0, span_count * record_bytes);
  if (!verification_stops) {
    return;
  }
  for (iree_host_size_t i = 0; i < span_count; ++i) {
    uint8_t* record = target.data + i * record_bytes;
    const loom_serve_text_verification_stops_t* stops = &verification_stops[i];
    iree_unaligned_store_le_u32(record, stops->count);
    for (uint32_t j = 0; j < stops->count; ++j) {
      iree_unaligned_store_le_u32(record + (j + 1) * sizeof(uint32_t),
                                  (uint32_t)stops->token_ids[j]);
    }
  }
}

static iree_status_t loom_serve_text_model_submit_epoch_impl(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  if (out_capture) {
    *out_capture = NULL;
  }
  if (!span_count || span_count > model->span_capacity) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "epoch span count exceeds the submission budget");
  }
  bool has_verification_stops = false;
  IREE_RETURN_IF_ERROR(loom_serve_text_validate_verification_stops(
      model, span_count, verification_stops, &has_verification_stops));
  const bool encodes = model->source.mode == LOOM_SERVE_TEXT_MODE_ENCODE;
  if (encodes != (out_capture != NULL) ||
      (encodes && (output_limits || continuation || has_verification_stops))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "known-input encoding requires capture ownership "
                            "without speculative continuation");
  }
  if (continuation && !output_limits) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "continuation requires speculative output limits");
  }
  if (has_verification_stops && !output_limits) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "verification stops require speculative output limits");
  }
  if (has_verification_stops && !model->source.verification_stop_capacity) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "source package does not support speculative verification stops");
  }
  if (output_limits &&
      !iree_any_bit_set(model->state.flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "draft artifacts were not loaded");
  }
  // Validate the caller's plan before changing reusable payloads or submitting
  // any work. The device consumes this one established partition invariant.
  iree_host_size_t token_count = 0;
  uint32_t* extents = model->invocation.extents;
  uint32_t* next_indices = model->invocation.next_indices;
  uint8_t* continued = model->control.host.bytes[TEXT_HOST_CONTINUATIONS].data;
  memset(continued, 0, span_count * sizeof(uint32_t));
  bool continued_speculative = false;
  const iree_host_size_t epoch_count = continuation ? 2 : 1;
  const iree_host_size_t width = model->draft_depth + 1;
  const iree_host_size_t output_capacity =
      iree_min(width * epoch_count, LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
  bool proposes = false;
  bool has_media_input = false;
  for (iree_host_size_t i = 0; i < span_count; ++i) {
    const loom_serve_text_span_t* span = &spans[i];
    if ((encodes && (span->flags || span->media)) ||
        span->row_index >= model->row_count || !span->token_count ||
        !span->token_ids ||
        span->token_count > model->token_capacity - token_count ||
        (span->flags & ~(LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT |
                         LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid text epoch span %zu", i);
    }
    if (model->rows[span->row_index]->state->snapshot) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "epoch row %zu is suspended", span->row_index);
    }
    const iree_host_size_t prior = model->rows[span->row_index]->planning.first;
    if (prior < i && spans[prior].row_index == span->row_index) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "epoch repeats resident row %zu",
                              span->row_index);
    }
    if (span->token_count > model->context_capacity -
                                model->rows[span->row_index]->state->position) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "epoch span %zu exceeds remaining context", i);
    }
    const bool generates =
        iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE);
    if (generates && span->media) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "speculative text span %zu carries media", i);
    }
    if (generates && (!output_limits || !output_limits[i])) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "proposal requires a speculative text span");
    }
    if (output_limits && output_limits[i]) {
      const loom_serve_text_row_t* row = model->rows[span->row_index];
      if (output_limits[i] > output_capacity || span->token_count != width ||
          !iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT) ||
          !row->has_prediction || row->transfer.progress[7] ||
          span->token_ids[0] != row->transfer.token) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid speculative text span %zu", i);
      }
    }
    const uint32_t credit = output_limits ? output_limits[i] : 0;
    model->invocation.grants[i] = (loom_serve_text_epoch_grant_t){
        .row_index = (uint32_t)span->row_index,
        .known_limit = credit ? 0 : (uint32_t)span->token_count,
        .output_limit =
            credit ? (uint32_t)iree_min(credit, width)
                   : iree_any_bit_set(span->flags,
                                      LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT),
    };
    extents[i] = (uint32_t)span->token_count;
    model->rows[span->row_index]->planning.first = i;
    token_count += span->token_count;
    proposes |= generates;
    has_media_input |= span->media != NULL;
  }

  iree_host_size_t next_token_count = 0;
  if (continuation) {
    if (!continuation->span_count || continuation->span_count > span_count) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "continuation must name a nonempty subset of the first spans");
    }
    for (iree_host_size_t i = 0; i < continuation->span_count; ++i) {
      const loom_serve_text_span_t* span = &continuation->spans[i];
      if (span->row_index >= model->row_count || !span->token_count ||
          span->token_count > model->token_capacity - next_token_count ||
          (span->flags & ~(LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT |
                           LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE))) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "invalid continuation span %zu", i);
      }
      loom_serve_text_row_t* resident = model->rows[span->row_index];
      const iree_host_size_t first = resident->planning.first;
      const iree_host_size_t next = resident->planning.next;
      if (first >= span_count || spans[first].row_index != span->row_index ||
          (next < i &&
           continuation->spans[next].row_index == span->row_index)) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "continuation must use distinct first-plan rows");
      }
      const loom_serve_text_span_t* prior = &spans[first];
      loom_serve_text_epoch_grant_t* grant = &model->invocation.grants[first];
      const uint32_t limit = continuation->output_limits[i];
      const iree_host_size_t remaining =
          model->context_capacity -
          model->rows[span->row_index]->state->position;
      if (limit) {
        if (limit < 3 || limit > output_capacity ||
            span->token_count != width ||
            span->flags != (LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT |
                            LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE) ||
            span->media ||
            !iree_any_bit_set(prior->flags,
                              LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT) ||
            (output_limits[first] && limit > output_limits[first])) {
          return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                  "invalid speculative continuation span %zu",
                                  i);
        }
        // Device continuation requires at least two outputs after the first
        // result. Its largest advancing prefix is therefore limit - 2.
        const iree_host_size_t extent =
            output_limits[first] ? iree_min(2 * width, limit + width - 2)
                                 : prior->token_count + width;
        extents[first] = (uint32_t)iree_min(remaining, extent);
        // The first submission may retire alone. If the continuation runs,
        // both submissions spend its total credit.
        grant->output_limit = (uint32_t)iree_max(
            grant->output_limit, iree_min(limit, grant->output_limit + width));
        iree_unaligned_store_le_u32(continued + first * sizeof(uint32_t), 1);
        continued_speculative = true;
      } else {
        if (!span->token_ids || output_limits[first] || prior->flags ||
            iree_any_bit_set(span->flags,
                             LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE)) {
          return iree_make_status(
              IREE_STATUS_INVALID_ARGUMENT,
              "known continuation requires unselected known input");
        }
        if (span->token_count > remaining - prior->token_count) {
          return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                  "continuation span %zu exceeds context", i);
        }
        extents[first] += (uint32_t)span->token_count;
        grant->known_limit += (uint32_t)span->token_count;
        grant->output_limit =
            iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT);
      }
      next_indices[i] = (uint32_t)first;
      resident->planning.next = i;
      next_token_count += span->token_count;
      has_media_input |= span->media != NULL;
    }
  }

  if (verification_stops) {
    for (iree_host_size_t i = 0; i < span_count; ++i) {
      const loom_serve_text_verification_stops_t* stops =
          &verification_stops[i];
      if (!stops->count) {
        continue;
      }
      const bool continues =
          iree_unaligned_load_le_u32(continued + i * sizeof(uint32_t)) != 0;
      if (!output_limits[i] && !continues) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "verification stops require speculative span %zu", i);
      }
      if (output_limits[i]) {
        for (uint32_t j = 0; j < stops->count; ++j) {
          if (spans[i].token_ids[0] == stops->token_ids[j]) {
            return iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "speculative span %zu already has a verification stop", i);
          }
        }
      }
    }
  }

  for (iree_host_size_t i = 0; i < span_count; ++i) {
    const loom_serve_text_state_row_t* row =
        model->rows[spans[i].row_index]->state;
    if (row->reserved_extent &&
        extents[i] > row->reserved_extent - row->position) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "epoch exceeds request completion reservation");
    }
  }
  const int32_t next_span_count =
      continuation ? (int32_t)continuation->span_count : 0;
  loom_serve_text_packet_operands_t first = {.workload = (int32_t)token_count,
                                             .capacity = (int32_t)token_count};
  loom_serve_text_packet_operands_t next = {
      .workload = (int32_t)next_token_count,
      .capacity = (int32_t)next_token_count};
  int32_t continuation_operand = next_span_count;
  if (model->source.v1) {
    IREE_RETURN_IF_ERROR(loom_serve_text_v1_select_packets(
        model->source.v1, (int32_t)token_count, (int32_t)span_count,
        (int32_t)next_token_count, next_span_count, &first, &next));
    continuation_operand = continuation ? 2 : 1;
  }
  loom_serve_text_media_epoch_t media = {0};
  if (has_media_input) {
    IREE_RETURN_IF_ERROR(loom_serve_text_media_epoch_initialize(
        span_count, spans, (iree_host_size_t)first.capacity, next_span_count,
        continuation ? continuation->spans : NULL,
        (iree_host_size_t)next.capacity, model->host_allocator, &media));
  }
  iree_status_t status = iree_ok_status();
  loom_serve_text_write_verification_stops(
      span_count, verification_stops,
      model->control.host.bytes[TEXT_HOST_VERIFICATION_STOPS]);
  iree_host_size_t input_count = loom_serve_text_epoch_plan_write(
      model->state.rows, model->control.host.bytes[TEXT_HOST_PLAN],
      model->control.host.bytes[TEXT_HOST_INPUT], span_count, spans,
      output_limits, NULL, 0, 0);
  if (continuation) {
    input_count = loom_serve_text_epoch_plan_write(
        model->state.rows, model->control.host.bytes[TEXT_HOST_PLAN],
        model->control.host.bytes[TEXT_HOST_INPUT], continuation->span_count,
        continuation->spans, continuation->output_limits, next_indices,
        span_count, input_count);
  }
  loom_serve_text_capture_t* capture = NULL;
  if (encodes) {
    status = loom_serve_text_control_capture(
        &model->control, &model->source, first.workload, span_count,
        iree_hal_buffer_byte_length(model->state.residual),
        model->host_allocator, &capture);
  }
  if (iree_status_is_ok(status) && media.plan) {
    status = loom_runtime_execution_reserve_workspace(
        model->execution, media.device_length,
        LOOM_SERVE_TEXT_MEDIA_PACKET_FEATURE_ALIGNMENT);
  }
  if (iree_status_is_ok(status)) {
    status =
        loom_runtime_residency_try_acquire(model->residency, out_admission);
  }
  if (!iree_status_is_ok(status) ||
      *out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    loom_serve_text_media_epoch_deinitialize(&media);
    loom_serve_text_capture_release(capture);
    return status;
  }
  model->invocation.media = media;
  model->invocation.span_count = span_count;
  model->invocation.flags = (output_limits ? TEXT_EPOCH_FLAG_VERIFY : 0) |
                            (continuation ? TEXT_EPOCH_FLAG_CONTINUATION : 0);
  status =
      loom_serve_text_state_grow(&model->state, span_count, spans, extents);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_publish_state_bindings(model);
  }

  loom_serve_text_media_epoch_t* invocation_media = &model->invocation.media;
  const bool has_media_packet = invocation_media->plan != NULL;
  iree_vm_buffer_t* media_plan =
      has_media_packet ? invocation_media->plan
                       : model->control.host.buffers[TEXT_HOST_INPUT];
  iree_vm_buffer_t* input_packet =
      has_media_packet ? invocation_media->packet_records
                       : model->control.host.buffers[TEXT_HOST_TOKENS];
  iree_vm_variant_t encode_arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types, model->control.host.buffers[TEXT_HOST_PLAN]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_INPUT]),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               media_plan),
      iree_vm_variant_from_i32((int32_t)span_count),
      iree_vm_variant_from_i32(next_span_count),
      iree_vm_variant_from_i32((int32_t)input_count),
      iree_vm_variant_from_i32((int32_t)invocation_media->first_feature_count),
      iree_vm_variant_from_i32((int32_t)invocation_media->next_feature_count),
      iree_vm_variant_from_i32(first.capacity),
      iree_vm_variant_from_i32(next.capacity),
      iree_vm_variant_from_i32(model->source.eos_token),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_METADATA]),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               input_packet),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_VERIFICATION_STOPS]),
  };
  iree_vm_variant_t encode_results[4] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_invoke(
        model, model->control.encode_epoch,
        iree_vm_variant_span_from_ptr(
            encode_arguments, model->source.verification_stop_capacity
                                  ? IREE_ARRAYSIZE(encode_arguments)
                                  : IREE_ARRAYSIZE(encode_arguments) - 1),
        iree_vm_variant_span_from_array(encode_results));
  }
  int32_t output_count = 0;
  if (iree_status_is_ok(status)) {
    status = iree_vm_i32_from_variant(encode_results[0], &output_count);
  }
  iree_vm_buffer_t* transfer_plan = NULL;
  int64_t transfer_offset = 0;
  int64_t transfer_length = 0;
  iree_const_byte_span_t transfer_ranges = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(
        &model->source.vm_types, &encode_results[1], &transfer_plan);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(encode_results[2], &transfer_offset);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(encode_results[3], &transfer_length);
  }
  if (iree_status_is_ok(status) && !transfer_plan) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source epoch transfer plan must not be null");
  }
  if (iree_status_is_ok(status) &&
      ((uint64_t)transfer_offset > IREE_HOST_SIZE_MAX ||
       (uint64_t)transfer_length > IREE_HOST_SIZE_MAX)) {
    status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "source epoch transfer view exceeds host extent");
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(transfer_plan, transfer_offset,
                                     transfer_length, &transfer_ranges);
  }
  iree_hal_buffer_t* dynamic_input = NULL;
  if (iree_status_is_ok(status) && has_media_packet) {
    const iree_hal_pool_reservation_request_t request = {
        .allocation_size = invocation_media->device_length,
        .min_alignment = LOOM_SERVE_TEXT_MEDIA_PACKET_FEATURE_ALIGNMENT,
    };
    status = loom_runtime_execution_alloca(model->execution, 1, &request,
                                           &dynamic_input);
  }
  iree_hal_buffer_t* device_input =
      dynamic_input ? dynamic_input : model->state.epoch.buffers[4];
  uint64_t completion = 0;
  if (iree_status_is_ok(status)) {
    const iree_const_byte_span_t packets[] = {
        iree_const_cast_byte_span(
            model->control.host.bytes[TEXT_HOST_METADATA]),
        iree_const_cast_byte_span(
            has_media_packet ? invocation_media->packet_record_bytes
                             : model->control.host.bytes[TEXT_HOST_TOKENS]),
    };
    iree_hal_buffer_t* targets[] = {model->state.epoch.buffers[1],
                                    device_input};
    status = loom_serve_text_epoch_upload(model->execution, transfer_ranges,
                                          packets, targets);
  }
  iree_vm_buffer_release(transfer_plan);
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(encode_results));
  if (iree_status_is_ok(status) && has_media_packet) {
    status = loom_serve_text_media_epoch_enqueue(
        invocation_media, model->execution, device_input, &completion);
  }
  iree_hal_buffer_t* buffers[] = {
      model->state.residual,
      model->state.epoch.buffers[1],
      model->state.epoch.buffers[2],
      model->state.row_arena,
      device_input,
      model->state.epoch.buffers[5],
      model->state.carry,
      model->state.draft.committed,
      model->state.draft.results,
      model->state.draft.cache,
      model->state.draft.row_table,
      model->state.draft.next_results,
  };
  iree_vm_variant_t arguments[11 + IREE_ARRAYSIZE(buffers)] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_variant_from_i32(first.workload),
      iree_vm_variant_from_i32(proposes),
      iree_vm_variant_from_i32(output_limits != NULL),
      iree_vm_variant_from_i32((int32_t)span_count),
      iree_vm_variant_from_i32(output_count),
      iree_vm_variant_from_i32(continuation_operand),
      iree_vm_variant_from_i32(next.workload),
      iree_vm_variant_from_i32(continued_speculative),
      iree_vm_variant_from_i32((int32_t)invocation_media->first_feature_count),
      iree_vm_variant_from_i32((int32_t)invocation_media->next_feature_count),
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(buffers); ++i) {
    arguments[11 + i] = iree_hal_buffer_variant_from_ptr_borrowed(
        &model->source.types, buffers[i]);
  }
  iree_vm_variant_t results[1] = {0};
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_invoke(model, model->control.epoch_step,
                                    iree_vm_variant_span_from_array(arguments),
                                    iree_vm_variant_span_from_array(results));
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  if (iree_status_is_ok(status) && capture) {
    status = loom_serve_text_capture_submit(capture, model->execution,
                                            model->state.residual);
  }
  if (iree_status_is_ok(status) && dynamic_input) {
    status = loom_runtime_execution_dealloca(model->execution, dynamic_input,
                                             &completion);
  }
  iree_hal_buffer_release(dynamic_input);
  model->logprobs.pending = 0;
  if (iree_status_is_ok(status) && !encodes && !output_limits &&
      !continuation) {
    status = loom_serve_text_logprobs_submit(model, span_count, spans);
  }
  if (iree_status_is_ok(status)) {
    if (out_capture) {
      *out_capture = capture;
      capture = NULL;
    }
    *out_frontier = loom_runtime_execution_frontier(model->execution);
  }
  loom_serve_text_capture_release(capture);
  return status;
}

iree_status_t loom_serve_text_model_try_submit_epoch(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  return loom_serve_text_model_submit_epoch_impl(
      model, span_count, spans, output_limits, NULL, continuation,
      out_admission, out_capture, out_frontier);
}

iree_status_t loom_serve_text_model_submit_epoch(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_serve_text_model_try_submit_epoch(
      model, span_count, spans, output_limits, continuation, &admission,
      out_capture, out_frontier));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_model_try_submit_epoch_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  return loom_serve_text_model_submit_epoch_impl(
      model, span_count, spans, output_limits, verification_stops, continuation,
      out_admission, out_capture, out_frontier);
}

iree_status_t loom_serve_text_model_submit_epoch_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_t** out_capture,
    loom_runtime_execution_frontier_t* out_frontier) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_model_try_submit_epoch_with_verification_stops(
          model, span_count, spans, output_limits, verification_stops,
          continuation, &admission, out_capture, out_frontier));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_model_complete_epoch(
    loom_serve_text_model_t* model, loom_serve_text_result_t* out_results) {
  const loom_serve_text_media_epoch_t* media = &model->invocation.media;
  iree_vm_buffer_t* media_plan =
      media->plan ? media->plan : model->control.host.buffers[TEXT_HOST_INPUT];
  iree_vm_variant_t publish_arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               model->source.control_state),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types, model->control.host.buffers[TEXT_HOST_PLAN]),
      iree_vm_buffer_variant_from_ptr_borrowed(&model->source.vm_types,
                                               media_plan),
      iree_vm_variant_from_i32((int32_t)model->invocation.span_count),
      iree_vm_variant_from_i32((int32_t)media->first_feature_count),
      iree_vm_variant_from_i32((int32_t)media->next_feature_count),
      iree_vm_variant_from_i32(
          iree_any_bit_set(model->invocation.flags, TEXT_EPOCH_FLAG_VERIFY)),
      iree_vm_variant_from_i32(iree_any_bit_set(model->invocation.flags,
                                                TEXT_EPOCH_FLAG_CONTINUATION)),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_CONTINUATIONS]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_OUTPUTS]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_RESULTS]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_NEXT_RESULTS]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_PROGRESS]),
      iree_vm_buffer_variant_from_ptr_borrowed(
          &model->source.vm_types,
          model->control.host.buffers[TEXT_HOST_PROPOSAL_COUNTS]),
  };
  IREE_RETURN_IF_ERROR(loom_serve_text_invoke(
      model, model->control.publish_epoch,
      iree_vm_variant_span_from_ptr(publish_arguments,
                                    model->control.publish_argument_count),
      iree_vm_variant_span_empty()));
  const uint8_t* records = model->control.host.bytes[TEXT_HOST_PROGRESS].data;
  IREE_RETURN_IF_ERROR(loom_serve_text_epoch_plan_validate_progress(
      model->invocation.span_count, model->invocation.grants,
      model->invocation.extents, records));
  for (iree_host_size_t i = 0; i < model->invocation.span_count; ++i) {
    const uint8_t* record =
        records + i * TEXT_PROGRESS_FIELD_COUNT * sizeof(int32_t);
    loom_serve_text_result_t result;
    uint32_t source_position = 0;
    loom_serve_text_epoch_plan_read_progress(record, &result, &source_position);
    result.has_logprob = false;
    result.top_count = 0;
    loom_serve_text_row_t* ks_row =
        model->rows[model->invocation.grants[i].row_index];
    const bool ks_exported =
        i < 64 && (model->logprobs.pending & (1ull << i));
    if (out_results && ks_row->think.phase && result.output_count >= 1) {
      loom_serve_text_think_apply(model, ks_row, &result);
    }
    if (out_results && ks_row->loop.on && result.output_count >= 1) {
      loom_serve_text_loop_apply(
          model, ks_row,
          ks_exported ? model->logprobs.rows + i * model->logprobs.row_floats
                      : NULL,
          &result);
    }
    if (out_results && ks_row->ks.phase && result.output_count >= 1) {
      loom_serve_text_ks_apply(
          model, ks_row,
          ks_exported ? model->logprobs.rows + i * model->logprobs.row_floats
                      : NULL,
          &result);
    }
    if (out_results && ks_exported && ks_row->logprobs &&
        result.output_count >= 1) {
      loom_serve_text_logprobs_complete(model, i, ks_row->logprobs, &result);
    }
    result.proposal_count =
        model->control.publish_argument_count ==
                IREE_ARRAYSIZE(publish_arguments)
            ? iree_unaligned_load_le_u32(
                  model->control.host.bytes[TEXT_HOST_PROPOSAL_COUNTS].data +
                  i * sizeof(uint32_t))
            : (result.verification_count ? UINT32_MAX : 0);
    if (out_results) {
      out_results[i] = result;
    }
    loom_serve_text_row_t* row =
        model->rows[model->invocation.grants[i].row_index];
    row->state->position += result.consumed_count;
    row->state->source_position = source_position;
    loom_serve_text_state_row_trim(row->state);
    row->has_prediction = result.output_count != 0;
    if (row->has_prediction) {
      row->transfer.token = result.tokens[result.output_count - 1];
      row->transfer.progress[0] = (int32_t)result.output_count;
      row->transfer.progress[7] =
          row->transfer.token == model->source.eos_token;
    }
  }
  model->invocation.span_count = 0;
  model->logprobs.pending = 0;
  loom_serve_text_media_epoch_deinitialize(&model->invocation.media);
  loom_runtime_residency_release(model->residency);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_epoch(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_result_t* out_results) {
  loom_runtime_execution_frontier_t frontier;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_model_submit_epoch_with_verification_stops(
          model, span_count, spans, output_limits, verification_stops,
          continuation, NULL, &frontier));
  IREE_RETURN_IF_ERROR(loom_runtime_execution_drain(model->execution));
  return loom_serve_text_model_complete_epoch(model, out_results);
}

iree_status_t loom_serve_text_model_epoch(loom_serve_text_model_t* model,
                                          iree_host_size_t span_count,
                                          const loom_serve_text_span_t* spans) {
  return loom_serve_text_epoch(model, span_count, spans, NULL, NULL, NULL,
                               NULL);
}

iree_status_t loom_serve_text_model_verify(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_result_t* out_results) {
  if (!iree_any_bit_set(model->state.flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "draft artifacts were not loaded");
  }
  return loom_serve_text_epoch(model, span_count, spans, output_limits, NULL,
                               continuation, out_results);
}

iree_status_t loom_serve_text_model_verify_with_verification_stops(
    loom_serve_text_model_t* model, iree_host_size_t span_count,
    const loom_serve_text_span_t* spans, const uint32_t* output_limits,
    const loom_serve_text_verification_stops_t* verification_stops,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_result_t* out_results) {
  if (!iree_any_bit_set(model->state.flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "draft artifacts were not loaded");
  }
  return loom_serve_text_epoch(model, span_count, spans, output_limits,
                               verification_stops, continuation, out_results);
}

iree_status_t loom_serve_text_row_try_submit_prefill(
    loom_serve_text_row_t* row, iree_host_size_t count,
    const int32_t* token_ids, loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_text_model_t* model = row->model;
  if (!count || count > model->source.prefill_capacity ||
      count > model->context_capacity - row->state->position ||
      (row->state->reserved_extent &&
       count > row->state->reserved_extent - row->state->position)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "prefill exceeds stage, context or reservation");
  }
  const iree_time_t start_time = iree_time_now();
  if (iree_any_bit_set(model->state.flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT) ||
      model->state.cache.capacity) {
    const loom_serve_text_span_t span = {
        row->state->index,
        count,
        token_ids,
        LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
    };
    iree_status_t status = loom_serve_text_model_try_submit_epoch(
        model, 1, &span, NULL, NULL, out_admission, NULL, out_frontier);
    if (iree_status_is_ok(status) &&
        *out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
      row->step.kind = TEXT_STEP_PREFILL;
      row->step.token_count = count;
      row->step.start_time = start_time;
    }
    return status;
  }
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_try_acquire(model->residency, out_admission));
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_ok_status();
  }
  row->step.kind = TEXT_STEP_PREFILL;
  row->step.token_count = count;
  row->step.start_time = start_time;
  IREE_RETURN_IF_ERROR(loom_serve_text_state_row_activate(row->state));
  uint8_t* input = model->control.host.bytes[TEXT_HOST_INPUT].data;
  const iree_host_size_t input_length =
      iree_hal_buffer_byte_length(row->state->buffers[TEXT_TOKENS]);
  memset(input, 0, input_length);
  memcpy(input, token_ids, count * sizeof(int32_t));
  row->transfer.control[0] = (int32_t)count;
  row->transfer.control[1] = (int32_t)row->state->position;
  row->transfer.control[2] = model->source.eos_token;
  const iree_hal_transfer_region_t uploads_region_0 = {
      .row_length = sizeof(row->transfer.control),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_region_t uploads_region_1 = {
      .row_length = input_length,
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t uploads[] = {
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
       .upload = {.source = row->transfer.control,
                  .target_buffer = row->state->buffers[TEXT_CONTROL],
                  .region = &uploads_region_0}},
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
       .upload = {.source = input,
                  .target_buffer = row->state->buffers[TEXT_TOKENS],
                  .region = &uploads_region_1}},
  };
  uint64_t completion = 0;
  iree_status_t status = loom_runtime_execution_transfer(
      model->execution, IREE_ARRAYSIZE(uploads), uploads, &completion);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_submit_step(row, 1, out_frontier);
  }
  return status;
}

iree_status_t loom_serve_text_row_submit_prefill(
    loom_serve_text_row_t* row, iree_host_size_t count,
    const int32_t* token_ids, loom_runtime_execution_frontier_t* out_frontier) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_serve_text_row_try_submit_prefill(
      row, count, token_ids, &admission, out_frontier));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_row_try_submit_decode(
    loom_serve_text_row_t* row,
    loom_runtime_residency_admission_t* out_admission,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_admission = LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  if (!row->has_prediction) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "decode requires a selected prediction");
  }
  if (row->state->position == row->model->context_capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "text context is full");
  }
  if (row->state->reserved_extent &&
      row->state->position == row->state->reserved_extent) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "decode exceeds request completion reservation");
  }
  const iree_time_t start_time = iree_time_now();
  if (iree_any_bit_set(row->model->state.flags,
                       LOOM_SERVE_TEXT_STATE_FLAG_DRAFT) ||
      row->model->state.cache.capacity) {
    const int32_t token = row->transfer.token;
    const loom_serve_text_span_t span = {
        row->state->index,
        1,
        &token,
        LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
    };
    iree_status_t status = loom_serve_text_model_try_submit_epoch(
        row->model, 1, &span, NULL, NULL, out_admission, NULL, out_frontier);
    if (iree_status_is_ok(status) &&
        *out_admission == LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
      row->step.kind = TEXT_STEP_DECODE;
      row->step.token_count = 1;
      row->step.start_time = start_time;
    }
    return status;
  }
  IREE_RETURN_IF_ERROR(
      loom_runtime_residency_try_acquire(row->model->residency, out_admission));
  if (*out_admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_ok_status();
  }
  row->step.kind = TEXT_STEP_DECODE;
  row->step.token_count = 1;
  row->step.start_time = start_time;
  // The host row owns the input position and prediction regardless of which
  // schedule produced it. The isolated decode command consumes that snapshot.
  row->transfer.control[0] = (int32_t)row->state->position;
  row->transfer.control[1] = row->transfer.progress[0];
  row->transfer.control[2] = row->model->source.eos_token;
  const iree_hal_transfer_region_t uploads_region_0 = {
      .row_length = sizeof(row->transfer.control),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_region_t uploads_region_1 = {
      .row_length = sizeof(int32_t),
      .row_count = 1,
      .slice_count = 1,
  };
  const iree_hal_transfer_operation_t uploads[] = {
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
       .upload = {.source = row->transfer.control,
                  .target_buffer = row->state->buffers[TEXT_CONTROL],
                  .region = &uploads_region_0}},
      {.type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
       .upload = {.source = &row->transfer.token,
                  .target_buffer = row->state->buffers[TEXT_TOKENS],
                  .region = &uploads_region_1}},
  };
  uint64_t completion = 0;
  iree_status_t status = loom_runtime_execution_transfer(
      row->model->execution, IREE_ARRAYSIZE(uploads), uploads, &completion);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_submit_step(row, 0, out_frontier);
  }
  return status;
}

iree_status_t loom_serve_text_row_submit_decode(
    loom_serve_text_row_t* row,
    loom_runtime_execution_frontier_t* out_frontier) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_row_try_submit_decode(row, &admission, out_frontier));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_row_complete_step(loom_serve_text_row_t* row) {
  loom_serve_text_model_t* model = row->model;
  if (iree_any_bit_set(model->state.flags, LOOM_SERVE_TEXT_STATE_FLAG_DRAFT) ||
      model->state.cache.capacity) {
    IREE_RETURN_IF_ERROR(loom_serve_text_model_complete_epoch(model, NULL));
  } else {
    row->state->position += row->step.token_count;
    row->state->source_position = row->step.source_position;
    row->has_prediction = true;
    loom_runtime_residency_release(model->residency);
  }
  const iree_duration_t duration = iree_time_now() - row->step.start_time;
  if (row->step.kind == TEXT_STEP_PREFILL) {
    row->metrics.prefill_tokens += row->step.token_count;
    ++row->metrics.prefill_steps;
    row->metrics.prefill_duration += duration;
  } else {
    ++row->metrics.decode_steps;
    row->metrics.decode_duration += duration;
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_row_prefill(loom_serve_text_row_t* row,
                                          iree_host_size_t count,
                                          const int32_t* token_ids) {
  loom_runtime_execution_frontier_t frontier;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_row_submit_prefill(row, count, token_ids, &frontier));
  IREE_RETURN_IF_ERROR(loom_runtime_execution_drain(row->model->execution));
  return loom_serve_text_row_complete_step(row);
}

iree_status_t loom_serve_text_row_decode(loom_serve_text_row_t* row) {
  loom_runtime_execution_frontier_t frontier;
  IREE_RETURN_IF_ERROR(loom_serve_text_row_submit_decode(row, &frontier));
  IREE_RETURN_IF_ERROR(loom_runtime_execution_drain(row->model->execution));
  return loom_serve_text_row_complete_step(row);
}

//===----------------------------------------------------------------------===//
// KS adapter hot-swap (ks-loom server/hotswap.patch)
//===----------------------------------------------------------------------===//

#include <inttypes.h>

#include "loom/runtime/command/program.h"

// One LoRA tensor's slot region in a fixed parameter root.
typedef struct loom_serve_text_adapter_region_t {
  iree_hal_buffer_t* buffer;
  iree_device_size_t offset;  // root-relative offset of slot 0
  iree_device_size_t length;  // all slots
  iree_string_view_t key;
  iree_hal_buffer_t* allocation;  // dedupe identity
  iree_device_size_t absolute;
} loom_serve_text_adapter_region_t;

// f16 <-> double in integer arithmetic plus normal-range doubles only: the
// server's float environment flushes denormals (FTZ/DAZ), and trained LoRA B
// tensors are full of f16 subnormals. Rounding is to nearest even.
static double loom_serve_text_adapter_h2d(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  double v = e == 0    ? ldexp((double)m, -24)
             : e == 31 ? (m ? NAN : INFINITY)
                       : ldexp((double)(1024 + m), e - 25);
  return (h & 0x8000) ? -v : v;
}

static uint16_t loom_serve_text_adapter_d2h(double x) {
  const uint16_t sign = signbit(x) ? 0x8000 : 0;
  x = fabs(x);
  if (isnan(x)) return sign | 0x7e00;
  if (x == 0) return sign;
  if (x < ldexp(1.0, -14)) {  // subnormal: units of 2^-24
    const double n = nearbyint(ldexp(x, 24));
    return sign | (uint16_t)n;  // n == 1024 is the smallest normal
  }
  int e2 = 0;
  frexp(x, &e2);  // x = f * 2^e2, f in [0.5, 1)
  int e = e2 - 1;  // x in [2^e, 2^(e+1))
  double n = nearbyint(ldexp(x, 10 - e));  // [1024, 2048]
  if (n == 2048) n = 1024, ++e;
  if (e > 15) return sign | 0x7c00;
  return sign | (uint16_t)(((e + 15) << 10) | ((int)n - 1024));
}

static bool loom_serve_text_adapter_key_kind(iree_string_view_t key,
                                             bool* out_is_b) {
  *out_is_b = iree_string_view_ends_with(key, IREE_SV(".lora_b"));
  return *out_is_b || iree_string_view_ends_with(key, IREE_SV(".lora_a"));
}

// Writes |adapter| into pool slot |slot| of every LoRA tensor the stage
// programs bind ("<tensor>.lora_a" [slots][R][in], ".lora_b" [slots][out][R],
// f16). Smaller ranks and missing targets are zero-padded (exact no-ops); the
// scale alpha/rank is folded into lora_b (bit-exact for power-of-two scales,
// otherwise one f16 rounding). The upload is ordered on the model's work
// timeline after all accepted epochs and before every later one, and this
// call waits for it, so the slot must not be referenced by any request.
iree_status_t loom_serve_text_model_adapter_write(
    loom_serve_text_model_t* model, uint32_t slot, uint32_t slot_count,
    loom_serve_text_adapter_t* adapter, iree_host_size_t* out_bytes,
    iree_host_size_t* out_regions) {
  *out_bytes = 0;
  *out_regions = 0;
  iree_allocator_t allocator = model->host_allocator;
  iree_host_size_t capacity = 0;
  for (iree_host_size_t i = 0; i < model->stage_count; ++i) {
    if (model->stages[i].program && model->stages[i].fixed_buffers) {
      capacity += model->stages[i].program->parameters.count;
    }
  }
  loom_serve_text_adapter_region_t* regions = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      allocator, iree_max(capacity, 1), sizeof(*regions), (void**)&regions));
  iree_host_size_t count = 0;
  for (iree_host_size_t i = 0; i < model->stage_count; ++i) {
    const loom_serve_text_stage_t* stage = &model->stages[i];
    if (!stage->program || !stage->fixed_buffers) continue;
    for (uint32_t p = 0; p < stage->program->parameters.count; ++p) {
      const loom_cmd_program_parameter_t parameter =
          loom_cmd_program_parameter_at(stage->program, p);
      bool is_b = false;
      if (!loom_serve_text_adapter_key_kind(parameter.key, &is_b) ||
          parameter.fixed_buffer_index >= stage->fixed_buffer_count) {
        continue;
      }
      iree_hal_buffer_t* buffer =
          stage->fixed_buffers[parameter.fixed_buffer_index];
      if (!buffer) continue;
      iree_hal_buffer_t* allocation = iree_hal_buffer_allocated_buffer(buffer);
      const iree_device_size_t absolute =
          iree_hal_buffer_byte_offset(buffer) + parameter.byte_offset;
      bool seen = false;
      for (iree_host_size_t j = 0; j < count && !seen; ++j) {
        seen = regions[j].allocation == allocation &&
               regions[j].absolute == absolute;
      }
      if (seen) continue;
      regions[count++] = (loom_serve_text_adapter_region_t){
          .buffer = buffer,
          .offset = parameter.byte_offset,
          .length = parameter.byte_length,
          .key = parameter.key,
          .allocation = allocation,
          .absolute = absolute};
    }
  }
  iree_status_t status = iree_ok_status();
  if (!count) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "this package binds no LoRA tensors");
  }
  iree_host_size_t total = 0;
  for (iree_host_size_t j = 0; j < count && iree_status_is_ok(status); ++j) {
    if (regions[j].length % slot_count || slot >= slot_count) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "LoRA tensor %.*s (%" PRIu64 " B) does not split into %u slots",
          (int)regions[j].key.size, regions[j].key.data,
          (uint64_t)regions[j].length, slot_count);
    }
    total += regions[j].length / slot_count;
  }
  uint8_t* staging = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, iree_max(total, 1),
                                   (void**)&staging);
  }
  for (iree_host_size_t i = 0; i < adapter->tensor_count; ++i) {
    adapter->tensors[i].used = false;
  }
  // Fill the staging copy of slot |slot| for every region.
  iree_host_size_t at = 0;
  for (iree_host_size_t j = 0; j < count && iree_status_is_ok(status); ++j) {
    const iree_host_size_t slot_bytes = regions[j].length / slot_count;
    uint8_t* dst = staging + at;
    at += slot_bytes;
    memset(dst, 0, slot_bytes);
    bool is_b = false;
    loom_serve_text_adapter_key_kind(regions[j].key, &is_b);
    loom_serve_text_adapter_tensor_t* t =
        loom_serve_text_adapter_find(adapter, regions[j].key);
    if (!t) continue;  // target not in this adapter: zero (no-op)
    t->used = true;
    // lora_a: [r][in] -> [R][in]; lora_b: [out][r] -> [out][R].
    const uint64_t r = is_b ? t->shape[1] : t->shape[0];
    const uint64_t other = is_b ? t->shape[0] : t->shape[1];
    const uint64_t package_rank = other ? slot_bytes / (2 * other) : 0;
    if (r != adapter->rank || !other || package_rank * 2 * other != slot_bytes ||
        r > package_rank) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "tensor %.*s [%" PRIu64 ", %" PRIu64
          "] does not fit the package slot (rank %" PRIu64
          ", adapter rank %u)",
          (int)t->name.size, t->name.data, t->shape[0], t->shape[1],
          package_rank, adapter->rank);
      break;
    }
    if (!is_b) {
      memcpy(dst, t->data, r * other * 2);
      continue;
    }
    const bool unit = adapter->scale == 1.0f;
    for (uint64_t o = 0; o < other; ++o) {
      for (uint64_t k = 0; k < r; ++k) {
        uint16_t v;
        memcpy(&v, t->data + (o * r + k) * 2, 2);
        if (!unit) {
          v = loom_serve_text_adapter_d2h(loom_serve_text_adapter_h2d(v) *
                                          (double)adapter->scale);
        }
        memcpy(dst + (o * package_rank + k) * 2, &v, 2);
      }
    }
  }
  for (iree_host_size_t i = 0;
       i < adapter->tensor_count && iree_status_is_ok(status); ++i) {
    if (!adapter->tensors[i].used) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "adapter tensor %.*s has no LoRA slot in this package",
          (int)adapter->tensors[i].name.size, adapter->tensors[i].name.data);
    }
  }
  // Pin the parameter working set first. The first pin enqueues parameter
  // activation (checkpoint reads into the weight roots) on this timeline; an
  // upload accepted before it would be overwritten by the package's slot
  // files. The pin orders the upload after activation; it is released once
  // the upload and readback have retired.
  bool pinned = false;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_residency_acquire(model->residency);
    pinned = iree_status_is_ok(status);
  }
  // Upload in batches on the work timeline, then wait for the last one.
  iree_hal_transfer_operation_t operations[64];
  iree_hal_transfer_region_t operation_regions[IREE_ARRAYSIZE(operations)];
  iree_host_size_t operation_count = 0;
  uint64_t completion = 0;
  bool submitted = false;
  at = 0;
  for (iree_host_size_t j = 0; j < count && iree_status_is_ok(status); ++j) {
    const iree_host_size_t slot_bytes = regions[j].length / slot_count;
    operation_regions[operation_count] = (iree_hal_transfer_region_t){
        .row_length = slot_bytes, .row_count = 1, .slice_count = 1};
    operations[operation_count] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD,
        .upload = {.source = staging + at,
                   .target_buffer = regions[j].buffer,
                   .target_offset = regions[j].offset + slot * slot_bytes,
                   .region = &operation_regions[operation_count]}};
    at += slot_bytes;
    if (++operation_count == IREE_ARRAYSIZE(operations) || j + 1 == count) {
      status = loom_runtime_execution_transfer(
          model->execution, operation_count, operations, &completion);
      submitted |= iree_status_is_ok(status);
      operation_count = 0;
    }
  }
  if (submitted) {
    // Even after a failed later batch, keep staging alive until the accepted
    // uploads retire.
    status = iree_status_join(
        status, loom_runtime_execution_wait(model->execution, completion));
  }
  // Read every region back and compare: a load is reported only when the
  // device holds exactly the staged bytes.
  uint8_t* check = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, iree_max(total, 1),
                                   (void**)&check);
  }
  submitted = false;
  at = 0;
  for (iree_host_size_t j = 0; j < count && iree_status_is_ok(status); ++j) {
    const iree_host_size_t slot_bytes = regions[j].length / slot_count;
    operation_regions[operation_count] = (iree_hal_transfer_region_t){
        .row_length = slot_bytes, .row_count = 1, .slice_count = 1};
    operations[operation_count] = (iree_hal_transfer_operation_t){
        .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
        .download = {.source_buffer = regions[j].buffer,
                     .source_offset = regions[j].offset + slot * slot_bytes,
                     .target = check + at,
                     .region = &operation_regions[operation_count]}};
    at += slot_bytes;
    if (++operation_count == IREE_ARRAYSIZE(operations) || j + 1 == count) {
      status = loom_runtime_execution_transfer(
          model->execution, operation_count, operations, &completion);
      submitted |= iree_status_is_ok(status);
      operation_count = 0;
    }
  }
  if (submitted) {
    status = iree_status_join(
        status, loom_runtime_execution_wait(model->execution, completion));
  }
  at = 0;
  for (iree_host_size_t j = 0; j < count && iree_status_is_ok(status); ++j) {
    const iree_host_size_t slot_bytes = regions[j].length / slot_count;
    if (memcmp(check + at, staging + at, slot_bytes) != 0) {
      iree_host_size_t first = 0;
      while (first < slot_bytes && check[at + first] == staging[at + first]) {
        ++first;
      }
      status = iree_make_status(
          IREE_STATUS_DATA_LOSS,
          "adapter upload readback differs: %.*s slot %u at byte %zu of %zu",
          (int)regions[j].key.size, regions[j].key.data, slot, first,
          slot_bytes);
    }
    at += slot_bytes;
  }
  iree_allocator_free(allocator, check);
  if (pinned) loom_runtime_residency_release(model->residency);
  if (iree_status_is_ok(status)) {
    *out_bytes = total;
    *out_regions = count;
  }
  iree_allocator_free(allocator, staging);
  iree_allocator_free(allocator, regions);
  return status;
}
