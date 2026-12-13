// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_MODEL_INSTANCE_H_
#define LOOM_SERVE_SERVICE_TEXT_MODEL_INSTANCE_H_

#include "loom/serve/service/text/control.h"
#include "loom/serve/service/text/media_epoch.h"
#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/source.h"
#include "loom/serve/service/text/stages.h"
#include "loom/serve/service/text/state.h"

enum loom_serve_text_epoch_flag_bits_e {
  TEXT_EPOCH_FLAG_VERIFY = 1u << 0,
  TEXT_EPOCH_FLAG_CONTINUATION = 1u << 1,
};
typedef uint32_t loom_serve_text_epoch_flags_t;

typedef enum loom_serve_text_step_kind_e {
  TEXT_STEP_PREFILL,
  TEXT_STEP_DECODE,
} loom_serve_text_step_kind_t;

// Model-owned execution and row storage shared by bootstrap, invocation, and
// continuation ownership. Services borrow opaque model/row handles, not these
// representations; all mutation is serialized by the owning model service.
struct loom_serve_text_model_t {
  // Host allocation policy used for all owned resources.
  iree_allocator_t host_allocator;
  // Source-owned metadata and bytecode, independent of native model bindings.
  loom_serve_text_source_t source;
  // Model-local diagnostics and work evidence from VM and native compilation.
  loom_runtime_compilation_report_t compilation;
  // Borrowed shared owner outliving every model resource and host I/O payload.
  loom_runtime_device_t* device_owner;
  // Borrowed storage and residency owner, independent of execution placement.
  loom_runtime_pool_t* pool;
  // Native execution device borrowed from device_owner.
  iree_hal_device_t* device;
  // Semaphore namespace borrowed from device_owner.
  iree_hal_device_group_t* group;
  // Borrowed exact dispatch queue, retained by execution.
  iree_hal_queue_t* dispatch;
  // Borrowed exact transfer queue, retained by execution.
  iree_hal_queue_t* transfer;
  // Owned model stage/input timeline with independently retired feedback.
  loom_runtime_execution_t* execution;
  // Cold recording policy for every reusable stage in this residency.
  iree_hal_command_buffer_mode_t command_mode;
  // Load-owned source index and compiler, released after preparation retires.
  loom_runtime_jit_t* jit;
  // Checkpoint domains owning stable parameter reservations across all stages.
  loom_serve_text_parameters_t parameters;
  // Owned physical parameter group, outliving borrowing invocation residencies.
  loom_runtime_residency_group_t* parameter_group;
  // Atomic invocation working set and independent admission interest.
  loom_runtime_residency_t* residency;
  // Independent demanded parameter I/O, retained across service publication.
  loom_serve_text_warmup_t* warmup;
  // Source-declared command programs, owned in declaration order.
  loom_serve_text_stage_t* stages;
  // Number of allocated stages, including partially initialized cold entries.
  iree_host_size_t stage_count;
  // Original native bindings borrowing stages, retained for explicit restore.
  loom_runtime_stage_t* stage_bindings;
  // Original command private peak, retained for explicit variant restoration.
  uint64_t stage_workspace_bytes;
  // Maximum input positions admitted in one device epoch.
  iree_host_size_t token_capacity;
  // Maximum distinct rows admitted in one device epoch.
  iree_host_size_t span_capacity;
  // Context specialization shared by every compiled stage.
  iree_host_size_t context_capacity;
  // Proposed tokens after each known anchor; zero disables drafting.
  iree_host_size_t draft_depth;
  // Number of published retained-state handles.
  iree_host_size_t row_count;
  // Owned identity directory; handle addresses never depend on this allocation.
  loom_serve_text_row_t** rows;
  // Stable public handles allocated from the shared application block pool.
  iree_arena_allocator_t row_records;
  // Fixed semantic endpoint records paired with the state's checkpoint IDs.
  loom_serve_text_checkpoint_t* checkpoints;
  // Retained device state, mappings and final queue ownership.
  loom_serve_text_state_t state;
  // Shared VM invocation, native roots, and retained host transfer payloads.
  loom_serve_text_control_t control;
  // Publication facts retained independently of the submitting caller's plan.
  // One invocation owns the reusable host buffers and a residency pin until
  // successful completion; terminal failure retains them for destruction.
  struct {
    // Number of first-plan spans, zero after successful completion.
    iree_host_size_t span_count;
    // Publication bounds in caller order. Owns this planning allocation.
    struct loom_serve_text_epoch_grant_t* grants;
    // Maximum state growth reserved for each first-plan owner.
    uint32_t* extents;
    // First-plan ordinals for the compact continuation plan.
    uint32_t* next_indices;
    // Source publication mode selected by the submitted plan.
    loom_serve_text_epoch_flags_t flags;
    // Exact mixed-input host plan and packet records; empty for text-only.
    loom_serve_text_media_epoch_t media;
  } invocation;
  // KS logprobs: host copies of exported logits rows (state allocation 5),
  // downloaded on the feedback branch of epochs whose rows asked for them.
  struct {
    // Lazily allocated slots * row_bytes, owned by host_allocator.
    float* rows;
    iree_host_size_t capacity;
    // Valid floats (tokenizer vocabulary) and floats per row.
    iree_host_size_t vocab;
    iree_host_size_t row_floats;
    // Bit i: span i of the in-flight epoch has a downloaded row.
    uint64_t pending;
  } logprobs;
  // KS structured: compiled grammars (shared by rows, refcounted), the
  // tokenizer's per-token bytes, and resampling scratch. All lazily built on the
  // first grammar request; owned by host memory (ks_grammar.h uses malloc).
  struct {
    struct loom_serve_text_ks_grammar_entry_t** entries;
    iree_host_size_t count;
    iree_host_size_t capacity;
    // ksg_vocab_t arrays.
    int32_t vocab;
    uint8_t* bytes;
    uint32_t* offsets;
    uint8_t* special;
    // ksg_cand_t[vocab] and a zero logits row for spans without an export.
    void* candidates;
    float* zeros;
    int32_t end_message;
  } ks;
  // KS thinking budget: the framing ids it forces, looked up once (-1 when the
  // tokenizer lacks one, which turns the budget off).
  struct {
    bool ready;
    int32_t end_message;
    int32_t message_model;
    int32_t content_text;
    int32_t content_thinking;
  } think_ids;
};

struct loom_serve_text_row_t {
  // Borrowed owning model; all row operations use its single invocation.
  loom_serve_text_model_t* model;
  // Borrowed retained row state, owned by the model-wide state arena.
  loom_serve_text_state_row_t* state;
  // Reusable submission lookup. An ordinal is valid only when the current
  // caller's span at that ordinal names this row; no per-epoch table clear.
  struct {
    // Most recently examined first-plan ordinal.
    iree_host_size_t first;
    // Most recently examined continuation-plan ordinal.
    iree_host_size_t next;
  } planning;
  // Whether the latest completed work selected a token at the current position.
  bool has_prediction;
  // Temporary policy eligibility on a serialized cold retention query.
  bool reclaimable;
  // KS logprobs: 0 off, otherwise the request's top_logprobs + 1.
  uint32_t logprobs;
  // KS structured: per-request grammar progress (phase 0 = no grammar).
  struct {
    // 0 off, 1 waiting for the answer message (thinking on), 2 constrained,
    // 3 answer message closed (only the terminal may follow).
    int phase;
    // DFA state while constrained.
    int state;
    // Previous selected token (detects the answer header while waiting).
    int32_t previous;
    // Borrowed cache entry (holds one reference while the row keeps it).
    struct loom_serve_text_ks_grammar_entry_t* entry;
    float temperature;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint64_t step;
    // Steps constrained and tokens replaced, for the response log line.
    uint32_t steps;
    uint32_t overrides;
    uint32_t unexported;
    // Host time spent checking (every constrained step) and redrawing.
    iree_time_t check_ns;
    iree_time_t redraw_ns;
  } ks;
  // KS thinking budget (server/thinking_budget.patch): 0 off or done, 1 watching
  // (counting tokens inside thinking messages only), 2 forced <|end_message|>,
  // 3 forced <|message_model|> (the next token may be anything but thinking).
  struct {
    int phase;
    int32_t budget;
    int32_t count;
    // Inside a <|content_thinking|> message (until its <|end_message|>).
    bool in_thinking;
  } think;
  // KS loop guard (server/loop_guard.patch): this reply's tokens, an index of
  // their 8-token sequences, and the copy run being watched (see model.c).
  struct {
    bool on;
    int32_t* tokens;
    int32_t count;
    int32_t capacity;
    uint64_t* keys;   // LOOP_TABLE hashed 8-grams (0 = empty)
    int32_t* ends;    // where each one last ended
    int32_t run;      // consecutive tokens that continue an earlier stretch
    int32_t next;     // the token that came next in that earlier stretch
    int32_t cooldown; // tokens left of steering after a loop
    int32_t episodes;
    int32_t steered;
    bool wants;       // export logits for this row's next step
    float temperature;
    float top_p;
    int32_t top_k;
    uint64_t seed;
    uint64_t step;
  } loop;
  // Completed stage counts and end-to-end host durations.
  loom_serve_text_metrics_t metrics;
  // Single-row publication facts, owned until successful complete_step.
  struct {
    // Source command and completed metric category.
    loom_serve_text_step_kind_t kind;
    // Absolute source-owned position to publish after successful readiness.
    uint32_t source_position;
    // Number of consumed inputs published only after readiness.
    iree_host_size_t token_count;
    // Submission start, including activation and feedback retirement.
    iree_time_t start_time;
  } step;
  // Host payloads remain alive until the model drains accepted transfers.
  struct {
    // Active prefill count, absolute base, and EOS ID.
    int32_t control[3];
    // Pending prediction, retained independently of shared input staging.
    int32_t token;
    // Device-generated count at zero and EOS flag at seven.
    int32_t progress[8];
  } transfer;
};

struct loom_serve_text_checkpoint_t {
  // Borrowed model, outliving this handle.
  loom_serve_text_model_t* model;
  // Serialized handle owners; the last release returns the native endpoint.
  iree_host_size_t references;
  // Prepared continuation borrowers; cold restores require exclusive planning.
  iree_host_size_t reservations;
  // Eligible handle references during one cold query; aliases count separately.
  iree_host_size_t reclaimable_references;
  // Endpoint storage owned until the last handle release.
  loom_serve_text_state_checkpoint_t* state;
  // Whether the exact endpoint selected an unconsumed prediction.
  bool has_prediction;
  // Pending token; meaningful only when has_prediction is set.
  int32_t token;
};

#endif  // LOOM_SERVE_SERVICE_TEXT_MODEL_INSTANCE_H_
