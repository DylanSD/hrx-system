// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_

#include "loom/serve/service/text/chat.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// batching/: maximum shared-prefix capture boundaries named for one request.
#define LOOM_SERVE_TEXT_PREFIX_CAPTURES 4

typedef struct loom_serve_text_prefix_node_t loom_serve_text_prefix_node_t;

// An exact consumed-token and complete ordered-media frontier, independent of
// canonical chat histories. The service owner protects a selected record
// through reservation readiness.
typedef struct loom_serve_text_prefix_entry_t {
  // Owned immutable endpoint; NULL denotes an available record.
  loom_serve_text_checkpoint_t* state;
  // Nonzero identity of this slot's current endpoint lifetime.
  uint64_t incarnation;
  // Owned token IDs that produced state, with no selected/unconsumed token.
  int32_t* tokens;
  // Consumed positions and number of IDs in tokens.
  iree_host_size_t count;
  // Exact ordered request media identity contributing to state.
  loom_serve_text_chat_media_identity_t media;
  // Monotonic last successful admission or capture, for cold LRU eviction.
  uint64_t serial;
  // Prepared requests borrowing this immutable record across media work.
  iree_host_size_t pending;
  // batching/: request adapter key (0 = base model), part of the match key.
  uint64_t adapter;
  // batching/: radix node at exactly |count| tokens (text-only entries), or
  // NULL for media entries, which stay in the flat table.
  loom_serve_text_prefix_node_t* node;
  // batching/: protected from every eviction until reset.
  bool pinned;
  // KS conv-cache: a conversation-tail endpoint (just before a continued
  // conversation's prompt end), bounded by the tail byte budget and replaced
  // by the next step's tail on the same path.
  bool tail;
} loom_serve_text_prefix_entry_t;

// batching/: one radix-tree node. The edge holds the tokens from the parent's
// depth to this node's depth; children start with distinct tokens (adapter
// roots, depth 0, are distinguished by |adapter|). Nodes hold no device state;
// an endpoint entry may sit exactly at a node.
struct loom_serve_text_prefix_node_t {
  loom_serve_text_prefix_node_t* parent;
  loom_serve_text_prefix_node_t* child;
  loom_serve_text_prefix_node_t* sibling;
  int32_t* edge;
  iree_host_size_t edge_count;
  iree_host_size_t depth;
  iree_host_size_t children;
  // Endpoint entries strictly below this node.
  iree_host_size_t below;
  loom_serve_text_prefix_entry_t* entry;
  // Last insert or hit through this node (tree pruning LRU).
  uint64_t serial;
  uint64_t adapter;
  // KS conv-cache: an admitted prompt ended exactly here. A later prompt whose
  // path passes through such a node continues that conversation.
  bool terminal;
};

typedef struct loom_serve_text_prefix_cache_t {
  // Allocator owning records and their compact token copies.
  iree_allocator_t host_allocator;
  // Fixed records mutated only by the serialized service owner.
  loom_serve_text_prefix_entry_t* entries;
  // Configured endpoint bound; zero disables lookup and capture.
  iree_host_size_t capacity;
  // Occupied records, including captures awaiting device readiness.
  iree_host_size_t count;
  // Last nonzero cache event identity, shared by incarnation and LRU recency.
  uint64_t serial;
  // batching/: radix tree of every admitted text prompt, one root per adapter
  // key. Branch nodes (two or more children) name shared-prefix capture
  // boundaries; endpoints attach to nodes, so lookup is one tree walk and
  // eviction can prefer leaf endpoints.
  struct {
    // Sentinel whose children are the adapter roots.
    loom_serve_text_prefix_node_t root;
    iree_host_size_t nodes;
    iree_host_size_t tokens;
    // Prune token-only leaves above this many edge tokens.
    iree_host_size_t token_budget;
    // Minimum capture boundary; zero disables branch capture.
    iree_host_size_t minimum;
    iree_host_size_t max_captures;
    // Least tokens a boundary must add over a shallower endpoint/boundary.
    iree_host_size_t gain;
    bool enabled;
  } tree;
  // batching/: pinning of the shared root endpoint(s) per adapter tree.
  struct {
    iree_host_size_t maximum;
    iree_host_size_t fanout;
    iree_host_size_t count;
  } pins;
  // batching/: endpoint memory accounting. Bytes are one recurrent slot per
  // endpoint plus the union of their KV pages; 0 budget = capacity only.
  struct {
    uint64_t budget;
    uint64_t slot_bytes;
    uint64_t page_bytes;
    iree_host_size_t block_size;
    uint64_t used;
    iree_host_size_t unique_pages;
  } memory;
  // KS conv-cache: conversation-tail endpoints. A zero budget disables them.
  struct {
    // Byte bound on tail endpoints: their recurrent slots plus the KV pages
    // no other endpoint holds.
    uint64_t budget;
  } tail;
  // batching/: counters for the trace.
  struct {
    uint64_t lookups;
    uint64_t hits;
    uint64_t hit_tokens;
    uint64_t captures;
    uint64_t evict_capacity;
    uint64_t evict_budget;
    uint64_t evict_pressure;
    uint64_t tail_captures;
    uint64_t evict_tail;
  } stats;
} loom_serve_text_prefix_cache_t;

// Unowned endpoint identity retained by an active request. Cache records have
// stable addresses, while incarnation prevents slot reuse from forming an ABA
// match. The recency serial distinguishes an unchanged request-associated
// frontier from one subsequently admitted by another request.
typedef struct loom_serve_text_prefix_reference_t {
  // Stable cache slot, or NULL when the request has no such endpoint.
  const loom_serve_text_prefix_entry_t* entry;
  // Slot incarnation observed when the reference was formed.
  uint64_t incarnation;
  // Admission/capture recency observed when the reference was formed.
  uint64_t serial;
} loom_serve_text_prefix_reference_t;

// Prefix-cache provenance for one active request. These references own no
// checkpoint and do not protect entries from ordinary eviction.
typedef struct loom_serve_text_prefix_request_t {
  // Exact endpoint restored when this request was admitted, if any.
  loom_serve_text_prefix_reference_t restored;
  // Most recent endpoint captured by this request, if still recognizable.
  loom_serve_text_prefix_reference_t created;
} loom_serve_text_prefix_request_t;

// Allocates host records only. Native checkpoint capacity is reserved by the
// model configuration. Partial initialization supports reset/deinitialize.
iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache);

// Releases normal completed owners. Failed readiness leaves native handles to
// model destruction; host copies can retire after CPU borrowers relinquish.
void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code);
void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache);

// Finds the longest exact strict token prefix with the same complete ordered
// media identity. At least one known input remains so selection runs normally;
// this never synthesizes a selected pending token. Lookup is cold admission
// work and does not change recency on failed retries.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens);

// Records one successful admission using an endpoint, not a lookup attempt.
void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry);

// Captures unowned provenance after the selected entry's admission touch. The
// fixed cache records outlive active requests; release and reuse are detected
// by incarnation rather than prevented by a request-lifetime pin.
void loom_serve_text_prefix_request_initialize(
    const loom_serve_text_prefix_entry_t* restored_entry,
    loom_serve_text_prefix_request_t* out_request);

// Captures a natural intermediate prefill frontier after count reaches the
// stable semantic capture_start. A matching ancestor may extend once count
// reaches extension_start, unless that ancestor already reaches it. Both
// thresholds are independent of the physical epoch that happened to retire.
//
// A full table may advance the exact unchanged frontier created or restored by
// this request; a restored descendant also requires an earlier matching
// checkpoint to remain. A sole restored root is preserved while its late
// branch may replace the oldest unrelated endpoint. Protected, subsequently
// shared, evicted, and reincarnated entries are never replaced based on token
// count alone. The whole-request media key prevents a partial frontier from
// aliasing differently placed media. The row has completed accepted work; its
// active completion reservation survives capture. Capacity denial is ordinary:
// a zero frontier means no submitted pin. Any frontier must retire before
// lookup, eviction or further model mutation. Failure leaves accepted native
// ownership with the outer model.
// batching/: |force| captures this exact frontier (a requested shared-prefix
// boundary) unless an entry with the same count and tokens already exists; it
// may evict the oldest unprotected entry even when an ancestor exists.
// KS conv-cache: |tail| marks a forced capture as a conversation tail: it
// replaces the tail endpoint already on its path and stays within the tail
// byte budget, evicting least recently used tails first.
iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t capture_start, iree_host_size_t extension_start,
    loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry, bool force,
    bool tail, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier);

// KS prefix_disk: inserts a ready endpoint loaded from the disk tier for an
// exact text frontier of |count| tokens (no media) and returns its record, or
// NULL when no record can be freed or the byte budget refuses it. Ownership of
// |state| moves to the cache in both cases (it is released on refusal). The
// new record is the most recently used and is eligible for normal eviction.
loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_adopt(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    loom_serve_text_checkpoint_t* state);

// batching/: inserts a fresh text prompt into the adapter's radix tree and
// writes up to LOOM_SERVE_TEXT_PREFIX_CAPTURES ascending capture boundaries:
// the branch nodes on its path (where other prompts diverge) rounded down to
// the 16-token page, at least the configured minimum, leaving one input
// token, and at least LOOM_PREFIX_MIN_GAIN tokens past |matched| (the reused
// endpoint), any shallower endpoint on the path and the previous boundary. Media prompts are not inserted. Returns the count.
// KS conv-cache: when the prompt continues an earlier prompt (its path passes
// through a node where one ended), the last page boundary before its end is
// added as the final boundary and returned in |out_tail| (else 0), under the
// same minimum and gain rules. The next step of the conversation starts with
// this whole prompt, so it restores there instead of replaying the tail.
iree_host_size_t loom_serve_text_prefix_cache_observe(
    loom_serve_text_prefix_cache_t* cache, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens, iree_host_size_t matched,
    bool has_media, iree_host_size_t* out_captures,
    iree_host_size_t* out_tail);

// batching/: sets the endpoint byte model from the model's storage geometry.
void loom_serve_text_prefix_cache_set_geometry(
    loom_serve_text_prefix_cache_t* cache, uint64_t slot_bytes,
    uint64_t page_bytes, iree_host_size_t block_size);

// Releases one unborrowed endpoint at a successfully retired model boundary.
// The caller schedules physical trim after logical release.
void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry);
bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

// Marks each reference eviction could release for one source retention query.
// The caller clears all model marks after that query, including on failure.
void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_CACHE_H_
