// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_H_
#define LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_H_

#include "iree/base/api.h"
#include "loom/runtime/storage/snapshot.h"
#include "loom/serve/service/text/model.h"

#ifdef __cplusplus
extern "C" {
#endif

// KS prefix_disk: a persistent tier under the radix prefix cache.
//
// Every captured text endpoint is written through to one file holding its
// exact token frontier and its packed state image (the bytes checkpoint
// suspension would capture: KV pages, recurrent slot, draft carry). Admission
// that finds a deeper stored prefix than the in-memory tree loads it as a cold
// endpoint, which the ordinary reservation path restores. Restored state is
// byte-identical to the captured state, so outputs are unchanged.
//
// Enabled by LOOM_PREFIX_DISK_DIR plus LOOM_PREFIX_DISK_TAG (an identity of
// the model package; files from another tag, binary, service or storage layout
// are never read). LOOM_PREFIX_DISK_MB (default 32768) bounds the directory;
// least recently used files go first. LOOM_PREFIX_DISK_MIN_GAIN (default 256)
// is how many tokens a stored prefix must add over the in-memory match.
//
// All calls except the internal writer run on the serialized service owner.
typedef struct loom_serve_text_prefix_disk_t loom_serve_text_prefix_disk_t;

typedef struct loom_serve_text_prefix_disk_stats_t {
  uint64_t files;
  uint64_t bytes;
  uint64_t stores;
  uint64_t store_skips;
  uint64_t store_drops;
  uint64_t store_failures;
  uint64_t loads;
  uint64_t load_tokens;
  uint64_t load_failures;
  uint64_t evictions;
} loom_serve_text_prefix_disk_stats_t;

// Returns NULL in |out_disk| (and OK) when the tier is not configured. The
// fingerprint names everything the image layout and values depend on besides
// the tag. Scans existing files (headers and tokens only) and removes stale
// directories of the same service with other fingerprints.
iree_status_t loom_serve_text_prefix_disk_create(
    iree_string_view_t service_name, uint64_t layout_fingerprint,
    iree_allocator_t host_allocator, loom_serve_text_prefix_disk_t** out_disk);

// Drains queued writes, then frees. Accepts NULL.
void loom_serve_text_prefix_disk_free(loom_serve_text_prefix_disk_t* disk);

// Least tokens a stored prefix must add over an in-memory match.
iree_host_size_t loom_serve_text_prefix_disk_min_gain(
    const loom_serve_text_prefix_disk_t* disk);

// Whether this exact (adapter, tokens) frontier is stored or queued.
bool loom_serve_text_prefix_disk_contains(loom_serve_text_prefix_disk_t* disk,
                                          uint64_t adapter,
                                          iree_host_size_t count,
                                          const int32_t* tokens);

// Queues an endpoint image for writing. Takes one |snapshot| reference whose
// payload must already be complete. Copies the tokens. Never blocks on I/O.
void loom_serve_text_prefix_disk_store(
    loom_serve_text_prefix_disk_t* disk, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_checkpoint_facts_t* facts,
    loom_runtime_snapshot_t* snapshot);

// A stored frontier selected by find; valid until the next prefix_disk call.
typedef struct loom_serve_text_prefix_disk_match_t {
  uint64_t id;
  iree_host_size_t count;
  loom_serve_text_checkpoint_facts_t facts;
  uint64_t payload_bytes;
} loom_serve_text_prefix_disk_match_t;

// Longest stored strict prefix of |tokens| (count < |count|) for |adapter| that
// is deeper than |min_count|. False when none.
bool loom_serve_text_prefix_disk_find(loom_serve_text_prefix_disk_t* disk,
                                      uint64_t adapter, iree_host_size_t count,
                                      const int32_t* tokens,
                                      iree_host_size_t min_count,
                                      loom_serve_text_prefix_disk_match_t* out);

// Reads a match's image into a new snapshot after checking that its length is
// |expected_bytes| and its contents hash. A bad file is deleted and reported as
// a miss (NULL snapshot, OK status); only allocation failure is an error.
iree_status_t loom_serve_text_prefix_disk_load(
    loom_serve_text_prefix_disk_t* disk,
    const loom_serve_text_prefix_disk_match_t* match,
    iree_host_size_t expected_bytes, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot);

void loom_serve_text_prefix_disk_query_stats(
    loom_serve_text_prefix_disk_t* disk,
    loom_serve_text_prefix_disk_stats_t* out_stats);

// FNV-1a 64 helpers for fingerprints.
uint64_t loom_serve_text_prefix_disk_hash(uint64_t hash, const void* data,
                                          iree_host_size_t length);
#define LOOM_SERVE_TEXT_PREFIX_DISK_HASH_SEED UINT64_C(1469598103934665603)

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_PREFIX_DISK_H_
