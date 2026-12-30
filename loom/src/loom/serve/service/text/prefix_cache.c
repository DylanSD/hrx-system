// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// batching/: the stock flat endpoint table is kept as the owner of endpoint
// records (and of media endpoints). Text endpoints additionally attach to a
// host radix tree of every admitted prompt, one root per adapter key:
//   - lookup is one walk down the tree (no per-entry memcmp);
//   - branch nodes (two or more children) name capture boundaries, so shared
//     runs (system prompt, then project prompt) get an endpoint each, with no
//     endpoint for per-request tails;
//   - eviction prefers the least recently used leaf endpoint, ancestors carry
//     their descendants' recency, and the shared root endpoint can be pinned;
//   - an optional byte budget counts one recurrent slot per endpoint plus the
//     union of their KV pages (pages are shared by reference between nodes).

#include "loom/serve/service/text/prefix_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/retention.h"

typedef loom_serve_text_prefix_node_t node_t;

static bool loom_serve_text_prefix_trace(void) {
  static int enabled = -1;
  if (enabled < 0) enabled = getenv("LOOM_PREFIX_TRACE") != NULL;
  return enabled != 0;
}

static iree_host_size_t loom_serve_text_prefix_env(const char* name,
                                                   iree_host_size_t value) {
  const char* text = getenv(name);
  return text && text[0] ? (iree_host_size_t)strtoull(text, NULL, 10) : value;
}

//===----------------------------------------------------------------------===//
// Radix tree (host only)
//===----------------------------------------------------------------------===//

static void loom_serve_text_prefix_node_free_children(
    loom_serve_text_prefix_cache_t* cache, node_t* node) {
  node_t* child = node->child;
  while (child) {
    node_t* next = child->sibling;
    loom_serve_text_prefix_node_free_children(cache, child);
    iree_allocator_free(cache->host_allocator, child->edge);
    iree_allocator_free(cache->host_allocator, child);
    child = next;
  }
  node->child = NULL;
  node->children = 0;
}

static void loom_serve_text_prefix_tree_clear(
    loom_serve_text_prefix_cache_t* cache) {
  loom_serve_text_prefix_node_free_children(cache, &cache->tree.root);
  cache->tree.root.below = 0;
  cache->tree.nodes = 0;
  cache->tree.tokens = 0;
}

static iree_status_t loom_serve_text_prefix_node_new(
    loom_serve_text_prefix_cache_t* cache, node_t* parent,
    const int32_t* edge, iree_host_size_t edge_count, uint64_t adapter,
    node_t** out_node) {
  *out_node = NULL;
  node_t* node = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(cache->host_allocator,
                                             sizeof(*node), (void**)&node));
  memset(node, 0, sizeof(*node));
  if (edge_count) {
    iree_status_t status = iree_allocator_clone(
        cache->host_allocator,
        iree_make_const_byte_span(edge, edge_count * sizeof(*edge)),
        (void**)&node->edge);
    if (!iree_status_is_ok(status)) {
      iree_allocator_free(cache->host_allocator, node);
      return status;
    }
  }
  node->edge_count = edge_count;
  node->parent = parent;
  node->depth = parent->depth + edge_count;
  node->adapter = adapter;
  node->serial = cache->serial;
  node->sibling = parent->child;
  parent->child = node;
  ++parent->children;
  ++cache->tree.nodes;
  cache->tree.tokens += edge_count;
  *out_node = node;
  return iree_ok_status();
}

static node_t* loom_serve_text_prefix_adapter_root(
    loom_serve_text_prefix_cache_t* cache, uint64_t adapter) {
  for (node_t* root = cache->tree.root.child; root; root = root->sibling) {
    if (root->adapter == adapter) return root;
  }
  return NULL;
}

static node_t* loom_serve_text_prefix_child(node_t* node, int32_t token) {
  for (node_t* child = node->child; child; child = child->sibling) {
    if (child->edge_count && child->edge[0] == token) return child;
  }
  return NULL;
}

// Splits |node|'s edge after |k| tokens (0 < k < edge_count) and returns the
// new interior node at depth parent->depth + k. Nothing changes on failure.
static iree_status_t loom_serve_text_prefix_split(
    loom_serve_text_prefix_cache_t* cache, node_t* node, iree_host_size_t k,
    node_t** out_middle) {
  node_t* middle = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(cache->host_allocator,
                                             sizeof(*middle), (void**)&middle));
  memset(middle, 0, sizeof(*middle));
  iree_status_t status = iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(node->edge, k * sizeof(*node->edge)),
      (void**)&middle->edge);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, middle);
    return status;
  }
  node_t* parent = node->parent;
  middle->edge_count = k;
  middle->parent = parent;
  middle->depth = parent->depth + k;
  middle->adapter = node->adapter;
  middle->serial = node->serial;
  middle->children = 1;
  middle->child = node;
  middle->below = node->below + (node->entry ? 1 : 0);
  // Replace node with middle in the parent's child list.
  node_t** link = &parent->child;
  while (*link != node) link = &(*link)->sibling;
  *link = middle;
  middle->sibling = node->sibling;
  node->sibling = NULL;
  node->parent = middle;
  memmove(node->edge, node->edge + k,
          (node->edge_count - k) * sizeof(*node->edge));
  node->edge_count -= k;
  ++cache->tree.nodes;
  *out_middle = middle;
  return iree_ok_status();
}

// Returns the node at exactly |count| tokens under the adapter root, creating
// the root, edges and split points it needs. Marks the path as recently used.
static iree_status_t loom_serve_text_prefix_insert(
    loom_serve_text_prefix_cache_t* cache, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens, uint64_t serial,
    node_t** out_node) {
  *out_node = NULL;
  node_t* node = loom_serve_text_prefix_adapter_root(cache, adapter);
  if (!node) {
    IREE_RETURN_IF_ERROR(loom_serve_text_prefix_node_new(
        cache, &cache->tree.root, NULL, 0, adapter, &node));
  }
  node->serial = serial;
  iree_host_size_t position = 0;
  while (position < count) {
    node_t* child = loom_serve_text_prefix_child(node, tokens[position]);
    if (!child) {
      IREE_RETURN_IF_ERROR(loom_serve_text_prefix_node_new(
          cache, node, tokens + position, count - position, adapter, &child));
      child->serial = serial;
      node = child;
      position = count;
      break;
    }
    const iree_host_size_t limit =
        iree_min(child->edge_count, count - position);
    iree_host_size_t matched = 1;
    while (matched < limit &&
           child->edge[matched] == tokens[position + matched]) {
      ++matched;
    }
    if (matched < child->edge_count) {
      IREE_RETURN_IF_ERROR(
          loom_serve_text_prefix_split(cache, child, matched, &child));
    }
    child->serial = serial;
    node = child;
    position += matched;
  }
  *out_node = node;
  return iree_ok_status();
}

// Least recently used token-only leaf (no children, no entry), or NULL.
static node_t* loom_serve_text_prefix_prunable(node_t* node, node_t* best) {
  for (node_t* child = node->child; child; child = child->sibling) {
    if (!child->children) {
      if (!child->entry && (!best || child->serial < best->serial)) {
        best = child;
      }
    } else {
      best = loom_serve_text_prefix_prunable(child, best);
    }
  }
  return best;
}

static void loom_serve_text_prefix_prune(
    loom_serve_text_prefix_cache_t* cache) {
  if (cache->tree.tokens <= cache->tree.token_budget) return;
  const iree_host_size_t target = cache->tree.token_budget / 10 * 9;
  while (cache->tree.tokens > target) {
    node_t* leaf = loom_serve_text_prefix_prunable(&cache->tree.root, NULL);
    if (!leaf) break;
    node_t* parent = leaf->parent;
    node_t** link = &parent->child;
    while (*link != leaf) link = &(*link)->sibling;
    *link = leaf->sibling;
    --parent->children;
    --cache->tree.nodes;
    cache->tree.tokens -= leaf->edge_count;
    iree_allocator_free(cache->host_allocator, leaf->edge);
    iree_allocator_free(cache->host_allocator, leaf);
  }
}

//===----------------------------------------------------------------------===//
// Memory accounting
//===----------------------------------------------------------------------===//

void loom_serve_text_prefix_cache_set_geometry(
    loom_serve_text_prefix_cache_t* cache, uint64_t slot_bytes,
    uint64_t page_bytes, iree_host_size_t block_size) {
  cache->memory.slot_bytes = slot_bytes;
  cache->memory.page_bytes = page_bytes;
  cache->memory.block_size = block_size ? block_size : 16;
}

static const loom_serve_text_state_checkpoint_t*
loom_serve_text_prefix_state(const loom_serve_text_prefix_entry_t* entry) {
  return entry->state ? entry->state->state : NULL;
}

// Recomputes endpoint bytes: one recurrent slot each plus the union of KV
// pages (shared pages are counted once).
static void loom_serve_text_prefix_measure(
    loom_serve_text_prefix_cache_t* cache) {
  uint32_t maximum = 0;
  iree_host_size_t endpoints = 0;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_state_checkpoint_t* state =
        loom_serve_text_prefix_state(&cache->entries[i]);
    if (!cache->entries[i].state) continue;
    ++endpoints;
    for (uint32_t j = 0; state && j < state->block_count; ++j) {
      maximum = iree_max(maximum, state->blocks[j] + 1);
    }
  }
  iree_host_size_t unique = 0;
  uint8_t* seen = NULL;
  if (maximum &&
      iree_status_is_ok(iree_allocator_malloc(
          cache->host_allocator, (maximum + 7) / 8, (void**)&seen))) {
    memset(seen, 0, (maximum + 7) / 8);
    for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
      const loom_serve_text_state_checkpoint_t* state =
          loom_serve_text_prefix_state(&cache->entries[i]);
      for (uint32_t j = 0; state && j < state->block_count; ++j) {
        const uint32_t id = state->blocks[j];
        if (!(seen[id / 8] & (1u << (id % 8)))) {
          seen[id / 8] |= (uint8_t)(1u << (id % 8));
          ++unique;
        }
      }
    }
    iree_allocator_free(cache->host_allocator, seen);
  }
  cache->memory.unique_pages = unique;
  cache->memory.used = endpoints * cache->memory.slot_bytes +
                       unique * cache->memory.page_bytes;
}

static void loom_serve_text_prefix_print_stats(
    loom_serve_text_prefix_cache_t* cache, const char* why) {
  if (!loom_serve_text_prefix_trace()) return;
  loom_serve_text_prefix_measure(cache);
  fprintf(stderr,
          "PTRACE stats why=%s entries=%zu pinned=%zu nodes=%zu "
          "tree_tokens=%zu used_mb=%.1f slots_mb=%.1f kv_pages=%zu "
          "kv_mb=%.1f lookups=%llu hits=%llu hit_tokens=%llu captures=%llu "
          "evict_capacity=%llu evict_budget=%llu evict_pressure=%llu "
          "tail_captures=%llu evict_tail=%llu\n",
          why, (size_t)cache->count, (size_t)cache->pins.count,
          (size_t)cache->tree.nodes, (size_t)cache->tree.tokens,
          cache->memory.used / 1048576.0,
          cache->count * cache->memory.slot_bytes / 1048576.0,
          (size_t)cache->memory.unique_pages,
          cache->memory.unique_pages * cache->memory.page_bytes / 1048576.0,
          (unsigned long long)cache->stats.lookups,
          (unsigned long long)cache->stats.hits,
          (unsigned long long)cache->stats.hit_tokens,
          (unsigned long long)cache->stats.captures,
          (unsigned long long)cache->stats.evict_capacity,
          (unsigned long long)cache->stats.evict_budget,
          (unsigned long long)cache->stats.evict_pressure,
          (unsigned long long)cache->stats.tail_captures,
          (unsigned long long)cache->stats.evict_tail);
}

// KS conv-cache: bytes held by tail endpoints alone: one recurrent slot each
// plus the KV pages that no non-tail endpoint also holds.
static uint64_t loom_serve_text_prefix_tail_used(
    loom_serve_text_prefix_cache_t* cache) {
  uint32_t maximum = 0;
  iree_host_size_t tails = 0;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_state_checkpoint_t* state =
        loom_serve_text_prefix_state(&cache->entries[i]);
    if (!cache->entries[i].state) continue;
    if (cache->entries[i].tail) ++tails;
    for (uint32_t j = 0; state && j < state->block_count; ++j) {
      maximum = iree_max(maximum, state->blocks[j] + 1);
    }
  }
  iree_host_size_t unique = 0;
  uint8_t* seen = NULL;
  if (tails && maximum &&
      iree_status_is_ok(iree_allocator_malloc(
          cache->host_allocator, (maximum + 7) / 8, (void**)&seen))) {
    memset(seen, 0, (maximum + 7) / 8);
    // Pages of non-tail endpoints first, then count what tails add.
    for (int pass = 0; pass < 2; ++pass) {
      for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
        const loom_serve_text_state_checkpoint_t* state =
            loom_serve_text_prefix_state(&cache->entries[i]);
        if (!cache->entries[i].state || cache->entries[i].tail != (pass == 1)) {
          continue;
        }
        for (uint32_t j = 0; state && j < state->block_count; ++j) {
          const uint32_t id = state->blocks[j];
          if (!(seen[id / 8] & (1u << (id % 8)))) {
            seen[id / 8] |= (uint8_t)(1u << (id % 8));
            unique += pass;
          }
        }
      }
    }
    iree_allocator_free(cache->host_allocator, seen);
  }
  return tails * cache->memory.slot_bytes + unique * cache->memory.page_bytes;
}

// KS conv-cache: least recently used tail endpoint that may be released.
static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_oldest_tail(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* oldest = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (!entry->state || !entry->tail || entry->pending || entry->pinned ||
        entry == protected_entry) {
      continue;
    }
    if (!oldest || entry->serial < oldest->serial) oldest = entry;
  }
  return oldest;
}

//===----------------------------------------------------------------------===//
// Endpoint table
//===----------------------------------------------------------------------===//

iree_status_t loom_serve_text_prefix_cache_initialize(
    iree_host_size_t capacity, iree_allocator_t host_allocator,
    loom_serve_text_prefix_cache_t* out_cache) {
  *out_cache = (loom_serve_text_prefix_cache_t){
      .host_allocator = host_allocator, .capacity = capacity};
  if (!capacity) {
    return iree_ok_status();
  }
  // LOOM_PREFIX_SPLIT=0 disables branch capture. LOOM_PREFIX_SPLIT_MIN is the
  // minimum capture boundary (default 256). LOOM_PREFIX_MIN_GAIN (default 256)
  // is the least tokens a boundary must add over a shallower endpoint. LOOM_PREFIX_CAPTURES caps the
  // boundaries per request (default 4). LOOM_PREFIX_TREE_TOKENS bounds the
  // host tree (default 4M tokens). LOOM_PREFIX_PINS (default 1) and
  // LOOM_PREFIX_PIN_FANOUT (default 2) pin the topmost endpoint once that many
  // endpoints sit below it. LOOM_PREFIX_BUDGET_MB (default 0: capacity only)
  // bounds endpoint bytes. KS conv-cache: LOOM_PREFIX_TAIL_MB (default 1024,
  // 0 = off) bounds conversation-tail endpoints.
  const char* split = getenv("LOOM_PREFIX_SPLIT");
  out_cache->tree.enabled = !split || split[0] != '0';
  out_cache->tree.minimum =
      iree_max(16, loom_serve_text_prefix_env("LOOM_PREFIX_SPLIT_MIN", 256));
  out_cache->tree.max_captures = iree_min(
      LOOM_SERVE_TEXT_PREFIX_CAPTURES,
      iree_max(1, loom_serve_text_prefix_env("LOOM_PREFIX_CAPTURES", 4)));
  out_cache->tree.gain =
      iree_max(16, loom_serve_text_prefix_env("LOOM_PREFIX_MIN_GAIN", 256));
  out_cache->tree.token_budget =
      loom_serve_text_prefix_env("LOOM_PREFIX_TREE_TOKENS", 4u << 20);
  out_cache->pins.maximum = loom_serve_text_prefix_env("LOOM_PREFIX_PINS", 1);
  out_cache->pins.fanout =
      iree_max(1, loom_serve_text_prefix_env("LOOM_PREFIX_PIN_FANOUT", 2));
  out_cache->memory.budget =
      (uint64_t)loom_serve_text_prefix_env("LOOM_PREFIX_BUDGET_MB", 0) *
      1048576u;
  out_cache->memory.block_size = 16;
  out_cache->tail.budget =
      (uint64_t)loom_serve_text_prefix_env("LOOM_PREFIX_TAIL_MB", 1024) *
      1048576u;
  return iree_allocator_malloc_array(host_allocator, capacity,
                                     sizeof(*out_cache->entries),
                                     (void**)&out_cache->entries);
}

void loom_serve_text_prefix_cache_reset(loom_serve_text_prefix_cache_t* cache,
                                        iree_status_code_t terminal_code) {
  for (iree_host_size_t i = 0; cache->entries && i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (terminal_code == IREE_STATUS_OK) {
      loom_serve_text_checkpoint_release(entry->state);
    }
    iree_allocator_free(cache->host_allocator, entry->tokens);
    loom_serve_text_chat_media_identity_deinitialize(&entry->media);
    memset(entry, 0, sizeof(*entry));
  }
  cache->count = 0;
  cache->pins.count = 0;
  loom_serve_text_prefix_tree_clear(cache);
}

void loom_serve_text_prefix_cache_deinitialize(
    loom_serve_text_prefix_cache_t* cache) {
  loom_serve_text_prefix_tree_clear(cache);
  iree_allocator_free(cache->host_allocator, cache->entries);
  memset(cache, 0, sizeof(*cache));
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_find(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens) {
  loom_serve_text_prefix_entry_t* selected = NULL;
  if (!cache->capacity) return NULL;
  // Text endpoints: one walk down the adapter's tree. Every node on the walk
  // matches the prompt exactly, so its endpoint needs no token comparison.
  node_t* node = loom_serve_text_prefix_adapter_root(cache, chat->adapter_key);
  iree_host_size_t position = 0;
  while (node) {
    if (node->entry && node->entry->state && node->depth < count &&
        loom_serve_text_chat_media_identity_equal_chat(&node->entry->media,
                                                       chat)) {
      selected = node->entry;
    }
    if (position >= count) break;
    node_t* child = loom_serve_text_prefix_child(node, tokens[position]);
    if (!child || child->depth >= count ||
        memcmp(child->edge, tokens + position,
               child->edge_count * sizeof(*tokens))) {
      break;
    }
    position += child->edge_count;
    node = child;
  }
  // Media (or unattached) endpoints: the stock flat scan.
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry->state && !entry->node && entry->count < count &&
        entry->adapter == chat->adapter_key &&
        (!selected || entry->count > selected->count) &&
        loom_serve_text_chat_media_identity_equal_chat(&entry->media, chat) &&
        !memcmp(entry->tokens, tokens, entry->count * sizeof(*tokens))) {
      selected = entry;
    }
  }
  return selected;
}

static uint64_t loom_serve_text_prefix_cache_next_serial(
    loom_serve_text_prefix_cache_t* cache) {
  ++cache->serial;
  if (!cache->serial) {
    ++cache->serial;
  }
  return cache->serial;
}

void loom_serve_text_prefix_cache_touch(loom_serve_text_prefix_cache_t* cache,
                                        loom_serve_text_prefix_entry_t* entry) {
  const uint64_t serial = loom_serve_text_prefix_cache_next_serial(cache);
  entry->serial = serial;
  ++cache->stats.hits;
  cache->stats.hit_tokens += entry->count;
  // Ancestors carry their most recent descendant's recency, so a shared
  // prefix is never older than the projects that use it.
  for (node_t* node = entry->node; node; node = node->parent) {
    node->serial = serial;
    if (node->entry) node->entry->serial = serial;
  }
}

static void loom_serve_text_prefix_detach(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  if (entry->node) {
    entry->node->entry = NULL;
    for (node_t* node = entry->node->parent; node; node = node->parent) {
      --node->below;
    }
    entry->node = NULL;
  }
  if (entry->pinned) {
    entry->pinned = false;
    --cache->pins.count;
  }
}

static loom_serve_text_prefix_reference_t loom_serve_text_prefix_reference(
    const loom_serve_text_prefix_entry_t* entry) {
  return entry ? (loom_serve_text_prefix_reference_t){
                     .entry = entry,
                     .incarnation = entry->incarnation,
                     .serial = entry->serial,
                 }
               : (loom_serve_text_prefix_reference_t){0};
}

void loom_serve_text_prefix_request_initialize(
    const loom_serve_text_prefix_entry_t* restored_entry,
    loom_serve_text_prefix_request_t* out_request) {
  *out_request = (loom_serve_text_prefix_request_t){
      .restored = loom_serve_text_prefix_reference(restored_entry)};
}

static bool loom_serve_text_prefix_reference_matches(
    const loom_serve_text_prefix_reference_t* reference,
    const loom_serve_text_prefix_entry_t* entry) {
  return reference->entry == entry && entry && entry->state &&
         reference->incarnation == entry->incarnation;
}

static bool loom_serve_text_prefix_reference_unchanged(
    const loom_serve_text_prefix_reference_t* reference,
    const loom_serve_text_prefix_entry_t* entry) {
  return loom_serve_text_prefix_reference_matches(reference, entry) &&
         reference->serial == entry->serial;
}

void loom_serve_text_prefix_cache_release(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  loom_serve_text_prefix_detach(cache, entry);
  loom_serve_text_checkpoint_release(entry->state);
  iree_allocator_free(cache->host_allocator, entry->tokens);
  loom_serve_text_chat_media_identity_deinitialize(&entry->media);
  memset(entry, 0, sizeof(*entry));
  --cache->count;
}

static bool loom_serve_text_prefix_cache_eligible(
    const loom_serve_text_prefix_entry_t* entry,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  return entry->state && !entry->pending && !entry->pinned &&
         entry != protected_entry;
}

void loom_serve_text_prefix_cache_select_reclaimable(
    const loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    const loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      loom_serve_text_retention_add_checkpoint(entry->state);
    }
  }
}

// Least recently used eligible leaf endpoint (no endpoint below it); if every
// eligible endpoint has descendants, the least recently used of those.
static loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_oldest(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry,
    const loom_serve_text_prefix_entry_t* preserved_entry) {
  loom_serve_text_prefix_entry_t* leaf = NULL;
  loom_serve_text_prefix_entry_t* inner = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity; ++i) {
    loom_serve_text_prefix_entry_t* entry = &cache->entries[i];
    if (entry == preserved_entry ||
        !loom_serve_text_prefix_cache_eligible(entry, protected_entry)) {
      continue;
    }
    if (!entry->node || !entry->node->below) {
      if (!leaf || entry->serial < leaf->serial) leaf = entry;
    } else if (!inner || entry->serial < inner->serial) {
      inner = entry;
    }
  }
  return leaf ? leaf : inner;
}

bool loom_serve_text_prefix_cache_evict(
    loom_serve_text_prefix_cache_t* cache,
    const loom_serve_text_prefix_entry_t* protected_entry) {
  loom_serve_text_prefix_entry_t* entry =
      loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
  if (!entry) {
    return false;
  }
  if (loom_serve_text_prefix_trace()) {
    fprintf(stderr, "PTRACE evict pressure count=%zu\n", (size_t)entry->count);
  }
  loom_serve_text_prefix_cache_release(cache, entry);
  ++cache->stats.evict_pressure;
  loom_serve_text_prefix_print_stats(cache, "pressure");
  return true;
}

// Pins the topmost endpoint on |node|'s path once enough endpoints sit below
// it (the shared system prompt of an adapter tree).
static void loom_serve_text_prefix_maybe_pin(
    loom_serve_text_prefix_cache_t* cache, node_t* node) {
  if (cache->pins.count >= cache->pins.maximum) return;
  loom_serve_text_prefix_entry_t* top = NULL;
  for (; node; node = node->parent) {
    if (node->entry) top = node->entry;
  }
  if (top && !top->pinned && top->node->below >= cache->pins.fanout) {
    top->pinned = true;
    ++cache->pins.count;
    if (loom_serve_text_prefix_trace()) {
      fprintf(stderr, "PTRACE pin count=%zu below=%zu\n", (size_t)top->count,
              (size_t)top->node->below);
    }
  }
}

static void loom_serve_text_prefix_attach(
    loom_serve_text_prefix_cache_t* cache,
    loom_serve_text_prefix_entry_t* entry) {
  if (entry->media.count) return;
  node_t* node = NULL;
  if (!iree_status_is_ok(loom_serve_text_prefix_insert(
          cache, entry->adapter, entry->count, entry->tokens, entry->serial,
          &node)) ||
      node->entry) {
    // Allocation failure or an equal endpoint: stay in the flat table.
    return;
  }
  node->entry = entry;
  entry->node = node;
  for (node_t* parent = node->parent; parent; parent = parent->parent) {
    ++parent->below;
  }
  loom_serve_text_prefix_maybe_pin(cache, node);
}

iree_status_t loom_serve_text_prefix_cache_submit(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    loom_serve_text_row_t* row, iree_host_size_t count, const int32_t* tokens,
    iree_host_size_t capture_start, iree_host_size_t extension_start,
    loom_serve_text_prefix_request_t* request,
    const loom_serve_text_prefix_entry_t* protected_entry, bool force,
    bool tail, bool* out_evicted,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_evicted = false;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  // batching/: a requested shared-prefix boundary (force) is captured at its
  // exact count regardless of the natural-frontier thresholds below.
  if (!force && count < capture_start) {
    return iree_ok_status();
  }
  // A successfully captured frontier keeps the request on the semantic late
  // threshold even if ordinary cache pressure evicts that endpoint meanwhile.
  // This avoids turning every smaller physical cut into a new LRU capture.
  if (!force && request->created.entry && count < extension_start) {
    return iree_ok_status();
  }
  // Include equality when checking ancestors; admission itself is strict.
  loom_serve_text_prefix_entry_t* ancestor =
      loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
  // A restored descendant advances only while a shallower checkpoint remains.
  const loom_serve_text_prefix_entry_t* predecessor = NULL;
  if (ancestor && cache->count == cache->capacity) {
    predecessor =
        loom_serve_text_prefix_cache_find(cache, chat, ancestor->count, tokens);
  }
  if (force) {
    if (ancestor && ancestor->count == count) {
      return iree_ok_status();
    }
  } else if (ancestor &&
             (count < extension_start || ancestor->count >= extension_start)) {
    return iree_ok_status();
  }
  if (tail && cache->memory.slot_bytes) {
    // KS conv-cache: one tail per conversation. The tail already on this path
    // is the previous step's; this frontier supersedes it.
    if (ancestor && ancestor->tail &&
        loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
      if (loom_serve_text_prefix_trace()) {
        fprintf(stderr, "PTRACE tail advance %zu -> %zu\n",
                (size_t)ancestor->count, (size_t)count);
      }
      loom_serve_text_prefix_cache_release(cache, ancestor);
      *out_evicted = true;
      ancestor =
          loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
      predecessor = NULL;
    }
    // Tail byte budget: least recently used tails go first; a tail that does
    // not fit on its own is not captured.
    const iree_host_size_t shared = ancestor ? ancestor->count : 0;
    const uint64_t added =
        cache->memory.slot_bytes +
        (uint64_t)iree_host_size_ceil_div(count - shared,
                                          cache->memory.block_size) *
            cache->memory.page_bytes;
    while (loom_serve_text_prefix_tail_used(cache) + added >
           cache->tail.budget) {
      loom_serve_text_prefix_entry_t* victim =
          loom_serve_text_prefix_oldest_tail(cache, protected_entry);
      if (!victim) break;
      if (loom_serve_text_prefix_trace()) {
        fprintf(stderr, "PTRACE evict tail count=%zu\n",
                (size_t)victim->count);
      }
      loom_serve_text_prefix_cache_release(cache, victim);
      ++cache->stats.evict_tail;
      *out_evicted = true;
    }
    if (loom_serve_text_prefix_tail_used(cache) + added > cache->tail.budget) {
      return iree_ok_status();
    }
  }
  // Byte budget: evict least recently used leaves until the new endpoint (one
  // recurrent slot plus the pages it does not share with its ancestor) fits.
  if (cache->memory.budget && cache->memory.slot_bytes) {
    const iree_host_size_t shared = ancestor ? ancestor->count : 0;
    const uint64_t added =
        cache->memory.slot_bytes +
        (uint64_t)iree_host_size_ceil_div(count - shared,
                                          cache->memory.block_size) *
            cache->memory.page_bytes;
    loom_serve_text_prefix_measure(cache);
    while (cache->memory.used + added > cache->memory.budget) {
      loom_serve_text_prefix_entry_t* victim =
          loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
      if (!victim) break;
      if (loom_serve_text_prefix_trace()) {
        fprintf(stderr, "PTRACE evict budget count=%zu\n",
                (size_t)victim->count);
      }
      loom_serve_text_prefix_cache_release(cache, victim);
      ++cache->stats.evict_budget;
      *out_evicted = true;
      loom_serve_text_prefix_measure(cache);
    }
    if (cache->memory.used + added > cache->memory.budget) {
      return iree_ok_status();
    }
  }
  loom_serve_text_prefix_entry_t* entry = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) {
      entry = &cache->entries[i];
    }
  }
  bool replaced = false;
  if (!entry && force) {
    // batching/: a requested shared-prefix boundary takes the least recently
    // used eligible endpoint (leaves first) even when an ancestor exists.
    entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
    replaced = entry != NULL;
  } else if (!entry) {
    const bool created = ancestor && loom_serve_text_prefix_reference_unchanged(
                                         &request->created, ancestor);
    const bool restored = ancestor && loom_serve_text_prefix_reference_matches(
                                          &request->restored, ancestor);
    const bool unchanged_restored =
        restored && loom_serve_text_prefix_reference_unchanged(
                        &request->restored, ancestor);
    if (created || (predecessor && unchanged_restored)) {
      // Advance only the exact unchanged request-associated frontier. A
      // restored descendant additionally leaves its predecessor in place.
      if (!loom_serve_text_prefix_cache_eligible(ancestor, protected_entry)) {
        return iree_ok_status();
      }
      entry = ancestor;
    } else if (restored && !predecessor) {
      // Preserve the shared root this request restored and let its late
      // frontier replace the least recently used independent branch.
      entry =
          loom_serve_text_prefix_cache_oldest(cache, protected_entry, ancestor);
    } else if (!ancestor) {
      entry = loom_serve_text_prefix_cache_oldest(cache, protected_entry, NULL);
    } else {
      // Matching tokens do not establish cache-entry ownership. The ancestor
      // was shared, replaced, or appeared after this request was admitted.
      return iree_ok_status();
    }
    replaced = entry != NULL;
  }
  if (!entry) {
    return iree_ok_status();
  }
  int32_t* copy = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy));
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = loom_serve_text_chat_media_identity_initialize(
      chat, cache->host_allocator, &media);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(cache->host_allocator, copy);
    return status;
  }
  if (entry->state) {
    if (loom_serve_text_prefix_trace()) {
      fprintf(stderr, "PTRACE evict capacity count=%zu\n",
              (size_t)entry->count);
    }
    loom_serve_text_prefix_cache_release(cache, entry);
    *out_evicted = true;
    if (replaced) ++cache->stats.evict_capacity;
  }
  status = loom_serve_text_row_submit_pin(row, &entry->state, out_frontier);
  if (iree_status_is_ok(status) && entry->state) {
    entry->incarnation = loom_serve_text_prefix_cache_next_serial(cache);
    entry->tokens = copy;
    entry->count = count;
    entry->media = media;
    entry->adapter = chat->adapter_key;
    entry->serial = entry->incarnation;
    ++cache->count;
    entry->tail = tail;
    request->created = loom_serve_text_prefix_reference(entry);
    ++cache->stats.captures;
    if (tail) ++cache->stats.tail_captures;
    loom_serve_text_prefix_attach(cache, entry);
    if (loom_serve_text_prefix_trace()) {
      fprintf(stderr,
              "PTRACE capture count=%zu force=%d tail=%d entries=%zu node=%d\n",
              (size_t)count, (int)force, (int)tail, (size_t)cache->count,
              entry->node != NULL);
    }
    loom_serve_text_prefix_print_stats(cache, "capture");
  } else {
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_chat_media_identity_deinitialize(&media);
  }
  return status;
}

loom_serve_text_prefix_entry_t* loom_serve_text_prefix_cache_adopt(
    loom_serve_text_prefix_cache_t* cache, const loom_serve_text_chat_t* chat,
    iree_host_size_t count, const int32_t* tokens,
    loom_serve_text_checkpoint_t* state) {
  if (!cache->capacity || !count) {
    loom_serve_text_checkpoint_release(state);
    return NULL;
  }
  // Byte budget, as for a capture: one slot plus the pages not shared with the
  // deepest in-memory ancestor.
  if (cache->memory.budget && cache->memory.slot_bytes) {
    loom_serve_text_prefix_entry_t* ancestor =
        loom_serve_text_prefix_cache_find(cache, chat, count + 1, tokens);
    const iree_host_size_t shared = ancestor ? ancestor->count : 0;
    const uint64_t added =
        cache->memory.slot_bytes +
        (uint64_t)iree_host_size_ceil_div(count - shared,
                                          cache->memory.block_size) *
            cache->memory.page_bytes;
    loom_serve_text_prefix_measure(cache);
    while (cache->memory.used + added > cache->memory.budget) {
      loom_serve_text_prefix_entry_t* victim =
          loom_serve_text_prefix_cache_oldest(cache, NULL, NULL);
      if (!victim) break;
      if (loom_serve_text_prefix_trace()) {
        fprintf(stderr, "PTRACE evict budget count=%zu (disk adopt)\n",
                (size_t)victim->count);
      }
      loom_serve_text_prefix_cache_release(cache, victim);
      ++cache->stats.evict_budget;
      loom_serve_text_prefix_measure(cache);
    }
    if (cache->memory.used + added > cache->memory.budget) {
      loom_serve_text_checkpoint_release(state);
      return NULL;
    }
  }
  loom_serve_text_prefix_entry_t* entry = NULL;
  for (iree_host_size_t i = 0; i < cache->capacity && !entry; ++i) {
    if (!cache->entries[i].state) entry = &cache->entries[i];
  }
  if (!entry) {
    entry = loom_serve_text_prefix_cache_oldest(cache, NULL, NULL);
    if (!entry) {
      loom_serve_text_checkpoint_release(state);
      return NULL;
    }
    if (loom_serve_text_prefix_trace()) {
      fprintf(stderr, "PTRACE evict capacity count=%zu (disk adopt)\n",
              (size_t)entry->count);
    }
    loom_serve_text_prefix_cache_release(cache, entry);
    ++cache->stats.evict_capacity;
  }
  int32_t* copy = NULL;
  loom_serve_text_chat_media_identity_t media = {0};
  iree_status_t status = iree_allocator_clone(
      cache->host_allocator,
      iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
      (void**)&copy);
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_media_identity_initialize(
        chat, cache->host_allocator, &media);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    iree_allocator_free(cache->host_allocator, copy);
    loom_serve_text_checkpoint_release(state);
    return NULL;
  }
  entry->state = state;
  entry->incarnation = loom_serve_text_prefix_cache_next_serial(cache);
  entry->tokens = copy;
  entry->count = count;
  entry->media = media;
  entry->adapter = chat->adapter_key;
  entry->serial = entry->incarnation;
  ++cache->count;
  loom_serve_text_prefix_attach(cache, entry);
  if (loom_serve_text_prefix_trace()) {
    fprintf(stderr, "PTRACE adopt count=%zu entries=%zu node=%d\n",
            (size_t)count, (size_t)cache->count, entry->node != NULL);
  }
  loom_serve_text_prefix_print_stats(cache, "adopt");
  return entry;
}

iree_host_size_t loom_serve_text_prefix_cache_observe(
    loom_serve_text_prefix_cache_t* cache, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens, iree_host_size_t matched,
    bool has_media, iree_host_size_t* out_captures,
    iree_host_size_t* out_tail) {
  *out_tail = 0;
  if (!cache->capacity || has_media || !count) {
    return 0;
  }
  ++cache->stats.lookups;
  node_t* leaf = NULL;
  if (!iree_status_is_ok(loom_serve_text_prefix_insert(
          cache, adapter, count, tokens,
          loom_serve_text_prefix_cache_next_serial(cache), &leaf))) {
    return 0;
  }
  iree_host_size_t found = 0;
  // KS conv-cache: deepest endpoint on the path, and whether an earlier
  // prompt ended on it (this prompt continues that conversation).
  iree_host_size_t deepest_held = 0;
  bool continued = false;
  for (node_t* node = leaf->parent; node && node->parent; node = node->parent) {
    if (node->entry && node->entry->state) {
      deepest_held = iree_max(deepest_held, node->depth);
    }
    continued |= node->terminal && node->depth >= cache->tree.minimum;
  }
  leaf->terminal = true;
  if (cache->tree.enabled) {
    // Walk up from the prompt's end: every branch node on the path is a
    // boundary where other prompts diverge. Existing endpoints on the path
    // are noted too: a boundary is kept only when it adds at least
    // tree.gain tokens over the nearest shallower endpoint or kept boundary,
    // so near-duplicate branch points (e.g. project names sharing a first
    // token) do not each cost a recurrent slot.
    iree_host_size_t candidates[64], held_depths[64];
    iree_host_size_t candidate_count = 0, held_count = 0;
    for (node_t* node = leaf->parent; node && node->parent;
         node = node->parent) {
      if (node->entry && node->entry->state && held_count < 64) {
        held_depths[held_count++] = node->depth;
      }
      if (node->children < 2 || !node->depth || candidate_count == 64) continue;
      iree_host_size_t point = iree_min(node->depth, count - 1);
      point &= ~(iree_host_size_t)(cache->memory.block_size - 1);
      if (point < cache->tree.minimum) continue;
      candidates[candidate_count++] = point;
    }
    // Ascending pass (both lists were collected deepest first).
    iree_host_size_t last = matched;
    for (iree_host_size_t i = candidate_count; i-- > 0;) {
      const iree_host_size_t point = candidates[i];
      for (iree_host_size_t j = 0; j < held_count; ++j) {
        if (held_depths[j] <= point) last = iree_max(last, held_depths[j]);
      }
      if (point < last + cache->tree.gain) continue;
      if (found == cache->tree.max_captures) break;
      out_captures[found++] = point;
      last = point;
    }
    if (continued && cache->tail.budget) {
      // KS conv-cache: the last page boundary that still leaves an input
      // token, when it adds enough over what the path already holds.
      const iree_host_size_t point =
          (count - 1) & ~(iree_host_size_t)(cache->memory.block_size - 1);
      iree_host_size_t held = iree_max(matched, deepest_held);
      if (found) held = iree_max(held, out_captures[found - 1]);
      if (point >= cache->tree.minimum && point >= held + cache->tree.gain) {
        if (found == LOOM_SERVE_TEXT_PREFIX_CAPTURES) --found;
        out_captures[found++] = point;
        *out_tail = point;
      }
    }
  }
  if (loom_serve_text_prefix_trace()) {
    fprintf(stderr,
            "PTRACE admit count=%zu adapter=%llx matched=%zu continued=%d "
            "tail=%zu captures=%zu [%zu %zu %zu %zu] nodes=%zu\n",
            (size_t)count, (unsigned long long)adapter, (size_t)matched,
            (int)continued, (size_t)*out_tail,
            (size_t)found, (size_t)(found > 0 ? out_captures[0] : 0),
            (size_t)(found > 1 ? out_captures[1] : 0),
            (size_t)(found > 2 ? out_captures[2] : 0),
            (size_t)(found > 3 ? out_captures[3] : 0),
            (size_t)cache->tree.nodes);
  }
  loom_serve_text_prefix_prune(cache);
  return found;
}
