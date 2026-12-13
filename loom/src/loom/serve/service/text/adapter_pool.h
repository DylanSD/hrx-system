// KS adapter hot-swap (ks-loom server/hotswap.patch).
//
// A LoRA package built as a slot pool (lora/tools/build_lora_package.py --pool
// N) holds N adapter slots named "__slot0".."__slot<N-1>" with scale 1 and zero
// weights. The kernels look the slot up per token, so writing a slot's bytes
// changes that slot's adapter without recompiling or restarting anything.
//
// This module is the host side: the id -> slot table, per-slot request
// references, and ks-lora-1 adapter files. Enabled by LOOM_ADAPTER_SLOTS=N
// (must equal the package's pool size). One table per process: loom-serve
// serves one text model with adapters.
//
// Slot life cycle: free -> (load writes bytes, then maps id) mapped -> (unload
// or replace unmaps) draining while requests still hold it -> free. A replace
// writes the new adapter into a free slot and then moves the id, so requests
// already running keep the old weights to the end.

#ifndef LOOM_SERVE_SERVICE_TEXT_ADAPTER_POOL_H_
#define LOOM_SERVE_SERVICE_TEXT_ADAPTER_POOL_H_

#include "iree/base/api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX 64
#define LOOM_SERVE_TEXT_ADAPTER_ID_MAX 128

// Number of pool slots (LOOM_ADAPTER_SLOTS), 0 when hot-swap is off.
uint32_t loom_serve_text_adapter_pool_slot_count(void);

// Resolves a request's adapter id. On success the slot is referenced until
// loom_serve_text_adapter_pool_release; *out_slot is slot + 1 and *out_key the
// adapter's content hash (the prefix-cache key). Unknown id: NOT_FOUND.
iree_status_t loom_serve_text_adapter_pool_acquire(iree_string_view_t id,
                                                   uint32_t* out_slot,
                                                   uint64_t* out_key);

// Drops a reference taken by acquire (slot + 1; 0 is ignored).
void loom_serve_text_adapter_pool_release(uint32_t slot);

// One f16 tensor of a ks-lora-1 adapter file.
typedef struct loom_serve_text_adapter_tensor_t {
  // Name without terminator, e.g. "blk.6.attn_q.lora_a" (borrowed from file).
  iree_string_view_t name;
  // [rows, cols]: lora_a is [r, in], lora_b is [out, r].
  uint64_t shape[2];
  // f16 payload, possibly unaligned (borrowed from the file bytes).
  const uint8_t* data;
  // Set when the device layout consumed this tensor.
  bool used;
} loom_serve_text_adapter_tensor_t;

// A parsed ks-lora-1 directory: adapter.json + adapter.safetensors.
typedef struct loom_serve_text_adapter_t {
  iree_allocator_t allocator;
  uint8_t* file;  // whole adapter.safetensors
  iree_host_size_t file_size;
  uint32_t rank;
  float alpha;
  float scale;  // alpha / rank, folded into lora_b when written to a slot
  // Content hash over the safetensors bytes and the scale.
  uint64_t key;
  iree_host_size_t tensor_count;
  loom_serve_text_adapter_tensor_t* tensors;
} loom_serve_text_adapter_t;

iree_status_t loom_serve_text_adapter_load(iree_string_view_t directory,
                                           iree_allocator_t allocator,
                                           loom_serve_text_adapter_t* out);
void loom_serve_text_adapter_deinitialize(loom_serve_text_adapter_t* adapter);
loom_serve_text_adapter_tensor_t* loom_serve_text_adapter_find(
    loom_serve_text_adapter_t* adapter, iree_string_view_t name);

// Admin (service owner turn only). Picks a free slot for a load; the slot is
// reserved (not free, not mapped) until publish or cancel.
iree_status_t loom_serve_text_adapter_pool_reserve(uint32_t* out_slot_index);
void loom_serve_text_adapter_pool_cancel(uint32_t slot_index);
// Maps id -> slot_index (written). Any slot that held id is unmapped and
// drains. *out_replaced is set when id was mapped before.
void loom_serve_text_adapter_pool_publish(uint32_t slot_index,
                                          iree_string_view_t id,
                                          iree_string_view_t path,
                                          const loom_serve_text_adapter_t* a,
                                          bool* out_replaced);
// Unmaps id; its slot drains. NOT_FOUND when id is not mapped.
iree_status_t loom_serve_text_adapter_pool_unmap(iree_string_view_t id);
// Appends {"slots":N,"adapters":[...],"free":F,"draining":D}.
iree_status_t loom_serve_text_adapter_pool_describe(
    iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_ADAPTER_POOL_H_
