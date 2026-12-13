// KS adapter hot-swap, host side (ks-loom server/hotswap.patch). See
// adapter_pool.h.

#include "loom/serve/service/text/adapter_pool.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/internal/json.h"

enum {
  SLOT_FREE = 0,
  SLOT_RESERVED = 1,
  SLOT_MAPPED = 2,
  SLOT_DRAINING = 3,
};

typedef struct {
  int state;
  int32_t refs;
  char id[LOOM_SERVE_TEXT_ADAPTER_ID_MAX];
  iree_host_size_t id_length;
  uint64_t key;
  uint32_t rank;
  float scale;
  char path[512];
  uint64_t loads;
} loom_adapter_slot_t;

static pthread_mutex_t g_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_pool_count = -1;
static loom_adapter_slot_t g_pool[LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX];

static uint32_t loom_adapter_count_locked(void) {
  if (g_pool_count < 0) {
    const char* value = getenv("LOOM_ADAPTER_SLOTS");
    long n = value ? strtol(value, NULL, 10) : 0;
    if (n < 0) n = 0;
    if (n > LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX) {
      n = LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX;
    }
    g_pool_count = (int)n;
  }
  return (uint32_t)g_pool_count;
}

uint32_t loom_serve_text_adapter_pool_slot_count(void) {
  pthread_mutex_lock(&g_pool_mutex);
  const uint32_t n = loom_adapter_count_locked();
  pthread_mutex_unlock(&g_pool_mutex);
  return n;
}

static int loom_adapter_find_mapped_locked(iree_string_view_t id) {
  const uint32_t n = loom_adapter_count_locked();
  for (uint32_t i = 0; i < n; ++i) {
    if (g_pool[i].state == SLOT_MAPPED && g_pool[i].id_length == id.size &&
        memcmp(g_pool[i].id, id.data, id.size) == 0) {
      return (int)i;
    }
  }
  return -1;
}

iree_status_t loom_serve_text_adapter_pool_acquire(iree_string_view_t id,
                                                   uint32_t* out_slot,
                                                   uint64_t* out_key) {
  *out_slot = 0;
  *out_key = 0;
  pthread_mutex_lock(&g_pool_mutex);
  const int slot = loom_adapter_find_mapped_locked(id);
  if (slot >= 0) {
    ++g_pool[slot].refs;
    *out_slot = (uint32_t)slot + 1;
    *out_key = g_pool[slot].key;
  }
  pthread_mutex_unlock(&g_pool_mutex);
  if (slot < 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "unknown adapter id '%.*s' (load it with POST "
                            "/v1/adapters/load)",
                            (int)id.size, id.data);
  }
  return iree_ok_status();
}

void loom_serve_text_adapter_pool_release(uint32_t slot) {
  if (!slot || slot > LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX) return;
  pthread_mutex_lock(&g_pool_mutex);
  loom_adapter_slot_t* entry = &g_pool[slot - 1];
  if (entry->refs > 0) --entry->refs;
  if (entry->state == SLOT_DRAINING && entry->refs == 0) {
    entry->state = SLOT_FREE;
  }
  pthread_mutex_unlock(&g_pool_mutex);
}

iree_status_t loom_serve_text_adapter_pool_reserve(uint32_t* out_slot_index) {
  pthread_mutex_lock(&g_pool_mutex);
  const uint32_t n = loom_adapter_count_locked();
  int slot = -1;
  for (uint32_t i = 0; i < n && slot < 0; ++i) {
    if (g_pool[i].state == SLOT_FREE && g_pool[i].refs == 0) slot = (int)i;
  }
  uint32_t draining = 0;
  for (uint32_t i = 0; i < n; ++i) draining += g_pool[i].state == SLOT_DRAINING;
  if (slot >= 0) g_pool[slot].state = SLOT_RESERVED;
  pthread_mutex_unlock(&g_pool_mutex);
  if (slot < 0) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "no free adapter slot (%u slots, %u still draining requests); unload "
        "an adapter first",
        n, draining);
  }
  *out_slot_index = (uint32_t)slot;
  return iree_ok_status();
}

void loom_serve_text_adapter_pool_cancel(uint32_t slot_index) {
  pthread_mutex_lock(&g_pool_mutex);
  if (g_pool[slot_index].state == SLOT_RESERVED) {
    g_pool[slot_index].state = SLOT_FREE;
  }
  pthread_mutex_unlock(&g_pool_mutex);
}

static void loom_adapter_unmap_locked(int slot) {
  g_pool[slot].state = g_pool[slot].refs ? SLOT_DRAINING : SLOT_FREE;
}

void loom_serve_text_adapter_pool_publish(uint32_t slot_index,
                                          iree_string_view_t id,
                                          iree_string_view_t path,
                                          const loom_serve_text_adapter_t* a,
                                          bool* out_replaced) {
  pthread_mutex_lock(&g_pool_mutex);
  const int old = loom_adapter_find_mapped_locked(id);
  *out_replaced = old >= 0;
  if (old >= 0) loom_adapter_unmap_locked(old);
  loom_adapter_slot_t* entry = &g_pool[slot_index];
  entry->state = SLOT_MAPPED;
  entry->id_length = iree_min(id.size, sizeof(entry->id));
  memcpy(entry->id, id.data, entry->id_length);
  const iree_host_size_t n = iree_min(path.size, sizeof(entry->path) - 1);
  memcpy(entry->path, path.data, n);
  entry->path[n] = 0;
  entry->key = a->key;
  entry->rank = a->rank;
  entry->scale = a->scale;
  ++entry->loads;
  pthread_mutex_unlock(&g_pool_mutex);
}

iree_status_t loom_serve_text_adapter_pool_unmap(iree_string_view_t id) {
  pthread_mutex_lock(&g_pool_mutex);
  const int slot = loom_adapter_find_mapped_locked(id);
  if (slot >= 0) loom_adapter_unmap_locked(slot);
  pthread_mutex_unlock(&g_pool_mutex);
  if (slot < 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "adapter '%.*s' not loaded",
                            (int)id.size, id.data);
  }
  return iree_ok_status();
}

static iree_status_t loom_adapter_quote(iree_string_builder_t* output,
                                        const char* data, iree_host_size_t n) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "\""));
  for (iree_host_size_t i = 0; i < n; ++i) {
    const unsigned char c = (unsigned char)data[i];
    if (c == '"' || c == '\\') {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(output, "\\%c", c));
    } else if (c < 0x20) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_format(output, "\\u%04x", c));
    } else {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(output, "%c", c));
    }
  }
  return iree_string_builder_append_cstring(output, "\"");
}

iree_status_t loom_serve_text_adapter_pool_describe(
    iree_string_builder_t* output) {
  pthread_mutex_lock(&g_pool_mutex);
  const uint32_t n = loom_adapter_count_locked();
  loom_adapter_slot_t copy[LOOM_SERVE_TEXT_ADAPTER_SLOTS_MAX];
  memcpy(copy, g_pool, sizeof(copy));
  pthread_mutex_unlock(&g_pool_mutex);
  uint32_t free_count = 0, draining = 0;
  iree_status_t status = iree_string_builder_append_format(
      output, "{\"slots\":%u,\"adapters\":[", n);
  bool first = true;
  for (uint32_t i = 0; i < n && iree_status_is_ok(status); ++i) {
    free_count += copy[i].state == SLOT_FREE;
    draining += copy[i].state == SLOT_DRAINING;
    if (copy[i].state != SLOT_MAPPED) continue;
    status = iree_string_builder_append_cstring(output, first ? "{" : ",{");
    first = false;
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "\"id\":");
    }
    if (iree_status_is_ok(status)) {
      status = loom_adapter_quote(output, copy[i].id, copy[i].id_length);
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_format(
          output,
          ",\"slot\":%u,\"rank\":%u,\"scale\":%g,\"key\":\"%016llx\","
          "\"requests\":%d,\"path\":",
          i, copy[i].rank, (double)copy[i].scale,
          (unsigned long long)copy[i].key, copy[i].refs);
    }
    if (iree_status_is_ok(status)) {
      status = loom_adapter_quote(output, copy[i].path, strlen(copy[i].path));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "}");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_format(
        output, "],\"free\":%u,\"draining\":%u}", free_count, draining);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// ks-lora-1 files
//===----------------------------------------------------------------------===//

static iree_status_t loom_adapter_read_file(const char* path,
                                            iree_allocator_t allocator,
                                            uint8_t** out_data,
                                            iree_host_size_t* out_size) {
  *out_data = NULL;
  *out_size = 0;
  FILE* f = fopen(path, "rb");
  if (!f) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "cannot open %s", path);
  }
  iree_status_t status = iree_ok_status();
  long size = -1;
  if (fseek(f, 0, SEEK_END) == 0) size = ftell(f);
  if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS, "cannot size %s", path);
  }
  uint8_t* data = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(allocator, (iree_host_size_t)size + 1,
                                   (void**)&data);
  }
  if (iree_status_is_ok(status) &&
      fread(data, 1, (size_t)size, f) != (size_t)size) {
    status = iree_make_status(IREE_STATUS_DATA_LOSS, "short read of %s", path);
  }
  fclose(f);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, data);
    return status;
  }
  data[size] = 0;
  *out_data = data;
  *out_size = (iree_host_size_t)size;
  return iree_ok_status();
}

typedef struct {
  loom_serve_text_adapter_t* adapter;
  iree_string_view_t data;  // payload region after the header
  iree_host_size_t count;
} loom_adapter_parse_t;

static iree_status_t loom_adapter_uint_at(iree_string_view_t array,
                                          iree_host_size_t index,
                                          uint64_t* out) {
  iree_string_view_t value;
  IREE_RETURN_IF_ERROR(iree_json_array_get(array, index, &value));
  return iree_json_parse_uint64(value, out);
}

static iree_status_t loom_adapter_tensor_visit(void* user_data,
                                               iree_string_view_t key,
                                               iree_json_value_type_t type,
                                               iree_string_view_t value) {
  loom_adapter_parse_t* parse = user_data;
  if (iree_string_view_equal(key, IREE_SV("__metadata__"))) {
    return iree_ok_status();
  }
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "safetensors entry %.*s is not an object",
                            (int)key.size, key.data);
  }
  if (!parse->adapter->tensors) {  // counting pass
    ++parse->count;
    return iree_ok_status();
  }
  iree_string_view_t dtype, shape, offsets;
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(value, IREE_SV("dtype"), &dtype));
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(value, IREE_SV("shape"), &shape));
  IREE_RETURN_IF_ERROR(
      iree_json_lookup_object_value(value, IREE_SV("data_offsets"), &offsets));
  if (!iree_string_view_equal(dtype, IREE_SV("F16"))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tensor %.*s is %.*s; ks-lora-1 needs F16",
                            (int)key.size, key.data, (int)dtype.size,
                            dtype.data);
  }
  iree_host_size_t rank = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(shape, &rank));
  if (rank != 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tensor %.*s must be 2-D", (int)key.size,
                            key.data);
  }
  loom_serve_text_adapter_tensor_t* t =
      &parse->adapter->tensors[parse->adapter->tensor_count];
  uint64_t begin = 0, end = 0;
  IREE_RETURN_IF_ERROR(loom_adapter_uint_at(shape, 0, &t->shape[0]));
  IREE_RETURN_IF_ERROR(loom_adapter_uint_at(shape, 1, &t->shape[1]));
  IREE_RETURN_IF_ERROR(loom_adapter_uint_at(offsets, 0, &begin));
  IREE_RETURN_IF_ERROR(loom_adapter_uint_at(offsets, 1, &end));
  if (end < begin || end > parse->data.size ||
      end - begin != t->shape[0] * t->shape[1] * 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tensor %.*s has bad data_offsets", (int)key.size,
                            key.data);
  }
  t->name = key;
  t->data = (const uint8_t*)parse->data.data + begin;
  t->used = false;
  ++parse->adapter->tensor_count;
  return iree_ok_status();
}

iree_status_t loom_serve_text_adapter_load(iree_string_view_t directory,
                                           iree_allocator_t allocator,
                                           loom_serve_text_adapter_t* out) {
  memset(out, 0, sizeof(*out));
  out->allocator = allocator;
  char path[1024];
  if (directory.size + 32 > sizeof(path)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "path too long");
  }
  // adapter.json: format, rank, alpha.
  snprintf(path, sizeof(path), "%.*s/adapter.json", (int)directory.size,
           directory.data);
  uint8_t* meta = NULL;
  iree_host_size_t meta_size = 0;
  IREE_RETURN_IF_ERROR(
      loom_adapter_read_file(path, allocator, &meta, &meta_size));
  iree_string_view_t object = iree_make_string_view((char*)meta, meta_size);
  iree_string_view_t format = iree_string_view_empty(), rank_value, alpha_value;
  iree_status_t status = iree_json_consume_insignificant(&object);
  while (object.size && (unsigned char)object.data[object.size - 1] <= ' ') {
    --object.size;
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_try_lookup_object_value(object, IREE_SV("format"),
                                               &format);
  }
  if (iree_status_is_ok(status) &&
      !iree_string_view_equal(format, IREE_SV("ks-lora-1"))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "%s: format must be ks-lora-1", path);
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_lookup_object_value(object, IREE_SV("rank"),
                                           &rank_value);
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_lookup_object_value(object, IREE_SV("alpha"),
                                           &alpha_value);
  }
  uint64_t rank = 0;
  double alpha = 0;
  if (iree_status_is_ok(status)) {
    status = iree_json_parse_uint64(rank_value, &rank);
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_parse_double(alpha_value, &alpha);
  }
  iree_allocator_free(allocator, meta);
  if (iree_status_is_ok(status) && (rank == 0 || rank > 4096)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "bad rank");
  }
  IREE_RETURN_IF_ERROR(status);
  out->rank = (uint32_t)rank;
  out->alpha = (float)alpha;
  out->scale = (float)(alpha / (double)rank);

  // adapter.safetensors.
  snprintf(path, sizeof(path), "%.*s/adapter.safetensors", (int)directory.size,
           directory.data);
  IREE_RETURN_IF_ERROR(
      loom_adapter_read_file(path, allocator, &out->file, &out->file_size));
  uint64_t header = 0;
  if (out->file_size >= 8) memcpy(&header, out->file, 8);
  if (out->file_size < 8 || header > out->file_size - 8) {
    loom_serve_text_adapter_deinitialize(out);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s is not a safetensors file", path);
  }
  loom_adapter_parse_t parse = {
      .adapter = out,
      .data = iree_make_string_view((char*)out->file + 8 + header,
                                    out->file_size - 8 - header)};
  iree_string_view_t json = iree_make_string_view((char*)out->file + 8, header);
  while (json.size && (json.data[json.size - 1] == ' ' ||
                       json.data[json.size - 1] == 0)) {
    --json.size;  // header padding
  }
  status = iree_json_enumerate_object_typed(json, loom_adapter_tensor_visit,
                                            &parse);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc_array(allocator, iree_max(parse.count, 1),
                                         sizeof(*out->tensors),
                                         (void**)&out->tensors);
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_enumerate_object_typed(json, loom_adapter_tensor_visit,
                                              &parse);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_text_adapter_deinitialize(out);
    return status;
  }
  // Content key: FNV-1a over the scale and the safetensors bytes.
  uint64_t hash = UINT64_C(1469598103934665603);
  uint32_t scale_bits;
  memcpy(&scale_bits, &out->scale, 4);
  const uint8_t* bytes[2] = {(const uint8_t*)&scale_bits, out->file};
  const iree_host_size_t sizes[2] = {4, out->file_size};
  for (int part = 0; part < 2; ++part) {
    for (iree_host_size_t i = 0; i < sizes[part]; ++i) {
      hash ^= bytes[part][i];
      hash *= UINT64_C(1099511628211);
    }
  }
  out->key = hash ? hash : 1;
  return iree_ok_status();
}

void loom_serve_text_adapter_deinitialize(loom_serve_text_adapter_t* adapter) {
  iree_allocator_free(adapter->allocator, adapter->tensors);
  iree_allocator_free(adapter->allocator, adapter->file);
  memset(adapter, 0, sizeof(*adapter));
}

loom_serve_text_adapter_tensor_t* loom_serve_text_adapter_find(
    loom_serve_text_adapter_t* adapter, iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < adapter->tensor_count; ++i) {
    if (iree_string_view_equal(adapter->tensors[i].name, name)) {
      return &adapter->tensors[i];
    }
  }
  return NULL;
}
