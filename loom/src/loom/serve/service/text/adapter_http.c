// KS adapter hot-swap admin endpoints (ks-loom server/hotswap.patch).

#include "loom/serve/service/text/adapter_http.h"

#include <stdio.h>

#include "iree/base/internal/json.h"
#include "loom/serve/service/text/adapter_pool.h"
#include "loom/serve/service/text/http.h"
#include "loom/service/telemetry/record.h"

bool loom_serve_text_adapter_http_matches(iree_string_view_t path) {
  return iree_string_view_starts_with(path, IREE_SV("/v1/adapters/"));
}

static iree_status_t loom_serve_text_adapter_http_reply(
    loom_serve_text_telemetry_t* telemetry,
    loom_serve_http_connection_t* connection, loom_serve_text_receipt_t receipt,
    iree_string_view_t json, iree_allocator_t host_allocator) {
  iree_string_builder_t response;
  iree_string_builder_initialize(host_allocator, &response);
  iree_status_t status = iree_string_builder_append_format(
      &response,
      "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: "
      "close\r\n\r\n%.*s",
      (int)json.size, json.data);
  if (iree_status_is_ok(status)) {
    iree_status_t send = loom_serve_http_connection_send(
        connection, iree_string_builder_view(&response));
    if (iree_status_is_ok(send)) {
      loom_serve_http_connection_finish(connection);
    } else {
      loom_serve_text_telemetry_diagnose(telemetry, receipt.serial, send);
      loom_serve_http_connection_abort(connection);
    }
  } else {
    loom_serve_http_connection_abort(connection);
  }
  loom_serve_text_telemetry_end(telemetry, receipt,
                                LOOM_SERVICE_TELEMETRY_COMPLETED, 0,
                                iree_ok_status());
  iree_string_builder_deinitialize(&response);
  return status;
}

static iree_status_t loom_serve_text_adapter_http_string(
    iree_string_view_t body, const char* key, char* buffer,
    iree_host_size_t capacity, iree_string_view_t* out) {
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_lookup_string(
      body, iree_make_cstring_view(key),
      (iree_mutable_string_view_t){buffer, capacity}, &length));
  if (!length) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "\"%s\" must be a nonempty string", key);
  }
  *out = iree_make_string_view(buffer, length);
  return iree_ok_status();
}

static iree_status_t loom_serve_text_adapter_http_load(
    loom_serve_text_model_t* model, iree_string_view_t body,
    iree_string_builder_t* json, iree_allocator_t host_allocator) {
  char id_buffer[LOOM_SERVE_TEXT_ADAPTER_ID_MAX];
  char path_buffer[1024];
  iree_string_view_t id, path;
  IREE_RETURN_IF_ERROR(loom_serve_text_adapter_http_string(
      body, "id", id_buffer, sizeof(id_buffer), &id));
  IREE_RETURN_IF_ERROR(loom_serve_text_adapter_http_string(
      body, "path", path_buffer, sizeof(path_buffer), &path));
  const iree_time_t start = iree_time_now();
  loom_serve_text_adapter_t adapter;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_adapter_load(path, host_allocator, &adapter));
  uint32_t slot = 0;
  iree_status_t status = loom_serve_text_adapter_pool_reserve(&slot);
  iree_host_size_t bytes = 0, regions = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_model_adapter_write(
        model, slot, loom_serve_text_adapter_pool_slot_count(), &adapter,
        &bytes, &regions);
    if (!iree_status_is_ok(status)) {
      loom_serve_text_adapter_pool_cancel(slot);
    }
  }
  bool replaced = false;
  if (iree_status_is_ok(status)) {
    loom_serve_text_adapter_pool_publish(slot, id, path, &adapter, &replaced);
    const double ms = (double)(iree_time_now() - start) / 1e6;
    fprintf(stderr,
            "KS adapter load id=%.*s slot=%u key=%016llx rank=%u scale=%g "
            "bytes=%zu regions=%zu replaced=%d ms=%.1f path=%.*s\n",
            (int)id.size, id.data, slot, (unsigned long long)adapter.key,
            adapter.rank, (double)adapter.scale, bytes, regions, replaced, ms,
            (int)path.size, path.data);
    status = iree_string_builder_append_format(
        json,
        "{\"id\":\"%.*s\",\"slot\":%u,\"replaced\":%s,\"key\":\"%016llx\","
        "\"rank\":%u,\"scale\":%g,\"bytes\":%zu,\"regions\":%zu,\"ms\":%.1f}",
        (int)id.size, id.data, slot, replaced ? "true" : "false",
        (unsigned long long)adapter.key, adapter.rank, (double)adapter.scale,
        bytes, regions, ms);
  }
  loom_serve_text_adapter_deinitialize(&adapter);
  return status;
}

iree_status_t loom_serve_text_adapter_http(
    loom_serve_text_model_t* model, loom_serve_text_telemetry_t* telemetry,
    loom_serve_http_connection_t* connection,
    const loom_serve_http_request_t* request, loom_serve_text_receipt_t receipt,
    iree_allocator_t host_allocator) {
  iree_string_view_t action = request->path;
  iree_string_view_consume_prefix(&action, IREE_SV("/v1/adapters/"));
  iree_string_builder_t json;
  iree_string_builder_initialize(host_allocator, &json);
  iree_status_t status = iree_ok_status();
  if (!iree_string_view_equal(request->method, IREE_SV("POST"))) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "use POST /v1/adapters/{load,unload,list}");
  } else if (!loom_serve_text_adapter_pool_slot_count()) {
    status = iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "adapter hot-swap is off: start loom-serve with LOOM_ADAPTER_SLOTS=N "
        "and a pool package (build_lora_package.py --pool N)");
  } else if (iree_string_view_equal(action, IREE_SV("load"))) {
    status = loom_serve_text_adapter_http_load(model, request->body, &json,
                                               host_allocator);
  } else if (iree_string_view_equal(action, IREE_SV("unload"))) {
    char id_buffer[LOOM_SERVE_TEXT_ADAPTER_ID_MAX];
    iree_string_view_t id;
    status = loom_serve_text_adapter_http_string(
        request->body, "id", id_buffer, sizeof(id_buffer), &id);
    if (iree_status_is_ok(status)) {
      status = loom_serve_text_adapter_pool_unmap(id);
    }
    if (iree_status_is_ok(status)) {
      fprintf(stderr, "KS adapter unload id=%.*s\n", (int)id.size, id.data);
      status = iree_string_builder_append_format(
          &json, "{\"id\":\"%.*s\",\"unloaded\":true}", (int)id.size, id.data);
    }
  } else if (iree_string_view_equal(action, IREE_SV("list"))) {
    status = loom_serve_text_adapter_pool_describe(&json);
  } else {
    status = iree_make_status(IREE_STATUS_NOT_FOUND,
                              "use POST /v1/adapters/{load,unload,list}");
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_adapter_http_reply(
        telemetry, connection, receipt, iree_string_builder_view(&json),
        host_allocator);
    iree_string_builder_deinitialize(&json);
    return status;
  }
  iree_string_builder_deinitialize(&json);
  int code = 500;
  const char* reason = "Internal Server Error";
  switch (iree_status_code(status)) {
    case IREE_STATUS_NOT_FOUND:
      code = 404, reason = "Not Found";
      break;
    case IREE_STATUS_RESOURCE_EXHAUSTED:
      code = 409, reason = "Conflict";
      break;
    case IREE_STATUS_INVALID_ARGUMENT:
    case IREE_STATUS_FAILED_PRECONDITION:
      code = 400, reason = "Bad Request";
      break;
    default:
      break;
  }
  return loom_serve_text_http_reject(telemetry, connection, receipt, code,
                                     reason, status, host_allocator);
}
