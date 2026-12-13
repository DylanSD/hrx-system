// KS adapter hot-swap admin endpoints (ks-loom server/hotswap.patch).
//
// POST /v1/adapters/load    {"model": M, "id": ID, "path": DIR}  load/replace
// POST /v1/adapters/unload  {"model": M, "id": ID}
// POST /v1/adapters/list    {"model": M}
// DIR is a ks-lora-1 directory (adapter.json + adapter.safetensors) readable by
// the server. Requests select an adapter with the top-level "adapter": ID.

#ifndef LOOM_SERVE_SERVICE_TEXT_ADAPTER_HTTP_H_
#define LOOM_SERVE_SERVICE_TEXT_ADAPTER_HTTP_H_

#include "loom/serve/service/text/model.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// True for paths under /v1/adapters/.
bool loom_serve_text_adapter_http_matches(iree_string_view_t path);

// Handles one admin request on the service owner turn and replies.
// Consumes claim on every path, as loom_serve_text_http_reject does.
void loom_serve_text_adapter_http(loom_serve_text_model_t* model,
                                  loom_serve_text_telemetry_t* telemetry,
                                  loom_serve_http_claim_t* claim,
                                  const loom_serve_http_request_t* request,
                                  loom_serve_text_receipt_t receipt,
                                  iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_ADAPTER_HTTP_H_
