// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_HTTP_H_
#define LOOM_SERVE_SERVICE_TEXT_HTTP_H_

#include "loom/serve/service/text/consumer.h"
#include "loom/serve/service/text/telemetry.h"
#include "loom/serve/transport/http/server.h"

#ifdef __cplusplus
extern "C" {
#endif

// Takes the request claim only on success. The receipt preserves input
// storage while queued, then allocates a staging packet on row admission.
// Telemetry outlives the receipt and is touched only by owner-side rejection.
iree_status_t loom_serve_text_http_consumer_allocate(
    loom_serve_http_claim_t* claim, loom_serve_text_telemetry_t* telemetry,
    loom_serve_text_receipt_t receipt, loom_serve_text_protocol_t protocol,
    bool keepalive, iree_allocator_t host_allocator,
    loom_serve_text_consumer_t* out_consumer);

// KS JSON keepalive opt-in for non-streaming responses. The request header
// X-Loom-Keepalive decides when present ("0", "false", "off" or "no" disable;
// any other value enables); otherwise the LOOM_JSON_KEEPALIVE environment
// variable sets the server default (a rented seat behind an idle-timeout proxy
// sets it). Off by default. When on, each prefill progress note writes one
// newline after committing "200 application/json", and any later failure is a
// JSON {"error":...} body under that 200.
bool loom_serve_text_http_keepalive_selected(
    const loom_serve_http_request_t* request);

// Ends a rejected protocol receipt, consumes failure, and relinquishes its
// request claim. Independent scratch permits rejection during CPU output;
// response construction and delivery failure remain owned by this receipt.
void loom_serve_text_http_reject(loom_serve_text_telemetry_t* telemetry,
                                 loom_serve_http_claim_t* claim,
                                 loom_serve_text_receipt_t receipt,
                                 loom_serve_http_status_t response_status,
                                 iree_status_t failure,
                                 iree_allocator_t host_allocator);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_HTTP_H_
