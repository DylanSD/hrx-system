// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/http.h"

#include <poll.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

#include <string>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/text/checkpoint_http.h"
#include "loom/serve/testing/http_harness.h"

namespace {

class TextHttpFixture : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &content_);
    iree_string_builder_initialize(iree_allocator_system(), &reasoning_);
    iree_string_builder_initialize(iree_allocator_system(), &scratch_);
    loom_serve_text_tool_calls_initialize(iree_allocator_system(), &calls_);
    IREE_ASSERT_OK(loom_serve_text_telemetry_initialize(
        nullptr, iree_allocator_system(), &telemetry_));
    IREE_ASSERT_OK(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    const auto options = loom_serve_http_server_options_default();
    IREE_ASSERT_OK(loom_serve_http_server_allocate(
        pool_, &options, iree_allocator_system(), &server_));
    auto listener_options = loom_serve_http_listener_options_default();
    listener_options.address = IREE_SV("127.0.0.1:0");
    IREE_ASSERT_OK(loom_serve_http_listener_allocate(
        server_, &listener_options, iree_allocator_system(), &listener_));
    IREE_ASSERT_OK(http_.Initialize(server_, listener_));
    IREE_ASSERT_OK(
        http_.Send("POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n" +
                       request_headers_ + "Content-Length: 2\r\n\r\n{}",
                   client_.put()));
    IREE_ASSERT_OK(http_.TakeRequest(client_.get(), &connection_, &request_));
    receipt_ = loom_serve_text_telemetry_begin(&telemetry_);
  }

  void AllocateConsumer(bool keepalive = false) {
    auto status = loom_serve_text_http_consumer_allocate(
        connection_, &telemetry_, receipt_, LOOM_SERVE_TEXT_PROTOCOL_CHAT,
        keepalive, iree_allocator_system(), &consumer_);
    IREE_ASSERT_OK(status);
    connection_ = nullptr;
  }

  void TearDown() override {
    if (consumer_.self) {
      consumer_.vtable->end(consumer_.self, false, IREE_STATUS_CANCELLED);
    }
    if (connection_) {
      loom_serve_http_claim_abort(connection_);
    }
    IREE_EXPECT_OK(loom_serve_http_listener_free(listener_));
    loom_serve_http_server_free(server_);
    iree_async_proactor_pool_release(pool_);
    loom_serve_text_telemetry_deinitialize(&telemetry_);
    loom_serve_text_tool_calls_deinitialize(&calls_);
    iree_string_builder_deinitialize(&scratch_);
    iree_string_builder_deinitialize(&reasoning_);
    iree_string_builder_deinitialize(&content_);
  }

  void Publish() {
    auto* notification = loom_serve_http_server_notification(server_);
    bool ready = false;
    while (!ready) {
      const auto token = iree_notification_prepare_wait(notification);
      bool progress = false;
      auto status =
          consumer_.vtable->publish(consumer_.self, &ready, &progress);
      if (ready || !iree_status_is_ok(status)) {
        iree_notification_cancel_wait(notification);
      } else {
        iree_notification_commit_wait(notification, token, IREE_DURATION_ZERO,
                                      IREE_TIME_INFINITE_FUTURE);
      }
      IREE_ASSERT_OK(status);
    }
  }

  void Append(loom_serve_text_chat_output_kind_t kind,
              iree_string_view_t text) {
    if (iree_any_bit_set(response_.flags,
                         LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM)) {
      const loom_serve_text_chat_output_t output = {
          .advanced = true,
          .kind = kind,
          .text = text,
      };
      IREE_ASSERT_OK(consumer_.vtable->append(consumer_.self, &response_,
                                              &output, &scratch_));
    }
  }

  std::string Finish(iree_status_code_t code = IREE_STATUS_OK) {
    consumer_.vtable->end(consumer_.self, true, code);
    consumer_ = {};
    std::string response;
    IREE_EXPECT_OK(http_.Read(client_.release(), false, &response));
    return response;
  }

  // KS JSON keepalive: bytes the client can read now, without consuming them.
  // Waits at most timeout_ms for the first byte; empty when none arrived.
  std::string PeekAvailable(int timeout_ms) {
    pollfd ready = {client_.get(), POLLIN, 0};
    if (poll(&ready, 1, timeout_ms) <= 0) {
      return std::string();
    }
    char bytes[4096];
    const ssize_t length =
        recv(client_.get(), bytes, sizeof(bytes), MSG_PEEK | MSG_DONTWAIT);
    return length > 0 ? std::string(bytes, (size_t)length) : std::string();
  }

  // Extra request header lines (each ending in CRLF) sent by SetUp.
  std::string request_headers_;
  // Claimed request, borrowed until the claim is consumed.
  const loom_serve_http_request_t* request_ = nullptr;
  // Real transport and manually serialized service-side publication.
  iree_async_proactor_pool_t* pool_ = nullptr;
  // Transport outlives its consumer claim and listener.
  loom_serve_http_server_t* server_ = nullptr;
  // Loopback listener bound to an ephemeral address.
  loom_serve_http_listener_t* listener_ = nullptr;
  // Client readiness without a private service loop or timing deadline.
  loom_serve::testing::HttpHarness http_;
  // Client descriptor closed even if an assertion exits early.
  loom_serve::testing::HttpClient client_;
  // Owner accounting borrowed by the production adapter.
  loom_serve_text_telemetry_t telemetry_ = {};
  // Undelivered claim, transferred to the selected consumer on allocation.
  loom_serve_http_claim_t* connection_ = nullptr;
  // Admission identity shared by the transport and telemetry.
  loom_serve_text_receipt_t receipt_ = {};
  // Owned production receipt; teardown cancels an unfinished transaction.
  loom_serve_text_consumer_t consumer_ = {};
  // Deterministic wire metadata independent of wall time.
  loom_serve_text_response_t response_ = {
      .model_name = IREE_SV("text"),
      .request_id = 7,
      .created_unix_seconds = 12,
      .usage = {.input_tokens = 6, .cached_tokens = 4, .output_tokens = 2},
  };
  // Completed answer storage borrowed by the adapter.
  iree_string_builder_t content_ = {};
  // Independent completed reasoning channel.
  iree_string_builder_t reasoning_ = {};
  // Finite output-loan scratch, reused between semantic spans.
  iree_string_builder_t scratch_ = {};
  // Validated complete call table borrowed through final encoding.
  loom_serve_text_tool_calls_t calls_ = {};
};

class TextHttpTest : public TextHttpFixture,
                     public ::testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(TextHttpFixture::SetUp());
    ASSERT_NO_FATAL_FAILURE(AllocateConsumer());
    response_.flags = GetParam() ? LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM : 0;
    IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
    ASSERT_NO_FATAL_FAILURE(Publish());
  }
};

TEST_F(TextHttpFixture, ClosedPublicationDoesNotAuthorizeAnotherEpoch) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer());
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, IREE_SV("late")));

  const linger reset = {1, 0};
  ASSERT_EQ(
      setsockopt(client_.get(), SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
      0);
  ASSERT_EQ(close(client_.release()), 0);
  ASSERT_TRUE(iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        const auto* consumer =
            static_cast<const loom_serve_text_consumer_t*>(self);
        return !consumer->vtable->is_open(consumer->self);
      },
      &consumer_, iree_infinite_timeout()));

  bool ready = true;
  bool progress = false;
  IREE_ASSERT_OK(consumer_.vtable->publish(consumer_.self, &ready, &progress));
  EXPECT_FALSE(ready);
  EXPECT_TRUE(progress);
}

TEST_P(TextHttpTest, SemanticChannelsAndCallsReachTheSameClaim) {
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&content_, "yes"));
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&reasoning_, "check λ"));
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING, IREE_SV("check λ")));
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, IREE_SV("yes")));
  IREE_ASSERT_OK(loom_serve_text_tool_calls_append(&calls_, 7, IREE_SV("read"),
                                                   IREE_SV(R"({"path":"a"})")));
  IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
      &calls_, 7, IREE_SV("read"), IREE_SV(R"({"q":"a","q":"b"})")));
  IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
      &calls_, 7, IREE_SV("unknown_tool"), IREE_SV(R"({"path":)")));
  IREE_ASSERT_OK(consumer_.vtable->complete(consumer_.self, &response_,
                                            &content_, &reasoning_, &calls_,
                                            IREE_SV("tool_calls"), &scratch_));
  // The adapter encoded its own stage before these shared scratch owners reset.
  iree_string_builder_reset(&content_);
  iree_string_builder_reset(&reasoning_);
  loom_serve_text_tool_calls_reset(&calls_);
  iree_string_builder_reset(&scratch_);
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
  EXPECT_NE(response.find(R"("content":"yes")"), std::string::npos);
  EXPECT_NE(response.find(R"("reasoning_content":"check λ")"),
            std::string::npos);
  EXPECT_NE(
      response.find(
          R"("id":"call_7_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"})"),
      std::string::npos);
  EXPECT_NE(response.find(R"("finish_reason":"tool_calls")"),
            std::string::npos);
  EXPECT_NE(
      response.find(
          R"("id":"call_7_1","type":"function","function":{"name":"read","arguments":"{\"q\":\"a\",\"q\":\"b\"}"})"),
      std::string::npos);
  EXPECT_NE(
      response.find(
          R"("id":"call_7_2","type":"function","function":{"name":"unknown_tool","arguments":"{\"path\":"})"),
      std::string::npos);
  EXPECT_EQ(response.find("data: [DONE]\n\n") != std::string::npos, GetParam());
}

TEST_P(TextHttpTest, TranslationFailureDiscardsUnpublishedOutput) {
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, IREE_SV("unpublished")));
  IREE_ASSERT_OK(consumer_.vtable->fail(
      consumer_.self, response_.flags,
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid \"tool\"")));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish(IREE_STATUS_INVALID_ARGUMENT);
  const std::string error =
      R"({"error":{"message":"invalid \"tool\"","code":"INVALID_ARGUMENT","type":"loom_output_error"}})";
  const auto headers_end = response.find("\r\n\r\n");
  ASSERT_NE(headers_end, std::string::npos) << response;
  if (GetParam()) {
    EXPECT_EQ(
        response.substr(headers_end + 4),
        "data: "
        R"({"id":"loom-7","object":"chat.completion.chunk","created":12,"model":"text","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null,"logprobs":null}]})"
        "\n\ndata: " +
            error + "\n\ndata: [DONE]\n\n");
  } else {
    EXPECT_EQ(response.find("HTTP/1.1 500 Internal Server Error\r\n"), 0u);
    EXPECT_EQ(response.substr(headers_end + 4), error);
  }
}

TEST_P(TextHttpTest, LargeEscapedCallsSurvivePacketAndTransportGrowth) {
  const size_t lengths[] = {0, 1023, 8191, 16383, 32767, 65535};
  std::string expected_calls = "[";
  for (size_t i = 0; i < IREE_ARRAYSIZE(lengths); ++i) {
    if (i) {
      expected_calls += ',';
    }
    expected_calls += '{';
    if (GetParam()) {
      expected_calls += "\"index\":" + std::to_string(i) + ',';
    }
    expected_calls +=
        "\"id\":\"call_7_" + std::to_string(i) +
        R"(","type":"function","function":{"name":"task","arguments":"{\"prompt\":\")";
    // Put an escape across a 10,000-byte boundary. A cut after the first
    // backslash would leave an invalid escape before the SSE suffix.
    const size_t padding_length =
        i == 0
            ? 9999 - IREE_SV(R"({"tool_calls":)").size - expected_calls.size()
            : lengths[i];
    const std::string padding(padding_length, static_cast<char>('a' + i));
    const std::string arguments =
        R"({"prompt":")" + padding + R"(\n quote \" slash \\ tab \t λ"})";
    IREE_ASSERT_OK(loom_serve_text_tool_calls_append(
        &calls_, 7, IREE_SV("task"),
        iree_make_string_view(arguments.data(), arguments.size())));
    expected_calls += padding + R"(\\n quote \\\" slash \\\\ tab \\t λ\"}"}})";
  }
  expected_calls += ']';
  IREE_ASSERT_OK(consumer_.vtable->complete(consumer_.self, &response_,
                                            &content_, &reasoning_, &calls_,
                                            IREE_SV("tool_calls"), &scratch_));
  loom_serve_text_tool_calls_reset(&calls_);
  iree_string_builder_reset(&scratch_);
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  const auto calls_begin = response.find("\"tool_calls\":");
  ASSERT_NE(calls_begin, std::string::npos);
  const auto actual_calls =
      response.substr(calls_begin + 13, expected_calls.size());
  size_t matching = 0;
  while (matching < actual_calls.size() && matching < expected_calls.size() &&
         actual_calls[matching] == expected_calls[matching]) {
    ++matching;
  }
  EXPECT_EQ(matching, expected_calls.size())
      << "actual length " << actual_calls.size() << " actual suffix "
      << actual_calls.substr(matching, 100) << " expected suffix "
      << expected_calls.substr(matching, 100);
  EXPECT_EQ(response.find("data: [DONE]\n\n") != std::string::npos, GetParam());
}

// KS prefill progress: a streaming response carries the note as an SSE comment
// between events; a non-streaming response is unchanged. Removing comment lines
// leaves exactly the events a response without progress would carry.
TEST_P(TextHttpTest, PrefillProgressIsOnlyAStreamComment) {
  IREE_ASSERT_OK(
      consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(
      consumer_.vtable->prefill_progress(consumer_.self, 12288, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&content_, "yes"));
  ASSERT_NO_FATAL_FAILURE(
      Append(LOOM_SERVE_TEXT_CHAT_OUTPUT_CONTENT, IREE_SV("yes")));
  IREE_ASSERT_OK(consumer_.vtable->complete(consumer_.self, &response_,
                                            &content_, &reasoning_, &calls_,
                                            IREE_SV("stop"), &scratch_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  const auto body_at = response.find("\r\n\r\n");
  ASSERT_NE(body_at, std::string::npos) << response;
  std::string body = response.substr(body_at + 4);
  if (!GetParam()) {
    EXPECT_EQ(body.find(": prefill"), std::string::npos) << body;
    EXPECT_NE(body.find(R"("content":"yes")"), std::string::npos) << body;
    return;
  }
  // Chunked transfer framing aside, the stream holds the two notes in order,
  // each a complete comment block, and no data field mentions them.
  const auto first = body.find(": prefill 0/28977 0%\n\n");
  const auto second = body.find(": prefill 12288/28977 42%\n\n");
  ASSERT_NE(first, std::string::npos) << body;
  ASSERT_NE(second, std::string::npos) << body;
  EXPECT_LT(first, second);
  EXPECT_LT(second, body.find(R"("content":"yes")"));
  EXPECT_EQ(body.find("data: : prefill"), std::string::npos);
  EXPECT_EQ(body.find("prefill",
                      second + sizeof(": prefill 12288/28977 42%\n\n") - 1),
            std::string::npos)
      << body;
}

// KS prefill progress cadence: one note before the first epoch, then one per
// epoch that crosses a 1024-token boundary; none once input is consumed.
TEST(TextPrefillProgress, CadenceFollowsIntervalsNotEpochSize) {
  auto count_notes = [](size_t retained, size_t total, size_t epoch,
                        std::string* trace) {
    size_t reported = IREE_HOST_SIZE_MAX, notes = 0;
    for (size_t processed = retained;; processed += epoch) {
      if (processed > total) processed = total;
      if (loom_serve_text_prefill_progress_due(reported, processed, total)) {
        ++notes;
        reported = processed;
        trace->append(std::to_string(processed) + " ");
      }
      if (processed == total) break;
    }
    return notes;
  };
  std::string trace;
  EXPECT_EQ(count_notes(0, 28977, 1024, &trace), 29u) << trace;  // 0..28672
  trace.clear();
  EXPECT_EQ(count_notes(0, 28977, 4096, &trace), 8u) << trace;  // 0..28672
  trace.clear();
  EXPECT_EQ(count_notes(0, 28977, 512, &trace), 29u) << trace;  // one per 1k
  trace.clear();
  // A retained prefix counts as processed; a fully cached prompt has no note.
  EXPECT_EQ(count_notes(28672, 28977, 4096, &trace), 1u) << trace;
  trace.clear();
  EXPECT_EQ(count_notes(100, 100, 4096, &trace), 0u) << trace;
}

// KS JSON keepalive: an opted-in non-streaming response commits its 200 head
// and one newline at the first prefill note, before any output exists, so an
// idle-timeout proxy sees bytes during a long prefill. The JSON body follows
// the whitespace unchanged.
TEST_F(TextHttpFixture, KeepaliveWritesWhitespaceBeforeTheJsonBody) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer(/*keepalive=*/true));
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  EXPECT_EQ(PeekAvailable(200), "") << "nothing before the first note";
  IREE_ASSERT_OK(consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  // The answer does not exist yet; the client already holds head + newline.
  const std::string early = PeekAvailable(10000);
  ASSERT_EQ(early.find("HTTP/1.1 200 OK\r\n"), 0u) << early;
  EXPECT_NE(early.find("Content-Type: application/json\r\n"), std::string::npos)
      << early;
  const auto early_head_end = early.find("\r\n\r\n");
  ASSERT_NE(early_head_end, std::string::npos) << early;
  EXPECT_EQ(early.substr(early_head_end + 4), "\n");
  IREE_ASSERT_OK(
      consumer_.vtable->prefill_progress(consumer_.self, 4096, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&content_, "yes"));
  IREE_ASSERT_OK(consumer_.vtable->complete(consumer_.self, &response_,
                                            &content_, &reasoning_, &calls_,
                                            IREE_SV("stop"), &scratch_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  const auto head_end = response.find("\r\n\r\n");
  ASSERT_NE(head_end, std::string::npos) << response;
  const std::string body = response.substr(head_end + 4);
  ASSERT_EQ(body.substr(0, 3), "\n\n{") << body;
  EXPECT_NE(body.find(R"("content":"yes")"), std::string::npos) << body;
  EXPECT_EQ(body.find("prefill"), std::string::npos) << body;
  EXPECT_EQ(body.back(), '}') << body;
}

// KS JSON keepalive is opt-in: without it a prefill note writes nothing and the
// response is the unchanged complete JSON reply.
TEST_F(TextHttpFixture, KeepaliveOffWritesNothingExtra) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer(/*keepalive=*/false));
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  EXPECT_EQ(PeekAvailable(300), "");
  IREE_ASSERT_OK(iree_string_builder_append_cstring(&content_, "yes"));
  IREE_ASSERT_OK(consumer_.vtable->complete(consumer_.self, &response_,
                                            &content_, &reasoning_, &calls_,
                                            IREE_SV("stop"), &scratch_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  const auto head_end = response.find("\r\n\r\n");
  ASSERT_NE(head_end, std::string::npos) << response;
  EXPECT_EQ(response.find("Cache-Control"), std::string::npos) << response;
  EXPECT_EQ(response[head_end + 4], '{') << response;
}

// KS JSON keepalive: after the 200 head is committed a failure can no longer
// change the status, so it arrives as the usual JSON error body.
TEST_F(TextHttpFixture, KeepaliveFailureAfterCommitIsAJsonErrorBody) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer(/*keepalive=*/true));
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(consumer_.vtable->fail(
      consumer_.self, 0,
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "invalid \"tool\"")));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish(IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(response.find("HTTP/1.1 200 OK\r\n"), 0u) << response;
  const auto head_end = response.find("\r\n\r\n");
  ASSERT_NE(head_end, std::string::npos) << response;
  EXPECT_EQ(
      response.substr(head_end + 4),
      "\n"
      R"({"error":{"message":"invalid \"tool\"","code":"INVALID_ARGUMENT","type":"loom_output_error"}})");
}

// KS JSON keepalive: a failure before any keepalive byte was delivered still
// replies with the error status; staged whitespace is discarded.
TEST_F(TextHttpFixture, KeepaliveFailureBeforeCommitKeepsTheStatus) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer(/*keepalive=*/true));
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  IREE_ASSERT_OK(consumer_.vtable->fail(
      consumer_.self, 0,
      iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "bad")));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish(IREE_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(response.find("HTTP/1.1 500 Internal Server Error\r\n"), 0u)
      << response;
  const auto head_end = response.find("\r\n\r\n");
  ASSERT_NE(head_end, std::string::npos) << response;
  EXPECT_EQ(response[head_end + 4], '{') << response;
}

// KS JSON keepalive: streamed responses keep the SSE comment and never get a
// bare newline from the keepalive path.
TEST_F(TextHttpFixture, KeepaliveDoesNotChangeEventStreams) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer(/*keepalive=*/true));
  response_.flags = LOOM_SERVE_TEXT_REQUEST_FLAG_STREAM;
  IREE_ASSERT_OK(consumer_.vtable->begin(consumer_.self, &response_));
  ASSERT_NO_FATAL_FAILURE(Publish());
  IREE_ASSERT_OK(consumer_.vtable->prefill_progress(consumer_.self, 0, 28977));
  ASSERT_NO_FATAL_FAILURE(Publish());
  const auto response = Finish();
  EXPECT_NE(response.find("text/event-stream"), std::string::npos);
  EXPECT_NE(response.find("\n\n: prefill 0/28977 0%\n\n"), std::string::npos)
      << response;
}

class TextHttpKeepaliveHeaderTest
    : public TextHttpFixture,
      public ::testing::WithParamInterface<std::pair<const char*, bool>> {
 protected:
  void SetUp() override {
    unsetenv("LOOM_JSON_KEEPALIVE");
    if (GetParam().first) {
      request_headers_ =
          std::string("X-Loom-Keepalive: ") + GetParam().first + "\r\n";
    }
    ASSERT_NO_FATAL_FAILURE(TextHttpFixture::SetUp());
  }
};

TEST_P(TextHttpKeepaliveHeaderTest, HeaderSelectsKeepalive) {
  EXPECT_EQ(loom_serve_text_http_keepalive_selected(request_),
            GetParam().second);
}

// A present header overrides the server default either way.
TEST_P(TextHttpKeepaliveHeaderTest, HeaderOverridesTheEnvironmentDefault) {
  setenv("LOOM_JSON_KEEPALIVE", "1", 1);
  EXPECT_EQ(loom_serve_text_http_keepalive_selected(request_),
            GetParam().first ? GetParam().second : true);
  unsetenv("LOOM_JSON_KEEPALIVE");
}

INSTANTIATE_TEST_SUITE_P(Values, TextHttpKeepaliveHeaderTest,
                         ::testing::Values(std::make_pair(nullptr, false),
                                           std::make_pair("1", true),
                                           std::make_pair("true", true),
                                           std::make_pair("0", false),
                                           std::make_pair("off", false)));

TEST(TextHttpKeepalive, EnvironmentSetsTheDefault) {
  unsetenv("LOOM_JSON_KEEPALIVE");
  EXPECT_FALSE(loom_serve_text_http_keepalive_selected(nullptr));
  setenv("LOOM_JSON_KEEPALIVE", "1", 1);
  EXPECT_TRUE(loom_serve_text_http_keepalive_selected(nullptr));
  setenv("LOOM_JSON_KEEPALIVE", "0", 1);
  EXPECT_FALSE(loom_serve_text_http_keepalive_selected(nullptr));
  unsetenv("LOOM_JSON_KEEPALIVE");
}

INSTANTIATE_TEST_SUITE_P(Delivery, TextHttpTest, ::testing::Bool());

struct RejectionCase {
  // Owned failure received from admission or retired checkpoint work.
  iree_status_code_t status;
  // Public status line prefix, independent of the status diagnostic string.
  const char* http;
};

class TextHttpRejectionTest
    : public TextHttpFixture,
      public ::testing::WithParamInterface<RejectionCase> {};

TEST_P(TextHttpRejectionTest, PreservesFailureCodeAndAvailability) {
  ASSERT_NO_FATAL_FAILURE(AllocateConsumer());
  const auto test = GetParam();
  auto consumer = consumer_;
  consumer_ = {};
  consumer.vtable->reject(consumer.self, iree_status_from_code(test.status));
  std::string response;
  IREE_ASSERT_OK(http_.Read(client_.release(), false, &response));
  EXPECT_EQ(response.find(test.http), 0u) << response;
  const std::string code = iree_status_code_string(test.status);
  EXPECT_NE(response.find("\"code\":\"" + code + "\""), std::string::npos);
  EXPECT_NE(response.find("\"message\":\"" + code + "\""), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(
    Admission, TextHttpRejectionTest,
    ::testing::Values(
        RejectionCase{IREE_STATUS_INVALID_ARGUMENT, "HTTP/1.1 400 "},
        RejectionCase{IREE_STATUS_OUT_OF_RANGE, "HTTP/1.1 400 "},
        RejectionCase{IREE_STATUS_NOT_FOUND, "HTTP/1.1 404 "},
        RejectionCase{IREE_STATUS_FAILED_PRECONDITION, "HTTP/1.1 409 "},
        RejectionCase{IREE_STATUS_UNIMPLEMENTED, "HTTP/1.1 501 "},
        RejectionCase{IREE_STATUS_RESOURCE_EXHAUSTED, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_UNAVAILABLE, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_CANCELLED, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_UNKNOWN, "HTTP/1.1 500 "},
        RejectionCase{IREE_STATUS_INTERNAL, "HTTP/1.1 500 "},
        RejectionCase{IREE_STATUS_DATA_LOSS, "HTTP/1.1 500 "}));

class TextCheckpointHttpRejectionTest
    : public TextHttpFixture,
      public ::testing::WithParamInterface<RejectionCase> {};

TEST_P(TextCheckpointHttpRejectionTest, PreservesFailureCodeAndAvailability) {
  auto consumer = loom_serve_text_checkpoint_http_consumer(connection_);
  connection_ = nullptr;
  const loom_serve_text_checkpoint_request_t request = {
      .action = LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN,
      .name = IREE_SV("checkpoint"),
      .session = IREE_SV("session"),
  };
  const auto test = GetParam();
  consumer.end(consumer.self, &request, nullptr,
               iree_status_from_code(test.status), &telemetry_, &receipt_,
               &scratch_);
  std::string response;
  IREE_ASSERT_OK(http_.Read(client_.release(), false, &response));
  EXPECT_EQ(response.find(test.http), 0u) << response;
  const std::string code = iree_status_code_string(test.status);
  EXPECT_NE(response.find("\"code\":\"" + code + "\""), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(
    Checkpoint, TextCheckpointHttpRejectionTest,
    ::testing::Values(
        RejectionCase{IREE_STATUS_NOT_FOUND, "HTTP/1.1 404 "},
        RejectionCase{IREE_STATUS_ALREADY_EXISTS, "HTTP/1.1 409 "},
        RejectionCase{IREE_STATUS_FAILED_PRECONDITION, "HTTP/1.1 409 "},
        RejectionCase{IREE_STATUS_RESOURCE_EXHAUSTED, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_UNAVAILABLE, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_CANCELLED, "HTTP/1.1 503 "},
        RejectionCase{IREE_STATUS_INTERNAL, "HTTP/1.1 500 "},
        RejectionCase{IREE_STATUS_DATA_LOSS, "HTTP/1.1 500 "}));

}  // namespace
