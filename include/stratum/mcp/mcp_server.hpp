#pragma once

#include "stratum/mcp/authoring_api.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <string>

namespace stratum::mcp {

enum class RpcFraming : uint8_t {
    Ndjson = 0,
    ContentLength = 1
};

// Native C++23 stdio JSON-RPC 2.0 MCP Server.
// Supports BOTH newline-delimited JSON (NDJSON) and LSP-style `Content-Length: N\r\n\r\n`
// framing automatically per request, implementing `initialize`, `notifications/initialized`,
// `tools/list`, `tools/call`, and `ping` with standard JSON-RPC 2.0 error codes.
class McpServer {
public:
    static constexpr size_t kMaxPayloadBytes = 16u * 1024u * 1024u; // 16 MiB safety cap

    explicit McpServer(AuthoringSession& session) noexcept : session_(session) {}

    // Handles a single parsed JSON-RPC message; returns std::nullopt for notifications.
    [[nodiscard]] std::optional<scene::JsonValue> handle_message(const scene::JsonValue& msg);

    // Parses raw JSON text and dispatches it (returns JSON-RPC -32700 parse error on invalid JSON).
    [[nodiscard]] std::optional<scene::JsonValue> handle_raw(std::string_view raw_json);

    // Serves JSON-RPC 2.0 messages until EOF on `in`.
    // Each response mirrors the detected framing of its corresponding request.
    int serve(std::istream& in, std::ostream& out);

    [[nodiscard]] bool is_client_initialized() const noexcept { return client_initialized_; }
    [[nodiscard]] uint64_t requests_handled() const noexcept { return requests_handled_; }

private:
    [[nodiscard]] scene::JsonValue make_result(const scene::JsonValue& id,
                                               scene::JsonValue result) const;
    [[nodiscard]] scene::JsonValue make_error(const scene::JsonValue& id,
                                              int code,
                                              std::string message) const;

    AuthoringSession& session_;
    bool client_initialized_ = false;
    uint64_t requests_handled_ = 0;
};

} // namespace stratum::mcp
