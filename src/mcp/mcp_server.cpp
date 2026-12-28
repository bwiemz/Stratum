#include "stratum/mcp/mcp_server.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <iostream>
#include <string>
#include <string_view>

namespace stratum::mcp {

namespace {

constexpr int kJsonRpcParseError = -32700;
constexpr int kJsonRpcInvalidRequest = -32600;
constexpr int kJsonRpcMethodNotFound = -32601;
constexpr int kJsonRpcInvalidParams = -32602;
constexpr int kJsonRpcInternalError = -32603;

bool iequals_prefix(std::string_view line, std::string_view prefix) noexcept {
    if (line.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        const auto a = static_cast<unsigned char>(line[i]);
        const auto b = static_cast<unsigned char>(prefix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view error_code_str(ErrorCode code) noexcept {
    return stratum::to_string(code);
}

bool read_next_message(std::istream& in,
                       std::string& out_payload,
                       RpcFraming& out_framing,
                       bool& out_parse_frame_error) {
    out_payload.clear();
    out_parse_frame_error = false;

    std::string line;
    while (std::getline(in, line)) {
        const std::string_view trimmed = trim_ascii(line);
        if (trimmed.empty()) {
            continue;
        }

        // LSP-style header framing (supports Content-Length and Content-Type in any header order)
        if (iequals_prefix(trimmed, "content-length:") || iequals_prefix(trimmed, "content-type:")) {
            out_framing = RpcFraming::ContentLength;
            bool has_len = false;
            size_t content_len = 0;

            auto parse_header_line = [&](std::string_view hdr_line) -> bool {
                if (iequals_prefix(hdr_line, "content-length:")) {
                    std::string_view val = trim_ascii(hdr_line.substr(15));
                    size_t parsed = 0;
                    const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), parsed);
                    if (ec != std::errc{} || ptr != val.data() + val.size() || parsed > McpServer::kMaxPayloadBytes) {
                        return false;
                    }
                    content_len = parsed;
                    has_len = true;
                }
                return true;
            };

            bool header_ok = parse_header_line(trimmed);
            // Consume remaining headers until blank separator line
            std::string hdr;
            while (std::getline(in, hdr)) {
                const std::string_view htrim = trim_ascii(hdr);
                if (htrim.empty()) {
                    break;
                }
                if (!parse_header_line(htrim)) {
                    header_ok = false;
                }
            }
            if (!header_ok || !has_len) {
                out_parse_frame_error = true;
                return true;
            }
            out_payload.resize(content_len);
            in.read(out_payload.data(), static_cast<std::streamsize>(content_len));
            if (static_cast<size_t>(in.gcount()) != content_len) {
                return false;
            }
            return true;
        }

        // Newline-delimited JSON (NDJSON) framing
        out_framing = RpcFraming::Ndjson;
        if (trimmed.size() > McpServer::kMaxPayloadBytes) {
            out_parse_frame_error = true;
            return true;
        }
        out_payload.assign(trimmed);
        return true;
    }

    return false;
}

void write_framed_response(std::ostream& out,
                           const scene::JsonValue& resp,
                           RpcFraming framing) {
    const std::string body = scene::dump_json(resp, 0);
    if (framing == RpcFraming::ContentLength) {
        out << "Content-Length: " << body.size() << "\r\n\r\n" << body;
    } else {
        out << body << '\n';
    }
    out.flush();
}

} // namespace

scene::JsonValue McpServer::make_result(const scene::JsonValue& id,
                                        scene::JsonValue result) const {
    scene::JsonValue resp = scene::JsonValue::make_object();
    resp.set("jsonrpc", "2.0");
    resp.set("id", id);
    resp.set("result", std::move(result));
    return resp;
}

scene::JsonValue McpServer::make_error(const scene::JsonValue& id,
                                       int code,
                                       std::string message) const {
    scene::JsonValue err = scene::JsonValue::make_object();
    err.set("code", code);
    err.set("message", std::move(message));

    scene::JsonValue resp = scene::JsonValue::make_object();
    resp.set("jsonrpc", "2.0");
    resp.set("id", id);
    resp.set("error", std::move(err));
    return resp;
}

std::optional<scene::JsonValue> McpServer::handle_raw(std::string_view raw_json) {
    auto parsed = scene::parse_json(raw_json);
    if (!parsed) {
        return make_error(scene::JsonValue::make_null(),
                          kJsonRpcParseError,
                          "Parse error: " + parsed.error().message);
    }
    return handle_message(*parsed);
}

std::optional<scene::JsonValue> McpServer::handle_message(const scene::JsonValue& msg) {
    if (!msg.is_object()) {
        return make_error(scene::JsonValue::make_null(),
                          kJsonRpcInvalidRequest,
                          "Invalid Request: JSON-RPC message must be an object");
    }

    const scene::JsonValue* id_ptr = msg.find("id");
    const bool has_id = (id_ptr != nullptr);
    const scene::JsonValue id = has_id ? *id_ptr : scene::JsonValue::make_null();

    const scene::JsonValue* jsonrpc_ptr = msg.find("jsonrpc");
    if (!jsonrpc_ptr || !jsonrpc_ptr->is_string() || jsonrpc_ptr->string_val != "2.0") {
        return make_error(id, kJsonRpcInvalidRequest, "Invalid Request: missing or invalid 'jsonrpc' (expected \"2.0\")");
    }

    const scene::JsonValue* method_ptr = msg.find("method");
    if (!method_ptr || !method_ptr->is_string() || method_ptr->string_val.empty()) {
        return make_error(id, kJsonRpcInvalidRequest, "Invalid Request: missing or invalid 'method'");
    }
    const std::string& method = method_ptr->string_val;
    ++requests_handled_;

    // Notifications (no 'id' member) MUST NOT emit a response per JSON-RPC 2.0
    if (method == "notifications/initialized" || method == "initialized") {
        client_initialized_ = true;
        if (!has_id) return std::nullopt;
        return make_result(id, scene::JsonValue::make_object());
    }
    if (method.starts_with("notifications/")) {
        if (!has_id) return std::nullopt;
        return make_result(id, scene::JsonValue::make_object());
    }
    if (!has_id) {
        return std::nullopt;
    }

    if (method == "initialize") {
        client_initialized_ = true;
        std::string proto_ver = "2024-11-05";
        if (const scene::JsonValue* params = msg.find("params"); params && params->is_object()) {
            if (const scene::JsonValue* pv = params->find("protocolVersion"); pv && pv->is_string() && !pv->string_val.empty()) {
                proto_ver = pv->string_val;
            }
        }

        scene::JsonValue tools_cap = scene::JsonValue::make_object();
        tools_cap.set("listChanged", false);

        scene::JsonValue caps = scene::JsonValue::make_object();
        caps.set("tools", std::move(tools_cap));

        scene::JsonValue info = scene::JsonValue::make_object();
        info.set("name", "stratum-mcp");
        info.set("version", "0.1.0");

        scene::JsonValue res = scene::JsonValue::make_object();
        res.set("protocolVersion", std::move(proto_ver));
        res.set("capabilities", std::move(caps));
        res.set("serverInfo", std::move(info));
        return make_result(id, std::move(res));
    }

    if (method == "ping") {
        return make_result(id, scene::JsonValue::make_object());
    }

    if (method == "tools/list") {
        scene::JsonValue arr = scene::JsonValue::make_array();
        for (const ToolDefinition& def : session_.all_tool_definitions()) {
            scene::JsonValue t = scene::JsonValue::make_object();
            t.set("name", def.name);
            t.set("description", def.description);
            t.set("inputSchema", def.input_schema);
            arr.push_back(std::move(t));
        }
        scene::JsonValue res = scene::JsonValue::make_object();
        res.set("tools", std::move(arr));
        return make_result(id, std::move(res));
    }

    if (method == "tools/call") {
        const scene::JsonValue* params = msg.find("params");
        if (!params || !params->is_object()) {
            return make_error(id, kJsonRpcInvalidParams, "Invalid params: tools/call requires object 'params'");
        }
        const scene::JsonValue* name_ptr = params->find("name");
        if (!name_ptr || !name_ptr->is_string() || name_ptr->string_val.empty()) {
            return make_error(id, kJsonRpcInvalidParams, "Invalid params: tools/call requires string 'params.name'");
        }
        const std::string& tool_name = name_ptr->string_val;
        if (!session_.is_known_tool_in_session(tool_name)) {
            return make_error(id, kJsonRpcInvalidParams, "Unknown tool: " + tool_name);
        }
        core::set_crash_breadcrumb(core::CrashBreadcrumbField::LastMcpTool, tool_name);

        scene::JsonValue tool_args = scene::JsonValue::make_object();
        if (const scene::JsonValue* args_ptr = params->find("arguments")) {
            if (!args_ptr->is_object() && !args_ptr->is_null()) {
                return make_error(id, kJsonRpcInvalidParams, "Invalid params: 'params.arguments' must be an object");
            }
            if (args_ptr->is_object()) {
                tool_args = *args_ptr;
            }
        }

        try {
            auto call_res = session_.call_tool(tool_name, tool_args);
            scene::JsonValue content_arr = scene::JsonValue::make_array();
            scene::JsonValue text_item = scene::JsonValue::make_object();
            text_item.set("type", "text");

            scene::JsonValue out = scene::JsonValue::make_object();
            if (call_res) {
                bool is_structured_error = false;
                if (call_res->is_object()) {
                    if (const auto* ok_val = call_res->find("ok"); ok_val && ok_val->is_bool() && !ok_val->bool_val) {
                        is_structured_error = true;
                    }
                }
                text_item.set("text", scene::dump_json(*call_res, 0));
                content_arr.push_back(std::move(text_item));
                out.set("content", std::move(content_arr));
                out.set("structuredContent", std::move(*call_res));
                out.set("isError", is_structured_error);
            } else {
                scene::JsonValue err_payload = scene::JsonValue::make_object();
                err_payload.set("ok", false);
                err_payload.set("code", error_code_str(call_res.error().code));
                err_payload.set("message", call_res.error().message);
                text_item.set("text", scene::dump_json(err_payload, 0));
                content_arr.push_back(std::move(text_item));
                out.set("content", std::move(content_arr));
                out.set("structuredContent", std::move(err_payload));
                out.set("isError", true);
            }
            return make_result(id, std::move(out));
        } catch (const std::exception& ex) {
            return make_error(id, kJsonRpcInternalError, std::string("Internal error: ") + ex.what());
        } catch (...) {
            return make_error(id, kJsonRpcInternalError, "Internal error: unknown exception");
        }
    }

    return make_error(id, kJsonRpcMethodNotFound, "Method not found: " + method);
}

int McpServer::serve(std::istream& in, std::ostream& out) {
    if (&in == &std::cin || &out == &std::cout) {
        core::os_set_stdio_binary();
    }
    std::string payload;
    RpcFraming framing = RpcFraming::Ndjson;
    bool frame_err = false;

    while (read_next_message(in, payload, framing, frame_err)) {
        if (frame_err) {
            const scene::JsonValue err = make_error(
                scene::JsonValue::make_null(),
                kJsonRpcParseError,
                "Invalid or oversized JSON-RPC message framing");
            write_framed_response(out, err, framing);
            continue;
        }
        auto resp = handle_raw(payload);
        if (resp) {
            write_framed_response(out, *resp, framing);
        }
    }
    return 0;
}

} // namespace stratum::mcp
