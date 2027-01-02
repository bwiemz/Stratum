#include "stratum/network/scale_load_harness.hpp"

#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/lag_compensation.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/transport.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace stratum::network {

namespace {

// Starts the failure reason of a run that could not be started or completed.
constexpr std::string_view kHarnessErrorPrefix = "harness_error: ";

double compute_percentile_ms(std::vector<double>& samples, double q) noexcept {
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const double clamped = std::clamp(q, 0.0, 1.0);
    const size_t max_idx = samples.size() - 1u;
    const size_t idx = static_cast<size_t>(std::ceil(clamped * static_cast<double>(max_idx)));
    return samples[std::min(idx, max_idx)];
}

std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 2u);
    out.push_back('"');
    for (unsigned char c : sv) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char hex[8]{};
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned int>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string format_double(double v) {
    if (!std::isfinite(v)) {
        return "0.0";
    }
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    std::string s(buf);
    while (s.size() > 3u && s.back() == '0' && s[s.size() - 2u] != '.') {
        s.pop_back();
    }
    return s;
}

// ============================================================================
// Self-contained strict recursive-descent JSON parser for NetScaleLoadReport
// (Zero dependency on stratum_scene; zero FP std::from_chars for libc++ safety)
// ============================================================================

class StrictReportJsonParser {
public:
    explicit StrictReportJsonParser(std::string_view src) noexcept : src_(src) {}

    Result<NetScaleLoadReport> parse() {
        skip_ws();
        if (!consume('{')) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Expected '{' at JSON root"));
        }

        NetScaleLoadReport rep{};
        std::unordered_set<std::string> seen_keys;

        skip_ws();
        if (!eof() && peek() == '}') {
            advance();
        } else {
            while (true) {
                skip_ws();
                auto key_res = parse_string();
                if (!key_res.has_value()) {
                    return std::unexpected(key_res.error());
                }
                const std::string key = std::move(*key_res);
                if (!seen_keys.insert(key).second) {
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument, "Duplicate JSON key in NetScaleLoadReport: " + key));
                }

                skip_ws();
                if (!consume(':')) {
                    return std::unexpected(make_error(
                        ErrorCode::InvalidArgument, "Expected ':' after key: " + key));
                }
                skip_ws();

                if (auto st = parse_field(key, rep); !st) {
                    return std::unexpected(st.error());
                }

                skip_ws();
                if (consume(',')) {
                    continue;
                }
                if (consume('}')) {
                    break;
                }
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument, "Expected ',' or '}' in NetScaleLoadReport JSON"));
            }
        }

        skip_ws();
        if (!eof()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument, "Trailing unexpected characters after JSON object"));
        }

        static constexpr std::array<std::string_view, 37> kRequiredKeys = {
            "schema_version",
            "passed",
            "outcome",
            "transport",
            "profile",
            "configured_clients",
            "configured_entities",
            "configured_ticks",
            "ticks_executed",
            "churn_enabled",
            "peak_clients",
            "total_connects",
            "total_disconnects",
            "total_reconnects",
            "server_tick_p50_ms",
            "server_tick_p95_ms",
            "server_tick_p99_ms",
            "server_tick_max_ms",
            "slowest_tick",
            "ticks_over_budget",
            "max_tick_p99_ms",
            "aoi_cull_ratio",
            "delta_compression_ratio",
            "avg_client_tx_kbps",
            "peak_client_tx_kbps",
            "max_bw_kbps",
            "bw_throttled_packets",
            "lag_comp_hits_verified",
            "lag_comp_hits_rejected",
            "ghost_entities_remaining",
            "leaked_client_slots",
            "baseline_resyncs",
            "blackout_recoveries",
            "snapshots_received",
            "backward_snapshots",
            "full_scan_fallbacks",
            "live_bytes"
        };
        for (std::string_view rk : kRequiredKeys) {
            if (seen_keys.find(std::string(rk)) == seen_keys.end()) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument, "Missing required key in NetScaleLoadReport: " + std::string(rk)));
            }
        }

        if (auto st = validate_report_invariants(rep); !st) {
            return std::unexpected(st.error());
        }
        return rep;
    }

private:
    bool eof() const noexcept { return pos_ >= src_.size(); }
    char peek() const noexcept { return eof() ? '\0' : src_[pos_]; }
    char advance() noexcept { return eof() ? '\0' : src_[pos_++]; }

    void skip_ws() noexcept {
        while (!eof()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(char expected) noexcept {
        if (!eof() && src_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    Result<std::string> parse_string() {
        if (!consume('"')) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Expected JSON string"));
        }
        std::string out;
        while (!eof()) {
            const char c = advance();
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20u) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unescaped control char in JSON string"));
            }
            if (c == '\\') {
                if (eof()) {
                    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Truncated escape in JSON string"));
                }
                const char esc = advance();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > src_.size()) {
                            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Truncated \\u escape"));
                        }
                        uint32_t cp = 0u;
                        for (size_t k = 0; k < 4u; ++k) {
                            const char hc = src_[pos_++];
                            cp <<= 4u;
                            if (hc >= '0' && hc <= '9') cp |= static_cast<uint32_t>(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') cp |= static_cast<uint32_t>(hc - 'a' + 10);
                            else if (hc >= 'A' && hc <= 'F') cp |= static_cast<uint32_t>(hc - 'A' + 10);
                            else return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid hex in \\u escape"));
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else {
                            out.push_back('?');
                        }
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid escape sequence in JSON string"));
                }
            } else {
                out.push_back(c);
            }
        }
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unterminated JSON string"));
    }

    Result<bool> parse_bool() {
        if (src_.substr(pos_).starts_with("true")) {
            pos_ += 4u;
            return true;
        }
        if (src_.substr(pos_).starts_with("false")) {
            pos_ += 5u;
            return false;
        }
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Expected JSON boolean"));
    }

    Result<std::string_view> scan_number_token(bool& out_is_float) {
        const size_t start = pos_;
        out_is_float = false;
        if (!eof() && peek() == '-') {
            ++pos_;
        }
        if (eof()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Expected JSON number"));
        }
        if (peek() == '0') {
            ++pos_;
            if (!eof() && peek() >= '0' && peek() <= '9') {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Leading zero in JSON number"));
            }
        } else if (peek() >= '1' && peek() <= '9') {
            while (!eof() && peek() >= '0' && peek() <= '9') {
                ++pos_;
            }
        } else {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Malformed JSON number"));
        }
        if (!eof() && peek() == '.') {
            out_is_float = true;
            ++pos_;
            if (eof() || peek() < '0' || peek() > '9') {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing digits after decimal point"));
            }
            while (!eof() && peek() >= '0' && peek() <= '9') {
                ++pos_;
            }
        }
        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            out_is_float = true;
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) {
                ++pos_;
            }
            if (eof() || peek() < '0' || peek() > '9') {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing exponent digits"));
            }
            while (!eof() && peek() >= '0' && peek() <= '9') {
                ++pos_;
            }
        }
        return src_.substr(start, pos_ - start);
    }

    Result<uint64_t> parse_u64() {
        bool is_float = false;
        auto tok_res = scan_number_token(is_float);
        if (!tok_res.has_value()) {
            return std::unexpected(tok_res.error());
        }
        const std::string_view tok = *tok_res;
        if (is_float || tok.empty() || tok.front() == '-') {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Expected non-negative integer"));
        }
        uint64_t val = 0ULL;
        const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
        if (ec != std::errc{} || ptr != tok.data() + tok.size()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Integer out of uint64 range"));
        }
        return val;
    }

    Result<uint32_t> parse_u32() {
        auto v = parse_u64();
        if (!v.has_value()) return std::unexpected(v.error());
        if (*v > static_cast<uint64_t>(UINT32_MAX)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Integer out of uint32 range"));
        }
        return static_cast<uint32_t>(*v);
    }

    Result<double> parse_f64() {
        bool is_float = false;
        auto tok_res = scan_number_token(is_float);
        if (!tok_res.has_value()) {
            return std::unexpected(tok_res.error());
        }
        std::string tmp(*tok_res);
        char* endp = nullptr;
        const double val = std::strtod(tmp.c_str(), &endp);
        if (!endp || endp != tmp.c_str() + tmp.size() || !std::isfinite(val)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Non-finite or invalid JSON number"));
        }
        return val;
    }

    Status parse_field(std::string_view key, NetScaleLoadReport& rep) {
        if (key == "schema_version") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.schema_version = *v;
            return {};
        }
        if (key == "passed") {
            auto v = parse_bool();
            if (!v) return std::unexpected(v.error());
            rep.passed = *v;
            return {};
        }
        if (key == "outcome") {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            for (const auto o : {NetScaleLoadOutcome::Passed, NetScaleLoadOutcome::TooSlow, NetScaleLoadOutcome::Failed,
                                 NetScaleLoadOutcome::HarnessError}) {
                if (*v == to_string(o)) {
                    rep.outcome = o;
                    return {};
                }
            }
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid outcome string"));
        }
        if (key == "status") {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            if (*v != "ok" && *v != "fail") {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid status string"));
            }
            seen_status_ = true;
            status_ok_ = (*v == "ok");
            return {};
        }
        if (key == "transport") {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            rep.transport = std::move(*v);
            return {};
        }
        if (key == "profile") {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            rep.profile = std::move(*v);
            return {};
        }
        if (key == "configured_clients") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.configured_clients = *v;
            return {};
        }
        if (key == "configured_entities") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.configured_entities = *v;
            return {};
        }
        if (key == "configured_ticks") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.configured_ticks = *v;
            return {};
        }
        if (key == "ticks_executed") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.ticks_executed = *v;
            return {};
        }
        if (key == "churn_enabled") {
            auto v = parse_bool();
            if (!v) return std::unexpected(v.error());
            rep.churn_enabled = *v;
            return {};
        }
        if (key == "peak_clients") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.peak_clients = *v;
            return {};
        }
        if (key == "total_connects") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.total_connects = *v;
            return {};
        }
        if (key == "total_disconnects") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.total_disconnects = *v;
            return {};
        }
        if (key == "total_reconnects") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.total_reconnects = *v;
            return {};
        }
        if (key == "server_tick_p50_ms") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.server_tick_p50_ms = *v;
            return {};
        }
        if (key == "server_tick_p95_ms") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.server_tick_p95_ms = *v;
            return {};
        }
        if (key == "server_tick_p99_ms") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.server_tick_p99_ms = *v;
            return {};
        }
        if (key == "server_tick_max_ms") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.server_tick_max_ms = *v;
            return {};
        }
        if (key == "slowest_tick") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.slowest_tick = *v;
            return {};
        }
        if (key == "ticks_over_budget") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.ticks_over_budget = *v;
            return {};
        }
        if (key == "max_tick_p99_ms") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.max_tick_p99_ms = *v;
            return {};
        }
        if (key == "aoi_cull_ratio") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.aoi_cull_ratio = *v;
            return {};
        }
        if (key == "delta_compression_ratio") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.delta_compression_ratio = *v;
            return {};
        }
        if (key == "avg_client_tx_kbps") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.avg_client_tx_kbps = *v;
            return {};
        }
        if (key == "peak_client_tx_kbps") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.peak_client_tx_kbps = *v;
            return {};
        }
        if (key == "max_bw_kbps") {
            auto v = parse_f64();
            if (!v) return std::unexpected(v.error());
            rep.max_bw_kbps = *v;
            return {};
        }
        if (key == "bw_throttled_packets") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.bw_throttled_packets = *v;
            return {};
        }
        if (key == "lag_comp_hits_verified") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.lag_comp_hits_verified = *v;
            return {};
        }
        if (key == "lag_comp_hits_rejected") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.lag_comp_hits_rejected = *v;
            return {};
        }
        if (key == "ghost_entities_remaining") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.ghost_entities_remaining = *v;
            return {};
        }
        if (key == "leaked_client_slots") {
            auto v = parse_u32();
            if (!v) return std::unexpected(v.error());
            rep.leaked_client_slots = *v;
            return {};
        }
        if (key == "baseline_resyncs") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.baseline_resyncs = *v;
            return {};
        }
        if (key == "blackout_recoveries") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.blackout_recoveries = *v;
            return {};
        }
        if (key == "snapshots_received") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.snapshots_received = *v;
            return {};
        }
        if (key == "backward_snapshots") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.backward_snapshots = *v;
            return {};
        }
        if (key == "full_scan_fallbacks") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.full_scan_fallbacks = *v;
            return {};
        }
        if (key == "live_bytes") {
            auto v = parse_u64();
            if (!v) return std::unexpected(v.error());
            rep.live_bytes = *v;
            return {};
        }
        if (key == "failure_reason") {
            auto v = parse_string();
            if (!v) return std::unexpected(v.error());
            rep.failure_reason = std::move(*v);
            return {};
        }
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Unknown JSON key in NetScaleLoadReport: " + std::string(key)));
    }

    Status validate_report_invariants(const NetScaleLoadReport& rep) const {
        if (rep.schema_version != kNetScaleLoadSchemaVersion) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Unsupported NetScaleLoadReport schema_version"));
        }
        if (seen_status_ && (status_ok_ != rep.passed)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent status vs passed field"));
        }
        if (rep.transport != "loopback" && rep.transport != "udp") {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid transport field"));
        }
        NetworkImpairmentPreset parsed_preset{};
        if (!parse_impairment_preset(rep.profile, parsed_preset)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid profile field"));
        }
        if (rep.passed != (rep.outcome == NetScaleLoadOutcome::Passed)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent outcome vs passed field"));
        }
        if (rep.configured_clients == 0u || rep.configured_ticks == 0u) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "configured_clients and configured_ticks must be > 0"));
        }
        if (rep.ticks_executed > rep.configured_ticks ||
            (rep.ticks_executed < rep.configured_ticks && !rep.failure_reason.starts_with(kHarnessErrorPrefix))) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent ticks_executed vs configured_ticks"));
        }
        if (rep.outcome != NetScaleLoadOutcome::Passed && rep.failure_reason.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Report claims a failure without a failure_reason"));
        }
        if (rep.ticks_over_budget > rep.ticks_executed || rep.slowest_tick > rep.ticks_executed ||
            (rep.slowest_tick == 0u) != (rep.ticks_executed == 0u)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent slowest_tick or ticks_over_budget"));
        }
        if (rep.max_tick_p99_ms <= 0.0 || rep.max_bw_kbps <= 0.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_tick_p99_ms and max_bw_kbps must be > 0"));
        }
        if (rep.peak_clients > rep.configured_clients) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent peak_clients > configured_clients"));
        }
        if (rep.total_connects < static_cast<uint64_t>(rep.peak_clients)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent total_connects < peak_clients"));
        }
        if (rep.total_reconnects > rep.total_connects) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent total_reconnects > total_connects"));
        }
        if (rep.total_disconnects > rep.total_connects) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent total_disconnects > total_connects"));
        }
        if (rep.server_tick_p50_ms < 0.0 ||
            rep.server_tick_p95_ms + 1e-9 < rep.server_tick_p50_ms ||
            rep.server_tick_p99_ms + 1e-9 < rep.server_tick_p95_ms ||
            rep.server_tick_max_ms + 1e-9 < rep.server_tick_p99_ms) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Non-monotonic server tick percentiles"));
        }
        if (rep.aoi_cull_ratio < 0.0 || rep.aoi_cull_ratio > 1.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "aoi_cull_ratio out of [0, 1]"));
        }
        if (rep.delta_compression_ratio < 0.0 || rep.delta_compression_ratio > 1.0) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "delta_compression_ratio out of [0, 1]"));
        }
        if (rep.avg_client_tx_kbps < 0.0 || rep.peak_client_tx_kbps + 1e-6 < rep.avg_client_tx_kbps) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Inconsistent client tx kbps values"));
        }
        if (rep.passed) {
            if (rep.ghost_entities_remaining > 0u ||
                rep.leaked_client_slots > 0u ||
                rep.live_bytes > 0ULL ||
                rep.backward_snapshots > 0ULL ||
                rep.full_scan_fallbacks > 0ULL ||
                rep.peak_clients < rep.configured_clients ||
                rep.snapshots_received < static_cast<uint64_t>(rep.configured_clients) ||
                !rep.failure_reason.empty()) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Report claims passed=true despite failed invariants"));
            }
            if (rep.configured_entities > 0u &&
                (rep.lag_comp_hits_verified == 0ULL || rep.lag_comp_hits_rejected == 0ULL)) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Report claims passed=true despite missing lag-comp verification"));
            }
            if (rep.server_tick_p99_ms > rep.max_tick_p99_ms) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Report claims passed=true despite P99 tick budget breach"));
            }
            if (rep.peak_client_tx_kbps > rep.max_bw_kbps + 1e-6) {
                return std::unexpected(make_error(ErrorCode::InvalidArgument, "Report claims passed=true despite bandwidth budget breach"));
            }
        }
        return {};
    }

    std::string_view src_;
    size_t pos_ = 0u;
    bool seen_status_ = false;
    bool status_ok_ = false;
};

// What is known about a run before it starts.
NetScaleLoadReport describe_run(const NetScaleLoadConfig& cfg) {
    NetScaleLoadReport report{};
    report.transport = cfg.use_udp ? "udp" : "loopback";
    report.profile = std::string(to_string(cfg.profile));
    report.configured_clients = cfg.client_count;
    report.configured_entities = cfg.extra_world_entities;
    report.configured_ticks = cfg.ticks;
    report.churn_enabled = cfg.enable_churn;
    report.max_tick_p99_ms = cfg.max_tick_p99_ms;
    report.max_bw_kbps = cfg.max_bw_kbps;
    return report;
}

} // namespace

std::string_view to_string(NetScaleLoadOutcome outcome) noexcept {
    switch (outcome) {
        case NetScaleLoadOutcome::Passed: return "passed";
        case NetScaleLoadOutcome::TooSlow: return "too_slow";
        case NetScaleLoadOutcome::Failed: return "failed";
        case NetScaleLoadOutcome::HarnessError: return "harness_error";
    }
    return "harness_error";
}

double default_scale_load_tick_limit_ms() noexcept {
#if defined(NDEBUG)
    return core::is_compiled_with_sanitizer() ? 150.0 : 25.0;
#else
    return 150.0;
#endif
}

NetScaleLoadReport make_net_scale_load_error_report(const NetScaleLoadConfig& cfg, std::string_view error) {
    NetScaleLoadReport report = describe_run(cfg);
    report.outcome = NetScaleLoadOutcome::HarnessError;
    report.failure_reason = std::string(kHarnessErrorPrefix) + std::string(error);
    return report;
}

Status validate_net_scale_load_config(const NetScaleLoadConfig& cfg) {
    if (cfg.client_count == 0u || cfg.client_count > 512u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "client_count must be in [1, 512]"));
    }
    if (cfg.extra_world_entities > 8192u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "extra_world_entities must be <= 8192"));
    }
    if (cfg.ticks < 20u || cfg.ticks > 10000u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "ticks must be in [20, 10000]"));
    }
    if (cfg.shard_count == 0u || cfg.shard_count > 64u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "shard_count must be in [1, 64]"));
    }
    if (!std::isfinite(cfg.tick_rate_hz) || cfg.tick_rate_hz < 5.0f || cfg.tick_rate_hz > 120.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "tick_rate_hz must be in [5, 120]"));
    }
    if (!std::isfinite(cfg.max_tick_p99_ms) || cfg.max_tick_p99_ms <= 0.0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_tick_p99_ms must be > 0 and finite"));
    }
    if (!std::isfinite(cfg.max_bw_kbps) || cfg.max_bw_kbps < 4.0 || cfg.max_bw_kbps > 100000.0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_bw_kbps must be in [4, 100000]"));
    }
    if (!std::isfinite(cfg.max_lag_comp_rewind_sec) || cfg.max_lag_comp_rewind_sec <= 0.0 ||
        cfg.max_lag_comp_rewind_sec > 5.0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "max_lag_comp_rewind_sec must be in (0, 5]"));
    }
    if (!std::isfinite(cfg.min_aoi_cull_ratio) || cfg.min_aoi_cull_ratio < 0.0 || cfg.min_aoi_cull_ratio > 1.0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "min_aoi_cull_ratio must be in [0, 1]"));
    }
    return {};
}

Result<NetScaleLoadReport> run_net_scale_load(const NetScaleLoadConfig& cfg) {
    if (auto vst = validate_net_scale_load_config(cfg); !vst) {
        return std::unexpected(vst.error());
    }

    const NetworkImpairmentProfile active_profile =
        cfg.has_custom_impairment
            ? cfg.custom_impairment
            : make_impairment_profile(cfg.profile, cfg.seed);

    NetScaleLoadReport report = describe_run(cfg);

    std::string harness_error; // ends the run early, but what was measured until then is kept
    std::vector<double> tick_durations_ms;
    tick_durations_ms.reserve(cfg.ticks);
    uint64_t total_snapshots_rx = 0ULL;
    uint64_t total_backward_snaps = 0ULL;
    uint64_t client_blackout_recoveries = 0ULL;
    uint64_t client_baseline_resyncs = 0ULL;
    uint64_t lag_verified = 0ULL;
    uint64_t lag_rejected = 0ULL;
    uint64_t lag_valid_failures = 0ULL;
    bool adversarial_false_positive = false;
    bool blackout_wave_executed = false;
    bool global_blackout_executed = false;

    DedicatedServerStats final_stats{};
    uint32_t ghost_remaining = 0u;
    uint32_t leaked_slots = 0u;

    {
        const double step_dt = 1.0 / static_cast<double>(cfg.tick_rate_hz);
        const double total_sim_sec = static_cast<double>(cfg.ticks) * step_dt;
        const bool global_blackout = (active_profile.blackout_start_sec >= 0.0 &&
                                      active_profile.blackout_duration_sec > 0.0);
        global_blackout_executed = global_blackout;

        DedicatedServerConfig scfg{};
        scfg.use_udp = cfg.use_udp;
        scfg.use_simulated_impairment_clock = true;
        scfg.port = 0u;
        scfg.shard_count = cfg.shard_count;
        scfg.max_clients = std::max<uint32_t>(128u, cfg.client_count + 32u);
        scfg.tick_rate_hz = cfg.tick_rate_hz;
        scfg.client_budget_kbps = cfg.max_bw_kbps;
        scfg.heartbeat_timeout_sec = global_blackout
                                         ? std::max(5.0, active_profile.blackout_duration_sec + 2.5)
                                         : 1.25;
        scfg.reconnect_grace_sec = 0.75;
        scfg.default_interp_delay_sec = 0.05;
        scfg.max_lag_comp_rewind_sec = cfg.max_lag_comp_rewind_sec;
        scfg.world_min = cfg.world_min;
        scfg.world_max = cfg.world_max;
        scfg.ghost_border = 8.0f;
        scfg.aoi_cell_size = cfg.aoi_cell_size;
        scfg.aoi_near_radius = cfg.aoi_near_radius;
        scfg.aoi_mid_radius = cfg.aoi_mid_radius;
        scfg.aoi_far_radius = cfg.aoi_far_radius;
        scfg.client_view_radius = cfg.client_view_radius;
        scfg.entity_interest_radius = cfg.client_view_radius;
        scfg.spread_client_spawns = true;
        scfg.worker_threads = cfg.worker_threads;
        scfg.require_match_token = true;
        scfg.token_secret = "stratum-scale-load-secret";
        scfg.extra_world_entities = 0u;
        scfg.loopback_bot_count = 0u;
        NetworkImpairmentProfile srv_profile = active_profile;
        if (srv_profile.bandwidth_kbps > 0.0) {
            // Scale aggregate server NIC link cap by client_count while keeping full
            // latency, jitter, burst loss, reorder, duplication, MTU, and per-client kbps budgets!
            srv_profile.bandwidth_kbps *= static_cast<double>(std::max<uint32_t>(1u, cfg.client_count));
        }
        scfg.impairment_profile = srv_profile;

        DedicatedServer srv;
        if (auto ist = srv.init(scfg); !ist) {
            return make_net_scale_load_error_report(cfg, "server start: " + ist.error().message);
        }

        // Spawn ambient world entities: 50% static props, 50% moving NPCs spread across world.
        std::vector<uint32_t> ambient_net_ids;
        std::vector<uint32_t> moving_ambient_ids;
        ambient_net_ids.reserve(cfg.extra_world_entities);
        moving_ambient_ids.reserve(cfg.extra_world_entities / 2u + 1u);

        const float span_x = std::max(1.0f, (cfg.world_max.x - cfg.world_min.x) - 24.0f);
        const float span_z = std::max(1.0f, (cfg.world_max.z - cfg.world_min.z) - 24.0f);
        for (uint32_t ei = 0u; ei < cfg.extra_world_entities; ++ei) {
            const float fx = static_cast<float>((ei * 73u + 19u) % 997u) / 997.0f;
            const float fz = static_cast<float>((ei * 137u + 41u) % 991u) / 991.0f;
            const Float3 pos{
                cfg.world_min.x + 12.0f + fx * span_x,
                1.0f,
                cfg.world_min.z + 12.0f + fz * span_z
            };
            const bool is_moving = ((ei & 1u) == 0u);
            const Float3 vel = is_moving
                                   ? Float3{
                                         ((ei & 2u) == 0u ? 1.0f : -1.0f) * (3.0f + static_cast<float>(ei % 4u)),
                                         0.0f,
                                         ((ei & 4u) == 0u ? 1.0f : -1.0f) * (2.0f + static_cast<float>((ei + 1u) % 3u))
                                     }
                                   : Float3{0.0f, 0.0f, 0.0f};
            const uint32_t nid = 50000u + ei;
            if (auto sres = srv.spawn_world_entity(nid, pos, vel, 0.85f, 0u); sres.has_value()) {
                ambient_net_ids.push_back(*sres);
                if (is_moving) {
                    moving_ambient_ids.push_back(*sres);
                }
            }
        }

        enum class ClientChurnState : uint8_t {
            Active = 0,
            CleanOffline = 1,
            SilentTimeout = 2,
            Blackout = 3
        };

        struct HarnessClient {
            uint32_t slot_idx = 0u;
            uint32_t player_id = 0u;
            uint32_t port_generation = 0u;
            std::unique_ptr<ITransport> transport;
            ImpairedTransport* impaired = nullptr;
            DedicatedServerClient client;
            MatchToken token{};
            uint16_t input_seq = 1u;
            uint32_t max_tick_seen = 0u;
            bool ever_connected = false;
            ClientChurnState churn_state = ClientChurnState::Active;
            uint32_t state_resume_tick = 0u;
            bool awaiting_blackout_resync = false;
            uint32_t pre_blackout_tick = 0u;
            bool awaiting_global_blackout_resync = false;
            uint32_t pre_global_blackout_tick = 0u;
        };

        MatchTokenSigner signer(scfg.token_secret);
        const NetAddress srv_addr = srv.server_address();
        auto hub = srv.loopback_hub();
        uint16_t next_loopback_port = 21000u;

        auto make_client_transport = [&](uint32_t slot_idx, uint32_t gen, double sim_now,
                                         ImpairedTransport*& out_imp) -> Result<std::unique_ptr<ITransport>> {
            out_imp = nullptr;
            std::unique_ptr<ITransport> base;
            if (cfg.use_udp) {
                auto udp = std::make_unique<UdpTransport>();
                if (auto bst = udp->bind(NetAddress::loopback_v4(0u)); !bst) {
                    return std::unexpected(bst.error());
                }
                base = std::move(udp);
            } else {
                const uint16_t lport = next_loopback_port++;
                if (next_loopback_port >= 60000u) {
                    next_loopback_port = 21000u;
                }
                base = hub->create_endpoint(NetAddress::loopback_v4(lport), LoopbackConfig{});
            }

            NetworkImpairmentProfile cprof = active_profile;
            cprof.seed = active_profile.seed ^
                         (static_cast<uint64_t>(slot_idx + 1u) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(gen + 1u) * 0xbf58476d1ce4e5b9ULL);
            auto imp = std::make_unique<ImpairedTransport>(
                std::move(base), cprof, ImpairmentClockMode::Simulated);
            imp->set_time(sim_now);
            out_imp = imp.get();
            return std::unique_ptr<ITransport>(std::move(imp));
        };

        std::vector<std::unique_ptr<HarnessClient>> clients;
        clients.reserve(cfg.client_count);

        for (uint32_t ci = 0u; ci < cfg.client_count; ++ci) {
            auto hc = std::make_unique<HarnessClient>();
            hc->slot_idx = ci;
            hc->player_id = 10000u + ci;
            hc->token.session_id = srv.session_id();
            hc->token.issued_at_ms = 1000ULL;
            hc->token.expires_at_ms = 6000000ULL;
            hc->token.player_id = hc->player_id;
            hc->token.shard_id = ci % scfg.shard_count;
            hc->token.skill_rating = 1200u;
            hc->token.region = scfg.region;
            signer.sign(hc->token);

            auto tr_res = make_client_transport(ci, hc->port_generation, 0.0, hc->impaired);
            if (!tr_res.has_value()) {
                harness_error = "connection of client " + std::to_string(ci) + ": " + tr_res.error().message;
                break;
            }
            hc->transport = std::move(*tr_res);
            (void)hc->client.connect_with_token(hc->token, srv_addr, *hc->transport, 0.0);
            hc->impaired->pump(0.0);
            clients.push_back(std::move(hc));
        }

        const uint32_t clean_wave1_tick = std::max<uint32_t>(26u, cfg.ticks / 6u);
        const uint32_t timeout_wave_tick = std::max<uint32_t>(32u, cfg.ticks / 4u);
        const uint32_t blackout_wave_tick = std::max<uint32_t>(22u, cfg.ticks / 8u);
        const double cohort_blackout_sec = (total_sim_sec >= 5.5) ? 3.1 : std::max(0.6, total_sim_sec * 0.32);
        const uint32_t blackout_ticks = static_cast<uint32_t>(std::ceil(cohort_blackout_sec / step_dt));
        const uint32_t clean_wave2_tick = std::max<uint32_t>(clean_wave1_tick + 30u, (cfg.ticks * 3u) / 5u);

        const uint32_t cohort_size = std::max<uint32_t>(1u, cfg.client_count / 10u);
        const double global_bo_end = global_blackout
                                         ? (active_profile.blackout_start_sec + active_profile.blackout_duration_sec)
                                         : -1.0;
        bool clean_wave1_fired = false;
        bool timeout_wave_fired = false;
        bool blackout_wave_fired = false;
        bool clean_wave2_fired = false;

        for (uint32_t tick_idx = 1u; tick_idx <= cfg.ticks && harness_error.empty(); ++tick_idx) {
            const double sim_now = static_cast<double>(tick_idx) * step_dt;

            // Keep ambient moving entities patrolling inside world bounds so they stay in AOI space.
            for (uint32_t anid : moving_ambient_ids) {
                if (ShardEntityRecord* rec = srv.shards().find_authoritative_entity(anid)) {
                    if (rec->position.x < cfg.world_min.x + 12.0f || rec->position.x > cfg.world_max.x - 12.0f) {
                        rec->velocity.x = -rec->velocity.x;
                    }
                    if (rec->position.z < cfg.world_min.z + 12.0f || rec->position.z > cfg.world_max.z - 12.0f) {
                        rec->velocity.z = -rec->velocity.z;
                    }
                }
            }

            // Trigger rolling churn events once full peak client roster has connected (or safety fallback tick).
            const bool peak_ready = (srv.stats().peak_clients >= cfg.client_count) || (tick_idx >= 36u);
            if (cfg.enable_churn && cfg.client_count >= 4u && peak_ready) {
                // Cohort A: Clean disconnect & fresh-port reconnect (Wave 1)
                if (!clean_wave1_fired && tick_idx >= clean_wave1_tick && tick_idx + 22u < cfg.ticks) {
                    clean_wave1_fired = true;
                    for (uint32_t ci = 0u; ci < cohort_size && ci < cfg.client_count; ++ci) {
                        auto& hc = *clients[ci];
                        if (hc.churn_state == ClientChurnState::Active && hc.client.is_connected()) {
                            hc.impaired->set_profile(NetworkImpairmentProfile{});
                            (void)hc.client.disconnect(*hc.transport);
                            hc.impaired->pump(sim_now);
                            hc.transport->close();
                            hc.client.clear_local_state();
                            hc.max_tick_seen = 0u;
                            hc.churn_state = ClientChurnState::CleanOffline;
                            hc.state_resume_tick = tick_idx + 10u;
                        }
                    }
                }

                // Cohort B: Sudden silent timeout drop (half reconnect in grace, half reap then reconnect)
                if (!global_blackout && !timeout_wave_fired && tick_idx >= timeout_wave_tick && tick_idx + 48u < cfg.ticks) {
                    timeout_wave_fired = true;
                    const uint32_t start_b = cohort_size;
                    const uint32_t end_b = std::min<uint32_t>(cfg.client_count, start_b + cohort_size);
                    for (uint32_t ci = start_b; ci < end_b; ++ci) {
                        auto& hc = *clients[ci];
                        if (hc.churn_state == ClientChurnState::Active && hc.client.is_connected()) {
                            hc.transport->close();
                            hc.client.clear_local_state();
                            hc.max_tick_seen = 0u;
                            hc.churn_state = ClientChurnState::SilentTimeout;
                            const bool reconnect_in_grace = ((ci - start_b) % 2u == 0u);
                            // heartbeat_timeout=1.25s (25 ticks), grace=0.75s (15 ticks)
                            hc.state_resume_tick = tick_idx + (reconnect_in_grace ? 30u : 46u);
                        }
                    }
                }

                // Cohort C: 3.1s client network blackout + full resync recovery
                if (!global_blackout && !blackout_wave_fired && tick_idx >= blackout_wave_tick &&
                    tick_idx + blackout_ticks + 22u <= cfg.ticks) {
                    blackout_wave_fired = true;
                    blackout_wave_executed = true;
                    const uint32_t start_c = std::min<uint32_t>(cfg.client_count, cohort_size * 2u);
                    const uint32_t end_c = std::min<uint32_t>(cfg.client_count, start_c + cohort_size);
                    for (uint32_t ci = start_c; ci < end_c; ++ci) {
                        auto& hc = *clients[ci];
                        if (hc.churn_state == ClientChurnState::Active && hc.client.is_connected()) {
                            hc.pre_blackout_tick = hc.client.last_server_tick();
                            hc.impaired->trigger_blackout(cohort_blackout_sec);
                            hc.churn_state = ClientChurnState::Blackout;
                            hc.state_resume_tick = tick_idx + blackout_ticks + 1u;
                            hc.awaiting_blackout_resync = true;
                        }
                    }
                }

                // Cohort D: Second rolling clean disconnect/reconnect wave
                if (!clean_wave2_fired && tick_idx >= clean_wave2_tick && tick_idx + 20u < cfg.ticks) {
                    clean_wave2_fired = true;
                    const uint32_t start_d = std::min<uint32_t>(cfg.client_count, cohort_size * 3u);
                    const uint32_t end_d = std::min<uint32_t>(cfg.client_count, start_d + cohort_size);
                    for (uint32_t ci = start_d; ci < end_d; ++ci) {
                        auto& hc = *clients[ci];
                        if (hc.churn_state == ClientChurnState::Active && hc.client.is_connected()) {
                            hc.impaired->set_profile(NetworkImpairmentProfile{});
                            (void)hc.client.disconnect(*hc.transport);
                            hc.impaired->pump(sim_now);
                            hc.transport->close();
                            hc.client.clear_local_state();
                            hc.max_tick_seen = 0u;
                            hc.churn_state = ClientChurnState::CleanOffline;
                            hc.state_resume_tick = tick_idx + 8u;
                        }
                    }
                }
            }

            // Step all clients
            for (auto& hc_ptr : clients) {
                HarnessClient& hc = *hc_ptr;

                if (hc.churn_state == ClientChurnState::CleanOffline ||
                    hc.churn_state == ClientChurnState::SilentTimeout) {
                    if (tick_idx >= hc.state_resume_tick) {
                        ++hc.port_generation;
                        auto tr_res = make_client_transport(hc.slot_idx, hc.port_generation, sim_now, hc.impaired);
                        if (!tr_res.has_value()) {
                            harness_error = "reconnection of client " + std::to_string(hc.slot_idx) + ": " +
                                            tr_res.error().message;
                            break;
                        }
                        hc.transport = std::move(*tr_res);
                        hc.churn_state = ClientChurnState::Active;
                        (void)hc.client.connect_with_token(hc.token, srv_addr, *hc.transport, sim_now);
                        hc.impaired->pump(sim_now);
                    }
                    continue;
                }

                if (hc.churn_state == ClientChurnState::Blackout) {
                    hc.impaired->pump(sim_now);
                    if (tick_idx >= hc.state_resume_tick) {
                        hc.impaired->clear_blackout();
                        hc.churn_state = ClientChurnState::Active;
                        // Re-establish session (in case blackout exceeded heartbeat timeout) & force full resync.
                        ++hc.port_generation;
                        hc.transport->close();
                        hc.client.clear_local_state();
                        hc.max_tick_seen = 0u;
                        auto tr_res = make_client_transport(hc.slot_idx, hc.port_generation, sim_now, hc.impaired);
                        if (!tr_res.has_value()) {
                            harness_error = "reconnection of client " + std::to_string(hc.slot_idx) + ": " +
                                            tr_res.error().message;
                            break;
                        }
                        hc.transport = std::move(*tr_res);
                        (void)hc.client.connect_with_token(hc.token, srv_addr, *hc.transport, sim_now);
                        hc.impaired->pump(sim_now);
                    }
                    continue;
                }

                hc.impaired->pump(sim_now);
                const uint64_t prev_snaps = hc.client.snapshots_received();
                hc.client.poll(*hc.transport, sim_now);
                if (hc.client.is_connected()) {
                    hc.ever_connected = true;
                }
                if (hc.client.snapshots_received() > prev_snaps) {
                    total_snapshots_rx += (hc.client.snapshots_received() - prev_snaps);
                    if (hc.client.last_server_tick() < hc.max_tick_seen) {
                        ++total_backward_snaps;
                    } else {
                        hc.max_tick_seen = hc.client.last_server_tick();
                    }
                    if (hc.client.last_snapshot_was_full_resync()) {
                        ++client_baseline_resyncs;
                    }
                    if (hc.awaiting_blackout_resync &&
                        hc.client.last_server_tick() > hc.pre_blackout_tick) {
                        hc.awaiting_blackout_resync = false;
                        ++client_blackout_recoveries;
                    }
                    if (hc.awaiting_global_blackout_resync &&
                        hc.client.last_server_tick() > hc.pre_global_blackout_tick &&
                        hc.client.last_snapshot_was_full_resync()) {
                        hc.awaiting_global_blackout_resync = false;
                        ++client_blackout_recoveries;
                    }
                }

                // Track global blackout recovery (Blackout3s profile)
                if (global_blackout) {
                    if (!hc.awaiting_global_blackout_resync &&
                        sim_now >= active_profile.blackout_start_sec &&
                        sim_now < global_bo_end &&
                        hc.client.is_connected()) {
                        hc.awaiting_global_blackout_resync = true;
                        hc.pre_global_blackout_tick = hc.client.last_server_tick();
                    } else if (hc.awaiting_global_blackout_resync &&
                               sim_now >= global_bo_end + step_dt &&
                               hc.client.is_connected() &&
                               (tick_idx % 3u) == (hc.slot_idx % 3u)) {
                        (void)hc.client.request_resync(*hc.transport, sim_now);
                    }
                }

                if (!hc.client.is_connected()) {
                    if ((tick_idx % 2u) == (hc.slot_idx % 2u)) {
                        (void)hc.client.connect_with_token(hc.token, srv_addr, *hc.transport, sim_now);
                    }
                } else {
                    if ((tick_idx % 4u) == (hc.slot_idx % 4u)) {
                        (void)hc.client.send_heartbeat(*hc.transport, sim_now);
                    }
                    ClientInputCmd cmd{};
                    cmd.input_seq = hc.input_seq++;
                    cmd.client_tick = tick_idx;
                    const float angle = static_cast<float>(sim_now) * 0.9f + static_cast<float>(hc.slot_idx) * 0.37f;
                    cmd.move_x = 6.0f * std::cos(angle);
                    cmd.move_y = 0.0f;
                    cmd.move_z = 6.0f * std::sin(angle);
                    cmd.dt = static_cast<float>(step_dt);
                    (void)hc.client.send_input(cmd, *hc.transport);
                }
                hc.impaired->pump(sim_now);
            }

            if (!harness_error.empty()) {
                break;
            }

            if (cfg.use_udp) {
                std::this_thread::yield();
            }

            // Measure authoritative server tick wall-clock latency
            const auto t0 = std::chrono::steady_clock::now();
            srv.tick(step_dt);
            const auto t1 = std::chrono::steady_clock::now();
            const double tick_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            tick_durations_ms.push_back(tick_ms);

            // Authoritative server-side lag-compensated combat hit validation (positive + adversarial rejection)
            if (tick_idx >= 12u && (tick_idx % 4u) == 0u && !moving_ambient_ids.empty()) {
                const uint32_t target_id = moving_ambient_ids[(tick_idx / 4u) % moving_ambient_ids.size()];
                const double sim_rtt = 0.120; // 120ms RTT
                const double interp_d = 0.050;
                const double rewind_sec = sim_rtt * 0.5 + interp_d;
                HistoricalPose hp{};
                if (srv.lag_comp().sample_pose_strict(target_id, srv.now_sec() - rewind_sec, hp)) {
                    const Vec3 tp(hp.position);
                    const Vec3 origin = tp + Vec3(0.0f, 0.0f, -10.0f);
                    const Vec3 dir = normalize(tp - origin);

                    // 1. Valid lag-compensated hit (alternating exact raycast and swept sphere)
                    LagCompHitRequest valid_req{};
                    valid_req.origin = origin;
                    valid_req.direction = dir;
                    valid_req.max_dist = 30.0f;
                    valid_req.hit_radius = ((tick_idx % 8u) == 0u) ? 0.25f : 0.0f;
                    valid_req.expected_target_net_id = target_id;
                    valid_req.client_rtt_sec = sim_rtt;
                    valid_req.interp_delay_sec = interp_d;
                    const LagCompHitResult vres = srv.verify_lag_compensated_hit(valid_req);
                    if (vres.hit && vres.hit_net_id == target_id) {
                        ++lag_verified;
                    } else {
                        ++lag_valid_failures;
                    }

                    // 2. Adversarial / invalid hit (rotates through miss, future, expired, NaN)
                    LagCompHitRequest bad_req = valid_req;
                    const uint32_t bad_kind = (tick_idx / 4u) % 4u;
                    if (bad_kind == 0u) {
                        bad_req.direction = Vec3(0.0f, 1.0f, 0.0f); // clean miss
                    } else if (bad_kind == 1u) {
                        bad_req.use_shot_time = true;
                        bad_req.shot_time_sec = srv.now_sec() + 0.5; // future timestamp
                    } else if (bad_kind == 2u) {
                        bad_req.use_shot_time = true;
                        bad_req.shot_time_sec = srv.now_sec() - (cfg.max_lag_comp_rewind_sec + 1.0); // expired
                    } else {
                        bad_req.origin = Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f); // NaN
                    }
                    const LagCompHitResult bres = srv.verify_lag_compensated_hit(bad_req);
                    if (!bres.hit) {
                        ++lag_rejected;
                    } else {
                        adversarial_false_positive = true;
                    }
                }
            }
        }

        // Capture active-phase telemetry before teardown
        const DedicatedServerStats active_stats = srv.stats();

        // Cleanly disconnect all remaining clients & verify 0 ghosts / 0 leaked client slots
        for (auto& hc_ptr : clients) {
            HarnessClient& hc = *hc_ptr;
            if (hc.transport && hc.transport->is_open()) {
                hc.impaired->clear_blackout();
                hc.impaired->set_profile(NetworkImpairmentProfile{});
                hc.client.poll(*hc.transport, srv.now_sec());
                if (hc.client.is_connected()) {
                    (void)hc.client.disconnect(*hc.transport);
                    hc.impaired->pump(srv.now_sec());
                }
            }
        }

        if (srv.impaired_transport() != nullptr) {
            srv.impaired_transport()->clear_blackout();
            srv.impaired_transport()->set_profile(NetworkImpairmentProfile{});
        }

        // Drain disconnects, timeout any clients that lost their Disconnect packet, and reap grace timers
        const uint32_t max_drain_ticks = static_cast<uint32_t>(
            std::ceil((scfg.heartbeat_timeout_sec + scfg.reconnect_grace_sec + 0.5) / step_dt));
        for (uint32_t dtick = 0u; dtick < max_drain_ticks; ++dtick) {
            if (cfg.use_udp) {
                std::this_thread::yield();
            }
            srv.tick(step_dt);
            if (srv.stats().active_clients == 0u &&
                srv.shards().total_authoritative_count() <= static_cast<uint32_t>(ambient_net_ids.size())) {
                break;
            }
        }

        // Remove our seeded ambient world entities; anything remaining in shards/physics/lag_comp is a ghost!
        for (uint32_t anid : ambient_net_ids) {
            (void)srv.remove_world_entity(anid);
        }
        // Step one final tick to flush shard ghost borders after ambient removal.
        srv.tick(step_dt);

        final_stats = srv.stats();
        // Preserve active-phase average/peak TX kbps & AOI/delta stats
        final_stats.avg_client_kbps = active_stats.avg_client_kbps;
        final_stats.peak_client_kbps = active_stats.peak_client_kbps;
        final_stats.aoi_total_pairs = active_stats.aoi_total_pairs;
        final_stats.aoi_culled_pairs = active_stats.aoi_culled_pairs;
        final_stats.full_scan_fallbacks = active_stats.full_scan_fallbacks;
        final_stats.bw_throttled_packets = active_stats.bw_throttled_packets;
        final_stats.full_state_equivalent_bytes = active_stats.full_state_equivalent_bytes;
        final_stats.delta_encoded_bytes = active_stats.delta_encoded_bytes;

        const uint32_t rem_auth = srv.shards().total_authoritative_count();
        const uint32_t rem_ghost = srv.shards().total_ghost_count();
        const uint32_t rem_phys = static_cast<uint32_t>(srv.physics_body_count());
        const uint32_t rem_lag = static_cast<uint32_t>(srv.lag_comp().tracked_entity_count());
        ghost_remaining = std::max({rem_auth, rem_ghost, rem_phys, rem_lag});
        leaked_slots = final_stats.active_clients + static_cast<uint32_t>(srv.interest().client_count());

        for (auto& hc_ptr : clients) {
            if (hc_ptr->transport) {
                hc_ptr->transport->close();
            }
        }
        clients.clear();
        srv.shutdown();
    }

    report.ticks_executed = static_cast<uint32_t>(tick_durations_ms.size());
    // Before the percentiles, which sort the samples.
    if (const auto slowest = std::ranges::max_element(tick_durations_ms); slowest != tick_durations_ms.end()) {
        report.server_tick_max_ms = *slowest;
        report.slowest_tick = static_cast<uint32_t>(slowest - tick_durations_ms.begin()) + 1u;
    }
    report.ticks_over_budget = static_cast<uint32_t>(
        std::ranges::count_if(tick_durations_ms, [&](double ms) { return ms > cfg.max_tick_p99_ms; }));
    report.peak_clients = final_stats.peak_clients;
    report.total_connects = final_stats.total_connects;
    report.total_disconnects = final_stats.total_disconnects;
    report.total_reconnects = final_stats.total_reconnects;
    report.server_tick_p50_ms = compute_percentile_ms(tick_durations_ms, 0.50);
    report.server_tick_p95_ms = compute_percentile_ms(tick_durations_ms, 0.95);
    report.server_tick_p99_ms = compute_percentile_ms(tick_durations_ms, 0.99);
    report.aoi_cull_ratio = (final_stats.aoi_total_pairs > 0ULL)
                                ? std::clamp(
                                      static_cast<double>(final_stats.aoi_culled_pairs) /
                                          static_cast<double>(final_stats.aoi_total_pairs),
                                      0.0, 1.0)
                                : 0.0;
    report.delta_compression_ratio =
        (final_stats.full_state_equivalent_bytes > 0ULL)
            ? std::clamp(
                  1.0 - (static_cast<double>(final_stats.delta_encoded_bytes) /
                         static_cast<double>(final_stats.full_state_equivalent_bytes)),
                  0.0, 1.0)
            : 0.0;
    report.avg_client_tx_kbps = final_stats.avg_client_kbps;
    report.peak_client_tx_kbps = final_stats.peak_client_kbps;
    report.bw_throttled_packets = final_stats.bw_throttled_packets;
    report.lag_comp_hits_verified = lag_verified;
    report.lag_comp_hits_rejected = lag_rejected;
    report.ghost_entities_remaining = ghost_remaining;
    report.leaked_client_slots = leaked_slots;
    report.baseline_resyncs = std::max(final_stats.reconnect_resyncs, client_baseline_resyncs);
    report.blackout_recoveries = client_blackout_recoveries;
    report.snapshots_received = total_snapshots_rx;
    report.backward_snapshots = total_backward_snaps;
    report.full_scan_fallbacks = final_stats.full_scan_fallbacks;
    report.live_bytes = MemoryTracker::total_live_bytes();

    // Evaluate pass/fail gates
    std::vector<std::string> failures;
    if (!harness_error.empty()) {
        failures.push_back(std::string(kHarnessErrorPrefix) + harness_error);
    }
    if (report.live_bytes != 0ULL) {
        failures.push_back("memory_leak: live_bytes=" + std::to_string(report.live_bytes));
    }
    if (report.ghost_entities_remaining != 0u) {
        failures.push_back("ghost_entities_remaining=" + std::to_string(report.ghost_entities_remaining));
    }
    if (report.leaked_client_slots != 0u) {
        failures.push_back("leaked_client_slots=" + std::to_string(report.leaked_client_slots));
    }
    if (report.backward_snapshots != 0ULL) {
        failures.push_back("backward_snapshots=" + std::to_string(report.backward_snapshots));
    }
    if (report.peak_client_tx_kbps > cfg.max_bw_kbps + 1e-6) {
        failures.push_back("peak_client_tx_kbps=" + format_double(report.peak_client_tx_kbps) +
                           " > cap=" + format_double(cfg.max_bw_kbps));
    }
    if (report.full_scan_fallbacks != 0ULL) {
        failures.push_back("full_scan_fallbacks=" + std::to_string(report.full_scan_fallbacks));
    }
    // A run that was cut short cannot have reached these.
    if (harness_error.empty()) {
        if (report.peak_clients < cfg.client_count) {
            failures.push_back("peak_clients=" + std::to_string(report.peak_clients) +
                               " < expected=" + std::to_string(cfg.client_count));
        }
        if (cfg.min_aoi_cull_ratio > 0.0 && report.aoi_cull_ratio < cfg.min_aoi_cull_ratio) {
            failures.push_back("aoi_cull_ratio=" + format_double(report.aoi_cull_ratio) +
                               " < min=" + format_double(cfg.min_aoi_cull_ratio));
        }
        if (cfg.extra_world_entities > 0u &&
            (report.lag_comp_hits_verified == 0ULL || report.lag_comp_hits_rejected == 0ULL ||
             lag_valid_failures > 0ULL || adversarial_false_positive)) {
            failures.push_back("lag_comp_validation_failed: verified=" + std::to_string(report.lag_comp_hits_verified) +
                               " missed=" + std::to_string(lag_valid_failures) +
                               " rejected=" + std::to_string(report.lag_comp_hits_rejected) +
                               " wrongly_accepted=" + (adversarial_false_positive ? "true" : "false"));
        }
        if (report.snapshots_received < static_cast<uint64_t>(cfg.client_count)) {
            failures.push_back("insufficient_snapshots_received=" + std::to_string(report.snapshots_received));
        }
        if ((blackout_wave_executed || global_blackout_executed) && report.blackout_recoveries == 0ULL) {
            failures.push_back("blackout_recoveries=0");
        }
    }
    const bool functional_fault = failures.size() > (harness_error.empty() ? 0u : 1u);
    if (report.server_tick_p99_ms > cfg.max_tick_p99_ms) {
        failures.push_back("server_tick_p99_ms=" + format_double(report.server_tick_p99_ms) +
                           " > max=" + format_double(cfg.max_tick_p99_ms) + " (" +
                           std::to_string(report.ticks_over_budget) + " of " + std::to_string(report.ticks_executed) +
                           " ticks over it, slowest " + format_double(report.server_tick_max_ms) + " ms at tick " +
                           std::to_string(report.slowest_tick) + ")");
    }

    report.passed = failures.empty();
    report.outcome = report.passed             ? NetScaleLoadOutcome::Passed
                     : functional_fault        ? NetScaleLoadOutcome::Failed
                     : !harness_error.empty()  ? NetScaleLoadOutcome::HarnessError
                                               : NetScaleLoadOutcome::TooSlow;
    for (const std::string& f : failures) {
        if (!report.failure_reason.empty()) report.failure_reason += "; ";
        report.failure_reason += f;
    }

    return report;
}

std::string net_scale_load_report_to_json(const NetScaleLoadReport& report, int indent) {
    const int ind = std::clamp(indent, 0, 8);
    const std::string nl = (ind > 0) ? "\n" : "";
    const std::string pad = (ind > 0) ? std::string(static_cast<size_t>(ind), ' ') : std::string();
    const std::string sp = (ind > 0) ? " " : "";

    std::ostringstream oss;
    oss << "{" << nl;
    oss << pad << "\"schema_version\":" << sp << report.schema_version << "," << nl;
    oss << pad << "\"status\":" << sp << json_escape(report.passed ? "ok" : "fail") << "," << nl;
    oss << pad << "\"passed\":" << sp << (report.passed ? "true" : "false") << "," << nl;
    oss << pad << "\"outcome\":" << sp << json_escape(to_string(report.outcome)) << "," << nl;
    oss << pad << "\"transport\":" << sp << json_escape(report.transport) << "," << nl;
    oss << pad << "\"profile\":" << sp << json_escape(report.profile) << "," << nl;
    oss << pad << "\"configured_clients\":" << sp << report.configured_clients << "," << nl;
    oss << pad << "\"configured_entities\":" << sp << report.configured_entities << "," << nl;
    oss << pad << "\"configured_ticks\":" << sp << report.configured_ticks << "," << nl;
    oss << pad << "\"ticks_executed\":" << sp << report.ticks_executed << "," << nl;
    oss << pad << "\"churn_enabled\":" << sp << (report.churn_enabled ? "true" : "false") << "," << nl;
    oss << pad << "\"peak_clients\":" << sp << report.peak_clients << "," << nl;
    oss << pad << "\"total_connects\":" << sp << report.total_connects << "," << nl;
    oss << pad << "\"total_disconnects\":" << sp << report.total_disconnects << "," << nl;
    oss << pad << "\"total_reconnects\":" << sp << report.total_reconnects << "," << nl;
    oss << pad << "\"server_tick_p50_ms\":" << sp << format_double(report.server_tick_p50_ms) << "," << nl;
    oss << pad << "\"server_tick_p95_ms\":" << sp << format_double(report.server_tick_p95_ms) << "," << nl;
    oss << pad << "\"server_tick_p99_ms\":" << sp << format_double(report.server_tick_p99_ms) << "," << nl;
    oss << pad << "\"server_tick_max_ms\":" << sp << format_double(report.server_tick_max_ms) << "," << nl;
    oss << pad << "\"slowest_tick\":" << sp << report.slowest_tick << "," << nl;
    oss << pad << "\"ticks_over_budget\":" << sp << report.ticks_over_budget << "," << nl;
    oss << pad << "\"max_tick_p99_ms\":" << sp << format_double(report.max_tick_p99_ms) << "," << nl;
    oss << pad << "\"aoi_cull_ratio\":" << sp << format_double(report.aoi_cull_ratio) << "," << nl;
    oss << pad << "\"delta_compression_ratio\":" << sp << format_double(report.delta_compression_ratio) << "," << nl;
    oss << pad << "\"avg_client_tx_kbps\":" << sp << format_double(report.avg_client_tx_kbps) << "," << nl;
    oss << pad << "\"peak_client_tx_kbps\":" << sp << format_double(report.peak_client_tx_kbps) << "," << nl;
    oss << pad << "\"max_bw_kbps\":" << sp << format_double(report.max_bw_kbps) << "," << nl;
    oss << pad << "\"bw_throttled_packets\":" << sp << report.bw_throttled_packets << "," << nl;
    oss << pad << "\"lag_comp_hits_verified\":" << sp << report.lag_comp_hits_verified << "," << nl;
    oss << pad << "\"lag_comp_hits_rejected\":" << sp << report.lag_comp_hits_rejected << "," << nl;
    oss << pad << "\"ghost_entities_remaining\":" << sp << report.ghost_entities_remaining << "," << nl;
    oss << pad << "\"leaked_client_slots\":" << sp << report.leaked_client_slots << "," << nl;
    oss << pad << "\"baseline_resyncs\":" << sp << report.baseline_resyncs << "," << nl;
    oss << pad << "\"blackout_recoveries\":" << sp << report.blackout_recoveries << "," << nl;
    oss << pad << "\"snapshots_received\":" << sp << report.snapshots_received << "," << nl;
    oss << pad << "\"backward_snapshots\":" << sp << report.backward_snapshots << "," << nl;
    oss << pad << "\"full_scan_fallbacks\":" << sp << report.full_scan_fallbacks << "," << nl;
    oss << pad << "\"live_bytes\":" << sp << report.live_bytes << "," << nl;
    oss << pad << "\"failure_reason\":" << sp << json_escape(report.failure_reason) << nl;
    oss << "}";
    return oss.str();
}

Result<NetScaleLoadReport> parse_net_scale_load_report_json(std::string_view json_text) {
    StrictReportJsonParser parser(json_text);
    return parser.parse();
}

} // namespace stratum::network
