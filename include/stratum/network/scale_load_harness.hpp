#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/network/impairment.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace stratum::network {

inline constexpr uint32_t kNetScaleLoadSchemaVersion = 2u;

struct NetScaleLoadConfig {
    uint32_t client_count = 64u;
    uint32_t extra_world_entities = 200u;
    uint32_t ticks = 180u;
    uint32_t shard_count = 4u;
    uint32_t worker_threads = 2u;
    float tick_rate_hz = 20.0f;
    bool use_udp = false;
    bool enable_churn = true;
    NetworkImpairmentPreset profile = NetworkImpairmentPreset::Hostile;
    bool has_custom_impairment = false;
    NetworkImpairmentProfile custom_impairment{};
    uint64_t seed = 0x57A70111ULL;
    double max_tick_p99_ms = 25.0;
    double max_bw_kbps = 64.0;
    double max_lag_comp_rewind_sec = 0.5;
    Float3 world_min{-320.0f, -50.0f, -320.0f};
    Float3 world_max{320.0f, 50.0f, 320.0f};
    float aoi_cell_size = 32.0f;
    float aoi_near_radius = 45.0f;
    float aoi_mid_radius = 85.0f;
    float aoi_far_radius = 135.0f;
    float client_view_radius = 135.0f;
    double min_aoi_cull_ratio = 0.0;
};

enum class NetScaleLoadOutcome : uint8_t {
    Passed = 0,
    TooSlow = 1,     // only the tick time limit was missed, which a busy machine can cause
    Failed = 2,      // the server or a client did something wrong, even if the run was also slow or cut short
    HarnessError = 3 // the load could not be started or completed, and nothing wrong was seen until then
};

[[nodiscard]] std::string_view to_string(NetScaleLoadOutcome outcome) noexcept;

// The tick time limit that suits this build: 25 ms, or 150 ms in debug and sanitizer builds.
[[nodiscard]] double default_scale_load_tick_limit_ms() noexcept;

struct NetScaleLoadReport {
    uint32_t schema_version = kNetScaleLoadSchemaVersion;
    bool passed = false;
    NetScaleLoadOutcome outcome = NetScaleLoadOutcome::HarnessError;
    std::string transport = "loopback";
    std::string profile = "hostile";
    uint32_t configured_clients = 0u;
    uint32_t configured_entities = 0u;
    uint32_t configured_ticks = 0u;
    uint32_t ticks_executed = 0u; // each of them was timed
    bool churn_enabled = false;
    uint32_t peak_clients = 0u;
    uint64_t total_connects = 0ULL;
    uint64_t total_disconnects = 0ULL;
    uint64_t total_reconnects = 0ULL;
    double server_tick_p50_ms = 0.0;
    double server_tick_p95_ms = 0.0;
    double server_tick_p99_ms = 0.0;
    double server_tick_max_ms = 0.0;
    uint32_t slowest_tick = 0u;      // counted from 1
    uint32_t ticks_over_budget = 0u; // slower than max_tick_p99_ms: a few are hiccups, many mean the server is too slow
    double max_tick_p99_ms = 25.0;
    double aoi_cull_ratio = 0.0;
    double delta_compression_ratio = 0.0;
    double avg_client_tx_kbps = 0.0;
    double peak_client_tx_kbps = 0.0;
    double max_bw_kbps = 64.0;
    uint64_t bw_throttled_packets = 0ULL;
    uint64_t lag_comp_hits_verified = 0ULL;
    uint64_t lag_comp_hits_rejected = 0ULL;
    uint32_t ghost_entities_remaining = 0u;
    uint32_t leaked_client_slots = 0u;
    uint64_t baseline_resyncs = 0ULL;
    uint64_t blackout_recoveries = 0ULL;
    uint64_t snapshots_received = 0ULL;
    uint64_t backward_snapshots = 0ULL;
    uint64_t full_scan_fallbacks = 0ULL;
    uint64_t live_bytes = 0ULL;
    std::string failure_reason;
};

// Validates a NetScaleLoadConfig before execution.
[[nodiscard]] Status validate_net_scale_load_config(const NetScaleLoadConfig& cfg);

// Runs a full large-scale multiplayer load, spatial AOI, bandwidth throttling,
// rolling churn, blackout recovery, and lag-compensated combat hit validation pass.
// Measures live_bytes after complete server & client teardown.
// Fails only for an invalid config. Every other problem is in the report, together with all that was measured.
[[nodiscard]] Result<NetScaleLoadReport> run_net_scale_load(const NetScaleLoadConfig& cfg);

// The report of a run that could not be started, so that callers always have one to show.
[[nodiscard]] NetScaleLoadReport make_net_scale_load_error_report(const NetScaleLoadConfig& cfg, std::string_view error);

// Deterministic canonical JSON serializer for NetScaleLoadReport.
[[nodiscard]] std::string net_scale_load_report_to_json(const NetScaleLoadReport& report, int indent = 2);

// Strict JSON parser for NetScaleLoadReport:
// rejects syntax errors, trailing data, duplicate keys, unknown keys, missing required keys,
// wrong field types, non-finite numbers, and inconsistent metric/count invariants.
[[nodiscard]] Result<NetScaleLoadReport> parse_net_scale_load_report_json(std::string_view json_text);

} // namespace stratum::network
