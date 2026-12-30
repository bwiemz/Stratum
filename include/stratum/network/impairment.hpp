#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/transport.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>

namespace stratum::network {

enum class NetworkImpairmentPreset : uint8_t {
    None = 0,
    Lan = 1,
    Wifi = 2,
    Mobile4G = 3,
    Hostile = 4,
    Blackout3s = 5
};

enum class JitterModel : uint8_t {
    Uniform = 0,
    Gaussian = 1,
    Pareto = 2
};

enum class ImpairmentClockMode : uint8_t {
    WallClock = 0,
    Simulated = 1
};

struct NetworkImpairmentProfile {
    // One-way base latency and jitter
    double base_latency_ms = 0.0;
    double jitter_ms = 0.0;
    JitterModel jitter_model = JitterModel::Gaussian;
    double pareto_alpha = 2.5;   // Heavy-tail shape (> 1.0) when jitter_model == Pareto
    double max_jitter_ms = 250.0;

    // 2-state Markov Gilbert-Elliott burst packet loss
    double p_g2b = 0.0;          // Good -> Bad transition probability per packet
    double p_b2g = 0.35;         // Bad -> Good transition probability per packet
    double loss_good = 0.0;      // Loss probability while in Good state
    double loss_bad = 0.0;       // Loss probability while in Bad state

    // Duplication & controlled reordering
    double duplicate_rate = 0.0;
    double reorder_rate = 0.0;
    double reorder_delay_ms = 0.0;

    // Bandwidth cap & MTU drop guard
    double bandwidth_kbps = 0.0; // 0 = unlimited
    size_t mtu_bytes = 0u;       // 0 = unlimited

    // Scheduled blackout window (elapsed seconds since transport start/reset)
    double blackout_start_sec = -1.0;   // < 0 = disabled
    double blackout_duration_sec = 0.0; // > 0 = blackout length in seconds

    // Deterministic RNG seed & direction flags
    uint64_t seed = 0x517cc1b727220a95ULL;
    bool impair_outbound = true;
    bool impair_inbound = false;

    [[nodiscard]] bool is_active() const noexcept;
    [[nodiscard]] double expected_loss_rate() const noexcept;

    // Configures realistic 2-state Gilbert-Elliott parameters matching target steady-state loss.
    void set_burst_loss(double target_loss_rate, double mean_burst_len = 3.0) noexcept;
};

struct ImpairmentTelemetry {
    uint64_t packets_sent = 0;
    uint64_t packets_delivered = 0;
    uint64_t packets_received = 0;
    uint64_t dropped_loss = 0;
    uint64_t dropped_blackout = 0;
    uint64_t dropped_mtu = 0;
    uint64_t dropped_bw = 0;
    uint64_t duplicated = 0;
    uint64_t reordered = 0;
    uint64_t bytes_sent = 0;
    uint64_t bytes_delivered = 0;
    uint64_t queued_outbound = 0;
    uint64_t queued_inbound = 0;
    double min_added_delay_ms = 0.0;
    double avg_added_delay_ms = 0.0;
    double max_added_delay_ms = 0.0;
    double p95_added_delay_ms = 0.0;
    bool in_bad_burst_state = false;
    bool in_blackout = false;

    void merge_from(const ImpairmentTelemetry& other) noexcept;
};

[[nodiscard]] std::string_view to_string(NetworkImpairmentPreset preset) noexcept;
[[nodiscard]] bool parse_impairment_preset(std::string_view name,
                                           NetworkImpairmentPreset& out) noexcept;
[[nodiscard]] NetworkImpairmentProfile make_impairment_profile(
    NetworkImpairmentPreset preset,
    uint64_t seed = 0x517cc1b727220a95ULL) noexcept;

// Thread-safe ITransport decorator wrapping EITHER real UdpTransport OR LoopbackTransport.
// Deterministic when seeded, tracked under MemoryTag::Network (zero leaks), with live telemetry.
class ImpairedTransport final : public ITransport {
public:
    explicit ImpairedTransport(std::unique_ptr<ITransport> inner,
                               const NetworkImpairmentProfile& profile = {},
                               ImpairmentClockMode clock_mode = ImpairmentClockMode::WallClock);
    ~ImpairedTransport() override;

    ImpairedTransport(const ImpairedTransport&) = delete;
    ImpairedTransport& operator=(const ImpairedTransport&) = delete;
    ImpairedTransport(ImpairedTransport&&) = delete;
    ImpairedTransport& operator=(ImpairedTransport&&) = delete;

    [[nodiscard]] Status send(const NetAddress& dst, std::span<const uint8_t> data) override;
    [[nodiscard]] Result<size_t> recv(NetAddress& out_src, std::span<uint8_t> out_buf) override;
    [[nodiscard]] uint16_t local_port() const noexcept override;
    [[nodiscard]] NetAddress local_address() const noexcept override;
    void close() noexcept override;
    [[nodiscard]] bool is_open() const noexcept override;

    // Flushes any queued outbound packets whose scheduled delivery time has elapsed.
    void pump();
    void pump(double now_sec);

    // Deterministic simulated clock controls (automatically switches clock mode to Simulated).
    void set_time(double now_sec) noexcept;
    void advance_time(double dt_sec) noexcept;
    [[nodiscard]] double now_sec() const noexcept;

    void set_profile(const NetworkImpairmentProfile& profile);
    [[nodiscard]] NetworkImpairmentProfile profile() const;

    // Triggers an immediate blackout window lasting duration_sec from current transport time.
    void trigger_blackout(double duration_sec);
    void clear_blackout();

    [[nodiscard]] ImpairmentTelemetry telemetry() const;
    void reset_telemetry();

    [[nodiscard]] ITransport* inner() noexcept { return inner_.get(); }
    [[nodiscard]] const ITransport* inner() const noexcept { return inner_.get(); }

private:
    static constexpr size_t kDelaySampleCapacity = 512u;

    struct ScheduledPacket {
        NetAddress peer{};
        double deliver_time_sec = 0.0;
        uint64_t order_id = 0;
        NetworkVector<uint8_t> data;
    };

    struct DirectionState {
        Xoroshiro128Plus rng{};
        bool in_bad_state = false;
        double bw_tokens = 0.0;
        double last_bw_refill_sec = 0.0;
        bool bw_initialized = false;
        NetworkVector<ScheduledPacket> queue;
    };

    [[nodiscard]] double current_time_locked() const noexcept;
    [[nodiscard]] bool is_blackout_locked(double now_sec) const noexcept;
    [[nodiscard]] bool consume_bandwidth_locked(DirectionState& dir, size_t bytes, double now_sec) noexcept;
    [[nodiscard]] bool should_drop_markov_locked(DirectionState& dir) noexcept;
    [[nodiscard]] double sample_jitter_ms_locked(DirectionState& dir) noexcept;
    void record_delay_sample_locked(double delay_ms) noexcept;
    void enqueue_impaired_locked(DirectionState& dir,
                                 const NetAddress& peer,
                                 std::span<const uint8_t> data,
                                 double now_sec,
                                 bool count_as_sent);
    void flush_outbound_locked(double now_sec);
    void drain_inner_to_inbound_locked(double now_sec);

    mutable std::mutex mutex_;
    std::unique_ptr<ITransport> inner_;
    NetworkImpairmentProfile profile_{};
    ImpairmentClockMode clock_mode_ = ImpairmentClockMode::WallClock;
    std::chrono::steady_clock::time_point wall_origin_{};
    double sim_now_sec_ = 0.0;
    double manual_blackout_start_sec_ = -1.0;
    double manual_blackout_end_sec_ = -1.0;
    uint64_t next_order_id_ = 1;

    DirectionState outbound_{};
    DirectionState inbound_{};

    ImpairmentTelemetry telemetry_{};
    double delay_sum_ms_ = 0.0;
    uint64_t delay_count_ = 0;
    std::array<double, kDelaySampleCapacity> delay_ring_{};
    size_t delay_ring_head_ = 0;
    size_t delay_ring_count_ = 0;
};

} // namespace stratum::network
