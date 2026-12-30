#include "stratum/network/impairment.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>

namespace stratum::network {

namespace {

bool eq_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

double next_unit_f64(Xoroshiro128Plus& rng) noexcept {
    return static_cast<double>(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0);
}

double safe_prob(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, 1.0);
}

double safe_nonneg(double v, double max_val) noexcept {
    if (!std::isfinite(v) || v <= 0.0) {
        return 0.0;
    }
    return std::min(v, max_val);
}

NetworkImpairmentProfile sanitize_profile(NetworkImpairmentProfile p) noexcept {
    p.base_latency_ms = safe_nonneg(p.base_latency_ms, 60000.0);
    p.jitter_ms = safe_nonneg(p.jitter_ms, 60000.0);
    p.max_jitter_ms = safe_nonneg(p.max_jitter_ms, 60000.0);
    p.pareto_alpha = (std::isfinite(p.pareto_alpha) && p.pareto_alpha > 1.05)
                         ? std::min(p.pareto_alpha, 100.0)
                         : 2.5;
    p.p_g2b = safe_prob(p.p_g2b);
    p.p_b2g = safe_prob(p.p_b2g);
    p.loss_good = safe_prob(p.loss_good);
    p.loss_bad = safe_prob(p.loss_bad);
    p.duplicate_rate = safe_prob(p.duplicate_rate);
    p.reorder_rate = safe_prob(p.reorder_rate);
    p.reorder_delay_ms = safe_nonneg(p.reorder_delay_ms, 60000.0);
    p.bandwidth_kbps = safe_nonneg(p.bandwidth_kbps, 1e9);
    if (!std::isfinite(p.blackout_start_sec)) {
        p.blackout_start_sec = -1.0;
    }
    p.blackout_duration_sec = safe_nonneg(p.blackout_duration_sec, 86400.0);
    return p;
}

} // namespace

// --- NetworkImpairmentProfile ---

bool NetworkImpairmentProfile::is_active() const noexcept {
    if (!impair_outbound && !impair_inbound) {
        return false;
    }
    const NetworkImpairmentProfile s = sanitize_profile(*this);
    return s.base_latency_ms > 0.0 ||
           s.jitter_ms > 0.0 ||
           s.loss_good > 0.0 ||
           (s.p_g2b > 0.0 && s.loss_bad > 0.0) ||
           s.duplicate_rate > 0.0 ||
           s.reorder_rate > 0.0 ||
           s.bandwidth_kbps > 0.0 ||
           s.mtu_bytes > 0u ||
           (s.blackout_start_sec >= 0.0 && s.blackout_duration_sec > 0.0);
}

double NetworkImpairmentProfile::expected_loss_rate() const noexcept {
    const double lg = safe_prob(loss_good);
    const double lb = safe_prob(loss_bad);
    const double g2b = safe_prob(p_g2b);
    const double b2g = safe_prob(p_b2g);
    const double denom = g2b + b2g;
    if (denom <= 1e-12) {
        return lg;
    }
    const double pi_bad = g2b / denom;
    return (1.0 - pi_bad) * lg + pi_bad * lb;
}

void NetworkImpairmentProfile::set_burst_loss(double target_loss_rate, double mean_burst_len) noexcept {
    if (!std::isfinite(target_loss_rate) || target_loss_rate <= 0.0) {
        p_g2b = 0.0;
        p_b2g = 0.35;
        loss_good = 0.0;
        loss_bad = 0.0;
        return;
    }
    const double target = std::clamp(target_loss_rate, 0.0, 0.95);
    const double burst = std::isfinite(mean_burst_len) ? std::clamp(mean_burst_len, 1.2, 20.0) : 3.0;
    p_b2g = 1.0 / burst;
    loss_good = std::clamp(target * 0.15, 0.0, 0.25);
    loss_bad = std::clamp(std::max(0.55, target * 3.5), loss_good + 0.05, 0.95);
    // Solve (1 - pi_b) * loss_good + pi_b * loss_bad = target  =>  pi_b = (target - loss_good) / (loss_bad - loss_good)
    const double pi_bad = std::clamp((target - loss_good) / std::max(1e-6, loss_bad - loss_good), 0.0, 0.95);
    p_g2b = std::clamp((pi_bad / std::max(1e-6, 1.0 - pi_bad)) * p_b2g, 0.0, 0.95);
}

// --- ImpairmentTelemetry ---

void ImpairmentTelemetry::merge_from(const ImpairmentTelemetry& other) noexcept {
    const uint64_t prev_deliv = packets_delivered;
    packets_sent += other.packets_sent;
    packets_delivered += other.packets_delivered;
    packets_received += other.packets_received;
    dropped_loss += other.dropped_loss;
    dropped_blackout += other.dropped_blackout;
    dropped_mtu += other.dropped_mtu;
    dropped_bw += other.dropped_bw;
    duplicated += other.duplicated;
    reordered += other.reordered;
    bytes_sent += other.bytes_sent;
    bytes_delivered += other.bytes_delivered;
    queued_outbound += other.queued_outbound;
    queued_inbound += other.queued_inbound;
    if (other.packets_delivered > 0u) {
        if (prev_deliv == 0u) {
            min_added_delay_ms = other.min_added_delay_ms;
            avg_added_delay_ms = other.avg_added_delay_ms;
            max_added_delay_ms = other.max_added_delay_ms;
            p95_added_delay_ms = other.p95_added_delay_ms;
        } else {
            min_added_delay_ms = std::min(min_added_delay_ms, other.min_added_delay_ms);
            max_added_delay_ms = std::max(max_added_delay_ms, other.max_added_delay_ms);
            p95_added_delay_ms = std::max(p95_added_delay_ms, other.p95_added_delay_ms);
            avg_added_delay_ms =
                (avg_added_delay_ms * static_cast<double>(prev_deliv) +
                 other.avg_added_delay_ms * static_cast<double>(other.packets_delivered)) /
                static_cast<double>(packets_delivered);
        }
    }
    in_bad_burst_state = in_bad_burst_state || other.in_bad_burst_state;
    in_blackout = in_blackout || other.in_blackout;
}

// --- Preset helpers ---

std::string_view to_string(NetworkImpairmentPreset preset) noexcept {
    switch (preset) {
        case NetworkImpairmentPreset::None: return "none";
        case NetworkImpairmentPreset::Lan: return "lan";
        case NetworkImpairmentPreset::Wifi: return "wifi";
        case NetworkImpairmentPreset::Mobile4G: return "mobile_4g";
        case NetworkImpairmentPreset::Hostile: return "hostile";
        case NetworkImpairmentPreset::Blackout3s: return "blackout_3s";
    }
    return "none";
}

bool parse_impairment_preset(std::string_view name, NetworkImpairmentPreset& out) noexcept {
    if (eq_icase(name, "none") || eq_icase(name, "clean") || eq_icase(name, "off")) {
        out = NetworkImpairmentPreset::None;
        return true;
    }
    if (eq_icase(name, "lan")) {
        out = NetworkImpairmentPreset::Lan;
        return true;
    }
    if (eq_icase(name, "wifi") || eq_icase(name, "wi-fi")) {
        out = NetworkImpairmentPreset::Wifi;
        return true;
    }
    if (eq_icase(name, "mobile_4g") || eq_icase(name, "4g") || eq_icase(name, "mobile") || eq_icase(name, "lte")) {
        out = NetworkImpairmentPreset::Mobile4G;
        return true;
    }
    if (eq_icase(name, "hostile") || eq_icase(name, "harsh") || eq_icase(name, "extreme")) {
        out = NetworkImpairmentPreset::Hostile;
        return true;
    }
    if (eq_icase(name, "blackout_3s") || eq_icase(name, "blackout")) {
        out = NetworkImpairmentPreset::Blackout3s;
        return true;
    }
    return false;
}

NetworkImpairmentProfile make_impairment_profile(NetworkImpairmentPreset preset, uint64_t seed) noexcept {
    NetworkImpairmentProfile p{};
    p.seed = seed;
    p.impair_outbound = true;
    p.impair_inbound = false;

    switch (preset) {
        case NetworkImpairmentPreset::None:
            break;

        case NetworkImpairmentPreset::Lan:
            p.base_latency_ms = 2.0;
            p.jitter_ms = 0.5;
            p.jitter_model = JitterModel::Gaussian;
            p.max_jitter_ms = 5.0;
            p.loss_good = 0.0005;
            p.p_g2b = 0.0;
            p.p_b2g = 0.5;
            p.loss_bad = 0.0;
            p.mtu_bytes = 1400u;
            break;

        case NetworkImpairmentPreset::Wifi:
            // ~45-65ms RTT, Gaussian jitter, ~2% Gilbert-Elliott burst loss, 2% reorder, 0.5% dup
            p.base_latency_ms = 22.0;
            p.jitter_ms = 6.0;
            p.jitter_model = JitterModel::Gaussian;
            p.max_jitter_ms = 40.0;
            p.p_g2b = 0.015;
            p.p_b2g = 0.45;
            p.loss_good = 0.003;
            p.loss_bad = 0.50;
            p.duplicate_rate = 0.005;
            p.reorder_rate = 0.02;
            p.reorder_delay_ms = 18.0;
            p.bandwidth_kbps = 1024.0;
            p.mtu_bytes = 1400u;
            break;

        case NetworkImpairmentPreset::Mobile4G:
            // ~110-160ms RTT, Pareto heavy-tail jitter, ~5.5% Gilbert-Elliott burst loss, 6% reorder, 1.5% dup
            p.base_latency_ms = 55.0;
            p.jitter_ms = 16.0;
            p.jitter_model = JitterModel::Pareto;
            p.pareto_alpha = 2.4;
            p.max_jitter_ms = 120.0;
            p.p_g2b = 0.032;
            p.p_b2g = 0.35;
            p.loss_good = 0.01;
            p.loss_bad = 0.55;
            p.duplicate_rate = 0.015;
            p.reorder_rate = 0.06;
            p.reorder_delay_ms = 35.0;
            p.bandwidth_kbps = 512.0;
            p.mtu_bytes = 1350u;
            break;

        case NetworkImpairmentPreset::Hostile:
            // ~170-250ms RTT, Pareto heavy-tail jitter, ~12.3% Gilbert-Elliott burst loss,
            // 15% reordering, 5% duplication, bandwidth throttle + MTU guard
            p.base_latency_ms = 85.0;
            p.jitter_ms = 26.0;
            p.jitter_model = JitterModel::Pareto;
            p.pareto_alpha = 2.2;
            p.max_jitter_ms = 160.0;
            p.p_g2b = 0.065;
            p.p_b2g = 0.30;
            p.loss_good = 0.02;
            p.loss_bad = 0.60;
            p.duplicate_rate = 0.05;
            p.reorder_rate = 0.15;
            p.reorder_delay_ms = 55.0;
            p.bandwidth_kbps = 256.0;
            p.mtu_bytes = 1280u;
            break;

        case NetworkImpairmentPreset::Blackout3s:
            // Wi-Fi baseline + scheduled 3.0s full link blackout starting at t=0.8s
            p.base_latency_ms = 22.0;
            p.jitter_ms = 6.0;
            p.jitter_model = JitterModel::Gaussian;
            p.max_jitter_ms = 40.0;
            p.p_g2b = 0.015;
            p.p_b2g = 0.45;
            p.loss_good = 0.003;
            p.loss_bad = 0.45;
            p.duplicate_rate = 0.005;
            p.reorder_rate = 0.02;
            p.reorder_delay_ms = 18.0;
            p.bandwidth_kbps = 1024.0;
            p.mtu_bytes = 1400u;
            p.blackout_start_sec = 0.8;
            p.blackout_duration_sec = 3.0;
            break;
    }

    return p;
}

// --- ImpairedTransport ---

ImpairedTransport::ImpairedTransport(std::unique_ptr<ITransport> inner,
                                     const NetworkImpairmentProfile& profile,
                                     ImpairmentClockMode clock_mode)
    : inner_(std::move(inner)),
      profile_(sanitize_profile(profile)),
      clock_mode_(clock_mode),
      wall_origin_(std::chrono::steady_clock::now()) {
    outbound_.rng.seed(profile_.seed ^ 0xA24BAED4963EE407ULL);
    inbound_.rng.seed(profile_.seed ^ 0x9FB21C651E98DF25ULL);
}

ImpairedTransport::~ImpairedTransport() {
    close();
}

double ImpairedTransport::current_time_locked() const noexcept {
    if (clock_mode_ == ImpairmentClockMode::Simulated) {
        return sim_now_sec_;
    }
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now - wall_origin_).count();
}

bool ImpairedTransport::is_blackout_locked(double now_sec) const noexcept {
    if (profile_.blackout_start_sec >= 0.0 && profile_.blackout_duration_sec > 0.0) {
        if (now_sec >= profile_.blackout_start_sec &&
            now_sec < (profile_.blackout_start_sec + profile_.blackout_duration_sec)) {
            return true;
        }
    }
    if (manual_blackout_start_sec_ >= 0.0 && manual_blackout_end_sec_ > manual_blackout_start_sec_) {
        if (now_sec >= manual_blackout_start_sec_ && now_sec < manual_blackout_end_sec_) {
            return true;
        }
    }
    return false;
}

bool ImpairedTransport::consume_bandwidth_locked(DirectionState& dir, size_t bytes, double now_sec) noexcept {
    if (profile_.bandwidth_kbps <= 0.0) {
        return true;
    }
    const double rate_bytes_per_sec = profile_.bandwidth_kbps * 125.0; // kbps * 1000 / 8
    const double min_burst = static_cast<double>(std::max<size_t>(kMaxDatagramSize, 1500u));
    const double burst_bytes = std::max(min_burst, rate_bytes_per_sec * 0.12);

    if (!dir.bw_initialized) {
        dir.bw_initialized = true;
        dir.last_bw_refill_sec = now_sec;
        dir.bw_tokens = burst_bytes;
    } else if (now_sec < dir.last_bw_refill_sec) {
        // Explicit simulated time rewind: resync refill timestamp so bucket never stalls
        dir.last_bw_refill_sec = now_sec;
    } else if (now_sec > dir.last_bw_refill_sec) {
        const double dt = now_sec - dir.last_bw_refill_sec;
        dir.last_bw_refill_sec = now_sec;
        dir.bw_tokens = std::min(burst_bytes, dir.bw_tokens + dt * rate_bytes_per_sec);
    }

    const double needed = static_cast<double>(bytes);
    if (dir.bw_tokens + 1e-9 < needed) {
        return false;
    }
    dir.bw_tokens = std::max(0.0, dir.bw_tokens - needed);
    return true;
}

bool ImpairedTransport::should_drop_markov_locked(DirectionState& dir) noexcept {
    const double g2b = safe_prob(profile_.p_g2b);
    const double b2g = safe_prob(profile_.p_b2g);
    if (!dir.in_bad_state) {
        if (g2b > 0.0 && next_unit_f64(dir.rng) < g2b) {
            dir.in_bad_state = true;
        }
    } else {
        if (b2g > 0.0 && next_unit_f64(dir.rng) < b2g) {
            dir.in_bad_state = false;
        }
    }
    const double loss_prob = safe_prob(dir.in_bad_state ? profile_.loss_bad : profile_.loss_good);
    if (loss_prob <= 0.0) {
        return false;
    }
    return next_unit_f64(dir.rng) < loss_prob;
}

double ImpairedTransport::sample_jitter_ms_locked(DirectionState& dir) noexcept {
    const double jitter = safe_nonneg(profile_.jitter_ms, 60000.0);
    if (jitter <= 0.0) {
        return 0.0;
    }
    const double base_lat = safe_nonneg(profile_.base_latency_ms, 60000.0);
    const double cap = std::max(jitter, safe_nonneg(profile_.max_jitter_ms, 60000.0));
    switch (profile_.jitter_model) {
        case JitterModel::Uniform: {
            const double raw = next_unit_f64(dir.rng) * jitter;
            return std::isfinite(raw) ? std::clamp(raw, 0.0, cap) : 0.0;
        }
        case JitterModel::Gaussian: {
            const double u1 = std::max(1e-7, next_unit_f64(dir.rng));
            const double u2 = next_unit_f64(dir.rng);
            const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
            const double raw = z * jitter;
            const double lo = -base_lat; // Guaranteed <= 0.0 <= cap
            return std::isfinite(raw) ? std::clamp(raw, lo, cap) : 0.0;
        }
        case JitterModel::Pareto: {
            const double alpha = (std::isfinite(profile_.pareto_alpha) && profile_.pareto_alpha > 1.05)
                                     ? std::min(profile_.pareto_alpha, 100.0)
                                     : 2.5;
            const double u = std::clamp(1.0 - next_unit_f64(dir.rng), 1e-6, 1.0);
            const double shifted = std::pow(u, -1.0 / alpha) - 1.0;
            const double raw = jitter * shifted;
            return std::isfinite(raw) ? std::clamp(raw, 0.0, cap) : 0.0;
        }
    }
    return 0.0;
}

void ImpairedTransport::record_delay_sample_locked(double delay_ms) noexcept {
    const double d = (std::isfinite(delay_ms) && delay_ms > 0.0) ? std::min(delay_ms, 120000.0) : 0.0;
    if (delay_count_ == 0u) {
        telemetry_.min_added_delay_ms = d;
        telemetry_.max_added_delay_ms = d;
    } else {
        telemetry_.min_added_delay_ms = std::min(telemetry_.min_added_delay_ms, d);
        telemetry_.max_added_delay_ms = std::max(telemetry_.max_added_delay_ms, d);
    }
    delay_sum_ms_ += d;
    ++delay_count_;
    telemetry_.avg_added_delay_ms = delay_sum_ms_ / static_cast<double>(delay_count_);

    delay_ring_[delay_ring_head_] = d;
    delay_ring_head_ = (delay_ring_head_ + 1u) % kDelaySampleCapacity;
    if (delay_ring_count_ < kDelaySampleCapacity) {
        ++delay_ring_count_;
    }
}

void ImpairedTransport::enqueue_impaired_locked(DirectionState& dir,
                                                const NetAddress& peer,
                                                std::span<const uint8_t> data,
                                                double now_sec,
                                                bool count_as_sent) {
    if (count_as_sent) {
        ++telemetry_.packets_sent;
        telemetry_.bytes_sent += static_cast<uint64_t>(data.size());
    }

    // 1. Scheduled / manual blackout window
    if (is_blackout_locked(now_sec)) {
        ++telemetry_.dropped_blackout;
        return;
    }

    // 2. MTU drop guard
    if (profile_.mtu_bytes > 0u && data.size() > profile_.mtu_bytes) {
        ++telemetry_.dropped_mtu;
        return;
    }

    // 3. Token-bucket bandwidth cap
    if (!consume_bandwidth_locked(dir, data.size(), now_sec)) {
        ++telemetry_.dropped_bw;
        return;
    }

    // 4. 2-state Markov Gilbert-Elliott burst loss
    if (should_drop_markov_locked(dir)) {
        ++telemetry_.dropped_loss;
        return;
    }

    // 5. Base latency + jitter (Uniform / Gaussian / Pareto)
    double delay_ms = std::max(0.0, profile_.base_latency_ms + sample_jitter_ms_locked(dir));

    // 6. Controlled reordering: delay this packet so subsequent packets overtake it
    const double reorder_p = std::clamp(profile_.reorder_rate, 0.0, 1.0);
    if (reorder_p > 0.0 && next_unit_f64(dir.rng) < reorder_p) {
        const double base_reorder = (profile_.reorder_delay_ms > 0.0)
                                        ? profile_.reorder_delay_ms
                                        : std::max(15.0, profile_.jitter_ms * 1.5);
        delay_ms += base_reorder * (0.75 + 0.5 * next_unit_f64(dir.rng));
        ++telemetry_.reordered;
    }

    record_delay_sample_locked(delay_ms);

    ScheduledPacket pkt{};
    pkt.peer = peer;
    pkt.deliver_time_sec = now_sec + delay_ms * 0.001;
    pkt.order_id = next_order_id_++;
    pkt.data.assign(data.begin(), data.end());
    dir.queue.push_back(std::move(pkt));

    // 7. Packet duplication
    const double dup_p = std::clamp(profile_.duplicate_rate, 0.0, 1.0);
    if (dup_p > 0.0 && next_unit_f64(dir.rng) < dup_p) {
        const double dup_extra_ms = 1.0 + 4.0 * next_unit_f64(dir.rng);
        record_delay_sample_locked(delay_ms + dup_extra_ms);
        ScheduledPacket dup{};
        dup.peer = peer;
        dup.deliver_time_sec = now_sec + (delay_ms + dup_extra_ms) * 0.001;
        dup.order_id = next_order_id_++;
        dup.data.assign(data.begin(), data.end());
        dir.queue.push_back(std::move(dup));
        ++telemetry_.duplicated;
    }
}

void ImpairedTransport::flush_outbound_locked(double now_sec) {
    if (!inner_ || !inner_->is_open() || outbound_.queue.empty()) {
        return;
    }

    // Collect indices of due packets, deliver in deterministic (deliver_time_sec, order_id) order
    while (!outbound_.queue.empty()) {
        size_t best_idx = outbound_.queue.size();
        for (size_t i = 0; i < outbound_.queue.size(); ++i) {
            const auto& q = outbound_.queue[i];
            if (q.deliver_time_sec <= now_sec + 1e-12) {
                if (best_idx == outbound_.queue.size() ||
                    q.deliver_time_sec < outbound_.queue[best_idx].deliver_time_sec ||
                    (q.deliver_time_sec == outbound_.queue[best_idx].deliver_time_sec &&
                     q.order_id < outbound_.queue[best_idx].order_id)) {
                    best_idx = i;
                }
            }
        }
        if (best_idx == outbound_.queue.size()) {
            break;
        }
        ScheduledPacket pkt = std::move(outbound_.queue[best_idx]);
        outbound_.queue.erase(outbound_.queue.begin() + static_cast<std::ptrdiff_t>(best_idx));
        if (inner_->send(pkt.peer, pkt.data).has_value()) {
            ++telemetry_.packets_delivered;
            telemetry_.bytes_delivered += static_cast<uint64_t>(pkt.data.size());
        }
    }
}

void ImpairedTransport::drain_inner_to_inbound_locked(double now_sec) {
    if (!inner_ || !inner_->is_open()) {
        return;
    }
    std::array<uint8_t, 2048> tmp{};
    for (int iter = 0; iter < 128; ++iter) {
        NetAddress src{};
        auto r = inner_->recv(src, tmp);
        if (!r.has_value() || *r == 0u) {
            break;
        }
        enqueue_impaired_locked(inbound_, src, std::span<const uint8_t>(tmp.data(), *r), now_sec, false);
    }
}

Status ImpairedTransport::send(const NetAddress& dst, std::span<const uint8_t> data) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!inner_ || !inner_->is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ImpairedTransport is closed"));
    }

    const double now = current_time_locked();
    if (!profile_.impair_outbound || !profile_.is_active()) {
        ++telemetry_.packets_sent;
        telemetry_.bytes_sent += static_cast<uint64_t>(data.size());
        if (is_blackout_locked(now)) {
            ++telemetry_.dropped_blackout;
            return {};
        }
        auto st = inner_->send(dst, data);
        if (st.has_value()) {
            ++telemetry_.packets_delivered;
            telemetry_.bytes_delivered += static_cast<uint64_t>(data.size());
            record_delay_sample_locked(0.0);
        }
        return st;
    }

    enqueue_impaired_locked(outbound_, dst, data, now, true);
    flush_outbound_locked(now);
    return {};
}

Result<size_t> ImpairedTransport::recv(NetAddress& out_src, std::span<uint8_t> out_buf) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!inner_ || !inner_->is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ImpairedTransport is closed"));
    }

    const double now = current_time_locked();
    // Always flush due outbound packets during recv() so polling loops drive timely TX
    flush_outbound_locked(now);

    if (!profile_.impair_inbound && inbound_.queue.empty()) {
        if (is_blackout_locked(now)) {
            // Drain inner socket/inbox during blackout so buffered packets cannot leak through post-blackout
            std::array<uint8_t, 2048> discard_buf{};
            NetAddress discard_src{};
            for (int iter = 0; iter < 256; ++iter) {
                auto dr = inner_->recv(discard_src, discard_buf);
                if (!dr.has_value() || *dr == 0u) {
                    break;
                }
                ++telemetry_.dropped_blackout;
            }
            return size_t{0};
        }
        auto r = inner_->recv(out_src, out_buf);
        if (r.has_value() && *r > 0u) {
            ++telemetry_.packets_received;
        }
        return r;
    }

    if (profile_.impair_inbound) {
        drain_inner_to_inbound_locked(now);
    }

    size_t best_idx = inbound_.queue.size();
    for (size_t i = 0; i < inbound_.queue.size(); ++i) {
        const auto& q = inbound_.queue[i];
        if (q.deliver_time_sec <= now + 1e-12) {
            if (best_idx == inbound_.queue.size() ||
                q.deliver_time_sec < inbound_.queue[best_idx].deliver_time_sec ||
                (q.deliver_time_sec == inbound_.queue[best_idx].deliver_time_sec &&
                 q.order_id < inbound_.queue[best_idx].order_id)) {
                best_idx = i;
            }
        }
    }
    if (best_idx == inbound_.queue.size()) {
        return size_t{0};
    }

    ScheduledPacket pkt = std::move(inbound_.queue[best_idx]);
    inbound_.queue.erase(inbound_.queue.begin() + static_cast<std::ptrdiff_t>(best_idx));
    out_src = pkt.peer;
    const size_t copy_len = std::min(out_buf.size(), pkt.data.size());
    if (copy_len > 0u) {
        std::memcpy(out_buf.data(), pkt.data.data(), copy_len);
    }
    ++telemetry_.packets_received;
    return copy_len;
}

uint16_t ImpairedTransport::local_port() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return inner_ ? inner_->local_port() : 0u;
}

NetAddress ImpairedTransport::local_address() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return inner_ ? inner_->local_address() : NetAddress{};
}

void ImpairedTransport::close() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    outbound_.queue.clear();
    outbound_.queue.shrink_to_fit();
    inbound_.queue.clear();
    inbound_.queue.shrink_to_fit();
    if (inner_) {
        inner_->close();
    }
}

bool ImpairedTransport::is_open() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return inner_ != nullptr && inner_->is_open();
}

void ImpairedTransport::pump() {
    std::lock_guard<std::mutex> lock(mutex_);
    const double now = current_time_locked();
    flush_outbound_locked(now);
    if (profile_.impair_inbound) {
        drain_inner_to_inbound_locked(now);
    }
}

void ImpairedTransport::pump(double now_sec) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!std::isfinite(now_sec) || now_sec < 0.0) {
        return;
    }
    clock_mode_ = ImpairmentClockMode::Simulated;
    sim_now_sec_ = now_sec;
    flush_outbound_locked(sim_now_sec_);
    if (profile_.impair_inbound) {
        drain_inner_to_inbound_locked(sim_now_sec_);
    }
}

void ImpairedTransport::set_time(double now_sec) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!std::isfinite(now_sec) || now_sec < 0.0) {
        return;
    }
    clock_mode_ = ImpairmentClockMode::Simulated;
    sim_now_sec_ = now_sec;
}

void ImpairedTransport::advance_time(double dt_sec) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clock_mode_ == ImpairmentClockMode::WallClock) {
        sim_now_sec_ = current_time_locked();
        clock_mode_ = ImpairmentClockMode::Simulated;
    }
    if (std::isfinite(dt_sec) && dt_sec > 0.0) {
        sim_now_sec_ += dt_sec;
    }
}

double ImpairedTransport::now_sec() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_time_locked();
}

void ImpairedTransport::set_profile(const NetworkImpairmentProfile& profile) {
    std::lock_guard<std::mutex> lock(mutex_);
    profile_ = sanitize_profile(profile);
    outbound_.rng.seed(profile_.seed ^ 0xA24BAED4963EE407ULL);
    inbound_.rng.seed(profile_.seed ^ 0x9FB21C651E98DF25ULL);
    outbound_.in_bad_state = false;
    inbound_.in_bad_state = false;
    outbound_.bw_initialized = false;
    inbound_.bw_initialized = false;
}

NetworkImpairmentProfile ImpairedTransport::profile() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return profile_;
}

void ImpairedTransport::trigger_blackout(double duration_sec) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!std::isfinite(duration_sec) || duration_sec <= 0.0) {
        manual_blackout_start_sec_ = -1.0;
        manual_blackout_end_sec_ = -1.0;
        return;
    }
    const double now = current_time_locked();
    manual_blackout_start_sec_ = now;
    manual_blackout_end_sec_ = now + std::min(duration_sec, 86400.0);
}

void ImpairedTransport::clear_blackout() {
    std::lock_guard<std::mutex> lock(mutex_);
    manual_blackout_start_sec_ = -1.0;
    manual_blackout_end_sec_ = -1.0;
    profile_.blackout_start_sec = -1.0;
    profile_.blackout_duration_sec = 0.0;
}

ImpairmentTelemetry ImpairedTransport::telemetry() const {
    std::lock_guard<std::mutex> lock(mutex_);
    ImpairmentTelemetry out = telemetry_;
    const double now = current_time_locked();
    out.queued_outbound = static_cast<uint64_t>(outbound_.queue.size());
    out.queued_inbound = static_cast<uint64_t>(inbound_.queue.size());
    out.in_bad_burst_state = outbound_.in_bad_state || inbound_.in_bad_state;
    out.in_blackout = is_blackout_locked(now);

    if (delay_ring_count_ > 0u) {
        std::array<double, kDelaySampleCapacity> sorted{};
        for (size_t i = 0; i < delay_ring_count_; ++i) {
            sorted[i] = delay_ring_[i];
        }
        std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(delay_ring_count_));
        const size_t p95_idx = std::min(
            delay_ring_count_ - 1u,
            static_cast<size_t>(std::ceil(0.95 * static_cast<double>(delay_ring_count_))) - 1u);
        out.p95_added_delay_ms = sorted[p95_idx];
    } else {
        out.p95_added_delay_ms = 0.0;
    }
    return out;
}

void ImpairedTransport::reset_telemetry() {
    std::lock_guard<std::mutex> lock(mutex_);
    telemetry_ = ImpairmentTelemetry{};
    delay_sum_ms_ = 0.0;
    delay_count_ = 0u;
    delay_ring_head_ = 0u;
    delay_ring_count_ = 0u;
}

} // namespace stratum::network
