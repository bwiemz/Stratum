#include "stratum/runtime/fixed_step_clock.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace stratum::runtime {

SimulationClock::SimulationClock(const SimulationClockConfig& cfg) noexcept {
    configure(cfg);
}

void SimulationClock::configure(const SimulationClockConfig& cfg) noexcept {
    if (std::isfinite(cfg.fixed_dt) && cfg.fixed_dt > 0.0) {
        fixed_dt_ = std::clamp(cfg.fixed_dt, kMinFixedDt, kMaxFixedDt);
    } else {
        fixed_dt_ = kDefaultFixedDt;
    }

    if (std::isfinite(cfg.max_frame_dt) && cfg.max_frame_dt > 0.0f) {
        max_frame_dt_ = cfg.max_frame_dt;
    } else {
        max_frame_dt_ = 0.1f;
    }

    max_substeps_ = std::clamp(cfg.max_substeps, 1u, 32u);
    set_time_scale(cfg.time_scale);
    if (cfg.target_tick.has_value()) {
        set_target_tick(*cfg.target_tick);
    } else {
        clear_target_tick();
    }
}

void SimulationClock::reset() noexcept {
    accumulator_ = 0.0;
    sim_time_ = 0.0;
    fixed_tick_ = 0;
    render_frame_ = 0;
    last_raw_dt_ = 0.0f;
    last_scaled_dt_ = 0.0f;
    last_substeps_ = 0;
    pending_single_step_ = false;
}

void SimulationClock::restore_state(double sim_time,
                                    uint64_t fixed_tick,
                                    double fixed_dt,
                                    float time_scale,
                                    uint64_t render_frame,
                                    double accumulator,
                                    bool paused) noexcept {
    if (std::isfinite(fixed_dt) && fixed_dt > 0.0) {
        fixed_dt_ = std::clamp(fixed_dt, kMinFixedDt, kMaxFixedDt);
    } else {
        fixed_dt_ = kDefaultFixedDt;
    }
    set_time_scale(time_scale);
    sim_time_ = (std::isfinite(sim_time) && sim_time >= 0.0) ? sim_time : 0.0;
    fixed_tick_ = fixed_tick;
    render_frame_ = render_frame;
    // Preserve signed negative epsilon residual in [-kStepEpsilon, +inf) so mid-session
    // save -> load -> resume reproduces exact substep boundary timing with zero drift.
    accumulator_ = (std::isfinite(accumulator) && accumulator >= -kStepEpsilon) ? accumulator : 0.0;
    paused_ = paused;
    pending_single_step_ = false;
    last_raw_dt_ = 0.0f;
    last_scaled_dt_ = 0.0f;
    last_substeps_ = 0;
}

void SimulationClock::set_paused(bool paused) noexcept {
    if (paused_ == paused) {
        return;
    }
    paused_ = paused;
    accumulator_ = 0.0;
    if (!paused_) {
        pending_single_step_ = false;
    }
}

void SimulationClock::set_time_scale(float scale) noexcept {
    if (!std::isfinite(scale) || scale < 0.0f) {
        time_scale_ = 0.0f;
        return;
    }
    time_scale_ = std::min(scale, kMaxTimeScale);
}

void SimulationClock::set_fixed_dt(double dt_sec) noexcept {
    if (std::isfinite(dt_sec) && dt_sec >= kMinFixedDt && dt_sec <= kMaxFixedDt) {
        fixed_dt_ = dt_sec;
    }
}

float SimulationClock::interpolation_alpha() const noexcept {
    if (fixed_dt_ <= 0.0) {
        return 0.0f;
    }
    return static_cast<float>(std::clamp(accumulator_ / fixed_dt_, 0.0, 1.0));
}

void SimulationClock::set_target_tick(uint64_t target_tick) noexcept {
    target_tick_ = target_tick;
    if (fixed_tick_ >= target_tick) {
        accumulator_ = 0.0;
    }
}

void SimulationClock::set_tick_budget(uint64_t additional_ticks) noexcept {
    if (std::numeric_limits<uint64_t>::max() - fixed_tick_ < additional_ticks) {
        target_tick_ = std::numeric_limits<uint64_t>::max();
    } else {
        target_tick_ = fixed_tick_ + additional_ticks;
    }
    if (additional_ticks == 0ULL) {
        accumulator_ = 0.0;
    }
}

std::optional<uint64_t> SimulationClock::remaining_tick_budget() const noexcept {
    if (!target_tick_.has_value()) {
        return std::nullopt;
    }
    return (fixed_tick_ >= *target_tick_) ? 0ULL : (*target_tick_ - fixed_tick_);
}

uint32_t SimulationClock::advance(float raw_dt) noexcept {
    return step(raw_dt, [](float) noexcept {});
}

uint32_t SimulationClock::advance_with_budget(float raw_dt, uint32_t max_ticks_this_frame) noexcept {
    return step_with_budget(raw_dt, max_ticks_this_frame, [](float) noexcept {});
}

uint32_t SimulationClock::prepare_frame(float raw_dt, uint32_t max_ticks_this_frame) noexcept {
    ++render_frame_;

    const float safe_raw_dt = (std::isfinite(raw_dt) && raw_dt > 0.0f)
                                  ? std::min(raw_dt, max_frame_dt_)
                                  : 0.0f;
    last_raw_dt_ = safe_raw_dt;

    uint32_t effective_cap = std::min(max_substeps_, max_ticks_this_frame);
    uint64_t target_rem = std::numeric_limits<uint64_t>::max();
    if (target_tick_.has_value()) {
        target_rem = (fixed_tick_ >= *target_tick_) ? 0ULL : (*target_tick_ - fixed_tick_);
        effective_cap = static_cast<uint32_t>(std::min<uint64_t>(effective_cap, target_rem));
    }

    if (effective_cap == 0u) {
        pending_single_step_ = false;
        if (target_tick_.has_value() && fixed_tick_ >= *target_tick_) {
            accumulator_ = 0.0;
        }
        last_scaled_dt_ = 0.0f;
        last_substeps_ = 0u;
        return 0u;
    }

    if (paused_) {
        if (pending_single_step_) {
            pending_single_step_ = false;
            last_scaled_dt_ = fixed_dt_f32();
            last_substeps_ = 1u;
            if (target_tick_.has_value() && target_rem <= 1ULL) {
                accumulator_ = 0.0;
            }
            return 1u;
        }
        last_scaled_dt_ = 0.0f;
        last_substeps_ = 0u;
        return 0u;
    }

    pending_single_step_ = false;

    const double scaled_dt = static_cast<double>(safe_raw_dt) * static_cast<double>(time_scale_);
    const double max_budget = fixed_dt_ * static_cast<double>(effective_cap);
    const double clamped_scaled = std::min(scaled_dt, max_budget);
    last_scaled_dt_ = static_cast<float>(clamped_scaled);

    accumulator_ += clamped_scaled;

    uint32_t substeps = 0u;
    while (accumulator_ + kStepEpsilon >= fixed_dt_ && substeps < effective_cap) {
        accumulator_ -= fixed_dt_;
        ++substeps;
    }

    if (target_tick_.has_value() && static_cast<uint64_t>(substeps) >= target_rem) {
        // Reached exact target_tick boundary: discard any leftover fractional time so
        // extending/clearing the budget later never fires a phantom carry-over tick.
        accumulator_ = 0.0;
    } else if (substeps == effective_cap && accumulator_ >= fixed_dt_) {
        accumulator_ = 0.0;
    }

    last_substeps_ = substeps;
    return substeps;
}

uint64_t SimulationClock::compute_state_hash() const noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u8 = [&](uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](float v) noexcept {
        if (v == 0.0f) v = 0.0f;
        mix_u32(std::bit_cast<uint32_t>(v));
    };
    auto mix_f64 = [&](double v) noexcept {
        if (v == 0.0) v = 0.0;
        mix_u64(std::bit_cast<uint64_t>(v));
    };

    mix_u64(fixed_tick_);
    mix_f64(sim_time_);
    mix_f64(fixed_dt_);
    mix_f32(time_scale_);
    mix_u8(paused_ ? 1u : 0u);
    return h;
}

} // namespace stratum::runtime
