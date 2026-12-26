#include "stratum/runtime/fixed_step_clock.hpp"

#include <algorithm>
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
    accumulator_ = (std::isfinite(accumulator) && accumulator >= 0.0) ? accumulator : 0.0;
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

float SimulationClock::interpolation_alpha() const noexcept {
    if (fixed_dt_ <= 0.0) {
        return 0.0f;
    }
    return static_cast<float>(std::clamp(accumulator_ / fixed_dt_, 0.0, 1.0));
}

uint32_t SimulationClock::advance(float raw_dt) noexcept {
    return step(raw_dt, [](float) noexcept {});
}

uint32_t SimulationClock::prepare_frame(float raw_dt) noexcept {
    ++render_frame_;

    const float safe_raw_dt = (std::isfinite(raw_dt) && raw_dt > 0.0f)
                                  ? std::min(raw_dt, max_frame_dt_)
                                  : 0.0f;
    last_raw_dt_ = safe_raw_dt;

    if (paused_) {
        if (pending_single_step_) {
            pending_single_step_ = false;
            last_scaled_dt_ = fixed_dt_f32();
            last_substeps_ = 1;
            return 1u;
        }
        last_scaled_dt_ = 0.0f;
        last_substeps_ = 0;
        return 0u;
    }

    pending_single_step_ = false;

    const double scaled_dt = static_cast<double>(safe_raw_dt) * static_cast<double>(time_scale_);
    const double max_budget = fixed_dt_ * static_cast<double>(max_substeps_);
    const double clamped_scaled = std::min(scaled_dt, max_budget);
    last_scaled_dt_ = static_cast<float>(clamped_scaled);

    accumulator_ += clamped_scaled;

    uint32_t substeps = 0;
    while (accumulator_ + kStepEpsilon >= fixed_dt_ && substeps < max_substeps_) {
        accumulator_ -= fixed_dt_;
        ++substeps;
    }

    if (substeps == max_substeps_ && accumulator_ >= fixed_dt_) {
        accumulator_ = 0.0;
    }

    last_substeps_ = substeps;
    return substeps;
}

} // namespace stratum::runtime
