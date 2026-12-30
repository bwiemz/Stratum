#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace stratum::runtime {

struct SimulationClockConfig {
    double fixed_dt = 1.0 / 60.0;
    float max_frame_dt = 0.1f;
    uint32_t max_substeps = 4;
    float time_scale = 1.0f;
    // Optional hard upper bound on `fixed_tick()`. When set, stepping will NEVER
    // advance `fixed_tick()` past `*target_tick` regardless of frame rate or raw_dt.
    std::optional<uint64_t> target_tick{};
};

class SimulationClock {
public:
    static constexpr double kDefaultFixedDt = 1.0 / 60.0;
    static constexpr double kMinFixedDt = 1.0 / 1000.0;
    static constexpr double kMaxFixedDt = 1.0;
    static constexpr double kStepEpsilon = 1e-6;
    static constexpr float kMaxTimeScale = 16.0f;

    explicit SimulationClock(const SimulationClockConfig& cfg = {}) noexcept;

    void configure(const SimulationClockConfig& cfg) noexcept;
    void reset() noexcept;
    void reset_accumulator() noexcept { accumulator_ = 0.0; }

    // Restores exact simulation clock state from a save-game snapshot.
    void restore_state(double sim_time,
                       uint64_t fixed_tick,
                       double fixed_dt,
                       float time_scale,
                       uint64_t render_frame = 0,
                       double accumulator = 0.0,
                       bool paused = false) noexcept;

    // Advances the clock by `raw_dt` (seconds), returning the number of fixed
    // simulation substeps executed and updating `sim_time()` / `fixed_tick()`.
    uint32_t advance(float raw_dt) noexcept;

    // Advances the clock by `raw_dt` (seconds) while executing at most `max_ticks_this_frame`
    // fixed simulation substeps (also bounded by `max_substeps()` and any configured `target_tick()`).
    uint32_t advance_with_budget(float raw_dt, uint32_t max_ticks_this_frame) noexcept;

    // Advances the clock by `raw_dt`, invoking `on_tick(fixed_dt_f32())` once per
    // fixed substep with `fixed_tick()` and `sim_time()` updated before each call.
    // Bounded by `max_substeps()`, `max_ticks_this_frame`, and any configured `target_tick()`.
    // Returns the number of fixed substeps executed.
    template <typename TickFn>
        requires std::invocable<TickFn&, float>
    uint32_t step_with_budget(float raw_dt, uint32_t max_ticks_this_frame, TickFn&& on_tick) {
        const uint32_t substeps = prepare_frame(raw_dt, max_ticks_this_frame);
        const float dt_f32 = fixed_dt_f32();
        uint32_t executed = 0u;
        for (uint32_t i = 0; i < substeps; ++i) {
            if (target_tick_reached()) {
                accumulator_ = 0.0;
                break;
            }
            sim_time_ += fixed_dt_;
            ++fixed_tick_;
            ++executed;
            if constexpr (std::same_as<std::invoke_result_t<TickFn&, float>, bool>) {
                if (!on_tick(dt_f32)) {
                    break;
                }
            } else {
                on_tick(dt_f32);
            }
        }
        if (target_tick_reached()) {
            accumulator_ = 0.0;
        }
        last_substeps_ = executed;
        return executed;
    }

    // Advances the clock by `raw_dt`, invoking `on_tick(fixed_dt_f32())` once per
    // fixed substep with `fixed_tick()` and `sim_time()` updated before each call.
    // Returns the number of fixed substeps executed.
    template <typename TickFn>
        requires std::invocable<TickFn&, float>
    uint32_t step(float raw_dt, TickFn&& on_tick) {
        return step_with_budget(raw_dt, max_substeps_, std::forward<TickFn>(on_tick));
    }

    // Advances up to `ticks` fixed simulation steps directly (bounded by `target_tick()` when set;
    // zero float32 raw_dt accumulation drift and independent of any residual fractional dt accumulator).
    template <typename TickFn>
        requires std::invocable<TickFn&, float>
    uint32_t step_exact_ticks(uint32_t ticks, TickFn&& on_tick) {
        if (target_tick_.has_value()) {
            const uint64_t rem = (fixed_tick_ >= *target_tick_) ? 0ULL : (*target_tick_ - fixed_tick_);
            ticks = static_cast<uint32_t>(std::min<uint64_t>(ticks, rem));
        }
        if (ticks == 0u) {
            if (target_tick_.has_value() && fixed_tick_ >= *target_tick_) {
                accumulator_ = 0.0;
            }
            return 0u;
        }
        const float dt_f32 = fixed_dt_f32();
        uint32_t executed = 0u;
        for (uint32_t i = 0; i < ticks; ++i) {
            if (target_tick_reached()) {
                accumulator_ = 0.0;
                break;
            }
            ++render_frame_;
            last_raw_dt_ = dt_f32;
            last_scaled_dt_ = dt_f32;
            last_substeps_ = 1u;
            sim_time_ += fixed_dt_;
            ++fixed_tick_;
            ++executed;
            if constexpr (std::same_as<std::invoke_result_t<TickFn&, float>, bool>) {
                if (!on_tick(dt_f32)) {
                    break;
                }
            } else {
                on_tick(dt_f32);
            }
        }
        if (target_tick_reached()) {
            accumulator_ = 0.0;
        }
        return executed;
    }

    // Hard upper bound on `fixed_tick()`: stepping will NEVER advance past `*target_tick`.
    void set_target_tick(uint64_t target_tick) noexcept;
    void clear_target_tick() noexcept { target_tick_.reset(); }
    [[nodiscard]] std::optional<uint64_t> target_tick() const noexcept { return target_tick_; }
    [[nodiscard]] bool has_target_tick() const noexcept { return target_tick_.has_value(); }
    [[nodiscard]] bool target_tick_reached() const noexcept {
        return target_tick_.has_value() && fixed_tick_ >= *target_tick_;
    }

    // Convenience: sets `target_tick` to `fixed_tick() + additional_ticks` (saturating on overflow).
    void set_tick_budget(uint64_t additional_ticks) noexcept;
    // Returns remaining ticks until `target_tick()` (`std::nullopt` when unlimited; 0 when reached).
    [[nodiscard]] std::optional<uint64_t> remaining_tick_budget() const noexcept;

    // Schedules exactly one fixed simulation tick on the next frame while paused.
    void step_single_tick() noexcept { pending_single_step_ = true; }

    void set_paused(bool paused) noexcept;
    [[nodiscard]] bool is_paused() const noexcept { return paused_; }

    void set_time_scale(float scale) noexcept;
    [[nodiscard]] float time_scale() const noexcept { return time_scale_; }

    void set_fixed_dt(double dt_sec) noexcept;
    [[nodiscard]] double fixed_dt() const noexcept { return fixed_dt_; }
    [[nodiscard]] float fixed_dt_f32() const noexcept { return static_cast<float>(fixed_dt_); }
    [[nodiscard]] float max_frame_dt() const noexcept { return max_frame_dt_; }
    [[nodiscard]] uint32_t max_substeps() const noexcept { return max_substeps_; }

    [[nodiscard]] double accumulator() const noexcept { return accumulator_ > 0.0 ? accumulator_ : 0.0; }
    [[nodiscard]] double exact_accumulator() const noexcept { return accumulator_; }
    [[nodiscard]] float interpolation_alpha() const noexcept;
    [[nodiscard]] double sim_time() const noexcept { return sim_time_; }
    [[nodiscard]] uint64_t fixed_tick() const noexcept { return fixed_tick_; }
    [[nodiscard]] uint64_t render_frame() const noexcept { return render_frame_; }
    [[nodiscard]] float last_raw_dt() const noexcept { return last_raw_dt_; }
    [[nodiscard]] float last_scaled_dt() const noexcept { return last_scaled_dt_; }
    [[nodiscard]] uint32_t last_substeps() const noexcept { return last_substeps_; }

    // Deterministic 64-bit FNV-1a state hash over fixed-step simulation clock state
    // (fixed_tick, sim_time, fixed_dt, time_scale, paused — intentionally excludes
    // render_frame & variable raw_dt so 30/60/120/240 FPS runs produce identical hashes).
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    [[nodiscard]] uint32_t prepare_frame(float raw_dt, uint32_t max_ticks_this_frame) noexcept;

    double fixed_dt_ = kDefaultFixedDt;
    float max_frame_dt_ = 0.1f;
    uint32_t max_substeps_ = 4;
    float time_scale_ = 1.0f;
    std::optional<uint64_t> target_tick_{};
    bool paused_ = false;
    bool pending_single_step_ = false;

    double accumulator_ = 0.0;
    double sim_time_ = 0.0;
    uint64_t fixed_tick_ = 0;
    uint64_t render_frame_ = 0;
    float last_raw_dt_ = 0.0f;
    float last_scaled_dt_ = 0.0f;
    uint32_t last_substeps_ = 0;
};

} // namespace stratum::runtime
