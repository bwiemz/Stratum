#pragma once

#include "stratum/core/math.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/replication.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace stratum::network {

struct PredictionState {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 velocity{0.0f, 0.0f, 0.0f};
};

struct PredictionEntry {
    uint16_t input_seq = 0;
    ClientInputCmd cmd{};
    PredictionState state{};
    bool occupied = false;
};

struct ServerSnapshot {
    uint16_t ack_input_seq = 0;
    Vec3 auth_position{0.0f, 0.0f, 0.0f};
    Vec3 auth_velocity{0.0f, 0.0f, 0.0f};
};

struct ReconcileResult {
    bool accepted = false;
    bool mispredicted = false;
    uint32_t replayed_count = 0;
    float error_distance = 0.0f;
    PredictionState final_state{};
};

class PredictionController {
public:
    static constexpr size_t kRingCapacity = 128u;
    static constexpr float kMispredictionThreshold = 1e-3f;

    using StepFn = std::function<PredictionState(const PredictionState&, const ClientInputCmd&)>;

    PredictionController() noexcept = default;

    [[nodiscard]] static PredictionState default_step(const PredictionState& state,
                                                      const ClientInputCmd& cmd) noexcept;

    void reset() noexcept;

    void record_input(uint16_t input_seq,
                      const ClientInputCmd& cmd,
                      const PredictionState& predicted_state) noexcept;

    [[nodiscard]] ReconcileResult reconcile(const ServerSnapshot& auth,
                                            const StepFn& step_fn = {});

    [[nodiscard]] size_t unacked_count() const noexcept;
    [[nodiscard]] bool has_history() const noexcept { return has_history_; }
    [[nodiscard]] uint16_t oldest_unacked_seq() const noexcept { return oldest_unacked_seq_; }
    [[nodiscard]] uint16_t latest_input_seq() const noexcept { return latest_input_seq_; }
    [[nodiscard]] const PredictionState& latest_state() const noexcept { return latest_state_; }
    [[nodiscard]] const PredictionEntry* find_entry(uint16_t input_seq) const noexcept;

private:
    std::array<PredictionEntry, kRingCapacity> ring_{};
    PredictionState latest_state_{};
    uint16_t oldest_unacked_seq_ = 0;
    uint16_t latest_input_seq_ = 0;
    bool has_history_ = false;
};

} // namespace stratum::network
