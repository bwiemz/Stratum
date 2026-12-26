#include "stratum/network/prediction.hpp"

#include <cmath>

namespace stratum::network {

PredictionState PredictionController::default_step(const PredictionState& state,
                                                   const ClientInputCmd& cmd) noexcept {
    const float dt = (cmd.dt > 0.0f) ? cmd.dt : (1.0f / 60.0f);
    const Vec3 input_vel(cmd.move_x, cmd.move_y, cmd.move_z);
    // Deterministic semi-implicit integration matching simple kinematic/velocity step
    PredictionState next;
    next.velocity = input_vel;
    next.position = state.position + next.velocity * dt;
    return next;
}

void PredictionController::reset() noexcept {
    for (PredictionEntry& e : ring_) {
        e = PredictionEntry{};
    }
    latest_state_ = PredictionState{};
    oldest_unacked_seq_ = 0;
    latest_input_seq_ = 0;
    has_history_ = false;
}

void PredictionController::record_input(uint16_t input_seq,
                                        const ClientInputCmd& cmd,
                                        const PredictionState& predicted_state) noexcept {
    if (!has_history_) {
        has_history_ = true;
        oldest_unacked_seq_ = input_seq;
        latest_input_seq_ = input_seq;
    } else {
        if (seq_greater_than(input_seq, latest_input_seq_)) {
            latest_input_seq_ = input_seq;
            // Keep at most kRingCapacity consecutive entries from latest_input_seq_
            const int32_t span = seq_diff(latest_input_seq_, oldest_unacked_seq_);
            if (span >= static_cast<int32_t>(kRingCapacity)) {
                const uint16_t new_oldest = static_cast<uint16_t>(
                    latest_input_seq_ - static_cast<uint16_t>(kRingCapacity - 1u));
                uint16_t s = oldest_unacked_seq_;
                while (s != new_oldest) {
                    ring_[s & (kRingCapacity - 1u)].occupied = false;
                    s = static_cast<uint16_t>(s + 1u);
                }
                oldest_unacked_seq_ = new_oldest;
            }
        } else if (seq_greater_than(oldest_unacked_seq_, input_seq)) {
            // Out-of-order older input inside capacity window
            if (seq_diff(latest_input_seq_, input_seq) < static_cast<int32_t>(kRingCapacity)) {
                oldest_unacked_seq_ = input_seq;
            } else {
                return;
            }
        }
    }

    PredictionEntry& slot = ring_[input_seq & (kRingCapacity - 1u)];
    slot.input_seq = input_seq;
    slot.cmd = cmd;
    slot.state = predicted_state;
    slot.occupied = true;
    latest_state_ = predicted_state;
}

ReconcileResult PredictionController::reconcile(const ServerSnapshot& auth,
                                                const StepFn& step_fn) {
    ReconcileResult res{};
    res.final_state = latest_state_;

    if (!has_history_) {
        return res;
    }

    // Wrap-safe verification that ack_input_seq lies in [oldest_unacked_seq_, latest_input_seq_]
    if (!seq_in_range(auth.ack_input_seq, oldest_unacked_seq_, latest_input_seq_)) {
        return res;
    }

    const PredictionEntry& ack_entry = ring_[auth.ack_input_seq & (kRingCapacity - 1u)];
    if (!ack_entry.occupied || ack_entry.input_seq != auth.ack_input_seq) {
        return res;
    }

    res.accepted = true;
    res.error_distance = length(auth.auth_position - ack_entry.state.position);
    res.mispredicted = (res.error_distance > kMispredictionThreshold);

    // Prune entries in [oldest_unacked_seq_, auth.ack_input_seq]
    uint16_t prune = oldest_unacked_seq_;
    while (true) {
        ring_[prune & (kRingCapacity - 1u)].occupied = false;
        if (prune == auth.ack_input_seq) {
            break;
        }
        prune = static_cast<uint16_t>(prune + 1u);
    }

    if (auth.ack_input_seq == latest_input_seq_) {
        has_history_ = false;
        oldest_unacked_seq_ = static_cast<uint16_t>(auth.ack_input_seq + 1u);
        if (res.mispredicted) {
            latest_state_ = PredictionState{auth.auth_position, auth.auth_velocity};
        }
        res.final_state = latest_state_;
        return res;
    }

    oldest_unacked_seq_ = static_cast<uint16_t>(auth.ack_input_seq + 1u);

    if (!res.mispredicted) {
        res.final_state = latest_state_;
        return res;
    }

    // Misprediction detected: rewind to authoritative state and replay (ack_input_seq + 1 .. latest_input_seq]
    PredictionState cur{auth.auth_position, auth.auth_velocity};
    uint16_t s = oldest_unacked_seq_;
    while (true) {
        PredictionEntry& entry = ring_[s & (kRingCapacity - 1u)];
        if (entry.occupied && entry.input_seq == s) {
            cur = step_fn ? step_fn(cur, entry.cmd) : default_step(cur, entry.cmd);
            entry.state = cur;
            ++res.replayed_count;
        }
        if (s == latest_input_seq_) {
            break;
        }
        s = static_cast<uint16_t>(s + 1u);
    }

    latest_state_ = cur;
    res.final_state = cur;
    return res;
}

size_t PredictionController::unacked_count() const noexcept {
    if (!has_history_) {
        return 0;
    }
    size_t n = 0;
    uint16_t s = oldest_unacked_seq_;
    while (true) {
        const PredictionEntry& e = ring_[s & (kRingCapacity - 1u)];
        if (e.occupied && e.input_seq == s) {
            ++n;
        }
        if (s == latest_input_seq_) {
            break;
        }
        s = static_cast<uint16_t>(s + 1u);
    }
    return n;
}

const PredictionEntry* PredictionController::find_entry(uint16_t input_seq) const noexcept {
    if (!has_history_ || !seq_in_range(input_seq, oldest_unacked_seq_, latest_input_seq_)) {
        return nullptr;
    }
    const PredictionEntry& e = ring_[input_seq & (kRingCapacity - 1u)];
    if (!e.occupied || e.input_seq != input_seq) {
        return nullptr;
    }
    return &e;
}

} // namespace stratum::network
