#include "stratum/animation/state_machine.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/core/hash.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace stratum::animation {

void AnimationStateMachine::bind(const Skeleton* skeleton, std::span<const AnimationClip> clips) noexcept {
    bound_skeleton_ = skeleton;
    bound_clips_ = clips;
}

uint32_t AnimationStateMachine::add_state(AnimState state) {
    const uint32_t idx = static_cast<uint32_t>(states_.size());
    states_.push_back(std::move(state));
    return idx;
}

void AnimationStateMachine::add_transition(AnimTransition transition) {
    transitions_.push_back(std::move(transition));
}

bool AnimationStateMachine::add_transition(std::string_view from_name,
                                           std::string_view to_name,
                                           float crossfade_sec,
                                           std::vector<TransitionCondition> conditions,
                                           bool has_exit_time,
                                           float exit_time_normalized) {
    auto from_idx = find_state(from_name);
    auto to_idx = find_state(to_name);
    if (!from_idx || !to_idx) {
        return false;
    }
    AnimTransition tr{};
    tr.from_state = *from_idx;
    tr.to_state = *to_idx;
    tr.crossfade_sec = std::max(0.0f, crossfade_sec);
    tr.has_exit_time = has_exit_time;
    tr.exit_time_normalized = std::clamp(exit_time_normalized, 0.0f, 1.0f);
    tr.conditions = std::move(conditions);
    transitions_.push_back(std::move(tr));
    return true;
}

bool AnimationStateMachine::set_current_state(uint32_t state_index) noexcept {
    if (state_index >= states_.size()) {
        return false;
    }
    current_state_ = state_index;
    current_time_ = 0.0f;
    in_transition_ = false;
    next_state_ = 0;
    next_time_ = 0.0f;
    transition_duration_ = 0.0f;
    transition_elapsed_ = 0.0f;
    return true;
}

bool AnimationStateMachine::set_current_state(std::string_view name) noexcept {
    auto idx = find_state(name);
    return idx ? set_current_state(*idx) : false;
}

void AnimationStateMachine::define_param(std::string name, AnimParamType type) {
    auto& p = params_[std::move(name)];
    p.type = type;
}

void AnimationStateMachine::set_trigger(std::string_view name) {
    auto it = params_.find(std::string(name));
    if (it == params_.end()) {
        AnimParamValue v{};
        v.type = AnimParamType::Trigger;
        v.trigger_pending = true;
        params_.emplace(std::string(name), v);
    } else {
        it->second.type = AnimParamType::Trigger;
        it->second.trigger_pending = true;
    }
}

void AnimationStateMachine::reset_trigger(std::string_view name) {
    auto it = params_.find(std::string(name));
    if (it != params_.end()) {
        it->second.trigger_pending = false;
    }
}

void AnimationStateMachine::set_float(std::string_view name, float value) {
    auto it = params_.find(std::string(name));
    if (it == params_.end()) {
        AnimParamValue v{};
        v.type = AnimParamType::Float;
        v.float_val = value;
        params_.emplace(std::string(name), v);
    } else {
        it->second.type = AnimParamType::Float;
        it->second.float_val = value;
    }
}

void AnimationStateMachine::set_bool(std::string_view name, bool value) {
    auto it = params_.find(std::string(name));
    if (it == params_.end()) {
        AnimParamValue v{};
        v.type = AnimParamType::Bool;
        v.bool_val = value;
        params_.emplace(std::string(name), v);
    } else {
        it->second.type = AnimParamType::Bool;
        it->second.bool_val = value;
    }
}

float AnimationStateMachine::get_float(std::string_view name, float fallback) const noexcept {
    auto it = params_.find(std::string(name));
    if (it == params_.end()) {
        return fallback;
    }
    return it->second.float_val;
}

bool AnimationStateMachine::get_bool(std::string_view name, bool fallback) const noexcept {
    auto it = params_.find(std::string(name));
    if (it == params_.end()) {
        return fallback;
    }
    return it->second.bool_val;
}

std::optional<uint32_t> AnimationStateMachine::find_state(std::string_view name) const noexcept {
    for (uint32_t i = 0; i < states_.size(); ++i) {
        if (states_[i].name == name) {
            return i;
        }
    }
    return std::nullopt;
}

std::string_view AnimationStateMachine::current_state_name() const noexcept {
    if (current_state_ < states_.size()) {
        return states_[current_state_].name;
    }
    return {};
}

float AnimationStateMachine::transition_alpha() const noexcept {
    if (!in_transition_ || transition_duration_ <= 1e-6f) {
        return 0.0f;
    }
    return std::clamp(transition_elapsed_ / transition_duration_, 0.0f, 1.0f);
}

bool AnimationStateMachine::evaluate_condition(const TransitionCondition& cond) const noexcept {
    auto it = params_.find(cond.param_name);
    if (it == params_.end()) {
        return false;
    }
    const AnimParamValue& val = it->second;
    switch (val.type) {
        case AnimParamType::Trigger:
            return val.trigger_pending;
        case AnimParamType::Bool:
            if (cond.op == CompareOp::NotEqual) {
                return val.bool_val != cond.bool_value;
            }
            return val.bool_val == cond.bool_value;
        case AnimParamType::Float:
            switch (cond.op) {
                case CompareOp::Equal: return std::abs(val.float_val - cond.float_threshold) <= 1e-5f;
                case CompareOp::NotEqual: return std::abs(val.float_val - cond.float_threshold) > 1e-5f;
                case CompareOp::Greater: return val.float_val > cond.float_threshold;
                case CompareOp::Less: return val.float_val < cond.float_threshold;
                case CompareOp::GreaterEqual: return val.float_val >= cond.float_threshold;
                case CompareOp::LessEqual: return val.float_val <= cond.float_threshold;
            }
            return false;
    }
    return false;
}

bool AnimationStateMachine::can_transition(const AnimTransition& tr,
                                           std::span<const AnimationClip> clips) const noexcept {
    if (tr.from_state != current_state_ || tr.to_state >= states_.size()) {
        return false;
    }
    if (tr.has_exit_time) {
        const AnimState& st = states_[current_state_];
        float dur = 0.0f;
        if (st.clip_index < clips.size()) {
            dur = clips[st.clip_index].duration_sec;
        }
        const float norm_t = (dur > 1e-6f) ? (current_time_ / dur) : 1.0f;
        if (norm_t < tr.exit_time_normalized) {
            return false;
        }
    }
    for (const TransitionCondition& cond : tr.conditions) {
        if (!evaluate_condition(cond)) {
            return false;
        }
    }
    return true;
}

void AnimationStateMachine::sample_state_pose(uint32_t state_idx,
                                              float time_sec,
                                              const Skeleton* skel,
                                              std::span<const AnimationClip> clips,
                                              std::span<PoseTrs> out_pose,
                                              std::span<float> out_morph_weights) const noexcept {
    if (skel != nullptr) {
        skel->fill_rest_pose(out_pose);
    }
    if (state_idx >= states_.size()) {
        return;
    }
    const AnimState& st = states_[state_idx];
    if (st.clip_index < clips.size()) {
        clips[st.clip_index].sample_pose(time_sec, st.looping, out_pose);
        if (!out_morph_weights.empty()) {
            clips[st.clip_index].sample_morph_weights(time_sec, st.looping, out_morph_weights);
        }
    }
}

void AnimationStateMachine::step(float dt, std::span<PoseTrs> out_pose) {
    if (bound_skeleton_ != nullptr) {
        step(dt, *bound_skeleton_, bound_clips_, out_pose);
    } else {
        step(dt, bound_clips_, out_pose);
    }
}

void AnimationStateMachine::step(float dt,
                                 std::span<const AnimationClip> clips,
                                 std::span<PoseTrs> out_pose) {
    if (bound_skeleton_ != nullptr) {
        step(dt, *bound_skeleton_, clips, out_pose);
        return;
    }
    const float safe_dt = std::max(dt, 0.0f);
    if (states_.empty() || current_state_ >= states_.size()) {
        return;
    }

    current_time_ += safe_dt * states_[current_state_].speed;
    if (in_transition_) {
        next_time_ += safe_dt * states_[next_state_].speed;
        transition_elapsed_ += safe_dt;
    } else {
        for (const AnimTransition& tr : transitions_) {
            if (can_transition(tr, clips)) {
                for (const TransitionCondition& cond : tr.conditions) {
                    auto pit = params_.find(cond.param_name);
                    if (pit != params_.end() && pit->second.type == AnimParamType::Trigger) {
                        pit->second.trigger_pending = false;
                    }
                }
                if (tr.crossfade_sec <= 1e-5f) {
                    current_state_ = tr.to_state;
                    current_time_ = 0.0f;
                } else {
                    in_transition_ = true;
                    next_state_ = tr.to_state;
                    next_time_ = 0.0f;
                    transition_duration_ = tr.crossfade_sec;
                    transition_elapsed_ = 0.0f;
                }
                break;
            }
        }
    }

    if (in_transition_) {
        const size_t n = out_pose.size();
        scratch_a_.assign(out_pose.begin(), out_pose.end());
        scratch_b_.assign(out_pose.begin(), out_pose.end());
        sample_state_pose(current_state_, current_time_, nullptr, clips, std::span<PoseTrs>(scratch_a_.data(), n));
        sample_state_pose(next_state_, next_time_, nullptr, clips, std::span<PoseTrs>(scratch_b_.data(), n));
        const float alpha = transition_alpha();
        blend_poses(scratch_a_, scratch_b_, alpha, out_pose);

        if (transition_elapsed_ >= transition_duration_) {
            current_state_ = next_state_;
            current_time_ = next_time_;
            in_transition_ = false;
            next_state_ = 0;
            next_time_ = 0.0f;
            transition_duration_ = 0.0f;
            transition_elapsed_ = 0.0f;
        }
    } else {
        sample_state_pose(current_state_, current_time_, nullptr, clips, out_pose);
    }
}

void AnimationStateMachine::step(float dt,
                                 const Skeleton& skel,
                                 std::span<const AnimationClip> clips,
                                 std::span<PoseTrs> out_pose) {
    step_advanced(dt, skel, clips, out_pose);
}

void AnimationStateMachine::step_advanced(float dt,
                                          const Skeleton& skel,
                                          std::span<const AnimationClip> clips,
                                          std::span<PoseTrs> out_pose,
                                          std::span<float> out_morph_weights,
                                          const RootMotionConfig* root_motion_cfg,
                                          RootMotionDelta* out_root_motion,
                                          std::vector<FiredAnimEvent>* out_events,
                                          ecs::Entity entity,
                                          uint32_t layer_index) {
    if (out_root_motion) {
        *out_root_motion = RootMotionDelta::identity();
    }
    const float safe_dt = std::max(dt, 0.0f);
    if (states_.empty() || current_state_ >= states_.size()) {
        skel.fill_rest_pose(out_pose);
        return;
    }

    const uint32_t prev_state = current_state_;
    const float prev_curr_time = current_time_;
    const float prev_next_time = next_time_;
    const bool was_in_transition = in_transition_;
    bool instant_transitioned = false;
    float instant_old_end_time = 0.0f;

    current_time_ += safe_dt * states_[current_state_].speed;
    if (in_transition_) {
        next_time_ += safe_dt * states_[next_state_].speed;
        transition_elapsed_ += safe_dt;
    } else {
        for (const AnimTransition& tr : transitions_) {
            if (can_transition(tr, clips)) {
                for (const TransitionCondition& cond : tr.conditions) {
                    auto pit = params_.find(cond.param_name);
                    if (pit != params_.end() && pit->second.type == AnimParamType::Trigger) {
                        pit->second.trigger_pending = false;
                    }
                }
                if (tr.crossfade_sec <= 1e-5f) {
                    instant_transitioned = true;
                    instant_old_end_time = current_time_;
                    current_state_ = tr.to_state;
                    current_time_ = 0.0f;
                } else {
                    in_transition_ = true;
                    next_state_ = tr.to_state;
                    next_time_ = 0.0f;
                    transition_duration_ = tr.crossfade_sec;
                    transition_elapsed_ = 0.0f;
                }
                break;
            }
        }
    }

    auto emit_state_events = [&](uint32_t st_idx, float t0, float t1) {
        if (!out_events || st_idx >= states_.size() || t1 <= t0) {
            return;
        }
        const AnimState& st = states_[st_idx];
        if (st.clip_index >= clips.size()) {
            return;
        }
        std::vector<const AnimEvent*> evs;
        clips[st.clip_index].collect_events(t0, t1, st.looping, evs);
        for (const AnimEvent* ev : evs) {
            out_events->push_back(FiredAnimEvent{
                entity,
                st.clip_index,
                layer_index,
                ev->time_sec,
                ev->param,
                ev->name
            });
        }
    };

    auto eval_state_rm = [&](uint32_t st_idx, float t0, float t1) noexcept -> RootMotionDelta {
        if (!root_motion_cfg || !root_motion_cfg->enabled || st_idx >= states_.size()) {
            return RootMotionDelta::identity();
        }
        const AnimState& st = states_[st_idx];
        if (st.clip_index >= clips.size()) {
            return RootMotionDelta::identity();
        }
        return extract_clip_root_motion(clips[st.clip_index], skel, t0, t1, st.looping, *root_motion_cfg);
    };

    if (in_transition_) {
        const size_t n = out_pose.size();
        scratch_a_.resize(n);
        scratch_b_.resize(n);
        std::vector<float> morph_a(out_morph_weights.begin(), out_morph_weights.end());
        std::vector<float> morph_b(out_morph_weights.begin(), out_morph_weights.end());

        sample_state_pose(current_state_, current_time_, &skel, clips,
                          std::span<PoseTrs>(scratch_a_.data(), n), morph_a);
        sample_state_pose(next_state_, next_time_, &skel, clips,
                          std::span<PoseTrs>(scratch_b_.data(), n), morph_b);
        const float alpha = transition_alpha();
        blend_poses(scratch_a_, scratch_b_, alpha, out_pose);
        if (!out_morph_weights.empty()) {
            blend_morph_weights(morph_a, morph_b, alpha, out_morph_weights);
        }

        emit_state_events(current_state_, prev_curr_time, current_time_);
        if (was_in_transition) {
            emit_state_events(next_state_, prev_next_time, next_time_);
        }
        if (out_root_motion && root_motion_cfg && root_motion_cfg->enabled) {
            const RootMotionDelta rm_a = eval_state_rm(current_state_, prev_curr_time, current_time_);
            const RootMotionDelta rm_b = was_in_transition
                ? eval_state_rm(next_state_, prev_next_time, next_time_)
                : RootMotionDelta::identity();
            *out_root_motion = blend_root_motion(rm_a, rm_b, alpha);
        }

        if (transition_elapsed_ >= transition_duration_) {
            current_state_ = next_state_;
            current_time_ = next_time_;
            in_transition_ = false;
            next_state_ = 0;
            next_time_ = 0.0f;
            transition_duration_ = 0.0f;
            transition_elapsed_ = 0.0f;
        }
    } else {
        sample_state_pose(current_state_, current_time_, &skel, clips, out_pose, out_morph_weights);
        if (!was_in_transition) {
            if (instant_transitioned) {
                // On an instant cut, attribute the elapsed dt to the pre-cut state only;
                // never feed the old state's prev_curr_time into the newly entered state at t=0.
                emit_state_events(prev_state, prev_curr_time, instant_old_end_time);
                if (out_root_motion && root_motion_cfg && root_motion_cfg->enabled) {
                    *out_root_motion = eval_state_rm(prev_state, prev_curr_time, instant_old_end_time);
                }
            } else {
                emit_state_events(current_state_, prev_curr_time, current_time_);
                if (out_root_motion && root_motion_cfg && root_motion_cfg->enabled) {
                    *out_root_motion = eval_state_rm(current_state_, prev_curr_time, current_time_);
                }
            }
        }
    }
}

AnimationStateMachine::StateSnapshot AnimationStateMachine::capture_snapshot() const {
    StateSnapshot snap{};
    snap.current_state = current_state_;
    snap.current_time = current_time_;
    snap.in_transition = in_transition_;
    snap.next_state = next_state_;
    snap.next_time = next_time_;
    snap.transition_duration = transition_duration_;
    snap.transition_elapsed = transition_elapsed_;
    snap.params.reserve(params_.size());
    for (const auto& [name, val] : params_) {
        snap.params.push_back(ParamSnapshot{
            name, val.type, val.bool_val, val.float_val, val.trigger_pending
        });
    }
    std::sort(snap.params.begin(), snap.params.end(),
              [](const ParamSnapshot& a, const ParamSnapshot& b) noexcept { return a.name < b.name; });
    return snap;
}

void AnimationStateMachine::restore_snapshot(const StateSnapshot& snap) {
    current_state_ = (!states_.empty() && snap.current_state < states_.size()) ? snap.current_state : 0u;
    current_time_ = std::isfinite(snap.current_time) ? snap.current_time : 0.0f;
    in_transition_ = snap.in_transition && (!states_.empty() && snap.next_state < states_.size());
    next_state_ = (!states_.empty() && snap.next_state < states_.size()) ? snap.next_state : 0u;
    next_time_ = std::isfinite(snap.next_time) ? snap.next_time : 0.0f;
    transition_duration_ = std::isfinite(snap.transition_duration) ? std::max(0.0f, snap.transition_duration) : 0.0f;
    transition_elapsed_ = std::isfinite(snap.transition_elapsed) ? std::max(0.0f, snap.transition_elapsed) : 0.0f;
    params_.clear();
    for (const ParamSnapshot& ps : snap.params) {
        AnimParamValue val{};
        val.type = ps.type;
        val.bool_val = ps.bool_val;
        val.float_val = std::isfinite(ps.float_val) ? ps.float_val : 0.0f;
        val.trigger_pending = ps.trigger_pending;
        params_[ps.name] = val;
    }
}

void AnimationStateMachine::evaluate_current_pose(const Skeleton& skel,
                                                  std::span<const AnimationClip> clips,
                                                  std::span<PoseTrs> out_pose,
                                                  std::span<float> out_morph_weights) noexcept {
    if (states_.empty() || current_state_ >= states_.size()) {
        skel.fill_rest_pose(out_pose);
        return;
    }
    if (in_transition_ && next_state_ < states_.size()) {
        const size_t n = out_pose.size();
        scratch_a_.resize(n);
        scratch_b_.resize(n);
        std::vector<float> morph_a(out_morph_weights.size(), 0.0f);
        std::vector<float> morph_b(out_morph_weights.size(), 0.0f);
        sample_state_pose(current_state_, current_time_, &skel, clips,
                          std::span<PoseTrs>(scratch_a_.data(), n), morph_a);
        sample_state_pose(next_state_, next_time_, &skel, clips,
                          std::span<PoseTrs>(scratch_b_.data(), n), morph_b);
        const float alpha = transition_alpha();
        blend_poses(scratch_a_, scratch_b_, alpha, out_pose);
        for (size_t mi = 0u; mi < out_morph_weights.size(); ++mi) {
            out_morph_weights[mi] = morph_a[mi] + (morph_b[mi] - morph_a[mi]) * alpha;
        }
    } else {
        sample_state_pose(current_state_, current_time_, &skel, clips, out_pose, out_morph_weights);
    }
}

uint64_t AnimationStateMachine::compute_state_hash() const noexcept {
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    auto mix_u8 = [](uint64_t& h, uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= kFnvPrime;
    };
    auto mix_u32 = [&](uint64_t& h, uint32_t v) noexcept {
        for (unsigned s = 0u; s < 32u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_u64 = [&](uint64_t& h, uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](uint64_t& h, float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f;
        }
        mix_u32(h, std::bit_cast<uint32_t>(v));
    };

    uint64_t h = kFnv1a64OffsetBasis;
    mix_u32(h, current_state_);
    mix_f32(h, current_time_);
    mix_u8(h, in_transition_ ? 1u : 0u);
    mix_u32(h, next_state_);
    mix_f32(h, next_time_);
    mix_f32(h, transition_duration_);
    mix_f32(h, transition_elapsed_);

    try {
        std::vector<const std::pair<const std::string, AnimParamValue>*> sorted_params;
        sorted_params.reserve(params_.size());
        for (const auto& kv : params_) {
            sorted_params.push_back(&kv);
        }
        std::sort(sorted_params.begin(), sorted_params.end(),
                  [](const auto* a, const auto* b) noexcept { return a->first < b->first; });
        mix_u64(h, static_cast<uint64_t>(sorted_params.size()));
        for (const auto* kv : sorted_params) {
            mix_u64(h, fnv1a_64(kv->first));
            mix_u8(h, static_cast<uint8_t>(kv->second.type));
            mix_u8(h, kv->second.bool_val ? 1u : 0u);
            mix_f32(h, kv->second.float_val);
            mix_u8(h, kv->second.trigger_pending ? 1u : 0u);
        }
    } catch (...) {
    }
    return h;
}

} // namespace stratum::animation
