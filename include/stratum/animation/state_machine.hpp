#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skeleton.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

enum class AnimParamType : uint8_t {
    Trigger = 0,
    Float = 1,
    Bool = 2
};

enum class CompareOp : uint8_t {
    Equal = 0,
    NotEqual,
    Greater,
    Less,
    GreaterEqual,
    LessEqual
};

struct AnimParamValue {
    AnimParamType type = AnimParamType::Bool;
    bool bool_val = false;
    float float_val = 0.0f;
    bool trigger_pending = false;
};

struct TransitionCondition {
    std::string param_name;
    CompareOp op = CompareOp::Equal;
    float float_threshold = 0.0f;
    bool bool_value = true;
};

struct AnimState {
    std::string name;
    uint32_t clip_index = 0;
    float speed = 1.0f;
    bool looping = true;
};

struct AnimTransition {
    uint32_t from_state = 0;
    uint32_t to_state = 0;
    float crossfade_sec = 0.2f;
    bool has_exit_time = false;
    float exit_time_normalized = 1.0f;
    std::vector<TransitionCondition> conditions;
};

class AnimationStateMachine {
public:
    AnimationStateMachine() = default;

    void bind(const Skeleton* skeleton, std::span<const AnimationClip> clips) noexcept;

    uint32_t add_state(AnimState state);
    void add_transition(AnimTransition transition);
    bool add_transition(std::string_view from_name,
                        std::string_view to_name,
                        float crossfade_sec,
                        std::vector<TransitionCondition> conditions = {},
                        bool has_exit_time = false,
                        float exit_time_normalized = 1.0f);

    bool set_current_state(uint32_t state_index) noexcept;
    bool set_current_state(std::string_view name) noexcept;

    void define_param(std::string name, AnimParamType type);
    void set_trigger(std::string_view name);
    void reset_trigger(std::string_view name);
    void set_float(std::string_view name, float value);
    void set_bool(std::string_view name, bool value);

    [[nodiscard]] float get_float(std::string_view name, float fallback = 0.0f) const noexcept;
    [[nodiscard]] bool get_bool(std::string_view name, bool fallback = false) const noexcept;

    [[nodiscard]] std::optional<uint32_t> find_state(std::string_view name) const noexcept;
    [[nodiscard]] uint32_t state_count() const noexcept { return static_cast<uint32_t>(states_.size()); }
    [[nodiscard]] size_t param_count() const noexcept { return params_.size(); }
    [[nodiscard]] uint32_t current_state_index() const noexcept { return current_state_; }
    [[nodiscard]] std::string_view current_state_name() const noexcept;
    [[nodiscard]] bool is_in_transition() const noexcept { return in_transition_; }
    [[nodiscard]] uint32_t next_state_index() const noexcept { return next_state_; }
    [[nodiscard]] float transition_alpha() const noexcept;
    [[nodiscard]] float current_state_time() const noexcept { return current_time_; }
    struct ParamSnapshot {
        std::string name;
        AnimParamType type = AnimParamType::Bool;
        bool bool_val = false;
        float float_val = 0.0f;
        bool trigger_pending = false;
    };

    struct StateSnapshot {
        uint32_t current_state = 0u;
        float current_time = 0.0f;
        bool in_transition = false;
        uint32_t next_state = 0u;
        float next_time = 0.0f;
        float transition_duration = 0.0f;
        float transition_elapsed = 0.0f;
        std::vector<ParamSnapshot> params;
    };

    [[nodiscard]] StateSnapshot capture_snapshot() const;
    void restore_snapshot(const StateSnapshot& snap);

    // Evaluates current state/crossfade pose & morph weights without advancing time or firing events.
    void evaluate_current_pose(const Skeleton& skel,
                               std::span<const AnimationClip> clips,
                               std::span<PoseTrs> out_pose,
                               std::span<float> out_morph_weights = {}) noexcept;

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    // Steps using bound skeleton & clips
    void step(float dt, std::span<PoseTrs> out_pose);

    // Steps using explicitly provided clips (and optional bound skeleton for rest-pose init)
    void step(float dt,
              std::span<const AnimationClip> clips,
              std::span<PoseTrs> out_pose);

    // Steps using explicitly provided skeleton & clips
    void step(float dt,
              const Skeleton& skel,
              std::span<const AnimationClip> clips,
              std::span<PoseTrs> out_pose);

    // Full Rank 12 step: evaluates pose + optional morph weights + optional wrap-safe root motion
    // + deterministic crossed animation events (across transitions & loop wraps).
    void step_advanced(float dt,
                       const Skeleton& skel,
                       std::span<const AnimationClip> clips,
                       std::span<PoseTrs> out_pose,
                       std::span<float> out_morph_weights = {},
                       const RootMotionConfig* root_motion_cfg = nullptr,
                       RootMotionDelta* out_root_motion = nullptr,
                       std::vector<FiredAnimEvent>* out_events = nullptr,
                       ecs::Entity entity = ecs::Entity::null(),
                       uint32_t layer_index = 0);

private:
    bool evaluate_condition(const TransitionCondition& cond) const noexcept;
    bool can_transition(const AnimTransition& tr, std::span<const AnimationClip> clips) const noexcept;
    void sample_state_pose(uint32_t state_idx,
                           float time_sec,
                           const Skeleton* skel,
                           std::span<const AnimationClip> clips,
                           std::span<PoseTrs> out_pose,
                           std::span<float> out_morph_weights = {}) const noexcept;

    const Skeleton* bound_skeleton_ = nullptr;
    std::span<const AnimationClip> bound_clips_{};

    std::vector<AnimState> states_;
    std::vector<AnimTransition> transitions_;
    std::unordered_map<std::string, AnimParamValue> params_;

    uint32_t current_state_ = 0;
    float current_time_ = 0.0f;

    bool in_transition_ = false;
    uint32_t next_state_ = 0;
    float next_time_ = 0.0f;
    float transition_duration_ = 0.0f;
    float transition_elapsed_ = 0.0f;

    std::vector<PoseTrs> scratch_a_;
    std::vector<PoseTrs> scratch_b_;
};

} // namespace stratum::animation
