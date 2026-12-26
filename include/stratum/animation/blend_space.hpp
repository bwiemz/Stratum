#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace stratum::animation {

struct BlendWeight {
    uint32_t sample_index = 0;
    uint32_t clip_index = 0;
    float weight = 0.0f;
    float speed = 1.0f;
};

struct BlendSample1D {
    float position = 0.0f;
    uint32_t clip_index = 0;
    float speed = 1.0f;
};

class BlendSpace1D {
public:
    BlendSpace1D() = default;

    void clear() noexcept;
    void add_sample(BlendSample1D sample);
    void sort_samples() noexcept;

    [[nodiscard]] const std::vector<BlendSample1D>& samples() const noexcept { return samples_; }
    [[nodiscard]] bool empty() const noexcept { return samples_.empty(); }

    // Evaluates piecewise-linear weights summing to 1.0 (clamping cleanly outside sample bounds).
    void evaluate_weights(float param, std::vector<BlendWeight>& out_weights) const;

    // Computes phase-synchronized effective cycle duration for current blend weights.
    [[nodiscard]] float compute_effective_duration(std::span<const BlendWeight> weights,
                                                   std::span<const AnimationClip> clips) const noexcept;

    // Stateless pose + optional morph weight sample at a normalized phase in [0, 1).
    void sample(float param,
                float normalized_phase,
                bool looping,
                const Skeleton& skel,
                std::span<const AnimationClip> clips,
                std::span<PoseTrs> out_pose,
                std::span<float> out_morph_weights = {}) const;

    // Advances internal normalized_phase by dt, evaluates blended pose & morph weights,
    // and optionally collects crossed animation events from active clips (weight >= event_threshold).
    void step(float dt,
              float param,
              bool looping,
              const Skeleton& skel,
              std::span<const AnimationClip> clips,
              std::span<PoseTrs> out_pose,
              std::span<float> out_morph_weights = {},
              std::vector<FiredAnimEvent>* out_events = nullptr,
              ecs::Entity entity = ecs::Entity::null(),
              uint32_t layer_index = 0,
              float event_weight_threshold = 0.35f);

    [[nodiscard]] float normalized_phase() const noexcept { return normalized_phase_; }
    void set_normalized_phase(float phase) noexcept { normalized_phase_ = phase; }
    void reset_phase() noexcept { normalized_phase_ = 0.0f; }

private:
    std::vector<BlendSample1D> samples_;
    float normalized_phase_ = 0.0f;
};

struct BlendSample2D {
    Float2 position{0.0f, 0.0f};
    uint32_t clip_index = 0;
    float speed = 1.0f;
};

struct BlendTriangle {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    uint32_t i2 = 0;
};

class BlendSpace2D {
public:
    BlendSpace2D() = default;

    void clear() noexcept;
    void add_sample(BlendSample2D sample);
    void rebuild_triangulation();

    [[nodiscard]] const std::vector<BlendSample2D>& samples() const noexcept { return samples_; }
    [[nodiscard]] const std::vector<BlendTriangle>& triangles() const noexcept { return triangles_; }
    [[nodiscard]] bool empty() const noexcept { return samples_.empty(); }

    // Evaluates triangulated barycentric weights inside the convex hull, or projects onto
    // the nearest boundary edge/vertex outside the hull. Weights are always >= 0 and sum to 1.0.
    void evaluate_weights(Float2 param, std::vector<BlendWeight>& out_weights) const;

    [[nodiscard]] float compute_effective_duration(std::span<const BlendWeight> weights,
                                                   std::span<const AnimationClip> clips) const noexcept;

    void sample(Float2 param,
                float normalized_phase,
                bool looping,
                const Skeleton& skel,
                std::span<const AnimationClip> clips,
                std::span<PoseTrs> out_pose,
                std::span<float> out_morph_weights = {}) const;

    void step(float dt,
              Float2 param,
              bool looping,
              const Skeleton& skel,
              std::span<const AnimationClip> clips,
              std::span<PoseTrs> out_pose,
              std::span<float> out_morph_weights = {},
              std::vector<FiredAnimEvent>* out_events = nullptr,
              ecs::Entity entity = ecs::Entity::null(),
              uint32_t layer_index = 0,
              float event_weight_threshold = 0.35f);

    [[nodiscard]] float normalized_phase() const noexcept { return normalized_phase_; }
    void set_normalized_phase(float phase) noexcept { normalized_phase_ = phase; }
    void reset_phase() noexcept { normalized_phase_ = 0.0f; }

private:
    std::vector<BlendSample2D> samples_;
    std::vector<BlendTriangle> triangles_;
    float normalized_phase_ = 0.0f;
};

} // namespace stratum::animation
