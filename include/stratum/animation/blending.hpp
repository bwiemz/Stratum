#pragma once

#include "stratum/animation/skeleton.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace stratum::animation {

struct BoneMask {
    std::array<float, kMaxSkeletonJoints> weights{};

    [[nodiscard]] static BoneMask all(float weight = 1.0f) noexcept;
    [[nodiscard]] static BoneMask none() noexcept;
    [[nodiscard]] static BoneMask from_subtree(const Skeleton& skel,
                                               uint32_t root_joint,
                                               float weight = 1.0f) noexcept;

    void set_joint(uint32_t joint_idx, float weight) noexcept;
    [[nodiscard]] float weight(uint32_t joint_idx) const noexcept;
};

// Blends pose `a` toward pose `b` by `alpha` in [0, 1] using LERP for position/scale
// and shortest-arc SLERP for rotation.
void blend_poses(std::span<const PoseTrs> a,
                 std::span<const PoseTrs> b,
                 float alpha,
                 std::span<PoseTrs> out) noexcept;

// Masked bone-subset blend: per-joint effective alpha = alpha * mask.weight(i).
void blend_poses_masked(std::span<const PoseTrs> a,
                        std::span<const PoseTrs> b,
                        float alpha,
                        const BoneMask& mask,
                        std::span<PoseTrs> out) noexcept;

// Additive blend: out = base + weight * (additive_pose - reference_pose).
void blend_additive(std::span<const PoseTrs> base,
                    std::span<const PoseTrs> additive_pose,
                    std::span<const PoseTrs> reference_pose,
                    float weight,
                    std::span<PoseTrs> out) noexcept;

// Masked additive blend: per-joint effective weight = weight * mask.weight(i).
void blend_additive_masked(std::span<const PoseTrs> base,
                           std::span<const PoseTrs> additive_pose,
                           std::span<const PoseTrs> reference_pose,
                           float weight,
                           const BoneMask& mask,
                           std::span<PoseTrs> out) noexcept;

// Blends morph target weight vectors: out[i] = lerp(a[i], b[i], clamp(alpha, 0, 1)).
void blend_morph_weights(std::span<const float> a,
                         std::span<const float> b,
                         float alpha,
                         std::span<float> out) noexcept;

// Additive morph target weights: out[i] = base[i] + clamp(weight, 0, 1) * (add[i] - ref[i]).
void blend_morph_weights_additive(std::span<const float> base,
                                  std::span<const float> additive_weights,
                                  std::span<const float> reference_weights,
                                  float weight,
                                  std::span<float> out) noexcept;

} // namespace stratum::animation
