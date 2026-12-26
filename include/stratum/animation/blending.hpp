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

} // namespace stratum::animation
