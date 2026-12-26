#include "stratum/animation/blending.hpp"

#include <algorithm>

namespace stratum::animation {

namespace {

PoseTrs blend_single_trs(const PoseTrs& a, const PoseTrs& b, float alpha) noexcept {
    const float w = std::clamp(alpha, 0.0f, 1.0f);
    if (w <= 0.0f) {
        return PoseTrs{a.position, a.rotation.normalized(), a.scale};
    }
    if (w >= 1.0f) {
        return PoseTrs{b.position, b.rotation.normalized(), b.scale};
    }
    PoseTrs out{};
    out.position = lerp(Vec3(a.position), Vec3(b.position), w).to_float3();
    out.rotation = Quat::slerp(a.rotation.normalized(), b.rotation.normalized(), w).normalized();
    out.scale = lerp(Vec3(a.scale), Vec3(b.scale), w).to_float3();
    return out;
}

PoseTrs additive_single_trs(const PoseTrs& base,
                            const PoseTrs& add,
                            const PoseTrs& ref,
                            float weight) noexcept {
    const float w = std::clamp(weight, 0.0f, 1.0f);
    if (w <= 0.0f) {
        return PoseTrs{base.position, base.rotation.normalized(), base.scale};
    }
    PoseTrs out{};
    out.position = (Vec3(base.position) + (Vec3(add.position) - Vec3(ref.position)) * w).to_float3();
    out.scale = (Vec3(base.scale) + (Vec3(add.scale) - Vec3(ref.scale)) * w).to_float3();

    const Quat ref_n = ref.rotation.normalized();
    const Quat add_n = add.rotation.normalized();
    const Quat base_n = base.rotation.normalized();
    const Quat delta = (add_n * ref_n.conjugate()).normalized();
    const Quat weighted_delta = Quat::slerp(Quat::identity(), delta, w).normalized();
    out.rotation = (weighted_delta * base_n).normalized();
    return out;
}

} // namespace

BoneMask BoneMask::all(float weight) noexcept {
    BoneMask m{};
    m.weights.fill(std::clamp(weight, 0.0f, 1.0f));
    return m;
}

BoneMask BoneMask::none() noexcept {
    return BoneMask{};
}

BoneMask BoneMask::from_subtree(const Skeleton& skel,
                                uint32_t root_joint,
                                float weight) noexcept {
    BoneMask m{};
    const uint32_t n = std::min<uint32_t>(skel.joint_count(), kMaxSkeletonJoints);
    if (root_joint >= n) {
        return m;
    }
    const float w = std::clamp(weight, 0.0f, 1.0f);
    std::array<bool, kMaxSkeletonJoints> in_subtree{};
    in_subtree[root_joint] = true;
    m.weights[root_joint] = w;

    // Iteratively propagate membership regardless of joint ordering
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t i = 0; i < n; ++i) {
            if (in_subtree[i]) {
                continue;
            }
            const int32_t p = skel.joints[i].parent_index;
            if (p >= 0 && static_cast<uint32_t>(p) < n && in_subtree[static_cast<uint32_t>(p)]) {
                in_subtree[i] = true;
                m.weights[i] = w;
                changed = true;
            }
        }
    }
    return m;
}

void BoneMask::set_joint(uint32_t joint_idx, float weight) noexcept {
    if (joint_idx < kMaxSkeletonJoints) {
        weights[joint_idx] = std::clamp(weight, 0.0f, 1.0f);
    }
}

float BoneMask::weight(uint32_t joint_idx) const noexcept {
    return (joint_idx < kMaxSkeletonJoints) ? weights[joint_idx] : 0.0f;
}

void blend_poses(std::span<const PoseTrs> a,
                 std::span<const PoseTrs> b,
                 float alpha,
                 std::span<PoseTrs> out) noexcept {
    const size_t n = std::min({a.size(), b.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        out[i] = blend_single_trs(a[i], b[i], alpha);
    }
}

void blend_poses_masked(std::span<const PoseTrs> a,
                        std::span<const PoseTrs> b,
                        float alpha,
                        const BoneMask& mask,
                        std::span<PoseTrs> out) noexcept {
    const size_t n = std::min({a.size(), b.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        const float w = std::clamp(alpha, 0.0f, 1.0f) * mask.weight(static_cast<uint32_t>(i));
        out[i] = blend_single_trs(a[i], b[i], w);
    }
}

void blend_additive(std::span<const PoseTrs> base,
                    std::span<const PoseTrs> additive_pose,
                    std::span<const PoseTrs> reference_pose,
                    float weight,
                    std::span<PoseTrs> out) noexcept {
    const size_t n = std::min({base.size(), additive_pose.size(), reference_pose.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        out[i] = additive_single_trs(base[i], additive_pose[i], reference_pose[i], weight);
    }
}

void blend_additive_masked(std::span<const PoseTrs> base,
                           std::span<const PoseTrs> additive_pose,
                           std::span<const PoseTrs> reference_pose,
                           float weight,
                           const BoneMask& mask,
                           std::span<PoseTrs> out) noexcept {
    const size_t n = std::min({base.size(), additive_pose.size(), reference_pose.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        const float w = std::clamp(weight, 0.0f, 1.0f) * mask.weight(static_cast<uint32_t>(i));
        out[i] = additive_single_trs(base[i], additive_pose[i], reference_pose[i], w);
    }
}

void blend_morph_weights(std::span<const float> a,
                         std::span<const float> b,
                         float alpha,
                         std::span<float> out) noexcept {
    const float w = std::clamp(alpha, 0.0f, 1.0f);
    const size_t n = std::min({a.size(), b.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        out[i] = a[i] + (b[i] - a[i]) * w;
    }
}

void blend_morph_weights_additive(std::span<const float> base,
                                  std::span<const float> additive_weights,
                                  std::span<const float> reference_weights,
                                  float weight,
                                  std::span<float> out) noexcept {
    const float w = std::clamp(weight, 0.0f, 1.0f);
    const size_t n = std::min({base.size(), additive_weights.size(), reference_weights.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        out[i] = base[i] + w * (additive_weights[i] - reference_weights[i]);
    }
}

} // namespace stratum::animation
