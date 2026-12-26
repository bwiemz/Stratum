#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kMaxSkeletonJoints = 256u;
inline constexpr uint16_t kInvalidJointIndex = UINT16_MAX;

struct PoseTrs {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};

    [[nodiscard]] static constexpr PoseTrs identity() noexcept {
        return PoseTrs{};
    }

    [[nodiscard]] inline Mat4 to_mat4() const noexcept {
        return Mat4::trs(Vec3(position), rotation, Vec3(scale));
    }

    [[nodiscard]] constexpr bool operator==(const PoseTrs&) const = default;
};

struct Joint {
    std::string name;
    int32_t parent_index = -1;
    Mat4 inverse_bind_matrix = Mat4::identity();
    Float3 rest_pos{0.0f, 0.0f, 0.0f};
    Quat rest_rot{Quat::identity()};
    Float3 rest_scale{1.0f, 1.0f, 1.0f};

    [[nodiscard]] inline PoseTrs rest_trs() const noexcept {
        return PoseTrs{rest_pos, rest_rot, rest_scale};
    }
};

struct Skeleton {
    std::string name;
    std::vector<Joint> joints;

    [[nodiscard]] uint32_t joint_count() const noexcept {
        return static_cast<uint32_t>(joints.size());
    }

    [[nodiscard]] bool is_valid() const noexcept;
    [[nodiscard]] int32_t find_joint(std::string_view joint_name) const noexcept;
    void fill_rest_pose(std::span<PoseTrs> out_pose) const noexcept;
};

struct alignas(4) SkinnedVertex {
    assets::PackedVertex base{};
    uint16_t joints[4]{0, 0, 0, 0};
    float weights[4]{1.0f, 0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const SkinnedVertex&) const = default;
};
static_assert(sizeof(SkinnedVertex) == 48);
static_assert(alignof(SkinnedVertex) == 4);

// Evaluates global joint matrices from local TRS poses (handles arbitrary joint ordering
// and guards against malformed parent cycles).
void compute_global_transforms(const Skeleton& skel,
                               std::span<const PoseTrs> local_pose,
                               std::span<Mat4> out_global_matrices);

// Evaluates global joint matrices * inverse_bind_matrix into out_skin_matrices.
void compute_skin_matrices(const Skeleton& skel,
                           std::span<const PoseTrs> local_pose,
                           std::span<Mat4> out_skin_matrices);

} // namespace stratum::animation
