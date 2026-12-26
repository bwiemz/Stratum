#include "stratum/animation/skeleton.hpp"

#include <algorithm>
#include <array>

namespace stratum::animation {

namespace {

void eval_joint_global(uint32_t idx,
                       const Skeleton& skel,
                       std::span<const PoseTrs> local_pose,
                       std::span<Mat4> out_global,
                       std::array<uint8_t, kMaxSkeletonJoints>& state) noexcept {
    if (state[idx] == 2u) {
        return;
    }
    if (state[idx] == 1u) {
        // Cycle detected: break cycle with local transform only.
        const PoseTrs trs = (idx < local_pose.size()) ? local_pose[idx] : skel.joints[idx].rest_trs();
        out_global[idx] = trs.to_mat4();
        state[idx] = 2u;
        return;
    }

    state[idx] = 1u;
    const Joint& j = skel.joints[idx];
    const PoseTrs trs = (idx < local_pose.size()) ? local_pose[idx] : j.rest_trs();
    const Mat4 local_m = trs.to_mat4();

    if (j.parent_index >= 0 && static_cast<uint32_t>(j.parent_index) < skel.joints.size() &&
        static_cast<uint32_t>(j.parent_index) != idx) {
        const uint32_t p = static_cast<uint32_t>(j.parent_index);
        eval_joint_global(p, skel, local_pose, out_global, state);
        out_global[idx] = out_global[p] * local_m;
    } else {
        out_global[idx] = local_m;
    }

    state[idx] = 2u;
}

} // namespace

bool Skeleton::is_valid() const noexcept {
    if (joints.empty() || joints.size() > kMaxSkeletonJoints) {
        return false;
    }
    const int32_t n = static_cast<int32_t>(joints.size());
    for (int32_t i = 0; i < n; ++i) {
        const int32_t p = joints[static_cast<size_t>(i)].parent_index;
        if (p < -1 || p >= n || p == i) {
            return false;
        }
    }

    // 3-color cycle detection (0 = unvisited, 1 = visiting, 2 = verified acyclic)
    std::array<uint8_t, kMaxSkeletonJoints> color{};
    for (int32_t i = 0; i < n; ++i) {
        if (color[static_cast<size_t>(i)] != 0u) {
            continue;
        }
        int32_t cur = i;
        while (cur >= 0) {
            const size_t u = static_cast<size_t>(cur);
            if (color[u] == 2u) {
                break;
            }
            if (color[u] == 1u) {
                return false;
            }
            color[u] = 1u;
            cur = joints[u].parent_index;
        }
        cur = i;
        while (cur >= 0) {
            const size_t u = static_cast<size_t>(cur);
            if (color[u] != 1u) {
                break;
            }
            color[u] = 2u;
            cur = joints[u].parent_index;
        }
    }
    return true;
}

int32_t Skeleton::find_joint(std::string_view joint_name) const noexcept {
    for (size_t i = 0; i < joints.size(); ++i) {
        if (joints[i].name == joint_name) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void Skeleton::fill_rest_pose(std::span<PoseTrs> out_pose) const noexcept {
    const size_t n = std::min(joints.size(), out_pose.size());
    for (size_t i = 0; i < n; ++i) {
        out_pose[i] = joints[i].rest_trs();
    }
}

void compute_global_transforms(const Skeleton& skel,
                               std::span<const PoseTrs> local_pose,
                               std::span<Mat4> out_global_matrices) {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(),
        out_global_matrices.size(),
        kMaxSkeletonJoints
    }));
    if (n == 0) {
        return;
    }

    std::array<uint8_t, kMaxSkeletonJoints> state{};
    for (uint32_t i = 0; i < n; ++i) {
        if (state[i] == 0u) {
            eval_joint_global(i, skel, local_pose, out_global_matrices, state);
        }
    }
}

void compute_skin_matrices(const Skeleton& skel,
                           std::span<const PoseTrs> local_pose,
                           std::span<Mat4> out_skin_matrices) {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>({
        skel.joints.size(),
        out_skin_matrices.size(),
        kMaxSkeletonJoints
    }));
    if (n == 0) {
        return;
    }

    std::array<Mat4, kMaxSkeletonJoints> globals{};
    compute_global_transforms(skel, local_pose, std::span<Mat4>(globals.data(), n));
    for (uint32_t i = 0; i < n; ++i) {
        out_skin_matrices[i] = globals[i] * skel.joints[i].inverse_bind_matrix;
    }
}

} // namespace stratum::animation
