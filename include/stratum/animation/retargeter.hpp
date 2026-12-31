#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kCurrentRetargetProfileVersion = 1u;
inline constexpr size_t kMaxRetargetBoneMaps = 256u;
inline constexpr size_t kMaxRetargetChains = 64u;
inline constexpr size_t kMaxRetargetChainJoints = 64u;

enum class RetargetTranslationMode : uint8_t {
    Animation = 0,
    Skeleton = 1,
    GloballyScaled = 2,
};

struct RetargetBoneMapping {
    std::string src_bone;
    std::string dst_bone;
    RetargetTranslationMode translation_mode = RetargetTranslationMode::Skeleton;
    float rotation_weight = 1.0f;

    [[nodiscard]] bool operator==(const RetargetBoneMapping&) const = default;
};

struct RetargetChainMap {
    std::string name;
    std::vector<std::string> src_bones; // ordered chain root -> ... -> tip
    std::vector<std::string> dst_bones; // ordered chain root -> ... -> tip
    RetargetTranslationMode translation_mode = RetargetTranslationMode::Skeleton;
    float rotation_weight = 1.0f;
    bool enable_ik = false;
    float ik_blend = 1.0f;
    float ik_pole_weight = 1.0f;
    Float3 pole_offset_local{0.0f, 0.0f, 1.0f};
    bool floor_clamp = false;
    float floor_height = 0.0f;
    float ik_reach_scale = 1.0f;

    [[nodiscard]] bool operator==(const RetargetChainMap&) const = default;
};

struct RetargetProfile {
    uint32_t version = kCurrentRetargetProfileVersion;
    std::string name = "UntitledRetargetProfile";
    std::string src_root_bone;
    std::string dst_root_bone;
    std::string src_pelvis_bone;
    std::string dst_pelvis_bone;
    float height_scale_override = 0.0f; // <= 0 => auto-compute dst_pelvis_height / src_pelvis_height
    float stride_scale = 1.0f;
    bool auto_align_bind_pose = true;   // aligns T-pose <-> A-pose chain bind directions automatically
    bool retarget_root_motion = true;
    float floor_height = 0.0f;
    std::vector<RetargetBoneMapping> bone_maps;
    std::vector<RetargetChainMap> chains;

    [[nodiscard]] bool operator==(const RetargetProfile&) const = default;
};

struct CompiledRetargetBoneOp {
    uint32_t src_joint = 0u;
    uint32_t dst_joint = 0u;
    RetargetTranslationMode translation_mode = RetargetTranslationMode::Skeleton;
    float rotation_weight = 1.0f;
    Quat bind_align_rot = Quat::identity(); // maps target bind frame into source bind pose orientation
    bool is_root_motion_joint = false;
};

struct CompiledRetargetChainBoneOp {
    uint32_t dst_joint = 0u;
    uint32_t src_joint_a = 0u;
    uint32_t src_joint_b = 0u;
    float src_blend = 0.0f;
    RetargetTranslationMode translation_mode = RetargetTranslationMode::Skeleton;
    float rotation_weight = 1.0f;
    Quat bind_align_rot = Quat::identity();
};

struct CompiledRetargetChain {
    std::string name;
    std::vector<uint32_t> src_joints;
    std::vector<uint32_t> dst_joints;
    std::vector<CompiledRetargetChainBoneOp> bone_ops;
    float src_chain_length = 0.0f;
    float dst_chain_length = 0.0f;
    float src_tip_bind_y = 0.0f;
    float dst_tip_bind_y = 0.0f;
    bool enable_ik = false;
    float ik_blend = 1.0f;
    float ik_pole_weight = 1.0f;
    Float3 pole_offset_local{0.0f, 0.0f, 1.0f};
    bool floor_clamp = false;
    float floor_height = 0.0f;
    float ik_reach_scale = 1.0f;
};

struct CompiledRetargetMapping {
    uint64_t profile_hash = 0ULL;
    std::string name;
    uint32_t src_joint_count = 0u;
    uint32_t dst_joint_count = 0u;
    int32_t src_root_joint = -1;
    int32_t dst_root_joint = -1;
    int32_t src_pelvis_joint = -1;
    int32_t dst_pelvis_joint = -1;
    float src_pelvis_height = 1.0f;
    float dst_pelvis_height = 1.0f;
    float height_scale = 1.0f;
    float stride_scale = 1.0f;
    float floor_height = 0.0f;
    bool auto_align_bind_pose = true;
    bool retarget_root_motion = true;

    std::vector<Quat> src_bind_global_rot;
    std::vector<Vec3> src_bind_global_pos;
    std::vector<Quat> dst_bind_global_rot;
    std::vector<Vec3> dst_bind_global_pos;
    std::vector<uint32_t> dst_topo_order;

    // Indexed by dst_joint: -1 if unmapped, else index into bone_ops
    std::vector<int32_t> dst_to_bone_op;
    std::vector<CompiledRetargetBoneOp> bone_ops;
    // Indexed by dst_joint: -1 if not part of a chain op, else (chain_idx, op_idx)
    std::vector<int32_t> dst_to_chain_index;
    std::vector<int32_t> dst_to_chain_op_index;
    std::vector<CompiledRetargetChain> chains;

    [[nodiscard]] bool is_valid() const noexcept {
        return src_joint_count > 0u && src_joint_count <= kMaxSkeletonJoints &&
               dst_joint_count > 0u && dst_joint_count <= kMaxSkeletonJoints &&
               src_bind_global_rot.size() == src_joint_count &&
               src_bind_global_pos.size() == src_joint_count &&
               dst_bind_global_rot.size() == dst_joint_count &&
               dst_bind_global_pos.size() == dst_joint_count &&
               dst_to_bone_op.size() == dst_joint_count &&
               dst_to_chain_index.size() == dst_joint_count &&
               dst_to_chain_op_index.size() == dst_joint_count;
    }
};

struct RetargetPoseStats {
    bool valid = false;
    uint32_t bones_retargeted = 0u;
    uint32_t ik_chains_solved = 0u;
    float max_ik_error = 0.0f;
    float applied_height_scale = 1.0f;
};

// Enum string helpers
[[nodiscard]] std::string_view retarget_translation_mode_name(RetargetTranslationMode mode) noexcept;
[[nodiscard]] bool parse_retarget_translation_mode(std::string_view sv,
                                                   RetargetTranslationMode& out) noexcept;

// Canonical FNV-1a profile hash
[[nodiscard]] uint64_t compute_retarget_profile_hash(const RetargetProfile& profile) noexcept;

// Validates profile structure, ranges, uniqueness, and (optionally) joint existence in src/dst skeletons.
[[nodiscard]] Status validate_retarget_profile(const RetargetProfile& profile,
                                               const Skeleton* src_skel = nullptr,
                                               const Skeleton* dst_skel = nullptr);

// Automatically infers humanoid bone & chain mappings across heterogeneous naming conventions
// (Mixamo, UE Mannequin, Rigify, Stratum/Guardian, Bip01) and differing T-pose/A-pose rigs.
[[nodiscard]] RetargetProfile auto_build_retarget_profile(const Skeleton& src_skel,
                                                          const Skeleton& dst_skel,
                                                          std::string_view name = "AutoRetargetProfile");

// Compiles a validated profile against concrete source and target skeletons for fast per-tick retargeting.
[[nodiscard]] Result<CompiledRetargetMapping> compile_retarget_profile(const RetargetProfile& profile,
                                                                       const Skeleton& src_skel,
                                                                       const Skeleton& dst_skel);

// Real-time per-tick pose retargeting (zero NaN, exact bind-pose delta transfer, height scaling, optional chain IK).
RetargetPoseStats retarget_pose(const CompiledRetargetMapping& mapping,
                                const Skeleton& src_skel,
                                std::span<const PoseTrs> src_local_pose,
                                const Skeleton& dst_skel,
                                std::span<PoseTrs> out_dst_local_pose);

// Convenience overload compiling profile on the fly.
[[nodiscard]] Result<RetargetPoseStats> retarget_pose(const RetargetProfile& profile,
                                                      const Skeleton& src_skel,
                                                      std::span<const PoseTrs> src_local_pose,
                                                      const Skeleton& dst_skel,
                                                      std::span<PoseTrs> out_dst_local_pose);

// Offline clip retargeting producing a deterministic AnimationClip bound to `dst_skel`
// (preserves duration and copies animation events verbatim).
[[nodiscard]] Result<AnimationClip> retarget_clip(const CompiledRetargetMapping& mapping,
                                                  const Skeleton& src_skel,
                                                  const AnimationClip& src_clip,
                                                  const Skeleton& dst_skel,
                                                  float sample_rate_hz = 30.0f);

[[nodiscard]] Result<AnimationClip> retarget_clip(const RetargetProfile& profile,
                                                  const Skeleton& src_skel,
                                                  const AnimationClip& src_clip,
                                                  const Skeleton& dst_skel,
                                                  float sample_rate_hz = 30.0f);

// Strict .stretarget JSON codec (rejects duplicate keys, unknown keys, non-finite numbers, invalid refs).
[[nodiscard]] scene::JsonValue retarget_profile_to_json(const RetargetProfile& profile);
[[nodiscard]] std::string format_stretarget(const RetargetProfile& profile);
[[nodiscard]] Result<RetargetProfile> parse_stretarget(std::string_view src);
[[nodiscard]] Result<RetargetProfile> load_stretarget(const std::filesystem::path& path);
[[nodiscard]] Status save_stretarget(const std::filesystem::path& path, const RetargetProfile& profile);

} // namespace stratum::animation
