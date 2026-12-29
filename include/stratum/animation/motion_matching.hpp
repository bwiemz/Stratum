#pragma once

#include "stratum/animation/clip.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kMotionTrajectoryHorizons = 3u;
inline constexpr uint32_t kMotionFeatureDim = 27u;
inline constexpr uint32_t kMotionLeafClusterMaxFrames = 16u;
inline constexpr uint32_t kMotionSuperClusterFanout = 8u;

enum MotionTag : uint32_t {
    MotionTag_None   = 0u,
    MotionTag_Idle   = 1u << 0,
    MotionTag_Walk   = 1u << 1,
    MotionTag_Run    = 1u << 2,
    MotionTag_Sprint = 1u << 3,
    MotionTag_Crouch = 1u << 4,
    MotionTag_Strafe = 1u << 5,
    MotionTag_Turn   = 1u << 6,
    MotionTag_All    = 0xFFFFFFFFu,
};

struct MotionFeatureWeights {
    float trajectory_pos_w = 1.5f;
    float trajectory_dir_w = 1.0f;
    float pose_pos_w = 0.75f;
    float pose_vel_w = 0.75f;
    float hip_vel_w = 1.0f;

    [[nodiscard]] std::array<float, kMotionFeatureDim> to_channel_weights() const noexcept;
    [[nodiscard]] constexpr bool operator==(const MotionFeatureWeights&) const = default;
};

struct MotionFeatureSchema {
    float sample_rate_hz = 30.0f;
    std::array<float, kMotionTrajectoryHorizons> trajectory_horizons{0.2f, 0.4f, 0.6f};
    std::string root_joint_name = "Root";
    std::string hips_joint_name = "Pelvis";
    std::string left_foot_joint_name = "FootL";
    std::string right_foot_joint_name = "FootR";
    float foot_plant_speed_threshold = 0.35f;   // m/s
    float foot_plant_height_threshold = 0.14f;  // m above minimum baked foot height
    MotionFeatureWeights default_weights{};

    [[nodiscard]] bool operator==(const MotionFeatureSchema&) const = default;
};

struct MotionClipEntry {
    uint32_t clip_index = 0u;
    uint32_t tag_mask = MotionTag_Idle;
    bool looping = true;
    float trim_start_sec = 0.0f;
    float trim_end_sec = 0.0f;
    // Optional synthetic root locomotion for in-place clips lacking explicit root translation tracks
    Float3 synthetic_root_velocity{0.0f, 0.0f, 0.0f};
    float synthetic_yaw_rate_rad = 0.0f;

    [[nodiscard]] bool operator==(const MotionClipEntry&) const = default;
};

struct MotionDatabaseFrameMeta {
    uint32_t clip_index = 0u;
    uint32_t frame_index = 0u;
    float time_sec = 0.0f;
    uint32_t tag_mask = MotionTag_Idle;
    bool left_planted = false;
    bool right_planted = false;
    bool looping = true;
    Float3 root_velocity_local{0.0f, 0.0f, 0.0f};
    float root_yaw_rate_rad = 0.0f;
};

// 32-byte aligned 8-wide SoA feature block for AVX2 L2 distance evaluation (bit-exact with scalar).
struct alignas(32) MotionFeatureBlock8 {
    alignas(32) float ch[kMotionFeatureDim][8]{};
    uint32_t meta_indices[8]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                             UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t clip_indices[8]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                             UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t frame_indices[8]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                              UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t tag_masks[8]{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t valid_count = 0u;
};

struct MotionLeafCluster {
    std::array<float, kMotionFeatureDim> aabb_min{};
    std::array<float, kMotionFeatureDim> aabb_max{};
    uint32_t tag_union_mask = 0u;
    uint32_t block_begin = 0u;
    uint32_t block_count = 0u;
};

struct MotionSuperCluster {
    std::array<float, kMotionFeatureDim> aabb_min{};
    std::array<float, kMotionFeatureDim> aabb_max{};
    uint32_t tag_union_mask = 0u;
    uint32_t leaf_begin = 0u;
    uint32_t leaf_count = 0u;
};

enum class MotionSearchBackend : uint8_t {
    Auto = 0,
    BvhAvx2 = 1,
    BvhScalar = 2,
    BruteForceScalar = 3,
    BruteForceAvx2 = 4,
};

struct MotionQuery {
    std::array<Float2, kMotionTrajectoryHorizons> future_pos_xz{};
    std::array<Float2, kMotionTrajectoryHorizons> future_dir_xz{
        Float2{0.0f, 1.0f}, Float2{0.0f, 1.0f}, Float2{0.0f, 1.0f}
    };
    Float3 left_foot_pos{0.0f, 0.0f, 0.0f};
    Float3 left_foot_vel{0.0f, 0.0f, 0.0f};
    Float3 right_foot_pos{0.0f, 0.0f, 0.0f};
    Float3 right_foot_vel{0.0f, 0.0f, 0.0f};
    Float3 hip_vel{0.0f, 0.0f, 0.0f};

    uint32_t required_tag_mask = MotionTag_None;
    uint32_t allowed_tag_mask = MotionTag_All;
    uint32_t continue_db_frame_index = UINT32_MAX;
    float continue_cost_bias = -0.15f;
    MotionFeatureWeights weights{};
    MotionSearchBackend backend = MotionSearchBackend::Auto;

    [[nodiscard]] std::array<float, kMotionFeatureDim> to_raw_vector() const noexcept;
};

struct MotionSearchResult {
    bool valid = false;
    uint32_t db_frame_index = UINT32_MAX;
    uint32_t clip_index = 0u;
    uint32_t frame_index = 0u;
    float time_sec = 0.0f;
    float cost = 0.0f;
    uint32_t tag_mask = MotionTag_None;
    bool left_planted = false;
    bool right_planted = false;
    uint32_t super_clusters_visited = 0u;
    uint32_t leaf_clusters_visited = 0u;
    uint32_t clusters_pruned = 0u;
    uint32_t frames_evaluated = 0u;
};

class MotionDatabase {
public:
    MotionDatabase() = default;

    [[nodiscard]] Status bake(const Skeleton& skeleton,
                              std::span<const AnimationClip> clips,
                              std::span<const MotionClipEntry> entries,
                              const MotionFeatureSchema& schema = {});

    void clear() noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return !frames_.empty() && !blocks_.empty(); }
    [[nodiscard]] uint32_t frame_count() const noexcept { return static_cast<uint32_t>(frames_.size()); }
    [[nodiscard]] uint32_t block_count() const noexcept { return static_cast<uint32_t>(blocks_.size()); }
    [[nodiscard]] uint32_t leaf_cluster_count() const noexcept { return static_cast<uint32_t>(leaf_clusters_.size()); }
    [[nodiscard]] uint32_t super_cluster_count() const noexcept { return static_cast<uint32_t>(super_clusters_.size()); }
    [[nodiscard]] uint64_t database_hash() const noexcept { return db_hash_; }
    [[nodiscard]] const MotionFeatureSchema& schema() const noexcept { return schema_; }

    [[nodiscard]] int32_t root_joint() const noexcept { return root_joint_; }
    [[nodiscard]] int32_t hips_joint() const noexcept { return hips_joint_; }
    [[nodiscard]] int32_t left_foot_joint() const noexcept { return left_foot_joint_; }
    [[nodiscard]] int32_t right_foot_joint() const noexcept { return right_foot_joint_; }

    [[nodiscard]] const std::array<float, kMotionFeatureDim>& channel_mean() const noexcept { return mean_; }
    [[nodiscard]] const std::array<float, kMotionFeatureDim>& channel_inv_std() const noexcept { return inv_std_; }

    [[nodiscard]] const MotionDatabaseFrameMeta* frame_meta(uint32_t db_frame_index) const noexcept;
    [[nodiscard]] std::span<const MotionDatabaseFrameMeta> frames() const noexcept { return frames_; }

    // Finds the database frame closest to (clip_index, time_sec), or UINT32_MAX if clip not in DB.
    [[nodiscard]] uint32_t find_db_frame_for_clip_time(uint32_t clip_index, float time_sec) const noexcept;

    // Normalizes a raw feature vector using the baked per-channel mean/std-dev.
    [[nodiscard]] std::array<float, kMotionFeatureDim> normalize_query(
        const std::array<float, kMotionFeatureDim>& raw) const noexcept;

    // Evaluates exact normalized feature vector for a single database frame index.
    [[nodiscard]] bool get_normalized_frame_features(
        uint32_t db_frame_index,
        std::array<float, kMotionFeatureDim>& out_norm) const noexcept;

    // Searches the database using 2-level AABB cluster BVH + AVX2/scalar L2 distance.
    // Guarantees bit-exact parity across BvhAvx2, BvhScalar, BruteForceAvx2, and BruteForceScalar.
    [[nodiscard]] MotionSearchResult search(const MotionQuery& query) const noexcept;

    // Extracts live pose features (foot local positions/velocities + hip velocity) from two poses.
    void extract_pose_query_features(const Skeleton& skeleton,
                                     std::span<const PoseTrs> prev_pose,
                                     std::span<const PoseTrs> curr_pose,
                                     float dt,
                                     MotionQuery& io_query) const noexcept;

    [[nodiscard]] uint64_t estimated_bytes() const noexcept;

private:
    MotionFeatureSchema schema_{};
    int32_t root_joint_ = -1;
    int32_t hips_joint_ = -1;
    int32_t left_foot_joint_ = -1;
    int32_t right_foot_joint_ = -1;

    std::array<float, kMotionFeatureDim> mean_{};
    std::array<float, kMotionFeatureDim> inv_std_{};

    std::vector<MotionDatabaseFrameMeta> frames_;
    // Normalized features indexed by db_frame_index (for O(1) continuation evaluation & inspection)
    std::vector<std::array<float, kMotionFeatureDim>> norm_features_;
    std::vector<MotionFeatureBlock8> blocks_;
    std::vector<MotionLeafCluster> leaf_clusters_;
    std::vector<MotionSuperCluster> super_clusters_;
    uint64_t db_hash_ = 0ULL;
};

// Critically-damped spring-damper predicting future character-local root trajectory XZ positions
// and facing directions from desired world velocity & facing.
struct LocomotionTrajectoryPredictor {
    Float2 current_vel_xz{0.0f, 0.0f};
    Float2 current_acc_xz{0.0f, 0.0f};
    float current_facing_yaw = 0.0f;   // rad (0 => +Z, +pi/2 => +X)
    float current_yaw_vel = 0.0f;      // rad/s
    float velocity_half_life_sec = 0.14f;
    float facing_half_life_sec = 0.10f;

    void reset(float initial_facing_yaw = 0.0f) noexcept;

    void update(float dt, Vec3 desired_vel_world, Vec3 desired_facing_dir_world) noexcept;

    void predict_character_local(const MotionFeatureSchema& schema,
                                 Vec3 desired_vel_world,
                                 Vec3 desired_facing_dir_world,
                                 std::array<Float2, kMotionTrajectoryHorizons>& out_pos_xz,
                                 std::array<Float2, kMotionTrajectoryHorizons>& out_dir_xz) const noexcept;

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] constexpr bool operator==(const LocomotionTrajectoryPredictor&) const = default;
};

struct FootLockChannel {
    bool locked = false;
    bool prev_planted = false;
    Float3 locked_world_pos{0.0f, 0.0f, 0.0f};
    float lock_weight = 0.0f;
    float last_skate_m = 0.0f;

    [[nodiscard]] constexpr bool operator==(const FootLockChannel&) const = default;
};

struct FootLockConfig {
    bool enabled = true;
    uint32_t left_hip_joint = kInvalidJointIndex;
    uint32_t left_knee_joint = kInvalidJointIndex;
    uint32_t left_ankle_joint = kInvalidJointIndex;
    uint32_t right_hip_joint = kInvalidJointIndex;
    uint32_t right_knee_joint = kInvalidJointIndex;
    uint32_t right_ankle_joint = kInvalidJointIndex;
    Float3 left_knee_pole_local{0.0f, 0.0f, 1.0f};
    Float3 right_knee_pole_local{0.0f, 0.0f, 1.0f};
    float unlock_blend_sec = 0.10f;
    float max_lock_stretch_m = 0.45f;

    [[nodiscard]] constexpr bool operator==(const FootLockConfig&) const = default;
};

struct FootLockSolver {
    FootLockConfig config{};
    FootLockChannel left{};
    FootLockChannel right{};
    float max_planted_skate_m = 0.0f;
    uint32_t lock_engagements = 0u;

    void reset() noexcept;

    // Updates lock latch/release state from `left_planted` / `right_planted` contact flags and
    // optionally applies TwoBoneIK directly into `local_pose` (`apply_ik = true`).
    void update_and_solve(float dt,
                          bool left_planted,
                          bool right_planted,
                          const Mat4& entity_world_matrix,
                          const Skeleton& skel,
                          std::span<PoseTrs> local_pose,
                          bool apply_ik = true);

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] constexpr bool operator==(const FootLockSolver&) const = default;
};

struct MotionMatcherSnapshot {
    bool enabled = true;
    float blend_weight = 1.0f;
    uint32_t current_clip_index = 0u;
    uint32_t current_db_frame_index = UINT32_MAX;
    float current_time_sec = 0.0f;
    bool current_looping = true;
    bool current_left_planted = false;
    bool current_right_planted = false;
    float time_since_last_search = 0.0f;
    float search_interval_sec = 0.10f;
    float continue_cost_bias = -0.15f;
    uint32_t required_tag_mask = MotionTag_None;
    uint32_t allowed_tag_mask = MotionTag_All;
    Float3 desired_velocity_world{0.0f, 0.0f, 0.0f};
    Float3 desired_facing_world{0.0f, 0.0f, 1.0f};
    MotionFeatureWeights weights{};
    bool use_inertialization = true;
    float inertialize_half_life_sec = 0.12f;
    uint32_t total_searches = 0u;
    uint32_t total_cuts = 0u;
    float last_search_cost = 0.0f;
    float last_pruned_ratio = 0.0f;
    LocomotionTrajectoryPredictor predictor{};
    FootLockSolver foot_lock{};

    [[nodiscard]] bool operator==(const MotionMatcherSnapshot&) const = default;
};

class MotionMatcherInstance {
public:
    MotionMatcherInstance() = default;
    explicit MotionMatcherInstance(std::shared_ptr<const MotionDatabase> db);

    void set_database(std::shared_ptr<const MotionDatabase> db);
    [[nodiscard]] const MotionDatabase* database() const noexcept { return db_.get(); }
    [[nodiscard]] std::shared_ptr<const MotionDatabase> database_shared() const noexcept { return db_; }
    [[nodiscard]] bool is_valid() const noexcept { return db_ != nullptr && db_->is_valid(); }

    void set_enabled(bool e) noexcept { state_.enabled = e; }
    [[nodiscard]] bool is_enabled() const noexcept { return state_.enabled; }
    void set_blend_weight(float w) noexcept { state_.blend_weight = std::clamp(w, 0.0f, 1.0f); }
    [[nodiscard]] float blend_weight() const noexcept { return state_.blend_weight; }

    void set_desired_motion(Vec3 desired_vel_world,
                            Vec3 desired_facing_world,
                            uint32_t required_tags = MotionTag_None,
                            uint32_t allowed_tags = MotionTag_All) noexcept;
    void set_search_interval(float sec) noexcept { state_.search_interval_sec = std::max(sec, 0.0f); }
    void set_continue_cost_bias(float bias) noexcept { state_.continue_cost_bias = bias; }
    void set_weights(const MotionFeatureWeights& w) noexcept { state_.weights = w; }
    void set_inertialization(bool enable, float half_life_sec = 0.12f) noexcept {
        state_.use_inertialization = enable;
        state_.inertialize_half_life_sec = std::max(half_life_sec, 1e-4f);
    }

    [[nodiscard]] FootLockSolver& foot_lock() noexcept { return state_.foot_lock; }
    [[nodiscard]] const FootLockSolver& foot_lock() const noexcept { return state_.foot_lock; }
    [[nodiscard]] LocomotionTrajectoryPredictor& predictor() noexcept { return state_.predictor; }
    [[nodiscard]] const LocomotionTrajectoryPredictor& predictor() const noexcept { return state_.predictor; }

    [[nodiscard]] uint32_t current_clip_index() const noexcept { return state_.current_clip_index; }
    [[nodiscard]] uint32_t current_db_frame_index() const noexcept { return state_.current_db_frame_index; }
    [[nodiscard]] float current_time_sec() const noexcept { return state_.current_time_sec; }
    [[nodiscard]] bool left_foot_planted() const noexcept { return state_.current_left_planted; }
    [[nodiscard]] bool right_foot_planted() const noexcept { return state_.current_right_planted; }
    [[nodiscard]] uint32_t total_searches() const noexcept { return state_.total_searches; }
    [[nodiscard]] uint32_t total_cuts() const noexcept { return state_.total_cuts; }
    [[nodiscard]] float last_search_cost() const noexcept { return state_.last_search_cost; }
    [[nodiscard]] float last_pruned_ratio() const noexcept { return state_.last_pruned_ratio; }

    // Steps motion matching, updates trajectory predictor, triggers inertialized cuts on clip/frame jumps,
    // and samples the active pose into `out_pose` (plus optional foot locking).
    void step(float dt,
              const Skeleton& skel,
              std::span<const AnimationClip> clips,
              const Mat4& entity_world_matrix,
              std::span<PoseTrs> out_pose,
              InertializerState* inertializer = nullptr,
              bool apply_foot_lock_ik = true,
              bool force_inertial_cut = false);

    // Evaluates current matched clip pose without advancing timers or running search (for save restore).
    void evaluate_current_pose(const Skeleton& skel,
                               std::span<const AnimationClip> clips,
                               std::span<PoseTrs> out_pose,
                               const Mat4& entity_world_matrix = Mat4::identity(),
                               bool apply_foot_lock_ik = false) const;

    [[nodiscard]] MotionMatcherSnapshot capture_snapshot() const noexcept { return state_; }
    void restore_snapshot(const MotionMatcherSnapshot& snap) noexcept { state_ = snap; }
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    std::shared_ptr<const MotionDatabase> db_;
    MotionMatcherSnapshot state_{};
    std::vector<PoseTrs> scratch_prev_;
    std::vector<PoseTrs> scratch_next_;
    std::vector<JointVelocity> scratch_vel_new_;
};

} // namespace stratum::animation
