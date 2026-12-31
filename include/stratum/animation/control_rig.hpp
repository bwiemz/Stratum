#pragma once

#include "stratum/animation/skeleton.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

inline constexpr uint32_t kCurrentControlRigVersion = 1u;
inline constexpr size_t kMaxControlRigNodes = 256u;
inline constexpr size_t kMaxControlRigEdges = 1024u;
inline constexpr size_t kMaxControlRigChainBones = 64u;
// Exact integer tick resolution divisible by 30, 60, 120, 240, 144, 100, and 1000 Hz.
inline constexpr uint64_t kControlRigTicksPerSec = 1440000ULL;
inline constexpr uint64_t kMaxControlRigAccumTicks = 10ULL * kControlRigTicksPerSec;

enum class ControlRigNodeKind : uint8_t {
    FabrikIK = 0,
    TwoBoneIK = 1,
    AimLookAt = 2,
    SpringSecondary = 3,
    FloorContactLock = 4,
    TwistDistribution = 5,
};

struct ControlRigNode {
    uint32_t id = 0u;
    ControlRigNodeKind kind = ControlRigNodeKind::TwoBoneIK;
    std::string name;
    bool enabled = true;
    float weight = 1.0f;

    // Shared bone chain / limb references
    std::vector<std::string> chain_bones; // FabrikIK (>=2), AimLookAt (>=1), TwistDistribution driven bones (>=1)
    std::string root_bone;                // TwoBoneIK root, FloorContactLock hip/root (optional)
    std::string mid_bone;                 // TwoBoneIK mid, FloorContactLock knee/mid (optional)
    std::string end_bone;                 // TwoBoneIK end, FloorContactLock foot/end
    std::string source_bone;              // SpringSecondary bone, TwistDistribution driver bone
    std::string child_bone;               // SpringSecondary optional tip child bone (for bone length/axis)

    // FabrikIK & TwoBoneIK target / limits / soft extension
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    bool target_in_world_space = false;
    Float3 pole_vector{0.0f, 0.0f, 1.0f};
    bool use_pole_vector = false;
    std::vector<float> max_swing_angles_deg; // FabrikIK per-joint angular swing limits
    float default_max_swing_deg = 180.0f;
    float tolerance = 1e-4f;
    uint32_t max_iterations = 24u;
    float max_extension_ratio = 0.999f;      // TwoBoneIK & FabrikIK unreachable-target clamp
    float soft_extension_start = 0.95f;      // TwoBoneIK soft-extension anti-pop knee/elbow start [0.5, max_extension_ratio]

    // AimLookAt parameters
    std::vector<float> bone_weights;
    Float3 aim_axis{0.0f, 0.0f, 1.0f};
    Float3 up_axis{0.0f, 1.0f, 0.0f};
    float max_yaw_deg = 75.0f;
    float max_pitch_deg = 45.0f;
    float half_life_sec = 0.0f;              // 0 => immediate deterministic aim; >0 => damped fixed-dt smoothing

    // SpringSecondary parameters (deterministic fixed-dt semi-implicit spring solver)
    Float3 bone_axis{0.0f, -1.0f, 0.0f};     // fallback local bone direction if child_bone is omitted
    float bone_length = 0.35f;               // fallback length if child_bone is omitted
    float stiffness = 90.0f;                 // spring stiffness (1/s^2)
    float damping = 10.0f;                   // velocity damping (1/s)
    Float3 gravity{0.0f, -9.81f, 0.0f};      // world/model gravity acceleration
    float max_angle_deg = 45.0f;             // max cone deflection from rest bone axis
    float fixed_dt = 1.0f / 240.0f;          // canonical deterministic sub-step (exact divisor of 30/60/120/240 Hz!)
    float max_dt_clamp = 0.1f;               // cap extreme dt spikes (zero blow-up)
    float teleport_threshold = 2.5f;         // anchor jump distance that resets spring cleanly
    bool simulate_in_world_space = true;

    // FloorContactLock parameters
    float floor_height = 0.0f;
    Float3 plane_normal{0.0f, 1.0f, 0.0f};
    float foot_height_offset = 0.0f;
    float lock_threshold = 0.15f;            // height above floor where lock blends out smoothly
    bool floor_in_world_space = false;

    // TwistDistribution & Transform Driver parameters
    Float3 twist_axis{1.0f, 0.0f, 0.0f};     // local axis along which twist is extracted from source_bone
    std::vector<float> twist_weights;        // per-driven-bone twist fraction (can be negative for counter-twist)
    Float3 driven_pos_per_rad{0.0f, 0.0f, 0.0f};   // optional corrective translation per radian of twist
    Float3 driven_scale_per_rad{0.0f, 0.0f, 0.0f}; // optional corrective scale delta per |radian| of twist
    bool additive_twist = true;

    [[nodiscard]] bool operator==(const ControlRigNode&) const = default;
};

struct ControlRigEdge {
    uint32_t from_node = 0u;
    uint32_t to_node = 0u;

    [[nodiscard]] constexpr bool operator==(const ControlRigEdge&) const = default;
};

struct ControlRigGraph {
    uint32_t version = kCurrentControlRigVersion;
    std::string name = "UntitledControlRig";
    std::vector<ControlRigNode> nodes;
    std::vector<ControlRigEdge> edges;

    [[nodiscard]] bool operator==(const ControlRigGraph&) const = default;
};

struct CompiledControlRigNode {
    ControlRigNode desc{};
    std::vector<uint32_t> chain_joints;
    uint32_t root_joint = kInvalidJointIndex;
    uint32_t mid_joint = kInvalidJointIndex;
    uint32_t end_joint = kInvalidJointIndex;
    uint32_t source_joint = kInvalidJointIndex;
    uint32_t child_joint = kInvalidJointIndex;
    float resolved_bone_length = 0.35f;
    Float3 resolved_bone_axis{0.0f, -1.0f, 0.0f};
    uint64_t fixed_step_ticks = 6000ULL;
};

struct CompiledControlRig {
    uint64_t graph_hash = 0ULL;
    std::string name;
    uint32_t skeleton_joint_count = 0u;
    std::vector<CompiledControlRigNode> nodes; // stored in canonical topological execution order
    std::unordered_map<uint32_t, uint32_t> id_to_index;
    std::unordered_map<std::string, uint32_t> name_to_index;

    [[nodiscard]] bool is_valid() const noexcept {
        return !nodes.empty() && skeleton_joint_count > 0u;
    }
};

// Serializable deterministic runtime state (persisted losslessly in DET2 save/load/replay!)
struct ControlRigSpringBoneState {
    uint32_t node_id = 0u;
    bool initialized = false;
    Float3 tip_pos{0.0f, 0.0f, 0.0f};
    Float3 tip_vel{0.0f, 0.0f, 0.0f};
    Float3 last_anchor_pos{0.0f, 0.0f, 0.0f};
    uint64_t accum_ticks = 0ULL;
    uint64_t step_count = 0ULL;

    [[nodiscard]] constexpr bool operator==(const ControlRigSpringBoneState&) const = default;
};

struct ControlRigAimState {
    uint32_t node_id = 0u;
    bool initialized = false;
    float current_yaw_rad = 0.0f;
    float current_pitch_rad = 0.0f;

    [[nodiscard]] constexpr bool operator==(const ControlRigAimState&) const = default;
};

struct ControlRigTargetOverride {
    uint32_t node_id = 0u;
    bool has_target_pos = false;
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    bool has_pole_vector = false;
    Float3 pole_vector{0.0f, 0.0f, 1.0f};
    bool has_weight = false;
    float weight = 1.0f;
    bool has_floor_height = false;
    float floor_height = 0.0f;

    [[nodiscard]] constexpr bool operator==(const ControlRigTargetOverride&) const = default;
};

struct ControlRigRuntimeState {
    uint64_t graph_hash = 0ULL;
    bool enabled = true;
    std::vector<ControlRigSpringBoneState> springs;
    std::vector<ControlRigAimState> aims;
    std::vector<ControlRigTargetOverride> overrides;

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] bool operator==(const ControlRigRuntimeState&) const = default;
};

struct ControlRigNodeEvalResult {
    uint32_t node_id = 0u;
    ControlRigNodeKind kind = ControlRigNodeKind::TwoBoneIK;
    bool valid = false;
    bool converged = false;
    bool clamped = false;
    uint32_t iterations = 0u;
    float final_error = 0.0f;
    Float3 solved_pos{0.0f, 0.0f, 0.0f};
    float metric = 0.0f; // aim yaw deg / twist deg / spring deflection deg / contact blend
};

class ControlRigInstance {
public:
    ControlRigInstance() = default;
    explicit ControlRigInstance(CompiledControlRig compiled);

    void reset(CompiledControlRig compiled);
    void reset_state() noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return compiled_.is_valid(); }
    [[nodiscard]] bool is_enabled() const noexcept { return enabled_; }
    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    [[nodiscard]] uint64_t graph_hash() const noexcept { return compiled_.graph_hash; }
    [[nodiscard]] const CompiledControlRig& compiled() const noexcept { return compiled_; }
    [[nodiscard]] size_t node_count() const noexcept { return compiled_.nodes.size(); }

    // Dynamic per-node target/weight/floor overrides (by node ID or node name)
    bool set_node_target(uint32_t node_id,
                         Vec3 target_pos,
                         std::optional<Vec3> pole_vector = std::nullopt,
                         std::optional<float> weight = std::nullopt) noexcept;
    bool set_node_target(std::string_view node_name,
                         Vec3 target_pos,
                         std::optional<Vec3> pole_vector = std::nullopt,
                         std::optional<float> weight = std::nullopt) noexcept;

    bool set_node_floor_height(uint32_t node_id,
                               float floor_height,
                               std::optional<float> weight = std::nullopt) noexcept;
    bool set_node_floor_height(std::string_view node_name,
                               float floor_height,
                               std::optional<float> weight = std::nullopt) noexcept;

    bool set_node_weight(uint32_t node_id, float weight) noexcept;
    bool set_node_weight(std::string_view node_name, float weight) noexcept;

    void clear_node_override(uint32_t node_id) noexcept;

    // Evaluates all compiled Control Rig nodes in topological DAG order onto `io_local_pose`.
    // When `dt == 0.0f`, springs & aim smoothers apply their current state without advancing time
    // (guarantees idempotent bit-exact save/reload restoration!).
    void evaluate(const Skeleton& skel,
                  std::span<PoseTrs> io_local_pose,
                  float dt,
                  const Mat4& entity_world_matrix = Mat4::identity());

    [[nodiscard]] ControlRigNodeEvalResult last_node_result(uint32_t node_id) const noexcept;
    [[nodiscard]] ControlRigNodeEvalResult last_node_result(std::string_view node_name) const noexcept;
    [[nodiscard]] std::span<const ControlRigNodeEvalResult> last_results() const noexcept {
        return last_results_;
    }

    [[nodiscard]] const ControlRigSpringBoneState* spring_state(uint32_t node_id) const noexcept;
    [[nodiscard]] const ControlRigSpringBoneState* spring_state(std::string_view node_name) const noexcept;

    [[nodiscard]] ControlRigRuntimeState capture_state() const;
    void restore_state(const ControlRigRuntimeState& state) noexcept;
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    [[nodiscard]] uint32_t find_index_by_id(uint32_t node_id) const noexcept;
    [[nodiscard]] uint32_t find_index_by_name(std::string_view node_name) const noexcept;

    CompiledControlRig compiled_{};
    bool enabled_ = true;
    std::vector<ControlRigSpringBoneState> spring_states_; // indexed by compiled node index (valid if SpringSecondary)
    std::vector<ControlRigAimState> aim_states_;           // indexed by compiled node index (valid if AimLookAt)
    std::vector<ControlRigTargetOverride> overrides_;      // indexed by compiled node index
    std::vector<ControlRigNodeEvalResult> last_results_;
};

// Enum string conversions
[[nodiscard]] std::string_view control_rig_node_kind_name(ControlRigNodeKind kind) noexcept;
[[nodiscard]] bool parse_control_rig_node_kind(std::string_view sv, ControlRigNodeKind& out) noexcept;

// Canonical FNV-1a graph hash
[[nodiscard]] uint64_t compute_control_rig_hash(const ControlRigGraph& graph) noexcept;

// Explicit DAG validation (cycles, duplicate/missing node IDs, ranges, NaNs, optional skeleton joint checks)
[[nodiscard]] Status validate_control_rig(const ControlRigGraph& graph, const Skeleton* skel = nullptr);
[[nodiscard]] Result<std::vector<uint32_t>> topological_sort_control_rig(const ControlRigGraph& graph);

// Compiles a validated ControlRigGraph against a concrete Skeleton into canonical execution order.
[[nodiscard]] Result<CompiledControlRig> compile_control_rig(const ControlRigGraph& graph,
                                                             const Skeleton& skel);

// Strict .stcrig JSON codec (rejects cycles, duplicate keys, unknown keys, invalid bone/node refs, NaN)
[[nodiscard]] scene::JsonValue control_rig_to_json(const ControlRigGraph& graph);
[[nodiscard]] std::string format_stcrig(const ControlRigGraph& graph);
[[nodiscard]] Result<ControlRigGraph> parse_stcrig(std::string_view src);
[[nodiscard]] Result<ControlRigGraph> load_stcrig(const std::filesystem::path& path);
[[nodiscard]] Status save_stcrig(const std::filesystem::path& path, const ControlRigGraph& graph);

} // namespace stratum::animation
