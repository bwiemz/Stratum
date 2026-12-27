#pragma once

#include "stratum/ai/blackboard.hpp"
#include "stratum/animation/anim_graph.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::ai {

inline constexpr uint32_t kCurrentBtVersion = 1u;
inline constexpr size_t kMaxBtNodes = 1024u;
inline constexpr size_t kMaxBtChildrenPerNode = 128u;
inline constexpr size_t kMaxBtCustomArgs = 64u;

enum class BtStatus : uint8_t {
    Success = 0,
    Failure = 1,
    Running = 2,
};

enum class BtNodeKind : uint8_t {
    // Composites
    Sequence = 0,
    Selector = 1,
    Parallel = 2,
    // Decorators
    Inverter = 3,
    Repeater = 4,
    Cooldown = 5,
    Condition = 6,
    // Leaves
    Wait = 7,
    SetBlackboard = 8,
    ClearBlackboard = 9,
    MoveTo = 10,
    EmitSound = 11,
    SetAnimParam = 12,
    CustomLeaf = 13,
};

enum class BtParallelPolicy : uint8_t {
    RequireAll = 0,
    RequireOne = 1,
};

enum class BtCompareOp : uint8_t {
    Equal = 0,
    NotEqual = 1,
    Less = 2,
    LessEqual = 3,
    Greater = 4,
    GreaterEqual = 5,
    IsSet = 6,
    NotSet = 7,
};

struct BtNode {
    uint32_t id = 0u;
    BtNodeKind kind = BtNodeKind::Wait;
    std::string name;
    std::vector<uint32_t> children;

    // Parallel composite policy
    BtParallelPolicy parallel_policy = BtParallelPolicy::RequireAll;

    // Repeater (0 == infinite until failure, >=1 == fixed count)
    uint32_t repeat_count = 1u;
    bool stop_on_failure = true;

    // Cooldown / Wait duration (seconds)
    float duration_sec = 0.0f;

    // Condition / SetBlackboard / ClearBlackboard
    std::string bb_key;
    std::string bb_source_key; // optional for SetBlackboard: copy value from another key
    BtCompareOp compare_op = BtCompareOp::IsSet;
    BlackboardValue value{};

    // MoveTo leaf
    std::string target_key; // optional Vec3 Blackboard key; if empty, uses target_pos
    Float3 target_pos{0.0f, 0.0f, 0.0f};
    float arrival_tolerance = 0.35f;
    float speed_scale = 1.0f;

    // EmitSound leaf
    float sound_loudness = 1.0f;
    std::string sound_tag;

    // SetAnimParam leaf
    std::string anim_param_name;
    animation::AnimGraphParamType anim_param_type = animation::AnimGraphParamType::Float;
    float anim_float_val = 0.0f;
    int32_t anim_int_val = 0;
    bool anim_bool_val = false;

    // CustomLeaf (extensible plugin registry hook for Rank 25)
    std::string custom_type;
    std::map<std::string, std::string, std::less<>> custom_args;

    [[nodiscard]] bool operator==(const BtNode&) const = default;
};

struct BehaviorTreeAsset {
    uint32_t version = kCurrentBtVersion;
    std::string name = "UntitledBT";
    uint32_t root_id = 0u;
    std::vector<BtNode> nodes;

    [[nodiscard]] bool operator==(const BehaviorTreeAsset&) const = default;
};

struct BtNodeMemory {
    uint32_t active_child = 0u;
    uint32_t repeat_done = 0u;
    float elapsed_sec = 0.0f;
    float cooldown_remaining = 0.0f;
    BtStatus last_status = BtStatus::Failure;
    bool started = false;
    float custom_f0 = 0.0f;
    int32_t custom_i0 = 0;
};

class PerceptionSystem;
class BtLeafRegistry;

struct BtTickContext {
    ecs::Entity agent = ecs::Entity::null();
    ecs::World* world = nullptr;
    physics::PhysicsWorld* physics = nullptr;
    nav::CrowdManager* crowd = nullptr;
    nav::CrowdAgentHandle crowd_handle = nav::kInvalidCrowdAgent;
    physics::CharacterController* controller = nullptr;
    Blackboard* blackboard = nullptr;
    PerceptionSystem* perception = nullptr;
    const BtLeafRegistry* leaf_registry = nullptr;
    uint32_t team_id = 1u;

    // Optional integration callbacks (keeps stratum_ai 100% pure-CPU with 0 SDL3/Vulkan deps)
    std::function<void(ecs::Entity agent, Vec3 pos, float loudness, std::string_view tag)> on_emit_sound;
    std::function<void(ecs::Entity agent,
                       std::string_view param_name,
                       animation::AnimGraphParamType param_type,
                       float fval,
                       int32_t ival,
                       bool bval)> on_set_anim_param;
};

using CustomLeafFn = std::function<BtStatus(const BtNode& node, float dt, BtTickContext& ctx, BtNodeMemory& mem)>;

// Extensible custom BT leaf node registry (ready for Rank 25 Plugin SDK).
class BtLeafRegistry {
public:
    bool register_leaf_node(std::string_view type_name, CustomLeafFn fn);
    bool unregister_leaf_node(std::string_view type_name);
    [[nodiscard]] bool has_leaf_node(std::string_view type_name) const noexcept;
    [[nodiscard]] const CustomLeafFn* find(std::string_view type_name) const noexcept;
    void clear() noexcept { leaves_.clear(); }
    [[nodiscard]] size_t size() const noexcept { return leaves_.size(); }

private:
    std::map<std::string, CustomLeafFn, std::less<>> leaves_;
};

// Pure-CPU deterministic Behavior Tree runtime evaluator.
class BtInstance {
public:
    BtInstance() = default;
    explicit BtInstance(const BehaviorTreeAsset& asset);
    ~BtInstance();

    BtInstance(const BtInstance& other);
    BtInstance& operator=(const BtInstance& other);
    BtInstance(BtInstance&& other) noexcept;
    BtInstance& operator=(BtInstance&& other) noexcept;

    [[nodiscard]] Status init(const BehaviorTreeAsset& asset);
    void reset_runtime_state() noexcept;
    void clear() noexcept;

    [[nodiscard]] BtStatus tick(float dt, BtTickContext& ctx);

    [[nodiscard]] bool is_valid() const noexcept { return valid_; }
    [[nodiscard]] const BehaviorTreeAsset& asset() const noexcept { return asset_; }
    [[nodiscard]] uint64_t asset_hash() const noexcept { return asset_hash_; }
    [[nodiscard]] BtStatus last_status() const noexcept { return last_status_; }
    [[nodiscard]] uint64_t tick_count() const noexcept { return tick_count_; }
    [[nodiscard]] std::string_view last_active_leaf() const noexcept { return last_active_leaf_; }

    // Rank 19 .stsave / .stsave.json lossless snapshot capture & restore
    void capture_memory(std::vector<scene::SaveBtNodeMemory>& out) const;
    void restore_memory(const std::vector<scene::SaveBtNodeMemory>& saved);

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

private:
    void advance_cooldowns(float dt) noexcept;
    void reset_subtree(uint32_t node_index) noexcept;
    [[nodiscard]] BtStatus tick_node(uint32_t node_index, float dt, BtTickContext& ctx);
    [[nodiscard]] bool evaluate_condition(const BtNode& node, const Blackboard& bb) const noexcept;
    [[nodiscard]] BtStatus tick_move_to(const BtNode& node, float dt, BtTickContext& ctx, BtNodeMemory& mem);

    void sync_tracked_bytes() noexcept;
    void release_tracked_bytes() noexcept;

    BehaviorTreeAsset asset_{};
    uint64_t asset_hash_ = 0u;
    uint32_t root_index_ = UINT32_MAX;
    std::unordered_map<uint32_t, uint32_t> id_to_index_;
    std::vector<std::vector<uint32_t>> child_indices_;
    std::vector<BtNodeMemory> memory_;
    BtStatus last_status_ = BtStatus::Failure;
    uint64_t tick_count_ = 0u;
    std::string last_active_leaf_;
    bool valid_ = false;
    size_t tracked_bytes_ = 0u;
};

// Enum string conversions
[[nodiscard]] std::string_view bt_status_name(BtStatus status) noexcept;
[[nodiscard]] std::string_view bt_node_kind_name(BtNodeKind kind) noexcept;
[[nodiscard]] bool parse_bt_node_kind(std::string_view sv, BtNodeKind& out) noexcept;
[[nodiscard]] std::string_view bt_parallel_policy_name(BtParallelPolicy policy) noexcept;
[[nodiscard]] bool parse_bt_parallel_policy(std::string_view sv, BtParallelPolicy& out) noexcept;
[[nodiscard]] std::string_view bt_compare_op_name(BtCompareOp op) noexcept;
[[nodiscard]] bool parse_bt_compare_op(std::string_view sv, BtCompareOp& out) noexcept;

// Validation & canonical hash
[[nodiscard]] Status validate_behavior_tree(const BehaviorTreeAsset& asset);
[[nodiscard]] uint64_t compute_behavior_tree_hash(const BehaviorTreeAsset& asset) noexcept;

// .stbt DSL & lossless JSON roundtrip
[[nodiscard]] Result<BehaviorTreeAsset> parse_stbt(std::string_view src);
[[nodiscard]] std::string format_stbt(const BehaviorTreeAsset& asset);
[[nodiscard]] Result<BehaviorTreeAsset> load_stbt(const std::filesystem::path& path);
[[nodiscard]] Status save_stbt(const std::filesystem::path& path, const BehaviorTreeAsset& asset);

[[nodiscard]] scene::JsonValue bt_to_json(const BehaviorTreeAsset& asset);
[[nodiscard]] Result<BehaviorTreeAsset> bt_from_json(const scene::JsonValue& json);

} // namespace stratum::ai
