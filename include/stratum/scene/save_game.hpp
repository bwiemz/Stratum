#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_migration.hpp"
#include "stratum/scene/world_partition.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace stratum::scene {

inline constexpr char kSaveMagic[4] = {'S', 'T', 'S', 'V'};
inline constexpr uint32_t kMinSaveVersion = 1u;
inline constexpr uint32_t kCurrentSaveVersion = 1u;
inline constexpr size_t kSaveHeaderBytes = 40u;
inline constexpr uint64_t kMaxSavePayloadBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kMaxSaveEntities = 1u << 20;
inline constexpr uint32_t kMaxSaveCustomEntries = 1u << 16;
inline constexpr uint32_t kMaxSaveStringBytes = 1u << 20;
inline constexpr uint32_t kMaxSaveBlobBytes = 16u << 20;
inline constexpr uint32_t kMaxSaveAnimLayers = 64u;
inline constexpr uint32_t kMaxSaveVmVars = 1024u;
inline constexpr uint32_t kMaxSaveVmRegs = 64u;
inline constexpr uint32_t kMaxSavePhysicsManifolds = 1u << 18;
inline constexpr uint32_t kMaxSaveStreamCells = 65536u;
inline constexpr uint32_t kMaxSaveBlackboardEntries = 1024u;
inline constexpr uint32_t kMaxSaveBtMemory = 1024u;
inline constexpr uint32_t kMaxSaveAiMemories = 256u;
inline constexpr uint32_t kMaxSaveSequenceCameras = 64u;
inline constexpr uint32_t kMaxSaveClothVerts = 65536u;
inline constexpr uint32_t kMaxSaveClothConstraints = 262144u;
inline constexpr uint32_t kMaxSaveHairPoints = 65536u;

enum class SaveFormat : uint8_t {
    Binary = 0, // Compact binary `.stsave`
    Json = 1    // Human-inspectable `.stsave.json`
};

struct SaveHeader {
    char magic[4] = {'S', 'T', 'S', 'V'};
    uint32_t version = kCurrentSaveVersion;
    uint64_t scene_hash = 0;
    uint64_t payload_bytes = 0;
    uint64_t checksum_fnv1a64 = 0;
    uint64_t timestamp_unix = 0;

    constexpr bool operator==(const SaveHeader&) const = default;
};

using SaveCustomValue = std::variant<bool, int64_t, double, std::string, Vec3>;

// Extensible typed key-value bag for game-level persistent state (inventory, quests, score, HP, flags).
class SaveCustomBag {
public:
    void set_bool(std::string key, bool value);
    void set_int(std::string key, int64_t value);
    void set_double(std::string key, double value);
    void set_string(std::string key, std::string value);
    void set_vec3(std::string key, Vec3 value);
    void set(std::string key, SaveCustomValue value);

    [[nodiscard]] std::optional<bool> get_bool(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<int64_t> get_int(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<double> get_double(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<std::string_view> get_string(std::string_view key) const noexcept;
    [[nodiscard]] std::optional<Vec3> get_vec3(std::string_view key) const noexcept;
    [[nodiscard]] const SaveCustomValue* find(std::string_view key) const noexcept;

    [[nodiscard]] bool contains(std::string_view key) const noexcept;
    bool erase(std::string_view key);
    void clear() noexcept { entries_.clear(); }
    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] const std::map<std::string, SaveCustomValue, std::less<>>& entries() const noexcept {
        return entries_;
    }

    bool operator==(const SaveCustomBag&) const = default;

private:
    std::map<std::string, SaveCustomValue, std::less<>> entries_;
};

struct SaveTransformState {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};

    constexpr bool operator==(const SaveTransformState&) const = default;
};

struct SaveRigidBodyState {
    ecs::BodyType type = ecs::BodyType::Dynamic;
    float mass = 1.0f;
    float restitution = 0.2f;
    float friction = 0.6f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    Float3 linear_velocity{0.0f, 0.0f, 0.0f};
    Float3 angular_velocity{0.0f, 0.0f, 0.0f};
    bool sleeping = false;
    float sleep_timer = 0.0f;

    constexpr bool operator==(const SaveRigidBodyState&) const = default;
};

struct SaveColliderState {
    ecs::ShapeType shape = ecs::ShapeType::Box;
    Float3 half_extents{0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    Float3 plane_normal{0.0f, 1.0f, 0.0f};
    float plane_offset = 0.0f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    bool is_trigger = false;
    bool enable_ccd = false;

    constexpr bool operator==(const SaveColliderState&) const = default;
};

struct SaveCharacterControllerState {
    float radius = 0.35f;
    float half_height = 0.55f;
    float max_slope_deg = 45.0f;
    float step_height = 0.35f;
    float skin_width = 0.02f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 ground_normal{0.0f, 1.0f, 0.0f};
    bool grounded = false;
    bool hit_ceiling = false;
    bool hit_wall = false;
    bool stepped_up = false;

    constexpr bool operator==(const SaveCharacterControllerState&) const = default;
};

struct SaveAnimLayerState {
    uint32_t layer_index = 0;
    uint32_t clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    float weight = 1.0f;
    bool playing = true;
    bool looping = true;
    float param_1d = 0.0f;
    Float2 param_2d{0.0f, 0.0f};
    float blend_phase = 0.0f;

    constexpr bool operator==(const SaveAnimLayerState&) const = default;
};

struct SaveSkinnedState {
    uint64_t skeleton_asset_id = 0;
    uint32_t active_clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    bool playing = true;
    bool looping = true;
    std::vector<SaveAnimLayerState> layers;

    bool operator==(const SaveSkinnedState&) const = default;
};

struct SaveAudioState {
    uint64_t clip_id = 0;
    float volume = 1.0f;
    float pitch = 1.0f;
    float min_distance = 1.0f;
    float max_distance = 50.0f;
    bool looping = false;
    bool spatial = true;
    bool playing = false;
    bool streamed = false;

    constexpr bool operator==(const SaveAudioState&) const = default;
};

struct SaveParticleEmitterState {
    uint32_t seed = 1337u;
    uint32_t max_particles = 256u;
    float spawn_rate = 24.0f;
    uint32_t burst_count = 0u;
    float burst_interval = 0.0f;
    bool looping = true;
    bool enabled = true;

    constexpr bool operator==(const SaveParticleEmitterState&) const = default;
};

struct SaveNavAgentState {
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    Float3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    bool enabled = true;

    constexpr bool operator==(const SaveNavAgentState&) const = default;
};

struct SaveScriptVmVar {
    uint64_t name_hash = 0;
    uint16_t reg_idx = 0;
    float value = 0.0f;

    constexpr bool operator==(const SaveScriptVmVar&) const = default;
};

struct SaveScriptState {
    uint64_t script_id = 0;
    std::string script_uri;
    bool is_native_module = false;
    bool enabled = true;
    bool vm_initialized = false;
    std::vector<SaveScriptVmVar> vm_vars;
    std::vector<float> vm_registers;
    std::vector<uint8_t> native_state;

    bool operator==(const SaveScriptState&) const = default;
};

struct SaveBlackboardEntry {
    std::string key;
    uint8_t value_type = 0; // 0=None, 1=Bool, 2=Int, 3=Float, 4=Vec3, 5=EntityId, 6=String
    bool bool_val = false;
    int32_t int_val = 0;
    float float_val = 0.0f;
    Float3 vec3_val{0.0f, 0.0f, 0.0f};
    EntityId entity_val{};
    std::string string_val;
    bool dirty = false;

    bool operator==(const SaveBlackboardEntry&) const = default;
};

struct SaveBtNodeMemory {
    uint32_t node_id = 0;
    uint32_t active_child = 0;
    uint32_t repeat_done = 0;
    float elapsed_sec = 0.0f;
    float cooldown_remaining = 0.0f;
    uint8_t last_status = 0;
    bool started = false;

    constexpr bool operator==(const SaveBtNodeMemory&) const = default;
};

struct SavePerceivedStimulus {
    EntityId target_id{};
    Float3 last_known_pos{0.0f, 0.0f, 0.0f};
    uint8_t kind = 0; // 0=Sight, 1=Hearing
    float strength = 0.0f;
    float threat_multiplier = 1.0f;
    float threat_score = 0.0f;
    float age_sec = 0.0f;
    bool currently_sensed = false;

    constexpr bool operator==(const SavePerceivedStimulus&) const = default;
};

struct SaveAiAgentState {
    uint64_t bt_asset_id = 0;
    float sight_range = 16.0f;
    float fov_deg = 110.0f;
    float eye_height = 1.4f;
    float hearing_range = 18.0f;
    float hearing_threshold = 0.2f;
    float memory_duration_sec = 6.0f;
    uint32_t los_collision_mask = 1u;
    uint32_t team_id = 1u;
    Float3 patrol_a{0.0f, 0.0f, 0.0f};
    Float3 patrol_b{0.0f, 0.0f, 0.0f};
    bool has_patrol = false;
    bool enabled = true;
    std::vector<SaveBlackboardEntry> blackboard;
    std::vector<SaveBtNodeMemory> bt_memory;
    std::vector<SavePerceivedStimulus> memories;

    bool operator==(const SaveAiAgentState&) const = default;
};

struct SaveClothBonePin {
    uint32_t vertex_index = 0u;
    uint32_t bone_index = 0u;
    Float3 local_offset{0.0f, 0.0f, 0.0f};

    bool operator==(const SaveClothBonePin&) const = default;
};

struct SaveClothState {
    uint32_t cols = 12u;
    uint32_t rows = 16u;
    float width = 1.2f;
    float height = 1.8f;
    float bottom_width = 1.2f;
    uint8_t pin_mode = 0u;
    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
    uint32_t torn_edge_count = 0u;
    uint32_t torn_triangle_count = 0u;
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> velocities;
    std::vector<float> inv_masses;
    std::vector<uint8_t> stretch_active;
    std::vector<uint8_t> bend_active;
    std::vector<uint8_t> tri_torn;
    std::vector<SaveClothBonePin> bone_pins;

    bool operator==(const SaveClothState&) const = default;
};

struct SaveHairState {
    uint32_t guide_strand_count = 48u;
    uint32_t points_per_strand = 10u;
    uint32_t child_strands_per_guide = 4u;
    uint32_t spline_subdivisions = 2u;
    float strand_length = 0.58f;
    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> prev_frame_positions;
    std::vector<Float3> velocities;

    bool operator==(const SaveHairState&) const = default;
};

struct SavePhysicsContactPoint {
    Float3 position{0.0f, 0.0f, 0.0f};
    uint32_t feature_id = 0;
    float normal_impulse = 0.0f;
    float tangent_impulse_0 = 0.0f;
    float tangent_impulse_1 = 0.0f;

    constexpr bool operator==(const SavePhysicsContactPoint&) const = default;
};

struct SavePhysicsManifold {
    EntityId entity_a{};
    EntityId entity_b{};
    Float3 normal{0.0f, 1.0f, 0.0f};
    Float3 t1{1.0f, 0.0f, 0.0f};
    Float3 t2{0.0f, 0.0f, 1.0f};
    uint32_t point_count = 0;
    std::array<SavePhysicsContactPoint, 4> points{};

    constexpr bool operator==(const SavePhysicsManifold&) const = default;
};

struct SaveEntitySnapshot {
    EntityId id{};
    std::string name;
    EntityId parent_id{};
    bool spawned_dynamically = false;
    bool has_mesh_renderer = false;
    uint64_t mesh_asset_id = 0;
    bool visible = true;
    bool cast_shadows = true;
    std::optional<SaveTransformState> transform;
    std::optional<SaveRigidBodyState> rigid_body;
    std::optional<SaveColliderState> collider;
    std::optional<SaveCharacterControllerState> character_controller;
    std::optional<SaveSkinnedState> skinned_mesh;
    std::optional<SaveAudioState> audio_source;
    std::optional<SaveParticleEmitterState> particle_emitter;
    std::optional<SaveNavAgentState> nav_agent;
    std::optional<SaveScriptState> script;
    std::optional<SaveAiAgentState> ai_agent;
    std::optional<SaveClothState> cloth;
    std::optional<SaveHairState> hair;

    bool operator==(const SaveEntitySnapshot&) const = default;
};

struct SaveSequenceCameraBackup {
    std::string name;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool primary = false;

    bool operator==(const SaveSequenceCameraBackup&) const = default;
};

struct SaveSequenceState {
    std::string sequence_uri;
    std::string sequence_name;
    float time_sec = 0.0f;
    float playback_rate = 1.0f;
    bool playing = false;
    bool paused = false;
    bool loop = false;
    bool start_cues_fired = false;
    bool camera_overridden = false;
    bool camera_restored = false;
    uint32_t cues_fired_total = 0u;
    std::vector<SaveSequenceCameraBackup> camera_backups;

    bool operator==(const SaveSequenceState&) const = default;
};

struct SaveWorldMeta {
    std::string scene_uri;
    uint32_t scene_schema_version = kCurrentSceneSchemaVersion;
    double sim_time = 0.0;
    uint64_t fixed_tick = 0;
    double fixed_dt = 1.0 / 60.0;
    float time_scale = 1.0f;
    double clock_accumulator = 0.0;
    uint64_t render_frame = 0;
    bool paused = false;
    uint64_t rng_seed = 0;
    Float3 gravity{0.0f, -9.81f, 0.0f};
    bool has_streaming_source = false;
    Float3 streaming_source_pos{0.0f, 0.0f, 0.0f};
    std::vector<GridCoord> loaded_stream_cells;
    std::optional<SaveSequenceState> active_sequence;

    bool operator==(const SaveWorldMeta&) const = default;
};

struct SaveGameData {
    SaveHeader header{};
    SaveWorldMeta meta{};
    SaveCustomBag custom_bag{};
    std::vector<SaveEntitySnapshot> entities;
    std::vector<EntityId> despawned_entities;
    std::vector<SavePhysicsManifold> physics_manifolds;

    bool operator==(const SaveGameData&) const = default;
};

using SaveMigratorFn = std::function<Status(SaveGameData&)>;

struct SaveMigrationReport {
    uint32_t from_version = kCurrentSaveVersion;
    uint32_t to_version = kCurrentSaveVersion;
    uint32_t steps_applied = 0;
    bool migrated = false;
};

// Sequential save-schema up-migration registry (e.g. v1 -> v2 -> v3).
// Rejects version == 0 with ParseError and version > target_version() with Unsupported.
class SaveMigrationRegistry {
public:
    explicit SaveMigrationRegistry(uint32_t target_version = kCurrentSaveVersion) noexcept
        : target_version_(target_version) {}

    [[nodiscard]] Status register_migrator(uint32_t from_ver, uint32_t to_ver, SaveMigratorFn fn);
    void set_target_version(uint32_t version) noexcept { target_version_ = version; }
    [[nodiscard]] uint32_t target_version() const noexcept { return target_version_; }

    [[nodiscard]] Result<SaveMigrationReport> migrate(SaveGameData& data) const;

    void clear() noexcept {
        migrators_.clear();
        target_version_ = kCurrentSaveVersion;
    }

private:
    struct Entry {
        uint32_t to_version = 0;
        SaveMigratorFn fn;
    };

    uint32_t target_version_ = kCurrentSaveVersion;
    std::map<uint32_t, Entry> migrators_;
};

struct SaveCaptureContext {
    std::string scene_uri;
    uint32_t scene_schema_version = kCurrentSceneSchemaVersion;
    uint64_t scene_hash = 0;
    double sim_time = 0.0;
    uint64_t fixed_tick = 0;
    double fixed_dt = 1.0 / 60.0;
    float time_scale = 1.0f;
    double clock_accumulator = 0.0;
    uint64_t render_frame = 0;
    bool paused = false;
    uint64_t rng_seed = 0;
    Float3 gravity{0.0f, -9.81f, 0.0f};
    uint64_t timestamp_unix = 0; // 0 => auto-populated from system_clock UTC seconds
    bool has_streaming_source = false;
    Float3 streaming_source_pos{0.0f, 0.0f, 0.0f};
    std::vector<GridCoord> loaded_stream_cells;
    std::optional<SaveSequenceState> active_sequence;
    const std::vector<EntityId>* base_scene_entity_ids = nullptr;
    SaveCustomBag custom_bag{};
};

struct SaveCaptureHooks {
    // Optional: query live physics body pose, velocity, sleeping state, and sleep timer.
    std::function<bool(ecs::Entity,
                       Float3& out_pos,
                       Quat& out_rot,
                       Float3& out_lin_vel,
                       Float3& out_ang_vel,
                       bool& out_sleeping,
                       float& out_sleep_timer)> query_physics_body;

    // Optional: capture ScriptSystem VM variables/registers or native .so state buffer.
    std::function<Status(ecs::Entity,
                         const ecs::ScriptComponent&,
                         SaveScriptState& out_state)> capture_script_state;

    // Optional: capture AnimationSystem layer weights/times/blendspace phases.
    std::function<void(ecs::Entity, SaveSkinnedState& io_state)> capture_animation_state;

    // Optional: capture AiSystem Blackboard, BT memory, and perception memories.
    std::function<void(ecs::Entity, SaveAiAgentState& io_state)> capture_ai_state;

    // Optional: capture deterministic ClothSim / HairSim particle state.
    std::function<void(ecs::Entity, SaveClothState& io_state)> capture_cloth_state;
    std::function<void(ecs::Entity, SaveHairState& io_state)> capture_hair_state;

    // Optional: capture physics solver warm-start contact cache mapped to persistent EntityId pairs.
    std::function<void(std::vector<SavePhysicsManifold>& out_manifolds)> capture_physics_manifolds;
};

struct SaveRestoreHooks {
    // Optional: invoked immediately before an entity is destroyed during restore.
    std::function<void(ecs::Entity)> on_entity_despawning;

    // Optional: invoked immediately before stale post-save components absent from `target_snapshot`
    // are removed from a surviving entity (so subsystems can release bodies/voices/scripts/anim).
    std::function<void(ecs::Entity, const SaveEntitySnapshot& target_snapshot)> on_cleaning_stale_components;

    // Optional: sync restored rigid body pose, velocity, sleeping state, and sleep timer into PhysicsWorld.
    std::function<void(ecs::Entity,
                       const SaveTransformState*,
                       const SaveRigidBodyState&)> apply_physics_body;

    // Optional: restore ScriptSystem VM variables/registers or native .so state buffer.
    std::function<Status(ecs::Entity, const SaveScriptState&)> restore_script_state;

    // Optional: restore AnimationSystem layer weights/times/blendspace phases.
    std::function<Status(ecs::Entity, const SaveSkinnedState&)> restore_animation_state;

    // Optional: sync AudioSystem voice state after restoring AudioSourceComponent.
    std::function<Status(ecs::Entity, const SaveAudioState&)> restore_audio_state;

    // Optional: restore AiSystem Blackboard, BT memory, and perception memories (called after all entities exist).
    std::function<Status(ecs::Entity, const SaveAiAgentState&)> restore_ai_state;

    // Optional: restore deterministic ClothSim / HairSim particle state.
    std::function<Status(ecs::Entity, const SaveClothState&)> restore_cloth_state;
    std::function<Status(ecs::Entity, const SaveHairState&)> restore_hair_state;

    // Optional: restore physics solver warm-start contact manifolds after all bodies are synced.
    std::function<Status(std::span<const SavePhysicsManifold>)> restore_physics_manifolds;
};

struct SaveRestoreResult {
    uint32_t entities_restored = 0;
    uint32_t entities_spawned = 0;
    uint32_t entities_despawned = 0;
};

struct SaveWriteResult {
    size_t bytes_written = 0;
    SaveHeader header{};
    bool rotated_backup = false;
};

struct SaveFallbackLoadResult {
    SaveGameData data{};
    bool used_backup = false;
    std::string primary_error;
};

// Strict structural, numeric (NaN/Inf), quaternion, bounds, and EntityId uniqueness validator.
[[nodiscard]] Status validate_save_data(const SaveGameData& data);

// Computes 64-bit FNV-1a integrity checksum over header metadata (excluding checksum field) + payload bytes.
[[nodiscard]] uint64_t compute_save_checksum(const SaveHeader& header,
                                             std::span<const uint8_t> payload) noexcept;

// Deterministic ECS world snapshot & restoration keyed by persistent EntityId.
[[nodiscard]] Result<SaveGameData> capture_save_state(const ecs::World& world,
                                                      const SaveCaptureContext& ctx,
                                                      const SaveCaptureHooks& hooks = {});

[[nodiscard]] Result<SaveRestoreResult> restore_save_state(const SaveGameData& save,
                                                           ecs::World& world,
                                                           EntityMap* entity_map = nullptr,
                                                           const SaveRestoreHooks& hooks = {});

// In-memory compact binary `.stsave` codec.
[[nodiscard]] Result<std::vector<uint8_t>> serialize_save_binary(const SaveGameData& data,
                                                                 SaveHeader* out_final_header = nullptr);
[[nodiscard]] Result<SaveGameData> deserialize_save_binary(std::span<const uint8_t> bytes,
                                                           const SaveMigrationRegistry* migrators = nullptr);

// In-memory human-inspectable JSON `.stsave.json` codec (exact same SaveGameData schema, lossless roundtrip).
[[nodiscard]] Result<std::string> serialize_save_json(const SaveGameData& data,
                                                      int indent = 2,
                                                      SaveHeader* out_final_header = nullptr);
[[nodiscard]] Result<SaveGameData> deserialize_save_json(std::string_view json_text,
                                                         const SaveMigrationRegistry* migrators = nullptr);

// Backup path helper (`slot.stsave` -> `slot.stsave.bak`).
[[nodiscard]] std::filesystem::path save_backup_path(const std::filesystem::path& primary_path);

// Atomic file persistence via `core::os_atomic_replace_file` with automatic `.bak` backup rotation.
[[nodiscard]] Result<SaveWriteResult> write_save_file(const std::filesystem::path& path,
                                                      const SaveGameData& data,
                                                      SaveFormat format = SaveFormat::Binary,
                                                      bool rotate_backup = true);

[[nodiscard]] Result<SaveGameData> load_save_file(const std::filesystem::path& path,
                                                  const SaveMigrationRegistry* migrators = nullptr,
                                                  std::optional<SaveFormat> format_hint = std::nullopt);

// Loads primary save slot; if primary is missing or corrupt, automatically falls back to `.bak`.
[[nodiscard]] Result<SaveFallbackLoadResult> load_save_file_with_fallback(
    const std::filesystem::path& path,
    const SaveMigrationRegistry* migrators = nullptr,
    std::optional<SaveFormat> format_hint = std::nullopt);

} // namespace stratum::scene
