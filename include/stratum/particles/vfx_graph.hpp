#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/particle_types.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::particles {

static constexpr uint32_t kVfxSchemaVersion = 1u;
static constexpr size_t kMaxVfxJsonBytes = 4u * 1024u * 1024u;
static constexpr uint32_t kMaxVfxJsonDepth = 32u;
static constexpr uint32_t kMaxVfxStages = 32u;
static constexpr uint32_t kMaxVfxParticlesPerStage = kMaxParticlesPerEmitter;
static constexpr uint32_t kMaxVfxTotalParticles = 32768u;
static constexpr uint32_t kMaxVfxBurstsPerStage = 32u;
static constexpr uint32_t kMaxVfxSubEmittersPerStage = 8u;
static constexpr uint32_t kMaxVfxSubDepth = 4u;
static constexpr size_t kMaxVfxUriBytes = 512u;
static constexpr uint32_t kMaxVfxSimTicksPerCall = 10000u;

enum class VfxRenderMode : uint8_t {
    SoftBillboard = 0,
    Ribbon = 1,
    Mesh = 2
};

enum class VfxEmitterShape : uint8_t {
    Point = 0,
    Sphere = 1,
    Cone = 2,
    Box = 3,
    Ring = 4
};

enum class VfxSubEmitterTrigger : uint8_t {
    OnCollision = 0,
    OnDeath = 1,
    OnBirth = 2
};

struct VfxBurstEvent {
    float time_sec = 0.0f;
    uint32_t count = 8u;

    constexpr bool operator==(const VfxBurstEvent&) const = default;
};

struct VfxForceField {
    float gravity_scale = 0.0f;
    float drag = 0.2f;
    Float3 wind{0.0f, 0.0f, 0.0f};
    float curl_strength = 0.0f;
    float curl_frequency = 0.8f;
    float curl_speed = 0.5f;
    uint32_t curl_octaves = 1u;
    float vortex_strength = 0.0f;
    Float3 vortex_axis{0.0f, 1.0f, 0.0f};
    Float3 vortex_center{0.0f, 0.0f, 0.0f};
    float attractor_strength = 0.0f;
    Float3 attractor_pos{0.0f, 0.0f, 0.0f};
    float attractor_radius = 4.0f;

    constexpr bool operator==(const VfxForceField&) const = default;
};

struct VfxCollisionConfig {
    bool enabled = false;
    bool collide_ground_plane = true;
    float ground_plane_y = 0.0f;
    bool collide_physics_world = true;
    float bounce_restitution = 0.45f;
    float friction = 0.2f;
    bool kill_on_collision = false;
    float particle_radius = 0.06f;

    constexpr bool operator==(const VfxCollisionConfig&) const = default;
};

struct VfxSubEmitterLink {
    VfxSubEmitterTrigger trigger = VfxSubEmitterTrigger::OnCollision;
    std::string target_stage;
    uint32_t emit_count = 4u;
    float inherit_velocity = 0.25f;
    float speed_scale = 1.0f;

    bool operator==(const VfxSubEmitterLink&) const = default;
};

struct VfxRibbonConfig {
    uint32_t max_points = 32u;
    float lifetime_sec = 0.65f;
    float min_vertex_distance = 0.05f;
    float width_start = 0.24f;
    float width_end = 0.02f;
    float uv_scroll_speed = 1.25f;

    constexpr bool operator==(const VfxRibbonConfig&) const = default;
};

struct VfxMeshConfig {
    std::string mesh_uri;
    Float3 spin_min{-2.0f, -3.0f, -1.5f};
    Float3 spin_max{2.0f, 3.0f, 1.5f};
    float scale_min = 0.12f;
    float scale_max = 0.28f;
    Float4 tint{0.85f, 0.92f, 1.0f, 1.0f};

    bool operator==(const VfxMeshConfig&) const = default;
};

struct VfxEmitterStage {
    std::string name;
    bool enabled = true;
    uint32_t seed_offset = 0u;
    VfxRenderMode render_mode = VfxRenderMode::SoftBillboard;
    VfxEmitterShape shape = VfxEmitterShape::Point;
    ParticleSpace space = ParticleSpace::World;
    ParticleBlendMode blend_mode = ParticleBlendMode::Additive;
    uint32_t max_particles = 128u;
    float spawn_rate = 16.0f;
    std::vector<VfxBurstEvent> bursts;
    float lifetime_min = 0.6f;
    float lifetime_max = 1.4f;
    float speed_min = 1.0f;
    float speed_max = 2.5f;
    float spread_deg = 18.0f;
    float cone_angle_deg = 25.0f;
    float shape_radius = 0.35f;
    Float3 box_extents{0.5f, 0.5f, 0.5f};
    Float3 emit_direction{0.0f, 1.0f, 0.0f};
    float angular_vel_min = -1.5f;
    float angular_vel_max = 1.5f;
    float soft_fade_dist = 0.45f;
    ColorCurve color_over_life{};
    SizeCurve size_over_life{};
    float alpha_fade_in = 0.1f;
    float alpha_fade_out = 0.25f;
    VfxForceField force_field{};
    VfxCollisionConfig collision{};
    std::vector<VfxSubEmitterLink> sub_emitters;
    VfxRibbonConfig ribbon{};
    VfxMeshConfig mesh{};
    std::string texture_uri;
};

struct VfxAsset {
    uint32_t schema_version = kVfxSchemaVersion;
    std::string name = "UntitledVfx";
    uint32_t seed = 1337u;
    bool looping = true;
    uint32_t max_total_particles = 4096u;
    uint32_t max_sub_emitter_depth = 3u;
    std::vector<VfxEmitterStage> stages;
};

struct VfxStageOverride {
    std::optional<float> spawn_rate_scale;
    std::optional<float> curl_strength;
    std::optional<float> soft_fade_dist;
    std::optional<bool> sub_emitters_enabled;
};

struct VfxCollisionHit {
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float fraction = 1.0f;
};

struct VfxCollisionQuery {
    void* user_data = nullptr;
    bool (*sweep)(void* user_data,
                  Vec3 start,
                  Vec3 end,
                  float radius,
                  VfxCollisionHit& out_hit) noexcept = nullptr;
};

// Shared 48-byte GPU instanced mesh particle record matching shaders/particle_mesh.vert.
struct alignas(16) GpuMeshParticleInstance {
    Float4 pos_scale{0.0f, 0.0f, 0.0f, 1.0f};
    Float4 rot_quat{0.0f, 0.0f, 0.0f, 1.0f};
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(GpuMeshParticleInstance) == 48);
static_assert(std::is_trivially_copyable_v<GpuMeshParticleInstance>);

struct VfxMeshParticleInstance {
    GpuMeshParticleInstance gpu{};
    uint32_t stage_index = 0u;
    uint64_t mesh_asset_id = 0u;
};

struct VfxMeshParticleState {
    Quat rotation{Quat::identity()};
    Vec3 angular_vel{0.0f, 0.0f, 0.0f};
    float scale = 0.2f;
};

struct VfxPendingBurst {
    uint32_t count = 0u;
    uint32_t depth = 0u;
    bool has_override_pos = false;
    Vec3 override_pos{0.0f, 0.0f, 0.0f};
    bool has_inherited_vel = false;
    Vec3 inherited_vel{0.0f, 0.0f, 0.0f};
    float speed_scale = 1.0f;
};

struct VfxStageRuntime {
    VfxEmitterStage stage{};
    VfxStageOverride live_override{};
    uint32_t ring_cursor = 0u;
    uint32_t tick_index = 0u;
    float elapsed_sec = 0.0f;
    float spawn_accum = 0.0f;
    float uv_scroll_offset = 0.0f;
    uint64_t total_spawned = 0u;
    uint64_t collision_count = 0u;
    uint64_t sub_emit_count = 0u;
    uint32_t alive_count = 0u;
    uint32_t fired_burst_mask = 0u;
    uint32_t texture_bindless_id = 0u;
    uint64_t mesh_asset_id = 0u;
    ParticleVec<GpuParticle> particles;
    ParticleVec<uint32_t> particle_depths;
    ParticleVec<VfxMeshParticleState> mesh_states;
    ParticleVec<VfxPendingBurst> pending_bursts;
    RibbonTrail ribbon;
};

struct VfxGraphStats {
    uint32_t stage_count = 0u;
    uint32_t total_alive = 0u;
    uint32_t billboard_alive = 0u;
    uint32_t mesh_alive = 0u;
    uint32_t active_ribbons = 0u;
    uint32_t ribbon_verts = 0u;
    uint64_t total_spawned = 0u;
    uint64_t collision_events = 0u;
    uint64_t sub_emitter_events = 0u;
    uint32_t reload_generation = 0u;
    uint32_t failed_reload_count = 0u;
};

// Enum string conversions
[[nodiscard]] std::string_view vfx_render_mode_to_string(VfxRenderMode mode) noexcept;
[[nodiscard]] Result<VfxRenderMode> parse_vfx_render_mode(std::string_view sv);
[[nodiscard]] std::string_view vfx_shape_to_string(VfxEmitterShape shape) noexcept;
[[nodiscard]] Result<VfxEmitterShape> parse_vfx_shape(std::string_view sv);
[[nodiscard]] std::string_view vfx_sub_trigger_to_string(VfxSubEmitterTrigger trigger) noexcept;
[[nodiscard]] Result<VfxSubEmitterTrigger> parse_vfx_sub_trigger(std::string_view sv);

// Strict validation (including iterative 3-color cycle detection & max sub-emitter chain depth)
[[nodiscard]] Status validate_vfx_asset(const VfxAsset& asset);

// Strict RFC-8259 JSON codec (rejects unknown/duplicate keys, UBSan overflows, NaN/Inf, OOM caps, cycles)
[[nodiscard]] Result<VfxAsset> parse_stvfx_json(std::string_view json_text);
[[nodiscard]] std::string serialize_stvfx_json(const VfxAsset& asset, bool pretty = true);
[[nodiscard]] Result<VfxAsset> load_stvfx_file(const std::filesystem::path& path);
[[nodiscard]] Status save_stvfx_atomic(const std::filesystem::path& path, const VfxAsset& asset);

// Collect unique sorted texture_uri & mesh_uri references for Rank 10 dependency tracking
[[nodiscard]] std::vector<std::string> collect_vfx_asset_dependencies(const VfxAsset& asset);

// Deterministic divergence-free 3D curl noise field (symmetric central finite differences of smooth potential)
[[nodiscard]] Vec3 evaluate_curl_noise_3d(Vec3 pos,
                                          float time_sec,
                                          float frequency = 1.0f,
                                          uint32_t octaves = 1u) noexcept;

// Pure-CPU multi-stage VFX simulation graph instance (zero GPU dependencies, MemoryTag::Particles).
class VfxGraphInstance {
public:
    VfxGraphInstance() = default;
    ~VfxGraphInstance() { clear(); }

    VfxGraphInstance(const VfxGraphInstance&) = delete;
    VfxGraphInstance& operator=(const VfxGraphInstance&) = delete;
    VfxGraphInstance(VfxGraphInstance&&) noexcept = default;
    VfxGraphInstance& operator=(VfxGraphInstance&&) noexcept = default;

    [[nodiscard]] Status init(VfxAsset asset);
    void clear() noexcept;

    void set_origin(Vec3 world_pos, Quat world_rot = Quat::identity()) noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;

    void step(float dt,
              Vec3 world_gravity = Vec3(0.0f, -9.81f, 0.0f),
              const VfxCollisionQuery* collision_query = nullptr);

    bool trigger_burst(std::string_view stage_name,
                       uint32_t count,
                       std::optional<Vec3> override_world_pos = std::nullopt);

    [[nodiscard]] Status set_stage_override(std::string_view stage_name, const VfxStageOverride& ov);
    void clear_stage_override(std::string_view stage_name) noexcept;

    // Atomic live hot-reload: preserves running state on ANY parse/validation/cycle error.
    [[nodiscard]] Status reload_asset(VfxAsset next_asset, std::string* out_error = nullptr);
    [[nodiscard]] Status reload_from_json(std::string_view json_text, std::string* out_error = nullptr);
    [[nodiscard]] Status reload_from_file(const std::filesystem::path& path, std::string* out_error = nullptr);

    void build_render_data(Vec3 camera_pos,
                           ParticleRenderData& out_particles,
                           ParticleVec<VfxMeshParticleInstance>& out_meshes,
                           bool clear_outputs = true) const;

    [[nodiscard]] const VfxAsset& asset() const noexcept { return asset_; }
    [[nodiscard]] const ParticleVec<VfxStageRuntime>& stages() const noexcept { return stages_; }
    [[nodiscard]] const VfxStageRuntime* find_stage(std::string_view name) const noexcept;
    [[nodiscard]] VfxGraphStats stats() const noexcept;
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] Vec3 origin_pos() const noexcept { return origin_pos_; }
    [[nodiscard]] Quat origin_rot() const noexcept { return origin_rot_; }
    [[nodiscard]] float elapsed_sec() const noexcept { return elapsed_sec_; }
    [[nodiscard]] uint32_t reload_generation() const noexcept { return reload_generation_; }
    [[nodiscard]] uint32_t failed_reload_count() const noexcept { return failed_reload_count_; }
    [[nodiscard]] const std::string& last_reload_error() const noexcept { return last_reload_error_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

    struct Snapshot {
        VfxAsset asset{};
        ParticleVec<VfxStageRuntime> stages;
        Vec3 origin_pos{0.0f, 0.0f, 0.0f};
        Quat origin_rot{Quat::identity()};
        float elapsed_sec = 0.0f;
        uint32_t reload_generation = 0u;
        uint32_t failed_reload_count = 0u;
        std::string last_reload_error;
        bool initialized = false;
    };
    [[nodiscard]] Snapshot capture_snapshot() const;
    void restore_snapshot(const Snapshot& snap);

private:
    void spawn_particle_in_stage(size_t stage_idx,
                                 uint32_t slot,
                                 uint32_t depth,
                                 std::optional<Vec3> override_world_pos,
                                 std::optional<Vec3> inherited_vel,
                                 float speed_scale,
                                 std::vector<std::pair<size_t, VfxPendingBurst>>& out_sub_bursts);
    void queue_sub_emitters(size_t src_stage_idx,
                            VfxSubEmitterTrigger trigger,
                            uint32_t parent_depth,
                            Vec3 world_pos,
                            Vec3 parent_vel,
                            std::vector<std::pair<size_t, VfxPendingBurst>>& out_sub_bursts);
    [[nodiscard]] uint32_t current_total_alive() const noexcept;
    [[nodiscard]] float effective_soft_fade_dist(const VfxStageRuntime& rt) const noexcept;
    [[nodiscard]] float effective_curl_strength(const VfxStageRuntime& rt) const noexcept;
    [[nodiscard]] float effective_spawn_rate(const VfxStageRuntime& rt) const noexcept;
    [[nodiscard]] bool effective_sub_emitters_enabled(const VfxStageRuntime& rt) const noexcept;

    VfxAsset asset_{};
    ParticleVec<VfxStageRuntime> stages_;
    Vec3 origin_pos_{0.0f, 0.0f, 0.0f};
    Quat origin_rot_{Quat::identity()};
    float elapsed_sec_ = 0.0f;
    uint32_t reload_generation_ = 0u;
    uint32_t failed_reload_count_ = 0u;
    std::string last_reload_error_;
    bool initialized_ = false;
};

} // namespace stratum::particles
