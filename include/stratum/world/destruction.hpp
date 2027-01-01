#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/terrain/foliage.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace stratum::world {

inline constexpr uint32_t kMinFractureChunks = 2u;
inline constexpr uint32_t kMaxFractureChunks = 256u;
inline constexpr uint32_t kMaxDestructibleEntities = 4096u;
inline constexpr uint32_t kMaxDebrisPoolSize = 4096u;
inline constexpr uint32_t kDefaultMaxActiveDebris = 96u;
inline constexpr float kDefaultDebrisLifetimeSec = 8.0f;
inline constexpr uint32_t kMaxFoliageBendStamps = terrain::kMaxFoliageBendStamps;
inline constexpr uint32_t kMaxSurfaceRipples = 128u;
inline constexpr uint32_t kMaxDestructionEventQueue = 4096u;
inline constexpr uint32_t kMaxDestructionWireEvents = 256u;
inline constexpr size_t kDestructionEventWireBytes = 85u;

// --- Deterministic 3D Voronoi / Cell Fracture Pattern ---

struct FractureChunkDesc {
    uint32_t chunk_index = 0u;
    Float3 local_centroid{0.0f, 0.0f, 0.0f};
    Float3 half_extents{0.25f, 0.25f, 0.25f};
    float mass_fraction = 0.0f;          // Strictly > 0; sum across chunks == 1.0
    bool is_grounded_support = false;    // Grounded/base support anchor for BFS stress collapse
    std::vector<uint32_t> neighbors;     // Sorted unique adjacent chunk indices (symmetric graph)

    bool operator==(const FractureChunkDesc&) const = default;
};

struct FracturePattern {
    Float3 half_extents{0.5f, 0.5f, 0.5f};
    uint64_t seed = 0ULL;
    bool anchor_bottom = true;
    std::vector<FractureChunkDesc> chunks;

    [[nodiscard]] bool is_valid() const noexcept;
    [[nodiscard]] uint32_t grounded_chunk_count() const noexcept;

    bool operator==(const FracturePattern&) const = default;
};

// Deterministically partitions a rigid box of `half_extents` into `chunk_count` bounded 3D Voronoi
// cells with volume-proportional mass fractions summing strictly to 1.0, symmetric 6-connected
// face-adjacency graph, and grounded base support flags when `anchor_bottom == true`.
[[nodiscard]] Result<FracturePattern> generate_voronoi_fracture_pattern(
    Float3 half_extents,
    uint32_t chunk_count,
    uint64_t seed,
    bool anchor_bottom = true);

// --- Structured Destruction Events (SFX, VFX bursts, and Network Replication) ---

enum class DestructionEventKind : uint8_t {
    ChunkDamaged = 0,
    ChunkFractured = 1,
    StructuralCollapse = 2,
    NavMeshBreached = 3,
    DebrisEvicted = 4
};

struct DestructionEvent {
    uint64_t event_id = 0ULL;
    uint64_t tick = 0ULL;
    DestructionEventKind kind = DestructionEventKind::ChunkFractured;
    ecs::Entity source_entity = ecs::Entity::null();
    scene::EntityId source_entity_id{};
    uint32_t net_id = 0u;
    uint32_t chunk_index = 0u;
    uint32_t chunks_detached = 0u;
    uint32_t material_tag = 0u;
    Float3 world_pos{0.0f, 0.0f, 0.0f};
    Float3 impulse{0.0f, 0.0f, 0.0f};
    float damage = 0.0f;
    float radius_m = 0.0f;
    uint32_t fracture_seed = 0u;

    bool operator==(const DestructionEvent&) const = default;
};

// --- Environmental Interaction (Foliage Bending & Water/Surface Ripples) ---

using FoliageBendInteract = terrain::FoliageBendInteract;

struct SurfaceRipple {
    Float3 origin{0.0f, 0.0f, 0.0f};
    float radius = 0.0f;       // Current wavefront radius (m), advances by speed * dt
    float max_radius = 10.0f;  // Maximum propagation radius (m)
    float speed = 3.2f;        // Wavefront speed (m/s)
    float wavelength = 1.1f;   // Spatial wavelength (m)
    float amplitude = 0.14f;   // Initial peak amplitude (m)
    float decay = 0.95f;       // Exponential temporal damping rate (1/s)
    float age_sec = 0.0f;
    uint32_t ripple_id = 0u;

    constexpr bool operator==(const SurfaceRipple&) const = default;
};

struct EnvironmentInteractionSnapshot {
    uint32_t max_foliage_bends = kMaxFoliageBendStamps;
    uint32_t max_surface_ripples = kMaxSurfaceRipples;
    uint32_t next_bend_id = 1u;
    uint32_t next_ripple_id = 1u;
    float water_surface_y = 0.0f;
    std::vector<FoliageBendInteract> foliage_bends;
    std::vector<SurfaceRipple> surface_ripples;

    bool operator==(const EnvironmentInteractionSnapshot&) const = default;
};

class EnvironmentInteractionSystem {
public:
    EnvironmentInteractionSystem() = default;
    ~EnvironmentInteractionSystem() = default;

    void clear() noexcept;

    void set_max_foliage_bends(uint32_t max_count) noexcept;
    [[nodiscard]] uint32_t max_foliage_bends() const noexcept { return max_foliage_bends_; }

    void set_max_surface_ripples(uint32_t max_count) noexcept;
    [[nodiscard]] uint32_t max_surface_ripples() const noexcept { return max_surface_ripples_; }

    void set_water_surface_y(float y) noexcept;
    [[nodiscard]] float water_surface_y() const noexcept { return water_surface_y_; }

    // Stamps a deterministic foliage bend / trampling impulse (evicting oldest if pool is full).
    [[nodiscard]] Result<uint32_t> stamp_foliage_bend(Float3 pos,
                                                      Float3 dir,
                                                      float radius,
                                                      float strength,
                                                      float decay_rate = 2.2f);

    // Emits an expanding damped surface/water ripple (evicting oldest if pool is full).
    [[nodiscard]] Result<uint32_t> emit_surface_ripple(Float3 origin,
                                                       float max_radius,
                                                       float speed,
                                                       float wavelength,
                                                       float amplitude,
                                                       float decay = 0.95f);

    // Advances spring-back foliage bending and expanding damped ripples over a fixed timestep.
    void step(float fixed_dt) noexcept;

    // Pure-CPU spatial queries (shared 1:1 with FoliageRenderer and dynamic water mesh builder).
    [[nodiscard]] Vec3 sample_foliage_bend(Vec3 world_pos) const noexcept;
    [[nodiscard]] float sample_ripple_height(Float2 world_xz) const noexcept;
    [[nodiscard]] Vec3 sample_ripple_normal(Float2 world_xz, float eps = 0.08f) const noexcept;

    // Generates a displaced & normal-perturbed water surface mesh centered at `center_world`
    // (vertices stored in local mesh space around `center_world` for zero-drift rendering).
    [[nodiscard]] Result<assets::MeshData> build_water_ripple_mesh(
        Float3 center_world,
        Float2 half_extents_xz,
        uint32_t segments_x = 16u,
        uint32_t segments_z = 16u) const;

    // Rank 16 LWC floating-origin rebase: shifts all active foliage bend stamps & ripple origins.
    void rebase_origin(Vec3 local_shift) noexcept;

    [[nodiscard]] std::span<const FoliageBendInteract> foliage_bends() const noexcept {
        return foliage_bends_;
    }
    [[nodiscard]] std::span<const SurfaceRipple> surface_ripples() const noexcept {
        return surface_ripples_;
    }
    [[nodiscard]] uint32_t active_foliage_bend_count() const noexcept {
        return static_cast<uint32_t>(foliage_bends_.size());
    }
    [[nodiscard]] uint32_t active_surface_ripple_count() const noexcept {
        return static_cast<uint32_t>(surface_ripples_.size());
    }
    [[nodiscard]] bool empty() const noexcept {
        return foliage_bends_.empty() && surface_ripples_.empty();
    }

    [[nodiscard]] uint64_t compute_state_hash() const noexcept;
    [[nodiscard]] EnvironmentInteractionSnapshot capture_snapshot() const;
    [[nodiscard]] Status restore_snapshot(const EnvironmentInteractionSnapshot& snap);

private:
    uint32_t max_foliage_bends_ = kMaxFoliageBendStamps;
    uint32_t max_surface_ripples_ = kMaxSurfaceRipples;
    uint32_t next_bend_id_ = 1u;
    uint32_t next_ripple_id_ = 1u;
    float water_surface_y_ = 0.0f;
    std::vector<FoliageBendInteract> foliage_bends_;
    std::vector<SurfaceRipple> surface_ripples_;
};

// --- Structural Support & Stress Collapse Destruction System ---

struct DestructibleDesc {
    float max_health = 100.0f;
    float fracture_threshold = 35.0f;
    float blast_impulse_scale = 1.0f;
    float total_mass = 80.0f;
    float breach_fraction = 0.25f;
    uint32_t material_tag = 0u;
    uint32_t net_id = 0u;
    uint64_t debris_mesh_asset_id = 0ULL; // the object's own if zero; a plain cube if no longer loaded, see retain_mesh()
    Float4 debris_color{0.78f, 0.44f, 0.20f, 1.0f};
    float debris_metallic = 0.30f;
    float debris_roughness = 0.50f;
    uint32_t debris_collision_layer = 16u;
    uint32_t debris_collision_mask = 1u | 16u;
    nav::NavObstacleHandle nav_obstacle_handle = nav::kInvalidNavObstacle;
    AABB nav_obstacle_bounds = AABB::empty();
    FracturePattern pattern{};
};

struct DestructibleStateView {
    ecs::Entity entity = ecs::Entity::null();
    scene::EntityId entity_id{};
    Float3 anchor_pos{0.0f, 0.0f, 0.0f};
    Quat anchor_rot{Quat::identity()};
    float health = 0.0f;
    float max_health = 0.0f;
    uint32_t total_chunks = 0u;
    uint32_t broken_chunks = 0u;
    uint32_t intact_chunks = 0u;
    uint32_t material_tag = 0u;
    uint32_t net_id = 0u;
    bool nav_breached = false;
    bool intact_mesh_hidden = false;
};

struct DebrisPieceInfo {
    uint64_t debris_id = 0ULL;
    ecs::Entity entity = ecs::Entity::null();
    physics::BodyHandle body_handle = physics::kInvalidBody;
    scene::EntityId entity_id{};
    scene::EntityId source_entity_id{};
    uint32_t chunk_index = 0u;
    float age_sec = 0.0f;
    float lifetime_sec = kDefaultDebrisLifetimeSec;
    Float3 half_extents{0.25f, 0.25f, 0.25f};
    uint32_t material_tag = 0u;
};

struct DestructionImpactResult {
    uint32_t chunks_damaged = 0u;
    uint32_t chunks_fractured_direct = 0u;
    uint32_t chunks_collapsed_unsupported = 0u;
    uint32_t debris_spawned = 0u;
    uint32_t debris_evicted = 0u;
    bool navmesh_breached_now = false;
    bool structure_fully_destroyed = false;
};

struct DestructionSystemSnapshot {
    struct DestructibleEntry {
        scene::EntityId source_entity_id{};
        Float3 anchor_pos{0.0f, 0.0f, 0.0f};
        Quat anchor_rot{Quat::identity()};
        float health = 100.0f;
        float max_health = 100.0f;
        float fracture_threshold = 35.0f;
        float blast_impulse_scale = 1.0f;
        float total_mass = 80.0f;
        float breach_fraction = 0.25f;
        uint32_t material_tag = 0u;
        uint32_t net_id = 0u;
        uint64_t debris_mesh_asset_id = 0ULL;
        Float4 debris_color{0.78f, 0.44f, 0.20f, 1.0f};
        float debris_metallic = 0.30f;
        float debris_roughness = 0.50f;
        uint32_t debris_collision_layer = 16u;
        uint32_t debris_collision_mask = 1u | 16u;
        uint32_t nav_obstacle_handle = nav::kInvalidNavObstacle;
        Float3 nav_bounds_min{0.0f, 0.0f, 0.0f};
        Float3 nav_bounds_max{0.0f, 0.0f, 0.0f};
        bool nav_breached = false;
        bool intact_mesh_hidden = false;
        Float3 pattern_half_extents{0.5f, 0.5f, 0.5f};
        uint64_t pattern_seed = 0ULL;
        bool pattern_anchor_bottom = true;
        uint32_t chunk_count = 0u;
        std::vector<float> chunk_health;
        std::vector<uint8_t> chunk_broken;
        std::vector<scene::EntityId> intact_chunk_entity_ids;

        bool operator==(const DestructibleEntry&) const = default;
    };

    struct DebrisEntry {
        uint64_t debris_id = 0ULL;
        scene::EntityId debris_entity_id{};
        scene::EntityId source_entity_id{};
        uint32_t chunk_index = 0u;
        float age_sec = 0.0f;
        float lifetime_sec = kDefaultDebrisLifetimeSec;
        Float3 half_extents{0.25f, 0.25f, 0.25f};
        uint32_t material_tag = 0u;

        bool operator==(const DebrisEntry&) const = default;
    };

    uint32_t max_active_debris = kDefaultMaxActiveDebris;
    float debris_lifetime_sec = kDefaultDebrisLifetimeSec;
    uint64_t next_event_id = 1ULL;
    uint64_t next_debris_id = 1ULL;
    std::vector<DestructibleEntry> destructibles;
    std::vector<DebrisEntry> debris_pool;

    bool operator==(const DestructionSystemSnapshot&) const = default;
};

class DestructionSystem {
public:
    using EventCallback = std::function<void(const DestructionEvent&)>;

    DestructionSystem() = default;
    ~DestructionSystem() = default;

    void clear(ecs::World* world = nullptr,
               physics::PhysicsWorld* physics = nullptr) noexcept;

    void set_max_active_debris(uint32_t max_debris) noexcept;
    [[nodiscard]] uint32_t max_active_debris() const noexcept { return max_active_debris_; }

    void set_debris_lifetime(float lifetime_sec) noexcept;
    [[nodiscard]] float debris_lifetime() const noexcept { return debris_lifetime_sec_; }

    void set_event_callback(EventCallback cb) noexcept { event_callback_ = std::move(cb); }

    [[nodiscard]] Status register_destructible(ecs::Entity entity,
                                               const DestructibleDesc& desc,
                                               const ecs::World& world);

    bool unregister_destructible(ecs::Entity entity,
                                 ecs::World* world = nullptr,
                                 physics::PhysicsWorld* physics = nullptr);

    [[nodiscard]] bool is_registered(ecs::Entity entity) const noexcept;
    [[nodiscard]] std::optional<DestructibleStateView> inspect(ecs::Entity entity) const noexcept;
    [[nodiscard]] ecs::Entity find_by_net_id(uint32_t net_id) const noexcept;

    // Applies localized impact damage at `hit_world_pos`, fractures chunks crossing threshold,
    // runs deterministic BFS from `is_grounded_support` chunks to collapse unsupported upper chunks,
    // spawns pooled physics debris bodies + ECS mesh entities, updates/breaches NavMesh obstacles,
    // stamps environmental bends/ripples when `env != nullptr`, and emits DestructionEvents.
    [[nodiscard]] Result<DestructionImpactResult> apply_impact_damage(
        ecs::Entity entity,
        Vec3 hit_world_pos,
        float radius_m,
        float damage,
        float blast_impulse,
        ecs::World& world,
        physics::PhysicsWorld& physics,
        assets::AssetRegistry* assets = nullptr,
        nav::NavMesh* navmesh = nullptr,
        nav::NavObstacleManager* nav_obstacles = nullptr,
        EnvironmentInteractionSystem* env = nullptr,
        uint64_t current_tick = 0ULL);

    // Reproduces an authoritative server DestructionEvent deterministically on a client world.
    [[nodiscard]] Result<DestructionImpactResult> apply_replicated_event(
        const DestructionEvent& ev,
        ecs::World& world,
        physics::PhysicsWorld& physics,
        assets::AssetRegistry* assets = nullptr,
        nav::NavMesh* navmesh = nullptr,
        nav::NavObstacleManager* nav_obstacles = nullptr,
        EnvironmentInteractionSystem* env = nullptr);

    // Advances debris lifetime timers, deterministically evicts expired debris (destroying both
    // ECS entities and PhysicsWorld bodies), and stamps subtle moving-debris bends/water splashes.
    void step(float fixed_dt,
              ecs::World& world,
              physics::PhysicsWorld& physics,
              EnvironmentInteractionSystem* env = nullptr,
              uint64_t current_tick = 0ULL);

    // Rank 16 LWC floating-origin rebase: shifts anchors, obstacle bounds, and queued events.
    void rebase_origin(Vec3 local_shift) noexcept;

    // Event log (bounded ring-buffer)
    [[nodiscard]] std::span<const DestructionEvent> events() const noexcept { return events_; }
    void drain_events(std::vector<DestructionEvent>& out);
    void clear_events() noexcept { events_.clear(); }

    // Metrics
    [[nodiscard]] uint32_t destructible_count() const noexcept {
        return static_cast<uint32_t>(destructibles_.size());
    }
    [[nodiscard]] uint32_t active_debris_count() const noexcept {
        return static_cast<uint32_t>(debris_pool_.size());
    }
    [[nodiscard]] std::span<const DebrisPieceInfo> debris_pool() const noexcept {
        return debris_pool_;
    }
    [[nodiscard]] uint64_t total_chunks_fractured() const noexcept { return total_chunks_fractured_; }
    [[nodiscard]] uint64_t total_chunks_collapsed() const noexcept { return total_chunks_collapsed_; }
    [[nodiscard]] uint64_t total_debris_evicted() const noexcept { return total_debris_evicted_; }
    [[nodiscard]] uint64_t total_nav_breaches() const noexcept { return total_nav_breaches_; }
    [[nodiscard]] bool empty() const noexcept {
        return destructibles_.empty() && debris_pool_.empty();
    }

    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;
    [[nodiscard]] DestructionSystemSnapshot capture_snapshot(const ecs::World& world) const;
    [[nodiscard]] Status restore_snapshot(const DestructionSystemSnapshot& snap,
                                          ecs::World& world,
                                          physics::PhysicsWorld& physics,
                                          nav::NavMesh* navmesh = nullptr,
                                          nav::NavObstacleManager* nav_obstacles = nullptr);

private:
    struct DestructibleRecord {
        ecs::Entity entity = ecs::Entity::null();
        scene::EntityId entity_id{};
        Float3 anchor_pos{0.0f, 0.0f, 0.0f};
        Quat anchor_rot{Quat::identity()};
        DestructibleDesc desc{};
        float health = 100.0f;
        bool nav_breached = false;
        bool intact_mesh_hidden = false;
        std::vector<float> chunk_health;
        std::vector<uint8_t> chunk_broken;
        std::vector<ecs::Entity> intact_chunk_entities;
    };

    void emit_event(DestructionEvent ev);
    void evict_oldest_debris(ecs::World& world, physics::PhysicsWorld& physics, uint64_t current_tick);
    void destroy_debris_entry(const DebrisPieceInfo& dp, ecs::World& world, physics::PhysicsWorld& physics) noexcept;
    void sync_intact_chunk_proxies(DestructibleRecord& rec,
                                   ecs::World& world,
                                   assets::AssetRegistry* assets);
    [[nodiscard]] uint64_t resolve_debris_mesh_id(const DestructibleRecord& rec,
                                                  assets::AssetRegistry* assets) const;

    uint32_t max_active_debris_ = kDefaultMaxActiveDebris;
    float debris_lifetime_sec_ = kDefaultDebrisLifetimeSec;
    uint64_t next_event_id_ = 1ULL;
    uint64_t next_debris_id_ = 1ULL;
    uint64_t total_chunks_fractured_ = 0ULL;
    uint64_t total_chunks_collapsed_ = 0ULL;
    uint64_t total_debris_evicted_ = 0ULL;
    uint64_t total_nav_breaches_ = 0ULL;

    std::vector<DestructibleRecord> destructibles_;
    std::vector<DebrisPieceInfo> debris_pool_;
    std::vector<DestructionEvent> events_;
    EventCallback event_callback_{};
};

// --- Deterministic Network Wire Replication Codec ---
// Strict little-endian serialization rejecting NaN/Inf, out-of-range enums, negative/huge counts,
// and truncated buffers with ErrorCode::ParseError / ValidationError.

[[nodiscard]] Status write_destruction_event(network::SpanWriter& w,
                                             const DestructionEvent& ev) noexcept;
[[nodiscard]] Status read_destruction_event(network::ByteReader& r,
                                            DestructionEvent& out) noexcept;

[[nodiscard]] Status write_destruction_event_batch(
    network::SpanWriter& w,
    std::span<const DestructionEvent> events) noexcept;
[[nodiscard]] Status read_destruction_event_batch(
    network::ByteReader& r,
    std::vector<DestructionEvent>& out) noexcept;

} // namespace stratum::world
