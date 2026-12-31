#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/particles/particle_types.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace stratum::particles {

struct VfxAsset;
struct VfxCollisionQuery;
struct VfxMeshParticleInstance;
class VfxGraphInstance;

struct RibbonPoint {
    Vec3 position{0.0f, 0.0f, 0.0f};
    float age = 0.0f;
    float max_age = 0.65f;
};

class RibbonTrail {
public:
    RibbonTrail() = default;

    void clear() noexcept { points_.clear(); }
    void rebase_origin(Vec3 local_shift) noexcept;
    void step(Vec3 world_pos, float dt, const RibbonTrailConfig& cfg);
    void update_age_only(float dt);
    void record_point(Vec3 world_pos, const RibbonTrailConfig& cfg);

    void build_mesh(Vec3 camera_pos,
                    const RibbonTrailConfig& cfg,
                    ParticleVec<RibbonVertex>& out_verts,
                    ParticleVec<uint32_t>& out_indices) const;

    [[nodiscard]] uint32_t point_count() const noexcept {
        return static_cast<uint32_t>(points_.size());
    }
    [[nodiscard]] uint32_t vertex_count() const noexcept {
        return (points_.size() >= 2u) ? static_cast<uint32_t>(points_.size() * 2u) : 0u;
    }
    [[nodiscard]] const ParticleVec<RibbonPoint>& points() const noexcept { return points_; }
    void set_points(std::span<const RibbonPoint> pts) {
        points_.assign(pts.begin(), pts.end());
    }

private:
    ParticleVec<RibbonPoint> points_;
};

struct ParticleSystemStats {
    uint32_t emitter_count = 0u;
    uint32_t particles_alive = 0u;
    uint64_t total_spawned = 0u;
    uint64_t sub_emits = 0u;
    uint32_t active_ribbons = 0u;
    uint32_t ribbon_points = 0u;
    uint32_t ribbon_verts = 0u;
};

struct PendingBurst {
    uint32_t count = 0u;
    bool has_override_pos = false;
    Vec3 override_pos{0.0f, 0.0f, 0.0f};
};

struct EmitterRuntime {
    ecs::Entity entity = ecs::Entity::null();
    uint64_t pid_hi = 0ULL;
    uint64_t pid_lo = 0ULL;
    std::string entity_name;
    ParticleEmitterDesc desc{};
    Mat4 world_matrix{Mat4::identity()};
    Vec3 world_pos{0.0f, 0.0f, 0.0f};
    Quat world_rot{Quat::identity()};

    uint32_t parent_cap = 0u;
    uint32_t sub_slots = 0u;
    uint32_t ring_cursor = 0u;
    uint32_t tick_index = 0u;
    float spawn_accum = 0.0f;
    float burst_timer = 0.0f;
    bool initial_burst_done = false;
    uint64_t total_spawned = 0u;
    uint64_t sub_emits = 0u;
    uint32_t alive_count = 0u;

    ParticleVec<GpuParticle> particles;
    ParticleVec<PendingBurst> pending_bursts;
    RibbonTrail ribbon;
};

struct ParticleRenderData {
    ParticleVec<GpuParticle> additive_billboards;
    ParticleVec<GpuParticle> alpha_billboards;
    ParticleVec<RibbonVertex> additive_ribbon_verts;
    ParticleVec<uint32_t> additive_ribbon_indices;
    ParticleVec<RibbonVertex> alpha_ribbon_verts;
    ParticleVec<uint32_t> alpha_ribbon_indices;

    void clear() noexcept {
        additive_billboards.clear();
        alpha_billboards.clear();
        additive_ribbon_verts.clear();
        additive_ribbon_indices.clear();
        alpha_ribbon_verts.clear();
        alpha_ribbon_indices.clear();
    }
};

struct ParticleSystemSnapshot {
    struct SavedEmitter {
        EmitterRuntime runtime{};
        uint64_t pid_hi = 0u;
        uint64_t pid_lo = 0u;
    };
    struct SavedEntityBurst {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0u;
        uint64_t pid_lo = 0u;
        PendingBurst burst{};
    };
    struct SavedVfxGraph {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0u;
        uint64_t pid_lo = 0u;
        std::string entity_name;
        std::string source_uri;
        std::shared_ptr<void> graph_snapshot; // opaque VfxGraphInstance::Snapshot
    };

    ParticleVec<SavedEmitter> emitters;
    ParticleVec<SavedEntityBurst> pre_sync_entity_bursts;
    ParticleVec<std::pair<std::string, PendingBurst>> pre_sync_name_bursts;
    std::vector<SavedVfxGraph> vfx_graphs;
    uint64_t session_rng_seed = 0ULL;
};

// Pure-CPU deterministic particle & ribbon simulator (zero SDL3 / Vulkan deps,
// tracked under MemoryTag::Particles). Runs identical PCG32 + integration + curve
// math to shaders/particles.comp.
class ParticleSystemCpu {
public:
    ParticleSystemCpu();
    ~ParticleSystemCpu();

    ParticleSystemCpu(const ParticleSystemCpu&) = delete;
    ParticleSystemCpu& operator=(const ParticleSystemCpu&) = delete;
    ParticleSystemCpu(ParticleSystemCpu&&) noexcept;
    ParticleSystemCpu& operator=(ParticleSystemCpu&&) noexcept;

    void clear() noexcept;

    // Atomically shifts all world-space emitters, live particles, ribbon trails, and queued bursts.
    void rebase_origin(Vec3 local_shift) noexcept;

    void set_rng_seed(uint64_t seed) noexcept { session_rng_seed_ = seed; }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return session_rng_seed_; }

    // Lossless in-memory snapshot & restoration (used by transactional save-game rollback).
    [[nodiscard]] ParticleSystemSnapshot capture_snapshot(const ecs::World& world) const;
    void restore_snapshot(const ParticleSystemSnapshot& snap, const ecs::World& world);

    // Synchronizes emitter runtimes with ECS ParticleEmitterComponent + TransformComponent.
    void sync_from_ecs(const ecs::World& world);

    // Advances all active emitters, ribbons, and attached .stvfx graphs by `dt` seconds deterministically.
    void step(const ecs::World& world,
              float dt,
              Vec3 world_gravity = Vec3(0.0f, -9.81f, 0.0f),
              const VfxCollisionQuery* collision_query = nullptr);

    // Rank 18 data-driven .stvfx multi-stage graph attachment & hot-reload API.
    struct VfxGraphBinding {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        std::string entity_name;
        std::string source_uri;
        std::unique_ptr<VfxGraphInstance> graph;
        VfxGraphBinding();
        ~VfxGraphBinding();
        VfxGraphBinding(VfxGraphBinding&&) noexcept;
        VfxGraphBinding& operator=(VfxGraphBinding&&) noexcept;
    };
    [[nodiscard]] Status attach_vfx_graph(ecs::Entity entity, VfxAsset asset, std::string source_uri = {});
    bool detach_vfx_graph(ecs::Entity entity) noexcept;
    [[nodiscard]] Status reload_vfx_graph_from_json(ecs::Entity entity,
                                                    std::string_view json_text,
                                                    std::string* out_error = nullptr);
    [[nodiscard]] Status reload_vfx_graph_from_file(ecs::Entity entity,
                                                    const std::filesystem::path& path,
                                                    std::string* out_error = nullptr);
    [[nodiscard]] VfxGraphInstance* find_vfx_graph(ecs::Entity entity) noexcept;
    [[nodiscard]] const VfxGraphInstance* find_vfx_graph(ecs::Entity entity) const noexcept;
    [[nodiscard]] const std::vector<VfxGraphBinding>& vfx_graphs() const noexcept { return vfx_graphs_; }
    void build_vfx_render_data(Vec3 camera_pos,
                               ParticleRenderData& out_particles,
                               ParticleVec<VfxMeshParticleInstance>& out_meshes,
                               bool clear_outputs = false) const;

    // Queues a deterministic immediate burst on a specific emitter entity.
    bool trigger_burst(ecs::Entity entity,
                       uint32_t count,
                       std::optional<Vec3> override_world_pos = std::nullopt);
    bool trigger_burst_by_name(std::string_view entity_name,
                               uint32_t count,
                               std::optional<Vec3> override_world_pos = std::nullopt);

    // Extracts world-space billboards (with AlphaBlend back-to-front sorted) and camera-facing ribbon meshes.
    void build_render_data(Vec3 camera_pos, ParticleRenderData& out) const;

    // Extracts only ribbon trail meshes (used when GPU compute drives billboards).
    void build_ribbon_meshes(Vec3 camera_pos,
                             ParticleVec<RibbonVertex>& out_add_verts,
                             ParticleVec<uint32_t>& out_add_indices,
                             ParticleVec<RibbonVertex>& out_alpha_verts,
                             ParticleVec<uint32_t>& out_alpha_indices) const;

    [[nodiscard]] ParticleSystemStats stats() const noexcept;
    [[nodiscard]] uint64_t compute_state_hash(const ecs::World* world = nullptr) const noexcept;

    [[nodiscard]] const EmitterRuntime* find_emitter(ecs::Entity entity) const noexcept;
    [[nodiscard]] const EmitterRuntime* find_emitter_by_name(std::string_view name) const noexcept;
    [[nodiscard]] const ParticleVec<EmitterRuntime>& emitters() const noexcept { return emitters_; }

    // Helper: deterministic orthonormal basis around `dir` (matches shaders/particles.comp).
    static void build_basis(Vec3 dir, Vec3& out_right, Vec3& out_up, Vec3& out_fwd) noexcept;

    // Shared transform & math sanitization helpers (ensuring CPU/GPU parity on parented & hostile inputs).
    static void extract_world_transform(const ecs::World& world,
                                        ecs::Entity entity,
                                        const ecs::TransformComponent& tf,
                                        Mat4& out_world_mat,
                                        Vec3& out_world_pos,
                                        Quat& out_world_rot) noexcept;
    [[nodiscard]] static Vec3 sanitize_gravity(Vec3 world_gravity) noexcept;
    [[nodiscard]] static constexpr uint32_t sat_add_u32(uint32_t a, uint32_t b) noexcept {
        return (a > UINT32_MAX - b) ? UINT32_MAX : (a + b);
    }

private:
    void step_emitter(EmitterRuntime& em,
                      float dt,
                      Vec3 world_gravity,
                      ParticleVec<std::pair<std::string, PendingBurst>>& deferred_target_bursts);
    void spawn_parent_particle(EmitterRuntime& em,
                               uint32_t slot,
                               uint32_t spawn_ordinal,
                               std::optional<Vec3> override_pos,
                               ParticleVec<std::pair<std::string, PendingBurst>>& deferred_target_bursts);
    void spawn_inline_sub_particles(EmitterRuntime& em,
                                    uint32_t parent_slot,
                                    Vec3 origin,
                                    uint32_t event_seed);

    ParticleVec<EmitterRuntime> emitters_;
    ParticleVec<std::pair<ecs::Entity, PendingBurst>> pre_sync_entity_bursts_;
    ParticleVec<std::pair<std::string, PendingBurst>> pre_sync_name_bursts_;
    std::vector<VfxGraphBinding> vfx_graphs_;
    uint64_t session_rng_seed_ = 0ULL;
};

} // namespace stratum::particles
