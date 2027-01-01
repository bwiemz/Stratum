#pragma once

#include "stratum/ai/ai_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/world_partition.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace stratum::editor {

using rhi::DebugLineVertex;
using rhi::DebugViewMode;
using rhi::pack_debug_color;
using rhi::pack_debug_rgba;

enum class DebugOverlayFlags : uint32_t {
    None                = 0u,
    PhysicsColliders    = 1u << 0u,
    NavMeshAndCrowd     = 1u << 1u,
    AiPerception        = 1u << 2u,
    LightBounds         = 1u << 3u,
    DdgiProbes          = 1u << 4u,
    WorldPartitionCells = 1u << 5u,
    All                 = 0x3Fu
};

[[nodiscard]] constexpr DebugOverlayFlags operator|(DebugOverlayFlags a, DebugOverlayFlags b) noexcept {
    return static_cast<DebugOverlayFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr DebugOverlayFlags operator&(DebugOverlayFlags a, DebugOverlayFlags b) noexcept {
    return static_cast<DebugOverlayFlags>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr DebugOverlayFlags operator^(DebugOverlayFlags a, DebugOverlayFlags b) noexcept {
    return static_cast<DebugOverlayFlags>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b));
}

[[nodiscard]] constexpr DebugOverlayFlags operator~(DebugOverlayFlags a) noexcept {
    return static_cast<DebugOverlayFlags>(~static_cast<uint32_t>(a));
}

constexpr DebugOverlayFlags& operator|=(DebugOverlayFlags& a, DebugOverlayFlags b) noexcept {
    a = a | b;
    return a;
}

constexpr DebugOverlayFlags& operator&=(DebugOverlayFlags& a, DebugOverlayFlags b) noexcept {
    a = a & b;
    return a;
}

[[nodiscard]] constexpr bool has_overlay(DebugOverlayFlags mask, DebugOverlayFlags bit) noexcept {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0u;
}

[[nodiscard]] std::optional<DebugOverlayFlags> parse_debug_overlay_flag(std::string_view sv);
[[nodiscard]] std::string_view debug_overlay_flag_name(DebugOverlayFlags bit) noexcept;

namespace detail {

template <typename T>
struct EditorDebugAllocator {
    using value_type = T;

    EditorDebugAllocator() noexcept = default;
    template <typename U>
    EditorDebugAllocator(const EditorDebugAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        return tracked_container_alloc<T>(n * sizeof(T), alignof(T), MemoryTag::Editor);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Editor);
    }

    template <typename U>
    bool operator==(const EditorDebugAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using EditorDebugVector = std::vector<T, EditorDebugAllocator<T>>;

} // namespace detail

struct DebugDrawStats {
    size_t depth_lines = 0u;
    size_t xray_lines = 0u;
    size_t total_vertices = 0u;
    size_t physics_primitives = 0u;
    size_t nav_primitives = 0u;
    size_t ai_primitives = 0u;
    size_t light_primitives = 0u;
    size_t ddgi_primitives = 0u;
    size_t cell_primitives = 0u;
};

struct DebugOverlayContext {
    const ecs::World* world = nullptr;
    const physics::PhysicsWorld* physics = nullptr;
    const nav::NavMesh* navmesh = nullptr;
    const nav::CrowdManager* crowd = nullptr;
    const ai::AiSystem* ai_system = nullptr;
    const render::DdgiVolumeConfig* ddgi_config = nullptr;
    bool ddgi_active = false;
    const runtime::WorldStreamer* world_streamer = nullptr;
    const scene::WorldPartitionManifest* partition_manifest = nullptr;
    bool include_physics_aabbs = true;
    bool include_physics_contacts = true;
};

// Pure-CPU deterministic 3D debug wireframe/line primitive batcher (0 Vulkan/SDL3/GL deps).
// All storage is accounted under MemoryTag::Editor with separate depth-tested and X-ray buckets.
class DebugDrawBatch {
public:
    DebugDrawBatch() = default;
    ~DebugDrawBatch() = default;

    DebugDrawBatch(const DebugDrawBatch&) = delete;
    DebugDrawBatch& operator=(const DebugDrawBatch&) = delete;
    DebugDrawBatch(DebugDrawBatch&&) noexcept = default;
    DebugDrawBatch& operator=(DebugDrawBatch&&) noexcept = default;

    void clear() noexcept;
    void release_memory() noexcept;
    void reserve(size_t depth_lines, size_t xray_lines = 0u);

    // Core primitive builders (all reject non-finite NaN/Inf inputs cleanly).
    void add_line(Vec3 a, Vec3 b, uint32_t color, bool xray = false);
    void add_aabb(Vec3 min_p, Vec3 max_p, uint32_t color, bool xray = false);
    void add_obb(Vec3 center, Vec3 half_extents, Quat rotation, uint32_t color, bool xray = false);
    void add_sphere(Vec3 center, float radius, uint32_t color, uint32_t segments = 16u, bool xray = false);
    void add_capsule(Vec3 center,
                     float radius,
                     float half_height,
                     Quat rotation,
                     uint32_t color,
                     uint32_t segments = 14u,
                     bool xray = false);
    void add_cone(Vec3 apex,
                  Vec3 direction,
                  float range,
                  float half_angle_rad,
                  uint32_t color,
                  uint32_t segments = 16u,
                  bool xray = false);
    void add_frustum(const Mat4& inv_view_proj, uint32_t color, bool xray = false);
    void add_arrow(Vec3 from, Vec3 to, uint32_t color, float head_scale = 0.2f, bool xray = false);
    void add_grid(Vec3 center,
                  float half_extent,
                  float step,
                  uint32_t color,
                  uint32_t axis_color = 0u,
                  bool xray = false);

    // Live subsystem overlay extractors.
    void append_physics_colliders(const ecs::World* world,
                                  const physics::PhysicsWorld* physics,
                                  bool include_aabbs = true,
                                  bool include_contacts = true);
    void append_nav_and_crowd(const nav::NavMesh* navmesh,
                              const nav::CrowdManager* crowd,
                              const ecs::World* world = nullptr);
    void append_ai_perception(const ecs::World& world,
                              const ai::AiSystem* ai_system = nullptr);
    void append_light_bounds(const ecs::World& world);
    void append_ddgi_probes(const render::DdgiVolumeConfig& cfg, bool ddgi_active = true);
    void append_world_partition_cells(const runtime::WorldStreamer* streamer,
                                      const scene::WorldPartitionManifest* fallback_manifest = nullptr);

    void populate(DebugOverlayFlags flags, const DebugOverlayContext& ctx);

    [[nodiscard]] std::span<const DebugLineVertex> depth_vertices() const noexcept {
        return std::span<const DebugLineVertex>(depth_verts_.data(), depth_verts_.size());
    }
    [[nodiscard]] std::span<const DebugLineVertex> xray_vertices() const noexcept {
        return std::span<const DebugLineVertex>(xray_verts_.data(), xray_verts_.size());
    }
    [[nodiscard]] size_t depth_line_count() const noexcept { return depth_verts_.size() / 2u; }
    [[nodiscard]] size_t xray_line_count() const noexcept { return xray_verts_.size() / 2u; }
    [[nodiscard]] size_t total_line_count() const noexcept { return depth_line_count() + xray_line_count(); }
    [[nodiscard]] size_t total_vertex_count() const noexcept { return depth_verts_.size() + xray_verts_.size(); }
    [[nodiscard]] bool empty() const noexcept { return depth_verts_.empty() && xray_verts_.empty(); }
    [[nodiscard]] DebugDrawStats stats() const noexcept;

private:
    detail::EditorDebugVector<DebugLineVertex> depth_verts_;
    detail::EditorDebugVector<DebugLineVertex> xray_verts_;
    DebugDrawStats stats_{};
};

} // namespace stratum::editor
