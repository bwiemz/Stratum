#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/navmesh.hpp"

#include <cstdint>

namespace stratum::nav {

using NavObstacleHandle = uint32_t;
inline constexpr NavObstacleHandle kInvalidNavObstacle = UINT32_MAX;

struct NavObstacleDesc {
    NavObstacleShape shape = NavObstacleShape::Box;
    Vec3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Vec3 half_extents{0.5f, 1.0f, 0.5f};
    float radius = 0.5f;
    float height = 2.0f;
    bool enabled = true;
};

// Manages runtime box & cylinder dynamic obstacles that carve/restore affected navmesh tiles
// without rebuilding unaffected parts of the world navmesh.
class NavObstacleManager {
public:
    NavObstacleManager() = default;
    ~NavObstacleManager() = default;

    void clear() noexcept;

    [[nodiscard]] Result<NavObstacleHandle> add_obstacle(NavMesh& mesh,
                                                         const NavObstacleDesc& desc,
                                                         bool immediate = true);

    [[nodiscard]] Status update_obstacle(NavMesh& mesh,
                                         NavObstacleHandle handle,
                                         const NavObstacleDesc& desc,
                                         bool immediate = true);

    [[nodiscard]] Status remove_obstacle(NavMesh& mesh,
                                         NavObstacleHandle handle,
                                         bool immediate = true);

    // Rebuilds only dirty tiles affected by queued obstacle add/move/remove operations.
    [[nodiscard]] uint32_t apply_pending_updates(NavMesh& mesh);

    // Synchronizes all NavObstacleComponent entities from an ECS world into the navmesh.
    [[nodiscard]] uint32_t sync_from_ecs(NavMesh& mesh, ecs::World& world);

    [[nodiscard]] uint32_t obstacle_count() const noexcept {
        return static_cast<uint32_t>(obstacles_.size());
    }
    [[nodiscard]] bool is_valid(NavObstacleHandle handle) const noexcept;
    [[nodiscard]] const NavObstacleVolume* get(NavObstacleHandle handle) const noexcept;

private:
    struct DirtyRegion {
        Vec3 min_b{0.0f, 0.0f, 0.0f};
        Vec3 max_b{0.0f, 0.0f, 0.0f};
    };

    void queue_dirty_bounds(const NavMesh& mesh, const NavObstacleVolume& vol);

    detail::NavVector<NavObstacleVolume> obstacles_;
    detail::NavVector<DirtyRegion> dirty_regions_;
    uint32_t next_id_ = 1u;
};

} // namespace stratum::nav
