#include "stratum/nav/nav_obstacle.hpp"

#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace stratum::nav {

namespace {

[[nodiscard]] bool obstacle_differs(const NavObstacleVolume& a, const NavObstacleDesc& b) noexcept {
    if (a.shape != b.shape || a.enabled != b.enabled) return true;
    if (length_sq(a.position - b.position) > 1e-6f) return true;
    if (length_sq(a.half_extents - b.half_extents) > 1e-6f) return true;
    if (std::abs(a.radius - b.radius) > 1e-4f || std::abs(a.height - b.height) > 1e-4f) return true;
    const float qdot = std::abs(a.rotation.x * b.rotation.x + a.rotation.y * b.rotation.y +
                                a.rotation.z * b.rotation.z + a.rotation.w * b.rotation.w);
    return qdot < 0.9999f;
}

} // namespace

void NavObstacleManager::clear() noexcept {
    obstacles_.clear();
    dirty_regions_.clear();
    next_id_ = 1u;
}

void NavObstacleManager::queue_dirty_bounds(const NavMesh& mesh, const NavObstacleVolume& vol) {
    const float pad_xz = mesh.config().agent_radius + mesh.config().cell_size * 2.0f;
    const float pad_y = mesh.config().agent_height;
    const AABB b = vol.world_bounds(pad_xz, pad_y);
    dirty_regions_.push_back(DirtyRegion{b.min, b.max});
}

Result<NavObstacleHandle> NavObstacleManager::add_obstacle(NavMesh& mesh,
                                                           const NavObstacleDesc& desc,
                                                           bool immediate) {
    if (desc.shape == NavObstacleShape::Box &&
        (desc.half_extents.x <= 0.0f || desc.half_extents.y <= 0.0f || desc.half_extents.z <= 0.0f)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Box NavObstacle half_extents must be > 0"));
    }
    if (desc.shape == NavObstacleShape::Cylinder && (desc.radius <= 0.0f || desc.height <= 0.0f)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cylinder NavObstacle radius/height must be > 0"));
    }

    NavObstacleVolume vol{};
    vol.id = next_id_++;
    vol.shape = desc.shape;
    vol.position = desc.position;
    vol.rotation = desc.rotation.normalized();
    vol.half_extents = desc.half_extents;
    vol.radius = desc.radius;
    vol.height = desc.height;
    vol.enabled = desc.enabled;

    obstacles_.push_back(vol);
    queue_dirty_bounds(mesh, vol);

    if (immediate) {
        (void)apply_pending_updates(mesh);
    }
    return vol.id;
}

Status NavObstacleManager::update_obstacle(NavMesh& mesh,
                                           NavObstacleHandle handle,
                                           const NavObstacleDesc& desc,
                                           bool immediate) {
    for (NavObstacleVolume& vol : obstacles_) {
        if (vol.id != handle) continue;

        if (desc.shape == NavObstacleShape::Box &&
            (desc.half_extents.x <= 0.0f || desc.half_extents.y <= 0.0f || desc.half_extents.z <= 0.0f)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Box NavObstacle half_extents must be > 0"));
        }
        if (desc.shape == NavObstacleShape::Cylinder && (desc.radius <= 0.0f || desc.height <= 0.0f)) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cylinder NavObstacle radius/height must be > 0"));
        }

        if (!obstacle_differs(vol, desc)) {
            return {};
        }

        // Mark BOTH previous and new footprints dirty so old tiles restore and new tiles carve!
        queue_dirty_bounds(mesh, vol);
        vol.shape = desc.shape;
        vol.position = desc.position;
        vol.rotation = desc.rotation.normalized();
        vol.half_extents = desc.half_extents;
        vol.radius = desc.radius;
        vol.height = desc.height;
        vol.enabled = desc.enabled;
        queue_dirty_bounds(mesh, vol);

        if (immediate) {
            (void)apply_pending_updates(mesh);
        }
        return {};
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "NavObstacleHandle not found"));
}

Status NavObstacleManager::remove_obstacle(NavMesh& mesh,
                                           NavObstacleHandle handle,
                                           bool immediate) {
    for (size_t i = 0u; i < obstacles_.size(); ++i) {
        if (obstacles_[i].id != handle) continue;
        queue_dirty_bounds(mesh, obstacles_[i]);
        obstacles_.erase(obstacles_.begin() + static_cast<std::ptrdiff_t>(i));
        if (immediate) {
            (void)apply_pending_updates(mesh);
        }
        return {};
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "NavObstacleHandle not found"));
}

uint32_t NavObstacleManager::apply_pending_updates(NavMesh& mesh) {
    if (dirty_regions_.empty()) {
        return 0u;
    }
    mesh.set_active_obstacles(obstacles_);

    uint32_t total_rebuilt = 0u;
    for (const DirtyRegion& reg : dirty_regions_) {
        total_rebuilt += mesh.rebuild_tiles_in_bounds(reg.min_b, reg.max_b);
    }
    dirty_regions_.clear();
    return total_rebuilt;
}

uint32_t NavObstacleManager::sync_from_ecs(NavMesh& mesh, ecs::World& world) {
    std::unordered_set<NavObstacleHandle> live_handles;

    world.each<ecs::TransformComponent, ecs::NavObstacleComponent>(
        [&](ecs::Entity /*ent*/, const ecs::TransformComponent& tf, ecs::NavObstacleComponent& oc) {
            NavObstacleDesc desc{};
            desc.shape = (oc.shape == 1u) ? NavObstacleShape::Cylinder : NavObstacleShape::Box;
            desc.position = Vec3(tf.position);
            desc.rotation = tf.rotation;
            desc.half_extents = Vec3(oc.half_extents);
            desc.radius = oc.radius;
            desc.height = oc.height;
            desc.enabled = oc.carve;

            if (oc.obstacle_handle == kInvalidNavObstacle || !is_valid(oc.obstacle_handle)) {
                auto added = add_obstacle(mesh, desc, false);
                if (added) {
                    oc.obstacle_handle = *added;
                }
            } else {
                (void)update_obstacle(mesh, oc.obstacle_handle, desc, false);
            }
            if (oc.obstacle_handle != kInvalidNavObstacle) {
                live_handles.insert(oc.obstacle_handle);
            }
        });

    // Remove any previously registered obstacles whose entities were destroyed or lost NavObstacleComponent
    std::vector<NavObstacleHandle> stale;
    for (const NavObstacleVolume& vol : obstacles_) {
        if (!live_handles.contains(vol.id)) {
            stale.push_back(vol.id);
        }
    }
    for (NavObstacleHandle h : stale) {
        (void)remove_obstacle(mesh, h, false);
    }

    return apply_pending_updates(mesh);
}

bool NavObstacleManager::is_valid(NavObstacleHandle handle) const noexcept {
    return get(handle) != nullptr;
}

const NavObstacleVolume* NavObstacleManager::get(NavObstacleHandle handle) const noexcept {
    for (const NavObstacleVolume& vol : obstacles_) {
        if (vol.id == handle) {
            return &vol;
        }
    }
    return nullptr;
}

} // namespace stratum::nav
