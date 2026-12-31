#pragma once

#include "stratum/particles/vfx_graph.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/physics/queries.hpp"

#include <cmath>

namespace stratum::particles {

struct VfxPhysicsWorldQueryState {
    const physics::PhysicsWorld* world = nullptr;
    physics::QueryFilter filter{};
};

// Adapts a live `physics::PhysicsWorld` to `VfxCollisionQuery` without adding a
// `stratum_physics` link dependency onto the lean `stratum_particles_core` target.
[[nodiscard]] inline VfxCollisionQuery make_physics_vfx_collision_query(
    VfxPhysicsWorldQueryState& state) noexcept {
    VfxCollisionQuery q{};
    q.user_data = &state;
    q.sweep = [](void* ud, Vec3 start, Vec3 end, float radius, VfxCollisionHit& out_hit) noexcept -> bool {
        const auto* st = static_cast<const VfxPhysicsWorldQueryState*>(ud);
        if (!st || !st->world) {
            return false;
        }
        const Vec3 delta = end - start;
        const float dist_sq = length_sq(delta);
        if (!std::isfinite(dist_sq) || dist_sq <= 1e-10f) {
            return false;
        }
        const float dist = std::sqrt(dist_sq);
        const Vec3 dir = delta * (1.0f / dist);
        const float safe_r = std::isfinite(radius) ? std::max(0.0f, radius) : 0.0f;
        if (safe_r > 0.002f) {
            const physics::SweepHit hit = physics::sphere_cast(
                *st->world, safe_r, start, dir, dist, st->filter);
            if (!hit.hit || hit.started_overlapping || !std::isfinite(hit.distance)) {
                return false;
            }
            out_hit.point = hit.point;
            out_hit.normal = hit.normal;
            out_hit.fraction = std::clamp(hit.distance / dist, 0.0f, 1.0f);
            return true;
        }
        const physics::RaycastHit hit = st->world->raycast(start, dir, dist, st->filter);
        if (!hit.hit || !std::isfinite(hit.distance)) {
            return false;
        }
        out_hit.point = hit.point;
        out_hit.normal = hit.normal;
        out_hit.fraction = std::clamp(hit.distance / dist, 0.0f, 1.0f);
        return true;
    };
    return q;
}

} // namespace stratum::particles
