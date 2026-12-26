#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/physics/bvh.hpp"
#include "stratum/physics/narrowphase.hpp"

#include <cstdint>
#include <vector>

namespace stratum::physics {

using BodyHandle = uint32_t;
inline constexpr BodyHandle kInvalidBody = UINT32_MAX;

class PhysicsWorld;

struct QueryFilter {
    uint32_t layer_mask = 0xFFFFFFFFu;
    // Optional caller layer for mutual layer/mask checks (0 means one-sided layer_mask only).
    uint32_t query_layer = 0u;
    BodyHandle ignore_body = kInvalidBody;
    BodyHandle ignore_body_secondary = kInvalidBody;
    bool include_triggers = false;
    bool ignore_static = false;
    bool ignore_dynamic = false;
    bool ignore_kinematic = false;
    // When true and ignore_body is valid, also skip bodies connected to ignore_body
    // by an active joint with collide_connected == false (used by swept CCD).
    bool respect_joint_non_colliding = false;
};

struct OverlapHit {
    BodyHandle body_handle = kInvalidBody;
    ecs::Entity entity = ecs::Entity::null();
    // Outward normal pointing from hit body toward the query shape;
    // translating the query shape by (+normal * penetration) resolves the overlap.
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 point{0.0f, 0.0f, 0.0f};
    float penetration = 0.0f;
    bool is_trigger = false;
};

struct SweepHit {
    bool hit = false;
    float toi = 1.0f;      // Normalized time of impact in [0, 1] along dir * max_dist
    float distance = 0.0f; // World-space travel distance = toi * max_dist
    Vec3 point{0.0f, 0.0f, 0.0f};
    // Outward surface normal of the hit body (opposes motion for non-overlapping sweeps).
    Vec3 normal{0.0f, 1.0f, 0.0f};
    BodyHandle body_handle = kInvalidBody;
    ecs::Entity entity = ecs::Entity::null();
    bool started_overlapping = false;
    bool is_trigger = false;
};

struct RaycastHit {
    bool hit = false;
    BodyHandle body_handle = kInvalidBody;
    ecs::Entity entity = ecs::Entity::null();
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float distance = 0.0f;
    bool is_trigger = false;
};

// Queries all bodies overlapping `shape` placed at `(pos, rot)` matching `filter`.
// Results are sorted deterministically by `body_handle`.
void overlap_shape(const PhysicsWorld& world,
                   const ColliderShape& shape,
                   Vec3 pos,
                   Quat rot,
                   const QueryFilter& filter,
                   std::vector<OverlapHit>& out_hits);

void overlap_shape(const PhysicsWorld& world,
                   const ColliderShape& shape,
                   Vec3 pos,
                   Quat rot,
                   const QueryFilter& filter,
                   detail::PhysicsVector<OverlapHit>& out_hits);

// Sweeps convex `shape` (Sphere, Box, or Capsule) from `start_pos` with orientation `rot`
// along `dir` up to `max_dist`, returning the earliest impact matching `filter`.
[[nodiscard]] SweepHit sweep_shape(const PhysicsWorld& world,
                                   const ColliderShape& shape,
                                   Vec3 start_pos,
                                   Quat rot,
                                   Vec3 dir,
                                   float max_dist,
                                   const QueryFilter& filter = {});

// Convenience typed shape sweeps (SphereCast, CapsuleCast, BoxCast).
[[nodiscard]] inline SweepHit sphere_cast(const PhysicsWorld& world,
                                          float radius,
                                          Vec3 start_pos,
                                          Vec3 dir,
                                          float max_dist,
                                          const QueryFilter& filter = {}) {
    return sweep_shape(world, ColliderShape::sphere(radius), start_pos, Quat::identity(), dir, max_dist, filter);
}

[[nodiscard]] inline SweepHit capsule_cast(const PhysicsWorld& world,
                                           float radius,
                                           float half_height,
                                           Vec3 start_pos,
                                           Quat rot,
                                           Vec3 dir,
                                           float max_dist,
                                           const QueryFilter& filter = {}) {
    return sweep_shape(world, ColliderShape::capsule(radius, half_height), start_pos, rot, dir, max_dist, filter);
}

[[nodiscard]] inline SweepHit box_cast(const PhysicsWorld& world,
                                       Vec3 half_extents,
                                       Vec3 start_pos,
                                       Quat rot,
                                       Vec3 dir,
                                       float max_dist,
                                       const QueryFilter& filter = {}) {
    return sweep_shape(world, ColliderShape::box(half_extents), start_pos, rot, dir, max_dist, filter);
}

// Filtered raycast respecting QueryFilter (layers, triggers, ignore_body, body types).
[[nodiscard]] RaycastHit raycast_filtered(const PhysicsWorld& world,
                                          Vec3 origin,
                                          Vec3 dir,
                                          float max_dist,
                                          const QueryFilter& filter = {});

// Pairwise sweep between two individual convex/plane shapes (used internally by sweep_shape & CCD).
[[nodiscard]] bool sweep_shape_against_shape(const ColliderShape& moving_shape,
                                             Vec3 start_pos,
                                             Quat moving_rot,
                                             Vec3 unit_dir,
                                             float max_dist,
                                             const ColliderShape& target_shape,
                                             Vec3 target_pos,
                                             Quat target_rot,
                                             float max_toi,
                                             float& out_toi,
                                             Vec3& out_point,
                                             Vec3& out_normal,
                                             bool& out_started_overlapping) noexcept;

} // namespace stratum::physics
