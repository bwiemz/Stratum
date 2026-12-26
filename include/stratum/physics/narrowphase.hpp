#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <array>
#include <cstdint>
#include <memory>

namespace stratum::physics {

inline constexpr uint32_t kMaxManifoldPoints = 4;

struct ColliderShape {
    ecs::ShapeType type = ecs::ShapeType::Box;
    Vec3 half_extents{0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    Vec3 plane_normal{0.0f, 1.0f, 0.0f};
    float plane_offset = 0.0f;
    std::shared_ptr<const terrain::TerrainData> heightfield{};

    [[nodiscard]] static inline ColliderShape from_desc(const ecs::ColliderDescComponent& d) noexcept {
        ColliderShape s;
        s.type = d.shape;
        s.half_extents = Vec3(d.half_extents);
        s.radius = d.radius;
        s.half_height = d.half_height;
        s.plane_normal = Vec3(d.plane_normal);
        s.plane_offset = d.plane_offset;
        return s;
    }

    [[nodiscard]] static inline ColliderShape sphere(float r) noexcept {
        ColliderShape s;
        s.type = ecs::ShapeType::Sphere;
        s.radius = r;
        return s;
    }

    [[nodiscard]] static inline ColliderShape box(Vec3 he) noexcept {
        ColliderShape s;
        s.type = ecs::ShapeType::Box;
        s.half_extents = he;
        return s;
    }

    [[nodiscard]] static inline ColliderShape capsule(float r, float hh) noexcept {
        ColliderShape s;
        s.type = ecs::ShapeType::Capsule;
        s.radius = r;
        s.half_height = hh;
        return s;
    }

    [[nodiscard]] static inline ColliderShape plane(Vec3 n, float offset = 0.0f) noexcept {
        ColliderShape s;
        s.type = ecs::ShapeType::Plane;
        s.plane_normal = n;
        s.plane_offset = offset;
        return s;
    }

    [[nodiscard]] static inline ColliderShape heightfield_shape(
        std::shared_ptr<const terrain::TerrainData> data) noexcept {
        ColliderShape s;
        s.type = ecs::ShapeType::Heightfield;
        s.heightfield = std::move(data);
        return s;
    }
};

struct ContactPoint {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 point_a{0.0f, 0.0f, 0.0f};
    Vec3 point_b{0.0f, 0.0f, 0.0f};
    float penetration = 0.0f;
    uint32_t feature_id = 0;
    float normal_impulse = 0.0f;
    float tangent_impulse[2]{0.0f, 0.0f};
};

struct ContactManifold {
    // Points from body A toward body B.
    Vec3 normal{0.0f, 1.0f, 0.0f};
    uint32_t point_count = 0;
    std::array<ContactPoint, kMaxManifoldPoints> points{};
};

struct SupportPoint {
    Vec3 p{0.0f, 0.0f, 0.0f}; // a - b in Minkowski difference
    Vec3 a{0.0f, 0.0f, 0.0f}; // witness on shape A
    Vec3 b{0.0f, 0.0f, 0.0f}; // witness on shape B
};

struct GjkSimplex {
    std::array<SupportPoint, 4> pts{};
    uint32_t count = 0;
};

// Computes tight world-space AABB for finite colliders (Sphere, Box, Capsule).
[[nodiscard]] AABB compute_shape_aabb(const ColliderShape& shape, Vec3 pos, Quat rot) noexcept;

// Computes world-space plane normal and signed offset `d` (plane: dot(n, x) = d).
void compute_world_plane(const ColliderShape& plane, Vec3 pos, Quat rot,
                         Vec3& out_normal, float& out_d) noexcept;

// Exact convex support function in world space for Sphere, Box, Capsule.
[[nodiscard]] Vec3 support_world(const ColliderShape& shape, Vec3 pos, Quat rot, Vec3 dir_world) noexcept;

// Analytic narrowphase fast paths (normal always points from A to B).
[[nodiscard]] bool collide_sphere_sphere(const ColliderShape& a, Vec3 pos_a,
                                         const ColliderShape& b, Vec3 pos_b,
                                         ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_sphere_box(const ColliderShape& sphere, Vec3 pos_s,
                                      const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                                      ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_sphere_plane(const ColliderShape& sphere, Vec3 pos_s,
                                        const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                                        ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_box_plane(const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                                     const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                                     ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_capsule_plane(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                                         const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                                         ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_capsule_sphere(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                                          const ColliderShape& sphere, Vec3 pos_s,
                                          ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_capsule_capsule(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                           const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                           ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_capsule_box(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                                       const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                                       ContactManifold& out_manifold) noexcept;

// SAT + Sutherland-Hodgman 4-point clipped contact manifold for Box-Box.
[[nodiscard]] bool collide_box_box(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                   const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                   ContactManifold& out_manifold) noexcept;

// General GJK intersection test + EPA penetration depth & witness points for convex shapes.
[[nodiscard]] bool gjk_intersect(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                 const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                 GjkSimplex& out_simplex) noexcept;

[[nodiscard]] bool epa_penetration(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                   const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                   const GjkSimplex& simplex,
                                   ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_gjk_epa(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                   const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                   ContactManifold& out_manifold) noexcept;

// Unified narrowphase dispatcher (analytic fast paths + Box-Box clipping + GJK/EPA).
[[nodiscard]] bool compute_contact_manifold(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                                            const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                                            ContactManifold& out_manifold) noexcept;

} // namespace stratum::physics
