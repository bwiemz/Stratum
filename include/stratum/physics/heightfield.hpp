#pragma once

#include "stratum/core/math.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/terrain/terrain_data.hpp"

namespace stratum::physics {

// Computes tight world-space AABB for a heightfield positioned at `pos_hf`.
[[nodiscard]] AABB compute_heightfield_aabb(const terrain::TerrainData& hf, Vec3 pos_hf) noexcept;

// Narrowphase collision tests against a static heightfield (normal always points from shape A -> heightfield B).
[[nodiscard]] bool collide_sphere_heightfield(const ColliderShape& sphere,
                                              Vec3 pos_s,
                                              const terrain::TerrainData& hf,
                                              Vec3 pos_hf,
                                              ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_capsule_heightfield(const ColliderShape& cap,
                                               Vec3 pos_c,
                                               Quat rot_c,
                                               const terrain::TerrainData& hf,
                                               Vec3 pos_hf,
                                               ContactManifold& out_manifold) noexcept;

[[nodiscard]] bool collide_box_heightfield(const ColliderShape& box,
                                           Vec3 pos_b,
                                           Quat rot_b,
                                           const terrain::TerrainData& hf,
                                           Vec3 pos_hf,
                                           ContactManifold& out_manifold) noexcept;

// Exact 2D grid DDA + Möller-Trumbore raycast against heightfield triangles.
[[nodiscard]] bool raycast_heightfield(Vec3 origin,
                                       Vec3 unit_dir,
                                       float max_dist,
                                       const terrain::TerrainData& hf,
                                       Vec3 pos_hf,
                                       float& out_dist,
                                       Vec3& out_point,
                                       Vec3& out_normal) noexcept;

// Exact convex shape sweep (Sphere, Capsule, Box) against heightfield triangles (used by sweep_shape,
// CCD, and Rank 7 CharacterController).
[[nodiscard]] bool sweep_shape_against_heightfield(const ColliderShape& moving_shape,
                                                   Vec3 start_pos,
                                                   Quat moving_rot,
                                                   Vec3 unit_dir,
                                                   float max_dist,
                                                   const terrain::TerrainData& hf,
                                                   Vec3 pos_hf,
                                                   float max_toi,
                                                   float& out_toi,
                                                   Vec3& out_point,
                                                   Vec3& out_normal,
                                                   bool& out_started_overlapping) noexcept;

} // namespace stratum::physics
