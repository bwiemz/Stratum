#pragma once

#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::render {

// ============================================================================
// Rank 11 Shared CPU / GPU Lighting Constants & Std140/Std430 Structures
// ============================================================================

inline constexpr uint32_t kMaxCascades = 4u;
inline constexpr uint32_t kMaxLights = 256u;
inline constexpr uint32_t kClusterX = 16u;
inline constexpr uint32_t kClusterY = 9u;
inline constexpr uint32_t kClusterZ = 24u;
inline constexpr uint32_t kTotalClusters = kClusterX * kClusterY * kClusterZ; // 3456
inline constexpr uint32_t kMaxLightsPerCluster = 64u;
inline constexpr uint32_t kLocalShadowAtlasSize = 2048u;
inline constexpr uint32_t kLocalShadowTileSize = 512u;
inline constexpr uint32_t kLocalShadowAtlasGrid = kLocalShadowAtlasSize / kLocalShadowTileSize; // 4
inline constexpr uint32_t kMaxLocalShadowSlots = kLocalShadowAtlasGrid * kLocalShadowAtlasGrid; // 16
inline constexpr uint32_t kIblIrradianceSize = 32u;
inline constexpr uint32_t kIblPrefilterSize = 128u;
inline constexpr uint32_t kIblPrefilterMips = 5u;
inline constexpr uint32_t kIblBrdfLutSize = 256u;

enum class LightType : uint32_t {
    Point = 0u,
    Spot = 1u,
    Area = 2u
};

// Matches GLSL std430 GpuLightData (96 bytes = 6 * vec4)
struct alignas(16) GpuLightData {
    Float4 pos_range{0.0f, 0.0f, 0.0f, 10.0f};       // xyz = world position, w = range
    Float4 dir_type{0.0f, -1.0f, 0.0f, 0.0f};        // xyz = normalized direction/normal, w = float(LightType)
    Float4 color_intensity{1.0f, 1.0f, 1.0f, 1.0f};  // xyz = linear color, w = intensity
    Float4 spot_area_params{0.9f, 0.7f, 2.0f, 1.0f}; // Spot: (cos_inner, cos_outer, 0, 0), Area: (width, height, 0, 0)
    Float4 area_right{1.0f, 0.0f, 0.0f, -1.0f};      // xyz = area right axis, w = shadow atlas base slot (<0 if none)
    Float4 area_up{0.0f, 1.0f, 0.0f, 0.002f};        // xyz = area up axis, w = shadow bias
};
static_assert(sizeof(GpuLightData) == 96);

// Matches GLSL std430 ClusterHeader (16 bytes)
struct alignas(16) GpuClusterHeader {
    uint32_t offset = 0u;
    uint32_t count = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuClusterHeader) == 16);

// View-space axis-aligned bounding box for one froxel cluster
struct alignas(16) ClusterAabb {
    Float4 min_pt{0.0f, 0.0f, 0.0f, 0.0f};
    Float4 max_pt{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(sizeof(ClusterAabb) == 32);

// Dedicated Lighting UBO (matches GLSL std140 LightingUBO)
struct alignas(16) GpuLightingUniforms {
    Mat4 csm_view_proj[kMaxCascades]{};
    Float4 csm_splits{8.0f, 24.0f, 70.0f, 200.0f};   // view-space far distance for cascades 0..3
    Mat4 local_shadow_vp[kMaxLocalShadowSlots]{};
    Float4 local_shadow_uv[kMaxLocalShadowSlots]{};  // xy = atlas uv offset, zw = atlas uv scale
    Float4 fog_params{0.0f, 0.15f, 0.0f, 1.0f};      // x=density, y=height_falloff, z=start_dist, w=ibl_intensity
    Float4 fog_color{0.55f, 0.65f, 0.78f, 0.95f};    // xyz=fog_color, w=max_opacity
    Float4 cluster_params{0.1f, 500.0f, 16.0f, 9.0f};// x=near_z, y=far_z, z=grid_x, w=grid_y
    uint32_t cluster_z = kClusterZ;
    uint32_t light_count = 0u;
    uint32_t csm_enabled = 1u;
    uint32_t ibl_enabled = 1u;
    uint32_t local_shadow_count = 0u;
    uint32_t csm_shadow_res = 1024u;
    uint32_t atlas_shadow_res = kLocalShadowAtlasSize;
    float tex_lod_bias = 0.0f;
};
static_assert(sizeof(GpuLightingUniforms) % 16 == 0);

// ============================================================================
// Pure-CPU Lighting Math (0 SDL3 / 0 Vulkan Dependencies)
// ============================================================================

struct CsmCascadeData {
    std::array<Mat4, kMaxCascades> view_proj{};
    std::array<Frustum, kMaxCascades> frustums{};
    std::array<float, kMaxCascades> splits{};
    std::array<float, kMaxCascades> world_texel_sizes{};
};

struct LocalShadowSlotDesc {
    uint32_t slot = 0u;
    uint32_t light_index = 0u;
    uint32_t tile_x = 0u;
    uint32_t tile_y = 0u;
    uint32_t tile_size = kLocalShadowTileSize;
    Mat4 view_proj{Mat4::identity()};
    Float4 uv_rect{0.0f, 0.0f, 0.25f, 0.25f}; // xy = offset, zw = scale
};

struct FrameLightingExtract {
    std::vector<GpuLightData> lights;
    std::vector<LocalShadowSlotDesc> local_shadows;
    ecs::EnvironmentComponent environment{};
    bool has_environment = false;
};

// Practical Split Scheme (PSSM): blends logarithmic and linear split distances.
[[nodiscard]] std::array<float, kMaxCascades> compute_pssm_splits(
    float near_z,
    float far_z,
    float lambda = 0.65f) noexcept;

// Computes 4-cascade directional CSM light-space view-projection matrices with
// rotationally invariant frustum bounding spheres and exact texel-grid snapping.
[[nodiscard]] CsmCascadeData compute_csm_cascades(
    const Mat4& cam_view,
    const Mat4& cam_proj,
    float near_z,
    float far_z,
    Vec3 sun_dir,
    uint32_t shadow_res = 1024u,
    float lambda = 0.65f,
    float max_shadow_dist = 200.0f) noexcept;

// Computes perspective light-space view-projection matrix for a shadow-casting spot light.
[[nodiscard]] Mat4 compute_spot_shadow_matrix(
    Vec3 pos,
    Vec3 dir,
    float outer_cone_deg,
    float range,
    float near_z = 0.1f) noexcept;

// Computes the 6 cubemap-face light-space view-projection matrices (+X,-X,+Y,-Y,+Z,-Z)
// for a shadow-casting point light (90-degree square FOV per face).
[[nodiscard]] std::array<Mat4, 6> compute_point_shadow_matrices(
    Vec3 pos,
    float range,
    float near_z = 0.1f) noexcept;

// Selects cube face index in [0..5] (+X,-X,+Y,-Y,+Z,-Z) for a world vector (frag - light_pos).
[[nodiscard]] uint32_t select_point_shadow_face(Vec3 light_to_frag) noexcept;

// Computes the view-space AABB of froxel (cx, cy, cz) in the 16x9x24 exponential cluster grid.
[[nodiscard]] ClusterAabb compute_cluster_view_aabb(
    uint32_t cx,
    uint32_t cy,
    uint32_t cz,
    const Mat4& inv_proj,
    float near_z,
    float far_z) noexcept;

// Maps positive view-space linear depth (`-view_pos.z`) into Z slice [0, kClusterZ - 1].
[[nodiscard]] uint32_t cluster_depth_slice(
    float linear_depth,
    float near_z,
    float far_z) noexcept;

// Exact geometric AABB tests in view space for clustered light culling.
[[nodiscard]] bool sphere_intersects_aabb(
    Vec3 center,
    float radius,
    Vec3 aabb_min,
    Vec3 aabb_max) noexcept;

[[nodiscard]] bool cone_intersects_aabb(
    Vec3 apex,
    Vec3 dir,
    float range,
    float outer_cone_rad,
    Vec3 aabb_min,
    Vec3 aabb_max) noexcept;

[[nodiscard]] bool light_intersects_cluster_aabb(
    const GpuLightData& light,
    const Mat4& view,
    const ClusterAabb& aabb) noexcept;

// Pure-CPU reference implementation of the 16x9x24 Clustered Forward+ assignment.
void assign_lights_to_clusters_cpu(
    const Mat4& view,
    const Mat4& inv_proj,
    float near_z,
    float far_z,
    std::span<const GpuLightData> lights,
    std::vector<GpuClusterHeader>& out_headers,
    std::vector<uint32_t>& out_indices);

// Smooth windowed inverse-square attenuation (finite at d=0, exact 0 for d >= range).
[[nodiscard]] float smooth_distance_attenuation(float dist, float range) noexcept;

// Smooth angular spotlight cone falloff between cos(inner) and cos(outer).
[[nodiscard]] float spot_cone_attenuation(
    Vec3 light_to_point_dir,
    Vec3 spot_dir,
    float cos_inner,
    float cos_outer) noexcept;

// Representative-point projection onto a rectangular area light clamped to [-w/2, w/2] x [-h/2, h/2].
[[nodiscard]] Vec3 eval_area_light_representative_point(
    Vec3 surface_pos,
    Vec3 reflect_dir,
    Vec3 light_pos,
    Vec3 light_normal,
    Vec3 light_right,
    Vec3 light_up,
    float width,
    float height) noexcept;

// Analytical exponential height fog factor in [0, max_opacity].
[[nodiscard]] float eval_exponential_height_fog(
    Vec3 cam_pos,
    Vec3 world_pos,
    float density,
    float height_falloff,
    float start_dist,
    float max_opacity = 0.95f) noexcept;

// Extracts all Point/Spot/Area lights, local shadow atlas allocations, and EnvironmentComponent from ECS.
// When `camera_relative` is true, each light resolves its double-precision world coordinate (preferring
// WorldCoordComponent / ancestor WorldCoordComponent) and subtracts `cam_world_m` in double precision
// BEFORE narrowing to float32 and constructing local shadow matrices!
void extract_world_lighting(const ecs::World& world,
                            FrameLightingExtract& out,
                            bool camera_relative = false,
                            WorldCoord3 cam_world_m = WorldCoord3::zero(),
                            WorldCoord3 world_origin_m = WorldCoord3::zero());

// Builds an orthonormal (right, up, normal) basis from an arbitrary area-light normal & hint axes.
void orthonormalize_area_light_basis(Vec3& normal, Vec3& right, Vec3& up) noexcept;

} // namespace stratum::render
