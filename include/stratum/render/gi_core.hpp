#pragma once

#include "stratum/core/math.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::render {

// ============================================================================
// Rank 26 Shared CPU / GPU Dynamic Diffuse GI (Voxel-Card DDGI) Constants
// ============================================================================

inline constexpr uint32_t kDdgiVoxelDimX = 64u;
inline constexpr uint32_t kDdgiVoxelDimY = 32u;
inline constexpr uint32_t kDdgiVoxelDimZ = 64u;
inline constexpr uint32_t kDdgiVoxelFaces = 6u; // +X, -X, +Y, -Y, +Z, -Z
inline constexpr uint32_t kDdgiVoxelCount = kDdgiVoxelDimX * kDdgiVoxelDimY * kDdgiVoxelDimZ;
inline constexpr uint32_t kDdgiVoxelCardCount = kDdgiVoxelCount * kDdgiVoxelFaces;

inline constexpr uint32_t kDdgiDefaultProbesX = 16u;
inline constexpr uint32_t kDdgiDefaultProbesY = 6u;
inline constexpr uint32_t kDdgiDefaultProbesZ = 16u;
inline constexpr uint32_t kDdgiMaxProbesPerAxis = 32u;

inline constexpr uint32_t kDdgiIrradianceRes = 8u;
inline constexpr uint32_t kDdgiIrradianceBorder = 1u;
inline constexpr uint32_t kDdgiIrradianceTile = kDdgiIrradianceRes + 2u * kDdgiIrradianceBorder; // 10

inline constexpr uint32_t kDdgiVisibilityRes = 16u;
inline constexpr uint32_t kDdgiVisibilityBorder = 1u;
inline constexpr uint32_t kDdgiVisibilityTile = kDdgiVisibilityRes + 2u * kDdgiVisibilityBorder; // 18

inline constexpr uint32_t kDdgiRaysPerProbe = 64u;

struct DdgiVolumeConfig {
    Float3 volume_min{-16.0f, -0.25f, -16.0f};
    Float3 volume_max{16.0f, 11.75f, 16.0f};
    uint32_t probe_count_x = kDdgiDefaultProbesX;
    uint32_t probe_count_y = kDdgiDefaultProbesY;
    uint32_t probe_count_z = kDdgiDefaultProbesZ;
    float hysteresis = 0.80f;
    float irradiance_intensity = 1.0f;
    float sky_intensity = 1.0f;
    float normal_bias = 0.22f;
    float view_bias = 0.14f;
    float visibility_sharpness = 32.0f;
    float max_relocation_frac = 0.42f;
    float multi_bounce_weight = 0.40f;
    bool enable_relocation = true;
    bool enable_multi_bounce = true;

    constexpr bool operator==(const DdgiVolumeConfig&) const = default;
};

struct DdgiGpuStats {
    uint32_t probe_count = 0u;
    uint32_t rays_per_probe = kDdgiRaysPerProbe;
    uint32_t voxelized_instances = 0u;
    uint32_t voxelized_triangles = 0u;
    uint32_t volume_frame_count = 0u;
    bool active = false;
};

// Matches GLSL std140 DdgiUBO (176 bytes = 11 * vec4)
struct alignas(16) GpuDdgiUniforms {
    Float4 grid_origin_enabled{0.0f, 0.0f, 0.0f, 0.0f};       // xyz = probe grid origin, w = float(enabled)
    Float4 probe_spacing_intensity{2.0f, 2.0f, 2.0f, 1.0f};   // xyz = probe spacing, w = irradiance_intensity
    Float4 voxel_min_bias{-16.0f, -1.5f, -16.0f, 0.22f};      // xyz = voxel volume min, w = normal_bias
    Float4 voxel_size_view_bias{32.0f, 16.0f, 32.0f, 0.14f};  // xyz = voxel volume size, w = view_bias
    Float4 params0{0.80f, 32.0f, 1.0f, 0.40f};                // x=hysteresis, y=vis_sharpness, z=sky_int, w=multi_bounce
    Float4 params1{4.0f, 0.42f, 1.0f, 1.0f};                  // x=max_vis_dist, y=max_reloc_frac, z=reloc_on, w=reset_flag
    Float4 ray_rotation_quat{0.0f, 0.0f, 0.0f, 1.0f};         // xyzw = unit quat rotating Fibonacci sphere
    uint32_t probe_counts[4]{16u, 6u, 16u, 1536u};            // x, y, z, total_probes
    uint32_t voxel_dims[4]{kDdgiVoxelDimX, kDdgiVoxelDimY, kDdgiVoxelDimZ, 0u}; // x, y, z, total_tris
    uint32_t atlas_dims[4]{960u, 160u, 1728u, 288u};          // irr_w, irr_h, vis_w, vis_h
    uint32_t flags_and_counts[4]{0u, 0u, kDdgiRaysPerProbe, 0u}; // enabled, frame_idx, rays_per_probe, inst_count
};
static_assert(sizeof(GpuDdgiUniforms) == 176);
static_assert(sizeof(GpuDdgiUniforms) % 16 == 0);

// Matches GLSL std430 GpuDdgiVoxelInstance (80 bytes = 5 * vec4)
struct alignas(16) GpuDdgiVoxelInstance {
    float model_rows[12]{};
    uint32_t index_offset = 0u;
    uint32_t tri_count = 0u;
    int32_t vertex_offset = 0;
    uint32_t material_id = 0u;
    uint32_t tri_prefix_end = 0u;
    uint32_t flags = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuDdgiVoxelInstance) == 80);

// ============================================================================
// Pure-CPU DDGI Math (0 Vulkan / 0 SDL3 Dependencies)
// ============================================================================

// Octahedral unit-vector encoding/decoding mapping S^2 <-> [-1, 1]^2.
[[nodiscard]] Float2 oct_encode(Vec3 dir) noexcept;
[[nodiscard]] Vec3 oct_decode(Float2 oct) noexcept;

// Maps interior texel coordinates (x, y) in [0, interior_res - 1]^2 to [-1, 1]^2.
[[nodiscard]] Float2 oct_texel_to_coord(uint32_t x, uint32_t y, uint32_t interior_res) noexcept;

// Maps any tile texel (tx, ty) in [0, interior_res + 1]^2 to its exact octahedral source
// interior texel (sx, sy) in [1, interior_res]^2 (identity for interior, wrapped mirror for border).
void oct_border_source_texel(uint32_t tx,
                             uint32_t ty,
                             uint32_t interior_res,
                             uint32_t& out_sx,
                             uint32_t& out_sy) noexcept;

// Computes normalized [0, 1]^2 atlas UV for probe (px, py, pz) and unit direction `dir`.
[[nodiscard]] Float2 ddgi_probe_atlas_uv(uint32_t px,
                                         uint32_t py,
                                         uint32_t pz,
                                         uint32_t count_x,
                                         uint32_t count_y,
                                         uint32_t count_z,
                                         Vec3 dir,
                                         uint32_t interior_res) noexcept;

// Deterministic spherical Fibonacci ray direction for ray index `index` of `count`.
[[nodiscard]] Vec3 fibonacci_sphere_dir(uint32_t index, uint32_t count = kDdgiRaysPerProbe) noexcept;

// Deterministic quasi-random SO(3) rotation quaternion per frame for temporal ray stratification.
[[nodiscard]] Quat ddgi_frame_ray_rotation(uint32_t frame_index) noexcept;

// Rotates a 3D vector by unit quaternion q.
[[nodiscard]] Vec3 ddgi_rotate_dir(Quat q, Vec3 v) noexcept;

// Evaluates one-sided Chebyshev visibility probability P(t >= dist) with leak-crushing power.
[[nodiscard]] float evaluate_chebyshev_visibility(float dist,
                                                  float mean_dist,
                                                  float mean_dist_sq) noexcept;

// Computes clamped DDGI probe relocation offset and active flag from traced probe rays.
// Negative ray distances encode backface hits (probe inside or touching geometry).
struct ProbeRelocationResult {
    Vec3 new_offset{0.0f, 0.0f, 0.0f};
    bool active = true;
};

[[nodiscard]] ProbeRelocationResult compute_probe_relocation(
    Vec3 current_offset,
    Vec3 probe_spacing,
    float max_reloc_frac,
    std::span<const Vec3> ray_dirs,
    std::span<const float> ray_dists) noexcept;

// Builds GPU uniform block from DdgiVolumeConfig with full NaN/Inf sanitization.
[[nodiscard]] GpuDdgiUniforms build_ddgi_uniforms(
    const DdgiVolumeConfig& cfg,
    bool enabled,
    uint32_t frame_index,
    bool reset_history,
    uint32_t instance_count,
    uint32_t total_tris) noexcept;

// Computes exact closest point on triangle (v0, v1, v2) to query point p.
[[nodiscard]] Vec3 closest_point_on_triangle(Vec3 p, Vec3 v0, Vec3 v1, Vec3 v2) noexcept;

// ============================================================================
// Pure-CPU 6-Card 3D Surface Radiance Voxel Grid & 1-Bounce DDGI Reference
// ============================================================================

struct VoxelRayHit {
    bool hit = false;
    bool backface = false;
    float dist = 0.0f;
    Vec3 radiance{0.0f, 0.0f, 0.0f};
};

class CpuRadianceVoxelGrid {
public:
    CpuRadianceVoxelGrid() = default;
    ~CpuRadianceVoxelGrid();

    CpuRadianceVoxelGrid(const CpuRadianceVoxelGrid&) = delete;
    CpuRadianceVoxelGrid& operator=(const CpuRadianceVoxelGrid&) = delete;
    CpuRadianceVoxelGrid(CpuRadianceVoxelGrid&& other) noexcept;
    CpuRadianceVoxelGrid& operator=(CpuRadianceVoxelGrid&& other) noexcept;

    void init(Float3 volume_min,
              Float3 volume_max,
              uint32_t dim_x = kDdgiVoxelDimX,
              uint32_t dim_y = kDdgiVoxelDimY,
              uint32_t dim_z = kDdgiVoxelDimZ);
    void clear() noexcept;
    void shutdown() noexcept;

    void voxelize_triangle(Vec3 v0,
                           Vec3 v1,
                           Vec3 v2,
                           Vec3 face_radiance,
                           bool double_sided = false) noexcept;

    // Convenience helper to voxelize an axis-aligned solid box with per-face radiance
    // ordered (+X, -X, +Y, -Y, +Z, -Z).
    void voxelize_box(Vec3 box_min,
                      Vec3 box_max,
                      const std::array<Vec3, 6>& face_radiance) noexcept;

    void finalize() noexcept;

    [[nodiscard]] VoxelRayHit trace_ray_dda(Vec3 origin, Vec3 dir, float max_dist) const noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return cards_ != nullptr; }
    [[nodiscard]] uint32_t dim_x() const noexcept { return dim_x_; }
    [[nodiscard]] uint32_t dim_y() const noexcept { return dim_y_; }
    [[nodiscard]] uint32_t dim_z() const noexcept { return dim_z_; }
    [[nodiscard]] uint32_t occupied_voxel_count() const noexcept;
    [[nodiscard]] Float3 volume_min() const noexcept { return volume_min_; }
    [[nodiscard]] Float3 volume_max() const noexcept { return volume_max_; }
    [[nodiscard]] Vec3 voxel_size() const noexcept { return voxel_size_; }

private:
    struct CardAccum {
        float r = 0.0f;
        float g = 0.0f;
        float b = 0.0f;
        float w = 0.0f;
    };

    Float3 volume_min_{-16.0f, -1.5f, -16.0f};
    Float3 volume_max_{16.0f, 14.5f, 16.0f};
    Vec3 voxel_size_{0.5f, 0.5f, 0.5f};
    uint32_t dim_x_ = 0u;
    uint32_t dim_y_ = 0u;
    uint32_t dim_z_ = 0u;
    size_t card_alloc_bytes_ = 0u;
    size_t occ_alloc_bytes_ = 0u;
    CardAccum* cards_ = nullptr; // Tracked via MemoryTag::Render
    uint8_t* occ_ = nullptr;     // Tracked via MemoryTag::Render
};

class CpuDdgiVolume {
public:
    CpuDdgiVolume() = default;
    ~CpuDdgiVolume();

    CpuDdgiVolume(const CpuDdgiVolume&) = delete;
    CpuDdgiVolume& operator=(const CpuDdgiVolume&) = delete;
    CpuDdgiVolume(CpuDdgiVolume&& other) noexcept;
    CpuDdgiVolume& operator=(CpuDdgiVolume&& other) noexcept;

    void init(const DdgiVolumeConfig& cfg);
    void reset_history() noexcept;
    void shutdown() noexcept;

    // Traces 64 rotated Fibonacci rays/probe through `voxels`, updates octahedral irradiance
    // (8x8 + 1px border) & Chebyshev visibility (16x16 + 1px border) atlases with adaptive
    // hysteresis and probe relocation.
    void update_from_voxels(const CpuRadianceVoxelGrid& voxels,
                            Vec3 sky_radiance,
                            uint32_t frame_index);

    // Samples geometry-aware DDGI irradiance at `world_pos` with normal/view bias,
    // backface weighting, probe relocation, and Chebyshev visibility leak rejection.
    [[nodiscard]] Vec3 sample_irradiance(Vec3 world_pos, Vec3 normal, Vec3 view_dir) const noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return irr_atlas_ != nullptr; }
    [[nodiscard]] const DdgiVolumeConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] uint32_t probe_count() const noexcept {
        return cfg_.probe_count_x * cfg_.probe_count_y * cfg_.probe_count_z;
    }
    [[nodiscard]] Vec3 probe_world_position(uint32_t px, uint32_t py, uint32_t pz) const noexcept;
    [[nodiscard]] Float4 probe_offset_state(uint32_t px, uint32_t py, uint32_t pz) const noexcept;
    [[nodiscard]] Float4 sample_irradiance_atlas_bilinear(Float2 uv) const noexcept;
    [[nodiscard]] Float2 sample_visibility_atlas_bilinear(Float2 uv) const noexcept;
    [[nodiscard]] Float4 irradiance_texel(uint32_t x, uint32_t y) const noexcept;
    [[nodiscard]] Float2 visibility_texel(uint32_t x, uint32_t y) const noexcept;
    [[nodiscard]] uint32_t irr_width() const noexcept { return irr_w_; }
    [[nodiscard]] uint32_t irr_height() const noexcept { return irr_h_; }
    [[nodiscard]] uint32_t vis_width() const noexcept { return vis_w_; }
    [[nodiscard]] uint32_t vis_height() const noexcept { return vis_h_; }

private:
    DdgiVolumeConfig cfg_{};
    Vec3 grid_origin_{0.0f, 0.0f, 0.0f};
    Vec3 probe_spacing_{2.0f, 2.0f, 2.0f};
    uint32_t irr_w_ = 0u;
    uint32_t irr_h_ = 0u;
    uint32_t vis_w_ = 0u;
    uint32_t vis_h_ = 0u;
    bool has_history_ = false;

    size_t irr_bytes_ = 0u;
    size_t vis_bytes_ = 0u;
    size_t pdata_bytes_ = 0u;
    Float4* irr_atlas_ = nullptr;   // Tracked via MemoryTag::Render (sqrt-encoded irradiance)
    Float2* vis_atlas_ = nullptr;   // Tracked via MemoryTag::Render (mean, mean2)
    Float4* probe_data_ = nullptr;  // Tracked via MemoryTag::Render (offset.xyz, active)
};

} // namespace stratum::render
