#pragma once

#include "stratum/core/math.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::render {

// ============================================================================
// Rank 29 Hardware Ray Tracing Configuration, Stats & Shared GPU Structs
// (Pure-CPU header: 0 Vulkan / 0 SDL3 dependencies)
// ============================================================================

inline constexpr uint32_t kRtMaxShadowSamples = 16u;
inline constexpr uint32_t kRtMaxDenoiseIterations = 5u;
inline constexpr uint32_t kRtFlagShadows = 1u << 0u;
inline constexpr uint32_t kRtFlagReflections = 1u << 1u;
inline constexpr uint32_t kRtFlagGi = 1u << 2u;
inline constexpr uint32_t kRtFlagHasTlas = 1u << 3u;

struct RtQualityConfig {
    uint32_t shadow_samples = 4u;             // Multi-sample soft penumbra rays per pixel
    float sun_angular_radius_rad = 0.032f;    // ~1.83 deg sun cone for crisp soft penumbra
    float local_light_radius = 0.35f;         // Finite local light sphere radius (meters)
    float shadow_normal_bias = 0.025f;        // Ray origin normal offset to prevent self-intersection
    float max_shadow_distance = 160.0f;       // Max sun shadow trace distance
    float reflection_roughness_cutoff = 0.50f;// Surfaces rougher than this skip RT reflections
    float reflection_max_distance = 120.0f;   // Max reflection ray distance
    float reflection_intensity = 1.0f;        // Reflection composite multiplier
    uint32_t denoise_iterations = 3u;         // À-Trous edge-aware filter passes (steps 1, 2, 4...)
    float denoise_sigma_depth = 0.08f;        // Relative depth edge-stopping weight
    float denoise_sigma_normal = 48.0f;       // Normal dot-power edge-stopping weight
    bool enable_blas_compaction = true;       // Compact static BLASes via COMPACTED_SIZE query

    constexpr bool operator==(const RtQualityConfig&) const = default;
};

struct RtGpuStats {
    bool active = false;
    bool has_acceleration_structure = false;
    bool has_ray_query = false;
    bool has_ray_tracing_pipeline = false;
    bool rt_shadows_active = false;
    bool rt_reflections_active = false;
    bool rt_gi_active = false;
    uint32_t blas_count = 0u;
    uint32_t dynamic_blas_count = 0u;
    uint32_t blas_refits_last_frame = 0u;
    uint32_t tlas_instances = 0u;
    uint64_t compacted_blas_bytes = 0ULL;
    uint64_t uncompacted_blas_bytes = 0ULL;
    uint64_t sbt_bytes = 0ULL;
};

// Matches GLSL std140 RtUBO (80 bytes = 5 * vec4)
struct alignas(16) GpuRtUniforms {
    uint32_t flags_and_samples[4]{0u, 4u, 0u, 0u};   // x=flags, y=shadow_samples, z=tlas_instances, w=frame_index
    Float4 shadow_params{0.032f, 0.025f, 160.0f, 0.35f}; // x=sun_ang_rad, y=normal_bias, z=max_dist, w=local_rad
    Float4 refl_params{0.50f, 120.0f, 1.0f, 1.0f};   // x=rough_cutoff, y=max_dist, z=intensity, w=sky_intensity
    Float4 denoise_params{0.08f, 48.0f, 1.0f, 1.0f}; // x=sigma_depth, y=sigma_normal, z=sigma_luma, w=strength
    uint32_t dims[4]{1280u, 720u, 0u, 0u};           // x=width, y=height, z=primary_local_light_idx (UINT32_MAX=none), w=denoise_iters
};
static_assert(sizeof(GpuRtUniforms) == 80);
static_assert(sizeof(GpuRtUniforms) % 16 == 0);

// Matches GLSL std430 GpuRtInstanceDesc (64 bytes = 4 * vec4)
// Indexed in RT closest-hit & ray-query shaders via gl_InstanceCustomIndexEXT / rayQueryGetIntersectionInstanceCustomIndexEXT.
struct alignas(16) GpuRtInstanceDesc {
    float normal_rows[12]{}; // 3x4 row-major inverse-transpose normal matrix (w unused/0)
    uint32_t index_offset = 0u;
    int32_t vertex_offset = 0;
    uint32_t material_id = 0u;
    uint32_t flags = 0u;     // bit 0: cast_shadows, bit 1: double_sided, bit 2: has_vt
};
static_assert(sizeof(GpuRtInstanceDesc) == 64);

// ============================================================================
// Pure-CPU SBT Alignment & Stride Calculator
// ============================================================================

struct SbtRegionLayout {
    uint64_t offset = 0ULL;
    uint64_t stride = 0ULL;
    uint64_t size = 0ULL;
    uint32_t count = 0u;
};

struct SbtLayoutInfo {
    SbtRegionLayout raygen{};
    SbtRegionLayout miss{};
    SbtRegionLayout hit{};
    SbtRegionLayout callable{};
    uint64_t total_bytes = 0ULL;
    uint32_t handle_size = 0u;
    uint32_t handle_alignment = 0u;
    uint32_t base_alignment = 0u;
    bool valid = false;
};

// Computes Vulkan-spec-compliant Shader Binding Table offsets, strides, and total byte size.
// Enforces:
//   - Every region base offset is a multiple of `base_alignment`.
//   - Every region stride is a multiple of `handle_alignment` (and raygen stride == raygen size, multiple of base_alignment).
//   - Optional inline shader-record data sizes are included per region.
[[nodiscard]] SbtLayoutInfo compute_sbt_layout(uint32_t handle_size,
                                               uint32_t handle_alignment,
                                               uint32_t base_alignment,
                                               uint32_t raygen_count,
                                               uint32_t miss_count,
                                               uint32_t hit_count,
                                               uint32_t callable_count = 0u,
                                               uint32_t raygen_record_extra_bytes = 0u,
                                               uint32_t miss_record_extra_bytes = 0u,
                                               uint32_t hit_record_extra_bytes = 0u,
                                               uint32_t callable_record_extra_bytes = 0u) noexcept;

// ============================================================================
// Pure-CPU TLAS Instance & Transform Packing Helpers
// ============================================================================

// Packs column-major Mat4 into Khronos VkTransformMatrixKHR 3x4 row-major layout.
void pack_rt_transform_3x4(const Mat4& model, float out_matrix[3][4]) noexcept;

// Packs Stratum 3x4 row-major float[12] into Khronos VkTransformMatrixKHR float[3][4].
void pack_rt_transform_3x4(const float model_rows[12], float out_matrix[3][4]) noexcept;

// Computes exact inverse-transpose 3x3 normal matrix from 3x4 model rows and packs into
// 3 padded float4 rows (12 floats, w=0). Falls back safely to identity on degenerate scale.
void compute_normal_matrix_rows(const float model_rows[12], float out_normal_rows[12]) noexcept;

// Packs 24-bit custom index (bits 0..23) + 8-bit visibility mask (bits 24..31).
[[nodiscard]] uint32_t pack_rt_custom_index_and_mask(uint32_t custom_index, uint8_t mask) noexcept;

// Packs 24-bit SBT record offset (bits 0..23) + 8-bit geometry instance flags (bits 24..31).
[[nodiscard]] uint32_t pack_rt_sbt_offset_and_flags(uint32_t sbt_offset, uint8_t flags) noexcept;

// Builds sanitized GpuRtUniforms from RtQualityConfig.
[[nodiscard]] GpuRtUniforms build_rt_uniforms(const RtQualityConfig& cfg,
                                              uint32_t enabled_flags,
                                              uint32_t tlas_instances,
                                              uint32_t frame_index,
                                              uint32_t width,
                                              uint32_t height,
                                              uint32_t primary_local_light_idx,
                                              float sky_intensity) noexcept;

// ============================================================================
// Pure-CPU Reference BVH Raytracer (Möller-Trumbore, Shadow Rays, GGX Reflections)
// ============================================================================

struct CpuRtMaterial {
    Vec3 albedo{0.8f, 0.8f, 0.8f};
    Vec3 emissive{0.0f, 0.0f, 0.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
};

struct CpuRtTriangle {
    Vec3 v0{0.0f, 0.0f, 0.0f};
    Vec3 v1{0.0f, 0.0f, 0.0f};
    Vec3 v2{0.0f, 0.0f, 0.0f};
    Vec3 n0{0.0f, 1.0f, 0.0f};
    Vec3 n1{0.0f, 1.0f, 0.0f};
    Vec3 n2{0.0f, 1.0f, 0.0f};
    uint32_t material_id = 0u;
    uint32_t instance_id = 0u;
};

struct CpuRayHit {
    bool hit = false;
    bool front_face = true;
    float t = 0.0f;
    float u = 0.0f; // barycentric weight for v1
    float v = 0.0f; // barycentric weight for v2
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    uint32_t triangle_index = UINT32_MAX;
    uint32_t material_id = 0u;
    uint32_t instance_id = 0u;
};

// Exact Möller-Trumbore ray-triangle intersection.
[[nodiscard]] bool intersect_ray_triangle(Vec3 origin,
                                          Vec3 dir,
                                          float t_min,
                                          float t_max,
                                          const CpuRtTriangle& tri,
                                          float& out_t,
                                          float& out_u,
                                          float& out_v,
                                          bool& out_front_face) noexcept;

// Builds orthonormal tangent basis (T, B) around unit vector N (Frisvad/Duff branchless).
void build_orthonormal_basis(Vec3 n, Vec3& out_t, Vec3& out_b) noexcept;

// Concentric disk sample (Shirley-Chiu) mapping u in [0,1)^2 -> unit disk.
[[nodiscard]] Float2 sample_concentric_disk(float u1, float u2) noexcept;

// Generates jittered directional shadow ray within a cone of half-angle `angular_radius_rad`.
[[nodiscard]] Vec3 sample_cone_direction(Vec3 center_dir,
                                         float angular_radius_rad,
                                         float u1,
                                         float u2) noexcept;

// GGX microfacet importance-sampled reflection ray for incoming view vector `V` (surface -> eye)
// and surface normal `N`. Returns unit reflected direction `R` (guaranteed dot(R, N) > 0 when valid).
[[nodiscard]] Vec3 sample_ggx_reflection(Vec3 N,
                                         Vec3 V,
                                         float roughness,
                                         float u1,
                                         float u2) noexcept;

// Pure-CPU AABB BVH reference raytracer tracked via MemoryTracker (MemoryTag::Render).
class CpuBvh {
public:
    CpuBvh() = default;
    ~CpuBvh();

    CpuBvh(const CpuBvh&) = delete;
    CpuBvh& operator=(const CpuBvh&) = delete;
    CpuBvh(CpuBvh&& other) noexcept;
    CpuBvh& operator=(CpuBvh&& other) noexcept;

    void build(std::span<const CpuRtTriangle> triangles);
    void clear() noexcept;

    [[nodiscard]] CpuRayHit trace_closest(Vec3 origin,
                                          Vec3 dir,
                                          float t_min = 1e-4f,
                                          float t_max = 1e6f) const noexcept;

    [[nodiscard]] bool trace_any_hit(Vec3 origin,
                                     Vec3 dir,
                                     float t_min = 1e-4f,
                                     float t_max = 1e6f) const noexcept;

    // Multi-sample soft directional shadow visibility in [0, 1] (0 = full umbra, 1 = full sun).
    [[nodiscard]] float eval_soft_shadow(Vec3 world_pos,
                                         Vec3 normal,
                                         Vec3 to_light_dir,
                                         float angular_radius_rad,
                                         uint32_t sample_count,
                                         float normal_bias = 0.02f,
                                         float max_dist = 160.0f) const noexcept;

    // Traces a GGX reflection ray and shades the hit triangle with direct sun + emissive + sky fallback.
    [[nodiscard]] Vec3 eval_ggx_reflection(Vec3 world_pos,
                                           Vec3 normal,
                                           Vec3 view_dir,
                                           float roughness,
                                           float u1,
                                           float u2,
                                           std::span<const CpuRtMaterial> materials,
                                           Vec3 sun_to_light,
                                           Vec3 sun_radiance,
                                           Vec3 sky_radiance,
                                           float max_dist = 120.0f) const noexcept;

    [[nodiscard]] uint32_t triangle_count() const noexcept { return tri_count_; }
    [[nodiscard]] uint32_t node_count() const noexcept { return node_count_; }
    [[nodiscard]] bool is_built() const noexcept { return node_count_ > 0u && nodes_ != nullptr; }

private:
    struct BvhNode {
        Float3 bmin{0.0f, 0.0f, 0.0f};
        uint32_t left_or_first = 0u; // internal: left child index; leaf: first triangle index
        Float3 bmax{0.0f, 0.0f, 0.0f};
        uint32_t count = 0u;         // 0 = internal node (right = left + 1); >0 = leaf tri count
    };

    BvhNode* nodes_ = nullptr;
    CpuRtTriangle* tris_ = nullptr;
    uint32_t node_count_ = 0u;
    uint32_t tri_count_ = 0u;
    size_t node_bytes_ = 0u;
    size_t tri_bytes_ = 0u;
};

} // namespace stratum::render
