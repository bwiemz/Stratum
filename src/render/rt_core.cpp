#include "stratum/render/rt_core.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>

namespace stratum::render {

namespace {

[[nodiscard]] uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    if (a <= 1ULL) {
        return v;
    }
    return ((v + a - 1ULL) / a) * a;
}

[[nodiscard]] float sanitize_finite(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

[[nodiscard]] bool intersect_aabb(Vec3 origin,
                                  Vec3 inv_dir,
                                  const Float3& bmin,
                                  const Float3& bmax,
                                  float t_min,
                                  float t_max,
                                  float& out_t_near) noexcept {
    const float tx0 = (bmin.x - origin.x) * inv_dir.x;
    const float tx1 = (bmax.x - origin.x) * inv_dir.x;
    float t0 = std::max(t_min, std::min(tx0, tx1));
    float t1 = std::min(t_max, std::max(tx0, tx1));

    const float ty0 = (bmin.y - origin.y) * inv_dir.y;
    const float ty1 = (bmax.y - origin.y) * inv_dir.y;
    t0 = std::max(t0, std::min(ty0, ty1));
    t1 = std::min(t1, std::max(ty0, ty1));

    const float tz0 = (bmin.z - origin.z) * inv_dir.z;
    const float tz1 = (bmax.z - origin.z) * inv_dir.z;
    t0 = std::max(t0, std::min(tz0, tz1));
    t1 = std::min(t1, std::max(tz0, tz1));

    out_t_near = t0;
    return t1 >= t0;
}

void expand_bounds(Float3& bmin, Float3& bmax, Vec3 p) noexcept {
    bmin.x = std::min(bmin.x, p.x);
    bmin.y = std::min(bmin.y, p.y);
    bmin.z = std::min(bmin.z, p.z);
    bmax.x = std::max(bmax.x, p.x);
    bmax.y = std::max(bmax.y, p.y);
    bmax.z = std::max(bmax.z, p.z);
}

[[nodiscard]] Vec3 tri_centroid(const CpuRtTriangle& t) noexcept {
    return (t.v0 + t.v1 + t.v2) * (1.0f / 3.0f);
}

} // namespace

// ============================================================================
// SBT Layout Calculator
// ============================================================================

SbtLayoutInfo compute_sbt_layout(uint32_t handle_size,
                                 uint32_t handle_alignment,
                                 uint32_t base_alignment,
                                 uint32_t raygen_count,
                                 uint32_t miss_count,
                                 uint32_t hit_count,
                                 uint32_t callable_count,
                                 uint32_t raygen_record_extra_bytes,
                                 uint32_t miss_record_extra_bytes,
                                 uint32_t hit_record_extra_bytes,
                                 uint32_t callable_record_extra_bytes) noexcept {
    SbtLayoutInfo out{};
    const bool h_pow2 = (handle_alignment != 0u) && ((handle_alignment & (handle_alignment - 1u)) == 0u);
    const bool b_pow2 = (base_alignment != 0u) && ((base_alignment & (base_alignment - 1u)) == 0u);
    if (handle_size == 0u || !h_pow2 || !b_pow2 || raygen_count == 0u) {
        return out;
    }

    const uint64_t h_align = static_cast<uint64_t>(handle_alignment);
    const uint64_t b_align = static_cast<uint64_t>(base_alignment);

    out.handle_size = handle_size;
    out.handle_alignment = handle_alignment;
    out.base_alignment = base_alignment;

    // VUID-vkCmdTraceRaysKHR-size-04023: pRaygenShaderBindingTable->size MUST equal stride
    // and its deviceAddress must be aligned to shaderGroupBaseAlignment.
    const uint64_t rg_rec = static_cast<uint64_t>(handle_size) + raygen_record_extra_bytes;
    const uint64_t rg_stride = align_up_u64(rg_rec, std::max(h_align, b_align));
    out.raygen.offset = 0ULL;
    out.raygen.stride = rg_stride;
    out.raygen.size = rg_stride * raygen_count;
    out.raygen.count = raygen_count;

    uint64_t cursor = align_up_u64(out.raygen.offset + out.raygen.size, b_align);

    if (miss_count > 0u) {
        const uint64_t m_rec = static_cast<uint64_t>(handle_size) + miss_record_extra_bytes;
        const uint64_t m_stride = align_up_u64(m_rec, h_align);
        out.miss.offset = cursor;
        out.miss.stride = m_stride;
        out.miss.size = m_stride * miss_count;
        out.miss.count = miss_count;
        cursor = align_up_u64(out.miss.offset + out.miss.size, b_align);
    }

    if (hit_count > 0u) {
        const uint64_t h_rec = static_cast<uint64_t>(handle_size) + hit_record_extra_bytes;
        const uint64_t h_stride = align_up_u64(h_rec, h_align);
        out.hit.offset = cursor;
        out.hit.stride = h_stride;
        out.hit.size = h_stride * hit_count;
        out.hit.count = hit_count;
        cursor = align_up_u64(out.hit.offset + out.hit.size, b_align);
    }

    if (callable_count > 0u) {
        const uint64_t c_rec = static_cast<uint64_t>(handle_size) + callable_record_extra_bytes;
        const uint64_t c_stride = align_up_u64(c_rec, h_align);
        out.callable.offset = cursor;
        out.callable.stride = c_stride;
        out.callable.size = c_stride * callable_count;
        out.callable.count = callable_count;
        cursor = align_up_u64(out.callable.offset + out.callable.size, b_align);
    }

    out.total_bytes = cursor;
    out.valid = (out.total_bytes > 0ULL);
    return out;
}

// ============================================================================
// Transform & Instance Packing Helpers
// ============================================================================

void pack_rt_transform_3x4(const Mat4& model, float out_matrix[3][4]) noexcept {
    out_matrix[0][0] = model.cols[0].x;
    out_matrix[0][1] = model.cols[1].x;
    out_matrix[0][2] = model.cols[2].x;
    out_matrix[0][3] = model.cols[3].x;

    out_matrix[1][0] = model.cols[0].y;
    out_matrix[1][1] = model.cols[1].y;
    out_matrix[1][2] = model.cols[2].y;
    out_matrix[1][3] = model.cols[3].y;

    out_matrix[2][0] = model.cols[0].z;
    out_matrix[2][1] = model.cols[1].z;
    out_matrix[2][2] = model.cols[2].z;
    out_matrix[2][3] = model.cols[3].z;
}

void pack_rt_transform_3x4(const float model_rows[12], float out_matrix[3][4]) noexcept {
    std::memcpy(out_matrix[0], &model_rows[0], 4u * sizeof(float));
    std::memcpy(out_matrix[1], &model_rows[4], 4u * sizeof(float));
    std::memcpy(out_matrix[2], &model_rows[8], 4u * sizeof(float));
}

void compute_normal_matrix_rows(const float model_rows[12], float out_normal_rows[12]) noexcept {
    // Upper 3x3 M (row-major):
    // [ a b c ]
    // [ d e f ]
    // [ g h i ]
    // Cofactor matrix C = transpose(adj(M)) = det(M) * transpose(inv(M)).
    // Dividing by det(M) gives exact inverse-transpose (preserves orientation for det < 0 too).
    const float a = model_rows[0], b = model_rows[1], c = model_rows[2];
    const float d = model_rows[4], e = model_rows[5], f = model_rows[6];
    const float g = model_rows[8], h = model_rows[9], i = model_rows[10];

    const float c00 = e * i - f * h;
    const float c01 = -(d * i - f * g);
    const float c02 = d * h - e * g;

    const float c10 = -(b * i - c * h);
    const float c11 = a * i - c * g;
    const float c12 = -(a * h - b * g);

    const float c20 = b * f - c * e;
    const float c21 = -(a * f - c * d);
    const float c22 = a * e - b * d;

    const float det = a * c00 + b * c01 + c * c02;
    if (!std::isfinite(det) || std::abs(det) < 1e-12f) {
        out_normal_rows[0] = 1.0f; out_normal_rows[1] = 0.0f; out_normal_rows[2] = 0.0f; out_normal_rows[3] = 0.0f;
        out_normal_rows[4] = 0.0f; out_normal_rows[5] = 1.0f; out_normal_rows[6] = 0.0f; out_normal_rows[7] = 0.0f;
        out_normal_rows[8] = 0.0f; out_normal_rows[9] = 0.0f; out_normal_rows[10] = 1.0f; out_normal_rows[11] = 0.0f;
        return;
    }

    const float inv_det = 1.0f / det;
    out_normal_rows[0] = c00 * inv_det; out_normal_rows[1] = c01 * inv_det; out_normal_rows[2] = c02 * inv_det; out_normal_rows[3] = 0.0f;
    out_normal_rows[4] = c10 * inv_det; out_normal_rows[5] = c11 * inv_det; out_normal_rows[6] = c12 * inv_det; out_normal_rows[7] = 0.0f;
    out_normal_rows[8] = c20 * inv_det; out_normal_rows[9] = c21 * inv_det; out_normal_rows[10] = c22 * inv_det; out_normal_rows[11] = 0.0f;
}

uint32_t pack_rt_custom_index_and_mask(uint32_t custom_index, uint8_t mask) noexcept {
    return (custom_index & 0x00FFFFFFu) | (static_cast<uint32_t>(mask) << 24u);
}

uint32_t pack_rt_sbt_offset_and_flags(uint32_t sbt_offset, uint8_t flags) noexcept {
    return (sbt_offset & 0x00FFFFFFu) | (static_cast<uint32_t>(flags) << 24u);
}

GpuRtUniforms build_rt_uniforms(const RtQualityConfig& cfg,
                                uint32_t enabled_flags,
                                uint32_t tlas_instances,
                                uint32_t frame_index,
                                uint32_t width,
                                uint32_t height,
                                uint32_t primary_local_light_idx,
                                float sky_intensity) noexcept {
    GpuRtUniforms u{};
    u.flags_and_samples[0] = enabled_flags;
    u.flags_and_samples[1] = std::clamp(cfg.shadow_samples, 1u, kRtMaxShadowSamples);
    u.flags_and_samples[2] = tlas_instances;
    u.flags_and_samples[3] = frame_index;

    u.shadow_params.x = std::clamp(sanitize_finite(cfg.sun_angular_radius_rad, 0.032f), 0.0f, 0.35f);
    u.shadow_params.y = std::clamp(sanitize_finite(cfg.shadow_normal_bias, 0.025f), 0.001f, 0.5f);
    u.shadow_params.z = std::clamp(sanitize_finite(cfg.max_shadow_distance, 160.0f), 1.0f, 4096.0f);
    u.shadow_params.w = std::clamp(sanitize_finite(cfg.local_light_radius, 0.35f), 0.0f, 4.0f);

    u.refl_params.x = std::clamp(sanitize_finite(cfg.reflection_roughness_cutoff, 0.50f), 0.05f, 1.0f);
    u.refl_params.y = std::clamp(sanitize_finite(cfg.reflection_max_distance, 120.0f), 1.0f, 4096.0f);
    u.refl_params.z = std::clamp(sanitize_finite(cfg.reflection_intensity, 1.0f), 0.0f, 4.0f);
    u.refl_params.w = std::clamp(sanitize_finite(sky_intensity, 1.0f), 0.0f, 8.0f);

    u.denoise_params.x = std::clamp(sanitize_finite(cfg.denoise_sigma_depth, 0.08f), 0.002f, 2.0f);
    u.denoise_params.y = std::clamp(sanitize_finite(cfg.denoise_sigma_normal, 48.0f), 1.0f, 256.0f);
    u.denoise_params.z = 1.0f;
    u.denoise_params.w = (cfg.denoise_iterations > 0u) ? 1.0f : 0.0f;

    u.dims[0] = std::max(width, 1u);
    u.dims[1] = std::max(height, 1u);
    u.dims[2] = primary_local_light_idx;
    u.dims[3] = std::min(cfg.denoise_iterations, kRtMaxDenoiseIterations);
    return u;
}

// ============================================================================
// Pure-CPU Ray-Triangle, Sampling & BVH Reference Raytracer
// ============================================================================

bool intersect_ray_triangle(Vec3 origin,
                            Vec3 dir,
                            float t_min,
                            float t_max,
                            const CpuRtTriangle& tri,
                            float& out_t,
                            float& out_u,
                            float& out_v,
                            bool& out_front_face) noexcept {
    const Vec3 e1 = tri.v1 - tri.v0;
    const Vec3 e2 = tri.v2 - tri.v0;
    const Vec3 pvec = cross(dir, e2);
    const float det = dot(e1, pvec);
    if (std::abs(det) < 1e-8f) {
        return false;
    }

    const float inv_det = 1.0f / det;
    const Vec3 tvec = origin - tri.v0;
    const float u = dot(tvec, pvec) * inv_det;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }

    const Vec3 qvec = cross(tvec, e1);
    const float v = dot(dir, qvec) * inv_det;
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }

    const float t = dot(e2, qvec) * inv_det;
    if (t < t_min || t > t_max) {
        return false;
    }

    out_t = t;
    out_u = u;
    out_v = v;
    out_front_face = (det > 0.0f);
    return true;
}

void build_orthonormal_basis(Vec3 n, Vec3& out_t, Vec3& out_b) noexcept {
    const float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float b = n.x * n.y * a;
    out_t = Vec3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    out_b = Vec3(b, s + n.y * n.y * a, -n.y);
}

Float2 sample_concentric_disk(float u1, float u2) noexcept {
    const float sx = 2.0f * std::clamp(u1, 0.0f, 0.999999f) - 1.0f;
    const float sy = 2.0f * std::clamp(u2, 0.0f, 0.999999f) - 1.0f;
    if (sx == 0.0f && sy == 0.0f) {
        return Float2{0.0f, 0.0f};
    }
    constexpr float kPiOver4 = std::numbers::pi_v<float> * 0.25f;
    constexpr float kPiOver2 = std::numbers::pi_v<float> * 0.5f;
    float r = 0.0f;
    float theta = 0.0f;
    if (std::abs(sx) > std::abs(sy)) {
        r = sx;
        theta = kPiOver4 * (sy / sx);
    } else {
        r = sy;
        theta = kPiOver2 - kPiOver4 * (sx / sy);
    }
    return Float2{r * std::cos(theta), r * std::sin(theta)};
}

Vec3 sample_cone_direction(Vec3 center_dir,
                           float angular_radius_rad,
                           float u1,
                           float u2) noexcept {
    const Vec3 d = normalize(center_dir);
    if (angular_radius_rad <= 1e-6f) {
        return d;
    }
    Vec3 t, b;
    build_orthonormal_basis(d, t, b);
    const Float2 disk = sample_concentric_disk(u1, u2);
    const float tan_r = std::tan(std::clamp(angular_radius_rad, 0.0f, 0.75f));
    return normalize(d + (t * disk.x + b * disk.y) * tan_r);
}

Vec3 sample_ggx_reflection(Vec3 N,
                           Vec3 V,
                           float roughness,
                           float u1,
                           float u2) noexcept {
    const Vec3 n = normalize(N);
    const Vec3 v = normalize(V);
    const float r = std::clamp(roughness, 0.0f, 1.0f);
    if (r <= 0.04f) {
        return normalize(n * (2.0f * dot(n, v)) - v);
    }

    const float a = r * r;
    const float a2 = a * a;
    const float phi = 2.0f * std::numbers::pi_v<float> * std::clamp(u1, 0.0f, 0.999999f);
    const float xi = std::clamp(u2, 0.0f, 0.999999f);
    const float cos_theta = std::sqrt(std::max(0.0f, (1.0f - xi) / (1.0f + (a2 - 1.0f) * xi)));
    const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));

    Vec3 t, b;
    build_orthonormal_basis(n, t, b);
    const Vec3 H = normalize(t * (std::cos(phi) * sin_theta) +
                             b * (std::sin(phi) * sin_theta) +
                             n * cos_theta);
    Vec3 R = normalize(H * (2.0f * dot(H, v)) - v);
    if (dot(R, n) <= 0.0f) {
        R = normalize(n * (2.0f * dot(n, v)) - v);
    }
    return R;
}

CpuBvh::~CpuBvh() {
    clear();
}

CpuBvh::CpuBvh(CpuBvh&& other) noexcept
    : nodes_(other.nodes_),
      tris_(other.tris_),
      node_count_(other.node_count_),
      tri_count_(other.tri_count_),
      node_bytes_(other.node_bytes_),
      tri_bytes_(other.tri_bytes_) {
    other.nodes_ = nullptr;
    other.tris_ = nullptr;
    other.node_count_ = 0u;
    other.tri_count_ = 0u;
    other.node_bytes_ = 0u;
    other.tri_bytes_ = 0u;
}

CpuBvh& CpuBvh::operator=(CpuBvh&& other) noexcept {
    if (this != &other) {
        clear();
        nodes_ = other.nodes_;
        tris_ = other.tris_;
        node_count_ = other.node_count_;
        tri_count_ = other.tri_count_;
        node_bytes_ = other.node_bytes_;
        tri_bytes_ = other.tri_bytes_;
        other.nodes_ = nullptr;
        other.tris_ = nullptr;
        other.node_count_ = 0u;
        other.tri_count_ = 0u;
        other.node_bytes_ = 0u;
        other.tri_bytes_ = 0u;
    }
    return *this;
}

void CpuBvh::clear() noexcept {
    if (nodes_) {
        tracked_free(nodes_, node_bytes_, MemoryTag::Render);
        nodes_ = nullptr;
    }
    if (tris_) {
        tracked_free(tris_, tri_bytes_, MemoryTag::Render);
        tris_ = nullptr;
    }
    node_count_ = 0u;
    tri_count_ = 0u;
    node_bytes_ = 0u;
    tri_bytes_ = 0u;
}

void CpuBvh::build(std::span<const CpuRtTriangle> triangles) {
    clear();
    if (triangles.empty()) {
        return;
    }

    tri_count_ = static_cast<uint32_t>(triangles.size());
    tri_bytes_ = static_cast<size_t>(tri_count_) * sizeof(CpuRtTriangle);
    tris_ = static_cast<CpuRtTriangle*>(tracked_alloc(tri_bytes_, alignof(CpuRtTriangle), MemoryTag::Render));

    std::vector<uint32_t> order(tri_count_);
    for (uint32_t i = 0u; i < tri_count_; ++i) {
        order[i] = i;
    }

    std::vector<BvhNode> temp_nodes;
    temp_nodes.reserve(static_cast<size_t>(tri_count_) * 2u);

    auto build_dfs = [&](auto& self, uint32_t start, uint32_t count) -> uint32_t {
        const uint32_t node_idx = static_cast<uint32_t>(temp_nodes.size());
        temp_nodes.push_back(BvhNode{});

        Float3 bmin{std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
        Float3 bmax{-std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max()};
        Float3 cmin = bmin;
        Float3 cmax = bmax;

        for (uint32_t i = 0u; i < count; ++i) {
            const CpuRtTriangle& tr = triangles[order[start + i]];
            expand_bounds(bmin, bmax, tr.v0);
            expand_bounds(bmin, bmax, tr.v1);
            expand_bounds(bmin, bmax, tr.v2);
            const Vec3 c = tri_centroid(tr);
            expand_bounds(cmin, cmax, c);
        }

        temp_nodes[node_idx].bmin = bmin;
        temp_nodes[node_idx].bmax = bmax;

        if (count <= 4u) {
            temp_nodes[node_idx].left_or_first = start;
            temp_nodes[node_idx].count = count;
            return node_idx;
        }

        const float ex = cmax.x - cmin.x;
        const float ey = cmax.y - cmin.y;
        const float ez = cmax.z - cmin.z;
        int axis = 0;
        float max_ext = ex;
        if (ey > max_ext) { axis = 1; max_ext = ey; }
        if (ez > max_ext) { axis = 2; max_ext = ez; }

        if (max_ext < 1e-6f) {
            temp_nodes[node_idx].left_or_first = start;
            temp_nodes[node_idx].count = count;
            return node_idx;
        }

        const float mid = (axis == 0) ? (0.5f * (cmin.x + cmax.x))
                        : (axis == 1) ? (0.5f * (cmin.y + cmax.y))
                                      : (0.5f * (cmin.z + cmax.z));

        auto* begin_ptr = order.data() + start;
        auto* end_ptr = order.data() + start + count;
        auto* split_ptr = std::partition(begin_ptr, end_ptr, [&](uint32_t ti) {
            const Vec3 c = tri_centroid(triangles[ti]);
            const float val = (axis == 0) ? c.x : ((axis == 1) ? c.y : c.z);
            return val < mid;
        });

        uint32_t left_count = static_cast<uint32_t>(split_ptr - begin_ptr);
        if (left_count == 0u || left_count == count) {
            left_count = count / 2u;
        }

        (void)self(self, start, left_count); // left child is always node_idx + 1
        const uint32_t right_idx = self(self, start + left_count, count - left_count);
        temp_nodes[node_idx].left_or_first = right_idx;
        temp_nodes[node_idx].count = 0u;
        return node_idx;
    };

    (void)build_dfs(build_dfs, 0u, tri_count_);

    // Write reordered triangles directly into tris_ so leaf [first, first+count) is contiguous
    for (uint32_t i = 0u; i < tri_count_; ++i) {
        tris_[i] = triangles[order[i]];
    }

    node_count_ = static_cast<uint32_t>(temp_nodes.size());
    node_bytes_ = static_cast<size_t>(node_count_) * sizeof(BvhNode);
    nodes_ = static_cast<BvhNode*>(tracked_alloc(node_bytes_, alignof(BvhNode), MemoryTag::Render));
    std::memcpy(nodes_, temp_nodes.data(), node_bytes_);
}

CpuRayHit CpuBvh::trace_closest(Vec3 origin, Vec3 dir, float t_min, float t_max) const noexcept {
    CpuRayHit best{};
    if (!is_built() || length_sq(dir) < 1e-12f) {
        return best;
    }

    const Vec3 d = normalize(dir);
    const Vec3 inv_d(
        std::abs(d.x) > 1e-8f ? (1.0f / d.x) : ((d.x >= 0.0f) ? 1e30f : -1e30f),
        std::abs(d.y) > 1e-8f ? (1.0f / d.y) : ((d.y >= 0.0f) ? 1e30f : -1e30f),
        std::abs(d.z) > 1e-8f ? (1.0f / d.z) : ((d.z >= 0.0f) ? 1e30f : -1e30f));

    float closest_t = t_max;
    uint32_t stack[64];
    uint32_t sp = 0u;
    float root_near = 0.0f;
    if (!intersect_aabb(origin, inv_d, nodes_[0].bmin, nodes_[0].bmax, t_min, closest_t, root_near)) {
        return best;
    }
    stack[sp++] = 0u;

    while (sp > 0u) {
        const uint32_t idx = stack[--sp];
        const BvhNode& node = nodes_[idx];
        if (node.count > 0u) {
            for (uint32_t i = 0u; i < node.count; ++i) {
                const uint32_t ti = node.left_or_first + i;
                const CpuRtTriangle& tr = tris_[ti];
                float t = 0.0f, u = 0.0f, v = 0.0f;
                bool ff = true;
                if (intersect_ray_triangle(origin, d, t_min, closest_t, tr, t, u, v, ff)) {
                    closest_t = t;
                    best.hit = true;
                    best.front_face = ff;
                    best.t = t;
                    best.u = u;
                    best.v = v;
                    best.position = origin + d * t;
                    const float w = 1.0f - u - v;
                    Vec3 interp_n = tr.n0 * w + tr.n1 * u + tr.n2 * v;
                    if (length_sq(interp_n) < 1e-10f) {
                        interp_n = cross(tr.v1 - tr.v0, tr.v2 - tr.v0);
                    }
                    best.normal = normalize(interp_n);
                    best.triangle_index = ti;
                    best.material_id = tr.material_id;
                    best.instance_id = tr.instance_id;
                }
            }
        } else {
            const uint32_t left_i = idx + 1u;
            const uint32_t right_i = node.left_or_first;
            float t_left = 0.0f, t_right = 0.0f;
            const bool hit_l = intersect_aabb(origin, inv_d, nodes_[left_i].bmin, nodes_[left_i].bmax, t_min, closest_t, t_left);
            const bool hit_r = intersect_aabb(origin, inv_d, nodes_[right_i].bmin, nodes_[right_i].bmax, t_min, closest_t, t_right);
            if (hit_l && hit_r) {
                if (t_left <= t_right) {
                    if (sp < 64u) stack[sp++] = right_i;
                    if (sp < 64u) stack[sp++] = left_i;
                } else {
                    if (sp < 64u) stack[sp++] = left_i;
                    if (sp < 64u) stack[sp++] = right_i;
                }
            } else if (hit_l) {
                if (sp < 64u) stack[sp++] = left_i;
            } else if (hit_r) {
                if (sp < 64u) stack[sp++] = right_i;
            }
        }
    }

    return best;
}

bool CpuBvh::trace_any_hit(Vec3 origin, Vec3 dir, float t_min, float t_max) const noexcept {
    if (!is_built() || length_sq(dir) < 1e-12f) {
        return false;
    }

    const Vec3 d = normalize(dir);
    const Vec3 inv_d(
        std::abs(d.x) > 1e-8f ? (1.0f / d.x) : ((d.x >= 0.0f) ? 1e30f : -1e30f),
        std::abs(d.y) > 1e-8f ? (1.0f / d.y) : ((d.y >= 0.0f) ? 1e30f : -1e30f),
        std::abs(d.z) > 1e-8f ? (1.0f / d.z) : ((d.z >= 0.0f) ? 1e30f : -1e30f));

    uint32_t stack[64];
    uint32_t sp = 0u;
    float root_near = 0.0f;
    if (!intersect_aabb(origin, inv_d, nodes_[0].bmin, nodes_[0].bmax, t_min, t_max, root_near)) {
        return false;
    }
    stack[sp++] = 0u;

    while (sp > 0u) {
        const uint32_t idx = stack[--sp];
        const BvhNode& node = nodes_[idx];
        if (node.count > 0u) {
            for (uint32_t i = 0u; i < node.count; ++i) {
                const CpuRtTriangle& tr = tris_[node.left_or_first + i];
                float t = 0.0f, u = 0.0f, v = 0.0f;
                bool ff = true;
                if (intersect_ray_triangle(origin, d, t_min, t_max, tr, t, u, v, ff)) {
                    return true;
                }
            }
        } else {
            const uint32_t left_i = idx + 1u;
            const uint32_t right_i = node.left_or_first;
            float tl = 0.0f, tr_n = 0.0f;
            if (intersect_aabb(origin, inv_d, nodes_[right_i].bmin, nodes_[right_i].bmax, t_min, t_max, tr_n)) {
                if (sp < 64u) stack[sp++] = right_i;
            }
            if (intersect_aabb(origin, inv_d, nodes_[left_i].bmin, nodes_[left_i].bmax, t_min, t_max, tl)) {
                if (sp < 64u) stack[sp++] = left_i;
            }
        }
    }
    return false;
}

float CpuBvh::eval_soft_shadow(Vec3 world_pos,
                               Vec3 normal,
                               Vec3 to_light_dir,
                               float angular_radius_rad,
                               uint32_t sample_count,
                               float normal_bias,
                               float max_dist) const noexcept {
    const uint32_t n = std::clamp(sample_count, 1u, 64u);
    const Vec3 N = normalize(normal);
    const Vec3 L = normalize(to_light_dir);
    if (dot(N, L) <= 0.0f) {
        return 0.0f;
    }
    const Vec3 origin = world_pos + N * normal_bias;

    // Vogel disk stratification for deterministic low-discrepancy cone sampling
    constexpr float kGoldenAngle = 2.39996322972865332f;
    uint32_t unoccluded = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        Vec3 ray_dir = L;
        if (angular_radius_rad > 1e-6f) {
            const float r = std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(n));
            const float theta = static_cast<float>(i) * kGoldenAngle;
            Vec3 t, b;
            build_orthonormal_basis(L, t, b);
            const float tan_r = std::tan(std::clamp(angular_radius_rad, 0.0f, 0.75f));
            ray_dir = normalize(L + (t * (r * std::cos(theta)) + b * (r * std::sin(theta))) * tan_r);
        }
        if (!trace_any_hit(origin, ray_dir, 1e-3f, max_dist)) {
            ++unoccluded;
        }
    }
    return static_cast<float>(unoccluded) / static_cast<float>(n);
}

Vec3 CpuBvh::eval_ggx_reflection(Vec3 world_pos,
                                 Vec3 normal,
                                 Vec3 view_dir,
                                 float roughness,
                                 float u1,
                                 float u2,
                                 std::span<const CpuRtMaterial> materials,
                                 Vec3 sun_to_light,
                                 Vec3 sun_radiance,
                                 Vec3 sky_radiance,
                                 float max_dist) const noexcept {
    const Vec3 N = normalize(normal);
    const Vec3 V = normalize(view_dir);
    const Vec3 R = sample_ggx_reflection(N, V, roughness, u1, u2);
    const Vec3 origin = world_pos + N * 0.015f;

    const CpuRayHit h = trace_closest(origin, R, 1e-3f, max_dist);
    if (!h.hit) {
        return sky_radiance;
    }

    CpuRtMaterial mat{};
    if (h.material_id < materials.size()) {
        mat = materials[h.material_id];
    }

    const Vec3 hit_n = h.front_face ? h.normal : (-h.normal);
    const Vec3 L = normalize(sun_to_light);
    const float ndotl = std::max(dot(hit_n, L), 0.0f);
    float vis = 1.0f;
    if (ndotl > 0.0f) {
        vis = trace_any_hit(h.position + hit_n * 0.015f, L, 1e-3f, max_dist) ? 0.0f : 1.0f;
    }

    const Vec3 diff = mat.albedo * (1.0f / std::numbers::pi_v<float>) * (sun_radiance * (ndotl * vis) + sky_radiance * 0.35f);
    return diff + mat.emissive;
}

} // namespace stratum::render
