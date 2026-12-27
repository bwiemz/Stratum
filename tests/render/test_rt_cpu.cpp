#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/render/rt_core.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace stratum;
using namespace stratum::render;

STRATUM_TEST(rt_struct_sizes_and_uniform_sanitization) {
    STRATUM_EXPECT_EQ(sizeof(GpuRtUniforms), 80u);
    STRATUM_EXPECT_EQ(sizeof(GpuRtUniforms) % 16u, 0u);
    STRATUM_EXPECT_EQ(sizeof(GpuRtInstanceDesc), 64u);
    STRATUM_EXPECT_EQ(sizeof(GpuRtInstanceDesc) % 16u, 0u);

    RtQualityConfig bad{};
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    bad.shadow_samples = 999u;
    bad.sun_angular_radius_rad = kNan;
    bad.local_light_radius = -5.0f;
    bad.shadow_normal_bias = kInf;
    bad.max_shadow_distance = 0.0f;
    bad.reflection_roughness_cutoff = 9.0f;
    bad.reflection_max_distance = -1.0f;
    bad.reflection_intensity = kNan;
    bad.denoise_iterations = 99u;
    bad.denoise_sigma_depth = -2.0f;
    bad.denoise_sigma_normal = kInf;

    const GpuRtUniforms u = build_rt_uniforms(
        bad, kRtFlagShadows | kRtFlagReflections | kRtFlagHasTlas,
        42u, 7u, 0u, 0u, UINT32_MAX, kNan);

    STRATUM_EXPECT_EQ(u.flags_and_samples[0], kRtFlagShadows | kRtFlagReflections | kRtFlagHasTlas);
    STRATUM_EXPECT_EQ(u.flags_and_samples[1], kRtMaxShadowSamples);
    STRATUM_EXPECT_EQ(u.flags_and_samples[2], 42u);
    STRATUM_EXPECT_EQ(u.flags_and_samples[3], 7u);
    STRATUM_EXPECT_TRUE(std::isfinite(u.shadow_params.x) && u.shadow_params.x >= 0.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.shadow_params.y) && u.shadow_params.y > 0.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.shadow_params.z) && u.shadow_params.z >= 1.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.shadow_params.w) && u.shadow_params.w >= 0.0f);
    STRATUM_EXPECT_TRUE(u.refl_params.x >= 0.01f && u.refl_params.x <= 1.0f);
    STRATUM_EXPECT_TRUE(u.refl_params.y >= 1.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.refl_params.z) && u.refl_params.z >= 0.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.refl_params.w) && u.refl_params.w >= 0.0f);
    STRATUM_EXPECT_TRUE(u.denoise_params.x > 0.0f && std::isfinite(u.denoise_params.x));
    STRATUM_EXPECT_TRUE(u.denoise_params.y >= 1.0f && std::isfinite(u.denoise_params.y));
    STRATUM_EXPECT_EQ(u.dims[0], 1u);
    STRATUM_EXPECT_EQ(u.dims[1], 1u);
    STRATUM_EXPECT_EQ(u.dims[2], UINT32_MAX);
    STRATUM_EXPECT_EQ(u.dims[3], kRtMaxDenoiseIterations);
}

STRATUM_TEST(sbt_alignment_and_stride_calculation) {
    // 1. NVIDIA RTX PRO 4500 Blackwell properties (32, 32, 64)
    {
        const SbtLayoutInfo nv = compute_sbt_layout(32u, 32u, 64u, 1u, 1u, 1u, 0u);
        STRATUM_EXPECT_TRUE(nv.valid);
        STRATUM_EXPECT_EQ(nv.raygen.offset, 0ULL);
        STRATUM_EXPECT_EQ(nv.raygen.stride, 64ULL);
        STRATUM_EXPECT_EQ(nv.raygen.size, 64ULL); // VUID: raygen.size == raygen.stride
        STRATUM_EXPECT_EQ(nv.miss.offset, 64ULL);
        STRATUM_EXPECT_EQ(nv.miss.stride, 32ULL);
        STRATUM_EXPECT_EQ(nv.miss.size, 32ULL);
        STRATUM_EXPECT_EQ(nv.hit.offset, 128ULL);
        STRATUM_EXPECT_EQ(nv.hit.stride, 32ULL);
        STRATUM_EXPECT_EQ(nv.hit.size, 32ULL);
        STRATUM_EXPECT_EQ(nv.callable.size, 0ULL);
        STRATUM_EXPECT_EQ(nv.total_bytes, 192ULL);
        STRATUM_EXPECT_EQ(nv.raygen.offset % 64ULL, 0ULL);
        STRATUM_EXPECT_EQ(nv.miss.offset % 64ULL, 0ULL);
        STRATUM_EXPECT_EQ(nv.hit.offset % 64ULL, 0ULL);
    }

    // 2. AMD RADV properties (32, 16, 32) with multiple records & inline payload bytes
    {
        const SbtLayoutInfo radv = compute_sbt_layout(32u, 16u, 32u, 1u, 2u, 3u, 1u, 0u, 8u, 16u, 4u);
        STRATUM_EXPECT_TRUE(radv.valid);
        STRATUM_EXPECT_EQ(radv.raygen.offset, 0ULL);
        STRATUM_EXPECT_EQ(radv.raygen.size, radv.raygen.stride);
        STRATUM_EXPECT_EQ(radv.raygen.stride, 32ULL);
        // Miss: 32 + 8 = 40 -> aligned to 16 = 48; 2 records = 96 bytes; offset = 32
        STRATUM_EXPECT_EQ(radv.miss.offset, 32ULL);
        STRATUM_EXPECT_EQ(radv.miss.stride, 48ULL);
        STRATUM_EXPECT_EQ(radv.miss.size, 96ULL);
        // Hit: offset = align_up(32 + 96 = 128, 32) = 128; stride = align_up(32 + 16 = 48, 16) = 48; size = 144
        STRATUM_EXPECT_EQ(radv.hit.offset, 128ULL);
        STRATUM_EXPECT_EQ(radv.hit.stride, 48ULL);
        STRATUM_EXPECT_EQ(radv.hit.size, 144ULL);
        // Callable: offset = align_up(128 + 144 = 272, 32) = 288; stride = align_up(32 + 4 = 36, 16) = 48; size = 48
        STRATUM_EXPECT_EQ(radv.callable.offset, 288ULL);
        STRATUM_EXPECT_EQ(radv.callable.stride, 48ULL);
        STRATUM_EXPECT_EQ(radv.callable.size, 48ULL);
        STRATUM_EXPECT_EQ(radv.callable.offset % 32ULL, 0ULL);
        STRATUM_EXPECT_TRUE(radv.total_bytes >= radv.callable.offset + radv.callable.size);
        STRATUM_EXPECT_EQ(radv.total_bytes % 32ULL, 0ULL);
    }

    // 3. Exotic hardware profile (handle=32, handle_align=64, base_align=128)
    {
        const SbtLayoutInfo ex = compute_sbt_layout(32u, 64u, 128u, 1u, 3u, 5u, 0u);
        STRATUM_EXPECT_TRUE(ex.valid);
        STRATUM_EXPECT_EQ(ex.raygen.offset % 128ULL, 0ULL);
        STRATUM_EXPECT_EQ(ex.raygen.size, ex.raygen.stride);
        STRATUM_EXPECT_EQ(ex.miss.offset % 128ULL, 0ULL);
        STRATUM_EXPECT_EQ(ex.miss.stride % 64ULL, 0ULL);
        STRATUM_EXPECT_EQ(ex.hit.offset % 128ULL, 0ULL);
        STRATUM_EXPECT_EQ(ex.hit.stride % 64ULL, 0ULL);
        STRATUM_EXPECT_TRUE(ex.miss.offset >= ex.raygen.offset + ex.raygen.size);
        STRATUM_EXPECT_TRUE(ex.hit.offset >= ex.miss.offset + ex.miss.size);
        STRATUM_EXPECT_TRUE(ex.total_bytes >= ex.hit.offset + ex.hit.size);
    }

    // 4. Invalid inputs cleanly rejected
    STRATUM_EXPECT_FALSE(compute_sbt_layout(0u, 32u, 64u, 1u, 1u, 1u).valid);
    STRATUM_EXPECT_FALSE(compute_sbt_layout(32u, 0u, 64u, 1u, 1u, 1u).valid);
    STRATUM_EXPECT_FALSE(compute_sbt_layout(32u, 32u, 0u, 1u, 1u, 1u).valid);
    STRATUM_EXPECT_FALSE(compute_sbt_layout(32u, 24u, 64u, 1u, 1u, 1u).valid); // non-pow2
    STRATUM_EXPECT_FALSE(compute_sbt_layout(32u, 32u, 48u, 1u, 1u, 1u).valid); // non-pow2
    STRATUM_EXPECT_FALSE(compute_sbt_layout(32u, 32u, 64u, 0u, 1u, 1u).valid); // 0 raygen
}

STRATUM_TEST(rt_transform_3x4_normal_matrix_and_instance_packing) {
    const Mat4 model = Mat4::translate(Vec3(3.5f, -2.0f, 7.25f)) *
                       Mat4::rotate(Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.7f)) *
                       Mat4::scale(Vec3(4.0f, 1.0f, 2.0f));

    float m34[3][4]{};
    pack_rt_transform_3x4(model, m34);

    // Verify transforming a local point via row-major 3x4 matches column-major Mat4 exactly
    const Vec3 p_local(1.25f, -0.5f, 2.0f);
    const Vec4 p_mat4 = model * Vec4(p_local.x, p_local.y, p_local.z, 1.0f);
    const Vec3 p_34(
        m34[0][0] * p_local.x + m34[0][1] * p_local.y + m34[0][2] * p_local.z + m34[0][3],
        m34[1][0] * p_local.x + m34[1][1] * p_local.y + m34[1][2] * p_local.z + m34[1][3],
        m34[2][0] * p_local.x + m34[2][1] * p_local.y + m34[2][2] * p_local.z + m34[2][3]);
    STRATUM_EXPECT_NEAR(p_34.x, p_mat4.x, 1e-5f);
    STRATUM_EXPECT_NEAR(p_34.y, p_mat4.y, 1e-5f);
    STRATUM_EXPECT_NEAR(p_34.z, p_mat4.z, 1e-5f);

    // Verify float[12] overload matches identically
    float rows12[12]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            rows12[r * 4 + c] = m34[r][c];
        }
    }
    float m34_b[3][4]{};
    pack_rt_transform_3x4(rows12, m34_b);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            STRATUM_EXPECT_NEAR(m34_b[r][c], m34[r][c], 1e-6f);
        }
    }

    // Verify inverse-transpose normal matrix preserves orthogonality under non-uniform scale
    float n_rows[12]{};
    compute_normal_matrix_rows(rows12, n_rows);
    const Vec3 t_local = normalize(Vec3(1.0f, 2.0f, -1.5f));
    const Vec3 n_local = normalize(Vec3(-2.0f, 1.0f, 0.0f)); // dot(t_local, n_local) == 0
    STRATUM_EXPECT_NEAR(dot(t_local, n_local), 0.0f, 1e-5f);

    const Vec3 t_world(
        m34[0][0] * t_local.x + m34[0][1] * t_local.y + m34[0][2] * t_local.z,
        m34[1][0] * t_local.x + m34[1][1] * t_local.y + m34[1][2] * t_local.z,
        m34[2][0] * t_local.x + m34[2][1] * t_local.y + m34[2][2] * t_local.z);
    const Vec3 n_world = normalize(Vec3(
        n_rows[0] * n_local.x + n_rows[1] * n_local.y + n_rows[2] * n_local.z,
        n_rows[4] * n_local.x + n_rows[5] * n_local.y + n_rows[6] * n_local.z,
        n_rows[8] * n_local.x + n_rows[9] * n_local.y + n_rows[10] * n_local.z));
    STRATUM_EXPECT_NEAR(dot(normalize(t_world), n_world), 0.0f, 1e-5f);

    // Degenerate zero-scale matrix must safely fall back to identity without NaNs
    const float zero_rows[12]{};
    float fallback_n[12]{};
    compute_normal_matrix_rows(zero_rows, fallback_n);
    STRATUM_EXPECT_NEAR(fallback_n[0], 1.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(fallback_n[5], 1.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(fallback_n[10], 1.0f, 1e-6f);

    // Bit-packing helpers (24-bit index + 8-bit mask/flags)
    const uint32_t cim = pack_rt_custom_index_and_mask(0x00123456u, 0xFFu);
    STRATUM_EXPECT_EQ(cim & 0x00FFFFFFu, 0x00123456u);
    STRATUM_EXPECT_EQ(cim >> 24u, 0xFFu);
    // Overflow beyond 24 bits is cleanly masked
    const uint32_t cim_trunc = pack_rt_custom_index_and_mask(0xAB123456u, 0x01u);
    STRATUM_EXPECT_EQ(cim_trunc & 0x00FFFFFFu, 0x00123456u);
    STRATUM_EXPECT_EQ(cim_trunc >> 24u, 0x01u);

    const uint32_t sof = pack_rt_sbt_offset_and_flags(0x00000003u, 0x05u);
    STRATUM_EXPECT_EQ(sof & 0x00FFFFFFu, 3u);
    STRATUM_EXPECT_EQ(sof >> 24u, 5u);
}

STRATUM_TEST(cpu_bvh_moller_trumbore_soft_shadow_and_ggx_reflection) {
    // 1. Direct Möller-Trumbore tests
    CpuRtTriangle tri{};
    tri.v0 = Vec3(-1.0f, 0.0f, -1.0f);
    tri.v1 = Vec3( 1.0f, 0.0f, -1.0f);
    tri.v2 = Vec3( 0.0f, 0.0f,  1.0f);
    tri.n0 = tri.n1 = tri.n2 = Vec3(0.0f, 1.0f, 0.0f);

    float t = 0.0f, u = 0.0f, v = 0.0f;
    bool front = false;
    // Ray from above (front face: normal is -Y for CCW in XZ? Let's verify cross(v1-v0, v2-v0))
    // e1 = (2,0,0), e2 = (1,0,2) -> cross(e1, e2) = (0, -4, 0), so flip v1/v2 for +Y CCW normal
    std::swap(tri.v1, tri.v2);
    STRATUM_EXPECT_TRUE(intersect_ray_triangle(Vec3(0.0f, 2.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f),
                                               1e-4f, 100.0f, tri, t, u, v, front));
    STRATUM_EXPECT_NEAR(t, 2.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(front);

    // Ray from below hits back face
    STRATUM_EXPECT_TRUE(intersect_ray_triangle(Vec3(0.0f, -2.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f),
                                               1e-4f, 100.0f, tri, t, u, v, front));
    STRATUM_EXPECT_NEAR(t, 2.0f, 1e-5f);
    STRATUM_EXPECT_FALSE(front);

    // Miss outside triangle
    STRATUM_EXPECT_FALSE(intersect_ray_triangle(Vec3(3.0f, 2.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f),
                                                1e-4f, 100.0f, tri, t, u, v, front));
    // Parallel ray misses
    STRATUM_EXPECT_FALSE(intersect_ray_triangle(Vec3(0.0f, 1.0f, 0.0f), Vec3(1.0f, 0.0f, 0.0f),
                                                1e-4f, 100.0f, tri, t, u, v, front));

    // 2. Sampling & ONB sanity
    for (Vec3 n : {Vec3(0.0f, 1.0f, 0.0f), Vec3(0.0f, 0.0f, -1.0f), normalize(Vec3(1.0f, -2.0f, 0.5f))}) {
        Vec3 T{}, B{};
        build_orthonormal_basis(n, T, B);
        STRATUM_EXPECT_NEAR(length(T), 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(length(B), 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(dot(n, T), 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(dot(n, B), 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(dot(T, B), 0.0f, 1e-5f);
    }

    // Mirror GGX limit: roughness == 0 -> exact mirror reflection R = 2*dot(N,V)*N - V
    {
        const Vec3 N(0.0f, 0.0f, 1.0f);
        const Vec3 V = normalize(Vec3(0.25f, 0.3f, 1.0f));
        const Vec3 R_exact = normalize(N * (2.0f * dot(N, V)) - V);
        const Vec3 R_ggx = sample_ggx_reflection(N, V, 0.0f, 0.37f, 0.81f);
        STRATUM_EXPECT_NEAR(dot(R_exact, R_ggx), 1.0f, 1e-4f);
    }

    // 3. Full CpuBvh scene: ground plane + overhead shadow blocker + off-screen behind-camera emissive arch
    {
        std::vector<CpuRtTriangle> tris;
        auto push_quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n, uint32_t mat_id, uint32_t inst_id) {
            CpuRtTriangle t0{a, b, c, n, n, n, mat_id, inst_id};
            CpuRtTriangle t1{a, c, d, n, n, n, mat_id, inst_id};
            tris.push_back(t0);
            tris.push_back(t1);
        };

        // Mat 0: Ground floor (y = 0, x/z in [-10, 10])
        push_quad(Vec3(-10.0f, 0.0f, -10.0f), Vec3(-10.0f, 0.0f, 10.0f),
                  Vec3( 10.0f, 0.0f,  10.0f), Vec3( 10.0f, 0.0f, -10.0f),
                  Vec3(0.0f, 1.0f, 0.0f), 0u, 0u);
        // Mat 1: Shadow blocker quad at y = 3.0, x in [-1.5, 1.5], z in [-1.5, 1.5]
        push_quad(Vec3(-1.5f, 3.0f, -1.5f), Vec3(-1.5f, 3.0f, 1.5f),
                  Vec3( 1.5f, 3.0f,  1.5f), Vec3( 1.5f, 3.0f, -1.5f),
                  Vec3(0.0f, 1.0f, 0.0f), 1u, 1u);
        // Mat 2: Vertical Mirror Wall at z = -2.0 facing +Z toward camera (at z = +4.0)
        push_quad(Vec3(-3.0f, 0.0f, -2.0f), Vec3(3.0f, 0.0f, -2.0f),
                  Vec3( 3.0f, 4.0f, -2.0f), Vec3(-3.0f, 4.0f, -2.0f),
                  Vec3(0.0f, 0.0f, 1.0f), 2u, 2u);
        // Mat 3: Bright emissive Magenta Portal Arch strictly BEHIND camera at z = +9.0 facing -Z!
        push_quad(Vec3(-4.0f, 0.0f, 9.0f), Vec3(-4.0f, 5.0f, 9.0f),
                  Vec3( 4.0f, 5.0f, 9.0f), Vec3( 4.0f, 0.0f, 9.0f),
                  Vec3(0.0f, 0.0f, -1.0f), 3u, 3u);

        CpuBvh bvh;
        bvh.build(tris);
        STRATUM_EXPECT_TRUE(bvh.is_built());
        STRATUM_EXPECT_EQ(bvh.triangle_count(), static_cast<uint32_t>(tris.size()));
        STRATUM_EXPECT_TRUE(bvh.node_count() >= 1u);

        // Move semantics test (verify zero double-free / leak)
        CpuBvh moved_bvh = std::move(bvh);
        STRATUM_EXPECT_FALSE(bvh.is_built());
        STRATUM_EXPECT_TRUE(moved_bvh.is_built());

        // Closest-hit onto vertical mirror wall from camera at (0, 2, +4) looking -Z
        const CpuRayHit mirror_hit = moved_bvh.trace_closest(Vec3(0.0f, 2.0f, 4.0f), Vec3(0.0f, 0.0f, -1.0f));
        STRATUM_EXPECT_TRUE(mirror_hit.hit);
        STRATUM_EXPECT_EQ(mirror_hit.material_id, 2u);
        STRATUM_EXPECT_NEAR(mirror_hit.t, 6.0f, 1e-4f);

        // Soft shadow penumbra gradient directly under blocker vs edge vs open sun (sun straight up +Y)
        const Vec3 sun_up(0.0f, 1.0f, 0.0f);
        const float vis_umbra = moved_bvh.eval_soft_shadow(
            Vec3(0.0f, 0.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f), sun_up, 0.12f, 16u);
        const float vis_penumbra = moved_bvh.eval_soft_shadow(
            Vec3(1.5f, 0.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f), sun_up, 0.12f, 16u);
        const float vis_lit = moved_bvh.eval_soft_shadow(
            Vec3(5.0f, 0.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f), sun_up, 0.12f, 16u);
        std::printf("  [Rank29-CPU] Soft shadow visibility: umbra=%.3f, penumbra=%.3f, lit=%.3f\n",
                    vis_umbra, vis_penumbra, vis_lit);
        STRATUM_EXPECT_NEAR(vis_umbra, 0.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(vis_penumbra > 0.15f && vis_penumbra < 0.85f);
        STRATUM_EXPECT_NEAR(vis_lit, 1.0f, 1e-4f);

        // GGX off-screen reflection from vertical mirror wall hits behind-camera magenta arch!
        const std::array<CpuRtMaterial, 4> mats = {{
            {{0.4f, 0.4f, 0.4f}, {0.0f, 0.0f, 0.0f}, 0.7f, 0.0f},
            {{0.5f, 0.5f, 0.5f}, {0.0f, 0.0f, 0.0f}, 0.5f, 0.0f},
            {{0.9f, 0.9f, 0.95f}, {0.0f, 0.0f, 0.0f}, 0.02f, 0.9f},
            {{1.0f, 0.1f, 0.8f}, {4.0f, 0.2f, 3.2f}, 0.3f, 0.0f},
        }};
        const Vec3 refl = moved_bvh.eval_ggx_reflection(
            mirror_hit.position, mirror_hit.normal, Vec3(0.0f, 0.0f, 1.0f),
            0.02f, 0.5f, 0.5f, mats, sun_up, Vec3(2.0f, 2.0f, 2.0f), Vec3(0.1f, 0.2f, 0.4f));
        std::printf("  [Rank29-CPU] Off-screen GGX reflection radiance: (%.2f, %.2f, %.2f)\n",
                    refl.x, refl.y, refl.z);
        STRATUM_EXPECT_TRUE(refl.x > 3.0f && refl.z > 2.5f && refl.y < 1.0f);

        moved_bvh.clear();
        STRATUM_EXPECT_FALSE(moved_bvh.is_built());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_rt_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
