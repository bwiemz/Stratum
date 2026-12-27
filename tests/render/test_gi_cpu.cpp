#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace stratum;
using namespace stratum::render;

STRATUM_TEST(ddgi_struct_sizes_and_uniform_sanitization) {
    STRATUM_EXPECT_EQ(sizeof(GpuDdgiUniforms), 176u);
    STRATUM_EXPECT_EQ(sizeof(GpuDdgiUniforms) % 16u, 0u);
    STRATUM_EXPECT_EQ(sizeof(GpuDdgiVoxelInstance), 80u);
    STRATUM_EXPECT_EQ(kDdgiVoxelDimX, 64u);
    STRATUM_EXPECT_EQ(kDdgiVoxelDimY, 32u);
    STRATUM_EXPECT_EQ(kDdgiVoxelDimZ, 64u);
    STRATUM_EXPECT_EQ(kDdgiIrradianceRes, 8u);
    STRATUM_EXPECT_EQ(kDdgiIrradianceTile, 10u);
    STRATUM_EXPECT_EQ(kDdgiVisibilityRes, 16u);
    STRATUM_EXPECT_EQ(kDdgiVisibilityTile, 18u);
    STRATUM_EXPECT_EQ(kDdgiRaysPerProbe, 64u);

    DdgiVolumeConfig bad{};
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    bad.volume_min = {kNan, -kInf, 0.0f};
    bad.volume_max = {-100.0f, kInf, kNan};
    bad.probe_count_x = 0u;
    bad.probe_count_y = 999u;
    bad.probe_count_z = 1u;
    bad.hysteresis = 5.0f;
    bad.irradiance_intensity = kNan;
    bad.normal_bias = -1.0f;
    bad.view_bias = kInf;
    bad.visibility_sharpness = 0.0f;
    bad.max_relocation_frac = 10.0f;
    bad.multi_bounce_weight = 5.0f;

    const GpuDdgiUniforms u = build_ddgi_uniforms(bad, true, 7u, true, 3u, 120u);
    STRATUM_EXPECT_EQ(u.probe_counts[0], 2u);
    STRATUM_EXPECT_EQ(u.probe_counts[1], kDdgiMaxProbesPerAxis);
    STRATUM_EXPECT_EQ(u.probe_counts[2], 2u);
    STRATUM_EXPECT_TRUE(std::isfinite(u.grid_origin_enabled.x));
    STRATUM_EXPECT_TRUE(std::isfinite(u.probe_spacing_intensity.w));
    STRATUM_EXPECT_TRUE(u.probe_spacing_intensity.x > 0.0f);
    STRATUM_EXPECT_TRUE(u.voxel_size_view_bias.x >= 1.0f);
    STRATUM_EXPECT_TRUE(u.params0.x >= 0.0f && u.params0.x <= 0.99f);
    STRATUM_EXPECT_TRUE(u.params0.y >= 1.0f);
    STRATUM_EXPECT_TRUE(u.params0.w <= 0.75f);
    STRATUM_EXPECT_EQ(u.flags_and_counts[0], 1u);
    STRATUM_EXPECT_EQ(u.flags_and_counts[1], 7u);
    STRATUM_EXPECT_EQ(u.flags_and_counts[2], kDdgiRaysPerProbe);
    STRATUM_EXPECT_EQ(u.flags_and_counts[3], 3u);
    STRATUM_EXPECT_EQ(u.voxel_dims[3], 120u);
}

STRATUM_TEST(octahedral_encode_decode_roundtrip_and_border_continuity) {
    const std::array<Vec3, 14> cardinal_dirs = {
        Vec3( 1.0f,  0.0f,  0.0f), Vec3(-1.0f,  0.0f,  0.0f),
        Vec3( 0.0f,  1.0f,  0.0f), Vec3( 0.0f, -1.0f,  0.0f),
        Vec3( 0.0f,  0.0f,  1.0f), Vec3( 0.0f,  0.0f, -1.0f),
        normalize(Vec3( 1.0f,  1.0f,  1.0f)), normalize(Vec3(-1.0f,  1.0f,  1.0f)),
        normalize(Vec3( 1.0f, -1.0f,  1.0f)), normalize(Vec3(-1.0f, -1.0f,  1.0f)),
        normalize(Vec3( 1.0f,  1.0f, -1.0f)), normalize(Vec3(-1.0f,  1.0f, -1.0f)),
        normalize(Vec3( 1.0f, -1.0f, -1.0f)), normalize(Vec3(-1.0f, -1.0f, -1.0f)),
    };

    for (const Vec3& d : cardinal_dirs) {
        const Float2 e = oct_encode(d);
        STRATUM_EXPECT_TRUE(e.x >= -1.0f && e.x <= 1.0f);
        STRATUM_EXPECT_TRUE(e.y >= -1.0f && e.y <= 1.0f);
        const Vec3 dec = oct_decode(e);
        STRATUM_EXPECT_NEAR(dot(d, dec), 1.0f, 1e-5f);
    }

    // 256 Fibonacci directions full roundtrip
    for (uint32_t i = 0u; i < 256u; ++i) {
        const Vec3 d = fibonacci_sphere_dir(i, 256u);
        const Float2 e = oct_encode(d);
        const Vec3 dec = oct_decode(e);
        STRATUM_EXPECT_NEAR(length(dec), 1.0f, 1e-5f);
        STRATUM_EXPECT_TRUE(dot(d, dec) > 0.99999f);
    }

    // Verify 1px border texel continuity for both 8x8 and 16x16 octahedral tiles
    for (uint32_t res : {kDdgiIrradianceRes, kDdgiVisibilityRes}) {
        const uint32_t tile = res + 2u;
        const float step = 2.0f / static_cast<float>(res);
        for (uint32_t ty = 0u; ty < tile; ++ty) {
            for (uint32_t tx = 0u; tx < tile; ++tx) {
                uint32_t sx = 0u;
                uint32_t sy = 0u;
                oct_border_source_texel(tx, ty, res, sx, sy);
                STRATUM_EXPECT_TRUE(sx >= 1u && sx <= res);
                STRATUM_EXPECT_TRUE(sy >= 1u && sy <= res);

                if (tx >= 1u && tx <= res && ty >= 1u && ty <= res) {
                    STRATUM_EXPECT_EQ(sx, tx);
                    STRATUM_EXPECT_EQ(sy, ty);
                    continue;
                }

                // Evaluate the wrapped direction of the virtual border texel center outside [-1,1]^2
                const float bx = -1.0f + (static_cast<float>(tx) - 0.5f) * step;
                const float by = -1.0f + (static_cast<float>(ty) - 0.5f) * step;
                const Vec3 src_dir = oct_decode(oct_texel_to_coord(sx - 1u, sy - 1u, res));

                // Folding a coordinate slightly past +/-1 mirrors the orthogonal axis across the seam
                auto fold_uv = [](float u, float v) -> Float2 {
                    if (u < -1.0f) { u = -2.0f - u; v = -v; }
                    else if (u > 1.0f) { u = 2.0f - u; v = -v; }
                    if (v < -1.0f) { v = -2.0f - v; u = -u; }
                    else if (v > 1.0f) { v = 2.0f - v; u = -u; }
                    return Float2{std::clamp(u, -1.0f, 1.0f), std::clamp(v, -1.0f, 1.0f)};
                };
                const Vec3 expected_dir = oct_decode(fold_uv(bx, by));
                STRATUM_EXPECT_TRUE(dot(src_dir, expected_dir) > 0.999f);
            }
        }
    }
}

STRATUM_TEST(fibonacci_sphere_and_frame_rotation_stratification) {
    Vec3 centroid = Vec3::zero();
    for (uint32_t i = 0u; i < kDdgiRaysPerProbe; ++i) {
        const Vec3 d = fibonacci_sphere_dir(i, kDdgiRaysPerProbe);
        STRATUM_EXPECT_NEAR(length(d), 1.0f, 1e-5f);
        centroid += d;
    }
    centroid *= (1.0f / static_cast<float>(kDdgiRaysPerProbe));
    STRATUM_EXPECT_TRUE(length(centroid) < 0.08f);

    const Quat r0 = ddgi_frame_ray_rotation(0u);
    const Quat r1 = ddgi_frame_ray_rotation(1u);
    const Quat r2 = ddgi_frame_ray_rotation(2u);
    const Quat r0_repeat = ddgi_frame_ray_rotation(0u);
    STRATUM_EXPECT_NEAR(r0.x, r0_repeat.x, 1e-6f);
    STRATUM_EXPECT_NEAR(r0.w, r0_repeat.w, 1e-6f);
    const Vec3 d0 = ddgi_rotate_dir(r0, Vec3(1.0f, 0.0f, 0.0f));
    const Vec3 d1 = ddgi_rotate_dir(r1, Vec3(1.0f, 0.0f, 0.0f));
    const Vec3 d2 = ddgi_rotate_dir(r2, Vec3(1.0f, 0.0f, 0.0f));
    STRATUM_EXPECT_NEAR(length(d0), 1.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(dot(d0, d1) < 0.99f);
    STRATUM_EXPECT_TRUE(dot(d1, d2) < 0.99f);
}

STRATUM_TEST(chebyshev_visibility_and_probe_relocation) {
    // Closer than mean blocker distance -> 1.0 full visibility
    STRATUM_EXPECT_NEAR(evaluate_chebyshev_visibility(0.8f, 1.5f, 2.25f), 1.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(evaluate_chebyshev_visibility(1.5f, 1.5f, 2.25f), 1.0f, 1e-6f);

    // Far behind a sharp wall (mean=1.0, var~0.01) -> Chebyshev sharply rejects leak
    const float v_behind_sharp = evaluate_chebyshev_visibility(2.2f, 1.0f, 1.01f);
    STRATUM_EXPECT_TRUE(v_behind_sharp < 0.005f);

    // Slightly behind a high-variance edge -> smooth partial visibility
    const float v_soft = evaluate_chebyshev_visibility(1.3f, 1.0f, 1.5f);
    STRATUM_EXPECT_TRUE(v_soft > 0.2f && v_soft < 1.0f);

    // Monotonic decay with distance behind occluder
    STRATUM_EXPECT_TRUE(evaluate_chebyshev_visibility(2.5f, 1.0f, 1.05f) <
                        evaluate_chebyshev_visibility(1.5f, 1.0f, 1.05f));

    // Probe relocation: probe inside geometry (>25% backfaces) pushes toward closest backface
    std::array<Vec3, kDdgiRaysPerProbe> dirs{};
    std::array<float, kDdgiRaysPerProbe> dists{};
    for (uint32_t i = 0u; i < kDdgiRaysPerProbe; ++i) {
        dirs[i] = fibonacci_sphere_dir(i, kDdgiRaysPerProbe);
        // Rays pointing +X hit backface at 0.2m; all others hit backface at 1.2m
        dists[i] = (dirs[i].x > 0.5f) ? -0.2f : -1.2f;
    }
    const ProbeRelocationResult inside = compute_probe_relocation(
        Vec3::zero(), Vec3(2.0f, 2.0f, 2.0f), 0.42f, dirs, dists);
    STRATUM_EXPECT_FALSE(inside.active); // 100% backfaces -> inactive until pushed out
    STRATUM_EXPECT_TRUE(inside.new_offset.x > 0.05f);
    STRATUM_EXPECT_TRUE(std::abs(inside.new_offset.x) <= 2.0f * 0.42f + 1e-5f);

    // Probe in open space stays active and relaxes cleanly
    for (uint32_t i = 0u; i < kDdgiRaysPerProbe; ++i) {
        dists[i] = 5.0f;
    }
    const ProbeRelocationResult open = compute_probe_relocation(
        Vec3(0.4f, 0.0f, 0.0f), Vec3(2.0f, 2.0f, 2.0f), 0.42f, dirs, dists);
    STRATUM_EXPECT_TRUE(open.active);
    STRATUM_EXPECT_TRUE(open.new_offset.x < 0.4f);
}

STRATUM_TEST(cpu_ddgi_bounce_convergence_leak_rejection_and_moving_occluder) {
    {
        DdgiVolumeConfig cfg{};
        cfg.volume_min = {-6.0f, 0.0f, -6.0f};
        cfg.volume_max = {6.0f, 6.0f, 6.0f};
        cfg.probe_count_x = 6u;
        cfg.probe_count_y = 4u;
        cfg.probe_count_z = 6u;
        cfg.hysteresis = 0.72f;
        cfg.irradiance_intensity = 1.0f;
        cfg.sky_intensity = 0.0f; // Dark closed room: 100% pure indirect geometry bounce
        cfg.normal_bias = 0.20f;
        cfg.view_bias = 0.12f;
        cfg.visibility_sharpness = 32.0f;
        cfg.enable_relocation = true;

        auto build_scene = [&](CpuRadianceVoxelGrid& grid, bool place_moving_blocker) {
            grid.clear();
            // Bright red left wall at x = -4.2 (only +X face emits/bounces red radiance)
            const std::array<Vec3, 6> red_wall = {
                Vec3(4.0f, 0.15f, 0.10f), // +X facing into Chamber A
                Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
            };
            grid.voxelize_box(Vec3(-4.6f, 0.0f, -4.5f), Vec3(-4.0f, 5.5f, 4.5f), red_wall);

            // Opaque central divider wall at x = 0.0 separating Chamber A (left) and Chamber B (right)
            const std::array<Vec3, 6> dark_wall = {
                Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
            };
            grid.voxelize_box(Vec3(-0.35f, 0.0f, -5.5f), Vec3(0.35f, 5.8f, 5.5f), dark_wall);

            // Neutral back wall & floor
            grid.voxelize_box(Vec3(-5.0f, 0.0f, -5.0f), Vec3(5.0f, 5.8f, -4.5f), dark_wall);
            grid.voxelize_box(Vec3(-5.0f, 0.0f, -5.0f), Vec3(5.0f, 0.3f, 5.0f), dark_wall);

            // Optional moving opaque occluder slab directly blocking the red wall inside Chamber A
            if (place_moving_blocker) {
                grid.voxelize_box(Vec3(-3.3f, 0.0f, -4.5f), Vec3(-2.7f, 5.5f, 4.5f), dark_wall);
            }
            grid.finalize();
        };

        CpuRadianceVoxelGrid voxels;
        voxels.init(cfg.volume_min, cfg.volume_max, kDdgiVoxelDimX, kDdgiVoxelDimY, kDdgiVoxelDimZ);
        build_scene(voxels, false);
        STRATUM_EXPECT_TRUE(voxels.occupied_voxel_count() > 200u);

        // Verify 6-card DDA hits lit red face from Chamber A and sees zero on dark side of divider
        const VoxelRayHit hit_red = voxels.trace_ray_dda(Vec3(-2.0f, 2.5f, 0.0f), Vec3(-1.0f, 0.0f, 0.0f), 10.0f);
        STRATUM_EXPECT_TRUE(hit_red.hit && !hit_red.backface);
        STRATUM_EXPECT_TRUE(hit_red.radiance.x > 3.0f && hit_red.radiance.y < 0.5f);

        const VoxelRayHit hit_div = voxels.trace_ray_dda(Vec3(2.0f, 2.5f, 0.0f), Vec3(-1.0f, 0.0f, 0.0f), 10.0f);
        STRATUM_EXPECT_TRUE(hit_div.hit && !hit_div.backface);
        STRATUM_EXPECT_NEAR(hit_div.radiance.x, 0.0f, 1e-4f);

        CpuDdgiVolume ddgi;
        ddgi.init(cfg);
        STRATUM_EXPECT_EQ(ddgi.probe_count(), 6u * 4u * 6u);

        // Converge 12 frames with static open Chamber A
        Vec3 prev_sample = Vec3::zero();
        float late_delta = 0.0f;
        const Vec3 target_pos_a(-1.5f, 2.5f, -4.3f);
        const Vec3 target_n(0.0f, 0.0f, 1.0f);
        const Vec3 view_dir(0.0f, 0.0f, 1.0f);

        for (uint32_t f = 0u; f < 12u; ++f) {
            ddgi.update_from_voxels(voxels, Vec3::zero(), f);
            const Vec3 cur = ddgi.sample_irradiance(target_pos_a, target_n, view_dir);
            if (f == 11u) {
                late_delta = length(cur - prev_sample);
            }
            prev_sample = cur;
        }

        // 1. Strong red indirect color bleed on neutral Chamber A back wall & smooth convergence
        const Vec3 irrad_a = ddgi.sample_irradiance(target_pos_a, target_n, view_dir);
        STRATUM_EXPECT_TRUE(irrad_a.x > 0.35f);
        STRATUM_EXPECT_TRUE(irrad_a.x > irrad_a.y * 4.0f);
        STRATUM_EXPECT_TRUE(irrad_a.x > irrad_a.z * 4.0f);
        STRATUM_EXPECT_TRUE(late_delta < irrad_a.x * 0.25f);

        // 2. Zero light leak behind opaque central divider into Chamber B
        const Vec3 target_pos_b(1.5f, 2.5f, -4.3f);
        const Vec3 irrad_b = ddgi.sample_irradiance(target_pos_b, target_n, view_dir);
        STRATUM_EXPECT_TRUE(irrad_b.x < irrad_a.x * 0.05f);
        STRATUM_EXPECT_TRUE(irrad_b.x < 0.02f);

        // 3. Moving occluder slides in front of red wall -> indirect shadow responds within 8 frames!
        build_scene(voxels, true);
        for (uint32_t f = 12u; f < 20u; ++f) {
            ddgi.update_from_voxels(voxels, Vec3::zero(), f);
        }
        const Vec3 irrad_a_occluded = ddgi.sample_irradiance(target_pos_a, target_n, view_dir);
        STRATUM_EXPECT_TRUE(irrad_a_occluded.x < irrad_a.x * 0.35f);
    }

    // 4. Zero memory leaks tracked by MemoryTracker
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_gi_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
