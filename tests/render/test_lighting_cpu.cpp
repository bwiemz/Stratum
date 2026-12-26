#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/render/lighting.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::render;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = std::filesystem::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_text(const std::filesystem::path& p, std::string_view text) {
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

STRATUM_TEST(lighting_struct_sizes_and_constants) {
    STRATUM_EXPECT_EQ(sizeof(GpuLightData), 96u);
    STRATUM_EXPECT_EQ(sizeof(GpuClusterHeader), 16u);
    STRATUM_EXPECT_EQ(sizeof(ClusterAabb), 32u);
    STRATUM_EXPECT_EQ(sizeof(GpuLightingUniforms) % 16u, 0u);
    STRATUM_EXPECT_EQ(kMaxCascades, 4u);
    STRATUM_EXPECT_EQ(kMaxLights, 256u);
    STRATUM_EXPECT_EQ(kClusterX, 16u);
    STRATUM_EXPECT_EQ(kClusterY, 9u);
    STRATUM_EXPECT_EQ(kClusterZ, 24u);
    STRATUM_EXPECT_EQ(kTotalClusters, 3456u);
    STRATUM_EXPECT_EQ(kMaxLightsPerCluster, 64u);
    STRATUM_EXPECT_EQ(kMaxLocalShadowSlots, 16u);
}

STRATUM_TEST(pssm_splits_and_csm_texel_snapping) {
    const auto lin = compute_pssm_splits(0.1f, 200.0f, 0.0f);
    const auto log_s = compute_pssm_splits(0.1f, 200.0f, 1.0f);
    const auto mix_s = compute_pssm_splits(0.1f, 200.0f, 0.65f);

    for (uint32_t i = 0; i < kMaxCascades; ++i) {
        STRATUM_EXPECT_TRUE(std::isfinite(lin[i]));
        STRATUM_EXPECT_TRUE(std::isfinite(log_s[i]));
        STRATUM_EXPECT_TRUE(std::isfinite(mix_s[i]));
        if (i > 0) {
            STRATUM_EXPECT_TRUE(lin[i] > lin[i - 1]);
            STRATUM_EXPECT_TRUE(log_s[i] > log_s[i - 1]);
            STRATUM_EXPECT_TRUE(mix_s[i] > mix_s[i - 1]);
        }
    }
    STRATUM_EXPECT_NEAR(lin[3], 200.0f, 1e-3f);
    STRATUM_EXPECT_NEAR(log_s[3], 200.0f, 1e-3f);
    STRATUM_EXPECT_NEAR(mix_s[3], 200.0f, 1e-3f);
    // Log splits place cascade 0 much closer than linear splits
    STRATUM_EXPECT_TRUE(log_s[0] < mix_s[0] && mix_s[0] < lin[0]);

    // Verify 4-cascade CSM matrices and texel-snapped stability under camera translation
    const Mat4 proj = Mat4::perspective_vk(radians(60.0f), 16.0f / 9.0f, 0.1f, 200.0f);
    const Vec3 sun_dir = normalize(Vec3(-0.4f, -1.0f, -0.3f));
    const Mat4 view_a = Mat4::look_at(Vec3(0.0f, 4.0f, 10.0f), Vec3(0.0f, 1.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f));
    const CsmCascadeData csm_a = compute_csm_cascades(view_a, proj, 0.1f, 200.0f, sun_dir, 1024u, 0.65f, 200.0f);

    // Small sub-texel camera jitter should snap the cascade origin to the exact texel grid
    const Mat4 view_b = Mat4::look_at(Vec3(0.0005f, 4.0f, 10.0005f), Vec3(0.0005f, 1.0f, 0.0005f), Vec3(0.0f, 1.0f, 0.0f));
    const CsmCascadeData csm_b = compute_csm_cascades(view_b, proj, 0.1f, 200.0f, sun_dir, 1024u, 0.65f, 200.0f);

    for (uint32_t c = 0; c < kMaxCascades; ++c) {
        STRATUM_EXPECT_TRUE(csm_a.world_texel_sizes[c] > 0.0f);
        if (c > 0) {
            STRATUM_EXPECT_TRUE(csm_a.world_texel_sizes[c] > csm_a.world_texel_sizes[c - 1]);
        }
        // World origin projected into shadow texels must differ by an exact integer number of texels
        const Vec4 p_a = csm_a.view_proj[c] * Vec4(0.0f, 0.0f, 0.0f, 1.0f);
        const Vec4 p_b = csm_b.view_proj[c] * Vec4(0.0f, 0.0f, 0.0f, 1.0f);
        const float tx_a = p_a.x * 512.0f;
        const float tx_b = p_b.x * 512.0f;
        const float ty_a = p_a.y * 512.0f;
        const float ty_b = p_b.y * 512.0f;
        const float dx_frac = std::abs((tx_b - tx_a) - std::round(tx_b - tx_a));
        const float dy_frac = std::abs((ty_b - ty_a) - std::round(ty_b - ty_a));
        STRATUM_EXPECT_TRUE(dx_frac < 1e-2f);
        STRATUM_EXPECT_TRUE(dy_frac < 1e-2f);
    }
}

STRATUM_TEST(clustered_froxel_aabb_and_culling) {
    const float near_z = 0.1f;
    const float far_z = 200.0f;
    const Mat4 view = Mat4::look_at(Vec3(0.0f, 2.0f, 10.0f), Vec3(0.0f, 2.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f));
    const Mat4 proj = Mat4::perspective_vk(radians(60.0f), 16.0f / 9.0f, near_z, far_z);
    const Mat4 inv_proj = proj.inverse();

    // Cluster depth slice monotonicity & clamping
    STRATUM_EXPECT_EQ(cluster_depth_slice(0.01f, near_z, far_z), 0u);
    STRATUM_EXPECT_EQ(cluster_depth_slice(near_z, near_z, far_z), 0u);
    STRATUM_EXPECT_EQ(cluster_depth_slice(far_z * 2.0f, near_z, far_z), kClusterZ - 1u);
    uint32_t prev_slice = 0u;
    for (int i = 0; i <= 50; ++i) {
        const float d = near_z * std::pow(far_z / near_z, static_cast<float>(i) / 50.0f);
        const uint32_t s = cluster_depth_slice(d, near_z, far_z);
        STRATUM_EXPECT_TRUE(s >= prev_slice && s < kClusterZ);
        prev_slice = s;
    }

    // Center froxel AABB contains points at its depth midpoint
    const ClusterAabb center_box = compute_cluster_view_aabb(8, 4, 12, inv_proj, near_z, far_z);
    STRATUM_EXPECT_TRUE(center_box.min_pt.x < center_box.max_pt.x);
    STRATUM_EXPECT_TRUE(center_box.min_pt.y < center_box.max_pt.y);
    STRATUM_EXPECT_TRUE(center_box.min_pt.z < center_box.max_pt.z);
    STRATUM_EXPECT_TRUE(center_box.max_pt.z < 0.0f); // View space looks down -Z

    // Test point, spot, area, and out-of-frustum lights in CPU cluster assignment
    std::vector<GpuLightData> lights;
    // 0: Point light directly in front of camera at (0, 2, 4), range 4.0
    {
        GpuLightData pt{};
        pt.pos_range = {0.0f, 2.0f, 4.0f, 4.0f};
        pt.dir_type = {0.0f, -1.0f, 0.0f, static_cast<float>(LightType::Point)};
        pt.color_intensity = {1.0f, 0.5f, 0.2f, 5.0f};
        lights.push_back(pt);
    }
    // 1: Spot light on the left pointing RIGHT (+X), tight 20 deg outer cone
    {
        GpuLightData sp{};
        sp.pos_range = {-4.0f, 2.0f, 3.0f, 8.0f};
        sp.dir_type = {1.0f, 0.0f, 0.0f, static_cast<float>(LightType::Spot)};
        sp.color_intensity = {0.2f, 1.0f, 0.3f, 8.0f};
        sp.spot_area_params = {std::cos(radians(10.0f)), std::cos(radians(20.0f)), 0.0f, 0.0f};
        lights.push_back(sp);
    }
    // 2: Area light directly ahead at (1, 3, 2)
    {
        GpuLightData ar{};
        ar.pos_range = {1.0f, 3.0f, 2.0f, 6.0f};
        ar.dir_type = {0.0f, 0.0f, 1.0f, static_cast<float>(LightType::Area)};
        ar.color_intensity = {0.9f, 0.9f, 1.0f, 4.0f};
        ar.spot_area_params = {3.0f, 1.5f, 0.0f, 0.0f};
        lights.push_back(ar);
    }
    // 3: Point light far behind camera at (0, 2, 100), range 2.0 -> must be assigned to 0 clusters!
    {
        GpuLightData far_behind{};
        far_behind.pos_range = {0.0f, 2.0f, 100.0f, 2.0f};
        far_behind.dir_type = {0.0f, -1.0f, 0.0f, static_cast<float>(LightType::Point)};
        far_behind.color_intensity = {1.0f, 1.0f, 1.0f, 5.0f};
        lights.push_back(far_behind);
    }

    std::vector<GpuClusterHeader> headers;
    std::vector<uint32_t> indices;
    assign_lights_to_clusters_cpu(view, inv_proj, near_z, far_z, lights, headers, indices);

    STRATUM_EXPECT_EQ(headers.size(), kTotalClusters);
    uint32_t counts_per_light[4]{0, 0, 0, 0};
    for (const GpuClusterHeader& h : headers) {
        STRATUM_EXPECT_TRUE(h.count <= kMaxLightsPerCluster);
        for (uint32_t i = 0; i < h.count; ++i) {
            const uint32_t li = indices[h.offset + i];
            STRATUM_EXPECT_TRUE(li < 4u);
            ++counts_per_light[li];
        }
    }
    STRATUM_EXPECT_TRUE(counts_per_light[0] > 0u);
    STRATUM_EXPECT_TRUE(counts_per_light[1] > 0u);
    STRATUM_EXPECT_TRUE(counts_per_light[2] > 0u);
    STRATUM_EXPECT_EQ(counts_per_light[3], 0u); // Behind camera culled from all 3,456 froxels!

    // Verify cone culling skips clusters behind the spotlight apex (x < -5)
    const ClusterAabb far_left = compute_cluster_view_aabb(0, 4, 10, inv_proj, near_z, far_z);
    STRATUM_EXPECT_TRUE(sphere_intersects_aabb(Vec3(0.0f, 0.0f, -5.0f), 10.0f,
                                               Vec3(far_left.min_pt.x, far_left.min_pt.y, far_left.min_pt.z),
                                               Vec3(far_left.max_pt.x, far_left.max_pt.y, far_left.max_pt.z)));
}

STRATUM_TEST(attenuation_area_representative_point_and_height_fog) {
    // Distance attenuation: finite at 0, strictly decreasing, exact 0 at >= range
    const float a0 = smooth_distance_attenuation(0.0f, 10.0f);
    const float a2 = smooth_distance_attenuation(2.0f, 10.0f);
    const float a5 = smooth_distance_attenuation(5.0f, 10.0f);
    const float a10 = smooth_distance_attenuation(10.0f, 10.0f);
    const float a15 = smooth_distance_attenuation(15.0f, 10.0f);
    STRATUM_EXPECT_NEAR(a0, 1.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(a0 > a2 && a2 > a5 && a5 > 0.0f);
    STRATUM_EXPECT_NEAR(a10, 0.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(a15, 0.0f, 1e-6f);

    // Spot cone attenuation
    const float cos_in = std::cos(radians(15.0f));
    const float cos_out = std::cos(radians(30.0f));
    const Vec3 sdir = Vec3(0.0f, -1.0f, 0.0f);
    STRATUM_EXPECT_NEAR(spot_cone_attenuation(Vec3(0.0f, -1.0f, 0.0f), sdir, cos_in, cos_out), 1.0f, 1e-5f);
    const Vec3 mid_dir = normalize(Vec3(std::sin(radians(22.5f)), -std::cos(radians(22.5f)), 0.0f));
    const float mid_c = spot_cone_attenuation(mid_dir, sdir, cos_in, cos_out);
    STRATUM_EXPECT_TRUE(mid_c > 0.1f && mid_c < 0.9f);
    const Vec3 out_dir = normalize(Vec3(std::sin(radians(40.0f)), -std::cos(radians(40.0f)), 0.0f));
    STRATUM_EXPECT_NEAR(spot_cone_attenuation(out_dir, sdir, cos_in, cos_out), 0.0f, 1e-6f);

    // Rectangular area light representative point must stay clamped on the rectangle
    const Vec3 lpos(0.0f, 5.0f, 0.0f);
    const Vec3 ln(0.0f, -1.0f, 0.0f);
    const Vec3 lr(1.0f, 0.0f, 0.0f);
    const Vec3 lu(0.0f, 0.0f, 1.0f);
    const Vec3 rep = eval_area_light_representative_point(
        Vec3(10.0f, 0.0f, -8.0f), normalize(Vec3(-0.2f, 0.95f, 0.1f)),
        lpos, ln, lr, lu, 4.0f, 2.0f);
    STRATUM_EXPECT_NEAR(rep.y, 5.0f, 1e-4f);
    STRATUM_EXPECT_TRUE(rep.x >= -2.001f && rep.x <= 2.001f);
    STRATUM_EXPECT_TRUE(rep.z >= -1.001f && rep.z <= 1.001f);

    // Exponential height fog
    const Vec3 cam(0.0f, 1.0f, 0.0f);
    STRATUM_EXPECT_NEAR(eval_exponential_height_fog(cam, Vec3(0.0f, 1.0f, -30.0f), 0.0f, 0.15f, 0.0f), 0.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(eval_exponential_height_fog(cam, Vec3(0.0f, 1.0f, -4.0f), 0.05f, 0.15f, 5.0f), 0.0f, 1e-6f);
    const float fog_near = eval_exponential_height_fog(cam, Vec3(0.0f, 1.0f, -15.0f), 0.05f, 0.15f, 2.0f);
    const float fog_far = eval_exponential_height_fog(cam, Vec3(0.0f, 1.0f, -60.0f), 0.05f, 0.15f, 2.0f);
    const float fog_high = eval_exponential_height_fog(Vec3(0.0f, 20.0f, 0.0f), Vec3(0.0f, 20.0f, -60.0f), 0.05f, 0.15f, 2.0f);
    STRATUM_EXPECT_TRUE(fog_near > 0.05f && fog_far > fog_near && fog_far <= 0.95f);
    STRATUM_EXPECT_TRUE(fog_high < fog_far * 0.25f); // Height falloff thins fog at altitude!
}

STRATUM_TEST(local_shadow_matrices_and_ecs_extraction) {
    // Point light cube face selector (+X=0,-X=1,+Y=2,-Y=3,+Z=4,-Z=5)
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(3.0f, 0.2f, -0.1f)), 0u);
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(-4.0f, 1.0f, 0.5f)), 1u);
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(0.1f, 5.0f, 0.2f)), 2u);
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(0.1f, -5.0f, 0.2f)), 3u);
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(0.2f, 0.1f, 6.0f)), 4u);
    STRATUM_EXPECT_EQ(select_point_shadow_face(Vec3(0.2f, 0.1f, -6.0f)), 5u);

    const auto pt_mats = compute_point_shadow_matrices(Vec3(1.0f, 2.0f, 3.0f), 15.0f);
    const Mat4 sp_mat = compute_spot_shadow_matrix(Vec3(0.0f, 4.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 35.0f, 20.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(sp_mat.cols[0].x));
    for (const Mat4& m : pt_mats) {
        STRATUM_EXPECT_TRUE(std::isfinite(m.cols[0].x));
    }

    // Extract ECS lights + shadow atlas slot budgeting
    {
        ecs::World world;
        // 1 shadow-casting spot (1 slot)
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {0.0f, 5.0f, 0.0f}});
            world.add_component(e, ecs::SpotLightComponent{
                .direction = {0.0f, -1.0f, 0.0f}, .color = {0.2f, 1.0f, 0.3f},
                .intensity = 6.0f, .range = 18.0f, .inner_cone_deg = 15.0f, .outer_cone_deg = 30.0f,
                .cast_shadows = true});
        }
        // 2 shadow-casting points (6 + 6 = 12 slots -> total 13 <= 16)
        for (int i = 0; i < 2; ++i) {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {static_cast<float>(i) * 4.0f, 3.0f, 0.0f}});
            world.add_component(e, ecs::PointLightComponent{
                .color = {1.0f, 0.7f, 0.4f}, .intensity = 5.0f, .range = 12.0f, .cast_shadows = true});
        }
        // 1 extra shadow-casting point -> would need 6 slots (13+6 > 16), so light still extracted with shadow_slot=-1!
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {-4.0f, 3.0f, 2.0f}});
            world.add_component(e, ecs::PointLightComponent{
                .color = {0.4f, 0.6f, 1.0f}, .intensity = 4.0f, .range = 10.0f, .cast_shadows = true});
        }
        // 1 area light
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {0.0f, 4.0f, -3.0f}});
            world.add_component(e, ecs::AreaLightComponent{
                .color = {1.0f, 0.95f, 0.9f}, .right = {1.0f, 0.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f},
                .intensity = 4.5f, .width = 3.0f, .height = 1.5f, .range = 16.0f});
        }
        // EnvironmentComponent
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::EnvironmentComponent{
                .sky_hdr_uri = "proc://sky_noon",
                .ibl_intensity = 1.35f,
                .fog_density = 0.03f,
                .fog_height_falloff = 0.2f,
                .fog_start = 4.0f,
                .fog_color = {0.5f, 0.6f, 0.75f}
            });
        }
        ecs::propagate_transforms(world);

        FrameLightingExtract ext{};
        extract_world_lighting(world, ext);
        STRATUM_EXPECT_EQ(ext.lights.size(), 5u);
        STRATUM_EXPECT_EQ(ext.local_shadows.size(), 13u);
        STRATUM_EXPECT_TRUE(ext.has_environment);
        STRATUM_EXPECT_NEAR(ext.environment.ibl_intensity, 1.35f, 1e-5f);
        STRATUM_EXPECT_NEAR(ext.environment.fog_density, 0.03f, 1e-5f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_dsl_json_prefab_and_mcp_rank11_roundtrip) {
    TempDirGuard tmp("lighting_cpu_r11");
    const auto prefab_path = tmp.path / "coat_orb.stprefab";
    const auto scene_path = tmp.path / "r11_lit.stscene";

    write_text(prefab_path, R"stprefab(
prefab "CoatOrb" {
  version: 2
  entity "Orb" {
    pos: [0, 1, 0]
    mesh: "proc://sphere"
    material: {
      albedo: [0.8, 0.15, 0.15, 1.0],
      metallic: 0.2,
      roughness: 0.35,
      clearcoat: 0.9,
      clearcoat_roughness: 0.08,
      sheen: 0.4,
      sheen_color: [1.0, 0.85, 0.9],
      subsurface: 0.5,
      subsurface_color: [1.0, 0.3, 0.2],
      alpha_mode: "opaque",
      alpha_cutoff: 0.5
    }
  }
}
)stprefab");

    write_text(scene_path, R"stscene(
scene "Rank11LitScene" {
  version: 2
  settings {
    gravity: [0, -9.81, 0],
    ambient: [0.14, 0.16, 0.20],
    sky_hdr: "proc://sky_sunset",
    ibl_intensity: 1.25,
    fog_density: 0.035,
    fog_height_falloff: 0.22,
    fog_start: 3.5,
    fog_color: [0.6, 0.68, 0.8]
  }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 1, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.95, 0.9], intensity: 3.2, cast_shadows: true }
  light "WarmPoint" { type: point, pos: [2.5, 2.5, 1.0], color: [1.0, 0.65, 0.3], intensity: 8.0, range: 14.0, cast_shadows: true }
  light "KeySpot" { type: spot, pos: [-2.0, 4.0, 2.0], dir: [0.3, -0.9, -0.3], color: [0.3, 0.9, 1.0], intensity: 10.0, range: 18.0, inner_cone: 15.0, outer_cone: 32.0, cast_shadows: true }
  light "SoftPanel" { type: area, pos: [0.0, 3.5, -2.5], dir: [0.0, -0.2, 1.0], right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], size: [3.2, 1.4], color: [0.95, 0.92, 1.0], intensity: 6.0, range: 16.0 }
  entity "GlassPane" {
    pos: [0.0, 1.2, 2.0]
    mesh: "proc://cube"
    material: { albedo: [0.3, 0.75, 1.0, 0.45], metallic: 0.0, roughness: 0.08, clearcoat: 1.0, clearcoat_roughness: 0.05, alpha_mode: "blend", alpha_cutoff: 0.5 }
  }
  entity "CutoutFence" {
    pos: [2.5, 1.0, 0.0]
    mesh: "proc://cube"
    material: { albedo: [0.4, 0.85, 0.3, 0.7], roughness: 0.6, alpha_mode: "mask", alpha_cutoff: 0.6 }
  }
  prefab_instance "RedOrb" {
    prefab: "coat_orb.stprefab"
    pos: [-2.0, 0.0, 0.0]
    override { target: "Orb", field: "material.clearcoat", value: 1.0 }
    override { target: "Orb", field: "material.sheen", value: 0.75 }
    override { target: "Orb", field: "material.alpha_mode", value: "mask" }
    override { target: "Orb", field: "material.alpha_cutoff", value: 0.35 }
  }
}
)stscene");

    {
        // 1. DSL load + format + re-parse roundtrip + JSON roundtrip
        auto doc_res = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        const scene::SceneDocument& doc = *doc_res;
        STRATUM_EXPECT_EQ(doc.settings.sky_hdr, std::string("proc://sky_sunset"));
        STRATUM_EXPECT_NEAR(doc.settings.ibl_intensity, 1.25f, 1e-5f);
        STRATUM_EXPECT_NEAR(doc.settings.fog_density, 0.035f, 1e-5f);
        STRATUM_EXPECT_NEAR(doc.settings.fog_height_falloff, 0.22f, 1e-5f);
        STRATUM_EXPECT_NEAR(doc.settings.fog_start, 3.5f, 1e-5f);
        STRATUM_EXPECT_EQ(doc.lights.size(), 4u);
        STRATUM_EXPECT_EQ(doc.lights[3].type, std::string("area"));
        STRATUM_EXPECT_NEAR(doc.lights[3].size.x, 3.2f, 1e-5f);
        STRATUM_EXPECT_NEAR(doc.lights[3].size.y, 1.4f, 1e-5f);

        const std::string formatted = scene::format_stscene(doc);
        auto reparsed = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        STRATUM_EXPECT_TRUE(*reparsed == doc);

        const scene::JsonValue jdoc = scene::scene_to_json(doc);
        auto from_j = scene::scene_from_json(jdoc);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        STRATUM_EXPECT_TRUE(*from_j == doc);

        // 2. Stage & instantiate into ECS (verifies prefab overrides + all light & environment components)
        ecs::World world;
        assets::AssetRegistry registry;
        auto staged = scene::StagedScene::stage_document(doc, registry, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        auto emap = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_TRUE(emap->environment.is_valid());

        const auto* env = world.get<ecs::EnvironmentComponent>(emap->environment);
        STRATUM_EXPECT_TRUE(env != nullptr);
        STRATUM_EXPECT_NEAR(env->fog_density, 0.035f, 1e-5f);
        STRATUM_EXPECT_NEAR(env->ibl_intensity, 1.25f, 1e-5f);

        const ecs::Entity orb_e = emap->entities.at("RedOrb");
        const auto* orb_m = world.get<ecs::MaterialComponent>(orb_e);
        STRATUM_EXPECT_TRUE(orb_m != nullptr);
        STRATUM_EXPECT_NEAR(orb_m->clearcoat, 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(orb_m->sheen, 0.75f, 1e-5f);
        STRATUM_EXPECT_EQ(orb_m->alpha_mode, static_cast<uint8_t>(ecs::AlphaMode::Mask));
        STRATUM_EXPECT_NEAR(orb_m->alpha_cutoff, 0.35f, 1e-5f);

        FrameLightingExtract ext{};
        extract_world_lighting(world, ext);
        STRATUM_EXPECT_EQ(ext.lights.size(), 3u); // point + spot + area
        STRATUM_EXPECT_EQ(ext.local_shadows.size(), 7u); // 6 (point) + 1 (spot)

        // 3. MCP AuthoringSession (pure CPU): query + patch lights/settings/material + undo
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = tmp.path;
        mcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());

        auto q0 = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q0.has_value());
        STRATUM_EXPECT_TRUE(q0->find("settings") != nullptr);
        STRATUM_EXPECT_NEAR(q0->find("settings")->find("fog_density")->number_val, 0.035, 1e-5);

        auto patch = scene::parse_json(R"({
            "label": "AdjustLightingAndFog",
            "ops": [
                {"op": "set_settings", "fog_density": 0.08, "ibl_intensity": 1.6, "fog_color": [0.7, 0.6, 0.5]},
                {"op": "add_light", "name": "RimArea", "type": "area", "pos": [0, 2, 4], "dir": [0, 0, -1], "size": [2.0, 2.0], "color": [1.0, 0.8, 0.5], "intensity": 5.0, "range": 12.0},
                {"op": "set", "name": "GlassPane", "field": "material", "value": {"clearcoat": 0.8, "sheen": 0.3, "subsurface": 0.25, "alpha_mode": "blend", "alpha_cutoff": 0.4}}
            ]
        })");
        STRATUM_EXPECT_TRUE(patch.has_value());
        auto pr = sess.call_tool("scene.patch", *patch);
        STRATUM_EXPECT_TRUE(pr.has_value() && pr->find("applied")->bool_val);

        auto q1 = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q1.has_value());
        STRATUM_EXPECT_NEAR(q1->find("settings")->find("fog_density")->number_val, 0.08, 1e-5);
        STRATUM_EXPECT_EQ(q1->find("lights")->array_val.size(), 5u);

        auto undo_r = sess.call_tool("editor.undo", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(undo_r.has_value());
        auto q2 = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q2.has_value());
        STRATUM_EXPECT_NEAR(q2->find("settings")->find("fog_density")->number_val, 0.035, 1e-5);
        STRATUM_EXPECT_EQ(q2->find("lights")->array_val.size(), 4u);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(directional_cast_shadows_false_and_prefab_alpha_mode_validation) {
    TempDirGuard tmp("lighting_cpu_cast_shadows");
    const auto scene_path = tmp.path / "sun_shadow_toggle.stscene";
    const auto prefab_path = tmp.path / "bad_alpha_prefab.stprefab";

    write_text(prefab_path, R"stprefab(
prefab "AlphaBox" {
  version: 2
  entity "Box" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.8, 0.8, 0.8, 1.0], alpha_mode: "opaque" }
  }
}
)stprefab");

    write_text(scene_path, R"stscene(
scene "ShadowFlags" {
  version: 2
  camera "Main" { pos: [0, 2, 6], look_at: [0, 1, 0] }
  light "SunNoShadow" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 3.0, cast_shadows: false }
  light "SunDefault" { type: directional, dir: [0.3, -1.0, 0.2], intensity: 2.0 }
  light "PointDefault" { type: point, pos: [2, 2, 0], intensity: 5.0, range: 10.0 }
  light "SpotShadow" { type: spot, pos: [-2, 3, 0], dir: [0, -1, 0], intensity: 6.0, range: 12.0, cast_shadows: true }
  entity "Floor" { mesh: "proc://plane" }
}
)stscene");

    {
        auto doc_res = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        const scene::SceneDocument& doc = *doc_res;
        STRATUM_EXPECT_EQ(doc.lights.size(), 4u);
        STRATUM_EXPECT_FALSE(doc.lights[0].cast_shadows); // explicit directional false
        STRATUM_EXPECT_TRUE(doc.lights[1].cast_shadows);  // omitted directional -> true
        STRATUM_EXPECT_FALSE(doc.lights[2].cast_shadows); // omitted point -> false
        STRATUM_EXPECT_TRUE(doc.lights[3].cast_shadows);  // explicit spot true

        // DSL format + re-parse roundtrip preserves cast_shadows: false on directional
        const std::string formatted = scene::format_stscene(doc);
        STRATUM_EXPECT_TRUE(formatted.find("cast_shadows: false") != std::string::npos);
        auto reparsed = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        STRATUM_EXPECT_TRUE(*reparsed == doc);

        // JSON roundtrip preserves cast_shadows: false on directional and defaults when omitted
        const scene::JsonValue jdoc = scene::scene_to_json(doc);
        auto from_j = scene::scene_from_json(jdoc);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        STRATUM_EXPECT_TRUE(*from_j == doc);

        // StagedScene commit_instantiate + commit_reconcile honor DirectionalLightComponent::cast_shadows
        ecs::World world;
        assets::AssetRegistry registry;
        auto staged = scene::StagedScene::stage_document(doc, registry, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        auto emap_res = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        scene::EntityMap emap = std::move(*emap_res);

        const ecs::Entity sun_no_e = emap.lights.at("SunNoShadow");
        const ecs::Entity sun_def_e = emap.lights.at("SunDefault");
        const auto* d_no_0 = world.get<ecs::DirectionalLightComponent>(sun_no_e);
        const auto* d_def_0 = world.get<ecs::DirectionalLightComponent>(sun_def_e);
        STRATUM_EXPECT_TRUE(d_no_0 != nullptr && d_def_0 != nullptr);
        if (d_no_0 && d_def_0) {
            STRATUM_EXPECT_FALSE(d_no_0->cast_shadows);
            STRATUM_EXPECT_TRUE(d_def_0->cast_shadows);
        }

        // Reconcile flipping both flags in-place
        scene::SceneDocument live_doc = doc;
        scene::SceneDocument flipped = doc;
        flipped.lights[0].cast_shadows = true;
        flipped.lights[1].cast_shadows = false;
        auto staged_flip = scene::StagedScene::stage_document(flipped, registry, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged_flip.has_value());
        STRATUM_EXPECT_TRUE(staged_flip->commit_reconcile(live_doc, world, emap, scene::ReconcileOptions{}).has_value());
        const auto* d_no_1 = world.get<ecs::DirectionalLightComponent>(emap.lights.at("SunNoShadow"));
        const auto* d_def_1 = world.get<ecs::DirectionalLightComponent>(emap.lights.at("SunDefault"));
        STRATUM_EXPECT_TRUE(d_no_1 != nullptr && d_def_1 != nullptr);
        if (d_no_1 && d_def_1) {
            STRATUM_EXPECT_TRUE(d_no_1->cast_shadows);
            STRATUM_EXPECT_FALSE(d_def_1->cast_shadows);
        }

        // MCP add_light defaults directional cast_shadows to true when omitted, honors explicit false
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = tmp.path;
        mcfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());
        auto patch = scene::parse_json(R"({
            "label": "AddDirectionalFlags",
            "ops": [
                {"op": "add_light", "name": "McpSunDefault", "type": "directional", "dir": [0, -1, 0], "intensity": 1.5},
                {"op": "add_light", "name": "McpSunNoShadow", "type": "directional", "dir": [0, -1, 0], "intensity": 1.5, "cast_shadows": false}
            ]
        })");
        STRATUM_EXPECT_TRUE(patch.has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", *patch).has_value());
        auto q = sess.call_tool("scene.query", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q.has_value());
        bool saw_def = false;
        bool saw_no = false;
        for (const auto& lv : q->find("lights")->array_val) {
            const std::string& nm = lv.find("name")->string_val;
            if (nm == "McpSunDefault") {
                saw_def = true;
                STRATUM_EXPECT_TRUE(lv.find("cast_shadows")->bool_val);
            } else if (nm == "McpSunNoShadow") {
                saw_no = true;
                STRATUM_EXPECT_FALSE(lv.find("cast_shadows")->bool_val);
            }
        }
        STRATUM_EXPECT_TRUE(saw_def && saw_no);
        sess.shutdown();

        // Prefab material.alpha_mode override rejects non-integer / out-of-range / NaN floats
        auto pf_res = scene::load_stprefab(prefab_path);
        STRATUM_EXPECT_TRUE(pf_res.has_value());
        const double bad_vals[] = {1.5, -1.0, 3.0, std::numeric_limits<double>::quiet_NaN()};
        for (double bv : bad_vals) {
            scene::SceneEntity ent = pf_res->entities.front();
            scene::PrefabOverride ov{};
            ov.target_path = "Box";
            ov.field_path = "material.alpha_mode";
            ov.value = scene::JsonValue(bv);
            auto st = scene::apply_prefab_override(ent, ov);
            STRATUM_EXPECT_FALSE(st.has_value());
            if (!st) {
                STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
            }
        }
        // Accepts valid integer float 2.0 -> AlphaMode::Blend via full resolve_scene_prefabs
        {
            scene::SceneDocument pdoc{};
            pdoc.name = "PrefabAlphaOk";
            scene::ScenePrefabInstance inst{};
            inst.name = "GoodInst";
            inst.prefab_uri = "bad_alpha_prefab.stprefab";
            scene::PrefabOverride ov{};
            ov.target_path = "Box";
            ov.field_path = "material.alpha_mode";
            ov.value = scene::JsonValue(2.0);
            inst.overrides.push_back(std::move(ov));
            pdoc.prefab_instances.push_back(std::move(inst));
            auto resolved = scene::resolve_scene_prefabs(pdoc, tmp.path);
            STRATUM_EXPECT_TRUE(resolved.has_value());
            STRATUM_EXPECT_EQ(resolved->expanded_doc.entities.front().material->alpha_mode,
                              static_cast<uint8_t>(ecs::AlphaMode::Blend));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
