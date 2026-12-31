#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/destruction.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::render;
using namespace stratum::world;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / std::format("tmp_{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool ensure_host_vvl_layer_path() {
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available) {
        return true;
    }
    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    const fs::path manifest = fs::path(kHostVvlDir) / "VkLayer_khronos_validation.json";
    if (fs::is_regular_file(manifest, ec) && !ec) {
#if !defined(_WIN32)
        setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
#endif
        avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available;
    }
    return false;
}

struct ImageMetrics {
    uint64_t non_finite_count = 0ULL;
    uint64_t non_black_pixels = 0ULL;
    double mean_luma = 0.0;
};

ImageMetrics analyze_hdr_rgba32f(const std::vector<float>& rgba32f) noexcept {
    ImageMetrics m{};
    const size_t n = rgba32f.size() / 4u;
    if (n == 0u) return m;
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float r = rgba32f[i * 4u + 0u];
        const float g = rgba32f[i * 4u + 1u];
        const float b = rgba32f[i * 4u + 2u];
        const float a = rgba32f[i * 4u + 3u];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
            ++m.non_finite_count;
            continue;
        }
        const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum > 1e-4) ++m.non_black_pixels;
        sum += lum;
    }
    m.mean_luma = sum / static_cast<double>(n);
    return m;
}

Quat make_camera_look_at(Vec3 eye, Vec3 target) noexcept {
    const Vec3 fwd = normalize(target - eye);
    const Vec3 right = normalize(cross(fwd, Vec3::unit_y()));
    const Vec3 up = normalize(cross(right, fwd));
    // Camera looks along -Z in Stratum right-handed convention
    const float m00 = right.x, m01 = up.x, m02 = -fwd.x;
    const float m10 = right.y, m11 = up.y, m12 = -fwd.y;
    const float m20 = right.z, m21 = up.z, m22 = -fwd.z;
    const float trace = m00 + m11 + m22;
    Quat q = Quat::identity();
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

STRATUM_TEST(destruction_fracture_foliage_bend_and_ripples_gpu_vvl) {
    TempDirGuard tmp("destr_gpu");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    const fs::path ppm_intact = tmp.path / "intact.ppm";
    const fs::path ppm_bent_only = tmp.path / "bent_foliage_only.ppm";
    const fs::path ppm_fractured_a = tmp.path / "fractured_a.ppm";
    const fs::path ppm_fractured_b = tmp.path / "fractured_b.ppm";

    {
        ecs::World world;
        physics::PhysicsWorld physics;
        assets::AssetRegistry assets;
        DestructionSystem destruction;
        EnvironmentInteractionSystem env;

        auto cube_id = assets.load_mesh("proc://cube");
        auto plane_id = assets.load_mesh("proc://plane");
        auto grass_id = assets.load_mesh("proc://grass_tuft");
        STRATUM_EXPECT_TRUE(cube_id.has_value() && plane_id.has_value() && grass_id.has_value());
        if (!cube_id || !plane_id || !grass_id) return;

        // Camera & Directional Sun + Environment
        {
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = Float3{0.0f, 3.2f, 7.6f},
                .rotation = make_camera_look_at(Vec3(0.0f, 3.2f, 7.6f), Vec3(0.0f, 1.0f, 0.0f)),
                .dirty = true
            });
            world.add_component(cam, ecs::CameraComponent{
                .fov_y_deg = 52.0f, .near_z = 0.1f, .far_z = 120.0f, .primary = true
            });

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::TransformComponent{});
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = Float3{-0.45f, -1.0f, -0.35f},
                .color = Float3{1.0f, 0.96f, 0.90f},
                .intensity = 3.2f,
                .cast_shadows = true
            });

            const ecs::Entity env_e = world.create_entity();
            world.add_component(env_e, ecs::EnvironmentComponent{
                .sky_hdr_uri = "proc://sky_citadel",
                .ibl_intensity = 1.15f
            });
        }

        // Ground Plane
        {
            const ecs::Entity fl = world.create_entity();
            world.add_component(fl, ecs::TransformComponent{
                .position = Float3{0.0f, 0.0f, 0.0f}, .scale = Float3{18.0f, 1.0f, 18.0f}, .dirty = true
            });
            world.add_component(fl, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = Float3{-0.5f, -0.05f, -0.5f},
                .bounds_max = Float3{ 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(fl, ecs::MaterialComponent{
                .base_color = Float4{0.26f, 0.30f, 0.36f, 1.0f}, .metallic = 0.08f, .roughness = 0.65f
            });
            physics::BodyDesc bd{};
            bd.type = ecs::BodyType::Static;
            bd.collider.type = ecs::ShapeType::Plane;
            bd.collider.plane_normal = Vec3::unit_y();
            bd.entity = fl;
            const auto bh = physics.create_body(bd);
            world.add_component(fl, ecs::RigidBodyDescComponent{.type = ecs::BodyType::Static, .mass = 0.0f, .body_handle = bh});
        }

        // Destructible Stone Pillar/Barricade in center foreground
        const Float3 bar_pos{0.0f, 1.4f, -0.2f};
        const Float3 bar_he{0.85f, 1.4f, 0.55f};
        const ecs::Entity barricade = world.create_entity();
        world.add_component(barricade, ecs::PersistentIdComponent{0x17600001ULL, 0x00000001ULL});
        world.add_component(barricade, ecs::TransformComponent{
            .position = bar_pos,
            .scale = Float3{bar_he.x * 2.0f, bar_he.y * 2.0f, bar_he.z * 2.0f},
            .dirty = true
        });
        world.add_component(barricade, ecs::MeshRendererComponent{
            .mesh_asset_id = *cube_id,
            .bounds_min = Float3{-0.5f, -0.5f, -0.5f},
            .bounds_max = Float3{ 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(barricade, ecs::MaterialComponent{
            .base_color = Float4{0.88f, 0.42f, 0.16f, 1.0f}, .metallic = 0.25f, .roughness = 0.48f
        });
        {
            physics::BodyDesc bd{};
            bd.type = ecs::BodyType::Static;
            bd.collider.type = ecs::ShapeType::Box;
            bd.collider.half_extents = Vec3(bar_he);
            bd.position = Vec3(bar_pos);
            bd.entity = barricade;
            const auto bh = physics.create_body(bd);
            world.add_component(barricade, ecs::RigidBodyDescComponent{.type = ecs::BodyType::Static, .mass = 0.0f, .body_handle = bh});
            world.add_component(barricade, ecs::ColliderDescComponent{.shape = ecs::ShapeType::Box, .half_extents = bar_he});
        }

        auto pat = generate_voronoi_fracture_pattern(bar_he, 12u, 17001ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc ddesc{};
        ddesc.max_health = 100.0f;
        ddesc.fracture_threshold = 30.0f;
        ddesc.debris_mesh_asset_id = *cube_id;
        ddesc.debris_color = Float4{0.92f, 0.45f, 0.18f, 1.0f};
        ddesc.pattern = *pat;
        STRATUM_EXPECT_TRUE(destruction.register_destructible(barricade, ddesc, world).has_value());

        // Interactive Foliage Field directly in camera view
        {
            auto fdata = std::make_shared<terrain::FoliageData>();
            terrain::FoliageLayerDesc ldesc{};
            ldesc.name = "GpuTestGrass";
            ldesc.mesh_uri = "proc://grass_tuft";
            ldesc.mesh_asset_id = *grass_id;
            ldesc.albedo = Float4{0.20f, 0.68f, 0.20f, 1.0f};
            ldesc.roughness = 0.72f;
            ldesc.wind_strength = 0.0f; // Zero wind so bend delta is 100% due to FoliageBendInteract!
            ldesc.wind_frequency = 0.0f;
            ldesc.cull_distance_m = 80.0f;
            ldesc.cast_shadows = true;
            ldesc.double_sided = true;
            auto& layer = fdata->add_layer(std::move(ldesc));
            for (int iz = 0; iz < 4; ++iz) {
                for (int ix = -4; ix <= 4; ++ix) {
                    terrain::FoliageInstance inst{};
                    inst.position = Float3{static_cast<float>(ix) * 0.65f, 0.0f, 1.6f + static_cast<float>(iz) * 0.55f};
                    inst.rotation = Quat::identity();
                    inst.scale = 1.45f;
                    inst.color_rgba8 = 0xFFFFFFFFu;
                    inst.instance_uid = fdata->next_uid();
                    layer.instances.push_back(inst);
                }
            }
            fdata->bump_revision();

            const ecs::Entity fe = world.create_entity();
            world.add_component(fe, ecs::TransformComponent{});
            ecs::FoliageComponent fc{};
            fc.visible = true;
            fc.cast_shadows = true;
            fc.global_wind_strength = 0.0f;
            fc.foliage_data = std::move(fdata);
            world.add_component(fe, std::move(fc));
        }

        // Dynamic Water Basin mesh beside the barricade
        const Float3 water_center{-2.8f, 0.06f, 0.8f};
        const Float2 water_he{1.6f, 1.4f};
        auto wmesh0 = env.build_water_ripple_mesh(water_center, water_he, 16u, 16u);
        STRATUM_EXPECT_TRUE(wmesh0.has_value());
        const uint64_t water_mesh_id = assets.register_mesh("proc://test_water_basin", *wmesh0);
        {
            const ecs::Entity we = world.create_entity();
            world.add_component(we, ecs::TransformComponent{.position = water_center, .dirty = true});
            world.add_component(we, ecs::MeshRendererComponent{
                .mesh_asset_id = water_mesh_id,
                .bounds_min = wmesh0->aabb_min,
                .bounds_max = wmesh0->aabb_max,
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(we, ecs::MaterialComponent{
                .base_color = Float4{0.12f, 0.52f, 0.82f, 1.0f},
                .metallic = 0.15f,
                .roughness = 0.12f,
                .clearcoat = 0.95f,
                .clearcoat_roughness = 0.05f
            });
        }
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 480u;
        rcfg.height = 270u;
        rcfg.enable_validation = true;
        rcfg.require_validation = vvl_avail;
        rcfg.enable_sync_validation = vvl_avail;
        rcfg.enable_bindless_textures = true;
        rcfg.enable_advanced_lighting = true;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        // Frame 1: Intact barricade + upright unbent foliage + calm water
        renderer.set_shader_time(0.0f);
        renderer.set_foliage_bend_stamps(env.foliage_bends());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        FrameStats fs1{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs1).has_value());
        STRATUM_EXPECT_TRUE(renderer.foliage_gpu_stats().visible_instances > 10u);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_intact).has_value());

        std::vector<float> hdr1;
        uint32_t hw = 0u, hh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr1, hw, hh).has_value());
        const ImageMetrics hm1 = analyze_hdr_rgba32f(hdr1);
        STRATUM_EXPECT_EQ(hm1.non_finite_count, 0ULL);
        STRATUM_EXPECT_TRUE(hm1.mean_luma > 0.02);

        // Frame 2: Stamp strong foliage bends ONLY (barricade still intact!) -> prove GPU foliage bend delta!
        STRATUM_EXPECT_TRUE(env.stamp_foliage_bend(
            Float3{0.0f, 0.0f, 2.2f}, Float3{1.0f, 0.0f, 0.35f}, 3.6f, 1.8f, 1.0f).has_value());
        renderer.set_foliage_bend_stamps(env.foliage_bends());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_bent_only).has_value());

        // Frame 3: Fracture base + collapse upper barricade + emit water ripples + step physics 14 ticks!
        auto hit = destruction.apply_impact_damage(
            barricade, Vec3(0.0f, 0.25f, -0.2f), 1.5f, 150.0f, 18.0f,
            world, physics, &assets, nullptr, nullptr, &env, 1ULL);
        STRATUM_EXPECT_TRUE(hit.has_value());
        STRATUM_EXPECT_TRUE(hit->chunks_fractured_direct > 0u);
        STRATUM_EXPECT_TRUE(hit->chunks_collapsed_unsupported > 0u);
        STRATUM_EXPECT_TRUE(env.emit_surface_ripple(water_center, 4.0f, 3.0f, 0.75f, 0.16f, 0.6f).has_value());

        for (int t = 0; t < 14; ++t) {
            physics.step_fixed(1.0f / 60.0f);
            physics.sync_to_ecs(world);
            destruction.step(1.0f / 60.0f, world, physics, &env, static_cast<uint64_t>(t + 2));
            env.step(1.0f / 60.0f);
        }
        ecs::propagate_transforms(world);
        if (auto wmesh1 = env.build_water_ripple_mesh(water_center, water_he, 16u, 16u); wmesh1.has_value()) {
            // Negative bounds tests: empty / smaller / larger vertex counts MUST be rejected cleanly!
            assets::MeshData empty_mesh{};
            auto err_empty = renderer.update_dynamic_mesh_vertices(water_mesh_id, empty_mesh);
            STRATUM_EXPECT_FALSE(err_empty.has_value());
            if (!err_empty) {
                STRATUM_EXPECT_EQ(err_empty.error().code, ErrorCode::ValidationError);
            }

            assets::MeshData smaller_mesh = *wmesh1;
            smaller_mesh.vertices.pop_back();
            auto err_small = renderer.update_dynamic_mesh_vertices(water_mesh_id, smaller_mesh);
            STRATUM_EXPECT_FALSE(err_small.has_value());
            if (!err_small) {
                STRATUM_EXPECT_EQ(err_small.error().code, ErrorCode::ValidationError);
            }

            assets::MeshData larger_mesh = *wmesh1;
            larger_mesh.vertices.push_back(larger_mesh.vertices.front());
            auto err_large = renderer.update_dynamic_mesh_vertices(water_mesh_id, larger_mesh);
            STRATUM_EXPECT_FALSE(err_large.has_value());
            if (!err_large) {
                STRATUM_EXPECT_EQ(err_large.error().code, ErrorCode::ValidationError);
            }

            (void)assets.register_mesh("proc://test_water_basin", *wmesh1);
            STRATUM_EXPECT_TRUE(renderer.update_dynamic_mesh_vertices(water_mesh_id, *wmesh1).has_value());
        }

        renderer.set_foliage_bend_stamps(env.foliage_bends());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_fractured_a).has_value());

        std::vector<float> hdr2;
        STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr2, hw, hh).has_value());
        const ImageMetrics hm2 = analyze_hdr_rgba32f(hdr2);
        STRATUM_EXPECT_EQ(hm2.non_finite_count, 0ULL);
        STRATUM_EXPECT_TRUE(hm2.mean_luma > 0.02);

        // Frame 4: Repeat determinism check
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_fractured_b).has_value());

        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        renderer.shutdown();
    }

    // Verify deterministic repeat render
    auto cmp_det = stratum::test::compare_ppm(ppm_fractured_a, ppm_fractured_b);
    STRATUM_EXPECT_TRUE(cmp_det.has_value());
    if (cmp_det) {
        STRATUM_EXPECT_NEAR(cmp_det->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_det->max_channel_diff, 0u);
    }

    // Verify visible foliage-bending delta on GPU
    auto cmp_bend = stratum::test::compare_ppm(ppm_intact, ppm_bent_only);
    STRATUM_EXPECT_TRUE(cmp_bend.has_value());
    if (cmp_bend) {
        STRATUM_EXPECT_TRUE(cmp_bend->max_channel_diff > 10u);
        STRATUM_EXPECT_TRUE(cmp_bend->ssim < 0.999);
    }

    // Verify large visible intact-vs-fractured debris + water ripple delta on GPU
    auto cmp_frac = stratum::test::compare_ppm(ppm_intact, ppm_fractured_a);
    STRATUM_EXPECT_TRUE(cmp_frac.has_value());
    if (cmp_frac) {
        STRATUM_EXPECT_TRUE(cmp_frac->max_channel_diff > 20u);
        STRATUM_EXPECT_TRUE(cmp_frac->ssim < 0.985);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_camera_relative_foliage_bend_gpu_vvl) {
    TempDirGuard tmp("destr_lwc_foliage_gpu");
    const fs::path ppm_unbent = tmp.path / "lwc_unbent.ppm";
    const fs::path ppm_bent   = tmp.path / "lwc_bent.ppm";

    const bool vvl_avail = ensure_host_vvl_layer_path();

    {
        render::RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 256u;
        rcfg.height = 144u;
        rcfg.enable_validation = vvl_avail;
        rcfg.require_validation = vvl_avail;
        rcfg.enable_sync_validation = vvl_avail;
        rcfg.shadow_map_size = 256u;
        rcfg.enable_camera_relative_rendering = true;

        render::Renderer renderer;
        auto init_st = renderer.init(rcfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) return;

        // Place camera & foliage entity at 50 km via WorldCoordComponent while world_origin stays at (0,0,0)!
        // Verifies FoliageRenderer converts both WorldCoordComponent instances and bend_stamps into the
        // same camera-relative frame!
        const WorldCoord3 sector_origin{50000.0, 0.0, -30000.0};
        WorldOriginState wo{};
        wo.origin_world_m = sector_origin;
        wo.sector_x = 12;
        wo.sector_z = -7;
        wo.rebase_count = 1ULL;
        renderer.set_world_origin(wo);

        ecs::World world;
        assets::AssetRegistry assets;
        EnvironmentInteractionSystem env;

        auto grass_id = assets.load_mesh("proc://grass_tuft");
        auto plane_id = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(grass_id.has_value() && plane_id.has_value());

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::TransformComponent{});
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = Float3{-0.45f, -1.0f, -0.35f},
            .color = Float3{1.0f, 0.96f, 0.90f},
            .intensity = 3.2f,
            .cast_shadows = true
        });
        const ecs::Entity env_e = world.create_entity();
        world.add_component(env_e, ecs::EnvironmentComponent{
            .sky_hdr_uri = "proc://sky_citadel",
            .ibl_intensity = 1.15f
        });

        const ecs::Entity cam = world.create_entity();
        const Vec3 cam_local(100.0f, 2.2f, 5.2f);
        world.add_component(cam, ecs::TransformComponent{
            .position = cam_local.to_float3(),
            .rotation = make_camera_look_at(cam_local, Vec3(100.0f, 0.6f, 1.8f)),
            .dirty = true
        });
        world.add_component(cam, ecs::WorldCoordComponent{
            .position = local_to_world(cam_local, sector_origin)
        });
        world.add_component(cam, ecs::CameraComponent{
            .fov_y_deg = 52.0f, .near_z = 0.1f, .far_z = 200.0f, .primary = true
        });

        const WorldCoord3 patch_world{50100.0, 0.0, -30000.0};
        const ecs::Entity ground = world.create_entity();
        world.add_component(ground, ecs::TransformComponent{
            .position = Float3{100.0f, 0.0f, 0.0f},
            .scale = Float3{24.0f, 1.0f, 24.0f},
            .dirty = true
        });
        world.add_component(ground, ecs::WorldCoordComponent{.position = patch_world});
        world.add_component(ground, ecs::MeshRendererComponent{
            .mesh_asset_id = *plane_id,
            .bounds_min = Float3{-0.5f, -0.05f, -0.5f},
            .bounds_max = Float3{ 0.5f,  0.05f,  0.5f},
            .visible = true,
            .cast_shadows = false
        });
        world.add_component(ground, ecs::MaterialComponent{
            .base_color = Float4{0.34f, 0.36f, 0.39f, 1.0f}, .metallic = 0.0f, .roughness = 0.85f
        });

        // Foliage entity has Transform=(0,0,0) but WorldCoordComponent=+100m offset (non-zero entity_world_delta!).
        // Without camera-relative stamp conversion, inst.pos (~0,0,2.2) and bend stamp (100,0,2.2) are 100m apart!
        {
            auto fdata = std::make_shared<terrain::FoliageData>();
            terrain::FoliageLayerDesc ldesc{};
            ldesc.name = "LwcGrass";
            ldesc.mesh_uri = "proc://grass_tuft";
            ldesc.mesh_asset_id = *grass_id;
            ldesc.albedo = Float4{0.18f, 0.72f, 0.22f, 1.0f};
            ldesc.roughness = 0.72f;
            ldesc.wind_strength = 0.0f;
            ldesc.wind_frequency = 0.0f;
            ldesc.cull_distance_m = 80.0f;
            ldesc.cast_shadows = true;
            ldesc.double_sided = true;
            auto& layer = fdata->add_layer(std::move(ldesc));
            for (int iz = 0; iz < 4; ++iz) {
                for (int ix = -3; ix <= 3; ++ix) {
                    terrain::FoliageInstance inst{};
                    inst.position = Float3{static_cast<float>(ix) * 0.65f, 0.0f, 1.5f + static_cast<float>(iz) * 0.55f};
                    inst.rotation = Quat::identity();
                    inst.scale = 1.5f;
                    inst.color_rgba8 = 0xFFFFFFFFu;
                    inst.instance_uid = fdata->next_uid();
                    layer.instances.push_back(inst);
                }
            }
            fdata->bump_revision();

            const ecs::Entity fe = world.create_entity();
            world.add_component(fe, ecs::TransformComponent{});
            world.add_component(fe, ecs::WorldCoordComponent{.position = patch_world});
            ecs::FoliageComponent fc{};
            fc.visible = true;
            fc.cast_shadows = true;
            fc.global_wind_strength = 0.0f;
            fc.foliage_data = std::move(fdata);
            world.add_component(fe, std::move(fc));
        }

        ecs::propagate_transforms(world);
        renderer.set_foliage_bend_stamps(env.foliage_bends());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_unbent).has_value());

        // Stamp bend at local sector position (100, 0, 2.2) == WorldCoord (50100, 0, -29997.8)
        STRATUM_EXPECT_TRUE(env.stamp_foliage_bend(
            Float3{100.0f, 0.0f, 2.2f}, Float3{1.0f, 0.0f, 0.35f}, 3.8f, 1.8f, 1.0f).has_value());
        renderer.set_foliage_bend_stamps(env.foliage_bends());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_bent).has_value());

        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        renderer.shutdown();
    }

    auto cmp = stratum::test::compare_ppm(ppm_unbent, ppm_bent);
    STRATUM_EXPECT_TRUE(cmp.has_value());
    if (cmp) {
        STRATUM_EXPECT_TRUE(cmp->max_channel_diff > 10u);
        STRATUM_EXPECT_TRUE(cmp->ssim < 0.999);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_destruction_env_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
