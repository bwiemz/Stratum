#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/pcg_environment.hpp"
#include "../support/vulkan_validation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::render;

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

test::PpmImage rgba8_to_ppm(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    test::PpmImage img{};
    img.width = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * h * 3u);
    for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
        img.rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
        img.rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        img.rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    return img;
}

void build_hero_shadow_terrain_scene(ecs::World& world,
                                     assets::AssetRegistry& assets,
                                     const WorldCoord3& base_world,
                                     bool attach_double_world_coords,
                                     ecs::Entity* out_hero_ent = nullptr,
                                     ecs::Entity* out_cam_ent = nullptr) {
    const SectorCoord3 sec = world_to_sector(base_world, kDefaultSectorSizeMeters);
    const WorldCoord3 origin_w = attach_double_world_coords
        ? WorldCoord3::zero()
        : sector_to_origin_world(sec, kDefaultSectorSizeMeters);

    auto make_local = [&](const WorldCoord3& rel) -> Float3 {
        return world_to_local(base_world + rel, origin_w).to_float3();
    };

    const uint64_t cube_id = assets.load_mesh("proc://cube").value();
    const uint64_t sphere_id = assets.load_mesh("proc://sphere").value();

    // Procedural terrain patch underneath the hero cluster
    auto terrain_data = std::make_shared<terrain::TerrainData>();
    terrain::TerrainProceduralParams tparams{};
    tparams.seed = 16016u;
    tparams.octaves = 3u;
    tparams.frequency = 0.05f;
    tparams.flat_center_radius = 6.0f;
    tparams.flat_center_blend = 4.0f;
    tparams.flat_center_height = 0.0f;
    STRATUM_EXPECT_TRUE(terrain_data->generate_procedural(33u, 33u, 40.0f, 40.0f, 2.0f, tparams).has_value());

    const ecs::Entity ter_ent = world.create_entity();
    ecs::NameComponent tnm{};
    tnm.set_name("LwcTerrain");
    world.add_component(ter_ent, tnm);
    ecs::TransformComponent ttf{};
    const WorldCoord3 ter_rel{0.0, -0.75, 0.0};
    ttf.position = make_local(ter_rel);
    world.add_component(ter_ent, ttf);
    if (attach_double_world_coords) {
        world.add_component(ter_ent, ecs::WorldCoordComponent{base_world + ter_rel});
    }
    ecs::TerrainComponent tcomp{};
    tcomp.terrain_data = terrain_data;
    tcomp.visible = true;
    tcomp.cast_shadows = true;
    tcomp.layer_albedo[0] = Float3{0.34f, 0.44f, 0.28f};
    tcomp.layer_albedo[1] = Float3{0.48f, 0.42f, 0.34f};
    world.add_component(ter_ent, tcomp);

    auto add_mesh = [&](std::string_view name, uint64_t mid,
                        WorldCoord3 rel_pos, Quat rot, Float3 scl,
                        Float4 albedo, float rough, float metal, bool cast_shadows) {
        const ecs::Entity e = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name(name);
        world.add_component(e, nc);
        ecs::TransformComponent tf{};
        tf.position = make_local(rel_pos);
        tf.rotation = rot;
        tf.scale = scl;
        world.add_component(e, tf);
        if (attach_double_world_coords) {
            world.add_component(e, ecs::WorldCoordComponent{base_world + rel_pos});
        }
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = mid;
        mr.visible = true;
        mr.cast_shadows = cast_shadows;
        world.add_component(e, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = albedo;
        mat.roughness = rough;
        mat.metallic = metal;
        world.add_component(e, mat);
        return e;
    };

    const ecs::Entity hero = add_mesh(
        "HeroPillar", cube_id, WorldCoord3{-1.8, 1.5, -1.2},
        Quat::from_axis_angle(Vec3::unit_y(), 0.45f), Float3{1.4f, 3.0f, 1.4f},
        Float4{0.82f, 0.44f, 0.22f, 1.0f}, 0.35f, 0.20f, true);
    // Nested HierarchyComponent child under HeroPillar (NO WorldCoordComponent on child — verifies ancestor chain precision at 100 km!)
    {
        const ecs::Entity crown = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("HeroCrown");
        world.add_component(crown, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 0.65f, 0.0f};
        tf.rotation = Quat::from_axis_angle(Vec3::unit_y(), 0.75f);
        tf.scale = Float3{0.55f, 0.28f, 0.55f};
        world.add_component(crown, tf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = cube_id;
        mr.visible = true;
        mr.cast_shadows = true;
        world.add_component(crown, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = Float4{0.92f, 0.80f, 0.22f, 1.0f};
        mat.roughness = 0.25f;
        mat.metallic = 0.85f;
        world.add_component(crown, mat);
        ecs::attach_child(world, crown, hero);
    }
    add_mesh("HeroSphere", sphere_id, WorldCoord3{1.8, 1.2, -0.5},
             Quat::identity(), Float3{1.1f, 1.1f, 1.1f},
             Float4{0.26f, 0.56f, 0.88f, 1.0f}, 0.22f, 0.82f, true);
    add_mesh("ShadowPedestal", cube_id, WorldCoord3{0.0, 0.65, 1.6},
             Quat::from_axis_angle(Vec3::unit_y(), -0.30f), Float3{1.3f, 1.3f, 1.3f},
             Float4{0.86f, 0.78f, 0.34f, 1.0f}, 0.52f, 0.12f, true);

    // Shadow-casting local PointLight (exercises camera-relative double-precision local light + shadow matrices at 100 km!)
    {
        const ecs::Entity pt = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("WarmTorch");
        world.add_component(pt, nc);
        ecs::TransformComponent ptf{};
        const WorldCoord3 pt_rel{0.5, 2.4, 0.9};
        ptf.position = make_local(pt_rel);
        world.add_component(pt, ptf);
        if (attach_double_world_coords) {
            world.add_component(pt, ecs::WorldCoordComponent{base_world + pt_rel});
        }
        ecs::PointLightComponent pl{};
        pl.color = Float3{1.0f, 0.72f, 0.36f};
        pl.intensity = 14.0f;
        pl.range = 14.0f;
        pl.cast_shadows = true;
        world.add_component(pt, pl);
    }

    // GPU-instanced Foliage cluster (exercises FoliageRenderer camera-relative double subtraction & culling at 100 km!)
    {
        auto fdata = std::make_shared<terrain::FoliageData>();
        terrain::FoliageLayerDesc ldesc{};
        ldesc.name = "LwcShrubs";
        ldesc.mesh_uri = "proc://sphere";
        ldesc.mesh_asset_id = sphere_id;
        ldesc.albedo = Float4{0.18f, 0.52f, 0.22f, 1.0f};
        ldesc.roughness = 0.75f;
        ldesc.metallic = 0.0f;
        ldesc.wind_strength = 0.0f;
        ldesc.cull_distance_m = 80.0f;
        ldesc.cast_shadows = true;
        auto& layer = fdata->add_layer(ldesc);
        const std::array<WorldCoord3, 6> shrub_offsets{{
            WorldCoord3{-3.6, 0.35, 1.2},
            WorldCoord3{-3.2, 0.35, -2.5},
            WorldCoord3{3.5, 0.35, 1.4},
            WorldCoord3{3.2, 0.35, -2.2},
            WorldCoord3{-0.8, 0.35, 3.2},
            WorldCoord3{1.1, 0.35, 3.0},
        }};
        for (size_t si = 0u; si < shrub_offsets.size(); ++si) {
            terrain::FoliageInstance fi{};
            fi.position = attach_double_world_coords
                ? shrub_offsets[si].to_float3_lossy()
                : make_local(shrub_offsets[si]);
            fi.rotation = Quat::from_axis_angle(Vec3::unit_y(), static_cast<float>(si) * 0.7f);
            fi.scale = 0.45f + 0.05f * static_cast<float>(si % 3u);
            fi.instance_uid = fdata->next_uid();
            layer.instances.push_back(fi);
        }
        fdata->bump_revision();

        const ecs::Entity fent = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("LwcFoliage");
        world.add_component(fent, nc);
        ecs::TransformComponent ftf{};
        ftf.position = attach_double_world_coords ? Float3{0.0f, 0.0f, 0.0f} : make_local(WorldCoord3::zero());
        world.add_component(fent, ftf);
        if (attach_double_world_coords) {
            world.add_component(fent, ecs::WorldCoordComponent{base_world});
        }
        ecs::FoliageComponent fcomp{};
        fcomp.foliage_data = fdata;
        fcomp.visible = true;
        fcomp.cast_shadows = true;
        world.add_component(fent, fcomp);
    }

    const ecs::Entity sun = world.create_entity();
    ecs::DirectionalLightComponent dl{};
    dl.direction = Float3{-0.45f, -0.82f, -0.35f};
    dl.color = Float3{1.0f, 0.96f, 0.90f};
    dl.intensity = 3.2f;
    dl.cast_shadows = true;
    world.add_component(sun, dl);

    const ecs::Entity cam = world.create_entity();
    ecs::TransformComponent ctf{};
    const WorldCoord3 cam_rel{0.0, 3.8, 9.8};
    ctf.position = make_local(cam_rel);
    const Vec3 fwd = normalize(Vec3(0.0f, 1.0f, -0.4f) - Vec3(0.0f, 3.8f, 9.8f));
    const float pitch = std::asin(std::clamp(fwd.y, -1.0f, 1.0f));
    const float yaw = std::atan2(-fwd.x, -fwd.z);
    ctf.rotation = Quat::from_axis_angle(Vec3::unit_y(), yaw) *
                   Quat::from_axis_angle(Vec3::unit_x(), pitch);
    world.add_component(cam, ctf);
    if (attach_double_world_coords) {
        world.add_component(cam, ecs::WorldCoordComponent{base_world + cam_rel});
    }
    ecs::CameraComponent cc{};
    cc.fov_y_deg = 55.0f;
    cc.near_z = 0.1f;
    cc.far_z = 300.0f;
    cc.primary = true;
    world.add_component(cam, cc);

    ecs::propagate_transforms(world);
    if (out_hero_ent) *out_hero_ent = hero;
    if (out_cam_ent) *out_cam_ent = cam;
}

STRATUM_TEST(lwc_gpu_scene_parity_0_2km_10km_100km_vvl_syncval) {
    const bool vvl_avail = test::ensure_validation_layer();

    auto render_at = [&](const WorldCoord3& base_world,
                         bool attach_double_world_coords,
                         bool use_camera_relative,
                         bool exact_focus_origin = false) -> test::PpmImage {
        ecs::World world;
        assets::AssetRegistry assets;
        build_hero_shadow_terrain_scene(
            world, assets,
            exact_focus_origin ? WorldCoord3::zero() : base_world,
            attach_double_world_coords);

        WorldOriginState origin_state = make_world_origin_state(WorldOriginConfig{});
        if (!attach_double_world_coords) {
            if (exact_focus_origin) {
                origin_state.origin_world_m = base_world;
            } else {
                const SectorCoord3 sec = world_to_sector(base_world, kDefaultSectorSizeMeters);
                origin_state.origin_world_m = sector_to_origin_world(sec, kDefaultSectorSizeMeters);
                origin_state.sector_x = sec.x;
                origin_state.sector_y = sec.y;
                origin_state.sector_z = sec.z;
            }
        }

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.width = 480u;
        cfg.height = 270u;
        cfg.enable_validation = true;
        cfg.require_validation = vvl_avail;
        cfg.enable_sync_validation = vvl_avail;
        cfg.enable_camera_relative_rendering = use_camera_relative;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        renderer.set_world_origin(origin_state);

        renderer.set_shader_time(0.0f);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        FrameStats fstats{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fstats).has_value());
        STRATUM_EXPECT_EQ(renderer.terrain_gpu_stats().terrain_count, 1u);
        STRATUM_EXPECT_EQ(renderer.foliage_gpu_stats().total_instances, 6u);

        // Verify HDR has zero NaN/Inf
        std::vector<float> hdr_px;
        uint32_t hw = 0u, hh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr_px, hw, hh).has_value());
        uint64_t non_finite = 0ULL;
        for (float v : hdr_px) {
            if (!std::isfinite(v)) ++non_finite;
        }
        STRATUM_EXPECT_EQ(non_finite, 0ULL);

        std::vector<uint8_t> ldr;
        uint32_t lw = 0u, lh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(ldr, lw, lh).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
        return rgba8_to_ppm(ldr, lw, lh);
    };

    const std::array<WorldCoord3, 4> sites{{
        WorldCoord3{0.0, 0.0, 0.0},
        WorldCoord3{2000.0, 0.0, -2000.0},
        WorldCoord3{10000.0, 120.0, -10000.0},
        WorldCoord3{100000.0, 500.0, -100000.0},
    }};

    // 1. Camera-relative double-precision GPU rendering parity (WorldCoordComponent at +/-100 km, origin=0)
    {
        const test::PpmImage ref = render_at(sites[0], true, true, false);
        for (size_t i = 1u; i < sites.size(); ++i) {
            const test::PpmImage img = render_at(sites[i], true, true, false);
            const test::ImageCompareMetrics cm = test::compare_images(img, ref);
            STRATUM_EXPECT_TRUE(cm.dimensions_match);
            const double psnr = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
            std::printf("[LWC GPU CameraRel+WorldCoord] site=(%.0f,%.0f,%.0f) PSNR=%.2f dB SSIM=%.6f max_diff=%u\n",
                        sites[i].x, sites[i].y, sites[i].z, psnr, cm.ssim, cm.max_channel_diff);
            STRATUM_EXPECT_TRUE(psnr >= 45.0);
            STRATUM_EXPECT_TRUE(cm.ssim >= 0.995);
        }
    }

    // 2. Floating-origin 512m sector rebase (standard float32 TransformComponent at arbitrary sector offset up to 500m!)
    //    paired with camera-relative GPU transform subtraction across +/-2km, +/-10km, +/-100km!
    {
        const test::PpmImage ref = render_at(sites[0], false, true, false);
        for (size_t i = 1u; i < sites.size(); ++i) {
            const test::PpmImage img = render_at(sites[i], false, true, false);
            const test::ImageCompareMetrics cm = test::compare_images(img, ref);
            STRATUM_EXPECT_TRUE(cm.dimensions_match);
            const double psnr = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
            std::printf("[LWC GPU FloatingOriginSector+CamRel] site=(%.0f,%.0f,%.0f) PSNR=%.2f dB SSIM=%.6f max_diff=%u\n",
                        sites[i].x, sites[i].y, sites[i].z, psnr, cm.ssim, cm.max_channel_diff);
            STRATUM_EXPECT_TRUE(psnr >= 45.0);
            STRATUM_EXPECT_TRUE(cm.ssim >= 0.995);
        }
    }

    // 3. Pure Floating-Origin focus rebase (enable_camera_relative_rendering=false, origin rebased onto site)
    {
        const test::PpmImage ref = render_at(sites[0], false, false, true);
        for (size_t i = 1u; i < sites.size(); ++i) {
            const test::PpmImage img = render_at(sites[i], false, false, true);
            const test::ImageCompareMetrics cm = test::compare_images(img, ref);
            STRATUM_EXPECT_TRUE(cm.dimensions_match);
            const double psnr = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
            std::printf("[LWC GPU FloatingOriginFocus] site=(%.0f,%.0f,%.0f) PSNR=%.2f dB SSIM=%.6f max_diff=%u\n",
                        sites[i].x, sites[i].y, sites[i].z, psnr, cm.ssim, cm.max_channel_diff);
            STRATUM_EXPECT_TRUE(psnr >= 45.0);
            STRATUM_EXPECT_TRUE(cm.ssim >= 0.995);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

struct VelocityMatch {
    double max_diff = 0.0;       // Largest same-pixel difference
    size_t edge_pixels = 0u;     // Differ at the same pixel but equal a direct neighbour in the reference
    size_t unmatched_pixels = 0u; // Match nothing nearby: a real velocity error
};

// Compares two RG32F velocity images. Rebasing the origin changes the last bits of vertex positions, so a pixel on
// a silhouette can land on the other surface and show that surface's velocity. Such a pixel equals one of its
// neighbours in the reference; a wrong motion vector does not.
VelocityMatch match_velocity(const std::vector<float>& ref, const std::vector<float>& img,
                             uint32_t width, uint32_t height, double tolerance) {
    VelocityMatch out{};
    if (ref.size() != img.size() || ref.size() != static_cast<size_t>(width) * height * 2u) {
        out.unmatched_pixels = std::numeric_limits<size_t>::max();
        return out;
    }
    for (int32_t y = 0; y < static_cast<int32_t>(height); ++y) {
        for (int32_t x = 0; x < static_cast<int32_t>(width); ++x) {
            const size_t at = (static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 2u;
            auto diff_to = [&](int32_t rx, int32_t ry) {
                const size_t r = (static_cast<size_t>(ry) * width + static_cast<size_t>(rx)) * 2u;
                const double du = std::abs(static_cast<double>(img[at]) - static_cast<double>(ref[r]));
                const double dv = std::abs(static_cast<double>(img[at + 1u]) - static_cast<double>(ref[r + 1u]));
                return std::isfinite(du) && std::isfinite(dv) ? std::max(du, dv)
                                                              : std::numeric_limits<double>::infinity();
            };
            const double same = diff_to(x, y);
            out.max_diff = std::max(out.max_diff, same);
            if (same <= tolerance) continue;
            bool neighbour = false;
            for (int32_t dy = -1; dy <= 1 && !neighbour; ++dy) {
                for (int32_t dx = -1; dx <= 1 && !neighbour; ++dx) {
                    const int32_t rx = x + dx;
                    const int32_t ry = y + dy;
                    if (rx < 0 || ry < 0 || rx >= static_cast<int32_t>(width) || ry >= static_cast<int32_t>(height)) continue;
                    neighbour = diff_to(rx, ry) <= tolerance;
                }
            }
            if (neighbour) ++out.edge_pixels;
            else ++out.unmatched_pixels;
        }
    }
    return out;
}

STRATUM_TEST(lwc_gpu_midrun_rebase_nextgen_taa_zero_velocity_spike) {
    const bool vvl_avail = test::ensure_validation_layer();

    auto run_taa_sequence = [&](uint32_t rebase_count_on_frame3,
                                bool move_scene,
                                std::vector<float>& out_vel_on_rebase_frame,
                                test::PpmImage& out_final_img) {
        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        ecs::Entity hero = ecs::Entity::null();
        ecs::Entity cam = ecs::Entity::null();
        build_hero_shadow_terrain_scene(sess.world(), sess.assets(), WorldCoord3::zero(), false, &hero, &cam);
        sess.set_has_scene(true);

        Renderer renderer;
        RendererConfig rcfg = RendererConfig::nextgen_defaults();
        rcfg.headless = true;
        rcfg.width = 480u;
        rcfg.height = 270u;
        rcfg.enable_validation = true;
        rcfg.require_validation = vvl_avail;
        rcfg.enable_sync_validation = vvl_avail;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        sess.set_origin_rebase_observer([&renderer](const WorldOriginRebaseEvent& ev) {
            renderer.notify_world_origin_rebased(ev);
        });

        for (uint32_t frame = 0u; frame < 6u; ++frame) {
            if (move_scene && frame > 0u) {
                if (auto* htf = sess.world().get<ecs::TransformComponent>(hero)) {
                    htf->position.x += 0.12f;
                    htf->dirty = true;
                }
                if (auto* ctf = sess.world().get<ecs::TransformComponent>(cam)) {
                    ctf->position.x += 0.05f;
                    ctf->dirty = true;
                }
                ecs::propagate_transforms(sess.world());
            }

            if (frame == 3u) {
                for (uint32_t r = 0u; r < rebase_count_on_frame3; ++r) {
                    const double step = static_cast<double>(r + 1u) * 512.0;
                    STRATUM_EXPECT_TRUE(sess.rebase_world_origin(WorldCoord3{step, 0.0, -step}).has_value());
                }
            }

            renderer.set_shader_time(static_cast<float>(frame) * (1.0f / 60.0f));
            STRATUM_EXPECT_TRUE(renderer.render_world(sess.world(), sess.assets()).has_value());

            if (frame == 3u) {
                uint32_t vw = 0u, vh = 0u;
                STRATUM_EXPECT_TRUE(renderer.readback_velocity_rg32f(out_vel_on_rebase_frame, vw, vh).has_value());
                STRATUM_EXPECT_EQ(vw, 480u);
                STRATUM_EXPECT_EQ(vh, 270u);
            }
        }

        std::vector<uint8_t> ldr;
        uint32_t lw = 0u, lh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(ldr, lw, lh).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        out_final_img = rgba8_to_ppm(ldr, lw, lh);
        renderer.shutdown();
        sess.shutdown();
    };

    // 1. Stationary scene across rebase: exact zero velocity & exact TAA parity!
    {
        std::vector<float> vel_base;
        std::vector<float> vel_rebased;
        test::PpmImage img_base{};
        test::PpmImage img_rebased{};
        run_taa_sequence(0u, false, vel_base, img_base);
        run_taa_sequence(1u, false, vel_rebased, img_rebased);

        STRATUM_EXPECT_EQ(vel_base.size(), vel_rebased.size());
        double max_vel_diff = 0.0;
        double max_abs_rebased_vel = 0.0;
        for (size_t i = 0u; i < vel_base.size(); ++i) {
            STRATUM_EXPECT_TRUE(std::isfinite(vel_rebased[i]));
            max_abs_rebased_vel = std::max(max_abs_rebased_vel, std::abs(static_cast<double>(vel_rebased[i])));
            max_vel_diff = std::max(max_vel_diff, std::abs(static_cast<double>(vel_rebased[i] - vel_base[i])));
        }
        const test::ImageCompareMetrics cm = test::compare_images(img_rebased, img_base);
        const double psnr = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
        std::printf("[LWC TAA Rebase Stationary] vel_max_diff=%.6f max_abs_vel=%.6f PSNR=%.2f dB SSIM=%.6f\n",
                    max_vel_diff, max_abs_rebased_vel, psnr, cm.ssim);
        STRATUM_EXPECT_TRUE(max_vel_diff <= 1e-3);
        STRATUM_EXPECT_TRUE(max_abs_rebased_vel <= 1e-3);
        STRATUM_EXPECT_TRUE(psnr >= 45.0);
        STRATUM_EXPECT_TRUE(cm.ssim >= 0.995);
    }

    // 2. Smoothly moving hero + camera across single & multi-rebase between two rendered frames:
    //    exact motion vectors preserved, ZERO velocity spike, proper multi-rebase accumulation!
    {
        std::vector<float> vel_base;
        std::vector<float> vel_rebased;
        std::vector<float> vel_multi_rebased;
        test::PpmImage img_base{};
        test::PpmImage img_rebased{};
        test::PpmImage img_multi_rebased{};
        run_taa_sequence(0u, true, vel_base, img_base);
        run_taa_sequence(1u, true, vel_rebased, img_rebased);
        run_taa_sequence(2u, true, vel_multi_rebased, img_multi_rebased);

        STRATUM_EXPECT_EQ(vel_base.size(), vel_rebased.size());
        STRATUM_EXPECT_EQ(vel_base.size(), vel_multi_rebased.size());
        double max_abs_base_vel = 0.0;
        for (const float v : vel_base) {
            max_abs_base_vel = std::max(max_abs_base_vel, std::abs(static_cast<double>(v)));
        }
        const VelocityMatch single = match_velocity(vel_base, vel_rebased, 480u, 270u, 1e-4);
        const VelocityMatch multi = match_velocity(vel_base, vel_multi_rebased, 480u, 270u, 1e-4);
        // At most 0.05% of the pixels may resolve to the other side of an edge.
        constexpr size_t kMaxEdgePixels = 480u * 270u / 2000u;
        const test::ImageCompareMetrics cm = test::compare_images(img_rebased, img_base);
        const double psnr = std::isfinite(cm.psnr_db) ? cm.psnr_db : 120.0;
        std::printf("[LWC TAA Rebase Moving] base_vel=%.6f vel_max_diff=%.6f edge_pixels=%zu PSNR=%.2f dB SSIM=%.6f\n",
                    max_abs_base_vel, single.max_diff, single.edge_pixels, psnr, cm.ssim);
        STRATUM_EXPECT_TRUE(max_abs_base_vel > 1e-4); // Proves real motion vectors were active!
        STRATUM_EXPECT_EQ(single.unmatched_pixels, 0u);
        STRATUM_EXPECT_TRUE(single.edge_pixels <= kMaxEdgePixels);
        STRATUM_EXPECT_TRUE(psnr >= 45.0);
        STRATUM_EXPECT_TRUE(cm.ssim >= 0.995);

        const test::ImageCompareMetrics cm2 = test::compare_images(img_multi_rebased, img_base);
        const double psnr2 = std::isfinite(cm2.psnr_db) ? cm2.psnr_db : 120.0;
        std::printf("[LWC TAA Multi-Rebase x2 Moving] vel_max_diff=%.6f edge_pixels=%zu PSNR=%.2f dB SSIM=%.6f\n",
                    multi.max_diff, multi.edge_pixels, psnr2, cm2.ssim);
        STRATUM_EXPECT_EQ(multi.unmatched_pixels, 0u);
        STRATUM_EXPECT_TRUE(multi.edge_pixels <= kMaxEdgePixels);
        STRATUM_EXPECT_TRUE(psnr2 >= 45.0);
        STRATUM_EXPECT_TRUE(cm2.ssim >= 0.995);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_gpu_pcg_4x4km_streaming_rebase_live_render) {
    TempDirGuard tmp("lwc_gpu_pcg4k");
    const bool vvl_avail = test::ensure_validation_layer();

    {
        world::PcgEnvironmentSpec spec = world::make_pcg_preset_4x4km(42015ULL);
        spec.resolution = 129u;
        spec.erosion.hydraulic_droplets = 4000u;
        spec.erosion.thermal_iterations = 6u;
        for (auto& r : spec.scatter_rules) {
            r.max_instances = std::min(r.max_instances, 350u);
        }

        auto env_res = world::generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;
        auto bake_res = world::bake_pcg_streaming_cells(*env_res, tmp.path / "pcg_4x4km");
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 16u);

        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        wcfg.max_commits_per_frame_override = 4u;
        STRATUM_EXPECT_TRUE(sess.load_world_partition(bake_res->partition_manifest_path, wcfg).has_value());

        Renderer renderer;
        RendererConfig rcfg = RendererConfig::nextgen_defaults();
        rcfg.headless = true;
        rcfg.width = 480u;
        rcfg.height = 270u;
        rcfg.enable_validation = true;
        rcfg.require_validation = vvl_avail;
        rcfg.enable_sync_validation = vvl_avail;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        sess.set_origin_rebase_observer([&renderer](const WorldOriginRebaseEvent& ev) {
            renderer.notify_world_origin_rebased(ev.local_shift);
        });

        // Locate primary camera entity in base scene
        ecs::Entity cam_ent = ecs::Entity::null();
        sess.world().each<ecs::CameraComponent>([&](ecs::Entity e, const ecs::CameraComponent&) {
            cam_ent = e;
        });
        STRATUM_EXPECT_TRUE(cam_ent.is_valid());

        const std::array<WorldCoord3, 5> waypoints{{
            WorldCoord3{-1500.0, 260.0, -1500.0},
            WorldCoord3{-750.0, 260.0, -750.0},
            WorldCoord3{0.0, 260.0, 0.0},
            WorldCoord3{750.0, 260.0, 750.0},
            WorldCoord3{1500.0, 260.0, 1500.0},
        }};

        uint32_t rebases = 0u;
        uint64_t spurious_unloads = 0ULL;
        for (size_t wi = 0u; wi < waypoints.size(); ++wi) {
            auto* ctf = sess.world().get<ecs::TransformComponent>(cam_ent);
            ctf->position = sess.world_to_local_coord(waypoints[wi]).to_float3();
            ctf->rotation = Quat::from_axis_angle(Vec3::unit_x(), radians(-28.0f));
            ctf->dirty = true;
            ecs::propagate_transforms(sess.world());

            sess.world_streamer()->set_primary_source(Vec3(ctf->position));
            STRATUM_EXPECT_TRUE(sess.world_streamer()->update().has_value());
            STRATUM_EXPECT_TRUE(sess.world_streamer()->flush_pending(true).has_value());
            const uint64_t unloads_pre = sess.world_streamer()->stats().total_cells_unloaded;

            auto rres = sess.maybe_rebase_world_origin(Vec3(ctf->position));
            STRATUM_EXPECT_TRUE(rres.has_value());
            if (*rres) {
                ++rebases;
                STRATUM_EXPECT_TRUE(sess.world_streamer()->update().has_value());
                spurious_unloads += (sess.world_streamer()->stats().total_cells_unloaded - unloads_pre);
            }

            renderer.set_shader_time(static_cast<float>(wi) * 0.1f);
            STRATUM_EXPECT_TRUE(renderer.render_world(sess.world(), sess.assets()).has_value());
            FrameStats fs_out{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_out).has_value());
            STRATUM_EXPECT_TRUE(renderer.terrain_gpu_stats().terrain_count >= 1u);

            std::vector<float> hdr_px;
            uint32_t hw = 0u, hh = 0u;
            STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr_px, hw, hh).has_value());
            uint64_t non_finite = 0ULL;
            for (float v : hdr_px) {
                if (!std::isfinite(v)) ++non_finite;
            }
            STRATUM_EXPECT_EQ(non_finite, 0ULL);
        }

        STRATUM_EXPECT_TRUE(rebases >= 4u);
        STRATUM_EXPECT_EQ(spurious_unloads, 0ULL);
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_gpu_cli_validate_lwc_vulkan) {
#if defined(STRATUM_CLI_PATH) && !defined(_WIN32)
    const bool vvl_avail = test::ensure_validation_layer();
    std::string cmd = std::string("'") + STRATUM_CLI_PATH +
                      "' validate-lwc --backend vulkan --gpu 1 --distances 0,2000,10000,100000 --json";
    if (vvl_avail) {
        cmd += " --sync-validation";
    }
    cmd += " 2>/dev/null";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    STRATUM_EXPECT_TRUE(pipe != nullptr);
    std::string out;
    if (pipe) {
        char buf[4096];
        while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
            out += buf;
        }
        const int st = ::pclose(pipe);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        STRATUM_EXPECT_EQ(rc, 0);
    }
    auto jres = scene::parse_json(out);
    STRATUM_EXPECT_TRUE(jres.has_value());
    if (jres) {
        STRATUM_EXPECT_TRUE(jres->find("ok") && jres->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(jres->find("rebase_velocity_checked") && jres->find("rebase_velocity_checked")->bool_val);
        STRATUM_EXPECT_TRUE(jres->find("rebase_velocity_ok") && jres->find("rebase_velocity_ok")->bool_val);
        STRATUM_EXPECT_TRUE(jres->find("vk_validation_errors") && jres->find("vk_validation_errors")->number_val == 0.0);
        STRATUM_EXPECT_TRUE(jres->find("live_bytes") && jres->find("live_bytes")->number_val == 0.0);
    }
#endif
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_large_world_coords_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
