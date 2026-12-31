#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

// Dynamically locates host Khronos VVL layer when present so macOS MoltenVK without LunarG SDK stays green.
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

struct NvmeTempDir {
    fs::path path;
    explicit NvmeTempDir(std::string_view tag) {
        static std::atomic<uint64_t> counter{0ULL};
        const fs::path base = fs::current_path() / "_scratch_vfx_gpu";
        path = base / (std::string(tag) + "_" +
                       std::to_string(core::os_pid()) + "_" +
                       std::to_string(counter.fetch_add(1ULL)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::path parent = path.parent_path();
        if (fs::is_empty(parent, ec)) {
            fs::remove(parent, ec);
        }
    }
};

double mean_abs_diff_rgb(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        sum += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    }
    return sum / static_cast<double>(a.size());
}

Quat make_look_at(Vec3 eye, Vec3 target) {
    const Vec3 fwd = normalize(target - eye);
    Vec3 right = cross(fwd, Vec3(0.0f, 1.0f, 0.0f));
    if (length_sq(right) < 1e-6f) right = Vec3(1.0f, 0.0f, 0.0f);
    right = normalize(right);
    const Vec3 up = cross(right, fwd);
    const Vec3 z_axis = -fwd;
    const float m00 = right.x, m01 = up.x, m02 = z_axis.x;
    const float m10 = right.y, m11 = up.y, m12 = z_axis.y;
    const float m20 = right.z, m21 = up.z, m22 = z_axis.z;
    const float tr = m00 + m11 + m22;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        return normalize(Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s));
    }
    if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        return normalize(Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s));
    }
    if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        return normalize(Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s));
    }
    const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
    return normalize(Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s));
}

void add_solid_box(ecs::World& world, assets::AssetRegistry& assets, const char* name, Float3 pos, Float3 scale, Float4 col) {
    auto mesh_id = assets.load_mesh("proc://cube");
    if (!mesh_id) return;
    ecs::Entity e = world.create_entity();
    ecs::NameComponent nc{}; nc.set_name(name); world.add_component(e, nc);
    ecs::TransformComponent tf{}; tf.position = pos; tf.scale = scale; tf.dirty = true; world.add_component(e, tf);
    ecs::MeshRendererComponent mr{}; mr.mesh_asset_id = *mesh_id; world.add_component(e, mr);
    ecs::MaterialComponent mc{}; mc.base_color = col; mc.roughness = 0.7f; world.add_component(e, mc);
}

particles::VfxAsset make_gpu_vfx_asset(float soft_fade_dist) {
    particles::VfxAsset asset{};
    asset.name = "GpuVerifyVfx";
    asset.seed = 9001u;
    asset.max_total_particles = 1024u;
    asset.max_sub_emitter_depth = 2u;

    particles::VfxEmitterStage embers{};
    embers.name = "curl_embers";
    embers.render_mode = particles::VfxRenderMode::SoftBillboard;
    embers.shape = particles::VfxEmitterShape::Sphere;
    embers.blend_mode = particles::ParticleBlendMode::Additive;
    embers.max_particles = 64u;
    embers.spawn_rate = 0.0f;
    embers.bursts.push_back(particles::VfxBurstEvent{0.0f, 18u});
    embers.shape_radius = 0.4f;
    embers.speed_min = 0.5f;
    embers.speed_max = 1.2f;
    embers.lifetime_min = 2.0f;
    embers.lifetime_max = 3.0f;
    embers.soft_fade_dist = soft_fade_dist;
    embers.size_over_life.values = {1.35f, 1.35f, 1.35f, 1.35f};
    embers.color_over_life.values = {
        Float4{1.0f, 0.75f, 0.25f, 1.0f},
        Float4{1.0f, 0.45f, 0.12f, 0.9f},
        Float4{1.0f, 0.25f, 0.05f, 0.8f},
        Float4{0.9f, 0.15f, 0.02f, 0.7f},
    };
    embers.force_field.curl_strength = 5.5f;
    embers.force_field.curl_octaves = 2u;
    embers.collision.enabled = true;
    embers.collision.ground_plane_y = 0.0f;
    embers.sub_emitters.push_back(particles::VfxSubEmitterLink{
        particles::VfxSubEmitterTrigger::OnCollision, "sparks", 2u, 0.2f, 1.0f
    });

    particles::VfxEmitterStage sparks{};
    sparks.name = "sparks";
    sparks.render_mode = particles::VfxRenderMode::SoftBillboard;
    sparks.max_particles = 64u;
    sparks.spawn_rate = 0.0f;
    sparks.soft_fade_dist = soft_fade_dist;

    particles::VfxEmitterStage ribbon{};
    ribbon.name = "trail";
    ribbon.render_mode = particles::VfxRenderMode::Ribbon;
    ribbon.max_particles = 4u;
    ribbon.spawn_rate = 0.0f;
    ribbon.ribbon.max_points = 32u;
    ribbon.ribbon.lifetime_sec = 2.0f;
    ribbon.ribbon.min_vertex_distance = 0.03f;
    ribbon.ribbon.width_start = 0.65f;
    ribbon.ribbon.width_end = 0.20f;
    ribbon.ribbon.uv_scroll_speed = 2.5f;
    ribbon.color_over_life.values = {
        Float4{0.2f, 0.95f, 1.0f, 1.0f},
        Float4{0.2f, 0.6f, 1.0f, 0.9f},
        Float4{0.1f, 0.35f, 0.95f, 0.8f},
        Float4{0.1f, 0.2f, 0.8f, 0.6f},
    };

    particles::VfxEmitterStage shards{};
    shards.name = "shards";
    shards.render_mode = particles::VfxRenderMode::Mesh;
    shards.shape = particles::VfxEmitterShape::Sphere;
    shards.max_particles = 24u;
    shards.spawn_rate = 0.0f;
    shards.bursts.push_back(particles::VfxBurstEvent{0.0f, 12u});
    shards.shape_radius = 0.7f;
    shards.speed_min = 0.2f;
    shards.speed_max = 0.8f;
    shards.lifetime_min = 3.0f;
    shards.lifetime_max = 4.0f;
    shards.mesh.scale_min = 0.32f;
    shards.mesh.scale_max = 0.45f;
    shards.mesh.spin_min = Float3{-3.0f, -4.0f, -2.5f};
    shards.mesh.spin_max = Float3{3.0f, 4.0f, 2.5f};
    shards.mesh.tint = Float4{0.4f, 0.9f, 1.0f, 1.0f};

    asset.stages.push_back(std::move(embers));
    asset.stages.push_back(std::move(sparks));
    asset.stages.push_back(std::move(ribbon));
    asset.stages.push_back(std::move(shards));
    return asset;
}

std::vector<uint8_t> render_vfx_scene(bool enable_vfx,
                                      float soft_fade_dist,
                                      int sim_ticks,
                                      bool enable_billboards,
                                      bool enable_ribbon,
                                      bool enable_mesh,
                                      render::ParticleGpuStats* out_stats = nullptr,
                                      bool lwc_camera_relative = false) {
    const bool vvl_avail = ensure_host_vvl_layer_path();
    ecs::World world;
    assets::AssetRegistry assets;

    // Ground & close backdrop wall to test depth-buffer soft-particle fade
    add_solid_box(world, assets, "Ground", Float3{0.0f, -0.5f, 0.0f}, Float3{20.0f, 1.0f, 20.0f}, Float4{0.18f, 0.20f, 0.24f, 1.0f});
    add_solid_box(world, assets, "Wall", Float3{0.0f, 1.5f, -0.75f}, Float3{10.0f, 4.0f, 0.4f}, Float4{0.25f, 0.27f, 0.32f, 1.0f});

    ecs::Entity cam = world.create_entity();
    {
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 1.4f, 4.5f};
        tf.rotation = make_look_at(Vec3(0.0f, 1.4f, 4.5f), Vec3(0.0f, 1.1f, 0.0f));
        tf.dirty = true;
        world.add_component(cam, tf);
        ecs::CameraComponent cc{}; cc.fov_y_deg = 55.0f; cc.primary = true;
        world.add_component(cam, cc);
    }
    ecs::Entity sun = world.create_entity();
    {
        ecs::DirectionalLightComponent dl{};
        dl.direction = Float3{-0.4f, -0.8f, -0.5f};
        dl.intensity = 3.2f;
        world.add_component(sun, dl);
    }
    ecs::Entity vfx_ent = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("VfxAnchor"); world.add_component(vfx_ent, nc);
        ecs::TransformComponent tf{}; tf.position = Float3{0.0f, 1.2f, 0.0f}; tf.dirty = true;
        world.add_component(vfx_ent, tf);
    }
    ecs::propagate_transforms(world);

    particles::ParticleSystemCpu psys;
    if (enable_vfx) {
        particles::VfxAsset asset = make_gpu_vfx_asset(soft_fade_dist);
        asset.stages[0].enabled = enable_billboards;
        asset.stages[2].enabled = enable_ribbon;
        asset.stages[3].enabled = enable_mesh;
        STRATUM_EXPECT_TRUE(psys.attach_vfx_graph(vfx_ent, std::move(asset)).has_value());
        for (int t = 0; t < sim_ticks; ++t) {
            const float a = static_cast<float>(t) * 0.14f;
            if (auto* tf = world.get<ecs::TransformComponent>(vfx_ent)) {
                tf->position = Float3{std::sin(a) * 1.1f, 1.2f + std::cos(a * 0.5f) * 0.3f, 0.0f};
                tf->dirty = true;
            }
            ecs::propagate_transforms(world);
            psys.step(world, 1.0f / 60.0f);
        }
    }

    render::Renderer renderer;
    render::RendererConfig rcfg{};
    rcfg.headless = true;
    rcfg.width = 320u;
    rcfg.height = 180u;
    rcfg.enable_particles = true;
    rcfg.enable_camera_relative_rendering = lwc_camera_relative;
    rcfg.enable_validation = vvl_avail;
    rcfg.require_validation = vvl_avail;
    rcfg.enable_sync_validation = vvl_avail;
    STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());
    if (lwc_camera_relative) {
        WorldOriginState wo{};
        wo.origin_world_m = WorldCoord3{50000.0, 0.0, -50000.0};
        renderer.set_world_origin(wo);
    }

    std::vector<uint8_t> rgba;
    for (int f = 0; f < 3; ++f) {
        renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), enable_vfx ? &psys : nullptr);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
    }
    uint32_t w = 0u, h = 0u;
    render::FrameStats fstats{};
    (void)renderer.flush_and_readback_stats(fstats);
    STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba, w, h).has_value());
    if (out_stats) {
        *out_stats = renderer.particle_gpu_stats();
    }
    STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
    renderer.shutdown();
    psys.clear();
    return rgba;
}

} // namespace

STRATUM_TEST(vfx_gpu_soft_fade_ribbon_mesh_and_curl_evolution) {
    render::ParticleGpuStats st_all{};
    const auto px_off = render_vfx_scene(false, 0.0f, 0, false, false, false);
    const auto px_soft = render_vfx_scene(true, 1.8f, 20, true, false, false);
    const auto px_hard = render_vfx_scene(true, 0.0f, 20, true, false, false);
    const auto px_ribbon = render_vfx_scene(true, 0.4f, 22, false, true, false);
    const auto px_mesh = render_vfx_scene(true, 0.0f, 20, false, false, true, &st_all);
    const auto px_t45 = render_vfx_scene(true, 0.6f, 45, true, true, true);
    const auto px_t20 = render_vfx_scene(true, 0.6f, 20, true, true, true);

    const double d_soft_off = mean_abs_diff_rgb(px_soft, px_off);
    const double d_soft_hard = mean_abs_diff_rgb(px_soft, px_hard);
    const double d_rib_off = mean_abs_diff_rgb(px_ribbon, px_off);
    const double d_mesh_off = mean_abs_diff_rgb(px_mesh, px_off);
    const double d_evo = mean_abs_diff_rgb(px_t45, px_t20);
    std::printf("[VFX GPU Metrics] soft-off=%.3f soft-hard=%.3f rib-off=%.3f mesh-off=%.3f t45-t20=%.3f mesh_inst=%u\n",
                d_soft_off, d_soft_hard, d_rib_off, d_mesh_off, d_evo, st_all.vfx_mesh_particles);
    STRATUM_EXPECT_TRUE(d_soft_off > 0.25);
    STRATUM_EXPECT_TRUE(d_soft_hard > 0.5);
    STRATUM_EXPECT_TRUE(d_rib_off > 0.25);
    STRATUM_EXPECT_TRUE(d_mesh_off > 0.5);
    STRATUM_EXPECT_TRUE(d_evo > 0.5);
    STRATUM_EXPECT_TRUE(st_all.vfx_mesh_particles > 0u);
}

STRATUM_TEST(vfx_gpu_lwc_camera_relative_rendering) {
    render::ParticleGpuStats st_lwc{};
    const auto px_off = render_vfx_scene(false, 0.0f, 0, false, false, false, nullptr, true);
    const auto px_origin = render_vfx_scene(true, 0.6f, 24, true, true, true, nullptr, false);
    const auto px_lwc = render_vfx_scene(true, 0.6f, 24, true, true, true, &st_lwc, true);

    const double d_lwc_off = mean_abs_diff_rgb(px_lwc, px_off);
    const double d_lwc_origin = mean_abs_diff_rgb(px_lwc, px_origin);
    std::printf("[VFX LWC Metrics] lwc-off=%.3f lwc-origin=%.3f mesh_inst=%u\n",
                d_lwc_off, d_lwc_origin, st_lwc.vfx_mesh_particles);
    STRATUM_EXPECT_TRUE(d_lwc_off > 0.5);
    STRATUM_EXPECT_TRUE(d_lwc_origin < 1.0);
    STRATUM_EXPECT_TRUE(st_lwc.vfx_mesh_particles > 0u);
}

STRATUM_TEST(vfx_editor_inspector_drawer_960x600_and_1280x720) {
    const bool vvl_avail = ensure_host_vvl_layer_path();
    NvmeTempDir tmp("ed_vfx");
    const fs::path scene_path = tmp.path / "ed.stscene";
    const fs::path vfx_path = tmp.path / "fx.stvfx";
    STRATUM_EXPECT_TRUE(particles::save_stvfx_atomic(vfx_path, make_gpu_vfx_asset(0.6f)).has_value());

    scene::SceneDocument doc{};
    doc.name = "EditorVfxTest";
    scene::SceneCamera cam{};
    cam.name = "MainCam";
    cam.pos = Float3{0.0f, 2.0f, 6.0f};
    cam.look_at = Float3{0.0f, 1.0f, 0.0f};
    cam.primary = true;
    doc.cameras.push_back(cam);
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

    auto run_res = [&](uint32_t width, uint32_t height) {
        editor::EditorApp ed;
        editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = width;
        cfg.height = height;
        cfg.scene_path = scene_path;
        cfg.enable_validation = vvl_avail;
        cfg.auto_save = false;
        cfg.open_vfx_inspector = false;
        STRATUM_EXPECT_TRUE(ed.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(ed.load_vfx_asset_for_inspector(vfx_path).has_value());
        STRATUM_EXPECT_TRUE(ed.set_vfx_stage_override("curl_embers", 1.5f, 8.0f, 0.85f, true).has_value());
        STRATUM_EXPECT_TRUE(ed.trigger_vfx_preview_burst("curl_embers", 24u));

        STRATUM_EXPECT_TRUE(ed.step_frame(1.0f / 60.0f).has_value());
        const editor::UiRect tb_vfx_r = ed.vfx_toolbar_button_rect();
        STRATUM_EXPECT_TRUE(tb_vfx_r.w > 0.0f && tb_vfx_r.x >= 0.0f);
        STRATUM_EXPECT_TRUE(tb_vfx_r.x + tb_vfx_r.w <= static_cast<float>(width));
        std::vector<uint8_t> px_closed;
        uint32_t w = 0u, h = 0u;
        STRATUM_EXPECT_TRUE(ed.runtime().renderer().readback_ldr_rgba8(px_closed, w, h).has_value());

        ed.set_vfx_inspector_visible(true);
        const editor::UiRect vp = ed.viewport_rect();
        const editor::UiRect dr = ed.vfx_inspector_rect();
        STRATUM_EXPECT_TRUE(dr.x >= vp.x && dr.y >= vp.y);
        STRATUM_EXPECT_TRUE(dr.x + dr.w <= vp.x + vp.w + 0.5f);
        STRATUM_EXPECT_TRUE(dr.y + dr.h <= vp.y + vp.h + 0.5f);

        STRATUM_EXPECT_TRUE(ed.step_frame(1.0f / 60.0f).has_value());
        std::vector<uint8_t> px_open;
        STRATUM_EXPECT_TRUE(ed.runtime().renderer().readback_ldr_rgba8(px_open, w, h).has_value());
        STRATUM_EXPECT_TRUE(mean_abs_diff_rgb(px_closed, px_open) > 0.5);

        // Safe fallback on corrupt hot-reload inside Editor
        {
            std::ofstream ofs(vfx_path, std::ios::binary | std::ios::trunc);
            ofs << R"({"schema_version":1,"name":"broken","unknown":123,"stages":[]})";
        }
        std::string reload_err;
        STRATUM_EXPECT_TRUE(!ed.hot_reload_vfx_inspector(&reload_err).has_value());
        STRATUM_EXPECT_TRUE(!reload_err.empty());
        STRATUM_EXPECT_TRUE(!ed.vfx_inspector_last_error().empty());

        // Restore valid file for second resolution pass
        STRATUM_EXPECT_TRUE(particles::save_stvfx_atomic(vfx_path, make_gpu_vfx_asset(0.6f)).has_value());
        STRATUM_EXPECT_TRUE(ed.hot_reload_vfx_inspector().has_value());
        STRATUM_EXPECT_EQ(ed.runtime().renderer().context().validation_error_count(), 0ULL);
        ed.shutdown();
    };

    run_res(960u, 600u);
    run_res(1280u, 720u);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_vfx_authoring_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
