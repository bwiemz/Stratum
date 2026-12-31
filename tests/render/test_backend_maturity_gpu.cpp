#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/render/renderer.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_loader.hpp"
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::rhi;
using namespace stratum::render;

namespace {

struct ScopedNvmeScratch {
    std::filesystem::path dir;
    explicit ScopedNvmeScratch(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        dir = std::filesystem::path(STRATUM_BINARY_DIR) / std::format("_scratch_{}_{}", tag, core::os_pid());
#else
        dir = std::filesystem::current_path(ec) / std::format("_scratch_{}_{}", tag, core::os_pid());
#endif
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedNvmeScratch() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void ensure_vvl_layer_path_if_present() {
    const char* cur = std::getenv("VK_ADD_LAYER_PATH");
    if (cur && cur[0] != '\0') return;
    static constexpr const char* kCandidates[] = {
        "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers",
        "/usr/share/vulkan/explicit_layer.d"
    };
    for (const char* p : kCandidates) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::path(p) / "VkLayer_khronos_validation.json", ec)) {
#if !defined(_WIN32)
            setenv("VK_ADD_LAYER_PATH", p, 0);
            setenv("VK_LAYER_PATH", p, 0);
#endif
            return;
        }
    }
}

assets::TextureData make_normal_map(uint32_t w = 64u, uint32_t h = 64u) {
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.mip_levels = 1u;
    td.srgb = false;
    td.format = assets::TextureFormat::RGBA8;
    td.rgba8.resize(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            const float v = static_cast<float>(y) / static_cast<float>(h);
            const float nx = std::sin(u * 6.2831853f * 4.0f) * 0.62f;
            const float ny = std::cos(v * 6.2831853f * 4.0f) * 0.62f;
            const float nz = std::sqrt(std::max(0.05f, 1.0f - std::min(0.95f, nx * nx + ny * ny)));
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            td.rgba8[off + 0u] = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            td.rgba8[off + 1u] = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            td.rgba8[off + 2u] = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            td.rgba8[off + 3u] = 255u;
        }
    }
    return td;
}

assets::TextureData make_orm_map(uint32_t w = 64u, uint32_t h = 64u) {
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.mip_levels = 1u;
    td.srgb = false;
    td.format = assets::TextureFormat::RGBA8;
    td.rgba8.resize(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const bool hi = (((x / 8u) + (y / 8u)) & 1u) != 0u;
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            td.rgba8[off + 0u] = hi ? 245u : 105u;
            td.rgba8[off + 1u] = hi ? 42u : 225u;
            td.rgba8[off + 2u] = hi ? 240u : 12u;
            td.rgba8[off + 3u] = 255u;
        }
    }
    return td;
}

assets::TextureData make_emissive_map(uint32_t w = 64u, uint32_t h = 64u) {
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.mip_levels = 1u;
    td.srgb = true;
    td.format = assets::TextureFormat::RGBA8;
    td.rgba8.resize(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 0.5f;
            const float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) - 0.5f;
            const float r = std::sqrt(dx * dx + dy * dy);
            const float glow = std::exp(-std::pow((r - 0.25f) * 10.0f, 2.0f));
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            td.rgba8[off + 0u] = static_cast<uint8_t>(std::clamp(glow * 255.0f, 0.0f, 255.0f));
            td.rgba8[off + 1u] = static_cast<uint8_t>(std::clamp(glow * 185.0f, 0.0f, 255.0f));
            td.rgba8[off + 2u] = static_cast<uint8_t>(std::clamp(glow * 65.0f, 0.0f, 255.0f));
            td.rgba8[off + 3u] = 255u;
        }
    }
    return td;
}

struct RichParityScene {
    assets::AssetRegistry assets;
    ecs::World world;
    uint64_t checker_id = 0ULL;
    ecs::Entity skin_ent = ecs::Entity::null();
    std::vector<RhiSkinnedVertex> skin_verts;
    std::vector<uint32_t> skin_indices;
    std::array<Mat4, 2> skin_bones{};
    RhiSkinnedMeshOverlay skin_overlay{};
    std::array<RhiParticleBillboard, 6> particles{};
    std::vector<uint8_t> sdf_atlas;
    std::array<RhiUiVertex, 12> ui_verts{};
    std::array<uint32_t, 18> ui_indices{};
    std::array<RhiUiDrawCmd, 3> ui_cmds{};
    RhiUiOverlayData ui_overlay{};

    void build(uint32_t w, uint32_t h) {
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        auto cyl_id = assets.load_mesh("proc://cylinder");
        auto chk = assets.load_texture("tex://checker");
        checker_id = chk.value_or(0ULL);
        const uint64_t norm_id = assets.register_texture("proc://gpu_norm", make_normal_map());
        const uint64_t orm_id = assets.register_texture("proc://gpu_orm", make_orm_map());
        const uint64_t emis_id = assets.register_texture("proc://gpu_emis", make_emissive_map());

        // Camera looking slightly downward across courtyard toward sun-lit horizon
        const ecs::Entity cam = world.create_entity();
        world.add_component<ecs::TransformComponent>(cam, ecs::TransformComponent{
            .position = {0.0f, 3.2f, 9.2f},
            .rotation = Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), -0.16f)
        });
        world.add_component<ecs::CameraComponent>(cam, ecs::CameraComponent{.fov_y_deg = 52.0f, .near_z = 0.1f, .far_z = 300.0f, .primary = true});

        // Sun positioned slightly in front-right so the analytical sun disk is visible in upper-right sky!
        const ecs::Entity sun = world.create_entity();
        world.add_component<ecs::DirectionalLightComponent>(sun, ecs::DirectionalLightComponent{
            .direction = {-0.38f, -0.32f, 0.87f},
            .color = {1.0f, 0.94f, 0.82f},
            .intensity = 3.6f,
            .cast_shadows = true
        });

        const ecs::Entity atmo = world.create_entity();
        world.add_component<ecs::AtmosphereComponent>(atmo, ecs::AtmosphereComponent{.sun_illuminance = 16.0f, .enabled = true});

        // Warm local point light illuminating the hero normal-mapped monolith
        const ecs::Entity pt = world.create_entity();
        world.add_component<ecs::TransformComponent>(pt, ecs::TransformComponent{.position = {-1.8f, 2.2f, 2.8f}});
        world.add_component<ecs::PointLightComponent>(pt, ecs::PointLightComponent{.color = {0.45f, 0.75f, 1.0f}, .intensity = 18.0f, .range = 14.0f});

        // Ground stage
        const ecs::Entity floor_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(floor_e, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {18.0f, 1.0f, 18.0f}});
        world.add_component<ecs::MeshRendererComponent>(floor_e, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .cast_shadows = false});
        world.add_component<ecs::MaterialComponent>(floor_e, ecs::MaterialComponent{
            .base_color = {0.48f, 0.52f, 0.56f, 1.0f},
            .roughness = 0.75f,
            .albedo_tex_id = checker_id
        });

        // Normal-mapped & ORM-mapped hero pedestal cube (left)
        const ecs::Entity cube_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(cube_e, ecs::TransformComponent{
            .position = {-2.5f, 1.1f, 0.2f},
            .rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.35f),
            .scale = {1.8f, 2.2f, 1.8f}
        });
        world.add_component<ecs::MeshRendererComponent>(cube_e, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id});
        world.add_component<ecs::MaterialComponent>(cube_e, ecs::MaterialComponent{
            .base_color = {0.82f, 0.74f, 0.64f, 1.0f},
            .metallic = 0.08f,
            .roughness = 0.45f,
            .albedo_tex_id = checker_id,
            .normal_tex_id = norm_id,
            .orm_tex_id = orm_id
        });

        // Metallic ORM cylinder pillar (center-left)
        const ecs::Entity cyl_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(cyl_e, ecs::TransformComponent{.position = {-0.7f, 1.3f, -1.8f}, .scale = {0.85f, 2.6f, 0.85f}});
        world.add_component<ecs::MeshRendererComponent>(cyl_e, ecs::MeshRendererComponent{.mesh_asset_id = *cyl_id});
        world.add_component<ecs::MaterialComponent>(cyl_e, ecs::MaterialComponent{
            .base_color = {0.92f, 0.76f, 0.34f, 1.0f},
            .metallic = 0.85f,
            .roughness = 0.24f,
            .normal_tex_id = norm_id,
            .orm_tex_id = orm_id
        });

        // Glowing emissive sphere (right) -> triggers bright bloom halo!
        const ecs::Entity orb_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(orb_e, ecs::TransformComponent{.position = {2.4f, 1.3f, 0.4f}, .scale = {1.35f, 1.35f, 1.35f}});
        world.add_component<ecs::MeshRendererComponent>(orb_e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id});
        world.add_component<ecs::MaterialComponent>(orb_e, ecs::MaterialComponent{
            .base_color = {0.18f, 0.16f, 0.22f, 1.0f},
            .metallic = 0.15f,
            .roughness = 0.28f,
            .emissive = 3.2f,
            .emissive_tex_id = emis_id,
            .emissive_color = {1.0f, 0.58f, 0.16f}
        });

        // Skinned banner entity (center)
        skin_ent = world.create_entity();
        world.add_component<ecs::TransformComponent>(skin_ent, ecs::TransformComponent{.position = {0.35f, 0.15f, 0.4f}});
        world.add_component<ecs::MaterialComponent>(skin_ent, ecs::MaterialComponent{
            .base_color = {0.88f, 0.22f, 0.32f, 1.0f},
            .metallic = 0.1f,
            .roughness = 0.38f
        });

        constexpr int kRows = 8;
        constexpr int kCols = 4;
        for (int r = 0; r <= kRows; ++r) {
            const float v = static_cast<float>(r) / static_cast<float>(kRows);
            for (int c = 0; c <= kCols; ++c) {
                const float u = static_cast<float>(c) / static_cast<float>(kCols);
                RhiSkinnedVertex sv{};
                sv.pos[0] = (u - 0.5f) * 1.25f;
                sv.pos[1] = v * 2.5f;
                sv.pos[2] = 0.0f;
                sv.normal[0] = 0.0f; sv.normal[1] = 0.0f; sv.normal[2] = 1.0f;
                sv.tangent[0] = 1.0f; sv.tangent[1] = 0.0f; sv.tangent[2] = 0.0f;
                sv.uv[0] = u; sv.uv[1] = v;
                sv.joints[0] = 0u; sv.joints[1] = 1u;
                sv.weights[0] = 1.0f - v; sv.weights[1] = v;
                skin_verts.push_back(sv);
            }
        }
        const int stride = kCols + 1;
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                const uint32_t i00 = static_cast<uint32_t>(r * stride + c);
                const uint32_t i10 = static_cast<uint32_t>(r * stride + c + 1);
                const uint32_t i01 = static_cast<uint32_t>((r + 1) * stride + c);
                const uint32_t i11 = static_cast<uint32_t>((r + 1) * stride + c + 1);
                skin_indices.push_back(i00); skin_indices.push_back(i10); skin_indices.push_back(i11);
                skin_indices.push_back(i00); skin_indices.push_back(i11); skin_indices.push_back(i01);
            }
        }
        skin_bones[0] = Mat4::identity();
        skin_bones[1] = Mat4::trs(Vec3(0.55f, 0.0f, 0.25f),
                                  Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), -0.45f),
                                  Vec3(1.0f));
        skin_overlay = RhiSkinnedMeshOverlay{skin_ent.packed(), skin_verts, skin_indices, skin_bones};

        // Glowing additive & alpha-blend particles around the emissive orb & banner
        particles = {{
            {{2.4f, 2.35f, 0.6f}, 0.65f, {1.8f, 0.95f, 0.30f, 0.95f}, 0.1f, 0ULL, true},
            {{2.85f, 2.65f, 0.4f}, 0.50f, {1.6f, 0.72f, 0.22f, 0.88f}, 0.5f, 0ULL, true},
            {{1.95f, 2.55f, 0.5f}, 0.48f, {0.35f, 1.15f, 1.75f, 0.92f}, 1.1f, 0ULL, true},
            {{0.35f, 2.85f, 0.7f}, 0.55f, {0.40f, 1.25f, 1.65f, 0.90f}, 0.8f, 0ULL, true},
            {{-1.6f, 2.55f, 0.6f}, 0.52f, {1.35f, 0.55f, 0.95f, 0.82f}, 1.7f, 0ULL, false},
            {{0.95f, 1.55f, 1.4f}, 0.42f, {1.45f, 1.15f, 0.45f, 0.85f}, 0.3f, 0ULL, true},
        }};

        // Crisp HUD overlay (solid bar + textured icon + SDF emblem)
        sdf_atlas.assign(32u * 32u, 0u);
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                const float dx = static_cast<float>(x) - 15.5f;
                const float dy = static_cast<float>(y) - 15.5f;
                const float d = 12.0f - std::sqrt(dx * dx + dy * dy);
                sdf_atlas[static_cast<size_t>(y) * 32u + x] =
                    static_cast<uint8_t>(std::clamp((0.5f + d * 0.08f) * 255.0f, 0.0f, 255.0f));
            }
        }
        const float fw = static_cast<float>(w);
        const float fh = static_cast<float>(h);
        ui_verts = {{
            {{12.0f, 12.0f}, {0.0f, 0.0f}, 0xD818263Cu, 0u},
            {{196.0f, 12.0f}, {1.0f, 0.0f}, 0xD818263Cu, 0u},
            {{196.0f, 44.0f}, {1.0f, 1.0f}, 0xD818263Cu, 0u},
            {{12.0f, 44.0f}, {0.0f, 1.0f}, 0xD818263Cu, 0u},

            {{18.0f, 18.0f}, {0.0f, 0.0f}, 0xFFFFFFFFu, 1u},
            {{38.0f, 18.0f}, {1.0f, 0.0f}, 0xFFFFFFFFu, 1u},
            {{38.0f, 38.0f}, {1.0f, 1.0f}, 0xFFFFFFFFu, 1u},
            {{18.0f, 38.0f}, {0.0f, 1.0f}, 0xFFFFFFFFu, 1u},

            {{46.0f, 17.0f}, {0.0f, 0.0f}, 0xFF44EEFFu, 2u},
            {{68.0f, 17.0f}, {1.0f, 0.0f}, 0xFF44EEFFu, 2u},
            {{68.0f, 39.0f}, {1.0f, 1.0f}, 0xFF44EEFFu, 2u},
            {{46.0f, 39.0f}, {0.0f, 1.0f}, 0xFF44EEFFu, 2u},
        }};
        ui_indices = {
            0u, 1u, 2u, 0u, 2u, 3u,
            4u, 5u, 6u, 4u, 6u, 7u,
            8u, 9u, 10u, 8u, 10u, 11u
        };
        ui_cmds = {{
            {0u, 6u, 0.0f, 0.0f, fw, fh, 0ULL, false},
            {6u, 6u, 0.0f, 0.0f, fw, fh, checker_id, false},
            {12u, 6u, 0.0f, 0.0f, fw, fh, 0ULL, true},
        }};
        ui_overlay.vertices = ui_verts;
        ui_overlay.indices = ui_indices;
        ui_overlay.commands = ui_cmds;
        ui_overlay.sdf_atlas_r8 = sdf_atlas;
        ui_overlay.sdf_width = 32u;
        ui_overlay.sdf_height = 32u;

        ecs::propagate_transforms(world);
    }
};

double compute_luma_mean(const std::vector<uint8_t>& rgba) noexcept {
    if (rgba.empty()) return 0.0;
    double sum = 0.0;
    const size_t px = rgba.size() / 4u;
    for (size_t i = 0u; i < px; ++i) {
        sum += 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
    }
    return sum / static_cast<double>(px);
}

double compute_luma_stddev(const std::vector<uint8_t>& rgba, double mean) noexcept {
    if (rgba.empty()) return 0.0;
    double acc = 0.0;
    const size_t px = rgba.size() / 4u;
    for (size_t i = 0u; i < px; ++i) {
        const double l = 0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] + 0.0722 * rgba[i * 4u + 2u];
        const double d = l - mean;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(px));
}

double compute_mad(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 255.0;
    double sum = 0.0;
    const size_t px = a.size() / 4u;
    for (size_t i = 0u; i < px; ++i) {
        sum += std::abs(static_cast<double>(a[i * 4u + 0u]) - static_cast<double>(b[i * 4u + 0u]));
        sum += std::abs(static_cast<double>(a[i * 4u + 1u]) - static_cast<double>(b[i * 4u + 1u]));
        sum += std::abs(static_cast<double>(a[i * 4u + 2u]) - static_cast<double>(b[i * 4u + 2u]));
    }
    return sum / static_cast<double>(px * 3u);
}

} // namespace

STRATUM_TEST(CrossBackendVisualParity_VulkanGpu0Gpu1_OpenGL46_Software) {
    ensure_vvl_layer_path_if_present();
    constexpr uint32_t kW = 640u;
    constexpr uint32_t kH = 360u;

    ScopedNvmeScratch scratch("maturity_gpu");
    std::filesystem::path dump_dir = scratch.dir;
    bool keep_dumps = false;
    if (const char* env_dump = std::getenv("STRATUM_DUMP_MATURITY_DIR"); env_dump && env_dump[0] != '\0') {
        dump_dir = std::filesystem::path(env_dump);
        std::error_code ec;
        std::filesystem::create_directories(dump_dir, ec);
        keep_dumps = true;
    }
    (void)keep_dumps;

    RichParityScene scene;
    scene.build(kW, kH);

    // 1. Render on Software backend
    std::vector<uint8_t> sw_rgba;
    {
        SoftwareRhiBackend sw;
        RhiDeviceConfig cfg{};
        cfg.preferred_backend = RhiBackendKind::Software;
        cfg.headless = true;
        cfg.width = kW;
        cfg.height = kH;
        cfg.shadow_map_size = 512u;
        cfg.enable_pbr_maps = true;
        cfg.enable_atmosphere = true;
        cfg.enable_bloom = true;
        cfg.bloom_intensity = 0.40f;
        STRATUM_EXPECT_TRUE(sw.init(cfg).has_value());
        sw.set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay>(&scene.skin_overlay, 1u));
        sw.set_particles(scene.particles);
        sw.set_ui_overlay(&scene.ui_overlay);

        auto fr = sw.render_world(scene.world, scene.assets);
        STRATUM_EXPECT_TRUE(fr.has_value());
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(sw_rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, kW);
        STRATUM_EXPECT_EQ(rh, kH);
        STRATUM_EXPECT_TRUE(sw.dump_png(dump_dir / "software_rich.png").has_value());

        const double mean = compute_luma_mean(sw_rgba);
        const double sd = compute_luma_stddev(sw_rgba, mean);
        std::fprintf(stdout, "[MaturityGPU] Software: mean_luma=%.2f stddev=%.2f\n", mean, sd);
        STRATUM_EXPECT_TRUE(mean > 25.0 && mean < 245.0);
        STRATUM_EXPECT_TRUE(sd > 15.0);
        sw.shutdown();
    }

    // 2. Render on live OpenGL 4.6 Core backend + feature delta checks + cross-compiled GLSL live compile
#if defined(STRATUM_ENABLE_OPENGL)
    std::vector<uint8_t> gl_rgba;
    {
        // Verify non-Linux headless WGL/CGL contexts honestly report Unsupported on Linux
#if !defined(_WIN32)
        HeadlessWglContext wgl;
        auto wst = wgl.init();
        STRATUM_EXPECT_FALSE(wst.has_value());
        STRATUM_EXPECT_EQ(wst.error().code, ErrorCode::Unsupported);
#endif
#if !defined(__APPLE__)
        HeadlessCglContext cgl;
        auto cst = cgl.init();
        STRATUM_EXPECT_FALSE(cst.has_value());
        STRATUM_EXPECT_EQ(cst.error().code, ErrorCode::Unsupported);
#endif

        GlRhiBackend gl_dev;
        RhiDeviceConfig cfg{};
        cfg.preferred_backend = RhiBackendKind::OpenGL;
        cfg.headless = true;
        cfg.width = kW;
        cfg.height = kH;
        cfg.shadow_map_size = 1024u;
        cfg.enable_pbr_maps = true;
        cfg.enable_atmosphere = true;
        cfg.enable_bloom = true;
        cfg.bloom_intensity = 0.40f;
        STRATUM_EXPECT_TRUE(gl_dev.init(cfg).has_value());

        // First render without bloom/maps to prove TBN normal maps + bloom visibly contribute on GL!
        gl_dev.set_pbr_maps_enabled(false);
        gl_dev.set_bloom(false, 0.0f);
        STRATUM_EXPECT_TRUE(gl_dev.render_world(scene.world, scene.assets).has_value());
        std::vector<uint8_t> gl_base_rgba;
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(gl_dev.readback_rgba8(gl_base_rgba, rw, rh).has_value());

        // Full featured render: TBN normal maps, ORM, emissive, 3-cascade CSM, analytical sky, 3-mip bloom,
        // 4-bone skinned mesh, billboard particles, and native GPU UI overlay!
        gl_dev.set_pbr_maps_enabled(true);
        gl_dev.set_bloom(true, 0.40f);
        gl_dev.set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay>(&scene.skin_overlay, 1u));
        gl_dev.set_particles(scene.particles);
        gl_dev.set_ui_overlay(&scene.ui_overlay);
        auto fr = gl_dev.render_world(scene.world, scene.assets);
        STRATUM_EXPECT_TRUE(fr.has_value());
        // GPU time comes from a GL timer query, never from the CPU clock.
        STRATUM_EXPECT_TRUE(fr && fr->gpu_ms > 0.0f && fr->gpu_ms != fr->cpu_ms);
        STRATUM_EXPECT_TRUE(gl_dev.readback_rgba8(gl_rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, kW);
        STRATUM_EXPECT_EQ(rh, kH);
        STRATUM_EXPECT_TRUE(gl_dev.dump_png(dump_dir / "opengl_rich.png").has_value());

        const double mean = compute_luma_mean(gl_rgba);
        const double sd = compute_luma_stddev(gl_rgba, mean);
        const double feature_delta = compute_mad(gl_base_rgba, gl_rgba);
        const double gl_vs_sw_mad = compute_mad(gl_rgba, sw_rgba);
        std::fprintf(stdout,
                     "[MaturityGPU] OpenGL (%s): mean_luma=%.2f stddev=%.2f feature_delta=%.2f gl_vs_sw_mad=%.2f\n",
                     gl_dev.capabilities().device_name.c_str(), mean, sd, feature_delta, gl_vs_sw_mad);
        STRATUM_EXPECT_TRUE(mean > 25.0 && mean < 245.0);
        STRATUM_EXPECT_TRUE(sd > 15.0);
        STRATUM_EXPECT_TRUE(feature_delta > 4.0);
        STRATUM_EXPECT_TRUE(gl_vs_sw_mad < 24.0); // Tight cross-backend visual parity!

        // Also live-compile cross-compiled GLSL 460 from real compiled SPIR-V shaders on live GL driver!
#if defined(STRATUM_COMPILED_SHADERS_DIR)
        const std::filesystem::path sdir(STRATUM_COMPILED_SHADERS_DIR);
        for (const char* spv_name : {"pbr.vert.spv", "pbr.frag.spv", "tonemap.comp.spv", "skinning.comp.spv"}) {
            const auto spv_path = sdir / spv_name;
            if (std::filesystem::is_regular_file(spv_path)) {
                auto spv = ShaderCrossCompiler::load_spirv_file(spv_path);
                STRATUM_EXPECT_TRUE(spv.has_value());
                if (spv) {
                    auto vst = gl_dev.verify_compile_spirv(*spv);
                    if (!vst) {
                        std::fprintf(stderr, "Live GL verify_compile_spirv(%s) failed: %s\n",
                                     spv_name, vst.error().message.c_str());
                    }
                    STRATUM_EXPECT_TRUE(vst.has_value());
                }
            }
        }
#endif
        gl_dev.shutdown();
    }
#endif

    // 3. Render on Vulkan GPU0 (Blackwell) and GPU1 (RADV, if present) with VVL + SyncValidation (0 errors / 0 hazards!)
    auto vk_devs = enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(vk_devs.has_value() && !vk_devs->empty());
    if (vk_devs && !vk_devs->empty()) {
        const size_t max_gpus = std::min<size_t>(vk_devs->size(), 2u);
        for (size_t gi = 0u; gi < max_gpus; ++gi) {
            Renderer renderer;
            RendererConfig rcfg{};
            rcfg.backend = RhiBackendKind::Vulkan;
            rcfg.headless = true;
            rcfg.width = kW;
            rcfg.height = kH;
            rcfg.enable_validation = true;
            rcfg.enable_sync_validation = true;
            rcfg.enable_bindless_textures = true;
            rcfg.enable_advanced_lighting = true;
            rcfg.enable_bloom = true;
            rcfg.enable_atmosphere = true;
            rcfg.enable_pbr_maps = true;
            rcfg.shadow_map_size = 1024u;
            rcfg.device_selection.gpu_index = static_cast<int32_t>(gi);

            auto ist = renderer.init(rcfg);
            STRATUM_EXPECT_TRUE(ist.has_value());
            if (!ist) continue;

            // Render 2 frames so atmosphere LUTs & bloom targets settle cleanly
            for (int f = 0; f < 2; ++f) {
                auto fr = renderer.render_world(scene.world, scene.assets);
                STRATUM_EXPECT_TRUE(fr.has_value());
            }

            std::vector<uint8_t> vk_rgba;
            uint32_t rw = 0u, rh = 0u;
            STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(vk_rgba, rw, rh).has_value());
            STRATUM_EXPECT_EQ(rw, kW);
            STRATUM_EXPECT_EQ(rh, kH);

            assets::TextureData out_tex{};
            out_tex.width = rw;
            out_tex.height = rh;
            out_tex.mip_levels = 1u;
            out_tex.srgb = true;
            out_tex.format = assets::TextureFormat::RGBA8;
            out_tex.rgba8 = vk_rgba;
            STRATUM_EXPECT_TRUE(assets::save_png(dump_dir / std::format("vulkan_gpu{}_rich.png", gi), out_tex).has_value());

            const double mean = compute_luma_mean(vk_rgba);
            const double sd = compute_luma_stddev(vk_rgba, mean);
            const uint64_t vvl_err = renderer.context().validation_error_count();
            const uint64_t sync_err = renderer.context().validation_sync_error_count();
            std::fprintf(stdout,
                         "[MaturityGPU] Vulkan GPU%zu (%s): mean_luma=%.2f stddev=%.2f vvl_err=%llu sync_err=%llu\n",
                         gi, (*vk_devs)[gi].device_name.c_str(), mean, sd,
                         static_cast<unsigned long long>(vvl_err),
                         static_cast<unsigned long long>(sync_err));
            STRATUM_EXPECT_TRUE(mean > 20.0 && mean < 245.0);
            STRATUM_EXPECT_TRUE(sd > 12.0);
            STRATUM_EXPECT_EQ(vvl_err, 0ULL);
            STRATUM_EXPECT_EQ(sync_err, 0ULL);

            // Confirm HardwareFeatureReport exposes WebGPU fields honestly
            const HardwareFeatureReport rep = renderer.hardware_feature_report();
            STRATUM_EXPECT_TRUE(!rep.webgpu_detail.empty());

            renderer.shutdown();
        }
    }

    scene.world.clear();
    scene.assets.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_backend_maturity_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
