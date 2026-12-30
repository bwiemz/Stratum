#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/platform_caps.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/rhi/backend_plan.hpp"
#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/metal_rhi_backend.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::rhi;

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

assets::TextureData make_ridged_normal_map(uint32_t w = 64u, uint32_t h = 64u) {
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
            const float nx = std::sin(u * 6.2831853f * 4.0f) * 0.65f;
            const float ny = std::cos(v * 6.2831853f * 4.0f) * 0.65f;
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

assets::TextureData make_orm_striped_map(uint32_t w = 32u, uint32_t h = 32u) {
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.mip_levels = 1u;
    td.srgb = false;
    td.format = assets::TextureFormat::RGBA8;
    td.rgba8.resize(static_cast<size_t>(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const bool band = (((x / 4u) + (y / 4u)) & 1u) != 0u;
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            td.rgba8[off + 0u] = band ? 240u : 110u; // AO
            td.rgba8[off + 1u] = band ? 45u : 220u;  // Roughness
            td.rgba8[off + 2u] = band ? 240u : 10u;  // Metallic
            td.rgba8[off + 3u] = 255u;
        }
    }
    return td;
}

assets::TextureData make_emissive_rune_map(uint32_t w = 32u, uint32_t h = 32u) {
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
            const bool ring = (r > 0.18f && r < 0.36f);
            const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
            td.rgba8[off + 0u] = ring ? 255u : 8u;
            td.rgba8[off + 1u] = ring ? 160u : 16u;
            td.rgba8[off + 2u] = ring ? 40u : 32u;
            td.rgba8[off + 3u] = 255u;
        }
    }
    return td;
}

void build_skinned_banner(std::vector<RhiSkinnedVertex>& out_verts,
                          std::vector<uint32_t>& out_indices) {
    out_verts.clear();
    out_indices.clear();
    constexpr int kRows = 6;
    constexpr int kCols = 4;
    for (int r = 0; r <= kRows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(kRows);
        for (int c = 0; c <= kCols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(kCols);
            RhiSkinnedVertex sv{};
            sv.pos[0] = (u - 0.5f) * 1.4f;
            sv.pos[1] = v * 2.4f;
            sv.pos[2] = 0.0f;
            sv.normal[0] = 0.0f; sv.normal[1] = 0.0f; sv.normal[2] = 1.0f;
            sv.tangent[0] = 1.0f; sv.tangent[1] = 0.0f; sv.tangent[2] = 0.0f;
            sv.uv[0] = u; sv.uv[1] = v;
            sv.joints[0] = 0u;
            sv.joints[1] = 1u;
            sv.weights[0] = 1.0f - v;
            sv.weights[1] = v;
            out_verts.push_back(sv);
        }
    }
    const int stride = kCols + 1;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i00 = static_cast<uint32_t>(r * stride + c);
            const uint32_t i10 = static_cast<uint32_t>(r * stride + c + 1);
            const uint32_t i01 = static_cast<uint32_t>((r + 1) * stride + c);
            const uint32_t i11 = static_cast<uint32_t>((r + 1) * stride + c + 1);
            out_indices.push_back(i00); out_indices.push_back(i10); out_indices.push_back(i11);
            out_indices.push_back(i00); out_indices.push_back(i11); out_indices.push_back(i01);
        }
    }
}

double mean_abs_pixel_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        sum += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    }
    return sum / static_cast<double>(a.size());
}

} // namespace

STRATUM_TEST(BackendPlan_D3d12MetalWebGpu_BarriersBindingsAndEmbeddedShaders) {
    assets::AssetRegistry assets;
    auto cube_id = assets.load_mesh("proc://cube");
    auto plane_id = assets.load_mesh("proc://plane");
    STRATUM_EXPECT_TRUE(cube_id.has_value() && plane_id.has_value());

    ecs::World world;
    const ecs::Entity cam = world.create_entity();
    world.add_component<ecs::TransformComponent>(cam, ecs::TransformComponent{.position = {0.0f, 3.0f, 8.0f}});
    world.add_component<ecs::CameraComponent>(cam, ecs::CameraComponent{.fov_y_deg = 55.0f, .primary = true});

    const ecs::Entity sun = world.create_entity();
    world.add_component<ecs::DirectionalLightComponent>(sun, ecs::DirectionalLightComponent{.direction = {-0.4f, -1.0f, -0.3f}, .intensity = 3.0f});

    const ecs::Entity box = world.create_entity();
    world.add_component<ecs::TransformComponent>(box, ecs::TransformComponent{.position = {0.0f, 0.5f, 0.0f}});
    world.add_component<ecs::MeshRendererComponent>(box, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id});
    world.add_component<ecs::MaterialComponent>(box, ecs::MaterialComponent{.base_color = {0.8f, 0.3f, 0.2f, 1.0f}});

    const ecs::Entity glass = world.create_entity();
    world.add_component<ecs::TransformComponent>(glass, ecs::TransformComponent{.position = {1.5f, 0.5f, 1.5f}});
    world.add_component<ecs::MeshRendererComponent>(glass, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id});
    world.add_component<ecs::MaterialComponent>(glass, ecs::MaterialComponent{
        .base_color = {0.2f, 0.7f, 0.95f, 0.5f},
        .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend)
    });
    ecs::propagate_transforms(world);

    // Build dummy UI overlay so UI pass is also planned & validated
    const std::array<RhiUiVertex, 4> ui_v = {{
        {{8.0f, 8.0f}, {0.0f, 0.0f}, 0xCC224488u, 0u},
        {{96.0f, 8.0f}, {1.0f, 0.0f}, 0xCC224488u, 0u},
        {{96.0f, 32.0f}, {1.0f, 1.0f}, 0xCC224488u, 0u},
        {{8.0f, 32.0f}, {0.0f, 1.0f}, 0xCC224488u, 0u},
    }};
    const std::array<uint32_t, 6> ui_i = {0u, 1u, 2u, 0u, 2u, 3u};
    const std::array<RhiUiDrawCmd, 1> ui_c = {{{0u, 6u, 0.0f, 0.0f, 320.0f, 180.0f, 0ULL, false}}};
    RhiUiOverlayData ui{};
    ui.vertices = ui_v;
    ui.indices = ui_i;
    ui.commands = ui_c;

    RhiDeviceConfig cfg{};
    cfg.width = 320u;
    cfg.height = 180u;
    cfg.shadow_map_size = 512u;

    for (RhiBackendKind bk : {RhiBackendKind::Direct3D12, RhiBackendKind::Metal, RhiBackendKind::WebGPU}) {
        const BackendFramePlan plan = build_backend_frame_plan(bk, world, assets, cfg, &ui);
        STRATUM_EXPECT_EQ(plan.backend, bk);
        STRATUM_EXPECT_EQ(plan.width, 320u);
        STRATUM_EXPECT_EQ(plan.height, 180u);
        STRATUM_EXPECT_TRUE(plan.opaque_draws >= 1u);
        STRATUM_EXPECT_TRUE(plan.blend_draws >= 1u);
        STRATUM_EXPECT_TRUE(plan.ui_draws >= 1u);
        STRATUM_EXPECT_TRUE(plan.passes.size() >= 5u);
        STRATUM_EXPECT_EQ(plan.readback_row_pitch_bytes % 256ULL, 0ULL);

        const BackendValidationReport rep = validate_backend_frame_plan(plan);
        if (!rep.valid) {
            for (const std::string& e : rep.errors) {
                std::fprintf(stderr, "[BackendPlan %.*s] error: %s\n",
                             static_cast<int>(to_string(bk).size()), to_string(bk).data(), e.c_str());
            }
        }
        STRATUM_EXPECT_TRUE(rep.valid);
        STRATUM_EXPECT_TRUE(rep.passes_validated >= 5u);
        STRATUM_EXPECT_TRUE(rep.transitions_validated >= 4u);
        STRATUM_EXPECT_TRUE(rep.shaders_validated >= 1u);

        // Negative test: corrupt a barrier 'before' state and assert validator catches the state-machine hazard!
        BackendFramePlan bad = plan;
        for (auto& pass : bad.passes) {
            if (!pass.barriers_before.empty()) {
                pass.barriers_before[0].before = BackendResourceState::Present;
                break;
            }
        }
        const BackendValidationReport bad_rep = validate_backend_frame_plan(bad);
        STRATUM_EXPECT_FALSE(bad_rep.valid);
        STRATUM_EXPECT_TRUE(!bad_rep.errors.empty());
    }

    // Verify ALL 12 embedded D3D12 HLSL shaders compile cleanly via glslangValidator -D -V when available
    const std::filesystem::path glslang = core::os_find_executable("glslangValidator");
    if (!glslang.empty()) {
        ScopedNvmeScratch scratch("d3d12_hlsl_ci");
        const BackendEmbeddedShaderSet& hlsl = d3d12_embedded_hlsl_shaders();
        struct HlslStageCheck {
            const char* name;
            const char* stage;
            const char* entry;
            std::string_view src;
        };
        const std::array<HlslStageCheck, 12> checks = {{
            {"shadow_vs",  "vert", "VSMain", hlsl.shadow_vs},
            {"shadow_ps",  "frag", "PSMain", hlsl.shadow_ps},
            {"sky_vs",     "vert", "VSMain", hlsl.sky_vs},
            {"sky_ps",     "frag", "PSMain", hlsl.sky_ps},
            {"pbr_vs",     "vert", "VSMain", hlsl.pbr_vs},
            {"pbr_ps",     "frag", "PSMain", hlsl.pbr_ps},
            {"terrain_vs", "vert", "VSMain", hlsl.terrain_vs},
            {"terrain_ps", "frag", "PSMain", hlsl.terrain_ps},
            {"tonemap_vs", "vert", "VSMain", hlsl.tonemap_vs},
            {"tonemap_ps", "frag", "PSMain", hlsl.tonemap_ps},
            {"ui_vs",      "vert", "VSMain", hlsl.ui_vs},
            {"ui_ps",      "frag", "PSMain", hlsl.ui_ps},
        }};
        for (const auto& c : checks) {
            const std::filesystem::path hp = scratch.dir / (std::string(c.name) + ".hlsl");
            const std::filesystem::path sp = scratch.dir / (std::string(c.name) + ".spv");
            {
                std::ofstream ofs(hp, std::ios::binary | std::ios::trunc);
                ofs.write(c.src.data(), static_cast<std::streamsize>(c.src.size()));
            }
            std::string log;
            auto rc = core::os_run_process(glslang, {"-D", "-V", "-e", c.entry, "-S", c.stage, "-o", sp.string(), hp.string()}, &log);
            STRATUM_EXPECT_TRUE(rc.has_value());
            if (rc && *rc != 0) {
                std::fprintf(stderr, "D3D12 embedded HLSL %s failed:\n%s\n", c.name, log.c_str());
            }
            if (rc) STRATUM_EXPECT_EQ(*rc, 0);
        }
    }

    // Also structurally validate Metal MSL 2.3 and all 6 WebGPU WGSL embedded modules directly
    STRATUM_EXPECT_TRUE(validate_shader_source_structure(
        ShaderTargetLanguage::Msl23, metal_embedded_msl_shaders().combined_library, "metal_lib").has_value());
    const BackendEmbeddedShaderSet& wgsl = wgpu_embedded_wgsl_shaders();
    for (const auto& [wname, wsrc] : std::array<std::pair<const char*, std::string_view>, 6>{{
             {"wgpu_shadow", wgsl.shadow_vs},
             {"wgpu_sky", wgsl.sky_vs},
             {"wgpu_pbr", wgsl.pbr_vs},
             {"wgpu_terrain", wgsl.terrain_vs},
             {"wgpu_tonemap", wgsl.tonemap_vs},
             {"wgpu_ui", wgsl.ui_vs},
         }}) {
        STRATUM_EXPECT_TRUE(validate_shader_source_structure(
            ShaderTargetLanguage::Wgsl, wsrc, wname).has_value());
    }

    world.clear();
    assets.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(WebGpuBackend_ProbePlannerAndGracefulSoftwareFallback) {
    // 1. Honest probe & registry wiring
    const RhiBackendInfo probe = probe_webgpu_backend();
    STRATUM_EXPECT_EQ(probe.kind, RhiBackendKind::WebGPU);
    STRATUM_EXPECT_EQ(probe.name, std::string("webgpu"));
    STRATUM_EXPECT_TRUE(!probe.detail.empty());
#if !defined(__EMSCRIPTEN__) && !defined(STRATUM_ENABLE_WEBGPU)
    STRATUM_EXPECT_FALSE(probe.compiled_in);
    STRATUM_EXPECT_FALSE(probe.runtime_available);
#endif

    // HardwareFeatureReport JSON round-trip with WebGPU fields
    HardwareFeatureReport hrep = make_non_vulkan_feature_report("webgpu", "WebGPU probe check");
    STRATUM_EXPECT_EQ(hrep.webgpu_compiled_in, probe.compiled_in);
    STRATUM_EXPECT_EQ(hrep.webgpu_runtime_available, probe.runtime_available);
    STRATUM_EXPECT_EQ(hrep.webgpu_detail, probe.detail);
    const std::string hjson = to_json(hrep, 2);
    STRATUM_EXPECT_TRUE(hjson.find("\"webgpu_compiled_in\"") != std::string::npos);
    STRATUM_EXPECT_TRUE(hjson.find("\"webgpu_runtime_available\"") != std::string::npos);
    auto hparsed = parse_hardware_feature_report_json(hjson);
    STRATUM_EXPECT_TRUE(hparsed.has_value());
    if (hparsed) {
        STRATUM_EXPECT_EQ(hparsed->webgpu_compiled_in, hrep.webgpu_compiled_in);
        STRATUM_EXPECT_EQ(hparsed->webgpu_detail, hrep.webgpu_detail);
    }

    // 2. Pure-CPU WebGPU format & bind-group/pipeline planner
    STRATUM_EXPECT_EQ(to_wgpu_texture_format(RhiPixelFormat::RGBA8_UNORM), WgpuTextureFormat::RGBA8Unorm);
    STRATUM_EXPECT_EQ(to_wgpu_texture_format(RhiPixelFormat::RGBA16_FLOAT), WgpuTextureFormat::RGBA16Float);
    STRATUM_EXPECT_EQ(to_wgpu_texture_format(RhiPixelFormat::D32_FLOAT), WgpuTextureFormat::Depth32Float);
    STRATUM_EXPECT_EQ(to_wgpu_texture_format(RhiPixelFormat::BC5_UNORM), WgpuTextureFormat::BC5RGUnorm);

    SpirvReflection refl{};
    refl.stage = ShaderStage::Fragment;
    {
        SpirvResourceBinding b0{};
        b0.name = "ubo";
        b0.set = 0u;
        b0.binding = 0u;
        b0.kind = SpirvResourceKind::UniformBuffer;
        refl.bindings.push_back(std::move(b0));

        SpirvResourceBinding b1{};
        b1.name = "albedo";
        b1.set = 0u;
        b1.binding = 1u;
        b1.kind = SpirvResourceKind::CombinedImageSampler;
        refl.bindings.push_back(std::move(b1));

        SpirvPushConstantBlock pc{};
        pc.name = "pc";
        pc.size_bytes = 64u;
        refl.push_constants = std::move(pc);
    }
    auto bgp = build_wgpu_bind_group_layout_plan(refl);
    STRATUM_EXPECT_TRUE(bgp.has_value());
    if (bgp) {
        STRATUM_EXPECT_TRUE(bgp->valid);
        STRATUM_EXPECT_TRUE(bgp->entries.size() >= 3u);
        STRATUM_EXPECT_EQ(bgp->push_constant_group, 3u);
    }
    const WgpuRenderPipelinePlan pplan = build_stratum_pbr_wgpu_pipeline_plan(false);
    STRATUM_EXPECT_EQ(pplan.vertex_stride_bytes, 24u);
    STRATUM_EXPECT_EQ(pplan.vertex_attributes.size(), 4u);

    // 3. Without fallback on non-WebGPU host -> honest Unsupported error
#if !defined(__EMSCRIPTEN__) && !defined(STRATUM_ENABLE_WEBGPU)
    {
        WgpuRhiBackend wgpu;
        RhiDeviceConfig cfg{};
        cfg.width = 160u;
        cfg.height = 90u;
        cfg.allow_software_fallback = false;
        auto st = wgpu.init(cfg);
        STRATUM_EXPECT_FALSE(st.has_value());
        STRATUM_EXPECT_EQ(st.error().code, ErrorCode::Unsupported);
    }
#endif

    // 4. With allow_software_fallback=true -> full live render, resize, readback, PPM, PNG, zero leaks
    {
        ScopedNvmeScratch scratch("wgpu_fallback");
        assets::AssetRegistry assets;
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(sphere_id.has_value());

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component<ecs::TransformComponent>(cam, ecs::TransformComponent{.position = {0.0f, 1.5f, 4.5f}});
        world.add_component<ecs::CameraComponent>(cam, ecs::CameraComponent{.fov_y_deg = 55.0f, .primary = true});
        const ecs::Entity sun = world.create_entity();
        world.add_component<ecs::DirectionalLightComponent>(sun, ecs::DirectionalLightComponent{.direction = {-0.3f, -1.0f, -0.4f}, .intensity = 3.5f});
        const ecs::Entity sp = world.create_entity();
        world.add_component<ecs::TransformComponent>(sp, ecs::TransformComponent{.position = {0.0f, 0.5f, 0.0f}});
        world.add_component<ecs::MeshRendererComponent>(sp, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id});
        world.add_component<ecs::MaterialComponent>(sp, ecs::MaterialComponent{.base_color = {0.2f, 0.85f, 0.65f, 1.0f}});
        ecs::propagate_transforms(world);

        WgpuRhiBackend wgpu;
        RhiDeviceConfig cfg{};
        cfg.preferred_backend = RhiBackendKind::WebGPU;
        cfg.width = 160u;
        cfg.height = 90u;
        cfg.allow_software_fallback = true;
        auto st = wgpu.init(cfg);
        STRATUM_EXPECT_TRUE(st.has_value());
        STRATUM_EXPECT_TRUE(wgpu.is_initialized());
        STRATUM_EXPECT_TRUE(wgpu.is_fallback_active());

        auto fr = wgpu.render_world(world, assets);
        STRATUM_EXPECT_TRUE(fr.has_value());
        if (fr) {
            STRATUM_EXPECT_TRUE(fr->visible_draws >= 1u);
            STRATUM_EXPECT_TRUE(fr->triangles_rendered >= 100u);
        }

        std::vector<uint8_t> rgba;
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(wgpu.readback_rgba8(rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, 160u);
        STRATUM_EXPECT_EQ(rh, 90u);
        STRATUM_EXPECT_EQ(rgba.size(), static_cast<size_t>(160u * 90u * 4u));

        STRATUM_EXPECT_TRUE(wgpu.dump_ppm(scratch.dir / "wgpu.ppm").has_value());
        STRATUM_EXPECT_TRUE(wgpu.dump_png(scratch.dir / "wgpu.png").has_value());
        STRATUM_EXPECT_TRUE(std::filesystem::file_size(scratch.dir / "wgpu.png") > 64u);

        STRATUM_EXPECT_TRUE(wgpu.resize(200u, 112u).has_value());
        STRATUM_EXPECT_TRUE(wgpu.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(wgpu.readback_rgba8(rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, 200u);
        STRATUM_EXPECT_EQ(rh, 112u);

        wgpu.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(PlatformInputWindowAndFixedStep_MultiTouchGamepadLifecycleHiDpi) {
    // 1. Multi-touch (up to 10 fingers)
    platform::InputSystem inp;
    inp.begin_frame();
    inp.inject_touch_down(101ULL, 0.25f, 0.50f, 0.8f);
    inp.inject_touch_down(202ULL, 0.75f, 0.50f, 0.9f);
    STRATUM_EXPECT_EQ(inp.active_touch_count(), 2u);
    const auto* t1 = inp.find_touch(101ULL);
    STRATUM_EXPECT_TRUE(t1 != nullptr && t1->active && t1->just_pressed);

    inp.begin_frame();
    inp.inject_touch_motion(101ULL, 0.30f, 0.52f, 0.05f, 0.02f, 0.85f);
    t1 = inp.find_touch(101ULL);
    STRATUM_EXPECT_TRUE(t1 != nullptr && t1->active && !t1->just_pressed);
    STRATUM_EXPECT_NEAR(t1->position.x, 0.30f, 1e-4f);
    STRATUM_EXPECT_NEAR(t1->delta.x, 0.05f, 1e-4f);

    inp.inject_touch_up(202ULL, 0.75f, 0.50f);
    STRATUM_EXPECT_EQ(inp.active_touch_count(), 1u);

    // 2. Gamepad (connect, deadzone, primary action/axis mapping, edges)
    inp.begin_frame();
    inp.inject_gamepad_connected(0u, 42u, true);
    inp.inject_gamepad_deadzone(0u, 0.20f);
    inp.inject_gamepad_axis(0u, platform::GamepadAxis::LeftX, 0.10f); // inside deadzone -> 0
    STRATUM_EXPECT_NEAR(inp.gamepad_axis(platform::GamepadAxis::LeftX, 0u), 0.0f, 1e-5f);
    inp.inject_gamepad_axis(0u, platform::GamepadAxis::LeftX, 0.75f); // outside deadzone -> mapped to MoveX!
    STRATUM_EXPECT_NEAR(inp.gamepad_axis(platform::GamepadAxis::LeftX, 0u), 0.75f, 1e-4f);
    STRATUM_EXPECT_NEAR(inp.axis(platform::AxisId::MoveX), 0.75f, 1e-4f);
    inp.inject_gamepad_button(0u, platform::GamepadButton::South, true);
    STRATUM_EXPECT_TRUE(inp.is_gamepad_button_pressed(platform::GamepadButton::South, 0u));
    STRATUM_EXPECT_TRUE(inp.just_gamepad_button_pressed(platform::GamepadButton::South, 0u));
    STRATUM_EXPECT_TRUE(inp.is_pressed(platform::ActionId::Jump));

    // 3. Mobile / Web lifecycle events
    inp.inject_lifecycle_event(platform::AppLifecycleEvent::Background);
    inp.inject_lifecycle_event(platform::AppLifecycleEvent::LowMemory);
    STRATUM_EXPECT_TRUE(inp.is_in_background());
    STRATUM_EXPECT_TRUE(inp.received_low_memory());
    STRATUM_EXPECT_EQ(inp.lifecycle_events().size(), 2u);

    // 4. FixedStepInputBuffer round-trip + snapshot/restore + deterministic hash
    runtime::FixedStepInputBuffer buf(0.1f);
    buf.latch_frame(inp, 1.0f / 60.0f);
    buf.begin_fixed_step(1.0f / 60.0f);
    STRATUM_EXPECT_EQ(buf.active_touch_count(), 1u);
    STRATUM_EXPECT_EQ(buf.connected_gamepad_count(), 1u);
    STRATUM_EXPECT_TRUE(buf.is_gamepad_button_pressed(platform::GamepadButton::South, 0u));
    STRATUM_EXPECT_TRUE(buf.just_gamepad_button_pressed(platform::GamepadButton::South, 0u));
    STRATUM_EXPECT_NEAR(buf.gamepad_axis(platform::GamepadAxis::LeftX, 0u), 0.75f, 1e-4f);
    STRATUM_EXPECT_TRUE(buf.is_in_background());
    STRATUM_EXPECT_TRUE(buf.received_low_memory());
    STRATUM_EXPECT_EQ(buf.lifecycle_events().size(), 2u);

    const uint64_t h0 = buf.compute_state_hash();
    const auto snap = buf.capture_snapshot();

    buf.end_fixed_step();
    inp.begin_frame();
    inp.inject_lifecycle_event(platform::AppLifecycleEvent::Foreground);
    buf.latch_frame(inp, 1.0f / 60.0f);
    buf.begin_fixed_step(1.0f / 60.0f);
    STRATUM_EXPECT_FALSE(buf.is_in_background());
    STRATUM_EXPECT_NE(buf.compute_state_hash(), h0);

    buf.restore_snapshot(snap);
    STRATUM_EXPECT_EQ(buf.compute_state_hash(), h0);
    STRATUM_EXPECT_TRUE(buf.is_in_background());
    STRATUM_EXPECT_TRUE(buf.received_low_memory());
    STRATUM_EXPECT_EQ(buf.active_touch_count(), 1u);
    STRATUM_EXPECT_EQ(buf.connected_gamepad_count(), 1u);

    // 5. HiDPI logical-vs-physical scale on PlatformWindow (headless)
    platform::PlatformWindow win;
    platform::WindowDesc wdesc{};
    wdesc.width = 1280u;
    wdesc.height = 720u;
    wdesc.headless = true;
    wdesc.high_dpi = true;
    wdesc.dpi_scale = 2.0f;
    STRATUM_EXPECT_TRUE(win.init(wdesc).has_value());
    STRATUM_EXPECT_EQ(win.logical_width(), 1280u);
    STRATUM_EXPECT_EQ(win.logical_height(), 720u);
    STRATUM_EXPECT_EQ(win.physical_width(), 2560u);
    STRATUM_EXPECT_EQ(win.physical_height(), 1440u);
    STRATUM_EXPECT_NEAR(win.dpi_scale(), 2.0f, 1e-4f);

    win.set_headless_dpi_scale(1.5f);
    STRATUM_EXPECT_EQ(win.physical_width(), 1920u);
    STRATUM_EXPECT_EQ(win.physical_height(), 1080u);
    STRATUM_EXPECT_NEAR(win.dpi_scale(), 1.5f, 1e-4f);
    win.shutdown();

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(CrossPlatformGuards_PresetsAndRuntimeStatsHygiene) {
    // Verify CMakePresets.json has 1-to-1 ios-arm64-release configure/build/test presets
#if defined(STRATUM_SOURCE_DIR)
    const std::filesystem::path presets_path = std::filesystem::path(STRATUM_SOURCE_DIR) / "CMakePresets.json";
    STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(presets_path));
    std::ifstream ifs(presets_path);
    std::stringstream sbuf;
    sbuf << ifs.rdbuf();
    auto parsed = scene::parse_json(sbuf.str());
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        auto has_preset = [&](const char* arr_name, std::string_view preset_name) {
            const auto* arr = parsed->find(arr_name);
            if (!arr || !arr->is_array()) return false;
            for (const auto& item : arr->array_val) {
                const auto* nm = item.find("name");
                if (nm && nm->is_string() && nm->string_val == preset_name) return true;
            }
            return false;
        };
        STRATUM_EXPECT_TRUE(has_preset("configurePresets", "ios-arm64-release"));
        STRATUM_EXPECT_TRUE(has_preset("buildPresets", "ios-arm64-release"));
        STRATUM_EXPECT_TRUE(has_preset("testPresets", "ios-arm64-release"));
    }
#endif

    // Platform capabilities for mobile & web targets
    const auto ios = platform::query_platform_capabilities_for(platform::PlatformTarget::iOS);
    STRATUM_EXPECT_TRUE(ios.is_mobile && ios.has_touch);
    STRATUM_EXPECT_EQ(ios.recommended_backend, std::string("metal"));

    const auto android = platform::query_platform_capabilities_for(platform::PlatformTarget::Android);
    STRATUM_EXPECT_TRUE(android.is_mobile && android.has_touch);
    STRATUM_EXPECT_EQ(android.recommended_backend, std::string("vulkan"));

    const auto wasm = platform::query_platform_capabilities_for(platform::PlatformTarget::WebAssembly);
    STRATUM_EXPECT_TRUE(wasm.is_web && !wasm.supports_dynamic_libraries);
    STRATUM_EXPECT_EQ(wasm.recommended_backend, std::string("webgpu"));
    STRATUM_EXPECT_TRUE(platform::platform_supports_backend(platform::PlatformTarget::WebAssembly, "webgpu"));

    // OS & stats guards work cleanly
    STRATUM_EXPECT_TRUE(core::os_pid() > 0ULL);
    STRATUM_EXPECT_TRUE(!core::os_hostname().empty());
    const auto mem_stats = platform::query_process_memory();
    STRATUM_EXPECT_TRUE(mem_stats.rss_bytes > 0ULL || mem_stats.virtual_bytes > 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(SoftwareRhiBackend_NormalOrmEmissiveSkinnedParticlesSkyBloomUi) {
    ScopedNvmeScratch scratch("sw_maturity");
    assets::AssetRegistry assets;
    auto cube_id = assets.load_mesh("proc://cube");
    auto sphere_id = assets.load_mesh("proc://sphere");
    auto checker_id = assets.load_texture("tex://checker");
    STRATUM_EXPECT_TRUE(cube_id.has_value() && sphere_id.has_value() && checker_id.has_value());

    const uint64_t norm_id = assets.register_texture("proc://test_normal", make_ridged_normal_map());
    const uint64_t orm_id = assets.register_texture("proc://test_orm", make_orm_striped_map());
    const uint64_t emis_id = assets.register_texture("proc://test_emissive", make_emissive_rune_map());

    ecs::World world;
    const ecs::Entity cam = world.create_entity();
    world.add_component<ecs::TransformComponent>(cam, ecs::TransformComponent{.position = {0.0f, 1.8f, 6.2f}});
    world.add_component<ecs::CameraComponent>(cam, ecs::CameraComponent{.fov_y_deg = 52.0f, .primary = true});

    const ecs::Entity sun = world.create_entity();
    world.add_component<ecs::DirectionalLightComponent>(sun, ecs::DirectionalLightComponent{
        .direction = {-0.45f, -0.75f, -0.45f},
        .color = {1.0f, 0.95f, 0.88f},
        .intensity = 3.2f,
        .cast_shadows = true
    });

    const ecs::Entity hero = world.create_entity();
    world.add_component<ecs::TransformComponent>(hero, ecs::TransformComponent{.position = {-1.8f, 0.8f, 0.0f}, .scale = {1.6f, 1.6f, 1.6f}});
    world.add_component<ecs::MeshRendererComponent>(hero, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id});
    world.add_component<ecs::MaterialComponent>(hero, ecs::MaterialComponent{
        .base_color = {0.72f, 0.76f, 0.84f, 1.0f},
        .metallic = 0.05f,
        .roughness = 0.45f,
        .albedo_tex_id = *checker_id,
        .normal_tex_id = norm_id,
        .orm_tex_id = orm_id
    });

    const ecs::Entity orb = world.create_entity();
    world.add_component<ecs::TransformComponent>(orb, ecs::TransformComponent{.position = {1.6f, 0.9f, 0.2f}, .scale = {1.1f, 1.1f, 1.1f}});
    world.add_component<ecs::MeshRendererComponent>(orb, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id});
    world.add_component<ecs::MaterialComponent>(orb, ecs::MaterialComponent{
        .base_color = {0.2f, 0.2f, 0.25f, 1.0f},
        .metallic = 0.2f,
        .roughness = 0.35f,
        .emissive = 2.5f,
        .emissive_tex_id = emis_id,
        .emissive_color = {1.0f, 0.55f, 0.15f}
    });

    const ecs::Entity skin_ent = world.create_entity();
    world.add_component<ecs::TransformComponent>(skin_ent, ecs::TransformComponent{.position = {0.0f, -0.2f, -0.6f}});
    world.add_component<ecs::MaterialComponent>(skin_ent, ecs::MaterialComponent{
        .base_color = {0.9f, 0.25f, 0.35f, 1.0f},
        .roughness = 0.4f
    });
    ecs::propagate_transforms(world);

    // 1. Compare normal+ORM+emissive OFF vs ON -> must differ significantly!
    SoftwareRhiBackend sw;
    RhiDeviceConfig cfg{};
    cfg.width = 240u;
    cfg.height = 135u;
    cfg.shadow_map_size = 256u;
    cfg.enable_pbr_maps = false;
    cfg.enable_atmosphere = false;
    cfg.enable_bloom = false;
    STRATUM_EXPECT_TRUE(sw.init(cfg).has_value());

    std::vector<uint8_t> base_rgba, maps_rgba, skin_rest_rgba, skin_bent_rgba, full_rgba;
    uint32_t rw = 0u, rh = 0u;
    STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
    STRATUM_EXPECT_TRUE(sw.readback_rgba8(base_rgba, rw, rh).has_value());

    sw.set_pbr_maps_enabled(true);
    STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
    STRATUM_EXPECT_TRUE(sw.readback_rgba8(maps_rgba, rw, rh).has_value());
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(base_rgba, maps_rgba) > 1.5);

    // 2. Compare 4-bone LBS skinned mesh rest vs bent pose -> must differ significantly!
    std::vector<RhiSkinnedVertex> sverts;
    std::vector<uint32_t> sidxs;
    build_skinned_banner(sverts, sidxs);
    std::array<Mat4, 2> rest_bones = {Mat4::identity(), Mat4::identity()};
    std::array<Mat4, 2> bent_bones = {
        Mat4::identity(),
        Mat4::trs(Vec3(0.75f, 0.0f, 0.35f), Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), -0.65f), Vec3(1.0f))
    };
    RhiSkinnedMeshOverlay sm_rest{skin_ent.packed(), sverts, sidxs, rest_bones};
    RhiSkinnedMeshOverlay sm_bent{skin_ent.packed(), sverts, sidxs, bent_bones};

    sw.set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay>(&sm_rest, 1u));
    STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
    STRATUM_EXPECT_TRUE(sw.readback_rgba8(skin_rest_rgba, rw, rh).has_value());

    sw.set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay>(&sm_bent, 1u));
    STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
    STRATUM_EXPECT_TRUE(sw.readback_rgba8(skin_bent_rgba, rw, rh).has_value());
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(skin_rest_rgba, skin_bent_rgba) > 1.0);

    // 3. Add particles + analytical sky + bloom + UI overlay (solid + textured + SDF!)
    const std::array<RhiParticleBillboard, 4> parts = {{
        {{0.0f, 1.9f, 0.8f}, 0.65f, {1.4f, 0.85f, 0.25f, 0.95f}, 0.2f, 0ULL, true},
        {{0.35f, 2.2f, 0.6f}, 0.55f, {0.35f, 0.95f, 1.4f, 0.90f}, 0.8f, 0ULL, true},
        {{-0.35f, 2.1f, 0.7f}, 0.50f, {1.2f, 0.45f, 0.85f, 0.85f}, 1.4f, 0ULL, false},
        {{1.6f, 1.9f, 0.3f}, 0.60f, {1.5f, 0.70f, 0.15f, 0.95f}, 0.0f, 0ULL, true},
    }};
    sw.set_particles(parts);
    sw.set_atmosphere_enabled(true);
    sw.set_bloom(true, 0.45f);

    std::vector<uint8_t> sdf_atlas(32u * 32u, 0u);
    for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
            const float dx = static_cast<float>(x) - 15.5f;
            const float dy = static_cast<float>(y) - 15.5f;
            const float d = 12.0f - std::sqrt(dx * dx + dy * dy);
            sdf_atlas[static_cast<size_t>(y) * 32u + x] =
                static_cast<uint8_t>(std::clamp((0.5f + d * 0.08f) * 255.0f, 0.0f, 255.0f));
        }
    }
    const std::array<RhiUiVertex, 12> ui_v = {{
        // Solid HUD panel
        {{6.0f, 6.0f}, {0.0f, 0.0f}, 0xD8203050u, 0u},
        {{90.0f, 6.0f}, {1.0f, 0.0f}, 0xD8203050u, 0u},
        {{90.0f, 28.0f}, {1.0f, 1.0f}, 0xD8203050u, 0u},
        {{6.0f, 28.0f}, {0.0f, 1.0f}, 0xD8203050u, 0u},
        // Textured UI icon
        {{10.0f, 10.0f}, {0.0f, 0.0f}, 0xFFFFFFFFu, 1u},
        {{24.0f, 10.0f}, {1.0f, 0.0f}, 0xFFFFFFFFu, 1u},
        {{24.0f, 24.0f}, {1.0f, 1.0f}, 0xFFFFFFFFu, 1u},
        {{10.0f, 24.0f}, {0.0f, 1.0f}, 0xFFFFFFFFu, 1u},
        // SDF glyph badge
        {{30.0f, 9.0f}, {0.0f, 0.0f}, 0xFF33EEFFu, 2u},
        {{46.0f, 9.0f}, {1.0f, 0.0f}, 0xFF33EEFFu, 2u},
        {{46.0f, 25.0f}, {1.0f, 1.0f}, 0xFF33EEFFu, 2u},
        {{30.0f, 25.0f}, {0.0f, 1.0f}, 0xFF33EEFFu, 2u},
    }};
    const std::array<uint32_t, 18> ui_i = {
        0u, 1u, 2u, 0u, 2u, 3u,
        4u, 5u, 6u, 4u, 6u, 7u,
        8u, 9u, 10u, 8u, 10u, 11u
    };
    const std::array<RhiUiDrawCmd, 3> ui_c = {{
        {0u, 6u, 0.0f, 0.0f, 240.0f, 135.0f, 0ULL, false},
        {6u, 6u, 0.0f, 0.0f, 240.0f, 135.0f, *checker_id, false},
        {12u, 6u, 0.0f, 0.0f, 240.0f, 135.0f, 0ULL, true},
    }};
    RhiUiOverlayData ui{};
    ui.vertices = ui_v;
    ui.indices = ui_i;
    ui.commands = ui_c;
    ui.sdf_atlas_r8 = sdf_atlas;
    ui.sdf_width = 32u;
    ui.sdf_height = 32u;
    sw.set_ui_overlay(&ui);

    STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
    STRATUM_EXPECT_TRUE(sw.readback_rgba8(full_rgba, rw, rh).has_value());
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(skin_bent_rgba, full_rgba) > 5.0);

    // Verify SDF glyph center pixel at (38, 17) received yellow/cyan SDF color (R=255, G=238, B=51 -> actually 0xFF33EEFF is R=FF, G=EE, B=33)
    const size_t glyph_off = (17u * rw + 38u) * 4u;
    STRATUM_EXPECT_TRUE(full_rgba[glyph_off + 0u] > 200u);
    STRATUM_EXPECT_TRUE(full_rgba[glyph_off + 1u] > 180u);

    const std::filesystem::path png_path = scratch.dir / "sw_rich.png";
    STRATUM_EXPECT_TRUE(sw.dump_png(png_path).has_value());
    auto reloaded = assets::load_png(png_path, true);
    STRATUM_EXPECT_TRUE(reloaded.has_value());
    if (reloaded) {
        STRATUM_EXPECT_EQ(reloaded->width, 240u);
        STRATUM_EXPECT_EQ(reloaded->height, 135u);
    }

    sw.shutdown();
    world.clear();
    assets.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_backend_maturity_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
