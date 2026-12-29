#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/debug_view.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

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

MaterialGraph make_advanced_v2_material(std::string_view name) {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = std::string(name);
    g.alpha_mode = 0u;
    g.alpha_cutoff = 0.5f;

    MaterialNode n1{}; n1.id = 1u; n1.kind = MaterialNodeKind::Time; n1.name = "Time"; n1.pos = {20.0f, 20.0f};
    MaterialNode n2{}; n2.id = 2u; n2.kind = MaterialNodeKind::UvPanner; n2.name = "UvPan"; n2.pos = {230.0f, 20.0f};
    n2.vec2_val = {0.15f, 0.10f}; n2.vec2_val2 = {2.0f, 2.0f};
    MaterialNode n3{}; n3.id = 3u; n3.kind = MaterialNodeKind::UvRotator; n3.name = "UvRot"; n3.pos = {440.0f, 20.0f};
    n3.float_val = 0.35f; n3.float_val2 = 0.15f; n3.vec2_val = {0.5f, 0.5f};

    MaterialNode n4{}; n4.id = 4u; n4.kind = MaterialNodeKind::ValueNoise; n4.name = "ValNoise"; n4.pos = {650.0f, 20.0f};
    n4.float_val = 6.0f;
    MaterialNode n5{}; n5.id = 5u; n5.kind = MaterialNodeKind::FbmNoise; n5.name = "Fbm"; n5.pos = {650.0f, 150.0f};
    n5.float_val = 4.0f; n5.float_val2 = 2.0f; n5.float_val3 = 0.5f; n5.noise_octaves = 4u;
    MaterialNode n6{}; n6.id = 6u; n6.kind = MaterialNodeKind::VoronoiNoise; n6.name = "Voronoi"; n6.pos = {650.0f, 280.0f};
    n6.float_val = 5.0f; n6.float_val2 = 0.9f;

    MaterialNode n7{}; n7.id = 7u; n7.kind = MaterialNodeKind::TriplanarSample; n7.name = "Triplanar"; n7.pos = {650.0f, 410.0f};
    n7.texture_uri = "tex://checker"; n7.texture_srgb = true; n7.float_val = 1.2f; n7.float_val2 = 4.0f;
    MaterialNode n8{}; n8.id = 8u; n8.kind = MaterialNodeKind::ParallaxBump; n8.name = "Parallax"; n8.pos = {650.0f, 550.0f};
    n8.texture_uri = "tex://brick_normal"; n8.texture_srgb = false; n8.float_val = 0.03f; n8.float_val2 = 2.2f; n8.noise_octaves = 6u;

    MaterialNode n9{}; n9.id = 9u; n9.kind = MaterialNodeKind::VertexColor; n9.name = "VtxCol"; n9.pos = {20.0f, 170.0f};
    MaterialNode n10{}; n10.id = 10u; n10.kind = MaterialNodeKind::WorldPos; n10.name = "WPos"; n10.pos = {20.0f, 300.0f};
    MaterialNode n11{}; n11.id = 11u; n11.kind = MaterialNodeKind::WorldNormal; n11.name = "WNrm"; n11.pos = {20.0f, 430.0f};
    MaterialNode n12{}; n12.id = 12u; n12.kind = MaterialNodeKind::ViewDir; n12.name = "VDir"; n12.pos = {20.0f, 560.0f};
    MaterialNode n13{}; n13.id = 13u; n13.kind = MaterialNodeKind::DepthFade; n13.name = "DepthFade"; n13.pos = {230.0f, 560.0f};
    n13.float_val = 6.0f; n13.float_val2 = 0.2f;

    MaterialNode n14{}; n14.id = 14u; n14.kind = MaterialNodeKind::Smoothstep; n14.name = "Smooth"; n14.pos = {860.0f, 120.0f};
    n14.float_val = 0.2f; n14.float_val2 = 0.8f;
    MaterialNode n15{}; n15.id = 15u; n15.kind = MaterialNodeKind::Remap; n15.name = "RemapRough"; n15.pos = {860.0f, 250.0f};
    n15.float_val = 0.0f; n15.float_val2 = 1.0f; n15.vec2_val = {0.10f, 0.55f}; n15.clamp_output = true;
    MaterialNode n16{}; n16.id = 16u; n16.kind = MaterialNodeKind::OneMinus; n16.name = "OneMinus"; n16.pos = {860.0f, 380.0f};
    MaterialNode n17{}; n17.id = 17u; n17.kind = MaterialNodeKind::Saturate; n17.name = "Saturate"; n17.pos = {860.0f, 510.0f};

    MaterialNode n18{}; n18.id = 18u; n18.kind = MaterialNodeKind::ColorParam; n18.name = "TintColor"; n18.pos = {230.0f, 170.0f};
    n18.param_name = "TintColor"; n18.vec4_val = {0.12f, 0.68f, 0.98f, 1.0f};
    MaterialNode n19{}; n19.id = 19u; n19.kind = MaterialNodeKind::ScalarParam; n19.name = "EmissiveGain"; n19.pos = {230.0f, 300.0f};
    n19.param_name = "EmissiveGain"; n19.float_val = 0.45f;
    MaterialNode n20{}; n20.id = 20u; n20.kind = MaterialNodeKind::Vec3Param; n20.name = "SheenTint"; n20.pos = {230.0f, 430.0f};
    n20.param_name = "SheenTint"; n20.vec3_val = {0.95f, 0.80f, 0.45f};
    MaterialNode n21{}; n21.id = 21u; n21.kind = MaterialNodeKind::Fresnel; n21.name = "RimFresnel"; n21.pos = {440.0f, 170.0f};
    n21.float_val = 2.4f; n21.float_val2 = 0.08f;

    MaterialNode n22{}; n22.id = 22u; n22.kind = MaterialNodeKind::Lerp; n22.name = "BaseMix"; n22.pos = {1070.0f, 140.0f};
    MaterialNode n23{}; n23.id = 23u; n23.kind = MaterialNodeKind::Math; n23.name = "VtxTint"; n23.pos = {860.0f, 230.0f};
    n23.math_op = MaterialMathOp::Mul;
    MaterialNode n24{}; n24.id = 24u; n24.kind = MaterialNodeKind::Math; n24.name = "EmissiveMul"; n24.pos = {860.0f, 340.0f};
    n24.math_op = MaterialMathOp::Mul;

    MaterialNode n25{}; n25.id = 25u; n25.kind = MaterialNodeKind::MasterPBR; n25.name = "Master"; n25.pos = {1060.0f, 220.0f};
    n25.master_metallic = 0.35f;
    n25.master_roughness = 0.22f;
    n25.master_clearcoat = 0.90f;
    n25.master_clearcoat_roughness = 0.06f;
    n25.master_sheen = 0.40f;
    n25.master_sheen_roughness = 0.32f;
    n25.master_subsurface = 0.35f;
    n25.master_subsurface_color = {0.20f, 0.85f, 1.0f};
    n25.master_anisotropy = 0.55f;

    g.nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13,
               n14, n15, n16, n17, n18, n19, n20, n21, n22, n23, n24, n25};
    g.links = {
        {1u,  "time",     2u,  "time"},
        {2u,  "uv",       3u,  "uv"},
        {3u,  "uv",       4u,  "uv"},
        {3u,  "uv",       5u,  "uv"},
        {3u,  "uv",       6u,  "uv"},
        {3u,  "uv",       8u,  "uv"},
        {10u, "xyz",      7u,  "world_pos"},
        {11u, "xyz",      7u,  "world_normal"},
        {5u,  "value",    14u, "x"},
        {14u, "out",      15u, "x"},
        {6u,  "edge",     16u, "x"},
        {4u,  "value",    17u, "x"},
        {18u, "rgb",      22u, "a"},
        {7u,  "rgb",      22u, "b"},
        {14u, "out",      22u, "t"},
        {22u, "out",      23u, "a"},
        {9u,  "rgb",      23u, "b"},
        {23u, "out",      25u, "BaseColor"},
        {15u, "out",      25u, "Roughness"},
        {8u,  "normal",   25u, "Normal"},
        {17u, "out",      25u, "Clearcoat"},
        {13u, "value",    25u, "ClearcoatRoughness"},
        {20u, "value",    25u, "SheenColor"},
        {12u, "ndotv",    25u, "SheenRoughness"},
        {16u, "out",      25u, "SubsurfaceWeight"},
        {18u, "rgb",      25u, "SubsurfaceColor"},
        {18u, "rgb",      24u, "a"},
        {19u, "value",    24u, "b"},
        {24u, "out",      25u, "Emissive"},
    };
    return g;
}

MaterialGraph make_simple_low_cost_material() {
    MaterialGraph g = make_default_material_graph("LowCostMat");
    g.nodes[0].vec4_val = {0.25f, 0.55f, 0.85f, 1.0f};
    g.nodes[1].master_roughness = 0.65f;
    return g;
}

double compute_rgba_mae(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    const size_t px_count = a.size() / 4u;
    for (size_t i = 0u; i < px_count; ++i) {
        const size_t o = i * 4u;
        sum += std::abs(static_cast<double>(a[o + 0u]) - static_cast<double>(b[o + 0u]));
        sum += std::abs(static_cast<double>(a[o + 1u]) - static_cast<double>(b[o + 1u]));
        sum += std::abs(static_cast<double>(a[o + 2u]) - static_cast<double>(b[o + 2u]));
    }
    return sum / static_cast<double>(px_count * 3u);
}

double compute_roi_rgba_mae(const std::vector<uint8_t>& a,
                            const std::vector<uint8_t>& b,
                            uint32_t w,
                            uint32_t h,
                            uint32_t x0,
                            uint32_t y0,
                            uint32_t x1,
                            uint32_t y1) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    const uint32_t cx0 = std::min(x0, w);
    const uint32_t cx1 = std::min(x1, w);
    const uint32_t cy0 = std::min(y0, h);
    const uint32_t cy1 = std::min(y1, h);
    double sum = 0.0;
    uint64_t n = 0u;
    for (uint32_t y = cy0; y < cy1; ++y) {
        for (uint32_t x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4u;
            sum += std::abs(static_cast<double>(a[o + 0u]) - static_cast<double>(b[o + 0u]));
            sum += std::abs(static_cast<double>(a[o + 1u]) - static_cast<double>(b[o + 1u]));
            sum += std::abs(static_cast<double>(a[o + 2u]) - static_cast<double>(b[o + 2u]));
            ++n;
        }
    }
    return n > 0u ? (sum / static_cast<double>(n * 3u)) : 0.0;
}

void compute_roi_mean_rgb(const std::vector<uint8_t>& rgba,
                          uint32_t w,
                          uint32_t h,
                          uint32_t x0,
                          uint32_t y0,
                          uint32_t x1,
                          uint32_t y1,
                          double& out_r,
                          double& out_g,
                          double& out_b) {
    out_r = out_g = out_b = 0.0;
    const uint32_t cx0 = std::min(x0, w);
    const uint32_t cx1 = std::min(x1, w);
    const uint32_t cy0 = std::min(y0, h);
    const uint32_t cy1 = std::min(y1, h);
    uint64_t n = 0u;
    for (uint32_t y = cy0; y < cy1; ++y) {
        for (uint32_t x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            out_r += rgba[o + 0u];
            out_g += rgba[o + 1u];
            out_b += rgba[o + 2u];
            ++n;
        }
    }
    if (n > 0u) {
        out_r /= static_cast<double>(n);
        out_g /= static_cast<double>(n);
        out_b /= static_cast<double>(n);
    }
}

void maybe_dump_png(const std::string& filename,
                    const std::vector<uint8_t>& rgba,
                    uint32_t w,
                    uint32_t h) {
    const char* out_dir = std::getenv("STRATUM_MAT_DEBUG_OUT_DIR");
    if (!out_dir || out_dir[0] == '\0') {
        return;
    }
    const fs::path p = fs::path(out_dir) / filename;
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.rgba8 = rgba;
    (void)assets::save_png(p, td);
}

void verify_spirv_with_validator(const std::vector<uint32_t>& spv_words, const fs::path& tmp_dir, std::string_view tag) {
    const fs::path val = core::os_find_executable("spirv-val");
    if (val.empty()) {
        return;
    }
    const fs::path spv_path = tmp_dir / (std::string(tag) + ".spv");
    STRATUM_EXPECT_TRUE(save_spirv_words(spv_path, spv_words).has_value());
    std::string out;
    auto rc = core::os_run_process(val, {"--target-env", "vulkan1.3", spv_path.string()}, &out);
    if (!rc || *rc != 0) {
        std::fprintf(stderr, "spirv-val failed for %.*s: %s\n",
                     static_cast<int>(tag.size()), tag.data(), out.c_str());
    }
    STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
}

void run_gpu_material_debug_pass(const rhi::VkDeviceSelection& dev_sel,
                                 std::string_view gpu_tag,
                                 const fs::path& tmp_dir,
                                 bool dump_visuals,
                                 bool vvl_available) {
    const MaterialGraph adv_graph = make_advanced_v2_material("GpuAdvV2");
    const MaterialGraph low_graph = make_simple_low_cost_material();

    const fs::path adv_mat_path = tmp_dir / "adv_v2.stmat";
    STRATUM_EXPECT_TRUE(save_stmat(adv_mat_path, adv_graph).has_value());

    SceneDocument doc{};
    doc.name = "Rank11GpuShowcase";
    doc.settings.ambient = Float3{0.14f, 0.16f, 0.22f};

    SceneCamera cam{};
    cam.name = "MainCam";
    cam.pos = Float3{0.0f, 1.8f, 6.2f};
    cam.look_at = Float3{0.0f, 1.1f, 0.0f};
    cam.fov = 48.0f;
    cam.near_z = 0.1f;
    cam.far_z = 120.0f;
    cam.primary = true;
    doc.cameras.push_back(cam);

    SceneLight sun{};
    sun.name = "Sun";
    sun.type = "directional";
    sun.dir = Float3{-0.45f, -0.85f, -0.35f};
    sun.color = Float3{1.0f, 0.96f, 0.90f};
    sun.intensity = 3.2f;
    sun.cast_shadows = true;
    doc.lights.push_back(sun);

    // Ground plane
    SceneEntity floor_e{};
    floor_e.name = "Ground";
    floor_e.mesh = "proc://plane";
    floor_e.pos = Float3{0.0f, 0.0f, 0.0f};
    floor_e.scale = Float3{12.0f, 1.0f, 12.0f};
    SceneMaterial floor_m{};
    floor_m.albedo = Float4{0.22f, 0.24f, 0.28f, 1.0f};
    floor_m.roughness = 0.72f;
    floor_e.material = floor_m;
    doc.entities.push_back(floor_e);

    // Left sphere: Low-cost custom material (cool on complexity heatmap)
    SceneEntity left_e{};
    left_e.name = "LowCostSphere";
    left_e.mesh = "proc://sphere";
    left_e.pos = Float3{-2.1f, 1.1f, 0.0f};
    left_e.scale = Float3{1.15f, 1.15f, 1.15f};
    doc.entities.push_back(left_e);

    // Center hero sphere: Advanced .stmat v2 material (all new procedural + PBR + runtime param overrides)
    SceneEntity hero_e{};
    hero_e.name = "HeroSphere";
    hero_e.mesh = "proc://sphere";
    hero_e.pos = Float3{0.0f, 1.15f, 0.0f};
    hero_e.scale = Float3{1.30f, 1.30f, 1.30f};
    doc.entities.push_back(hero_e);

    // Right sphere: Standard PBR sphere for contrast
    SceneEntity right_e{};
    right_e.name = "StdPbrSphere";
    right_e.mesh = "proc://sphere";
    right_e.pos = Float3{2.1f, 1.1f, 0.0f};
    right_e.scale = Float3{1.15f, 1.15f, 1.15f};
    SceneMaterial right_m{};
    right_m.albedo = Float4{0.82f, 0.32f, 0.20f, 1.0f};
    right_m.metallic = 0.65f;
    right_m.roughness = 0.28f;
    right_m.clearcoat = 0.5f;
    right_e.material = right_m;
    doc.entities.push_back(right_e);

    runtime::EngineRuntime rt;
    runtime::RuntimeConfig rcfg{};
    rcfg.headless = true;
    rcfg.width = 640u;
    rcfg.height = 360u;
    rcfg.enable_validation = true;
    const char* req_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
    rcfg.require_validation = vvl_available || (req_env && std::string_view(req_env) == "1");
    rcfg.enable_sync_validation = true;
    rcfg.device_selection = dev_sel;
    rcfg.nextgen = true;

    auto init_st = rt.init(rcfg);
    if (!init_st) {
        std::fprintf(stderr, "[%.*s] EngineRuntime init failed: %s\n",
                     static_cast<int>(gpu_tag.size()), gpu_tag.data(), init_st.error().message.c_str());
    }
    STRATUM_EXPECT_TRUE(init_st.has_value());
    if (!init_st) return;

    STRATUM_EXPECT_TRUE(rt.load_scene_document(doc, tmp_dir).has_value());

    // 1. Compile & register both low-cost and full .stmat v2 materials + verify SPIR-V via spirv-val!
    auto low_res = rt.compile_and_register_material_graph_detailed(low_graph, {}, "low_cost.frag", true, 0u);
    STRATUM_EXPECT_TRUE(low_res.ok);
    STRATUM_EXPECT_FALSE(low_res.used_fallback);
    if (!low_res.spv_words.empty()) {
        verify_spirv_with_validator(low_res.spv_words, tmp_dir, std::string(gpu_tag) + "_low");
    }

    auto adv_res = rt.compile_and_register_material_graph_detailed(adv_graph, {}, "adv_v2.frag", true, 0u);
    STRATUM_EXPECT_TRUE(adv_res.ok);
    STRATUM_EXPECT_FALSE(adv_res.used_fallback);
    STRATUM_EXPECT_EQ(adv_res.compiled.parameter_slots.size(), 3u);
    STRATUM_EXPECT_TRUE(adv_res.complexity.weighted_cost > low_res.complexity.weighted_cost);
    STRATUM_EXPECT_TRUE(adv_res.complexity.normalized_heat > low_res.complexity.normalized_heat);
    if (!adv_res.spv_words.empty()) {
        verify_spirv_with_validator(adv_res.spv_words, tmp_dir, std::string(gpu_tag) + "_adv");
    }

    auto bind_material = [&](const std::string& ent_name,
                             const runtime::EngineRuntime::MaterialLiveCompileResult& mr) {
        const ecs::Entity ent = rt.entity_map().entities.at(ent_name);
        ecs::MaterialComponent mc{};
        mc.base_color = mr.compiled.baked_material.albedo;
        mc.metallic = mr.compiled.baked_material.metallic;
        mc.roughness = mr.compiled.baked_material.roughness;
        mc.emissive = mr.compiled.baked_material.emissive;
        mc.clearcoat = mr.compiled.baked_material.clearcoat;
        mc.clearcoat_roughness = mr.compiled.baked_material.clearcoat_roughness;
        mc.sheen = mr.compiled.baked_material.sheen;
        mc.sheen_color = mr.compiled.baked_material.sheen_color;
        mc.subsurface = mr.compiled.baked_material.subsurface;
        mc.subsurface_color = mr.compiled.baked_material.subsurface_color;
        mc.custom_material_id = mr.material_id;
        if (!mr.compiled.texture_slot_uris[0].empty()) {
            if (auto t = rt.assets().load_texture(mr.compiled.texture_slot_uris[0], tmp_dir, mr.compiled.texture_slot_srgb[0])) {
                mc.albedo_tex_id = *t;
            }
        }
        if (!mr.compiled.texture_slot_uris[1].empty()) {
            if (auto t = rt.assets().load_texture(mr.compiled.texture_slot_uris[1], tmp_dir, mr.compiled.texture_slot_srgb[1])) {
                mc.normal_tex_id = *t;
            }
        }
        rt.world().add_component(ent, mc);
    };

    bind_material("LowCostSphere", low_res);
    bind_material("HeroSphere", adv_res);

    // Frame 1: Full advanced PBR + clearcoat/sheen/subsurface/anisotropy/noise/triplanar/POM (cyan TintColor default)
    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    std::vector<uint8_t> frame_pbr_cyan;
    uint32_t rw = 0u, rh = 0u;
    STRATUM_EXPECT_TRUE(rt.readback_rgba8(frame_pbr_cyan, rw, rh).has_value());
    STRATUM_EXPECT_EQ(rw, 640u);
    STRATUM_EXPECT_EQ(rh, 360u);
    if (dump_visuals) maybe_dump_png("01_adv_pbr_default.png", frame_pbr_cyan, rw, rh);

    // Frame 2: Live Parameter Override change WITHOUT shader recompilation!
    const uint64_t glslc_before_override = material_glslc_invocation_count();
    {
        const ecs::Entity hero_ent = rt.entity_map().entities.at("HeroSphere");
        auto* mc = rt.world().get<ecs::MaterialComponent>(hero_ent);
        STRATUM_EXPECT_TRUE(mc != nullptr);
        if (mc) {
            MaterialParameterOverrides ov{};
            ov.set_vec4("TintColor", Float4{0.98f, 0.14f, 0.08f, 1.0f}); // vivid crimson-orange!
            ov.set_scalar("EmissiveGain", 1.35f);
            mc->param_overrides = ov.values;
        }
    }
    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    const uint64_t glslc_after_override = material_glslc_invocation_count();
    STRATUM_EXPECT_EQ(glslc_after_override, glslc_before_override); // ZERO recompiles!

    std::vector<uint8_t> frame_pbr_override;
    STRATUM_EXPECT_TRUE(rt.readback_rgba8(frame_pbr_override, rw, rh).has_value());
    if (dump_visuals) maybe_dump_png("02_param_override_no_recompile.png", frame_pbr_override, rw, rh);
    double cyan_r = 0.0, cyan_g = 0.0, cyan_b = 0.0;
    double red_r = 0.0, red_g = 0.0, red_b = 0.0;
    compute_roi_mean_rgb(frame_pbr_cyan, rw, rh, 260u, 110u, 380u, 250u, cyan_r, cyan_g, cyan_b);
    compute_roi_mean_rgb(frame_pbr_override, rw, rh, 260u, 110u, 380u, 250u, red_r, red_g, red_b);
    STRATUM_EXPECT_TRUE(red_r > cyan_r + 30.0); // Hero sphere visibly shifted to red without recompile!

    // Frame 3: Solo-Node Intermediate Preview (VoronoiNoise false-color!)
    {
        MaterialCompileOptions solo_opts{};
        solo_opts.debug_preview_node_id = 6u; // Voronoi
        solo_opts.debug_preview_pin = "edge";
        solo_opts.debug_preview_false_color = true;
        auto solo_res = rt.compile_and_register_material_graph_detailed(adv_graph, solo_opts, "solo_voronoi.frag", true, 0u);
        STRATUM_EXPECT_TRUE(solo_res.ok);
        STRATUM_EXPECT_FALSE(solo_res.used_fallback);
        if (!solo_res.spv_words.empty()) {
            verify_spirv_with_validator(solo_res.spv_words, tmp_dir, std::string(gpu_tag) + "_solo");
        }
        const ecs::Entity hero_ent = rt.entity_map().entities.at("HeroSphere");
        auto* mc = rt.world().get<ecs::MaterialComponent>(hero_ent);
        STRATUM_EXPECT_TRUE(mc != nullptr);
        if (mc) mc->custom_material_id = solo_res.material_id;
    }
    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    std::vector<uint8_t> frame_solo;
    STRATUM_EXPECT_TRUE(rt.readback_rgba8(frame_solo, rw, rh).has_value());
    if (dump_visuals) maybe_dump_png("03_solo_node_voronoi_falsecolor.png", frame_solo, rw, rh);
    STRATUM_EXPECT_TRUE(compute_roi_rgba_mae(frame_pbr_override, frame_solo, rw, rh, 290u, 145u, 350u, 205u) > 25.0);

    // Frame 4: DebugViewMode::ShaderComplexity Live Heatmap!
    {
        const ecs::Entity hero_ent = rt.entity_map().entities.at("HeroSphere");
        if (auto* mc = rt.world().get<ecs::MaterialComponent>(hero_ent)) {
            mc->custom_material_id = adv_res.material_id; // restore heavy custom material
        }
        rt.renderer().set_debug_view_mode(rhi::DebugViewMode::ShaderComplexity);
    }
    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    std::vector<uint8_t> frame_heat;
    STRATUM_EXPECT_TRUE(rt.readback_rgba8(frame_heat, rw, rh).has_value());
    if (dump_visuals) maybe_dump_png("04_shader_complexity_heatmap.png", frame_heat, rw, rh);
    double low_r = 0.0, low_g = 0.0, low_b = 0.0;
    double high_r = 0.0, high_g = 0.0, high_b = 0.0;
    double std_r = 0.0, std_g = 0.0, std_b = 0.0;
    compute_roi_mean_rgb(frame_heat, rw, rh, 162u, 160u, 202u, 200u, low_r, low_g, low_b);
    compute_roi_mean_rgb(frame_heat, rw, rh, 295u, 150u, 345u, 200u, high_r, high_g, high_b);
    compute_roi_mean_rgb(frame_heat, rw, rh, 438u, 160u, 478u, 200u, std_r, std_g, std_b);
    STRATUM_EXPECT_TRUE(compute_rgba_mae(frame_pbr_override, frame_heat) > 15.0);
    // Standard PBR (right) is cool green, low custom PBR (left) is warm orange-red,
    // and heavy procedural v2 (center, heat ~0.98) climbs to white-hot (highest total luminance + high R).
    STRATUM_EXPECT_TRUE(std_g > std_r + 60.0);
    STRATUM_EXPECT_TRUE(low_r > low_g + 40.0);
    STRATUM_EXPECT_TRUE(high_r > 180.0 && (high_r + high_g + high_b) > (low_r + low_g + low_b) + 80.0);

    // Frame 5: Safe Hot-Reload Fallback Shader on deliberate glslc failure + recovery!
    rt.renderer().set_debug_view_mode(rhi::DebugViewMode::Lit);
    {
        CustomMaterialNodeRegistry broken_reg;
        broken_reg.register_node("GpuBrokenNode", [](const CustomMaterialNodeEvalInput&) -> Result<CustomMaterialNodeEvalOutput> {
            CustomMaterialNodeEvalOutput o{};
            o.glsl_expr = "invalid_gpu_symbol_xyz + vec3(1.0)";
            o.output_type = MaterialPinType::Vec3;
            return o;
        });

        MaterialGraph broken = make_default_material_graph("BrokenHotReload");
        MaterialNode bn{};
        bn.id = 77u; bn.kind = MaterialNodeKind::Custom; bn.name = "BrokenShaderNode77"; bn.custom_type = "GpuBrokenNode";
        broken.nodes.push_back(bn);
        broken.links.clear();
        broken.links.push_back({77u, "out", 2u, "BaseColor"});

        MaterialCompileOptions bopts{};
        bopts.custom_nodes = &broken_reg;
        const uint64_t fb_id = adv_res.material_id;
        auto fb_res = rt.compile_and_register_material_graph_detailed(broken, bopts, "broken_hotreload.frag", true, fb_id);
        STRATUM_EXPECT_FALSE(fb_res.ok);
        STRATUM_EXPECT_TRUE(fb_res.used_fallback);
        STRATUM_EXPECT_TRUE(rt.renderer().is_custom_material_fallback(fb_id));
        STRATUM_EXPECT_FALSE(fb_res.diagnostics.empty());
        bool attributed_77 = false;
        for (const auto& d : fb_res.diagnostics) {
            if (d.node_id == 77u && d.node_name == "BrokenShaderNode77") {
                attributed_77 = true;
                break;
            }
        }
        STRATUM_EXPECT_TRUE(attributed_77);
    }
    STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    std::vector<uint8_t> frame_fallback;
    STRATUM_EXPECT_TRUE(rt.readback_rgba8(frame_fallback, rw, rh).has_value());
    if (dump_visuals) maybe_dump_png("05_safe_error_fallback_checker.png", frame_fallback, rw, rh);
    double fb_r = 0.0, fb_g = 0.0, fb_b = 0.0;
    compute_roi_mean_rgb(frame_fallback, rw, rh, 295u, 150u, 345u, 200u, fb_r, fb_g, fb_b);
    // Magenta checker on sphere interior has dramatically stronger R & B than G!
    STRATUM_EXPECT_TRUE(fb_r > fb_g + 40.0 && fb_b > fb_g + 35.0);

    // Clean recovery back to valid compiled material
    {
        auto rec_res = rt.compile_and_register_material_graph_detailed(adv_graph, {}, "recovered.frag", true, 0u);
        STRATUM_EXPECT_TRUE(rec_res.ok);
        STRATUM_EXPECT_FALSE(rec_res.used_fallback);
        STRATUM_EXPECT_FALSE(rt.renderer().is_custom_material_fallback(rec_res.material_id));
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
    }

    // Check 0 VVL / SyncVal errors on this GPU
    const auto vrep = rt.renderer().context().validation_report();
    std::printf("[MaterialShaderDebugGPU %.*s] vvl=%s syncval=%s vvl_err=%llu sync_err=%llu\n",
                static_cast<int>(gpu_tag.size()), gpu_tag.data(),
                vrep.validation_enabled ? "on" : "off",
                vrep.sync_validation_enabled ? "on" : "off",
                static_cast<unsigned long long>(vrep.error_count),
                static_cast<unsigned long long>(vrep.sync_error_count));
    if (vvl_available) {
        STRATUM_EXPECT_TRUE(vrep.validation_enabled);
        STRATUM_EXPECT_TRUE(vrep.sync_validation_enabled);
    }
    STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
    STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);
    STRATUM_EXPECT_TRUE(rt.renderer().context().check_validation_errors().has_value());
    rt.shutdown();
}

} // namespace

STRATUM_TEST(material_shader_debug_gpu_multigpu_vvl_syncval) {
    TempDirGuard tmp("mat_dbg_gpu");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    // Enumerate available Vulkan physical devices (GPU0 NVIDIA Blackwell & GPU1 AMD RADV when present)
    const auto gpus_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(gpus_res.has_value());
    if (!gpus_res || gpus_res->empty()) {
        return;
    }

    uint32_t tested_gpus = 0u;
    for (size_t i = 0u; i < gpus_res->size(); ++i) {
        if (!(*gpus_res)[i].meets_minimum_requirements) {
            continue;
        }
        rhi::VkDeviceSelection sel{};
        sel.gpu_index = static_cast<int32_t>(i);
        const std::string tag = std::format("gpu{}", i);
        std::printf("[MaterialShaderDebugGPU] Running VVL+SyncVal pass on GPU%zu: %s\n",
                    i, (*gpus_res)[i].device_name.c_str());
        run_gpu_material_debug_pass(sel, tag, tmp.path, tested_gpus == 0u, vvl_avail);
        ++tested_gpus;
    }
    STRATUM_EXPECT_TRUE(tested_gpus >= 1u);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_shader_debug_cli_mcp_and_editor_ui_e2e) {
    TempDirGuard tmp("mat_dbg_cli_mcp");
    const MaterialGraph g = make_advanced_v2_material("CliMcpEditorMat");
    const fs::path mat_path = tmp.path / "materials" / "showcase_v2.stmat";
    const fs::path glsl_dump = tmp.path / "dumped_solo.frag";
    STRATUM_EXPECT_TRUE(save_stmat(mat_path, g).has_value());

    // 1. Live CLI `stratum material-debug` with --solo-node, --dump-glsl, --disasm, --complexity, --target all, --json
    {
        std::string cli_out;
        const std::vector<std::string> args = {
            "material-debug",
            mat_path.string(),
            "--solo-node", "Voronoi",
            "--solo-pin", "edge",
            "--false-color",
            "--dump-glsl", glsl_dump.string(),
            "--disasm",
            "--complexity",
            "--target", "all",
            "--json"
        };
        auto rc = core::os_run_process(STRATUM_CLI_PATH, args, &cli_out);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(fs::exists(glsl_dump));
        auto parsed = parse_json(cli_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("ok")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("solo_node_id")->number_val, 6.0);
            STRATUM_EXPECT_TRUE(parsed->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_TRUE(parsed->find("complexity")->find("alu_ops")->number_val > 0.0);
            STRATUM_EXPECT_FALSE(parsed->find("disassembly")->string_val.empty());
            STRATUM_EXPECT_TRUE(parsed->find("cross_targets")->find("hlsl_sm6") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("cross_targets")->find("msl23") != nullptr);
            STRATUM_EXPECT_TRUE(parsed->find("cross_targets")->find("wgsl") != nullptr);
        }

        // Negative CLI checks: unknown --solo-node & invalid --target MUST emit valid JSON {"ok":false,...}
        std::string bad_solo_out;
        auto bad_solo_rc = core::os_run_process(STRATUM_CLI_PATH, {
            "material-debug", mat_path.string(), "--solo-node", "NonExistentNode999", "--json"
        }, &bad_solo_out);
        STRATUM_EXPECT_TRUE(bad_solo_rc.has_value() && *bad_solo_rc != 0);
        auto bad_solo_j = parse_json(bad_solo_out);
        STRATUM_EXPECT_TRUE(bad_solo_j.has_value() && bad_solo_j->is_object() &&
                            bad_solo_j->find("ok") && !bad_solo_j->find("ok")->bool_val);

        std::string bad_tgt_out;
        auto bad_tgt_rc = core::os_run_process(STRATUM_CLI_PATH, {
            "material-debug", mat_path.string(), "--target", "bogus_lang", "--json"
        }, &bad_tgt_out);
        STRATUM_EXPECT_TRUE(bad_tgt_rc.has_value() && *bad_tgt_rc != 0);
        auto bad_tgt_j = parse_json(bad_tgt_out);
        STRATUM_EXPECT_TRUE(bad_tgt_j.has_value() && bad_tgt_j->is_object() &&
                            bad_tgt_j->find("ok") && !bad_tgt_j->find("ok")->bool_val);

        // Text mode `--target glsl` MUST emit generated GLSL
        std::string glsl_txt_out;
        auto glsl_txt_rc = core::os_run_process(STRATUM_CLI_PATH, {
            "material-debug", mat_path.string(), "--target", "glsl"
        }, &glsl_txt_out);
        STRATUM_EXPECT_TRUE(glsl_txt_rc.has_value() && *glsl_txt_rc == 0);
        STRATUM_EXPECT_TRUE(glsl_txt_out.find("--- Generated GLSL") != std::string::npos);
    }

    // 2. Live MCP `material.inspect` + `material.debug` + `render.capture` with `shader_complexity`
    {
        const fs::path scene_path = tmp.path / "scenes" / "mat_mcp.stscene";
        SceneDocument sdoc{};
        sdoc.name = "McpMatScene";
        sdoc.cameras.push_back(SceneCamera{});
        sdoc.lights.push_back(SceneLight{});
        SceneEntity e{};
        e.name = "ShowcaseOrb";
        e.mesh = "proc://sphere";
        e.pos = Float3{0.0f, 1.0f, 0.0f};
        e.material_graph_uri = "../materials/showcase_v2.stmat";
        sdoc.entities.push_back(e);
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, sdoc).has_value());

        mcp::AuthoringSession sess;
        sess.set_gpu_backend(mcp::create_vulkan_mcp_backend());
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        JsonValue mi_args = JsonValue::make_object();
        mi_args.set("entity", "ShowcaseOrb");
        auto mi = sess.call_tool("material.inspect", mi_args);
        STRATUM_EXPECT_TRUE(mi.has_value() && mi->find("valid")->bool_val);

        JsonValue md_args = JsonValue::make_object();
        md_args.set("entity", "ShowcaseOrb");
        md_args.set("solo_node", "Fbm");
        md_args.set("include_disasm", true);
        md_args.set("cross_target", "wgsl");
        auto md = sess.call_tool("material.debug", md_args);
        STRATUM_EXPECT_TRUE(md.has_value() && md->find("spirv_compiled")->bool_val);

        const fs::path heat_png = tmp.path / "mcp_heat.png";
        JsonValue rc_args = JsonValue::make_object();
        rc_args.set("out_path", heat_png.string());
        rc_args.set("width", 320u);
        rc_args.set("height", 180u);
        rc_args.set("nextgen", true);
        rc_args.set("debug_view", "shader_complexity");
        auto rc_res = sess.call_tool("render.capture", rc_args);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        STRATUM_EXPECT_TRUE(fs::exists(heat_png));
        sess.shutdown();
    }

    // 3. Headless 1280x720 EditorApp Material Graph + Shader Debug drawer + safe hot-reload fallback!
    {
        const fs::path scene_path = tmp.path / "scenes" / "mat_editor.stscene";
        SceneDocument sdoc{};
        sdoc.name = "EditorMatScene";
        SceneCamera cam{};
        cam.pos = Float3{0.0f, 1.8f, 4.2f};
        cam.look_at = Float3{0.0f, 0.75f, 0.0f};
        sdoc.cameras.push_back(cam);
        sdoc.lights.push_back(SceneLight{});
        SceneEntity e{};
        e.name = "EditorOrb";
        e.mesh = "proc://sphere";
        e.pos = Float3{0.0f, 1.75f, 0.0f};
        e.scale = Float3{1.35f, 1.35f, 1.35f};
        e.material_graph_uri = "../materials/showcase_v2.stmat";
        sdoc.entities.push_back(e);
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, sdoc).has_value());

        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 1280u;
        ecfg.height = 720u;
        ecfg.scene_path = scene_path;
        ecfg.nextgen_rendering = true;
        ecfg.enable_validation = true;
        ecfg.open_material_editor = true;
        ecfg.open_shader_debug = true;
        ecfg.open_material_path = mat_path;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
        app.select_entity("EditorOrb");
        STRATUM_EXPECT_TRUE(app.is_material_editor_visible());
        STRATUM_EXPECT_TRUE(app.is_material_shader_debug_visible());
        STRATUM_EXPECT_TRUE(app.material_complexity_stats().total_instructions > 0u);

        // Live parameter override in EditorApp with ZERO glslc invocations!
        const uint64_t g_before = material_glslc_invocation_count();
        STRATUM_EXPECT_TRUE(app.set_material_param_override("TintColor", Float4{0.95f, 0.35f, 0.12f, 1.0f}).has_value());
        STRATUM_EXPECT_EQ(material_glslc_invocation_count(), g_before);

        // Step & optionally dump 1280x720 PNG for visual inspection!
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        if (const char* out_dir = std::getenv("STRATUM_MAT_DEBUG_OUT_DIR"); out_dir && out_dir[0] != '\0') {
            STRATUM_EXPECT_TRUE(app.dump_png(fs::path(out_dir) / "06_editor_material_shader_debug_1280x720.png").has_value());
        }

        // Test Solo Node Preview toggle in EditorApp
        STRATUM_EXPECT_TRUE(app.set_material_solo_node(6u, true).has_value());
        STRATUM_EXPECT_EQ(app.material_solo_node_id(), 6u);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        if (const char* out_dir = std::getenv("STRATUM_MAT_DEBUG_OUT_DIR"); out_dir && out_dir[0] != '\0') {
            STRATUM_EXPECT_TRUE(app.dump_png(fs::path(out_dir) / "07_editor_solo_node_1280x720.png").has_value());
        }

        // Test Safe Hot-Reload Fallback when .stmat on disk becomes corrupted!
        {
            std::ofstream ofs(mat_path, std::ios::binary | std::ios::trunc);
            ofs << "material \"CorruptLiveEdit\" { version: 2 node 1 \"Bad\" { kind: NotARealNodeKind } }\n";
        }
        STRATUM_EXPECT_FALSE(app.reload_material_graph_from_disk().has_value());
        STRATUM_EXPECT_TRUE(app.material_using_fallback());
        STRATUM_EXPECT_FALSE(app.material_compile_diagnostics().empty());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        if (const char* out_dir = std::getenv("STRATUM_MAT_DEBUG_OUT_DIR"); out_dir && out_dir[0] != '\0') {
            STRATUM_EXPECT_TRUE(app.dump_png(fs::path(out_dir) / "08_editor_fallback_banner_1280x720.png").has_value());
        }

        // Restore valid .stmat and reload cleanly
        STRATUM_EXPECT_TRUE(save_stmat(mat_path, g).has_value());
        STRATUM_EXPECT_TRUE(app.reload_material_graph_from_disk().has_value());
        STRATUM_EXPECT_FALSE(app.material_using_fallback());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        app.shutdown();
    }

#if defined(STRATUM_ENABLE_OPENGL)
    // 4. OpenGL backend DebugViewMode::ShaderComplexity MUST render distinct complexity heatmap vs Normals
    {
        rhi::GlRhiBackend gl;
        rhi::RhiDeviceConfig gcfg{};
        gcfg.width = 160u;
        gcfg.height = 90u;
        gcfg.shadow_map_size = 256u;
        if (auto gl_st = gl.init(gcfg); gl_st.has_value()) {
            ecs::World w;
            assets::AssetRegistry reg;
            auto sphere_id = reg.load_mesh("proc://sphere");
            STRATUM_EXPECT_TRUE(sphere_id.has_value());

            const ecs::Entity cam_e = w.create_entity();
            ecs::TransformComponent cam_t{.position = {0.0f, 1.0f, 3.5f}, .dirty = false};
            cam_t.world_matrix = Mat4::translate(Vec3(cam_t.position.x, cam_t.position.y, cam_t.position.z));
            w.add_component(cam_e, cam_t);
            w.add_component(cam_e, ecs::CameraComponent{.fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 100.0f, .primary = true});

            const ecs::Entity sun_e = w.create_entity();
            w.add_component(sun_e, ecs::DirectionalLightComponent{.direction = {-0.4f, -0.9f, -0.3f}, .color = {1.0f, 1.0f, 1.0f}, .intensity = 3.0f, .cast_shadows = false});

            const ecs::Entity orb_e = w.create_entity();
            ecs::TransformComponent orb_t{.position = {0.0f, 1.0f, 0.0f}, .scale = {1.2f, 1.2f, 1.2f}, .dirty = false};
            orb_t.world_matrix = Mat4::translate(Vec3(orb_t.position.x, orb_t.position.y, orb_t.position.z)) *
                                 Mat4::scale(Vec3(orb_t.scale.x, orb_t.scale.y, orb_t.scale.z));
            w.add_component(orb_e, orb_t);
            if (sphere_id) {
                w.add_component(orb_e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .bounds_min = {-1.0f, -1.0f, -1.0f}, .bounds_max = {1.0f, 1.0f, 1.0f}, .visible = true, .cast_shadows = false});
            }
            w.add_component(orb_e, ecs::MaterialComponent{.base_color = {0.2f, 0.6f, 0.9f, 1.0f}, .metallic = 0.1f, .roughness = 0.4f});

            std::vector<uint8_t> gl_nrm, gl_heat;
            uint32_t gw = 0u, gh = 0u;
            gl.set_debug_view_mode(rhi::DebugViewMode::Normals);
            STRATUM_EXPECT_TRUE(gl.render_world(w, reg).has_value());
            STRATUM_EXPECT_TRUE(gl.readback_rgba8(gl_nrm, gw, gh).has_value());

            gl.set_debug_view_mode(rhi::DebugViewMode::ShaderComplexity);
            STRATUM_EXPECT_TRUE(gl.render_world(w, reg).has_value());
            STRATUM_EXPECT_TRUE(gl.readback_rgba8(gl_heat, gw, gh).has_value());

            STRATUM_EXPECT_TRUE(compute_rgba_mae(gl_nrm, gl_heat) > 2.0);
            gl.shutdown();
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
