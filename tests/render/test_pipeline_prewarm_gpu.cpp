#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

namespace {

std::atomic<uint64_t> g_gpu_tmp_seq{0ULL};

// NVMe-staged temp dir inside build tree (NEVER /tmp tmpfs!).
struct NvmeTempDir {
    fs::path path;

    explicit NvmeTempDir(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        const uint64_t seq = g_gpu_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = base / std::format("_tmp_prewarm_gpu_{}_{}_{}", tag, core::os_pid(), seq);
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~NvmeTempDir() noexcept {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool ensure_vvl_layer_path() {
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available) {
        return true;
    }
    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    const fs::path manifest = fs::path(kHostVvlDir) / "VkLayer_khronos_validation.json";
    if (fs::is_regular_file(manifest, ec) && !ec) {
#if !defined(_WIN32)
        ::setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            ::setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
#endif
        avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available;
    }
    return false;
}

bool env_flag_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    const std::string_view sv(v);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON";
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

MaterialGraph make_emissive_material(std::string_view name,
                                     Float3 base_rgb,
                                     Float3 emissive_rgb,
                                     uint8_t alpha_mode = 0u) {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = std::string(name);
    g.alpha_mode = alpha_mode;
    g.alpha_cutoff = 0.5f;

    MaterialNode base_n{};
    base_n.id = 1u;
    base_n.kind = MaterialNodeKind::ConstantColor;
    base_n.name = "BaseCol";
    base_n.vec4_val = {base_rgb.x, base_rgb.y, base_rgb.z, alpha_mode == 2u ? 0.65f : 1.0f};

    MaterialNode emit_n{};
    emit_n.id = 2u;
    emit_n.kind = MaterialNodeKind::ConstantColor;
    emit_n.name = "EmitCol";
    emit_n.vec4_val = {emissive_rgb.x, emissive_rgb.y, emissive_rgb.z, 1.0f};

    MaterialNode master{};
    master.id = 3u;
    master.kind = MaterialNodeKind::MasterPBR;
    master.name = "Master";
    master.master_base_color = base_rgb;
    master.master_roughness = 0.35f;
    master.master_metallic = 0.1f;
    master.master_opacity = (alpha_mode == 2u) ? 0.65f : 1.0f;

    g.nodes = {base_n, emit_n, master};
    g.links = {
        {1u, "rgb", 3u, "BaseColor"},
        {2u, "rgb", 3u, "Emissive"},
    };
    return g;
}

Float3 sample_center_rgb(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) noexcept {
    if (rgba.size() < static_cast<size_t>(w) * h * 4u || w < 16u || h < 16u) {
        return Float3{0.0f, 0.0f, 0.0f};
    }
    double sr = 0.0;
    double sg = 0.0;
    double sb = 0.0;
    uint64_t cnt = 0ULL;
    const uint32_t x0 = w * 40u / 100u;
    const uint32_t x1 = w * 60u / 100u;
    const uint32_t y0 = h * 40u / 100u;
    const uint32_t y1 = h * 60u / 100u;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4u;
            sr += static_cast<double>(rgba[idx + 0u]);
            sg += static_cast<double>(rgba[idx + 1u]);
            sb += static_cast<double>(rgba[idx + 2u]);
            ++cnt;
        }
    }
    if (cnt == 0ULL) return Float3{0.0f, 0.0f, 0.0f};
    return Float3{
        static_cast<float>(sr / static_cast<double>(cnt)),
        static_cast<float>(sg / static_cast<double>(cnt)),
        static_cast<float>(sb / static_cast<double>(cnt))
    };
}

double mean_abs_pixel_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) noexcept {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0u; i < a.size(); i += 4u) {
        sum += std::abs(static_cast<double>(a[i + 0u]) - static_cast<double>(b[i + 0u]));
        sum += std::abs(static_cast<double>(a[i + 1u]) - static_cast<double>(b[i + 1u]));
        sum += std::abs(static_cast<double>(a[i + 2u]) - static_cast<double>(b[i + 2u]));
    }
    return sum / static_cast<double>((a.size() / 4u) * 3u);
}

void corrupt_files_with_extension(const fs::path& dir, std::string_view ext) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) return;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        if (entry.path().extension() == ext) {
            std::ofstream ofs(entry.path(), std::ios::binary | std::ios::trunc);
            const char bad[17] = "CORRUPT_ST_CACHE";
            ofs.write(bad, sizeof(bad));
        }
    }
}

} // namespace

STRATUM_TEST(gpu_cold_vs_warm_cache_hit_rate_and_corrupt_recovery) {
    const bool vvl_avail = ensure_vvl_layer_path();
    const bool want_vvl = vvl_avail || env_flag_on("STRATUM_REQUIRE_VK_VALIDATION");
    const bool want_sync = vvl_avail && env_flag_on("STRATUM_VK_SYNC_VALIDATION");

    NvmeTempDir tmp("cold_warm");
    const fs::path cache_dir = tmp.path / "cache";
    const fs::path mat_dir = tmp.path / "materials";
    const fs::path scene_dir = tmp.path / "scenes";
    const fs::path opaque_mat_path = mat_dir / "hero_opaque.stmat";
    const fs::path blend_mat_path = mat_dir / "shield_blend.stmat";
    const fs::path scene_path = scene_dir / "prewarm_test.stscene";

    STRATUM_EXPECT_TRUE(save_stmat(
        opaque_mat_path,
        make_emissive_material("HeroOpaque", {0.2f, 0.4f, 0.8f}, {0.1f, 0.8f, 0.9f}, 0u)).has_value());
    STRATUM_EXPECT_TRUE(save_stmat(
        blend_mat_path,
        make_emissive_material("ShieldBlend", {0.9f, 0.5f, 0.1f}, {0.8f, 0.3f, 0.05f}, 2u)).has_value());

    {
        SceneDocument doc{};
        doc.name = "PrewarmColdWarmScene";
        SceneCamera cam{};
        cam.pos = {0.0f, 1.5f, 5.0f};
        cam.look_at = {0.0f, 0.5f, 0.0f};
        cam.primary = true;
        doc.cameras.push_back(cam);

        SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = {-0.3f, -1.0f, -0.4f};
        sun.intensity = 3.0f;
        doc.lights.push_back(sun);

        SceneEntity e1{};
        e1.name = "OpaqueOrb";
        e1.mesh = "proc://sphere";
        e1.pos = {-1.0f, 0.5f, 0.0f};
        e1.scale = {1.0f, 1.0f, 1.0f};
        e1.material_graph_uri = "../materials/hero_opaque.stmat";
        doc.entities.push_back(e1);

        SceneEntity e2{};
        e2.name = "BlendOrb";
        e2.mesh = "proc://sphere";
        e2.pos = {1.0f, 0.5f, 0.0f};
        e2.scale = {0.9f, 0.9f, 0.9f};
        e2.material_graph_uri = "../materials/shield_blend.stmat";
        doc.entities.push_back(e2);

        STRATUM_EXPECT_TRUE(save_stscene(scene_path, doc).has_value());
    }

    auto run_boot = [&](bool& out_pc_warm,
                        rhi::PipelineHitchStats& out_hitch,
                        uint64_t& out_glslc_delta,
                        std::vector<uint8_t>& out_rgba) {
        rhi::global_shader_cache().clear(false);
        const uint64_t glslc_before = material_glslc_invocation_count();

        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.backend = rhi::RhiBackendKind::Vulkan;
        cfg.headless = true;
        cfg.width = 256u;
        cfg.height = 144u;
        cfg.nextgen = true;
        cfg.enable_pipeline_cache = true;
        cfg.pipeline_cache_dir = cache_dir;
        cfg.enable_async_pipeline_prewarm = true;
        cfg.wait_prewarm_on_scene_load = true;
        cfg.enable_validation = want_vvl;
        cfg.require_validation = want_vvl;
        cfg.enable_sync_validation = want_sync;
        cfg.scene_path = scene_path;

        auto ist = rt.init(cfg);
        if (!ist) {
            std::fprintf(stderr, "EngineRuntime::init failed: %s\n", ist.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(ist.has_value());
        if (!ist) return;

        STRATUM_EXPECT_TRUE(rt.prewarm_scene_pipelines(true, 10000u).has_value());
        for (int f = 0; f < 4; ++f) {
            auto sres = rt.step_frame(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(sres.has_value());
        }
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(rt.readback_rgba8(out_rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, 256u);
        STRATUM_EXPECT_EQ(rh, 144u);

        out_pc_warm = rt.renderer().pipeline_cache_stats().warm_loaded;
        out_hitch = rt.pipeline_hitch_stats();
        const auto vrep = rt.renderer().context().validation_report();
        STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
        STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);

        rt.shutdown();
        out_glslc_delta = material_glslc_invocation_count() - glslc_before;
    };

    // Boot 1: Cold cache
    bool cold_warm = true;
    rhi::PipelineHitchStats cold_hitch{};
    uint64_t cold_glslc = 0ULL;
    std::vector<uint8_t> cold_rgba;
    run_boot(cold_warm, cold_hitch, cold_glslc, cold_rgba);
    STRATUM_EXPECT_FALSE(cold_warm);
    STRATUM_EXPECT_TRUE(cold_hitch.cache_misses >= 3ULL); // 1 core STPC + 2 .stmat STPW
    STRATUM_EXPECT_EQ(cold_hitch.cache_hits, 0ULL);
    STRATUM_EXPECT_EQ(cold_hitch.sync_compile_stalls, 0ULL);
    STRATUM_EXPECT_TRUE(cold_hitch.promoted_pipelines >= 2ULL);

    // Boot 2: Warm cache (0 misses, 0 glslc invocations, 100% hit rate!)
    bool warm_flag = false;
    rhi::PipelineHitchStats warm_hitch{};
    uint64_t warm_glslc = 99ULL;
    std::vector<uint8_t> warm_rgba;
    run_boot(warm_flag, warm_hitch, warm_glslc, warm_rgba);
    STRATUM_EXPECT_TRUE(warm_flag);
    STRATUM_EXPECT_TRUE(warm_hitch.cache_hits >= 3ULL);
    STRATUM_EXPECT_EQ(warm_hitch.cache_misses, 0ULL);
    STRATUM_EXPECT_NEAR(warm_hitch.cache_hit_rate(), 1.0, 1e-6);
    STRATUM_EXPECT_EQ(warm_glslc, 0ULL);
    STRATUM_EXPECT_EQ(warm_hitch.sync_compile_stalls, 0ULL);
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(cold_rgba, warm_rgba) < 1.5);

    // Boot 3: Corrupt BOTH .stpc and .stpw on disk -> quarantine + clean rebuild + valid render!
    corrupt_files_with_extension(cache_dir, ".stpc");
    corrupt_files_with_extension(cache_dir / "prewarm", ".stpw");
    bool rec_warm = true;
    rhi::PipelineHitchStats rec_hitch{};
    uint64_t rec_glslc = 0ULL;
    std::vector<uint8_t> rec_rgba;
    run_boot(rec_warm, rec_hitch, rec_glslc, rec_rgba);
    STRATUM_EXPECT_FALSE(rec_warm);
    STRATUM_EXPECT_TRUE(rec_hitch.cache_invalidations >= 3ULL);
    STRATUM_EXPECT_TRUE(rec_hitch.cache_quarantined >= 3ULL);
    STRATUM_EXPECT_EQ(rec_hitch.sync_compile_stalls, 0ULL);
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(cold_rgba, rec_rgba) < 1.5);

    // Boot 4: Post-recovery warm cache is 100% healthy again!
    bool post_warm = false;
    rhi::PipelineHitchStats post_hitch{};
    uint64_t post_glslc = 99ULL;
    std::vector<uint8_t> post_rgba;
    run_boot(post_warm, post_hitch, post_glslc, post_rgba);
    STRATUM_EXPECT_TRUE(post_warm);
    STRATUM_EXPECT_TRUE(post_hitch.cache_hits >= 3ULL);
    STRATUM_EXPECT_EQ(post_hitch.cache_misses, 0ULL);
    STRATUM_EXPECT_EQ(post_hitch.cache_invalidations, 0ULL);
    STRATUM_EXPECT_EQ(post_glslc, 0ULL);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gpu_live_async_hotswap_fallback_to_compiled_and_deferred_pso_destroy) {
    const bool vvl_avail = ensure_vvl_layer_path();
    const bool want_vvl = vvl_avail || env_flag_on("STRATUM_REQUIRE_VK_VALIDATION");
    const bool want_sync = vvl_avail && env_flag_on("STRATUM_VK_SYNC_VALIDATION");

    NvmeTempDir tmp("hotswap");
    const fs::path cache_dir = tmp.path / "cache";

    render::Renderer renderer;
    render::RendererConfig rcfg{};
    rcfg.enable_nextgen_defaults();
    rcfg.backend = rhi::RhiBackendKind::Vulkan;
    rcfg.headless = true;
    rcfg.width = 256u;
    rcfg.height = 144u;
    rcfg.enable_pipeline_cache = true;
    rcfg.pipeline_cache_dir = cache_dir;
    rcfg.enable_async_pipeline_prewarm = true;
    rcfg.prewarm_worker_threads = 1u;
    rcfg.enable_validation = want_vvl;
    rcfg.require_validation = want_vvl;
    rcfg.enable_sync_validation = want_sync;
    STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

    assets::AssetRegistry assets;
    auto sphere_id = assets.load_mesh("proc://sphere");
    STRATUM_EXPECT_TRUE(sphere_id.has_value());

    ecs::World world;
    // Camera facing origin
    {
        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 0.0f, 3.2f};
        tf.dirty = true;
        world.add_component(cam, tf);
        ecs::CameraComponent cc{};
        cc.primary = true;
        cc.fov_y_deg = 50.0f;
        world.add_component(cam, cc);
    }
    // Sun light
    {
        ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.2f, -0.7f, -0.7f};
        dl.color = {1.0f, 1.0f, 1.0f};
        dl.intensity = 2.5f;
        world.add_component(sun, dl);
    }
    // Hero sphere centered in frame with dark red baked PBR base_color
    ecs::Entity hero = world.create_entity();
    {
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 0.0f, 0.0f};
        tf.scale = {1.25f, 1.25f, 1.25f};
        tf.dirty = true;
        world.add_component(hero, tf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = *sphere_id;
        mr.visible = true;
        world.add_component(hero, mr);
        ecs::MaterialComponent mc{};
        mc.base_color = {0.75f, 0.15f, 0.15f, 1.0f};
        mc.roughness = 0.45f;
        mc.metallic = 0.05f;
        world.add_component(hero, mc);
    }
    ecs::propagate_transforms(world);

    // 1. Render 3 warm baseline frames
    for (int f = 0; f < 3; ++f) {
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
    }

    // 2. Prepare Custom Shader v1 (vivid bright cyan emissive) and Custom Shader v2 (vivid bright gold emissive)
    MaterialCompileOptions copts{};
    copts.bindless_textures = renderer.bindless_textures_active();
    copts.nextgen_outputs = true;

    auto comp_v1 = compile_material_graph(
        make_emissive_material("LiveCyan", {0.05f, 0.2f, 0.2f}, {0.0f, 4.0f, 4.5f}, 0u), copts);
    auto comp_v2 = compile_material_graph(
        make_emissive_material("LiveGold", {0.2f, 0.15f, 0.02f}, {4.5f, 2.8f, 0.0f}, 0u), copts);
    STRATUM_EXPECT_TRUE(comp_v1.has_value());
    STRATUM_EXPECT_TRUE(comp_v2.has_value());

    constexpr uint64_t kLiveMatId = 0xCAFEBABE11223344ULL;

    // 3. Register Shader v1 as a LAZY material source with a bounded worker gate so we
    //    deterministically verify non-blocking render on PBR fallback PSO during compilation!
    //    Use wider gate & threshold on CPU software Vulkan (Lavapipe + ASan/UBSan + VVL in CI).
    const bool is_sw_vk = (renderer.context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    const int worker_gate_ms = is_sw_vk ? 600 : 400;
    const double max_nonblocking_frame_ms = is_sw_vk ? 250.0 : 50.0;

    std::atomic<bool> release_v1_compile{false};
    std::atomic<bool> v1_worker_entered{false};
    {
        render::CustomMaterialSourceDesc src1{};
        src1.material_id = kLiveMatId;
        src1.material_graph_hash = comp_v1->graph_hash;
        src1.content_hash = fnv1a_64(comp_v1->glsl_fragment_source);
        src1.alpha_blend = false;
        src1.debug_name = "live_cyan_v1.frag";
        std::string glsl_v1 = comp_v1->glsl_fragment_source;
        const fs::path sc_dir = cache_dir / "shaders";
        src1.spv_compiler_fn = [glsl_v1_cap = std::move(glsl_v1), sc_dir, worker_gate_ms, &release_v1_compile, &v1_worker_entered](
                                   const std::atomic<bool>& cancelled) -> Result<std::vector<uint32_t>> {
            v1_worker_entered.store(true, std::memory_order_release);
            // Bounded gate (safety timeout so test can never hang!)
            for (int iter = 0; iter < worker_gate_ms && !release_v1_compile.load(std::memory_order_acquire) &&
                               !cancelled.load(std::memory_order_acquire);
                 ++iter) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (cancelled.load(std::memory_order_acquire)) {
                return std::unexpected(make_error(ErrorCode::Internal, "cancelled"));
            }
            rhi::ShaderCache sc(rhi::ShaderCacheConfig{sc_dir, 64u, 16ULL * 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL, true});
            return compile_material_glsl_to_spv(glsl_v1_cap, "live_cyan_v1.frag", &sc);
        };
        STRATUM_EXPECT_TRUE(renderer.register_custom_material_source(std::move(src1)).has_value());
    }

    // Bind kLiveMatId onto the live hero entity mid-gameplay -> next render_world() encounters it!
    world.get<ecs::MaterialComponent>(hero)->custom_material_id = kLiveMatId;

    // Render Frame A while background compile is still gated: MUST NOT BLOCK and MUST render PBR fallback!
    const auto frame_a_t0 = std::chrono::steady_clock::now();
    auto frame_a_res = renderer.render_world(world, assets);
    const auto frame_a_t1 = std::chrono::steady_clock::now();
    const double frame_a_ms = std::chrono::duration<double, std::milli>(frame_a_t1 - frame_a_t0).count();
    STRATUM_EXPECT_TRUE(frame_a_res.has_value());
    STRATUM_EXPECT_TRUE(frame_a_ms < max_nonblocking_frame_ms); // non-blocking (gate is 400ms HW / 600ms Lavapipe!)
    STRATUM_EXPECT_TRUE(renderer.is_custom_material_compiling(kLiveMatId));
    STRATUM_EXPECT_TRUE(renderer.is_custom_material_pbr_fallback(kLiveMatId));

    const rhi::PipelineHitchStats mid_stats = renderer.pipeline_hitch_stats();
    STRATUM_EXPECT_TRUE(mid_stats.fallback_draws_while_compiling >= 1ULL);
    STRATUM_EXPECT_EQ(mid_stats.sync_compile_stalls, 0ULL);

    // Readback Frame A pixels: sphere MUST be visible red PBR fallback (not black, not dropped!)
    std::vector<uint8_t> rgba_fallback;
    uint32_t rw = 0u, rh = 0u;
    STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba_fallback, rw, rh).has_value());
    const Float3 fb_rgb = sample_center_rgb(rgba_fallback, rw, rh);
    STRATUM_EXPECT_TRUE(fb_rgb.x > 30.0f);       // Visible red PBR sphere!
    STRATUM_EXPECT_TRUE(fb_rgb.x > fb_rgb.z + 15.0f); // Red dominates blue on PBR fallback

    // Wait briefly until worker enters callback, then release gate & render frames until v1 promotes!
    for (int i = 0; i < 200 && !v1_worker_entered.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    release_v1_compile.store(true, std::memory_order_release);

    bool v1_promoted = false;
    for (int iter = 0; iter < 500; ++iter) {
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        if (!renderer.is_custom_material_compiling(kLiveMatId) &&
            !renderer.is_custom_material_pbr_fallback(kLiveMatId)) {
            v1_promoted = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    STRATUM_EXPECT_TRUE(v1_promoted);

    // Render 1 more frame with promoted v1 and verify pixel swap to vivid CYAN!
    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
    std::vector<uint8_t> rgba_v1;
    STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba_v1, rw, rh).has_value());
    const Float3 v1_rgb = sample_center_rgb(rgba_v1, rw, rh);
    STRATUM_EXPECT_TRUE(v1_rgb.z > v1_rgb.x + 40.0f); // Cyan (high G/B, low R)!
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(rgba_fallback, rgba_v1) > 12.0);

    // 4. Hot-swap kLiveMatId IN-PLACE to Shader v2 (vivid GOLD) -> verify atomic promotion +
    //    deferred PSO destruction of v1 after kMaxFramesInFlight frames with 0 VVL/SyncVal hazards!
    {
        render::CustomMaterialSourceDesc src2{};
        src2.material_id = kLiveMatId;
        src2.material_graph_hash = comp_v2->graph_hash;
        src2.content_hash = fnv1a_64(comp_v2->glsl_fragment_source);
        src2.alpha_blend = false;
        src2.debug_name = "live_gold_v2.frag";
        std::string glsl_v2 = comp_v2->glsl_fragment_source;
        const fs::path sc_dir = cache_dir / "shaders";
        src2.spv_compiler_fn = [glsl_v2_cap = std::move(glsl_v2), sc_dir](
                                   const std::atomic<bool>& cancelled) -> Result<std::vector<uint32_t>> {
            if (cancelled.load(std::memory_order_acquire)) {
                return std::unexpected(make_error(ErrorCode::Internal, "cancelled"));
            }
            rhi::ShaderCache sc(rhi::ShaderCacheConfig{sc_dir, 64u, 16ULL * 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL, true});
            return compile_material_glsl_to_spv(glsl_v2_cap, "live_gold_v2.frag", &sc);
        };
        auto sub2 = renderer.submit_custom_material_async(std::move(src2), rhi::PrewarmPriority::High);
        STRATUM_EXPECT_TRUE(sub2.has_value());
    }

    bool v2_promoted = false;
    for (int iter = 0; iter < 500; ++iter) {
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        if (!renderer.is_custom_material_compiling(kLiveMatId) &&
            renderer.pipeline_hitch_stats().promoted_pipelines >= 2ULL) {
            v2_promoted = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    STRATUM_EXPECT_TRUE(v2_promoted);

    // Render kMaxFramesInFlight + 2 frames so v1's deferred VkPipeline is retired cleanly!
    for (uint32_t f = 0u; f < render::Renderer::kMaxFramesInFlight + 2u; ++f) {
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
    }

    std::vector<uint8_t> rgba_v2;
    STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba_v2, rw, rh).has_value());
    const Float3 v2_rgb = sample_center_rgb(rgba_v2, rw, rh);
    STRATUM_EXPECT_TRUE(v2_rgb.x > v2_rgb.z + 40.0f); // Gold (high R/G, low B)!
    STRATUM_EXPECT_TRUE(mean_abs_pixel_diff(rgba_v1, rgba_v2) > 15.0);

    // 5. Verify FrameDebugCapture exposes live hitch & prewarm stats cleanly
    renderer.request_frame_debug_capture();
    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
    core::FrameDebugCapture fcap{};
    STRATUM_EXPECT_TRUE(renderer.finalize_frame_debug_capture(fcap, &assets).has_value());
    STRATUM_EXPECT_TRUE(fcap.pipeline_hitch.promoted_pipelines >= 2ULL);
    STRATUM_EXPECT_TRUE(fcap.pipeline_hitch.deferred_pipelines_destroyed >= 1ULL);
    STRATUM_EXPECT_TRUE(fcap.pipeline_hitch.fallback_draws_while_compiling >= 1ULL);
    STRATUM_EXPECT_EQ(fcap.pipeline_hitch.sync_compile_stalls, 0ULL);

    const std::string fcap_json = core::frame_debug_capture_to_json(fcap);
    auto parsed_fcap = parse_json(fcap_json);
    STRATUM_EXPECT_TRUE(parsed_fcap.has_value() && parsed_fcap->find("pipeline_hitch") != nullptr);

    const auto vrep = renderer.context().validation_report();
    std::printf(
        "[PipelinePrewarmGPU] async_swap_frame_ms=%.3f fallback_draws=%llu promoted=%llu deferred_destroyed=%llu "
        "max_main_compile_ms=%.3f bg_compile_ms=%.2f stalls=%llu vvl_err=%llu sync_err=%llu\n",
        frame_a_ms,
        static_cast<unsigned long long>(fcap.pipeline_hitch.fallback_draws_while_compiling),
        static_cast<unsigned long long>(fcap.pipeline_hitch.promoted_pipelines),
        static_cast<unsigned long long>(fcap.pipeline_hitch.deferred_pipelines_destroyed),
        fcap.pipeline_hitch.max_main_thread_compile_ms,
        fcap.pipeline_hitch.total_bg_compile_ms,
        static_cast<unsigned long long>(fcap.pipeline_hitch.sync_compile_stalls),
        static_cast<unsigned long long>(vrep.error_count),
        static_cast<unsigned long long>(vrep.sync_error_count));
    STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
    STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);

    renderer.shutdown();
    assets.clear();
    world.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

#if defined(STRATUM_CLI_PATH) && defined(STRATUM_AETHER_CITADEL_PATH)
STRATUM_TEST(gpu_cli_prewarm_cache_and_aether_citadel_cold_warm_check) {
    (void)ensure_vvl_layer_path();
    NvmeTempDir tmp("aether_prewarm");
    const fs::path cli_exe(STRATUM_CLI_PATH);
    const fs::path aether_exe(STRATUM_AETHER_CITADEL_PATH);
    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path level1_scene = src_dir / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    if (!fs::is_regular_file(cli_exe) || !fs::is_regular_file(aether_exe) || !fs::is_regular_file(level1_scene)) {
        return;
    }

    const char* vk_dev_env = std::getenv("STRATUM_VK_DEVICE");
    const std::string gpu_arg = (vk_dev_env && vk_dev_env[0] != '\0') ? std::string(vk_dev_env) : std::string();

    // 1. CLI `stratum prewarm-cache --scene level1_courtyard.stscene --verify-warm --strict --json`
    {
        const fs::path cli_cache = tmp.path / "cli_cache";
        std::vector<std::string> args = {
            "prewarm-cache",
            "--scene", level1_scene.string(),
            "--cache-dir", cli_cache.string(),
            "--verify-warm",
            "--strict",
            "--json"
        };
#if defined(STRATUM_AETHER_PLUGIN_PATH)
        if (fs::is_regular_file(fs::path(STRATUM_AETHER_PLUGIN_PATH))) {
            args.push_back("--plugin");
            args.push_back(STRATUM_AETHER_PLUGIN_PATH);
        }
#endif
        if (!gpu_arg.empty()) {
            args.push_back("--gpu");
            args.push_back(gpu_arg);
        }
        if (env_flag_on("STRATUM_VK_SYNC_VALIDATION")) {
            args.push_back("--sync-validation");
        }

        std::string out;
        auto rc = core::os_run_process(cli_exe, args, &out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "stratum prewarm-cache Aether Citadel failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        std::string_view jsv(out);
        if (const size_t pos = jsv.find('{'); pos != std::string_view::npos) {
            jsv = jsv.substr(pos);
        }
        auto pj = parse_json(jsv);
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj && pj->is_object()) {
            STRATUM_EXPECT_TRUE(pj->find("passed") && pj->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(pj->find("warm_verified") && pj->find("warm_verified")->bool_val);
            STRATUM_EXPECT_TRUE(static_cast<uint64_t>(pj->find("materials_discovered")->number_val) >= 1ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(pj->find("live_bytes")->number_val), 0ULL);
            const auto* p2 = pj->find("pass2");
            STRATUM_EXPECT_TRUE(p2 && p2->is_object());
            if (p2 && p2->is_object()) {
                STRATUM_EXPECT_TRUE(p2->find("pipeline_cache_warm") && p2->find("pipeline_cache_warm")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(p2->find("glslc_invocations")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(p2->find("vk_validation_errors")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(p2->find("vk_sync_errors")->number_val), 0ULL);
            }
        }
    }

    // 2. Real-game Aether Citadel cold boot -> warm boot with hitch telemetry & 0 stalls!
    {
        const fs::path game_cache = tmp.path / "aether_game_cache";
        const fs::path rep_cold = tmp.path / "aether_cold.json";
        const fs::path rep_warm = tmp.path / "aether_warm.json";

        auto run_aether = [&](const fs::path& report_path) -> std::optional<JsonValue> {
            std::vector<std::string> args = {
                "--headless",
                "--width", "320",
                "--height", "180",
                "--sim-ticks", "160",
                "--nextgen",
                "--cache-dir", game_cache.string(),
                "--verify-completion",
                "--json-report", report_path.string()
            };
            if (!gpu_arg.empty()) {
                args.push_back("--gpu");
                args.push_back(gpu_arg);
            }
            std::string out;
            auto rc = core::os_run_process(aether_exe, args, &out);
            if (!rc.has_value() || *rc != 0) {
                std::fprintf(stderr, "Aether Citadel prewarm run failed (rc=%d):\n%s\n",
                             rc.has_value() ? *rc : -1, out.c_str());
            }
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto parsed = parse_json(read_text_file(report_path));
            STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
            return parsed ? std::optional<JsonValue>(std::move(*parsed)) : std::nullopt;
        };

        auto cold_j = run_aether(rep_cold);
        if (cold_j) {
            STRATUM_EXPECT_TRUE(cold_j->find("victory") && cold_j->find("victory")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(cold_j->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(cold_j->find("vk_validation_errors")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(cold_j->find("vk_sync_errors")->number_val), 0ULL);
            const auto* ph = cold_j->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            if (ph && ph->is_object()) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("sync_compile_stalls")->number_val), 0ULL);
            }
        }

        auto warm_j = run_aether(rep_warm);
        if (warm_j) {
            STRATUM_EXPECT_TRUE(warm_j->find("victory") && warm_j->find("victory")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(warm_j->find("live_bytes")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(warm_j->find("vk_validation_errors")->number_val), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(warm_j->find("vk_sync_errors")->number_val), 0ULL);
            const auto* ph = warm_j->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            if (ph && ph->is_object()) {
                STRATUM_EXPECT_TRUE(ph->find("pipeline_cache_warm") && ph->find("pipeline_cache_warm")->bool_val);
                STRATUM_EXPECT_TRUE(static_cast<uint64_t>(ph->find("cache_hits")->number_val) >= 2ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("cache_misses")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("sync_compile_stalls")->number_val), 0ULL);
                STRATUM_EXPECT_NEAR(ph->find("cache_hit_rate")->number_val, 1.0, 1e-6);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}
#endif

int main() {
    return stratum::test::run_all_tests();
}
