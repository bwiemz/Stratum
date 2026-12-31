#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/render_graph.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"
#include "../support/vulkan_validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path dir;

    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const std::filesystem::path base(STRATUM_BINARY_DIR);
#else
        const std::filesystem::path base = std::filesystem::current_path(ec);
#endif
        dir = base / ("tmp_frame_dbg_gpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::filesystem::path source_root() {
#if defined(STRATUM_SOURCE_DIR)
    return std::filesystem::path(STRATUM_SOURCE_DIR);
#else
    return std::filesystem::current_path();
#endif
}

std::filesystem::path find_cli_binary() {
#if defined(STRATUM_CLI_PATH)
    const std::filesystem::path p(STRATUM_CLI_PATH);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
        return p;
    }
#endif
    return {};
}

std::vector<std::filesystem::path> find_aether_plugins() {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
#if defined(STRATUM_AETHER_PLUGIN_PATH)
    const std::filesystem::path p(STRATUM_AETHER_PLUGIN_PATH);
    if (std::filesystem::is_regular_file(p, ec)) {
        out.push_back(p);
        return out;
    }
#endif
#if defined(STRATUM_BINARY_DIR)
    const std::string ext(core::os_shared_library_extension());
    const std::filesystem::path base =
        std::filesystem::path(STRATUM_BINARY_DIR) / "samples" / "aether_citadel";
    for (const std::filesystem::path& dir : {base / "plugins", base}) {
        for (const char* name : {"libaether_game_plugin", "aether_game_plugin"}) {
            const std::filesystem::path cand = dir / (std::string(name) + ext);
            if (std::filesystem::is_regular_file(cand, ec)) {
                out.push_back(cand);
                return out;
            }
        }
    }
#endif
    return out;
}

std::vector<std::filesystem::path> find_solaris_plugins() {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
#if defined(STRATUM_SOLARIS_PLUGIN_PATH)
    const std::filesystem::path p(STRATUM_SOLARIS_PLUGIN_PATH);
    if (std::filesystem::is_regular_file(p, ec)) {
        out.push_back(p);
    }
#endif
    return out;
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void verify_png_non_blank(const std::filesystem::path& png_path) {
    STRATUM_EXPECT_TRUE(std::filesystem::exists(png_path));
    auto loaded = assets::load_png(png_path);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    if (!loaded) return;
    STRATUM_EXPECT_TRUE(loaded->width >= 16u && loaded->height >= 16u);
    STRATUM_EXPECT_EQ(loaded->rgba8.size(), static_cast<size_t>(loaded->width) * loaded->height * 4u);

    uint64_t sum_rgb = 0ULL;
    uint32_t distinct_luma = 0u;
    bool seen_luma[256]{};
    for (size_t i = 0u; i + 3u < loaded->rgba8.size(); i += 4u) {
        const uint8_t r = loaded->rgba8[i + 0u];
        const uint8_t g = loaded->rgba8[i + 1u];
        const uint8_t b = loaded->rgba8[i + 2u];
        sum_rgb += static_cast<uint64_t>(r) + g + b;
        const uint8_t luma = static_cast<uint8_t>((static_cast<uint32_t>(r) * 77u +
                                                   static_cast<uint32_t>(g) * 150u +
                                                   static_cast<uint32_t>(b) * 29u) >> 8u);
        if (!seen_luma[luma]) {
            seen_luma[luma] = true;
            ++distinct_luma;
        }
    }
    STRATUM_EXPECT_TRUE(sum_rgb > 0ULL);
    STRATUM_EXPECT_TRUE(distinct_luma >= 4u);
}

} // namespace

// A resource read by two stages in a row needs a barrier for each, and the next writer has to wait for both.
STRATUM_TEST(render_graph_synchronizes_every_reader_stage) {
    render::RenderGraph rg;
    const auto color = rg.create_image(render::RGImageDesc{
        .name = "Color", .width = 64u, .height = 64u, .format = VK_FORMAT_R16G16B16A16_SFLOAT
    });
    const auto args = rg.create_buffer(render::RGBufferDesc{.name = "Args", .size = 256u});
    const auto ldr = rg.create_image(render::RGImageDesc{
        .name = "Ldr", .width = 64u, .height = 64u, .format = VK_FORMAT_R8G8B8A8_UNORM
    });
    const auto out_img = rg.create_image(render::RGImageDesc{
        .name = "Out", .width = 64u, .height = 64u, .format = VK_FORMAT_R8G8B8A8_UNORM
    });
    rg.mark_output(color);
    rg.mark_output(ldr);
    rg.mark_output(out_img);

    rg.add_compute_pass("Write", [&](render::RGPassBuilder& b) {
        b.write(color, render::RGUsage::StorageWrite);
        b.write(args, render::RGUsage::StorageWrite);
    }, nullptr);
    rg.add_graphics_pass("FragmentRead", [&](render::RGPassBuilder& b) {
        b.read(color, render::RGUsage::ShaderRead);
        b.read(args, render::RGUsage::StorageRead);
        b.read(args, render::RGUsage::IndirectRead);
        b.write(ldr, render::RGUsage::ColorAttachment);
    }, nullptr);
    rg.add_compute_pass("ComputeRead", [&](render::RGPassBuilder& b) {
        b.read(color, render::RGUsage::ShaderRead);
        b.read(args, render::RGUsage::StorageRead);
        b.write(out_img, render::RGUsage::StorageWrite);
    }, nullptr);
    rg.add_compute_pass("Rewrite", [&](render::RGPassBuilder& b) {
        b.write(color, render::RGUsage::StorageWrite);
    }, nullptr);

    STRATUM_EXPECT_TRUE(rg.compile(nullptr).has_value());
    core::FrameDebugCapture cap{};
    rg.inspect_capture(cap, true, true);
    STRATUM_EXPECT_EQ(cap.passes.size(), 4u);

    const auto find = [&](std::string_view pass, std::string_view resource) {
        std::vector<core::FrameDebugBarrier> found;
        for (const auto& p : cap.passes) {
            if (p.name != pass) continue;
            for (const auto& b : p.barriers) {
                if (b.resource_name == resource) found.push_back(b);
            }
        }
        return found;
    };
    const auto has = [](const std::string& text, std::string_view part) {
        return text.find(part) != std::string::npos;
    };

    // Two uses in one pass share one barrier that covers both stages.
    const auto args_first = find("FragmentRead", "Args");
    STRATUM_EXPECT_EQ(args_first.size(), 1u);
    if (args_first.size() == 1u) {
        STRATUM_EXPECT_TRUE(has(args_first[0].dst_stage, "DRAW_INDIRECT"));
        STRATUM_EXPECT_TRUE(has(args_first[0].dst_stage, "FRAGMENT_SHADER"));
    }
    for (const char* resource : {"Color", "Args"}) {
        const auto second = find("ComputeRead", resource);
        STRATUM_EXPECT_EQ(second.size(), 1u);
        if (second.size() == 1u) {
            STRATUM_EXPECT_TRUE(has(second[0].src_stage, "FRAGMENT_SHADER"));
            STRATUM_EXPECT_TRUE(has(second[0].dst_stage, "COMPUTE_SHADER"));
        }
    }
    const auto rewrite = find("Rewrite", "Color");
    STRATUM_EXPECT_EQ(rewrite.size(), 1u);
    if (rewrite.size() == 1u) {
        STRATUM_EXPECT_TRUE(has(rewrite[0].src_stage, "FRAGMENT_SHADER"));
        STRATUM_EXPECT_TRUE(has(rewrite[0].src_stage, "COMPUTE_SHADER"));
    }
}

STRATUM_TEST(virtual_render_graph_dag_barriers_and_aliasing_capture) {
    render::RenderGraph rg;
    const auto shadow = rg.create_image(render::RGImageDesc{
        .name = "ShadowMap", .width = 1024u, .height = 1024u,
        .format = VK_FORMAT_D32_SFLOAT,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .aspect = VK_IMAGE_ASPECT_DEPTH_BIT
    });
    const auto hdr = rg.create_image(render::RGImageDesc{
        .name = "HdrColor", .width = 640u, .height = 360u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
    });
    const auto bloom = rg.create_image(render::RGImageDesc{
        .name = "BloomTemp", .width = 640u, .height = 360u,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
    });
    const auto ldr = rg.create_image(render::RGImageDesc{
        .name = "LdrOut", .width = 640u, .height = 360u,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
    });
    const auto unused_img = rg.create_image(render::RGImageDesc{
        .name = "UnusedScratch", .width = 512u, .height = 512u,
        .format = VK_FORMAT_R8G8B8A8_UNORM
    });
    rg.mark_output(ldr);

    rg.add_graphics_pass("Shadow", [&](render::RGPassBuilder& b) {
        b.write(shadow, render::RGUsage::DepthAttachment);
    }, nullptr);

    rg.add_compute_pass("DeadCulledPass", [&](render::RGPassBuilder& b) {
        b.write(unused_img, render::RGUsage::StorageWrite);
    }, nullptr);

    rg.add_graphics_pass("PBR", [&](render::RGPassBuilder& b) {
        b.read(shadow, render::RGUsage::ShaderRead);
        b.write(hdr, render::RGUsage::ColorAttachment);
    }, nullptr);

    rg.add_compute_pass("Bloom", [&](render::RGPassBuilder& b) {
        b.read(hdr, render::RGUsage::ShaderRead);
        b.write(bloom, render::RGUsage::StorageWrite);
    }, nullptr);

    rg.add_compute_pass("Tonemap", [&](render::RGPassBuilder& b) {
        b.read(bloom, render::RGUsage::ShaderRead);
        b.write(ldr, render::RGUsage::StorageWrite);
    }, nullptr);

    STRATUM_EXPECT_TRUE(rg.compile(nullptr).has_value());
    STRATUM_EXPECT_EQ(rg.compiled_pass_count(), 4u);
    STRATUM_EXPECT_EQ(rg.culled_pass_count(), 1u);

    core::FrameDebugCapture cap{};
    rg.inspect_capture(cap, true, true);

    STRATUM_EXPECT_EQ(cap.passes.size(), 5u);
    STRATUM_EXPECT_EQ(cap.passes[0].name, std::string("Shadow"));
    STRATUM_EXPECT_EQ(cap.passes[1].name, std::string("PBR"));
    STRATUM_EXPECT_EQ(cap.passes[2].name, std::string("Bloom"));
    STRATUM_EXPECT_EQ(cap.passes[3].name, std::string("Tonemap"));
    STRATUM_EXPECT_EQ(cap.passes[4].name, std::string("DeadCulledPass"));
    STRATUM_EXPECT_TRUE(cap.passes[4].culled);

    // Verify dependencies & simulated Sync2 barriers
    STRATUM_EXPECT_TRUE(cap.passes[1].depends_on.size() == 1u && cap.passes[1].depends_on[0] == 0u);
    STRATUM_EXPECT_TRUE(cap.passes[2].depends_on.size() == 1u && cap.passes[2].depends_on[0] == 1u);
    STRATUM_EXPECT_TRUE(cap.passes[3].depends_on.size() == 1u && cap.passes[3].depends_on[0] == 2u);
    STRATUM_EXPECT_TRUE(cap.passes[1].barriers.size() >= 2u);
    bool saw_shadow_transition = false;
    for (const auto& b : cap.passes[1].barriers) {
        if (b.resource_name == "ShadowMap" &&
            b.src_layout == "DEPTH_ATTACHMENT" &&
            b.dst_layout == "SHADER_READ_ONLY") {
            saw_shadow_transition = true;
        }
    }
    STRATUM_EXPECT_TRUE(saw_shadow_transition);
    // Transient aliasing must save memory because ShadowMap [0..1] and BloomTemp [2..3] do not overlap!
    STRATUM_EXPECT_TRUE(cap.alias_savings_bytes > 0ULL);
    STRATUM_EXPECT_EQ(cap.resources.size(), 5u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(live_vulkan_frame_capture_and_memory_diff_all_gpus) {
    TempDirGuard tmp("live_vk");
    const bool has_vvl = test::ensure_validation_layer(true);
    const bool require_vvl = has_vvl || (std::getenv("STRATUM_REQUIRE_VK_VALIDATION") != nullptr);

    auto dev_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(dev_res.has_value() && !dev_res->empty());
    if (!dev_res || dev_res->empty()) return;

    const std::filesystem::path aether_scene =
        source_root() / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    const std::filesystem::path solaris_scene =
        source_root() / "samples" / "solaris_vanguard" / "scenes" / "orbital_bastion.stscene";
    STRATUM_EXPECT_TRUE(std::filesystem::exists(aether_scene));
    STRATUM_EXPECT_TRUE(std::filesystem::exists(solaris_scene));

    const auto aether_plugins = find_aether_plugins();
    const auto solaris_plugins = find_solaris_plugins();

    struct SceneCase {
        const char* tag;
        std::filesystem::path path;
        std::vector<std::filesystem::path> plugins;
        bool nextgen;
    };
    const SceneCase cases[] = {
        {"aether_std", aether_scene, aether_plugins, false},
        {"aether_nextgen", aether_scene, aether_plugins, true},
        {"solaris_std", solaris_scene, solaris_plugins, false},
        {"solaris_nextgen", solaris_scene, solaris_plugins, true},
    };

    for (const rhi::VulkanDeviceSummary& dev : *dev_res) {
        std::printf("[FrameDbgGPU] Testing GPU%u: %s (vvl=%s)\n",
                    dev.index, dev.device_name.c_str(), has_vvl ? "ON+SyncVal" : "OFF");

        for (const SceneCase& sc : cases) {
            runtime::EngineRuntime rt;
            runtime::RuntimeConfig cfg{};
            cfg.backend = rhi::RhiBackendKind::Vulkan;
            cfg.headless = true;
            cfg.enable_renderer = true;
            cfg.width = 480u;
            cfg.height = 270u;
            cfg.nextgen = sc.nextgen;
            cfg.device_selection.gpu_index = static_cast<int32_t>(dev.index);
            cfg.enable_validation = require_vvl;
            cfg.require_validation = require_vvl;
            cfg.enable_sync_validation = has_vvl;
            cfg.enable_audio = false;
            cfg.headless_audio = true;
            cfg.scene_path = sc.path;
            cfg.plugin_paths = sc.plugins;

            auto ist = rt.init(cfg);
            if (!ist) {
                std::fprintf(stderr, "[FrameDbgGPU] init failed on GPU%u %s: %s\n",
                             dev.index, sc.tag, ist.error().message.c_str());
            }
            STRATUM_EXPECT_TRUE(ist.has_value());
            if (!ist) continue;

            // Warmup 2 frames with zero overhead (profiler disabled, capture unarmed)
            STRATUM_EXPECT_FALSE(core::Profiler::is_enabled());
            STRATUM_EXPECT_FALSE(rt.renderer().is_frame_debug_capture_armed());
            for (int f = 0; f < 2; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            }

            // Capture integrated frame debug report + pass preview PNGs
            const std::filesystem::path prev_dir =
                tmp.dir / (std::string("gpu") + std::to_string(dev.index) + "_" + sc.tag);
            core::FrameDebugCaptureOptions opts{};
            opts.capture_pass_previews = true;
            opts.pass_preview_dir = prev_dir;
            opts.preview_max_dim = 320u;
            opts.include_cpu_flame_graph = true;
            opts.include_memory_snapshot = true;

            auto cap_res = rt.capture_frame_debug(opts, 1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(cap_res.has_value());
            if (cap_res) {
                STRATUM_EXPECT_EQ(cap_res->backend, std::string("vulkan"));
                STRATUM_EXPECT_FALSE(cap_res->gpu_name.empty());
                STRATUM_EXPECT_TRUE(cap_res->passes.size() >= 4u);
                STRATUM_EXPECT_TRUE(cap_res->resources.size() >= 4u);
                STRATUM_EXPECT_TRUE(cap_res->total_barrier_batches >= 2u);
                STRATUM_EXPECT_TRUE(cap_res->total_draw_calls >= 1u);
                STRATUM_EXPECT_TRUE(cap_res->total_triangles >= 12u);
                STRATUM_EXPECT_TRUE(cap_res->total_pipeline_binds >= 2u);
                STRATUM_EXPECT_FALSE(cap_res->cpu_flame_roots.empty());

                // Verify explicit Sync2 barriers and PBR/Shadow/Tonemap passes exist
                size_t total_barriers = 0u;
                size_t preview_count = 0u;
                bool saw_pbr = false;
                bool saw_tonemap = false;
                bool saw_ssao = false;
                bool saw_ssr = false;
                bool saw_taa = false;
                double nextgen_fx_gpu_ms = 0.0;
                double sum_gpu_ms = 0.0;
                for (const auto& p : cap_res->passes) {
                    if (p.culled) continue;
                    total_barriers += p.barriers.size();
                    sum_gpu_ms += p.gpu_ms;
                    if (p.name == "PBR") saw_pbr = true;
                    if (p.name == "Tonemap") saw_tonemap = true;
                    if (p.name == "SSAO") { saw_ssao = true; nextgen_fx_gpu_ms += p.gpu_ms; }
                    if (p.name == "SSR")  { saw_ssr = true;  nextgen_fx_gpu_ms += p.gpu_ms; }
                    if (p.name == "TAA")  { saw_taa = true;  nextgen_fx_gpu_ms += p.gpu_ms; }
                    if (!p.preview_png_path.empty()) {
                        verify_png_non_blank(p.preview_png_path);
                        ++preview_count;
                    }
                }
                STRATUM_EXPECT_TRUE(saw_pbr);
                STRATUM_EXPECT_TRUE(saw_tonemap);
                STRATUM_EXPECT_TRUE(total_barriers >= 3u);
                STRATUM_EXPECT_TRUE(preview_count >= 2u);
                if (sc.nextgen) {
                    STRATUM_EXPECT_TRUE(saw_ssao);
                    STRATUM_EXPECT_TRUE(saw_ssr);
                    STRATUM_EXPECT_TRUE(saw_taa);
                    if (rt.renderer().context().has_timestamps()) {
                        STRATUM_EXPECT_TRUE(nextgen_fx_gpu_ms > 0.0);
                    }
                }
                if (rt.renderer().context().has_timestamps()) {
                    STRATUM_EXPECT_TRUE(cap_res->gpu_frame_ms >= 0.0 && sum_gpu_ms >= 0.0);
                }

                // Depth preview PNG must also be written and non-blank
                verify_png_non_blank(prev_dir / "attachment_Depth.png");

                // GPU memory snapshot must report real slabs, categories, and VRAM bytes
                STRATUM_EXPECT_TRUE(cap_res->memory.gpu_available);
                STRATUM_EXPECT_TRUE(cap_res->memory.gpu_tracked_used_bytes > 0ULL);
                STRATUM_EXPECT_FALSE(cap_res->memory.gpu_slabs.empty());
                STRATUM_EXPECT_FALSE(cap_res->memory.gpu_categories.empty());
                STRATUM_EXPECT_TRUE(cap_res->memory.process.rss_bytes > 0ULL);
            }

            // On Next-Gen Solaris, verify explicit attachment-name preview_passes = {"Depth", "NormalRoughness"}
            if (std::string_view(sc.tag) == "solaris_nextgen") {
                const std::filesystem::path att_dir =
                    tmp.dir / ("gpu" + std::to_string(dev.index) + "_solaris_att_previews");
                core::FrameDebugCaptureOptions att_opts{};
                att_opts.capture_pass_previews = true;
                att_opts.pass_preview_dir = att_dir;
                att_opts.preview_passes = {"Depth", "NormalRoughness"};
                att_opts.preview_max_dim = 256u;
                att_opts.include_cpu_flame_graph = false;
                att_opts.include_memory_snapshot = false;

                auto att_cap = rt.capture_frame_debug(att_opts, 1.0f / 60.0f);
                STRATUM_EXPECT_TRUE(att_cap.has_value());
                verify_png_non_blank(att_dir / "attachment_Depth.png");
                verify_png_non_blank(att_dir / "attachment_NormalRoughness.png");
            }

            // Step another frame AFTER preview readback to prove zero SyncVal layout desync!
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

            // Test GPU VRAM slab + CPU MemoryTracker churn delta diff on first scene per GPU
            if (std::string_view(sc.tag) == "aether_std") {
                const core::MemoryDebugSnapshot snap_a = rt.capture_memory_snapshot("before_churn");

                void* cpu_churn = tracked_alloc(16384u, 64u, MemoryTag::Temp);
                auto gpu_buf_res = rt.renderer().context().create_buffer(
                    65536ULL,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                    core::GpuMemoryCategory::Particles);
                STRATUM_EXPECT_TRUE(gpu_buf_res.has_value());

                const core::MemoryDebugSnapshot snap_b = rt.capture_memory_snapshot("during_churn");
                const core::MemoryDiffReport diff_grow = core::diff_memory_snapshots(snap_a, snap_b);
                STRATUM_EXPECT_TRUE(diff_grow.has_growth());
                STRATUM_EXPECT_TRUE(diff_grow.cpu_total_delta_bytes >= 16384);
                STRATUM_EXPECT_TRUE(diff_grow.gpu_used_delta_bytes >= 65536);

                tracked_free(cpu_churn, 16384u, MemoryTag::Temp);
                if (gpu_buf_res) {
                    rt.renderer().context().destroy_buffer(*gpu_buf_res);
                }

                const core::MemoryDebugSnapshot snap_c = rt.capture_memory_snapshot("after_churn");
                const core::MemoryDiffReport diff_clean = core::diff_memory_snapshots(snap_a, snap_c);
                STRATUM_EXPECT_EQ(diff_clean.cpu_total_delta_bytes, 0);
                STRATUM_EXPECT_EQ(diff_clean.gpu_used_delta_bytes, 0);
            }

            // Strictly verify 0 Vulkan validation errors & 0 sync hazards
            if (has_vvl) {
                STRATUM_EXPECT_EQ(rt.renderer().context().validation_error_count(), 0ULL);
                STRATUM_EXPECT_EQ(rt.renderer().context().validation_sync_error_count(), 0ULL);
            }
            STRATUM_EXPECT_FALSE(core::Profiler::is_enabled());
            rt.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cli_mcp_and_editor_frame_debugger_integration) {
    TempDirGuard tmp("cli_mcp_editor");
    const std::filesystem::path aether_scene =
        source_root() / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
    const auto aether_plugins = find_aether_plugins();
    const std::filesystem::path cli_bin = find_cli_binary();

    // 1. CLI `stratum frame-capture` (Vulkan + Software)
    if (!cli_bin.empty()) {
        const std::filesystem::path vk_json = tmp.dir / "cli_vk_cap.json";
        const std::filesystem::path vk_trace = tmp.dir / "cli_vk_trace.json";
        const std::filesystem::path vk_png_dir = tmp.dir / "cli_vk_pngs";
        std::string out_vk;
        auto rc_vk = core::os_run_process(cli_bin, {
            "frame-capture", aether_scene.string(),
            "--out", vk_json.string(),
            "--trace", vk_trace.string(),
            "--pass-png-dir", vk_png_dir.string(),
            "--backend", "vulkan",
            "--width", "320", "--height", "180",
            "--frames", "2"
        }, &out_vk);
        STRATUM_EXPECT_TRUE(rc_vk.has_value() && *rc_vk == 0);
        STRATUM_EXPECT_TRUE(std::filesystem::exists(vk_json));
        STRATUM_EXPECT_TRUE(std::filesystem::exists(vk_trace));
        auto jp = scene::parse_json(read_text(vk_json));
        STRATUM_EXPECT_TRUE(jp.has_value() && jp->is_object());
        if (jp) {
            STRATUM_EXPECT_EQ(jp->find("backend")->string_val, std::string("vulkan"));
            STRATUM_EXPECT_TRUE(jp->find("passes")->array_val.size() >= 4u);
            STRATUM_EXPECT_TRUE(jp->find("memory")->find("gpu")->find("available")->bool_val);
        }

        const std::filesystem::path sw_json = tmp.dir / "cli_sw_cap.json";
        std::string out_sw;
        auto rc_sw = core::os_run_process(cli_bin, {
            "frame-capture", aether_scene.string(),
            "--out", sw_json.string(),
            "--backend", "software",
            "--width", "160", "--height", "90",
            "--frames", "1"
        }, &out_sw);
        STRATUM_EXPECT_TRUE(rc_sw.has_value() && *rc_sw == 0);
        STRATUM_EXPECT_TRUE(std::filesystem::exists(sw_json));
    }

    // 2. MCP `profiler.frame_capture` + `memory.snapshot` (baseline + diff mode!)
    {
        plugin::PluginManager pm;
        for (const auto& pp : aether_plugins) {
            STRATUM_EXPECT_TRUE(pm.load_plugin(pp).has_value());
        }
        mcp::AuthoringSession sess;
        sess.set_plugin_manager(&pm);
        sess.set_gpu_backend(mcp::create_vulkan_mcp_backend());
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = aether_scene.parent_path().parent_path();
        scfg.scene_path = aether_scene;
        scfg.headless = true;
        auto s_st = sess.init(scfg);
        if (!s_st) {
            std::fprintf(stderr, "[FrameDbgGPU] sess.init failed: %s\n", s_st.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(s_st.has_value());

        scene::JsonValue fc_args = scene::JsonValue::make_object();
        fc_args.set("width", 320u);
        fc_args.set("height", 180u);
        fc_args.set("nextgen", true);
        fc_args.set("include_gpu", true);
        fc_args.set("capture_pass_previews", true);
        fc_args.set("pass_preview_dir", (tmp.dir / "mcp_previews").string());
        fc_args.set("export_json_path", (tmp.dir / "mcp_cap.json").string());
        fc_args.set("export_chrome_trace_path", (tmp.dir / "mcp_trace.json").string());

        auto fc_res = sess.call_tool("profiler.frame_capture", fc_args);
        STRATUM_EXPECT_TRUE(fc_res.has_value());
        if (fc_res) {
            STRATUM_EXPECT_EQ(fc_res->find("backend")->string_val, std::string("vulkan"));
            STRATUM_EXPECT_TRUE(fc_res->find("passes")->array_val.size() >= 6u);
            STRATUM_EXPECT_TRUE(fc_res->find("cpu_flame_graph")->array_val.size() >= 1u);
            STRATUM_EXPECT_TRUE(std::filesystem::exists(tmp.dir / "mcp_cap.json"));
            STRATUM_EXPECT_TRUE(std::filesystem::exists(tmp.dir / "mcp_trace.json"));
        }

        // Verify live GPU memory snapshot (slabs + categories + VRAM)
        scene::JsonValue mgpu_args = scene::JsonValue::make_object();
        mgpu_args.set("label", "gpu_probe");
        mgpu_args.set("include_gpu", true);
        mgpu_args.set("width", 256u);
        mgpu_args.set("height", 144u);
        auto mgpu_res = sess.call_tool("memory.snapshot", mgpu_args);
        STRATUM_EXPECT_TRUE(mgpu_res.has_value());
        if (mgpu_res) {
            STRATUM_EXPECT_TRUE(mgpu_res->find("snapshot")->find("gpu")->find("available")->bool_val);
            STRATUM_EXPECT_TRUE(mgpu_res->find("snapshot")->find("gpu")->find("tracked_used_bytes")->number_val > 0.0);
        }

        // Save baseline memory snapshot, churn tracked memory, diff against baseline!
        scene::JsonValue m0_args = scene::JsonValue::make_object();
        m0_args.set("label", "base");
        m0_args.set("save_as", "base");
        m0_args.set("include_gpu", false);
        auto m0_res = sess.call_tool("memory.snapshot", m0_args);
        STRATUM_EXPECT_TRUE(m0_res.has_value());
        if (m0_res) {
            STRATUM_EXPECT_EQ(m0_res->find("saved_as")->string_val, std::string("base"));
        }

        void* mcp_churn = tracked_alloc(8192u, 64u, MemoryTag::Scripting);
        scene::JsonValue m1_args = scene::JsonValue::make_object();
        m1_args.set("label", "after_churn");
        m1_args.set("diff_against", "base");
        m1_args.set("include_gpu", false);
        auto m1_res = sess.call_tool("memory.snapshot", m1_args);
        STRATUM_EXPECT_TRUE(m1_res.has_value());
        if (m1_res) {
            const auto* diff = m1_res->find("diff");
            STRATUM_EXPECT_TRUE(diff && diff->is_object());
            if (diff) {
                STRATUM_EXPECT_TRUE(diff->find("cpu_total_delta_bytes")->number_val >= 8192.0);
            }
        }
        tracked_free(mcp_churn, 8192u, MemoryTag::Scripting);
        sess.shutdown();
        pm.unload_all();
    }

    // 3. Editor [Frame Debug] + [Memory] panels open at 1280x720 + PNG dump!
    {
        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 1280u;
        ecfg.height = 720u;
        ecfg.scene_path = aether_scene;
        ecfg.plugin_paths = aether_plugins;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        ecfg.open_frame_debugger = true;
        ecfg.open_memory_visualizer = true;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        STRATUM_EXPECT_TRUE(app.is_frame_debugger_visible());
        STRATUM_EXPECT_TRUE(app.is_memory_visualizer_visible());

        // Step 2 frames so deferred frame capture + preview thumbnail + memory snapshot populate
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.has_frame_debug_capture());
        STRATUM_EXPECT_TRUE(app.ui().has_preview_texture());
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const std::filesystem::path editor_png = tmp.dir / "editor_frame_dbg_mem.png";
        STRATUM_EXPECT_TRUE(app.dump_png(editor_png).has_value());
        verify_png_non_blank(editor_png);

        // Exercise Flame tab, Resources tab, Preview selector, and Memory Diff mode
        app.set_frame_debugger_tab(1u);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.set_frame_debugger_tab(2u);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.set_frame_debugger_tab(0u);
        STRATUM_EXPECT_TRUE(app.select_frame_debug_preview("Depth").has_value());
        app.capture_memory_baseline();
        app.set_memory_diff_mode(true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        app.shutdown();
    }

    // 4. Editor [Frame Debug] + [Memory] panels open at narrower 960x600 with VVL/SyncVal + full preview cycle!
    {
        const bool has_vvl = test::ensure_validation_layer(true);
        struct ScopedSyncValEnv {
            bool had_prev = false;
            std::string prev;
            explicit ScopedSyncValEnv(bool enable) {
                if (const char* p = std::getenv("STRATUM_VK_SYNC_VALIDATION")) {
                    had_prev = true;
                    prev = p;
                }
                if (enable) {
#if defined(_WIN32)
                    _putenv_s("STRATUM_VK_SYNC_VALIDATION", "1");
#else
                    setenv("STRATUM_VK_SYNC_VALIDATION", "1", 1);
#endif
                }
            }
            ~ScopedSyncValEnv() {
#if defined(_WIN32)
                _putenv_s("STRATUM_VK_SYNC_VALIDATION", had_prev ? prev.c_str() : "");
#else
                if (had_prev) setenv("STRATUM_VK_SYNC_VALIDATION", prev.c_str(), 1);
                else unsetenv("STRATUM_VK_SYNC_VALIDATION");
#endif
            }
        } sync_env(has_vvl);

        editor::EditorApp app;
        editor::EditorConfig ecfg{};
        ecfg.headless = true;
        ecfg.width = 960u;
        ecfg.height = 600u;
        ecfg.scene_path = aether_scene;
        ecfg.plugin_paths = aether_plugins;
        ecfg.auto_save = false;
        ecfg.poll_disk = false;
        ecfg.enable_validation = has_vvl;
        ecfg.open_frame_debugger = true;
        ecfg.open_memory_visualizer = true;
        STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());

        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.has_frame_debug_capture());
        STRATUM_EXPECT_TRUE(app.ui().has_preview_texture());
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const std::filesystem::path narrow_png = tmp.dir / "editor_960x600_frame_dbg_mem.png";
        STRATUM_EXPECT_TRUE(app.dump_png(narrow_png).has_value());
        verify_png_non_blank(narrow_png);

        // Cycle every preview attachment (HDR -> LDR -> Depth -> Shadow) + step frames under VVL/SyncVal
        for (const char* att : {"HDR", "LDR", "Depth", "Shadow"}) {
            STRATUM_EXPECT_TRUE(app.select_frame_debug_preview(att).has_value());
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        }
        // Exercise Flame tab, Resources tab, and Memory Diff mode at 960x600 too
        app.set_frame_debugger_tab(1u);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.set_frame_debugger_tab(2u);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.capture_memory_baseline();
        app.set_memory_diff_mode(true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        if (has_vvl) {
            STRATUM_EXPECT_TRUE(app.runtime().renderer().context().validation_enabled());
            STRATUM_EXPECT_TRUE(app.runtime().renderer().context().sync_validation_enabled());
            STRATUM_EXPECT_EQ(app.runtime().renderer().context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(app.runtime().renderer().context().validation_sync_error_count(), 0ULL);
        }
        app.shutdown();
        if (has_vvl) {
            const auto td_rep = app.runtime().renderer().context().validation_report();
            STRATUM_EXPECT_EQ(td_rep.error_count, 0ULL);
            STRATUM_EXPECT_EQ(td_rep.sync_error_count, 0ULL);
        }
    }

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
