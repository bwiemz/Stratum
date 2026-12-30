#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/test/visual_regression.hpp"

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
using namespace stratum::test;

namespace {

std::filesystem::path find_golden_manifest_path() {
#if defined(STRATUM_SOURCE_DIR)
    const std::filesystem::path from_src =
        std::filesystem::path(STRATUM_SOURCE_DIR) / "tests" / "golden" / "manifest.json";
    std::error_code ec;
    if (std::filesystem::exists(from_src, ec)) {
        return from_src;
    }
#endif
    return std::filesystem::path("tests/golden/manifest.json");
}

std::filesystem::path find_stratum_cli_path() {
#if defined(STRATUM_CLI_PATH)
    const std::filesystem::path p(STRATUM_CLI_PATH);
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) {
        return p;
    }
#endif
    return std::filesystem::path("src/cli/stratum");
}

std::vector<std::filesystem::path> discover_case_plugins(const std::filesystem::path& base_dir) {
    std::vector<std::filesystem::path> out;
    if (base_dir.empty()) return out;
    const std::filesystem::path pdir = base_dir.parent_path();
    const std::string ext(core::os_shared_library_extension());
    auto scan = [&](const std::filesystem::path& dir) {
        std::error_code ec;
        if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().extension() == ext) {
                out.push_back(entry.path());
            }
        }
    };
    scan(pdir / "plugins");
#if defined(STRATUM_BINARY_DIR)
    if (out.empty() && !pdir.empty()) {
        scan(std::filesystem::path(STRATUM_BINARY_DIR) / "samples" / pdir.filename() / "plugins");
        if (out.empty()) {
            scan(std::filesystem::path(STRATUM_BINARY_DIR) / "samples" / pdir.filename());
        }
    }
#endif
    std::sort(out.begin(), out.end());
    return out;
}

std::filesystem::path make_temp_dir(std::string_view tag) {
    std::error_code ec;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path(ec) / ("stratum_visual_gpu_" + std::string(tag));
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(std::string n, const char* val) : name(std::move(n)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev_val = cur;
        }
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }

    ~ScopedEnvVar() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), had_prev ? prev_val.c_str() : "");
#else
        if (had_prev) {
            setenv(name.c_str(), prev_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    const std::string_view sv(v);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
}

bool probe_host_has_vk_validation() {
    rhi::VkContext ctx;
    rhi::VkContextConfig cfg{};
    cfg.enable_validation = true;
    cfg.enable_sync_validation = true;
    cfg.require_validation = false;
    if (!ctx.init_instance(cfg)) {
        ctx.shutdown();
        return false;
    }
    const bool has_both = ctx.validation_enabled() && ctx.sync_validation_enabled();
    ctx.shutdown();
    return has_both;
}

const GoldenCaseSpec* find_case_by_name(const GoldenManifest& m, std::string_view name) {
    for (const GoldenCaseSpec& c : m.cases) {
        if (c.name == name) return &c;
    }
    return nullptr;
}

struct GpuCaseCapture {
    PpmImage frame1{};
    PpmImage frame2{};
    bool ok = false;
    bool is_software_vulkan = false;
    std::string active_backend;
    std::string error;
    rhi::ValidationReport val_report{};
};

GpuCaseCapture render_case_on_runtime(const GoldenCaseSpec& spec,
                                      const std::filesystem::path& manifest_dir,
                                      rhi::RhiBackendKind backend,
                                      bool enable_sync_validation,
                                      bool require_validation = false,
                                      const scene::SceneDocument* doc_override = nullptr) {
    GpuCaseCapture cap{};
    scene::SceneDocument doc{};
    std::filesystem::path base_dir = manifest_dir;
    if (doc_override != nullptr) {
        doc = *doc_override;
    } else {
        if (auto st = resolve_golden_case_scene(spec, manifest_dir, doc, base_dir); !st) {
            cap.error = st.error().message;
            return cap;
        }
    }

    const uint32_t sim_steps = (spec.sim_ticks > 0u)
        ? spec.sim_ticks
        : ((spec.frames > 1u) ? spec.frames : 0u);
    const auto parsed_dbg = rhi::parse_debug_view_mode(spec.debug_view_mode);

    auto run_pass = [&](PpmImage& out_img, PpmImage* out_repeat, bool record_meta) -> bool {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig rcfg{};
        rcfg.backend = backend;
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.width = spec.width;
        rcfg.height = spec.height;
        rcfg.enable_validation = (backend == rhi::RhiBackendKind::Vulkan);
        rcfg.require_validation = require_validation && (backend == rhi::RhiBackendKind::Vulkan);
        rcfg.enable_sync_validation = enable_sync_validation && (backend == rhi::RhiBackendKind::Vulkan);
        rcfg.nextgen = spec.enable_nextgen;
        rcfg.enable_ddgi = spec.enable_ddgi;
        rcfg.enable_atmosphere = spec.enable_atmosphere;
        rcfg.enable_volumetric_clouds = spec.enable_volumetric_clouds;
        rcfg.enable_pbr_maps = spec.enable_nextgen;
        rcfg.enable_cloth_hair = spec.enable_cloth_hair;
        rcfg.shadow_map_size = 1024u;
        rcfg.enable_audio = false;
        rcfg.enable_animation = true;
        rcfg.enable_ai = false;
        rcfg.enable_scripts = false;
        rcfg.enable_particles = true;
        rcfg.enable_ui = spec.enable_ui_overlay;
        rcfg.start_paused = (sim_steps == 0u);
        rcfg.rng_seed = spec.seed;
        if (spec.scene_type == "file" && !base_dir.empty()) {
            rcfg.plugin_paths = discover_case_plugins(base_dir);
        }

        bool pass_ok = false;
        if (auto st = rt.init(rcfg); !st) {
            cap.error = "EngineRuntime init failed: " + st.error().message;
        } else {
            if (record_meta) {
                cap.active_backend = std::string(rt.renderer().active_backend_name());
                if (rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan &&
                    rt.renderer().context().is_initialized()) {
                    cap.is_software_vulkan =
                        (rt.renderer().context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
                }
            }

            if (rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan) {
                render::RendererConfig rmod = rt.renderer().config();
                bool changed = false;
                if (spec.enable_nextgen && rmod.enable_taa != spec.enable_taa) {
                    rmod.enable_taa = spec.enable_taa;
                    changed = true;
                }
                if (spec.enable_bloom && !rmod.enable_bloom) {
                    rmod.enable_bloom = true;
                    changed = true;
                }
                if (changed) {
                    if (auto cst = rt.renderer().set_config(rmod); !cst) {
                        cap.error = "set_config failed: " + cst.error().message;
                    }
                }
            }
            if (cap.error.empty() && parsed_dbg.has_value()) {
                rt.renderer().set_debug_view_mode(*parsed_dbg);
            }

            if (cap.error.empty()) {
                if (auto lst = rt.load_scene_document(doc, base_dir); !lst) {
                    cap.error = "load_scene_document failed: " + lst.error().message;
                }
            }

            if (cap.error.empty() && spec.enable_ui_overlay) {
                if (auto ust = populate_golden_ui_overlay(rt.ui(), spec.width, spec.height); !ust) {
                    cap.error = "populate_golden_ui_overlay failed: " + ust.error().message;
                }
            }

            auto capture_one = [&](PpmImage& dst_img, float dt) -> bool {
                if (auto sres = rt.step_frame(dt); !sres) {
                    cap.error = "step_frame failed: " + sres.error().message;
                    return false;
                }
                render::FrameStats fs{};
                (void)rt.flush_and_readback_stats(fs);
                std::vector<uint8_t> rgba8;
                uint32_t rw = 0u, rh = 0u;
                if (auto rst = rt.renderer().readback_ldr_rgba8(rgba8, rw, rh); !rst) {
                    cap.error = "readback_ldr_rgba8 failed: " + rst.error().message;
                    return false;
                }
                auto pres = ppm_from_rgba8(rgba8, rw, rh);
                if (!pres) {
                    cap.error = pres.error().message;
                    return false;
                }
                dst_img = std::move(*pres);
                // Native GPU UI on BOTH Vulkan and OpenGL; CPU composite ONLY on Software.
                if (spec.enable_ui_overlay &&
                    rt.renderer().active_backend() == rhi::RhiBackendKind::Software) {
                    if (auto cst = composite_ui_draw_list_cpu(
                            dst_img, rt.ui().draw_list(), rt.ui().font(), &rt.assets()); !cst) {
                        cap.error = cst.error().message;
                        return false;
                    }
                }
                return true;
            };

            if (cap.error.empty()) {
                if (sim_steps > 0u) {
                    const float fixed_dt = rt.clock().fixed_dt_f32();
                    for (uint32_t tick = 0u; tick + 1u < sim_steps && cap.error.empty(); ++tick) {
                        if (auto sres = rt.step_frame(fixed_dt); !sres) {
                            cap.error = "fixed-dt step_frame failed: " + sres.error().message;
                            break;
                        }
                    }
                    if (cap.error.empty() && capture_one(out_img, fixed_dt)) {
                        pass_ok = true;
                    }
                } else {
                    if (capture_one(out_img, 0.0f)) {
                        pass_ok = true;
                        if (out_repeat != nullptr) {
                            (void)capture_one(*out_repeat, 0.0f);
                        }
                    }
                }
            }
        }

        rt.shutdown();
        const auto vrep = rt.renderer().context().validation_report();
        if (record_meta) {
            cap.val_report = vrep;
        } else {
            cap.val_report.validation_enabled = cap.val_report.validation_enabled && vrep.validation_enabled;
            cap.val_report.sync_validation_enabled = cap.val_report.sync_validation_enabled && vrep.sync_validation_enabled;
            cap.val_report.error_count += vrep.error_count;
            cap.val_report.sync_error_count += vrep.sync_error_count;
            cap.val_report.warning_count += vrep.warning_count;
        }
        return pass_ok;
    };

    if (sim_steps > 0u) {
        if (run_pass(cap.frame1, nullptr, true) && run_pass(cap.frame2, nullptr, false)) {
            cap.ok = true;
        }
    } else {
        if (run_pass(cap.frame1, &cap.frame2, true) &&
            cap.frame2.width > 0u && cap.frame2.height > 0u) {
            cap.ok = true;
        }
    }
    return cap;
}

} // namespace

STRATUM_TEST(VkValidationReport_VuidExtractionSyncHazardAndAllowlist) {
    // 1. VUID & SYNC hazard extraction helpers
    STRATUM_EXPECT_EQ(
        rhi::extract_vulkan_vuid("VUID-vkCmdDraw-None-02699", "Validation Error: [ VUID-vkCmdDraw-None-02699 ]"),
        std::string("VUID-vkCmdDraw-None-02699"));
    STRATUM_EXPECT_EQ(
        rhi::extract_vulkan_vuid("VULKAN", "Validation Error: [ SYNC-HAZARD-WRITE-AFTER-READ ] Object 0"),
        std::string("SYNC-HAZARD-WRITE-AFTER-READ"));
    STRATUM_EXPECT_TRUE(rhi::is_vulkan_sync_hazard(
        "SYNC-HAZARD-WRITE-AFTER-READ", "SYNC-HAZARD-WRITE-AFTER-READ", "hazard"));
    STRATUM_EXPECT_FALSE(rhi::is_vulkan_sync_hazard(
        "VUID-vkCmdDraw-None-02699", "VUID-vkCmdDraw-None-02699", "descriptor mismatch"));

    // 2. Structured ValidationReport capture, bounded ring buffer, VUID allowlist, clear()
    {
        rhi::VkContext ctx;
        ctx.set_allowed_vuids({"VUID-Benign-Driver-00001", "BestPractices-Ignored-*"});
        STRATUM_EXPECT_TRUE(ctx.is_vuid_allowed("VUID-Benign-Driver-00001"));
        STRATUM_EXPECT_TRUE(ctx.is_vuid_allowed("BestPractices-Ignored-Foo"));
        STRATUM_EXPECT_FALSE(ctx.is_vuid_allowed("VUID-Real-Error-99999"));

        // Filtered messages must not increment error or warning counters
        ctx.record_validation_event_for_test(
            rhi::ValidationSeverity::Error, "VUID-Benign-Driver-00001", 101, "Known benign driver message");
        ctx.record_validation_event_for_test(
            rhi::ValidationSeverity::Warning, "BestPractices-Ignored-Alloc", 102, "Ignored best practice");
        auto rep = ctx.validation_report();
        STRATUM_EXPECT_EQ(rep.error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.sync_error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.warning_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.filtered_count, 2ULL);
        STRATUM_EXPECT_TRUE(rep.recent_messages.empty());

        // Real error + real sync hazard error + real warning
        ctx.record_validation_event_for_test(
            rhi::ValidationSeverity::Error, "VUID-vkCmdDraw-None-02699", 201, "Descriptor unbound");
        ctx.record_validation_event_for_test(
            rhi::ValidationSeverity::Error,
            "SYNC-HAZARD-READ-AFTER-WRITE",
            202,
            "Validation Error: [ SYNC-HAZARD-READ-AFTER-WRITE ] missing barrier");
        ctx.record_validation_event_for_test(
            rhi::ValidationSeverity::Warning, "BestPractices-vkAllocateMemory-small", 203, "Small alloc");

        rep = ctx.validation_report();
        STRATUM_EXPECT_EQ(rep.error_count, 2ULL);
        STRATUM_EXPECT_EQ(rep.sync_error_count, 1ULL);
        STRATUM_EXPECT_EQ(rep.warning_count, 1ULL);
        STRATUM_EXPECT_EQ(rep.filtered_count, 2ULL);
        STRATUM_EXPECT_EQ(rep.recent_messages.size(), 3u);
        STRATUM_EXPECT_EQ(rep.recent_messages[1].vuid, std::string("SYNC-HAZARD-READ-AFTER-WRITE"));
        STRATUM_EXPECT_TRUE(rep.recent_messages[1].is_sync_hazard);
        STRATUM_EXPECT_FALSE(ctx.check_validation_errors().has_value());

        // Clear resets counters & message history
        ctx.clear_validation_report();
        rep = ctx.validation_report();
        STRATUM_EXPECT_EQ(rep.error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.sync_error_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.warning_count, 0ULL);
        STRATUM_EXPECT_EQ(rep.filtered_count, 0ULL);
        STRATUM_EXPECT_TRUE(rep.recent_messages.empty());
        STRATUM_EXPECT_TRUE(ctx.check_validation_errors().has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(VulkanSyncValidation_AllGoldenScenesPassZeroErrors) {
    const std::filesystem::path manifest_path = find_golden_manifest_path();
    const std::filesystem::path manifest_dir = manifest_path.parent_path();
    auto mres = load_golden_manifest(manifest_path);
    STRATUM_EXPECT_TRUE(mres.has_value());
    if (!mres) return;
    STRATUM_EXPECT_EQ(mres->cases.size(), 9u);

    const bool req_env = env_flag_enabled("STRATUM_REQUIRE_VK_VALIDATION") ||
                         env_flag_enabled("STRATUM_VK_SYNC_VALIDATION");
    const bool host_has_vvl = probe_host_has_vk_validation();
    if (req_env) {
        STRATUM_EXPECT_TRUE(host_has_vvl);
    }

    VisualEvalOptions eval_opts{};
    eval_opts.use_gpu_thresholds = true;
    eval_opts.require_validation = req_env || host_has_vvl;
    eval_opts.require_sync_validation = req_env || host_has_vvl;
    if (const char* env_diff = std::getenv("STRATUM_VISUAL_DIFF_DIR"); env_diff && env_diff[0] != '\0') {
        eval_opts.diff_dir = env_diff;
    }

    for (const GoldenCaseSpec& spec : mres->cases) {
        const GpuCaseCapture cap = render_case_on_runtime(
            spec, manifest_dir, rhi::RhiBackendKind::Vulkan, true, req_env || host_has_vvl);
        if (!cap.ok) {
            std::fprintf(stderr, "  [Vulkan capture fail] %s: %s\n", spec.name.c_str(), cap.error.c_str());
        }
        STRATUM_EXPECT_TRUE(cap.ok);
        STRATUM_EXPECT_EQ(cap.active_backend, std::string("vulkan"));
        STRATUM_EXPECT_EQ(cap.val_report.error_count, 0ULL);
        STRATUM_EXPECT_EQ(cap.val_report.sync_error_count, 0ULL);
        if (req_env || host_has_vvl) {
            STRATUM_EXPECT_TRUE(cap.val_report.validation_enabled);
            STRATUM_EXPECT_TRUE(cap.val_report.sync_validation_enabled);
        }

        if (cap.ok) {
            VisualEvalOptions case_opts = eval_opts;
            case_opts.is_software_vulkan = cap.is_software_vulkan;
            const VisualCaseResult cr = evaluate_visual_case(
                spec,
                manifest_dir,
                "vulkan",
                cap.frame1,
                case_opts,
                cap.val_report.error_count,
                cap.val_report.sync_error_count,
                cap.val_report.warning_count,
                cap.val_report.validation_enabled,
                cap.val_report.sync_validation_enabled,
                &cap.frame2);
            if (!cr.passed) {
                for (const std::string& r : cr.failure_reasons) {
                    std::fprintf(stderr, "  [Vulkan golden fail] %s: %s\n", spec.name.c_str(), r.c_str());
                }
            }
            STRATUM_EXPECT_TRUE(cr.passed);
            STRATUM_EXPECT_TRUE(cr.self_consistency_passed);
            STRATUM_EXPECT_EQ(cr.vk_validation_errors, 0ULL);
            STRATUM_EXPECT_EQ(cr.vk_sync_errors, 0ULL);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(VulkanNegativePerturbation_DetectsRegressionAndWritesDiff) {
    const std::filesystem::path manifest_path = find_golden_manifest_path();
    const std::filesystem::path manifest_dir = manifest_path.parent_path();
    auto mres = load_golden_manifest(manifest_path);
    STRATUM_EXPECT_TRUE(mres.has_value());
    if (!mres) return;

    const GoldenCaseSpec* pbr_ptr = find_case_by_name(*mres, "pbr_materials_shadows");
    const GoldenCaseSpec* court_ptr = find_case_by_name(*mres, "aether_citadel_courtyard");
    STRATUM_EXPECT_TRUE(pbr_ptr != nullptr && court_ptr != nullptr);
    if (!pbr_ptr || !court_ptr) return;

    const std::filesystem::path neg_dir = make_temp_dir("vk_neg");

    // 1. Perturb pbr_materials_shadows material albedo & sun light directly against the REAL manifest spec!
    const GoldenCaseSpec& pbr_spec = *pbr_ptr;
    auto doc_res = build_golden_scene_document(pbr_spec.scene_id, pbr_spec.seed, pbr_spec.camera);
    STRATUM_EXPECT_TRUE(doc_res.has_value());
    if (doc_res) {
        scene::SceneDocument perturbed = *doc_res;
        for (scene::SceneLight& l : perturbed.lights) {
            if (l.name == "Sun") {
                l.intensity = 7.5f;
                l.dir = Float3{0.55f, -1.0f, -0.35f};
                l.color = Float3{1.0f, 0.55f, 0.40f};
            }
        }
        for (scene::SceneEntity& e : perturbed.entities) {
            if (e.name == "TerracottaSphere" && e.material.has_value()) {
                e.material->albedo = Float4{0.96f, 0.10f, 0.94f, 1.0f};
            }
            if (e.name == "CobaltPillar" && e.material.has_value()) {
                e.material->albedo = Float4{0.96f, 0.92f, 0.12f, 1.0f};
            }
            if (e.name == "ShadowBackdropWall" && e.material.has_value()) {
                e.material->albedo = Float4{0.12f, 0.16f, 0.24f, 1.0f};
            }
        }

        const GpuCaseCapture pert_cap = render_case_on_runtime(
            pbr_spec, manifest_dir, rhi::RhiBackendKind::Vulkan, true, false, &perturbed);
        STRATUM_EXPECT_TRUE(pert_cap.ok);
        STRATUM_EXPECT_EQ(pert_cap.val_report.error_count, 0ULL);
        STRATUM_EXPECT_EQ(pert_cap.val_report.sync_error_count, 0ULL);

        VisualEvalOptions opts{};
        opts.diff_dir = neg_dir;
        opts.use_gpu_thresholds = true;
        opts.is_software_vulkan = pert_cap.is_software_vulkan;
        opts.diff_amplify = 4u;

        const VisualCaseResult neg_res = evaluate_visual_case(
            pbr_spec,
            manifest_dir,
            "vulkan",
            pert_cap.frame1,
            opts,
            pert_cap.val_report.error_count,
            pert_cap.val_report.sync_error_count);

        STRATUM_EXPECT_FALSE(neg_res.passed);
        STRATUM_EXPECT_TRUE(neg_res.metrics.psnr_db < pbr_spec.vulkan_thresholds.min_psnr_db);
        STRATUM_EXPECT_TRUE(neg_res.metrics.ssim < pbr_spec.vulkan_thresholds.min_ssim);
        STRATUM_EXPECT_TRUE(!neg_res.roi_results.empty() && !neg_res.roi_results[0].passed);
        STRATUM_EXPECT_TRUE(!neg_res.diff_path.empty());

        auto diff_loaded = load_ppm(neg_res.diff_path);
        STRATUM_EXPECT_TRUE(diff_loaded.has_value());
        if (diff_loaded) {
            STRATUM_EXPECT_EQ(diff_loaded->width, pbr_spec.width * 3u + 4u);
            STRATUM_EXPECT_EQ(diff_loaded->height, pbr_spec.height + 16u);
        }
    }

    // 2. Perturb Aether Citadel Courtyard to neon magenta directly against REAL manifest spec!
    const GoldenCaseSpec& court_spec = *court_ptr;
    scene::SceneDocument court_doc{};
    std::filesystem::path court_base{};
    auto resolved_st = resolve_golden_case_scene(court_spec, manifest_dir, court_doc, court_base);
    STRATUM_EXPECT_TRUE(resolved_st.has_value());
    if (resolved_st) {
        court_doc.settings.ambient = Float3{0.55f, 0.08f, 0.45f};
        for (scene::SceneLight& l : court_doc.lights) {
            if (l.name == "Sun") {
                l.intensity = 9.5f;
                l.color = Float3{1.0f, 0.15f, 0.85f};
            }
        }
        for (scene::SceneEntity& e : court_doc.entities) {
            if (e.name == "CourtyardFloor" && e.material.has_value()) {
                e.material->albedo = Float4{0.98f, 0.12f, 0.88f, 1.0f};
            }
        }
        const GpuCaseCapture court_cap = render_case_on_runtime(
            court_spec, court_base, rhi::RhiBackendKind::Vulkan, true, false, &court_doc);
        STRATUM_EXPECT_TRUE(court_cap.ok);
        STRATUM_EXPECT_EQ(court_cap.val_report.error_count, 0ULL);
        STRATUM_EXPECT_EQ(court_cap.val_report.sync_error_count, 0ULL);

        VisualEvalOptions opts{};
        opts.diff_dir = neg_dir;
        opts.use_gpu_thresholds = true;
        opts.is_software_vulkan = court_cap.is_software_vulkan;
        opts.diff_amplify = 4u;

        const VisualCaseResult court_neg = evaluate_visual_case(
            court_spec,
            manifest_dir,
            "vulkan",
            court_cap.frame1,
            opts,
            court_cap.val_report.error_count,
            court_cap.val_report.sync_error_count);

        STRATUM_EXPECT_FALSE(court_neg.passed);
        STRATUM_EXPECT_TRUE(court_neg.metrics.psnr_db < court_spec.vulkan_thresholds.min_psnr_db);
        STRATUM_EXPECT_TRUE(!court_neg.roi_results.empty() && !court_neg.roi_results[0].passed);
        STRATUM_EXPECT_TRUE(!court_neg.diff_path.empty());
    }

    std::error_code ec;
    std::filesystem::remove_all(neg_dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(OpenGLAndSoftware_GoldenParitySuite) {
    const std::filesystem::path manifest_path = find_golden_manifest_path();
    const std::filesystem::path manifest_dir = manifest_path.parent_path();
    auto mres = load_golden_manifest(manifest_path);
    STRATUM_EXPECT_TRUE(mres.has_value());
    if (!mres) return;

    // 1. Software RHI full manifest pass (all 6 cross-backend scenes)
    const VisualTestReport sw_rep = run_golden_manifest_software(*mres, manifest_dir);
    STRATUM_EXPECT_TRUE(sw_rep.passed);
    STRATUM_EXPECT_EQ(sw_rep.passed_cases, 6u);

    // 2. Native OpenGL 4.6 EGL golden parity across all 6 cross-backend scenes
    //    (including native GPU OpenGL ui_overlay, debug_views, terrain_foliage & Aether Citadel Courtyard)
    rhi::register_gpu_rhi_backends();
    const auto backends = rhi::enumerate_rhi_backends();
    bool gl_avail = false;
    for (const auto& b : backends) {
        if (b.kind == rhi::RhiBackendKind::OpenGL && b.runtime_available) {
            gl_avail = true;
            break;
        }
    }
    if (env_flag_enabled("STRATUM_REQUIRE_OPENGL")) {
        STRATUM_EXPECT_TRUE(gl_avail);
    }
    if (gl_avail) {
        VisualEvalOptions gl_opts{};
        gl_opts.use_gpu_thresholds = true;
        uint32_t gl_cases = 0u;
        for (const GoldenCaseSpec& spec : mres->cases) {
            if (spec.backend != "all" && spec.backend != "opengl") {
                continue;
            }
            ++gl_cases;
            const GpuCaseCapture cap = render_case_on_runtime(
                spec, manifest_dir, rhi::RhiBackendKind::OpenGL, false, false);
            STRATUM_EXPECT_TRUE(cap.ok);
            STRATUM_EXPECT_EQ(cap.active_backend, std::string("opengl"));
            if (cap.ok) {
                const VisualCaseResult cr = evaluate_visual_case(
                    spec, manifest_dir, "opengl", cap.frame1, gl_opts,
                    0ULL, 0ULL, 0ULL, false, false, &cap.frame2);
                if (!cr.passed) {
                    for (const std::string& r : cr.failure_reasons) {
                        std::fprintf(stderr, "  [OpenGL golden fail] %s: %s\n", spec.name.c_str(), r.c_str());
                    }
                }
                STRATUM_EXPECT_TRUE(cr.passed);
                STRATUM_EXPECT_TRUE(cr.self_consistency_passed);
            }
        }
        STRATUM_EXPECT_EQ(gl_cases, 6u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(CliVisualTest_EndToEndVulkanAndSoftwareAndNegative) {
    const std::filesystem::path cli = find_stratum_cli_path();
    const std::filesystem::path manifest = find_golden_manifest_path();
    const std::filesystem::path dir = make_temp_dir("cli_e2e");

    // 1. Software CLI --json <file> (portable Windows + POSIX subprocess via os_run_process)
    {
        const std::filesystem::path out_json = dir / "sw.json";
        std::string proc_out;
        auto rc_res = core::os_run_process(
            cli,
            {"visual-test", "--manifest", manifest.string(), "--backend", "software", "--json", out_json.string()},
            &proc_out);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        if (rc_res) {
            STRATUM_EXPECT_EQ(*rc_res, 0);
        }
        std::ifstream ifs(out_json, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* passed = parsed->find("passed");
            const auto* total = parsed->find("total_cases");
            const auto* leaked = parsed->find("leaked_bytes_after_teardown");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            STRATUM_EXPECT_TRUE(total && total->is_number() && static_cast<uint32_t>(total->number_val) == 6u);
            STRATUM_EXPECT_TRUE(leaked && leaked->is_number() && static_cast<uint64_t>(leaked->number_val) == 0ULL);
        }
    }

    // 2. Software CLI --json - pure stdout JSON check (procedural case emits zero stderr logs)
    {
        std::string stdout_json;
        auto rc_res = core::os_run_process(
            cli,
            {"visual-test", "--manifest", manifest.string(), "--case", "pbr_materials_shadows",
             "--backend", "software", "--json", "-"},
            &stdout_json);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        if (rc_res) {
            STRATUM_EXPECT_EQ(*rc_res, 0);
        }
        auto parsed = scene::parse_json(stdout_json);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* passed = parsed->find("passed");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
        }
    }

    // 3. Native OpenGL CLI --json <file> (when OpenGL is available or required)
    {
        rhi::register_gpu_rhi_backends();
        bool gl_avail = false;
        for (const auto& b : rhi::enumerate_rhi_backends()) {
            if (b.kind == rhi::RhiBackendKind::OpenGL && b.runtime_available) {
                gl_avail = true;
                break;
            }
        }
        if (env_flag_enabled("STRATUM_REQUIRE_OPENGL")) {
            STRATUM_EXPECT_TRUE(gl_avail);
        }
        if (gl_avail) {
            const std::filesystem::path out_json = dir / "gl.json";
            std::string proc_out;
            auto rc_res = core::os_run_process(
                cli,
                {"visual-test", "--manifest", manifest.string(), "--backend", "opengl",
                 "--json", out_json.string()},
                &proc_out);
            STRATUM_EXPECT_TRUE(rc_res.has_value());
            if (rc_res) {
                STRATUM_EXPECT_EQ(*rc_res, 0);
            }
            std::ifstream ifs(out_json, std::ios::binary);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            auto parsed = scene::parse_json(ss.str());
            STRATUM_EXPECT_TRUE(parsed.has_value());
            if (parsed) {
                const auto* passed = parsed->find("passed");
                const auto* total = parsed->find("total_cases");
                STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
                STRATUM_EXPECT_TRUE(total && total->is_number() && static_cast<uint32_t>(total->number_val) == 6u);
            }
        }
    }

    // 4. Vulkan CLI --json <file> (strict --sync-validation when VVL installed or required)
    {
        const bool req_env = env_flag_enabled("STRATUM_REQUIRE_VK_VALIDATION") ||
                             env_flag_enabled("STRATUM_VK_SYNC_VALIDATION");
        const bool host_has_vvl = probe_host_has_vk_validation();
        if (req_env) {
            STRATUM_EXPECT_TRUE(host_has_vvl);
        }

        const std::filesystem::path out_json = dir / "vk.json";
        std::vector<std::string> args = {
            "visual-test", "--manifest", manifest.string(), "--backend", "vulkan",
            "--json", out_json.string()
        };
        if (req_env || host_has_vvl) {
            args.push_back("--sync-validation");
        }
        std::string proc_out;
        auto rc_res = core::os_run_process(cli, args, &proc_out);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        if (rc_res) {
            STRATUM_EXPECT_EQ(*rc_res, 0);
        }
        std::ifstream ifs(out_json, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            const auto* passed = parsed->find("passed");
            const auto* total = parsed->find("total_cases");
            const auto* vk_err = parsed->find("total_vk_validation_errors");
            const auto* sync_err = parsed->find("total_vk_sync_errors");
            const auto* leaked = parsed->find("leaked_bytes_after_teardown");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            STRATUM_EXPECT_TRUE(total && total->is_number() && static_cast<uint32_t>(total->number_val) == 9u);
            STRATUM_EXPECT_TRUE(vk_err && vk_err->is_number() && static_cast<uint64_t>(vk_err->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(sync_err && sync_err->is_number() && static_cast<uint64_t>(sync_err->number_val) == 0ULL);
            STRATUM_EXPECT_TRUE(leaked && leaked->is_number() && static_cast<uint64_t>(leaked->number_val) == 0ULL);
            if (req_env || host_has_vvl) {
                const auto* cases = parsed->find("cases");
                STRATUM_EXPECT_TRUE(cases && cases->is_array() && cases->array_val.size() == 9u);
                if (cases && cases->is_array()) {
                    for (const auto& c : cases->array_val) {
                        const auto* ve = c.find("vk_validation_enabled");
                        const auto* se = c.find("vk_sync_validation_enabled");
                        STRATUM_EXPECT_TRUE(ve && ve->is_bool() && ve->bool_val);
                        STRATUM_EXPECT_TRUE(se && se->is_bool() && se->bool_val);
                    }
                }
            }
        }
    }

    // 5. Strict negative CLI test: --sync-validation MUST FAIL when VVL is unavailable
    {
        ScopedEnvVar env_lp("VK_LAYER_PATH", "/nonexistent_stratum_vvl_dir");
        ScopedEnvVar env_dis("VK_LOADER_LAYERS_DISABLE", "VK_LAYER_KHRONOS_validation");
        std::string proc_out;
        auto rc_res = core::os_run_process(
            cli,
            {"visual-test", "--manifest", manifest.string(),
             "--case", "pbr_materials_shadows",
             "--backend", "vulkan", "--sync-validation"},
            &proc_out);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        if (rc_res) {
            STRATUM_EXPECT_NE(*rc_res, 0);
        }
    }

    // 6. Negative CLI test: missing manifest fails cleanly with non-zero exit code
    {
        std::string proc_out;
        auto rc_res = core::os_run_process(
            cli,
            {"visual-test", "--manifest", (dir / "does_not_exist.json").string()},
            &proc_out);
        STRATUM_EXPECT_TRUE(rc_res.has_value());
        if (rc_res) {
            STRATUM_EXPECT_NE(*rc_res, 0);
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak after test_visual_regression_gpu: %llu live bytes\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
