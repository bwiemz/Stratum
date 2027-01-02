#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/motion_warping.hpp"
#include "stratum/animation/procedural_ik.hpp"
#include "stratum/animation/retargeter.hpp"
#if defined(STRATUM_NO_VULKAN)
#include "stratum/animation/animation_cpu.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/runtime/simulation_session.hpp"
#else
#include "stratum/animation/animation_system.hpp"
#include "stratum/assets/virtual_texture.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#endif
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/cpp_heap.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/scale_load_harness.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/world/destruction.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace stratum;

struct GameOptions {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    rhi::VkDeviceSelection gpu_selection{};
    bool headless = false;
    bool cpu_only = false;
    bool verify_completion = false;
    bool nextgen = false;
    bool p3_all = false;
    bool upscaler_specified = false;
    bool upscaler_enabled = false;
    render::UpscalerBackend upscaler_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscaler_quality = render::UpscalerQuality::Quality;
    bool upscaler_quality_specified = false;
    float upscaler_sharpness = 0.35f;
    bool upscaler_sharpness_specified = false;
    uint32_t upscaler_cb_threshold = 1u;
    std::vector<std::filesystem::path> extra_plugin_paths;
    bool multiplayer_test = false;
    bool mp_scale_load = false;
    uint32_t mp_scale_clients = 64u;
    network::NetworkImpairmentPreset net_profile = network::NetworkImpairmentPreset::None;
    bool net_profile_specified = false;
    bool no_plugin = false;
    bool no_intro = false;
    bool no_level2 = false;
    bool verify_save_reload = false;
    bool verify_pause_menu = false;
    uint32_t fps = 60u;
    uint32_t sim_ticks = 160u;
    bool sim_ticks_specified = false;
    uint32_t max_frames = 0u;
    bool frames_specified = false;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::filesystem::path scene_path;
    std::filesystem::path level2_path;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path replay_out_path;
    std::filesystem::path replay_in_path;
    std::filesystem::path debug_trace_path;
    uint64_t debug_fault_tick = 0ULL;
    std::filesystem::path profile_trace_path;
    std::filesystem::path save_slot_path;
    std::filesystem::path json_report_path;
    std::filesystem::path cache_dir;
    bool check_budget = false;
    std::filesystem::path budget_dir;
    std::filesystem::path budget_file;
    uint32_t soak_cycles = 0u;
    double soak_hours = 0.0;
    double max_rss_drift_mib = 48.0;
    double max_tracked_drift_mib = 2.0;
    double max_vram_drift_mib = 24.0;
    double max_p99_ratio = 3.0;
};

bool parse_u32(std::string_view sv, uint32_t& out) noexcept {
    if (sv.empty()) return false;
    uint32_t v = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool parse_f64(std::string_view sv, double& out) noexcept {
    if (sv.empty()) return false;
    std::string tmp(sv);
    char* endp = nullptr;
    const double v = std::strtod(tmp.c_str(), &endp);
    if (endp == tmp.c_str() || *endp != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Aether Citadel: Relic Run (Standalone External Stratum Engine Game)\n"
        "Usage: %s [options]\n"
        "  --headless              Run offscreen headless verification\n"
        "  --fps <30|60|120|240>   Simulated display refresh rate in headless mode (default 60)\n"
        "  --sim-ticks <N>         Exact fixed simulation ticks to execute (default 160 headless)\n"
        "  --frames <N>            Render frame limit (alternative to --sim-ticks)\n"
        "  --width <W>             Framebuffer width (default 1280)\n"
        "  --height <H>            Framebuffer height (default 720)\n"
        "  --backend <name>        Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>             Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --scene <path>          Override Level 1 scene path\n"
        "  --level2 <path>         Override Level 2 scene path\n"
        "  --dump-ppm <path>       Write final framebuffer P6 PPM\n"
        "  --replay-out <path>     Record deterministic fixed-step .streplay\n"
        "  --replay-in <path>      Play back and verify deterministic .streplay\n"
        "  --debug-trace <path>    Record opt-in AI-assisted causal gameplay .sttrace\n"
        "  --debug-fault-tick <N>  Inject deterministic input drop at tick N (testing/repro)\n"
        "  --profile-trace <path>  Export multi-thread CPU + GPU Chrome Trace JSON\n"
        "  --save-slot <path>      Path for .stsave save-game file\n"
        "  --verify-save-reload    Mid-game save + corrupt rejection + .bak fallback + reload\n"
        "  --verify-pause-menu     Exercise paused clock + unscaled tween + controller Resume\n"
        "  --verify-completion     Enforce strict exit-0 completion gate across all milestones\n"
        "  --check-budget          Enforce hardware-specific performance regression budget (non-zero on violation)\n"
        "  --budget-dir <dir>      Directory of hardware budget JSON profiles (implies --check-budget)\n"
        "  --budget-file <path>    Explicit hardware budget JSON profile file (implies --check-budget)\n"
        "  --soak-cycles <N>       Run N continuous multi-cycle playthroughs with steady-state drift gating\n"
        "  --soak-hours <H>        Run continuous multi-cycle playthroughs covering H simulated hours @ 60Hz\n"
        "  --max-rss-drift-mib <M> Max steady-state RSS drift MiB during soak mode (default 48.0)\n"
        "  --max-tracked-drift-mib <M> Max steady-state tracked memory drift MiB (default 2.0)\n"
        "  --max-vram-drift-mib <M> Max steady-state VRAM drift MiB during GPU soak (default 24.0)\n"
        "  --max-p99-ratio <R>     Max late/early P99 frame-time ratio during soak mode (default 3.0)\n"
        "  --json-report <path>    Write structured JSON completion telemetry report\n"
        "  --cache-dir <dir>       Persistent versioned shader/PSO cache directory\n"
        "  --cpu-only              Force pure-CPU headless Software RHI mode\n"
        "  --no-level2             Stay on Level 1 (disable Level 2 portal transition)\n"
        "  --no-plugin             Disable dynamic aether_game_plugin loading\n"
        "  --no-intro              Skip opening cinematic sequence\n"
        "  --nextgen               Enable Next-Gen PBR rendering stack\n"
        "  --upscaler <mode>       Temporal upscaler: off|auto|native_tsr|dlss|fsr|xess|plugin\n"
        "  --upscaler-quality <q>  Quality: native_aa|ultra_quality|quality|balanced|performance|ultra_performance\n"
        "  --upscaler-sharpness <v> Sharpening strength in [0.0, 1.0] (default 0.35)\n"
        "  --upscaler-cb-threshold <N> Consecutive dispatch failures before latching NativeTSR fallback (default 1)\n"
        "  --plugin <path>         Load additional Stratum plugin dynamic library (repeatable)\n"
        "  --p3-all                Enable ALL P3 features (DDGI+VGeo+8K VT+RT+Upscale+Cloth/Hair+Clouds+Blueprint)\n"
        "  --multiplayer-test      Run live sharded DedicatedServer + RTT lag-comp & handoff verification\n"
        "  --mp-scale-load         Run 64+ client spatial AOI, churn, blackout & lag-comp scale-load pass\n"
        "  --mp-clients <N>        Client count for --mp-scale-load (default 64)\n"
        "  --net-profile <name>    Impairment profile for --multiplayer-test: none|lan|wifi|mobile_4g|hostile|blackout_3s\n"
        "  -h, --help              Show this help\n",
        argv0 ? argv0 : "aether_citadel");
}

bool parse_cli(int argc, char** argv, GameOptions& opts, bool& help_requested) {
    help_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            help_requested = true;
            return true;
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--cpu-only") {
            opts.cpu_only = true;
            opts.headless = true;
            opts.backend = rhi::RhiBackendKind::Software;
        } else if (arg == "--verify-completion") {
            opts.verify_completion = true;
        } else if (arg == "--nextgen") {
            opts.nextgen = true;
        } else if (arg == "--upscaler" && i + 1 < argc) {
            if (!render::parse_upscaler_cli_option(argv[++i], opts.upscaler_enabled, opts.upscaler_backend)) {
                std::fprintf(stderr, "Invalid --upscaler value (expected off|auto|native_tsr|dlss|fsr|xess|plugin)\n");
                return false;
            }
            opts.upscaler_specified = true;
            if (opts.upscaler_enabled) {
                opts.nextgen = true;
            }
        } else if (arg == "--upscaler-quality" && i + 1 < argc) {
            if (!render::parse_upscaler_quality(argv[++i], opts.upscaler_quality)) {
                std::fprintf(stderr, "Invalid --upscaler-quality value\n");
                return false;
            }
            opts.upscaler_quality_specified = true;
        } else if (arg == "--upscaler-sharpness" && i + 1 < argc) {
            char* endp = nullptr;
            const double v = std::strtod(argv[++i], &endp);
            if (endp == argv[i] || *endp != '\0' || !std::isfinite(v) || v < 0.0 || v > 1.0) {
                std::fprintf(stderr, "Invalid --upscaler-sharpness value (expected 0.0..1.0)\n");
                return false;
            }
            opts.upscaler_sharpness = static_cast<float>(v);
            opts.upscaler_sharpness_specified = true;
        } else if (arg == "--upscaler-cb-threshold" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.upscaler_cb_threshold) || opts.upscaler_cb_threshold == 0u) {
                std::fprintf(stderr, "Invalid --upscaler-cb-threshold value (expected integer >= 1)\n");
                return false;
            }
        } else if (arg == "--plugin" && i + 1 < argc) {
            opts.extra_plugin_paths.emplace_back(argv[++i]);
        } else if (arg == "--p3-all") {
            opts.p3_all = true;
            opts.nextgen = true;
        } else if (arg == "--multiplayer-test") {
            opts.multiplayer_test = true;
        } else if (arg == "--mp-scale-load") {
            opts.multiplayer_test = true;
            opts.mp_scale_load = true;
        } else if (arg == "--mp-clients" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.mp_scale_clients) || opts.mp_scale_clients == 0u || opts.mp_scale_clients > 256u) {
                std::fprintf(stderr, "Invalid --mp-clients value (expected 1..256)\n");
                return false;
            }
            opts.multiplayer_test = true;
            opts.mp_scale_load = true;
        } else if ((arg == "--net-profile" || arg == "--profile") && i + 1 < argc) {
            if (!network::parse_impairment_preset(argv[++i], opts.net_profile)) {
                std::fprintf(stderr, "Invalid --net-profile value (expected none|lan|wifi|mobile_4g|hostile|blackout_3s)\n");
                return false;
            }
            opts.net_profile_specified = true;
        } else if (arg == "--no-plugin") {
            opts.no_plugin = true;
        } else if (arg == "--no-intro") {
            opts.no_intro = true;
        } else if (arg == "--no-level2") {
            opts.no_level2 = true;
        } else if (arg == "--verify-save-reload") {
            opts.verify_save_reload = true;
        } else if (arg == "--verify-pause-menu") {
            opts.verify_pause_menu = true;
        } else if (arg == "--fps" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.fps) || opts.fps == 0u || opts.fps > 240u) return false;
        } else if (arg == "--sim-ticks" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.sim_ticks) || opts.sim_ticks == 0u) return false;
            opts.sim_ticks_specified = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.max_frames) || opts.max_frames == 0u) return false;
            opts.frames_specified = true;
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.width) || opts.width == 0u) return false;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.height) || opts.height == 0u) return false;
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!rhi::parse_rhi_backend(argv[++i], opts.backend)) return false;
        } else if (arg == "--gpu" && i + 1 < argc) {
            auto parsed = rhi::parse_vk_device_selection(argv[++i]);
            if (!parsed) {
                std::fprintf(stderr, "Invalid --gpu selector: %s\n", parsed.error().message.c_str());
                return false;
            }
            opts.gpu_selection = *parsed;
        } else if (arg == "--scene" && i + 1 < argc) {
            opts.scene_path = argv[++i];
        } else if (arg == "--level2" && i + 1 < argc) {
            opts.level2_path = argv[++i];
        } else if (arg == "--dump-ppm" && i + 1 < argc) {
            opts.dump_ppm_path = argv[++i];
        } else if (arg == "--replay-out" && i + 1 < argc) {
            opts.replay_out_path = argv[++i];
        } else if (arg == "--replay-in" && i + 1 < argc) {
            opts.replay_in_path = argv[++i];
        } else if (arg == "--debug-trace" && i + 1 < argc) {
            opts.debug_trace_path = argv[++i];
        } else if (arg == "--debug-fault-tick" && i + 1 < argc) {
            uint32_t ft = 0u;
            if (!parse_u32(argv[++i], ft) || ft == 0u) return false;
            opts.debug_fault_tick = static_cast<uint64_t>(ft);
        } else if (arg == "--profile-trace" && i + 1 < argc) {
            opts.profile_trace_path = argv[++i];
        } else if (arg == "--save-slot" && i + 1 < argc) {
            opts.save_slot_path = argv[++i];
        } else if (arg == "--json-report" && i + 1 < argc) {
            opts.json_report_path = argv[++i];
        } else if (arg == "--cache-dir" && i + 1 < argc) {
            opts.cache_dir = argv[++i];
        } else if (arg == "--check-budget") {
            opts.check_budget = true;
        } else if (arg == "--budget-dir" && i + 1 < argc) {
            opts.budget_dir = argv[++i];
            opts.check_budget = true;
        } else if (arg == "--budget-file" && i + 1 < argc) {
            opts.budget_file = argv[++i];
            opts.check_budget = true;
        } else if (arg == "--soak-cycles" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.soak_cycles) || opts.soak_cycles == 0u) return false;
            opts.headless = true;
            opts.verify_save_reload = true;
        } else if (arg == "--soak-hours" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.soak_hours) || opts.soak_hours <= 0.0) return false;
            opts.headless = true;
            opts.verify_save_reload = true;
        } else if (arg == "--max-rss-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_rss_drift_mib) || opts.max_rss_drift_mib < 0.0) return false;
        } else if (arg == "--max-tracked-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_tracked_drift_mib) || opts.max_tracked_drift_mib < 0.0) return false;
        } else if (arg == "--max-vram-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_vram_drift_mib) || opts.max_vram_drift_mib < 0.0) return false;
        } else if (arg == "--max-p99-ratio" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_p99_ratio) || opts.max_p99_ratio < 0.0) return false;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

std::filesystem::path resolve_game_file(const std::filesystem::path& explicit_path,
                                        const std::filesystem::path& rel_path,
                                        const char* argv0) {
    if (!explicit_path.empty()) return explicit_path;
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    const auto self_exe = core::os_executable_path();
    if (!self_exe.empty() && self_exe.has_parent_path()) {
        candidates.push_back(self_exe.parent_path() / rel_path);
        candidates.push_back(self_exe.parent_path().parent_path() / rel_path);
    }
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path p(argv0);
        if (p.has_parent_path()) {
            candidates.push_back(p.parent_path() / rel_path);
        }
    }
    candidates.push_back(rel_path);
#ifdef AETHER_CITADEL_SOURCE_DIR
    candidates.push_back(std::filesystem::path(AETHER_CITADEL_SOURCE_DIR) / rel_path);
#endif
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
            return c;
        }
    }
    return candidates.front();
}

std::filesystem::path resolve_game_plugin(const char* argv0) {
#ifdef AETHER_GAME_PLUGIN_NAME
    const std::string fname(AETHER_GAME_PLUGIN_NAME);
#else
    const std::string fname =
        std::string("libaether_game_plugin") + std::string(core::os_shared_library_extension());
#endif
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    const auto self_exe = core::os_executable_path();
    if (!self_exe.empty() && self_exe.has_parent_path()) {
        candidates.push_back(self_exe.parent_path() / "plugins" / fname);
        candidates.push_back(self_exe.parent_path() / fname);
    }
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path p(argv0);
        if (p.has_parent_path()) {
            candidates.push_back(p.parent_path() / "plugins" / fname);
            candidates.push_back(p.parent_path() / fname);
        }
    }
    candidates.push_back(std::filesystem::path("plugins") / fname);
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
            return c;
        }
    }
    return {};
}

// Augments guardian.glb's 10-joint upper-body rig in memory with 6 articulated biped leg joints
// (HipL/KneeL/FootL, HipR/KneeR/FootR) + procedural stride curves without modifying guardian.glb on disk.
animation::SkinnedMeshAsset build_aether_hero_biped_asset(const animation::SkinnedMeshAsset& src) {
    animation::SkinnedMeshAsset dst = src;
    if (dst.skeleton.find_joint("FootL") >= 0 && dst.skeleton.find_joint("FootR") >= 0) {
        return dst;
    }
    const int32_t pelvis_idx = dst.skeleton.find_joint("Pelvis");
    const int32_t leg_parent = (pelvis_idx >= 0) ? pelvis_idx : 0;

    std::vector<animation::PoseTrs> rest_pose(dst.skeleton.joint_count());
    dst.skeleton.fill_rest_pose(rest_pose);
    std::vector<Mat4> rest_globals(dst.skeleton.joint_count(), Mat4::identity());
    animation::compute_global_transforms(dst.skeleton, rest_pose, rest_globals);
    const Vec3 pelvis_world = Vec3(rest_globals[static_cast<size_t>(leg_parent)].cols[3].x,
                                   rest_globals[static_cast<size_t>(leg_parent)].cols[3].y,
                                   rest_globals[static_cast<size_t>(leg_parent)].cols[3].z);

    auto add_joint = [&](const char* name, int32_t parent, Vec3 local_pos, Vec3 parent_world) -> uint32_t {
        animation::Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = local_pos.to_float3();
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const Vec3 world_p = parent_world + local_pos;
        j.inverse_bind_matrix = Mat4::trs(-world_p, Quat::identity(), Vec3::one());
        const uint32_t idx = static_cast<uint32_t>(dst.skeleton.joints.size());
        dst.skeleton.joints.push_back(std::move(j));
        return idx;
    };

    const Vec3 hl_off(-0.16f, -0.05f, 0.00f);
    const Vec3 kl_off( 0.00f, -0.38f, 0.02f);
    const Vec3 fl_off( 0.00f, -0.37f, -0.02f);
    const Vec3 hr_off( 0.16f, -0.05f, 0.00f);
    const Vec3 kr_off( 0.00f, -0.38f, 0.02f);
    const Vec3 fr_off( 0.00f, -0.37f, -0.02f);

    const uint32_t hip_l  = add_joint("HipL",  leg_parent, hl_off, pelvis_world);
    const uint32_t knee_l = add_joint("KneeL", static_cast<int32_t>(hip_l),  kl_off, pelvis_world + hl_off);
    const uint32_t foot_l = add_joint("FootL", static_cast<int32_t>(knee_l), fl_off, pelvis_world + hl_off + kl_off);

    const uint32_t hip_r  = add_joint("HipR",  leg_parent, hr_off, pelvis_world);
    const uint32_t knee_r = add_joint("KneeR", static_cast<int32_t>(hip_r),  kr_off, pelvis_world + hr_off);
    const uint32_t foot_r = add_joint("FootR", static_cast<int32_t>(knee_r), fr_off, pelvis_world + hr_off + kr_off);

    // P2 Rank 13 Control Rig secondary spring crest/cape bone + right forearm twist bone
    const int32_t head_idx = dst.skeleton.find_joint("Head");
    const int32_t crest_parent = (head_idx >= 0) ? head_idx : leg_parent;
    const Vec3 crest_parent_w = Vec3(rest_globals[static_cast<size_t>(crest_parent)].cols[3].x,
                                     rest_globals[static_cast<size_t>(crest_parent)].cols[3].y,
                                     rest_globals[static_cast<size_t>(crest_parent)].cols[3].z);
    const Vec3 crest_root_off(0.0f, 0.14f, -0.14f);
    const Vec3 crest_tip_off(0.0f, -0.34f, -0.18f);
    const uint32_t crest_root = add_joint("CrestRoot", crest_parent, crest_root_off, crest_parent_w);
    (void)add_joint("CrestTip", static_cast<int32_t>(crest_root), crest_tip_off, crest_parent_w + crest_root_off);

    const int32_t elbow_r_idx = dst.skeleton.find_joint("ElbowR");
    if (elbow_r_idx >= 0) {
        const Vec3 er_w = Vec3(rest_globals[static_cast<size_t>(elbow_r_idx)].cols[3].x,
                               rest_globals[static_cast<size_t>(elbow_r_idx)].cols[3].y,
                               rest_globals[static_cast<size_t>(elbow_r_idx)].cols[3].z);
        (void)add_joint("ForearmTwistR", elbow_r_idx, Vec3(0.14f, 0.0f, 0.0f), er_w);
    }

    for (animation::SkinnedVertex& sv : dst.skinned_vertices) {
        const float px = sv.base.pos[0];
        const float py = sv.base.pos[1];
        if (py < -0.15f) {
            const bool is_left = (px < 0.0f);
            const uint16_t j_hip  = static_cast<uint16_t>(is_left ? hip_l  : hip_r);
            const uint16_t j_knee = static_cast<uint16_t>(is_left ? knee_l : knee_r);
            const uint16_t j_foot = static_cast<uint16_t>(is_left ? foot_l : foot_r);
            if (py > -0.50f) {
                sv.joints[0] = j_hip;  sv.weights[0] = 0.85f;
                sv.joints[1] = j_knee; sv.weights[1] = 0.15f;
            } else if (py > -0.78f) {
                sv.joints[0] = j_knee; sv.weights[0] = 0.85f;
                sv.joints[1] = j_foot; sv.weights[1] = 0.15f;
            } else {
                sv.joints[0] = j_foot; sv.weights[0] = 1.00f;
                sv.joints[1] = j_knee; sv.weights[1] = 0.00f;
            }
            sv.joints[2] = 0u; sv.weights[2] = 0.0f;
            sv.joints[3] = 0u; sv.weights[3] = 0.0f;
        }
    }

    auto add_leg_stride_tracks = [&](animation::AnimationClip& clip, float hip_amp, float knee_amp, float lat_amp) {
        const float dur = std::max(clip.duration_sec, 0.6f);
        constexpr uint32_t kSamples = 17u;
        animation::JointTrack tr_hl{}, tr_kl{}, tr_fl{}, tr_hr{}, tr_kr{}, tr_fr{};
        tr_hl.joint_index = hip_l;  tr_kl.joint_index = knee_l; tr_fl.joint_index = foot_l;
        tr_hr.joint_index = hip_r;  tr_kr.joint_index = knee_r; tr_fr.joint_index = foot_r;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(kSamples - 1u);
            const float t = u * dur;
            const float ph_l = u * kTwoPi;
            const float ph_r = ph_l + kPi;

            const float hl_pitch = hip_amp * std::sin(ph_l);
            const float kl_bend = knee_amp * std::max(0.0f, std::sin(ph_l - 0.35f));
            const float hl_roll = lat_amp * std::sin(ph_l);
            const float hr_pitch = hip_amp * std::sin(ph_r);
            const float kr_bend = knee_amp * std::max(0.0f, std::sin(ph_r - 0.35f));
            const float hr_roll = -lat_amp * std::sin(ph_r);

            tr_hl.rotations.push_back({t, Quat::from_euler_xyz(hl_pitch, 0.0f, hl_roll).normalized(), {}, {}});
            tr_kl.rotations.push_back({t, Quat::from_euler_xyz(-kl_bend, 0.0f, 0.0f).normalized(), {}, {}});
            tr_fl.rotations.push_back({t, Quat::from_euler_xyz(-hl_pitch * 0.35f + kl_bend * 0.35f, 0.0f, 0.0f).normalized(), {}, {}});
            tr_hr.rotations.push_back({t, Quat::from_euler_xyz(hr_pitch, 0.0f, hr_roll).normalized(), {}, {}});
            tr_kr.rotations.push_back({t, Quat::from_euler_xyz(-kr_bend, 0.0f, 0.0f).normalized(), {}, {}});
            tr_fr.rotations.push_back({t, Quat::from_euler_xyz(-hr_pitch * 0.35f + kr_bend * 0.35f, 0.0f, 0.0f).normalized(), {}, {}});
        }
        clip.tracks.push_back(std::move(tr_hl));
        clip.tracks.push_back(std::move(tr_kl));
        clip.tracks.push_back(std::move(tr_fl));
        clip.tracks.push_back(std::move(tr_hr));
        clip.tracks.push_back(std::move(tr_kr));
        clip.tracks.push_back(std::move(tr_fr));
        clip.sort_and_finalize();
    };

    for (animation::AnimationClip& clip : dst.clips) {
        if (clip.name == "Idle") {
            add_leg_stride_tracks(clip, 0.01f, 0.02f, 0.0f);
        } else if (clip.name == "WalkForward") {
            add_leg_stride_tracks(clip, 0.34f, 0.55f, 0.0f);
        } else if (clip.name == "RunForward") {
            add_leg_stride_tracks(clip, 0.62f, 0.95f, 0.0f);
        } else if (clip.name == "StrafeLeft") {
            add_leg_stride_tracks(clip, 0.16f, 0.35f, 0.24f);
        }
    }
    return dst;
}

std::shared_ptr<animation::MotionDatabase> build_aether_hero_motion_db(const animation::SkinnedMeshAsset& asset) {
    animation::MotionFeatureSchema schema{};
    schema.sample_rate_hz = 30.0f;
    schema.root_joint_name = "Root";
    schema.hips_joint_name = "Pelvis";
    schema.left_foot_joint_name = "FootL";
    schema.right_foot_joint_name = "FootR";
    schema.foot_plant_speed_threshold = 0.85f;
    schema.foot_plant_height_threshold = 0.14f;

    std::vector<animation::MotionClipEntry> entries;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(asset.clips.size()); ++i) {
        const std::string& nm = asset.clips[i].name;
        animation::MotionClipEntry e{};
        e.clip_index = i;
        e.looping = true;
        if (nm == "Idle") {
            e.tag_mask = animation::MotionTag_Idle;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 0.0f};
            entries.push_back(e);
        } else if (nm == "WalkForward") {
            e.tag_mask = animation::MotionTag_Walk;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 2.4f};
            entries.push_back(e);
        } else if (nm == "RunForward") {
            e.tag_mask = animation::MotionTag_Run;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 6.8f};
            entries.push_back(e);
        } else if (nm == "StrafeLeft") {
            e.tag_mask = animation::MotionTag_Strafe;
            e.synthetic_root_velocity = Float3{-2.6f, 0.0f, 0.0f};
            entries.push_back(e);
        }
    }
    auto db = std::make_shared<animation::MotionDatabase>();
    if (!entries.empty() && db->bake(asset.skeleton, asset.clips, entries, schema).has_value()) {
        return db;
    }
    return nullptr;
}

// Heterogeneous 1.35m Agile Scout skeleton (Mixamo naming, 17 joints, A-pose arms at -45 deg)
// exercised live every fixed tick against the 2.1m Guardian hero via Cross-Skeleton Retargeting.
animation::Skeleton build_aether_agile_scout_skeleton() {
    animation::Skeleton skel{};
    skel.name = "AetherAgileScout135cm";
    auto add_j = [&](const char* name, int32_t parent, Vec3 local_pos, Quat local_rot = Quat::identity()) -> int32_t {
        animation::Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = local_pos.to_float3();
        j.rest_rot = local_rot.normalized();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(skel.joints.size());
        skel.joints.push_back(std::move(j));
        return idx;
    };
    const Quat a_left = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(45.0f));
    const Quat a_right = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-45.0f));

    const int32_t hips   = add_j("mixamorig:Hips",          -1,     Vec3( 0.00f,  0.675f, 0.00f));
    const int32_t spine  = add_j("mixamorig:Spine",         hips,   Vec3( 0.00f,  0.14f,  0.00f));
    const int32_t spine1 = add_j("mixamorig:Spine1",        spine,  Vec3( 0.00f,  0.15f,  0.00f));
    const int32_t neck   = add_j("mixamorig:Neck",          spine1, Vec3( 0.00f,  0.13f,  0.00f));
    (void)                 add_j("mixamorig:Head",          neck,   Vec3( 0.00f,  0.12f,  0.00f));
    const int32_t arm_l  = add_j("mixamorig:LeftArm",       spine1, Vec3(-0.14f,  0.10f,  0.00f), a_left);
    const int32_t farm_l = add_j("mixamorig:LeftForeArm",   arm_l,  Vec3(-0.20f,  0.00f,  0.00f));
    (void)                 add_j("mixamorig:LeftHand",      farm_l, Vec3(-0.18f,  0.00f,  0.00f));
    const int32_t arm_r  = add_j("mixamorig:RightArm",      spine1, Vec3( 0.14f,  0.10f,  0.00f), a_right);
    const int32_t farm_r = add_j("mixamorig:RightForeArm",  arm_r,  Vec3( 0.20f,  0.00f,  0.00f));
    (void)                 add_j("mixamorig:RightHand",     farm_r, Vec3( 0.18f,  0.00f,  0.00f));
    const int32_t leg_l  = add_j("mixamorig:LeftUpLeg",     hips,   Vec3(-0.10f, -0.035f, 0.00f));
    const int32_t knee_l = add_j("mixamorig:LeftLeg",       leg_l,  Vec3( 0.00f, -0.32f,  0.01f));
    (void)                 add_j("mixamorig:LeftFoot",      knee_l, Vec3( 0.00f, -0.32f, -0.01f));
    const int32_t leg_r  = add_j("mixamorig:RightUpLeg",    hips,   Vec3( 0.10f, -0.035f, 0.00f));
    const int32_t knee_r = add_j("mixamorig:RightLeg",      leg_r,  Vec3( 0.00f, -0.32f,  0.01f));
    (void)                 add_j("mixamorig:RightFoot",     knee_r, Vec3( 0.00f, -0.32f, -0.01f));

    std::vector<animation::PoseTrs> rest(skel.joint_count());
    skel.fill_rest_pose(rest);
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    animation::compute_global_transforms(skel, rest, globals);
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        skel.joints[i].inverse_bind_matrix = globals[i].inverse();
    }
    return skel;
}

animation::ControlRigGraph build_aether_hero_control_rig(const animation::Skeleton& skel) {
    animation::ControlRigGraph g{};
    g.version = animation::kCurrentControlRigVersion;
    g.name = "AetherHeroControlRig";

    // 1. Multi-bone FABRIK arm/spine reach chain
    {
        animation::ControlRigNode n{};
        n.id = 1u;
        n.kind = animation::ControlRigNodeKind::FabrikIK;
        n.name = "LeftArmFabrik";
        n.weight = 0.45f;
        n.chain_bones = {"Spine", "ShoulderL", "ElbowL", "HandL"};
        n.max_swing_angles_deg = {45.0f, 75.0f, 95.0f};
        n.target_pos = Float3{-0.55f, 0.35f, 0.35f};
        n.pole_vector = Float3{-0.40f, 0.10f, -0.60f};
        n.use_pole_vector = true;
        n.tolerance = 1e-4f;
        n.max_iterations = 24u;
        g.nodes.push_back(std::move(n));
    }
    // 2. Two-Bone Analytical IK with soft-extension anti-pop
    {
        animation::ControlRigNode n{};
        n.id = 2u;
        n.kind = animation::ControlRigNodeKind::TwoBoneIK;
        n.name = "RightLegSoftIK";
        n.weight = 0.25f;
        n.root_bone = "HipR";
        n.mid_bone = "KneeR";
        n.end_bone = "FootR";
        n.target_pos = Float3{0.16f, -0.78f, 0.04f};
        n.pole_vector = Float3{0.16f, -0.40f, 0.65f};
        n.use_pole_vector = true;
        n.soft_extension_start = 0.94f;
        n.max_extension_ratio = 0.999f;
        g.nodes.push_back(std::move(n));
    }
    // 3. Weighted Multi-Bone Aim / Look-At Chain (Spine -> Head)
    {
        animation::ControlRigNode n{};
        n.id = 3u;
        n.kind = animation::ControlRigNodeKind::AimLookAt;
        n.name = "HeroFocusLookAt";
        n.weight = 0.35f;
        n.chain_bones = {"Spine", "Head"};
        n.bone_weights = {0.35f, 0.65f};
        n.target_pos = Float3{0.0f, 1.5f, 4.0f};
        n.target_in_world_space = true;
        n.aim_axis = Float3{0.0f, 0.0f, 1.0f};
        n.up_axis = Float3{0.0f, 1.0f, 0.0f};
        n.max_yaw_deg = 65.0f;
        n.max_pitch_deg = 35.0f;
        n.half_life_sec = 0.06f;
        g.nodes.push_back(std::move(n));
    }
    // 4. Deterministic Fixed-Timestep Spring Secondary Bone (CrestRoot -> CrestTip)
    if (skel.find_joint("CrestRoot") >= 0 && skel.find_joint("CrestTip") >= 0) {
        animation::ControlRigNode n{};
        n.id = 4u;
        n.kind = animation::ControlRigNodeKind::SpringSecondary;
        n.name = "HeroCrestSpring";
        n.weight = 1.0f;
        n.source_bone = "CrestRoot";
        n.child_bone = "CrestTip";
        n.stiffness = 72.0f;
        n.damping = 8.0f;
        n.gravity = Float3{0.0f, -9.81f, 0.0f};
        n.max_angle_deg = 45.0f;
        n.fixed_dt = 1.0f / 240.0f;
        n.simulate_in_world_space = true;
        g.nodes.push_back(std::move(n));
    }
    // 5. Floor / Contact Lock Node on Left Foot
    {
        animation::ControlRigNode n{};
        n.id = 5u;
        n.kind = animation::ControlRigNodeKind::FloorContactLock;
        n.name = "LeftFootContactLock";
        n.weight = 0.65f;
        n.root_bone = "HipL";
        n.mid_bone = "KneeL";
        n.end_bone = "FootL";
        n.floor_height = -0.80f;
        n.lock_threshold = 0.14f;
        n.pole_vector = Float3{-0.16f, -0.40f, 0.65f};
        n.use_pole_vector = true;
        g.nodes.push_back(std::move(n));
    }
    // 6. Forearm Twist Distribution Node
    if (skel.find_joint("HandR") >= 0 && skel.find_joint("ForearmTwistR") >= 0) {
        animation::ControlRigNode n{};
        n.id = 6u;
        n.kind = animation::ControlRigNodeKind::TwistDistribution;
        n.name = "RightForearmTwist";
        n.weight = 1.0f;
        n.source_bone = "HandR";
        n.chain_bones = {"ForearmTwistR"};
        n.twist_axis = Float3{1.0f, 0.0f, 0.0f};
        n.twist_weights = {0.5f};
        g.nodes.push_back(std::move(n));
    }
    // 7. P2 Rank 14 Motion-Warp Contextual Hand-Contact IK Node (world-space target driven by MotionWarp)
    if (skel.find_joint("ShoulderR") >= 0 && skel.find_joint("ElbowR") >= 0 && skel.find_joint("HandR") >= 0) {
        animation::ControlRigNode n{};
        n.id = 7u;
        n.kind = animation::ControlRigNodeKind::TwoBoneIK;
        n.name = "WarpHandContactIK";
        n.weight = 0.0f; // Enabled dynamically by active MotionWarp ledge/shrine hand-contact anchors
        n.root_bone = "ShoulderR";
        n.mid_bone = "ElbowR";
        n.end_bone = "HandR";
        n.target_pos = Float3{0.0f, 1.0f, 0.5f};
        n.target_in_world_space = true;
        n.pole_vector = Float3{0.5f, 0.3f, -0.6f};
        n.use_pole_vector = false;
        n.soft_extension_start = 0.94f;
        n.max_extension_ratio = 0.999f;
        g.nodes.push_back(std::move(n));
    }

    // Explicit DAG execution order
    g.edges.push_back({1u, 3u});
    if (skel.find_joint("CrestRoot") >= 0) g.edges.push_back({3u, 4u});
    g.edges.push_back({2u, 5u});
    if (skel.find_joint("ForearmTwistR") >= 0) g.edges.push_back({1u, 6u});
    if (skel.find_joint("ShoulderR") >= 0 && skel.find_joint("ElbowR") >= 0 && skel.find_joint("HandR") >= 0) {
        g.edges.push_back({3u, 7u});
    }
    return g;
}

animation::MotionWarpTrack build_aether_hero_warp_track() {
    animation::MotionWarpTrack tr{};
    tr.version = animation::kCurrentMotionWarpVersion;
    tr.name = "AetherHeroContextualWarps";
    tr.clip_index = 0u;
    tr.clip_duration_sec = 1.8f;

    // Window 0: Ledge Vault / Climb onto UpperDeck (SkewToTarget + ShortestArc + PhysicsWorld snap + Hand IK)
    {
        animation::MotionWarpWindow w{};
        w.name = "LedgeStepVault";
        w.target_name = "LedgeVault";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.5f;
        w.translation_mode = animation::WarpTranslationMode::SkewToTarget;
        w.rotation_mode = animation::WarpRotationMode::ShortestArc;
        w.max_translation_scale = 3.0f;
        w.max_warp_distance = 12.0f;
        w.enable_collision_adjust = true;
        w.abort_on_obstruction = false;
        w.snap_to_surface = true;
        w.allow_step_up_sweep = true;
        w.has_hand_ik_anchor = true;
        w.hand_ik_node_name = "WarpHandContactIK";
        tr.windows.push_back(std::move(w));
    }
    // Window 1: Dynamic Melee Gap-Closer tracking live moving Sentinel_1 (UniformScale + FaceTargetYaw)
    {
        animation::MotionWarpWindow w{};
        w.name = "SentinelStrikeWarp";
        w.target_name = "SentinelStrike";
        w.start_time_sec = 0.6f;
        w.end_time_sec = 1.1f;
        w.translation_mode = animation::WarpTranslationMode::UniformScale;
        w.rotation_mode = animation::WarpRotationMode::FaceTargetYaw;
        w.ignore_y_axis = true;
        w.max_translation_scale = 3.0f;
        w.max_warp_distance = 12.0f;
        w.enable_collision_adjust = false;
        tr.windows.push_back(std::move(w));
    }
    // Window 2: World Interactable Shrine/Pedestal Align (AdditiveOffset + FaceTargetYaw + ControlRig Hand IK)
    {
        animation::MotionWarpWindow w{};
        w.name = "ShrinePedestalAlign";
        w.target_name = "ShrinePedestal";
        w.start_time_sec = 1.2f;
        w.end_time_sec = 1.7f;
        w.translation_mode = animation::WarpTranslationMode::AdditiveOffset;
        w.rotation_mode = animation::WarpRotationMode::FaceTargetYaw;
        w.max_translation_scale = 3.0f;
        w.max_warp_distance = 16.0f;
        w.enable_collision_adjust = false;
        w.has_hand_ik_anchor = true;
        w.hand_ik_node_name = "WarpHandContactIK";
        tr.windows.push_back(std::move(w));
    }
    return tr;
}

audio::AudioClip make_synth_tone(float freq_hz, float duration_sec, float decay) {
    audio::AudioClip clip{};
    clip.sample_rate = audio::kCanonicalSampleRate;
    clip.channels = 1u;
    const uint32_t frames = static_cast<uint32_t>(
        std::max(1.0f, duration_sec * static_cast<float>(clip.sample_rate)));
    clip.frame_count = frames;
    clip.samples.resize(frames);
    for (uint32_t i = 0u; i < frames; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(clip.sample_rate);
        const float env = std::exp(-decay * t);
        clip.samples[i] = 0.55f * env * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * t);
    }
    return clip;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

struct CompletionCheck {
    std::string name;
    bool enabled = true;
    bool passed = false;
    std::string detail;
};

#if defined(STRATUM_NO_VULKAN)
// Pure-CPU runtime adapter (zero Vulkan/SDL3/GL/EGL dependencies) sharing the canonical
// Rank 6 `SimulationSession` pipeline and Rank 35 `SoftwareRhiBackend` rasterizer.
struct AetherCpuConfig {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Software;
    bool headless = true;
    bool enable_renderer = true;
    bool enable_animation = true;
    bool enable_ui = true;
    bool enable_audio = true;
    bool enable_scripts = true;
    bool enable_particles = true;
    bool enable_job_system = true;
    bool auto_step_character_controllers = false;
    bool defer_input_begin_frame = true;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::string title;
    bool nextgen = false;
    bool enable_cloth_hair = false;
    uint32_t software_render_interval = 15u; // Rasterize every Nth step
    std::filesystem::path pipeline_cache_dir;
    bool enable_pipeline_cache = true;
    std::filesystem::path scene_path;
    std::vector<std::filesystem::path> plugin_paths;
};

class AetherCpuRuntime;

struct AetherCpuHooks {
    std::function<void(AetherCpuRuntime&)> on_scene_loaded;
    std::function<void(AetherCpuRuntime&, uint64_t, float)> on_before_fixed_tick;
    std::function<void(AetherCpuRuntime&, float)> on_fixed_update;
    std::function<Status(AetherCpuRuntime&, uint64_t)> on_after_fixed_tick;
    std::function<void(AetherCpuRuntime&, float, float)> on_variable_update;
};

class AetherCpuRuntime {
public:
    AetherCpuRuntime() = default;
    ~AetherCpuRuntime() { shutdown(); }

    AetherCpuRuntime(const AetherCpuRuntime&) = delete;
    AetherCpuRuntime& operator=(const AetherCpuRuntime&) = delete;

    [[nodiscard]] Status init(const AetherCpuConfig& cfg, AetherCpuHooks hooks) {
        shutdown();
        if (!cfg.headless) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Windowed mode requires Vulkan/SDL3 build; pass --headless --backend software"));
        }
        if (cfg.backend != rhi::RhiBackendKind::Auto && cfg.backend != rhi::RhiBackendKind::Software) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Pure-CPU build only supports --backend software (or auto)"));
        }
        if (cfg.enable_renderer && (cfg.width == 0u || cfg.height == 0u)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Framebuffer dimensions must be non-zero"));
        }

        config_ = cfg;
        hooks_ = std::move(hooks);
        frames_stepped_ = 0ULL;
        sw_frames_rendered_ = 0ULL;
        sw_draw_calls_ = 0u;

        runtime::SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_audio = cfg.enable_audio;
        scfg.enable_animation = cfg.enable_animation;
        scfg.enable_ai = true;
        scfg.enable_scripts = cfg.enable_scripts;
        scfg.enable_particles = cfg.enable_particles;
        scfg.enable_cloth_hair = true;
        scfg.enable_ui = cfg.enable_ui;
        scfg.enable_job_system = cfg.enable_job_system;
        scfg.auto_step_character_controllers = cfg.auto_step_character_controllers;
        scfg.ui_width = cfg.width;
        scfg.ui_height = cfg.height;
        scfg.plugin_paths = cfg.plugin_paths;
        if (auto st = sim_.init(scfg); !st) {
            shutdown();
            return st;
        }

        if (cfg.enable_renderer) {
            rhi::RhiDeviceConfig rcfg{};
            rcfg.preferred_backend = rhi::RhiBackendKind::Software;
            rcfg.headless = true;
            rcfg.width = cfg.width;
            rcfg.height = cfg.height;
            rcfg.shadow_map_size = 256u;
            if (auto st = sw_rhi_.init(rcfg); !st) {
                shutdown();
                return st;
            }
        }

        initialized_ = true;
        if (!cfg.scene_path.empty()) {
            if (auto st = load_scene_transactional(cfg.scene_path, runtime::SceneTransitionMode::ReplaceWorld); !st) {
                shutdown();
                return st;
            }
        }
        return {};
    }

    void shutdown() noexcept {
        sw_rhi_.shutdown();
        sim_.shutdown();
        initialized_ = false;
    }

    [[nodiscard]] Status prewarm_scene_pipelines(bool /*wait_for_completion*/ = true, uint32_t /*timeout_ms*/ = 0u) {
        return {};
    }
    [[nodiscard]] rhi::PipelineHitchStats pipeline_hitch_stats() const {
        return rhi::PipelineHitchStats{};
    }

    [[nodiscard]] Status load_scene_transactional(
        const std::filesystem::path& scene_path,
        runtime::SceneTransitionMode mode = runtime::SceneTransitionMode::ReplaceWorld) {
        auto st = sim_.load_scene_transactional(scene_path, mode);
        if (!st) {
            return st;
        }
        if (sw_rhi_.is_initialized()) {
            sw_rhi_.set_ambient_color(sim_.scene_doc().settings.ambient);
        }
        if (hooks_.on_scene_loaded) {
            hooks_.on_scene_loaded(*this);
        }
        return {};
    }

    [[nodiscard]] Status load_scene_document_transactional(
        const scene::SceneDocument& doc,
        const std::filesystem::path& base_dir = {},
        runtime::SceneTransitionMode mode = runtime::SceneTransitionMode::ReplaceWorld) {
        auto st = sim_.load_scene_document_transactional(doc, base_dir, mode);
        if (!st) {
            return st;
        }
        if (sw_rhi_.is_initialized()) {
            sw_rhi_.set_ambient_color(sim_.scene_doc().settings.ambient);
        }
        if (hooks_.on_scene_loaded) {
            hooks_.on_scene_loaded(*this);
        }
        return {};
    }

    void set_before_fixed_tick_callback(
        std::function<void(AetherCpuRuntime&, uint64_t, float)> cb) noexcept {
        hooks_.on_before_fixed_tick = std::move(cb);
    }
    void set_target_tick(uint64_t target_tick) noexcept { sim_.set_target_tick(target_tick); }
    void clear_target_tick() noexcept { sim_.clear_target_tick(); }
    [[nodiscard]] std::optional<uint64_t> target_tick() const noexcept { return sim_.target_tick(); }
    [[nodiscard]] bool target_tick_reached() const noexcept { return sim_.target_tick_reached(); }
    void set_tick_budget(uint64_t additional_ticks) noexcept { sim_.set_tick_budget(additional_ticks); }
    [[nodiscard]] std::optional<uint64_t> remaining_tick_budget() const noexcept {
        return sim_.remaining_tick_budget();
    }

    [[nodiscard]] Status step_frame(float raw_dt) {
        return step_frame_impl(raw_dt, std::nullopt);
    }

    [[nodiscard]] Status step_frame_with_budget(float raw_dt, uint32_t max_ticks) {
        return step_frame_impl(raw_dt, max_ticks);
    }

    [[nodiscard]] Status step_frame_impl(float raw_dt, std::optional<uint32_t> max_ticks) {
        if (!initialized_) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "AetherCpuRuntime not initialized"));
        }
        const bool profiling_frame = core::Profiler::is_enabled();
        if (profiling_frame) {
            core::Profiler::begin_frame();
        }

        runtime::SimulationStepCallbacks cbs{};
        cbs.plugin_host_ptr = this;
        cbs.ui_width = config_.width;
        cbs.ui_height = config_.height;
        cbs.max_fixed_ticks = max_ticks;
        if (hooks_.on_before_fixed_tick) {
            cbs.on_before_fixed_tick = [this](uint64_t tick, float fixed_dt) {
                hooks_.on_before_fixed_tick(*this, tick, fixed_dt);
            };
        }
        if (hooks_.on_fixed_update) {
            cbs.on_fixed_update = [this](float fixed_dt) { hooks_.on_fixed_update(*this, fixed_dt); };
        }
        if (hooks_.on_after_fixed_tick) {
            cbs.on_after_fixed_tick = [this](uint64_t tick) -> Status {
                return hooks_.on_after_fixed_tick(*this, tick);
            };
        }
        if (hooks_.on_variable_update) {
            cbs.on_variable_update = [this](float dt, float alpha) { hooks_.on_variable_update(*this, dt, alpha); };
        }

        auto sim_res = sim_.step_frame_simulation(raw_dt, cbs);
        if (!sim_res) {
            if (profiling_frame) core::Profiler::end_frame();
            return std::unexpected(sim_res.error());
        }

        if (config_.enable_renderer && sw_rhi_.is_initialized()) {
            if ((frames_stepped_ % static_cast<uint64_t>(std::max(1u, config_.software_render_interval))) == 0ULL) {
                auto rres = sw_rhi_.render_world(sim_.world(), sim_.assets());
                if (!rres) {
                    if (config_.defer_input_begin_frame) {
                        sim_.input().begin_frame();
                    }
                    if (profiling_frame) core::Profiler::end_frame();
                    return std::unexpected(rres.error());
                }
                ++sw_frames_rendered_;
                sw_draw_calls_ = rres->visible_draws + rres->shadow_draws;
            }
        }

        if (config_.defer_input_begin_frame) {
            sim_.input().begin_frame();
        }
        ++frames_stepped_;
        if (profiling_frame) {
            core::Profiler::end_frame();
        }
        return {};
    }

    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path) {
        if (!sw_rhi_.is_initialized()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Software RHI not initialized"));
        }
        if (auto rres = sw_rhi_.render_world(sim_.world(), sim_.assets()); !rres) {
            return std::unexpected(rres.error());
        }
        ++sw_frames_rendered_;
        return sw_rhi_.dump_ppm(out_path);
    }

    void set_rng_seed(uint64_t seed) noexcept { sim_.set_rng_seed(seed); }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return sim_.rng_seed(); }
    [[nodiscard]] uint64_t active_scene_hash() const noexcept { return sim_.active_scene_hash(); }
    void set_crowd_manager(nav::CrowdManager* c) noexcept { sim_.set_crowd_manager(c); }
    void set_navmesh(nav::NavMesh* nm) noexcept { sim_.set_navmesh(nm); }
    void set_nav_obstacle_manager(nav::NavObstacleManager* mgr) noexcept {
        sim_.set_nav_obstacle_manager(mgr);
    }
    [[nodiscard]] world::DestructionSystem& destruction() noexcept { return sim_.destruction(); }
    [[nodiscard]] const world::DestructionSystem& destruction() const noexcept {
        return sim_.destruction();
    }
    [[nodiscard]] world::EnvironmentInteractionSystem& environment_interaction() noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] const world::EnvironmentInteractionSystem& environment_interaction() const noexcept {
        return sim_.environment_interaction();
    }
    [[nodiscard]] Result<world::DestructionImpactResult> apply_destruction_impact(
        ecs::Entity entity,
        const Vec3& hit_world_pos,
        float radius_m,
        float damage,
        float blast_impulse) {
        return sim_.apply_destruction_impact(entity, hit_world_pos, radius_m, damage, blast_impulse);
    }
    void set_replay_recorder(runtime::ReplayRecorder* rec) noexcept { sim_.set_replay_recorder(rec); }
    [[nodiscard]] runtime::ReplayRecorder* replay_recorder() noexcept { return sim_.replay_recorder(); }
    void set_replay_player(runtime::ReplayPlayer* pl) noexcept { sim_.set_replay_player(pl); }
    [[nodiscard]] runtime::ReplayPlayer* replay_player() noexcept { return sim_.replay_player(); }
    [[nodiscard]] uint64_t compute_simulation_state_hash() const noexcept {
        return sim_.compute_simulation_state_hash();
    }
    [[nodiscard]] Status start_replay_recording(runtime::ReplayRecorder* rec, uint32_t ckpt = 1u) {
        return sim_.start_replay_recording(rec, ckpt);
    }
    [[nodiscard]] Status start_replay_playback(runtime::ReplayPlayer* pl) {
        return sim_.start_replay_playback(pl);
    }
    [[nodiscard]] Status verify_active_replay_complete(bool allow_empty = false) {
        return sim_.verify_active_replay_complete(allow_empty);
    }
    [[nodiscard]] runtime::GameplayDebugger& gameplay_debugger() noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] const runtime::GameplayDebugger& gameplay_debugger() const noexcept { return sim_.gameplay_debugger(); }
    [[nodiscard]] Status configure_gameplay_debugger(const runtime::GameplayDebuggerConfig& cfg) {
        return sim_.configure_gameplay_debugger(cfg);
    }
    void set_gameplay_debugger_enabled(bool enabled) noexcept { sim_.set_gameplay_debugger_enabled(enabled); }
    [[nodiscard]] bool is_gameplay_debugger_enabled() const noexcept { return sim_.is_gameplay_debugger_enabled(); }
    uint64_t record_gameplay_event(runtime::GameplayEventCategory category,
                                   ecs::Entity entity,
                                   std::string_view state_tag,
                                   std::string_view detail = {},
                                   float value_f32 = 0.0f,
                                   ecs::Entity peer = ecs::Entity::null(),
                                   std::optional<Vec3> local_pos_override = std::nullopt) {
        return sim_.record_gameplay_event(category, entity, state_tag, detail, value_f32, peer, local_pos_override);
    }
    uint64_t record_gameplay_event_named(runtime::GameplayEventCategory category,
                                         std::string_view entity_name,
                                         std::string_view state_tag,
                                         std::string_view detail = {},
                                         float value_f32 = 0.0f,
                                         std::string_view peer_name = {},
                                         WorldCoord3 world_pos = {}) {
        return sim_.record_gameplay_event_named(category, entity_name, state_tag, detail, value_f32, peer_name, world_pos);
    }
    [[nodiscard]] runtime::GameplayTrace export_gameplay_trace() const {
        return sim_.export_gameplay_trace();
    }

    [[nodiscard]] Status attach_world_partition(const std::filesystem::path& manifest_path,
                                                const runtime::WorldStreamerConfig& scfg = {}) {
        return sim_.attach_world_partition(manifest_path, scfg);
    }
    void detach_world_partition() noexcept { sim_.detach_world_partition(); }

    [[nodiscard]] Status load_sequence(const std::filesystem::path& p, std::string uri = {}) {
        return sim_.load_sequence(p, std::move(uri));
    }
    [[nodiscard]] Status play_sequence(bool restart = true) { return sim_.play_sequence(restart); }
    void set_sequence_event_callback(std::function<void(const scene::EventCueKey&)> cb) noexcept {
        sim_.set_sequence_event_callback(std::move(cb));
    }
    void trigger_particle_burst(ecs::Entity e, uint32_t count) { sim_.trigger_particle_burst(e, count); }

    [[nodiscard]] Result<scene::SaveGameData> capture_save_data(
        const scene::SaveCustomBag& bag = {}) const {
        return sim_.capture_save_data(bag);
    }
    [[nodiscard]] Result<scene::SaveRestoreResult> apply_save_data(
        const scene::SaveGameData& save,
        scene::SaveCustomBag* out_bag = nullptr) {
        return sim_.apply_save_data(save, out_bag);
    }
    [[nodiscard]] Result<scene::SaveWriteResult> save_to_slot(
        const std::filesystem::path& path,
        const scene::SaveCustomBag& bag = {},
        scene::SaveFormat format = scene::SaveFormat::Binary,
        bool rotate_backup = true) const {
        return sim_.save_to_slot(path, bag, format, rotate_backup);
    }
    [[nodiscard]] Result<scene::SaveRestoreResult> load_from_slot(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_bag = nullptr) {
        return sim_.load_from_slot(path, out_bag);
    }
    [[nodiscard]] Result<scene::SaveFallbackLoadResult> load_from_slot_with_fallback(
        const std::filesystem::path& path,
        scene::SaveCustomBag* out_bag = nullptr) {
        return sim_.load_from_slot_with_fallback(path, out_bag);
    }

    [[nodiscard]] runtime::SimulationClock& clock() noexcept { return sim_.clock(); }
    [[nodiscard]] runtime::FixedStepInputBuffer& input_buffer() noexcept { return sim_.input_buffer(); }
    [[nodiscard]] platform::InputSystem& input() noexcept { return sim_.input(); }
    [[nodiscard]] assets::AssetRegistry& assets() noexcept { return sim_.assets(); }
    [[nodiscard]] ecs::World& world() noexcept { return sim_.world(); }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return sim_.physics(); }
    [[nodiscard]] particles::ParticleSystemCpu& particles() noexcept { return sim_.particles(); }
    [[nodiscard]] animation::AnimationSystemCpu* animation() noexcept { return sim_.animation(); }
    [[nodiscard]] ai::AiSystem* ai() noexcept { return sim_.ai(); }
    [[nodiscard]] audio::AudioSystem* audio() noexcept { return sim_.audio(); }
    [[nodiscard]] scripting::ScriptSystem* scripts() noexcept { return sim_.scripts(); }
    [[nodiscard]] ui::UiContext* ui_context() noexcept { return sim_.ui_context(); }
    [[nodiscard]] ui::UiContext& ui() noexcept { return sim_.ui(); }
    [[nodiscard]] runtime::WorldStreamer* world_streamer() noexcept { return sim_.world_streamer(); }
    [[nodiscard]] runtime::SequencePlayer& sequence_player() noexcept { return sim_.sequence_player(); }
    [[nodiscard]] plugin::PluginManager& plugin_manager() noexcept { return sim_.plugin_manager(); }
    [[nodiscard]] core::JobSystem* job_system() noexcept { return sim_.job_system(); }
    [[nodiscard]] scene::SceneDocument& scene_doc() noexcept { return sim_.scene_doc(); }
    [[nodiscard]] scene::EntityMap& entity_map() noexcept { return sim_.entity_map(); }
    [[nodiscard]] uint64_t software_frames_rendered() const noexcept { return sw_frames_rendered_; }
    // Same contracts as EngineRuntime.
    [[nodiscard]] uint64_t rendered_frame_count() const noexcept { return sw_frames_rendered_; }
    [[nodiscard]] uint32_t rendered_draw_calls() const noexcept { return sw_draw_calls_; }

private:
    AetherCpuConfig config_{};
    AetherCpuHooks hooks_{};
    runtime::SimulationSession sim_{};
    rhi::SoftwareRhiBackend sw_rhi_{};
    uint64_t frames_stepped_ = 0ULL;
    uint64_t sw_frames_rendered_ = 0ULL;
    uint32_t sw_draw_calls_ = 0u;
    bool initialized_ = false;
};

using ActiveRuntime = AetherCpuRuntime;
using ActiveRuntimeConfig = AetherCpuConfig;
using ActiveRuntimeHooks = AetherCpuHooks;
#else
using ActiveRuntime = runtime::EngineRuntime;
using ActiveRuntimeConfig = runtime::RuntimeConfig;
using ActiveRuntimeHooks = runtime::RuntimeHooks;
#endif

} // namespace

int main(int argc, char** argv) {
    GameOptions opts{};
    bool help_requested = false;
    if (!parse_cli(argc, argv, opts, help_requested)) {
        print_usage(argv[0]);
        return 1;
    }
    if (help_requested) {
        print_usage(argv[0]);
        return 0;
    }

    const std::filesystem::path level1_path = resolve_game_file(
        opts.scene_path, std::filesystem::path("scenes") / "level1_courtyard.stscene", argv[0]);
    const std::filesystem::path level2_path = resolve_game_file(
        opts.level2_path, std::filesystem::path("scenes") / "level2_sanctum.stscene", argv[0]);

    core::log_info("AetherCitadel", "Starting Aether Citadel: Relic Run (Level 1: {})",
                   level1_path.string());

    // Final telemetry summary variables (populated before teardown so live_bytes==0 is checked cleanly)
    bool victory = false;
    uint32_t relics_collected = 0u;
    uint32_t triggers_fired = 0u;
    uint32_t level_transitions = 0u;
    uint32_t current_level = 1u;
    bool stairs_climbed = false;
    bool platform_carried = false;
    bool ccd_hit = false;
    bool hinge_moved = false;
    bool save_ok = false;
    bool bak_fallback_ok = false;
    bool pause_menu_ok = false;
    bool bad_reload_preserved = false;
    bool replay_ok = true;
    uint32_t local_lights = 0u;
    float player_disp = 0.0f;
    float root_motion_dist = 0.0f;
    float ik2_err = 0.0f;
    float fabrik_err = 0.0f;
    uint32_t anim_events = 0u;
    uint32_t audio_voices = 0u;
    std::string anim_state = "none";
    // Rank 8 Motion Matching, Inertialization & Procedural IK telemetry
    uint32_t mm_searches = 0u;
    uint32_t mm_cuts = 0u;
    float mm_pruned_pct = 0.0f;
    float mm_max_skate_mm = 0.0f;
    uint32_t inertial_cuts = 0u;
    uint32_t foot_ik_grounded_ticks = 0u;
    float foot_ik_max_pelvis_drop = 0.0f;
    float aim_ik_max_yaw_deg = 0.0f;
    uint32_t hand_ik_engaged_ticks = 0u;
    float hand_ik_min_err = 99.0f;
    // P2 Rank 13 Cross-Skeleton Retargeting & Control Rig telemetry
    uint32_t retarget_ticks = 0u;
    uint32_t retarget_bones = 0u;
    float retarget_height_scale = 0.0f;
    bool retarget_clip_ok = false;
    uint32_t crig_eval_ticks = 0u;
    uint64_t crig_spring_steps = 0ULL;
    float crig_spring_max_deg = 0.0f;
    float crig_fabrik_min_err = 99.0f;
    uint32_t crig_floor_lock_ticks = 0u;
    // P2 Rank 14 Motion Warping & Contextual Character Interaction telemetry
    bool mw_track_ok = false;
    uint32_t mw_warp_ticks = 0u;
    uint32_t mw_ledge_snaps = 0u;
    uint32_t mw_melee_warps = 0u;
    uint32_t mw_shrine_warps = 0u;
    uint32_t mw_hand_ik_syncs = 0u;
    bool mw_paired_ok = false;
    float mw_paired_err_mm = 99.0f;
    uint32_t nav_polys = 0u;
    bool nav_detour = false;
    // P2 Rank 17 Destruction & Environmental Interaction telemetry
    uint32_t destr_chunks_fractured = 0u;
    uint32_t destr_chunks_collapsed = 0u;
    uint32_t destr_debris_spawned = 0u;
    bool destr_nav_breached = false;
    uint32_t destr_foliage_bends = 0u;
    uint32_t destr_ripples_emitted = 0u;
    float destr_max_bend = 0.0f;
    float destr_max_ripple_mm = 0.0f;
    uint32_t crowd_agents = 0u;
    float crowd_min_clear = 99.0f;
    uint32_t particles_alive = 0u;
    uint64_t sub_emits = 0ULL;
    uint32_t ribbon_verts = 0u;
    // P2 Rank 18 data-driven .stvfx multi-stage graph telemetry
    uint32_t vfx_stages = 0u;
    uint32_t vfx_curl_alive = 0u;
    uint64_t vfx_collisions = 0ULL;
    uint64_t vfx_sub_emits = 0ULL;
    uint32_t vfx_ribbon_verts = 0u;
    uint32_t vfx_mesh_alive = 0u;
    uint64_t prof_frames = 0ULL;
    size_t prof_cpu_zones = 0u;
    uint64_t prof_gpu_spans = 0ULL;
    uint32_t terrain_chunks = 0u;
    float terrain_height = 0.0f;
    uint32_t foliage_layers = 0u;
    uint32_t foliage_instances = 0u;
    uint32_t stream_loaded = 0u;
    uint32_t stream_hlod = 0u;
    uint64_t stream_migrations = 0ULL;
    uint32_t residency_resident = 0u;
    uint64_t residency_cpu_bytes = 0ULL;
    uint64_t residency_evictions = 0ULL;
    uint64_t residency_reloads = 0ULL;
    size_t custom_mats = 0u;
    uint32_t custom_mat_draws = 0u;
    size_t ai_agents = 0u;
    size_t ai_alerts = 0u;
    uint64_t ai_stimuli = 0ULL;
    uint32_t seq_cues = 0u;
    bool seq_cam_restored = false;
    size_t plugins_loaded = 0u;
    uint64_t plugin_ticks = 0ULL;
    uint64_t plugin_bt_calls = 0ULL;
    uint64_t plugin_score = 0ULL;
    uint64_t total_fixed_ticks = 0ULL;
    uint64_t expected_target_ticks = 0ULL;
    uint64_t final_state_hash = 0ULL;

    // P3 (Ranks 26-35) telemetry accumulators across Level 1 + Level 2
    bool ddgi_on = false;
    uint32_t ddgi_probes = 0u;
    bool vgeo_on = false;
    bool vgeo_mesh_shader = false;
    uint32_t vgeo_clusters = 0u;
    bool vt_on = false;
    uint32_t vt_resident = 0u;
    double vt_vram_mb = 0.0;
    bool rt_on = false;
    uint32_t rt_blas = 0u;
    uint32_t rt_tlas = 0u;
    uint32_t rt_refits = 0u;
    bool rt_gi_on = false;
    bool up_on = false;
    std::string up_requested = "off";
    std::string up_backend = "none";
    bool up_fallback = false;
    std::string up_quality = "quality";
    uint32_t up_rw = 0u;
    uint32_t up_rh = 0u;
    uint32_t up_dw = 0u;
    uint32_t up_dh = 0u;
    float up_lod_bias = 0.0f;
    uint32_t up_jitter_phases = 0u;
    float up_sharpness = 0.35f;
    uint64_t up_camera_cut_resets = 0ULL;
    uint64_t up_dispatch_failures = 0ULL;
    uint32_t up_consecutive_failures = 0u;
    uint64_t up_recovery_fallbacks = 0ULL;
    uint64_t up_history_resets = 0ULL;
    uint32_t up_cb_threshold = 1u;
    bool up_cb_tripped = false;
    std::string up_last_error_code;
    std::string up_last_error_message;
    std::string up_fallback_reason;
    bool up_ngx_detected = false;
    bool up_dlss_supported = false;
    bool up_fsr_detected = false;
    bool up_fsr_supported = false;
    bool up_xess_detected = false;
    bool up_xess_supported = false;
    std::string up_probe_detail;
    bool ch_on = false;
    uint32_t ch_cloth_verts = 0u;
    uint32_t ch_hair_strands = 0u;
    bool atmo_on = false;
    bool clouds_on = false;
    network::DedicatedServerStats mp_final_stats{};
    network::ImpairmentTelemetry mp_impair_telem{};
    uint64_t mp_combat_hits_verified = 0ULL;
    uint64_t mp_combat_hits_rejected = 0ULL;
    bool mp_combat_false_positive = false;
    std::optional<network::NetScaleLoadReport> mp_scale_report;
    uint64_t mp_dropped_ticks = 0ULL;
    size_t bp_scripts = 0u;
    float bp_charge = 0.0f;
    bool bp_unlocked = false;
#if defined(STRATUM_NO_VULKAN)
    std::string active_backend_name = (opts.backend == rhi::RhiBackendKind::Auto)
        ? std::string("software")
        : std::string(rhi::to_string(opts.backend));
#else
    std::string active_backend_name = (opts.backend == rhi::RhiBackendKind::Auto)
        ? std::string("vulkan")
        : std::string(rhi::to_string(opts.backend));
#endif
    std::string shader_dir_str;
    std::string shader_dir_source = "none";
    uint32_t external_shaders_loaded = 0u;
    std::string gpu_device_name = "Software Rasterizer";
    uint32_t gpu_vendor_id = 0u;
    uint32_t gpu_device_id = 0u;
    std::vector<double> perf_frame_times_ms;
    std::vector<double> perf_gpu_times_ms;
    double perf_peak_ram_mib = 0.0;
    double perf_peak_vram_mib = 0.0;
    uint32_t perf_max_draw_calls = 0u;
    const bool soak_mode = (opts.soak_cycles > 0u || opts.soak_hours > 0.0);
    uint32_t soak_cycles_completed = 0u;
    uint64_t soak_cumulative_ticks = 0ULL;
    uint64_t soak_save_cycles_total = 0ULL;
    uint64_t soak_stream_loads_total = 0ULL;
    uint64_t soak_stream_unloads_total = 0ULL;
    bool soak_aborted_rss = false;
    std::vector<runtime::SoakSamplePoint> soak_samples;
    const auto soak_wall_t0 = std::chrono::steady_clock::now();
    std::string gpu_driver_str = "Stratum CPU Software RHI";
    uint64_t gpu_dedicated_vram_bytes = 0ULL;
    bool vk_validation_enabled = false;
    bool vk_sync_validation_enabled = false;
    uint64_t vk_validation_errors = 0ULL;
    uint64_t vk_sync_errors = 0ULL;
    rhi::PipelineHitchStats pipeline_hitch_stats{};
    bool pipeline_cache_warm = false;
    uint64_t pipeline_cache_bytes = 0ULL;
    rhi::HardwareFeatureReport hw_feature_report =
        rhi::make_non_vulkan_feature_report(active_backend_name);
    std::string runtime_error_msg;

    const bool enable_profiler = !opts.profile_trace_path.empty();

    {
        struct ProfilerGuard {
            bool active = false;
            ~ProfilerGuard() {
                if (active) {
                    core::Profiler::set_enabled(false);
                    core::Profiler::clear();
                }
            }
        } prof_guard{enable_profiler};

        if (enable_profiler) {
            core::Profiler::clear();
            core::Profiler::set_enabled(true);
            core::Profiler::set_thread_name("AetherMain");
        }

        ActiveRuntime rt;
        ActiveRuntimeConfig cfg{};
        cfg.headless = opts.headless;
        cfg.enable_renderer = true;
        cfg.enable_animation = true;
        cfg.enable_ui = true;
        cfg.enable_audio = true;
        cfg.enable_scripts = true;
        cfg.enable_particles = true;
        cfg.enable_job_system = true;
        cfg.auto_step_character_controllers = false;
        cfg.defer_input_begin_frame = true;
        cfg.width = opts.width;
        cfg.height = opts.height;
        cfg.pipeline_cache_dir = opts.cache_dir;
        cfg.enable_pipeline_cache = true;
        cfg.title = opts.p3_all ? "Aether Citadel: Relic Run (P3 Edition)" : "Aether Citadel: Relic Run";
#if defined(STRATUM_NO_VULKAN)
        if (!opts.gpu_selection.is_empty()) {
            std::fprintf(stderr, "Vulkan GPU selector '--gpu %s' is unavailable in CPU-only build\n",
                         opts.gpu_selection.describe().c_str());
            return 1;
        }
        cfg.backend = (opts.backend == rhi::RhiBackendKind::Auto)
            ? rhi::RhiBackendKind::Software
            : opts.backend;
        cfg.nextgen = opts.nextgen;
        cfg.enable_cloth_hair = opts.p3_all;
        if (opts.check_budget) {
            cfg.software_render_interval = 1u; // a budget run has to draw every frame it is judged on
        }
#else
        cfg.backend = opts.backend;
        cfg.device_selection = opts.gpu_selection;
        cfg.nextgen = opts.nextgen;
        if (opts.p3_all) {
            cfg.enable_ddgi = true;
            cfg.enable_virtual_geometry = true;
            cfg.prefer_mesh_shaders = true;
            cfg.enable_virtual_texturing = true;
            cfg.enable_ray_tracing = true;
            cfg.rt_shadows = true;
            cfg.rt_reflections = true;
            cfg.rt_gi = true;
            cfg.enable_upscaling = true;
            cfg.upscaler_backend = render::UpscalerBackend::Auto;
            cfg.upscaler_quality = render::UpscalerQuality::Quality;
            cfg.upscaler_sharpness = 0.35f;
            cfg.enable_cloth_hair = true;
            cfg.enable_atmosphere = true;
            cfg.enable_volumetric_clouds = true;
        }
        if (opts.upscaler_specified) {
            cfg.enable_upscaling = opts.upscaler_enabled;
            cfg.upscaler_backend = opts.upscaler_backend;
            if (opts.upscaler_enabled) {
                cfg.nextgen = true;
            }
        }
        if (opts.upscaler_quality_specified) {
            cfg.upscaler_quality = opts.upscaler_quality;
        }
        if (opts.upscaler_sharpness_specified) {
            cfg.upscaler_sharpness = opts.upscaler_sharpness;
        }
        cfg.upscaler_circuit_breaker_threshold = std::max(opts.upscaler_cb_threshold, 1u);
#endif
        if (!opts.no_plugin) {
            cfg.scene_path = level1_path;
            const std::filesystem::path pp = resolve_game_plugin(argv[0]);
            if (!pp.empty()) {
                cfg.plugin_paths.push_back(pp);
            }
        }
        for (const auto& extra_p : opts.extra_plugin_paths) {
            cfg.plugin_paths.push_back(extra_p);
        }

        auto load_game_scene = [&](ActiveRuntime& r, const std::filesystem::path& spath) -> Status {
            Status st{};
            if (!opts.no_plugin) {
                st = r.load_scene_transactional(spath, runtime::SceneTransitionMode::ReplaceWorld);
            } else {
                auto doc_res = scene::load_stscene(spath);
                if (!doc_res) {
                    return std::unexpected(doc_res.error());
                }
                scene::SceneDocument doc = std::move(*doc_res);
                for (scene::SceneEntity& se : doc.entities) {
                    if (!se.material_graph_uri.empty()) {
                        se.material_graph_uri.clear();
                    }
                }
                for (scene::ScenePrefabInstance& pi : doc.prefab_instances) {
                    if (ends_with(pi.prefab_uri, "aether_relic_variant.stprefab")) {
                        const size_t pos = pi.prefab_uri.rfind("aether_relic_variant.stprefab");
                        pi.prefab_uri.replace(pos, std::string("aether_relic_variant.stprefab").size(),
                                              "base_relic.stprefab");
                    }
                }
                st = r.load_scene_document_transactional(
                    doc, spath.parent_path(), runtime::SceneTransitionMode::ReplaceWorld);
            }
            if (st) {
                (void)r.prewarm_scene_pipelines(true, 0u);
            }
            return st;
        };

        // Active scene entities & gameplay controllers
        ecs::Entity player_ent = ecs::Entity::null();
        ecs::Entity platform_ent = ecs::Entity::null();
        ecs::Entity hinge_post_ent = ecs::Entity::null();
        ecs::Entity hinge_gate_ent = ecs::Entity::null();
        ecs::Entity ccd_orb_ent = ecs::Entity::null();
        ecs::Entity pickup_vfx_ent = ecs::Entity::null();
        ecs::Entity citadel_vfx_ent = ecs::Entity::null();
        ecs::Entity victory_vfx_ent = ecs::Entity::null();
        ecs::Entity portal_pedestal_ent = ecs::Entity::null();
        ecs::Entity courtyard_barricade_ent = ecs::Entity::null();
        ecs::Entity courtyard_water_ent = ecs::Entity::null();
        uint64_t courtyard_water_mesh_id = 0ULL;
        const Float3 courtyard_water_center{-2.4f, 0.04f, -0.35f};
        const Float2 courtyard_water_half_extents{1.9f, 1.1f};
        float nav_straight_len = 0.0f;
        bool barricade_breached = false;
        ecs::Entity hero_cape_ent = ecs::Entity::null();
        ecs::Entity hero_hair_ent = ecs::Entity::null();
        ecs::Entity aether_sky_ent = ecs::Entity::null();
        physics::JointHandle hinge_joint = physics::kInvalidJoint;

        // Rank 33 Sharded DedicatedServer for --multiplayer-test
        network::DedicatedServer mp_server;
        float mp_tick_accum = 0.0f;
        bool mp_initialized = false;
        Quat hinge_initial_rot = Quat::identity();

        physics::CharacterController cc;
        Vec3 start_pos = Vec3::zero();
        Vec3 last_pos = Vec3::zero();
        Vec3 platform_origin = Vec3::zero();
        float platform_phase_sec = 0.0f;
        bool ccd_orb_fired = false;
        bool portal_triggered = false;
        bool pause_menu_open = false;
        bool pause_resume_clicked = false;
        float hero_hp = 100.0f;
        float hero_energy = 100.0f;
        int64_t game_score = 0;
        std::unordered_set<std::string> collected_relic_names;

        audio::ClipId footstep_clip_id = 0u;
        audio::ClipId chime_clip_id = 0u;
        audio::ClipId horn_clip_id = 0u;
        audio::ClipId victory_clip_id = 0u;

        size_t ik2_idx = SIZE_MAX;
        size_t fabrik_idx = SIZE_MAX;
        size_t aim_ik_idx = SIZE_MAX;
        size_t hand_ik_idx = SIZE_MAX;
        std::shared_ptr<animation::MotionDatabase> hero_motion_db;
        animation::Skeleton agile_scout_skel = build_aether_agile_scout_skeleton();
        animation::CompiledRetargetMapping hero_to_scout_retarget{};
        std::vector<animation::PoseTrs> scout_pose_scratch;
        std::vector<Mat4> scout_skin_scratch;

        // UI handles (HUD + Interactive Pause Menu)
        ui::UiNodeId hud_relics_label{};
        ui::UiNodeId hud_obj_label{};
        ui::UiNodeId hud_bp_label{};
        ui::UiNodeId hud_hp_bar{};
        ui::UiNodeId hud_energy_bar{};
        ui::UiNodeId mp_topo_label{};
        ui::UiNodeId mp_handoff_label{};
        ui::UiNodeId mp_lag_label{};
        ui::UiNodeId mp_bw_label{};
        ui::UiNodeId pause_panel{};
        ui::UiNodeId pause_resume_btn{};
        ui::UiNodeId pause_save_btn{};
        ui::UiNodeId pause_quit_btn{};

        // Rank 14 Navigation + Crowd
        nav::NavMesh navmesh;
        nav::NavObstacleManager nav_obstacles;
        nav::CrowdManager crowd;
        struct SentinelBinding {
            nav::CrowdAgentHandle handle = nav::kInvalidCrowdAgent;
            ecs::Entity entity = ecs::Entity::null();
            float visual_y = 0.45f;
        };
        std::vector<SentinelBinding> sentinel_bindings;

        auto update_hud_widgets = [&](ActiveRuntime& r) {
            if (r.ui_context() == nullptr) return;
            auto& tree = r.ui().tree();
            if (auto* n = tree.get(hud_relics_label)) {
                n->text = "RELICS: " + std::to_string(relics_collected) + "/3  |  SCORE: " +
                          std::to_string(game_score);
            }
            if (auto* n = tree.get(hud_obj_label)) {
                if (victory) {
                    n->text = "VICTORY! RELICS 3/3 CLEARED";
                    n->style.text_color = ui::UiColor::from_rgba8(130, 255, 185, 255);
                } else if (current_level == 2u) {
                    n->text = "SANCTUM: CLAIM FINAL RELIC";
                    n->style.text_color = ui::UiColor::from_rgba8(140, 235, 255, 255);
                } else if (relics_collected >= 2u) {
                    n->text = "COURTYARD: ENTER SANCTUM PORTAL";
                    n->style.text_color = ui::UiColor::from_rgba8(255, 225, 130, 255);
                } else {
                    n->text = "COURTYARD: COLLECT AETHER RELICS";
                }
            }
            if (auto* n = tree.get(hud_bp_label)) {
                if (bp_unlocked || current_level == 2u) {
                    n->text = "PORTAL BLUEPRINT: UNLOCKED (100%)";
                    n->style.text_color = ui::UiColor::from_rgba8(120, 255, 175, 255);
                }
            }
            if (auto* bar = tree.get(hud_hp_bar)) {
                bar->value = std::clamp(hero_hp / 100.0f, 0.0f, 1.0f);
            }
            if (auto* bar = tree.get(hud_energy_bar)) {
                bar->value = std::clamp(hero_energy / 100.0f, 0.0f, 1.0f);
            }
        };

        auto build_ui_overlay = [&](ActiveRuntime& r) {
            if (r.ui_context() == nullptr) return;
            r.ui().clear_widgets();
            auto& tree = r.ui().tree();

            // 1. Live HUD (Nine-slice style bordered panel + SDF text + HP/Energy bars)
            const auto panel = tree.create_panel("AetherHud");
            if (auto* n = tree.get(panel)) {
                n->layout.anchor_min = {0.0f, 0.0f};
                n->layout.anchor_max = {0.0f, 0.0f};
                n->layout.offset_min = {14.0f, 14.0f};
                n->layout.size = {430.0f, 130.0f};
                n->layout.padding = ui::UiEdges::all(10.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 4.0f;
                n->style.bg_color = ui::UiColor::from_rgba8(12, 18, 32, 220);
                n->style.border_color = ui::UiColor::from_rgba8(72, 200, 255, 235);
                n->style.border_width = 2.0f;
            }
            const auto title = tree.create_label(
                "HudTitle",
                opts.p3_all ? "AETHER CITADEL: RELIC RUN (P3)" : "AETHER CITADEL: RELIC RUN",
                14.0f, panel);
            if (auto* n = tree.get(title)) {
                n->style.text_color = ui::UiColor::from_rgba8(248, 224, 128, 255);
            }
            hud_relics_label = tree.create_label("HudRelics", "RELICS: 0/3  |  SCORE: 0", 12.0f, panel);
            if (auto* n = tree.get(hud_relics_label)) {
                n->style.text_color = ui::UiColor::from_rgba8(165, 240, 255, 255);
            }
            hud_obj_label = tree.create_label("HudObjective", "COURTYARD: COLLECT AETHER RELICS", 11.0f, panel);
            if (auto* n = tree.get(hud_obj_label)) {
                n->style.text_color = ui::UiColor::from_rgba8(205, 230, 255, 255);
            }
            hud_bp_label = tree.create_label("HudBp", "PORTAL BLUEPRINT: CHARGING (0%)", 10.5f, panel);
            if (auto* n = tree.get(hud_bp_label)) {
                n->style.text_color = ui::UiColor::from_rgba8(150, 240, 210, 255);
            }
            hud_hp_bar = tree.create_progress_bar("HudHpBar", 1.0f, panel);
            if (auto* n = tree.get(hud_hp_bar)) {
                n->layout.size = {400.0f, 10.0f};
                n->style.fill_color = ui::UiColor::from_rgba8(68, 225, 138, 255);
            }
            hud_energy_bar = tree.create_progress_bar("HudEnergyBar", 1.0f, panel);
            if (auto* n = tree.get(hud_energy_bar)) {
                n->layout.size = {400.0f, 8.0f};
                n->style.fill_color = ui::UiColor::from_rgba8(64, 184, 255, 255);
            }

            if (opts.multiplayer_test) {
                const auto mp_panel = tree.create_panel("AetherMpHud");
                if (auto* n = tree.get(mp_panel)) {
                    n->layout.anchor_min = {1.0f, 0.0f};
                    n->layout.anchor_max = {1.0f, 0.0f};
                    n->layout.pivot = {1.0f, 0.0f};
                    n->layout.offset_min = {-14.0f, 14.0f};
                    n->layout.size = {360.0f, 102.0f};
                    n->layout.padding = ui::UiEdges::all(9.0f);
                    n->layout.flex_direction = ui::FlexDirection::Column;
                    n->layout.gap = 4.0f;
                    n->style.bg_color = ui::UiColor::from_rgba8(12, 20, 34, 224);
                    n->style.border_color = ui::UiColor::from_rgba8(75, 225, 185, 235);
                    n->style.border_width = 1.5f;
                }
                const auto mpt = tree.create_label("MpTitle", "SHARDED MULTIPLAYER (RANK 33)", 12.0f, mp_panel);
                if (auto* n = tree.get(mpt)) {
                    n->style.text_color = ui::UiColor::from_rgba8(248, 224, 128, 255);
                }
                mp_topo_label = tree.create_label("MpTopo", "SHARDS: 4 | BOTS: 16 | ENTS: 128", 10.5f, mp_panel);
                mp_handoff_label = tree.create_label("MpHandoff", "HANDOFFS: 0 (0 DROP)", 10.5f, mp_panel);
                mp_lag_label = tree.create_label("MpLag", "LAG-COMP (100ms RTT): 0/0 HITS", 10.5f, mp_panel);
                mp_bw_label = tree.create_label("MpBw", "BW: 0.0/0.0 <= 64.0 kbps [OK]", 10.5f, mp_panel);
                for (ui::UiNodeId id : {mp_topo_label, mp_handoff_label, mp_lag_label, mp_bw_label}) {
                    if (auto* n = tree.get(id)) {
                        n->style.text_color = ui::UiColor::from_rgba8(165, 240, 215, 255);
                    }
                }
            }

            // 2. Interactive Pause Menu (hidden during normal play; controller-navigable + unscaled tween!)
            pause_panel = tree.create_panel("PauseMenu");
            if (auto* n = tree.get(pause_panel)) {
                n->visible = false;
                n->layout.anchor_min = {0.5f, 0.5f};
                n->layout.anchor_max = {0.5f, 0.5f};
                n->layout.pivot = {0.5f, 0.5f};
                n->layout.size = {260.0f, 152.0f};
                n->layout.padding = ui::UiEdges::all(12.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 8.0f;
                n->layout.z_order = 10;
                n->style.bg_color = ui::UiColor::from_rgba8(16, 22, 38, 240);
                n->style.border_color = ui::UiColor::from_rgba8(245, 200, 96, 240);
                n->style.border_width = 2.0f;
            }
            const auto ptitle = tree.create_label("PauseTitle", "PAUSED", 16.0f, pause_panel);
            if (auto* n = tree.get(ptitle)) {
                n->style.text_color = ui::UiColor::from_rgba8(255, 226, 132, 255);
            }
            pause_resume_btn = tree.create_button("PauseResumeBtn", "Resume", pause_panel);
            pause_save_btn = tree.create_button("PauseSaveBtn", "Save Progress", pause_panel);
            pause_quit_btn = tree.create_button("PauseQuitBtn", "Quit", pause_panel);

            if (auto* b = tree.get(pause_resume_btn)) {
                b->layout.size = {220.0f, 28.0f};
                b->neighbors.down = pause_save_btn;
                b->on_click = [&](ui::UiNodeId) {
                    pause_resume_clicked = true;
                    pause_menu_open = false;
                    if (auto* pp = r.ui().tree().get(pause_panel)) {
                        pp->visible = false;
                    }
                    r.clock().set_paused(false);
                };
            }
            if (auto* b = tree.get(pause_save_btn)) {
                b->layout.size = {220.0f, 28.0f};
                b->neighbors.up = pause_resume_btn;
                b->neighbors.down = pause_quit_btn;
            }
            if (auto* b = tree.get(pause_quit_btn)) {
                b->layout.size = {220.0f, 28.0f};
                b->neighbors.up = pause_save_btn;
            }

            update_hud_widgets(r);
        };

        auto rebuild_nav_and_crowd = [&](ActiveRuntime& r) {
            r.set_crowd_manager(nullptr);
            r.set_navmesh(nullptr);
            r.set_nav_obstacle_manager(nullptr);
            crowd.clear();
            nav_obstacles.clear();
            navmesh.clear();
            sentinel_bindings.clear();

            const nav::NavGeometryInput nav_geom = nav::collect_nav_geometry(r.world(), r.assets(), true);
            nav::NavMeshConfig ncfg{};
            ncfg.cell_size = 0.5f;
            ncfg.cell_height = 0.2f;
            ncfg.agent_radius = 0.35f;
            ncfg.agent_height = 1.8f;
            ncfg.max_slope_deg = 45.0f;
            ncfg.max_climb_height = 0.45f;
            ncfg.tile_size_cells = 16;
            ncfg.bounds_min = Float3{-18.0f, -2.0f, -12.0f};
            ncfg.bounds_max = Float3{18.0f, 10.0f, 10.0f};

            if (auto st = navmesh.build(nav_geom, ncfg); st) {
                const Vec3 probe_a(-2.8f, 0.0f, -1.6f);
                const Vec3 probe_b(2.8f, 0.0f, -1.6f);
                float straight_len = 0.0f;
                if (auto p0 = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b); p0 && p0->complete) {
                    straight_len = p0->total_length;
                }
                if (current_level == 1u) {
                    nav_straight_len = straight_len;
                }

                nav::OffMeshLink shortcut{};
                shortcut.start = Vec3(-5.0f, 0.0f, -5.0f);
                shortcut.end = Vec3(5.0f, 0.0f, -5.0f);
                shortcut.radius = 0.8f;
                shortcut.cost_multiplier = 0.9f;
                shortcut.bidirectional = true;
                (void)navmesh.add_off_mesh_link(shortcut);

                (void)nav_obstacles.sync_from_ecs(navmesh, r.world());
                if (current_level == 1u) {
                    nav_polys = navmesh.total_poly_count();
                    if (auto p1 = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b); p1 && p1->complete) {
                        nav_detour = (straight_len > 1.0f && p1->total_length > straight_len + 0.35f);
                    }
                }

                r.set_navmesh(&navmesh);
                r.set_nav_obstacle_manager(&nav_obstacles);
                crowd.init(&navmesh, 32u);
                r.set_crowd_manager(&crowd);
                r.world().each<ecs::TransformComponent, ecs::NavAgentComponent>(
                    [&](ecs::Entity ent, const ecs::TransformComponent& tf, ecs::NavAgentComponent& nac) {
                        if (!nac.enabled) return;
                        nav::CrowdAgentParams ap{};
                        ap.radius = nac.radius;
                        ap.height = nac.height;
                        ap.max_speed = nac.max_speed;
                        ap.max_acceleration = nac.max_acceleration;
                        const Vec3 sp(tf.position.x, 0.0f, tf.position.z);
                        if (auto ah = crowd.add_agent(sp, ap, ent); ah) {
                            nac.agent_handle = *ah;
                            if (nac.has_target) {
                                (void)crowd.set_agent_target(*ah, Vec3(nac.target));
                            }
                            if (r.ai() && r.ai()->has_agent(ent)) {
                                r.ai()->set_agent_crowd_handle(ent, *ah);
                            }
                            sentinel_bindings.push_back(SentinelBinding{*ah, ent, tf.position.y});
                        }
                    });
                if (current_level == 1u) {
                    crowd_agents = crowd.active_agent_count();
                }
            }
        };

        auto bind_active_scene = [&](ActiveRuntime& r) {
            player_ent = ecs::Entity::null();
            platform_ent = ecs::Entity::null();
            hinge_post_ent = ecs::Entity::null();
            hinge_gate_ent = ecs::Entity::null();
            ccd_orb_ent = ecs::Entity::null();
            pickup_vfx_ent = ecs::Entity::null();
            victory_vfx_ent = ecs::Entity::null();
            portal_pedestal_ent = ecs::Entity::null();
            courtyard_barricade_ent = ecs::Entity::null();
            courtyard_water_ent = ecs::Entity::null();
            courtyard_water_mesh_id = 0ULL;
            hero_cape_ent = ecs::Entity::null();
            hero_hair_ent = ecs::Entity::null();
            aether_sky_ent = ecs::Entity::null();
            hinge_joint = physics::kInvalidJoint;
            ik2_idx = SIZE_MAX;
            fabrik_idx = SIZE_MAX;
            aim_ik_idx = SIZE_MAX;
            hand_ik_idx = SIZE_MAX;

            if (opts.multiplayer_test && !mp_initialized) {
                network::DedicatedServerConfig mcfg{};
                mcfg.use_udp = false;
                mcfg.shard_count = 4u;
                mcfg.max_clients = 32u;
                mcfg.tick_rate_hz = 20.0f;
                mcfg.client_budget_kbps = 64.0;
                mcfg.loopback_bot_count = 16u;
                mcfg.extra_world_entities = 112u;
                mcfg.worker_threads = 2u;
                mcfg.heartbeat_timeout_sec = 6.0;
                mcfg.loopback_config.base_latency_sec = 0.050; // 100ms RTT lag compensation
                mcfg.loopback_config.jitter_sec = 0.010;
                mcfg.loopback_config.drop_rate = 0.03f;
                mcfg.loopback_config.seed = 0xAE74E233ULL;
                if (opts.net_profile_specified && opts.net_profile != network::NetworkImpairmentPreset::None) {
                    mcfg.impairment_profile = network::make_impairment_profile(opts.net_profile, 0xAE74E233ULL);
                    if (mcfg.impairment_profile.blackout_duration_sec > 0.0) {
                        mcfg.heartbeat_timeout_sec = std::max(mcfg.heartbeat_timeout_sec,
                                                              mcfg.impairment_profile.blackout_duration_sec + 3.0);
                    }
                }
                if (auto mst = mp_server.init(mcfg); mst.has_value()) {
                    mp_server.run_ticks(12u);
                    mp_initialized = true;
                }
            }

            if (auto it = r.entity_map().entities.find("Player"); it != r.entity_map().entities.end()) {
                player_ent = it->second;
                if (const auto* tf = r.world().get<ecs::TransformComponent>(player_ent)) {
                    start_pos = Vec3(tf->position);
                    last_pos = start_pos;
                }
                if (const auto* comp = r.world().get<ecs::CharacterControllerComponent>(player_ent)) {
                    cc.configure(physics::CharacterControllerDesc::from_component(*comp, player_ent));
                    cc.set_position(start_pos);
                }
            }
            if (auto it = r.entity_map().entities.find("MovingPlatform"); it != r.entity_map().entities.end()) {
                platform_ent = it->second;
                if (const auto* tf = r.world().get<ecs::TransformComponent>(platform_ent)) {
                    platform_origin = Vec3(tf->position);
                }
            }
            if (auto it = r.entity_map().entities.find("HingeGatePost"); it != r.entity_map().entities.end()) {
                hinge_post_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("HingeGate"); it != r.entity_map().entities.end()) {
                hinge_gate_ent = it->second;
                if (const auto* tf = r.world().get<ecs::TransformComponent>(hinge_gate_ent)) {
                    hinge_initial_rot = tf->rotation;
                }
            }
            if (auto it = r.entity_map().entities.find("CcdOrb"); it != r.entity_map().entities.end()) {
                ccd_orb_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("RelicPickupVfx"); it != r.entity_map().entities.end()) {
                pickup_vfx_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("VictoryShrineVfx"); it != r.entity_map().entities.end()) {
                victory_vfx_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("SanctumPortalPedestal"); it != r.entity_map().entities.end()) {
                portal_pedestal_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("CourtyardBarricade"); it != r.entity_map().entities.end()) {
                courtyard_barricade_ent = it->second;
            }

            // Full P3 Scene Enrichment (--p3-all): Ranks 26-32 live together in Courtyard & Sanctum!
            if (opts.p3_all) {
                // Rank 27 Virtualized Geometry: 51.5k-tri sculpted Citadel Guardian monoliths (Mesh Shaders + Hi-Z)
                if (auto mono_id = r.assets().load_mesh("proc://monolith"); mono_id.has_value()) {
                    struct MonoPlacement {
                        const char* name;
                        Float3 pos;
                        Float3 scale;
                        Float4 color;
                    };
                    const MonoPlacement l1_monos[2] = {
                        {"GuardianMonolith_W", {-5.8f, 0.0f, -5.8f}, {0.85f, 0.90f, 0.85f}, {0.82f, 0.80f, 0.78f, 1.0f}},
                        {"GuardianMonolith_E", { 6.0f, 0.0f, -5.8f}, {0.85f, 0.90f, 0.85f}, {0.78f, 0.82f, 0.86f, 1.0f}},
                    };
                    const MonoPlacement l2_monos[2] = {
                        {"SanctumMonolith_W", {-4.8f, 0.0f, -4.4f}, {0.82f, 0.88f, 0.82f}, {0.80f, 0.82f, 0.88f, 1.0f}},
                        {"SanctumMonolith_E", { 4.8f, 0.0f, -4.4f}, {0.82f, 0.88f, 0.82f}, {0.84f, 0.80f, 0.76f, 1.0f}},
                    };
                    const auto& placements = (current_level == 1u) ? l1_monos : l2_monos;
                    for (const auto& mp : placements) {
                        const ecs::Entity me = r.world().create_entity();
                        ecs::NameComponent nc{}; nc.set_name(mp.name);
                        r.world().add_component(me, nc);
                        r.world().add_component(me, ecs::TransformComponent{
                            .position = mp.pos, .scale = mp.scale, .dirty = true
                        });
                        r.world().add_component(me, ecs::MeshRendererComponent{
                            .mesh_asset_id = *mono_id,
                            .bounds_min = {-1.0f, 0.0f, -1.0f},
                            .bounds_max = { 1.0f, 4.4f,  1.0f},
                            .visible = true,
                            .cast_shadows = true
                        });
                        r.world().add_component(me, ecs::MaterialComponent{
                            .base_color = mp.color, .metallic = 0.16f, .roughness = 0.44f
                        });
                    }
                }

                // Rank 28 8K Virtual Texturing (<= 16 MiB tile atlas) on Courtyard/Sanctum stonework & terrain
#if !defined(STRATUM_NO_VULKAN)
                if (r.renderer().is_initialized() &&
                    r.renderer().active_backend() == rhi::RhiBackendKind::Vulkan) {
                    const uint64_t vt_stone_id = assets::AssetRegistry::compute_asset_id("vt://aether_stone_runes_8k");
                    assets::ProceduralVirtualTextureSource stone_src{};
                    stone_src.virtual_width = 8192u;
                    stone_src.virtual_height = 8192u;
                    stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
                    stone_src.wrap_mode = assets::VirtualTextureWrapMode::Repeat;
                    if (r.renderer().register_procedural_virtual_texture(vt_stone_id, stone_src, 1.0f).has_value()) {
                        const char* floor_name = (current_level == 1u) ? "CourtyardFloor" : "SanctumFloor";
                        if (auto fit = r.entity_map().entities.find(floor_name); fit != r.entity_map().entities.end()) {
                            if (auto* fmat = r.world().get<ecs::MaterialComponent>(fit->second)) {
                                fmat->virtual_tex_id = vt_stone_id;
                                fmat->base_color = {0.90f, 0.92f, 0.96f, 1.0f};
                            }
                        }
                        if (current_level == 1u) {
                            for (const char* deck : {"UpperDeck", "EastLanding"}) {
                                if (auto dit = r.entity_map().entities.find(deck); dit != r.entity_map().entities.end()) {
                                    if (auto* dmat = r.world().get<ecs::MaterialComponent>(dit->second)) {
                                        dmat->virtual_tex_id = vt_stone_id;
                                    }
                                }
                            }
                        }
                    }
                    if (current_level == 1u) {
                        const uint64_t vt_land_id = assets::AssetRegistry::compute_asset_id("vt://aether_terrain_8k");
                        assets::ProceduralVirtualTextureSource land_src{};
                        land_src.virtual_width = 8192u;
                        land_src.virtual_height = 8192u;
                        land_src.pattern = assets::ProceduralVtPattern::TerrainBiomeDetail;
                        land_src.wrap_mode = assets::VirtualTextureWrapMode::Repeat;
                        if (r.renderer().register_procedural_virtual_texture(vt_land_id, land_src, 2.0f).has_value()) {
                            r.renderer().set_terrain_virtual_texture(vt_land_id, 2.0f, 0.50f);
                        }
                    }
                }
#endif

                // Rank 29 Hardware Ray Tracing: polished floor + Reflective Beacon Shield + off-screen Portal Arch
                {
                    const char* floor_name = (current_level == 1u) ? "CourtyardFloor" : "SanctumFloor";
                    if (auto fit = r.entity_map().entities.find(floor_name); fit != r.entity_map().entities.end()) {
                        if (auto* fmat = r.world().get<ecs::MaterialComponent>(fit->second)) {
                            fmat->roughness = (current_level == 1u) ? 0.16f : 0.08f;
                            fmat->metallic = (current_level == 1u) ? 0.14f : 0.22f;
                        }
                    }
                    if (auto cube_id = r.assets().load_mesh("proc://cube"); cube_id.has_value()) {
                        const ecs::Entity shield = r.world().create_entity();
                        ecs::NameComponent snc{}; snc.set_name("ReflectiveBeaconShield");
                        r.world().add_component(shield, snc);
                        r.world().add_component(shield, ecs::TransformComponent{
                            .position = (current_level == 1u) ? Float3{0.0f, 2.3f, -6.2f} : Float3{0.0f, 2.2f, -5.6f},
                            .scale = {2.0f, 3.2f, 0.18f},
                            .dirty = true
                        });
                        r.world().add_component(shield, ecs::MeshRendererComponent{
                            .mesh_asset_id = *cube_id,
                            .bounds_min = {-0.5f, -0.5f, -0.5f},
                            .bounds_max = { 0.5f,  0.5f,  0.5f},
                            .visible = true,
                            .cast_shadows = true
                        });
                        r.world().add_component(shield, ecs::MaterialComponent{
                            .base_color = {0.16f, 0.18f, 0.22f, 1.0f}, .metallic = 0.96f, .roughness = 0.025f
                        });

                        const float arch_z = (current_level == 1u) ? 18.5f : 15.0f;
                        struct ArchPart { const char* name; Float3 pos; Float3 scale; Float4 col; };
                        const ArchPart parts[3] = {
                            {"OffscreenArch_W", {-3.4f, 3.2f, arch_z}, {1.2f, 6.4f, 0.9f}, {1.0f, 0.10f, 0.72f, 1.0f}},
                            {"OffscreenArch_E", { 3.4f, 3.2f, arch_z}, {1.2f, 6.4f, 0.9f}, {0.08f, 0.90f, 1.0f, 1.0f}},
                            {"OffscreenArch_T", { 0.0f, 6.0f, arch_z}, {8.2f, 1.2f, 0.9f}, {1.0f, 0.78f, 0.14f, 1.0f}},
                        };
                        for (const auto& ap : parts) {
                            const ecs::Entity ae = r.world().create_entity();
                            ecs::NameComponent anc{}; anc.set_name(ap.name);
                            r.world().add_component(ae, anc);
                            r.world().add_component(ae, ecs::TransformComponent{
                                .position = ap.pos, .scale = ap.scale, .dirty = true
                            });
                            r.world().add_component(ae, ecs::MeshRendererComponent{
                                .mesh_asset_id = *cube_id,
                                .bounds_min = {-0.5f, -0.5f, -0.5f},
                                .bounds_max = { 0.5f,  0.5f,  0.5f},
                                .visible = true,
                                .cast_shadows = false
                            });
                            r.world().add_component(ae, ecs::MaterialComponent{
                                .base_color = ap.col, .metallic = 0.0f, .roughness = 0.35f, .emissive = 4.6f
                            });
                        }
                    }
                }

                // Rank 31 XPBD Cloth Watchtower Banners + Hero Skeletal Cloak + Marschner Hero Hair
                {
                    struct BannerDef { const char* name; Float3 pos; Float4 col; Float3 wind; };
                    const BannerDef l1_banners[2] = {
                        {"Banner_WestCitadel", {-6.6f, 5.1f, -2.5f}, {0.82f, 0.08f, 0.14f, 1.0f}, {2.2f, -0.35f, 3.5f}},
                        {"Banner_EastCitadel", { 6.8f, 5.1f, -2.5f}, {0.08f, 0.32f, 0.88f, 1.0f}, {2.0f, -0.35f, 3.4f}},
                    };
                    const BannerDef l2_banners[2] = {
                        {"Banner_SanctumW", {-2.5f, 4.7f, -5.6f}, {0.82f, 0.08f, 0.14f, 1.0f}, {1.6f, -0.30f, 2.4f}},
                        {"Banner_SanctumE", { 2.5f, 4.7f, -5.6f}, {0.08f, 0.32f, 0.88f, 1.0f}, {1.6f, -0.30f, 2.4f}},
                    };
                    const auto& banners = (current_level == 1u) ? l1_banners : l2_banners;
                    for (const auto& bd : banners) {
                        const ecs::Entity be = r.world().create_entity();
                        ecs::NameComponent bnc{}; bnc.set_name(bd.name);
                        r.world().add_component(be, bnc);
                        r.world().add_component(be, ecs::TransformComponent{.position = bd.pos, .dirty = true});
                        ecs::ClothComponent cl{};
                        cl.cols = 12u;
                        cl.rows = 18u;
                        cl.width = 1.40f;
                        cl.bottom_width = 1.40f;
                        cl.height = 2.65f;
                        cl.pin_mode = 0u;
                        cl.wind_velocity = bd.wind;
                        cl.wind_turbulence = 1.55f;
                        cl.drag_coeff = 0.48f;
                        cl.lift_coeff = 0.18f;
                        cl.bend_compliance = 3.5e-3f;
                        cl.damping = 0.038f;
                        cl.substeps = 3u;
                        cl.solver_iterations = 3u;
                        cl.enable_self_collision = true;
                        cl.collide_with_ground = true;
                        cl.use_gpu_compute = true;
                        r.world().add_component(be, cl);
                        r.world().add_component(be, ecs::MaterialComponent{
                            .base_color = bd.col, .metallic = 0.06f, .roughness = 0.46f,
                            .sheen = 0.95f, .sheen_color = {1.0f, 0.94f, 0.84f}
                        });
                    }

                    if (player_ent.is_valid() && r.world().is_alive(player_ent)) {
                        const Float3 ppos = r.world().get<ecs::TransformComponent>(player_ent)->position;
                        hero_cape_ent = r.world().create_entity();
                        ecs::NameComponent cnc{}; cnc.set_name("HeroCape");
                        r.world().add_component(hero_cape_ent, cnc);
                        r.world().add_component(hero_cape_ent, ecs::TransformComponent{
                            .position = {ppos.x, ppos.y + 0.73f, ppos.z - 0.56f}, .dirty = true
                        });
                        ecs::ClothComponent cape{};
                        cape.cols = 10u;
                        cape.rows = 14u;
                        cape.width = 1.05f;
                        cape.bottom_width = 1.60f;
                        cape.height = 1.40f;
                        cape.pin_mode = 3u; // CapeShoulders
                        cape.skeleton_entity_name = "Player";
                        cape.attach_bone_name = "Spine";
                        cape.attach_offset = {0.0f, 0.48f, -0.56f};
                        cape.has_body_capsule = true;
                        cape.capsule_entity_name = "Player";
                        cape.capsule_a = {0.0f, -0.65f, 0.0f};
                        cape.capsule_b = {0.0f,  0.65f, 0.0f};
                        cape.capsule_radius = 0.48f;
                        cape.wind_velocity = {-1.8f, -0.40f, -2.2f};
                        cape.wind_turbulence = 1.10f;
                        cape.drag_coeff = 0.45f;
                        cape.lift_coeff = 0.15f;
                        cape.bend_compliance = 3.0e-3f;
                        cape.damping = 0.042f;
                        cape.substeps = 3u;
                        cape.solver_iterations = 3u;
                        cape.enable_self_collision = true;
                        cape.collide_with_ground = true;
                        cape.ground_y = 0.02f;
                        cape.use_gpu_compute = true;
                        r.world().add_component(hero_cape_ent, cape);
                        r.world().add_component(hero_cape_ent, ecs::MaterialComponent{
                            .base_color = {0.76f, 0.06f, 0.14f, 1.0f}, .metallic = 0.06f, .roughness = 0.48f,
                            .sheen = 0.95f, .sheen_color = {1.0f, 0.82f, 0.72f}
                        });

                        hero_hair_ent = r.world().create_entity();
                        ecs::NameComponent hnc{}; hnc.set_name("HeroHair");
                        r.world().add_component(hero_hair_ent, hnc);
                        r.world().add_component(hero_hair_ent, ecs::TransformComponent{
                            .position = {ppos.x, ppos.y + 1.22f, ppos.z - 0.10f}, .dirty = true
                        });
                        ecs::HairComponent hair{};
                        hair.guide_strand_count = 64u;
                        hair.points_per_strand = 12u;
                        hair.child_strands_per_guide = 6u;
                        hair.spline_subdivisions = 2u;
                        hair.strand_length = 0.88f;
                        hair.root_width = 0.018f;
                        hair.tip_width = 0.0032f;
                        hair.scalp_radius = 0.25f;
                        hair.clump_radius = 0.020f;
                        hair.frizz_amplitude = 0.004f;
                        hair.wind_velocity = {-1.8f, -0.35f, -1.6f};
                        hair.wind_turbulence = 0.75f;
                        hair.damping = 0.055f;
                        hair.root_color = {0.09f, 0.025f, 0.012f};
                        hair.tip_color = {0.42f, 0.16f, 0.04f};
                        hair.roughness = 0.24f;
                        hair.azimuthal_roughness = 0.28f;
                        hair.shift_deg = -7.0f;
                        hair.specular_intensity = 1.85f;
                        hair.secondary_specular_intensity = 1.25f;
                        hair.transmission_intensity = 0.60f;
                        hair.root_ao = 0.35f;
                        hair.skeleton_entity_name = "Player";
                        hair.scalp_bone_name = "Head";
                        hair.scalp_offset = {0.0f, 0.30f, -0.06f};
                        hair.has_head_capsule = true;
                        hair.head_capsule_a = {0.0f, -0.22f, 0.12f};
                        hair.head_capsule_b = {0.0f, -0.06f, 0.12f};
                        hair.head_capsule_radius = 0.24f;
                        hair.has_shoulder_capsule = true;
                        hair.shoulder_capsule_a = {-0.52f, -0.52f, 0.04f};
                        hair.shoulder_capsule_b = { 0.52f, -0.52f, 0.04f};
                        hair.shoulder_capsule_radius = 0.22f;
                        hair.use_gpu_compute = true;
                        r.world().add_component(hero_hair_ent, hair);
                    }
                }

                // Rank 32 Golden-Hour Physical Hillaire Sky-Atmosphere & Volumetric Clouds
                // (dynamically animated by citadel_opening.stseq atmosphere_track "AetherSky"!)
                {
                    aether_sky_ent = r.world().create_entity();
                    ecs::NameComponent snc{}; snc.set_name("AetherSky");
                    r.world().add_component(aether_sky_ent, snc);
                    r.world().add_component(aether_sky_ent, ecs::TransformComponent{});

                    ecs::AtmosphereComponent ac{};
                    ac.sun_elevation_deg = (current_level == 1u) ? 16.0f : 10.5f;
                    ac.sun_azimuth_deg = (current_level == 1u) ? 175.0f : 185.0f;
                    ac.sun_illuminance = 18.0f;
                    ac.aerial_perspective_strength = 1.10f;
                    ac.multi_scattering_factor = 1.0f;
                    ac.drive_directional_sun = true;
                    ac.enabled = true;
                    r.world().add_component(aether_sky_ent, ac);

                    ecs::VolumetricCloudComponent vc{};
                    vc.altitude_bottom_m = 1350.0f;
                    vc.altitude_top_m = 3900.0f;
                    vc.coverage = (current_level == 1u) ? 0.52f : 0.48f;
                    vc.density = 0.044f;
                    vc.silver_lining_g0 = 0.78f;
                    vc.silver_lining_g1 = -0.32f;
                    vc.powder_strength = 0.85f;
                    vc.wind_velocity = {24.0f, 0.0f, 11.0f};
                    vc.shadow_strength = 0.65f;
                    vc.noise_seed = 2599u;
                    vc.enabled = true;
                    r.world().add_component(aether_sky_ent, vc);

                    r.world().each<ecs::EnvironmentComponent>([](ecs::Entity, ecs::EnvironmentComponent& env) {
                        env.fog_density = std::min(env.fog_density, 0.004f);
                    });
                }

                ecs::propagate_transforms(r.world());
            }

            if (current_level == 1u) {
                // Rank 18: Attach live 5-stage .stvfx graph unconditionally (curl embers + collision sparks + ribbon + soft smoke + crystal shards)
                citadel_vfx_ent = ecs::Entity::null();
                {
                    const std::filesystem::path vfx_path = resolve_game_file(
                        {}, std::filesystem::path("vfx") / "citadel_arcane_vfx.stvfx", argv[0]);
                    auto vfx_res = particles::load_stvfx_file(vfx_path);
                    if (vfx_res.has_value()) {
                        citadel_vfx_ent = r.world().create_entity();
                        ecs::NameComponent vnc{};
                        vnc.set_name("CitadelArcaneVfx");
                        r.world().add_component(citadel_vfx_ent, vnc);
                        ecs::TransformComponent vtf{};
                        vtf.position = Float3{0.8f, 1.35f, 2.8f};
                        vtf.dirty = true;
                        r.world().add_component(citadel_vfx_ent, vtf);
                        if (r.particles().attach_vfx_graph(citadel_vfx_ent, std::move(*vfx_res), vfx_path.string()).has_value()) {
                            if (auto* g = r.particles().find_vfx_graph(citadel_vfx_ent)) {
                                g->set_origin(Vec3(0.8f, 1.35f, 2.8f));
                                vfx_stages = static_cast<uint32_t>(g->stages().size());
                            }
                        }
                    }
                }
                ecs::propagate_transforms(r.world());

                local_lights = 0u;
                r.world().each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { ++local_lights; });
                r.world().each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { ++local_lights; });
                r.world().each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { ++local_lights; });

                // Probe live Rank 17 terrain heightfield collider on eastern ridge
                const physics::RaycastHit thit = r.physics().raycast(
                    Vec3(15.0f, 30.0f, -4.0f), Vec3(0.0f, -1.0f, 0.0f), 60.0f);
                if (thit.hit) {
                    terrain_height = thit.point.y;
                }
            }

            // Create real Rank 7 Hinge Joint connecting HingeGate to HingeGatePost
            if (hinge_post_ent.is_valid() && hinge_gate_ent.is_valid()) {
                const auto* rb_post = r.world().get<ecs::RigidBodyDescComponent>(hinge_post_ent);
                const auto* rb_gate = r.world().get<ecs::RigidBodyDescComponent>(hinge_gate_ent);
                if (rb_post && rb_gate &&
                    r.physics().is_valid_body(rb_post->body_handle) &&
                    r.physics().is_valid_body(rb_gate->body_handle)) {
                    physics::JointDesc jd{};
                    jd.type = physics::JointType::Hinge;
                    jd.body_a = rb_gate->body_handle;
                    jd.body_b = rb_post->body_handle;
                    jd.local_anchor_a = Vec3(0.0f, 0.0f, -0.8f);
                    jd.local_anchor_b = Vec3(0.0f, 0.0f, 0.15f);
                    jd.local_axis_a = Vec3(0.0f, 1.0f, 0.0f);
                    jd.local_axis_b = Vec3(0.0f, 1.0f, 0.0f);
                    jd.enable_limits = true;
                    jd.lower_limit = -1.4f;
                    jd.upper_limit = 1.4f;
                    jd.damping = 0.08f;
                    hinge_joint = r.physics().create_joint(jd);
                }
            }

            // Collision callback for Rank 7 CCD orb impact against thin HingeGate
            r.physics().set_collision_callback([&](const physics::ContactEvent& ev) {
                if (ev.type != physics::ContactEventType::Enter) return;
                const bool involves_orb = (ev.entity_a == ccd_orb_ent || ev.entity_b == ccd_orb_ent);
                const bool involves_gate = (ev.entity_a == hinge_gate_ent || ev.entity_b == hinge_gate_ent);
                if (involves_orb && involves_gate) {
                    ccd_hit = true;
                    if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                        (void)r.record_gameplay_event(
                            runtime::GameplayEventCategory::CombatHit,
                            ccd_orb_ent,
                            "ccd_orb_hit_gate",
                            "CCD orb struck HingeGate",
                            ev.impulse,
                            hinge_gate_ent,
                            ev.point);
                    }
                }
            });

            // Trigger callback on CharacterController for Relic pickups & SanctumPortal!
            cc.set_trigger_callback([&](const physics::ContactEvent& ev) {
                if (ev.type != physics::ContactEventType::Enter) return;
                const ecs::Entity trig = (ev.entity_a == player_ent) ? ev.entity_b : ev.entity_a;
                if (!trig.is_valid() || !r.world().is_alive(trig)) return;
                const auto* nc = r.world().get<ecs::NameComponent>(trig);
                if (!nc) return;
                const std::string tname(nc->name);

                if (ends_with(tname, "RelicTrigger")) {
                    if (collected_relic_names.insert(tname).second) {
                        ++triggers_fired;
                        ++relics_collected;
                        game_score += 250;
                        hero_energy = std::min(100.0f, hero_energy + 25.0f);
                        if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                            (void)r.record_gameplay_event(
                                runtime::GameplayEventCategory::Trigger,
                                player_ent,
                                "relic_collected:" + tname,
                                "Collected relic " + std::to_string(relics_collected) + "/3",
                                static_cast<float>(relics_collected),
                                trig,
                                last_pos);
                        }

                        // Hide collected relic crystal mesh & disable its trigger collider
                        const std::string prefix = tname.substr(0u, tname.size() - std::string("RelicTrigger").size());
                        const std::string art_name = prefix + "RelicArtifact";
                        if (auto ait = r.entity_map().entities.find(art_name); ait != r.entity_map().entities.end()) {
                            if (auto* mr = r.world().get<ecs::MeshRendererComponent>(ait->second)) {
                                mr->visible = false;
                            }
                        }
                        if (auto* col = r.world().get<ecs::ColliderDescComponent>(trig)) {
                            col->collision_mask = 0u;
                            if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(trig);
                                rb && r.physics().is_valid_body(rb->body_handle)) {
                                r.physics().set_collision_filter(rb->body_handle, col->collision_layer, 0u);
                            }
                        }

                        // Spawn celebration particle burst & spatial chime audio!
                        if (r.audio() && r.audio()->is_initialized() && chime_clip_id != 0u) {
                            const auto vh = r.audio()->play_clip(
                                chime_clip_id, 0.85f, 1.0f + 0.1f * static_cast<float>(relics_collected),
                                false, true, last_pos, Vec3::zero(), 1.0f, 35.0f);
                            if (vh != audio::kInvalidVoice) ++audio_voices;
                        }
                        const ecs::Entity vfx_target =
                            (current_level == 2u && victory_vfx_ent.is_valid()) ? victory_vfx_ent : pickup_vfx_ent;
                        if (vfx_target.is_valid()) {
                            r.trigger_particle_burst(vfx_target, 48u);
                        }

                        if (relics_collected >= 3u) {
                            victory = true;
                            if (r.audio() && r.audio()->is_initialized() && victory_clip_id != 0u) {
                                const auto vh = r.audio()->play_clip(
                                    victory_clip_id, 0.9f, 1.0f, false, true, last_pos, Vec3::zero(), 1.0f, 40.0f);
                                if (vh != audio::kInvalidVoice) ++audio_voices;
                            }
                        }
                        update_hud_widgets(r);
                    }
                } else if (tname == "SanctumPortal" && current_level == 1u && !opts.no_level2 && relics_collected >= 2u) {
                    if (!portal_triggered) {
                        ++triggers_fired;
                        portal_triggered = true;
                        if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                            (void)r.record_gameplay_event(
                                runtime::GameplayEventCategory::Trigger,
                                player_ent,
                                "portal_entered:SanctumPortal",
                                "Transitioning Level 1 -> Level 2",
                                2.0f,
                                trig,
                                last_pos);
                        }
                    }
                }
            });

            // Register spatial 3D audio clips once
            if (r.audio() && r.audio()->is_initialized()) {
                if (footstep_clip_id == 0u) {
                    footstep_clip_id = r.audio()->register_clip("proc://footstep_armored", make_synth_tone(125.0f, 0.12f, 24.0f));
                    chime_clip_id = r.audio()->register_clip("proc://relic_chime", make_synth_tone(660.0f, 0.24f, 9.5f));
                    horn_clip_id = r.audio()->register_clip("proc://citadel_horn", make_synth_tone(220.0f, 0.30f, 5.5f));
                    victory_clip_id = r.audio()->register_clip("proc://victory_fanfare", make_synth_tone(880.0f, 0.40f, 6.0f));
                }
            }

            // Bind AnimationSystem graph + Rank 8 Motion Matching / Inertialization / Procedural IK + event callback
            if (r.animation() && player_ent.is_valid()) {
                // Upgrade player hero skeleton in memory with articulated biped legs (HipL/KneeL/FootL, HipR/KneeR/FootR)
                // while keeping guardian.glb on disk untouched for visual regression golden parity.
                if (auto* sm = r.world().get<ecs::SkinnedMeshComponent>(player_ent)) {
                    if (const auto* orig_asset = r.animation()->get_skinned_asset(sm->skeleton_asset_id)) {
                        animation::SkinnedMeshAsset biped = build_aether_hero_biped_asset(*orig_asset);
                        const uint64_t biped_id = r.animation()->register_skinned_asset(
                            "proc://aether_hero_biped", biped, &r.assets());
                        sm->skeleton_asset_id = biped_id;
                        sm->bone_count = biped.skeleton.joint_count();
                        if (auto* mr = r.world().get<ecs::MeshRendererComponent>(player_ent)) {
                            mr->mesh_asset_id = biped_id;
                        }
                        (void)r.animation()->bind_entity(player_ent, biped_id);
                        // Re-bind hero_guardian.stanim against the 16-joint biped skeleton
                        const std::filesystem::path stanim_path = resolve_game_file(
                            {}, std::filesystem::path("animations") / "hero_guardian.stanim", argv[0]);
                        if (auto loaded_ag = animation::load_stanim(stanim_path); loaded_ag.has_value()) {
                            (void)r.animation()->bind_anim_graph(player_ent, *loaded_ag);
                        }

                        // Bake 30 Hz Motion Matching database + enable C1 Inertializer + FootLockSolver
                        hero_motion_db = build_aether_hero_motion_db(biped);
                        if (hero_motion_db && hero_motion_db->is_valid()) {
                            animation::MotionMatcherInstance mm(hero_motion_db);
                            mm.set_search_interval(0.08f);
                            mm.set_continue_cost_bias(-0.12f);
                            mm.set_inertialization(true, 0.12f);
                            auto& fl = mm.foot_lock().config;
                            fl.enabled = true;
                            fl.left_hip_joint   = static_cast<uint32_t>(biped.skeleton.find_joint("HipL"));
                            fl.left_knee_joint  = static_cast<uint32_t>(biped.skeleton.find_joint("KneeL"));
                            fl.left_ankle_joint = static_cast<uint32_t>(biped.skeleton.find_joint("FootL"));
                            fl.right_hip_joint   = static_cast<uint32_t>(biped.skeleton.find_joint("HipR"));
                            fl.right_knee_joint  = static_cast<uint32_t>(biped.skeleton.find_joint("KneeR"));
                            fl.right_ankle_joint = static_cast<uint32_t>(biped.skeleton.find_joint("FootR"));
                            fl.unlock_blend_sec = 0.08f;
                            r.animation()->set_motion_matcher(player_ent, std::move(mm));
                            r.animation()->enable_inertializer(player_ent, 0.12f, animation::InertializeMode::CriticallyDampedSpring);
                        }

                        // Configure live Procedural Foot Placement IK (raycasted against courtyard/stairs/platform/terrain)
                        {
                            animation::FootPlacementConfig fpc{};
                            fpc.enabled = true;
                            fpc.pelvis_joint      = static_cast<uint32_t>(biped.skeleton.find_joint("Pelvis"));
                            fpc.left_hip_joint    = static_cast<uint32_t>(biped.skeleton.find_joint("HipL"));
                            fpc.left_knee_joint   = static_cast<uint32_t>(biped.skeleton.find_joint("KneeL"));
                            fpc.left_ankle_joint  = static_cast<uint32_t>(biped.skeleton.find_joint("FootL"));
                            fpc.right_hip_joint   = static_cast<uint32_t>(biped.skeleton.find_joint("HipR"));
                            fpc.right_knee_joint  = static_cast<uint32_t>(biped.skeleton.find_joint("KneeR"));
                            fpc.right_ankle_joint = static_cast<uint32_t>(biped.skeleton.find_joint("FootR"));
                            fpc.foot_height_offset = 0.02f;
                            fpc.ray_start_height = 0.65f;
                            fpc.ray_length = 1.55f;
                            fpc.max_step_up = 0.45f;
                            fpc.max_step_down = 0.45f;
                            fpc.pelvis_half_life_sec = 0.06f;
                            fpc.max_ankle_pitch_deg = 32.0f;
                            fpc.max_ankle_roll_deg = 22.0f;
                            fpc.weight = 1.0f;
                            r.animation()->set_foot_placement(player_ent, fpc);
                        }

                        // Configure Distributed Aim / Look-At IK across Spine -> Head
                        {
                            const int32_t sp_j = biped.skeleton.find_joint("Spine");
                            const int32_t hd_j = biped.skeleton.find_joint("Head");
                            if (sp_j >= 0 && hd_j >= 0) {
                                animation::AimIkConfig ac{};
                                ac.enabled = true;
                                ac.chain_joints = {static_cast<uint32_t>(sp_j), static_cast<uint32_t>(hd_j)};
                                ac.bone_weights = {0.35f, 0.65f};
                                ac.local_aim_axis = Float3{0.0f, 0.0f, 1.0f};
                                ac.local_up_axis = Float3{0.0f, 1.0f, 0.0f};
                                ac.max_yaw_deg = 70.0f;
                                ac.max_pitch_deg = 40.0f;
                                ac.deadzone_deg = 2.0f;
                                ac.half_life_sec = 0.08f;
                                ac.weight = 0.85f;
                                aim_ik_idx = r.animation()->add_aim_ik(player_ent, std::move(ac));
                            }
                        }

                        // Configure Hand Contact IK (ShoulderR -> ElbowR -> HandR) for Relic & Pedestal reach
                        {
                            const int32_t sh_j = biped.skeleton.find_joint("ShoulderR");
                            const int32_t el_j = biped.skeleton.find_joint("ElbowR");
                            const int32_t wr_j = biped.skeleton.find_joint("HandR");
                            if (sh_j >= 0 && el_j >= 0 && wr_j >= 0) {
                                animation::HandIkConfig hc{};
                                hc.enabled = true;
                                hc.shoulder_joint = static_cast<uint32_t>(sh_j);
                                hc.elbow_joint = static_cast<uint32_t>(el_j);
                                hc.wrist_joint = static_cast<uint32_t>(wr_j);
                                hc.elbow_pole_local = Float3{0.3f, -0.3f, -0.8f};
                                hc.align_wrist_rotation = true;
                                hc.engage_blend_sec = 0.12f;
                                hc.release_blend_sec = 0.12f;
                                hc.engage = false;
                                hc.weight = 1.0f;
                                hand_ik_idx = r.animation()->add_hand_ik(player_ent, hc);
                            }
                        }

                        // P2 Rank 13: Bind strict .stcrig Control Rig (FABRIK + TwoBone + LookAt + Spring + FloorLock + Twist)
                        {
                            const animation::ControlRigGraph cr_raw = build_aether_hero_control_rig(biped.skeleton);
                            const std::string cr_json = animation::format_stcrig(cr_raw);
                            if (auto cr_parsed = animation::parse_stcrig(cr_json); cr_parsed.has_value()) {
                                (void)r.animation()->bind_control_rig(player_ent, *cr_parsed);
                            }
                        }

                        // P2 Rank 14: Strict .stwarp round-trip & bind MotionWarpInstance on hero
                        {
                            const animation::MotionWarpTrack mw_raw = build_aether_hero_warp_track();
                            const std::string mw_json = animation::format_stwarp(mw_raw);
                            if (auto mw_parsed = animation::parse_stwarp(mw_json); mw_parsed.has_value()) {
                                if (r.animation()->bind_motion_warp_track(player_ent, *mw_parsed).has_value()) {
                                    mw_track_ok = true;
                                }
                            }
                        }

                        // P2 Rank 13: Auto-build + strict .stretarget round-trip + offline clip bake for 2.1m Guardian -> 1.35m Agile Scout
                        {
                            const animation::RetargetProfile rp_raw =
                                animation::auto_build_retarget_profile(biped.skeleton, agile_scout_skel, "GuardianToAgileScout");
                            const std::string rp_json = animation::format_stretarget(rp_raw);
                            if (auto rp_parsed = animation::parse_stretarget(rp_json); rp_parsed.has_value()) {
                                if (auto compiled_rt = animation::compile_retarget_profile(
                                        *rp_parsed, biped.skeleton, agile_scout_skel); compiled_rt.has_value()) {
                                    hero_to_scout_retarget = std::move(*compiled_rt);
                                    retarget_height_scale = hero_to_scout_retarget.height_scale;
                                    scout_pose_scratch.resize(agile_scout_skel.joint_count());
                                    scout_skin_scratch.resize(agile_scout_skel.joint_count(), Mat4::identity());
                                    if (!biped.clips.empty()) {
                                        auto baked = animation::retarget_clip(
                                            hero_to_scout_retarget, biped.skeleton, biped.clips[0], agile_scout_skel, 30.0f);
                                        if (baked.has_value() && !baked->tracks.empty()) {
                                            retarget_clip_ok = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (const auto* ag = r.animation()->get_anim_graph(player_ent)) {
                    if (ag->two_bone_ik_count() > 0u) ik2_idx = 0u;
                    if (ag->fabrik_ik_count() > 0u) fabrik_idx = 0u;
                }
                r.animation()->add_event_callback([&](const animation::FiredAnimEvent& ev) {
                    ++anim_events;
                    if (ev.name == "footstep_l" || ev.name == "footstep_r") {
                        if (r.audio() && r.audio()->is_initialized() && footstep_clip_id != 0u) {
                            const float pitch = (ev.name == "footstep_l") ? 0.96f : 1.05f;
                            const auto vh = r.audio()->play_clip(
                                footstep_clip_id, 0.65f, pitch, false, true, last_pos, Vec3::zero(), 1.0f, 25.0f);
                            if (vh != audio::kInvalidVoice) ++audio_voices;
                        }
                        if (r.ai()) {
                            (void)r.ai()->report_sound_stimulus(last_pos, 0.95f, player_ent, ev.name, 0u);
                        }
                    }
                });
            }

            rebuild_nav_and_crowd(r);

            // P2 Rank 17: Register live Destructible CourtyardBarricade + Interactive Foliage Patch + Water Basin on Level 1
            if (current_level == 1u) {
                r.destruction().clear();
                r.environment_interaction().clear();
                r.destruction().set_max_active_debris(48u);
                r.destruction().set_debris_lifetime(10.0f);
                r.environment_interaction().set_water_surface_y(courtyard_water_center.y);

                if (courtyard_barricade_ent.is_valid() && r.world().is_alive(courtyard_barricade_ent)) {
                    if (auto pat = world::generate_voronoi_fracture_pattern(
                            Float3{0.6f, 0.75f, 1.5f}, 12u, 0xAE74E217ULL, true); pat.has_value()) {
                        world::DestructibleDesc ddesc{};
                        ddesc.max_health = 100.0f;
                        ddesc.fracture_threshold = 30.0f;
                        ddesc.blast_impulse_scale = 1.0f;
                        ddesc.total_mass = 90.0f;
                        ddesc.breach_fraction = 0.25f;
                        ddesc.material_tag = 0u;
                        ddesc.net_id = 7001u;
                        if (auto cid = r.assets().load_mesh("proc://cube"); cid.has_value()) {
                            ddesc.debris_mesh_asset_id = *cid;
                        }
                        ddesc.debris_color = Float4{0.86f, 0.42f, 0.14f, 1.0f};
                        ddesc.debris_metallic = 0.45f;
                        ddesc.debris_roughness = 0.38f;
                        ddesc.pattern = std::move(*pat);
                        (void)r.destruction().register_destructible(courtyard_barricade_ent, ddesc, r.world());
                    }
                }

                // Courtyard interactive foliage tufts along the hero walkway & barricade perimeter.
                // Append into the existing Level 1 grass layer when present so foliage_layers stays 3.
                {
                    ecs::FoliageComponent* existing_fc = nullptr;
                    std::shared_ptr<terrain::FoliageData> existing_fd;
                    r.world().each<ecs::FoliageComponent>(
                        [&](ecs::Entity, ecs::FoliageComponent& fc) {
                            if (!existing_fc && fc.foliage_data) {
                                auto fd = std::static_pointer_cast<terrain::FoliageData>(fc.foliage_data);
                                if (fd && !fd->layers().empty()) {
                                    existing_fc = &fc;
                                    existing_fd = std::move(fd);
                                }
                            }
                        });
                    if (existing_fc && existing_fd) {
                        auto cloned = existing_fd->clone();
                        auto& layer = cloned->layers()[0];
                        for (uint32_t gi = 0u; gi < 24u; ++gi) {
                            terrain::FoliageInstance inst{};
                            const float gx = -5.2f + static_cast<float>(gi % 12u) * 0.90f;
                            const float gz = (gi < 12u) ? 0.95f : 3.35f;
                            inst.position = Float3{gx, 0.0f, gz};
                            inst.rotation = Quat::from_axis_angle(Vec3::unit_y(), static_cast<float>(gi) * 0.73f);
                            inst.scale = 0.95f + 0.08f * static_cast<float>(gi % 4u);
                            inst.wind_phase = static_cast<float>(gi) * 0.45f;
                            inst.color_rgba8 = 0xFFFFFFFFu;
                            inst.layer_index = 0u;
                            inst.instance_uid = cloned->next_uid();
                            layer.instances.push_back(inst);
                        }
                        cloned->bump_revision();
                        existing_fc->foliage_data = std::move(cloned);
                    } else if (auto grass_id = r.assets().load_mesh("proc://grass_tuft"); grass_id.has_value()) {
                        auto fdata = std::make_shared<terrain::FoliageData>();
                        terrain::FoliageLayerDesc ldesc{};
                        ldesc.name = "CourtyardInteractiveGrass";
                        ldesc.mesh_uri = "proc://grass_tuft";
                        ldesc.mesh_asset_id = *grass_id;
                        ldesc.albedo = Float4{0.24f, 0.62f, 0.20f, 1.0f};
                        ldesc.roughness = 0.74f;
                        ldesc.wind_strength = 0.22f;
                        ldesc.wind_frequency = 1.8f;
                        ldesc.cull_distance_m = 65.0f;
                        ldesc.cast_shadows = true;
                        ldesc.double_sided = true;
                        auto& layer = fdata->add_layer(std::move(ldesc));
                        for (uint32_t gi = 0u; gi < 24u; ++gi) {
                            terrain::FoliageInstance inst{};
                            const float gx = -5.2f + static_cast<float>(gi % 12u) * 0.90f;
                            const float gz = (gi < 12u) ? 0.95f : 3.35f;
                            inst.position = Float3{gx, 0.0f, gz};
                            inst.rotation = Quat::from_axis_angle(Vec3::unit_y(), static_cast<float>(gi) * 0.73f);
                            inst.scale = 0.95f + 0.08f * static_cast<float>(gi % 4u);
                            inst.wind_phase = static_cast<float>(gi) * 0.45f;
                            inst.color_rgba8 = 0xFFFFFFFFu;
                            inst.layer_index = 0u;
                            inst.instance_uid = fdata->next_uid();
                            layer.instances.push_back(inst);
                        }
                        fdata->bump_revision();

                        const ecs::Entity fe = r.world().create_entity();
                        ecs::NameComponent fnc{};
                        fnc.set_name("CourtyardInteractiveFoliage");
                        r.world().add_component(fe, fnc);
                        r.world().add_component(fe, ecs::PersistentIdComponent{0xAE74E2170001ULL, 0xF011A6E1ULL});
                        r.world().add_component(fe, ecs::TransformComponent{.position = Float3{0.0f, 0.0f, 0.0f}, .dirty = true});
                        ecs::FoliageComponent fcomp{};
                        fcomp.visible = true;
                        fcomp.cast_shadows = true;
                        fcomp.global_wind_strength = 1.0f;
                        fcomp.global_cull_scale = 1.0f;
                        fcomp.foliage_data = std::move(fdata);
                        r.world().add_component(fe, std::move(fcomp));
                    }
                }

                // Courtyard reflecting water basin mesh updated dynamically from SurfaceRipples
                if (auto wmesh = r.environment_interaction().build_water_ripple_mesh(
                        courtyard_water_center, courtyard_water_half_extents, 12u, 8u); wmesh.has_value()) {
                    courtyard_water_mesh_id = r.assets().register_mesh("proc://aether_courtyard_water", *wmesh);
                    courtyard_water_ent = r.world().create_entity();
                    ecs::NameComponent wnc{};
                    wnc.set_name("CourtyardWaterBasin");
                    r.world().add_component(courtyard_water_ent, wnc);
                    r.world().add_component(courtyard_water_ent, ecs::PersistentIdComponent{0xAE74E2170002ULL, 0xBA51A7E2ULL});
                    r.world().add_component(courtyard_water_ent, ecs::TransformComponent{
                        .position = courtyard_water_center, .dirty = true
                    });
                    r.world().add_component(courtyard_water_ent, ecs::MeshRendererComponent{
                        .mesh_asset_id = courtyard_water_mesh_id,
                        .bounds_min = wmesh->aabb_min,
                        .bounds_max = wmesh->aabb_max,
                        .visible = true,
                        .cast_shadows = false
                    });
                    r.world().add_component(courtyard_water_ent, ecs::MaterialComponent{
                        .base_color = Float4{0.10f, 0.44f, 0.66f, 0.78f},
                        .metallic = 0.08f,
                        .roughness = 0.08f,
                        .clearcoat = 0.95f,
                        .clearcoat_roughness = 0.05f,
                        .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend)
                    });
                }
                ecs::propagate_transforms(r.world());
            }

            // Attach Rank 18 World Partitioning on Level 1
            if (current_level == 1u) {
                const std::filesystem::path part_path = resolve_game_file(
                    {}, std::filesystem::path("scenes") / "outposts" / "aether_outposts.stpartition", argv[0]);
                std::error_code ec;
                if (std::filesystem::exists(part_path, ec)) {
                    runtime::WorldStreamerConfig scfg{};
                    scfg.auto_evict_on_unload = true;
                    scfg.deterministic_sync = true;
                    if (auto sst = r.attach_world_partition(part_path, scfg); sst) {
                        r.world_streamer()->set_primary_source(Vec3(-10.0f, 2.0f, 0.0f));
                        (void)r.world_streamer()->update();
                    }
                }
            }

            build_ui_overlay(r);

            // Play Rank 24 Opening Cinematic Sequence on Level 1
            if (current_level == 1u && !opts.no_intro && !r.scene_doc().settings.intro_sequence.empty()) {
                const std::filesystem::path seq_path = resolve_game_file(
                    {}, std::filesystem::path("sequences") / "citadel_opening.stseq", argv[0]);
                std::error_code sqec;
                if (std::filesystem::exists(seq_path, sqec)) {
                    r.set_sequence_event_callback([&](const scene::EventCueKey& ev) {
                        if (r.ui_context() != nullptr) {
                            if (auto* lbl = r.ui().tree().get(hud_obj_label)) {
                                if (ev.event_name == "opening_start") {
                                    lbl->text = "INTRO: AETHER CITADEL OVERLOOK";
                                } else if (ev.event_name == "opening_hero_cut") {
                                    lbl->text = "INTRO: GUARDIAN DEPLOYMENT";
                                } else if (ev.event_name == "opening_complete") {
                                    update_hud_widgets(r);
                                }
                            }
                        }
                    });
                    if (auto lst = r.load_sequence(seq_path, r.scene_doc().settings.intro_sequence); lst) {
                        (void)r.play_sequence(true);
                    }
                }
            }
        };

        ActiveRuntimeHooks hooks{};
        hooks.on_scene_loaded = bind_active_scene;

        if (opts.headless) {
            // Schedule deterministic gameplay inputs per exact 1-based fixed tick via the runtime hook
            // (immune to 30/60/120/240 FPS and odd/even tick parity; skipped automatically during replay).
            hooks.on_before_fixed_tick = [&](ActiveRuntime& r, uint64_t tick, float /*fixed_dt*/) {
                bool hold_right = !victory && (tick >= 13ULL);
                bool fire_orb = (current_level == 1u && tick == 41ULL);
                if (opts.debug_fault_tick > 0ULL) {
                    if (tick >= opts.debug_fault_tick) {
                        hold_right = false;
                    }
                    if (tick == opts.debug_fault_tick) {
                        fire_orb = false;
                    }
                }
                r.input().inject_action(platform::ActionId::MoveRight, hold_right);
                r.input().inject_action(platform::ActionId::Fire, fire_orb);
            };
        }

        hooks.on_fixed_update = [&](ActiveRuntime& r, float fixed_dt) {
            const uint64_t tick = r.clock().fixed_tick();

            // Orbit Rank 18 .stvfx beacon entity deterministically for ribbon trail + curl/collision/mesh showcase
            if (current_level == 1u && citadel_vfx_ent.is_valid() && r.world().is_alive(citadel_vfx_ent)) {
                const float vt = static_cast<float>(tick) * fixed_dt;
                if (auto* vtf = r.world().get<ecs::TransformComponent>(citadel_vfx_ent)) {
                    vtf->position = Float3{
                        0.8f * std::cos(vt * 2.2f),
                        1.35f + 0.15f * std::sin(vt * 3.0f),
                        2.8f + 0.8f * std::sin(vt * 2.2f)
                    };
                    vtf->dirty = true;
                }
            }

            // 0. Step Rank 33 Sharded DedicatedServer (--multiplayer-test) at 20 Hz
            if (opts.multiplayer_test && mp_server.is_running()) {
                mp_tick_accum += fixed_dt;
                constexpr float kMpStep = 0.05f;
                while (mp_tick_accum >= kMpStep) {
                    mp_server.tick(static_cast<double>(kMpStep));
                    mp_tick_accum -= kMpStep;
                }
                if (r.ui_context() != nullptr) {
                    const network::DedicatedServerStats ms = mp_server.stats();
                    char buf[128]{};
                    if (auto* lbl = r.ui().tree().get(mp_topo_label)) {
                        std::snprintf(buf, sizeof(buf), "SHARDS: %u | BOTS: %u | ENTS: %u",
                                      ms.shard_count, ms.active_clients, ms.replicated_entities);
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_handoff_label)) {
                        std::snprintf(buf, sizeof(buf), "HANDOFFS: %llu (%llu DROP)",
                                      static_cast<unsigned long long>(ms.handoffs_completed),
                                      static_cast<unsigned long long>(mp_server.shards().total_dropped_tick_errors()));
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_lag_label)) {
                        std::snprintf(buf, sizeof(buf), "LAG-COMP (100ms RTT): %llu/%llu HITS",
                                      static_cast<unsigned long long>(ms.lag_comp_hits),
                                      static_cast<unsigned long long>(ms.lag_comp_queries));
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_bw_label)) {
                        std::snprintf(buf, sizeof(buf), "BW: %.1f/%.1f <= %.1f kbps [%s]",
                                      ms.avg_client_kbps, ms.peak_client_kbps, ms.budget_kbps_cap,
                                      ms.budget_compliant ? "OK" : "CAP");
                        lbl->text = buf;
                    }
                }
            }

            // 1. Drive Kinematic MovingPlatform smoothly in Level 1 (docks at UpperDeck, carries Hero to EastLanding!)
            if (current_level == 1u && platform_ent.is_valid() && r.world().is_alive(platform_ent)) {
                platform_phase_sec += fixed_dt;
                const float move_t = std::max(0.0f, platform_phase_sec - 0.85f);
                const float cycle = 0.5f - 0.5f * std::cos(move_t * 1.8f);
                const float target_x = platform_origin.x + 1.35f * cycle;
                const Vec3 prev_p = [&]() {
                    const auto* tf = r.world().get<ecs::TransformComponent>(platform_ent);
                    return tf ? Vec3(tf->position) : platform_origin;
                }();
                const Vec3 next_p(target_x, platform_origin.y, platform_origin.z);
                const Vec3 plat_vel = (next_p - prev_p) * (1.0f / std::max(fixed_dt, 1e-6f));

                if (auto* tf = r.world().get<ecs::TransformComponent>(platform_ent)) {
                    tf->position = next_p.to_float3();
                    tf->dirty = true;
                }
                if (auto* rb = r.world().get<ecs::RigidBodyDescComponent>(platform_ent);
                    rb && r.physics().is_valid_body(rb->body_handle)) {
                    r.physics().set_body_transform(rb->body_handle, next_p, Quat::identity());
                    r.physics().set_linear_velocity(rb->body_handle, plat_vel);
                }
            }

            // 2. Fire high-speed CCD Orb into thin HingeGate when ActionId::Fire is triggered!
            if (current_level == 1u && !ccd_orb_fired &&
                (r.input_buffer().is_pressed(platform::ActionId::Fire) ||
                 r.input_buffer().just_pressed(platform::ActionId::Fire))) {
                if (ccd_orb_ent.is_valid() && r.world().is_alive(ccd_orb_ent)) {
                    if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(ccd_orb_ent);
                        rb && r.physics().is_valid_body(rb->body_handle)) {
                        r.physics().wake_body(rb->body_handle);
                        r.physics().set_linear_velocity(rb->body_handle, Vec3(36.0f, 0.0f, 0.0f));
                        ccd_orb_fired = true;
                    }
                }
            }

            // 3. Drive Hero AnimationGraph + CharacterController from FixedStepInputBuffer (30/60/120 FPS exact!)
            float move_x = 0.0f;
            float move_z = 0.0f;
            if (!victory) {
                if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) move_x += 1.0f;
                if (r.input_buffer().is_pressed(platform::ActionId::MoveLeft))  move_x -= 1.0f;
                if (r.input_buffer().is_pressed(platform::ActionId::MoveForward))  move_z -= 1.0f;
                if (r.input_buffer().is_pressed(platform::ActionId::MoveBackward)) move_z += 1.0f;
            }
            const float desired_speed = std::clamp(std::sqrt(move_x * move_x + move_z * move_z), 0.0f, 1.0f);

            Vec3 move_vel(0.0f, -6.5f, 0.0f);
            if (r.animation() && player_ent.is_valid() && r.world().is_alive(player_ent)) {
                if (auto* ag = r.animation()->get_anim_graph(player_ent)) {
                    (void)ag->set_float("speed", desired_speed * 0.92f);
                    (void)ag->set_float("strafe", move_z * 0.5f);
                    const bool intro_salute =
                        r.sequence_player().is_active() && r.sequence_player().time_sec() >= 0.30f;
                    (void)ag->set_float("alert", (victory || intro_salute) ? 0.95f : 0.25f);
                    (void)ag->set_float("victory", victory ? 1.0f : 0.0f);
                }
                const animation::RootMotionDelta rm = r.animation()->consume_root_motion(player_ent);
                root_motion_dist += length(rm.delta_pos);
            }

            if (!victory && desired_speed > 0.01f) {
                // Deterministic crisp movement speed along input vector (carries hero cleanly up stairs & across platform)
                const float inv_l = 1.0f / desired_speed;
                const float run_speed = (current_level == 1u) ? 7.2f : 5.6f;
                move_vel.x = move_x * inv_l * run_speed;
                move_vel.z = move_z * inv_l * run_speed;
            }

            if (player_ent.is_valid() && r.world().is_alive(player_ent)) {
                const auto mres = cc.move(r.physics(), move_vel, fixed_dt);
                if (mres.stepped_up) {
                    stairs_climbed = true;
                }
                if (platform_ent.is_valid() && mres.ground_entity == platform_ent) {
                    platform_carried = true;
                }
                last_pos = mres.final_pos;
                if (auto* tf = r.world().get<ecs::TransformComponent>(player_ent)) {
                    tf->position = mres.final_pos.to_float3();
                    tf->dirty = true;
                    if (auto* comp = r.world().get<ecs::CharacterControllerComponent>(player_ent)) {
                        cc.sync_to_ecs(*tf, *comp);
                    }
                }
                if (r.animation()) {
                    const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(tick) * 0.12f);
                    r.animation()->set_morph_weight_override(player_ent, 0u, pulse);

                    // Drive live Rank 8 Motion Matching + Aim-IK + Hand-IK toward active Relic / Pedestal!
                    Vec3 focus_pos = last_pos + Vec3(2.0f, 0.4f, -1.0f);
                    ecs::Entity focus_ent = ecs::Entity::null();
                    std::string focus_name;
                    float best_d2 = 1e18f;
                    auto consider_focus = [&](std::string_view cname, ecs::Entity cand, Vec3 offset) {
                        if (!cand.is_valid() || !r.world().is_alive(cand)) return;
                        if (const auto* mr = r.world().get<ecs::MeshRendererComponent>(cand); mr && !mr->visible) return;
                        if (const auto* ctf = r.world().get<ecs::TransformComponent>(cand)) {
                            const Vec3 cp = Vec3(ctf->position) + offset;
                            const float d2 = length_sq(cp - last_pos);
                            if (d2 < best_d2 || (d2 == best_d2 && cname < focus_name)) {
                                best_d2 = d2;
                                focus_pos = cp;
                                focus_ent = cand;
                                focus_name = std::string(cname);
                            }
                        }
                    };
                    for (const auto& [ename, eent] : r.entity_map().entities) {
                        if (ends_with(ename, "RelicArtifact")) {
                            consider_focus(ename, eent, Vec3(0.0f, 0.25f, 0.0f));
                        }
                    }
                    if (!focus_ent.is_valid()) {
                        consider_focus("SanctumPortalPedestal", portal_pedestal_ent, Vec3(0.0f, 0.85f, 0.0f));
                    }
                    if (!focus_ent.is_valid()) {
                        consider_focus("VictoryShrineVfx", victory_vfx_ent, Vec3(0.0f, 0.45f, 0.0f));
                    }

                    if (auto* mm = r.animation()->get_motion_matcher(player_ent)) {
                        const Vec3 des_vel(move_vel.x, 0.0f, move_vel.z);
                        const Vec3 to_focus = focus_pos - last_pos;
                        const Vec3 flat_focus(to_focus.x, 0.0f, to_focus.z);
                        const Vec3 des_face = (length_sq(des_vel) > 0.04f)
                            ? normalize(des_vel)
                            : ((length_sq(flat_focus) > 1e-4f) ? normalize(flat_focus) : Vec3(0.0f, 0.0f, 1.0f));
                        mm->set_desired_motion(des_vel, des_face, animation::MotionTag_None, animation::MotionTag_All);
                        mm->set_blend_weight(victory ? 0.0f : 1.0f);
                    }
                    if (aim_ik_idx != SIZE_MAX) {
                        const auto aims = r.animation()->entity_aim_iks(player_ent);
                        if (aim_ik_idx < aims.size()) {
                            animation::AimIkConfig ac = aims[aim_ik_idx];
                            ac.target_world_pos = focus_pos.to_float3();
                            (void)r.animation()->set_aim_ik(player_ent, aim_ik_idx, ac);
                        }
                    }
                    if (hand_ik_idx != SIZE_MAX) {
                        const auto hands = r.animation()->entity_hand_iks(player_ent);
                        if (hand_ik_idx < hands.size()) {
                            animation::HandIkConfig hc = hands[hand_ik_idx];
                            hc.target_world_pos = focus_pos.to_float3();
                            hc.target_entity = focus_ent;
                            hc.target_socket_local_pos = Float3{0.0f, 0.35f, 0.0f};
                            hc.engage = (focus_ent.is_valid() && best_d2 <= 3.6f * 3.6f);
                            (void)r.animation()->set_hand_ik(player_ent, hand_ik_idx, hc);
                        }
                    }
                    if (auto* cr = r.animation()->get_control_rig(player_ent)) {
                        (void)cr->set_node_target("HeroFocusLookAt", focus_pos);
                        const float reach_y = 0.30f + 0.12f * std::sin(static_cast<float>(tick) * 0.08f);
                        (void)cr->set_node_target("LeftArmFabrik", Vec3(-0.48f, reach_y, 0.36f));

                        // P2 Rank 14: Live Motion Warping + Contextual Interactions chained into ControlRig -> GpuSkinning!
                        if (auto* mw = r.animation()->get_motion_warper(player_ent)) {
                            const uint64_t cyc_tick = (tick > 0ULL) ? ((tick - 1ULL) % 108ULL) : 0ULL;
                            const float mw_t0 = static_cast<float>(cyc_tick) * fixed_dt;
                            const float mw_t1 = mw_t0 + fixed_dt;
                            const Quat hero_rot = [&]() {
                                if (const auto* htf = r.world().get<ecs::TransformComponent>(player_ent)) {
                                    return htf->rotation.normalized();
                                }
                                return Quat::identity();
                            }();

                            if (mw_t0 < 0.50f) {
                                // Contextual 1: Ledge Vault / Climb onto live EastLanding south ledge face!
                                animation::LedgeVaultRequest lreq{};
                                lreq.character_pos = Vec3(5.40f, 0.0f, 4.15f);
                                lreq.character_rot = hero_rot;
                                lreq.ledge_anchor_pos = Vec3(5.40f, 0.65f, 3.50f);
                                lreq.ledge_outward_normal = Vec3(0.0f, 0.0f, 1.0f);
                                lreq.landing_inset_m = 0.55f;
                                lreq.max_warp_distance = 12.0f;
                                lreq.target_name = "LedgeVault";
                                lreq.hand_ik_node_name = "WarpHandContactIK";
                                const auto lplan = animation::ContextualInteractionSolver::prepare_ledge_vault(
                                    lreq, (current_level == 1u) ? &r.physics() : nullptr);
                                if (lplan.valid) {
                                    (void)mw->set_target(lplan.warp_target);
                                    if (lplan.collision.status == animation::WarpCollisionAdjustment::SnappedToSurface) {
                                        ++mw_ledge_snaps;
                                    }
                                }
                            } else if (mw_t0 >= 0.60f && mw_t0 < 1.10f) {
                                // Contextual 2: Dynamic Melee Gap-Closer tracking live moving Sentinel_1!
                                ecs::Entity sentinel_ent = ecs::Entity::null();
                                if (auto sit = r.entity_map().entities.find("Sentinel_1");
                                    sit != r.entity_map().entities.end() && r.world().is_alive(sit->second)) {
                                    sentinel_ent = sit->second;
                                }
                                animation::MeleeGapCloserRequest mreq{};
                                mreq.attacker_pos = last_pos;
                                mreq.attacker_rot = hero_rot;
                                mreq.target_entity = sentinel_ent;
                                mreq.fallback_target_pos = last_pos + Vec3(2.2f, 0.0f, -1.0f);
                                mreq.strike_distance = 1.25f;
                                mreq.max_warp_distance = 12.0f;
                                mreq.target_name = "SentinelStrike";
                                const auto mplan = animation::ContextualInteractionSolver::prepare_melee_gap_closer(
                                    mreq, &r.world(), nullptr);
                                if (mplan.valid) {
                                    (void)mw->set_target(mplan.warp_target);
                                }
                            } else if (mw_t0 >= 1.20f && mw_t0 < 1.70f) {
                                // Contextual 3: World Interactable Shrine/Pedestal alignment + Hand IK socket!
                                Vec3 shrine_pos = last_pos + Vec3(1.4f, 0.0f, 0.0f);
                                const ecs::Entity shrine_ent =
                                    (portal_pedestal_ent.is_valid() && r.world().is_alive(portal_pedestal_ent))
                                    ? portal_pedestal_ent
                                    : victory_vfx_ent;
                                if (shrine_ent.is_valid() && r.world().is_alive(shrine_ent)) {
                                    if (const auto* stf = r.world().get<ecs::TransformComponent>(shrine_ent)) {
                                        shrine_pos = Vec3(stf->position);
                                    }
                                }
                                animation::WorldInteractableRequest wreq{};
                                wreq.character_pos = last_pos;
                                wreq.character_rot = hero_rot;
                                wreq.interactable_pos = shrine_pos;
                                wreq.interactable_rot = Quat::identity();
                                wreq.stand_local_offset = Vec3(-0.75f, 0.0f, 0.0f);
                                wreq.hand_socket_local_offset = Vec3(0.0f, 0.55f, 0.0f);
                                wreq.max_warp_distance = 16.0f;
                                wreq.target_name = "ShrinePedestal";
                                wreq.hand_ik_node_name = "WarpHandContactIK";
                                const auto wplan = animation::ContextualInteractionSolver::prepare_world_interactable(
                                    wreq, nullptr);
                                if (wplan.valid) {
                                    (void)mw->set_target(wplan.warp_target);
                                }
                            }

                            animation::MotionWarpStepInput mwin{};
                            mwin.prev_time_sec = mw_t0;
                            mwin.curr_time_sec = mw_t1;
                            mwin.character_world_pos = (mw_t0 < 0.50f) ? Vec3(5.40f, 0.0f, 4.15f) : last_pos;
                            mwin.character_world_rot = hero_rot;
                            mwin.clip_step_local = animation::RootMotionDelta{Vec3(0.0f, 0.01f, 2.0f * fixed_dt), Quat::identity()};
                            const float rem_w = std::max(fixed_dt, 0.50f - std::fmod(mw_t0, 0.60f));
                            mwin.clip_remaining_local = animation::RootMotionDelta{Vec3(0.0f, 0.01f * (rem_w / fixed_dt), 2.0f * rem_w), Quat::identity()};
                            mwin.world = &r.world();
                            mwin.physics = (mw_t0 < 0.50f && current_level == 1u) ? &r.physics() : nullptr;

                            const animation::MotionWarpStepResult mwres = mw->step(mwin);
                            if (mwres.warped) {
                                ++mw_warp_ticks;
                                if (mwres.active_window_index == 1u) ++mw_melee_warps;
                                if (mwres.active_window_index == 2u) ++mw_shrine_warps;
                            }
                            if (mwres.has_hand_ik_world_pos) {
                                if (mw->apply_hand_ik_to_control_rig(*cr, "WarpHandContactIK", 0.55f)) {
                                    ++mw_hand_ik_syncs;
                                }
                            } else {
                                (void)cr->set_node_weight("WarpHandContactIK", 0.0f);
                            }

                            // Contextual 4: Deterministic Synced Paired Animation co-alignment check on tick 50
                            if (current_level == 1u && tick == 50ULL && !mw_paired_ok) {
                                animation::PairedSyncController psc{};
                                animation::PairedSyncDesc pdesc{};
                                pdesc.interaction_name = "HeroSentinelRiposte";
                                pdesc.initiator = player_ent;
                                pdesc.align_start_sec = 0.0f;
                                pdesc.align_end_sec = 0.30f;
                                pdesc.total_duration_sec = 0.30f;
                                pdesc.check_collision = true;
                                Vec3 p_init(-4.6f, 0.0f, 3.8f);
                                Quat r_init = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(35.0f));
                                Vec3 p_resp(-3.1f, 0.0f, 4.3f);
                                Quat r_resp = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(-120.0f));
                                if (psc.begin(pdesc, p_init, r_init, p_resp, r_resp, &r.physics())) {
                                    animation::PairedSyncStepResult last_ps{};
                                    for (int ps_i = 0; ps_i < 18; ++ps_i) {
                                        last_ps = psc.step(fixed_dt, p_init, r_init, p_resp, r_resp);
                                        p_init = p_init + last_ps.initiator_step.world_delta_pos;
                                        r_init = (last_ps.initiator_step.world_delta_rot * r_init).normalized();
                                        p_resp = p_resp + last_ps.responder_step.world_delta_pos;
                                        r_resp = (last_ps.responder_step.world_delta_rot * r_resp).normalized();
                                    }
                                    mw_paired_err_mm = last_ps.relative_pos_error_m * 1000.0f;
                                    mw_paired_ok = last_ps.aligned && (mw_paired_err_mm < 1.0f) &&
                                                   (last_ps.relative_yaw_error_deg < 0.5f);
                                }
                            }
                        }
                    }
                }
                if (hero_cape_ent.is_valid() && r.world().is_alive(hero_cape_ent)) {
                    if (auto* ctf = r.world().get<ecs::TransformComponent>(hero_cape_ent)) {
                        ctf->position = {mres.final_pos.x, mres.final_pos.y + 0.73f, mres.final_pos.z - 0.56f};
                        ctf->dirty = true;
                    }
                }
                if (hero_hair_ent.is_valid() && r.world().is_alive(hero_hair_ent)) {
                    float mw = 0.0f;
                    if (r.animation()) {
                        const auto weights = r.animation()->entity_morph_weights(player_ent);
                        if (!weights.empty()) mw = std::clamp(weights[0], 0.0f, 1.5f);
                    }
                    const float crown_y = 0.28f + 0.72f * mw;
                    const float crown_z = -(0.06f + 0.12f * mw);
                    if (auto* htf = r.world().get<ecs::TransformComponent>(hero_hair_ent)) {
                        htf->position = {mres.final_pos.x, mres.final_pos.y + 0.70f + crown_y, mres.final_pos.z + crown_z};
                        htf->dirty = true;
                    }
                    if (auto* hcomp = r.world().get<ecs::HairComponent>(hero_hair_ent)) {
                        hcomp->scalp_offset = {0.0f, crown_y, crown_z};
                        hcomp->head_capsule_radius = 0.24f + 0.42f * mw;
                        hcomp->head_capsule_a = {0.0f, -(0.22f + 0.36f * mw), 0.12f + 0.16f * mw};
                        hcomp->head_capsule_b = {0.0f, -(0.06f + 0.08f * mw), 0.12f + 0.16f * mw};
                        hcomp->shoulder_capsule_a = {-(0.52f + 0.25f * mw), -(0.52f + 0.42f * mw), 0.04f};
                        hcomp->shoulder_capsule_b = { (0.52f + 0.25f * mw), -(0.52f + 0.42f * mw), 0.04f};
                    }
                }
            }

            // Update Rank 34 Blueprint Portal HUD label
            if (r.ui_context() != nullptr && r.scripts() &&
                portal_pedestal_ent.is_valid() && r.world().is_alive(portal_pedestal_ent)) {
                const auto watch = r.scripts()->inspect_entity_variables(r.world(), portal_pedestal_ent);
                float cur_charge = 0.0f;
                bool cur_unlocked = false;
                for (const auto& w : watch) {
                    if (w.name == "charge") cur_charge = w.float_val;
                    if (w.name == "portal_unlocked") cur_unlocked = w.bool_val;
                }
                if (auto* blbl = r.ui().tree().get(hud_bp_label)) {
                    char buf[96]{};
                    if (cur_unlocked) {
                        std::snprintf(buf, sizeof(buf), "PORTAL BLUEPRINT: UNLOCKED (100%%)");
                        blbl->style.text_color = ui::UiColor::from_rgba8(120, 255, 175, 255);
                    } else {
                        std::snprintf(buf, sizeof(buf), "PORTAL BLUEPRINT: CHARGING (%d%%)",
                                      static_cast<int>(std::clamp(cur_charge * 100.0f, 0.0f, 100.0f)));
                        blbl->style.text_color = ui::UiColor::from_rgba8(150, 240, 210, 255);
                    }
                    blbl->text = buf;
                }
            }

            // 4. Advance WorldStreamer streaming source & migrate WestOutpostCourier across cell (-1,0) -> (0,0)!
            if (current_level == 1u && r.world_streamer() && r.world_streamer()->is_initialized()) {
                if (auto cit = r.entity_map().entities.find("WestOutpostCourier");
                    cit != r.entity_map().entities.end() && r.world().is_alive(cit->second)) {
                    if (auto* ctf = r.world().get<ecs::TransformComponent>(cit->second)) {
                        if (ctf->position.x < -5.8f) {
                            ctf->position.x += 18.0f * fixed_dt;
                            ctf->position.y = 1.9f + 0.16f * std::sin(static_cast<float>(tick) * 0.1f);
                            ctf->dirty = true;
                        }
                    }
                }
                const float sx = -10.0f + std::min(30.0f, static_cast<float>(tick) * 0.36f);
                r.world_streamer()->set_primary_source(Vec3(sx, 2.0f, 0.0f));
            }

            // 5. Sync Rank 14 CrowdManager & check pairwise separation (0 crowd overlap!)
            if (crowd.active_agent_count() > 0u) {
                crowd.update(fixed_dt);
                for (const auto& sb : sentinel_bindings) {
                    if (!r.world().is_alive(sb.entity)) continue;
                    if (const auto* ag = crowd.get_agent(sb.handle)) {
                        if (auto* tf = r.world().get<ecs::TransformComponent>(sb.entity)) {
                            tf->position = Float3{ag->position.x, sb.visual_y, ag->position.z};
                            tf->dirty = true;
                        }
                    }
                }
                if (sentinel_bindings.size() >= 2u) {
                    for (size_t i = 0u; i < sentinel_bindings.size(); ++i) {
                        const auto* ai = crowd.get_agent(sentinel_bindings[i].handle);
                        if (!ai) continue;
                        for (size_t j = i + 1u; j < sentinel_bindings.size(); ++j) {
                            const auto* aj = crowd.get_agent(sentinel_bindings[j].handle);
                            if (!aj) continue;
                            const float dx = ai->position.x - aj->position.x;
                            const float dz = ai->position.z - aj->position.z;
                            const float clear = std::sqrt(dx * dx + dz * dz) - (ai->params.radius + aj->params.radius);
                            if (clear < crowd_min_clear) {
                                crowd_min_clear = clear;
                            }
                        }
                    }
                }
            }

            // 6. Check whether HingeGate swung under CCD orb impact
            if (current_level == 1u && hinge_gate_ent.is_valid() && r.world().is_alive(hinge_gate_ent)) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(hinge_gate_ent)) {
                    const float dot = std::abs(
                        tf->rotation.x * hinge_initial_rot.x +
                        tf->rotation.y * hinge_initial_rot.y +
                        tf->rotation.z * hinge_initial_rot.z +
                        tf->rotation.w * hinge_initial_rot.w);
                    if (dot < 0.9995f) {
                        hinge_moved = true;
                    }
                }
            }

            // 7. P2 Rank 17: Live Destruction, Structural Collapse, Dynamic NavMesh Breach, Foliage Bending & Water Ripples!
            if (current_level == 1u) {
                if (desired_speed > 0.05f) {
                    const Float3 hero_dir{move_vel.x, 0.0f, move_vel.z};
                    if (auto bid = r.environment_interaction().stamp_foliage_bend(
                            Float3{last_pos.x, 0.0f, 0.95f}, hero_dir, 2.1f, 1.05f, 2.4f); bid.has_value() && *bid != 0u) {
                        ++destr_foliage_bends;
                    }
                    const Vec3 sample_b = r.environment_interaction().sample_foliage_bend(Vec3(last_pos.x, 0.0f, 0.95f));
                    destr_max_bend = std::max(destr_max_bend, std::sqrt(sample_b.x * sample_b.x + sample_b.z * sample_b.z));
                }
                if (tick > 0ULL && (tick % 12ULL) == 0ULL) {
                    const float rx = courtyard_water_center.x + 0.35f * std::sin(static_cast<float>(tick) * 0.15f);
                    if (auto rid = r.environment_interaction().emit_surface_ripple(
                            Float3{rx, courtyard_water_center.y, courtyard_water_center.z},
                            4.5f, 2.8f, 0.85f, 0.065f, 0.85f); rid.has_value() && *rid != 0u) {
                        ++destr_ripples_emitted;
                    }
                }
                if (!r.environment_interaction().surface_ripples().empty()) {
                    const float h0 = std::abs(r.environment_interaction().sample_ripple_height(
                        Float2{courtyard_water_center.x + 0.25f, courtyard_water_center.z}));
                    const float h1 = std::abs(r.environment_interaction().sample_ripple_height(
                        Float2{courtyard_water_center.x - 0.30f, courtyard_water_center.z + 0.20f}));
                    destr_max_ripple_mm = std::max(destr_max_ripple_mm, std::max(h0, h1) * 1000.0f);
                }

                // Breach CourtyardBarricade on tick 44 via focused base strikes -> direct base fracture + BFS upper collapse + pooled debris + NavMesh breach!
                if (!barricade_breached && tick == 44ULL &&
                    courtyard_barricade_ent.is_valid() && r.world().is_alive(courtyard_barricade_ent) &&
                    r.destruction().is_registered(courtyard_barricade_ent)) {
                    barricade_breached = true;
                    // Strike only the grounded foundation base so unsupported upper chunks collapse via BFS!
                    const Vec3 base_hits[2] = {
                        Vec3(0.0f, 0.05f, -2.35f),
                        Vec3(0.0f, 0.05f, -0.85f)
                    };
                    bool breached_now = false;
                    for (const Vec3& hp : base_hits) {
                        if (auto ires = r.apply_destruction_impact(
                                courtyard_barricade_ent, hp, 0.72f, 120.0f, 18.0f); ires.has_value()) {
                            destr_chunks_fractured += ires->chunks_fractured_direct;
                            destr_chunks_collapsed += ires->chunks_collapsed_unsupported;
                            destr_debris_spawned += ires->debris_spawned;
                            breached_now = breached_now || ires->navmesh_breached_now;
                        }
                    }
                    if (breached_now) {
                        const Vec3 probe_a(-2.8f, 0.0f, -1.6f);
                        const Vec3 probe_b(2.8f, 0.0f, -1.6f);
                        if (auto p_post = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b);
                            p_post && p_post->complete) {
                            destr_nav_breached = (nav_straight_len > 1.0f &&
                                                  p_post->total_length <= nav_straight_len + 0.35f);
                        }
                        if (pickup_vfx_ent.is_valid() && r.world().is_alive(pickup_vfx_ent)) {
                            r.trigger_particle_burst(pickup_vfx_ent, 32u);
                        }
                        if (r.audio() && r.audio()->is_initialized() && horn_clip_id != 0u) {
                            const auto vh = r.audio()->play_clip(
                                horn_clip_id, 0.75f, 0.90f, false, true,
                                Vec3(0.0f, 0.75f, -1.6f), Vec3::zero(), 1.0f, 35.0f);
                            if (vh != audio::kInvalidVoice) ++audio_voices;
                        }
                    }
                    // Emit a basin ripple from the barricade shockwave
                    if (auto rid = r.environment_interaction().emit_surface_ripple(
                            courtyard_water_center, 5.2f, 3.1f, 0.90f, 0.09f, 0.80f); rid.has_value() && *rid != 0u) {
                        ++destr_ripples_emitted;
                    }
                }
            }
        };

        std::function<bool()> pending_level2_transition;

        hooks.on_after_fixed_tick = [&](ActiveRuntime& r, uint64_t) -> Status {
            if (r.animation() && player_ent.is_valid() && r.world().is_alive(player_ent)) {
                const auto fpres = r.animation()->last_foot_placement_result(player_ent);
                if (fpres.valid && (fpres.left_hit || fpres.right_hit)) {
                    ++foot_ik_grounded_ticks;
                    foot_ik_max_pelvis_drop = std::max(foot_ik_max_pelvis_drop, std::abs(fpres.pelvis_offset_y));
                }
                if (aim_ik_idx != SIZE_MAX) {
                    const auto ares = r.animation()->last_aim_ik_result(player_ent, aim_ik_idx);
                    if (ares.valid) {
                        aim_ik_max_yaw_deg = std::max(aim_ik_max_yaw_deg, std::abs(ares.applied_yaw_deg));
                    }
                }
                if (hand_ik_idx != SIZE_MAX) {
                    const auto hres = r.animation()->last_hand_ik_result(player_ent, hand_ik_idx);
                    if (hres.valid && hres.effective_weight > 0.05f) {
                        ++hand_ik_engaged_ticks;
                        hand_ik_min_err = std::min(hand_ik_min_err, hres.final_error);
                    }
                }
                if (const auto* mm = r.animation()->get_motion_matcher(player_ent)) {
                    mm_searches = std::max(mm_searches, mm->total_searches());
                    mm_cuts = std::max(mm_cuts, mm->total_cuts());
                    mm_pruned_pct = std::max(mm_pruned_pct, mm->last_pruned_ratio() * 100.0f);
                    mm_max_skate_mm = std::max(mm_max_skate_mm, mm->foot_lock().max_planted_skate_m * 1000.0f);
                }
                if (const auto* in = r.animation()->get_inertializer(player_ent)) {
                    inertial_cuts = std::max(inertial_cuts, in->cut_count);
                }
                if (const auto* cr = r.animation()->get_control_rig(player_ent)) {
                    ++crig_eval_ticks;
                    const auto fab = cr->last_node_result("LeftArmFabrik");
                    if (fab.valid) {
                        crig_fabrik_min_err = std::min(crig_fabrik_min_err, fab.final_error);
                    }
                    if (const auto* sp = cr->spring_state("HeroCrestSpring")) {
                        crig_spring_steps = std::max(crig_spring_steps, sp->step_count);
                    }
                    const auto sp_res = cr->last_node_result("HeroCrestSpring");
                    if (sp_res.valid) {
                        crig_spring_max_deg = std::max(crig_spring_max_deg, sp_res.metric);
                    }
                    const auto fl_res = cr->last_node_result("LeftFootContactLock");
                    if (fl_res.valid) {
                        ++crig_floor_lock_ticks;
                    }
                }
                if (hero_to_scout_retarget.is_valid()) {
                    if (const auto* sm = r.world().get<ecs::SkinnedMeshComponent>(player_ent)) {
                        if (const auto* hero_asset = r.animation()->get_skinned_asset(sm->skeleton_asset_id)) {
                            const auto hero_pose = r.animation()->entity_local_pose(player_ent);
                            if (hero_pose.size() >= hero_asset->skeleton.joint_count()) {
                                const auto rstats = animation::retarget_pose(
                                    hero_to_scout_retarget, hero_asset->skeleton, hero_pose,
                                    agile_scout_skel, scout_pose_scratch);
                                if (rstats.valid && rstats.bones_retargeted > 0u) {
                                    animation::compute_skin_matrices(agile_scout_skel, scout_pose_scratch, scout_skin_scratch);
                                    bool finite_ok = true;
                                    for (const Mat4& m : scout_skin_scratch) {
                                        if (!std::isfinite(m.cols[3].x) || !std::isfinite(m.cols[3].y) || !std::isfinite(m.cols[3].z)) {
                                            finite_ok = false;
                                            break;
                                        }
                                    }
                                    if (finite_ok) {
                                        ++retarget_ticks;
                                        retarget_bones = std::max(retarget_bones, rstats.bones_retargeted);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (portal_triggered && current_level == 1u && !opts.no_level2 && pending_level2_transition) {
                portal_triggered = false;
                if (!pending_level2_transition()) {
                    return std::unexpected(make_error(
                        ErrorCode::Internal, "Level 1 -> Level 2 transition failed"));
                }
            }
            return {};
        };

        hooks.on_variable_update = [&](ActiveRuntime& r, float, float) {
            if (current_level == 1u && courtyard_water_mesh_id != 0ULL &&
                !r.environment_interaction().surface_ripples().empty()) {
                if (auto wmesh = r.environment_interaction().build_water_ripple_mesh(
                        courtyard_water_center, courtyard_water_half_extents, 12u, 8u); wmesh.has_value()) {
                    (void)r.assets().register_mesh("proc://aether_courtyard_water", *wmesh);
#if !defined(STRATUM_NO_VULKAN)
                    if (r.renderer().is_initialized()) {
                        (void)r.renderer().update_dynamic_mesh_vertices(courtyard_water_mesh_id, *wmesh);
                    }
#endif
                }
            }
#if !defined(STRATUM_NO_VULKAN)
            if (r.renderer().is_initialized()) {
                custom_mats = std::max(custom_mats, r.renderer().custom_material_count());
                custom_mat_draws = std::max(custom_mat_draws, r.last_frame_stats().custom_material_draws);
            }
#endif
            const auto pstats = r.particles().stats();
            particles_alive = std::max(particles_alive, pstats.particles_alive);
            sub_emits = std::max(sub_emits, pstats.sub_emits);
            ribbon_verts = std::max(ribbon_verts, pstats.ribbon_verts);
            if (citadel_vfx_ent.is_valid()) {
                if (const auto* g = r.particles().find_vfx_graph(citadel_vfx_ent)) {
                    const auto vst = g->stats();
                    vfx_stages = std::max(vfx_stages, vst.stage_count);
                    vfx_collisions = std::max(vfx_collisions, vst.collision_events);
                    vfx_sub_emits = std::max(vfx_sub_emits, vst.sub_emitter_events);
                    vfx_ribbon_verts = std::max(vfx_ribbon_verts, vst.ribbon_verts);
                    vfx_mesh_alive = std::max(vfx_mesh_alive, vst.mesh_alive);
                    if (const auto* es = g->find_stage("curl_embers")) {
                        vfx_curl_alive = std::max(vfx_curl_alive, es->alive_count);
                    }
                }
            }

            if (enable_profiler && r.job_system() != nullptr) {
                const auto h = r.job_system()->parallel_for(4u, 1u, [](uint32_t, uint32_t) {
                    STRATUM_PROFILE_CAT("Aether::WorkerTelemetry", "jobs");
                    uint64_t acc = 0ULL;
                    for (uint32_t k = 0u; k < 128u; ++k) {
                        acc += static_cast<uint64_t>(k) * 2654435761ULL;
                    }
                    if (acc == 1ULL) {
                        core::log_trace("AetherCitadel", "worker");
                    }
                });
                r.job_system()->wait(h);
            }
        };

        bool runtime_ready = true;
        if (auto st = rt.init(cfg, std::move(hooks)); !st) {
            runtime_error_msg = "EngineRuntime init failed: " + st.error().message;
            core::log_error("AetherCitadel", "{}", runtime_error_msg);
            runtime_ready = false;
        }
#if !defined(STRATUM_NO_VULKAN)
        if (runtime_ready && rt.renderer().is_initialized()) {
            active_backend_name = std::string(rt.renderer().active_backend_name());
            hw_feature_report = rt.renderer().hardware_feature_report();
            if (hw_feature_report.selected_device.has_value()) {
                const auto& sd = *hw_feature_report.selected_device;
                gpu_device_name = sd.device_name;
                gpu_driver_str = sd.driver_info.empty()
                    ? sd.driver_name
                    : (sd.driver_name + " " + sd.driver_info);
                gpu_dedicated_vram_bytes = sd.dedicated_vram_bytes;
            } else if (const auto* alt = rt.renderer().active_rhi_device()) {
                gpu_device_name = alt->capabilities().device_name;
                gpu_driver_str = alt->capabilities().driver_info;
                gpu_dedicated_vram_bytes = alt->capabilities().dedicated_vram_bytes;
            }
        }
#endif
        if (runtime_ready && opts.no_plugin) {
            if (auto lst = load_game_scene(rt, level1_path); !lst) {
                runtime_error_msg = "Fallback Level 1 load failed: " + lst.error().message;
                core::log_error("AetherCitadel", "{}", runtime_error_msg);
                runtime_ready = false;
            }
        }
        if (runtime_ready) {
            rt.set_rng_seed(0xAE74E2ULL);
            if (!opts.debug_trace_path.empty()) {
                rt.set_gameplay_debugger_enabled(true);
                rt.gameplay_debugger().set_session_info(
                    "AetherCitadel",
                    rt.scene_doc().name,
                    rt.active_scene_hash(),
                    rt.rng_seed(),
                    rt.clock().fixed_dt());
            }
        }

        // Attach Rank 4/5 ReplayRecorder or ReplayPlayer
        runtime::ReplayRecorder recorder;
        runtime::ReplayPlayer player;
        const bool is_replaying = !opts.replay_in_path.empty();
        if (runtime_ready && is_replaying) {
            if (auto st = player.load(opts.replay_in_path); !st) {
                replay_ok = false;
                runtime_error_msg = "Replay load failed: " + st.error().message;
                core::log_error("AetherCitadel", "{}", runtime_error_msg);
                runtime_ready = false;
            } else {
                rt.clock().set_fixed_dt(player.data().header.fixed_dt);
                if (auto pst = rt.start_replay_playback(&player); !pst) {
                    replay_ok = false;
                    runtime_error_msg = "Replay header validation failed: " + pst.error().message;
                    core::log_error("AetherCitadel", "{}", runtime_error_msg);
                    runtime_ready = false;
                }
            }
        } else if (runtime_ready && !opts.replay_out_path.empty()) {
            if (auto st = rt.start_replay_recording(&recorder, 1u); !st) {
                runtime_error_msg = "Replay recording failed to start: " + st.error().message;
                core::log_error("AetherCitadel", "{}", runtime_error_msg);
                runtime_ready = false;
            }
        }

        auto make_custom_bag = [&]() -> scene::SaveCustomBag {
            scene::SaveCustomBag bag{};
            bag.set_int("relics", static_cast<int64_t>(relics_collected));
            bag.set_int("score", game_score);
            bag.set_int("level", static_cast<int64_t>(current_level));
            bag.set_double("hero_hp", static_cast<double>(hero_hp));
            bag.set_bool("ccd_hit", ccd_hit);
            bag.set_vec3("player_pos", last_pos);
            return bag;
        };

        auto run_verify_save_and_bak = [&]() -> bool {
            const bool using_temp = opts.save_slot_path.empty();
            const std::filesystem::path slot_path = using_temp
                ? (core::os_temp_dir() / ("aether_citadel_save_" + std::to_string(core::os_pid()) + ".stsave"))
                : opts.save_slot_path;
            const std::filesystem::path bak_path = scene::save_backup_path(slot_path);

            // 1. Save initial backup snapshot (save #1), then advance at most 1 budgeted tick
            //    and write save #2 with rotate_backup=true so primary and .bak are distinct valid saves!
            const uint64_t save1_tick = rt.clock().fixed_tick();
            const scene::SaveCustomBag bag1 = make_custom_bag();
            if (auto w1 = rt.save_to_slot(slot_path, bag1, scene::SaveFormat::Binary, false); !w1) {
                core::log_error("AetherCitadel", "Save #1 failed: {}", w1.error().message);
                return false;
            }
            if (!rt.target_tick_reached()) {
                if (auto st = rt.step_frame_with_budget(rt.clock().fixed_dt_f32(), 1u); !st) {
                    return false;
                }
            }
            const uint64_t saved_tick = rt.clock().fixed_tick();
            const uint64_t saved_world_hash = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            const uint64_t saved_full_hash = rt.compute_simulation_state_hash();
            const uint64_t saved_ai_hash = rt.ai() ? rt.ai()->compute_state_hash(&rt.world()) : 0ULL;
            const uint64_t saved_seq_hash = rt.sequence_player().compute_state_hash();
            std::optional<particles::VfxGraphInstance::Snapshot> saved_vfx_snap;
            if (citadel_vfx_ent.is_valid()) {
                if (const auto* g = rt.particles().find_vfx_graph(citadel_vfx_ent)) {
                    saved_vfx_snap = g->capture_snapshot();
                }
            }
            const physics::CharacterController::StateSnapshot saved_cc_snap = cc.capture_snapshot();
            const std::unordered_set<std::string> saved_collected_relics = collected_relic_names;
            const uint32_t saved_relics = relics_collected;
            const int64_t saved_score = game_score;
            const float saved_hero_hp = hero_hp;
            const float saved_hero_energy = hero_energy;
            const bool saved_ccd_hit = ccd_hit;
            const bool saved_ccd_orb_fired = ccd_orb_fired;
            const bool saved_barricade_breached = barricade_breached;
            const bool saved_portal_triggered = portal_triggered;
            const bool saved_victory = victory;
            const float saved_plat_phase = platform_phase_sec;
            const Vec3 saved_last_pos = last_pos;
            const bool was_recording = (rt.replay_recorder() != nullptr && rt.replay_recorder()->is_recording());
            const scene::SaveCustomBag bag2 = make_custom_bag();
            if (auto w2 = rt.save_to_slot(slot_path, bag2, scene::SaveFormat::Binary, true); !w2) {
                core::log_error("AetherCitadel", "Save #2 failed: {}", w2.error().message);
                return false;
            }
            if (rt.is_gameplay_debugger_enabled()) [[unlikely]] {
                (void)rt.record_gameplay_event_named(
                    runtime::GameplayEventCategory::SaveLoad,
                    "AetherCitadel",
                    "save_slot_written",
                    "Mid-game save #2 written with .bak rotation");
            }

            // Preserve original valid save #2 bytes before testing corruption & .bak fallback
            std::vector<uint8_t> valid_primary_bytes;
            {
                std::ifstream ifs(slot_path, std::ios::binary);
                valid_primary_bytes.assign(
                    (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            }
            if (valid_primary_bytes.size() <= scene::kSaveHeaderBytes + 4u) {
                return false;
            }

            // Detach active replay recorder/player during negative/fallback/mutation stress frames
            // so synthetic mutation frames do not corrupt recorded ticks or playback cursor!
            if (is_replaying) {
                rt.set_replay_player(nullptr);
            }
            if (was_recording) {
                rt.set_replay_recorder(nullptr);
            }

            // 2. Corrupt primary save -> verify strict load_from_slot rejects without mutating world!
            std::vector<uint8_t> corrupt_bytes = valid_primary_bytes;
            corrupt_bytes[corrupt_bytes.size() - 3u] ^= 0xFFu;
            {
                std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(corrupt_bytes.data()),
                          static_cast<std::streamsize>(corrupt_bytes.size()));
            }
            scene::SaveCustomBag dummy_bag{};
            auto bad_res = rt.load_from_slot(slot_path, &dummy_bag);
            if (bad_res.has_value() || bad_res.error().code != ErrorCode::ParseError) {
                core::log_error("AetherCitadel", "Corrupt save was not rejected with ParseError");
                return false;
            }
            if (rt.compute_simulation_state_hash() != saved_full_hash) {
                core::log_error("AetherCitadel", "Corrupt save rejection mutated live world");
                return false;
            }

            // 2b. Rank 3 Transactional Fault-Injection: valid-checksum save with missing .stseq
            //     must reject cleanly and preserve live world/AI/sequence/particles/clock bit-for-bit!
            auto cap_fault = rt.capture_save_data(bag2);
            if (!cap_fault) {
                core::log_error("AetherCitadel", "Fault-injection save capture failed: {}",
                                cap_fault.error().message);
                return false;
            }
            {
                scene::SaveGameData fault_save = std::move(*cap_fault);
                scene::SaveSequenceState bad_seq{};
                bad_seq.sequence_uri = "nonexistent_rank3_fault.stseq";
                bad_seq.sequence_name = "FaultSeq";
                bad_seq.time_sec = 0.25f;
                bad_seq.playback_rate = 1.0f;
                bad_seq.playing = true;
                fault_save.meta.active_sequence = std::move(bad_seq);
                const uint64_t pre_part_hash = rt.particles().compute_state_hash(&rt.world());
                scene::SaveCustomBag fault_bag{};
                auto fault_res = rt.apply_save_data(fault_save, &fault_bag);
                if (fault_res.has_value()) {
                    core::log_error("AetherCitadel", "Fault-injected missing .stseq save was not rejected");
                    return false;
                }
                if (rt.compute_simulation_state_hash() != saved_full_hash ||
                    rt.clock().fixed_tick() != saved_tick ||
                    (rt.ai() && rt.ai()->compute_state_hash(&rt.world()) != saved_ai_hash) ||
                    rt.sequence_player().compute_state_hash() != saved_seq_hash ||
                    rt.particles().compute_state_hash(&rt.world()) != pre_part_hash ||
                    !fault_bag.empty()) {
                    core::log_error("AetherCitadel", "Fault-injected save mutated live world state");
                    return false;
                }
            }

            // 3. Test load_from_slot_with_fallback on corrupted primary -> must recover cleanly from .bak!
            scene::SaveCustomBag fb_bag{};
            auto fb_res = rt.load_from_slot_with_fallback(slot_path, &fb_bag);
            if (!fb_res || !fb_res->used_backup || rt.clock().fixed_tick() != save1_tick) {
                core::log_error("AetherCitadel", "Save .bak fallback failed (tick={}/{})",
                                rt.clock().fixed_tick(), save1_tick);
                return false;
            }
            bak_fallback_ok = true;

            // 4. Restore valid primary .stsave, advance 8 throwaway mutation frames (with target_tick
            //    temporarily lifted via RAII guard), reload primary & verify bit-exact match!
            {
                std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(valid_primary_bytes.data()),
                          static_cast<std::streamsize>(valid_primary_bytes.size()));
            }
            {
                const std::optional<uint64_t> prev_target = rt.target_tick();
                struct TargetTickGuard {
                    ActiveRuntime& runtime;
                    std::optional<uint64_t> saved;
                    ~TargetTickGuard() {
                        if (saved.has_value()) {
                            runtime.set_target_tick(*saved);
                        } else {
                            runtime.clear_target_tick();
                        }
                    }
                } target_guard{rt, prev_target};
                rt.clear_target_tick();
                for (int mf = 0; mf < 8; ++mf) {
                    if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
                }
            }
            scene::SaveCustomBag restored_bag{};
            auto lres = rt.load_from_slot(slot_path, &restored_bag);
            if (!lres) {
                core::log_error("AetherCitadel", "Primary save reload failed: {}", lres.error().message);
                return false;
            }

            // Restore local AetherCitadel game state & rebind sentinel_bindings to the restored CrowdManager
            // (DO NOT call rebuild_nav_and_crowd, which would wipe the restored CrowdManager state!)
            collected_relic_names = saved_collected_relics;
            relics_collected = saved_relics;
            game_score = saved_score;
            hero_hp = saved_hero_hp;
            hero_energy = saved_hero_energy;
            ccd_hit = saved_ccd_hit;
            ccd_orb_fired = saved_ccd_orb_fired;
            barricade_breached = saved_barricade_breached;
            portal_triggered = saved_portal_triggered;
            victory = saved_victory;
            platform_phase_sec = saved_plat_phase;
            last_pos = saved_last_pos;
            cc.restore_snapshot(saved_cc_snap);
            if (opts.p3_all) {
                hero_cape_ent = ecs::Entity::null();
                hero_hair_ent = ecs::Entity::null();
                aether_sky_ent = ecs::Entity::null();
                rt.world().each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                    const std::string_view nm(nc.name);
                    if (nm == "HeroCape") hero_cape_ent = e;
                    else if (nm == "HeroHair") hero_hair_ent = e;
                    else if (nm == "AetherSky") aether_sky_ent = e;
                    else if (nm == "SanctumPortalPedestal") portal_pedestal_ent = e;
                    else if (nm == "CitadelArcaneVfx") citadel_vfx_ent = e;
                });
            }
            if (saved_vfx_snap.has_value() && citadel_vfx_ent.is_valid()) {
                if (rt.particles().attach_vfx_graph(citadel_vfx_ent, saved_vfx_snap->asset).has_value()) {
                    if (auto* g = rt.particles().find_vfx_graph(citadel_vfx_ent)) {
                        g->restore_snapshot(*saved_vfx_snap);
                    }
                }
            }
            sentinel_bindings.clear();
            rt.world().each<ecs::TransformComponent, ecs::NavAgentComponent>(
                [&](ecs::Entity ent, const ecs::TransformComponent& tf, const ecs::NavAgentComponent& nac) {
                    if (!nac.enabled || nac.agent_handle == nav::kInvalidCrowdAgent) return;
                    if (crowd.get_agent(nac.agent_handle) != nullptr) {
                        sentinel_bindings.push_back(SentinelBinding{nac.agent_handle, ent, tf.position.y});
                    }
                });
            update_hud_widgets(rt);

            const uint64_t restored_full_hash = rt.compute_simulation_state_hash();
            bool ok =
                (rt.clock().fixed_tick() == saved_tick) &&
                (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) == saved_world_hash) &&
                (restored_full_hash == saved_full_hash) &&
                (!rt.ai() || rt.ai()->compute_state_hash(&rt.world()) == saved_ai_hash) &&
                (rt.sequence_player().compute_state_hash() == saved_seq_hash) &&
                (restored_bag.get_int("relics") == static_cast<int64_t>(saved_relics)) &&
                (restored_bag.get_int("score") == saved_score);

            if (is_replaying) {
                if (auto sst = player.seek_for_resumed_session(saved_tick, restored_full_hash); !sst) {
                    core::log_error("AetherCitadel", "Replay resume seek failed: {}", sst.error().message);
                    ok = false;
                } else if (auto pst = rt.start_replay_playback(&player); !pst) {
                    core::log_error("AetherCitadel", "Replay resume playback attach failed: {}", pst.error().message);
                    ok = false;
                }
            } else if (was_recording) {
                rt.set_replay_recorder(&recorder);
            }

            if (using_temp) {
                std::error_code ec;
                std::filesystem::remove(slot_path, ec);
                std::filesystem::remove(bak_path, ec);
            }
            return ok;
        };

        auto run_verify_pause_menu = [&]() -> bool {
            if (rt.ui_context() == nullptr) return false;
            const uint64_t tick_before = rt.clock().fixed_tick();
            const double sim_before = rt.clock().sim_time();
            const ui::UiNodeId prev_focused = rt.ui().input_router().focused_node();
            const bool prev_pause_visible =
                rt.ui().tree().get(pause_panel) ? rt.ui().tree().get(pause_panel)->visible : false;
            const float prev_pause_opacity =
                rt.ui().tree().get(pause_panel) ? rt.ui().tree().get(pause_panel)->anim_opacity : 1.0f;
            const platform::InputSystem prev_raw_input = rt.input();
            const runtime::FixedStepInputBuffer::StateSnapshot prev_input_buf =
                rt.input_buffer().capture_snapshot();

            pause_menu_open = true;
            pause_resume_clicked = false;
            rt.clock().set_paused(true);
            if (auto* pp = rt.ui().tree().get(pause_panel)) {
                pp->visible = true;
                pp->anim_opacity = 0.0f;
            }

            ui::UiTweenDesc tw{};
            tw.target = pause_panel;
            tw.property = ui::UiTweenProperty::Opacity;
            tw.from_value = 0.0f;
            tw.to_value = 1.0f;
            tw.duration = 0.12f;
            tw.easing = ui::UiEasing::EaseOutQuad;
            tw.use_unscaled_time = true;
            (void)rt.ui().animator().start(std::move(tw));

            // Step 10 frames while paused: sim clock MUST stay frozen while unscaled tween reaches 1.0!
            for (int pf = 0; pf < 10; ++pf) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            }
            const bool sim_frozen =
                (rt.clock().fixed_tick() == tick_before) &&
                (std::abs(rt.clock().sim_time() - sim_before) <= 1e-12);
            const auto* pp = rt.ui().tree().get(pause_panel);
            const bool tween_completed = (pp != nullptr && pp->anim_opacity >= 0.99f);

            // Navigate Pause Menu via injected controller input (Down -> Up -> Confirm Resume!)
            rt.ui().input_router().set_focus(rt.ui().tree(), pause_resume_btn);
            rt.input().inject_axis(platform::AxisId::MoveY, -1.0f); // move focus down -> Save
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            const bool moved_down = (rt.ui().input_router().focused_node() == pause_save_btn);

            rt.input().inject_axis(platform::AxisId::MoveY, 1.0f);  // move focus up -> Resume
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            const bool moved_up = (rt.ui().input_router().focused_node() == pause_resume_btn);

            rt.input().inject_axis(platform::AxisId::MoveY, 0.0f);
            rt.input().inject_action(platform::ActionId::Jump, true); // Confirm -> Resume!
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            rt.input().inject_action(platform::ActionId::Jump, false);

            // Restore pre-pause UI focus/overlay state and input buffer so replay checkpoints match bit-exact
            if (auto* pp_restore = rt.ui().tree().get(pause_panel)) {
                pp_restore->visible = prev_pause_visible;
                pp_restore->anim_opacity = prev_pause_opacity;
            }
            rt.ui().input_router().set_focus(rt.ui().tree(), prev_focused);
            rt.input() = prev_raw_input;
            rt.input_buffer().restore_snapshot(prev_input_buf);

            return sim_frozen && tween_completed && moved_down && moved_up &&
                   pause_resume_clicked && !rt.clock().is_paused();
        };

        auto capture_p3_telemetry = [&]() {
#if !defined(STRATUM_NO_VULKAN)
            if (rt.renderer().is_initialized()) {
                render::FrameStats pfs{};
                (void)rt.flush_and_readback_stats(pfs);
                active_backend_name = std::string(rt.renderer().active_backend_name());
                hw_feature_report = rt.renderer().hardware_feature_report();
                if (hw_feature_report.selected_device.has_value()) {
                    const auto& sd = *hw_feature_report.selected_device;
                    gpu_device_name = sd.device_name;
                    gpu_driver_str = sd.driver_info.empty()
                        ? sd.driver_name
                        : (sd.driver_name + " " + sd.driver_info);
                    gpu_dedicated_vram_bytes = sd.dedicated_vram_bytes;
                } else if (const auto* alt = rt.renderer().active_rhi_device()) {
                    gpu_device_name = alt->capabilities().device_name;
                    gpu_driver_str = alt->capabilities().driver_info;
                    gpu_dedicated_vram_bytes = alt->capabilities().dedicated_vram_bytes;
                }
                if (rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan &&
                    rt.renderer().context().is_initialized()) {
                    const auto vrep = rt.renderer().context().validation_report();
                    vk_validation_enabled = vrep.validation_enabled;
                    vk_sync_validation_enabled = vrep.sync_validation_enabled;
                    vk_validation_errors = std::max(vk_validation_errors, vrep.error_count);
                    vk_sync_errors = std::max(vk_sync_errors, vrep.sync_error_count);
                }
                const auto& rcfg = rt.renderer().config();
                if (rcfg.enable_ddgi) {
                    ddgi_on = true;
                    ddgi_probes = std::max(ddgi_probes, rt.renderer().ddgi_gpu_stats().probe_count);
                }
                if (rcfg.enable_virtual_geometry) {
                    vgeo_on = true;
                    const auto& vs = rt.renderer().vgeo_gpu_stats();
                    vgeo_mesh_shader = vgeo_mesh_shader || vs.using_mesh_shaders;
                    vgeo_clusters = std::max(vgeo_clusters, vs.drawn_clusters);
                }
                if (rcfg.enable_virtual_texturing) {
                    vt_on = true;
                    const auto& vts = rt.renderer().vt_gpu_stats();
                    vt_resident = std::max(vt_resident, vts.resident_tiles);
                    vt_vram_mb = std::max(vt_vram_mb, static_cast<double>(vts.total_vt_vram_bytes) / (1024.0 * 1024.0));
                }
                const auto& rts = rt.renderer().rt_gpu_stats();
                if (rts.active) {
                    rt_on = true;
                    rt_blas = std::max(rt_blas, rts.blas_count);
                    rt_tlas = std::max(rt_tlas, rts.tlas_instances);
                    rt_refits = std::max(rt_refits, rts.blas_refits_last_frame);
                    rt_gi_on = rt_gi_on || rts.rt_gi_active;
                }
                const auto& ups = rt.renderer().upscaler_stats();
                up_requested = rcfg.enable_upscaling
                    ? std::string(render::upscaler_backend_name(rcfg.upscaler_backend))
                    : std::string("off");
                up_quality = std::string(render::upscaler_quality_name(rcfg.upscaler_quality));
                up_sharpness = rcfg.upscaler_sharpness;
                if (ups.active) {
                    up_on = true;
                    up_backend = ups.active_backend_name;
                    up_fallback = ups.fallback_active;
                    up_rw = ups.render_width;
                    up_rh = ups.render_height;
                    up_dw = ups.display_width;
                    up_dh = ups.display_height;
                    up_lod_bias = ups.mip_lod_bias;
                    up_jitter_phases = ups.jitter_phase_count;
                    up_camera_cut_resets = std::max(up_camera_cut_resets, ups.camera_cut_reset_count);
                    up_dispatch_failures = std::max(up_dispatch_failures, ups.dispatch_failures);
                    up_consecutive_failures = ups.consecutive_failures;
                    up_recovery_fallbacks = std::max(up_recovery_fallbacks, ups.recovery_fallbacks);
                    up_history_resets = std::max(up_history_resets, ups.history_resets);
                    up_cb_threshold = ups.circuit_breaker_threshold;
                    up_cb_tripped = up_cb_tripped || ups.circuit_breaker_tripped;
                    if (!ups.last_error_code.empty()) up_last_error_code = ups.last_error_code;
                    if (!ups.last_error_message.empty()) up_last_error_message = ups.last_error_message;
                    if (!ups.fallback_reason.empty()) up_fallback_reason = ups.fallback_reason;
                    up_ngx_detected = ups.ngx_runtime_detected;
                    up_dlss_supported = ups.ngx_dlss_supported;
                    up_fsr_detected = ups.fsr_runtime_detected;
                    up_fsr_supported = ups.fsr_supported;
                    up_xess_detected = ups.xess_runtime_detected;
                    up_xess_supported = ups.xess_supported;
                    up_probe_detail = ups.probe_detail;
                }
                if (pfs.cloth_hair_active) {
                    ch_on = true;
                    ch_cloth_verts = std::max(ch_cloth_verts, pfs.active_cloth_vertices);
                    ch_hair_strands = std::max(ch_hair_strands, pfs.active_hair_strands);
                }
                if (pfs.atmosphere_active) atmo_on = true;
                if (pfs.volumetric_clouds_active) clouds_on = true;
            }
#else
            active_backend_name = "software";
            uint32_t cpu_cloth_v = 0u;
            uint32_t cpu_hair_s = 0u;
            rt.world().each<ecs::ClothComponent>([&](ecs::Entity, const ecs::ClothComponent& cl) {
                if (const physics::ClothSim* csim = physics::get_cloth_sim(cl); csim && csim->is_initialized()) {
                    cpu_cloth_v += static_cast<uint32_t>(csim->vertex_count());
                }
            });
            rt.world().each<ecs::HairComponent>([&](ecs::Entity, const ecs::HairComponent& hr) {
                if (const physics::HairSim* hsim = physics::get_hair_sim(hr); hsim && hsim->is_initialized()) {
                    cpu_hair_s += static_cast<uint32_t>(hsim->guide_strand_count());
                }
            });
            if (cpu_cloth_v > 0u || cpu_hair_s > 0u) {
                ch_on = true;
                ch_cloth_verts = std::max(ch_cloth_verts, cpu_cloth_v);
                ch_hair_strands = std::max(ch_hair_strands, cpu_hair_s);
            }
#endif
            if (rt.scripts()) {
                bp_scripts = std::max(bp_scripts, rt.scripts()->vm_script_count());
                if (portal_pedestal_ent.is_valid() && rt.world().is_alive(portal_pedestal_ent)) {
                    for (const auto& w : rt.scripts()->inspect_entity_variables(rt.world(), portal_pedestal_ent)) {
                        if (w.name == "charge") bp_charge = std::max(bp_charge, w.float_val);
                        if (w.name == "portal_unlocked") bp_unlocked = bp_unlocked || w.bool_val;
                    }
                }
            }
        };

        auto transition_to_level2 = [&]() -> bool {
            // Snapshot Level 1 streaming/terrain/foliage/sequence/AI/P3 metrics before transitioning!
            capture_p3_telemetry();
#if !defined(STRATUM_NO_VULKAN)
            if (rt.renderer().is_initialized()) {
                render::FrameStats fs{};
                (void)rt.flush_and_readback_stats(fs);
                terrain_chunks = rt.renderer().terrain_gpu_stats().active_chunks;
                const auto fstats = rt.renderer().foliage_gpu_stats();
                foliage_layers = fstats.layer_count;
                foliage_instances = fstats.total_instances;
                custom_mats = std::max(custom_mats, rt.renderer().custom_material_count());
                custom_mat_draws = std::max(custom_mat_draws, rt.last_frame_stats().custom_material_draws);
            }
#endif
            if (rt.world_streamer() && rt.world_streamer()->is_initialized()) {
                const auto sst = rt.world_streamer()->stats();
                stream_loaded = sst.loaded_cells;
                stream_hlod = sst.hlod_cells;
                stream_migrations = sst.total_migrations;
                soak_stream_loads_total += sst.total_cells_committed;
                soak_stream_unloads_total += sst.total_cells_unloaded;
            }
            {
                const auto rstats = rt.assets().residency_stats();
                residency_resident = std::max(residency_resident, rstats.resident_count);
                residency_cpu_bytes = std::max(residency_cpu_bytes, rstats.cpu_used_bytes);
                residency_evictions = std::max(residency_evictions, rstats.evictions_total);
                residency_reloads = std::max(residency_reloads, rstats.reloads_total);
            }
            if (rt.ai()) {
                const auto ast = rt.ai()->stats();
                ai_agents = std::max(ai_agents, ast.agent_count);
                ai_alerts = std::max(ai_alerts, ast.alerted_agents);
                ai_stimuli += ast.stimuli_processed;
            }
            seq_cues = rt.sequence_player().cues_fired_total();
            seq_cam_restored = rt.sequence_player().camera_restored();
            player_disp += length(last_pos - start_pos);

            rt.detach_world_partition();
            rt.set_crowd_manager(nullptr);
            rt.set_navmesh(nullptr);
            rt.set_nav_obstacle_manager(nullptr);
            crowd.clear();
            nav_obstacles.clear();
            navmesh.clear();
            sentinel_bindings.clear();

            current_level = 2u;
            if (auto st = load_game_scene(rt, level2_path); !st) {
                core::log_error("AetherCitadel", "Level 2 transition failed: {}", st.error().message);
                return false;
            }
            ++level_transitions;

            // Verify Bug 0.2/0.6: failed external scene load preserves live Level 2 state untouched!
            const uint64_t l2_hash_before = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            const size_t l2_ents_before = rt.world().alive_count();
            const std::filesystem::path bad_scene =
                core::os_temp_dir() / ("aether_bad_scene_" + std::to_string(core::os_pid()) + ".stscene");
            {
                std::ofstream ofs(bad_scene, std::ios::binary | std::ios::trunc);
                ofs << "scene \"Broken\" { entity \"Bad\" { pos: [not_a_number, 0, 0] } \n";
            }
            auto bad_load = rt.load_scene_transactional(bad_scene, runtime::SceneTransitionMode::ReplaceWorld);
            {
                std::error_code ec;
                std::filesystem::remove(bad_scene, ec);
            }
            bad_reload_preserved =
                !bad_load.has_value() &&
                (rt.world().alive_count() == l2_ents_before) &&
                (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) == l2_hash_before);
            return bad_reload_preserved;
        };
        pending_level2_transition = transition_to_level2;

        // Main simulation loop
        const float frame_dt = 1.0f / static_cast<float>(opts.fps);
        const uint64_t target_ticks = is_replaying
            ? player.data().header.tick_count
            : (opts.sim_ticks_specified ? static_cast<uint64_t>(opts.sim_ticks)
                                        : (opts.frames_specified ? static_cast<uint64_t>(opts.max_frames) : 160ULL));
        expected_target_ticks = target_ticks;
        const uint64_t frames_per_tick = std::max<uint64_t>(
            2ULL, static_cast<uint64_t>(std::ceil(static_cast<double>(opts.fps) * rt.clock().fixed_dt())) + 1ULL);
        const uint64_t cap_u64 = (target_ticks > (UINT64_MAX - 64ULL) / frames_per_tick)
            ? static_cast<uint64_t>(UINT32_MAX)
            : std::min<uint64_t>(static_cast<uint64_t>(UINT32_MAX), target_ticks * frames_per_tick + 64ULL);
        const uint32_t max_frame_cap = opts.frames_specified ? opts.max_frames : static_cast<uint32_t>(cap_u64);

        bool save_verified_done = false;
        bool pause_verified_done = false;

        uint32_t soak_total_cycles = 1u;
        if (soak_mode) {
            soak_total_cycles = std::max(1u, opts.soak_cycles);
            if (opts.soak_hours > 0.0) {
                const uint64_t want_ticks = static_cast<uint64_t>(
                    std::ceil(opts.soak_hours * runtime::kGameplaySoakTicksPerHour60Hz));
                const uint32_t from_hours = std::max<uint32_t>(
                    2u,
                    static_cast<uint32_t>((want_ticks + target_ticks - 1ULL) /
                                          std::max<uint64_t>(1ULL, target_ticks)));
                soak_total_cycles = std::max(soak_total_cycles, from_hours);
            }
            soak_total_cycles = std::min<uint32_t>(soak_total_cycles, 5000u);
        }

        if (runtime_ready && opts.headless) {
            perf_frame_times_ms.reserve(std::min<uint32_t>(max_frame_cap, 2048u));
            perf_gpu_times_ms.reserve(std::min<uint32_t>(max_frame_cap, 2048u));
            std::vector<double> cycle_frame_ms;

            for (uint32_t soak_cycle = 0u; soak_cycle < soak_total_cycles; ++soak_cycle) {
                if (soak_cycle > 0u) {
                    victory = false;
                    relics_collected = 0u;
                    current_level = 1u;
                    collected_relic_names.clear();
                    platform_phase_sec = 0.0f;
                    hero_hp = 100.0f;
                    hero_energy = 100.0f;
                    game_score = 0;
                    portal_triggered = false;
                    ccd_orb_fired = false;
                    barricade_breached = false;
                    save_verified_done = false;
                    pause_verified_done = false;
                    rt.detach_world_partition();
                    rt.set_crowd_manager(nullptr);
                    rt.set_navmesh(nullptr);
                    rt.set_nav_obstacle_manager(nullptr);
                    crowd.clear();
                    nav_obstacles.clear();
                    navmesh.clear();
                    sentinel_bindings.clear();
                    rt.clock().reset();
                    rt.input_buffer().clear();
                    rt.set_rng_seed(0xAE74E4C1ULL);
                    if (auto rst = load_game_scene(rt, level1_path); !rst) {
                        runtime_error_msg = "Soak cycle " + std::to_string(soak_cycle) +
                            " Level 1 reload failed: " + rst.error().message;
                        break;
                    }
                }

                cycle_frame_ms.clear();
                rt.set_target_tick(target_ticks);
                uint32_t frames_run = 0u;
                while (!rt.target_tick_reached() && frames_run < max_frame_cap) {
                    const uint64_t rendered_before = rt.rendered_frame_count();
                    const auto f_t0 = std::chrono::steady_clock::now();
                    if (auto st = rt.step_frame(frame_dt); !st) {
                        runtime_error_msg = "Frame " + std::to_string(frames_run) + " failed: " + st.error().message;
                        core::log_error("AetherCitadel", "{}", runtime_error_msg);
                        if (is_replaying) {
                            replay_ok = false;
                        }
                        break;
                    }
                    const auto f_t1 = std::chrono::steady_clock::now();
                    const double f_ms = std::chrono::duration<double, std::milli>(f_t1 - f_t0).count();
                    cycle_frame_ms.push_back(f_ms);
                    // Steps that drew nothing are not frames; counting them hides the real frame cost.
                    const bool perf_frame = soak_cycle == 0u && frames_run >= 4u &&
                                            rt.rendered_frame_count() > rendered_before;
                    if (perf_frame) {
                        perf_frame_times_ms.push_back(f_ms);
                    }
#if !defined(STRATUM_NO_VULKAN)
                    if (rt.renderer().is_initialized()) {
                        const auto& lfs = rt.renderer().last_frame_stats();
                        if (perf_frame && lfs.total_gpu_ms > 0.0f) {
                            perf_gpu_times_ms.push_back(static_cast<double>(lfs.total_gpu_ms));
                        }
                    }
#endif
                    perf_max_draw_calls = std::max(perf_max_draw_calls, rt.rendered_draw_calls());
                    ++frames_run;

                    // Mid-game Save/Reload + Corrupt Rejection + .bak Fallback (once Relic 2 is collected in Level 1)
                    // Works identically during live play AND during `--replay-in` via `seek_for_resumed_session()`!
                    if (opts.verify_save_reload && !save_verified_done &&
                        current_level == 1u && relics_collected >= 2u) {
                        bool checkpoint_ready = !is_replaying;
                        if (is_replaying) {
                            const uint64_t next_tick = rt.clock().fixed_tick() + 1ULL;
                            for (const auto& cp : player.data().checkpoints) {
                                if (cp.tick == next_tick) {
                                    checkpoint_ready = true;
                                    break;
                                }
                            }
                        }
                        if (checkpoint_ready) {
                            save_verified_done = true;
                            save_ok = run_verify_save_and_bak();
                            if (!save_ok) {
                                runtime_error_msg = "Mid-game save/reload verification failed";
                                break;
                            }
                            ++soak_save_cycles_total;
                        }
                    }

                    // Interactive Pause Menu + Unscaled Tween + Controller Navigation Resume (also verified during replay!)
                    if (opts.verify_pause_menu && !pause_verified_done &&
                        current_level == 1u && relics_collected >= 2u) {
                        pause_verified_done = true;
                        pause_menu_ok = run_verify_pause_menu();
                        if (!pause_menu_ok) {
                            runtime_error_msg = "Pause menu verification failed";
                            break;
                        }
                    }

                    // Clean Level 1 -> Level 2 Sanctum transition when Hero enters SanctumPortal!
                    if (portal_triggered && current_level == 1u && !opts.no_level2) {
                        portal_triggered = false;
                        if (!transition_to_level2()) {
                            runtime_error_msg = "Level 1 -> Level 2 transition failed";
                            break;
                        }
                    }
                }

                if (!runtime_error_msg.empty()) {
                    break;
                }
                if (soak_mode && !victory) {
                    runtime_error_msg = "Soak cycle " + std::to_string(soak_cycle) +
                        " failed to achieve Victory (level=" + std::to_string(current_level) +
                        ", relics=" + std::to_string(relics_collected) + ")";
                    break;
                }

                soak_cumulative_ticks += rt.clock().fixed_tick();
                ++soak_cycles_completed;

                if (soak_mode) {
                    if (rt.world_streamer() && rt.world_streamer()->is_initialized()) {
                        const auto ws_st = rt.world_streamer()->stats();
                        soak_stream_loads_total += ws_st.total_cells_committed;
                        soak_stream_unloads_total += ws_st.total_cells_unloaded;
                    }
                    double cyc_p50 = 0.0;
                    double cyc_p99 = 0.0;
                    if (!cycle_frame_ms.empty()) {
                        std::sort(cycle_frame_ms.begin(), cycle_frame_ms.end());
                        const auto pct_at = [&](double p) -> double {
                            const double idx = p * static_cast<double>(cycle_frame_ms.size() - 1u);
                            const size_t lo = static_cast<size_t>(std::floor(idx));
                            const size_t hi = std::min(cycle_frame_ms.size() - 1u, lo + 1u);
                            const double frac = idx - static_cast<double>(lo);
                            return cycle_frame_ms[lo] + (cycle_frame_ms[hi] - cycle_frame_ms[lo]) * frac;
                        };
                        cyc_p50 = pct_at(0.50);
                        cyc_p99 = pct_at(0.99);
                    }
                    const platform::ProcessMemoryStats pm_cyc = platform::query_process_memory();
                    runtime::SoakSamplePoint sp{};
                    sp.sim_ticks = soak_cumulative_ticks;
                    sp.sim_hours = static_cast<double>(soak_cumulative_ticks) /
                                   runtime::kGameplaySoakTicksPerHour60Hz;
                    sp.tracked_live_bytes = MemoryTracker::total_live_bytes();
                    sp.rss_mib = static_cast<double>(pm_cyc.rss_bytes) / (1024.0 * 1024.0);
                    sp.cpp_heap_mib =
                        static_cast<double>(stratum::core::query_cpp_heap_bytes().value_or(0ULL)) / (1024.0 * 1024.0);
                    sp.ecs_live_entities = rt.world().alive_count();
                    sp.ecs_slot_capacity = rt.world().slot_capacity();
                    sp.ecs_archetype_count = static_cast<uint32_t>(rt.world().archetype_count());
                    sp.ecs_recycled_count = rt.world().recycled_count();
                    sp.asset_resident_bytes = rt.assets().residency_stats().cpu_used_bytes;
                    sp.p50_tick_ms = cyc_p50;
                    sp.p99_tick_ms = cyc_p99;
                    sp.save_reload_cycles = soak_save_cycles_total;
                    sp.stream_cell_loads = soak_stream_loads_total;
                    sp.stream_cell_unloads = soak_stream_unloads_total;
#if !defined(STRATUM_NO_VULKAN)
                    if (rt.renderer().is_initialized()) {
                        render::FrameStats fs_cyc{};
                        (void)rt.flush_and_readback_stats(fs_cyc);
                        const rhi::VramStats vs_cyc = rt.renderer().vram_stats();
                        sp.vram_used_mib = static_cast<double>(vs_cyc.tracked_used_bytes) / (1024.0 * 1024.0);
                        sp.vram_fragmentation_pct = rt.renderer().gpu_fragmentation_pct();
                        sp.gpu_slab_count = rt.renderer().gpu_slab_count();
                        uint32_t desc_pools = rt.renderer().descriptor_pool_count();
                        if (const auto* anim_gpu = dynamic_cast<const animation::AnimationSystem*>(rt.animation());
                            anim_gpu && anim_gpu->gpu_skinning().is_initialized()) {
                            desc_pools += anim_gpu->gpu_skinning().descriptor_pool_count();
                        }
                        sp.gpu_descriptor_pool_count = desc_pools;
                        if (rt.renderer().context().is_initialized()) {
                            sp.vvl_error_count = rt.renderer().context().validation_error_count();
                            sp.vvl_sync_error_count = rt.renderer().context().validation_sync_error_count();
                        }
                    }
#endif
                    soak_samples.push_back(sp);
                    if (pm_cyc.rss_bytes > 4096ULL * 1024ULL * 1024ULL) {
                        soak_aborted_rss = true;
                        break;
                    }
                }
            }

            if (runtime_error_msg.empty() && !opts.dump_ppm_path.empty()) {
                if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                    runtime_error_msg = "PPM dump failed: " + st.error().message;
                    core::log_error("AetherCitadel", "{}", runtime_error_msg);
                }
            }
        } else if (runtime_ready) {
#if !defined(STRATUM_NO_VULKAN)
            // Interactive windowed SDL3 + Vulkan playable mode!
            while (!rt.quit_requested() && !(rt.window().is_initialized() && rt.window().should_close())) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                    runtime_error_msg = "Windowed frame failed: " + st.error().message;
                    core::log_error("AetherCitadel", "{}", runtime_error_msg);
                    break;
                }
                if (portal_triggered && current_level == 1u && !opts.no_level2) {
                    portal_triggered = false;
                    (void)transition_to_level2();
                }
                if (opts.frames_specified && rt.clock().render_frame() >= opts.max_frames) {
                    break;
                }
            }
#else
            runtime_error_msg = "Windowed mode unavailable in pure-CPU build";
#endif
        }

        // Export Chrome Trace JSON if requested
        if (runtime_ready && enable_profiler) {
            const auto psnap = core::Profiler::snapshot();
            prof_frames = psnap.total_frames_recorded;
            prof_cpu_zones = psnap.cpu_zones.size();
            prof_gpu_spans = psnap.total_gpu_spans;
            if (auto est = core::Profiler::export_chrome_trace_json(opts.profile_trace_path); !est) {
                runtime_error_msg = "Profile trace export failed: " + est.error().message;
                core::log_error("AetherCitadel", "{}", runtime_error_msg);
            }
            core::Profiler::set_enabled(false);
            core::Profiler::clear();
            prof_guard.active = false;
        }

        if (runtime_ready && is_replaying) {
            if (runtime_error_msg.empty()) {
                auto vst = rt.verify_active_replay_complete(false);
                const auto& vr = player.verify_result();
                replay_ok = vst.has_value() && vr.verified;
                if (!replay_ok) {
                    const std::string reason = vst ? vr.mismatch_reason : vst.error().message;
                    core::log_error("AetherCitadel", "Replay verification failed: {}", reason);
                }
            } else {
                replay_ok = false;
            }
            rt.set_replay_player(nullptr);
        } else if (runtime_ready && !opts.replay_out_path.empty()) {
            recorder.finish();
            rt.set_replay_recorder(nullptr);
            if (runtime_error_msg.empty()) {
                if (auto st = recorder.save(opts.replay_out_path); !st) {
                    runtime_error_msg = "Replay save failed: " + st.error().message;
                    core::log_error("AetherCitadel", "{}", runtime_error_msg);
                }
            }
        }

        // Collect final metrics before teardown
        if (runtime_ready) {
            total_fixed_ticks = rt.clock().fixed_tick();
            final_state_hash = rt.compute_simulation_state_hash();
            if (!opts.debug_trace_path.empty() && rt.is_gameplay_debugger_enabled()) {
                if (!victory) {
                    (void)rt.record_gameplay_event(
                        runtime::GameplayEventCategory::AssertionFailure,
                        player_ent,
                        "defeat:victory_not_achieved",
                        "Aether Citadel finished without victory (relics=" +
                            std::to_string(relics_collected) + "/3, level=" +
                            std::to_string(current_level) + ", triggers=" +
                            std::to_string(triggers_fired) + ")",
                        static_cast<float>(relics_collected),
                        ecs::Entity::null(),
                        last_pos);
                }
                rt.gameplay_debugger().set_outcome(victory, victory ? "victory" : "defeat");
                const runtime::GameplayTrace dbg_trace = rt.export_gameplay_trace();
                if (auto tst = runtime::save_gameplay_trace_atomic(opts.debug_trace_path, dbg_trace); !tst) {
                    runtime_error_msg = "Gameplay debug trace save failed: " + tst.error().message;
                    core::log_error("AetherCitadel", "{}", runtime_error_msg);
                }
            }
            player_disp += length(last_pos - start_pos);
            if (rt.animation() && player_ent.is_valid() && rt.world().is_alive(player_ent)) {
                if (const auto* ag = rt.animation()->get_anim_graph(player_ent)) {
                    anim_state = std::string(ag->active_state_name());
                }
                if (ik2_idx != SIZE_MAX) {
                    ik2_err = rt.animation()->last_two_bone_ik_result(player_ent, ik2_idx).final_error;
                }
                if (fabrik_idx != SIZE_MAX) {
                    fabrik_err = rt.animation()->last_fabrik_ik_result(player_ent, fabrik_idx).final_error;
                }
            }
            const auto pstats = rt.particles().stats();
            particles_alive = std::max(particles_alive, pstats.particles_alive);
            sub_emits = std::max(sub_emits, pstats.sub_emits);
            ribbon_verts = std::max(ribbon_verts, pstats.ribbon_verts);
            if (citadel_vfx_ent.is_valid()) {
                if (const auto* g = rt.particles().find_vfx_graph(citadel_vfx_ent)) {
                    const auto vst = g->stats();
                    vfx_stages = std::max(vfx_stages, vst.stage_count);
                    vfx_collisions = std::max(vfx_collisions, vst.collision_events);
                    vfx_sub_emits = std::max(vfx_sub_emits, vst.sub_emitter_events);
                    vfx_ribbon_verts = std::max(vfx_ribbon_verts, vst.ribbon_verts);
                    vfx_mesh_alive = std::max(vfx_mesh_alive, vst.mesh_alive);
                    if (const auto* es = g->find_stage("curl_embers")) {
                        vfx_curl_alive = std::max(vfx_curl_alive, es->alive_count);
                    }
                }
            }

#if !defined(STRATUM_NO_VULKAN)
            if (rt.renderer().is_initialized()) {
                render::FrameStats fs{};
                (void)rt.flush_and_readback_stats(fs);
                shader_dir_str = rt.renderer().resolved_shader_dir().string();
                shader_dir_source = std::string(rhi::to_string(rt.renderer().resolved_shader_source()));
                external_shaders_loaded = rt.renderer().external_shaders_loaded();
                if (current_level == 1u) {
                    terrain_chunks = rt.renderer().terrain_gpu_stats().active_chunks;
                    const auto fstats = rt.renderer().foliage_gpu_stats();
                    foliage_layers = fstats.layer_count;
                    foliage_instances = fstats.total_instances;
                }
                custom_mats = std::max(custom_mats, rt.renderer().custom_material_count());
                custom_mat_draws = std::max(custom_mat_draws, rt.last_frame_stats().custom_material_draws);
            }
#endif
            if (current_level == 1u && rt.world_streamer() && rt.world_streamer()->is_initialized()) {
                const auto sst = rt.world_streamer()->stats();
                stream_loaded = sst.loaded_cells;
                stream_hlod = sst.hlod_cells;
                stream_migrations = sst.total_migrations;
            }
            {
                const auto rstats = rt.assets().residency_stats();
                residency_resident = std::max(residency_resident, rstats.resident_count);
                residency_cpu_bytes = std::max(residency_cpu_bytes, rstats.cpu_used_bytes);
                residency_evictions = std::max(residency_evictions, rstats.evictions_total);
                residency_reloads = std::max(residency_reloads, rstats.reloads_total);
            }
            if (rt.ai()) {
                const auto ast = rt.ai()->stats();
                ai_agents = std::max(ai_agents, ast.agent_count);
                ai_alerts = std::max(ai_alerts, ast.alerted_agents);
                ai_stimuli += ast.stimuli_processed;
            }
            if (current_level == 1u) {
                seq_cues = rt.sequence_player().cues_fired_total();
                seq_cam_restored = rt.sequence_player().camera_restored();
            }
            plugins_loaded = rt.plugin_manager().plugin_count();
            if (rt.plugin_manager().has_mcp_tool("aether.game_state")) {
                if (auto pst = rt.plugin_manager().call_mcp_tool("aether.game_state", scene::JsonValue::make_object())) {
                    if (const auto* ft = pst->find("fixed_ticks"); ft && ft->is_number()) {
                        plugin_ticks = static_cast<uint64_t>(ft->number_val);
                    }
                    if (const auto* bt = pst->find("bt_calls"); bt && bt->is_number()) {
                        plugin_bt_calls = static_cast<uint64_t>(bt->number_val);
                    }
                    if (const auto* sc = pst->find("score_points"); sc && sc->is_number()) {
                        plugin_score = static_cast<uint64_t>(sc->number_val);
                    }
                }
            }

            capture_p3_telemetry();
        }
        if (opts.multiplayer_test && mp_server.is_running()) {
            // Authoritative combat lag-compensated hit validation (positive 120ms-RTT hit + adversarial rejections)
            network::NetworkVector<network::ScalableEntityState> live_ents;
            mp_server.shards().collect_all_entities(live_ents);
            if (!live_ents.empty()) {
                const uint32_t tid = live_ents.front().net_id;
                network::HistoricalPose hp{};
                const double rtt_sec = 0.120;
                const double interp_sec = 0.050;
                if (mp_server.lag_comp().sample_pose_strict(tid, mp_server.now_sec() - (rtt_sec * 0.5 + interp_sec), hp)) {
                    const Vec3 tp(hp.position);
                    const Vec3 orig = tp + Vec3(0.0f, 0.0f, -8.0f);
                    network::LagCompHitRequest good_req{};
                    good_req.origin = orig;
                    good_req.direction = normalize(tp - orig);
                    good_req.max_dist = 25.0f;
                    good_req.hit_radius = 0.25f;
                    good_req.expected_target_net_id = tid;
                    good_req.client_rtt_sec = rtt_sec;
                    good_req.interp_delay_sec = interp_sec;
                    const auto gres = mp_server.verify_lag_compensated_hit(good_req);
                    if (gres.hit && gres.hit_net_id == tid) {
                        ++mp_combat_hits_verified;
                    }
                    // Reject future, expired, and NaN hit claims strictly
                    network::LagCompHitRequest future_req = good_req;
                    future_req.use_shot_time = true;
                    future_req.shot_time_sec = mp_server.now_sec() + 0.5;
                    const auto fres = mp_server.verify_lag_compensated_hit(future_req);
                    if (!fres.hit && fres.reject_reason == network::LagCompRejectReason::FutureTimestamp) {
                        ++mp_combat_hits_rejected;
                    } else {
                        mp_combat_false_positive = true;
                    }
                    network::LagCompHitRequest nan_req = good_req;
                    nan_req.origin = Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f);
                    const auto nres = mp_server.verify_lag_compensated_hit(nan_req);
                    if (!nres.hit && nres.reject_reason == network::LagCompRejectReason::InvalidInput) {
                        ++mp_combat_hits_rejected;
                    } else {
                        mp_combat_false_positive = true;
                    }
                }
            }
            mp_final_stats = mp_server.stats();
            mp_impair_telem = mp_server.impairment_telemetry();
            mp_dropped_ticks = mp_server.shards().total_dropped_tick_errors();
            mp_server.shutdown();
        }

#if !defined(STRATUM_NO_VULKAN)
        if (rt.renderer().is_initialized()) {
            hw_feature_report = rt.renderer().hardware_feature_report();
            pipeline_hitch_stats = rt.pipeline_hitch_stats();
            const rhi::PipelineCacheStats& pcs = rt.renderer().pipeline_cache_stats();
            pipeline_cache_warm = pcs.warm_loaded;
            pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
            const rhi::VramStats vs = rt.renderer().vram_stats();
            perf_peak_vram_mib = static_cast<double>(
                std::max(vs.tracked_used_bytes, vs.tracked_peak_bytes)) / (1024.0 * 1024.0);
            if (rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan &&
                rt.renderer().context().is_initialized()) {
                const auto& dprops = rt.renderer().context().device_properties();
                gpu_vendor_id = dprops.vendorID;
                gpu_device_id = dprops.deviceID;
                const auto vrep = rt.renderer().context().validation_report();
                vk_validation_enabled = vk_validation_enabled || vrep.validation_enabled;
                vk_sync_validation_enabled = vk_sync_validation_enabled || vrep.sync_validation_enabled;
                vk_validation_errors = std::max(vk_validation_errors, vrep.error_count);
                vk_sync_errors = std::max(vk_sync_errors, vrep.sync_error_count);
            }
        }
#endif
        {
            const platform::ProcessMemoryStats pm = platform::query_process_memory();
            perf_peak_ram_mib = static_cast<double>(
                std::max(pm.rss_bytes, pm.peak_rss_bytes)) / (1024.0 * 1024.0);
        }
        rt.set_crowd_manager(nullptr);
        rt.set_navmesh(nullptr);
        rt.set_nav_obstacle_manager(nullptr);
        crowd.clear();
        nav_obstacles.clear();
        navmesh.clear();
        rt.shutdown();
    }

    if (opts.mp_scale_load) {
        network::NetScaleLoadConfig scfg{};
        scfg.client_count = opts.mp_scale_clients;
        scfg.extra_world_entities = 160u;
        scfg.ticks = 140u;
        scfg.enable_churn = true;
        scfg.profile = opts.net_profile_specified
                           ? opts.net_profile
                           : network::NetworkImpairmentPreset::Hostile;
        scfg.seed = 0xAE74E211ULL;
        scfg.max_tick_p99_ms = network::default_scale_load_tick_limit_ms();
        scfg.max_bw_kbps = 64.0;
        scfg.min_aoi_cull_ratio = 0.50;
        auto sres = network::run_net_scale_load(scfg);
        mp_scale_report = sres ? std::move(*sres)
                               : network::make_net_scale_load_error_report(scfg, sres.error().message);
        if (!mp_scale_report->passed) {
            std::fprintf(stderr, "Multiplayer load check: %s\n", mp_scale_report->failure_reason.c_str());
        }
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    const bool mp_impair_ok = !opts.net_profile_specified ||
        opts.net_profile == network::NetworkImpairmentPreset::None ||
        (mp_impair_telem.packets_sent > 0ULL &&
         (opts.net_profile != network::NetworkImpairmentPreset::Hostile ||
          (mp_impair_telem.dropped_loss > 0ULL && mp_impair_telem.reordered > 0ULL)));
    const bool mp_combat_ok = (mp_combat_hits_verified > 0ULL &&
                               mp_combat_hits_rejected >= 2ULL &&
                               !mp_combat_false_positive);
    const bool mp_scale_ok = !opts.mp_scale_load ||
        (mp_scale_report.has_value() && mp_scale_report->passed &&
         mp_scale_report->ghost_entities_remaining == 0u &&
         mp_scale_report->lag_comp_hits_verified > 0ULL &&
         mp_scale_report->blackout_recoveries > 0ULL &&
         mp_scale_report->live_bytes == 0ULL);
    const bool mp_ok = opts.multiplayer_test &&
        mp_final_stats.shard_count > 0u &&
        mp_final_stats.handoffs_completed > 0ULL &&
        mp_dropped_ticks == 0ULL &&
        mp_final_stats.lag_comp_hits > 0ULL &&
        mp_combat_ok &&
        mp_final_stats.budget_compliant &&
        mp_impair_ok &&
        mp_scale_ok;
    const bool mp_failed = opts.multiplayer_test && !mp_ok;

    // Build structured Rank 7 completion check list
    std::vector<CompletionCheck> checks;
    checks.reserve(20u);
    if (!runtime_error_msg.empty()) {
        checks.push_back(CompletionCheck{
            "runtime_execution", true, false, runtime_error_msg
        });
    }
    checks.push_back(CompletionCheck{
        "victory", true, victory,
        std::string("victory=") + (victory ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "relics_collected", true, relics_collected == 3u,
        "relics_collected=" + std::to_string(relics_collected) + " (expected 3)"
    });
    checks.push_back(CompletionCheck{
        "triggers_fired", true, triggers_fired > 0u,
        "triggers_fired=" + std::to_string(triggers_fired) + " (expected > 0)"
    });
    checks.push_back(CompletionCheck{
        "level_transitions", !opts.no_level2, opts.no_level2 || level_transitions >= 1u,
        opts.no_level2 ? "skipped (--no-level2)"
                       : ("level_transitions=" + std::to_string(level_transitions) + " (expected >= 1)")
    });
    checks.push_back(CompletionCheck{
        "stairs_climbed", true, stairs_climbed,
        std::string("stairs_climbed=") + (stairs_climbed ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "platform_carried", true, platform_carried,
        std::string("platform_carried=") + (platform_carried ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "ccd_hit", true, ccd_hit,
        std::string("ccd_hit=") + (ccd_hit ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "hinge_moved", true, hinge_moved,
        std::string("hinge_moved=") + (hinge_moved ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "bad_reload_preserved", true, bad_reload_preserved,
        std::string("bad_reload_preserved=") + (bad_reload_preserved ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "bp_unlocked", true, bp_unlocked,
        std::string("bp_unlocked=") + (bp_unlocked ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "ai_agents", true, ai_agents > 0u,
        "ai_agents=" + std::to_string(ai_agents) + " (expected > 0)"
    });
    checks.push_back(CompletionCheck{
        "nav_polys", true, nav_polys > 0u,
        "nav_polys=" + std::to_string(nav_polys) + " (expected > 0)"
    });
    checks.push_back(CompletionCheck{
        "destruction_env", true,
        destr_chunks_fractured > 0u && destr_chunks_collapsed > 0u &&
        destr_debris_spawned > 0u && destr_nav_breached &&
        destr_foliage_bends > 0u && destr_ripples_emitted > 0u &&
        destr_max_bend > 0.05f && destr_max_ripple_mm > 0.5f,
        "fractured=" + std::to_string(destr_chunks_fractured) +
        ", collapsed=" + std::to_string(destr_chunks_collapsed) +
        ", debris=" + std::to_string(destr_debris_spawned) +
        ", nav_breached=" + (destr_nav_breached ? "true" : "false") +
        ", foliage_bends=" + std::to_string(destr_foliage_bends) +
        ", ripples=" + std::to_string(destr_ripples_emitted) +
        ", max_bend=" + std::to_string(destr_max_bend) +
        ", max_ripple_mm=" + std::to_string(destr_max_ripple_mm)
    });
    checks.push_back(CompletionCheck{
        "particles_alive", true, particles_alive > 0u,
        "particles_alive=" + std::to_string(particles_alive) + " (expected > 0)"
    });
    checks.push_back(CompletionCheck{
        "vfx_graph_stvfx", true,
        vfx_stages == 5u && vfx_curl_alive > 0u && vfx_collisions > 0u &&
            vfx_sub_emits > 0u && vfx_ribbon_verts >= 4u && vfx_mesh_alive > 0u,
        "vfx_stages=" + std::to_string(vfx_stages) +
        ", vfx_curl=" + std::to_string(vfx_curl_alive) +
        ", vfx_col=" + std::to_string(vfx_collisions) +
        ", vfx_sub=" + std::to_string(vfx_sub_emits) +
        ", vfx_rib=" + std::to_string(vfx_ribbon_verts) +
        ", vfx_mesh=" + std::to_string(vfx_mesh_alive)
    });
    checks.push_back(CompletionCheck{
        "motion_matching", true, mm_searches > 0u && mm_cuts > 0u && inertial_cuts > 0u,
        "mm_searches=" + std::to_string(mm_searches) +
        ", mm_cuts=" + std::to_string(mm_cuts) +
        ", inertial_cuts=" + std::to_string(inertial_cuts)
    });
    checks.push_back(CompletionCheck{
        "foot_placement_ik", true, foot_ik_grounded_ticks > 0u,
        "grounded_ticks=" + std::to_string(foot_ik_grounded_ticks) +
        ", max_pelvis_drop=" + std::to_string(foot_ik_max_pelvis_drop)
    });
    checks.push_back(CompletionCheck{
        "aim_ik", true, aim_ik_max_yaw_deg > 1.0f,
        "max_yaw_deg=" + std::to_string(aim_ik_max_yaw_deg)
    });
    checks.push_back(CompletionCheck{
        "hand_ik", true, hand_ik_engaged_ticks > 0u,
        "engaged_ticks=" + std::to_string(hand_ik_engaged_ticks)
    });
    checks.push_back(CompletionCheck{
        "retargeter", true, retarget_ticks > 0u && retarget_bones >= 10u && retarget_clip_ok,
        "retarget_ticks=" + std::to_string(retarget_ticks) +
        ", bones=" + std::to_string(retarget_bones) +
        ", height_scale=" + std::to_string(retarget_height_scale) +
        ", clip_ok=" + (retarget_clip_ok ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "control_rig", true, crig_eval_ticks > 0u && crig_spring_steps > 0ULL && crig_floor_lock_ticks > 0u,
        "eval_ticks=" + std::to_string(crig_eval_ticks) +
        ", spring_steps=" + std::to_string(crig_spring_steps) +
        ", spring_max_deg=" + std::to_string(crig_spring_max_deg) +
        ", floor_lock_ticks=" + std::to_string(crig_floor_lock_ticks)
    });
    checks.push_back(CompletionCheck{
        "motion_warping", true,
        mw_track_ok && mw_warp_ticks > 0u && mw_ledge_snaps > 0u &&
        mw_melee_warps > 0u && mw_shrine_warps > 0u && mw_hand_ik_syncs > 0u && mw_paired_ok,
        "warp_ticks=" + std::to_string(mw_warp_ticks) +
        ", ledge_snaps=" + std::to_string(mw_ledge_snaps) +
        ", melee_warps=" + std::to_string(mw_melee_warps) +
        ", shrine_warps=" + std::to_string(mw_shrine_warps) +
        ", hand_ik_syncs=" + std::to_string(mw_hand_ik_syncs) +
        ", paired_err_mm=" + std::to_string(mw_paired_err_mm)
    });
    checks.push_back(CompletionCheck{
        "plugins", !opts.no_plugin, opts.no_plugin || (plugins_loaded > 0u && plugin_ticks > 0ULL),
        opts.no_plugin
            ? "skipped (--no-plugin)"
            : ("plugins_loaded=" + std::to_string(plugins_loaded) +
               ", plugin_ticks=" + std::to_string(plugin_ticks) + " (expected > 0)")
    });
    checks.push_back(CompletionCheck{
        "save_reload", opts.verify_save_reload, !opts.verify_save_reload || (save_ok && bak_fallback_ok),
        opts.verify_save_reload
            ? (std::string("save_ok=") + (save_ok ? "true" : "false") +
               ", bak_fallback_ok=" + (bak_fallback_ok ? "true" : "false"))
            : "skipped (not requested)"
    });
    checks.push_back(CompletionCheck{
        "pause_menu", opts.verify_pause_menu, !opts.verify_pause_menu || pause_menu_ok,
        opts.verify_pause_menu
            ? (std::string("pause_menu_ok=") + (pause_menu_ok ? "true" : "false"))
            : "skipped (not requested)"
    });
    const bool has_replay_in = !opts.replay_in_path.empty();
    checks.push_back(CompletionCheck{
        "replay", has_replay_in, !has_replay_in || replay_ok,
        has_replay_in
            ? (std::string("replay_ok=") + (replay_ok ? "true" : "false"))
            : "skipped (not requested)"
    });
    checks.push_back(CompletionCheck{
        "multiplayer", opts.multiplayer_test, !opts.multiplayer_test || mp_ok,
        opts.multiplayer_test
            ? ("mp_ok=" + std::string(mp_ok ? "true" : "false") +
               " shards=" + std::to_string(mp_final_stats.shard_count) +
               " handoffs=" + std::to_string(mp_final_stats.handoffs_completed) +
               " dropped=" + std::to_string(mp_dropped_ticks) +
               " lag_hits=" + std::to_string(mp_final_stats.lag_comp_hits) +
               (mp_scale_report && !mp_scale_report->passed ? " load: " + mp_scale_report->failure_reason : ""))
            : "skipped (not requested)"
    });
    checks.push_back(CompletionCheck{
        "vk_validation", vk_validation_enabled,
        !vk_validation_enabled || (vk_validation_errors == 0ULL && vk_sync_errors == 0ULL),
        vk_validation_enabled
            ? ("errors=" + std::to_string(vk_validation_errors) +
               " sync_errors=" + std::to_string(vk_sync_errors) +
               " sync_enabled=" + std::string(vk_sync_validation_enabled ? "true" : "false"))
            : "skipped (validation not enabled)"
    });
    const bool enforce_exact_ticks = opts.headless && !opts.frames_specified;
    const bool exact_ticks_ok = !enforce_exact_ticks || (total_fixed_ticks == expected_target_ticks);
    checks.push_back(CompletionCheck{
        "exact_ticks", enforce_exact_ticks, exact_ticks_ok,
        "fixed_ticks=" + std::to_string(total_fixed_ticks) +
        " (expected " + std::to_string(expected_target_ticks) + ")"
    });
    checks.push_back(CompletionCheck{
        "live_bytes", true, live_bytes == 0ULL,
        "live_bytes=" + std::to_string(live_bytes) + " (expected 0)"
    });

    // Hardware performance regression budget evaluation (real gameplay frame telemetry)
    auto calc_pct = [](std::vector<double> vals, double p) -> double {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        if (vals.size() == 1u) return vals[0];
        const double idx = p * static_cast<double>(vals.size() - 1u);
        const size_t lo = static_cast<size_t>(std::floor(idx));
        const size_t hi = std::min(lo + 1u, vals.size() - 1u);
        const double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };
    core::PerfBudgetSample perf_sample{};
    perf_sample.scene = "aether_citadel";
    perf_sample.measured_frames = static_cast<uint32_t>(perf_frame_times_ms.size());
    perf_sample.measured_gpu_frames = static_cast<uint32_t>(perf_gpu_times_ms.size());
    if (!perf_frame_times_ms.empty()) {
        double sum = 0.0;
        for (double v : perf_frame_times_ms) sum += v;
        perf_sample.avg_frame_ms = sum / static_cast<double>(perf_frame_times_ms.size());
        perf_sample.p50_frame_ms = calc_pct(perf_frame_times_ms, 0.50);
        perf_sample.p95_frame_ms = calc_pct(perf_frame_times_ms, 0.95);
        perf_sample.p99_frame_ms = calc_pct(perf_frame_times_ms, 0.99);
        perf_sample.avg_cpu_ms = perf_sample.avg_frame_ms;
        perf_sample.p50_cpu_ms = perf_sample.p50_frame_ms;
        perf_sample.p95_cpu_ms = perf_sample.p95_frame_ms;
        perf_sample.p99_cpu_ms = perf_sample.p99_frame_ms;
    }
    if (!perf_gpu_times_ms.empty()) {
        double gsum = 0.0;
        for (double v : perf_gpu_times_ms) gsum += v;
        perf_sample.avg_gpu_ms = gsum / static_cast<double>(perf_gpu_times_ms.size());
        perf_sample.p50_gpu_ms = calc_pct(perf_gpu_times_ms, 0.50);
        perf_sample.p95_gpu_ms = calc_pct(perf_gpu_times_ms, 0.95);
        perf_sample.p99_gpu_ms = calc_pct(perf_gpu_times_ms, 0.99);
    }
    perf_sample.peak_ram_mib = perf_peak_ram_mib;
    perf_sample.peak_vram_mib = perf_peak_vram_mib;
    perf_sample.draw_calls = perf_max_draw_calls;
    perf_sample.live_bytes_after_teardown = live_bytes;

    std::optional<core::PerfBudgetReport> budget_report;
    bool budget_passed = true;
    std::string budget_detail = "not requested";
    if (opts.check_budget) {
        const core::HardwareFingerprint hw_fp = core::make_host_hardware_fingerprint(
            active_backend_name, gpu_vendor_id, gpu_device_id, gpu_device_name);
        const std::array<core::PerfBudgetSample, 1> samples{perf_sample};
        if (!opts.budget_file.empty()) {
            auto pres = core::load_perf_budget_profile(opts.budget_file);
            if (!pres) {
                budget_passed = false;
                budget_detail = "load failed: " + pres.error().message;
            } else {
                budget_report = core::evaluate_perf_budget(hw_fp, *pres, samples);
                budget_passed = budget_report->passed;
                budget_detail = "profile=" + budget_report->match.profile_id +
                                " violations=" + std::to_string(budget_report->violations.size());
            }
        } else {
            const std::filesystem::path bdir =
                opts.budget_dir.empty() ? core::resolve_default_budget_dir() : opts.budget_dir;
            if (bdir.empty()) {
                budget_passed = false;
                budget_detail = "default budget directory not found";
            } else {
                auto dres = core::load_perf_budget_profiles_dir(bdir);
                if (!dres) {
                    budget_passed = false;
                    budget_detail = "load dir failed: " + dres.error().message;
                } else {
                    budget_report = core::evaluate_perf_budgets(hw_fp, *dres, samples);
                    budget_passed = budget_report->passed;
                    budget_detail = "profile=" + budget_report->match.profile_id +
                                    " tier=" + std::string(core::to_string(budget_report->match.tier)) +
                                    " violations=" + std::to_string(budget_report->violations.size());
                }
            }
        }
        if (budget_report) {
            const std::string bsum = core::format_perf_budget_report_summary(*budget_report);
            std::fwrite(bsum.data(), 1, bsum.size(), stdout);
        }
        checks.push_back(CompletionCheck{
            "hardware_perf_budget", true, budget_passed, budget_detail
        });
    }

    std::optional<runtime::GameplaySoakReport> soak_report;
    bool soak_passed = true;
    if (soak_mode) {
        const auto soak_wall_t1 = std::chrono::steady_clock::now();
        runtime::GameplaySoakConfig scfg{};
        scfg.backend = active_backend_name;
        scfg.enable_gpu = (active_backend_name == "vulkan");
        scfg.max_rss_drift_mib = opts.max_rss_drift_mib;
        scfg.max_tracked_drift_mib = opts.max_tracked_drift_mib;
        scfg.max_vram_drift_mib = opts.max_vram_drift_mib;
        scfg.max_p99_ratio = opts.max_p99_ratio;
        scfg.require_zero_teardown_leaks = true;
        scfg.require_zero_vvl_errors = true;

        runtime::GameplaySoakReport sr{};
        sr.schema_version = runtime::kGameplaySoakReportSchemaVersion;
        sr.backend = active_backend_name;
        sr.gpu_device_name = gpu_device_name;
        sr.gpu_enabled = (active_backend_name == "vulkan");
        sr.gpu_is_software = hw_feature_report.selected_device.has_value() &&
            rhi::vulkan_device_type_name(hw_feature_report.selected_device->device_type) == "cpu";
        sr.total_ticks = soak_cumulative_ticks;
        sr.simulated_hours = static_cast<double>(soak_cumulative_ticks) /
                             runtime::kGameplaySoakTicksPerHour60Hz;
        sr.requested_hours = (opts.soak_hours > 0.0) ? opts.soak_hours : sr.simulated_hours;
        sr.warmup_ticks = (soak_samples.size() >= 3u)
            ? soak_samples[1u].sim_ticks
            : (soak_samples.empty() ? 0ULL : soak_samples.front().sim_ticks);
        sr.wall_elapsed_sec = std::chrono::duration<double>(soak_wall_t1 - soak_wall_t0).count();
        sr.save_reload_cycles = soak_save_cycles_total;
        sr.stream_cell_loads = soak_stream_loads_total;
        sr.stream_cell_unloads = soak_stream_unloads_total;
        sr.vvl_error_count = vk_validation_errors;
        sr.vvl_sync_error_count = vk_sync_errors;
        sr.aborted_catastrophic_rss = soak_aborted_rss;
        sr.samples = soak_samples;
        sr.drift = runtime::compute_gameplay_soak_drift(
            sr.samples, sr.warmup_ticks, live_bytes, sr.gpu_enabled, scfg.max_rss_drift_mib);
        runtime::evaluate_gameplay_soak_gates(sr, scfg);
        soak_passed = sr.passed;
        std::printf(
            "AetherCitadelSoak | cycles=%u | ticks=%llu (%.4fh, wall=%.2fs) | "
            "rss_drift=%.2fMiB | tracked_drift=%.4fMiB | vram_drift=%.2fMiB (frag=%.2f%%) | "
            "p99=%.3f->%.3fms (ratio=%.3fx) | saves=%llu stream=%llu/%llu | "
            "vvl=%llu sync=%llu | live_bytes=%llu | status=%s\n",
            soak_cycles_completed,
            static_cast<unsigned long long>(sr.total_ticks),
            sr.simulated_hours,
            sr.wall_elapsed_sec,
            sr.drift.rss_drift_mib,
            sr.drift.tracked_drift_mib,
            sr.drift.vram_drift_mib,
            sr.drift.peak_vram_fragmentation_pct,
            sr.drift.early_p99_tick_ms,
            sr.drift.late_p99_tick_ms,
            sr.drift.p99_degradation_ratio,
            static_cast<unsigned long long>(sr.save_reload_cycles),
            static_cast<unsigned long long>(sr.stream_cell_loads),
            static_cast<unsigned long long>(sr.stream_cell_unloads),
            static_cast<unsigned long long>(sr.vvl_error_count),
            static_cast<unsigned long long>(sr.vvl_sync_error_count),
            static_cast<unsigned long long>(live_bytes),
            sr.passed ? "PASS" : "FAIL");
        for (const std::string& v : sr.violations) {
            std::fprintf(stderr, "  [SOAK FAIL] %s\n", v.c_str());
        }
        checks.push_back(CompletionCheck{
            "soak_stability", true, sr.passed,
            "cycles=" + std::to_string(soak_cycles_completed) +
            " violations=" + std::to_string(sr.violations.size())
        });
        soak_report = std::move(sr);
    }

    size_t failed_check_count = 0u;
    for (const CompletionCheck& c : checks) {
        if (c.enabled && !c.passed) {
            ++failed_check_count;
        }
    }
    const bool all_completion_passed = (failed_check_count == 0u);
    const bool base_checks_passed =
        runtime_error_msg.empty() &&
        exact_ticks_ok &&
        live_bytes == 0ULL &&
        vk_validation_errors == 0ULL &&
        vk_sync_errors == 0ULL &&
        replay_ok &&
        !mp_failed &&
        (!opts.verify_save_reload || (save_ok && bak_fallback_ok)) &&
        (!opts.verify_pause_menu || pause_menu_ok) &&
        (!opts.check_budget || budget_passed) &&
        (!soak_mode || soak_passed);
    const bool overall_passed = opts.verify_completion ? all_completion_passed : base_checks_passed;

    std::printf(
        "AetherCitadel | victory=%s | relics=%u/3 | triggers=%u | level=%u | level_transitions=%u | "
        "fixed_ticks=%llu | state_hash=0x%016llx | fps=%u | stairs_climbed=%s | platform_carried=%s | ccd_hit=%s | hinge_moved=%s | "
        "save_ok=%s | bak_fallback_ok=%s | pause_menu_ok=%s | bad_reload_preserved=%s | replay_ok=%s | "
        "local_lights=%u | player_disp=%.2f | root_motion_dist=%.2f | ik2_err=%.5f | fabrik_err=%.5f | "
        "anim_events=%u | audio_voices=%u | anim_state=%s | "
        "mm_searches=%u | mm_cuts=%u | mm_pruned=%.1f%% | mm_skate=%.3fmm | inertial_cuts=%u | "
        "foot_ik_ticks=%u | foot_pelvis_drop=%.3f | aim_yaw=%.1fdeg | hand_ik_ticks=%u | "
        "retarget_ticks=%u | retarget_bones=%u | crig_ticks=%u | crig_spring_steps=%llu | "
        "mw_ticks=%u | mw_ledge=%u | mw_melee=%u | mw_shrine=%u | mw_hand_ik=%u | mw_paired_err=%.3fmm | "
        "nav_polys=%u | nav_detour=%s | destr_frac=%u | destr_collapse=%u | destr_debris=%u | destr_nav_breach=%s | destr_bends=%u | destr_ripples=%u | "
        "crowd_agents=%u | crowd_min_clear=%.3f | particles_alive=%u | sub_emits=%llu | ribbon_verts=%u | "
        "vfx_stages=%u | vfx_curl=%u | vfx_col=%llu | vfx_sub=%llu | vfx_rib=%u | vfx_mesh=%u | "
        "prof_frames=%llu | prof_cpu_zones=%zu | prof_gpu_spans=%llu | terrain_chunks=%u | terrain_height=%.2f | "
        "foliage_layers=%u | foliage_instances=%u | stream_loaded=%u | stream_hlod=%u | stream_migrations=%llu | "
        "res_assets=%u | res_cpu=%.2fMiB | res_ev=%llu | res_rel=%llu | "
        "custom_mats=%zu | custom_mat_draws=%u | ai_agents=%zu | ai_alerts=%zu | ai_stimuli=%llu | "
        "seq_cues=%u | seq_cam_restored=%s | plugins_loaded=%zu | plugin_ticks=%llu | plugin_bt_calls=%llu | "
        "plugin_score=%llu | ddgi=%s | ddgi_probes=%u | vgeo=%s | vgeo_path=%s | vgeo_clusters=%u | "
        "vt=%s | vt_res=%u | vt_vram=%.2fMiB | rt=%s | rt_blas=%u | rt_tlas=%u | rt_refits=%u | rt_gi=%s | "
        "upscale=%s | upscale_backend=%s | up_res=%ux%u->%ux%u | cloth_hair=%s | cloth_verts=%u | hair_strands=%u | "
        "clouds_atmo=%s | clouds=%s | mp_test=%s | mp_profile=%.*s | mp_shards=%u | mp_handoffs=%llu | mp_dropped=%llu | "
        "mp_lag_hits=%llu/%llu | mp_loss=%llu | mp_reorder=%llu | mp_ok=%s | mp_scale_ok=%s | bp_scripts=%zu | bp_charge=%.2f | bp_unlocked=%s | "
        "backend=%s | completion_verified=%s | live_bytes=%llu\n",
        victory ? "true" : "false",
        relics_collected,
        triggers_fired,
        current_level,
        level_transitions,
        static_cast<unsigned long long>(total_fixed_ticks),
        static_cast<unsigned long long>(final_state_hash),
        opts.fps,
        stairs_climbed ? "true" : "false",
        platform_carried ? "true" : "false",
        ccd_hit ? "true" : "false",
        hinge_moved ? "true" : "false",
        save_ok ? "true" : "false",
        bak_fallback_ok ? "true" : "false",
        pause_menu_ok ? "true" : "false",
        bad_reload_preserved ? "true" : "false",
        replay_ok ? "true" : "false",
        local_lights,
        player_disp,
        root_motion_dist,
        ik2_err,
        fabrik_err,
        anim_events,
        audio_voices,
        anim_state.c_str(),
        mm_searches,
        mm_cuts,
        mm_pruned_pct,
        mm_max_skate_mm,
        inertial_cuts,
        foot_ik_grounded_ticks,
        foot_ik_max_pelvis_drop,
        aim_ik_max_yaw_deg,
        hand_ik_engaged_ticks,
        retarget_ticks,
        retarget_bones,
        crig_eval_ticks,
        static_cast<unsigned long long>(crig_spring_steps),
        mw_warp_ticks,
        mw_ledge_snaps,
        mw_melee_warps,
        mw_shrine_warps,
        mw_hand_ik_syncs,
        mw_paired_err_mm,
        nav_polys,
        nav_detour ? "true" : "false",
        destr_chunks_fractured,
        destr_chunks_collapsed,
        destr_debris_spawned,
        destr_nav_breached ? "true" : "false",
        destr_foliage_bends,
        destr_ripples_emitted,
        crowd_agents,
        crowd_min_clear,
        particles_alive,
        static_cast<unsigned long long>(sub_emits),
        ribbon_verts,
        vfx_stages,
        vfx_curl_alive,
        static_cast<unsigned long long>(vfx_collisions),
        static_cast<unsigned long long>(vfx_sub_emits),
        vfx_ribbon_verts,
        vfx_mesh_alive,
        static_cast<unsigned long long>(prof_frames),
        prof_cpu_zones,
        static_cast<unsigned long long>(prof_gpu_spans),
        terrain_chunks,
        terrain_height,
        foliage_layers,
        foliage_instances,
        stream_loaded,
        stream_hlod,
        static_cast<unsigned long long>(stream_migrations),
        residency_resident,
        static_cast<double>(residency_cpu_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(residency_evictions),
        static_cast<unsigned long long>(residency_reloads),
        custom_mats,
        custom_mat_draws,
        ai_agents,
        ai_alerts,
        static_cast<unsigned long long>(ai_stimuli),
        seq_cues,
        seq_cam_restored ? "true" : "false",
        plugins_loaded,
        static_cast<unsigned long long>(plugin_ticks),
        static_cast<unsigned long long>(plugin_bt_calls),
        static_cast<unsigned long long>(plugin_score),
        ddgi_on ? "true" : "false",
        ddgi_probes,
        vgeo_on ? "true" : "false",
        vgeo_mesh_shader ? "mesh_shader" : "indirect",
        vgeo_clusters,
        vt_on ? "true" : "false",
        vt_resident,
        vt_vram_mb,
        rt_on ? "true" : "false",
        rt_blas,
        rt_tlas,
        rt_refits,
        rt_gi_on ? "true" : "false",
        up_on ? "true" : "false",
        up_backend.c_str(),
        up_rw,
        up_rh,
        up_dw,
        up_dh,
        ch_on ? "true" : "false",
        ch_cloth_verts,
        ch_hair_strands,
        atmo_on ? "true" : "false",
        clouds_on ? "true" : "false",
        opts.multiplayer_test ? "true" : "false",
        static_cast<int>(network::to_string(opts.net_profile).size()),
        network::to_string(opts.net_profile).data(),
        mp_final_stats.shard_count,
        static_cast<unsigned long long>(mp_final_stats.handoffs_completed),
        static_cast<unsigned long long>(mp_dropped_ticks),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_hits),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_queries),
        static_cast<unsigned long long>(mp_impair_telem.dropped_loss),
        static_cast<unsigned long long>(mp_impair_telem.reordered),
        mp_ok ? "true" : "false",
        mp_scale_ok ? "true" : "false",
        bp_scripts,
        static_cast<double>(bp_charge),
        bp_unlocked ? "true" : "false",
        active_backend_name.c_str(),
        all_completion_passed ? "true" : "false",
        static_cast<unsigned long long>(live_bytes));

    bool report_write_ok = true;
    if (!opts.json_report_path.empty()) {
        scene::JsonValue root = scene::JsonValue::make_object();
        root.set("game", "Aether Citadel: Relic Run");
        root.set("victory", victory);
        root.set("relics_collected", relics_collected);
        root.set("triggers_fired", triggers_fired);
        root.set("current_level", current_level);
        root.set("level_transitions", level_transitions);
        root.set("fixed_ticks", total_fixed_ticks);
        {
            char hbuf[24]{};
            std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", static_cast<unsigned long long>(final_state_hash));
            root.set("state_hash", std::string(hbuf));
        }
        root.set("fps", opts.fps);
        root.set("backend", active_backend_name);
        root.set("gpu_device", gpu_device_name);
        root.set("gpu_vendor_id", gpu_vendor_id);
        root.set("gpu_device_id", gpu_device_id);
        {
            scene::JsonValue pmj = scene::JsonValue::make_object();
            pmj.set("measured_frames", perf_sample.measured_frames);
            pmj.set("measured_gpu_frames", perf_sample.measured_gpu_frames);
            pmj.set("avg_frame_ms", perf_sample.avg_frame_ms);
            pmj.set("p50_frame_ms", perf_sample.p50_frame_ms);
            pmj.set("p95_frame_ms", perf_sample.p95_frame_ms);
            pmj.set("p99_frame_ms", perf_sample.p99_frame_ms);
            pmj.set("avg_gpu_ms", perf_sample.avg_gpu_ms);
            pmj.set("peak_ram_mib", perf_sample.peak_ram_mib);
            pmj.set("peak_vram_mib", perf_sample.peak_vram_mib);
            pmj.set("max_draw_calls", perf_sample.draw_calls);
            root.set("perf_metrics", std::move(pmj));
        }
        if (budget_report) {
            if (auto parsed_br = scene::parse_json(core::format_perf_budget_report_json(*budget_report))) {
                root.set("hardware_budget", std::move(*parsed_br));
            }
        }
        if (soak_report) {
            root.set("soak_cycles_completed", static_cast<uint64_t>(soak_cycles_completed));
            root.set("soak_report", runtime::gameplay_soak_report_to_json(*soak_report));
        }
        root.set("gpu_driver", gpu_driver_str);
        root.set("dedicated_vram_bytes", gpu_dedicated_vram_bytes);
        root.set("vk_validation_enabled", vk_validation_enabled);
        root.set("vk_sync_validation_enabled", vk_sync_validation_enabled);
        root.set("vk_validation_errors", vk_validation_errors);
        root.set("vk_sync_errors", vk_sync_errors);
        {
            scene::JsonValue fsum = scene::JsonValue::make_object();
            scene::JsonValue act = scene::JsonValue::make_array();
            for (const std::string& n : hw_feature_report.feature_names_with_state(rhi::FeatureState::Active)) {
                act.push_back(n);
            }
            scene::JsonValue fb = scene::JsonValue::make_array();
            for (const std::string& n : hw_feature_report.feature_names_with_state(rhi::FeatureState::FallbackActive)) {
                fb.push_back(n);
            }
            scene::JsonValue si = scene::JsonValue::make_array();
            for (const std::string& n : hw_feature_report.feature_names_with_state(rhi::FeatureState::SupportedInactive)) {
                si.push_back(n);
            }
            scene::JsonValue un = scene::JsonValue::make_array();
            for (const std::string& n : hw_feature_report.feature_names_with_state(rhi::FeatureState::Unsupported)) {
                un.push_back(n);
            }
            fsum.set("active", std::move(act));
            fsum.set("fallback", std::move(fb));
            fsum.set("supported_inactive", std::move(si));
            fsum.set("unsupported", std::move(un));
            root.set("feature_summary", std::move(fsum));
        }
        if (auto parsed_hfr = scene::parse_json(rhi::to_json(hw_feature_report, 0))) {
            root.set("hardware_feature_report", std::move(*parsed_hfr));
        }
        {
            scene::JsonValue upj = scene::JsonValue::make_object();
            upj.set("enabled", up_on);
            upj.set("requested", up_requested);
            upj.set("active", up_backend);
            upj.set("fallback_active", up_fallback);
            upj.set("quality", up_quality);
            upj.set("render_width", static_cast<uint64_t>(up_rw));
            upj.set("render_height", static_cast<uint64_t>(up_rh));
            upj.set("display_width", static_cast<uint64_t>(up_dw));
            upj.set("display_height", static_cast<uint64_t>(up_dh));
            upj.set("mip_lod_bias", static_cast<double>(up_lod_bias));
            upj.set("jitter_phase_count", static_cast<uint64_t>(up_jitter_phases));
            upj.set("sharpness", static_cast<double>(up_sharpness));
            upj.set("camera_cut_resets", up_camera_cut_resets);
            upj.set("dispatch_failures", up_dispatch_failures);
            upj.set("consecutive_failures", static_cast<uint64_t>(up_consecutive_failures));
            upj.set("recovery_fallbacks", up_recovery_fallbacks);
            upj.set("history_resets", up_history_resets);
            upj.set("circuit_breaker_threshold", static_cast<uint64_t>(up_cb_threshold));
            upj.set("circuit_breaker_tripped", up_cb_tripped);
            upj.set("last_error_code", up_last_error_code);
            upj.set("last_error_message", up_last_error_message);
            upj.set("fallback_reason", up_fallback_reason);
            upj.set("ngx_detected", up_ngx_detected);
            upj.set("dlss_supported", up_dlss_supported);
            upj.set("fsr_detected", up_fsr_detected);
            upj.set("fsr_supported", up_fsr_supported);
            upj.set("xess_detected", up_xess_detected);
            upj.set("xess_supported", up_xess_supported);
            upj.set("probe_detail", up_probe_detail);
            root.set("upscaler", std::move(upj));
        }
        root.set("p3_active", opts.p3_all);
        {
            scene::JsonValue phj = scene::JsonValue::make_object();
            phj.set("pipeline_cache_warm", pipeline_cache_warm);
            phj.set("pipeline_cache_bytes", pipeline_cache_bytes);
            phj.set("cache_hits", pipeline_hitch_stats.cache_hits);
            phj.set("cache_misses", pipeline_hitch_stats.cache_misses);
            phj.set("cache_invalidations", pipeline_hitch_stats.cache_invalidations);
            phj.set("cache_quarantined", pipeline_hitch_stats.cache_quarantined);
            phj.set("cache_hit_rate", pipeline_hitch_stats.cache_hit_rate());
            phj.set("async_jobs_submitted", pipeline_hitch_stats.async_jobs_submitted);
            phj.set("async_jobs_completed", pipeline_hitch_stats.async_jobs_completed);
            phj.set("async_jobs_failed", pipeline_hitch_stats.async_jobs_failed);
            phj.set("fallback_draws_while_compiling", pipeline_hitch_stats.fallback_draws_while_compiling);
            phj.set("sync_compile_stalls", pipeline_hitch_stats.sync_compile_stalls);
            phj.set("promoted_pipelines", pipeline_hitch_stats.promoted_pipelines);
            phj.set("deferred_pipelines_destroyed", pipeline_hitch_stats.deferred_pipelines_destroyed);
            phj.set("max_main_thread_compile_ms", pipeline_hitch_stats.max_main_thread_compile_ms);
            phj.set("total_bg_compile_ms", pipeline_hitch_stats.total_bg_compile_ms);
            phj.set("p99_frame_ms", pipeline_hitch_stats.p99_frame_ms);
            phj.set("p999_frame_ms", pipeline_hitch_stats.p999_frame_ms);
            phj.set("hitch_count", pipeline_hitch_stats.hitch_count);
            phj.set("hitch_threshold_ms", pipeline_hitch_stats.hitch_threshold_ms);
            phj.set("total_frames_recorded", pipeline_hitch_stats.total_frames_recorded);
            root.set("pipeline_hitch", std::move(phj));
        }
        root.set("verify_completion", opts.verify_completion);
        root.set("passed", overall_passed);
        root.set("live_bytes", live_bytes);

        scene::JsonValue metrics = scene::JsonValue::make_object();
        metrics.set("stairs_climbed", stairs_climbed);
        metrics.set("platform_carried", platform_carried);
        metrics.set("ccd_hit", ccd_hit);
        metrics.set("hinge_moved", hinge_moved);
        metrics.set("bad_reload_preserved", bad_reload_preserved);
        metrics.set("bp_scripts", static_cast<uint64_t>(bp_scripts));
        metrics.set("bp_charge", static_cast<double>(bp_charge));
        metrics.set("bp_unlocked", bp_unlocked);
        metrics.set("ai_agents", static_cast<uint64_t>(ai_agents));
        metrics.set("nav_polys", nav_polys);
        metrics.set("particles_alive", particles_alive);
        metrics.set("vfx_stages", vfx_stages);
        metrics.set("vfx_curl_alive", vfx_curl_alive);
        metrics.set("vfx_collisions", vfx_collisions);
        metrics.set("vfx_sub_emits", vfx_sub_emits);
        metrics.set("vfx_ribbon_verts", vfx_ribbon_verts);
        metrics.set("vfx_mesh_alive", vfx_mesh_alive);
        metrics.set("plugins_loaded", static_cast<uint64_t>(plugins_loaded));
        metrics.set("plugin_ticks", plugin_ticks);
        metrics.set("save_ok", save_ok);
        metrics.set("bak_fallback_ok", bak_fallback_ok);
        metrics.set("pause_menu_ok", pause_menu_ok);
        metrics.set("replay_ok", replay_ok);
        metrics.set("mp_test", opts.multiplayer_test);
        metrics.set("mp_profile", std::string(network::to_string(opts.net_profile)));
        metrics.set("mp_ok", mp_ok);
        metrics.set("mp_scale_ok", mp_scale_ok);
        metrics.set("mp_combat_hits_verified", mp_combat_hits_verified);
        metrics.set("mp_combat_hits_rejected", mp_combat_hits_rejected);
        if (mp_scale_report.has_value()) {
            if (auto parsed_mp = scene::parse_json(network::net_scale_load_report_to_json(*mp_scale_report, 0))) {
                root.set("mp_scale_load", std::move(*parsed_mp));
            }
        }
        metrics.set("mp_dropped_loss", mp_impair_telem.dropped_loss);
        metrics.set("mp_reordered", mp_impair_telem.reordered);
        metrics.set("mp_duplicated", mp_impair_telem.duplicated);
        metrics.set("mp_avg_delay_ms", mp_impair_telem.avg_added_delay_ms);
        metrics.set("shader_dir", shader_dir_str);
        metrics.set("shader_dir_source", shader_dir_source);
        metrics.set("external_shaders_loaded", static_cast<uint64_t>(external_shaders_loaded));
        metrics.set("residency_resident", residency_resident);
        metrics.set("residency_cpu_bytes", residency_cpu_bytes);
        metrics.set("residency_evictions", residency_evictions);
        metrics.set("residency_reloads", residency_reloads);
        metrics.set("mm_searches", mm_searches);
        metrics.set("mm_cuts", mm_cuts);
        metrics.set("mm_pruned_pct", static_cast<double>(mm_pruned_pct));
        metrics.set("mm_max_skate_mm", static_cast<double>(mm_max_skate_mm));
        metrics.set("inertial_cuts", inertial_cuts);
        metrics.set("foot_ik_grounded_ticks", foot_ik_grounded_ticks);
        metrics.set("foot_ik_max_pelvis_drop", static_cast<double>(foot_ik_max_pelvis_drop));
        metrics.set("aim_ik_max_yaw_deg", static_cast<double>(aim_ik_max_yaw_deg));
        metrics.set("hand_ik_engaged_ticks", hand_ik_engaged_ticks);
        metrics.set("hand_ik_min_err", static_cast<double>(hand_ik_min_err < 90.0f ? hand_ik_min_err : 0.0f));
        metrics.set("retarget_ticks", retarget_ticks);
        metrics.set("retarget_bones", retarget_bones);
        metrics.set("retarget_height_scale", static_cast<double>(retarget_height_scale));
        metrics.set("retarget_clip_ok", retarget_clip_ok);
        metrics.set("crig_eval_ticks", crig_eval_ticks);
        metrics.set("crig_spring_steps", static_cast<uint64_t>(crig_spring_steps));
        metrics.set("crig_spring_max_deg", static_cast<double>(crig_spring_max_deg));
        metrics.set("crig_fabrik_min_err", static_cast<double>(crig_fabrik_min_err < 90.0f ? crig_fabrik_min_err : 0.0f));
        metrics.set("crig_floor_lock_ticks", crig_floor_lock_ticks);
        metrics.set("mw_track_ok", mw_track_ok);
        metrics.set("mw_warp_ticks", mw_warp_ticks);
        metrics.set("mw_ledge_snaps", mw_ledge_snaps);
        metrics.set("mw_melee_warps", mw_melee_warps);
        metrics.set("mw_shrine_warps", mw_shrine_warps);
        metrics.set("mw_hand_ik_syncs", mw_hand_ik_syncs);
        metrics.set("mw_paired_ok", mw_paired_ok);
        metrics.set("mw_paired_err_mm", static_cast<double>(mw_paired_err_mm < 90.0f ? mw_paired_err_mm : 0.0f));
        metrics.set("destr_chunks_fractured", destr_chunks_fractured);
        metrics.set("destr_chunks_collapsed", destr_chunks_collapsed);
        metrics.set("destr_debris_spawned", destr_debris_spawned);
        metrics.set("destr_nav_breached", destr_nav_breached);
        metrics.set("destr_foliage_bends", destr_foliage_bends);
        metrics.set("destr_ripples_emitted", destr_ripples_emitted);
        metrics.set("destr_max_bend", static_cast<double>(destr_max_bend));
        metrics.set("destr_max_ripple_mm", static_cast<double>(destr_max_ripple_mm));
        root.set("metrics", std::move(metrics));

        scene::JsonValue checks_arr = scene::JsonValue::make_array();
        scene::JsonValue failed_arr = scene::JsonValue::make_array();
        for (const CompletionCheck& c : checks) {
            scene::JsonValue co = scene::JsonValue::make_object();
            co.set("name", c.name);
            co.set("enabled", c.enabled);
            co.set("passed", c.passed);
            co.set("detail", c.detail);
            checks_arr.push_back(std::move(co));
            if (c.enabled && !c.passed) {
                failed_arr.push_back(c.name);
            }
        }
        root.set("checks", std::move(checks_arr));
        root.set("failed_checks", std::move(failed_arr));

        std::error_code dir_ec;
        if (opts.json_report_path.has_parent_path()) {
            std::filesystem::create_directories(opts.json_report_path.parent_path(), dir_ec);
        }
        std::ofstream ofs(opts.json_report_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            std::fprintf(stderr, "AetherCitadel failed to open --json-report path: %s\n",
                         opts.json_report_path.string().c_str());
            report_write_ok = false;
        } else {
            const std::string payload = scene::dump_json(root, 2) + "\n";
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (!ofs.good()) {
                std::fprintf(stderr, "AetherCitadel failed writing --json-report path: %s\n",
                             opts.json_report_path.string().c_str());
                report_write_ok = false;
            }
        }
    }

    if (opts.verify_completion && !all_completion_passed) {
        std::fprintf(stderr,
                     "AetherCitadel --verify-completion FAILED (%zu unmet criteria, live_bytes=%llu):\n",
                     failed_check_count,
                     static_cast<unsigned long long>(live_bytes));
        for (const CompletionCheck& c : checks) {
            if (c.enabled && !c.passed) {
                std::fprintf(stderr, "  [FAIL] %s: %s\n", c.name.c_str(), c.detail.c_str());
            }
        }
        return 1;
    }

    if (!overall_passed || !report_write_ok) {
        std::fprintf(stderr,
                     "AetherCitadel verification failure (live_bytes=%llu, replay_ok=%d, save_ok=%d, bak=%d, pause=%d, mp_failed=%d, err=%s)\n",
                     static_cast<unsigned long long>(live_bytes),
                     replay_ok ? 1 : 0,
                     save_ok ? 1 : 0,
                     bak_fallback_ok ? 1 : 0,
                     pause_menu_ok ? 1 : 0,
                     mp_failed ? 1 : 0,
                     runtime_error_msg.empty() ? "none" : runtime_error_msg.c_str());
        return 1;
    }
    return 0;
}
