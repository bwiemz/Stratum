#include "obstacle_map.hpp"
#include "player_mode.hpp"
#include "player_session.hpp"

#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/motion_warping.hpp"
#include "stratum/animation/retargeter.hpp"
#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/gltf_export.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/ecs/reflection.hpp"
#include "stratum/ecs/scheduler.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/scale_load_harness.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/particles/vfx_physics.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/render/hardware_validation.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/world/collab_world.hpp"
#include "stratum/world/destruction.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using namespace stratum;
namespace fs = std::filesystem;

constexpr uint32_t kDefaultSimTicks = 300u;
constexpr uint32_t kVerticalSlice10MinTicks = 36000u; // 10 minutes @ 60 Hz
constexpr uint64_t kPlayerBotTickLimit = 36000ULL;     // 10 minutes @ 60 Hz
constexpr uint32_t kPopulationNpcCount = 64u;         // 32 Riverwatch + 32 MesaOutpost
constexpr uint64_t kFrontiersRngSeed = 0xAF202644ULL;
constexpr Float3 kBarricadeHalf{3.5f, 1.4f, 0.7f};    // half its width, height and depth; it stands on the ground

// Custom Host Reflected ECS Components registered into stratum::ecs::TypeRegistry
struct FrontiersExpeditionTracker {
    float distance_traveled_m = 0.0f;
    uint32_t biomes_visited_mask = 0u;
    uint32_t combo_chain = 0u;
    bool barricade_breached = false;
    bool shrine_activated = false;
};

struct FrontiersCombatTelemetry {
    uint32_t light_hits = 0u;
    uint32_t heavy_hits = 0u;
    uint32_t dodges = 0u;
    uint32_t parry_ripostes = 0u;
    float weapon_charge = 0.0f;
};

struct HostReflectionGuard {
    bool registered = false;

    void register_types() {
        auto& reg = ecs::TypeRegistry::instance();
        if (!reg.has_type("FrontiersExpeditionTracker")) {
            auto desc = ecs::ComponentBuilder<FrontiersExpeditionTracker>(
                            "FrontiersExpeditionTracker", "Frontiers Expedition Tracker", "Aether Frontiers Host", 1u)
                            .property("distance_traveled_m", &FrontiersExpeditionTracker::distance_traveled_m,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 100000.0, .step = 1.0})
                            .property("biomes_visited_mask", &FrontiersExpeditionTracker::biomes_visited_mask,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 31.0, .step = 1.0})
                            .property("combo_chain", &FrontiersExpeditionTracker::combo_chain,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 16.0, .step = 1.0})
                            .property("barricade_breached", &FrontiersExpeditionTracker::barricade_breached)
                            .property("shrine_activated", &FrontiersExpeditionTracker::shrine_activated)
                            .build();
            (void)reg.register_type(std::move(desc), true);
        }
        if (!reg.has_type("FrontiersCombatTelemetry")) {
            auto desc = ecs::ComponentBuilder<FrontiersCombatTelemetry>(
                            "FrontiersCombatTelemetry", "Frontiers Combat Telemetry", "Aether Frontiers Host", 1u)
                            .property("light_hits", &FrontiersCombatTelemetry::light_hits)
                            .property("heavy_hits", &FrontiersCombatTelemetry::heavy_hits)
                            .property("dodges", &FrontiersCombatTelemetry::dodges)
                            .property("parry_ripostes", &FrontiersCombatTelemetry::parry_ripostes)
                            .property("weapon_charge", &FrontiersCombatTelemetry::weapon_charge,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 1.0})
                            .build();
            (void)reg.register_type(std::move(desc), true);
        }
        registered = true;
    }

    ~HostReflectionGuard() {
        if (registered) {
            auto& reg = ecs::TypeRegistry::instance();
            (void)reg.unregister_type("FrontiersExpeditionTracker");
            (void)reg.unregister_type("FrontiersCombatTelemetry");
        }
    }
};

struct GameOptions {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    rhi::VkDeviceSelection gpu_selection{};
    bool headless = false;
    bool cpu_only = false;
    bool verify_completion = false;
    bool p3_all = false;
    bool upscaler_specified = false;
    bool verify_upscaler_hardware = false;
    bool upscaler_enabled = true;
    render::UpscalerBackend upscaler_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscaler_quality = render::UpscalerQuality::Quality;
    bool upscaler_quality_specified = false;
    float upscaler_sharpness = 0.35f;
    bool mp_scale_check = false;
    uint32_t mp_scale_clients = 64u;
    double mp_max_tick_p99_ms = 0.0; // 0: the limit for this kind of build
    network::NetworkImpairmentPreset net_profile = network::NetworkImpairmentPreset::Hostile;
    bool cook_verify = false;
    bool no_plugin = false;
    bool player = false;     // a person plays; the default when a window opens
    bool player_bot = false; // a test player operates the same controls
    bool autopilot = false;  // the scripted run, in a window
    bool verify_save_reload = false;
    bool vertical_slice_10min = false;
    double soak_hours = 0.0;
    uint32_t soak_cycles = 0u;
    uint32_t render_interval = 0u;
    double max_rss_drift_mib = 64.0;
    double max_tracked_drift_mib = 2.0;
    double max_vram_drift_mib = 32.0;
    double max_p99_ratio = 3.5;
    uint32_t fps = 60u;
    uint32_t sim_ticks = kDefaultSimTicks;
    bool sim_ticks_specified = false;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    fs::path world_dir;
    fs::path cache_dir;
    fs::path dump_ppm_path;
    fs::path dump_png_path;
    fs::path replay_out_path;
    fs::path replay_in_path;
    fs::path debug_trace_path;
    uint64_t debug_fault_tick = 0ULL;
    fs::path save_slot_path;
    fs::path json_report_path;
    bool check_budget = false;
    fs::path budget_dir;
    fs::path budget_file;
};

struct CompletionCheck {
    std::string name;
    bool enabled = true;
    bool passed = false;
    std::string detail;
};

struct NpcActor {
    std::string name;
    uint32_t index = 0u;
    uint32_t town_id = 0u; // 0 = Riverwatch, 1 = MesaOutpost
    uint32_t role_id = 0u; // 0 = Guard, 1 = Artisan, 2 = Scout, 3 = Raider
    ecs::Entity entity = ecs::Entity::null();
    nav::CrowdAgentHandle crowd_handle = nav::kInvalidCrowdAgent;
    WorldCoord3 home_world{};
    WorldCoord3 patrol_world{};
    float hp = 100.0f;
    bool alive = true;
};

struct BiomeTrackerSystemState {
    uint64_t ticks = 0ULL;
    uint32_t biomes_mask = 0u;
};

struct CombatSystemState {
    uint64_t ticks = 0ULL;
    uint32_t active_enemies = 0u;
};

bool parse_u32(std::string_view sv, uint32_t& out) noexcept {
    if (sv.empty()) return false;
    uint32_t v = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool parse_u64(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0ULL;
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
        "Aether Frontiers: Shattered Horizons (4x4 km Flagship Standalone Pure-SDK Stratum Action RPG)\n"
        "Usage: %s [options]\n"
        "  --autopilot                Watch the scripted run in a window instead of playing\n"
        "  --player-bot               Let a test player win the game through the real controls (also works headless)\n"
        "  --player                   Player-controlled mode for --replay-in; the default when a window opens\n"
        "  --save-slot <path>         Saved game file (default: in the user's data folder when playing)\n"
        "  --headless                 Run offscreen headless vertical slice\n"
        "  --cpu-only                 Force pure-CPU headless Software RHI mode\n"
        "  --backend <name>           RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>                Vulkan GPU selector (index 0|1, discrete|integrated, vendor, or name)\n"
        "  --width <W> --height <H>   Framebuffer resolution (e.g. --width 2560 --height 1440)\n"
        "  --fps <30|60|120>          Simulated display refresh rate in headless mode (default 60)\n"
        "  --sim-ticks <N>            Exact fixed simulation ticks to execute (default 300)\n"
        "  --vertical-slice-10min     Run accelerated 10-minute playable vertical slice (36,000 ticks @ 60Hz)\n"
        "  --soak-hours <H>           Run accelerated continuous stability soak covering H hours (e.g. 4.0 = 864,000 ticks)\n"
        "  --soak-cycles <N>          Run N continuous soak cycles\n"
        "  --render-interval <N>      Render every N ticks in accelerated 10-min / soak mode\n"
        "  --verify-save-reload       Mid-run DET2 save + corrupt rejection + .bak fallback + bit-exact reload\n"
        "  --verify-completion        Enforce strict exit-0 completion gate across all 20 roadmap ranks\n"
        "  --check-budget             Enforce hardware-specific perf regression budget (incl. 1440p <= 8.33 ms Blackwell)\n"
        "  --budget-dir <dir>         Directory of hardware budget JSON profiles (implies --check-budget)\n"
        "  --budget-file <path>       Explicit hardware budget JSON profile file (implies --check-budget)\n"
        "  --debug-trace <path>       Record opt-in AI gameplay debugger .sttrace\n"
        "  --debug-fault-tick <N>     Inject deterministic fault at tick N for causal diagnosis\n"
        "  --mp-scale-check           Run Rank 11 64-client spatial AOI + lag-comp multiplayer scale verification\n"
        "  --mp-clients <N>           Client count for --mp-scale-check (default 64)\n"
        "  --mp-max-tick-p99-ms <ms>  Server tick limit for --mp-scale-check (default 25; 150 in debug and sanitizer builds)\n"
        "  --net-profile <name>       Impairment profile: none|lan|wifi|mobile_4g|hostile|blackout_3s\n"
        "  --cook-verify              Verify glTF/GLB interchange -> Rank 10 SHA-256 incremental cook pipeline\n"
        "  --p3-all                   Enable full P3 next-gen rendering stack (DDGI+VGeo+VT+RT+Upscale+Clouds)\n"
        "  --upscaler <mode>          Upscaler: off|auto|native_tsr|dlss|fsr|xess\n"
        "  --verify-upscaler-hardware Test each vendor upscaler and the fallback picture on the selected GPU before the game starts\n"
        "  --upscaler-quality <q>     Quality: native_aa|ultra_quality|quality|balanced|performance|ultra_performance\n"
        "  --replay-out <path>        Record deterministic .streplay\n"
        "  --replay-in <path>         Verify deterministic .streplay playback\n"
        "  --world-dir <dir>          NVMe directory for baked 4x4 km streaming world (default next to exe)\n"
        "  --cache-dir <dir>          NVMe directory for persistent STPC/STPW PSO prewarm cache\n"
        "  --dump-png <path>          Write final framebuffer PNG\n"
        "  --dump-ppm <path>          Write final framebuffer PPM\n"
        "  --json-report <path>       Write structured JSON verification report\n"
        "  --no-plugin                Disable dynamic aether_frontiers_plugin loading\n"
        "  -h, --help                 Show this help\n",
        argv0 ? argv0 : "aether_frontiers");
}

bool parse_cli(int argc, char** argv, GameOptions& opts, bool& help_requested) {
    help_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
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
        } else if (arg == "--verify-save-reload") {
            opts.verify_save_reload = true;
        } else if (arg == "--vertical-slice-10min") {
            opts.vertical_slice_10min = true;
            opts.headless = true;
        } else if (arg == "--p3-all") {
            opts.p3_all = true;
        } else if (arg == "--mp-scale-check" || arg == "--mp-scale-load") {
            opts.mp_scale_check = true;
        } else if (arg == "--cook-verify") {
            opts.cook_verify = true;
        } else if (arg == "--player") {
            opts.player = true;
        } else if (arg == "--player-bot") {
            opts.player_bot = true;
        } else if (arg == "--autopilot") {
            opts.autopilot = true;
        } else if (arg == "--no-plugin") {
            opts.no_plugin = true;
        } else if (arg == "--check-budget") {
            opts.check_budget = true;
        } else if (arg == "--backend" && i + 1 < argc) {
            rhi::RhiBackendKind bk = rhi::RhiBackendKind::Auto;
            if (!rhi::parse_rhi_backend(argv[++i], bk)) return false;
            opts.backend = bk;
        } else if (arg == "--gpu" && i + 1 < argc) {
            auto gsel = rhi::parse_vk_device_selection(argv[++i]);
            if (!gsel) return false;
            opts.gpu_selection = *gsel;
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.width) || opts.width < 64u || opts.width > 7680u) return false;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.height) || opts.height < 64u || opts.height > 4320u) return false;
        } else if (arg == "--fps" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.fps) || opts.fps < 10u || opts.fps > 480u) return false;
        } else if (arg == "--sim-ticks" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.sim_ticks) || opts.sim_ticks == 0u) return false;
            opts.sim_ticks_specified = true;
        } else if (arg == "--soak-hours" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.soak_hours) || opts.soak_hours <= 0.0) return false;
            opts.headless = true;
        } else if (arg == "--soak-cycles" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.soak_cycles) || opts.soak_cycles == 0u) return false;
            opts.headless = true;
        } else if (arg == "--render-interval" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.render_interval)) return false;
        } else if (arg == "--max-rss-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_rss_drift_mib) || opts.max_rss_drift_mib < 0.0) return false;
        } else if (arg == "--max-tracked-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_tracked_drift_mib) || opts.max_tracked_drift_mib < 0.0) return false;
        } else if (arg == "--max-vram-drift-mib" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_vram_drift_mib) || opts.max_vram_drift_mib < 0.0) return false;
        } else if (arg == "--max-p99-ratio" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_p99_ratio) || opts.max_p99_ratio < 0.0) return false;
        } else if (arg == "--mp-clients" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.mp_scale_clients) || opts.mp_scale_clients < 2u || opts.mp_scale_clients > 256u) {
                return false;
            }
        } else if (arg == "--mp-max-tick-p99-ms" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.mp_max_tick_p99_ms) || opts.mp_max_tick_p99_ms <= 0.0) return false;
        } else if (arg == "--net-profile" && i + 1 < argc) {
            network::NetworkImpairmentPreset p = network::NetworkImpairmentPreset::Hostile;
            if (!network::parse_impairment_preset(argv[++i], p)) return false;
            opts.net_profile = p;
        } else if (arg == "--upscaler" && i + 1 < argc) {
            if (!render::parse_upscaler_cli_option(argv[++i], opts.upscaler_enabled, opts.upscaler_backend)) {
                return false;
            }
            opts.upscaler_specified = true;
        } else if (arg == "--verify-upscaler-hardware") {
            opts.verify_upscaler_hardware = true;
        } else if (arg == "--upscaler-quality" && i + 1 < argc) {
            if (!render::parse_upscaler_quality(argv[++i], opts.upscaler_quality)) return false;
            opts.upscaler_quality_specified = true;
        } else if (arg == "--world-dir" && i + 1 < argc) {
            opts.world_dir = argv[++i];
        } else if (arg == "--cache-dir" && i + 1 < argc) {
            opts.cache_dir = argv[++i];
        } else if (arg == "--dump-png" && i + 1 < argc) {
            opts.dump_png_path = argv[++i];
        } else if (arg == "--dump-ppm" && i + 1 < argc) {
            opts.dump_ppm_path = argv[++i];
        } else if (arg == "--replay-out" && i + 1 < argc) {
            opts.replay_out_path = argv[++i];
        } else if (arg == "--replay-in" && i + 1 < argc) {
            opts.replay_in_path = argv[++i];
        } else if (arg == "--debug-trace" && i + 1 < argc) {
            opts.debug_trace_path = argv[++i];
        } else if (arg == "--debug-fault-tick" && i + 1 < argc) {
            if (!parse_u64(argv[++i], opts.debug_fault_tick) || opts.debug_fault_tick == 0ULL) return false;
        } else if (arg == "--save-slot" && i + 1 < argc) {
            opts.save_slot_path = argv[++i];
        } else if (arg == "--json-report" && i + 1 < argc) {
            opts.json_report_path = argv[++i];
        } else if (arg == "--budget-dir" && i + 1 < argc) {
            opts.budget_dir = argv[++i];
            opts.check_budget = true;
        } else if (arg == "--budget-file" && i + 1 < argc) {
            opts.budget_file = argv[++i];
            opts.check_budget = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return false;
        }
    }
    const bool scripted_only = opts.verify_completion || opts.verify_save_reload || opts.check_budget ||
                               opts.vertical_slice_10min || opts.soak_hours > 0.0 || opts.soak_cycles > 0u ||
                               opts.debug_fault_tick != 0u;
    if ((opts.player || opts.player_bot) && (scripted_only || opts.autopilot)) {
        std::fprintf(stderr, "--player and --player-bot do not work with the checks of the scripted run\n");
        return false;
    }
    if (opts.player && opts.headless && !opts.player_bot && opts.replay_in_path.empty()) {
        std::fprintf(stderr, "--player needs a window, --player-bot or --replay-in\n");
        return false;
    }
    opts.player = opts.player || opts.player_bot ||
                  (!opts.headless && !opts.autopilot && !scripted_only && opts.replay_in_path.empty());
    return true;
}

// Where a game keeps what the user wants to find again next time.
fs::path user_data_dir() {
    const auto from_env = [](const char* name) {
        const char* value = std::getenv(name);
        return fs::path(value != nullptr ? value : "");
    };
#if defined(_WIN32)
    const fs::path base = from_env("LOCALAPPDATA");
#elif defined(__APPLE__)
    const fs::path home = from_env("HOME");
    const fs::path base = home.empty() ? home : home / "Library" / "Application Support";
#else
    const fs::path home = from_env("HOME");
    fs::path base = from_env("XDG_DATA_HOME");
    if (base.empty() && !home.empty()) base = home / ".local" / "share";
#endif
    return base.empty() ? base : base / "AetherFrontiers";
}

fs::path find_asset_root(const fs::path& exe_dir) {
    std::error_code ec;
    const std::array<fs::path, 3> candidates{
        exe_dir,
        exe_dir.parent_path(),
        fs::current_path(ec)
    };
    for (const fs::path& c : candidates) {
        if (!c.empty() && fs::is_regular_file(c / "world" / "aether_frontiers.stpcg", ec)) {
            return c;
        }
    }
    return exe_dir;
}

void finalize_skeleton_ibms(animation::Skeleton& skel) {
    std::vector<animation::PoseTrs> rest(skel.joint_count());
    skel.fill_rest_pose(rest);
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    animation::compute_global_transforms(skel, rest, globals);
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        skel.joints[i].inverse_bind_matrix = globals[i].inverse();
    }
}

// 2.1m Hero Vanguard Guardian Skeleton (T-pose + Cape + Forearm Twist + 4-bone Spine/Head)
animation::Skeleton build_vanguard_guardian_skeleton() {
    animation::Skeleton s{};
    s.name = "VanguardGuardian210cm";
    auto add = [&](const char* name, int32_t parent, Vec3 lp, Quat lr = Quat::identity()) -> int32_t {
        animation::Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = lr.normalized();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(s.joints.size());
        s.joints.push_back(std::move(j));
        return idx;
    };

    const int32_t root   = add("Root",          -1,     Vec3( 0.00f,  0.00f,  0.00f));
    const int32_t pelvis = add("Pelvis",        root,   Vec3( 0.00f,  1.05f,  0.00f));
    const int32_t spine  = add("Spine",         pelvis, Vec3( 0.00f,  0.22f,  0.00f));
    const int32_t chest  = add("Chest",         spine,  Vec3( 0.00f,  0.22f,  0.00f));
    const int32_t neck   = add("Neck",          chest,  Vec3( 0.00f,  0.20f,  0.00f));
    (void)                 add("Head",          neck,   Vec3( 0.00f,  0.18f,  0.00f));
    const int32_t sh_l   = add("ShoulderL",     chest,  Vec3(-0.22f,  0.10f,  0.00f));
    const int32_t el_l   = add("ElbowL",        sh_l,   Vec3(-0.34f,  0.00f,  0.00f));
    (void)                 add("HandL",         el_l,   Vec3(-0.32f,  0.00f,  0.00f));
    const int32_t sh_r   = add("ShoulderR",     chest,  Vec3( 0.22f,  0.10f,  0.00f));
    const int32_t el_r   = add("ElbowR",        sh_r,   Vec3( 0.34f,  0.00f,  0.00f));
    (void)                 add("HandR",         el_r,   Vec3( 0.32f,  0.00f,  0.00f));
    (void)                 add("ForearmTwistR", el_r,   Vec3( 0.16f,  0.00f,  0.00f));
    const int32_t hip_l  = add("HipL",          pelvis, Vec3(-0.15f, -0.05f,  0.00f));
    const int32_t knee_l = add("KneeL",         hip_l,  Vec3( 0.00f, -0.50f,  0.02f));
    (void)                 add("FootL",         knee_l, Vec3( 0.00f, -0.50f, -0.02f));
    const int32_t hip_r  = add("HipR",          pelvis, Vec3( 0.15f, -0.05f,  0.00f));
    const int32_t knee_r = add("KneeR",         hip_r,  Vec3( 0.00f, -0.50f,  0.02f));
    (void)                 add("FootR",         knee_r, Vec3( 0.00f, -0.50f, -0.02f));
    const int32_t cape0  = add("CapeRoot",      chest,  Vec3( 0.00f,  0.08f, -0.16f));
    (void)                 add("CapeTip",       cape0,  Vec3( 0.00f, -0.48f, -0.12f));
    finalize_skeleton_ibms(s);
    return s;
}

// 1.35m Agile Ranger / Raider Skeleton (Mixamo naming, A-pose arms tilted -45 deg, 3 spine bones)
animation::Skeleton build_agile_ranger_mixamo_skeleton() {
    animation::Skeleton s{};
    s.name = "AgileRanger135cmMixamo";
    auto add = [&](const char* name, int32_t parent, Vec3 lp, Quat lr = Quat::identity()) -> int32_t {
        animation::Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = lr.normalized();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(s.joints.size());
        s.joints.push_back(std::move(j));
        return idx;
    };
    const Quat apose_l = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(45.0f));
    const Quat apose_r = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-45.0f));

    const int32_t root   = add("mixamorig:Root",         -1,     Vec3( 0.00f,  0.00f,  0.00f));
    const int32_t hips   = add("mixamorig:Hips",         root,   Vec3( 0.00f,  0.675f, 0.00f));
    const int32_t sp0    = add("mixamorig:Spine",        hips,   Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t sp1    = add("mixamorig:Spine1",       sp0,    Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t sp2    = add("mixamorig:Spine2",       sp1,    Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t neck   = add("mixamorig:Neck",         sp2,    Vec3( 0.00f,  0.12f,  0.00f));
    (void)                 add("mixamorig:Head",         neck,   Vec3( 0.00f,  0.13f,  0.00f));
    const int32_t arm_l  = add("mixamorig:LeftArm",      sp2,    Vec3(-0.14f,  0.08f,  0.00f), apose_l);
    const int32_t farm_l = add("mixamorig:LeftForeArm",  arm_l,  Vec3(-0.22f,  0.00f,  0.00f));
    (void)                 add("mixamorig:LeftHand",     farm_l, Vec3(-0.20f,  0.00f,  0.00f));
    const int32_t arm_r  = add("mixamorig:RightArm",     sp2,    Vec3( 0.14f,  0.08f,  0.00f), apose_r);
    const int32_t farm_r = add("mixamorig:RightForeArm", arm_r,  Vec3( 0.22f,  0.00f,  0.00f));
    (void)                 add("mixamorig:RightHand",    farm_r, Vec3( 0.20f,  0.00f,  0.00f));
    const int32_t leg_l  = add("mixamorig:LeftUpLeg",    hips,   Vec3(-0.10f, -0.035f, 0.00f));
    const int32_t knee_l = add("mixamorig:LeftLeg",      leg_l,  Vec3( 0.00f, -0.32f,  0.015f));
    (void)                 add("mixamorig:LeftFoot",     knee_l, Vec3( 0.00f, -0.32f, -0.015f));
    const int32_t leg_r  = add("mixamorig:RightUpLeg",   hips,   Vec3( 0.10f, -0.035f, 0.00f));
    const int32_t knee_r = add("mixamorig:RightLeg",     leg_r,  Vec3( 0.00f, -0.32f,  0.015f));
    (void)                 add("mixamorig:RightFoot",    knee_r, Vec3( 0.00f, -0.32f, -0.015f));
    finalize_skeleton_ibms(s);
    return s;
}

animation::SkinnedMeshAsset build_procedural_skinned_character(
    const animation::Skeleton& skel,
    float height_scale) {
    animation::SkinnedMeshAsset asset{};
    asset.skeleton = skel;
    asset.rest_mesh = assets::make_capsule_mesh(0.32f * height_scale, 0.65f * height_scale, 12u, 6u);
    for (assets::PackedVertex& v : asset.rest_mesh.vertices) {
        v.pos[1] += 1.0f * height_scale; // the origin of a character is between its feet
    }
    assets::compute_mesh_bounds(asset.rest_mesh);
    asset.skinned_vertices.resize(asset.rest_mesh.vertices.size());

    const uint32_t pelvis_j = static_cast<uint32_t>(std::max(0, skel.find_joint("Pelvis") >= 0
        ? skel.find_joint("Pelvis")
        : skel.find_joint("mixamorig:Hips")));
    const uint32_t spine_j = static_cast<uint32_t>(std::max(0, skel.find_joint("Chest") >= 0
        ? skel.find_joint("Chest")
        : skel.find_joint("mixamorig:Spine2")));

    for (size_t i = 0u; i < asset.rest_mesh.vertices.size(); ++i) {
        animation::SkinnedVertex sv{};
        sv.base = asset.rest_mesh.vertices[i];
        const float t = std::clamp(sv.base.pos[1] / (2.0f * height_scale), 0.0f, 1.0f);
        sv.joints[0] = static_cast<uint16_t>(pelvis_j);
        sv.joints[1] = static_cast<uint16_t>(spine_j);
        sv.weights[0] = 1.0f - t;
        sv.weights[1] = t;
        asset.skinned_vertices[i] = sv;
    }

    // Clip 0: Dynamic Vanguard Stride & Slash with Root Motion
    animation::AnimationClip clip{};
    clip.name = "VanguardActionCycle";
    clip.duration_sec = 1.0f;

    const int32_t root_idx = 0;
    {
        animation::JointTrack rt{};
        rt.joint_index = static_cast<uint32_t>(root_idx);
        rt.positions = {
            {0.0f, Float3{0.0f, 0.0f, 0.0f}, {}, {}},
            {0.5f, Float3{0.0f, 0.04f, 1.1f}, {}, {}},
            {1.0f, Float3{0.0f, 0.0f, 2.2f}, {}, {}},
        };
        rt.rotations = {
            {0.0f, Quat::identity(), {}, {}},
            {1.0f, Quat::identity(), {}, {}},
        };
        clip.tracks.push_back(std::move(rt));
    }

    const int32_t arm_r = skel.find_joint("ShoulderR") >= 0
        ? skel.find_joint("ShoulderR")
        : skel.find_joint("mixamorig:RightArm");
    if (arm_r >= 0) {
        animation::JointTrack tr{};
        tr.joint_index = static_cast<uint32_t>(arm_r);
        tr.rotations = {
            {0.0f, Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-20.0f)), {}, {}},
            {0.5f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(42.0f)), {}, {}},
            {1.0f, Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-20.0f)), {}, {}},
        };
        clip.tracks.push_back(std::move(tr));
    }

    const int32_t hip_l = skel.find_joint("HipL") >= 0
        ? skel.find_joint("HipL")
        : skel.find_joint("mixamorig:LeftUpLeg");
    if (hip_l >= 0) {
        animation::JointTrack tr{};
        tr.joint_index = static_cast<uint32_t>(hip_l);
        tr.rotations = {
            {0.0f, Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(22.0f)), {}, {}},
            {0.5f, Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(-22.0f)), {}, {}},
            {1.0f, Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(22.0f)), {}, {}},
        };
        clip.tracks.push_back(std::move(tr));
    }

    clip.sort_and_finalize();
    asset.clips.push_back(std::move(clip));
    return asset;
}

// Rank 13: 6-Node Deterministic Control Rig DAG (FABRIK, 2-Bone IK, Aim Look-At,
// Fixed-dt Spring Cape, Floor Contact Lock, Forearm Twist Distribution)
animation::ControlRigGraph build_vanguard_6node_control_rig() {
    animation::ControlRigGraph g{};
    g.version = animation::kCurrentControlRigVersion;
    g.name = "Vanguard6NodeControlRig";

    // Node 1: FABRIK multi-bone spine reach
    animation::ControlRigNode n_fabrik{};
    n_fabrik.id = 1u;
    n_fabrik.kind = animation::ControlRigNodeKind::FabrikIK;
    n_fabrik.name = "SpineFabrik";
    n_fabrik.weight = 0.35f;
    n_fabrik.chain_bones = {"Pelvis", "Spine", "Chest", "Neck"};
    n_fabrik.target_pos = Float3{0.0f, 1.72f, 0.14f};
    n_fabrik.max_iterations = 12u;
    g.nodes.push_back(std::move(n_fabrik));

    // Node 2: 2-Bone Right Hand IK (driven dynamically by Rank 14 Motion Warping anchors!)
    animation::ControlRigNode n_hand{};
    n_hand.id = 2u;
    n_hand.kind = animation::ControlRigNodeKind::TwoBoneIK;
    n_hand.name = "RightHandIK";
    n_hand.weight = 0.85f;
    n_hand.root_bone = "ShoulderR";
    n_hand.mid_bone = "ElbowR";
    n_hand.end_bone = "HandR";
    n_hand.target_pos = Float3{0.48f, 1.42f, 0.32f};
    n_hand.use_pole_vector = true;
    n_hand.pole_vector = Float3{0.25f, 1.10f, -0.50f};
    g.nodes.push_back(std::move(n_hand));

    // Node 3: Aim / Look-At (Neck + Head tracking enemy/shrine)
    animation::ControlRigNode n_aim{};
    n_aim.id = 3u;
    n_aim.kind = animation::ControlRigNodeKind::AimLookAt;
    n_aim.name = "HeadLookAt";
    n_aim.weight = 0.90f;
    n_aim.chain_bones = {"Neck", "Head"};
    n_aim.bone_weights = {0.4f, 0.6f};
    n_aim.target_pos = Float3{0.0f, 1.85f, 6.0f};
    n_aim.max_yaw_deg = 65.0f;
    n_aim.max_pitch_deg = 35.0f;
    g.nodes.push_back(std::move(n_aim));

    // Node 4: Fixed-dt Spring Secondary Cape
    animation::ControlRigNode n_spring{};
    n_spring.id = 4u;
    n_spring.kind = animation::ControlRigNodeKind::SpringSecondary;
    n_spring.name = "VanguardCapeSpring";
    n_spring.weight = 1.0f;
    n_spring.source_bone = "CapeRoot";
    n_spring.child_bone = "CapeTip";
    n_spring.stiffness = 85.0f;
    n_spring.damping = 9.0f;
    n_spring.max_angle_deg = 40.0f;
    n_spring.fixed_dt = 1.0f / 240.0f;
    g.nodes.push_back(std::move(n_spring));

    // Node 5: Left Foot Floor Contact Lock
    animation::ControlRigNode n_floor{};
    n_floor.id = 5u;
    n_floor.kind = animation::ControlRigNodeKind::FloorContactLock;
    n_floor.name = "FootFloorLockL";
    n_floor.weight = 1.0f;
    n_floor.root_bone = "HipL";
    n_floor.mid_bone = "KneeL";
    n_floor.end_bone = "FootL";
    n_floor.floor_height = 0.0f;
    n_floor.lock_threshold = 0.18f;
    g.nodes.push_back(std::move(n_floor));

    // Node 6: Forearm Twist Distribution
    animation::ControlRigNode n_twist{};
    n_twist.id = 6u;
    n_twist.kind = animation::ControlRigNodeKind::TwistDistribution;
    n_twist.name = "ForearmTwistR";
    n_twist.weight = 1.0f;
    n_twist.source_bone = "HandR";
    n_twist.chain_bones = {"ForearmTwistR"};
    n_twist.twist_weights = {0.5f};
    n_twist.twist_axis = Float3{1.0f, 0.0f, 0.0f};
    g.nodes.push_back(std::move(n_twist));

    // Explicit DAG order: SpineFabrik -> Aim -> HandIK -> Twist, and SpineFabrik -> CapeSpring + FloorLock
    g.edges = {
        {1u, 3u},
        {1u, 2u},
        {2u, 6u},
        {1u, 4u},
        {1u, 5u},
    };
    return g;
}

animation::MotionWarpTrack build_vanguard_warp_track() {
    animation::MotionWarpTrack tr{};
    tr.version = animation::kCurrentMotionWarpVersion;
    tr.name = "VanguardContextualWarps";
    tr.clip_index = 0u;
    tr.clip_duration_sec = 1.0f;

    auto add_win = [&](std::string name, std::string target, float t0, float t1, bool hand_ik) {
        animation::MotionWarpWindow w{};
        w.name = std::move(name);
        w.target_name = std::move(target);
        w.start_time_sec = t0;
        w.end_time_sec = t1;
        w.translation_mode = animation::WarpTranslationMode::UniformScale;
        w.rotation_mode = animation::WarpRotationMode::FaceTargetYaw;
        w.max_warp_distance = 12.0f;
        w.enable_collision_adjust = true;
        w.abort_on_obstruction = false;
        w.has_hand_ik_anchor = hand_ik;
        if (hand_ik) w.hand_ik_node_name = "RightHandIK";
        tr.windows.push_back(std::move(w));
    };

    add_win("LedgeVaultWindow", "LedgeVault", 0.05f, 0.35f, true);
    add_win("MeleeGapCloserWindow", "MeleeStrike", 0.36f, 0.65f, false);
    add_win("ShrineActivateWindow", "WorldInteractable", 0.66f, 0.95f, true);
    return tr;
}

// Content Pipeline Verification: glTF/GLB export -> reimport -> Rank 10 SHA-256 incremental cook
struct ContentPipelineReport {
    bool ran = false;
    bool ok = false;
    uint64_t glb_bytes = 0ULL;
    uint32_t imported_entities = 0u;
    uint32_t cold_cooked = 0u;
    uint32_t warm_cache_hits = 0u;
    double warm_hit_rate = 0.0;
    std::string error;
};

ContentPipelineReport run_content_pipeline_verification(
    const fs::path& asset_root,
    const fs::path& scratch_root) {
    ContentPipelineReport rep{};
    rep.ran = true;
    const fs::path work = scratch_root / ("_cook_verify_" + std::to_string(core::os_pid()));
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);

    auto cleanup = [&]() {
        std::error_code cec;
        fs::remove_all(work, cec);
    };

    const fs::path shrine_scene = asset_root / "scenes" / "frontier_shrine_prop.stscene";
    const fs::path glb_path = work / "shrine_interchange.glb";
    scene::GltfExportOptions eopts{};
    eopts.base_dir = shrine_scene.parent_path();
    auto exp = scene::export_scene_to_glb(shrine_scene, glb_path, eopts);
    if (!exp) {
        rep.error = "GLB export failed: " + exp.error().message;
        cleanup();
        return rep;
    }
    rep.glb_bytes = exp->bytes_written;

    const fs::path proj_dir = work / "cooked_project";
    const fs::path imp_dir = proj_dir / "imported";
    fs::create_directories(proj_dir / "materials", ec);
    fs::create_directories(proj_dir / "scripts", ec);
    fs::copy_file(asset_root / "materials" / "aether_vanguard.stmat",
                  proj_dir / "materials" / "aether_vanguard.stmat",
                  fs::copy_options::overwrite_existing, ec);
    fs::copy_file(asset_root / "scripts" / "frontier_rules.stscript",
                  proj_dir / "scripts" / "frontier_rules.stscript",
                  fs::copy_options::overwrite_existing, ec);
    scene::GltfImportOptions iopts{};
    iopts.out_dir = imp_dir;
    iopts.target = scene::GltfImportTarget::Scene;
    iopts.asset_name = "shrine_interchange";
    auto imp = scene::import_gltf_asset(glb_path, iopts);
    if (!imp) {
        rep.error = "GLB import failed: " + imp.error().message;
        cleanup();
        return rep;
    }
    rep.imported_entities = imp->entity_count;

    // Cold SHA-256 incremental cook
    const fs::path out_dir = work / "cooked_out";
    const fs::path cache_dir = work / "cook_cache";
    assets::IncrementalCookConfig ccfg{};
    ccfg.project_root = proj_dir;
    ccfg.root_scenes = {imp->output_path};
    ccfg.out_dir = out_dir;
    ccfg.cache_dir = cache_dir;
    ccfg.incremental = true;
    ccfg.strict = true;

    auto cold = assets::cook_incremental(ccfg);
    if (!cold || !cold->ok || !cold->graph.diagnostics().is_clean()) {
        rep.error = cold ? ("Cold cook error: " + cold->error_message) : cold.error().message;
        cleanup();
        return rep;
    }
    rep.cold_cooked = cold->stats.cooked_count;

    // Warm SHA-256 incremental cook -> must achieve 100% cache hit rate!
    auto warm = assets::cook_incremental(ccfg);
    if (!warm || !warm->ok) {
        rep.error = warm ? ("Warm cook error: " + warm->error_message) : warm.error().message;
        cleanup();
        return rep;
    }
    rep.warm_cache_hits = warm->stats.cache_hits;
    rep.warm_hit_rate = warm->stats.cache_hit_rate;
    rep.ok = (rep.glb_bytes > 256ULL) && (rep.imported_entities >= 2u) &&
             (rep.cold_cooked >= 1u) && (warm->stats.cooked_count == 0u) &&
             (rep.warm_hit_rate >= 0.999);
    cleanup();
    return rep;
}

double calc_percentile(std::vector<double> vals, double p) noexcept {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(vals.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1u, lo + 1u);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] + (vals[hi] - vals[lo]) * frac;
}

Quat look_rotation_xz(Vec3 from, Vec3 to) noexcept {
    const Vec3 d = Vec3(to.x - from.x, 0.0f, to.z - from.z);
    if (d.length_sq() < 1e-6f) return Quat::identity();
    const float yaw = std::atan2(d.x, d.z);
    return Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), yaw);
}

Quat camera_look_at_quat(Vec3 eye, Vec3 target) noexcept {
    Vec3 fwd = target - eye;
    const float len = fwd.length();
    if (len < 1e-5f) return Quat::identity();
    fwd /= len;
    const float yaw = std::atan2(-fwd.x, -fwd.z);
    const float pitch = std::asin(std::clamp(fwd.y, -0.999f, 0.999f));
    return (Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), yaw) *
            Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), pitch)).normalized();
}

} // namespace

int main(int argc, char** argv) {
    GameOptions opts{};
    bool help_requested = false;
    if (!parse_cli(argc, argv, opts, help_requested)) {
        print_usage(argv[0]);
        return 2;
    }
    if (help_requested) {
        print_usage(argv[0]);
        return 0;
    }

    const fs::path exe_path = core::os_executable_path();
    const fs::path exe_dir = exe_path.has_parent_path() ? exe_path.parent_path() : fs::current_path();
    const fs::path asset_root = find_asset_root(exe_dir);
    const fs::path stpcg_path = asset_root / "world" / "aether_frontiers.stpcg";
    const fs::path stvfx_path = asset_root / "vfx" / "frontiers_combat_vfx.stvfx";
    const fs::path stmat_path = asset_root / "materials" / "aether_vanguard.stmat";
    const fs::path stbt_path = asset_root / "ai" / "raider_squad.stbt";
    const fs::path stscript_path = asset_root / "scripts" / "frontier_rules.stscript";
    const fs::path stbiome_path = asset_root / "world" / "highlands_lore.stbiome";

    const bool accelerated_slice = opts.vertical_slice_10min || (opts.soak_hours > 0.0) || (opts.soak_cycles > 0u);
    const bool soak_mode = (opts.soak_hours > 0.0) || (opts.soak_cycles > 0u) || opts.vertical_slice_10min;

    // Staging dirs strictly on NVMe (exe_dir or user-provided), NEVER /tmp!
    bool own_world_dir = false;
    fs::path world_dir = opts.world_dir;
    if (world_dir.empty()) {
        world_dir = exe_dir / ("_aether_frontiers_world_" + std::to_string(core::os_pid()));
        own_world_dir = true;
    }
    bool own_cache_dir = false;
    fs::path cache_dir = opts.cache_dir;
    if (cache_dir.empty()) {
        cache_dir = exe_dir / ("_aether_frontiers_cache_" + std::to_string(core::os_pid()));
        own_cache_dir = true;
    }
    bool own_save_path = false;
    fs::path save_slot_path = opts.save_slot_path;
    if (save_slot_path.empty() && opts.player && !opts.headless && !opts.player_bot) {
        const fs::path data_dir = user_data_dir();
        save_slot_path = (data_dir.empty() ? exe_dir : data_dir) / "player.stsave";
    }
    if (save_slot_path.empty()) {
        save_slot_path = exe_dir / ("_aether_frontiers_slot_" + std::to_string(core::os_pid()) + ".stsave");
        own_save_path = true;
    }

    auto cleanup_owned_dirs = [&]() {
        std::error_code ec;
        if (own_world_dir) fs::remove_all(world_dir, ec);
        if (own_cache_dir) fs::remove_all(cache_dir, ec);
        if (own_save_path) {
            fs::remove(save_slot_path, ec);
            fs::remove(fs::path(save_slot_path.string() + ".bak"), ec);
        }
    };

    // Telemetry variables preserved past EngineRuntime teardown so MemoryTracker::total_live_bytes() == 0!
    std::string runtime_error_msg;
    std::string active_backend_name = "none";
    std::string gpu_device_name;
    uint32_t gpu_vendor_id = 0u;
    uint32_t gpu_device_id = 0u;
    std::string shader_dir_str;
    std::string shader_dir_source = "none";
    uint32_t external_shaders_loaded = 0u;
    uint64_t vk_validation_errors = 0ULL;
    uint64_t vk_sync_errors = 0ULL;
    bool vk_validation_enabled = false;
    bool vk_sync_validation_enabled = false;
    rhi::HardwareFeatureReport hw_feature_report{};
    rhi::PipelineHitchStats pipeline_hitch_stats{};
    bool pipeline_cache_warm = false;

    // 4x4 km PCG & Collab metrics
    float world_size_m = 0.0f;
    uint32_t biome_count_present = 0u;
    uint32_t settlement_count = 0u;
    uint32_t scatter_instance_count = 0u;
    uint32_t scatter_violations = 0u;
    uint32_t baked_cell_count = 0u;
    uint32_t collab_layers_committed = 0u;
    uint32_t collab_leases_verified = 0u;
    uint64_t streamed_cells_committed = 0ULL;
    uint64_t lwc_rebase_count = 0ULL;
    double hero_distance_traveled_m = 0.0;
    uint32_t biomes_traversed_count = 0u;

    // Population, Animation, Combat, Destruction, VFX metrics
    uint32_t active_npc_count = 0u;
    uint32_t nav_poly_count = 0u;
    bool nav_pre_breach_blocked = false;
    bool nav_post_breach_open = false;
    uint32_t retarget_bones_mapped = 0u;
    bool control_rig_6nodes_ok = false;
    bool warp_ledge_vault_ok = false;
    bool warp_melee_gap_ok = false;
    bool warp_paired_finisher_ok = false;
    bool warp_shrine_activate_ok = false;
    float paired_finisher_err_m = 99.0f;
    uint32_t combo_light_hits = 0u;
    uint32_t combo_heavy_hits = 0u;
    uint32_t dodges_done = 0u;
    uint32_t parry_ripostes_done = 0u;
    uint32_t barricade_chunks_fractured = 0u;
    uint32_t barricade_chunks_collapsed = 0u;
    uint32_t debris_spawned_total = 0u;
    bool barricade_breached = false;
    uint32_t foliage_bends_stamped = 0u;
    uint32_t water_ripples_emitted = 0u;
    uint32_t water_mesh_verts = 0u;
    uint32_t vfx_stages_active = 0u;
    uint64_t vfx_total_spawned = 0ULL;
    uint64_t vfx_sub_emitter_events = 0ULL;
    uint32_t vfx_ribbon_verts = 0u;
    uint32_t vfx_mesh_alive = 0u;
    bool shrine_activated = false;
    bool victory = false;

    // Player-controlled mode
    std::string player_objective;
    float player_time_s = 0.0f;
    uint32_t player_deaths = 0u;
    uint64_t player_state_hash = 0ULL;
    bool player_menu_ok = false;

    // Plugin, Scripting, Custom Material, Reflection, Replay, Save/Reload, Upscaler metrics
    size_t plugins_loaded = 0u;
    uint64_t plugin_ticks = 0ULL;
    uint64_t plugin_bt_calls = 0ULL;
    uint64_t plugin_import_calls = 0ULL;
    size_t custom_mats = 0u;
    uint32_t reflected_components = 0u;
    uint32_t parallel_wave_width = 0u;
    bool save_ok = false;
    bool bak_fallback_ok = false;
    bool replay_ok = true;
    bool exact_ticks_ok = true;
    uint64_t expected_target_ticks = 0ULL;
    uint64_t total_fixed_ticks = 0ULL;
    uint64_t final_state_hash = 0ULL;
    uint32_t terrain_chunks_gpu = 0u;
    uint32_t foliage_visible_gpu = 0u;
    bool ddgi_on = false;
    bool atmo_on = false;
    bool clouds_on = false;
    bool upscaler_on = false;
    std::string upscaler_active_backend = "none";
    uint32_t upscaler_render_w = 0u;
    uint32_t upscaler_render_h = 0u;
    uint32_t upscaler_display_w = 0u;
    uint32_t upscaler_display_h = 0u;

    // Perf & Soak telemetry
    std::vector<double> perf_frame_times_ms;
    std::vector<double> perf_gpu_times_ms;
    double perf_peak_ram_mib = 0.0;
    double perf_peak_vram_mib = 0.0;
    uint32_t perf_max_draw_calls = 0u;

    const auto soak_wall_t0 = std::chrono::steady_clock::now();
    std::vector<runtime::SoakSamplePoint> soak_samples;
    uint64_t soak_cumulative_ticks = 0ULL;
    uint32_t soak_cycles_completed = 0u;
    uint64_t soak_save_cycles_total = 0ULL;
    uint64_t soak_rendered_frames = 0ULL;
    bool soak_aborted_rss = false;

    // What is known about the vendor upscalers (Rank 5). The check on the GPU runs on its own, before the game.
    rhi::UpscalerEvidence upscaler_evidence{};
    for (const auto& part : rhi::kUpscalerEvidenceParts) {
        (upscaler_evidence.*part.result).detail = "the game ended before this was known";
    }
    rhi::UpscalerEvidence upscaler_gpu_check{};
    if (opts.verify_upscaler_hardware) {
        if (auto e = render::verify_upscaler_on_gpu(opts.gpu_selection)) {
            upscaler_gpu_check = std::move(*e);
        } else {
            upscaler_gpu_check.hardware_fallback_image = {rhi::CheckState::Failed, e.error().message};
        }
    }

    // Rank 10 Content Pipeline Verification (optional flag)
    ContentPipelineReport content_rep{};
    if (opts.cook_verify) {
        content_rep = run_content_pipeline_verification(asset_root, exe_dir);
        if (!content_rep.ok) {
            runtime_error_msg = "Content pipeline cook verify failed: " + content_rep.error;
        }
    }

    // Rank 11 Multiplayer Scale-Load Verification (optional flag)
    // Its report is kept whatever the result is, and a failure does not stop the rest of the run.
    std::optional<network::NetScaleLoadReport> mp_scale_report;
    if (opts.mp_scale_check) {
        network::NetScaleLoadConfig mcfg{};
        mcfg.client_count = opts.mp_scale_clients;
        mcfg.extra_world_entities = 200u;
        mcfg.ticks = 120u;
        mcfg.shard_count = 4u;
        mcfg.worker_threads = 2u;
        mcfg.profile = opts.net_profile;
        mcfg.enable_churn = true;
        mcfg.max_tick_p99_ms = opts.mp_max_tick_p99_ms > 0.0 ? opts.mp_max_tick_p99_ms
                                                             : network::default_scale_load_tick_limit_ms();
        auto mres = network::run_net_scale_load(mcfg);
        mp_scale_report = mres ? std::move(*mres)
                               : network::make_net_scale_load_error_report(mcfg, mres.error().message);
        if (!mp_scale_report->passed) {
            std::fprintf(stderr, "Multiplayer load check: %s\n", mp_scale_report->failure_reason.c_str());
        }
    }
    const bool mp_scale_ok = !mp_scale_report || mp_scale_report->passed;

    // Main Scoped Engine Session (guarantees 100% teardown before MemoryTracker check!)
    if (runtime_error_msg.empty()) {
        HostReflectionGuard reflection_guard;
        reflection_guard.register_types();

        // 1. Rank 15: Load & Generate 4x4 km 5-Biome PCG World (.stpcg) + Bake 16 Streaming Cells
        world::PcgEnvironmentSpec pcg_spec{};
        if (fs::is_regular_file(stpcg_path)) {
            auto sres = world::load_stpcg(stpcg_path);
            if (!sres) {
                runtime_error_msg = "Failed loading aether_frontiers.stpcg: " + sres.error().message;
            } else {
                pcg_spec = std::move(*sres);
            }
        } else {
            pcg_spec = world::make_pcg_preset_4x4km(42015ULL);
        }

        world::PcgEnvironmentResult pcg_env{};
        world::PcgBakeResult pcg_bake{};
        if (runtime_error_msg.empty()) {
            auto eres = world::generate_pcg_environment(pcg_spec);
            if (!eres) {
                runtime_error_msg = "PCG 4x4km generation failed: " + eres.error().message;
            } else {
                pcg_env = std::move(*eres);
                world_size_m = pcg_env.spec.world_size_m;
                biome_count_present = pcg_env.biome_count_present;
                settlement_count = static_cast<uint32_t>(pcg_env.settlements.size());
                scatter_instance_count = static_cast<uint32_t>(pcg_env.scatter_instances.size());
                scatter_violations = pcg_env.excluded_scatter_violations;

                std::error_code ec;
                fs::create_directories(world_dir, ec);
                auto bres = world::bake_pcg_streaming_cells(pcg_env, world_dir);
                if (!bres) {
                    runtime_error_msg = "PCG cell bake failed: " + bres.error().message;
                } else {
                    pcg_bake = std::move(*bres);
                    baked_cell_count = pcg_bake.baked_cell_count;
                }
            }
        }

        // 2. Rank 20: Initialize Collaborative World Layers (.stlayer) & Fine-Grained Kernel Leases
        if (runtime_error_msg.empty()) {
            auto cw = world::init_collab_world(world_dir);
            if (!cw) {
                runtime_error_msg = "Collab world init failed: " + cw.error().message;
            } else {
                const float rw_y = pcg_env.settlements[0].plateau_elevation_m;
                const float mo_y = pcg_env.settlements[1].plateau_elevation_m;

                // Cell containing Riverwatch (-680, -420) -> cell_1_1; MesaOutpost (+720, +480) -> cell_2_2
                auto commit_collab_prop = [&](std::string cell_id,
                                              std::string layer_name,
                                              std::string author,
                                              std::string entity_name,
                                              Float3 pos,
                                              Float3 scale,
                                              Float4 albedo,
                                              float emissive) -> bool {
                    world::AcquireLeaseRequest lreq{};
                    lreq.scope = world::LeaseScope::CellLayer;
                    lreq.cell_id = cell_id;
                    lreq.layer_name = layer_name;
                    lreq.author_id = author;
                    lreq.session_id = "frontiers_boot";
                    lreq.ttl_ms = 60000ULL;
                    lreq.hold_kernel_lock = true;
                    auto lease = world::acquire_lease(world_dir, lreq);
                    if (!lease) {
                        runtime_error_msg = "Collab lease acquire failed: " + lease.error().message;
                        return false;
                    }
                    ++collab_leases_verified;

                    scene::SceneDocument ldoc{};
                    ldoc.name = layer_name;
                    scene::SceneEntity ent{};
                    ent.name = entity_name;
                    ent.id = scene::EntityId{0xAF200001ULL + collab_layers_committed, 1ULL};
                    ent.pos = pos;
                    ent.scale = scale;
                    ent.mesh = "proc://cylinder";
                    scene::SceneMaterial smat{};
                    smat.albedo = albedo;
                    smat.metallic = 0.35f;
                    smat.roughness = 0.22f;
                    smat.emissive = emissive;
                    ent.material = smat;
                    ldoc.entities.push_back(std::move(ent));

                    world::CommitLayerRequest creq{};
                    creq.cell_id = cell_id;
                    creq.layer_name = layer_name;
                    creq.author_id = author;
                    creq.session_id = "frontiers_boot";
                    creq.lease_id = lease->lease_id;
                    creq.scene = std::move(ldoc);
                    creq.condition = scene::SceneWriteCondition::force_replace();
                    auto cres = world::commit_layer(world_dir, creq);
                    world::ReleaseLeaseRequest rreq{};
                    rreq.lease_id = lease->lease_id;
                    rreq.author_id = author;
                    rreq.cell_id = cell_id;
                    (void)world::release_lease(world_dir, rreq);
                    if (!cres) {
                        runtime_error_msg = "Collab layer commit failed: " + cres.error().message;
                        return false;
                    }
                    ++collab_layers_committed;
                    return true;
                };

                (void)commit_collab_prop(
                    "cell_1_1", "gameplay_props", "level_designer_a",
                    "RiverwatchBannerBeacon",
                    Float3{-680.0f, rw_y + 2.2f, -420.0f},
                    Float3{0.8f, 4.4f, 0.8f},
                    Float4{0.18f, 0.84f, 1.0f, 1.0f}, 2.4f);

                if (runtime_error_msg.empty()) {
                    (void)commit_collab_prop(
                        "cell_2_2", "combat_encounters", "combat_designer_b",
                        "MesaOutpostShrineObelisk",
                        Float3{720.0f, mo_y + 2.6f, 480.0f},
                        Float3{1.1f, 5.2f, 1.1f},
                        Float4{1.0f, 0.72f, 0.22f, 1.0f}, 3.2f);
                }
                world::release_all_inproc_lease_handles(world_dir);
            }
        }

        // 3. Initialize EngineRuntime (Vulkan 1.3/1.4 or Software, Next-Gen DDGI+Clouds+Upscaler+PSO Prewarm)
        runtime::EngineRuntime rt;
        nav::NavMesh navmesh;
        nav::NavObstacleManager nav_obstacles;
        nav::CrowdManager crowd;
        runtime::ReplayRecorder recorder;
        runtime::ReplayPlayer player;
        bool is_replaying = false;

        if (runtime_error_msg.empty()) {
            runtime::RuntimeConfig rcfg{};
            rcfg.backend = opts.backend;
            rcfg.device_selection = opts.gpu_selection;
            rcfg.headless = opts.headless;
            rcfg.width = opts.width;
            rcfg.height = opts.height;
            rcfg.title = "Aether Frontiers: Shattered Horizons";
            rcfg.nextgen = true;
            rcfg.enable_ddgi = true;
            rcfg.enable_atmosphere = true;
            rcfg.enable_volumetric_clouds = true;
            rcfg.enable_virtual_geometry = opts.p3_all;
            rcfg.enable_virtual_texturing = opts.p3_all;
            rcfg.enable_ray_tracing = false; // Keep 1440p >= 120 FPS raster+DDGI+clouds budget clean!
            rcfg.enable_cloth_hair = opts.p3_all;
            rcfg.enable_upscaling = opts.upscaler_specified ? opts.upscaler_enabled : (opts.width >= 1920u || opts.p3_all);
            rcfg.upscaler_backend = opts.upscaler_backend;
            rcfg.upscaler_quality = opts.upscaler_quality;
            rcfg.upscaler_sharpness = opts.upscaler_sharpness;
            rcfg.shadow_map_size = 2048u;
            rcfg.enable_pipeline_cache = true;
            rcfg.enable_async_pipeline_prewarm = true;
            rcfg.wait_prewarm_on_scene_load = true;
            rcfg.pipeline_cache_dir = cache_dir;
            rcfg.hitch_threshold_ms = 33.33;
            rcfg.enable_audio = false;
            rcfg.enable_animation = true;
            rcfg.enable_ai = true;
            rcfg.enable_scripts = true;
            rcfg.enable_job_system = true;
            rcfg.enable_ui = true;
            rcfg.enable_particles = true;
            rcfg.auto_step_character_controllers = false;
            rcfg.auto_step_crowd = false;
            rcfg.rng_seed = kFrontiersRngSeed;

            if (const char* vvl_req = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
                vvl_req && std::string_view(vvl_req) == "1") {
                rcfg.enable_validation = true;
                rcfg.require_validation = true;
            }
            if (const char* sync_req = std::getenv("STRATUM_VK_SYNC_VALIDATION");
                sync_req && std::string_view(sync_req) == "1") {
                rcfg.enable_validation = true;
                rcfg.enable_sync_validation = true;
            }

            if (!opts.no_plugin) {
                const fs::path ppath = exe_dir / "plugins" / FRONTIERS_PLUGIN_FILENAME;
                std::error_code pec;
                if (fs::is_regular_file(ppath, pec)) {
                    rcfg.plugin_paths.push_back(ppath);
                }
            }

            if (auto ist = rt.init(rcfg); !ist) {
                runtime_error_msg = "EngineRuntime::init failed: " + ist.error().message;
            }
        }

        // Load plugin custom asset importer (.stbiome), build unified flagship SceneDocument, and load transactionally!
        ecs::Entity cam_ent = ecs::Entity::null();
        ecs::Entity hero_ent = ecs::Entity::null();
        ecs::Entity companion_ent = ecs::Entity::null();
        ecs::Entity captain_ent = ecs::Entity::null();
        ecs::Entity barricade_ent = ecs::Entity::null();
        ecs::Entity shrine_ent = ecs::Entity::null();
        ecs::Entity water_ent = ecs::Entity::null();
        ecs::Entity vfx_ent = ecs::Entity::null();
        std::vector<NpcActor> npcs;
        nav::NavObstacleHandle barricade_nav_handle = nav::kInvalidNavObstacle;

        animation::Skeleton hero_skel = build_vanguard_guardian_skeleton();
        animation::Skeleton agile_skel = build_agile_ranger_mixamo_skeleton();
        animation::PairedSyncController paired_sync{};
        animation::ContextualInteractionPlan active_warp_plan{};
        uint64_t hero_skin_asset_id = 0ULL;
        uint64_t agile_skin_asset_id = 0ULL;
        uint64_t cube_mesh_id = 0ULL;

        const WorldCoord3 rw_center_w(
            static_cast<double>(pcg_env.settlements[0].center_xz.x),
            static_cast<double>(pcg_env.settlements[0].plateau_elevation_m),
            static_cast<double>(pcg_env.settlements[0].center_xz.y));
        const WorldCoord3 mo_center_w(
            static_cast<double>(pcg_env.settlements[1].center_xz.x),
            static_cast<double>(pcg_env.settlements[1].plateau_elevation_m),
            static_cast<double>(pcg_env.settlements[1].center_xz.y));
        const WorldCoord3 river_cross_w(
            -120.0,
            static_cast<double>(pcg_env.terrain ? pcg_env.terrain->sample_height(-120.0f, -80.0f) : 20.0f),
            -80.0);
        const WorldCoord3 alpine_overlook_w(
            -380.0,
            static_cast<double>(pcg_env.terrain ? pcg_env.terrain->sample_height(-380.0f, 780.0f) : 160.0f),
            780.0);

        auto sample_ground_y = [&](double wx, double wz) -> double {
            if (!pcg_env.terrain) return 0.0;
            return static_cast<double>(
                pcg_env.terrain->sample_height(static_cast<float>(wx), static_cast<float>(wz)));
        };

        WorldCoord3 hero_world_pos = rw_center_w;
        Quat hero_rot = Quat::identity();
        WorldCoord3 captain_world_pos = mo_center_w + WorldCoord3(-12.0, 0.0, -8.0);
        Quat captain_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(180.0f));
        uint32_t visited_biomes_mask = 0u;
        bool ledge_vault_done = false;
        bool river_crossed = false;
        bool barricade_destroyed = false;
        bool melee_gap_done = false;
        bool dodge_done = false;
        bool parry_started = false;
        bool parry_completed = false;
        bool shrine_done = false;
        uint32_t light_hits = 0u;
        uint32_t heavy_hits = 0u;
        uint32_t cycle_tick_offset = 0u;

        if (runtime_error_msg.empty()) {
            // Exercise plugin .stbiome custom asset importer via AssetDatabase + AssetCooker (NVMe staging)
            if (!opts.no_plugin && fs::is_regular_file(stbiome_path)) {
                const fs::path biome_out = cache_dir / "cooked_biomes";
                assets::AssetDatabase biome_db;
                if (biome_db.scan(stbiome_path.parent_path(), false)) {
                    assets::AssetCooker cooker;
                    assets::CookOptions copts{};
                    copts.cache_dir = biome_out;
                    copts.force_recook = true;
                    if (auto cres = cooker.cook_project(biome_db, copts); cres) {
                        plugin_import_calls += cres->stats.cooked_count;
                    }
                }
            }

            // Build unified flagship SceneDocument containing Sky/Clouds, Hero, Companion, Captain,
            // Barricade, Shrine (.stscript + .stmat v2), Water Basin, 5-stage .stvfx, and all 64 NPCs (.stbt)!
            auto base_res = scene::load_stscene(pcg_bake.base_scene_path);
            if (!base_res) {
                runtime_error_msg = "Loading baked PCG base scene doc failed: " + base_res.error().message;
            } else {
                scene::SceneDocument doc = std::move(*base_res);
                doc.name = "AetherFrontiers_4x4km_Flagship";
                doc.cameras.clear();
                doc.cameras.push_back(scene::SceneCamera{
                    .name = "FrontiersMainCam",
                    .pos = Float3{static_cast<float>(rw_center_w.x) - 12.0f,
                                  static_cast<float>(rw_center_w.y) + 9.5f,
                                  static_cast<float>(rw_center_w.z) - 14.0f},
                    .look_at = Float3{static_cast<float>(rw_center_w.x) + 4.0f,
                                      static_cast<float>(rw_center_w.y) + 1.8f,
                                      static_cast<float>(rw_center_w.z) + 4.0f},
                    .fov = 55.0f, .near_z = 0.2f, .far_z = 2200.0f, .primary = true
                });
                if (doc.lights.empty()) {
                    doc.lights.push_back(scene::SceneLight{
                        .name = "FrontierSun",
                        .type = "directional",
                        .dir = Float3{0.46f, -0.78f, -0.42f},
                        .color = Float3{1.0f, 0.94f, 0.84f},
                        .intensity = 3.5f,
                        .cast_shadows = true
                    });
                }

                // Sky-Atmosphere + Multi-Scattering Volumetric Clouds entity
                {
                    scene::SceneEntity sky{};
                    sky.id = scene::EntityId{0xAF100003ULL, 3ULL};
                    sky.name = "FrontierSkyAtmosphere";
                    sky.atmosphere = scene::SceneAtmosphere{};
                    sky.volumetric_clouds = scene::SceneVolumetricClouds{};
                    doc.entities.push_back(std::move(sky));
                }

                auto add_char_entity = [&](std::string name, uint64_t hi, uint64_t lo,
                                           WorldCoord3 wpos, Float3 scale, Float4 col,
                                           float met, float rough, float emis,
                                           std::string mat_graph = {},
                                           std::string script_uri = {},
                                           std::optional<scene::SceneAiAgent> ai_desc = std::nullopt) {
                    scene::SceneEntity e{};
                    e.id = scene::EntityId{hi, lo};
                    e.name = std::move(name);
                    e.pos = Float3{static_cast<float>(wpos.x), static_cast<float>(wpos.y) + 0.9f, static_cast<float>(wpos.z)};
                    e.scale = scale;
                    e.mesh = "proc://capsule";
                    e.material_graph_uri = std::move(mat_graph);
                    scene::SceneMaterial sm{};
                    sm.albedo = col;
                    sm.metallic = met;
                    sm.roughness = rough;
                    sm.emissive = emis;
                    e.material = sm;
                    if (!script_uri.empty()) {
                        e.script = scene::SceneScript{.uri = std::move(script_uri), .kind = "vm", .enabled = true};
                    }
                    if (ai_desc.has_value()) {
                        e.ai_agent = std::move(*ai_desc);
                    }
                    doc.entities.push_back(std::move(e));
                };

                const std::string mat_rel = fs::is_regular_file(stmat_path) ? "materials/aether_vanguard.stmat" : "";
                const std::string scr_rel = fs::is_regular_file(stscript_path) ? "scripts/frontier_rules.stscript" : "";
                const std::string bt_rel = fs::is_regular_file(stbt_path) ? "ai/raider_squad.stbt" : "";

                add_char_entity("HeroVanguard", 0xAF200010ULL, 10ULL, rw_center_w,
                                Float3{1.0f, 1.0f, 1.0f}, Float4{0.16f, 0.72f, 0.96f, 1.0f},
                                // The glowing material would fill the player's view with plain white.
                                0.42f, opts.player ? 0.45f : 0.22f, opts.player ? 0.0f : 0.8f,
                                opts.player ? std::string{} : mat_rel);
                add_char_entity("AgileCompanion", 0xAF200011ULL, 11ULL, rw_center_w + WorldCoord3(2.2, 0.0, -1.6),
                                Float3{0.85f, 0.85f, 0.85f}, Float4{0.24f, 0.86f, 0.44f, 1.0f},
                                0.15f, 0.45f, 0.0f);
                add_char_entity("RaiderCaptain", 0xAF200012ULL, 12ULL, captain_world_pos,
                                Float3{1.15f, 1.15f, 1.15f}, Float4{0.92f, 0.22f, 0.16f, 1.0f},
                                0.55f, 0.30f, 0.45f);

                // Weapons show the player which way everyone faces and when an attack comes.
                uint64_t next_blade_id = 0xAF500000ULL;
                const auto add_blade = [&](const std::string& owner, const WorldCoord3& at) {
                    scene::SceneEntity b{};
                    b.id = scene::EntityId{next_blade_id, next_blade_id};
                    ++next_blade_id;
                    b.name = frontiers::PlayerSession::blade_name(owner);
                    b.pos = Float3{static_cast<float>(at.x), static_cast<float>(at.y) + 1.0f, static_cast<float>(at.z)};
                    b.scale = Float3{0.05f, 0.11f, 1.1f};
                    b.mesh = "proc://cube";
                    scene::SceneMaterial sm{};
                    sm.albedo = Float4{0.80f, 0.84f, 0.90f, 1.0f};
                    sm.metallic = 0.9f;
                    sm.roughness = 0.25f;
                    b.material = sm;
                    doc.entities.push_back(std::move(b));
                };
                if (opts.player) {
                    add_blade("HeroVanguard", rw_center_w);
                    add_blade("RaiderCaptain", captain_world_pos);
                }

                // MesaOutpost Shrine Pedestal
                {
                    const WorldCoord3 sh_w = mo_center_w + WorldCoord3(6.0, 0.0, 4.0);
                    scene::SceneEntity sh{};
                    sh.id = scene::EntityId{0xAF200013ULL, 13ULL};
                    sh.name = "MesaAetherShrine";
                    sh.pos = Float3{static_cast<float>(sh_w.x), static_cast<float>(sh_w.y) + 1.4f, static_cast<float>(sh_w.z)};
                    sh.scale = Float3{1.4f, 2.8f, 1.4f};
                    sh.mesh = "proc://sphere";
                    sh.material_graph_uri = mat_rel;
                    scene::SceneMaterial sm{};
                    sm.albedo = Float4{0.20f, 0.90f, 1.0f, 1.0f};
                    sm.metallic = 0.35f;
                    sm.roughness = 0.15f;
                    sm.emissive = 2.5f;
                    sh.material = sm;
                    if (!scr_rel.empty()) {
                        sh.script = scene::SceneScript{.uri = scr_rel, .kind = "vm", .enabled = true};
                    }
                    doc.entities.push_back(std::move(sh));
                }

                // AetherRiver Water Basin
                {
                    scene::SceneEntity wb{};
                    wb.id = scene::EntityId{0xAF200014ULL, 14ULL};
                    wb.name = "AetherRiverBasin";
                    wb.pos = river_cross_w.to_float3_lossy();
                    wb.scale = Float3{1.0f, 1.0f, 1.0f};
                    wb.mesh = "proc://plane";
                    scene::SceneMaterial sm{};
                    sm.albedo = Float4{0.10f, 0.44f, 0.68f, 0.85f};
                    sm.metallic = 0.08f;
                    sm.roughness = 0.12f;
                    wb.material = sm;
                    doc.entities.push_back(std::move(wb));
                }

                // Rank 18: 5-Stage .stvfx Combat Emitter
                {
                    scene::SceneEntity vx{};
                    vx.id = scene::EntityId{0xAF200015ULL, 15ULL};
                    vx.name = "FrontiersCombatVfx";
                    vx.pos = Float3{static_cast<float>(rw_center_w.x), static_cast<float>(rw_center_w.y) + 1.2f,
                                    static_cast<float>(rw_center_w.z) + 0.5f};
                    scene::SceneParticleEmitter pem{};
                    pem.vfx_uri = fs::is_regular_file(stvfx_path) ? "vfx/frontiers_combat_vfx.stvfx" : "";
                    pem.looping = true;
                    pem.enabled = true;
                    // Besides the effect file, an emitter sends out plain sparks, which would follow the player around.
                    if (opts.player) pem.spawn_rate = 0.0f;
                    vx.particle_emitter = pem;
                    doc.entities.push_back(std::move(vx));
                }

                // MesaBarricade destructible wall
                {
                    const WorldCoord3 bar_w = mo_center_w + WorldCoord3(-18.0, 1.4, -12.0);
                    scene::SceneEntity br{};
                    br.id = scene::EntityId{0xAF300001ULL, 100ULL};
                    br.name = "MesaBarricade";
                    br.pos = bar_w.to_float3_lossy();
                    br.scale = Float3{kBarricadeHalf.x * 2.0f, kBarricadeHalf.y * 2.0f, kBarricadeHalf.z * 2.0f};
                    br.mesh = "proc://cube";
                    scene::SceneMaterial sm{};
                    sm.albedo = Float4{0.62f, 0.36f, 0.22f, 1.0f};
                    sm.metallic = 0.15f;
                    sm.roughness = 0.72f;
                    br.material = sm;
                    doc.entities.push_back(std::move(br));
                }

                // 64 Active Town NPCs & Raider Squads (32 Riverwatch + 32 MesaOutpost) with Behavior Trees!
                npcs.reserve(kPopulationNpcCount);
                for (uint32_t idx = 0u; idx < kPopulationNpcCount; ++idx) {
                    const uint32_t town_id = (idx < 32u) ? 0u : 1u;
                    const uint32_t local_idx = idx % 32u;
                    const uint32_t role_id = (town_id == 0u) ? (local_idx % 3u) : ((local_idx < 12u) ? 3u : (local_idx % 3u));
                    const WorldCoord3 town_origin = (town_id == 0u) ? rw_center_w : mo_center_w;
                    const float angle = static_cast<float>(local_idx) * (2.0f * std::numbers::pi_v<float> / 32.0f);
                    const float radius = 10.0f + static_cast<float>(local_idx % 4u) * 6.5f;
                    const double wx = town_origin.x + static_cast<double>(std::cos(angle) * radius);
                    const double wz = town_origin.z + static_cast<double>(std::sin(angle) * radius);
                    const double wy = sample_ground_y(wx, wz);

                    NpcActor a{};
                    a.index = idx;
                    a.town_id = town_id;
                    a.role_id = role_id;
                    a.name = (town_id == 0u ? "Riverwatch_NPC_" : "MesaOutpost_NPC_") + std::to_string(local_idx);
                    a.home_world = WorldCoord3(wx, wy, wz);
                    a.patrol_world = WorldCoord3(wx + std::cos(angle + 0.5) * 4.0, wy, wz + std::sin(angle + 0.5) * 4.0);

                    const Float4 npc_col = (role_id == 3u)
                        ? Float4{0.86f, 0.24f, 0.18f, 1.0f}
                        : (town_id == 0u ? Float4{0.26f, 0.62f, 0.86f, 1.0f} : Float4{0.88f, 0.68f, 0.28f, 1.0f});
                    std::optional<scene::SceneAiAgent> ai_opt;
                    if (!bt_rel.empty()) {
                        scene::SceneAiAgent aia{};
                        aia.behavior_tree_uri = bt_rel;
                        aia.team_id = (role_id == 3u) ? 2u : 1u;
                        aia.has_patrol = true;
                        aia.patrol_a = a.home_world.to_float3_lossy();
                        aia.patrol_b = a.patrol_world.to_float3_lossy();
                        aia.enabled = true;
                        ai_opt = aia;
                    }
                    add_char_entity(a.name, 0xAF400000ULL + idx, 1000ULL + idx, a.home_world,
                                    Float3{0.85f, 0.95f, 0.85f}, npc_col, 0.20f, 0.58f, 0.0f,
                                    {}, {}, ai_opt);
                    if (opts.player && role_id == 3u) add_blade(a.name, a.home_world);
                    npcs.push_back(std::move(a));
                }

                // Load the complete unified flagship scene transactionally!
                if (auto lst = rt.load_scene_document(doc, asset_root); !lst) {
                    runtime_error_msg = "Loading unified flagship scene failed: " + lst.error().message;
                }
            }
        }

        // Configure Rank 16 Large-World Coordinates & Floating-Origin Rebasing
        if (runtime_error_msg.empty()) {
            WorldOriginConfig lwc_cfg{};
            lwc_cfg.sector_size_m = 512.0;
            lwc_cfg.rebase_threshold_m = 512.0;
            lwc_cfg.rebase_y = false;
            lwc_cfg.auto_rebase_enabled = true;
            if (auto lwc_st = rt.set_world_origin_config(lwc_cfg); !lwc_st) {
                runtime_error_msg = "LWC origin config failed: " + lwc_st.error().message;
            }
        }

        // Attach Rank 15+20 WorldStreamer (streams 16 PCG cells + auto-composes .stlayer overrides!)
        if (runtime_error_msg.empty()) {
            runtime::WorldStreamerConfig wcfg{};
            wcfg.auto_evict_on_unload = true;
            wcfg.deterministic_sync = true;
            wcfg.max_commits_per_frame_override = 4u;
            if (auto wst = rt.attach_world_partition(pcg_bake.partition_manifest_path, wcfg); !wst) {
                runtime_error_msg = "WorldStreamer attach failed: " + wst.error().message;
            } else if (auto* ws = rt.world_streamer()) {
                const SectorCoord3 init_sec = world_to_sector(rw_center_w, 512.0);
                const WorldCoord3 init_orig = sector_to_origin_world(init_sec, 512.0);
                (void)rt.rebase_world_origin(init_orig);
                const Vec3 rw_local = world_to_local(rw_center_w, rt.world_origin());
                ws->set_primary_source(rw_local, 1.0f);
                (void)ws->update_deterministic(0ULL);
                (void)ws->flush_pending(true);
            }
        }

        // Rank 9: Prewarm all scene pipelines asynchronously so sync_compile_stalls == 0!
        if (runtime_error_msg.empty()) {
            (void)rt.prewarm_scene_pipelines(true);
            (void)rt.wait_for_prewarm(10000u);
        }

        // Register parallel custom ECS systems (SystemScheduler parallel wave width >= 2!)
        BiomeTrackerSystemState biome_sys_state{};
        CombatSystemState combat_sys_state{};
        if (runtime_error_msg.empty()) {
            (void)rt.add_custom_system(
                ecs::SystemBuilder("frontiers_biome_tracker", ecs::SystemPhase::FixedPrePhysics)
                    .write_resource("FrontiersBiomeRes")
                    .execute([&biome_sys_state](ecs::SystemContext&) {
                        ++biome_sys_state.ticks;
                    })
                    .build());
            (void)rt.add_custom_system(
                ecs::SystemBuilder("frontiers_combat_telemetry", ecs::SystemPhase::FixedPrePhysics)
                    .write_resource("FrontiersCombatRes")
                    .execute([&combat_sys_state](ecs::SystemContext&) {
                        ++combat_sys_state.ticks;
                    })
                    .build());
            parallel_wave_width = rt.schedule_report().max_parallel_width;
        }

        // Resolve named entity handles from loaded SceneDocument + wire NavMesh, Barricade, Animation, & Crowd!
        auto resolve_scene_handles = [&]() {
            rt.world().each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                const std::string_view n = nc.view();
                if (n == "HeroVanguard") hero_ent = e;
                else if (n == "AgileCompanion") companion_ent = e;
                else if (n == "RaiderCaptain") captain_ent = e;
                else if (n == "MesaBarricade") barricade_ent = e;
                else if (n == "MesaAetherShrine") shrine_ent = e;
                else if (n == "AetherRiverBasin") water_ent = e;
                else if (n == "FrontiersCombatVfx") vfx_ent = e;
                else if (n == "FrontiersMainCam") cam_ent = e;
                else {
                    for (NpcActor& a : npcs) {
                        if (a.name == n) {
                            a.entity = e;
                            break;
                        }
                    }
                }
            });
        };

        auto arm_barricade_and_nav = [&](bool initial_setup) -> bool {
            const Vec3 mo_local = world_to_local(mo_center_w, rt.world_origin());
            const Vec3 bar_local = mo_local + Vec3(-18.0f, kBarricadeHalf.y, -12.0f);

            if (initial_setup) {
                nav::NavGeometryInput geom{};
                geom.add_plane(mo_local, 42.0f, 42.0f);
                nav::NavMeshConfig ncfg{};
                ncfg.cell_size = 1.0f;
                ncfg.cell_height = 0.25f;
                ncfg.agent_radius = 0.4f;
                ncfg.agent_height = 1.8f;
                ncfg.tile_size_cells = 16;
                if (auto nres = navmesh.build(geom, ncfg); !nres) {
                    runtime_error_msg = "NavMesh build failed: " + nres.error().message;
                    return false;
                }
                navmesh.set_build_origin_world(rt.world_origin().origin_world_m);
                navmesh.set_query_origin_world(rt.world_origin().origin_world_m);
                nav_poly_count = navmesh.total_poly_count();
                crowd.init(&navmesh, 128u);
                rt.set_navmesh(&navmesh);
                rt.set_nav_obstacle_manager(&nav_obstacles);
                rt.set_crowd_manager(&crowd);
            }

            if (barricade_nav_handle != nav::kInvalidNavObstacle) {
                (void)nav_obstacles.remove_obstacle(navmesh, barricade_nav_handle, true);
                barricade_nav_handle = nav::kInvalidNavObstacle;
            }
            if (barricade_ent.is_valid() && rt.world().is_alive(barricade_ent)) {
                (void)rt.destruction().unregister_destructible(barricade_ent, &rt.world(), &rt.physics());
                if (auto* btf = rt.world().get<ecs::TransformComponent>(barricade_ent)) {
                    btf->position = bar_local.to_float3();
                    btf->dirty = true;
                }
                if (auto* bmr = rt.world().get<ecs::MeshRendererComponent>(barricade_ent)) {
                    bmr->visible = true;
                }
            }

            const Vec3 bar_nav_pos =
                Vec3(static_cast<float>(mo_center_w.x - navmesh.build_origin_world().x),
                     static_cast<float>(mo_center_w.y - navmesh.build_origin_world().y),
                     static_cast<float>(mo_center_w.z - navmesh.build_origin_world().z)) +
                Vec3(-18.0f, 1.4f, -12.0f);
            const AABB obs_box{
                Vec3(bar_nav_pos.x - 16.0f, bar_nav_pos.y - 2.0f, bar_nav_pos.z - 2.5f),
                Vec3(bar_nav_pos.x + 16.0f, bar_nav_pos.y + 3.0f, bar_nav_pos.z + 2.5f)
            };
            nav::NavObstacleDesc odesc{};
            odesc.shape = nav::NavObstacleShape::Box;
            odesc.position = bar_nav_pos;
            odesc.half_extents = Vec3(16.0f, 2.5f, 2.5f);
            odesc.enabled = true;
            if (auto hres = nav_obstacles.add_obstacle(navmesh, odesc, true); hres) {
                barricade_nav_handle = *hres;
            }

            auto pat = world::generate_voronoi_fracture_pattern(kBarricadeHalf, 16u, 202617ULL, true);
            if (!pat) {
                runtime_error_msg = "Voronoi fracture pattern failed: " + pat.error().message;
                return false;
            }
            world::DestructibleDesc ddesc{};
            ddesc.max_health = 100.0f;
            ddesc.fracture_threshold = 28.0f;
            ddesc.blast_impulse_scale = 1.25f;
            ddesc.total_mass = 180.0f;
            ddesc.breach_fraction = 0.25f;
            ddesc.material_tag = 1u;
            ddesc.net_id = 701u;
            ddesc.debris_mesh_asset_id = cube_mesh_id;
            ddesc.debris_color = Float4{0.68f, 0.40f, 0.22f, 1.0f};
            ddesc.nav_obstacle_handle = barricade_nav_handle;
            ddesc.nav_obstacle_bounds = obs_box;
            ddesc.pattern = std::move(*pat);
            if (barricade_ent.is_valid() && rt.world().is_alive(barricade_ent)) {
                if (auto dst = rt.destruction().register_destructible(barricade_ent, ddesc, rt.world()); !dst) {
                    runtime_error_msg = "Register destructible barricade failed: " + dst.error().message;
                    return false;
                }
            }
            return true;
        };

        if (runtime_error_msg.empty()) {
            cube_mesh_id = rt.assets().register_mesh("proc://frontiers_cube", assets::make_cube_mesh());
            resolve_scene_handles();
            active_npc_count = static_cast<uint32_t>(npcs.size());

            // Ensure AnimationSystem exists & bind Rank 13 Cross-Skeleton Retargeter + 6-Node Control Rig + Rank 14 Motion Warp!
            if (auto* anim = rt.sim_session().ensure_animation_system()) {
                hero_skin_asset_id = anim->register_skinned_asset(
                    "proc://vanguard_guardian", build_procedural_skinned_character(hero_skel, 1.0f), &rt.assets());
                agile_skin_asset_id = anim->register_skinned_asset(
                    "proc://agile_ranger", build_procedural_skinned_character(agile_skel, 0.68f), &rt.assets());

                // The drawn mesh has to be the one that the animation deforms.
                const auto show_skin = [&](ecs::Entity e, uint64_t skin_asset_id) {
                    if (auto* mr = rt.world().get<ecs::MeshRendererComponent>(e)) mr->mesh_asset_id = skin_asset_id;
                };
                if (hero_ent.is_valid() && rt.world().is_alive(hero_ent)) {
                    show_skin(hero_ent, hero_skin_asset_id);
                    rt.world().add_component<ecs::SkinnedMeshComponent>(hero_ent, ecs::SkinnedMeshComponent{
                        .skeleton_asset_id = hero_skin_asset_id, .active_clip_index = 0u, .playing = true, .looping = true
                    });
                    (void)anim->bind_entity(hero_ent, hero_skin_asset_id);
                }
                if (companion_ent.is_valid() && rt.world().is_alive(companion_ent)) {
                    show_skin(companion_ent, agile_skin_asset_id);
                    rt.world().add_component<ecs::SkinnedMeshComponent>(companion_ent, ecs::SkinnedMeshComponent{
                        .skeleton_asset_id = agile_skin_asset_id, .active_clip_index = 0u, .playing = true, .looping = true
                    });
                    (void)anim->bind_entity(companion_ent, agile_skin_asset_id);
                }

                const animation::RetargetProfile rprof =
                    animation::auto_build_retarget_profile(hero_skel, agile_skel, "VanguardToAgile");
                if (auto rst = anim->set_entity_retarget_from_entity(companion_ent, hero_ent, rprof); rst) {
                    retarget_bones_mapped = static_cast<uint32_t>(rprof.bone_maps.size() + rprof.chains.size());
                }
                const animation::ControlRigGraph crig = build_vanguard_6node_control_rig();
                if (auto cst = anim->bind_control_rig(hero_ent, crig); cst) {
                    control_rig_6nodes_ok = (crig.nodes.size() == 6u);
                }
                anim->set_motion_warp_physics_world(&rt.physics());
                (void)anim->bind_motion_warp_track(hero_ent, build_vanguard_warp_track());
            }

            // Attach 5-stage .stvfx graph onto FrontiersCombatVfx if not auto-attached by scene loader
            if (vfx_ent.is_valid() && rt.world().is_alive(vfx_ent)) {
                if (!rt.particles().find_vfx_graph(vfx_ent) && fs::is_regular_file(stvfx_path)) {
                    auto vres = particles::load_stvfx_file(stvfx_path);
                    if (!vres) {
                        runtime_error_msg = "Loading frontiers_combat_vfx.stvfx failed: " + vres.error().message;
                    } else {
                        if (auto ast = rt.particles().attach_vfx_graph(vfx_ent, std::move(*vres), stvfx_path.string()); !ast) {
                            runtime_error_msg = "Attaching .stvfx graph failed: " + ast.error().message;
                        }
                    }
                }
                if (const auto* vg = rt.particles().find_vfx_graph(vfx_ent)) {
                    vfx_stages_active = vg->stats().stage_count;
                }
            }

            // Build NavMesh + Destructible Barricade + bind MesaOutpost CrowdManager agents!
            if (arm_barricade_and_nav(true)) {
                if (rt.ai()) {
                    rt.ai()->register_target_entity(hero_ent, 0u, 1.0f);
                }
                for (NpcActor& a : npcs) {
                    if (opts.player && a.role_id == 3u) continue; // the rules of the player mode move the raiders
                    if (a.town_id == 1u && a.entity.is_valid() && rt.world().is_alive(a.entity)) {
                        nav::CrowdAgentParams cp{};
                        cp.max_speed = (a.role_id == 3u) ? 4.2f : 2.6f;
                        const Vec3 lp = world_to_local(a.home_world, rt.world_origin());
                        if (auto ch = crowd.add_agent(lp, cp, a.entity); ch) {
                            a.crowd_handle = *ch;
                            (void)crowd.set_agent_target(*ch, world_to_local(a.patrol_world, rt.world_origin()));
                            if (rt.ai()) rt.ai()->set_agent_crowd_handle(a.entity, *ch);
                        }
                    }
                }
            }

            // Enable Rank 19 AI Gameplay Debugger when --debug-trace is requested
            if (runtime_error_msg.empty() && !opts.debug_trace_path.empty()) {
                runtime::GameplayDebuggerConfig dcfg{};
                dcfg.enabled = true;
                dcfg.event_ring_capacity = 4096u;
                dcfg.checkpoint_capacity = 1024u;
                dcfg.checkpoint_interval = 1u;
                (void)rt.configure_gameplay_debugger(dcfg);
                rt.gameplay_debugger().set_session_info(
                    "AetherFrontiers", "Stratum_4x4km_Highlands",
                    rt.active_scene_hash(), kFrontiersRngSeed, rt.clock().fixed_dt());
            }

            // Replay Setup (Rank 2 / 5)
            if (runtime_error_msg.empty() && !opts.replay_in_path.empty()) {
                auto loaded = player.load(opts.replay_in_path);
                if (!loaded) {
                    runtime_error_msg = "Replay load failed: " + loaded.error().message;
                    replay_ok = false;
                } else if (auto pst = rt.start_replay_playback(&player); !pst) {
                    runtime_error_msg = "Replay start failed: " + pst.error().message;
                    replay_ok = false;
                } else {
                    is_replaying = true;
                }
            } else if (runtime_error_msg.empty() && !opts.replay_out_path.empty()) {
                if (auto rst = rt.start_replay_recording(&recorder, 1u); !rst) {
                    runtime_error_msg = "Replay record start failed: " + rst.error().message;
                }
            }
        }

        // Save/Reload CustomBag Pack & Unpack (bit-exact DET2 parity across 30/60/120 FPS!)
        auto pack_custom_bag = [&]() -> scene::SaveCustomBag {
            scene::SaveCustomBag bag{};
            bag.set_double("hero_wx", hero_world_pos.x);
            bag.set_double("hero_wy", hero_world_pos.y);
            bag.set_double("hero_wz", hero_world_pos.z);
            bag.set_double("cap_wx", captain_world_pos.x);
            bag.set_double("cap_wy", captain_world_pos.y);
            bag.set_double("cap_wz", captain_world_pos.z);
            bag.set_double("dist_m", hero_distance_traveled_m);
            bag.set_int("biomes_mask", static_cast<int64_t>(visited_biomes_mask));
            bag.set_int("light_hits", static_cast<int64_t>(light_hits));
            bag.set_int("heavy_hits", static_cast<int64_t>(heavy_hits));
            bag.set_int("dodges", static_cast<int64_t>(dodges_done));
            bag.set_int("parries", static_cast<int64_t>(parry_ripostes_done));
            bag.set_int("cycle_off", static_cast<int64_t>(cycle_tick_offset));
            bag.set_bool("vault", ledge_vault_done);
            bag.set_bool("river", river_crossed);
            bag.set_bool("breach", barricade_destroyed);
            bag.set_bool("gap", melee_gap_done);
            bag.set_bool("dodge", dodge_done);
            bag.set_bool("p_start", parry_started);
            bag.set_bool("p_done", parry_completed);
            bag.set_bool("shrine", shrine_done);
            bag.set_bool("victory", victory);
            return bag;
        };

        auto unpack_custom_bag = [&](const scene::SaveCustomBag& bag) {
            if (auto v = bag.get_double("hero_wx")) hero_world_pos.x = *v;
            if (auto v = bag.get_double("hero_wy")) hero_world_pos.y = *v;
            if (auto v = bag.get_double("hero_wz")) hero_world_pos.z = *v;
            if (auto v = bag.get_double("cap_wx")) captain_world_pos.x = *v;
            if (auto v = bag.get_double("cap_wy")) captain_world_pos.y = *v;
            if (auto v = bag.get_double("cap_wz")) captain_world_pos.z = *v;
            if (auto v = bag.get_double("dist_m")) hero_distance_traveled_m = *v;
            if (auto v = bag.get_int("biomes_mask")) visited_biomes_mask = static_cast<uint32_t>(*v);
            if (auto v = bag.get_int("light_hits")) light_hits = static_cast<uint32_t>(*v);
            if (auto v = bag.get_int("heavy_hits")) heavy_hits = static_cast<uint32_t>(*v);
            if (auto v = bag.get_int("dodges")) dodges_done = static_cast<uint32_t>(*v);
            if (auto v = bag.get_int("parries")) parry_ripostes_done = static_cast<uint32_t>(*v);
            if (auto v = bag.get_int("cycle_off")) cycle_tick_offset = static_cast<uint32_t>(*v);
            if (auto v = bag.get_bool("vault")) ledge_vault_done = *v;
            if (auto v = bag.get_bool("river")) river_crossed = *v;
            if (auto v = bag.get_bool("breach")) barricade_destroyed = *v;
            if (auto v = bag.get_bool("gap")) melee_gap_done = *v;
            if (auto v = bag.get_bool("dodge")) dodge_done = *v;
            if (auto v = bag.get_bool("p_start")) parry_started = *v;
            if (auto v = bag.get_bool("p_done")) parry_completed = *v;
            if (auto v = bag.get_bool("shrine")) shrine_done = *v;
            if (auto v = bag.get_bool("victory")) victory = *v;
        };

        auto run_verify_save_and_bak = [&]() -> bool {
            const uint64_t pre_hash = rt.compute_simulation_state_hash();
            const uint64_t pre_world_h = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            const uint64_t pre_anim_h = rt.animation() ? rt.animation()->compute_state_hash(&rt.world()) : 0ULL;
            const uint64_t pre_ai_h = rt.ai() ? rt.ai()->compute_state_hash(&rt.world()) : 0ULL;
            const uint64_t pre_part_h = rt.particles().compute_state_hash(&rt.world());
            const uint64_t pre_ws_h = rt.world_streamer() ? rt.world_streamer()->compute_state_hash() : 0ULL;
            const uint64_t pre_dest_h = rt.destruction().compute_state_hash(&rt.world());
            const uint64_t pre_env_h = rt.environment_interaction().compute_state_hash();
            const uint64_t pre_tick = rt.clock().fixed_tick();
            const scene::SaveCustomBag bag = pack_custom_bag();

            // Write 2 saves so .bak exists for corrupt-primary fallback test
            auto w1 = rt.save_to_slot(save_slot_path, bag, scene::SaveFormat::Binary, true);
            if (!w1) { std::fprintf(stderr, "save w1 failed: %s\n", w1.error().message.c_str()); return false; }
            auto w2 = rt.save_to_slot(save_slot_path, bag, scene::SaveFormat::Binary, true);
            if (!w2) { std::fprintf(stderr, "save w2 failed: %s\n", w2.error().message.c_str()); return false; }

            // Corrupt primary file intentionally -> verify rejection + automatic .bak fallback!
            const fs::path bak_path(save_slot_path.string() + ".bak");
            {
                std::ofstream corrupt(save_slot_path, std::ios::binary | std::ios::trunc);
                const char junk[] = "CORRUPT_DET2_HEADER";
                corrupt.write(junk, sizeof(junk) - 1u);
            }
            scene::SaveCustomBag out_bag{};
            auto bad_direct = rt.load_from_slot(save_slot_path, &out_bag);
            if (bad_direct.has_value()) { std::fprintf(stderr, "corrupt save was not rejected\n"); return false; }

            auto fb = rt.load_from_slot_with_fallback(save_slot_path, &out_bag);
            if (!fb || !fb->used_backup) {
                std::fprintf(stderr, "fallback load failed: %s\n", fb ? "used_backup=false" : fb.error().message.c_str());
                return false;
            }
            bak_fallback_ok = true;
            unpack_custom_bag(out_bag);

            // Re-sync entity handles by Name after transactional restore
            resolve_scene_handles();

            const uint64_t post_hash = rt.compute_simulation_state_hash();
            if (is_replaying) {
                (void)player.seek_for_resumed_session(pre_tick, post_hash);
            }
            if (rt.clock().fixed_tick() != pre_tick || post_hash != pre_hash) {
                const uint64_t post_world_h = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
                const uint64_t post_anim_h = rt.animation() ? rt.animation()->compute_state_hash(&rt.world()) : 0ULL;
                const uint64_t post_ai_h = rt.ai() ? rt.ai()->compute_state_hash(&rt.world()) : 0ULL;
                const uint64_t post_part_h = rt.particles().compute_state_hash(&rt.world());
                const uint64_t post_ws_h = rt.world_streamer() ? rt.world_streamer()->compute_state_hash() : 0ULL;
                const uint64_t post_dest_h = rt.destruction().compute_state_hash(&rt.world());
                const uint64_t post_env_h = rt.environment_interaction().compute_state_hash();
                std::fprintf(stderr,
                    "Save/reload hash mismatch: tick %llu->%llu total=0x%llx->0x%llx "
                    "w=%d anim=%d ai=%d part=%d ws=%d dest=%d env=%d\n",
                    static_cast<unsigned long long>(pre_tick),
                    static_cast<unsigned long long>(rt.clock().fixed_tick()),
                    static_cast<unsigned long long>(pre_hash),
                    static_cast<unsigned long long>(post_hash),
                    (pre_world_h == post_world_h) ? 1 : 0,
                    (pre_anim_h == post_anim_h) ? 1 : 0,
                    (pre_ai_h == post_ai_h) ? 1 : 0,
                    (pre_part_h == post_part_h) ? 1 : 0,
                    (pre_ws_h == post_ws_h) ? 1 : 0,
                    (pre_dest_h == post_dest_h) ? 1 : 0,
                    (pre_env_h == post_env_h) ? 1 : 0);
                return false;
            }
            return true;
        };

        // Per-Tick Deterministic Action RPG Vertical Slice Logic (100% fixed-step -> bit-exact 30/60/120 FPS!)
        // Waypoints spanning 4x4 km (> 2.2 km traversal across all 5 biomes & 2 towns!)
        const std::array<WorldCoord3, 6> route_wps{
            rw_center_w,                                    // Riverwatch (-680, -420)
            WorldCoord3(-420.0, sample_ground_y(-420.0, -250.0), -250.0), // TemperateForest edge
            river_cross_w,                                  // AetherRiver crossing (-120, -80)
            WorldCoord3(320.0, sample_ground_y(320.0, 160.0), 160.0),     // CoastalWetland / Valley
            mo_center_w + WorldCoord3(-24.0, 0.0, -16.0),   // MesaOutpost Gate (+696, +464)
            mo_center_w + WorldCoord3(4.0, 0.0, 2.0)        // MesaOutpost Shrine Plaza (+724, +482)
        };

        // Input scheduling hook (Rank 2: per-tick deterministic actions, skipped on replay playback)
        auto on_before_tick = [&](runtime::EngineRuntime& er, uint64_t tick, float /*fdt*/) {
            const uint64_t ctick = (tick > cycle_tick_offset) ? (tick - cycle_tick_offset) : tick;
            const bool fault_now = (opts.debug_fault_tick != 0ULL && tick == opts.debug_fault_tick);
            er.input().inject_action(platform::ActionId::Jump, !fault_now && (ctick == 15ULL));
            er.input().inject_action(platform::ActionId::Fire, !fault_now && (ctick == 165ULL || ctick == 202ULL || ctick == 210ULL));
            er.input().inject_action(platform::ActionId::Boost, !fault_now && (ctick == 218ULL || ctick == 234ULL));
            er.input().inject_action(platform::ActionId::Custom0, !fault_now && (ctick == 242ULL));
            er.input().inject_action(platform::ActionId::Custom1, !fault_now && (ctick == 268ULL));
        };

        // Shared by the scripted run and the player-controlled mode
        auto strike_barricade = [&](runtime::EngineRuntime& er, const Vec3& hero_local) {
            if (barricade_ent.is_valid() && er.world().is_alive(barricade_ent)) {
                const auto* btf = er.world().get<ecs::TransformComponent>(barricade_ent);
                const Vec3 hit_pos = btf ? (Vec3(btf->position) - Vec3(0.0f, kBarricadeHalf.y - 0.5f, 0.0f)) : hero_local;
                if (auto dres = er.apply_destruction_impact(
                        barricade_ent, hit_pos, 2.2f, 190.0f, 18.0f); dres) {
                    barricade_chunks_fractured += dres->chunks_fractured_direct;
                    barricade_chunks_collapsed += dres->chunks_collapsed_unsupported;
                    debris_spawned_total += dres->debris_spawned;
                    barricade_destroyed = dres->navmesh_breached_now || (dres->chunks_fractured_direct >= 3u);
                    barricade_breached = barricade_breached || barricade_destroyed;
                }
                (void)er.environment_interaction().stamp_foliage_bend(
                    hit_pos.to_float3(), Float3{0.0f, 0.0f, 1.0f}, 6.0f, 1.0f, 1.6f);
                ++foliage_bends_stamped;
                (void)er.environment_interaction().emit_surface_ripple(
                    hit_pos.to_float3(), 10.0f, 3.8f, 1.0f, 0.25f, 0.9f);
                ++water_ripples_emitted;

                const Vec3 mo_local = world_to_local(mo_center_w, er.world_origin());
                const Vec3 p_before = mo_local + Vec3(-18.0f, 0.0f, -20.0f);
                const Vec3 p_after = mo_local + Vec3(-18.0f, 0.0f, -4.0f);
                const auto path_post = nav::NavPathfinder::find_path(navmesh, p_before, p_after);
                nav_post_breach_open = path_post.has_value() && path_post->complete && (path_post->total_length < 22.0f);

                if (auto* vg = er.particles().find_vfx_graph(vfx_ent)) {
                    (void)vg->trigger_burst("breach_smoke", 16u, hit_pos);
                    (void)vg->trigger_burst("aether_shards", 18u, hit_pos);
                    (void)vg->trigger_burst("impact_sparks", 24u, hit_pos);
                }
            }
        };

        // Moves the world origin when the hero is too far away from it. Returns the hero's new local position.
        auto keep_origin_near = [&](runtime::EngineRuntime& er) -> Vec3 {
            Vec3 hero_local = world_to_local(hero_world_pos, er.world_origin());
            WorldOriginRebaseEvent rev{};
            if (auto rres = er.maybe_rebase_world_origin(hero_local, &rev); rres && *rres) {
                lwc_rebase_count = er.world_origin().rebase_count;
                hero_local = world_to_local(hero_world_pos, er.world_origin());
                if (er.is_gameplay_debugger_enabled()) {
                    (void)er.record_gameplay_event(
                        runtime::GameplayEventCategory::Custom,
                        hero_ent,
                        "lwc:origin_rebased",
                        "Rebased floating origin sector (" + std::to_string(rev.new_sector.x) + "," +
                            std::to_string(rev.new_sector.z) + ")",
                        static_cast<float>(lwc_rebase_count),
                        ecs::Entity::null(),
                        hero_local);
                }
            }
            return hero_local;
        };

        auto step_town_crowd = [&](runtime::EngineRuntime& er, float fixed_dt) {
            // Step CrowdManager for MesaOutpost agents & sync NPC transforms
            crowd.update(fixed_dt);
            combat_sys_state.active_enemies = 0u;
            for (const NpcActor& a : npcs) {
                if (!a.alive) continue;
                if (a.role_id == 3u) ++combat_sys_state.active_enemies;
                if (a.crowd_handle != nav::kInvalidCrowdAgent) {
                    if (const auto* ca = crowd.get_agent(a.crowd_handle)) {
                        if (auto* ntf = er.world().get<ecs::TransformComponent>(a.entity)) {
                            ntf->position = (ca->position + Vec3(0.0f, 0.9f, 0.0f)).to_float3();
                        }
                    }
                }
            }
        };

        auto on_fixed_step = [&](runtime::EngineRuntime& er, float fixed_dt) {
            const uint64_t tick = er.clock().fixed_tick(); // 1-based current executing tick (already incremented by clock!)
            const uint64_t ctick = (tick > cycle_tick_offset) ? (tick - cycle_tick_offset) : tick;
            const auto& ib = er.input_buffer();

            // 1. Traverse 4x4 km multi-biome route deterministically across ticks 1..265
            const WorldCoord3 prev_hero_w = hero_world_pos;
            if (ctick <= 155ULL) {
                // Smoothly traverse waypoints 0 -> 4 (Riverwatch -> Forest -> AetherRiver -> Wetland -> MesaOutpost Gate)
                const double u = std::clamp(static_cast<double>(ctick) / 155.0, 0.0, 1.0);
                const double seg_f = u * 4.0;
                const size_t seg = std::min<size_t>(3u, static_cast<size_t>(std::floor(seg_f)));
                const double t = seg_f - static_cast<double>(seg);
                const WorldCoord3& a = route_wps[seg];
                const WorldCoord3& b = route_wps[seg + 1u];
                hero_world_pos.x = a.x + (b.x - a.x) * t;
                hero_world_pos.z = a.z + (b.z - a.z) * t;
                hero_world_pos.y = sample_ground_y(hero_world_pos.x, hero_world_pos.z);
            } else if (ctick >= 172ULL && ctick <= 265ULL && barricade_destroyed) {
                // Advance through breached MesaOutpost gate into combat plaza and toward Shrine
                const double u = std::clamp(static_cast<double>(ctick - 172ULL) / 93.0, 0.0, 1.0);
                const WorldCoord3& a = route_wps[4];
                const WorldCoord3& b = route_wps[5];
                hero_world_pos.x = a.x + (b.x - a.x) * u;
                hero_world_pos.z = a.z + (b.z - a.z) * u;
                hero_world_pos.y = sample_ground_y(hero_world_pos.x, hero_world_pos.z);
            }

            const double step_dist = hero_world_pos.distance(prev_hero_w);
            hero_distance_traveled_m += step_dist;

            // Sample biome at hero position (and record alpine peak vista check)
            const world::BiomeType cur_biome = pcg_env.biome_at_world(
                static_cast<float>(hero_world_pos.x), static_cast<float>(hero_world_pos.z));
            visited_biomes_mask |= (1u << static_cast<uint32_t>(cur_biome));
            if (ctick == 90ULL) {
                // Scout alpine overlook coordinates into biome telemetry
                const world::BiomeType peak_b = pcg_env.biome_at_world(
                    static_cast<float>(alpine_overlook_w.x), static_cast<float>(alpine_overlook_w.z));
                visited_biomes_mask |= (1u << static_cast<uint32_t>(peak_b));
            }
            biome_sys_state.biomes_mask = visited_biomes_mask;

            // 2. Rank 16: Automatic Atomic Floating-Origin Rebase when Hero moves >= 512 m from origin!
            Vec3 hero_local = keep_origin_near(er);

            if (step_dist > 1e-4) {
                hero_rot = look_rotation_xz(world_to_local(prev_hero_w, er.world_origin()), hero_local);
            }

            // 3. Rank 14: Ledge Vault at Riverwatch Wall (ctick == 15, ActionId::Jump)
            if (ctick == 15ULL && ib.is_pressed(platform::ActionId::Jump) && !ledge_vault_done) {
                animation::LedgeVaultRequest vreq{};
                vreq.character_pos = hero_local;
                vreq.character_rot = hero_rot;
                vreq.ledge_anchor_pos = hero_local + Vec3(1.6f, 1.15f, 1.0f);
                vreq.ledge_outward_normal = Vec3(-0.8f, 0.0f, -0.6f).normalized();
                vreq.hand_ik_node_name = "RightHandIK";
                active_warp_plan = animation::ContextualInteractionSolver::prepare_ledge_vault(vreq, &er.physics());
                if (active_warp_plan.valid && er.animation()) {
                    auto* warper = er.animation()->get_motion_warper(hero_ent);
                    auto* rig = er.animation()->get_control_rig(hero_ent);
                    (void)animation::ContextualInteractionSolver::apply_plan(active_warp_plan, warper, rig);
                    if (warper) {
                        animation::MotionWarpStepInput wi{};
                        wi.prev_time_sec = 0.06f;
                        wi.curr_time_sec = 0.34f;
                        wi.character_world_pos = hero_local;
                        wi.character_world_rot = hero_rot;
                        wi.clip_step_local.delta_pos = Vec3(0.0f, 0.8f, 1.2f);
                        wi.clip_remaining_local.delta_pos = Vec3(0.0f, 0.8f, 1.2f);
                        wi.world = &er.world();
                        wi.physics = &er.physics();
                        const auto wr = warper->step(wi);
                        ledge_vault_done = (wr.status == animation::WarpEvaluationStatus::Active ||
                                            wr.status == animation::WarpEvaluationStatus::Completed);
                        warp_ledge_vault_ok = warp_ledge_vault_ok || ledge_vault_done;
                    }
                }
                if (er.is_gameplay_debugger_enabled()) {
                    (void)er.record_gameplay_event(
                        runtime::GameplayEventCategory::MotionWarp, hero_ent,
                        "warp:ledge_vault", "Riverwatch stone wall vault", 1.0f, ecs::Entity::null(), hero_local);
                }
            }

            // 4. Rank 17: AetherRiver Crossing -> Foliage Bending + Water Ripples + Displaced Water Mesh (ctick == 32 & 78)
            if ((ctick == 32ULL || ctick == 78ULL) && !river_crossed) {
                const Vec3 bend_pos = hero_local;
                if (auto b = er.environment_interaction().stamp_foliage_bend(
                        bend_pos.to_float3(), Float3{0.8f, 0.0f, 0.6f}, 3.5f, 0.95f, 1.8f); b) {
                    ++foliage_bends_stamped;
                }
                const Vec3 rloc = world_to_local(river_cross_w, er.world_origin());
                er.environment_interaction().set_water_surface_y(rloc.y);
                if (auto r = er.environment_interaction().emit_surface_ripple(
                        rloc.to_float3(), 14.0f, 3.6f, 1.2f, 0.22f, 0.85f); r) {
                    ++water_ripples_emitted;
                }
                if (ctick == 78ULL) {
                    river_crossed = true;
                    if (auto wm = er.environment_interaction().build_water_ripple_mesh(
                            rloc.to_float3(), Float2{12.0f, 12.0f}, 12u, 12u); wm) {
                        water_mesh_verts = static_cast<uint32_t>(wm->vertices.size());
                        const uint64_t wmid = er.assets().register_mesh("proc://aether_river_mesh", std::move(*wm));
                        if (water_ent.is_valid() && er.world().is_alive(water_ent)) {
                            if (auto* mr = er.world().get<ecs::MeshRendererComponent>(water_ent)) {
                                mr->mesh_asset_id = wmid;
                            } else {
                                er.world().add_component<ecs::MeshRendererComponent>(water_ent, ecs::MeshRendererComponent{
                                    .mesh_asset_id = wmid, .visible = true
                                });
                            }
                        }
                    }
                }
            }

            // 5. Rank 17: MesaOutpost Barricade Voronoi Breach + NavMesh Breach + Rank 18 VFX (ctick == 165, ActionId::Fire)
            if (ctick == 160ULL && !barricade_destroyed) {
                const Vec3 mo_local = world_to_local(mo_center_w, er.world_origin());
                const Vec3 p_before = mo_local + Vec3(-18.0f, 0.0f, -20.0f);
                const Vec3 p_after = mo_local + Vec3(-18.0f, 0.0f, -4.0f);
                const auto path_pre = nav::NavPathfinder::find_path(navmesh, p_before, p_after);
                nav_pre_breach_blocked = (!path_pre.has_value()) || (!path_pre->complete) || (path_pre->total_length > 22.0f);
            }
            if (ctick == 165ULL && !barricade_destroyed) {
                if (ib.is_pressed(platform::ActionId::Fire)) {
                    strike_barricade(er, hero_local);
                    if (er.is_gameplay_debugger_enabled()) {
                        (void)er.record_gameplay_event(
                            runtime::GameplayEventCategory::Destruction, barricade_ent,
                            "destruction:barricade_breached", "MesaOutpost barricade fractured & NavMesh breached",
                            static_cast<float>(barricade_chunks_fractured), hero_ent, hero_local);
                    }
                } else if (er.is_gameplay_debugger_enabled()) {
                    (void)er.record_gameplay_event(
                        runtime::GameplayEventCategory::Input, hero_ent,
                        "input:missed_breach_slam", "Breach slam action absent at barricade gate",
                        0.0f, barricade_ent, hero_local);
                }
            }

            // 6. Third-Person Action Combat: Light/Heavy Combo, Rank 14 Melee Gap-Closer, Dodge, Parry-Riposte Finisher!
            if (barricade_destroyed) {
                if ((ctick == 202ULL || ctick == 210ULL) && ib.is_pressed(platform::ActionId::Fire)) {
                    ++light_hits;
                    combo_light_hits = std::max(combo_light_hits, light_hits);
                    if (auto* vg = er.particles().find_vfx_graph(vfx_ent)) {
                        (void)vg->trigger_burst("curl_embers", 12u, hero_local + Vec3(0.0f, 1.2f, 0.8f));
                    }
                }
                if (ctick == 218ULL && ib.is_pressed(platform::ActionId::Boost)) {
                    ++heavy_hits;
                    combo_heavy_hits = std::max(combo_heavy_hits, heavy_hits);
                    if (auto* vg = er.particles().find_vfx_graph(vfx_ent)) {
                        (void)vg->trigger_burst("impact_sparks", 20u, hero_local + Vec3(0.0f, 1.2f, 1.0f));
                    }
                }
                // Rank 14: Dynamic Melee Gap-Closer tracking RaiderCaptain (ctick == 222)
                if (ctick == 222ULL && !melee_gap_done) {
                    const Vec3 cap_loc = world_to_local(captain_world_pos, er.world_origin());
                    animation::MeleeGapCloserRequest greq{};
                    greq.attacker_pos = hero_local;
                    greq.attacker_rot = hero_rot;
                    greq.target_entity = captain_ent;
                    greq.fallback_target_pos = cap_loc;
                    greq.fallback_target_rot = captain_rot;
                    greq.strike_distance = 1.35f;
                    greq.max_warp_distance = 18.0f;
                    const auto gplan = animation::ContextualInteractionSolver::prepare_melee_gap_closer(
                        greq, &er.world(), &er.physics());
                    if (gplan.valid && er.animation()) {
                        auto* warper = er.animation()->get_motion_warper(hero_ent);
                        (void)animation::ContextualInteractionSolver::apply_plan(gplan, warper, nullptr);
                        if (warper) {
                            animation::MotionWarpStepInput wi{};
                            wi.prev_time_sec = 0.37f;
                            wi.curr_time_sec = 0.64f;
                            wi.character_world_pos = hero_local;
                            wi.character_world_rot = hero_rot;
                            wi.clip_step_local.delta_pos = Vec3(0.0f, 0.0f, 2.0f);
                            wi.clip_remaining_local.delta_pos = Vec3(0.0f, 0.0f, 2.0f);
                            wi.world = &er.world();
                            wi.physics = &er.physics();
                            const auto wr = warper->step(wi);
                            melee_gap_done = (wr.status == animation::WarpEvaluationStatus::Active ||
                                              wr.status == animation::WarpEvaluationStatus::Completed);
                            warp_melee_gap_ok = warp_melee_gap_ok || melee_gap_done;
                        }
                    }
                }
                // Dodge roll (ctick == 234, ActionId::Boost)
                if (ctick == 234ULL && ib.is_pressed(platform::ActionId::Boost) && !dodge_done) {
                    dodge_done = true;
                    ++dodges_done;
                }
                // Rank 14: Parry-Riposte Synced Paired Finisher (ctick == 242..258, ActionId::Custom0)
                if (ctick == 242ULL && ib.is_pressed(platform::ActionId::Custom0) && !parry_started) {
                    const Vec3 cap_loc = world_to_local(captain_world_pos, er.world_origin());
                    animation::PairedSyncDesc pdesc{};
                    pdesc.interaction_name = "ParryRiposteFinisher";
                    pdesc.initiator = hero_ent;
                    pdesc.responder = captain_ent;
                    pdesc.align_start_sec = 0.0f;
                    pdesc.align_end_sec = 0.16f;
                    pdesc.total_duration_sec = 0.25f;
                    pdesc.max_warp_distance = 16.0f;
                    pdesc.check_collision = false;
                    parry_started = paired_sync.begin(
                        pdesc, hero_local, hero_rot, cap_loc, captain_rot, &er.physics(), &er.world());
                }
                if (parry_started && !parry_completed && paired_sync.is_active()) {
                    const Vec3 cap_loc = world_to_local(captain_world_pos, er.world_origin());
                    const auto psr = paired_sync.step(
                        fixed_dt, hero_local, hero_rot, cap_loc, captain_rot,
                        animation::RootMotionDelta::identity(), animation::RootMotionDelta::identity(),
                        animation::RootMotionDelta::identity(), animation::RootMotionDelta::identity(),
                        &er.world());
                    hero_world_pos += WorldCoord3(psr.initiator_step.world_delta_pos);
                    captain_world_pos += WorldCoord3(psr.responder_step.world_delta_pos);
                    hero_local = world_to_local(hero_world_pos, er.world_origin());
                    if (psr.aligned || psr.completed) {
                        paired_finisher_err_m = std::min(paired_finisher_err_m, psr.relative_pos_error_m);
                    }
                    if (psr.completed) {
                        parry_completed = true;
                        ++parry_ripostes_done;
                        warp_paired_finisher_ok = true;
                        if (er.is_gameplay_debugger_enabled()) {
                            (void)er.record_gameplay_event(
                                runtime::GameplayEventCategory::CombatHit, hero_ent,
                                "combat:parry_riposte_finisher", "Synced paired finisher defeated RaiderCaptain",
                                paired_finisher_err_m, captain_ent, hero_local);
                        }
                    }
                }
                // Rank 14: Shrine Activation World Interactable + Control Rig Hand IK (ctick == 268, ActionId::Custom1)
                if (ctick == 268ULL && ib.is_pressed(platform::ActionId::Custom1) && !shrine_done) {
                    const Vec3 shrine_loc = world_to_local(mo_center_w + WorldCoord3(6.0, 0.0, 4.0), er.world_origin());
                    animation::WorldInteractableRequest ireq{};
                    ireq.character_pos = hero_local;
                    ireq.character_rot = hero_rot;
                    ireq.interactable_pos = shrine_loc;
                    ireq.interactable_rot = Quat::identity();
                    ireq.max_warp_distance = 16.0f;
                    ireq.hand_ik_node_name = "RightHandIK";
                    const auto iplan = animation::ContextualInteractionSolver::prepare_world_interactable(
                        ireq, &er.physics());
                    if (iplan.valid && er.animation()) {
                        auto* warper = er.animation()->get_motion_warper(hero_ent);
                        auto* rig = er.animation()->get_control_rig(hero_ent);
                        (void)animation::ContextualInteractionSolver::apply_plan(iplan, warper, rig);
                        shrine_done = true;
                        shrine_activated = true;
                        warp_shrine_activate_ok = true;
                    }
                    if (auto* vg = er.particles().find_vfx_graph(vfx_ent)) {
                        (void)vg->trigger_burst("curl_embers", 20u, shrine_loc + Vec3(0.0f, 1.5f, 0.0f));
                        (void)vg->trigger_burst("aether_shards", 16u, shrine_loc + Vec3(0.0f, 1.8f, 0.0f));
                    }
                    victory = ledge_vault_done && barricade_destroyed && parry_completed && shrine_done;
                }
            }

            // 7. Update Hero, Companion, Captain, VFX Ribbon Trail, & Camera transforms in floating-origin local space
            if (auto* htf = er.world().get<ecs::TransformComponent>(hero_ent)) {
                htf->position = hero_local.to_float3();
                htf->rotation = hero_rot;
                htf->dirty = true;
            }
            if (auto* ctf = er.world().get<ecs::TransformComponent>(companion_ent)) {
                ctf->position = (hero_local + Vec3(2.2f, 0.0f, -1.6f)).to_float3();
                ctf->rotation = hero_rot;
                ctf->dirty = true;
            }
            if (auto* rtf = er.world().get<ecs::TransformComponent>(captain_ent)) {
                rtf->position = world_to_local(captain_world_pos, er.world_origin()).to_float3();
                rtf->rotation = captain_rot;
                rtf->dirty = true;
            }
            if (auto* vtf = er.world().get<ecs::TransformComponent>(vfx_ent)) {
                // Sweep melee blade arc around Hero so blade_ribbon emits a continuous camera-facing trail!
                const float arc = static_cast<float>(tick) * 0.22f;
                const Vec3 blade_pos = hero_local + Vec3(std::cos(arc) * 1.15f, 1.25f + std::sin(arc * 2.0f) * 0.25f, std::sin(arc) * 1.15f);
                vtf->position = blade_pos.to_float3();
                vtf->dirty = true;
            }
            if (auto* cam_tf = er.world().get<ecs::TransformComponent>(cam_ent)) {
                const Vec3 cam_eye = hero_local + Vec3(-12.0f, 9.5f, -14.0f);
                const Vec3 cam_tgt = hero_local + Vec3(4.0f, 1.8f, 4.0f);
                cam_tf->position = cam_eye.to_float3();
                cam_tf->rotation = camera_look_at_quat(cam_eye, cam_tgt);
                cam_tf->dirty = true;
            }
            ecs::propagate_transforms(er.world());

            // Update Control Rig live Look-At & Floor Contact Lock targets
            if (er.animation()) {
                if (auto* rig = er.animation()->get_control_rig(hero_ent)) {
                    (void)rig->set_node_target("HeadLookAt", Vec3(0.0f, 1.85f, 6.0f));
                    (void)rig->set_node_floor_height("FootFloorLockL", 0.0f);
                }
            }

            step_town_crowd(er, fixed_dt);

            // Periodically update deterministic WorldStreamer (every 15 ticks so 30/60/120 FPS & soak stay fast & exact!)
            if (auto* ws = er.world_streamer()) {
                if (ctick == 1ULL || (ctick % 15ULL) == 0ULL) {
                    ws->set_primary_source(hero_local, 1.0f);
                    (void)ws->update_deterministic(tick);
                }
            }
        };

        // Player-controlled mode: the same world, but the input decides what happens
        frontiers::ObstacleMap obstacles;
        size_t barricade_obstacle = 0u;
        std::unique_ptr<frontiers::PlayerSession> session;
        if (runtime_error_msg.empty() && opts.player) {
            for (const world::SettlementResult& town : pcg_env.settlements) {
                for (const world::SettlementSlot& s : town.slots) {
                    const double x = static_cast<double>(s.position.x);
                    const double z = static_cast<double>(s.position.z);
                    const double top = static_cast<double>(s.position.y + s.size.y * 0.5f);
                    switch (s.kind) {
                        case world::SettlementSlotKind::TownHall:
                        case world::SettlementSlotKind::House:
                        case world::SettlementSlotKind::MarketStall:
                        case world::SettlementSlotKind::Watchtower:
                        case world::SettlementSlotKind::WallSegment:
                            (void)obstacles.add_box(x, z, static_cast<double>(s.size.x) * 0.5,
                                                    static_cast<double>(s.size.z) * 0.5,
                                                    static_cast<double>(s.yaw_rad), top);
                            break;
                        case world::SettlementSlotKind::Lantern:
                        case world::SettlementSlotKind::PlazaCenter:
                            (void)obstacles.add_cylinder(x, z, static_cast<double>(s.size.x) * 0.5, top);
                            break;
                        case world::SettlementSlotKind::NpcSpawn: break;
                    }
                }
            }
            for (const world::PcgScatterInstance& s : pcg_env.scatter_instances) {
                double radius = 0.0; // at the height of a person, for an instance of scale 1
                double height = 0.0;
                switch (s.category) {
                    case world::ScatterCategory::Tree: radius = 0.22; height = 4.2; break;
                    case world::ScatterCategory::Boulder: radius = 0.45; height = 0.5; break;
                    case world::ScatterCategory::CliffProp: radius = 0.85; height = 4.4; break;
                    case world::ScatterCategory::Ruin: radius = 0.6; height = 0.5; break;
                    case world::ScatterCategory::RoadsideLantern: radius = 0.5; height = 0.5; break;
                    case world::ScatterCategory::GrassCluster: continue;
                }
                const double scale = static_cast<double>(s.scale);
                (void)obstacles.add_cylinder(static_cast<double>(s.position.x), static_cast<double>(s.position.z),
                                             radius * scale, static_cast<double>(s.position.y) + height * scale);
            }
            const WorldCoord3 barricade_w = mo_center_w + WorldCoord3(-18.0, 0.0, -12.0);
            const WorldCoord3 shrine_w = mo_center_w + WorldCoord3(6.0, 0.0, 4.0);
            barricade_obstacle =
                obstacles.add_box(barricade_w.x, barricade_w.z, static_cast<double>(kBarricadeHalf.x),
                                  static_cast<double>(kBarricadeHalf.z), 0.0,
                                  barricade_w.y + static_cast<double>(kBarricadeHalf.y) * 2.0);
            (void)obstacles.add_cylinder(shrine_w.x, shrine_w.z, 0.7, shrine_w.y + 2.8);

            frontiers::PlayerWorld pw{};
            pw.ground_y = sample_ground_y;
            pw.river = river_cross_w;
            pw.gate = barricade_w;
            pw.shrine = shrine_w;
            pw.slide = [&](const WorldCoord3& from, const WorldCoord3& to) {
                const double edge = static_cast<double>(world_size_m) * 0.5 - 20.0;
                const WorldCoord3 inside(std::clamp(to.x, -edge, edge), to.y, std::clamp(to.z, -edge, edge));
                return obstacles.slide(from, inside, 0.4);
            };
            pw.clear = [&](const WorldCoord3& a, const WorldCoord3& b) {
                return obstacles.free_fraction(a, b, 0.0) >= 1.0;
            };
            pw.strike_gate = [&]() {
                strike_barricade(rt, world_to_local(hero_world_pos, rt.world_origin()));
                return barricade_destroyed;
            };
            // At the edge of the market square, on the side of the river
            const float yaw = frontiers::yaw_towards(rw_center_w, river_cross_w);
            const WorldCoord3 start(rw_center_w.x + static_cast<double>(std::sin(yaw)) * 14.0, rw_center_w.y,
                                    rw_center_w.z + static_cast<double>(std::cos(yaw)) * 14.0);
            frontiers::PlayerMode rules_state(std::move(pw), start, yaw);
            rules_state.add_enemy(captain_world_pos, true);

            frontiers::PlayerSession::Config pcfg{};
            pcfg.save_path = save_slot_path;
            for (const NpcActor& a : npcs) {
                if (a.role_id != 3u) continue;
                rules_state.add_enemy(a.home_world, false);
                pcfg.raiders.push_back(a.name);
            }
            pcfg.camera_reach = [&](const WorldCoord3& target, const WorldCoord3& eye) {
                return obstacles.free_fraction(target, eye, 0.25);
            };
            pcfg.pack = pack_custom_bag;
            pcfg.unpack = [&](const scene::SaveCustomBag& bag) {
                unpack_custom_bag(bag);
                resolve_scene_handles();
            };
            pcfg.bot = opts.player_bot && !is_replaying;
            pcfg.replay = is_replaying || !opts.replay_out_path.empty();
            pcfg.test_menu = pcfg.bot && !pcfg.replay; // the test loads a saved game
            hero_world_pos = rules_state.position();
            session = std::make_unique<frontiers::PlayerSession>(rt, std::move(rules_state), std::move(pcfg));
        }

        auto on_player_step = [&](runtime::EngineRuntime& er, float fixed_dt) {
            const uint64_t tick = er.clock().fixed_tick();
            const frontiers::PlayerMode& g = session->mode();
            obstacles.set_solid(barricade_obstacle, !g.gate_open());
            session->tick(fixed_dt);

            hero_distance_traveled_m += frontiers::distance_xz(hero_world_pos, g.position());
            hero_world_pos = g.position();
            captain_world_pos = g.enemies().front().pos;
            visited_biomes_mask |= 1u << static_cast<uint32_t>(pcg_env.biome_at_world(
                static_cast<float>(hero_world_pos.x), static_cast<float>(hero_world_pos.z)));
            biome_sys_state.biomes_mask = visited_biomes_mask;
            river_crossed = g.river_crossed();
            shrine_done = shrine_activated = victory = g.victory();
            const Vec3 hero_local = keep_origin_near(er);

            for (const frontiers::PlayerEvent e : g.events()) {
                const char* name = nullptr;
                switch (e) {
                    case frontiers::PlayerEvent::LightHit: combo_light_hits = ++light_hits; break;
                    case frontiers::PlayerEvent::HeavyHit: combo_heavy_hits = ++heavy_hits; break;
                    case frontiers::PlayerEvent::Dodged: ++dodges_done; break;
                    case frontiers::PlayerEvent::Riposte: ++parry_ripostes_done; break;
                    case frontiers::PlayerEvent::RiverCrossed: name = "player:river_crossed"; break;
                    case frontiers::PlayerEvent::GateBreached: name = "player:barricade_breached"; break;
                    case frontiers::PlayerEvent::CaptainDefeated: name = "player:captain_defeated"; break;
                    case frontiers::PlayerEvent::ShrineActivated: name = "player:shrine_activated"; break;
                    case frontiers::PlayerEvent::Died: name = "player:died"; break;
                    default: break;
                }
                if (name != nullptr && er.is_gameplay_debugger_enabled()) {
                    (void)er.record_gameplay_event(runtime::GameplayEventCategory::Custom, hero_ent, name, "", 0.0f,
                                                   ecs::Entity::null(), hero_local);
                }
            }

            session->show(fixed_dt);
            ecs::propagate_transforms(er.world());
            step_town_crowd(er, fixed_dt);
            if (auto* ws = er.world_streamer(); ws != nullptr && (tick == 1ULL || tick % 15ULL == 0ULL)) {
                ws->set_primary_source(hero_local, 1.0f);
                (void)ws->update_deterministic(tick);
            }
        };

        // Install hooks on EngineRuntime
        if (runtime_error_msg.empty()) {
            runtime::RuntimeHooks hooks{};
            if (session) {
                hooks.on_frame_input = [&](runtime::EngineRuntime&, float raw_dt) { session->on_frame_input(raw_dt); };
                hooks.on_fixed_update = on_player_step;
            } else {
                hooks.on_before_fixed_tick = on_before_tick;
                hooks.on_fixed_update = on_fixed_step;
            }
            rt.set_hooks(std::move(hooks));
        }

        // 4. Execute Headless / Vertical-Slice / 4-Hour Soak / Windowed Main Loop
        if (runtime_error_msg.empty()) {
            const float frame_dt = 1.0f / static_cast<float>(opts.fps);
            const uint64_t single_cycle_ticks = is_replaying
                ? player.data().header.tick_count
                : (opts.sim_ticks_specified ? static_cast<uint64_t>(opts.sim_ticks)
                                            : static_cast<uint64_t>(kDefaultSimTicks));

            uint64_t total_target_ticks = single_cycle_ticks;
            if (opts.soak_hours > 0.0) {
                total_target_ticks = static_cast<uint64_t>(
                    std::ceil(opts.soak_hours * runtime::kGameplaySoakTicksPerHour60Hz));
            } else if (opts.vertical_slice_10min) {
                total_target_ticks = kVerticalSlice10MinTicks;
            } else if (opts.soak_cycles > 0u) {
                total_target_ticks = static_cast<uint64_t>(opts.soak_cycles) * single_cycle_ticks;
            }
            expected_target_ticks = total_target_ticks;

            if (session && opts.headless) {
                // The test player plays until it wins, or a recorded game is played back. Most frames can be left
                // undrawn: the input, the simulation and the menu work the same way without them.
                const uint64_t tick_limit = is_replaying ? single_cycle_ticks
                                            : opts.sim_ticks_specified ? static_cast<uint64_t>(opts.sim_ticks)
                                                                       : kPlayerBotTickLimit;
                const uint32_t draw_every = std::max(1u, opts.render_interval);
                runtime::SimulationStepCallbacks scbs{};
                scbs.plugin_host_ptr = &rt;
                scbs.on_fixed_update = [&](float fdt) { on_player_step(rt, fdt); };
                uint64_t won_at = 0ULL;
                const uint64_t frame_limit = tick_limit * (1ULL + static_cast<uint64_t>(opts.fps) / 60ULL) + 256ULL;
                for (uint64_t frame = 0ULL; frame < frame_limit && rt.clock().fixed_tick() < tick_limit; ++frame) {
                    Status st{};
                    if (frame % draw_every == 0ULL) {
                        auto drawn = rt.step_frame(frame_dt);
                        if (!drawn) st = std::unexpected(drawn.error());
                    } else {
                        rt.input().begin_frame();
                        session->on_frame_input(frame_dt);
                        auto stepped = rt.sim_session().step_frame_simulation(frame_dt, scbs);
                        if (!stepped) st = std::unexpected(stepped.error());
                    }
                    session->after_frame();
                    if (!st) runtime_error_msg = "Player frame " + std::to_string(frame) + " failed: " + st.error().message;
                    else if (!session->error().empty()) runtime_error_msg = session->error();
                    if (!runtime_error_msg.empty()) break;
                    if (victory && won_at == 0ULL) won_at = rt.clock().fixed_tick();
                    // One more second, so that the last picture shows the end of the game
                    if (!is_replaying && won_at != 0ULL && rt.clock().fixed_tick() >= won_at + 60ULL) break;
                }
                if (runtime_error_msg.empty() && draw_every > 1u) {
                    if (auto last = rt.step_frame(0.0f); !last) {
                        runtime_error_msg = "Final render frame failed: " + last.error().message;
                    }
                }
                expected_target_ticks = is_replaying ? tick_limit : rt.clock().fixed_tick();
            } else if (opts.headless && !accelerated_slice) {
                // Standard full-frame mode (--sim-ticks N, --fps 30/60/120, --check-budget, 1440p perf, replay, debug-trace!)
                rt.set_target_tick(total_target_ticks);
                const uint64_t frames_per_tick = std::max<uint64_t>(
                    2ULL, static_cast<uint64_t>(std::ceil(static_cast<double>(opts.fps) * rt.clock().fixed_dt())) + 1ULL);
                const uint32_t max_frame_cap = static_cast<uint32_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(UINT32_MAX), total_target_ticks * frames_per_tick + 64ULL));
                const uint32_t warmup_frames = (total_target_ticks >= 120ULL) ? 20u : 4u;

                perf_frame_times_ms.reserve(std::min<uint32_t>(max_frame_cap, 2048u));
                perf_gpu_times_ms.reserve(std::min<uint32_t>(max_frame_cap, 2048u));

                const uint32_t render_every = (opts.render_interval > 1u) ? opts.render_interval : 1u;
                runtime::SimulationStepCallbacks headless_scbs{};
                headless_scbs.plugin_host_ptr = &rt;
                headless_scbs.on_before_fixed_tick = [&](uint64_t tick, float fdt) {
                    on_before_tick(rt, tick, fdt);
                };
                headless_scbs.on_fixed_update = [&](float fdt) {
                    on_fixed_step(rt, fdt);
                };

                bool save_verified_done = false;
                uint32_t frames_run = 0u;
                while (!rt.target_tick_reached() && frames_run < max_frame_cap) {
                    const uint64_t rendered_before = rt.rendered_frame_count();
                    const auto f_t0 = std::chrono::steady_clock::now();
                    const bool render_this_frame = (render_every <= 1u) || ((frames_run % render_every) == 0u);
                    if (render_this_frame) {
                        if (auto st = rt.step_frame(frame_dt); !st) {
                            runtime_error_msg = "Frame " + std::to_string(frames_run) + " failed: " + st.error().message;
                            if (is_replaying) replay_ok = false;
                            break;
                        }
                    } else {
                        if (auto st = rt.sim_session().step_frame_simulation(frame_dt, headless_scbs); !st) {
                            runtime_error_msg = "Frame " + std::to_string(frames_run) + " sim failed: " + st.error().message;
                            if (is_replaying) replay_ok = false;
                            break;
                        }
                    }
                    const auto f_t1 = std::chrono::steady_clock::now();
                    const double f_ms = std::chrono::duration<double, std::milli>(f_t1 - f_t0).count();
                    const bool perf_frame = frames_run >= warmup_frames && rt.rendered_frame_count() > rendered_before;
                    if (perf_frame) {
                        perf_frame_times_ms.push_back(f_ms);
                    }
#if !defined(STRATUM_NO_VULKAN)
                    if (render_this_frame && rt.renderer().is_initialized()) {
                        const auto& lfs = rt.renderer().last_frame_stats();
                        if (perf_frame && lfs.total_gpu_ms > 0.0f) {
                            perf_gpu_times_ms.push_back(static_cast<double>(lfs.total_gpu_ms));
                        }
                    }
#endif
                    perf_max_draw_calls = std::max(perf_max_draw_calls, rt.rendered_draw_calls());
                    ++frames_run;

                    // Mid-run DET2 Save/Reload + Corrupt Rejection + .bak Fallback at exact tick 120!
                    if (opts.verify_save_reload && !save_verified_done && rt.clock().fixed_tick() >= 120ULL) {
                        save_verified_done = true;
                        save_ok = run_verify_save_and_bak();
                        if (!save_ok) {
                            runtime_error_msg = "Mid-run DET2 save/reload verification failed";
                            break;
                        }
                    }
                }
                if (runtime_error_msg.empty() && render_every > 1u) {
                    if (auto st = rt.step_frame(0.0f); !st) {
                        runtime_error_msg = "Final render frame failed: " + st.error().message;
                    }
                }
            } else if (opts.headless && accelerated_slice) {
                // Accelerated 10-minute (36,000 ticks) or 4.0-hour (864,000 ticks) Continuous Stability Soak!
                const uint32_t render_every = (opts.render_interval > 0u)
                    ? opts.render_interval
                    : (total_target_ticks >= 200000ULL ? 3600u : 300u);
                const uint64_t sample_every = std::max<uint64_t>(
                    300ULL, total_target_ticks / 24ULL);
                const uint64_t save_every = std::max<uint64_t>(
                    1800ULL, total_target_ticks / 12ULL);

                // Prepare SimulationStepCallbacks mirroring EngineRuntime hooks
                runtime::SimulationStepCallbacks scbs{};
                scbs.plugin_host_ptr = &rt;
                scbs.on_before_fixed_tick = [&](uint64_t tick, float fdt) {
                    on_before_tick(rt, tick, fdt);
                };
                scbs.on_fixed_update = [&](float fdt) {
                    on_fixed_step(rt, fdt);
                };

                // Budget timings come from one continuously rendered window. The sparse renders below are
                // unusable for that: the GPU drops its clocks between them, so identical frames read
                // several times slower.
                constexpr uint64_t kPerfWindowWarmupTicks = 60ULL;
                constexpr uint64_t kPerfWindowEndTick = kPerfWindowWarmupTicks + 120ULL;
                std::vector<double> window_tick_ms;
                window_tick_ms.reserve(4096u);

                // Bound loop explicitly (host safety invariant!)
                const uint64_t hard_cap = std::min<uint64_t>(total_target_ticks, 2000000ULL);
                for (uint64_t t = 0ULL; t < hard_cap; ++t) {
                    const uint64_t cur_tick = rt.clock().fixed_tick();
                    const uint64_t ctick = cur_tick - cycle_tick_offset;

                    // Seamless continuous encounter loop reset every 300 ticks (re-arms traversal, barricade, combat & shrine!)
                    if (ctick >= kDefaultSimTicks) {
                        ++soak_cycles_completed;
                        cycle_tick_offset = static_cast<uint32_t>(cur_tick);
                        hero_world_pos = rw_center_w;
                        captain_world_pos = mo_center_w + WorldCoord3(-12.0, 0.0, -8.0);
                        ledge_vault_done = false;
                        river_crossed = false;
                        barricade_destroyed = false;
                        melee_gap_done = false;
                        dodge_done = false;
                        parry_started = false;
                        parry_completed = false;
                        shrine_done = false;
                        paired_sync.reset();
                        // Re-arm barricade & NavObstacle every 12 cycles (keeps destruction + NavMesh churn active without excessive churn!)
                        if ((soak_cycles_completed % 12u) == 0u) {
                            (void)arm_barricade_and_nav(false);
                        } else {
                            barricade_destroyed = true;
                        }
                    }

                    const auto t0 = std::chrono::steady_clock::now();
                    const bool in_perf_window = opts.check_budget && t < kPerfWindowEndTick;
                    const bool do_render = in_perf_window ||
                        ((render_every > 0u) && ((t % render_every) == 0ULL || t + 1ULL == hard_cap));
                    if (do_render) {
                        rt.set_target_tick(cur_tick + 1ULL);
                        if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                            runtime_error_msg = "Soak render tick " + std::to_string(t) + " failed: " + st.error().message;
                            break;
                        }
                        rt.clear_target_tick();
                        ++soak_rendered_frames;
                    } else {
                        if (auto st = rt.sim_session().step_exact_ticks(1u, scbs); !st) {
                            runtime_error_msg = "Soak sim tick " + std::to_string(t) + " failed: " + st.error().message;
                            break;
                        }
                        rt.input().begin_frame();
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    if (in_perf_window && t >= kPerfWindowWarmupTicks) {
                        perf_frame_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
#if !defined(STRATUM_NO_VULKAN)
                        if (rt.renderer().is_initialized()) {
                            const auto& lfs = rt.renderer().last_frame_stats();
                            if (lfs.total_gpu_ms > 0.0f) {
                                perf_gpu_times_ms.push_back(static_cast<double>(lfs.total_gpu_ms));
                            }
                        }
#endif
                        perf_max_draw_calls = std::max(perf_max_draw_calls, rt.rendered_draw_calls());
                    }
                    // Rendering every tick is not steady-state soak load; counting it would inflate the
                    // baseline that later P99 degradation is judged against.
                    if (!in_perf_window && window_tick_ms.size() < 4096u) {
                        window_tick_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }

                    // Periodic DET2 Save + Reload + .bak verification during continuous soak!
                    if (t > 0ULL && (t % save_every) == 0ULL) {
                        if (!run_verify_save_and_bak()) {
                            runtime_error_msg = "Soak DET2 save/reload failed at tick " + std::to_string(t);
                            break;
                        }
                        save_ok = true;
                        ++soak_save_cycles_total;
                    }

                    // Sample steady-state memory, VRAM, slab/descriptor counts, P50/P99 & VVL!
                    if ((t + 1ULL) % sample_every == 0ULL || t + 1ULL == hard_cap) {
                        const platform::ProcessMemoryStats pm = platform::query_process_memory();
                        runtime::SoakSamplePoint sp{};
                        sp.sim_ticks = t + 1ULL;
                        sp.sim_hours = static_cast<double>(t + 1ULL) / runtime::kGameplaySoakTicksPerHour60Hz;
                        sp.tracked_live_bytes = MemoryTracker::total_live_bytes();
                        sp.rss_mib = static_cast<double>(pm.rss_bytes) / (1024.0 * 1024.0);
                        sp.ecs_live_entities = rt.world().alive_count();
                        sp.ecs_slot_capacity = rt.world().slot_capacity();
                        sp.ecs_archetype_count = static_cast<uint32_t>(rt.world().archetype_count());
                        sp.ecs_recycled_count = rt.world().recycled_count();
                        sp.asset_resident_bytes = rt.assets().residency_stats().cpu_used_bytes;
                        sp.p50_tick_ms = calc_percentile(window_tick_ms, 0.50);
                        sp.p99_tick_ms = calc_percentile(window_tick_ms, 0.99);
                        sp.save_reload_cycles = soak_save_cycles_total;
                        if (auto* ws = rt.world_streamer()) {
                            const auto wst = ws->stats();
                            sp.stream_cell_loads = wst.total_cells_committed;
                            sp.stream_cell_unloads = wst.total_cells_unloaded;
                        }
#if !defined(STRATUM_NO_VULKAN)
                        if (rt.renderer().is_initialized()) {
                            render::FrameStats fs_cyc{};
                            (void)rt.flush_and_readback_stats(fs_cyc);
                            const rhi::VramStats vs_cyc = rt.renderer().vram_stats();
                            sp.vram_used_mib = static_cast<double>(vs_cyc.tracked_used_bytes) / (1024.0 * 1024.0);
                            sp.vram_fragmentation_pct = rt.renderer().gpu_fragmentation_pct();
                            sp.gpu_slab_count = rt.renderer().gpu_slab_count();
                            sp.gpu_descriptor_pool_count = rt.renderer().descriptor_pool_count();
                            if (rt.renderer().context().is_initialized()) {
                                sp.vvl_error_count = rt.renderer().context().validation_error_count();
                                sp.vvl_sync_error_count = rt.renderer().context().validation_sync_error_count();
                            }
                        }
#endif
                        soak_samples.push_back(sp);
                        window_tick_ms.clear();
                        if (pm.rss_bytes > 4096ULL * 1024ULL * 1024ULL) {
                            soak_aborted_rss = true;
                            break;
                        }
                    }
                }
                soak_cumulative_ticks = rt.clock().fixed_tick();
                ++soak_cycles_completed;
            } else {
#if !defined(STRATUM_NO_VULKAN)
                // The scripted run advances one tick per frame. A game for a person has to run at the speed of the
                // clock, whatever the refresh rate of the display is.
                auto last_frame = std::chrono::steady_clock::now();
                while (!rt.quit_requested() && !(rt.window().is_initialized() && rt.window().should_close())) {
                    const auto now = std::chrono::steady_clock::now();
                    const float elapsed = std::min(0.1f, std::chrono::duration<float>(now - last_frame).count());
                    last_frame = now;
                    if (auto st = rt.step_frame(session ? elapsed : 1.0f / 60.0f); !st) {
                        runtime_error_msg = "Windowed frame failed: " + st.error().message;
                        break;
                    }
                    if (session) {
                        session->after_frame();
                        if (!session->error().empty()) {
                            runtime_error_msg = session->error();
                            break;
                        }
                    }
                }
#else
                runtime_error_msg = "Windowed mode unavailable in CPU-only SDK build";
#endif
            }

            // Dump optional PNG / PPM framebuffers
            if (runtime_error_msg.empty() && !opts.dump_ppm_path.empty()) {
                if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                    runtime_error_msg = "PPM dump failed: " + st.error().message;
                }
            }
            if (runtime_error_msg.empty() && !opts.dump_png_path.empty()) {
                if (auto st = rt.dump_png(opts.dump_png_path); !st) {
                    runtime_error_msg = "PNG dump failed: " + st.error().message;
                }
            }
        }

        // Finalize Replay Verification / Recording
        if (is_replaying) {
            if (runtime_error_msg.empty()) {
                auto vst = rt.verify_active_replay_complete(false);
                replay_ok = vst.has_value() && player.verify_result().verified;
            } else {
                replay_ok = false;
            }
            rt.set_replay_player(nullptr);
        } else if (!opts.replay_out_path.empty()) {
            recorder.finish();
            rt.set_replay_recorder(nullptr);
            if (runtime_error_msg.empty()) {
                if (auto st = recorder.save(opts.replay_out_path); !st) {
                    runtime_error_msg = "Replay save failed: " + st.error().message;
                }
            }
        }

        if (session) {
            player_objective = frontiers::PlayerMode::text_for(session->mode().objective());
            player_time_s = session->mode().play_time();
            player_deaths = session->mode().deaths();
            player_state_hash = session->mode().state_hash();
            player_menu_ok = session->menu_tested();
        }

        // Collect Final Telemetry Before Clean Teardown
        if (rt.is_initialized()) {
            total_fixed_ticks = rt.clock().fixed_tick();
            final_state_hash = rt.compute_simulation_state_hash();
            lwc_rebase_count = rt.world_origin().rebase_count;
            for (uint32_t b = 0u; b < 5u; ++b) {
                if ((visited_biomes_mask & (1u << b)) != 0u) ++biomes_traversed_count;
            }

            // Finalize Rank 19 Gameplay Debugger trace if enabled
            if (!opts.debug_trace_path.empty() && rt.is_gameplay_debugger_enabled()) {
                if (!victory) {
                    (void)rt.record_gameplay_event(
                        runtime::GameplayEventCategory::AssertionFailure,
                        hero_ent,
                        "defeat:objectives_incomplete",
                        "Aether Frontiers finished without victory (vault=" +
                            std::to_string(ledge_vault_done ? 1 : 0) +
                            ", breach=" + std::to_string(barricade_destroyed ? 1 : 0) +
                            ", parry=" + std::to_string(parry_completed ? 1 : 0) +
                            ", shrine=" + std::to_string(shrine_done ? 1 : 0) + ")",
                        0.0f,
                        ecs::Entity::null(),
                        world_to_local(hero_world_pos, rt.world_origin()));
                }
                rt.gameplay_debugger().set_outcome(victory, victory ? "victory" : "defeat");
                const runtime::GameplayTrace dbg_trace = rt.export_gameplay_trace();
                if (auto tst = runtime::save_gameplay_trace_atomic(opts.debug_trace_path, dbg_trace); !tst) {
                    runtime_error_msg = "Gameplay debug trace save failed: " + tst.error().message;
                }
            }

            if (auto* ws = rt.world_streamer()) {
                streamed_cells_committed = ws->stats().total_cells_committed;
            }

            if (const auto* vg = rt.particles().find_vfx_graph(vfx_ent)) {
                const auto vst = vg->stats();
                vfx_total_spawned = vst.total_spawned;
                vfx_sub_emitter_events = vst.sub_emitter_events;
                vfx_ribbon_verts = vst.ribbon_verts;
                vfx_mesh_alive = vst.mesh_alive;
            }

            reflected_components = static_cast<uint32_t>(ecs::TypeRegistry::instance().type_count());
            plugins_loaded = rt.plugin_manager().plugin_count();
            if (rt.plugin_manager().has_mcp_tool("frontiers.telemetry")) {
                if (auto pst = rt.plugin_manager().call_mcp_tool(
                        "frontiers.telemetry", scene::JsonValue::make_object())) {
                    if (const auto* ft = pst->find("fixed_ticks"); ft && ft->is_number()) {
                        plugin_ticks = static_cast<uint64_t>(ft->number_val);
                    }
                    if (const auto* bt = pst->find("bt_calls"); bt && bt->is_number()) {
                        plugin_bt_calls = static_cast<uint64_t>(bt->number_val);
                    }
                    if (const auto* ic = pst->find("import_calls"); ic && ic->is_number()) {
                        plugin_import_calls = std::max(plugin_import_calls, static_cast<uint64_t>(ic->number_val));
                    }
                }
            }

            active_backend_name = std::string(rt.active_backend_name());
            hw_feature_report = rt.hardware_feature_report();
            upscaler_evidence = hw_feature_report.upscaler_evidence;
            pipeline_hitch_stats = rt.pipeline_hitch_stats();
            if (hw_feature_report.selected_device.has_value()) {
                gpu_device_name = hw_feature_report.selected_device->device_name;
            }

#if !defined(STRATUM_NO_VULKAN)
            if (rt.renderer().is_initialized()) {
                render::FrameStats fs{};
                (void)rt.flush_and_readback_stats(fs);
                const rhi::VramStats vs = rt.renderer().vram_stats();
                perf_peak_vram_mib = static_cast<double>(
                    std::max(vs.tracked_used_bytes, vs.tracked_peak_bytes)) / (1024.0 * 1024.0);
                shader_dir_str = rt.renderer().resolved_shader_dir().string();
                shader_dir_source = std::string(rhi::to_string(rt.renderer().resolved_shader_source()));
                external_shaders_loaded = rt.renderer().external_shaders_loaded();
                custom_mats = rt.renderer().custom_material_count();
                pipeline_hitch_stats = rt.pipeline_hitch_stats();
                pipeline_cache_warm = rt.renderer().pipeline_cache_stats().warm_loaded;
                terrain_chunks_gpu = rt.renderer().terrain_gpu_stats().active_chunks;
                foliage_visible_gpu = rt.renderer().foliage_gpu_stats().visible_instances;
                ddgi_on = rt.renderer().config().enable_ddgi;
                atmo_on = fs.atmosphere_active;
                clouds_on = fs.volumetric_clouds_active;

                const auto& ups = rt.renderer().upscaler_stats();
                upscaler_on = ups.active;
                upscaler_active_backend = ups.active_backend_name;
                upscaler_render_w = ups.render_width;
                upscaler_render_h = ups.render_height;
                upscaler_display_w = ups.display_width;
                upscaler_display_h = ups.display_height;

                if (rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan &&
                    rt.renderer().context().is_initialized()) {
                    const auto& dprops = rt.renderer().context().device_properties();
                    gpu_vendor_id = dprops.vendorID;
                    gpu_device_id = dprops.deviceID;
                    const auto vrep = rt.renderer().context().validation_report();
                    vk_validation_enabled = vrep.validation_enabled;
                    vk_sync_validation_enabled = vrep.sync_validation_enabled;
                    vk_validation_errors = vrep.error_count;
                    vk_sync_errors = vrep.sync_error_count;
                }
            }
#endif
        }

        const platform::ProcessMemoryStats pm_end = platform::query_process_memory();
        perf_peak_ram_mib = static_cast<double>(
            std::max(pm_end.peak_rss_bytes, pm_end.rss_bytes)) / (1024.0 * 1024.0);

        // Clean ordered teardown (zero live bytes!)
        rt.set_hooks({});
        session.reset();
        rt.set_crowd_manager(nullptr);
        rt.set_nav_obstacle_manager(nullptr);
        rt.set_navmesh(nullptr);
        crowd.clear();
        nav_obstacles.clear();
        navmesh.clear();
        rt.shutdown();
    }

    world::release_all_inproc_lease_handles();
    cleanup_owned_dirs();

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    exact_ticks_ok = (!opts.headless) || (total_fixed_ticks == expected_target_ticks);

    // Compute frame-time summary metrics (avg / P50 / P95 / P99 / FPS)
    double avg_frame_ms = 0.0;
    double p50_frame_ms = 0.0;
    double p95_frame_ms = 0.0;
    double p99_frame_ms = 0.0;
    double avg_gpu_ms = 0.0;
    double p50_gpu_ms = 0.0;
    double p95_gpu_ms = 0.0;
    double p99_gpu_ms = 0.0;
    if (!perf_frame_times_ms.empty()) {
        double sum = 0.0;
        for (double v : perf_frame_times_ms) sum += v;
        avg_frame_ms = sum / static_cast<double>(perf_frame_times_ms.size());
        p50_frame_ms = calc_percentile(perf_frame_times_ms, 0.50);
        p95_frame_ms = calc_percentile(perf_frame_times_ms, 0.95);
        p99_frame_ms = calc_percentile(perf_frame_times_ms, 0.99);
    }
    if (!perf_gpu_times_ms.empty()) {
        double sum = 0.0;
        for (double v : perf_gpu_times_ms) sum += v;
        avg_gpu_ms = sum / static_cast<double>(perf_gpu_times_ms.size());
        p50_gpu_ms = calc_percentile(perf_gpu_times_ms, 0.50);
        p95_gpu_ms = calc_percentile(perf_gpu_times_ms, 0.95);
        p99_gpu_ms = calc_percentile(perf_gpu_times_ms, 0.99);
    }
    const double avg_fps = (avg_frame_ms > 1e-6) ? (1000.0 / avg_frame_ms) : 0.0;

    // Rank 7: Hardware Performance Regression Budget Gate (--check-budget)
    std::optional<core::PerfBudgetReport> budget_report;
    bool budget_passed = true;
    std::string budget_detail = "not requested";
    if (opts.check_budget) {
        core::PerfBudgetSample sample{};
        sample.scene = "aether_frontiers";
        sample.measured_frames = static_cast<uint32_t>(perf_frame_times_ms.size());
        sample.measured_gpu_frames = static_cast<uint32_t>(perf_gpu_times_ms.size());
        sample.avg_frame_ms = avg_frame_ms;
        sample.p50_frame_ms = p50_frame_ms;
        sample.p95_frame_ms = p95_frame_ms;
        sample.p99_frame_ms = p99_frame_ms;
        sample.avg_cpu_ms = avg_frame_ms;
        sample.p50_cpu_ms = p50_frame_ms;
        sample.p95_cpu_ms = p95_frame_ms;
        sample.p99_cpu_ms = p99_frame_ms;
        sample.avg_gpu_ms = avg_gpu_ms;
        sample.p50_gpu_ms = p50_gpu_ms;
        sample.p95_gpu_ms = p95_gpu_ms;
        sample.p99_gpu_ms = p99_gpu_ms;
        sample.peak_ram_mib = perf_peak_ram_mib;
        sample.peak_vram_mib = perf_peak_vram_mib;
        sample.draw_calls = perf_max_draw_calls;
        sample.live_bytes_after_teardown = live_bytes;

        const core::HardwareFingerprint hw_fp = core::make_host_hardware_fingerprint(
            active_backend_name, gpu_vendor_id, gpu_device_id, gpu_device_name);
        const std::array<core::PerfBudgetSample, 1> samples{sample};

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
            const fs::path bdir = opts.budget_dir.empty() ? core::resolve_default_budget_dir() : opts.budget_dir;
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
    }

    // Rank 8: Evaluate 10-min Vertical Slice / 4.0-Hour Soak Report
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
        sr.rendered_frames = soak_rendered_frames;
        sr.save_reload_cycles = soak_save_cycles_total;
        sr.vvl_error_count = vk_validation_errors;
        sr.vvl_sync_error_count = vk_sync_errors;
        sr.aborted_catastrophic_rss = soak_aborted_rss;
        sr.samples = soak_samples;
        sr.drift = runtime::compute_gameplay_soak_drift(
            sr.samples, sr.warmup_ticks, live_bytes, sr.gpu_enabled, scfg.max_rss_drift_mib);
        runtime::evaluate_gameplay_soak_gates(sr, scfg);
        soak_passed = sr.passed;

        std::printf(
            "AetherFrontiersSoak | cycles=%u | ticks=%llu (%.4fh, wall=%.2fs, rendered=%llu) | "
            "rss_drift=%.2fMiB | tracked_drift=%.4fMiB | vram_drift=%.2fMiB (frag=%.2f%%) | "
            "p99=%.3f->%.3fms (ratio=%.3fx) | saves=%llu | vvl=%llu sync=%llu | live_bytes=%llu | status=%s\n",
            soak_cycles_completed,
            static_cast<unsigned long long>(sr.total_ticks),
            sr.simulated_hours,
            sr.wall_elapsed_sec,
            static_cast<unsigned long long>(sr.rendered_frames),
            sr.drift.rss_drift_mib,
            sr.drift.tracked_drift_mib,
            sr.drift.vram_drift_mib,
            sr.drift.peak_vram_fragmentation_pct,
            sr.drift.early_p99_tick_ms,
            sr.drift.late_p99_tick_ms,
            sr.drift.p99_degradation_ratio,
            static_cast<unsigned long long>(sr.save_reload_cycles),
            static_cast<unsigned long long>(sr.vvl_error_count),
            static_cast<unsigned long long>(sr.vvl_sync_error_count),
            static_cast<unsigned long long>(live_bytes),
            sr.passed ? "PASS" : "FAIL");
        for (const std::string& v : sr.violations) {
            std::fprintf(stderr, "  [SOAK FAIL] %s\n", v.c_str());
        }
        soak_report = std::move(sr);
    }

    // Build Strict All-20-Rank Completion Checklist
    std::vector<CompletionCheck> checks;
    checks.push_back({"runtime_clean", true, runtime_error_msg.empty(), runtime_error_msg.empty() ? "ok" : runtime_error_msg});
    checks.push_back({"exact_fixed_ticks", true, exact_ticks_ok,
                      std::to_string(total_fixed_ticks) + "/" + std::to_string(expected_target_ticks)});
    checks.push_back({"zero_leaks", true, live_bytes == 0ULL, "live_bytes=" + std::to_string(live_bytes)});
    checks.push_back({"vvl_sync_clean", true, vk_validation_errors == 0ULL && vk_sync_errors == 0ULL,
                      "vvl=" + std::to_string(vk_validation_errors) + " sync=" + std::to_string(vk_sync_errors)});
    checks.push_back({"pcg_4x4km_5biomes_16cells", true,
                      world_size_m >= 3999.0f && biome_count_present == 5u && settlement_count == 2u &&
                          scatter_instance_count >= 19000u && scatter_violations == 0u && baked_cell_count == 16u,
                      "biomes=" + std::to_string(biome_count_present) + " towns=" + std::to_string(settlement_count) +
                          " scatter=" + std::to_string(scatter_instance_count) + " cells=" + std::to_string(baked_cell_count)});
    checks.push_back({"collab_layers_and_streaming", true,
                      collab_layers_committed >= 2u && collab_leases_verified >= 2u && streamed_cells_committed >= 2ULL,
                      "layers=" + std::to_string(collab_layers_committed) + " streamed=" + std::to_string(streamed_cells_committed)});
    checks.push_back({"lwc_rebases_traversal", true,
                      lwc_rebase_count >= 3ULL && hero_distance_traveled_m >= 1500.0,
                      "rebases=" + std::to_string(lwc_rebase_count) + " dist_m=" + std::to_string(static_cast<int>(hero_distance_traveled_m))});
    checks.push_back({"population_64_ai_nav", true,
                      active_npc_count >= 64u && nav_poly_count > 0u,
                      "npcs=" + std::to_string(active_npc_count) + " nav_polys=" + std::to_string(nav_poly_count)});
    checks.push_back({"retarget_and_6node_control_rig", true,
                      retarget_bones_mapped >= 6u && control_rig_6nodes_ok,
                      "mapped=" + std::to_string(retarget_bones_mapped)});
    checks.push_back({"motion_warping_4modes", true,
                      warp_ledge_vault_ok && warp_melee_gap_ok && warp_paired_finisher_ok && warp_shrine_activate_ok,
                      "vault=" + std::to_string(warp_ledge_vault_ok ? 1 : 0) +
                          " gap=" + std::to_string(warp_melee_gap_ok ? 1 : 0) +
                          " paired=" + std::to_string(warp_paired_finisher_ok ? 1 : 0) +
                          " shrine=" + std::to_string(warp_shrine_activate_ok ? 1 : 0)});
    checks.push_back({"combat_combo_dodge_parry", true,
                      combo_light_hits >= 2u && combo_heavy_hits >= 1u && dodges_done >= 1u && parry_ripostes_done >= 1u,
                      "L=" + std::to_string(combo_light_hits) + " H=" + std::to_string(combo_heavy_hits) +
                          " D=" + std::to_string(dodges_done) + " P=" + std::to_string(parry_ripostes_done)});
    checks.push_back({"voronoi_destruction_nav_env", true,
                      barricade_breached && barricade_chunks_fractured >= 2u &&
                          nav_pre_breach_blocked && nav_post_breach_open &&
                          foliage_bends_stamped >= 2u && water_ripples_emitted >= 2u && water_mesh_verts > 0u,
                      "frac=" + std::to_string(barricade_chunks_fractured) + " col=" + std::to_string(barricade_chunks_collapsed) +
                          " nav_open=" + std::to_string(nav_post_breach_open ? 1 : 0)});
    checks.push_back({"vfx_5stage_stvfx", true,
                      vfx_stages_active == 5u && vfx_total_spawned > 0ULL && vfx_ribbon_verts > 0u,
                      "stages=" + std::to_string(vfx_stages_active) + " spawned=" + std::to_string(vfx_total_spawned)});
    upscaler_evidence.simulated_recovery = render::check_upscaler_recovery_logic();
    if (opts.verify_upscaler_hardware) {
        upscaler_evidence.merge(upscaler_gpu_check);
        std::string found;
        for (const auto& part : rhi::kUpscalerEvidenceParts) {
            const rhi::CheckResult& r = upscaler_evidence.*part.result;
            const std::string line = std::format("{} {}: {}", part.name, rhi::to_string(r.state), r.detail);
            std::fprintf(r.state == rhi::CheckState::Failed ? stderr : stdout, "Upscaler check: %s\n", line.c_str());
            if (r.state == rhi::CheckState::Failed) found += (found.empty() ? "" : "; ") + line;
        }
        checks.push_back({"upscaler_on_gpu", true, !upscaler_evidence.any_failed(),
                          found.empty() ? upscaler_evidence.hardware_fallback_image.detail : found});
    } else if (upscaler_evidence.hardware_fallback_image.state == rhi::CheckState::NotRun) {
        upscaler_evidence.hardware_fallback_image.detail = "needs --verify-upscaler-hardware";
    }
    checks.push_back({"upscaler_recovery_logic", true,
                      upscaler_evidence.simulated_recovery.state == rhi::CheckState::Passed,
                      upscaler_evidence.simulated_recovery.detail});
    checks.push_back({"pso_prewarm_zero_stalls", true, pipeline_hitch_stats.sync_compile_stalls == 0ULL,
                      "stalls=" + std::to_string(pipeline_hitch_stats.sync_compile_stalls)});
    checks.push_back({"victory", true, victory, victory ? "true" : "false"});
    if (opts.verify_save_reload) {
        checks.push_back({"save_reload_bak", true, save_ok && bak_fallback_ok,
                          save_ok ? "bit_exact" : "failed"});
    }
    if (!opts.replay_in_path.empty()) {
        checks.push_back({"replay_verified", true, replay_ok, replay_ok ? "ok" : "mismatch"});
    }
    if (opts.check_budget) {
        checks.push_back({"hardware_perf_budget", true, budget_passed, budget_detail});
    }
    if (mp_scale_report) {
        checks.push_back({"mp_scale_64_clients", true, mp_scale_ok,
                          mp_scale_ok ? "ok" : mp_scale_report->failure_reason});
    }
    if (opts.cook_verify) {
        checks.push_back({"gltf_sha256_cook", true, content_rep.ok,
                          content_rep.ok ? "ok" : content_rep.error});
    }
    if (soak_mode) {
        checks.push_back({"soak_stability", true, soak_passed, soak_passed ? "ok" : "violations"});
    }

    size_t failed_checks = 0u;
    for (const auto& c : checks) {
        if (c.enabled && !c.passed) ++failed_checks;
    }

    const bool base_passed =
        runtime_error_msg.empty() &&
        exact_ticks_ok &&
        live_bytes == 0ULL &&
        vk_validation_errors == 0ULL &&
        vk_sync_errors == 0ULL &&
        replay_ok &&
        (!opts.verify_save_reload || (save_ok && bak_fallback_ok)) &&
        (!opts.check_budget || budget_passed) &&
        (!opts.mp_scale_check || mp_scale_ok) &&
        (!opts.cook_verify || content_rep.ok) &&
        (!opts.verify_upscaler_hardware || !upscaler_evidence.any_failed()) &&
        (!soak_mode || soak_passed) &&
        // The test player has to win and to get through the menu. Recorded games leave out the menu, and a run that
        // was given a length with --sim-ticks ends wherever the test player is by then.
        (!opts.player_bot || opts.sim_ticks_specified ||
         (victory && (player_menu_ok || !opts.replay_out_path.empty() || !opts.replay_in_path.empty())));
    const bool overall_passed = opts.verify_completion ? (failed_checks == 0u) : base_passed;

    std::printf(
        "AetherFrontiers | victory=%s | world=%.0fm | biomes=%u/5 | towns=%u | scatter=%u | cells=%u | "
        "collab_layers=%u | rebases=%llu | dist=%.0fm | npcs=%u | nav_breach=%s | "
        "retarget=%u | crig6=%s | warps=4/4:%s | frac=%u+%u | vfx=%u(%llu) | "
        "measured_frames=%zu | frame=%.3fms (p95=%.3fms, p99=%.3fms, %.1f FPS) | gpu=%.3fms | vram=%.1fMiB | "
        "backend=%s | %ux%u | ticks=%llu | hash=0x%016llx | fps=%u | vvl=%llu/%llu | "
        "stalls=%llu | save=%s | replay=%s | budget=%s | mp=%s | live_bytes=%llu\n",
        victory ? "true" : "false",
        static_cast<double>(world_size_m),
        biome_count_present,
        settlement_count,
        scatter_instance_count,
        baked_cell_count,
        collab_layers_committed,
        static_cast<unsigned long long>(lwc_rebase_count),
        hero_distance_traveled_m,
        active_npc_count,
        (nav_pre_breach_blocked && nav_post_breach_open) ? "true" : "false",
        retarget_bones_mapped,
        control_rig_6nodes_ok ? "true" : "false",
        (warp_ledge_vault_ok && warp_melee_gap_ok && warp_paired_finisher_ok && warp_shrine_activate_ok) ? "true" : "false",
        barricade_chunks_fractured,
        barricade_chunks_collapsed,
        vfx_stages_active,
        static_cast<unsigned long long>(vfx_total_spawned),
        perf_frame_times_ms.size(), avg_frame_ms, p95_frame_ms, p99_frame_ms, avg_fps,
        avg_gpu_ms, perf_peak_vram_mib,
        active_backend_name.c_str(),
        opts.width, opts.height,
        static_cast<unsigned long long>(total_fixed_ticks),
        static_cast<unsigned long long>(final_state_hash),
        opts.fps,
        static_cast<unsigned long long>(vk_validation_errors),
        static_cast<unsigned long long>(vk_sync_errors),
        static_cast<unsigned long long>(pipeline_hitch_stats.sync_compile_stalls),
        save_ok ? "true" : "false",
        replay_ok ? "true" : "false",
        budget_passed ? "true" : "false",
        mp_scale_ok ? "true" : "false",
        static_cast<unsigned long long>(live_bytes));

    if (opts.player) {
        std::printf("AetherFrontiers player | victory=%s | time=%.1fs | deaths=%u | menu=%s | state=0x%016llx | %s\n",
                    victory ? "true" : "false", static_cast<double>(player_time_s), player_deaths,
                    player_menu_ok ? "ok" : "not tested", static_cast<unsigned long long>(player_state_hash),
                    player_objective.c_str());
    }
    if (!runtime_error_msg.empty()) {
        std::fprintf(stderr, "Aether Frontiers: %s\n", runtime_error_msg.c_str());
    }

    if (opts.verify_completion && failed_checks > 0u) {
        for (const auto& c : checks) {
            if (c.enabled && !c.passed) {
                std::fprintf(stderr, "  [FAIL] %s (%s)\n", c.name.c_str(), c.detail.c_str());
            }
        }
    }

    // Structured JSON Report
    if (!opts.json_report_path.empty()) {
        scene::JsonValue root = scene::JsonValue::make_object();
        root.set("game", scene::JsonValue("Aether Frontiers: Shattered Horizons"));
        root.set("passed", scene::JsonValue(overall_passed));
        root.set("victory", scene::JsonValue(victory));
        root.set("backend", scene::JsonValue(active_backend_name));
        root.set("gpu_device_name", scene::JsonValue(gpu_device_name));
        root.set("width", scene::JsonValue(opts.width));
        root.set("height", scene::JsonValue(opts.height));
        root.set("fps", scene::JsonValue(opts.fps));
        root.set("fixed_ticks", scene::JsonValue(total_fixed_ticks));
        root.set("expected_ticks", scene::JsonValue(expected_target_ticks));
        {
            char hbuf[32]{};
            std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", static_cast<unsigned long long>(final_state_hash));
            root.set("state_hash", scene::JsonValue(std::string(hbuf)));
        }
        root.set("live_bytes", scene::JsonValue(live_bytes));
        root.set("vk_validation_enabled", scene::JsonValue(vk_validation_enabled));
        root.set("vk_sync_validation_enabled", scene::JsonValue(vk_sync_validation_enabled));
        root.set("vk_validation_errors", scene::JsonValue(vk_validation_errors));
        root.set("vk_sync_errors", scene::JsonValue(vk_sync_errors));
        root.set("error", scene::JsonValue(runtime_error_msg));

        scene::JsonValue world_j = scene::JsonValue::make_object();
        world_j.set("world_size_m", scene::JsonValue(world_size_m));
        world_j.set("biome_count_present", scene::JsonValue(biome_count_present));
        world_j.set("biomes_traversed", scene::JsonValue(biomes_traversed_count));
        world_j.set("settlement_count", scene::JsonValue(settlement_count));
        world_j.set("scatter_instances", scene::JsonValue(scatter_instance_count));
        world_j.set("scatter_violations", scene::JsonValue(scatter_violations));
        world_j.set("baked_cells", scene::JsonValue(baked_cell_count));
        world_j.set("collab_layers_committed", scene::JsonValue(collab_layers_committed));
        world_j.set("collab_leases_verified", scene::JsonValue(collab_leases_verified));
        world_j.set("streamed_cells_committed", scene::JsonValue(streamed_cells_committed));
        world_j.set("lwc_rebase_count", scene::JsonValue(lwc_rebase_count));
        world_j.set("hero_distance_traveled_m", scene::JsonValue(hero_distance_traveled_m));
        root.set("world", std::move(world_j));

        scene::JsonValue gp_j = scene::JsonValue::make_object();
        gp_j.set("active_npcs", scene::JsonValue(active_npc_count));
        gp_j.set("nav_polys", scene::JsonValue(nav_poly_count));
        gp_j.set("nav_pre_breach_blocked", scene::JsonValue(nav_pre_breach_blocked));
        gp_j.set("nav_post_breach_open", scene::JsonValue(nav_post_breach_open));
        gp_j.set("retarget_bones_mapped", scene::JsonValue(retarget_bones_mapped));
        gp_j.set("control_rig_6nodes_ok", scene::JsonValue(control_rig_6nodes_ok));
        gp_j.set("warp_ledge_vault_ok", scene::JsonValue(warp_ledge_vault_ok));
        gp_j.set("warp_melee_gap_ok", scene::JsonValue(warp_melee_gap_ok));
        gp_j.set("warp_paired_finisher_ok", scene::JsonValue(warp_paired_finisher_ok));
        gp_j.set("warp_shrine_activate_ok", scene::JsonValue(warp_shrine_activate_ok));
        gp_j.set("paired_finisher_err_m", scene::JsonValue(paired_finisher_err_m));
        gp_j.set("combo_light_hits", scene::JsonValue(combo_light_hits));
        gp_j.set("combo_heavy_hits", scene::JsonValue(combo_heavy_hits));
        gp_j.set("dodges", scene::JsonValue(dodges_done));
        gp_j.set("parry_ripostes", scene::JsonValue(parry_ripostes_done));
        gp_j.set("barricade_breached", scene::JsonValue(barricade_breached));
        gp_j.set("chunks_fractured", scene::JsonValue(barricade_chunks_fractured));
        gp_j.set("chunks_collapsed", scene::JsonValue(barricade_chunks_collapsed));
        gp_j.set("debris_spawned", scene::JsonValue(debris_spawned_total));
        gp_j.set("foliage_bends", scene::JsonValue(foliage_bends_stamped));
        gp_j.set("water_ripples", scene::JsonValue(water_ripples_emitted));
        gp_j.set("water_mesh_verts", scene::JsonValue(water_mesh_verts));
        gp_j.set("vfx_stages", scene::JsonValue(vfx_stages_active));
        gp_j.set("vfx_spawned", scene::JsonValue(vfx_total_spawned));
        gp_j.set("vfx_sub_emits", scene::JsonValue(vfx_sub_emitter_events));
        gp_j.set("vfx_ribbon_verts", scene::JsonValue(vfx_ribbon_verts));
        gp_j.set("vfx_mesh_alive", scene::JsonValue(vfx_mesh_alive));
        gp_j.set("shrine_activated", scene::JsonValue(shrine_activated));
        gp_j.set("plugins_loaded", scene::JsonValue(static_cast<uint64_t>(plugins_loaded)));
        gp_j.set("plugin_ticks", scene::JsonValue(plugin_ticks));
        gp_j.set("plugin_bt_calls", scene::JsonValue(plugin_bt_calls));
        gp_j.set("plugin_import_calls", scene::JsonValue(plugin_import_calls));
        gp_j.set("reflected_components", scene::JsonValue(reflected_components));
        gp_j.set("parallel_wave_width", scene::JsonValue(parallel_wave_width));
        gp_j.set("custom_mats", scene::JsonValue(static_cast<uint64_t>(custom_mats)));
        gp_j.set("shader_dir_source", scene::JsonValue(shader_dir_source));
        gp_j.set("shader_dir", scene::JsonValue(shader_dir_str));
        gp_j.set("external_shaders_loaded", scene::JsonValue(external_shaders_loaded));
        root.set("gameplay", std::move(gp_j));

        scene::JsonValue perf_j = scene::JsonValue::make_object();
        perf_j.set("measured_frames", scene::JsonValue(static_cast<uint64_t>(perf_frame_times_ms.size())));
        perf_j.set("measured_gpu_frames", scene::JsonValue(static_cast<uint64_t>(perf_gpu_times_ms.size())));
        perf_j.set("avg_frame_ms", scene::JsonValue(avg_frame_ms));
        perf_j.set("p50_frame_ms", scene::JsonValue(p50_frame_ms));
        perf_j.set("p95_frame_ms", scene::JsonValue(p95_frame_ms));
        perf_j.set("p99_frame_ms", scene::JsonValue(p99_frame_ms));
        perf_j.set("avg_fps", scene::JsonValue(avg_fps));
        perf_j.set("avg_gpu_ms", scene::JsonValue(avg_gpu_ms));
        perf_j.set("p95_gpu_ms", scene::JsonValue(p95_gpu_ms));
        perf_j.set("peak_ram_mib", scene::JsonValue(perf_peak_ram_mib));
        perf_j.set("peak_vram_mib", scene::JsonValue(perf_peak_vram_mib));
        perf_j.set("max_draw_calls", scene::JsonValue(perf_max_draw_calls));
        perf_j.set("terrain_chunks_gpu", scene::JsonValue(terrain_chunks_gpu));
        perf_j.set("foliage_visible_gpu", scene::JsonValue(foliage_visible_gpu));
        perf_j.set("ddgi_on", scene::JsonValue(ddgi_on));
        perf_j.set("atmosphere_on", scene::JsonValue(atmo_on));
        perf_j.set("clouds_on", scene::JsonValue(clouds_on));
        perf_j.set("budget_passed", scene::JsonValue(budget_passed));
        root.set("perf", std::move(perf_j));

        scene::JsonValue up_j = scene::JsonValue::make_object();
        up_j.set("active", scene::JsonValue(upscaler_on));
        up_j.set("active_backend", scene::JsonValue(upscaler_active_backend));
        up_j.set("render_width", scene::JsonValue(upscaler_render_w));
        up_j.set("render_height", scene::JsonValue(upscaler_render_h));
        up_j.set("display_width", scene::JsonValue(upscaler_display_w));
        up_j.set("display_height", scene::JsonValue(upscaler_display_h));
        if (auto ev = scene::parse_json(rhi::to_json(upscaler_evidence, 0))) {
            up_j.set("evidence", std::move(*ev));
        }
        root.set("upscaler", std::move(up_j));

        scene::JsonValue ph_j = scene::JsonValue::make_object();
        ph_j.set("pipeline_cache_warm", scene::JsonValue(pipeline_cache_warm));
        ph_j.set("cache_hits", scene::JsonValue(pipeline_hitch_stats.cache_hits));
        ph_j.set("cache_misses", scene::JsonValue(pipeline_hitch_stats.cache_misses));
        ph_j.set("sync_compile_stalls", scene::JsonValue(pipeline_hitch_stats.sync_compile_stalls));
        ph_j.set("hitch_count", scene::JsonValue(pipeline_hitch_stats.hitch_count));
        root.set("pipeline_hitch", std::move(ph_j));

        if (opts.player) {
            scene::JsonValue pj = scene::JsonValue::make_object();
            pj.set("controlled_by", scene::JsonValue(std::string(!opts.replay_in_path.empty() ? "replay"
                                                                 : opts.player_bot            ? "test_player"
                                                                                              : "person")));
            pj.set("victory", scene::JsonValue(victory));
            pj.set("objective", scene::JsonValue(player_objective));
            pj.set("play_time_s", scene::JsonValue(static_cast<double>(player_time_s)));
            pj.set("deaths", scene::JsonValue(player_deaths));
            pj.set("menu_save_load_ok", scene::JsonValue(player_menu_ok));
            char hash_text[19];
            std::snprintf(hash_text, sizeof(hash_text), "0x%016llx", static_cast<unsigned long long>(player_state_hash));
            pj.set("state_hash", scene::JsonValue(std::string(hash_text)));
            root.set("player", std::move(pj));
        }
        if (opts.cook_verify) {
            scene::JsonValue cj = scene::JsonValue::make_object();
            cj.set("ok", scene::JsonValue(content_rep.ok));
            cj.set("glb_bytes", scene::JsonValue(content_rep.glb_bytes));
            cj.set("imported_entities", scene::JsonValue(content_rep.imported_entities));
            cj.set("cold_cooked", scene::JsonValue(content_rep.cold_cooked));
            cj.set("warm_cache_hits", scene::JsonValue(content_rep.warm_cache_hits));
            cj.set("warm_hit_rate", scene::JsonValue(content_rep.warm_hit_rate));
            root.set("content_pipeline", std::move(cj));
        }
        if (mp_scale_report) {
            if (auto mj = scene::parse_json(network::net_scale_load_report_to_json(*mp_scale_report, 0))) {
                mj->set("clients", scene::JsonValue(mp_scale_report->peak_clients));
                root.set("mp_scale", std::move(*mj));
            }
        }
        if (soak_report) {
            root.set("soak_cycles_completed", scene::JsonValue(soak_cycles_completed));
            root.set("soak_report", runtime::gameplay_soak_report_to_json(*soak_report));
        }

        std::error_code ec;
        if (opts.json_report_path.has_parent_path()) {
            fs::create_directories(opts.json_report_path.parent_path(), ec);
        }
        const std::string txt = scene::dump_json(root, 2);
        std::ofstream ofs(opts.json_report_path, std::ios::binary | std::ios::trunc);
        if (ofs.is_open()) {
            ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
            ofs.put('\n');
        }
    }

    return overall_passed ? 0 : 1;
}
