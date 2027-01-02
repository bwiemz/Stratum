#include "stratum/ai/ai_system.hpp"
#include "stratum/assets/asset_cooker.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/cpp_heap.hpp"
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
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/scale_load_harness.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/ui/ui_context.hpp"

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

// Custom Host Reflected ECS Components registered into stratum::ecs::TypeRegistry
struct VanguardWeaponLoadout {
    float railgun_heat = 0.0f;
    float railgun_cooldown = 0.0f;
    float shield_charge = 100.0f;
    uint32_t ammo_cells = 24u;
    bool overdrive_active = false;
};

struct BastionWaveDirective {
    uint32_t active_wave = 1u;
    uint32_t drones_remaining = 6u;
    float threat_level = 0.30f;
    bool turrets_synced = false;
};

struct HostReflectionGuard {
    bool registered = false;

    void register_types() {
        auto& reg = ecs::TypeRegistry::instance();
        if (!reg.has_type("VanguardWeaponLoadout")) {
            auto desc = ecs::ComponentBuilder<VanguardWeaponLoadout>(
                            "VanguardWeaponLoadout", "Vanguard Weapon Loadout", "Solaris Host", 1u)
                            .property("railgun_heat", &VanguardWeaponLoadout::railgun_heat,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 1.0})
                            .property("railgun_cooldown", &VanguardWeaponLoadout::railgun_cooldown,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 5.0, .step = 0.05})
                            .property("shield_charge", &VanguardWeaponLoadout::shield_charge,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 1.0})
                            .property("ammo_cells", &VanguardWeaponLoadout::ammo_cells,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 100.0, .step = 1.0})
                            .property("overdrive_active", &VanguardWeaponLoadout::overdrive_active)
                            .build();
            (void)reg.register_type(std::move(desc), true);
        }
        if (!reg.has_type("BastionWaveDirective")) {
            auto desc = ecs::ComponentBuilder<BastionWaveDirective>(
                            "BastionWaveDirective", "Bastion Wave Directive", "Solaris Host", 1u)
                            .property("active_wave", &BastionWaveDirective::active_wave,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 1.0, .max_val = 3.0, .step = 1.0})
                            .property("drones_remaining", &BastionWaveDirective::drones_remaining,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 32.0, .step = 1.0})
                            .property("threat_level", &BastionWaveDirective::threat_level,
                                      ecs::PropertyAttr{.has_range = true, .min_val = 0.0, .max_val = 1.0, .step = 0.05})
                            .property("turrets_synced", &BastionWaveDirective::turrets_synced)
                            .build();
            (void)reg.register_type(std::move(desc), true);
        }
        registered = true;
    }

    ~HostReflectionGuard() {
        if (registered) {
            auto& reg = ecs::TypeRegistry::instance();
            (void)reg.unregister_type("VanguardWeaponLoadout");
            (void)reg.unregister_type("BastionWaveDirective");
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
    bool upscaler_enabled = false;
    render::UpscalerBackend upscaler_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscaler_quality = render::UpscalerQuality::Quality;
    bool upscaler_quality_specified = false;
    float upscaler_sharpness = 0.35f;
    bool upscaler_sharpness_specified = false;
    bool multiplayer_test = false;
    bool mp_scale_load = false;
    uint32_t mp_scale_clients = 64u;
    network::NetworkImpairmentPreset net_profile = network::NetworkImpairmentPreset::Hostile;
    bool no_plugin = false;
    bool verify_save_reload = false;
    bool verify_pause_menu = false;
    uint32_t fps = 60u;
    uint32_t sim_ticks = 180u;
    bool sim_ticks_specified = false;
    uint32_t max_frames = 0u;
    bool frames_specified = false;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::filesystem::path scene_path;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path dump_png_path;
    std::filesystem::path replay_out_path;
    std::filesystem::path replay_in_path;
    std::filesystem::path debug_trace_path;
    uint64_t debug_fault_tick = 0ULL;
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

struct CompletionCheck {
    std::string name;
    bool enabled = true;
    bool passed = false;
    std::string detail;
};

struct DroneRecord {
    std::string name;
    uint32_t wave = 1u;
    ecs::Entity entity = ecs::Entity::null();
    nav::CrowdAgentHandle crowd_handle = nav::kInvalidCrowdAgent;
    float visual_y = 1.05f;
    float hp = 100.0f;
    bool alive = true;
    bool destroyed_by_grapple = false;
    Vec3 spawn_pos = Vec3::zero();
};

// Disjoint per-resource states mutated strictly by their owning custom SystemScheduler systems
struct ThermalSystemState {
    uint64_t ticks = 0ULL;
    float last_heat = 0.0f;
    float last_shield = 100.0f;
};

struct TurretNetSystemState {
    uint64_t ticks = 0ULL;
    float nearest_target_dist = 99.0f;
    uint32_t tracked_count = 0u;
};

struct TetherSyncSystemState {
    uint64_t ticks = 0ULL;
    float combined_readiness = 0.0f;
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
        "Solaris Vanguard: Orbital Bastion (Standalone Pure-SDK Stratum Engine Game)\n"
        "Usage: %s [options]\n"
        "  --headless              Run offscreen headless verification\n"
        "  --cpu-only              Force pure-CPU headless Software RHI mode\n"
        "  --fps <30|60|120|240>   Simulated display refresh rate in headless mode (default 60)\n"
        "  --sim-ticks <N>         Exact fixed simulation ticks to execute (default 180 headless)\n"
        "  --frames <N>            Render frame limit (alternative to --sim-ticks)\n"
        "  --width <W>             Framebuffer width (default 1280)\n"
        "  --height <H>            Framebuffer height (default 720)\n"
        "  --backend <name>        Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --gpu <sel>             Vulkan GPU selector (index, discrete|integrated|cpu, vendor, or name)\n"
        "  --scene <path>          Override arena .stscene path\n"
        "  --dump-png <path>       Write final framebuffer PNG\n"
        "  --dump-ppm <path>       Write final framebuffer P6 PPM\n"
        "  --replay-out <path>     Record deterministic fixed-step .streplay\n"
        "  --replay-in <path>      Play back and verify deterministic .streplay\n"
        "  --debug-trace <path>    Record opt-in AI-assisted causal gameplay .sttrace\n"
        "  --debug-fault-tick <N>  Inject deterministic input drop at tick N (testing/repro)\n"
        "  --save-slot <path>      Path for .stsave save-game file\n"
        "  --verify-save-reload    Mid-wave save + corrupt rejection + .bak fallback + bit-exact reload\n"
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
        "  --json-report <path>    Write structured JSON completion & HardwareFeatureReport telemetry\n"
        "  --cache-dir <dir>       Persistent versioned shader/PSO cache directory\n"
        "  --no-plugin             Disable dynamic solaris_vanguard_plugin loading\n"
        "  --upscaler <mode>       Temporal upscaler: off|auto|native_tsr|dlss|fsr|xess\n"
        "  --upscaler-quality <q>  Quality: native_aa|ultra_quality|quality|balanced|performance|ultra_performance\n"
        "  --upscaler-sharpness <v> Sharpening strength in [0.0, 1.0] (default 0.35)\n"
        "  --p3-all                Enable P3 rendering suite (DDGI+VGeo+VT+RT+Upscale+Cloth+Atmosphere/Clouds)\n"
        "  --multiplayer-test      Run live sharded DedicatedServer + impaired multiplayer recovery verification\n"
        "  --mp-scale-load         Run 64+ client spatial AOI, churn, blackout & lag-comp scale-load pass\n"
        "  --mp-clients <N>        Client count for --mp-scale-load (default 64)\n"
        "  --net-profile <name>    Impairment profile for --multiplayer-test: none|lan|wifi|mobile_4g|hostile|blackout_3s\n"
        "  -h, --help              Show this help\n",
        argv0 ? argv0 : "solaris_vanguard");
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
        } else if (arg == "--p3-all") {
            opts.p3_all = true;
        } else if (arg == "--upscaler" && i + 1 < argc) {
            if (!render::parse_upscaler_cli_option(argv[++i], opts.upscaler_enabled, opts.upscaler_backend)) {
                std::fprintf(stderr, "Invalid --upscaler value (expected off|auto|native_tsr|dlss|fsr|xess)\n");
                return false;
            }
            opts.upscaler_specified = true;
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
        } else if (arg == "--no-plugin") {
            opts.no_plugin = true;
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
            uint32_t ft = 0u;
            if (!parse_u32(argv[++i], ft) || ft == 0u) return false;
            opts.debug_fault_tick = static_cast<uint64_t>(ft);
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

// Strictly executable-relative / CWD-relative asset lookup (ZERO source-tree path macros!)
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
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
            return c;
        }
    }
    return candidates.front();
}

std::filesystem::path resolve_game_plugin(const char* argv0) {
#ifdef SOLARIS_PLUGIN_FILENAME
    const std::string fname(SOLARIS_PLUGIN_FILENAME);
#else
    const std::string fname =
        std::string("libsolaris_vanguard_plugin") + std::string(core::os_shared_library_extension());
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

audio::AudioClip make_synth_sfx(float freq_start_hz, float freq_end_hz, float duration_sec, float decay) {
    audio::AudioClip clip{};
    clip.sample_rate = audio::kCanonicalSampleRate;
    clip.channels = 1u;
    const uint32_t frames = static_cast<uint32_t>(
        std::max(1.0f, duration_sec * static_cast<float>(clip.sample_rate)));
    clip.frame_count = frames;
    clip.samples.resize(frames);
    float phase = 0.0f;
    for (uint32_t i = 0u; i < frames; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(frames);
        const float t = static_cast<float>(i) / static_cast<float>(clip.sample_rate);
        const float freq = freq_start_hz + (freq_end_hz - freq_start_hz) * u;
        phase += 2.0f * std::numbers::pi_v<float> * freq / static_cast<float>(clip.sample_rate);
        const float env = std::exp(-decay * t);
        clip.samples[i] = 0.55f * env * std::sin(phase);
    }
    return clip;
}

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

    const std::filesystem::path arena_path = resolve_game_file(
        opts.scene_path, std::filesystem::path("scenes") / "orbital_bastion.stscene", argv[0]);
    const std::filesystem::path wave_asset_path = resolve_game_file(
        {}, std::filesystem::path("waves") / "sector7_waves.stwave", argv[0]);

    core::log_info("SolarisVanguard", "Starting Solaris Vanguard: Orbital Bastion (Arena: {})",
                   arena_path.string());

    // Final metrics collected before teardown so MemoryTracker::total_live_bytes() == 0 is verified cleanly
    bool victory = false;
    uint32_t waves_cleared = 0u;
    uint32_t drones_destroyed = 0u;
    uint32_t turrets_deployed = 0u;
    uint32_t raycast_hits = 0u;
    uint32_t ccd_slug_hits = 0u;
    uint32_t grapple_kills = 0u;
    uint32_t triggers_fired = 0u;
    bool turret_hinges_rotated = false;
    bool grapple_tether_active = false;
    bool stscript_active = false;
    bool blueprint_unlocked = false;
    float blueprint_overcharge = 0.0f;
    bool bad_reload_preserved = false;
    bool save_ok = false;
    bool bak_fallback_ok = false;
    bool pause_menu_ok = false;
    bool replay_ok = true;
    uint32_t local_lights = 0u;
    uint32_t audio_voices = 0u;
    uint32_t nav_polys = 0u;
    bool nav_detour = false;
    uint32_t crowd_agents = 0u;
    uint32_t particles_alive = 0u;
    uint32_t ribbon_verts = 0u;
    size_t ai_agents = 0u;
    uint64_t ai_stimuli = 0ULL;
    size_t custom_mats = 0u;
    size_t plugins_loaded = 0u;
    uint64_t plugin_ticks = 0ULL;
    uint64_t plugin_combat_ticks = 0ULL;
    uint64_t plugin_bt_calls = 0ULL;
    uint64_t plugin_import_calls = 0ULL;
    uint64_t plugin_score = 0ULL;
    uint64_t custom_systems_executed = 0ULL;
    uint32_t parallel_wave_width = 0u;
    bool custom_systems_persisted = false;
    uint32_t reflected_components = 0u;
    bool reflection_roundtrip_ok = false;
    uint64_t total_fixed_ticks = 0ULL;
    uint64_t expected_target_ticks = 0ULL;
    uint64_t final_state_hash = 0ULL;
    int64_t total_score = 0;

    // P3 & HardwareFeatureReport telemetry
    bool ddgi_on = false;
    bool vgeo_on = false;
    bool vt_on = false;
    bool rt_on = false;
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
    bool up_ngx_detected = false;
    bool up_dlss_supported = false;
    bool up_fsr_detected = false;
    bool up_fsr_supported = false;
    bool up_xess_detected = false;
    bool up_xess_supported = false;
    std::string up_probe_detail;
    bool ch_on = false;
    bool atmo_on = false;
    bool clouds_on = false;
    std::string active_backend_name = "software";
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
        rhi::make_non_vulkan_feature_report("software");
    network::DedicatedServerStats mp_final_stats{};
    network::ImpairmentTelemetry mp_impair_telem{};
    uint64_t mp_combat_hits_verified = 0ULL;
    uint64_t mp_combat_hits_rejected = 0ULL;
    bool mp_combat_false_positive = false;
    std::optional<network::NetScaleLoadReport> mp_scale_report;
    uint64_t mp_dropped_ticks = 0ULL;
    std::string runtime_error_msg;

    {
        HostReflectionGuard reflection_guard{};
        reflection_guard.register_types();

        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.headless = opts.headless;
        cfg.enable_renderer = true;
        cfg.enable_animation = false;
        cfg.enable_ai = true;
        cfg.enable_scripts = true;
        cfg.enable_particles = true;
        cfg.enable_ui = true;
        cfg.enable_audio = true;
        cfg.headless_audio = opts.headless;
        cfg.enable_job_system = true;
        cfg.auto_step_character_controllers = false;
        cfg.defer_input_begin_frame = true;
        cfg.width = opts.width;
        cfg.height = opts.height;
        cfg.pipeline_cache_dir = opts.cache_dir;
        cfg.enable_pipeline_cache = true;
        // A budget run has to draw every frame it is judged on.
        cfg.software_render_interval = opts.check_budget ? 1u : 12u;
        cfg.title = opts.p3_all
            ? "Solaris Vanguard: Orbital Bastion (P3 Edition)"
            : "Solaris Vanguard: Orbital Bastion";
        cfg.backend = opts.backend;
        cfg.device_selection = opts.gpu_selection;
        cfg.nextgen = opts.p3_all || (opts.upscaler_specified && opts.upscaler_enabled);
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
        if (!opts.no_plugin) {
            cfg.scene_path = arena_path;
            const std::filesystem::path pp = resolve_game_plugin(argv[0]);
            if (!pp.empty()) {
                cfg.plugin_paths.push_back(pp);
            }
        }

        // Entity handles & simulation state
        ecs::Entity mech_ent = ecs::Entity::null();
        ecs::Entity reactor_ent = ecs::Entity::null();
        ecs::Entity shield_ring_ent = ecs::Entity::null();
        ecs::Entity conduit_beacon_ent = ecs::Entity::null();
        ecs::Entity turret_base_w = ecs::Entity::null();
        ecs::Entity turret_barrel_w = ecs::Entity::null();
        ecs::Entity turret_base_e = ecs::Entity::null();
        ecs::Entity turret_barrel_e = ecs::Entity::null();
        ecs::Entity grapple_pylon_ent = ecs::Entity::null();
        ecs::Entity grapple_orb_ent = ecs::Entity::null();
        ecs::Entity railgun_slug_ent = ecs::Entity::null();
        ecs::Entity reactor_vfx_ent = ecs::Entity::null();
        ecs::Entity railgun_vfx_ent = ecs::Entity::null();
        ecs::Entity explosion_vfx_ent = ecs::Entity::null();

        physics::JointHandle hinge_w = physics::kInvalidJoint;
        physics::JointHandle hinge_e = physics::kInvalidJoint;
        physics::JointHandle tether_joint = physics::kInvalidJoint;
        Quat barrel_w_init_rot = Quat::identity();
        Quat barrel_e_init_rot = Quat::identity();

        physics::CharacterController cc;
        Vec3 mech_pos = Vec3::zero();
        float reactor_integrity = 100.0f;
        uint32_t current_wave = 1u;
        bool turret_w_deployed = false;
        bool turret_e_deployed = false;
        bool supply_pad_used = false;
        bool grapple_slung = false;
        bool pause_menu_open = false;
        bool pause_resume_clicked = false;
        uint64_t last_fire_tick = UINT64_MAX;
        uint64_t last_turret_salvo_tick = 0ULL;
        std::unordered_set<std::string> triggered_pads;
        std::vector<DroneRecord> drones;

        ThermalSystemState thermal_state{};
        TurretNetSystemState turret_net_state{};
        TetherSyncSystemState tether_sync_state{};

        audio::ClipId railgun_clip = 0u;
        audio::ClipId turret_clip = 0u;
        audio::ClipId grapple_clip = 0u;
        audio::ClipId explosion_clip = 0u;
        audio::ClipId victory_clip = 0u;

        // UI widget handles
        ui::UiNodeId hud_wave_lbl{};
        ui::UiNodeId hud_score_lbl{};
        ui::UiNodeId hud_status_lbl{};
        ui::UiNodeId hud_reactor_bar{};
        ui::UiNodeId hud_shield_bar{};
        ui::UiNodeId hud_heat_bar{};
        ui::UiNodeId sys_backend_lbl{};
        ui::UiNodeId sys_sched_lbl{};
        ui::UiNodeId sys_bp_lbl{};
        ui::UiNodeId pause_panel{};
        ui::UiNodeId pause_resume_btn{};
        ui::UiNodeId pause_save_btn{};
        ui::UiNodeId pause_quit_btn{};

        nav::NavMesh navmesh;
        nav::NavObstacleManager nav_obstacles;
        nav::CrowdManager crowd;
        network::DedicatedServer mp_server;
        bool mp_initialized = false;
        float mp_tick_accum = 0.0f;

        auto update_hud_widgets = [&](runtime::EngineRuntime& r) {
            if (r.ui_context() == nullptr) return;
            auto& tree = r.ui().tree();
            if (auto* n = tree.get(hud_wave_lbl)) {
                char buf[96]{};
                std::snprintf(buf, sizeof(buf), "WAVE %u/3  |  DRONES %u/6",
                              std::min(current_wave, 3u), drones_destroyed);
                n->text = buf;
            }
            if (auto* n = tree.get(hud_score_lbl)) {
                char buf[96]{};
                std::snprintf(buf, sizeof(buf), "TURRETS %u/2 | GRAPPLE %u | PTS %lld",
                              turrets_deployed, grapple_kills, static_cast<long long>(total_score));
                n->text = buf;
            }
            if (auto* n = tree.get(hud_status_lbl)) {
                if (victory) {
                    n->text = "ORBITAL BASTION SECURED";
                    n->style.text_color = ui::UiColor::from_rgba8(120, 255, 180, 255);
                } else if (grapple_kills == 0u && current_wave == 2u) {
                    n->text = "SLING GRAPPLE CAPACITOR AT WAVE 2";
                    n->style.text_color = ui::UiColor::from_rgba8(120, 238, 255, 255);
                } else {
                    n->text = "DEFEND SOLARIS REACTOR CORE";
                    n->style.text_color = ui::UiColor::from_rgba8(255, 214, 128, 255);
                }
            }
            if (auto* bar = tree.get(hud_reactor_bar)) {
                bar->value = std::clamp(reactor_integrity / 100.0f, 0.0f, 1.0f);
            }
            if (auto* bar = tree.get(hud_shield_bar)) {
                bar->value = std::clamp(thermal_state.last_shield / 100.0f, 0.0f, 1.0f);
            }
            if (auto* bar = tree.get(hud_heat_bar)) {
                bar->value = std::clamp(thermal_state.last_heat / 100.0f, 0.0f, 1.0f);
            }
            if (auto* n = tree.get(sys_backend_lbl)) {
                n->text = "RHI: " + active_backend_name + (opts.p3_all ? " (P3)" : "");
            }
            if (auto* n = tree.get(sys_sched_lbl)) {
                char buf[96]{};
                std::snprintf(buf, sizeof(buf), "SCHED WAVE W=%u | REFL=%u",
                              parallel_wave_width, reflected_components);
                n->text = buf;
            }
            if (auto* n = tree.get(sys_bp_lbl)) {
                if (blueprint_unlocked) {
                    n->text = "REACTOR BP: OVERDRIVE 100%";
                    n->style.text_color = ui::UiColor::from_rgba8(125, 255, 180, 255);
                } else {
                    char buf[64]{};
                    std::snprintf(buf, sizeof(buf), "REACTOR BP: CHARGING %d%%",
                                  static_cast<int>(std::clamp(blueprint_overcharge * 100.0f, 0.0f, 100.0f)));
                    n->text = buf;
                }
            }
        };

        auto build_ui_overlay = [&](runtime::EngineRuntime& r) {
            if (r.ui_context() == nullptr) return;
            r.ui().clear_widgets();
            auto& tree = r.ui().tree();

            // Compact top-left Tactical Bastion HUD (clean & non-overlapping even at 640x360!)
            const auto left_panel = tree.create_panel("SolarisHud");
            if (auto* n = tree.get(left_panel)) {
                n->layout.anchor_min = {0.0f, 0.0f};
                n->layout.anchor_max = {0.0f, 0.0f};
                n->layout.offset_min = {10.0f, 10.0f};
                n->layout.size = {286.0f, 108.0f};
                n->layout.padding = ui::UiEdges::all(8.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 3.0f;
                n->style.bg_color = ui::UiColor::from_rgba8(10, 14, 24, 224);
                n->style.border_color = ui::UiColor::from_rgba8(255, 168, 48, 240);
                n->style.border_width = 2.0f;
            }
            const auto title = tree.create_label("HudTitle", "SOLARIS VANGUARD: BASTION", 12.0f, left_panel);
            if (auto* n = tree.get(title)) {
                n->style.text_color = ui::UiColor::from_rgba8(255, 206, 98, 255);
            }
            hud_wave_lbl = tree.create_label("HudWave", "WAVE 1/3  |  DRONES 0/6", 10.5f, left_panel);
            if (auto* n = tree.get(hud_wave_lbl)) {
                n->style.text_color = ui::UiColor::from_rgba8(140, 236, 255, 255);
            }
            hud_score_lbl = tree.create_label("HudScore", "TURRETS 0/2 | GRAPPLE 0 | PTS 0", 9.5f, left_panel);
            if (auto* n = tree.get(hud_score_lbl)) {
                n->style.text_color = ui::UiColor::from_rgba8(220, 232, 248, 255);
            }
            hud_status_lbl = tree.create_label("HudStatus", "DEFEND SOLARIS REACTOR CORE", 9.5f, left_panel);
            if (auto* n = tree.get(hud_status_lbl)) {
                n->style.text_color = ui::UiColor::from_rgba8(255, 214, 128, 255);
            }
            hud_reactor_bar = tree.create_progress_bar("HudReactorBar", 1.0f, left_panel);
            if (auto* n = tree.get(hud_reactor_bar)) {
                n->layout.size = {266.0f, 8.0f};
                n->style.fill_color = ui::UiColor::from_rgba8(255, 176, 48, 255);
            }
            hud_shield_bar = tree.create_progress_bar("HudShieldBar", 1.0f, left_panel);
            if (auto* n = tree.get(hud_shield_bar)) {
                n->layout.size = {266.0f, 7.0f};
                n->style.fill_color = ui::UiColor::from_rgba8(56, 212, 255, 255);
            }
            hud_heat_bar = tree.create_progress_bar("HudHeatBar", 0.0f, left_panel);
            if (auto* n = tree.get(hud_heat_bar)) {
                n->layout.size = {266.0f, 6.0f};
                n->style.fill_color = ui::UiColor::from_rgba8(255, 92, 54, 255);
            }

            // Compact top-right Systems Telemetry Panel
            const auto right_panel = tree.create_panel("SolarisSysHud");
            if (auto* n = tree.get(right_panel)) {
                n->layout.anchor_min = {1.0f, 0.0f};
                n->layout.anchor_max = {1.0f, 0.0f};
                n->layout.pivot = {1.0f, 0.0f};
                n->layout.offset_min = {-10.0f, 10.0f};
                n->layout.size = {232.0f, 76.0f};
                n->layout.padding = ui::UiEdges::all(8.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 3.0f;
                n->style.bg_color = ui::UiColor::from_rgba8(10, 14, 24, 224);
                n->style.border_color = ui::UiColor::from_rgba8(54, 216, 255, 235);
                n->style.border_width = 1.5f;
            }
            const auto rtitle = tree.create_label("SysTitle", "BASTION TELEMETRY", 10.5f, right_panel);
            if (auto* n = tree.get(rtitle)) {
                n->style.text_color = ui::UiColor::from_rgba8(120, 238, 255, 255);
            }
            sys_backend_lbl = tree.create_label("SysBackend", "RHI: auto", 9.5f, right_panel);
            sys_sched_lbl = tree.create_label("SysSched", "SCHED WAVE W=0 | REFL=0", 9.5f, right_panel);
            sys_bp_lbl = tree.create_label("SysBp", "REACTOR BP: CHARGING 0%", 9.5f, right_panel);
            for (ui::UiNodeId id : {sys_backend_lbl, sys_sched_lbl, sys_bp_lbl}) {
                if (auto* n = tree.get(id)) {
                    n->style.text_color = ui::UiColor::from_rgba8(205, 236, 255, 255);
                }
            }

            // Interactive Centered Pause Menu (hidden during play; controller focus + unscaled tween)
            pause_panel = tree.create_panel("PauseMenu");
            if (auto* n = tree.get(pause_panel)) {
                n->visible = false;
                n->layout.anchor_min = {0.5f, 0.5f};
                n->layout.anchor_max = {0.5f, 0.5f};
                n->layout.pivot = {0.5f, 0.5f};
                n->layout.size = {240.0f, 146.0f};
                n->layout.padding = ui::UiEdges::all(10.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 7.0f;
                n->layout.z_order = 10;
                n->style.bg_color = ui::UiColor::from_rgba8(14, 18, 32, 242);
                n->style.border_color = ui::UiColor::from_rgba8(255, 184, 62, 245);
                n->style.border_width = 2.0f;
            }
            const auto ptitle = tree.create_label("PauseTitle", "BASTION PAUSED", 14.0f, pause_panel);
            if (auto* n = tree.get(ptitle)) {
                n->style.text_color = ui::UiColor::from_rgba8(255, 214, 118, 255);
            }
            pause_resume_btn = tree.create_button("PauseResumeBtn", "Resume Defense", pause_panel);
            pause_save_btn = tree.create_button("PauseSaveBtn", "Save Bastion", pause_panel);
            pause_quit_btn = tree.create_button("PauseQuitBtn", "Abort", pause_panel);

            if (auto* b = tree.get(pause_resume_btn)) {
                b->layout.size = {216.0f, 26.0f};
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
                b->layout.size = {216.0f, 26.0f};
                b->neighbors.up = pause_resume_btn;
                b->neighbors.down = pause_quit_btn;
            }
            if (auto* b = tree.get(pause_quit_btn)) {
                b->layout.size = {216.0f, 26.0f};
                b->neighbors.up = pause_save_btn;
            }
            update_hud_widgets(r);
        };

        auto destroy_drone = [&](runtime::EngineRuntime& r, DroneRecord& d, bool via_grapple) {
            if (!d.alive) return;
            d.alive = false;
            d.hp = 0.0f;
            d.destroyed_by_grapple = via_grapple;
            ++drones_destroyed;
            if (via_grapple) {
                ++grapple_kills;
                total_score += 400;
            } else {
                total_score += 200;
            }

            Vec3 blast_pos = d.spawn_pos;
            if (d.entity.is_valid() && r.world().is_alive(d.entity)) {
                if (auto* tf = r.world().get<ecs::TransformComponent>(d.entity)) {
                    blast_pos = Vec3(tf->position);
                    tf->position = Float3{0.0f, -40.0f, -40.0f};
                    tf->dirty = true;
                }
            }
            if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                (void)r.record_gameplay_event(
                    runtime::GameplayEventCategory::CombatHit,
                    mech_ent,
                    via_grapple ? ("grapple_kill:" + d.name) : ("drone_destroyed:" + d.name),
                    via_grapple ? ("Grapple orb destroyed " + d.name) : ("Railgun/turret destroyed " + d.name),
                    via_grapple ? 400.0f : 200.0f,
                    d.entity,
                    blast_pos);
            }
            if (d.entity.is_valid() && r.world().is_alive(d.entity)) {
                if (auto* mr = r.world().get<ecs::MeshRendererComponent>(d.entity)) {
                    mr->visible = false;
                }
                if (auto* col = r.world().get<ecs::ColliderDescComponent>(d.entity)) {
                    col->collision_mask = 0u;
                }
                if (auto* rb = r.world().get<ecs::RigidBodyDescComponent>(d.entity);
                    rb && r.physics().is_valid_body(rb->body_handle)) {
                    r.physics().set_body_transform(rb->body_handle, Vec3(0.0f, -40.0f, -40.0f), Quat::identity());
                    r.physics().set_collision_filter(rb->body_handle, 16u, 0u);
                }
            }
            if (explosion_vfx_ent.is_valid() && r.world().is_alive(explosion_vfx_ent)) {
                if (auto* etf = r.world().get<ecs::TransformComponent>(explosion_vfx_ent)) {
                    etf->position = blast_pos.to_float3();
                    etf->dirty = true;
                }
                r.trigger_particle_burst(explosion_vfx_ent, 42u);
            }
            if (r.audio() && r.audio()->is_initialized() && explosion_clip != 0u) {
                const auto vh = r.audio()->play_clip(
                    explosion_clip, 0.85f, via_grapple ? 0.88f : 1.05f,
                    false, true, blast_pos, Vec3::zero(), 1.0f, 36.0f);
                if (vh != audio::kInvalidVoice) ++audio_voices;
            }

            // Recompute wave clear progression
            uint32_t cleared = 0u;
            for (uint32_t w = 1u; w <= 3u; ++w) {
                bool any_alive = false;
                bool any_in_wave = false;
                for (const DroneRecord& rec : drones) {
                    if (rec.wave == w) {
                        any_in_wave = true;
                        if (rec.alive) any_alive = true;
                    }
                }
                if (any_in_wave && !any_alive) {
                    ++cleared;
                } else {
                    break;
                }
            }
            waves_cleared = cleared;
            current_wave = std::min(3u, waves_cleared + 1u);
            if (waves_cleared >= 3u && !victory) {
                victory = true;
                total_score += 750;
                if (reactor_vfx_ent.is_valid()) {
                    r.trigger_particle_burst(reactor_vfx_ent, 64u);
                }
                if (r.audio() && r.audio()->is_initialized() && victory_clip != 0u) {
                    const auto vh = r.audio()->play_clip(
                        victory_clip, 0.90f, 1.0f, false, true, Vec3(0.0f, 2.0f, 0.0f), Vec3::zero(), 1.0f, 45.0f);
                    if (vh != audio::kInvalidVoice) ++audio_voices;
                }
            }
            update_hud_widgets(r);
        };

        auto rebuild_nav_and_crowd = [&](runtime::EngineRuntime& r) {
            r.set_crowd_manager(nullptr);
            crowd.clear();
            nav_obstacles.clear();
            navmesh.clear();

            const nav::NavGeometryInput nav_geom = nav::collect_nav_geometry(r.world(), r.assets(), true);
            nav::NavMeshConfig ncfg{};
            ncfg.cell_size = 0.5f;
            ncfg.cell_height = 0.2f;
            ncfg.agent_radius = 0.42f;
            ncfg.agent_height = 1.6f;
            ncfg.max_slope_deg = 45.0f;
            ncfg.max_climb_height = 0.45f;
            ncfg.tile_size_cells = 16;
            ncfg.bounds_min = Float3{-12.0f, -2.0f, -10.0f};
            ncfg.bounds_max = Float3{12.0f, 8.0f, 10.0f};

            if (auto st = navmesh.build(nav_geom, ncfg); st) {
                const Vec3 probe_a(-2.4f, 0.0f, -4.4f);
                const Vec3 probe_b(-2.4f, 0.0f, -0.6f);
                float straight_len = 0.0f;
                if (auto p0 = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b); p0 && p0->complete) {
                    straight_len = p0->total_length;
                }
                (void)nav_obstacles.sync_from_ecs(navmesh, r.world());
                nav_polys = navmesh.total_poly_count();
                if (auto p1 = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b); p1 && p1->complete) {
                    nav_detour = (straight_len > 1.0f && p1->total_length > straight_len + 0.15f);
                }

                crowd.init(&navmesh, 24u);
                r.set_crowd_manager(&crowd);
                for (DroneRecord& d : drones) {
                    if (!d.entity.is_valid() || !r.world().is_alive(d.entity)) continue;
                    auto* nac = r.world().get<ecs::NavAgentComponent>(d.entity);
                    const auto* tf = r.world().get<ecs::TransformComponent>(d.entity);
                    if (!nac || !tf || !nac->enabled) continue;
                    nav::CrowdAgentParams ap{};
                    ap.radius = nac->radius;
                    ap.height = nac->height;
                    ap.max_speed = nac->max_speed;
                    ap.max_acceleration = nac->max_acceleration;
                    const Vec3 sp(tf->position.x, 0.0f, tf->position.z);
                    if (auto ah = crowd.add_agent(sp, ap, d.entity); ah) {
                        nac->agent_handle = *ah;
                        d.crowd_handle = *ah;
                        if (nac->has_target) {
                            (void)crowd.set_agent_target(*ah, Vec3(nac->target));
                        }
                        if (r.ai() && r.ai()->has_agent(d.entity)) {
                            r.ai()->set_agent_crowd_handle(d.entity, *ah);
                        }
                    }
                }
                crowd_agents = crowd.active_agent_count();
            }
        };

        auto bind_active_scene = [&](runtime::EngineRuntime& r) {
            mech_ent = ecs::Entity::null();
            reactor_ent = ecs::Entity::null();
            shield_ring_ent = ecs::Entity::null();
            conduit_beacon_ent = ecs::Entity::null();
            turret_base_w = ecs::Entity::null();
            turret_barrel_w = ecs::Entity::null();
            turret_base_e = ecs::Entity::null();
            turret_barrel_e = ecs::Entity::null();
            grapple_pylon_ent = ecs::Entity::null();
            grapple_orb_ent = ecs::Entity::null();
            railgun_slug_ent = ecs::Entity::null();
            reactor_vfx_ent = ecs::Entity::null();
            railgun_vfx_ent = ecs::Entity::null();
            explosion_vfx_ent = ecs::Entity::null();
            hinge_w = physics::kInvalidJoint;
            hinge_e = physics::kInvalidJoint;
            tether_joint = physics::kInvalidJoint;
            drones.clear();

            auto find_ent = [&](const char* name) -> ecs::Entity {
                if (auto it = r.entity_map().entities.find(name); it != r.entity_map().entities.end()) {
                    return it->second;
                }
                return ecs::Entity::null();
            };

            mech_ent = find_ent("VanguardMech");
            reactor_ent = find_ent("ReactorCore");
            shield_ring_ent = find_ent("ReactorShieldRing");
            conduit_beacon_ent = find_ent("ConduitBeacon");
            turret_base_w = find_ent("TurretBase_W");
            turret_barrel_w = find_ent("TurretBarrel_W");
            turret_base_e = find_ent("TurretBase_E");
            turret_barrel_e = find_ent("TurretBarrel_E");
            grapple_pylon_ent = find_ent("GrapplePylon");
            grapple_orb_ent = find_ent("GrappleCapacitorOrb");
            railgun_slug_ent = find_ent("RailgunSlug");
            reactor_vfx_ent = find_ent("ReactorCoreVfx");
            railgun_vfx_ent = find_ent("RailgunBurstVfx");
            explosion_vfx_ent = find_ent("ExplosionVfx");

            if (mech_ent.is_valid() && r.world().is_alive(mech_ent)) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(mech_ent)) {
                    mech_pos = Vec3(tf->position);
                }
                if (const auto* comp = r.world().get<ecs::CharacterControllerComponent>(mech_ent)) {
                    cc.configure(physics::CharacterControllerDesc::from_component(*comp, mech_ent));
                    cc.set_position(mech_pos);
                }
                // Attach custom host reflected ECS component & exercise dynamic TypeRegistry reflection!
                r.world().add_component<VanguardWeaponLoadout>(mech_ent, VanguardWeaponLoadout{});
                if (auto desc = ecs::TypeRegistry::instance().find_by_name("VanguardWeaponLoadout")) {
                    if (auto* loadout = r.world().get<VanguardWeaponLoadout>(mech_ent)) {
                        if (const auto* prop = desc->find_property("ammo_cells"); prop && prop->setter && prop->getter) {
                            const auto set_st = prop->setter(loadout, ecs::PropertyValue::make_uint32(32u));
                            const auto get_st = prop->getter(loadout);
                            reflection_roundtrip_ok =
                                set_st.has_value() && get_st.has_value() && get_st->as_uint32() == 32u;
                        }
                    }
                }
            }
            if (reactor_ent.is_valid() && r.world().is_alive(reactor_ent)) {
                r.world().add_component<BastionWaveDirective>(reactor_ent, BastionWaveDirective{});
            }

            if (turret_barrel_w.is_valid()) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(turret_barrel_w)) {
                    barrel_w_init_rot = tf->rotation;
                }
            }
            if (turret_barrel_e.is_valid()) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(turret_barrel_e)) {
                    barrel_e_init_rot = tf->rotation;
                }
            }

            // Collect 6 Raider Drones across Waves 1..3
            struct DroneSpec { const char* name; uint32_t wave; float hp; };
            const std::array<DroneSpec, 6> kDroneSpecs = {{
                {"Drone_W1_A", 1u, 100.0f},
                {"Drone_W1_B", 1u, 100.0f},
                {"Drone_W2_A", 2u, 120.0f},
                {"Drone_W2_B", 2u, 100.0f},
                {"Drone_W3_A", 3u, 140.0f},
                {"Drone_W3_B", 3u, 140.0f},
            }};
            for (const DroneSpec& ds : kDroneSpecs) {
                const ecs::Entity e = find_ent(ds.name);
                if (!e.is_valid() || !r.world().is_alive(e)) continue;
                DroneRecord rec{};
                rec.name = ds.name;
                rec.wave = ds.wave;
                rec.entity = e;
                rec.hp = ds.hp;
                if (const auto* tf = r.world().get<ecs::TransformComponent>(e)) {
                    rec.visual_y = tf->position.y;
                    rec.spawn_pos = Vec3(tf->position);
                }
                drones.push_back(std::move(rec));
            }

            // P3 Scene Enrichment (--p3-all): Orbital Spire Monoliths + XPBD Pennants + Physical Orbital Sky!
            if (opts.p3_all) {
                if (auto mono_id = r.assets().load_mesh("proc://monolith"); mono_id.has_value()) {
                    struct MonoDef { const char* name; Float3 pos; Float4 col; };
                    const MonoDef monos[2] = {
                        {"OrbitalSpire_W", {-6.4f, 0.0f, -6.2f}, {0.32f, 0.42f, 0.56f, 1.0f}},
                        {"OrbitalSpire_E", { 6.4f, 0.0f, -6.2f}, {0.48f, 0.36f, 0.24f, 1.0f}},
                    };
                    for (const auto& m : monos) {
                        const ecs::Entity me = r.world().create_entity();
                        ecs::NameComponent nc{}; nc.set_name(m.name);
                        r.world().add_component(me, nc);
                        r.world().add_component(me, ecs::TransformComponent{
                            .position = m.pos, .scale = {0.72f, 0.85f, 0.72f}, .dirty = true
                        });
                        r.world().add_component(me, ecs::MeshRendererComponent{
                            .mesh_asset_id = *mono_id,
                            .bounds_min = {-1.0f, 0.0f, -1.0f},
                            .bounds_max = { 1.0f, 4.4f,  1.0f},
                            .visible = true,
                            .cast_shadows = true
                        });
                        r.world().add_component(me, ecs::MaterialComponent{
                            .base_color = m.col, .metallic = 0.65f, .roughness = 0.28f
                        });
                    }
                }
                // XPBD Bastion Pennant Cloth
                {
                    const ecs::Entity pen = r.world().create_entity();
                    ecs::NameComponent pnc{}; pnc.set_name("BastionPennant");
                    r.world().add_component(pen, pnc);
                    r.world().add_component(pen, ecs::TransformComponent{.position = {-7.2f, 4.8f, -6.2f}, .dirty = true});
                    ecs::ClothComponent cl{};
                    cl.cols = 10u;
                    cl.rows = 14u;
                    cl.width = 1.25f;
                    cl.bottom_width = 1.25f;
                    cl.height = 2.4f;
                    cl.pin_mode = 0u;
                    cl.wind_velocity = {2.4f, -0.3f, 2.8f};
                    cl.wind_turbulence = 1.3f;
                    cl.use_gpu_compute = true;
                    r.world().add_component(pen, cl);
                    r.world().add_component(pen, ecs::MaterialComponent{
                        .base_color = {0.98f, 0.56f, 0.12f, 1.0f}, .metallic = 0.12f, .roughness = 0.42f,
                        .sheen = 0.90f, .sheen_color = {1.0f, 0.90f, 0.65f}
                    });
                }
                // High-Altitude Orbital Sunset Atmosphere & Volumetric Clouds
                {
                    const ecs::Entity sky = r.world().create_entity();
                    ecs::NameComponent snc{}; snc.set_name("SolarisAtmosphere");
                    r.world().add_component(sky, snc);
                    r.world().add_component(sky, ecs::TransformComponent{});
                    ecs::AtmosphereComponent ac{};
                    ac.sun_elevation_deg = 12.5f;
                    ac.sun_azimuth_deg = 155.0f;
                    ac.sun_illuminance = 19.0f;
                    ac.aerial_perspective_strength = 1.0f;
                    ac.multi_scattering_factor = 1.0f;
                    ac.drive_directional_sun = true;
                    ac.enabled = true;
                    r.world().add_component(sky, ac);
                    ecs::VolumetricCloudComponent vc{};
                    vc.altitude_bottom_m = 1600.0f;
                    vc.altitude_top_m = 4200.0f;
                    vc.coverage = 0.44f;
                    vc.density = 0.038f;
                    vc.wind_velocity = {22.0f, 0.0f, 14.0f};
                    vc.enabled = true;
                    r.world().add_component(sky, vc);
                }
                ecs::propagate_transforms(r.world());
            }

            // Count local lights
            local_lights = 0u;
            r.world().each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { ++local_lights; });
            r.world().each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { ++local_lights; });
            r.world().each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { ++local_lights; });

            // Create 2 real HingeJoints (West & East Turret Barrels) + 1 real DistanceJoint (Grapple Tether!)
            auto attach_turret_hinge = [&](ecs::Entity base_e, ecs::Entity barrel_e) -> physics::JointHandle {
                if (!base_e.is_valid() || !barrel_e.is_valid()) return physics::kInvalidJoint;
                const auto* rbb = r.world().get<ecs::RigidBodyDescComponent>(base_e);
                const auto* rbr = r.world().get<ecs::RigidBodyDescComponent>(barrel_e);
                if (!rbb || !rbr ||
                    !r.physics().is_valid_body(rbb->body_handle) ||
                    !r.physics().is_valid_body(rbr->body_handle)) {
                    return physics::kInvalidJoint;
                }
                physics::JointDesc jd{};
                jd.type = physics::JointType::Hinge;
                jd.body_a = rbr->body_handle;
                jd.body_b = rbb->body_handle;
                jd.local_anchor_a = Vec3(0.0f, 0.0f, 0.55f);
                jd.local_anchor_b = Vec3(0.0f, 1.0f, 0.0f);
                jd.local_axis_a = Vec3(0.0f, 1.0f, 0.0f);
                jd.local_axis_b = Vec3(0.0f, 1.0f, 0.0f);
                jd.enable_limits = true;
                jd.lower_limit = -1.25f;
                jd.upper_limit = 1.25f;
                jd.damping = 0.08f;
                return r.physics().create_joint(jd);
            };
            hinge_w = attach_turret_hinge(turret_base_w, turret_barrel_w);
            hinge_e = attach_turret_hinge(turret_base_e, turret_barrel_e);

            if (grapple_pylon_ent.is_valid() && grapple_orb_ent.is_valid()) {
                const auto* rbp = r.world().get<ecs::RigidBodyDescComponent>(grapple_pylon_ent);
                const auto* rbo = r.world().get<ecs::RigidBodyDescComponent>(grapple_orb_ent);
                if (rbp && rbo &&
                    r.physics().is_valid_body(rbp->body_handle) &&
                    r.physics().is_valid_body(rbo->body_handle)) {
                    physics::JointDesc jd{};
                    jd.type = physics::JointType::Distance;
                    jd.body_a = rbo->body_handle;
                    jd.body_b = rbp->body_handle;
                    jd.local_anchor_a = Vec3(0.0f, 0.0f, 0.0f);
                    jd.local_anchor_b = Vec3(0.0f, -0.63f, 0.0f);
                    jd.rest_length = 2.0f;
                    jd.enable_limits = true;
                    jd.min_distance = 1.75f;
                    jd.max_distance = 2.15f;
                    jd.damping = 0.06f;
                    tether_joint = r.physics().create_joint(jd);
                    grapple_tether_active = (tether_joint != physics::kInvalidJoint);
                }
            }

            // Physics collision callback for Grapple Capacitor Orb & CCD Railgun Slug hits!
            r.physics().set_collision_callback([&](const physics::ContactEvent& ev) {
                if (ev.type != physics::ContactEventType::Enter) return;
                const bool has_orb = (ev.entity_a == grapple_orb_ent || ev.entity_b == grapple_orb_ent);
                const bool has_slug = (ev.entity_a == railgun_slug_ent || ev.entity_b == railgun_slug_ent);
                if (!has_orb && !has_slug) return;
                const ecs::Entity other = (ev.entity_a == grapple_orb_ent || ev.entity_a == railgun_slug_ent)
                    ? ev.entity_b : ev.entity_a;
                for (DroneRecord& d : drones) {
                    if (d.entity == other && d.alive) {
                        if (has_orb && grapple_slung) {
                            destroy_drone(r, d, true);
                        } else if (has_slug) {
                            ++ccd_slug_hits;
                            if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                                (void)r.record_gameplay_event(
                                    runtime::GameplayEventCategory::CombatHit,
                                    railgun_slug_ent,
                                    "ccd_slug_hit:" + d.name,
                                    "CCD slug struck " + d.name,
                                    ev.impulse,
                                    d.entity,
                                    ev.point);
                            }
                        }
                        break;
                    }
                }
            });

            // Trigger callback on VanguardMech CharacterController (Turret Pads + Ammo Supply Pad!)
            cc.set_trigger_callback([&](const physics::ContactEvent& ev) {
                if (ev.type != physics::ContactEventType::Enter) return;
                const ecs::Entity trig = (ev.entity_a == mech_ent) ? ev.entity_b : ev.entity_a;
                if (!trig.is_valid() || !r.world().is_alive(trig)) return;
                const auto* nc = r.world().get<ecs::NameComponent>(trig);
                if (!nc) return;
                const std::string tname(nc->name);
                if (!triggered_pads.insert(tname).second) return;

                ++triggers_fired;
                if (r.is_gameplay_debugger_enabled()) [[unlikely]] {
                    (void)r.record_gameplay_event(
                        runtime::GameplayEventCategory::Trigger,
                        mech_ent,
                        "pad_triggered:" + tname,
                        "Activated " + tname,
                        static_cast<float>(triggers_fired),
                        trig,
                        mech_pos);
                }
                if (tname == "TurretPadW_Trigger" && !turret_w_deployed) {
                    turret_w_deployed = true;
                    ++turrets_deployed;
                    total_score += 150;
                    if (auto* rb = r.world().get<ecs::RigidBodyDescComponent>(turret_barrel_w);
                        rb && r.physics().is_valid_body(rb->body_handle)) {
                        r.physics().wake_body(rb->body_handle);
                        r.physics().set_angular_velocity(rb->body_handle, Vec3(0.0f, 3.2f, 0.0f));
                    }
                } else if (tname == "TurretPadE_Trigger" && !turret_e_deployed) {
                    turret_e_deployed = true;
                    ++turrets_deployed;
                    total_score += 150;
                    if (auto* rb = r.world().get<ecs::RigidBodyDescComponent>(turret_barrel_e);
                        rb && r.physics().is_valid_body(rb->body_handle)) {
                        r.physics().wake_body(rb->body_handle);
                        r.physics().set_angular_velocity(rb->body_handle, Vec3(0.0f, -3.2f, 0.0f));
                    }
                } else if (tname == "AmmoSupply_Trigger" && !supply_pad_used) {
                    supply_pad_used = true;
                    if (auto* wl = r.world().get<VanguardWeaponLoadout>(mech_ent)) {
                        wl->railgun_heat = 0.0f;
                        wl->shield_charge = 100.0f;
                        wl->ammo_cells += 16u;
                    }
                    total_score += 100;
                }
                if (r.audio() && r.audio()->is_initialized() && turret_clip != 0u) {
                    const auto vh = r.audio()->play_clip(
                        turret_clip, 0.75f, 1.0f, false, true, mech_pos, Vec3::zero(), 1.0f, 30.0f);
                    if (vh != audio::kInvalidVoice) ++audio_voices;
                }
                update_hud_widgets(r);
            });

            // Register spatial 3D procedural SFX clips
            if (r.audio() && r.audio()->is_initialized() && railgun_clip == 0u) {
                railgun_clip = r.audio()->register_clip("proc://solaris_railgun", make_synth_sfx(920.0f, 180.0f, 0.18f, 14.0f));
                turret_clip = r.audio()->register_clip("proc://solaris_turret", make_synth_sfx(420.0f, 240.0f, 0.14f, 16.0f));
                grapple_clip = r.audio()->register_clip("proc://solaris_grapple", make_synth_sfx(280.0f, 760.0f, 0.22f, 9.0f));
                explosion_clip = r.audio()->register_clip("proc://solaris_explosion", make_synth_sfx(150.0f, 45.0f, 0.30f, 8.0f));
                victory_clip = r.audio()->register_clip("proc://solaris_victory", make_synth_sfx(520.0f, 1040.0f, 0.36f, 5.5f));
            }

            rebuild_nav_and_crowd(r);
            build_ui_overlay(r);
        };

        auto load_game_scene = [&](runtime::EngineRuntime& r, const std::filesystem::path& spath) -> Status {
            Status st{};
            if (!opts.no_plugin) {
                st = r.load_scene_transactional(spath, runtime::SceneTransitionMode::ReplaceWorld);
            } else {
                auto doc_res = scene::load_stscene(spath);
                if (!doc_res) return std::unexpected(doc_res.error());
                scene::SceneDocument doc = std::move(*doc_res);
                for (scene::SceneEntity& se : doc.entities) {
                    se.material_graph_uri.clear();
                }
                st = r.load_scene_document_transactional(
                    doc, spath.parent_path(), runtime::SceneTransitionMode::ReplaceWorld);
            }
            if (st) {
                (void)r.prewarm_scene_pipelines(true, 0u);
            }
            return st;
        };

        runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = bind_active_scene;

        if (opts.headless) {
            // Schedule deterministic tactical defense inputs per exact 1-based fixed tick via the
            // runtime pre-tick hook (100% immune to 30/60/120/240 FPS and odd/even tick parity;
            // automatically skipped during active replay playback).
            hooks.on_before_fixed_tick = [&](runtime::EngineRuntime& r, uint64_t tick, float /*fixed_dt*/) {
                const bool go_north = (tick >= 3ULL && tick <= 26ULL);    // Deploy West Turret Pad
                const bool go_east = (tick >= 31ULL && tick <= 102ULL);   // Cross Ammo Pad -> Deploy East Turret Pad
                const bool go_west = (tick >= 113ULL && tick <= 146ULL);  // Reposition to Bastion Center
                const bool go_south = (tick >= 123ULL && tick <= 144ULL);
                bool fire_gun =
                    (tick == 17ULL) || (tick == 29ULL) ||
                    (tick == 97ULL) || (tick == 119ULL) ||
                    (tick == 135ULL) || (tick == 151ULL);
                bool fire_grapple = (tick == 69ULL);
                if (opts.debug_fault_tick > 0ULL && tick == opts.debug_fault_tick) {
                    fire_grapple = false;
                    fire_gun = false;
                }

                r.input().inject_action(platform::ActionId::MoveForward, go_north);
                r.input().inject_action(platform::ActionId::MoveBackward, go_south);
                r.input().inject_action(platform::ActionId::MoveRight, go_east);
                r.input().inject_action(platform::ActionId::MoveLeft, go_west);
                r.input().inject_action(platform::ActionId::Fire, fire_gun);
                r.input().inject_action(platform::ActionId::Jump, fire_grapple);
            };
        }

        hooks.on_fixed_update = [&](runtime::EngineRuntime& r, float fixed_dt) {
            const uint64_t tick = r.clock().fixed_tick();

            // 0. Step sharded DedicatedServer (--multiplayer-test) under network impairment profile at 20 Hz
            if (opts.multiplayer_test) {
                if (!mp_initialized) {
                    network::DedicatedServerConfig mcfg{};
                    mcfg.use_udp = false;
                    mcfg.shard_count = 4u;
                    mcfg.max_clients = 32u;
                    mcfg.tick_rate_hz = 20.0f;
                    mcfg.client_budget_kbps = 64.0;
                    mcfg.loopback_bot_count = 12u;
                    mcfg.extra_world_entities = 48u;
                    mcfg.worker_threads = 2u;
                    mcfg.heartbeat_timeout_sec = 6.0;
                    if (opts.net_profile != network::NetworkImpairmentPreset::None) {
                        mcfg.impairment_profile =
                            network::make_impairment_profile(opts.net_profile, 0x501A2157ULL);
                        if (mcfg.impairment_profile.blackout_duration_sec > 0.0) {
                            mcfg.heartbeat_timeout_sec = std::max(
                                mcfg.heartbeat_timeout_sec,
                                mcfg.impairment_profile.blackout_duration_sec + 3.0);
                        }
                    }
                    if (mp_server.init(mcfg).has_value()) {
                        mp_server.run_ticks(12u);
                        mp_initialized = true;
                    }
                }
                if (mp_server.is_running()) {
                    mp_tick_accum += fixed_dt;
                    constexpr float kMpStep = 0.05f;
                    while (mp_tick_accum >= kMpStep) {
                        mp_server.tick(static_cast<double>(kMpStep));
                        mp_tick_accum -= kMpStep;
                    }
                }
            }

            // 1. Rotate central ReactorShieldRing smoothly
            if (shield_ring_ent.is_valid() && r.world().is_alive(shield_ring_ent)) {
                if (auto* tf = r.world().get<ecs::TransformComponent>(shield_ring_ent)) {
                    const float angle = static_cast<float>(tick) * fixed_dt * 1.4f;
                    tf->rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), angle) *
                                   Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), 0.35f);
                    tf->dirty = true;
                }
            }

            // 2. Drive VanguardMech CharacterController from FixedStepInputBuffer
            float move_x = 0.0f;
            float move_z = 0.0f;
            if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) move_x += 1.0f;
            if (r.input_buffer().is_pressed(platform::ActionId::MoveLeft))  move_x -= 1.0f;
            if (r.input_buffer().is_pressed(platform::ActionId::MoveForward))  move_z -= 1.0f;
            if (r.input_buffer().is_pressed(platform::ActionId::MoveBackward)) move_z += 1.0f;

            Vec3 move_vel(0.0f, -6.5f, 0.0f);
            const float mag = std::sqrt(move_x * move_x + move_z * move_z);
            if (mag > 0.01f) {
                const float inv = 1.0f / mag;
                move_vel.x = move_x * inv * 6.8f;
                move_vel.z = move_z * inv * 6.8f;
            }
            if (mech_ent.is_valid() && r.world().is_alive(mech_ent)) {
                const auto mres = cc.move(r.physics(), move_vel, fixed_dt);
                mech_pos = mres.final_pos;
                if (auto* tf = r.world().get<ecs::TransformComponent>(mech_ent)) {
                    tf->position = mech_pos.to_float3();
                    // Aim VanguardMech toward the nearest alive active-wave Raider Drone
                    Vec3 aim_target(0.0f, 1.0f, -4.0f);
                    float best_d2 = 1e9f;
                    for (const DroneRecord& d : drones) {
                        if (!d.alive || d.wave > current_wave) continue;
                        if (const auto* dtf = r.world().get<ecs::TransformComponent>(d.entity)) {
                            const Vec3 dp(dtf->position);
                            const float d2 = length_sq(dp - mech_pos);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                aim_target = dp;
                            }
                        }
                    }
                    const Vec3 to_t = aim_target - mech_pos;
                    if (to_t.x * to_t.x + to_t.z * to_t.z > 0.01f) {
                        const float yaw = std::atan2(-to_t.x, -to_t.z);
                        tf->rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), yaw);
                    }
                    tf->dirty = true;
                    if (auto* comp = r.world().get<ecs::CharacterControllerComponent>(mech_ent)) {
                        cc.sync_to_ecs(*tf, *comp);
                    }
                }
            }

            // 3. Railgun Fire: Physics Raycast + High-Speed CCD Plasma Slug!
            const bool fire_pressed =
                r.input_buffer().just_pressed(platform::ActionId::Fire) ||
                r.input_buffer().is_pressed(platform::ActionId::Fire);
            if (fire_pressed && (last_fire_tick == UINT64_MAX || tick >= last_fire_tick + 8ULL)) {
                last_fire_tick = tick;
                DroneRecord* target = nullptr;
                float best_d2 = 1e9f;
                for (DroneRecord& d : drones) {
                    if (!d.alive || d.wave > current_wave) continue;
                    // Leave Drone_W2_A for the Grapple Tether Sling when grapple hasn't killed yet!
                    if (d.name == "Drone_W2_A" && grapple_kills == 0u) continue;
                    if (const auto* dtf = r.world().get<ecs::TransformComponent>(d.entity)) {
                        const float d2 = length_sq(Vec3(dtf->position) - mech_pos);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            target = &d;
                        }
                    }
                }
                if (target && target->entity.is_valid()) {
                    const auto* dtf = r.world().get<ecs::TransformComponent>(target->entity);
                    if (dtf) {
                        const Vec3 target_pos(dtf->position);
                        const Vec3 muzzle(mech_pos.x, target_pos.y, mech_pos.z);
                        const Vec3 aim_dir = normalize(target_pos - muzzle);

                        // Launch real CCD RailgunSlug along the aim vector
                        if (railgun_slug_ent.is_valid() && r.world().is_alive(railgun_slug_ent)) {
                            if (const auto* srb = r.world().get<ecs::RigidBodyDescComponent>(railgun_slug_ent);
                                srb && r.physics().is_valid_body(srb->body_handle)) {
                                const Vec3 spawn_p = muzzle + aim_dir * 0.85f;
                                r.physics().set_body_transform(srb->body_handle, spawn_p, Quat::identity());
                                r.physics().wake_body(srb->body_handle);
                                r.physics().set_linear_velocity(srb->body_handle, aim_dir * 38.0f);
                            }
                        }

                        // Real PhysicsWorld Raycast filtered to Raider Drone collision layer (16)
                        physics::QueryFilter qf{};
                        qf.layer_mask = 16u;
                        const physics::RaycastHit hit = r.physics().raycast(muzzle, aim_dir, 40.0f, qf);
                        if (hit.hit) {
                            ++raycast_hits;
                            if (auto* wl = r.world().get<VanguardWeaponLoadout>(mech_ent)) {
                                wl->railgun_heat = std::min(100.0f, wl->railgun_heat + 22.0f);
                                if (wl->ammo_cells > 0u) --wl->ammo_cells;
                            }
                            if (railgun_vfx_ent.is_valid() && r.world().is_alive(railgun_vfx_ent)) {
                                if (auto* rtf = r.world().get<ecs::TransformComponent>(railgun_vfx_ent)) {
                                    rtf->position = muzzle.to_float3();
                                    rtf->dirty = true;
                                }
                                r.trigger_particle_burst(railgun_vfx_ent, 28u);
                            }
                            if (r.audio() && r.audio()->is_initialized() && railgun_clip != 0u) {
                                const auto vh = r.audio()->play_clip(
                                    railgun_clip, 0.80f, 1.0f, false, true, muzzle, Vec3::zero(), 1.0f, 35.0f);
                                if (vh != audio::kInvalidVoice) ++audio_voices;
                            }
                            if (r.ai()) {
                                (void)r.ai()->report_sound_stimulus(muzzle, 0.95f, mech_ent, "railgun_shot", 0u);
                            }
                            for (DroneRecord& d : drones) {
                                if (d.entity == hit.entity && d.alive) {
                                    d.hp -= 120.0f;
                                    if (d.hp <= 0.0f) {
                                        destroy_drone(r, d, false);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // 4. Grapple Tether Sling Activation (ActionId::Jump -> impulse on DistanceJoint Capacitor Orb!)
            if (!grapple_slung &&
                (r.input_buffer().just_pressed(platform::ActionId::Jump) ||
                 r.input_buffer().is_pressed(platform::ActionId::Jump))) {
                if (grapple_orb_ent.is_valid() && r.world().is_alive(grapple_orb_ent)) {
                    if (const auto* orb_rb = r.world().get<ecs::RigidBodyDescComponent>(grapple_orb_ent);
                        orb_rb && r.physics().is_valid_body(orb_rb->body_handle)) {
                        r.physics().wake_body(orb_rb->body_handle);
                        // Tangential impulse whips the DistanceJoint-tethered orb in an arc into Drone_W2_A!
                        r.physics().set_linear_velocity(orb_rb->body_handle, Vec3(1.5f, 0.4f, -15.5f));
                        grapple_slung = true;
                        if (r.audio() && r.audio()->is_initialized() && grapple_clip != 0u) {
                            const auto vh = r.audio()->play_clip(
                                grapple_clip, 0.85f, 1.0f, false, true, Vec3(2.4f, 1.2f, -0.4f), Vec3::zero(), 1.0f, 35.0f);
                            if (vh != audio::kInvalidVoice) ++audio_voices;
                        }
                    }
                }
            }

            // 5. Deployed HingeJoint Auto-Turrets actively rotate & provide covering fire!
            if (turret_w_deployed && turret_barrel_w.is_valid() && r.world().is_alive(turret_barrel_w)) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(turret_barrel_w)) {
                    const float dot = std::abs(
                        tf->rotation.x * barrel_w_init_rot.x +
                        tf->rotation.y * barrel_w_init_rot.y +
                        tf->rotation.z * barrel_w_init_rot.z +
                        tf->rotation.w * barrel_w_init_rot.w);
                    if (dot < 0.999f) turret_hinges_rotated = true;
                }
                if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(turret_barrel_w);
                    rb && r.physics().is_valid_body(rb->body_handle) && (tick % 20ULL) == 0ULL) {
                    r.physics().wake_body(rb->body_handle);
                    r.physics().set_angular_velocity(rb->body_handle, Vec3(0.0f, (tick % 40ULL == 0ULL) ? 2.4f : -2.4f, 0.0f));
                }
            }
            if (turret_e_deployed && turret_barrel_e.is_valid() && r.world().is_alive(turret_barrel_e)) {
                if (const auto* tf = r.world().get<ecs::TransformComponent>(turret_barrel_e)) {
                    const float dot = std::abs(
                        tf->rotation.x * barrel_e_init_rot.x +
                        tf->rotation.y * barrel_e_init_rot.y +
                        tf->rotation.z * barrel_e_init_rot.z +
                        tf->rotation.w * barrel_e_init_rot.w);
                    if (dot < 0.999f) turret_hinges_rotated = true;
                }
                if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(turret_barrel_e);
                    rb && r.physics().is_valid_body(rb->body_handle) && (tick % 20ULL) == 0ULL) {
                    r.physics().wake_body(rb->body_handle);
                    r.physics().set_angular_velocity(rb->body_handle, Vec3(0.0f, (tick % 40ULL == 0ULL) ? -2.4f : 2.4f, 0.0f));
                }
            }
            if (turrets_deployed >= 2u && tick >= last_turret_salvo_tick + 22ULL && !victory) {
                last_turret_salvo_tick = tick;
                for (DroneRecord& d : drones) {
                    if (!d.alive || d.wave > current_wave) continue;
                    if (d.name == "Drone_W2_A" && grapple_kills == 0u) continue;
                    d.hp -= 50.0f;
                    if (d.hp <= 0.0f) {
                        destroy_drone(r, d, false);
                    }
                    break;
                }
            }

            // 6. Step CrowdManager & sync alive Raider Drones to ECS + kinematic PhysicsWorld bodies!
            if (crowd.active_agent_count() > 0u) {
                crowd.update(fixed_dt);
                for (DroneRecord& d : drones) {
                    if (!d.alive || !d.entity.is_valid() || !r.world().is_alive(d.entity)) continue;
                    if (d.wave > current_wave) continue; // Hold future waves at perimeter staging points
                    if (d.name == "Drone_W2_A" && !grapple_slung) {
                        // Hold Drone_W2_A on the Grapple Tether orbital intercept arc until slung!
                        continue;
                    }
                    if (const auto* ag = crowd.get_agent(d.crowd_handle)) {
                        const Vec3 next_p(ag->position.x, d.visual_y, ag->position.z);
                        if (auto* tf = r.world().get<ecs::TransformComponent>(d.entity)) {
                            tf->position = next_p.to_float3();
                            tf->dirty = true;
                        }
                        if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(d.entity);
                            rb && r.physics().is_valid_body(rb->body_handle)) {
                            r.physics().set_body_transform(rb->body_handle, next_p, Quat::identity());
                        }
                    }
                }
            }

            // 7. Inspect .stscript & .stbp live VM execution
            if (r.scripts()) {
                if (conduit_beacon_ent.is_valid() && r.world().is_alive(conduit_beacon_ent)) {
                    if (const auto* btf = r.world().get<ecs::TransformComponent>(conduit_beacon_ent)) {
                        if (r.scripts()->vm_script_count() >= 2u && btf->position.y > 1.25f) {
                            stscript_active = true;
                        }
                    }
                }
                if (reactor_ent.is_valid() && r.world().is_alive(reactor_ent)) {
                    for (const auto& w : r.scripts()->inspect_entity_variables(r.world(), reactor_ent)) {
                        if (w.name == "overcharge") blueprint_overcharge = std::max(blueprint_overcharge, w.float_val);
                        if (w.name == "overdrive_ready") blueprint_unlocked = blueprint_unlocked || w.bool_val;
                    }
                }
            }

            update_hud_widgets(r);
        };

        hooks.on_variable_update = [&](runtime::EngineRuntime& r, float, float) {
            const auto pstats = r.particles().stats();
            particles_alive = std::max(particles_alive, pstats.particles_alive);
            ribbon_verts = std::max(ribbon_verts, pstats.ribbon_verts);
        };

        bool runtime_ready = true;
        if (auto st = rt.init(cfg, std::move(hooks)); !st) {
            runtime_error_msg = "EngineRuntime init failed: " + st.error().message;
            core::log_error("SolarisVanguard", "{}", runtime_error_msg);
            runtime_ready = false;
        }
        if (runtime_ready && opts.no_plugin) {
            if (auto st = load_game_scene(rt, arena_path); !st) {
                runtime_error_msg = "Arena load failed: " + st.error().message;
                core::log_error("SolarisVanguard", "{}", runtime_error_msg);
                runtime_ready = false;
            }
        }

        // Register 3 persistent custom host ECS systems forming a multi-wave parallel DAG:
        //   Wave A (parallel): VanguardHeatShieldTick || VanguardTurretTargeting
        //   Wave B (dependent): VanguardGrappleTetherSync (.after both)
        if (runtime_ready) {
            rt.set_rng_seed(0x501A2157ULL);

            auto s1 = rt.add_custom_system(
                ecs::SystemBuilder("VanguardHeatShieldTick", ecs::SystemPhase::FixedPostPhysics)
                    .writes<VanguardWeaponLoadout>()
                    .write_resource("VanguardThermal")
                    .after("AudioUpdate")
                    .main_thread_only(false)
                    .execute([&](ecs::SystemContext& sctx) {
                        ++thermal_state.ticks;
                        sctx.world.each<VanguardWeaponLoadout>([&](ecs::Entity, VanguardWeaponLoadout& wl) {
                            wl.railgun_heat = std::max(0.0f, wl.railgun_heat - 14.0f * sctx.dt);
                            wl.shield_charge = std::min(100.0f, wl.shield_charge + 6.0f * sctx.dt);
                            thermal_state.last_heat = wl.railgun_heat;
                            thermal_state.last_shield = wl.shield_charge;
                        });
                    })
                    .build());

            auto s2 = rt.add_custom_system(
                ecs::SystemBuilder("VanguardTurretTargeting", ecs::SystemPhase::FixedPostPhysics)
                    .reads<ecs::TransformComponent>()
                    .writes<BastionWaveDirective>()
                    .write_resource("VanguardTurretNet")
                    .after("AudioUpdate")
                    .main_thread_only(false)
                    .execute([&](ecs::SystemContext& sctx) {
                        ++turret_net_state.ticks;
                        float min_d = 99.0f;
                        uint32_t count = 0u;
                        sctx.world.each<ecs::TransformComponent>([&](ecs::Entity, const ecs::TransformComponent& tf) {
                            if (tf.position.y > 0.5f && tf.position.z < -1.5f) {
                                const float dist = std::sqrt(
                                    tf.position.x * tf.position.x + tf.position.z * tf.position.z);
                                if (dist < min_d) min_d = dist;
                                ++count;
                            }
                        });
                        turret_net_state.nearest_target_dist = min_d;
                        turret_net_state.tracked_count = count;
                        sctx.world.each<BastionWaveDirective>([&](ecs::Entity, BastionWaveDirective& wd) {
                            wd.threat_level = std::clamp(1.0f - (min_d / 16.0f), 0.1f, 1.0f);
                            wd.turrets_synced = true;
                        });
                    })
                    .build());

            auto s3 = rt.add_custom_system(
                ecs::SystemBuilder("VanguardGrappleTetherSync", ecs::SystemPhase::FixedPostPhysics)
                    .reads<VanguardWeaponLoadout, BastionWaveDirective>()
                    .read_resource("VanguardThermal")
                    .read_resource("VanguardTurretNet")
                    .write_resource("VanguardTether")
                    .after("VanguardHeatShieldTick")
                    .after("VanguardTurretTargeting")
                    .main_thread_only(false)
                    .execute([&](ecs::SystemContext&) {
                        ++tether_sync_state.ticks;
                        tether_sync_state.combined_readiness =
                            thermal_state.last_shield * 0.01f +
                            (turret_net_state.tracked_count > 0u ? 1.0f : 0.0f);
                    })
                    .build());

            if (!s1 || !s2 || !s3) {
                runtime_error_msg = "Failed to register custom ECS scheduler systems";
                runtime_ready = false;
            } else {
                // Verify custom host systems survive scheduler rebuild!
                if (auto rst = rt.sim_session().rebuild_scheduler(); !rst) {
                    runtime_error_msg = "Scheduler rebuild failed: " + rst.error().message;
                    runtime_ready = false;
                } else {
                    custom_systems_persisted =
                        rt.scheduler().has_system("VanguardHeatShieldTick") &&
                        rt.scheduler().has_system("VanguardTurretTargeting") &&
                        rt.scheduler().has_system("VanguardGrappleTetherSync");

                    const ecs::SystemScheduleReport srep = rt.schedule_report();
                    for (const auto& ph : srep.phases) {
                        if (ph.phase == ecs::SystemPhase::FixedPostPhysics) {
                            for (const auto& w : ph.waves) {
                                bool has_h = false;
                                bool has_t = false;
                                for (const std::string& sn : w.systems) {
                                    if (sn == "VanguardHeatShieldTick") has_h = true;
                                    if (sn == "VanguardTurretTargeting") has_t = true;
                                }
                                if (has_h && has_t) {
                                    parallel_wave_width = std::max(parallel_wave_width, w.parallel_width);
                                }
                            }
                        }
                    }
                }
            }

            // Count custom reflected ECS components registered in TypeRegistry (host + plugin!)
            const auto& treg = ecs::TypeRegistry::instance();
            const std::array<const char*, 5> kCustomReflNames = {{
                "VanguardWeaponLoadout",
                "BastionWaveDirective",
                "SolarisMechChassis",
                "SolarisTurretCore",
                "SolarisGrappleTether"
            }};
            reflected_components = 0u;
            for (const char* cname : kCustomReflNames) {
                if (treg.has_type(cname)) {
                    ++reflected_components;
                }
            }

            // Verify bad scene transactional rollback preserves live Bastion world untouched!
            {
                const uint64_t hash_before = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
                const size_t ents_before = rt.world().alive_count();
                const std::filesystem::path bad_scene =
                    core::os_temp_dir() / ("solaris_bad_scene_" + std::to_string(core::os_pid()) + ".stscene");
                {
                    std::ofstream ofs(bad_scene, std::ios::binary | std::ios::trunc);
                    ofs << "scene \"Broken\" { entity \"Corrupt\" { pos: [bad_val, 0, 0] }\n";
                }
                auto bad_res = rt.load_scene_transactional(bad_scene, runtime::SceneTransitionMode::ReplaceWorld);
                {
                    std::error_code ec;
                    std::filesystem::remove(bad_scene, ec);
                }
                bad_reload_preserved =
                    !bad_res.has_value() &&
                    (rt.world().alive_count() == ents_before) &&
                    (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) == hash_before);
            }

            // Exercise plugin .stwave custom asset importer through AssetDatabase + AssetCooker
            if (!opts.no_plugin && std::filesystem::exists(wave_asset_path)) {
                struct TempWaveCookGuard {
                    std::filesystem::path dir;
                    ~TempWaveCookGuard() {
                        if (!dir.empty()) {
                            std::error_code ec;
                            std::filesystem::remove_all(dir, ec);
                        }
                    }
                } cook_guard{
                    core::os_temp_dir() / ("solaris_wave_cook_" + std::to_string(core::os_pid()))
                };
                assets::AssetDatabase wave_db;
                if (wave_db.scan(wave_asset_path.parent_path(), false)) {
                    assets::AssetCooker cooker;
                    assets::CookOptions copts{};
                    copts.cache_dir = cook_guard.dir;
                    copts.force_recook = true;
                    (void)cooker.cook_project(wave_db, copts);
                }
            }

            active_backend_name = std::string(rt.active_backend_name());
            hw_feature_report = rt.hardware_feature_report();
            update_hud_widgets(rt);
            if (!opts.debug_trace_path.empty()) {
                rt.set_gameplay_debugger_enabled(true);
                rt.gameplay_debugger().set_session_info(
                    "SolarisVanguard",
                    rt.scene_doc().name,
                    rt.active_scene_hash(),
                    rt.rng_seed(),
                    rt.clock().fixed_dt());
            }
        }

        // Attach ReplayRecorder or ReplayPlayer
        runtime::ReplayRecorder recorder;
        runtime::ReplayPlayer player;
        const bool is_replaying = !opts.replay_in_path.empty();
        if (runtime_ready && is_replaying) {
            if (auto st = player.load(opts.replay_in_path); !st) {
                replay_ok = false;
                runtime_error_msg = "Replay load failed: " + st.error().message;
                runtime_ready = false;
            } else {
                rt.clock().set_fixed_dt(player.data().header.fixed_dt);
                if (auto pst = rt.start_replay_playback(&player); !pst) {
                    replay_ok = false;
                    runtime_error_msg = "Replay header validation failed: " + pst.error().message;
                    runtime_ready = false;
                }
            }
        } else if (runtime_ready && !opts.replay_out_path.empty()) {
            if (auto st = rt.start_replay_recording(&recorder, 1u); !st) {
                runtime_error_msg = "Replay recording failed to start: " + st.error().message;
                runtime_ready = false;
            }
        }

        auto make_custom_bag = [&]() -> scene::SaveCustomBag {
            scene::SaveCustomBag bag{};
            bag.set_int("waves_cleared", static_cast<int64_t>(waves_cleared));
            bag.set_int("drones_destroyed", static_cast<int64_t>(drones_destroyed));
            bag.set_int("turrets_deployed", static_cast<int64_t>(turrets_deployed));
            bag.set_int("score", total_score);
            bag.set_bool("grapple_slung", grapple_slung);
            bag.set_vec3("mech_pos", mech_pos);
            return bag;
        };

        auto run_verify_save_and_bak = [&]() -> bool {
            const bool using_temp = opts.save_slot_path.empty();
            const std::filesystem::path slot_path = using_temp
                ? (core::os_temp_dir() / ("solaris_vanguard_save_" + std::to_string(core::os_pid()) + ".stsave"))
                : opts.save_slot_path;
            const std::filesystem::path bak_path = scene::save_backup_path(slot_path);
            struct TempSaveFilesGuard {
                bool active = false;
                std::filesystem::path slot;
                std::filesystem::path bak;
                ~TempSaveFilesGuard() {
                    if (active) {
                        std::error_code ec;
                        std::filesystem::remove(slot, ec);
                        std::filesystem::remove(bak, ec);
                    }
                }
            } temp_save_guard{using_temp, slot_path, bak_path};

            const uint64_t save1_tick = rt.clock().fixed_tick();
            const scene::SaveCustomBag bag1 = make_custom_bag();
            if (auto w1 = rt.save_to_slot(slot_path, bag1, scene::SaveFormat::Binary, false); !w1) {
                core::log_error("SolarisVanguard", "Save #1 failed: {}", w1.error().message);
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
            const physics::CharacterController::StateSnapshot saved_cc = cc.capture_snapshot();
            const Vec3 saved_mech_pos = mech_pos;
            const uint32_t saved_wave = current_wave;
            const uint32_t saved_waves_cleared = waves_cleared;
            const uint32_t saved_drones_destroyed = drones_destroyed;
            const uint32_t saved_turrets_deployed = turrets_deployed;
            const uint32_t saved_raycast_hits = raycast_hits;
            const uint32_t saved_ccd_hits = ccd_slug_hits;
            const uint32_t saved_grapple_kills = grapple_kills;
            const uint32_t saved_triggers = triggers_fired;
            const bool saved_tw = turret_w_deployed;
            const bool saved_te = turret_e_deployed;
            const bool saved_sup = supply_pad_used;
            const bool saved_gs = grapple_slung;
            const bool saved_vic = victory;
            const int64_t saved_score = total_score;
            const uint64_t saved_last_fire = last_fire_tick;
            const uint64_t saved_last_salvo = last_turret_salvo_tick;
            const auto saved_pads = triggered_pads;
            const auto saved_drones = drones;
            const ThermalSystemState saved_therm = thermal_state;
            const TurretNetSystemState saved_tnet = turret_net_state;
            const TetherSyncSystemState saved_tsync = tether_sync_state;
            const bool was_recording = (rt.replay_recorder() != nullptr && rt.replay_recorder()->is_recording());

            const scene::SaveCustomBag bag2 = make_custom_bag();
            if (auto w2 = rt.save_to_slot(slot_path, bag2, scene::SaveFormat::Binary, true); !w2) {
                core::log_error("SolarisVanguard", "Save #2 failed: {}", w2.error().message);
                return false;
            }
            if (rt.is_gameplay_debugger_enabled()) [[unlikely]] {
                (void)rt.record_gameplay_event_named(
                    runtime::GameplayEventCategory::SaveLoad,
                    "SolarisVanguard",
                    "save_slot_written",
                    "Mid-wave save #2 written with .bak rotation");
            }

            std::vector<uint8_t> valid_bytes;
            {
                std::ifstream ifs(slot_path, std::ios::binary);
                valid_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            }
            if (valid_bytes.size() <= scene::kSaveHeaderBytes + 4u) return false;

            if (is_replaying) rt.set_replay_player(nullptr);
            if (was_recording) rt.set_replay_recorder(nullptr);

            // Corrupt primary save -> verify strict rejection + untouched world
            std::vector<uint8_t> corrupt = valid_bytes;
            corrupt[corrupt.size() - 3u] ^= 0xFFu;
            {
                std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(corrupt.data()),
                          static_cast<std::streamsize>(corrupt.size()));
            }
            scene::SaveCustomBag dummy_bag{};
            auto bad_res = rt.load_from_slot(slot_path, &dummy_bag);
            if (bad_res.has_value() || bad_res.error().code != ErrorCode::ParseError) return false;
            if (rt.compute_simulation_state_hash() != saved_full_hash) return false;

            // Verify .bak fallback recovery on corrupted primary
            scene::SaveCustomBag fb_bag{};
            auto fb_res = rt.load_from_slot_with_fallback(slot_path, &fb_bag);
            if (!fb_res || !fb_res->used_backup || rt.clock().fixed_tick() != save1_tick) return false;
            bak_fallback_ok = true;

            // Restore valid primary, step 6 throwaway mutation frames (with target_tick temporarily
            // lifted via RAII guard), reload & verify bit-exact match!
            {
                std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(valid_bytes.data()),
                          static_cast<std::streamsize>(valid_bytes.size()));
            }
            {
                const std::optional<uint64_t> prev_target = rt.target_tick();
                struct TargetTickGuard {
                    runtime::EngineRuntime& runtime;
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
                for (int mf = 0; mf < 6; ++mf) {
                    if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
                }
            }

            scene::SaveCustomBag restored_bag{};
            if (auto lres = rt.load_from_slot(slot_path, &restored_bag); !lres) return false;

            // Restore host state & rebind crowd handles from restored CrowdManager
            cc.restore_snapshot(saved_cc);
            mech_pos = saved_mech_pos;
            current_wave = saved_wave;
            waves_cleared = saved_waves_cleared;
            drones_destroyed = saved_drones_destroyed;
            turrets_deployed = saved_turrets_deployed;
            raycast_hits = saved_raycast_hits;
            ccd_slug_hits = saved_ccd_hits;
            grapple_kills = saved_grapple_kills;
            triggers_fired = saved_triggers;
            turret_w_deployed = saved_tw;
            turret_e_deployed = saved_te;
            supply_pad_used = saved_sup;
            grapple_slung = saved_gs;
            victory = saved_vic;
            total_score = saved_score;
            last_fire_tick = saved_last_fire;
            last_turret_salvo_tick = saved_last_salvo;
            triggered_pads = saved_pads;
            drones = saved_drones;
            thermal_state = saved_therm;
            turret_net_state = saved_tnet;
            tether_sync_state = saved_tsync;

            for (DroneRecord& d : drones) {
                if (d.entity.is_valid() && rt.world().is_alive(d.entity)) {
                    if (const auto* nac = rt.world().get<ecs::NavAgentComponent>(d.entity)) {
                        d.crowd_handle = nac->agent_handle;
                    }
                }
            }
            update_hud_widgets(rt);

            const uint64_t restored_world_hash = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            const uint64_t restored_full_hash = rt.compute_simulation_state_hash();
            const uint64_t restored_ai_hash = rt.ai() ? rt.ai()->compute_state_hash(&rt.world()) : 0ULL;
            bool ok =
                (rt.clock().fixed_tick() == saved_tick) &&
                (restored_world_hash == saved_world_hash) &&
                (restored_full_hash == saved_full_hash) &&
                (!rt.ai() || restored_ai_hash == saved_ai_hash) &&
                (restored_bag.get_int("waves_cleared") == static_cast<int64_t>(saved_waves_cleared)) &&
                (restored_bag.get_int("score") == saved_score);
            if (!ok) {
                core::log_error(
                    "SolarisVanguard",
                    "Save/reload parity mismatch: tick={}/{} world={:x}/{:x} full={:x}/{:x} ai={:x}/{:x}",
                    rt.clock().fixed_tick(), saved_tick,
                    restored_world_hash, saved_world_hash,
                    restored_full_hash, saved_full_hash,
                    restored_ai_hash, saved_ai_hash);
            }

            if (is_replaying) {
                if (auto sst = player.seek_for_resumed_session(saved_tick, restored_full_hash); !sst) {
                    ok = false;
                } else if (auto pst = rt.start_replay_playback(&player); !pst) {
                    ok = false;
                }
            } else if (was_recording) {
                rt.set_replay_recorder(&recorder);
            }

            return ok;
        };

        auto run_verify_pause_menu = [&]() -> bool {
            if (rt.ui_context() == nullptr) return false;
            const uint64_t tick_before = rt.clock().fixed_tick();
            const double sim_before = rt.clock().sim_time();
            const ui::UiNodeId prev_focused = rt.ui().input_router().focused_node();
            const bool prev_vis = rt.ui().tree().get(pause_panel) ? rt.ui().tree().get(pause_panel)->visible : false;
            const float prev_op = rt.ui().tree().get(pause_panel) ? rt.ui().tree().get(pause_panel)->anim_opacity : 1.0f;
            const platform::InputSystem prev_raw_input = rt.input();
            const runtime::FixedStepInputBuffer::StateSnapshot prev_ibuf = rt.input_buffer().capture_snapshot();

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

            for (int pf = 0; pf < 10; ++pf) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            }
            const bool sim_frozen =
                (rt.clock().fixed_tick() == tick_before) &&
                (std::abs(rt.clock().sim_time() - sim_before) <= 1e-12);
            const auto* pp = rt.ui().tree().get(pause_panel);
            const bool tween_done = (pp != nullptr && pp->anim_opacity >= 0.99f);

            rt.ui().input_router().set_focus(rt.ui().tree(), pause_resume_btn);
            rt.input().inject_axis(platform::AxisId::MoveY, -1.0f);
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            const bool moved_down = (rt.ui().input_router().focused_node() == pause_save_btn);

            rt.input().inject_axis(platform::AxisId::MoveY, 1.0f);
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            const bool moved_up = (rt.ui().input_router().focused_node() == pause_resume_btn);

            rt.input().inject_axis(platform::AxisId::MoveY, 0.0f);
            rt.input().inject_action(platform::ActionId::Jump, true);
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            rt.input().inject_action(platform::ActionId::Jump, false);

            if (auto* pp_restore = rt.ui().tree().get(pause_panel)) {
                pp_restore->visible = prev_vis;
                pp_restore->anim_opacity = prev_op;
            }
            rt.ui().input_router().set_focus(rt.ui().tree(), prev_focused);
            rt.input() = prev_raw_input;
            rt.input_buffer().restore_snapshot(prev_ibuf);
            return sim_frozen && tween_done && moved_down && moved_up &&
                   pause_resume_clicked && !rt.clock().is_paused();
        };

        // Main Simulation Loop
        const float frame_dt = 1.0f / static_cast<float>(opts.fps);
        const uint64_t target_ticks = is_replaying
            ? player.data().header.tick_count
            : (opts.sim_ticks_specified ? static_cast<uint64_t>(opts.sim_ticks)
                                        : (opts.frames_specified ? static_cast<uint64_t>(opts.max_frames) : 180ULL));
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
                    waves_cleared = 0u;
                    drones_destroyed = 0u;
                    turrets_deployed = 0u;
                    current_wave = 1u;
                    turret_w_deployed = false;
                    turret_e_deployed = false;
                    supply_pad_used = false;
                    grapple_slung = false;
                    reactor_integrity = 100.0f;
                    triggered_pads.clear();
                    save_verified_done = false;
                    pause_verified_done = false;
                    last_fire_tick = UINT64_MAX;
                    last_turret_salvo_tick = 0ULL;
                    rt.set_crowd_manager(nullptr);
                    crowd.clear();
                    nav_obstacles.clear();
                    navmesh.clear();
                    rt.clock().reset();
                    rt.input_buffer().clear();
                    rt.set_rng_seed(0x501A415ULL);
                    if (auto rst = rt.load_scene_transactional(
                            arena_path, runtime::SceneTransitionMode::ReplaceWorld); !rst) {
                        runtime_error_msg = "Soak cycle " + std::to_string(soak_cycle) +
                            " arena reload failed: " + rst.error().message;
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
                        core::log_error("SolarisVanguard", "{}", runtime_error_msg);
                        if (is_replaying) replay_ok = false;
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

                    // Mid-run Save/Reload + Corrupt Rejection + .bak Fallback (after Wave 1 cleared)
                    if (opts.verify_save_reload && !save_verified_done && waves_cleared >= 1u) {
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
                                runtime_error_msg = "Mid-wave save/reload verification failed";
                                break;
                            }
                            ++soak_save_cycles_total;
                        }
                    }

                    // Pause Menu + Unscaled Tween + Controller Navigation Resume
                    if (opts.verify_pause_menu && !pause_verified_done && waves_cleared >= 1u) {
                        pause_verified_done = true;
                        pause_menu_ok = run_verify_pause_menu();
                        if (!pause_menu_ok) {
                            runtime_error_msg = "Pause menu verification failed";
                            break;
                        }
                    }
                }

                if (!runtime_error_msg.empty()) {
                    break;
                }
                if (soak_mode && !victory) {
                    runtime_error_msg = "Soak cycle " + std::to_string(soak_cycle) +
                        " failed to achieve Victory (waves=" + std::to_string(waves_cleared) +
                        ", drones=" + std::to_string(drones_destroyed) + ")";
                    break;
                }

                soak_cumulative_ticks += rt.clock().fixed_tick();
                ++soak_cycles_completed;

                if (soak_mode) {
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
                    if (pm_cyc.rss_bytes > 4096ULL * 1024ULL * 1024ULL) {
                        soak_aborted_rss = true;
                        break;
                    }
                }
            }

            if (runtime_error_msg.empty() && !opts.dump_ppm_path.empty()) {
                if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                    runtime_error_msg = "PPM dump failed: " + st.error().message;
                    core::log_error("SolarisVanguard", "{}", runtime_error_msg);
                }
            }
            if (runtime_error_msg.empty() && !opts.dump_png_path.empty()) {
                if (auto st = rt.dump_png(opts.dump_png_path); !st) {
                    runtime_error_msg = "PNG dump failed: " + st.error().message;
                    core::log_error("SolarisVanguard", "{}", runtime_error_msg);
                }
            }
        } else if (runtime_ready) {
#if !defined(STRATUM_NO_VULKAN)
            while (!rt.quit_requested() && !(rt.window().is_initialized() && rt.window().should_close())) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                    runtime_error_msg = "Windowed frame failed: " + st.error().message;
                    break;
                }
                if (opts.frames_specified && rt.clock().render_frame() >= opts.max_frames) {
                    break;
                }
            }
#else
            runtime_error_msg = "Windowed mode unavailable in CPU-only SDK build";
#endif
        }

        // Finalize Replay Verification or Recording
        if (runtime_ready && is_replaying) {
            if (runtime_error_msg.empty()) {
                auto vst = rt.verify_active_replay_complete(false);
                const auto& vr = player.verify_result();
                replay_ok = vst.has_value() && vr.verified;
                if (!replay_ok) {
                    const std::string reason = vst ? vr.mismatch_reason : vst.error().message;
                    core::log_error("SolarisVanguard", "Replay verification failed: {}", reason);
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
                }
            }
        }

        // Collect Final Telemetry Before Teardown
        if (runtime_ready) {
            total_fixed_ticks = rt.clock().fixed_tick();
            final_state_hash = rt.compute_simulation_state_hash();
            if (!opts.debug_trace_path.empty() && rt.is_gameplay_debugger_enabled()) {
                if (!victory) {
                    (void)rt.record_gameplay_event(
                        runtime::GameplayEventCategory::AssertionFailure,
                        mech_ent,
                        "defeat:waves_incomplete",
                        "Solaris Vanguard finished without victory (waves=" +
                            std::to_string(waves_cleared) + "/3, drones=" +
                            std::to_string(drones_destroyed) + "/6, grapple_kills=" +
                            std::to_string(grapple_kills) + ")",
                        static_cast<float>(waves_cleared),
                        ecs::Entity::null(),
                        mech_pos);
                }
                rt.gameplay_debugger().set_outcome(victory, victory ? "victory" : "defeat");
                const runtime::GameplayTrace dbg_trace = rt.export_gameplay_trace();
                if (auto tst = runtime::save_gameplay_trace_atomic(opts.debug_trace_path, dbg_trace); !tst) {
                    runtime_error_msg = "Gameplay debug trace save failed: " + tst.error().message;
                    core::log_error("SolarisVanguard", "{}", runtime_error_msg);
                }
            }
            custom_systems_executed =
                thermal_state.ticks + turret_net_state.ticks + tether_sync_state.ticks;

            const auto pstats = rt.particles().stats();
            particles_alive = std::max(particles_alive, pstats.particles_alive);
            ribbon_verts = std::max(ribbon_verts, pstats.ribbon_verts);

            if (rt.ai()) {
                const auto ast = rt.ai()->stats();
                ai_agents = std::max(ai_agents, ast.agent_count);
                ai_stimuli = ast.stimuli_processed;
            }
            plugins_loaded = rt.plugin_manager().plugin_count();
            if (rt.plugin_manager().has_mcp_tool("solaris.telemetry")) {
                if (auto pst = rt.plugin_manager().call_mcp_tool(
                        "solaris.telemetry", scene::JsonValue::make_object())) {
                    if (const auto* ft = pst->find("fixed_ticks"); ft && ft->is_number()) {
                        plugin_ticks = static_cast<uint64_t>(ft->number_val);
                    }
                    if (const auto* ct = pst->find("combat_ticks"); ct && ct->is_number()) {
                        plugin_combat_ticks = static_cast<uint64_t>(ct->number_val);
                    }
                    if (const auto* bt = pst->find("bt_calls"); bt && bt->is_number()) {
                        plugin_bt_calls = static_cast<uint64_t>(bt->number_val);
                    }
                    if (const auto* ic = pst->find("import_calls"); ic && ic->is_number()) {
                        plugin_import_calls = static_cast<uint64_t>(ic->number_val);
                    }
                    if (const auto* sc = pst->find("score_points"); sc && sc->is_number()) {
                        plugin_score = static_cast<uint64_t>(sc->number_val);
                    }
                }
            }

            active_backend_name = std::string(rt.active_backend_name());
            hw_feature_report = rt.hardware_feature_report();
            pipeline_hitch_stats = rt.pipeline_hitch_stats();
            if (hw_feature_report.selected_device.has_value()) {
                const auto& sd = *hw_feature_report.selected_device;
                gpu_device_name = sd.device_name;
                gpu_driver_str = sd.driver_info.empty()
                    ? sd.driver_name
                    : (sd.driver_name + " " + sd.driver_info);
                gpu_dedicated_vram_bytes = sd.dedicated_vram_bytes;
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
                custom_mats = std::max(custom_mats, rt.renderer().custom_material_count());
                pipeline_hitch_stats = rt.pipeline_hitch_stats();
                const rhi::PipelineCacheStats& pcs = rt.renderer().pipeline_cache_stats();
                pipeline_cache_warm = pcs.warm_loaded;
                pipeline_cache_bytes = std::max(pcs.loaded_bytes, pcs.live_bytes);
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
                const auto& rcfg = rt.renderer().config();
                ddgi_on = rcfg.enable_ddgi;
                vgeo_on = rcfg.enable_virtual_geometry;
                vt_on = rcfg.enable_virtual_texturing;
                rt_on = rt.renderer().rt_gpu_stats().active;
                const auto& ups = rt.renderer().upscaler_stats();
                up_requested = rcfg.enable_upscaling
                    ? std::string(render::upscaler_backend_name(rcfg.upscaler_backend))
                    : std::string("off");
                up_quality = std::string(render::upscaler_quality_name(rcfg.upscaler_quality));
                up_sharpness = rcfg.upscaler_sharpness;
                up_on = ups.active;
                if (ups.active) {
                    up_backend = ups.active_backend_name;
                    up_fallback = ups.used_fallback;
                    up_rw = ups.render_width;
                    up_rh = ups.render_height;
                    up_dw = ups.display_width;
                    up_dh = ups.display_height;
                    up_lod_bias = ups.mip_lod_bias;
                    up_jitter_phases = ups.jitter_phase_count;
                    up_camera_cut_resets = ups.camera_cut_reset_count;
                    up_ngx_detected = ups.ngx_runtime_detected;
                    up_dlss_supported = ups.ngx_dlss_supported;
                    up_fsr_detected = ups.fsr_runtime_detected;
                    up_fsr_supported = ups.fsr_supported;
                    up_xess_detected = ups.xess_runtime_detected;
                    up_xess_supported = ups.xess_supported;
                    up_probe_detail = ups.probe_detail;
                }
                ch_on = fs.cloth_hair_active;
                atmo_on = fs.atmosphere_active;
                clouds_on = fs.volumetric_clouds_active;
            }
#endif
        }

        if (opts.multiplayer_test && mp_server.is_running()) {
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
                    network::LagCompHitRequest exp_req = good_req;
                    exp_req.use_shot_time = true;
                    exp_req.shot_time_sec = mp_server.now_sec() - 2.5;
                    const auto eres = mp_server.verify_lag_compensated_hit(exp_req);
                    if (!eres.hit && eres.reject_reason == network::LagCompRejectReason::ExpiredTimestamp) {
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

        {
            const platform::ProcessMemoryStats pm = platform::query_process_memory();
            perf_peak_ram_mib = static_cast<double>(
                std::max(pm.rss_bytes, pm.peak_rss_bytes)) / (1024.0 * 1024.0);
        }

        rt.set_crowd_manager(nullptr);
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
        scfg.profile = opts.net_profile;
        scfg.seed = 0x501A2111ULL;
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
    const bool mp_impair_ok = (opts.net_profile == network::NetworkImpairmentPreset::None) ||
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

    // Strict Completion Gate Criteria
    std::vector<CompletionCheck> checks;
    checks.reserve(22u);
    if (!runtime_error_msg.empty()) {
        checks.push_back(CompletionCheck{"runtime_execution", true, false, runtime_error_msg});
    }
    checks.push_back(CompletionCheck{
        "victory", true, victory,
        std::string("victory=") + (victory ? "true" : "false") + " (expected true)"
    });
    checks.push_back(CompletionCheck{
        "waves_cleared", true, waves_cleared == 3u,
        "waves_cleared=" + std::to_string(waves_cleared) + " (expected 3)"
    });
    checks.push_back(CompletionCheck{
        "drones_destroyed", true, drones_destroyed >= 6u,
        "drones_destroyed=" + std::to_string(drones_destroyed) + " (expected >= 6)"
    });
    checks.push_back(CompletionCheck{
        "turrets_deployed", true, turrets_deployed >= 2u,
        "turrets_deployed=" + std::to_string(turrets_deployed) + " (expected >= 2)"
    });
    checks.push_back(CompletionCheck{
        "turret_hinges_rotated", true, turret_hinges_rotated,
        std::string("turret_hinges_rotated=") + (turret_hinges_rotated ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "raycast_hits", true, raycast_hits >= 2u,
        "raycast_hits=" + std::to_string(raycast_hits) + " (expected >= 2)"
    });
    checks.push_back(CompletionCheck{
        "grapple_kills", true, grapple_tether_active && grapple_kills >= 1u,
        "tether=" + std::string(grapple_tether_active ? "true" : "false") +
        ", grapple_kills=" + std::to_string(grapple_kills) + " (expected >= 1)"
    });
    checks.push_back(CompletionCheck{
        "triggers_fired", true, triggers_fired >= 2u,
        "triggers_fired=" + std::to_string(triggers_fired) + " (expected >= 2)"
    });
    checks.push_back(CompletionCheck{
        "stscript_active", true, stscript_active,
        std::string("stscript_active=") + (stscript_active ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "blueprint_unlocked", true, blueprint_unlocked,
        std::string("blueprint_unlocked=") + (blueprint_unlocked ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "bad_reload_preserved", true, bad_reload_preserved,
        std::string("bad_reload_preserved=") + (bad_reload_preserved ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "ai_agents", true, ai_agents >= 6u,
        "ai_agents=" + std::to_string(ai_agents) + " (expected >= 6)"
    });
    checks.push_back(CompletionCheck{
        "nav_polys", true, nav_polys > 0u && crowd_agents >= 6u,
        "nav_polys=" + std::to_string(nav_polys) + ", crowd_agents=" + std::to_string(crowd_agents)
    });
    checks.push_back(CompletionCheck{
        "particles_alive", true, particles_alive > 0u,
        "particles_alive=" + std::to_string(particles_alive) + " (expected > 0)"
    });
    checks.push_back(CompletionCheck{
        "custom_systems", true,
        custom_systems_persisted && custom_systems_executed >= 30ULL && parallel_wave_width >= 2u,
        "persisted=" + std::string(custom_systems_persisted ? "true" : "false") +
        ", executed=" + std::to_string(custom_systems_executed) +
        ", parallel_width=" + std::to_string(parallel_wave_width)
    });
    const uint32_t min_refl = opts.no_plugin ? 2u : 5u;
    checks.push_back(CompletionCheck{
        "reflected_components", true,
        reflection_roundtrip_ok && reflected_components >= min_refl,
        "reflected_components=" + std::to_string(reflected_components) +
        ", roundtrip=" + std::string(reflection_roundtrip_ok ? "true" : "false")
    });
    checks.push_back(CompletionCheck{
        "plugins", !opts.no_plugin,
        opts.no_plugin ||
            (plugins_loaded > 0u && plugin_ticks > 0ULL && plugin_combat_ticks > 0ULL &&
             plugin_bt_calls > 0ULL && plugin_import_calls > 0ULL),
        opts.no_plugin
            ? "skipped (--no-plugin)"
            : ("loaded=" + std::to_string(plugins_loaded) +
               ", ticks=" + std::to_string(plugin_ticks) +
               ", combat=" + std::to_string(plugin_combat_ticks) +
               ", bt_calls=" + std::to_string(plugin_bt_calls) +
               ", import_calls=" + std::to_string(plugin_import_calls))
    });
    checks.push_back(CompletionCheck{
        "save_reload", opts.verify_save_reload, !opts.verify_save_reload || (save_ok && bak_fallback_ok),
        opts.verify_save_reload
            ? (std::string("save_ok=") + (save_ok ? "true" : "false") +
               ", bak_fallback_ok=" + (bak_fallback_ok ? "true" : "false"))
            : "skipped"
    });
    checks.push_back(CompletionCheck{
        "pause_menu", opts.verify_pause_menu, !opts.verify_pause_menu || pause_menu_ok,
        opts.verify_pause_menu
            ? (std::string("pause_menu_ok=") + (pause_menu_ok ? "true" : "false"))
            : "skipped"
    });
    const bool has_replay_in = !opts.replay_in_path.empty();
    checks.push_back(CompletionCheck{
        "replay", has_replay_in, !has_replay_in || replay_ok,
        has_replay_in ? (std::string("replay_ok=") + (replay_ok ? "true" : "false")) : "skipped"
    });
    checks.push_back(CompletionCheck{
        "multiplayer", opts.multiplayer_test, !opts.multiplayer_test || mp_ok,
        opts.multiplayer_test
            ? ("mp_ok=" + std::string(mp_ok ? "true" : "false") +
               " profile=" + std::string(network::to_string(opts.net_profile)) +
               " shards=" + std::to_string(mp_final_stats.shard_count) +
               " handoffs=" + std::to_string(mp_final_stats.handoffs_completed) +
               " dropped=" + std::to_string(mp_dropped_ticks) +
               " lag_hits=" + std::to_string(mp_final_stats.lag_comp_hits) +
               " loss=" + std::to_string(mp_impair_telem.dropped_loss) +
               " reorder=" + std::to_string(mp_impair_telem.reordered) +
               (mp_scale_report && !mp_scale_report->passed ? " load: " + mp_scale_report->failure_reason : ""))
            : "skipped"
    });
    checks.push_back(CompletionCheck{
        "vk_validation", vk_validation_enabled,
        !vk_validation_enabled || (vk_validation_errors == 0ULL && vk_sync_errors == 0ULL),
        vk_validation_enabled
            ? ("errors=" + std::to_string(vk_validation_errors) +
               ", sync_errors=" + std::to_string(vk_sync_errors))
            : "skipped"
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

    // Hardware performance regression budget evaluation via public SDK PerfBudget API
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
    perf_sample.scene = "solaris_vanguard";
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
        sr.vvl_error_count = vk_validation_errors;
        sr.vvl_sync_error_count = vk_sync_errors;
        sr.aborted_catastrophic_rss = soak_aborted_rss;
        sr.samples = soak_samples;
        sr.drift = runtime::compute_gameplay_soak_drift(
            sr.samples, sr.warmup_ticks, live_bytes, sr.gpu_enabled, scfg.max_rss_drift_mib);
        runtime::evaluate_gameplay_soak_gates(sr, scfg);
        soak_passed = sr.passed;
        std::printf(
            "SolarisVanguardSoak | cycles=%u | ticks=%llu (%.4fh, wall=%.2fs) | "
            "rss_drift=%.2fMiB | tracked_drift=%.4fMiB | vram_drift=%.2fMiB (frag=%.2f%%) | "
            "p99=%.3f->%.3fms (ratio=%.3fx) | saves=%llu | "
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
        if (c.enabled && !c.passed) ++failed_check_count;
    }
    const bool all_completion_passed = (failed_check_count == 0u);
    const bool base_passed =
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
    const bool overall_passed = opts.verify_completion ? all_completion_passed : base_passed;

    std::printf(
        "SolarisVanguard | victory=%s | waves=%u/3 | drones=%u/6 | turrets=%u/2 | hinges=%s | "
        "raycasts=%u | ccd=%u | grapple_kills=%u | triggers=%u | stscript=%s | bp_unlocked=%s | "
        "sched_exec=%llu | parallel_w=%u | refl=%u | plugins=%zu | plugin_ticks=%llu | plugin_bt=%llu | plugin_imp=%llu | "
        "ai=%zu | nav_polys=%u | nav_detour=%s | crowd=%u | particles=%u | ribbon=%u | audio=%u | "
        "lights=%u | custom_mats=%zu | save_ok=%s | bak_ok=%s | pause_ok=%s | replay_ok=%s | "
        "mp_test=%s | mp_profile=%.*s | mp_handoffs=%llu | mp_lag_hits=%llu/%llu | mp_loss=%llu | mp_reorder=%llu | mp_ok=%s | mp_scale_ok=%s | "
        "p3=%s | backend=%s | ticks=%llu | state_hash=0x%016llx | fps=%u | score=%lld | completion_verified=%s | live_bytes=%llu\n",
        victory ? "true" : "false",
        waves_cleared,
        drones_destroyed,
        turrets_deployed,
        turret_hinges_rotated ? "true" : "false",
        raycast_hits,
        ccd_slug_hits,
        grapple_kills,
        triggers_fired,
        stscript_active ? "true" : "false",
        blueprint_unlocked ? "true" : "false",
        static_cast<unsigned long long>(custom_systems_executed),
        parallel_wave_width,
        reflected_components,
        plugins_loaded,
        static_cast<unsigned long long>(plugin_ticks),
        static_cast<unsigned long long>(plugin_bt_calls),
        static_cast<unsigned long long>(plugin_import_calls),
        ai_agents,
        nav_polys,
        nav_detour ? "true" : "false",
        crowd_agents,
        particles_alive,
        ribbon_verts,
        audio_voices,
        local_lights,
        custom_mats,
        save_ok ? "true" : "false",
        bak_fallback_ok ? "true" : "false",
        pause_menu_ok ? "true" : "false",
        replay_ok ? "true" : "false",
        opts.multiplayer_test ? "true" : "false",
        static_cast<int>(network::to_string(opts.net_profile).size()),
        network::to_string(opts.net_profile).data(),
        static_cast<unsigned long long>(mp_final_stats.handoffs_completed),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_hits),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_queries),
        static_cast<unsigned long long>(mp_impair_telem.dropped_loss),
        static_cast<unsigned long long>(mp_impair_telem.reordered),
        mp_ok ? "true" : "false",
        mp_scale_ok ? "true" : "false",
        opts.p3_all ? "true" : "false",
        active_backend_name.c_str(),
        static_cast<unsigned long long>(total_fixed_ticks),
        static_cast<unsigned long long>(final_state_hash),
        opts.fps,
        static_cast<long long>(total_score),
        all_completion_passed ? "true" : "false",
        static_cast<unsigned long long>(live_bytes));

    bool report_write_ok = true;
    if (!opts.json_report_path.empty()) {
        scene::JsonValue root = scene::JsonValue::make_object();
        root.set("game", "Solaris Vanguard: Orbital Bastion");
        root.set("victory", victory);
        root.set("waves_cleared", waves_cleared);
        root.set("drones_destroyed", drones_destroyed);
        root.set("turrets_deployed", turrets_deployed);
        root.set("raycast_hits", raycast_hits);
        root.set("ccd_slug_hits", ccd_slug_hits);
        root.set("grapple_kills", grapple_kills);
        root.set("triggers_fired", triggers_fired);
        root.set("fixed_ticks", total_fixed_ticks);
        {
            char hbuf[24]{};
            std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", static_cast<unsigned long long>(final_state_hash));
            root.set("state_hash", std::string(hbuf));
        }
        root.set("fps", opts.fps);
        root.set("score", total_score);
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
        metrics.set("turret_hinges_rotated", turret_hinges_rotated);
        metrics.set("grapple_tether_active", grapple_tether_active);
        metrics.set("stscript_active", stscript_active);
        metrics.set("blueprint_unlocked", blueprint_unlocked);
        metrics.set("blueprint_overcharge", static_cast<double>(blueprint_overcharge));
        metrics.set("bad_reload_preserved", bad_reload_preserved);
        metrics.set("custom_systems_persisted", custom_systems_persisted);
        metrics.set("custom_systems_executed", custom_systems_executed);
        metrics.set("parallel_wave_width", parallel_wave_width);
        metrics.set("reflected_components", reflected_components);
        metrics.set("reflection_roundtrip_ok", reflection_roundtrip_ok);
        metrics.set("plugins_loaded", static_cast<uint64_t>(plugins_loaded));
        metrics.set("plugin_ticks", plugin_ticks);
        metrics.set("plugin_combat_ticks", plugin_combat_ticks);
        metrics.set("plugin_bt_calls", plugin_bt_calls);
        metrics.set("plugin_import_calls", plugin_import_calls);
        metrics.set("plugin_score", plugin_score);
        metrics.set("ai_agents", static_cast<uint64_t>(ai_agents));
        metrics.set("ai_stimuli", ai_stimuli);
        metrics.set("nav_polys", nav_polys);
        metrics.set("nav_detour", nav_detour);
        metrics.set("crowd_agents", crowd_agents);
        metrics.set("particles_alive", particles_alive);
        metrics.set("ribbon_verts", ribbon_verts);
        metrics.set("audio_voices", audio_voices);
        metrics.set("local_lights", local_lights);
        metrics.set("custom_mats", static_cast<uint64_t>(custom_mats));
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
        metrics.set("mp_handoffs", mp_final_stats.handoffs_completed);
        metrics.set("mp_lag_hits", mp_final_stats.lag_comp_hits);
        metrics.set("mp_dropped_loss", mp_impair_telem.dropped_loss);
        metrics.set("mp_reordered", mp_impair_telem.reordered);
        metrics.set("mp_duplicated", mp_impair_telem.duplicated);
        metrics.set("mp_avg_delay_ms", mp_impair_telem.avg_added_delay_ms);
        metrics.set("shader_dir", shader_dir_str);
        metrics.set("shader_dir_source", shader_dir_source);
        metrics.set("external_shaders_loaded", static_cast<uint64_t>(external_shaders_loaded));
        metrics.set("ddgi", ddgi_on);
        metrics.set("vgeo", vgeo_on);
        metrics.set("vt", vt_on);
        metrics.set("rt", rt_on);
        metrics.set("upscale", up_on);
        metrics.set("cloth_hair", ch_on);
        metrics.set("atmosphere", atmo_on);
        metrics.set("clouds", clouds_on);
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
            report_write_ok = false;
        } else {
            const std::string payload = scene::dump_json(root, 2) + "\n";
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (!ofs.good()) report_write_ok = false;
        }
    }

    if (opts.verify_completion && !all_completion_passed) {
        std::fprintf(stderr,
                     "SolarisVanguard --verify-completion FAILED (%zu unmet criteria, live_bytes=%llu):\n",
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
                     "SolarisVanguard verification failure (live_bytes=%llu, replay_ok=%d, save_ok=%d, pause=%d, err=%s)\n",
                     static_cast<unsigned long long>(live_bytes),
                     replay_ok ? 1 : 0,
                     save_ok ? 1 : 0,
                     pause_menu_ok ? 1 : 0,
                     runtime_error_msg.empty() ? "none" : runtime_error_msg.c_str());
        return 1;
    }
    return 0;
}
