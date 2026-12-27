#include "stratum/animation/animation_system.hpp"
#include "stratum/animation/blend_space.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/layers.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/assets/virtual_texture.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/audio/audio_types.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace stratum;

struct DemoOptions {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    bool headless = false;
    bool nextgen = false;
    bool enable_gi = false;
    bool enable_vgeo = false;
    bool no_mesh_shader = false;
    bool enable_vt = false;
    bool enable_rt = false;
    bool rt_flag_seen = false;
    bool enable_upscale = false;
    bool upscale_bilinear_only = false;
    render::UpscalerBackend upscale_backend = render::UpscalerBackend::Auto;
    render::UpscalerQuality upscale_quality = render::UpscalerQuality::Quality;
    float upscale_sharpness = 0.35f;
    bool enable_cloth_hair = false;
    bool enable_clouds = false;
    bool sun_elevation_override = false;
    float sun_elevation_deg = 42.0f;
    bool cloud_coverage_override = false;
    float cloud_coverage = 0.54f;
    bool multiplayer_stress = false;
    uint32_t mp_clients = 32u;
    uint32_t mp_shards = 4u;
    uint32_t mp_entities = 256u;
    bool sun_only = false;
    bool no_morph = false;
    bool no_particles = false;
    bool no_terrain = false;
    bool no_foliage = false;
    bool no_streaming = false;
    bool no_custom_mat = false;
    bool no_intro = false;
    bool no_plugin = false;
    bool no_blueprint = false;
    bool verify_save_reload = false;
    bool frames_specified = false;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path scene_path;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path replay_out_path;
    std::filesystem::path replay_in_path;
    std::filesystem::path profile_trace_path;
    std::filesystem::path save_slot_path;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --headless            Run offscreen without a display server (default 90 frames)\n"
                 "  --frames <N>          Number of frames to simulate & render\n"
                 "  --width <W>           Viewport width (default 1280)\n"
                 "  --height <H>          Viewport height (default 720)\n"
                 "  --backend <name>      Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
                 "  --scene <path>        Path to .stscene (defaults to citadel.stscene)\n"
                 "  --dump-ppm <path>     Write final rendered frame to a binary P6 PPM file\n"
                 "  --replay-out <path>   Record deterministic .streplay trace to file\n"
                 "  --replay-in <path>    Play back & verify deterministic .streplay trace\n"
                 "  --profile-trace <p>   Capture Rank 16 CPU+GPU profile and export Chrome Trace JSON\n"
                 "  --save-slot <path>    Save Rank 19 .stsave / .stsave.json checkpoint slot\n"
                 "  --verify-save-reload  Run mid-run save, corrupt rejection, mutation, and exact reload test\n"
                 "  --nextgen             Enable full Next-Gen post-processing stack (SSAO/SSR/Bloom/TAA)\n"
                 "  --p3-all              Enable ALL P3 systems simultaneously (NextGen + DDGI + VGeo + 8K VT + RT + Upscale + Cloth/Hair + Clouds + Blueprint)\n"
                 "  --gi                  Enable Rank 26 Geometry-Aware Dynamic Diffuse GI (Voxel-Card DDGI)\n"
                 "  --no-gi               Disable Rank 26 Dynamic Diffuse GI for A/B comparison\n"
                 "  --vgeo                Enable Rank 27 Virtualized Geometry (Cluster DAG + Mesh Shaders + Hi-Z)\n"
                 "  --no-vgeo             Disable Rank 27 Virtualized Geometry\n"
                 "  --no-mesh-shader      Force universal indirect fallback path when --vgeo is active\n"
                 "  --vt                  Enable Rank 28 Virtual Texturing (8K Sparse-Page VT inside <= 16 MiB)\n"
                 "  --no-vt               Disable Rank 28 Virtual Texturing for A/B comparison\n"
                 "  --rt                  Enable Rank 29 Hardware Ray Tracing (RT Soft Shadows, SBT Reflections, RT-DDGI)\n"
                 "  --no-rt               Disable Rank 29 Hardware Ray Tracing for A/B comparison (same mirror showcase)\n"
                 "  --upscale <mode>      Enable Rank 30 Temporal Upscaling: auto|tsr|fsr|dlss|plugin|bilinear|off\n"
                 "  --upscale-quality <q> Upscale quality: native|ultra_quality|quality|balanced|performance|ultra_performance\n"
                 "  --cloth-hair          Enable Rank 31 XPBD Cloth & Hair (banners, Guardian cape, Hero hair)\n"
                 "  --no-cloth-hair       Disable Rank 31 XPBD Cloth & Hair for A/B comparison\n"
                 "  --clouds              Enable Rank 32 Hillaire Sky-Atmosphere LUTs & Volumetric Clouds\n"
                 "  --no-clouds           Disable Rank 32 Sky-Atmosphere & Volumetric Clouds for A/B comparison\n"
                 "  --sun-elevation <deg> Override solar elevation in degrees (e.g. 5=sunset, 55=noon)\n"
                 "  --cloud-coverage <c>  Override volumetric cloud coverage in [0..1] (e.g. 0.52=cumulus, 0.92=overcast)\n"
                 "  --multiplayer-stress  Enable Rank 33 live multi-shard server stress + lag-comp HUD telemetry\n"
                 "  --mp-clients <N>      Simulated loopback clients for --multiplayer-stress (default 32)\n"
                 "  --mp-shards <S>       Spatial shard count for --multiplayer-stress (default 4)\n"
                 "  --mp-entities <E>     Replicated entity count for --multiplayer-stress (default 256)\n"
                 "  --sun-only            Disable Rank 11 advanced lighting/fog/local lights for comparison\n"
                 "  --no-morph            Force morph target weights to 0.0 for blendshape comparison\n"
                 "  --no-particles        Disable Rank 15 particle emitters & ribbon trails for A/B comparison\n"
                 "  --no-terrain          Disable Rank 17 Citadel landscape terrain for A/B comparison\n"
                 "  --no-foliage          Disable Rank 23 procedural instanced foliage for A/B comparison\n"
                 "  --no-streaming        Disable Rank 18 outer Citadel outpost world streaming for A/B comparison\n"
                 "  --no-custom-mat       Disable Rank 20 custom .stmat shader pipelines for A/B comparison\n"
                 "  --no-intro            Disable Rank 24 Citadel intro cinematic sequence for A/B comparison\n"
                 "  --no-plugin           Disable Rank 25 dynamically loaded sample_plugin for A/B comparison\n"
                 "  --no-blueprint        Disable Rank 34 .stbp visual Blueprint script execution for A/B comparison\n"
                 "  --help                Show this help text\n",
                 argv0);
}

bool parse_u32(std::string_view sv, uint32_t& out) {
    if (sv.empty()) return false;
    uint64_t v = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + static_cast<uint64_t>(c - '0');
        if (v > UINT32_MAX) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_cli(int argc, char** argv, DemoOptions& opts, bool& help_requested) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            help_requested = true;
            return true;
        }
        if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--nextgen") {
            opts.nextgen = true;
        } else if (arg == "--p3-all") {
            opts.nextgen = true;
            opts.enable_gi = true;
            opts.enable_vgeo = true;
            opts.enable_vt = true;
            opts.enable_rt = true;
            opts.rt_flag_seen = true;
            opts.enable_upscale = true;
            opts.upscale_bilinear_only = false;
            opts.upscale_backend = render::UpscalerBackend::Auto;
            opts.upscale_quality = render::UpscalerQuality::Quality;
            opts.enable_cloth_hair = true;
            opts.enable_clouds = true;
        } else if (arg == "--gi") {
            opts.enable_gi = true;
        } else if (arg == "--no-gi") {
            opts.enable_gi = false;
        } else if (arg == "--vgeo") {
            opts.enable_vgeo = true;
        } else if (arg == "--no-vgeo") {
            opts.enable_vgeo = false;
        } else if (arg == "--no-mesh-shader") {
            opts.no_mesh_shader = true;
        } else if (arg == "--vt") {
            opts.enable_vt = true;
        } else if (arg == "--no-vt") {
            opts.enable_vt = false;
        } else if (arg == "--rt") {
            opts.enable_rt = true;
            opts.rt_flag_seen = true;
        } else if (arg == "--no-rt") {
            opts.enable_rt = false;
            opts.rt_flag_seen = true;
        } else if (arg == "--upscale" && i + 1 < argc) {
            const std::string_view mode(argv[++i]);
            if (mode == "off" || mode == "none") {
                opts.enable_upscale = false;
                opts.upscale_bilinear_only = false;
            } else if (mode == "bilinear") {
                opts.enable_upscale = true;
                opts.upscale_bilinear_only = true;
                opts.upscale_backend = render::UpscalerBackend::NativeTsr;
            } else {
                render::UpscalerBackend parsed{};
                if (!render::parse_upscaler_backend(mode, parsed)) return false;
                opts.enable_upscale = true;
                opts.upscale_bilinear_only = false;
                opts.upscale_backend = parsed;
            }
        } else if (arg == "--upscale-quality" && i + 1 < argc) {
            render::UpscalerQuality parsed{};
            if (!render::parse_upscaler_quality(argv[++i], parsed)) return false;
            opts.upscale_quality = parsed;
        } else if (arg == "--cloth-hair") {
            opts.enable_cloth_hair = true;
        } else if (arg == "--no-cloth-hair") {
            opts.enable_cloth_hair = false;
        } else if (arg == "--clouds") {
            opts.enable_clouds = true;
        } else if (arg == "--no-clouds") {
            opts.enable_clouds = false;
        } else if (arg == "--sun-elevation" && i + 1 < argc) {
            try {
                opts.sun_elevation_deg = std::clamp(std::stof(argv[++i]), -20.0f, 89.0f);
                opts.sun_elevation_override = true;
            } catch (...) {
                return false;
            }
        } else if (arg == "--cloud-coverage" && i + 1 < argc) {
            try {
                opts.cloud_coverage = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
                opts.cloud_coverage_override = true;
            } catch (...) {
                return false;
            }
        } else if (arg == "--multiplayer-stress") {
            opts.multiplayer_stress = true;
        } else if (arg == "--mp-clients" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.mp_clients) || opts.mp_clients == 0u || opts.mp_clients > 256u) return false;
        } else if (arg == "--mp-shards" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.mp_shards) || opts.mp_shards == 0u || opts.mp_shards > 16u) return false;
        } else if (arg == "--mp-entities" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.mp_entities) || opts.mp_entities == 0u || opts.mp_entities > 4096u) return false;
        } else if (arg == "--sun-only") {
            opts.sun_only = true;
        } else if (arg == "--no-morph") {
            opts.no_morph = true;
        } else if (arg == "--no-particles") {
            opts.no_particles = true;
        } else if (arg == "--no-terrain") {
            opts.no_terrain = true;
        } else if (arg == "--no-foliage") {
            opts.no_foliage = true;
        } else if (arg == "--no-streaming") {
            opts.no_streaming = true;
        } else if (arg == "--no-custom-mat") {
            opts.no_custom_mat = true;
        } else if (arg == "--no-intro") {
            opts.no_intro = true;
        } else if (arg == "--no-plugin") {
            opts.no_plugin = true;
        } else if (arg == "--no-blueprint") {
            opts.no_blueprint = true;
        } else if (arg == "--verify-save-reload") {
            opts.verify_save_reload = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.frames)) return false;
            opts.frames_specified = true;
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.width) || opts.width == 0) return false;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.height) || opts.height == 0) return false;
        } else if (arg == "--backend" && i + 1 < argc) {
            if (!rhi::parse_rhi_backend(argv[++i], opts.backend)) return false;
        } else if (arg == "--scene" && i + 1 < argc) {
            opts.scene_path = argv[++i];
        } else if (arg == "--dump-ppm" && i + 1 < argc) {
            opts.dump_ppm_path = argv[++i];
        } else if (arg == "--replay-out" && i + 1 < argc) {
            opts.replay_out_path = argv[++i];
        } else if (arg == "--replay-in" && i + 1 < argc) {
            opts.replay_in_path = argv[++i];
        } else if (arg == "--profile-trace" && i + 1 < argc) {
            opts.profile_trace_path = argv[++i];
        } else if (arg == "--save-slot" && i + 1 < argc) {
            opts.save_slot_path = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    if (opts.headless && !opts.frames_specified) {
        opts.frames = 90u;
    }
    return true;
}

std::filesystem::path resolve_demo_scene(const std::filesystem::path& explicit_path, const char* argv0) {
    if (!explicit_path.empty()) return explicit_path;
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    const auto self_exe = core::os_executable_path();
    if (!self_exe.empty() && self_exe.has_parent_path()) {
        candidates.push_back(self_exe.parent_path() / "scenes" / "citadel.stscene");
    }
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path p(argv0);
        if (p.has_parent_path()) {
            candidates.push_back(p.parent_path() / "scenes" / "citadel.stscene");
        }
    }
    candidates.emplace_back("scenes/citadel.stscene");
    candidates.emplace_back("samples/stratum_demo/scenes/citadel.stscene");
#ifdef STRATUM_DEMO_ROOT_DIR
    candidates.push_back(std::filesystem::path(STRATUM_DEMO_ROOT_DIR) / "scenes" / "citadel.stscene");
#endif
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec) && std::filesystem::is_regular_file(c, ec)) {
            return c;
        }
    }
    return candidates.front();
}

std::filesystem::path resolve_demo_sample_plugin(const char* argv0) {
#ifdef STRATUM_DEMO_SAMPLE_PLUGIN_NAME
    const std::string fname(STRATUM_DEMO_SAMPLE_PLUGIN_NAME);
#else
    const std::string fname = std::string("libsample_plugin") + std::string(core::os_shared_library_extension());
#endif
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    const auto self_exe = core::os_executable_path();
    if (!self_exe.empty() && self_exe.has_parent_path()) {
        candidates.push_back(self_exe.parent_path() / "plugins" / fname);
        candidates.push_back(self_exe.parent_path().parent_path() / "sample_plugin" / fname);
    }
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path p(argv0);
        if (p.has_parent_path()) {
            candidates.push_back(p.parent_path() / "plugins" / fname);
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

audio::AudioClip make_synth_tone(float freq_hz, float duration_sec, float decay) {
    audio::AudioClip clip{};
    clip.sample_rate = audio::kCanonicalSampleRate;
    clip.channels = 1;
    const uint32_t frames = static_cast<uint32_t>(std::max(1.0f, duration_sec * static_cast<float>(clip.sample_rate)));
    clip.frame_count = frames;
    clip.samples.resize(frames);
    for (uint32_t i = 0; i < frames; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(clip.sample_rate);
        const float env = std::exp(-decay * t);
        clip.samples[i] = 0.55f * env * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * t);
    }
    return clip;
}

} // namespace

int main(int argc, char** argv) {
    DemoOptions opts{};
    bool help_requested = false;
    if (!parse_cli(argc, argv, opts, help_requested)) {
        print_usage(argv[0]);
        return 1;
    }
    if (help_requested) {
        print_usage(argv[0]);
        return 0;
    }

    const std::filesystem::path scene_path = resolve_demo_scene(opts.scene_path, argv[0]);
    core::log_info("StratumDemo", "Loading playable citadel demo scene: {}", scene_path.string());

    bool adv_on = false;
    uint32_t local_light_count = 0u;
    float disp = 0.0f;
    float root_motion_dist = 0.0f;
    float last_ik2_err = 0.0f;
    float last_fabrik_err = 0.0f;
    uint32_t anim_events_fired = 0u;
    uint32_t audio_voices_triggered = 0u;
    float final_morph_w0 = 0.0f;
    bool checkpoint_reached = false;
    bool replay_verified = true;
    uint32_t nav_poly_count = 0u;
    bool nav_detour_ok = false;
    uint32_t crowd_agent_count = 0u;
    float crowd_total_travel = 0.0f;
    float crowd_min_clear = 99.0f;
    uint32_t particles_alive = 0u;
    uint64_t sub_emits = 0u;
    uint32_t ribbon_verts = 0u;
    uint64_t prof_frames = 0u;
    size_t prof_cpu_zones = 0u;
    uint64_t prof_gpu_spans = 0u;
    uint32_t terrain_chunks = 0u;
    uint32_t terrain_lods = 0u;
    float terrain_height = 0.0f;
    uint32_t foliage_layers = 0u;
    uint32_t foliage_instances = 0u;
    uint32_t foliage_visible = 0u;
    uint32_t stream_loaded = 0u;
    uint32_t stream_hlod = 0u;
    uint64_t stream_migrations = 0u;
    uint64_t stream_evicted = 0u;
    bool save_ok = false;
    size_t save_bytes = 0u;
    size_t custom_mats = 0u;
    uint32_t custom_mat_draws = 0u;
    size_t anim_graphs = 0u;
    std::string anim_graph_state = "none";
    size_t ai_agents = 0u;
    size_t ai_alerts = 0u;
    uint64_t ai_stimuli = 0u;
    uint32_t seq_cues = 0u;
    bool seq_cam_restored = false;
    size_t plugins_loaded = 0u;
    uint64_t plugin_ticks = 0ULL;
    uint64_t plugin_bt_calls = 0ULL;
    bool ddgi_on = false;
    uint32_t ddgi_probes = 0u;
    float ddgi_ms = 0.0f;
    bool vgeo_on = false;
    bool vgeo_ms_active = false;
    uint32_t vgeo_clusters = 0u;
    uint32_t vgeo_culled = 0u;
    uint32_t vgeo_tris = 0u;
    float vgeo_ms = 0.0f;
    bool vt_on = false;
    uint32_t vt_resident = 0u;
    uint64_t vt_streamed = 0ULL;
    uint64_t vt_evicted = 0ULL;
    double vt_vram_mb = 0.0;
    uint32_t vt_finest_mip = 255u;
    float vt_ms = 0.0f;
    bool rt_on = false;
    uint32_t rt_blas = 0u;
    uint32_t rt_tlas = 0u;
    uint32_t rt_refits = 0u;
    bool rt_gi_on = false;
    float rt_ms = 0.0f;
    bool up_on = false;
    std::string up_backend = "none";
    uint32_t up_rw = 0u;
    uint32_t up_rh = 0u;
    uint32_t up_dw = 0u;
    uint32_t up_dh = 0u;
    bool up_ngx = false;
    float up_ms = 0.0f;
    bool ch_on = false;
    uint32_t ch_cloth_verts = 0u;
    uint32_t ch_hair_strands = 0u;
    float ch_ms = 0.0f;
    bool atmo_on = false;
    bool clouds_on = false;
    float clouds_atmo_ms = 0.0f;
    network::DedicatedServerStats mp_final_stats{};
    size_t bp_scripts_loaded = 0u;
    float bp_ticks = 0.0f;
    float bp_charge = 0.0f;
    bool bp_unlocked = false;
    float bp_gate_y = 0.0f;
    std::string active_backend_name = "vulkan";
    int64_t relic_score = 0;
    double hero_hp = 100.0;
    const bool enable_profiler = !opts.profile_trace_path.empty();

    struct ProfilerSessionGuard {
        bool active = false;
        ~ProfilerSessionGuard() noexcept {
            if (active) {
                core::Profiler::shutdown();
            }
        }
    } prof_guard{enable_profiler};

    if (enable_profiler) {
        core::Profiler::clear();
        core::Profiler::set_enabled(true);
        core::Profiler::set_thread_name("DemoMain");
    }

    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.backend = opts.backend;
        cfg.headless = opts.headless;
        cfg.enable_renderer = true;
        cfg.enable_animation = true;
        cfg.enable_ui = true;
        cfg.enable_audio = true;
        cfg.enable_scripts = !opts.no_blueprint;
        cfg.enable_particles = !opts.no_particles;
        cfg.auto_step_character_controllers = false;
        cfg.enable_job_system = true;
        cfg.width = opts.width;
        cfg.height = opts.height;
        cfg.title = "Stratum Citadel Demo";
        cfg.nextgen = opts.nextgen;
        cfg.enable_ddgi = opts.enable_gi;
        cfg.enable_virtual_geometry = opts.enable_vgeo;
        cfg.prefer_mesh_shaders = !opts.no_mesh_shader;
        cfg.enable_virtual_texturing = opts.enable_vt;
        cfg.enable_ray_tracing = opts.enable_rt;
        cfg.rt_shadows = opts.enable_rt;
        cfg.rt_reflections = opts.enable_rt;
        cfg.rt_gi = opts.enable_rt && opts.enable_gi;
        cfg.enable_upscaling = opts.enable_upscale;
        cfg.upscaler_backend = opts.upscale_backend;
        cfg.upscaler_quality = opts.upscale_quality;
        cfg.upscaler_sharpness = opts.upscale_sharpness;
        cfg.upscaler_bilinear_only = opts.upscale_bilinear_only;
        cfg.enable_cloth_hair = opts.enable_cloth_hair;
        cfg.enable_atmosphere = opts.enable_clouds;
        cfg.enable_volumetric_clouds = opts.enable_clouds;
        cfg.scene_path = scene_path;
        if (!opts.no_plugin) {
            const std::filesystem::path plugin_path = resolve_demo_sample_plugin(argv[0]);
            if (!plugin_path.empty()) {
                cfg.plugin_paths.push_back(plugin_path);
            }
        }

        ecs::Entity player_ent = ecs::Entity::null();
        ecs::Entity brazier_ent = ecs::Entity::null();
        ecs::Entity crystal_vfx_ent = ecs::Entity::null();
        ecs::Entity orb_ent = ecs::Entity::null();
        ecs::Entity guardian_cape_ent = ecs::Entity::null();
        ecs::Entity hero_hair_ent = ecs::Entity::null();
        ecs::Entity citadel_sky_ent = ecs::Entity::null();
        ecs::Entity sanctum_gate_ent = ecs::Entity::null();
        physics::CharacterController cc;
        Vec3 start_pos = Vec3::zero();
        Vec3 last_pos = Vec3::zero();
        float elapsed_sim = 0.0f;

        audio::ClipId footstep_clip_id = 0;
        audio::ClipId chime_clip_id = 0;

        int32_t j_spine = -1;
        int32_t j_sh_r = -1, j_el_r = -1, j_hd_r = -1;
        int32_t j_sh_l = -1, j_el_l = -1, j_hd_l = -1;
        size_t ik2_idx = SIZE_MAX;
        size_t fabrik_idx = SIZE_MAX;

        ui::UiNodeId status_label{};
        ui::UiNodeId anim_label{};
        ui::UiNodeId bp_label{};
        ui::UiNodeId progress_bar{};

        // Rank 33 Large-Scale Multiplayer Stress Server & Telemetry HUD nodes
        network::DedicatedServer mp_server;
        float mp_tick_accum = 0.0f;
        ui::UiNodeId mp_topo_label{};
        ui::UiNodeId mp_handoff_label{};
        ui::UiNodeId mp_lagcomp_label{};
        ui::UiNodeId mp_bw_label{};
        ui::UiNodeId mp_lod_label{};
        ui::UiNodeId mp_bw_bar{};

        // Rank 14 Navigation Mesh, Dynamic Obstacle Manager & Multi-Agent Crowd
        nav::NavMesh navmesh;
        nav::NavObstacleManager nav_obstacles;
        nav::CrowdManager crowd;
        struct SentinelBinding {
            nav::CrowdAgentHandle handle = nav::kInvalidCrowdAgent;
            ecs::Entity entity = ecs::Entity::null();
            float visual_y_offset = 0.45f;
            Vec3 prev_pos{0.0f, 0.0f, 0.0f};
        };
        std::vector<SentinelBinding> sentinel_bindings;

        runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](runtime::EngineRuntime& r) {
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
            if (auto it = r.entity_map().lights.find("ForgeBrazier"); it != r.entity_map().lights.end()) {
                brazier_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("CrystalBeaconVfx"); it != r.entity_map().entities.end()) {
                crystal_vfx_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("PhysicsOrb"); it != r.entity_map().entities.end()) {
                orb_ent = it->second;
            }
            if (auto it = r.entity_map().entities.find("SanctumBeaconGate"); it != r.entity_map().entities.end()) {
                sanctum_gate_ent = it->second;
            }

            r.world().each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { ++local_light_count; });
            r.world().each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { ++local_light_count; });
            r.world().each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { ++local_light_count; });

            if (opts.sun_only && r.renderer().is_initialized()) {
                render::RendererConfig rcfg = r.renderer().config();
                rcfg.enable_advanced_lighting = false;
                (void)r.renderer().set_config(rcfg);
            }

            // Rank 28 Virtual Texturing showcase: 8K (8192x8192 = 256 MiB virtual) Citadel stonework/rune floor
            // & 8K geological mountain terrain detail streamed dynamically inside a strict <= 16 MiB VRAM cache!
            if (opts.enable_vt && r.renderer().is_initialized()) {
                const uint64_t vt_floor_id = assets::AssetRegistry::compute_asset_id("vt://citadel_stone_runes_8k");
                const uint64_t vt_land_id = assets::AssetRegistry::compute_asset_id("vt://citadel_terrain_8k");

                assets::ProceduralVirtualTextureSource floor_src{};
                floor_src.virtual_width = 8192u;
                floor_src.virtual_height = 8192u;
                floor_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
                floor_src.wrap_mode = assets::VirtualTextureWrapMode::Repeat;
                if (r.renderer().register_procedural_virtual_texture(vt_floor_id, floor_src, 1.0f).has_value()) {
                    if (auto fit = r.entity_map().entities.find("CourtyardFloor");
                        fit != r.entity_map().entities.end()) {
                        if (auto* fmat = r.world().get<ecs::MaterialComponent>(fit->second)) {
                            fmat->virtual_tex_id = vt_floor_id;
                            fmat->base_color = {0.94f, 0.94f, 0.94f, 1.0f};
                            fmat->roughness = 0.56f;
                        }
                    }
                    for (const char* ename : {"Pillar_West", "Pillar_East"}) {
                        if (auto pit = r.entity_map().entities.find(ename);
                            pit != r.entity_map().entities.end()) {
                            if (auto* pmat = r.world().get<ecs::MaterialComponent>(pit->second)) {
                                pmat->virtual_tex_id = vt_floor_id;
                                pmat->base_color = {0.88f, 0.88f, 0.90f, 1.0f};
                            }
                        }
                    }
                }

                assets::ProceduralVirtualTextureSource land_src{};
                land_src.virtual_width = 8192u;
                land_src.virtual_height = 8192u;
                land_src.pattern = assets::ProceduralVtPattern::TerrainBiomeDetail;
                land_src.wrap_mode = assets::VirtualTextureWrapMode::Repeat;
                if (r.renderer().register_procedural_virtual_texture(vt_land_id, land_src, 2.0f).has_value()) {
                    r.renderer().set_terrain_virtual_texture(vt_land_id, 2.0f, 0.52f);
                }
            }

            // Rank 29 Hardware Ray Tracing showcase (spawned for BOTH --rt and --no-rt for apples-to-apples A/B):
            //   - Polished obsidian Courtyard floor & glossy Sanctum pillars
            //   - Front-facing chrome Mirror Shield + polished Chrome Orb
            //   - Vivid glowing Sanctum Portal Arch strictly BEHIND MainCamera (z = +17.0 > cam_z = 11.5)
            //     so hardware SBT reflections reveal it vividly while SSR (--no-rt) cannot see behind the camera!
            if (opts.rt_flag_seen) {
                if (auto fit = r.entity_map().entities.find("CourtyardFloor");
                    fit != r.entity_map().entities.end()) {
                    if (auto* fmat = r.world().get<ecs::MaterialComponent>(fit->second)) {
                        fmat->roughness = opts.enable_vt ? 0.14f : 0.07f;
                        fmat->metallic = 0.16f;
                    }
                }
                for (const char* pname : {"Pillar_West", "Pillar_East"}) {
                    if (auto pit = r.entity_map().entities.find(pname);
                        pit != r.entity_map().entities.end()) {
                        if (auto* pmat = r.world().get<ecs::MaterialComponent>(pit->second)) {
                            pmat->roughness = 0.08f;
                            pmat->metallic = 0.82f;
                        }
                    }
                }

                auto cube_id = r.assets().load_mesh("proc://cube");
                auto sphere_id = r.assets().load_mesh("proc://sphere");
                if (cube_id.has_value()) {
                    // Front-facing Polished Chrome Sanctum Mirror Shield mounted on GiArch center divider
                    const ecs::Entity mirror_shield = r.world().create_entity();
                    r.world().add_component(mirror_shield, ecs::TransformComponent{
                        .position = {0.0f, 2.1f, -4.85f},
                        .scale = {2.1f, 3.6f, 0.18f},
                        .dirty = true
                    });
                    r.world().add_component(mirror_shield, ecs::MeshRendererComponent{
                        .mesh_asset_id = *cube_id,
                        .bounds_min = {-0.5f, -0.5f, -0.5f},
                        .bounds_max = { 0.5f,  0.5f,  0.5f},
                        .visible = true,
                        .cast_shadows = true
                    });
                    r.world().add_component(mirror_shield, ecs::MaterialComponent{
                        .base_color = {0.16f, 0.17f, 0.20f, 1.0f},
                        .metallic = 0.96f,
                        .roughness = 0.025f
                    });

                    // Off-Screen Radiant Sanctum Portal Arch strictly BEHIND MainCamera (z = +17.0)
                    struct ArchBeam {
                        Float3 pos;
                        Float3 scale;
                        Float4 color;
                    };
                    const ArchBeam beams[3] = {
                        {{-3.4f, 3.2f, 17.2f}, {1.2f, 6.4f, 0.9f}, {1.0f, 0.08f, 0.74f, 1.0f}}, // Magenta West Pillar
                        {{ 3.4f, 3.2f, 17.2f}, {1.2f, 6.4f, 0.9f}, {0.06f, 0.90f, 1.0f, 1.0f}}, // Cyan East Pillar
                        {{ 0.0f, 6.0f, 17.2f}, {8.2f, 1.2f, 0.9f}, {1.0f, 0.78f, 0.12f, 1.0f}}, // Gold Lintel
                    };
                    for (const ArchBeam& bm : beams) {
                        const ecs::Entity be = r.world().create_entity();
                        r.world().add_component(be, ecs::TransformComponent{
                            .position = bm.pos,
                            .scale = bm.scale,
                            .dirty = true
                        });
                        r.world().add_component(be, ecs::MeshRendererComponent{
                            .mesh_asset_id = *cube_id,
                            .bounds_min = {-0.5f, -0.5f, -0.5f},
                            .bounds_max = { 0.5f,  0.5f,  0.5f},
                            .visible = true,
                            .cast_shadows = false
                        });
                        r.world().add_component(be, ecs::MaterialComponent{
                            .base_color = bm.color,
                            .metallic = 0.0f,
                            .roughness = 0.35f,
                            .emissive = 4.8f
                        });
                    }
                }
                if (sphere_id.has_value()) {
                    // Polished Chrome Sanctum Orb in foreground right reflecting both courtyard & off-screen arch
                    const ecs::Entity chrome_orb = r.world().create_entity();
                    r.world().add_component(chrome_orb, ecs::TransformComponent{
                        .position = {3.2f, 1.15f, 4.2f},
                        .scale = {1.35f, 1.35f, 1.35f},
                        .dirty = true
                    });
                    r.world().add_component(chrome_orb, ecs::MeshRendererComponent{
                        .mesh_asset_id = *sphere_id,
                        .bounds_min = {-0.5f, -0.5f, -0.5f},
                        .bounds_max = { 0.5f,  0.5f,  0.5f},
                        .visible = true,
                        .cast_shadows = true
                    });
                    r.world().add_component(chrome_orb, ecs::MaterialComponent{
                        .base_color = {0.20f, 0.21f, 0.24f, 1.0f},
                        .metallic = 0.98f,
                        .roughness = 0.02f
                    });
                }
                ecs::propagate_transforms(r.world());
            }

            // Rank 27 Virtualized Geometry showcase: 3 high-poly (51.5k-tri each) sculpted monoliths
            // positioned at near, mid, and far distances to demonstrate continuous LOD DAG cuts & zero cracks.
            if (opts.enable_vgeo) {
                if (auto mono_id = r.assets().load_mesh("proc://monolith"); mono_id.has_value()) {
                    struct MonolithSpec {
                        Float3 pos;
                        Float3 scale;
                        Float4 albedo;
                        float metallic;
                        float roughness;
                    };
                    const MonolithSpec specs[3] = {
                        {{-4.6f, 0.0f, 5.2f},   {0.82f, 0.85f, 0.82f}, {0.82f, 0.80f, 0.78f, 1.0f}, 0.12f, 0.48f}, // Near
                        {{ 5.4f, 0.0f, 1.0f},   {0.95f, 1.00f, 0.95f}, {0.78f, 0.82f, 0.85f, 1.0f}, 0.18f, 0.42f}, // Mid
                        {{ 7.6f, 4.8f, -18.0f}, {1.50f, 1.80f, 1.50f}, {0.74f, 0.77f, 0.82f, 1.0f}, 0.10f, 0.55f}, // Far
                    };
                    for (const MonolithSpec& ms : specs) {
                        const ecs::Entity me = r.world().create_entity();
                        r.world().add_component(me, ecs::TransformComponent{
                            .position = ms.pos,
                            .scale = ms.scale,
                            .dirty = true
                        });
                        r.world().add_component(me, ecs::MeshRendererComponent{
                            .mesh_asset_id = *mono_id,
                            .bounds_min = {-1.0f, 0.0f, -1.0f},
                            .bounds_max = { 1.0f, 4.4f,  1.0f},
                            .visible = true,
                            .cast_shadows = true
                        });
                        r.world().add_component(me, ecs::MaterialComponent{
                            .base_color = ms.albedo,
                            .metallic = ms.metallic,
                            .roughness = ms.roughness,
                            .emissive = 0.0f
                        });
                    }
                    ecs::propagate_transforms(r.world());
                }
            }

            // Rank 31 Advanced Cloth & Hair Showcase (--cloth-hair):
            //   1. Two billowing Citadel watchtower banners mounted on Pillar_West & Pillar_East + Courtyard Pennant
            //   2. Guardian skeletal cape attached via Rank 21 Spine bone pins & colliding with live body capsule
            //   3. Flowing Hero Marschner-shaded hair strands attached to Guardian Head bone & head/shoulder capsules
            if (opts.enable_cloth_hair) {
                struct BannerSpec {
                    const char* name;
                    Float3 pos;
                    Float4 color;
                    float width;
                    float height;
                    uint8_t pin_mode;
                    Float3 wind;
                    float turb;
                };
                const BannerSpec banners[3] = {
                    {"Banner_WestTower", {-5.35f, 4.95f, -2.65f}, {0.78f, 0.07f, 0.11f, 1.0f}, 1.45f, 2.85f, 0u, {2.3f, -0.35f, 3.6f}, 1.65f},
                    {"Banner_EastTower", { 5.35f, 4.95f, -2.65f}, {0.08f, 0.28f, 0.84f, 1.0f}, 1.45f, 2.85f, 0u, {2.0f, -0.35f, 3.4f}, 1.55f},
                    {"Banner_Courtyard", { 0.00f, 5.35f, -2.45f}, {0.92f, 0.62f, 0.08f, 1.0f}, 1.35f, 2.15f, 0u, {2.2f, -0.35f, 3.5f}, 1.60f},
                };
                for (const BannerSpec& bs : banners) {
                    const ecs::Entity be = r.world().create_entity();
                    ecs::NameComponent bnc{}; bnc.set_name(bs.name);
                    r.world().add_component(be, bnc);
                    r.world().add_component(be, ecs::TransformComponent{
                        .position = bs.pos,
                        .dirty = true
                    });
                    ecs::ClothComponent cl{};
                    cl.cols = 12u;
                    cl.rows = 18u;
                    cl.width = bs.width;
                    cl.bottom_width = bs.width;
                    cl.height = bs.height;
                    cl.pin_mode = bs.pin_mode;
                    cl.wind_velocity = bs.wind;
                    cl.wind_turbulence = bs.turb;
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
                        .base_color = bs.color,
                        .metallic = 0.06f,
                        .roughness = 0.46f,
                        .sheen = 0.95f,
                        .sheen_color = {1.0f, 0.94f, 0.84f}
                    });
                }

                if (player_ent.is_valid() && r.world().is_alive(player_ent)) {
                    const Float3 ppos = r.world().get<ecs::TransformComponent>(player_ent)->position;

                    // Guardian skeletal cape (Rank 21 Spine bone pins + live body capsule collision)
                    guardian_cape_ent = r.world().create_entity();
                    ecs::NameComponent cnc{}; cnc.set_name("GuardianCape");
                    r.world().add_component(guardian_cape_ent, cnc);
                    r.world().add_component(guardian_cape_ent, ecs::TransformComponent{
                        .position = {ppos.x, ppos.y + 0.73f, ppos.z - 0.56f},
                        .dirty = true
                    });
                    ecs::ClothComponent cape{};
                    cape.cols = 10u;
                    cape.rows = 14u;
                    cape.width = 1.05f;
                    cape.bottom_width = 1.65f;
                    cape.height = 1.45f;
                    cape.pin_mode = 3u; // CapeShoulders
                    cape.skeleton_entity_name = "Player";
                    cape.attach_bone_name = "Spine";
                    cape.attach_offset = {0.0f, 0.48f, -0.56f};
                    cape.has_body_capsule = true;
                    cape.capsule_entity_name = "Player";
                    cape.capsule_a = {0.0f, -0.65f, 0.0f};
                    cape.capsule_b = {0.0f,  0.65f, 0.0f};
                    cape.capsule_radius = 0.48f;
                    cape.wind_velocity = {1.8f, -0.45f, -2.5f};
                    cape.wind_turbulence = 1.15f;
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
                    r.world().add_component(guardian_cape_ent, cape);
                    r.world().add_component(guardian_cape_ent, ecs::MaterialComponent{
                        .base_color = {0.76f, 0.06f, 0.14f, 1.0f},
                        .metallic = 0.06f,
                        .roughness = 0.48f,
                        .sheen = 0.95f,
                        .sheen_color = {1.0f, 0.82f, 0.72f}
                    });

                    // Flowing Hero Marschner-shaded hair strands mounted on Guardian Head crown
                    hero_hair_ent = r.world().create_entity();
                    ecs::NameComponent hnc{}; hnc.set_name("HeroHair");
                    r.world().add_component(hero_hair_ent, hnc);
                    r.world().add_component(hero_hair_ent, ecs::TransformComponent{
                        .position = {ppos.x, ppos.y + 1.22f, ppos.z - 0.10f},
                        .dirty = true
                    });
                    ecs::HairComponent hair{};
                    hair.guide_strand_count = 64u;
                    hair.points_per_strand = 12u;
                    hair.child_strands_per_guide = 6u;
                    hair.spline_subdivisions = 2u;
                    hair.strand_length = 0.92f;
                    hair.root_width = 0.019f;
                    hair.tip_width = 0.0032f;
                    hair.scalp_radius = 0.26f;
                    hair.clump_radius = 0.020f;
                    hair.frizz_amplitude = 0.004f;
                    hair.wind_velocity = {2.2f, -0.35f, -1.8f};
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
                ecs::propagate_transforms(r.world());
            }

            // Rank 32 Physical Sky-Atmosphere (Hillaire 2020 LUTs) & Temporal Multi-Scattering Volumetric Clouds
            if (opts.enable_clouds) {
                citadel_sky_ent = r.world().create_entity();
                ecs::NameComponent snc{};
                snc.set_name("CitadelSky");
                r.world().add_component(citadel_sky_ent, snc);
                r.world().add_component(citadel_sky_ent, ecs::TransformComponent{});

                ecs::AtmosphereComponent ac{};
                ac.sun_elevation_deg = opts.sun_elevation_override ? opts.sun_elevation_deg : 38.0f;
                ac.sun_azimuth_deg = 172.0f; // Forward-facing behind Citadel peaks for dramatic golden-hour & silver lining
                ac.sun_illuminance = 18.0f;
                ac.aerial_perspective_strength = 1.15f;
                ac.multi_scattering_factor = 1.0f;
                ac.drive_directional_sun = true;
                ac.enabled = true;
                r.world().add_component(citadel_sky_ent, ac);

                ecs::VolumetricCloudComponent vc{};
                vc.altitude_bottom_m = 1350.0f;
                vc.altitude_top_m = 3900.0f;
                vc.coverage = opts.cloud_coverage_override ? opts.cloud_coverage : 0.54f;
                vc.density = 0.044f;
                vc.silver_lining_g0 = 0.78f;
                vc.silver_lining_g1 = -0.32f;
                vc.powder_strength = 0.85f;
                vc.wind_velocity = {26.0f, 0.0f, 12.0f};
                vc.shadow_strength = 0.68f;
                vc.noise_seed = 1337u;
                vc.enabled = true;
                r.world().add_component(citadel_sky_ent, vc);

                // Reduce legacy static exponential fog so physical Hillaire 3D Aerial Perspective leads
                r.world().each<ecs::EnvironmentComponent>([](ecs::Entity, ecs::EnvironmentComponent& env) {
                    env.fog_density = std::min(env.fog_density, 0.004f);
                });
            }

            if (opts.no_custom_mat) {
                r.world().each<ecs::MaterialComponent>([](ecs::Entity, ecs::MaterialComponent& mc) {
                    mc.custom_material_id = 0u;
                });
                if (r.renderer().is_initialized()) {
                    r.renderer().clear_custom_materials();
                }
            }

            if (opts.no_foliage) {
                r.world().each<ecs::FoliageComponent>([](ecs::Entity, ecs::FoliageComponent& fc) {
                    fc.visible = false;
                });
            }

            if (opts.no_terrain) {
                r.world().each<ecs::TerrainComponent>([](ecs::Entity, ecs::TerrainComponent& tc) {
                    tc.visible = false;
                    tc.enable_collider = false;
                });
                r.physics().sync_from_ecs(r.world());
            } else {
                // Probe live Rank 17 terrain elevation on eastern flanking hill via PhysicsWorld raycast
                const physics::RaycastHit thit = r.physics().raycast(
                    Vec3(15.0f, 30.0f, -4.0f), Vec3(0.0f, -1.0f, 0.0f), 60.0f);
                if (thit.hit) {
                    terrain_height = thit.point.y;
                }
            }

            // Register procedural spatial 3D footstep + checkpoint + intro horn audio clips
            if (r.audio() && r.audio()->is_initialized()) {
                footstep_clip_id = r.audio()->register_clip("proc://footstep_armored", make_synth_tone(125.0f, 0.12f, 24.0f));
                chime_clip_id = r.audio()->register_clip("proc://checkpoint_chime", make_synth_tone(660.0f, 0.25f, 10.0f));
                (void)r.audio()->register_clip("proc://intro_horn", make_synth_tone(220.0f, 0.32f, 5.5f));
            }

            // Configure Rank 21 Visual Animation Graph (guardian.stanim) or fallback Rank 12 stack on Player:
            //   - Idle <-> Patrol 2D BlendSpace (speed, strafe) + Root Motion + UpperBodySalute additive layer
            //   - 2-Bone IK (right arm -> PhysicsOrb) + 4-joint FABRIK IK (left arm -> ForgeBrazier)
            //   - Deterministic footstep AnimEvents firing 3D AudioSystem voices
            if (r.animation() && player_ent.is_valid()) {
                if (const auto* sm = r.world().get<ecs::SkinnedMeshComponent>(player_ent)) {
                    const uint64_t aid = sm->skeleton_asset_id;
                    if (const auto* asset = r.animation()->get_skinned_asset(aid)) {
                        const auto& skel = asset->skeleton;
                        j_spine = skel.find_joint("Spine");
                        j_sh_r = skel.find_joint("ShoulderR");
                        j_el_r = skel.find_joint("ElbowR");
                        j_hd_r = skel.find_joint("HandR");
                        j_sh_l = skel.find_joint("ShoulderL");
                        j_el_l = skel.find_joint("ElbowL");
                        j_hd_l = skel.find_joint("HandL");

                        if (r.animation()->has_anim_graph(player_ent)) {
                            const auto* ag = r.animation()->get_anim_graph(player_ent);
                            if (ag->two_bone_ik_count() > 0u) ik2_idx = 0u;
                            if (ag->fabrik_ik_count() > 0u) fabrik_idx = 0u;
                        } else {
                            // Legacy fallback when running custom scenes without an authored .stanim graph
                            for (uint32_t ci : {1u, 2u, 3u}) {
                                if (ci < asset->clips.size()) {
                                    const float dur = asset->clips[ci].duration_sec;
                                    r.animation()->add_clip_event(aid, ci, animation::AnimEvent{dur * 0.25f, "footstep_l", 1.0f});
                                    r.animation()->add_clip_event(aid, ci, animation::AnimEvent{dur * 0.75f, "footstep_r", 1.0f});
                                }
                            }

                            r.animation()->clear_layers(player_ent);

                            animation::AnimLayer loco{};
                            loco.name = "Locomotion2D";
                            loco.source = animation::AnimLayerSource::BlendSpace2D;
                            loco.looping = true;
                            loco.playing = true;
                            loco.weight = 1.0f;
                            loco.mask = animation::BoneMask::all(1.0f);
                            loco.blend_space_2d.add_sample(animation::BlendSample2D{{0.0f, 0.0f}, 0u, 1.0f});
                            loco.blend_space_2d.add_sample(animation::BlendSample2D{{0.45f, 0.0f}, 1u, 1.0f});
                            loco.blend_space_2d.add_sample(animation::BlendSample2D{{1.0f, 0.0f}, 2u, 1.0f});
                            loco.blend_space_2d.add_sample(animation::BlendSample2D{{0.25f, -1.0f}, 3u, 1.0f});
                            loco.blend_space_2d.add_sample(animation::BlendSample2D{{0.25f, 1.0f}, 3u, 1.0f});
                            loco.param_2d = {0.85f, 0.0f};
                            r.animation()->add_layer(player_ent, std::move(loco));

                            if (j_spine >= 0 && asset->clips.size() > 4u) {
                                animation::AnimLayer upper{};
                                upper.name = "UpperBodySaluteAdditive";
                                upper.source = animation::AnimLayerSource::Clip;
                                upper.clip_index = 4u;
                                upper.looping = true;
                                upper.playing = true;
                                upper.additive = true;
                                upper.weight = 0.25f;
                                upper.mask = animation::BoneMask::from_subtree(skel, static_cast<uint32_t>(j_spine), 1.0f);
                                r.animation()->add_layer(player_ent, std::move(upper));
                            }

                            r.animation()->set_root_motion_config(player_ent, animation::RootMotionConfig{
                                .enabled = true,
                                .root_joint_index = 0u,
                                .extract_xz = true,
                                .extract_y = false,
                                .extract_yaw = true,
                                .zero_extracted_in_pose = true
                            });

                            if (j_sh_r >= 0 && j_el_r >= 0 && j_hd_r >= 0) {
                                ik2_idx = r.animation()->add_two_bone_ik(player_ent, animation::TwoBoneIkParams{
                                    .root_joint = static_cast<uint32_t>(j_sh_r),
                                    .mid_joint = static_cast<uint32_t>(j_el_r),
                                    .end_joint = static_cast<uint32_t>(j_hd_r),
                                    .target_pos = Vec3(0.95f, 0.72f, 0.20f),
                                    .pole_target = Vec3(0.60f, 0.55f, -0.80f),
                                    .use_pole_target = true,
                                    .weight = 1.0f
                                });
                            }

                            if (j_spine >= 0 && j_sh_l >= 0 && j_el_l >= 0 && j_hd_l >= 0) {
                                animation::FabrikIkParams fparams{};
                                fparams.chain_joints = {
                                    static_cast<uint32_t>(j_spine),
                                    static_cast<uint32_t>(j_sh_l),
                                    static_cast<uint32_t>(j_el_l),
                                    static_cast<uint32_t>(j_hd_l)
                                };
                                fparams.target_pos = Vec3(-0.92f, 0.65f, 0.25f);
                                fparams.tolerance = 1e-4f;
                                fparams.max_iterations = 24u;
                                fparams.weight = 0.85f;
                                fparams.max_cone_angles_deg = {45.0f, 75.0f, 95.0f};
                                fabrik_idx = r.animation()->add_fabrik_ik(player_ent, std::move(fparams));
                            }
                        }

                        // Subscribe animation events -> spatial 3D AudioSystem footsteps & Rank 22 AI Hearing stimuli
                        r.animation()->add_event_callback([&](const animation::FiredAnimEvent& ev) {
                            ++anim_events_fired;
                            if (ev.name == "footstep_l" || ev.name == "footstep_r") {
                                if (r.audio() && r.audio()->is_initialized() && footstep_clip_id != 0) {
                                    const float pitch = (ev.name == "footstep_l") ? 0.96f : 1.05f;
                                    const auto vh = r.audio()->play_clip(
                                        footstep_clip_id, 0.7f, pitch, false, true, last_pos, Vec3::zero(), 1.0f, 25.0f);
                                    if (vh != audio::kInvalidVoice) {
                                        ++audio_voices_triggered;
                                    }
                                }
                                if (r.ai()) {
                                    (void)r.ai()->report_sound_stimulus(last_pos, 0.95f, player_ent, ev.name, 0u);
                                }
                            }
                        });

                        if (opts.no_morph) {
                            r.animation()->set_morph_weight_override(player_ent, 0u, 0.0f);
                            r.animation()->set_morph_weight_override(player_ent, 1u, 0.0f);
                        }
                    }
                }
            }

            // Build live Rank 14 NavMesh directly from Citadel scene geometry, add OffMeshLink,
            // dynamically carve CourtyardBarricade, verify detour path, and spawn crowd agents!
            {
                const nav::NavGeometryInput nav_geom = nav::collect_nav_geometry(r.world(), r.assets(), true);
                nav::NavMeshConfig nav_cfg{};
                nav_cfg.cell_size = 0.5f;
                nav_cfg.cell_height = 0.2f;
                nav_cfg.agent_radius = 0.35f;
                nav_cfg.agent_height = 1.8f;
                nav_cfg.max_slope_deg = 45.0f;
                nav_cfg.max_climb_height = 0.45f;
                nav_cfg.tile_size_cells = 16;
                nav_cfg.bounds_min = Float3{-20.0f, -2.0f, -14.0f};
                nav_cfg.bounds_max = Float3{20.0f, 12.0f, 10.0f};

                if (auto st = navmesh.build(nav_geom, nav_cfg); st) {
                    const Vec3 probe_a(-2.6f, 0.0f, -0.6f);
                    const Vec3 probe_b(2.6f, 0.0f, -0.6f);
                    float straight_len = 0.0f;
                    if (auto p_before = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b);
                        p_before && p_before->complete) {
                        straight_len = p_before->total_length;
                    }

                    // Bidirectional OffMeshLink shortcut across the upper courtyard gallery
                    nav::OffMeshLink shortcut{};
                    shortcut.start = Vec3(-5.2f, 0.0f, -5.5f);
                    shortcut.end = Vec3(5.2f, 0.0f, -5.5f);
                    shortcut.radius = 0.8f;
                    shortcut.cost_multiplier = 0.9f;
                    shortcut.bidirectional = true;
                    (void)navmesh.add_off_mesh_link(shortcut);

                    // Dynamically carve ECS NavObstacleComponent entities (CourtyardBarricade)
                    (void)nav_obstacles.sync_from_ecs(navmesh, r.world());
                    nav_poly_count = navmesh.total_poly_count();

                    if (auto p_after = nav::NavPathfinder::find_path(navmesh, probe_a, probe_b);
                        p_after && p_after->complete) {
                        nav_detour_ok = (straight_len > 1.0f && p_after->total_length > straight_len + 0.5f);
                    }

                    // Spawn crowd agents for all ECS NavAgentComponent entities
                    crowd.init(&navmesh, 32u);
                    r.set_crowd_manager(&crowd);
                    sentinel_bindings.clear();
                    r.world().each<ecs::TransformComponent, ecs::NavAgentComponent>(
                        [&](ecs::Entity ent, const ecs::TransformComponent& tf, ecs::NavAgentComponent& nac) {
                            if (!nac.enabled) return;
                            nav::CrowdAgentParams ap{};
                            ap.radius = nac.radius;
                            ap.height = nac.height;
                            ap.max_speed = nac.max_speed;
                            ap.max_acceleration = nac.max_acceleration;
                            const Vec3 start_p(tf.position.x, 0.0f, tf.position.z);
                            if (auto ah = crowd.add_agent(start_p, ap, ent); ah) {
                                nac.agent_handle = *ah;
                                if (nac.has_target) {
                                    (void)crowd.set_agent_target(*ah, Vec3(nac.target));
                                }
                                if (r.ai() && r.ai()->has_agent(ent)) {
                                    r.ai()->set_agent_crowd_handle(ent, *ah);
                                }
                                Vec3 init_p = start_p;
                                if (const auto* ag = crowd.get_agent(*ah)) {
                                    init_p = ag->position;
                                }
                                sentinel_bindings.push_back(SentinelBinding{*ah, ent, tf.position.y, init_p});
                            }
                        });
                    crowd_agent_count = crowd.active_agent_count();
                }
            }

            // Rank 18 Outer Citadel Outposts: attach asynchronous WorldStreamer around the courtyard hub
            if (!opts.no_streaming) {
                std::error_code sec;
                std::filesystem::path part_path = scene_path.parent_path() / "outposts" / "citadel_outposts.stpartition";
#ifdef STRATUM_DEMO_ROOT_DIR
                if (!std::filesystem::exists(part_path, sec)) {
                    part_path = std::filesystem::path(STRATUM_DEMO_ROOT_DIR) /
                                "scenes" / "outposts" / "citadel_outposts.stpartition";
                }
#endif
                if (std::filesystem::exists(part_path, sec)) {
                    runtime::WorldStreamerConfig scfg{};
                    scfg.auto_evict_on_unload = true;
                    scfg.deterministic_sync = true;
                    if (auto sst = r.attach_world_partition(part_path, scfg); sst) {
                        r.world_streamer()->set_primary_source(Vec3(-10.0f, 2.0f, 0.0f));
                        (void)r.world_streamer()->update();
                    }
                }
            }

            // Build live Rank 9 HUD showing Rank 11 lighting + Rank 12 animation/IK/morph telemetry
            if (r.ui_context() != nullptr) {
                auto& tree = r.ui().tree();
                const auto panel = tree.create_panel("CitadelHud");
                if (auto* n = tree.get(panel)) {
                    n->layout.anchor_min = {0.0f, 0.0f};
                    n->layout.anchor_max = {0.0f, 0.0f};
                    n->layout.offset_min = {14.0f, 14.0f};
                    n->layout.size = {295.0f, 114.0f};
                    n->layout.padding = ui::UiEdges::all(10.0f);
                    n->layout.flex_direction = ui::FlexDirection::Column;
                    n->layout.gap = 5.0f;
                    n->style.bg_color = ui::UiColor::from_rgba8(14, 20, 34, 215);
                    n->style.border_color = ui::UiColor::from_rgba8(80, 185, 240, 230);
                    n->style.border_width = 1.5f;
                }
                const auto title = tree.create_label("HudTitle", "STRATUM CITADEL DEMO", 14.0f, panel);
                if (auto* n = tree.get(title)) {
                    n->style.text_color = ui::UiColor::from_rgba8(245, 220, 120, 255);
                }
                status_label = tree.create_label("HudStatus", "COURTYARD: ACTIVE", 12.0f, panel);
                if (auto* n = tree.get(status_label)) {
                    n->style.text_color = ui::UiColor::from_rgba8(180, 235, 255, 255);
                }
                anim_label = tree.create_label("HudAnim", "ANIM: BS2D + IK + ROOT MOTION", 11.0f, panel);
                if (auto* n = tree.get(anim_label)) {
                    n->style.text_color = ui::UiColor::from_rgba8(170, 245, 205, 255);
                }
                bp_label = tree.create_label("HudBlueprint", "BP SANCTUM: CHARGING (0%)", 11.0f, panel);
                if (auto* n = tree.get(bp_label)) {
                    n->style.text_color = ui::UiColor::from_rgba8(140, 230, 255, 255);
                }
                progress_bar = tree.create_progress_bar("HudCharge", 0.25f, panel);
                if (auto* n = tree.get(progress_bar)) {
                    n->layout.size = {270.0f, 12.0f};
                    n->style.fill_color = ui::UiColor::from_rgba8(60, 220, 140, 255);
                }

                // Rank 33 Live Multiplayer Telemetry HUD (top-right, non-overlapping with CitadelHud)
                if (opts.multiplayer_stress) {
                    network::DedicatedServerConfig mcfg{};
                    mcfg.use_udp = false;
                    mcfg.shard_count = opts.mp_shards;
                    mcfg.max_clients = std::max<uint32_t>(opts.mp_clients, 64u);
                    mcfg.tick_rate_hz = 20.0f;
                    mcfg.client_budget_kbps = 64.0;
                    mcfg.loopback_bot_count = opts.mp_clients;
                    mcfg.extra_world_entities = (opts.mp_entities > opts.mp_clients)
                                                    ? (opts.mp_entities - opts.mp_clients)
                                                    : 0u;
                    mcfg.worker_threads = 2u;
                    mcfg.loopback_config.base_latency_sec = 0.025;
                    mcfg.loopback_config.jitter_sec = 0.015;
                    mcfg.loopback_config.drop_rate = 0.05f;
                    mcfg.loopback_config.seed = 0x5354523333ULL;

                    if (auto mst = mp_server.init(mcfg); mst.has_value()) {
                        mp_server.run_ticks(12u);
                    }

                    const auto mp_panel = tree.create_panel("MpTelemetryHud");
                    if (auto* n = tree.get(mp_panel)) {
                        n->layout.anchor_min = {1.0f, 0.0f};
                        n->layout.anchor_max = {1.0f, 0.0f};
                        n->layout.pivot = {1.0f, 0.0f};
                        n->layout.offset_min = {-14.0f, 14.0f};
                        n->layout.size = {396.0f, 130.0f};
                        n->layout.padding = ui::UiEdges::all(10.0f);
                        n->layout.flex_direction = ui::FlexDirection::Column;
                        n->layout.gap = 5.0f;
                        n->style.bg_color = ui::UiColor::from_rgba8(12, 20, 32, 226);
                        n->style.border_color = ui::UiColor::from_rgba8(75, 225, 185, 235);
                        n->style.border_width = 1.5f;
                    }
                    const auto mp_title = tree.create_label("MpTitle", "MULTIPLAYER INFRA (RANK 33)", 13.0f, mp_panel);
                    if (auto* n = tree.get(mp_title)) {
                        n->style.text_color = ui::UiColor::from_rgba8(245, 220, 120, 255);
                    }
                    mp_topo_label = tree.create_label("MpTopo", "SHARDS: 4 | CLIENTS: 32 | ENTITIES: 256", 11.0f, mp_panel);
                    if (auto* n = tree.get(mp_topo_label)) {
                        n->style.text_color = ui::UiColor::from_rgba8(170, 235, 255, 255);
                    }
                    mp_handoff_label = tree.create_label("MpHandoff", "HANDOFFS: 0 (0 DROP) | REDIRECTS: 0", 11.0f, mp_panel);
                    if (auto* n = tree.get(mp_handoff_label)) {
                        n->style.text_color = ui::UiColor::from_rgba8(150, 250, 205, 255);
                    }
                    mp_lagcomp_label = tree.create_label("MpLagComp", "LAG-COMP: 0/0 HITS (100ms RTT)", 11.0f, mp_panel);
                    if (auto* n = tree.get(mp_lagcomp_label)) {
                        n->style.text_color = ui::UiColor::from_rgba8(215, 235, 255, 255);
                    }
                    mp_bw_label = tree.create_label("MpBw", "BW: 0.0/0.0 <= 64.0 kbps [OK]", 11.0f, mp_panel);
                    if (auto* n = tree.get(mp_bw_label)) {
                        n->style.text_color = ui::UiColor::from_rgba8(120, 255, 165, 255);
                    }
                    mp_lod_label = tree.create_label("MpLod", "LOD N/M/F: 0/0/0 | LOSS: 5%", 10.5f, mp_panel);
                    if (auto* n = tree.get(mp_lod_label)) {
                        n->style.text_color = ui::UiColor::from_rgba8(190, 210, 230, 255);
                    }
                    mp_bw_bar = tree.create_progress_bar("MpBwBar", 0.5f, mp_panel);
                    if (auto* n = tree.get(mp_bw_bar)) {
                        n->layout.size = {372.0f, 10.0f};
                        n->style.fill_color = ui::UiColor::from_rgba8(65, 220, 175, 255);
                    }
                }
            }

            // Rank 24 Citadel Intro Cinematic Sequence (catmull-rom overlook -> Guardian cut -> cues -> camera handoff)
            if (!opts.no_intro && !r.scene_doc().settings.intro_sequence.empty()) {
                std::error_code sqec;
                std::filesystem::path seq_path = scene_path.parent_path() / r.scene_doc().settings.intro_sequence;
                if (!std::filesystem::exists(seq_path, sqec)) {
                    seq_path = std::filesystem::path(r.scene_doc().settings.intro_sequence);
                }
#ifdef STRATUM_DEMO_ROOT_DIR
                if (!std::filesystem::exists(seq_path, sqec)) {
                    seq_path = std::filesystem::path(STRATUM_DEMO_ROOT_DIR) /
                               "sequences" / "citadel_intro.stseq";
                }
#endif
                if (std::filesystem::exists(seq_path, sqec)) {
                    r.set_sequence_event_callback([&](const scene::EventCueKey& ev) {
                        if (r.ui_context() != nullptr && !checkpoint_reached) {
                            if (auto* lbl = r.ui().tree().get(status_label)) {
                                if (ev.event_name == "citadel_intro_start") {
                                    lbl->text = "INTRO: CITADEL OVERLOOK";
                                } else if (ev.event_name == "citadel_intro_guardian_cut") {
                                    lbl->text = "INTRO: GUARDIAN SALUTE";
                                } else if (ev.event_name == "citadel_intro_complete") {
                                    lbl->text = "COURTYARD: ACTIVE";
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

        hooks.on_fixed_update = [&](runtime::EngineRuntime& r, float fixed_dt) {
            elapsed_sim += fixed_dt;

            if (opts.multiplayer_stress && mp_server.is_running()) {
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
                        std::snprintf(buf, sizeof(buf), "SHARDS: %u | CLIENTS: %u | ENTITIES: %u",
                                      ms.shard_count, ms.active_clients, ms.replicated_entities);
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_handoff_label)) {
                        std::snprintf(buf, sizeof(buf), "HANDOFFS: %llu (%llu DROP) | REDIRECTS: %llu",
                                      static_cast<unsigned long long>(ms.handoffs_completed),
                                      static_cast<unsigned long long>(mp_server.shards().total_dropped_tick_errors()),
                                      static_cast<unsigned long long>(ms.client_redirects_sent));
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_lagcomp_label)) {
                        std::snprintf(buf, sizeof(buf), "LAG-COMP: %llu/%llu HITS (100ms RTT)",
                                      static_cast<unsigned long long>(ms.lag_comp_hits),
                                      static_cast<unsigned long long>(ms.lag_comp_queries));
                        lbl->text = buf;
                    }
                    if (auto* lbl = r.ui().tree().get(mp_bw_label)) {
                        std::snprintf(buf, sizeof(buf), "BW: %.1f/%.1f <= %.1f kbps [%s]",
                                      ms.avg_client_kbps, ms.peak_client_kbps, ms.budget_kbps_cap,
                                      ms.budget_compliant ? "OK" : "CAP");
                        lbl->text = buf;
                        lbl->style.text_color = ms.budget_compliant
                                                    ? ui::UiColor::from_rgba8(120, 255, 165, 255)
                                                    : ui::UiColor::from_rgba8(255, 110, 110, 255);
                    }
                    if (auto* lbl = r.ui().tree().get(mp_lod_label)) {
                        std::snprintf(buf, sizeof(buf), "LOD N/M/F: %llu/%llu/%llu | LOSS: 5%%",
                                      static_cast<unsigned long long>(ms.near_updates),
                                      static_cast<unsigned long long>(ms.mid_updates),
                                      static_cast<unsigned long long>(ms.far_updates));
                        lbl->text = buf;
                    }
                    if (auto* bar = r.ui().tree().get(mp_bw_bar)) {
                        const float ratio = (ms.budget_kbps_cap > 0.0)
                                                ? static_cast<float>(ms.peak_client_kbps / ms.budget_kbps_cap)
                                                : 0.0f;
                        bar->value = std::clamp(ratio, 0.0f, 1.0f);
                    }
                }
            }

            // Update Rank 12 2D BlendSpace parameters (speed, strafe)
            float desired_speed = 0.0f;
            float desired_strafe = 0.0f;
            if (opts.headless) {
                if (elapsed_sim < 0.78f) {
                    desired_speed = 0.90f;
                    desired_strafe = 0.0f;
                } else {
                    desired_speed = 0.15f;
                    desired_strafe = -0.25f;
                }
            } else {
                const auto& inp = r.input();
                if (inp.is_pressed(platform::ActionId::MoveRight)) desired_speed = 0.90f;
                if (inp.is_pressed(platform::ActionId::MoveForward)) desired_strafe = -0.85f;
                if (inp.is_pressed(platform::ActionId::MoveBackward)) desired_strafe = 0.85f;
            }

            Vec3 move_vel(0.0f, -6.0f, 0.0f);
            if (r.animation() && player_ent.is_valid()) {
                if (auto* ag = r.animation()->get_anim_graph(player_ent)) {
                    (void)ag->set_float("speed", desired_speed);
                    (void)ag->set_float("strafe", desired_strafe);
                    const bool intro_salute_window =
                        r.sequence_player().is_active() && r.sequence_player().time_sec() >= 0.35f;
                    (void)ag->set_float("alert", (checkpoint_reached || intro_salute_window) ? 0.95f : 0.25f);
                } else if (auto* loco = r.animation()->get_layer(player_ent, 0u)) {
                    loco->param_2d = {desired_speed, desired_strafe};
                }
                // Consume wrap-safe root motion delta extracted by AnimationSystem in this fixed tick!
                const animation::RootMotionDelta rm = r.animation()->consume_root_motion(player_ent);
                root_motion_dist += length(rm.delta_pos);
                Quat player_rot = Quat::identity();
                if (const auto* tf = r.world().get<ecs::TransformComponent>(player_ent)) {
                    player_rot = tf->rotation;
                }
                const Vec3 rm_vel = animation::compute_root_motion_world_velocity(rm, player_rot, fixed_dt);
                move_vel.x = rm_vel.x;
                move_vel.z = rm_vel.z;
            }

            if (player_ent.is_valid() && r.world().is_alive(player_ent)) {
                const auto res = cc.move(r.physics(), move_vel, fixed_dt);
                last_pos = res.final_pos;
                if (auto* tf = r.world().get<ecs::TransformComponent>(player_ent)) {
                    tf->position = res.final_pos.to_float3();
                    tf->dirty = true;
                    if (auto* cc_comp = r.world().get<ecs::CharacterControllerComponent>(player_ent)) {
                        cc.sync_to_ecs(*tf, *cc_comp);
                    }
                    if (guardian_cape_ent.is_valid() && r.world().is_alive(guardian_cape_ent)) {
                        if (auto* ctf = r.world().get<ecs::TransformComponent>(guardian_cape_ent)) {
                            ctf->position = {res.final_pos.x, res.final_pos.y + 0.73f, res.final_pos.z - 0.56f};
                            ctf->dirty = true;
                        }
                    }
                    if (hero_hair_ent.is_valid() && r.world().is_alive(hero_hair_ent)) {
                        float mw = 0.0f;
                        if (r.animation()) {
                            const auto weights = r.animation()->entity_morph_weights(player_ent);
                            if (!weights.empty()) {
                                mw = std::clamp(weights[0], 0.0f, 1.5f);
                            }
                        }
                        const float crown_y = 0.28f + 0.72f * mw;
                        const float crown_z = -(0.06f + 0.12f * mw);
                        if (auto* htf = r.world().get<ecs::TransformComponent>(hero_hair_ent)) {
                            htf->position = {res.final_pos.x, res.final_pos.y + 0.70f + crown_y, res.final_pos.z + crown_z};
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
                relic_score += 10;
                hero_hp = std::max(10.0, 100.0 - 0.25 * static_cast<double>(r.clock().fixed_tick()));

                // Detect checkpoint trigger crossing
                if (!checkpoint_reached && last_pos.x >= -1.0f) {
                    checkpoint_reached = true;
                    relic_score += 250;
                    if (orb_ent.is_valid()) {
                        if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(orb_ent);
                            rb && rb->body_handle != physics::kInvalidBody) {
                            r.physics().apply_impulse(rb->body_handle, Vec3(1.8f, 2.2f, -0.6f));
                        }
                    }
                    if (!opts.no_particles && crystal_vfx_ent.is_valid()) {
                        r.trigger_particle_burst(crystal_vfx_ent, 28u);
                    }
                    if (r.audio() && r.audio()->is_initialized() && chime_clip_id != 0) {
                        const auto vh = r.audio()->play_clip(chime_clip_id, 0.85f, 1.0f, false, true, last_pos);
                        if (vh != audio::kInvalidVoice) {
                            ++audio_voices_triggered;
                        }
                    }
                    if (r.animation()) {
                        if (auto* ag = r.animation()->get_anim_graph(player_ent)) {
                            (void)ag->set_float("alert", 0.95f);
                            (void)ag->set_trigger("salute");
                        } else if (auto* upper = r.animation()->get_layer(player_ent, 1u)) {
                            upper->weight = 0.95f;
                        }
                    }
                    if (r.ui_context() != nullptr) {
                        if (auto* lbl = r.ui().tree().get(status_label)) {
                            lbl->text = "CHECKPOINT: LIT & CLEAR";
                            lbl->style.text_color = ui::UiColor::from_rgba8(120, 255, 165, 255);
                        }
                        if (auto* bar = r.ui().tree().get(progress_bar)) {
                            bar->value = 1.0f;
                        }
                    }
                }

                // Update 2-Bone IK (right arm aiming toward PhysicsOrb) and FABRIK IK (left arm toward ForgeBrazier)
                if (r.animation()) {
                    const Mat4 player_m = Mat4::trs(last_pos, Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
                    if (ik2_idx != SIZE_MAX && orb_ent.is_valid()) {
                        if (const auto* orb_tf = r.world().get<ecs::TransformComponent>(orb_ent)) {
                            const Vec3 orb_local = animation::world_to_skeleton_point(player_m, Vec3(orb_tf->position));
                            const Vec3 sh_origin(0.34f, 0.57f, 0.0f);
                            const Vec3 to_orb = orb_local - sh_origin;
                            const float d = length(to_orb);
                            const Vec3 dir = (d > 1e-4f) ? (to_orb * (1.0f / d)) : Vec3(1.0f, 0.0f, 0.0f);
                            // Reach along exact vector toward orb inside arm envelope (max reach 0.84m -> clamp 0.72m)
                            const Vec3 target_local = sh_origin + dir * std::min(d, 0.72f);
                            if (auto* ag = r.animation()->get_anim_graph(player_ent)) {
                                (void)ag->set_two_bone_ik_target(
                                    ik2_idx, target_local, Vec3(0.50f, 0.50f, -0.90f), 1.0f);
                            } else {
                                (void)r.animation()->set_two_bone_ik(player_ent, ik2_idx, animation::TwoBoneIkParams{
                                    .root_joint = static_cast<uint32_t>(j_sh_r),
                                    .mid_joint = static_cast<uint32_t>(j_el_r),
                                    .end_joint = static_cast<uint32_t>(j_hd_r),
                                    .target_pos = target_local,
                                    .pole_target = Vec3(0.50f, 0.50f, -0.90f),
                                    .use_pole_target = true,
                                    .weight = 1.0f
                                });
                            }
                        }
                    }
                    if (fabrik_idx != SIZE_MAX && brazier_ent.is_valid()) {
                        if (const auto* br_tf = r.world().get<ecs::TransformComponent>(brazier_ent)) {
                            const Vec3 br_local = animation::world_to_skeleton_point(player_m, Vec3(br_tf->position));
                            const Vec3 sp_origin(0.0f, 0.25f, 0.0f);
                            const Vec3 to_br = br_local - sp_origin;
                            const float d = length(to_br);
                            const Vec3 dir = (d > 1e-4f) ? (to_br * (1.0f / d)) : Vec3(-1.0f, 0.4f, 0.0f);
                            const Vec3 target_local = sp_origin + dir * std::min(d, 0.95f);
                            if (auto* ag = r.animation()->get_anim_graph(player_ent)) {
                                (void)ag->set_fabrik_ik_target(fabrik_idx, target_local, 0.85f);
                            } else {
                                animation::FabrikIkParams fparams{};
                                fparams.chain_joints = {
                                    static_cast<uint32_t>(j_spine),
                                    static_cast<uint32_t>(j_sh_l),
                                    static_cast<uint32_t>(j_el_l),
                                    static_cast<uint32_t>(j_hd_l)
                                };
                                fparams.target_pos = target_local;
                                fparams.tolerance = 1e-4f;
                                fparams.max_iterations = 24u;
                                fparams.weight = 0.85f;
                                fparams.max_cone_angles_deg = {45.0f, 75.0f, 95.0f};
                                (void)r.animation()->set_fabrik_ik(player_ent, fabrik_idx, fparams);
                            }
                        }
                    }
                    if (opts.no_morph) {
                        r.animation()->set_morph_weight_override(player_ent, 0u, 0.0f);
                        r.animation()->set_morph_weight_override(player_ent, 1u, 0.0f);
                    }
                }
            }

            // Step Rank 14 multi-agent crowd navigation & RVO avoidance around dynamically carved CourtyardBarricade
            if (navmesh.is_built() && crowd.active_agent_count() > 0u) {
                crowd.update(fixed_dt);
                const float step_clear = crowd.min_pairwise_clearance();
                if (std::isfinite(step_clear)) {
                    crowd_min_clear = std::min(crowd_min_clear, step_clear);
                }
                for (SentinelBinding& sb : sentinel_bindings) {
                    const auto* ag = crowd.get_agent(sb.handle);
                    if (!ag) continue;
                    crowd_total_travel += length(ag->position - sb.prev_pos);
                    sb.prev_pos = ag->position;
                    if (sb.entity.is_valid() && r.world().is_alive(sb.entity)) {
                        if (auto* tf = r.world().get<ecs::TransformComponent>(sb.entity)) {
                            tf->position = Float3{ag->position.x, ag->position.y + sb.visual_y_offset, ag->position.z};
                            tf->dirty = true;
                        }
                    }
                }
            }

            // Subtle warm forge brazier flicker (real-time dynamic Rank 11 shadow-casting point light)
            if (opts.enable_clouds && !opts.sun_elevation_override &&
                citadel_sky_ent.is_valid() && r.world().is_alive(citadel_sky_ent)) {
                if (auto* ac = r.world().get<ecs::AtmosphereComponent>(citadel_sky_ent)) {
                    // Smooth Sunrise (6 deg) -> Noon (54 deg) -> Golden-Hour Sunset (5 deg) arc
                    const float phase = std::min(elapsed_sim / 3.0f, 1.0f);
                    const float arc = std::sin(phase * std::numbers::pi_v<float>);
                    ac->sun_elevation_deg = 5.0f + 49.0f * arc;
                    ac->sun_azimuth_deg = 135.0f + 75.0f * phase;
                }
            }
            if (brazier_ent.is_valid() && r.world().is_alive(brazier_ent)) {
                if (auto* pl = r.world().get<ecs::PointLightComponent>(brazier_ent)) {
                    pl->intensity = (checkpoint_reached ? 26.0f : 22.0f) + 2.5f * std::sin(elapsed_sim * 9.0f);
                }
            }

            // Rank 18 Seamless Entity Cell Migration: glide WestOutpostCourier across x = -8.0
            // from outer cell (-1, 0) into always-loaded hub cell (0, 0) before (-1, 0) unloads!
            if (r.world_streamer() && r.world_streamer()->is_initialized()) {
                if (auto cit = r.entity_map().entities.find("WestOutpostCourier");
                    cit != r.entity_map().entities.end() && r.world().is_alive(cit->second)) {
                    if (auto* ctf = r.world().get<ecs::TransformComponent>(cit->second)) {
                        if (ctf->position.x < -5.8f) {
                            ctf->position.x += 18.0f * fixed_dt;
                            ctf->position.y = 1.9f + 0.18f * std::sin(elapsed_sim * 6.0f);
                            ctf->dirty = true;
                        }
                    }
                }
            }

            if (r.ui_context() != nullptr && r.animation() && player_ent.is_valid()) {
                const auto mw = r.animation()->entity_morph_weights(player_ent);
                const float w0 = mw.empty() ? 0.0f : mw[0];
                if (auto* albl = r.ui().tree().get(anim_label)) {
                    char buf[96]{};
                    std::snprintf(buf, sizeof(buf), "STEPS:%u | MORPH:%.2f | RM:%.1fm",
                                  anim_events_fired, w0, root_motion_dist);
                    albl->text = buf;
                }
            }
            if (r.ui_context() != nullptr && r.scripts() && sanctum_gate_ent.is_valid() && r.world().is_alive(sanctum_gate_ent)) {
                const auto watch = r.scripts()->inspect_entity_variables(r.world(), sanctum_gate_ent);
                float cur_charge = 0.0f;
                bool cur_unlocked = false;
                for (const auto& w : watch) {
                    if (w.name == "charge") cur_charge = w.float_val;
                    if (w.name == "unlocked") cur_unlocked = w.bool_val;
                }
                if (auto* blbl = r.ui().tree().get(bp_label)) {
                    char buf[96]{};
                    if (cur_unlocked) {
                        std::snprintf(buf, sizeof(buf), "BP SANCTUM: UNLOCKED (100%%)");
                        blbl->style.text_color = ui::UiColor::from_rgba8(120, 255, 175, 255);
                    } else {
                        std::snprintf(buf, sizeof(buf), "BP SANCTUM: CHARGING (%d%%)",
                                      static_cast<int>(std::clamp(cur_charge * 100.0f, 0.0f, 100.0f)));
                        blbl->style.text_color = ui::UiColor::from_rgba8(140, 230, 255, 255);
                    }
                    blbl->text = buf;
                }
            }
        };

        hooks.on_variable_update = [&](runtime::EngineRuntime& r, float, float) {
            if (r.world_streamer() && r.world_streamer()->is_initialized()) {
                // Deterministic scout sweep: West (-10) -> East (+22, triggers West unload+evict & FarEast load) -> Hub (0, triggers FarEast unload+evict & West reload)
                float scout_x = 0.0f;
                if (elapsed_sim < 0.25f) {
                    scout_x = -10.0f;
                } else if (elapsed_sim < 0.52f) {
                    const float t = (elapsed_sim - 0.25f) / 0.27f;
                    scout_x = -10.0f + 32.0f * std::clamp(t, 0.0f, 1.0f);
                } else if (elapsed_sim < 0.65f) {
                    scout_x = 22.0f;
                } else {
                    const float t = (elapsed_sim - 0.65f) / 0.25f;
                    scout_x = 22.0f * (1.0f - std::clamp(t, 0.0f, 1.0f));
                }
                r.world_streamer()->set_primary_source(Vec3(scout_x, 2.0f, 0.0f));
            }

            if (enable_profiler && r.job_system() != nullptr) {
                // Read-only parallel worker telemetry task so multi-thread JobSystem scopes
                // appear in Chrome Trace without perturbing deterministic gameplay or replay!
                const auto h = r.job_system()->parallel_for(4u, 1u, [](uint32_t, uint32_t) {
                    STRATUM_PROFILE_CAT("Demo::WorkerAudit", "jobs");
                    uint64_t acc = 0u;
                    for (uint32_t k = 0u; k < 256u; ++k) {
                        acc += static_cast<uint64_t>(k) * 2654435761ULL;
                    }
                    if (acc == 1ULL) {
                        core::Profiler::record_counter("worker_audit_sentinel", 1.0);
                    }
                });
                r.job_system()->wait(h);
            }
        };

        if (auto st = rt.init(cfg, std::move(hooks)); !st) {
            core::log_error("StratumDemo", "Failed to initialize demo: {}", st.error().message);
            return 1;
        }
        rt.set_rng_seed(12ULL);

        runtime::ReplayRecorder recorder;
        runtime::ReplayPlayer player;
        if (!opts.replay_in_path.empty()) {
            if (auto st = player.load(opts.replay_in_path); !st) {
                core::log_error("StratumDemo", "Replay load failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
            if (auto st = rt.start_replay_playback(&player); !st) {
                core::log_error("StratumDemo", "Replay header validation failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
            if (opts.headless && !opts.frames_specified) {
                opts.frames = player.data().header.tick_count;
            }
        } else if (!opts.replay_out_path.empty()) {
            if (auto st = rt.start_replay_recording(&recorder, 1u); !st) {
                core::log_error("StratumDemo", "Replay recording failed to start: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        if (opts.headless) {
            const uint32_t n = (!opts.replay_in_path.empty() && !opts.frames_specified)
                ? opts.frames
                : std::max(opts.frames, 1u);
            const uint32_t verify_save_frame = opts.verify_save_reload ? std::max(1u, n / 2u) : UINT32_MAX;
            const bool using_temp_save = opts.verify_save_reload && opts.save_slot_path.empty();
            const std::filesystem::path active_save_path = using_temp_save
                ? (core::os_temp_dir() / ("stratum_demo_save_" + std::to_string(core::os_pid()) + ".stsave"))
                : opts.save_slot_path;
            const scene::SaveFormat active_save_fmt =
                (active_save_path.extension() == ".json") ? scene::SaveFormat::Json : scene::SaveFormat::Binary;

            auto make_demo_custom_bag = [&]() {
                scene::SaveCustomBag bag{};
                bag.set_bool("checkpoint_reached", checkpoint_reached);
                bag.set_int("relic_score", relic_score);
                bag.set_double("hero_hp", hero_hp);
                bag.set_string("zone", "CitadelCourtyard");
                bag.set_vec3("player_pos", last_pos);
                return bag;
            };

            auto run_verify_save_reload = [&]() -> bool {
                const scene::SaveCustomBag bag = make_demo_custom_bag();
                const uint64_t saved_hash = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
                const uint64_t saved_ai_hash = rt.ai() ? rt.ai()->compute_state_hash() : 0ULL;
                const uint64_t saved_seq_hash = rt.sequence_player().compute_state_hash();
                const uint64_t saved_tick = rt.clock().fixed_tick();
                const double saved_sim_time = rt.clock().sim_time();
                const float saved_elapsed_sim = elapsed_sim;
                const Vec3 saved_pos = last_pos;
                const bool saved_checkpoint = checkpoint_reached;
                const int64_t saved_score = relic_score;
                const double saved_hp = hero_hp;
                const uint32_t saved_anim_events = anim_events_fired;
                const float saved_root_motion = root_motion_dist;

                auto wres = rt.save_to_slot(active_save_path, bag, active_save_fmt, true);
                if (!wres) {
                    core::log_error("StratumDemo", "Save-game write failed: {}", wres.error().message);
                    return false;
                }
                save_bytes = wres->bytes_written;

                // 1. Verify bit-flip corrupt save rejection leaves live world 100% untouched.
                const std::filesystem::path corrupt_path =
                    active_save_path.parent_path() / (active_save_path.filename().string() + ".corrupt");
                {
                    std::ifstream ifs(active_save_path, std::ios::binary);
                    std::vector<uint8_t> raw(
                        (std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    if (raw.size() <= scene::kSaveHeaderBytes + 4u) {
                        core::log_error("StratumDemo", "Saved file unexpectedly small");
                        return false;
                    }
                    raw[raw.size() - 3u] ^= 0xFFu;
                    std::ofstream ofs(corrupt_path, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char*>(raw.data()),
                              static_cast<std::streamsize>(raw.size()));
                }

                scene::SaveCustomBag corrupt_bag{};
                auto corrupt_res = rt.load_from_slot(corrupt_path, &corrupt_bag);
                {
                    std::error_code ec;
                    std::filesystem::remove(corrupt_path, ec);
                }
                if (corrupt_res.has_value() || corrupt_res.error().code != ErrorCode::ParseError) {
                    core::log_error("StratumDemo", "Corrupt save file was not rejected with ParseError");
                    return false;
                }
                if (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) != saved_hash ||
                    rt.clock().fixed_tick() != saved_tick) {
                    core::log_error("StratumDemo", "Corrupt save rejection mutated live world state");
                    return false;
                }

                // 1b. Rank 3 Transactional Fault-Injection: valid-checksum save with missing .stseq
                //     must reject cleanly and preserve live world/AI/sequence/particles/clock bit-for-bit!
                if (auto cap_fault = rt.capture_save_data(bag); cap_fault) {
                    scene::SaveGameData fault_save = std::move(*cap_fault);
                    scene::SaveSequenceState bad_seq{};
                    bad_seq.sequence_uri = "nonexistent_rank3_fault.stseq";
                    bad_seq.sequence_name = "FaultSeq";
                    bad_seq.time_sec = 0.25f;
                    bad_seq.playback_rate = 1.0f;
                    bad_seq.playing = true;
                    fault_save.meta.active_sequence = std::move(bad_seq);
                    const uint64_t pre_part_hash = rt.particles().compute_state_hash();
                    scene::SaveCustomBag fault_bag{};
                    auto fault_res = rt.apply_save_data(fault_save, &fault_bag);
                    if (fault_res.has_value()) {
                        core::log_error("StratumDemo", "Fault-injected missing .stseq save was not rejected");
                        return false;
                    }
                    if (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) != saved_hash ||
                        rt.clock().fixed_tick() != saved_tick ||
                        (rt.ai() && rt.ai()->compute_state_hash() != saved_ai_hash) ||
                        rt.sequence_player().compute_state_hash() != saved_seq_hash ||
                        rt.particles().compute_state_hash() != pre_part_hash ||
                        !fault_bag.empty()) {
                        core::log_error("StratumDemo", "Fault-injected save mutated live world state");
                        return false;
                    }
                }

                // 2. Mutate live world by advancing extra frames + scrambling gameplay counters.
                constexpr uint32_t kMutateFrames = 12u;
                for (uint32_t mf = 0; mf < kMutateFrames; ++mf) {
                    if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                        core::log_error("StratumDemo", "Mutation frame {} failed: {}", mf, st.error().message);
                        return false;
                    }
                }
                relic_score += 9999;
                hero_hp = 1.0;

                if (rt.clock().fixed_tick() == saved_tick ||
                    runtime::compute_simulation_state_hash(rt.world(), rt.physics()) == saved_hash) {
                    core::log_error("StratumDemo", "Live world did not advance during mutation phase");
                    return false;
                }

                // 3. Reload saved .stsave and verify exact state restoration!
                scene::SaveCustomBag restored_bag{};
                auto lres = rt.load_from_slot(active_save_path, &restored_bag);
                if (!lres) {
                    core::log_error("StratumDemo", "Save-game reload failed: {}", lres.error().message);
                    return false;
                }

                const uint64_t restored_hash = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
                const bool bag_ok =
                    (restored_bag.get_bool("checkpoint_reached") == saved_checkpoint) &&
                    (restored_bag.get_int("relic_score") == saved_score) &&
                    (restored_bag.get_double("hero_hp") == saved_hp) &&
                    (restored_bag.get_string("zone") == std::optional<std::string_view>("CitadelCourtyard")) &&
                    (restored_bag.get_vec3("player_pos") == saved_pos);
                const bool clock_ok =
                    (rt.clock().fixed_tick() == saved_tick) &&
                    (std::abs(rt.clock().sim_time() - saved_sim_time) <= 1e-12);
                const bool world_ok = (restored_hash == saved_hash);
                const bool ai_ok = (!rt.ai() || rt.ai()->compute_state_hash() == saved_ai_hash);
                const bool seq_ok = (rt.sequence_player().compute_state_hash() == saved_seq_hash);

                if (!bag_ok || !clock_ok || !world_ok || !ai_ok || !seq_ok) {
                    core::log_error("StratumDemo",
                                    "Save reload mismatch (bag_ok={}, clock_ok={}, world_ok={}, ai_ok={}, seq_ok={})",
                                    bag_ok, clock_ok, world_ok, ai_ok, seq_ok);
                    return false;
                }

                // Re-sync demo-local cached controllers & HUD with restored ECS/CustomBag state.
                checkpoint_reached = saved_checkpoint;
                relic_score = saved_score;
                hero_hp = saved_hp;
                elapsed_sim = saved_elapsed_sim;
                anim_events_fired = saved_anim_events;
                root_motion_dist = saved_root_motion;
                if (player_ent.is_valid() && rt.world().is_alive(player_ent)) {
                    if (const auto* tf = rt.world().get<ecs::TransformComponent>(player_ent)) {
                        last_pos = Vec3(tf->position);
                        cc.set_position(last_pos);
                    }
                }
                if (navmesh.is_built()) {
                    crowd.clear();
                    crowd.init(&navmesh, 32u);
                    sentinel_bindings.clear();
                    rt.world().each<ecs::TransformComponent, ecs::NavAgentComponent>(
                        [&](ecs::Entity ent, const ecs::TransformComponent& tf, ecs::NavAgentComponent& nac) {
                            if (!nac.enabled) return;
                            nav::CrowdAgentParams ap{};
                            ap.radius = nac.radius;
                            ap.height = nac.height;
                            ap.max_speed = nac.max_speed;
                            ap.max_acceleration = nac.max_acceleration;
                            const Vec3 cur_p(tf.position.x, 0.0f, tf.position.z);
                            if (auto ah = crowd.add_agent(cur_p, ap, ent); ah) {
                                nac.agent_handle = *ah;
                                if (nac.has_target) {
                                    (void)crowd.set_agent_target(*ah, Vec3(nac.target));
                                }
                                if (rt.ai() && rt.ai()->has_agent(ent)) {
                                    rt.ai()->set_agent_crowd_handle(ent, *ah);
                                }
                                Vec3 p0 = cur_p;
                                if (const auto* ag = crowd.get_agent(*ah)) p0 = ag->position;
                                sentinel_bindings.push_back(SentinelBinding{*ah, ent, tf.position.y, p0});
                            }
                        });
                }
                if (rt.ui_context() != nullptr && !checkpoint_reached) {
                    if (auto* lbl = rt.ui().tree().get(status_label)) {
                        lbl->text = "COURTYARD: ACTIVE";
                        lbl->style.text_color = ui::UiColor::from_rgba8(180, 235, 255, 255);
                    }
                    if (auto* bar = rt.ui().tree().get(progress_bar)) {
                        bar->value = 0.25f;
                    }
                }

                if (using_temp_save) {
                    std::error_code ec;
                    std::filesystem::remove(active_save_path, ec);
                    std::filesystem::remove(scene::save_backup_path(active_save_path), ec);
                }
                return true;
            };

            for (uint32_t f = 0; f < n; ++f) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                    core::log_error("StratumDemo", "Frame {} failed: {}", f, st.error().message);
                    rt.shutdown();
                    return 1;
                }
                if (opts.verify_save_reload && (f + 1u) == verify_save_frame) {
                    save_ok = run_verify_save_reload();
                    if (!save_ok) {
                        rt.shutdown();
                        return 1;
                    }
                }
            }

            if (!opts.save_slot_path.empty() && !opts.verify_save_reload) {
                const scene::SaveCustomBag final_bag = make_demo_custom_bag();
                auto wres = rt.save_to_slot(active_save_path, final_bag, active_save_fmt, true);
                if (!wres) {
                    core::log_error("StratumDemo", "Final save-slot write failed: {}", wres.error().message);
                    rt.shutdown();
                    return 1;
                }
                save_ok = true;
                save_bytes = wres->bytes_written;
            }
        } else {
            if (auto st = rt.run(); !st) {
                core::log_error("StratumDemo", "Run loop failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
            if (!opts.save_slot_path.empty()) {
                scene::SaveCustomBag final_bag{};
                final_bag.set_bool("checkpoint_reached", checkpoint_reached);
                final_bag.set_int("relic_score", relic_score);
                final_bag.set_double("hero_hp", hero_hp);
                final_bag.set_string("zone", "CitadelCourtyard");
                final_bag.set_vec3("player_pos", last_pos);
                const scene::SaveFormat fmt =
                    (opts.save_slot_path.extension() == ".json") ? scene::SaveFormat::Json : scene::SaveFormat::Binary;
                if (auto wres = rt.save_to_slot(opts.save_slot_path, final_bag, fmt, true); wres) {
                    save_ok = true;
                    save_bytes = wres->bytes_written;
                }
            }
        }

        if (!opts.dump_ppm_path.empty()) {
            if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                core::log_error("StratumDemo", "PPM dump failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        if (enable_profiler) {
            render::FrameStats final_fs{};
            (void)rt.flush_and_readback_stats(final_fs);
            const core::ProfilerSnapshot psnap = core::Profiler::snapshot();
            prof_frames = psnap.total_frames_recorded;
            prof_cpu_zones = psnap.cpu_zones.size();
            prof_gpu_spans = psnap.total_gpu_spans;
            if (auto st = core::Profiler::export_chrome_trace_json(opts.profile_trace_path); !st) {
                core::log_error("StratumDemo", "Profile trace export failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
            core::Profiler::shutdown();
            prof_guard.active = false;
        }

        if (!opts.replay_in_path.empty()) {
            auto vst = rt.verify_active_replay_complete(false);
            const auto& vr = player.verify_result();
            replay_verified = vst.has_value() && vr.verified;
            if (!replay_verified) {
                core::log_error("StratumDemo", "Replay verification failed: {}",
                                vst ? vr.mismatch_reason : vst.error().message);
            }
            rt.set_replay_player(nullptr);
        } else if (!opts.replay_out_path.empty()) {
            recorder.finish();
            rt.set_replay_recorder(nullptr);
            if (auto st = recorder.save(opts.replay_out_path); !st) {
                core::log_error("StratumDemo", "Replay save failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        if (rt.animation() && player_ent.is_valid()) {
            anim_graphs = rt.animation()->anim_graph_count();
            if (const auto* ag = rt.animation()->get_anim_graph(player_ent)) {
                anim_graph_state = std::string(ag->active_state_name());
            }
            if (ik2_idx != SIZE_MAX) {
                last_ik2_err = rt.animation()->last_two_bone_ik_result(player_ent, ik2_idx).final_error;
            }
            if (fabrik_idx != SIZE_MAX) {
                last_fabrik_err = rt.animation()->last_fabrik_ik_result(player_ent, fabrik_idx).final_error;
            }
            const auto mw = rt.animation()->entity_morph_weights(player_ent);
            if (!mw.empty()) {
                final_morph_w0 = mw[0];
            }
        }

        const particles::ParticleSystemStats pstats = rt.particles().stats();
        particles_alive = pstats.particles_alive;
        sub_emits = pstats.sub_emits;
        ribbon_verts = pstats.ribbon_verts;

        if (rt.renderer().is_initialized()) {
            render::FrameStats final_fs{};
            (void)rt.flush_and_readback_stats(final_fs);
            const render::TerrainGpuStats tstats = rt.renderer().terrain_gpu_stats();
            terrain_chunks = tstats.active_chunks;
            terrain_lods = tstats.active_lod_levels;
            const render::FoliageGpuStats fstats = rt.renderer().foliage_gpu_stats();
            foliage_layers = fstats.layer_count;
            foliage_instances = fstats.total_instances;
            foliage_visible = fstats.visible_instances;
            custom_mats = rt.renderer().custom_material_count();
            custom_mat_draws = rt.last_frame_stats().custom_material_draws;
            ddgi_on = rt.renderer().config().enable_ddgi;
            ddgi_probes = rt.renderer().ddgi_gpu_stats().probe_count;
            ddgi_ms = final_fs.ddgi_ms;
            vgeo_on = rt.renderer().config().enable_virtual_geometry;
            const render::VGeoGpuStats& vstats = rt.renderer().vgeo_gpu_stats();
            vgeo_ms_active = vstats.using_mesh_shaders;
            vgeo_clusters = vstats.drawn_clusters;
            vgeo_culled = vstats.hiz_occluded_clusters;
            vgeo_tris = vstats.drawn_triangles;
            vgeo_ms = final_fs.vgeo_ms;
            vt_on = rt.renderer().config().enable_virtual_texturing;
            const render::VtGpuStats& vtstats = rt.renderer().vt_gpu_stats();
            vt_resident = vtstats.resident_tiles;
            vt_streamed = vtstats.total_streamed_tiles;
            vt_evicted = vtstats.total_evicted_tiles;
            vt_vram_mb = static_cast<double>(vtstats.total_vt_vram_bytes) / (1024.0 * 1024.0);
            vt_finest_mip = vtstats.finest_resident_mip;
            vt_ms = final_fs.vt_ms;
            const render::RtGpuStats& rtstats = rt.renderer().rt_gpu_stats();
            rt_on = rtstats.active;
            rt_blas = rtstats.blas_count;
            rt_tlas = rtstats.tlas_instances;
            rt_refits = rtstats.blas_refits_last_frame;
            rt_gi_on = rtstats.rt_gi_active;
            rt_ms = final_fs.rt_ms;
            const render::UpscalerStats& upstats = rt.renderer().upscaler_stats();
            up_on = upstats.active;
            up_backend = upstats.active_backend_name;
            up_rw = upstats.render_width;
            up_rh = upstats.render_height;
            up_dw = upstats.display_width;
            up_dh = upstats.display_height;
            up_ngx = upstats.ngx_runtime_detected;
            up_ms = final_fs.upscale_ms;
            ch_on = final_fs.cloth_hair_active;
            ch_cloth_verts = final_fs.active_cloth_vertices;
            ch_hair_strands = final_fs.active_hair_strands;
            ch_ms = final_fs.cloth_hair_ms;
            atmo_on = final_fs.atmosphere_active;
            clouds_on = final_fs.volumetric_clouds_active;
            clouds_atmo_ms = final_fs.clouds_atmo_ms;
        }
        if (rt.world_streamer() && rt.world_streamer()->is_initialized()) {
            const runtime::WorldStreamerStats sstats = rt.world_streamer()->stats();
            stream_loaded = sstats.loaded_cells;
            stream_hlod = sstats.hlod_cells;
            stream_migrations = sstats.total_migrations;
            stream_evicted = sstats.evicted_meshes + sstats.evicted_textures;
        }

        if (rt.ai()) {
            const ai::AiSystemStats ast = rt.ai()->stats();
            ai_agents = ast.agent_count;
            ai_alerts = ast.alerted_agents;
            ai_stimuli = ast.stimuli_processed;
        }
        seq_cues = rt.sequence_player().cues_fired_total();
        seq_cam_restored = rt.sequence_player().camera_restored();
        plugins_loaded = rt.plugin_manager().plugin_count();
        if (rt.plugin_manager().has_mcp_tool("plugin.status")) {
            if (auto pst = rt.plugin_manager().call_mcp_tool("plugin.status", scene::JsonValue::make_object())) {
                if (const auto* ft = pst->find("fixed_ticks"); ft && ft->is_number()) {
                    plugin_ticks = static_cast<uint64_t>(ft->number_val);
                }
                if (const auto* bt = pst->find("bt_calls"); bt && bt->is_number()) {
                    plugin_bt_calls = static_cast<uint64_t>(bt->number_val);
                }
            }
        }

        if (opts.multiplayer_stress && mp_server.is_running()) {
            mp_final_stats = mp_server.stats();
            mp_server.shutdown();
        }
        if (rt.scripts()) {
            bp_scripts_loaded = rt.scripts()->vm_script_count();
            if (sanctum_gate_ent.is_valid() && rt.world().is_alive(sanctum_gate_ent)) {
                for (const auto& w : rt.scripts()->inspect_entity_variables(rt.world(), sanctum_gate_ent)) {
                    if (w.name == "ticks") bp_ticks = w.float_val;
                    if (w.name == "charge") bp_charge = w.float_val;
                    if (w.name == "unlocked") bp_unlocked = w.bool_val;
                    if (w.name == "gate_y") bp_gate_y = w.float_val;
                }
            }
        }
        disp = length(last_pos - start_pos);
        adv_on = rt.renderer().config().enable_advanced_lighting;
        active_backend_name = std::string(rt.renderer().active_backend_name());
        rt.set_crowd_manager(nullptr);
        crowd.clear();
        nav_obstacles.clear();
        navmesh.clear();
        rt.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::printf(
        "StratumDemo | adv_lighting=%s | local_lights=%u | player_disp=%.2f | root_motion_dist=%.2f | "
        "ik2_err=%.5f | fabrik_err=%.5f | anim_events=%u | audio_voices=%u | morph_w=%.2f | "
        "checkpoint=%s | replay_ok=%s | nav_polys=%u | nav_detour=%s | crowd_agents=%u | "
        "crowd_travel=%.2f | crowd_min_clear=%.3f | particles_alive=%u | sub_emits=%llu | "
        "ribbon_verts=%u | prof_frames=%llu | prof_cpu_zones=%zu | prof_gpu_spans=%llu | "
        "terrain_chunks=%u | terrain_lods=%u | terrain_height=%.2f | "
        "foliage_layers=%u | foliage_instances=%u | foliage_visible=%u | "
        "stream_loaded=%u | stream_hlod=%u | stream_migrations=%llu | stream_evicted=%llu | "
        "save_ok=%s | save_bytes=%zu | custom_mats=%zu | custom_mat_draws=%u | "
        "anim_graphs=%zu | anim_graph_state=%s | ai_agents=%zu | ai_alerts=%zu | ai_stimuli=%llu | "
        "seq_cues=%u | seq_cam_restored=%s | plugins_loaded=%zu | plugin_ticks=%llu | plugin_bt_calls=%llu | "
        "ddgi=%s | ddgi_probes=%u | ddgi_ms=%.3f | "
        "vgeo=%s | vgeo_path=%s | vgeo_clusters=%u | vgeo_culled=%u | vgeo_tris=%u | vgeo_ms=%.3f | "
        "vt=%s | vt_res=%u | vt_stream=%llu | vt_evict=%llu | vt_vram=%.2fMiB | vt_mip=%u | vt_ms=%.3f | "
        "rt=%s | rt_blas=%u | rt_tlas=%u | rt_refits=%u | rt_gi=%s | rt_ms=%.3f | "
        "upscale=%s | up_backend=%s | up_res=%ux%u->%ux%u | up_ngx=%s | up_ms=%.3f | "
        "cloth_hair=%s | cloth_verts=%u | hair_strands=%u | cloth_hair_ms=%.3f | "
        "clouds_atmo=%s | clouds=%s | clouds_atmo_ms=%.3f | "
        "mp_stress=%s | mp_shards=%u | mp_clients=%u | mp_entities=%u | mp_handoffs=%llu | "
        "mp_lag_hits=%llu/%llu | mp_bw=%.1f/%.1f<=%.1fkbps | mp_ok=%s | "
        "bp_scripts=%zu | bp_ticks=%.0f | bp_charge=%.2f | bp_unlocked=%s | bp_gate_y=%.2f | backend=%s | live_bytes=%llu\n",
        adv_on ? "true" : "false",
        local_light_count,
        disp,
        root_motion_dist,
        last_ik2_err,
        last_fabrik_err,
        anim_events_fired,
        audio_voices_triggered,
        final_morph_w0,
        checkpoint_reached ? "true" : "false",
        replay_verified ? "true" : "false",
        nav_poly_count,
        nav_detour_ok ? "true" : "false",
        crowd_agent_count,
        crowd_total_travel,
        crowd_min_clear,
        particles_alive,
        static_cast<unsigned long long>(sub_emits),
        ribbon_verts,
        static_cast<unsigned long long>(prof_frames),
        prof_cpu_zones,
        static_cast<unsigned long long>(prof_gpu_spans),
        terrain_chunks,
        terrain_lods,
        terrain_height,
        foliage_layers,
        foliage_instances,
        foliage_visible,
        stream_loaded,
        stream_hlod,
        static_cast<unsigned long long>(stream_migrations),
        static_cast<unsigned long long>(stream_evicted),
        save_ok ? "true" : "false",
        save_bytes,
        custom_mats,
        custom_mat_draws,
        anim_graphs,
        anim_graph_state.c_str(),
        ai_agents,
        ai_alerts,
        static_cast<unsigned long long>(ai_stimuli),
        seq_cues,
        seq_cam_restored ? "true" : "false",
        plugins_loaded,
        static_cast<unsigned long long>(plugin_ticks),
        static_cast<unsigned long long>(plugin_bt_calls),
        ddgi_on ? "true" : "false",
        ddgi_probes,
        static_cast<double>(ddgi_ms),
        vgeo_on ? "true" : "false",
        vgeo_ms_active ? "mesh_shader" : "indirect",
        vgeo_clusters,
        vgeo_culled,
        vgeo_tris,
        static_cast<double>(vgeo_ms),
        vt_on ? "true" : "false",
        vt_resident,
        static_cast<unsigned long long>(vt_streamed),
        static_cast<unsigned long long>(vt_evicted),
        vt_vram_mb,
        vt_finest_mip,
        static_cast<double>(vt_ms),
        rt_on ? "true" : "false",
        rt_blas,
        rt_tlas,
        rt_refits,
        rt_gi_on ? "true" : "false",
        static_cast<double>(rt_ms),
        up_on ? "true" : "false",
        up_backend.c_str(),
        up_rw,
        up_rh,
        up_dw,
        up_dh,
        up_ngx ? "true" : "false",
        static_cast<double>(up_ms),
        ch_on ? "true" : "false",
        ch_cloth_verts,
        ch_hair_strands,
        static_cast<double>(ch_ms),
        atmo_on ? "true" : "false",
        clouds_on ? "true" : "false",
        static_cast<double>(clouds_atmo_ms),
        opts.multiplayer_stress ? "true" : "false",
        mp_final_stats.shard_count,
        mp_final_stats.peak_clients,
        mp_final_stats.replicated_entities,
        static_cast<unsigned long long>(mp_final_stats.handoffs_completed),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_hits),
        static_cast<unsigned long long>(mp_final_stats.lag_comp_queries),
        mp_final_stats.avg_client_kbps,
        mp_final_stats.peak_client_kbps,
        mp_final_stats.budget_kbps_cap,
        mp_final_stats.budget_compliant ? "true" : "false",
        bp_scripts_loaded,
        static_cast<double>(bp_ticks),
        static_cast<double>(bp_charge),
        bp_unlocked ? "true" : "false",
        static_cast<double>(bp_gate_y),
        active_backend_name.c_str(),
        static_cast<unsigned long long>(live_bytes));
    const bool save_requested = opts.verify_save_reload || !opts.save_slot_path.empty();
    if (live_bytes != 0ULL || !replay_verified || (save_requested && !save_ok)) {
        if (live_bytes != 0ULL) {
            std::fprintf(stderr, "Memory leak detected in stratum_demo: %llu bytes live\n",
                         static_cast<unsigned long long>(live_bytes));
            for (uint8_t t = 0u; t < static_cast<uint8_t>(MemoryTag::Count); ++t) {
                const TagStats ts = MemoryTracker::stats(static_cast<MemoryTag>(t));
                if (ts.current_bytes != 0ULL) {
                    std::fprintf(stderr, "  tag=%u current=%llu allocs=%llu frees=%llu\n",
                                 static_cast<unsigned>(t),
                                 static_cast<unsigned long long>(ts.current_bytes),
                                 static_cast<unsigned long long>(ts.total_allocs),
                                 static_cast<unsigned long long>(ts.total_frees));
                }
            }
        }
        if (!replay_verified) {
            std::fprintf(stderr, "Replay verification failed in stratum_demo\n");
        }
        if (save_requested && !save_ok) {
            std::fprintf(stderr, "Save-game verification failed in stratum_demo\n");
        }
        return 1;
    }

    return 0;
}
