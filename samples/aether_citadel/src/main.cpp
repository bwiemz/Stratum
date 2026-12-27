#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/animation_system.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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
    bool headless = false;
    bool nextgen = false;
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
    std::filesystem::path profile_trace_path;
    std::filesystem::path save_slot_path;
};

bool parse_u32(std::string_view sv, uint32_t& out) noexcept {
    if (sv.empty()) return false;
    uint32_t v = 0u;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Aether Citadel: Relic Run (Standalone External Stratum Engine Game)\n"
        "Usage: %s [options]\n"
        "  --headless              Run offscreen headless verification\n"
        "  --fps <30|60|120>       Simulated display refresh rate in headless mode (default 60)\n"
        "  --sim-ticks <N>         Exact fixed simulation ticks to execute (default 160 headless)\n"
        "  --frames <N>            Render frame limit (alternative to --sim-ticks)\n"
        "  --width <W>             Framebuffer width (default 1280)\n"
        "  --height <H>            Framebuffer height (default 720)\n"
        "  --backend <name>        Graphics RHI backend: auto|vulkan|opengl|software (default auto)\n"
        "  --scene <path>          Override Level 1 scene path\n"
        "  --level2 <path>         Override Level 2 scene path\n"
        "  --dump-ppm <path>       Write final framebuffer P6 PPM\n"
        "  --replay-out <path>     Record deterministic fixed-step .streplay\n"
        "  --replay-in <path>      Play back and verify deterministic .streplay\n"
        "  --profile-trace <path>  Export multi-thread CPU + GPU Chrome Trace JSON\n"
        "  --save-slot <path>      Path for .stsave save-game file\n"
        "  --verify-save-reload    Mid-game save + corrupt rejection + .bak fallback + reload\n"
        "  --verify-pause-menu     Exercise paused clock + unscaled tween + controller Resume\n"
        "  --no-level2             Stay on Level 1 (disable Level 2 portal transition)\n"
        "  --no-plugin             Disable dynamic aether_game_plugin loading\n"
        "  --no-intro              Skip opening cinematic sequence\n"
        "  --nextgen               Enable Next-Gen PBR rendering stack\n"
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
        } else if (arg == "--nextgen") {
            opts.nextgen = true;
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
        } else if (arg == "--profile-trace" && i + 1 < argc) {
            opts.profile_trace_path = argv[++i];
        } else if (arg == "--save-slot" && i + 1 < argc) {
            opts.save_slot_path = argv[++i];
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
    uint32_t nav_polys = 0u;
    bool nav_detour = false;
    uint32_t crowd_agents = 0u;
    float crowd_min_clear = 99.0f;
    uint32_t particles_alive = 0u;
    uint64_t sub_emits = 0ULL;
    uint32_t ribbon_verts = 0u;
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

    const bool enable_profiler = !opts.profile_trace_path.empty();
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

    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.headless = opts.headless;
        cfg.enable_renderer = true;
        cfg.enable_animation = true;
        cfg.enable_ui = true;
        cfg.enable_audio = true;
        cfg.enable_particles = true;
        cfg.enable_job_system = true;
        cfg.defer_input_begin_frame = true;
        cfg.width = opts.width;
        cfg.height = opts.height;
        cfg.title = "Aether Citadel: Relic Run";
        cfg.backend = opts.backend;
        cfg.nextgen = opts.nextgen;
        if (!opts.no_plugin) {
            cfg.scene_path = level1_path;
            const std::filesystem::path pp = resolve_game_plugin(argv[0]);
            if (!pp.empty()) {
                cfg.plugin_paths.push_back(pp);
            }
        }

        auto load_game_scene = [&](runtime::EngineRuntime& r, const std::filesystem::path& spath) -> Status {
            if (!opts.no_plugin) {
                return r.load_scene_transactional(spath, runtime::SceneTransitionMode::ReplaceWorld);
            }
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
            return r.load_scene_document_transactional(
                doc, spath.parent_path(), runtime::SceneTransitionMode::ReplaceWorld);
        };

        // Active scene entities & gameplay controllers
        ecs::Entity player_ent = ecs::Entity::null();
        ecs::Entity platform_ent = ecs::Entity::null();
        ecs::Entity hinge_post_ent = ecs::Entity::null();
        ecs::Entity hinge_gate_ent = ecs::Entity::null();
        ecs::Entity ccd_orb_ent = ecs::Entity::null();
        ecs::Entity pickup_vfx_ent = ecs::Entity::null();
        ecs::Entity victory_vfx_ent = ecs::Entity::null();
        physics::JointHandle hinge_joint = physics::kInvalidJoint;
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

        // UI handles (HUD + Interactive Pause Menu)
        ui::UiNodeId hud_relics_label{};
        ui::UiNodeId hud_obj_label{};
        ui::UiNodeId hud_hp_bar{};
        ui::UiNodeId hud_energy_bar{};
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

        auto update_hud_widgets = [&](runtime::EngineRuntime& r) {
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
            if (auto* bar = tree.get(hud_hp_bar)) {
                bar->value = std::clamp(hero_hp / 100.0f, 0.0f, 1.0f);
            }
            if (auto* bar = tree.get(hud_energy_bar)) {
                bar->value = std::clamp(hero_energy / 100.0f, 0.0f, 1.0f);
            }
        };

        auto build_ui_overlay = [&](runtime::EngineRuntime& r) {
            if (r.ui_context() == nullptr) return;
            r.ui().clear_widgets();
            auto& tree = r.ui().tree();

            // 1. Live HUD (Nine-slice style bordered panel + SDF text + HP/Energy bars)
            const auto panel = tree.create_panel("AetherHud");
            if (auto* n = tree.get(panel)) {
                n->layout.anchor_min = {0.0f, 0.0f};
                n->layout.anchor_max = {0.0f, 0.0f};
                n->layout.offset_min = {14.0f, 14.0f};
                n->layout.size = {430.0f, 114.0f};
                n->layout.padding = ui::UiEdges::all(10.0f);
                n->layout.flex_direction = ui::FlexDirection::Column;
                n->layout.gap = 5.0f;
                n->style.bg_color = ui::UiColor::from_rgba8(12, 18, 32, 220);
                n->style.border_color = ui::UiColor::from_rgba8(72, 200, 255, 235);
                n->style.border_width = 2.0f;
            }
            const auto title = tree.create_label("HudTitle", "AETHER CITADEL: RELIC RUN", 14.0f, panel);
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

        auto rebuild_nav_and_crowd = [&](runtime::EngineRuntime& r) {
            r.set_crowd_manager(nullptr);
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

        auto bind_active_scene = [&](runtime::EngineRuntime& r) {
            player_ent = ecs::Entity::null();
            platform_ent = ecs::Entity::null();
            hinge_post_ent = ecs::Entity::null();
            hinge_gate_ent = ecs::Entity::null();
            ccd_orb_ent = ecs::Entity::null();
            pickup_vfx_ent = ecs::Entity::null();
            victory_vfx_ent = ecs::Entity::null();
            hinge_joint = physics::kInvalidJoint;
            ik2_idx = SIZE_MAX;
            fabrik_idx = SIZE_MAX;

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

            if (current_level == 1u) {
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

            // Bind AnimationSystem graph + event callback
            if (r.animation() && player_ent.is_valid()) {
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

        runtime::RuntimeHooks hooks{};
        hooks.on_scene_loaded = bind_active_scene;

        hooks.on_fixed_update = [&](runtime::EngineRuntime& r, float fixed_dt) {
            const uint64_t tick = r.clock().fixed_tick();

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
        };

        hooks.on_variable_update = [&](runtime::EngineRuntime& r, float, float) {
            if (r.renderer().is_initialized()) {
                custom_mats = std::max(custom_mats, r.renderer().custom_material_count());
                custom_mat_draws = std::max(custom_mat_draws, r.last_frame_stats().custom_material_draws);
            }
            const auto pstats = r.particles().stats();
            particles_alive = std::max(particles_alive, pstats.particles_alive);
            sub_emits = std::max(sub_emits, pstats.sub_emits);
            ribbon_verts = std::max(ribbon_verts, pstats.ribbon_verts);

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

        if (auto st = rt.init(cfg, std::move(hooks)); !st) {
            core::log_error("AetherCitadel", "EngineRuntime init failed: {}", st.error().message);
            return 1;
        }
        if (opts.no_plugin) {
            if (auto lst = load_game_scene(rt, level1_path); !lst) {
                core::log_error("AetherCitadel", "Fallback Level 1 load failed: {}", lst.error().message);
                rt.shutdown();
                return 1;
            }
        }

        // Attach Rank 4 ReplayRecorder or ReplayPlayer
        runtime::ReplayRecorder recorder;
        runtime::ReplayPlayer player;
        const bool is_replaying = !opts.replay_in_path.empty();
        if (is_replaying) {
            if (auto st = player.load(opts.replay_in_path); !st) {
                core::log_error("AetherCitadel", "Replay load failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
            rt.set_replay_player(&player);
        } else if (!opts.replay_out_path.empty()) {
            recorder.begin(0xAE74E2ULL, rt.clock().fixed_dt(), 0x1001ULL, 10u);
            rt.set_replay_recorder(&recorder);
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

            // 1. Save initial backup snapshot (save #1), then save #2 with rotate_backup=true so .bak is valid!
            const scene::SaveCustomBag bag1 = make_custom_bag();
            if (auto w1 = rt.save_to_slot(slot_path, bag1, scene::SaveFormat::Binary, false); !w1) {
                core::log_error("AetherCitadel", "Save #1 failed: {}", w1.error().message);
                return false;
            }
            if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                return false;
            }
            const uint64_t saved_tick = rt.clock().fixed_tick();
            const uint64_t saved_world_hash = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            const uint64_t saved_ai_hash = rt.ai() ? rt.ai()->compute_state_hash() : 0ULL;
            const uint64_t saved_seq_hash = rt.sequence_player().compute_state_hash();
            const uint32_t saved_relics = relics_collected;
            const int64_t saved_score = game_score;
            const float saved_plat_phase = platform_phase_sec;
            const scene::SaveCustomBag bag2 = make_custom_bag();
            if (auto w2 = rt.save_to_slot(slot_path, bag2, scene::SaveFormat::Binary, true); !w2) {
                core::log_error("AetherCitadel", "Save #2 failed: {}", w2.error().message);
                return false;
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
            if (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) != saved_world_hash) {
                core::log_error("AetherCitadel", "Corrupt save rejection mutated live world");
                return false;
            }

            // 3. Test load_from_slot_with_fallback on corrupted primary -> must recover cleanly from .bak!
            scene::SaveCustomBag fb_bag{};
            auto fb_res = rt.load_from_slot_with_fallback(slot_path, &fb_bag);
            if (!fb_res || !fb_res->used_backup) {
                core::log_error("AetherCitadel", "Save .bak fallback failed");
                return false;
            }
            bak_fallback_ok = true;

            // 4. Restore valid primary .stsave, advance 8 mutation frames, reload primary & verify bit-exact match!
            {
                std::ofstream ofs(slot_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(valid_primary_bytes.data()),
                          static_cast<std::streamsize>(valid_primary_bytes.size()));
            }
            for (int mf = 0; mf < 8; ++mf) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) return false;
            }
            scene::SaveCustomBag restored_bag{};
            auto lres = rt.load_from_slot(slot_path, &restored_bag);
            if (!lres) {
                core::log_error("AetherCitadel", "Primary save reload failed: {}", lres.error().message);
                return false;
            }

            const bool ok =
                (rt.clock().fixed_tick() == saved_tick) &&
                (runtime::compute_simulation_state_hash(rt.world(), rt.physics()) == saved_world_hash) &&
                (!rt.ai() || rt.ai()->compute_state_hash() == saved_ai_hash) &&
                (rt.sequence_player().compute_state_hash() == saved_seq_hash) &&
                (restored_bag.get_int("relics") == static_cast<int64_t>(saved_relics)) &&
                (restored_bag.get_int("score") == saved_score);

            // Re-sync local cached controllers after reload
            platform_phase_sec = saved_plat_phase;
            if (player_ent.is_valid() && rt.world().is_alive(player_ent)) {
                if (const auto* tf = rt.world().get<ecs::TransformComponent>(player_ent)) {
                    last_pos = Vec3(tf->position);
                    cc.set_position(last_pos);
                }
            }
            rebuild_nav_and_crowd(rt);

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

            return sim_frozen && tween_completed && moved_down && moved_up &&
                   pause_resume_clicked && !rt.clock().is_paused();
        };

        auto transition_to_level2 = [&]() -> bool {
            // Snapshot Level 1 streaming/terrain/foliage/sequence/AI metrics before transitioning!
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
            if (rt.world_streamer() && rt.world_streamer()->is_initialized()) {
                const auto sst = rt.world_streamer()->stats();
                stream_loaded = sst.loaded_cells;
                stream_hlod = sst.hlod_cells;
                stream_migrations = sst.total_migrations;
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

        // Main simulation loop
        const float frame_dt = 1.0f / static_cast<float>(opts.fps);
        const uint64_t target_ticks = is_replaying
            ? player.data().header.tick_count
            : (opts.sim_ticks_specified ? static_cast<uint64_t>(opts.sim_ticks)
                                        : (opts.frames_specified ? static_cast<uint64_t>(opts.max_frames) : 160ULL));
        const uint32_t max_frame_cap = opts.frames_specified
            ? opts.max_frames
            : static_cast<uint32_t>(target_ticks * std::max<uint32_t>(1u, opts.fps / 30u) + 64u);

        bool save_verified_done = false;
        bool pause_verified_done = false;

        if (opts.headless) {
            uint32_t frames_run = 0u;
            while (rt.clock().fixed_tick() < target_ticks && frames_run < max_frame_cap) {
                const uint64_t cur_tick = rt.clock().fixed_tick();

                // Inject deterministic gameplay inputs when NOT playing back a recorded .streplay
                if (!is_replaying) {
                    const bool hold_right = !victory && (cur_tick >= 12ULL);
                    const bool fire_orb = (current_level == 1u && cur_tick == 40ULL);
                    rt.input().inject_action(platform::ActionId::MoveRight, hold_right);
                    rt.input().inject_action(platform::ActionId::Fire, fire_orb);
                }

                if (auto st = rt.step_frame(frame_dt); !st) {
                    core::log_error("AetherCitadel", "Frame {} failed: {}", frames_run, st.error().message);
                    rt.shutdown();
                    return 1;
                }
                ++frames_run;

                // Mid-game Save/Reload + Corrupt Rejection + .bak Fallback (once Relic 2 is collected in Level 1)
                if (opts.verify_save_reload && !save_verified_done &&
                    current_level == 1u && relics_collected >= 2u && !is_replaying) {
                    save_verified_done = true;
                    save_ok = run_verify_save_and_bak();
                    if (!save_ok) {
                        rt.shutdown();
                        return 1;
                    }
                }

                // Interactive Pause Menu + Unscaled Tween + Controller Navigation Resume
                if (opts.verify_pause_menu && !pause_verified_done &&
                    current_level == 1u && relics_collected >= 2u && !is_replaying) {
                    pause_verified_done = true;
                    pause_menu_ok = run_verify_pause_menu();
                    if (!pause_menu_ok) {
                        rt.shutdown();
                        return 1;
                    }
                }

                // Clean Level 1 -> Level 2 Sanctum transition when Hero enters SanctumPortal!
                if (portal_triggered && current_level == 1u && !opts.no_level2) {
                    portal_triggered = false;
                    if (!transition_to_level2()) {
                        rt.shutdown();
                        return 1;
                    }
                }
            }

            if (!opts.dump_ppm_path.empty()) {
                if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                    core::log_error("AetherCitadel", "PPM dump failed: {}", st.error().message);
                    rt.shutdown();
                    return 1;
                }
            }
        } else {
            // Interactive windowed SDL3 + Vulkan playable mode!
            while (!rt.quit_requested() && !(rt.window().is_initialized() && rt.window().should_close())) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                    core::log_error("AetherCitadel", "Windowed frame failed: {}", st.error().message);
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
        }

        // Export Chrome Trace JSON if requested
        if (enable_profiler) {
            const auto psnap = core::Profiler::snapshot();
            prof_frames = psnap.total_frames_recorded;
            prof_cpu_zones = psnap.cpu_zones.size();
            prof_gpu_spans = psnap.total_gpu_spans;
            if (auto est = core::Profiler::export_chrome_trace_json(opts.profile_trace_path); !est) {
                core::log_error("AetherCitadel", "Profile trace export failed: {}", est.error().message);
                rt.shutdown();
                return 1;
            }
            core::Profiler::set_enabled(false);
            core::Profiler::clear();
            prof_guard.active = false;
        }

        if (is_replaying) {
            const auto& vr = player.verify_result();
            replay_ok = (vr.matched && vr.checkpoints_checked > 0u);
            rt.set_replay_player(nullptr);
        } else if (!opts.replay_out_path.empty()) {
            recorder.finish();
            rt.set_replay_recorder(nullptr);
            if (auto st = recorder.save(opts.replay_out_path); !st) {
                core::log_error("AetherCitadel", "Replay save failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        // Collect final metrics before teardown
        total_fixed_ticks = rt.clock().fixed_tick();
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

        if (rt.renderer().is_initialized()) {
            render::FrameStats fs{};
            (void)rt.flush_and_readback_stats(fs);
            if (current_level == 1u) {
                terrain_chunks = rt.renderer().terrain_gpu_stats().active_chunks;
                const auto fstats = rt.renderer().foliage_gpu_stats();
                foliage_layers = fstats.layer_count;
                foliage_instances = fstats.total_instances;
            }
            custom_mats = std::max(custom_mats, rt.renderer().custom_material_count());
            custom_mat_draws = std::max(custom_mat_draws, rt.last_frame_stats().custom_material_draws);
        }
        if (current_level == 1u && rt.world_streamer() && rt.world_streamer()->is_initialized()) {
            const auto sst = rt.world_streamer()->stats();
            stream_loaded = sst.loaded_cells;
            stream_hlod = sst.hlod_cells;
            stream_migrations = sst.total_migrations;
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

        rt.set_crowd_manager(nullptr);
        crowd.clear();
        nav_obstacles.clear();
        navmesh.clear();
        rt.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::printf(
        "AetherCitadel | victory=%s | relics=%u/3 | triggers=%u | level=%u | level_transitions=%u | "
        "fixed_ticks=%llu | fps=%u | stairs_climbed=%s | platform_carried=%s | ccd_hit=%s | hinge_moved=%s | "
        "save_ok=%s | bak_fallback_ok=%s | pause_menu_ok=%s | bad_reload_preserved=%s | replay_ok=%s | "
        "local_lights=%u | player_disp=%.2f | root_motion_dist=%.2f | ik2_err=%.5f | fabrik_err=%.5f | "
        "anim_events=%u | audio_voices=%u | anim_state=%s | nav_polys=%u | nav_detour=%s | "
        "crowd_agents=%u | crowd_min_clear=%.3f | particles_alive=%u | sub_emits=%llu | ribbon_verts=%u | "
        "prof_frames=%llu | prof_cpu_zones=%zu | prof_gpu_spans=%llu | terrain_chunks=%u | terrain_height=%.2f | "
        "foliage_layers=%u | foliage_instances=%u | stream_loaded=%u | stream_hlod=%u | stream_migrations=%llu | "
        "custom_mats=%zu | custom_mat_draws=%u | ai_agents=%zu | ai_alerts=%zu | ai_stimuli=%llu | "
        "seq_cues=%u | seq_cam_restored=%s | plugins_loaded=%zu | plugin_ticks=%llu | plugin_bt_calls=%llu | "
        "plugin_score=%llu | live_bytes=%llu\n",
        victory ? "true" : "false",
        relics_collected,
        triggers_fired,
        current_level,
        level_transitions,
        static_cast<unsigned long long>(total_fixed_ticks),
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
        nav_polys,
        nav_detour ? "true" : "false",
        crowd_agents,
        crowd_min_clear,
        particles_alive,
        static_cast<unsigned long long>(sub_emits),
        ribbon_verts,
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
        static_cast<unsigned long long>(live_bytes));

    if (live_bytes != 0ULL || !replay_ok ||
        (opts.verify_save_reload && (!save_ok || !bak_fallback_ok)) ||
        (opts.verify_pause_menu && !pause_menu_ok)) {
        std::fprintf(stderr, "AetherCitadel verification failure (live_bytes=%llu, replay_ok=%d, save_ok=%d, bak=%d, pause=%d)\n",
                     static_cast<unsigned long long>(live_bytes),
                     replay_ok ? 1 : 0,
                     save_ok ? 1 : 0,
                     bak_fallback_ok ? 1 : 0,
                     pause_menu_ok ? 1 : 0);
        return 1;
    }
    return 0;
}
