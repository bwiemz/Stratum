#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace stratum;

struct DemoOptions {
    bool headless = false;
    bool nextgen = false;
    bool sun_only = false;
    bool frames_specified = false;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path scene_path;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path replay_out_path;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --headless            Run offscreen without a display server (default 90 frames)\n"
                 "  --frames <N>          Number of frames to simulate & render\n"
                 "  --width <W>           Viewport width (default 1280)\n"
                 "  --height <H>          Viewport height (default 720)\n"
                 "  --scene <path>        Path to .stscene (defaults to citadel.stscene)\n"
                 "  --dump-ppm <path>     Write final rendered frame to a binary P6 PPM file\n"
                 "  --replay-out <path>   Record deterministic .streplay trace to file\n"
                 "  --nextgen             Enable full Next-Gen post-processing stack (SSAO/SSR/Bloom/TAA)\n"
                 "  --sun-only            Disable Rank 11 advanced lighting/fog/local lights for comparison\n"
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
        } else if (arg == "--sun-only") {
            opts.sun_only = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.frames)) return false;
            opts.frames_specified = true;
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.width) || opts.width == 0) return false;
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.height) || opts.height == 0) return false;
        } else if (arg == "--scene" && i + 1 < argc) {
            opts.scene_path = argv[++i];
        } else if (arg == "--dump-ppm" && i + 1 < argc) {
            opts.dump_ppm_path = argv[++i];
        } else if (arg == "--replay-out" && i + 1 < argc) {
            opts.replay_out_path = argv[++i];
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
    const auto self_exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && self_exe.has_parent_path()) {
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
    bool checkpoint_reached = false;

    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig cfg{};
        cfg.headless = opts.headless;
        cfg.enable_renderer = true;
        cfg.enable_ui = true;
        cfg.enable_audio = false;
        cfg.width = opts.width;
        cfg.height = opts.height;
        cfg.title = "Stratum Citadel Demo";
        cfg.nextgen = opts.nextgen;
        cfg.scene_path = scene_path;

        ecs::Entity player_ent = ecs::Entity::null();
        ecs::Entity brazier_ent = ecs::Entity::null();
        ecs::Entity orb_ent = ecs::Entity::null();
        physics::CharacterController cc;
        Vec3 start_pos = Vec3::zero();
        Vec3 last_pos = Vec3::zero();
        float elapsed_sim = 0.0f;

        ui::UiNodeId status_label{};
        ui::UiNodeId progress_bar{};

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
            if (auto it = r.entity_map().entities.find("PhysicsOrb"); it != r.entity_map().entities.end()) {
                orb_ent = it->second;
            }

            r.world().each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { ++local_light_count; });
            r.world().each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { ++local_light_count; });
            r.world().each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { ++local_light_count; });

            if (opts.sun_only && r.renderer().is_initialized()) {
                render::RendererConfig rcfg = r.renderer().config();
                rcfg.enable_advanced_lighting = false;
                (void)r.renderer().set_config(rcfg);
            }

            // Build live Rank 9 HUD showing Rank 11 lighting + gameplay checkpoint state
            if (r.ui_context() != nullptr) {
                auto& tree = r.ui().tree();
                const auto panel = tree.create_panel("CitadelHud");
                if (auto* n = tree.get(panel)) {
                    n->layout.anchor_min = {0.0f, 0.0f};
                    n->layout.anchor_max = {0.0f, 0.0f};
                    n->layout.offset_min = {14.0f, 14.0f};
                    n->layout.size = {265.0f, 76.0f};
                    n->layout.padding = ui::UiEdges::all(10.0f);
                    n->layout.flex_direction = ui::FlexDirection::Column;
                    n->layout.gap = 6.0f;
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
                progress_bar = tree.create_progress_bar("HudCharge", 0.25f, panel);
                if (auto* n = tree.get(progress_bar)) {
                    n->layout.size = {240.0f, 12.0f};
                    n->style.fill_color = ui::UiColor::from_rgba8(60, 220, 140, 255);
                }
            }
        };

        hooks.on_fixed_update = [&](runtime::EngineRuntime& r, float fixed_dt) {
            elapsed_sim += fixed_dt;

            // Move player across courtyard through CheckpointGate toward PhysicsOrb
            Vec3 move_vel(0.0f, -6.0f, 0.0f);
            if (opts.headless) {
                if (elapsed_sim < 0.75f) {
                    move_vel.x = 4.2f;
                }
            } else {
                const auto& inp = r.input();
                if (inp.is_pressed(platform::ActionId::MoveRight)) move_vel.x += 4.5f;
                if (inp.is_pressed(platform::ActionId::MoveLeft))  move_vel.x -= 4.5f;
                if (inp.is_pressed(platform::ActionId::MoveForward)) move_vel.z -= 4.5f;
                if (inp.is_pressed(platform::ActionId::MoveBackward)) move_vel.z += 4.5f;
            }

            if (player_ent.is_valid() && r.world().is_alive(player_ent)) {
                const auto res = cc.move(r.physics(), move_vel, fixed_dt);
                last_pos = res.final_pos;
                if (auto* tf = r.world().get<ecs::TransformComponent>(player_ent)) {
                    tf->position = res.final_pos.to_float3();
                    tf->dirty = true;
                }
                // Detect checkpoint trigger crossing
                if (!checkpoint_reached && last_pos.x >= -1.0f) {
                    checkpoint_reached = true;
                    // Give the clearcoat PhysicsOrb a celebratory nudge!
                    if (orb_ent.is_valid()) {
                        if (const auto* rb = r.world().get<ecs::RigidBodyDescComponent>(orb_ent);
                            rb && rb->body_handle != physics::kInvalidBody) {
                            r.physics().apply_impulse(rb->body_handle, Vec3(1.8f, 2.2f, -0.6f));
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
            }

            // Subtle warm forge brazier flicker (real-time dynamic Rank 11 shadow-casting point light)
            if (brazier_ent.is_valid() && r.world().is_alive(brazier_ent)) {
                if (auto* pl = r.world().get<ecs::PointLightComponent>(brazier_ent)) {
                    pl->intensity = (checkpoint_reached ? 26.0f : 22.0f) + 2.5f * std::sin(elapsed_sim * 9.0f);
                }
            }
        };

        if (auto st = rt.init(cfg, std::move(hooks)); !st) {
            core::log_error("StratumDemo", "Failed to initialize demo: {}", st.error().message);
            return 1;
        }

        runtime::ReplayRecorder recorder;
        if (!opts.replay_out_path.empty()) {
            recorder.begin(11u, rt.clock().fixed_dt(),
                           runtime::compute_text_hash(scene_path.filename().string()), 1u);
            rt.set_replay_recorder(&recorder);
        }

        if (opts.headless) {
            const uint32_t n = std::max(opts.frames, 1u);
            for (uint32_t f = 0; f < n; ++f) {
                if (auto st = rt.step_frame(1.0f / 60.0f); !st) {
                    core::log_error("StratumDemo", "Frame {} failed: {}", f, st.error().message);
                    rt.shutdown();
                    return 1;
                }
            }
        } else {
            if (auto st = rt.run(); !st) {
                core::log_error("StratumDemo", "Run loop failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        if (!opts.dump_ppm_path.empty()) {
            if (auto st = rt.dump_ppm(opts.dump_ppm_path); !st) {
                core::log_error("StratumDemo", "PPM dump failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        if (!opts.replay_out_path.empty()) {
            recorder.finish();
            rt.set_replay_recorder(nullptr);
            if (auto st = recorder.save(opts.replay_out_path); !st) {
                core::log_error("StratumDemo", "Replay save failed: {}", st.error().message);
                rt.shutdown();
                return 1;
            }
        }

        disp = length(last_pos - start_pos);
        adv_on = rt.renderer().config().enable_advanced_lighting;
        rt.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::printf(
        "StratumDemo | adv_lighting=%s | local_lights=%u | player_disp=%.2f | checkpoint=%s | live_bytes=%llu\n",
        adv_on ? "true" : "false",
        local_light_count,
        disp,
        checkpoint_reached ? "true" : "false",
        static_cast<unsigned long long>(live_bytes));
    if (live_bytes != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in stratum_demo: %llu bytes live\n",
                     static_cast<unsigned long long>(live_bytes));
        return 1;
    }

    return 0;
}
