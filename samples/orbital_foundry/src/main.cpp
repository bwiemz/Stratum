#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace stratum;

struct CliOptions {
    bool headless = false;
    bool frames_specified = false;
    bool nextgen = false;
    uint32_t frames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    std::filesystem::path dump_ppm_path;
    std::filesystem::path scene_path;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --headless          Run offscreen without a display server (default 120 frames)\n"
                 "  --frames <N>        Number of simulation/render frames to execute\n"
                 "  --dump-ppm <path>   Write final rendered frame to a binary P6 PPM file\n"
                 "  --scene <path>      Path to .stscene file (defaults to foundry.stscene)\n"
                 "  --width <W>         Render width in pixels (default 1280)\n"
                 "  --height <H>        Render height in pixels (default 720)\n"
                 "  --nextgen           Enable Next-Gen rendering (bindless PBR, meshlets, GI, SSAO, bloom, TAA)\n"
                 "  --help              Show this help text\n",
                 argv0);
}

bool parse_u32(std::string_view sv, uint32_t& out) {
    if (sv.empty()) {
        return false;
    }
    uint64_t val = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') {
            return false;
        }
        val = val * 10u + static_cast<uint64_t>(c - '0');
        if (val > UINT32_MAX) {
            return false;
        }
    }
    out = static_cast<uint32_t>(val);
    return true;
}

bool parse_cli(int argc, char** argv, CliOptions& opts, bool& help_requested) {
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
        } else if (arg == "--frames" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.frames)) {
                std::fprintf(stderr, "Invalid --frames value\n");
                return false;
            }
            opts.frames_specified = true;
        } else if (arg == "--dump-ppm" && i + 1 < argc) {
            opts.dump_ppm_path = argv[++i];
        } else if (arg == "--scene" && i + 1 < argc) {
            opts.scene_path = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.width) || opts.width == 0) {
                std::fprintf(stderr, "Invalid --width value\n");
                return false;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32(argv[++i], opts.height) || opts.height == 0) {
                std::fprintf(stderr, "Invalid --height value\n");
                return false;
            }
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            return false;
        }
    }

    if (opts.headless && !opts.frames_specified) {
        opts.frames = 120;
    }
    return true;
}

std::filesystem::path resolve_scene_path(const std::filesystem::path& explicit_path,
                                         const char* argv0) {
    std::error_code ec;
    if (!explicit_path.empty()) {
        return explicit_path;
    }

    std::vector<std::filesystem::path> candidates;

    // 1. Executable directory via /proc/self/exe
    const std::filesystem::path self_exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && self_exe.has_parent_path()) {
        candidates.push_back(self_exe.parent_path() / "scenes" / "foundry.stscene");
    }

    // 2. argv[0] directory fallback
    if (argv0 && argv0[0] != '\0') {
        const std::filesystem::path arg_exe(argv0);
        if (arg_exe.has_parent_path()) {
            candidates.push_back(arg_exe.parent_path() / "scenes" / "foundry.stscene");
        }
    }

    // 3. CWD-relative candidates
    candidates.emplace_back("scenes/foundry.stscene");
    candidates.emplace_back("samples/orbital_foundry/scenes/foundry.stscene");

    // 4. Compile-time fallback
#ifdef STRATUM_SAMPLE_SCENE_DIR
    candidates.push_back(std::filesystem::path(STRATUM_SAMPLE_SCENE_DIR) / "foundry.stscene");
#endif

    for (const auto& candidate : candidates) {
        if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
            return candidate;
        }
    }
    return candidates.front();
}

Quat look_at_quat(Vec3 pos, Vec3 target) noexcept {
    Vec3 fwd = target - pos;
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    const Vec3 z = -fwd;

    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;
    const float tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

void inject_headless_script(platform::InputSystem& input, uint32_t frame) noexcept {
    using platform::ActionId;

    // Clear all held actions each frame and assert exact deterministic timeline
    input.inject_action(ActionId::MoveForward, false);
    input.inject_action(ActionId::MoveBackward, false);
    input.inject_action(ActionId::MoveLeft, false);
    input.inject_action(ActionId::MoveRight, false);
    input.inject_action(ActionId::Jump, false);
    input.inject_action(ActionId::Fire, false);
    input.inject_action(ActionId::Boost, false);

    // Phase 1 (frames 5..24): Drive forward with boost thrust toward crate pyramid
    if (frame >= 5 && frame <= 24) {
        input.inject_action(ActionId::MoveForward, true);
    }
    if (frame >= 10 && frame <= 22) {
        input.inject_action(ActionId::Boost, true);
    }

    // Fire dynamic rigid-body spheres into crate pyramid & stacks
    if (frame == 18 || frame == 34 || frame == 52 || frame == 72) {
        input.inject_action(ActionId::Fire, true);
    }

    // Phase 2 (frames 26..48): Strafe right toward right crate stack
    if (frame >= 26 && frame <= 48) {
        input.inject_action(ActionId::MoveRight, true);
    }

    // Jump impulse on frame 40
    if (frame == 40) {
        input.inject_action(ActionId::Jump, true);
    }

    // Phase 3 (frames 54..76): Maneuver left + forward slightly
    if (frame >= 54 && frame <= 76) {
        input.inject_action(ActionId::MoveLeft, true);
        if (frame <= 64) {
            input.inject_action(ActionId::MoveForward, true);
        }
    }

    // Phase 4 (frames 78..90): Reverse slightly to frame Rover in foreground/midground
    if (frame >= 78 && frame <= 90) {
        input.inject_action(ActionId::MoveBackward, true);
    }
    // Aim forward again on frames 91..95
    if (frame >= 91 && frame <= 95) {
        input.inject_action(ActionId::MoveForward, true);
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    bool help_requested = false;
    if (!parse_cli(argc, argv, opts, help_requested)) {
        print_usage(argv[0]);
        return 1;
    }
    if (help_requested) {
        print_usage(argv[0]);
        return 0;
    }

    const std::filesystem::path scene_path = resolve_scene_path(opts.scene_path, argv[0]);
    log_info("OrbitalFoundry", "Loading scene: {}", scene_path.string());

    int exit_code = 0;

    {
        auto scene_doc = scene::load_stscene(scene_path);
        if (!scene_doc) {
            log_error("OrbitalFoundry", "Failed to load scene '{}': {}",
                      scene_path.string(), scene_doc.error().message);
            return 1;
        }

        ecs::World world;
        assets::AssetRegistry registry;
        auto entity_map = scene::instantiate_scene(*scene_doc, world, registry, scene_path.parent_path());
        if (!entity_map) {
            log_error("OrbitalFoundry", "Failed to instantiate scene: {}",
                      entity_map.error().message);
            return 1;
        }

        // Load/register procedural mesh assets explicitly for runtime spawns & reticle
        auto proj_mesh_res = registry.load_mesh("proc://sphere");
        if (!proj_mesh_res) {
            log_error("OrbitalFoundry", "Failed to load projectile mesh: {}",
                      proj_mesh_res.error().message);
            return 1;
        }
        const uint64_t proj_mesh_id = *proj_mesh_res;
        const assets::MeshData* proj_mesh_data = registry.get_mesh(proj_mesh_id);

        // Register a dedicated procedural targeting marker mesh via AssetRegistry::register_mesh
        const uint64_t reticle_mesh_id = registry.register_mesh(
            "proc://orbital_reticle",
            assets::make_cylinder_mesh(0.32f, 0.08f, 20));
        const assets::MeshData* reticle_mesh_data = registry.get_mesh(reticle_mesh_id);

        const ecs::Entity target_reticle = world.create_entity();
        {
            ecs::NameComponent nc;
            nc.set_name("TargetReticle");
            world.add_component(target_reticle, nc);

            ecs::TransformComponent tf;
            tf.position = {0.0f, 0.05f, 0.0f};
            tf.dirty = true;
            world.add_component(target_reticle, tf);

            ecs::MeshRendererComponent mr;
            mr.mesh_asset_id = reticle_mesh_id;
            if (reticle_mesh_data) {
                mr.bounds_min = reticle_mesh_data->aabb_min;
                mr.bounds_max = reticle_mesh_data->aabb_max;
            }
            mr.visible = false;
            world.add_component(target_reticle, mr);

            ecs::MaterialComponent mc;
            mc.base_color = {0.20f, 1.0f, 0.72f, 1.0f};
            mc.metallic = 0.2f;
            mc.roughness = 0.2f;
            mc.emissive = 2.4f;
            world.add_component(target_reticle, mc);
        }

        // Initialize PhysicsWorld from instantiated ECS scene
        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(scene_doc->settings.gravity));
        physics.sync_from_ecs(world);

        // Initialize PlatformWindow & InputSystem
        platform::PlatformWindow window;
        platform::WindowDesc wdesc{};
        wdesc.title = "Stratum - Orbital Foundry";
        wdesc.width = opts.width;
        wdesc.height = opts.height;
        wdesc.headless = opts.headless;
        wdesc.resizable = true;

        if (auto st = window.init(wdesc); !st) {
            log_error("OrbitalFoundry", "Window init failed: {}", st.error().message);
            return 1;
        }

        platform::InputSystem input;

        // Initialize Vulkan 1.3/1.4 GPU-driven PBR Renderer
        render::Renderer renderer;
        render::RendererConfig rcfg{};
        rcfg.headless = opts.headless;
        rcfg.width = opts.width;
        rcfg.height = opts.height;
        rcfg.enable_validation = false;
        rcfg.shadow_map_size = 2048;
        rcfg.exposure = 1.05f;
        rcfg.ambient_color = scene_doc->settings.ambient;
        rcfg.window = &window;
        if (opts.nextgen) {
            rcfg.enable_nextgen_defaults();
        }

        if (auto st = renderer.init(rcfg); !st) {
            log_error("OrbitalFoundry", "Renderer init failed: {}", st.error().message);
            window.shutdown();
            return 1;
        }

        auto find_entity = [&](std::string_view name) -> ecs::Entity {
            auto it = entity_map->entities.find(std::string(name));
            return (it != entity_map->entities.end()) ? it->second : ecs::Entity::null();
        };

        const ecs::Entity floor_ent = find_entity("Floor");
        const ecs::Entity rover = find_entity("FoundryRover");
        const ecs::Entity beacon_hub = find_entity("OrbitalBeaconHub");
        const ecs::Entity beacon_ring = find_entity("OrbitalBeaconRing");

        if (opts.nextgen) {
            auto checker_tex = registry.load_texture("tex://checker", {}, true);
            auto brick_norm = registry.load_texture("tex://brick_normal", {}, false);
            auto grid_orm = registry.load_texture("tex://grid_orm", {}, false);
            if (checker_tex && brick_norm && grid_orm) {
                if (auto* fmat = world.get<ecs::MaterialComponent>(floor_ent)) {
                    fmat->albedo_tex_id = *checker_tex;
                    fmat->normal_tex_id = *brick_norm;
                    fmat->orm_tex_id = *grid_orm;
                }
                if (auto* rmat = world.get<ecs::MaterialComponent>(rover)) {
                    rmat->orm_tex_id = *grid_orm;
                }
            }
        }

        ecs::Entity main_cam = ecs::Entity::null();
        if (auto it = entity_map->cameras.find("MainCamera"); it != entity_map->cameras.end()) {
            main_cam = it->second;
        } else if (!entity_map->cameras.empty()) {
            main_cam = entity_map->cameras.begin()->second;
        }

        // Initialize Spatial 3D AudioSystem (headless-safe)
        audio::AudioSystem audio;
        audio::ClipId beacon_clip_id = 0;
        audio::ClipId fire_clip_id = 0;
        bool audio_ready = false;
        {
            audio::AudioConfig acfg{};
            acfg.headless = opts.headless;
            if (auto ast = audio.init(acfg); ast) {
                audio_ready = true;
                if (auto bc = audio.load_clip("audio://sine/220"); bc) {
                    beacon_clip_id = *bc;
                }
                if (auto fc = audio.load_clip("audio://pulse/140"); fc) {
                    fire_clip_id = *fc;
                }
                if (world.is_alive(main_cam) && !world.get<ecs::AudioListenerComponent>(main_cam)) {
                    world.add_component(main_cam, ecs::AudioListenerComponent{});
                }
                if (world.is_alive(beacon_hub) && beacon_clip_id != 0 &&
                    !world.get<ecs::AudioSourceComponent>(beacon_hub)) {
                    ecs::AudioSourceComponent asc{};
                    asc.clip_id = beacon_clip_id;
                    asc.volume = 0.35f;
                    asc.min_distance = 2.0f;
                    asc.max_distance = 60.0f;
                    asc.looping = true;
                    asc.spatial = true;
                    asc.playing = true;
                    world.add_component(beacon_hub, asc);
                }
            } else {
                log_warn("OrbitalFoundry", "Audio init warning: {}", ast.error().message);
            }
        }

        Vec3 rover_initial_pos = Vec3::zero();
        if (const auto* rtf = world.get<ecs::TransformComponent>(rover)) {
            rover_initial_pos = Vec3(rtf->position);
        }

        Vec3 cam_base_pos{0.0f, 11.0f, 22.0f};
        if (const auto* ctf = world.get<ecs::TransformComponent>(main_cam)) {
            cam_base_pos = Vec3(ctf->position);
        }

        constexpr float kFixedDt = physics::PhysicsWorld::kFixedTimestep;
        float sim_time = 0.0f;
        Vec3 rover_aim_dir{0.0f, -0.05f, -1.0f};
        bool pending_jump = false;
        bool pending_fire = false;
        uint32_t projectiles_spawned = 0;
        uint32_t raycast_hits = 0;
        uint32_t executed_frames = 0;
        render::FrameStats last_stats{};

        auto wall_prev = std::chrono::steady_clock::now();

        while (true) {
            if (opts.frames > 0 && executed_frames >= opts.frames) {
                break;
            }
            if (!opts.headless && window.should_close()) {
                break;
            }

            float frame_dt = kFixedDt;
            if (!opts.headless) {
                const auto now = std::chrono::steady_clock::now();
                frame_dt = std::clamp(
                    std::chrono::duration<float>(now - wall_prev).count(),
                    0.0f,
                    0.1f);
                wall_prev = now;
            }

            input.begin_frame();
            window.poll_events(input);

            if (opts.headless) {
                inject_headless_script(input, executed_frames);
            }
            if (input.is_pressed(platform::ActionId::Quit)) {
                break;
            }

            // Latch discrete one-shot actions so they are neither dropped on 0-substep
            // frames nor duplicated across multi-substep frames.
            if (input.just_pressed(platform::ActionId::Jump)) {
                pending_jump = true;
            }
            if (input.just_pressed(platform::ActionId::Fire)) {
                pending_fire = true;
            }

            const float step_dt = opts.headless ? kFixedDt : frame_dt;

            // 1-2. Fixed-timestep gameplay + PhysicsWorld simulation + ECS synchronization
            physics.step(
                step_dt,
                [&](float fixed_dt) {
                    sim_time += fixed_dt;
                    const bool do_jump = std::exchange(pending_jump, false);
                    const bool do_fire = std::exchange(pending_fire, false);

                    // Rover controls via InputSystem -> PhysicsWorld forces/impulses
                    if (world.is_alive(rover)) {
                        auto* rover_rb = world.get<ecs::RigidBodyDescComponent>(rover);
                        if (rover_rb && physics.is_valid_body(rover_rb->body_handle)) {
                            const float move_x = input.axis(platform::AxisId::MoveX);
                            const float move_y = input.axis(platform::AxisId::MoveY);
                            const bool boosting = input.is_pressed(platform::ActionId::Boost);

                            const Vec3 move_dir(move_x, 0.0f, -move_y);
                            const float move_len_sq = length_sq(move_dir);
                            if (move_len_sq > 1e-4f) {
                                const Vec3 norm_move = move_dir * (1.0f / std::sqrt(move_len_sq));
                                rover_aim_dir = normalize(Vec3(norm_move.x, -0.05f, norm_move.z));

                                const float drive_force = boosting ? 340.0f : 190.0f;
                                const float max_speed = boosting ? 14.0f : 8.5f;
                                const Vec3 vel = physics.body_linear_velocity(rover_rb->body_handle);
                                const Vec3 horiz_vel(vel.x, 0.0f, vel.z);
                                if (length(horiz_vel) < max_speed) {
                                    physics.apply_force(rover_rb->body_handle, norm_move * drive_force);
                                }
                            }

                            if (do_jump) {
                                const Vec3 vel = physics.body_linear_velocity(rover_rb->body_handle);
                                if (std::abs(vel.y) < 1.0f) {
                                    physics.apply_impulse(rover_rb->body_handle, Vec3(0.0f, 52.0f, 0.0f));
                                }
                            }

                            // Raycast targeting from Rover turret using live fixed-step position
                            const Vec3 rover_pos = physics.body_position(rover_rb->body_handle);
                            const Vec3 ray_origin = rover_pos + Vec3(0.0f, 0.9f, 0.0f) + rover_aim_dir * 1.25f;
                            const physics::RaycastHit hit = physics.raycast(ray_origin, rover_aim_dir, 50.0f);
                            if (auto* ret_mr = world.get<ecs::MeshRendererComponent>(target_reticle)) {
                                ret_mr->visible = hit.hit;
                            }
                            if (hit.hit) {
                                ++raycast_hits;
                                if (auto* ret_tf = world.get<ecs::TransformComponent>(target_reticle)) {
                                    ret_tf->position = (hit.point + hit.normal * 0.06f).to_float3();
                                    // Align cylinder +Y axis to hit normal
                                    const Vec3 up(0.0f, 1.0f, 0.0f);
                                    const float d = std::clamp(dot(up, hit.normal), -1.0f, 1.0f);
                                    if (d < 0.9995f) {
                                        Vec3 axis = cross(up, hit.normal);
                                        if (length_sq(axis) < 1e-6f) {
                                            axis = Vec3(1.0f, 0.0f, 0.0f);
                                        }
                                        ret_tf->rotation = Quat::from_axis_angle(axis, std::acos(d));
                                    } else {
                                        ret_tf->rotation = Quat::identity();
                                    }
                                    ret_tf->dirty = true;
                                }
                            }

                            // Fire launches a dynamic rigid-body sphere projectile
                            if (do_fire) {
                                const ecs::Entity proj = world.create_entity();
                                ecs::NameComponent pnc;
                                pnc.set_name("Projectile");
                                world.add_component(proj, pnc);

                                const Vec3 spawn_pos = rover_pos + Vec3(0.0f, 1.0f, 0.0f) + rover_aim_dir * 1.55f;
                                ecs::TransformComponent ptf;
                                ptf.position = spawn_pos.to_float3();
                                ptf.scale = {0.48f, 0.48f, 0.48f};
                                ptf.dirty = true;
                                world.add_component(proj, ptf);

                                ecs::MeshRendererComponent pmr;
                                pmr.mesh_asset_id = proj_mesh_id;
                                if (proj_mesh_data) {
                                    pmr.bounds_min = proj_mesh_data->aabb_min;
                                    pmr.bounds_max = proj_mesh_data->aabb_max;
                                }
                                pmr.visible = true;
                                world.add_component(proj, pmr);

                                ecs::MaterialComponent pmc;
                                pmc.base_color = {1.0f, 0.42f, 0.12f, 1.0f};
                                pmc.metallic = 0.7f;
                                pmc.roughness = 0.18f;
                                pmc.emissive = 1.6f;
                                world.add_component(proj, pmc);

                                const Vec3 launch_vel = normalize(Vec3(rover_aim_dir.x, 0.10f, rover_aim_dir.z)) * 22.0f;
                                ecs::RigidBodyDescComponent prb;
                                prb.type = ecs::BodyType::Dynamic;
                                prb.mass = 2.5f;
                                prb.restitution = 0.45f;
                                prb.friction = 0.4f;
                                prb.linear_velocity = launch_vel.to_float3();
                                world.add_component(proj, prb);

                                ecs::ColliderDescComponent pcol;
                                pcol.shape = ecs::ShapeType::Sphere;
                                pcol.radius = 0.24f;
                                world.add_component(proj, pcol);

                                // Apply slight impulse to targeted raycast body on fire for immediate tactile feedback
                                if (hit.hit && physics.is_valid_body(hit.body_handle)) {
                                    physics.apply_impulse_at_point(hit.body_handle, rover_aim_dir * 4.5f, hit.point);
                                }
                                if (audio_ready && fire_clip_id != 0) {
                                    (void)audio.play_clip(
                                        fire_clip_id, 0.7f, 1.0f, false, true,
                                        spawn_pos, launch_vel, 1.5f, 40.0f);
                                }
                                ++projectiles_spawned;
                            }
                        }
                    }

                    physics.sync_from_ecs(world);
                },
                [&](float /*fixed_dt*/) {
                    physics.sync_to_ecs(world);
                });

            // 3. Animate parented Orbital Beacon hierarchy
            if (auto* hub_tf = world.get<ecs::TransformComponent>(beacon_hub)) {
                hub_tf->position.y = 7.6f + 0.35f * std::sin(sim_time * 1.8f);
                hub_tf->rotation = Quat::from_axis_angle(Vec3::unit_y(), sim_time * 0.9f);
                hub_tf->dirty = true;
            }
            if (auto* ring_tf = world.get<ecs::TransformComponent>(beacon_ring)) {
                ring_tf->rotation = Quat::from_euler_xyz(
                    radians(22.0f) + 0.25f * std::sin(sim_time * 1.3f),
                    sim_time * 1.6f,
                    radians(12.0f));
                ring_tf->dirty = true;
            }

            // 4. Gently track Rover with MainCamera while keeping arena framed
            if (world.is_alive(main_cam)) {
                if (auto* cam_tf = world.get<ecs::TransformComponent>(main_cam)) {
                    Vec3 focus(0.0f, 1.5f, -1.0f);
                    if (const auto* rtf = world.get<ecs::TransformComponent>(rover)) {
                        focus = Vec3(rtf->position.x * 0.35f, 1.6f, rtf->position.z * 0.25f - 1.5f);
                    }
                    const Vec3 target_cam_pos = cam_base_pos + Vec3(focus.x * 0.45f, 0.0f, focus.z * 0.25f);
                    cam_tf->position = target_cam_pos.to_float3();
                    cam_tf->rotation = look_at_quat(target_cam_pos, focus);
                    cam_tf->dirty = true;
                }
            }

            // 5. Propagate parent-child world transforms & update spatial 3D audio
            ecs::propagate_transforms(world);
            if (audio_ready) {
                audio.update(world, opts.headless ? kFixedDt : frame_dt);
                if (opts.headless) {
                    float audio_scratch[512 * 2]{};
                    audio.render_frames(audio_scratch, 512);
                }
            }

            // 6. GPU-driven Vulkan PBR rendering
            auto render_res = renderer.render_world(world, registry);
            if (!render_res) {
                log_error("OrbitalFoundry", "Render failed: {}", render_res.error().message);
                exit_code = 1;
                break;
            }
            last_stats = *render_res;
            ++executed_frames;
        }

        if (exit_code == 0) {
            if (auto st = renderer.flush_and_readback_stats(last_stats); !st) {
                log_warn("OrbitalFoundry", "Stats readback warning: {}", st.error().message);
            }

            if (!opts.dump_ppm_path.empty()) {
                if (auto st = renderer.dump_ppm(opts.dump_ppm_path); !st) {
                    log_error("OrbitalFoundry", "Failed to dump PPM '{}': {}",
                              opts.dump_ppm_path.string(), st.error().message);
                    exit_code = 1;
                } else {
                    log_info("OrbitalFoundry", "Wrote PPM framebuffer to {}", opts.dump_ppm_path.string());
                }
            }

            Vec3 rover_final_pos = rover_initial_pos;
            if (const auto* rtf = world.get<ecs::TransformComponent>(rover)) {
                rover_final_pos = Vec3(rtf->position);
            }
            const float rover_disp = length(rover_final_pos - rover_initial_pos);
            const physics::PhysicsStats pstats = physics.stats();
            const rhi::VramStats vstats = renderer.vram_stats();
            const platform::ProcessMemoryStats mem_stats = platform::query_process_memory();

            log_info("OrbitalFoundry",
                     "Completed {} frames | Rover disp={:.2f}m | Projectiles={} | RayHits={} | "
                     "Bodies={} (awake={}, sleeping={}) | Draws main={}/{} shadow={} | "
                     "GPU={:.3f}ms | VRAM={:.2f}MiB | RSS={:.2f}MiB",
                     executed_frames,
                     rover_disp,
                     projectiles_spawned,
                     raycast_hits,
                     pstats.body_count,
                     pstats.awake_count,
                     pstats.sleeping_count,
                     last_stats.main_visible_draws,
                     last_stats.total_instances,
                     last_stats.shadow_visible_draws,
                     last_stats.total_gpu_ms,
                     static_cast<double>(vstats.tracked_used_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(mem_stats.rss_bytes) / (1024.0 * 1024.0));
        }

        if (audio_ready) {
            audio.shutdown();
        }
        renderer.shutdown();
        physics.clear();
        world.clear();
        registry.clear();
        window.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    if (live_bytes != 0) {
        log_error("OrbitalFoundry", "Memory leak detected on shutdown: {} live bytes remaining",
                  live_bytes);
        return 1;
    }

    log_info("OrbitalFoundry", "Clean shutdown verified (MemoryTracker::total_live_bytes() == 0)");
    return exit_code;
}
