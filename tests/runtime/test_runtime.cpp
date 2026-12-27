#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

using namespace stratum;
using namespace stratum::runtime;

namespace {

struct TempDir {
    fs::path path;

    explicit TempDir(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

void write_text(const fs::path& p, std::string_view content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void expect_valid_ppm(const fs::path& ppm_path, uint32_t expected_w, uint32_t expected_h) {
    std::ifstream ifs(ppm_path, std::ios::binary);
    STRATUM_EXPECT_TRUE(ifs.is_open());
    std::string magic;
    uint32_t w = 0, h = 0, maxval = 0;
    ifs >> magic >> w >> h >> maxval;
    char ws = 0;
    ifs.get(ws);
    STRATUM_EXPECT_EQ(magic, std::string("P6"));
    STRATUM_EXPECT_EQ(w, expected_w);
    STRATUM_EXPECT_EQ(h, expected_h);
    STRATUM_EXPECT_EQ(maxval, 255u);
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 3u);
    ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), pixels.size());
    std::unordered_set<uint32_t> colors;
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
        colors.insert((uint32_t(pixels[i]) << 16) | (uint32_t(pixels[i + 1]) << 8) | pixels[i + 2]);
        if (colors.size() > 16) break;
    }
    STRATUM_EXPECT_TRUE(colors.size() > 4u);
}

scene::SceneDocument make_parity_scene(std::string_view name) {
    auto res = scene::SceneBuilder(name)
        .settings({0.0f, 0.0f, 0.0f}, {0.12f, 0.14f, 0.18f})
        .camera("MainCamera", {0.0f, 3.0f, 10.0f}, {0.0f, 0.5f, 0.0f})
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
        .entity("ForceBody")
            .pos(-5.0f, 0.0f, 3.0f)
            .mesh("proc://cube")
            .pbr({0.9f, 0.25f, 0.2f}, 0.35f, 0.1f)
            .box_physics(ecs::BodyType::Dynamic, 1.0f, {0.5f, 0.5f, 0.5f}, 0.0f, 0.0f)
        .entity("TiltedCapsule")
            .pos(-2.2f, 0.0f, -2.0f)
            .rot(18.0f, 25.0f, -14.0f)
            .mesh("proc://capsule")
            .pbr({0.25f, 0.75f, 0.95f}, 0.3f, 0.2f)
            .capsule_physics(ecs::BodyType::Dynamic, 1.0f, 0.4f, 0.6f, 0.3f, 0.2f)
        .entity("TargetSphere")
            .pos(-0.4f, 0.0f, -2.0f)
            .mesh("proc://sphere")
            .pbr({0.95f, 0.8f, 0.2f}, 0.25f, 0.4f)
            .sphere_physics(ecs::BodyType::Dynamic, 1.0f, 0.5f, 0.3f, 0.2f)
        .build();
    STRATUM_EXPECT_TRUE(res.has_value());
    scene::SceneDocument doc = *res;
    for (auto& ent : doc.entities) {
        if (ent.physics) {
            ent.physics->linear_damping = 0.0f;
            ent.physics->angular_damping = 0.0f;
        }
    }
    return doc;
}

} // namespace

STRATUM_TEST(simulation_clock_determinism_pause_timescale_and_guards) {
    // 1. Frame-rate independence across 30/60/100/120/144/240 FPS -> exact 60 ticks in 1.0 s
    const std::array<uint32_t, 6> rates = {30u, 60u, 100u, 120u, 144u, 240u};
    for (uint32_t fps : rates) {
        SimulationClock clock;
        const float dt = 1.0f / static_cast<float>(fps);
        uint32_t cb_ticks = 0;
        for (uint32_t f = 0; f < fps; ++f) {
            cb_ticks += clock.step(dt, [&](float fixed_dt) {
                STRATUM_EXPECT_NEAR(fixed_dt, 1.0f / 60.0f, 1e-6f);
            });
        }
        STRATUM_EXPECT_EQ(cb_ticks, 60u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 60ULL);
        STRATUM_EXPECT_EQ(clock.render_frame(), static_cast<uint64_t>(fps));
        STRATUM_EXPECT_NEAR(clock.sim_time(), 1.0, 1e-6);
    }

    // 2. Jittered variable frame durations summing to 1.0 s -> exact 60 ticks
    {
        SimulationClock clock;
        const std::array<float, 8> pattern = {
            0.004f, 0.031f, 0.008f, 0.019f, 0.006f, 0.024f, 0.011f, 0.022f
        }; // sum = 0.125 s (8 reps = 1.0 s)
        uint32_t ticks = 0;
        for (int rep = 0; rep < 8; ++rep) {
            for (float dt : pattern) {
                ticks += clock.advance(dt);
            }
        }
        STRATUM_EXPECT_EQ(ticks, 60u);
        STRATUM_EXPECT_NEAR(clock.sim_time(), 1.0, 1e-6);
    }

    // 3. Pause + single-tick stepping
    {
        SimulationClock clock;
        clock.set_paused(true);
        STRATUM_EXPECT_TRUE(clock.is_paused());
        for (int i = 0; i < 10; ++i) {
            STRATUM_EXPECT_EQ(clock.advance(1.0f / 60.0f), 0u);
        }
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 0ULL);
        STRATUM_EXPECT_NEAR(clock.sim_time(), 0.0, 1e-9);

        clock.step_single_tick();
        STRATUM_EXPECT_EQ(clock.advance(1.0f / 60.0f), 1u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 1ULL);
        STRATUM_EXPECT_EQ(clock.advance(1.0f / 60.0f), 0u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 1ULL);

        clock.set_paused(false);
        STRATUM_EXPECT_EQ(clock.advance(1.0f / 60.0f), 1u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 2ULL);
    }

    // 4. Time scale 0.5x and 2.0x
    {
        SimulationClock slow_clock;
        slow_clock.set_time_scale(0.5f);
        for (int f = 0; f < 60; ++f) {
            (void)slow_clock.advance(1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(slow_clock.fixed_tick(), 30ULL);
        STRATUM_EXPECT_NEAR(slow_clock.sim_time(), 0.5, 1e-6);

        SimulationClock fast_clock;
        fast_clock.set_time_scale(2.0f);
        for (int f = 0; f < 60; ++f) {
            (void)fast_clock.advance(1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(fast_clock.fixed_tick(), 120ULL);
        STRATUM_EXPECT_NEAR(fast_clock.sim_time(), 2.0, 1e-6);
    }

    // 5. Spiral-of-death clamp, interpolation alpha, and NaN/Inf/<=0 guards
    {
        SimulationClock clock;
        STRATUM_EXPECT_EQ(clock.advance(std::numeric_limits<float>::quiet_NaN()), 0u);
        STRATUM_EXPECT_EQ(clock.advance(std::numeric_limits<float>::infinity()), 0u);
        STRATUM_EXPECT_EQ(clock.advance(-std::numeric_limits<float>::infinity()), 0u);
        STRATUM_EXPECT_EQ(clock.advance(0.0f), 0u);
        STRATUM_EXPECT_EQ(clock.advance(-0.25f), 0u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 0ULL);

        // Half-step leaves alpha ~ 0.5
        STRATUM_EXPECT_EQ(clock.advance(1.0f / 120.0f), 0u);
        STRATUM_EXPECT_NEAR(clock.interpolation_alpha(), 0.5f, 1e-4f);

        // Huge hitch clamped to max_substeps (default 4)
        const uint32_t clamped = clock.advance(5.0f);
        STRATUM_EXPECT_EQ(clamped, 4u);
        STRATUM_EXPECT_TRUE(clock.interpolation_alpha() >= 0.0f && clock.interpolation_alpha() <= 1.0f);
    }
}

STRATUM_TEST(input_buffer_edge_latching_across_240fps_and_30fps) {
    using platform::ActionId;
    using platform::AxisId;

    // 1. 240 FPS: 1-frame Jump tap on a 0-substep frame MUST NOT be dropped
    {
        SimulationClock clock;
        platform::InputSystem raw;
        FixedStepInputBuffer buf;

        uint32_t jump_fires = 0;
        constexpr float dt = 1.0f / 240.0f;

        for (int f = 0; f < 8; ++f) {
            raw.begin_frame();
            if (f == 0) {
                raw.inject_action(ActionId::Jump, true);
            } else {
                raw.inject_action(ActionId::Jump, false);
            }
            buf.latch_frame(raw, dt);
            (void)clock.step(dt, [&](float fixed_dt) {
                buf.begin_fixed_step(fixed_dt);
                if (buf.consume_pressed(ActionId::Jump)) {
                    ++jump_fires;
                }
                buf.end_fixed_step();
            });
        }
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 2ULL);
        STRATUM_EXPECT_EQ(jump_fires, 1u);
    }

    // 2. 30 FPS (2 substeps/frame): discrete press fires ONCE, held movement fires on BOTH substeps
    {
        SimulationClock clock;
        platform::InputSystem raw;
        FixedStepInputBuffer buf;

        uint32_t fire_count = 0;
        uint32_t just_pressed_count = 0;
        uint32_t held_move_ticks = 0;
        float axis_sum = 0.0f;

        raw.begin_frame();
        raw.inject_action(ActionId::Fire, true);
        raw.inject_action(ActionId::MoveForward, true);
        buf.latch_frame(raw, 1.0f / 30.0f);

        const uint32_t substeps = clock.step(1.0f / 30.0f, [&](float fixed_dt) {
            buf.begin_fixed_step(fixed_dt);
            if (buf.just_pressed(ActionId::Fire)) {
                ++just_pressed_count;
            }
            if (buf.consume_pressed(ActionId::Fire)) {
                ++fire_count;
            }
            if (buf.is_pressed(ActionId::MoveForward)) {
                ++held_move_ticks;
            }
            axis_sum += buf.axis(AxisId::MoveY);
            buf.end_fixed_step();
        });

        STRATUM_EXPECT_EQ(substeps, 2u);
        STRATUM_EXPECT_EQ(just_pressed_count, 1u);
        STRATUM_EXPECT_EQ(fire_count, 1u);
        STRATUM_EXPECT_EQ(held_move_ticks, 2u);
        STRATUM_EXPECT_NEAR(axis_sum, 2.0f, 1e-5f);
    }

    // 3. Input buffer window (coyote retention & expiry)
    {
        platform::InputSystem raw;
        FixedStepInputBuffer buf(0.10f); // 100 ms window (6 ticks at 60 Hz)

        raw.begin_frame();
        raw.inject_action(ActionId::Jump, true);
        buf.latch_frame(raw, 1.0f / 60.0f);

        // Tick 0..2: do not consume yet, buffer remains active
        for (int t = 0; t < 3; ++t) {
            if (t > 0) {
                raw.begin_frame();
                raw.inject_action(ActionId::Jump, false);
                buf.latch_frame(raw, 1.0f / 60.0f);
            }
            buf.begin_fixed_step(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(buf.has_buffered_press(ActionId::Jump));
            buf.end_fixed_step();
        }
        // Tick 3: consume once -> succeeds once, then cleared
        buf.begin_fixed_step(1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(buf.consume_pressed(ActionId::Jump));
        STRATUM_EXPECT_FALSE(buf.consume_pressed(ActionId::Jump));
        STRATUM_EXPECT_FALSE(buf.has_buffered_press(ActionId::Jump));
        buf.end_fixed_step();

        // Press again and let it expire after > 0.10 s without consuming
        raw.begin_frame();
        raw.inject_action(ActionId::Jump, true);
        buf.latch_frame(raw, 1.0f / 60.0f);
        for (int t = 0; t < 8; ++t) {
            if (t > 0) {
                raw.begin_frame();
                raw.inject_action(ActionId::Jump, false);
                buf.latch_frame(raw, 1.0f / 60.0f);
            }
            buf.begin_fixed_step(1.0f / 60.0f);
            buf.end_fixed_step();
        }
        STRATUM_EXPECT_FALSE(buf.has_buffered_press(ActionId::Jump));
    }

    // 4. Synthesized fixed_step_input() drives .stscript on_action("Jump") identically at 30 & 240 FPS
    {
        TempDir tmp("rt_script_input");
        const fs::path script_path = tmp.path / "jump_counter.stscript";
        const fs::path scene_path = tmp.path / "jump_scene.stscene";
        write_text(script_path, "on_action(\"Jump\") { add_pos(0.0, 1.0, 0.0) }\n");
        write_text(scene_path, R"stscene(
scene "ScriptInputLatch" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.1] }
  camera "MainCamera" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Actor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "jump_counter.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

        auto run_script_pulse = [&](uint32_t fps) -> float {
            EngineRuntime rt;
            RuntimeConfig cfg{};
            cfg.headless = true;
            cfg.enable_renderer = false;
            cfg.enable_scripts = true;
            cfg.enable_audio = false;
            cfg.scene_path = scene_path;

            uint32_t frame_idx = 0;
            RuntimeHooks hooks{};
            hooks.on_frame_input = [&](EngineRuntime& r, float) {
                r.input().inject_action(ActionId::Jump, frame_idx == 1u);
                ++frame_idx;
            };
            STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());

            const float dt = 1.0f / static_cast<float>(fps);
            for (uint32_t f = 0; f < fps / 2u; ++f) {
                STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
            }
            const ecs::Entity actor = rt.entity_map().entities.at("Actor");
            const float y = rt.world().get<ecs::TransformComponent>(actor)->position.y;
            rt.shutdown();
            return y;
        };

        STRATUM_EXPECT_NEAR(run_script_pulse(30u), 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(run_script_pulse(240u), 1.0f, 1e-5f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(runtime_chained_0_1_and_0_7_frame_rate_parity_and_controls) {
    const scene::SceneDocument doc = make_parity_scene("RuntimeParity0107");

    struct SimOutcome {
        float force_vx = 0.0f;
        float force_px = 0.0f;
        Vec3 cap_v{};
        Vec3 sph_v{};
        Vec3 cap_p{};
        Vec3 sph_p{};
        uint64_t fixed_ticks = 0;
    };

    auto run_for_one_second = [&](const std::vector<float>& dts) -> SimOutcome {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_audio = false;
        cfg.enable_animation = false;
        cfg.enable_scripts = false;

        uint32_t force_h = 0;
        uint32_t cap_h = 0;
        uint32_t sph_h = 0;
        std::vector<int> frame_order;

        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            const ecs::Entity fe = r.entity_map().entities.at("ForceBody");
            const ecs::Entity ce = r.entity_map().entities.at("TiltedCapsule");
            const ecs::Entity se = r.entity_map().entities.at("TargetSphere");
            force_h = r.world().get<ecs::RigidBodyDescComponent>(fe)->body_handle;
            cap_h = r.world().get<ecs::RigidBodyDescComponent>(ce)->body_handle;
            sph_h = r.world().get<ecs::RigidBodyDescComponent>(se)->body_handle;
        };
        hooks.on_frame_input = [&](EngineRuntime&, float) {
            frame_order.clear();
            frame_order.push_back(1);
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            frame_order.push_back(2);
            r.physics().apply_force(force_h, Vec3(10.0f, 0.0f, 0.0f));
            r.physics().apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
        };
        hooks.on_post_physics = [&](EngineRuntime&, float) {
            frame_order.push_back(3);
        };
        hooks.on_variable_update = [&](EngineRuntime&, float, float) {
            frame_order.push_back(4);
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        for (float dt : dts) {
            STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
            // Deterministic hook ordering check: 1 -> (2, 3)*substeps -> 4
            STRATUM_EXPECT_TRUE(frame_order.size() >= 2u);
            STRATUM_EXPECT_EQ(frame_order.front(), 1);
            STRATUM_EXPECT_EQ(frame_order.back(), 4);
            for (size_t i = 1; i + 1 < frame_order.size(); i += 2) {
                STRATUM_EXPECT_EQ(frame_order[i], 2);
                STRATUM_EXPECT_EQ(frame_order[i + 1], 3);
            }
        }

        SimOutcome out{};
        out.force_vx = rt.physics().body_linear_velocity(force_h).x;
        out.force_px = rt.physics().body_position(force_h).x;
        out.cap_v = rt.physics().body_linear_velocity(cap_h);
        out.sph_v = rt.physics().body_linear_velocity(sph_h);
        out.cap_p = rt.physics().body_position(cap_h);
        out.sph_p = rt.physics().body_position(sph_h);
        out.fixed_ticks = rt.clock().fixed_tick();
        rt.shutdown();
        return out;
    };

    const std::array<uint32_t, 4> rates = {30u, 60u, 120u, 240u};
    SimOutcome ref{};
    for (size_t idx = 0; idx < rates.size(); ++idx) {
        const uint32_t fps = rates[idx];
        std::vector<float> dts(fps, 1.0f / static_cast<float>(fps));
        const SimOutcome o = run_for_one_second(dts);
        STRATUM_EXPECT_EQ(o.fixed_ticks, 60ULL);
        STRATUM_EXPECT_NEAR(o.force_vx, 10.0f, 1e-3f);
        STRATUM_EXPECT_TRUE(o.sph_v.x > 2.0f);
        STRATUM_EXPECT_NEAR(o.cap_v.x + o.sph_v.x, 10.0f, 1e-2f);
        if (idx == 0) {
            ref = o;
        } else {
            STRATUM_EXPECT_NEAR(o.force_vx, ref.force_vx, 1e-4f);
            STRATUM_EXPECT_NEAR(o.force_px, ref.force_px, 1e-4f);
            STRATUM_EXPECT_NEAR(o.cap_v.x, ref.cap_v.x, 1e-4f);
            STRATUM_EXPECT_NEAR(o.sph_v.x, ref.sph_v.x, 1e-4f);
            STRATUM_EXPECT_NEAR(o.cap_p.x, ref.cap_p.x, 1e-4f);
            STRATUM_EXPECT_NEAR(o.sph_p.x, ref.sph_p.x, 1e-4f);
        }
    }

    // Variable jittered dt summing to 1.0 s matches exact 30/60/120/240 FPS parity
    {
        std::vector<float> jittered;
        const std::array<float, 8> pat = {
            0.004f, 0.031f, 0.008f, 0.019f, 0.006f, 0.024f, 0.011f, 0.022f
        };
        for (int r = 0; r < 8; ++r) {
            jittered.insert(jittered.end(), pat.begin(), pat.end());
        }
        const SimOutcome o = run_for_one_second(jittered);
        STRATUM_EXPECT_EQ(o.fixed_ticks, 60ULL);
        STRATUM_EXPECT_NEAR(o.force_vx, 10.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(o.cap_v.x, ref.cap_v.x, 1e-4f);
        STRATUM_EXPECT_NEAR(o.sph_v.x, ref.sph_v.x, 1e-4f);
    }

    // Pause, single-tick step, and time_scale 0.5x / 2.0x inside EngineRuntime
    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.start_paused = true;

        uint32_t force_h = 0;
        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            const ecs::Entity fe = r.entity_map().entities.at("ForceBody");
            force_h = r.world().get<ecs::RigidBodyDescComponent>(fe)->body_handle;
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            r.physics().apply_force(force_h, Vec3(10.0f, 0.0f, 0.0f));
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        for (int i = 0; i < 10; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(rt.physics().body_linear_velocity(force_h).x, 0.0f, 1e-6f);

        rt.clock().step_single_tick();
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_NEAR(rt.physics().body_linear_velocity(force_h).x, 10.0f / 60.0f, 1e-4f);

        rt.clock().set_paused(false);
        rt.clock().set_time_scale(0.5f);
        for (int i = 0; i < 60; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        // 1 + 30 ticks = 31 ticks * (10 / 60)
        STRATUM_EXPECT_NEAR(rt.physics().body_linear_velocity(force_h).x, 31.0f * (10.0f / 60.0f), 1e-3f);

        rt.clock().set_time_scale(2.0f);
        for (int i = 0; i < 30; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        // +60 ticks = 91 ticks * (10 / 60)
        STRATUM_EXPECT_NEAR(rt.physics().body_linear_velocity(force_h).x, 91.0f * (10.0f / 60.0f), 1e-3f);

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}
STRATUM_TEST(runtime_deferred_scene_transition_and_error_rollback) {
    TempDir tmp("rt_transitions");
    const fs::path scene_a_path = tmp.path / "scene_a.stscene";
    const fs::path scene_b_path = tmp.path / "scene_b.stscene";
    const fs::path ppm_a = tmp.path / "scene_a.ppm";
    const fs::path ppm_b = tmp.path / "scene_b.ppm";

    auto doc_a_res = scene::SceneBuilder("SceneA")
        .settings({0.0f, -9.81f, 0.0f}, {0.10f, 0.10f, 0.14f})
        .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.5f, 0.0f})
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.95f, 0.9f}, 3.5f)
        .entity("FloorA")
            .scale(20.0f, 1.0f, 20.0f)
            .mesh("proc://plane")
            .pbr({0.3f, 0.35f, 0.4f}, 0.7f, 0.0f)
        .entity("CubeA")
            .pos(0.0f, 1.2f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.95f, 0.15f, 0.15f}, 0.3f, 0.1f)
            .box_physics(ecs::BodyType::Dynamic, 1.0f, {0.5f, 0.5f, 0.5f}, 0.2f, 0.5f)
        .build();
    STRATUM_EXPECT_TRUE(doc_a_res.has_value());
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_a_path, *doc_a_res).has_value());

    auto doc_b_res = scene::SceneBuilder("SceneB")
        .settings({0.0f, 0.0f, 0.0f}, {0.14f, 0.18f, 0.14f})
        .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.5f, 0.0f})
        .light("Sun", {0.3f, -1.0f, -0.4f}, {0.95f, 1.0f, 0.92f}, 3.5f)
        .entity("FloorB")
            .scale(20.0f, 1.0f, 20.0f)
            .mesh("proc://plane")
            .pbr({0.25f, 0.4f, 0.3f}, 0.6f, 0.0f)
        .entity("SphereB")
            .pos(0.0f, 1.0f, 0.0f)
            .scale(1.5f, 1.5f, 1.5f)
            .mesh("proc://sphere")
            .pbr({0.15f, 0.9f, 0.25f}, 0.25f, 0.3f)
        .build();
    STRATUM_EXPECT_TRUE(doc_b_res.has_value());
    doc_b_res->entities[1].material->albedo_tex = "tex://checker";
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_b_path, *doc_b_res).has_value());

    // 1. Failed init with nonexistent scene -> zero leaks
    {
        EngineRuntime bad_rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.scene_path = tmp.path / "missing.stscene";
        STRATUM_EXPECT_FALSE(bad_rt.init(cfg).has_value());
        STRATUM_EXPECT_FALSE(bad_rt.is_initialized());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);

    // 2. Full headless Vulkan SceneA -> SceneB -> SceneA deferred transitions + failed reload rollback
    {
        std::vector<std::string> lifecycle_events;
        std::vector<fs::path> loaded_paths;
        bool requested_b_mid_step = false;
        bool saw_scene_a_after_request_same_frame = false;

        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.scene_path = scene_a_path;

        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& rt) {
            lifecycle_events.push_back("loaded:" + rt.scene_doc().name);
            loaded_paths.push_back(rt.scene_path());
        };
        hooks.on_scene_unloading = [&](EngineRuntime& rt) {
            lifecycle_events.push_back("unloading:" + rt.scene_doc().name);
        };
        hooks.on_fixed_update = [&](EngineRuntime& rt, float) {
            if (!requested_b_mid_step && rt.scene_doc().name == "SceneA" && rt.clock().fixed_tick() == 2ULL) {
                requested_b_mid_step = true;
                rt.request_scene_transition(scene_b_path);
            }
        };
        hooks.on_post_physics = [&](EngineRuntime& rt, float) {
            if (requested_b_mid_step && rt.has_pending_scene_transition()) {
                saw_scene_a_after_request_same_frame = (rt.scene_doc().name == "SceneA");
            }
        };

        EngineRuntime rt;
        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneA"));

        // Frame 1 (tick 1) & Frame 2 (tick 2 -> requests transition to SceneB mid-substep)
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(requested_b_mid_step);
        STRATUM_EXPECT_TRUE(saw_scene_a_after_request_same_frame);
        STRATUM_EXPECT_TRUE(rt.has_pending_scene_transition());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneA"));
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_a).has_value());

        // Frame 3 commits SceneA -> SceneB at frame boundary
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_FALSE(rt.has_pending_scene_transition());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneB"));
        STRATUM_EXPECT_EQ(rt.scene_path(), scene_b_path);
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("SphereB"));
        STRATUM_EXPECT_FALSE(rt.entity_map().entities.contains("CubeA"));
        STRATUM_EXPECT_TRUE(rt.dump_ppm(ppm_b).has_value());

        // Failed deferred transitions (missing file & missing mesh) preserve active SceneB and scene_path()
        rt.request_scene_transition(tmp.path / "nonexistent_scene.stscene");
        STRATUM_EXPECT_FALSE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneB"));
        STRATUM_EXPECT_EQ(rt.scene_path(), scene_b_path);
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("SphereB"));

        const fs::path broken_mesh_scene = tmp.path / "broken_mesh.stscene";
        write_text(broken_mesh_scene, R"stscene(
scene "BrokenMesh" {
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Missing" { mesh: "missing_asset.obj" }
}
)stscene");
        rt.request_scene_transition(broken_mesh_scene);
        STRATUM_EXPECT_FALSE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneB"));
        STRATUM_EXPECT_EQ(rt.scene_path(), scene_b_path);
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("SphereB"));

        // Transition SceneB -> SceneA by in-memory SceneDocument clears scene_path()
        rt.request_scene_transition(*doc_a_res, tmp.path);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("SceneA"));
        STRATUM_EXPECT_TRUE(rt.scene_path().empty());
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("CubeA"));

        rt.shutdown();

        STRATUM_EXPECT_EQ(loaded_paths.size(), 3u);
        STRATUM_EXPECT_EQ(loaded_paths[0], scene_a_path);
        STRATUM_EXPECT_EQ(loaded_paths[1], scene_b_path);
        STRATUM_EXPECT_TRUE(loaded_paths[2].empty());

        STRATUM_EXPECT_EQ(lifecycle_events.size(), 6u);
        STRATUM_EXPECT_EQ(lifecycle_events[0], std::string("loaded:SceneA"));
        STRATUM_EXPECT_EQ(lifecycle_events[1], std::string("unloading:SceneA"));
        STRATUM_EXPECT_EQ(lifecycle_events[2], std::string("loaded:SceneB"));
        STRATUM_EXPECT_EQ(lifecycle_events[3], std::string("unloading:SceneB"));
        STRATUM_EXPECT_EQ(lifecycle_events[4], std::string("loaded:SceneA"));
        STRATUM_EXPECT_EQ(lifecycle_events[5], std::string("unloading:SceneA"));
    }

    expect_valid_ppm(ppm_a, 320u, 240u);
    expect_valid_ppm(ppm_b, 320u, 240u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(runtime_transactional_all_subsystem_failures_and_in_place_reload) {
    TempDir tmp("rt_rank2_tx");

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };
    auto make_pcm16_wav = []() {
        std::vector<uint8_t> w(44u + 1600u, 0u);
        auto w32 = [&](size_t o, uint32_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
            w[o + 2] = uint8_t((v >> 16) & 0xFFu); w[o + 3] = uint8_t((v >> 24) & 0xFFu);
        };
        auto w16 = [&](size_t o, uint16_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
        };
        w[0] = 'R'; w[1] = 'I'; w[2] = 'F'; w[3] = 'F'; w32(4, uint32_t(w.size() - 8));
        w[8] = 'W'; w[9] = 'A'; w[10] = 'V'; w[11] = 'E';
        w[12] = 'f'; w[13] = 'm'; w[14] = 't'; w[15] = ' '; w32(16, 16);
        w16(20, 1); w16(22, 1); w32(24, 48000); w32(28, 96000); w16(32, 2); w16(34, 16);
        w[36] = 'd'; w[37] = 'a'; w[38] = 't'; w[39] = 'a'; w32(40, 1600);
        return w;
    };
    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> out(hdr.begin(), hdr.end());
        for (int i = 0; i < 4; ++i) { out.push_back(r); out.push_back(g); out.push_back(b); }
        return out;
    };

    fs::create_directories(tmp.path / "dir_a");
    fs::create_directories(tmp.path / "dir_b");
    write_bin(tmp.path / "dir_a" / "tex.ppm", make_ppm(220, 70, 50));
    write_bin(tmp.path / "dir_b" / "tex.ppm", make_ppm(50, 210, 90));
    write_bin(tmp.path / "beep.wav", make_pcm16_wav());
    write_text(tmp.path / "corrupt.wav", "NOT_A_VALID_RIFF_WAV_FILE");
    write_text(tmp.path / "broken_rig.gltf", R"({"asset":{"version":"2.0"},"buffers":[{"uri":"missing_buf.bin","byteLength":16}]})");
    write_text(tmp.path / "bad_script.stscript", "on_update { this_syntax_is_invalid((( }\n");
    // Script with persistent VM variable `counter`
    write_text(tmp.path / "counter.stscript",
               "var counter = 0.0\n"
               "on_update {\n"
               "  counter = counter + 1.0\n"
               "  set_pos(counter, 0.0, 0.0)\n"
               "}\n");

    const fs::path active_scene = tmp.path / "active.stscene";
    write_text(active_scene, R"stscene(
scene "ActiveTxScene" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.12] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "RootActor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm" }
    audio: { uri: "beep.wav", volume: 0.4, playing: true }
    script: { uri: "counter.stscript", kind: "vm", enabled: true }
  }
  entity "ChildOrb" {
    parent: "RootActor"
    pos: [0, 2, 0]
    mesh: "proc://sphere"
  }
}
)stscene");

    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_audio = true;
        cfg.enable_animation = true;
        cfg.enable_scripts = true;
        cfg.scene_path = active_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        // Advance 5 ticks so `counter` == 5.0 and RootActor.x == 5.0
        for (int i = 0; i < 5; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }

        const ecs::Entity root_h = rt.entity_map().entities.at("RootActor");
        const ecs::Entity child_h = rt.entity_map().entities.at("ChildOrb");
        STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(root_h)->position.x, 5.0f, 1e-4f);

        const uint64_t ticks_before = rt.clock().fixed_tick();
        const double sim_before = rt.clock().sim_time();
        const size_t meshes_before = rt.assets().mesh_count();
        const size_t tex_before = rt.assets().texture_count();
        const uint64_t asset_bytes_before = rt.assets().tracked_bytes();

        // Test EVERY subsystem failure mode via deferred transition & direct load_scene_transactional
        auto expect_tx_fail = [&](const std::string& label, const std::string& body) {
            const fs::path bad_path = tmp.path / ("fail_" + label + ".stscene");
            write_text(bad_path, body);
            rt.request_scene_transition(bad_path);
            auto st = rt.step_frame(1.0f / 60.0f);
            STRATUM_EXPECT_FALSE(st.has_value());

            // Active scene, path, clock, handles, hierarchy, assets, and tracked bytes 100% untouched
            STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("ActiveTxScene"));
            STRATUM_EXPECT_EQ(rt.scene_path(), active_scene);
            STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), ticks_before);
            STRATUM_EXPECT_NEAR(rt.clock().sim_time(), sim_before, 1e-9);
            STRATUM_EXPECT_EQ(rt.entity_map().entities.at("RootActor"), root_h);
            STRATUM_EXPECT_EQ(rt.entity_map().entities.at("ChildOrb"), child_h);
            STRATUM_EXPECT_TRUE(rt.world().is_alive(root_h) && rt.world().is_alive(child_h));
            STRATUM_EXPECT_EQ(rt.world().get<ecs::HierarchyComponent>(child_h)->parent, root_h);
            STRATUM_EXPECT_EQ(rt.assets().mesh_count(), meshes_before);
            STRATUM_EXPECT_EQ(rt.assets().texture_count(), tex_before);
            STRATUM_EXPECT_EQ(rt.assets().tracked_bytes(), asset_bytes_before);
        };

        expect_tx_fail("mesh", R"stscene(
scene "FailMesh" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Good" { mesh: "proc://torus", material: { albedo: [1,1,1], albedo_tex: "dir_b/tex.ppm" } }
  entity "Bad" { mesh: "no_such_mesh.obj" }
}
)stscene");

        expect_tx_fail("texture", R"stscene(
scene "FailTex" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Good" { mesh: "proc://torus", material: { albedo: [1,1,1], albedo_tex: "dir_b/tex.ppm" } }
  entity "Bad" { mesh: "proc://cube", material: { albedo: [1,1,1], normal_tex: "missing_norm.png" } }
}
)stscene");

        expect_tx_fail("skeleton", R"stscene(
scene "FailSkel" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Good" { mesh: "proc://torus", material: { albedo: [1,1,1], albedo_tex: "dir_b/tex.ppm" } }
  entity "BadSkel" { mesh: "proc://cube", skeleton: { uri: "broken_rig.gltf", clip: 0 } }
}
)stscene");

        expect_tx_fail("audio_corrupt", R"stscene(
scene "FailAudio" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Good" { mesh: "proc://torus", material: { albedo: [1,1,1], albedo_tex: "dir_b/tex.ppm" } }
  entity "BadAud" { mesh: "proc://cube", audio: { uri: "corrupt.wav" } }
}
)stscene");

        expect_tx_fail("audio_stream_missing", R"stscene(
scene "FailStream" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "BadStream" { mesh: "proc://cube", audio: { uri: "missing_stream.wav", streamed: true } }
}
)stscene");

        expect_tx_fail("script_compile_err", R"stscene(
scene "FailScript" {
  camera "C" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Good" { mesh: "proc://torus", material: { albedo: [1,1,1], albedo_tex: "dir_b/tex.ppm" } }
  entity "BadScript" { mesh: "proc://cube", script: { uri: "bad_script.stscript", kind: "vm", enabled: true } }
}
)stscene");

        // Active script STILL runs cleanly after all 6 failed transitions (tick 6 -> counter == 6)
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(root_h)->position.x, 6.0f, 1e-4f);

        // Live in-place transactional hot reload preserves entity handles, hierarchy, AND VM `counter`!
        write_text(tmp.path / "counter.stscript",
                   "var counter = 0.0\n"
                   "on_update {\n"
                   "  counter = counter + 10.0\n"
                   "  set_pos(counter, 1.0, 0.0)\n"
                   "}\n");
        write_text(active_scene, R"stscene(
scene "ActiveTxScene" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.12] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "RootActor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm", normal_tex: "dir_b/tex.ppm" }
    audio: { uri: "beep.wav", volume: 0.4, playing: true }
    script: { uri: "counter.stscript", kind: "vm", enabled: true }
  }
  entity "ChildOrb" {
    parent: "RootActor"
    pos: [0, 3, 0]
    mesh: "proc://sphere"
  }
  entity "AddedMarker" {
    parent: "ChildOrb"
    pos: [0, 1, 0]
    mesh: "proc://cylinder"
  }
}
)stscene");

        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_EQ(rt.entity_map().entities.at("RootActor"), root_h);
        STRATUM_EXPECT_EQ(rt.entity_map().entities.at("ChildOrb"), child_h);
        STRATUM_EXPECT_TRUE(rt.entity_map().entities.contains("AddedMarker"));
        STRATUM_EXPECT_EQ(
            rt.world().get<ecs::HierarchyComponent>(rt.entity_map().entities.at("AddedMarker"))->parent,
            child_h);

        // Next tick runs updated script with preserved counter (6.0 + 10.0 == 16.0, y == 1.0)!
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(root_h)->position.x, 16.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(root_h)->position.y, 1.0f, 1e-4f);

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(runtime_rank2_audio_anim_and_native_script_reconcile_regressions) {
    TempDir tmp("rt_rank2_regressions");

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };
    auto make_pcm16_wav = [](uint32_t sample_count) {
        const uint32_t data_bytes = sample_count * 2u;
        std::vector<uint8_t> w(44u + data_bytes, 0u);
        auto w32 = [&](size_t o, uint32_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
            w[o + 2] = uint8_t((v >> 16) & 0xFFu); w[o + 3] = uint8_t((v >> 24) & 0xFFu);
        };
        auto w16 = [&](size_t o, uint16_t v) {
            w[o] = uint8_t(v & 0xFFu); w[o + 1] = uint8_t((v >> 8) & 0xFFu);
        };
        w[0] = 'R'; w[1] = 'I'; w[2] = 'F'; w[3] = 'F'; w32(4, uint32_t(w.size() - 8));
        w[8] = 'W'; w[9] = 'A'; w[10] = 'V'; w[11] = 'E';
        w[12] = 'f'; w[13] = 'm'; w[14] = 't'; w[15] = ' '; w32(16, 16);
        w16(20, 1); w16(22, 1); w32(24, 48000); w32(28, 96000); w16(32, 2); w16(34, 16);
        w[36] = 'd'; w[37] = 'a'; w[38] = 't'; w[39] = 'a'; w32(40, data_bytes);
        return w;
    };
    auto base64_encode = [](const std::vector<uint8_t>& data) {
        static constexpr char kChars[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0;
        while (i < data.size()) {
            const uint32_t b0 = data[i++];
            const bool has1 = i < data.size();
            const uint32_t b1 = has1 ? data[i++] : 0;
            const bool has2 = i < data.size();
            const uint32_t b2 = has2 ? data[i++] : 0;
            const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kChars[(triple >> 18) & 0x3Fu]);
            out.push_back(kChars[(triple >> 12) & 0x3Fu]);
            out.push_back(has1 ? kChars[(triple >> 6) & 0x3Fu] : '=');
            out.push_back(has2 ? kChars[triple & 0x3Fu] : '=');
        }
        return out;
    };
    auto make_rigged_gltf = [&]() {
        std::vector<uint8_t> bin;
        auto append_bytes = [&](const void* ptr, size_t sz) -> size_t {
            const size_t off = bin.size();
            const auto* b = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), b, b + sz);
            return off;
        };
        const float pos[12] = {-0.5f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.5f, 2.0f, 0.0f, -0.5f, 2.0f, 0.0f};
        const float norm[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
        const uint8_t joints0[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0};
        const float weights0[16] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.5f, 0.5f, 0, 0};
        const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};
        const Mat4 ibm0 = Mat4::identity();
        const Mat4 ibm1 = Mat4::trs(Vec3(0.0f, -1.0f, 0.0f), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
        float ibms[32]{};
        std::memcpy(ibms, &ibm0.cols[0].x, 16 * sizeof(float));
        std::memcpy(ibms + 16, &ibm1.cols[0].x, 16 * sizeof(float));
        const float times[2] = {0.0f, 1.0f};
        const Quat q_id = Quat::identity();
        const Quat q_rot = Quat::from_axis_angle(Vec3(0, 0, 1), std::numbers::pi_v<float> * 0.5f);
        const float rots[8] = {q_id.x, q_id.y, q_id.z, q_id.w, q_rot.x, q_rot.y, q_rot.z, q_rot.w};
        const size_t off_pos = append_bytes(pos, sizeof(pos));
        const size_t off_norm = append_bytes(norm, sizeof(norm));
        const size_t off_joints = append_bytes(joints0, sizeof(joints0));
        const size_t off_weights = append_bytes(weights0, sizeof(weights0));
        const size_t off_idx = append_bytes(indices, sizeof(indices));
        while (bin.size() % 4 != 0) bin.push_back(0);
        const size_t off_ibm = append_bytes(ibms, sizeof(ibms));
        const size_t off_time = append_bytes(times, sizeof(times));
        const size_t off_rot = append_bytes(rots, sizeof(rots));
        const std::string data_uri = "data:application/octet-stream;base64," + base64_encode(bin);
        return std::string(R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": ")") + data_uri + R"(", "byteLength": )" + std::to_string(bin.size()) + R"( }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": )" + std::to_string(off_pos) + R"(, "byteLength": 48 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_norm) + R"(, "byteLength": 48 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_joints) + R"(, "byteLength": 16 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_weights) + R"(, "byteLength": 64 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_idx) + R"(, "byteLength": 12 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_ibm) + R"(, "byteLength": 128 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_time) + R"(, "byteLength": 8 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_rot) + R"(, "byteLength": 32 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5121, "count": 4, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC4" },
    { "bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR" },
    { "bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC4" }
  ],
  "nodes": [
    { "name": "Root", "children": [1] },
    { "name": "Upper", "translation": [0.0, 1.0, 0.0] },
    { "name": "MeshNode", "mesh": 0, "skin": 0 }
  ],
  "skins": [{ "name": "Rig", "inverseBindMatrices": 5, "joints": [0, 1] }],
  "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3 }, "indices": 4 }] }],
  "animations": [{ "name": "Spin", "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }], "samplers": [{ "input": 6, "interpolation": "LINEAR", "output": 7 }] }]
})";
    };

    write_bin(tmp.path / "loop_a.wav", make_pcm16_wav(4800u));
    write_bin(tmp.path / "loop_b.wav", make_pcm16_wav(4800u));
    write_text(tmp.path / "rig.gltf", make_rigged_gltf());
    write_text(tmp.path / "vm.stscript",
               "var acc = 0.0\n"
               "on_update {\n"
               "  acc = acc + 1.0\n"
               "  set_pos(acc, 0.0, 0.0)\n"
               "}\n");
    std::error_code copy_ec;
    fs::copy_file(STRATUM_TEST_MODULE_V1, tmp.path / "mod_a.so", fs::copy_options::overwrite_existing, copy_ec);
    fs::copy_file(STRATUM_TEST_MODULE_V2, tmp.path / "mod_b.so", fs::copy_options::overwrite_existing, copy_ec);
    STRATUM_EXPECT_FALSE(static_cast<bool>(copy_ec));

    // --- 1 & 2: P0 initial audio playback (voice_handle == kInvalidVoice) + zombie voice cleanup ---
    {
        const fs::path audio_scene = tmp.path / "audio_reconcile.stscene";
        write_text(audio_scene, R"stscene(
scene "AudioReconcile" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.1] }
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "ClipEmitter" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    audio: { uri: "loop_a.wav", volume: 0.5, looping: true, spatial: false, playing: true, streamed: false }
  }
  entity "StreamEmitter" {
    pos: [1, 0, 0]
    mesh: "proc://sphere"
    audio: { uri: "loop_b.wav", volume: 0.5, looping: true, spatial: false, playing: true, streamed: true }
  }
}
)stscene");

        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_audio = true;
        cfg.scene_path = audio_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        // Regression #1: playing: true audio MUST start on tick 1 (not muted by voice_handle == 0)
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.audio() != nullptr);
        const ecs::Entity clip_e = rt.entity_map().entities.at("ClipEmitter");
        const ecs::Entity stream_e = rt.entity_map().entities.at("StreamEmitter");
        STRATUM_EXPECT_TRUE(rt.world().get<ecs::AudioSourceComponent>(clip_e)->playing);
        STRATUM_EXPECT_NE(rt.world().get<ecs::AudioSourceComponent>(clip_e)->voice_handle, audio::kInvalidVoice);
        STRATUM_EXPECT_TRUE(rt.world().get<ecs::AudioSourceComponent>(stream_e)->playing);
        STRATUM_EXPECT_NE(rt.world().get<ecs::AudioSourceComponent>(stream_e)->voice_handle, audio::kInvalidVoice);
        STRATUM_EXPECT_EQ(rt.audio()->stats().active_voices, 2u);
        STRATUM_EXPECT_EQ(rt.audio()->stats().streaming_voices, 1u);

        // Regression #2a: switching clip URI & flipping streamed: true->false stops old voices cleanly
        write_text(audio_scene, R"stscene(
scene "AudioReconcile" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.1] }
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "ClipEmitter" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    audio: { uri: "audio://sine/440", volume: 0.5, looping: true, spatial: false, playing: true, streamed: false }
  }
  entity "StreamEmitter" {
    pos: [1, 0, 0]
    mesh: "proc://sphere"
    audio: { uri: "loop_b.wav", volume: 0.5, looping: true, spatial: false, playing: true, streamed: false }
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.audio()->stats().active_voices, 2u);
        STRATUM_EXPECT_EQ(rt.audio()->stats().streaming_voices, 0u);

        // Regression #2b: removing audio from ClipEmitter and deleting StreamEmitter stops all voices
        write_text(audio_scene, R"stscene(
scene "AudioReconcile" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.1] }
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "ClipEmitter" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.audio()->stats().active_voices, 0u);
        STRATUM_EXPECT_EQ(rt.audio()->stats().streaming_voices, 0u);

        rt.shutdown();
    }

    // --- 5: AnimationSystem reclaims skinning state when surviving entity loses SkinnedMeshComponent ---
    {
        const fs::path anim_scene = tmp.path / "anim_reconcile.stscene";
        write_text(anim_scene, R"stscene(
scene "AnimReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "GuardA" {
    pos: [-1, 0, 0]
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
  entity "GuardB" {
    pos: [1, 0, 0]
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene");

        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_animation = true;
        cfg.scene_path = anim_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        const ecs::Entity guard_a = rt.entity_map().entities.at("GuardA");
        const ecs::Entity guard_b = rt.entity_map().entities.at("GuardB");
        STRATUM_EXPECT_TRUE(rt.animation() != nullptr);
        STRATUM_EXPECT_FALSE(rt.animation()->entity_skin_matrices(guard_a).empty());
        STRATUM_EXPECT_FALSE(rt.animation()->entity_skin_matrices(guard_b).empty());
        const uint64_t bytes_with_two = rt.animation()->tracked_bytes();

        // Remove skeleton from surviving GuardB while GuardA keeps its skeleton
        write_text(anim_scene, R"stscene(
scene "AnimReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "GuardA" {
    pos: [-1, 0, 0]
    skeleton: { uri: "rig.gltf", clip: 0, speed: 1.0, playing: true, looping: true }
  }
  entity "GuardB" {
    pos: [1, 0, 0]
    mesh: "proc://cube"
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.world().is_alive(guard_b));
        STRATUM_EXPECT_FALSE(rt.world().has<ecs::SkinnedMeshComponent>(guard_b));
        STRATUM_EXPECT_TRUE(rt.animation()->entity_skin_matrices(guard_b).empty());
        STRATUM_EXPECT_FALSE(rt.animation()->entity_skin_matrices(guard_a).empty());
        const uint64_t bytes_with_one = rt.animation()->tracked_bytes();
        STRATUM_EXPECT_TRUE(bytes_with_one < bytes_with_two);

        // Direct component removal outside reconcile is also reclaimed on AnimationSystem::update()
        rt.world().remove_component<ecs::SkinnedMeshComponent>(guard_a);
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.animation()->entity_skin_matrices(guard_a).empty());
        STRATUM_EXPECT_TRUE(rt.animation()->tracked_bytes() < bytes_with_one);

        rt.shutdown();
    }

    // --- 3: Native .so orphaned instance cleanup + same-URI vm <-> module kind switching ---
    {
        const fs::path script_scene = tmp.path / "script_reconcile.stscene";
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "mod_a.so", kind: "module", enabled: true }
  }
  entity "Agent2" {
    pos: [1, 0, 0]
    mesh: "proc://cube"
    script: { uri: "mod_a.so", kind: "module", enabled: true }
  }
  entity "Agent3" {
    pos: [2, 0, 0]
    mesh: "proc://cube"
    script: { uri: "mod_a.so", kind: "module", enabled: true }
  }
}
)stscene");

        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_scripts = true;
        cfg.scene_path = script_scene;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts() != nullptr);
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 3u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 1u);

        // Delete Agent3, remove script from Agent2, keep Agent1 on mod_a.so -> count drops 3 -> 1
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "mod_a.so", kind: "module", enabled: true }
  }
  entity "Agent2" {
    pos: [1, 0, 0]
    mesh: "proc://cube"
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 1u);

        // Switch Agent1 mod_a.so -> mod_b.so -> count stays 1, unused mod_a unloaded
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "mod_b.so", kind: "module", enabled: true }
  }
  entity "Agent2" {
    pos: [1, 0, 0]
    mesh: "proc://cube"
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 1u);

        // Switch Agent1 mod_b.so -> vm.stscript -> count stays 1, module_count == 0, vm_script_count == 1
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "vm.stscript", kind: "vm", enabled: true }
  }
  entity "Agent2" {
    pos: [1, 0, 0]
    mesh: "proc://cube"
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 0u);
        STRATUM_EXPECT_EQ(rt.scripts()->vm_script_count(), 1u);

        // Same-URI vm -> module -> vm kind switching on ReconcileInPlace without ID collision
        const fs::path dual_path = tmp.path / "dual_logic.bin";
        write_text(dual_path, "var n = 0.0\non_update { n = n + 1.0\n set_pos(n, 0.0, 0.0) }\n");
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "dual_logic.bin", kind: "vm", enabled: true }
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->vm_script_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 0u);

        // Overwrite dual_logic.bin with native module .so and flip kind: "vm" -> "module"
        fs::copy_file(STRATUM_TEST_MODULE_V1, dual_path, fs::copy_options::overwrite_existing, copy_ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(copy_ec));
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "dual_logic.bin", kind: "module", enabled: true }
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->vm_script_count(), 0u);

        // Overwrite dual_logic.bin back to VM script and flip kind: "module" -> "vm"
        write_text(dual_path, "var n = 0.0\non_update { n = n + 2.0\n set_pos(n, 0.0, 0.0) }\n");
        write_text(script_scene, R"stscene(
scene "ScriptReconcile" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "Agent1" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    script: { uri: "dual_logic.bin", kind: "vm", enabled: true }
  }
}
)stscene");
        STRATUM_EXPECT_TRUE(rt.reload_scene_transactional(SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);
        STRATUM_EXPECT_EQ(rt.scripts()->module_count(), 0u);
        STRATUM_EXPECT_EQ(rt.scripts()->vm_script_count(), 1u);

        // Conflicting kinds for same URI within a single incoming document fails in Phase 1
        const fs::path conflict_scene = tmp.path / "conflict.stscene";
        write_text(conflict_scene, R"stscene(
scene "Conflict" {
  camera "MainCam" { pos: [0, 2, 8], look_at: [0, 0, 0] }
  entity "A" { mesh: "proc://cube", script: { uri: "dual_logic.bin", kind: "vm", enabled: true } }
  entity "B" { mesh: "proc://cube", script: { uri: "dual_logic.bin", kind: "module", enabled: true } }
}
)stscene");
        STRATUM_EXPECT_FALSE(
            rt.load_scene_transactional(conflict_scene, SceneTransitionMode::ReconcileInPlace).has_value());
        STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("ScriptReconcile"));
        STRATUM_EXPECT_EQ(rt.scripts()->active_instance_count(), 1u);

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_engine_runtime_replay_bit_exact_across_framerates) {
    TempDir tmp("rt_rank4_replay");
    const fs::path replay_path = tmp.path / "engine_rt_120.streplay";
    const scene::SceneDocument doc = make_parity_scene("RuntimeReplayParity");
    constexpr uint32_t kTotalTicks = 120u;

    uint64_t expected_final_hash = 0;

    // 1. Record 120 ticks via EngineRuntime at 60 FPS
    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.clock.max_substeps = 8u;

        uint32_t crate_h = 0, cap_h = 0, frame_idx = 0;
        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            crate_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("ForceBody"))->body_handle;
            cap_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("TiltedCapsule"))->body_handle;
        };
        hooks.on_frame_input = [&](EngineRuntime& r, float) {
            r.input().inject_action(platform::ActionId::MoveRight, frame_idx < 60u);
            r.input().inject_action(platform::ActionId::Jump, frame_idx == 15u || frame_idx == 80u);
            ++frame_idx;
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
                r.physics().apply_force(crate_h, Vec3(10.0f, 0.0f, 0.0f));
                r.physics().apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
            }
            if (r.input_buffer().just_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 2.5f, 0.0f));
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        ReplayRecorder recorder;
        recorder.begin(99ULL, rt.clock().fixed_dt(), compute_text_hash("RuntimeReplayParity"), 1u);
        rt.set_replay_recorder(&recorder);

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        recorder.finish();
        STRATUM_EXPECT_EQ(recorder.data().ticks.size(), kTotalTicks);
        STRATUM_EXPECT_EQ(recorder.data().checkpoints.size(), kTotalTicks);
        expected_final_hash = compute_simulation_state_hash(rt.world(), rt.physics());
        STRATUM_EXPECT_TRUE(recorder.save(replay_path).has_value());
        rt.shutdown();
    }

    // 2. Replay through EngineRuntime at 30, 120, 240 FPS and jittered dt
    auto verify_rt_playback = [&](const std::vector<float>& dts) {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.clock.max_substeps = 8u;

        uint32_t crate_h = 0, cap_h = 0;
        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            crate_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("ForceBody"))->body_handle;
            cap_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("TiltedCapsule"))->body_handle;
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
                r.physics().apply_force(crate_h, Vec3(10.0f, 0.0f, 0.0f));
                r.physics().apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
            }
            if (r.input_buffer().just_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 2.5f, 0.0f));
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        rt.set_replay_player(&player);

        for (float dt : dts) {
            if (rt.clock().fixed_tick() >= kTotalTicks) {
                break;
            }
            STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), expected_final_hash);
        rt.shutdown();
    };

    for (uint32_t fps : {30u, 120u, 240u}) {
        verify_rt_playback(std::vector<float>(fps * 2u, 1.0f / static_cast<float>(fps)));
    }
    {
        const std::array<float, 6> j = {0.005f, 0.031f, 0.009f, 0.042f, 0.007f, 0.022f};
        std::vector<float> jitter;
        double acc = 0.0;
        size_t i = 0;
        while (acc < 2.05) {
            jitter.push_back(j[i % j.size()]);
            acc += j[i % j.size()];
            ++i;
        }
        verify_rt_playback(jitter);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_replay_playback_immune_to_live_input_noise_and_coyote_window) {
    TempDir tmp("rt_rank4_replay_noise");
    const fs::path replay_path = tmp.path / "coyote_noise_120.streplay";
    const scene::SceneDocument doc = make_parity_scene("RuntimeReplayCoyoteNoise");
    constexpr uint32_t kTotalTicks = 120u;
    constexpr float kBufferWindowSec = 0.10f; // 6 ticks at 60 Hz

    uint64_t expected_final_hash = 0;
    uint32_t recorded_coyote_jumps = 0;
    uint32_t recorded_expired_checks = 0;

    // 1. Record 120 ticks at 60 FPS with 100 ms coyote input buffer window:
    //    - Tick 10: Jump pressed; gameplay only allows consuming on tick 13 (3 ticks later -> within window -> MUST fire!)
    //    - Tick 40: Jump pressed; gameplay only allows consuming on tick 50 (10 ticks later -> expired -> MUST NOT fire!)
    //    - Tick 70: Fire pressed; consumed immediately on tick 70.
    //    - Ticks 1..60: MoveRight held -> 10 N force.
    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.clock.max_substeps = 8u;
        cfg.input_buffer_window_sec = kBufferWindowSec;

        uint32_t crate_h = 0, cap_h = 0, frame_idx = 0;
        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            crate_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("ForceBody"))->body_handle;
            cap_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("TiltedCapsule"))->body_handle;
        };
        hooks.on_frame_input = [&](EngineRuntime& r, float) {
            r.input().inject_action(platform::ActionId::MoveRight, frame_idx < 60u);
            r.input().inject_action(platform::ActionId::Jump, frame_idx == 9u || frame_idx == 39u);
            r.input().inject_action(platform::ActionId::Fire, frame_idx == 69u);
            ++frame_idx;
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            const uint64_t tick = r.clock().fixed_tick();
            if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
                r.physics().apply_force(crate_h, Vec3(10.0f, 0.0f, 0.0f));
                r.physics().apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
            }
            if (tick == 13u && r.input_buffer().consume_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 3.0f, 0.0f));
                ++recorded_coyote_jumps;
            }
            if (tick == 50u && r.input_buffer().consume_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 99.0f, 0.0f));
                ++recorded_expired_checks;
            }
            if (r.input_buffer().consume_pressed(platform::ActionId::Fire)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 0.0f, -2.0f));
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        ReplayRecorder recorder;
        recorder.begin(123ULL, rt.clock().fixed_dt(), compute_text_hash("RuntimeReplayCoyoteNoise"), 1u);
        rt.set_replay_recorder(&recorder);

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        recorder.finish();
        STRATUM_EXPECT_EQ(recorded_coyote_jumps, 1u);
        STRATUM_EXPECT_EQ(recorded_expired_checks, 0u);
        expected_final_hash = compute_simulation_state_hash(rt.world(), rt.physics());
        STRATUM_EXPECT_TRUE(recorder.save(replay_path).has_value());
        rt.shutdown();
    }

    // 2. Replay at 30, 60, 120, 240 FPS and jittered dt while spamming adversarial live inputs
    //    (both BEFORE attaching ReplayPlayer and on EVERY frame during playback!).
    auto verify_under_noise = [&](const std::vector<float>& dts) {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.clock.max_substeps = 8u;
        cfg.input_buffer_window_sec = kBufferWindowSec;

        uint32_t crate_h = 0, cap_h = 0, noise_frame = 0;
        uint32_t playback_coyote_jumps = 0;
        uint32_t playback_expired_checks = 0;
        uint32_t playback_fires = 0;

        RuntimeHooks hooks{};
        hooks.on_scene_loaded = [&](EngineRuntime& r) {
            crate_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("ForceBody"))->body_handle;
            cap_h = r.world().get<ecs::RigidBodyDescComponent>(r.entity_map().entities.at("TiltedCapsule"))->body_handle;
        };
        hooks.on_frame_input = [&](EngineRuntime& r, float) {
            // Adversarial live host input spam every frame during replay playback
            const bool toggle = (noise_frame % 2u) == 0u;
            r.input().inject_action(platform::ActionId::Jump, toggle);
            r.input().inject_action(platform::ActionId::Fire, !toggle);
            r.input().inject_action(platform::ActionId::MoveRight, !toggle);
            r.input().inject_action(platform::ActionId::MoveLeft, toggle);
            r.input().inject_axis(platform::AxisId::LookX, 42.0f);
            ++noise_frame;
        };
        hooks.on_fixed_update = [&](EngineRuntime& r, float) {
            const uint64_t tick = r.clock().fixed_tick();
            if (r.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
                r.physics().apply_force(crate_h, Vec3(10.0f, 0.0f, 0.0f));
                r.physics().apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
            }
            if (tick == 13u && r.input_buffer().consume_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 3.0f, 0.0f));
                ++playback_coyote_jumps;
            }
            if (tick == 50u && r.input_buffer().consume_pressed(platform::ActionId::Jump)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 99.0f, 0.0f));
                ++playback_expired_checks;
            }
            if (r.input_buffer().consume_pressed(platform::ActionId::Fire)) {
                r.physics().apply_impulse(crate_h, Vec3(0.0f, 0.0f, -2.0f));
                ++playback_fires;
            }
        };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_TRUE(rt.load_scene_document(doc).has_value());

        // Pre-pollute input_buffer_ BEFORE attaching ReplayPlayer
        rt.input().begin_frame();
        rt.input().inject_action(platform::ActionId::Fire, true);
        rt.input().inject_action(platform::ActionId::Jump, true);
        rt.input_buffer().latch_frame(rt.input(), 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(rt.input_buffer().has_buffered_press(platform::ActionId::Fire));

        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        rt.set_replay_player(&player);
        STRATUM_EXPECT_FALSE(rt.input_buffer().has_buffered_press(platform::ActionId::Fire));

        for (float dt : dts) {
            if (rt.clock().fixed_tick() >= kTotalTicks) {
                break;
            }
            STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
        }

        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().first_diverging_tick, 0ULL);
        STRATUM_EXPECT_EQ(playback_coyote_jumps, 1u);
        STRATUM_EXPECT_EQ(playback_expired_checks, 0u);
        STRATUM_EXPECT_EQ(playback_fires, 1u);
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), expected_final_hash);
        rt.shutdown();
    };

    for (uint32_t fps : {30u, 60u, 120u, 240u}) {
        verify_under_noise(std::vector<float>(fps * 2u, 1.0f / static_cast<float>(fps)));
    }
    {
        const std::array<float, 6> j = {0.004f, 0.033f, 0.008f, 0.041f, 0.006f, 0.023f};
        std::vector<float> jitter;
        double acc = 0.0;
        size_t i = 0;
        while (acc < 2.05) {
            jitter.push_back(j[i % j.size()]);
            acc += j[i % j.size()];
            ++i;
        }
        verify_under_noise(jitter);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank34_blueprint_spawn_prefab_instantiates_stprefab_in_runtime) {
    TempDir tmp("runtime_rank34_spawn_prefab");
    const fs::path prefab_dir = tmp.path / "prefabs";
    const fs::path script_dir = tmp.path / "scripts";
    const fs::path scene_dir = tmp.path / "scenes";
    fs::create_directories(prefab_dir);
    fs::create_directories(script_dir);
    fs::create_directories(scene_dir);

    const fs::path prefab_path = prefab_dir / "relic_pillar.stprefab";
    write_text(prefab_path, R"stprefab(
prefab "RelicPillar" {
  version: 2
  entity "PillarBase" {
    pos: [0, 0.5, 0], scale: [1.0, 1.0, 1.0]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.85, 0.95, 1.0], metallic: 0.5, roughness: 0.25 }
  }
  entity "PillarOrb" {
    parent: "PillarBase"
    pos: [0, 1.2, 0], scale: [0.5, 0.5, 0.5]
    mesh: "proc://sphere"
    material: { albedo: [1.0, 0.75, 0.2, 1.0], metallic: 0.8, roughness: 0.15 }
  }
}
)stprefab");

    const fs::path bp_path = script_dir / "spawner.stbp";
    write_text(bp_path, R"stbp(
blueprint "PrefabSpawnerBP" version 1 {
  var Entity spawned_root = 0
  node 1 OnInit @(20, 20) { title "On Init" }
  node 2 ConstVec3 @(20, 120) { vec3 (4, 0, -2) }
  node 3 SpawnPrefab @(240, 20) { str "../prefabs/relic_pillar.stprefab" }
  node 4 SetVar @(460, 20) { str "spawned_root" }
  exec 1.exec -> 3.exec
  exec 3.exec -> 4.exec
  data 2.value -> 3.pos
  data 3.spawned -> 4.value
}
)stbp");

    const fs::path scene_path = scene_dir / "spawn_test.stscene";
    write_text(scene_path, R"stscene(
scene "BlueprintSpawnPrefabTest" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "Spawner" {
    pos: [0, 0, 0]
    script: { uri: "../scripts/spawner.stbp", kind: "blueprint", enabled: true }
  }
}
)stscene");

    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_scripts = true;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());

        const ecs::Entity spawner = rt.entity_map().entities.at("Spawner");
        STRATUM_EXPECT_TRUE(rt.scripts() != nullptr);
        const auto watch = rt.scripts()->inspect_entity_variables(rt.world(), spawner);
        uint64_t root_packed = 0ULL;
        for (const auto& w : watch) {
            if (w.name == "spawned_root") root_packed = w.entity_val;
        }
        STRATUM_EXPECT_NE(root_packed, 0ULL);

        // Verify BOTH prefab entities (single root `relic_pillar_bp1` + child `relic_pillar_bp1/PillarOrb`)
        // were instantiated with meshes, materials, parent hierarchy, and exact composed world transforms!
        ecs::Entity found_base = ecs::Entity::null();
        ecs::Entity found_orb = ecs::Entity::null();
        for (const auto& [name, ent] : rt.entity_map().entities) {
            if (name == "relic_pillar_bp1") found_base = ent;
            if (name.find("PillarOrb") != std::string::npos) found_orb = ent;
        }
        STRATUM_EXPECT_TRUE(found_base.is_valid() && rt.world().is_alive(found_base));
        STRATUM_EXPECT_TRUE(found_orb.is_valid() && rt.world().is_alive(found_orb));
        STRATUM_EXPECT_EQ(found_base.packed(), root_packed);
        STRATUM_EXPECT_TRUE(rt.world().has<ecs::MeshRendererComponent>(found_base));
        STRATUM_EXPECT_TRUE(rt.world().has<ecs::MaterialComponent>(found_base));
        STRATUM_EXPECT_TRUE(rt.world().has<ecs::MeshRendererComponent>(found_orb));

        const auto* base_tf = rt.world().get<ecs::TransformComponent>(found_base);
        const auto* orb_tf = rt.world().get<ecs::TransformComponent>(found_orb);
        STRATUM_EXPECT_TRUE(base_tf != nullptr && orb_tf != nullptr);
        if (base_tf && orb_tf) {
            STRATUM_EXPECT_NEAR(base_tf->world_matrix.cols[3].x, 4.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(base_tf->world_matrix.cols[3].y, 0.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(base_tf->world_matrix.cols[3].z, -2.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(orb_tf->world_matrix.cols[3].x, 4.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(orb_tf->world_matrix.cols[3].y, 1.7f, 1e-4f);
            STRATUM_EXPECT_NEAR(orb_tf->world_matrix.cols[3].z, -2.0f, 1e-4f);
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
