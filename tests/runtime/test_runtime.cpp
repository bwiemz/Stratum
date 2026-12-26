#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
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
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unistd.h>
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
               (std::string(prefix) + "_" + std::to_string(static_cast<long>(::getpid())) +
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

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
