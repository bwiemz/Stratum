#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/scripting/script_host.hpp"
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
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;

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
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;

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
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;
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
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;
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
        rt.set_rng_seed(99ULL);

        ReplayRecorder recorder;
        STRATUM_EXPECT_TRUE(rt.start_replay_recording(&recorder, 1u).has_value());

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        recorder.finish();
        STRATUM_EXPECT_EQ(recorder.data().ticks.size(), kTotalTicks);
        STRATUM_EXPECT_EQ(recorder.data().checkpoints.size(), kTotalTicks);
        expected_final_hash = rt.compute_simulation_state_hash();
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
        rt.set_rng_seed(99ULL);

        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());

        for (float dt : dts) {
            if (rt.clock().fixed_tick() >= kTotalTicks) {
                break;
            }
            STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        STRATUM_EXPECT_TRUE(player.verify_result().verified);
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
        STRATUM_EXPECT_TRUE(player.verify_result().completed_all_ticks);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), expected_final_hash);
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
        rt.set_rng_seed(123ULL);

        ReplayRecorder recorder;
        STRATUM_EXPECT_TRUE(rt.start_replay_recording(&recorder, 1u).has_value());

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        recorder.finish();
        STRATUM_EXPECT_EQ(recorded_coyote_jumps, 1u);
        STRATUM_EXPECT_EQ(recorded_expired_checks, 0u);
        expected_final_hash = rt.compute_simulation_state_hash();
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
        rt.set_rng_seed(123ULL);

        // Pre-pollute input_buffer_ BEFORE attaching ReplayPlayer
        rt.input().begin_frame();
        rt.input().inject_action(platform::ActionId::Fire, true);
        rt.input().inject_action(platform::ActionId::Jump, true);
        rt.input_buffer().latch_frame(rt.input(), 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(rt.input_buffer().has_buffered_press(platform::ActionId::Fire));

        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());
        STRATUM_EXPECT_FALSE(rt.input_buffer().has_buffered_press(platform::ActionId::Fire));

        for (float dt : dts) {
            if (rt.clock().fixed_tick() >= kTotalTicks) {
                break;
            }
            STRATUM_EXPECT_TRUE(rt.step_frame(dt).has_value());
        }

        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        STRATUM_EXPECT_TRUE(player.verify_result().verified);
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
        STRATUM_EXPECT_EQ(player.verify_result().first_diverging_tick, 0ULL);
        STRATUM_EXPECT_EQ(playback_coyote_jumps, 1u);
        STRATUM_EXPECT_EQ(playback_expired_checks, 0u);
        STRATUM_EXPECT_EQ(playback_fires, 1u);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), expected_final_hash);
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
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;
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

STRATUM_TEST(rank3_transactional_save_restoration_fault_injection_matrix) {
    TempDir tmp("rt_rank3_tx_save");
    const fs::path scenes_dir = tmp.path / "scenes";
    const fs::path scripts_dir = tmp.path / "scripts";
    const fs::path seq_dir = tmp.path / "sequences";
    const fs::path cells_dir = tmp.path / "cells";
    fs::create_directories(scenes_dir);
    fs::create_directories(scripts_dir);
    fs::create_directories(seq_dir);
    fs::create_directories(cells_dir);

    // Real native C++23 module whose deserialize_state validates a magic header so we can
    // deterministically succeed on entities #1 & #2 and fail mid-entity-loop on entity #3 of 5!
    struct NativeCounterState {
        const StratumScriptHostApi* host = nullptr;
        void* host_ctx = nullptr;
        uint64_t entity = 0u;
        uint32_t counter = 0u;
        float energy = 0.0f;
    };
    struct NativeWire {
        uint32_t magic = 0x52335458u;
        uint32_t counter = 0u;
        float energy = 0.0f;
    };
    static const StratumScriptModuleDesc kFaultNativeMod = {
        .abi_version = STRATUM_SCRIPT_ABI_VERSION,
        .reserved = 0u,
        .module_name = "rank3_fault_native_mod",
        .create_instance = [](const StratumScriptHostApi* host, void* host_ctx, uint64_t entity) -> void* {
            return new NativeCounterState{host, host_ctx, entity, 10u, 1.0f};
        },
        .destroy_instance = [](void* inst) {
            delete static_cast<NativeCounterState*>(inst);
        },
        .on_init = [](void* inst) {
            auto* s = static_cast<NativeCounterState*>(inst);
            s->counter = 100u;
            s->energy = 5.5f;
        },
        .on_update = [](void* inst, float dt) {
            auto* s = static_cast<NativeCounterState*>(inst);
            ++s->counter;
            s->energy += dt * 4.0f;
        },
        .serialize_state = [](void* inst, void* out_bytes, size_t capacity) -> size_t {
            if (!out_bytes || capacity < sizeof(NativeWire)) {
                return sizeof(NativeWire);
            }
            const auto* s = static_cast<const NativeCounterState*>(inst);
            const NativeWire w{0x52335458u, s->counter, s->energy};
            std::memcpy(out_bytes, &w, sizeof(NativeWire));
            return sizeof(NativeWire);
        },
        .deserialize_state = [](void* inst, const void* in_bytes, size_t len) -> bool {
            if (!in_bytes || len != sizeof(NativeWire)) {
                return false;
            }
            NativeWire w{};
            std::memcpy(&w, in_bytes, sizeof(NativeWire));
            if (w.magic != 0x52335458u) {
                return false;
            }
            auto* s = static_cast<NativeCounterState*>(inst);
            s->counter = w.counter;
            s->energy = w.energy;
            return true;
        }
    };

    write_text(scripts_dir / "actor_vm.stscript", R"(
var charge = 1.0
on_init {
  charge = 10.0
}
on_update {
  charge = charge + dt * 6.0
}
)");

    write_text(scripts_dir / "actor_bp.stbp", R"stbp(
blueprint "Rank3CounterBP" version 1 {
  var Float score = 2.0
  node 1 OnUpdate @(20, 20) { title "On Update" }
  node 2 GetVar @(20, 120) { str "score" }
  node 3 ConstFloat @(20, 200) { float 1.5 }
  node 4 FloatMath @(220, 140) { op "add" }
  node 5 SetVar @(420, 20) { str "score" }
  exec 1.exec -> 5.exec
  data 2.value -> 4.a
  data 3.value -> 4.b
  data 4.result -> 5.value
}
)stbp");

    const fs::path seq_path = seq_dir / "intro.stseq";
    const std::string valid_seq_text = R"stseq(
sequence "Rank3Intro" {
  version: 1
  duration: 4.0
  loop: false
  transform_track "Actor0" {
    key { time: 0.0, pos: [0, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1] }
    key { time: 4.0, pos: [8, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1] }
  }
}
)stseq";
    write_text(seq_path, valid_seq_text);

    const fs::path cell0_path = cells_dir / "cell_0_0.stscene";
    const fs::path cell1_path = cells_dir / "cell_1_0.stscene";
    const std::string valid_cell0_text = R"stscene(
scene "Cell00" {
  version: 2
  entity "StreamCrate00" {
    pos: [10, 1, 10]
    mesh: "proc://cube"
  }
}
)stscene";
    const std::string valid_cell1_text = R"stscene(
scene "Cell10" {
  version: 2
  entity "StreamCrate10" {
    pos: [42, 1, 10]
    mesh: "proc://sphere"
  }
}
)stscene";
    write_text(cell0_path, valid_cell0_text);
    write_text(cell1_path, valid_cell1_text);

    const fs::path scene_a_path = scenes_dir / "scene_a.stscene";
    write_text(scene_a_path, R"stscene(
scene "Rank3SceneA" {
  version: 2
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.3, -1.0, -0.2], intensity: 2.0 }
  entity "Floor" {
    pos: [0, 0, 0], scale: [30, 0.5, 30]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [15, 0.25, 15] }
  }
  entity "Actor0" {
    pos: [0, 2, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 1.0 }
    script: { uri: "../scripts/actor_vm.stscript", kind: "vm", enabled: true }
  }
  entity "Actor1" {
    pos: [2, 2, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, shape: box, half_extents: [0.5, 0.5, 0.5], mass: 1.5 }
    script: { uri: "../scripts/actor_bp.stbp", kind: "blueprint", enabled: true }
  }
  entity "Actor2" {
    pos: [4, 2, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }
  }
  entity "Actor3" {
    pos: [6, 2, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }
  }
  entity "Actor4" {
    pos: [8, 2, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }
  }
}
)stscene");

    const fs::path scene_b_path = scenes_dir / "scene_b.stscene";
    write_text(scene_b_path, R"stscene(
scene "Rank3SceneB" {
  version: 2
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0] }
  entity "OtherB" {
    pos: [-5, 1, 0]
    mesh: "proc://cube"
  }
}
)stscene");

    const fs::path corrupt_scene_path = scenes_dir / "corrupt_scene.stscene";
    write_text(corrupt_scene_path, "scene \"Broken\" { entity \"X\" { invalid_token {{{");

    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_scripts = true;
        cfg.enable_particles = true;
        cfg.enable_cloth_hair = true;
        cfg.enable_ui = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.scene_path = scene_a_path;
        auto init_res = rt.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "rank3 rt.init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) return;

        // Bind native module to Actor2, Actor3, Actor4 (3 native entities + 2 VM/BP = 5 scripted actors!)
        STRATUM_EXPECT_TRUE(rt.scripts() != nullptr);
        auto mod_res = rt.scripts()->register_module("rank3_fault_native_mod", &kFaultNativeMod);
        STRATUM_EXPECT_TRUE(mod_res.has_value());
        const ecs::Entity actor0 = rt.entity_map().entities.at("Actor0");
        const ecs::Entity actor1 = rt.entity_map().entities.at("Actor1");
        const ecs::Entity actor2 = rt.entity_map().entities.at("Actor2");
        const ecs::Entity actor3 = rt.entity_map().entities.at("Actor3");
        const ecs::Entity actor4 = rt.entity_map().entities.at("Actor4");
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), actor2, *mod_res).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), actor3, *mod_res).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), actor4, *mod_res).has_value());

        // Attach Cloth (4x4 -> 25 verts), Hair (8x6 -> 48 pts), and ParticleEmitter onto live actors!
        {
            ecs::ClothComponent cl{};
            cl.cols = 4u;
            cl.rows = 4u;
            cl.width = 1.0f;
            cl.height = 1.2f;
            cl.bottom_width = 1.0f;
            cl.use_gpu_compute = false;
            cl.enabled = true;
            rt.world().add_component(actor0, std::move(cl));

            ecs::HairComponent hr{};
            hr.guide_strand_count = 8u;
            hr.points_per_strand = 6u;
            hr.strand_length = 0.45f;
            hr.use_gpu_compute = false;
            hr.enabled = true;
            rt.world().add_component(actor1, std::move(hr));

            ecs::ParticleEmitterComponent pe{};
            pe.seed = 777u;
            pe.max_particles = 64u;
            pe.spawn_rate = 60.0f;
            pe.enabled = true;
            rt.world().add_component(actor2, pe);
            rt.particles().sync_from_ecs(rt.world());
        }

        // Attach WorldStreamer with cell (0,0) loaded and cell (1,0) unloaded
        scene::WorldPartitionManifest man{};
        man.name = "Rank3Part";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 80.0f;
        scene::WorldCellDesc cell0{};
        cell0.coord = scene::GridCoord{0, 0};
        cell0.scene_path = "cells/cell_0_0.stscene";
        cell0.world_bounds = AABB{Vec3(0.0f, 0.0f, 0.0f), Vec3(32.0f, 10.0f, 32.0f)};
        man.cells.push_back(cell0);

        scene::WorldCellDesc cell1{};
        cell1.coord = scene::GridCoord{1, 0};
        cell1.scene_path = "cells/cell_1_0.stscene";
        cell1.world_bounds = AABB{Vec3(32.0f, 0.0f, 0.0f), Vec3(64.0f, 10.0f, 32.0f)};
        man.cells.push_back(cell1);
        WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(man, tmp.path, scfg).has_value());
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update(Vec3(4.0f, 1.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(scene::GridCoord{0, 0}), CellStreamState::Loaded);
        STRATUM_EXPECT_NE(rt.world_streamer()->cell_state(scene::GridCoord{1, 0}), CellStreamState::Loaded);

        // Start active cinematic sequence
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path, "../sequences/intro.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());

        // Advance to tick 10 -> save backup snapshot (.bak)
        rt.set_rng_seed(0x1111222233334444ULL);
        for (int i = 0; i < 10; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        const uint64_t tick10_hash = compute_simulation_state_hash(rt.world(), rt.physics());
        scene::SaveCustomBag bag10{};
        bag10.set_int("stage", 10);
        const fs::path slot_path = tmp.path / "rank3_slot.stsave";
        STRATUM_EXPECT_TRUE(rt.save_to_slot(slot_path, bag10, scene::SaveFormat::Binary, true).has_value());

        // Advance to tick 15 -> capture target save snapshot & rotate tick-10 into .bak!
        rt.set_rng_seed(0x5555666677778888ULL);
        rt.physics().set_gravity(Vec3(0.0f, -12.0f, 0.0f));
        for (int i = 0; i < 5; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        scene::SaveCustomBag bag15{};
        bag15.set_int("stage", 15);
        STRATUM_EXPECT_TRUE(rt.save_to_slot(slot_path, bag15, scene::SaveFormat::Binary, true).has_value());
        auto tick15_save_res = rt.capture_save_data(bag15);
        STRATUM_EXPECT_TRUE(tick15_save_res.has_value());
        const scene::SaveGameData valid_tick15_save = *tick15_save_res;

        // Advance to tick 30 with distinct gravity & rng_seed so live state diverges sharply!
        rt.set_rng_seed(0xAABBCCDDEEFF0011ULL);
        rt.physics().set_gravity(Vec3(0.0f, -14.5f, 0.0f));
        for (int i = 0; i < 15; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }

        // Capture COMPLETE pre-fault reference invariants at tick 30!
        auto read_vm_var = [&](ecs::Entity e, std::string_view name) -> float {
            const auto watch = rt.scripts()->inspect_entity_variables(rt.world(), e);
            for (const auto& w : watch) {
                if (w.name == name) return w.float_val;
            }
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            auto cr = rt.scripts()->capture_entity_script_state(rt.world(), e, snap);
            if (cr && *cr) {
                const uint64_t nh = fnv1a_64(name);
                for (const auto& sv : snap.vm_vars) {
                    if (sv.name_hash == nh) return sv.value;
                }
            }
            return -99999.0f;
        };
        auto read_native_wire = [&](ecs::Entity e) -> NativeWire {
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            auto cr = rt.scripts()->capture_entity_script_state(rt.world(), e, snap);
            STRATUM_EXPECT_TRUE(cr.has_value() && *cr);
            NativeWire w{};
            if (snap.native_state.size() == sizeof(NativeWire)) {
                std::memcpy(&w, snap.native_state.data(), sizeof(NativeWire));
            }
            return w;
        };

        const uint64_t pre_sim_hash = compute_simulation_state_hash(rt.world(), rt.physics());
        const size_t pre_alive = rt.world().alive_count();
        const uint64_t pre_tick = rt.clock().fixed_tick();
        const double pre_sim_time = rt.clock().sim_time();
        const double pre_accum = rt.clock().accumulator();
        const uint64_t pre_rng = rt.rng_seed();
        const Vec3 pre_grav = rt.physics().gravity();
        const uint32_t pre_body_count = rt.physics().stats().body_count;
        const float pre_vm_charge = read_vm_var(actor0, "charge");
        const float pre_bp_score = read_vm_var(actor1, "score");
        const NativeWire pre_nat2 = read_native_wire(actor2);
        const NativeWire pre_nat3 = read_native_wire(actor3);
        const NativeWire pre_nat4 = read_native_wire(actor4);
        const uint64_t pre_cloth_hash = physics::get_cloth_sim(*rt.world().get<ecs::ClothComponent>(actor0))->compute_state_hash();
        const uint64_t pre_hair_hash = physics::get_hair_sim(*rt.world().get<ecs::HairComponent>(actor1))->compute_state_hash();
        const uint64_t pre_part_hash = rt.particles().compute_state_hash();
        const uint32_t pre_part_alive = rt.particles().stats().particles_alive;
        const uint64_t pre_seq_hash = rt.sequence_player().compute_state_hash();
        const float pre_seq_time = rt.sequence_player().time_sec();
        const std::vector<scene::GridCoord> pre_cells = rt.world_streamer()->loaded_cell_coords();
        const auto pre_handles = std::array<ecs::Entity, 5>{actor0, actor1, actor2, actor3, actor4};
        STRATUM_EXPECT_TRUE(pre_part_alive > 0u);
        STRATUM_EXPECT_TRUE(pre_seq_time > 0.1f);
        STRATUM_EXPECT_TRUE(pre_vm_charge > 10.0f);
        STRATUM_EXPECT_TRUE(pre_bp_score > 20.0f);

        auto assert_zero_partial_mutation = [&]() {
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);
            STRATUM_EXPECT_EQ(rt.world().alive_count(), pre_alive);
            STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), pre_tick);
            STRATUM_EXPECT_NEAR(rt.clock().sim_time(), pre_sim_time, 1e-12);
            STRATUM_EXPECT_NEAR(rt.clock().accumulator(), pre_accum, 1e-12);
            STRATUM_EXPECT_EQ(rt.rng_seed(), pre_rng);
            STRATUM_EXPECT_NEAR(rt.physics().gravity().y, pre_grav.y, 1e-6f);
            STRATUM_EXPECT_EQ(rt.physics().stats().body_count, pre_body_count);
            for (size_t i = 0u; i < 5u; ++i) {
                STRATUM_EXPECT_TRUE(rt.world().is_alive(pre_handles[i]));
                STRATUM_EXPECT_EQ(rt.entity_map().entities.at("Actor" + std::to_string(i)), pre_handles[i]);
            }
            STRATUM_EXPECT_NEAR(read_vm_var(actor0, "charge"), pre_vm_charge, 1e-6f);
            STRATUM_EXPECT_NEAR(read_vm_var(actor1, "score"), pre_bp_score, 1e-6f);
            STRATUM_EXPECT_EQ(read_native_wire(actor2).counter, pre_nat2.counter);
            STRATUM_EXPECT_NEAR(read_native_wire(actor2).energy, pre_nat2.energy, 1e-6f);
            STRATUM_EXPECT_EQ(read_native_wire(actor3).counter, pre_nat3.counter);
            STRATUM_EXPECT_NEAR(read_native_wire(actor3).energy, pre_nat3.energy, 1e-6f);
            STRATUM_EXPECT_EQ(read_native_wire(actor4).counter, pre_nat4.counter);
            STRATUM_EXPECT_NEAR(read_native_wire(actor4).energy, pre_nat4.energy, 1e-6f);
            STRATUM_EXPECT_EQ(
                physics::get_cloth_sim(*rt.world().get<ecs::ClothComponent>(actor0))->compute_state_hash(),
                pre_cloth_hash);
            STRATUM_EXPECT_EQ(
                physics::get_hair_sim(*rt.world().get<ecs::HairComponent>(actor1))->compute_state_hash(),
                pre_hair_hash);
            STRATUM_EXPECT_EQ(rt.particles().compute_state_hash(), pre_part_hash);
            STRATUM_EXPECT_EQ(rt.particles().stats().particles_alive, pre_part_alive);
            STRATUM_EXPECT_EQ(rt.sequence_player().compute_state_hash(), pre_seq_hash);
            STRATUM_EXPECT_NEAR(rt.sequence_player().time_sec(), pre_seq_time, 1e-6f);
            STRATUM_EXPECT_EQ(rt.world_streamer()->loaded_cell_coords(), pre_cells);
        };

        // --- Fault 1: Missing & corrupt target scene_path ---
        {
            scene::SaveGameData bad = valid_tick15_save;
            bad.meta.scene_uri = (scenes_dir / "does_not_exist.stscene").generic_string();
            scene::SaveCustomBag bag_out{};
            auto r = rt.apply_save_data(bad, &bag_out);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::NotFound);
            STRATUM_EXPECT_TRUE(bag_out.empty());
            assert_zero_partial_mutation();
        }
        {
            scene::SaveGameData bad = valid_tick15_save;
            bad.meta.scene_uri = corrupt_scene_path.generic_string();
            scene::SaveCustomBag bag_out{};
            auto r = rt.apply_save_data(bad, &bag_out);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_TRUE(bag_out.empty());
            assert_zero_partial_mutation();
        }

        // --- Fault 2: Corrupt / missing / unknown streamed partition cell in save.meta.loaded_stream_cells (Phase 2) ---
        {
            scene::SaveGameData bad = valid_tick15_save;
            bad.meta.loaded_stream_cells = {scene::GridCoord{9, 9}};
            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::NotFound);
            assert_zero_partial_mutation();
        }
        {
            write_text(cell1_path, "scene \"CorruptCell\" { broken {{{");
            scene::SaveGameData bad = valid_tick15_save;
            bad.meta.loaded_stream_cells = {scene::GridCoord{0, 0}, scene::GridCoord{1, 0}};
            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            assert_zero_partial_mutation();

            fs::remove(cell1_path);
            auto r2 = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r2.has_value());
            STRATUM_EXPECT_EQ(r2.error().code, ErrorCode::NotFound);
            assert_zero_partial_mutation();

            write_text(cell1_path, valid_cell1_text);
        }

        // --- Fault 3: Failing restore_script_state mid-entity-loop on entity #3 of 5 (Phase 4) ---
        // Entities #0 (VM), #1 (Blueprint), #2 (native) succeed & mutate live memory first;
        // Entity #3 (native) fails deserialize_state due to bad magic -> FULL ROLLBACK!
        {
            scene::SaveGameData bad = valid_tick15_save;
            uint32_t native_seen = 0u;
            for (auto& se : bad.entities) {
                if (se.script && se.script->is_native_module) {
                    ++native_seen;
                    if (native_seen == 2u) {
                        // Corrupt the 2nd native entity (which is scripted entity #4 / mid-loop after #0,#1,#2 mutated!)
                        NativeWire bad_wire{0xBAD0BEEFu, 999u, 999.0f};
                        se.script->native_state.resize(sizeof(NativeWire));
                        std::memcpy(se.script->native_state.data(), &bad_wire, sizeof(NativeWire));
                    }
                }
            }
            STRATUM_EXPECT_EQ(native_seen, 3u);
            scene::SaveCustomBag bag_out{};
            auto r = rt.apply_save_data(bad, &bag_out);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_TRUE(bag_out.empty());
            assert_zero_partial_mutation();
        }
        // Also verify missing .stscript URI and kind mismatch fail cleanly
        {
            scene::SaveGameData bad = valid_tick15_save;
            for (auto& se : bad.entities) {
                if (se.name == "Actor0" && se.script) {
                    se.script->is_native_module = true; // kind mismatch against VM script
                }
            }
            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ValidationError);
            assert_zero_partial_mutation();
        }

        // --- Fault 4: Mismatched / corrupt cloth and hair snapshot counts (Phase 4 — previously ignored `(void)`!) ---
        {
            scene::SaveGameData bad_cloth_verts = valid_tick15_save;
            for (auto& se : bad_cloth_verts.entities) {
                if (se.cloth && !se.cloth->positions.empty()) {
                    se.cloth->positions.pop_back();
                    se.cloth->prev_positions.pop_back();
                    se.cloth->velocities.pop_back();
                    se.cloth->inv_masses.pop_back();
                }
            }
            auto r = rt.apply_save_data(bad_cloth_verts);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ValidationError);
            assert_zero_partial_mutation();
        }
        {
            scene::SaveGameData bad_cloth_stretch = valid_tick15_save;
            for (auto& se : bad_cloth_stretch.entities) {
                if (se.cloth && se.cloth->stretch_active.size() > 3u) {
                    se.cloth->stretch_active.resize(3u);
                }
            }
            auto r = rt.apply_save_data(bad_cloth_stretch);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ValidationError);
            assert_zero_partial_mutation();
        }
        {
            scene::SaveGameData bad_hair_pts = valid_tick15_save;
            for (auto& se : bad_hair_pts.entities) {
                if (se.hair && !se.hair->positions.empty()) {
                    se.hair->positions.pop_back();
                    se.hair->prev_positions.pop_back();
                    se.hair->prev_frame_positions.pop_back();
                    se.hair->velocities.pop_back();
                }
            }
            auto r = rt.apply_save_data(bad_hair_pts);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ValidationError);
            assert_zero_partial_mutation();
        }

        // --- Fault 5: Missing / corrupt .stseq sequence file or invalid sequence state in Phase 5 ---
        {
            scene::SaveGameData bad_missing_seq = valid_tick15_save;
            STRATUM_EXPECT_TRUE(bad_missing_seq.meta.active_sequence.has_value());
            bad_missing_seq.meta.active_sequence->sequence_uri = "../sequences/missing_seq.stseq";
            auto r = rt.apply_save_data(bad_missing_seq);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::NotFound);
            assert_zero_partial_mutation();
        }
        {
            write_text(seq_path, "sequence \"Corrupt\" { invalid {{{");
            auto r = rt.apply_save_data(valid_tick15_save);
            STRATUM_EXPECT_FALSE(r.has_value());
            assert_zero_partial_mutation();
            write_text(seq_path, valid_seq_text);
        }
        {
            scene::SaveGameData bad_seq_time = valid_tick15_save;
            bad_seq_time.meta.active_sequence->time_sec = 999.0f; // > 4.0s duration!
            auto r = rt.apply_save_data(bad_seq_time);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ValidationError);
            assert_zero_partial_mutation();
        }

        // --- Fault 6: .bak fallback transactional guarantees (double-corrupt preserves live world; valid .bak recovers!) ---
        {
            const fs::path bak_path = scene::save_backup_path(slot_path);
            STRATUM_EXPECT_TRUE(fs::exists(bak_path));

            // Save valid .bak bytes so we can restore them after double-corrupt test
            std::vector<uint8_t> valid_bak_bytes;
            {
                std::ifstream ifs(bak_path, std::ios::binary);
                valid_bak_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            }

            // 6a. Semantic-bad primary (valid checksum, failing native script #3/5!) + semantic-bad .bak (bad .stseq)
            scene::SaveGameData bad_primary = valid_tick15_save;
            for (auto& se : bad_primary.entities) {
                if (se.name == "Actor3" && se.script) {
                    NativeWire bw{0xDEADBEEFu, 1u, 1.0f};
                    se.script->native_state.resize(sizeof(NativeWire));
                    std::memcpy(se.script->native_state.data(), &bw, sizeof(NativeWire));
                }
            }
            scene::SaveGameData bad_bak = valid_tick15_save;
            bad_bak.meta.active_sequence->sequence_uri = "../sequences/missing_bak_seq.stseq";
            STRATUM_EXPECT_TRUE(scene::write_save_file(bak_path, bad_bak, scene::SaveFormat::Binary, false).has_value());
            STRATUM_EXPECT_TRUE(scene::write_save_file(slot_path, bad_primary, scene::SaveFormat::Binary, false).has_value());

            scene::SaveCustomBag untouched_bag{};
            untouched_bag.set_int("sentinel", 42);
            auto both_bad = rt.load_from_slot_with_fallback(slot_path, &untouched_bag);
            STRATUM_EXPECT_FALSE(both_bad.has_value());
            STRATUM_EXPECT_EQ(untouched_bag.get_int("sentinel"), std::optional<int64_t>(42));
            assert_zero_partial_mutation();

            // 6b. Restore valid tick-10 .bak while primary still fails mid-entity-loop -> MUST recover tick-10 cleanly!
            {
                std::ofstream ofs(bak_path, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(valid_bak_bytes.data()),
                          static_cast<std::streamsize>(valid_bak_bytes.size()));
            }
            scene::SaveCustomBag recovered_bag{};
            auto fb_ok = rt.load_from_slot_with_fallback(slot_path, &recovered_bag);
            STRATUM_EXPECT_TRUE(fb_ok.has_value());
            if (fb_ok) {
                STRATUM_EXPECT_TRUE(fb_ok->used_backup);
                STRATUM_EXPECT_EQ(recovered_bag.get_int("stage"), std::optional<int64_t>(10));
                STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 10ULL);
                STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), tick10_hash);
            }
        }

        // --- Fault 7: Cross-scene valid SceneB with bad sequence rejected cleanly with 0 mutation ---
        {
            const uint64_t hash_before_cross = compute_simulation_state_hash(rt.world(), rt.physics());
            scene::SaveGameData cross_bad = valid_tick15_save;
            cross_bad.meta.scene_uri = scene_b_path.generic_string();
            cross_bad.meta.active_sequence->sequence_uri = "../sequences/missing_cross.stseq";
            auto r = rt.apply_save_data(cross_bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("Rank3SceneA"));
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), hash_before_cross);
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_transactional_audit_regressions_all_6_defects) {
    TempDir tmp("stratum_rank3_audit_fixes");
    const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path().parent_path();
    const fs::path guardian_glb = repo_root / "samples" / "stratum_demo" / "assets" / "guardian.glb";
    const fs::path guardian_stanim = repo_root / "samples" / "stratum_demo" / "animations" / "guardian.stanim";
    STRATUM_EXPECT_TRUE(fs::exists(guardian_glb));
    STRATUM_EXPECT_TRUE(fs::exists(guardian_stanim));

    const fs::path scenes_dir = tmp.path / "scenes";
    const fs::path cells_dir = tmp.path / "cells";
    const fs::path seq_dir = tmp.path / "sequences";
    fs::create_directories(scenes_dir);
    fs::create_directories(cells_dir);
    fs::create_directories(seq_dir);

    struct AuditNativeInst {
        uint64_t entity = 0u;
        uint32_t counter = 0u;
        float energy = 1.0f;
    };
    struct AuditNativeWire {
        uint32_t magic = 0xA0D17001u;
        uint32_t counter = 0u;
        float energy = 1.0f;
    };

    static StratumScriptModuleDesc kAuditNativeMod{};
    kAuditNativeMod.abi_version = STRATUM_SCRIPT_ABI_VERSION;
    kAuditNativeMod.module_name = "rank3_audit_native_mod";
    kAuditNativeMod.create_instance = [](const StratumScriptHostApi*, void*, uint64_t entity_id) -> void* {
        auto* inst = new AuditNativeInst{};
        inst->entity = entity_id;
        return inst;
    };
    kAuditNativeMod.destroy_instance = [](void* ptr) {
        delete static_cast<AuditNativeInst*>(ptr);
    };
    kAuditNativeMod.on_update = [](void* ptr, float dt) {
        auto* inst = static_cast<AuditNativeInst*>(ptr);
        ++inst->counter;
        inst->energy += dt * 3.0f;
    };
    kAuditNativeMod.serialize_state = [](void* ptr, void* out_buf, size_t cap) -> size_t {
        if (!ptr) return 0u;
        if (!out_buf || cap < sizeof(AuditNativeWire)) return sizeof(AuditNativeWire);
        const auto* inst = static_cast<const AuditNativeInst*>(ptr);
        AuditNativeWire w{};
        w.magic = 0xA0D17001u;
        w.counter = inst->counter;
        w.energy = inst->energy;
        std::memcpy(out_buf, &w, sizeof(w));
        return sizeof(w);
    };
    kAuditNativeMod.deserialize_state = [](void* ptr, const void* data, size_t size) -> bool {
        if (!ptr || !data || size != sizeof(AuditNativeWire)) return false;
        AuditNativeWire w{};
        std::memcpy(&w, data, sizeof(w));
        if (w.magic != 0xA0D17001u) return false;
        auto* inst = static_cast<AuditNativeInst*>(ptr);
        inst->counter = w.counter;
        inst->energy = w.energy;
        return true;
    };

    const fs::path cell0_path = cells_dir / "cell_0_0.stscene";
    const fs::path cell1_path = cells_dir / "cell_1_0.stscene";
    write_text(cell0_path, R"stscene(
scene "AuditCell00" {
  version: 2
  entity "Crate00" {
    pos: [8, 1, 16]
    mesh: "proc://cube"
    material: { albedo: [1.0, 0.5, 0.25, 1.0], roughness: 0.4, metallic: 0.1 }
  }
}
)stscene");
    write_text(cell1_path, R"stscene(
scene "AuditCell10" {
  version: 2
  entity "Crate10" {
    pos: [44, 1, 16]
    mesh: "proc://cube"
    material: { albedo: [0.3, 0.6, 0.9, 1.0], roughness: 0.5, metallic: 0.2 }
  }
}
)stscene");

    // Camera-rail sequence that overrides MainCam from (0,4,12) FOV 60 to (5,6,8.5) FOV 72
    const fs::path rail_seq_path = seq_dir / "cam_rail.stseq";
    write_text(rail_seq_path, R"stseq(
sequence "AuditCamRail" {
  version: 1
  duration: 4.0
  loop: false

  camera_rail {
    key { time: 0.0, pos: [5.0, 6.0, 8.5], look_at: [0.0, 1.0, 0.0], fov: 72.0 }
    key { time: 4.0, pos: [5.0, 6.0, 8.5], look_at: [0.0, 1.0, 0.0], fov: 72.0 }
  }
}
)stseq");

    const std::string glb_uri = guardian_glb.generic_string();
    const std::string stanim_uri = guardian_stanim.generic_string();

    const fs::path scene_a_path = scenes_dir / "audit_scene_a.stscene";
    write_text(scene_a_path,
        "scene \"AuditSceneA\" {\n"
        "  version: 2\n"
        "  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.12] }\n"
        "  camera \"MainCam\" { pos: [0, 4, 12], look_at: [0, 1, 0], fov: 60 }\n"
        "  light \"Sun\" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 2.5 }\n"
        "  entity \"Guard0\" {\n"
        "    pos: [-2, 0, 0]\n"
        "    mesh: \"proc://cube\"\n"
        "    skeleton: { uri: \"" + glb_uri + "\", anim_graph: \"" + stanim_uri + "\" }\n"
        "  }\n"
        "  entity \"GuardLayered\" {\n"
        "    pos: [-4, 0, 0]\n"
        "    mesh: \"proc://cube\"\n"
        "    skeleton: { uri: \"" + glb_uri + "\" }\n"
        "  }\n"
        "  entity \"Actor0\" {\n"
        "    pos: [0, 2, 0]\n"
        "    mesh: \"proc://sphere\"\n"
        "    material: { albedo: [0.9, 0.4, 0.2, 1.0], roughness: 0.4, metallic: 0.1 }\n"
        "    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }\n"
        "    audio: { uri: \"audio://sine/440\", volume: 0.5, looping: true, spatial: false, playing: true, streamed: false }\n"
        "  }\n"
        "  entity \"Actor1\" {\n"
        "    pos: [2, 2, 0]\n"
        "    mesh: \"proc://sphere\"\n"
        "    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }\n"
        "  }\n"
        "}\n");

    const fs::path scene_b_path = scenes_dir / "audit_scene_b.stscene";
    write_text(scene_b_path,
        "scene \"AuditSceneB\" {\n"
        "  version: 2\n"
        "  camera \"MainCam\" { pos: [0, 4, 12], look_at: [0, 1, 0], fov: 60 }\n"
        "  entity \"GuardB\" {\n"
        "    pos: [0, 0, 0]\n"
        "    mesh: \"proc://cube\"\n"
        "    skeleton: { uri: \"" + glb_uri + "\", anim_graph: \"" + stanim_uri + "\" }\n"
        "  }\n"
        "  entity \"ActorB\" {\n"
        "    pos: [3, 2, 0]\n"
        "    mesh: \"proc://sphere\"\n"
        "  }\n"
        "}\n");

    // Capture a valid SceneB save first so we can inject targeted SceneB faults!
    scene::SaveGameData base_scene_b_save{};
    uint64_t scene_b_mod_sid = 0u;
    {
        EngineRuntime rt_b;
        RuntimeConfig cfg_b{};
        cfg_b.headless = true;
        cfg_b.enable_renderer = false;
        cfg_b.enable_animation = true;
        cfg_b.enable_scripts = true;
        cfg_b.enable_ui = false;
        cfg_b.scene_path = scene_b_path;
        STRATUM_EXPECT_TRUE(rt_b.init(cfg_b).has_value());
        auto mres = rt_b.ensure_scripts().register_module("rank3_scene_b_fail_mod", &kAuditNativeMod);
        STRATUM_EXPECT_TRUE(mres.has_value());
        scene_b_mod_sid = *mres;
        const ecs::Entity actor_b = rt_b.entity_map().entities.at("ActorB");
        STRATUM_EXPECT_TRUE(rt_b.scripts()->bind_entity(rt_b.world(), actor_b, scene_b_mod_sid).has_value());
        STRATUM_EXPECT_TRUE(rt_b.step_frame(1.0f / 60.0f).has_value());
        auto cap_b = rt_b.capture_save_data({});
        STRATUM_EXPECT_TRUE(cap_b.has_value());
        base_scene_b_save = *cap_b;
        rt_b.shutdown();
    }

    {
        EngineRuntime rt;
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_animation = true;
        cfg.enable_audio = true;
        cfg.enable_scripts = true;
        cfg.enable_particles = true;
        cfg.enable_ui = false;
        cfg.input_buffer_window_sec = 0.5f;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        cfg.scene_path = scene_a_path;
        STRATUM_EXPECT_TRUE(rt.init(cfg).has_value());

        const ecs::Entity guard0 = rt.entity_map().entities.at("Guard0");
        const ecs::Entity guard_layered = rt.entity_map().entities.at("GuardLayered");
        const ecs::Entity actor0 = rt.entity_map().entities.at("Actor0");
        const ecs::Entity actor1 = rt.entity_map().entities.at("Actor1");
        const ecs::Entity main_cam = rt.entity_map().cameras.at("MainCam");

        // Setup Defect #2: Guard0 has AnimGraph; GuardLayered has 2 explicit AnimLayers
        STRATUM_EXPECT_TRUE(rt.animation() != nullptr);
        STRATUM_EXPECT_TRUE(rt.animation()->get_anim_graph(guard0) != nullptr);
        animation::AnimLayer lyr0{};
        lyr0.clip_index = 0u;
        lyr0.weight = 1.0f;
        lyr0.playing = true;
        lyr0.looping = true;
        animation::AnimLayer lyr1{};
        lyr1.clip_index = 0u;
        lyr1.weight = 0.5f;
        lyr1.playing = true;
        lyr1.looping = true;
        (void)rt.animation()->add_layer(guard_layered, lyr0);
        (void)rt.animation()->add_layer(guard_layered, lyr1);
        STRATUM_EXPECT_EQ(rt.animation()->layer_count(guard_layered), 2u);

        // Setup programmatic in-memory native script module on Actor0 & Actor1
        auto mod_a_res = rt.ensure_scripts().register_module("rank3_audit_native_mod", &kAuditNativeMod);
        STRATUM_EXPECT_TRUE(mod_a_res.has_value());
        const uint64_t mod_a_sid = *mod_a_res;
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), actor0, mod_a_sid).has_value());
        STRATUM_EXPECT_TRUE(rt.scripts()->bind_entity(rt.world(), actor1, mod_a_sid).has_value());

        // Setup Defect #4: WorldStreamer with cell (0,0) loaded & dynamic volume "DynVolA"
        scene::WorldPartitionManifest man{};
        man.name = "AuditPart";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 80.0f;
        scene::WorldCellDesc c0{};
        c0.coord = scene::GridCoord{0, 0};
        c0.scene_path = "cells/cell_0_0.stscene";
        c0.world_bounds = AABB{Vec3(0.0f, 0.0f, 0.0f), Vec3(32.0f, 10.0f, 32.0f)};
        man.cells.push_back(c0);
        scene::WorldCellDesc c1{};
        c1.coord = scene::GridCoord{1, 0};
        c1.scene_path = "cells/cell_1_0.stscene";
        c1.world_bounds = AABB{Vec3(32.0f, 0.0f, 0.0f), Vec3(64.0f, 10.0f, 32.0f)};
        man.cells.push_back(c1);
        WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        STRATUM_EXPECT_TRUE(rt.attach_world_partition(man, tmp.path, scfg).has_value());
        STRATUM_EXPECT_TRUE(rt.world_streamer()->update(Vec3(4.0f, 1.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(scene::GridCoord{0, 0}), CellStreamState::Loaded);
        scene::StreamingVolume dyn_vol{};
        dyn_vol.name = "DynVolA";
        dyn_vol.bounds = AABB{Vec3(0.0f, -5.0f, 0.0f), Vec3(10.0f, 10.0f, 10.0f)};
        dyn_vol.always_loaded = false;
        dyn_vol.enabled = true;
        rt.world_streamer()->add_volume(dyn_vol);

        // Runtime-edit Crate00 MaterialComponent base_color.x = 0.123f (Defect #4)
        const ecs::Entity crate00_orig = rt.entity_map().entities.at("Crate00");
        STRATUM_EXPECT_TRUE(rt.world().is_alive(crate00_orig));
        rt.world().get<ecs::MaterialComponent>(crate00_orig)->base_color.x = 0.123f;

        // Runtime-edit Actor0 MaterialComponent base_color.x = 0.20f (Defect #3)
        rt.world().get<ecs::MaterialComponent>(actor0)->base_color.x = 0.20f;

        // Start camera-rail sequence (Defect #1) -> overrides MainCam to (5,6,8.5) FOV 72!
        STRATUM_EXPECT_TRUE(rt.load_sequence(rail_seq_path, "../sequences/cam_rail.stseq").has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());

        // Step 6 frames so audio starts playing, animations advance, native scripts tick!
        for (int i = 0; i < 6; ++i) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }

        // Verify live audio voice is playing on Actor0 (Defect #5)
        const auto* au0_pre = rt.world().get<ecs::AudioSourceComponent>(actor0);
        STRATUM_EXPECT_TRUE(au0_pre != nullptr);
        const audio::VoiceHandle pre_voice = au0_pre->voice_handle;
        STRATUM_EXPECT_NE(pre_voice, audio::kInvalidVoice);
        STRATUM_EXPECT_TRUE(rt.audio()->is_voice_active(pre_voice));

        // Verify camera-rail pose is active on MainCam (Defect #1)
        const auto* cam_tf_pre = rt.world().get<ecs::TransformComponent>(main_cam);
        const auto* cam_comp_pre = rt.world().get<ecs::CameraComponent>(main_cam);
        STRATUM_EXPECT_NEAR(cam_tf_pre->position.x, 5.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(cam_tf_pre->position.y, 6.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(cam_tf_pre->position.z, 8.5f, 1e-4f);
        STRATUM_EXPECT_NEAR(cam_comp_pre->fov_y_deg, 72.0f, 1e-4f);

        // Capture a clean same-scene baseline save to mutate for Phase 4 fault injection
        auto clean_save_res = rt.capture_save_data({});
        STRATUM_EXPECT_TRUE(clean_save_res.has_value());
        const scene::SaveGameData clean_save = *clean_save_res;

        // Buffer a Jump press in input_buffer_ & apply pending frame force on Actor0 (Defects #3c, #6)
        rt.input().inject_action(platform::ActionId::Jump, true);
        rt.input_buffer().latch_frame(rt.input(), 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(rt.input_buffer().has_buffered_press(platform::ActionId::Jump));

        const physics::BodyHandle actor0_body = rt.world().get<ecs::RigidBodyDescComponent>(actor0)->body_handle;
        rt.physics().apply_force(actor0_body, Vec3(120.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_NEAR(rt.physics().capture_body_forces(actor0_body).frame_force.x, 120.0f, 1e-5f);

        // Snapshot exact pre-fault state across ALL subsystems!
        const uint64_t pre_sim_hash = compute_simulation_state_hash(rt.world(), rt.physics());
        const uint64_t pre_seq_hash = rt.sequence_player().compute_state_hash();
        const std::vector<Mat4> pre_guard0_skin(
            rt.animation()->entity_skin_matrices(guard0).begin(),
            rt.animation()->entity_skin_matrices(guard0).end());
        const std::vector<Mat4> pre_layered_skin(
            rt.animation()->entity_skin_matrices(guard_layered).begin(),
            rt.animation()->entity_skin_matrices(guard_layered).end());
        STRATUM_EXPECT_FALSE(pre_guard0_skin.empty());
        STRATUM_EXPECT_FALSE(pre_layered_skin.empty());

        auto corrupt_actor1_native = [](scene::SaveGameData& s) {
            bool found = false;
            for (auto& se : s.entities) {
                if (se.name == "Actor1" && se.script) {
                    AuditNativeWire bad_w{};
                    bad_w.magic = 0xBAD00000u;
                    se.script->native_state.resize(sizeof(bad_w));
                    std::memcpy(se.script->native_state.data(), &bad_w, sizeof(bad_w));
                    found = true;
                }
            }
            STRATUM_EXPECT_TRUE(found);
        };

        auto read_actor0_counter = [&]() -> uint32_t {
            const ecs::Entity a0 = rt.entity_map().entities.at("Actor0");
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            auto cr = rt.scripts()->capture_entity_script_state(rt.world(), a0, snap);
            STRATUM_EXPECT_TRUE(cr.has_value() && *cr);
            AuditNativeWire w{};
            if (snap.native_state.size() == sizeof(w)) {
                std::memcpy(&w, snap.native_state.data(), sizeof(w));
            }
            return w.counter;
        };
        const uint32_t pre_actor0_counter = read_actor0_counter();
        STRATUM_EXPECT_EQ(pre_actor0_counter, 6u);

        // --- Regression 1 + 2 + 5 + 6: Same-scene Phase 4 failure (omits skinned_mesh on Guard0/GuardLayered
        //     AND omits audio_source on Actor0, then fails Actor1 native deserialize_state!) ---
        {
            scene::SaveGameData bad = clean_save;
            for (auto& se : bad.entities) {
                if (se.name == "Guard0" || se.name == "GuardLayered") {
                    se.skinned_mesh.reset();
                }
                if (se.name == "Actor0") {
                    se.audio_source.reset();
                }
            }
            corrupt_actor1_native(bad);

            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());

            // Defect #1: MainCam rail pose & FOV + sim_hash + SequencePlayer hash bit-exact!
            const auto* cam_tf = rt.world().get<ecs::TransformComponent>(main_cam);
            const auto* cam_c = rt.world().get<ecs::CameraComponent>(main_cam);
            STRATUM_EXPECT_NEAR(cam_tf->position.x, 5.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(cam_tf->position.y, 6.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(cam_tf->position.z, 8.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(cam_c->fov_y_deg, 72.0f, 1e-4f);
            STRATUM_EXPECT_TRUE(rt.sequence_player().camera_overridden());
            STRATUM_EXPECT_EQ(rt.sequence_player().compute_state_hash(), pre_seq_hash);
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);

            // Defect #2: Guard0 AnimGraph & GuardLayered 2 AnimLayers + skin matrices 100% preserved!
            STRATUM_EXPECT_TRUE(rt.world().has<ecs::SkinnedMeshComponent>(guard0));
            STRATUM_EXPECT_TRUE(rt.animation()->get_anim_graph(guard0) != nullptr);
            STRATUM_EXPECT_EQ(rt.animation()->layer_count(guard_layered), 2u);
            const auto post_g0_skin = rt.animation()->entity_skin_matrices(guard0);
            const auto post_gl_skin = rt.animation()->entity_skin_matrices(guard_layered);
            STRATUM_EXPECT_EQ(post_g0_skin.size(), pre_guard0_skin.size());
            STRATUM_EXPECT_EQ(post_gl_skin.size(), pre_layered_skin.size());
            for (size_t i = 0u; i < pre_guard0_skin.size(); ++i) {
                STRATUM_EXPECT_EQ(std::memcmp(&post_g0_skin[i], &pre_guard0_skin[i], sizeof(Mat4)), 0);
            }
            for (size_t i = 0u; i < pre_layered_skin.size(); ++i) {
                STRATUM_EXPECT_EQ(std::memcmp(&post_gl_skin[i], &pre_layered_skin[i], sizeof(Mat4)), 0);
            }

            // Defect #5: Live playing audio voice on Actor0 NOT stopped!
            const auto* au0_post = rt.world().get<ecs::AudioSourceComponent>(actor0);
            STRATUM_EXPECT_TRUE(au0_post != nullptr);
            STRATUM_EXPECT_EQ(au0_post->voice_handle, pre_voice);
            STRATUM_EXPECT_TRUE(au0_post->playing);
            STRATUM_EXPECT_TRUE(rt.audio()->is_voice_active(pre_voice));

            // Defect #6: Pending frame force on Actor0 preserved!
            const physics::BodyHandle post_body = rt.world().get<ecs::RigidBodyDescComponent>(actor0)->body_handle;
            STRATUM_EXPECT_NEAR(rt.physics().capture_body_forces(post_body).frame_force.x, 120.0f, 1e-5f);
        }

        // Also verify Defect #5 when failing save KEEPS audio_source on Actor0 before Actor1 fails
        {
            scene::SaveGameData bad = clean_save;
            corrupt_actor1_native(bad);
            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            const auto* au0_post = rt.world().get<ecs::AudioSourceComponent>(actor0);
            STRATUM_EXPECT_EQ(au0_post->voice_handle, pre_voice);
            STRATUM_EXPECT_TRUE(rt.audio()->is_voice_active(pre_voice));
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);
        }

        // --- Regression 4: Phase 2 WorldStreamer cell swap (0,0)->(1,0) + Phase 4 failure preserves
        //     Crate00 runtime MaterialComponent (base_color.x == 0.123f) & dynamic volume "DynVolA" ---
        {
            scene::SaveGameData bad = clean_save;
            bad.meta.has_streaming_source = true;
            bad.meta.streaming_source_pos = Float3{44.0f, 1.0f, 16.0f};
            bad.meta.loaded_stream_cells = {scene::GridCoord{1, 0}};
            corrupt_actor1_native(bad);

            auto r = rt.apply_save_data(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(rt.world_streamer()->cell_state(scene::GridCoord{0, 0}), CellStreamState::Loaded);
            STRATUM_EXPECT_NE(rt.world_streamer()->cell_state(scene::GridCoord{1, 0}), CellStreamState::Loaded);
            const ecs::Entity crate00_post = rt.entity_map().entities.at("Crate00");
            STRATUM_EXPECT_TRUE(rt.world().is_alive(crate00_post));
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::MaterialComponent>(crate00_post)->base_color.x, 0.123f, 1e-5f);
            STRATUM_EXPECT_EQ(rt.world_streamer()->dynamic_volumes().size(), 1u);
            STRATUM_EXPECT_EQ(rt.world_streamer()->dynamic_volumes().front().name, std::string("DynVolA"));
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);
        }

        // --- Regression 3a: Cross-scene Stage 1 pre-validation rejects out-of-range AnimGraph layer/param
        //     index on SceneB with ZERO live mutation (never triggers ReplaceWorld!) ---
        {
            scene::SaveGameData bad_ag_layer = base_scene_b_save;
            for (auto& se : bad_ag_layer.entities) {
                if (se.name == "GuardB" && se.skinned_mesh) {
                    scene::SaveAnimLayerState bad_lyr{};
                    bad_lyr.layer_index = 0x41471000u + 99u;
                    se.skinned_mesh->layers.push_back(bad_lyr);
                }
            }
            auto r1 = rt.apply_save_data(bad_ag_layer);
            STRATUM_EXPECT_FALSE(r1.has_value());
            STRATUM_EXPECT_EQ(r1.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("AuditSceneA"));
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);
            STRATUM_EXPECT_EQ(rt.world().get<ecs::AudioSourceComponent>(actor0)->voice_handle, pre_voice);

            scene::SaveGameData bad_ag_param = base_scene_b_save;
            for (auto& se : bad_ag_param.entities) {
                if (se.name == "GuardB" && se.skinned_mesh) {
                    scene::SaveAnimLayerState bad_prm{};
                    bad_prm.layer_index = 0x41472000u + 99u;
                    se.skinned_mesh->layers.push_back(bad_prm);
                }
            }
            auto r2 = rt.apply_save_data(bad_ag_param);
            STRATUM_EXPECT_FALSE(r2.has_value());
            STRATUM_EXPECT_EQ(r2.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_sim_hash);
        }

        // --- Regression 3b: REAL Cross-Scene (`world_replaced == true`) Phase 4 failure on SceneB! ---
        // Stop rail sequence first and set custom MainCam pos (9,8,7) FOV 77 to match exact audit repro
        rt.stop_sequence();
        {
            auto* ctf = rt.world().get<ecs::TransformComponent>(main_cam);
            auto* cc = rt.world().get<ecs::CameraComponent>(main_cam);
            STRATUM_EXPECT_NEAR(ctf->position.x, 0.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(cc->fov_y_deg, 60.0f, 1e-4f);
            ctf->position = Float3{9.0f, 8.0f, 7.0f};
            ctf->dirty = true;
            cc->fov_y_deg = 77.0f;
            ecs::propagate_transforms(rt.world());
        }
        const uint64_t pre_cross_hash = compute_simulation_state_hash(rt.world(), rt.physics());

        uint32_t scene_b_loaded_count = 0u;
        RuntimeHooks cross_hooks{};
        cross_hooks.on_scene_loaded = [&](EngineRuntime& self) {
            if (self.scene_doc().name == "AuditSceneB") {
                ++scene_b_loaded_count;
                // Register SceneB's native module so Phase 4 calls its deserialize_state (which fails on bad magic!)
                (void)self.ensure_scripts().register_module("rank3_scene_b_fail_mod", &kAuditNativeMod);
            }
        };
        rt.set_hooks(cross_hooks);

        {
            scene::SaveGameData bad_scene_b_p4 = base_scene_b_save;
            for (auto& se : bad_scene_b_p4.entities) {
                if (se.name == "ActorB" && se.script) {
                    AuditNativeWire bad_w{};
                    bad_w.magic = 0xDEAD0001u;
                    se.script->native_state.resize(sizeof(bad_w));
                    std::memcpy(se.script->native_state.data(), &bad_w, sizeof(bad_w));
                }
            }
            auto r = rt.apply_save_data(bad_scene_b_p4);
            STRATUM_EXPECT_FALSE(r.has_value());
            STRATUM_EXPECT_EQ(scene_b_loaded_count, 1u); // Proves ReplaceWorld REALLY ran!

            // Assert COMPLETE SceneA restoration across world_replaced == true rollback!
            STRATUM_EXPECT_EQ(rt.scene_doc().name, std::string("AuditSceneA"));
            STRATUM_EXPECT_EQ(compute_simulation_state_hash(rt.world(), rt.physics()), pre_cross_hash);

            const ecs::Entity cam_after = rt.entity_map().cameras.at("MainCam");
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(cam_after)->position.x, 9.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(cam_after)->position.y, 8.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::TransformComponent>(cam_after)->position.z, 7.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::CameraComponent>(cam_after)->fov_y_deg, 77.0f, 1e-4f);

            const ecs::Entity a0_after = rt.entity_map().entities.at("Actor0");
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::MaterialComponent>(a0_after)->base_color.x, 0.20f, 1e-5f);

            // Programmatic in-memory script module & valid instance handle + native state preserved!
            STRATUM_EXPECT_TRUE(rt.scripts() != nullptr);
            STRATUM_EXPECT_TRUE(rt.scripts()->get_module_host(mod_a_sid) != nullptr);
            const auto* sc0_after = rt.world().get<ecs::ScriptComponent>(a0_after);
            STRATUM_EXPECT_TRUE(sc0_after != nullptr);
            STRATUM_EXPECT_NE(sc0_after->instance_handle, UINT32_MAX);
            STRATUM_EXPECT_EQ(read_actor0_counter(), pre_actor0_counter);

            // Guard0 AnimGraph & GuardLayered 2 layers preserved across ReplaceWorld rollback!
            const ecs::Entity g0_after = rt.entity_map().entities.at("Guard0");
            const ecs::Entity gl_after = rt.entity_map().entities.at("GuardLayered");
            STRATUM_EXPECT_TRUE(rt.animation()->get_anim_graph(g0_after) != nullptr);
            STRATUM_EXPECT_EQ(rt.animation()->layer_count(gl_after), 2u);

            // Streamed Crate00 material & dynamic volume + input_buffer_ preserved!
            const ecs::Entity crate_after = rt.entity_map().entities.at("Crate00");
            STRATUM_EXPECT_NEAR(rt.world().get<ecs::MaterialComponent>(crate_after)->base_color.x, 0.123f, 1e-5f);
            STRATUM_EXPECT_EQ(rt.world_streamer()->dynamic_volumes().size(), 1u);
            STRATUM_EXPECT_EQ(rt.world_streamer()->dynamic_volumes().front().name, std::string("DynVolA"));
            STRATUM_EXPECT_TRUE(rt.input_buffer().has_buffered_press(platform::ActionId::Jump));
        }

        // --- Regression 6b: Missing base entity recreation rollback leaves ZERO dead entries in EntityMap bindings ---
        {
            rt.set_hooks({});
            const ecs::Entity g0_del = rt.entity_map().entities.at("Guard0");
            const auto* g0_pid_comp = rt.world().get<ecs::PersistentIdComponent>(g0_del);
            const scene::EntityId g0_pid{g0_pid_comp->hi, g0_pid_comp->lo};
            rt.animation()->unbind_entity(g0_del);
            rt.world().destroy_entity(g0_del);
            rt.entity_map().by_id.erase(g0_pid);
            rt.entity_map().entities.erase("Guard0");
            std::erase_if(rt.entity_map().skeleton_bindings,
                          [g0_del](const scene::SceneResourceBinding& b) noexcept { return b.entity == g0_del; });
            std::erase_if(rt.entity_map().anim_graph_bindings,
                          [g0_del](const scene::SceneResourceBinding& b) noexcept { return b.entity == g0_del; });

            const size_t sk_before = rt.entity_map().skeleton_bindings.size();
            const size_t ag_before = rt.entity_map().anim_graph_bindings.size();

            // clean_save still contains Guard0 -> Phase 1 recreates Guard0 -> Phase 4 fails on Actor1!
            scene::SaveGameData bad_recreate = clean_save;
            corrupt_actor1_native(bad_recreate);
            auto r = rt.apply_save_data(bad_recreate);
            STRATUM_EXPECT_FALSE(r.has_value());

            STRATUM_EXPECT_EQ(rt.entity_map().skeleton_bindings.size(), sk_before);
            STRATUM_EXPECT_EQ(rt.entity_map().anim_graph_bindings.size(), ag_before);
            for (const auto& b : rt.entity_map().skeleton_bindings) {
                STRATUM_EXPECT_TRUE(rt.world().is_alive(b.entity));
            }
            for (const auto& b : rt.entity_map().anim_graph_bindings) {
                STRATUM_EXPECT_TRUE(rt.world().is_alive(b.entity));
            }
        }

        rt.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_engine_runtime_strict_replay_enforcement_and_subsystem_divergence) {
    TempDir tmp("rt_rank5_strict_replay");
    const fs::path scene_path = tmp.path / "rank5_scene.stscene";
    const fs::path script_path = tmp.path / "counter.stscript";
    const fs::path bt_path = tmp.path / "guard.stbt";
    const fs::path seq_path = tmp.path / "intro.stseq";
    const fs::path replay_path = tmp.path / "rank5_full.streplay";

    write_text(script_path, R"(
var energy = 1.0
on_update {
  energy = energy + dt * 2.0
}
)");

    write_text(bt_path, R"stbt(
behavior_tree "Rank5Guard" {
  version: 1
  root: 1
  node 1 "WaitNode" {
    kind: Wait
    duration: 5.0
  }
}
)stbt");

    write_text(seq_path, R"stseq(
sequence "Rank5Intro" {
  version: 1
  duration: 2.0
  loop: false
  transform_track "Actor" {
    key { time: 0.0, pos: [0, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1], visible: true }
    key { time: 2.0, pos: [2, 2, 0], rot: [0, 0, 0], scale: [1, 1, 1], visible: true }
  }
}
)stseq");

    write_text(scene_path, R"stscene(
scene "Rank5StrictScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.12] }
  camera "MainCam" { pos: [0, 3, 10], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [10, 0.5, 10] }
  }
  entity "Actor" {
    pos: [0, 2.0, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.5 }
    script: { uri: "counter.stscript", kind: "vm", enabled: true }
    ai_agent: { behavior_tree: "guard.stbt" }
    particle_emitter: { seed: 101, max_particles: 32, spawn_rate: 60, lifetime_min: 1.0, lifetime_max: 1.0 }
  }
}
)stscene");

    constexpr uint64_t kSeed = 0x55AA1234ULL;
    constexpr uint32_t kTotalTicks = 30u;

    auto init_session = [&](EngineRuntime& rt, RuntimeHooks hooks = {}) {
        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_scripts = true;
        cfg.enable_ai = true;
        cfg.enable_particles = true;
        cfg.enable_ui = false;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        rt.set_rng_seed(kSeed);
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path).has_value());
        STRATUM_EXPECT_TRUE(rt.play_sequence(true).has_value());
    };

    // 1. Record 30-tick replay at 60 FPS with ALL subsystems active (Physics + Script + AI + Particles + Sequence)
    uint64_t recorded_hash = 0ULL;
    {
        EngineRuntime rt;
        init_session(rt);
        ReplayRecorder rec;
        STRATUM_EXPECT_TRUE(rt.start_replay_recording(&rec, 1u).has_value());
        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        rec.finish();
        recorded_hash = rt.compute_simulation_state_hash();
        STRATUM_EXPECT_EQ(rec.data().checkpoints.size(), kTotalTicks);
        STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());
        rt.shutdown();
    }

    // 2. Complete replay at 30 FPS and 120 FPS MUST PASS verify_active_replay_complete()!
    for (uint32_t fps : {30u, 120u}) {
        EngineRuntime rt;
        init_session(rt);
        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());

        const uint32_t frames = (fps * kTotalTicks) / 60u;
        for (uint32_t f = 0; f < frames; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / static_cast<float>(fps)).has_value());
        }
        STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(rt.verify_active_replay_complete().has_value());
        STRATUM_EXPECT_TRUE(player.verify_result().verified);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
        STRATUM_EXPECT_TRUE(player.verify_result().completed_all_ticks);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), recorded_hash);
        rt.shutdown();
    }

    // 3. Truncated playback (15/30 ticks) -> verify_active_replay_complete() MUST FAIL!
    {
        EngineRuntime rt;
        init_session(rt);
        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());
        for (uint32_t f = 0; f < 15u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        auto vst = rt.verify_active_replay_complete();
        STRATUM_EXPECT_FALSE(vst.has_value());
        STRATUM_EXPECT_EQ(vst.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_FALSE(player.verify_result().verified);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, 15u);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 15u);
        STRATUM_EXPECT_EQ(player.verify_result().first_missing_tick, 16ULL);
        rt.shutdown();
    }

    // 4. Tampered scene_hash, fixed_dt, seed -> start_replay_playback() MUST FAIL with ValidationError!
    {
        auto loaded = load_replay(replay_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());

        for (int kind = 0; kind < 3; ++kind) {
            ReplayData bad = *loaded;
            if (kind == 0) bad.header.scene_hash ^= 0x1ULL;
            else if (kind == 1) bad.header.fixed_dt = 1.0 / 30.0;
            else bad.header.seed ^= 0x1ULL;

            EngineRuntime rt;
            init_session(rt);
            ReplayPlayer player;
            player.set_replay(std::move(bad));
            auto st = rt.start_replay_playback(&player);
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
            rt.shutdown();
        }
    }

    // 5. step_frame() MUST IMMEDIATELY return ErrorCode::ValidationError (NEVER ignore!) on
    //    single-bit divergence injected at tick 10 across Transform, Physics, Script, Particle, AI, or Sequence!
    enum class FaultSubsystem { Transform, PhysicsVel, ScriptVar, Particles, AiBlackboard, SequenceTime };
    for (FaultSubsystem fault : {
             FaultSubsystem::Transform,
             FaultSubsystem::PhysicsVel,
             FaultSubsystem::ScriptVar,
             FaultSubsystem::Particles,
             FaultSubsystem::AiBlackboard,
             FaultSubsystem::SequenceTime}) {
        EngineRuntime rt;
        RuntimeHooks hooks{};
        hooks.on_post_physics = [fault](EngineRuntime& r, float) {
            if (r.clock().fixed_tick() != 10ULL) {
                return;
            }
            const ecs::Entity actor = r.entity_map().entities.at("Actor");
            switch (fault) {
                case FaultSubsystem::Transform: {
                    auto* tf = r.world().get<ecs::TransformComponent>(actor);
                    tf->position.x = std::nextafter(tf->position.x, 100.0f);
                    break;
                }
                case FaultSubsystem::PhysicsVel: {
                    const uint32_t bh = r.world().get<ecs::RigidBodyDescComponent>(actor)->body_handle;
                    const Vec3 v = r.physics().body_linear_velocity(bh);
                    r.physics().set_linear_velocity(bh, Vec3(std::nextafter(v.x, 100.0f), v.y, v.z));
                    break;
                }
                case FaultSubsystem::ScriptVar: {
                    if (auto* sc = r.world().get<ecs::ScriptComponent>(actor)) {
                        sc->enabled = !sc->enabled;
                    }
                    break;
                }
                case FaultSubsystem::Particles: {
                    r.trigger_particle_burst(actor, 1u);
                    break;
                }
                case FaultSubsystem::AiBlackboard: {
                    if (r.ai() && r.ai()->get_blackboard(actor)) {
                        r.ai()->get_blackboard(actor)->set_float("injected_divergence", 1.0f);
                    }
                    break;
                }
                case FaultSubsystem::SequenceTime: {
                    (void)r.seek_sequence(0.99f, false);
                    break;
                }
            }
        };
        init_session(rt, std::move(hooks));
        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(rt.start_replay_playback(&player).has_value());

        for (uint32_t f = 1u; f <= 9u; ++f) {
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        }
        // Frame 10 injects the single-bit fault -> step_frame() MUST IMMEDIATELY FAIL!
        auto fail_res = rt.step_frame(1.0f / 60.0f);
        STRATUM_EXPECT_FALSE(fail_res.has_value());
        if (!fail_res) {
            STRATUM_EXPECT_EQ(fail_res.error().code, ErrorCode::ValidationError);
        }
        STRATUM_EXPECT_FALSE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().first_diverging_tick, 10ULL);
        STRATUM_EXPECT_FALSE(rt.verify_active_replay_complete().has_value());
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
