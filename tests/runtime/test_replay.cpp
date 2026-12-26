#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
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
};

struct DeterministicSimRig {
    ecs::World world;
    physics::PhysicsWorld physics;
    ecs::Entity force_crate = ecs::Entity::null();
    ecs::Entity capsule = ecs::Entity::null();
    ecs::Entity sphere = ecs::Entity::null();
    uint32_t crate_h = UINT32_MAX;
    uint32_t cap_h = UINT32_MAX;
    uint32_t sph_h = UINT32_MAX;

    void setup() {
        world.clear();
        physics.clear();
        physics.set_gravity(Vec3(0.0f, 0.0f, 0.0f));

        // 1 kg crate driven by constant 10 N force + discrete Jump impulse (Bug 0.1 + Rank 1)
        force_crate = world.create_entity();
        {
            ecs::NameComponent nc;
            nc.set_name("ForceCrate");
            world.add_component(force_crate, nc);
            world.add_component(force_crate, ecs::TransformComponent{
                .position = {-5.0f, 0.5f, 3.0f},
                .rotation = Quat::identity(),
                .scale = {1.0f, 1.0f, 1.0f}
            });
            world.add_component(force_crate, ecs::RigidBodyDescComponent{
                .type = ecs::BodyType::Dynamic,
                .mass = 1.0f,
                .restitution = 0.0f,
                .friction = 0.0f,
                .linear_damping = 0.0f,
                .angular_damping = 0.0f
            });
            world.add_component(force_crate, ecs::ColliderDescComponent{
                .shape = ecs::ShapeType::Box,
                .half_extents = {0.5f, 0.5f, 0.5f}
            });
        }

        // Tilted capsule colliding with target sphere (Bug 0.7 continuous regression)
        capsule = world.create_entity();
        {
            ecs::NameComponent nc;
            nc.set_name("DrivenCapsule");
            world.add_component(capsule, nc);
            const Quat tilt =
                Quat::from_axis_angle(Vec3::unit_y(), 0.4363323f) *
                Quat::from_axis_angle(Vec3::unit_x(), 0.3141593f) *
                Quat::from_axis_angle(Vec3::unit_z(), -0.2443461f);
            world.add_component(capsule, ecs::TransformComponent{
                .position = {-2.2f, 0.5f, -2.0f},
                .rotation = tilt.normalized(),
                .scale = {1.0f, 1.0f, 1.0f}
            });
            world.add_component(capsule, ecs::RigidBodyDescComponent{
                .type = ecs::BodyType::Dynamic,
                .mass = 1.0f,
                .restitution = 0.3f,
                .friction = 0.2f,
                .linear_damping = 0.0f,
                .angular_damping = 0.0f
            });
            world.add_component(capsule, ecs::ColliderDescComponent{
                .shape = ecs::ShapeType::Capsule,
                .radius = 0.4f,
                .half_height = 0.6f
            });
        }

        sphere = world.create_entity();
        {
            ecs::NameComponent nc;
            nc.set_name("TargetSphere");
            world.add_component(sphere, nc);
            world.add_component(sphere, ecs::TransformComponent{
                .position = {-0.4f, 0.5f, -2.0f},
                .rotation = Quat::identity(),
                .scale = {1.0f, 1.0f, 1.0f}
            });
            world.add_component(sphere, ecs::RigidBodyDescComponent{
                .type = ecs::BodyType::Dynamic,
                .mass = 1.0f,
                .restitution = 0.3f,
                .friction = 0.2f,
                .linear_damping = 0.0f,
                .angular_damping = 0.0f
            });
            world.add_component(sphere, ecs::ColliderDescComponent{
                .shape = ecs::ShapeType::Sphere,
                .radius = 0.5f
            });
        }

        physics.sync_from_ecs(world);
        crate_h = world.get<ecs::RigidBodyDescComponent>(force_crate)->body_handle;
        cap_h = world.get<ecs::RigidBodyDescComponent>(capsule)->body_handle;
        sph_h = world.get<ecs::RigidBodyDescComponent>(sphere)->body_handle;
        ecs::propagate_transforms(world);
    }

    void run_fixed_tick(const FixedStepInputBuffer& input_buf, float fixed_dt) {
        physics.step_fixed_with_callback(fixed_dt, [&](float) {
            if (input_buf.is_pressed(platform::ActionId::MoveRight)) {
                physics.apply_force(crate_h, Vec3(10.0f, 0.0f, 0.0f));
                physics.apply_force(cap_h, Vec3(10.0f, 0.0f, 0.0f));
            }
            if (input_buf.just_pressed(platform::ActionId::Jump)) {
                physics.apply_impulse(crate_h, Vec3(0.0f, 3.0f, 0.0f));
            }
            if (input_buf.just_pressed(platform::ActionId::Fire)) {
                physics.apply_impulse(crate_h, Vec3(0.0f, 0.0f, -1.5f));
            }
            const float look_x = input_buf.axis(platform::AxisId::LookX);
            if (look_x != 0.0f) {
                physics.apply_torque(crate_h, Vec3(0.0f, look_x * 0.5f, 0.0f));
            }
            physics.sync_from_ecs(world);
        });
        physics.sync_to_ecs(world);
        ecs::propagate_transforms(world);
    }
};

} // namespace

STRATUM_TEST(replay_clock_input_buffer_and_serialization_validation) {
    TempDir tmp("replay_ser");

    // Verify SimulationClock + FixedStepInputBuffer work in CPU-only builds
    {
        SimulationClock clock;
        clock.configure(SimulationClockConfig{1.0 / 60.0, 0.1f, 8u, 1.0f});
        uint32_t ticks = 0;
        for (int f = 0; f < 120; ++f) {
            ticks += clock.step(1.0f / 120.0f, [](float) {});
        }
        STRATUM_EXPECT_EQ(ticks, 60u);
        STRATUM_EXPECT_EQ(clock.fixed_tick(), 60ULL);
    }

    // Verify ReplayData save/load roundtrip and malformed file rejection
    const fs::path replay_path = tmp.path / "roundtrip.streplay";
    {
        ReplayData d{};
        d.header.seed = 0x123456789ABCDEF0ULL;
        d.header.fixed_dt = 1.0 / 60.0;
        d.header.scene_hash = compute_text_hash("scene \"Test\" {}");
        d.header.checkpoint_interval = 1u;

        ReplayTickInput t1{};
        t1.tick = 1u;
        t1.action_bits = 1u << static_cast<uint32_t>(platform::ActionId::MoveRight);
        t1.pressed_bits = 1u << static_cast<uint32_t>(platform::ActionId::Jump);
        t1.axes[static_cast<size_t>(platform::AxisId::MoveX)] = 1.0f;
        t1.axes[static_cast<size_t>(platform::AxisId::LookX)] = 2.5f;
        t1.mouse_pos = Float2{320.0f, 180.0f};
        t1.mouse_buttons = 1u;
        t1.mouse_pressed = 1u;
        d.ticks.push_back(t1);
        d.checkpoints.push_back(ReplayCheckpoint{1u, 0xCAFEBABEDEADBEEFULL});

        STRATUM_EXPECT_TRUE(save_replay(replay_path, d).has_value());

        auto loaded = load_replay(replay_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        STRATUM_EXPECT_EQ(loaded->header.version, kReplayFormatVersion);
        STRATUM_EXPECT_EQ(loaded->header.seed, d.header.seed);
        STRATUM_EXPECT_NEAR(loaded->header.fixed_dt, d.header.fixed_dt, 1e-12);
        STRATUM_EXPECT_EQ(loaded->header.scene_hash, d.header.scene_hash);
        STRATUM_EXPECT_EQ(loaded->ticks.size(), 1u);
        STRATUM_EXPECT_EQ(loaded->checkpoints.size(), 1u);
        STRATUM_EXPECT_EQ(loaded->ticks[0].action_bits, t1.action_bits);
        STRATUM_EXPECT_EQ(loaded->ticks[0].pressed_bits, t1.pressed_bits);
        STRATUM_EXPECT_NEAR(loaded->ticks[0].axes[static_cast<size_t>(platform::AxisId::LookX)], 2.5f, 1e-6f);
        STRATUM_EXPECT_EQ(loaded->checkpoints[0].state_hash, 0xCAFEBABEDEADBEEFULL);
    }

    // Corrupt magic & truncated files must fail cleanly
    {
        const fs::path bad_magic = tmp.path / "bad_magic.streplay";
        std::ofstream ofs(bad_magic, std::ios::binary | std::ios::trunc);
        ofs << "NOPE" << std::string(64, '\0');
        ofs.close();
        auto r = load_replay(bad_magic);
        STRATUM_EXPECT_FALSE(r.has_value());
        STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
    }
    {
        const fs::path trunc_path = tmp.path / "truncated.streplay";
        std::ofstream ofs(trunc_path, std::ios::binary | std::ios::trunc);
        ofs << "STRP1234";
        ofs.close();
        auto r = load_replay(trunc_path);
        STRATUM_EXPECT_FALSE(r.has_value());
        STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(replay_deterministic_120_ticks_across_all_framerates_and_jitter) {
    TempDir tmp("replay_det120");
    const fs::path replay_path = tmp.path / "session_120.streplay";
    constexpr uint32_t kTotalTicks = 120u;
    constexpr double kFixedDt = 1.0 / 60.0;
    const uint64_t scene_hash = compute_text_hash("rank4_deterministic_sim_rig_v1");

    uint64_t recorded_final_hash = 0;
    float recorded_crate_vx = 0.0f;
    float recorded_crate_vy = 0.0f;
    float recorded_cap_vx = 0.0f;
    float recorded_sph_vx = 0.0f;

    // 1. Record 120-tick session at 60 FPS with continuous force, discrete impulses,
    //    mouse look torque, and Bug 0.7 capsule-sphere collision.
    {
        DeterministicSimRig rig;
        rig.setup();

        SimulationClock clock(SimulationClockConfig{kFixedDt, 0.1f, 8u, 1.0f});
        platform::InputSystem raw_input;
        FixedStepInputBuffer input_buf(0.0f);
        ReplayRecorder recorder;
        recorder.begin(42ULL, kFixedDt, scene_hash, 1u);

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            raw_input.begin_frame();
            // Hold MoveRight for ticks 1..60 (1.0 s of 10 N force -> 10.0 m/s), release 61..120
            raw_input.inject_action(platform::ActionId::MoveRight, f < 60u);
            // Discrete Jump impulse on frame 10 and frame 75
            raw_input.inject_action(platform::ActionId::Jump, f == 10u || f == 75u);
            // Discrete Fire impulse on frame 40
            raw_input.inject_action(platform::ActionId::Fire, f == 40u);
            if (f == 25u) {
                raw_input.inject_axis(platform::AxisId::LookX, 1.5f);
            }
            raw_input.inject_mouse_position(static_cast<float>(f) * 2.0f, 100.0f);
            input_buf.latch_frame(raw_input, static_cast<float>(kFixedDt));

            (void)clock.step(static_cast<float>(kFixedDt), [&](float dt) {
                input_buf.begin_fixed_step(dt);
                const uint64_t tick = clock.fixed_tick();
                recorder.record_tick_input(tick, input_buf);
                rig.run_fixed_tick(input_buf, dt);
                recorder.record_checkpoint_if_due(tick, rig.world, rig.physics);
                input_buf.end_fixed_step();
            });
            rig.physics.clear_pending_frame_forces();
        }

        recorder.finish();
        STRATUM_EXPECT_EQ(clock.fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_EQ(recorder.data().ticks.size(), kTotalTicks);
        STRATUM_EXPECT_EQ(recorder.data().checkpoints.size(), kTotalTicks);

        recorded_crate_vx = rig.physics.body_linear_velocity(rig.crate_h).x;
        recorded_crate_vy = rig.physics.body_linear_velocity(rig.crate_h).y;
        recorded_cap_vx = rig.physics.body_linear_velocity(rig.cap_h).x;
        recorded_sph_vx = rig.physics.body_linear_velocity(rig.sph_h).x;
        recorded_final_hash = compute_simulation_state_hash(rig.world, rig.physics);

        // Sanity-check Bug 0.1 (10 N * 1.0 s / 1 kg = 10 m/s) + Jump impulses (2 * 3 m/s = 6 m/s)
        // + Bug 0.7 capsule-sphere collision momentum conservation (10 m/s total)
        STRATUM_EXPECT_NEAR(recorded_crate_vx, 10.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(recorded_crate_vy, 6.0f, 1e-3f);
        STRATUM_EXPECT_TRUE(recorded_sph_vx > 2.0f);
        STRATUM_EXPECT_NEAR(recorded_cap_vx + recorded_sph_vx, 10.0f, 1e-2f);
        STRATUM_EXPECT_EQ(recorded_final_hash, recorder.data().checkpoints.back().state_hash);

        STRATUM_EXPECT_TRUE(recorder.save(replay_path).has_value());
    }

    // 2. Reload `.streplay` and replay at 30 FPS, 60 FPS, 120 FPS, 240 FPS, AND jittered dt ->
    //    MUST match EVERY single checkpoint hash bit-for-bit!
    auto run_playback = [&](const std::vector<float>& frame_dts) {
        DeterministicSimRig rig;
        rig.setup();

        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(player.is_loaded());

        SimulationClock clock(SimulationClockConfig{player.data().header.fixed_dt, 0.1f, 8u, 1.0f});
        FixedStepInputBuffer input_buf(0.0f);

        for (float dt : frame_dts) {
            if (clock.fixed_tick() >= kTotalTicks) {
                break;
            }
            (void)clock.step(dt, [&](float step_dt) {
                if (clock.fixed_tick() > kTotalTicks) {
                    return;
                }
                input_buf.begin_fixed_step(step_dt);
                const uint64_t tick = clock.fixed_tick();
                STRATUM_EXPECT_TRUE(player.apply_tick_input(tick, input_buf));
                rig.run_fixed_tick(input_buf, step_dt);
                STRATUM_EXPECT_TRUE(player.verify_checkpoint_if_present(tick, rig.world, rig.physics));
                input_buf.end_fixed_step();
            });
            rig.physics.clear_pending_frame_forces();
        }

        STRATUM_EXPECT_EQ(clock.fixed_tick(), static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_TRUE(player.is_finished());
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().first_diverging_tick, 0ULL);
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(rig.world, rig.physics), recorded_final_hash);
        STRATUM_EXPECT_NEAR(rig.physics.body_linear_velocity(rig.crate_h).x, recorded_crate_vx, 0.0f);
        STRATUM_EXPECT_NEAR(rig.physics.body_linear_velocity(rig.crate_h).y, recorded_crate_vy, 0.0f);
        STRATUM_EXPECT_NEAR(rig.physics.body_linear_velocity(rig.sph_h).x, recorded_sph_vx, 0.0f);
    };

    // Fixed rates: 30, 60, 120, 240 FPS
    for (uint32_t fps : {30u, 60u, 120u, 240u}) {
        const uint32_t frames = fps * 2u; // 2.0 s = 120 ticks at 60 Hz
        std::vector<float> dts(frames, 1.0f / static_cast<float>(fps));
        run_playback(dts);
    }

    // Variable / jittered dt sequence totaling > 2.0 s
    {
        const std::array<float, 10> pattern = {
            0.0041f, 0.0287f, 0.0083f, 0.0412f, 0.0055f,
            0.0194f, 0.0032f, 0.0339f, 0.0126f, 0.0171f
        };
        std::vector<float> jitter_dts;
        double sum = 0.0;
        size_t idx = 0;
        while (sum < 2.05) {
            const float dt = pattern[idx % pattern.size()];
            jitter_dts.push_back(dt);
            sum += static_cast<double>(dt);
            ++idx;
        }
        run_playback(jitter_dts);
    }

    // 3. Corrupted input detection: tamper with tick 57 input -> ReplayPlayer MUST flag tick 57!
    {
        auto loaded = load_replay(replay_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        constexpr uint64_t kTamperTick = 57u;
        loaded->ticks[kTamperTick - 1u].pressed_bits ^=
            (1u << static_cast<uint32_t>(platform::ActionId::Jump));

        DeterministicSimRig rig;
        rig.setup();

        ReplayPlayer player;
        player.set_replay(std::move(*loaded));
        SimulationClock clock(SimulationClockConfig{kFixedDt, 0.1f, 8u, 1.0f});
        FixedStepInputBuffer input_buf(0.0f);

        for (uint32_t f = 0; f < kTotalTicks; ++f) {
            (void)clock.step(static_cast<float>(kFixedDt), [&](float step_dt) {
                input_buf.begin_fixed_step(step_dt);
                const uint64_t tick = clock.fixed_tick();
                (void)player.apply_tick_input(tick, input_buf);
                rig.run_fixed_tick(input_buf, step_dt);
                (void)player.verify_checkpoint_if_present(tick, rig.world, rig.physics);
                input_buf.end_fixed_step();
            });
            rig.physics.clear_pending_frame_forces();
        }

        STRATUM_EXPECT_FALSE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().first_diverging_tick, kTamperTick);
        STRATUM_EXPECT_NE(player.verify_result().expected_hash, player.verify_result().actual_hash);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(replay_coyote_input_buffer_window_ages_deterministically) {
    ReplayData data{};
    data.header.fixed_dt = 1.0 / 60.0;
    data.header.checkpoint_interval = 0u;
    for (uint64_t t = 1; t <= 12; ++t) {
        ReplayTickInput ti{};
        ti.tick = t;
        if (t == 1) {
            ti.action_bits = 1u << static_cast<uint32_t>(platform::ActionId::Jump);
            ti.pressed_bits = 1u << static_cast<uint32_t>(platform::ActionId::Jump);
        }
        data.ticks.push_back(ti);
    }
    data.header.tick_count = static_cast<uint32_t>(data.ticks.size());

    ReplayPlayer player;
    player.set_replay(data);

    // Compare live 60 Hz latch_frame() vs ReplayPlayer::apply_tick_input() on EVERY tick 1..12:
    // both MUST match identically (active for t <= 6, expired by t >= 8, exact tick-by-tick parity!).
    platform::InputSystem raw;
    FixedStepInputBuffer live_buf(0.10f);
    FixedStepInputBuffer replay_buf(0.10f);
    for (uint64_t t = 1; t <= 12; ++t) {
        raw.begin_frame();
        raw.inject_action(platform::ActionId::Jump, t == 1);
        live_buf.latch_frame(raw, 1.0f / 60.0f);

        live_buf.begin_fixed_step(1.0f / 60.0f);
        replay_buf.begin_fixed_step(1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(player.apply_tick_input(t, replay_buf));

        STRATUM_EXPECT_EQ(replay_buf.has_buffered_press(platform::ActionId::Jump),
                          live_buf.has_buffered_press(platform::ActionId::Jump));
        if (t <= 6) {
            STRATUM_EXPECT_TRUE(replay_buf.has_buffered_press(platform::ActionId::Jump));
        } else if (t >= 8) {
            STRATUM_EXPECT_FALSE(replay_buf.has_buffered_press(platform::ActionId::Jump));
            STRATUM_EXPECT_FALSE(replay_buf.consume_pressed(platform::ActionId::Jump));
        }

        live_buf.end_fixed_step();
        replay_buf.end_fixed_step();
    }

    // Re-run and consume on tick 4 (within 100 ms window) -> succeeds exactly once
    player.reset();
    replay_buf.clear();
    for (uint64_t t = 1; t <= 6; ++t) {
        replay_buf.begin_fixed_step(1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(player.apply_tick_input(t, replay_buf));
        if (t == 4) {
            STRATUM_EXPECT_TRUE(replay_buf.consume_pressed(platform::ActionId::Jump));
            STRATUM_EXPECT_FALSE(replay_buf.consume_pressed(platform::ActionId::Jump));
        } else if (t > 4) {
            STRATUM_EXPECT_FALSE(replay_buf.has_buffered_press(platform::ActionId::Jump));
        }
        replay_buf.end_fixed_step();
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
