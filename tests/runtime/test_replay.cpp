#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/anim_graph.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/input_buffer.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/scripting/script_system.hpp"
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
        STRATUM_EXPECT_FALSE(player.verify_result().verified);
        STRATUM_EXPECT_TRUE(player.validate_header(scene_hash, kFixedDt, 42ULL).has_value());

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
        STRATUM_EXPECT_FALSE(player.verify_result().verified); // Must stay false until finalize_verification()!
        STRATUM_EXPECT_TRUE(player.finalize_verification().has_value());
        STRATUM_EXPECT_TRUE(player.verify_result().verified);
        STRATUM_EXPECT_TRUE(player.verify_result().matched);
        STRATUM_EXPECT_TRUE(player.verify_result().completed_all_ticks);
        STRATUM_EXPECT_TRUE(player.verify_result().scene_hash_matched);
        STRATUM_EXPECT_TRUE(player.verify_result().fixed_dt_matched);
        STRATUM_EXPECT_TRUE(player.verify_result().seed_matched);
        STRATUM_EXPECT_EQ(player.verify_result().expected_checkpoints, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().checkpoints_checked, kTotalTicks);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 0u);
        STRATUM_EXPECT_EQ(player.verify_result().first_missing_tick, 0ULL);
        STRATUM_EXPECT_EQ(player.verify_result().ticks_replayed, static_cast<uint64_t>(kTotalTicks));
        STRATUM_EXPECT_EQ(player.verify_result().expected_total_ticks, static_cast<uint64_t>(kTotalTicks));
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
        while (sum < 2.05 && idx < 1024u) {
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
        STRATUM_EXPECT_TRUE(player.validate_header(scene_hash, kFixedDt, 42ULL).has_value());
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
        auto fst = player.finalize_verification();
        STRATUM_EXPECT_FALSE(fst.has_value());
        if (!fst) {
            STRATUM_EXPECT_EQ(fst.error().code, ErrorCode::ValidationError);
        }
        STRATUM_EXPECT_FALSE(player.verify_result().verified);
        STRATUM_EXPECT_FALSE(player.verify_result().mismatch_reason.empty());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_strict_replay_verification_adversarial_rejection_matrix) {
    constexpr double kFixedDt = 1.0 / 60.0;
    constexpr uint64_t kSeed = 0x51A705ULL;
    const uint64_t kSceneHash = compute_text_hash("rank5_adversarial_scene");

    // 0. Default-constructed ReplayVerifyResult MUST have verified == false!
    {
        ReplayVerifyResult def{};
        STRATUM_EXPECT_FALSE(def.verified);
        STRATUM_EXPECT_FALSE(def.header_validated);
        STRATUM_EXPECT_FALSE(def.scene_hash_matched);
        STRATUM_EXPECT_FALSE(def.fixed_dt_matched);
        STRATUM_EXPECT_FALSE(def.seed_matched);
        STRATUM_EXPECT_FALSE(def.completed_all_ticks);

        ReplayPlayer empty_player;
        auto fst = empty_player.finalize_verification();
        STRATUM_EXPECT_FALSE(fst.has_value());
        STRATUM_EXPECT_EQ(fst.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_FALSE(empty_player.verify_result().verified);
    }

    // Record a clean 20-tick replay with checkpoint every 5 ticks (ticks 5, 10, 15, 20)
    ReplayData recorded{};
    {
        DeterministicSimRig rig;
        rig.setup();
        platform::InputSystem raw_input;
        FixedStepInputBuffer input_buf(0.0f);
        ReplayRecorder recorder;
        recorder.begin(kSeed, kFixedDt, kSceneHash, 5u);

        for (uint64_t t = 1; t <= 20u; ++t) {
            raw_input.begin_frame();
            raw_input.inject_action(platform::ActionId::MoveRight, true);
            input_buf.latch_frame(raw_input, static_cast<float>(kFixedDt));
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            recorder.record_tick_input(t, input_buf);
            rig.run_fixed_tick(input_buf, static_cast<float>(kFixedDt));
            recorder.record_checkpoint_if_due(t, rig.world, rig.physics);
            input_buf.end_fixed_step();
            rig.physics.clear_pending_frame_forces();
        }
        recorder.finish();
        recorded = recorder.data();
        STRATUM_EXPECT_EQ(recorded.ticks.size(), 20u);
        STRATUM_EXPECT_EQ(recorded.checkpoints.size(), 4u);
    }

    // 1. Truncated playback (stops at tick 12 before checkpoints 15 & 20) -> MUST FAIL finalize_verification()!
    {
        DeterministicSimRig rig;
        rig.setup();
        FixedStepInputBuffer input_buf(0.0f);
        ReplayPlayer player;
        player.set_replay(recorded);
        STRATUM_EXPECT_TRUE(player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());

        for (uint64_t t = 1; t <= 12u; ++t) {
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(t, input_buf));
            rig.run_fixed_tick(input_buf, static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.verify_checkpoint_if_present(t, rig.world, rig.physics));
            input_buf.end_fixed_step();
            rig.physics.clear_pending_frame_forces();
        }

        STRATUM_EXPECT_FALSE(player.is_finished());
        auto fst = player.finalize_verification();
        STRATUM_EXPECT_FALSE(fst.has_value());
        STRATUM_EXPECT_EQ(fst.error().code, ErrorCode::ValidationError);
        const auto& vr = player.verify_result();
        STRATUM_EXPECT_FALSE(vr.verified);
        STRATUM_EXPECT_EQ(vr.expected_checkpoints, 4u);
        STRATUM_EXPECT_EQ(vr.checkpoints_checked, 2u);
        STRATUM_EXPECT_EQ(vr.missing_checkpoints, 2u);
        STRATUM_EXPECT_EQ(vr.first_missing_tick, 15ULL);
        STRATUM_EXPECT_EQ(vr.ticks_replayed, 12ULL);
        STRATUM_EXPECT_EQ(vr.expected_total_ticks, 20ULL);
        STRATUM_EXPECT_FALSE(vr.completed_all_ticks);
        STRATUM_EXPECT_FALSE(vr.mismatch_reason.empty());
    }

    // 2. Skipped tick jumping over checkpoint at tick 5 -> MUST FAIL IMMEDIATELY on tick 6!
    {
        DeterministicSimRig rig;
        rig.setup();
        FixedStepInputBuffer input_buf(0.0f);
        ReplayPlayer player;
        player.set_replay(recorded);
        STRATUM_EXPECT_TRUE(player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());

        for (uint64_t t = 1; t <= 4u; ++t) {
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(t, input_buf));
            rig.run_fixed_tick(input_buf, static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.verify_checkpoint_if_present(t, rig.world, rig.physics));
            input_buf.end_fixed_step();
            rig.physics.clear_pending_frame_forces();
        }
        // Jump straight to tick 6, skipping tick 5's checkpoint!
        input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
        STRATUM_EXPECT_TRUE(player.apply_tick_input(6u, input_buf));
        rig.run_fixed_tick(input_buf, static_cast<float>(kFixedDt));
        const bool ok_at_6 = player.verify_checkpoint_if_present(6u, rig.world, rig.physics);
        input_buf.end_fixed_step();

        STRATUM_EXPECT_FALSE(ok_at_6);
        STRATUM_EXPECT_FALSE(player.verify_result().matched);
        STRATUM_EXPECT_EQ(player.verify_result().missing_checkpoints, 1u);
        STRATUM_EXPECT_EQ(player.verify_result().first_missing_tick, 5ULL);
        STRATUM_EXPECT_FALSE(player.verify_result().mismatch_reason.empty());
        STRATUM_EXPECT_FALSE(player.finalize_verification().has_value());
        STRATUM_EXPECT_FALSE(player.verify_result().verified);
    }

    // 3. Unvalidated header -> MUST FAIL finalize_verification() even if all ticks & checkpoints matched!
    {
        DeterministicSimRig rig;
        rig.setup();
        FixedStepInputBuffer input_buf(0.0f);
        ReplayPlayer player;
        player.set_replay(recorded);
        for (uint64_t t = 1; t <= 20u; ++t) {
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(t, input_buf));
            rig.run_fixed_tick(input_buf, static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.verify_checkpoint_if_present(t, rig.world, rig.physics));
            input_buf.end_fixed_step();
            rig.physics.clear_pending_frame_forces();
        }
        auto fst = player.finalize_verification();
        STRATUM_EXPECT_FALSE(fst.has_value());
        STRATUM_EXPECT_EQ(fst.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_FALSE(player.verify_result().verified);
        STRATUM_EXPECT_FALSE(player.verify_result().header_validated);
    }

    // 4. Tampered scene_hash, tampered fixed_dt, tampered seed -> ALL MUST FAIL validate_header & finalize_verification!
    {
        ReplayPlayer p_scene;
        p_scene.set_replay(recorded);
        auto st = p_scene.validate_header(kSceneHash ^ 1ULL, kFixedDt, kSeed);
        STRATUM_EXPECT_FALSE(st.has_value());
        STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_FALSE(p_scene.verify_result().scene_hash_matched);
        STRATUM_EXPECT_TRUE(p_scene.verify_result().fixed_dt_matched);
        STRATUM_EXPECT_TRUE(p_scene.verify_result().seed_matched);
        STRATUM_EXPECT_FALSE(p_scene.finalize_verification().has_value());
    }
    {
        ReplayPlayer p_dt;
        p_dt.set_replay(recorded);
        auto st = p_dt.validate_header(kSceneHash, 1.0 / 30.0, kSeed);
        STRATUM_EXPECT_FALSE(st.has_value());
        STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_TRUE(p_dt.verify_result().scene_hash_matched);
        STRATUM_EXPECT_FALSE(p_dt.verify_result().fixed_dt_matched);
        STRATUM_EXPECT_TRUE(p_dt.verify_result().seed_matched);
        STRATUM_EXPECT_FALSE(p_dt.finalize_verification().has_value());
    }
    {
        ReplayPlayer p_seed;
        p_seed.set_replay(recorded);
        auto st = p_seed.validate_header(kSceneHash, kFixedDt, kSeed ^ 0xFFULL);
        STRATUM_EXPECT_FALSE(st.has_value());
        STRATUM_EXPECT_EQ(st.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_TRUE(p_seed.verify_result().scene_hash_matched);
        STRATUM_EXPECT_TRUE(p_seed.verify_result().fixed_dt_matched);
        STRATUM_EXPECT_FALSE(p_seed.verify_result().seed_matched);
        STRATUM_EXPECT_FALSE(p_seed.finalize_verification().has_value());
    }

    // 5. Empty checkpoint list -> MUST FAIL by default, pass ONLY with allow_empty_checkpoints == true!
    {
        ReplayData no_cp = recorded;
        no_cp.checkpoints.clear();
        no_cp.header.checkpoint_count = 0u;

        ReplayPlayer player;
        player.set_replay(no_cp);
        STRATUM_EXPECT_TRUE(player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());
        FixedStepInputBuffer input_buf(0.0f);
        for (uint64_t t = 1; t <= 20u; ++t) {
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(t, input_buf));
            input_buf.end_fixed_step();
        }
        auto fail_default = player.finalize_verification(false);
        STRATUM_EXPECT_FALSE(fail_default.has_value());
        STRATUM_EXPECT_EQ(fail_default.error().code, ErrorCode::ValidationError);
        STRATUM_EXPECT_FALSE(player.verify_result().verified);

        // Fresh player opting explicitly into allow_empty_checkpoints = true succeeds when header + all ticks complete
        player.reset();
        STRATUM_EXPECT_TRUE(player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());
        for (uint64_t t = 1; t <= 20u; ++t) {
            input_buf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(t, input_buf));
            input_buf.end_fixed_step();
        }
        STRATUM_EXPECT_TRUE(player.finalize_verification(true).has_value());
        STRATUM_EXPECT_TRUE(player.verify_result().verified);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_comprehensive_state_hash_detects_single_bit_subsystem_divergence) {
    // Verify SimulationStateHashContext detects single-bit mutations in EVERY CPU subsystem:
    // 1. Entity Transform
    // 2. Physics rigid body linear velocity
    // 3. Script VM variable & Blueprint variables / Delay timer / DoOnce / Gate
    // 4. ParticleSystemCpu state
    // 5. AiSystem Blackboard / BT / Perception state
    // 6. SequencePlayer timeline state
    // 7. CrowdManager agent state
    // 8. AnimGraphInstance state
    {
    ecs::World world;
    physics::PhysicsWorld physics;
    particles::ParticleSystemCpu particles;
    ai::AiSystem ai_sys;
    scripting::ScriptSystem scripts;
    SequencePlayer seq_player;
    nav::NavMesh navmesh;
    nav::CrowdManager crowd;
    animation::AnimGraphInstance anim_graph_inst;

    physics.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

    // Entity 1: dynamic rigid body + particle emitter
    const ecs::Entity actor = world.create_entity();
    {
        ecs::NameComponent nc{};
        nc.set_name("HeroActor");
        world.add_component(actor, nc);
        world.add_component(actor, ecs::TransformComponent{
            .position = {1.0f, 2.0f, 3.0f},
            .rotation = Quat::identity(),
            .scale = {1.0f, 1.0f, 1.0f}
        });
        world.add_component(actor, ecs::RigidBodyDescComponent{
            .type = ecs::BodyType::Dynamic,
            .mass = 1.0f
        });
        world.add_component(actor, ecs::ColliderDescComponent{
            .shape = ecs::ShapeType::Sphere,
            .radius = 0.5f
        });
        ecs::ParticleEmitterComponent pec{};
        pec.enabled = true;
        pec.max_particles = 32u;
        pec.spawn_rate = 60.0f;
        pec.lifetime_min = 1.0f;
        pec.lifetime_max = 1.0f;
        world.add_component(actor, pec);
    }
    physics.sync_from_ecs(world);
    ecs::propagate_transforms(world);
    particles.sync_from_ecs(world);
    particles.step(world, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f));
    particles.step(world, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f));

    // Blueprint script with variable + Delay timer + DoOnce + Gate
    const ecs::Entity bp_ent = world.create_entity();
    {
        ecs::NameComponent nc{};
        nc.set_name("BlueprintNode");
        world.add_component(bp_ent, nc);
        world.add_component(bp_ent, ecs::TransformComponent{});

        scripting::BlueprintGraph bg{};
        bg.name = "Rank5BpStateTest";
        scripting::BlueprintVariable v_charge{};
        v_charge.name = "charge";
        v_charge.type = scripting::BlueprintPinType::Float;
        v_charge.default_value.float_val = 0.25f;
        bg.variables.push_back(v_charge);

        scripting::BlueprintNode n_upd{};
        n_upd.id = 1u;
        n_upd.kind = scripting::BlueprintNodeKind::OnUpdate;
        bg.nodes.push_back(n_upd);

        scripting::BlueprintNode n_once{};
        n_once.id = 2u;
        n_once.kind = scripting::BlueprintNodeKind::DoOnce;
        bg.nodes.push_back(n_once);

        scripting::BlueprintNode n_delay{};
        n_delay.id = 3u;
        n_delay.kind = scripting::BlueprintNodeKind::Delay;
        n_delay.float_param = 0.5f;
        bg.nodes.push_back(n_delay);

        scripting::BlueprintNode n_gate{};
        n_gate.id = 4u;
        n_gate.kind = scripting::BlueprintNodeKind::Gate;
        n_gate.bool_param = true;
        bg.nodes.push_back(n_gate);

        scripting::BlueprintNode n_const{};
        n_const.id = 5u;
        n_const.kind = scripting::BlueprintNodeKind::ConstFloat;
        n_const.float_param = 1.0f;
        bg.nodes.push_back(n_const);

        scripting::BlueprintNode n_set{};
        n_set.id = 6u;
        n_set.kind = scripting::BlueprintNodeKind::SetVar;
        n_set.str_param = "charge";
        bg.nodes.push_back(n_set);

        bg.links.push_back({1u, "exec", 2u, "exec", true});
        bg.links.push_back({2u, "completed", 3u, "exec", true});
        bg.links.push_back({3u, "completed", 4u, "enter", true});
        bg.links.push_back({4u, "exit", 6u, "exec", true});
        bg.links.push_back({5u, "value", 6u, "value", false});

        auto compiled = scripting::compile_blueprint(bg);
        STRATUM_EXPECT_TRUE(compiled.has_value());
        if (!compiled) {
            std::fprintf(stderr, "compile_blueprint failed: %s\n", compiled.error().message.c_str());
            return;
        }
        auto sid = scripts.register_script("bp://rank5_test", std::move(*compiled));
        STRATUM_EXPECT_TRUE(sid.has_value());
        if (!sid) {
            return;
        }
        STRATUM_EXPECT_TRUE(scripts.bind_entity(world, bp_ent, *sid).has_value());
        platform::InputSystem empty_in;
        scripts.update(world, physics, empty_in, nullptr, 1.0f / 60.0f);
    }

    // AI agent with Blackboard
    {
        ai::BehaviorTreeAsset bt{};
        bt.name = "Rank5Bt";
        ai::BtNode root{};
        root.id = 1u;
        root.name = "RootWait";
        root.kind = ai::BtNodeKind::Wait;
        root.duration_sec = 1.0f;
        bt.nodes.push_back(root);
        bt.root_id = 1u;
        auto b_st = ai_sys.bind_agent(actor, bt);
        STRATUM_EXPECT_TRUE(b_st.has_value());
        if (!b_st || !ai_sys.get_blackboard(actor)) {
            return;
        }
        ai_sys.get_blackboard(actor)->set_float("threat", 0.5f);
    }

    // SequencePlayer
    scene::EntityMap emap{};
    emap.entities["HeroActor"] = actor;
    {
        scene::SequenceDocument sdoc{};
        sdoc.name = "Rank5Seq";
        sdoc.duration_sec = 2.0f;
        STRATUM_EXPECT_TRUE(seq_player.load(sdoc, "seq://rank5", &world).has_value());
        STRATUM_EXPECT_TRUE(seq_player.play(world, emap, true).has_value());
        seq_player.step(0.1f, world, emap, false, 1.0f);
    }

    // CrowdManager
    nav::CrowdAgentHandle crowd_h = nav::kInvalidCrowdAgent;
    {
        nav::NavMeshConfig ncfg{};
        nav::NavGeometryInput ngeo{};
        ngeo.add_plane(Vec3(0.0f, 0.0f, 0.0f), 5.0f, 5.0f);
        auto nst = navmesh.build(ngeo, ncfg);
        STRATUM_EXPECT_TRUE(nst.has_value());
        if (!nst) {
            return;
        }
        crowd.init(&navmesh, 8u);
        auto ah = crowd.add_agent(Vec3(0.0f, 0.0f, 0.0f), nav::CrowdAgentParams{}, actor);
        STRATUM_EXPECT_TRUE(ah.has_value());
        if (!ah) {
            return;
        }
        crowd_h = *ah;
        STRATUM_EXPECT_TRUE(crowd.set_agent_target(crowd_h, Vec3(3.0f, 0.0f, 0.0f)).has_value());
        crowd.update(1.0f / 60.0f);
    }

    // AnimGraphInstance (pure CPU!)
    animation::Skeleton skel{};
    std::vector<animation::AnimationClip> clips;
    {
        animation::Joint root_j{};
        root_j.name = "Root";
        root_j.parent_index = -1;
        skel.joints.push_back(root_j);

        animation::AnimationClip clip{};
        clip.name = "Idle";
        clip.duration_sec = 1.0f;
        clips.push_back(clip);

        const animation::AnimGraph ag = animation::make_default_anim_graph("Rank5AG", "Idle");
        auto comp_ag = animation::compile_anim_graph(ag, skel, clips);
        STRATUM_EXPECT_TRUE(comp_ag.has_value());
        if (!comp_ag) {
            return;
        }
        anim_graph_inst.reset(*comp_ag);
    }

    SimulationStateHashContext ctx{};
    ctx.world = &world;
    ctx.physics = &physics;
    ctx.particles = &particles;
    ctx.ai = &ai_sys;
    ctx.scripts = &scripts;
    ctx.sequence_player = &seq_player;
    ctx.crowd = &crowd;
    ctx.set_anim(&anim_graph_inst);

    // Backward compatibility: 2-arg overload == context with only world & physics
    {
        SimulationStateHashContext base_ctx{};
        base_ctx.world = &world;
        base_ctx.physics = &physics;
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(base_ctx),
                          compute_simulation_state_hash(world, physics));
    }

    const uint64_t baseline = compute_simulation_state_hash(ctx);
    STRATUM_EXPECT_NE(baseline, compute_simulation_state_hash(world, physics));

    // A) Single-ULP entity transform mutation -> MUST diverge!
    {
        auto* tf = world.get<ecs::TransformComponent>(actor);
        const float orig_x = tf->position.x;
        tf->position.x = std::nextafter(orig_x, 100.0f);
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), baseline);
        tf->position.x = orig_x;
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(ctx), baseline);
    }

    // B) Single-ULP physics body linear velocity mutation -> MUST diverge!
    {
        const uint32_t bh = world.get<ecs::RigidBodyDescComponent>(actor)->body_handle;
        const Vec3 orig_v = physics.body_linear_velocity(bh);
        physics.set_linear_velocity(bh, Vec3(std::nextafter(orig_v.x, 100.0f), orig_v.y, orig_v.z));
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), baseline);
        physics.set_linear_velocity(bh, orig_v);
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(ctx), baseline);
    }

    // C) Script / Blueprint Delay timer & DoOnce/Gate register advancement -> MUST diverge!
    {
        const uint64_t before_bp = compute_simulation_state_hash(ctx);
        platform::InputSystem empty_in;
        scripts.update(world, physics, empty_in, nullptr, 1.0f / 60.0f);
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), before_bp);
    }
    const uint64_t after_bp = compute_simulation_state_hash(ctx);

    // D) ParticleSystemCpu step -> MUST diverge!
    {
        particles.step(world, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f));
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), after_bp);
    }
    const uint64_t after_part = compute_simulation_state_hash(ctx);

    // E) AI Blackboard mutation (single ULP) -> MUST diverge!
    {
        ai_sys.get_blackboard(actor)->set_float("threat", std::nextafter(0.5f, 1.0f));
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), after_part);
        ai_sys.get_blackboard(actor)->set_float("threat", 0.5f);
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(ctx), after_part);
    }

    // F) SequencePlayer time step -> MUST diverge!
    {
        seq_player.step(1.0f / 60.0f, world, emap, false, 1.0f);
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), after_part);
    }
    const uint64_t after_seq = compute_simulation_state_hash(ctx);

    // G) CrowdManager agent velocity/position mutation -> MUST diverge!
    {
        auto* ag = crowd.get_agent_mut(crowd_h);
        STRATUM_EXPECT_TRUE(ag != nullptr);
        const Vec3 orig_p = ag->position;
        ag->position.x = std::nextafter(orig_p.x, 100.0f);
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), after_seq);
        ag->position = orig_p;
        STRATUM_EXPECT_EQ(compute_simulation_state_hash(ctx), after_seq);
    }

    // H) AnimGraphInstance step -> MUST diverge!
    {
        std::vector<animation::PoseTrs> pose(1u);
        std::vector<float> morphs;
        animation::RootMotionDelta rm{};
        anim_graph_inst.step(1.0f / 60.0f, skel, clips, nullptr, pose, morphs, rm);
        STRATUM_EXPECT_NE(compute_simulation_state_hash(ctx), after_seq);
    }

    // Clean teardown -> 0 leaked bytes
    crowd.clear();
    navmesh.clear();
    seq_player.unload(&world);
    ai_sys.shutdown();
    scripts.clear();
    particles.clear();
    physics.clear();
    world.clear();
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

STRATUM_TEST(rank2_replay_v2_inputs_drives_simultaneous_edges_coyote_and_fail_fast) {
    TempDir tmp("rank2_replay_v2");
    const fs::path replay_path = tmp.path / "v2_full.streplay";
    constexpr double kFixedDt = 1.0 / 60.0;
    constexpr uint64_t kSeed = 0x2026CAFEULL;
    const uint64_t kSceneHash = compute_text_hash("rank2_v2_scene");

    // 1. Replay v2 round-trip: raw scancodes, key_mods, text_input, and SimulationEntityDrive
    {
        ReplayRecorder rec;
        rec.begin(kSeed, kFixedDt, kSceneHash, 1u);

        platform::InputSystem raw;
        FixedStepInputBuffer buf(0.10f);
        for (uint64_t tick = 1u; tick <= 5u; ++tick) {
            raw.begin_frame();
            if (tick == 1u) {
                raw.inject_key_mods(static_cast<uint8_t>(platform::KeyMod_Ctrl | platform::KeyMod_Shift));
                raw.inject_key(platform::scancode::kW, true);
                raw.inject_key(platform::scancode::kA, true);
                raw.inject_text_input("Stratum!");
                raw.inject_action(platform::ActionId::Jump, true);
                buf.latch_frame(raw, static_cast<float>(kFixedDt));
            } else if (tick == 2u) {
                // High-FPS press+release of kD within ONE 60Hz fixed tick, plus release of kA
                raw.inject_key(platform::scancode::kA, false);
                raw.inject_key(platform::scancode::kD, true);
                raw.inject_action(platform::ActionId::Jump, false);
                buf.latch_frame(raw, static_cast<float>(kFixedDt) * 0.5f);
                raw.begin_frame();
                raw.inject_key(platform::scancode::kD, false);
                buf.latch_frame(raw, static_cast<float>(kFixedDt) * 0.5f);
            } else {
                buf.latch_frame(raw, static_cast<float>(kFixedDt));
            }
            buf.begin_fixed_step(static_cast<float>(kFixedDt));

            if (tick == 2u) {
                // Simultaneous press+release MUST preserve BOTH just_key_pressed and just_key_released!
                STRATUM_EXPECT_TRUE(buf.fixed_step_input().just_key_pressed(platform::scancode::kD));
                STRATUM_EXPECT_TRUE(buf.fixed_step_input().just_key_released(platform::scancode::kD));
                STRATUM_EXPECT_FALSE(buf.fixed_step_input().is_key_pressed(platform::scancode::kD));
            }

            std::vector<SimulationEntityDrive> drives;
            if (tick == 1u || tick == 3u) {
                SimulationEntityDrive d{};
                d.entity = "CrateHero";
                d.has_force = true;
                d.force = Float3{12.5f, 0.0f, -3.25f};
                d.has_impulse = (tick == 1u);
                d.impulse = Float3{0.0f, 7.5f, 0.0f};
                d.has_move_vel = true;
                d.move_vel = Float3{4.0f, 0.0f, 1.5f};
                drives.push_back(d);
            }
            rec.record_tick_input(tick, buf, drives);
            rec.record_checkpoint_if_due(tick, SimulationStateHashContext{});
            buf.end_fixed_step();
        }
        rec.finish();
        STRATUM_EXPECT_EQ(rec.data().header.version, 2u);
        STRATUM_EXPECT_TRUE(rec.save(replay_path).has_value());

        auto loaded = load_replay(replay_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (!loaded) return;
        STRATUM_EXPECT_EQ(loaded->ticks.size(), 5u);
        STRATUM_EXPECT_EQ(loaded->ticks[0].key_mods,
                          static_cast<uint8_t>(platform::KeyMod_Ctrl | platform::KeyMod_Shift));
        STRATUM_EXPECT_EQ(loaded->ticks[0].text_input, std::string("Stratum!"));
        STRATUM_EXPECT_EQ(loaded->ticks[0].entity_drives.size(), 1u);
        STRATUM_EXPECT_TRUE(loaded->ticks[0].entity_drives[0].has_impulse);
        STRATUM_EXPECT_NEAR(loaded->ticks[0].entity_drives[0].impulse.y, 7.5f, 1e-6f);
        STRATUM_EXPECT_EQ(loaded->ticks[1].entity_drives.size(), 0u);
        STRATUM_EXPECT_EQ(loaded->ticks[2].entity_drives.size(), 1u);
        STRATUM_EXPECT_FALSE(loaded->ticks[2].entity_drives[0].has_impulse);

        // Apply via ReplayPlayer and verify simultaneous press+release & text/mods/drives restore identically
        ReplayPlayer player;
        player.set_replay(*loaded);
        STRATUM_EXPECT_TRUE(player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());

        FixedStepInputBuffer pbuf(0.10f);
        std::vector<SimulationEntityDrive> pdrives;
        for (uint64_t tick = 1u; tick <= 5u; ++tick) {
            pbuf.begin_fixed_step(static_cast<float>(kFixedDt));
            STRATUM_EXPECT_TRUE(player.apply_tick_input(tick, pbuf, &pdrives));
            if (tick == 1u) {
                STRATUM_EXPECT_TRUE(pbuf.fixed_step_input().is_key_pressed(platform::scancode::kW));
                STRATUM_EXPECT_EQ(pbuf.fixed_step_input().key_mods(),
                                  static_cast<uint8_t>(platform::KeyMod_Ctrl | platform::KeyMod_Shift));
                STRATUM_EXPECT_EQ(pbuf.fixed_step_input().text_input(), std::string("Stratum!"));
                STRATUM_EXPECT_EQ(pdrives.size(), 1u);
                STRATUM_EXPECT_EQ(pdrives[0].entity, std::string("CrateHero"));
                STRATUM_EXPECT_TRUE(pdrives[0].has_impulse);
            } else if (tick == 2u) {
                STRATUM_EXPECT_TRUE(pbuf.fixed_step_input().just_key_pressed(platform::scancode::kD));
                STRATUM_EXPECT_TRUE(pbuf.fixed_step_input().just_key_released(platform::scancode::kD));
                STRATUM_EXPECT_FALSE(pbuf.fixed_step_input().is_key_pressed(platform::scancode::kD));
                STRATUM_EXPECT_TRUE(pbuf.fixed_step_input().just_key_released(platform::scancode::kA));
                STRATUM_EXPECT_TRUE(pdrives.empty());
            }
            STRATUM_EXPECT_TRUE(player.verify_checkpoint_if_present(tick, SimulationStateHashContext{}));
            pbuf.end_fixed_step();
        }
        STRATUM_EXPECT_TRUE(player.finalize_verification().has_value());

        // 2. Missing tick fail-fast MUST clear stale held inputs & drives (never leave phantom inputs held!)
        ReplayData gapped = *loaded;
        gapped.ticks[0].action_bits = (1u << static_cast<uint32_t>(platform::ActionId::MoveRight));
        gapped.ticks.erase(gapped.ticks.begin() + 2); // delete tick 3!
        ReplayPlayer gap_player;
        gap_player.set_replay(gapped);
        STRATUM_EXPECT_TRUE(gap_player.validate_header(kSceneHash, kFixedDt, kSeed).has_value());

        FixedStepInputBuffer gbuf(0.10f);
        std::vector<SimulationEntityDrive> gdrives;
        gbuf.begin_fixed_step(static_cast<float>(kFixedDt));
        STRATUM_EXPECT_TRUE(gap_player.apply_tick_input(1u, gbuf, &gdrives));
        STRATUM_EXPECT_TRUE(gbuf.is_pressed(platform::ActionId::MoveRight));
        STRATUM_EXPECT_EQ(gdrives.size(), 1u);
        gbuf.end_fixed_step();

        gbuf.begin_fixed_step(static_cast<float>(kFixedDt));
        STRATUM_EXPECT_TRUE(gap_player.apply_tick_input(2u, gbuf, &gdrives));
        gbuf.end_fixed_step();

        // Put a stale held action & drive before asking for missing tick 3
        gdrives.push_back(SimulationEntityDrive{.entity = "Stale", .has_force = true, .force = {99.0f, 0.0f, 0.0f}});
        gbuf.begin_fixed_step(static_cast<float>(kFixedDt));
        STRATUM_EXPECT_FALSE(gap_player.apply_tick_input(3u, gbuf, &gdrives));
        STRATUM_EXPECT_FALSE(gbuf.is_pressed(platform::ActionId::MoveRight));
        STRATUM_EXPECT_FALSE(gbuf.is_key_pressed(platform::scancode::kW));
        STRATUM_EXPECT_TRUE(gdrives.empty());
        STRATUM_EXPECT_FALSE(gap_player.verify_result().matched);
        STRATUM_EXPECT_EQ(gap_player.verify_result().first_diverging_tick, 3ULL);
        STRATUM_EXPECT_FALSE(gap_player.verify_result().mismatch_reason.empty());
        gbuf.end_fixed_step();
    }

    // 3. Coyote buffer TTL MUST age strictly inside begin_fixed_step(fixed_dt), never variable raw_dt!
    {
        auto run_coyote_at_fps = [&](uint32_t fps) -> uint64_t {
            SimulationClock clk(SimulationClockConfig{kFixedDt, 0.1f, 8u, 1.0f});
            platform::InputSystem raw;
            FixedStepInputBuffer buf(0.10f); // 6 fixed ticks at 60 Hz
            uint64_t last_active_tick = 0ULL;
            const float frame_dt = 1.0f / static_cast<float>(fps);
            uint32_t frame = 0u;
            while (clk.fixed_tick() < 15ULL && frame < 256u) {
                raw.begin_frame();
                // Press Jump strictly on the first frame so tick 1 receives the press edge
                raw.inject_action(platform::ActionId::Jump, frame == 0u);
                buf.latch_frame(raw, frame_dt);
                (void)clk.step(frame_dt, [&](float step_dt) {
                    buf.begin_fixed_step(step_dt);
                    if (buf.has_buffered_press(platform::ActionId::Jump)) {
                        last_active_tick = clk.fixed_tick();
                    }
                    buf.end_fixed_step();
                });
                ++frame;
            }
            STRATUM_EXPECT_TRUE(clk.fixed_tick() >= 15ULL);
            return last_active_tick;
        };
        const uint64_t ref_last = run_coyote_at_fps(60u);
        STRATUM_EXPECT_TRUE(ref_last >= 6ULL && ref_last <= 7ULL);
        STRATUM_EXPECT_EQ(run_coyote_at_fps(30u), ref_last);
        STRATUM_EXPECT_EQ(run_coyote_at_fps(120u), ref_last);
        STRATUM_EXPECT_EQ(run_coyote_at_fps(240u), ref_last);
    }

    // 4. SimulationClock::restore_state preserves signed negative -kStepEpsilon accumulator without drift
    {
        SimulationClock clk_a(SimulationClockConfig{kFixedDt, 0.1f, 8u, 1.0f});
        // Trigger kStepEpsilon path so accumulator_ becomes slightly negative (-5e-7)
        (void)clk_a.step(static_cast<float>(kFixedDt - 5e-7), [](float) {});
        const double neg_acc = clk_a.exact_accumulator();
        STRATUM_EXPECT_TRUE(neg_acc < 0.0);
        STRATUM_EXPECT_TRUE(neg_acc >= -SimulationClock::kStepEpsilon);

        SimulationClock clk_b(SimulationClockConfig{kFixedDt, 0.1f, 8u, 1.0f});
        clk_b.restore_state(clk_a.sim_time(), clk_a.fixed_tick(), clk_a.fixed_dt(),
                            clk_a.time_scale(), clk_a.render_frame(), neg_acc, clk_a.is_paused());
        STRATUM_EXPECT_NEAR(clk_b.exact_accumulator(), neg_acc, 1e-15);

        // Next 20 frames at jittered dt must execute identical substep counts on both clocks!
        const std::array<float, 5> dts = {0.016666f, 0.008333f, 0.033333f, 0.011111f, 0.025f};
        for (size_t i = 0u; i < 20u; ++i) {
            const float fdt = dts[i % dts.size()];
            const uint32_t sa = clk_a.step(fdt, [](float) {});
            const uint32_t sb = clk_b.step(fdt, [](float) {});
            STRATUM_EXPECT_EQ(sa, sb);
            STRATUM_EXPECT_EQ(clk_a.fixed_tick(), clk_b.fixed_tick());
            STRATUM_EXPECT_NEAR(clk_a.exact_accumulator(), clk_b.exact_accumulator(), 1e-15);
        }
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
