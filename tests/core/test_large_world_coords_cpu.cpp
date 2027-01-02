#include "stratum/audio/audio_system.hpp"
#include "stratum/audio/spatial_dsp.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/network/transport.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / std::format("tmp_{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct CliRunResult {
    int exit_code = -1;
    std::string stdout_text;
};

CliRunResult run_cli_capture_stdout(const std::vector<std::string>& args) {
    CliRunResult res{};
#if defined(STRATUM_CLI_PATH)
    auto quote_arg = [](const std::string& s) -> std::string {
#if defined(_WIN32)
        std::string out = "\"";
        for (char c : s) {
            if (c == '"') out += "\\\"";
            else out += c;
        }
        out += "\"";
        return out;
#else
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
#endif
    };
    std::string cmd = quote_arg(STRATUM_CLI_PATH);
    for (const std::string& a : args) {
        cmd += " ";
        cmd += quote_arg(a);
    }
#if !defined(_WIN32)
    cmd += " 2>/dev/null";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) {
        return res;
    }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        res.stdout_text += buf;
    }
    const int status = ::pclose(pipe);
    res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#else
    // cmd.exe removes the first and last quote of a command that has more than two, so add a pair for it to remove.
    cmd = "\"" + cmd + " 2>NUL\"";
    FILE* pipe = ::_popen(cmd.c_str(), "r");
    if (!pipe) {
        return res;
    }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        res.stdout_text += buf;
    }
    res.exit_code = ::_pclose(pipe);
#endif
#else
    (void)args;
#endif
    return res;
}

STRATUM_TEST(lwc_world_coord_math_ulp_and_bounds) {
    // 1. Exact float32 vs float64 ULP precision proof at 2 km, 10 km, 100 km
    const double ulp_2km_f32 = float32_precision_ulp_m(2000.0);
    const double ulp_10km_f32 = float32_precision_ulp_m(10000.0);
    const double ulp_100km_f32 = float32_precision_ulp_m(100000.0);
    const double ulp_100km_f64 = float64_precision_ulp_m(100000.0);

    STRATUM_EXPECT_NEAR(ulp_2km_f32, 0.0001220703125, 1e-12);
    STRATUM_EXPECT_NEAR(ulp_10km_f32, 0.0009765625, 1e-12);
    STRATUM_EXPECT_NEAR(ulp_100km_f32, 0.0078125, 1e-12); // ~7.81 mm float32 ULP at 100 km!
    STRATUM_EXPECT_TRUE(ulp_100km_f64 < 1e-10);           // ~14.5 pm double ULP at 100 km!
    STRATUM_EXPECT_TRUE(std::isnan(float32_precision_ulp_m(std::numeric_limits<double>::quiet_NaN())));
    STRATUM_EXPECT_TRUE(std::isnan(float32_precision_ulp_m(std::numeric_limits<double>::infinity())));

    // 2. Arithmetic, distance, and strict bounds validation (+/-10,000 km = +/-1e7 m)
    const WorldCoord3 a{100000.0, 500.0, -100000.0};
    const WorldCoord3 b{100000.0005, 500.0, -100000.0}; // 0.5 mm offset (erased by float32!)
    STRATUM_EXPECT_TRUE(a.is_finite());
    STRATUM_EXPECT_TRUE(a.is_within_bounds());
    STRATUM_EXPECT_NEAR(a.distance(b), 0.0005, 1e-10);
    STRATUM_EXPECT_EQ(static_cast<float>(a.x), static_cast<float>(b.x)); // Proof float32 collapses 0.5mm at 100km!
    STRATUM_EXPECT_TRUE(validate_world_coord(a).has_value());
    STRATUM_EXPECT_TRUE(validate_world_coord(WorldCoord3{1.0e7, -1.0e7, 0.0}).has_value());
    STRATUM_EXPECT_FALSE(validate_world_coord(WorldCoord3{1.0e7 + 1.0, 0.0, 0.0}).has_value());
    STRATUM_EXPECT_FALSE(validate_world_coord(WorldCoord3{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}).has_value());
    STRATUM_EXPECT_FALSE(validate_world_coord(WorldCoord3{0.0, std::numeric_limits<double>::infinity(), 0.0}).has_value());

    // 3. Camera-relative matrix preserves 0.5 mm offset at 100 km before float narrowing
    const Mat4 cr = camera_relative_world_matrix(b, Quat::identity(), Vec3::one(), a);
    STRATUM_EXPECT_NEAR(cr.cols[3].x, 0.0005f, 1e-7f);
    STRATUM_EXPECT_NEAR(cr.cols[3].y, 0.0f, 1e-7f);
    STRATUM_EXPECT_NEAR(cr.cols[3].z, 0.0f, 1e-7f);

    // 4. Sector snapping & hysteresis (no boundary thrashing!)
    WorldOriginConfig cfg{};
    cfg.sector_size_m = 512.0;
    cfg.rebase_threshold_m = 512.0;
    STRATUM_EXPECT_TRUE(validate_world_origin_config(cfg).has_value());
    WorldOriginState origin = make_world_origin_state(cfg);
    WorldCoord3 next_origin{};
    STRATUM_EXPECT_FALSE(should_rebase_world_origin(origin, Vec3(511.9f, 0.0f, 0.0f), next_origin));
    STRATUM_EXPECT_TRUE(should_rebase_world_origin(origin, Vec3(512.1f, 0.0f, 0.0f), next_origin));
    STRATUM_EXPECT_NEAR(next_origin.x, 512.0, 1e-9);
    origin.origin_world_m = next_origin;
    origin.sector_x = 1;
    // Stepping back across 512.0 to 511.9 (local = -0.1) MUST NOT trigger oscillation
    STRATUM_EXPECT_FALSE(should_rebase_world_origin(origin, Vec3(-0.1f, 0.0f, 0.0f), next_origin));
    STRATUM_EXPECT_FALSE(should_rebase_world_origin(origin, Vec3(-511.0f, 0.0f, 0.0f), next_origin));
    STRATUM_EXPECT_TRUE(should_rebase_world_origin(origin, Vec3(-512.5f, 0.0f, 0.0f), next_origin));
    STRATUM_EXPECT_NEAR(next_origin.x, 0.0, 1e-9);

    // !rebase_y must preserve non-sector-aligned Y origin when XZ rebases
    WorldOriginState origin_no_y = make_world_origin_state(cfg);
    origin_no_y.rebase_y = false;
    origin_no_y.origin_world_m = WorldCoord3{0.0, 123.45, 0.0};
    WorldCoord3 next_no_y{};
    STRATUM_EXPECT_TRUE(should_rebase_world_origin(origin_no_y, Vec3(600.0f, 900.0f, 0.0f), next_no_y));
    STRATUM_EXPECT_NEAR(next_no_y.x, 512.0, 1e-9);
    STRATUM_EXPECT_NEAR(next_no_y.y, 123.45, 1e-12);
    STRATUM_EXPECT_NEAR(next_no_y.z, 0.0, 1e-9);

    // 5. Rebase atomicity on invalid inputs (NaN/Inf/OOB/zero-delta) + nested HierarchyComponent parent->child->grandchild
    {
        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        auto& w = sess.world();
        const ecs::Entity root = w.create_entity();
        ecs::TransformComponent rtf{};
        rtf.position = Float3{10.0f, 2.0f, -5.0f};
        rtf.rotation = Quat::from_axis_angle(Vec3::unit_y(), 0.5f);
        w.add_component(root, rtf);
        w.add_component(root, ecs::WorldCoordComponent{WorldCoord3{10.0, 2.0, -5.0}});
        ecs::RigidBodyDescComponent rrb{};
        rrb.type = ecs::BodyType::Dynamic;
        rrb.mass = 1.0f;
        w.add_component(root, rrb);
        ecs::ColliderDescComponent rcol{};
        rcol.shape = ecs::ShapeType::Box;
        rcol.half_extents = Float3{0.5f, 0.5f, 0.5f};
        w.add_component(root, rcol);

        const ecs::Entity child = w.create_entity();
        ecs::TransformComponent ctf{};
        ctf.position = Float3{2.0f, 1.5f, -1.0f};
        w.add_component(child, ctf);
        ecs::attach_child(w, child, root);

        const ecs::Entity grand = w.create_entity();
        ecs::TransformComponent gtf{};
        gtf.position = Float3{-0.75f, 0.5f, 1.25f};
        w.add_component(grand, gtf);
        ecs::attach_child(w, grand, child);

        sess.set_has_scene(true);
        ecs::propagate_transforms(w);
        sess.physics().sync_from_ecs(w);

        const Vec3 child_wm_before = w.get<ecs::TransformComponent>(child)->world_matrix.cols[3].xyz();
        const Vec3 grand_wm_before = w.get<ecs::TransformComponent>(grand)->world_matrix.cols[3].xyz();
        const uint64_t hash_before = sess.compute_simulation_state_hash();

        // Invalid rebases must fail atomically with ZERO mutation!
        STRATUM_EXPECT_FALSE(sess.rebase_world_origin(WorldCoord3{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}).has_value());
        STRATUM_EXPECT_FALSE(sess.rebase_world_origin(WorldCoord3{0.0, std::numeric_limits<double>::infinity(), 0.0}).has_value());
        STRATUM_EXPECT_FALSE(sess.rebase_world_origin(WorldCoord3{2.0e7, 0.0, 0.0}).has_value());
        STRATUM_EXPECT_EQ(sess.world_origin().rebase_count, 0ULL);
        STRATUM_EXPECT_EQ(sess.compute_simulation_state_hash(), hash_before);

        // Zero-delta rebase is a clean no-op
        auto zres = sess.rebase_world_origin(WorldCoord3::zero());
        STRATUM_EXPECT_TRUE(zres.has_value());
        STRATUM_EXPECT_EQ(sess.world_origin().rebase_count, 0ULL);
        STRATUM_EXPECT_EQ(sess.compute_simulation_state_hash(), hash_before);

        // Valid rebase (+512, 0, -512): root shifts once, child/grandchild local offsets NEVER double-shift,
        // WorldCoordComponent stays invariant!
        auto rres = sess.rebase_world_origin(WorldCoord3{512.0, 0.0, -512.0});
        STRATUM_EXPECT_TRUE(rres.has_value());
        STRATUM_EXPECT_EQ(sess.world_origin().rebase_count, 1ULL);

        const auto* rtf_after = w.get<ecs::TransformComponent>(root);
        const auto* ctf_after = w.get<ecs::TransformComponent>(child);
        const auto* gtf_after = w.get<ecs::TransformComponent>(grand);
        const auto* rwc_after = w.get<ecs::WorldCoordComponent>(root);
        STRATUM_EXPECT_NEAR(rtf_after->position.x, -502.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rtf_after->position.y, 2.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rtf_after->position.z, 507.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(ctf_after->position.x, 2.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(ctf_after->position.y, 1.5f, 1e-6f);
        STRATUM_EXPECT_NEAR(ctf_after->position.z, -1.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(gtf_after->position.x, -0.75f, 1e-6f);
        STRATUM_EXPECT_NEAR(gtf_after->position.y, 0.5f, 1e-6f);
        STRATUM_EXPECT_NEAR(gtf_after->position.z, 1.25f, 1e-6f);
        STRATUM_EXPECT_TRUE(length((ctf_after->world_matrix.cols[3].xyz() - child_wm_before) - Vec3(-512.0f, 0.0f, 512.0f)) < 1e-4f);
        STRATUM_EXPECT_TRUE(length((gtf_after->world_matrix.cols[3].xyz() - grand_wm_before) - Vec3(-512.0f, 0.0f, 512.0f)) < 1e-4f);
        STRATUM_EXPECT_TRUE(rwc_after->position.distance(WorldCoord3{10.0, 2.0, -5.0}) < 1e-12);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_physics_and_cc_parity_0_2km_10km_100km_and_fps) {
    struct Outcome {
        Vec3 box_rel{0.0f, 0.0f, 0.0f};
        Vec3 pend_rel{0.0f, 0.0f, 0.0f};
        Vec3 cc_rel{0.0f, 0.0f, 0.0f};
        float ray_dist = -1.0f;
        bool sleeper_stayed_asleep = false;
        uint64_t hash = 0ULL;
    };

    auto run_sim = [](WorldCoord3 base_world, uint32_t fps) -> Outcome {
        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        scfg.rng_seed = 202616ULL;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        // Start 128 m off-center in the site's local frame (matching normal gameplay before rebase),
        // then rebase mid-run directly onto base_world (bringing local coords back near (0,0,0)!).
        const WorldCoord3 start_origin = base_world + WorldCoord3{-128.0, 0.0, 128.0};
        if (start_origin != WorldCoord3::zero()) {
            STRATUM_EXPECT_TRUE(sess.rebase_world_origin(start_origin).has_value());
        }
        const Vec3 anchor = world_to_local(base_world, sess.world_origin());

        auto& w = sess.world();
        // Ground
        const ecs::Entity ground = w.create_entity();
        ecs::NameComponent gname{};
        gname.set_name("Ground");
        w.add_component(ground, gname);
        w.add_component(ground, ecs::PersistentIdComponent{16ULL, 1ULL});
        ecs::TransformComponent gtf{};
        gtf.position = (anchor + Vec3(0.0f, -0.5f, 0.0f)).to_float3();
        w.add_component(ground, gtf);
        ecs::RigidBodyDescComponent grb{};
        grb.type = ecs::BodyType::Static;
        w.add_component(ground, grb);
        ecs::ColliderDescComponent gcol{};
        gcol.shape = ecs::ShapeType::Box;
        gcol.half_extents = Float3{30.0f, 0.5f, 30.0f};
        w.add_component(ground, gcol);

        // Falling bouncing box
        const ecs::Entity box = w.create_entity();
        ecs::NameComponent bname{};
        bname.set_name("Box");
        w.add_component(box, bname);
        w.add_component(box, ecs::PersistentIdComponent{16ULL, 2ULL});
        ecs::TransformComponent btf{};
        btf.position = (anchor + Vec3(1.25f, 4.5f, -0.75f)).to_float3();
        w.add_component(box, btf);
        ecs::RigidBodyDescComponent brb{};
        brb.type = ecs::BodyType::Dynamic;
        brb.mass = 2.0f;
        brb.restitution = 0.3f;
        brb.linear_velocity = Float3{1.5f, 0.0f, -0.5f};
        w.add_component(box, brb);
        ecs::ColliderDescComponent bcol{};
        bcol.shape = ecs::ShapeType::Box;
        bcol.half_extents = Float3{0.5f, 0.5f, 0.5f};
        w.add_component(box, bcol);

        // Sleeping box (must stay asleep across rebase!)
        const ecs::Entity sleeper = w.create_entity();
        ecs::NameComponent sname{};
        sname.set_name("Sleeper");
        w.add_component(sleeper, sname);
        w.add_component(sleeper, ecs::PersistentIdComponent{16ULL, 3ULL});
        ecs::TransformComponent stf{};
        stf.position = (anchor + Vec3(6.0f, 0.5f, 4.0f)).to_float3();
        w.add_component(sleeper, stf);
        ecs::RigidBodyDescComponent srb{};
        srb.type = ecs::BodyType::Dynamic;
        srb.mass = 1.0f;
        w.add_component(sleeper, srb);
        w.add_component(sleeper, bcol);

        // World-anchored pendulum bob (tests static world joint anchor rebasing!)
        const ecs::Entity pend = w.create_entity();
        ecs::NameComponent pname{};
        pname.set_name("Pendulum");
        w.add_component(pend, pname);
        w.add_component(pend, ecs::PersistentIdComponent{16ULL, 4ULL});
        ecs::TransformComponent ptf{};
        ptf.position = (anchor + Vec3(-4.0f, 3.0f, 2.0f)).to_float3();
        w.add_component(pend, ptf);
        ecs::RigidBodyDescComponent prb{};
        prb.type = ecs::BodyType::Dynamic;
        prb.mass = 1.0f;
        w.add_component(pend, prb);
        ecs::ColliderDescComponent pcol{};
        pcol.shape = ecs::ShapeType::Sphere;
        pcol.radius = 0.4f;
        w.add_component(pend, pcol);

        // Character controller
        const ecs::Entity hero = w.create_entity();
        ecs::NameComponent hname{};
        hname.set_name("Hero");
        w.add_component(hero, hname);
        w.add_component(hero, ecs::PersistentIdComponent{16ULL, 5ULL});
        ecs::TransformComponent htf{};
        htf.position = (anchor + Vec3(-1.5f, 1.1f, 0.5f)).to_float3();
        w.add_component(hero, htf);
        w.add_component(hero, ecs::CharacterControllerComponent{});

        sess.set_has_scene(true);
        ecs::propagate_transforms(w);
        sess.physics().sync_from_ecs(w);
        sess.sync_character_controllers_from_ecs();

        // Put sleeper to sleep explicitly, and attach world-anchored distance joint to pendulum
        const physics::BodyHandle sleeper_bh = w.get<ecs::RigidBodyDescComponent>(sleeper)->body_handle;
        sess.physics().set_body_sleep_state(sleeper_bh, true, 1.0f);

        const physics::BodyHandle pend_bh = w.get<ecs::RigidBodyDescComponent>(pend)->body_handle;
        physics::JointDesc jdesc{};
        jdesc.type = physics::JointType::Distance;
        jdesc.body_a = pend_bh;
        jdesc.body_b = physics::kInvalidBody; // World-anchored!
        jdesc.local_anchor_a = Vec3::zero();
        jdesc.local_anchor_b = anchor + Vec3(-5.5f, 4.5f, 2.0f);
        jdesc.rest_length = length((anchor + Vec3(-4.0f, 3.0f, 2.0f)) - jdesc.local_anchor_b);
        const physics::JointHandle jh = sess.physics().create_joint(jdesc);
        STRATUM_EXPECT_TRUE(sess.physics().is_valid_joint(jh));

        runtime::SimulationEntityDrive drive{};
        drive.entity = "Hero";
        drive.has_move_vel = true;
        drive.move_vel = Float3{2.4f, 0.0f, -1.2f};
        sess.set_entity_drives({drive});

        const float frame_dt = 1.0f / static_cast<float>(fps);
        auto advance_to_tick = [&](uint64_t target_tick) {
            sess.set_target_tick(target_tick);
            uint32_t guard = 0u;
            while (!sess.target_tick_reached() && guard < 2000u) {
                STRATUM_EXPECT_TRUE(sess.step_frame_simulation(frame_dt).has_value());
                ++guard;
            }
            STRATUM_EXPECT_EQ(sess.clock().fixed_tick(), target_tick);
        };

        advance_to_tick(45u);

        // Live mid-run floating-origin rebase onto base_world (+128m X, -128m Z)!
        const WorldCoord3 rebased_origin = base_world;
        auto rev = sess.rebase_world_origin(rebased_origin);
        STRATUM_EXPECT_TRUE(rev.has_value());
        const bool stayed_asleep = sess.physics().is_sleeping(sleeper_bh);

        advance_to_tick(90u);

        Outcome out{};
        out.sleeper_stayed_asleep = stayed_asleep && sess.physics().is_sleeping(sleeper_bh);
        out.box_rel = world_to_local(sess.local_to_world_coord(Vec3(w.get<ecs::TransformComponent>(box)->position)), base_world);
        out.pend_rel = world_to_local(sess.local_to_world_coord(Vec3(w.get<ecs::TransformComponent>(pend)->position)), base_world);
        out.cc_rel = world_to_local(sess.local_to_world_coord(Vec3(w.get<ecs::TransformComponent>(hero)->position)), base_world);

        const Vec3 ray_orig = world_to_local(base_world + WorldCoord3{0.0, 5.0, 0.0}, sess.world_origin());
        const physics::RaycastHit rhit = sess.physics().raycast(ray_orig, Vec3(0.0f, -1.0f, 0.0f), 20.0f);
        out.ray_dist = rhit.hit ? rhit.distance : -1.0f;
        out.hash = sess.compute_simulation_state_hash();
        sess.shutdown();
        return out;
    };

    const Outcome ref = run_sim(WorldCoord3{0.0, 0.0, 0.0}, 60u);
    STRATUM_EXPECT_TRUE(ref.sleeper_stayed_asleep);
    STRATUM_EXPECT_NEAR(ref.ray_dist, 5.0f, 1e-4f);

    const std::array<WorldCoord3, 6> test_origins{{
        WorldCoord3{2000.0, 0.0, -2000.0},
        WorldCoord3{-2000.0, 0.0, 2000.0},
        WorldCoord3{10000.0, 120.0, -10000.0},
        WorldCoord3{-10000.0, -120.0, 10000.0},
        WorldCoord3{100000.0, 500.0, -100000.0},
        WorldCoord3{-100000.0, -500.0, 100000.0},
    }};
    for (const WorldCoord3& wo : test_origins) {
        const Outcome o = run_sim(wo, 60u);
        STRATUM_EXPECT_TRUE(o.sleeper_stayed_asleep);
        STRATUM_EXPECT_TRUE(length(o.box_rel - ref.box_rel) < 1e-4f);
        STRATUM_EXPECT_TRUE(length(o.pend_rel - ref.pend_rel) < 1e-4f);
        STRATUM_EXPECT_TRUE(length(o.cc_rel - ref.cc_rel) < 1e-4f);
        STRATUM_EXPECT_NEAR(o.ray_dist, ref.ray_dist, 1e-4f);
    }

    // Cross-FPS bit-exact determinism at +100 km across 30/60/120/240 FPS
    const WorldCoord3 far_100km{100000.0, 500.0, -100000.0};
    const Outcome h30 = run_sim(far_100km, 30u);
    const Outcome h60 = run_sim(far_100km, 60u);
    const Outcome h120 = run_sim(far_100km, 120u);
    const Outcome h240 = run_sim(far_100km, 240u);
    STRATUM_EXPECT_EQ(h30.hash, h60.hash);
    STRATUM_EXPECT_EQ(h120.hash, h60.hash);
    STRATUM_EXPECT_EQ(h240.hash, h60.hash);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_audio_spatial_parity_100km_and_zero_doppler_spike) {
    auto run_audio_session = [](WorldCoord3 base_world, bool do_mid_rebase) -> std::vector<float> {
        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = true;
        scfg.headless_audio = true;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        // Start 128 m off-center in the site's local frame (matching normal gameplay before rebase),
        // then rebase mid-run directly onto base_world (bringing local coords back near (0,0,0)!).
        const WorldCoord3 start_origin = base_world + WorldCoord3{-128.0, 0.0, 128.0};
        if (start_origin != WorldCoord3::zero()) {
            STRATUM_EXPECT_TRUE(sess.rebase_world_origin(start_origin).has_value());
        }
        const Vec3 anchor = world_to_local(base_world, sess.world_origin());

        audio::AudioClip sine_clip{};
        sine_clip.sample_rate = audio::kCanonicalSampleRate;
        sine_clip.channels = 1u;
        sine_clip.frame_count = audio::kCanonicalSampleRate;
        sine_clip.samples.resize(static_cast<size_t>(sine_clip.frame_count));
        for (uint64_t i = 0u; i < sine_clip.frame_count; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(sine_clip.sample_rate);
            sine_clip.samples[static_cast<size_t>(i)] = static_cast<float>(0.5 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * t));
        }
        const audio::ClipId clip_id = sess.audio()->register_clip("proc://lwc_sine_440", std::move(sine_clip));
        STRATUM_EXPECT_TRUE(clip_id != 0ULL);

        auto& w = sess.world();
        const ecs::Entity listener = w.create_entity();
        ecs::TransformComponent ltf{};
        ltf.position = anchor.to_float3();
        w.add_component(listener, ltf);
        w.add_component(listener, ecs::AudioListenerComponent{1.0f, true});

        const ecs::Entity emitter = w.create_entity();
        ecs::TransformComponent etf{};
        etf.position = (anchor + Vec3(7.5f, 1.5f, -4.0f)).to_float3();
        w.add_component(emitter, etf);
        ecs::AudioSourceComponent asrc{};
        asrc.clip_id = clip_id;
        asrc.volume = 0.85f;
        asrc.pitch = 1.0f;
        asrc.min_distance = 1.0f;
        asrc.max_distance = 40.0f;
        asrc.looping = true;
        asrc.spatial = true;
        asrc.playing = true;
        w.add_component(emitter, asrc);

        sess.set_has_scene(true);
        ecs::propagate_transforms(w);

        std::vector<float> pcm(256u * 2u, 0.0f);
        sess.audio()->update(w, 1.0f / 60.0f);
        sess.audio()->render_frames(pcm, 256u);

        if (do_mid_rebase) {
            STRATUM_EXPECT_TRUE(
                sess.rebase_world_origin(sess.world_origin().origin_world_m + WorldCoord3{512.0, 0.0, -512.0}).has_value());
        }
        // Step again: if prev_entity_positions_ wasn't shifted, Doppler velocity would explode here!
        sess.audio()->update(w, 1.0f / 60.0f);
        sess.audio()->render_frames(pcm, 256u);

        sess.shutdown();
        return pcm;
    };

    const std::vector<float> ref_pcm = run_audio_session(WorldCoord3{0.0, 0.0, 0.0}, false);
    const std::vector<float> far_pcm = run_audio_session(WorldCoord3{100000.0, 500.0, -100000.0}, false);
    const std::vector<float> rebased_pcm = run_audio_session(WorldCoord3{100000.0, 500.0, -100000.0}, true);

    double energy = 0.0;
    double max_diff_far = 0.0;
    double max_diff_rebase = 0.0;
    for (size_t i = 0u; i < ref_pcm.size(); ++i) {
        energy += static_cast<double>(ref_pcm[i]) * static_cast<double>(ref_pcm[i]);
        max_diff_far = std::max(max_diff_far, std::abs(static_cast<double>(far_pcm[i] - ref_pcm[i])));
        max_diff_rebase = std::max(max_diff_rebase, std::abs(static_cast<double>(rebased_pcm[i] - ref_pcm[i])));
    }
    STRATUM_EXPECT_TRUE(energy > 0.01);
    STRATUM_EXPECT_TRUE(max_diff_far < 1e-5);
    STRATUM_EXPECT_TRUE(max_diff_rebase < 1e-5);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_particles_and_navmesh_crowd_rebase) {
    {
        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        scfg.enable_particles = true;
        scfg.auto_step_crowd = true;
        scfg.rng_seed = 77716ULL;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        // Build NavMesh spanning [-20, 20] in XZ at y=0
        nav::NavGeometryInput geom;
        geom.add_plane(Vec3::zero(), 20.0f, 20.0f);
        nav::NavMesh navmesh;
        nav::NavMeshConfig ncfg{};
        ncfg.cell_size = 0.5f;
        STRATUM_EXPECT_TRUE(navmesh.build(geom, ncfg).has_value());

        nav::CrowdManager crowd;
        crowd.init(&navmesh, 16u);
        sess.set_navmesh(&navmesh);
        sess.set_crowd_manager(&crowd);

        auto& w = sess.world();
        // World-space particle emitter + ribbon
        const ecs::Entity pem = w.create_entity();
        ecs::NameComponent pnm{};
        pnm.set_name("SparkEmitter");
        w.add_component(pem, pnm);
        ecs::TransformComponent ptf{};
        ptf.position = Float3{2.0f, 1.0f, -3.0f};
        w.add_component(pem, ptf);
        ecs::ParticleEmitterComponent pec{};
        pec.max_particles = 64u;
        pec.spawn_rate = 60.0f;
        pec.space = 0u; // World space
        pec.ribbon_enabled = true;
        w.add_component(pem, pec);

        // Crowd agent walking from (-8, 0, -8) to (+8, 0, +8)
        const ecs::Entity agent_ent = w.create_entity();
        ecs::TransformComponent atf{};
        atf.position = Float3{-8.0f, 0.0f, -8.0f};
        w.add_component(agent_ent, atf);
        nav::CrowdAgentParams ap{};
        ap.max_speed = 6.0f;
        auto ah_res = crowd.add_agent(Vec3(-8.0f, 0.0f, -8.0f), ap, agent_ent);
        STRATUM_EXPECT_TRUE(ah_res.has_value());
        STRATUM_EXPECT_TRUE(crowd.set_agent_target(*ah_res, Vec3(8.0f, 0.0f, 8.0f)).has_value());

        sess.set_has_scene(true);
        ecs::propagate_transforms(w);
        STRATUM_EXPECT_TRUE(sess.step_exact_ticks(20u).has_value());

        // Capture world-space positions of first alive particle & crowd agent BEFORE rebase
        const auto* em_before = sess.particles().find_emitter(pem);
        STRATUM_EXPECT_TRUE(em_before != nullptr && em_before->alive_count > 0u);
        uint32_t alive_slot = 0u;
        WorldCoord3 p0_world_before{};
        for (uint32_t i = 0u; i < static_cast<uint32_t>(em_before->particles.size()); ++i) {
            const auto& gp = em_before->particles[i];
            if (gp.vel_lifetime.w > 0.0f && gp.pos_age.w < gp.vel_lifetime.w) {
                alive_slot = i;
                p0_world_before = sess.local_to_world_coord(Vec3(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z));
                break;
            }
        }
        const WorldCoord3 ag_world_before = sess.local_to_world_coord(crowd.get_agent(*ah_res)->position);

        // Rebase by (+1024, 0, -1024)
        STRATUM_EXPECT_TRUE(sess.rebase_world_origin(WorldCoord3{1024.0, 0.0, -1024.0}).has_value());

        // Particle world coord & agent world coord MUST stay invariant!
        const auto* em_after = sess.particles().find_emitter(pem);
        const auto& gp_after = em_after->particles[alive_slot];
        const WorldCoord3 p0_world_after = sess.local_to_world_coord(Vec3(gp_after.pos_age.x, gp_after.pos_age.y, gp_after.pos_age.z));
        const WorldCoord3 ag_world_after = sess.local_to_world_coord(crowd.get_agent(*ah_res)->position);
        STRATUM_EXPECT_TRUE(p0_world_after.distance(p0_world_before) < 1e-3);
        STRATUM_EXPECT_TRUE(ag_world_after.distance(ag_world_before) < 1e-3);

        // NavMesh queries & pathfinding in the new floating-origin local space MUST still work!
        const Vec3 local_start = sess.world_to_local_coord(WorldCoord3{-6.0, 0.0, -6.0});
        const Vec3 local_goal = sess.world_to_local_coord(WorldCoord3{6.0, 0.0, 6.0});
        float h_y = -99.0f;
        STRATUM_EXPECT_TRUE(navmesh.sample_height(local_start, h_y));
        STRATUM_EXPECT_NEAR(h_y, 0.0f, 0.2f);
        STRATUM_EXPECT_TRUE(navmesh.is_point_walkable(local_goal));

        auto path_res = nav::NavPathfinder::find_path(navmesh, local_start, local_goal);
        STRATUM_EXPECT_TRUE(path_res.has_value() && path_res->complete);
        STRATUM_EXPECT_TRUE(length(path_res->waypoints.front().position - local_start) < 0.75f);
        STRATUM_EXPECT_TRUE(length(path_res->waypoints.back().position - local_goal) < 0.75f);

        // Continue walking crowd agent after rebase -> reaches goal cleanly!
        STRATUM_EXPECT_TRUE(sess.step_exact_ticks(300u).has_value());
        const WorldCoord3 ag_final = sess.local_to_world_coord(crowd.get_agent(*ah_res)->position);
        STRATUM_EXPECT_TRUE(ag_final.distance(WorldCoord3{8.0, 0.0, 8.0}) < 0.6);

        sess.set_crowd_manager(nullptr);
        sess.set_navmesh(nullptr);
        crowd.clear();
        navmesh.clear();
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_network_replication_precision_100km_and_corrupt_rejection) {
    // 1. Direct wire codec accuracy across +/-2km, +/-10km, +/-100km, +/-9500km
    const std::array<WorldCoord3, 5> coords{{
        WorldCoord3{2000.1234, 15.5678, -2000.9876},
        WorldCoord3{-10000.4321, 120.0012, 10000.8765},
        WorldCoord3{100000.37125, 500.12345, -100000.8195},
        WorldCoord3{-100000.0004, -500.25, 100000.9996},
        WorldCoord3{9500000.125, 2500.75, -9500000.375},
    }};
    for (const WorldCoord3& c : coords) {
        network::NetLwcEntityState tx{};
        tx.net_id = 77u;
        tx.world_position = c;
        tx.rotation = Quat::from_axis_angle(Vec3::unit_y(), 1.1f);
        tx.velocity = Float3{3.0f, -1.0f, 2.0f};
        tx.flags = network::NetEntityState::kFlagOwned;

        std::array<uint8_t, network::NetLwcEntityState::kWireSize> buf{};
        network::SpanWriter sw(buf);
        STRATUM_EXPECT_TRUE(network::write_lwc_entity_state(sw, tx).has_value());
        STRATUM_EXPECT_EQ(sw.offset(), network::NetLwcEntityState::kWireSize);

        network::ByteReader br(sw.written());
        network::NetLwcEntityState rx{};
        STRATUM_EXPECT_TRUE(network::read_lwc_entity_state(br, rx).has_value());
        STRATUM_EXPECT_EQ(rx.net_id, tx.net_id);
        STRATUM_EXPECT_TRUE(c.distance(rx.world_position) < 5e-4); // < 0.5 mm (actual < 0.015 mm!)
    }

    // 1b. Max sector size boundary (sector_size_m == kMaxSectorSizeMeters = 65536.0 -> 2^32 quantization steps!)
    {
        const std::array<WorldCoord3, 3> max_sec_coords{{
            WorldCoord3{65535.99999, 0.125, -65536.0001},
            WorldCoord3{100000.37125, 500.12345, -100000.8195},
            WorldCoord3{-9500000.25, 1234.5, 9500000.75},
        }};
        for (const WorldCoord3& c : max_sec_coords) {
            SectorQuantizedCoord q{};
            STRATUM_EXPECT_TRUE(encode_sector_quantized_coord(c, q, kMaxSectorSizeMeters).has_value());
            WorldCoord3 dec{};
            STRATUM_EXPECT_TRUE(decode_sector_quantized_coord(q, dec, kMaxSectorSizeMeters).has_value());
            STRATUM_EXPECT_TRUE(c.distance(dec) < 5e-4);
        }
    }

    // 2. Corrupt wire payload rejection (truncation, OOB sector, NaN vel, NaN/zero quat, reserved/non-unit packed quat)
    {
        // Truncated buffer
        std::array<uint8_t, 12> trunc{};
        network::ByteReader br(trunc);
        network::NetLwcEntityState rx{};
        STRATUM_EXPECT_FALSE(network::read_lwc_entity_state(br, rx).has_value());

        // Out-of-bounds sector (> 1e7 m)
        std::array<uint8_t, network::NetLwcEntityState::kWireSize> bad_sec{};
        network::SpanWriter sw(bad_sec);
        (void)sw.write_u32_le(1u);
        (void)sw.write_i32_le(99999999); // way beyond +/-1e7 m
        (void)sw.write_i32_le(0);
        (void)sw.write_i32_le(0);
        (void)sw.write_u32_le(0u);
        (void)sw.write_u32_le(0u);
        (void)sw.write_u32_le(0u);
        (void)sw.write_u64_le(network::pack_quat_smallest3(Quat::identity()));
        (void)sw.write_f32_le(0.0f);
        (void)sw.write_f32_le(0.0f);
        (void)sw.write_f32_le(0.0f);
        (void)sw.write_u16_le(0u);
        network::ByteReader br2(sw.written());
        STRATUM_EXPECT_FALSE(network::read_lwc_entity_state(br2, rx).has_value());

        // NaN velocity & NaN/zero rotation rejection on write
        network::NetLwcEntityState nan_tx{};
        nan_tx.world_position = WorldCoord3{100000.0, 0.0, -100000.0};
        nan_tx.velocity = Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        network::SpanWriter sw_nan(bad_sec);
        STRATUM_EXPECT_FALSE(network::write_lwc_entity_state(sw_nan, nan_tx).has_value());

        network::NetLwcEntityState nan_rot{};
        nan_rot.world_position = WorldCoord3{100000.0, 0.0, -100000.0};
        nan_rot.rotation = Quat(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f);
        network::SpanWriter sw_nrot(bad_sec);
        STRATUM_EXPECT_FALSE(network::write_lwc_entity_state(sw_nrot, nan_rot).has_value());

        network::NetLwcEntityState zero_rot{};
        zero_rot.world_position = WorldCoord3{100000.0, 0.0, -100000.0};
        zero_rot.rotation = Quat(0.0f, 0.0f, 0.0f, 0.0f);
        network::SpanWriter sw_zrot(bad_sec);
        STRATUM_EXPECT_FALSE(network::write_lwc_entity_state(sw_zrot, zero_rot).has_value());

        // Corrupt packed quaternion reserved top bits (bits 62..63 != 0) & non-unit sum_sq (> 1.01) on read
        auto check_bad_packed_quat = [&](uint64_t bad_q) {
            std::array<uint8_t, network::NetLwcEntityState::kWireSize> qbuf{};
            network::SpanWriter qsw(qbuf);
            (void)qsw.write_u32_le(1u);
            (void)qsw.write_i32_le(0);
            (void)qsw.write_i32_le(0);
            (void)qsw.write_i32_le(0);
            (void)qsw.write_u32_le(0u);
            (void)qsw.write_u32_le(0u);
            (void)qsw.write_u32_le(0u);
            (void)qsw.write_u64_le(bad_q);
            (void)qsw.write_f32_le(0.0f);
            (void)qsw.write_f32_le(0.0f);
            (void)qsw.write_f32_le(0.0f);
            (void)qsw.write_u16_le(0u);
            network::ByteReader qbr(qsw.written());
            STRATUM_EXPECT_FALSE(network::read_lwc_entity_state(qbr, rx).has_value());
        };
        check_bad_packed_quat(network::pack_quat_smallest3(Quat::identity()) | (1ULL << 62u));
        check_bad_packed_quat(0x0FFFFFFFFFFFFFFFULL); // all 3 smallest-3 components at +1/sqrt(2) -> sum_sq = 1.5 > 1.01
    }

    // 3. End-to-end ReplicationServer <-> ReplicationClient across DIFFERENT floating origins & sector sizes at +/-100 km,
    //    plus mid-session client floating-origin rebase across a delta SnapshotLwc & server OOB entity filtering!
    {
        auto hub = std::make_shared<network::LoopbackHub>();
        const network::NetAddress srv_addr = network::NetAddress::loopback_v4(16000);
        const network::NetAddress cli_addr = network::NetAddress::loopback_v4(16001);
        auto srv_tp = hub->create_endpoint(srv_addr);
        auto cli_tp = hub->create_endpoint(cli_addr);

        WorldOriginState srv_origin = make_world_origin_state(WorldOriginConfig{});
        srv_origin.origin_world_m = WorldCoord3{99840.0, 512.0, -99840.0};
        srv_origin.sector_size_m = 256.0; // Intentionally mismatched from client's 1024.0!
        srv_origin.sector_x = 195;
        srv_origin.sector_y = 1;
        srv_origin.sector_z = -195;

        // Client sits in an ADJACENT floating-origin sector (+512 m away on X) with different sector_size_m!
        WorldOriginState cli_origin = make_world_origin_state(WorldOriginConfig{});
        cli_origin.origin_world_m = WorldCoord3{100352.0, 512.0, -99840.0};
        cli_origin.sector_size_m = 1024.0;
        cli_origin.sector_x = 196;
        cli_origin.sector_y = 1;
        cli_origin.sector_z = -195;

        network::ReplicationServer::Config scfg{};
        scfg.use_lwc_wire_coords = true;
        scfg.default_view_radius = 2000.0f;
        network::ReplicationServer server(scfg);
        server.set_world_origin(srv_origin);

        network::ReplicationClient client(0.0);
        client.set_world_origin(cli_origin);

        ecs::World srv_world;
        const WorldCoord3 truth_world{100000.37125, 500.12345, -100000.8195};
        const ecs::Entity srv_ent = srv_world.create_entity();
        ecs::NetworkIdentityComponent nid{};
        nid.net_id = 101u;
        nid.replicated = true;
        nid.interest_radius = 2000.0f;
        srv_world.add_component(srv_ent, nid);
        ecs::TransformComponent stf{};
        stf.position = world_to_local(truth_world, srv_origin).to_float3();
        srv_world.add_component(srv_ent, stf);
        srv_world.add_component(srv_ent, ecs::WorldCoordComponent{truth_world});

        // Second entity that will move on later delta snapshot (while entity 101 stays unchanged!)
        const WorldCoord3 truth2_a{100010.0, 500.0, -99990.0};
        const ecs::Entity srv_ent2 = srv_world.create_entity();
        ecs::NetworkIdentityComponent nid2 = nid;
        nid2.net_id = 102u;
        srv_world.add_component(srv_ent2, nid2);
        ecs::TransformComponent stf2{};
        stf2.position = world_to_local(truth2_a, srv_origin).to_float3();
        srv_world.add_component(srv_ent2, stf2);
        srv_world.add_component(srv_ent2, ecs::WorldCoordComponent{truth2_a});

        // Bad out-of-bounds entity on server: must be filtered cleanly without corrupting snapshot packet!
        const ecs::Entity bad_ent = srv_world.create_entity();
        ecs::NetworkIdentityComponent nid_bad = nid;
        nid_bad.net_id = 999u;
        srv_world.add_component(bad_ent, nid_bad);
        ecs::TransformComponent btf{};
        btf.position = Float3{0.0f, 0.0f, 0.0f};
        srv_world.add_component(bad_ent, btf);
        srv_world.add_component(bad_ent, ecs::WorldCoordComponent{WorldCoord3{5.0e8, 0.0, 0.0}});

        STRATUM_EXPECT_TRUE(client.connect(srv_addr, 0.0, *cli_tp, Float3{0.0f, 0.0f, 0.0f}, 2000.0f).has_value());
        for (int step = 0; step < 6; ++step) {
            const double t = static_cast<double>(step) * 0.05;
            hub->set_time(t);
            server.tick(t, srv_world, *srv_tp);
            client.poll(t, *cli_tp);
        }
        STRATUM_EXPECT_TRUE(client.is_connected());
        STRATUM_EXPECT_TRUE(client.has_received_snapshot());
        STRATUM_EXPECT_TRUE(client.latest_authoritative_state(999u) == nullptr);

        const auto auth_wc = client.latest_authoritative_world_coord(101u);
        STRATUM_EXPECT_TRUE(auth_wc.has_value());
        if (auth_wc) {
            STRATUM_EXPECT_TRUE(truth_world.distance(*auth_wc) < 5e-4); // < 0.5 mm at 100 km!
        }

        // Now rebase the CLIENT floating origin by +512 m mid-session, move ONLY entity 102 on server,
        // and verify delta SnapshotLwc keeps UNCHANGED entity 101 exact in the NEW client origin!
        WorldOriginState cli_origin2 = cli_origin;
        cli_origin2.origin_world_m = cli_origin.origin_world_m + WorldCoord3{512.0, 0.0, -512.0};
        client.set_world_origin(cli_origin2);

        const WorldCoord3 truth2_b{100015.25, 500.5, -99985.75};
        srv_world.get<ecs::TransformComponent>(srv_ent2)->position = world_to_local(truth2_b, srv_origin).to_float3();
        srv_world.get<ecs::WorldCoordComponent>(srv_ent2)->position = truth2_b;
        for (int step = 6; step < 10; ++step) {
            const double t = static_cast<double>(step) * 0.05;
            hub->set_time(t);
            server.tick(t, srv_world, *srv_tp);
            client.poll(t, *cli_tp);
        }

        ecs::World cli_world;
        client.apply_to_world(1.0, cli_world);
        bool found_101 = false;
        bool found_102 = false;
        cli_world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
            [&](ecs::Entity, const ecs::NetworkIdentityComponent& cni, const ecs::TransformComponent& ctf) {
                if (cni.net_id == 101u) {
                    found_101 = true;
                    const WorldCoord3 reconstructed = local_to_world(Vec3(ctf.position), cli_origin2);
                    STRATUM_EXPECT_TRUE(truth_world.distance(reconstructed) < 5e-4);
                } else if (cni.net_id == 102u) {
                    found_102 = true;
                    const WorldCoord3 reconstructed = local_to_world(Vec3(ctf.position), cli_origin2);
                    STRATUM_EXPECT_TRUE(truth2_b.distance(reconstructed) < 5e-4);
                }
            });
        STRATUM_EXPECT_TRUE(found_101);
        STRATUM_EXPECT_TRUE(found_102);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_det2_save_load_100km_compat_and_corrupt_rejection) {
    // 1. Capture save at +/-100 km (with rebase_count == 2), verify binary & JSON roundtrip across 30/60/120/240 FPS
    {
        runtime::SimulationSession base;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        scfg.rng_seed = 90016ULL;
        STRATUM_EXPECT_TRUE(base.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(base.rebase_world_origin(WorldCoord3{51200.0, 0.0, -51200.0}).has_value());
        STRATUM_EXPECT_TRUE(base.rebase_world_origin(WorldCoord3{99840.0, 512.0, -99840.0}).has_value());
        STRATUM_EXPECT_EQ(base.world_origin().rebase_count, 2ULL);

        auto& w = base.world();
        const ecs::Entity e = w.create_entity();
        ecs::NameComponent nm{};
        nm.set_name("FarHero");
        w.add_component(e, nm);
        w.add_component(e, ecs::PersistentIdComponent{16ULL, 555ULL});
        ecs::TransformComponent tf{};
        tf.position = Float3{12.5f, 8.0f, -6.25f};
        w.add_component(e, tf);
        ecs::RigidBodyDescComponent rb{};
        rb.type = ecs::BodyType::Dynamic;
        rb.mass = 1.5f;
        rb.linear_velocity = Float3{1.2f, 0.5f, -0.8f};
        w.add_component(e, rb);
        ecs::ColliderDescComponent col{};
        col.shape = ecs::ShapeType::Box;
        col.half_extents = Float3{0.5f, 0.5f, 0.5f};
        w.add_component(e, col);
        base.set_has_scene(true);
        ecs::propagate_transforms(w);
        base.physics().sync_from_ecs(w);
        STRATUM_EXPECT_TRUE(base.step_exact_ticks(15u).has_value());

        auto cap_res = base.capture_save_data();
        STRATUM_EXPECT_TRUE(cap_res.has_value());
        STRATUM_EXPECT_TRUE(cap_res->meta.world_origin.has_value());
        STRATUM_EXPECT_NEAR(cap_res->meta.world_origin->origin_x, 99840.0, 1e-9);
        STRATUM_EXPECT_EQ(cap_res->meta.world_origin->rebase_count, 2ULL);

        auto bin = scene::serialize_save_binary(*cap_res);
        STRATUM_EXPECT_TRUE(bin.has_value());
        auto dec_bin = scene::deserialize_save_binary(*bin);
        STRATUM_EXPECT_TRUE(dec_bin.has_value());
        STRATUM_EXPECT_EQ(dec_bin->meta.world_origin, cap_res->meta.world_origin);

        auto jtxt = scene::serialize_save_json(*cap_res);
        STRATUM_EXPECT_TRUE(jtxt.has_value());
        auto dec_json = scene::deserialize_save_json(*jtxt);
        STRATUM_EXPECT_TRUE(dec_json.has_value());
        STRATUM_EXPECT_EQ(dec_json->meta.world_origin, cap_res->meta.world_origin);

        // Advance base session to tick 60 for golden hash
        STRATUM_EXPECT_TRUE(base.step_exact_ticks(45u).has_value());
        const uint64_t expected_hash = base.compute_simulation_state_hash();
        const WorldOriginState expected_origin = base.world_origin();
        base.shutdown();

        const uint32_t fps_rates[4] = {30u, 60u, 120u, 240u};
        for (uint32_t fps : fps_rates) {
            runtime::SimulationSession rsess;
            STRATUM_EXPECT_TRUE(rsess.init(scfg).has_value());
            rsess.set_has_scene(true);
            STRATUM_EXPECT_TRUE(rsess.apply_save_data((fps == 120u) ? *dec_json : *dec_bin).has_value());
            STRATUM_EXPECT_EQ(rsess.world_origin(), expected_origin);
            rsess.set_target_tick(60u);
            uint32_t guard = 0u;
            const float fdt = 1.0f / static_cast<float>(fps);
            while (!rsess.target_tick_reached() && guard < 1000u) {
                STRATUM_EXPECT_TRUE(rsess.step_frame_simulation(fdt).has_value());
                ++guard;
            }
            STRATUM_EXPECT_EQ(rsess.compute_simulation_state_hash(), expected_hash);
            rsess.shutdown();
        }

        // 2. Corrupt DET2 payloads (NaN, Inf, out-of-bounds, bad sector_size, unknown feature bit)
        {
            scene::SaveGameData bad_nan = *cap_res;
            bad_nan.meta.world_origin->origin_x = std::numeric_limits<double>::quiet_NaN();
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_nan).has_value());

            scene::SaveGameData bad_inf = *cap_res;
            bad_inf.meta.world_origin->origin_z = std::numeric_limits<double>::infinity();
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_inf).has_value());

            scene::SaveGameData bad_oob = *cap_res;
            bad_oob.meta.world_origin->origin_x = 1.0e9;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_oob).has_value());

            scene::SaveGameData bad_sz = *cap_res;
            bad_sz.meta.world_origin->sector_size_m = 0.0;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_sz).has_value());

            // Corrupt JSON save with out-of-bounds world_origin -> rejected!
            auto jparsed = scene::parse_json(*jtxt);
            STRATUM_EXPECT_TRUE(jparsed.has_value());
            if (jparsed) {
                auto* jmeta = jparsed->find("meta");
                auto* jwo = jmeta ? jmeta->find("world_origin") : nullptr;
                auto* jorig = jwo ? jwo->find("origin_world_m") : nullptr;
                if (jorig && jorig->is_array() && !jorig->array_val.empty()) {
                    jorig->array_val[0] = scene::JsonValue(5.0e8);
                    STRATUM_EXPECT_FALSE(scene::deserialize_save_json(scene::dump_json(*jparsed)).has_value());
                }
            }

            // Test BOTH unknown DET2 v3 feature bit (det2_ver == 3u intact!) AND unsupported det2_ver == 99u!
            auto rechecksum_and_expect_reject = [&](std::vector<uint8_t>& blob) {
                scene::SaveHeader hdr = cap_res->header;
                hdr.payload_bytes = static_cast<uint64_t>(blob.size() - scene::kSaveHeaderBytes);
                const uint64_t new_crc = scene::compute_save_checksum(
                    hdr, std::span<const uint8_t>(blob.data() + scene::kSaveHeaderBytes,
                                                  blob.size() - scene::kSaveHeaderBytes));
                for (int b = 0; b < 8; ++b) {
                    blob[24u + static_cast<size_t>(b)] = static_cast<uint8_t>((new_crc >> (b * 8)) & 0xFFu);
                }
                STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(blob).has_value());
            };

            size_t det2_off = 0u;
            for (size_t i = scene::kSaveHeaderBytes; i + 12u <= bin->size(); ++i) {
                if ((*bin)[i] == 'D' && (*bin)[i + 1] == 'E' &&
                    (*bin)[i + 2] == 'T' && (*bin)[i + 3] == '2') {
                    const uint32_t ver = static_cast<uint32_t>((*bin)[i + 4]) |
                                         (static_cast<uint32_t>((*bin)[i + 5]) << 8u);
                    STRATUM_EXPECT_EQ(ver, 3u);
                    det2_off = i;
                    break;
                }
            }
            STRATUM_EXPECT_TRUE(det2_off > 0u);

            // (a) Unknown DET2 v3 feature bit (bit 16) with det2_ver == 3u intact -> rejected!
            // Trailing SaveWorldOriginState is exactly 98 bytes (12 x 8B + 2 x 1B), preceded by u32 det2_feat_bits (0x02).
            constexpr size_t kWorldOriginPayloadBytes = 12u * 8u + 2u;
            STRATUM_EXPECT_TRUE(bin->size() > scene::kSaveHeaderBytes + kWorldOriginPayloadBytes + 4u);
            const size_t feat_off = bin->size() - kWorldOriginPayloadBytes - 4u;
            const uint32_t raw_feat = static_cast<uint32_t>((*bin)[feat_off]) |
                                      (static_cast<uint32_t>((*bin)[feat_off + 1u]) << 8u) |
                                      (static_cast<uint32_t>((*bin)[feat_off + 2u]) << 16u) |
                                      (static_cast<uint32_t>((*bin)[feat_off + 3u]) << 24u);
            STRATUM_EXPECT_EQ(raw_feat, 0x00000002u);
            std::vector<uint8_t> tampered_feat = *bin;
            tampered_feat[feat_off + 2u] |= 0x01u;
            rechecksum_and_expect_reject(tampered_feat);

            // (b) Unsupported det2_ver == 99u -> rejected!
            std::vector<uint8_t> tampered_ver = *bin;
            tampered_ver[det2_off + 4u] = 99u;
            rechecksum_and_expect_reject(tampered_ver);

            // (c) Live-world transactional rollback: corrupt WorldOriginState save rejected with ZERO live mutation!
            runtime::SimulationSession live_sess;
            STRATUM_EXPECT_TRUE(live_sess.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(live_sess.rebase_world_origin(WorldCoord3{1024.0, 0.0, -1024.0}).has_value());
            auto& lw = live_sess.world();
            const ecs::Entity le = lw.create_entity();
            ecs::NameComponent lnm{};
            lnm.set_name("LiveHero");
            lw.add_component(le, lnm);
            lw.add_component(le, ecs::PersistentIdComponent{16ULL, 888ULL});
            ecs::TransformComponent ltf{};
            ltf.position = Float3{4.0f, 3.0f, -2.0f};
            lw.add_component(le, ltf);
            live_sess.set_has_scene(true);
            ecs::propagate_transforms(lw);
            const WorldOriginState live_origin_before = live_sess.world_origin();
            const uint64_t live_hash_before = live_sess.compute_simulation_state_hash();

            STRATUM_EXPECT_FALSE(live_sess.apply_save_data(bad_nan).has_value());
            STRATUM_EXPECT_FALSE(live_sess.apply_save_data(bad_oob).has_value());
            STRATUM_EXPECT_EQ(live_sess.world_origin(), live_origin_before);
            STRATUM_EXPECT_EQ(live_sess.compute_simulation_state_hash(), live_hash_before);
            STRATUM_EXPECT_NEAR(lw.get<ecs::TransformComponent>(le)->position.x, 4.0f, 1e-6f);
            live_sess.shutdown();
        }

        // 3. Pre-Rank-16 backward compatibility: default-origin save omits DET2 v3 world_origin cleanly
        {
            runtime::SimulationSession leg;
            STRATUM_EXPECT_TRUE(leg.init(scfg).has_value());
            leg.set_has_scene(true);
            auto lcap = leg.capture_save_data();
            STRATUM_EXPECT_TRUE(lcap.has_value());
            STRATUM_EXPECT_FALSE(lcap->meta.world_origin.has_value());
            auto lbin = scene::serialize_save_binary(*lcap);
            STRATUM_EXPECT_TRUE(lbin.has_value());
            auto ldec = scene::deserialize_save_binary(*lbin);
            STRATUM_EXPECT_TRUE(ldec.has_value());
            STRATUM_EXPECT_FALSE(ldec->meta.world_origin.has_value());
            leg.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_pcg_4x4km_world_traversal_multi_rebase_streaming) {
    TempDirGuard tmp("lwc_pcg_4x4km");
    {
        // Rank 15 4x4 km (16-cell 4x4 grid) PCG world with fast sanitizer-friendly grid resolution
        world::PcgEnvironmentSpec spec = world::make_pcg_preset_4x4km(42015ULL);
        spec.resolution = 129u;
        spec.erosion.hydraulic_droplets = 4000u;
        spec.erosion.thermal_iterations = 6u;
        for (auto& r : spec.scatter_rules) {
            r.max_instances = std::min(r.max_instances, 400u);
        }

        auto env_res = world::generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;

        auto bake_res = world::bake_pcg_streaming_cells(*env_res, tmp.path / "pcg_4x4km");
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 16u);

        runtime::SimulationSession sess;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ui = false;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        WorldOriginConfig woc{};
        woc.sector_size_m = 512.0;
        woc.rebase_threshold_m = 512.0;
        STRATUM_EXPECT_TRUE(sess.set_world_origin_config(woc).has_value());

        runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        wcfg.max_commits_per_frame_override = 4u;
        STRATUM_EXPECT_TRUE(sess.load_world_partition(bake_res->partition_manifest_path, wcfg).has_value());

        // Spawn a tracked player physics capsule/box traversing diagonally across +/-1.8 km (~5 km path!)
        const WorldCoord3 start_world{-1800.0, 220.0, -1800.0};
        const WorldCoord3 end_world{1800.0, 220.0, 1800.0};
        STRATUM_EXPECT_TRUE(sess.rebase_world_origin(
            sector_to_origin_world(world_to_sector(start_world, 512.0), 512.0)).has_value());

        const ecs::Entity player = sess.world().create_entity();
        ecs::NameComponent pnm{};
        pnm.set_name("TraversalPlayer");
        sess.world().add_component(player, pnm);
        ecs::TransformComponent ptf{};
        ptf.position = sess.world_to_local_coord(start_world).to_float3();
        sess.world().add_component(player, ptf);
        ecs::propagate_transforms(sess.world());

        // Initial stream at start_world
        sess.world_streamer()->set_primary_source(Vec3(sess.world().get<ecs::TransformComponent>(player)->position));
        STRATUM_EXPECT_TRUE(sess.world_streamer()->update().has_value());
        STRATUM_EXPECT_TRUE(sess.world_streamer()->flush_pending(true).has_value());
        STRATUM_EXPECT_TRUE(sess.world_streamer()->stats().loaded_cells >= 1u);

        uint32_t rebase_events_seen = 0u;
        uint64_t spurious_unloads_on_rebase = 0ULL;
        constexpr uint32_t kSteps = 24u;
        for (uint32_t step = 1u; step <= kSteps; ++step) {
            const double t = static_cast<double>(step) / static_cast<double>(kSteps);
            const WorldCoord3 target_world = start_world + (end_world - start_world) * t;

            // Move player in current local space
            auto* tf = sess.world().get<ecs::TransformComponent>(player);
            tf->position = sess.world_to_local_coord(target_world).to_float3();
            tf->dirty = true;
            ecs::propagate_transforms(sess.world());

            // Update streamer BEFORE rebase so cell set matches target_world
            sess.world_streamer()->set_primary_source(Vec3(tf->position));
            STRATUM_EXPECT_TRUE(sess.world_streamer()->update().has_value());
            STRATUM_EXPECT_TRUE(sess.world_streamer()->flush_pending(true).has_value());
            const uint64_t unloads_before = sess.world_streamer()->stats().total_cells_unloaded;
            const auto loaded_before = sess.world_streamer()->loaded_cell_coords();

            // Trigger automatic floating-origin rebase if threshold exceeded
            WorldOriginRebaseEvent rev{};
            auto mres = sess.maybe_rebase_world_origin(Vec3(tf->position), &rev);
            STRATUM_EXPECT_TRUE(mres.has_value());
            if (*mres) {
                ++rebase_events_seen;
                // Re-update streamer immediately after rebase (at exact same true world pos!):
                // ZERO cells may spuriously unload or reload!
                STRATUM_EXPECT_TRUE(sess.world_streamer()->update().has_value());
                const uint64_t unloads_after = sess.world_streamer()->stats().total_cells_unloaded;
                spurious_unloads_on_rebase += (unloads_after - unloads_before);
                STRATUM_EXPECT_EQ(sess.world_streamer()->loaded_cell_coords(), loaded_before);
            }

            // Step physics & verify exact world-coordinate tracking!
            STRATUM_EXPECT_TRUE(sess.step_exact_ticks(2u).has_value());
            const WorldCoord3 tracked_world = sess.local_to_world_coord(
                Vec3(sess.world().get<ecs::TransformComponent>(player)->position));
            STRATUM_EXPECT_TRUE(tracked_world.distance(target_world) < 1e-3);
        }

        STRATUM_EXPECT_TRUE(rebase_events_seen >= 5u);
        STRATUM_EXPECT_EQ(spurious_unloads_on_rebase, 0ULL);
        STRATUM_EXPECT_EQ(sess.world_streamer()->stats().failed_cells, 0u);
        STRATUM_EXPECT_TRUE(sess.world_streamer()->stats().total_cells_committed >= 6u);
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lwc_cli_validate_lwc_positive_and_negative_json) {
#if defined(STRATUM_CLI_PATH)
    // 1. Positive pure-CPU JSON gate
    {
        const CliRunResult r = run_cli_capture_stdout({
            "validate-lwc", "--backend", "cpu", "--distances", "0,2000,10000,100000", "--json"
        });
        STRATUM_EXPECT_EQ(r.exit_code, 0);
        auto jres = scene::parse_json(r.stdout_text);
        STRATUM_EXPECT_TRUE(jres.has_value());
        if (jres) {
            STRATUM_EXPECT_TRUE(jres->find("ok") && jres->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(jres->find("passed") && jres->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(jres->find("det2_save_parity_ok") && jres->find("det2_save_parity_ok")->bool_val);
            STRATUM_EXPECT_TRUE(jres->find("live_bytes") && jres->find("live_bytes")->number_val == 0.0);
            const auto* dists = jres->find("distances");
            STRATUM_EXPECT_TRUE(dists && dists->is_array() && dists->array_val.size() == 4u);
        }
    }

    // 2. Negative JSON gates (out-of-bounds distance, NaN, conflicting flags, unknown flag)
    {
        const CliRunResult r_oob = run_cli_capture_stdout({
            "validate-lwc", "--backend", "cpu", "--distances", "0,999999999", "--json"
        });
        STRATUM_EXPECT_TRUE(r_oob.exit_code != 0);
        auto j_oob = scene::parse_json(r_oob.stdout_text);
        STRATUM_EXPECT_TRUE(j_oob.has_value());
        if (j_oob) {
            STRATUM_EXPECT_TRUE(j_oob->find("ok") && !j_oob->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(j_oob->find("error_code") && j_oob->find("error_code")->string_val == "out_of_bounds");
        }

        const CliRunResult r_nan = run_cli_capture_stdout({
            "validate-lwc", "--backend", "cpu", "--distances", "nan", "--json"
        });
        STRATUM_EXPECT_TRUE(r_nan.exit_code != 0);
        auto j_nan = scene::parse_json(r_nan.stdout_text);
        STRATUM_EXPECT_TRUE(j_nan.has_value() && j_nan->find("ok") && !j_nan->find("ok")->bool_val);

        const CliRunResult r_conf = run_cli_capture_stdout({
            "validate-lwc", "--backend", "cpu", "--gpu", "1", "--json"
        });
        STRATUM_EXPECT_TRUE(r_conf.exit_code != 0);
        auto j_conf = scene::parse_json(r_conf.stdout_text);
        STRATUM_EXPECT_TRUE(j_conf.has_value() && j_conf->find("ok") && !j_conf->find("ok")->bool_val);

        const CliRunResult r_unk = run_cli_capture_stdout({
            "validate-lwc", "--bogus-flag", "--json"
        });
        STRATUM_EXPECT_TRUE(r_unk.exit_code != 0);
        auto j_unk = scene::parse_json(r_unk.stdout_text);
        STRATUM_EXPECT_TRUE(j_unk.has_value() && j_unk->find("ok") && !j_unk->find("ok")->bool_val);
    }
#endif
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_large_world_coords_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
