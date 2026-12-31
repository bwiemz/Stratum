#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/runtime/gameplay_debugger.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

std::atomic<uint64_t> g_dbg_work_seq{0ULL};

// NVMe-backed work directory inside the build tree (NEVER /tmp tmpfs), cleaned up on exit.
struct NvmeScratchDir {
    fs::path path;
    explicit NvmeScratchDir(std::string_view tag) {
        const uint64_t id = g_dbg_work_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = fs::path(STRATUM_BINARY_DIR) /
               ("_gameplay_debugger_cpu_" + std::string(tag) + "_" +
                std::to_string(core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeScratchDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Builds a compact, deterministic gameplay test scene (Ground + Hero + GrappleOrb + TargetDrone + GoalTrigger)
scene::SceneDocument make_debug_arena_scene() {
    scene::SceneDocument doc{};
    doc.name = "DebugArena";
    doc.settings.gravity = Float3{0.0f, -9.81f, 0.0f};

    // Static Ground
    {
        scene::SceneEntity e{};
        e.name = "Ground";
        e.pos = Float3{0.0f, -0.5f, 0.0f};
        e.scale = Float3{40.0f, 1.0f, 40.0f};
        e.physics = scene::ScenePhysics{};
        e.physics->body = ecs::BodyType::Static;
        e.physics->shape = ecs::ShapeType::Box;
        e.physics->half_extents = Float3{20.0f, 0.5f, 20.0f};
        doc.entities.push_back(std::move(e));
    }

    // Dynamic Hero body
    {
        scene::SceneEntity e{};
        e.name = "Hero";
        e.pos = Float3{-4.0f, 0.6f, 0.0f};
        e.physics = scene::ScenePhysics{};
        e.physics->body = ecs::BodyType::Dynamic;
        e.physics->shape = ecs::ShapeType::Box;
        e.physics->half_extents = Float3{0.4f, 0.5f, 0.4f};
        e.physics->mass = 1.0f;
        e.physics->linear_damping = 0.25f;
        doc.entities.push_back(std::move(e));
    }

    // Dynamic GrappleOrb body
    {
        scene::SceneEntity e{};
        e.name = "GrappleOrb";
        e.pos = Float3{0.0f, 1.0f, 0.0f};
        e.physics = scene::ScenePhysics{};
        e.physics->body = ecs::BodyType::Dynamic;
        e.physics->shape = ecs::ShapeType::Sphere;
        e.physics->radius = 0.35f;
        e.physics->mass = 1.0f;
        doc.entities.push_back(std::move(e));
    }

    // Trigger zone at X = +3.5
    {
        scene::SceneEntity e{};
        e.name = "GrappleTrigger";
        e.pos = Float3{3.5f, 1.0f, 0.0f};
        e.physics = scene::ScenePhysics{};
        e.physics->body = ecs::BodyType::Static;
        e.physics->shape = ecs::ShapeType::Box;
        e.physics->half_extents = Float3{0.9f, 1.5f, 1.5f};
        e.physics->is_trigger = true;
        doc.entities.push_back(std::move(e));
    }

    return doc;
}

struct ArenaRunOutput {
    bool victory = false;
    uint64_t final_hash = 0ULL;
    runtime::GameplayTrace trace{};
    runtime::ReplayData replay{};
};

ArenaRunOutput run_grapple_fault_scenario(const scene::SceneDocument& doc,
                                          bool enable_debugger,
                                          bool drop_input_tick_68,
                                          bool record_replay) {
    ArenaRunOutput out{};
    runtime::SimulationSession sess;
    runtime::SimulationSessionConfig scfg{};
    scfg.enable_audio = false;
    scfg.enable_animation = false;
    scfg.enable_ai = false;
    scfg.enable_scripts = false;
    scfg.enable_particles = false;
    scfg.enable_cloth_hair = false;
    scfg.enable_ui = false;
    scfg.auto_step_character_controllers = false;
    scfg.rng_seed = 0xD3B60019ULL;

    STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());
    STRATUM_EXPECT_TRUE(sess.load_scene_document(doc, {}, false).has_value());
    if (enable_debugger) {
        runtime::GameplayDebuggerConfig dcfg{};
        dcfg.enabled = true;
        dcfg.event_ring_capacity = 4096u;
        dcfg.checkpoint_capacity = 512u;
        dcfg.checkpoint_interval = 1u;
        STRATUM_EXPECT_TRUE(sess.configure_gameplay_debugger(dcfg).has_value());
        sess.gameplay_debugger().set_session_info(
            "GrappleFaultArena", doc.name, sess.active_scene_hash(), sess.rng_seed(), sess.clock().fixed_dt());
    }

    runtime::ReplayRecorder recorder;
    if (record_replay) {
        STRATUM_EXPECT_TRUE(sess.start_replay_recording(&recorder, 1u).has_value());
    }

    const ecs::Entity hero_ent = sess.entity_map().entities.at("Hero");
    const ecs::Entity orb_ent = sess.entity_map().entities.at("GrappleOrb");
    const ecs::Entity trig_ent = sess.entity_map().entities.at("GrappleTrigger");

    bool orb_launched = false;
    bool trigger_reached = false;

    sess.set_before_fixed_tick_callback([&](uint64_t tick, float) {
        const bool move_right = (tick >= 10ULL && tick <= 50ULL);
        const bool fire_grapple = (!drop_input_tick_68 && tick == 68ULL);
        sess.input().inject_action(platform::ActionId::MoveRight, move_right);
        sess.input().inject_action(platform::ActionId::Jump, fire_grapple);
    });

    runtime::SimulationStepCallbacks cbs{};
    cbs.on_fixed_update = [&](float) {
        if (sess.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
            if (const auto* rb = sess.world().get<ecs::RigidBodyDescComponent>(hero_ent);
                rb && sess.physics().is_valid_body(rb->body_handle)) {
                sess.physics().wake_body(rb->body_handle);
                sess.physics().set_linear_velocity(rb->body_handle, Vec3(3.0f, 0.0f, 0.0f));
            }
        }
        if (!orb_launched &&
            (sess.input_buffer().just_pressed(platform::ActionId::Jump) ||
             sess.input_buffer().is_pressed(platform::ActionId::Jump))) {
            orb_launched = true;
            if (const auto* rb = sess.world().get<ecs::RigidBodyDescComponent>(orb_ent);
                rb && sess.physics().is_valid_body(rb->body_handle)) {
                sess.physics().wake_body(rb->body_handle);
                sess.physics().set_linear_velocity(rb->body_handle, Vec3(14.0f, 1.0f, 0.0f));
            }
        }
    };
    cbs.on_post_physics = [&](float) {
        if (!trigger_reached) {
            if (const auto* tf = sess.world().get<ecs::TransformComponent>(orb_ent)) {
                if (tf->position.x >= 2.6f) {
                    trigger_reached = true;
                    if (sess.is_gameplay_debugger_enabled()) {
                        (void)sess.record_gameplay_event(
                            runtime::GameplayEventCategory::CombatHit,
                            orb_ent,
                            "grapple_target_hit",
                            "GrappleOrb hit GrappleTrigger target",
                            100.0f,
                            trig_ent,
                            Vec3(tf->position));
                    }
                }
            }
        }
    };

    auto sres = sess.step_exact_ticks(180u, cbs);
    STRATUM_EXPECT_TRUE(sres.has_value());

    out.victory = trigger_reached;
    out.final_hash = sess.compute_simulation_state_hash();

    if (record_replay) {
        recorder.finish();
        out.replay = recorder.data();
        sess.set_replay_recorder(nullptr);
    }

    if (enable_debugger) {
        if (!out.victory) {
            (void)sess.record_gameplay_event(
                runtime::GameplayEventCategory::AssertionFailure,
                hero_ent,
                "defeat:grapple_target_missed",
                "Target was not hit before tick 180",
                0.0f,
                trig_ent);
        }
        sess.gameplay_debugger().set_outcome(out.victory, out.victory ? "victory" : "defeat");
        out.trace = sess.export_gameplay_trace();
    }

    sess.shutdown();
    return out;
}

} // namespace

// ============================================================================
// Test 1: Zero-Overhead When Disabled & Bit-Exact Determinism Parity
// ============================================================================

STRATUM_TEST(gameplay_debugger_zero_overhead_and_determinism_parity) {
    const scene::SceneDocument doc = make_debug_arena_scene();

    // 1. Default disabled session: zero recorded events/checkpoints, record_gameplay_event returns 0
    const ArenaRunOutput disabled_run = run_grapple_fault_scenario(doc, false, false, false);
    STRATUM_EXPECT_TRUE(disabled_run.victory);

    // 2. Enabled session on exact same scenario -> bit-exact final state hash parity!
    const ArenaRunOutput enabled_run = run_grapple_fault_scenario(doc, true, false, false);
    STRATUM_EXPECT_TRUE(enabled_run.victory);
    STRATUM_EXPECT_EQ(enabled_run.final_hash, disabled_run.final_hash);
    STRATUM_EXPECT_EQ(enabled_run.trace.meta.total_ticks, 180ULL);
    STRATUM_EXPECT_EQ(enabled_run.trace.meta.final_state_hash, disabled_run.final_hash);
    STRATUM_EXPECT_EQ(enabled_run.trace.checkpoints.size(), 180u);
    STRATUM_EXPECT_TRUE(!enabled_run.trace.events.empty());

    // Confirm disabled SimulationSession allocates/records zero events when explicitly called
    {
        runtime::SimulationSession sess;
        STRATUM_EXPECT_TRUE(sess.init().has_value());
        STRATUM_EXPECT_FALSE(sess.is_gameplay_debugger_enabled());
        STRATUM_EXPECT_EQ(sess.record_gameplay_event_named(
            runtime::GameplayEventCategory::Custom, "Hero", "ignored", "disabled"), 0ULL);
        STRATUM_EXPECT_EQ(sess.gameplay_debugger().event_ring().size(), 0u);
        STRATUM_EXPECT_EQ(sess.gameplay_debugger().event_ring().total_recorded(), 0ULL);
        STRATUM_EXPECT_EQ(sess.gameplay_debugger().checkpoint_count(), 0u);
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 2: Bounded Ring-Buffer Eviction & Strict `.sttrace` Codec Negative Tests
// ============================================================================

STRATUM_TEST(gameplay_debugger_ring_eviction_and_strict_json_codec) {
    // 1. Bounded ring buffer eviction & O(1) seq lookup
    runtime::GameplayEventRing ring;
    STRATUM_EXPECT_FALSE(ring.configure(0u).has_value());
    STRATUM_EXPECT_FALSE(ring.configure(runtime::kMaxEventRingCapacity + 1u).has_value());
    STRATUM_EXPECT_TRUE(ring.configure(8u).has_value());
    STRATUM_EXPECT_EQ(ring.capacity(), 8u);
    STRATUM_EXPECT_TRUE(ring.empty());

    for (uint64_t i = 1ULL; i <= 25ULL; ++i) {
        runtime::GameplayEvent ev{};
        ev.fixed_tick = i * 2ULL;
        ev.category = runtime::GameplayEventCategory::Input;
        ev.entity_name = "Hero";
        ev.state_tag = "ev_" + std::to_string(i);
        ev.value_f32 = static_cast<float>(i);
        const uint64_t seq = ring.push(std::move(ev));
        STRATUM_EXPECT_EQ(seq, i);
    }
    STRATUM_EXPECT_EQ(ring.size(), 8u);
    STRATUM_EXPECT_EQ(ring.total_recorded(), 25ULL);
    STRATUM_EXPECT_EQ(ring.evicted_count(), 17ULL);
    STRATUM_EXPECT_TRUE(ring.find_by_seq(0ULL) == nullptr);
    STRATUM_EXPECT_TRUE(ring.find_by_seq(17ULL) == nullptr);
    STRATUM_EXPECT_TRUE(ring.find_by_seq(18ULL) != nullptr);
    STRATUM_EXPECT_TRUE(ring.find_by_seq(25ULL) != nullptr);
    STRATUM_EXPECT_TRUE(ring.find_by_seq(26ULL) == nullptr);
    const auto ordered = ring.ordered_events();
    STRATUM_EXPECT_EQ(ordered.size(), 8u);
    for (size_t i = 0u; i < ordered.size(); ++i) {
        STRATUM_EXPECT_EQ(ordered[i].seq, 18ULL + static_cast<uint64_t>(i));
    }

    // 2. Round-trip `.sttrace` serialization & strict parse
    runtime::GameplayTrace trace{};
    trace.meta.schema_version = runtime::kGameplayTraceSchemaVersion;
    trace.meta.session_name = "CodecTest";
    trace.meta.scene_name = "Arena";
    trace.meta.scene_hash = 0x1122334455667788ULL;
    trace.meta.rng_seed = 0xAABBCCDDEEFF0011ULL;
    trace.meta.fixed_dt = 1.0 / 60.0;
    trace.meta.total_ticks = 50ULL;
    trace.meta.final_state_hash = 0xDEADBEEFCAFEBABEULL;
    trace.meta.total_events_recorded = 25ULL;
    trace.meta.evicted_events = 17ULL;
    trace.meta.completed = true;
    trace.meta.outcome_tag = "victory";
    trace.events = ordered;

    runtime::TickCheckpoint cp{};
    cp.tick = 50ULL;
    cp.sim_time = 50.0 / 60.0;
    cp.state_hash = 0xDEADBEEFCAFEBABEULL;
    cp.entities.push_back(runtime::EntityCheckpointSample{
        .entity_id = 0x0000000100000002ULL,
        .entity_name = "Hero",
        .world_pos = WorldCoord3{100250.5, 2.25, -40000.75},
        .velocity = Float3{1.5f, 0.0f, -0.5f},
        .state_tag = "anim:Run"
    });
    trace.checkpoints.push_back(cp);

    const std::string json = runtime::serialize_gameplay_trace_json(trace, true);
    auto parsed = runtime::parse_gameplay_trace_json(json);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (parsed) {
        STRATUM_EXPECT_EQ(parsed->meta.scene_hash, trace.meta.scene_hash);
        STRATUM_EXPECT_EQ(parsed->meta.rng_seed, trace.meta.rng_seed);
        STRATUM_EXPECT_EQ(parsed->meta.final_state_hash, trace.meta.final_state_hash);
        STRATUM_EXPECT_EQ(parsed->events.size(), trace.events.size());
        STRATUM_EXPECT_EQ(parsed->checkpoints.size(), 1u);
        STRATUM_EXPECT_TRUE(std::abs(parsed->checkpoints[0].entities[0].world_pos.x - 100250.5) < 1e-6);
    }

    // 2b. Exact uint64_t >= 100,000 and > 2^53 round-trip (NO scientific notation 1e+05!)
    {
        runtime::GameplayTrace big_t{};
        big_t.meta.schema_version = runtime::kGameplayTraceSchemaVersion;
        big_t.meta.session_name = "LargeUint64RoundTrip";
        big_t.meta.scene_name = "LongSoak";
        big_t.meta.scene_hash = 0xFEDCBA9876543210ULL;
        big_t.meta.rng_seed = 0x0123456789ABCDEFULL;
        big_t.meta.fixed_dt = 1.0 / 60.0;
        big_t.meta.total_ticks = 100000ULL;
        big_t.meta.final_state_hash = 0xCAFEBABE12345678ULL;
        big_t.meta.total_events_recorded = 9007199254740993ULL; // 2^53 + 1
        big_t.meta.evicted_events = 1000000ULL;
        big_t.meta.evicted_checkpoints = 250000ULL;
        big_t.meta.completed = true;
        big_t.meta.outcome_tag = "victory";

        runtime::TickCheckpoint big_cp{};
        big_cp.tick = 100000ULL;
        big_cp.sim_time = 100000.0 / 60.0;
        big_cp.state_hash = 0xCAFEBABE12345678ULL;
        big_cp.entities.push_back(runtime::EntityCheckpointSample{
            .entity_id = 42ULL,
            .entity_name = "Hero",
            .world_pos = WorldCoord3{100000.0, 2.5, -100000.0},
            .velocity = Float3{1.0f, 0.0f, 0.0f},
            .state_tag = "active"
        });
        big_t.checkpoints.push_back(std::move(big_cp));

        runtime::GameplayEvent big_ev{};
        big_ev.seq = 1000000ULL;
        big_ev.fixed_tick = 100000ULL;
        big_ev.category = runtime::GameplayEventCategory::Input;
        big_ev.entity_name = "Input";
        big_ev.state_tag = "action:Jump:pressed";
        big_ev.detail = "Long session input";
        big_t.events.push_back(std::move(big_ev));

        const std::string big_json = runtime::serialize_gameplay_trace_json(big_t, true);
        STRATUM_EXPECT_TRUE(big_json.find("\"total_ticks\": 100000") != std::string::npos);
        STRATUM_EXPECT_TRUE(big_json.find("\"seq\": 1000000") != std::string::npos);
        STRATUM_EXPECT_TRUE(big_json.find("9007199254740993") != std::string::npos);
        STRATUM_EXPECT_TRUE(big_json.find("1e+05") == std::string::npos);

        auto big_parsed = runtime::parse_gameplay_trace_json(big_json);
        STRATUM_EXPECT_TRUE(big_parsed.has_value());
        if (big_parsed) {
            STRATUM_EXPECT_EQ(big_parsed->meta.total_ticks, 100000ULL);
            STRATUM_EXPECT_EQ(big_parsed->meta.total_events_recorded, 9007199254740993ULL);
            STRATUM_EXPECT_EQ(big_parsed->meta.evicted_events, 1000000ULL);
            STRATUM_EXPECT_EQ(big_parsed->meta.evicted_checkpoints, 250000ULL);
            STRATUM_EXPECT_EQ(big_parsed->checkpoints[0].tick, 100000ULL);
            STRATUM_EXPECT_EQ(big_parsed->events[0].seq, 1000000ULL);
            STRATUM_EXPECT_EQ(big_parsed->events[0].fixed_tick, 100000ULL);
        }
    }

    // 2c. validate_gameplay_trace string-length, control-char & non-empty entity_name parity
    {
        runtime::GameplayTrace bad_s = trace;
        bad_s.meta.session_name = std::string(runtime::kMaxEventStringBytes + 1u, 'x');
        STRATUM_EXPECT_FALSE(runtime::validate_gameplay_trace(bad_s).has_value());

        bad_s = trace;
        bad_s.events[0].detail = "bad\x07" "ctrl";
        STRATUM_EXPECT_FALSE(runtime::validate_gameplay_trace(bad_s).has_value());

        bad_s = trace;
        bad_s.checkpoints[0].entities[0].entity_name.clear();
        STRATUM_EXPECT_FALSE(runtime::validate_gameplay_trace(bad_s).has_value());
    }

    // 3. Strict negative `.sttrace` parser checks (unknown/duplicate keys, 1e100/1e20 UBSan overflows, NaN, OOM)
    const std::vector<std::string> bad_payloads = {
        // Unknown root key
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[],"bogus_key":123})",
        // Duplicate root key
        R"({"schema_version":1,"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[]})",
        // Duplicate key in event
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"seq":2,"fixed_tick":1,"category":"Input"}]})",
        // Unknown key in metadata
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1","extra":true},"checkpoints":[],"events":[]})",
        // Unknown event category
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"BogusCat"}]})",
        // UBSan float overflow 1e100 in value_f32
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Input","value_f32":1e100}]})",
        // UBSan float overflow 1e20 in value_f32
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Input","value_f32":1e20}]})",
        // UBSan world_pos overflow 1e100
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Input","world_pos":[1e100,0,0]}]})",
        // NaN literal (invalid JSON)
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Input","value_f32":NaN}]})",
        // Infinity literal
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Input","value_f32":Infinity}]})",
        // Unsupported schema_version
        R"({"schema_version":99,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[]})",
        // Huge tick exponent 1e20
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1e20,"final_state_hash":"0x1"},"checkpoints":[],"events":[]})",
        // Wrong type for checkpoints
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":{},"events":[]})",
        // Trailing garbage
        R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[]} trailing)"
    };
    for (const std::string& bad : bad_payloads) {
        auto r = runtime::parse_gameplay_trace_json(bad);
        STRATUM_EXPECT_FALSE(r.has_value());
    }

    // OOM string length cap rejection
    {
        std::string huge_detail(runtime::kMaxEventStringBytes + 32u, 'a');
        std::string bad_oom =
            R"({"schema_version":1,"metadata":{"fixed_dt":0.0166667,"total_ticks":1,"final_state_hash":"0x1"},"checkpoints":[],"events":[{"seq":1,"fixed_tick":1,"category":"Custom","detail":")" +
            huge_detail + R"("}]})";
        STRATUM_EXPECT_FALSE(runtime::parse_gameplay_trace_json(bad_oom).has_value());
    }

    ring.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 3: Fault-Injection Diff, Backward `why_failed`, & Deterministic Repro Bundle
// ============================================================================

STRATUM_TEST(gameplay_debugger_fault_injection_diff_why_failed_and_repro_bundle) {
    NvmeScratchDir work("repro");
    const scene::SceneDocument doc = make_debug_arena_scene();

    // Clean winning trace vs fault-injected failing trace (missed Jump/grapple input at tick 68 -> defeat at tick 180)
    const ArenaRunOutput expected_run = run_grapple_fault_scenario(doc, true, false, false);
    const ArenaRunOutput failing_run = run_grapple_fault_scenario(doc, true, true, true);

    STRATUM_EXPECT_TRUE(expected_run.victory);
    STRATUM_EXPECT_FALSE(failing_run.victory);
    STRATUM_EXPECT_NE(expected_run.final_hash, failing_run.final_hash);

    // 1. Automatic Divergence Diff must pinpoint exact tick 68!
    const runtime::TraceDivergenceDiff diff =
        runtime::diff_gameplay_traces(expected_run.trace, failing_run.trace);
    STRATUM_EXPECT_FALSE(diff.identical);
    STRATUM_EXPECT_TRUE(diff.has_divergence);
    STRATUM_EXPECT_EQ(diff.first_divergent_tick, 68ULL);
    STRATUM_EXPECT_TRUE(diff.total_missing_events >= 2ULL); // Missing Jump input + missing CombatHit!
    STRATUM_EXPECT_FALSE(diff.event_divergences.empty());
    STRATUM_EXPECT_FALSE(diff.entity_deltas.empty());

    // Identical self-diff must report identical == true
    const runtime::TraceDivergenceDiff self_diff =
        runtime::diff_gameplay_traces(expected_run.trace, expected_run.trace);
    STRATUM_EXPECT_TRUE(self_diff.identical);
    STRATUM_EXPECT_FALSE(self_diff.has_divergence);

    // 2. Automated Backward Root-Cause Analysis (`analyze_why_failed`) with baseline
    const runtime::CausalAnalysisResult why_with_base =
        runtime::analyze_why_failed(failing_run.trace, &expected_run.trace);
    STRATUM_EXPECT_TRUE(why_with_base.failure_detected);
    STRATUM_EXPECT_TRUE(why_with_base.used_baseline_diff);
    STRATUM_EXPECT_EQ(why_with_base.failure_tick, 180ULL);
    STRATUM_EXPECT_TRUE(why_with_base.first_divergent_tick.has_value() &&
                        *why_with_base.first_divergent_tick == 68ULL);
    STRATUM_EXPECT_FALSE(why_with_base.hypotheses.empty());
    if (!why_with_base.hypotheses.empty()) {
        const auto& top = why_with_base.hypotheses.front();
        STRATUM_EXPECT_EQ(top.rank, 1u);
        STRATUM_EXPECT_EQ(top.tick, 68ULL);
        STRATUM_EXPECT_EQ(top.category, runtime::GameplayEventCategory::Input);
        STRATUM_EXPECT_EQ(top.kind, std::string("missed_input"));
        STRATUM_EXPECT_TRUE(top.confidence >= 0.90f);
        STRATUM_EXPECT_FALSE(top.expected_event_seqs.empty());
        STRATUM_EXPECT_FALSE(top.evidence_event_seqs.empty());
    }

    // 2b. Standalone `analyze_why_failed` without baseline still identifies failure & causal chain
    const runtime::CausalAnalysisResult why_standalone =
        runtime::analyze_why_failed(failing_run.trace, nullptr);
    STRATUM_EXPECT_TRUE(why_standalone.failure_detected);
    STRATUM_EXPECT_FALSE(why_standalone.used_baseline_diff);
    STRATUM_EXPECT_EQ(why_standalone.failure_tick, 180ULL);
    STRATUM_EXPECT_FALSE(why_standalone.hypotheses.empty());
    STRATUM_EXPECT_FALSE(why_standalone.causal_chain_event_seqs.empty());

    // 2c. Early-termination actual trace (actual stops at tick 50 < expected 180 -> first_divergent_tick=51)
    {
        runtime::GameplayTrace early_actual = expected_run.trace;
        early_actual.meta.total_ticks = 50ULL;
        early_actual.meta.completed = false;
        early_actual.meta.outcome_tag = "aborted";
        early_actual.checkpoints.resize(50u);
        early_actual.events.erase(
            std::remove_if(early_actual.events.begin(), early_actual.events.end(),
                           [](const runtime::GameplayEvent& ev) { return ev.fixed_tick > 50ULL; }),
            early_actual.events.end());
        const runtime::CausalAnalysisResult early_why =
            runtime::analyze_why_failed(early_actual, &expected_run.trace);
        STRATUM_EXPECT_TRUE(early_why.failure_detected);
        STRATUM_EXPECT_TRUE(early_why.first_divergent_tick.has_value() &&
                            *early_why.first_divergent_tick == 51ULL);
        STRATUM_EXPECT_TRUE(early_why.failure_tick >= 51ULL);
        STRATUM_EXPECT_FALSE(early_why.hypotheses.empty());
    }

    // 3. Export Minimal Deterministic Repro Bundle & Audit Zero Host Paths + Bit-Exact Replay!
    const fs::path bundle_dir = work.path / "grapple_repro_bundle";
    runtime::ReproBundleRequest breq{};
    breq.out_dir = bundle_dir;
    breq.bundle_name = "grapple_tick68_repro";
    breq.actual_trace = &failing_run.trace;
    breq.expected_trace = &expected_run.trace;
    breq.diff = &diff;
    breq.analysis = &why_with_base;
    breq.scene_stscene_text = scene::format_stscene(doc);
    breq.replay_data = failing_run.replay;

    auto bres = runtime::export_repro_bundle(breq);
    STRATUM_EXPECT_TRUE(bres.has_value());
    if (bres) {
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "repro_manifest.json"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "scene.stscene"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "input_replay.strep"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "actual_trace.sttrace"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "expected_trace.sttrace"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "divergence_diff.json"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bundle_dir / "causal_analysis.json"));

        // Zero host absolute paths inside repro_manifest.json!
        const std::string manifest_txt = read_text_file(bundle_dir / "repro_manifest.json");
        STRATUM_EXPECT_TRUE(manifest_txt.find(STRATUM_SOURCE_DIR) == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find(STRATUM_BINARY_DIR) == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find(work.path.string()) == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find("/home/") == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find("actual_trace.sttrace") != std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find("input_replay.strep") != std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find("scene.stscene") != std::string::npos);

        // Deterministically replay `scene.stscene` + `input_replay.strep` from the repro bundle
        // and verify it reproduces the EXACT failing final_state_hash bit-for-bit!
        runtime::SimulationSession replay_sess;
        runtime::SimulationSessionConfig rcfg{};
        rcfg.enable_audio = false;
        rcfg.enable_animation = false;
        rcfg.enable_ai = false;
        rcfg.enable_scripts = false;
        rcfg.enable_particles = false;
        rcfg.enable_cloth_hair = false;
        rcfg.enable_ui = false;
        rcfg.auto_step_character_controllers = false;
        rcfg.rng_seed = 0xD3B60019ULL;
        STRATUM_EXPECT_TRUE(replay_sess.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(replay_sess.load_scene(bundle_dir / "scene.stscene").has_value());

        runtime::ReplayPlayer rplayer;
        STRATUM_EXPECT_TRUE(rplayer.load(bundle_dir / "input_replay.strep").has_value());
        STRATUM_EXPECT_TRUE(replay_sess.start_replay_playback(&rplayer).has_value());

        const ecs::Entity hero_ent = replay_sess.entity_map().entities.at("Hero");
        const ecs::Entity orb_ent = replay_sess.entity_map().entities.at("GrappleOrb");
        bool orb_launched = false;
        runtime::SimulationStepCallbacks rcbs{};
        rcbs.on_fixed_update = [&](float) {
            if (replay_sess.input_buffer().is_pressed(platform::ActionId::MoveRight)) {
                if (const auto* rb = replay_sess.world().get<ecs::RigidBodyDescComponent>(hero_ent);
                    rb && replay_sess.physics().is_valid_body(rb->body_handle)) {
                    replay_sess.physics().wake_body(rb->body_handle);
                    replay_sess.physics().set_linear_velocity(rb->body_handle, Vec3(3.0f, 0.0f, 0.0f));
                }
            }
            if (!orb_launched &&
                (replay_sess.input_buffer().just_pressed(platform::ActionId::Jump) ||
                 replay_sess.input_buffer().is_pressed(platform::ActionId::Jump))) {
                orb_launched = true;
                if (const auto* rb = replay_sess.world().get<ecs::RigidBodyDescComponent>(orb_ent);
                    rb && replay_sess.physics().is_valid_body(rb->body_handle)) {
                    replay_sess.physics().wake_body(rb->body_handle);
                    replay_sess.physics().set_linear_velocity(rb->body_handle, Vec3(14.0f, 1.0f, 0.0f));
                }
            }
        };
        STRATUM_EXPECT_TRUE(replay_sess.step_exact_ticks(180u, rcbs).has_value());
        STRATUM_EXPECT_TRUE(replay_sess.verify_active_replay_complete(false).has_value());
        STRATUM_EXPECT_EQ(replay_sess.compute_simulation_state_hash(), failing_run.final_hash);
        replay_sess.shutdown();
    }

    // 4. Security negative tests on repro bundle exporter (path traversal & symlink escapes)
    {
        runtime::ReproBundleRequest bad_trav = breq;
        bad_trav.out_dir = work.path / "sub" / ".." / "escape_dir";
        auto tr = runtime::export_repro_bundle(bad_trav);
        STRATUM_EXPECT_FALSE(tr.has_value());
        STRATUM_EXPECT_EQ(tr.error().code, ErrorCode::InvalidArgument);

        runtime::ReproBundleRequest bad_name = breq;
        bad_name.out_dir = work.path / "bad_name_dir";
        bad_name.bundle_name = "../pwn";
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_name).has_value());

        runtime::ReproBundleRequest bad_extra = breq;
        bad_extra.out_dir = work.path / "bad_extra_dir";
        bad_extra.extra_files = {{"../escape.txt", "bad"}};
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_extra).has_value());

        bad_extra.extra_files = {{"/etc/abs.txt", "bad"}};
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_extra).has_value());

        // Reserved bundle filename collision & duplicate extra_files (case-insensitive)
        bad_extra.extra_files = {{"actual_trace.sttrace", "hijack"}};
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_extra).has_value());
        bad_extra.extra_files = {{"repro_manifest.json", "hijack"}};
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_extra).has_value());
        bad_extra.extra_files = {{"note.txt", "a"}, {"NOTE.TXT", "b"}};
        STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_extra).has_value());

#if !defined(_WIN32)
        // Windows backslash traversal & drive/colon syntax rejected on POSIX
        {
            runtime::ReproBundleRequest bad_win = breq;
            bad_win.out_dir = fs::path(work.path.string() + "/a\\..\\b");
            STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_win).has_value());

            bad_win.out_dir = fs::path(work.path.string() + "/C:evil");
            STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_win).has_value());
        }

        const fs::path sym_target = work.path / "real_target_dir";
        const fs::path sym_link = work.path / "symlink_out_dir";
        std::error_code ec;
        fs::create_directories(sym_target / "existing_sub", ec);
        fs::create_directory_symlink(sym_target, sym_link, ec);
        if (!ec) {
            runtime::ReproBundleRequest bad_sym = breq;
            bad_sym.out_dir = sym_link;
            auto sr = runtime::export_repro_bundle(bad_sym);
            STRATUM_EXPECT_FALSE(sr.has_value());
            STRATUM_EXPECT_EQ(sr.error().code, ErrorCode::InvalidArgument);

            // Trailing slash and /. on symlink
            bad_sym.out_dir = fs::path(sym_link.string() + "/");
            STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_sym).has_value());
            bad_sym.out_dir = sym_link / ".";
            STRATUM_EXPECT_FALSE(runtime::export_repro_bundle(bad_sym).has_value());

            // Deep symlink ancestor with pre-existing non-symlink subdirectory!
            bad_sym.out_dir = sym_link / "existing_sub" / "escaped_bundle";
            auto sr_deep = runtime::export_repro_bundle(bad_sym);
            STRATUM_EXPECT_FALSE(sr_deep.has_value());
            STRATUM_EXPECT_EQ(sr_deep.error().code, ErrorCode::InvalidArgument);
            STRATUM_EXPECT_FALSE(fs::exists(sym_target / "existing_sub" / "escaped_bundle", ec));

            // Pre-mkdir symlink escape inside extra_files subdirectory!
            const fs::path host_bundle = work.path / "host_bundle_with_sym";
            fs::create_directories(host_bundle, ec);
            fs::create_directory_symlink(sym_target, host_bundle / "sub_sym", ec);
            runtime::ReproBundleRequest bad_inner_sym = breq;
            bad_inner_sym.out_dir = host_bundle;
            bad_inner_sym.extra_files = {{"sub_sym/new_dir/leak.txt", "evil"}};
            auto sr_inner = runtime::export_repro_bundle(bad_inner_sym);
            STRATUM_EXPECT_FALSE(sr_inner.has_value());
            STRATUM_EXPECT_EQ(sr_inner.error().code, ErrorCode::InvalidArgument);
            STRATUM_EXPECT_FALSE(fs::exists(sym_target / "new_dir", ec));
        }
#endif
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 4: All 5 MCP `debug.*` Tools (Positive + Strict Negative Validation)
// ============================================================================

STRATUM_TEST(gameplay_debugger_mcp_five_tools_positive_and_negative) {
    NvmeScratchDir work("mcp");
    const scene::SceneDocument doc = make_debug_arena_scene();

    // Verify 39 built-in tools & all 5 `debug.*` tools registered
    const auto defs = mcp::AuthoringSession::tool_definitions();
    STRATUM_EXPECT_EQ(defs.size(), 39u);
    for (const char* tname : {
             "debug.trace_entity",
             "debug.timeline_query",
             "debug.state_diff",
             "debug.why_failed",
             "debug.repro_bundle"}) {
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool(tname));
    }

    const ArenaRunOutput exp_run = run_grapple_fault_scenario(doc, true, false, false);
    const ArenaRunOutput fail_run = run_grapple_fault_scenario(doc, true, true, true);
    const fs::path exp_path = work.path / "expected.sttrace";
    const fs::path fail_path = work.path / "actual.sttrace";
    const fs::path replay_path = work.path / "actual.streplay";
    STRATUM_EXPECT_TRUE(runtime::save_gameplay_trace_atomic(exp_path, exp_run.trace).has_value());
    STRATUM_EXPECT_TRUE(runtime::save_gameplay_trace_atomic(fail_path, fail_run.trace).has_value());
    STRATUM_EXPECT_TRUE(runtime::save_replay(replay_path, fail_run.replay).has_value());

    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = work.path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sess.load_scene_document(doc, work.path).has_value());

        // 1. Live Play mode with enable_gameplay_debugger=true -> live query!
        {
            scene::JsonValue play_args = scene::JsonValue::make_object();
            play_args.set("enable_gameplay_debugger", true);
            play_args.set("gameplay_debugger_cap", 256u);
            auto pr = sess.call_tool("runtime.play", play_args);
            STRATUM_EXPECT_TRUE(pr.has_value());

            scene::JsonValue step_args = scene::JsonValue::make_object();
            step_args.set("ticks", 10u);
            scene::JsonValue inputs = scene::JsonValue::make_array();
            scene::JsonValue drv = scene::JsonValue::make_object();
            drv.set("entity", "Hero");
            scene::JsonValue imp = scene::JsonValue::make_array();
            imp.push_back(4.0); imp.push_back(0.0); imp.push_back(0.0);
            drv.set("impulse", std::move(imp));
            inputs.push_back(std::move(drv));
            scene::JsonValue act = scene::JsonValue::make_object();
            act.set("action", "Jump");
            act.set("pressed", true);
            inputs.push_back(std::move(act));
            step_args.set("inputs", std::move(inputs));
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.step", step_args).has_value());

            scene::JsonValue te_args = scene::JsonValue::make_object();
            te_args.set("entity", "Hero");
            auto te_res = sess.call_tool("debug.trace_entity", te_args);
            STRATUM_EXPECT_TRUE(te_res.has_value());
            if (te_res) {
                STRATUM_EXPECT_TRUE(te_res->find("found")->bool_val);
                STRATUM_EXPECT_TRUE(te_res->find("sample_count")->number_val >= 10.0);
            }

            scene::JsonValue tq_args = scene::JsonValue::make_object();
            tq_args.set("category", "Input");
            tq_args.set("include_checkpoints", true);
            auto tq_res = sess.call_tool("debug.timeline_query", tq_args);
            STRATUM_EXPECT_TRUE(tq_res.has_value());
            if (tq_res) {
                STRATUM_EXPECT_TRUE(tq_res->find("total_matching_events")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(tq_res->find("checkpoints") != nullptr);
            }

            scene::JsonValue stop_args = scene::JsonValue::make_object();
            stop_args.set("stop", true);
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", stop_args).has_value());

            // 1b. In-place toggle of enable_gameplay_debugger while Play mode is already active!
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", scene::JsonValue::make_object()).has_value());
            scene::JsonValue toggle_args = scene::JsonValue::make_object();
            toggle_args.set("enable_gameplay_debugger", true);
            toggle_args.set("gameplay_debugger_cap", 128u);
            auto toggle_res = sess.call_tool("runtime.play", toggle_args);
            STRATUM_EXPECT_TRUE(toggle_res.has_value());
            if (toggle_res) {
                STRATUM_EXPECT_TRUE(toggle_res->find("gameplay_debugger_enabled") &&
                                    toggle_res->find("gameplay_debugger_enabled")->bool_val);
            }
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.step", step_args).has_value());
            auto te_live = sess.call_tool("debug.trace_entity", te_args);
            STRATUM_EXPECT_TRUE(te_live.has_value() && te_live->find("found")->bool_val);
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", stop_args).has_value());
        }

        // 2. File-backed `debug.state_diff`, `debug.why_failed`, `debug.repro_bundle`
        {
            scene::JsonValue sd_args = scene::JsonValue::make_object();
            sd_args.set("expected_trace_path", exp_path.string());
            sd_args.set("actual_trace_path", fail_path.string());
            auto sd_res = sess.call_tool("debug.state_diff", sd_args);
            STRATUM_EXPECT_TRUE(sd_res.has_value());
            if (sd_res) {
                STRATUM_EXPECT_FALSE(sd_res->find("identical")->bool_val);
                STRATUM_EXPECT_EQ(sd_res->find("first_divergent_tick")->number_val, 68.0);
            }

            scene::JsonValue wf_args = scene::JsonValue::make_object();
            wf_args.set("actual_trace_path", fail_path.string());
            wf_args.set("expected_trace_path", exp_path.string());
            auto wf_res = sess.call_tool("debug.why_failed", wf_args);
            STRATUM_EXPECT_TRUE(wf_res.has_value());
            if (wf_res) {
                STRATUM_EXPECT_TRUE(wf_res->find("failure_detected")->bool_val);
                const auto* hyps = wf_res->find("hypotheses");
                STRATUM_EXPECT_TRUE(hyps && hyps->is_array() && !hyps->array_val.empty());
                if (hyps && !hyps->array_val.empty()) {
                    STRATUM_EXPECT_EQ(hyps->array_val[0].find("tick")->number_val, 68.0);
                    STRATUM_EXPECT_EQ(hyps->array_val[0].find("category")->string_val, std::string("Input"));
                }
            }

            const fs::path mcp_bundle_dir = work.path / "mcp_repro_out";
            scene::JsonValue rb_args = scene::JsonValue::make_object();
            rb_args.set("out_dir", mcp_bundle_dir.string());
            rb_args.set("bundle_name", "mcp_tick68");
            rb_args.set("actual_trace_path", fail_path.string());
            rb_args.set("expected_trace_path", exp_path.string());
            rb_args.set("replay_path", replay_path.string());
            auto rb_res = sess.call_tool("debug.repro_bundle", rb_args);
            STRATUM_EXPECT_TRUE(rb_res.has_value());
            if (rb_res) {
                STRATUM_EXPECT_TRUE(rb_res->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(fs::is_regular_file(mcp_bundle_dir / "repro_manifest.json"));
                STRATUM_EXPECT_TRUE(fs::is_regular_file(mcp_bundle_dir / "scene.stscene"));
                STRATUM_EXPECT_TRUE(fs::is_regular_file(mcp_bundle_dir / "input_replay.strep"));
            }
        }

        // 3. Strict Negative Validation on ALL 5 `debug.*` tools (must return InvalidArgument, never clamp!)
        {
            // debug.trace_entity: missing entity, bad category, inverted tick range, out-of-range max_results, traversal
            auto r1 = sess.call_tool("debug.trace_entity", *scene::parse_json(R"({})"));
            STRATUM_EXPECT_FALSE(r1.has_value());
            STRATUM_EXPECT_EQ(r1.error().code, ErrorCode::InvalidArgument);

            auto r2 = sess.call_tool("debug.trace_entity", *scene::parse_json(
                R"({"entity":"Hero","trace_path":"actual.sttrace","category":"NoSuchCategory"})"));
            STRATUM_EXPECT_FALSE(r2.has_value());
            STRATUM_EXPECT_EQ(r2.error().code, ErrorCode::InvalidArgument);

            auto r3 = sess.call_tool("debug.trace_entity", *scene::parse_json(
                R"({"entity":"Hero","trace_path":"actual.sttrace","from_tick":100,"to_tick":50})"));
            STRATUM_EXPECT_FALSE(r3.has_value());
            STRATUM_EXPECT_EQ(r3.error().code, ErrorCode::InvalidArgument);

            auto r4 = sess.call_tool("debug.trace_entity", *scene::parse_json(
                R"({"entity":"Hero","trace_path":"actual.sttrace","max_results":99999})"));
            STRATUM_EXPECT_FALSE(r4.has_value());
            STRATUM_EXPECT_EQ(r4.error().code, ErrorCode::InvalidArgument);

            auto r5 = sess.call_tool("debug.trace_entity", *scene::parse_json(
                R"({"entity":"Hero","trace_path":"../escape.sttrace"})"));
            STRATUM_EXPECT_FALSE(r5.has_value());
            STRATUM_EXPECT_EQ(r5.error().code, ErrorCode::InvalidArgument);

            // debug.timeline_query: bad types / range / traversal
            auto t1 = sess.call_tool("debug.timeline_query", *scene::parse_json(
                R"({"trace_path":"actual.sttrace","include_checkpoints":"not_a_bool"})"));
            STRATUM_EXPECT_FALSE(t1.has_value());
            STRATUM_EXPECT_EQ(t1.error().code, ErrorCode::InvalidArgument);

            auto t2 = sess.call_tool("debug.timeline_query", *scene::parse_json(
                R"({"trace_path":"actual.sttrace","max_results":0})"));
            STRATUM_EXPECT_FALSE(t2.has_value());
            STRATUM_EXPECT_EQ(t2.error().code, ErrorCode::InvalidArgument);

            // debug.state_diff: negative pos_epsilon, missing expected, bad max_deltas
            auto d1 = sess.call_tool("debug.state_diff", *scene::parse_json(
                R"({"actual_trace_path":"actual.sttrace"})"));
            STRATUM_EXPECT_FALSE(d1.has_value());
            STRATUM_EXPECT_EQ(d1.error().code, ErrorCode::InvalidArgument);

            auto d2 = sess.call_tool("debug.state_diff", *scene::parse_json(
                R"({"expected_trace_path":"expected.sttrace","actual_trace_path":"actual.sttrace","pos_epsilon_m":-1.0})"));
            STRATUM_EXPECT_FALSE(d2.has_value());
            STRATUM_EXPECT_EQ(d2.error().code, ErrorCode::InvalidArgument);

            auto d3 = sess.call_tool("debug.state_diff", *scene::parse_json(
                R"({"expected_trace_path":"expected.sttrace","actual_trace_path":"actual.sttrace","max_deltas":5000})"));
            STRATUM_EXPECT_FALSE(d3.has_value());
            STRATUM_EXPECT_EQ(d3.error().code, ErrorCode::InvalidArgument);

            // debug.why_failed: max_hypotheses out of range, bad failure_tick type
            auto w1 = sess.call_tool("debug.why_failed", *scene::parse_json(
                R"({"actual_trace_path":"actual.sttrace","max_hypotheses":0})"));
            STRATUM_EXPECT_FALSE(w1.has_value());
            STRATUM_EXPECT_EQ(w1.error().code, ErrorCode::InvalidArgument);

            auto w2 = sess.call_tool("debug.why_failed", *scene::parse_json(
                R"({"actual_trace_path":"actual.sttrace","max_hypotheses":100})"));
            STRATUM_EXPECT_FALSE(w2.has_value());
            STRATUM_EXPECT_EQ(w2.error().code, ErrorCode::InvalidArgument);

            // debug.repro_bundle: path traversal in out_dir, invalid bundle_name
            auto b1 = sess.call_tool("debug.repro_bundle", *scene::parse_json(
                R"({"out_dir":"../escape_bundle","actual_trace_path":"actual.sttrace"})"));
            STRATUM_EXPECT_FALSE(b1.has_value());
            STRATUM_EXPECT_EQ(b1.error().code, ErrorCode::InvalidArgument);

            auto b2 = sess.call_tool("debug.repro_bundle", *scene::parse_json(
                R"({"out_dir":"good_dir","bundle_name":"bad/name","actual_trace_path":"actual.sttrace"})"));
            STRATUM_EXPECT_FALSE(b2.has_value());
            STRATUM_EXPECT_EQ(b2.error().code, ErrorCode::InvalidArgument);

            // Empty *_json string rejected (must NOT fall back silently!) + backslash/colon path rejection
            auto e1 = sess.call_tool("debug.trace_entity", *scene::parse_json(
                R"({"entity":"Hero","trace_json":""})"));
            STRATUM_EXPECT_FALSE(e1.has_value());
            STRATUM_EXPECT_EQ(e1.error().code, ErrorCode::InvalidArgument);

            auto e2 = sess.call_tool("debug.timeline_query", *scene::parse_json(
                R"({"trace_path":"actual.sttrace","trace_json":""})"));
            STRATUM_EXPECT_FALSE(e2.has_value());
            STRATUM_EXPECT_EQ(e2.error().code, ErrorCode::InvalidArgument);

            auto e3 = sess.call_tool("debug.why_failed", *scene::parse_json(
                R"({"actual_trace_path":"actual.sttrace","expected_trace_json":""})"));
            STRATUM_EXPECT_FALSE(e3.has_value());
            STRATUM_EXPECT_EQ(e3.error().code, ErrorCode::InvalidArgument);

            auto e4 = sess.call_tool("debug.repro_bundle", *scene::parse_json(
                R"({"out_dir":"..\\escape","actual_trace_path":"actual.sttrace"})"));
            STRATUM_EXPECT_FALSE(e4.has_value());
            STRATUM_EXPECT_EQ(e4.error().code, ErrorCode::InvalidArgument);

            auto e5 = sess.call_tool("debug.repro_bundle", *scene::parse_json(
                R"({"out_dir":"C:evil","actual_trace_path":"actual.sttrace"})"));
            STRATUM_EXPECT_FALSE(e5.has_value());
            STRATUM_EXPECT_EQ(e5.error().code, ErrorCode::InvalidArgument);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 5: Live Aether Citadel `--debug-trace` + CLI `stratum debug-trace --json` E2E
// ============================================================================

STRATUM_TEST(gameplay_debugger_live_aether_citadel_and_cli_e2e) {
    NvmeScratchDir work("aether_cli");

#if defined(STRATUM_AETHER_CITADEL_PATH) && defined(STRATUM_CLI_BIN)
    const fs::path aether_exe(STRATUM_AETHER_CITADEL_PATH);
    const fs::path cli_exe(STRATUM_CLI_BIN);
    std::error_code ec;
    STRATUM_EXPECT_TRUE(fs::is_regular_file(aether_exe, ec));
    STRATUM_EXPECT_TRUE(fs::is_regular_file(cli_exe, ec));

    const fs::path clean_save_trace_path = work.path / "aether_clean_save.sttrace";
    const fs::path clean_trace_path = work.path / "aether_clean.sttrace";
    const fs::path fail_trace_path = work.path / "aether_fail_t68.sttrace";
    const fs::path fail_replay_path = work.path / "aether_fail_t68.streplay";
    const fs::path repro_dir = work.path / "aether_repro_bundle";

    // 1a. Live Aether Citadel run with `--verify-save-reload` -> proves SaveLoad + all gameplay categories!
    {
        std::string out;
        auto rc = core::os_run_process(
            aether_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--sim-ticks", "160",
                "--verify-completion",
                "--verify-save-reload",
                "--debug-trace", clean_save_trace_path.string()
            },
            &out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Aether Citadel save-reload --debug-trace failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        auto loaded = runtime::load_gameplay_trace_file(clean_save_trace_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_EQ(loaded->meta.outcome_tag, std::string("victory"));
            STRATUM_EXPECT_TRUE(loaded->meta.completed);
            std::unordered_set<runtime::GameplayEventCategory> cats;
            for (const auto& ev : loaded->events) cats.insert(ev.category);
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::Input));
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::Trigger));
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::CombatHit));
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::Destruction));
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::MotionWarp));
            STRATUM_EXPECT_TRUE(cats.contains(runtime::GameplayEventCategory::SaveLoad));
        }
    }

    // 1b. Live Aether Citadel clean baseline run (identical config to fault run minus --debug-fault-tick)
    {
        std::string out;
        auto rc = core::os_run_process(
            aether_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--sim-ticks", "160",
                "--verify-completion",
                "--debug-trace", clean_trace_path.string()
            },
            &out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Aether Citadel clean --debug-trace failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
    }

    // 2. Live Aether Citadel fault-injected run (`--debug-fault-tick 68`) -> defeat + AssertionFailure
    uint64_t fail_expected_hash = 0ULL;
    {
        std::string out;
        auto rc = core::os_run_process(
            aether_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--sim-ticks", "160",
                "--debug-trace", fail_trace_path.string(),
                "--debug-fault-tick", "68",
                "--replay-out", fail_replay_path.string()
            },
            &out);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=false") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        auto loaded = runtime::load_gameplay_trace_file(fail_trace_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_EQ(loaded->meta.outcome_tag, std::string("defeat"));
            STRATUM_EXPECT_FALSE(loaded->meta.completed);
            fail_expected_hash = loaded->meta.final_state_hash;
            bool has_assert = false;
            for (const auto& ev : loaded->events) {
                if (ev.category == runtime::GameplayEventCategory::AssertionFailure) has_assert = true;
            }
            STRATUM_EXPECT_TRUE(has_assert);
        }
    }

    // 3. Live CLI `stratum debug-trace --json` (pure stdout JSON, diff, why-failed, repro-bundle!)
    {
        std::string cli_out;
        auto rc = core::os_run_process(
            cli_exe,
            {
                "debug-trace",
                "--trace", fail_trace_path.string(),
                "--baseline", clean_trace_path.string(),
                "--entity", "Player",
                "--diff",
                "--why-failed",
                "--export-repro", repro_dir.string(),
                "--replay", fail_replay_path.string(),
                "--json"
            },
            &cli_out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "stratum debug-trace failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, cli_out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);

        // Must be pure valid JSON on stdout with zero log contamination!
        auto parsed = scene::parse_json(cli_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("ok") && parsed->find("ok")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("live_bytes")->number_val, 0.0);
            const auto* diff_j = parsed->find("diff");
            STRATUM_EXPECT_TRUE(diff_j && diff_j->is_object());
            if (diff_j) {
                STRATUM_EXPECT_EQ(diff_j->find("first_divergent_tick")->number_val, 68.0);
            }
            const auto* why_j = parsed->find("why_failed");
            STRATUM_EXPECT_TRUE(why_j && why_j->is_object());
            if (why_j) {
                STRATUM_EXPECT_TRUE(why_j->find("failure_detected")->bool_val);
                const auto* hyps = why_j->find("hypotheses");
                STRATUM_EXPECT_TRUE(hyps && hyps->is_array() && !hyps->array_val.empty());
                if (hyps && !hyps->array_val.empty()) {
                    STRATUM_EXPECT_EQ(hyps->array_val[0].find("tick")->number_val, 68.0);
                    STRATUM_EXPECT_EQ(hyps->array_val[0].find("category")->string_val, std::string("Input"));
                }
            }
        }

        // Verify zero host absolute paths in exported repro_manifest.json
        const std::string manifest_txt = read_text_file(repro_dir / "repro_manifest.json");
        STRATUM_EXPECT_TRUE(manifest_txt.find(STRATUM_SOURCE_DIR) == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find(STRATUM_BINARY_DIR) == std::string::npos);
        STRATUM_EXPECT_TRUE(manifest_txt.find("/home/") == std::string::npos);

        // Replay `input_replay.strep` from repro bundle on Aether Citadel -> exact failing state hash!
        const fs::path rep_trace = work.path / "aether_replayed.sttrace";
        std::string rep_out;
        auto rep_rc = core::os_run_process(
            aether_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--replay-in", (repro_dir / "input_replay.strep").string(),
                "--debug-trace", rep_trace.string()
            },
            &rep_out);
        STRATUM_EXPECT_TRUE(rep_rc.has_value() && *rep_rc == 0);
        STRATUM_EXPECT_TRUE(rep_out.find("replay_ok=true") != std::string::npos);
        auto rep_loaded = runtime::load_gameplay_trace_file(rep_trace);
        STRATUM_EXPECT_TRUE(rep_loaded.has_value());
        if (rep_loaded) {
            STRATUM_EXPECT_EQ(rep_loaded->meta.final_state_hash, fail_expected_hash);
        }
    }

    // 4. Negative CLI tests (must exit non-zero & emit structured JSON errors on stdout)
    {
        const fs::path corrupt_trace = work.path / "corrupt.sttrace";
        {
            std::ofstream ofs(corrupt_trace, std::ios::binary | std::ios::trunc);
            ofs << R"({"schema_version":1,"unknown_key":123})";
        }
        const std::vector<std::vector<std::string>> bad_cmds = {
            {"debug-trace", "--json"},
            {"debug-trace", "--trace", corrupt_trace.string(), "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--diff", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--from-tick", "80", "--to-tick", "20", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--category", "BogusCat", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--export-repro", "", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--baseline", "", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--entity", "", "--json"},
            {"debug-trace", "--trace", fail_trace_path.string(), "--export-repro", (work.path / "x" / ".." / "bad").string(), "--json"}
        };
        for (const auto& args : bad_cmds) {
            std::string err_out;
            auto rc = core::os_run_process(cli_exe, args, &err_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            auto ej = scene::parse_json(err_out);
            STRATUM_EXPECT_TRUE(ej.has_value() && ej->is_object());
            if (ej) {
                STRATUM_EXPECT_TRUE(ej->find("ok") && !ej->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(ej->find("error_code") && ej->find("error_code")->is_string());
            }
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
