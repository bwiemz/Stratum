#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scripting/blueprint_compiler.hpp"
#include "stratum/scripting/blueprint_debugger.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::scripting;

ecs::Entity spawn_entity(ecs::World& world, std::string_view name, Float3 pos) {
    const ecs::Entity e = world.create_entity();
    ecs::TransformComponent tf{};
    tf.position = pos;
    tf.world_matrix = Mat4::trs(Vec3(pos), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
    tf.dirty = false;
    world.add_component<ecs::TransformComponent>(e, tf);

    ecs::NameComponent nc{};
    nc.set_name(name);
    world.add_component<ecs::NameComponent>(e, nc);
    return e;
}

const BlueprintWatchEntry* find_watch(const std::vector<BlueprintWatchEntry>& list, std::string_view name) {
    for (const auto& w : list) {
        if (w.name == name) return &w;
    }
    return nullptr;
}

} // namespace

STRATUM_TEST(blueprint_dsl_and_json_lossless_roundtrip) {
    {
        BlueprintGraph src = make_default_blueprint_graph("CitadelDoorController");
        src.variables.push_back(BlueprintVariable{"stage", BlueprintPinType::Int, BlueprintValue::make_int(2)});
        src.variables.push_back(BlueprintVariable{"offset", BlueprintPinType::Vec3, BlueprintValue::make_vec3({1.5f, 2.25f, -3.5f})});
        src.variables.push_back(BlueprintVariable{"label", BlueprintPinType::String, BlueprintValue::make_string("Sanctum \"Alpha\"")});

        BlueprintNode n5{};
        n5.id = 5u;
        n5.kind = BlueprintNodeKind::TriggerParticleBurst;
        n5.title = "Burst";
        n5.pos = Float2{680.0f, 36.0f};
        n5.str_param = "CrystalBeaconVfx";
        n5.set_input_default("count", BlueprintValue::make_int(28));
        src.nodes.push_back(n5);
        src.links.push_back(BlueprintLink{4u, "exec", 5u, "exec", true});

        STRATUM_EXPECT_TRUE(validate_blueprint_graph(src).has_value());

        // 1. .stbp readable text DSL roundtrip
        const std::string dsl = format_stbp(src);
        STRATUM_EXPECT_TRUE(is_blueprint_source(dsl));
        auto parsed_dsl = parse_stbp(dsl);
        STRATUM_EXPECT_TRUE(parsed_dsl.has_value());
        if (parsed_dsl) {
            STRATUM_EXPECT_EQ(*parsed_dsl, src);
            STRATUM_EXPECT_EQ(format_stbp(*parsed_dsl), dsl);
        }

        // 2. Lossless JSON roundtrip
        const scene::JsonValue jv = blueprint_to_json(src);
        const std::string jtxt = scene::dump_json(jv, 2);
        STRATUM_EXPECT_TRUE(is_blueprint_source(jtxt));
        auto parsed_json = parse_blueprint_source(jtxt);
        STRATUM_EXPECT_TRUE(parsed_json.has_value());
        if (parsed_json) {
            STRATUM_EXPECT_EQ(*parsed_json, src);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blueprint_validation_type_checking_and_data_cycle_rejection) {
    {
        // 1. Type mismatch: Bool -> Float MUST fail
        BlueprintGraph bad_type{};
        bad_type.name = "TypeMismatch";
        BlueprintNode cb{}; cb.id = 1u; cb.kind = BlueprintNodeKind::ConstBool; cb.bool_param = true;
        BlueprintNode fm{}; fm.id = 2u; fm.kind = BlueprintNodeKind::FloatMath; fm.op = "add";
        bad_type.nodes = {cb, fm};
        bad_type.links.push_back(BlueprintLink{1u, "value", 2u, "a", false});
        STRATUM_EXPECT_FALSE(validate_blueprint_graph(bad_type).has_value());
        STRATUM_EXPECT_FALSE(compile_blueprint(bad_type).has_value());

        // 2. Exec -> Data cross-wiring MUST fail
        BlueprintGraph bad_exec{};
        bad_exec.name = "ExecToData";
        BlueprintNode upd{}; upd.id = 1u; upd.kind = BlueprintNodeKind::OnUpdate;
        BlueprintNode br{};  br.id = 2u;  br.kind = BlueprintNodeKind::Branch;
        bad_exec.nodes = {upd, br};
        bad_exec.links.push_back(BlueprintLink{1u, "exec", 2u, "cond", true});
        STRATUM_EXPECT_FALSE(validate_blueprint_graph(bad_exec).has_value());

        // 3. Data cycle (N1 -> N2 -> N1) MUST be rejected!
        BlueprintGraph cyc{};
        cyc.name = "DataCycle";
        BlueprintNode m1{}; m1.id = 1u; m1.kind = BlueprintNodeKind::FloatMath; m1.op = "add";
        BlueprintNode m2{}; m2.id = 2u; m2.kind = BlueprintNodeKind::FloatMath; m2.op = "mul";
        cyc.nodes = {m1, m2};
        cyc.links.push_back(BlueprintLink{1u, "result", 2u, "a", false});
        STRATUM_EXPECT_TRUE(would_create_blueprint_data_cycle(cyc, 2u, 1u));
        cyc.links.push_back(BlueprintLink{2u, "result", 1u, "a", false});
        STRATUM_EXPECT_FALSE(validate_blueprint_graph(cyc).has_value());
        STRATUM_EXPECT_FALSE(compile_blueprint(cyc).has_value());

        // 4. Unknown variable in GetVar MUST fail
        BlueprintGraph bad_var{};
        bad_var.name = "UnknownVar";
        BlueprintNode gv{}; gv.id = 1u; gv.kind = BlueprintNodeKind::GetVar; gv.str_param = "missing_var";
        bad_var.nodes = {gv};
        STRATUM_EXPECT_FALSE(validate_blueprint_graph(bad_var).has_value());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blueprint_forloop_step_limit_safety_and_flow_control) {
    {
        // ForLoop from 0 to 1,000,000 with max_steps=16 MUST terminate deterministically after exactly 16 steps!
        BlueprintGraph g{};
        g.name = "ForLoopSafety";
        g.variables.push_back(BlueprintVariable{"sum", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
        g.variables.push_back(BlueprintVariable{"done", BlueprintPinType::Bool, BlueprintValue::make_bool(false)});

        BlueprintNode init{}; init.id = 1u; init.kind = BlueprintNodeKind::OnInit;
        BlueprintNode loop{}; loop.id = 2u; loop.kind = BlueprintNodeKind::ForLoop;
        loop.int_param = 16; // Hard cap = 16 iterations!
        loop.set_input_default("first", BlueprintValue::make_int(0));
        loop.set_input_default("last", BlueprintValue::make_int(1000000));

        BlueprintNode get_s{}; get_s.id = 3u; get_s.kind = BlueprintNodeKind::GetVar; get_s.str_param = "sum";
        BlueprintNode add1{};  add1.id = 4u;  add1.kind = BlueprintNodeKind::FloatMath; add1.op = "add";
        add1.set_input_default("b", BlueprintValue::make_float(1.0f));
        BlueprintNode set_s{}; set_s.id = 5u; set_s.kind = BlueprintNodeKind::SetVar; set_s.str_param = "sum";

        BlueprintNode set_d{}; set_d.id = 6u; set_d.kind = BlueprintNodeKind::SetVar; set_d.str_param = "done";
        set_d.set_input_default("value", BlueprintValue::make_bool(true));

        g.nodes = {init, loop, get_s, add1, set_s, set_d};
        g.links = {
            BlueprintLink{1u, "exec", 2u, "exec", true},
            BlueprintLink{2u, "body", 5u, "exec", true},
            BlueprintLink{2u, "completed", 6u, "exec", true},
            BlueprintLink{3u, "value", 4u, "a", false},
            BlueprintLink{4u, "result", 5u, "value", false}
        };

        auto prog = compile_blueprint(g);
        STRATUM_EXPECT_TRUE(prog.has_value());

        ecs::World world;
        physics::PhysicsWorld physics;
        platform::InputSystem input;
        ScriptSystem sys;

        auto sid = sys.register_script("for_safety.stbp", std::move(*prog));
        STRATUM_EXPECT_TRUE(sid.has_value());
        const ecs::Entity ent = spawn_entity(world, "LoopActor", {0.0f, 0.0f, 0.0f});
        STRATUM_EXPECT_TRUE(sys.bind_entity(world, ent, *sid).has_value());

        sys.update(world, physics, input, 1.0f / 60.0f);

        const auto watch = sys.inspect_entity_variables(world, ent);
        const auto* wsum = find_watch(watch, "sum");
        const auto* wdone = find_watch(watch, "done");
        STRATUM_EXPECT_TRUE(wsum != nullptr);
        STRATUM_EXPECT_TRUE(wdone != nullptr);
        if (wsum) STRATUM_EXPECT_NEAR(wsum->float_val, 16.0, 1e-5);
        if (wdone) STRATUM_EXPECT_TRUE(wdone->bool_val);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blueprint_events_triggers_timers_particles_anim_and_custom_events) {
    {
        // Graph:
        // OnTriggerEnter("Hero") -> DoOnce -> Sequence(
        //    then_0: SetVar("triggered", true) -> TriggerParticleBurst("BeaconFx", 32) -> SetAnimParam("alert", 0.95) -> EmitEvent("door_open", 7.0)
        //    then_1: Delay(0.20) -> SetVar("timer_done", true) -> AddPosition((0, 3, 0))
        // )
        // OnCustomEvent("door_open") -> SetVar("event_val", value)
        BlueprintGraph g{};
        g.name = "GameplayFullChain";
        g.variables.push_back(BlueprintVariable{"triggered", BlueprintPinType::Bool, BlueprintValue::make_bool(false)});
        g.variables.push_back(BlueprintVariable{"timer_done", BlueprintPinType::Bool, BlueprintValue::make_bool(false)});
        g.variables.push_back(BlueprintVariable{"event_val", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
        g.variables.push_back(BlueprintVariable{"fire_count", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});

        BlueprintNode n_trig{}; n_trig.id = 1u; n_trig.kind = BlueprintNodeKind::OnTriggerEnter; n_trig.str_param = "Hero";
        BlueprintNode n_once{}; n_once.id = 2u; n_once.kind = BlueprintNodeKind::DoOnce;
        BlueprintNode n_seq{};  n_seq.id = 3u;  n_seq.kind = BlueprintNodeKind::Sequence;
        BlueprintNode n_set1{}; n_set1.id = 4u; n_set1.kind = BlueprintNodeKind::SetVar; n_set1.str_param = "triggered";
        n_set1.set_input_default("value", BlueprintValue::make_bool(true));
        BlueprintNode n_ptcl{}; n_ptcl.id = 5u; n_ptcl.kind = BlueprintNodeKind::TriggerParticleBurst; n_ptcl.str_param = "BeaconFx";
        n_ptcl.set_input_default("count", BlueprintValue::make_int(32));
        BlueprintNode n_anim{}; n_anim.id = 6u; n_anim.kind = BlueprintNodeKind::SetAnimParam; n_anim.str_param = "alert"; n_anim.str_param2 = "float";
        n_anim.set_input_default("value", BlueprintValue::make_float(0.95f));
        BlueprintNode n_emit{}; n_emit.id = 7u; n_emit.kind = BlueprintNodeKind::EmitEvent; n_emit.str_param = "door_open";
        n_emit.set_input_default("value", BlueprintValue::make_float(7.0f));
        BlueprintNode n_delay{}; n_delay.id = 8u; n_delay.kind = BlueprintNodeKind::Delay; n_delay.float_param = 0.20f;
        n_delay.set_input_default("duration", BlueprintValue::make_float(0.20f));
        BlueprintNode n_set2{}; n_set2.id = 9u; n_set2.kind = BlueprintNodeKind::SetVar; n_set2.str_param = "timer_done";
        n_set2.set_input_default("value", BlueprintValue::make_bool(true));
        BlueprintNode n_move{}; n_move.id = 10u; n_move.kind = BlueprintNodeKind::AddPosition;
        n_move.set_input_default("delta", BlueprintValue::make_vec3({0.0f, 3.0f, 0.0f}));
        BlueprintNode n_cev{};  n_cev.id = 11u; n_cev.kind = BlueprintNodeKind::OnCustomEvent; n_cev.str_param = "door_open";
        BlueprintNode n_set3{}; n_set3.id = 12u; n_set3.kind = BlueprintNodeKind::SetVar; n_set3.str_param = "event_val";

        g.nodes = {n_trig, n_once, n_seq, n_set1, n_ptcl, n_anim, n_emit, n_delay, n_set2, n_move, n_cev, n_set3};
        g.links = {
            BlueprintLink{1u, "exec", 2u, "exec", true},
            BlueprintLink{2u, "completed", 3u, "exec", true},
            BlueprintLink{3u, "then_0", 4u, "exec", true},
            BlueprintLink{4u, "exec", 5u, "exec", true},
            BlueprintLink{5u, "exec", 6u, "exec", true},
            BlueprintLink{6u, "exec", 7u, "exec", true},
            BlueprintLink{3u, "then_1", 8u, "exec", true},
            BlueprintLink{8u, "completed", 9u, "exec", true},
            BlueprintLink{9u, "exec", 10u, "exec", true},
            BlueprintLink{11u, "exec", 12u, "exec", true},
            BlueprintLink{11u, "value", 12u, "value", false}
        };

        const std::string stbp_text = format_stbp(g);

        ecs::World world;
        physics::PhysicsWorld physics;
        platform::InputSystem input;
        ScriptSystem sys;

        uint32_t bursts = 0;
        uint32_t burst_count = 0;
        std::string burst_target;
        float anim_val = 0.0f;
        std::string anim_param;

        ScriptSystem::BlueprintRuntimeHooks hooks{};
        hooks.on_particle_burst = [&](ecs::Entity, std::string_view tgt, uint32_t cnt) -> bool {
            ++bursts;
            burst_count = cnt;
            burst_target = std::string(tgt);
            return true;
        };
        hooks.on_set_anim_param = [&](ecs::Entity, std::string_view pname, uint8_t, float v) -> bool {
            anim_param = std::string(pname);
            anim_val = v;
            return true;
        };
        sys.set_blueprint_hooks(std::move(hooks));

        // Load directly through ScriptSystem::load_script (tests auto-detection of .stbp in ScriptVm::compile!)
        auto sid = sys.load_script("gameplay_chain.stbp", stbp_text);
        STRATUM_EXPECT_TRUE(sid.has_value());

        const ecs::Entity gate = spawn_entity(world, "SanctumGate", {0.0f, 1.0f, 0.0f});
        const ecs::Entity hero = spawn_entity(world, "Hero", {0.0f, 1.0f, 0.0f});
        const ecs::Entity other = spawn_entity(world, "Box", {0.0f, 1.0f, 0.0f});
        STRATUM_EXPECT_TRUE(sys.bind_entity(world, gate, *sid).has_value());

        // Non-matching entity name MUST be filtered out
        sys.dispatch_trigger_enter(world, physics, input, nullptr, gate, other);
        STRATUM_EXPECT_EQ(bursts, 0u);

        // Matching Hero enters trigger -> DoOnce fires once!
        sys.dispatch_trigger_enter(world, physics, input, nullptr, gate, hero);
        // Second trigger MUST be ignored by DoOnce!
        sys.dispatch_trigger_enter(world, physics, input, nullptr, gate, hero);

        STRATUM_EXPECT_EQ(bursts, 1u);
        STRATUM_EXPECT_EQ(burst_count, 32u);
        STRATUM_EXPECT_EQ(burst_target, std::string("BeaconFx"));
        STRATUM_EXPECT_EQ(anim_param, std::string("alert"));
        STRATUM_EXPECT_NEAR(anim_val, 0.95, 1e-4);

        // Step 1 frame -> delivers queued OnCustomEvent("door_open", 7.0), timer at 0.05 < 0.20
        sys.update(world, physics, input, 0.05f);
        auto w1 = sys.inspect_entity_variables(world, gate);
        STRATUM_EXPECT_TRUE(find_watch(w1, "triggered") && find_watch(w1, "triggered")->bool_val);
        STRATUM_EXPECT_TRUE(find_watch(w1, "timer_done") && !find_watch(w1, "timer_done")->bool_val);
        STRATUM_EXPECT_TRUE(find_watch(w1, "event_val") && std::abs(find_watch(w1, "event_val")->float_val - 7.0f) < 1e-4f);

        // Step 3 more frames (total 0.20s) -> Delay completes and raises SanctumGate by +3.0 on Y!
        for (int i = 0; i < 4; ++i) {
            sys.update(world, physics, input, 0.05f);
        }
        auto w2 = sys.inspect_entity_variables(world, gate);
        STRATUM_EXPECT_TRUE(find_watch(w2, "timer_done") && find_watch(w2, "timer_done")->bool_val);
        const auto* tf = world.get<ecs::TransformComponent>(gate);
        STRATUM_EXPECT_TRUE(tf != nullptr);
        if (tf) {
            STRATUM_EXPECT_NEAR(tf->position.y, 4.0, 1e-3);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blueprint_debugger_breakpoints_step_over_hot_reload_and_save_parity) {
    {
        // Chain: OnUpdate (1) -> SetVar(step, 1) (2) -> SetVar(step, 2) (3) -> SetVar(step, 3) (4)
        BlueprintGraph g{};
        g.name = "DebugChain";
        g.variables.push_back(BlueprintVariable{"step", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
        g.variables.push_back(BlueprintVariable{"score", BlueprintPinType::Float, BlueprintValue::make_float(42.0f)});

        BlueprintNode n1{}; n1.id = 1u; n1.kind = BlueprintNodeKind::OnUpdate;
        BlueprintNode n2{}; n2.id = 2u; n2.kind = BlueprintNodeKind::SetVar; n2.str_param = "step";
        n2.set_input_default("value", BlueprintValue::make_float(1.0f));
        BlueprintNode n3{}; n3.id = 3u; n3.kind = BlueprintNodeKind::SetVar; n3.str_param = "step";
        n3.set_input_default("value", BlueprintValue::make_float(2.0f));
        BlueprintNode n4{}; n4.id = 4u; n4.kind = BlueprintNodeKind::SetVar; n4.str_param = "step";
        n4.set_input_default("value", BlueprintValue::make_float(3.0f));

        g.nodes = {n1, n2, n3, n4};
        g.links = {
            BlueprintLink{1u, "exec", 2u, "exec", true},
            BlueprintLink{2u, "exec", 3u, "exec", true},
            BlueprintLink{3u, "exec", 4u, "exec", true}
        };

        ecs::World world;
        physics::PhysicsWorld physics;
        platform::InputSystem input;
        ScriptSystem sys;
        BlueprintDebugger dbg;
        sys.set_debugger(&dbg);

        auto sid = sys.load_script("debug_chain.stbp", format_stbp(g));
        STRATUM_EXPECT_TRUE(sid.has_value());
        const ecs::Entity ent = spawn_entity(world, "DebugActor", {0.0f, 0.0f, 0.0f});
        STRATUM_EXPECT_TRUE(sys.bind_entity(world, ent, *sid).has_value());

        // Set breakpoint on node 3!
        dbg.add_breakpoint(3u);
        STRATUM_EXPECT_TRUE(dbg.has_breakpoint(3u));

        // Update frame -> executes node 1, node 2 (step=1.0), then PAUSES right before node 3!
        sys.update(world, physics, input, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(dbg.is_paused());
        STRATUM_EXPECT_EQ(dbg.paused_node_id(), 3u);
        STRATUM_EXPECT_TRUE(dbg.was_node_executed(1u));
        STRATUM_EXPECT_TRUE(dbg.was_node_executed(2u));
        auto w_pause = sys.inspect_entity_variables(world, ent);
        STRATUM_EXPECT_TRUE(find_watch(w_pause, "step") != nullptr);
        STRATUM_EXPECT_NEAR(find_watch(w_pause, "step")->float_val, 1.0, 1e-5);

        // Step over node 3 -> executes node 3 (step=2.0), pauses at node 4!
        dbg.step_over();
        sys.continue_paused_instances(world, physics, input, nullptr, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(dbg.is_paused());
        STRATUM_EXPECT_EQ(dbg.paused_node_id(), 4u);
        auto w_step = sys.inspect_entity_variables(world, ent);
        STRATUM_EXPECT_NEAR(find_watch(w_step, "step")->float_val, 2.0, 1e-5);

        // Resume -> executes node 4 (step=3.0) and finishes frame!
        dbg.resume();
        sys.continue_paused_instances(world, physics, input, nullptr, 1.0f / 60.0f);
        STRATUM_EXPECT_FALSE(dbg.is_paused());
        STRATUM_EXPECT_TRUE(dbg.was_node_executed(4u));
        auto w_done = sys.inspect_entity_variables(world, ent);
        STRATUM_EXPECT_NEAR(find_watch(w_done, "step")->float_val, 3.0, 1e-5);

        // Hot-reload graph adding a new variable while preserving live `step == 3.0` and `score == 42.0`!
        dbg.clear_breakpoints();
        BlueprintGraph g2 = g;
        g2.variables.push_back(BlueprintVariable{"bonus", BlueprintPinType::Float, BlueprintValue::make_float(99.0f)});
        // Remove SetVar writes so reload check directly verifies preserved values
        g2.links.clear();
        STRATUM_EXPECT_TRUE(sys.reload_script(*sid, format_stbp(g2)).has_value());
        STRATUM_EXPECT_EQ(sys.script_reload_count(*sid), 1u);

        auto w_reloaded = sys.inspect_entity_variables(world, ent);
        STRATUM_EXPECT_NEAR(find_watch(w_reloaded, "step")->float_val, 3.0, 1e-5);
        STRATUM_EXPECT_NEAR(find_watch(w_reloaded, "score")->float_val, 42.0, 1e-5);
        STRATUM_EXPECT_NEAR(find_watch(w_reloaded, "bonus")->float_val, 99.0, 1e-5);

        // Rank 19 Save-Game variable state capture & exact restoration parity!
        ScriptSystem::ScriptInstanceSnapshot saved_snap{};
        auto cap = sys.capture_entity_script_state(world, ent, saved_snap);
        STRATUM_EXPECT_TRUE(cap.has_value() && *cap);

        // Restore into a brand-new ScriptSystem + World and confirm exact variable parity!
        ecs::World world2;
        ScriptSystem sys2;
        auto sid2 = sys2.load_script("debug_chain.stbp", format_stbp(g2));
        STRATUM_EXPECT_TRUE(sid2.has_value());
        const ecs::Entity ent2 = spawn_entity(world2, "DebugActor", {0.0f, 0.0f, 0.0f});
        STRATUM_EXPECT_TRUE(sys2.restore_entity_script_state(world2, ent2, saved_snap).has_value());

        auto w_restored = sys2.inspect_entity_variables(world2, ent2);
        STRATUM_EXPECT_NEAR(find_watch(w_restored, "step")->float_val, 3.0, 1e-5);
        STRATUM_EXPECT_NEAR(find_watch(w_restored, "score")->float_val, 42.0, 1e-5);
        STRATUM_EXPECT_NEAR(find_watch(w_restored, "bonus")->float_val, 99.0, 1e-5);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blueprint_verifier_fixes_payload_particle_count_vec3_pins_and_hot_reload_string_entity) {
    {
        // 1. Vec3Math op-specific output pin validation:
        //    dot/length must ONLY expose `scalar_out` (Float), add/cross/scale/normalize ONLY `result` (Vec3).
        {
            BlueprintGraph bad_dot{};
            bad_dot.name = "BadDotPin";
            bad_dot.variables.push_back(BlueprintVariable{"v", BlueprintPinType::Vec3, BlueprintValue::make_vec3({0, 0, 0})});
            BlueprintNode n1{}; n1.id = 1u; n1.kind = BlueprintNodeKind::OnUpdate;
            BlueprintNode n2{}; n2.id = 2u; n2.kind = BlueprintNodeKind::Vec3Math; n2.op = "dot";
            BlueprintNode n3{}; n3.id = 3u; n3.kind = BlueprintNodeKind::SetVar; n3.str_param = "v";
            bad_dot.nodes = {n1, n2, n3};
            bad_dot.links = {
                BlueprintLink{1u, "exec", 3u, "exec", true},
                BlueprintLink{2u, "result", 3u, "value", false}
            };
            STRATUM_EXPECT_FALSE(validate_blueprint_graph(bad_dot).has_value());
            STRATUM_EXPECT_FALSE(compile_blueprint(bad_dot).has_value());

            BlueprintGraph bad_add{};
            bad_add.name = "BadAddPin";
            bad_add.variables.push_back(BlueprintVariable{"f", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
            BlueprintNode a1{}; a1.id = 1u; a1.kind = BlueprintNodeKind::OnUpdate;
            BlueprintNode a2{}; a2.id = 2u; a2.kind = BlueprintNodeKind::Vec3Math; a2.op = "add";
            BlueprintNode a3{}; a3.id = 3u; a3.kind = BlueprintNodeKind::SetVar; a3.str_param = "f";
            bad_add.nodes = {a1, a2, a3};
            bad_add.links = {
                BlueprintLink{1u, "exec", 3u, "exec", true},
                BlueprintLink{2u, "scalar_out", 3u, "value", false}
            };
            STRATUM_EXPECT_FALSE(validate_blueprint_graph(bad_add).has_value());
            STRATUM_EXPECT_FALSE(compile_blueprint(bad_add).has_value());
        }

        // 2. Valid Vec3Math dot/length/cross + TriggerParticleBurst honoring node.int_param = 48 +
        //    EmitEvent(payload) -> OnCustomEvent.payload -> SetVar(String) + Entity var hot-reload preservation!
        BlueprintGraph g{};
        g.name = "VerifierFixesBP";
        g.variables.push_back(BlueprintVariable{"dot_out", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
        g.variables.push_back(BlueprintVariable{"len_out", BlueprintPinType::Float, BlueprintValue::make_float(0.0f)});
        g.variables.push_back(BlueprintVariable{"cross_out", BlueprintPinType::Vec3, BlueprintValue::make_vec3({0, 0, 0})});
        g.variables.push_back(BlueprintVariable{"first_payload", BlueprintPinType::String, BlueprintValue::make_string("init")});
        g.variables.push_back(BlueprintVariable{"latest_payload", BlueprintPinType::String, BlueprintValue::make_string("none")});
        g.variables.push_back(BlueprintVariable{"last_other", BlueprintPinType::Entity, BlueprintValue::make_entity(0ULL)});

        BlueprintNode n_init{}; n_init.id = 1u; n_init.kind = BlueprintNodeKind::OnInit;
        BlueprintNode n_a{}; n_a.id = 2u; n_a.kind = BlueprintNodeKind::ConstVec3; n_a.vec3_param = {3.0f, 4.0f, 0.0f};
        BlueprintNode n_b{}; n_b.id = 3u; n_b.kind = BlueprintNodeKind::ConstVec3; n_b.vec3_param = {0.0f, 1.0f, 0.0f};
        BlueprintNode n_dot{}; n_dot.id = 4u; n_dot.kind = BlueprintNodeKind::Vec3Math; n_dot.op = "dot";
        BlueprintNode n_len{}; n_len.id = 5u; n_len.kind = BlueprintNodeKind::Vec3Math; n_len.op = "length";
        BlueprintNode n_crs{}; n_crs.id = 6u; n_crs.kind = BlueprintNodeKind::Vec3Math; n_crs.op = "cross";
        BlueprintNode n_sdot{}; n_sdot.id = 7u; n_sdot.kind = BlueprintNodeKind::SetVar; n_sdot.str_param = "dot_out";
        BlueprintNode n_slen{}; n_slen.id = 8u; n_slen.kind = BlueprintNodeKind::SetVar; n_slen.str_param = "len_out";
        BlueprintNode n_scrs{}; n_scrs.id = 9u; n_scrs.kind = BlueprintNodeKind::SetVar; n_scrs.str_param = "cross_out";
        BlueprintNode n_burst{}; n_burst.id = 10u; n_burst.kind = BlueprintNodeKind::TriggerParticleBurst;
        n_burst.str_param = "BeaconVfx"; n_burst.int_param = 48;
        BlueprintNode n_emit{}; n_emit.id = 11u; n_emit.kind = BlueprintNodeKind::EmitEvent;
        n_emit.str_param = "vault_signal"; n_emit.float_param = 7.0f;
        n_emit.set_input_default("payload", BlueprintValue::make_string("sanctum_key_48"));

        BlueprintNode n_ev{}; n_ev.id = 12u; n_ev.kind = BlueprintNodeKind::OnCustomEvent; n_ev.str_param = "vault_signal";
        BlueprintNode n_do1{}; n_do1.id = 13u; n_do1.kind = BlueprintNodeKind::DoOnce;
        BlueprintNode n_set_first{}; n_set_first.id = 14u; n_set_first.kind = BlueprintNodeKind::SetVar; n_set_first.str_param = "first_payload";
        BlueprintNode n_seq{}; n_seq.id = 15u; n_seq.kind = BlueprintNodeKind::Sequence;
        BlueprintNode n_set_latest{}; n_set_latest.id = 16u; n_set_latest.kind = BlueprintNodeKind::SetVar; n_set_latest.str_param = "latest_payload";

        BlueprintNode n_trig{}; n_trig.id = 17u; n_trig.kind = BlueprintNodeKind::OnTriggerEnter;
        BlueprintNode n_set_ent{}; n_set_ent.id = 18u; n_set_ent.kind = BlueprintNodeKind::SetVar; n_set_ent.str_param = "last_other";

        g.nodes = {n_init, n_a, n_b, n_dot, n_len, n_crs, n_sdot, n_slen, n_scrs,
                   n_burst, n_emit, n_ev, n_do1, n_set_first, n_seq, n_set_latest, n_trig, n_set_ent};
        g.links = {
            BlueprintLink{1u, "exec", 7u, "exec", true},
            BlueprintLink{7u, "exec", 8u, "exec", true},
            BlueprintLink{8u, "exec", 9u, "exec", true},
            BlueprintLink{9u, "exec", 10u, "exec", true},
            BlueprintLink{10u, "exec", 11u, "exec", true},
            BlueprintLink{2u, "value", 4u, "a", false},
            BlueprintLink{3u, "value", 4u, "b", false},
            BlueprintLink{4u, "scalar_out", 7u, "value", false},
            BlueprintLink{2u, "value", 5u, "a", false},
            BlueprintLink{5u, "scalar_out", 8u, "value", false},
            BlueprintLink{2u, "value", 6u, "a", false},
            BlueprintLink{3u, "value", 6u, "b", false},
            BlueprintLink{6u, "result", 9u, "value", false},
            BlueprintLink{12u, "exec", 15u, "exec", true},
            BlueprintLink{15u, "then_0", 13u, "exec", true},
            BlueprintLink{13u, "completed", 14u, "exec", true},
            BlueprintLink{15u, "then_1", 16u, "exec", true},
            BlueprintLink{12u, "payload", 14u, "value", false},
            BlueprintLink{12u, "payload", 16u, "value", false},
            BlueprintLink{17u, "exec", 18u, "exec", true},
            BlueprintLink{17u, "other", 18u, "value", false}
        };

        STRATUM_EXPECT_TRUE(validate_blueprint_graph(g).has_value());

        ecs::World world;
        physics::PhysicsWorld physics;
        platform::InputSystem input;
        ScriptSystem sys;

        uint32_t captured_burst_count = 0u;
        ScriptSystem::BlueprintRuntimeHooks hooks{};
        hooks.on_particle_burst = [&](ecs::Entity, std::string_view, uint32_t count) -> bool {
            captured_burst_count = count;
            return true;
        };
        sys.set_blueprint_hooks(std::move(hooks));

        auto sid = sys.load_script("verifier_fixes.stbp", format_stbp(g));
        STRATUM_EXPECT_TRUE(sid.has_value());
        const ecs::Entity actor = spawn_entity(world, "VaultActor", {0.0f, 0.0f, 0.0f});
        const ecs::Entity hero = spawn_entity(world, "Hero", {1.0f, 0.0f, 0.0f});
        STRATUM_EXPECT_TRUE(sys.bind_entity(world, actor, *sid).has_value());

        // Tick 1: OnInit runs dot/length/cross, triggers 48-particle burst, emits vault_signal("sanctum_key_48")
        sys.update(world, physics, input, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(captured_burst_count, 48u);

        // Dispatch a second direct custom event with a different payload; first_payload must NOT be clobbered!
        sys.dispatch_custom_event(world, physics, input, nullptr, "vault_signal", 9.0f, "second_override_99", 1.0f / 60.0f);
        // Dispatch trigger enter so last_other stores `hero.packed()`
        sys.dispatch_trigger_enter(world, physics, input, nullptr, actor, hero, 1.0f / 60.0f);

        auto w1 = sys.inspect_entity_variables(world, actor);
        STRATUM_EXPECT_NEAR(find_watch(w1, "dot_out")->float_val, 4.0, 1e-4);
        STRATUM_EXPECT_NEAR(find_watch(w1, "len_out")->float_val, 5.0, 1e-4);
        STRATUM_EXPECT_NEAR(find_watch(w1, "cross_out")->vec3_val.z, 3.0, 1e-4);
        STRATUM_EXPECT_EQ(find_watch(w1, "first_payload")->string_val, std::string("sanctum_key_48"));
        STRATUM_EXPECT_EQ(find_watch(w1, "latest_payload")->string_val, std::string("second_override_99"));
        STRATUM_EXPECT_EQ(find_watch(w1, "last_other")->entity_val, hero.packed());

        // 3. Hot-reload with REORDERED variables + new String & Entity variables:
        //    live String (`first_payload`, `latest_payload`) AND Entity (`last_other`) values MUST survive!
        BlueprintGraph g2{};
        g2.name = "VerifierFixesBP";
        g2.variables = {
            BlueprintVariable{"extra_str", BlueprintPinType::String, BlueprintValue::make_string("brand_new")},
            BlueprintVariable{"latest_payload", BlueprintPinType::String, BlueprintValue::make_string("reset_fail")},
            BlueprintVariable{"first_payload", BlueprintPinType::String, BlueprintValue::make_string("reset_fail")},
            BlueprintVariable{"extra_ent", BlueprintPinType::Entity, BlueprintValue::make_entity(0ULL)},
            BlueprintVariable{"last_other", BlueprintPinType::Entity, BlueprintValue::make_entity(0ULL)},
            BlueprintVariable{"dot_out", BlueprintPinType::Float, BlueprintValue::make_float(-1.0f)}
        };
        BlueprintNode idle_node{};
        idle_node.id = 1u;
        idle_node.kind = BlueprintNodeKind::OnUpdate;
        idle_node.title = "Idle";
        g2.nodes = {idle_node};
        STRATUM_EXPECT_TRUE(sys.reload_script(*sid, format_stbp(g2)).has_value());

        auto w2 = sys.inspect_entity_variables(world, actor);
        STRATUM_EXPECT_EQ(find_watch(w2, "extra_str")->string_val, std::string("brand_new"));
        STRATUM_EXPECT_EQ(find_watch(w2, "first_payload")->string_val, std::string("sanctum_key_48"));
        STRATUM_EXPECT_EQ(find_watch(w2, "latest_payload")->string_val, std::string("second_override_99"));
        STRATUM_EXPECT_EQ(find_watch(w2, "extra_ent")->entity_val, STRATUM_SCRIPT_NULL_ENTITY);
        STRATUM_EXPECT_EQ(find_watch(w2, "last_other")->entity_val, hero.packed());
        STRATUM_EXPECT_NEAR(find_watch(w2, "dot_out")->float_val, 4.0, 1e-4);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_blueprint: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
