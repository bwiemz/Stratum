#include "stratum/ai/ai_system.hpp"
#include "stratum/ai/behavior_tree.hpp"
#include "stratum/ai/blackboard.hpp"
#include "stratum/ai/perception.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::ai;

namespace {

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const char* prefix) {
        static std::atomic<uint64_t> seq{0u};
        path = core::os_temp_dir() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" +
                std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

BehaviorTreeAsset make_all_nodes_bt() {
    BehaviorTreeAsset bt{};
    bt.version = kCurrentBtVersion;
    bt.name = "AllNodesBT";
    bt.root_id = 1u;

    BtNode root{};
    root.id = 1u; root.kind = BtNodeKind::Selector; root.name = "RootSel";
    root.children = {2u, 11u};

    BtNode cond{};
    cond.id = 2u; cond.kind = BtNodeKind::Condition; cond.name = "ThreatCond";
    cond.children.assign(1u, 3u);
    cond.bb_key = "threat_level";
    cond.compare_op = BtCompareOp::GreaterEqual;
    cond.value = BlackboardValue::make_float(0.25f);

    BtNode seq{};
    seq.id = 3u; seq.kind = BtNodeKind::Sequence; seq.name = "AlertSeq";
    seq.children = {4u, 5u, 6u, 7u, 8u, 9u, 10u};

    BtNode par{};
    par.id = 4u; par.kind = BtNodeKind::Parallel; par.name = "ParallelPrep";
    par.parallel_policy = BtParallelPolicy::RequireAll;
    par.children = {14u, 15u};

    BtNode inv{};
    inv.id = 5u; inv.kind = BtNodeKind::Inverter; inv.name = "InvMissing";
    inv.children.assign(1u, 16u);

    BtNode rep{};
    rep.id = 6u; rep.kind = BtNodeKind::Repeater; rep.name = "RepSet";
    rep.repeat_count = 2u; rep.stop_on_failure = true;
    rep.children.assign(1u, 17u);

    BtNode cd{};
    cd.id = 7u; cd.kind = BtNodeKind::Cooldown; cd.name = "CalloutCd";
    cd.duration_sec = 1e-7f; // Also verifies tiny non-zero float precision roundtrip!
    cd.children.assign(1u, 18u);

    BtNode move{};
    move.id = 8u; move.kind = BtNodeKind::MoveTo; move.name = "Approach";
    move.target_key = "target_pos";
    move.target_pos = {1.0f, 0.0f, 2.0f};
    move.arrival_tolerance = 0.4f;
    move.speed_scale = 1.25f;

    BtNode anim{};
    anim.id = 9u; anim.kind = BtNodeKind::SetAnimParam; anim.name = "SetAlertAnim";
    anim.anim_param_name = "alert";
    anim.anim_param_type = animation::AnimGraphParamType::Float;
    anim.anim_float_val = 0.9f;

    BtNode custom{};
    custom.id = 10u; custom.kind = BtNodeKind::CustomLeaf; custom.name = "PluginAction";
    custom.custom_type = "demo.ping";
    custom.custom_args = {{"mode", "fast"}, {"power", "42"}};

    BtNode fallback{};
    fallback.id = 11u; fallback.kind = BtNodeKind::Sequence; fallback.name = "IdleSeq";
    fallback.children = {12u, 13u};

    BtNode wait{};
    wait.id = 12u; wait.kind = BtNodeKind::Wait; wait.name = "IdleWait";
    wait.duration_sec = 0.25f;

    BtNode clr{};
    clr.id = 13u; clr.kind = BtNodeKind::ClearBlackboard; clr.name = "ClearNote";
    clr.bb_key = "temp_note";

    BtNode set_lit{};
    set_lit.id = 14u; set_lit.kind = BtNodeKind::SetBlackboard; set_lit.name = "SetMaxInt";
    set_lit.bb_key = "score";
    set_lit.value = BlackboardValue::make_int(std::numeric_limits<int32_t>::max());

    BtNode set_copy{};
    set_copy.id = 15u; set_copy.kind = BtNodeKind::SetBlackboard; set_copy.name = "CopyPos";
    set_copy.bb_key = "saved_pos";
    set_copy.bb_source_key = "target_pos";

    BtNode cond_not_set{};
    cond_not_set.id = 16u; cond_not_set.kind = BtNodeKind::Condition; cond_not_set.name = "NotSetCheck";
    cond_not_set.bb_key = "missing_key";
    cond_not_set.compare_op = BtCompareOp::NotSet;
    cond_not_set.children.assign(1u, 19u);

    BtNode set_str{};
    set_str.id = 17u; set_str.kind = BtNodeKind::SetBlackboard; set_str.name = "SetTag";
    set_str.bb_key = "state";
    set_str.value = BlackboardValue::make_string("engaging");

    BtNode emit{};
    emit.id = 18u; emit.kind = BtNodeKind::EmitSound; emit.name = "Shout";
    emit.sound_loudness = 2.5f;
    emit.sound_tag = "alert_shout";

    BtNode wait_zero{};
    wait_zero.id = 19u; wait_zero.kind = BtNodeKind::Wait; wait_zero.name = "NoopWait";
    wait_zero.duration_sec = 0.0f;

    bt.nodes = {
        root, cond, seq, par, inv, rep, cd, move, anim, custom,
        fallback, wait, clr, set_lit, set_copy, cond_not_set, set_str, emit, wait_zero
    };
    return bt;
}

nav::NavGeometryInput make_flat_floor_nav_geom(float half_extent = 10.0f) {
    nav::NavGeometryInput geom{};
    geom.add_plane(Vec3::zero(), half_extent, half_extent);
    return geom;
}

} // namespace

STRATUM_TEST(blackboard_typed_values_dirty_flags_json_and_stsave_roundtrip) {
    {
        Blackboard bb;
        const ecs::Entity e1{7u, 2u};
        STRATUM_EXPECT_TRUE(bb.set_bool("alert", true));
        STRATUM_EXPECT_TRUE(bb.set_int("count", 16777217));
        STRATUM_EXPECT_TRUE(bb.set_float("threat", 0.85f));
        STRATUM_EXPECT_TRUE(bb.set_vec3("target_pos", Vec3(1.5f, 0.0f, -2.5f)));
        STRATUM_EXPECT_TRUE(bb.set_entity("target", e1));
        STRATUM_EXPECT_TRUE(bb.set_string("mode", "investigate"));

        // Non-finite floats/Vec3 and empty keys rejected without mutating
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_FALSE(bb.set_bool("", true));
        STRATUM_EXPECT_FALSE(bb.set_float("threat", nan_v));
        STRATUM_EXPECT_FALSE(bb.set_float("threat", inf_v));
        STRATUM_EXPECT_FALSE(bb.set_vec3("target_pos", Vec3(nan_v, 0.0f, 0.0f)));
        STRATUM_EXPECT_NEAR(*bb.get_float("threat"), 0.85f, 1e-6f);

        // Dirty tracking & deterministic ordered dirty_keys()
        STRATUM_EXPECT_TRUE(bb.any_dirty());
        STRATUM_EXPECT_TRUE(bb.is_dirty("alert"));
        STRATUM_EXPECT_EQ(bb.dirty_keys().size(), 6u);
        bb.clear_dirty("alert");
        STRATUM_EXPECT_FALSE(bb.is_dirty("alert"));
        // Setting identical value does NOT re-dirty
        STRATUM_EXPECT_TRUE(bb.set_bool("alert", true));
        STRATUM_EXPECT_FALSE(bb.is_dirty("alert"));
        // Changing value DOES re-dirty
        STRATUM_EXPECT_TRUE(bb.set_bool("alert", false));
        STRATUM_EXPECT_TRUE(bb.is_dirty("alert"));

        // MemoryTag::AI actively tracked while live
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::AI).current_bytes > 0ULL);

        // Lossless JSON roundtrip with persistent EntityId mapping
        const scene::EntityId pid1{0x1111ULL, 0x2222ULL};
        auto to_pid = [&](ecs::Entity e) { return (e == e1) ? pid1 : scene::EntityId{}; };
        auto from_pid = [&](scene::EntityId id) { return (id == pid1) ? e1 : ecs::Entity::null(); };

        const scene::JsonValue j = bb.to_json(to_pid);
        Blackboard bb_json;
        STRATUM_EXPECT_TRUE(bb_json.from_json(j, from_pid).has_value());
        STRATUM_EXPECT_EQ(bb_json, bb);
        STRATUM_EXPECT_EQ(bb_json.compute_hash(), bb.compute_hash());
        STRATUM_EXPECT_EQ(*bb_json.get_int("count"), 16777217);
        STRATUM_EXPECT_EQ(*bb_json.get_entity("target"), e1);

        // SaveBlackboardEntry roundtrip
        std::vector<scene::SaveBlackboardEntry> saved;
        bb.to_save_entries(saved, to_pid);
        Blackboard bb_save;
        bb_save.from_save_entries(saved, from_pid);
        STRATUM_EXPECT_EQ(bb_save, bb);
        STRATUM_EXPECT_EQ(bb_save.compute_hash(), bb.compute_hash());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(stbt_dsl_and_json_roundtrip_all_nodes_and_validation) {
    TempDirGuard tmp("stbt_roundtrip");
    const BehaviorTreeAsset orig = make_all_nodes_bt();
    STRATUM_EXPECT_TRUE(validate_behavior_tree(orig).has_value());
    const uint64_t h0 = compute_behavior_tree_hash(orig);
    STRATUM_EXPECT_TRUE(h0 != 0ULL);

    // 1. Text DSL atomic save + load roundtrip (incl. 1e-7f cooldown & INT32_MAX)
    const fs::path dsl_path = tmp.path / "all_nodes.stbt";
    STRATUM_EXPECT_TRUE(save_stbt(dsl_path, orig).has_value());
    auto loaded_dsl = load_stbt(dsl_path);
    STRATUM_EXPECT_TRUE(loaded_dsl.has_value());
    if (loaded_dsl) {
        STRATUM_EXPECT_EQ(*loaded_dsl, orig);
        STRATUM_EXPECT_EQ(compute_behavior_tree_hash(*loaded_dsl), h0);
    }

    // 2. Lossless JSON roundtrip + JSON file loading via load_stbt
    const scene::JsonValue j = bt_to_json(orig);
    auto from_j = bt_from_json(j);
    STRATUM_EXPECT_TRUE(from_j.has_value());
    if (from_j) {
        STRATUM_EXPECT_EQ(*from_j, orig);
        STRATUM_EXPECT_EQ(compute_behavior_tree_hash(*from_j), h0);
    }
    const fs::path json_path = tmp.path / "all_nodes.stbt.json";
    {
        std::ofstream ofs(json_path, std::ios::binary | std::ios::trunc);
        ofs << scene::dump_json(j, 2);
    }
    auto loaded_json = load_stbt(json_path);
    STRATUM_EXPECT_TRUE(loaded_json.has_value());
    if (loaded_json) {
        STRATUM_EXPECT_EQ(*loaded_json, orig);
    }

    // 3. Strict validation rejections: cycles, shared-parent DAG, decorator/leaf/composite arity, NaN, future version
    // Self-loop
    {
        BehaviorTreeAsset bad{};
        bad.name = "SelfLoop"; bad.root_id = 1u;
        BtNode n{}; n.id = 1u; n.kind = BtNodeKind::Sequence; n.name = "S"; n.children.assign(1u, 1u);
        bad.nodes.assign(1u, n);
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());
    }
    // 2-node cycle (root -> 2 -> 3 -> 2)
    {
        BehaviorTreeAsset bad{};
        bad.name = "Cycle"; bad.root_id = 1u;
        BtNode n1{}; n1.id = 1u; n1.kind = BtNodeKind::Sequence; n1.name = "R"; n1.children.assign(1u, 2u);
        BtNode n2{}; n2.id = 2u; n2.kind = BtNodeKind::Inverter; n2.name = "A"; n2.children.assign(1u, 3u);
        BtNode n3{}; n3.id = 3u; n3.kind = BtNodeKind::Inverter; n3.name = "B"; n3.children.assign(1u, 2u);
        bad.nodes = {n1, n2, n3};
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());
    }
    // Shared-parent diamond DAG (must be strict tree!)
    {
        BehaviorTreeAsset bad{};
        bad.name = "Diamond"; bad.root_id = 1u;
        BtNode n1{}; n1.id = 1u; n1.kind = BtNodeKind::Selector; n1.name = "R"; n1.children = {2u, 3u};
        BtNode n2{}; n2.id = 2u; n2.kind = BtNodeKind::Inverter; n2.name = "A"; n2.children.assign(1u, 4u);
        BtNode n3{}; n3.id = 3u; n3.kind = BtNodeKind::Inverter; n3.name = "B"; n3.children.assign(1u, 4u);
        BtNode n4{}; n4.id = 4u; n4.kind = BtNodeKind::Wait; n4.name = "Leaf";
        bad.nodes = {n1, n2, n3, n4};
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());
    }
    // Decorator with 0 or 2 children
    {
        BehaviorTreeAsset bad{};
        bad.name = "DecArity"; bad.root_id = 1u;
        BtNode n1{}; n1.id = 1u; n1.kind = BtNodeKind::Inverter; n1.name = "Inv"; n1.children = {2u, 3u};
        BtNode n2{}; n2.id = 2u; n2.kind = BtNodeKind::Wait; n2.name = "W1";
        BtNode n3{}; n3.id = 3u; n3.kind = BtNodeKind::Wait; n3.name = "W2";
        bad.nodes = {n1, n2, n3};
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());
    }
    // Leaf with child
    {
        BehaviorTreeAsset bad{};
        bad.name = "LeafChild"; bad.root_id = 1u;
        BtNode n1{}; n1.id = 1u; n1.kind = BtNodeKind::Wait; n1.name = "W1"; n1.children.assign(1u, 2u);
        BtNode n2{}; n2.id = 2u; n2.kind = BtNodeKind::Wait; n2.name = "W2";
        bad.nodes = {n1, n2};
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());
    }
    // NaN duration & future version
    {
        BehaviorTreeAsset bad = orig;
        bad.nodes[11].duration_sec = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(validate_behavior_tree(bad).has_value());

        BehaviorTreeAsset fut = orig;
        fut.version = kCurrentBtVersion + 9u;
        auto r = validate_behavior_tree(fut);
        STRATUM_EXPECT_FALSE(r.has_value());
        if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::Unsupported);
    }
    // Truncated / trailing DSL rejected
    STRATUM_EXPECT_FALSE(parse_stbt("behavior_tree \"T\" { version: 1, root: 1").has_value());
    STRATUM_EXPECT_FALSE(parse_stbt("behavior_tree \"T\" { version: 1, root: 1, node 1 \"W\" { kind: Wait } } junk").has_value());

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(behavior_tree_runtime_composites_decorators_leaves_and_custom_registry) {
    {
        // 1. Test Selector reactive preemption + Condition + Cooldown + Wait + SetBlackboard + ClearBlackboard + CustomLeaf + EmitSound + SetAnimParam
        BehaviorTreeAsset bt{};
        bt.name = "ReactiveGuard";
        bt.root_id = 1u;

        BtNode root{}; root.id = 1u; root.kind = BtNodeKind::Selector; root.name = "Root"; root.children = {2u, 10u};
        BtNode cond{}; cond.id = 2u; cond.kind = BtNodeKind::Condition; cond.name = "HasAlert";
        cond.children.assign(1u, 3u); cond.bb_key = "alert"; cond.compare_op = BtCompareOp::Equal; cond.value = BlackboardValue::make_bool(true);

        BtNode seq{}; seq.id = 3u; seq.kind = BtNodeKind::Sequence; seq.name = "AlertSeq"; seq.children = {4u, 5u, 6u, 7u};
        BtNode cd{}; cd.id = 4u; cd.kind = BtNodeKind::Cooldown; cd.name = "ShoutCd"; cd.duration_sec = 0.5f; cd.children.assign(1u, 8u);
        BtNode emit{}; emit.id = 8u; emit.kind = BtNodeKind::EmitSound; emit.name = "Shout"; emit.sound_loudness = 2.0f; emit.sound_tag = "horn";
        BtNode anim{}; anim.id = 5u; anim.kind = BtNodeKind::SetAnimParam; anim.name = "AnimAlert";
        anim.anim_param_name = "speed"; anim.anim_param_type = animation::AnimGraphParamType::Float; anim.anim_float_val = 1.0f;
        BtNode cust{}; cust.id = 6u; cust.kind = BtNodeKind::CustomLeaf; cust.name = "PluginHook";
        cust.custom_type = "plugin.counter"; cust.custom_args = {{"step", "3"}};
        BtNode setb{}; setb.id = 7u; setb.kind = BtNodeKind::SetBlackboard; setb.name = "SetDone";
        setb.bb_key = "branch"; setb.value = BlackboardValue::make_string("alert");

        BtNode idle_seq{}; idle_seq.id = 10u; idle_seq.kind = BtNodeKind::Sequence; idle_seq.name = "IdleSeq"; idle_seq.children = {11u, 12u};
        BtNode set_idle{}; set_idle.id = 11u; set_idle.kind = BtNodeKind::SetBlackboard; set_idle.name = "SetIdle";
        set_idle.bb_key = "branch"; set_idle.value = BlackboardValue::make_string("idle");
        BtNode wait_idle{}; wait_idle.id = 12u; wait_idle.kind = BtNodeKind::Wait; wait_idle.name = "IdleWait"; wait_idle.duration_sec = 1.0f;

        bt.nodes = {root, cond, seq, cd, emit, anim, cust, setb, idle_seq, set_idle, wait_idle};

        BtInstance inst;
        STRATUM_EXPECT_TRUE(inst.init(bt).has_value());

        Blackboard bb;
        BtLeafRegistry reg;
        int custom_calls = 0;
        STRATUM_EXPECT_TRUE(reg.register_leaf_node("plugin.counter",
            [&](const BtNode& n, float, BtTickContext& c, BtNodeMemory&) {
                ++custom_calls;
                const int inc = std::stoi(n.custom_args.at("step"));
                const int prev = c.blackboard->get_int("counter").value_or(0);
                (void)c.blackboard->set_int("counter", prev + inc);
                return BtStatus::Success;
            }));

        int sound_emits = 0;
        float last_anim_speed = -1.0f;
        BtTickContext ctx{};
        ctx.blackboard = &bb;
        ctx.leaf_registry = &reg;
        ctx.on_emit_sound = [&](ecs::Entity, Vec3, float, std::string_view) { ++sound_emits; };
        ctx.on_set_anim_param = [&](ecs::Entity, std::string_view, animation::AnimGraphParamType, float fv, int32_t, bool) {
            last_anim_speed = fv;
        };

        // Initially alert is false -> runs IdleSeq (Wait is Running)
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Running);
        STRATUM_EXPECT_EQ(*bb.get_string("branch"), "idle");
        STRATUM_EXPECT_EQ(sound_emits, 0);

        // Trigger alert=true -> Selector reactively preempts Running IdleWait & executes AlertSeq!
        STRATUM_EXPECT_TRUE(bb.set_bool("alert", true));
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Success);
        STRATUM_EXPECT_EQ(*bb.get_string("branch"), "alert");
        STRATUM_EXPECT_EQ(sound_emits, 1);
        STRATUM_EXPECT_NEAR(last_anim_speed, 1.0f, 1e-5f);
        STRATUM_EXPECT_EQ(custom_calls, 1);
        STRATUM_EXPECT_EQ(*bb.get_int("counter"), 3);

        // Immediate next tick: ShoutCd (0.5s) is on cooldown -> AlertSeq fails -> falls back to IdleSeq!
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Running);
        STRATUM_EXPECT_EQ(*bb.get_string("branch"), "idle");
        STRATUM_EXPECT_EQ(sound_emits, 1);

        // Advance past cooldown (4 x 0.1s more -> 0.5s total) -> ShoutCd ready again!
        for (int i = 0; i < 3; ++i) (void)inst.tick(0.1f, ctx);
        STRATUM_EXPECT_EQ(inst.tick(0.15f, ctx), BtStatus::Success);
        STRATUM_EXPECT_EQ(sound_emits, 2);
        STRATUM_EXPECT_EQ(*bb.get_int("counter"), 6);

        // 2. Parallel (RequireAll vs RequireOne) + Inverter + Repeater + ClearBlackboard
        BehaviorTreeAsset par_bt{};
        par_bt.name = "ParRepTest";
        par_bt.root_id = 1u;
        BtNode p_root{}; p_root.id = 1u; p_root.kind = BtNodeKind::Parallel; p_root.name = "Par";
        p_root.parallel_policy = BtParallelPolicy::RequireAll; p_root.children = {2u, 3u};
        BtNode p_rep{}; p_rep.id = 2u; p_rep.kind = BtNodeKind::Repeater; p_rep.name = "Rep2";
        p_rep.repeat_count = 2u; p_rep.children.assign(1u, 4u);
        BtNode p_inc{}; p_inc.id = 4u; p_inc.kind = BtNodeKind::CustomLeaf; p_inc.name = "Inc";
        p_inc.custom_type = "plugin.counter"; p_inc.custom_args = {{"step", "1"}};
        BtNode p_inv{}; p_inv.id = 3u; p_inv.kind = BtNodeKind::Inverter; p_inv.name = "Inv";
        p_inv.children.assign(1u, 5u);
        BtNode p_cond_fail{}; p_cond_fail.id = 5u; p_cond_fail.kind = BtNodeKind::Condition; p_cond_fail.name = "FailCond";
        p_cond_fail.bb_key = "never_set"; p_cond_fail.compare_op = BtCompareOp::IsSet; p_cond_fail.children.assign(1u, 6u);
        BtNode p_clr{}; p_clr.id = 6u; p_clr.kind = BtNodeKind::ClearBlackboard; p_clr.name = "Clr"; p_clr.bb_key = "counter";
        par_bt.nodes = {p_root, p_rep, p_inc, p_inv, p_cond_fail, p_clr};

        BtInstance p_inst;
        STRATUM_EXPECT_TRUE(p_inst.init(par_bt).has_value());
        STRATUM_EXPECT_EQ(p_inst.tick(0.016f, ctx), BtStatus::Running); // Rep2 1/2
        STRATUM_EXPECT_EQ(p_inst.tick(0.016f, ctx), BtStatus::Success); // Rep2 2/2 & Inv(Failure)=Success!
        STRATUM_EXPECT_EQ(*bb.get_int("counter"), 8);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ai_perception_sight_los_wall_occlusion_hearing_memory_decay_and_threat_ranking) {
    {
        physics::PhysicsWorld phys;
        // Solid wall at X = 0, Z = 0 blocking LOS between guard (-4, 0, 0) and player (+4, 0, 0)
        physics::BodyDesc wall_desc{};
        wall_desc.type = ecs::BodyType::Static;
        wall_desc.position = Vec3(0.0f, 1.5f, 0.0f);
        wall_desc.collider = physics::ColliderShape::box(Vec3(0.5f, 2.0f, 2.0f));
        wall_desc.collision_layer = 1u;
        wall_desc.collision_mask = 0xFFFFFFFFu;
        const auto wall_body = phys.create_body(wall_desc);
        STRATUM_EXPECT_TRUE(phys.is_valid_body(wall_body));

        PerceptionSystem perc;
        Blackboard bb;

        const ecs::Entity guard_ent{1u, 1u};
        const ecs::Entity player_ent{2u, 1u};
        const ecs::Entity decoy_ent{3u, 1u};

        PerceptionAgentView guard{};
        guard.entity = guard_ent;
        guard.position = Vec3(-4.0f, 0.0f, 0.0f);
        guard.forward = Vec3(1.0f, 0.0f, 0.0f); // Facing +X toward wall & player
        guard.config.sight_range = 15.0f;
        guard.config.fov_deg = 90.0f;
        guard.config.eye_height = 1.4f;
        guard.config.hearing_range = 12.0f;
        guard.config.hearing_threshold = 0.25f;
        guard.config.memory_duration_sec = 1.0f;
        guard.config.los_collision_mask = 1u;
        guard.config.team_id = 1u;

        // 1. Target directly behind solid wall -> OCCLUDED by PhysicsWorld raycast!
        PerceivableTarget behind_wall{player_ent, Vec3(4.0f, 0.0f, 0.0f), 0.9f, 0u, 1.0f};
        perc.update({&guard, 1u}, {&behind_wall, 1u}, &phys, 1.0f / 60.0f);
        perc.write_to_blackboard(guard_ent, bb);
        STRATUM_EXPECT_FALSE(perc.has_active_threat(guard_ent));
        STRATUM_EXPECT_FALSE(*bb.get_bool("has_target"));

        // 2. Target outside FOV cone (behind guard at -8, 0, 0) -> NOT seen!
        PerceivableTarget behind_fov{player_ent, Vec3(-8.0f, 0.0f, 0.0f), 0.9f, 0u, 1.0f};
        perc.update({&guard, 1u}, {&behind_fov, 1u}, &phys, 1.0f / 60.0f);
        STRATUM_EXPECT_FALSE(perc.has_active_threat(guard_ent));

        // 3. Sound stimulus: too far/quiet -> NOT heard; loud footstep within hearing_range -> HEARD!
        STRATUM_EXPECT_FALSE(perc.report_sound_stimulus(Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f), 1.0f));
        STRATUM_EXPECT_FALSE(perc.report_sound_stimulus(Vec3(0.0f, 0.0f, 0.0f), 0.0f));
        STRATUM_EXPECT_TRUE(perc.report_sound_stimulus(Vec3(6.5f, 0.0f, 0.0f), 0.5f, decoy_ent, "whisper", 0u)); // atten=0.125 -> 0.0625 < 0.25
        perc.update({&guard, 1u}, {}, &phys, 1.0f / 60.0f);
        STRATUM_EXPECT_FALSE(perc.has_active_threat(guard_ent));

        STRATUM_EXPECT_TRUE(perc.report_sound_stimulus(Vec3(-1.0f, 0.0f, 2.0f), 1.0f, decoy_ent, "footstep", 0u)); // dist=3.6, atten=0.70 -> 0.70 >= 0.25
        perc.update({&guard, 1u}, {}, &phys, 1.0f / 60.0f);
        perc.write_to_blackboard(guard_ent, bb);
        STRATUM_EXPECT_TRUE(perc.has_active_threat(guard_ent));
        STRATUM_EXPECT_TRUE(*bb.get_bool("has_target"));
        STRATUM_EXPECT_EQ(*bb.get_string("last_stimulus_kind"), "hearing");
        STRATUM_EXPECT_EQ(*bb.get_entity("target_entity"), decoy_ent);

        // 4. Open Sight target enters LOS (offset past wall at Z = 5.0 -> clear ray) -> Threat ranking prioritizes Sight over Hearing!
        PerceivableTarget open_sight{player_ent, Vec3(2.0f, 0.0f, 4.5f), 0.9f, 0u, 1.0f};
        perc.update({&guard, 1u}, {&open_sight, 1u}, &phys, 1.0f / 60.0f);
        perc.write_to_blackboard(guard_ent, bb);
        const auto top = perc.highest_threat(guard_ent);
        STRATUM_EXPECT_TRUE(top.has_value());
        if (top) {
            STRATUM_EXPECT_EQ(top->target, player_ent);
            STRATUM_EXPECT_EQ(top->kind, StimulusKind::Sight);
            STRATUM_EXPECT_TRUE(top->threat_score > 0.5f);
        }
        STRATUM_EXPECT_EQ(*bb.get_string("last_stimulus_kind"), "sight");
        STRATUM_EXPECT_EQ(*bb.get_entity("target_entity"), player_ent);

        // 5. Memory decay over memory_duration_sec (1.0s): persists at 0.5s with lower threat, expires at 1.1s!
        const float peak_threat = *bb.get_float("threat_level");
        for (int i = 0; i < 30; ++i) {
            perc.update({&guard, 1u}, {}, &phys, 1.0f / 60.0f);
        }
        perc.write_to_blackboard(guard_ent, bb);
        STRATUM_EXPECT_TRUE(perc.has_active_threat(guard_ent));
        STRATUM_EXPECT_TRUE(*bb.get_float("threat_level") < peak_threat);

        for (int i = 0; i < 35; ++i) {
            perc.update({&guard, 1u}, {}, &phys, 1.0f / 60.0f);
        }
        perc.write_to_blackboard(guard_ent, bb);
        STRATUM_EXPECT_FALSE(perc.has_active_threat(guard_ent));
        STRATUM_EXPECT_FALSE(*bb.get_bool("has_target"));
        STRATUM_EXPECT_EQ(*bb.get_string("last_stimulus_kind"), "none");
        STRATUM_EXPECT_NEAR(*bb.get_float("threat_level"), 0.0f, 1e-6f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ai_moveto_crowd_character_controller_stsave_replay_determinism_and_packaging) {
    TempDirGuard tmp("ai_e2e_cpu");

    // Author a Guard BT with InvestigateThreat (Condition has_target -> MoveTo target_pos) | Patrol (MoveTo patrol_b -> Wait)
    BehaviorTreeAsset guard_bt{};
    guard_bt.name = "CpuGuardBT";
    guard_bt.root_id = 1u;
    BtNode n1{}; n1.id = 1u; n1.kind = BtNodeKind::Selector; n1.name = "Root"; n1.children = {2u, 6u};
    BtNode n2{}; n2.id = 2u; n2.kind = BtNodeKind::Condition; n2.name = "IfThreat";
    n2.children.assign(1u, 3u); n2.bb_key = "has_target"; n2.compare_op = BtCompareOp::Equal; n2.value = BlackboardValue::make_bool(true);
    BtNode n3{}; n3.id = 3u; n3.kind = BtNodeKind::Sequence; n3.name = "Chase"; n3.children = {4u, 5u};
    BtNode n4{}; n4.id = 4u; n4.kind = BtNodeKind::SetBlackboard; n4.name = "MarkChase";
    n4.bb_key = "mode"; n4.value = BlackboardValue::make_string("chase");
    BtNode n5{}; n5.id = 5u; n5.kind = BtNodeKind::MoveTo; n5.name = "MoveChase";
    n5.target_key = "target_pos"; n5.arrival_tolerance = 0.45f; n5.speed_scale = 1.0f;
    BtNode n6{}; n6.id = 6u; n6.kind = BtNodeKind::Sequence; n6.name = "Patrol"; n6.children = {7u, 8u, 9u};
    BtNode n7{}; n7.id = 7u; n7.kind = BtNodeKind::SetBlackboard; n7.name = "MarkPatrol";
    n7.bb_key = "mode"; n7.value = BlackboardValue::make_string("patrol");
    BtNode n8{}; n8.id = 8u; n8.kind = BtNodeKind::MoveTo; n8.name = "MovePatrol";
    n8.target_key = "patrol_b"; n8.arrival_tolerance = 0.45f; n8.speed_scale = 1.0f;
    BtNode n9{}; n9.id = 9u; n9.kind = BtNodeKind::Wait; n9.name = "Hold"; n9.duration_sec = 0.2f;
    guard_bt.nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9};

    // 1. Run identical 1.0s simulation at 30 Hz vs 120 Hz fixed-step clock -> bit-exact AI hash & CharacterController pos!
    auto run_sim_at_hz = [&](uint32_t frame_hz, uint64_t& out_ai_hash, Vec3& out_pos, bool test_save_reload) {
        ecs::World world;
        physics::PhysicsWorld phys;
        physics::BodyDesc floor{};
        floor.type = ecs::BodyType::Static;
        floor.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)phys.create_body(floor);

        nav::NavMesh navmesh;
        nav::NavMeshConfig ncfg{};
        ncfg.cell_size = 0.5f; ncfg.cell_height = 0.2f;
        ncfg.bounds_min = Float3{-12.0f, -1.0f, -12.0f};
        ncfg.bounds_max = Float3{12.0f, 4.0f, 12.0f};
        STRATUM_EXPECT_TRUE(navmesh.build(make_flat_floor_nav_geom(10.0f), ncfg).has_value());

        nav::CrowdManager crowd;
        crowd.init(&navmesh, 8u);

        const ecs::Entity guard_e = world.create_entity();
        world.add_component(guard_e, ecs::PersistentIdComponent{0xA1ULL, 0x01ULL});
        world.add_component(guard_e, ecs::TransformComponent{Float3{-3.0f, 0.9f, 0.0f}, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});
        world.add_component(guard_e, ecs::CharacterControllerComponent{});
        world.add_component(guard_e, ecs::NavAgentComponent{.max_speed = 4.0f});
        ecs::AiAgentComponent aic{};
        aic.sight_range = 12.0f; aic.fov_deg = 120.0f; aic.hearing_range = 14.0f;
        aic.hearing_threshold = 0.15f; aic.memory_duration_sec = 5.0f;
        aic.patrol_a = {-3.0f, 0.0f, 0.0f}; aic.patrol_b = {3.0f, 0.0f, 0.0f};
        aic.has_patrol = true; aic.enabled = true;
        world.add_component(guard_e, aic);

        const ecs::Entity intruder_e = world.create_entity();
        world.add_component(intruder_e, ecs::PersistentIdComponent{0xA1ULL, 0x02ULL});
        world.add_component(intruder_e, ecs::TransformComponent{Float3{2.5f, 0.9f, 3.0f}, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});

        physics::CharacterController cc;
        cc.set_position(Vec3(-3.0f, 0.9f, 0.0f));
        auto ah = crowd.add_agent(Vec3(-3.0f, 0.0f, 0.0f), nav::CrowdAgentParams{.max_speed = 4.0f}, guard_e);
        STRATUM_EXPECT_TRUE(ah.has_value());

        AiSystem ai;
        auto btid = ai.register_behavior_tree("ai/cpu_guard.stbt", guard_bt);
        STRATUM_EXPECT_TRUE(btid.has_value());
        STRATUM_EXPECT_TRUE(ai.bind_agent(guard_e, *btid).has_value());
        ai.set_agent_crowd_handle(guard_e, *ah);
        ai.set_agent_controller(guard_e, &cc);

        constexpr double kFixedDt = 1.0 / 60.0;
        constexpr float fdt = static_cast<float>(kFixedDt);
        const double raw_dt = 1.0 / static_cast<double>(frame_hz);
        double accum = 0.0;
        uint64_t tick = 0u;
        bool triggered_sound = false;
        bool verified_save = false;

        for (uint32_t f = 0u; f < frame_hz; ++f) {
            accum += raw_dt;
            while (accum + 1e-6 >= kFixedDt) {
                accum -= kFixedDt;
                ++tick;
                if (tick == 15u && !triggered_sound) {
                    triggered_sound = true;
                    STRATUM_EXPECT_TRUE(ai.report_sound_stimulus(Vec3(2.5f, 0.0f, 3.0f), 1.0f, intruder_e, "alarm", 0u));
                }
                crowd.compute_steering(fdt);
                ai.update(world, &phys, &crowd, fdt);

                // Mid-run Rank 19 .stsave binary + JSON lossless Blackboard/BT/Perception roundtrip
                if (test_save_reload && tick == 30u && !verified_save) {
                    verified_save = true;
                    const uint64_t hash_before = ai.compute_state_hash();
                    scene::SaveCaptureContext sctx{};
                    sctx.scene_uri = "CpuAiTest";
                    sctx.fixed_tick = tick;
                    scene::SaveCaptureHooks shooks{};
                    shooks.capture_ai_state = [&](ecs::Entity e, scene::SaveAiAgentState& io_st) {
                        ai.capture_agent_save_state(e, io_st, [&](ecs::Entity ent) {
                            const auto* p = world.get<ecs::PersistentIdComponent>(ent);
                            return p ? scene::EntityId{p->hi, p->lo} : scene::EntityId{};
                        });
                    };
                    auto cap = scene::capture_save_state(world, sctx, shooks);
                    STRATUM_EXPECT_TRUE(cap.has_value());

                    // Binary + JSON roundtrip
                    auto bin = scene::serialize_save_binary(*cap);
                    STRATUM_EXPECT_TRUE(bin.has_value());
                    auto bin_back = scene::deserialize_save_binary(*bin);
                    STRATUM_EXPECT_TRUE(bin_back.has_value());
                    auto jtxt = scene::serialize_save_json(*cap);
                    STRATUM_EXPECT_TRUE(jtxt.has_value());
                    auto j_back = scene::deserialize_save_json(*jtxt);
                    STRATUM_EXPECT_TRUE(j_back.has_value());
                    if (bin_back && j_back) {
                        STRATUM_EXPECT_EQ(*bin_back, *cap);
                        STRATUM_EXPECT_EQ(*j_back, *cap);
                    }

                    // Scramble AI state, restore from deserialized save, verify exact hash match!
                    (void)ai.get_blackboard(guard_e)->set_string("mode", "corrupted");
                    STRATUM_EXPECT_TRUE(ai.compute_state_hash() != hash_before);
                    scene::EntityMap emap{};
                    emap.by_id[{0xA1ULL, 0x01ULL}] = guard_e;
                    emap.by_id[{0xA1ULL, 0x02ULL}] = intruder_e;
                    scene::SaveRestoreHooks rhooks{};
                    rhooks.restore_ai_state = [&](ecs::Entity e, const scene::SaveAiAgentState& st) -> Status {
                        return ai.restore_agent_save_state(e, st, [&](scene::EntityId pid) {
                            auto it = emap.by_id.find(pid);
                            return (it != emap.by_id.end()) ? it->second : ecs::Entity::null();
                        });
                    };
                    STRATUM_EXPECT_TRUE(scene::restore_save_state(*bin_back, world, &emap, rhooks).has_value());
                    STRATUM_EXPECT_EQ(ai.compute_state_hash(), hash_before);
                    STRATUM_EXPECT_EQ(*ai.get_blackboard(guard_e)->get_string("mode"), "chase");
                }
            }
        }

        STRATUM_EXPECT_EQ(*ai.get_blackboard(guard_e)->get_string("mode"), "chase");
        STRATUM_EXPECT_TRUE(ai.alerted_agent_count() == 1u);
        out_ai_hash = ai.compute_state_hash();
        out_pos = cc.position();
        STRATUM_EXPECT_TRUE(out_pos.x > -1.0f && out_pos.z > 0.5f); // Steered toward sound at (2.5, 0, 3.0)!
    };

    uint64_t h30 = 0u, h120 = 0u;
    Vec3 p30{}, p120{};
    run_sim_at_hz(30u, h30, p30, true);
    run_sim_at_hz(120u, h120, p120, false);
    STRATUM_EXPECT_EQ(h30, h120);
    STRATUM_EXPECT_NEAR(p30.x, p120.x, 1e-6f);
    STRATUM_EXPECT_NEAR(p30.z, p120.z, 1e-6f);

    // 2. Scene/Prefab .stbt dependencies + AssetDatabase + relocatable `stratum build` surviving source deletion!
    {
        const fs::path proj = tmp.path / "proj";
        const fs::path bt_path = proj / "ai" / "guard.stbt";
        STRATUM_EXPECT_TRUE(save_stbt(bt_path, guard_bt).has_value());

        scene::SceneDocument sdoc{};
        sdoc.name = "AiPackageScene";
        scene::SceneEntity se{};
        se.name = "Guard";
        se.mesh = "proc://sphere";
        se.ai_agent = scene::SceneAiAgent{
            .behavior_tree_uri = "../ai/guard.stbt",
            .sight_range = 15.0f,
            .fov_deg = 120.0f,
            .patrol_a = {-2.0f, 0.0f, 0.0f},
            .patrol_b = {2.0f, 0.0f, 0.0f},
            .has_patrol = true,
        };
        sdoc.entities.push_back(se);

        // Also test whole-component & field prefab overrides dependency extraction
        scene::JsonValue ai_ov_obj = scene::JsonValue::make_object();
        ai_ov_obj.set("behavior_tree", "../ai/override_guard.stbt");
        scene::PrefabOverride ov{};
        ov.target_path = "Root";
        ov.field_path = "ai_agent";
        ov.value = ai_ov_obj;
        scene::PrefabDocument pdoc{};
        pdoc.name = "GuardPrefab";
        pdoc.base_overrides.push_back(ov);
        const auto pdeps = scene::extract_prefab_dependencies(pdoc);
        STRATUM_EXPECT_TRUE(std::find(pdeps.begin(), pdeps.end(), "../ai/override_guard.stbt") != pdeps.end());

        const fs::path scene_path = proj / "scenes" / "main.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, sdoc).has_value());

        // DSL + JSON scene roundtrip preserves SceneAiAgent losslessly
        auto s_reloaded = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(s_reloaded.has_value());
        if (s_reloaded) {
            STRATUM_EXPECT_EQ(s_reloaded->entities[0].ai_agent, se.ai_agent);
        }

        assets::AssetDatabase db;
        STRATUM_EXPECT_TRUE(db.scan(proj, true).has_value());
        const auto* bt_rec = db.find_by_path("ai/guard.stbt");
        STRATUM_EXPECT_TRUE(bt_rec != nullptr);
        if (bt_rec) {
            STRATUM_EXPECT_EQ(bt_rec->type, assets::AssetType::BehaviorTree);
        }

        const fs::path dist_dir = tmp.path / "dist";
        const fs::path moved_dir = tmp.path / "moved_dist";
        cli::BuildOptions bopts{};
        bopts.out_dir = dist_dir;
        bopts.cache_dir = tmp.path / "cache";
        STRATUM_EXPECT_TRUE(cli::cmd_build(scene_path, bopts).has_value());

        std::error_code ec;
        fs::remove_all(proj, ec); // Delete original source project completely!
        fs::rename(dist_dir, moved_dir, ec);
        STRATUM_EXPECT_FALSE(ec);

        bool found_stbt = false;
        for (const auto& entry : fs::directory_iterator(moved_dir / "assets")) {
            if (entry.path().filename().string().ends_with(".stbt")) {
                found_stbt = true;
            }
        }
        STRATUM_EXPECT_TRUE(found_stbt);

        assets::AssetRegistry reg;
        auto staged = scene::StagedScene::stage_file(moved_dir / "main.stscene", reg, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        ecs::World w;
        auto emap = staged->commit_instantiate(w);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (emap) {
            STRATUM_EXPECT_EQ(emap->ai_agent_bindings.size(), 1u);
            STRATUM_EXPECT_TRUE(w.has<ecs::AiAgentComponent>(emap->entities.at("Guard")));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank22_adversarial_edge_cases_ub_parallel_cooldown_threat_and_save_entities) {
    // 1. Bounded JSON numeric parsing (no double->uint32 / double->float UB under Clang float-cast-overflow)
    {
        auto bad_los = scene::parse_json(R"({"name":"G","ai_agent":{"los_mask":1e20}})");
        STRATUM_EXPECT_TRUE(bad_los.has_value());
        STRATUM_EXPECT_FALSE(scene::entity_from_json(*bad_los).has_value());

        auto bad_team = scene::parse_json(R"({"name":"G","ai_agent":{"team":1e20}})");
        STRATUM_EXPECT_TRUE(bad_team.has_value());
        STRATUM_EXPECT_FALSE(scene::entity_from_json(*bad_team).has_value());

        auto bad_frac = scene::parse_json(R"({"name":"G","ai_agent":{"team":1.5}})");
        STRATUM_EXPECT_TRUE(bad_frac.has_value());
        STRATUM_EXPECT_FALSE(scene::entity_from_json(*bad_frac).has_value());

        scene::SceneEntity se{};
        se.name = "G";
        scene::PrefabOverride ov1{};
        ov1.target_path = "G";
        ov1.field_path = "ai_agent.los_mask";
        ov1.value = scene::JsonValue(1e20);
        STRATUM_EXPECT_FALSE(scene::apply_prefab_override(se, ov1, {}, {}).has_value());

        scene::PrefabOverride ov2{};
        ov2.target_path = "G";
        ov2.field_path = "ai_agent.team";
        ov2.value = scene::JsonValue(1e20);
        STRATUM_EXPECT_FALSE(scene::apply_prefab_override(se, ov2, {}, {}).has_value());

        auto bad_bb = scene::parse_json(R"([{"key":"p","type":"Vec3","dirty":false,"value":[1e300,0,0]}])");
        STRATUM_EXPECT_TRUE(bad_bb.has_value());
        Blackboard bb;
        STRATUM_EXPECT_FALSE(bb.from_json(*bad_bb).has_value());
    }

    // 2. Default Blackboard Entity JSON roundtrip (null to_id/from_id) + malformed rejection
    {
        Blackboard bb;
        const ecs::Entity e{42u, 7u};
        STRATUM_EXPECT_TRUE(bb.set_entity("ent", e));
        const scene::JsonValue j = bb.to_json();
        Blackboard bb2;
        STRATUM_EXPECT_TRUE(bb2.from_json(j).has_value());
        STRATUM_EXPECT_EQ(bb2, bb);
        STRATUM_EXPECT_EQ(*bb2.get_entity("ent"), e);

        auto bad_ent = scene::parse_json(R"([{"key":"ent","type":"Entity","dirty":false,"value":"not_a_number"}])");
        STRATUM_EXPECT_TRUE(bad_ent.has_value());
        Blackboard bb3;
        STRATUM_EXPECT_FALSE(bb3.from_json(*bad_ent).has_value());
    }

    // 3. Parallel composite must NOT re-tick completed children + lossless mid-Parallel save/reload
    {
        // Repro A: Parallel(RequireAll) with [Cooldown(5.0)->EmitSound, Wait(0.3)] at dt=0.1
        BehaviorTreeAsset bt1{};
        bt1.name = "ParCooldownWait";
        bt1.root_id = 1u;
        BtNode r{}; r.id = 1u; r.kind = BtNodeKind::Parallel; r.name = "Par";
        r.parallel_policy = BtParallelPolicy::RequireAll; r.children = {2u, 4u};
        BtNode cd{}; cd.id = 2u; cd.kind = BtNodeKind::Cooldown; cd.name = "Cd5";
        cd.duration_sec = 5.0f; cd.children.assign(1u, 3u);
        BtNode em{}; em.id = 3u; em.kind = BtNodeKind::EmitSound; em.name = "Ping";
        em.sound_loudness = 1.0f; em.sound_tag = "ping";
        BtNode wt{}; wt.id = 4u; wt.kind = BtNodeKind::Wait; wt.name = "W03";
        wt.duration_sec = 0.3f;
        bt1.nodes = {r, cd, em, wt};

        BtInstance inst1;
        STRATUM_EXPECT_TRUE(inst1.init(bt1).has_value());
        int emits = 0;
        BtTickContext ctx{};
        ctx.on_emit_sound = [&](ecs::Entity, Vec3, float, std::string_view) { ++emits; };

        STRATUM_EXPECT_EQ(inst1.tick(0.1f, ctx), BtStatus::Running);
        STRATUM_EXPECT_EQ(emits, 1);
        STRATUM_EXPECT_EQ(inst1.tick(0.1f, ctx), BtStatus::Running);
        STRATUM_EXPECT_EQ(emits, 1);
        STRATUM_EXPECT_EQ(inst1.tick(0.1f, ctx), BtStatus::Success);
        STRATUM_EXPECT_EQ(emits, 1);

        // Repro B: Parallel(RequireAll) with [Wait(0.3), Wait(0.5)] at dt=0.1 finishes on tick 5 + mid-Parallel restore!
        BehaviorTreeAsset bt2{};
        bt2.name = "ParTwoWaits";
        bt2.root_id = 1u;
        BtNode p2{}; p2.id = 1u; p2.kind = BtNodeKind::Parallel; p2.name = "Par2";
        p2.parallel_policy = BtParallelPolicy::RequireAll; p2.children = {2u, 3u};
        BtNode w1{}; w1.id = 2u; w1.kind = BtNodeKind::Wait; w1.name = "W3"; w1.duration_sec = 0.3f;
        BtNode w2{}; w2.id = 3u; w2.kind = BtNodeKind::Wait; w2.name = "W5"; w2.duration_sec = 0.5f;
        bt2.nodes = {p2, w1, w2};

        BtInstance inst2;
        STRATUM_EXPECT_TRUE(inst2.init(bt2).has_value());
        STRATUM_EXPECT_EQ(inst2.tick(0.1f, ctx), BtStatus::Running); // t=0.1
        STRATUM_EXPECT_EQ(inst2.tick(0.1f, ctx), BtStatus::Running); // t=0.2
        STRATUM_EXPECT_EQ(inst2.tick(0.1f, ctx), BtStatus::Running); // t=0.3: W3=Success, W5=Running

        // Capture & restore mid-Parallel memory into fresh BtInstance
        std::vector<scene::SaveBtNodeMemory> saved_mem;
        inst2.capture_memory(saved_mem);
        const uint64_t h_mid = inst2.compute_state_hash();
        BtInstance inst2_restored;
        STRATUM_EXPECT_TRUE(inst2_restored.init(bt2).has_value());
        inst2_restored.restore_memory(saved_mem);
        STRATUM_EXPECT_EQ(inst2_restored.compute_state_hash(), h_mid);

        STRATUM_EXPECT_EQ(inst2.tick(0.1f, ctx), BtStatus::Running); // t=0.4
        STRATUM_EXPECT_EQ(inst2_restored.tick(0.1f, ctx), BtStatus::Running);
        STRATUM_EXPECT_EQ(inst2.tick(0.1f, ctx), BtStatus::Success); // t=0.5 (exact tick 5!)
        STRATUM_EXPECT_EQ(inst2_restored.tick(0.1f, ctx), BtStatus::Success);
        STRATUM_EXPECT_EQ(inst2_restored.compute_state_hash(), inst2.compute_state_hash());
    }

    // 4. Cooldown float32 drift: Cooldown(0.3f) stepped 3 x 0.1f must unblock cleanly at t=0.3s
    {
        BehaviorTreeAsset bt{};
        bt.name = "CdDrift";
        bt.root_id = 1u;
        BtNode cd{}; cd.id = 1u; cd.kind = BtNodeKind::Cooldown; cd.name = "Cd03";
        cd.duration_sec = 0.3f; cd.children.assign(1u, 2u);
        BtNode noop{}; noop.id = 2u; noop.kind = BtNodeKind::Wait; noop.name = "Zero"; noop.duration_sec = 0.0f;
        bt.nodes = {cd, noop};

        BtInstance inst;
        STRATUM_EXPECT_TRUE(inst.init(bt).has_value());
        BtTickContext ctx{};
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Success); // sets cd=0.3
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Failure); // cd=0.2
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Failure); // cd=0.1
        STRATUM_EXPECT_EQ(inst.tick(0.1f, ctx), BtStatus::Success); // cd=0.0 (snapped past 1.49e-8f!)
    }

    // 5. Perception threat_multiplier preserved across un-sensed decay + save/reload, AND extra_targets_ overrides CC defaults
    {
        PerceptionSystem perc;
        const ecs::Entity guard_e{1u, 1u};
        const ecs::Entity boss_e{2u, 1u};
        const ecs::Entity grunt_e{3u, 1u};

        PerceptionAgentView guard{};
        guard.entity = guard_e;
        guard.position = Vec3(0.0f, 0.0f, 0.0f);
        guard.forward = Vec3(1.0f, 0.0f, 0.0f);
        guard.config.sight_range = 20.0f;
        guard.config.fov_deg = 120.0f;
        guard.config.memory_duration_sec = 4.0f;
        guard.config.team_id = 1u;

        // Boss is slightly farther than Grunt, so only its 5.0f multiplier makes it top threat
        PerceivableTarget targets[2] = {
            PerceivableTarget{boss_e, Vec3(8.0f, 0.0f, 0.0f), 0.9f, 0u, 5.0f},
            PerceivableTarget{grunt_e, Vec3(4.0f, 0.0f, 0.0f), 0.9f, 0u, 1.0f},
        };
        perc.update({&guard, 1u}, targets, nullptr, 0.1f);
        STRATUM_EXPECT_TRUE(perc.highest_threat(guard_e).has_value());
        STRATUM_EXPECT_EQ(perc.highest_threat(guard_e)->target, boss_e);

        // LOS breaks on next tick -> Boss must STILL beat Grunt during memory decay!
        perc.update({&guard, 1u}, {}, nullptr, 0.25f);
        STRATUM_EXPECT_TRUE(perc.highest_threat(guard_e).has_value());
        STRATUM_EXPECT_EQ(perc.highest_threat(guard_e)->target, boss_e);

        // Save/restore memories preserves threat_multiplier across further decay!
        const scene::EntityId pid_b{1ULL, 2ULL};
        const scene::EntityId pid_g{1ULL, 3ULL};
        auto to_pid = [&](ecs::Entity e) { return (e == boss_e) ? pid_b : ((e == grunt_e) ? pid_g : scene::EntityId{}); };
        auto from_pid = [&](scene::EntityId id) { return (id == pid_b) ? boss_e : ((id == pid_g) ? grunt_e : ecs::Entity::null()); };
        std::vector<scene::SavePerceivedStimulus> saved_m;
        perc.capture_memories(guard_e, saved_m, to_pid);
        PerceptionSystem perc2;
        perc2.restore_memories(guard_e, saved_m, from_pid);
        STRATUM_EXPECT_EQ(perc2.compute_state_hash(), perc.compute_state_hash());
        perc2.update({&guard, 1u}, {}, nullptr, 0.25f);
        STRATUM_EXPECT_EQ(perc2.highest_threat(guard_e)->target, boss_e);

        // extra_targets_ takes precedence over CharacterControllerComponent defaults in AiSystem::update
        ecs::World world;
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{Float3{0.0f, 0.0f, 0.0f}, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});
        ecs::AiAgentComponent aic{};
        aic.sight_range = 15.0f; aic.fov_deg = 120.0f; aic.team_id = 1u; aic.enabled = true;
        world.add_component(g, aic);

        const ecs::Entity ally_cc = world.create_entity();
        world.add_component(ally_cc, ecs::TransformComponent{Float3{0.0f, 0.0f, 4.0f}, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});
        world.add_component(ally_cc, ecs::CharacterControllerComponent{});

        BehaviorTreeAsset trivial_bt{};
        trivial_bt.name = "Trivial";
        trivial_bt.root_id = 1u;
        BtNode wn{}; wn.id = 1u; wn.kind = BtNodeKind::Wait; wn.name = "W"; wn.duration_sec = 1.0f;
        trivial_bt.nodes.assign(1u, wn);

        AiSystem ai;
        // Sound queued before any agent is bound is drained on empty update()
        STRATUM_EXPECT_TRUE(ai.report_sound_stimulus(Vec3(0.0f, 0.0f, 1.0f), 2.0f, ecs::Entity::null(), "stale", 0u));
        ai.update(world, nullptr, nullptr, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ai.perception().pending_sound_count(), 0u);

        STRATUM_EXPECT_TRUE(ai.bind_agent(g, trivial_bt).has_value());
        // Register ally_cc explicitly as team 1 (same team as guard) -> must NOT alert team-1 guard!
        ai.register_target_entity(ally_cc, 1u, 1.0f);
        ai.update(world, nullptr, nullptr, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(ai.alerted_agent_count(), 0u);
    }

    // 6. AI-only entity (only AiAgentComponent, no Transform/PersistentId) captured & despawned on restore
    {
        ecs::World world;
        const ecs::Entity ai_only = world.create_entity();
        ecs::AiAgentComponent aic{};
        aic.sight_range = 22.0f;
        aic.team_id = 3u;
        world.add_component(ai_only, aic);

        scene::SaveCaptureContext sctx{};
        sctx.scene_uri = "AiOnlySaveTest";
        auto cap = scene::capture_save_state(world, sctx);
        STRATUM_EXPECT_TRUE(cap.has_value());
        STRATUM_EXPECT_EQ(cap->entities.size(), 1u);
        STRATUM_EXPECT_TRUE(cap->entities[0].ai_agent.has_value());
        STRATUM_EXPECT_EQ(cap->entities[0].ai_agent->team_id, 3u);

        // Spawn a second AI-only entity AFTER capture -> restore_save_state must index & despawn it!
        const ecs::Entity post_spawn = world.create_entity();
        world.add_component(post_spawn, ecs::AiAgentComponent{.team_id = 9u});
        STRATUM_EXPECT_EQ(world.alive_count(), 2u);

        auto rres = scene::restore_save_state(*cap, world);
        STRATUM_EXPECT_TRUE(rres.has_value());
        STRATUM_EXPECT_FALSE(world.is_alive(post_spawn));
        STRATUM_EXPECT_TRUE(world.is_alive(ai_only));
        STRATUM_EXPECT_EQ(world.alive_count(), 1u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::AI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
