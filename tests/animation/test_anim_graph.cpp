#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::animation;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        path = core::os_temp_dir() /
               std::format("{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

Skeleton make_humanoid_skeleton() {
    Skeleton s{};
    s.name = "TestHumanoid";
    auto add_j = [&](std::string name, int32_t parent, Float3 pos) {
        Joint j{};
        j.name = std::move(name);
        j.parent_index = parent;
        j.rest_pos = pos;
        j.rest_rot = Quat::identity();
        j.rest_scale = {1.0f, 1.0f, 1.0f};
        j.inverse_bind_matrix = Mat4::identity();
        s.joints.push_back(std::move(j));
    };
    add_j("Root",      -1, {0.0f, 0.0f, 0.0f});   // 0
    add_j("Pelvis",     0, {0.0f, 0.9f, 0.0f});   // 1
    add_j("Spine",      1, {0.0f, 0.3f, 0.0f});   // 2
    add_j("Head",       2, {0.0f, 0.4f, 0.0f});   // 3
    add_j("ShoulderR",  2, {0.25f, 0.25f, 0.0f}); // 4
    add_j("ElbowR",     4, {0.35f, 0.0f, 0.0f});  // 5
    add_j("HandR",      5, {0.35f, 0.0f, 0.0f});  // 6
    add_j("ShoulderL",  2, {-0.25f, 0.25f, 0.0f});// 7
    add_j("ElbowL",     7, {-0.35f, 0.0f, 0.0f}); // 8
    add_j("HandL",      8, {-0.35f, 0.0f, 0.0f}); // 9
    return s;
}

std::vector<AnimationClip> make_humanoid_clips() {
    auto make_clip = [](std::string name, float dur, float root_dx, float spine_yaw, float head_pitch, float morph0) {
        AnimationClip c{};
        c.name = std::move(name);
        c.duration_sec = dur;

        JointTrack root_t{};
        root_t.joint_index = 0u;
        root_t.positions = {
            {0.0f, {0.0f, 0.0f, 0.0f}, {}, {}},
            {dur,  {root_dx, 0.0f, 0.0f}, {}, {}},
        };
        c.tracks.push_back(std::move(root_t));

        JointTrack spine_t{};
        spine_t.joint_index = 2u;
        spine_t.rotations = {
            {0.0f, Quat::identity(), {}, {}},
            {dur * 0.5f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), spine_yaw), {}, {}},
            {dur, Quat::identity(), {}, {}},
        };
        c.tracks.push_back(std::move(spine_t));

        JointTrack head_t{};
        head_t.joint_index = 3u;
        head_t.rotations = {
            {0.0f, Quat::identity(), {}, {}},
            {dur * 0.5f, Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), head_pitch), {}, {}},
            {dur, Quat::identity(), {}, {}},
        };
        c.tracks.push_back(std::move(head_t));

        MorphWeightTrack mt{};
        mt.target_count = 1u;
        mt.keys = {
            {0.0f, {morph0 * 0.2f}, {}, {}},
            {dur * 0.5f, {morph0}, {}, {}},
            {dur, {morph0 * 0.2f}, {}, {}},
        };
        c.morph_tracks.push_back(std::move(mt));
        c.sort_and_finalize();
        return c;
    };

    return {
        make_clip("Idle",           1.0f, 0.0f, 0.05f, 0.05f, 0.10f),
        make_clip("WalkForward",    1.0f, 1.5f, 0.15f, 0.10f, 0.30f),
        make_clip("RunForward",     0.8f, 3.2f, 0.30f, 0.15f, 0.60f),
        make_clip("StrafeLeft",     1.0f, 0.8f, -0.25f, 0.10f, 0.40f),
        make_clip("SaluteAdditive", 1.0f, 0.0f, 0.45f, 0.50f, 0.90f),
    };
}

AnimGraph make_all_nodes_anim_graph() {
    AnimGraph g{};
    g.version = kCurrentAnimGraphVersion;
    g.name = "AllNodesLocomotion";
    g.params = {
        {"speed",   AnimGraphParamType::Float,   0.0f, false, 0},
        {"strafe",  AnimGraphParamType::Float,   0.0f, false, 0},
        {"alert",   AnimGraphParamType::Float,   0.5f, false, 0},
        {"combat",  AnimGraphParamType::Bool,    0.0f, false, 0},
        {"stance",  AnimGraphParamType::Int,     0.0f, false, 0},
        {"dash",    AnimGraphParamType::Trigger, 0.0f, false, 0},
    };

    AnimGraphNode n_idle_clip{};
    n_idle_clip.id = 1u; n_idle_clip.kind = AnimGraphNodeKind::ClipSample; n_idle_clip.name = "IdleClip";
    n_idle_clip.pos = {20.0f, 40.0f}; n_idle_clip.clip_name = "Idle"; n_idle_clip.looping = true;

    AnimGraphNode n_idle_st{};
    n_idle_st.id = 2u; n_idle_st.kind = AnimGraphNodeKind::State; n_idle_st.name = "Idle";
    n_idle_st.pos = {220.0f, 40.0f}; n_idle_st.entry_state = true;

    AnimGraphNode n_bs1d{};
    n_bs1d.id = 3u; n_bs1d.kind = AnimGraphNodeKind::BlendSpace1D; n_bs1d.name = "Walk1D";
    n_bs1d.pos = {20.0f, 180.0f}; n_bs1d.param_x = "speed";
    n_bs1d.samples_1d = {
        {0.0f, "Idle", UINT32_MAX, 1.0f},
        {0.5f, "WalkForward", UINT32_MAX, 1.0f},
        {1.0f, "RunForward", UINT32_MAX, 1.0f},
    };

    AnimGraphNode n_walk_st{};
    n_walk_st.id = 4u; n_walk_st.kind = AnimGraphNodeKind::State; n_walk_st.name = "Walk";
    n_walk_st.pos = {220.0f, 180.0f};

    AnimGraphNode n_bs2d{};
    n_bs2d.id = 5u; n_bs2d.kind = AnimGraphNodeKind::BlendSpace2D; n_bs2d.name = "Combat2D";
    n_bs2d.pos = {20.0f, 320.0f}; n_bs2d.param_x = "speed"; n_bs2d.param_y = "strafe";
    n_bs2d.samples_2d = {
        {{0.0f, 0.0f},   "Idle", UINT32_MAX, 1.0f},
        {{0.5f, 0.0f},   "WalkForward", UINT32_MAX, 1.0f},
        {{1.0f, 0.0f},   "RunForward", UINT32_MAX, 1.0f},
        {{0.3f, -1.0f},  "StrafeLeft", UINT32_MAX, 1.0f},
        {{0.3f, 1.0f},   "StrafeLeft", UINT32_MAX, 1.0f},
    };

    AnimGraphNode n_combat_st{};
    n_combat_st.id = 6u; n_combat_st.kind = AnimGraphNodeKind::State; n_combat_st.name = "Combat";
    n_combat_st.pos = {220.0f, 320.0f};

    AnimGraphNode n_dash_st{};
    n_dash_st.id = 7u; n_dash_st.kind = AnimGraphNodeKind::State; n_dash_st.name = "Dash";
    n_dash_st.pos = {220.0f, 440.0f}; n_dash_st.clip_name = "RunForward"; n_dash_st.looping = false;

    AnimGraphNode n_overlay_clip{};
    n_overlay_clip.id = 8u; n_overlay_clip.kind = AnimGraphNodeKind::ClipSample; n_overlay_clip.name = "HeadClip";
    n_overlay_clip.pos = {420.0f, 260.0f}; n_overlay_clip.clip_name = "SaluteAdditive";

    AnimGraphNode n_mask{};
    n_mask.id = 9u; n_mask.kind = AnimGraphNodeKind::LayeredMask; n_mask.name = "HeadMask";
    n_mask.pos = {440.0f, 100.0f}; n_mask.mask_root_bone = "Head"; n_mask.weight = 0.5f;

    AnimGraphNode n_add_clip{};
    n_add_clip.id = 10u; n_add_clip.kind = AnimGraphNodeKind::ClipSample; n_add_clip.name = "SaluteClip";
    n_add_clip.pos = {620.0f, 260.0f}; n_add_clip.clip_name = "SaluteAdditive";

    AnimGraphNode n_add{};
    n_add.id = 11u; n_add.kind = AnimGraphNodeKind::AdditiveBlend; n_add.name = "UpperAdd";
    n_add.pos = {640.0f, 100.0f}; n_add.mask_root_bone = "Spine"; n_add.weight = 0.4f; n_add.weight_param = "alert";

    AnimGraphNode n_ev{};
    n_ev.id = 12u; n_ev.kind = AnimGraphNodeKind::EventEmit; n_ev.name = "Steps";
    n_ev.pos = {840.0f, 100.0f};
    n_ev.events = {
        {"WalkForward", UINT32_MAX, 0.25f, true, "footstep_l", 1.0f},
        {"WalkForward", UINT32_MAX, 0.75f, true, "footstep_r", 2.0f},
        {"RunForward",  UINT32_MAX, 0.25f, true, "footstep_l", 1.0f},
        {"RunForward",  UINT32_MAX, 0.75f, true, "footstep_r", 2.0f},
    };

    AnimGraphNode n_rm{};
    n_rm.id = 13u; n_rm.kind = AnimGraphNodeKind::RootMotion; n_rm.name = "RM";
    n_rm.pos = {1040.0f, 100.0f}; n_rm.root_bone = "Root";
    n_rm.extract_xz = true; n_rm.extract_y = false; n_rm.extract_yaw = true; n_rm.zero_extracted_in_pose = true;

    AnimGraphNode n_ik2{};
    n_ik2.id = 14u; n_ik2.kind = AnimGraphNodeKind::TwoBoneIK; n_ik2.name = "ArmRIK";
    n_ik2.pos = {1240.0f, 100.0f};
    n_ik2.root_bone = "ShoulderR"; n_ik2.mid_bone = "ElbowR"; n_ik2.end_bone = "HandR";
    n_ik2.target_pos = {0.75f, 1.55f, 0.20f};
    n_ik2.pole_target = {0.50f, 1.30f, -0.60f};
    n_ik2.use_pole_target = true; n_ik2.weight = 1.0f;

    AnimGraphNode n_fab{};
    n_fab.id = 15u; n_fab.kind = AnimGraphNodeKind::FabrikIK; n_fab.name = "ArmLIK";
    n_fab.pos = {1440.0f, 100.0f};
    n_fab.chain_bones = {"Spine", "ShoulderL", "ElbowL", "HandL"};
    n_fab.max_cone_angles_deg = {60.0f, 80.0f, 95.0f};
    n_fab.target_pos = {-0.75f, 1.50f, 0.15f};
    n_fab.tolerance = 1e-4f; n_fab.max_iterations = 24u; n_fab.weight = 1.0f;

    AnimGraphNode n_out{};
    n_out.id = 16u; n_out.kind = AnimGraphNodeKind::OutputPose; n_out.name = "OutputPose";
    n_out.pos = {1640.0f, 100.0f};

    g.nodes = {
        n_idle_clip, n_idle_st, n_bs1d, n_walk_st, n_bs2d, n_combat_st, n_dash_st,
        n_overlay_clip, n_mask, n_add_clip, n_add, n_ev, n_rm, n_ik2, n_fab, n_out
    };
    g.links = {
        {1u,  "pose",     2u,  "pose"},
        {3u,  "pose",     4u,  "pose"},
        {5u,  "pose",     6u,  "pose"},
        {2u,  "pose",     9u,  "base"},
        {8u,  "pose",     9u,  "overlay"},
        {9u,  "pose",     11u, "base"},
        {10u, "pose",     11u, "additive"},
        {11u, "pose",     12u, "pose"},
        {12u, "pose",     13u, "pose"},
        {13u, "pose",     14u, "pose"},
        {14u, "pose",     15u, "pose"},
        {15u, "pose",     16u, "pose"},
    };
    g.transitions = {
        {2u, 7u, 0.05f, false, 1.0f, {{"dash", AnimGraphCompareOp::Trigger, 0.0f, 0, false}}},
        {4u, 7u, 0.05f, false, 1.0f, {{"dash", AnimGraphCompareOp::Trigger, 0.0f, 0, false}}},
        {7u, 2u, 0.10f, true,  0.85f, {}},
        {2u, 4u, 0.15f, false, 1.0f, {{"speed", AnimGraphCompareOp::Greater, 0.1f, 0, false}}},
        {4u, 2u, 0.15f, false, 1.0f, {{"speed", AnimGraphCompareOp::LessEqual, 0.1f, 0, false}}},
        {4u, 6u, 0.12f, false, 1.0f, {
            {"combat", AnimGraphCompareOp::Equal, 0.0f, 0, true},
            {"stance", AnimGraphCompareOp::GreaterEqual, 0.0f, 1, false},
        }},
        {6u, 4u, 0.12f, false, 1.0f, {{"combat", AnimGraphCompareOp::NotEqual, 0.0f, 0, true}}},
    };
    return g;
}

} // namespace

STRATUM_TEST(stanim_dsl_and_json_roundtrip_all_nodes_and_operators) {
    TempDirGuard tmp("stanim_roundtrip");
    const AnimGraph orig = make_all_nodes_anim_graph();
    STRATUM_EXPECT_TRUE(validate_anim_graph(orig).has_value());
    const uint64_t h0 = compute_anim_graph_hash(orig);
    STRATUM_EXPECT_TRUE(h0 != 0ULL);

    // 1. Text DSL (.stanim) atomic save + reload roundtrip
    const fs::path dsl_path = tmp.path / "all_nodes.stanim";
    STRATUM_EXPECT_TRUE(save_stanim(dsl_path, orig).has_value());
    auto loaded_dsl = load_stanim(dsl_path);
    STRATUM_EXPECT_TRUE(loaded_dsl.has_value());
    if (loaded_dsl) {
        STRATUM_EXPECT_EQ(*loaded_dsl, orig);
        STRATUM_EXPECT_EQ(compute_anim_graph_hash(*loaded_dsl), h0);
    }

    // 2. Lossless JSON roundtrip + JSON file loading via load_stanim
    const scene::JsonValue j = anim_graph_to_json(orig);
    auto from_j = anim_graph_from_json(j);
    STRATUM_EXPECT_TRUE(from_j.has_value());
    if (from_j) {
        STRATUM_EXPECT_EQ(*from_j, orig);
        STRATUM_EXPECT_EQ(compute_anim_graph_hash(*from_j), h0);
    }
    const fs::path json_path = tmp.path / "all_nodes.stanim.json";
    {
        std::ofstream ofs(json_path, std::ios::binary | std::ios::trunc);
        ofs << scene::dump_json(j, 2);
    }
    auto loaded_json = load_stanim(json_path);
    STRATUM_EXPECT_TRUE(loaded_json.has_value());
    if (loaded_json) {
        STRATUM_EXPECT_EQ(*loaded_json, orig);
    }

    // 3. Exercise remaining compare operators (< and != on Int/Float)
    AnimGraph g_ops = make_default_anim_graph("OpsTest", "Idle");
    g_ops.params = {
        {"hp",    AnimGraphParamType::Float, 100.0f, false, 0},
        {"phase", AnimGraphParamType::Int,   0.0f,   false, 1},
    };
    AnimGraphNode s2{};
    s2.id = 4u; s2.kind = AnimGraphNodeKind::State; s2.name = "Enraged"; s2.clip_name = "RunForward";
    g_ops.nodes.push_back(s2);
    g_ops.transitions = {
        {2u, 4u, 0.1f, false, 1.0f, {
            {"hp", AnimGraphCompareOp::Less, 50.0f, 0, false},
            {"phase", AnimGraphCompareOp::NotEqual, 0.0f, 0, false},
        }},
    };
    auto reparsed = parse_stanim(format_stanim(g_ops));
    STRATUM_EXPECT_TRUE(reparsed.has_value());
    if (reparsed) {
        STRATUM_EXPECT_EQ(*reparsed, g_ops);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(anim_graph_validation_cycles_transitions_and_hostile) {
    const Skeleton skel = make_humanoid_skeleton();
    const auto clips = make_humanoid_clips();

    // 1. Pose-DAG self-loop & indirect 3-node cycle rejected
    {
        AnimGraph g = make_default_anim_graph();
        AnimGraphNode e1{}; e1.id = 10u; e1.kind = AnimGraphNodeKind::EventEmit; e1.name = "E1";
        AnimGraphNode e2{}; e2.id = 11u; e2.kind = AnimGraphNodeKind::EventEmit; e2.name = "E2";
        g.nodes.push_back(e1);
        g.nodes.push_back(e2);
        g.links.push_back({10u, "pose", 11u, "pose"});
        STRATUM_EXPECT_TRUE(would_create_anim_cycle(g, 11u, 10u));
        STRATUM_EXPECT_TRUE(would_create_anim_cycle(g, 10u, 10u));
        g.links.push_back({11u, "pose", 10u, "pose"});
        STRATUM_EXPECT_FALSE(validate_anim_graph(g).has_value());
        STRATUM_EXPECT_FALSE(topological_sort_anim_graph(g).has_value());
    }

    // 2. Missing OutputPose, duplicate OutputPose, >1 entry_state
    {
        AnimGraph g = make_default_anim_graph();
        g.nodes.pop_back();
        g.links.pop_back();
        STRATUM_EXPECT_FALSE(validate_anim_graph(g).has_value());
    }
    {
        AnimGraph g = make_default_anim_graph();
        AnimGraphNode o2{}; o2.id = 99u; o2.kind = AnimGraphNodeKind::OutputPose; o2.name = "Out2";
        g.nodes.push_back(o2);
        STRATUM_EXPECT_FALSE(validate_anim_graph(g).has_value());
    }
    {
        AnimGraph g = make_default_anim_graph();
        AnimGraphNode s2{}; s2.id = 99u; s2.kind = AnimGraphNodeKind::State; s2.name = "S2"; s2.entry_state = true;
        g.nodes.push_back(s2);
        STRATUM_EXPECT_FALSE(validate_anim_graph(g).has_value());
    }

    // 3. Invalid transitions: unknown param, Trigger op on Float, Less op on Bool, self-transition
    {
        AnimGraph g = make_default_anim_graph();
        g.params = {{"f", AnimGraphParamType::Float, 0.0f, false, 0}, {"b", AnimGraphParamType::Bool, 0.0f, false, 0}};
        AnimGraphNode s2{}; s2.id = 4u; s2.kind = AnimGraphNodeKind::State; s2.name = "S2";
        g.nodes.push_back(s2);

        AnimGraph bad1 = g;
        bad1.transitions = {{2u, 4u, 0.1f, false, 1.0f, {{"missing", AnimGraphCompareOp::Equal, 0.0f, 0, false}}}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad1).has_value());

        AnimGraph bad2 = g;
        bad2.transitions = {{2u, 4u, 0.1f, false, 1.0f, {{"f", AnimGraphCompareOp::Trigger, 0.0f, 0, true}}}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad2).has_value());

        AnimGraph bad3 = g;
        bad3.transitions = {{2u, 4u, 0.1f, false, 1.0f, {{"b", AnimGraphCompareOp::Less, 0.0f, 0, true}}}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad3).has_value());

        AnimGraph bad4 = g;
        bad4.transitions = {{2u, 2u, 0.1f, true, 1.0f, {}}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad4).has_value());
    }

    // 4. Hostile NaN, future version, truncated DSL, trailing tokens, missing clip/bone at compile
    {
        AnimGraph g = make_default_anim_graph();
        g.nodes[0].speed = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(validate_anim_graph(g).has_value());
    }
    {
        AnimGraph g = make_default_anim_graph();
        g.version = kCurrentAnimGraphVersion + 5u;
        auto r = validate_anim_graph(g);
        STRATUM_EXPECT_FALSE(r.has_value());
        if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::Unsupported);
    }
    STRATUM_EXPECT_FALSE(parse_stanim("anim_graph \"T\" {\n  node 1 \"O\" { kind: OutputPose }\n").has_value());
    STRATUM_EXPECT_FALSE(parse_stanim("anim_graph \"T\" {\n  node 1 \"O\" { kind: OutputPose }\n} junk").has_value());

    {
        AnimGraph bad_clip = make_default_anim_graph("BadClip", "NonExistentClip");
        STRATUM_EXPECT_FALSE(compile_anim_graph(bad_clip, skel, clips).has_value());

        AnimGraph bad_bone = make_all_nodes_anim_graph();
        bad_bone.nodes[13].end_bone = "GhostBone";
        STRATUM_EXPECT_FALSE(compile_anim_graph(bad_bone, skel, clips).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(anim_graph_compiled_evaluation_blendspaces_ik_layers_root_motion_events_determinism) {
    const Skeleton skel = make_humanoid_skeleton();
    const auto clips = make_humanoid_clips();
    MorphTargetData morphs{};
    morphs.target_count = 1u;
    morphs.vertex_count = 1u;
    morphs.default_weights.assign(1u, 0.0f);
    morphs.deltas.resize(1u);

    const AnimGraph g = make_all_nodes_anim_graph();
    auto compiled_res = compile_anim_graph(g, skel, clips);
    STRATUM_EXPECT_TRUE(compiled_res.has_value());
    if (!compiled_res) return;

    STRATUM_EXPECT_EQ(compiled_res->states.size(), 4u);
    STRATUM_EXPECT_EQ(compiled_res->overlay_layers.size(), 2u);
    STRATUM_EXPECT_EQ(compiled_res->two_bone_iks.size(), 1u);
    STRATUM_EXPECT_EQ(compiled_res->fabrik_iks.size(), 1u);
    STRATUM_EXPECT_TRUE(compiled_res->root_motion_cfg.enabled);
    STRATUM_EXPECT_EQ(compiled_res->clip_events.size(), 4u);

    AnimGraphInstance inst(*compiled_res);
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Idle");

    std::vector<PoseTrs> pose(skel.joint_count());
    std::vector<PoseTrs> base_pose(skel.joint_count());
    std::vector<float> mw;
    RootMotionDelta rm{};
    std::vector<FiredAnimEvent> events;

    // 1. Trigger Idle -> Walk (BlendSpace1D) via Float param speed > 0.1
    STRATUM_EXPECT_TRUE(inst.set_float("speed", 0.6f));
    inst.step(0.05f, skel, clips, &morphs, pose, mw, rm, &events, ecs::Entity::null(), base_pose);
    STRATUM_EXPECT_TRUE(inst.is_in_transition());
    STRATUM_EXPECT_EQ(inst.next_state_name(), "Walk");
    STRATUM_EXPECT_TRUE(inst.transition_alpha() > 0.0f && inst.transition_alpha() < 1.0f);

    // Finish crossfade & step 1.0s to verify root motion, events, additive morphs, and IK convergence
    float total_rm_x = rm.delta_pos.x;
    for (int i = 0; i < 60; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, pose, mw, rm, &events, ecs::Entity::null(), base_pose);
        total_rm_x += rm.delta_pos.x;
    }
    STRATUM_EXPECT_FALSE(inst.is_in_transition());
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Walk");
    STRATUM_EXPECT_TRUE(total_rm_x > 1.0f);
    // Root motion zeroed in pose
    STRATUM_EXPECT_NEAR(pose[0].position.x, 0.0f, 1e-4f);
    // Footstep events fired deterministically
    STRATUM_EXPECT_TRUE(events.size() >= 2u);
    // 2-Bone IK & FABRIK IK solved accurately
    STRATUM_EXPECT_TRUE(inst.last_two_bone_ik_result(0u).valid);
    STRATUM_EXPECT_TRUE(inst.last_two_bone_ik_result(0u).final_error < 1e-3f);
    STRATUM_EXPECT_TRUE(inst.last_fabrik_ik_result(0u).valid);
    STRATUM_EXPECT_TRUE(inst.last_fabrik_ik_result(0u).final_error < 2e-2f);
    // Additive layer + morph active
    STRATUM_EXPECT_TRUE(!mw.empty() && mw[0] > 0.05f);

    // 2. Walk -> Combat (BlendSpace2D) via Bool + Int conditions
    STRATUM_EXPECT_TRUE(inst.set_bool("combat", true));
    STRATUM_EXPECT_TRUE(inst.set_int("stance", 1));
    STRATUM_EXPECT_TRUE(inst.set_float("strafe", -0.7f));
    for (int i = 0; i < 15; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, pose, mw, rm, &events);
    }
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Combat");

    // 3. Trigger transition -> Dash -> exit_time back to Idle!
    STRATUM_EXPECT_TRUE(inst.set_bool("combat", false));
    for (int i = 0; i < 12; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, pose, mw, rm, &events);
    }
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Walk");
    STRATUM_EXPECT_TRUE(inst.set_float("speed", 0.0f));
    STRATUM_EXPECT_TRUE(inst.set_trigger("dash"));
    for (int i = 0; i < 10; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, pose, mw, rm, &events);
    }
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Dash");
    STRATUM_EXPECT_FALSE(inst.is_trigger_pending("dash"));
    // Step past Dash exit_time (0.85 * 0.8s = 0.68s) + crossfade (0.10s) -> returns to Idle
    for (int i = 0; i < 60; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, pose, mw, rm, &events);
    }
    STRATUM_EXPECT_EQ(inst.active_state_name(), "Idle");

    // 4. Snapshot capture & bit-exact continuation
    const AnimGraphRuntimeSnapshot snap = inst.capture_snapshot();
    AnimGraphInstance clone(*compiled_res);
    clone.restore_snapshot(snap);
    std::vector<PoseTrs> p_a(skel.joint_count()), p_b(skel.joint_count());
    std::vector<float> mw_a, mw_b;
    RootMotionDelta rm_a{}, rm_b{};
    STRATUM_EXPECT_TRUE(inst.set_float("speed", 0.8f));
    STRATUM_EXPECT_TRUE(clone.set_float("speed", 0.8f));
    for (int i = 0; i < 20; ++i) {
        inst.step(1.0f / 60.0f, skel, clips, &morphs, p_a, mw_a, rm_a);
        clone.step(1.0f / 60.0f, skel, clips, &morphs, p_b, mw_b, rm_b);
    }
    STRATUM_EXPECT_EQ(inst.active_state_name(), clone.active_state_name());
    for (size_t j = 0; j < p_a.size(); ++j) {
        STRATUM_EXPECT_NEAR(p_a[j].position.x, p_b[j].position.x, 1e-6f);
        STRATUM_EXPECT_NEAR(p_a[j].rotation.w, p_b[j].rotation.w, 1e-6f);
    }

    // 5. Multi-rate determinism across 30 / 60 / 120 FPS over 1.0 second
    auto run_at_hz = [&](int hz, std::vector<PoseTrs>& out_p, size_t& out_ev_count, float& out_rm_x) {
        AnimGraphInstance sim(*compiled_res);
        (void)sim.set_float("speed", 0.75f);
        (void)sim.set_float("alert", 0.6f);
        std::vector<float> lmw;
        RootMotionDelta lrm{};
        std::vector<FiredAnimEvent> levs;
        out_rm_x = 0.0f;
        const float dt = 1.0f / static_cast<float>(hz);
        for (int s = 0; s < hz; ++s) {
            sim.step(dt, skel, clips, &morphs, out_p, lmw, lrm, &levs);
            out_rm_x += lrm.delta_pos.x;
        }
        out_ev_count = levs.size();
        STRATUM_EXPECT_EQ(sim.active_state_name(), "Walk");
    };
    std::vector<PoseTrs> p30(skel.joint_count()), p60(skel.joint_count()), p120(skel.joint_count());
    size_t ev30 = 0u, ev60 = 0u, ev120 = 0u;
    float rm30 = 0.0f, rm60 = 0.0f, rm120 = 0.0f;
    run_at_hz(30, p30, ev30, rm30);
    run_at_hz(60, p60, ev60, rm60);
    run_at_hz(120, p120, ev120, rm120);
    STRATUM_EXPECT_EQ(ev30, ev60);
    STRATUM_EXPECT_EQ(ev60, ev120);
    STRATUM_EXPECT_NEAR(rm30, rm60, 0.08f);
    STRATUM_EXPECT_NEAR(rm60, rm120, 0.04f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(anim_graph_assetdb_scene_prefab_relocatable_build_and_undo_command) {
    TempDirGuard tmp("stanim_pipeline");
    const fs::path proj = tmp.path / "project";
    const fs::path skel_path = proj / "assets" / "rig.glb";
    const fs::path ag_path = proj / "animations" / "hero.stanim";
    const fs::path scene_path = proj / "scenes" / "main.stscene";

    fs::create_directories(skel_path.parent_path());
    {
        // Copy real minimal guardian.glb or write placeholder bytes for packaging test
        std::ofstream ofs(skel_path, std::ios::binary | std::ios::trunc);
        ofs << "glTF_PLACEHOLDER_SKEL_BYTES";
    }
    const AnimGraph ag = make_all_nodes_anim_graph();
    STRATUM_EXPECT_TRUE(save_stanim(ag_path, ag).has_value());

    scene::SceneDocument doc{};
    doc.name = "AnimScene";
    doc.cameras.push_back(scene::SceneCamera{});
    scene::SceneEntity ent{};
    ent.name = "Hero";
    ent.skeleton = scene::SceneSkeleton{
        .uri = "../assets/rig.glb",
        .clip = 0u,
        .speed = 1.0f,
        .playing = true,
        .looping = true,
        .anim_graph_uri = "../animations/hero.stanim"
    };
    doc.entities.push_back(ent);
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

    // 1. .stscene DSL & JSON roundtrip preserves skeleton.anim_graph_uri
    auto reloaded = scene::load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(reloaded.has_value());
    if (reloaded) {
        STRATUM_EXPECT_TRUE(reloaded->entities[0].skeleton.has_value());
        STRATUM_EXPECT_EQ(reloaded->entities[0].skeleton->anim_graph_uri, "../animations/hero.stanim");
        auto from_j = scene::scene_from_json(scene::scene_to_json(*reloaded));
        STRATUM_EXPECT_TRUE(from_j.has_value());
        if (from_j) {
            STRATUM_EXPECT_EQ(from_j->entities[0].skeleton->anim_graph_uri, "../animations/hero.stanim");
        }
    }

    // 2. AssetDatabase classifies .stanim as AssetType::AnimGraph and tracks .stscene -> .stanim
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const fs::path& p) { return scene::extract_scene_dependencies(p); });
    db.set_prefab_dependency_extractor([](const fs::path& p) { return scene::extract_prefab_dependencies(p); });
    STRATUM_EXPECT_TRUE(db.scan(proj, true).has_value());

    const assets::AssetRecord* ag_rec = db.find_by_path(ag_path);
    const assets::AssetRecord* scn_rec = db.find_by_path(scene_path);
    STRATUM_EXPECT_TRUE(ag_rec != nullptr);
    STRATUM_EXPECT_TRUE(scn_rec != nullptr);
    if (ag_rec && scn_rec) {
        STRATUM_EXPECT_EQ(ag_rec->type, assets::AssetType::AnimGraph);
        const auto deps = db.dependencies_of(scn_rec->uuid, false);
        bool saw_ag = false;
        for (const auto& u : deps) {
            if (u == ag_rec->uuid) saw_ag = true;
        }
        STRATUM_EXPECT_TRUE(saw_ag);
    }

    // 3. Relocatable `stratum build` packs .stanim + .glb; delete source & relocate bundle
    const fs::path dist_dir = tmp.path / "dist";
    const fs::path moved_dir = tmp.path / "relocated_bundle";
    cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(cli::cmd_build(scene_path, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, moved_dir, ec);
    STRATUM_EXPECT_FALSE(ec);
    fs::remove_all(proj, ec);

    bool found_stanim = false;
    for (const auto& entry : fs::directory_iterator(moved_dir / "assets")) {
        if (entry.path().filename().string().ends_with(".stanim")) found_stanim = true;
    }
    STRATUM_EXPECT_TRUE(found_stanim);

    {
        assets::AssetRegistry reg;
        auto staged = scene::StagedScene::stage_file(moved_dir / "main.stscene", reg, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        ecs::World w;
        auto emap = staged->commit_instantiate(w);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (emap) {
            STRATUM_EXPECT_EQ(emap->anim_graph_bindings.size(), 1u);
        }
    }

    // 4. ModifyAnimGraphCommand Undo/Redo + merge coalescing + cyclic rejection
    AnimGraph live_g = make_default_anim_graph("CmdGraph", "Idle");
    const AnimGraph init_g = live_g;
    editor::UndoStack stack;
    editor::EditorCommandContext ctx{};
    int apply_count = 0;
    auto on_apply = [&](const AnimGraph& g_cand) -> Status {
        ++apply_count;
        return validate_anim_graph(g_cand);
    };

    const uint64_t tok = stack.begin_merge_group();
    AnimGraph s1 = live_g; s1.nodes[0].pos = {120.0f, 160.0f};
    STRATUM_EXPECT_TRUE(stack.execute_and_push(
        std::make_unique<editor::ModifyAnimGraphCommand>(&live_g, live_g, s1, "Move", tok, on_apply), ctx).has_value());
    AnimGraph s2 = live_g; s2.nodes[0].pos = {210.0f, 190.0f};
    STRATUM_EXPECT_TRUE(stack.execute_and_push(
        std::make_unique<editor::ModifyAnimGraphCommand>(&live_g, live_g, s2, "Move", tok, on_apply), ctx).has_value());
    stack.end_merge_group();
    STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
    STRATUM_EXPECT_NEAR(live_g.nodes[0].pos.x, 210.0f, 1e-4f);

    // Reject cyclic edit without mutating live_g or undo stack
    AnimGraph bad_cyc = live_g;
    bad_cyc.links.push_back({2u, "pose", 1u, "pose"});
    STRATUM_EXPECT_FALSE(stack.execute_and_push(
        std::make_unique<editor::ModifyAnimGraphCommand>(&live_g, live_g, bad_cyc, "Bad", 0u, on_apply), ctx).has_value());
    STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
    STRATUM_EXPECT_EQ(live_g, s2);

    STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
    STRATUM_EXPECT_EQ(live_g, init_g);
    STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
    STRATUM_EXPECT_EQ(live_g, s2);
    STRATUM_EXPECT_TRUE(apply_count >= 4);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(anim_graph_adversarial_regressions_parse_topology_precision_events_ik_deps) {
    TempDirGuard tmp("anim_graph_adv_reg");
    const Skeleton skel = make_humanoid_skeleton();
    const auto clips = make_humanoid_clips();

    // Regression #1: transition declared BEFORE Int param parses exact INT32_MAX / INT32_MIN / 16777217 without float-cast-overflow UB
    {
        const std::string dsl = R"(anim_graph "ForwardParamInt" {
  version: 1
  node 1 "Idle" { kind: State, entry: true, clip: "Idle" }
  node 2 "Run"  { kind: State, clip: "RunForward" }
  node 3 "Out"  { kind: OutputPose }
  link 1.pose -> 3.pose
  transition 1 -> 2 {
    crossfade: 0.1
    when "hp" == 2147483647
    when "min_hp" == -2147483648
    when "score" == 16777217
  }
  param "hp" Int = 0
  param "min_hp" Int = 0
  param "score" Int = 0
})";
        auto parsed = parse_stanim(dsl);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_EQ(parsed->transitions.size(), 1u);
            STRATUM_EXPECT_EQ(parsed->transitions[0].conditions.size(), 3u);
            STRATUM_EXPECT_EQ(parsed->transitions[0].conditions[0].int_val, std::numeric_limits<int32_t>::max());
            STRATUM_EXPECT_EQ(parsed->transitions[0].conditions[1].int_val, std::numeric_limits<int32_t>::min());
            STRATUM_EXPECT_EQ(parsed->transitions[0].conditions[2].int_val, 16777217);
        }

        // Out-of-range int32 (2147483648) & bool literal for Int param cleanly rejected without UB
        const std::string dsl_overflow = R"(anim_graph "Overflow" {
  version: 1
  node 1 "Idle" { kind: State, entry: true, clip: "Idle" }
  node 2 "Run"  { kind: State, clip: "RunForward" }
  node 3 "Out"  { kind: OutputPose }
  link 1.pose -> 3.pose
  transition 1 -> 2 { when "hp" == 2147483648 }
  param "hp" Int = 0
})";
        STRATUM_EXPECT_FALSE(parse_stanim(dsl_overflow).has_value());

        const std::string dsl_bad_bool = R"(anim_graph "BadBool" {
  version: 1
  node 1 "Idle" { kind: State, entry: true, clip: "Idle" }
  node 2 "Run"  { kind: State, clip: "RunForward" }
  node 3 "Out"  { kind: OutputPose }
  link 1.pose -> 3.pose
  transition 1 -> 2 { when "hp" == true }
  param "hp" Int = 0
})";
        STRATUM_EXPECT_FALSE(parse_stanim(dsl_bad_bool).has_value());
    }

    // Regression #5: Topology edge cases
    {
        // 5a. Floating unlinked State("Draft", clip="Idle") MUST NOT hijack ClipSample("RunForward") -> RootMotion -> OutputPose
        AnimGraph g{};
        g.name = "FloatingDraft";
        AnimGraphNode c{}; c.id = 1u; c.kind = AnimGraphNodeKind::ClipSample; c.name = "RunClip"; c.clip_name = "RunForward";
        AnimGraphNode rm{}; rm.id = 2u; rm.kind = AnimGraphNodeKind::RootMotion; rm.name = "RM"; rm.root_bone = "Root";
        AnimGraphNode o{}; o.id = 3u; o.kind = AnimGraphNodeKind::OutputPose; o.name = "Out";
        AnimGraphNode draft{}; draft.id = 4u; draft.kind = AnimGraphNodeKind::State; draft.name = "Draft"; draft.clip_name = "Idle";
        g.nodes = {c, rm, o, draft};
        g.links = {{1u, "pose", 2u, "pose"}, {2u, "pose", 3u, "pose"}};

        auto comp = compile_anim_graph(g, skel, clips);
        STRATUM_EXPECT_TRUE(comp.has_value());
        if (comp) {
            AnimGraphInstance inst(*comp);
            STRATUM_EXPECT_EQ(inst.active_state_name(), "RunClip");
            std::vector<PoseTrs> pose(skel.joint_count());
            std::vector<float> mw;
            RootMotionDelta rmd{};
            float total_x = 0.0f;
            for (int i = 0; i < 30; ++i) {
                inst.step(1.0f / 60.0f, skel, clips, nullptr, pose, mw, rmd);
                total_x += rmd.delta_pos.x;
            }
            STRATUM_EXPECT_TRUE(total_x > 1.5f);
        }

        // 5b. Unlinked LayeredMask.base rejected even when a State node exists elsewhere in graph
        AnimGraph g_nobase{};
        g_nobase.name = "NoBase";
        AnimGraphNode st{}; st.id = 1u; st.kind = AnimGraphNodeKind::State; st.name = "Idle"; st.clip_name = "Idle";
        AnimGraphNode ov{}; ov.id = 2u; ov.kind = AnimGraphNodeKind::ClipSample; ov.name = "Ov"; ov.clip_name = "WalkForward";
        AnimGraphNode lm{}; lm.id = 3u; lm.kind = AnimGraphNodeKind::LayeredMask; lm.name = "Mask"; lm.mask_root_bone = "Spine";
        AnimGraphNode out{}; out.id = 4u; out.kind = AnimGraphNodeKind::OutputPose; out.name = "Out";
        g_nobase.nodes = {st, ov, lm, out};
        g_nobase.links = {{2u, "pose", 3u, "overlay"}, {3u, "pose", 4u, "pose"}};
        STRATUM_EXPECT_FALSE(compile_anim_graph(g_nobase, skel, clips).has_value());

        // 5c. State wired into LayeredMask.overlay rejected cleanly (no silent fallback to clip 0)
        AnimGraph g_st_ov{};
        g_st_ov.name = "StateAsOverlay";
        AnimGraphNode base_c{}; base_c.id = 1u; base_c.kind = AnimGraphNodeKind::ClipSample; base_c.name = "Base"; base_c.clip_name = "Idle";
        AnimGraphNode walk_c{}; walk_c.id = 2u; walk_c.kind = AnimGraphNodeKind::ClipSample; walk_c.name = "WalkC"; walk_c.clip_name = "WalkForward";
        AnimGraphNode walk_st{}; walk_st.id = 3u; walk_st.kind = AnimGraphNodeKind::State; walk_st.name = "WalkSt";
        AnimGraphNode lm2{}; lm2.id = 4u; lm2.kind = AnimGraphNodeKind::LayeredMask; lm2.name = "Mask"; lm2.mask_root_bone = "Spine";
        AnimGraphNode out2{}; out2.id = 5u; out2.kind = AnimGraphNodeKind::OutputPose; out2.name = "Out";
        g_st_ov.nodes = {base_c, walk_c, walk_st, lm2, out2};
        g_st_ov.links = {{1u, "pose", 4u, "base"}, {2u, "pose", 3u, "pose"}, {3u, "pose", 4u, "overlay"}, {4u, "pose", 5u, "pose"}};
        STRATUM_EXPECT_FALSE(compile_anim_graph(g_st_ov, skel, clips).has_value());
    }

    // Regression #6a: Tiny non-zero FabrikIK.tolerance (1e-7f) roundtrips cleanly through save_stanim + load_stanim
    {
        AnimGraph g = make_all_nodes_anim_graph();
        g.nodes[14].tolerance = 1e-7f; // FabrikIK
        const fs::path p = tmp.path / "tiny_tol.stanim";
        STRATUM_EXPECT_TRUE(save_stanim(p, g).has_value());
        auto reloaded = load_stanim(p);
        STRATUM_EXPECT_TRUE(reloaded.has_value());
        if (reloaded) {
            STRATUM_EXPECT_NEAR(reloaded->nodes[14].tolerance, 1e-7f, 1e-12f);
            STRATUM_EXPECT_EQ(*reloaded, g);
        }
    }

    // Regression #6b: Multi-cycle EventEmit matches stepped looping count (1.25s on 0.5s clip == 25 x 0.05s)
    {
        std::vector<AnimationClip> short_clips = clips;
        short_clips[0].duration_sec = 0.5f;
        AnimGraph g{};
        g.name = "MultiCycleEvents";
        AnimGraphNode c{}; c.id = 1u; c.kind = AnimGraphNodeKind::ClipSample; c.name = "Short"; c.clip_name = "Idle"; c.looping = true;
        AnimGraphNode ev{}; ev.id = 2u; ev.kind = AnimGraphNodeKind::EventEmit; ev.name = "Ev";
        ev.events = {{"Idle", UINT32_MAX, 0.25f, false, "beat", 1.0f}};
        AnimGraphNode o{}; o.id = 3u; o.kind = AnimGraphNodeKind::OutputPose; o.name = "Out";
        g.nodes = {c, ev, o};
        g.links = {{1u, "pose", 2u, "pose"}, {2u, "pose", 3u, "pose"}};

        auto comp = compile_anim_graph(g, skel, short_clips);
        STRATUM_EXPECT_TRUE(comp.has_value());
        if (comp) {
            AnimGraphInstance inst_big(*comp);
            AnimGraphInstance inst_small(*comp);
            std::vector<PoseTrs> pose(skel.joint_count());
            std::vector<float> mw;
            RootMotionDelta rmd{};
            std::vector<FiredAnimEvent> ev_big, ev_small;

            inst_big.step(1.25f, skel, short_clips, nullptr, pose, mw, rmd, &ev_big);
            for (int i = 0; i < 25; ++i) {
                inst_small.step(0.05f, skel, short_clips, nullptr, pose, mw, rmd, &ev_small);
            }
            STRATUM_EXPECT_EQ(ev_big.size(), 3u);
            STRATUM_EXPECT_EQ(ev_small.size(), 3u);
        }
    }

    // Regression #6c: set_two_bone_ik_target & set_fabrik_ik_target reject NaN/Inf without mutating or poisoning IK
    {
        const AnimGraph g = make_all_nodes_anim_graph();
        auto comp = compile_anim_graph(g, skel, clips);
        STRATUM_EXPECT_TRUE(comp.has_value());
        if (comp) {
            AnimGraphInstance inst(*comp);
            const float nan_v = std::numeric_limits<float>::quiet_NaN();
            const float inf_v = std::numeric_limits<float>::infinity();
            STRATUM_EXPECT_FALSE(inst.set_two_bone_ik_target(0u, Vec3(nan_v, 1.0f, 0.0f)));
            STRATUM_EXPECT_FALSE(inst.set_two_bone_ik_target(0u, Vec3(0.75f, 1.55f, 0.2f), Vec3(0.0f, inf_v, 0.0f)));
            STRATUM_EXPECT_FALSE(inst.set_two_bone_ik_target(0u, Vec3(0.75f, 1.55f, 0.2f), std::nullopt, nan_v));
            STRATUM_EXPECT_FALSE(inst.set_fabrik_ik_target(0u, Vec3(0.0f, 0.0f, inf_v)));
            STRATUM_EXPECT_FALSE(inst.set_fabrik_ik_target(0u, Vec3(-0.75f, 1.5f, 0.15f), nan_v));

            std::vector<PoseTrs> pose(skel.joint_count());
            std::vector<float> mw;
            RootMotionDelta rmd{};
            inst.step(1.0f / 60.0f, skel, clips, nullptr, pose, mw, rmd);
            STRATUM_EXPECT_TRUE(inst.last_two_bone_ik_result(0u).valid);
            STRATUM_EXPECT_TRUE(std::isfinite(inst.last_two_bone_ik_result(0u).final_error));
            STRATUM_EXPECT_TRUE(inst.last_fabrik_ik_result(0u).valid);
            STRATUM_EXPECT_TRUE(std::isfinite(inst.last_fabrik_ik_result(0u).final_error));
        }
    }

    // Regression #7: Whole-component skeleton JSON object overrides extract anim_graph dependency in scene & prefab
    {
        scene::JsonValue sk_obj = scene::JsonValue::make_object();
        sk_obj.set("uri", "assets/hero.glb");
        sk_obj.set("anim_graph", "animations/override_hero.stanim");

        scene::PrefabOverride sk_ov{};
        sk_ov.target_path = "Root";
        sk_ov.field_path = "skeleton";
        sk_ov.value = sk_obj;
        sk_ov.remove_component = false;

        scene::SceneDocument sdoc{};
        scene::ScenePrefabInstance pi{};
        pi.name = "HeroInst";
        pi.prefab_uri = "prefabs/hero.stprefab";
        pi.overrides.push_back(sk_ov);
        sdoc.prefab_instances.push_back(pi);

        const auto sdeps = scene::extract_scene_dependencies(sdoc);
        STRATUM_EXPECT_TRUE(std::find(sdeps.begin(), sdeps.end(), "animations/override_hero.stanim") != sdeps.end());

        scene::PrefabDocument pdoc{};
        pdoc.name = "DerivedHero";
        pdoc.base_uri = "prefabs/base.stprefab";
        pdoc.base_overrides.push_back(sk_ov);
        const auto pdeps = scene::extract_prefab_dependencies(pdoc);
        STRATUM_EXPECT_TRUE(std::find(pdeps.begin(), pdeps.end(), "animations/override_hero.stanim") != pdeps.end());
    }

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
