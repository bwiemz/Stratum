#include "stratum/animation/animation_cpu.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/retargeter.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::animation;

void finalize_skeleton_ibms(Skeleton& skel) {
    std::vector<PoseTrs> rest(skel.joint_count());
    skel.fill_rest_pose(rest);
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, rest, globals);
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        skel.joints[i].inverse_bind_matrix = globals[i].inverse();
    }
}

Vec3 joint_pos_global(const Skeleton& skel, std::span<const PoseTrs> pose, int32_t idx) {
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, pose, globals);
    const Mat4& m = globals[static_cast<size_t>(idx)];
    return Vec3(m.cols[3].x, m.cols[3].y, m.cols[3].z);
}

// 2.1m Guardian Skeleton (Stratum naming, T-pose arms along +/-X, 1 spine bone, 16 joints + Crest + Twist)
Skeleton build_guardian_210cm_tpose() {
    Skeleton s{};
    s.name = "Guardian210cmTPose";
    auto add = [&](const char* name, int32_t parent, Vec3 lp, Quat lr = Quat::identity()) -> int32_t {
        Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = lr.normalized();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(s.joints.size());
        s.joints.push_back(std::move(j));
        return idx;
    };

    const int32_t root   = add("Root",      -1,     Vec3( 0.00f,  0.00f,  0.00f));
    const int32_t pelvis = add("Pelvis",    root,   Vec3( 0.00f,  1.05f,  0.00f));
    const int32_t spine  = add("Spine",     pelvis, Vec3( 0.00f,  0.42f,  0.00f));
    const int32_t head   = add("Head",      spine,  Vec3( 0.00f,  0.43f,  0.00f));
    const int32_t sh_l   = add("ShoulderL", spine,  Vec3(-0.22f,  0.30f,  0.00f));
    const int32_t el_l   = add("ElbowL",    sh_l,   Vec3(-0.34f,  0.00f,  0.00f));
    (void)                 add("HandL",     el_l,   Vec3(-0.32f,  0.00f,  0.00f));
    const int32_t sh_r   = add("ShoulderR", spine,  Vec3( 0.22f,  0.30f,  0.00f));
    const int32_t el_r   = add("ElbowR",    sh_r,   Vec3( 0.34f,  0.00f,  0.00f));
    (void)                 add("HandR",     el_r,   Vec3( 0.32f,  0.00f,  0.00f));
    const int32_t hip_l  = add("HipL",      pelvis, Vec3(-0.15f, -0.05f,  0.00f));
    const int32_t knee_l = add("KneeL",     hip_l,  Vec3( 0.00f, -0.50f,  0.02f));
    (void)                 add("FootL",     knee_l, Vec3( 0.00f, -0.50f, -0.02f)); // bind Y = 0.0
    const int32_t hip_r  = add("HipR",      pelvis, Vec3( 0.15f, -0.05f,  0.00f));
    const int32_t knee_r = add("KneeR",     hip_r,  Vec3( 0.00f, -0.50f,  0.02f));
    (void)                 add("FootR",     knee_r, Vec3( 0.00f, -0.50f, -0.02f)); // bind Y = 0.0
    const int32_t cr     = add("CrestRoot", head,   Vec3( 0.00f,  0.10f, -0.12f));
    (void)                 add("CrestTip",  cr,     Vec3( 0.00f, -0.35f, -0.15f));
    (void)                 add("ForearmTwistR", el_r, Vec3(0.16f, 0.00f, 0.00f));
    finalize_skeleton_ibms(s);
    return s;
}

// 1.35m Agile Skeleton (Mixamo naming, A-pose arms tilted -45 deg down, 3 spine bones + neck,
// AND rotated local bone axes on limbs to test arbitrary local axis invariance!)
Skeleton build_agile_135cm_apose_mixamo() {
    Skeleton s{};
    s.name = "Agile135cmAPoseMixamo";
    auto add = [&](const char* name, int32_t parent, Vec3 lp, Quat lr = Quat::identity()) -> int32_t {
        Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = lr.normalized();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(s.joints.size());
        s.joints.push_back(std::move(j));
        return idx;
    };

    // A-pose left arm angled -45 deg down (Z = +45 deg around -X), plus local X roll twist of 30 deg
    const Quat apose_l = (Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(45.0f)) *
                          Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(30.0f))).normalized();
    const Quat apose_r = (Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-45.0f)) *
                          Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(-25.0f))).normalized();

    const int32_t root   = add("mixamorig:Root",         -1,     Vec3( 0.00f,  0.00f,  0.00f));
    const int32_t hips   = add("mixamorig:Hips",         root,   Vec3( 0.00f,  0.675f, 0.00f));
    const int32_t sp0    = add("mixamorig:Spine",        hips,   Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t sp1    = add("mixamorig:Spine1",       sp0,    Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t sp2    = add("mixamorig:Spine2",       sp1,    Vec3( 0.00f,  0.10f,  0.00f));
    const int32_t neck   = add("mixamorig:Neck",         sp2,    Vec3( 0.00f,  0.12f,  0.00f));
    (void)                 add("mixamorig:Head",         neck,   Vec3( 0.00f,  0.13f,  0.00f));
    const int32_t arm_l  = add("mixamorig:LeftArm",      sp2,    Vec3(-0.14f,  0.08f,  0.00f), apose_l);
    const int32_t farm_l = add("mixamorig:LeftForeArm",  arm_l,  Vec3(-0.22f,  0.00f,  0.00f));
    (void)                 add("mixamorig:LeftHand",     farm_l, Vec3(-0.20f,  0.00f,  0.00f));
    const int32_t arm_r  = add("mixamorig:RightArm",     sp2,    Vec3( 0.14f,  0.08f,  0.00f), apose_r);
    const int32_t farm_r = add("mixamorig:RightForeArm", arm_r,  Vec3( 0.22f,  0.00f,  0.00f));
    (void)                 add("mixamorig:RightHand",    farm_r, Vec3( 0.20f,  0.00f,  0.00f));
    const int32_t leg_l  = add("mixamorig:LeftUpLeg",    hips,   Vec3(-0.10f, -0.035f, 0.00f));
    const int32_t knee_l = add("mixamorig:LeftLeg",      leg_l,  Vec3( 0.00f, -0.32f,  0.015f));
    (void)                 add("mixamorig:LeftFoot",     knee_l, Vec3( 0.00f, -0.32f, -0.015f)); // bind Y = 0.0
    const int32_t leg_r  = add("mixamorig:RightUpLeg",   hips,   Vec3( 0.10f, -0.035f, 0.00f));
    const int32_t knee_r = add("mixamorig:RightLeg",     leg_r,  Vec3( 0.00f, -0.32f,  0.015f));
    (void)                 add("mixamorig:RightFoot",    knee_r, Vec3( 0.00f, -0.32f, -0.015f)); // bind Y = 0.0
    finalize_skeleton_ibms(s);
    return s;
}

// 5-bone chain skeleton for FABRIK verification
Skeleton build_five_bone_chain_skeleton() {
    Skeleton s{};
    s.name = "FiveBoneChain";
    for (int i = 0; i < 6; ++i) {
        Joint j{};
        j.name = "Seg" + std::to_string(i);
        j.parent_index = i - 1;
        j.rest_pos = (i == 0) ? Float3{0.0f, 0.0f, 0.0f} : Float3{0.0f, 0.40f, 0.0f};
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        s.joints.push_back(std::move(j));
    }
    finalize_skeleton_ibms(s);
    return s;
}

// 4-bone Look-At chain (Spine -> Chest -> Neck -> Head) + Twist driver + Spring bone
Skeleton build_control_rig_test_skeleton() {
    Skeleton s{};
    s.name = "ControlRigTestSkel";
    auto add = [&](const char* name, int32_t parent, Vec3 lp) -> int32_t {
        Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(s.joints.size());
        s.joints.push_back(std::move(j));
        return idx;
    };
    const int32_t root   = add("Root",          -1,     Vec3( 0.00f,  0.00f,  0.00f));
    const int32_t pelvis = add("Pelvis",        root,   Vec3( 0.00f,  1.00f,  0.00f));
    const int32_t spine  = add("Spine",         pelvis, Vec3( 0.00f,  0.20f,  0.00f));
    const int32_t chest  = add("Chest",         spine,  Vec3( 0.00f,  0.22f,  0.00f));
    const int32_t neck   = add("Neck",          chest,  Vec3( 0.00f,  0.18f,  0.00f));
    const int32_t head   = add("Head",          neck,   Vec3( 0.00f,  0.15f,  0.00f));
    const int32_t sh_r   = add("ShoulderR",     chest,  Vec3( 0.20f,  0.12f,  0.00f));
    const int32_t el_r   = add("ElbowR",        sh_r,   Vec3( 0.35f,  0.00f,  0.00f));
    (void)                 add("HandR",         el_r,   Vec3( 0.35f,  0.00f,  0.00f));
    (void)                 add("ForearmTwist1", el_r,   Vec3( 0.12f,  0.00f,  0.00f));
    (void)                 add("ForearmTwist2", el_r,   Vec3( 0.24f,  0.00f,  0.00f));
    const int32_t hip_l  = add("HipL",          pelvis, Vec3(-0.14f, -0.04f,  0.00f));
    const int32_t knee_l = add("KneeL",         hip_l,  Vec3( 0.00f, -0.48f,  0.02f));
    (void)                 add("FootL",         knee_l, Vec3( 0.00f, -0.48f, -0.02f));
    const int32_t cape0  = add("CapeRoot",      chest,  Vec3( 0.00f,  0.10f, -0.15f));
    (void)                 add("CapeTip",       cape0,  Vec3( 0.00f, -0.45f, -0.10f));
    (void)head;
    finalize_skeleton_ibms(s);
    return s;
}

} // namespace

// ============================================================================
// 1. Cross-Skeleton IK Retargeter Tests (T-pose <-> A-pose, 2.1m <-> 1.35m,
//    Naming Conventions, Pelvis/Root Scaling, Floor Contact < 1mm, Clip Parity)
// ============================================================================

STRATUM_TEST(retarget_heterogeneous_tpose_apose_and_proportions) {
    const Skeleton guardian = build_guardian_210cm_tpose();
    const Skeleton agile = build_agile_135cm_apose_mixamo();

    // Auto-build profile across completely different naming conventions & bone counts (1 spine vs 3 spines)
    const RetargetProfile prof = auto_build_retarget_profile(guardian, agile, "GuardianToAgile");
    STRATUM_EXPECT_TRUE(validate_retarget_profile(prof, &guardian, &agile).has_value());
    STRATUM_EXPECT_EQ(prof.src_pelvis_bone, "Pelvis");
    STRATUM_EXPECT_EQ(prof.dst_pelvis_bone, "mixamorig:Hips");
    STRATUM_EXPECT_TRUE(prof.chains.size() >= 6u);

    auto compiled_res = compile_retarget_profile(prof, guardian, agile);
    STRATUM_EXPECT_TRUE(compiled_res.has_value());
    const CompiledRetargetMapping& mapping = *compiled_res;

    // Verify exact pelvis height ratio: 0.675 / 1.05 = 0.642857...
    const float expected_ratio = 0.675f / 1.05f;
    STRATUM_EXPECT_NEAR(mapping.height_scale, expected_ratio, 1e-4f);

    // Case A: Guardian holds T-pose (arms horizontal along +X / -X).
    // Agile character (A-pose in bind with rotated local axes!) MUST align its arms horizontally to match T-pose!
    std::vector<PoseTrs> src_pose(guardian.joint_count());
    guardian.fill_rest_pose(src_pose);
    std::vector<PoseTrs> dst_pose(agile.joint_count());

    const RetargetPoseStats st_tpose = retarget_pose(mapping, guardian, src_pose, agile, dst_pose);
    STRATUM_EXPECT_TRUE(st_tpose.valid);
    STRATUM_EXPECT_TRUE(st_tpose.bones_retargeted >= 14u);

    const Vec3 arm_r_dir = normalize(
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:RightForeArm")) -
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:RightArm")));
    const Vec3 arm_l_dir = normalize(
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:LeftForeArm")) -
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:LeftArm")));
    STRATUM_EXPECT_TRUE(dot(arm_r_dir, Vec3(1.0f, 0.0f, 0.0f)) > 0.999f);
    STRATUM_EXPECT_TRUE(dot(arm_l_dir, Vec3(-1.0f, 0.0f, 0.0f)) > 0.999f);

    // Case B: Guardian raises right arm +35 deg above horizontal, moves Root forward 2.0m,
    // and crouches pelvis down -0.14m while feet stay on floor!
    const int32_t g_root = guardian.find_joint("Root");
    const int32_t g_pelvis = guardian.find_joint("Pelvis");
    const int32_t g_shr = guardian.find_joint("ShoulderR");
    const int32_t g_elr = guardian.find_joint("ElbowR");
    src_pose[static_cast<size_t>(g_root)].position = Float3{0.0f, 0.0f, 2.0f};
    src_pose[static_cast<size_t>(g_pelvis)].position = Float3{0.0f, 1.05f - 0.14f, 0.0f};
    src_pose[static_cast<size_t>(g_shr)].rotation = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(35.0f));
    src_pose[static_cast<size_t>(g_elr)].rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(45.0f));

    // Keep source feet planted at Y = 0 using TwoBoneIK on source first
    TwoBoneIkParams src_l_ik{};
    src_l_ik.root_joint = static_cast<uint32_t>(guardian.find_joint("HipL"));
    src_l_ik.mid_joint = static_cast<uint32_t>(guardian.find_joint("KneeL"));
    src_l_ik.end_joint = static_cast<uint32_t>(guardian.find_joint("FootL"));
    src_l_ik.target_pos = Vec3(-0.15f, 0.0f, 2.0f);
    src_l_ik.pole_target = Vec3(-0.15f, 0.5f, 3.0f);
    STRATUM_EXPECT_TRUE(solve_two_bone_ik(guardian, src_pose, src_l_ik).valid);

    TwoBoneIkParams src_r_ik = src_l_ik;
    src_r_ik.root_joint = static_cast<uint32_t>(guardian.find_joint("HipR"));
    src_r_ik.mid_joint = static_cast<uint32_t>(guardian.find_joint("KneeR"));
    src_r_ik.end_joint = static_cast<uint32_t>(guardian.find_joint("FootR"));
    src_r_ik.target_pos = Vec3(0.15f, 0.0f, 2.0f);
    src_r_ik.pole_target = Vec3(0.15f, 0.5f, 3.0f);
    STRATUM_EXPECT_TRUE(solve_two_bone_ik(guardian, src_pose, src_r_ik).valid);

    const RetargetPoseStats st_anim = retarget_pose(mapping, guardian, src_pose, agile, dst_pose);
    STRATUM_EXPECT_TRUE(st_anim.valid);
    STRATUM_EXPECT_TRUE(st_anim.ik_chains_solved >= 2u);

    // Verify Root translation scaled cleanly by height_scale (2.0 * 0.642857 = 1.2857m)
    const Vec3 agile_root_pos = joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:Root"));
    STRATUM_EXPECT_NEAR(agile_root_pos.z, 2.0f * expected_ratio, 1e-3f);

    // Verify Pelvis crouch scaled cleanly by height_scale
    const Vec3 agile_hips_pos = joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:Hips"));
    STRATUM_EXPECT_NEAR(agile_hips_pos.y, 0.675f - 0.14f * expected_ratio, 1e-3f);

    // Verify RightArm orientation matches source RightArm model-space direction within < 1 deg!
    const Vec3 src_arm_dir = normalize(
        joint_pos_global(guardian, src_pose, guardian.find_joint("ElbowR")) -
        joint_pos_global(guardian, src_pose, g_shr));
    const Vec3 dst_arm_dir = normalize(
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:RightForeArm")) -
        joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:RightArm")));
    STRATUM_EXPECT_TRUE(dot(src_arm_dir, dst_arm_dir) > 0.999f);

    // Verify Foot Floor Contact < 1mm (0.001m)!
    const Vec3 foot_l_pos = joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:LeftFoot"));
    const Vec3 foot_r_pos = joint_pos_global(agile, dst_pose, agile.find_joint("mixamorig:RightFoot"));
    STRATUM_EXPECT_TRUE(std::abs(foot_l_pos.y) < 0.001f);
    STRATUM_EXPECT_TRUE(std::abs(foot_r_pos.y) < 0.001f);

    // Reverse direction: 1.35m A-pose Agile -> 2.1m T-pose Guardian
    const RetargetProfile rev_prof = auto_build_retarget_profile(agile, guardian, "AgileToGuardian");
    auto rev_compiled = compile_retarget_profile(rev_prof, agile, guardian);
    STRATUM_EXPECT_TRUE(rev_compiled.has_value());
    STRATUM_EXPECT_NEAR(rev_compiled->height_scale, 1.05f / 0.675f, 1e-4f);
    std::vector<PoseTrs> roundtrip_guardian(guardian.joint_count());
    const auto rev_st = retarget_pose(*rev_compiled, agile, dst_pose, guardian, roundtrip_guardian);
    STRATUM_EXPECT_TRUE(rev_st.valid);
    const Vec3 rt_root_pos = joint_pos_global(guardian, roundtrip_guardian, g_root);
    STRATUM_EXPECT_NEAR(rt_root_pos.z, 2.0f, 2e-3f);
    const Vec3 rt_arm_dir = normalize(
        joint_pos_global(guardian, roundtrip_guardian, guardian.find_joint("ElbowR")) -
        joint_pos_global(guardian, roundtrip_guardian, g_shr));
    STRATUM_EXPECT_TRUE(dot(src_arm_dir, rt_arm_dir) > 0.998f);

    // Offline retarget_clip vs live retarget_pose exact parity + event preservation!
    AnimationClip src_clip{};
    src_clip.name = "Stride";
    src_clip.duration_sec = 0.5f;
    src_clip.events.push_back(AnimEvent{0.25f, "footstep_l", 1.0f});
    JointTrack tr_r{};
    tr_r.joint_index = static_cast<uint32_t>(g_root);
    tr_r.positions.push_back({0.0f, Float3{0.0f, 0.0f, 0.0f}, {}, {}});
    tr_r.positions.push_back({0.5f, Float3{0.0f, 0.0f, 1.5f}, {}, {}});
    JointTrack tr_arm{};
    tr_arm.joint_index = static_cast<uint32_t>(g_shr);
    tr_arm.rotations.push_back({0.0f, Quat::identity(), {}, {}});
    tr_arm.rotations.push_back({0.5f, Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(40.0f)), {}, {}});
    src_clip.tracks = {std::move(tr_r), std::move(tr_arm)};
    src_clip.sort_and_finalize();

    auto baked_res = retarget_clip(mapping, guardian, src_clip, agile, 20.0f);
    STRATUM_EXPECT_TRUE(baked_res.has_value());
    STRATUM_EXPECT_EQ(baked_res->events.size(), 1u);
    STRATUM_EXPECT_EQ(baked_res->events[0].name, "footstep_l");

    // Sample offline clip at exact sample timestamp t = 0.25s and compare to live retarget_pose
    std::vector<PoseTrs> live_src(guardian.joint_count());
    guardian.fill_rest_pose(live_src);
    src_clip.sample_pose(0.25f, false, live_src);
    std::vector<PoseTrs> live_dst(agile.joint_count());
    STRATUM_EXPECT_TRUE(retarget_pose(mapping, guardian, live_src, agile, live_dst).valid);

    std::vector<PoseTrs> clip_dst(agile.joint_count());
    agile.fill_rest_pose(clip_dst);
    baked_res->sample_pose(0.25f, false, clip_dst);

    for (uint32_t j = 0u; j < agile.joint_count(); ++j) {
        STRATUM_EXPECT_TRUE(length(Vec3(live_dst[j].position) - Vec3(clip_dst[j].position)) < 1e-4f);
        const float qd = std::abs(
            live_dst[j].rotation.x * clip_dst[j].rotation.x +
            live_dst[j].rotation.y * clip_dst[j].rotation.y +
            live_dst[j].rotation.z * clip_dst[j].rotation.z +
            live_dst[j].rotation.w * clip_dst[j].rotation.w);
        STRATUM_EXPECT_TRUE(qd > 0.9999f);
    }

    // UE Mannequin -> Rigify naming auto-map smoke test
    Skeleton ue{};
    ue.name = "UE5Mannequin";
    auto add_s = [](Skeleton& sk, const char* nm, int32_t p, Vec3 lp) -> int32_t {
        Joint j{};
        j.name = nm; j.parent_index = p; j.rest_pos = lp.to_float3();
        sk.joints.push_back(std::move(j));
        return static_cast<int32_t>(sk.joints.size()) - 1;
    };
    const int32_t ur = add_s(ue, "root", -1, Vec3::zero());
    const int32_t up = add_s(ue, "pelvis", ur, Vec3(0.0f, 0.95f, 0.0f));
    const int32_t us = add_s(ue, "spine_01", up, Vec3(0.0f, 0.25f, 0.0f));
    const int32_t ucl = add_s(ue, "clavicle_l", us, Vec3(-0.08f, 0.20f, 0.0f));
    const int32_t uua = add_s(ue, "upperarm_l", ucl, Vec3(-0.12f, 0.0f, 0.0f));
    const int32_t ula = add_s(ue, "lowerarm_l", uua, Vec3(-0.28f, 0.0f, 0.0f));
    (void)add_s(ue, "hand_l", ula, Vec3(-0.26f, 0.0f, 0.0f));
    finalize_skeleton_ibms(ue);

    Skeleton rigify{};
    rigify.name = "Rigify";
    const int32_t rr = add_s(rigify, "root", -1, Vec3::zero());
    const int32_t rp = add_s(rigify, "DEF-pelvis", rr, Vec3(0.0f, 0.90f, 0.0f));
    const int32_t rs = add_s(rigify, "DEF-spine", rp, Vec3(0.0f, 0.22f, 0.0f));
    const int32_t rcl = add_s(rigify, "DEF-shoulder.L", rs, Vec3(-0.07f, 0.18f, 0.0f));
    const int32_t rua = add_s(rigify, "DEF-upper_arm.L", rcl, Vec3(-0.11f, 0.0f, 0.0f));
    const int32_t rla = add_s(rigify, "DEF-forearm.L", rua, Vec3(-0.25f, 0.0f, 0.0f));
    (void)add_s(rigify, "DEF-hand.L", rla, Vec3(-0.24f, 0.0f, 0.0f));
    finalize_skeleton_ibms(rigify);

    const RetargetProfile ue_to_rig = auto_build_retarget_profile(ue, rigify, "UEToRigify");
    STRATUM_EXPECT_TRUE(compile_retarget_profile(ue_to_rig, ue, rigify).has_value());
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 2. Control Rig FABRIK 5-Bone Chain, Two-Bone Soft-Extension, Aim/Look-At,
//    Twist Distribution, Floor Contact Lock, NaN/Zero-Length Bone Safety
// ============================================================================

STRATUM_TEST(control_rig_fabrik_five_bone_limits_and_edge_cases) {
    const Skeleton chain = build_five_bone_chain_skeleton(); // 5 bones * 0.4m = 2.0m reach

    ControlRigGraph g{};
    g.name = "FabrikFiveBone";
    ControlRigNode fn{};
    fn.id = 1u;
    fn.kind = ControlRigNodeKind::FabrikIK;
    fn.name = "SpineChain";
    fn.chain_bones = {"Seg0", "Seg1", "Seg2", "Seg3", "Seg4", "Seg5"};
    fn.target_pos = Float3{0.95f, 1.15f, 0.40f};
    fn.pole_vector = Float3{0.0f, 1.0f, 2.0f};
    fn.use_pole_vector = true;
    fn.tolerance = 1e-4f;
    fn.max_iterations = 32u;
    g.nodes.push_back(fn);

    auto comp = compile_control_rig(g, chain);
    STRATUM_EXPECT_TRUE(comp.has_value());
    ControlRigInstance inst(*comp);

    // Reachable target -> < 1mm convergence!
    std::vector<PoseTrs> pose(chain.joint_count());
    chain.fill_rest_pose(pose);
    inst.evaluate(chain, pose, 1.0f / 60.0f);
    const auto r1 = inst.last_node_result(1u);
    STRATUM_EXPECT_TRUE(r1.valid);
    STRATUM_EXPECT_TRUE(r1.converged);
    STRATUM_EXPECT_TRUE(r1.final_error < 0.001f); // < 1mm!

    // Unreachable target (dist = 5.0m > 2.0m reach) -> smoothly clamped, finite, zero NaN!
    chain.fill_rest_pose(pose);
    STRATUM_EXPECT_TRUE(inst.set_node_target(1u, Vec3(3.0f, 4.0f, 0.0f)));
    inst.evaluate(chain, pose, 1.0f / 60.0f);
    const auto r2 = inst.last_node_result(1u);
    STRATUM_EXPECT_TRUE(r2.valid);
    STRATUM_EXPECT_TRUE(r2.clamped);
    for (const PoseTrs& p : pose) {
        STRATUM_EXPECT_TRUE(std::isfinite(p.rotation.x) && std::isfinite(p.rotation.w));
    }

    // Tight per-bone angular swing limits (20 deg each) -> respects limits & marks clamped!
    g.nodes[0].max_swing_angles_deg = {20.0f, 20.0f, 20.0f, 20.0f, 20.0f};
    g.nodes[0].target_pos = Float3{1.4f, 0.1f, 0.0f};
    auto comp_lim = compile_control_rig(g, chain);
    STRATUM_EXPECT_TRUE(comp_lim.has_value());
    ControlRigInstance inst_lim(*comp_lim);
    chain.fill_rest_pose(pose);
    inst_lim.evaluate(chain, pose, 1.0f / 60.0f);
    const auto r3 = inst_lim.last_node_result(1u);
    STRATUM_EXPECT_TRUE(r3.valid);
    STRATUM_EXPECT_TRUE(r3.clamped);
    const Vec3 seg1_dir = normalize(joint_pos_global(chain, pose, 1) - joint_pos_global(chain, pose, 0));
    const float angle0_deg = degrees(std::acos(std::clamp(dot(seg1_dir, Vec3(0.0f, 1.0f, 0.0f)), -1.0f, 1.0f)));
    STRATUM_EXPECT_TRUE(angle0_deg <= 21.0f);

    // NaN target override rejected safely
    STRATUM_EXPECT_FALSE(inst.set_node_target(1u, Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f)));

    // Zero-length bone safety (must not divide by zero or output NaN)
    Skeleton degenerate = build_five_bone_chain_skeleton();
    degenerate.joints[2].rest_pos = Float3{0.0f, 0.0f, 0.0f};
    finalize_skeleton_ibms(degenerate);
    auto comp_deg = compile_control_rig(g, degenerate);
    STRATUM_EXPECT_TRUE(comp_deg.has_value());
    ControlRigInstance inst_deg(*comp_deg);
    std::vector<PoseTrs> deg_pose(degenerate.joint_count());
    degenerate.fill_rest_pose(deg_pose);
    inst_deg.evaluate(degenerate, deg_pose, 1.0f / 60.0f);
    STRATUM_EXPECT_FALSE(inst_deg.last_node_result(1u).valid);
    for (const PoseTrs& p : deg_pose) {
        STRATUM_EXPECT_TRUE(std::isfinite(p.rotation.x) && std::isfinite(p.rotation.w));
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(control_rig_two_bone_aim_twist_floor_lock) {
    const Skeleton skel = build_control_rig_test_skeleton();

    ControlRigGraph g{};
    g.name = "FullControlRig";

    // 1. Two-bone IK with pole vector + soft-extension anti-pop
    {
        ControlRigNode n{};
        n.id = 1u;
        n.kind = ControlRigNodeKind::TwoBoneIK;
        n.name = "ArmTwoBone";
        n.root_bone = "ShoulderR";
        n.mid_bone = "ElbowR";
        n.end_bone = "HandR";
        n.target_pos = Float3{0.55f, 1.38f, 0.35f};
        n.pole_vector = Float3{0.35f, 1.30f, -0.50f};
        n.use_pole_vector = true;
        n.soft_extension_start = 0.92f;
        n.max_extension_ratio = 0.995f;
        g.nodes.push_back(n);
    }
    // 2. 4-bone weighted Aim / Look-At (Spine -> Chest -> Neck -> Head)
    {
        ControlRigNode n{};
        n.id = 2u;
        n.kind = ControlRigNodeKind::AimLookAt;
        n.name = "SpineHeadLookAt";
        n.chain_bones = {"Spine", "Chest", "Neck", "Head"};
        n.bone_weights = {0.15f, 0.25f, 0.25f, 0.35f};
        n.target_pos = Float3{1.5f, 1.95f, 2.0f}; // ~37 deg right, slightly up
        n.aim_axis = Float3{0.0f, 0.0f, 1.0f};
        n.up_axis = Float3{0.0f, 1.0f, 0.0f};
        n.max_yaw_deg = 70.0f;
        n.max_pitch_deg = 40.0f;
        n.half_life_sec = 0.0f;
        g.nodes.push_back(n);
    }
    // 3. Twist Distribution (HandR -> ForearmTwist1 [0.35], ForearmTwist2 [0.70] + corrective scale driver)
    {
        ControlRigNode n{};
        n.id = 3u;
        n.kind = ControlRigNodeKind::TwistDistribution;
        n.name = "ForearmTwistSplit";
        n.source_bone = "HandR";
        n.chain_bones = {"ForearmTwist1", "ForearmTwist2"};
        n.twist_axis = Float3{1.0f, 0.0f, 0.0f};
        n.twist_weights = {0.35f, 0.70f};
        n.driven_scale_per_rad = Float3{0.0f, 0.05f, 0.05f};
        g.nodes.push_back(n);
    }
    // 4. Floor Contact Lock (HipL -> KneeL -> FootL pinned to Y = 0.05)
    {
        ControlRigNode n{};
        n.id = 4u;
        n.kind = ControlRigNodeKind::FloorContactLock;
        n.name = "LeftFootFloorLock";
        n.root_bone = "HipL";
        n.mid_bone = "KneeL";
        n.end_bone = "FootL";
        n.floor_height = 0.05f;
        n.lock_threshold = 0.12f;
        n.pole_vector = Float3{-0.14f, 0.50f, 0.80f};
        n.use_pole_vector = true;
        g.nodes.push_back(n);
    }

    g.edges = {{2u, 1u}, {1u, 3u}, {2u, 4u}};
    auto comp = compile_control_rig(g, skel);
    STRATUM_EXPECT_TRUE(comp.has_value());
    ControlRigInstance inst(*comp);

    std::vector<PoseTrs> pose(skel.joint_count());
    skel.fill_rest_pose(pose);
    // Twist HandR by +80 deg around local X and sink Pelvis slightly so FootL penetrates floor
    pose[static_cast<size_t>(skel.find_joint("HandR"))].rotation =
        Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(80.0f));
    pose[static_cast<size_t>(skel.find_joint("Pelvis"))].position.y = 0.94f;

    inst.evaluate(skel, pose, 1.0f / 60.0f);

    // Check TwoBoneIK accuracy + elbow bent toward pole (-Z)
    const auto r_tb = inst.last_node_result("ArmTwoBone");
    STRATUM_EXPECT_TRUE(r_tb.valid);
    STRATUM_EXPECT_TRUE(r_tb.final_error < 0.002f);
    const Vec3 elbow_p = joint_pos_global(skel, pose, skel.find_joint("ElbowR"));
    STRATUM_EXPECT_TRUE(elbow_p.z < 0.18f); // pulled toward -Z pole!

    // Check Look-At aimed head toward target
    const auto r_aim = inst.last_node_result("SpineHeadLookAt");
    STRATUM_EXPECT_TRUE(r_aim.valid);
    STRATUM_EXPECT_TRUE(std::abs(r_aim.metric) > 25.0f);
    STRATUM_EXPECT_TRUE(r_aim.final_error < 0.08f); // radians (< ~4.5 deg!)

    // Check TwistDistribution split (80 deg * 0.35 = 28 deg, 80 deg * 0.70 = 56 deg) + corrective scale!
    const auto r_tw = inst.last_node_result("ForearmTwistSplit");
    STRATUM_EXPECT_TRUE(r_tw.valid);
    STRATUM_EXPECT_NEAR(r_tw.metric, 80.0f, 1.0f);
    const Quat q_tw1 = pose[static_cast<size_t>(skel.find_joint("ForearmTwist1"))].rotation;
    const Quat q_tw2 = pose[static_cast<size_t>(skel.find_joint("ForearmTwist2"))].rotation;
    const float a_tw1 = degrees(2.0f * std::atan2(q_tw1.x, q_tw1.w));
    const float a_tw2 = degrees(2.0f * std::atan2(q_tw2.x, q_tw2.w));
    STRATUM_EXPECT_NEAR(a_tw1, 28.0f, 1.0f);
    STRATUM_EXPECT_NEAR(a_tw2, 56.0f, 1.0f);
    STRATUM_EXPECT_TRUE(pose[static_cast<size_t>(skel.find_joint("ForearmTwist2"))].scale.y > 1.02f);

    // Check FloorContactLock pinned FootL to Y = 0.05 (< 2mm)!
    const auto r_fl = inst.last_node_result("LeftFootFloorLock");
    STRATUM_EXPECT_TRUE(r_fl.valid);
    STRATUM_EXPECT_TRUE(r_fl.final_error < 0.002f);
    const Vec3 foot_l_p = joint_pos_global(skel, pose, skel.find_joint("FootL"));
    STRATUM_EXPECT_NEAR(foot_l_p.y, 0.05f, 0.002f);

    // Verify TwoBoneIK soft-extension stays strictly below full lock without popping
    skel.fill_rest_pose(pose);
    const Vec3 sh_pos = joint_pos_global(skel, pose, skel.find_joint("ShoulderR"));
    STRATUM_EXPECT_TRUE(inst.set_node_target("ArmTwoBone", sh_pos + Vec3(0.90f, 0.0f, 0.0f)));
    inst.evaluate(skel, pose, 1.0f / 60.0f);
    const Vec3 hand_ext = joint_pos_global(skel, pose, skel.find_joint("HandR"));
    const float reach_dist = length(hand_ext - sh_pos);
    STRATUM_EXPECT_TRUE(reach_dist < 0.70f * 0.996f);
    STRATUM_EXPECT_TRUE(reach_dist > 0.70f * 0.92f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 3. Deterministic Spring Parity Across 30/60/120/240 FPS + Teleport/Huge-dt +
//    Full DET2 Save/Load Mid-Run Bit-Exact Parity!
// ============================================================================

STRATUM_TEST(control_rig_spring_cross_fps_parity_and_safety) {
    const Skeleton skel = build_control_rig_test_skeleton();

    ControlRigGraph g{};
    g.name = "CapeSpringRig";
    ControlRigNode sn{};
    sn.id = 10u;
    sn.kind = ControlRigNodeKind::SpringSecondary;
    sn.name = "CapeSpring";
    sn.source_bone = "CapeRoot";
    sn.child_bone = "CapeTip";
    sn.stiffness = 65.0f;
    sn.damping = 6.5f;
    sn.gravity = Float3{1.5f, -9.81f, -3.2f}; // wind + gravity!
    sn.max_angle_deg = 40.0f;
    sn.fixed_dt = 1.0f / 240.0f;
    sn.teleport_threshold = 2.0f;
    sn.simulate_in_world_space = true;
    g.nodes.push_back(sn);

    auto comp = compile_control_rig(g, skel);
    STRATUM_EXPECT_TRUE(comp.has_value());

    // Run identical 1.0 second simulation at 30, 60, 120, and 240 FPS -> MUST BE BIT-EXACT!
    const uint32_t fps_list[4] = {30u, 60u, 120u, 240u};
    uint64_t baseline_hash = 0ULL;
    ControlRigSpringBoneState baseline_spring{};
    PoseTrs baseline_cape_pose{};

    for (uint32_t fi = 0u; fi < 4u; ++fi) {
        const uint32_t fps = fps_list[fi];
        const float dt = 1.0f / static_cast<float>(fps);
        ControlRigInstance inst(*comp);
        std::vector<PoseTrs> pose(skel.joint_count());
        skel.fill_rest_pose(pose);

        // Initialize at t=0, then step exactly 1.0 second
        inst.evaluate(skel, pose, 0.0f, Mat4::identity());
        for (uint32_t step = 0u; step < fps; ++step) {
            skel.fill_rest_pose(pose);
            inst.evaluate(skel, pose, dt, Mat4::identity());
        }

        const auto* sp = inst.spring_state(10u);
        STRATUM_EXPECT_TRUE(sp != nullptr);
        STRATUM_EXPECT_EQ(sp->step_count, 240ULL);
        STRATUM_EXPECT_EQ(sp->accum_ticks, 0ULL);
        STRATUM_EXPECT_TRUE(inst.last_node_result(10u).metric > 1.0f); // actually deflected under wind+gravity!
        STRATUM_EXPECT_TRUE(inst.last_node_result(10u).metric <= 40.5f); // cone constraint respected!

        const uint64_t h = inst.compute_state_hash();
        const PoseTrs cape_p = pose[static_cast<size_t>(skel.find_joint("CapeRoot"))];
        if (fi == 0u) {
            baseline_hash = h;
            baseline_spring = *sp;
            baseline_cape_pose = cape_p;
        } else {
            STRATUM_EXPECT_EQ(h, baseline_hash);
            STRATUM_EXPECT_TRUE(*sp == baseline_spring);
            STRATUM_EXPECT_TRUE(cape_p == baseline_cape_pose);
        }
    }

    // Extreme dt spike (dt = 50.0s) & Teleport (50m jump) -> zero NaN, zero blow-up!
    {
        ControlRigInstance inst(*comp);
        std::vector<PoseTrs> pose(skel.joint_count());
        skel.fill_rest_pose(pose);
        inst.evaluate(skel, pose, 0.0f, Mat4::identity());
        inst.evaluate(skel, pose, 50.0f, Mat4::identity());
        const auto* sp1 = inst.spring_state(10u);
        STRATUM_EXPECT_TRUE(sp1 != nullptr);
        STRATUM_EXPECT_TRUE(std::isfinite(sp1->tip_pos.x) && std::isfinite(sp1->tip_vel.x));
        STRATUM_EXPECT_TRUE(inst.last_node_result(10u).clamped);

        // Teleport 50 meters -> resets cleanly without stretching!
        const Mat4 tele_wm = Mat4::translate(Vec3(50.0f, 0.0f, 0.0f));
        skel.fill_rest_pose(pose);
        inst.evaluate(skel, pose, 1.0f / 60.0f, tele_wm);
        const auto* sp2 = inst.spring_state(10u);
        STRATUM_EXPECT_TRUE(sp2 != nullptr);
        STRATUM_EXPECT_TRUE(inst.last_node_result(10u).clamped);
        STRATUM_EXPECT_TRUE(length(Vec3(sp2->tip_vel)) < 1e-5f);
        STRATUM_EXPECT_TRUE(length(Vec3(sp2->tip_pos) - Vec3(50.0f, 1.07f, -0.25f)) < 0.8f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(control_rig_det2_save_load_mid_run_bit_exact_parity) {
    const Skeleton skel = build_control_rig_test_skeleton();

    ControlRigGraph g{};
    g.name = "Det2SpringRig";
    {
        ControlRigNode n{};
        n.id = 1u;
        n.kind = ControlRigNodeKind::AimLookAt;
        n.name = "LookAt";
        n.chain_bones = {"Spine", "Chest", "Neck", "Head"};
        n.bone_weights = {0.2f, 0.25f, 0.25f, 0.3f};
        n.target_pos = Float3{2.0f, 1.8f, 3.0f};
        n.target_in_world_space = true;
        n.half_life_sec = 0.10f;
        g.nodes.push_back(n);
    }
    {
        ControlRigNode n{};
        n.id = 2u;
        n.kind = ControlRigNodeKind::SpringSecondary;
        n.name = "CapeSpring";
        n.source_bone = "CapeRoot";
        n.child_bone = "CapeTip";
        n.stiffness = 70.0f;
        n.damping = 5.0f;
        n.gravity = Float3{0.5f, -9.81f, -2.5f};
        n.max_angle_deg = 45.0f;
        n.fixed_dt = 1.0f / 240.0f;
        n.simulate_in_world_space = true;
        g.nodes.push_back(n);
    }
    g.edges = {{1u, 2u}};

    auto make_asset = [&]() -> SkinnedMeshAsset {
        SkinnedMeshAsset a{};
        a.skeleton = skel;
        AnimationClip c{};
        c.name = "Idle";
        c.duration_sec = 1.0f;
        JointTrack t{};
        t.joint_index = static_cast<uint32_t>(skel.find_joint("Pelvis"));
        t.positions.push_back({0.0f, Float3{0.0f, 1.0f, 0.0f}, {}, {}});
        t.positions.push_back({0.5f, Float3{0.25f, 1.03f, 0.15f}, {}, {}});
        t.positions.push_back({1.0f, Float3{0.0f, 1.0f, 0.0f}, {}, {}});
        c.tracks.push_back(std::move(t));
        c.sort_and_finalize();
        a.clips.push_back(std::move(c));
        return a;
    };

    auto setup_session = [&](runtime::SimulationSession& sim, ecs::Entity& out_ent) {
        runtime::SimulationSessionConfig cfg{};
        cfg.enable_animation = true;
        cfg.enable_ai = false;
        cfg.enable_audio = false;
        cfg.enable_scripts = false;
        cfg.enable_particles = false;
        cfg.enable_cloth_hair = false;
        cfg.enable_ui = false;
        cfg.clock.fixed_dt = 1.0f / 60.0f;
        STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim.ensure_animation_system() != nullptr);
        sim.set_active_scene_hash(0xCAFE0013ULL);

        const uint64_t aid = sim.animation()->register_skinned_asset("proc://det2_crig_hero", make_asset());
        out_ent = sim.world().create_entity();
        sim.world().add_component(out_ent, ecs::NameComponent{"Hero"});
        sim.world().add_component(out_ent, ecs::PersistentIdComponent{0x1234ULL, 0x5678ULL});
        sim.world().add_component(out_ent, ecs::TransformComponent{});
        sim.world().add_component(out_ent, ecs::SkinnedMeshComponent{
            .skeleton_asset_id = aid, .active_clip_index = 0u, .playing = true, .looping = true
        });
        sim.entity_map().entities["Hero"] = out_ent;
        sim.entity_map().by_id[scene::EntityId{0x1234ULL, 0x5678ULL}] = out_ent;
        sim.set_has_scene(true);
        (void)sim.animation()->bind_entity(out_ent, aid);
        sim.animation()->set_use_state_machine(out_ent, false);
        STRATUM_EXPECT_TRUE(sim.animation()->bind_control_rig(out_ent, g).has_value());
        ecs::propagate_transforms(sim.world());
    };

    {
    // Session A: uninterrupted 40 ticks
    runtime::SimulationSession sim_a;
    ecs::Entity ent_a{};
    setup_session(sim_a, ent_a);

    // Session B: run 20 ticks -> DET2 binary save -> advance 10 noisy ticks -> DET2 load -> run 20 more ticks!
    runtime::SimulationSession sim_b;
    ecs::Entity ent_b{};
    setup_session(sim_b, ent_b);

    auto step_tick = [&](runtime::SimulationSession& sim, ecs::Entity ent, int tick) {
        if (auto* tf = sim.world().get<ecs::TransformComponent>(ent)) {
            tf->position.x = 0.04f * static_cast<float>(tick);
            tf->dirty = true;
        }
        if (auto* cr = sim.animation()->get_control_rig(ent)) {
            (void)cr->set_node_target("LookAt", Vec3(2.0f + 0.05f * static_cast<float>(tick), 1.8f, 3.0f));
        }
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(1u).has_value());
    };

    for (int t = 0; t < 20; ++t) {
        step_tick(sim_a, ent_a, t);
        step_tick(sim_b, ent_b, t);
    }

    const uint64_t mid_hash_a = sim_a.compute_simulation_state_hash();
    const uint64_t mid_hash_b = sim_b.compute_simulation_state_hash();
    STRATUM_EXPECT_EQ(mid_hash_a, mid_hash_b);

    // Save binary DET2 payload (also test JSON round-trip of SaveGameData!)
    auto save_res = sim_b.capture_save_data();
    STRATUM_EXPECT_TRUE(save_res.has_value());
    auto bin_res = scene::serialize_save_binary(*save_res);
    STRATUM_EXPECT_TRUE(bin_res.has_value());
    auto parsed_bin = scene::deserialize_save_binary(*bin_res);
    STRATUM_EXPECT_TRUE(parsed_bin.has_value());

    auto json_res = scene::serialize_save_json(*save_res);
    STRATUM_EXPECT_TRUE(json_res.has_value());
    auto parsed_json = scene::deserialize_save_json(*json_res);
    STRATUM_EXPECT_TRUE(parsed_json.has_value());

    // Advance B by 10 bogus ticks to dirty spring state completely, then restore DET2 save!
    for (int t = 20; t < 30; ++t) {
        step_tick(sim_b, ent_b, t);
    }
    STRATUM_EXPECT_NE(sim_b.compute_simulation_state_hash(), mid_hash_b);

    STRATUM_EXPECT_TRUE(sim_b.apply_save_data(*parsed_bin).has_value());
    STRATUM_EXPECT_EQ(sim_b.compute_simulation_state_hash(), mid_hash_a);

    // Continue both sessions for ticks 20..39 -> MUST MATCH BIT-EXACTLY!
    for (int t = 20; t < 40; ++t) {
        step_tick(sim_a, ent_a, t);
        step_tick(sim_b, ent_b, t);
    }
    STRATUM_EXPECT_EQ(sim_a.compute_simulation_state_hash(), sim_b.compute_simulation_state_hash());
    STRATUM_EXPECT_EQ(sim_a.animation()->compute_state_hash(&sim_a.world()),
                      sim_b.animation()->compute_state_hash(&sim_b.world()));

    const auto* sp_a = sim_a.animation()->get_control_rig(ent_a)->spring_state("CapeSpring");
    const auto* sp_b = sim_b.animation()->get_control_rig(ent_b)->spring_state("CapeSpring");
    STRATUM_EXPECT_TRUE(sp_a != nullptr && sp_b != nullptr);
    STRATUM_EXPECT_TRUE(sp_a->step_count > 100ULL);
    STRATUM_EXPECT_TRUE(*sp_a == *sp_b);

    sim_a.shutdown();
    sim_b.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 4. Strict .stretarget & .stcrig JSON Round-Trip & Adversarial Negative Tests
// ============================================================================

STRATUM_TEST(retarget_and_control_rig_strict_json_and_negative_cases) {
    const Skeleton guardian = build_guardian_210cm_tpose();
    const Skeleton agile = build_agile_135cm_apose_mixamo();
    const Skeleton cr_skel = build_control_rig_test_skeleton();

    // 1. Valid .stretarget round-trip
    const RetargetProfile rp = auto_build_retarget_profile(guardian, agile, "StrictRoundTrip");
    const std::string rp_text = format_stretarget(rp);
    auto rp_parsed = parse_stretarget(rp_text);
    STRATUM_EXPECT_TRUE(rp_parsed.has_value());
    STRATUM_EXPECT_EQ(compute_retarget_profile_hash(rp), compute_retarget_profile_hash(*rp_parsed));
    STRATUM_EXPECT_TRUE(rp == *rp_parsed);

    // Negative .stretarget tests:
    // - Duplicate key
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"version":1,"name":"Dup","bone_maps":[{"src_bone":"A","dst_bone":"B"}]})").has_value());
    // - Unknown key at root
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"Unk","bogus_field":123,"bone_maps":[{"src_bone":"A","dst_bone":"B"}]})").has_value());
    // - Unknown key inside bone_maps
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"Unk2","bone_maps":[{"src_bone":"A","dst_bone":"B","extra":true}]})").has_value());
    // - Invalid translation mode
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"BadMode","bone_maps":[{"src_bone":"A","dst_bone":"B","translation_mode":"Teleport"}]})").has_value());
    // - Out-of-range weight / NaN / trailing garbage
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"BadW","bone_maps":[{"src_bone":"A","dst_bone":"B","rotation_weight":1.5}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"NaN","stride_scale":NaN,"bone_maps":[{"src_bone":"A","dst_bone":"B"}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stretarget(rp_text + " trailing").has_value());
    // - Duplicate target bone across bone_maps
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"DupDst","bone_maps":[{"src_bone":"A","dst_bone":"X"},{"src_bone":"B","dst_bone":"X"}]})").has_value());
    // - Missing bone when compiling against actual skeleton
    {
        RetargetProfile bad_ref = rp;
        bad_ref.bone_maps.push_back(RetargetBoneMapping{"NonExistentSrc", "NonExistentDst", RetargetTranslationMode::Skeleton, 1.0f});
        STRATUM_EXPECT_FALSE(compile_retarget_profile(bad_ref, guardian, agile).has_value());
    }

    // 2. Valid .stcrig round-trip
    ControlRigGraph crg{};
    crg.name = "StrictCrig";
    {
        ControlRigNode n{};
        n.id = 1u;
        n.kind = ControlRigNodeKind::FabrikIK;
        n.name = "Fab";
        n.chain_bones = {"Spine", "Chest", "Neck", "Head"};
        n.max_swing_angles_deg = {30.0f, 35.0f, 40.0f};
        n.target_pos = Float3{0.2f, 1.7f, 0.3f};
        crg.nodes.push_back(n);
    }
    {
        ControlRigNode n{};
        n.id = 2u;
        n.kind = ControlRigNodeKind::SpringSecondary;
        n.name = "Spring";
        n.source_bone = "CapeRoot";
        n.child_bone = "CapeTip";
        crg.nodes.push_back(n);
    }
    crg.edges = {{1u, 2u}};
    const std::string crg_text = format_stcrig(crg);
    auto crg_parsed = parse_stcrig(crg_text);
    STRATUM_EXPECT_TRUE(crg_parsed.has_value());
    STRATUM_EXPECT_EQ(compute_control_rig_hash(crg), compute_control_rig_hash(*crg_parsed));
    STRATUM_EXPECT_TRUE(crg == *crg_parsed);

    // Negative .stcrig tests:
    // - Explicit DAG 2-cycle rejection (1 -> 2 -> 1)
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "Cycle",
      "nodes": [
        {"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"},
        {"id": 2, "kind": "SpringSecondary", "name": "B", "source_bone": "CapeTip"}
      ],
      "edges": [{"from": 1, "to": 2}, {"from": 2, "to": 1}]
    })").has_value());
    // - Explicit self-loop rejection (1 -> 1)
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "SelfLoop",
      "nodes": [{"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"}],
      "edges": [{"from": 1, "to": 1}]
    })").has_value());
    // - Duplicate JSON key in node
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "DupKey",
      "nodes": [{"id": 1, "id": 2, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"}],
      "edges": []
    })").has_value());
    // - Unknown key in node
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "UnkNodeKey",
      "nodes": [{"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot", "bogus": 42}],
      "edges": []
    })").has_value());
    // - Invalid FABRIK chain (< 2 bones)
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "ShortFabrik",
      "nodes": [{"id": 1, "kind": "FabrikIK", "name": "F", "chain_bones": ["Spine"]}],
      "edges": []
    })").has_value());
    // - Invalid bone name against concrete skeleton
    {
        ControlRigGraph bad_bone = crg;
        bad_bone.nodes[1].source_bone = "MissingBoneXYZ";
        STRATUM_EXPECT_FALSE(compile_control_rig(bad_bone, cr_skel).has_value());
    }
    // - Non-existent edge endpoint
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "BadEdge",
      "nodes": [{"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"}],
      "edges": [{"from": 1, "to": 99}]
    })").has_value());
    // - 3-cycle DAG rejection (1 -> 2 -> 3 -> 1)
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "ThreeCycle",
      "nodes": [
        {"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"},
        {"id": 2, "kind": "SpringSecondary", "name": "B", "source_bone": "CapeTip"},
        {"id": 3, "kind": "SpringSecondary", "name": "C", "source_bone": "Head"}
      ],
      "edges": [{"from": 1, "to": 2}, {"from": 2, "to": 3}, {"from": 3, "to": 1}]
    })").has_value());
    // - Disconnected DAG cycle rejection (1 -> 2 acyclic + 3 -> 4 -> 3 cycle)
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({
      "version": 1, "name": "DisconnCycle",
      "nodes": [
        {"id": 1, "kind": "SpringSecondary", "name": "A", "source_bone": "CapeRoot"},
        {"id": 2, "kind": "SpringSecondary", "name": "B", "source_bone": "CapeTip"},
        {"id": 3, "kind": "SpringSecondary", "name": "C", "source_bone": "Head"},
        {"id": 4, "kind": "SpringSecondary", "name": "D", "source_bone": "Neck"}
      ],
      "edges": [{"from": 1, "to": 2}, {"from": 3, "to": 4}, {"from": 4, "to": 3}]
    })").has_value());
    // - UBSan float-cast-overflow & version uint32 overflow rejection (1e100, 1e20) & negative default_max_swing_deg
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1e20,"name":"OvVer","bone_maps":[{"src_bone":"A","dst_bone":"B"}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stretarget(R"({"version":1,"name":"OvFloat","floor_height":1e100,"bone_maps":[{"src_bone":"A","dst_bone":"B"}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({"version":1e20,"name":"OvVer","nodes":[{"id":1,"kind":"SpringSecondary","name":"A","source_bone":"CapeRoot"}],"edges":[]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({"version":1,"name":"OvFloat","nodes":[{"id":1,"kind":"SpringSecondary","name":"A","source_bone":"CapeRoot","stiffness":1e100}],"edges":[]})").has_value());
    STRATUM_EXPECT_FALSE(parse_stcrig(R"({"version":1,"name":"NegSwing","nodes":[{"id":1,"kind":"FabrikIK","name":"F","chain_bones":["Spine","Head"],"default_max_swing_deg":-5.0}],"edges":[]})").has_value());

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 5. Adversarial Edge-Case Regressions (180-deg Singularities, 0-deg Locks,
//    Zero-Height Pelvis, Pre-Rank-13 DET2 Compat & Corrupt DET2 Rejection)
// ============================================================================

STRATUM_TEST(adversarial_singularities_zero_locks_and_det2_fuzz) {
    const Skeleton skel = build_control_rig_test_skeleton();

    // (a) AimLookAt 180-deg directly behind target + max_yaw_deg > 90 + corrupt AimState recovery
    {
        ControlRigGraph g{};
        g.name = "AimBehind";
        ControlRigNode an{};
        an.id = 1u;
        an.kind = ControlRigNodeKind::AimLookAt;
        an.name = "RearAim";
        an.chain_bones = {"Spine", "Chest", "Neck", "Head"};
        an.bone_weights = {0.2f, 0.25f, 0.25f, 0.3f};
        an.target_pos = Float3{0.0f, 1.75f, -5.0f}; // 180 deg directly behind (+Z forward)
        an.max_yaw_deg = 120.0f;
        an.max_pitch_deg = 45.0f;
        g.nodes.push_back(an);

        auto comp = compile_control_rig(g, skel);
        STRATUM_EXPECT_TRUE(comp.has_value());
        ControlRigInstance inst(*comp);
        std::vector<PoseTrs> pose(skel.joint_count());
        skel.fill_rest_pose(pose);
        inst.evaluate(skel, pose, 1.0f / 60.0f);
        const auto r_rear = inst.last_node_result(1u);
        STRATUM_EXPECT_TRUE(r_rear.valid);
        STRATUM_EXPECT_TRUE(r_rear.clamped);
        STRATUM_EXPECT_NEAR(std::abs(r_rear.metric), 120.0f, 0.5f); // turns cleanly to 120 deg (not 0 or 90!)

        // Target at 110 deg rear-right -> reaches full 110 deg without 90 deg cap!
        skel.fill_rest_pose(pose);
        const float a110 = radians(110.0f);
        STRATUM_EXPECT_TRUE(inst.set_node_target(1u, Vec3(std::sin(a110) * 4.0f, 1.75f, std::cos(a110) * 4.0f)));
        inst.evaluate(skel, pose, 1.0f / 60.0f);
        STRATUM_EXPECT_NEAR(inst.last_node_result(1u).metric, 110.0f, 1.0f);

        // Non-finite aim state recovery
        ControlRigRuntimeState bad_st = inst.capture_state();
        bad_st.aims[0].current_yaw_rad = std::numeric_limits<float>::quiet_NaN();
        inst.restore_state(bad_st);
        skel.fill_rest_pose(pose);
        inst.evaluate(skel, pose, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(std::isfinite(inst.last_node_result(1u).metric));
    }

    // (b) FabrikIK: 0-deg swing lock locks strictly to ref_dir + 180-deg collinear target/pole + 2-joint chain
    {
        const Skeleton chain = build_five_bone_chain_skeleton();
        ControlRigGraph g{};
        g.name = "FabrikZeroAndCollinear";
        {
            ControlRigNode fn{};
            fn.id = 1u;
            fn.kind = ControlRigNodeKind::FabrikIK;
            fn.name = "ZeroLock";
            fn.chain_bones = {"Seg0", "Seg1", "Seg2", "Seg3"};
            fn.max_swing_angles_deg = {0.0f, 0.0f, 0.0f};
            fn.target_pos = Float3{1.0f, 0.2f, 0.0f};
            g.nodes.push_back(fn);
        }
        {
            ControlRigNode fn{};
            fn.id = 2u;
            fn.kind = ControlRigNodeKind::FabrikIK;
            fn.name = "TwoJointCollinear";
            fn.chain_bones = {"Seg4", "Seg5"};
            fn.target_pos = Float3{0.0f, 1.2f, 0.0f}; // 180-deg directly back along chain!
            fn.pole_vector = Float3{0.0f, 2.0f, 0.0f};
            fn.use_pole_vector = true;
            g.nodes.push_back(fn);
        }
        auto comp = compile_control_rig(g, chain);
        STRATUM_EXPECT_TRUE(comp.has_value());
        ControlRigInstance inst(*comp);
        std::vector<PoseTrs> pose(chain.joint_count());
        chain.fill_rest_pose(pose);
        inst.evaluate(chain, pose, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(inst.last_node_result(1u).valid);
        STRATUM_EXPECT_TRUE(inst.last_node_result(1u).clamped);
        // Seg0->Seg1->Seg2->Seg3 stayed locked along +Y!
        const Vec3 dir01 = normalize(joint_pos_global(chain, pose, 1) - joint_pos_global(chain, pose, 0));
        STRATUM_EXPECT_TRUE(dot(dir01, Vec3(0.0f, 1.0f, 0.0f)) > 0.9999f);
        STRATUM_EXPECT_TRUE(inst.last_node_result(2u).valid);
        for (const PoseTrs& p : pose) {
            STRATUM_EXPECT_TRUE(std::isfinite(p.rotation.x) && std::isfinite(p.rotation.w));
        }
    }

    // (c) SpringSecondary: stiffness=0, damping=0, max_angle_deg=0 (locks to rest!), negative & NaN dt
    {
        ControlRigGraph g{};
        g.name = "SpringEdgeParams";
        ControlRigNode sn{};
        sn.id = 1u;
        sn.kind = ControlRigNodeKind::SpringSecondary;
        sn.name = "LockedSpring";
        sn.source_bone = "CapeRoot";
        sn.child_bone = "CapeTip";
        sn.stiffness = 0.0f;
        sn.damping = 0.0f;
        sn.gravity = Float3{5.0f, -9.81f, 0.0f};
        sn.max_angle_deg = 0.0f; // must be valid and lock cleanly to rest!
        sn.fixed_dt = 1.0f / 240.0f;
        g.nodes.push_back(sn);

        auto comp = compile_control_rig(g, skel);
        STRATUM_EXPECT_TRUE(comp.has_value());
        ControlRigInstance inst(*comp);
        std::vector<PoseTrs> pose(skel.joint_count());
        skel.fill_rest_pose(pose);
        inst.evaluate(skel, pose, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(inst.last_node_result(1u).valid);
        STRATUM_EXPECT_TRUE(inst.last_node_result(1u).metric < 0.01f); // locked at 0 deg!

        // Negative dt and NaN dt must not advance or corrupt state
        const uint64_t steps_before = inst.spring_state(1u)->step_count;
        inst.evaluate(skel, pose, -0.5f);
        inst.evaluate(skel, pose, std::numeric_limits<float>::quiet_NaN());
        STRATUM_EXPECT_EQ(inst.spring_state(1u)->step_count, steps_before);
        STRATUM_EXPECT_TRUE(std::isfinite(inst.spring_state(1u)->tip_pos.x));
    }

    // (d) Retargeter: zero-height pelvis (height_scale == 1.0, NO 1000x blowup!),
    //     180-deg flipped bind axes, non-zero parent bind rotations, NaN clip keyframes, huge duration
    {
        Skeleton s_zero{};
        s_zero.name = "ZeroPelvisSrc";
        {
            Joint j0{}; j0.name = "Pelvis"; j0.parent_index = -1; j0.rest_pos = Float3{0.0f, 0.0f, 0.0f};
            j0.rest_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(35.0f));
            Joint j1{}; j1.name = "ArmR"; j1.parent_index = 0; j1.rest_pos = Float3{0.3f, 0.0f, 0.0f};
            Joint j2{}; j2.name = "HandR"; j2.parent_index = 1; j2.rest_pos = Float3{0.4f, 0.0f, 0.0f};
            s_zero.joints = {j0, j1, j2};
            finalize_skeleton_ibms(s_zero);
        }
        Skeleton d_tall{};
        d_tall.name = "FlippedDst";
        {
            Joint j0{}; j0.name = "Pelvis"; j0.parent_index = -1; j0.rest_pos = Float3{0.0f, 1.0f, 0.0f};
            j0.rest_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(-20.0f));
            // 180-deg flipped bind direction along -X!
            Joint j1{}; j1.name = "ArmR"; j1.parent_index = 0; j1.rest_pos = Float3{0.3f, 0.0f, 0.0f};
            j1.rest_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), std::numbers::pi_v<float>);
            Joint j2{}; j2.name = "HandR"; j2.parent_index = 1; j2.rest_pos = Float3{0.4f, 0.0f, 0.0f};
            d_tall.joints = {j0, j1, j2};
            finalize_skeleton_ibms(d_tall);
        }

        RetargetProfile rp{};
        rp.name = "ZeroAndFlipped";
        rp.src_pelvis_bone = "Pelvis";
        rp.dst_pelvis_bone = "Pelvis";
        rp.bone_maps.push_back({"Pelvis", "Pelvis", RetargetTranslationMode::GloballyScaled, 1.0f});
        RetargetChainMap ch{};
        ch.name = "Arm";
        ch.src_bones = {"ArmR", "HandR"};
        ch.dst_bones = {"ArmR", "HandR"};
        rp.chains.push_back(ch);

        auto comp = compile_retarget_profile(rp, s_zero, d_tall);
        STRATUM_EXPECT_TRUE(comp.has_value());
        STRATUM_EXPECT_NEAR(comp->height_scale, 1.0f, 1e-5f); // NO 1000x blowup!

        // NaN keyframes & huge duration clip -> finite output, zero UB overflow!
        AnimationClip bad_clip{};
        bad_clip.name = "NanAndHugeDur";
        bad_clip.duration_sec = 1e9f;
        JointTrack tr{};
        tr.joint_index = 0u;
        tr.positions.push_back({0.0f, Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f}, {}, {}});
        tr.rotations.push_back({0.0f, Quat{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f}, {}, {}});
        bad_clip.tracks.push_back(tr);
        auto baked = retarget_clip(*comp, s_zero, bad_clip, d_tall, 30.0f);
        STRATUM_EXPECT_TRUE(baked.has_value());
        for (const JointTrack& ot : baked->tracks) {
            for (const KeyframeQuat& kq : ot.rotations) {
                STRATUM_EXPECT_TRUE(std::isfinite(kq.value.x) && std::isfinite(kq.value.w));
            }
        }
    }

    // (e) Pre-Rank-13 DET2 backward compatibility (save without bit 10) + Corrupt DET2 rejection!
    {
        scene::SaveGameData base_save{};
        base_save.meta.fixed_tick = 10ULL;
        base_save.meta.rng_seed = 42ULL;
        scene::SaveEntitySnapshot ent{};
        ent.id = scene::EntityId{1ULL, 2ULL};
        ent.name = "Hero";
        scene::SaveSkinnedState sk{};
        sk.skeleton_asset_id = 1ULL;
        scene::SaveAdvancedAnimState adv{};
        // Legacy pre-Rank-13: inertializer present, NO control_rig (bit 10 == 0)!
        scene::SaveInertializerState in{};
        in.enabled = true;
        in.half_life_sec = 0.12f;
        in.duration_sec = 0.30f;
        adv.inertializer = in;
        sk.advanced_anim = adv;
        ent.skinned_mesh = sk;
        base_save.entities.push_back(ent);

        // Pre-Rank-13 binary & JSON round-trip succeeds cleanly with control_rig == nullopt
        auto bin_old = scene::serialize_save_binary(base_save);
        STRATUM_EXPECT_TRUE(bin_old.has_value());
        auto dec_old = scene::deserialize_save_binary(*bin_old);
        STRATUM_EXPECT_TRUE(dec_old.has_value());
        STRATUM_EXPECT_TRUE(dec_old->entities[0].skinned_mesh->advanced_anim.has_value());
        STRATUM_EXPECT_FALSE(dec_old->entities[0].skinned_mesh->advanced_anim->control_rig.has_value());

        // Now attach valid ControlRig state -> binary round-trip succeeds
        scene::SaveControlRigState cr{};
        cr.graph_hash = 0xABCDULL;
        cr.enabled = true;
        cr.springs.push_back(scene::SaveControlRigSpringState{
            1u, true, Float3{0.0f, 1.0f, 0.0f}, Float3{0.0f, 0.0f, 0.0f}, Float3{0.0f, 1.4f, 0.0f}, 1000ULL, 10ULL
        });
        cr.aims.push_back(scene::SaveControlRigAimState{2u, true, 0.25f, -0.1f});
        scene::SaveControlRigOverride cr_ov{};
        cr_ov.node_id = 1u;
        cr_ov.has_target_pos = true;
        cr_ov.target_pos = Float3{1.0f, 2.0f, 3.0f};
        cr_ov.has_weight = true;
        cr_ov.weight = 0.8f;
        cr.overrides.push_back(cr_ov);
        base_save.entities[0].skinned_mesh->advanced_anim->control_rig = cr;

        auto bin_cr = scene::serialize_save_binary(base_save);
        STRATUM_EXPECT_TRUE(bin_cr.has_value());
        auto dec_cr = scene::deserialize_save_binary(*bin_cr);
        STRATUM_EXPECT_TRUE(dec_cr.has_value());
        STRATUM_EXPECT_TRUE(dec_cr->entities[0].skinned_mesh->advanced_anim->control_rig == cr);

        // Corrupt DET2 cases:
        // 1. Huge accum_ticks == UINT64_MAX rejected by validate_adv_anim_state!
        {
            scene::SaveGameData bad = base_save;
            bad.entities[0].skinned_mesh->advanced_anim->control_rig->springs[0].accum_ticks = UINT64_MAX;
            STRATUM_EXPECT_FALSE(scene::serialize_save_binary(bad).has_value());
            auto jbad = scene::serialize_save_json(bad);
            if (jbad.has_value()) {
                STRATUM_EXPECT_FALSE(scene::deserialize_save_json(*jbad).has_value());
            }
        }
        // 2. NaN tip_pos rejected!
        {
            scene::SaveGameData bad = base_save;
            bad.entities[0].skinned_mesh->advanced_anim->control_rig->springs[0].tip_pos.x =
                std::numeric_limits<float>::quiet_NaN();
            STRATUM_EXPECT_FALSE(scene::serialize_save_binary(bad).has_value());
        }
        // 3. Truncated binary DET2 ControlRig payload rejected without crash!
        {
            std::vector<uint8_t> trunc(bin_cr->begin(), bin_cr->end() - 12);
            STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(trunc).has_value());
        }
        // 4. Corrupt binary flags / count > 256 / bad omask (patch inside DET2 payload + recompute CRC check or expect CRC/parse fail)
        {
            std::vector<uint8_t> fuzz = *bin_cr;
            // Flip bytes near the end (inside ControlRig block) -> rejected cleanly
            fuzz[fuzz.size() - 5u] ^= 0xFFu;
            STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(fuzz).has_value());
        }
        // 5. JSON ControlRig with > 256 springs rejected without OOM!
        {
            scene::SaveGameData bad = base_save;
            bad.entities[0].skinned_mesh->advanced_anim->control_rig->springs.resize(260u);
            STRATUM_EXPECT_FALSE(scene::serialize_save_binary(bad).has_value());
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
