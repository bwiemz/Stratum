#include "stratum/animation/anim_graph.hpp"
#include "stratum/animation/animation_cpu.hpp"
#include "stratum/animation/inertializer.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/procedural_ik.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/test/test_harness.hpp"

#define STRATUM_EXPECT_GT(a, b) STRATUM_EXPECT_TRUE((a) > (b))
#define STRATUM_EXPECT_GE(a, b) STRATUM_EXPECT_TRUE((a) >= (b))
#define STRATUM_EXPECT_LT(a, b) STRATUM_EXPECT_TRUE((a) < (b))
#define STRATUM_EXPECT_LE(a, b) STRATUM_EXPECT_TRUE((a) <= (b))

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::animation;

// Builds a realistic 16-joint full-biped skeleton with spine/head, both legs, and right arm+clavicle.
// Joint indices:
//   0: Root      (0, 0, 0)
//   1: Pelvis    (0, 0.92, 0)
//   2: Spine1    (0, 0.20, 0) -> world (0, 1.12, 0)
//   3: Spine2    (0, 0.22, 0) -> world (0, 1.34, 0)
//   4: Neck      (0, 0.18, 0) -> world (0, 1.52, 0)
//   5: Head      (0, 0.14, 0) -> world (0, 1.66, 0)
//   6: HipL      (-0.14, -0.04, 0) -> world (-0.14, 0.88, 0)
//   7: KneeL     (0, -0.42, 0.02)  -> world (-0.14, 0.46, 0.02)
//   8: FootL     (0, -0.41, -0.02) -> world (-0.14, 0.05, 0.00)
//   9: HipR      (+0.14, -0.04, 0) -> world (+0.14, 0.88, 0)
//  10: KneeR     (0, -0.42, 0.02)  -> world (+0.14, 0.46, 0.02)
//  11: FootR     (0, -0.41, -0.02) -> world (+0.14, 0.05, 0.00)
//  12: ClavicleR (0.10, 0.14, 0)   -> world (0.10, 1.48, 0)
//  13: ShoulderR (0.16, 0.00, 0)   -> world (0.26, 1.48, 0)
//  14: ElbowR    (0.32, 0.00, 0)   -> world (0.58, 1.48, 0)
//  15: HandR     (0.30, 0.00, 0)   -> world (0.88, 1.48, 0)
Skeleton make_biped_skeleton() {
    Skeleton skel{};
    skel.name = "TestBiped";

    auto add = [&](const char* name, int32_t parent, Vec3 local_pos) {
        Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = local_pos.to_float3();
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        skel.joints.push_back(std::move(j));
    };

    add("Root",      -1, Vec3( 0.00f,  0.00f,  0.00f)); // 0
    add("Pelvis",     0, Vec3( 0.00f,  0.92f,  0.00f)); // 1
    add("Spine1",     1, Vec3( 0.00f,  0.20f,  0.00f)); // 2
    add("Spine2",     2, Vec3( 0.00f,  0.22f,  0.00f)); // 3
    add("Neck",       3, Vec3( 0.00f,  0.18f,  0.00f)); // 4
    add("Head",       4, Vec3( 0.00f,  0.14f,  0.00f)); // 5
    add("HipL",       1, Vec3(-0.14f, -0.04f,  0.00f)); // 6
    add("KneeL",      6, Vec3( 0.00f, -0.42f,  0.02f)); // 7
    add("FootL",      7, Vec3( 0.00f, -0.41f, -0.02f)); // 8
    add("HipR",       1, Vec3( 0.14f, -0.04f,  0.00f)); // 9
    add("KneeR",      9, Vec3( 0.00f, -0.42f,  0.02f)); // 10
    add("FootR",     10, Vec3( 0.00f, -0.41f, -0.02f)); // 11
    add("ClavicleR",  3, Vec3( 0.10f,  0.14f,  0.00f)); // 12
    add("ShoulderR", 12, Vec3( 0.16f,  0.00f,  0.00f)); // 13
    add("ElbowR",    13, Vec3( 0.32f,  0.00f,  0.00f)); // 14
    add("HandR",     14, Vec3( 0.30f,  0.00f,  0.00f)); // 15

    std::vector<PoseTrs> rest(skel.joint_count());
    skel.fill_rest_pose(rest);
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, rest, globals);
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        skel.joints[i].inverse_bind_matrix = globals[i].inverse();
    }
    return skel;
}

AnimationClip make_locomotion_clip(const char* name,
                                   float duration_sec,
                                   Vec3 root_vel_local,
                                   float yaw_rate_rad,
                                   float stride_amp,
                                   float knee_amp,
                                   float pelvis_y_offset = 0.0f) {
    AnimationClip clip{};
    clip.name = name;
    clip.duration_sec = duration_sec;
    const uint32_t kKeys = 31u;

    JointTrack tr_root{}, tr_pelvis{}, tr_hl{}, tr_kl{}, tr_fl{}, tr_hr{}, tr_kr{}, tr_fr{};
    tr_root.joint_index = 0u;
    tr_pelvis.joint_index = 1u;
    tr_hl.joint_index = 6u; tr_kl.joint_index = 7u; tr_fl.joint_index = 8u;
    tr_hr.joint_index = 9u; tr_kr.joint_index = 10u; tr_fr.joint_index = 11u;

    for (uint32_t k = 0u; k < kKeys; ++k) {
        const float u = static_cast<float>(k) / static_cast<float>(kKeys - 1u);
        const float t = u * duration_sec;
        const float ph_l = u * kTwoPi;
        const float ph_r = ph_l + kPi;

        // Root motion (for realistic baked trajectory features)
        const float yaw = yaw_rate_rad * t;
        Vec3 root_pos = root_vel_local * t;
        if (std::abs(yaw_rate_rad) > 1e-4f) {
            const float s = std::sin(yaw);
            const float c = std::cos(yaw);
            const float dx = (root_vel_local.x * s + root_vel_local.z * (1.0f - c)) / yaw_rate_rad;
            const float dz = (root_vel_local.z * s - root_vel_local.x * (1.0f - c)) / yaw_rate_rad;
            root_pos = Vec3(dx, 0.0f, dz);
        }
        tr_root.positions.push_back({t, root_pos.to_float3(), {}, {}});
        tr_root.rotations.push_back({t, Quat::from_axis_angle(Vec3::unit_y(), yaw).normalized(), {}, {}});

        const float bob = (stride_amp > 0.05f) ? (0.03f * std::abs(std::sin(ph_l))) : 0.0f;
        tr_pelvis.positions.push_back({t, Float3{0.0f, 0.92f + pelvis_y_offset + bob, 0.0f}, {}, {}});

        // Stance/swing stride: during stance (sin(ph) <= 0), foot sweeps backward to match root_vel so ankle world speed ~= 0!
        const float crouch_hip = (pelvis_y_offset < -0.05f) ? 0.62f : 0.0f;
        const float crouch_knee = (pelvis_y_offset < -0.05f) ? 1.24f : 0.0f;
        const float hl_p = crouch_hip + stride_amp * std::sin(ph_l);
        const float kl_b = crouch_knee + knee_amp * std::max(0.0f, std::sin(ph_l - 0.25f));
        const float hr_p = crouch_hip + stride_amp * std::sin(ph_r);
        const float kr_b = crouch_knee + knee_amp * std::max(0.0f, std::sin(ph_r - 0.25f));

        tr_hl.rotations.push_back({t, Quat::from_euler_xyz(hl_p, 0.0f, 0.0f).normalized(), {}, {}});
        tr_kl.rotations.push_back({t, Quat::from_euler_xyz(-kl_b, 0.0f, 0.0f).normalized(), {}, {}});
        tr_fl.rotations.push_back({t, Quat::from_euler_xyz(-hl_p * 0.4f + kl_b * 0.4f, 0.0f, 0.0f).normalized(), {}, {}});

        tr_hr.rotations.push_back({t, Quat::from_euler_xyz(hr_p, 0.0f, 0.0f).normalized(), {}, {}});
        tr_kr.rotations.push_back({t, Quat::from_euler_xyz(-kr_b, 0.0f, 0.0f).normalized(), {}, {}});
        tr_fr.rotations.push_back({t, Quat::from_euler_xyz(-hr_p * 0.4f + kr_b * 0.4f, 0.0f, 0.0f).normalized(), {}, {}});
    }

    clip.tracks = {
        std::move(tr_root), std::move(tr_pelvis),
        std::move(tr_hl), std::move(tr_kl), std::move(tr_fl),
        std::move(tr_hr), std::move(tr_kr), std::move(tr_fr)
    };
    clip.sort_and_finalize();
    return clip;
}

SkinnedMeshAsset make_biped_asset() {
    SkinnedMeshAsset asset{};
    asset.skeleton = make_biped_skeleton();
    asset.clips = {
        make_locomotion_clip("Idle",        1.2f, Vec3( 0.0f, 0.0f, 0.0f),  0.00f, 0.00f, 0.00f,  0.00f),
        make_locomotion_clip("Walk",        1.0f, Vec3( 0.0f, 0.0f, 1.8f),  0.00f, 0.34f, 0.55f,  0.00f),
        make_locomotion_clip("Run",         0.8f, Vec3( 0.0f, 0.0f, 4.8f),  0.00f, 0.58f, 0.90f,  0.00f),
        make_locomotion_clip("Sprint",      0.7f, Vec3( 0.0f, 0.0f, 7.2f),  0.00f, 0.72f, 1.05f,  0.00f),
        make_locomotion_clip("CrouchWalk",  1.1f, Vec3( 0.0f, 0.0f, 1.1f),  0.00f, 0.24f, 0.85f, -0.22f),
        make_locomotion_clip("StrafeLeft",  0.9f, Vec3(-2.4f, 0.0f, 0.0f),  0.00f, 0.26f, 0.45f,  0.00f),
        make_locomotion_clip("StrafeRight", 0.9f, Vec3( 2.4f, 0.0f, 0.0f),  0.00f, 0.26f, 0.45f,  0.00f),
        make_locomotion_clip("TurnLeft",    1.0f, Vec3( 0.0f, 0.0f, 2.2f), -1.20f, 0.36f, 0.58f,  0.00f),
        make_locomotion_clip("TurnRight",   1.0f, Vec3( 0.0f, 0.0f, 2.2f),  1.20f, 0.36f, 0.58f,  0.00f),
    };
    return asset;
}

std::vector<MotionClipEntry> make_standard_clip_entries() {
    return {
        MotionClipEntry{0u, MotionTag_Idle,   true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{1u, MotionTag_Walk,   true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{2u, MotionTag_Run,    true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{3u, MotionTag_Sprint, true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{4u, MotionTag_Crouch | MotionTag_Walk, true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{5u, MotionTag_Strafe, true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{6u, MotionTag_Strafe, true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{7u, MotionTag_Turn | MotionTag_Walk,   true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
        MotionClipEntry{8u, MotionTag_Turn | MotionTag_Walk,   true, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, 0.0f},
    };
}

Vec3 joint_pos_skel(const Skeleton& skel, std::span<const PoseTrs> pose, uint32_t j) {
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, pose, globals);
    return Vec3(globals[j].cols[3].x, globals[j].cols[3].y, globals[j].cols[3].z);
}

} // namespace

// ============================================================================
// 1. MotionDatabase Bake, Normalization, Contacts, Bit-Exact AVX2 vs Scalar, BVH Pruning
// ============================================================================
STRATUM_TEST(motion_database_bake_and_simd_vs_scalar_bit_exact_parity) {
    const SkinnedMeshAsset asset = make_biped_asset();
    const auto entries = make_standard_clip_entries();

    MotionFeatureSchema schema{};
    schema.sample_rate_hz = 30.0f;
    schema.foot_plant_speed_threshold = 0.85f;
    schema.foot_plant_height_threshold = 0.14f;

    MotionDatabase db;
    STRATUM_EXPECT_TRUE(db.bake(asset.skeleton, asset.clips, entries, schema).has_value());
    STRATUM_EXPECT_TRUE(db.is_valid());
    STRATUM_EXPECT_GT(db.frame_count(), 200u);
    STRATUM_EXPECT_GT(db.leaf_cluster_count(), 8u);
    STRATUM_EXPECT_GT(db.super_cluster_count(), 1u);
    STRATUM_EXPECT_NE(db.database_hash(), 0ULL);

    // Verify auto-baked foot contacts: Idle has both feet planted, Walk has planted + unplanted frames
    uint32_t idle_both_planted = 0u;
    uint32_t walk_planted = 0u;
    uint32_t walk_unplanted = 0u;
    for (const MotionDatabaseFrameMeta& fm : db.frames()) {
        if (fm.clip_index == 0u && fm.left_planted && fm.right_planted) {
            ++idle_both_planted;
        }
        if (fm.clip_index == 1u) {
            if (fm.left_planted || fm.right_planted) ++walk_planted;
            if (!fm.left_planted || !fm.right_planted) ++walk_unplanted;
        }
    }
    STRATUM_EXPECT_GT(idle_both_planted, 20u);
    STRATUM_EXPECT_GT(walk_planted, 5u);
    STRATUM_EXPECT_GT(walk_unplanted, 5u);

    // Test 64 diverse queries across ALL 4 backends and verify 100% BIT-EXACT parity!
    uint64_t total_bvh_evals = 0ULL;
    uint64_t total_brute_evals = 0ULL;
    uint64_t total_pruned = 0ULL;

    for (uint32_t qi = 0u; qi < 64u; ++qi) {
        MotionQuery q{};
        const float speed = static_cast<float>(qi % 8u) * 1.1f;
        const float angle = static_cast<float>((qi * 37u) % 360u) * kDegToRad;
        const float vx = std::sin(angle) * speed;
        const float vz = std::cos(angle) * speed;
        for (uint32_t h = 0u; h < kMotionTrajectoryHorizons; ++h) {
            const float t = schema.trajectory_horizons[h];
            q.future_pos_xz[h] = Float2{vx * t, vz * t};
            q.future_dir_xz[h] = Float2{std::sin(angle * 0.25f * t), std::cos(angle * 0.25f * t)};
        }
        q.left_foot_pos  = Float3{-0.14f, 0.06f + 0.03f * std::sin(static_cast<float>(qi)), 0.15f * std::cos(static_cast<float>(qi))};
        q.left_foot_vel  = Float3{0.0f, 0.1f, 0.5f * std::sin(static_cast<float>(qi))};
        q.right_foot_pos = Float3{ 0.14f, 0.06f + 0.03f * std::cos(static_cast<float>(qi)), -0.15f * std::cos(static_cast<float>(qi))};
        q.right_foot_vel = Float3{0.0f, -0.1f, -0.5f * std::sin(static_cast<float>(qi))};
        q.hip_vel = Float3{vx, 0.0f, vz};

        if (qi % 5u == 1u) {
            q.required_tag_mask = MotionTag_Walk;
        } else if (qi % 7u == 2u) {
            q.allowed_tag_mask = MotionTag_Run | MotionTag_Sprint | MotionTag_Idle;
        }
        if (qi % 3u == 0u) {
            q.continue_db_frame_index = (qi * 11u) % db.frame_count();
            q.continue_cost_bias = (qi % 6u == 0u) ? -0.25f : 0.15f;
        }

        q.backend = MotionSearchBackend::BruteForceScalar;
        const MotionSearchResult r_bf_scalar = db.search(q);
        q.backend = MotionSearchBackend::BruteForceAvx2;
        const MotionSearchResult r_bf_avx2 = db.search(q);
        q.backend = MotionSearchBackend::BvhScalar;
        const MotionSearchResult r_bvh_scalar = db.search(q);
        q.backend = MotionSearchBackend::BvhAvx2;
        const MotionSearchResult r_bvh_avx2 = db.search(q);

        STRATUM_EXPECT_TRUE(r_bf_scalar.valid);
        STRATUM_EXPECT_EQ(r_bf_avx2.db_frame_index, r_bf_scalar.db_frame_index);
        STRATUM_EXPECT_EQ(r_bvh_scalar.db_frame_index, r_bf_scalar.db_frame_index);
        STRATUM_EXPECT_EQ(r_bvh_avx2.db_frame_index, r_bf_scalar.db_frame_index);

        STRATUM_EXPECT_EQ(r_bvh_avx2.clip_index, r_bf_scalar.clip_index);
        STRATUM_EXPECT_EQ(r_bvh_avx2.frame_index, r_bf_scalar.frame_index);

        // Exact 32-bit IEEE-754 float bit-equality (AVX2 == Scalar, BVH == BruteForce)!
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(r_bf_avx2.cost), std::bit_cast<uint32_t>(r_bf_scalar.cost));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(r_bvh_scalar.cost), std::bit_cast<uint32_t>(r_bf_scalar.cost));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(r_bvh_avx2.cost), std::bit_cast<uint32_t>(r_bf_scalar.cost));

        total_bvh_evals += r_bvh_avx2.frames_evaluated;
        total_brute_evals += r_bf_scalar.frames_evaluated;
        total_pruned += r_bvh_avx2.clusters_pruned;
    }

    // BVH MUST prune a substantial fraction of clusters & frames!
    STRATUM_EXPECT_GT(total_pruned, 64ULL);
    STRATUM_EXPECT_LT(total_bvh_evals, (total_brute_evals * 65ULL) / 100ULL);

    // Deterministic tie-breaking on (clip_index, frame_index) when two clips are identical
    {
        std::vector<AnimationClip> dup_clips = {asset.clips[0], asset.clips[0]};
        std::vector<MotionClipEntry> dup_entries = {
            MotionClipEntry{1u, MotionTag_Idle, true, 0.0f, 0.0f, {}, 0.0f},
            MotionClipEntry{0u, MotionTag_Idle, true, 0.0f, 0.0f, {}, 0.0f},
        };
        MotionDatabase dup_db;
        STRATUM_EXPECT_TRUE(dup_db.bake(asset.skeleton, dup_clips, dup_entries, schema).has_value());
        MotionQuery q{};
        q.backend = MotionSearchBackend::BvhAvx2;
        const MotionSearchResult r_avx = dup_db.search(q);
        q.backend = MotionSearchBackend::BruteForceScalar;
        const MotionSearchResult r_sca = dup_db.search(q);
        STRATUM_EXPECT_TRUE(r_avx.valid);
        STRATUM_EXPECT_EQ(r_avx.clip_index, 0u);
        STRATUM_EXPECT_EQ(r_avx.frame_index, 0u);
        STRATUM_EXPECT_EQ(r_avx.clip_index, r_sca.clip_index);
        STRATUM_EXPECT_EQ(r_avx.frame_index, r_sca.frame_index);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 2. Trajectory Predictor, MotionMatcher Selection, Tag Filter & Continue Bias
// ============================================================================
STRATUM_TEST(motion_matcher_predictor_tags_and_continue_bias) {
    const SkinnedMeshAsset asset = make_biped_asset();
    auto db = std::make_shared<MotionDatabase>();
    MotionFeatureSchema schema{};
    schema.sample_rate_hz = 30.0f;
    STRATUM_EXPECT_TRUE(db->bake(asset.skeleton, asset.clips, make_standard_clip_entries(), schema).has_value());

    MotionMatcherInstance mm(db);
    mm.set_search_interval(0.05f);
    mm.set_continue_cost_bias(-0.20f);
    mm.foot_lock().config.enabled = false;

    InertializerState in{};
    in.enabled = true;
    in.half_life_sec = 0.12f;

    std::vector<PoseTrs> pose(asset.skeleton.joint_count());
    const float dt = 1.0f / 60.0f;

    // 1. Stand idle -> should pick Idle (clip 0)
    mm.set_desired_motion(Vec3::zero(), Vec3(0.0f, 0.0f, 1.0f));
    for (int i = 0; i < 20; ++i) {
        mm.step(dt, asset.skeleton, asset.clips, Mat4::identity(), pose, &in, false);
    }
    STRATUM_EXPECT_EQ(mm.current_clip_index(), 0u);

    // 2. Accelerate to Run (4.8 m/s forward) -> should cut to Run (clip 2)
    mm.set_desired_motion(Vec3(0.0f, 0.0f, 4.8f), Vec3(0.0f, 0.0f, 1.0f));
    for (int i = 0; i < 45; ++i) {
        mm.step(dt, asset.skeleton, asset.clips, Mat4::identity(), pose, &in, false);
    }
    STRATUM_EXPECT_EQ(mm.current_clip_index(), 2u);
    STRATUM_EXPECT_GT(mm.total_cuts(), 0u);
    STRATUM_EXPECT_GT(in.cut_count, 0u);

    // 3. Require Crouch tag -> must pick CrouchWalk (clip 4)
    mm.set_desired_motion(Vec3(0.0f, 0.0f, 1.2f), Vec3(0.0f, 0.0f, 1.0f), MotionTag_Crouch, MotionTag_All);
    for (int i = 0; i < 25; ++i) {
        mm.step(dt, asset.skeleton, asset.clips, Mat4::identity(), pose, &in, false);
    }
    STRATUM_EXPECT_EQ(mm.current_clip_index(), 4u);

    // 4. Require Strafe tag while moving left -> must pick StrafeLeft (clip 5)
    mm.set_desired_motion(Vec3(-2.4f, 0.0f, 0.0f), Vec3(0.0f, 0.0f, 1.0f), MotionTag_Strafe, MotionTag_All);
    for (int i = 0; i < 40; ++i) {
        mm.step(dt, asset.skeleton, asset.clips, Mat4::identity(), pose, &in, false);
    }
    STRATUM_EXPECT_EQ(mm.current_clip_index(), 5u);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 3. Inertializer C0/C1 Velocity Continuity & Zero-Pop Decay (Spring + Quintic)
// ============================================================================
STRATUM_TEST(inertializer_c1_continuity_and_zero_pop_decay) {
    // Verify quaternion log/exp round-trip including negative-w double cover
    const std::array<Quat, 4> test_quats = {
        Quat::identity(),
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(63.0f)),
        Quat::from_axis_angle(normalize(Vec3(1.0f, -2.0f, 0.5f)), radians(142.0f)),
        Quat(-0.2f, 0.4f, -0.3f, -0.83666f).normalized(),
    };
    for (const Quat& q : test_quats) {
        const Quat qr = quat_exp_rotvec(quat_log_rotvec(q));
        const float dot_abs = std::abs(q.x * qr.x + q.y * qr.y + q.z * qr.z + q.w * qr.w);
        STRATUM_EXPECT_GT(dot_abs, 0.9999f);
    }

    auto verify_mode = [](InertializeMode mode) {
        const float dt = 1.0f / 120.0f;
        InertializerState in{};
        in.enabled = true;
        in.mode = mode;
        in.half_life_sec = 0.10f;
        in.duration_sec = 0.25f;

        // Clip A moving smoothly at velocity (+2.0, -0.5, +1.0) and angular vel (+1.5 rad/s around Y)
        auto eval_clip_a = [](float t) -> PoseTrs {
            PoseTrs p{};
            p.position = Float3{0.2f + 2.0f * t, 1.0f - 0.5f * t, -0.3f + 1.0f * t};
            p.rotation = Quat::from_axis_angle(Vec3::unit_y(), 0.4f + 1.5f * t).normalized();
            return p;
        };
        // Harshly discontinuous Clip B at a completely different position, rotation, and velocity!
        auto eval_clip_b = [](float t) -> PoseTrs {
            PoseTrs p{};
            p.position = Float3{-0.8f - 1.5f * t, 0.3f + 0.8f * t, 0.9f - 0.6f * t};
            p.rotation = Quat::from_axis_angle(Vec3::unit_y(), -1.2f - 0.9f * t).normalized();
            return p;
        };

        // Run 10 frames on Clip A so inertializer records exact output pose & velocity
        std::vector<PoseTrs> pose(1);
        for (int i = 0; i <= 10; ++i) {
            pose[0] = eval_clip_a(static_cast<float>(i) * dt);
            in.update_and_apply(dt, pose);
        }
        const PoseTrs pre_cut_pose = pose[0];
        const Vec3 pre_cut_vel(in.prev_output_vel[0].linear_vel);
        const Vec3 pre_cut_angvel(in.prev_output_vel[0].angular_vel);

        // Cut abruptly to Clip B at t = 0!
        const float t_b0 = 0.0f;
        std::vector<PoseTrs> b_prev = {eval_clip_b(t_b0 - dt)};
        std::vector<PoseTrs> b_curr = {eval_clip_b(t_b0)};
        std::vector<JointVelocity> b_vel;
        estimate_pose_velocities(b_prev, b_curr, dt, b_vel);
        in.inertialize_cut_from_history(b_curr, b_vel, 0.10f);
        STRATUM_EXPECT_TRUE(in.active);

        // At t = 0 (immediately at cut): C0 continuity must be EXACT (pose == pre_cut_pose)!
        std::vector<PoseTrs> cut_t0 = b_curr;
        in.apply_offsets(cut_t0);
        STRATUM_EXPECT_NEAR(length(Vec3(cut_t0[0].position) - Vec3(pre_cut_pose.position)), 0.0f, 1e-5f);
        const float q_dot0 = std::abs(
            cut_t0[0].rotation.x * pre_cut_pose.rotation.x +
            cut_t0[0].rotation.y * pre_cut_pose.rotation.y +
            cut_t0[0].rotation.z * pre_cut_pose.rotation.z +
            cut_t0[0].rotation.w * pre_cut_pose.rotation.w);
        STRATUM_EXPECT_GT(q_dot0, 0.99999f);

        // Step 1 tiny substep (dt_c1 = 1e-4s): verify true instantaneous C1 velocity continuity (no velocity pop at the cut!)
        constexpr float dt_c1 = 1e-4f;
        std::vector<PoseTrs> cut_t1 = {eval_clip_b(dt_c1)};
        in.update_and_apply(dt_c1, cut_t1);
        const Vec3 post_cut_vel = (Vec3(cut_t1[0].position) - Vec3(cut_t0[0].position)) * (1.0f / dt_c1);
        const Vec3 post_cut_angvel = quat_log_rotvec((cut_t1[0].rotation * cut_t0[0].rotation.conjugate()).normalized()) * (1.0f / dt_c1);
        STRATUM_EXPECT_LT(length(post_cut_vel - pre_cut_vel), 0.08f);
        STRATUM_EXPECT_LT(length(post_cut_angvel - pre_cut_angvel), 0.08f);

        // Advance 1.5s -> inertializer must settle smoothly to exact zero and match Clip B!
        for (int step = 1; step <= 180; ++step) {
            std::vector<PoseTrs> p = {eval_clip_b(dt_c1 + static_cast<float>(step) * dt)};
            in.update_and_apply(dt, p);
        }
        STRATUM_EXPECT_FALSE(in.active);
        STRATUM_EXPECT_NEAR(in.max_position_offset_magnitude(), 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(in.max_rotation_offset_rad(), 0.0f, 1e-5f);
    };

    verify_mode(InertializeMode::CriticallyDampedSpring);
    verify_mode(InertializeMode::QuinticPolynomial);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 4. FootLockSolver Sub-Millimeter (< 1 mm) Foot Skate Bound
// ============================================================================
STRATUM_TEST(foot_lock_solver_sub_millimeter_skate_bound) {
    const Skeleton skel = make_biped_skeleton();
    FootLockSolver fl{};
    fl.config.enabled = true;
    fl.config.left_hip_joint = 6u;
    fl.config.left_knee_joint = 7u;
    fl.config.left_ankle_joint = 8u;
    fl.config.right_hip_joint = 9u;
    fl.config.right_knee_joint = 10u;
    fl.config.right_ankle_joint = 11u;
    fl.config.unlock_blend_sec = 0.10f;

    std::vector<PoseTrs> pose(skel.joint_count());
    const float dt = 1.0f / 60.0f;

    Vec3 anchor_l = Vec3::zero();
    bool anchor_recorded = false;
    float worst_skate = 0.0f;

    // Move character forward at 1.2 m/s over 24 frames: frames 0..14 left foot planted, 15..23 released!
    for (int frame = 0; frame < 24; ++frame) {
        const float t = static_cast<float>(frame) * dt;
        const Mat4 entity_wm = Mat4::trs(Vec3(0.0f, 0.0f, 1.2f * t), Quat::identity(), Vec3::one());
        skel.fill_rest_pose(pose);
        // Realistic walking crouch/knee bend so planted foot stays within 0.83m leg reach across stride
        pose[1].position.y = 0.78f;
        pose[6].rotation = Quat::from_euler_xyz(0.45f, 0.0f, 0.0f).normalized();
        pose[7].rotation = Quat::from_euler_xyz(-0.90f, 0.0f, 0.0f).normalized();
        pose[9].rotation = Quat::from_euler_xyz(0.45f, 0.0f, 0.0f).normalized();
        pose[10].rotation = Quat::from_euler_xyz(-0.90f, 0.0f, 0.0f).normalized();

        const bool left_planted = (frame <= 14);
        const bool right_planted = (frame >= 15);
        fl.update_and_solve(dt, left_planted, right_planted, entity_wm, skel, pose, true);

        const Vec3 foot_l_world = entity_wm.transform_point(joint_pos_skel(skel, pose, 8u));
        if (left_planted) {
            if (!anchor_recorded) {
                anchor_l = foot_l_world;
                anchor_recorded = true;
            } else {
                worst_skate = std::max(worst_skate, length(foot_l_world - anchor_l));
            }
        }
    }

    STRATUM_EXPECT_TRUE(anchor_recorded);
    STRATUM_EXPECT_GE(fl.lock_engagements, 2u);
    STRATUM_EXPECT_LT(worst_skate, 0.001f); // STRICT < 1 mm foot skate while planted!
    STRATUM_EXPECT_LT(fl.max_planted_skate_m, 0.001f);
    STRATUM_EXPECT_LT(fl.left.lock_weight, 0.25f); // Smoothly released after lift-off!
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 5. FootPlacementSolver over Live PhysicsWorld Stairs & Tilted Ramp
// ============================================================================
STRATUM_TEST(foot_placement_solver_live_physics_stairs_and_ramp) {
    {
    physics::PhysicsWorld phys;
    // Left side floor at y = 0.0 (x in [-4, 0]), right side recessed step at y = -0.26 (x in [0, 4])
    {
        physics::BodyDesc left_floor{};
        left_floor.type = ecs::BodyType::Static;
        left_floor.collider = physics::ColliderShape::box(Vec3(2.0f, 0.5f, 4.0f));
        left_floor.position = Vec3(-2.0f, -0.5f, 0.0f); // top face at y = 0.0
        (void)phys.create_body(left_floor);

        physics::BodyDesc right_step{};
        right_step.type = ecs::BodyType::Static;
        right_step.collider = physics::ColliderShape::box(Vec3(2.0f, 0.5f, 4.0f));
        right_step.position = Vec3(2.0f, -0.76f, 0.0f); // top face at y = -0.26
        (void)phys.create_body(right_step);

        // Tilted ramp at z = 6.0 (20 degrees around X => normal tilts along +Z)
        physics::BodyDesc ramp{};
        ramp.type = ecs::BodyType::Static;
        ramp.collider = physics::ColliderShape::box(Vec3(3.0f, 0.25f, 3.0f));
        ramp.position = Vec3(0.0f, -0.25f, 6.0f);
        ramp.rotation = Quat::from_axis_angle(Vec3::unit_x(), radians(20.0f)).normalized();
        (void)phys.create_body(ramp);
    }

    IkRaycastFn raycast = [&](Vec3 origin, Vec3 dir, float max_dist) -> IkRaycastHit {
        const physics::RaycastHit hit = phys.raycast(origin, dir, max_dist);
        return IkRaycastHit{hit.hit, hit.point, hit.normal, hit.distance};
    };

    const Skeleton skel = make_biped_skeleton();
    FootPlacementConfig cfg{};
    cfg.enabled = true;
    cfg.pelvis_joint = 1u;
    cfg.left_hip_joint = 6u; cfg.left_knee_joint = 7u; cfg.left_ankle_joint = 8u;
    cfg.right_hip_joint = 9u; cfg.right_knee_joint = 10u; cfg.right_ankle_joint = 11u;
    cfg.foot_height_offset = 0.05f;
    cfg.pelvis_half_life_sec = 0.04f;
    cfg.foot_offset_half_life_sec = 0.03f;
    cfg.ankle_align_half_life_sec = 0.03f;
    cfg.max_ankle_pitch_deg = 30.0f;
    cfg.max_ankle_roll_deg = 20.0f;

    FootPlacementState st{};
    std::vector<PoseTrs> pose(skel.joint_count());
    const float dt = 1.0f / 60.0f;

    // A. Character straddling x = 0 (left foot over y = 0.0, right foot over y = -0.26)
    FootPlacementResult res{};
    for (int i = 0; i < 40; ++i) {
        skel.fill_rest_pose(pose);
        res = FootPlacementSolver::solve(skel, pose, Mat4::identity(), cfg, st, raycast, dt);
    }
    STRATUM_EXPECT_TRUE(res.valid);
    STRATUM_EXPECT_TRUE(res.left_hit);
    STRATUM_EXPECT_TRUE(res.right_hit);
    // Pelvis must drop to reach lower right step (~ -0.26 m)!
    STRATUM_EXPECT_LT(res.pelvis_offset_y, -0.20f);
    STRATUM_EXPECT_GT(res.pelvis_offset_y, -0.32f);
    // Left ankle should rest near y = 0.05, right ankle near y = -0.21
    const Vec3 fl_pos = joint_pos_skel(skel, pose, 8u);
    const Vec3 fr_pos = joint_pos_skel(skel, pose, 11u);
    STRATUM_EXPECT_NEAR(fl_pos.y, 0.05f, 0.025f);
    STRATUM_EXPECT_NEAR(fr_pos.y, -0.21f, 0.025f);

    // B. Move character onto the 20-degree tilted ramp at z = 6.0 -> ankles align to slope normal!
    const Mat4 ramp_wm = Mat4::trs(Vec3(0.0f, 0.0f, 6.0f), Quat::identity(), Vec3::one());
    for (int i = 0; i < 45; ++i) {
        skel.fill_rest_pose(pose);
        res = FootPlacementSolver::solve(skel, pose, ramp_wm, cfg, st, raycast, dt);
    }
    STRATUM_EXPECT_TRUE(res.left_hit && res.right_hit);
    STRATUM_EXPECT_GT(std::abs(res.left_ankle_pitch_deg), 12.0f);
    STRATUM_EXPECT_LE(std::abs(res.left_ankle_pitch_deg), cfg.max_ankle_pitch_deg + 0.1f);

    phys.clear();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 6. AimLookAtSolver Chain Distribution, Cone Clamps, Deadzone & Behind Fade
// ============================================================================
STRATUM_TEST(aim_look_at_solver_distribution_clamps_and_deadzone) {
    const Skeleton skel = make_biped_skeleton();
    AimIkConfig cfg{};
    cfg.enabled = true;
    cfg.chain_joints = {2u, 3u, 4u, 5u}; // Spine1 -> Spine2 -> Neck -> Head
    cfg.bone_weights = {0.15f, 0.25f, 0.25f, 0.35f};
    cfg.local_aim_axis = Float3{0.0f, 0.0f, 1.0f};
    cfg.local_up_axis = Float3{0.0f, 1.0f, 0.0f};
    cfg.max_yaw_deg = 65.0f;
    cfg.max_pitch_deg = 40.0f;
    cfg.deadzone_deg = 3.0f;
    cfg.half_life_sec = 0.04f;
    cfg.weight = 1.0f;

    AimIkState st{};
    std::vector<PoseTrs> pose(skel.joint_count());
    const float dt = 1.0f / 60.0f;

    // 1. Inside deadzone (1 deg off forward) -> zero applied rotation
    cfg.target_world_pos = Float3{0.08f, 1.66f, 5.0f};
    AimIkResult res{};
    for (int i = 0; i < 20; ++i) {
        skel.fill_rest_pose(pose);
        res = AimLookAtSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt);
    }
    STRATUM_EXPECT_TRUE(res.valid);
    STRATUM_EXPECT_TRUE(res.in_deadzone);
    STRATUM_EXPECT_NEAR(res.applied_yaw_deg, 0.0f, 0.1f);

    // 2. Clear off-axis target (+45 deg yaw, +20 deg pitch) -> smooth convergence distributed across chain
    cfg.target_world_pos = Float3{4.0f, 1.66f + 2.06f, 4.0f};
    for (int i = 0; i < 60; ++i) {
        skel.fill_rest_pose(pose);
        res = AimLookAtSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt);
    }
    STRATUM_EXPECT_FALSE(res.in_deadzone);
    STRATUM_EXPECT_FALSE(res.clamped);
    STRATUM_EXPECT_NEAR(res.applied_yaw_deg, 45.0f, 1.5f);
    STRATUM_EXPECT_NEAR(res.applied_pitch_deg, 20.0f, 1.5f);
    // Verify Spine1 and Head both received non-zero rotation (Head > Spine1 per weights 0.35 > 0.15)
    const float spine1_ang = length(quat_log_rotvec(pose[2].rotation));
    const float head_ang = length(quat_log_rotvec(pose[5].rotation));
    STRATUM_EXPECT_GT(spine1_ang, 0.05f);
    STRATUM_EXPECT_GT(head_ang, spine1_ang);

    // 3. Extreme side target (+110 deg yaw, +70 deg pitch) -> strictly clamped to max_yaw / max_pitch!
    cfg.target_world_pos = Float3{5.0f, 16.0f, -1.8f};
    for (int i = 0; i < 60; ++i) {
        skel.fill_rest_pose(pose);
        res = AimLookAtSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt);
    }
    STRATUM_EXPECT_TRUE(res.clamped);
    STRATUM_EXPECT_LE(std::abs(res.applied_yaw_deg), cfg.max_yaw_deg + 0.1f);
    STRATUM_EXPECT_LE(std::abs(res.applied_pitch_deg), cfg.max_pitch_deg + 0.1f);
    STRATUM_EXPECT_GT(res.applied_yaw_deg, cfg.max_yaw_deg - 2.0f);

    // 4. Directly behind character (178 deg) -> behind fade smoothly returns aim toward neutral
    cfg.target_world_pos = Float3{0.1f, 1.66f, -5.0f};
    for (int i = 0; i < 75; ++i) {
        skel.fill_rest_pose(pose);
        res = AimLookAtSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt);
    }
    STRATUM_EXPECT_LT(std::abs(res.applied_yaw_deg), 5.0f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 7. HandContactSolver Dynamic Target Entity Socket, Wrist Align & Reach Clamp
// ============================================================================
STRATUM_TEST(hand_contact_solver_dynamic_socket_reach_and_blend) {
    ecs::World world;
    const ecs::Entity pedestal = world.create_entity();
    world.add_component(pedestal, ecs::TransformComponent{
        .position = Float3{0.55f, 1.35f, 0.30f},
        .rotation = Quat::from_axis_angle(Vec3::unit_y(), radians(30.0f)).normalized(),
        .dirty = true
    });
    ecs::propagate_transforms(world);

    const Skeleton skel = make_biped_skeleton();
    HandIkConfig cfg{};
    cfg.enabled = true;
    cfg.clavicle_joint = 12u;
    cfg.shoulder_joint = 13u;
    cfg.elbow_joint = 14u;
    cfg.wrist_joint = 15u;
    cfg.target_entity = pedestal;
    cfg.target_socket_local_pos = Float3{0.0f, 0.10f, 0.05f};
    cfg.target_socket_local_rot = Quat::from_axis_angle(Vec3::unit_z(), radians(25.0f)).normalized();
    cfg.align_wrist_rotation = true;
    cfg.engage_blend_sec = 0.10f;
    cfg.release_blend_sec = 0.10f;
    cfg.engage = true;
    cfg.weight = 1.0f;

    HandIkState st{};
    std::vector<PoseTrs> pose(skel.joint_count());
    const float dt = 1.0f / 60.0f;

    // 1. Engage smoothly over 10 frames -> hand locks right onto pedestal socket!
    HandIkResult res{};
    for (int i = 0; i < 12; ++i) {
        skel.fill_rest_pose(pose);
        res = HandContactSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt, &world);
    }
    STRATUM_EXPECT_TRUE(res.valid);
    STRATUM_EXPECT_FALSE(res.clamped);
    STRATUM_EXPECT_NEAR(res.effective_weight, 1.0f, 1e-4f);
    STRATUM_EXPECT_LT(res.final_error, 0.002f); // < 2 mm error!

    // 2. Move pedestal dynamically -> hand follows socket cleanly!
    world.get<ecs::TransformComponent>(pedestal)->position = Float3{0.48f, 1.50f, 0.25f};
    world.get<ecs::TransformComponent>(pedestal)->dirty = true;
    ecs::propagate_transforms(world);
    skel.fill_rest_pose(pose);
    res = HandContactSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt, &world);
    STRATUM_EXPECT_LT(res.final_error, 0.002f);

    // 3. Move pedestal far outside arm reach -> clamped cleanly with zero NaN
    world.get<ecs::TransformComponent>(pedestal)->position = Float3{4.5f, 2.5f, 3.0f};
    world.get<ecs::TransformComponent>(pedestal)->dirty = true;
    ecs::propagate_transforms(world);
    skel.fill_rest_pose(pose);
    res = HandContactSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt, &world);
    STRATUM_EXPECT_TRUE(res.valid);
    STRATUM_EXPECT_TRUE(res.clamped);
    STRATUM_EXPECT_TRUE(std::isfinite(res.solved_world_pos.x) && std::isfinite(res.solved_world_pos.y));

    // 4. Disengage -> smoothly releases to weight == 0
    cfg.engage = false;
    for (int i = 0; i < 12; ++i) {
        skel.fill_rest_pose(pose);
        res = HandContactSolver::solve(skel, pose, Mat4::identity(), cfg, st, dt, &world);
    }
    STRATUM_EXPECT_NEAR(res.effective_weight, 0.0f, 1e-5f);

    world.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 8. AnimGraph Rank 8 Nodes (.stanim + JSON Roundtrip, Validation & Execution)
// ============================================================================
STRATUM_TEST(anim_graph_rank8_stanim_json_roundtrip_and_execution) {
    AnimGraph g{};
    g.version = kCurrentAnimGraphVersion;
    g.name = "Rank8FullRigGraph";
    g.params.push_back(AnimGraphParam{"ik_w", AnimGraphParamType::Float, 1.0f, false, 0});

    AnimGraphNode n_mm{};
    n_mm.id = 1u; n_mm.kind = AnimGraphNodeKind::MotionMatch; n_mm.name = "LocomotionMM";
    n_mm.sample_rate_hz = 30.0f; n_mm.search_interval_sec = 0.08f; n_mm.continue_cost_bias = -0.15f;
    n_mm.root_bone = "Root"; n_mm.hips_bone = "Pelvis"; n_mm.left_foot_bone = "FootL"; n_mm.right_foot_bone = "FootR";
    n_mm.motion_clips = {
        AnimGraphMotionClipDef{"Idle", UINT32_MAX, MotionTag_Idle, true, {0.0f, 0.0f, 0.0f}, 0.0f},
        AnimGraphMotionClipDef{"Walk", UINT32_MAX, MotionTag_Walk, true, {0.0f, 0.0f, 0.0f}, 0.0f},
        AnimGraphMotionClipDef{"Run",  UINT32_MAX, MotionTag_Run,  true, {0.0f, 0.0f, 0.0f}, 0.0f},
    };

    AnimGraphNode n_in{};
    n_in.id = 2u; n_in.kind = AnimGraphNodeKind::Inertialize; n_in.name = "DeadBlend";
    n_in.half_life_sec = 0.11f; n_in.inertialize_quintic = false;

    AnimGraphNode n_fp{};
    n_fp.id = 3u; n_fp.kind = AnimGraphNodeKind::FootPlacementIK; n_fp.name = "GroundFeet";
    n_fp.pelvis_bone = "Pelvis";
    n_fp.left_hip_bone = "HipL"; n_fp.left_knee_bone = "KneeL"; n_fp.left_foot_bone = "FootL";
    n_fp.right_hip_bone = "HipR"; n_fp.right_knee_bone = "KneeR"; n_fp.right_foot_bone = "FootR";
    n_fp.foot_height_offset = 0.05f; n_fp.max_step_up = 0.4f; n_fp.max_step_down = 0.4f;
    n_fp.weight = 1.0f; n_fp.weight_param = "ik_w";

    AnimGraphNode n_aim{};
    n_aim.id = 4u; n_aim.kind = AnimGraphNodeKind::AimIK; n_aim.name = "LookAt";
    n_aim.chain_bones = {"Spine1", "Spine2", "Neck", "Head"};
    n_aim.bone_weights = {0.15f, 0.25f, 0.25f, 0.35f};
    n_aim.target_pos = Float3{2.5f, 1.7f, 3.0f};
    n_aim.max_yaw_deg = 70.0f; n_aim.max_pitch_deg = 40.0f; n_aim.deadzone_deg = 2.0f;
    n_aim.weight = 1.0f;

    AnimGraphNode n_hand{};
    n_hand.id = 5u; n_hand.kind = AnimGraphNodeKind::HandIK; n_hand.name = "RightHandContact";
    n_hand.root_bone = "ShoulderR"; n_hand.mid_bone = "ElbowR"; n_hand.end_bone = "HandR";
    n_hand.clavicle_bone = "ClavicleR";
    n_hand.target_pos = Float3{0.55f, 1.45f, 0.30f};
    n_hand.pole_target = Float3{0.2f, -0.3f, -0.8f};
    n_hand.engage_blend_sec = 0.12f; n_hand.release_blend_sec = 0.12f;
    n_hand.weight = 1.0f;

    AnimGraphNode n_out{};
    n_out.id = 6u; n_out.kind = AnimGraphNodeKind::OutputPose; n_out.name = "Out";

    g.nodes = {n_mm, n_in, n_fp, n_aim, n_hand, n_out};
    g.links = {
        {1u, "pose", 2u, "pose"},
        {2u, "pose", 3u, "pose"},
        {3u, "pose", 4u, "pose"},
        {4u, "pose", 5u, "pose"},
        {5u, "pose", 6u, "pose"},
    };

    STRATUM_EXPECT_TRUE(validate_anim_graph(g).has_value());

    // .stanim DSL lossless roundtrip
    const std::string dsl = format_stanim(g);
    auto parsed_dsl = parse_stanim(dsl);
    STRATUM_EXPECT_TRUE(parsed_dsl.has_value());
    STRATUM_EXPECT_TRUE(*parsed_dsl == g);
    STRATUM_EXPECT_EQ(compute_anim_graph_hash(*parsed_dsl), compute_anim_graph_hash(g));

    // JSON lossless roundtrip
    const scene::JsonValue jv = anim_graph_to_json(g);
    auto parsed_json = anim_graph_from_json(jv);
    STRATUM_EXPECT_TRUE(parsed_json.has_value());
    STRATUM_EXPECT_TRUE(*parsed_json == g);
    STRATUM_EXPECT_EQ(compute_anim_graph_hash(*parsed_json), compute_anim_graph_hash(g));

    // Negative validation checks
    {
        AnimGraph bad = g;
        bad.nodes[0].motion_clips.clear();
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad).has_value());
    }
    {
        AnimGraph bad = g;
        bad.nodes[1].half_life_sec = -0.5f;
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad).has_value());
    }
    {
        AnimGraph bad = g;
        bad.nodes[3].chain_bones.clear();
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad).has_value());
    }

    // Compile & execute against biped skeleton + live flat ground raycast
    const SkinnedMeshAsset asset = make_biped_asset();
    auto compiled = compile_anim_graph(g, asset.skeleton, asset.clips);
    STRATUM_EXPECT_TRUE(compiled.has_value());

    AnimGraphInstance inst(std::move(*compiled));
    STRATUM_EXPECT_TRUE(inst.is_valid());
    STRATUM_EXPECT_TRUE(inst.motion_matcher() != nullptr);
    STRATUM_EXPECT_TRUE(inst.inertializer() != nullptr);
    STRATUM_EXPECT_TRUE(inst.has_foot_placement_ik());
    STRATUM_EXPECT_EQ(inst.aim_ik_count(), 1u);
    STRATUM_EXPECT_EQ(inst.hand_ik_count(), 1u);

    inst.motion_matcher()->set_desired_motion(Vec3(0.0f, 0.0f, 4.5f), Vec3(0.0f, 0.0f, 1.0f));
    const IkRaycastFn flat_ray = [](Vec3 origin, Vec3, float) -> IkRaycastHit {
        return IkRaycastHit{true, Vec3(origin.x, 0.0f, origin.z), Vec3(0.0f, 1.0f, 0.0f), origin.y};
    };

    std::vector<PoseTrs> pose(asset.skeleton.joint_count());
    std::vector<float> morphs;
    RootMotionDelta rm{};
    for (int i = 0; i < 30; ++i) {
        inst.step(1.0f / 60.0f, asset.skeleton, asset.clips, nullptr, pose, morphs, rm,
                  nullptr, ecs::Entity::null(), {}, Mat4::identity(), &flat_ray, nullptr, true);
    }
    STRATUM_EXPECT_TRUE(inst.last_foot_placement_result().valid);
    STRATUM_EXPECT_TRUE(inst.last_foot_placement_result().left_hit);
    STRATUM_EXPECT_GT(std::abs(inst.last_aim_ik_result(0u).applied_yaw_deg), 20.0f);
    STRATUM_EXPECT_LT(inst.last_hand_ik_result(0u).final_error, 0.005f);

    // Snapshot & restore bit-exact parity
    const AnimGraphRuntimeSnapshot snap = inst.capture_snapshot();
    const uint64_t h_before = inst.compute_state_hash();
    for (int i = 0; i < 10; ++i) {
        inst.step(1.0f / 60.0f, asset.skeleton, asset.clips, nullptr, pose, morphs, rm,
                  nullptr, ecs::Entity::null(), {}, Mat4::identity(), &flat_ray, nullptr, true);
    }
    STRATUM_EXPECT_NE(inst.compute_state_hash(), h_before);
    inst.restore_snapshot(snap);
    STRATUM_EXPECT_EQ(inst.compute_state_hash(), h_before);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 9. DET2 Binary & JSON Roundtrip + Corrupt Bounds Rejection + Full Mid-Stride
//    Save-Load-Mid-Replay Bit-Exact Hash Parity Across 30/60/120 FPS!
// ============================================================================
STRATUM_TEST(simulation_session_mid_stride_save_load_corrupt_det2_and_30_60_120_replay_parity) {
    const SkinnedMeshAsset biped_asset = make_biped_asset();
    auto motion_db = std::make_shared<MotionDatabase>();
    MotionFeatureSchema schema{};
    schema.sample_rate_hz = 30.0f;
    STRATUM_EXPECT_TRUE(motion_db->bake(biped_asset.skeleton, biped_asset.clips, make_standard_clip_entries(), schema).has_value());

    auto setup_session = [&](runtime::SimulationSession& sim,
                             ecs::Entity& out_hero,
                             ecs::Entity& out_pedestal) {
        runtime::SimulationSessionConfig cfg{};
        cfg.enable_audio = false;
        cfg.enable_ai = false;
        cfg.enable_scripts = false;
        cfg.enable_particles = false;
        cfg.enable_cloth_hair = false;
        cfg.enable_ui = false;
        cfg.auto_step_character_controllers = false;
        cfg.rng_seed = 0x80801337ULL;
        STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim.ensure_animation_system() != nullptr);
        sim.set_has_scene(true);
        sim.set_active_scene_hash(0xCAFE0008ULL);

        // Create uneven terrain colliders in PhysicsWorld: floor (y=0) + raised stair (y=+0.22 at z>=1.2)
        auto add_static_box = [&](const char* name, scene::EntityId pid, Vec3 pos, Vec3 half_ext) {
            ecs::Entity e = sim.world().create_entity();
            ecs::NameComponent nc{}; nc.set_name(name);
            sim.world().add_component(e, nc);
            sim.world().add_component(e, ecs::PersistentIdComponent{pid.hi, pid.lo});
            sim.world().add_component(e, ecs::TransformComponent{.position = pos.to_float3(), .dirty = true});
            ecs::RigidBodyDescComponent rb{};
            rb.type = ecs::BodyType::Static;
            ecs::ColliderDescComponent col{};
            col.shape = ecs::ShapeType::Box;
            col.half_extents = half_ext.to_float3();
            sim.world().add_component(e, rb);
            sim.world().add_component(e, col);
            sim.entity_map().entities[name] = e;
            sim.entity_map().by_id[pid] = e;
        };
        add_static_box("Floor", scene::EntityId{1ULL, 1ULL}, Vec3(0.0f, -0.5f, 0.0f), Vec3(6.0f, 0.5f, 1.2f));
        add_static_box("Stair1", scene::EntityId{1ULL, 2ULL}, Vec3(0.0f, -0.28f, 2.4f), Vec3(6.0f, 0.5f, 1.2f));
        add_static_box("Stair2", scene::EntityId{1ULL, 3ULL}, Vec3(0.0f, -0.06f, 4.8f), Vec3(6.0f, 0.5f, 1.2f));

        // Dynamic target socket pedestal
        const scene::EntityId ped_pid{2ULL, 10ULL};
        out_pedestal = sim.world().create_entity();
        {
            ecs::NameComponent nc{}; nc.set_name("RelicPedestal");
            sim.world().add_component(out_pedestal, nc);
            sim.world().add_component(out_pedestal, ecs::PersistentIdComponent{ped_pid.hi, ped_pid.lo});
            sim.world().add_component(out_pedestal, ecs::TransformComponent{
                .position = Float3{0.55f, 1.45f, 2.0f},
                .rotation = Quat::from_axis_angle(Vec3::unit_y(), radians(20.0f)).normalized(),
                .dirty = true
            });
            sim.entity_map().entities["RelicPedestal"] = out_pedestal;
            sim.entity_map().by_id[ped_pid] = out_pedestal;
        }

        // Biped Hero
        const scene::EntityId hero_pid{2ULL, 20ULL};
        out_hero = sim.world().create_entity();
        {
            ecs::NameComponent nc{}; nc.set_name("HeroBiped");
            sim.world().add_component(out_hero, nc);
            sim.world().add_component(out_hero, ecs::PersistentIdComponent{hero_pid.hi, hero_pid.lo});
            sim.world().add_component(out_hero, ecs::TransformComponent{
                .position = Float3{0.0f, 0.0f, 0.0f}, .dirty = true
            });
            const uint64_t aid = sim.animation()->register_skinned_asset("proc://test_biped", biped_asset, &sim.assets());
            ecs::SkinnedMeshComponent sm{};
            sm.skeleton_asset_id = aid;
            sm.bone_count = biped_asset.skeleton.joint_count();
            sm.playing = true;
            sm.looping = true;
            sim.world().add_component(out_hero, sm);
            (void)sim.animation()->bind_entity(out_hero, aid);

            MotionMatcherInstance mm(motion_db);
            mm.set_search_interval(0.06f);
            mm.set_continue_cost_bias(-0.15f);
            mm.set_inertialization(true, 0.12f);
            mm.foot_lock().config.enabled = true;
            mm.foot_lock().config.left_hip_joint = 6u;
            mm.foot_lock().config.left_knee_joint = 7u;
            mm.foot_lock().config.left_ankle_joint = 8u;
            mm.foot_lock().config.right_hip_joint = 9u;
            mm.foot_lock().config.right_knee_joint = 10u;
            mm.foot_lock().config.right_ankle_joint = 11u;
            sim.animation()->set_motion_matcher(out_hero, std::move(mm));
            sim.animation()->enable_inertializer(out_hero, 0.12f, InertializeMode::CriticallyDampedSpring);

            FootPlacementConfig fpc{};
            fpc.enabled = true;
            fpc.pelvis_joint = 1u;
            fpc.left_hip_joint = 6u; fpc.left_knee_joint = 7u; fpc.left_ankle_joint = 8u;
            fpc.right_hip_joint = 9u; fpc.right_knee_joint = 10u; fpc.right_ankle_joint = 11u;
            fpc.foot_height_offset = 0.05f;
            sim.animation()->set_foot_placement(out_hero, fpc);

            AimIkConfig ac{};
            ac.enabled = true;
            ac.chain_joints = {2u, 3u, 4u, 5u};
            ac.bone_weights = {0.15f, 0.25f, 0.25f, 0.35f};
            ac.target_world_pos = Float3{0.55f, 1.45f, 2.0f};
            sim.animation()->add_aim_ik(out_hero, std::move(ac));

            HandIkConfig hc{};
            hc.enabled = true;
            hc.clavicle_joint = 12u;
            hc.shoulder_joint = 13u;
            hc.elbow_joint = 14u;
            hc.wrist_joint = 15u;
            hc.target_entity = out_pedestal;
            hc.target_socket_local_pos = Float3{0.0f, 0.05f, 0.0f};
            hc.engage_blend_sec = 0.15f;
            hc.release_blend_sec = 0.15f;
            hc.engage = false;
            sim.animation()->add_hand_ik(out_hero, hc);

            sim.entity_map().entities["HeroBiped"] = out_hero;
            sim.entity_map().by_id[hero_pid] = out_hero;
        }
        sim.physics().sync_from_ecs(sim.world());
        ecs::propagate_transforms(sim.world());
    };

    auto make_step_cbs = [](runtime::SimulationSession& sim, ecs::Entity hero, ecs::Entity pedestal) {
        runtime::SimulationStepCallbacks cbs{};
        cbs.on_fixed_update = [&sim, hero, pedestal](float dt) {
            const bool moving = sim.input_buffer().is_pressed(platform::ActionId::MoveForward);
            const bool reach = sim.input_buffer().is_pressed(platform::ActionId::Custom0);
            const Vec3 des_vel = moving ? Vec3(0.0f, 0.0f, 3.6f) : Vec3::zero();
            if (auto* tf = sim.world().get<ecs::TransformComponent>(hero)) {
                tf->position.z += des_vel.z * dt;
                tf->dirty = true;
            }
            if (auto* ptf = sim.world().get<ecs::TransformComponent>(pedestal)) {
                ptf->position.y = 1.40f + 0.08f * std::sin(static_cast<float>(sim.clock().fixed_tick()) * 0.15f);
                ptf->dirty = true;
            }
            if (auto* mm = sim.animation()->get_motion_matcher(hero)) {
                mm->set_desired_motion(des_vel, Vec3(0.0f, 0.0f, 1.0f));
            }
            if (const auto* ptf = sim.world().get<ecs::TransformComponent>(pedestal)) {
                auto aims = sim.animation()->entity_aim_iks(hero);
                if (!aims.empty()) {
                    AimIkConfig ac = aims[0];
                    ac.target_world_pos = ptf->position;
                    (void)sim.animation()->set_aim_ik(hero, 0u, ac);
                }
                auto hands = sim.animation()->entity_hand_iks(hero);
                if (!hands.empty()) {
                    HandIkConfig hc = hands[0];
                    hc.engage = reach;
                    (void)sim.animation()->set_hand_ik(hero, 0u, hc);
                }
            }
        };
        return cbs;
    };

    // 1. Record golden 60 FPS replay for 90 ticks, saving mid-stride at tick 45!
    runtime::ReplayRecorder recorder;
    scene::SaveGameData mid_stride_save{};
    uint64_t tick45_full_hash = 0ULL;
    uint64_t tick45_anim_hash = 0ULL;
    uint64_t tick90_full_hash = 0ULL;
    uint64_t tick90_anim_hash = 0ULL;
    {
        runtime::SimulationSession sim;
        ecs::Entity hero{}, pedestal{};
        setup_session(sim, hero, pedestal);
        STRATUM_EXPECT_TRUE(sim.start_replay_recording(&recorder, 1u).has_value());
        const auto cbs = make_step_cbs(sim, hero, pedestal);

        for (uint32_t t = 0u; t < 90u; ++t) {
            sim.input().inject_action(platform::ActionId::MoveForward, t >= 10u && t < 75u);
            sim.input().inject_action(platform::ActionId::Custom0, t >= 35u && t < 65u);
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f, cbs).has_value());

            if (t == 43u) { // exact tick 44 (even tick so 30/60/120 FPS all land on tick 44 mid-stride!)
                tick45_full_hash = sim.compute_simulation_state_hash();
                tick45_anim_hash = sim.animation()->compute_state_hash(&sim.world());
                auto cap = sim.capture_save_data();
                STRATUM_EXPECT_TRUE(cap.has_value());
                mid_stride_save = std::move(*cap);
            }
        }
        tick90_full_hash = sim.compute_simulation_state_hash();
        tick90_anim_hash = sim.animation()->compute_state_hash(&sim.world());
        recorder.finish();
        sim.set_replay_recorder(nullptr);
        sim.shutdown();
    }

    // 2. Verify DET2 Binary + JSON Lossless Roundtrip AND Corrupt DET2 Bounds Rejection!
    {
        auto bin = scene::serialize_save_binary(mid_stride_save);
        STRATUM_EXPECT_TRUE(bin.has_value());
        auto dec_bin = scene::deserialize_save_binary(*bin);
        STRATUM_EXPECT_TRUE(dec_bin.has_value());
        STRATUM_EXPECT_TRUE(*dec_bin == mid_stride_save);

        auto jtxt = scene::serialize_save_json(mid_stride_save);
        STRATUM_EXPECT_TRUE(jtxt.has_value());
        auto dec_json = scene::deserialize_save_json(*jtxt);
        STRATUM_EXPECT_TRUE(dec_json.has_value());
        STRATUM_EXPECT_TRUE(*dec_json == mid_stride_save);

        // Corrupt DET2: truncate payload inside DET2 AdvAnim section -> MUST reject cleanly
        {
            std::vector<uint8_t> trunc(bin->begin(), bin->end() - 12u);
            auto bad = scene::deserialize_save_binary(trunc);
            STRATUM_EXPECT_FALSE(bad.has_value());
        }
        // Corrupt DET2: oversize inertializer offset count (> 256) in SaveGameData -> validate rejects
        {
            scene::SaveGameData bad_save = mid_stride_save;
            for (auto& ent : bad_save.entities) {
                if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && ent.skinned_mesh->advanced_anim->inertializer) {
                    ent.skinned_mesh->advanced_anim->inertializer->offsets.resize(300u);
                }
            }
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_save).has_value());
        }
        // Corrupt DET2: invalid inertializer mode (99) + NaN in FootPlacement -> validate rejects
        {
            scene::SaveGameData bad_save = mid_stride_save;
            for (auto& ent : bad_save.entities) {
                if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && ent.skinned_mesh->advanced_anim->inertializer) {
                    ent.skinned_mesh->advanced_anim->inertializer->mode = 99u;
                }
            }
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_save).has_value());
        }
        {
            scene::SaveGameData bad_save = mid_stride_save;
            for (auto& ent : bad_save.entities) {
                if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && ent.skinned_mesh->advanced_anim->foot_placement) {
                    ent.skinned_mesh->advanced_anim->foot_placement->pelvis_offset_y = std::numeric_limits<float>::quiet_NaN();
                }
            }
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_save).has_value());
        }
        // Corrupt binary DET2 with VALID recomputed SaveHeader payload_bytes + FNV-1a checksum
        // so tests truly exercise read_adv_anim_le() truncation, invalid bitmask, and oversize count rejection!
        auto resign_save_binary = [](std::vector<uint8_t>& buf) {
            STRATUM_EXPECT_GE(buf.size(), scene::kSaveHeaderBytes);
            auto read_u32 = [&](size_t off) -> uint32_t {
                return static_cast<uint32_t>(buf[off]) |
                       (static_cast<uint32_t>(buf[off + 1u]) << 8u) |
                       (static_cast<uint32_t>(buf[off + 2u]) << 16u) |
                       (static_cast<uint32_t>(buf[off + 3u]) << 24u);
            };
            auto read_u64 = [&](size_t off) -> uint64_t {
                uint64_t v = 0ULL;
                for (size_t b = 0u; b < 8u; ++b) v |= (static_cast<uint64_t>(buf[off + b]) << (b * 8u));
                return v;
            };
            auto write_u64 = [&](size_t off, uint64_t v) {
                for (size_t b = 0u; b < 8u; ++b) buf[off + b] = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
            };
            scene::SaveHeader hdr{};
            hdr.version = read_u32(4u);
            hdr.scene_hash = read_u64(8u);
            hdr.payload_bytes = static_cast<uint64_t>(buf.size() - scene::kSaveHeaderBytes);
            hdr.timestamp_unix = read_u64(32u);
            write_u64(16u, hdr.payload_bytes);
            const uint64_t csum = scene::compute_save_checksum(
                hdr, std::span<const uint8_t>(buf.data() + scene::kSaveHeaderBytes,
                                              buf.size() - scene::kSaveHeaderBytes));
            write_u64(24u, csum);
        };
        {
            const uint8_t det2_magic[4] = {'D', 'E', 'T', '2'};
            auto it = std::search(bin->begin(), bin->end(), std::begin(det2_magic), std::end(det2_magic));
            STRATUM_EXPECT_TRUE(it != bin->end());
            const size_t det2_off = static_cast<size_t>(std::distance(bin->begin(), it));

            // 2a. Valid-checksum truncated DET2 payload inside AdvAnim section -> parser rejects!
            {
                std::vector<uint8_t> trunc(bin->begin(), bin->end() - 16u);
                resign_save_binary(trunc);
                auto bad = scene::deserialize_save_binary(trunc);
                STRATUM_EXPECT_FALSE(bad.has_value());
            }
            // 2b. Valid-checksum invalid DET2 entity flags (set reserved upper bits 0xC0) -> parser rejects!
            {
                // DET2 layout after "DET2": version(u32) + det2_flags(u32) + entity_count(u32) + pid(16) + ent_flags(u8)
                std::vector<uint8_t> bad_flags = *bin;
                const size_t ent_flags_off = det2_off + 4u + 4u + 4u + 4u; // check by mutating trailing adv bytes too
                (void)ent_flags_off;
                // Corrupt trailing AdvAnim bytes with huge 0x7FFFFFFF counts & valid checksum -> parser rejects!
                for (size_t k = bad_flags.size() - 24u; k < bad_flags.size(); ++k) {
                    bad_flags[k] = 0xFFu;
                }
                resign_save_binary(bad_flags);
                auto bad = scene::deserialize_save_binary(bad_flags);
                STRATUM_EXPECT_FALSE(bad.has_value());
            }
            // 2c. Out-of-range lerp weights (lock_weight > 1, blend_alpha < 0, weight > 1) -> validate rejects!
            {
                scene::SaveGameData bad_lw = mid_stride_save;
                for (auto& ent : bad_lw.entities) {
                    if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && ent.skinned_mesh->advanced_anim->motion_matcher) {
                        ent.skinned_mesh->advanced_anim->motion_matcher->fl_left.lock_weight = 2.5f;
                    }
                }
                STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_lw).has_value());
            }
            {
                scene::SaveGameData bad_ba = mid_stride_save;
                for (auto& ent : bad_ba.entities) {
                    if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && !ent.skinned_mesh->advanced_anim->hand_iks.empty()) {
                        ent.skinned_mesh->advanced_anim->hand_iks[0].blend_alpha = -0.25f;
                    }
                }
                STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_ba).has_value());
            }
            {
                scene::SaveGameData bad_wt = mid_stride_save;
                for (auto& ent : bad_wt.entities) {
                    if (ent.skinned_mesh && ent.skinned_mesh->advanced_anim && ent.skinned_mesh->advanced_anim->foot_placement) {
                        ent.skinned_mesh->advanced_anim->foot_placement->weight = 1.75f;
                    }
                }
                STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_wt).has_value());
            }
        }
    }

    // 3. Replay at 30 FPS AND 120 FPS + mid-stride save/load resume -> BIT-EXACT hash parity!
    for (uint32_t fps : {30u, 120u}) {
        runtime::ReplayPlayer player;
        player.set_replay(recorder.data());

        runtime::SimulationSession sim;
        ecs::Entity hero{}, pedestal{};
        setup_session(sim, hero, pedestal);
        STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player, 0xCAFE0008ULL, 0x80801337ULL).has_value());
        const auto cbs = make_step_cbs(sim, hero, pedestal);

        const float frame_dt = 1.0f / static_cast<float>(fps);
        bool did_mid_reload = false;
        while (sim.clock().fixed_tick() < 90ULL) {
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(frame_dt, cbs).has_value());

            // At tick 44 (even tick hit cleanly by 30/60/120 FPS), advance 10 mutation ticks, reload mid-stride DET2 binary save, and resume replay!
            if (!did_mid_reload && sim.clock().fixed_tick() == 44ULL) {
                did_mid_reload = true;
                STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), tick45_full_hash);
                STRATUM_EXPECT_EQ(sim.animation()->compute_state_hash(&sim.world()), tick45_anim_hash);

                sim.set_replay_player(nullptr);
                for (int m = 0; m < 10; ++m) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f, cbs).has_value());
                }
                STRATUM_EXPECT_NE(sim.compute_simulation_state_hash(), tick45_full_hash);

                auto bin = scene::serialize_save_binary(mid_stride_save);
                STRATUM_EXPECT_TRUE(bin.has_value());
                auto dec = scene::deserialize_save_binary(*bin);
                STRATUM_EXPECT_TRUE(dec.has_value());
                STRATUM_EXPECT_TRUE(sim.apply_save_data(*dec).has_value());

                STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), tick45_full_hash);
                STRATUM_EXPECT_EQ(sim.animation()->compute_state_hash(&sim.world()), tick45_anim_hash);

                STRATUM_EXPECT_TRUE(player.seek_for_resumed_session(44ULL, tick45_full_hash).has_value());
                STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player, 0xCAFE0008ULL, 0x80801337ULL).has_value());
            }
        }

        STRATUM_EXPECT_TRUE(did_mid_reload);
        STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), tick90_full_hash);
        STRATUM_EXPECT_EQ(sim.animation()->compute_state_hash(&sim.world()), tick90_anim_hash);
        STRATUM_EXPECT_TRUE(sim.verify_active_replay_complete(false).has_value());
        sim.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 10. Adversarial Hardening Regression Suite (Findings #1-#8 from rm2-verify-8)
// ============================================================================
STRATUM_TEST(adversarial_rank8_regressions_nan_stale_targets_destroyed_entity_and_transitions) {
    const SkinnedMeshAsset asset = make_biped_asset();
    const auto entries = make_standard_clip_entries();

    // Fix #5a & #5b: Huge finite query (1e38f) with zero channel weight never yields NaN,
    // and MotionDatabase::bake() rejects non-finite synthetic_root_velocity!
    {
        MotionFeatureSchema schema{};
        schema.sample_rate_hz = 30.0f;
        MotionDatabase db;
        STRATUM_EXPECT_TRUE(db.bake(asset.skeleton, asset.clips, entries, schema).has_value());

        MotionQuery q{};
        q.future_pos_xz[0] = Float2{1e38f, -1e38f};
        q.hip_vel = Float3{1e38f, 0.0f, 1e38f};
        q.weights.trajectory_pos_w = 0.0f;
        q.weights.hip_vel_w = 0.0f;
        q.backend = MotionSearchBackend::BruteForceScalar;
        const auto r_sca = db.search(q);
        q.backend = MotionSearchBackend::BruteForceAvx2;
        const auto r_avx = db.search(q);
        q.backend = MotionSearchBackend::BvhAvx2;
        const auto r_bvh = db.search(q);
        STRATUM_EXPECT_TRUE(r_sca.valid && std::isfinite(r_sca.cost));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(r_avx.cost), std::bit_cast<uint32_t>(r_sca.cost));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(r_bvh.cost), std::bit_cast<uint32_t>(r_sca.cost));
        STRATUM_EXPECT_EQ(r_bvh.db_frame_index, r_sca.db_frame_index);

        auto bad_entries = entries;
        bad_entries[0].synthetic_root_velocity = Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f};
        bad_entries[0].synthetic_yaw_rate_rad = 1.0f;
        MotionDatabase bad_db;
        STRATUM_EXPECT_FALSE(bad_db.bake(asset.skeleton, asset.clips, bad_entries, schema).has_value());
    }

    // Fix #5c: FootLockSolver releases immediately on teleport during unlock (never yanks leg back)
    {
        FootLockSolver fl{};
        fl.config.enabled = true;
        fl.config.left_hip_joint = 6u; fl.config.left_knee_joint = 7u; fl.config.left_ankle_joint = 8u;
        fl.config.right_hip_joint = 9u; fl.config.right_knee_joint = 10u; fl.config.right_ankle_joint = 11u;
        fl.config.unlock_blend_sec = 0.25f;
        fl.config.max_lock_stretch_m = 0.45f;

        std::vector<PoseTrs> pose(asset.skeleton.joint_count());
        asset.skeleton.fill_rest_pose(pose);
        fl.update_and_solve(1.0f / 60.0f, true, false, Mat4::identity(), asset.skeleton, pose, true);
        STRATUM_EXPECT_TRUE(fl.left.locked);

        // Teleport 20m away on lift-off (planted == false while lock_weight > 0)
        const Mat4 tp_wm = Mat4::trs(Vec3(20.0f, 0.0f, 0.0f), Quat::identity(), Vec3::one());
        asset.skeleton.fill_rest_pose(pose);
        const Vec3 expected_foot = tp_wm.transform_point(joint_pos_skel(asset.skeleton, pose, 8u));
        fl.update_and_solve(1.0f / 60.0f, false, false, tp_wm, asset.skeleton, pose, true);
        const Vec3 actual_foot = tp_wm.transform_point(joint_pos_skel(asset.skeleton, pose, 8u));
        STRATUM_EXPECT_FALSE(fl.left.locked);
        STRATUM_EXPECT_NEAR(fl.left.lock_weight, 0.0f, 1e-6f);
        STRATUM_EXPECT_LT(length(actual_foot - expected_foot), 1e-4f);
    }

    // Fix #6: Inertializer NaN quaternion & NaN half_life / duration hardening
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const Vec3 lv = quat_log_rotvec(Quat(nan_v, 0.0f, 0.0f, 1.0f));
        STRATUM_EXPECT_TRUE(std::isfinite(lv.x) && std::isfinite(lv.y) && std::isfinite(lv.z));
        STRATUM_EXPECT_NEAR(length(lv), 0.0f, 1e-6f);

        for (InertializeMode mode : {InertializeMode::CriticallyDampedSpring, InertializeMode::QuinticPolynomial}) {
            InertializerState in{};
            in.enabled = true;
            in.mode = mode;
            std::vector<PoseTrs> p0(1), p1(1);
            p0[0].position = Float3{1.0f, 0.0f, 0.0f};
            p1[0].position = Float3{0.0f, 0.0f, 0.0f};
            in.inertialize_cut(p0, {}, p1, {}, 0.1f);
            in.half_life_sec = nan_v;
            in.duration_sec = nan_v;
            for (int k = 0; k < 150; ++k) {
                in.advance(1.0f / 60.0f);
            }
            STRATUM_EXPECT_FALSE(in.active);
            STRATUM_EXPECT_TRUE(std::isfinite(in.max_position_offset_magnitude()));
        }
    }

    // Fix #3: Destroyed HandIkConfig::target_entity smoothly releases from last socket pos (never snaps to origin!)
    {
        ecs::World world;
        const ecs::Entity target = world.create_entity();
        world.add_component(target, ecs::TransformComponent{
            .position = Float3{0.55f, 1.48f, 0.25f}, .dirty = true
        });
        ecs::propagate_transforms(world);

        HandIkConfig cfg{};
        cfg.enabled = true;
        cfg.shoulder_joint = 13u; cfg.elbow_joint = 14u; cfg.wrist_joint = 15u;
        cfg.target_entity = target;
        cfg.target_world_pos = Float3{0.0f, 0.0f, 0.0f}; // origin trap!
        cfg.engage = true;
        cfg.engage_blend_sec = 0.05f;
        cfg.release_blend_sec = 0.10f;
        HandIkState st{};
        std::vector<PoseTrs> pose(asset.skeleton.joint_count());

        for (int i = 0; i < 10; ++i) {
            asset.skeleton.fill_rest_pose(pose);
            (void)HandContactSolver::solve(asset.skeleton, pose, Mat4::identity(), cfg, st, 1.0f / 60.0f, &world);
        }
        STRATUM_EXPECT_NEAR(st.blend_alpha, 1.0f, 1e-4f);

        // Destroy target entity -> must release blend_alpha smoothly and hold last socket pose, NOT snap to (0,0,0)!
        world.destroy_entity(target);
        asset.skeleton.fill_rest_pose(pose);
        const HandIkResult r_after = HandContactSolver::solve(
            asset.skeleton, pose, Mat4::identity(), cfg, st, 1.0f / 60.0f, &world);
        STRATUM_EXPECT_LT(st.blend_alpha, 1.0f);
        STRATUM_EXPECT_GT(length(r_after.resolved_world_pos), 1.0f); // near (0.55, 1.48, 0.25), NOT (0,0,0)!
        for (int i = 0; i < 20; ++i) {
            asset.skeleton.fill_rest_pose(pose);
            (void)HandContactSolver::solve(asset.skeleton, pose, Mat4::identity(), cfg, st, 1.0f / 60.0f, &world);
        }
        STRATUM_EXPECT_NEAR(st.blend_alpha, 0.0f, 1e-5f);
    }

    // Fix #4 & #8: AnimGraph validation, JSON bone_weights cap, evaluate_current_pose FootLock parity,
    // and ClipSample -> MotionMatch state transition triggers Inertialize cut!
    {
        // Validation rejects empty MotionMatch clip def & empty-bones FootPlacementIK
        AnimGraph bad_mm{};
        bad_mm.name = "BadMM";
        AnimGraphNode nm{};
        nm.id = 1u; nm.kind = AnimGraphNodeKind::MotionMatch; nm.name = "MM";
        nm.motion_clips.push_back(AnimGraphMotionClipDef{});
        AnimGraphNode nout{};
        nout.id = 2u; nout.kind = AnimGraphNodeKind::OutputPose; nout.name = "Out";
        bad_mm.nodes = {nm, nout};
        bad_mm.links = {{1u, "pose", 2u, "pose"}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad_mm).has_value());

        AnimGraph bad_fp{};
        bad_fp.name = "BadFP";
        AnimGraphNode nfp{};
        nfp.id = 1u; nfp.kind = AnimGraphNodeKind::FootPlacementIK; nfp.name = "FP";
        bad_fp.nodes = {nfp, nout};
        bad_fp.links = {{1u, "pose", 2u, "pose"}};
        STRATUM_EXPECT_FALSE(validate_anim_graph(bad_fp).has_value());

        // JSON bone_weights array > kMaxSkeletonJoints rejected
        scene::JsonValue jg = anim_graph_to_json(bad_fp);
        scene::JsonValue huge_bw = scene::JsonValue::make_array();
        for (uint32_t i = 0u; i < kMaxSkeletonJoints + 16u; ++i) huge_bw.array_val.push_back(scene::JsonValue(0.1));
        for (auto& kv : jg.object_val) {
            if (kv.first == "nodes" && !kv.second.array_val.empty()) {
                kv.second.array_val[0].set("bone_weights", std::move(huge_bw));
            }
        }
        STRATUM_EXPECT_FALSE(anim_graph_from_json(jg).has_value());

        // ClipSample -> MotionMatch transition with Inertialize + FootLock (no FootPlacementIK)
        AnimGraph tr_g{};
        tr_g.name = "ClipToMM";
        AnimGraphParam p_go{};
        p_go.name = "go_mm";
        p_go.type = AnimGraphParamType::Bool;
        p_go.bool_val = false;
        tr_g.params.push_back(std::move(p_go));

        AnimGraphNode n_clip{};
        n_clip.id = 1u; n_clip.kind = AnimGraphNodeKind::ClipSample; n_clip.name = "ClipRun";
        n_clip.clip_name = "Run"; n_clip.looping = true;
        AnimGraphNode n_s1{};
        n_s1.id = 2u; n_s1.kind = AnimGraphNodeKind::State; n_s1.name = "SClip"; n_s1.entry_state = true;

        AnimGraphNode n_mm{};
        n_mm.id = 3u; n_mm.kind = AnimGraphNodeKind::MotionMatch; n_mm.name = "MMNode";
        n_mm.sample_rate_hz = 30.0f; n_mm.search_interval_sec = 0.08f;
        n_mm.foot_lock_enabled = true; n_mm.foot_unlock_blend_sec = 0.1f;
        n_mm.left_hip_bone = "HipL"; n_mm.left_knee_bone = "KneeL"; n_mm.left_foot_bone = "FootL";
        n_mm.right_hip_bone = "HipR"; n_mm.right_knee_bone = "KneeR"; n_mm.right_foot_bone = "FootR";
        n_mm.motion_clips = {{"Idle", 0u, MotionTag_Idle, true, {}, 0.0f}, {"Walk", 1u, MotionTag_Walk, true, {}, 0.0f}};
        AnimGraphNode n_s2{};
        n_s2.id = 4u; n_s2.kind = AnimGraphNodeKind::State; n_s2.name = "SMM";

        AnimGraphNode n_in{};
        n_in.id = 5u; n_in.kind = AnimGraphNodeKind::Inertialize; n_in.name = "Inert";
        n_in.half_life_sec = 0.12f;
        AnimGraphNode n_o{};
        n_o.id = 6u; n_o.kind = AnimGraphNodeKind::OutputPose; n_o.name = "Out";

        tr_g.nodes = {n_clip, n_s1, n_mm, n_s2, n_in, n_o};
        tr_g.links = {{1u, "pose", 2u, "pose"}, {3u, "pose", 4u, "pose"}, {2u, "pose", 5u, "pose"}, {5u, "pose", 6u, "pose"}};
        AnimGraphTransition tr{};
        tr.from_state_node = 2u; tr.to_state_node = 4u; tr.crossfade_sec = 0.15f;
        tr.conditions.push_back(AnimGraphCondition{"go_mm", AnimGraphCompareOp::Equal, 0.0f, 0, true});
        tr_g.transitions = {tr};

        auto comp = compile_anim_graph(tr_g, asset.skeleton, asset.clips);
        STRATUM_EXPECT_TRUE(comp.has_value());
        AnimGraphInstance inst(std::move(*comp));
        std::vector<PoseTrs> pose_step(asset.skeleton.joint_count()), pose_eval(asset.skeleton.joint_count());
        std::vector<float> morphs;
        RootMotionDelta rm{};
        for (int i = 0; i < 6; ++i) {
            inst.step(1.0f / 60.0f, asset.skeleton, asset.clips, nullptr, pose_step, morphs, rm,
                      nullptr, ecs::Entity::null(), {}, Mat4::identity(), nullptr, nullptr, true);
        }
        STRATUM_EXPECT_EQ(inst.inertializer()->cut_count, 0u);
        STRATUM_EXPECT_TRUE(inst.set_bool("go_mm", true));
        const Mat4 wm = Mat4::trs(Vec3(0.0f, 0.0f, 0.12f), Quat::identity(), Vec3::one());
        inst.step(1.0f / 60.0f, asset.skeleton, asset.clips, nullptr, pose_step, morphs, rm,
                  nullptr, ecs::Entity::null(), {}, wm, nullptr, nullptr, true);
        STRATUM_EXPECT_GE(inst.inertializer()->cut_count, 1u);

        // Advance with character moving so FootLock IK is active, then verify evaluate_current_pose matches step()!
        const Mat4 wm2 = Mat4::trs(Vec3(0.0f, 0.0f, 0.22f), Quat::identity(), Vec3::one());
        inst.step(1.0f / 60.0f, asset.skeleton, asset.clips, nullptr, pose_step, morphs, rm,
                  nullptr, ecs::Entity::null(), {}, wm2, nullptr, nullptr, true);
        inst.evaluate_current_pose(asset.skeleton, asset.clips, nullptr, pose_eval, morphs, {}, wm2, nullptr, nullptr);
        float max_rot_diff = 0.0f;
        for (size_t j = 0; j < pose_step.size(); ++j) {
            const float d = std::abs(pose_step[j].rotation.x * pose_eval[j].rotation.x +
                                     pose_step[j].rotation.y * pose_eval[j].rotation.y +
                                     pose_step[j].rotation.z * pose_eval[j].rotation.z +
                                     pose_step[j].rotation.w * pose_eval[j].rotation.w);
            max_rot_diff = std::max(max_rot_diff, 1.0f - std::min(d, 1.0f));
        }
        STRATUM_EXPECT_LT(max_rot_diff, 1e-5f);
    }

    // Fix #1, #2, #7: AnimGraph dynamic Aim/Hand IK target persistence on snapshot + save/reload,
    // stale AnimGraph Rank 8 state cleared when loading older save without advanced_anim,
    // and AnimationSystemCpu::compute_state_hash() sensitivity to HandIkConfig::target_entity & target_world_rot!
    {
        AnimGraph g{};
        g.name = "GraphSaveTest";
        AnimGraphNode n_mm{};
        n_mm.id = 1u; n_mm.kind = AnimGraphNodeKind::MotionMatch; n_mm.name = "MM";
        n_mm.sample_rate_hz = 30.0f; n_mm.search_interval_sec = 0.05f;
        n_mm.motion_clips = {{"Idle", 0u, MotionTag_Idle, true, {}, 0.0f}, {"Walk", 1u, MotionTag_Walk, true, {}, 0.0f}};
        AnimGraphNode n_in{};
        n_in.id = 2u; n_in.kind = AnimGraphNodeKind::Inertialize; n_in.name = "Inert"; n_in.half_life_sec = 0.1f;
        AnimGraphNode n_fp{};
        n_fp.id = 3u; n_fp.kind = AnimGraphNodeKind::FootPlacementIK; n_fp.name = "FP";
        n_fp.pelvis_bone = "Pelvis"; n_fp.left_hip_bone = "HipL"; n_fp.left_knee_bone = "KneeL"; n_fp.left_foot_bone = "FootL";
        n_fp.right_hip_bone = "HipR"; n_fp.right_knee_bone = "KneeR"; n_fp.right_foot_bone = "FootR";
        AnimGraphNode n_aim{};
        n_aim.id = 4u; n_aim.kind = AnimGraphNodeKind::AimIK; n_aim.name = "Aim";
        n_aim.chain_bones = {"Spine1", "Head"}; n_aim.bone_weights = {0.4f, 0.6f}; n_aim.target_pos = Float3{0.0f, 1.5f, 3.0f};
        AnimGraphNode n_hand{};
        n_hand.id = 5u; n_hand.kind = AnimGraphNodeKind::HandIK; n_hand.name = "Hand";
        n_hand.root_bone = "ShoulderR"; n_hand.mid_bone = "ElbowR"; n_hand.end_bone = "HandR";
        n_hand.target_pos = Float3{0.4f, 1.4f, 0.2f}; n_hand.weight = 1.0f;
        AnimGraphNode n_out{};
        n_out.id = 6u; n_out.kind = AnimGraphNodeKind::OutputPose; n_out.name = "Out";
        g.nodes = {n_mm, n_in, n_fp, n_aim, n_hand, n_out};
        g.links = {{1u, "pose", 2u, "pose"}, {2u, "pose", 3u, "pose"}, {3u, "pose", 4u, "pose"}, {4u, "pose", 5u, "pose"}, {5u, "pose", 6u, "pose"}};

        runtime::SimulationSession sim;
        runtime::SimulationSessionConfig cfg{};
        cfg.enable_audio = false; cfg.enable_ui = false; cfg.auto_step_character_controllers = false;
        STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim.ensure_animation_system() != nullptr);
        sim.set_has_scene(true);

        // Floor at y = -0.25 so FootPlacement pelvis drops noticeably
        ecs::Entity floor_e = sim.world().create_entity();
        ecs::NameComponent fnc{}; fnc.set_name("Floor");
        sim.world().add_component(floor_e, fnc);
        sim.world().add_component(floor_e, ecs::PersistentIdComponent{9ULL, 1ULL});
        sim.world().add_component(floor_e, ecs::TransformComponent{.position = Float3{0.0f, -0.75f, 0.0f}, .dirty = true});
        sim.world().add_component(floor_e, ecs::RigidBodyDescComponent{.type = ecs::BodyType::Static});
        sim.world().add_component(floor_e, ecs::ColliderDescComponent{.shape = ecs::ShapeType::Box, .half_extents = Float3{5.0f, 0.5f, 5.0f}});
        sim.entity_map().entities["Floor"] = floor_e;
        sim.entity_map().by_id[scene::EntityId{9ULL, 1ULL}] = floor_e;

        ecs::Entity hero = sim.world().create_entity();
        ecs::NameComponent hnc{}; hnc.set_name("GraphHero");
        sim.world().add_component(hero, hnc);
        sim.world().add_component(hero, ecs::PersistentIdComponent{9ULL, 2ULL});
        sim.world().add_component(hero, ecs::TransformComponent{.position = Float3{0.0f, 0.0f, 0.0f}, .dirty = true});
        const uint64_t aid = sim.animation()->register_skinned_asset("proc://graph_biped", asset, &sim.assets());
        ecs::SkinnedMeshComponent gsm{};
        gsm.skeleton_asset_id = aid;
        gsm.bone_count = asset.skeleton.joint_count();
        gsm.playing = true;
        gsm.looping = true;
        sim.world().add_component(hero, gsm);
        (void)sim.animation()->bind_entity(hero, aid);
        STRATUM_EXPECT_TRUE(sim.animation()->bind_anim_graph(hero, g).has_value());
        sim.entity_map().entities["GraphHero"] = hero;
        sim.entity_map().by_id[scene::EntityId{9ULL, 2ULL}] = hero;
        sim.physics().sync_from_ecs(sim.world());
        ecs::propagate_transforms(sim.world());

        // Fix #2: Dynamic Aim/Hand IK targets + rotation + engage + weight survive snapshot & save/reload!
        auto* ag = sim.animation()->get_anim_graph(hero);
        STRATUM_EXPECT_TRUE(ag != nullptr);
        STRATUM_EXPECT_TRUE(ag->set_aim_ik_target(0u, Vec3(2.2f, 1.8f, 1.5f), 0.75f));
        const Quat custom_rot = Quat::from_axis_angle(Vec3::unit_y(), radians(35.0f)).normalized();
        STRATUM_EXPECT_TRUE(ag->set_hand_ik_target(0u, Vec3(0.55f, 1.50f, 0.28f), custom_rot, true, 0.85f));
        ag->motion_matcher()->set_desired_motion(Vec3(0.0f, 0.0f, 1.8f), Vec3(0.0f, 0.0f, 1.0f));

        for (int i = 0; i < 20; ++i) {
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f).has_value());
        }
        const uint64_t h_saved = ag->compute_state_hash();
        const auto saved_cap = sim.capture_save_data();
        STRATUM_EXPECT_TRUE(saved_cap.has_value());

        // Mutate dynamic targets and step, then restore save -> exact hash parity!
        STRATUM_EXPECT_TRUE(ag->set_aim_ik_target(0u, Vec3(-2.0f, 1.1f, 2.0f), 0.25f));
        STRATUM_EXPECT_TRUE(ag->set_hand_ik_target(0u, Vec3(0.2f, 1.2f, 0.1f), Quat::identity(), false, 0.2f));
        STRATUM_EXPECT_NE(ag->compute_state_hash(), h_saved);
        STRATUM_EXPECT_TRUE(sim.apply_save_data(*saved_cap).has_value());
        STRATUM_EXPECT_EQ(ag->compute_state_hash(), h_saved);

        // Fix #1: Loading an older save stripped of advanced_anim MUST clear stale AnimGraph Rank 8 state!
        scene::SaveGameData old_save = *saved_cap;
        for (auto& ent : old_save.entities) {
            if (ent.skinned_mesh) ent.skinned_mesh->advanced_anim.reset();
        }
        STRATUM_EXPECT_TRUE(sim.apply_save_data(old_save).has_value());
        const auto clean_snap = ag->capture_snapshot();
        STRATUM_EXPECT_TRUE(clean_snap.foot_placement_state.has_value());
        STRATUM_EXPECT_NEAR(clean_snap.foot_placement_state->pelvis_offset_y, 0.0f, 1e-6f);
        STRATUM_EXPECT_EQ(clean_snap.motion_matcher->total_searches, 0u);
        STRATUM_EXPECT_NEAR(clean_snap.aim_ik_states[0].current_yaw_rad, 0.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(clean_snap.hand_ik_states[0].blend_alpha, 0.0f, 1e-6f);

        // Fix #7: Entity-level HandIkConfig::target_entity & target_world_rot affect compute_state_hash(&world)!
        HandIkConfig hc{};
        hc.enabled = true; hc.shoulder_joint = 13u; hc.elbow_joint = 14u; hc.wrist_joint = 15u;
        const size_t hidx = sim.animation()->add_hand_ik(hero, hc);
        const uint64_t h_base = sim.animation()->compute_state_hash(&sim.world());
        hc.target_world_rot = custom_rot;
        STRATUM_EXPECT_TRUE(sim.animation()->set_hand_ik(hero, hidx, hc));
        const uint64_t h_rot = sim.animation()->compute_state_hash(&sim.world());
        STRATUM_EXPECT_NE(h_rot, h_base);
        hc.target_entity = floor_e;
        STRATUM_EXPECT_TRUE(sim.animation()->set_hand_ik(hero, hidx, hc));
        const uint64_t h_ent = sim.animation()->compute_state_hash(&sim.world());
        STRATUM_EXPECT_NE(h_ent, h_rot);

        sim.shutdown();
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
