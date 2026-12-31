#include "stratum/animation/animation_cpu.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/motion_warping.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::animation;

[[nodiscard]] float yaw_of(Quat q) noexcept {
    const Vec3 fwd = q.normalized().rotate(Vec3(0.0f, 0.0f, 1.0f));
    return std::atan2(fwd.x, fwd.z);
}

[[nodiscard]] float angle_diff_deg(float a_rad, float b_rad) noexcept {
    const float d = std::remainder(a_rad - b_rad, kTwoPi);
    return std::abs(degrees(d));
}

void finalize_skeleton_ibms(Skeleton& skel) {
    std::vector<PoseTrs> rest(skel.joint_count());
    skel.fill_rest_pose(rest);
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, rest, globals);
    for (uint32_t i = 0u; i < skel.joint_count(); ++i) {
        skel.joints[i].inverse_bind_matrix = globals[i].inverse();
    }
}

SkinnedMeshAsset build_warp_test_character_asset(float clip_dur, Vec3 total_disp, float arc_y) {
    SkinnedMeshAsset asset{};
    asset.skeleton.name = "WarpTestHero";
    auto add = [&](const char* name, int32_t parent, Vec3 lp) -> int32_t {
        Joint j{};
        j.name = name;
        j.parent_index = parent;
        j.rest_pos = lp.to_float3();
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const int32_t idx = static_cast<int32_t>(asset.skeleton.joints.size());
        asset.skeleton.joints.push_back(std::move(j));
        return idx;
    };

    const int32_t root   = add("Root",      -1,     Vec3(0.0f, 0.0f, 0.0f));
    const int32_t pelvis = add("Pelvis",    root,   Vec3(0.0f, 0.95f, 0.0f));
    const int32_t spine  = add("Spine",     pelvis, Vec3(0.0f, 0.35f, 0.0f));
    (void)                 add("Head",      spine,  Vec3(0.0f, 0.35f, 0.0f));
    const int32_t sh_r   = add("ShoulderR", spine,  Vec3(0.20f, 0.25f, 0.0f));
    const int32_t el_r   = add("ElbowR",    sh_r,   Vec3(0.00f, 0.00f, 0.38f));
    (void)                 add("HandR",     el_r,   Vec3(0.00f, 0.00f, 0.36f));
    finalize_skeleton_ibms(asset.skeleton);

    AnimationClip clip{};
    clip.name = "WarpAction";
    clip.duration_sec = clip_dur;
    JointTrack root_tr{};
    root_tr.joint_index = static_cast<uint32_t>(root);
    constexpr uint32_t kSamples = 21u;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1u);
        const float t = u * clip_dur;
        const Vec3 p(
            total_disp.x * u,
            total_disp.y * u + arc_y * std::sin(u * kPi),
            total_disp.z * u);
        root_tr.positions.push_back({t, p.to_float3(), {}, {}});
        root_tr.rotations.push_back({t, Quat::identity(), {}, {}});
    }
    clip.tracks.push_back(std::move(root_tr));
    clip.sort_and_finalize();
    asset.clips.push_back(std::move(clip));
    return asset;
}

Vec3 joint_world_pos(const Skeleton& skel,
                     std::span<const PoseTrs> local_pose,
                     const Mat4& entity_wm,
                     const char* joint_name) {
    const int32_t idx = skel.find_joint(joint_name);
    if (idx < 0) return Vec3::zero();
    std::vector<Mat4> globals(skel.joint_count(), Mat4::identity());
    compute_global_transforms(skel, local_pose, globals);
    const Mat4 jm = entity_wm * globals[static_cast<size_t>(idx)];
    return Vec3(jm.cols[3].x, jm.cols[3].y, jm.cols[3].z);
}

void write_u64_le_at(std::vector<uint8_t>& buf, size_t off, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        buf[off + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

void recompute_binary_save_checksum(std::vector<uint8_t>& bytes, const scene::SaveHeader& hdr) noexcept {
    scene::SaveHeader h = hdr;
    h.payload_bytes = static_cast<uint64_t>(bytes.size() - scene::kSaveHeaderBytes);
    const uint64_t crc = scene::compute_save_checksum(
        h, std::span<const uint8_t>(bytes.data() + scene::kSaveHeaderBytes,
                                    bytes.size() - scene::kSaveHeaderBytes));
    // Header layout: magic[4] + version(4) + scene_hash(8) + payload_bytes(8) + checksum(8) + timestamp(8)
    write_u64_le_at(bytes, 16u, h.payload_bytes);
    write_u64_le_at(bytes, 24u, crc);
}

// -----------------------------------------------------------------------------
// Test 1: Exact Endpoint Convergence (< 1mm, < 0.5 deg) across 0.5x..2.0x,
//         all Translation/Rotation modes, 180-deg behind-target singularity,
//         clamps, and zero-motion / NaN delta resilience.
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_convergence_all_modes_and_180_singularity) {
    constexpr float kClipDur = 0.5f;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr int kSteps = 30;
    const SkinnedMeshAsset asset = build_warp_test_character_asset(kClipDur, Vec3(0.0f, 0.0f, 2.0f), 0.35f);
    const SkinnedMeshAsset vault_asset = build_warp_test_character_asset(kClipDur, Vec3(0.0f, 1.0f, 2.0f), 0.0f);

    RootMotionConfig rm_cfg{};
    rm_cfg.enabled = true;
    rm_cfg.root_joint_index = 0u;
    rm_cfg.extract_xz = true;
    rm_cfg.extract_y = true;
    rm_cfg.extract_yaw = true;

    const float approach_scales[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    const WarpTranslationMode tmodes[3] = {
        WarpTranslationMode::UniformScale,
        WarpTranslationMode::AdditiveOffset,
        WarpTranslationMode::SkewToTarget
    };

    // 1a. Verify < 1mm pos error and < 0.5 deg yaw error across 0.5x..2.0x and all 3 translation modes
    for (WarpTranslationMode tm : tmodes) {
        for (float mult : approach_scales) {
            MotionWarpTrack track{};
            track.name = "ConvTest";
            track.clip_duration_sec = kClipDur;
            MotionWarpWindow w{};
            w.name = "W0";
            w.target_name = "T0";
            w.start_time_sec = 0.0f;
            w.end_time_sec = kClipDur;
            w.translation_mode = tm;
            w.rotation_mode = WarpRotationMode::ShortestArc;
            w.max_translation_scale = 3.0f;
            w.max_warp_distance = 10.0f;
            w.enable_collision_adjust = false;
            track.windows.push_back(w);

            MotionWarpInstance warper{};
            STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());

            const float dist = 2.0f * mult;
            const Vec3 target_pos(
                dist * 0.35f,
                (tm == WarpTranslationMode::SkewToTarget) ? (0.8f * mult) : 0.0f,
                dist * 0.9367f);
            const Quat target_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(62.0f)).normalized();

            MotionWarpTarget mt{};
            mt.name = "T0";
            mt.position = target_pos.to_float3();
            mt.rotation = target_rot;
            STRATUM_EXPECT_TRUE(warper.set_target(mt));

            const SkinnedMeshAsset& use_asset = (tm == WarpTranslationMode::SkewToTarget) ? vault_asset : asset;
            Vec3 pos = Vec3::zero();
            Quat rot = Quat::identity();
            MotionWarpStepResult last_res{};
            for (int i = 0; i < kSteps; ++i) {
                const float t0 = static_cast<float>(i) * kDt;
                const float t1 = static_cast<float>(i + 1) * kDt;
                last_res = warper.step_with_clip(
                    use_asset.clips[0], use_asset.skeleton, rm_cfg, t0, t1, pos, rot);
                pos = pos + last_res.world_delta_pos;
                rot = (last_res.world_delta_rot * rot).normalized();
            }

            const float pos_err = length(pos - target_pos);
            const float yaw_err = angle_diff_deg(yaw_of(rot), yaw_of(target_rot));
            STRATUM_EXPECT_TRUE(last_res.status == WarpEvaluationStatus::Completed);
            STRATUM_EXPECT_TRUE(pos_err < 0.001f); // < 1mm!
            STRATUM_EXPECT_TRUE(yaw_err < 0.5f);   // < 0.5 deg!
        }
    }

    // 1b. SkewToTarget with ignore_y_axis=true preserves authored vertical jump arc while hitting exact XZ!
    {
        MotionWarpTrack track{};
        track.name = "IgnoreYTest";
        track.clip_duration_sec = kClipDur;
        MotionWarpWindow w{};
        w.name = "W0";
        w.target_name = "T0";
        w.start_time_sec = 0.0f;
        w.end_time_sec = kClipDur;
        w.translation_mode = WarpTranslationMode::SkewToTarget;
        w.rotation_mode = WarpRotationMode::FaceTargetYaw;
        w.ignore_y_axis = true;
        w.max_translation_scale = 3.0f;
        w.max_warp_distance = 10.0f;
        w.enable_collision_adjust = false;
        track.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());
        MotionWarpTarget mt{};
        mt.name = "T0";
        mt.position = Float3{1.5f, 4.0f, 3.0f}; // Y=4.0 MUST be ignored!
        mt.has_facing_pos = true;
        mt.facing_pos = Float3{2.5f, 0.0f, 5.0f};
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        Vec3 pos = Vec3::zero();
        Quat rot = Quat::identity();
        float peak_y = 0.0f;
        for (int i = 0; i < kSteps; ++i) {
            const float t0 = static_cast<float>(i) * kDt;
            const float t1 = static_cast<float>(i + 1) * kDt;
            const auto r = warper.step_with_clip(asset.clips[0], asset.skeleton, rm_cfg, t0, t1, pos, rot);
            pos = pos + r.world_delta_pos;
            rot = (r.world_delta_rot * rot).normalized();
            peak_y = std::max(peak_y, pos.y);
        }
        const float xz_err = std::hypot(pos.x - 1.5f, pos.z - 3.0f);
        STRATUM_EXPECT_TRUE(xz_err < 0.001f);
        STRATUM_EXPECT_TRUE(std::abs(pos.y) < 0.002f);         // Returned to Y=0 like authored arc
        STRATUM_EXPECT_TRUE(std::abs(peak_y - 0.35f) < 0.02f); // Preserved authored arc_y=0.35m!
    }

    // 1c. FaceTargetYaw + ShortestArc 180-deg directly behind target singularity check!
    {
        const Vec3 behind_targets[3] = {
            Vec3(0.0f, 0.0f, -2.5f),     // Exact 180.0 deg directly behind!
            Vec3(-0.22f, 0.0f, -2.5f),   // Rear-left (-175 deg)
            Vec3( 0.22f, 0.0f, -2.5f),   // Rear-right (+175 deg)
        };
        for (const Vec3& bt : behind_targets) {
            MotionWarpTrack track{};
            track.name = "Behind180";
            track.clip_duration_sec = kClipDur;
            MotionWarpWindow w{};
            w.name = "Turn180";
            w.target_name = "Behind";
            w.start_time_sec = 0.0f;
            w.end_time_sec = kClipDur;
            w.translation_mode = WarpTranslationMode::UniformScale;
            w.rotation_mode = WarpRotationMode::FaceTargetYaw;
            w.max_translation_scale = 3.0f;
            w.max_warp_distance = 10.0f;
            w.enable_collision_adjust = false;
            track.windows.push_back(w);

            MotionWarpInstance warper{};
            STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());
            MotionWarpTarget mt{};
            mt.name = "Behind";
            mt.position = bt.to_float3();
            mt.has_facing_pos = true;
            mt.facing_pos = (bt + normalize(bt) * 1.0f).to_float3();
            STRATUM_EXPECT_TRUE(warper.set_target(mt));

            Vec3 pos = Vec3::zero();
            Quat rot = Quat::identity(); // Facing +Z (0 deg)
            for (int i = 0; i < kSteps; ++i) {
                const float t0 = static_cast<float>(i) * kDt;
                const float t1 = static_cast<float>(i + 1) * kDt;
                const auto r = warper.step_with_clip(asset.clips[0], asset.skeleton, rm_cfg, t0, t1, pos, rot);
                STRATUM_EXPECT_TRUE(std::isfinite(r.world_delta_pos.x) && std::isfinite(r.world_delta_rot.w));
                pos = pos + r.world_delta_pos;
                rot = (r.world_delta_rot * rot).normalized();
            }
            const float expected_yaw = std::atan2(bt.x, bt.z);
            STRATUM_EXPECT_TRUE(length(pos - bt) < 0.001f);
            STRATUM_EXPECT_TRUE(angle_diff_deg(yaw_of(rot), expected_yaw) < 0.5f);
        }
    }

    // 1d. max_warp_distance & max_translation_scale clamp enforcement
    {
        MotionWarpTrack track{};
        track.name = "ClampTest";
        track.clip_duration_sec = kClipDur;
        MotionWarpWindow w{};
        w.name = "Clamped";
        w.target_name = "Far";
        w.start_time_sec = 0.0f;
        w.end_time_sec = kClipDur;
        w.translation_mode = WarpTranslationMode::UniformScale;
        w.rotation_mode = WarpRotationMode::None;
        w.max_translation_scale = 1.5f;
        w.max_warp_distance = 4.0f;
        w.enable_collision_adjust = false;
        track.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());
        MotionWarpTarget mt{};
        mt.name = "Far";
        mt.position = Float3{0.0f, 0.0f, 25.0f}; // Way beyond max_warp_distance=4.0m
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        const SkinnedMeshAsset flat_asset = build_warp_test_character_asset(kClipDur, Vec3(0.0f, 0.0f, 2.0f), 0.0f);
        Vec3 pos = Vec3::zero();
        Quat rot = Quat::identity();
        bool saw_clamped = false;
        for (int i = 0; i < kSteps; ++i) {
            const auto r = warper.step_with_clip(
                flat_asset.clips[0], flat_asset.skeleton, rm_cfg,
                static_cast<float>(i) * kDt, static_cast<float>(i + 1) * kDt, pos, rot);
            saw_clamped = saw_clamped || r.clamped;
            pos = pos + r.world_delta_pos;
        }
        STRATUM_EXPECT_TRUE(saw_clamped);
        STRATUM_EXPECT_TRUE(pos.z <= 3.01f);
        STRATUM_EXPECT_TRUE(length(pos) <= 4.01f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// -----------------------------------------------------------------------------
// Test 2: Live Moving Enemy Target Tracking Mid-Window (< 1mm strike offset)
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_live_moving_entity_target_tracking) {
    ecs::World world{};
    const ecs::Entity enemy = world.create_entity();
    world.add_component(enemy, ecs::TransformComponent{
        .position = {0.0f, 0.0f, 3.0f},
        .rotation = Quat::identity(),
        .dirty = true
    });

    constexpr float kClipDur = 0.5f;
    constexpr float kDt = 1.0f / 60.0f;
    constexpr int kSteps = 30;
    const SkinnedMeshAsset asset = build_warp_test_character_asset(kClipDur, Vec3(0.0f, 0.0f, 2.0f), 0.0f);
    RootMotionConfig rm_cfg{};
    rm_cfg.enabled = true;
    rm_cfg.root_joint_index = 0u;
    rm_cfg.extract_xz = true;
    rm_cfg.extract_y = false;
    rm_cfg.extract_yaw = true;

    MotionWarpTrack track{};
    track.name = "MovingGapCloser";
    track.clip_duration_sec = kClipDur;
    MotionWarpWindow w{};
    w.name = "StrikeWarp";
    w.target_name = "MovingEnemy";
    w.start_time_sec = 0.0f;
    w.end_time_sec = kClipDur;
    w.translation_mode = WarpTranslationMode::UniformScale;
    w.rotation_mode = WarpRotationMode::FaceTargetYaw;
    w.ignore_y_axis = true;
    w.max_translation_scale = 3.5f;
    w.max_warp_distance = 10.0f;
    w.enable_collision_adjust = false;
    track.windows.push_back(w);

    MotionWarpInstance warper{};
    STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());

    constexpr float kStrikeDist = 1.25f;
    MotionWarpTarget mt{};
    mt.name = "MovingEnemy";
    mt.follow_entity = enemy;
    mt.use_approach_offset = true;
    mt.approach_distance = kStrikeDist;
    STRATUM_EXPECT_TRUE(warper.set_target(mt));

    Vec3 attacker_pos(0.0f, 0.0f, 0.0f);
    Quat attacker_rot = Quat::identity();

    for (int i = 0; i < kSteps; ++i) {
        const float t_next = static_cast<float>(i + 1) * kDt;
        if (auto* etf = world.get<ecs::TransformComponent>(enemy)) {
            etf->position.x = 2.1f * t_next + 0.35f * std::sin(t_next * 4.0f);
            etf->position.z = 3.0f + 1.2f * t_next;
            etf->dirty = true;
        }

        const auto res = warper.step_with_clip(
            asset.clips[0], asset.skeleton, rm_cfg,
            static_cast<float>(i) * kDt, t_next,
            attacker_pos, attacker_rot, &world, nullptr);
        attacker_pos = attacker_pos + res.world_delta_pos;
        attacker_rot = (res.world_delta_rot * attacker_rot).normalized();
    }

    const Vec3 final_enemy_pos(world.get<ecs::TransformComponent>(enemy)->position);
    const Vec3 to_enemy = final_enemy_pos - attacker_pos;
    const float final_dist = std::hypot(to_enemy.x, to_enemy.z);
    const float expected_yaw = std::atan2(to_enemy.x, to_enemy.z);
    STRATUM_EXPECT_TRUE(std::abs(final_dist - kStrikeDist) < 0.001f); // < 1mm strike offset accuracy!
    STRATUM_EXPECT_TRUE(angle_diff_deg(yaw_of(attacker_rot), expected_yaw) < 0.5f);
}

// -----------------------------------------------------------------------------
// Test 3: PhysicsWorld Collision-Aware Ledge Snap, Wall Slide/Clamp, & Obstructed Abort
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_physics_collision_ledge_snap_wall_slide_and_obstructed_abort) {
    physics::PhysicsWorld physics{};

    // Ground plane Y=0
    {
        physics::BodyDesc bd{};
        bd.type = ecs::BodyType::Static;
        bd.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)physics.create_body(bd);
    }
    // Raised Ledge #1 (clear): top surface at exact Y = 1.00m
    {
        physics::BodyDesc bd{};
        bd.type = ecs::BodyType::Static;
        bd.position = Vec3(0.0f, 0.50f, 2.50f);
        bd.collider = physics::ColliderShape::box(Vec3(1.50f, 0.50f, 1.00f));
        (void)physics.create_body(bd);
    }
    // Solid blocking wall at X in [5.7, 6.3]
    {
        physics::BodyDesc bd{};
        bd.type = ecs::BodyType::Static;
        bd.position = Vec3(6.0f, 1.50f, 0.0f);
        bd.collider = physics::ColliderShape::box(Vec3(0.30f, 1.50f, 3.00f));
        (void)physics.create_body(bd);
    }
    // Raised Ledge #2 with low ceiling overhang blocking vault
    {
        physics::BodyDesc bd{};
        bd.type = ecs::BodyType::Static;
        bd.position = Vec3(-6.0f, 0.50f, 2.50f);
        bd.collider = physics::ColliderShape::box(Vec3(1.50f, 0.50f, 1.00f));
        (void)physics.create_body(bd);

        physics::BodyDesc ceil_bd{};
        ceil_bd.type = ecs::BodyType::Static;
        ceil_bd.position = Vec3(-6.0f, 2.15f, 1.80f);
        ceil_bd.collider = physics::ColliderShape::box(Vec3(2.0f, 0.25f, 2.0f));
        (void)physics.create_body(ceil_bd);
    }

    MotionWarpCollisionConfig cfg{};
    cfg.capsule_radius = 0.35f;
    cfg.capsule_half_height = 0.55f;
    cfg.capsule_center_y_offset = 0.90f;

    // 3a. Ledge snap onto raised Ledge #1 top (exact Y = 1.00m)
    {
        cfg.require_walkable_surface = true;
        const auto res = adjust_warp_target_with_physics(
            physics, Vec3(0.0f, 0.0f, 1.0f), Vec3(0.0f, 0.65f, 2.30f), cfg,
            true /*snap_to_surface*/, true /*allow_step_up_sweep*/);
        STRATUM_EXPECT_TRUE(res.safe_to_warp);
        STRATUM_EXPECT_TRUE(res.status == WarpCollisionAdjustment::SnappedToSurface);
        STRATUM_EXPECT_NEAR(res.adjusted_target.y, 1.0f, 0.002f);
    }

    // 3b. Head-on wall clamp (stops cleanly before wall at X <= 5.7 - 0.35 = 5.35m, zero penetration!)
    {
        cfg.require_walkable_surface = false;
        const auto res = adjust_warp_target_with_physics(
            physics, Vec3(3.5f, 0.0f, 0.0f), Vec3(7.5f, 0.0f, 0.0f), cfg,
            false, false);
        STRATUM_EXPECT_TRUE(res.safe_to_warp);
        STRATUM_EXPECT_TRUE(res.status == WarpCollisionAdjustment::ClampedBeforeObstacle);
        STRATUM_EXPECT_TRUE(res.adjusted_target.x <= 5.36f);
        STRATUM_EXPECT_TRUE(res.adjusted_target.x >= 5.0f);
    }

    // 3c. Diagonal wall slide (slides smoothly along Z on the wall's -X face!)
    {
        cfg.require_walkable_surface = false;
        const auto res = adjust_warp_target_with_physics(
            physics, Vec3(4.2f, 0.0f, -1.0f), Vec3(7.0f, 0.0f, 1.5f), cfg,
            false, false);
        STRATUM_EXPECT_TRUE(res.safe_to_warp);
        STRATUM_EXPECT_TRUE(res.status == WarpCollisionAdjustment::SlidAlongWall);
        STRATUM_EXPECT_TRUE(res.adjusted_target.x <= 5.36f);
        STRATUM_EXPECT_TRUE(res.adjusted_target.z > 0.5f);
    }

    // 3d. Obstructed target inside solid wall -> safe abort, zero clipping!
    {
        MotionWarpTrack track{};
        track.name = "ObstructAbort";
        track.clip_duration_sec = 0.4f;
        MotionWarpWindow w{};
        w.name = "W0";
        w.target_name = "InWall";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.4f;
        w.translation_mode = WarpTranslationMode::AdditiveOffset;
        w.rotation_mode = WarpRotationMode::None;
        w.enable_collision_adjust = true;
        w.abort_on_obstruction = true;
        track.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(track).has_value());
        MotionWarpTarget mt{};
        mt.name = "InWall";
        mt.position = Float3{5.95f, 0.0f, 0.0f};
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        MotionWarpStepInput in{};
        in.prev_time_sec = 0.0f;
        in.curr_time_sec = 1.0f / 60.0f;
        in.character_world_pos = Vec3(5.30f, 0.0f, 0.0f);
        in.physics = &physics;
        in.collision_cfg = &cfg;
        const auto sres = warper.step(in);
        STRATUM_EXPECT_TRUE(sres.status == WarpEvaluationStatus::Obstructed);
        STRATUM_EXPECT_TRUE(sres.collision_status == WarpCollisionAdjustment::Obstructed);
        STRATUM_EXPECT_NEAR(length(sres.world_delta_pos), 0.0f, 1e-6f);
        STRATUM_EXPECT_EQ(warper.state().obstructed_warps, 1u);
    }

    // 3e. Low ceiling above Ledge #2 -> Obstructed safe abort!
    {
        cfg.require_walkable_surface = true;
        const auto res = adjust_warp_target_with_physics(
            physics, Vec3(-6.0f, 0.0f, 1.0f), Vec3(-6.0f, 0.9f, 2.30f), cfg,
            true /*snap_to_surface*/, true /*allow_step_up_sweep*/);
        STRATUM_EXPECT_FALSE(res.safe_to_warp);
        STRATUM_EXPECT_TRUE(res.status == WarpCollisionAdjustment::Obstructed);
    }
}

// -----------------------------------------------------------------------------
// Test 4: Synced Paired Animation Co-Alignment (< 1mm relative error) & Wall Abort
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_synced_paired_animation_coalignment_and_obstruction) {
    physics::PhysicsWorld physics{};
    {
        physics::BodyDesc floor{};
        floor.type = ecs::BodyType::Static;
        floor.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)physics.create_body(floor);
    }

    PairedSyncController ctrl{};
    PairedSyncDesc desc{};
    desc.interaction_name = "ParryRiposte";
    desc.initiator_local_offset = Float3{0.0f, 0.0f, -0.60f};
    desc.initiator_local_rot = Quat::identity();
    desc.responder_local_offset = Float3{0.0f, 0.0f, 0.60f};
    desc.responder_local_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), kPi).normalized();
    desc.align_start_sec = 0.0f;
    desc.align_end_sec = 0.30f;
    desc.total_duration_sec = 0.60f;
    desc.initiator_share = 0.5f;
    desc.check_collision = true;

    Vec3 p_init(-1.4f, 0.0f, -0.5f);
    Quat r_init = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(-115.0f)).normalized();
    Vec3 p_resp(1.1f, 0.0f, 0.9f);
    Quat r_resp = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(42.0f)).normalized();

    STRATUM_EXPECT_TRUE(ctrl.begin(desc, p_init, r_init, p_resp, r_resp, &physics));
    const uint64_t initial_hash = ctrl.compute_state_hash();

    constexpr float kDt = 1.0f / 60.0f;
    PairedSyncStepResult align_res{};
    for (int i = 0; i < 18; ++i) {
        align_res = ctrl.step(kDt, p_init, r_init, p_resp, r_resp);
        p_init = p_init + align_res.initiator_step.world_delta_pos;
        r_init = (align_res.initiator_step.world_delta_rot * r_init).normalized();
        p_resp = p_resp + align_res.responder_step.world_delta_pos;
        r_resp = (align_res.responder_step.world_delta_rot * r_resp).normalized();
    }

    STRATUM_EXPECT_TRUE(align_res.aligned);
    STRATUM_EXPECT_TRUE(align_res.relative_pos_error_m < 0.001f); // < 1mm!
    STRATUM_EXPECT_TRUE(align_res.relative_yaw_error_deg < 0.5f); // < 0.5 deg!
    STRATUM_EXPECT_NEAR(length(p_resp - p_init), 1.20f, 0.001f);

    PairedSyncController ctrl_copy{};
    ctrl_copy.restore_state(ctrl.state());
    STRATUM_EXPECT_EQ(ctrl_copy.compute_state_hash(), ctrl.compute_state_hash());
    STRATUM_EXPECT_TRUE(ctrl.compute_state_hash() != initial_hash);

    // Place a solid wall intersecting responder sync target -> paired sync MUST safely refuse!
    {
        physics::BodyDesc wall{};
        wall.type = ecs::BodyType::Static;
        wall.position = Vec3(0.4f, 1.0f, 0.4f);
        wall.collider = physics::ColliderShape::box(Vec3(0.4f, 1.5f, 2.0f));
        (void)physics.create_body(wall);
    }
    PairedSyncController blocked_ctrl{};
    STRATUM_EXPECT_FALSE(blocked_ctrl.begin(desc, Vec3(-0.8f, 0.0f, 0.0f), Quat::identity(),
                                            Vec3(0.9f, 0.0f, 0.4f), Quat::identity(), &physics));
    STRATUM_EXPECT_TRUE(blocked_ctrl.state().collision_status == WarpCollisionAdjustment::Obstructed);
}

// -----------------------------------------------------------------------------
// Test 5: Contextual Interactions (LedgeVault + WorldInteractable + Melee) + ControlRig Hand IK
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_contextual_interactions_and_control_rig_hand_ik_chain) {
    physics::PhysicsWorld physics{};
    {
        physics::BodyDesc floor{};
        floor.type = ecs::BodyType::Static;
        floor.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)physics.create_body(floor);

        // Ledge top at Y = 0.85m
        physics::BodyDesc ledge{};
        ledge.type = ecs::BodyType::Static;
        ledge.position = Vec3(0.0f, 0.425f, 2.20f);
        ledge.collider = physics::ColliderShape::box(Vec3(1.5f, 0.425f, 1.0f));
        (void)physics.create_body(ledge);
    }

    const SkinnedMeshAsset asset = build_warp_test_character_asset(0.5f, Vec3(0.0f, 0.8f, 1.4f), 0.0f);
    ControlRigGraph cr_graph{};
    cr_graph.name = "HeroInteractRig";
    {
        ControlRigNode n{};
        n.id = 1u;
        n.kind = ControlRigNodeKind::TwoBoneIK;
        n.name = "RightHandContact";
        n.weight = 1.0f;
        n.root_bone = "ShoulderR";
        n.mid_bone = "ElbowR";
        n.end_bone = "HandR";
        n.target_pos = Float3{0.2f, 1.5f, 0.6f};
        n.target_in_world_space = true;
        n.soft_extension_start = 0.99f;
        n.max_extension_ratio = 0.999f;
        cr_graph.nodes.push_back(std::move(n));
    }
    auto compiled_cr = compile_control_rig(cr_graph, asset.skeleton);
    STRATUM_EXPECT_TRUE(compiled_cr.has_value());
    ControlRigInstance rig(std::move(*compiled_cr));

    // 5a. Ledge Vault -> PhysicsWorld snap + MotionWarp + ControlRig HandR contact
    {
        LedgeVaultRequest req{};
        req.character_pos = Vec3(0.0f, 0.0f, 0.6f);
        req.character_rot = Quat::identity();
        req.ledge_anchor_pos = Vec3(0.0f, 0.70f, 1.25f);
        req.ledge_outward_normal = Vec3(0.0f, 0.0f, -1.0f);
        req.landing_inset_m = 0.50f;
        req.hand_lip_height_offset = 0.02f;
        req.hand_lateral_offset = 0.20f;
        req.hand_ik_node_name = "RightHandContact";

        const auto plan = ContextualInteractionSolver::prepare_ledge_vault(req, &physics);
        STRATUM_EXPECT_TRUE(plan.valid);
        STRATUM_EXPECT_TRUE(plan.collision.status == WarpCollisionAdjustment::SnappedToSurface);
        STRATUM_EXPECT_NEAR(plan.warp_target.position.y, 0.85f, 0.002f);

        MotionWarpTrack tr{};
        tr.name = "VaultTrack";
        tr.clip_duration_sec = 0.5f;
        tr.windows.push_back(plan.recommended_window);
        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
        STRATUM_EXPECT_TRUE(ContextualInteractionSolver::apply_plan(plan, &warper, &rig));

        RootMotionConfig rm_cfg{};
        rm_cfg.enabled = true;
        rm_cfg.extract_xz = true;
        rm_cfg.extract_y = true;

        Vec3 pos = req.character_pos;
        Quat rot = req.character_rot;
        for (int i = 0; i < 30; ++i) {
            const auto r = warper.step_with_clip(
                asset.clips[0], asset.skeleton, rm_cfg,
                static_cast<float>(i) / 60.0f, static_cast<float>(i + 1) / 60.0f,
                pos, rot, nullptr, &physics);
            pos = pos + r.world_delta_pos;
            rot = (r.world_delta_rot * rot).normalized();
        }
        STRATUM_EXPECT_TRUE(length(pos - Vec3(plan.warp_target.position)) < 0.002f);

        // Evaluate ControlRig at mid-vault pose where ledge hand anchor is within the 0.74m arm reach
        const Mat4 mid_wm = Mat4::trs(Vec3(0.0f, -0.10f, 0.95f), Quat::identity(), Vec3::one());
        std::vector<PoseTrs> pose(asset.skeleton.joint_count());
        asset.skeleton.fill_rest_pose(pose);
        STRATUM_EXPECT_TRUE(warper.apply_hand_ik_to_control_rig(rig, "RightHandContact", 1.0f));
        rig.evaluate(asset.skeleton, pose, 1.0f / 60.0f, mid_wm);
        const Vec3 hand_w = joint_world_pos(asset.skeleton, pose, mid_wm, "HandR");
        STRATUM_EXPECT_TRUE(length(hand_w - plan.hand_ik_world_pos) < 0.005f);
    }

    // 5b. World Interactable (Shrine / Lever) -> stand alignment + ControlRig HandR socket lock
    {
        WorldInteractableRequest req{};
        req.character_pos = Vec3(3.5f, 0.0f, -1.0f);
        req.character_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(-90.0f));
        req.interactable_pos = Vec3(5.0f, 0.0f, 0.0f);
        req.interactable_rot = Quat::identity();
        req.stand_local_offset = Vec3(0.0f, 0.0f, -0.55f);
        req.hand_socket_local_offset = Vec3(0.18f, 1.45f, -0.10f);
        req.hand_ik_node_name = "RightHandContact";

        const auto plan = ContextualInteractionSolver::prepare_world_interactable(req, &physics);
        STRATUM_EXPECT_TRUE(plan.valid);

        MotionWarpTrack tr{};
        tr.name = "ShrineTrack";
        tr.clip_duration_sec = 0.4f;
        tr.windows.push_back(plan.recommended_window);
        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
        STRATUM_EXPECT_TRUE(ContextualInteractionSolver::apply_plan(plan, &warper, &rig));

        Vec3 pos = req.character_pos;
        Quat rot = req.character_rot;
        for (int i = 0; i < 24; ++i) {
            MotionWarpStepInput in{};
            in.prev_time_sec = static_cast<float>(i) / 60.0f;
            in.curr_time_sec = static_cast<float>(i + 1) / 60.0f;
            in.character_world_pos = pos;
            in.character_world_rot = rot;
            const auto r = warper.step(in);
            pos = pos + r.world_delta_pos;
            rot = (r.world_delta_rot * rot).normalized();
        }
        STRATUM_EXPECT_TRUE(length(pos - Vec3(plan.warp_target.position)) < 0.001f);
        STRATUM_EXPECT_TRUE(angle_diff_deg(yaw_of(rot), 0.0f) < 0.5f);

        const Mat4 stand_wm = Mat4::trs(pos, rot, Vec3::one());
        std::vector<PoseTrs> pose(asset.skeleton.joint_count());
        asset.skeleton.fill_rest_pose(pose);
        STRATUM_EXPECT_TRUE(warper.apply_hand_ik_to_control_rig(rig, "RightHandContact", 1.0f));
        rig.evaluate(asset.skeleton, pose, 1.0f / 60.0f, stand_wm);
        const Vec3 hand_w = joint_world_pos(asset.skeleton, pose, stand_wm, "HandR");
        STRATUM_EXPECT_TRUE(length(hand_w - plan.hand_ik_world_pos) < 0.002f);
    }
}

// -----------------------------------------------------------------------------
// Test 6: 30/60/120/240 FPS Cross-Rate Determinism + DET2 Mid-Warp Save/Reload
//         (Binary & JSON) + Pre-Rank-14 Backward Compatibility
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_cross_fps_and_det2_save_reload_mid_warp) {
    auto run_session_at_fps = [](uint32_t fps,
                                 bool do_mid_warp_save_reload,
                                 scene::SaveFormat fmt,
                                 bool test_pre_rank14_compat) -> uint64_t {
        runtime::SimulationSession session{};
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_animation = true;
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_particles = false;
        scfg.enable_ai = false;
        scfg.enable_job_system = false;
        scfg.auto_step_character_controllers = false;
        scfg.clock.fixed_dt = 1.0f / 60.0f;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(session.ensure_animation_system() != nullptr);
        session.set_active_scene_hash(0xCAFE0014ULL);
        session.set_has_scene(true);
        session.set_rng_seed(0x141414ULL);

        // Floor collider
        const ecs::Entity floor = session.world().create_entity();
        session.world().add_component(floor, ecs::PersistentIdComponent{0xA1ULL, 0x01ULL});
        session.world().add_component(floor, ecs::NameComponent{"Floor"});
        session.world().add_component(floor, ecs::TransformComponent{});
        session.world().add_component(floor, ecs::ColliderDescComponent{
            .shape = ecs::ShapeType::Plane, .plane_normal = {0.0f, 1.0f, 0.0f}
        });
        session.world().add_component(floor, ecs::RigidBodyDescComponent{.type = ecs::BodyType::Static});

        // Moving target entity
        const ecs::Entity enemy = session.world().create_entity();
        session.world().add_component(enemy, ecs::PersistentIdComponent{0xA1ULL, 0x02ULL});
        session.world().add_component(enemy, ecs::NameComponent{"MovingTarget"});
        session.world().add_component(enemy, ecs::TransformComponent{
            .position = {1.2f, 0.0f, 3.2f}, .rotation = Quat::identity(), .dirty = true
        });
        session.entity_map().entities["MovingTarget"] = enemy;
        session.entity_map().by_id[scene::EntityId{0xA1ULL, 0x02ULL}] = enemy;

        // Hero entity with AnimationSystemCpu + MotionWarpInstance + RootMotionConfig
        const SkinnedMeshAsset hero_asset = build_warp_test_character_asset(0.6f, Vec3(0.0f, 0.0f, 2.0f), 0.0f);
        const uint64_t aid = session.animation()->register_skinned_asset("proc://warp_det2_hero", hero_asset);
        const ecs::Entity hero = session.world().create_entity();
        session.world().add_component(hero, ecs::PersistentIdComponent{0xA1ULL, 0x03ULL});
        session.world().add_component(hero, ecs::NameComponent{"Hero"});
        session.world().add_component(hero, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 0.0f}, .rotation = Quat::identity(), .dirty = true
        });
        session.world().add_component(hero, ecs::SkinnedMeshComponent{
            .skeleton_asset_id = aid, .active_clip_index = 0u, .playing = true, .looping = false
        });
        session.entity_map().entities["Hero"] = hero;
        session.entity_map().by_id[scene::EntityId{0xA1ULL, 0x03ULL}] = hero;

        (void)session.animation()->bind_entity(hero, aid);
        session.animation()->set_use_state_machine(hero, false);
        RootMotionConfig rm_cfg{};
        rm_cfg.enabled = true;
        rm_cfg.root_joint_index = 0u;
        rm_cfg.extract_xz = true;
        rm_cfg.extract_y = false;
        rm_cfg.extract_yaw = true;
        session.animation()->set_root_motion_config(hero, rm_cfg);

        MotionWarpTrack tr{};
        tr.name = "Det2Warp";
        tr.clip_duration_sec = 0.6f;
        MotionWarpWindow w{};
        w.name = "Strike";
        w.target_name = "EnemyTarget";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.5f;
        w.translation_mode = WarpTranslationMode::UniformScale;
        w.rotation_mode = WarpRotationMode::FaceTargetYaw;
        w.ignore_y_axis = true;
        w.max_translation_scale = 3.0f;
        w.max_warp_distance = 10.0f;
        w.enable_collision_adjust = false;
        tr.windows.push_back(w);
        STRATUM_EXPECT_TRUE(session.animation()->bind_motion_warp_track(hero, tr).has_value());
        auto* mw = session.animation()->get_motion_warper(hero);
        STRATUM_EXPECT_TRUE(mw != nullptr);
        mw->set_auto_warp_root_motion(true);

        MotionWarpTarget mt{};
        mt.name = "EnemyTarget";
        mt.follow_entity = enemy;
        mt.use_approach_offset = true;
        mt.approach_distance = 1.2f;
        STRATUM_EXPECT_TRUE(mw->set_target(mt));

        session.physics().sync_from_ecs(session.world());

        const float frame_dt = 1.0f / static_cast<float>(fps);
        constexpr uint64_t kTargetTicks = 30ULL;
        constexpr uint64_t kSaveTick = 15ULL;
        bool did_save = false;

        runtime::SimulationStepCallbacks cbs{};
        cbs.on_fixed_update = [&](float) {
            const uint64_t tk = session.clock().fixed_tick();
            if (auto* etf = session.world().get<ecs::TransformComponent>(enemy)) {
                etf->position.x = 1.2f + 0.04f * static_cast<float>(tk);
                etf->position.z = 3.2f + 0.02f * static_cast<float>(tk);
                etf->dirty = true;
            }
            const RootMotionDelta rm = session.animation()->consume_root_motion(hero);
            if (auto* htf = session.world().get<ecs::TransformComponent>(hero)) {
                const Vec3 wd = htf->rotation.normalized().rotate(rm.delta_pos);
                htf->position = (Vec3(htf->position) + wd).to_float3();
                htf->rotation = apply_root_motion_rotation(htf->rotation, rm);
                htf->dirty = true;
            }
        };

        session.set_target_tick(kTargetTicks);
        int safety = 0;
        while (!session.target_tick_reached() && safety++ < 2000) {
            const auto st = session.step_frame_simulation(frame_dt, cbs);
            STRATUM_EXPECT_TRUE(st.has_value());

            if (do_mid_warp_save_reload && !did_save && session.clock().fixed_tick() >= kSaveTick) {
                did_save = true;
                const uint64_t pre_hash = session.compute_simulation_state_hash();
                auto cap = session.capture_save_data();
                STRATUM_EXPECT_TRUE(cap.has_value());

                scene::SaveGameData reloaded{};
                if (fmt == scene::SaveFormat::Binary) {
                    auto bin = scene::serialize_save_binary(*cap);
                    STRATUM_EXPECT_TRUE(bin.has_value());
                    auto dec = scene::deserialize_save_binary(*bin);
                    STRATUM_EXPECT_TRUE(dec.has_value());
                    reloaded = std::move(*dec);
                } else {
                    auto js = scene::serialize_save_json(*cap);
                    STRATUM_EXPECT_TRUE(js.has_value());
                    auto dec = scene::deserialize_save_json(*js);
                    STRATUM_EXPECT_TRUE(dec.has_value());
                    reloaded = std::move(*dec);
                }

                // Mutate live state for 6 throwaway ticks
                session.clear_target_tick();
                for (int m = 0; m < 6; ++m) {
                    STRATUM_EXPECT_TRUE(session.step_frame_simulation(1.0f / 60.0f, cbs).has_value());
                }
                session.set_target_tick(kTargetTicks);
                STRATUM_EXPECT_TRUE(session.compute_simulation_state_hash() != pre_hash);

                // Restore mid-warp DET2 save and verify bit-exact match!
                STRATUM_EXPECT_TRUE(session.apply_save_data(reloaded).has_value());
                STRATUM_EXPECT_EQ(session.compute_simulation_state_hash(), pre_hash);
                const auto* mw_restored = session.animation()->get_motion_warper(hero);
                STRATUM_EXPECT_TRUE(mw_restored != nullptr);
                STRATUM_EXPECT_TRUE(mw_restored->state().active);
                const auto* tgt_restored = mw_restored->find_target("EnemyTarget");
                STRATUM_EXPECT_TRUE(tgt_restored != nullptr && tgt_restored->follow_entity == enemy);

                if (test_pre_rank14_compat) {
                    // Strip Rank 14 bit 11 (simulate pre-Rank-14 DET2 save!)
                    scene::SaveGameData legacy = *cap;
                    for (auto& se : legacy.entities) {
                        if (se.skinned_mesh && se.skinned_mesh->advanced_anim) {
                            se.skinned_mesh->advanced_anim->motion_warper.reset();
                        }
                    }
                    auto lbin = scene::serialize_save_binary(legacy);
                    STRATUM_EXPECT_TRUE(lbin.has_value());
                    auto ldec = scene::deserialize_save_binary(*lbin);
                    STRATUM_EXPECT_TRUE(ldec.has_value());
                    STRATUM_EXPECT_TRUE(session.apply_save_data(*ldec).has_value());
                    STRATUM_EXPECT_FALSE(session.animation()->get_motion_warper(hero)->state().active);
                    STRATUM_EXPECT_TRUE(session.animation()->get_motion_warper(hero)->targets().empty());
                    // Re-apply full Rank 14 save to verify parity continuation!
                    STRATUM_EXPECT_TRUE(session.apply_save_data(reloaded).has_value());
                    STRATUM_EXPECT_EQ(session.compute_simulation_state_hash(), pre_hash);
                }
            }
        }
        STRATUM_EXPECT_EQ(session.clock().fixed_tick(), kTargetTicks);
        return session.compute_simulation_state_hash();
    };

    const uint64_t h60_ref  = run_session_at_fps(60u,  false, scene::SaveFormat::Binary, false);
    const uint64_t h30_bin  = run_session_at_fps(30u,  true,  scene::SaveFormat::Binary, true);
    const uint64_t h60_bin  = run_session_at_fps(60u,  true,  scene::SaveFormat::Binary, false);
    const uint64_t h120_js  = run_session_at_fps(120u, true,  scene::SaveFormat::Json,   false);
    const uint64_t h240_bin = run_session_at_fps(240u, true,  scene::SaveFormat::Binary, false);

    STRATUM_EXPECT_TRUE(h60_ref != 0ULL);
    STRATUM_EXPECT_EQ(h30_bin, h60_ref);
    STRATUM_EXPECT_EQ(h60_bin, h60_ref);
    STRATUM_EXPECT_EQ(h120_js, h60_ref);
    STRATUM_EXPECT_EQ(h240_bin, h60_ref);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// -----------------------------------------------------------------------------
// Test 7: Strict .stwarp JSON Codec, UBSan Range Overflow & Corrupt DET2 Resilience
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_strict_stwarp_json_and_corrupt_det2_ubsan_resilience) {
    // 7a. Valid round-trip (.stwarp text & file on NVMe inside current build dir)
    MotionWarpTrack valid{};
    valid.name = "CombatVaultCombo";
    valid.clip_index = 2u;
    valid.clip_duration_sec = 1.25f;
    {
        MotionWarpWindow w0{};
        w0.name = "Approach";
        w0.target_name = "LedgeLip";
        w0.start_time_sec = 0.05f;
        w0.end_time_sec = 0.45f;
        w0.translation_mode = WarpTranslationMode::SkewToTarget;
        w0.rotation_mode = WarpRotationMode::ShortestArc;
        w0.max_translation_scale = 2.75f;
        w0.max_warp_distance = 5.5f;
        w0.snap_to_surface = true;
        w0.allow_step_up_sweep = true;
        w0.has_hand_ik_anchor = true;
        w0.hand_ik_node_name = "RightHandIK";
        w0.hand_ik_local_offset = Float3{0.15f, 0.02f, -0.25f};
        valid.windows.push_back(std::move(w0));

        MotionWarpWindow w1{};
        w1.name = "FinishStrike";
        w1.target_name = "EnemyAnchor";
        w1.start_time_sec = 0.55f;
        w1.end_time_sec = 1.10f;
        w1.translation_mode = WarpTranslationMode::UniformScale;
        w1.rotation_mode = WarpRotationMode::FaceTargetYaw;
        w1.ignore_y_axis = true;
        w1.max_translation_scale = 2.25f;
        w1.max_warp_distance = 6.0f;
        valid.windows.push_back(std::move(w1));
    }

    const std::string text = format_stwarp(valid);
    auto parsed = parse_stwarp(text);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    STRATUM_EXPECT_TRUE(*parsed == valid);
    STRATUM_EXPECT_EQ(compute_motion_warp_track_hash(*parsed), compute_motion_warp_track_hash(valid));

    const std::filesystem::path stwarp_path = std::filesystem::current_path() / "test_motion_warping_tmp.stwarp";
    STRATUM_EXPECT_TRUE(save_stwarp(stwarp_path, valid).has_value());
    auto loaded = load_stwarp(stwarp_path);
    std::error_code rm_ec;
    std::filesystem::remove(stwarp_path, rm_ec);
    STRATUM_EXPECT_TRUE(loaded.has_value());
    STRATUM_EXPECT_TRUE(*loaded == valid);

    // 7b. Strict negative .stwarp JSON cases (unknown keys, duplicate keys, UBSan 1e100/1e20, inverted/zero/overlapping)
    const char* bad_stwarps[] = {
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"bogus":1,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5,"evil":true}]})",
        R"({"version":1,"name":"T","name":"T2","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5,"max_warp_distance":1e100}]})",
        R"({"version":1e20,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.6,"end_time_sec":0.2}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.4,"end_time_sec":0.4}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W1","target_name":"A","start_time_sec":0.1,"end_time_sec":0.6},{"name":"W2","target_name":"B","start_time_sec":0.4,"end_time_sec":0.9}]})",
        R"({"version":1,"name":"T","clip_duration_sec":0.5,"windows":[{"name":"W","target_name":"A","start_time_sec":0.1,"end_time_sec":0.8}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.4},{"name":"W","target_name":"B","start_time_sec":0.5,"end_time_sec":0.9}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5,"translation_mode":"Teleport"}]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[]})",
        R"({"version":1,"name":"T","clip_duration_sec":1.0,"windows":[{"name":"W","target_name":"A","start_time_sec":0.0,"end_time_sec":0.5}]} garbage)"
    };
    for (const char* bad : bad_stwarps) {
        STRATUM_EXPECT_FALSE(parse_stwarp(bad).has_value());
    }

    // 7c. Runtime NaN/Inf resilience (never produces NaN or crashes!)
    {
        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(valid).has_value());
        MotionWarpTarget bad_tgt{};
        bad_tgt.name = "LedgeLip";
        bad_tgt.position = Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        STRATUM_EXPECT_FALSE(warper.set_target(bad_tgt));

        MotionWarpTarget ok_tgt{};
        ok_tgt.name = "LedgeLip";
        ok_tgt.position = Float3{0.0f, 1.0f, 2.0f};
        STRATUM_EXPECT_TRUE(warper.set_target(ok_tgt));

        MotionWarpStepInput nan_in{};
        nan_in.prev_time_sec = std::numeric_limits<float>::quiet_NaN();
        nan_in.curr_time_sec = 0.2f;
        nan_in.character_world_pos = Vec3(std::numeric_limits<float>::infinity(), 0.0f, 0.0f);
        nan_in.clip_step_local.delta_pos = Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f);
        const auto r = warper.step(nan_in);
        STRATUM_EXPECT_TRUE(std::isfinite(r.world_delta_pos.x) && std::isfinite(r.world_delta_pos.y) &&
                            std::isfinite(r.world_delta_pos.z) && std::isfinite(r.world_delta_rot.w));
    }

    // 7d. Corrupt DET2 MotionWarp SaveGameData validation, raw binary OOM/reserved-flag fuzz & truncated rejection
    {
        auto make_base_save = []() {
            scene::SaveGameData d{};
            d.header.version = scene::kCurrentSaveVersion;
            d.meta.scene_uri = "test://mw_corrupt";
            d.meta.fixed_dt = 1.0 / 60.0;
            scene::SaveEntitySnapshot ent{};
            ent.id = scene::EntityId{1ULL, 1ULL};
            ent.name = "Hero";
            scene::SaveSkinnedState sk{};
            sk.skeleton_asset_id = 123ULL;
            scene::SaveAdvancedAnimState adv{};
            scene::SaveMotionWarpState mw{};
            mw.track_hash = 0x1122334455667788ULL;
            mw.active = true;
            mw.active_window_index = 0u;
            mw.current_time_sec = 0.2f;
            mw.prev_time_sec = 0.18f;
            scene::SaveMotionWarpTarget t{};
            t.name = "TargetA";
            t.position = Float3{1.0f, 2.0f, 3.0f};
            mw.targets.push_back(std::move(t));
            adv.motion_warper = std::move(mw);
            sk.advanced_anim = std::move(adv);
            ent.skinned_mesh = std::move(sk);
            d.entities.push_back(std::move(ent));
            return d;
        };

        const scene::SaveGameData good = make_base_save();
        STRATUM_EXPECT_TRUE(scene::validate_save_data(good).has_value());
        scene::SaveHeader hdr{};
        auto good_bin = scene::serialize_save_binary(good, &hdr);
        STRATUM_EXPECT_TRUE(good_bin.has_value());
        auto good_rt = scene::deserialize_save_binary(*good_bin);
        STRATUM_EXPECT_TRUE(good_rt.has_value());

        // Truncated binary payload with recomputed checksum -> rejected cleanly inside read_motion_warper_le
        {
            std::vector<uint8_t> trunc(good_bin->begin(), good_bin->end() - 12u);
            recompute_binary_save_checksum(trunc, hdr);
            STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(trunc).has_value());
        }

        // Locate 0x1122334455667788ULL track_hash inside DET2 binary and corrupt reserved mwflags bit + huge target count
        {
            const uint8_t needle[8] = {0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11};
            auto it = std::search(good_bin->begin(), good_bin->end(), std::begin(needle), std::end(needle));
            STRATUM_EXPECT_TRUE(it != good_bin->end());
            const size_t hash_off = static_cast<size_t>(it - good_bin->begin());
            // Immediately after track_hash(8) is mwflags(1): set invalid reserved bit 0x80
            {
                std::vector<uint8_t> bad_flags = *good_bin;
                bad_flags[hash_off + 8u] |= 0x80u;
                recompute_binary_save_checksum(bad_flags, hdr);
                STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(bad_flags).has_value());
            }
            // Corrupt n_targets (at fixed offset inside MotionWarp block) to 0x7FFFFFFF -> zero OOM, rejected!
            // Layout: hash(8)+mwflags(1)+win(4)+cur(4)+prev(4)+ticks(4)+comp(4)+obs(4)+st(1)+col(1)+5*f3(60)+3*quat(48) = 143
            {
                const size_t n_targets_off = hash_off + 143u;
                STRATUM_EXPECT_TRUE(n_targets_off + 4u <= good_bin->size());
                std::vector<uint8_t> huge_cnt = *good_bin;
                huge_cnt[n_targets_off + 0u] = 0xFFu;
                huge_cnt[n_targets_off + 1u] = 0xFFu;
                huge_cnt[n_targets_off + 2u] = 0xFFu;
                huge_cnt[n_targets_off + 3u] = 0x7Fu;
                recompute_binary_save_checksum(huge_cnt, hdr);
                STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(huge_cnt).has_value());
            }
        }

        // Validation rejections
        {
            scene::SaveGameData bad = make_base_save();
            auto& targets = bad.entities[0].skinned_mesh->advanced_anim->motion_warper->targets;
            for (uint32_t i = 0u; i < 40u; ++i) {
                scene::SaveMotionWarpTarget t{};
                t.name = "T_" + std::to_string(i);
                targets.push_back(std::move(t));
            }
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
        {
            scene::SaveGameData bad = make_base_save();
            bad.entities[0].skinned_mesh->advanced_anim->motion_warper->window_start_pos.x =
                std::numeric_limits<float>::quiet_NaN();
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
        {
            scene::SaveGameData bad = make_base_save();
            bad.entities[0].skinned_mesh->advanced_anim->motion_warper->last_status = 9u;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
        {
            scene::SaveGameData bad = make_base_save();
            bad.entities[0].skinned_mesh->advanced_anim->motion_warper->active_window_index = 999u;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
        {
            scene::SaveGameData bad = make_base_save();
            bad.entities[0].skinned_mesh->advanced_anim->motion_warper->last_resolved_target_rot =
                Quat(0.0f, 0.0f, 0.0f, 0.0f);
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
        {
            scene::SaveGameData bad = make_base_save();
            bad.entities[0].skinned_mesh->advanced_anim->motion_warper->current_time_sec = -0.5f;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// -----------------------------------------------------------------------------
// Test 8: Adversarial Hardening Regressions (destroyed follow_entity, target
//         teleporting into solid wall for abort_on_obstruction=true/false,
//         NaN/Inf collision config + degenerate capsule + huge 1e20 coords,
//         PairedSyncController entity/transform/track guards, dt <= 0 mid-warp,
//         antipodal ShortestArc dot<0 + yaw-rate clamp, zero-clip UniformScale,
//         FaceTargetYaw at dx=0,dz=0, and NaN ledge hand offsets).
// -----------------------------------------------------------------------------
STRATUM_TEST(motion_warp_adversarial_edge_cases_and_hardening) {
    constexpr float kDt = 1.0f / 60.0f;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 8a. Destroyed follow_entity mid-warp & NaN follow_entity rotation -> TargetMissing (NOT stale {0,0,0})
    {
        ecs::World world{};
        const ecs::Entity enemy = world.create_entity();
        world.add_component(enemy, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 4.0f}, .rotation = Quat::identity(), .dirty = true
        });

        MotionWarpTrack tr{};
        tr.name = "FollowAlive";
        tr.clip_duration_sec = 0.5f;
        MotionWarpWindow w{};
        w.name = "W0";
        w.target_name = "Enemy";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.5f;
        w.translation_mode = WarpTranslationMode::AdditiveOffset;
        w.rotation_mode = WarpRotationMode::FaceTargetYaw;
        w.enable_collision_adjust = false;
        tr.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
        MotionWarpTarget mt{};
        mt.name = "Enemy";
        mt.position = Float3{0.0f, 0.0f, 0.0f}; // Stale default origin
        mt.follow_entity = enemy;
        mt.use_approach_offset = true;
        mt.approach_distance = 1.0f;
        mt.active = true;
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        // Tick 1 while alive -> warps cleanly toward +Z
        MotionWarpStepInput in{};
        in.prev_time_sec = 0.0f;
        in.curr_time_sec = kDt;
        in.character_world_pos = Vec3(0.0f, 0.0f, 0.5f);
        in.world = &world;
        const auto r0 = warper.step(in);
        STRATUM_EXPECT_TRUE(r0.status == WarpEvaluationStatus::Active);
        STRATUM_EXPECT_TRUE(r0.world_delta_pos.z > 0.0f);

        // Corrupt follow_entity rotation to NaN -> TargetMissing
        world.get<ecs::TransformComponent>(enemy)->rotation = Quat(kNan, 0.0f, 0.0f, 1.0f);
        in.prev_time_sec = kDt;
        in.curr_time_sec = 2.0f * kDt;
        const auto r_nan = warper.step(in);
        STRATUM_EXPECT_TRUE(r_nan.status == WarpEvaluationStatus::TargetMissing);
        STRATUM_EXPECT_FALSE(r_nan.warped);

        // Restore valid rot then destroy entity mid-warp -> TargetMissing (does NOT warp to stale origin)
        world.get<ecs::TransformComponent>(enemy)->rotation = Quat::identity();
        world.destroy_entity(enemy);
        in.prev_time_sec = 2.0f * kDt;
        in.curr_time_sec = 3.0f * kDt;
        const auto r_dead = warper.step(in);
        STRATUM_EXPECT_TRUE(r_dead.status == WarpEvaluationStatus::TargetMissing);
        STRATUM_EXPECT_FALSE(warper.state().active);
        STRATUM_EXPECT_NEAR(length(r_dead.world_delta_pos), 0.0f, 1e-6f);

        // prepare_melee_gap_closer must reject dead target_entity
        MeleeGapCloserRequest mreq{};
        mreq.attacker_pos = Vec3::zero();
        mreq.target_entity = enemy;
        mreq.fallback_target_pos = Vec3(0.0f, 0.0f, 3.0f);
        const auto mplan = ContextualInteractionSolver::prepare_melee_gap_closer(mreq, &world, nullptr);
        STRATUM_EXPECT_FALSE(mplan.valid);

        // prepare_melee_gap_closer must also reject live target with NaN rotation
        const ecs::Entity enemy2 = world.create_entity();
        world.add_component(enemy2, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 3.0f}, .rotation = Quat(0.0f, kNan, 0.0f, 1.0f), .dirty = true
        });
        mreq.target_entity = enemy2;
        STRATUM_EXPECT_FALSE(ContextualInteractionSolver::prepare_melee_gap_closer(mreq, &world, nullptr).valid);
    }

    // 8b. Target teleporting into solid wall mid-warp for BOTH abort_on_obstruction=true and false
    {
        physics::PhysicsWorld physics{};
        {
            physics::BodyDesc floor{};
            floor.type = ecs::BodyType::Static;
            floor.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
            (void)physics.create_body(floor);
            physics::BodyDesc wall{};
            wall.type = ecs::BodyType::Static;
            wall.position = Vec3(5.0f, 1.5f, 0.0f);
            wall.collider = physics::ColliderShape::box(Vec3(0.5f, 1.5f, 3.0f));
            (void)physics.create_body(wall);
        }
        MotionWarpCollisionConfig ccfg{};
        ccfg.capsule_radius = 0.35f;
        ccfg.capsule_half_height = 0.55f;
        ccfg.capsule_center_y_offset = 0.90f;

        for (bool abort_flag : {true, false}) {
            MotionWarpTrack tr{};
            tr.name = abort_flag ? "TeleportAbort" : "TeleportClamp";
            tr.clip_duration_sec = 0.5f;
            MotionWarpWindow w{};
            w.name = "W0";
            w.target_name = "T0";
            w.start_time_sec = 0.0f;
            w.end_time_sec = 0.5f;
            w.translation_mode = WarpTranslationMode::AdditiveOffset;
            w.rotation_mode = WarpRotationMode::None;
            w.enable_collision_adjust = true;
            w.abort_on_obstruction = abort_flag;
            w.has_hand_ik_anchor = true;
            w.hand_ik_local_offset = Float3{0.0f, 1.0f, 0.0f};
            tr.windows.push_back(w);

            MotionWarpInstance warper{};
            STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
            MotionWarpTarget mt{};
            mt.name = "T0";
            mt.position = Float3{4.10f, 0.0f, 0.0f}; // Clear in front of wall (wall spans X in [4.5, 5.5])
            mt.active = true;
            STRATUM_EXPECT_TRUE(warper.set_target(mt));

            Vec3 pos(4.05f, 0.0f, 0.0f);
            MotionWarpStepInput in{};
            in.prev_time_sec = 0.0f;
            in.curr_time_sec = kDt;
            in.character_world_pos = pos;
            in.clip_step_local.delta_pos = Vec3(0.05f, 0.0f, 0.0f);
            in.clip_remaining_local.delta_pos = Vec3(0.5f, 0.0f, 0.0f);
            in.physics = &physics;
            in.collision_cfg = &ccfg;
            const auto r0 = warper.step(in);
            STRATUM_EXPECT_TRUE(r0.status == WarpEvaluationStatus::Active);
            pos = pos + r0.world_delta_pos;

            // Now teleport target directly inside solid wall (actor right next to wall -> Obstructed!)
            mt.position = Float3{5.0f, 0.0f, 0.0f};
            STRATUM_EXPECT_TRUE(warper.set_target(mt));
            in.prev_time_sec = kDt;
            in.curr_time_sec = 2.0f * kDt;
            in.character_world_pos = pos;
            const auto r1 = warper.step(in);
            STRATUM_EXPECT_TRUE(r1.collision_status == WarpCollisionAdjustment::Obstructed);
            STRATUM_EXPECT_NEAR(length(r1.world_delta_pos), 0.0f, 1e-6f); // ZERO clipping into wall!
            STRATUM_EXPECT_FALSE(r1.has_hand_ik_world_pos);
            if (abort_flag) {
                STRATUM_EXPECT_TRUE(r1.status == WarpEvaluationStatus::Obstructed);
                STRATUM_EXPECT_FALSE(warper.state().active);
            } else {
                STRATUM_EXPECT_TRUE(r1.status == WarpEvaluationStatus::Active);
                STRATUM_EXPECT_TRUE(r1.clamped);
                STRATUM_EXPECT_TRUE(warper.state().active);
            }
        }
    }

    // 8c. NaN/Inf MotionWarpCollisionConfig + degenerate capsule + huge +/-1e20 coords
    {
        physics::PhysicsWorld physics{};
        {
            physics::BodyDesc floor{};
            floor.type = ecs::BodyType::Static;
            floor.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
            (void)physics.create_body(floor);
        }
        auto check_bad_cfg = [&](MotionWarpCollisionConfig bad, bool snap, bool step_up) {
            const auto res = adjust_warp_target_with_physics(
                physics, Vec3(0.0f, 0.0f, 0.0f), Vec3(0.0f, 0.5f, 2.0f), bad, snap, step_up);
            STRATUM_EXPECT_FALSE(res.safe_to_warp);
            STRATUM_EXPECT_TRUE(res.status == WarpCollisionAdjustment::Obstructed);
        };
        MotionWarpCollisionConfig base{};
        { auto c = base; c.surface_probe_up = kNan; check_bad_cfg(c, true, false); }
        { auto c = base; c.surface_probe_up = kInf; check_bad_cfg(c, true, false); }
        { auto c = base; c.surface_probe_down = kNan; check_bad_cfg(c, true, false); }
        { auto c = base; c.max_walkable_slope_deg = kNan; check_bad_cfg(c, true, false); }
        { auto c = base; c.max_walkable_slope_deg = kInf; check_bad_cfg(c, true, false); }
        { auto c = base; c.min_clearance_ratio = kNan; check_bad_cfg(c, false, true); }
        { auto c = base; c.min_clearance_ratio = 1.5f; check_bad_cfg(c, false, false); }
        { auto c = base; c.capsule_radius = 0.0f; check_bad_cfg(c, false, false); }
        { auto c = base; c.capsule_radius = -0.3f; check_bad_cfg(c, false, false); }
        { auto c = base; c.capsule_half_height = -0.2f; check_bad_cfg(c, false, false); }

        // Huge finite coords (+/- 1e20f) must safely reject instead of overflowing length() to Inf/NaN!
        const auto huge1 = adjust_warp_target_with_physics(
            physics, Vec3(-1e20f, 0.0f, 0.0f), Vec3(1e20f, 0.0f, 0.0f), base, false, false);
        STRATUM_EXPECT_FALSE(huge1.safe_to_warp);
        STRATUM_EXPECT_TRUE(huge1.status == WarpCollisionAdjustment::Obstructed);
        const auto huge2 = adjust_warp_target_with_physics(
            physics, Vec3(0.0f, 0.0f, 0.0f), Vec3(1e20f, 1e20f, 0.0f), base, true, true);
        STRATUM_EXPECT_FALSE(huge2.safe_to_warp);
        STRATUM_EXPECT_TRUE(huge2.status == WarpCollisionAdjustment::Obstructed);
    }

    // 8d. PairedSyncController entity, transform, track, & mid-warp partner destruction guards
    {
        ecs::World world{};
        const ecs::Entity e_init = world.create_entity();
        const ecs::Entity e_resp = world.create_entity();

        PairedSyncDesc desc{};
        desc.initiator = e_init;
        desc.responder = e_init; // Identical entity -> MUST reject!
        PairedSyncController ctrl{};
        STRATUM_EXPECT_FALSE(ctrl.begin(desc, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                        Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));

        desc.responder = e_resp;
        // Non-finite rotations -> reject
        STRATUM_EXPECT_FALSE(ctrl.begin(desc, Vec3(-1.0f, 0.0f, 0.0f), Quat(kNan, 0.0f, 0.0f, 1.0f),
                                        Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        STRATUM_EXPECT_FALSE(ctrl.begin(desc, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                        Vec3(1.0f, 0.0f, 0.0f), Quat(0.0f, kInf, 0.0f, 1.0f), nullptr, &world));
        {
            auto bad_d = desc;
            bad_d.initiator_local_rot = Quat(kNan, 0.0f, 0.0f, 1.0f);
            STRATUM_EXPECT_FALSE(ctrl.begin(bad_d, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                            Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        }
        {
            auto bad_d = desc;
            bad_d.total_duration_sec = 9999.0f; // Exceeds 3600s track limit -> reject!
            STRATUM_EXPECT_FALSE(ctrl.begin(bad_d, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                            Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        }
        {
            auto bad_d = desc;
            bad_d.max_warp_distance = kMaxMotionWarpDistanceLimit + 10.0f;
            STRATUM_EXPECT_FALSE(ctrl.begin(bad_d, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                            Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        }

        // Valid begin -> non-finite responder pos mid-warp cleanly aborts BOTH sides!
        STRATUM_EXPECT_TRUE(ctrl.begin(desc, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                       Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        const auto s_bad = ctrl.step(kDt, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                     Vec3(kNan, 0.0f, 0.0f), Quat::identity(),
                                     RootMotionDelta::identity(), RootMotionDelta::identity(),
                                     RootMotionDelta::identity(), RootMotionDelta::identity(), &world);
        STRATUM_EXPECT_FALSE(s_bad.active);
        STRATUM_EXPECT_FALSE(s_bad.aligned);
        STRATUM_EXPECT_FALSE(ctrl.is_active());
        STRATUM_EXPECT_NEAR(length(s_bad.initiator_step.world_delta_pos), 0.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(length(s_bad.responder_step.world_delta_pos), 0.0f, 1e-6f);

        // Destroy responder mid-warp -> cleanly aborts BOTH sides!
        STRATUM_EXPECT_TRUE(ctrl.begin(desc, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                       Vec3(1.0f, 0.0f, 0.0f), Quat::identity(), nullptr, &world));
        const auto s_ok = ctrl.step(kDt, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                    Vec3(1.0f, 0.0f, 0.0f), Quat::identity(),
                                    RootMotionDelta::identity(), RootMotionDelta::identity(),
                                    RootMotionDelta::identity(), RootMotionDelta::identity(), &world);
        STRATUM_EXPECT_TRUE(s_ok.active);
        world.destroy_entity(e_resp);
        const auto s_dead = ctrl.step(kDt, Vec3(-1.0f, 0.0f, 0.0f), Quat::identity(),
                                      Vec3(1.0f, 0.0f, 0.0f), Quat::identity(),
                                      RootMotionDelta::identity(), RootMotionDelta::identity(),
                                      RootMotionDelta::identity(), RootMotionDelta::identity(), &world);
        STRATUM_EXPECT_FALSE(s_dead.active);
        STRATUM_EXPECT_FALSE(s_dead.aligned);
        STRATUM_EXPECT_FALSE(ctrl.is_active());
        STRATUM_EXPECT_NEAR(length(s_dead.initiator_step.world_delta_pos), 0.0f, 1e-6f);
        STRATUM_EXPECT_NEAR(length(s_dead.responder_step.world_delta_pos), 0.0f, 1e-6f);

        // restore_state with invalid track duration deactivates cleanly
        PairedSyncState bad_st = ctrl.state();
        bad_st.active = true;
        bad_st.total_duration_sec = 9999.0f;
        ctrl.restore_state(bad_st);
        STRATUM_EXPECT_FALSE(ctrl.is_active());
    }

    // 8e. dt <= 0 mid-warp preserves active window state (window_start_pos, ticks_in_window, hand IK)
    {
        MotionWarpTrack tr{};
        tr.name = "ZeroDtPreserve";
        tr.clip_duration_sec = 0.5f;
        MotionWarpWindow w{};
        w.name = "W0";
        w.target_name = "T0";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.5f;
        w.translation_mode = WarpTranslationMode::AdditiveOffset;
        w.rotation_mode = WarpRotationMode::None;
        w.max_warp_distance = 2.0f;
        w.enable_collision_adjust = false;
        w.has_hand_ik_anchor = true;
        w.hand_ik_local_offset = Float3{0.0f, 1.0f, 0.0f};
        tr.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
        MotionWarpTarget mt{};
        mt.name = "T0";
        mt.position = Float3{0.0f, 0.0f, 5.0f}; // Clamped at 2.0m from window_start_pos (0,0,0)!
        mt.active = true;
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        Vec3 pos = Vec3::zero();
        for (int i = 0; i < 10; ++i) {
            MotionWarpStepInput in{};
            in.prev_time_sec = static_cast<float>(i) * kDt;
            in.curr_time_sec = static_cast<float>(i + 1) * kDt;
            in.character_world_pos = pos;
            const auto r = warper.step(in);
            pos = pos + r.world_delta_pos;
        }
        const Float3 saved_start = warper.state().window_start_pos;
        const uint32_t saved_ticks = warper.state().ticks_in_window;
        STRATUM_EXPECT_TRUE(warper.state().active);
        STRATUM_EXPECT_TRUE(warper.state().has_last_hand_ik);

        // Zero-dt and negative-dt ticks MUST be pure no-ops preserving active window state!
        for (float dt_bad : {0.0f, -0.05f}) {
            MotionWarpStepInput in{};
            in.prev_time_sec = 10.0f * kDt;
            in.curr_time_sec = 10.0f * kDt + dt_bad;
            in.character_world_pos = pos;
            const auto r_noop = warper.step(in);
            STRATUM_EXPECT_TRUE(warper.state().active);
            STRATUM_EXPECT_EQ(warper.state().ticks_in_window, saved_ticks);
            STRATUM_EXPECT_NEAR(warper.state().window_start_pos.z, saved_start.z, 1e-6f);
            STRATUM_EXPECT_TRUE(warper.state().has_last_hand_ik);
            STRATUM_EXPECT_NEAR(length(r_noop.world_delta_pos), 0.0f, 1e-6f);
        }

        // Resume remaining 20 ticks -> MUST still respect original max_warp_distance=2.0m from (0,0,0)!
        for (int i = 10; i < 30; ++i) {
            MotionWarpStepInput in{};
            in.prev_time_sec = static_cast<float>(i) * kDt;
            in.curr_time_sec = static_cast<float>(i + 1) * kDt;
            in.character_world_pos = pos;
            const auto r = warper.step(in);
            pos = pos + r.world_delta_pos;
        }
        STRATUM_EXPECT_NEAR(pos.z, 2.0f, 0.002f);
    }

    // 8f. Antipodal ShortestArc (dot(q0, q1) < 0) + max_yaw_rate clamp propagation
    {
        MotionWarpTrack tr{};
        tr.name = "Antipodal";
        tr.clip_duration_sec = 0.5f;
        MotionWarpWindow w{};
        w.name = "W0";
        w.target_name = "T0";
        w.start_time_sec = 0.0f;
        w.end_time_sec = 0.5f;
        w.translation_mode = WarpTranslationMode::None;
        w.rotation_mode = WarpRotationMode::ShortestArc;
        w.enable_collision_adjust = false;
        tr.windows.push_back(w);

        MotionWarpInstance warper{};
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());

        const Quat q_start = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(10.0f)).normalized();
        const Quat q_end_pos = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(40.0f)).normalized();
        const Quat q_end_neg(-q_end_pos.x, -q_end_pos.y, -q_end_pos.z, -q_end_pos.w); // dot(q_start, q_end_neg) < 0!
        STRATUM_EXPECT_TRUE((q_start.x * q_end_neg.x + q_start.y * q_end_neg.y +
                             q_start.z * q_end_neg.z + q_start.w * q_end_neg.w) < 0.0f);

        MotionWarpTarget mt{};
        mt.name = "T0";
        mt.position = Float3{0.0f, 0.0f, 0.0f};
        mt.rotation = q_end_neg;
        mt.active = true;
        STRATUM_EXPECT_TRUE(warper.set_target(mt));

        Quat rot = q_start;
        float total_yaw_travel_deg = 0.0f;
        for (int i = 0; i < 30; ++i) {
            MotionWarpStepInput in{};
            in.prev_time_sec = static_cast<float>(i) * kDt;
            in.curr_time_sec = static_cast<float>(i + 1) * kDt;
            in.character_world_rot = rot;
            const auto r = warper.step(in);
            const Quat next_rot = (r.world_delta_rot * rot).normalized();
            total_yaw_travel_deg += angle_diff_deg(yaw_of(next_rot), yaw_of(rot));
            rot = next_rot;
        }
        STRATUM_EXPECT_TRUE(angle_diff_deg(yaw_of(rot), radians(40.0f)) < 0.5f);
        STRATUM_EXPECT_TRUE(total_yaw_travel_deg < 35.0f); // Shortest 30 deg arc, NOT 330 deg flip!

        // Verify ShortestArc sets clamped=true when max_yaw_rate_rad_per_sec clamps step angle
        tr.windows[0].max_yaw_rate_rad_per_sec = 0.1f;
        STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
        STRATUM_EXPECT_TRUE(warper.set_target(mt));
        MotionWarpStepInput in_c{};
        in_c.prev_time_sec = 0.0f;
        in_c.curr_time_sec = kDt;
        in_c.character_world_rot = q_start;
        const auto r_clamped = warper.step(in_c);
        STRATUM_EXPECT_TRUE(r_clamped.clamped);
    }

    // 8g. Zero-clip UniformScale (div-by-zero safety) + FaceTargetYaw at dx=0,dz=0 + NaN ledge hand offset
    {
        for (bool ignore_y : {false, true}) {
            MotionWarpTrack tr{};
            tr.name = "ZeroClipUniform";
            tr.clip_duration_sec = 0.5f;
            MotionWarpWindow w{};
            w.name = "W0";
            w.target_name = "T0";
            w.start_time_sec = 0.0f;
            w.end_time_sec = 0.5f;
            w.translation_mode = WarpTranslationMode::UniformScale;
            w.rotation_mode = WarpRotationMode::FaceTargetYaw;
            w.ignore_y_axis = ignore_y;
            w.enable_collision_adjust = false;
            tr.windows.push_back(w);

            MotionWarpInstance warper{};
            STRATUM_EXPECT_TRUE(warper.set_track(tr).has_value());
            MotionWarpTarget mt{};
            mt.name = "T0";
            mt.position = Float3{1.5f, 0.5f, 2.0f};
            mt.has_facing_pos = true;
            mt.facing_pos = Float3{1.5f, 0.5f, 2.0f}; // Coincident -> tests dx=0,dz=0 fallback cleanly!
            mt.active = true;
            STRATUM_EXPECT_TRUE(warper.set_target(mt));

            Vec3 pos = Vec3::zero();
            Quat rot = Quat::identity();
            for (int i = 0; i < 30; ++i) {
                MotionWarpStepInput in{};
                in.prev_time_sec = static_cast<float>(i) * kDt;
                in.curr_time_sec = static_cast<float>(i + 1) * kDt;
                in.character_world_pos = pos;
                in.character_world_rot = rot;
                // Zero clip_step_local and clip_remaining_local -> must NOT div-by-zero or NaN!
                const auto r = warper.step(in);
                STRATUM_EXPECT_TRUE(std::isfinite(r.world_delta_pos.x) &&
                                    std::isfinite(r.world_delta_pos.y) &&
                                    std::isfinite(r.world_delta_pos.z) &&
                                    std::isfinite(r.world_delta_rot.w));
                pos = pos + r.world_delta_pos;
                rot = (r.world_delta_rot * rot).normalized();
            }
            const float err = ignore_y
                ? std::hypot(pos.x - 1.5f, pos.z - 2.0f)
                : length(pos - Vec3(1.5f, 0.5f, 2.0f));
            STRATUM_EXPECT_TRUE(err < 0.001f);

            // Also test FaceTargetYaw when target is directly on top of actor (dx=0, dz=0 from tick 0)
            mt.position = Float3{0.0f, 1.0f, 0.0f};
            mt.facing_pos = Float3{0.0f, 1.0f, 0.0f};
            STRATUM_EXPECT_TRUE(warper.set_target(mt));
            MotionWarpStepInput in_top{};
            in_top.prev_time_sec = 0.0f;
            in_top.curr_time_sec = kDt;
            in_top.character_world_pos = Vec3(0.0f, 0.0f, 0.0f);
            const auto r_top = warper.step(in_top);
            STRATUM_EXPECT_TRUE(std::isfinite(r_top.world_delta_rot.x) &&
                                std::isfinite(r_top.world_delta_rot.w));
        }

        // prepare_ledge_vault rejects NaN hand_lip_height_offset and hand_lateral_offset
        LedgeVaultRequest lreq{};
        lreq.character_pos = Vec3::zero();
        lreq.ledge_anchor_pos = Vec3(0.0f, 0.8f, 1.2f);
        lreq.hand_lip_height_offset = kNan;
        STRATUM_EXPECT_FALSE(ContextualInteractionSolver::prepare_ledge_vault(lreq, nullptr).valid);
        lreq.hand_lip_height_offset = 0.02f;
        lreq.hand_lateral_offset = kNan;
        STRATUM_EXPECT_FALSE(ContextualInteractionSolver::prepare_ledge_vault(lreq, nullptr).valid);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
