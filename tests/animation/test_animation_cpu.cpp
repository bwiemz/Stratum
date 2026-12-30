#include "stratum/animation/blend_space.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/animation/clip.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/ik.hpp"
#include "stratum/animation/layers.hpp"
#include "stratum/animation/root_motion.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/animation/state_machine.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::animation;

std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kChars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i < data.size()) {
        const uint32_t b0 = data[i++];
        const bool has1 = i < data.size();
        const uint32_t b1 = has1 ? data[i++] : 0;
        const bool has2 = i < data.size();
        const uint32_t b2 = has2 ? data[i++] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kChars[(triple >> 18) & 0x3Fu]);
        out.push_back(kChars[(triple >> 12) & 0x3Fu]);
        out.push_back(has1 ? kChars[(triple >> 6) & 0x3Fu] : '=');
        out.push_back(has2 ? kChars[triple & 0x3Fu] : '=');
    }
    return out;
}

Skeleton make_chain_skeleton(uint32_t joint_count, float seg_len) {
    Skeleton skel{};
    skel.name = "ChainSkel";
    skel.joints.resize(joint_count);
    for (uint32_t i = 0; i < joint_count; ++i) {
        Joint& j = skel.joints[i];
        j.name = "J" + std::to_string(i);
        j.parent_index = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
        j.rest_pos = (i == 0u) ? Float3{0.0f, 0.0f, 0.0f} : Float3{seg_len, 0.0f, 0.0f};
        j.rest_rot = Quat::identity();
        j.rest_scale = {1.0f, 1.0f, 1.0f};
        j.inverse_bind_matrix = Mat4::trs(Vec3(-static_cast<float>(i) * seg_len, 0.0f, 0.0f),
                                          Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
    }
    return skel;
}

AnimationClip make_linear_root_clip(const char* name, float dur, Float3 end_pos, float end_yaw_deg,
                                    float morph_start = 0.0f, float morph_end = 0.0f) {
    AnimationClip c{};
    c.name = name;
    c.duration_sec = dur;
    JointTrack tr{};
    tr.joint_index = 0;
    tr.positions = {
        KeyframeVec3{0.0f, {0.0f, 0.0f, 0.0f}},
        KeyframeVec3{dur, end_pos}
    };
    tr.rotations = {
        KeyframeQuat{0.0f, Quat::identity()},
        KeyframeQuat{dur, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(end_yaw_deg))}
    };
    c.tracks.push_back(std::move(tr));

    MorphWeightTrack mt{};
    mt.interp = TrackInterpolation::Linear;
    mt.target_count = 1;
    mt.keys = {
        KeyframeMorphWeights{0.0f, {morph_start}, {}, {}},
        KeyframeMorphWeights{dur, {morph_end}, {}, {}}
    };
    c.morph_tracks.push_back(std::move(mt));
    c.sort_and_finalize();
    return c;
}

std::string build_morphed_gltf_json(bool corrupt_morph_accessor = false) {
    std::vector<uint8_t> bin;
    auto push = [&](const void* ptr, size_t sz) -> size_t {
        while ((bin.size() % 4u) != 0u) bin.push_back(0u);
        const size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + sz);
        return off;
    };

    const float pos[12] = {
        -0.5f, 0.0f, 0.0f,
         0.5f, 0.0f, 0.0f,
         0.5f, 1.0f, 0.0f,
        -0.5f, 1.0f, 0.0f,
    };
    const float nrm[12] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const float m0_pos[12] = {
        0.0f, 0.0f, 0.5f,
        0.0f, 0.0f, 0.5f,
        0.0f, 1.0f, 0.5f,
        0.0f, 1.0f, 0.5f,
    };
    const float m0_nrm[12] = {
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    const float m1_pos[12] = {
        -0.25f, 0.0f, 0.0f,
         0.25f, 0.0f, 0.0f,
         0.25f, 0.0f, 0.0f,
        -0.25f, 0.0f, 0.0f,
    };
    const uint16_t j0[16] = {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    const float w0[16] = {1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0};
    const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
    const float ibm[16] = {
        1,0,0,0,
        0,1,0,0,
        0,0,1,0,
        0,0,0,1
    };
    const float times[2] = {0.0f, 1.0f};
    const float anim_weights[4] = {0.0f, 0.25f, 1.0f, 0.75f};

    const size_t o_pos = push(pos, sizeof(pos));
    const size_t o_nrm = push(nrm, sizeof(nrm));
    const size_t o_m0p = push(m0_pos, sizeof(m0_pos));
    const size_t o_m0n = push(m0_nrm, sizeof(m0_nrm));
    const size_t o_m1p = push(m1_pos, sizeof(m1_pos));
    const size_t o_j0  = push(j0, sizeof(j0));
    const size_t o_w0  = push(w0, sizeof(w0));
    const size_t o_idx = push(idx, sizeof(idx));
    const size_t o_ibm = push(ibm, sizeof(ibm));
    const size_t o_t   = push(times, sizeof(times));
    const size_t o_mw  = push(anim_weights, sizeof(anim_weights));

    const std::string b64 = base64_encode(bin);
    const char* m0_pos_type = corrupt_morph_accessor ? "VEC2" : "VEC3";

    char buf[4096]{};
    std::snprintf(
        buf, sizeof(buf),
        R"({
          "asset": { "version": "2.0" },
          "buffers": [{ "uri": "data:application/octet-stream;base64,%s", "byteLength": %zu }],
          "bufferViews": [
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu },
            { "buffer": 0, "byteOffset": %zu, "byteLength": %zu }
          ],
          "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 4, "type": "%s" },
            { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC3" },
            { "bufferView": 5, "componentType": 5123, "count": 4, "type": "VEC4" },
            { "bufferView": 6, "componentType": 5126, "count": 4, "type": "VEC4" },
            { "bufferView": 7, "componentType": 5123, "count": 6, "type": "SCALAR" },
            { "bufferView": 8, "componentType": 5126, "count": 1, "type": "MAT4" },
            { "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR" },
            { "bufferView": 10, "componentType": 5126, "count": 4, "type": "SCALAR" }
          ],
          "nodes": [
            { "name": "Root" },
            { "name": "MorphMesh", "mesh": 0, "skin": 0 }
          ],
          "skins": [{ "joints": [0], "inverseBindMatrices": 8 }],
          "meshes": [{
            "name": "MorphQuad",
            "weights": [0.1, 0.2],
            "extras": { "targetNames": ["Lift", "Widen"] },
            "primitives": [{
              "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 5, "WEIGHTS_0": 6 },
              "indices": 7,
              "targets": [
                { "POSITION": 2, "NORMAL": 3 },
                { "POSITION": 4 }
              ]
            }]
          }],
          "animations": [{
            "name": "MorphPulse",
            "samplers": [{ "input": 9, "interpolation": "LINEAR", "output": 10 }],
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "weights" } }]
          }]
        })",
        b64.c_str(), bin.size(),
        o_pos, sizeof(pos), o_nrm, sizeof(nrm), o_m0p, sizeof(m0_pos), o_m0n, sizeof(m0_nrm),
        o_m1p, sizeof(m1_pos), o_j0, sizeof(j0), o_w0, sizeof(w0), o_idx, sizeof(idx),
        o_ibm, sizeof(ibm), o_t, sizeof(times), o_mw, sizeof(anim_weights),
        m0_pos_type);
    return std::string(buf);
}

} // namespace

STRATUM_TEST(blend_space_1d_piecewise_linear_clamping_and_phase_sync) {
    {
        Skeleton skel = make_chain_skeleton(2u, 1.0f);
        std::vector<AnimationClip> clips;
        clips.push_back(make_linear_root_clip("Idle", 1.0f, {0.0f, 0.0f, 0.0f}, 0.0f, 0.0f, 0.0f));
        clips.push_back(make_linear_root_clip("Walk", 0.8f, {2.0f, 0.0f, 0.0f}, 0.0f, 0.2f, 0.6f));
        clips.push_back(make_linear_root_clip("Run",  0.4f, {4.0f, 0.0f, 0.0f}, 0.0f, 0.6f, 1.0f));
        clips[1].events.push_back(AnimEvent{0.4f, "step", 1.0f});
        clips[2].events.push_back(AnimEvent{0.2f, "step", 2.0f});

        BlendSpace1D bs;
        // Add out of order to verify automatic ascending sort
        bs.add_sample(BlendSample1D{1.0f, 2u, 1.0f});
        bs.add_sample(BlendSample1D{0.0f, 0u, 1.0f});
        bs.add_sample(BlendSample1D{0.5f, 1u, 1.0f});

        std::vector<BlendWeight> w;
        bs.evaluate_weights(-2.0f, w);
        STRATUM_EXPECT_EQ(w.size(), 1u);
        STRATUM_EXPECT_EQ(w[0].clip_index, 0u);
        STRATUM_EXPECT_NEAR(w[0].weight, 1.0f, 1e-5f);

        bs.evaluate_weights(3.0f, w);
        STRATUM_EXPECT_EQ(w.size(), 1u);
        STRATUM_EXPECT_EQ(w[0].clip_index, 2u);

        bs.evaluate_weights(0.75f, w);
        STRATUM_EXPECT_EQ(w.size(), 2u);
        STRATUM_EXPECT_EQ(w[0].clip_index, 1u);
        STRATUM_EXPECT_EQ(w[1].clip_index, 2u);
        STRATUM_EXPECT_NEAR(w[0].weight, 0.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(w[1].weight, 0.5f, 1e-5f);

        // Effective duration at 50/50 Walk(0.8s) + Run(0.4s) == 0.6s -> stepping 0.3s reaches phase 0.5
        std::vector<PoseTrs> pose(2);
        std::array<float, 1> mw{0.0f};
        std::vector<FiredAnimEvent> events;
        bs.step(0.3f, 0.75f, true, skel, clips, pose, mw, &events);
        STRATUM_EXPECT_NEAR(bs.normalized_phase(), 0.5f, 1e-4f);
        // At phase 0.5: Walk pos.x = 1.0, Run pos.x = 2.0 -> 50/50 blend = 1.5
        STRATUM_EXPECT_NEAR(pose[0].position.x, 1.5f, 1e-4f);
        // Morph weights at phase 0.5: Walk = 0.4, Run = 0.8 -> 50/50 blend = 0.6
        STRATUM_EXPECT_NEAR(mw[0], 0.6f, 1e-4f);
        // Both Walk (t=0.4s == phase 0.5) and Run (t=0.2s == phase 0.5) crossed their events at phase 0.5!
        STRATUM_EXPECT_EQ(events.size(), 2u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(blend_space_2d_delaunay_barycentric_edge_clamp_and_events) {
    {
        Skeleton skel = make_chain_skeleton(2u, 1.0f);
        std::vector<AnimationClip> clips;
        clips.push_back(make_linear_root_clip("Idle",  1.0f, {0.0f, 0.0f, 0.0f}, 0.0f, 0.0f, 0.0f));
        clips.push_back(make_linear_root_clip("Fwd",   0.8f, {2.0f, 0.0f, 0.0f}, 0.0f, 0.0f, 1.0f));
        clips.push_back(make_linear_root_clip("Back",  0.8f, {-2.0f, 0.0f, 0.0f}, 0.0f, 0.0f, 0.2f));
        clips.push_back(make_linear_root_clip("Right", 0.8f, {0.0f, 0.0f, 2.0f}, 0.0f, 0.0f, 0.4f));
        clips.push_back(make_linear_root_clip("Left",  0.8f, {0.0f, 0.0f, -2.0f}, 0.0f, 0.0f, 0.6f));
        clips[1].events.push_back(AnimEvent{0.4f, "step_fwd", 1.0f});

        BlendSpace2D bs;
        bs.add_sample(BlendSample2D{{0.0f, 0.0f}, 0u, 1.0f});
        bs.add_sample(BlendSample2D{{1.0f, 0.0f}, 1u, 1.0f});
        bs.add_sample(BlendSample2D{{-1.0f, 0.0f}, 2u, 1.0f});
        bs.add_sample(BlendSample2D{{0.0f, 1.0f}, 3u, 1.0f});
        bs.add_sample(BlendSample2D{{0.0f, -1.0f}, 4u, 1.0f});

        STRATUM_EXPECT_EQ(bs.triangles().size(), 4u);

        // Verify partition of unity & non-negativity across interior, edges, and far exterior points
        const std::array<Float2, 7> queries = {{
            {0.0f, 0.0f}, {0.33f, 0.33f}, {0.5f, 0.5f},
            {5.0f, 0.0f}, {3.0f, 3.0f}, {-4.0f, -1.0f}, {0.0f, -10.0f}
        }};
        std::vector<BlendWeight> w;
        for (const Float2& q : queries) {
            bs.evaluate_weights(q, w);
            STRATUM_EXPECT_TRUE(!w.empty() && w.size() <= 3u);
            float sum = 0.0f;
            for (const BlendWeight& bw : w) {
                STRATUM_EXPECT_TRUE(std::isfinite(bw.weight) && bw.weight >= 0.0f && bw.weight <= 1.0001f);
                sum += bw.weight;
            }
            STRATUM_EXPECT_NEAR(sum, 1.0f, 1e-4f);
        }

        // Exact edge midpoint between Fwd (1,0) and Right (0,1) => 0.5 Fwd + 0.5 Right
        std::vector<PoseTrs> pose(2);
        std::array<float, 1> mw{0.0f};
        std::vector<FiredAnimEvent> evs;
        bs.step(0.4f, {0.5f, 0.5f}, true, skel, clips, pose, mw, &evs);
        STRATUM_EXPECT_NEAR(bs.normalized_phase(), 0.5f, 1e-4f);
        // At phase 0.5: Fwd=(1,0,0), Right=(0,0,1) -> 50/50 = (0.5, 0, 0.5)
        STRATUM_EXPECT_NEAR(pose[0].position.x, 0.5f, 1e-4f);
        STRATUM_EXPECT_NEAR(pose[0].position.z, 0.5f, 1e-4f);
        STRATUM_EXPECT_EQ(evs.size(), 1u);
        STRATUM_EXPECT_EQ(evs[0].name, std::string("step_fwd"));

        // Collinear 2D blendspace gracefully falls back without NaN
        BlendSpace2D collinear;
        collinear.add_sample(BlendSample2D{{0.0f, 0.0f}, 0u, 1.0f});
        collinear.add_sample(BlendSample2D{{1.0f, 0.0f}, 1u, 1.0f});
        collinear.add_sample(BlendSample2D{{2.0f, 0.0f}, 2u, 1.0f});
        collinear.evaluate_weights({1.5f, 2.0f}, w);
        STRATUM_EXPECT_EQ(w.size(), 2u);
        STRATUM_EXPECT_NEAR(w[0].weight + w[1].weight, 1.0f, 1e-4f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(two_bone_ik_analytic_pole_reach_clamp_and_degenerate_safety) {
    {
        // 4 joints: 0=Torso (rotated 35 deg Y), 1=Shoulder, 2=Elbow (+1 X), 3=Hand (+1 X)
        Skeleton skel = make_chain_skeleton(4u, 1.0f);
        std::vector<PoseTrs> pose(4);
        skel.fill_rest_pose(pose);
        pose[0].rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(35.0f));

        std::array<Mat4, 4> globals{};
        compute_global_transforms(skel, pose, globals);
        const Vec3 sh_pos(globals[1].cols[3].x, globals[1].cols[3].y, globals[1].cols[3].z);

        // 1. Reachable target with explicit +Y pole vector
        const Vec3 target = sh_pos + Vec3(1.1f, 0.4f, 0.5f);
        const Vec3 pole = sh_pos + Vec3(0.5f, 2.5f, 0.2f);
        TwoBoneIkResult r1 = solve_two_bone_ik(skel, pose, TwoBoneIkParams{
            .root_joint = 1u, .mid_joint = 2u, .end_joint = 3u,
            .target_pos = target, .pole_target = pole, .use_pole_target = true, .weight = 1.0f
        });
        STRATUM_EXPECT_TRUE(r1.valid);
        STRATUM_EXPECT_FALSE(r1.clamped);
        STRATUM_EXPECT_TRUE(r1.final_error < 1e-4f);
        compute_global_transforms(skel, pose, globals);
        const Vec3 elbow_pos(globals[2].cols[3].x, globals[2].cols[3].y, globals[2].cols[3].z);
        STRATUM_EXPECT_TRUE(elbow_pos.y > sh_pos.y); // Bent toward +Y pole!

        // 2. Unreachable target -> clamped smoothly along direction, zero NaNs
        skel.fill_rest_pose(pose);
        TwoBoneIkResult r2 = solve_two_bone_ik(skel, pose, TwoBoneIkParams{
            .root_joint = 1u, .mid_joint = 2u, .end_joint = 3u,
            .target_pos = Vec3(10.0f, 0.0f, 0.0f), .pole_target = Vec3(2.0f, 2.0f, 0.0f)
        });
        STRATUM_EXPECT_TRUE(r2.valid && r2.clamped);
        STRATUM_EXPECT_TRUE(std::isfinite(r2.end_pos.x) && std::isfinite(r2.end_pos.y) && std::isfinite(r2.end_pos.z));
        STRATUM_EXPECT_NEAR(length(r2.end_pos - Vec3(1.0f, 0.0f, 0.0f)), 2.0f * 0.999f, 5e-3f);

        // 3. Exact 180-deg collinear opposite target & zero-distance target -> NaN-free
        skel.fill_rest_pose(pose);
        TwoBoneIkResult r3 = solve_two_bone_ik(skel, pose, TwoBoneIkParams{
            .root_joint = 1u, .mid_joint = 2u, .end_joint = 3u,
            .target_pos = Vec3(-0.4f, 0.0f, 0.0f), .pole_target = Vec3(0.0f, 0.0f, 0.0f)
        });
        STRATUM_EXPECT_TRUE(r3.valid && !r3.clamped);
        STRATUM_EXPECT_TRUE(r3.final_error < 1e-4f);

        skel.fill_rest_pose(pose);
        TwoBoneIkResult r4 = solve_two_bone_ik(skel, pose, TwoBoneIkParams{
            .root_joint = 1u, .mid_joint = 2u, .end_joint = 3u,
            .target_pos = Vec3(1.0f, 0.0f, 0.0f), .use_pole_target = false
        });
        STRATUM_EXPECT_TRUE(r4.valid && r4.clamped);
        STRATUM_EXPECT_TRUE(std::isfinite(r4.end_pos.x) && std::isfinite(r4.end_pos.y));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(fabrik_chain_ik_convergence_cone_limits_and_local_writeback) {
    {
        // 5-joint chain (4 segments of 0.8m -> total reach 3.2m)
        Skeleton skel = make_chain_skeleton(5u, 0.8f);
        std::vector<PoseTrs> pose(5);
        skel.fill_rest_pose(pose);

        // 1. Unconstrained reachable target converges to <= 1e-4 and preserves bone lengths
        const Vec3 target(1.5f, 1.6f, 0.7f);
        FabrikIkParams fp1{};
        fp1.chain_joints = {0u, 1u, 2u, 3u, 4u};
        fp1.target_pos = target;
        fp1.tolerance = 1e-4f;
        fp1.max_iterations = 32u;
        fp1.weight = 1.0f;
        FabrikIkResult r1 = solve_fabrik_ik(skel, pose, fp1);
        STRATUM_EXPECT_TRUE(r1.valid && r1.converged);
        STRATUM_EXPECT_TRUE(r1.final_error <= 2e-4f);

        std::array<Mat4, 5> globals{};
        compute_global_transforms(skel, pose, globals);
        for (uint32_t i = 0; i < 4u; ++i) {
            const Vec3 p0(globals[i].cols[3].x, globals[i].cols[3].y, globals[i].cols[3].z);
            const Vec3 p1(globals[i + 1u].cols[3].x, globals[i + 1u].cols[3].y, globals[i + 1u].cols[3].z);
            STRATUM_EXPECT_NEAR(length(p1 - p0), 0.8f, 1e-3f);
        }
        const Vec3 eff(globals[4].cols[3].x, globals[4].cols[3].y, globals[4].cols[3].z);
        STRATUM_EXPECT_NEAR(length(eff - target), r1.final_error, 1e-4f);

        // 2. Angular cone limits strictly enforced when reaching backwards
        skel.fill_rest_pose(pose);
        FabrikIkParams fp2{};
        fp2.chain_joints = {0u, 1u, 2u, 3u, 4u};
        fp2.target_pos = Vec3(-2.0f, 1.0f, 0.0f);
        fp2.tolerance = 1e-4f;
        fp2.max_iterations = 24u;
        fp2.weight = 1.0f;
        fp2.max_cone_angles_deg = {25.0f, 25.0f, 25.0f, 25.0f};
        FabrikIkResult r2 = solve_fabrik_ik(skel, pose, fp2);
        STRATUM_EXPECT_TRUE(r2.valid);
        compute_global_transforms(skel, pose, globals);
        Vec3 prev_dir(1.0f, 0.0f, 0.0f);
        for (uint32_t i = 0; i < 4u; ++i) {
            const Vec3 p0(globals[i].cols[3].x, globals[i].cols[3].y, globals[i].cols[3].z);
            const Vec3 p1(globals[i + 1u].cols[3].x, globals[i + 1u].cols[3].y, globals[i + 1u].cols[3].z);
            const Vec3 dir = normalize(p1 - p0);
            const float angle_deg = std::acos(std::clamp(dot(dir, prev_dir), -1.0f, 1.0f)) *
                                    (180.0f / std::numbers::pi_v<float>);
            STRATUM_EXPECT_TRUE(angle_deg <= 26.0f);
            prev_dir = dir;
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(root_motion_extraction_loop_wrap_and_character_controller) {
    {
        Skeleton skel = make_chain_skeleton(2u, 1.0f);
        AnimationClip walk = make_linear_root_clip("Walk", 1.0f, {2.0f, 0.0f, 0.0f}, 0.0f);
        const RootMotionConfig rm_cfg{
            .enabled = true, .root_joint_index = 0u,
            .extract_xz = true, .extract_y = false, .extract_yaw = true,
            .zero_extracted_in_pose = true
        };

        // 1. Mid-clip extraction (0.2 -> 0.5) => +0.6m X
        const RootMotionDelta mid = extract_clip_root_motion(walk, skel, 0.2f, 0.5f, true, rm_cfg);
        STRATUM_EXPECT_NEAR(mid.delta_pos.x, 0.6f, 1e-5f);

        // 2. Monotonic loop wrap-around (0.90 -> 1.10) => +0.4m X (ZERO backward -1.6m spike!)
        const RootMotionDelta wrap_m = extract_clip_root_motion(walk, skel, 0.90f, 1.10f, true, rm_cfg);
        STRATUM_EXPECT_NEAR(wrap_m.delta_pos.x, 0.4f, 1e-4f);

        // 3. Pre-wrapped loop wrap-around (0.90 -> 0.10) => +0.4m X
        const RootMotionDelta wrap_p = extract_clip_root_motion(walk, skel, 0.90f, 0.10f, true, rm_cfg);
        STRATUM_EXPECT_NEAR(wrap_p.delta_pos.x, 0.4f, 1e-4f);

        // 4. Turning clip loop wrap-around preserves yaw smoothly
        AnimationClip turn = make_linear_root_clip("Turn", 1.0f, {0.0f, 0.0f, 0.0f}, 90.0f);
        const RootMotionDelta turn_wrap = extract_clip_root_motion(turn, skel, 0.85f, 1.15f, true, rm_cfg);
        const Vec3 fwd_rot = turn_wrap.delta_rot.rotate(Vec3(0.0f, 0.0f, 1.0f));
        // 0.30s of 90 deg/s = 27 deg around +Y
        STRATUM_EXPECT_NEAR(fwd_rot.x, std::sin(radians(27.0f)), 1e-3f);
        STRATUM_EXPECT_NEAR(fwd_rot.z, std::cos(radians(27.0f)), 1e-3f);

        // 5. Strip root motion zeroes XZ/yaw while preserving Y height
        std::vector<PoseTrs> pose(2);
        skel.fill_rest_pose(pose);
        pose[0].position = {1.5f, 0.35f, -0.8f};
        pose[0].rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(45.0f));
        strip_root_motion_from_pose(pose, skel, rm_cfg);
        STRATUM_EXPECT_NEAR(pose[0].position.x, 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(pose[0].position.z, 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(pose[0].position.y, 0.35f, 1e-5f);
        STRATUM_EXPECT_NEAR(std::abs(pose[0].rotation.w), 1.0f, 1e-5f);

        // 6. Chain Rank 7 PhysicsWorld + CharacterController across 150 fixed ticks (2.5 loop wraps!)
        physics::PhysicsWorld phys;
        phys.set_gravity(Vec3(0.0f, -9.81f, 0.0f));
        physics::BodyDesc floor_desc{};
        floor_desc.type = ecs::BodyType::Static;
        floor_desc.collider = physics::ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)phys.create_body(floor_desc);

        physics::CharacterController cc;
        physics::CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f;
        cc.configure(ccd);
        cc.set_position(Vec3(0.0f, 0.92f, 0.0f));

        float t = 0.0f;
        const float dt = 1.0f / 60.0f;
        float prev_x = 0.0f;
        for (int f = 0; f < 150; ++f) {
            const float next_t = t + dt;
            const RootMotionDelta rm = extract_clip_root_motion(walk, skel, t, next_t, true, rm_cfg);
            const Vec3 vel = compute_root_motion_world_velocity(rm, Quat::identity(), dt) + Vec3(0.0f, -5.0f, 0.0f);
            const auto res = cc.move(phys, vel, dt);
            // Strictly monotonic forward progress with zero backward loop-seam teleport!
            STRATUM_EXPECT_TRUE(res.final_pos.x > prev_x);
            prev_x = res.final_pos.x;
            t = next_t;
        }
        // 150 / 60 = 2.5s * 2.0 m/s == 5.0m!
        STRATUM_EXPECT_NEAR(cc.position().x, 5.0f, 0.08f);
        STRATUM_EXPECT_TRUE(cc.is_grounded());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(anim_events_crossing_and_layered_masked_additive_stack) {
    {
        Skeleton skel = make_chain_skeleton(4u, 1.0f); // 0=Root, 1=Pelvis, 2=Spine, 3=Head

        // Clip 0: Walk (root +X, joint 1 rot +30 deg Z) with 2 footstep events
        AnimationClip walk = make_linear_root_clip("Walk", 1.0f, {2.0f, 0.0f, 0.0f}, 0.0f, 0.1f, 0.3f);
        {
            JointTrack jt{};
            jt.joint_index = 1u;
            jt.rotations = {
                KeyframeQuat{0.0f, Quat::from_axis_angle(Vec3(0,0,1), radians(30.0f))},
                KeyframeQuat{1.0f, Quat::from_axis_angle(Vec3(0,0,1), radians(30.0f))}
            };
            walk.tracks.push_back(std::move(jt));
        }
        walk.events = {
            AnimEvent{0.25f, "step_l", 1.0f},
            AnimEvent{0.75f, "step_r", 2.0f},
        };
        walk.sort_and_finalize();

        // Clip 1: Upper-body aim/wave (rotates Spine=2 by +60 deg Z, Head=3 by +30 deg Y, boosts morph +0.5)
        AnimationClip wave{};
        wave.name = "Wave";
        wave.duration_sec = 1.0f;
        {
            JointTrack jt2{};
            jt2.joint_index = 2u;
            jt2.rotations = {
                KeyframeQuat{0.0f, Quat::from_axis_angle(Vec3(0,0,1), radians(60.0f))},
                KeyframeQuat{1.0f, Quat::from_axis_angle(Vec3(0,0,1), radians(60.0f))}
            };
            wave.tracks.push_back(std::move(jt2));
            JointTrack jt3{};
            jt3.joint_index = 3u;
            jt3.rotations = {
                KeyframeQuat{0.0f, Quat::from_axis_angle(Vec3(0,1,0), radians(30.0f))},
                KeyframeQuat{1.0f, Quat::from_axis_angle(Vec3(0,1,0), radians(30.0f))}
            };
            wave.tracks.push_back(std::move(jt3));
        }
        {
            MorphWeightTrack mt{};
            mt.interp = TrackInterpolation::Linear;
            mt.target_count = 1u;
            mt.keys = {
                KeyframeMorphWeights{0.0f, {0.5f}, {}, {}},
                KeyframeMorphWeights{1.0f, {0.5f}, {}, {}}
            };
            wave.morph_tracks.push_back(std::move(mt));
        }
        wave.sort_and_finalize();

        // Direct AnimEvent boundary + wrap test
        std::vector<const AnimEvent*> evs;
        walk.collect_events(0.0f, 0.25f, true, evs);
        STRATUM_EXPECT_EQ(evs.size(), 1u);
        STRATUM_EXPECT_EQ(evs[0]->name, std::string("step_l"));
        // Next step starting at exact 0.25 must NOT double-fire step_l!
        evs.clear();
        walk.collect_events(0.25f, 0.50f, true, evs);
        STRATUM_EXPECT_EQ(evs.size(), 0u);
        // Loop wrap (0.70 -> 1.30) crosses both step_r (0.75) and next cycle step_l (1.25) in order!
        evs.clear();
        walk.collect_events(0.70f, 1.30f, true, evs);
        STRATUM_EXPECT_EQ(evs.size(), 2u);
        STRATUM_EXPECT_EQ(evs[0]->name, std::string("step_r"));
        STRATUM_EXPECT_EQ(evs[1]->name, std::string("step_l"));

        // Layered evaluation: Layer 0 = Walk (full body + root motion), Layer 1 = Wave (Spine subtree, additive)
        std::vector<AnimationClip> clips = {walk, wave};
        MorphTargetData md{};
        md.target_count = 1;
        md.vertex_count = 1;
        md.default_weights.assign(1u, 0.0f);
        md.deltas.resize(1);

        std::array<AnimLayer, 2> layers{};
        layers[0].name = "Base";
        layers[0].source = AnimLayerSource::Clip;
        layers[0].clip_index = 0u;
        layers[0].weight = 1.0f;
        layers[0].mask = BoneMask::all(1.0f);

        layers[1].name = "UpperAdditive";
        layers[1].source = AnimLayerSource::Clip;
        layers[1].clip_index = 1u;
        layers[1].weight = 0.5f;
        layers[1].additive = true;
        layers[1].mask = BoneMask::from_subtree(skel, 2u, 1.0f);

        const RootMotionConfig rm_cfg{.enabled = true, .root_joint_index = 0u, .extract_xz = true, .zero_extracted_in_pose = true};
        std::vector<PoseTrs> out_pose(4);
        std::vector<float> out_morph;
        RootMotionDelta rm{};
        std::vector<FiredAnimEvent> fired;

        evaluate_anim_layers(layers, 0.5f, skel, clips, &md, out_pose, out_morph, rm_cfg, rm, &fired);

        // Root motion extracted (+1.0m X) & zeroed in local pose
        STRATUM_EXPECT_NEAR(rm.delta_pos.x, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(out_pose[0].position.x, 0.0f, 1e-5f);
        // Event step_l at 0.25s fired!
        STRATUM_EXPECT_EQ(fired.size(), 1u);
        STRATUM_EXPECT_EQ(fired[0].name, std::string("step_l"));
        // Lower body (joint 1) untouched by Spine subtree mask (stays +30 deg Z)
        const Quat exp_j1 = Quat::from_axis_angle(Vec3(0, 0, 1), radians(30.0f));
        STRATUM_EXPECT_NEAR(std::abs(out_pose[1].rotation.x * exp_j1.x + out_pose[1].rotation.y * exp_j1.y +
                                     out_pose[1].rotation.z * exp_j1.z + out_pose[1].rotation.w * exp_j1.w), 1.0f, 1e-4f);
        // Upper body (joint 2) received 0.5 * 60 deg = +30 deg Z additive rotation!
        const Quat exp_j2 = Quat::from_axis_angle(Vec3(0, 0, 1), radians(30.0f));
        STRATUM_EXPECT_NEAR(std::abs(out_pose[2].rotation.x * exp_j2.x + out_pose[2].rotation.y * exp_j2.y +
                                     out_pose[2].rotation.z * exp_j2.z + out_pose[2].rotation.w * exp_j2.w), 1.0f, 1e-4f);
        // Morph weight = Walk(0.5s)=0.2 + 0.5 * Wave(0.5)=0.25 => 0.45!
        STRATUM_EXPECT_EQ(out_morph.size(), 1u);
        STRATUM_EXPECT_NEAR(out_morph[0], 0.45f, 1e-4f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gltf_morph_target_parsing_weights_animation_and_cpu_parity) {
    {
        auto res = parse_gltf_skinned(build_morphed_gltf_json(false));
        STRATUM_EXPECT_TRUE(res.has_value());
        const SkinnedMeshAsset& asset = *res;
        STRATUM_EXPECT_EQ(asset.morph_targets.target_count, 2u);
        STRATUM_EXPECT_EQ(asset.morph_targets.vertex_count, 4u);
        STRATUM_EXPECT_EQ(asset.morph_targets.target_names[0], std::string("Lift"));
        STRATUM_EXPECT_EQ(asset.morph_targets.target_names[1], std::string("Widen"));
        STRATUM_EXPECT_NEAR(asset.morph_targets.default_weights[0], 0.1f, 1e-5f);
        STRATUM_EXPECT_NEAR(asset.morph_targets.default_weights[1], 0.2f, 1e-5f);

        // Verify "weights" animation track parsed on mesh node
        STRATUM_EXPECT_EQ(asset.clips.size(), 1u);
        STRATUM_EXPECT_EQ(asset.clips[0].morph_tracks.size(), 1u);
        std::array<float, 2> w_mid{0.0f, 0.0f};
        asset.clips[0].sample_morph_weights(0.5f, false, w_mid);
        STRATUM_EXPECT_NEAR(w_mid[0], 0.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(w_mid[1], 0.5f, 1e-5f);

        // Evaluate CPU morph + skinning at weights (1.0, 1.0) with identity skin matrix
        const std::array<Mat4, 1> mats = {Mat4::identity()};
        const std::array<float, 2> w_full = {1.0f, 1.0f};
        std::vector<assets::PackedVertex> out(4);
        apply_morph_and_skin_cpu(asset.skinned_vertices, &asset.morph_targets, w_full, mats, out);
        // Vertex 2 rest=(0.5, 1.0, 0.0) + Lift(0.0, 1.0, 0.5) + Widen(0.25, 0.0, 0.0) = (0.75, 2.0, 0.5)
        STRATUM_EXPECT_NEAR(out[2].pos[0], 0.75f, 1e-4f);
        STRATUM_EXPECT_NEAR(out[2].pos[1], 2.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(out[2].pos[2], 0.5f, 1e-4f);
        // Normal rest=(0,0,1) + Lift_n=(0,1,0) -> normalized (0, 0.7071, 0.7071)
        const Float3 n2 = assets::decode_oct_snorm16x2(out[2].normal_oct);
        STRATUM_EXPECT_NEAR(n2.y, std::numbers::sqrt2_v<float> * 0.5f, 2e-3f);
        STRATUM_EXPECT_NEAR(n2.z, std::numbers::sqrt2_v<float> * 0.5f, 2e-3f);

        // Malformed morph target accessor rejected cleanly
        auto bad = parse_gltf_skinned(build_morphed_gltf_json(true));
        STRATUM_EXPECT_FALSE(bad.has_value());
        if (!bad) {
            STRATUM_EXPECT_EQ(bad.error().code, ErrorCode::ParseError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_rank12_instant_transition_rm_collinear_bs2d_and_zero_time_event) {
    {
        Skeleton skel = make_chain_skeleton(2u, 1.0f);

        // 1. Instant state-machine transition (crossfade_sec == 0) must NEVER emit a half-cycle root-motion teleport!
        std::vector<AnimationClip> clips;
        clips.push_back(make_linear_root_clip("IdleA", 1.0f, {0.0f, 0.0f, 0.0f}, 0.0f));
        clips.push_back(make_linear_root_clip("SprintB", 1.0f, {10.0f, 0.0f, 0.0f}, 0.0f));
        clips[1].events.push_back(AnimEvent{0.5f, "mid_sprint", 1.0f});
        clips[1].sort_and_finalize();

        AnimationStateMachine sm;
        sm.bind(&skel, clips);
        sm.add_state(AnimState{"IdleA", 0u, 1.0f, true});
        sm.add_state(AnimState{"SprintB", 1u, 1.0f, true});
        sm.define_param("go", AnimParamType::Trigger);
        TransitionCondition tc{};
        tc.param_name = "go";
        STRATUM_EXPECT_TRUE(sm.add_transition("IdleA", "SprintB", 0.0f, {tc}));

        const RootMotionConfig rm_cfg{
            .enabled = true, .root_joint_index = 0u,
            .extract_xz = true, .extract_y = false, .extract_yaw = true,
            .zero_extracted_in_pose = true
        };
        std::vector<PoseTrs> pose(2);
        RootMotionDelta rm{};
        std::vector<FiredAnimEvent> evs;

        // Advance IdleA to t = 0.5s
        sm.step_advanced(0.5f, skel, clips, pose, {}, &rm_cfg, &rm, &evs);
        STRATUM_EXPECT_NEAR(rm.delta_pos.x, 0.0f, 1e-5f);

        // Trigger instant cut to SprintB (10 m/s looping) -> must produce 0.0m teleport, NOT 5.0m!
        sm.set_trigger("go");
        evs.clear();
        sm.step_advanced(1.0f / 60.0f, skel, clips, pose, {}, &rm_cfg, &rm, &evs);
        STRATUM_EXPECT_EQ(sm.current_state_name(), std::string_view("SprintB"));
        STRATUM_EXPECT_NEAR(rm.delta_pos.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(evs.empty());

        // Subsequent normal tick on SprintB extracts exact 10 * (1/60) m!
        sm.step_advanced(1.0f / 60.0f, skel, clips, pose, {}, &rm_cfg, &rm, &evs);
        STRATUM_EXPECT_NEAR(rm.delta_pos.x, 10.0f / 60.0f, 1e-4f);

        // 2. BlendSpace2D collinear fallback must preserve interior samples (not skip s1 for s0..s2)!
        BlendSpace2D col;
        col.add_sample(BlendSample2D{{0.0f, 0.0f}, 0u, 1.0f});
        col.add_sample(BlendSample2D{{1.0f, 0.0f}, 1u, 1.0f});
        col.add_sample(BlendSample2D{{2.0f, 0.0f}, 2u, 1.0f});
        STRATUM_EXPECT_TRUE(col.triangles().empty());

        std::vector<BlendWeight> w;
        col.evaluate_weights({1.5f, 0.0f}, w);
        STRATUM_EXPECT_EQ(w.size(), 2u);
        STRATUM_EXPECT_EQ(w[0].clip_index, 1u);
        STRATUM_EXPECT_EQ(w[1].clip_index, 2u);
        STRATUM_EXPECT_NEAR(w[0].weight, 0.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(w[1].weight, 0.5f, 1e-5f);

        col.evaluate_weights({0.25f, 3.0f}, w);
        STRATUM_EXPECT_EQ(w.size(), 2u);
        STRATUM_EXPECT_EQ(w[0].clip_index, 0u);
        STRATUM_EXPECT_EQ(w[1].clip_index, 1u);
        STRATUM_EXPECT_NEAR(w[0].weight, 0.75f, 1e-5f);
        STRATUM_EXPECT_NEAR(w[1].weight, 0.25f, 1e-5f);

        // 3. Looping AnimEvent at t == 0.0f when a tick lands within 1e-7 before duration_sec
        AnimationClip beat{};
        beat.name = "Beat";
        beat.duration_sec = 1.0f;
        beat.events.push_back(AnimEvent{0.0f, "start_beat", 1.0f});
        beat.sort_and_finalize();

        std::vector<const AnimEvent*> fired;
        beat.collect_events(0.9f, 0.99999995f, true, fired);
        beat.collect_events(0.99999995f, 1.1f, true, fired);
        STRATUM_EXPECT_EQ(fired.size(), 1u);
        if (!fired.empty()) {
            STRATUM_EXPECT_EQ(fired[0]->name, std::string("start_beat"));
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
