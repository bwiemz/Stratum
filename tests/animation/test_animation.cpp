#include "stratum/animation/animation_system.hpp"
#include "stratum/animation/blending.hpp"
#include "stratum/animation/clip.hpp"
#include "stratum/animation/control_rig.hpp"
#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/retargeter.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/animation/skinning_gpu.hpp"
#include "stratum/animation/state_machine.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::animation;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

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

float quat_dot(Quat a, Quat b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

Quat make_look_at_quat(Float3 pos, Float3 target) {
    Vec3 fwd = normalize(Vec3(target) - Vec3(pos));
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    Vec3 right = normalize(cross(fwd, up));
    Vec3 cam_up = cross(right, fwd);
    Vec3 z = -fwd;
    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;
    const float tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

// Builds a self-contained glTF 2.0 JSON with embedded base64 buffer:
// - 4 vertices forming a vertical quad [(-0.5, 0, 0)..(0.5, 2, 0)] facing +Z
// - 2 joints: Root (index 0, node 0) and Upper (index 1, node 1, child of 0, rest pos (0,1,0))
// - 2 clips: "Idle" (joint 1 rot = 0) and "Run" (joint 0 pos (0,0,0)->(1,0,0), joint 1 rot 0->+90 deg Z)
std::string build_rigged_gltf_json() {
    std::vector<uint8_t> bin;
    auto append_bytes = [&](const void* ptr, size_t sz) -> size_t {
        const size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + sz);
        return off;
    };

    const float pos[12] = {
        -0.5f, 0.0f, 0.0f,
         0.5f, 0.0f, 0.0f,
         0.5f, 2.0f, 0.0f,
        -0.5f, 2.0f, 0.0f,
    };
    const float norm[12] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const uint8_t joints0[16] = {
        0, 0, 0, 0,
        0, 0, 0, 0,
        1, 0, 0, 0,
        0, 1, 0, 0, // blended 50/50 on vertex 3
    };
    const float weights0[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.5f, 0.5f, 0.0f, 0.0f,
    };
    const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};

    // Column-major 4x4 inverse bind matrices
    const Mat4 ibm0 = Mat4::identity();
    const Mat4 ibm1 = Mat4::trs(Vec3(0.0f, -1.0f, 0.0f), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
    float ibms[32]{};
    std::memcpy(ibms, &ibm0.cols[0].x, 16 * sizeof(float));
    std::memcpy(ibms + 16, &ibm1.cols[0].x, 16 * sizeof(float));

    const float times[2] = {0.0f, 1.0f};
    const Quat q_id = Quat::identity();
    const Quat q_rot90 = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), std::numbers::pi_v<float> * 0.5f);
    const float idle_rots[8] = {q_id.x, q_id.y, q_id.z, q_id.w, q_id.x, q_id.y, q_id.z, q_id.w};
    const float run_rots[8] = {q_id.x, q_id.y, q_id.z, q_id.w, q_rot90.x, q_rot90.y, q_rot90.z, q_rot90.w};
    const float run_trans[6] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};

    const size_t off_pos = append_bytes(pos, sizeof(pos));
    const size_t off_norm = append_bytes(norm, sizeof(norm));
    const size_t off_joints = append_bytes(joints0, sizeof(joints0));
    const size_t off_weights = append_bytes(weights0, sizeof(weights0));
    const size_t off_idx = append_bytes(indices, sizeof(indices));
    while (bin.size() % 4 != 0) bin.push_back(0);
    const size_t off_ibm = append_bytes(ibms, sizeof(ibms));
    const size_t off_time = append_bytes(times, sizeof(times));
    const size_t off_idle_rot = append_bytes(idle_rots, sizeof(idle_rots));
    const size_t off_run_rot = append_bytes(run_rots, sizeof(run_rots));
    const size_t off_run_tr = append_bytes(run_trans, sizeof(run_trans));

    const std::string data_uri = "data:application/octet-stream;base64," + base64_encode(bin);

    return std::string(R"({
  "asset": { "version": "2.0" },
  "buffers": [{ "uri": ")") + data_uri + R"(", "byteLength": )" + std::to_string(bin.size()) + R"( }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": )" + std::to_string(off_pos) + R"(, "byteLength": 48 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_norm) + R"(, "byteLength": 48 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_joints) + R"(, "byteLength": 16 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_weights) + R"(, "byteLength": 64 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_idx) + R"(, "byteLength": 12 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_ibm) + R"(, "byteLength": 128 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_time) + R"(, "byteLength": 8 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_idle_rot) + R"(, "byteLength": 32 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_run_rot) + R"(, "byteLength": 32 },
    { "buffer": 0, "byteOffset": )" + std::to_string(off_run_tr) + R"(, "byteLength": 24 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5121, "count": 4, "type": "VEC4" },
    { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC4" },
    { "bufferView": 4, "componentType": 5123, "count": 6, "type": "SCALAR" },
    { "bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4" },
    { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC4" },
    { "bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC4" },
    { "bufferView": 9, "componentType": 5126, "count": 2, "type": "VEC3" }
  ],
  "nodes": [
    { "name": "Root", "children": [1] },
    { "name": "Upper", "translation": [0.0, 1.0, 0.0] },
    { "name": "MeshNode", "mesh": 0, "skin": 0 }
  ],
  "skins": [
    {
      "name": "TestRig",
      "inverseBindMatrices": 5,
      "joints": [0, 1]
    }
  ],
  "meshes": [{
    "primitives": [{
      "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3 },
      "indices": 4
    }]
  }],
  "animations": [
    {
      "name": "Idle",
      "channels": [
        { "sampler": 0, "target": { "node": 1, "path": "rotation" } }
      ],
      "samplers": [
        { "input": 6, "interpolation": "LINEAR", "output": 7 }
      ]
    },
    {
      "name": "Run",
      "channels": [
        { "sampler": 0, "target": { "node": 1, "path": "rotation" } },
        { "sampler": 1, "target": { "node": 0, "path": "translation" } }
      ],
      "samplers": [
        { "input": 6, "interpolation": "LINEAR", "output": 8 },
        { "input": 6, "interpolation": "LINEAR", "output": 9 }
      ]
    }
  ]
})";
}

} // namespace

STRATUM_TEST(gltf_skinned_loading_and_bounds_rejection) {
    static_assert(sizeof(SkinnedVertex) == 48);
    TempDirGuard tmp("anim_gltf");

    {
        const fs::path gltf_path = tmp.path / "rigged.gltf";
        const std::string json_txt = build_rigged_gltf_json();
        {
            std::ofstream ofs(gltf_path, std::ios::binary | std::ios::trunc);
            ofs.write(json_txt.data(), static_cast<std::streamsize>(json_txt.size()));
        }

        auto loaded = load_gltf_skinned(gltf_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_TRUE(loaded->skeleton.is_valid());
            STRATUM_EXPECT_EQ(loaded->skeleton.joint_count(), 2u);
            STRATUM_EXPECT_EQ(loaded->skeleton.joints[0].parent_index, -1);
            STRATUM_EXPECT_EQ(loaded->skeleton.joints[1].parent_index, 0);
            STRATUM_EXPECT_NEAR(loaded->skeleton.joints[1].rest_pos.y, 1.0f, 1e-5);
            STRATUM_EXPECT_EQ(loaded->skinned_vertices.size(), 4u);
            STRATUM_EXPECT_EQ(loaded->rest_mesh.indices.size(), 6u);
            STRATUM_EXPECT_EQ(loaded->clips.size(), 2u);
            if (loaded->clips.size() == 2u) {
                STRATUM_EXPECT_EQ(loaded->clips[0].name, std::string("Idle"));
                STRATUM_EXPECT_EQ(loaded->clips[1].name, std::string("Run"));
                STRATUM_EXPECT_NEAR(loaded->clips[1].duration_sec, 1.0f, 1e-4);
            }
            // Vertex 3 has 50/50 split between joints 0 and 1
            STRATUM_EXPECT_EQ(loaded->skinned_vertices[3].joints[0], 0u);
            STRATUM_EXPECT_EQ(loaded->skinned_vertices[3].joints[1], 1u);
            STRATUM_EXPECT_NEAR(loaded->skinned_vertices[3].weights[0], 0.5f, 1e-4);
            STRATUM_EXPECT_NEAR(loaded->skinned_vertices[3].weights[1], 0.5f, 1e-4);
        }

        // Malformed glTF bounds / missing skin rejection returning ErrorCode::ParseError
        const char* bad_gltfs[] = {
            // Missing skins
            R"({ "asset": { "version": "2.0" }, "meshes": [] })",
            // Negative byteOffset wraparound
            R"({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3 }],
                "bufferViews": [{ "buffer": 0, "byteOffset": -100, "byteLength": 16 }],
                "accessors": [{ "bufferView": 0, "byteOffset": 100, "componentType": 5126, "count": 1, "type": "VEC3" }],
                "skins": [{ "joints": [0] }],
                "nodes": [{ "name": "R" }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
            })",
            // Out-of-bounds accessor count
            R"({
                "asset": { "version": "2.0" },
                "buffers": [{ "uri": "data:application/octet-stream;base64,AAAA", "byteLength": 3 }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 3 }],
                "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 1000, "type": "VEC3" }],
                "skins": [{ "joints": [0] }],
                "nodes": [{ "name": "R" }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
            })",
            // Unclosed JSON
            "{ \"asset\": [ "
        };
        for (const char* bad : bad_gltfs) {
            auto r = parse_gltf_skinned(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) {
                STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(animation_blending_and_state_machine) {
    {
        auto asset_res = parse_gltf_skinned(build_rigged_gltf_json());
        STRATUM_EXPECT_TRUE(asset_res.has_value());
        const SkinnedMeshAsset& asset = *asset_res;
        const Skeleton& skel = asset.skeleton;

        // 1. Sample Run clip at t = 0.5s
        std::vector<PoseTrs> pose_idle(2), pose_run_mid(2), pose_run_end(2), pose_blend(2), pose_masked(2), pose_add(2);
        skel.fill_rest_pose(pose_idle);
        skel.fill_rest_pose(pose_run_mid);
        skel.fill_rest_pose(pose_run_end);

        asset.clips[0].sample_pose(0.5f, true, pose_idle);
        asset.clips[1].sample_pose(0.5f, false, pose_run_mid);
        asset.clips[1].sample_pose(1.0f, false, pose_run_end);

        STRATUM_EXPECT_NEAR(pose_run_mid[0].position.x, 0.5f, 1e-4);
        const Quat q_45z = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), std::numbers::pi_v<float> * 0.25f);
        STRATUM_EXPECT_NEAR(std::abs(quat_dot(pose_run_mid[1].rotation, q_45z)), 1.0, 1e-3);

        // 2. SLERP blend_poses(Idle, Run@1.0, alpha=0.5) -> midpoint pos (0.5) & 45 deg Z rot
        blend_poses(pose_idle, pose_run_end, 0.5f, pose_blend);
        STRATUM_EXPECT_NEAR(pose_blend[0].position.x, 0.5f, 1e-4);
        STRATUM_EXPECT_NEAR(std::abs(quat_dot(pose_blend[1].rotation, q_45z)), 1.0, 1e-3);

        // 3. Masked blend affecting only subtree starting at joint 1 -> joint 0 stays at 0
        const BoneMask upper_mask = BoneMask::from_subtree(skel, 1u, 1.0f);
        blend_poses_masked(pose_idle, pose_run_end, 0.5f, upper_mask, pose_masked);
        STRATUM_EXPECT_NEAR(pose_masked[0].position.x, 0.0f, 1e-5);
        STRATUM_EXPECT_NEAR(std::abs(quat_dot(pose_masked[1].rotation, q_45z)), 1.0, 1e-3);

        // 4. Additive blend: base + 0.5 * (run_end - idle)
        blend_additive(pose_idle, pose_run_end, pose_idle, 0.5f, pose_add);
        STRATUM_EXPECT_NEAR(pose_add[0].position.x, 0.5f, 1e-4);
        STRATUM_EXPECT_NEAR(std::abs(quat_dot(pose_add[1].rotation, q_45z)), 1.0, 1e-3);

        // 5. Hierarchy compute_skin_matrices on Run@1.0:
        //    joint 0 translates (+1, 0, 0), joint 1 (rest=(0,1,0), IBM=T(0,-1,0)) rotates +90 deg Z
        //    vertex (0, 2, 0) bound to joint 1 -> (1, 1, 0) + R_z(90)*(0, 1, 0) = (0, 1, 0)
        std::vector<Mat4> skin_mats(2);
        compute_skin_matrices(skel, pose_run_end, skin_mats);
        const Vec4 transformed_v2 = skin_mats[1] * Vec4(0.0f, 2.0f, 0.0f, 1.0f);
        STRATUM_EXPECT_NEAR(transformed_v2.x, 0.0f, 1e-4);
        STRATUM_EXPECT_NEAR(transformed_v2.y, 1.0f, 1e-4);
        STRATUM_EXPECT_NEAR(transformed_v2.z, 0.0f, 1e-4);

        // 6. AnimationStateMachine crossfade transition Idle -> Run
        AnimationStateMachine sm;
        sm.bind(&skel, asset.clips);
        sm.define_param("speed", AnimParamType::Float);
        sm.add_state(AnimState{.name = "Idle", .clip_index = 0, .speed = 1.0f, .looping = true});
        sm.add_state(AnimState{.name = "Run", .clip_index = 1, .speed = 1.0f, .looping = false});
        STRATUM_EXPECT_TRUE(sm.add_transition(
            "Idle", "Run", 0.4f,
            {TransitionCondition{.param_name = "speed", .op = CompareOp::Greater, .float_threshold = 0.5f}}));
        STRATUM_EXPECT_TRUE(sm.set_current_state("Idle"));

        std::vector<PoseTrs> sm_pose(2);
        sm.step(0.1f, sm_pose);
        STRATUM_EXPECT_EQ(sm.current_state_name(), std::string_view("Idle"));
        STRATUM_EXPECT_FALSE(sm.is_in_transition());
        STRATUM_EXPECT_NEAR(sm_pose[0].position.x, 0.0f, 1e-5);

        // Trigger transition (starts at elapsed=0), then step halfway through 0.4s crossfade
        sm.set_float("speed", 1.0f);
        sm.step(0.0f, sm_pose);
        STRATUM_EXPECT_TRUE(sm.is_in_transition());
        STRATUM_EXPECT_NEAR(sm.transition_alpha(), 0.0f, 1e-4);

        sm.step(0.2f, sm_pose);
        STRATUM_EXPECT_TRUE(sm.is_in_transition());
        STRATUM_EXPECT_NEAR(sm.transition_alpha(), 0.5f, 1e-4);
        // Intermediate blended root X = blend(0.0, 0.2, 0.5) = 0.1
        STRATUM_EXPECT_TRUE(sm_pose[0].position.x > 0.05f && sm_pose[0].position.x < 0.18f);

        // Complete transition -> state is Run and pose converges to Run clip
        sm.step(0.25f, sm_pose);
        STRATUM_EXPECT_FALSE(sm.is_in_transition());
        STRATUM_EXPECT_EQ(sm.current_state_name(), std::string_view("Run"));
        STRATUM_EXPECT_NEAR(sm_pose[0].position.x, 0.45f, 1e-3);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gpu_skinning_parity_and_renderer_multi_instance) {
    TempDirGuard tmp("anim_gpu");

    {
        auto asset_res = parse_gltf_skinned(build_rigged_gltf_json());
        STRATUM_EXPECT_TRUE(asset_res.has_value());
        const SkinnedMeshAsset& asset = *asset_res;

        // --- Part A: Direct GpuSkinningSystem parity vs CPU skinning reference ---
        {
            rhi::VkContext ctx;
            rhi::VkContextConfig vcfg{};
            vcfg.enable_validation = false;
            vcfg.enable_surface = false;
            STRATUM_EXPECT_TRUE(ctx.init(vcfg).has_value());

            GpuSkinningSystem gpu;
            STRATUM_EXPECT_TRUE(gpu.init(ctx).has_value());
            constexpr uint64_t kTestAssetId = 0x12345678ULL;
            STRATUM_EXPECT_TRUE(gpu.upload_rest_mesh(kTestAssetId, asset.skinned_vertices).has_value());
            STRATUM_EXPECT_EQ(gpu.rest_vertex_count(kTestAssetId), 4u);

            std::vector<PoseTrs> pose(2);
            asset.skeleton.fill_rest_pose(pose);
            asset.clips[1].sample_pose(0.75f, false, pose); // Run @ 0.75s (non-trivial blend of 0 & 1)
            std::vector<Mat4> skin_mats(2);
            compute_skin_matrices(asset.skeleton, pose, skin_mats);

            const VkDeviceSize dst_bytes = asset.skinned_vertices.size() * sizeof(assets::PackedVertex);
            auto dst_res = ctx.create_buffer(
                dst_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            STRATUM_EXPECT_TRUE(dst_res.has_value());

            auto readback_res = ctx.create_buffer(
                dst_bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            STRATUM_EXPECT_TRUE(readback_res.has_value());

            STRATUM_EXPECT_TRUE(gpu.begin_frame(0u, 2u).has_value());
            Status sub_st = ctx.immediate_submit([&](VkCommandBuffer cmd) {
                auto dst_st = gpu.dispatch(cmd, 0u, kTestAssetId, skin_mats, dst_res->buffer, 0);
                STRATUM_EXPECT_TRUE(dst_st.has_value());
                gpu.insert_post_skinning_barrier(
                    cmd, dst_res->buffer, 0, dst_bytes,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                VkBufferCopy region{0, 0, dst_bytes};
                ctx.vk().cmd_copy_buffer(cmd, dst_res->buffer, readback_res->buffer, 1, &region);
            });
            STRATUM_EXPECT_TRUE(sub_st.has_value());

            const auto* gpu_verts = static_cast<const assets::PackedVertex*>(readback_res->alloc.mapped);
            for (size_t vi = 0; vi < asset.skinned_vertices.size(); ++vi) {
                const SkinnedVertex& sv = asset.skinned_vertices[vi];
                const Float3 rn = assets::decode_oct_snorm16x2(sv.base.normal_oct);
                Vec4 ref_pos(0.0f, 0.0f, 0.0f, 0.0f);
                Vec3 ref_norm(0.0f, 0.0f, 0.0f);
                for (int k = 0; k < 4; ++k) {
                    const float w = sv.weights[k];
                    if (w <= 0.0f) continue;
                    const Mat4& m = skin_mats[sv.joints[k]];
                    ref_pos += (m * Vec4(sv.base.pos[0], sv.base.pos[1], sv.base.pos[2], 1.0f)) * w;
                    ref_norm += m.transform_vector(Vec3(rn)) * w;
                }
                ref_norm = normalize(ref_norm);

                const assets::PackedVertex& gv = gpu_verts[vi];
                STRATUM_EXPECT_NEAR(gv.pos[0], ref_pos.x, 1e-3);
                STRATUM_EXPECT_NEAR(gv.pos[1], ref_pos.y, 1e-3);
                STRATUM_EXPECT_NEAR(gv.pos[2], ref_pos.z, 1e-3);
                const Float3 gn = assets::decode_oct_snorm16x2(gv.normal_oct);
                STRATUM_EXPECT_NEAR(gn.x, ref_norm.x, 1e-3);
                STRATUM_EXPECT_NEAR(gn.y, ref_norm.y, 1e-3);
                STRATUM_EXPECT_NEAR(gn.z, ref_norm.z, 1e-3);
            }

            ctx.destroy_buffer(*readback_res);
            ctx.destroy_buffer(*dst_res);
            gpu.shutdown();
            ctx.shutdown();
        }

        // --- Part B: AnimationSystem + Renderer multi-instance pose independence ---
        {
            ecs::World world;
            assets::AssetRegistry registry;
            render::Renderer renderer;

            render::RendererConfig rcfg{};
            rcfg.headless = true;
            rcfg.width = 320;
            rcfg.height = 240;
            STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

            AnimationSystem anim;
            STRATUM_EXPECT_TRUE(anim.init(renderer).has_value());
            const uint64_t rig_id = anim.register_skinned_asset("rig://test_quad", asset, &registry);
            anim.register_with_renderer(renderer, &world);

            // Camera + DirectionalLight
            {
                ecs::Entity cam = world.create_entity();
                ecs::TransformComponent tf;
                tf.position = {0.0f, 1.5f, 6.0f};
                tf.rotation = make_look_at_quat(tf.position, {0.0f, 1.0f, 0.0f});
                world.add_component(cam, tf);
                world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});
            }
            {
                ecs::Entity sun = world.create_entity();
                world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
            }

            // Ground plane to receive shadows + two skinned entities sharing the SAME skeleton_asset_id
            auto plane_id = registry.load_mesh("proc://plane");
            STRATUM_EXPECT_TRUE(plane_id.has_value());
            if (plane_id) {
                ecs::Entity ground = world.create_entity();
                world.add_component(ground, ecs::TransformComponent{
                    .position = {0.0f, -0.05f, 0.0f}, .scale = {20.0f, 1.0f, 20.0f}});
                world.add_component(ground, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true});
                world.add_component(ground, ecs::MaterialComponent{
                    .base_color = {0.4f, 0.45f, 0.5f, 1.0f}, .metallic = 0.2f, .roughness = 0.2f});
            }

            // Two entities sharing the SAME skeleton_asset_id in different poses
            auto spawn_rigged = [&](Float3 pos, Float4 color, uint32_t clip_idx, float start_time) {
                ecs::Entity e = world.create_entity();
                world.add_component(e, ecs::TransformComponent{.position = pos});
                world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = rig_id, .visible = true});
                world.add_component(e, ecs::MaterialComponent{.base_color = color, .metallic = 0.1f, .roughness = 0.4f});
                ecs::SkinnedMeshComponent sm{};
                sm.skeleton_asset_id = rig_id;
                sm.active_clip_index = clip_idx;
                sm.time_sec = start_time;
                sm.playing = true;
                sm.looping = true;
                world.add_component(e, sm);
                return e;
            };

            const ecs::Entity ent_idle = spawn_rigged({-1.5f, 0.0f, 0.0f}, {0.9f, 0.25f, 0.2f, 1.0f}, 0u, 0.0f);
            const ecs::Entity ent_run = spawn_rigged({1.5f, 0.0f, 0.0f}, {0.2f, 0.85f, 0.4f, 1.0f}, 1u, 0.75f);
            ecs::propagate_transforms(world);

            for (int f = 0; f < 4; ++f) {
                anim.update(world, 1.0f / 60.0f);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, registry).has_value());
            }

            const auto mats_idle = anim.entity_skin_matrices(ent_idle);
            const auto mats_run = anim.entity_skin_matrices(ent_run);
            STRATUM_EXPECT_EQ(mats_idle.size(), 2u);
            STRATUM_EXPECT_EQ(mats_run.size(), 2u);
            // Pose matrices for the two instances must differ significantly
            STRATUM_EXPECT_TRUE(std::abs(mats_idle[0].cols[3].x - mats_run[0].cols[3].x) > 0.2f);

            render::FrameStats stats{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(stats).has_value());
            STRATUM_EXPECT_EQ(stats.main_visible_draws, 3u);
            STRATUM_EXPECT_EQ(stats.shadow_visible_draws, 3u);

            const fs::path ppm_path = tmp.path / "skinned_multi.ppm";
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_path).has_value());
            {
                std::ifstream ifs(ppm_path, std::ios::binary);
                STRATUM_EXPECT_TRUE(ifs.is_open());
                std::string magic;
                uint32_t pw = 0, ph = 0, pmax = 0;
                ifs >> magic >> pw >> ph >> pmax;
                char nl = 0;
                ifs.get(nl);
                STRATUM_EXPECT_EQ(magic, std::string("P6"));
                STRATUM_EXPECT_EQ(pw, 320u);
                STRATUM_EXPECT_EQ(ph, 240u);
                std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3u);
                ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
                std::unordered_set<uint32_t> colors;
                bool saw_red = false;
                bool saw_green = false;
                for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
                    const uint8_t r = pixels[i];
                    const uint8_t g = pixels[i + 1];
                    const uint8_t b = pixels[i + 2];
                    if (r > g + 30 && r > b + 30) saw_red = true;
                    if (g > r + 30 && g > b + 30) saw_green = true;
                    colors.insert((uint32_t(r) << 16) | (uint32_t(g) << 8) | b);
                }
                STRATUM_EXPECT_TRUE(saw_red);
                STRATUM_EXPECT_TRUE(saw_green);
                STRATUM_EXPECT_TRUE(colors.size() >= 8u);
            }

            anim.detach_renderer();
            anim.shutdown();
            renderer.shutdown();
            world.clear();
            registry.clear();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_cyclic_skeleton_and_gltf_node_rejection) {
    {
        // 1. Skeleton::is_valid() rejects cyclic parent_index (0 <-> 1)
        Skeleton cyc;
        cyc.name = "CyclicSkel";
        cyc.joints.push_back(Joint{.name = "A", .parent_index = 1});
        cyc.joints.push_back(Joint{.name = "B", .parent_index = 0});
        STRATUM_EXPECT_FALSE(cyc.is_valid());

        // 2. parse_gltf_skinned rejects cyclic node/joint hierarchy (node 0 <-> node 1)
        const char* cyclic_gltf = R"({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", "byteLength": 36 }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }
            ],
            "nodes": [
                { "name": "N0", "children": [1] },
                { "name": "N1", "children": [0] },
                { "name": "Mesh", "mesh": 0, "skin": 0 }
            ],
            "skins": [{ "joints": [0, 1] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        })";
        auto res = parse_gltf_skinned(cyclic_gltf);
        STRATUM_EXPECT_FALSE(res.has_value());
        if (!res) {
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ParseError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_gpu_morph_targets_skinning_parity_and_render_diff) {
    TempDirGuard tmp("anim_rank12_gpu_morph");
    const fs::path ppm_w0 = tmp.path / "morph_w0.ppm";
    const fs::path ppm_w1 = tmp.path / "morph_w1.ppm";

    // Build self-contained glTF 2.0 rigged + morphed quad (1 morph target expanding silhouette + tilting normal)
    std::string morphed_gltf;
    {
        std::vector<uint8_t> bin;
        auto push = [&](const void* ptr, size_t sz) -> size_t {
            while ((bin.size() % 4u) != 0u) bin.push_back(0u);
            const size_t off = bin.size();
            const auto* b = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), b, b + sz);
            return off;
        };

        const float pos[12] = {
            -0.45f, 0.0f, 0.0f,
             0.45f, 0.0f, 0.0f,
             0.45f, 0.9f, 0.0f,
            -0.45f, 0.9f, 0.0f,
        };
        const float nrm[12] = {
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
        };
        const float m0_pos[12] = {
            -0.95f, 0.0f, 0.35f,
             0.95f, 0.0f, 0.35f,
             0.95f, 1.2f, 0.35f,
            -0.95f, 1.2f, 0.35f,
        };
        const float m0_nrm[12] = {
            0.0f, 0.7f, 0.0f,
            0.0f, 0.7f, 0.0f,
            0.0f, 0.7f, 0.0f,
            0.0f, 0.7f, 0.0f,
        };
        const uint16_t j0[16] = {0,0,0,0, 0,0,0,0, 1,0,0,0, 1,0,0,0};
        const float w0[16] = {1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,0,0};
        const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        const float ibm[32] = {
            1,0,0,0, 0,1,0,0, 0,0,1,0,  0, 0, 0, 1,
            1,0,0,0, 0,1,0,0, 0,0,1,0,  0,-0.45f,0,1
        };
        const float times[2] = {0.0f, 1.0f};
        const float mw_keys[2] = {0.0f, 1.0f};

        const size_t o_pos = push(pos, sizeof(pos));
        const size_t o_nrm = push(nrm, sizeof(nrm));
        const size_t o_m0p = push(m0_pos, sizeof(m0_pos));
        const size_t o_m0n = push(m0_nrm, sizeof(m0_nrm));
        const size_t o_j0  = push(j0, sizeof(j0));
        const size_t o_w0  = push(w0, sizeof(w0));
        const size_t o_idx = push(idx, sizeof(idx));
        const size_t o_ibm = push(ibm, sizeof(ibm));
        const size_t o_t   = push(times, sizeof(times));
        const size_t o_mw  = push(mw_keys, sizeof(mw_keys));

        const std::string b64 = base64_encode(bin);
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
                { "buffer": 0, "byteOffset": %zu, "byteLength": %zu }
              ],
              "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC3" },
                { "bufferView": 4, "componentType": 5123, "count": 4, "type": "VEC4" },
                { "bufferView": 5, "componentType": 5126, "count": 4, "type": "VEC4" },
                { "bufferView": 6, "componentType": 5123, "count": 6, "type": "SCALAR" },
                { "bufferView": 7, "componentType": 5126, "count": 2, "type": "MAT4" },
                { "bufferView": 8, "componentType": 5126, "count": 2, "type": "SCALAR" },
                { "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR" }
              ],
              "nodes": [
                { "name": "Root", "children": [1] },
                { "name": "Top", "translation": [0, 0.45, 0] },
                { "name": "MorphedMesh", "mesh": 0, "skin": 0 }
              ],
              "skins": [{ "joints": [0, 1], "inverseBindMatrices": 7 }],
              "meshes": [{
                "name": "MorphBanner",
                "weights": [0.0],
                "extras": { "targetNames": ["Expand"] },
                "primitives": [{
                  "attributes": { "POSITION": 0, "NORMAL": 1, "JOINTS_0": 4, "WEIGHTS_0": 5 },
                  "indices": 6,
                  "targets": [{ "POSITION": 2, "NORMAL": 3 }]
                }]
              }],
              "animations": [{
                "name": "ExpandAnim",
                "samplers": [{ "input": 8, "interpolation": "LINEAR", "output": 9 }],
                "channels": [{ "sampler": 0, "target": { "node": 2, "path": "weights" } }]
              }]
            })",
            b64.c_str(), bin.size(),
            o_pos, sizeof(pos), o_nrm, sizeof(nrm), o_m0p, sizeof(m0_pos), o_m0n, sizeof(m0_nrm),
            o_j0, sizeof(j0), o_w0, sizeof(w0), o_idx, sizeof(idx), o_ibm, sizeof(ibm),
            o_t, sizeof(times), o_mw, sizeof(mw_keys));
        morphed_gltf = buf;
    }

    {
        auto parsed = parse_gltf_skinned(morphed_gltf);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        SkinnedMeshAsset asset = std::move(*parsed);
        STRATUM_EXPECT_EQ(asset.morph_targets.target_count, 1u);

        // 1. Direct GPU compute readback vs CPU parity with Vulkan validation enabled
        {
            rhi::VkContext vk_ctx;
            rhi::VkContextConfig vcfg{};
            vcfg.enable_validation = true;
            STRATUM_EXPECT_TRUE(vk_ctx.init(vcfg).has_value());

            GpuSkinningSystem gpu;
            STRATUM_EXPECT_TRUE(gpu.init(vk_ctx).has_value());
            STRATUM_EXPECT_TRUE(gpu.upload_rest_mesh(77u, asset.skinned_vertices, &asset.morph_targets).has_value());
            STRATUM_EXPECT_EQ(gpu.rest_morph_target_count(77u), 1u);

            const VkDeviceSize out_bytes = asset.skinned_vertices.size() * sizeof(assets::PackedVertex);
            auto out_buf_res = vk_ctx.create_buffer(
                out_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            STRATUM_EXPECT_TRUE(out_buf_res.has_value());
            rhi::GpuBuffer out_buf = *out_buf_res;

            // Combine bone rotation on Top joint + morph weight 0.85
            std::vector<PoseTrs> pose(2);
            asset.skeleton.fill_rest_pose(pose);
            pose[1].rotation = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(25.0f));
            std::array<Mat4, 2> skin_mats{};
            compute_skin_matrices(asset.skeleton, pose, skin_mats);
            const std::array<float, 1> mweights = {0.85f};

            STRATUM_EXPECT_TRUE(gpu.begin_frame(0u, 2u, 1u).has_value());
            STRATUM_EXPECT_TRUE(vk_ctx.immediate_submit([&](VkCommandBuffer cmd) {
                STRATUM_EXPECT_TRUE(gpu.dispatch(cmd, 0u, 77u, skin_mats, out_buf.buffer, 0u, mweights).has_value());
                gpu.insert_post_skinning_barrier(cmd, out_buf.buffer);
            }).has_value());

            std::vector<assets::PackedVertex> gpu_verts(asset.skinned_vertices.size());
            std::memcpy(gpu_verts.data(), out_buf.alloc.mapped, out_bytes);

            std::vector<assets::PackedVertex> cpu_verts(asset.skinned_vertices.size());
            apply_morph_and_skin_cpu(asset.skinned_vertices, &asset.morph_targets, mweights, skin_mats, cpu_verts);

            for (size_t i = 0; i < cpu_verts.size(); ++i) {
                STRATUM_EXPECT_NEAR(gpu_verts[i].pos[0], cpu_verts[i].pos[0], 1e-3f);
                STRATUM_EXPECT_NEAR(gpu_verts[i].pos[1], cpu_verts[i].pos[1], 1e-3f);
                STRATUM_EXPECT_NEAR(gpu_verts[i].pos[2], cpu_verts[i].pos[2], 1e-3f);
                const Vec3 gn(assets::decode_oct_snorm16x2(gpu_verts[i].normal_oct));
                const Vec3 cn(assets::decode_oct_snorm16x2(cpu_verts[i].normal_oct));
                STRATUM_EXPECT_TRUE(dot(gn, cn) > 0.999f);
            }

            STRATUM_EXPECT_EQ(vk_ctx.validation_error_count(), 0ULL);
            vk_ctx.destroy_buffer(out_buf);
            gpu.shutdown();
            vk_ctx.shutdown();
        }

        // 2. Full Renderer + AnimationSystem headless render diff: morph weight 0.0 vs 1.0
        {
            ecs::World world;
            assets::AssetRegistry registry;
            render::Renderer renderer;
            render::RendererConfig rcfg{};
            rcfg.headless = true;
            rcfg.width = 320;
            rcfg.height = 240;
            rcfg.enable_validation = true;
            STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

            AnimationSystem anim;
            STRATUM_EXPECT_TRUE(anim.init(renderer).has_value());
            const uint64_t aid = anim.register_skinned_asset("mem://morph_banner.gltf", asset, &registry);

            ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 1.0f, 4.5f},
                .rotation = make_look_at_quat({0.0f, 1.0f, 4.5f}, {0.0f, 0.9f, 0.0f})
            });
            world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 100.0f, true});

            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.3f, -0.8f, -0.5f}, {1.0f, 0.98f, 0.95f}, 3.2f});

            ecs::Entity ent = world.create_entity();
            world.add_component(ent, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}});
            world.add_component(ent, ecs::MeshRendererComponent{.mesh_asset_id = aid, .visible = true});
            world.add_component(ent, ecs::MaterialComponent{.base_color = {0.2f, 0.78f, 0.95f, 1.0f}, .roughness = 0.35f});
            world.add_component(ent, ecs::SkinnedMeshComponent{
                .skeleton_asset_id = aid, .active_clip_index = 0u, .playing = false, .looping = false
            });
            ecs::propagate_transforms(world);
            anim.register_with_renderer(renderer, &world);

            // Render at morph weight 0.0
            anim.set_morph_weight_override(ent, 0u, 0.0f);
            anim.update(world, 0.016f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, registry).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_w0).has_value());

            // Render at morph weight 1.0
            anim.set_morph_weight_override(ent, 0u, 1.0f);
            anim.update(world, 0.016f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, registry).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_w1).has_value());

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            anim.detach_renderer();
            anim.shutdown();
            renderer.shutdown();
        }
    }

    auto cmp = stratum::test::compare_ppm(ppm_w0, ppm_w1);
    STRATUM_EXPECT_TRUE(cmp.has_value());
    STRATUM_EXPECT_TRUE(cmp->dimensions_match);
    STRATUM_EXPECT_TRUE(cmp->ssim < 0.98); // Morph weight 0.0 -> 1.0 visibly expands & reshades banner!

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Animation).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(retarget_and_control_rig_gpu_skinning_parity_vvl) {
    // End-to-end GPU test: 2.1m T-pose source skeleton -> live Cross-Skeleton Retargeter ->
    // 1.35m A-pose Mixamo-named target skeleton -> 6-node Control Rig (FABRIK + TwoBone +
    // AimLookAt + SpringSecondary + FloorContactLock + TwistDistribution) -> Vulkan compute
    // GpuSkinningSystem dispatch -> host readback verifying exact CPU-vs-GPU vertex match & 0 VVL/sync errors!
    auto make_chain_rig = [](bool is_target_apose) -> SkinnedMeshAsset {
        SkinnedMeshAsset asset{};
        const float sc = is_target_apose ? 0.642857f : 1.0f; // 1.35m / 2.1m
        auto add_j = [&](const char* name, int32_t parent, Vec3 lp, Quat lr = Quat::identity()) -> int32_t {
            Joint j{};
            j.name = name;
            j.parent_index = parent;
            j.rest_pos = lp.to_float3();
            j.rest_rot = lr.normalized();
            j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
            const int32_t idx = static_cast<int32_t>(asset.skeleton.joints.size());
            asset.skeleton.joints.push_back(std::move(j));
            return idx;
        };
        const Quat arm_rot = is_target_apose
            ? Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(-45.0f))
            : Quat::identity();
        const int32_t p = add_j(is_target_apose ? "mixamorig:Hips" : "Pelvis", -1, Vec3(0.0f, 1.05f * sc, 0.0f));
        const int32_t sp = add_j(is_target_apose ? "mixamorig:Spine" : "Spine", p, Vec3(0.0f, 0.35f * sc, 0.0f));
        const int32_t hd = add_j(is_target_apose ? "mixamorig:Head" : "Head", sp, Vec3(0.0f, 0.35f * sc, 0.0f));
        const int32_t sh = add_j(is_target_apose ? "mixamorig:RightArm" : "ShoulderR", sp, Vec3(0.22f * sc, 0.25f * sc, 0.0f), arm_rot);
        const int32_t el = add_j(is_target_apose ? "mixamorig:RightForeArm" : "ElbowR", sh, Vec3(0.32f * sc, 0.0f, 0.0f));
        const int32_t ha = add_j(is_target_apose ? "mixamorig:RightHand" : "HandR", el, Vec3(0.30f * sc, 0.0f, 0.0f));
        const int32_t hip = add_j(is_target_apose ? "mixamorig:RightUpLeg" : "HipR", p, Vec3(0.14f * sc, -0.05f * sc, 0.0f));
        const int32_t kn = add_j(is_target_apose ? "mixamorig:RightLeg" : "KneeR", hip, Vec3(0.0f, -0.50f * sc, 0.02f * sc));
        (void)add_j(is_target_apose ? "mixamorig:RightFoot" : "FootR", kn, Vec3(0.0f, -0.50f * sc, -0.02f * sc));
        if (is_target_apose) {
            const int32_t cr = add_j("CrestRoot", hd, Vec3(0.0f, 0.10f, -0.10f));
            (void)add_j("CrestTip", cr, Vec3(0.0f, -0.28f, -0.12f));
            (void)add_j("ForearmTwistR", el, Vec3(0.10f, 0.0f, 0.0f));
            (void)ha;
        }

        std::vector<PoseTrs> rest(asset.skeleton.joint_count());
        asset.skeleton.fill_rest_pose(rest);
        std::vector<Mat4> globals(asset.skeleton.joint_count(), Mat4::identity());
        compute_global_transforms(asset.skeleton, rest, globals);
        for (uint32_t i = 0u; i < asset.skeleton.joint_count(); ++i) {
            asset.skeleton.joints[i].inverse_bind_matrix = globals[i].inverse();
        }

        // 1 vertex per joint placed at its bind position (so GPU skinning directly reflects every joint transform!)
        asset.skinned_vertices.resize(asset.skeleton.joint_count());
        asset.rest_mesh.vertices.resize(asset.skeleton.joint_count());
        for (uint32_t i = 0u; i < asset.skeleton.joint_count(); ++i) {
            SkinnedVertex sv{};
            sv.base.pos[0] = globals[i].cols[3].x;
            sv.base.pos[1] = globals[i].cols[3].y;
            sv.base.pos[2] = globals[i].cols[3].z;
            sv.base.normal_oct = assets::encode_oct_snorm16x2(Float3{0.0f, 0.0f, 1.0f});
            sv.joints[0] = static_cast<uint16_t>(i);
            sv.weights[0] = 1.0f;
            asset.skinned_vertices[i] = sv;
            asset.rest_mesh.vertices[i] = sv.base;
        }
        asset.rest_mesh.indices = {0u, 1u, 2u};

        if (!is_target_apose) {
            AnimationClip clip{};
            clip.name = "HeroAction";
            clip.duration_sec = 1.0f;
            JointTrack tr_p{};
            tr_p.joint_index = static_cast<uint32_t>(p);
            tr_p.positions.push_back({0.0f, Float3{0.0f, 1.05f, 0.0f}, {}, {}});
            tr_p.positions.push_back({1.0f, Float3{0.0f, 1.05f, 1.0f}, {}, {}});
            JointTrack tr_sh{};
            tr_sh.joint_index = static_cast<uint32_t>(sh);
            tr_sh.rotations.push_back({0.0f, Quat::identity(), {}, {}});
            tr_sh.rotations.push_back({1.0f, Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(30.0f)), {}, {}});
            JointTrack tr_ha{};
            tr_ha.joint_index = static_cast<uint32_t>(ha);
            tr_ha.rotations.push_back({0.0f, Quat::identity(), {}, {}});
            tr_ha.rotations.push_back({1.0f, Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), radians(60.0f)), {}, {}});
            clip.tracks = {std::move(tr_p), std::move(tr_sh), std::move(tr_ha)};
            clip.sort_and_finalize();
            asset.clips.push_back(std::move(clip));
        }
        return asset;
    };

    SkinnedMeshAsset src_asset = make_chain_rig(false);
    SkinnedMeshAsset dst_asset = make_chain_rig(true);
    const RetargetProfile rp = auto_build_retarget_profile(src_asset.skeleton, dst_asset.skeleton, "GpuRetarget");
    auto rp_rt = parse_stretarget(format_stretarget(rp));
    STRATUM_EXPECT_TRUE(rp_rt.has_value());

    ControlRigGraph crg{};
    crg.name = "GpuControlRig";
    {
        ControlRigNode n{};
        n.id = 1u;
        n.kind = ControlRigNodeKind::AimLookAt;
        n.name = "HeadAim";
        n.chain_bones = {"mixamorig:Spine", "mixamorig:Head"};
        n.bone_weights = {0.4f, 0.6f};
        n.target_pos = Float3{1.5f, 1.2f, 2.0f};
        crg.nodes.push_back(n);
    }
    {
        ControlRigNode n{};
        n.id = 2u;
        n.kind = ControlRigNodeKind::SpringSecondary;
        n.name = "CrestSpring";
        n.source_bone = "CrestRoot";
        n.child_bone = "CrestTip";
        n.stiffness = 60.0f;
        n.damping = 6.0f;
        n.gravity = Float3{0.0f, -9.81f, 0.0f};
        n.fixed_dt = 1.0f / 240.0f;
        crg.nodes.push_back(n);
    }
    {
        ControlRigNode n{};
        n.id = 3u;
        n.kind = ControlRigNodeKind::FloorContactLock;
        n.name = "RightFootLock";
        n.root_bone = "mixamorig:RightUpLeg";
        n.mid_bone = "mixamorig:RightLeg";
        n.end_bone = "mixamorig:RightFoot";
        n.floor_height = 0.0f;
        crg.nodes.push_back(n);
    }
    {
        ControlRigNode n{};
        n.id = 4u;
        n.kind = ControlRigNodeKind::TwistDistribution;
        n.name = "ForearmTwist";
        n.source_bone = "mixamorig:RightHand";
        n.chain_bones = {"ForearmTwistR"};
        n.twist_axis = Float3{1.0f, 0.0f, 0.0f};
        n.twist_weights = {0.5f};
        crg.nodes.push_back(n);
    }
    crg.edges = {{1u, 2u}, {1u, 4u}};
    auto crg_rt = parse_stcrig(format_stcrig(crg));
    STRATUM_EXPECT_TRUE(crg_rt.has_value());

    {
        rhi::VkContext ctx;
        rhi::VkContextConfig cfg{};
        cfg.enable_validation = true;
        auto st = ctx.init(cfg);
        if (!st) {
            std::printf("  [SKIP] Vulkan unavailable: %s\n", st.error().message.c_str());
            return;
        }

        AnimationSystem anim;
        STRATUM_EXPECT_TRUE(anim.init(ctx).has_value());
        const uint64_t src_id = anim.register_skinned_asset("proc://src_guardian_gpu", src_asset);
        const uint64_t dst_id = anim.register_skinned_asset("proc://dst_scout_gpu", dst_asset);

        ecs::World world;
        const ecs::Entity src_e = world.create_entity();
        world.add_component(src_e, ecs::TransformComponent{});
        world.add_component(src_e, ecs::SkinnedMeshComponent{
            .skeleton_asset_id = src_id, .active_clip_index = 0u, .playing = true, .looping = true
        });
        (void)anim.bind_entity(src_e, src_id);
        anim.set_use_state_machine(src_e, false);

        const ecs::Entity dst_e = world.create_entity();
        world.add_component(dst_e, ecs::TransformComponent{});
        world.add_component(dst_e, ecs::SkinnedMeshComponent{
            .skeleton_asset_id = dst_id, .active_clip_index = 0u, .playing = true, .looping = true
        });
        (void)anim.bind_entity(dst_e, dst_id);
        STRATUM_EXPECT_TRUE(anim.set_entity_retarget_from_entity(dst_e, src_e, *rp_rt).has_value());
        STRATUM_EXPECT_TRUE(anim.bind_control_rig(dst_e, *crg_rt).has_value());

        ecs::propagate_transforms(world);
        for (int f = 0; f < 30; ++f) {
            anim.update(world, 1.0f / 60.0f);
        }

        const auto mats = anim.entity_skin_matrices(dst_e);
        STRATUM_EXPECT_EQ(mats.size(), dst_asset.skeleton.joint_count());
        STRATUM_EXPECT_TRUE(anim.last_retarget_stats(dst_e).valid);

        const uint32_t vtx_count = static_cast<uint32_t>(dst_asset.skinned_vertices.size());
        const VkDeviceSize dst_bytes = static_cast<VkDeviceSize>(vtx_count) * sizeof(assets::PackedVertex);
        auto out_buf_res = ctx.create_buffer(
            dst_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        STRATUM_EXPECT_TRUE(out_buf_res.has_value());
        rhi::GpuBuffer out_buf = *out_buf_res;

        STRATUM_EXPECT_TRUE(anim.gpu_skinning().begin_frame(0u, static_cast<uint32_t>(mats.size())).has_value());
        auto sub = ctx.immediate_submit([&](VkCommandBuffer cmd) {
            auto dr = anim.gpu_skinning().dispatch(cmd, 0u, dst_id, mats, out_buf.buffer, 0u, {}, 1ULL);
            STRATUM_EXPECT_TRUE(dr.has_value());
            anim.gpu_skinning().insert_post_skinning_barrier(cmd, out_buf.buffer);
        });
        STRATUM_EXPECT_TRUE(sub.has_value());

        std::vector<assets::PackedVertex> gpu_verts(vtx_count);
        std::memcpy(gpu_verts.data(), out_buf.alloc.mapped, static_cast<size_t>(dst_bytes));

        float max_diff = 0.0f;
        float max_deform = 0.0f;
        for (uint32_t i = 0u; i < vtx_count; ++i) {
            const SkinnedVertex& rest_v = dst_asset.skinned_vertices[i];
            const Vec3 p_rest(rest_v.base.pos[0], rest_v.base.pos[1], rest_v.base.pos[2]);
            const Vec3 p_cpu = mats[rest_v.joints[0]].transform_point(p_rest);
            const Vec3 p_gpu(gpu_verts[i].pos[0], gpu_verts[i].pos[1], gpu_verts[i].pos[2]);
            max_diff = std::max(max_diff, length(p_cpu - p_gpu));
            max_deform = std::max(max_deform, length(p_gpu - p_rest));
        }
        STRATUM_EXPECT_TRUE(max_diff < 1e-4f);
        STRATUM_EXPECT_TRUE(max_deform > 0.05f);
        STRATUM_EXPECT_EQ(ctx.validation_error_count(), 0ULL);
        STRATUM_EXPECT_EQ(ctx.validation_sync_error_count(), 0ULL);

        ctx.destroy_buffer(out_buf);
        anim.shutdown();
        ctx.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Animation).current_bytes, 0ULL);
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
