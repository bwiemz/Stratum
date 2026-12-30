#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/animation_cpu.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/runtime/replay.hpp"
#include "stratum/runtime/simulation_session.hpp"
#if defined(STRATUM_NO_VULKAN)
#include "stratum/runtime/engine_runtime.hpp"
#endif
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scripting/script_system.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::runtime;
using namespace stratum::mcp;
using stratum::scene::JsonValue;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) +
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

void write_text_file(const fs::path& p, std::string_view text) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

JsonValue parse_json_ok(std::string_view txt) {
    auto r = scene::parse_json(txt);
    STRATUM_EXPECT_TRUE(r.has_value());
    return r ? std::move(*r) : JsonValue{};
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kChars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i < data.size()) {
        const uint32_t b0 = data[i++];
        const bool has1 = i < data.size();
        const uint32_t b1 = has1 ? data[i++] : 0u;
        const bool has2 = i < data.size();
        const uint32_t b2 = has2 ? data[i++] : 0u;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kChars[(triple >> 18) & 0x3Fu]);
        out.push_back(kChars[(triple >> 12) & 0x3Fu]);
        out.push_back(has1 ? kChars[(triple >> 6) & 0x3Fu] : '=');
        out.push_back(has2 ? kChars[triple & 0x3Fu] : '=');
    }
    return out;
}

// Self-contained 2-bone rigged glTF 2.0 with Idle + Run clips (root translation + upper-joint rotation)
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
        0, 1, 0, 0,
    };
    const float weights0[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.5f, 0.5f, 0.0f, 0.0f,
    };
    const uint16_t indices[6] = {0, 1, 2, 0, 2, 3};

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
    const float run_trans[6] = {0.0f, 0.0f, 0.0f, 1.2f, 0.0f, 0.0f};

    const size_t off_pos = append_bytes(pos, sizeof(pos));
    const size_t off_norm = append_bytes(norm, sizeof(norm));
    const size_t off_joints = append_bytes(joints0, sizeof(joints0));
    const size_t off_weights = append_bytes(weights0, sizeof(weights0));
    const size_t off_idx = append_bytes(indices, sizeof(indices));
    while (bin.size() % 4u != 0u) bin.push_back(0u);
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
      "name": "ParityRig",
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

struct RichParityFixture {
    fs::path root;
    fs::path scene_path;
    fs::path seq_path;
};

RichParityFixture create_rich_parity_fixture(const fs::path& root) {
    RichParityFixture f{};
    f.root = root;
    f.scene_path = root / "scenes" / "rich_parity.stscene";
    f.seq_path = root / "sequences" / "opening.stseq";

    // 1. Embedded rigged skeleton (.gltf)
    write_text_file(root / "assets" / "hero.gltf", build_rigged_gltf_json());

    // 2. AnimGraph (.stanim) exercising ClipSample + State + EventEmit + RootMotion
    write_text_file(root / "animations" / "hero.stanim", R"stanim(
anim_graph "ParityHeroGraph" {
  version: 1
  param "alert" Float = 0.0
  node 1 "RunClip" { kind: ClipSample, pos: [20, 40], clip: "Run", speed: 1.0, looping: true }
  node 2 "RunState" { kind: State, pos: [200, 40], entry: true }
  node 3 "StepEvents" {
    kind: EventEmit, pos: [380, 40]
    event: ["Run", 0.25, true, "footstep_l", 1.0]
    event: ["Run", 0.75, true, "footstep_r", 1.0]
  }
  node 4 "RootMotionNode" {
    kind: RootMotion, pos: [560, 40]
    root_bone: "Root", extract_xz: true, extract_y: false, extract_yaw: false, zero_extracted: true
  }
  node 5 "Out" { kind: OutputPose, pos: [740, 40] }
  link 1.pose -> 2.pose
  link 2.pose -> 3.pose
  link 3.pose -> 4.pose
  link 4.pose -> 5.pose
}
)stanim");

    // 3. VM script (.stscript) exercising variables, dt integration, held action (MoveRight)
    //    AND edge-triggered discrete action (on_action("Jump"))!
    write_text_file(root / "scripts" / "mover.stscript", R"stscript(
var ticks = 0.0
var right_ticks = 0.0
var jump_presses = 0.0
on_update {
  ticks = ticks + 1.0
  add_pos(0.4 * dt, 0.0, 0.0)
}
on_action_held("MoveRight") {
  right_ticks = right_ticks + 1.0
  add_pos(1.8 * dt, 0.0, 0.0)
}
on_action("Jump") {
  jump_presses = jump_presses + 1.0
  add_pos(0.0, 1.0, 0.0)
}
)stscript");

    // 4. Visual Blueprint (.stbp) exercising variables, Lerp, SetPosition, DoOnce, TriggerParticleBurst
    write_text_file(root / "scripts" / "portal_pedestal.stbp", R"stbp(
blueprint "ParityPortalPedestal" version 1 {
  var Float charge = 0
  var Bool unlocked = false
  var Float ticks = 0

  node 1 OnUpdate @(20, 40) { title "On Update" }
  node 2 Sequence @(200, 40) { title "Seq" }

  node 3 GetVar @(20, 180) { title "Get ticks" str "ticks" }
  node 4 FloatMath @(180, 180) { title "ticks+1" op "add" in b = Float(1) }
  node 5 SetVar @(360, 60) { title "Set ticks" str "ticks" }

  node 6 GetVar @(20, 260) { title "Get charge" str "charge" }
  node 7 FloatMath @(180, 260) { title "dt*1.25" op "mul" in b = Float(1.25) }
  node 8 FloatMath @(340, 260) { title "charge+d" op "add" }
  node 9 Clamp @(500, 260) { title "Clamp" in min = Float(0) in max = Float(1) }
  node 10 SetVar @(520, 60) { title "Set charge" str "charge" }

  node 11 GetVar @(20, 360) { title "Read charge" str "charge" }
  node 12 Lerp @(180, 360) { title "Y Lerp" in a = Float(0.8) in b = Float(2.0) }
  node 13 MakeVec3 @(340, 360) { title "Pos" in x = Float(5.0) in z = Float(-2.0) }
  node 14 SetPosition @(520, 180) { title "Elevate" }

  node 15 Compare @(180, 460) { title "charge>=0.5" op "ge" in b = Float(0.5) }
  node 16 Branch @(340, 460) { title "Charged?" }
  node 17 DoOnce @(500, 460) { title "Once" }
  node 18 SetVar @(660, 420) { title "Unlock" str "unlocked" in value = Bool(true) }
  node 19 TriggerParticleBurst @(660, 520) { title "Burst" str "SparksVfx" int 24 }

  exec 1.exec -> 2.exec
  exec 2.then_0 -> 5.exec
  exec 5.exec -> 10.exec
  exec 2.then_1 -> 14.exec
  exec 2.then_2 -> 16.exec
  exec 16.true -> 17.exec
  exec 17.completed -> 18.exec
  exec 18.exec -> 19.exec

  data 3.value -> 4.a
  data 4.result -> 5.value
  data 1.dt -> 7.a
  data 6.value -> 8.a
  data 7.result -> 8.b
  data 8.result -> 9.value
  data 9.result -> 10.value
  data 11.value -> 12.alpha
  data 12.result -> 13.y
  data 13.vec -> 14.pos
  data 11.value -> 15.a
  data 15.result -> 16.cond
}
)stbp");

    // 5. AI Behavior Tree (.stbt) reacting to AudioSystem hearing stimulus
    write_text_file(root / "ai" / "guard.stbt", R"stbt(
behavior_tree "ParityGuardBt" {
  version: 1
  root: 1
  node 1 "Root" {
    kind: Selector
    children: [2, 6]
  }
  node 2 "HasHeard" {
    kind: Condition
    children: [3]
    key: "has_target"
    op: ==
    value: Bool true
  }
  node 3 "Investigate" {
    kind: Sequence
    children: [4, 5]
  }
  node 4 "SetInvestigate" {
    kind: SetBlackboard
    key: "mode"
    value: String "investigate"
  }
  node 5 "MoveToSound" {
    kind: MoveTo
    target_key: "target_pos"
    target_pos: [0.0, 0.0, 0.0]
    arrival_tolerance: 0.5
    speed_scale: 1.0
  }
  node 6 "IdlePatrol" {
    kind: SetBlackboard
    key: "mode"
    value: String "patrol"
  }
}
)stbt");

    // 6. Sequence (.stseq) driving MovingDeck transform, Hero anim param, SparksVfx particle burst, and events
    write_text_file(f.seq_path, R"stseq(
sequence "RichParityOpening" {
  version: 1
  duration: 1.5
  loop: false

  transform_track "MovingDeck" {
    key { time: 0.0, pos: [0.0, 0.5, -4.0], rot: [0, 0, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "linear" }
    key { time: 1.0, pos: [3.0, 1.5, -4.0], rot: [0, 45, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "smoothstep" }
    key { time: 1.5, pos: [4.5, 1.5, -4.0], rot: [0, 90, 0], scale: [2.0, 0.25, 2.0], visible: true, easing: "linear" }
  }

  anim_cues {
    cue { time: 0.25, target: "Hero", param: "alert", value: 0.85 }
  }

  particle_cues {
    cue { time: 0.20, target: "SparksVfx", burst: 16 }
  }

  event_cues {
    cue { time: 0.0, name: "seq_begin", payload: "start" }
    cue { time: 0.5, name: "seq_mid", payload: "mid" }
  }
}
)stseq");

    // 7. Rich multi-subsystem .stscene referencing all assets above
    write_text_file(f.scene_path, R"stscene(
scene "Rank6RichParityScene" {
  version: 2
  settings {
    gravity: [0, -9.81, 0],
    ambient: [0.14, 0.16, 0.20],
    intro_sequence: "../sequences/opening.stseq"
  }

  camera "MainCamera" { pos: [0.0, 5.0, 12.0], look_at: [0.0, 1.0, 0.0], fov: 56, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.90], intensity: 2.5 }

  entity "Floor" {
    pos: [0, 0, 0], scale: [30, 1, 30]
    mesh: "proc://plane"
    physics: { body: static, mass: 0, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0, restitution: 0.2, friction: 0.8, collision_layer: 1, collision_mask: 15 }
  }

  entity "Crate" {
    pos: [-2.0, 1.5, 1.5], scale: [0.8, 0.8, 0.8]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.5, shape: box, half_extents: [0.4, 0.4, 0.4], restitution: 0.25, friction: 0.35, collision_layer: 1, collision_mask: 15 }
  }

  entity "Orb" {
    pos: [1.5, 3.0, 1.5], scale: [0.6, 0.6, 0.6]
    mesh: "proc://sphere"
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.3, restitution: 0.55, friction: 0.2, collision_layer: 1, collision_mask: 15 }
  }

  entity "GoalGate" {
    pos: [2.2, 1.0, 0.0], scale: [0.8, 2.0, 2.0]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.4, 1.0, 1.0], collision_layer: 4, collision_mask: 2, is_trigger: true }
  }

  entity "Hero" {
    pos: [-1.0, 0.92, 0.0]
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02, collision_layer: 2, collision_mask: 5 }
    skeleton: { uri: "../assets/hero.gltf", anim_graph: "../animations/hero.stanim", clip: 1, speed: 1.0, playing: true, looping: true }
  }

  entity "MovingDeck" {
    pos: [0.0, 0.5, -4.0], scale: [2.0, 0.25, 2.0]
    mesh: "proc://cube"
    physics: { body: kinematic, mass: 0, shape: box, half_extents: [1.0, 0.125, 1.0] }
  }

  entity "MoverScript" {
    pos: [0.0, 1.0, -1.5], scale: [0.5, 0.5, 0.5]
    mesh: "proc://cube"
    script: { uri: "../scripts/mover.stscript", kind: "vm", enabled: true }
  }

  entity "PortalPedestal" {
    pos: [5.0, 0.8, -2.0], scale: [0.7, 1.2, 0.7]
    mesh: "proc://cube"
    script: { uri: "../scripts/portal_pedestal.stbp", kind: "blueprint", enabled: true }
  }

  entity "AlarmBeacon" {
    pos: [4.0, 0.5, 3.0], scale: [0.4, 0.4, 0.4]
    mesh: "proc://sphere"
    audio: { uri: "audio://sine/440", volume: 0.9, looping: true, spatial: true, playing: true, min_distance: 1.0, max_distance: 25.0 }
  }

  entity "Guard" {
    pos: [-3.0, 0.5, 3.0], scale: [0.7, 1.0, 0.7]
    mesh: "proc://capsule"
    nav_agent: { radius: 0.35, height: 1.8, max_speed: 3.5, max_acceleration: 14.0, target: [4.0, 0.0, 3.0] }
    ai_agent: { behavior_tree: "../ai/guard.stbt", sight_range: 1.0, fov_deg: 90.0, eye_height: 0.8, hearing_range: 20.0, hearing_threshold: 0.05, memory_duration: 6.0, patrol_a: [-3.0, 0.0, 3.0], patrol_b: [0.0, 0.0, 3.0] }
  }

  entity "SparksVfx" {
    pos: [0.0, 1.2, 0.0]
    particle_emitter: {
      seed: 1337, max_particles: 160, spawn_rate: 45,
      lifetime_min: 0.35, lifetime_max: 0.70,
      shape: sphere, shape_radius: 0.25, emit_direction: [0, 1, 0],
      speed_min: 1.0, speed_max: 2.5, gravity_scale: 0.25, drag: 0.2,
      space: world, blend_mode: additive
    }
  }

  entity "BannerCloth" {
    pos: [-4.0, 2.5, -2.5]
    cloth: {
      cols: 5, rows: 5, width: 1.0, height: 1.5, bottom_width: 1.0,
      pin_mode: top_edge, wind_velocity: [3.2, 0.1, 0.4], wind_turbulence: 0.5,
      enable_self_collision: false, enable_tearing: false, use_gpu_compute: false
    }
  }

  entity "HeroHair" {
    pos: [-4.0, 1.8, 0.5]
    hair: {
      guide_strand_count: 6, points_per_strand: 5, child_strands_per_guide: 2,
      spline_subdivisions: 1, strand_length: 0.5, use_gpu_compute: false
    }
  }
}
)stscene");

    return f;
}

constexpr std::array<uint32_t, 4> kCheckpoints = {10u, 30u, 60u, 120u};
constexpr uint64_t kParitySeed = 4242ULL;

} // namespace

STRATUM_TEST(rank6_pure_cpu_rich_multi_subsystem_parity_mcp_vs_simulation_session) {
    TempDirGuard tmp("r6_cpu_rich_parity");
    const RichParityFixture fix = create_rich_parity_fixture(tmp.path);
    const fs::path replay_path = tmp.path / "mcp_rich.streplay";

    std::array<uint64_t, 4> mcp_hashes{};
    std::array<std::string, 4> mcp_hash_hex{};
    std::array<uint64_t, 4> sim60_hashes{};
    std::array<uint64_t, 4> sim30_replay_hashes{};
    std::array<uint64_t, 4> sim120_replay_hashes{};

    auto make_drives = [](bool include_impulse) -> std::vector<SimulationEntityDrive> {
        std::vector<SimulationEntityDrive> drives;
        SimulationEntityDrive hero{};
        hero.entity = "Hero";
        hero.has_move_vel = true;
        hero.move_vel = Float3{2.4f, -0.5f, 0.0f};
        drives.push_back(hero);

        SimulationEntityDrive crate{};
        crate.entity = "Crate";
        crate.has_force = true;
        crate.force = Float3{15.0f, 0.0f, 0.0f};
        if (include_impulse) {
            crate.has_impulse = true;
            crate.impulse = Float3{0.0f, 2.0f, 0.0f};
        }
        drives.push_back(crate);
        return drives;
    };

    // 1. MCP AuthoringSession (pure-CPU SimulationSession) recording Rank 5 .streplay
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = fix.root;
        cfg.scene_path = fix.scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
        const scene::SceneDocument pre_play_doc = sess.scene_doc();

        JsonValue play_args = JsonValue::make_object();
        play_args.set("seed", static_cast<uint64_t>(kParitySeed));
        play_args.set("sequence", "../sequences/opening.stseq");
        play_args.set("play_sequence", true);
        play_args.set("record_replay", replay_path.string());
        auto pres = sess.call_tool("runtime.play", play_args);
        STRATUM_EXPECT_TRUE(pres.has_value());

        uint32_t prev_tick = 0u;
        for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
            const uint32_t delta = kCheckpoints[ci] - prev_tick;
            const bool hold_right = (kCheckpoints[ci] <= 60u);
            const bool do_impulse = (ci == 0u);

            JsonValue step_args = parse_json_ok(std::string(R"({
                "ticks": )") + std::to_string(delta) + R"(,
                "inputs": [
                    {"action": "MoveRight", "pressed": )" + (hold_right ? "true" : "false") + R"(},
                    {"action": "Jump", "pressed": )" + (hold_right ? "true" : "false") + R"(},
                    {"entity": "Hero", "move_vel": [2.4, -0.5, 0.0]},
                    {"entity": "Crate", "force": [15.0, 0.0, 0.0])" +
                    (do_impulse ? R"(, "impulse": [0.0, 2.0, 0.0])" : "") + R"(}
                ]
            })");
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(sres->find("fixed_tick")->number_val, static_cast<double>(kCheckpoints[ci]));
                const uint64_t step_hash = std::stoull(sres->find("state_hash")->string_val, nullptr, 16);
                mcp_hashes[ci] = step_hash;
                mcp_hash_hex[ci] = sres->find("state_hash")->string_val;
                STRATUM_EXPECT_NE(step_hash, 0ULL);

                // runtime.inspect and runtime.assert agree with runtime.step's comprehensive hash
                auto ires = sess.call_tool("runtime.inspect", parse_json_ok(R"({"include_components": true})"));
                STRATUM_EXPECT_TRUE(ires.has_value());
                if (ires) {
                    STRATUM_EXPECT_EQ(ires->find("state_hash")->string_val, sres->find("state_hash")->string_val);
                    const auto* subs = ires->find("subsystems");
                    STRATUM_EXPECT_TRUE(subs != nullptr && subs->is_object());
                    if (subs) {
                        const auto* pj = subs->find("particles");
                        const auto* aj = subs->find("animation");
                        const auto* aij = subs->find("ai");
                        const auto* sj = subs->find("scripts");
                        const auto* audj = subs->find("audio");
                        STRATUM_EXPECT_TRUE(pj && pj->find("particles_alive") && pj->find("particles_alive")->number_val > 0.0);
                        STRATUM_EXPECT_TRUE(aj && aj->find("bound_entities") && aj->find("bound_entities")->number_val >= 1.0);
                        STRATUM_EXPECT_TRUE(aij && aij->find("agent_count") && aij->find("agent_count")->number_val == 1.0);
                        STRATUM_EXPECT_TRUE(sj && sj->find("active") && sj->find("active")->bool_val);
                        STRATUM_EXPECT_TRUE(audj && audj->find("active") && audj->find("active")->bool_val);
                    }
                }
            }
            prev_tick = kCheckpoints[ci];
        }

        // Assert every subsystem mutated non-trivially inside MCP PlaySession
        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        const SimulationSession& ps = *sess.play_session();
        STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("Crate"))->position.x > -1.0f);
        STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("Hero"))->position.x > 3.0f);
        STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("MoverScript"))->position.x > 2.0f);
        STRATUM_EXPECT_NEAR(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("PortalPedestal"))->position.y, 2.0f, 1e-3f);
        STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("MovingDeck"))->position.x > 4.0f);
        STRATUM_EXPECT_TRUE(ps.particles().stats().particles_alive > 0u);
        STRATUM_EXPECT_TRUE(ps.sequence_player().cues_fired_total() >= 4u);

        // Verify AI Guard heard spatial AlarmBeacon audio stimulus and switched to investigate mode!
        const ecs::Entity guard_e = ps.entity_map().entities.at("Guard");
        STRATUM_EXPECT_TRUE(ps.ai() != nullptr);
        if (ps.ai()) {
            const auto* bb = ps.ai()->get_blackboard(guard_e);
            STRATUM_EXPECT_TRUE(bb != nullptr);
            if (bb) {
                STRATUM_EXPECT_TRUE(bb->get_bool("has_target").value_or(false));
                STRATUM_EXPECT_EQ(bb->get_string("mode").value_or(""), std::string("investigate"));
            }
        }
        const auto* guard_nav = ps.world().get<ecs::NavAgentComponent>(guard_e);
        STRATUM_EXPECT_TRUE(guard_nav != nullptr && guard_nav->has_target);
        if (guard_nav) {
            STRATUM_EXPECT_NEAR(guard_nav->target.x, 4.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(guard_nav->target.z, 3.0f, 1e-3f);
        }

        // Verify Blueprint unlocked variable + VM script ticks
        const ecs::Entity ped_e = ps.entity_map().entities.at("PortalPedestal");
        const ecs::Entity mover_e = ps.entity_map().entities.at("MoverScript");
        STRATUM_EXPECT_TRUE(ps.scripts() != nullptr);
        if (ps.scripts()) {
            bool found_unlocked = false;
            for (const auto& w : ps.scripts()->inspect_entity_variables(ps.world(), ped_e)) {
                if (w.name == "unlocked") {
                    found_unlocked = w.bool_val;
                }
            }
            STRATUM_EXPECT_TRUE(found_unlocked);

            // Verify VM script MoverScript updated its variables (ticks == 120, right_ticks == 60, jump_presses == 1!)
            // Edge-triggered on_action("Jump") MUST fire EXACTLY ONCE across ticks 0..59 while held!
            scripting::ScriptSystem::ScriptInstanceSnapshot mover_snap{};
            auto mres = ps.scripts()->capture_entity_script_state(ps.world(), mover_e, mover_snap);
            STRATUM_EXPECT_TRUE(mres.has_value() && *mres);
            float ticks_val = 0.0f;
            float right_val = 0.0f;
            float jump_val = 0.0f;
            const uint64_t h_ticks = fnv1a_64("ticks");
            const uint64_t h_right = fnv1a_64("right_ticks");
            const uint64_t h_jump = fnv1a_64("jump_presses");
            for (const auto& v : mover_snap.vm_vars) {
                if (v.name_hash == h_ticks) ticks_val = v.value;
                if (v.name_hash == h_right) right_val = v.value;
                if (v.name_hash == h_jump) jump_val = v.value;
            }
            STRATUM_EXPECT_NEAR(ticks_val, 120.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(right_val, 60.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(jump_val, 1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(ps.world().get<ecs::TransformComponent>(mover_e)->position.y, 2.0f, 1e-3f);
        }

        // Verify Cloth & Hair CPU XPBD stepped all 120 ticks
        const auto* cloth_c = ps.world().get<ecs::ClothComponent>(ps.entity_map().entities.at("BannerCloth"));
        const auto* hair_c = ps.world().get<ecs::HairComponent>(ps.entity_map().entities.at("HeroHair"));
        STRATUM_EXPECT_TRUE(cloth_c != nullptr && physics::get_cloth_sim(*cloth_c) != nullptr);
        STRATUM_EXPECT_TRUE(hair_c != nullptr && physics::get_hair_sim(*hair_c) != nullptr);
        if (cloth_c && physics::get_cloth_sim(*cloth_c)) {
            STRATUM_EXPECT_EQ(physics::get_cloth_sim(*cloth_c)->step_count(), 120u);
        }
        if (hair_c && physics::get_hair_sim(*hair_c)) {
            STRATUM_EXPECT_EQ(physics::get_hair_sim(*hair_c)->step_count(), 120u);
        }

        // Verify Hero CC triggered GoalGate & runtime.assert passes (including state_hash_eq!)
        JsonValue assert_args = parse_json_ok(std::string(R"({
            "assertions": [
                {"type": "trigger_occurred", "entity": "Hero", "other_entity": "GoalGate", "expected": true},
                {"type": "state_hash_eq", "expected": ")") + mcp_hash_hex[3] + R"("}
            ]
        })");
        auto ares = sess.call_tool("runtime.assert", assert_args);
        STRATUM_EXPECT_TRUE(ares.has_value() && ares->find("passed")->bool_val);

        // Stop Play writes .streplay and leaves authoring document untouched
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_json_ok(R"({"stop": true})")).has_value());
        STRATUM_EXPECT_TRUE(sess.scene_doc() == pre_play_doc);
        STRATUM_EXPECT_TRUE(fs::exists(replay_path) && fs::file_size(replay_path) > 0u);
        sess.shutdown();
    }

    // 2. Standalone Pure-CPU SimulationSession @ 60 Hz (step_exact_ticks)
    {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_ui = false;
        scfg.rng_seed = kParitySeed;
        scfg.scene_path = fix.scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(sim.load_sequence(fix.seq_path, "../sequences/opening.stseq").has_value());
        STRATUM_EXPECT_TRUE(sim.play_sequence(true).has_value());

        uint32_t prev_tick = 0u;
        for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
            const uint32_t delta = kCheckpoints[ci] - prev_tick;
            const bool hold_right = (kCheckpoints[ci] <= 60u);
            sim.input().begin_frame();
            sim.input().inject_action(platform::ActionId::MoveRight, hold_right);
            sim.input().inject_action(platform::ActionId::Jump, hold_right);
            sim.set_entity_drives(make_drives(ci == 0u));
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(delta).has_value());
            sim.clear_entity_drives();
            sim60_hashes[ci] = sim.compute_simulation_state_hash();
            prev_tick = kCheckpoints[ci];
        }
        sim.shutdown();
    }

    // 3. Standalone Pure-CPU SimulationSession @ 30 Hz and @ 120 Hz replaying MCP's .streplay
    //    (proves BOTH cross-surface parity AND frame-rate independence AND strict Rank 5 verification!)
    auto run_replay_at_fps = [&](uint32_t fps, std::array<uint64_t, 4>& out_hashes) {
        ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());

        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_ui = false;
        scfg.rng_seed = kParitySeed;
        scfg.scene_path = fix.scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(sim.load_sequence(fix.seq_path, "../sequences/opening.stseq").has_value());
        STRATUM_EXPECT_TRUE(sim.play_sequence(true).has_value());
        STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player).has_value());

        const float raw_dt = 1.0f / static_cast<float>(fps);
        bool impulse_done = false;
        size_t next_cp = 0u;
        const uint32_t total_frames = fps * 2u; // 2.0 seconds == 120 fixed ticks
        for (uint32_t f = 0u; f < total_frames; ++f) {
            const uint64_t before_tick = sim.clock().fixed_tick();
            sim.set_entity_drives(make_drives(!impulse_done));
            auto sres = sim.step_frame_simulation(raw_dt);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres && sres->fixed_ticks_executed > 0u) {
                impulse_done = true;
            }
            sim.clear_entity_drives();
            const uint64_t after_tick = sim.clock().fixed_tick();
            if (next_cp < kCheckpoints.size() && after_tick == kCheckpoints[next_cp] && after_tick != before_tick) {
                out_hashes[next_cp] = sim.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCheckpoints.size());
        auto vstat = sim.verify_active_replay_complete();
        STRATUM_EXPECT_TRUE(vstat.has_value());
        const ReplayVerifyResult& vr = player.verify_result();
        STRATUM_EXPECT_TRUE(vr.verified);
        STRATUM_EXPECT_EQ(vr.checkpoints_checked, 120u);
        STRATUM_EXPECT_EQ(vr.expected_checkpoints, 120u);
        STRATUM_EXPECT_EQ(vr.missing_checkpoints, 0u);
        STRATUM_EXPECT_TRUE(vr.completed_all_ticks);
        sim.shutdown();
    };

    run_replay_at_fps(30u, sim30_replay_hashes);
    run_replay_at_fps(120u, sim120_replay_hashes);

    for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
        STRATUM_EXPECT_EQ(sim60_hashes[ci], mcp_hashes[ci]);
        STRATUM_EXPECT_EQ(sim30_replay_hashes[ci], mcp_hashes[ci]);
        STRATUM_EXPECT_EQ(sim120_replay_hashes[ci], mcp_hashes[ci]);
    }
    // Verify simulation actually evolved between every checkpoint
    STRATUM_EXPECT_NE(mcp_hashes[0], mcp_hashes[1]);
    STRATUM_EXPECT_NE(mcp_hashes[1], mcp_hashes[2]);
    STRATUM_EXPECT_NE(mcp_hashes[2], mcp_hashes[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_pure_cpu_citadel_scene_parity) {
    const fs::path citadel_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo";
    const fs::path scene_path = citadel_root / "scenes" / "citadel.stscene";
    const fs::path seq_path = citadel_root / "sequences" / "citadel_intro.stseq";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(fs::exists(seq_path));

    std::array<uint64_t, 4> mcp_hashes{};
    std::array<std::string, 4> mcp_hash_hex{};
    std::array<uint64_t, 4> sim60_hashes{};
    std::array<uint64_t, 4> sim30_hashes{};

    auto make_citadel_drives = []() -> std::vector<SimulationEntityDrive> {
        SimulationEntityDrive p{};
        p.entity = "Player";
        p.has_move_vel = true;
        p.move_vel = Float3{1.8f, -0.5f, 0.0f};
        SimulationEntityDrive orb{};
        orb.entity = "PhysicsOrb";
        orb.has_force = true;
        orb.force = Float3{12.0f, 0.0f, 0.0f};
        return {p, orb};
    };

    // 1. MCP AuthoringSession on real samples/stratum_demo/scenes/citadel.stscene
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = citadel_root;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        auto init_st = sess.init(cfg);
        if (!init_st) {
            std::fprintf(stderr, "MCP init failed on citadel.stscene: %s\n", init_st.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_st.has_value());

        JsonValue play_args = JsonValue::make_object();
        play_args.set("seed", static_cast<uint64_t>(kParitySeed));
        play_args.set("sequence", "../sequences/citadel_intro.stseq");
        play_args.set("play_sequence", true);
        auto play_st = sess.call_tool("runtime.play", play_args);
        if (!play_st) {
            std::fprintf(stderr, "MCP runtime.play failed on citadel.stscene: %s\n", play_st.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(play_st.has_value());

        uint32_t prev_tick = 0u;
        for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
            const uint32_t delta = kCheckpoints[ci] - prev_tick;
            JsonValue step_args = parse_json_ok(std::string(R"({
                "ticks": )") + std::to_string(delta) + R"(,
                "inputs": [
                    {"entity": "Player", "move_vel": [1.8, -0.5, 0.0]},
                    {"entity": "PhysicsOrb", "force": [12.0, 0.0, 0.0]}
                ]
            })");
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                mcp_hashes[ci] = std::stoull(sres->find("state_hash")->string_val, nullptr, 16);
                mcp_hash_hex[ci] = sres->find("state_hash")->string_val;
                STRATUM_EXPECT_NE(mcp_hashes[ci], 0ULL);
            }
            prev_tick = kCheckpoints[ci];
        }

        // Verify real Citadel subsystems actually ran in MCP
        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        if (const SimulationSession* ps_ptr = sess.play_session()) {
            const SimulationSession& ps = *ps_ptr;
            const ecs::Entity gate = ps.entity_map().entities.at("SanctumBeaconGate");
            const ecs::Entity player_e = ps.entity_map().entities.at("Player");
            const ecs::Entity orb_e = ps.entity_map().entities.at("PhysicsOrb");
            STRATUM_EXPECT_NEAR(ps.world().get<ecs::TransformComponent>(gate)->position.y, 2.75f, 1e-3f);
            STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(player_e)->position.x > -0.5f);
            STRATUM_EXPECT_TRUE(ps.world().get<ecs::TransformComponent>(orb_e)->position.x > 2.5f);
            STRATUM_EXPECT_TRUE(ps.particles().stats().particles_alive > 0u);
            STRATUM_EXPECT_TRUE(ps.ai() != nullptr && ps.ai()->agent_count() == 4u);
            if (ps.scripts()) {
                bool unlocked = false;
                for (const auto& w : ps.scripts()->inspect_entity_variables(ps.world(), gate)) {
                    if (w.name == "unlocked") {
                        unlocked = w.bool_val;
                    }
                }
                STRATUM_EXPECT_TRUE(unlocked);
            }
        }

        // Verify Player CC crossed CheckpointGate trigger & state_hash_eq passes in MCP!
        auto ares = sess.call_tool("runtime.assert", parse_json_ok(std::string(R"({
            "assertions": [
                {"type": "trigger_occurred", "entity": "Player", "other_entity": "CheckpointGate", "expected": true},
                {"type": "state_hash_eq", "expected": ")") + mcp_hash_hex[3] + R"("}
            ]
        })"));
        STRATUM_EXPECT_TRUE(ares.has_value() && ares->find("passed")->bool_val);

        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_json_ok(R"({"stop": true})")).has_value());
        sess.shutdown();
    }

    // 2. Standalone SimulationSession @ 60 Hz & @ 30 Hz on citadel.stscene
    auto run_citadel_sim = [&](uint32_t fps, std::array<uint64_t, 4>& out_hashes) {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_ui = false;
        scfg.rng_seed = kParitySeed;
        scfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(sim.load_sequence(seq_path, "../sequences/citadel_intro.stseq").has_value());
        STRATUM_EXPECT_TRUE(sim.play_sequence(true).has_value());

        sim.set_entity_drives(make_citadel_drives());
        const float raw_dt = 1.0f / static_cast<float>(fps);
        const uint32_t total_frames = fps * 2u;
        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < total_frames; ++f) {
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(raw_dt).has_value());
            if (next_cp < kCheckpoints.size() && sim.clock().fixed_tick() == kCheckpoints[next_cp]) {
                out_hashes[next_cp] = sim.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCheckpoints.size());
        sim.clear_entity_drives();
        sim.shutdown();
    };

    run_citadel_sim(60u, sim60_hashes);
    run_citadel_sim(30u, sim30_hashes);

    for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
        STRATUM_EXPECT_EQ(sim60_hashes[ci], mcp_hashes[ci]);
        STRATUM_EXPECT_EQ(sim30_hashes[ci], mcp_hashes[ci]);
    }
    STRATUM_EXPECT_NE(mcp_hashes[0], mcp_hashes[1]);
    STRATUM_EXPECT_NE(mcp_hashes[1], mcp_hashes[2]);
    STRATUM_EXPECT_NE(mcp_hashes[2], mcp_hashes[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_cc_trigger_exact_once_and_edge_action_multislice_parity) {
    TempDirGuard tmp("r6_cc_dedup_edge");
    write_text_file(tmp.path / "scripts" / "jumper.stscript", R"stscript(
var presses = 0.0
var held = 0.0
on_action("Jump") {
  presses = presses + 1.0
  add_pos(1.0, 0.0, 0.0)
}
on_action_held("Jump") {
  held = held + 1.0
}
)stscript");

    const fs::path scene_path = tmp.path / "scenes" / "cc_dedup_edge.stscene";
    write_text_file(scene_path, R"stscene(
scene "CcDedupAndEdgeInput" {
  version: 2
  settings { gravity: [0, -9.81, 0] }
  camera "MainCamera" { pos: [0, 4, 10], look_at: [0, 1, 0], primary: true }
  entity "Floor" {
    pos: [0, 0, 0], scale: [30, 1, 30]
    mesh: "proc://plane"
    physics: { body: static, mass: 0, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0, collision_layer: 1, collision_mask: 15 }
  }
  entity "TriggerZone" {
    pos: [0.5, 1.0, 0.0], scale: [1.0, 2.0, 2.0]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.5, 1.0, 1.0], collision_layer: 4, collision_mask: 2, is_trigger: true }
  }
  entity "HeroNoProxy" {
    pos: [-0.8, 0.92, 0.0]
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02, collision_layer: 2, collision_mask: 5 }
  }
  entity "HeroWithProxy" {
    pos: [-0.8, 0.92, 4.0]
    physics: { body: kinematic, mass: 0, shape: capsule, radius: 0.35, half_height: 0.55, collision_layer: 2, collision_mask: 5 }
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35, skin_width: 0.02, collision_layer: 2, collision_mask: 5 }
  }
  entity "TriggerZoneProxy" {
    pos: [0.5, 1.0, 4.0], scale: [1.0, 2.0, 2.0]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.5, 1.0, 1.0], collision_layer: 4, collision_mask: 2, is_trigger: true }
  }
  entity "Jumper" {
    pos: [0.0, 1.0, -2.0]
    mesh: "proc://cube"
    script: { uri: "../scripts/jumper.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    // 1. MCP runtime.step(ticks=30) with single Jump press + both CCs moving through trigger zones
    uint64_t hash_ticks_mode = 0ULL;
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", JsonValue::make_object()).has_value());

        auto sres = sess.call_tool("runtime.step", parse_json_ok(R"({
            "ticks": 30,
            "inputs": [
                {"action": "Jump", "pressed": true},
                {"entity": "HeroNoProxy", "move_vel": [6.0, -0.5, 0.0]},
                {"entity": "HeroWithProxy", "move_vel": [6.0, -0.5, 0.0]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(sres.has_value());
        uint32_t reported_trigger_count = 0u;
        if (sres) {
            hash_ticks_mode = std::stoull(sres->find("state_hash")->string_val, nullptr, 16);
            if (const auto* tc = sres->find("trigger_events_count")) {
                reported_trigger_count = static_cast<uint32_t>(tc->number_val);
            }
        }

        // Verify Jumper fired on_action("Jump") EXACTLY ONCE (pos.x == 1.0) while held all 30 ticks!
        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        if (const SimulationSession* ps = sess.play_session()) {
            const ecs::Entity je = ps->entity_map().entities.at("Jumper");
            STRATUM_EXPECT_NEAR(ps->world().get<ecs::TransformComponent>(je)->position.x, 1.0f, 1e-4f);
            scripting::ScriptSystem::ScriptInstanceSnapshot snap{};
            STRATUM_EXPECT_TRUE(ps->scripts()->capture_entity_script_state(ps->world(), je, snap).has_value());
            float presses = 0.0f, held = 0.0f;
            for (const auto& v : snap.vm_vars) {
                if (v.name_hash == fnv1a_64("presses")) presses = v.value;
                if (v.name_hash == fnv1a_64("held")) held = v.value;
            }
            STRATUM_EXPECT_NEAR(presses, 1.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(held, 30.0f, 1e-4f);
        }

        // Verify physics.debug recorded ZERO duplicate trigger events for BOTH HeroNoProxy and HeroWithProxy!
        auto dres = sess.call_tool("physics.debug", parse_json_ok(R"({"include_events": true})"));
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            const auto* evs = dres->find("events");
            STRATUM_EXPECT_TRUE(evs != nullptr && evs->is_array());
            if (evs) {
                std::set<std::tuple<uint64_t, std::string, std::string, std::string>> seen;
                uint32_t no_proxy_enter = 0u, no_proxy_stay = 0u, no_proxy_exit = 0u;
                uint32_t proxy_enter = 0u, proxy_stay = 0u, proxy_exit = 0u;
                for (const auto& ev : evs->array_val) {
                    if (!ev.find("is_trigger") || !ev.find("is_trigger")->bool_val) continue;
                    const uint64_t t = static_cast<uint64_t>(ev.find("tick")->number_val);
                    const std::string etype = ev.find("type")->string_val;
                    std::string ea = ev.find("entity_a")->string_val;
                    std::string eb = ev.find("entity_b")->string_val;
                    if (eb < ea) std::swap(ea, eb);
                    const bool unique = seen.emplace(t, etype, ea, eb).second;
                    STRATUM_EXPECT_TRUE(unique);
                    if (ea == "HeroNoProxy" || eb == "HeroNoProxy") {
                        if (etype == "enter") ++no_proxy_enter;
                        if (etype == "stay") ++no_proxy_stay;
                        if (etype == "exit") ++no_proxy_exit;
                    }
                    if (ea == "HeroWithProxy" || eb == "HeroWithProxy") {
                        if (etype == "enter") ++proxy_enter;
                        if (etype == "stay") ++proxy_stay;
                        if (etype == "exit") ++proxy_exit;
                    }
                }
                STRATUM_EXPECT_EQ(no_proxy_enter, 1u);
                STRATUM_EXPECT_TRUE(no_proxy_stay >= 1u);
                STRATUM_EXPECT_EQ(no_proxy_exit, 1u);
                STRATUM_EXPECT_EQ(proxy_enter, 1u);
                STRATUM_EXPECT_TRUE(proxy_stay >= 1u);
                STRATUM_EXPECT_EQ(proxy_exit, 1u);
                STRATUM_EXPECT_EQ(reported_trigger_count, static_cast<uint32_t>(seen.size()));
            }
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_json_ok(R"({"stop": true})")).has_value());
        sess.shutdown();
    }

    // 2. MCP runtime.step(dt=0.5) multi-slice mode MUST produce bit-exact same state hash & presses == 1.0!
    uint64_t hash_dt_mode = 0ULL;
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", JsonValue::make_object()).has_value());

        auto sres = sess.call_tool("runtime.step", parse_json_ok(R"({
            "dt": 0.5,
            "inputs": [
                {"action": "Jump", "pressed": true},
                {"entity": "HeroNoProxy", "move_vel": [6.0, -0.5, 0.0]},
                {"entity": "HeroWithProxy", "move_vel": [6.0, -0.5, 0.0]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(sres.has_value());
        if (sres) {
            STRATUM_EXPECT_EQ(sres->find("fixed_tick")->number_val, 30.0);
            hash_dt_mode = std::stoull(sres->find("state_hash")->string_val, nullptr, 16);
        }
        if (const SimulationSession* ps = sess.play_session()) {
            const ecs::Entity je = ps->entity_map().entities.at("Jumper");
            STRATUM_EXPECT_NEAR(ps->world().get<ecs::TransformComponent>(je)->position.x, 1.0f, 1e-4f);
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_json_ok(R"({"stop": true})")).has_value());
        sess.shutdown();
    }

    // 3. Standalone SimulationSession stepped 1 frame/tick (60 FPS) & 2 ticks/frame (30 FPS) MUST match bit-for-bit!
    auto run_sim_fps = [&](uint32_t fps) -> uint64_t {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_ui = false;
        scfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        SimulationEntityDrive d1{}; d1.entity = "HeroNoProxy"; d1.has_move_vel = true; d1.move_vel = Float3{6.0f, -0.5f, 0.0f};
        SimulationEntityDrive d2{}; d2.entity = "HeroWithProxy"; d2.has_move_vel = true; d2.move_vel = Float3{6.0f, -0.5f, 0.0f};
        sim.set_entity_drives({d1, d2});
        const uint32_t frames = fps / 2u; // 0.5s == 30 fixed ticks
        for (uint32_t f = 0u; f < frames; ++f) {
            sim.input().begin_frame();
            sim.input().inject_action(platform::ActionId::Jump, true);
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / static_cast<float>(fps)).has_value());
        }
        STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 30ULL);
        const uint64_t h = sim.compute_simulation_state_hash();
        sim.shutdown();
        return h;
    };

    const uint64_t hash_sim60 = run_sim_fps(60u);
    const uint64_t hash_sim30 = run_sim_fps(30u);
    STRATUM_EXPECT_EQ(hash_dt_mode, hash_ticks_mode);
    STRATUM_EXPECT_EQ(hash_sim60, hash_ticks_mode);
    STRATUM_EXPECT_EQ(hash_sim30, hash_ticks_mode);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_pure_cpu_aether_citadel_courtyard_parity) {
    const fs::path citadel_root = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
    const fs::path scene_path = citadel_root / "scenes" / "level1_courtyard.stscene";
    const fs::path seq_path = citadel_root / "sequences" / "citadel_opening.stseq";
    STRATUM_EXPECT_TRUE(fs::exists(scene_path));
    STRATUM_EXPECT_TRUE(fs::exists(seq_path));

    // Register Aether Citadel's custom material node for the scope of this pure-CPU test
    struct ScopedAetherRelicGlowNode {
        bool owned = false;
        ScopedAetherRelicGlowNode() {
            auto& reg = scene::global_custom_material_node_registry();
            if (!reg.has_node("AetherRelicGlow")) {
                owned = reg.register_node(
                    "AetherRelicGlow",
                    [](const scene::CustomMaterialNodeEvalInput& in)
                        -> Result<scene::CustomMaterialNodeEvalOutput> {
                        scene::CustomMaterialNodeEvalOutput out{};
                        out.output_type = scene::MaterialPinType::Vec3;
                        out.glsl_expr = in.input_b_glsl.empty() ? "vec3(0.32, 0.98, 1.00)" : in.input_b_glsl;
                        out.cpu_rgb = in.cpu_b;
                        return out;
                    });
            }
        }
        ~ScopedAetherRelicGlowNode() {
            if (owned) {
                (void)scene::global_custom_material_node_registry().unregister_node("AetherRelicGlow");
            }
        }
    } relic_glow_guard;

    std::array<uint64_t, 4> mcp_hashes{};
    std::array<uint64_t, 4> sim60_hashes{};
    std::array<uint64_t, 4> sim30_hashes{};

    auto make_drives = []() -> std::vector<SimulationEntityDrive> {
        SimulationEntityDrive p{};
        p.entity = "Player";
        p.has_move_vel = true;
        p.move_vel = Float3{1.5f, -0.5f, 0.0f};
        SimulationEntityDrive orb{};
        orb.entity = "CcdOrb";
        orb.has_force = true;
        orb.force = Float3{12.0f, 0.0f, 0.0f};
        return {p, orb};
    };

    // 1. MCP AuthoringSession on unmodified samples/aether_citadel/scenes/level1_courtyard.stscene
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = citadel_root;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue play_args = JsonValue::make_object();
        play_args.set("seed", static_cast<uint64_t>(kParitySeed));
        play_args.set("sequence", "../sequences/citadel_opening.stseq");
        play_args.set("play_sequence", true);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", play_args).has_value());

        uint32_t prev_tick = 0u;
        for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
            const uint32_t delta = kCheckpoints[ci] - prev_tick;
            JsonValue step_args = parse_json_ok(std::string(R"({
                "ticks": )") + std::to_string(delta) + R"(,
                "inputs": [
                    {"entity": "Player", "move_vel": [1.5, -0.5, 0.0]},
                    {"entity": "CcdOrb", "force": [12.0, 0.0, 0.0]}
                ]
            })");
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                mcp_hashes[ci] = std::stoull(sres->find("state_hash")->string_val, nullptr, 16);
                STRATUM_EXPECT_NE(mcp_hashes[ci], 0ULL);
            }
            prev_tick = kCheckpoints[ci];
        }

        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        if (const SimulationSession* ps = sess.play_session()) {
            const ecs::Entity ped = ps->entity_map().entities.at("SanctumPortalPedestal");
            const ecs::Entity player_e = ps->entity_map().entities.at("Player");
            const ecs::Entity orb_e = ps->entity_map().entities.at("CcdOrb");
            STRATUM_EXPECT_NEAR(ps->world().get<ecs::TransformComponent>(ped)->position.y, 1.95f, 1e-3f);
            STRATUM_EXPECT_TRUE(ps->world().get<ecs::TransformComponent>(player_e)->position.x > -3.0f);
            STRATUM_EXPECT_TRUE(ps->world().get<ecs::TransformComponent>(orb_e)->position.x > 1.5f);
            STRATUM_EXPECT_TRUE(ps->particles().stats().particles_alive > 0u);
            STRATUM_EXPECT_TRUE(ps->ai() != nullptr && ps->ai()->agent_count() == 3u);
            if (ps->scripts()) {
                bool unlocked = false;
                for (const auto& w : ps->scripts()->inspect_entity_variables(ps->world(), ped)) {
                    if (w.name == "portal_unlocked") unlocked = w.bool_val;
                }
                STRATUM_EXPECT_TRUE(unlocked);
            }
        }
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_json_ok(R"({"stop": true})")).has_value());
        sess.shutdown();
    }

    // 2. Standalone SimulationSession @ 60 Hz & @ 30 Hz on level1_courtyard.stscene
    auto run_sim = [&](uint32_t fps, std::array<uint64_t, 4>& out_hashes) {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_ui = false;
        scfg.rng_seed = kParitySeed;
        scfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(sim.load_sequence(seq_path, "../sequences/citadel_opening.stseq").has_value());
        STRATUM_EXPECT_TRUE(sim.play_sequence(true).has_value());

        sim.set_entity_drives(make_drives());
        const float raw_dt = 1.0f / static_cast<float>(fps);
        const uint32_t total_frames = fps * 2u;
        size_t next_cp = 0u;
        for (uint32_t f = 0u; f < total_frames; ++f) {
            STRATUM_EXPECT_TRUE(sim.step_frame_simulation(raw_dt).has_value());
            if (next_cp < kCheckpoints.size() && sim.clock().fixed_tick() == kCheckpoints[next_cp]) {
                out_hashes[next_cp] = sim.compute_simulation_state_hash();
                ++next_cp;
            }
        }
        STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 120ULL);
        STRATUM_EXPECT_EQ(next_cp, kCheckpoints.size());
        sim.clear_entity_drives();
        sim.shutdown();
    };

    run_sim(60u, sim60_hashes);
    run_sim(30u, sim30_hashes);

    for (size_t ci = 0; ci < kCheckpoints.size(); ++ci) {
        STRATUM_EXPECT_EQ(sim60_hashes[ci], mcp_hashes[ci]);
        STRATUM_EXPECT_EQ(sim30_hashes[ci], mcp_hashes[ci]);
    }
    STRATUM_EXPECT_NE(mcp_hashes[0], mcp_hashes[1]);
    STRATUM_EXPECT_NE(mcp_hashes[1], mcp_hashes[2]);
    STRATUM_EXPECT_NE(mcp_hashes[2], mcp_hashes[3]);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(custom_scheduler_systems_persist_and_sleeping_joint_save_parity) {
    {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_audio = false;
        scfg.enable_ui = false;
        scfg.enable_job_system = true;
        scfg.rng_seed = 0x501A2157ULL;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());

        // Reject invalid custom systems cleanly
        STRATUM_EXPECT_FALSE(sim.add_custom_system(ecs::SystemDesc{}).has_value());

        uint64_t wave_a_ticks = 0ULL;
        uint64_t wave_b_ticks = 0ULL;
        uint64_t wave_c_ticks = 0ULL;

        STRATUM_EXPECT_TRUE(sim.add_custom_system(
            ecs::SystemBuilder("CustomParallelA", ecs::SystemPhase::FixedPostPhysics)
                .write_resource("CustomResA")
                .after("AudioUpdate")
                .main_thread_only(false)
                .execute([&](ecs::SystemContext&) { ++wave_a_ticks; })
                .build()).has_value());
        STRATUM_EXPECT_TRUE(sim.add_custom_system(
            ecs::SystemBuilder("CustomParallelB", ecs::SystemPhase::FixedPostPhysics)
                .write_resource("CustomResB")
                .after("AudioUpdate")
                .main_thread_only(false)
                .execute([&](ecs::SystemContext&) { ++wave_b_ticks; })
                .build()).has_value());
        STRATUM_EXPECT_TRUE(sim.add_custom_system(
            ecs::SystemBuilder("CustomDependentC", ecs::SystemPhase::FixedPostPhysics)
                .read_resource("CustomResA")
                .read_resource("CustomResB")
                .write_resource("CustomResC")
                .after("CustomParallelA")
                .after("CustomParallelB")
                .main_thread_only(false)
                .execute([&](ecs::SystemContext&) { ++wave_c_ticks; })
                .build()).has_value());

        // Duplicate name and cyclic system MUST fail transactionally without losing valid systems
        STRATUM_EXPECT_FALSE(sim.add_custom_system(
            ecs::SystemBuilder("CustomParallelA", ecs::SystemPhase::FixedPostPhysics)
                .execute([](ecs::SystemContext&) {}).build()).has_value());
        STRATUM_EXPECT_FALSE(sim.add_custom_system(
            ecs::SystemBuilder("CustomCycleD", ecs::SystemPhase::FixedPostPhysics)
                .after("CustomDependentC")
                .before("CustomParallelA")
                .execute([](ecs::SystemContext&) {}).build()).has_value());
        STRATUM_EXPECT_EQ(sim.custom_system_count(), 3u);

        // Must persist across rebuild_scheduler()
        STRATUM_EXPECT_TRUE(sim.rebuild_scheduler().has_value());
        STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelA"));
        STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelB"));
        STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomDependentC"));

        uint32_t parallel_w = 0u;
        for (const auto& ph : sim.schedule_report().phases) {
            if (ph.phase == ecs::SystemPhase::FixedPostPhysics) {
                for (const auto& w : ph.waves) {
                    bool ha = false;
                    bool hb = false;
                    for (const std::string& n : w.systems) {
                        if (n == "CustomParallelA") ha = true;
                        if (n == "CustomParallelB") hb = true;
                    }
                    if (ha && hb) parallel_w = std::max(parallel_w, w.parallel_width);
                }
            }
        }
        STRATUM_EXPECT_TRUE(parallel_w >= 2u);

        // Verify sleeping HingeJoint dynamic body + touching sleeping BVH neighbor preserve
        // exact awake_count/sleeping_count stats AND bit-exact save/reload state hash,
        // AND awake-settling (sleep_timer > 0) jointed body preserves exact sleep countdown!
        scene::SceneDocument doc{};
        doc.name = "SleepingJointSaveTest";
        doc.settings.gravity = Float3{0.0f, -9.81f, 0.0f};
        {
            scene::SceneEntity floor{};
            floor.name = "Floor";
            floor.pos = Float3{0.0f, 0.0f, 0.0f};
            floor.physics = scene::ScenePhysics{
                .body = ecs::BodyType::Static, .mass = 0.0f,
                .shape = ecs::ShapeType::Plane, .plane_normal = Float3{0.0f, 1.0f, 0.0f}, .plane_offset = 0.0f
            };
            doc.entities.push_back(floor);

            scene::SceneEntity base{};
            base.name = "HingeBase";
            base.pos = Float3{0.0f, 0.5f, 0.0f};
            base.physics = scene::ScenePhysics{
                .body = ecs::BodyType::Static, .mass = 0.0f,
                .shape = ecs::ShapeType::Box, .half_extents = Float3{0.5f, 0.5f, 0.5f}
            };
            doc.entities.push_back(base);

            scene::SceneEntity arm{};
            arm.name = "HingeArm";
            arm.pos = Float3{0.0f, 1.5f, 0.0f};
            arm.physics = scene::ScenePhysics{
                .body = ecs::BodyType::Dynamic, .mass = 1.0f,
                .shape = ecs::ShapeType::Box, .half_extents = Float3{0.5f, 0.5f, 0.5f}
            };
            doc.entities.push_back(arm);

            // Touching neighbor resting directly atop HingeArm so wake_index() BFS would wake it!
            scene::SceneEntity neighbor{};
            neighbor.name = "TouchingNeighbor";
            neighbor.pos = Float3{0.0f, 2.5f, 0.0f};
            neighbor.physics = scene::ScenePhysics{
                .body = ecs::BodyType::Dynamic, .mass = 1.0f,
                .shape = ecs::ShapeType::Box, .half_extents = Float3{0.4f, 0.5f, 0.4f}
            };
            doc.entities.push_back(neighbor);
        }
        STRATUM_EXPECT_TRUE(sim.load_scene_document(doc).has_value());

        const ecs::Entity base_e = sim.entity_map().entities.at("HingeBase");
        const ecs::Entity arm_e = sim.entity_map().entities.at("HingeArm");
        const ecs::Entity nbr_e = sim.entity_map().entities.at("TouchingNeighbor");
        const auto* rb_base = sim.world().get<ecs::RigidBodyDescComponent>(base_e);
        const auto* rb_arm = sim.world().get<ecs::RigidBodyDescComponent>(arm_e);
        const auto* rb_nbr = sim.world().get<ecs::RigidBodyDescComponent>(nbr_e);
        STRATUM_EXPECT_TRUE(rb_base != nullptr && rb_arm != nullptr && rb_nbr != nullptr);
        physics::JointDesc jd{};
        jd.type = physics::JointType::Hinge;
        jd.body_a = rb_arm->body_handle;
        jd.body_b = rb_base->body_handle;
        jd.local_anchor_a = Vec3(0.0f, -0.5f, 0.0f);
        jd.local_anchor_b = Vec3(0.0f, 0.5f, 0.0f);
        jd.local_axis_a = Vec3(0.0f, 1.0f, 0.0f);
        jd.local_axis_b = Vec3(0.0f, 1.0f, 0.0f);
        STRATUM_EXPECT_NE(sim.physics().create_joint(jd), physics::kInvalidJoint);

        // Part A: Awake-but-settling jointed body (sleep_timer > 0, not yet sleeping) parity!
        // Step 15 ticks (0.25s < 0.5s threshold), snapshot, step 25 more ticks to cross sleep threshold,
        // then restore snapshot and step 25 more ticks — sleep state and hash MUST match bit-for-bit!
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(15u).has_value());
        STRATUM_EXPECT_FALSE(sim.physics().is_sleeping(rb_arm->body_handle));
        auto settling_save = sim.capture_save_data();
        STRATUM_EXPECT_TRUE(settling_save.has_value());
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(25u).has_value());
        const bool ref_arm_sleeping = sim.physics().is_sleeping(rb_arm->body_handle);
        const bool ref_nbr_sleeping = sim.physics().is_sleeping(rb_nbr->body_handle);
        const uint64_t ref_after_25_hash = sim.compute_simulation_state_hash();
        STRATUM_EXPECT_TRUE(ref_arm_sleeping);
        STRATUM_EXPECT_TRUE(ref_nbr_sleeping);
        if (settling_save.has_value()) {
            STRATUM_EXPECT_TRUE(sim.apply_save_data(*settling_save).has_value());
            STRATUM_EXPECT_FALSE(sim.physics().is_sleeping(rb_arm->body_handle));
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(25u).has_value());
            STRATUM_EXPECT_EQ(sim.physics().is_sleeping(rb_arm->body_handle), ref_arm_sleeping);
            STRATUM_EXPECT_EQ(sim.physics().is_sleeping(rb_nbr->body_handle), ref_nbr_sleeping);
            STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), ref_after_25_hash);
        }

        // Part B: Fully sleeping jointed body + touching sleeping BVH neighbor + exact awake/sleeping stats!
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(5u).has_value());
        STRATUM_EXPECT_EQ(wave_a_ticks, 70ULL);
        STRATUM_EXPECT_EQ(wave_b_ticks, 70ULL);
        STRATUM_EXPECT_EQ(wave_c_ticks, 70ULL);
        STRATUM_EXPECT_TRUE(sim.physics().is_sleeping(rb_arm->body_handle));
        STRATUM_EXPECT_TRUE(sim.physics().is_sleeping(rb_nbr->body_handle));

        const auto stats_before = sim.physics().stats();
        STRATUM_EXPECT_EQ(stats_before.sleeping_count, 2u);
        STRATUM_EXPECT_EQ(stats_before.awake_count, 0u);
        const uint64_t hash_before = sim.compute_simulation_state_hash();
        auto save_res = sim.capture_save_data();
        STRATUM_EXPECT_TRUE(save_res.has_value());
        if (save_res.has_value()) {
            sim.physics().wake_body(rb_arm->body_handle);
            sim.physics().set_angular_velocity(rb_arm->body_handle, Vec3(0.0f, 4.0f, 0.0f));
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(6u).has_value());
            STRATUM_EXPECT_NE(sim.compute_simulation_state_hash(), hash_before);

            STRATUM_EXPECT_TRUE(sim.apply_save_data(*save_res).has_value());
            STRATUM_EXPECT_TRUE(sim.physics().is_sleeping(rb_arm->body_handle));
            STRATUM_EXPECT_TRUE(sim.physics().is_sleeping(rb_nbr->body_handle));
            const auto stats_after = sim.physics().stats();
            STRATUM_EXPECT_EQ(stats_after.sleeping_count, stats_before.sleeping_count);
            STRATUM_EXPECT_EQ(stats_after.awake_count, stats_before.awake_count);
            STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), hash_before);
        }

        // Part C: Removing a dependency target ("CustomParallelA" while "CustomDependentC" has .after("CustomParallelA"))
        // MUST clear stale scheduler_ (never leaving removed system's lambda in scheduler_), fail cleanly on step,
        // and recover cleanly once dependent "CustomDependentC" is removed!
        STRATUM_EXPECT_TRUE(sim.remove_custom_system("CustomParallelA"));
        STRATUM_EXPECT_FALSE(sim.has_custom_system("CustomParallelA"));
        STRATUM_EXPECT_FALSE(sim.scheduler().has_system("CustomParallelA"));
        STRATUM_EXPECT_FALSE(sim.step_exact_ticks(1u).has_value());
        STRATUM_EXPECT_TRUE(sim.remove_custom_system("CustomDependentC"));
        STRATUM_EXPECT_FALSE(sim.has_custom_system("CustomDependentC"));
        STRATUM_EXPECT_EQ(sim.custom_system_count(), 1u);
        STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelB"));
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(2u).has_value());

#if defined(STRATUM_SAMPLE_PLUGIN_PATH)
        // Part D: Host custom systems MUST persist across load_plugin -> reload_plugin -> unload_plugin!
        {
            const uint64_t b_before = wave_b_ticks;
            auto lres = sim.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH);
            STRATUM_EXPECT_TRUE(lres.has_value());
            if (lres.has_value()) {
                STRATUM_EXPECT_TRUE(sim.has_custom_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.step_exact_ticks(2u).has_value());
                STRATUM_EXPECT_EQ(wave_b_ticks, b_before + 2ULL);

                auto rres = sim.reload_plugin(lres->name);
                STRATUM_EXPECT_TRUE(rres.has_value());
                STRATUM_EXPECT_TRUE(sim.has_custom_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.step_exact_ticks(2u).has_value());
                STRATUM_EXPECT_EQ(wave_b_ticks, b_before + 4ULL);

                STRATUM_EXPECT_TRUE(sim.unload_plugin(lres->name).has_value());
                STRATUM_EXPECT_TRUE(sim.has_custom_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.scheduler().has_system("CustomParallelB"));
                STRATUM_EXPECT_TRUE(sim.step_exact_ticks(2u).has_value());
                STRATUM_EXPECT_EQ(wave_b_ticks, b_before + 6ULL);
            }
        }
#endif

        sim.clear_custom_systems();
        STRATUM_EXPECT_EQ(sim.custom_system_count(), 0u);
        sim.shutdown();
    }

    // Part E: Pre-init() add_custom_system() survives initial init(); re-init() on an
    // already-initialized session clears custom systems cleanly!
    {
        SimulationSession sim;
        uint64_t pre_init_ticks = 0ULL;
        STRATUM_EXPECT_TRUE(sim.add_custom_system(
            ecs::SystemBuilder("PreInitHostSys", ecs::SystemPhase::FixedPostPhysics)
                .write_resource("PreInitRes")
                .execute([&](ecs::SystemContext&) { ++pre_init_ticks; })
                .build()).has_value());
        STRATUM_EXPECT_TRUE(sim.has_custom_system("PreInitHostSys"));

        SimulationSessionConfig cfg{};
        cfg.enable_audio = false;
        cfg.enable_ui = false;
        cfg.enable_ai = false;
        cfg.enable_scripts = false;
        cfg.enable_particles = false;
        cfg.enable_cloth_hair = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;
        STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim.has_custom_system("PreInitHostSys"));
        STRATUM_EXPECT_TRUE(sim.scheduler().has_system("PreInitHostSys"));
        STRATUM_EXPECT_TRUE(sim.step_exact_ticks(3u).has_value());
        STRATUM_EXPECT_EQ(pre_init_ticks, 3ULL);

        // Re-initializing an already-initialized session resets custom systems cleanly
        STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
        STRATUM_EXPECT_FALSE(sim.has_custom_system("PreInitHostSys"));
        STRATUM_EXPECT_EQ(sim.custom_system_count(), 0u);
        sim.shutdown();
    }

#if defined(STRATUM_NO_VULKAN)
    // Part F: CPU-only EngineRuntime transactional rollback (no premature on_scene_unloading),
    // pre-init custom systems, and disabled-renderer backend reporting ("none") parity!
    {
        TempDirGuard tmp("r6_cpu_rt_tx");
        EngineRuntime rt;
        uint64_t pre_sys_ticks = 0ULL;
        STRATUM_EXPECT_TRUE(rt.add_custom_system(
            ecs::SystemBuilder("CpuRtPreInitSys", ecs::SystemPhase::FixedPostPhysics)
                .write_resource("CpuRtPreInitRes")
                .execute([&](ecs::SystemContext&) { ++pre_sys_ticks; })
                .build()).has_value());

        RuntimeConfig cfg{};
        cfg.headless = true;
        cfg.enable_renderer = false;
        cfg.enable_audio = false;
        cfg.enable_ui = false;
        cfg.clock.fixed_dt = 1.0 / 60.0;

        uint32_t unload_count = 0u;
        uint32_t load_count = 0u;
        RuntimeHooks hooks{};
        hooks.on_scene_unloading = [&](EngineRuntime&) { ++unload_count; };
        hooks.on_scene_loaded = [&](EngineRuntime&) { ++load_count; };

        STRATUM_EXPECT_TRUE(rt.init(cfg, std::move(hooks)).has_value());
        STRATUM_EXPECT_EQ(rt.active_backend_name(), std::string_view("none"));
        STRATUM_EXPECT_EQ(rt.hardware_feature_report().backend, std::string("none"));
        STRATUM_EXPECT_TRUE(rt.has_custom_system("CpuRtPreInitSys"));

        scene::SceneDocument good_doc{};
        good_doc.name = "ValidCpuScene";
        {
            scene::SceneEntity e{};
            e.name = "Marker";
            e.pos = Float3{1.0f, 2.0f, 3.0f};
            good_doc.entities.push_back(e);
        }
        STRATUM_EXPECT_TRUE(rt.load_scene_document_transactional(good_doc).has_value());
        STRATUM_EXPECT_EQ(load_count, 1u);
        STRATUM_EXPECT_EQ(unload_count, 0u);

        STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(pre_sys_ticks, 1ULL);
        const uint64_t live_hash = rt.compute_simulation_state_hash();

        // Corrupt scene file load MUST fail WITHOUT firing on_scene_unloading!
        const fs::path bad_scene = tmp.path / "corrupt.stscene";
        write_text_file(bad_scene, "scene \"Bad\" { entity \"Broken\" { pos: [nan_err, 0, 0] }\n");
        STRATUM_EXPECT_FALSE(rt.load_scene_transactional(bad_scene, SceneTransitionMode::ReplaceWorld).has_value());
        STRATUM_EXPECT_EQ(unload_count, 0u);
        STRATUM_EXPECT_EQ(load_count, 1u);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), live_hash);

        // Missing dependency document load MUST also fail WITHOUT firing on_scene_unloading!
        scene::SceneDocument bad_doc{};
        bad_doc.name = "MissingScriptScene";
        {
            scene::SceneEntity e{};
            e.name = "BadScriptEnt";
            e.script = scene::SceneScript{.uri = "nonexistent_script_file.stscript", .kind = "vm", .enabled = true};
            bad_doc.entities.push_back(e);
        }
        STRATUM_EXPECT_FALSE(
            rt.load_scene_document_transactional(bad_doc, tmp.path, SceneTransitionMode::ReplaceWorld).has_value());
        STRATUM_EXPECT_EQ(unload_count, 0u);
        STRATUM_EXPECT_EQ(load_count, 1u);
        STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), live_hash);

        // Successful ReplaceWorld transition MUST fire on_scene_unloading once and on_scene_loaded once!
        scene::SceneDocument next_doc{};
        next_doc.name = "SecondValidCpuScene";
        STRATUM_EXPECT_TRUE(
            rt.load_scene_document_transactional(next_doc, tmp.path, SceneTransitionMode::ReplaceWorld).has_value());
        STRATUM_EXPECT_EQ(unload_count, 1u);
        STRATUM_EXPECT_EQ(load_count, 2u);

        rt.shutdown();
        STRATUM_EXPECT_EQ(unload_count, 2u);
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_cpu_exact_tick_budget_and_per_tick_hook_parity) {
    TempDirGuard tmp("r2_cpu_exact_tick");
    const fs::path script_path = tmp.path / "tick_parity.stscript";
    write_text_file(script_path, R"stscript(
var ticks = 0.0
var jump_edges = 0.0
on_update {
  ticks = ticks + 1.0
  add_pos(0.3 * dt, 0.0, 0.0)
}
on_action("Jump") {
  jump_edges = jump_edges + 1.0
  add_pos(0.0, 0.5, 0.0)
}
)stscript");

    scene::SceneDocument doc{};
    doc.name = "CpuExactTickParity";
    {
        scene::SceneEntity e{};
        e.name = "Actor";
        e.pos = Float3{0.0f, 1.0f, 0.0f};
        e.script = scene::SceneScript{.uri = script_path.filename().string(), .kind = "vm", .enabled = true};
        doc.entities.push_back(e);
    }

    auto inject_odd_script = [](platform::InputSystem& in, uint64_t tick) {
        in.inject_action(platform::ActionId::Jump, (tick == 1ULL || tick == 7ULL || tick == 69ULL || tick == 179ULL));
    };

    // Exact odd/even tick budgets (1, 7, 179, 180) across 30/60/120/240 FPS + step_exact_ticks parity
    for (uint64_t budget : std::array<uint64_t, 4>{1ULL, 7ULL, 179ULL, 180ULL}) {
        uint64_t exact_hash = 0ULL;
        {
            SimulationSession sim;
            SimulationSessionConfig cfg{};
            cfg.enable_audio = false;
            cfg.enable_ui = false;
            cfg.enable_ai = false;
            cfg.clock.fixed_dt = 1.0 / 60.0;
            cfg.clock.target_tick = budget;
            STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
            STRATUM_EXPECT_TRUE(sim.load_scene_document(doc, tmp.path).has_value());
            sim.set_before_fixed_tick_callback([&](uint64_t tick, float) {
                inject_odd_script(sim.input(), tick);
            });
            auto sres = sim.step_exact_ticks(static_cast<uint32_t>(budget + 10ULL));
            STRATUM_EXPECT_TRUE(sres.has_value());
            STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), budget);
            exact_hash = sim.compute_simulation_state_hash();
            sim.shutdown();
        }

        for (uint32_t fps : std::array<uint32_t, 4>{30u, 60u, 120u, 240u}) {
            SimulationSession sim;
            SimulationSessionConfig cfg{};
            cfg.enable_audio = false;
            cfg.enable_ui = false;
            cfg.enable_ai = false;
            cfg.clock.fixed_dt = 1.0 / 60.0;
            STRATUM_EXPECT_TRUE(sim.init(cfg).has_value());
            STRATUM_EXPECT_TRUE(sim.load_scene_document(doc, tmp.path).has_value());
            sim.set_target_tick(budget);
            sim.set_before_fixed_tick_callback([&](uint64_t tick, float) {
                inject_odd_script(sim.input(), tick);
            });
            const float dt = 1.0f / static_cast<float>(fps);
            const uint32_t cap = static_cast<uint32_t>(budget * 8ULL + 64ULL);
            uint32_t frames = 0u;
            while (!sim.target_tick_reached() && frames < cap) {
                auto sres = sim.step_frame_simulation(dt);
                STRATUM_EXPECT_TRUE(sres.has_value());
                if (!sres) break;
                ++frames;
            }
            STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), budget);
            STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), exact_hash);
            sim.shutdown();
        }

#if defined(STRATUM_NO_VULKAN)
        if (budget == 179ULL) {
            EngineRuntime rt;
            RuntimeConfig rcfg{};
            rcfg.headless = true;
            rcfg.enable_renderer = false;
            rcfg.enable_audio = false;
            rcfg.enable_ui = false;
            rcfg.enable_ai = false;
            rcfg.clock.fixed_dt = 1.0 / 60.0;
            RuntimeHooks hooks{};
            hooks.on_before_fixed_tick = [&](EngineRuntime& r, uint64_t tick, float) {
                inject_odd_script(r.input(), tick);
            };
            STRATUM_EXPECT_TRUE(rt.init(rcfg, std::move(hooks)).has_value());
            STRATUM_EXPECT_TRUE(rt.load_scene_document(doc, tmp.path).has_value());
            rt.set_target_tick(179ULL);
            uint32_t frames = 0u;
            while (!rt.target_tick_reached() && frames < 256u) {
                auto sres = rt.step_frame(1.0f / 30.0f);
                STRATUM_EXPECT_TRUE(sres.has_value());
                if (!sres) break;
                ++frames;
            }
            STRATUM_EXPECT_EQ(rt.clock().fixed_tick(), 179ULL);
            STRATUM_EXPECT_EQ(rt.compute_simulation_state_hash(), exact_hash);
            rt.shutdown();

            // Verify CPU-only EngineRuntime::run() terminates cleanly if target_tick is cleared mid-run
            // AND matches GPU EngineRuntime's !defer_input_begin_frame + quit_on_escape semantics!
            EngineRuntime rt2;
            RuntimeConfig rcfg2{};
            rcfg2.headless = true;
            rcfg2.enable_renderer = false;
            rcfg2.enable_audio = false;
            rcfg2.enable_ui = false;
            rcfg2.enable_ai = false;
            rcfg2.max_frames = 0u;
            rcfg2.clock.fixed_dt = 1.0 / 60.0;
            rcfg2.clock.target_tick = 10ULL;
            RuntimeHooks hooks2{};
            hooks2.on_fixed_update = [](EngineRuntime& r, float) {
                if (r.clock().fixed_tick() == 3ULL) {
                    r.clear_target_tick();
                }
            };
            STRATUM_EXPECT_TRUE(rt2.init(rcfg2, std::move(hooks2)).has_value());
            STRATUM_EXPECT_TRUE(rt2.run().has_value());
            STRATUM_EXPECT_EQ(rt2.clock().fixed_tick(), 3ULL);
            rt2.shutdown();
        }
#endif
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
