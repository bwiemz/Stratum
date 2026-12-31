#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/mcp_server.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <cerrno>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

using namespace stratum;
using namespace stratum::mcp;
using stratum::scene::JsonValue;

namespace {

namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        static uint64_t counter = 0;
        path = fs::temp_directory_path() /
               (std::string("stratum_") + prefix + "_" +
                std::to_string(stratum::core::os_pid()) + "_" +
                std::to_string(++counter));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text_file(const fs::path& p, std::string_view s) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// Writes a minimal valid binary .glb with 1 triangle mesh for asset.import testing.
void write_minimal_glb(const fs::path& out_path) {
    std::vector<uint8_t> bin;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bin.insert(bin.end(), b, b + n);
    };
    const float pos[9] = {0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f};
    const float nrm[9] = {0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f,  0.0f, 0.0f, 1.0f};
    const float uv[6]  = {0.0f, 0.0f,        1.0f, 0.0f,        0.0f, 1.0f};
    const uint16_t idx[3] = {0, 1, 2};
    push_bytes(pos, sizeof(pos)); // 0..36
    push_bytes(nrm, sizeof(nrm)); // 36..72
    push_bytes(uv, sizeof(uv));   // 72..96
    push_bytes(idx, sizeof(idx)); // 96..102
    while (bin.size() % 4u != 0u) bin.push_back(0u);

    std::string json =
        "{\"asset\":{\"version\":\"2.0\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"name\":\"Beacon\",\"mesh\":0}],"
        "\"meshes\":[{\"name\":\"BeaconMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2},\"indices\":3,\"material\":0}]}],"
        "\"materials\":[{\"name\":\"BeaconMat\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.8,0.4,0.2,1.0],\"metallicFactor\":0.2,\"roughnessFactor\":0.5}}],"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) + "}],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":72,\"byteLength\":24},"
        "{\"buffer\":0,\"byteOffset\":96,\"byteLength\":6}],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,0]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
        "{\"bufferView\":3,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}]}";
    while (json.size() % 4u != 0u) json.push_back(' ');

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size());
    std::vector<uint8_t> glb;
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        glb.insert(glb.end(), b, b + 4);
    };
    push_u32(0x46546C67u); // "glTF"
    push_u32(2u);
    push_u32(total_len);
    push_u32(static_cast<uint32_t>(json.size()));
    push_u32(0x4E4F534Au); // "JSON"
    glb.insert(glb.end(), json.begin(), json.end());
    push_u32(static_cast<uint32_t>(bin.size()));
    push_u32(0x004E4942u); // "BIN\0"
    glb.insert(glb.end(), bin.begin(), bin.end());

    if (out_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
}

JsonValue parse_ok(std::string_view text) {
    auto r = scene::parse_json(text);
    STRATUM_EXPECT_TRUE(r.has_value());
    return r ? *r : JsonValue{};
}

} // namespace

STRATUM_TEST(scene_query_patch_atomicity_diff_rollback_and_undo) {
    TempDir tmp("mcp_scene_ops");
    const fs::path scene_path = tmp.path / "arena.stscene";
    write_text_file(scene_path, R"stscene(
scene "McpArena" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [20, 1, 20]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [10, 0.5, 10] }
  }
}
)stscene");

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. scene.query baseline
        auto q0 = sess.call_tool("scene.query", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q0.has_value());
        STRATUM_EXPECT_EQ(q0->find("entity_count")->number_val, 1.0);
        STRATUM_EXPECT_EQ(q0->find("schema_version")->number_val, 2.0);

        // 2. Create named checkpoint before patching
        auto cp_res = sess.call_tool("scene.rollback", parse_ok(R"({"action":"create","checkpoint":"base"})"));
        STRATUM_EXPECT_TRUE(cp_res.has_value());

        // 3. Dry-run scene.patch validates & previews diff without mutating live scene!
        auto dry = sess.call_tool("scene.patch", parse_ok(R"({
            "dry_run": true,
            "label": "DryTest",
            "ops": [
                {"op": "add", "name": "Ghost", "pos": [1, 2, 3], "mesh": "proc://cube"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(dry.has_value());
        STRATUM_EXPECT_FALSE(dry->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(dry->find("dry_run")->bool_val);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u); // untouched!
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);

        // 4. Atomic rollback on invalid patch (valid add + broken missing mesh -> ZERO mutation!)
        auto bad_patch = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "BrokenBatch",
            "ops": [
                {"op": "add", "name": "GoodCube", "pos": [0, 2, 0], "mesh": "proc://cube"},
                {"op": "add_ui", "kind": "label", "name": "HudText", "text": "SHOULD NOT APPLY"},
                {"op": "add", "name": "BrokenMesh", "pos": [2, 2, 0], "mesh": "missing_file_xyz.obj"}
            ]
        })"));
        STRATUM_EXPECT_FALSE(bad_patch.has_value());
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u); // GoodCube NOT leaked!
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);
        STRATUM_EXPECT_FALSE(sess.ui().is_initialized()); // UI op NOT leaked!

        // 5. Valid multi-op atomic scene.patch (entity + child + component + HUD + light)
        auto good = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "AddCrateAndHud",
            "ops": [
                {"op": "add", "name": "Crate", "pos": [0, 2, 0], "mesh": "proc://cube",
                 "physics": {"body": "dynamic", "mass": 2.0, "shape": "box", "half_extents": [0.5, 0.5, 0.5]}},
                {"op": "add", "name": "CrateTop", "parent": "Crate", "pos": [0, 1, 0], "mesh": "proc://sphere"},
                {"op": "add_component", "entity": "Crate", "component": "material", "data": {"roughness": 0.25, "metallic": 0.6}},
                {"op": "add_light", "name": "FillLight", "type": "point", "pos": [3, 4, 2], "intensity": 5.0, "range": 15.0},
                {"op": "add_ui", "kind": "panel", "name": "HudPanel", "pos": [10, 10], "size": [200, 60]},
                {"op": "add_ui", "kind": "label", "name": "HudTitle", "parent": "HudPanel", "text": "SCORE 100"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(good.has_value());
        STRATUM_EXPECT_TRUE(good->find("applied")->bool_val);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 3u);
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_TRUE(sess.ui().is_initialized());

        // 6. Reparent cycle rejection
        auto cyc = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "reparent", "entity": "Crate", "parent": "CrateTop"}]
        })"));
        STRATUM_EXPECT_FALSE(cyc.has_value());
        STRATUM_EXPECT_EQ(cyc.error().code, ErrorCode::ValidationError);

        // 6b. Strict UI & add_component validation (unknown kind & wrong JSON types rejected!)
        auto bad_ui_kind = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_ui", "kind": "nonexistent_widget_xyz", "name": "BadW"}]
        })"));
        STRATUM_EXPECT_FALSE(bad_ui_kind.has_value());
        STRATUM_EXPECT_EQ(bad_ui_kind.error().code, ErrorCode::InvalidArgument);

        auto bad_ui_font = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_ui", "kind": "label", "name": "BadFont", "font_size": "not_a_number"}]
        })"));
        STRATUM_EXPECT_FALSE(bad_ui_font.has_value());
        STRATUM_EXPECT_EQ(bad_ui_font.error().code, ErrorCode::InvalidArgument);

        auto bad_ui_vis = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_ui", "kind": "panel", "name": "BadVis", "visible": "yes"}]
        })"));
        STRATUM_EXPECT_FALSE(bad_ui_vis.has_value());
        STRATUM_EXPECT_EQ(bad_ui_vis.error().code, ErrorCode::InvalidArgument);

        auto bad_comp_audio = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_component", "entity": "Crate", "component": "audio", "data": {"volume": "loud"}}]
        })"));
        STRATUM_EXPECT_FALSE(bad_comp_audio.has_value());
        STRATUM_EXPECT_EQ(bad_comp_audio.error().code, ErrorCode::InvalidArgument);

        auto bad_comp_script = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_component", "entity": "Crate", "component": "script", "data": {"enabled": "yes"}}]
        })"));
        STRATUM_EXPECT_FALSE(bad_comp_script.has_value());
        STRATUM_EXPECT_EQ(bad_comp_script.error().code, ErrorCode::InvalidArgument);

        auto bad_comp_net = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_component", "entity": "Crate", "component": "network", "data": {"net_id": "abc"}}]
        })"));
        STRATUM_EXPECT_FALSE(bad_comp_net.has_value());
        STRATUM_EXPECT_EQ(bad_comp_net.error().code, ErrorCode::InvalidArgument);

        auto bad_comp_skel = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_component", "entity": "Crate", "component": "skeleton", "data": {"clip": -1}}]
        })"));
        STRATUM_EXPECT_FALSE(bad_comp_skel.has_value());
        STRATUM_EXPECT_EQ(bad_comp_skel.error().code, ErrorCode::InvalidArgument);

        auto bad_comp_mesh = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "add_component", "entity": "Crate", "component": "mesh", "data": {"uri": 42}}]
        })"));
        STRATUM_EXPECT_FALSE(bad_comp_mesh.has_value());
        STRATUM_EXPECT_EQ(bad_comp_mesh.error().code, ErrorCode::InvalidArgument);

        // 6c. Relaxed verify_external_deps=false survives editor.undo/redo, scene.rollback(restore), AND runtime.play!
        auto relaxed_patch = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "AddPlaceholderScript",
            "verify_external_deps": false,
            "ops": [
                {"op": "add_component", "entity": "Crate", "component": "script", "data": {"uri": "scripts/placeholder_todo.stscript", "kind": "stscript", "enabled": true}},
                {"op": "add_component", "entity": "Crate", "component": "audio", "data": {"uri": "audio/placeholder_todo.wav", "volume": 0.75, "looping": false}}
            ]
        })"));
        STRATUM_EXPECT_TRUE(relaxed_patch.has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.rollback", parse_ok(R"({"action": "create", "checkpoint": "relaxed_cp"})")).has_value());

        // Second relaxed patch on top -> 2-step undo + 2-step redo must succeed cleanly!
        auto relaxed_patch2 = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "AddPlaceholderSkeleton",
            "verify_external_deps": false,
            "ops": [
                {"op": "add_component", "entity": "Crate", "component": "skeleton", "data": {"uri": "models/placeholder_rig.glb", "clip": 0, "playing": true}}
            ]
        })"));
        STRATUM_EXPECT_TRUE(relaxed_patch2.has_value());

        auto u_rel = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 2})"));
        STRATUM_EXPECT_TRUE(u_rel.has_value());
        STRATUM_EXPECT_EQ(u_rel->find("executed_steps")->number_val, 2.0);
        auto r_rel = sess.call_tool("editor.undo", parse_ok(R"({"direction": "redo", "steps": 2})"));
        STRATUM_EXPECT_TRUE(r_rel.has_value());
        STRATUM_EXPECT_EQ(r_rel->find("executed_steps")->number_val, 2.0);

        // Rollback to relaxed checkpoint also succeeds cleanly!
        auto u_rel2 = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 2})"));
        STRATUM_EXPECT_TRUE(u_rel2.has_value());
        auto rb_rel = sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "relaxed_cp"})"));
        STRATUM_EXPECT_TRUE(rb_rel.has_value());
        STRATUM_EXPECT_TRUE(rb_rel->find("restored")->bool_val);

        // runtime.play also respects relaxed dep state on already-committed scene!
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", JsonValue::make_object()).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"stop": true})")).has_value());

        // Restore back to strict baseline before continuing tests
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "base"})")).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", parse_ok(R"({
            "label": "AddCrateAndHud",
            "ops": [
                {"op": "add", "name": "Crate", "pos": [0, 2, 0], "mesh": "proc://cube",
                 "physics": {"body": "dynamic", "mass": 2.0, "shape": "box", "half_extents": [0.5, 0.5, 0.5]}},
                {"op": "add", "name": "CrateTop", "parent": "Crate", "pos": [0, 1, 0], "mesh": "proc://sphere"},
                {"op": "add_component", "entity": "Crate", "component": "material", "data": {"roughness": 0.25, "metallic": 0.6}},
                {"op": "add_light", "name": "FillLight", "type": "point", "pos": [3, 4, 2], "intensity": 5.0, "range": 15.0},
                {"op": "add_ui", "kind": "panel", "name": "HudPanel", "pos": [10, 10], "size": [200, 60]},
                {"op": "add_ui", "kind": "label", "name": "HudTitle", "parent": "HudPanel", "text": "SCORE 100"}
            ]
        })")).has_value());

        // 7. scene.query filtering by component & bounds
        auto q_phys = sess.call_tool("scene.query", parse_ok(R"({"component": "physics"})"));
        STRATUM_EXPECT_TRUE(q_phys.has_value());
        STRATUM_EXPECT_EQ(q_phys->find("entity_count")->number_val, 2.0); // Floor + Crate

        auto q_bounds = sess.call_tool("scene.query", parse_ok(R"({"bounds_min": [-1, 1.5, -1], "bounds_max": [1, 2.5, 1]})"));
        STRATUM_EXPECT_TRUE(q_bounds.has_value());
        STRATUM_EXPECT_EQ(q_bounds->find("entity_count")->number_val, 1.0); // Crate at world (0,2,0); CrateTop at world (0,3,0) excluded!

        auto q_bounds_obj = sess.call_tool("scene.query", parse_ok(R"({"bounds": {"min": [-1, 1.5, -1], "max": [1, 2.5, 1]}})"));
        STRATUM_EXPECT_TRUE(q_bounds_obj.has_value());
        STRATUM_EXPECT_EQ(q_bounds_obj->find("entity_count")->number_val, 1.0);

        // 8. scene.diff against disk and checkpoint
        auto diff_disk = sess.call_tool("scene.diff", parse_ok(R"({"against": "disk"})"));
        STRATUM_EXPECT_TRUE(diff_disk.has_value());
        STRATUM_EXPECT_TRUE(diff_disk->find("has_changes")->bool_val);
        STRATUM_EXPECT_EQ(diff_disk->find("added_entities")->array_val.size(), 2u);

        // 9. editor.undo & redo (including atomic UI undo/redo!)
        auto u1 = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1})"));
        STRATUM_EXPECT_TRUE(u1.has_value());
        STRATUM_EXPECT_EQ(u1->find("executed_steps")->number_val, 1.0);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_FALSE(sess.ui().is_initialized());

        auto r1 = sess.call_tool("editor.undo", parse_ok(R"({"direction": "redo", "steps": 1})"));
        STRATUM_EXPECT_TRUE(r1.has_value());
        STRATUM_EXPECT_EQ(r1->find("executed_steps")->number_val, 1.0);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 3u);
        STRATUM_EXPECT_TRUE(sess.ui().is_initialized());

        // 10. scene.rollback restore checkpoint + disk rollback + missing scene error check
        auto rb = sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "base"})"));
        STRATUM_EXPECT_TRUE(rb.has_value());
        STRATUM_EXPECT_TRUE(rb->find("restored")->bool_val);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_FALSE(sess.ui().is_initialized());

        // Disk rollback also clears unsaved UI widgets cleanly
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", parse_ok(R"({"ops":[{"op":"add_ui","kind":"panel","name":"UnsavedUi"}]})")).has_value());
        STRATUM_EXPECT_TRUE(sess.ui().is_initialized());
        auto rbd = sess.call_tool("scene.rollback", parse_ok(R"({"action": "disk"})"));
        STRATUM_EXPECT_TRUE(rbd.has_value());
        STRATUM_EXPECT_FALSE(sess.ui().is_initialized());

        // 11. render.capture returns ErrorCode::Unsupported cleanly in CPU-only session;
        //     render.capabilities returns honest CPU-only report and rejects explicit GPU selector.
        auto cap = sess.call_tool("render.capture", parse_ok(R"({"out_path": "out.ppm"})"));
        STRATUM_EXPECT_FALSE(cap.has_value());
        STRATUM_EXPECT_EQ(cap.error().code, ErrorCode::Unsupported);

        auto caps_cpu = sess.call_tool("render.capabilities", parse_ok(R"({})"));
        STRATUM_EXPECT_TRUE(caps_cpu.has_value());
        if (caps_cpu) {
            STRATUM_EXPECT_EQ(caps_cpu->find("active_backend")->string_val, std::string("software"));
            STRATUM_EXPECT_FALSE(caps_cpu->find("vulkan_active")->bool_val);
            const auto* hfr = caps_cpu->find("hardware_feature_report");
            STRATUM_EXPECT_TRUE(hfr != nullptr && hfr->is_object());
            if (hfr && hfr->find("features")) {
                STRATUM_EXPECT_EQ(hfr->find("features")->array_val.size(), 13u);
            }
        }
        auto caps_gpu_err = sess.call_tool("render.capabilities", parse_ok(R"({"gpu": "0"})"));
        STRATUM_EXPECT_FALSE(caps_gpu_err.has_value());
        STRATUM_EXPECT_EQ(caps_gpu_err.error().code, ErrorCode::Unsupported);

        // Missing explicit scene path returns ErrorCode::NotFound
        AuthoringSession missing_sess;
        AuthoringSessionConfig mcfg{};
        mcfg.scene_path = tmp.path / "does_not_exist.stscene";
        auto mst = missing_sess.init(mcfg);
        STRATUM_EXPECT_FALSE(mst.has_value());
        STRATUM_EXPECT_EQ(mst.error().code, ErrorCode::NotFound);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(runtime_play_step_inspect_assert_physics_debug_profiler_import_and_package) {
    TempDir tmp("mcp_runtime_full");
    const fs::path glb_path = tmp.path / "raw" / "beacon.glb";
    const fs::path scene_path = tmp.path / "play_arena.stscene";
    const fs::path replay_path = tmp.path / "session.streplay";
    const fs::path dist_dir = tmp.path / "dist_bundle";
    write_minimal_glb(glb_path);

    write_text_file(scene_path, R"stscene(
scene "PlayArena" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.15] }
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Ground" {
    pos: [0, -0.5, 0], scale: [30, 1, 30]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [15, 0.5, 15] }
  }
  entity "Ball" {
    pos: [-3, 1.5, 0]
    mesh: "proc://sphere"
    physics: { body: dynamic, mass: 1.0, linear_damping: 0.0, shape: sphere, radius: 0.5 }
  }
  entity "Player" {
    pos: [0, 1.2, 0]
    mesh: "proc://cube"
    character_controller: { radius: 0.35, half_height: 0.55, max_slope_deg: 45, step_height: 0.35 }
  }
  entity "GoalZone" {
    pos: [1.5, 1.0, 0]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [0.8, 1.0, 1.0], is_trigger: true }
  }
}
)stscene");

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. asset.import synthetic .glb -> .stprefab + .stmeta UUID + reimport UUID stability
        JsonValue imp_args = JsonValue::make_object();
        imp_args.set("path", glb_path.string());
        imp_args.set("out_dir", (tmp.path / "imported").string());
        imp_args.set("target", "prefab");
        imp_args.set("name", "Beacon");
        auto imp1 = sess.call_tool("asset.import", imp_args);
        STRATUM_EXPECT_TRUE(imp1.has_value());
        const std::string uuid1 = imp1->find("output_uuid")->string_val;
        STRATUM_EXPECT_FALSE(uuid1.empty());
        STRATUM_EXPECT_TRUE(imp1->find("total_cooked_bytes")->number_val > 0.0);
        STRATUM_EXPECT_TRUE(fs::exists(imp1->find("output_path")->string_val));
        STRATUM_EXPECT_TRUE(fs::exists(imp1->find("meta_path")->string_val));

        auto imp2 = sess.call_tool("asset.import", imp_args);
        STRATUM_EXPECT_TRUE(imp2.has_value());
        STRATUM_EXPECT_EQ(imp2->find("output_uuid")->string_val, uuid1);
        STRATUM_EXPECT_TRUE(imp2->find("was_reimport")->bool_val);

        // Patch imported prefab into scene + apply sparse prefab override!
        JsonValue patch_pf = JsonValue::make_object();
        JsonValue ops = JsonValue::make_array();
        JsonValue op_pi = JsonValue::make_object();
        op_pi.set("op", "add_prefab_instance");
        op_pi.set("name", "BeaconInst");
        op_pi.set("prefab_uri", "imported/Beacon.stprefab");
        op_pi.set("pos", JsonValue::Array{4.0, 0.0, 0.0});
        ops.push_back(std::move(op_pi));
        JsonValue op_ov = JsonValue::make_object();
        op_ov.set("op", "set_prefab_override");
        op_ov.set("instance", "BeaconInst");
        op_ov.set("target_path", "Beacon");
        op_ov.set("field_path", "scale");
        op_ov.set("value", JsonValue::Array{2.0, 2.0, 2.0});
        ops.push_back(std::move(op_ov));
        patch_pf.set("ops", std::move(ops));
        patch_pf.set("save", true);
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", patch_pf).has_value());

        auto q_prefab = sess.call_tool("scene.query", parse_ok(R"({"prefab": "Beacon"})"));
        STRATUM_EXPECT_TRUE(q_prefab.has_value());
        STRATUM_EXPECT_EQ(q_prefab->find("prefab_instance_count")->number_val, 1.0);

        // 2. Validate out-of-range fixed_dt and time_scale rejected cleanly (no silent clamping mismatch!)
        auto bad_dt = sess.call_tool("runtime.play", parse_ok(R"({"fixed_dt": 0.0002})"));
        STRATUM_EXPECT_FALSE(bad_dt.has_value());
        STRATUM_EXPECT_EQ(bad_dt.error().code, ErrorCode::InvalidArgument);
        auto bad_ts = sess.call_tool("runtime.play", parse_ok(R"({"time_scale": 50.0})"));
        STRATUM_EXPECT_FALSE(bad_ts.has_value());
        STRATUM_EXPECT_EQ(bad_ts.error().code, ErrorCode::InvalidArgument);

        // Exact N-tick stepping at fixed_dt=0.01 (5000 ticks + residual dt accumulator -> ZERO float32 drift!)
        auto exact_play = sess.call_tool("runtime.play", parse_ok(R"({"fixed_dt": 0.01, "time_scale": 1.0})"));
        STRATUM_EXPECT_TRUE(exact_play.has_value());
        STRATUM_EXPECT_NEAR(exact_play->find("fixed_dt")->number_val, 0.01, 1e-12);
        STRATUM_EXPECT_NEAR(exact_play->find("time_scale")->number_val, 1.0, 1e-12);
        // Leave fractional residual accumulator (0.005 < 0.01) then step 5000 exact ticks
        auto frac_step = sess.call_tool("runtime.step", parse_ok(R"({"dt": 0.005})"));
        STRATUM_EXPECT_TRUE(frac_step.has_value());
        STRATUM_EXPECT_EQ(frac_step->find("ticks_executed")->number_val, 0.0);
        auto big_step = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 5000})"));
        STRATUM_EXPECT_TRUE(big_step.has_value());
        STRATUM_EXPECT_EQ(big_step->find("ticks_executed")->number_val, 5000.0);
        STRATUM_EXPECT_EQ(big_step->find("fixed_tick")->number_val, 5000.0);
        STRATUM_EXPECT_NEAR(big_step->find("sim_time")->number_val, 50.0, 1e-6);
        auto bad_step_ts = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 1, "time_scale": 50.0})"));
        STRATUM_EXPECT_FALSE(bad_step_ts.has_value());
        STRATUM_EXPECT_EQ(bad_step_ts.error().code, ErrorCode::InvalidArgument);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"stop": true})")).has_value());

        // 2b. Enter isolated Play mode with ReplayRecorder
        JsonValue play_args = JsonValue::make_object();
        play_args.set("record_replay", replay_path.string());
        auto play_res = sess.call_tool("runtime.play", play_args);
        STRATUM_EXPECT_TRUE(play_res.has_value());
        STRATUM_EXPECT_TRUE(play_res->find("playing")->bool_val);
        STRATUM_EXPECT_EQ(play_res->find("character_controller_count")->number_val, 1.0);

        // Authoring mutations MUST be blocked during Play mode!
        auto blocked = sess.call_tool("scene.patch", parse_ok(R"({"ops":[{"op":"add","name":"Nope"}]})"));
        STRATUM_EXPECT_FALSE(blocked.has_value());
        STRATUM_EXPECT_EQ(blocked.error().code, ErrorCode::EditorError);

        // 3. Step 60 fixed ticks: drive Player horizontally into GoalZone trigger & let Ball drop + receive 10N force!
        auto step_res = sess.call_tool("runtime.step", parse_ok(R"({
            "ticks": 60,
            "inputs": [
                {"entity": "Player", "move_vel": [2.0, -4.0, 0.0]},
                {"entity": "Ball", "force": [10.0, 0.0, 0.0]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(step_res.has_value());
        STRATUM_EXPECT_EQ(step_res->find("fixed_tick")->number_val, 60.0);
        const std::string state_hash = step_res->find("state_hash")->string_val;
        STRATUM_EXPECT_TRUE(state_hash.starts_with("0x"));

        // Live pause via runtime.play({paused:true}) preserves fixed_tick and freezes stepping!
        auto pause_r = sess.call_tool("runtime.play", parse_ok(R"({"paused": true})"));
        STRATUM_EXPECT_TRUE(pause_r.has_value());
        STRATUM_EXPECT_EQ(pause_r->find("fixed_tick")->number_val, 60.0);
        auto paused_step = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 10})"));
        STRATUM_EXPECT_TRUE(paused_step.has_value());
        STRATUM_EXPECT_EQ(paused_step->find("ticks_executed")->number_val, 0.0);
        STRATUM_EXPECT_EQ(paused_step->find("fixed_tick")->number_val, 60.0);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"paused": false})")).has_value());

        // Exact tick count works even at low time_scale (0.1) without max_frame_dt clamping!
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"time_scale": 0.1})")).has_value());
        auto slow_step = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 5})"));
        STRATUM_EXPECT_TRUE(slow_step.has_value());
        STRATUM_EXPECT_EQ(slow_step->find("ticks_executed")->number_val, 5.0);
        STRATUM_EXPECT_EQ(slow_step->find("fixed_tick")->number_val, 65.0);
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"time_scale": 1.0})")).has_value());

        // dt stepping > max_frame_dt slices cleanly without dropping frames
        auto dt_step = sess.call_tool("runtime.step", parse_ok(R"({"dt": 0.25})"));
        STRATUM_EXPECT_TRUE(dt_step.has_value());
        STRATUM_EXPECT_EQ(dt_step->find("ticks_executed")->number_val, 15.0);
        STRATUM_EXPECT_EQ(dt_step->find("fixed_tick")->number_val, 80.0);
        const std::string state_hash_80 = dt_step->find("state_hash")->string_val;

        // Zero-direction raycast rejected cleanly
        auto bad_ray = sess.call_tool("physics.debug", parse_ok(R"({"raycast": {"origin": [0, 5, 0], "dir": [0, 0, 0]}})"));
        STRATUM_EXPECT_FALSE(bad_ray.has_value());
        STRATUM_EXPECT_EQ(bad_ray.error().code, ErrorCode::InvalidArgument);

        // 4. physics.debug: dump bodies + controllers + on-demand raycast/sweep/overlap
        auto pdbg = sess.call_tool("physics.debug", parse_ok(R"({
            "raycast": {"origin": [0, 5, 0], "dir": [0, -1, 0], "max_dist": 20},
            "sweep": {"shape": "sphere", "radius": 0.4, "start_pos": [0, 5, 0], "dir": [0, -1, 0], "max_dist": 20},
            "overlap": {"shape": "box", "half_extents": [1, 1, 1], "pos": [0, 0, 0]}
        })"));
        STRATUM_EXPECT_TRUE(pdbg.has_value());
        STRATUM_EXPECT_TRUE(pdbg->find("bodies")->array_val.size() >= 3u);
        STRATUM_EXPECT_TRUE(pdbg->find("raycast_result")->find("hit")->bool_val);
        STRATUM_EXPECT_EQ(pdbg->find("raycast_result")->find("entity")->string_val, std::string("Ground"));
        STRATUM_EXPECT_TRUE(pdbg->find("sweep_result")->find("hit")->bool_val);
        STRATUM_EXPECT_TRUE(pdbg->find("overlap_results")->array_val.size() >= 1u);

        // 5. runtime.inspect
        auto insp = sess.call_tool("runtime.inspect", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(insp.has_value());
        STRATUM_EXPECT_EQ(insp->find("mode")->string_val, std::string("play"));
        STRATUM_EXPECT_TRUE(insp->find("memory")->find("per_tag")->is_object());

        // 6. runtime.assert: check entity_exists, grounded, contact_occurred, trigger_occurred, state_hash_eq!
        JsonValue assert_args = parse_ok(R"({
            "assertions": [
                {"type": "entity_exists", "entity": "Player"},
                {"type": "grounded", "entity": "Player", "expected": true},
                {"type": "contact_occurred", "entity": "Ball", "expected": true},
                {"type": "trigger_occurred", "entity": "GoalZone", "expected": true}
            ]
        })");
        JsonValue hash_a = JsonValue::make_object();
        hash_a.set("type", "state_hash_eq");
        hash_a.set("hash", state_hash_80);
        assert_args.find("assertions")->push_back(std::move(hash_a));

        auto ares = sess.call_tool("runtime.assert", assert_args);
        STRATUM_EXPECT_TRUE(ares.has_value());
        STRATUM_EXPECT_TRUE(ares->find("passed")->bool_val);
        STRATUM_EXPECT_EQ(ares->find("failed_count")->number_val, 0.0);

        // 7. profiler.capture (CPU-only path: timings + MemoryTracker + process RSS)
        auto prof = sess.call_tool("profiler.capture", parse_ok(R"({"frames": 5})"));
        STRATUM_EXPECT_TRUE(prof.has_value());
        STRATUM_EXPECT_FALSE(prof->find("gpu")->find("gpu_active")->bool_val);
        STRATUM_EXPECT_TRUE(prof->find("process")->find("rss_bytes")->number_val > 0.0);

        // 7b. profiler.frame_capture + memory.snapshot (CPU-only baseline & delta diff!)
        auto fcap = sess.call_tool("profiler.frame_capture", parse_ok(R"({"include_gpu": false, "width": 320, "height": 180})"));
        STRATUM_EXPECT_TRUE(fcap.has_value());
        if (fcap) {
            STRATUM_EXPECT_EQ(fcap->find("backend")->string_val, std::string("cpu"));
            STRATUM_EXPECT_TRUE(fcap->find("passes")->array_val.size() >= 1u);
            STRATUM_EXPECT_TRUE(fcap->find("cpu_flame_graph")->array_val.size() >= 1u);
        }

        auto ms_base = sess.call_tool("memory.snapshot", parse_ok(R"({"label":"b0","save_as":"b0","include_gpu":false})"));
        STRATUM_EXPECT_TRUE(ms_base.has_value());
        void* mcp_cpu_leak = tracked_alloc(4096u, 64u, MemoryTag::AI);
        auto ms_diff = sess.call_tool("memory.snapshot", parse_ok(R"({"label":"b1","diff_against":"b0","include_gpu":false})"));
        STRATUM_EXPECT_TRUE(ms_diff.has_value());
        if (ms_diff) {
            STRATUM_EXPECT_TRUE(ms_diff->find("diff")->find("cpu_total_delta_bytes")->number_val >= 4096.0);
        }
        tracked_free(mcp_cpu_leak, 4096u, MemoryTag::AI);

        // 8. Stop Play mode: authoring SceneDocument preserved untouched + .streplay saved!
        auto stop_res = sess.call_tool("runtime.play", parse_ok(R"({"stop": true})"));
        STRATUM_EXPECT_TRUE(stop_res.has_value());
        STRATUM_EXPECT_FALSE(stop_res->find("playing")->bool_val);
        STRATUM_EXPECT_TRUE(stop_res->find("authoring_preserved")->bool_val);
        STRATUM_EXPECT_TRUE(stop_res->find("replay_saved")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(replay_path));

        // 9. project.package -> relocatable standalone bundle + automated deployment verification checklist!
        JsonValue pkg_args = JsonValue::make_object();
        pkg_args.set("out_dir", dist_dir.string());
        auto pkg = sess.call_tool("project.package", pkg_args);
        STRATUM_EXPECT_TRUE(pkg.has_value());
        STRATUM_EXPECT_TRUE(pkg->find("relocatable")->bool_val);
        const auto* verification = pkg->find("verification");
        STRATUM_EXPECT_TRUE(verification != nullptr && verification->is_object());
        if (verification && verification->is_object()) {
            STRATUM_EXPECT_TRUE(verification->find("passed") && verification->find("passed")->bool_val);
            STRATUM_EXPECT_TRUE(verification->find("checks_total") &&
                                verification->find("checks_total")->number_val > 0.0);
            STRATUM_EXPECT_EQ(verification->find("checks_passed")->number_val,
                              verification->find("checks_total")->number_val);
            STRATUM_EXPECT_TRUE(verification->find("launchers_verified") &&
                                verification->find("launchers_verified")->number_val >= 2.0);
            STRATUM_EXPECT_TRUE(verification->find("issues") &&
                                verification->find("issues")->array_val.empty());
        }
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "main.stscene"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "manifest.json"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "run.sh"));
        STRATUM_EXPECT_TRUE(fs::exists(dist_dir / "run.bat"));

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_server_ndjson_content_length_and_jsonrpc_error_codes) {
    {
        AuthoringSession sess;
        STRATUM_EXPECT_TRUE(sess.init().has_value());
        McpServer server(sess);

        // 1. Test NDJSON framing: initialize + notification (0 output!) + ping + tools/list + error codes
        std::string nd_in =
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2024-11-05\"}}\n"
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n"
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n"
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n"
            "{broken json\n"
            "{\"jsonrpc\":\"1.0\",\"id\":4,\"method\":\"ping\"}\n"
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"unknown/method\"}\n"
            "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\",\"params\":{\"name\":\"no.such.tool\"}}\n";

        std::istringstream iss(nd_in);
        std::ostringstream oss;
        STRATUM_EXPECT_EQ(server.serve(iss, oss), 0);

        std::istringstream resp_in(oss.str());
        std::vector<JsonValue> resps;
        std::string line;
        while (std::getline(resp_in, line)) {
            if (line.empty()) continue;
            resps.push_back(parse_ok(line));
        }
        // 7 responses (notification emitted NO response!)
        STRATUM_EXPECT_EQ(resps.size(), 7u);
        STRATUM_EXPECT_EQ(resps[0].find("result")->find("serverInfo")->find("name")->string_val, std::string("stratum-mcp"));
        STRATUM_EXPECT_TRUE(resps[1].find("result")->is_object()); // ping
        // tools/list MUST expose all 43 exact tools with object inputSchema!
        const auto* tools = resps[2].find("result")->find("tools");
        STRATUM_EXPECT_TRUE(tools && tools->is_array() && tools->array_val.size() == 43u);
        std::unordered_set<std::string> names;
        for (const auto& t : tools->array_val) {
            names.insert(t.find("name")->string_val);
            STRATUM_EXPECT_EQ(t.find("inputSchema")->find("type")->string_val, std::string("object"));
        }
        for (const char* req : {"scene.query", "scene.patch", "scene.diff", "scene.rollback",
                                "asset.import", "asset.export_gltf", "asset.reimport_diff", "asset.query",
                                "runtime.play", "runtime.step", "runtime.inspect",
                                "runtime.assert", "render.capture", "render.capabilities", "render.validate_hardware", "physics.debug",
                                "profiler.capture", "profiler.frame_capture", "memory.snapshot",
                                "editor.undo", "editor.journal_status", "editor.recover", "project.package",
                                "blueprint.inspect", "blueprint.edit", "blueprint.compile",
                                "material.inspect", "material.debug",
                                "sequence.inspect", "sequence.edit",
                                "vfx.inspect", "vfx.edit",
                                "debug.trace_entity", "debug.timeline_query", "debug.state_diff",
                                "debug.why_failed", "debug.repro_bundle",
                                "schema.components", "diagnostic.snapshot"}) {
            STRATUM_EXPECT_TRUE(names.contains(req));
        }
        // Standard JSON-RPC 2.0 error codes
        STRATUM_EXPECT_EQ(resps[3].find("error")->find("code")->number_val, -32700.0); // Parse error
        STRATUM_EXPECT_EQ(resps[4].find("error")->find("code")->number_val, -32600.0); // Invalid Request
        STRATUM_EXPECT_EQ(resps[5].find("error")->find("code")->number_val, -32601.0); // Method not found
        STRATUM_EXPECT_EQ(resps[6].find("error")->find("code")->number_val, -32602.0); // Invalid params (unknown tool)

        // 2. Test LSP-style Content-Length framing (including Content-Type before Content-Length & null arguments)!
        const std::string body = "{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"tools/call\",\"params\":{\"name\":\"scene.query\",\"arguments\":null}}";
        const std::string cl_in =
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        std::istringstream iss_cl(cl_in);
        std::ostringstream oss_cl;
        STRATUM_EXPECT_EQ(server.serve(iss_cl, oss_cl), 0);

        const std::string cl_out = oss_cl.str();
        STRATUM_EXPECT_TRUE(cl_out.starts_with("Content-Length: "));
        const size_t sep = cl_out.find("\r\n\r\n");
        STRATUM_EXPECT_TRUE(sep != std::string::npos);
        const std::string resp_body = cl_out.substr(sep + 4u);
        const JsonValue parsed_cl = parse_ok(resp_body);
        STRATUM_EXPECT_EQ(parsed_cl.find("id")->number_val, 42.0);
        STRATUM_EXPECT_FALSE(parsed_cl.find("result")->find("isError")->bool_val);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_cpu_profiler_capture_zones_and_chrome_trace_export) {
    TempDir tmp("mcp_cpu_prof");
    const fs::path scene_path = tmp.path / "scenes" / "cpu_prof.stscene";
    const fs::path trace_path = tmp.path / "cpu_trace.json";
    fs::create_directories(scene_path.parent_path());
    {
        std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
        ofs << R"stscene(
scene "CpuProfScene" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  entity "CubeA" { pos: [0, 1, 0], mesh: "proc://cube" }
}
)stscene";
    }

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue args = JsonValue::make_object();
        args.set("frames", 8);
        args.set("include_gpu", false);
        args.set("export_chrome_trace_path", trace_path.string());

        auto res = sess.call_tool("profiler.capture", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_EQ(res->find("frames")->number_val, 8.0);
            STRATUM_EXPECT_FALSE(res->find("gpu")->find("gpu_active")->bool_val);
            const auto* tl = res->find("timeline");
            STRATUM_EXPECT_TRUE(tl != nullptr);
            STRATUM_EXPECT_EQ(tl->find("captured_frames")->number_val, 8.0);
            STRATUM_EXPECT_TRUE(tl->find("total_cpu_events")->number_val >= 16.0);
            const auto* zones = res->find("cpu_zones");
            STRATUM_EXPECT_TRUE(zones != nullptr && zones->is_array() && zones->array_val.size() >= 2u);
            STRATUM_EXPECT_TRUE(res->find("chrome_trace_path") != nullptr);
            STRATUM_EXPECT_TRUE(fs::exists(trace_path));

            std::ifstream ifs(trace_path, std::ios::binary);
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            auto parsed = scene::parse_json(body);
            STRATUM_EXPECT_TRUE(parsed.has_value());
            if (parsed) {
                const auto* evs = parsed->find("traceEvents");
                STRATUM_EXPECT_TRUE(evs != nullptr && evs->is_array() && evs->array_val.size() >= 16u);
            }
        }
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_material_graph_query_patch_and_diff) {
    TempDir tmp("mcp_mat_graph");
    const fs::path mat_path = tmp.path / "materials" / "crystal.stmat";
    const fs::path scene_path = tmp.path / "scenes" / "mat_mcp.stscene";
    fs::create_directories(mat_path.parent_path());
    fs::create_directories(scene_path.parent_path());

    {
        std::ofstream mfs(mat_path, std::ios::binary | std::ios::trunc);
        mfs << R"stmat(
material "McpCrystal" {
  version: 1
  alpha_mode: "opaque"
  alpha_cutoff: 0.5
  node 1 "Col" { kind: ConstantColor, pos: [20, 40], color: [0.2, 0.8, 1.0, 1.0] }
  node 2 "Master" { kind: MasterPBR, pos: [260, 40], roughness: 0.25 }
  link 1.rgb -> 2.BaseColor
}
)stmat";
        std::ofstream sfs(scene_path, std::ios::binary | std::ios::trunc);
        sfs << R"stscene(
scene "McpMatScene" {
  version: 2
  camera "MainCam" { pos: [0, 2, 6], look_at: [0, 1, 0] }
  entity "Orb" { pos: [0, 1, 0], mesh: "proc://sphere" }
}
)stscene";
    }

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // Patch material_graph onto Orb via scene.patch
        JsonValue patch_args = JsonValue::make_object();
        JsonValue ops = JsonValue::make_array();
        JsonValue op = JsonValue::make_object();
        op.set("op", "set");
        op.set("entity", "Orb");
        op.set("field", "material_graph");
        op.set("value", "../materials/crystal.stmat");
        ops.push_back(std::move(op));
        patch_args.set("ops", std::move(ops));
        auto pres = sess.call_tool("scene.patch", patch_args);
        STRATUM_EXPECT_TRUE(pres.has_value());

        // scene.query exposes material_graph field & component filter
        JsonValue qargs = JsonValue::make_object();
        qargs.set("component", "material_graph");
        auto qres = sess.call_tool("scene.query", qargs);
        STRATUM_EXPECT_TRUE(qres.has_value());
        if (qres) {
            const auto* ents = qres->find("entities");
            STRATUM_EXPECT_TRUE(ents != nullptr && ents->is_array() && ents->array_val.size() == 1u);
            if (ents && ents->array_val.size() == 1u) {
                const auto* mg = ents->array_val[0].find("material_graph");
                STRATUM_EXPECT_TRUE(mg != nullptr && mg->is_string() && mg->string_val == "../materials/crystal.stmat");
            }
        }

        // scene.diff reports changed_fields includes "material_graph"
        JsonValue dargs = JsonValue::make_object();
        dargs.set("against", "disk");
        auto dres = sess.call_tool("scene.diff", dargs);
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            const std::string dumped = scene::dump_json(*dres);
            STRATUM_EXPECT_TRUE(dumped.find("material_graph") != std::string::npos);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_anim_graph_query_patch_and_diff) {
    TempDir tmp("mcp_anim_graph");
    const fs::path skel_path = tmp.path / "assets" / "dummy.glb";
    const fs::path ag_path = tmp.path / "animations" / "guard.stanim";
    const fs::path scene_path = tmp.path / "scenes" / "anim_mcp.stscene";
    fs::create_directories(skel_path.parent_path());
    fs::create_directories(ag_path.parent_path());
    fs::create_directories(scene_path.parent_path());

    {
        std::ofstream gfs(skel_path, std::ios::binary | std::ios::trunc);
        gfs << "DUMMY_GLB";
        std::ofstream afs(ag_path, std::ios::binary | std::ios::trunc);
        afs << R"stanim(
anim_graph "McpGuard" {
  version: 1
  node 1 "IdleClip" { kind: ClipSample, pos: [20, 40], clip: "Idle" }
  node 2 "Idle" { kind: State, pos: [220, 40], entry: true }
  node 3 "Out" { kind: OutputPose, pos: [420, 40] }
  link 1.pose -> 2.pose
  link 2.pose -> 3.pose
}
)stanim";
        std::ofstream sfs(scene_path, std::ios::binary | std::ios::trunc);
        sfs << R"stscene(
scene "McpAnimScene" {
  version: 2
  camera "MainCam" { pos: [0, 2, 6], look_at: [0, 1, 0] }
  entity "Guard" {
    pos: [0, 0, 0]
    skeleton: { uri: "../assets/dummy.glb", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene";
    }

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // Patch skeleton.anim_graph onto Guard via scene.patch
        JsonValue patch_args = JsonValue::make_object();
        JsonValue ops = JsonValue::make_array();
        JsonValue op = JsonValue::make_object();
        op.set("op", "set");
        op.set("entity", "Guard");
        op.set("field", "skeleton.anim_graph");
        op.set("value", "../animations/guard.stanim");
        ops.push_back(std::move(op));
        patch_args.set("ops", std::move(ops));
        auto pres = sess.call_tool("scene.patch", patch_args);
        STRATUM_EXPECT_TRUE(pres.has_value());

        // scene.query filters by component: "anim_graph" and exposes skeleton.anim_graph
        JsonValue qargs = JsonValue::make_object();
        qargs.set("component", "anim_graph");
        auto qres = sess.call_tool("scene.query", qargs);
        STRATUM_EXPECT_TRUE(qres.has_value());
        if (qres) {
            const auto* ents = qres->find("entities");
            STRATUM_EXPECT_TRUE(ents != nullptr && ents->is_array() && ents->array_val.size() == 1u);
            if (ents && ents->array_val.size() == 1u) {
                const auto* sk = ents->array_val[0].find("skeleton");
                STRATUM_EXPECT_TRUE(sk != nullptr && sk->is_object());
                if (sk) {
                    const auto* ag = sk->find("anim_graph");
                    STRATUM_EXPECT_TRUE(ag != nullptr && ag->is_string() && ag->string_val == "../animations/guard.stanim");
                }
            }
        }

        // scene.diff reports skeleton changed
        JsonValue dargs = JsonValue::make_object();
        dargs.set("against", "disk");
        auto dres = sess.call_tool("scene.diff", dargs);
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            const std::string dumped = scene::dump_json(*dres);
            STRATUM_EXPECT_TRUE(dumped.find("skeleton") != std::string::npos);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_ai_agent_query_patch_diff_and_runtime_inspect) {
    TempDir tmp("mcp_ai_agent");
    fs::create_directories(tmp.path / "scenes");
    fs::create_directories(tmp.path / "ai");

    {
        std::ofstream ofs(tmp.path / "ai" / "patrol.stbt", std::ios::binary | std::ios::trunc);
        ofs << R"(behavior_tree "Patrol" {
  version: 1
  root: 1
  node 1 "W" { kind: Wait, duration: 0.1 }
}
)";
    }
    const fs::path scene_path = tmp.path / "scenes" / "ai_test.stscene";
    {
        std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
        ofs << R"stscene(scene "AiMcpTest" {
  version: 2
  camera "MainCamera" { pos: [0, 3, 6], look_at: [0, 0, 0], fov: 60, primary: true }
  entity "Sentry" {
    pos: [0, 0, 0]
    mesh: "proc://sphere"
  }
}
)stscene";
    }

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. Add ai_agent component via scene.patch + set sight_range
        JsonValue patch_args = JsonValue::make_object();
        JsonValue ops = JsonValue::make_array();
        {
            JsonValue op = JsonValue::make_object();
            op.set("op", "add_component");
            op.set("entity", "Sentry");
            op.set("component", "ai_agent");
            JsonValue data = JsonValue::make_object();
            data.set("behavior_tree", "../ai/patrol.stbt");
            data.set("sight_range", 20.0);
            data.set("fov_deg", 120.0);
            op.set("data", std::move(data));
            ops.push_back(std::move(op));
        }
        {
            JsonValue op = JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", "Sentry");
            op.set("field", "ai_agent.hearing_range");
            op.set("value", 24.0);
            ops.push_back(std::move(op));
        }
        patch_args.set("ops", std::move(ops));
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", patch_args).has_value());

        // 2. scene.query filters by component: "ai_agent"
        JsonValue qargs = JsonValue::make_object();
        qargs.set("component", "ai_agent");
        auto qres = sess.call_tool("scene.query", qargs);
        STRATUM_EXPECT_TRUE(qres.has_value());
        if (qres) {
            const auto* ents = qres->find("entities");
            STRATUM_EXPECT_TRUE(ents != nullptr && ents->is_array() && ents->array_val.size() == 1u);
            if (ents && ents->array_val.size() == 1u) {
                const auto* ai = ents->array_val[0].find("ai_agent");
                STRATUM_EXPECT_TRUE(ai != nullptr && ai->is_object());
                if (ai) {
                    const auto* bt = ai->find("behavior_tree");
                    STRATUM_EXPECT_TRUE(bt != nullptr && bt->is_string() && bt->string_val == "../ai/patrol.stbt");
                }
            }
        }

        // 3. scene.diff reports ai_agent changed
        JsonValue dargs = JsonValue::make_object();
        dargs.set("against", "disk");
        auto dres = sess.call_tool("scene.diff", dargs);
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            STRATUM_EXPECT_TRUE(scene::dump_json(*dres).find("ai_agent") != std::string::npos);
        }

        // 4. runtime.inspect reports live ECS AiAgentComponent + MemoryTag::AI
        auto ires = sess.call_tool("runtime.inspect", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(ires.has_value());
        if (ires) {
            const std::string dumped = scene::dump_json(*ires);
            STRATUM_EXPECT_TRUE(dumped.find("\"ai_agent\"") != std::string::npos);
            STRATUM_EXPECT_TRUE(dumped.find("\"hearing_range\": 24") != std::string::npos);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_mcp_revision_and_conflict_policies) {
    TempDir tmp("r2_mcp_rev");
    const fs::path scene_path = tmp.path / "concurrent_mcp.stscene";

    {
        const std::string initial_scene = R"(
scene "McpRevisionScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.14] }
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 1, 1], intensity: 3.0 }
  entity "EntityA" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.2, 0.2, 1.0], roughness: 0.4, metallic: 0.1 }
  }
  entity "EntityB" {
    pos: [4, 1, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.5, 0.9, 1.0], roughness: 0.3, metallic: 0.2 }
  }
}
)";
        {
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs << initial_scene;
        }

        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. Initial scene.query returns matching revision & disk_revision with disk_diverged == false
        auto q0 = sess.call_tool("scene.query", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q0.has_value());
        const std::string rev0 = q0->find("revision")->string_val;
        STRATUM_EXPECT_TRUE(rev0.starts_with("rev:"));
        STRATUM_EXPECT_EQ(q0->find("disk_revision")->string_val, rev0);
        STRATUM_EXPECT_FALSE(q0->find("disk_diverged")->bool_val);

        // 2. External disk edit on EntityB -> scene.query detects disk_diverged == true
        auto ext_doc = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(ext_doc.has_value());
        for (auto& e : ext_doc->entities) {
            if (e.name == "EntityB") {
                e.pos = Float3{9.0f, 2.0f, -1.0f};
            }
        }
        scene::SceneRevision rev_ext{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_doc, rev0, &rev_ext).has_value());
        STRATUM_EXPECT_NE(rev_ext.token, rev0);

        auto q1 = sess.call_tool("scene.query", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q1.has_value());
        STRATUM_EXPECT_EQ(q1->find("revision")->string_val, rev0);
        STRATUM_EXPECT_EQ(q1->find("disk_revision")->string_val, rev_ext.token);
        STRATUM_EXPECT_TRUE(q1->find("disk_diverged")->bool_val);

        // 3. scene.patch with default conflict_policy="fail" + stale expected_revision returns structured conflict
        //    without mutating session, undo_stack, or disk!
        auto make_move_patch = [](std::string_view entity, double x, double y, double z,
                                  std::string_view expected_rev, std::string_view policy, bool save_disk) {
            JsonValue args = JsonValue::make_object();
            JsonValue ops = JsonValue::make_array();
            JsonValue op = JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", entity);
            op.set("field", "pos");
            JsonValue pos_arr = JsonValue::make_array();
            pos_arr.push_back(x);
            pos_arr.push_back(y);
            pos_arr.push_back(z);
            op.set("value", std::move(pos_arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            if (!expected_rev.empty()) args.set("expected_revision", expected_rev);
            if (!policy.empty()) args.set("conflict_policy", policy);
            args.set("save", save_disk);
            return args;
        };

        auto fail_res = sess.call_tool("scene.patch", make_move_patch("EntityA", -3.0, 2.0, 1.0, rev0, "fail", true));
        STRATUM_EXPECT_TRUE(fail_res.has_value());
        STRATUM_EXPECT_FALSE(fail_res->find("ok")->bool_val);
        STRATUM_EXPECT_FALSE(fail_res->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(fail_res->find("conflict")->bool_val);
        STRATUM_EXPECT_EQ(fail_res->find("code")->string_val, std::string("conflict"));
        STRATUM_EXPECT_EQ(fail_res->find("expected_revision")->string_val, rev0);
        STRATUM_EXPECT_EQ(fail_res->find("current_revision")->string_val, rev_ext.token);
        STRATUM_EXPECT_TRUE(fail_res->find("conflicts") != nullptr && fail_res->find("conflicts")->is_array());
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);
        STRATUM_EXPECT_EQ(sess.current_revision().token, rev0);
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_ext.token);

        // Also verify McpServer marks structured conflict as isError=true while preserving structuredContent
        {
            McpServer server(sess);
            JsonValue rpc = JsonValue::make_object();
            rpc.set("jsonrpc", "2.0");
            rpc.set("id", static_cast<int64_t>(77));
            rpc.set("method", "tools/call");
            JsonValue params = JsonValue::make_object();
            params.set("name", "scene.patch");
            params.set("arguments", make_move_patch("EntityA", -3.0, 2.0, 1.0, rev0, "fail", true));
            rpc.set("params", std::move(params));
            auto resp = server.handle_message(rpc);
            STRATUM_EXPECT_TRUE(resp.has_value());
            const auto* r = resp->find("result");
            STRATUM_EXPECT_TRUE(r && r->find("isError") && r->find("isError")->bool_val);
            const auto* sc = r ? r->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(sc && sc->find("code") && sc->find("code")->string_val == "conflict");
        }

        // 4. conflict_policy="merge" on disjoint EntityA auto-merges with disk's EntityB edit and commits atomically!
        auto merge_res = sess.call_tool("scene.patch", make_move_patch("EntityA", -3.0, 2.0, 1.0, rev0, "merge", true));
        STRATUM_EXPECT_TRUE(merge_res.has_value());
        STRATUM_EXPECT_TRUE(merge_res->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(merge_res->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(merge_res->find("merged")->bool_val);
        const std::string rev_merged = merge_res->find("revision")->string_val;
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_merged);

        auto merged_disk = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(merged_disk.has_value());
        for (const auto& e : merged_disk->entities) {
            if (e.name == "EntityA") STRATUM_EXPECT_NEAR(e.pos.x, -3.0f, 1e-4f);
            if (e.name == "EntityB") STRATUM_EXPECT_NEAR(e.pos.x, 9.0f, 1e-4f);
        }

        // 5. Overlapping conflict under conflict_policy="merge" rejects with structured field conflict, no mutation!
        auto ext2 = scene::load_stscene(scene_path);
        for (auto& e : ext2->entities) {
            if (e.name == "EntityA") e.pos = Float3{12.0f, 4.0f, 0.0f};
        }
        scene::SceneRevision rev_ext2{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext2, rev_merged, &rev_ext2).has_value());

        const size_t undo_before = sess.undo_stack().undo_count();
        auto overlap_res = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", -12.0, 4.0, 0.0, rev_merged, "merge", true));
        STRATUM_EXPECT_TRUE(overlap_res.has_value());
        STRATUM_EXPECT_FALSE(overlap_res->find("ok")->bool_val);
        STRATUM_EXPECT_EQ(overlap_res->find("code")->string_val, std::string("conflict"));
        const auto* conflicts = overlap_res->find("conflicts");
        STRATUM_EXPECT_TRUE(conflicts && conflicts->is_array() && conflicts->array_val.size() >= 1u);
        if (conflicts && !conflicts->array_val.empty()) {
            STRATUM_EXPECT_EQ(conflicts->array_val[0].find("entity_name")->string_val, std::string("EntityA"));
            STRATUM_EXPECT_EQ(conflicts->array_val[0].find("field")->string_val, std::string("pos"));
        }
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), undo_before);
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_ext2.token);

        // 6. conflict_policy="force" overrides disk intentionally
        auto force_res = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", -12.0, 4.0, 0.0, rev_merged, "force", true));
        STRATUM_EXPECT_TRUE(force_res.has_value());
        STRATUM_EXPECT_TRUE(force_res->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(force_res->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(force_res->find("forced")->bool_val);

        auto forced_disk = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(forced_disk.has_value());
        for (const auto& e : forced_disk->entities) {
            if (e.name == "EntityA") STRATUM_EXPECT_NEAR(e.pos.x, -12.0f, 1e-4f);
        }

        // 7. Chained expected_revision across unsaved local edits (disk unchanged -> must succeed; stale rev -> Conflict!)
        const std::string base_chain_rev = force_res->find("revision")->string_val;
        auto unsaved1 = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", 1.0, 2.0, 3.0, base_chain_rev, "fail", false));
        STRATUM_EXPECT_TRUE(unsaved1.has_value());
        STRATUM_EXPECT_TRUE(unsaved1->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(unsaved1->find("applied")->bool_val);
        const std::string chain_rev1 = unsaved1->find("revision")->string_val;
        STRATUM_EXPECT_NE(chain_rev1, base_chain_rev);

        // Stale base_chain_rev rejected even when save=false
        auto stale_chain = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", 2.0, 2.0, 3.0, base_chain_rev, "fail", false));
        STRATUM_EXPECT_TRUE(stale_chain.has_value());
        STRATUM_EXPECT_FALSE(stale_chain->find("ok")->bool_val);
        STRATUM_EXPECT_EQ(stale_chain->find("code")->string_val, std::string("conflict"));
        STRATUM_EXPECT_EQ(stale_chain->find("current_revision")->string_val, chain_rev1);

        // Current in-memory chain_rev1 succeeds with save=false (disk still at base_chain_rev, untouched externally)
        auto unsaved2 = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", 2.0, 3.0, 4.0, chain_rev1, "fail", false));
        STRATUM_EXPECT_TRUE(unsaved2.has_value());
        STRATUM_EXPECT_TRUE(unsaved2->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(unsaved2->find("applied")->bool_val);
        const std::string chain_rev2 = unsaved2->find("revision")->string_val;
        STRATUM_EXPECT_NE(chain_rev2, chain_rev1);

        // Current in-memory chain_rev2 succeeds with save=true and commits to disk cleanly!
        auto saved_chain = sess.call_tool(
            "scene.patch", make_move_patch("EntityA", 3.0, 4.0, 5.0, chain_rev2, "fail", true));
        STRATUM_EXPECT_TRUE(saved_chain.has_value());
        STRATUM_EXPECT_TRUE(saved_chain->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(saved_chain->find("applied")->bool_val);
        const std::string chain_rev3 = saved_chain->find("revision")->string_val;
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, chain_rev3);

        // Verify zero leaked .lock/.tmp files
        for (const auto& entry : fs::directory_iterator(tmp.path)) {
            const std::string fn = entry.path().filename().string();
            STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
            STRATUM_EXPECT_TRUE(fn.find(".tmp") == std::string::npos);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_mcp_failed_save_rollback_all_mutating_tools) {
    TempDir tmp("r4_mcp_rollback");
    const fs::path scene_path = tmp.path / "rank4_scene.stscene";
    const fs::path bp_path = tmp.path / "rank4_gate.stbp";

    auto read_all_bytes = [](const fs::path& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };
    auto set_readonly = [](const fs::path& p, bool ro) {
        std::error_code ec;
        constexpr auto kWriteBits = fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write;
        if (ro) {
            fs::permissions(p, kWriteBits, fs::perm_options::remove, ec);
        } else {
            fs::permissions(p, fs::perms::owner_write, fs::perm_options::add, ec);
        }
    };
    auto assert_no_temp_or_lock_files = [](const fs::path& dir) {
        std::error_code ec;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            const std::string fn = entry.path().filename().string();
            STRATUM_EXPECT_TRUE(fn.find(".tmp.") == std::string::npos);
            STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
            STRATUM_EXPECT_TRUE(fn.find(".restore.") == std::string::npos);
        }
    };

    {
        const std::string initial_scene = R"(
scene "Rank4RollbackScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 1, 1], intensity: 3.0 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [16, 1, 16]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [8, 0.5, 8] }
  }
  entity "ActorA" {
    pos: [0, 2, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.8, 0.3, 0.2, 1.0], roughness: 0.4, metallic: 0.1 }
    physics: { body: dynamic, shape: sphere, radius: 0.5, mass: 1.0 }
  }
}
)";
        {
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs << initial_scene;
        }

        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // Edit #1 (save=true): add Crate1 + HUD panel + label
        auto e1 = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "Edit1AddCrateAndHud",
            "save": true,
            "ops": [
                {"op": "add", "name": "Crate1", "pos": [2.0, 1.5, 0.0], "mesh": "proc://cube",
                 "physics": {"body": "dynamic", "shape": "box", "half_extents": [0.5, 0.5, 0.5], "mass": 1.0}},
                {"op": "add_ui", "kind": "panel", "name": "HudRoot", "pos": [10, 10], "size": [200, 60]},
                {"op": "add_ui", "kind": "label", "name": "HudTitle", "parent": "HudRoot", "text": "EDIT1"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(e1.has_value() && e1->find("applied")->bool_val && e1->find("saved")->bool_val);

        // Create checkpoint "cp1" after Edit #1
        auto cp1 = sess.call_tool("scene.rollback", parse_ok(R"({"action": "create", "checkpoint": "cp1"})"));
        STRATUM_EXPECT_TRUE(cp1.has_value());

        // Edit #2 (save=true): add Crate2 + progress bar
        auto e2 = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "Edit2AddCrate2AndBar",
            "save": true,
            "ops": [
                {"op": "add", "name": "Crate2", "pos": [-2.0, 2.0, 0.0], "mesh": "proc://sphere",
                 "physics": {"body": "dynamic", "shape": "sphere", "radius": 0.4, "mass": 1.0}},
                {"op": "add_ui", "kind": "progress_bar", "name": "HudBar", "parent": "HudRoot", "value": 0.75}
            ]
        })"));
        STRATUM_EXPECT_TRUE(e2.has_value() && e2->find("applied")->bool_val && e2->find("saved")->bool_val);
        const scene::SceneDocument doc_after_e2 = sess.scene_doc();
        const std::vector<UiWidgetSpec> ui_after_e2 = sess.ui_specs();

        // Undo Edit #2 (save=true) -> BOTH undo_count == 1 AND redo_count == 1!
        auto u1 = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1, "save": true})"));
        STRATUM_EXPECT_TRUE(u1.has_value() && u1->find("saved")->bool_val);
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), 1u);

        // Snapshot complete pre-fault invariants!
        const scene::SceneDocument pre_doc = sess.scene_doc();
        const std::string pre_rev = sess.current_revision().token;
        const std::string pre_base_rev = sess.base_revision().token;
        const uint64_t pre_edit_hash = sess.compute_edit_state_hash();
        const uint32_t pre_body_count = sess.edit_physics().stats().body_count;
        const std::vector<UiWidgetSpec> pre_ui_specs = sess.ui_specs();
        const size_t pre_ui_nodes = sess.ui().tree().live_count();
        const size_t pre_undo = sess.undo_stack().undo_count();
        const size_t pre_redo = sess.undo_stack().redo_count();
        const std::string pre_undo_lbl = sess.undo_stack().undo_label();
        const std::string pre_redo_lbl = sess.undo_stack().redo_label();
        const std::string pre_disk_bytes = read_all_bytes(scene_path);

        auto assert_session_untouched = [&]() {
            STRATUM_EXPECT_TRUE(sess.scene_doc() == pre_doc);
            STRATUM_EXPECT_EQ(sess.current_revision().token, pre_rev);
            STRATUM_EXPECT_EQ(sess.base_revision().token, pre_base_rev);
            STRATUM_EXPECT_EQ(sess.compute_edit_state_hash(), pre_edit_hash);
            STRATUM_EXPECT_EQ(sess.edit_physics().stats().body_count, pre_body_count);
            STRATUM_EXPECT_TRUE(sess.ui_specs() == pre_ui_specs);
            STRATUM_EXPECT_EQ(sess.ui().tree().live_count(), pre_ui_nodes);
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), pre_undo);
            STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), pre_redo);
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_label(), pre_undo_lbl);
            STRATUM_EXPECT_EQ(sess.undo_stack().redo_label(), pre_redo_lbl);
            assert_no_temp_or_lock_files(tmp.path);
        };

        const JsonValue failing_patch = parse_ok(R"({
            "label": "MustNotCommit",
            "save": true,
            "ops": [
                {"op": "add", "name": "GhostEntity", "pos": [9, 9, 9], "mesh": "proc://cube"},
                {"op": "add_ui", "kind": "label", "name": "GhostLabel", "parent": "HudRoot", "text": "GHOST"}
            ]
        })");

        // --- Mode 1: Read-only scene file (cross-platform Linux/macOS/Windows) ---
        set_readonly(scene_path, true);
        {
            auto r_patch = sess.call_tool("scene.patch", failing_patch);
            STRATUM_EXPECT_FALSE(r_patch.has_value());
            STRATUM_EXPECT_EQ(r_patch.error().code, ErrorCode::IoError);
            assert_session_untouched();
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), pre_disk_bytes);

            // Also verify McpServer wraps failed save with JSON-RPC isError=true!
            McpServer server(sess);
            JsonValue rpc = JsonValue::make_object();
            rpc.set("jsonrpc", "2.0");
            rpc.set("id", static_cast<int64_t>(401));
            rpc.set("method", "tools/call");
            JsonValue params = JsonValue::make_object();
            params.set("name", "scene.patch");
            params.set("arguments", failing_patch);
            rpc.set("params", std::move(params));
            auto resp = server.handle_message(rpc);
            STRATUM_EXPECT_TRUE(resp.has_value());
            const auto* res_obj = resp->find("result");
            STRATUM_EXPECT_TRUE(res_obj && res_obj->find("isError") && res_obj->find("isError")->bool_val);
            assert_session_untouched();

            // Failing editor.undo AND editor.redo with auto_save=true MUST roll back cursor + world + UI!
            sess.set_auto_save(true);
            auto r_undo = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1})"));
            STRATUM_EXPECT_FALSE(r_undo.has_value());
            STRATUM_EXPECT_EQ(r_undo.error().code, ErrorCode::IoError);
            assert_session_untouched();

            auto r_redo = sess.call_tool("editor.undo", parse_ok(R"({"direction": "redo", "steps": 1})"));
            STRATUM_EXPECT_FALSE(r_redo.has_value());
            STRATUM_EXPECT_EQ(r_redo.error().code, ErrorCode::IoError);
            assert_session_untouched();
            sess.set_auto_save(false);

            // Failing scene.rollback(action="restore", save=true) MUST preserve world + undo/redo!
            auto r_rb = sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "cp1", "save": true})"));
            STRATUM_EXPECT_FALSE(r_rb.has_value());
            STRATUM_EXPECT_EQ(r_rb.error().code, ErrorCode::IoError);
            assert_session_untouched();
        }
        set_readonly(scene_path, false);

        // --- Mode 2: Directory colliding with scene filename (100% portable Linux root/non-root + Windows) ---
        {
            const fs::path parked = tmp.path / "parked_rank4_scene.stscene";
            fs::rename(scene_path, parked);
            fs::create_directory(scene_path);

            auto r_patch = sess.call_tool("scene.patch", failing_patch);
            STRATUM_EXPECT_FALSE(r_patch.has_value());
            STRATUM_EXPECT_EQ(r_patch.error().code, ErrorCode::IoError);
            assert_session_untouched();

            auto r_undo = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1, "save": true})"));
            STRATUM_EXPECT_FALSE(r_undo.has_value());
            STRATUM_EXPECT_EQ(r_undo.error().code, ErrorCode::IoError);
            assert_session_untouched();

            auto r_rb = sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "cp1", "save": true})"));
            STRATUM_EXPECT_FALSE(r_rb.has_value());
            STRATUM_EXPECT_EQ(r_rb.error().code, ErrorCode::IoError);
            assert_session_untouched();

            fs::remove(scene_path);
            fs::rename(parked, scene_path);
        }

        // --- Mode 3: Conflicting external disk revision rejects patch, undo(save=true), and rollback(save=true) ---
        {
            auto ext_doc = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(ext_doc.has_value());
            ext_doc->entities[0].pos.x += 5.0f;
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_doc, pre_base_rev).has_value());
            const std::string ext_bytes = read_all_bytes(scene_path);

            auto r_patch = sess.call_tool("scene.patch", failing_patch);
            STRATUM_EXPECT_TRUE(r_patch.has_value());
            STRATUM_EXPECT_FALSE(r_patch->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(r_patch->find("conflict")->bool_val);
            assert_session_untouched();
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), ext_bytes);

            auto r_undo = sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1, "save": true})"));
            STRATUM_EXPECT_FALSE(r_undo.has_value());
            STRATUM_EXPECT_EQ(r_undo.error().code, ErrorCode::Conflict);
            assert_session_untouched();
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), ext_bytes);

            auto r_rb = sess.call_tool("scene.rollback", parse_ok(R"({"action": "restore", "checkpoint": "cp1", "save": true})"));
            STRATUM_EXPECT_FALSE(r_rb.has_value());
            STRATUM_EXPECT_EQ(r_rb.error().code, ErrorCode::Conflict);
            assert_session_untouched();
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), ext_bytes);

            // Restore pre_disk_bytes so disk matches base_revision_ again
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs.write(pre_disk_bytes.data(), static_cast<std::streamsize>(pre_disk_bytes.size()));
        }

        // --- Proof that previous redo stack survived EVERY failed save above: redo replays Edit #2 cleanly! ---
        {
            auto redo_ok = sess.call_tool("editor.undo", parse_ok(R"({"direction": "redo", "steps": 1, "save": true})"));
            STRATUM_EXPECT_TRUE(redo_ok.has_value());
            STRATUM_EXPECT_TRUE(redo_ok->find("saved")->bool_val);
            STRATUM_EXPECT_TRUE(sess.scene_doc() == doc_after_e2);
            STRATUM_EXPECT_TRUE(sess.ui_specs() == ui_after_e2);
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 2u);
            STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), 0u);
            STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, sess.current_revision().token);
        }

        // --- Mode 4: Non-existent parent directory fails cleanly on Linux AND Windows without creating dir ---
        {
            const fs::path missing_dir = tmp.path / "nonexistent_parent_rank4";
            const fs::path missing_scene = missing_dir / "unwritable.stscene";
            AuthoringSession sess2;
            AuthoringSessionConfig cfg2{};
            cfg2.project_dir = tmp.path;
            cfg2.scene_path = missing_scene;
            cfg2.allow_missing_scene = true;
            STRATUM_EXPECT_TRUE(sess2.init(cfg2).has_value());

            STRATUM_EXPECT_TRUE(sess2.call_tool("scene.patch", parse_ok(R"({
                "ops": [{"op": "add", "name": "B1", "mesh": "proc://cube"}]
            })")).has_value());
            STRATUM_EXPECT_TRUE(sess2.call_tool("scene.patch", parse_ok(R"({
                "ops": [{"op": "add", "name": "B2", "mesh": "proc://sphere"}]
            })")).has_value());
            STRATUM_EXPECT_TRUE(sess2.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1})")).has_value());
            STRATUM_EXPECT_EQ(sess2.undo_stack().undo_count(), 1u);
            STRATUM_EXPECT_EQ(sess2.undo_stack().redo_count(), 1u);

            auto r_np = sess2.call_tool("scene.patch", parse_ok(R"({
                "save": true,
                "ops": [{"op": "add", "name": "B3", "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_FALSE(r_np.has_value());
            STRATUM_EXPECT_EQ(r_np.error().code, ErrorCode::IoError);
            STRATUM_EXPECT_FALSE(fs::exists(missing_dir));
            STRATUM_EXPECT_EQ(sess2.undo_stack().undo_count(), 1u);
            STRATUM_EXPECT_EQ(sess2.undo_stack().redo_count(), 1u);

            auto r_nu = sess2.call_tool("editor.undo", parse_ok(R"({"direction": "undo", "steps": 1, "save": true})"));
            STRATUM_EXPECT_FALSE(r_nu.has_value());
            STRATUM_EXPECT_EQ(r_nu.error().code, ErrorCode::IoError);
            STRATUM_EXPECT_FALSE(fs::exists(missing_dir));
            STRATUM_EXPECT_EQ(sess2.undo_stack().undo_count(), 1u);
            STRATUM_EXPECT_EQ(sess2.undo_stack().redo_count(), 1u);
            sess2.shutdown();
        }

        // --- Mode 5: blueprint.edit atomic save failure preserves existing .stbp & leaves zero .tmp files ---
        {
            JsonValue create_bp = parse_ok(R"({
                "create": true,
                "name": "Rank4AtomicGate",
                "save": true,
                "ops": [
                    {"op": "add_var", "name": "energy", "type": "Float", "default": 1.0},
                    {"op": "add_node", "id": 1, "kind": "OnUpdate", "pos": [10, 10]}
                ]
            })");
            create_bp.set("path", bp_path.string());
            STRATUM_EXPECT_TRUE(sess.call_tool("blueprint.edit", std::move(create_bp)).has_value());
            const std::string orig_bp_bytes = read_all_bytes(bp_path);
            STRATUM_EXPECT_FALSE(orig_bp_bytes.empty());

            // Read-only .stbp target -> fails cleanly with IoError, original bytes intact, zero .tmp files!
            set_readonly(bp_path, true);
            JsonValue fail_bp = parse_ok(R"({
                "save": true,
                "ops": [{"op": "add_var", "name": "should_not_persist", "type": "Bool", "default": true}]
            })");
            fail_bp.set("path", bp_path.string());
            auto bp_ro = sess.call_tool("blueprint.edit", std::move(fail_bp));
            STRATUM_EXPECT_FALSE(bp_ro.has_value());
            STRATUM_EXPECT_EQ(bp_ro.error().code, ErrorCode::IoError);
            STRATUM_EXPECT_EQ(read_all_bytes(bp_path), orig_bp_bytes);
            assert_no_temp_or_lock_files(tmp.path);
            set_readonly(bp_path, false);

            // File-blocked parent path (portable unwritable path) -> fails cleanly, zero .tmp files!
            const fs::path file_blocker = tmp.path / "blocker_regular_file";
            {
                std::ofstream ofs(file_blocker, std::ios::binary | std::ios::trunc);
                ofs << "blocker";
            }
            JsonValue blocked_bp = parse_ok(R"({
                "create": true,
                "name": "BlockedBp",
                "save": true,
                "ops": [{"op": "add_node", "id": 1, "kind": "OnUpdate", "pos": [0, 0]}]
            })");
            blocked_bp.set("path", (file_blocker / "child.stbp").string());
            auto bp_blk = sess.call_tool("blueprint.edit", std::move(blocked_bp));
            STRATUM_EXPECT_FALSE(bp_blk.has_value());
            STRATUM_EXPECT_EQ(bp_blk.error().code, ErrorCode::IoError);
            assert_no_temp_or_lock_files(tmp.path);

            // Writable again -> edit succeeds atomically!
            JsonValue ok_bp = parse_ok(R"({
                "save": true,
                "ops": [{"op": "add_var", "name": "restored_ok", "type": "Bool", "default": true}]
            })");
            ok_bp.set("path", bp_path.string());
            STRATUM_EXPECT_TRUE(sess.call_tool("blueprint.edit", std::move(ok_bp)).has_value());
            STRATUM_EXPECT_TRUE(read_all_bytes(bp_path).find("restored_ok") != std::string::npos);
            assert_no_temp_or_lock_files(tmp.path);
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_mcp_play_executes_full_simulation_subsystems_and_reports_telemetry) {
    TempDir tmp("mcp_r6_full_sim");
    fs::create_directories(tmp.path / "scenes");
    fs::create_directories(tmp.path / "scripts");
    fs::create_directories(tmp.path / "ai");
    fs::create_directories(tmp.path / "sequences");

    {
        std::ofstream sf(tmp.path / "scripts" / "mover.stscript", std::ios::binary | std::ios::trunc);
        sf << "var steps = 0.0\non_update { steps = steps + 1.0; add_pos(1.0 * dt, 0.0, 0.0) }\n";
    }
    {
        std::ofstream af(tmp.path / "ai" / "listener.stbt", std::ios::binary | std::ios::trunc);
        af << R"(behavior_tree "Listener" {
  version: 1
  root: 1
  node 1 "Root" { kind: Selector, children: [2, 4] }
  node 2 "Heard" { kind: Condition, children: [3], key: "has_target", op: ==, value: Bool true }
  node 3 "Alert" { kind: SetBlackboard, key: "mode", value: String "heard" }
  node 4 "Idle" { kind: SetBlackboard, key: "mode", value: String "idle" }
}
)";
    }
    {
        std::ofstream qf(tmp.path / "sequences" / "deck.stseq", std::ios::binary | std::ios::trunc);
        qf << R"(sequence "DeckMove" {
  version: 1
  duration: 1.0
  loop: false
  transform_track "Deck" {
    key { time: 0.0, pos: [0, 1, 0], rot: [0, 0, 0], scale: [1, 1, 1], visible: true, easing: "linear" }
    key { time: 1.0, pos: [4, 1, 0], rot: [0, 0, 0], scale: [1, 1, 1], visible: true, easing: "linear" }
  }
  particle_cues { cue { time: 0.1, target: "Emitter", burst: 16 } }
}
)";
    }
    const fs::path scene_path = tmp.path / "scenes" / "r6_mcp.stscene";
    {
        std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
        ofs << R"stscene(
scene "Rank6McpFullSim" {
  version: 2
  settings { gravity: [0, -9.81, 0] }
  camera "MainCamera" { pos: [0, 4, 10], look_at: [0, 1, 0], primary: true }
  entity "Mover" {
    pos: [0, 1, 0], mesh: "proc://cube"
    script: { uri: "../scripts/mover.stscript", kind: "vm", enabled: true }
  }
  entity "Deck" { pos: [0, 1, 0], mesh: "proc://cube" }
  entity "Beacon" {
    pos: [2, 1, 0], mesh: "proc://sphere"
    audio: { uri: "audio://sine/440", volume: 0.9, looping: true, spatial: true, playing: true, min_distance: 1.0, max_distance: 20.0 }
  }
  entity "Listener" {
    pos: [-2, 1, 0], mesh: "proc://capsule"
    ai_agent: { behavior_tree: "../ai/listener.stbt", sight_range: 0.5, fov_deg: 60.0, hearing_range: 18.0, hearing_threshold: 0.05, memory_duration: 5.0 }
  }
  entity "Emitter" {
    pos: [0, 1, 0]
    particle_emitter: { seed: 77, max_particles: 64, spawn_rate: 30, lifetime_min: 0.4, lifetime_max: 0.8, shape: point, emit_direction: [0, 1, 0], speed_min: 1, speed_max: 2 }
  }
  entity "Flag" {
    pos: [0, 3, -2]
    cloth: { cols: 4, rows: 4, width: 1.0, height: 1.0, pin_mode: top_edge, wind_velocity: [2.0, 0.0, 0.0], use_gpu_compute: false }
  }
}
)stscene";
    }

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        auto pr = sess.call_tool("runtime.play", parse_ok(R"({
            "sequence": "../sequences/deck.stseq",
            "play_sequence": true
        })"));
        STRATUM_EXPECT_TRUE(pr.has_value());

        auto sr = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 30})"));
        STRATUM_EXPECT_TRUE(sr.has_value());
        STRATUM_EXPECT_EQ(sr->find("fixed_tick")->number_val, 30.0);

        auto ir = sess.call_tool("runtime.inspect", parse_ok(R"({"include_components": true})"));
        STRATUM_EXPECT_TRUE(ir.has_value());
        if (ir) {
            STRATUM_EXPECT_EQ(ir->find("state_hash")->string_val, sr->find("state_hash")->string_val);
            const auto* subs = ir->find("subsystems");
            STRATUM_EXPECT_TRUE(subs != nullptr && subs->is_object());
            if (subs) {
                const auto* pj = subs->find("particles");
                const auto* aij = subs->find("ai");
                const auto* sj = subs->find("scripts");
                const auto* audj = subs->find("audio");
                STRATUM_EXPECT_TRUE(pj && pj->find("particles_alive") && pj->find("particles_alive")->number_val > 0.0);
                STRATUM_EXPECT_TRUE(aij && aij->find("agent_count") && aij->find("agent_count")->number_val == 1.0);
                STRATUM_EXPECT_TRUE(sj && sj->find("active") && sj->find("active")->bool_val);
                STRATUM_EXPECT_TRUE(audj && audj->find("active") && audj->find("active")->bool_val);
            }
        }

        // Verify Mover moved by script, Deck moved by sequence, Listener heard Beacon sound stimulus
        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        const auto& ps = *sess.play_session();
        STRATUM_EXPECT_NEAR(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("Mover"))->position.x, 0.5f, 1e-3f);
        STRATUM_EXPECT_NEAR(ps.world().get<ecs::TransformComponent>(ps.entity_map().entities.at("Deck"))->position.x, 2.0f, 1e-2f);
        const auto* bb = ps.ai()->get_blackboard(ps.entity_map().entities.at("Listener"));
        STRATUM_EXPECT_TRUE(bb != nullptr && bb->get_bool("has_target").value_or(false));
        STRATUM_EXPECT_EQ(bb ? bb->get_string("mode").value_or("") : "", std::string("heard"));

        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({"stop": true})")).has_value());
        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_reflection_schema_query_patch_undo_redo_and_validation) {
    TempDir tmp("stratum_rank11_mcp_refl");
    const fs::path scene_path = tmp.path / "refl_scene.stscene";
    {
        std::ofstream ofs(scene_path);
        ofs << R"stscene(scene "ReflScene" {
  version: 2
  camera "Main" { pos: [0, 2, 6], look_at: [0, 0, 0], fov: 60, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Hero" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.6, 0.5, 0.4, 1], metallic: 0.2, roughness: 0.5, emissive: 0.1 }
  }
}
)stscene";
    }

    {
        plugin::PluginManager pm;
#ifdef STRATUM_AETHER_PLUGIN_PATH
        const char* plugin_path = STRATUM_AETHER_PLUGIN_PATH;
        const std::string expected_plugin_comp = "AetherRelicCharge";
#elif defined(STRATUM_SAMPLE_PLUGIN_PATH)
        const char* plugin_path = STRATUM_SAMPLE_PLUGIN_PATH;
        const std::string expected_plugin_comp = "CitadelPluginBeacon";
#else
        const char* plugin_path = nullptr;
        const std::string expected_plugin_comp;
#endif
        if (plugin_path != nullptr && fs::exists(plugin_path)) {
            STRATUM_EXPECT_TRUE(pm.load_plugin(plugin_path).has_value());
        }

        AuthoringSession sess;
        sess.set_plugin_manager(&pm);
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. schema.components returns all 20+ built-ins + loaded plugin component
        auto sc = sess.call_tool("schema.components", parse_ok(R"({})"));
        STRATUM_EXPECT_TRUE(sc.has_value());
        if (sc) {
            STRATUM_EXPECT_TRUE(sc->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(sc->find("builtin_count")->number_val >= 21.0);
            if (!expected_plugin_comp.empty() && pm.plugin_count() > 0u) {
                STRATUM_EXPECT_TRUE(sc->find("plugin_count")->number_val >= 1.0);
            }
        }

        // Filter single built-in component (MaterialComponent) and verify range/enum metadata
        auto mat_sc = sess.call_tool("schema.components", parse_ok(R"({"component": "MaterialComponent"})"));
        STRATUM_EXPECT_TRUE(mat_sc.has_value());
        if (mat_sc) {
            const auto* comps = mat_sc->find("components");
            STRATUM_EXPECT_TRUE(comps && comps->is_array() && comps->array_val.size() == 1u);
            if (comps && comps->array_val.size() == 1u) {
                const auto* props = comps->array_val[0].find("properties");
                STRATUM_EXPECT_TRUE(props && props->is_array() && props->array_val.size() >= 15u);
                bool found_alpha_enum = false;
                bool found_roughness_range = false;
                for (const auto& p : props->array_val) {
                    const std::string pn = p.find("name")->string_val;
                    if (pn == "alpha_mode") {
                        found_alpha_enum = (p.find("type")->string_val == "Enum") &&
                                           (p.find("enum_entries") != nullptr && p.find("enum_entries")->array_val.size() == 3u);
                    }
                    if (pn == "roughness") {
                        found_roughness_range = p.find("has_range")->bool_val &&
                                                p.find("min_val")->number_val == 0.01 &&
                                                p.find("max_val")->number_val == 1.0;
                    }
                }
                STRATUM_EXPECT_TRUE(found_alpha_enum);
                STRATUM_EXPECT_TRUE(found_roughness_range);
            }
        }

        // Unknown component filter returns NotFound error
        auto unk_sc = sess.call_tool("schema.components", parse_ok(R"({"component": "DoesNotExistComp"})"));
        STRATUM_EXPECT_FALSE(unk_sc.has_value());
        STRATUM_EXPECT_EQ(unk_sc.error().code, ErrorCode::NotFound);

        // 2. Patch built-in reflected properties (MaterialComponent.roughness, alpha_mode) + Undo/Redo!
        auto patch_ok = sess.call_tool("scene.patch", parse_ok(R"({
            "label": "ReflectedMaterialPatch",
            "save": true,
            "ops": [
                {"op": "set_property", "entity": "Hero", "component": "MaterialComponent", "property": "roughness", "value": 0.15},
                {"op": "set_property", "entity": "Hero", "component": "MaterialComponent", "property": "alpha_mode", "value": "Mask"}
            ]
        })"));
        STRATUM_EXPECT_TRUE(patch_ok.has_value());
        STRATUM_EXPECT_NEAR(sess.scene_doc().entities[0].material->roughness, 0.15f, 1e-5f);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities[0].material->alpha_mode, 1u);

        // Reject out-of-range, invalid enum, read-only, and unknown reflected properties cleanly!
        const size_t undo_before_invalid = sess.undo_stack().undo_count();
        auto bad_range = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Hero", "component": "MaterialComponent", "property": "roughness", "value": 5.0}]
        })"));
        STRATUM_EXPECT_FALSE(bad_range.has_value());
        STRATUM_EXPECT_EQ(bad_range.error().code, ErrorCode::ValidationError);

        auto bad_enum = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Hero", "component": "MaterialComponent", "property": "alpha_mode", "value": "BogusMode"}]
        })"));
        STRATUM_EXPECT_FALSE(bad_enum.has_value());
        STRATUM_EXPECT_EQ(bad_enum.error().code, ErrorCode::ValidationError);

        auto bad_ro = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Hero", "component": "TransformComponent", "property": "dirty", "value": false}]
        })"));
        STRATUM_EXPECT_FALSE(bad_ro.has_value());
        STRATUM_EXPECT_EQ(bad_ro.error().code, ErrorCode::ValidationError);

        auto bad_field = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Hero", "component": "MaterialComponent", "property": "no_such_prop", "value": 1.0}]
        })"));
        STRATUM_EXPECT_FALSE(bad_field.has_value());
        STRATUM_EXPECT_EQ(bad_field.error().code, ErrorCode::ValidationError);

        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), undo_before_invalid);
        STRATUM_EXPECT_NEAR(sess.scene_doc().entities[0].material->roughness, 0.15f, 1e-5f);

        // Undo & Redo work cleanly on reflected patches
        STRATUM_EXPECT_TRUE(sess.call_tool("editor.undo", parse_ok(R"({"direction": "undo"})")).has_value());
        STRATUM_EXPECT_NEAR(sess.scene_doc().entities[0].material->roughness, 0.5f, 1e-5f);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities[0].material->alpha_mode, 0u);
        STRATUM_EXPECT_TRUE(sess.call_tool("editor.undo", parse_ok(R"({"direction": "redo"})")).has_value());
        STRATUM_EXPECT_NEAR(sess.scene_doc().entities[0].material->roughness, 0.15f, 1e-5f);

        // 3. Attach, query, patch, validate, reset, save/reload, and undo/redo plugin component!
        if (pm.plugin_count() > 0u && expected_plugin_comp == "AetherRelicCharge") {
            auto add_p = sess.call_tool("scene.patch", parse_ok(R"({
                "label": "AttachAetherRelic",
                "save": true,
                "ops": [
                    {"op": "add_component", "entity": "Hero", "component": "AetherRelicCharge",
                     "data": {"charge": 72.5, "resonance_mode": "Overcharged", "relic_tier": 3}}
                ]
            })"));
            STRATUM_EXPECT_TRUE(add_p.has_value());

            // Reject out-of-range charge (>100) and read-only relic_id!
            auto plug_oob = sess.call_tool("scene.patch", parse_ok(R"({
                "ops": [{"op": "set_property", "entity": "Hero", "component": "AetherRelicCharge", "property": "charge", "value": 999.0}]
            })"));
            STRATUM_EXPECT_FALSE(plug_oob.has_value());
            STRATUM_EXPECT_EQ(plug_oob.error().code, ErrorCode::ValidationError);

            auto plug_ro = sess.call_tool("scene.patch", parse_ok(R"({
                "ops": [{"op": "set_property", "entity": "Hero", "component": "AetherRelicCharge", "property": "relic_id", "value": "hacked"}]
            })"));
            STRATUM_EXPECT_FALSE(plug_ro.has_value());
            STRATUM_EXPECT_EQ(plug_ro.error().code, ErrorCode::ValidationError);

            // Query with include_reflected=true and component filter
            auto q = sess.call_tool("scene.query", parse_ok(R"({"component": "AetherRelicCharge", "include_reflected": true})"));
            STRATUM_EXPECT_TRUE(q.has_value());
            if (q) {
                STRATUM_EXPECT_EQ(q->find("entity_count")->number_val, 1.0);
                const auto& ej = q->find("entities")->array_val[0];
                const auto* rc = ej.find("reflected_components");
                STRATUM_EXPECT_TRUE(rc != nullptr && rc->find("AetherRelicCharge") != nullptr);
                if (rc && rc->find("AetherRelicCharge")) {
                    const auto* ac = rc->find("AetherRelicCharge");
                    STRATUM_EXPECT_NEAR(ac->find("charge")->number_val, 72.5, 1e-4);
                    STRATUM_EXPECT_EQ(ac->find("resonance_mode")->string_val, std::string("Overcharged"));
                    STRATUM_EXPECT_EQ(ac->find("relic_tier")->number_val, 3.0);
                }
            }

            // Disk roundtrip preserves custom_components cleanly
            auto reloaded = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(reloaded.has_value());
            if (reloaded) {
                auto gv = scene::get_entity_reflected_property(reloaded->entities[0], "AetherRelicCharge", "charge");
                STRATUM_EXPECT_TRUE(gv.has_value() && std::abs(gv->number_val - 72.5) < 1e-4);
            }

            // reset_property restores charge to default 25.0
            auto rst_p = sess.call_tool("scene.patch", parse_ok(R"({
                "ops": [{"op": "reset_property", "entity": "Hero", "component": "AetherRelicCharge", "property": "charge"}]
            })"));
            STRATUM_EXPECT_TRUE(rst_p.has_value());
            auto gv2 = scene::get_entity_reflected_property(sess.scene_doc().entities[0], "AetherRelicCharge", "charge");
            STRATUM_EXPECT_TRUE(gv2.has_value() && std::abs(gv2->number_val - 25.0) < 1e-4);
        }

        sess.set_plugin_manager(nullptr);
        sess.shutdown();
        pm.unload_all();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_scene_entity_no_silent_noop_and_unsupported_rejection) {
    {
        // Populate a SceneEntity with EVERY SceneEntity-attachable built-in component
        scene::SceneEntity ent{};
        ent.name = "FullCoverageEntity";
        ent.mesh = "proc://cube";
        ent.material = scene::SceneMaterial{};
        ent.physics = scene::ScenePhysics{};
        ent.character_controller = scene::SceneCharacterController{};
        ent.audio = scene::SceneAudio{};
        ent.script = scene::SceneScript{};
        ent.nav_agent = scene::SceneNavAgent{};
        ent.ai_agent = scene::SceneAiAgent{};
        ent.particle_emitter = scene::SceneParticleEmitter{};
        ent.cloth = scene::SceneCloth{};
        ent.hair = scene::SceneHair{};
        ent.atmosphere = scene::SceneAtmosphere{};
        ent.volumetric_clouds = scene::SceneVolumetricClouds{};
        ent.network = scene::SceneNetwork{};

        // 1. All 15 unbacked runtime properties + NameComponent.name MUST return ErrorCode::Unsupported
        struct UnbackedCase {
            const char* comp;
            const char* prop;
            JsonValue val;
        };
        const std::vector<UnbackedCase> unbacked_cases = {
            {"NameComponent", "name", JsonValue("Renamed")},
            {"MeshRendererComponent", "mesh_asset_id", JsonValue(99)},
            {"MeshRendererComponent", "lod_bias", JsonValue(2)},
            {"MeshRendererComponent", "cast_shadows", JsonValue(false)},
            {"MaterialComponent", "albedo_tex_id", JsonValue(7)},
            {"MaterialComponent", "normal_tex_id", JsonValue(8)},
            {"MaterialComponent", "orm_tex_id", JsonValue(9)},
            {"MaterialComponent", "emissive_tex_id", JsonValue(10)},
            {"MaterialComponent", "custom_material_id", JsonValue(11)},
            {"MaterialComponent", "virtual_tex_id", JsonValue(12)},
            {"RigidBodyDescComponent", "linear_velocity", parse_ok("[1,2,3]")},
            {"RigidBodyDescComponent", "angular_velocity", parse_ok("[0,1,0]")},
            {"CharacterControllerComponent", "velocity", parse_ok("[1,0,0]")},
            {"AudioSourceComponent", "clip_id", JsonValue(55)},
            {"ScriptComponent", "script_id", JsonValue(66)},
            {"AiAgentComponent", "bt_asset_id", JsonValue(77)}
        };
        for (const auto& uc : unbacked_cases) {
            STRATUM_EXPECT_FALSE(scene::is_entity_reflected_property_writable(uc.comp, uc.prop));
            auto st_set = scene::set_entity_reflected_property(ent, uc.comp, uc.prop, uc.val, ecs::RangePolicy::Clamp);
            STRATUM_EXPECT_FALSE(st_set.has_value());
            STRATUM_EXPECT_EQ(st_set.error().code, ErrorCode::Unsupported);

            auto st_rst = scene::reset_entity_reflected_property(ent, uc.comp, uc.prop);
            STRATUM_EXPECT_FALSE(st_rst.has_value());
            STRATUM_EXPECT_EQ(st_rst.error().code, ErrorCode::Unsupported);
        }
        auto st_rst_name_comp = scene::reset_entity_reflected_component(ent, "NameComponent");
        STRATUM_EXPECT_FALSE(st_rst_name_comp.has_value());
        STRATUM_EXPECT_EQ(st_rst_name_comp.error().code, ErrorCode::Unsupported);

        // 2. Exhaustive ZERO-silent-no-op check across ALL 21 built-in components and EVERY property!
        uint32_t verified_writable_props = 0u;
        for (const auto& desc : ecs::TypeRegistry::instance().builtin_types()) {
            if (!desc || !scene::entity_has_reflected_component(ent, desc->name)) {
                continue;
            }
            for (const ecs::PropertyMeta& pm : desc->properties) {
                if (pm.read_only || !scene::is_entity_reflected_property_writable(desc->name, pm.name)) {
                    continue;
                }
                auto before_val = scene::get_entity_reflected_property(ent, desc->name, pm.name);
                STRATUM_EXPECT_TRUE(before_val.has_value());
                if (!before_val) continue;

                // Construct a valid distinct mutation value for this PropertyType + range/enum
                JsonValue mutated = JsonValue::make_null();
                switch (pm.type) {
                    case ecs::PropertyType::Bool:
                        mutated = JsonValue(!before_val->bool_val);
                        break;
                    case ecs::PropertyType::Int32:
                    case ecs::PropertyType::UInt32:
                    case ecs::PropertyType::Int64:
                    case ecs::PropertyType::UInt64: {
                        const double cur = before_val->number_val;
                        double nxt = cur + 1.0;
                        if (pm.has_range && nxt > pm.max_val) nxt = std::max(pm.min_val, cur - 1.0);
                        mutated = JsonValue(nxt);
                        break;
                    }
                    case ecs::PropertyType::Float:
                    case ecs::PropertyType::Double: {
                        const double cur = before_val->number_val;
                        const double delta = (pm.has_range && (pm.max_val - pm.min_val) < 0.2) ? 0.005 : 0.05;
                        double nxt = cur + delta;
                        if (pm.has_range && nxt > pm.max_val) nxt = cur - delta;
                        mutated = JsonValue(nxt);
                        break;
                    }
                    case ecs::PropertyType::Float2: {
                        double x = before_val->array_val[0].number_val + 0.1;
                        if (pm.has_range && x > pm.max_val) x = pm.min_val;
                        mutated = JsonValue::make_array();
                        mutated.push_back(x);
                        mutated.push_back(before_val->array_val[1].number_val);
                        break;
                    }
                    case ecs::PropertyType::Float3: {
                        double x = before_val->array_val[0].number_val + 0.05;
                        if (pm.has_range && x > pm.max_val) x = pm.min_val;
                        mutated = JsonValue::make_array();
                        mutated.push_back(x);
                        mutated.push_back(before_val->array_val[1].number_val);
                        mutated.push_back(before_val->array_val[2].number_val);
                        break;
                    }
                    case ecs::PropertyType::Float4: {
                        double x = before_val->array_val[0].number_val + 0.05;
                        if (pm.has_range && x > pm.max_val) x = pm.min_val;
                        mutated = JsonValue::make_array();
                        mutated.push_back(x);
                        mutated.push_back(before_val->array_val[1].number_val);
                        mutated.push_back(before_val->array_val[2].number_val);
                        mutated.push_back(before_val->array_val[3].number_val);
                        break;
                    }
                    case ecs::PropertyType::Quat: {
                        const Quat q = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), radians(45.0f));
                        mutated = JsonValue::make_array();
                        mutated.push_back(q.x);
                        mutated.push_back(q.y);
                        mutated.push_back(q.z);
                        mutated.push_back(q.w);
                        break;
                    }
                    case ecs::PropertyType::String:
                    case ecs::PropertyType::AssetUri:
                        mutated = JsonValue(before_val->string_val + "_mut");
                        break;
                    case ecs::PropertyType::Enum: {
                        std::string next_en = pm.enum_entries.front().name;
                        for (const auto& ee : pm.enum_entries) {
                            if (ee.name != before_val->string_val) {
                                next_en = ee.name;
                                break;
                            }
                        }
                        mutated = JsonValue(next_en);
                        break;
                    }
                    case ecs::PropertyType::Flags:
                        mutated = JsonValue(static_cast<uint64_t>(static_cast<uint64_t>(before_val->number_val) ^ uint64_t{1}));
                        break;
                }

                auto st = scene::set_entity_reflected_property(ent, desc->name, pm.name, mutated, ecs::RangePolicy::Clamp);
                STRATUM_EXPECT_TRUE(st.has_value());
                auto after_val = scene::get_entity_reflected_property(ent, desc->name, pm.name);
                STRATUM_EXPECT_TRUE(after_val.has_value());
                if (after_val) {
                    // Prove the mutation ACTUALLY persisted (zero silent no-ops!)
                    STRATUM_EXPECT_TRUE(scene::dump_json(*after_val, 0) != scene::dump_json(*before_val, 0));
                }
                ++verified_writable_props;
            }

            // Roundtrip serialize(include_read_only=false) -> apply_reflected_component_json MUST succeed!
            auto ser = scene::serialize_entity_reflected_component(ent, desc->name, false);
            STRATUM_EXPECT_TRUE(ser.has_value());
            if (ser && desc->name != "NameComponent") {
                scene::SceneEntity copy = ent;
                auto app_st = scene::apply_reflected_component_json(copy, desc->name, *ser, ecs::RangePolicy::Reject);
                STRATUM_EXPECT_TRUE(app_st.has_value());
            }
        }
        STRATUM_EXPECT_TRUE(verified_writable_props >= 140u);

        // 3. scene.patch rejects unbacked properties cleanly without polluting UndoStack
        TempDir tmp("mcp_r11_unbacked");
        const fs::path sp = tmp.path / "unbacked.stscene";
        {
            std::ofstream ofs(sp);
            ofs << R"stscene(scene "UnbackedTest" {
  version: 2
  camera "Main" { pos: [0, 2, 6], look_at: [0, 0, 0], fov: 60, primary: true }
  entity "Box" {
    pos: [0, 0, 0], mesh: "proc://cube"
    material: { albedo: [0.5, 0.5, 0.5, 1.0], roughness: 0.5 }
  }
}
)stscene";
        }
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = sp;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        auto p_cast = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Box", "component": "MeshRendererComponent", "property": "cast_shadows", "value": false}]
        })"));
        STRATUM_EXPECT_FALSE(p_cast.has_value());
        STRATUM_EXPECT_EQ(p_cast.error().code, ErrorCode::Unsupported);

        auto p_tex = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Box", "component": "MaterialComponent", "property": "albedo_tex_id", "value": 99}]
        })"));
        STRATUM_EXPECT_FALSE(p_tex.has_value());
        STRATUM_EXPECT_EQ(p_tex.error().code, ErrorCode::Unsupported);

        auto p_name = sess.call_tool("scene.patch", parse_ok(R"({
            "ops": [{"op": "set_property", "entity": "Box", "component": "NameComponent", "property": "name", "value": "Other"}]
        })"));
        STRATUM_EXPECT_FALSE(p_name.has_value());
        STRATUM_EXPECT_EQ(p_name.error().code, ErrorCode::Unsupported);

        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);
        sess.shutdown();

        // 4. Out-of-bounds double -> Enum/Flags rejected safely & exact typed conversion for in-bounds numbers
        auto oob_enum = scene::property_value_from_json(JsonValue(1e30), ecs::PropertyType::Enum);
        STRATUM_EXPECT_FALSE(oob_enum.has_value());
        STRATUM_EXPECT_EQ(oob_enum.error().code, ErrorCode::ValidationError);

        auto oob_flags = scene::property_value_from_json(JsonValue(1e30), ecs::PropertyType::Flags);
        STRATUM_EXPECT_FALSE(oob_flags.has_value());
        STRATUM_EXPECT_EQ(oob_flags.error().code, ErrorCode::ValidationError);

        auto ok_i32 = scene::property_value_from_json(JsonValue(42), ecs::PropertyType::Int32);
        STRATUM_EXPECT_TRUE(ok_i32.has_value() && ok_i32->type == ecs::PropertyType::Int32 && ok_i32->as_int32() == 42);
        auto ok_i64 = scene::property_value_from_json(JsonValue(int64_t{10000000000LL}), ecs::PropertyType::Int64);
        STRATUM_EXPECT_TRUE(ok_i64.has_value() && ok_i64->type == ecs::PropertyType::Int64 && ok_i64->as_int64() == 10000000000LL);
        auto ok_u64 = scene::property_value_from_json(JsonValue(uint64_t{10000000000ULL}), ecs::PropertyType::UInt64);
        STRATUM_EXPECT_TRUE(ok_u64.has_value() && ok_u64->type == ecs::PropertyType::UInt64 && ok_u64->as_uint64() == 10000000000ULL);
        auto ok_f32 = scene::property_value_from_json(JsonValue(0.25), ecs::PropertyType::Float);
        STRATUM_EXPECT_TRUE(ok_f32.has_value() && ok_f32->type == ecs::PropertyType::Float && std::abs(ok_f32->as_float() - 0.25f) < 1e-6f);

        // 5. schema.components accurately reports scene_entity_writable per property
        auto mesh_desc = ecs::TypeRegistry::instance().find_by_name("MeshRendererComponent");
        STRATUM_EXPECT_TRUE(mesh_desc != nullptr);
        if (mesh_desc) {
            const JsonValue sj = scene::component_desc_to_schema_json(*mesh_desc);
            const auto* props = sj.find("properties");
            STRATUM_EXPECT_TRUE(props != nullptr && props->is_array());
            bool saw_visible_writable = false;
            bool saw_cast_shadows_non_writable = false;
            if (props) {
                for (const auto& pj : props->array_val) {
                    const auto* nm = pj.find("name");
                    const auto* sw = pj.find("scene_entity_writable");
                    if (nm && sw && sw->is_bool()) {
                        if (nm->string_val == "visible" && sw->bool_val) saw_visible_writable = true;
                        if (nm->string_val == "cast_shadows" && !sw->bool_val) saw_cast_shadows_non_writable = true;
                    }
                }
            }
        STRATUM_EXPECT_TRUE(saw_visible_writable);
        STRATUM_EXPECT_TRUE(saw_cast_shadows_non_writable);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_mcp_scheduler_introspection_and_play_execution) {
    {
        TempDir tmp("mcp_r12_sched");
        const fs::path sp = tmp.path / "sched.stscene";
        {
            std::ofstream ofs(sp);
            ofs << R"stscene(scene "SchedulerMcpTest" {
  version: 2
  camera "Main" { pos: [0, 2, 6], look_at: [0, 0, 0], fov: 60, primary: true }
  entity "Cube" {
    pos: [0, 2, 0], mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5] }
    particle_emitter: { seed: 7, max_particles: 32, spawn_rate: 12.0 }
  }
}
)stscene";
        }

        plugin::PluginManager pm;
#ifdef STRATUM_AETHER_PLUGIN_PATH
        if (fs::exists(STRATUM_AETHER_PLUGIN_PATH)) {
            STRATUM_EXPECT_TRUE(pm.load_plugin(STRATUM_AETHER_PLUGIN_PATH).has_value());
        }
#endif

        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = sp;
        cfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
        if (pm.plugin_count() > 0u) {
            sess.set_plugin_manager(&pm);
        }

        // 1. Edit-mode runtime.inspect exposes canonical scheduler DAG + Graphviz DOT
        auto edit_insp = sess.call_tool("runtime.inspect", parse_ok(R"({"include_scheduler": true, "include_scheduler_dot": true})"));
        STRATUM_EXPECT_TRUE(edit_insp.has_value());
        if (edit_insp) {
            const auto* sched = edit_insp->find("scheduler");
            STRATUM_EXPECT_TRUE(sched != nullptr && sched->is_object());
            if (sched) {
                STRATUM_EXPECT_TRUE(sched->find("total_systems")->number_val >= 20.0);
                STRATUM_EXPECT_TRUE(sched->find("max_parallel_width")->number_val >= 3.0);
                const auto* dot = sched->find("dot");
                STRATUM_EXPECT_TRUE(dot != nullptr && dot->is_string() &&
                                    dot->string_val.find("digraph StratumSystemSchedule") != std::string::npos);
            }
        }

        // 2. Play mode + 4 fixed steps -> live scheduler reports execution_count == 4 for FixedPostPhysics systems
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", parse_ok(R"({})")).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("runtime.step", parse_ok(R"({"ticks": 4})")).has_value());

        auto play_insp = sess.call_tool("runtime.inspect", parse_ok(R"({"include_scheduler": true})"));
        STRATUM_EXPECT_TRUE(play_insp.has_value());
        if (play_insp && play_insp->find("scheduler")) {
            const auto* sched = play_insp->find("scheduler");
            const auto* syss = sched->find("systems");
            STRATUM_EXPECT_TRUE(syss != nullptr && syss->is_array());
            bool saw_particle_sim_ran = false;
            bool saw_aether_ticker = false;
            bool cloth_reads_hierarchy = false;
            bool hair_reads_hierarchy = false;
            bool particle_reads_hierarchy = false;
            auto has_read_comp = [](const JsonValue& sj, std::string_view comp_name) {
                const auto* rc = sj.find("reads_components");
                if (!rc || !rc->is_array()) return false;
                for (const auto& item : rc->array_val) {
                    if (item.is_string() && item.string_val == comp_name) return true;
                }
                return false;
            };
            if (syss) {
                for (const auto& sj : syss->array_val) {
                    const std::string nm = sj.find("name")->string_val;
                    const double cnt = sj.find("execution_count")->number_val;
                    if (nm == "ClothSim") cloth_reads_hierarchy = has_read_comp(sj, "HierarchyComponent");
                    if (nm == "HairSim") hair_reads_hierarchy = has_read_comp(sj, "HierarchyComponent");
                    if (nm == "ParticleSim") {
                        particle_reads_hierarchy = has_read_comp(sj, "HierarchyComponent");
                        if (cnt == 4.0) saw_particle_sim_ran = true;
                    }
                    if (nm == "aether_score_ticker" && cnt == 4.0 && !sj.find("main_thread_only")->bool_val) {
                        saw_aether_ticker = true;
                    }
                }
            }
            STRATUM_EXPECT_TRUE(cloth_reads_hierarchy);
            STRATUM_EXPECT_TRUE(hair_reads_hierarchy);
            STRATUM_EXPECT_TRUE(particle_reads_hierarchy);
            STRATUM_EXPECT_TRUE(saw_particle_sim_ran);
            if (pm.plugin_count() > 0u) {
                STRATUM_EXPECT_TRUE(saw_aether_ticker);
            }
        }

        // 3. profiler.capture includes live scheduler DAG report
        auto prof = sess.call_tool("profiler.capture", parse_ok(R"({"frames": 2, "include_gpu": false, "include_scheduler_dot": true})"));
        STRATUM_EXPECT_TRUE(prof.has_value());
        if (prof) {
            const auto* sched = prof->find("scheduler");
            STRATUM_EXPECT_TRUE(sched != nullptr && sched->is_object());
            if (sched) {
                STRATUM_EXPECT_TRUE(sched->find("total_systems")->number_val >= 20.0);
                STRATUM_EXPECT_TRUE(sched->find("dot") != nullptr && sched->find("dot")->is_string());
            }
        }

        sess.set_plugin_manager(nullptr);
        sess.shutdown();
        pm.unload_all();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_mcp_residency_telemetry_in_profiler_capture_runtime_inspect_and_asset_query) {
    TempDir tmp("mcp_rank13_residency");
    const fs::path scene_path = tmp.path / "res_scene.stscene";
    write_text_file(scene_path, R"stscene(
scene "ResidencyMcpScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "Cam" { pos: [0, 3, 8], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Hero" { pos: [0, 0, 0], mesh: "proc://cube" }
}
)stscene");

    {
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // Add two restreamable 512 KiB textures directly into edit_assets() and configure a tight budget
        const fs::path t0_path = tmp.path / "t0.sttex";
        const fs::path t1_path = tmp.path / "t1.sttex";
        for (const auto& tp : {t0_path, t1_path}) {
            assets::TextureData td{};
            td.width = 512u;
            td.height = 256u;
            td.mip_levels = 1u;
            td.srgb = true;
            td.format = assets::TextureFormat::RGBA8;
            td.rgba8.assign(512u * 256u * 4u, 180u);
            STRATUM_EXPECT_TRUE(assets::save_sttex(tp, td).has_value());
        }

        auto id0 = sess.edit_assets().load_texture(t0_path.string(), {}, true);
        auto id1 = sess.edit_assets().load_texture(t1_path.string(), {}, true);
        STRATUM_EXPECT_TRUE(id0 && id1);
        sess.edit_assets().pin_asset(*id0, assets::AssetKind::Texture);

        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 640ULL * 1024ULL;
        bcfg.cpu_hard_budget_bytes = 640ULL * 1024ULL;
        bcfg.min_frames_before_evict = 0u;
        bcfg.thrash_window_frames = 20u;
        sess.edit_assets().set_residency_budget(bcfg);

        // Enforce eviction on unpinned t1, then immediately reload t1 within thrash window
        std::unordered_set<uint64_t> active_meshes;
        std::unordered_set<uint64_t> active_tex;
        scene::collect_world_asset_refs(sess.edit_world(), active_meshes, active_tex);
        (void)sess.edit_assets().enforce_residency_budget(10ULL, active_meshes, active_tex);
        STRATUM_EXPECT_EQ(sess.edit_assets().get_texture(*id1), nullptr);
        sess.edit_assets().set_residency_frame(14ULL);
        STRATUM_EXPECT_TRUE(sess.edit_assets().ensure_texture_resident(*id1).has_value());

        // 1. profiler.capture MUST include live residency JSON stats!
        auto prof = sess.call_tool("profiler.capture", parse_ok(R"({"frames": 2, "include_gpu": false})"));
        STRATUM_EXPECT_TRUE(prof.has_value());
        if (prof) {
            const auto* res = prof->find("residency");
            STRATUM_EXPECT_TRUE(res != nullptr && res->is_object());
            if (res) {
                STRATUM_EXPECT_TRUE(res->find("resident_count")->number_val >= 3.0);
                STRATUM_EXPECT_EQ(res->find("pinned_count")->number_val, 1.0);
                STRATUM_EXPECT_EQ(res->find("cpu_hard_budget_bytes")->number_val, static_cast<double>(640ULL * 1024ULL));
                STRATUM_EXPECT_TRUE(res->find("cpu_used_bytes")->number_val >= static_cast<double>(1024ULL * 1024ULL));
                STRATUM_EXPECT_TRUE(res->find("evictions_total")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(res->find("reloads_total")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(res->find("thrash_warnings")->number_val >= 1.0);
            }
            const auto* cache = prof->find("cache");
            STRATUM_EXPECT_TRUE(cache != nullptr && cache->is_object());
            if (cache) {
                STRATUM_EXPECT_TRUE(cache->find("pipeline_cache_warm") != nullptr &&
                                    cache->find("pipeline_cache_warm")->is_bool());
                STRATUM_EXPECT_TRUE(cache->find("pipeline_cache_bytes") != nullptr &&
                                    cache->find("pipeline_cache_bytes")->is_number());
                STRATUM_EXPECT_TRUE(cache->find("shader_cache_hits") != nullptr &&
                                    cache->find("shader_cache_hits")->is_number());
                STRATUM_EXPECT_TRUE(cache->find("shader_cache_misses") != nullptr &&
                                    cache->find("shader_cache_misses")->is_number());
            }
        }

        // 2. runtime.inspect MUST include live residency JSON stats!
        auto insp = sess.call_tool("runtime.inspect", parse_ok(R"({"include_residency": true})"));
        STRATUM_EXPECT_TRUE(insp.has_value());
        if (insp) {
            const auto* res = insp->find("residency");
            STRATUM_EXPECT_TRUE(res != nullptr && res->is_object());
            if (res) {
                STRATUM_EXPECT_EQ(res->find("pinned_count")->number_val, 1.0);
                STRATUM_EXPECT_TRUE(res->find("evictions_total")->number_val >= 1.0);
            }
        }

        // 3. asset.query MUST filter cleanly by kind and state!
        auto aq = sess.call_tool("asset.query", parse_ok(R"({"kind": "texture", "state": "Pinned"})"));
        STRATUM_EXPECT_TRUE(aq.has_value());
        if (aq) {
            const auto* arr = aq->find("assets");
            STRATUM_EXPECT_TRUE(arr != nullptr && arr->is_array() && arr->array_val.size() == 1u);
            if (arr && arr->array_val.size() == 1u) {
                STRATUM_EXPECT_EQ(arr->array_val[0].find("state")->string_val, std::string("Pinned"));
                STRATUM_EXPECT_EQ(arr->array_val[0].find("kind")->string_val, std::string("texture"));
            }
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank14_mcp_diagnostic_snapshot_tool) {
    TempDir tmp("mcp_diag_snap");
    const fs::path scene_path = tmp.path / "diag_scene.stscene";
    write_text_file(scene_path, R"stscene(
scene "DiagMcpScene" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Anchor" { pos: [0, 0.5, 0] mesh: "proc://cube" }
}
)stscene");

    const fs::path snap_path = tmp.path / "mcp_diag.stcrash.json";
    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        JsonValue args = JsonValue::make_object();
        args.set("out_path", snap_path.string());
        args.set("reason", "mcp_unit_diagnostic");
        args.set("include_report", true);
        auto res = sess.call_tool("diagnostic.snapshot", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            STRATUM_EXPECT_TRUE(res->find("ok") && res->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(res->find("fatal") && !res->find("fatal")->bool_val);
            STRATUM_EXPECT_EQ(res->find("reason")->string_val, std::string("mcp_unit_diagnostic"));
            STRATUM_EXPECT_TRUE(res->find("stack_frame_count")->number_val > 0.0);
            const auto* bc = res->find("breadcrumbs");
            STRATUM_EXPECT_TRUE(bc && bc->is_object());
            if (bc) {
                STRATUM_EXPECT_EQ(bc->find("last_mcp_tool")->string_val, std::string("diagnostic.snapshot"));
                STRATUM_EXPECT_TRUE(bc->find("scene_path")->string_val.find("diag_scene.stscene") != std::string::npos);
            }
            const auto* embedded = res->find("snapshot");
            STRATUM_EXPECT_TRUE(embedded && embedded->is_object());
            if (embedded) {
                STRATUM_EXPECT_TRUE(embedded->find("fatal") && !embedded->find("fatal")->bool_val);
                STRATUM_EXPECT_TRUE(embedded->find("memory_tracker") && embedded->find("memory_tracker")->is_object());
                STRATUM_EXPECT_TRUE(embedded->find("stack_frames") && embedded->find("stack_frames")->is_array() &&
                                    !embedded->find("stack_frames")->array_val.empty());
            }
        }

        STRATUM_EXPECT_TRUE(fs::exists(snap_path));
        std::ifstream ifs(snap_path, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto parsed_disk = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed_disk.has_value() && parsed_disk->is_object());
        if (parsed_disk && parsed_disk->is_object()) {
            STRATUM_EXPECT_EQ(parsed_disk->find("signal_name")->string_val, std::string("NONE"));
            STRATUM_EXPECT_EQ(parsed_disk->find("breadcrumbs")->find("last_mcp_tool")->string_val,
                              std::string("diagnostic.snapshot"));
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_mcp_render_capture_debug_schema_and_validation) {
    // 1. Verify render.capture tool schema exposes debug_view and debug_overlays
    bool found_rc = false;
    for (const auto& def : AuthoringSession::tool_definitions()) {
        if (def.name == "render.capture") {
            found_rc = true;
            const auto* props = def.input_schema.find("properties");
            STRATUM_EXPECT_TRUE(props != nullptr && props->is_object());
            if (props) {
                STRATUM_EXPECT_TRUE(props->find("debug_view") != nullptr);
                STRATUM_EXPECT_TRUE(props->find("debug_overlays") != nullptr);
            }
        }
    }
    STRATUM_EXPECT_TRUE(found_rc);

    // 2. Verify argument validation with a lightweight mock GPU backend (CPU-only safe!)
    struct MockDebugGpuBackend final : public IMcpGpuBackend {
        rhi::DebugViewMode last_view = rhi::DebugViewMode::Lit;
        editor::DebugOverlayFlags last_overlays = editor::DebugOverlayFlags::None;
        Result<RenderCaptureResponse> capture_render(
            const scene::SceneDocument&,
            ecs::World&,
            assets::AssetRegistry&,
            ui::UiContext*,
            const RenderCaptureRequest& req) override {
            last_view = req.debug_view;
            last_overlays = req.debug_overlays;
            RenderCaptureResponse resp{};
            resp.output_path = req.out_path;
            resp.width = req.width;
            resp.height = req.height;
            resp.camera_used = "MainCam";
            resp.debug_view_used = std::string(rhi::debug_view_mode_name(req.debug_view));
            resp.debug_overlay_lines = (req.debug_overlays != editor::DebugOverlayFlags::None) ? 42u : 0u;
            return resp;
        }
        Result<GpuProfileSample> profile_frames(
            const scene::SceneDocument&, ecs::World&, assets::AssetRegistry&, ui::UiContext*,
            uint32_t, uint32_t, uint32_t, bool) override {
            return GpuProfileSample{};
        }
    };

    TempDir tmp("mcp_r16_dbg_schema");
    const fs::path sp = tmp.path / "dbg.stscene";
    write_text_file(sp, R"stscene(
scene "DbgSchema" {
  version: 2
  camera "MainCam" { pos: [0, 2, 6], look_at: [0, 0, 0], fov: 60 }
  entity "Box" { pos: [0, 0.5, 0], mesh: "proc://cube" }
}
)stscene");

    {
        AuthoringSession sess;
        auto mock = std::make_unique<MockDebugGpuBackend>();
        MockDebugGpuBackend* mock_ptr = mock.get();
        sess.set_gpu_backend(std::move(mock));
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = sp;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // Valid debug_view + debug_overlays
        auto ok = sess.call_tool("render.capture", parse_ok(R"({
            "out_path": "out.ppm",
            "debug_view": "shadow_cascades",
            "debug_overlays": ["physics", "lights", "ai"]
        })"));
        STRATUM_EXPECT_TRUE(ok.has_value());
        STRATUM_EXPECT_EQ(mock_ptr->last_view, rhi::DebugViewMode::ShadowCascades);
        STRATUM_EXPECT_TRUE(editor::has_overlay(mock_ptr->last_overlays, editor::DebugOverlayFlags::PhysicsColliders));
        STRATUM_EXPECT_TRUE(editor::has_overlay(mock_ptr->last_overlays, editor::DebugOverlayFlags::LightBounds));
        STRATUM_EXPECT_TRUE(editor::has_overlay(mock_ptr->last_overlays, editor::DebugOverlayFlags::AiPerception));
        if (ok) {
            STRATUM_EXPECT_EQ(ok->find("debug_view")->string_val, std::string("shadow_cascades"));
            STRATUM_EXPECT_EQ(ok->find("debug_overlay_lines")->number_val, 42.0);
        }

        // Reject invalid debug_view & invalid debug_overlays
        auto bad_v = sess.call_tool("render.capture", parse_ok(R"({
            "out_path": "out.ppm",
            "debug_view": "bogus_view"
        })"));
        STRATUM_EXPECT_FALSE(bad_v.has_value());
        STRATUM_EXPECT_EQ(bad_v.error().code, ErrorCode::InvalidArgument);

        auto bad_o = sess.call_tool("render.capture", parse_ok(R"({
            "out_path": "out.ppm",
            "debug_overlays": ["physics", "bogus_overlay"]
        })"));
        STRATUM_EXPECT_FALSE(bad_o.has_value());
        STRATUM_EXPECT_EQ(bad_o.error().code, ErrorCode::InvalidArgument);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank1_mcp_lock_timeout_unparseable_and_concurrent_merge) {
    TempDir tmp("r1_mcp_lock_merge");
    const fs::path scene_path = tmp.path / "mcp_r1.stscene";

    {
        const std::string initial_scene = R"(
scene "Rank1McpScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 1, 0], fov: 60, near: 0.1, far: 200, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 1, 1], intensity: 3.0 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [16, 1, 16]
    mesh: "proc://cube"
    physics: { body: static, shape: box, half_extents: [8, 0.5, 8] }
  }
  entity "BoxA" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.8, 0.3, 0.2, 1.0], roughness: 0.4, metallic: 0.1 }
  }
}
)";
        {
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs << initial_scene;
        }

        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        scene::SceneLockOptions fast_timeout{};
        fast_timeout.timeout_ms = 60u;
        fast_timeout.stale_age_ms = 60000u;
        fast_timeout.retry_sleep_ms = 2u;
        sess.set_lock_options(fast_timeout);

        // Create 2 saved edits + 1 undo so BOTH undo_stack and redo_stack are non-empty
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", parse_ok(R"({
            "label": "Step1",
            "save": true,
            "ops": [{"op": "add", "name": "Prop1", "pos": [2, 1, 0], "mesh": "proc://cube"}]
        })")).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.rollback", parse_ok(R"({"action":"create","checkpoint":"cp_base"})")).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("scene.patch", parse_ok(R"({
            "label": "Step2",
            "save": true,
            "ops": [{"op": "add", "name": "Prop2", "pos": [-2, 1, 0], "mesh": "proc://sphere"}]
        })")).has_value());
        STRATUM_EXPECT_TRUE(sess.call_tool("editor.undo", parse_ok(R"({"direction":"undo","steps":1,"save":true})")).has_value());
        STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), 1u);

        const scene::SceneDocument pre_doc = sess.scene_doc();
        const std::string pre_rev = sess.current_revision().token;
        const std::string pre_base = sess.base_revision().token;
        const uint64_t pre_hash = sess.compute_edit_state_hash();

        auto assert_untouched = [&]() {
            STRATUM_EXPECT_TRUE(sess.scene_doc() == pre_doc);
            STRATUM_EXPECT_EQ(sess.current_revision().token, pre_rev);
            STRATUM_EXPECT_EQ(sess.base_revision().token, pre_base);
            STRATUM_EXPECT_EQ(sess.compute_edit_state_hash(), pre_hash);
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 1u);
            STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), 1u);
        };

        // 1. Lock timeout while another thread holds SceneFileLock: ALL mutating save tools
        //    must fail cleanly and leave in-memory doc, ECS world, and undo/redo stacks intact!
        {
            std::atomic<bool> lock_ready{false};
            std::atomic<bool> release_lock{false};
            std::thread holder([&]() {
                auto lk = scene::SceneFileLock::acquire(scene_path);
                lock_ready.store(lk.has_value(), std::memory_order_release);
                while (!release_lock.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            });
            while (!lock_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            auto r_patch = sess.call_tool("scene.patch", parse_ok(R"({
                "label": "MustTimeout",
                "save": true,
                "ops": [{"op": "add", "name": "TimeoutGhost", "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_FALSE(r_patch.has_value());
            STRATUM_EXPECT_EQ(r_patch.error().code, ErrorCode::IoError);
            assert_untouched();

            auto r_undo = sess.call_tool("editor.undo", parse_ok(R"({"direction":"undo","steps":1,"save":true})"));
            STRATUM_EXPECT_FALSE(r_undo.has_value());
            STRATUM_EXPECT_EQ(r_undo.error().code, ErrorCode::IoError);
            assert_untouched();

            auto r_redo = sess.call_tool("editor.undo", parse_ok(R"({"direction":"redo","steps":1,"save":true})"));
            STRATUM_EXPECT_FALSE(r_redo.has_value());
            STRATUM_EXPECT_EQ(r_redo.error().code, ErrorCode::IoError);
            assert_untouched();

            auto r_rb = sess.call_tool("scene.rollback", parse_ok(R"({"action":"restore","checkpoint":"cp_base","save":true})"));
            STRATUM_EXPECT_FALSE(r_rb.has_value());
            STRATUM_EXPECT_EQ(r_rb.error().code, ErrorCode::IoError);
            assert_untouched();

            release_lock.store(true, std::memory_order_release);
            holder.join();
        }

        // 2. Unparseable disk file returns structured conflict (NEVER InvalidArgument!)
        {
            std::ifstream ifs(scene_path, std::ios::binary);
            const std::string saved_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            {
                std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
                ofs << "scene \"CorruptBroken\" { entity ";
            }

            auto r_fail = sess.call_tool("scene.patch", parse_ok(R"({
                "save": true,
                "conflict_policy": "fail",
                "ops": [{"op": "add", "name": "UnparseableGhost", "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_TRUE(r_fail.has_value());
            STRATUM_EXPECT_FALSE(r_fail->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(r_fail->find("conflict")->bool_val);
            STRATUM_EXPECT_EQ(r_fail->find("code")->string_val, std::string("conflict"));
            assert_untouched();

            auto r_merge = sess.call_tool("scene.patch", parse_ok(R"({
                "save": true,
                "conflict_policy": "merge",
                "ops": [{"op": "add", "name": "UnparseableGhost2", "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_TRUE(r_merge.has_value());
            STRATUM_EXPECT_FALSE(r_merge->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(r_merge->find("conflict")->bool_val);
            assert_untouched();

            std::ofstream restore_ofs(scene_path, std::ios::binary | std::ios::trunc);
            restore_ofs.write(saved_bytes.data(), static_cast<std::streamsize>(saved_bytes.size()));
        }

        // 2B. Bogus or mismatched expected_revision under conflict_policy="merge" when disk diverged
        //     MUST reject with structured conflict and NEVER sneak mutations onto disk!
        {
            auto ext_doc = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(ext_doc.has_value());
            scene::SceneEntity remote_prop{};
            remote_prop.name = "RemoteDivergedMarker";
            remote_prop.pos = Float3{10.0f, 1.0f, 0.0f};
            remote_prop.mesh = "proc://sphere";
            ext_doc->entities.push_back(std::move(remote_prop));
            scene::SceneRevision rev_disk_r1{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_doc, {}, &rev_disk_r1).has_value());

            const size_t undo_before = sess.undo_stack().undo_count();
            const size_t redo_before = sess.undo_stack().redo_count();

            auto r_bogus = sess.call_tool("scene.patch", parse_ok(R"({
                "expected_revision": "rev:0000000000000000",
                "conflict_policy": "merge",
                "save": true,
                "ops": [{"op": "add", "name": "BogusRevSneak", "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_TRUE(r_bogus.has_value());
            STRATUM_EXPECT_FALSE(r_bogus->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(r_bogus->find("conflict")->bool_val);
            STRATUM_EXPECT_EQ(r_bogus->find("code")->string_val, std::string("conflict"));
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), undo_before);
            STRATUM_EXPECT_EQ(sess.undo_stack().redo_count(), redo_before);
            STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_disk_r1.token);

            // Passing disk_rev (which does not match session's mem_rev) MUST also reject!
            const std::string disk_rev_patch = std::format(
                R"({{"expected_revision":"{}","conflict_policy":"merge","save":true,"ops":[{{"op":"add","name":"DiskRevSneak","mesh":"proc://cube"}}]}})",
                rev_disk_r1.token);
            auto r_diskrev = sess.call_tool("scene.patch", parse_ok(disk_rev_patch));
            STRATUM_EXPECT_TRUE(r_diskrev.has_value());
            STRATUM_EXPECT_FALSE(r_diskrev->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(r_diskrev->find("conflict")->bool_val);
            STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_disk_r1.token);

            auto check_disk = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(check_disk.has_value());
            for (const auto& e : check_disk->entities) {
                STRATUM_EXPECT_NE(e.name, std::string("BogusRevSneak"));
                STRATUM_EXPECT_NE(e.name, std::string("DiskRevSneak"));
            }
        }

        sess.shutdown();

        // 3. 4 concurrent AuthoringSessions starting from the SAME revision applying disjoint
        //    conflict_policy="merge" patches concurrently: ZERO conflicts, ZERO lost entities!
        constexpr uint32_t kConcurrentSessions = 4u;
        std::vector<std::unique_ptr<AuthoringSession>> sessions;
        sessions.reserve(kConcurrentSessions);
        for (uint32_t i = 0u; i < kConcurrentSessions; ++i) {
            auto s = std::make_unique<AuthoringSession>();
            AuthoringSessionConfig sc{};
            sc.project_dir = tmp.path;
            sc.scene_path = scene_path;
            sc.auto_save = false;
            STRATUM_EXPECT_TRUE(s->init(sc).has_value());
            sessions.push_back(std::move(s));
        }

        std::atomic<uint32_t> ready_count{0u};
        std::atomic<bool> go{false};
        std::atomic<uint32_t> ok_count{0u};
        std::vector<std::thread> workers;
        workers.reserve(kConcurrentSessions);
        for (uint32_t i = 0u; i < kConcurrentSessions; ++i) {
            workers.emplace_back([&, i]() {
                ready_count.fetch_add(1u, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                const std::string pjson = std::format(
                    R"({{"save":true,"conflict_policy":"merge","ops":[{{"op":"add","name":"ConcurrentMcp_{}","pos":[{},2,0],"mesh":"proc://cube"}}]}})",
                    i, static_cast<int>(i) * 2);
                auto res = sessions[i]->call_tool("scene.patch", parse_ok(pjson));
                if (res && res->find("ok") && res->find("ok")->bool_val &&
                    res->find("applied") && res->find("applied")->bool_val) {
                    ok_count.fetch_add(1u, std::memory_order_relaxed);
                }
            });
        }
        while (ready_count.load(std::memory_order_acquire) < kConcurrentSessions) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        for (auto& s : sessions) s->shutdown();

        STRATUM_EXPECT_EQ(ok_count.load(), kConcurrentSessions);
        auto final_disk = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(final_disk.has_value());
        STRATUM_EXPECT_TRUE(scene::validate_scene(*final_disk).has_value());
        for (uint32_t i = 0u; i < kConcurrentSessions; ++i) {
            const std::string ename = std::format("ConcurrentMcp_{}", i);
            const bool found = std::any_of(final_disk->entities.begin(), final_disk->entities.end(),
                                           [&](const scene::SceneEntity& e) { return e.name == ename; });
            STRATUM_EXPECT_TRUE(found);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_mcp_replay_playback_resume_drives_and_standalone_parity) {
    TempDir tmp("rank2_mcp_replay");
    const fs::path scene_path = tmp.path / "mcp_replay.stscene";
    const fs::path script_path = tmp.path / "mcp_mover.stscript";
    const fs::path replay_path = tmp.path / "mcp_recorded.streplay";
    const fs::path save_path = tmp.path / "mcp_mid.stsave";

    write_text_file(script_path, R"stscript(
var acc = 0.0
on_update {
    if (pressed("MoveRight")) {
        acc = acc + 1.0
        add_pos(0.05, 0.0, 0.0)
    }
}
)stscript");

    write_text_file(scene_path, R"stscene(
scene "McpReplayParity" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.14] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 1, 0], primary: true }
  entity "Floor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0.0 }
  }
  entity "Crate" {
    pos: [0, 2, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5] }
  }
  entity "Hero" {
    pos: [-2, 1.1, 0]
    mesh: "proc://capsule"
    character_controller: { radius: 0.4, half_height: 0.6 }
  }
  entity "Scripted" {
    pos: [2, 1, 0]
    mesh: "proc://sphere"
    script: { uri: "mcp_mover.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    auto parse_ok = [](std::string_view j) -> JsonValue {
        auto r = scene::parse_json(j);
        STRATUM_EXPECT_TRUE(r.has_value());
        return r ? std::move(*r) : JsonValue::make_object();
    };

    std::string recorded_final_hash_str;
    uint64_t recorded_final_hash_u64 = 0ULL;

    {
        AuthoringSession sess;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.headless = true;
        cfg.auto_save = false;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        // 1. Record 24 ticks via MCP runtime.play + multi-tick runtime.step with drives, impulse, keys, mods, text
        {
            JsonValue play_args = JsonValue::make_object();
            play_args.set("record_replay", replay_path.string());
            auto pres = sess.call_tool("runtime.play", play_args);
            STRATUM_EXPECT_TRUE(pres.has_value());
            if (!pres) {
                std::fprintf(stderr, "mcp runtime.play failed: %s\n", pres.error().message.c_str());
                sess.shutdown();
                return;
            }
        }

        // First 12 ticks: Crate receives continuous force + single-tick impulse on tick 1; Hero moves; MoveRight + W key + mods + text
        auto s1 = sess.call_tool("runtime.step", parse_ok(R"({
            "ticks": 12,
            "inputs": [
                {"action": "MoveRight", "pressed": true},
                {"key": 26, "pressed": true},
                {"key_mods": 3},
                {"text": "mcp"}
            ],
            "drives": [
                {"entity": "Crate", "force": [6.0, 0.0, 0.0], "impulse": [0.0, 3.0, 0.0]},
                {"entity": "Hero", "move_vel": [2.5, 0.0, 0.0]}
            ]
        })"));
        STRATUM_EXPECT_TRUE(s1.has_value());
        if (!s1) { sess.shutdown(); return; }
        STRATUM_EXPECT_EQ(s1->find("fixed_tick")->number_val, 12.0);

        // Save mid-run state at tick 12 directly from the active session
        STRATUM_EXPECT_TRUE(sess.play_session() != nullptr);
        if (sess.play_session()) {
            STRATUM_EXPECT_TRUE(sess.play_session()->save_to_slot(save_path).has_value());
        }

        // Next 12 ticks: release MoveRight & W key, coast Crate & Hero
        auto s2 = sess.call_tool("runtime.step", parse_ok(R"({
            "ticks": 12,
            "inputs": [
                {"action": "MoveRight", "pressed": false},
                {"key": 26, "pressed": false}
            ]
        })"));
        STRATUM_EXPECT_TRUE(s2.has_value());
        if (!s2) { sess.shutdown(); return; }
        STRATUM_EXPECT_EQ(s2->find("fixed_tick")->number_val, 24.0);
        recorded_final_hash_str = s2->find("state_hash")->string_val;
        if (sess.play_session()) {
            recorded_final_hash_u64 = sess.play_session()->compute_simulation_state_hash();
        }

        auto stop1 = sess.call_tool("runtime.play", parse_ok(R"({"stop": true})"));
        STRATUM_EXPECT_TRUE(stop1.has_value());
        STRATUM_EXPECT_TRUE(stop1->find("replay_saved")->bool_val);
        STRATUM_EXPECT_TRUE(fs::exists(replay_path));

        // 2. Full MCP replay playback + verify_replay: true -> bit-exact state_hash match!
        {
            JsonValue pb_args = JsonValue::make_object();
            pb_args.set("playback_replay", replay_path.string());
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", pb_args).has_value());

            auto pstep = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 24})"));
            STRATUM_EXPECT_TRUE(pstep.has_value());
            STRATUM_EXPECT_EQ(pstep->find("state_hash")->string_val, recorded_final_hash_str);

            auto pstop = sess.call_tool("runtime.play", parse_ok(R"({"stop": true, "verify_replay": true})"));
            STRATUM_EXPECT_TRUE(pstop.has_value());
        }

        // 3. MCP mid-replay resume via resume_from_save + playback_replay -> ticks 13..24 bit-exact!
        {
            JsonValue res_args = JsonValue::make_object();
            res_args.set("playback_replay", replay_path.string());
            res_args.set("resume_from_save", save_path.string());
            auto rplay = sess.call_tool("runtime.play", res_args);
            STRATUM_EXPECT_TRUE(rplay.has_value());
            STRATUM_EXPECT_EQ(rplay->find("fixed_tick")->number_val, 12.0);

            auto rstep = sess.call_tool("runtime.step", parse_ok(R"({"ticks": 12})"));
            STRATUM_EXPECT_TRUE(rstep.has_value());
            STRATUM_EXPECT_EQ(rstep->find("state_hash")->string_val, recorded_final_hash_str);

            auto rstop = sess.call_tool("runtime.play", parse_ok(R"({"stop": true, "verify_replay": true})"));
            STRATUM_EXPECT_TRUE(rstop.has_value());
        }

        // 4. Negative: truncated playback with verify_replay: true MUST return ValidationError!
        {
            JsonValue pb_args = JsonValue::make_object();
            pb_args.set("playback_replay", replay_path.string());
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", pb_args).has_value());
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.step", parse_ok(R"({"ticks": 10})")).has_value());
            auto bad_stop = sess.call_tool("runtime.play", parse_ok(R"({"stop": true, "verify_replay": true})"));
            STRATUM_EXPECT_FALSE(bad_stop.has_value());
            if (!bad_stop) {
                STRATUM_EXPECT_EQ(bad_stop.error().code, ErrorCode::ValidationError);
            }
        }

        sess.shutdown();
    }

    // 5. Standalone SimulationSession replaying the MCP-recorded .streplay at 30 / 120 / 240 FPS
    //    MUST match MCP's recorded final SimulationStateHashContext bit-for-bit!
    for (uint32_t fps : {30u, 120u, 240u}) {
        runtime::SimulationSession sim;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_ui = false;
        scfg.enable_scripts = true;
        scfg.auto_step_character_controllers = true;
        scfg.clock.fixed_dt = 1.0 / 60.0;
        scfg.clock.max_substeps = 8u;
        scfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());

        runtime::ReplayPlayer player;
        STRATUM_EXPECT_TRUE(player.load(replay_path).has_value());
        STRATUM_EXPECT_TRUE(sim.start_replay_playback(&player).has_value());

        const float fdt = 1.0f / static_cast<float>(fps);
        const uint32_t max_iters = fps * 2u + 32u;
        uint32_t iters = 0u;
        while (sim.clock().fixed_tick() < 24ULL && iters < max_iters) {
            auto sres = sim.step_frame_simulation(fdt);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (!sres) {
                std::fprintf(stderr, "mcp standalone parity (fps=%u, tick=%llu) failed: %s\n",
                             fps,
                             static_cast<unsigned long long>(sim.clock().fixed_tick()),
                             sres.error().message.c_str());
                break;
            }
            ++iters;
        }
        STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 24ULL);
        STRATUM_EXPECT_TRUE(sim.verify_active_replay_complete().has_value());
        STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), recorded_final_hash_u64);
        sim.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

namespace {

struct McpSpawnedProcess {
#if defined(_WIN32)
    HANDLE process_handle = nullptr;
    HANDLE thread_handle = nullptr;
#else
    pid_t child_pid = -1;
#endif

    McpSpawnedProcess() = default;
    ~McpSpawnedProcess() { cleanup(); }
    McpSpawnedProcess(const McpSpawnedProcess&) = delete;
    McpSpawnedProcess& operator=(const McpSpawnedProcess&) = delete;

    void cleanup() noexcept {
#if defined(_WIN32)
        if (thread_handle) { ::CloseHandle(thread_handle); thread_handle = nullptr; }
        if (process_handle) { ::CloseHandle(process_handle); process_handle = nullptr; }
#else
        child_pid = -1;
#endif
    }

    static bool spawn(const fs::path& exe,
                      const std::vector<std::string>& args,
                      McpSpawnedProcess& out) {
#if defined(_WIN32)
        auto quote_arg = [](const std::wstring& a) -> std::wstring {
            if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) return a;
            std::wstring res = L"\"";
            size_t bs = 0u;
            for (wchar_t ch : a) {
                if (ch == L'\\') {
                    ++bs;
                } else if (ch == L'"') {
                    res.append(bs * 2u + 1u, L'\\');
                    res.push_back(L'"');
                    bs = 0u;
                } else {
                    res.append(bs, L'\\');
                    res.push_back(ch);
                    bs = 0u;
                }
            }
            res.append(bs * 2u, L'\\');
            res.push_back(L'"');
            return res;
        };
        std::wstring cmdline = quote_arg(exe.wstring());
        for (const std::string& a : args) {
            cmdline.push_back(L' ');
            cmdline += quote_arg(fs::path(a).wstring());
        }
        std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back(L'\0');
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!::CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                              CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            return false;
        }
        out.process_handle = pi.hProcess;
        out.thread_handle = pi.hThread;
        return true;
#else
        const std::string exe_str = exe.string();
        std::vector<std::string> argv_buf;
        argv_buf.reserve(args.size() + 1u);
        argv_buf.push_back(exe_str);
        for (const std::string& a : args) argv_buf.push_back(a);
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_buf.size() + 1u);
        for (std::string& s : argv_buf) argv_ptrs.push_back(s.data());
        argv_ptrs.push_back(nullptr);

        const pid_t p = ::fork();
        if (p < 0) return false;
        if (p == 0) {
            ::execv(exe_str.c_str(), argv_ptrs.data());
            ::_exit(127);
        }
        out.child_pid = p;
        return true;
#endif
    }

    int wait_exit() noexcept {
#if defined(_WIN32)
        if (!process_handle) return -1;
        ::WaitForSingleObject(process_handle, INFINITE);
        DWORD code = 1u;
        (void)::GetExitCodeProcess(process_handle, &code);
        cleanup();
        return static_cast<int>(code);
#else
        if (child_pid <= 0) return -1;
        int st = 0;
        while (::waitpid(child_pid, &st, 0) < 0) {
            if (errno != EINTR) {
                child_pid = -1;
                return -1;
            }
        }
        child_pid = -1;
        if (WIFEXITED(st)) return WEXITSTATUS(st);
        if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
        return -1;
#endif
    }
};

bool wait_for_flag_file(const fs::path& flag_path, uint32_t max_ms = 5000u) {
    for (uint32_t i = 0u; i < max_ms; ++i) {
        std::error_code ec;
        if (fs::exists(flag_path, ec) && !ec) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

bool has_entity_named(const scene::SceneDocument& doc, std::string_view name) {
    return std::any_of(doc.entities.begin(), doc.entities.end(),
                       [&](const scene::SceneEntity& e) { return e.name == name; });
}

int run_mcp_worker_mode(int argc, char** argv) {
    if (argc < 4) return 2;
    const std::string_view mode(argv[2]);
    const fs::path scene_path(argv[3]);

    auto parse_ok = [](std::string_view j) -> JsonValue {
        auto r = scene::parse_json(j);
        return r ? std::move(*r) : JsonValue::make_object();
    };

    if (mode == "first_save_session_a" && argc >= 7) {
        const fs::path ready_a(argv[4]);
        const fs::path go_a(argv[5]);
        const fs::path done_a(argv[6]);
        {
            AuthoringSession sess;
            AuthoringSessionConfig cfg{};
            cfg.project_dir = scene_path.parent_path();
            cfg.scene_path = scene_path;
            cfg.allow_missing_scene = true;
            if (!sess.init(cfg).has_value() || !sess.expect_disk_absent()) return 10;

            write_text_file(ready_a, "ready_a\n");
            if (!wait_for_flag_file(go_a)) return 11;

            auto res = sess.call_tool("scene.patch", parse_ok(R"({
                "label": "CreateArch",
                "save": true,
                "ops": [{"op": "add", "name": "Arch", "pos": [1, 2, 0], "mesh": "proc://cube"}]
            })"));
            if (!res || !res->find("ok") || !res->find("ok")->bool_val ||
                !res->find("saved") || !res->find("saved")->bool_val) {
                return 12;
            }
            sess.shutdown();
            write_text_file(done_a, "done_a\n");
        }
        return MemoryTracker::total_live_bytes() == 0ULL ? 0 : 13;
    }

    if (mode == "first_save_session_b" && argc >= 6) {
        const fs::path ready_b(argv[4]);
        const fs::path done_a(argv[5]);
        {
            AuthoringSession sess;
            AuthoringSessionConfig cfg{};
            cfg.project_dir = scene_path.parent_path();
            cfg.scene_path = scene_path;
            cfg.allow_missing_scene = true;
            if (!sess.init(cfg).has_value() || !sess.expect_disk_absent()) return 20;

            write_text_file(ready_b, "ready_b\n");
            if (!wait_for_flag_file(done_a)) return 21;

            // Default fail policy MUST reject with structured creation conflict and leave Arch & undo intact!
            auto fail_res = sess.call_tool("scene.patch", parse_ok(R"({
                "label": "CreateBridgeFail",
                "save": true,
                "ops": [{"op": "add", "name": "Bridge", "pos": [6, 2, 0], "mesh": "proc://sphere"}]
            })"));
            if (!fail_res ||
                !fail_res->find("ok") || fail_res->find("ok")->bool_val ||
                !fail_res->find("conflict") || !fail_res->find("conflict")->bool_val ||
                !fail_res->find("target_exists") || !fail_res->find("target_exists")->bool_val ||
                !fail_res->find("expected_revision") || fail_res->find("expected_revision")->string_val != "<absent>") {
                return 22;
            }
            if (sess.undo_stack().undo_count() != 0u || !sess.scene_doc().entities.empty()) {
                return 23;
            }
            auto disk_after_fail = scene::load_stscene(scene_path);
            if (!disk_after_fail || !has_entity_named(*disk_after_fail, "Arch") ||
                has_entity_named(*disk_after_fail, "Bridge")) {
                return 24;
            }

            // Explicit 3-way merge preserves BOTH Arch AND Bridge!
            auto merge_res = sess.call_tool("scene.patch", parse_ok(R"({
                "label": "CreateBridgeMerge",
                "save": true,
                "conflict_policy": "merge",
                "ops": [{"op": "add", "name": "Bridge", "pos": [6, 2, 0], "mesh": "proc://sphere"}]
            })"));
            if (!merge_res ||
                !merge_res->find("ok") || !merge_res->find("ok")->bool_val ||
                !merge_res->find("merged") || !merge_res->find("merged")->bool_val ||
                !merge_res->find("saved") || !merge_res->find("saved")->bool_val) {
                return 25;
            }
            sess.shutdown();
        }
        return MemoryTracker::total_live_bytes() == 0ULL ? 0 : 26;
    }

    if (mode == "first_save_simultaneous_fail" && argc >= 7) {
        const std::string entity_name(argv[4]);
        const fs::path ready_flag(argv[5]);
        const fs::path go_flag(argv[6]);
        int exit_code = 39;
        {
            AuthoringSession sess;
            AuthoringSessionConfig cfg{};
            cfg.project_dir = scene_path.parent_path();
            cfg.scene_path = scene_path;
            cfg.allow_missing_scene = true;
            if (!sess.init(cfg).has_value() || !sess.expect_disk_absent()) return 30;

            write_text_file(ready_flag, "ready\n");
            if (!wait_for_flag_file(go_flag)) return 31;

            const std::string patch_str = std::format(
                R"({{"save":true,"conflict_policy":"fail","ops":[{{"op":"add","name":"{}","pos":[2,1,0],"mesh":"proc://cube"}}]}})",
                entity_name);
            auto res = sess.call_tool("scene.patch", parse_ok(patch_str));
            if (!res) return 32;
            if (res->find("ok") && res->find("ok")->bool_val &&
                res->find("saved") && res->find("saved")->bool_val) {
                exit_code = 0;
            } else if (res->find("conflict") && res->find("conflict")->bool_val &&
                       res->find("target_exists") && res->find("target_exists")->bool_val &&
                       sess.undo_stack().undo_count() == 0u &&
                       sess.scene_doc().entities.empty()) {
                exit_code = 42;
            } else {
                exit_code = 33;
            }
            sess.shutdown();
        }
        if (MemoryTracker::total_live_bytes() != 0ULL) return 34;
        return exit_code;
    }

    return 2;
}

} // namespace

STRATUM_TEST(rank1_concurrent_first_save_two_sessions_in_process) {
    TempDir tmp("r1_first_save_mcp");

    auto parse_ok = [](std::string_view j) -> JsonValue {
        auto r = scene::parse_json(j);
        STRATUM_EXPECT_TRUE(r.has_value());
        return r ? std::move(*r) : JsonValue::make_object();
    };

    // --- 1. Exact Astra Repro: Session A (Arch) + Session B (Bridge) on initially nonexistent scene ---
    {
        const fs::path scene_path = tmp.path / "new_scene_repro.stscene";
        STRATUM_EXPECT_FALSE(fs::exists(scene_path));

        AuthoringSession sess_a;
        AuthoringSession sess_b;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = scene_path;
        cfg.allow_missing_scene = true;
        cfg.auto_save = false;

        STRATUM_EXPECT_TRUE(sess_a.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sess_b.init(cfg).has_value());
        STRATUM_EXPECT_EQ(sess_a.disk_base_state(), SessionDiskBaseState::Absent);
        STRATUM_EXPECT_EQ(sess_b.disk_base_state(), SessionDiskBaseState::Absent);
        STRATUM_EXPECT_TRUE(sess_a.expect_disk_absent());
        STRATUM_EXPECT_TRUE(sess_b.expect_disk_absent());

        // Session A creates Arch and saves -> succeeds!
        auto res_a = sess_a.call_tool("scene.patch", parse_ok(R"({
            "label": "AddArch",
            "save": true,
            "ops": [{"op": "add", "name": "Arch", "pos": [0, 2, -4], "mesh": "proc://cube"}]
        })"));
        STRATUM_EXPECT_TRUE(res_a.has_value());
        STRATUM_EXPECT_TRUE(res_a->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(res_a->find("saved")->bool_val);
        STRATUM_EXPECT_EQ(sess_a.disk_base_state(), SessionDiskBaseState::KnownRevision);
        const std::string rev_a = res_a->find("revision")->string_val;
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_a);

        // Session B's scene.query reports disk_diverged=true with rev_a on disk
        auto q_b = sess_b.call_tool("scene.query", JsonValue::make_object());
        STRATUM_EXPECT_TRUE(q_b.has_value());
        STRATUM_EXPECT_TRUE(q_b->find("disk_diverged")->bool_val);
        STRATUM_EXPECT_EQ(q_b->find("disk_revision")->string_val, rev_a);

        // Session B creates Bridge and saves (default conflict_policy="fail") -> MUST REJECT with conflict!
        const JsonValue bridge_patch_fail = parse_ok(R"({
            "label": "AddBridge",
            "save": true,
            "ops": [{"op": "add", "name": "Bridge", "pos": [6, 1, 0], "mesh": "proc://sphere"}]
        })");
        auto res_b_fail = sess_b.call_tool("scene.patch", bridge_patch_fail);
        STRATUM_EXPECT_TRUE(res_b_fail.has_value());
        STRATUM_EXPECT_FALSE(res_b_fail->find("ok")->bool_val);
        STRATUM_EXPECT_FALSE(res_b_fail->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(res_b_fail->find("conflict")->bool_val);
        STRATUM_EXPECT_EQ(res_b_fail->find("code")->string_val, std::string("conflict"));
        STRATUM_EXPECT_TRUE(res_b_fail->find("target_exists") && res_b_fail->find("target_exists")->bool_val);
        STRATUM_EXPECT_EQ(res_b_fail->find("expected_revision")->string_val, std::string("<absent>"));
        STRATUM_EXPECT_EQ(res_b_fail->find("disk_revision")->string_val, rev_a);

        // Verify Arch is preserved intact on disk AND Session B state + undo history untouched!
        auto disk_check = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(disk_check.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_check, "Arch"));
        STRATUM_EXPECT_FALSE(has_entity_named(*disk_check, "Bridge"));
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, rev_a);
        STRATUM_EXPECT_EQ(sess_b.scene_doc().entities.size(), 0u);
        STRATUM_EXPECT_EQ(sess_b.undo_stack().undo_count(), 0u);
        STRATUM_EXPECT_EQ(sess_b.undo_stack().redo_count(), 0u);
        STRATUM_EXPECT_EQ(sess_b.disk_base_state(), SessionDiskBaseState::Absent);

        // Also verify McpServer reports isError=true for creation conflict
        {
            McpServer server(sess_b);
            JsonValue rpc = JsonValue::make_object();
            rpc.set("jsonrpc", "2.0");
            rpc.set("id", static_cast<int64_t>(901));
            rpc.set("method", "tools/call");
            JsonValue params = JsonValue::make_object();
            params.set("name", "scene.patch");
            params.set("arguments", bridge_patch_fail);
            rpc.set("params", std::move(params));
            auto resp = server.handle_message(rpc);
            STRATUM_EXPECT_TRUE(resp.has_value());
            const auto* r = resp->find("result");
            STRATUM_EXPECT_TRUE(r && r->find("isError") && r->find("isError")->bool_val);
            const auto* sc = r ? r->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(sc && sc->find("target_exists") && sc->find("target_exists")->bool_val);
        }

        // Session B resolves via explicit 3-way merge -> preserves BOTH Arch AND Bridge!
        auto res_b_merge = sess_b.call_tool("scene.patch", parse_ok(R"({
            "label": "AddBridgeMerged",
            "save": true,
            "conflict_policy": "merge",
            "ops": [{"op": "add", "name": "Bridge", "pos": [6, 1, 0], "mesh": "proc://sphere"}]
        })"));
        STRATUM_EXPECT_TRUE(res_b_merge.has_value());
        STRATUM_EXPECT_TRUE(res_b_merge->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(res_b_merge->find("applied")->bool_val);
        STRATUM_EXPECT_TRUE(res_b_merge->find("saved")->bool_val);
        STRATUM_EXPECT_TRUE(res_b_merge->find("merged")->bool_val);
        STRATUM_EXPECT_EQ(sess_b.disk_base_state(), SessionDiskBaseState::KnownRevision);

        auto disk_merged = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(disk_merged.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_merged, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_merged, "Bridge"));
        STRATUM_EXPECT_TRUE(has_entity_named(sess_b.scene_doc(), "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(sess_b.scene_doc(), "Bridge"));

        sess_a.shutdown();
        sess_b.shutdown();
    }

    // --- 2. Overlapping creation conflict under merge (same entity name, different pos) rejects cleanly ---
    {
        const fs::path overlap_path = tmp.path / "new_scene_overlap.stscene";
        AuthoringSession s1, s2;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = overlap_path;
        cfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(s1.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(s2.init(cfg).has_value());

        auto r1 = s1.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "ops": [{"op": "add", "name": "Arch", "pos": [1, 0, 0], "mesh": "proc://cube"}]
        })"));
        STRATUM_EXPECT_TRUE(r1.has_value() && r1->find("ok")->bool_val);

        auto r2 = s2.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "conflict_policy": "merge",
            "ops": [{"op": "add", "name": "Arch", "pos": [9, 0, 0], "mesh": "proc://cube"}]
        })"));
        STRATUM_EXPECT_TRUE(r2.has_value());
        STRATUM_EXPECT_FALSE(r2->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(r2->find("conflict")->bool_val);
        STRATUM_EXPECT_TRUE(r2->find("target_exists") && r2->find("target_exists")->bool_val);
        STRATUM_EXPECT_TRUE(r2->find("conflicts") && !r2->find("conflicts")->array_val.empty());
        STRATUM_EXPECT_EQ(s2.undo_stack().undo_count(), 0u);

        auto disk_overlap = scene::load_stscene(overlap_path);
        STRATUM_EXPECT_TRUE(disk_overlap.has_value());
        STRATUM_EXPECT_EQ(disk_overlap->entities.size(), 1u);
        STRATUM_EXPECT_NEAR(disk_overlap->entities[0].pos.x, 1.0f, 1e-4f);
        s1.shutdown();
        s2.shutdown();
    }

    // --- 3. Split in-memory edits + save_scene() + undo/redo/rollback save conflicts + merge_with_disk_and_save() ---
    {
        const fs::path split_path = tmp.path / "new_scene_split.stscene";
        AuthoringSession sa, sb;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = split_path;
        cfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(sa.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sb.init(cfg).has_value());

        // Session B builds local unsaved history with BOTH undo (1) and redo (1) + checkpoint!
        STRATUM_EXPECT_TRUE(sb.call_tool("scene.patch", parse_ok(R"({
            "label": "LocalBridge",
            "save": false,
            "ops": [{"op": "add", "name": "Bridge", "pos": [4, 1, 0], "mesh": "proc://sphere"}]
        })")).has_value());
        STRATUM_EXPECT_TRUE(sb.call_tool("scene.rollback", parse_ok(R"({"action":"create","checkpoint":"cp_bridge"})")).has_value());
        STRATUM_EXPECT_TRUE(sb.call_tool("scene.patch", parse_ok(R"({
            "label": "LocalLantern",
            "save": false,
            "ops": [{"op": "add", "name": "Lantern", "pos": [-2, 3, 0], "mesh": "proc://cube"}]
        })")).has_value());
        STRATUM_EXPECT_TRUE(sb.call_tool("editor.undo", parse_ok(R"({"direction":"undo","steps":1,"save":false})")).has_value());
        STRATUM_EXPECT_EQ(sb.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_EQ(sb.undo_stack().redo_count(), 1u);

        // Session A adds Arch in memory and calls default save_scene() (force=false -> MustBeAbsent!) -> succeeds
        STRATUM_EXPECT_TRUE(sa.call_tool("scene.patch", parse_ok(R"({
            "save": false,
            "ops": [{"op": "add", "name": "Arch", "pos": [0, 2, 0], "mesh": "proc://cube"}]
        })")).has_value());
        STRATUM_EXPECT_TRUE(sa.save_scene().has_value());

        // Session B save_scene(), editor.undo(save:true), editor.redo(save:true), scene.rollback(save:true)
        // MUST ALL reject with ErrorCode::Conflict and leave Arch on disk + Bridge & undo/redo intact!
        Status sb_save = sb.save_scene();
        STRATUM_EXPECT_FALSE(sb_save.has_value());
        STRATUM_EXPECT_EQ(sb_save.error().code, ErrorCode::Conflict);

        auto sb_undo_save = sb.call_tool("editor.undo", parse_ok(R"({"direction":"undo","steps":1,"save":true})"));
        STRATUM_EXPECT_FALSE(sb_undo_save.has_value());
        STRATUM_EXPECT_EQ(sb_undo_save.error().code, ErrorCode::Conflict);

        auto sb_redo_save = sb.call_tool("editor.undo", parse_ok(R"({"direction":"redo","steps":1,"save":true})"));
        STRATUM_EXPECT_FALSE(sb_redo_save.has_value());
        STRATUM_EXPECT_EQ(sb_redo_save.error().code, ErrorCode::Conflict);

        auto sb_rb_save = sb.call_tool("scene.rollback", parse_ok(R"({"action":"restore","checkpoint":"cp_bridge","save":true})"));
        STRATUM_EXPECT_FALSE(sb_rb_save.has_value());
        STRATUM_EXPECT_EQ(sb_rb_save.error().code, ErrorCode::Conflict);

        STRATUM_EXPECT_EQ(sb.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_EQ(sb.undo_stack().redo_count(), 1u);
        STRATUM_EXPECT_TRUE(has_entity_named(sb.scene_doc(), "Bridge"));
        auto disk_split = scene::load_stscene(split_path);
        STRATUM_EXPECT_TRUE(disk_split.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_split, "Arch"));
        STRATUM_EXPECT_FALSE(has_entity_named(*disk_split, "Bridge"));

        // Explicit atomic merge_with_disk_and_save() merges Bridge + Arch cleanly and clears stale pre-merge undo/redo!
        auto merged_res = sb.merge_with_disk_and_save();
        STRATUM_EXPECT_TRUE(merged_res.has_value());
        STRATUM_EXPECT_FALSE(merged_res->has_conflicts());
        STRATUM_EXPECT_EQ(sb.undo_stack().undo_count(), 0u);
        STRATUM_EXPECT_EQ(sb.undo_stack().redo_count(), 0u);
        auto disk_after_merge = scene::load_stscene(split_path);
        STRATUM_EXPECT_TRUE(disk_after_merge.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_after_merge, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_after_merge, "Bridge"));

        // Subsequent editor.undo / redo MUST NOT resurrect pre-merge snapshots or erase Arch!
        auto post_merge_undo = sb.call_tool("editor.undo", parse_ok(R"({"direction":"undo","steps":1,"save":true})"));
        STRATUM_EXPECT_TRUE(post_merge_undo.has_value());
        STRATUM_EXPECT_EQ(post_merge_undo->find("executed_steps")->number_val, 0.0);
        auto post_merge_redo = sb.call_tool("editor.undo", parse_ok(R"({"direction":"redo","steps":1,"save":true})"));
        STRATUM_EXPECT_TRUE(post_merge_redo.has_value());
        STRATUM_EXPECT_EQ(post_merge_redo->find("executed_steps")->number_val, 0.0);
        auto disk_still_both = scene::load_stscene(split_path);
        STRATUM_EXPECT_TRUE(disk_still_both.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_still_both, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_still_both, "Bridge"));

        sa.shutdown();
        sb.shutdown();
    }

    // --- 3B. Unbound & cross-path merge_with_disk_and_save preserve ALL local + remote entities ---
    {
        const fs::path shared_path = tmp.path / "unbound_merge_shared.stscene";
        scene::SceneDocument arch_doc{};
        arch_doc.name = "SharedScene";
        arch_doc.schema_version = scene::kCurrentSceneSchemaVersion;
        scene::SceneEntity arch{};
        arch.name = "Arch";
        arch.mesh = "proc://cube";
        arch_doc.entities.push_back(arch);
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            shared_path, arch_doc, scene::SceneWriteCondition::must_be_absent()).has_value());

        // (i) Unbound session with load_scene_document(Bridge) -> merge_with_disk_and_save(shared_path) preserves Arch + Bridge!
        AuthoringSession unbound;
        STRATUM_EXPECT_TRUE(unbound.init(AuthoringSessionConfig{}).has_value());
        scene::SceneDocument bridge_doc{};
        bridge_doc.name = "SharedScene";
        bridge_doc.schema_version = scene::kCurrentSceneSchemaVersion;
        scene::SceneEntity bridge{};
        bridge.name = "Bridge";
        bridge.mesh = "proc://sphere";
        bridge_doc.entities.push_back(bridge);
        STRATUM_EXPECT_TRUE(unbound.load_scene_document(bridge_doc, tmp.path).has_value());
        STRATUM_EXPECT_EQ(unbound.disk_base_state(), SessionDiskBaseState::Unbound);

        Status unbound_save_conflict = unbound.save_scene(shared_path);
        STRATUM_EXPECT_FALSE(unbound_save_conflict.has_value());
        STRATUM_EXPECT_EQ(unbound_save_conflict.error().code, ErrorCode::Conflict);

        auto unbound_merged = unbound.merge_with_disk_and_save(shared_path);
        STRATUM_EXPECT_TRUE(unbound_merged.has_value());
        STRATUM_EXPECT_FALSE(unbound_merged->has_conflicts());
        auto disk_unbound_merged = scene::load_stscene(shared_path);
        STRATUM_EXPECT_TRUE(disk_unbound_merged.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_unbound_merged, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_unbound_merged, "Bridge"));
        unbound.shutdown();

        // (ii) Bound session on a.stscene (Foo) + local Bridge -> merge_with_disk_and_save(b.stscene [Arch]) preserves Foo + Bridge + Arch!
        const fs::path path_a = tmp.path / "cross_merge_a.stscene";
        const fs::path path_b = tmp.path / "cross_merge_b.stscene";
        scene::SceneDocument doc_a{};
        doc_a.name = "SharedScene";
        doc_a.schema_version = scene::kCurrentSceneSchemaVersion;
        scene::SceneEntity foo{};
        foo.name = "Foo";
        foo.mesh = "proc://cube";
        doc_a.entities.push_back(foo);
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            path_a, doc_a, scene::SceneWriteCondition::must_be_absent()).has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            path_b, arch_doc, scene::SceneWriteCondition::must_be_absent()).has_value());

        AuthoringSession cross_sess;
        AuthoringSessionConfig cross_cfg{};
        cross_cfg.project_dir = tmp.path;
        cross_cfg.scene_path = path_a;
        STRATUM_EXPECT_TRUE(cross_sess.init(cross_cfg).has_value());
        STRATUM_EXPECT_TRUE(cross_sess.call_tool("scene.patch", parse_ok(R"({
            "save": false,
            "ops": [{"op": "add", "name": "Bridge", "mesh": "proc://sphere"}]
        })")).has_value());
        auto cross_merged = cross_sess.merge_with_disk_and_save(path_b);
        STRATUM_EXPECT_TRUE(cross_merged.has_value());
        STRATUM_EXPECT_FALSE(cross_merged->has_conflicts());
        auto disk_cross_merged = scene::load_stscene(path_b);
        STRATUM_EXPECT_TRUE(disk_cross_merged.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_cross_merged, "Foo"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_cross_merged, "Bridge"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_cross_merged, "Arch"));
        cross_sess.shutdown();

        // (ii-b) Divergent scene names across unrelated target files emit explicit <scene>.name conflict without losing entities
        const fs::path path_div = tmp.path / "cross_merge_divergent_name.stscene";
        scene::SceneDocument doc_div = doc_a;
        doc_div.name = "DifferentSceneName";
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            path_div, doc_div, scene::SceneWriteCondition::must_be_absent()).has_value());
        AuthoringSession div_sess;
        AuthoringSessionConfig div_cfg{};
        div_cfg.project_dir = tmp.path;
        div_cfg.scene_path = path_div;
        STRATUM_EXPECT_TRUE(div_sess.init(div_cfg).has_value());
        auto div_merged = div_sess.merge_with_disk_and_save(path_b);
        STRATUM_EXPECT_TRUE(div_merged.has_value());
        STRATUM_EXPECT_TRUE(div_merged->has_conflicts());
        STRATUM_EXPECT_TRUE(has_entity_named(div_merged->merged_doc, "Foo"));
        STRATUM_EXPECT_TRUE(has_entity_named(div_merged->merged_doc, "Arch"));
        div_sess.shutdown();

        // (iii) ENOTDIR path with allow_missing_scene=true MUST fail with IoError (never misclassified as Absent!)
        const fs::path regular_file = tmp.path / "not_a_dir.txt";
        write_text_file(regular_file, "file\n");
        AuthoringSession bad_dir_sess;
        AuthoringSessionConfig bad_dir_cfg{};
        bad_dir_cfg.scene_path = regular_file / "child.stscene";
        bad_dir_cfg.allow_missing_scene = true;
        Status bad_init = bad_dir_sess.init(bad_dir_cfg);
        STRATUM_EXPECT_FALSE(bad_init.has_value());
        STRATUM_EXPECT_EQ(bad_init.error().code, ErrorCode::IoError);

        // (iv) import_gltf_scene refuses to overwrite an existing unparseable target scene (Conflict, never ForceReplace)
        const fs::path glb_src = tmp.path / "beacon.glb";
        write_minimal_glb(glb_src);
        const fs::path corrupt_scene_out = tmp.path / "corrupt_import_target.stscene";
        const std::string corrupt_bytes = "scene \"Broken\" { entity ";
        write_text_file(corrupt_scene_out, corrupt_bytes);
        scene::GltfImportOptions imp_opts{};
        imp_opts.target = scene::GltfImportTarget::Scene;
        imp_opts.out_dir = tmp.path;
        imp_opts.target_document_path = corrupt_scene_out;
        auto imp_res = scene::import_gltf_scene(glb_src, imp_opts);
        STRATUM_EXPECT_FALSE(imp_res.has_value());
        STRATUM_EXPECT_EQ(imp_res.error().code, ErrorCode::Conflict);
        {
            std::ifstream ifs(corrupt_scene_out, std::ios::binary);
            const std::string still_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            STRATUM_EXPECT_EQ(still_bytes, corrupt_bytes);
        }
    }

    // --- 4. ForceReplace explicitly overwrites; reload-and-merge flow preserves both; external deletion rejects ---
    {
        const fs::path force_path = tmp.path / "new_scene_force.stscene";
        AuthoringSession s1, s2, s3;
        AuthoringSessionConfig cfg{};
        cfg.project_dir = tmp.path;
        cfg.scene_path = force_path;
        cfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(s1.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(s2.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(s3.init(cfg).has_value());

        STRATUM_EXPECT_TRUE(s1.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "ops": [{"op": "add", "name": "Arch", "mesh": "proc://cube"}]
        })")).has_value());

        // Reload-and-merge via scene.rollback(action="disk") + scene.patch(save=true)
        STRATUM_EXPECT_TRUE(s3.call_tool("scene.rollback", parse_ok(R"({"action":"disk"})")).has_value());
        STRATUM_EXPECT_EQ(s3.disk_base_state(), SessionDiskBaseState::KnownRevision);
        auto r3 = s3.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "ops": [{"op": "add", "name": "Gatehouse", "mesh": "proc://cylinder"}]
        })"));
        STRATUM_EXPECT_TRUE(r3.has_value() && r3->find("ok")->bool_val && r3->find("saved")->bool_val);
        auto disk_reloaded = scene::load_stscene(force_path);
        STRATUM_EXPECT_TRUE(disk_reloaded.has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_reloaded, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_reloaded, "Gatehouse"));

        // Explicit ForceReplace via conflict_policy="force" replaces disk with Bridge only
        auto r2_force = s2.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "conflict_policy": "force",
            "ops": [{"op": "add", "name": "Bridge", "mesh": "proc://sphere"}]
        })"));
        STRATUM_EXPECT_TRUE(r2_force.has_value() && r2_force->find("ok")->bool_val && r2_force->find("forced")->bool_val);
        auto disk_forced = scene::load_stscene(force_path);
        STRATUM_EXPECT_TRUE(disk_forced.has_value());
        STRATUM_EXPECT_FALSE(has_entity_named(*disk_forced, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*disk_forced, "Bridge"));

        // External deletion of a KnownRevision file rejects non-force save (does NOT silently recreate!)
        std::error_code rm_ec;
        fs::remove(force_path, rm_ec);
        STRATUM_EXPECT_FALSE(fs::exists(force_path));
        auto del_conflict = s2.call_tool("scene.patch", parse_ok(R"({
            "save": true,
            "conflict_policy": "fail",
            "ops": [{"op": "add", "name": "GhostAfterDelete", "mesh": "proc://cube"}]
        })"));
        STRATUM_EXPECT_TRUE(del_conflict.has_value());
        STRATUM_EXPECT_FALSE(del_conflict->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(del_conflict->find("conflict")->bool_val);
        STRATUM_EXPECT_EQ(del_conflict->find("current_revision")->string_val, std::string("<missing>"));
        STRATUM_EXPECT_FALSE(fs::exists(force_path));

        s1.shutdown();
        s2.shutdown();
        s3.shutdown();
    }

    // --- 5. Real-Engine Demo Scene Variant (Aether Citadel courtyard variant + SimulationSession ticks!) ---
#ifdef STRATUM_TEST_SOURCE_DIR
    {
        const fs::path citadel_src = fs::path(STRATUM_TEST_SOURCE_DIR) /
            "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
        if (fs::exists(citadel_src)) {
            auto citadel_doc = scene::load_stscene(citadel_src);
            STRATUM_EXPECT_TRUE(citadel_doc.has_value());
            if (citadel_doc) {
                const fs::path variant_path = tmp.path / "aether_citadel_courtyard_variant.stscene";
                AuthoringSession sa, sb;
                AuthoringSessionConfig cfg{};
                cfg.project_dir = tmp.path;
                cfg.scene_path = variant_path;
                cfg.allow_missing_scene = true;
                STRATUM_EXPECT_TRUE(sa.init(cfg).has_value());
                STRATUM_EXPECT_TRUE(sb.init(cfg).has_value());

                // Session A creates AetherCitadelArch + ground floor & camera and saves
                auto ra = sa.call_tool("scene.patch", parse_ok(R"({
                    "label": "CitadelVariantArch",
                    "save": true,
                    "ops": [
                        {"op": "add_camera", "name": "CitadelCam", "pos": [0, 6, 14], "look_at": [0, 1, 0], "primary": true},
                        {"op": "add_light", "name": "CitadelSun", "type": "directional", "dir": [-0.4, -1.0, -0.3], "intensity": 3.0},
                        {"op": "add", "name": "CitadelFloor", "pos": [0, -0.5, 0], "scale": [24, 1, 24], "mesh": "proc://cube",
                         "physics": {"body": "static", "shape": "box", "half_extents": [12, 0.5, 12]}},
                        {"op": "add", "name": "CitadelArch", "pos": [-3, 2, -6], "scale": [2, 4, 1], "mesh": "proc://cube",
                         "physics": {"body": "static", "shape": "box", "half_extents": [1, 2, 0.5]}}
                    ]
                })"));
                STRATUM_EXPECT_TRUE(ra.has_value() && ra->find("ok")->bool_val && ra->find("saved")->bool_val);

                // Session B tries first-save with CitadelBridge -> clean conflict -> resolves via 3-way merge!
                auto rb_fail = sb.call_tool("scene.patch", parse_ok(R"({
                    "label": "CitadelVariantBridgeFail",
                    "save": true,
                    "ops": [
                        {"op": "add", "name": "CitadelBridge", "pos": [4, 3, -2], "mesh": "proc://cube",
                         "physics": {"body": "dynamic", "mass": 2.0, "shape": "box", "half_extents": [0.5, 0.5, 0.5]}}
                    ]
                })"));
                STRATUM_EXPECT_TRUE(rb_fail.has_value() && !rb_fail->find("ok")->bool_val && rb_fail->find("conflict")->bool_val);

                auto rb_merge = sb.call_tool("scene.patch", parse_ok(R"({
                    "label": "CitadelVariantBridgeMerge",
                    "save": true,
                    "conflict_policy": "merge",
                    "ops": [
                        {"op": "add", "name": "CitadelBridge", "pos": [4, 3, -2], "mesh": "proc://cube",
                         "physics": {"body": "dynamic", "mass": 2.0, "shape": "box", "half_extents": [0.5, 0.5, 0.5]}}
                    ]
                })"));
                STRATUM_EXPECT_TRUE(rb_merge.has_value() && rb_merge->find("ok")->bool_val && rb_merge->find("merged")->bool_val);

                sa.shutdown();
                sb.shutdown();

                // Load the authored variant scene in real SimulationSession and simulate 30 fixed ticks!
                runtime::SimulationSession sim;
                runtime::SimulationSessionConfig scfg{};
                scfg.scene_path = variant_path;
                scfg.enable_audio = false;
                scfg.enable_ui = false;
                scfg.enable_scripts = false;
                STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
                STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CitadelArch"));
                STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CitadelBridge"));
                const ecs::Entity bridge_ent = sim.entity_map().entities.at("CitadelBridge");
                const float start_y = sim.world().get<ecs::TransformComponent>(bridge_ent)->position.y;
                for (uint32_t t = 0u; t < 30u; ++t) {
                    STRATUM_EXPECT_TRUE(sim.step_frame_simulation(1.0f / 60.0f).has_value());
                }
                const float end_y = sim.world().get<ecs::TransformComponent>(bridge_ent)->position.y;
                STRATUM_EXPECT_TRUE(end_y < start_y); // Dynamic CitadelBridge fell under gravity onto CitadelFloor!
                sim.shutdown();
            }
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank1_concurrent_first_save_multiprocess_sessions) {
    TempDir tmp("r1_mp_mcp_first_save");
    const fs::path self_exe = core::os_executable_path();
    STRATUM_EXPECT_FALSE(self_exe.empty());
    if (self_exe.empty()) {
        return;
    }

    // --- Part A: Deterministic two-OS-process repro (both open absent -> A saves Arch -> B conflicts -> B merges Arch+Bridge) ---
    {
        const fs::path scene_path = tmp.path / "mp_two_sessions.stscene";
        const fs::path ready_a = tmp.path / "ready_a.flag";
        const fs::path ready_b = tmp.path / "ready_b.flag";
        const fs::path go_a = tmp.path / "go_a.flag";
        const fs::path done_a = tmp.path / "done_a.flag";

        McpSpawnedProcess proc_a;
        McpSpawnedProcess proc_b;
        STRATUM_EXPECT_TRUE(McpSpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_session_a", scene_path.string(), ready_a.string(), go_a.string(), done_a.string()},
            proc_a));
        STRATUM_EXPECT_TRUE(McpSpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_session_b", scene_path.string(), ready_b.string(), done_a.string()},
            proc_b));

        // Ensure BOTH OS processes opened the initially nonexistent scene BEFORE either saves!
        STRATUM_EXPECT_TRUE(wait_for_flag_file(ready_a));
        STRATUM_EXPECT_TRUE(wait_for_flag_file(ready_b));
        STRATUM_EXPECT_FALSE(fs::exists(scene_path));
        write_text_file(go_a, "go\n");

        STRATUM_EXPECT_EQ(proc_a.wait_exit(), 0);
        STRATUM_EXPECT_EQ(proc_b.wait_exit(), 0);

        auto final_doc = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(final_doc.has_value());
        STRATUM_EXPECT_TRUE(scene::validate_scene(*final_doc).has_value());
        STRATUM_EXPECT_TRUE(has_entity_named(*final_doc, "Arch"));
        STRATUM_EXPECT_TRUE(has_entity_named(*final_doc, "Bridge"));
    }

    // --- Part B: Simultaneous uncoordinated race across 2 OS processes under conflict_policy="fail" ---
    {
        const fs::path race_path = tmp.path / "mp_race_fail.stscene";
        const fs::path ready_a = tmp.path / "race_ready_a.flag";
        const fs::path ready_b = tmp.path / "race_ready_b.flag";
        const fs::path go_flag = tmp.path / "race_go.flag";

        McpSpawnedProcess proc_a;
        McpSpawnedProcess proc_b;
        STRATUM_EXPECT_TRUE(McpSpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_simultaneous_fail", race_path.string(), "Arch", ready_a.string(), go_flag.string()},
            proc_a));
        STRATUM_EXPECT_TRUE(McpSpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_simultaneous_fail", race_path.string(), "Bridge", ready_b.string(), go_flag.string()},
            proc_b));

        STRATUM_EXPECT_TRUE(wait_for_flag_file(ready_a));
        STRATUM_EXPECT_TRUE(wait_for_flag_file(ready_b));
        write_text_file(go_flag, "go\n");

        const int rc_a = proc_a.wait_exit();
        const int rc_b = proc_b.wait_exit();
        STRATUM_EXPECT_EQ((rc_a == 0 ? 1 : 0) + (rc_b == 0 ? 1 : 0), 1);
        STRATUM_EXPECT_EQ((rc_a == 42 ? 1 : 0) + (rc_b == 42 ? 1 : 0), 1);

        auto winner_doc = scene::load_stscene(race_path);
        STRATUM_EXPECT_TRUE(winner_doc.has_value());
        STRATUM_EXPECT_TRUE(scene::validate_scene(*winner_doc).has_value());
        const bool has_arch = has_entity_named(*winner_doc, "Arch");
        const bool has_bridge = has_entity_named(*winner_doc, "Bridge");
        STRATUM_EXPECT_EQ((has_arch ? 1 : 0) + (has_bridge ? 1 : 0), 1);
    }

    for (const auto& entry : fs::directory_iterator(tmp.path)) {
        const std::string fn = entry.path().filename().string();
        STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
        STRATUM_EXPECT_TRUE(fn.find(".tmp") == std::string::npos);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_runtime_target_tick_and_max_ticks_budget) {
    TempDir tmp("mcp_tick_budget");
    const fs::path scene_path = tmp.path / "budget_scene.stscene";
    write_text_file(scene_path, R"stscene(
scene "McpBudgetScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.1, 0.1] }
  entity "Floor" {
    pos: [0, 0, 0]
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0.0 }
  }
  entity "Box" {
    pos: [0, 5, 0]
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5] }
  }
}
)stscene");

    {
        AuthoringSession sess;
        STRATUM_EXPECT_TRUE(sess.load_scene(scene_path).has_value());

        // 1. Start Play mode with hard target_tick = 7; stepping dt=1.0s (60 ticks worth) MUST stop at strictly 7!
        {
            JsonValue play_args = JsonValue::make_object();
            play_args.set("target_tick", uint64_t{7});
            auto pres = sess.call_tool("runtime.play", play_args);
            STRATUM_EXPECT_TRUE(pres.has_value());

            JsonValue step_args = JsonValue::make_object();
            step_args.set("dt", 1.0);
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("fixed_tick")->number_val), 7ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("ticks_executed")->number_val), 7ULL);
            }
        }

        // 2. Clear target_tick (null) and step dt=0.5s with per-call max_ticks=3 -> MUST execute strictly 3 ticks (7 -> 10)!
        {
            JsonValue step_args = JsonValue::make_object();
            step_args.set("target_tick", JsonValue::make_null());
            step_args.set("dt", 0.5);
            step_args.set("max_ticks", uint64_t{3});
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("fixed_tick")->number_val), 10ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("ticks_executed")->number_val), 3ULL);
            }
        }

        // 3. Set target_tick=13 and request ticks=10 -> MUST stop strictly at 13 (3 ticks executed)!
        {
            JsonValue step_args = JsonValue::make_object();
            step_args.set("target_tick", uint64_t{13});
            step_args.set("ticks", uint64_t{10});
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("fixed_tick")->number_val), 13ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("ticks_executed")->number_val), 3ULL);
            }
        }

        // 4. Finding 2 regressions:
        //    (a) Default `ticks` (omitted) MUST still respect `max_ticks: 0` (execute 0 ticks, NOT 1)!
        {
            JsonValue step_args = JsonValue::make_object();
            step_args.set("target_tick", JsonValue::make_null());
            step_args.set("max_ticks", uint64_t{0});
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("fixed_tick")->number_val), 13ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("ticks_executed")->number_val), 0ULL);
            }
        }
        //    (b) `dt > 0` with `max_ticks: 0` (0 slice iterations) MUST execute 0 ticks cleanly!
        {
            JsonValue step_args = JsonValue::make_object();
            step_args.set("dt", 0.5);
            step_args.set("max_ticks", uint64_t{0});
            auto sres = sess.call_tool("runtime.step", step_args);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (sres) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("fixed_tick")->number_val), 13ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sres->find("ticks_executed")->number_val), 0ULL);
            }
        }
        //    (c) Early stop on `dt` + `max_ticks` with discrete Jump press & LookX MUST NOT
        //        double-latch Jump/LookX into the next `runtime.step`!
        {
            const fs::path edge_script = tmp.path / "edge_count.stscript";
            write_text_file(edge_script, R"stscript(
var jump_count = 0.0
on_action("Jump") {
  jump_count = jump_count + 1.0
  add_pos(0.0, 1.0, 0.0)
}
)stscript");
            const fs::path edge_scene = tmp.path / "edge_scene.stscene";
            write_text_file(edge_scene, R"stscene(
scene "McpEdgeScene" {
  version: 2
  entity "EdgeActor" {
    pos: [0, 0, 0]
    script: { uri: "edge_count.stscript", kind: "vm", enabled: true }
  }
}
)stscene");
            JsonValue stop_args = JsonValue::make_object();
            stop_args.set("stop", true);
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", stop_args).has_value());

            STRATUM_EXPECT_TRUE(sess.load_scene(edge_scene).has_value());
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", JsonValue::make_object()).has_value());

            JsonValue inputs = JsonValue::make_array();
            {
                JsonValue j = JsonValue::make_object();
                j.set("action", "Jump");
                j.set("pressed", true);
                inputs.push_back(std::move(j));
            }
            {
                JsonValue lx = JsonValue::make_object();
                lx.set("axis", "LookX");
                lx.set("value", 3.5);
                inputs.push_back(std::move(lx));
            }
            JsonValue s1 = JsonValue::make_object();
            s1.set("dt", 0.5);
            s1.set("max_ticks", uint64_t{2});
            s1.set("inputs", std::move(inputs));
            auto r1 = sess.call_tool("runtime.step", s1);
            STRATUM_EXPECT_TRUE(r1.has_value());
            if (r1) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(r1->find("ticks_executed")->number_val), 2ULL);
            }

            // Next step with NO new Jump press MUST NOT fire a phantom second Jump!
            JsonValue s2 = JsonValue::make_object();
            s2.set("ticks", uint64_t{2});
            auto r2 = sess.call_tool("runtime.step", s2);
            STRATUM_EXPECT_TRUE(r2.has_value());
            if (r2) {
                const auto* ents = r2->find("entities");
                STRATUM_EXPECT_TRUE(ents && ents->is_array() && ents->array_val.size() == 1u);
                if (ents && ents->is_array() && !ents->array_val.empty()) {
                    const auto* pos = ents->array_val[0].find("pos");
                    STRATUM_EXPECT_TRUE(pos && pos->is_array() && pos->array_val.size() == 3u);
                    if (pos && pos->is_array() && pos->array_val.size() == 3u) {
                        STRATUM_EXPECT_NEAR(pos->array_val[1].number_val, 1.0, 1e-4);
                    }
                }
            }
        }

        {
            JsonValue stop_args = JsonValue::make_object();
            stop_args.set("stop", true);
            STRATUM_EXPECT_TRUE(sess.call_tool("runtime.play", stop_args).has_value());
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--worker") == 0) {
        return run_mcp_worker_mode(argc, argv);
    }
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
