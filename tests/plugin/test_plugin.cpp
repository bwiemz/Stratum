#include "stratum/ai/behavior_tree.hpp"
#include "stratum/ai/blackboard.hpp"
#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/reflection.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/mcp_server.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace stratum;
namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        static std::atomic<uint64_t> counter{0ULL};
        path = core::os_temp_dir() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" +
                std::to_string(counter.fetch_add(1ULL)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string active_sanitizer_mode() {
#if defined(STRATUM_SANITIZER_MODE)
    std::string mode = to_lower_ascii(STRATUM_SANITIZER_MODE);
    if (!mode.empty() && mode != "none") {
        return mode;
    }
#endif
#if defined(__SANITIZE_THREAD__)
    return "tsan";
#elif defined(__SANITIZE_ADDRESS__)
    return "asan_ubsan";
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    return "tsan";
#elif __has_feature(address_sanitizer)
    return "asan_ubsan";
#endif
#endif
    return "none";
}

fs::path resolve_test_cxx_compiler() {
#if defined(STRATUM_CXX_COMPILER)
    if constexpr (!std::string_view(STRATUM_CXX_COMPILER).empty()) {
        fs::path configured = core::os_find_executable(STRATUM_CXX_COMPILER);
        if (!configured.empty()) {
            return configured;
        }
    }
#endif
#if defined(_WIN32)
    for (const char* cand : {"cl.exe", "clang++", "g++"}) {
        fs::path found = core::os_find_executable(cand);
        if (!found.empty()) {
            return found;
        }
    }
#else
    for (const char* cand : {"c++", "g++", "clang++"}) {
        fs::path found = core::os_find_executable(cand);
        if (!found.empty()) {
            return found;
        }
    }
#endif
    return {};
}

bool compile_test_plugin_shared_lib(const fs::path& cpp_file,
                                    const fs::path& out_lib,
                                    const fs::path& work_dir,
                                    std::string& out_log) {
    out_log.clear();
    const fs::path compiler = resolve_test_cxx_compiler();
    STRATUM_EXPECT_FALSE(compiler.empty());
    if (compiler.empty()) {
        out_log = "No C++ compiler found for dynamic plugin compilation test";
        return false;
    }

    const fs::path inc_dir = fs::path(STRATUM_SOURCE_DIR) / "include";
    const std::string stem = to_lower_ascii(compiler.stem().string());
    const bool is_msvc = (stem == "cl" || stem == "clang-cl");
    const std::string san = active_sanitizer_mode();
    const fs::path run_cwd = work_dir.empty() ? cpp_file.parent_path() : work_dir;
    const std::string src_arg = (run_cwd == cpp_file.parent_path())
        ? cpp_file.filename().string()
        : cpp_file.string();

    std::vector<std::string> args;
    if (is_msvc) {
        const fs::path obj_path = out_lib.parent_path() / (out_lib.stem().string() + ".obj");
        args = {
            "/nologo",
            "/std:c++latest",
            "/EHsc",
            "/W4",
            "/WX",
            "/wd4324",
            "/permissive-",
            "/utf-8",
            "/Zc:__cplusplus",
#if defined(_DEBUG)
            "/LDd",
            "/MDd",
#else
            "/LD",
            "/MD",
#endif
            "/DNOMINMAX",
            "/DWIN32_LEAN_AND_MEAN",
            "/D_CRT_SECURE_NO_WARNINGS",
            "/D_CRT_NONSTDC_NO_DEPRECATE",
            "/I" + inc_dir.string(),
            "/Fo" + obj_path.string(),
            "/Fe" + out_lib.string()
        };
        if (san == "asan_ubsan") {
            args.push_back("/fsanitize=address");
            args.push_back("/Zi");
        }
        args.push_back(src_arg);
    } else {
        args = {
            "-std=c++23",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-I" + inc_dir.string()
        };
        if (san == "asan_ubsan") {
            args.push_back("-fsanitize=address,undefined");
            args.push_back("-fno-omit-frame-pointer");
            args.push_back("-fno-sanitize-recover=all");
            args.push_back("-g");
        } else if (san == "tsan") {
            args.push_back("-fsanitize=thread");
            args.push_back("-fno-omit-frame-pointer");
            args.push_back("-g");
        }
        args.push_back(src_arg);
        args.push_back("-o");
        args.push_back(out_lib.string());
    }

    auto rc = core::os_run_process(compiler, args, &out_log, run_cwd);
    const bool ok = rc.has_value() && *rc == 0;
    if (!ok) {
        std::fprintf(stderr, "Dynamic test plugin compile failed (compiler=%s, rc=%d):\n%s\n",
                     compiler.string().c_str(), rc.has_value() ? *rc : -1, out_log.c_str());
    }
    STRATUM_EXPECT_TRUE(ok);
    return ok;
}

scene::MaterialGraph make_plugin_material_graph() {
    scene::MaterialGraph g{};
    g.name = "PluginPulseMat";
    g.version = scene::kCurrentMaterialGraphVersion;

    scene::MaterialNode ca{};
    ca.id = 1u;
    ca.kind = scene::MaterialNodeKind::ConstantColor;
    ca.name = "ColorA";
    ca.vec4_val = Float4{0.1f, 0.3f, 0.9f, 1.0f};

    scene::MaterialNode cb{};
    cb.id = 2u;
    cb.kind = scene::MaterialNodeKind::ConstantColor;
    cb.name = "ColorB";
    cb.vec4_val = Float4{0.9f, 0.7f, 0.1f, 1.0f};

    scene::MaterialNode custom{};
    custom.id = 3u;
    custom.kind = scene::MaterialNodeKind::Custom;
    custom.name = "PulseNode";
    custom.custom_type = "PluginPulseTint";
    custom.float_val = 2.5f;  // freq
    custom.float_val3 = 0.0f; // phase t=0 -> w = 0.5

    scene::MaterialNode master{};
    master.id = 4u;
    master.kind = scene::MaterialNodeKind::MasterPBR;
    master.name = "MasterPBR";
    master.master_roughness = 0.35f;

    g.nodes = {ca, cb, custom, master};
    g.links = {
        scene::MaterialLink{1u, "rgb", 3u, "a"},
        scene::MaterialLink{2u, "rgb", 3u, "b"},
        scene::MaterialLink{3u, "out", 4u, "BaseColor"},
    };
    return g;
}

ai::BehaviorTreeAsset make_plugin_bt() {
    const char* stbt_src = R"stbt(
behavior_tree "PluginBtTest" {
  version: 1
  root: 1
  node 1 "RootSeq" {
    kind: Sequence
    children: [2]
  }
  node 2 "PluginPulseLeaf" {
    kind: CustomLeaf
    custom_type: "PluginPatrolPulse"
    arg: "pulse_tag" = "unit_test_tag"
  }
}
)stbt";
    auto res = ai::parse_stbt(stbt_src);
    STRATUM_EXPECT_TRUE(res.has_value());
    return res ? *res : ai::BehaviorTreeAsset{};
}

} // namespace

STRATUM_TEST(rank25_plugin_abi_mismatch_and_failed_load_rollback) {
    {
        plugin::PluginManager pm;
        ai::BtLeafRegistry bt_reg;
        pm.attach_bt_registry(&bt_reg);

        // 1. Missing library path rejected cleanly
        auto miss = pm.load_plugin("/nonexistent/stratum_missing_plugin.so");
        STRATUM_EXPECT_FALSE(miss.has_value());
        STRATUM_EXPECT_EQ(miss.error().code, ErrorCode::NotFound);
        STRATUM_EXPECT_EQ(pm.plugin_count(), 0u);

        // 2. ABI version mismatch (999 != 1) rejected cleanly before on_load
        auto bad_ver = pm.load_plugin(STRATUM_BAD_VERSION_PLUGIN_PATH);
        STRATUM_EXPECT_FALSE(bad_ver.has_value());
        STRATUM_EXPECT_EQ(bad_ver.error().code, ErrorCode::PluginError);
        STRATUM_EXPECT_EQ(pm.plugin_count(), 0u);

        // 3. Failing on_load() rolls back ALL 8 partial registrations with zero dangling hooks or leaks
        auto failed = pm.load_plugin(STRATUM_FAILING_LOAD_PLUGIN_PATH);
        STRATUM_EXPECT_FALSE(failed.has_value());
        STRATUM_EXPECT_EQ(failed.error().code, ErrorCode::PluginError);
        STRATUM_EXPECT_EQ(pm.plugin_count(), 0u);
        STRATUM_EXPECT_FALSE(pm.has_component("PartialComp"));
        STRATUM_EXPECT_FALSE(pm.has_cli_command("partial-cmd"));
        STRATUM_EXPECT_FALSE(pm.has_mcp_tool("partial.tool"));
        STRATUM_EXPECT_TRUE(pm.editor_panels().empty());
        STRATUM_EXPECT_FALSE(bt_reg.has_leaf_node("PartialBtLeaf"));
        STRATUM_EXPECT_FALSE(assets::global_custom_asset_importers().has_importer(".stpartial"));
        STRATUM_EXPECT_FALSE(scene::global_custom_material_node_registry().has_node("PartialMatNode"));

        pm.detach_bt_registry(&bt_reg);
        pm.unload_all();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank25_plugin_all_extension_points_hot_reload_and_clean_unload) {
    TempDir tmp("rank25_plugin_cpu");

    {
        plugin::PluginManager pm;
        ai::BtLeafRegistry bt_reg;
        pm.attach_bt_registry(&bt_reg);

        // 1. Load reference SamplePlugin
        auto loaded = pm.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (!loaded) return;

        STRATUM_EXPECT_EQ(loaded->name, std::string("SamplePlugin"));
        STRATUM_EXPECT_EQ(loaded->version, std::string("1.0.0"));
        STRATUM_EXPECT_EQ(loaded->api_version, STRATUM_PLUGIN_API_VERSION);
        STRATUM_EXPECT_EQ(loaded->component_count, 1u);
        STRATUM_EXPECT_EQ(loaded->system_count, 2u);
        STRATUM_EXPECT_EQ(loaded->asset_importer_count, 1u);
        STRATUM_EXPECT_EQ(loaded->cli_command_count, 1u);
        STRATUM_EXPECT_EQ(loaded->editor_panel_count, 1u);
        STRATUM_EXPECT_EQ(loaded->mcp_tool_count, 1u);
        STRATUM_EXPECT_EQ(loaded->bt_node_count, 1u);
        STRATUM_EXPECT_EQ(loaded->material_node_count, 1u);
        STRATUM_EXPECT_TRUE(loaded->live_alloc_bytes > 0ULL);
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Plugin).current_bytes > 0ULL);

        // Duplicate plugin load rejected cleanly
        STRATUM_EXPECT_FALSE(pm.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH).has_value());

        // 2. Extension 1: Custom ECS Component
        STRATUM_EXPECT_TRUE(pm.has_component("CitadelPluginBeacon"));
        const auto comps = pm.registered_components();
        STRATUM_EXPECT_EQ(comps.size(), 1u);
        STRATUM_EXPECT_EQ(comps[0].data_size, 16u);

        // 3. Extension 2: Deterministic FixedUpdate & VariableUpdate systems
        for (uint64_t t = 1ULL; t <= 5ULL; ++t) {
            pm.tick_systems(STRATUM_PLUGIN_PHASE_FIXED_UPDATE, 1.0f / 60.0f,
                            static_cast<double>(t) / 60.0, t, 12u, nullptr);
        }
        for (uint64_t f = 1ULL; f <= 3ULL; ++f) {
            pm.tick_systems(STRATUM_PLUGIN_PHASE_VARIABLE_UPDATE, 1.0f / 60.0f,
                            static_cast<double>(f) / 60.0, 5ULL, 12u, nullptr);
        }

        // 4. Extension 3: Custom Behavior Tree Leaf Node ("PluginPatrolPulse")
        STRATUM_EXPECT_TRUE(bt_reg.has_leaf_node("PluginPatrolPulse"));
        const ai::BehaviorTreeAsset bt_asset = make_plugin_bt();
        ai::BtInstance bt_inst;
        STRATUM_EXPECT_TRUE(bt_inst.init(bt_asset).has_value());
        ai::Blackboard bb;
        ai::BtTickContext bt_ctx{};
        bt_ctx.blackboard = &bb;
        bt_ctx.leaf_registry = &bt_reg;
        for (int i = 0; i < 3; ++i) {
            STRATUM_EXPECT_EQ(bt_inst.tick(1.0f / 60.0f, bt_ctx), ai::BtStatus::Success);
        }
        STRATUM_EXPECT_TRUE(bb.get_bool("plugin_bt_active").value_or(false));
        STRATUM_EXPECT_EQ(bb.get_int("plugin_bt_ticks").value_or(0), 3);
        STRATUM_EXPECT_EQ(bb.get_string("plugin_pulse_tag").value_or(""), std::string("unit_test_tag"));

        // 5. Extension 4: Custom Material Graph Node ("PluginPulseTint") + .stmat/JSON roundtrip + GLSL/CPU bake
        STRATUM_EXPECT_TRUE(scene::global_custom_material_node_registry().has_node("PluginPulseTint"));
        const scene::MaterialGraph mg = make_plugin_material_graph();
        const std::string stmat_txt = scene::format_stmat(mg);
        auto mg_parsed = scene::parse_stmat(stmat_txt);
        STRATUM_EXPECT_TRUE(mg_parsed.has_value());
        STRATUM_EXPECT_TRUE(*mg_parsed == mg);
        auto mg_json = scene::material_graph_from_json(scene::material_graph_to_json(mg));
        STRATUM_EXPECT_TRUE(mg_json.has_value());
        STRATUM_EXPECT_TRUE(*mg_json == mg);

        auto compiled = scene::compile_material_graph(mg);
        STRATUM_EXPECT_TRUE(compiled.has_value());
        if (compiled) {
            STRATUM_EXPECT_TRUE(compiled->uses_time);
            STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("n_3_plugin_w") != std::string::npos);
            STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("mix(") != std::string::npos);
            // At t=0, w = 0.5 -> midpoint between (0.1, 0.3, 0.9) and (0.9, 0.7, 0.1) == (0.5, 0.5, 0.5)
            STRATUM_EXPECT_NEAR(compiled->baked_material.albedo.x, 0.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(compiled->baked_material.albedo.y, 0.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(compiled->baked_material.albedo.z, 0.5f, 1e-4f);
            if (!scene::find_glslc_executable().empty()) {
                auto spv = scene::compile_material_glsl_to_spv(compiled->glsl_fragment_source, "plugin_pulse.frag");
                STRATUM_EXPECT_TRUE(spv.has_value() && !spv->empty());
            }
        }

        // 6. Extension 5: Custom Asset Importer (".stcustom") hooked into AssetDatabase + AssetCooker
        STRATUM_EXPECT_TRUE(assets::global_custom_asset_importers().has_importer(".stcustom"));
        const fs::path proj_dir = tmp.path / "custom_asset_proj";
        const fs::path custom_file = proj_dir / "data" / "rune_table.stcustom";
        fs::create_directories(custom_file.parent_path());
        {
            std::ofstream ofs(custom_file, std::ios::binary | std::ios::trunc);
            ofs << "rune=citadel_alpha\n";
        }
        assets::AssetDatabase db;
        STRATUM_EXPECT_TRUE(db.scan(proj_dir, true).has_value());
        const assets::AssetRecord* crec = db.find_by_path(custom_file);
        STRATUM_EXPECT_TRUE(crec != nullptr);
        if (crec) {
            STRATUM_EXPECT_EQ(crec->type, assets::AssetType::Custom);
            assets::AssetCooker cooker;
            assets::CookOptions copts{};
            copts.cache_dir = tmp.path / "cook_cache";
            auto cook_res = cooker.cook_project(db, copts);
            STRATUM_EXPECT_TRUE(cook_res.has_value());
            if (cook_res) {
                STRATUM_EXPECT_EQ(cook_res->entries.size(), 1u);
                const fs::path cooked_path = cook_res->entries[0].cooked_path;
                STRATUM_EXPECT_TRUE(fs::exists(cooked_path));
                std::ifstream cifs(cooked_path, std::ios::binary);
                std::ostringstream css;
                css << cifs.rdbuf();
                STRATUM_EXPECT_TRUE(css.str().find("STCUSTOM_COOKED_V1") != std::string::npos);
                STRATUM_EXPECT_TRUE(css.str().find("rune=citadel_alpha") != std::string::npos);
            }
        }

        // 7. Extension 6: Custom CLI Command ("sample-ping")
        STRATUM_EXPECT_TRUE(pm.has_cli_command("sample-ping"));
        std::string cli_out;
        auto cli_rc = pm.run_cli_command("sample-ping", {"rank25"}, &cli_out, nullptr);
        STRATUM_EXPECT_TRUE(cli_rc.has_value() && *cli_rc == 0);
        STRATUM_EXPECT_TRUE(cli_out.find("sample-pong: rank25") != std::string::npos);

        // 8. Extension 7: Custom Editor Panel ("Sample Plugin") invoked via StratumPluginUiDrawApi
        const auto panels = pm.editor_panels();
        STRATUM_EXPECT_EQ(panels.size(), 1u);
        STRATUM_EXPECT_EQ(panels[0].title, std::string("Sample Plugin"));
        struct MockCanvas {
            uint32_t rects = 0u;
            uint32_t texts = 0u;
            uint32_t buttons = 0u;
        } mock_canvas{};
        StratumPluginUiDrawApi ui_api{};
        ui_api.api_version = STRATUM_PLUGIN_API_VERSION;
        ui_api.x = 10.0f; ui_api.y = 40.0f; ui_api.w = 240.0f; ui_api.h = 100.0f;
        ui_api.canvas_ctx = &mock_canvas;
        ui_api.add_rect_filled = [](void* c, float, float, float, float, uint32_t) {
            ++static_cast<MockCanvas*>(c)->rects;
        };
        ui_api.add_text = [](void* c, float, float, const char*, uint32_t, float) {
            ++static_cast<MockCanvas*>(c)->texts;
        };
        ui_api.button = [](void* c, const char*, const char*, float, float, float, float) -> int32_t {
            ++static_cast<MockCanvas*>(c)->buttons;
            return 0;
        };
        panels[0].draw_fn(&ui_api, panels[0].user_data);
        STRATUM_EXPECT_EQ(mock_canvas.rects, 1u);
        STRATUM_EXPECT_EQ(mock_canvas.texts, 1u);
        STRATUM_EXPECT_EQ(mock_canvas.buttons, 1u);

        // 9. Extension 8: Custom MCP Tool ("plugin.status") wired through AuthoringSession + McpServer!
        mcp::AuthoringSession session;
        session.set_plugin_manager(&pm);
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.headless = true;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());
        mcp::McpServer server(session);

        auto list_resp = server.handle_raw(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})");
        STRATUM_EXPECT_TRUE(list_resp.has_value());
        bool found_plugin_tool = false;
        if (list_resp) {
            const auto* tools = list_resp->find("result") ? list_resp->find("result")->find("tools") : nullptr;
            STRATUM_EXPECT_TRUE(tools != nullptr && tools->is_array());
            if (tools) {
                STRATUM_EXPECT_EQ(tools->array_val.size(), 31u); // 30 built-in + 1 plugin tool!
                for (const auto& t : tools->array_val) {
                    if (t.find("name") && t.find("name")->string_val == "plugin.status") {
                        found_plugin_tool = true;
                    }
                }
            }
        }
        STRATUM_EXPECT_TRUE(found_plugin_tool);

        auto call_resp = server.handle_raw(
            R"({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"plugin.status","arguments":{"echo":"mcp_verified"}}})");
        STRATUM_EXPECT_TRUE(call_resp.has_value());
        if (call_resp) {
            const auto* res = call_resp->find("result");
            STRATUM_EXPECT_TRUE(res != nullptr && res->find("isError") && !res->find("isError")->bool_val);
            const auto* sc = res ? res->find("structuredContent") : nullptr;
            STRATUM_EXPECT_TRUE(sc != nullptr && sc->is_object());
            if (sc) {
                STRATUM_EXPECT_EQ(sc->find("plugin")->string_val, std::string("SamplePlugin"));
                STRATUM_EXPECT_EQ(sc->find("echo")->string_val, std::string("mcp_verified"));
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("fixed_ticks")->number_val), 5ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("variable_ticks")->number_val), 3ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("bt_calls")->number_val), 3ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("panel_draws")->number_val), 1ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("import_calls")->number_val), 1ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("material_codegen_calls")->number_val), 1ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(sc->find("cli_calls")->number_val), 1ULL);
            }
        }

        // 10. Repeated hot-reload preserves host integrity & resets plugin state cleanly
        auto rel1 = pm.reload_plugin("SamplePlugin");
        STRATUM_EXPECT_TRUE(rel1.has_value());
        if (rel1) STRATUM_EXPECT_EQ(rel1->reload_count, 1u);
        auto rel2 = pm.reload_plugin("SamplePlugin", STRATUM_SAMPLE_PLUGIN_PATH);
        STRATUM_EXPECT_TRUE(rel2.has_value());
        if (rel2) STRATUM_EXPECT_EQ(rel2->reload_count, 2u);
        pm.tick_systems(STRATUM_PLUGIN_PHASE_FIXED_UPDATE, 1.0f / 60.0f, 0.016, 1ULL, 1u, nullptr);
        auto post_reload_status = session.call_tool("plugin.status", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(post_reload_status.has_value());
        if (post_reload_status) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(post_reload_status->find("fixed_ticks")->number_val), 1ULL);
        }

        // 11. Unload plugin -> ZERO dangling callbacks, ZERO lingering hooks, ZERO leaked bytes!
        STRATUM_EXPECT_TRUE(pm.unload_plugin("SamplePlugin").has_value());
        STRATUM_EXPECT_EQ(pm.plugin_count(), 0u);
        STRATUM_EXPECT_FALSE(pm.has_component("CitadelPluginBeacon"));
        STRATUM_EXPECT_FALSE(pm.has_cli_command("sample-ping"));
        STRATUM_EXPECT_FALSE(pm.has_mcp_tool("plugin.status"));
        STRATUM_EXPECT_TRUE(pm.editor_panels().empty());
        STRATUM_EXPECT_FALSE(bt_reg.has_leaf_node("PluginPatrolPulse"));
        STRATUM_EXPECT_FALSE(assets::global_custom_asset_importers().has_importer(".stcustom"));
        STRATUM_EXPECT_FALSE(scene::global_custom_material_node_registry().has_node("PluginPulseTint"));
        STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);

        // Compiling the Custom MaterialGraph after unload fails cleanly (proving no dangling function pointer)
        STRATUM_EXPECT_FALSE(scene::compile_material_graph(mg).has_value());
        // BT CustomLeaf after unload returns Failure safely
        STRATUM_EXPECT_EQ(bt_inst.tick(1.0f / 60.0f, bt_ctx), ai::BtStatus::Failure);
        // MCP tools/list returns to exact 30 built-in tools
        auto list_after = server.handle_raw(R"({"jsonrpc":"2.0","id":3,"method":"tools/list"})");
        STRATUM_EXPECT_TRUE(list_after.has_value());
        if (list_after) {
            const auto* tools = list_after->find("result")->find("tools");
            STRATUM_EXPECT_EQ(tools->array_val.size(), 30u);
        }

        // Re-load after unload succeeds cleanly
        STRATUM_EXPECT_TRUE(pm.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH).has_value());
        STRATUM_EXPECT_EQ(pm.plugin_count(), 1u);

        session.set_plugin_manager(nullptr);
        session.shutdown();
        pm.detach_bt_registry(&bt_reg);
        pm.unload_all();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank25_plugin_new_scaffold_generates_and_compiles_cleanly) {
    TempDir tmp("rank25_plugin_scaffold");

    auto scaffold_res = cli::cmd_plugin_new("citadel_ext", tmp.path);
    STRATUM_EXPECT_TRUE(scaffold_res.has_value());
    if (!scaffold_res) return;

    const fs::path cmake_file = *scaffold_res / "CMakeLists.txt";
    const fs::path cpp_file = *scaffold_res / "citadel_ext_plugin.cpp";
    STRATUM_EXPECT_TRUE(fs::exists(cmake_file));
    STRATUM_EXPECT_TRUE(fs::exists(cpp_file));

    // Verify generated plugin source compiles cleanly into a real shared library & loads in PluginManager
    // across ALL platforms (Linux, macOS, Windows MSVC) and ALL sanitizer configurations!
    {
        const fs::path out_so = tmp.path / ("libcitadel_ext" + std::string(core::os_shared_library_extension()));
        std::string comp_out;
        if (compile_test_plugin_shared_lib(cpp_file, out_so, *scaffold_res, comp_out)) {
            plugin::PluginManager pm;
            auto info = pm.load_plugin(out_so);
            STRATUM_EXPECT_TRUE(info.has_value());
            if (info) {
                STRATUM_EXPECT_EQ(info->name, std::string("citadel_ext"));
                STRATUM_EXPECT_TRUE(pm.has_component("citadel_extTag"));
                STRATUM_EXPECT_TRUE(pm.has_cli_command("citadel_ext-info"));
                STRATUM_EXPECT_TRUE(pm.has_mcp_tool("citadel_ext.info"));
                pm.tick_systems(STRATUM_PLUGIN_PHASE_FIXED_UPDATE, 1.0f / 60.0f, 0.016, 1ULL, 1u, nullptr);
                auto mres = pm.call_mcp_tool("citadel_ext.info", scene::JsonValue::make_object());
                STRATUM_EXPECT_TRUE(mres.has_value());
                if (mres) {
                    STRATUM_EXPECT_EQ(static_cast<uint64_t>(mres->find("fixed_ticks")->number_val), 1ULL);
                }
            }
            pm.unload_all();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank25_adversarial_fixes_overflow_escaping_postload_alloc_reload_collisions_cooker) {
    TempDir tmp("rank25_adversarial");

    {
        plugin::PluginManager pm;
        ai::BtLeafRegistry bt_reg;
        pm.attach_bt_registry(&bt_reg);

        // Load SamplePlugin first
        auto sample_info = pm.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH);
        STRATUM_EXPECT_TRUE(sample_info.has_value());
        if (!sample_info) return;

        // Tick 3 times so we can verify reload pre-validation failures do NOT unload or reset SamplePlugin
        for (uint64_t t = 1ULL; t <= 3ULL; ++t) {
            pm.tick_systems(STRATUM_PLUGIN_PHASE_FIXED_UPDATE, 1.0f / 60.0f, 0.016 * static_cast<double>(t), t, 4u, nullptr);
        }

        // --- Fix 1: Long CLI arg (> 256B), long MCP echo (> 1024B), and JSON special-char escaping ---
        {
            const std::string long_arg(1200u, 'A');
            std::string cli_out;
            auto crc = pm.run_cli_command("sample-ping", {long_arg}, &cli_out, nullptr);
            STRATUM_EXPECT_TRUE(crc.has_value() && *crc == 0);
            STRATUM_EXPECT_TRUE(cli_out.find("sample-pong: " + long_arg) != std::string::npos);

            const std::string long_echo = std::string(1500u, 'E') + "_tail";
            scene::JsonValue args_long = scene::JsonValue::make_object();
            args_long.set("echo", long_echo);
            auto mlong = pm.call_mcp_tool("plugin.status", args_long);
            STRATUM_EXPECT_TRUE(mlong.has_value());
            if (mlong) {
                STRATUM_EXPECT_EQ(mlong->find("echo")->string_val, long_echo);
            }

            const std::string escaped_echo = "hello\"world\\slash\nline\ttab";
            scene::JsonValue args_esc = scene::JsonValue::make_object();
            args_esc.set("nested", scene::JsonValue::make_object());
            args_esc.set("other", "fake:\"echo\":\"wrong\"");
            args_esc.set("echo", escaped_echo);
            auto mesc = pm.call_mcp_tool("plugin.status", args_esc);
            STRATUM_EXPECT_TRUE(mesc.has_value());
            if (mesc) {
                STRATUM_EXPECT_EQ(mesc->find("echo")->string_val, escaped_echo);
            }
        }

        // --- Fix 4: reload_plugin pre-validation & name-mismatch MUST keep live SamplePlugin intact ---
        {
            auto r_badver = pm.reload_plugin("SamplePlugin", STRATUM_BAD_VERSION_PLUGIN_PATH);
            STRATUM_EXPECT_FALSE(r_badver.has_value());
            STRATUM_EXPECT_EQ(r_badver.error().code, ErrorCode::PluginError);
            STRATUM_EXPECT_TRUE(pm.is_loaded("SamplePlugin"));

            auto r_diff_fail = pm.reload_plugin("SamplePlugin", STRATUM_FAILING_LOAD_PLUGIN_PATH);
            STRATUM_EXPECT_FALSE(r_diff_fail.has_value());
            STRATUM_EXPECT_EQ(r_diff_fail.error().code, ErrorCode::PluginError);
            STRATUM_EXPECT_TRUE(pm.is_loaded("SamplePlugin"));

            auto r_diff_valid = pm.reload_plugin("SamplePlugin", STRATUM_ADVERSARIAL_PLUGIN_PATH);
            STRATUM_EXPECT_FALSE(r_diff_valid.has_value());
            STRATUM_EXPECT_EQ(r_diff_valid.error().code, ErrorCode::PluginError);
            STRATUM_EXPECT_TRUE(pm.is_loaded("SamplePlugin"));
            STRATUM_EXPECT_FALSE(pm.is_loaded("AdversarialPlugin"));

            // Live SamplePlugin was NEVER unloaded -> fixed_ticks MUST still be 3 and reload_count == 0!
            auto st_mid = pm.call_mcp_tool("plugin.status", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(st_mid.has_value());
            if (st_mid) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(st_mid->find("fixed_ticks")->number_val), 3ULL);
            }
            const auto finfo = pm.find_plugin("SamplePlugin");
            STRATUM_EXPECT_TRUE(finfo.has_value() && finfo->reload_count == 0u);

            // Same-name failing on_load (with intentional 256B leak) -> must roll back & restore SamplePlugin!
            auto r_same_fail = pm.reload_plugin("SamplePlugin", STRATUM_SAME_NAME_FAIL_PLUGIN_PATH);
            STRATUM_EXPECT_FALSE(r_same_fail.has_value());
            STRATUM_EXPECT_EQ(r_same_fail.error().code, ErrorCode::PluginError);
            STRATUM_EXPECT_TRUE(pm.is_loaded("SamplePlugin"));
            STRATUM_EXPECT_FALSE(pm.has_component("TempReloadComp"));
            STRATUM_EXPECT_FALSE(assets::global_custom_asset_importers().has_importer(".sttmpreload"));
            STRATUM_EXPECT_FALSE(scene::global_custom_material_node_registry().has_node("TempReloadMat"));
            STRATUM_EXPECT_FALSE(bt_reg.has_leaf_node("TempReloadBt"));
            STRATUM_EXPECT_TRUE(pm.has_component("CitadelPluginBeacon"));
            STRATUM_EXPECT_TRUE(assets::global_custom_asset_importers().has_importer(".stcustom"));
            STRATUM_EXPECT_TRUE(scene::global_custom_material_node_registry().has_node("PluginPulseTint"));
            STRATUM_EXPECT_TRUE(bt_reg.has_leaf_node("PluginPatrolPulse"));
            const auto finfo_rb = pm.find_plugin("SamplePlugin");
            STRATUM_EXPECT_TRUE(finfo_rb.has_value() && finfo_rb->reload_count == 0u);
        }

        // --- Fixes 2, 3, 5, 6 via AdversarialPlugin loaded alongside SamplePlugin ---
        {
            auto adv_info = pm.load_plugin(STRATUM_ADVERSARIAL_PLUGIN_PATH);
            STRATUM_EXPECT_TRUE(adv_info.has_value());
            if (!adv_info) return;

            // Tick systems -> triggers adv_fixed_tick which tries all 8 post-on_load registrations
            pm.tick_systems(STRATUM_PLUGIN_PHASE_FIXED_UPDATE, 1.0f / 60.0f, 0.016, 1ULL, 2u, nullptr);

            auto rep = pm.call_mcp_tool("adv.report", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(rep.has_value());
            if (rep) {
                STRATUM_EXPECT_TRUE(rep->find("null_ctx_alloc_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("bad_align_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("reserved_mcp_all_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("reserved_cli_all_rejected")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<int32_t>(rep->find("dup_panel_rc")->number_val),
                                  static_cast<int32_t>(STRATUM_PLUGIN_ERR_ALREADY_EXISTS));
                STRATUM_EXPECT_TRUE(rep->find("post_load_all_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("invalid_refl_ranges_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("invalid_refl_defaults_rejected")->bool_val);
                STRATUM_EXPECT_TRUE(rep->find("invalid_sched_sys_rejected")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(rep->find("tick_count")->number_val), 1ULL);
            }
            // Rank 11 hardening: verify natural C ABI alignment in build_plugin_component_type_from_schema()
            {
                auto adesc = ecs::TypeRegistry::instance().find_by_name("AdvAlignedSchemaComp");
                STRATUM_EXPECT_TRUE(adesc != nullptr);
                if (adesc) {
                    struct AlignedLayout {
                        uint8_t flag;
                        float weight;
                        int64_t big_id;
                        uint64_t big_u64;
                    };
                    static_assert(sizeof(AlignedLayout) == 24u);
                    const auto* pf = adesc->find_property("flag");
                    const auto* pw = adesc->find_property("weight");
                    const auto* pi = adesc->find_property("big_id");
                    const auto* pu = adesc->find_property("big_u64");
                    STRATUM_EXPECT_TRUE(pf != nullptr && pf->offset == offsetof(AlignedLayout, flag) && pf->size == 1u);
                    STRATUM_EXPECT_TRUE(pw != nullptr && pw->offset == offsetof(AlignedLayout, weight) && pw->size == 4u);
                    STRATUM_EXPECT_TRUE(pi != nullptr && pi->offset == offsetof(AlignedLayout, big_id) && pi->size == 8u);
                    STRATUM_EXPECT_TRUE(pu != nullptr && pu->offset == offsetof(AlignedLayout, big_u64) && pu->size == 8u);

                    AlignedLayout buf{};
                    adesc->reset_defaults(&buf);
                    STRATUM_EXPECT_EQ(buf.flag, 1u);
                    STRATUM_EXPECT_NEAR(buf.weight, 2.5f, 1e-5f);
                    STRATUM_EXPECT_EQ(buf.big_id, 42LL);
                    STRATUM_EXPECT_EQ(buf.big_u64, 99ULL);
                }
            }
            // Verify zero post-tick hooks leaked into registries
            STRATUM_EXPECT_FALSE(pm.has_component("posttickComp"));
            STRATUM_EXPECT_FALSE(pm.has_cli_command("posttick-cmd"));
            STRATUM_EXPECT_FALSE(pm.has_mcp_tool("posttick.tool"));
            STRATUM_EXPECT_FALSE(bt_reg.has_leaf_node("posttickBtLeaf"));
            STRATUM_EXPECT_FALSE(assets::global_custom_asset_importers().has_importer(".posttickext"));
            STRATUM_EXPECT_FALSE(scene::global_custom_material_node_registry().has_node("posttickMatNode"));

            // Fix 6: AssetCooker rejects custom importer returning OK with non-existent file OR directory
            {
                const fs::path p_miss = tmp.path / "cook_missing_proj";
                const fs::path f_miss = p_miss / "bad.stmissing";
                fs::create_directories(p_miss);
                {
                    std::ofstream ofs(f_miss, std::ios::binary);
                    ofs << "payload\n";
                }
                assets::AssetDatabase db_miss;
                STRATUM_EXPECT_TRUE(db_miss.scan(p_miss, true).has_value());
                assets::AssetCooker cooker;
                assets::CookOptions copts{};
                copts.cache_dir = tmp.path / "cook_missing_cache";
                auto cres = cooker.cook_project(db_miss, copts);
                STRATUM_EXPECT_FALSE(cres.has_value());
                STRATUM_EXPECT_EQ(cres.error().code, ErrorCode::PluginError);
                STRATUM_EXPECT_FALSE(fs::exists(copts.cache_dir / "cook_index.json"));
            }
            {
                const fs::path p_dir = tmp.path / "cook_dir_proj";
                const fs::path f_dir = p_dir / "bad.stdir";
                fs::create_directories(p_dir);
                {
                    std::ofstream ofs(f_dir, std::ios::binary);
                    ofs << "payload\n";
                }
                assets::AssetDatabase db_dir;
                STRATUM_EXPECT_TRUE(db_dir.scan(p_dir, true).has_value());
                assets::AssetCooker cooker;
                assets::CookOptions copts{};
                copts.cache_dir = tmp.path / "cook_dir_cache";
                auto cres = cooker.cook_project(db_dir, copts);
                STRATUM_EXPECT_FALSE(cres.has_value());
                STRATUM_EXPECT_EQ(cres.error().code, ErrorCode::PluginError);
            }

            // Unload AdversarialPlugin -> triggers adv_on_unload which tries to register zombie global hooks
            // AND intentionally leaks 256B -> PluginManager MUST reject zombie hooks AND reclaim the 256B!
            STRATUM_EXPECT_TRUE(pm.unload_plugin("AdversarialPlugin").has_value());
            STRATUM_EXPECT_FALSE(assets::global_custom_asset_importers().has_importer(".zombieext"));
            STRATUM_EXPECT_FALSE(scene::global_custom_material_node_registry().has_node("zombieMatNode"));
            STRATUM_EXPECT_FALSE(bt_reg.has_leaf_node("zombieBtLeaf"));
            STRATUM_EXPECT_FALSE(pm.has_component("zombieComp"));
            STRATUM_EXPECT_FALSE(ecs::TypeRegistry::instance().has_type("AdvAlignedSchemaComp"));
            STRATUM_EXPECT_FALSE(pm.has_cli_command("zombie-cmd"));
            STRATUM_EXPECT_FALSE(pm.has_mcp_tool("zombie.tool"));
        }

        // --- Fix 4 (in-place overwrite rollback): copy SamplePlugin to live.so, overwrite with broken binary ---
        {
            STRATUM_EXPECT_TRUE(pm.unload_plugin("SamplePlugin").has_value());
            const fs::path live_so = tmp.path / ("live_sample" + std::string(core::os_shared_library_extension()));
            std::error_code ec;
            STRATUM_EXPECT_TRUE(fs::copy_file(STRATUM_SAMPLE_PLUGIN_PATH, live_so, fs::copy_options::overwrite_existing, ec) && !ec);
            STRATUM_EXPECT_TRUE(pm.load_plugin(live_so).has_value());
            STRATUM_EXPECT_TRUE(fs::copy_file(STRATUM_SAME_NAME_FAIL_PLUGIN_PATH, live_so, fs::copy_options::overwrite_existing, ec) && !ec);

            // Empty new_library_path reloads live_so (now broken!), must fail AND restore working SamplePlugin from backup!
            auto r_inplace = pm.reload_plugin("SamplePlugin");
            STRATUM_EXPECT_FALSE(r_inplace.has_value());
            STRATUM_EXPECT_EQ(r_inplace.error().code, ErrorCode::PluginError);
            STRATUM_EXPECT_TRUE(pm.is_loaded("SamplePlugin"));
            STRATUM_EXPECT_TRUE(pm.has_mcp_tool("plugin.status"));
            auto post_rb = pm.call_mcp_tool("plugin.status", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(post_rb.has_value());
        }

        // Verify AuthoringSession built-in tool list stays 100% synced (30 built-in tools)
        STRATUM_EXPECT_EQ(mcp::AuthoringSession::tool_definitions().size(), 30u);

        pm.detach_bt_registry(&bt_reg);
        pm.unload_all();
    }

    // Fix 1: cmd_plugin_new with a >140-char plugin name compiles & runs CLI without over-read
    {
        const std::string long_name = "long_plugin_" + std::string(140u, 'x');
#if defined(_WIN32)
        // Avoid Win32 MAX_PATH (260-char) path-length failure when nesting two 152-char
        // path components under %TEMP%, while still scaffolding via cmd_plugin_new and
        // compiling + loading + executing the exact 152-char plugin name & CLI command.
        const std::string base_name = "lp_base";
        auto sc = cli::cmd_plugin_new(base_name, tmp.path);
        STRATUM_EXPECT_TRUE(sc.has_value());
        if (sc) {
            const fs::path base_cpp = *sc / (base_name + "_plugin.cpp");
            std::ifstream ifs(base_cpp, std::ios::binary);
            std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            size_t pos = 0u;
            while ((pos = src.find(base_name, pos)) != std::string::npos) {
                src.replace(pos, base_name.size(), long_name);
                pos += long_name.size();
            }
            const fs::path cpp_file = tmp.path / "lp.cpp";
            {
                std::ofstream ofs(cpp_file, std::ios::binary | std::ios::trunc);
                ofs.write(src.data(), static_cast<std::streamsize>(src.size()));
            }
            const fs::path out_so = tmp.path / ("liblong_plug" + std::string(core::os_shared_library_extension()));
            std::string comp_out;
            if (compile_test_plugin_shared_lib(cpp_file, out_so, tmp.path, comp_out)) {
                plugin::PluginManager pm;
                STRATUM_EXPECT_TRUE(pm.load_plugin(out_so).has_value());
                std::string out_cli;
                auto crc = pm.run_cli_command(long_name + "-info", {}, &out_cli, nullptr);
                STRATUM_EXPECT_TRUE(crc.has_value() && *crc == 0);
                STRATUM_EXPECT_TRUE(out_cli.find(long_name + " plugin OK") != std::string::npos);
                pm.unload_all();
            }
        }
#else
        auto sc = cli::cmd_plugin_new(long_name, tmp.path);
        STRATUM_EXPECT_TRUE(sc.has_value());
        if (sc) {
            const fs::path cpp_file = *sc / (long_name + "_plugin.cpp");
            const fs::path out_so = tmp.path / ("liblong_plug" + std::string(core::os_shared_library_extension()));
            std::string comp_out;
            if (compile_test_plugin_shared_lib(cpp_file, out_so, *sc, comp_out)) {
                plugin::PluginManager pm;
                STRATUM_EXPECT_TRUE(pm.load_plugin(out_so).has_value());
                std::string out_cli;
                auto crc = pm.run_cli_command(long_name + "-info", {}, &out_cli, nullptr);
                STRATUM_EXPECT_TRUE(crc.has_value() && *crc == 0);
                STRATUM_EXPECT_TRUE(out_cli.find(long_name + " plugin OK") != std::string::npos);
                pm.unload_all();
            }
        }
#endif
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank30_plugin_upscaler_provider_priority_validation_and_unload) {
    {
        plugin::PluginManager pm;
        STRATUM_EXPECT_TRUE(pm.upscaler_providers().empty());
        STRATUM_EXPECT_FALSE(pm.has_upscaler_provider("TestUpscalerActive"));

        auto loaded = pm.load_plugin(STRATUM_UPSCALER_TEST_PLUGIN_PATH);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (!loaded) return;

        STRATUM_EXPECT_EQ(loaded->name, std::string("UpscalerTestPlugin"));
        STRATUM_EXPECT_EQ(loaded->api_version, STRATUM_PLUGIN_API_VERSION);
        STRATUM_EXPECT_EQ(loaded->upscaler_provider_count, 2u);
        STRATUM_EXPECT_TRUE(pm.has_upscaler_provider("TestUpscalerActive"));
        STRATUM_EXPECT_TRUE(pm.has_upscaler_provider("TestUpscalerUnsupported"));
        STRATUM_EXPECT_FALSE(pm.has_upscaler_provider("TestUpscalerMissingEval"));

        // Verify descending priority ordering (200 before 100) despite registering 100 first
        const auto providers = pm.upscaler_providers();
        STRATUM_EXPECT_EQ(providers.size(), 2u);
        if (providers.size() == 2u) {
            STRATUM_EXPECT_EQ(providers[0].name, std::string("TestUpscalerUnsupported"));
            STRATUM_EXPECT_EQ(providers[0].priority, 200);
            STRATUM_EXPECT_EQ(providers[1].name, std::string("TestUpscalerActive"));
            STRATUM_EXPECT_EQ(providers[1].priority, 100);
            STRATUM_EXPECT_TRUE(providers[1].is_supported != nullptr);
            STRATUM_EXPECT_TRUE(providers[1].init != nullptr);
            STRATUM_EXPECT_TRUE(providers[1].evaluate != nullptr);
            STRATUM_EXPECT_TRUE(providers[1].shutdown != nullptr);
        }

        // Verify duplicate & invalid-arg registrations were cleanly rejected in on_load()
        auto stats = pm.call_mcp_tool("upscaler_test.stats", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(stats.has_value());
        if (stats) {
            STRATUM_EXPECT_EQ(static_cast<int32_t>(stats->find("dup_rc")->number_val),
                              static_cast<int32_t>(STRATUM_PLUGIN_ERR_ALREADY_EXISTS));
            STRATUM_EXPECT_EQ(static_cast<int32_t>(stats->find("invalid_null_name_rc")->number_val),
                              static_cast<int32_t>(STRATUM_PLUGIN_ERR_INVALID_ARG));
            STRATUM_EXPECT_EQ(static_cast<int32_t>(stats->find("invalid_null_eval_rc")->number_val),
                              static_cast<int32_t>(STRATUM_PLUGIN_ERR_INVALID_ARG));
        }

        // Unload cleanly removes all upscaler providers and frees plugin memory
        STRATUM_EXPECT_TRUE(pm.unload_plugin("UpscalerTestPlugin").has_value());
        STRATUM_EXPECT_TRUE(pm.upscaler_providers().empty());
        STRATUM_EXPECT_FALSE(pm.has_upscaler_provider("TestUpscalerActive"));
        STRATUM_EXPECT_FALSE(pm.has_upscaler_provider("TestUpscalerUnsupported"));
        STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_plugin_reflection_mirroring_and_unload_cleanup) {
    {
        auto& reg = ecs::TypeRegistry::instance();
        STRATUM_EXPECT_FALSE(reg.has_type("CitadelPluginBeacon"));
        STRATUM_EXPECT_FALSE(reg.has_type("PartialComp"));

        plugin::PluginManager pm;
        // 1. Failing load plugin must roll back PartialComp from TypeRegistry!
        auto fail_res = pm.load_plugin(STRATUM_FAILING_LOAD_PLUGIN_PATH);
        STRATUM_EXPECT_FALSE(fail_res.has_value());
        STRATUM_EXPECT_FALSE(reg.has_type("PartialComp"));

        // 2. Loading SamplePlugin mirrors CitadelPluginBeacon automatically into TypeRegistry
        auto loaded = pm.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            auto desc = reg.find_by_name("CitadelPluginBeacon");
            STRATUM_EXPECT_TRUE(desc != nullptr);
            if (desc) {
                STRATUM_EXPECT_TRUE(desc->is_plugin_component);
                STRATUM_EXPECT_EQ(desc->plugin_name, std::string("SamplePlugin"));
                const auto* p = desc->find_property("pulse_hz");
                STRATUM_EXPECT_TRUE(p != nullptr && p->type == ecs::PropertyType::Float);
                alignas(4) uint8_t buf[16]{};
                desc->reset_defaults(buf);
                STRATUM_EXPECT_TRUE(desc->set_property(buf, "pulse_hz", ecs::PropertyValue::make_float(4.5f)).has_value());
                auto got = desc->get_property(buf, "pulse_hz");
                STRATUM_EXPECT_TRUE(got.has_value() && std::abs(got->as_float() - 4.5f) < 1e-5f);
            }

            // Verify legacy v1 SamplePlugin systems safely default to main_thread_only + exclusive!
            const auto psys = pm.registered_systems();
            STRATUM_EXPECT_TRUE(psys.size() >= 1u);
            for (const auto& s : psys) {
                STRATUM_EXPECT_TRUE(s.main_thread_only);
                STRATUM_EXPECT_TRUE(s.exclusive);
            }

            // Unload cleanly unregisters from TypeRegistry with 0 stale pointers
            STRATUM_EXPECT_TRUE(pm.unload_plugin("SamplePlugin").has_value());
            STRATUM_EXPECT_FALSE(reg.has_type("CitadelPluginBeacon"));
            STRATUM_EXPECT_TRUE(pm.registered_systems().empty());
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_simulation_session_plugin_reload_scheduler_rollback) {
    {
        TempDir tmp("r12_reload_rollback");
        const fs::path bad_cpp = tmp.path / "bad_sched_plugin.cpp";
        {
            std::ofstream ofs(bad_cpp);
            ofs << R"cpp(
#include "stratum/plugin/plugin_abi.hpp"
namespace {
void noop_sys(const StratumPluginSystemContext*, void*) {}
int32_t bad_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || !host->register_scheduled_system) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    const char* missing_after[1] = {"NonExistentEngineSystem"};
    StratumPluginSystemScheduleDesc sd{};
    sd.struct_size = static_cast<uint32_t>(sizeof(sd));
    sd.name = "bad_reload_sched_sys";
    sd.phase = STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS;
    sd.fn = &noop_sys;
    sd.after = missing_after;
    sd.after_count = 1u;
    return host->register_scheduled_system(ctx, &sd);
}
void bad_on_unload(StratumPluginContext*) {}
const StratumPluginDesc kDesc{
    STRATUM_PLUGIN_API_VERSION, "SamplePlugin", "9.9.9", &bad_on_load, &bad_on_unload
};
}
extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);
extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kDesc;
}
)cpp";
        }
        const fs::path bad_so = tmp.path / ("libbad_sched" + std::string(core::os_shared_library_extension()));
        std::string comp_out;
        if (compile_test_plugin_shared_lib(bad_cpp, bad_so, tmp.path, comp_out)) {
            runtime::SimulationSession sess;
            runtime::SimulationSessionConfig cfg{};
            cfg.headless_audio = true;
            cfg.enable_audio = false;
            STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

            // 1. Direct load_plugin of broken-schedule plugin fails and leaves scheduler clean
            auto bad_load = sess.load_plugin(bad_so);
            STRATUM_EXPECT_FALSE(bad_load.has_value());
            STRATUM_EXPECT_EQ(bad_load.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_EQ(sess.plugin_manager().plugin_count(), 0u);
            STRATUM_EXPECT_TRUE(sess.step_frame_simulation(1.0f / 60.0f).has_value());

            // 2. Load valid SamplePlugin, then reload_plugin with broken-schedule plugin -> rolls back!
            auto good_load = sess.load_plugin(STRATUM_SAMPLE_PLUGIN_PATH);
            STRATUM_EXPECT_TRUE(good_load.has_value());
            STRATUM_EXPECT_TRUE(sess.step_frame_simulation(1.0f / 60.0f).has_value());

            auto bad_reload = sess.reload_plugin("SamplePlugin", bad_so);
            STRATUM_EXPECT_FALSE(bad_reload.has_value());
            STRATUM_EXPECT_EQ(bad_reload.error().code, ErrorCode::ValidationError);

            // Verify previous valid SamplePlugin was restored and simulation keeps stepping cleanly!
            auto restored = sess.plugin_manager().find_plugin("SamplePlugin");
            STRATUM_EXPECT_TRUE(restored.has_value());
            if (restored) {
                STRATUM_EXPECT_EQ(restored->source_path, fs::path(STRATUM_SAMPLE_PLUGIN_PATH));
            }
            STRATUM_EXPECT_TRUE(sess.step_frame_simulation(1.0f / 60.0f).has_value());

            sess.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_empty_save_and_checkpoint_reset_stateful_plugin) {
    {
        TempDir tmp("r2_plugin_reset");
        const fs::path plug_cpp = tmp.path / "stateful_reset_plugin.cpp";
        {
            std::ofstream ofs(plug_cpp);
            ofs << R"cpp(
#include "stratum/plugin/plugin_abi.hpp"
#include <cstdint>
#include <cstring>
namespace {
struct St { uint64_t ticks = 0ULL; };
St g_st{};
void fixed_sys(const StratumPluginSystemContext*, void* ud) {
    static_cast<St*>(ud)->ticks += 1ULL;
}
void reset_fn(void* ud) {
    static_cast<St*>(ud)->ticks = 0ULL;
}
uint64_t hash_fn(void* ud) {
    return 0x9E3779B97F4A7C15ULL ^ (static_cast<St*>(ud)->ticks * 0xBF58476D1CE4E5B9ULL);
}
int32_t save_fn(uint8_t* out_buf, size_t cap, size_t* out_size, void* ud) {
    if (!out_size) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    *out_size = sizeof(uint64_t);
    if (!out_buf) return STRATUM_PLUGIN_OK;
    if (cap < sizeof(uint64_t)) return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;
    std::memcpy(out_buf, &static_cast<St*>(ud)->ticks, sizeof(uint64_t));
    return STRATUM_PLUGIN_OK;
}
int32_t load_fn(const uint8_t* data, size_t size, void* ud) {
    if (!data || size != sizeof(uint64_t)) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    std::memcpy(&static_cast<St*>(ud)->ticks, data, sizeof(uint64_t));
    return STRATUM_PLUGIN_OK;
}
int32_t on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    g_st.ticks = 0ULL;
    if (!host || !host->register_system || !host->register_state_hooks) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    if (host->register_system(ctx, "r2_tick_inc", STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &fixed_sys, &g_st) != STRATUM_PLUGIN_OK) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    StratumPluginStateHooksDesc sh{};
    sh.struct_size = static_cast<uint32_t>(sizeof(sh));
    sh.reset_state = &reset_fn;
    sh.compute_state_hash = &hash_fn;
    sh.serialize_state = &save_fn;
    sh.deserialize_state = &load_fn;
    sh.user_data = &g_st;
    return host->register_state_hooks(ctx, &sh);
}
void on_unload(StratumPluginContext*) { g_st.ticks = 0ULL; }
const StratumPluginDesc kDesc{
    STRATUM_PLUGIN_API_VERSION, "Rank2StatefulReset", "1.0.0", &on_load, &on_unload
};
}
extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);
extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kDesc;
}
)cpp";
        }
        const fs::path plug_so = tmp.path / ("libr2_stateful" + std::string(core::os_shared_library_extension()));
        std::string comp_out;
        if (compile_test_plugin_shared_lib(plug_cpp, plug_so, tmp.path, comp_out)) {
            runtime::SimulationSession sess;
            runtime::SimulationSessionConfig cfg{};
            cfg.headless_audio = true;
            cfg.enable_audio = false;
            STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
            scene::SceneDocument doc{};
            doc.name = "Rank2PluginResetScene";
            STRATUM_EXPECT_TRUE(sess.load_scene_document(doc).has_value());
            STRATUM_EXPECT_TRUE(sess.load_plugin(plug_so).has_value());

            const uint64_t initial_hash = sess.plugin_manager().compute_plugins_state_hash();
            auto base_save_res = sess.capture_save_data();
            STRATUM_EXPECT_TRUE(base_save_res.has_value());
            scene::SaveGameData empty_plug_save = std::move(*base_save_res);
            empty_plug_save.plugin_states.clear();

            // Step 5 fixed ticks so plugin state mutates
            for (int i = 0; i < 5; ++i) {
                STRATUM_EXPECT_TRUE(sess.step_frame_simulation(1.0f / 60.0f).has_value());
            }
            STRATUM_EXPECT_NE(sess.plugin_manager().compute_plugins_state_hash(), initial_hash);

            // Applying a save with empty plugin_states MUST invoke reset_state() on loaded plugins!
            STRATUM_EXPECT_TRUE(sess.apply_save_data(empty_plug_save).has_value());
            STRATUM_EXPECT_EQ(sess.plugin_manager().compute_plugins_state_hash(), initial_hash);

            sess.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Plugin).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_plugin: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
