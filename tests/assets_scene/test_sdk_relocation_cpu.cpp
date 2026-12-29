#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::rhi;

namespace {

std::atomic<uint64_t> g_tmp_seq{0ULL};

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view tag) {
        const uint64_t id = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = core::os_temp_dir() /
            ("stratum_sdk_reloc_cpu_" + std::string(tag) + "_" +
             std::to_string(core::os_pid()) + "_" + std::to_string(id));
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
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void write_dummy_spv(const fs::path& p, uint32_t marker_word = 0x11223344u) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    const uint32_t words[6] = {
        0x07230203u, // SPIR-V magic
        0x00010300u, // SPIR-V 1.3
        0x000D000Bu, // generator
        16u,         // bound
        0u,          // schema
        marker_word  // distinct payload word to distinguish search priority winners
    };
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(words), static_cast<std::streamsize>(sizeof(words)));
}

std::string read_text_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string to_generic_slashes(std::string s) {
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    while (s.size() > 1u && s.back() == '/') {
        s.pop_back();
    }
    return s;
}

bool contains_path_token(std::string_view haystack, const fs::path& forbidden) {
    if (forbidden.empty()) return false;
    const std::string native = forbidden.string();
    const std::string generic = to_generic_slashes(native);
    if (!native.empty() && haystack.find(native) != std::string_view::npos) {
        return true;
    }
    if (!generic.empty() && haystack.find(generic) != std::string_view::npos) {
        return true;
    }
    return false;
}

fs::path find_installed_cmake_dir(const fs::path& sdk_root) {
    std::error_code ec;
    const fs::path lib_dir = sdk_root / "lib" / "cmake" / "Stratum";
    if (fs::exists(lib_dir / "StratumConfig.cmake", ec) && !ec) {
        return lib_dir;
    }
    const fs::path lib64_dir = sdk_root / "lib64" / "cmake" / "Stratum";
    if (fs::exists(lib64_dir / "StratumConfig.cmake", ec) && !ec) {
        return lib64_dir;
    }
    return lib_dir;
}

} // namespace

STRATUM_TEST(shader_discovery_priority_and_spirv_validation) {
    TempDirGuard tmp("shader_disc");

    const fs::path env_dir = tmp.path / "env_shaders";
    const fs::path exe_path = tmp.path / "app" / "bin" / "my_game";
    const fs::path exe_local_dir = tmp.path / "app" / "bin" / "shaders";
    const fs::path share_rel1_dir = tmp.path / "app" / "share" / "stratum" / "shaders";
    const fs::path nested_exe = tmp.path / "nested" / "sub" / "bin" / "tool";
    const fs::path share_rel2_dir = tmp.path / "nested" / "sub" / "share" / "stratum" / "shaders";
    const fs::path share_rel3_dir = tmp.path / "nested" / "share" / "stratum" / "shaders";
    const fs::path cwd_root = tmp.path / "work";
    const fs::path cwd_shaders = cwd_root / "shaders";
    const fs::path fallback_dir = tmp.path / "fallback_build_shaders";

    write_dummy_spv(env_dir / "pbr.vert.spv", 1u);
    write_dummy_spv(exe_local_dir / "pbr.vert.spv", 2u);
    write_dummy_spv(share_rel1_dir / "pbr.vert.spv", 3u);
    write_dummy_spv(share_rel3_dir / "pbr.vert.spv", 4u);
    write_dummy_spv(cwd_shaders / "pbr.vert.spv", 5u);
    write_dummy_spv(fallback_dir / "pbr.vert.spv", 6u);
    (void)share_rel2_dir;

    // 1. Priority 1: EnvOverride wins over everything else
    {
        ShaderDiscoveryOptions opts{};
        opts.executable_path = exe_path;
        opts.working_dir = cwd_root;
        opts.use_env_override = true;
        opts.env_shader_dir_override = env_dir.string();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::EnvOverride);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ(words->size(), 6u);
        STRATUM_EXPECT_EQ((*words)[5], 1u);
    }

    // 2. Non-existent EnvOverride falls through cleanly to Priority 2a: ExecutableLocal (<exe_dir>/shaders)
    {
        ShaderDiscoveryOptions opts{};
        opts.executable_path = exe_path;
        opts.working_dir = cwd_root;
        opts.use_env_override = true;
        opts.env_shader_dir_override = (tmp.path / "does_not_exist").string();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::ExecutableLocal);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ((*words)[5], 2u);
    }

    // 3. Priority 2b: InstallShareRelative (<exe_dir>/../share/stratum/shaders)
    {
        std::error_code ec;
        fs::remove_all(exe_local_dir, ec);

        ShaderDiscoveryOptions opts{};
        opts.executable_path = exe_path;
        opts.working_dir = cwd_root;
        opts.use_env_override = true;
        opts.env_shader_dir_override.clear();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::InstallShareRelative);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ((*words)[5], 3u);
    }

    // 4. Priority 2c: InstallShareRelative (<exe_dir>/../../share/stratum/shaders)
    {
        ShaderDiscoveryOptions opts{};
        opts.executable_path = nested_exe;
        opts.working_dir = cwd_root;
        opts.use_env_override = true;
        opts.env_shader_dir_override.clear();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::InstallShareRelative);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ((*words)[5], 4u);
    }

    // 5. Priority 3: WorkingDirRelative (<cwd>/shaders)
    {
        ShaderDiscoveryOptions opts{};
        opts.executable_path = tmp.path / "empty_bin" / "tool";
        opts.working_dir = cwd_root;
        opts.use_env_override = true;
        opts.env_shader_dir_override.clear();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::WorkingDirRelative);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ((*words)[5], 5u);
    }

    // 6. Priority 4: BuildTreeFallback ONLY when priorities 1..3 do not match
    {
        ShaderDiscoveryOptions opts{};
        opts.executable_path = tmp.path / "empty_bin" / "tool";
        opts.working_dir = tmp.path / "empty_cwd";
        opts.use_env_override = true;
        opts.env_shader_dir_override.clear();
        opts.fallback_dir = fallback_dir;

        const ShaderDirResolution r = resolve_shader_directory(opts);
        STRATUM_EXPECT_EQ(r.source, ShaderSearchSource::BuildTreeFallback);
        auto words = load_runtime_shader_spirv("pbr.vert.spv", opts);
        STRATUM_EXPECT_TRUE(words.has_value());
        STRATUM_EXPECT_EQ((*words)[5], 6u);
    }

    // 7. Negative SPIR-V binary checks: bad magic, truncated, misaligned, missing
    {
        const fs::path bad_magic = tmp.path / "bad_magic.spv";
        const uint32_t bad_words[5] = {0xDEADBEEFu, 0u, 0u, 0u, 0u};
        std::ofstream ofs(bad_magic, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(bad_words), static_cast<std::streamsize>(sizeof(bad_words)));
        ofs.close();
        auto r1 = load_spirv_binary(bad_magic);
        STRATUM_EXPECT_FALSE(r1.has_value());
        STRATUM_EXPECT_EQ(r1.error().code, ErrorCode::ParseError);

        const fs::path trunc_spv = tmp.path / "trunc.spv";
        write_text_file(trunc_spv, "short");
        auto r2 = load_spirv_binary(trunc_spv);
        STRATUM_EXPECT_FALSE(r2.has_value());
        STRATUM_EXPECT_EQ(r2.error().code, ErrorCode::ParseError);

        ShaderDiscoveryOptions opts{};
        opts.executable_path = tmp.path / "empty_bin" / "tool";
        opts.working_dir = tmp.path / "empty_cwd";
        opts.use_env_override = true;
        auto r3 = load_runtime_shader_spirv("nonexistent.spv", opts);
        STRATUM_EXPECT_FALSE(r3.has_value());
        STRATUM_EXPECT_EQ(r3.error().code, ErrorCode::NotFound);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(relocated_cpu_sdk_install_move_cmake_audit_and_external_consumer) {
    TempDirGuard tmp("cpu_sdk");

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) {
        return;
    }

    const fs::path src_dir(STRATUM_TEST_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_TEST_BINARY_DIR);
    const fs::path sdk_orig = tmp.path / "sdk_orig";
    const fs::path sdk_moved = tmp.path / "sdk_moved";

    // 1. Install the built SDK into sdk_orig
    {
        std::vector<std::string> install_args = {
            "--install", bin_dir.string(),
            "--prefix", sdk_orig.string()
        };
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            install_args.push_back("--config");
            install_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string inst_out;
        auto inst_rc = core::os_run_process(cmake_exe, install_args, &inst_out);
        if (!inst_rc.has_value() || *inst_rc != 0) {
            std::fprintf(stderr, "cmake --install failed (rc=%d):\n%s\n",
                         inst_rc.has_value() ? *inst_rc : -1, inst_out.c_str());
        }
        STRATUM_EXPECT_TRUE(inst_rc.has_value() && *inst_rc == 0);
    }

    // 2. Relocate (rename/move) sdk_orig -> sdk_moved so original prefix no longer exists!
    {
        std::error_code ec;
        fs::rename(sdk_orig, sdk_moved, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());
        STRATUM_EXPECT_FALSE(fs::exists(sdk_orig, ec));
        STRATUM_EXPECT_TRUE(fs::exists(sdk_moved, ec));
    }

    // 3. Audit EVERY installed .cmake file for ZERO hardcoded source/build/sdk_orig paths!
    const fs::path cmake_dir = find_installed_cmake_dir(sdk_moved);
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(cmake_dir, ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cmake_dir / "StratumConfig.cmake", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cmake_dir / "StratumConfigVersion.cmake", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cmake_dir / "StratumTargets.cmake", ec));

        size_t cmake_file_count = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(cmake_dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cmake") {
                continue;
            }
            ++cmake_file_count;
            const std::string content = read_text_file(entry.path());
            const bool has_src = contains_path_token(content, src_dir);
            const bool has_bin = contains_path_token(content, bin_dir);
            const bool has_orig = contains_path_token(content, sdk_orig) ||
                                  content.find("sdk_orig") != std::string::npos;
            if (has_src || has_bin || has_orig) {
                std::fprintf(stderr,
                             "Relocation leak detected in %s (has_src=%d, has_bin=%d, has_orig=%d)\n",
                             entry.path().string().c_str(),
                             has_src ? 1 : 0, has_bin ? 1 : 0, has_orig ? 1 : 0);
            }
            STRATUM_EXPECT_FALSE(has_src);
            STRATUM_EXPECT_FALSE(has_bin);
            STRATUM_EXPECT_FALSE(has_orig);
        }
        STRATUM_EXPECT_TRUE(cmake_file_count >= 3u);

        // Verify public headers installed under include/stratum/
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "core" / "os.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "rhi" / "shader_paths.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "plugin" / "plugin_abi.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "runtime" / "simulation_session.hpp", ec));

        // Verify StratumConfig.cmake propagates RHI backend configuration variables
        const std::string cfg_txt = read_text_file(cmake_dir / "StratumConfig.cmake");
        STRATUM_EXPECT_TRUE(cfg_txt.find("STRATUM_ENABLE_D3D12") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("STRATUM_ENABLE_METAL") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("STRATUM_SANITIZER") != std::string::npos);

#if defined(__APPLE__)
        const fs::path installed_cli = sdk_moved / "bin" / "stratum";
        if (fs::is_regular_file(installed_cli, ec) && !ec) {
            const fs::path otool_exe = core::os_find_executable("otool");
            STRATUM_EXPECT_FALSE(otool_exe.empty());
            if (!otool_exe.empty()) {
                std::string ot_out;
                auto rc = core::os_run_process(otool_exe, {"-L", installed_cli.string()}, &ot_out);
                STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
                STRATUM_EXPECT_FALSE(contains_path_token(ot_out, src_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_out, bin_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_out, sdk_orig));
            }
        }
#endif
    }

    // 4. Generate a standalone external C++23 consumer (Stratum::Engine) + external plugin (Stratum::PluginAPI)
    const fs::path ext_src = tmp.path / "ext_consumer_src";
    const fs::path ext_build = tmp.path / "ext_consumer_build";
    const fs::path isolated_cwd = tmp.path / "isolated_cwd";
    {
        std::error_code ec;
        fs::create_directories(ext_src, ec);
        fs::create_directories(isolated_cwd, ec);
    }

    write_text_file(ext_src / "CMakeLists.txt", R"cmake(cmake_minimum_required(VERSION 3.25)
project(StratumRelocConsumer VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Stratum CONFIG REQUIRED)

if(NOT TARGET Stratum::Engine)
    message(FATAL_ERROR "Missing Stratum::Engine target from relocated SDK")
endif()
if(NOT TARGET Stratum::PluginAPI)
    message(FATAL_ERROR "Missing Stratum::PluginAPI target from relocated SDK")
endif()

add_library(ext_reloc_plugin SHARED ext_plugin.cpp)
target_link_libraries(ext_reloc_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(ext_reloc_plugin PRIVATE cxx_std_23)

add_executable(ext_reloc_app ext_app.cpp)
target_link_libraries(ext_reloc_app PRIVATE Stratum::Engine)
target_compile_features(ext_reloc_app PRIVATE cxx_std_23)
target_compile_definitions(ext_reloc_app PRIVATE
    EXT_PLUGIN_FILENAME="$<TARGET_FILE_NAME:ext_reloc_plugin>"
)

if(MSVC)
    target_compile_options(ext_reloc_plugin PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
    target_compile_options(ext_reloc_app PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
    target_compile_definitions(ext_reloc_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(ext_reloc_app PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(ext_reloc_plugin PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(ext_reloc_app PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_dependencies(ext_reloc_app ext_reloc_plugin)
add_custom_command(TARGET ext_reloc_app POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:ext_reloc_app>/plugins"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:ext_reloc_plugin>"
        "$<TARGET_FILE_DIR:ext_reloc_app>/plugins/$<TARGET_FILE_NAME:ext_reloc_plugin>"
)
)cmake");

    write_text_file(ext_src / "ext_plugin.cpp", R"cpp(#include "stratum/plugin/plugin_abi.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

namespace {

struct RelocPluginState {
    const StratumPluginHost* host = nullptr;
    std::atomic<uint64_t> ticks{0ULL};
};

RelocPluginState* g_state = nullptr;

void on_fixed(const StratumPluginSystemContext* /*ctx*/, void* user_data) {
    if (auto* st = static_cast<RelocPluginState*>(user_data)) {
        st->ticks.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

int32_t on_mcp_ping(StratumPluginMcpCallContext* call_ctx, void* user_data) {
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap < 32u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const auto* st = static_cast<const RelocPluginState*>(user_data);
    const unsigned long long ticks = st ? static_cast<unsigned long long>(st->ticks.load(std::memory_order_relaxed)) : 0ULL;
    const int n = std::snprintf(call_ctx->out_json, call_ctx->out_json_cap,
                                "{\"pong\":true,\"ticks\":%llu}", ticks);
    if (n < 0 || static_cast<size_t>(n) >= call_ctx->out_json_cap) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    if (call_ctx->out_json_len) {
        *call_ctx->out_json_len = static_cast<size_t>(n);
    }
    return STRATUM_PLUGIN_OK;
}

int32_t on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    void* mem = host->alloc(ctx, sizeof(RelocPluginState), alignof(RelocPluginState));
    if (!mem) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    auto* st = new (mem) RelocPluginState{};
    st->host = host;
    g_state = st;

    if (host->register_system(ctx, "reloc_fixed_counter", STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &on_fixed, st) != STRATUM_PLUGIN_OK ||
        host->register_mcp_tool(ctx, "reloc.ping", "Relocated plugin health check", "{}", &on_mcp_ping, st) != STRATUM_PLUGIN_OK) {
        st->~RelocPluginState();
        host->free(ctx, mem, sizeof(RelocPluginState));
        g_state = nullptr;
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    return STRATUM_PLUGIN_OK;
}

void on_unload(StratumPluginContext* ctx) {
    if (!g_state) {
        return;
    }
    const StratumPluginHost* host = g_state->host;
    RelocPluginState* doomed = g_state;
    g_state = nullptr;
    if (host && host->free) {
        doomed->~RelocPluginState();
        host->free(ctx, doomed, sizeof(RelocPluginState));
    }
}

const StratumPluginDesc kDesc{
    STRATUM_PLUGIN_API_VERSION,
    "ExtRelocPlugin",
    "1.0.0",
    &on_load,
    &on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kDesc;
}
)cpp");

    write_text_file(ext_src / "ext_app.cpp", R"cpp(#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/scene_builder.hpp"

#include <cstdio>
#include <filesystem>
#include <string>

int main() {
    using namespace stratum;
    {
        const std::filesystem::path exe = core::os_executable_path();
        if (exe.empty()) {
            std::fprintf(stderr, "os_executable_path() returned empty\n");
            return 1;
        }
        const std::filesystem::path plugin_path = exe.parent_path() / "plugins" / EXT_PLUGIN_FILENAME;
        if (!std::filesystem::exists(plugin_path)) {
            std::fprintf(stderr, "Plugin not found at %s\n", plugin_path.string().c_str());
            return 2;
        }

        auto doc = scene::SceneBuilder("RelocCpuDemo")
            .settings({0.0f, -9.81f, 0.0f}, {0.1f, 0.1f, 0.12f})
            .camera("Cam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.5f, 0.0f}, 60.0f, 0.1f, 100.0f, true)
            .entity("Box")
                .pos(0.0f, 2.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.8f, 0.4f, 0.2f}, 0.5f, 0.0f)
                .box_physics(ecs::BodyType::Dynamic, 1.0f, {0.5f, 0.5f, 0.5f}, 0.2f, 0.5f)
            .build();
        if (!doc) {
            std::fprintf(stderr, "SceneBuilder failed: %s\n", doc.error().message.c_str());
            return 3;
        }

        runtime::SimulationSessionConfig cfg{};
        cfg.enable_audio = false;
        cfg.enable_job_system = false;
        cfg.plugin_paths.push_back(plugin_path);

        runtime::SimulationSession session;
        if (auto st = session.init(cfg); !st) {
            std::fprintf(stderr, "SimulationSession::init failed: %s\n", st.error().message.c_str());
            return 4;
        }
        if (auto st = session.load_scene_document(*doc); !st) {
            std::fprintf(stderr, "load_scene_document failed: %s\n", st.error().message.c_str());
            session.shutdown();
            return 5;
        }

        if (auto st = session.step_exact_ticks(10u); !st) {
            std::fprintf(stderr, "step_exact_ticks failed: %s\n", st.error().message.c_str());
            session.shutdown();
            return 5;
        }

        if (!session.plugin_manager().has_mcp_tool("reloc.ping")) {
            std::fprintf(stderr, "Expected reloc.ping MCP tool from external plugin\n");
            session.shutdown();
            return 6;
        }
        auto ping = session.plugin_manager().call_mcp_tool("reloc.ping", scene::JsonValue::make_object());
        if (!ping.has_value()) {
            std::fprintf(stderr, "reloc.ping failed: %s\n", ping.error().message.c_str());
            session.shutdown();
            return 7;
        }
        const auto* ticks_val = ping->find("ticks");
        if (!ticks_val || !ticks_val->is_number() || static_cast<int>(ticks_val->number_val) != 10) {
            std::fprintf(stderr, "Unexpected reloc.ping ticks count\n");
            session.shutdown();
            return 8;
        }

        const rhi::ShaderDirResolution sres = rhi::resolve_shader_directory();
        (void)sres;

        session.shutdown();
    }

    const uint64_t live = MemoryTracker::total_live_bytes();
    if (live != 0ULL) {
        std::fprintf(stderr, "Memory leak detected: live_bytes=%llu\n",
                     static_cast<unsigned long long>(live));
        return 9;
    }
    std::printf("EXT_RELOC_CPU_PASS live_bytes=0\n");
    return 0;
}
)cpp");

    // 5. Configure external consumer STRICTLY against relocated -DStratum_DIR=<sdk_moved>/.../cmake/Stratum
    {
        std::vector<std::string> cfg_args = {
            "-S", ext_src.string(),
            "-B", ext_build.string(),
            "-DStratum_DIR=" + cmake_dir.string()
        };
#if defined(STRATUM_TEST_CMAKE_GENERATOR)
        if constexpr (!std::string_view(STRATUM_TEST_CMAKE_GENERATOR).empty()) {
            cfg_args.push_back("-G");
            cfg_args.emplace_back(STRATUM_TEST_CMAKE_GENERATOR);
        }
#endif
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            cfg_args.push_back(std::string("-DCMAKE_BUILD_TYPE=") + STRATUM_TEST_BUILD_CONFIG);
        } else {
            cfg_args.push_back("-DCMAKE_BUILD_TYPE=Release");
        }
#else
        cfg_args.push_back("-DCMAKE_BUILD_TYPE=Release");
#endif
#if defined(STRATUM_CXX_COMPILER)
        if constexpr (!std::string_view(STRATUM_CXX_COMPILER).empty()) {
            cfg_args.push_back(std::string("-DCMAKE_CXX_COMPILER=") + STRATUM_CXX_COMPILER);
        }
#endif
        std::string cfg_out;
        auto cfg_rc = core::os_run_process(cmake_exe, cfg_args, &cfg_out, isolated_cwd);
        if (!cfg_rc.has_value() || *cfg_rc != 0) {
            std::fprintf(stderr, "External consumer cmake configure failed (rc=%d):\n%s\n",
                         cfg_rc.has_value() ? *cfg_rc : -1, cfg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(cfg_rc.has_value() && *cfg_rc == 0);
    }

    // 6. Build external consumer
    {
        std::vector<std::string> bld_args = {"--build", ext_build.string()};
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            bld_args.push_back("--config");
            bld_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string bld_out;
        auto bld_rc = core::os_run_process(cmake_exe, bld_args, &bld_out, isolated_cwd);
        if (!bld_rc.has_value() || *bld_rc != 0) {
            std::fprintf(stderr, "External consumer cmake build failed (rc=%d):\n%s\n",
                         bld_rc.has_value() ? *bld_rc : -1, bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
    }

    // 7. Execute external consumer from isolated unrelated working directory
    {
        const std::string exe_name =
            std::string("ext_reloc_app") + std::string(core::os_executable_extension());
        fs::path app_exe = ext_build / exe_name;
        std::error_code ec;
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if (!fs::exists(app_exe, ec) && !std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            app_exe = ext_build / STRATUM_TEST_BUILD_CONFIG / exe_name;
        }
#endif
        STRATUM_EXPECT_TRUE(fs::is_regular_file(app_exe, ec));

        std::string run_out;
        auto run_rc = core::os_run_process(app_exe, {}, &run_out, isolated_cwd);
        if (!run_rc.has_value() || *run_rc != 0) {
            std::fprintf(stderr, "External relocated app failed (rc=%d):\n%s\n",
                         run_rc.has_value() ? *run_rc : -1, run_out.c_str());
        }
        STRATUM_EXPECT_TRUE(run_rc.has_value() && *run_rc == 0);
        STRATUM_EXPECT_TRUE(run_out.find("EXT_RELOC_CPU_PASS") != std::string::npos);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
