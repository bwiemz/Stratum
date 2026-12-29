#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

std::atomic<uint64_t> g_tmp_seq{0ULL};

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view tag) {
        const uint64_t id = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = core::os_temp_dir() /
            ("stratum_sdk_reloc_gpu_" + std::string(tag) + "_" +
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

struct ScopedUnsetEnv {
    std::string name;
    std::optional<std::string> previous;

    explicit ScopedUnsetEnv(std::string env_name) : name(std::move(env_name)) {
        if (const char* val = std::getenv(name.c_str()); val != nullptr) {
            previous = std::string(val);
        }
#if defined(_WIN32)
        (void)::_putenv_s(name.c_str(), "");
#else
        (void)::unsetenv(name.c_str());
#endif
    }

    ~ScopedUnsetEnv() {
        if (previous.has_value()) {
#if defined(_WIN32)
            (void)::_putenv_s(name.c_str(), previous->c_str());
#else
            (void)::setenv(name.c_str(), previous->c_str(), 1);
#endif
        }
    }
};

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

STRATUM_TEST(relocated_full_gpu_sdk_install_move_cli_and_aether_citadel_e2e) {
    TempDirGuard tmp("full_sdk");
    ScopedUnsetEnv clear_shader_env("STRATUM_SHADER_DIR");

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) {
        return;
    }

    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_BINARY_DIR);
    const fs::path sdk_orig = tmp.path / "sdk_orig";
    const fs::path sdk_moved = tmp.path / "sdk_moved";
    const fs::path isolated_cwd = core::os_temp_dir();

    // 1. Install complete GPU SDK to sdk_orig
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

    // 2. Relocate (rename/move) sdk_orig -> sdk_moved
    {
        std::error_code ec;
        fs::rename(sdk_orig, sdk_moved, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());
        STRATUM_EXPECT_FALSE(fs::exists(sdk_orig, ec));
        STRATUM_EXPECT_TRUE(fs::exists(sdk_moved, ec));
    }

    // 3. Audit ALL installed .cmake files for ZERO source/build/sdk_orig references
    const fs::path cmake_dir = find_installed_cmake_dir(sdk_moved);
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(cmake_dir, ec));
        size_t cmake_files = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(cmake_dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cmake") {
                continue;
            }
            ++cmake_files;
            const std::string content = read_text_file(entry.path());
            const bool has_src = contains_path_token(content, src_dir);
            const bool has_bin = contains_path_token(content, bin_dir);
            const bool has_orig = contains_path_token(content, sdk_orig) ||
                                  content.find("sdk_orig") != std::string::npos;
            if (has_src || has_bin || has_orig) {
                std::fprintf(stderr,
                             "Hardcoded path leak in %s (src=%d bin=%d orig=%d)\n",
                             entry.path().string().c_str(),
                             has_src ? 1 : 0, has_bin ? 1 : 0, has_orig ? 1 : 0);
            }
            STRATUM_EXPECT_FALSE(has_src);
            STRATUM_EXPECT_FALSE(has_bin);
            STRATUM_EXPECT_FALSE(has_orig);
        }
        STRATUM_EXPECT_TRUE(cmake_files >= 3u);
    }

    // 4. Audit installed compiled SPIR-V shaders under share/stratum/shaders/
    const fs::path installed_shader_dir = sdk_moved / "share" / "stratum" / "shaders";
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(installed_shader_dir, ec));
        size_t spv_count = 0u;
        for (const auto& entry : fs::directory_iterator(installed_shader_dir, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".spv") {
                ++spv_count;
            }
        }
        STRATUM_EXPECT_TRUE(spv_count >= 70u);
        for (const char* req : {
                 "pbr.vert.spv", "pbr.frag.spv", "tonemap.comp.spv", "cull.comp.spv",
                 "skinning.comp.spv", "runtime_ui.vert.spv", "editor_ui.vert.spv"}) {
            const fs::path p = installed_shader_dir / req;
            STRATUM_EXPECT_TRUE(fs::is_regular_file(p, ec));
            auto loaded = rhi::load_spirv_binary(p);
            STRATUM_EXPECT_TRUE(loaded.has_value());
        }
    }

    // 5. Audit installed executables & RPATH cleanliness, then run relocated `bin/stratum info --backends --json` from /tmp
    const std::string exe_ext(core::os_executable_extension());
    const fs::path reloc_cli = sdk_moved / "bin" / ("stratum" + exe_ext);
    const fs::path reloc_bench = sdk_moved / "bin" / ("stratum_bench" + exe_ext);
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_regular_file(reloc_cli, ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(reloc_bench, ec));

#if defined(__APPLE__)
        const fs::path otool_exe = core::os_find_executable("otool");
        STRATUM_EXPECT_FALSE(otool_exe.empty());
        if (!otool_exe.empty()) {
            for (const fs::path& bin : {reloc_cli, reloc_bench}) {
                std::string ot_l_out;
                auto rc_l = core::os_run_process(otool_exe, {"-L", bin.string()}, &ot_l_out);
                STRATUM_EXPECT_TRUE(rc_l.has_value() && *rc_l == 0);
                STRATUM_EXPECT_FALSE(contains_path_token(ot_l_out, src_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_l_out, bin_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_l_out, sdk_orig));

                std::string ot_cmds_out;
                auto rc_cmds = core::os_run_process(otool_exe, {"-l", bin.string()}, &ot_cmds_out);
                STRATUM_EXPECT_TRUE(rc_cmds.has_value() && *rc_cmds == 0);
                STRATUM_EXPECT_FALSE(contains_path_token(ot_cmds_out, src_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_cmds_out, bin_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(ot_cmds_out, sdk_orig));
                // Verify LC_RPATH entries use relocatable @executable_path or @loader_path
                std::istringstream iss(ot_cmds_out);
                std::string line;
                bool in_rpath = false;
                while (std::getline(iss, line)) {
                    if (line.find("cmd LC_RPATH") != std::string::npos) {
                        in_rpath = true;
                        continue;
                    }
                    if (in_rpath) {
                        const size_t ppos = line.find("path ");
                        if (ppos != std::string::npos) {
                            const size_t start = ppos + 5u;
                            const size_t end = line.find(" (offset", start);
                            const std::string rp = line.substr(
                                start, (end == std::string::npos) ? std::string::npos : (end - start));
                            STRATUM_EXPECT_TRUE(
                                rp.starts_with("@executable_path") || rp.starts_with("@loader_path"));
                            in_rpath = false;
                        } else if (line.find("Load command") != std::string::npos) {
                            in_rpath = false;
                        }
                    }
                }
            }
        }
#elif !defined(_WIN32)
        const fs::path readelf_exe = core::os_find_executable("readelf");
        if (!readelf_exe.empty()) {
            for (const fs::path& bin : {reloc_cli, reloc_bench}) {
                std::string elf_out;
                auto rc = core::os_run_process(readelf_exe, {"-d", bin.string()}, &elf_out);
                STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
                STRATUM_EXPECT_FALSE(contains_path_token(elf_out, src_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(elf_out, bin_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(elf_out, sdk_orig));
            }
        }
#endif

        std::string info_out;
        auto info_rc = core::os_run_process(
            reloc_cli, {"info", "--backends", "--json"}, &info_out, isolated_cwd);
        if (!info_rc.has_value() || *info_rc != 0) {
            std::fprintf(stderr, "Relocated stratum info failed (rc=%d):\n%s\n",
                         info_rc.has_value() ? *info_rc : -1, info_out.c_str());
        }
        STRATUM_EXPECT_TRUE(info_rc.has_value() && *info_rc == 0);

        // os_run_process captures combined stdout+stderr; Stratum logs go to stderr while JSON goes to stdout.
        std::string_view json_slice(info_out);
        if (const size_t pos = json_slice.find('{'); pos != std::string_view::npos) {
            json_slice = json_slice.substr(pos);
        }
        auto parsed = scene::parse_json(json_slice);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed.has_value()) {
            const auto* live = parsed->find("live_bytes");
            STRATUM_EXPECT_TRUE(live && live->is_number() && live->number_val == 0.0);
            const auto* auto_be = parsed->find("auto_backend");
            STRATUM_EXPECT_TRUE(auto_be && auto_be->is_string() && !auto_be->string_val.empty());
            const auto* backends = parsed->find("backends");
            STRATUM_EXPECT_TRUE(backends && backends->is_array() && !backends->array_val.empty());
            const auto* ssrc = parsed->find("shader_dir_source");
            STRATUM_EXPECT_TRUE(ssrc && ssrc->is_string() && ssrc->string_val == "install_share_relative");
            const auto* sdir = parsed->find("shader_dir");
            STRATUM_EXPECT_TRUE(sdir && sdir->is_string() && !sdir->string_val.empty());
            if (sdir && sdir->is_string()) {
                STRATUM_EXPECT_TRUE(contains_path_token(sdir->string_val, sdk_moved));
                STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, bin_dir));
                STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, sdk_orig));
            }
        }
    }

    // 6. Copy samples/aether_citadel to isolated temp dir & build STRICTLY against relocated SDK
    const fs::path ext_aether_src = tmp.path / "ext_aether_src";
    const fs::path ext_aether_build = tmp.path / "ext_aether_build";
    {
        std::error_code ec;
        fs::copy(src_dir / "samples" / "aether_citadel", ext_aether_src,
                 fs::copy_options::recursive, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());

        std::vector<std::string> cfg_args = {
            "-S", ext_aether_src.string(),
            "-B", ext_aether_build.string(),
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
            std::fprintf(stderr, "Relocated Aether Citadel configure failed (rc=%d):\n%s\n",
                         cfg_rc.has_value() ? *cfg_rc : -1, cfg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(cfg_rc.has_value() && *cfg_rc == 0);

        std::vector<std::string> bld_args = {"--build", ext_aether_build.string()};
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            bld_args.push_back("--config");
            bld_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string bld_out;
        auto bld_rc = core::os_run_process(cmake_exe, bld_args, &bld_out, isolated_cwd);
        if (!bld_rc.has_value() || *bld_rc != 0) {
            std::fprintf(stderr, "Relocated Aether Citadel build failed (rc=%d):\n%s\n",
                         bld_rc.has_value() ? *bld_rc : -1, bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
    }

    // 7. Verify shaders staged next to external aether_citadel from relocated Stratum_SHADER_DIR
    fs::path game_exe = ext_aether_build / ("aether_citadel" + exe_ext);
    {
        std::error_code ec;
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if (!fs::exists(game_exe, ec) && !std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            game_exe = ext_aether_build / STRATUM_TEST_BUILD_CONFIG / ("aether_citadel" + exe_ext);
        }
#endif
        STRATUM_EXPECT_TRUE(fs::is_regular_file(game_exe, ec));
        const fs::path staged_shaders = game_exe.parent_path() / "shaders";
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "pbr.vert.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "pbr.frag.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "tonemap.comp.spv", ec));
    }

    // 8. Execute external Aether Citadel from /tmp with STRATUM_SHADER_DIR unset!
    {
        const fs::path report_path = tmp.path / "aether_reloc_report.json";
        std::string game_out;
        auto game_rc = core::os_run_process(
            game_exe,
            {
                "--headless",
                "--sim-ticks", "180",
                "--width", "640",
                "--height", "360",
                "--verify-completion",
                "--verify-save-reload",
                "--verify-pause-menu",
                "--json-report", report_path.string()
            },
            &game_out,
            isolated_cwd);
        if (!game_rc.has_value() || *game_rc != 0) {
            std::fprintf(stderr, "Relocated Aether Citadel execution failed (rc=%d):\n%s\n",
                         game_rc.has_value() ? *game_rc : -1, game_out.c_str());
        }
        STRATUM_EXPECT_TRUE(game_rc.has_value() && *game_rc == 0);
        STRATUM_EXPECT_TRUE(game_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("relics=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("completion_verified=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(game_out.find("live_bytes=0") != std::string::npos);

        auto rep = scene::parse_json(read_text_file(report_path));
        STRATUM_EXPECT_TRUE(rep.has_value());
        if (rep.has_value()) {
            const auto* passed = rep->find("passed");
            const auto* live = rep->find("live_bytes");
            const auto* backend = rep->find("backend");
            const auto* metrics = rep->find("metrics");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            STRATUM_EXPECT_TRUE(live && live->is_number() && live->number_val == 0.0);
            STRATUM_EXPECT_TRUE(metrics && metrics->is_object());
            if (metrics && metrics->is_object() && backend && backend->is_string() &&
                backend->string_val == "vulkan") {
                const auto* ssrc = metrics->find("shader_dir_source");
                const auto* sdir = metrics->find("shader_dir");
                const auto* ext_loaded = metrics->find("external_shaders_loaded");
                STRATUM_EXPECT_TRUE(ssrc && ssrc->is_string() && ssrc->string_val == "executable_local");
                STRATUM_EXPECT_TRUE(ext_loaded && ext_loaded->is_number() && ext_loaded->number_val >= 15.0);
                STRATUM_EXPECT_TRUE(sdir && sdir->is_string() &&
                                    contains_path_token(sdir->string_val, ext_aether_build));
                if (sdir && sdir->is_string()) {
                    STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, bin_dir));
                    STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, sdk_orig));
                }
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
