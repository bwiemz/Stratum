#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

std::atomic<uint64_t> g_work_seq{0ULL};

// NVMe-backed work directory inside the build tree (never /tmp tmpfs), cleaned up on exit.
struct NvmeWorkDirGuard {
    fs::path path;
    explicit NvmeWorkDirGuard(std::string_view tag) {
        const uint64_t id = g_work_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = fs::path(STRATUM_TEST_BINARY_DIR) /
            ("_second_sdk_game_cpu_" + std::string(tag) + "_" +
             std::to_string(core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeWorkDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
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
    if (!native.empty() && haystack.find(native) != std::string_view::npos) return true;
    if (!generic.empty() && haystack.find(generic) != std::string_view::npos) return true;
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

void copy_tree_with_perms(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    fs::create_directories(dst, ec);
    for (const auto& entry : fs::recursive_directory_iterator(src, ec)) {
        if (ec) break;
        const fs::path rel = fs::relative(entry.path(), src, ec);
        const fs::path target = dst / rel;
        if (entry.is_directory(ec)) {
            fs::create_directories(target, ec);
        } else if (entry.is_regular_file(ec)) {
            if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
            fs::copy_file(entry.path(), target, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
            const fs::perms p = fs::status(entry.path(), ec).permissions();
            if (!ec) fs::permissions(target, p, fs::perm_options::replace, ec);
#endif
        }
    }
}

bool verify_nonblank_png(const fs::path& png_path, uint32_t expected_w, uint32_t expected_h) {
    auto tex = assets::load_png(png_path, true);
    if (!tex.has_value()) return false;
    if (tex->width != expected_w || tex->height != expected_h) return false;
    if (tex->rgba8.size() != static_cast<size_t>(expected_w) * expected_h * 4u) return false;
    std::unordered_set<uint32_t> unique_colors;
    for (size_t i = 0u; i < tex->rgba8.size(); i += 16u) {
        const uint32_t rgb = (static_cast<uint32_t>(tex->rgba8[i]) << 16u) |
                             (static_cast<uint32_t>(tex->rgba8[i + 1u]) << 8u) |
                             static_cast<uint32_t>(tex->rgba8[i + 2u]);
        unique_colors.insert(rgb);
        if (unique_colors.size() >= 16u) {
            return true;
        }
    }
    return unique_colors.size() >= 8u;
}

} // namespace

STRATUM_TEST(relocated_cpu_sdk_second_standalone_game_e2e) {
    NvmeWorkDirGuard work("e2e");

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) return;

    const fs::path src_dir(STRATUM_TEST_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_TEST_BINARY_DIR);
    const fs::path sdk_orig = work.path / "sdk_orig";
    const fs::path sdk_moved = work.path / "sdk_moved";
    const fs::path ext_src = work.path / "ext_solaris_src";
    const fs::path ext_build = work.path / "ext_solaris_build";
    const fs::path unrelated_cwd = work.path / "unrelated_cwd";
    {
        std::error_code ec;
        fs::create_directories(unrelated_cwd, ec);
    }

    // 1. Install SDK to sdk_orig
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
        std::string out;
        auto rc = core::os_run_process(cmake_exe, install_args, &out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "cmake --install failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
    }

    // 2. Relocate (mv) sdk_orig -> sdk_moved
    {
        std::error_code ec;
        fs::rename(sdk_orig, sdk_moved, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());
        STRATUM_EXPECT_FALSE(fs::exists(sdk_orig, ec));
        STRATUM_EXPECT_TRUE(fs::exists(sdk_moved, ec));
    }

    // 3. Audit relocated SDK CMake files & new SDK helpers (zero hardcoded paths!)
    const fs::path cmake_dir = find_installed_cmake_dir(sdk_moved);
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(cmake_dir, ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "runtime" / "engine_runtime.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "runtime" / "gameplay_debugger.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "network" / "impairment.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "network" / "scale_load_harness.hpp", ec));
        const fs::path installed_cli =
            sdk_moved / "bin" / (std::string("stratum") + std::string(core::os_executable_extension()));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(installed_cli, ec));

        size_t cmake_count = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(cmake_dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cmake") continue;
            ++cmake_count;
            const std::string content = read_text_file(entry.path());
            STRATUM_EXPECT_FALSE(contains_path_token(content, src_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(content, bin_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(content, sdk_orig));
            STRATUM_EXPECT_TRUE(content.find("sdk_orig") == std::string::npos);
        }
        STRATUM_EXPECT_TRUE(cmake_count >= 3u);

        const std::string cfg_txt = read_text_file(cmake_dir / "StratumConfig.cmake");
        STRATUM_EXPECT_TRUE(cfg_txt.find("Stratum_CLI_EXECUTABLE") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("Stratum::cli") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("stratum_stage_runtime_shaders") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("stratum_stage_plugin") != std::string::npos);
        STRATUM_EXPECT_TRUE(cfg_txt.find("stratum_generate_launchers") != std::string::npos);
    }

    // 4. Copy samples/solaris_vanguard to isolated dir, audit ZERO in-tree shortcuts, configure & build (-j2)
    {
        copy_tree_with_perms(src_dir / "samples" / "solaris_vanguard", ext_src);

        const std::string cm_txt = read_text_file(ext_src / "CMakeLists.txt");
        STRATUM_EXPECT_TRUE(cm_txt.find("find_package(Stratum CONFIG REQUIRED)") != std::string::npos);
        STRATUM_EXPECT_TRUE(cm_txt.find("add_subdirectory") == std::string::npos);
        STRATUM_EXPECT_TRUE(cm_txt.find("../..") == std::string::npos);
        STRATUM_EXPECT_TRUE(cm_txt.find("STRATUM_SOURCE_DIR") == std::string::npos);

        const std::string main_txt = read_text_file(ext_src / "src" / "main.cpp");
        STRATUM_EXPECT_TRUE(main_txt.find("../..") == std::string::npos);
        STRATUM_EXPECT_TRUE(main_txt.find("SOURCE_DIR") == std::string::npos);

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
        auto cfg_rc = core::os_run_process(cmake_exe, cfg_args, &cfg_out, unrelated_cwd);
        if (!cfg_rc.has_value() || *cfg_rc != 0) {
            std::fprintf(stderr, "Solaris Vanguard external configure failed (rc=%d):\n%s\n",
                         cfg_rc.has_value() ? *cfg_rc : -1, cfg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(cfg_rc.has_value() && *cfg_rc == 0);

        std::vector<std::string> bld_args = {"--build", ext_build.string(), "--parallel", "2"};
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            bld_args.push_back("--config");
            bld_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
        }
#endif
        std::string bld_out;
        auto bld_rc = core::os_run_process(cmake_exe, bld_args, &bld_out, unrelated_cwd);
        if (!bld_rc.has_value() || *bld_rc != 0) {
            std::fprintf(stderr, "Solaris Vanguard external build failed (rc=%d):\n%s\n",
                         bld_rc.has_value() ? *bld_rc : -1, bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
    }

    const std::string exe_name =
        std::string("solaris_vanguard") + std::string(core::os_executable_extension());
    fs::path game_exe = ext_build / exe_name;
    {
        std::error_code ec;
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if (!fs::exists(game_exe, ec) && !std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            game_exe = ext_build / STRATUM_TEST_BUILD_CONFIG / exe_name;
        }
#endif
        STRATUM_EXPECT_TRUE(fs::is_regular_file(game_exe, ec));
        const fs::path bin_root = game_exe.parent_path();
        STRATUM_EXPECT_TRUE(fs::is_directory(bin_root / "plugins", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "scenes" / "orbital_bastion.stscene", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.sh", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.command", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.bat", ec));

        // Verify portable launcher line endings, macOS run.command, and Windows run.bat contents
        {
            const std::string sh_txt = read_text_file(bin_root / "run.sh");
            const std::string cmd_txt = read_text_file(bin_root / "run.command");
            const std::string bat_txt = read_text_file(bin_root / "run.bat");
            STRATUM_EXPECT_TRUE(sh_txt.find("solaris_vanguard") != std::string::npos);
            STRATUM_EXPECT_TRUE(sh_txt.find('\r') == std::string::npos);
            STRATUM_EXPECT_TRUE(cmd_txt.find("solaris_vanguard") != std::string::npos);
            STRATUM_EXPECT_TRUE(cmd_txt.find('\r') == std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("solaris_vanguard.exe") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("exit /b %ERRORLEVEL%") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("\r\n") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("\r\r\n") == std::string::npos);
            bool bat_has_bare_lf = false;
            for (size_t bi = 0u; bi < bat_txt.size(); ++bi) {
                if (bat_txt[bi] == '\n' && (bi == 0u || bat_txt[bi - 1u] != '\r')) {
                    bat_has_bare_lf = true;
                    break;
                }
            }
            STRATUM_EXPECT_FALSE(bat_has_bare_lf);
#if !defined(_WIN32)
            const fs::perms sh_p = fs::status(bin_root / "run.sh", ec).permissions();
            const fs::perms cmd_p = fs::status(bin_root / "run.command", ec).permissions();
            STRATUM_EXPECT_TRUE((sh_p & fs::perms::owner_exec) != fs::perms::none);
            STRATUM_EXPECT_TRUE((cmd_p & fs::perms::owner_exec) != fs::perms::none);
#endif
        }

        // Exercise relocated Stratum::cli via the external project's custom target
        {
            std::vector<std::string> val_args = {
                "--build", ext_build.string(),
                "--target", "solaris_validate_scenes"
            };
#if defined(STRATUM_TEST_BUILD_CONFIG)
            if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
                val_args.push_back("--config");
                val_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
            }
#endif
            std::string val_out;
            auto val_rc = core::os_run_process(cmake_exe, val_args, &val_out, unrelated_cwd);
            if (!val_rc.has_value() || *val_rc != 0) {
                std::fprintf(stderr, "solaris_validate_scenes (Stratum::cli) failed (rc=%d):\n%s\n",
                             val_rc.has_value() ? *val_rc : -1, val_out.c_str());
            }
            STRATUM_EXPECT_TRUE(val_rc.has_value() && *val_rc == 0);
        }

        // Verify incremental plugin rebuild updates staged plugins/<plugin> without relinking game_target!
        {
            const fs::path plugin_src = ext_src / "plugin" / "solaris_vanguard_plugin.cpp";
            const std::string orig_src = read_text_file(plugin_src);
            const auto prev_mtime = fs::last_write_time(plugin_src, ec);
            size_t replaced = 0u;
            std::string edited = orig_src;
            for (size_t pos = 0u; (pos = edited.find("VANGUARD-07", pos)) != std::string::npos; pos += 11u) {
                edited.replace(pos, 11u, "VANGUARD-99");
                ++replaced;
            }
            STRATUM_EXPECT_TRUE(replaced >= 2u);
            if (replaced > 0u) {
                {
                    std::ofstream ofs(plugin_src, std::ios::binary | std::ios::trunc);
                    ofs.write(edited.data(), static_cast<std::streamsize>(edited.size()));
                }
                if (fs::last_write_time(plugin_src, ec) <= prev_mtime) {
                    fs::last_write_time(plugin_src, prev_mtime + std::chrono::seconds(1), ec);
                }
                const auto mid_mtime = fs::last_write_time(plugin_src, ec);
                std::vector<std::string> inc_args = {
                    "--build", ext_build.string(),
                    "--target", "solaris_vanguard_plugin",
                    "--parallel", "2"
                };
#if defined(STRATUM_TEST_BUILD_CONFIG)
                if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
                    inc_args.push_back("--config");
                    inc_args.emplace_back(STRATUM_TEST_BUILD_CONFIG);
                }
#endif
                std::string inc_out;
                auto inc_rc = core::os_run_process(cmake_exe, inc_args, &inc_out, unrelated_cwd);
                STRATUM_EXPECT_TRUE(inc_rc.has_value() && *inc_rc == 0);

                bool found_updated = false;
                for (const auto& entry : fs::directory_iterator(bin_root / "plugins", ec)) {
                    if (!entry.is_regular_file(ec)) continue;
                    const std::string bin_bytes = read_text_file(entry.path());
                    if (bin_bytes.find("VANGUARD-99") != std::string::npos) {
                        found_updated = true;
                        break;
                    }
                }
                STRATUM_EXPECT_TRUE(found_updated);

                // Restore original callsign & re-stage clean plugin
                {
                    std::ofstream ofs(plugin_src, std::ios::binary | std::ios::trunc);
                    ofs.write(orig_src.data(), static_cast<std::streamsize>(orig_src.size()));
                }
                if (fs::last_write_time(plugin_src, ec) <= mid_mtime) {
                    fs::last_write_time(plugin_src, mid_mtime + std::chrono::seconds(1), ec);
                }
                std::string restore_out;
                auto restore_rc = core::os_run_process(cmake_exe, inc_args, &restore_out, unrelated_cwd);
                STRATUM_EXPECT_TRUE(restore_rc.has_value() && *restore_rc == 0);
            }
        }

#if defined(STRATUM_NO_VULKAN) && defined(__linux__)
        const fs::path ldd_exe = core::os_find_executable("ldd");
        if (!ldd_exe.empty()) {
            std::string ldd_out;
            auto ldd_rc = core::os_run_process(ldd_exe, {game_exe.string()}, &ldd_out);
            STRATUM_EXPECT_TRUE(ldd_rc.has_value() && *ldd_rc == 0);
            std::string lower = ldd_out;
            for (char& ch : lower) {
                if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
            }
            STRATUM_EXPECT_TRUE(lower.find("vulkan") == std::string::npos);
            STRATUM_EXPECT_TRUE(lower.find("sdl3") == std::string::npos);
            STRATUM_EXPECT_TRUE(lower.find("libgl.") == std::string::npos);
            STRATUM_EXPECT_TRUE(lower.find("libegl") == std::string::npos);
        }
#endif
    }

    // 5. Run Solaris Vanguard full CPU/Software E2E verification from unrelated CWD
    const fs::path replay_path = work.path / "solaris_cpu.streplay";
    const fs::path png_path = work.path / "solaris_cpu.png";
    const fs::path ppm_path = work.path / "solaris_cpu.ppm";
    const fs::path report_path = work.path / "solaris_cpu_report.json";
    {
        std::string out;
        auto rc = core::os_run_process(
            game_exe,
            {
                "--headless",
                "--backend", "software",
                "--width", "320",
                "--height", "180",
                "--sim-ticks", "180",
                "--verify-completion",
                "--verify-save-reload",
                "--verify-pause-menu",
                "--replay-out", replay_path.string(),
                "--dump-png", png_path.string(),
                "--dump-ppm", ppm_path.string(),
                "--json-report", report_path.string()
            },
            &out,
            unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Solaris Vanguard CPU E2E failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("waves=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("grapple_kills=1") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        auto rep = scene::parse_json(read_text_file(report_path));
        STRATUM_EXPECT_TRUE(rep.has_value());
        if (rep.has_value()) {
            const auto* passed = rep->find("passed");
            const auto* live = rep->find("live_bytes");
            const auto* hfr = rep->find("hardware_feature_report");
            const auto* metrics = rep->find("metrics");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            STRATUM_EXPECT_TRUE(live && live->is_number() && live->number_val == 0.0);
            STRATUM_EXPECT_TRUE(hfr && hfr->is_object());
            STRATUM_EXPECT_TRUE(metrics && metrics->is_object());
            if (metrics && metrics->is_object()) {
                const auto* pw = metrics->find("parallel_wave_width");
                const auto* refl = metrics->find("reflected_components");
                const auto* pers = metrics->find("custom_systems_persisted");
                const auto* plug = metrics->find("plugins_loaded");
                const auto* pimp = metrics->find("plugin_import_calls");
                const auto* sts = metrics->find("stscript_active");
                const auto* bp = metrics->find("blueprint_unlocked");
                STRATUM_EXPECT_TRUE(pw && pw->is_number() && pw->number_val >= 2.0);
                STRATUM_EXPECT_TRUE(refl && refl->is_number() && refl->number_val >= 5.0);
                STRATUM_EXPECT_TRUE(pers && pers->is_bool() && pers->bool_val);
                STRATUM_EXPECT_TRUE(plug && plug->is_number() && plug->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(pimp && pimp->is_number() && pimp->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(sts && sts->is_bool() && sts->bool_val);
                STRATUM_EXPECT_TRUE(bp && bp->is_bool() && bp->bool_val);
            }
        }
        STRATUM_EXPECT_TRUE(verify_nonblank_png(png_path, 320u, 180u));
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_regular_file(ppm_path, ec) && fs::file_size(ppm_path, ec) > 1024u);
    }

    // 6. Bit-exact Replay Verification at 30 FPS (with mid-replay save/reload & pause) AND 120 FPS
    for (const char* fps_str : {"30", "120"}) {
        std::vector<std::string> args = {
            "--headless",
            "--backend", "software",
            "--width", "160",
            "--height", "90",
            "--fps", fps_str,
            "--replay-in", replay_path.string(),
            "--verify-completion"
        };
        if (std::string_view(fps_str) == "30") {
            args.push_back("--verify-save-reload");
            args.push_back("--verify-pause-menu");
        }
        std::string out;
        auto rc = core::os_run_process(game_exe, args, &out, unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Solaris Vanguard %s FPS replay failed (rc=%d):\n%s\n",
                         fps_str, rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
    }

    // 7. Negative completion gate (truncated ticks MUST exit 1 with [FAIL] diagnostics & live_bytes=0)
    {
        const fs::path neg_report = work.path / "solaris_neg.json";
        std::string out;
        auto rc = core::os_run_process(
            game_exe,
            {
                "--headless",
                "--backend", "software",
                "--width", "160",
                "--height", "90",
                "--sim-ticks", "20",
                "--verify-completion",
                "--json-report", neg_report.string()
            },
            &out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 1);
        STRATUM_EXPECT_TRUE(out.find("[FAIL] victory") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
        auto nrep = scene::parse_json(read_text_file(neg_report));
        STRATUM_EXPECT_TRUE(nrep.has_value());
        if (nrep.has_value()) {
            const auto* passed = nrep->find("passed");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && !passed->bool_val);
        }
    }

    // 7b. Live P2 Rank 19 Gameplay Debugger on Relocated-SDK Solaris Vanguard:
    //     clean winning trace vs tick-69 missed grapple input -> installed SDK CLI diff + why_failed + repro replay!
    {
        const fs::path installed_cli =
            sdk_moved / "bin" / (std::string("stratum") + std::string(core::os_executable_extension()));
        const fs::path clean_tr = work.path / "solaris_clean.sttrace";
        const fs::path fail_tr = work.path / "solaris_fail_t69.sttrace";
        const fs::path fail_rep = work.path / "solaris_fail_t69.streplay";
        const fs::path solaris_repro = work.path / "solaris_repro_bundle";

        std::string c_out;
        auto c_rc = core::os_run_process(
            game_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--sim-ticks", "180",
                "--verify-completion",
                "--debug-trace", clean_tr.string()
            },
            &c_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(c_rc.has_value() && *c_rc == 0);
        STRATUM_EXPECT_TRUE(c_out.find("victory=true") != std::string::npos);

        std::string f_out;
        auto f_rc = core::os_run_process(
            game_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--sim-ticks", "180",
                "--debug-trace", fail_tr.string(),
                "--debug-fault-tick", "69",
                "--replay-out", fail_rep.string()
            },
            &f_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(f_rc.has_value() && *f_rc == 0);
        STRATUM_EXPECT_TRUE(f_out.find("victory=false") != std::string::npos);

        std::string cli_out;
        auto cli_rc = core::os_run_process(
            installed_cli,
            {
                "debug-trace",
                "--trace", fail_tr.string(),
                "--baseline", clean_tr.string(),
                "--entity", "VanguardMech",
                "--diff",
                "--why-failed",
                "--export-repro", solaris_repro.string(),
                "--replay", fail_rep.string(),
                "--json"
            },
            &cli_out,
            unrelated_cwd);
        if (!cli_rc.has_value() || *cli_rc != 0) {
            std::fprintf(stderr, "Installed SDK CLI debug-trace failed (rc=%d):\n%s\n",
                         cli_rc.has_value() ? *cli_rc : -1, cli_out.c_str());
        }
        STRATUM_EXPECT_TRUE(cli_rc.has_value() && *cli_rc == 0);
        auto parsed = scene::parse_json(cli_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed) {
            STRATUM_EXPECT_TRUE(parsed->find("ok") && parsed->find("ok")->bool_val);
            const auto* dj = parsed->find("diff");
            STRATUM_EXPECT_TRUE(dj && dj->find("first_divergent_tick")->number_val == 69.0);
            const auto* wj = parsed->find("why_failed");
            STRATUM_EXPECT_TRUE(wj && wj->find("failure_detected")->bool_val);
            const auto* hyps = wj ? wj->find("hypotheses") : nullptr;
            STRATUM_EXPECT_TRUE(hyps && hyps->is_array() && !hyps->array_val.empty());
            if (hyps && !hyps->array_val.empty()) {
                STRATUM_EXPECT_EQ(hyps->array_val[0].find("tick")->number_val, 69.0);
                STRATUM_EXPECT_EQ(hyps->array_val[0].find("category")->string_val, std::string("Input"));
            }
        }

        // Verify zero host absolute paths inside exported Solaris repro_manifest.json
        const std::string mtxt = read_text_file(solaris_repro / "repro_manifest.json");
        STRATUM_EXPECT_FALSE(contains_path_token(mtxt, src_dir));
        STRATUM_EXPECT_FALSE(contains_path_token(mtxt, bin_dir));
        STRATUM_EXPECT_FALSE(contains_path_token(mtxt, work.path));

        // Replay repro bundle input_replay.strep on relocated Solaris Vanguard -> exact failing hash!
        std::string r_out;
        auto r_rc = core::os_run_process(
            game_exe,
            {
                "--headless", "--backend", "software",
                "--width", "160", "--height", "90",
                "--replay-in", (solaris_repro / "input_replay.strep").string()
            },
            &r_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(r_rc.has_value() && *r_rc == 0);
        STRATUM_EXPECT_TRUE(r_out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(r_out.find("live_bytes=0") != std::string::npos);
    }

    // 8. Standalone Packaged & Relocated Launch (copy bundle, DELETE build/src/SDK, run from unrelated CWD!)
    {
        const fs::path pkg_dir = work.path / "standalone_pkg";
        const fs::path bin_root = game_exe.parent_path();
        std::error_code ec;
        fs::create_directories(pkg_dir, ec);
        fs::copy_file(game_exe, pkg_dir / exe_name, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
        fs::permissions(pkg_dir / exe_name, fs::status(game_exe, ec).permissions(), fs::perm_options::replace, ec);
#endif
        for (const char* sub : {"plugins", "scenes", "materials", "scripts", "ai", "waves"}) {
            copy_tree_with_perms(bin_root / sub, pkg_dir / sub);
        }
        fs::copy_file(bin_root / "run.sh", pkg_dir / "run.sh", fs::copy_options::overwrite_existing, ec);
        fs::copy_file(bin_root / "run.command", pkg_dir / "run.command", fs::copy_options::overwrite_existing, ec);
        fs::copy_file(bin_root / "run.bat", pkg_dir / "run.bat", fs::copy_options::overwrite_existing, ec);

        // Delete build tree, copied source tree, and relocated SDK to prove 100% self-contained package!
        fs::remove_all(ext_build, ec);
        fs::remove_all(ext_src, ec);
        fs::remove_all(sdk_moved, ec);

        std::string pkg_out;
        auto pkg_rc = core::os_run_process(
            pkg_dir / exe_name,
            {
                "--headless",
                "--backend", "software",
                "--width", "160",
                "--height", "90",
                "--sim-ticks", "180",
                "--multiplayer-test",
                "--mp-scale-load",
                "--net-profile", "hostile",
                "--verify-completion"
            },
            &pkg_out,
            unrelated_cwd);
        if (!pkg_rc.has_value() || *pkg_rc != 0) {
            std::fprintf(stderr, "Standalone relocated Solaris Vanguard launch failed (rc=%d):\n%s\n",
                         pkg_rc.has_value() ? *pkg_rc : -1, pkg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(pkg_rc.has_value() && *pkg_rc == 0);
        STRATUM_EXPECT_TRUE(pkg_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("mp_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("mp_scale_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("live_bytes=0") != std::string::npos);

        // 8b. Multi-cycle sustained gameplay soak on relocated standalone Solaris Vanguard
        const fs::path soak_rep = work.path / "solaris_soak_cpu.json";
        std::vector<std::string> soak_args = {
            "--headless",
            "--backend", "software",
            "--width", "160",
            "--height", "90",
            "--sim-ticks", "180",
            "--soak-cycles", "2",
            "--max-p99-ratio", "10",
            "--json-report", soak_rep.string()
        };
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        soak_args.push_back("--max-rss-drift-mib");
        soak_args.push_back("0");
#endif
        std::string soak_out;
        auto soak_rc = core::os_run_process(pkg_dir / exe_name, soak_args, &soak_out, unrelated_cwd);
        if (!soak_rc.has_value() || *soak_rc != 0) {
            std::fprintf(stderr, "Standalone relocated Solaris Vanguard --soak-cycles 2 failed (rc=%d):\n%s\n",
                         soak_rc.has_value() ? *soak_rc : -1, soak_out.c_str());
        }
        STRATUM_EXPECT_TRUE(soak_rc.has_value() && *soak_rc == 0);
        STRATUM_EXPECT_TRUE(soak_out.find("SolarisVanguardSoak") != std::string::npos);
        STRATUM_EXPECT_TRUE(soak_out.find("live_bytes=0") != std::string::npos);
        auto srep = scene::parse_json(read_text_file(soak_rep));
        STRATUM_EXPECT_TRUE(srep.has_value() && srep->is_object());
        if (srep.has_value()) {
            const auto* sc = srep->find("soak_cycles_completed");
            const auto* sr = srep->find("soak_report");
            STRATUM_EXPECT_TRUE(sc && sc->is_number() && sc->number_val == 2.0);
            STRATUM_EXPECT_TRUE(sr && sr->is_object() && sr->find("passed") && sr->find("passed")->bool_val);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
