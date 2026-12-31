#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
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
        path = fs::path(STRATUM_BINARY_DIR) /
            ("_second_sdk_game_gpu_" + std::string(tag) + "_" +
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
        if (unique_colors.size() >= 32u) {
            return true;
        }
    }
    return unique_colors.size() >= 16u;
}

} // namespace

STRATUM_TEST(relocated_full_gpu_sdk_second_standalone_game_e2e) {
    NvmeWorkDirGuard work("gpu_e2e");
    ScopedUnsetEnv clear_shader_env("STRATUM_SHADER_DIR");

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) return;

    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_BINARY_DIR);
    const fs::path sdk_orig = work.path / "sdk_orig";
    const fs::path sdk_moved = work.path / "sdk_moved";
    const fs::path ext_src = work.path / "ext_solaris_src";
    const fs::path ext_build = work.path / "ext_solaris_build";
    const fs::path unrelated_cwd = work.path / "unrelated_cwd";
    {
        std::error_code ec;
        fs::create_directories(unrelated_cwd, ec);
    }

    // 1. Install complete GPU SDK into sdk_orig, then relocate to sdk_moved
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

        std::error_code ec;
        fs::rename(sdk_orig, sdk_moved, ec);
        STRATUM_EXPECT_FALSE(ec.operator bool());
        STRATUM_EXPECT_FALSE(fs::exists(sdk_orig, ec));
        STRATUM_EXPECT_TRUE(fs::exists(sdk_moved, ec));
    }

    // 2. Audit installed .cmake files for ZERO hardcoded paths
    const fs::path cmake_dir = find_installed_cmake_dir(sdk_moved);
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(cmake_dir, ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "network" / "impairment.hpp", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(sdk_moved / "include" / "stratum" / "network" / "scale_load_harness.hpp", ec));
        size_t cmake_files = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(cmake_dir, ec)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".cmake") continue;
            ++cmake_files;
            const std::string content = read_text_file(entry.path());
            STRATUM_EXPECT_FALSE(contains_path_token(content, src_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(content, bin_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(content, sdk_orig));
            STRATUM_EXPECT_TRUE(content.find("sdk_orig") == std::string::npos);
        }
        STRATUM_EXPECT_TRUE(cmake_files >= 3u);
    }

    // 3. Copy samples/solaris_vanguard outside source tree & build strictly via relocated SDK (-j2)
    {
        copy_tree_with_perms(src_dir / "samples" / "solaris_vanguard", ext_src);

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
            std::fprintf(stderr, "Solaris Vanguard GPU configure failed (rc=%d):\n%s\n",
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
            std::fprintf(stderr, "Solaris Vanguard GPU build failed (rc=%d):\n%s\n",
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
        const fs::path staged_shaders = bin_root / "shaders";
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "pbr.vert.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "pbr.frag.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "tonemap.comp.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(staged_shaders / "runtime_ui.vert.spv", ec));
        STRATUM_EXPECT_TRUE(fs::is_directory(bin_root / "plugins", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.sh", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.command", ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bin_root / "run.bat", ec));

        // Verify launcher line endings & Stratum::cli custom target & incremental plugin rebuild
        {
            const std::string sh_txt = read_text_file(bin_root / "run.sh");
            const std::string cmd_txt = read_text_file(bin_root / "run.command");
            const std::string bat_txt = read_text_file(bin_root / "run.bat");
            STRATUM_EXPECT_TRUE(sh_txt.find('\r') == std::string::npos);
            STRATUM_EXPECT_TRUE(cmd_txt.find('\r') == std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("solaris_vanguard.exe") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("exit /b %ERRORLEVEL%") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("\r\n") != std::string::npos);
            STRATUM_EXPECT_TRUE(bat_txt.find("\r\r\n") == std::string::npos);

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
            STRATUM_EXPECT_TRUE(val_rc.has_value() && *val_rc == 0);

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
                    if (read_text_file(entry.path()).find("VANGUARD-99") != std::string::npos) {
                        found_updated = true;
                        break;
                    }
                }
                STRATUM_EXPECT_TRUE(found_updated);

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
    }

    // 4. Execute full Vulkan E2E (640x360 PNG + PPM + save/reload + pause menu + replay record + JSON report)
    const fs::path replay_path = work.path / "solaris_gpu.streplay";
    const fs::path png_path = work.path / "solaris_gpu.png";
    const fs::path ppm_path = work.path / "solaris_gpu.ppm";
    const fs::path report_path = work.path / "solaris_gpu_report.json";
    {
        std::string out;
        auto rc = core::os_run_process(
            game_exe,
            {
                "--headless",
                "--width", "640",
                "--height", "360",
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
            std::fprintf(stderr, "Solaris Vanguard Vulkan E2E failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("waves=3/3") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        auto rep = scene::parse_json(read_text_file(report_path));
        STRATUM_EXPECT_TRUE(rep.has_value());
        if (rep.has_value()) {
            const auto* passed = rep->find("passed");
            const auto* live = rep->find("live_bytes");
            const auto* backend = rep->find("backend");
            const auto* vk_err = rep->find("vk_validation_errors");
            const auto* sync_err = rep->find("vk_sync_errors");
            const auto* hfr = rep->find("hardware_feature_report");
            const auto* metrics = rep->find("metrics");
            STRATUM_EXPECT_TRUE(passed && passed->is_bool() && passed->bool_val);
            STRATUM_EXPECT_TRUE(live && live->is_number() && live->number_val == 0.0);
            STRATUM_EXPECT_TRUE(vk_err && vk_err->is_number() && vk_err->number_val == 0.0);
            STRATUM_EXPECT_TRUE(sync_err && sync_err->is_number() && sync_err->number_val == 0.0);
            STRATUM_EXPECT_TRUE(hfr && hfr->is_object());
            if (metrics && metrics->is_object() && backend && backend->is_string() &&
                backend->string_val == "vulkan") {
                const auto* ssrc = metrics->find("shader_dir_source");
                const auto* sdir = metrics->find("shader_dir");
                const auto* ext_loaded = metrics->find("external_shaders_loaded");
                const auto* cmats = metrics->find("custom_mats");
                const auto* pimp = metrics->find("plugin_import_calls");
                STRATUM_EXPECT_TRUE(ssrc && ssrc->is_string() && ssrc->string_val == "executable_local");
                STRATUM_EXPECT_TRUE(ext_loaded && ext_loaded->is_number() && ext_loaded->number_val >= 15.0);
                STRATUM_EXPECT_TRUE(cmats && cmats->is_number() && cmats->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(pimp && pimp->is_number() && pimp->number_val >= 1.0);
                if (sdir && sdir->is_string()) {
                    STRATUM_EXPECT_TRUE(contains_path_token(sdir->string_val, ext_build));
                    STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, bin_dir / "share"));
                    STRATUM_EXPECT_FALSE(contains_path_token(sdir->string_val, sdk_orig));
                }
            }
        }
        STRATUM_EXPECT_TRUE(verify_nonblank_png(png_path, 640u, 360u));
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_regular_file(ppm_path, ec) && fs::file_size(ppm_path, ec) > 4096u);
    }

    // 5. Verify --p3-all mode on Vulkan
    {
        const fs::path p3_report = work.path / "solaris_p3_report.json";
        std::string out;
        auto rc = core::os_run_process(
            game_exe,
            {
                "--headless",
                "--p3-all",
                "--width", "320",
                "--height", "180",
                "--sim-ticks", "180",
                "--verify-completion",
                "--json-report", p3_report.string()
            },
            &out,
            unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Solaris Vanguard P3 failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("p3=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
    }

    // 6. Bit-exact Replay at 30 FPS (with mid-replay save/reload + pause) & 120 FPS
    for (const char* fps_str : {"30", "120"}) {
        std::vector<std::string> args = {
            "--headless",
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
            std::fprintf(stderr, "Solaris Vanguard GPU %s FPS replay failed (rc=%d):\n%s\n",
                         fps_str, rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("replay_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("ticks=180") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
    }

    // 6b. Exact fixed-tick execution & cross-FPS parity (Rank 2 regression):
    //     - Live 30 FPS + --verify-save-reload MUST hit exact 180 ticks, Victory, 3/3 waves, 6/6 drones,
    //       2/2 turrets, 1 grapple kill, 5 raycast hits, score 2550, and bit-exact state_hash vs 60 FPS!
    //     - Odd tick budget (--sim-ticks 179 --fps 30) live + replay MUST execute STRICTLY 179 ticks!
    {
        const fs::path rep_60_json = work.path / "solaris_60_nosave.json";
        const fs::path rep_30_save_json = work.path / "solaris_30_save.json";
        const fs::path rep_179_path = work.path / "solaris_179.streplay";
        const fs::path rep_179_live_30 = work.path / "solaris_179_live_30.json";
        const fs::path rep_179_pb_30 = work.path / "solaris_179_pb_30.json";

        std::string out_60;
        auto rc_60 = core::os_run_process(
            game_exe,
            {"--headless", "--width", "160", "--height", "90", "--sim-ticks", "180", "--fps", "60",
             "--verify-completion", "--json-report", rep_60_json.string()},
            &out_60, unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc_60.has_value() && *rc_60 == 0);

        std::string out_30_save;
        auto rc_30_save = core::os_run_process(
            game_exe,
            {"--headless", "--width", "160", "--height", "90", "--sim-ticks", "180", "--fps", "30",
             "--verify-save-reload", "--verify-completion", "--json-report", rep_30_save_json.string()},
            &out_30_save, unrelated_cwd);
        if (!rc_30_save.has_value() || *rc_30_save != 0) {
            std::fprintf(stderr, "Solaris Vanguard 30 FPS save/reload failed (rc=%d):\n%s\n",
                         rc_30_save.has_value() ? *rc_30_save : -1, out_30_save.c_str());
        }
        STRATUM_EXPECT_TRUE(rc_30_save.has_value() && *rc_30_save == 0);

        auto j60 = scene::parse_json(read_text_file(rep_60_json));
        auto j30 = scene::parse_json(read_text_file(rep_30_save_json));
        STRATUM_EXPECT_TRUE(j60.has_value() && j30.has_value());
        if (j60 && j30) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("fixed_ticks")->number_val), 180ULL);
            STRATUM_EXPECT_TRUE(j30->find("victory")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("waves_cleared")->number_val), 3ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("drones_destroyed")->number_val), 6ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("turrets_deployed")->number_val), 2ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("grapple_kills")->number_val), 1ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j30->find("raycast_hits")->number_val), 5ULL);
            STRATUM_EXPECT_EQ(static_cast<int64_t>(j30->find("score")->number_val), 2550LL);
            STRATUM_EXPECT_EQ(j30->find("state_hash")->string_val, j60->find("state_hash")->string_val);
        }

        std::string out_179;
        auto rc_179 = core::os_run_process(
            game_exe,
            {"--headless", "--width", "160", "--height", "90", "--sim-ticks", "179", "--fps", "30",
             "--replay-out", rep_179_path.string(), "--json-report", rep_179_live_30.string()},
            &out_179, unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc_179.has_value() && *rc_179 == 0);

        std::string out_179_pb;
        auto rc_179_pb = core::os_run_process(
            game_exe,
            {"--headless", "--width", "160", "--height", "90", "--fps", "30",
             "--replay-in", rep_179_path.string(), "--json-report", rep_179_pb_30.string()},
            &out_179_pb, unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc_179_pb.has_value() && *rc_179_pb == 0);

        auto j179l = scene::parse_json(read_text_file(rep_179_live_30));
        auto j179p = scene::parse_json(read_text_file(rep_179_pb_30));
        STRATUM_EXPECT_TRUE(j179l.has_value() && j179p.has_value());
        if (j179l && j179p) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j179l->find("fixed_ticks")->number_val), 179ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(j179p->find("fixed_ticks")->number_val), 179ULL);
            STRATUM_EXPECT_EQ(j179l->find("state_hash")->string_val, j179p->find("state_hash")->string_val);
        }
    }

    // 7. Negative completion gate & invalid --gpu selector rejection
    {
        std::string out;
        auto rc = core::os_run_process(
            game_exe,
            {"--headless", "--width", "160", "--height", "90", "--sim-ticks", "20", "--verify-completion"},
            &out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 1);
        STRATUM_EXPECT_TRUE(out.find("[FAIL] victory") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        std::string bad_gpu_out;
        auto bad_gpu_rc = core::os_run_process(
            game_exe,
            {"--headless", "--gpu", "99", "--width", "160", "--height", "90", "--sim-ticks", "10"},
            &bad_gpu_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(bad_gpu_rc.has_value() && *bad_gpu_rc != 0);
        STRATUM_EXPECT_TRUE(bad_gpu_out.find("live_bytes=0") != std::string::npos);
    }

    // 8. Multi-GPU probe via relocated `bin/stratum info --json`: test --gpu 0 & --gpu 1 when >= 2 GPUs exist
    {
        const fs::path reloc_cli =
            sdk_moved / "bin" / (std::string("stratum") + std::string(core::os_executable_extension()));
        std::string info_out;
        auto info_rc = core::os_run_process(reloc_cli, {"info", "--json"}, &info_out, unrelated_cwd);
        STRATUM_EXPECT_TRUE(info_rc.has_value() && *info_rc == 0);
        std::string_view jsv(info_out);
        if (const size_t pos = jsv.find('{'); pos != std::string_view::npos) {
            jsv = jsv.substr(pos);
        }
        if (auto parsed = scene::parse_json(jsv); parsed.has_value()) {
            const auto* devs = parsed->find("vulkan_devices");
            if (devs && devs->is_array() && devs->array_val.size() >= 2u) {
                for (const char* gpu_idx : {"0", "1"}) {
                    std::string gout;
                    auto grc = core::os_run_process(
                        game_exe,
                        {
                            "--headless",
                            "--gpu", gpu_idx,
                            "--width", "320",
                            "--height", "180",
                            "--sim-ticks", "180",
                            "--verify-completion"
                        },
                        &gout,
                        unrelated_cwd);
                    if (!grc.has_value() || *grc != 0) {
                        std::fprintf(stderr, "Solaris Vanguard --gpu %s failed (rc=%d):\n%s\n",
                                     gpu_idx, grc.has_value() ? *grc : -1, gout.c_str());
                    }
                    STRATUM_EXPECT_TRUE(grc.has_value() && *grc == 0);
                    STRATUM_EXPECT_TRUE(gout.find("victory=true") != std::string::npos);
                    STRATUM_EXPECT_TRUE(gout.find("live_bytes=0") != std::string::npos);
                }
            }
        }
    }

    // 9. Standalone Relocated Package Launch (copy bundle, DELETE build/src/SDK, run from unrelated CWD!)
    {
        const fs::path pkg_dir = work.path / "standalone_pkg";
        const fs::path bin_root = game_exe.parent_path();
        std::error_code ec;
        fs::create_directories(pkg_dir, ec);
        fs::copy_file(game_exe, pkg_dir / exe_name, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
        fs::permissions(pkg_dir / exe_name, fs::status(game_exe, ec).permissions(), fs::perm_options::replace, ec);
#endif
        for (const char* sub : {"shaders", "plugins", "scenes", "materials", "scripts", "ai", "waves"}) {
            copy_tree_with_perms(bin_root / sub, pkg_dir / sub);
        }
        fs::copy_file(bin_root / "run.sh", pkg_dir / "run.sh", fs::copy_options::overwrite_existing, ec);
        fs::copy_file(bin_root / "run.command", pkg_dir / "run.command", fs::copy_options::overwrite_existing, ec);
        fs::copy_file(bin_root / "run.bat", pkg_dir / "run.bat", fs::copy_options::overwrite_existing, ec);

        // Delete build dir, source copy, AND relocated SDK!
        fs::remove_all(ext_build, ec);
        fs::remove_all(ext_src, ec);
        fs::remove_all(sdk_moved, ec);

        const fs::path pkg_cache = work.path / "pkg_prewarm_cache";
        const fs::path pkg_report = work.path / "pkg_report.json";
        const fs::path pkg_report_warm = work.path / "pkg_report_warm.json";
        std::string pkg_out;
        auto pkg_rc = core::os_run_process(
            pkg_dir / exe_name,
            {
                "--headless",
                "--width", "320",
                "--height", "180",
                "--sim-ticks", "180",
                "--cache-dir", pkg_cache.string(),
                "--multiplayer-test",
                "--mp-scale-load",
                "--net-profile", "hostile",
                "--verify-completion",
                "--json-report", pkg_report.string()
            },
            &pkg_out,
            unrelated_cwd);
        if (!pkg_rc.has_value() || *pkg_rc != 0) {
            std::fprintf(stderr, "Standalone relocated GPU Solaris Vanguard launch failed (rc=%d):\n%s\n",
                         pkg_rc.has_value() ? *pkg_rc : -1, pkg_out.c_str());
        }
        STRATUM_EXPECT_TRUE(pkg_rc.has_value() && *pkg_rc == 0);
        STRATUM_EXPECT_TRUE(pkg_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("mp_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("mp_scale_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(pkg_out.find("live_bytes=0") != std::string::npos);

        auto prep = scene::parse_json(read_text_file(pkg_report));
        STRATUM_EXPECT_TRUE(prep.has_value());
        if (prep.has_value()) {
            const auto* metrics = prep->find("metrics");
            const auto* backend = prep->find("backend");
            const auto* ph = prep->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            if (ph && ph->is_object()) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("sync_compile_stalls")->number_val), 0ULL);
            }
            if (metrics && metrics->is_object() && backend && backend->is_string() &&
                backend->string_val == "vulkan") {
                const auto* ssrc = metrics->find("shader_dir_source");
                const auto* sdir = metrics->find("shader_dir");
                STRATUM_EXPECT_TRUE(ssrc && ssrc->is_string() && ssrc->string_val == "executable_local");
                STRATUM_EXPECT_TRUE(sdir && sdir->is_string() && contains_path_token(sdir->string_val, pkg_dir));
            }
        }

        // 9a. Second boot against the exact same NVMe cache dir -> verify warm cache hit rate & 0 stalls!
        std::string warm_out;
        auto warm_rc = core::os_run_process(
            pkg_dir / exe_name,
            {
                "--headless",
                "--width", "320",
                "--height", "180",
                "--sim-ticks", "180",
                "--cache-dir", pkg_cache.string(),
                "--verify-completion",
                "--json-report", pkg_report_warm.string()
            },
            &warm_out,
            unrelated_cwd);
        if (!warm_rc.has_value() || *warm_rc != 0) {
            std::fprintf(stderr, "Standalone relocated GPU Solaris Vanguard warm boot failed (rc=%d):\n%s\n",
                         warm_rc.has_value() ? *warm_rc : -1, warm_out.c_str());
        }
        STRATUM_EXPECT_TRUE(warm_rc.has_value() && *warm_rc == 0);
        STRATUM_EXPECT_TRUE(warm_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(warm_out.find("live_bytes=0") != std::string::npos);
        auto wrep = scene::parse_json(read_text_file(pkg_report_warm));
        STRATUM_EXPECT_TRUE(wrep.has_value() && wrep->is_object());
        if (wrep.has_value()) {
            const auto* backend = wrep->find("backend");
            const auto* ph = wrep->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            if (ph && ph->is_object() && backend && backend->is_string() && backend->string_val == "vulkan") {
                STRATUM_EXPECT_TRUE(ph->find("pipeline_cache_warm") && ph->find("pipeline_cache_warm")->bool_val);
                STRATUM_EXPECT_TRUE(static_cast<uint64_t>(ph->find("cache_hits")->number_val) >= 2ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("cache_misses")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(ph->find("sync_compile_stalls")->number_val), 0ULL);
                STRATUM_EXPECT_NEAR(ph->find("cache_hit_rate")->number_val, 1.0, 1e-6);
            }
        }

        // 9b. Multi-cycle sustained GPU gameplay soak on relocated standalone Solaris Vanguard
        const fs::path soak_rep = work.path / "solaris_soak_gpu.json";
        std::vector<std::string> soak_args = {
            "--headless",
            "--width", "320",
            "--height", "180",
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
            std::fprintf(stderr, "Standalone relocated GPU Solaris Vanguard --soak-cycles 2 failed (rc=%d):\n%s\n",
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
