#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"
#include "../support/vulkan_validation.hpp"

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
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

std::atomic<uint64_t> g_flagship_gpu_seq{0ULL};

// NVMe-backed work directory inside the build tree (never /tmp tmpfs), cleaned up on exit.
struct NvmeWorkDirGuard {
    fs::path path;
    explicit NvmeWorkDirGuard(std::string_view tag) {
        const uint64_t id = g_flagship_gpu_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = fs::path(STRATUM_BINARY_DIR) /
            ("_flagship_vs_gpu_" + std::string(tag) + "_" +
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
    if (!fs::exists(src, ec) || ec) return;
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

bool json_bool(const scene::JsonValue* obj, std::string_view key) {
    if (!obj || !obj->is_object()) return false;
    const auto* v = obj->find(key);
    return v && v->is_bool() && v->bool_val;
}

double json_num(const scene::JsonValue* obj, std::string_view key, double def = 0.0) {
    if (!obj || !obj->is_object()) return def;
    const auto* v = obj->find(key);
    return (v && v->is_number()) ? v->number_val : def;
}

std::string json_str(const scene::JsonValue* obj, std::string_view key) {
    if (!obj || !obj->is_object()) return {};
    const auto* v = obj->find(key);
    return (v && v->is_string()) ? v->string_val : std::string{};
}

} // namespace

STRATUM_TEST(flagship_vertical_slice_all_20_ranks_gpu_e2e) {
    NvmeWorkDirGuard work("gpu_all20");
    ScopedUnsetEnv clear_shader_env("STRATUM_SHADER_DIR");

    const bool vvl_ready = test::ensure_validation_layer();
#if !defined(_WIN32)
    if (vvl_ready) {
        (void)::setenv("STRATUM_REQUIRE_VK_VALIDATION", "1", 1);
        (void)::setenv("STRATUM_VK_SYNC_VALIDATION", "1", 1);
    }
#endif

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) return;

    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_BINARY_DIR);
    const fs::path sdk_orig = work.path / "sdk_orig";
    const fs::path sdk_moved = work.path / "sdk_moved";
    const fs::path ext_src = work.path / "ext_frontiers_src";
    const fs::path ext_build = work.path / "ext_frontiers_build";
    const fs::path unrelated_cwd = work.path / "unrelated_cwd";
    const fs::path budgets_copy = work.path / "budgets";
    {
        std::error_code ec;
        fs::create_directories(unrelated_cwd, ec);
    }
    copy_tree_with_perms(src_dir / "benchmarks" / "budgets", budgets_copy);

    // 1. Install full GPU SDK -> relocate to sdk_moved -> audit 0 hardcoded paths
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

    const fs::path cmake_dir = find_installed_cmake_dir(sdk_moved);
    const std::string cli_name =
        std::string("stratum") + std::string(core::os_executable_extension());
    const fs::path installed_cli = sdk_moved / "bin" / cli_name;
    {
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(cmake_dir, ec));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(installed_cli, ec));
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

    // 2. Copy samples/aether_frontiers outside repo & build externally via relocated SDK (-j2)
    {
        copy_tree_with_perms(src_dir / "samples" / "aether_frontiers", ext_src);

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
            std::fprintf(stderr, "Aether Frontiers GPU configure failed (rc=%d):\n%s\n",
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
            std::fprintf(stderr, "Aether Frontiers GPU build failed (rc=%d):\n%s\n",
                         bld_rc.has_value() ? *bld_rc : -1, bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);
    }

    const std::string exe_name =
        std::string("aether_frontiers") + std::string(core::os_executable_extension());
    fs::path game_exe = ext_build / exe_name;
    {
        std::error_code ec;
#if defined(STRATUM_TEST_BUILD_CONFIG)
        if (!fs::exists(game_exe, ec) && !std::string_view(STRATUM_TEST_BUILD_CONFIG).empty()) {
            game_exe = ext_build / STRATUM_TEST_BUILD_CONFIG / exe_name;
        }
#endif
        STRATUM_EXPECT_TRUE(fs::is_regular_file(game_exe, ec));
    }

    // Probe Vulkan devices via relocated CLI before deleting SDK
    size_t vk_device_count = 0u;
    bool has_blackwell_gpu0 = false;
    {
        std::string info_out;
        auto info_rc = core::os_run_process(installed_cli, {"info", "--json"}, &info_out, unrelated_cwd);
        STRATUM_EXPECT_TRUE(info_rc.has_value() && *info_rc == 0);
        std::string_view jsv(info_out);
        if (const size_t pos = jsv.find('{'); pos != std::string_view::npos) {
            jsv = jsv.substr(pos);
        }
        if (auto parsed = scene::parse_json(jsv); parsed.has_value()) {
            if (const auto* devs = parsed->find("vulkan_devices"); devs && devs->is_array()) {
                vk_device_count = devs->array_val.size();
                if (!devs->array_val.empty() && devs->array_val[0].is_object()) {
                    const std::string nm = json_str(&devs->array_val[0], "name");
                    if (nm.find("Blackwell") != std::string::npos || nm.find("RTX PRO 4500") != std::string::npos) {
                        has_blackwell_gpu0 = true;
                    }
                }
            }
        }
    }

    // 3. Relocate standalone bundle & DELETE build, source copy, AND relocated SDK!
    const fs::path pkg_dir = work.path / "standalone_pkg";
    {
        const fs::path bin_root = game_exe.parent_path();
        std::error_code ec;
        fs::create_directories(pkg_dir, ec);
        fs::copy_file(game_exe, pkg_dir / exe_name, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
        fs::permissions(pkg_dir / exe_name, fs::status(game_exe, ec).permissions(), fs::perm_options::replace, ec);
#endif
        for (const char* sub : {"shaders", "plugins", "world", "scenes", "materials", "vfx", "ai", "scripts"}) {
            copy_tree_with_perms(bin_root / sub, pkg_dir / sub);
        }
        for (const char* launcher : {"run.sh", "run.command", "run.bat"}) {
            if (fs::is_regular_file(bin_root / launcher, ec)) {
                fs::copy_file(bin_root / launcher, pkg_dir / launcher, fs::copy_options::overwrite_existing, ec);
            }
        }
        fs::remove_all(ext_build, ec);
        fs::remove_all(ext_src, ec);
        fs::remove_all(sdk_moved, ec);
    }
    const fs::path pkg_exe = pkg_dir / exe_name;

    const bool is_software_gpu =
        (std::getenv("STRATUM_SOFTWARE_GPU") != nullptr && std::getenv("STRATUM_SOFTWARE_GPU")[0] == '1');
    bool is_sanitizer = false;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    is_sanitizer = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    is_sanitizer = true;
#endif
#endif
    bool is_debug_build = false;
#if !defined(NDEBUG)
    is_debug_build = true;
#endif
#if defined(STRATUM_TEST_BUILD_CONFIG)
    if constexpr (!std::string_view(STRATUM_TEST_BUILD_CONFIG).empty() &&
                  std::string_view(STRATUM_TEST_BUILD_CONFIG) != "Release") {
        is_debug_build = true;
    }
#endif
    const bool use_1440p_hw = (!is_software_gpu && !is_sanitizer && !is_debug_build && has_blackwell_gpu0);
    const uint32_t run_w = use_1440p_hw ? 2560u : 320u;
    const uint32_t run_h = use_1440p_hw ? 1440u : 180u;
    // A software GPU needs several minutes to draw every tick of three runs. All ticks are still simulated and
    // checked; only every fifth one is drawn, which leaves 60 frames per run.
    const auto draw_less_on_software_gpu = [&](std::vector<std::string>& args) {
        if (!is_software_gpu) return;
        args.push_back("--render-interval");
        args.push_back("5");
    };

    // 4. Cold & Warm Relocated Vulkan Run (VVL+SyncVal, 1440p <= 8.33 ms on Blackwell, PSO cache, PNG readback)
    const fs::path pso_cache = work.path / "gpu_pso_cache";
    const fs::path cold_rep = work.path / "gpu_cold_report.json";
    const fs::path warm_rep = work.path / "gpu_warm_report.json";
    const fs::path gpu_png = work.path / "gpu_frame.png";
    {
        std::vector<std::string> cold_args = {
            "--headless",
            "--backend", "vulkan",
            "--width", std::to_string(run_w),
            "--height", std::to_string(run_h),
            "--sim-ticks", "300",
            "--verify-completion",
            "--verify-save-reload",
            "--cook-verify",
            "--mp-scale-check",
            "--verify-upscaler-hardware",
            "--cache-dir", pso_cache.string(),
            "--dump-png", gpu_png.string(),
            "--json-report", cold_rep.string()
        };
        if (use_1440p_hw) {
            cold_args.push_back("--gpu");
            cold_args.push_back("0");
            cold_args.push_back("--check-budget");
            cold_args.push_back("--budget-dir");
            cold_args.push_back(budgets_copy.string());
        }
        draw_less_on_software_gpu(cold_args);
        std::string out;
        auto rc = core::os_run_process(pkg_exe, cold_args, &out, unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Relocated GPU Aether Frontiers cold run failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(verify_nonblank_png(gpu_png, run_w, run_h));

        auto pj = scene::parse_json(read_text_file(cold_rep));
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj.has_value()) {
            const auto* r = &(*pj);
            STRATUM_EXPECT_TRUE(json_bool(r, "passed"));
            STRATUM_EXPECT_TRUE(json_bool(r, "victory"));
            STRATUM_EXPECT_EQ(json_str(r, "backend"), "vulkan");
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(r, "vk_validation_errors")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(r, "vk_sync_errors")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(r, "live_bytes")), 0ULL);
            if (vvl_ready) {
                STRATUM_EXPECT_TRUE(json_bool(r, "vk_validation_enabled"));
                STRATUM_EXPECT_TRUE(json_bool(r, "vk_sync_validation_enabled"));
            }

            const auto* gp = r->find("gameplay");
            STRATUM_EXPECT_TRUE(gp && gp->is_object());
            STRATUM_EXPECT_EQ(json_str(gp, "shader_dir_source"), "executable_local");
            STRATUM_EXPECT_TRUE(contains_path_token(json_str(gp, "shader_dir"), pkg_dir));
            STRATUM_EXPECT_TRUE(json_num(gp, "active_npcs") >= 64.0);
            STRATUM_EXPECT_TRUE(json_bool(gp, "nav_pre_breach_blocked"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "nav_post_breach_open"));
            STRATUM_EXPECT_TRUE(json_num(gp, "vfx_ribbon_verts") > 0.0);

            const auto* up = r->find("upscaler");
            const auto* evidence = up ? up->find("evidence") : nullptr;
            STRATUM_EXPECT_TRUE(evidence && evidence->is_object());
            if (evidence) {
                STRATUM_EXPECT_EQ(json_str(evidence->find("simulated_recovery"), "state"), "passed");
                STRATUM_EXPECT_TRUE(json_str(evidence->find("vendor_initialization"), "state") != "failed");
                STRATUM_EXPECT_TRUE(json_str(evidence->find("vendor_dispatch"), "state") != "failed");
                const std::string image = json_str(evidence->find("hardware_fallback_image"), "detail");
                STRATUM_EXPECT_TRUE(image.find("picture right") != std::string::npos);
                std::printf("  upscaler fallback: %s\n", image.c_str());
            }

            const auto* ph = r->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(ph, "sync_compile_stalls")), 0ULL);

            if (use_1440p_hw) {
                const auto* perf = r->find("perf");
                STRATUM_EXPECT_TRUE(perf && perf->is_object());
                STRATUM_EXPECT_TRUE(json_bool(perf, "budget_passed"));
                STRATUM_EXPECT_TRUE(json_num(perf, "avg_frame_ms") <= 8.33);
                STRATUM_EXPECT_TRUE(json_num(perf, "avg_fps") >= 120.0);
            }
        }
    }

    // Warm boot against the exact same PSO cache -> verify warm cache & 0 stalls!
    {
        std::vector<std::string> warm_args = {
            "--headless",
            "--backend", "vulkan",
            "--width", std::to_string(run_w),
            "--height", std::to_string(run_h),
            "--sim-ticks", "300",
            "--verify-completion",
            "--cache-dir", pso_cache.string(),
            "--json-report", warm_rep.string()
        };
        if (use_1440p_hw) {
            warm_args.push_back("--gpu");
            warm_args.push_back("0");
            warm_args.push_back("--check-budget");
            warm_args.push_back("--budget-dir");
            warm_args.push_back(budgets_copy.string());
        }
        draw_less_on_software_gpu(warm_args);
        std::string out;
        auto rc = core::os_run_process(pkg_exe, warm_args, &out, unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Relocated GPU Aether Frontiers warm run failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        auto wj = scene::parse_json(read_text_file(warm_rep));
        STRATUM_EXPECT_TRUE(wj.has_value() && wj->is_object());
        if (wj.has_value()) {
            const auto* ph = wj->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            STRATUM_EXPECT_TRUE(json_bool(ph, "pipeline_cache_warm"));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(ph, "sync_compile_stalls")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*wj), "vk_validation_errors")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*wj), "vk_sync_errors")), 0ULL);
        }
    }

    // 5. Dual-GPU VVL+SyncVal Verification (GPU1 AMD RADV when >= 2 Vulkan devices exist)
    if (!is_software_gpu && !is_sanitizer && vk_device_count >= 2u) {
        const fs::path gpu1_rep = work.path / "gpu1_report.json";
        std::string g1_out;
        auto g1_rc = core::os_run_process(
            pkg_exe,
            {
                "--headless",
                "--backend", "vulkan",
                "--gpu", "1",
                "--width", "640",
                "--height", "360",
                "--sim-ticks", "300",
                "--verify-completion",
                "--json-report", gpu1_rep.string()
            },
            &g1_out,
            unrelated_cwd);
        if (!g1_rc.has_value() || *g1_rc != 0) {
            std::fprintf(stderr, "Relocated GPU1 Aether Frontiers failed (rc=%d):\n%s\n",
                         g1_rc.has_value() ? *g1_rc : -1, g1_out.c_str());
        }
        STRATUM_EXPECT_TRUE(g1_rc.has_value() && *g1_rc == 0);
        STRATUM_EXPECT_TRUE(g1_out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(g1_out.find("live_bytes=0") != std::string::npos);
        auto g1j = scene::parse_json(read_text_file(gpu1_rep));
        STRATUM_EXPECT_TRUE(g1j.has_value() && g1j->is_object());
        if (g1j.has_value()) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*g1j), "vk_validation_errors")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*g1j), "vk_sync_errors")), 0ULL);
        }
    }

    // 5b. The player-controlled game with its on-screen display, drawn by the GPU. The test player runs for ten seconds.
    //     (The CPU test plays the whole game.)
    {
        const fs::path rep = work.path / "player_gpu.json";
        const fs::path png = work.path / "player_gpu.png";
        std::string out;
        const auto rc = core::os_run_process(
            pkg_exe,
            {
                "--headless", "--backend", "vulkan",
                "--width", "320", "--height", "180",
                "--player-bot", "--sim-ticks", "600", "--render-interval", "60",
                "--dump-png", png.string(),
                "--json-report", rep.string()
            },
            &out,
            unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Player-controlled GPU run failed (rc=%d):\n%s\n", rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(verify_nonblank_png(png, 320u, 180u));
        const auto pj = scene::parse_json(read_text_file(rep));
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj.has_value()) {
            STRATUM_EXPECT_EQ(json_str(&(*pj), "backend"), "vulkan");
            STRATUM_EXPECT_EQ(json_str(pj->find("player"), "controlled_by"), "test_player");
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "fixed_ticks")), 600ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "live_bytes")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "vk_validation_errors")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "vk_sync_errors")), 0ULL);
        }
    }

    // 6. Multi-Cycle GPU Stability Soak on Relocated Standalone Bundle
    {
        const fs::path soak_rep = work.path / "gpu_soak.json";
        std::vector<std::string> soak_args = {
            "--headless",
            "--backend", "vulkan",
            "--width", "320",
            "--height", "180",
            "--sim-ticks", "300",
            "--soak-cycles", "2",
            "--max-p99-ratio", "10",
            "--json-report", soak_rep.string()
        };
        if (is_sanitizer) {
            soak_args.push_back("--max-rss-drift-mib");
            soak_args.push_back("0");
        }
        std::string soak_out;
        auto soak_rc = core::os_run_process(pkg_exe, soak_args, &soak_out, unrelated_cwd);
        if (!soak_rc.has_value() || *soak_rc != 0) {
            std::fprintf(stderr, "Relocated GPU Aether Frontiers --soak-cycles 2 failed (rc=%d):\n%s\n",
                         soak_rc.has_value() ? *soak_rc : -1, soak_out.c_str());
        }
        STRATUM_EXPECT_TRUE(soak_rc.has_value() && *soak_rc == 0);
        STRATUM_EXPECT_TRUE(soak_out.find("live_bytes=0") != std::string::npos);
        auto srep = scene::parse_json(read_text_file(soak_rep));
        STRATUM_EXPECT_TRUE(srep.has_value() && srep->is_object());
        if (srep.has_value()) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*srep), "soak_cycles_completed")), 2ULL);
            STRATUM_EXPECT_TRUE(json_bool(srep->find("soak_report"), "passed"));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
