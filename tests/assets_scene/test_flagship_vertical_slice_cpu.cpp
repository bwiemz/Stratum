#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/editor/recovery_journal.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/collab_world.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <atomic>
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

std::atomic<uint64_t> g_flagship_cpu_seq{0ULL};

// NVMe-backed work directory inside the build tree (never /tmp tmpfs), cleaned up on exit.
struct NvmeWorkDirGuard {
    fs::path path;
    explicit NvmeWorkDirGuard(std::string_view tag) {
        const uint64_t id = g_flagship_cpu_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = fs::path(STRATUM_TEST_BINARY_DIR) /
            ("_flagship_vs_cpu_" + std::string(tag) + "_" +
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
        if (unique_colors.size() >= 16u) {
            return true;
        }
    }
    return unique_colors.size() >= 8u;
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

STRATUM_TEST(flagship_vertical_slice_all_20_ranks_cpu_e2e) {
    NvmeWorkDirGuard work("all20");

    const fs::path cmake_exe = core::os_find_executable("cmake");
    STRATUM_EXPECT_FALSE(cmake_exe.empty());
    if (cmake_exe.empty()) return;

    const fs::path src_dir(STRATUM_TEST_SOURCE_DIR);
    const fs::path bin_dir(STRATUM_TEST_BINARY_DIR);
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

    // =========================================================================
    // STAGE 1: Rank 1 (Concurrent Scene Revision CAS), Rank 12 (WAL Recovery),
    //          & Rank 20 (Collab Leases + 3-Way Layer Merge) on Flagship Scene
    // =========================================================================
    {
        const fs::path authoring_dir = work.path / "authoring_check";
        std::error_code ec;
        fs::create_directories(authoring_dir, ec);
        const fs::path sc_path = authoring_dir / "shrine_authoring.stscene";

        auto loaded = scene::load_stscene(src_dir / "samples" / "aether_frontiers" / "scenes" / "frontier_shrine_prop.stscene");
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded.has_value()) {
            scene::SceneDocument doc = std::move(*loaded);
            scene::SceneRevision rev1{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sc_path, doc, scene::SceneWriteCondition::must_be_absent(), &rev1).has_value());
            STRATUM_EXPECT_TRUE(rev1.valid());

            // MustBeAbsent MUST reject overwrite on existing file
            scene::SaveConflictInfo conf{};
            auto dup_st = scene::save_stscene_atomic(
                sc_path, doc, scene::SceneWriteCondition::must_be_absent(), nullptr, &conf);
            STRATUM_EXPECT_FALSE(dup_st.has_value());
            STRATUM_EXPECT_EQ(dup_st.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(conf.target_already_exists);

            // ExpectedRevision succeeds on matching rev1 and advances to rev2
            scene::SceneDocument doc2 = doc;
            if (!doc2.entities.empty()) {
                doc2.entities[0].pos.y += 0.5f;
            }
            scene::SceneRevision rev2{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sc_path, doc2, scene::SceneWriteCondition::expected(rev1.token), &rev2).has_value());
            STRATUM_EXPECT_TRUE(rev2.valid() && rev2 != rev1);

            // Stale rev1 MUST be rejected with Conflict
            auto stale_st = scene::save_stscene_atomic(
                sc_path, doc, scene::SceneWriteCondition::expected(rev1.token), nullptr, &conf);
            STRATUM_EXPECT_FALSE(stale_st.has_value());
            STRATUM_EXPECT_EQ(stale_st.error().code, ErrorCode::Conflict);

            // Rank 12: WAL + Autosave + Unclean-Crash RecoveryPlan -> recover_to_disk
            editor::RecoveryJournalOptions ropts{};
            ropts.scene_path = sc_path;
            ropts.recovery_dir = authoring_dir / "recovery_store";
            ropts.autosave_edit_threshold = 1u;

            {
                editor::RecoveryJournal journal;
                STRATUM_EXPECT_TRUE(journal.open(ropts, doc2, rev2, false).has_value());
                scene::SceneDocument doc3 = doc2;
                if (!doc3.entities.empty()) {
                    doc3.entities[0].pos.x += 2.25f;
                }
                STRATUM_EXPECT_TRUE(journal.record_execute("MoveShrine", doc2, doc3, {}, {}, 0u, 1u, 0u).has_value());
                STRATUM_EXPECT_TRUE(journal.write_autosave(doc3, 1u, 0u).has_value());
                // Simulate crash: leave sentinel & WAL on disk by preserving pending recovery on close
                journal.close(true);
                // Re-write sentinel manually so build_recovery_plan sees unclean shutdown cleanly
                std::ofstream sf(ropts.recovery_dir / "session.sentinel", std::ios::binary | std::ios::trunc);
                sf << "{\"session_id\":\"sim_crash\",\"pid\":999999,\"host\":\"test\",\"start_epoch_ms\":1,\"base_revision\":\""
                   << rev2.token << "\",\"base_absent\":false}\n";
            }
            auto plan = editor::RecoveryJournal::build_recovery_plan(ropts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            if (plan.has_value()) {
                STRATUM_EXPECT_TRUE(plan->status.recovery_available);
                STRATUM_EXPECT_TRUE(plan->has_recovered_doc);
                STRATUM_EXPECT_TRUE(plan->status.wal_valid_records >= 1ULL);
            }
            auto applied = editor::RecoveryJournal::recover_to_disk(ropts, editor::RecoveryApplyMode::Strict);
            STRATUM_EXPECT_TRUE(applied.has_value() && applied->wrote_disk);
        }

        // Rank 18 DET2 Transactional Corrupt vfx_graphs Rollback Guard:
        // Corrupt asset_json or mismatched stage particle capacity MUST fail BEFORE Atomic Commit
        // and leave live SimulationSession + attached VfxGraphInstance state bit-exact!
        {
            runtime::SimulationSession sim{};
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_particles = true;
            scfg.enable_audio = false;
            scfg.enable_scripts = false;
            STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
            auto vfx_asset = particles::load_stvfx_file(
                src_dir / "samples" / "aether_frontiers" / "vfx" / "frontiers_combat_vfx.stvfx");
            STRATUM_EXPECT_TRUE(vfx_asset.has_value());
            if (vfx_asset.has_value()) {
                scene::SceneDocument sdoc{};
                sdoc.name = "VfxRollbackTest";
                scene::SceneEntity ent{};
                ent.name = "VfxHolder";
                ent.id = scene::EntityId{0x12345678ULL, 1ULL};
                ent.pos = Float3{0.0f, 1.0f, 0.0f};
                sdoc.entities.push_back(ent);
                STRATUM_EXPECT_TRUE(sim.load_scene_document(sdoc, authoring_dir).has_value());
                const ecs::Entity ve = sim.entity_map().entities.at("VfxHolder");
                STRATUM_EXPECT_TRUE(sim.particles().attach_vfx_graph(ve, *vfx_asset, "frontiers_combat_vfx.stvfx").has_value());
                for (int t = 0; t < 10; ++t) {
                    (void)sim.step_frame_simulation(1.0f / 60.0f);
                }
                const uint64_t hash_before = sim.compute_simulation_state_hash();
                auto snap_res = sim.capture_save_data();
                STRATUM_EXPECT_TRUE(snap_res.has_value());
                if (snap_res.has_value()) {
                    STRATUM_EXPECT_TRUE(snap_res->particles.has_value() &&
                                        snap_res->particles->vfx_graphs.size() == 1u);

                    // Case A: Corrupt asset_json -> MUST fail & roll back cleanly!
                    scene::SaveGameData bad_json = *snap_res;
                    bad_json.particles->vfx_graphs[0].asset_json = "{corrupt_json";
                    auto r_bad_json = sim.apply_save_data(bad_json);
                    STRATUM_EXPECT_FALSE(r_bad_json.has_value());
                    STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), hash_before);
                    STRATUM_EXPECT_TRUE(sim.particles().find_vfx_graph(ve) != nullptr);

                    // Case B: Valid asset_json, mismatched stage particle capacity -> MUST fail & roll back!
                    scene::SaveGameData bad_cap = *snap_res;
                    if (!bad_cap.particles->vfx_graphs[0].stages.empty() &&
                        !bad_cap.particles->vfx_graphs[0].stages[0].particles.empty()) {
                        bad_cap.particles->vfx_graphs[0].stages[0].particles.pop_back();
                        bad_cap.particles->vfx_graphs[0].stages[0].particle_depths.pop_back();
                        if (bad_cap.particles->vfx_graphs[0].stages[0].alive_count >
                            bad_cap.particles->vfx_graphs[0].stages[0].particles.size()) {
                            bad_cap.particles->vfx_graphs[0].stages[0].alive_count = 0u;
                        }
                    }
                    auto r_bad_cap = sim.apply_save_data(bad_cap);
                    STRATUM_EXPECT_FALSE(r_bad_cap.has_value());
                    STRATUM_EXPECT_EQ(sim.compute_simulation_state_hash(), hash_before);

                    // Case C: Negative elapsed_sec / invalid ribbon max_age rejected by validate_save_data!
                    scene::SaveGameData bad_neg = *snap_res;
                    if (!bad_neg.particles->vfx_graphs[0].stages.empty()) {
                        bad_neg.particles->vfx_graphs[0].stages[0].elapsed_sec = -0.25f;
                    }
                    STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_neg).has_value());
                }
            }
            sim.shutdown();
        }
    }

    // =========================================================================
    // STAGE 2: Install & Relocate Pure CMake SDK, Audit Zero Hardcoded Paths,
    //          Build samples/aether_frontiers Externally (-j2) & Validate Assets
    // =========================================================================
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
    }

    // Copy samples/aether_frontiers outside repo, audit zero internal paths, build externally (-j2)
    {
        copy_tree_with_perms(src_dir / "samples" / "aether_frontiers", ext_src);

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
            std::fprintf(stderr, "Aether Frontiers external configure failed (rc=%d):\n%s\n",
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
            std::fprintf(stderr, "Aether Frontiers external build failed (rc=%d):\n%s\n",
                         bld_rc.has_value() ? *bld_rc : -1, bld_out.c_str());
        }
        STRATUM_EXPECT_TRUE(bld_rc.has_value() && *bld_rc == 0);

        std::vector<std::string> val_args = {
            "--build", ext_build.string(), "--target", "frontiers_validate_assets", "--parallel", "2"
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

    // Copy standalone bundle + relocated CLI, then DELETE build, source copy, AND relocated SDK!
    const fs::path pkg_dir = work.path / "standalone_pkg";
    const fs::path reloc_cli = work.path / "reloc_cli_bin" / cli_name;
    {
        const fs::path bin_root = game_exe.parent_path();
        std::error_code ec;
        fs::create_directories(pkg_dir, ec);
        fs::copy_file(game_exe, pkg_dir / exe_name, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
        fs::permissions(pkg_dir / exe_name, fs::status(game_exe, ec).permissions(), fs::perm_options::replace, ec);
#endif
        for (const char* sub : {"plugins", "world", "scenes", "materials", "vfx", "ai", "scripts", "shaders"}) {
            copy_tree_with_perms(bin_root / sub, pkg_dir / sub);
        }
        for (const char* launcher : {"run.sh", "run.command", "run.bat"}) {
            if (fs::is_regular_file(bin_root / launcher, ec)) {
                fs::copy_file(bin_root / launcher, pkg_dir / launcher, fs::copy_options::overwrite_existing, ec);
            }
        }
        fs::create_directories(reloc_cli.parent_path(), ec);
        fs::copy_file(installed_cli, reloc_cli, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
        fs::permissions(reloc_cli, fs::status(installed_cli, ec).permissions(), fs::perm_options::replace, ec);
#endif
        fs::remove_all(ext_build, ec);
        fs::remove_all(ext_src, ec);
        fs::remove_all(sdk_moved, ec);
    }
    const fs::path pkg_exe = pkg_dir / exe_name;

    // =========================================================================
    // STAGE 3: Full Chained All-20-Rank Run on Relocated Standalone Bundle
    //          (Software RHI, Save/Reload, Cook, MP Scale, PNG Readback, Budgets)
    // =========================================================================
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
    const bool strict_release_perf = (!is_debug_build && !is_sanitizer);
    const uint32_t stage3_w = strict_release_perf ? 320u : 128u;
    const uint32_t stage3_h = strict_release_perf ? 180u : 72u;

    const fs::path golden_trace = work.path / "golden.sttrace";
    const fs::path full_report = work.path / "full_cpu_report.json";
    const fs::path frame_png = work.path / "frame_cpu.png";
    const fs::path cache_dir = work.path / "pso_cache_cpu";
    std::string stage3_hash60;
    {
        std::vector<std::string> run_args = {
            "--headless",
            "--backend", "software",
            "--width", std::to_string(stage3_w),
            "--height", std::to_string(stage3_h),
            "--sim-ticks", "300",
            "--verify-completion",
            "--verify-save-reload",
            "--cook-verify",
            "--mp-scale-check",
            "--cache-dir", cache_dir.string(),
            "--debug-trace", golden_trace.string(),
            "--dump-png", frame_png.string(),
            "--json-report", full_report.string()
        };
        if (strict_release_perf) {
            run_args.push_back("--check-budget");
            run_args.push_back("--budget-dir");
            run_args.push_back(budgets_copy.string());
        } else {
            run_args.push_back("--render-interval");
            run_args.push_back("20");
        }
        std::string out;
        auto rc = core::os_run_process(pkg_exe, run_args, &out, unrelated_cwd);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Relocated CPU Aether Frontiers full run failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);
        STRATUM_EXPECT_TRUE(verify_nonblank_png(frame_png, stage3_w, stage3_h));

        auto parsed = scene::parse_json(read_text_file(full_report));
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed.has_value()) {
            const auto* r = &(*parsed);
            STRATUM_EXPECT_TRUE(json_bool(r, "passed"));
            STRATUM_EXPECT_TRUE(json_bool(r, "victory"));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(r, "fixed_ticks")), 300ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(r, "live_bytes")), 0ULL);
            stage3_hash60 = json_str(r, "state_hash");

            const auto* w = r->find("world");
            STRATUM_EXPECT_TRUE(w && w->is_object());
            STRATUM_EXPECT_TRUE(json_num(w, "world_size_m") >= 4000.0);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(w, "biome_count_present")), 5ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(w, "settlement_count")), 2ULL);
            STRATUM_EXPECT_TRUE(json_num(w, "scatter_instances") >= 15000.0);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(w, "scatter_violations")), 0ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(w, "baked_cells")), 16ULL);
            STRATUM_EXPECT_TRUE(json_num(w, "collab_layers_committed") >= 2.0);
            STRATUM_EXPECT_TRUE(json_num(w, "collab_leases_verified") >= 2.0);
            STRATUM_EXPECT_TRUE(json_num(w, "lwc_rebase_count") >= 3.0);
            STRATUM_EXPECT_TRUE(json_num(w, "hero_distance_traveled_m") >= 1500.0);

            const auto* gp = r->find("gameplay");
            STRATUM_EXPECT_TRUE(gp && gp->is_object());
            STRATUM_EXPECT_TRUE(json_num(gp, "active_npcs") >= 64.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "retarget_bones_mapped") >= 6.0);
            STRATUM_EXPECT_TRUE(json_bool(gp, "control_rig_6nodes_ok"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "warp_ledge_vault_ok"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "warp_melee_gap_ok"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "warp_paired_finisher_ok"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "warp_shrine_activate_ok"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "barricade_breached"));
            STRATUM_EXPECT_TRUE(json_num(gp, "chunks_fractured") >= 3.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "chunks_collapsed") >= 1.0);
            STRATUM_EXPECT_TRUE(json_bool(gp, "nav_pre_breach_blocked"));
            STRATUM_EXPECT_TRUE(json_bool(gp, "nav_post_breach_open"));
            STRATUM_EXPECT_TRUE(json_num(gp, "debris_spawned") >= 4.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "foliage_bends") >= 1.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "water_ripples") >= 1.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "water_mesh_verts") > 0.0);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(gp, "vfx_stages")), 5ULL);
            STRATUM_EXPECT_TRUE(json_num(gp, "vfx_spawned") > 0.0);
            STRATUM_EXPECT_TRUE(json_num(gp, "vfx_ribbon_verts") > 0.0);
            STRATUM_EXPECT_TRUE(json_bool(gp, "shrine_activated"));
            STRATUM_EXPECT_TRUE(json_num(gp, "plugins_loaded") >= 1.0);

            const auto* up = r->find("upscaler");
            const auto* evidence = up ? up->find("evidence") : nullptr;
            const auto upscaler_check = [&](const char* name) -> std::string {
                const auto* item = evidence ? evidence->find(name) : nullptr;
                const auto* state = item ? item->find("state") : nullptr;
                return state ? state->string_val : "missing";
            };
            // Without a GPU only the logic can be checked, and the report must not claim more.
            STRATUM_EXPECT_EQ(upscaler_check("simulated_recovery"), std::string("passed"));
            STRATUM_EXPECT_EQ(upscaler_check("vendor_initialization"), std::string("unavailable"));
            STRATUM_EXPECT_EQ(upscaler_check("vendor_dispatch"), std::string("unavailable"));
            STRATUM_EXPECT_EQ(upscaler_check("hardware_fallback_image"), std::string("unavailable"));

            const auto* ph = r->find("pipeline_hitch");
            STRATUM_EXPECT_TRUE(ph && ph->is_object());
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(ph, "sync_compile_stalls")), 0ULL);

            const auto* cp = r->find("content_pipeline");
            STRATUM_EXPECT_TRUE(cp && cp->is_object() && json_bool(cp, "ok"));
            STRATUM_EXPECT_NEAR(json_num(cp, "warm_hit_rate"), 1.0, 1e-6);

            const auto* mp = r->find("mp_scale");
            STRATUM_EXPECT_TRUE(mp && mp->is_object() && json_bool(mp, "passed"));
            STRATUM_EXPECT_TRUE(json_num(mp, "clients") >= 64.0);
        }
    }

    // Negative: a run that renders nothing past warm-up measured no performance, so the budget
    // gate must fail the game instead of reporting 0 ms at 100% headroom.
    {
        const fs::path sparse_rep = work.path / "budget_without_samples.json";
        std::string out;
        auto rc = core::os_run_process(
            pkg_exe,
            {
                "--headless", "--backend", "software",
                "--width", "64", "--height", "64",
                "--sim-ticks", "300", "--render-interval", "1000",
                "--check-budget", "--budget-dir", budgets_copy.string(),
                "--json-report", sparse_rep.string()
            },
            &out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
        STRATUM_EXPECT_TRUE(out.find("Budget Gate: FAIL") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos); // only the perf verdict fails
        auto pj = scene::parse_json(read_text_file(sparse_rep));
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj.has_value()) {
            const auto* perf = pj->find("perf");
            STRATUM_EXPECT_FALSE(json_bool(&(*pj), "passed"));
            STRATUM_EXPECT_TRUE(perf && perf->is_object());
            STRATUM_EXPECT_FALSE(json_bool(perf, "budget_passed"));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(perf, "measured_frames")), 0ULL);
        }
    }

    // Negative: a multiplayer load check that misses its limit fails the game, but keeps everything it measured
    // and does not keep the rest of the game from running.
    {
        const fs::path mp_rep = work.path / "mp_scale_too_slow.json";
        std::string out;
        auto rc = core::os_run_process(
            pkg_exe,
            {
                "--headless", "--backend", "software",
                "--width", "64", "--height", "64",
                "--sim-ticks", "30", "--render-interval", "30",
                "--mp-scale-check", "--mp-max-tick-p99-ms", "0.0001",
                "--json-report", mp_rep.string()
            },
            &out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 1);
        STRATUM_EXPECT_TRUE(out.find("Multiplayer load check: server_tick_p99_ms=") != std::string::npos);
        auto pj = scene::parse_json(read_text_file(mp_rep));
        STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
        if (pj.has_value()) {
            STRATUM_EXPECT_FALSE(json_bool(&(*pj), "passed"));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "fixed_ticks")), 30ULL);
            const auto* mp = pj->find("mp_scale");
            STRATUM_EXPECT_TRUE(mp && mp->is_object() && !json_bool(mp, "passed"));
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(mp, "clients")), 64ULL);
            STRATUM_EXPECT_TRUE(json_num(mp, "server_tick_p99_ms") > 0.0);
            STRATUM_EXPECT_TRUE(json_num(mp, "aoi_cull_ratio") > 0.5);
            STRATUM_EXPECT_TRUE(json_num(mp, "lag_comp_hits_verified") > 0.0);
            const auto* outcome = mp ? mp->find("outcome") : nullptr;
            STRATUM_EXPECT_TRUE(outcome && outcome->is_string() && outcome->string_val == "too_slow");
        }
    }

    // =========================================================================
    // STAGE 4: Rank 2 Exact Fixed-Tick Parity Across 30 / 60 / 120 FPS + Odd 179
    // =========================================================================
    {
        std::string hash30;
        const std::string& hash60 = stage3_hash60;
        std::string hash120;
        for (const char* fps_str : {"30", "120"}) {
            const fs::path rep = work.path / (std::string("parity_") + fps_str + ".json");
            std::string out;
            auto rc = core::os_run_process(
                pkg_exe,
                {
                    "--headless", "--backend", "software",
                    "--width", "64", "--height", "64",
                    "--sim-ticks", "300", "--fps", fps_str,
                    "--render-interval", "30",
                    "--verify-completion",
                    "--json-report", rep.string()
                },
                &out,
                unrelated_cwd);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto pj = scene::parse_json(read_text_file(rep));
            STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
            if (pj.has_value()) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "fixed_ticks")), 300ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "live_bytes")), 0ULL);
                const std::string h = json_str(&(*pj), "state_hash");
                if (std::string_view(fps_str) == "30") hash30 = h;
                else hash120 = h;
            }
        }
        STRATUM_EXPECT_FALSE(hash30.empty());
        STRATUM_EXPECT_EQ(hash30, hash60);
        STRATUM_EXPECT_EQ(hash60, hash120);

        // Odd non-multiple tick budget: --sim-ticks 179 --fps 30 -> exact 179 ticks (zero overshoot!)
        const fs::path odd_rep = work.path / "odd_179.json";
        std::string odd_out;
        auto odd_rc = core::os_run_process(
            pkg_exe,
            {
                "--headless", "--backend", "software",
                "--width", "64", "--height", "64",
                "--sim-ticks", "179", "--fps", "30",
                "--render-interval", "30",
                "--json-report", odd_rep.string()
            },
            &odd_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(odd_rc.has_value() && *odd_rc == 0);
        auto odd_j = scene::parse_json(read_text_file(odd_rep));
        STRATUM_EXPECT_TRUE(odd_j.has_value() && odd_j->is_object());
        if (odd_j.has_value()) {
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*odd_j), "fixed_ticks")), 179ULL);
            STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*odd_j), "live_bytes")), 0ULL);
        }
    }

    // =========================================================================
    // STAGE 4b: The player-controlled game: a test player uses the real controls, and its
    //           recorded input leads to the same game at another frame rate.
    // =========================================================================
    {
        const auto play = [&](const char* name, std::vector<std::string> args) {
            const fs::path rep = work.path / (std::string("player_") + name + ".json");
            args.insert(args.begin(), {"--headless", "--backend", "software", "--width", "64", "--height", "64",
                                       "--render-interval", "60", "--json-report", rep.string()});
            std::string out;
            const auto rc = core::os_run_process(pkg_exe, args, &out, unrelated_cwd);
            if (!rc.has_value() || *rc != 0) {
                std::fprintf(stderr, "Player-controlled run '%s' failed (rc=%d):\n%s\n", name,
                             rc.has_value() ? *rc : -1, out.c_str());
            }
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto pj = scene::parse_json(read_text_file(rep));
            STRATUM_EXPECT_TRUE(pj.has_value() && pj->is_object());
            if (pj.has_value()) STRATUM_EXPECT_EQ(static_cast<uint64_t>(json_num(&(*pj), "live_bytes")), 0ULL);
            return pj.has_value() ? std::move(*pj) : scene::JsonValue::make_object();
        };

        const std::string recorded = (work.path / "player.streplay").string();
        const scene::JsonValue rec =
            play("recorded", {"--player-bot", "--sim-ticks", "600", "--replay-out", recorded});
        const scene::JsonValue again = play("replayed", {"--player", "--fps", "30", "--replay-in", recorded});
        STRATUM_EXPECT_EQ(json_str(rec.find("player"), "controlled_by"), std::string("test_player"));
        STRATUM_EXPECT_EQ(json_str(again.find("player"), "controlled_by"), std::string("replay"));
        STRATUM_EXPECT_TRUE(json_num(rec.find("player"), "play_time_s") > 9.9);
        STRATUM_EXPECT_FALSE(json_str(rec.find("player"), "state_hash").empty());
        STRATUM_EXPECT_EQ(json_str(rec.find("player"), "state_hash"), json_str(again.find("player"), "state_hash"));
        STRATUM_EXPECT_EQ(json_str(&rec, "state_hash"), json_str(&again, "state_hash"));
        STRATUM_EXPECT_TRUE(json_str(&rec, "state_hash") != stage3_hash60); // not the scripted run

        // The whole game takes two and a half minutes of game time, too long for slow builds.
        if (strict_release_perf) {
            const scene::JsonValue won = play("won", {"--player-bot"});
            STRATUM_EXPECT_TRUE(json_bool(won.find("player"), "victory"));
            STRATUM_EXPECT_TRUE(json_bool(won.find("player"), "menu_save_load_ok"));
        }
    }

    // =========================================================================
    // STAGE 5: Rank 19 AI Gameplay Debugger Fault Injection, Diff & Repro Bundle
    // =========================================================================
    {
        const fs::path fault_trace = work.path / "fault_165.sttrace";
        const fs::path repro_dir = work.path / "repro_165";
        std::string fault_out;
        auto fault_rc = core::os_run_process(
            pkg_exe,
            {
                "--headless", "--backend", "software",
                "--width", "64", "--height", "64",
                "--sim-ticks", "300",
                "--render-interval", "30",
                "--debug-fault-tick", "165",
                "--debug-trace", fault_trace.string(),
                "--verify-completion"
            },
            &fault_out,
            unrelated_cwd);
        STRATUM_EXPECT_TRUE(fault_rc.has_value() && *fault_rc == 1);
        STRATUM_EXPECT_TRUE(fault_out.find("live_bytes=0") != std::string::npos);

        std::string diff_out;
        auto diff_rc = core::os_run_process(
            reloc_cli,
            {
                "debug-trace",
                "--trace", fault_trace.string(),
                "--baseline", golden_trace.string(),
                "--diff",
                "--why-failed",
                "--export-repro", repro_dir.string(),
                "--json"
            },
            &diff_out,
            unrelated_cwd);
        if (!diff_rc.has_value() || *diff_rc != 0) {
            std::fprintf(stderr, "stratum debug-trace --diff failed (rc=%d):\n%s\n",
                         diff_rc.has_value() ? *diff_rc : -1, diff_out.c_str());
        }
        STRATUM_EXPECT_TRUE(diff_rc.has_value() && *diff_rc == 0);
        STRATUM_EXPECT_TRUE(diff_out.find("165") != std::string::npos);

        // Audit portable repro bundle: exists and contains ZERO host absolute paths!
        std::error_code ec;
        STRATUM_EXPECT_TRUE(fs::is_directory(repro_dir, ec));
        size_t repro_files = 0u;
        for (const auto& entry : fs::recursive_directory_iterator(repro_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            ++repro_files;
            const std::string content = read_text_file(entry.path());
            STRATUM_EXPECT_FALSE(contains_path_token(content, work.path));
            STRATUM_EXPECT_FALSE(contains_path_token(content, src_dir));
            STRATUM_EXPECT_FALSE(contains_path_token(content, bin_dir));
        }
        STRATUM_EXPECT_TRUE(repro_files >= 2u);
    }

    // =========================================================================
    // STAGE 6: Rank 8 Bounded Multi-Cycle Stability Soak on Relocated Bundle
    // =========================================================================
    {
        const fs::path soak_rep = work.path / "soak_cpu.json";
        std::vector<std::string> soak_args = {
            "--headless", "--backend", "software",
            "--width", "64", "--height", "64",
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
            std::fprintf(stderr, "Relocated CPU Aether Frontiers --soak-cycles 2 failed (rc=%d):\n%s\n",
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
