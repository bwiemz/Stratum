#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

struct TempDirGuard {
    fs::path path;

    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        const uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

SceneDocument make_base_scene() {
    auto res = SceneBuilder("Rank2RevisionScene")
        .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 1.0f, 0.0f}, 60.0f)
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.90f}, 3.0f)
        .entity("Floor")
            .scale(20.0f, 1.0f, 20.0f)
            .mesh("proc://plane")
            .pbr({0.35f, 0.40f, 0.45f}, 0.65f, 0.05f)
        .entity("EntityA")
            .pos(0.0f, 1.0f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.85f, 0.25f, 0.20f}, 0.40f, 0.10f)
        .entity("EntityB")
            .pos(4.0f, 1.0f, 0.0f)
            .mesh("proc://sphere")
            .pbr({0.20f, 0.55f, 0.90f}, 0.30f, 0.20f)
        .build();
    return *res;
}

bool has_sidecar_lock_or_tmp_files(const fs::path& dir) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.find(".lock") != std::string::npos || name.find(".tmp") != std::string::npos) {
            return true;
        }
    }
    return false;
}

const SceneEntity* find_entity(const SceneDocument& doc, std::string_view name) {
    for (const SceneEntity& e : doc.entities) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

SceneEntity* find_entity_mut(SceneDocument& doc, std::string_view name) {
    for (SceneEntity& e : doc.entities) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

} // namespace

STRATUM_TEST(scene_revision_hash_determinism_and_parse) {
    TempDirGuard tmp("r2_rev_det");
    const fs::path scene_path = tmp.path / "det.stscene";

    {
        const SceneDocument doc = make_base_scene();
        const SceneRevision r1 = compute_scene_revision(doc);
        const SceneRevision r2 = compute_scene_revision(doc);
        STRATUM_EXPECT_TRUE(r1.valid());
        STRATUM_EXPECT_EQ(r1.token.size(), 20u);
        STRATUM_EXPECT_TRUE(r1.token.starts_with("rev:"));
        STRATUM_EXPECT_EQ(r1, r2);

        // Save with hand-authored comments prepended -> canonical disk revision must still match r1!
        const std::string raw = "# Hand-authored comment header\n\n" + format_stscene(doc);
        {
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
        }
        auto disk_rev = read_scene_revision(scene_path);
        STRATUM_EXPECT_TRUE(disk_rev.has_value());
        if (disk_rev) {
            STRATUM_EXPECT_EQ(*disk_rev, r1);
        }

        // Uppercase hex parses & normalizes to lowercase
        std::string upper = r1.token;
        for (size_t i = 4u; i < upper.size(); ++i) {
            if (upper[i] >= 'a' && upper[i] <= 'f') {
                upper[i] = static_cast<char>(upper[i] - 'a' + 'A');
            }
        }
        auto parsed = parse_scene_revision(upper);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            STRATUM_EXPECT_EQ(*parsed, r1);
        }

        // Invalid tokens rejected cleanly
        STRATUM_EXPECT_FALSE(parse_scene_revision("").has_value());
        STRATUM_EXPECT_FALSE(parse_scene_revision("rev:1234").has_value());
        STRATUM_EXPECT_FALSE(parse_scene_revision("bad:0123456789abcdef").has_value());
        STRATUM_EXPECT_FALSE(parse_scene_revision("rev:0123456789abcdeg").has_value());

        // Mutation changes revision deterministically
        SceneDocument modified = doc;
        modified.entities[1].pos.x = 7.5f;
        const SceneRevision r_mod = compute_scene_revision(modified);
        STRATUM_EXPECT_NE(r_mod.token, r1.token);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_atomic_cas_and_stale_lock_recovery) {
    TempDirGuard tmp("r2_cas_lock");
    const fs::path scene_path = tmp.path / "cas.stscene";

    {
        SceneDocument doc = make_base_scene();
        SceneRevision rev0{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, doc, {}, &rev0).has_value());
        STRATUM_EXPECT_TRUE(rev0.valid());
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 1. Matching CAS succeeds and advances revision
        SceneDocument doc1 = doc;
        find_entity_mut(doc1, "EntityA")->pos = Float3{2.0f, 1.0f, 0.0f};
        SceneRevision rev1{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, doc1, rev0.token, &rev1).has_value());
        STRATUM_EXPECT_NE(rev1.token, rev0.token);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 2. Stale expected_disk_rev returns ErrorCode::Conflict with structured info and leaves disk untouched
        SceneDocument doc2 = doc;
        find_entity_mut(doc2, "EntityA")->pos = Float3{99.0f, 1.0f, 0.0f};
        SaveConflictInfo cinfo{};
        Status conflict_st = save_stscene_atomic(scene_path, doc2, rev0.token, nullptr, &cinfo);
        STRATUM_EXPECT_FALSE(conflict_st.has_value());
        STRATUM_EXPECT_EQ(conflict_st.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(cinfo.expected_revision, rev0.token);
        STRATUM_EXPECT_EQ(cinfo.actual_revision, rev1.token);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        auto disk_check = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(disk_check.has_value());
        STRATUM_EXPECT_NEAR(find_entity(*disk_check, "EntityA")->pos.x, 2.0f, 1e-4f);

        // 3. Stale-PID lock recovery: fake crashed process lock file is automatically reclaimed
        const fs::path lock_path = SceneFileLock::lock_path_for(scene_path);
        {
            std::ofstream lfs(lock_path, std::ios::binary | std::ios::trunc);
            lfs << "pid=99999999\nseq=1\ntime_ms=1000\n";
        }
        STRATUM_EXPECT_TRUE(fs::exists(lock_path));

        SceneDocument doc3 = doc1;
        find_entity_mut(doc3, "EntityB")->pos = Float3{5.0f, 2.0f, -1.0f};
        SceneRevision rev2{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, doc3, rev1.token, &rev2).has_value());
        STRATUM_EXPECT_NE(rev2.token, rev1.token);
        STRATUM_EXPECT_FALSE(fs::exists(lock_path));
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 4. Stale-age lock recovery (even if PID matches current process, expired timestamp is reclaimed)
        {
            std::ofstream lfs(lock_path, std::ios::binary | std::ios::trunc);
            lfs << "pid=" << core::os_pid() << "\nseq=2\ntime_ms=1\n";
        }
        SceneLockOptions fast_stale{};
        fast_stale.timeout_ms = 1000u;
        fast_stale.stale_age_ms = 100u;
        fast_stale.retry_sleep_ms = 2u;

        SceneDocument doc4 = doc3;
        find_entity_mut(doc4, "EntityB")->pos = Float3{6.0f, 2.0f, -1.0f};
        SceneRevision rev3{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, doc4, rev2.token, &rev3, nullptr, fast_stale).has_value());
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 5. Active lock held by another thread respects timeout_ms cleanly and releases on unlock
        auto held_lock = SceneFileLock::acquire(scene_path);
        STRATUM_EXPECT_TRUE(held_lock.has_value() && held_lock->is_locked());
        STRATUM_EXPECT_TRUE(fs::exists(lock_path));

        std::atomic<bool> timed_out{false};
        std::thread contender([&]() {
            SceneLockOptions short_opts{};
            short_opts.timeout_ms = 60u;
            short_opts.stale_age_ms = 60000u;
            short_opts.retry_sleep_ms = 5u;
            auto st = save_stscene_atomic(scene_path, doc4, rev3.token, nullptr, nullptr, short_opts);
            timed_out.store(!st.has_value(), std::memory_order_release);
        });
        contender.join();
        STRATUM_EXPECT_TRUE(timed_out.load(std::memory_order_acquire));

        held_lock->unlock();
        STRATUM_EXPECT_FALSE(fs::exists(lock_path));
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_three_way_merge_disjoint_and_conflicts) {
    {
        const SceneDocument base = make_base_scene();

        // 1. Disjoint entity, subfield, settings, camera, light, and add edits auto-merge with 0 conflicts
        SceneDocument local = base;
        find_entity_mut(local, "EntityA")->pos = Float3{1.5f, 2.5f, 3.5f};
        find_entity_mut(local, "EntityA")->material->albedo = Float4{0.1f, 0.9f, 0.2f, 1.0f};
        local.settings.fog_density = 0.04f;
        local.cameras[0].fov = 72.0f;

        SceneDocument remote = base;
        find_entity_mut(remote, "EntityA")->material->roughness = 0.85f; // same entity, disjoint subfield!
        find_entity_mut(remote, "EntityB")->pos = Float3{-4.0f, 3.0f, 2.0f};
        remote.lights[0].intensity = 5.5f;
        remote.settings.ambient = Float3{0.2f, 0.2f, 0.3f};
        SceneEntity added{};
        added.name = "EntityC";
        added.pos = Float3{8.0f, 0.5f, -2.0f};
        added.mesh = "proc://cylinder";
        added.material = SceneMaterial{};
        remote.entities.push_back(added);

        const SceneMergeResult ok_merge = merge_scene_documents(base, local, remote);
        STRATUM_EXPECT_FALSE(ok_merge.has_conflicts());
        STRATUM_EXPECT_TRUE(validate_scene(ok_merge.merged_doc).has_value());

        const SceneEntity* ma = find_entity(ok_merge.merged_doc, "EntityA");
        const SceneEntity* mb = find_entity(ok_merge.merged_doc, "EntityB");
        const SceneEntity* mc = find_entity(ok_merge.merged_doc, "EntityC");
        STRATUM_EXPECT_TRUE(ma != nullptr && mb != nullptr && mc != nullptr);
        if (ma && mb && mc) {
            STRATUM_EXPECT_NEAR(ma->pos.x, 1.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->material->albedo.y, 0.9f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->material->roughness, 0.85f, 1e-4f);
            STRATUM_EXPECT_NEAR(mb->pos.x, -4.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(mc->pos.x, 8.0f, 1e-4f);
        }
        STRATUM_EXPECT_NEAR(ok_merge.merged_doc.settings.fog_density, 0.04f, 1e-5f);
        STRATUM_EXPECT_NEAR(ok_merge.merged_doc.settings.ambient.z, 0.3f, 1e-5f);
        STRATUM_EXPECT_NEAR(ok_merge.merged_doc.cameras[0].fov, 72.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(ok_merge.merged_doc.lights[0].intensity, 5.5f, 1e-4f);

        // 2. Convergent identical edits produce 0 conflicts
        SceneDocument local_same = base;
        SceneDocument remote_same = base;
        find_entity_mut(local_same, "EntityA")->pos = Float3{3.0f, 3.0f, 3.0f};
        find_entity_mut(remote_same, "EntityA")->pos = Float3{3.0f, 3.0f, 3.0f};
        const SceneMergeResult conv = merge_scene_documents(base, local_same, remote_same);
        STRATUM_EXPECT_FALSE(conv.has_conflicts());
        STRATUM_EXPECT_NEAR(find_entity(conv.merged_doc, "EntityA")->pos.x, 3.0f, 1e-4f);

        // 3. Overlapping edits on same entity/field + camera + light + delete-vs-modify emit structured conflicts
        SceneDocument local_c = base;
        find_entity_mut(local_c, "EntityA")->pos = Float3{10.0f, 1.0f, 0.0f};
        find_entity_mut(local_c, "EntityB")->pos = Float3{4.0f, 9.0f, 0.0f}; // modified locally
        local_c.cameras[0].fov = 55.0f;

        SceneDocument remote_c = base;
        find_entity_mut(remote_c, "EntityA")->pos = Float3{-10.0f, 1.0f, 0.0f}; // conflicts with local pos
        std::erase_if(remote_c.entities, [](const SceneEntity& e) { return e.name == "EntityB"; }); // deleted remotely
        remote_c.cameras[0].fov = 80.0f; // conflicts with local fov

        const SceneMergeResult cm = merge_scene_documents(base, local_c, remote_c);
        STRATUM_EXPECT_TRUE(cm.has_conflicts());
        STRATUM_EXPECT_EQ(cm.conflicts.size(), 3u);

        bool saw_pos = false;
        bool saw_del = false;
        bool saw_cam = false;
        for (const SceneMergeConflict& c : cm.conflicts) {
            if (c.entity_name == "EntityA" && c.field == "pos") {
                saw_pos = true;
                STRATUM_EXPECT_TRUE(c.local_value.find("10") != std::string::npos);
                STRATUM_EXPECT_TRUE(c.remote_value.find("-10") != std::string::npos);
            } else if (c.entity_name == "EntityB" && c.field == "entity") {
                saw_del = true;
                STRATUM_EXPECT_EQ(c.local_value, std::string("<modified>"));
                STRATUM_EXPECT_EQ(c.remote_value, std::string("<deleted>"));
            } else if (c.entity_name == "camera:MainCam" && c.field == "fov") {
                saw_cam = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_pos);
        STRATUM_EXPECT_TRUE(saw_del);
        STRATUM_EXPECT_TRUE(saw_cam);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_cli_expected_revision_cas) {
    TempDirGuard tmp("r2_cli_cas");
    const fs::path scene_path = tmp.path / "cli_cas.stscene";

    {
        const SceneDocument base = make_base_scene();
        SceneRevision rev0{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, base, {}, &rev0).has_value());

        // Inspect JSON & text include canonical revision
        auto insp_json = cli::cmd_inspect(scene_path, true);
        STRATUM_EXPECT_TRUE(insp_json.has_value());
        STRATUM_EXPECT_TRUE(insp_json->find(rev0.token) != std::string::npos);

        // cmd_add with matching expected_revision succeeds and returns new revision
        std::string rev1;
        cli::AddEntityOptions add_opts{};
        add_opts.name = "CliProp";
        add_opts.mesh = "proc://cube";
        add_opts.pos = Float3{1.0f, 0.5f, 2.0f};
        add_opts.expected_revision = rev0.token;
        add_opts.out_new_revision = &rev1;
        STRATUM_EXPECT_TRUE(cli::cmd_add(scene_path, add_opts).has_value());
        STRATUM_EXPECT_NE(rev1, rev0.token);

        // cmd_set with STALE expected_revision (rev0) fails with Conflict without modifying disk
        Status stale_set = cli::cmd_set(scene_path, "EntityA", "pos", "9,9,9", rev0.token);
        STRATUM_EXPECT_FALSE(stale_set.has_value());
        STRATUM_EXPECT_EQ(stale_set.error().code, ErrorCode::Conflict);

        // cmd_set with CURRENT expected_revision (rev1) succeeds
        std::string rev2;
        STRATUM_EXPECT_TRUE(cli::cmd_set(scene_path, "EntityA", "pos", "3,2,1", rev1, &rev2).has_value());
        STRATUM_EXPECT_NE(rev2, rev1);

        // cmd_remove with stale revision fails with Conflict; with current revision succeeds
        Status stale_rm = cli::cmd_remove(scene_path, "CliProp", rev1);
        STRATUM_EXPECT_FALSE(stale_rm.has_value());
        STRATUM_EXPECT_EQ(stale_rm.error().code, ErrorCode::Conflict);

        std::string rev3;
        STRATUM_EXPECT_TRUE(cli::cmd_remove(scene_path, "CliProp", rev2, &rev3).has_value());
        STRATUM_EXPECT_NE(rev3, rev2);

        // CLI argv dispatch with `--expected-revision`
        std::string c0 = "stratum", c1 = "set", c2 = scene_path.string();
        std::string c3 = "EntityB", c4 = "pos", c5 = "7,1,0";
        std::string c6 = "--expected-revision", c7 = rev2; // stale!
        char* stale_argv[] = {c0.data(), c1.data(), c2.data(), c3.data(), c4.data(), c5.data(), c6.data(), c7.data()};
        STRATUM_EXPECT_NE(cli::run_authoring_cli(8, stale_argv), 0);

        c7 = rev3; // current!
        STRATUM_EXPECT_EQ(cli::run_authoring_cli(8, stale_argv), 0);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_multithreaded_concurrent_writers_tsan) {
    TempDirGuard tmp("r2_mt_stress");
    const fs::path scene_path = tmp.path / "stress.stscene";

    {
        const SceneDocument base = make_base_scene();
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, base).has_value());

        constexpr uint32_t kWriterThreads = 4u;
        constexpr uint32_t kCasThreads = 2u;
        constexpr uint32_t kReaderThreads = 2u;
        constexpr uint32_t kIterations = 25u;

        std::atomic<uint32_t> write_failures{0u};
        std::atomic<uint32_t> cas_successes{0u};
        std::atomic<uint32_t> cas_conflicts{0u};
        std::atomic<uint32_t> read_corruptions{0u};
        std::atomic<bool> stop_readers{false};

        std::vector<std::thread> threads;

        // Concurrent readers continuously parse & verify canonical revision (zero torn/corrupt files!)
        for (uint32_t r = 0u; r < kReaderThreads; ++r) {
            threads.emplace_back([&]() {
                while (!stop_readers.load(std::memory_order_acquire)) {
                    auto loaded = load_stscene(scene_path);
                    if (!loaded || !validate_scene(*loaded).has_value()) {
                        read_corruptions.fetch_add(1u, std::memory_order_relaxed);
                    }
                    std::this_thread::yield();
                }
            });
        }

        // Unconditional atomic writers (each mutates its own position)
        for (uint32_t w = 0u; w < kWriterThreads; ++w) {
            threads.emplace_back([&, w]() {
                SceneDocument local_doc = base;
                for (uint32_t i = 0u; i < kIterations; ++i) {
                    local_doc.entities[1].pos.x = static_cast<float>(w * 100u + i);
                    if (!save_stscene_atomic(scene_path, local_doc).has_value()) {
                        write_failures.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            });
        }

        // Optimistic CAS read-modify-write contenders
        for (uint32_t c = 0u; c < kCasThreads; ++c) {
            threads.emplace_back([&, c]() {
                for (uint32_t i = 0u; i < kIterations; ++i) {
                    auto disk_doc = load_stscene(scene_path);
                    if (!disk_doc) {
                        write_failures.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    const SceneRevision expected = compute_scene_revision(*disk_doc);
                    disk_doc->entities[2].pos.y = 1.0f + static_cast<float>(c * 50u + i) * 0.1f;
                    Status st = save_stscene_atomic(scene_path, *disk_doc, expected.token);
                    if (st) {
                        cas_successes.fetch_add(1u, std::memory_order_relaxed);
                    } else if (st.error().code == ErrorCode::Conflict) {
                        cas_conflicts.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        write_failures.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            });
        }

        for (size_t i = kReaderThreads; i < threads.size(); ++i) {
            threads[i].join();
        }
        stop_readers.store(true, std::memory_order_release);
        for (size_t i = 0u; i < kReaderThreads; ++i) {
            threads[i].join();
        }

        STRATUM_EXPECT_EQ(write_failures.load(), 0u);
        STRATUM_EXPECT_EQ(read_corruptions.load(), 0u);
        STRATUM_EXPECT_EQ(cas_successes.load() + cas_conflicts.load(), kCasThreads * kIterations);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // Phase 2: Deterministic CAS-only retry contention (4 CAS writers each commit N updates + 2 readers)
        constexpr uint32_t kCasOnlyThreads = 4u;
        constexpr uint32_t kCommitsPerThread = 10u;
        std::atomic<uint32_t> cas_only_commits{0u};
        std::atomic<uint32_t> cas_only_failures{0u};
        std::atomic<uint32_t> cas_only_corruptions{0u};
        std::atomic<bool> stop_p2_readers{false};

        std::vector<std::thread> p2_threads;
        for (uint32_t r = 0u; r < kReaderThreads; ++r) {
            p2_threads.emplace_back([&]() {
                while (!stop_p2_readers.load(std::memory_order_acquire)) {
                    auto loaded = load_stscene(scene_path);
                    if (!loaded || !validate_scene(*loaded).has_value()) {
                        cas_only_corruptions.fetch_add(1u, std::memory_order_relaxed);
                    }
                    std::this_thread::yield();
                }
            });
        }
        for (uint32_t c = 0u; c < kCasOnlyThreads; ++c) {
            p2_threads.emplace_back([&, c]() {
                uint32_t committed = 0u;
                uint32_t attempts = 0u;
                while (committed < kCommitsPerThread && attempts < 2000u) {
                    ++attempts;
                    auto disk_doc = load_stscene(scene_path);
                    if (!disk_doc) {
                        cas_only_failures.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    const SceneRevision expected = compute_scene_revision(*disk_doc);
                    disk_doc->entities[2].pos.z = static_cast<float>(c * 100u + committed) * 0.25f;
                    Status st = save_stscene_atomic(scene_path, *disk_doc, expected.token);
                    if (st) {
                        ++committed;
                        cas_only_commits.fetch_add(1u, std::memory_order_relaxed);
                    } else if (st.error().code == ErrorCode::Conflict) {
                        std::this_thread::yield();
                    } else {
                        cas_only_failures.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            });
        }

        for (size_t i = kReaderThreads; i < p2_threads.size(); ++i) {
            p2_threads[i].join();
        }
        stop_p2_readers.store(true, std::memory_order_release);
        for (size_t i = 0u; i < kReaderThreads; ++i) {
            p2_threads[i].join();
        }

        STRATUM_EXPECT_EQ(cas_only_failures.load(), 0u);
        STRATUM_EXPECT_EQ(cas_only_corruptions.load(), 0u);
        STRATUM_EXPECT_EQ(cas_only_commits.load(), kCasOnlyThreads * kCommitsPerThread);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        auto final_doc = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(final_doc.has_value());
        STRATUM_EXPECT_TRUE(validate_scene(*final_doc).has_value());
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
