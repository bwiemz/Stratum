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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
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
    #include <signal.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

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

// Portable concurrent child OS process handle (must be spawned from single-threaded parent
// so fork()+exec() is 100% TSan/ASan-clean on POSIX).
struct SpawnedProcess {
#if defined(_WIN32)
    HANDLE process_handle = nullptr;
    HANDLE thread_handle = nullptr;
    uint64_t child_pid = 0u;
#else
    pid_t child_pid = -1;
#endif

    SpawnedProcess() = default;
    ~SpawnedProcess() { cleanup(); }
    SpawnedProcess(const SpawnedProcess&) = delete;
    SpawnedProcess& operator=(const SpawnedProcess&) = delete;
    SpawnedProcess(SpawnedProcess&& o) noexcept
#if defined(_WIN32)
        : process_handle(o.process_handle), thread_handle(o.thread_handle), child_pid(o.child_pid) {
        o.process_handle = nullptr;
        o.thread_handle = nullptr;
        o.child_pid = 0u;
    }
#else
        : child_pid(o.child_pid) {
        o.child_pid = -1;
    }
#endif

    void cleanup() noexcept {
#if defined(_WIN32)
        if (thread_handle) {
            ::CloseHandle(thread_handle);
            thread_handle = nullptr;
        }
        if (process_handle) {
            ::CloseHandle(process_handle);
            process_handle = nullptr;
        }
        child_pid = 0u;
#else
        child_pid = -1;
#endif
    }

    [[nodiscard]] uint64_t pid() const noexcept {
#if defined(_WIN32)
        return child_pid;
#else
        return child_pid > 0 ? static_cast<uint64_t>(child_pid) : 0u;
#endif
    }

    static bool spawn(const fs::path& exe,
                      const std::vector<std::string>& args,
                      SpawnedProcess& out) {
#if defined(_WIN32)
        auto quote_arg = [](const std::wstring& a) -> std::wstring {
            if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
                return a;
            }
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
        out.child_pid = static_cast<uint64_t>(pi.dwProcessId);
        return true;
#else
        const std::string exe_str = exe.string();
        std::vector<std::string> argv_buf;
        argv_buf.reserve(args.size() + 1u);
        argv_buf.push_back(exe_str);
        for (const std::string& a : args) {
            argv_buf.push_back(a);
        }
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_buf.size() + 1u);
        for (std::string& s : argv_buf) {
            argv_ptrs.push_back(s.data());
        }
        argv_ptrs.push_back(nullptr);

        const pid_t p = ::fork();
        if (p < 0) {
            return false;
        }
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

    int hard_kill_and_reap() noexcept {
#if defined(_WIN32)
        if (!process_handle) return -1;
        (void)::TerminateProcess(process_handle, 9u);
        return wait_exit();
#else
        if (child_pid <= 0) return -1;
        (void)::kill(child_pid, SIGKILL);
        return wait_exit();
#endif
    }
};

int run_worker_mode(int argc, char** argv) {
    if (argc < 4) {
        return 2;
    }
    const std::string_view mode(argv[2]);
    const fs::path scene_path(argv[3]);

    if (mode == "lock_stress" && argc >= 6) {
        const std::string worker_id(argv[4]);
        const uint32_t iters = static_cast<uint32_t>(std::stoul(argv[5]));
        for (uint32_t i = 0u; i < iters; ++i) {
            SceneLockOptions lopts{};
            lopts.timeout_ms = 15000u;
            lopts.stale_age_ms = 60000u;
            lopts.retry_sleep_ms = 1u;
            auto lock_res = SceneFileLock::acquire(scene_path, lopts);
            if (!lock_res) {
                std::fprintf(stderr, "lock_stress worker %s failed lock at iter %u: %s\n",
                             worker_id.c_str(), i, lock_res.error().message.c_str());
                return 10;
            }
            auto doc_res = load_stscene(scene_path);
            if (!doc_res || !validate_scene(*doc_res).has_value()) {
                std::fprintf(stderr, "lock_stress worker %s read invalid scene at iter %u\n",
                             worker_id.c_str(), i);
                return 11;
            }
            const SceneRevision cur_rev = compute_scene_revision(*doc_res);
            SceneEntity ent{};
            ent.name = std::format("MP_{}_{}", worker_id, i);
            ent.pos = Float3{static_cast<float>(i), 1.0f, 0.0f};
            ent.mesh = "proc://cube";
            doc_res->entities.push_back(std::move(ent));
            if (!save_stscene_atomic_locked(*lock_res, scene_path, *doc_res, cur_rev.token).has_value()) {
                std::fprintf(stderr, "lock_stress worker %s failed atomic save at iter %u\n",
                             worker_id.c_str(), i);
                return 12;
            }
        }
        return MemoryTracker::total_live_bytes() == 0ULL ? 0 : 13;
    }

    if (mode == "reader_stress" && argc >= 5) {
        const fs::path stop_file(argv[4]);
        std::error_code ec;
        while (!fs::exists(stop_file, ec)) {
            auto doc_res = load_stscene(scene_path);
            if (!doc_res || !validate_scene(*doc_res).has_value()) {
                std::fprintf(stderr, "reader_stress observed corrupt/torn scene!\n");
                return 20;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return MemoryTracker::total_live_bytes() == 0ULL ? 0 : 21;
    }

    if (mode == "hold_lock_and_wait" && argc >= 5) {
        const fs::path ready_file(argv[4]);
        auto lock_res = SceneFileLock::acquire(scene_path);
        if (!lock_res) {
            return 30;
        }
        // Leave a simulated mid-write temp file belonging to this process PID before being SIGKILL'd
        fs::path partial_tmp = scene_path;
        partial_tmp += std::format(".tmp.{}.dead99", core::os_pid());
        {
            std::ofstream tfs(partial_tmp, std::ios::binary | std::ios::trunc);
            tfs << "scene \"TruncatedPartialWrite\" { entity \"Half";
        }
        {
            std::ofstream rfs(ready_file, std::ios::binary | std::ios::trunc);
            rfs << core::os_pid() << "\n" << lock_res->owner_token() << "\n";
            rfs.flush();
        }
        // Wait indefinitely until parent hard-kills us with SIGKILL/TerminateProcess
        for (int s = 0; s < 300; ++s) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return 0;
    }

    if (mode == "first_save_race" && argc >= 7) {
        const std::string entity_name(argv[4]);
        const fs::path ready_file(argv[5]);
        const fs::path go_file(argv[6]);
        {
            std::ofstream rfs(ready_file, std::ios::binary | std::ios::trunc);
            rfs << core::os_pid() << "\n";
            rfs.flush();
        }
        bool go_seen = false;
        for (uint32_t iter = 0u; iter < 5000u; ++iter) {
            std::error_code ec;
            if (fs::exists(go_file, ec) && !ec) {
                go_seen = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!go_seen) {
            return 35;
        }
        SceneDocument doc{};
        doc.name = "ConcurrentFirstSave";
        doc.schema_version = kCurrentSceneSchemaVersion;
        SceneEntity ent{};
        ent.name = entity_name;
        ent.pos = Float3{entity_name == "Arch" ? 1.0f : 5.0f, 1.0f, 0.0f};
        ent.mesh = "proc://cube";
        doc.entities.push_back(std::move(ent));

        SceneRevision new_rev{};
        SaveConflictInfo cinfo{};
        SceneLockOptions lopts{};
        lopts.timeout_ms = 10000u;
        lopts.stale_age_ms = 60000u;
        lopts.retry_sleep_ms = 1u;
        Status st = save_stscene_atomic(
            scene_path, doc, SceneWriteCondition::must_be_absent(), &new_rev, &cinfo, lopts);
        if (st) {
            return MemoryTracker::total_live_bytes() == 0ULL ? 0 : 36;
        }
        if (st.error().code == ErrorCode::Conflict &&
            cinfo.target_already_exists &&
            cinfo.expected_revision == "<absent>" &&
            !cinfo.actual_revision.empty()) {
            return MemoryTracker::total_live_bytes() == 0ULL ? 42 : 37;
        }
        std::fprintf(stderr, "first_save_race(%s) unexpected error: %s\n",
                     entity_name.c_str(), st.error().message.c_str());
        return 38;
    }

    return 2;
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

STRATUM_TEST(scene_revision_canonicalization_stability) {
    TempDirGuard tmp("r1_canon_stable");
    const fs::path v1_path = tmp.path / "v1_scene.stscene";
    const fs::path crlf_path = tmp.path / "crlf.stscene";
    const fs::path esc_path = tmp.path / "escaped.stscene";

    {
        // 1. v1 doc vs migrated v2 doc + save_stscene_atomic CAS consistency on v1 doc
        SceneDocument v1_doc = make_base_scene();
        v1_doc.schema_version = 1u;
        for (SceneEntity& e : v1_doc.entities) {
            e.id = EntityId{};
        }
        const SceneRevision r_v1 = compute_scene_revision(v1_doc);

        SceneDocument v2_doc = v1_doc;
        STRATUM_EXPECT_TRUE(migrate_scene_document(v2_doc).has_value());
        const SceneRevision r_v2 = compute_scene_revision(v2_doc);
        STRATUM_EXPECT_EQ(r_v1, r_v2);

        SceneRevision saved_v1_rev{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(v1_path, v1_doc, {}, &saved_v1_rev).has_value());
        STRATUM_EXPECT_EQ(saved_v1_rev, r_v1);
        auto disk_v1_rev = read_scene_revision(v1_path);
        STRATUM_EXPECT_TRUE(disk_v1_rev.has_value());
        if (disk_v1_rev) {
            STRATUM_EXPECT_EQ(*disk_v1_rev, saved_v1_rev);
        }
        // Subsequent CAS save using saved_v1_rev MUST succeed (no spurious v1->v2 revision drift!)
        v1_doc.entities[1].pos.y = 4.25f;
        STRATUM_EXPECT_TRUE(save_stscene_atomic(v1_path, v1_doc, saved_v1_rev.token).has_value());

        // 2. CRLF vs LF stability (both raw text helper & on-disk parse)
        const SceneDocument base = make_base_scene();
        const std::string lf_text = format_stscene(base);
        std::string crlf_text;
        for (char ch : lf_text) {
            if (ch == '\n') crlf_text.push_back('\r');
            crlf_text.push_back(ch);
        }
        STRATUM_EXPECT_EQ(compute_scene_revision_from_canonical_text(lf_text),
                          compute_scene_revision_from_canonical_text(crlf_text));
        {
            std::ofstream ofs(crlf_path, std::ios::binary | std::ios::trunc);
            ofs.write(crlf_text.data(), static_cast<std::streamsize>(crlf_text.size()));
        }
        auto crlf_disk_rev = read_scene_revision(crlf_path);
        STRATUM_EXPECT_TRUE(crlf_disk_rev.has_value());
        if (crlf_disk_rev) {
            STRATUM_EXPECT_EQ(*crlf_disk_rev, compute_scene_revision(base));
        }

        // 3. Negative zero (-0.0f) vs +0.0f stability
        SceneDocument neg_zero = base;
        neg_zero.entities[1].pos = Float3{-0.0f, 1.0f, -0.0f};
        neg_zero.entities[1].rot = Float3{-0.0f, -0.0f, -0.0f};
        STRATUM_EXPECT_EQ(compute_scene_revision(neg_zero), compute_scene_revision(base));

        // 4. Custom component JSON key order & component registration order stability
        SceneDocument cc_a = base;
        SceneDocument cc_b = base;
        {
            JsonValue props_a = JsonValue::make_object();
            props_a.set("z_val", 10.0);
            props_a.set("a_val", -0.0);
            JsonValue nested_a = JsonValue::make_object();
            nested_a.set("k2", true);
            nested_a.set("k1", "alpha");
            props_a.set("nested", std::move(nested_a));

            JsonValue props_b = JsonValue::make_object();
            JsonValue nested_b = JsonValue::make_object();
            nested_b.set("k1", "alpha");
            nested_b.set("k2", true);
            props_b.set("nested", std::move(nested_b));
            props_b.set("a_val", 0.0);
            props_b.set("z_val", 10.0);

            cc_a.entities[1].custom_components.emplace_back("ZComp", props_a);
            cc_a.entities[1].custom_components.emplace_back("AComp", JsonValue::make_object());

            cc_b.entities[1].custom_components.emplace_back("AComp", JsonValue::make_object());
            cc_b.entities[1].custom_components.emplace_back("ZComp", props_b);
        }
        STRATUM_EXPECT_EQ(compute_scene_revision(cc_a), compute_scene_revision(cc_b));

        // 5. Prefab override order & nested JSON key order stability
        SceneDocument pf_a = base;
        SceneDocument pf_b = base;
        {
            ScenePrefabInstance p1{};
            p1.name = "TowerA";
            p1.prefab_uri = "tower.stprefab";
            PrefabOverride ov1{};
            ov1.target_path = "Roof";
            ov1.field_path = "pos";
            ov1.value = JsonValue(JsonValue::Array{JsonValue(1.0), JsonValue(2.0), JsonValue(3.0)});
            PrefabOverride ov2{};
            ov2.target_path = "Base";
            ov2.field_path = "meta";
            JsonValue m1 = JsonValue::make_object();
            m1.set("b", 2.0);
            m1.set("a", 1.0);
            ov2.value = std::move(m1);
            p1.overrides.push_back(ov1);
            p1.overrides.push_back(ov2);
            pf_a.prefab_instances.push_back(p1);

            ScenePrefabInstance p2 = p1;
            p2.overrides.clear();
            PrefabOverride ov2b = ov2;
            JsonValue m2 = JsonValue::make_object();
            m2.set("a", 1.0);
            m2.set("b", 2.0);
            ov2b.value = std::move(m2);
            p2.overrides.push_back(ov2b);
            p2.overrides.push_back(ov1);
            pf_b.prefab_instances.push_back(p2);
        }
        STRATUM_EXPECT_EQ(compute_scene_revision(pf_a), compute_scene_revision(pf_b));

        // 6. Special escaped characters (\n, \r, \t, ", \) round-trip cleanly with exact revision match
        SceneDocument esc_doc = base;
        esc_doc.name = "Line1\nLine2\t\"Quoted\"\\Slash";
        SceneRevision esc_rev{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(esc_path, esc_doc, {}, &esc_rev).has_value());
        auto loaded_esc = load_stscene(esc_path);
        STRATUM_EXPECT_TRUE(loaded_esc.has_value());
        if (loaded_esc) {
            STRATUM_EXPECT_EQ(loaded_esc->name, esc_doc.name);
            STRATUM_EXPECT_EQ(compute_scene_revision(*loaded_esc), esc_rev);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_three_way_merge_full_conflict_matrix) {
    {
        SceneDocument base = make_base_scene();
        SceneEntity* ea = find_entity_mut(base, "EntityA");
        ea->skeleton = SceneSkeleton{"rig.glb", 0u, 1.0f, true, true, ""};
        ea->audio = SceneAudio{"audio://sine/440", 0.8f, 1.0f, 1.0f, 30.0f, false, true, true, false};
        ea->nav_agent = SceneNavAgent{};
        ea->ai_agent = SceneAiAgent{"ai.stbt"};
        ea->network = SceneNetwork{10u, 1u, 100.0f, 0u, true};
        JsonValue h_base = JsonValue::make_object();
        h_base.set("hp", 100.0);
        h_base.set("max_hp", 100.0);
        ea->set_custom_component("Health", std::move(h_base));

        ScenePrefabInstance pf{};
        pf.name = "Watchtower";
        pf.prefab_uri = "tower.stprefab";
        base.prefab_instances.push_back(pf);

        // 1. Disjoint field-level merges across skeleton, audio, nav_agent, ai_agent, network,
        //    custom_components, and prefab overrides auto-merge with ZERO conflicts!
        SceneDocument local = base;
        SceneDocument remote = base;

        SceneEntity* la = find_entity_mut(local, "EntityA");
        SceneEntity* ra = find_entity_mut(remote, "EntityA");
        la->skeleton->speed = 1.5f;
        ra->skeleton->looping = false;
        la->audio->volume = 0.4f;
        ra->audio->pitch = 1.25f;
        la->nav_agent->max_speed = 6.0f;
        ra->nav_agent->target = Float3{5.0f, 0.0f, 5.0f};
        la->ai_agent->sight_range = 22.0f;
        ra->ai_agent->fov_deg = 135.0f;
        la->network->interest_radius = 150.0f;
        ra->network->replicated = false;
        la->find_custom_component("Health")->set("hp", 75.0);
        ra->find_custom_component("Health")->set("max_hp", 120.0);
        la->set_custom_component("LocalTag", JsonValue::make_object());
        ra->set_custom_component("RemoteTag", JsonValue::make_object());

        // Entity parented to a prefab_instance MUST be preserved (never falsely stripped!)
        find_entity_mut(local, "EntityB")->parent = "Watchtower";

        // Disjoint prefab overrides on the same prefab instance
        PrefabOverride ov_local{};
        ov_local.target_path = "Roof";
        ov_local.field_path = "pos";
        ov_local.value = JsonValue(JsonValue::Array{JsonValue(0.0), JsonValue(5.0), JsonValue(0.0)});
        local.prefab_instances[0].overrides.push_back(ov_local);

        PrefabOverride ov_remote{};
        ov_remote.target_path = "Wall";
        ov_remote.field_path = "visible";
        ov_remote.value = JsonValue(false);
        remote.prefab_instances[0].overrides.push_back(ov_remote);

        const SceneMergeResult m1 = merge_scene_documents(base, local, remote);
        STRATUM_EXPECT_FALSE(m1.has_conflicts());
        STRATUM_EXPECT_TRUE(validate_scene(m1.merged_doc).has_value());
        const SceneEntity* ma = find_entity(m1.merged_doc, "EntityA");
        const SceneEntity* mb = find_entity(m1.merged_doc, "EntityB");
        STRATUM_EXPECT_TRUE(ma != nullptr && mb != nullptr);
        if (ma && mb) {
            STRATUM_EXPECT_NEAR(ma->skeleton->speed, 1.5f, 1e-4f);
            STRATUM_EXPECT_FALSE(ma->skeleton->looping);
            STRATUM_EXPECT_NEAR(ma->audio->volume, 0.4f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->audio->pitch, 1.25f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->nav_agent->max_speed, 6.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->nav_agent->target.x, 5.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->ai_agent->sight_range, 22.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->ai_agent->fov_deg, 135.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(ma->network->interest_radius, 150.0f, 1e-4f);
            STRATUM_EXPECT_FALSE(ma->network->replicated);
            STRATUM_EXPECT_TRUE(ma->find_custom_component("Health") != nullptr);
            STRATUM_EXPECT_NEAR(static_cast<float>(ma->find_custom_component("Health")->find("hp")->number_val), 75.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(static_cast<float>(ma->find_custom_component("Health")->find("max_hp")->number_val), 120.0f, 1e-4f);
            STRATUM_EXPECT_TRUE(ma->find_custom_component("LocalTag") != nullptr);
            STRATUM_EXPECT_TRUE(ma->find_custom_component("RemoteTag") != nullptr);
            STRATUM_EXPECT_EQ(mb->parent, std::string("Watchtower"));
        }
        STRATUM_EXPECT_EQ(m1.merged_doc.prefab_instances[0].overrides.size(), 2u);

        // 2. Component add-vs-add (divergent), modify-vs-remove, and remove-vs-modify emit explicit diagnostics
        SceneDocument l_comp = base;
        SceneDocument r_comp = base;
        find_entity_mut(l_comp, "EntityA")->audio->volume = 0.2f; // modified locally
        find_entity_mut(r_comp, "EntityA")->audio.reset();        // removed remotely
        find_entity_mut(l_comp, "EntityA")->network.reset();      // removed locally
        find_entity_mut(r_comp, "EntityA")->network->net_id = 99u;// modified remotely
        SceneCloth cl_l{}; cl_l.width = 2.0f;
        SceneCloth cl_r{}; cl_r.width = 3.5f;
        find_entity_mut(l_comp, "EntityB")->cloth = cl_l;         // added locally
        find_entity_mut(r_comp, "EntityB")->cloth = cl_r;         // added remotely (different!)

        const SceneMergeResult m_comp = merge_scene_documents(base, l_comp, r_comp);
        STRATUM_EXPECT_TRUE(m_comp.has_conflicts());
        STRATUM_EXPECT_EQ(m_comp.conflicts.size(), 3u);
        STRATUM_EXPECT_TRUE(validate_scene(m_comp.merged_doc).has_value());

        // 3. Hierarchy 2-cycle (A->B locally, B->A remotely) MUST be detected & broken cleanly!
        SceneDocument l_cyc2 = base;
        SceneDocument r_cyc2 = base;
        find_entity_mut(l_cyc2, "EntityA")->parent = "EntityB";
        find_entity_mut(r_cyc2, "EntityB")->parent = "EntityA";
        const SceneMergeResult m_cyc2 = merge_scene_documents(base, l_cyc2, r_cyc2);
        STRATUM_EXPECT_TRUE(m_cyc2.has_conflicts());
        bool saw_cycle_diag = false;
        for (const SceneMergeConflict& c : m_cyc2.conflicts) {
            if (c.field == "parent" &&
                (c.local_value.find("<cycle:") != std::string::npos ||
                 c.remote_value.find("<cycle:") != std::string::npos)) {
                saw_cycle_diag = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_cycle_diag);
        STRATUM_EXPECT_TRUE(validate_scene(m_cyc2.merged_doc).has_value());

        // 4. Hierarchy 3-cycle & Entity<->PrefabInstance cycle MUST be detected & broken cleanly!
        SceneDocument l_cyc3 = base;
        SceneDocument r_cyc3 = base;
        find_entity_mut(l_cyc3, "EntityA")->parent = "EntityB";
        find_entity_mut(l_cyc3, "EntityB")->parent = "Watchtower";
        r_cyc3.prefab_instances[0].parent = "EntityA";
        const SceneMergeResult m_cyc3 = merge_scene_documents(base, l_cyc3, r_cyc3);
        STRATUM_EXPECT_TRUE(m_cyc3.has_conflicts());
        STRATUM_EXPECT_TRUE(validate_scene(m_cyc3.merged_doc).has_value());

        // 5. Cross-collection name collision (local adds entity "Twin", remote adds prefab_instance "Twin")
        SceneDocument l_col = base;
        SceneDocument r_col = base;
        SceneEntity twin_e{};
        twin_e.name = "Twin";
        twin_e.mesh = "proc://cube";
        l_col.entities.push_back(twin_e);
        ScenePrefabInstance twin_p{};
        twin_p.name = "Twin";
        twin_p.prefab_uri = "twin.stprefab";
        r_col.prefab_instances.push_back(twin_p);
        const SceneMergeResult m_col = merge_scene_documents(base, l_col, r_col);
        STRATUM_EXPECT_TRUE(m_col.has_conflicts());
        bool saw_name_collision = false;
        for (const SceneMergeConflict& c : m_col.conflicts) {
            if (c.entity_name == "Twin" && c.field == "name_collision") {
                saw_name_collision = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_name_collision);
        STRATUM_EXPECT_TRUE(validate_scene(m_col.merged_doc).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_file_lock_ownership_host_and_orphan_cleanup) {
    TempDirGuard tmp("r1_lock_hardening");
    const fs::path scene_path = tmp.path / "lock_hard.stscene";

    {
        const SceneDocument base = make_base_scene();
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, base).has_value());
        const fs::path lock_path = SceneFileLock::lock_path_for(scene_path);

        // 1. RAII unlock ownership safety: if someone externally removes lock_path and a new
        //    holder acquires a fresh lock (different inode + token), old holder's unlock()
        //    MUST NOT unlink the new holder's lock file!
        auto lock_a = SceneFileLock::acquire(scene_path);
        STRATUM_EXPECT_TRUE(lock_a.has_value() && lock_a->is_locked());
        STRATUM_EXPECT_FALSE(lock_a->owner_token().empty());
        {
            // Simulate external deletion of lock_path while lock_a is held
            std::error_code ec;
            fs::remove(lock_path, ec);
            // Spawn a separate file in lock_path owned by a simulated new holder (different inode & token)
            std::ofstream new_lfs(lock_path, std::ios::binary | std::ios::trunc);
            new_lfs << "version=2\nmode=flock\npid=" << core::os_pid()
                    << "\nhost=" << core::os_hostname()
                    << "\nseq=999\ntime_ms=9999999999999\ntoken=foreign-owner-token\n";
        }
        // lock_a unlocks -> MUST verify inode & token and REFUSE to unlink foreign lock_path!
        lock_a->unlock();
        STRATUM_EXPECT_TRUE(fs::exists(lock_path));
        {
            std::error_code ec;
            fs::remove(lock_path, ec);
        }

        // 2. Cross-host legacy lockfile MUST NOT falsely declare remote PID dead via local kill(pid, 0)
        {
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            std::ofstream lfs(lock_path, std::ios::binary | std::ios::trunc);
            lfs << "pid=99999999\nhost=remote-peer.invalid\nseq=1\ntime_ms=" << now_ms << "\n";
        }
        {
            SceneLockOptions remote_opts{};
            remote_opts.timeout_ms = 60u;
            remote_opts.stale_age_ms = 60000u;
            remote_opts.retry_sleep_ms = 5u;
            auto blocked = SceneFileLock::acquire(scene_path, remote_opts);
            STRATUM_EXPECT_FALSE(blocked.has_value());
        }
        // Once stale_age_ms expires, even a cross-host legacy lockfile is reclaimed safely
        {
            std::ofstream lfs(lock_path, std::ios::binary | std::ios::trunc);
            lfs << "pid=99999999\nhost=remote-peer.invalid\nseq=1\ntime_ms=1\n";
        }
        {
            SceneLockOptions expire_opts{};
            expire_opts.timeout_ms = 500u;
            expire_opts.stale_age_ms = 100u;
            expire_opts.retry_sleep_ms = 2u;
            auto reclaimed = SceneFileLock::acquire(scene_path, expire_opts);
            STRATUM_EXPECT_TRUE(reclaimed.has_value() && reclaimed->is_locked());
            reclaimed->unlock();
        }
        STRATUM_EXPECT_FALSE(fs::exists(lock_path));

        // 3. Dead-PID orphaned temp files are swept automatically while live-PID & unrelated files survive
        const fs::path dead_tmp = tmp.path / "lock_hard.stscene.tmp.99999999.0";
        const fs::path dead_restore = tmp.path / "lock_hard.stscene.restore.99999999.1";
        const fs::path dead_stale = tmp.path / "lock_hard.stscene.lock.stale.99999999.2";
        const fs::path live_tmp = tmp.path / std::format("lock_hard.stscene.tmp.{}.777", core::os_pid());
        const fs::path unrelated = tmp.path / "keep_me.txt";
        for (const fs::path& p : {dead_tmp, dead_restore, dead_stale, live_tmp, unrelated}) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs << "dummy";
        }
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, base).has_value());
        STRATUM_EXPECT_FALSE(fs::exists(dead_tmp));
        STRATUM_EXPECT_FALSE(fs::exists(dead_restore));
        STRATUM_EXPECT_FALSE(fs::exists(dead_stale));
        STRATUM_EXPECT_TRUE(fs::exists(live_tmp));
        STRATUM_EXPECT_TRUE(fs::exists(unrelated));
        {
            std::error_code ec;
            fs::remove(live_tmp, ec);
        }

        // 4. save_stscene_atomic_locked rejects unlocked or mismatched-path locks
        SceneFileLock unlocked_guard;
        STRATUM_EXPECT_FALSE(save_stscene_atomic_locked(unlocked_guard, scene_path, base).has_value());
        const fs::path other_scene = tmp.path / "other.stscene";
        auto other_lock = SceneFileLock::acquire(other_scene);
        STRATUM_EXPECT_TRUE(other_lock.has_value());
        STRATUM_EXPECT_FALSE(save_stscene_atomic_locked(*other_lock, scene_path, base).has_value());
        other_lock->unlock();
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

#if !defined(_WIN32)
        // 5. Symlink protection (O_NOFOLLOW on acquire + lstat on unlock)
        {
            const fs::path victim = tmp.path / "symlink_victim.txt";
            {
                std::ofstream ofs(victim, std::ios::binary | std::ios::trunc);
                ofs << "do-not-touch";
            }
            std::error_code sym_ec;
            fs::create_symlink(victim, lock_path, sym_ec);
            STRATUM_EXPECT_FALSE(static_cast<bool>(sym_ec));

            SceneLockOptions sym_opts{};
            sym_opts.timeout_ms = 50u;
            auto sym_lock = SceneFileLock::acquire(scene_path, sym_opts);
            STRATUM_EXPECT_FALSE(sym_lock.has_value());
            fs::remove(lock_path, sym_ec);

            // Acquire legitimately, swap lock_path to a symlink pointing at victim -> unlock()
            // MUST use lstat() and refuse to follow/unlink the symlink or corrupt victim!
            auto real_lock = SceneFileLock::acquire(scene_path);
            STRATUM_EXPECT_TRUE(real_lock.has_value());
            fs::remove(lock_path, sym_ec);
            fs::create_symlink(victim, lock_path, sym_ec);
            real_lock->unlock();
            STRATUM_EXPECT_TRUE(fs::is_symlink(lock_path, sym_ec));
            STRATUM_EXPECT_TRUE(fs::exists(victim));
            fs::remove(lock_path, sym_ec);
            fs::remove(victim, sym_ec);
        }
#endif

        // 6. Bounded timeout under continuous lock-file churn (must never spin indefinitely on inode mismatch)
        {
            std::atomic<bool> stop_churn{false};
            std::thread churner([&]() {
                while (!stop_churn.load(std::memory_order_acquire)) {
                    auto lk = SceneFileLock::acquire(scene_path);
                    if (lk) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        lk->unlock();
                    }
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(5));

            SceneLockOptions tight_opts{};
            tight_opts.timeout_ms = 40u;
            tight_opts.retry_sleep_ms = 2u;
            const auto t0 = std::chrono::steady_clock::now();
            // Even under heavy churn, acquire MUST either succeed cleanly or time out promptly
            auto res = SceneFileLock::acquire(scene_path, tight_opts);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (res) {
                res->unlock();
            }
            stop_churn.store(true, std::memory_order_release);
            churner.join();
            STRATUM_EXPECT_TRUE(elapsed_ms < 2000);
        }
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 7. Non-finite JsonValue::Number (NaN / +Inf / -Inf) in custom_components & PrefabOverride::value:
        //    self-merge produces ZERO conflicts, DSL formats as "null" (never unquoted nan/inf),
        //    and disk reload matches compute_scene_revision()!
        {
            SceneDocument nf = make_base_scene();
            JsonValue stats = JsonValue::make_object();
            stats.set("nan_val", JsonValue(std::numeric_limits<double>::quiet_NaN()));
            stats.set("pos_inf", JsonValue(std::numeric_limits<double>::infinity()));
            stats.set("neg_inf", JsonValue(-std::numeric_limits<double>::infinity()));
            JsonValue arr = JsonValue::make_array();
            arr.push_back(JsonValue(std::numeric_limits<double>::quiet_NaN()));
            arr.push_back(JsonValue(42.0));
            stats.set("arr", std::move(arr));
            nf.entities[0].set_custom_component("NonFiniteStats", std::move(stats));

            ScenePrefabInstance pf{};
            pf.name = "NonFinitePrefab";
            pf.prefab_uri = "tower.stprefab";
            PrefabOverride ov_nan{};
            ov_nan.target_path = "Root";
            ov_nan.field_path = "custom_weight";
            ov_nan.value = JsonValue(std::numeric_limits<double>::quiet_NaN());
            pf.overrides.push_back(std::move(ov_nan));
            PrefabOverride ov_inf{};
            ov_inf.target_path = "Root";
            ov_inf.field_path = "custom_limit";
            ov_inf.value = JsonValue(std::numeric_limits<double>::infinity());
            pf.overrides.push_back(std::move(ov_inf));
            nf.prefab_instances.push_back(std::move(pf));

            const SceneMergeResult self_m = merge_scene_documents(nf, nf, nf);
            STRATUM_EXPECT_FALSE(self_m.has_conflicts());

            const std::string dsl = format_stscene(nf);
            STRATUM_EXPECT_TRUE(dsl.find("value: nan") == std::string::npos);
            STRATUM_EXPECT_TRUE(dsl.find("value: inf") == std::string::npos);
            STRATUM_EXPECT_TRUE(dsl.find("value: -inf") == std::string::npos);
            STRATUM_EXPECT_TRUE(dsl.find("value: null") != std::string::npos);

            const fs::path nf_path = tmp.path / "nonfinite_json.stscene";
            SceneRevision saved_rev{};
            STRATUM_EXPECT_TRUE(save_stscene_atomic(nf_path, nf, {}, &saved_rev).has_value());
            auto disk_rev = read_scene_revision(nf_path);
            STRATUM_EXPECT_TRUE(disk_rev.has_value());
            if (disk_rev) {
                STRATUM_EXPECT_EQ(disk_rev->token, saved_rev.token);
            }
            auto reloaded = load_stscene(nf_path);
            STRATUM_EXPECT_TRUE(reloaded.has_value());
            if (reloaded) {
                const JsonValue* cs = reloaded->entities[0].find_custom_component("NonFiniteStats");
                STRATUM_EXPECT_TRUE(cs != nullptr);
                if (cs) {
                    STRATUM_EXPECT_TRUE(cs->find("nan_val") && cs->find("nan_val")->is_null());
                    STRATUM_EXPECT_TRUE(cs->find("pos_inf") && cs->find("pos_inf")->is_null());
                    STRATUM_EXPECT_TRUE(cs->find("neg_inf") && cs->find("neg_inf")->is_null());
                }
                STRATUM_EXPECT_EQ(reloaded->prefab_instances.size(), 1u);
                if (!reloaded->prefab_instances.empty()) {
                    for (const PrefabOverride& ov : reloaded->prefab_instances[0].overrides) {
                        STRATUM_EXPECT_TRUE(ov.value.is_null());
                    }
                }
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_multiprocess_concurrent_lock_and_sigkill_recovery) {
    TempDirGuard tmp("r1_mp_stress");
    const fs::path scene_path = tmp.path / "mp_scene.stscene";
    const fs::path self_exe = core::os_executable_path();
    STRATUM_EXPECT_FALSE(self_exe.empty());
    if (self_exe.empty()) {
        return;
    }

    {
        const SceneDocument base = make_base_scene();
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, base).has_value());

        // --- Part A: 6 concurrent OS writer processes + 1 continuous OS reader process ---
        constexpr uint32_t kNumWriters = 6u;
        constexpr uint32_t kItersPerWriter = 6u;
        const fs::path stop_file = tmp.path / "stop_reader.flag";

        SpawnedProcess reader_proc;
        STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
            self_exe, {"--worker", "reader_stress", scene_path.string(), stop_file.string()}, reader_proc));

        std::vector<SpawnedProcess> writers(kNumWriters);
        for (uint32_t w = 0u; w < kNumWriters; ++w) {
            STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                self_exe,
                {"--worker", "lock_stress", scene_path.string(), std::to_string(w), std::to_string(kItersPerWriter)},
                writers[w]));
        }

        for (uint32_t w = 0u; w < kNumWriters; ++w) {
            STRATUM_EXPECT_EQ(writers[w].wait_exit(), 0);
        }
        {
            std::ofstream sfs(stop_file, std::ios::binary | std::ios::trunc);
            sfs << "stop\n";
        }
        STRATUM_EXPECT_EQ(reader_proc.wait_exit(), 0);

        auto after_mp = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(after_mp.has_value());
        STRATUM_EXPECT_TRUE(validate_scene(*after_mp).has_value());
        for (uint32_t w = 0u; w < kNumWriters; ++w) {
            for (uint32_t i = 0u; i < kItersPerWriter; ++i) {
                const std::string expected_name = std::format("MP_{}_{}", w, i);
                STRATUM_EXPECT_TRUE(find_entity(*after_mp, expected_name) != nullptr);
            }
        }
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // --- Part B: Real SIGKILL / hard-crash while holding SceneFileLock + mid-write temp cleanup ---
        const fs::path ready_file = tmp.path / "holder_ready.txt";
        SpawnedProcess holder_proc;
        STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
            self_exe, {"--worker", "hold_lock_and_wait", scene_path.string(), ready_file.string()}, holder_proc));

        bool holder_ready = false;
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < wait_deadline) {
            std::error_code ec;
            if (fs::exists(ready_file, ec) && !ec && fs::file_size(ready_file, ec) > 0u) {
                holder_ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        STRATUM_EXPECT_TRUE(holder_ready);

        // While child OS process is alive holding SceneFileLock, acquire MUST respect timeout
        // even with tiny stale_age_ms (live OS kernel lock is NEVER broken!).
        {
            SceneLockOptions short_opts{};
            short_opts.timeout_ms = 60u;
            short_opts.stale_age_ms = 10u;
            short_opts.retry_sleep_ms = 2u;
            auto blocked = SceneFileLock::acquire(scene_path, short_opts);
            STRATUM_EXPECT_FALSE(blocked.has_value());
        }

        // Hard-kill child with SIGKILL (no destructor runs; .lock & partial .tmp remain on disk)
        const int kill_rc = holder_proc.hard_kill_and_reap();
        STRATUM_EXPECT_NE(kill_rc, 0);

        // Immediately save with long stale_age_ms=60000: kernel flock release enables 0ms recovery
        // AND dead-PID orphan temp sweep cleans up the child's partial .tmp file!
        SceneDocument after_crash = *after_mp;
        SceneEntity recovered_ent{};
        recovered_ent.name = "PostSigkillEntity";
        recovered_ent.mesh = "proc://sphere";
        after_crash.entities.push_back(recovered_ent);
        SceneLockOptions post_crash_opts{};
        post_crash_opts.timeout_ms = 1000u;
        post_crash_opts.stale_age_ms = 60000u;
        post_crash_opts.retry_sleep_ms = 2u;
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_path, after_crash, {}, nullptr, nullptr, post_crash_opts).has_value());
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        auto verify_crash = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(verify_crash.has_value());
        STRATUM_EXPECT_TRUE(find_entity(*verify_crash, "PostSigkillEntity") != nullptr);

        // --- Part C: Real concurrent OS CLI (`stratum add`) + MCP (`stratum tool scene.patch`) processes! ---
#ifdef STRATUM_CLI_BIN
        const fs::path cli_bin(STRATUM_CLI_BIN);
        if (fs::exists(cli_bin)) {
            const fs::path cli_scene = tmp.path / "cli_mcp_mp.stscene";
            SceneRevision init_rev{};
            STRATUM_EXPECT_TRUE(save_stscene_atomic(cli_scene, base, {}, &init_rev).has_value());

            // Launch 4 concurrent `stratum add` + 2 concurrent `stratum tool scene.patch` (conflict_policy=merge)
            std::vector<SpawnedProcess> cli_mcp_procs(6);
            for (uint32_t i = 0u; i < 4u; ++i) {
                STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                    cli_bin,
                    {"add", cli_scene.string(), "--name", std::format("CliMP_{}", i), "--mesh", "proc://cube"},
                    cli_mcp_procs[i]));
            }
            for (uint32_t j = 0u; j < 2u; ++j) {
                const std::string patch_json = std::format(
                    R"({{"save":true,"conflict_policy":"merge","ops":[{{"op":"add","name":"McpMP_{}","mesh":"proc://sphere","pos":[{},1,0]}}]}})",
                    j, static_cast<int>(j) + 5);
                STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                    cli_bin,
                    {"tool", "scene.patch", "--scene", cli_scene.string(), "--args", patch_json},
                    cli_mcp_procs[4u + j]));
            }
            for (auto& proc : cli_mcp_procs) {
                STRATUM_EXPECT_EQ(proc.wait_exit(), 0);
            }

            auto cli_final = load_stscene(cli_scene);
            STRATUM_EXPECT_TRUE(cli_final.has_value());
            STRATUM_EXPECT_TRUE(validate_scene(*cli_final).has_value());
            for (uint32_t i = 0u; i < 4u; ++i) {
                STRATUM_EXPECT_TRUE(find_entity(*cli_final, std::format("CliMP_{}", i)) != nullptr);
            }
            for (uint32_t j = 0u; j < 2u; ++j) {
                STRATUM_EXPECT_TRUE(find_entity(*cli_final, std::format("McpMP_{}", j)) != nullptr);
            }

            // CAS race across 2 concurrent `stratum set --expected-revision <same_rev>` OS processes:
            // EXACTLY 1 MUST succeed (rc==0) and EXACTLY 1 MUST fail with Conflict (rc!=0)!
            const SceneRevision race_rev = compute_scene_revision(*cli_final);
            SpawnedProcess race_a;
            SpawnedProcess race_b;
            STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                cli_bin,
                {"set", cli_scene.string(), "EntityA", "pos", "11,2,3", "--expected-revision", race_rev.token},
                race_a));
            STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                cli_bin,
                {"set", cli_scene.string(), "EntityA", "pos", "22,4,5", "--expected-revision", race_rev.token},
                race_b));
            const int rc_a = race_a.wait_exit();
            const int rc_b = race_b.wait_exit();
            STRATUM_EXPECT_EQ((rc_a == 0 ? 1 : 0) + (rc_b == 0 ? 1 : 0), 1);

            auto race_doc = load_stscene(cli_scene);
            STRATUM_EXPECT_TRUE(race_doc.has_value());
            const float final_x = find_entity(*race_doc, "EntityA")->pos.x;
            STRATUM_EXPECT_TRUE(std::abs(final_x - 11.0f) < 1e-4f || std::abs(final_x - 22.0f) < 1e-4f);
            STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
        }
#endif
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_write_condition_must_be_absent_expected_and_force) {
    TempDirGuard tmp("r1_write_cond");
    const fs::path scene_path = tmp.path / "first_save.stscene";
    const fs::path corrupt_path = tmp.path / "corrupt_existing.stscene";
    const fs::path init_dir = tmp.path / "init_proj";

    {
        // 1. MustBeAbsent succeeds when target does not exist on disk
        SceneDocument doc_arch{};
        doc_arch.name = "FirstSaveTest";
        doc_arch.schema_version = kCurrentSceneSchemaVersion;
        SceneEntity arch{};
        arch.name = "Arch";
        arch.pos = Float3{1.0f, 2.0f, 3.0f};
        arch.mesh = "proc://cube";
        doc_arch.entities.push_back(arch);

        SceneRevision rev_arch{};
        SaveConflictInfo cinfo{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(
            scene_path, doc_arch, SceneWriteCondition::must_be_absent(), &rev_arch, &cinfo).has_value());
        STRATUM_EXPECT_TRUE(rev_arch.valid());
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // 2. Second save with MustBeAbsent fails with ErrorCode::Conflict and preserves Arch intact!
        SceneDocument doc_bridge{};
        doc_bridge.name = "FirstSaveTest";
        doc_bridge.schema_version = kCurrentSceneSchemaVersion;
        SceneEntity bridge{};
        bridge.name = "Bridge";
        bridge.pos = Float3{8.0f, 1.0f, -2.0f};
        bridge.mesh = "proc://sphere";
        doc_bridge.entities.push_back(bridge);

        SaveConflictInfo conflict_absent{};
        Status st_absent = save_stscene_atomic(
            scene_path, doc_bridge, SceneWriteCondition::must_be_absent(), nullptr, &conflict_absent);
        STRATUM_EXPECT_FALSE(st_absent.has_value());
        STRATUM_EXPECT_EQ(st_absent.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(conflict_absent.target_already_exists);
        STRATUM_EXPECT_EQ(conflict_absent.expected_revision, std::string("<absent>"));
        STRATUM_EXPECT_EQ(conflict_absent.actual_revision, rev_arch.token);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        auto after_conflict = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(after_conflict.has_value());
        STRATUM_EXPECT_TRUE(find_entity(*after_conflict, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_entity(*after_conflict, "Bridge") == nullptr);

        // 3. MustBeAbsent against an unparseable existing file ALSO rejects with Conflict (never clobbers)
        {
            std::ofstream ofs(corrupt_path, std::ios::binary | std::ios::trunc);
            ofs << "scene \"Corrupt\" { entity \"Broken";
        }
        SaveConflictInfo conflict_corrupt{};
        Status st_corrupt = save_stscene_atomic(
            corrupt_path, doc_bridge, SceneWriteCondition::must_be_absent(), nullptr, &conflict_corrupt);
        STRATUM_EXPECT_FALSE(st_corrupt.has_value());
        STRATUM_EXPECT_EQ(st_corrupt.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(conflict_corrupt.target_already_exists);
        STRATUM_EXPECT_EQ(conflict_corrupt.expected_revision, std::string("<absent>"));
        STRATUM_EXPECT_EQ(conflict_corrupt.actual_revision, std::string("<unparseable>"));

        // 4. ExpectedRevision validation & negative paths
        Status st_empty_exp = save_stscene_atomic(
            scene_path, doc_bridge, SceneWriteCondition::expected(""));
        STRATUM_EXPECT_FALSE(st_empty_exp.has_value());
        STRATUM_EXPECT_EQ(st_empty_exp.error().code, ErrorCode::InvalidArgument);

        SaveConflictInfo conflict_stale{};
        Status st_stale = save_stscene_atomic(
            scene_path, doc_bridge, SceneWriteCondition::expected("rev:0000000000000000"), nullptr, &conflict_stale);
        STRATUM_EXPECT_FALSE(st_stale.has_value());
        STRATUM_EXPECT_EQ(st_stale.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_FALSE(conflict_stale.target_already_exists);
        STRATUM_EXPECT_EQ(conflict_stale.actual_revision, rev_arch.token);

        const fs::path missing_path = tmp.path / "never_created.stscene";
        SaveConflictInfo conflict_missing{};
        Status st_missing = save_stscene_atomic(
            missing_path, doc_bridge, SceneWriteCondition::expected(rev_arch.token), nullptr, &conflict_missing);
        STRATUM_EXPECT_FALSE(st_missing.has_value());
        STRATUM_EXPECT_EQ(st_missing.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(conflict_missing.actual_revision.empty());
        STRATUM_EXPECT_FALSE(fs::exists(missing_path));

        // 5. ExpectedRevision with matching revision succeeds (preserving Arch + Bridge)
        SceneDocument doc_both = doc_arch;
        doc_both.entities.push_back(bridge);
        SceneRevision rev_both{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(
            scene_path, doc_both, SceneWriteCondition::expected(rev_arch.token), &rev_both).has_value());
        STRATUM_EXPECT_NE(rev_both.token, rev_arch.token);
        auto after_both = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(after_both.has_value());
        STRATUM_EXPECT_TRUE(find_entity(*after_both, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_entity(*after_both, "Bridge") != nullptr);

        // 6. ForceReplace explicitly replaces existing scene
        SceneRevision rev_forced{};
        STRATUM_EXPECT_TRUE(save_stscene_atomic(
            scene_path, doc_bridge, SceneWriteCondition::force_replace(), &rev_forced).has_value());
        auto after_forced = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(after_forced.has_value());
        STRATUM_EXPECT_TRUE(find_entity(*after_forced, "Arch") == nullptr);
        STRATUM_EXPECT_TRUE(find_entity(*after_forced, "Bridge") != nullptr);

        // 7. CLI cmd_init enforces MustBeAbsent on scenes/main.stscene (refuses to overwrite existing project scene)
        STRATUM_EXPECT_TRUE(cli::cmd_init(init_dir, "FirstInitProj").has_value());
        cli::AddEntityOptions add_opt{};
        add_opt.name = "PreservedInitArch";
        add_opt.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(cli::cmd_add(init_dir / "scenes" / "main.stscene", add_opt).has_value());
        Status second_init = cli::cmd_init(init_dir, "OverwriteAttempt");
        STRATUM_EXPECT_FALSE(second_init.has_value());
        STRATUM_EXPECT_EQ(second_init.error().code, ErrorCode::Conflict);
        auto init_scene = load_stscene(init_dir / "scenes" / "main.stscene");
        STRATUM_EXPECT_TRUE(init_scene.has_value());
        STRATUM_EXPECT_TRUE(find_entity(*init_scene, "PreservedInitArch") != nullptr);
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_write_condition_multiprocess_concurrent_first_save) {
    TempDirGuard tmp("r1_mp_first_save");
    const fs::path race_scene = tmp.path / "mp_first_save_race.stscene";
    const fs::path self_exe = core::os_executable_path();
    STRATUM_EXPECT_FALSE(self_exe.empty());
    if (self_exe.empty()) {
        return;
    }

    {
        // Part A: 2 concurrent OS processes racing on save_stscene_atomic(..., MustBeAbsent)
        // behind a synchronized barrier -> EXACTLY 1 succeeds (rc==0), EXACTLY 1 gets Conflict (rc==42)!
        const fs::path ready_a = tmp.path / "ready_a.flag";
        const fs::path ready_b = tmp.path / "ready_b.flag";
        const fs::path go_file = tmp.path / "go.flag";

        SpawnedProcess proc_a;
        SpawnedProcess proc_b;
        STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_race", race_scene.string(), "Arch", ready_a.string(), go_file.string()},
            proc_a));
        STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
            self_exe,
            {"--worker", "first_save_race", race_scene.string(), "Bridge", ready_b.string(), go_file.string()},
            proc_b));

        bool both_ready = false;
        for (uint32_t iter = 0u; iter < 5000u; ++iter) {
            std::error_code ec_a;
            std::error_code ec_b;
            if (fs::exists(ready_a, ec_a) && !ec_a && fs::exists(ready_b, ec_b) && !ec_b) {
                both_ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(both_ready);
        {
            std::ofstream gfs(go_file, std::ios::binary | std::ios::trunc);
            gfs << "go\n";
            gfs.flush();
        }

        const int rc_a = proc_a.wait_exit();
        const int rc_b = proc_b.wait_exit();
        STRATUM_EXPECT_EQ((rc_a == 0 ? 1 : 0) + (rc_b == 0 ? 1 : 0), 1);
        STRATUM_EXPECT_EQ((rc_a == 42 ? 1 : 0) + (rc_b == 42 ? 1 : 0), 1);

        auto winner = load_stscene(race_scene);
        STRATUM_EXPECT_TRUE(winner.has_value());
        STRATUM_EXPECT_TRUE(validate_scene(*winner).has_value());
        const bool has_arch = (find_entity(*winner, "Arch") != nullptr);
        const bool has_bridge = (find_entity(*winner, "Bridge") != nullptr);
        STRATUM_EXPECT_EQ((has_arch ? 1 : 0) + (has_bridge ? 1 : 0), 1);
        if (rc_a == 0) {
            STRATUM_EXPECT_TRUE(has_arch);
        } else {
            STRATUM_EXPECT_TRUE(has_bridge);
        }
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // Part B: Real concurrent `stratum tool scene.patch --allow-missing-scene` OS processes
        // racing with `conflict_policy: "merge"` on an initially nonexistent scene -> BOTH Arch AND Bridge preserved!
#ifdef STRATUM_CLI_BIN
        const fs::path cli_bin(STRATUM_CLI_BIN);
        if (fs::exists(cli_bin)) {
            const fs::path cli_merge_scene = tmp.path / "cli_mp_first_merge.stscene";
            SpawnedProcess cli_a;
            SpawnedProcess cli_b;
            STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                cli_bin,
                {"tool", "scene.patch", "--scene", cli_merge_scene.string(), "--allow-missing-scene",
                 "--args", R"({"save":true,"conflict_policy":"merge","ops":[{"op":"add","name":"Arch","pos":[1,2,0],"mesh":"proc://cube"}]})"},
                cli_a));
            STRATUM_EXPECT_TRUE(SpawnedProcess::spawn(
                cli_bin,
                {"tool", "scene.patch", "--scene", cli_merge_scene.string(), "--allow-missing-scene",
                 "--args", R"({"save":true,"conflict_policy":"merge","ops":[{"op":"add","name":"Bridge","pos":[6,2,0],"mesh":"proc://sphere"}]})"},
                cli_b));
            STRATUM_EXPECT_EQ(cli_a.wait_exit(), 0);
            STRATUM_EXPECT_EQ(cli_b.wait_exit(), 0);

            auto merged_cli = load_stscene(cli_merge_scene);
            STRATUM_EXPECT_TRUE(merged_cli.has_value());
            STRATUM_EXPECT_TRUE(validate_scene(*merged_cli).has_value());
            STRATUM_EXPECT_TRUE(find_entity(*merged_cli, "Arch") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(*merged_cli, "Bridge") != nullptr);
            STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
        }
#endif
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_file_lock_mt_contention_timeout_and_move_semantics) {
    TempDirGuard tmp("r3_mt_lock_tsan");
    const fs::path scene_a = tmp.path / "mt_lock_a.stscene";
    const fs::path scene_a_alias = tmp.path / "." / "mt_lock_a.stscene";
    const fs::path scene_b = tmp.path / "mt_lock_b.stscene";

    {
        const SceneDocument base = make_base_scene();
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_a, base).has_value());
        STRATUM_EXPECT_TRUE(save_stscene_atomic(scene_b, base).has_value());

        // 1. Immediate timeout_ms == 0 try, same-thread non-recursive timeout, canonical alias contention,
        //    positive timeout duration, and prompt wakeup on notify_one() release.
        auto lock_a = SceneFileLock::acquire(scene_a);
        STRATUM_EXPECT_TRUE(lock_a.has_value() && lock_a->is_locked());
        STRATUM_EXPECT_TRUE(lock_a->matches_path(scene_a));
        STRATUM_EXPECT_TRUE(lock_a->matches_path(scene_a_alias));

        // Same-thread re-acquire with timeout_ms == 0 fails immediately without deadlock or UB.
        {
            SceneLockOptions zero_opts{};
            zero_opts.timeout_ms = 0u;
            auto same_thread_zero = SceneFileLock::acquire(scene_a, zero_opts);
            STRATUM_EXPECT_FALSE(same_thread_zero.has_value());
            STRATUM_EXPECT_TRUE(lock_a->is_locked());
        }

        // Cross-thread immediate try (timeout_ms == 0) via both canonical & alias paths fails promptly.
        {
            std::atomic<bool> canon_failed{false};
            std::atomic<bool> alias_failed{false};
            std::atomic<int64_t> elapsed_ms{-1};
            std::thread t([&]() {
                const auto t0 = std::chrono::steady_clock::now();
                SceneLockOptions zero_opts{};
                zero_opts.timeout_ms = 0u;
                auto r1 = SceneFileLock::acquire(scene_a, zero_opts);
                auto r2 = SceneFileLock::acquire(scene_a_alias, zero_opts);
                elapsed_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count(),
                                 std::memory_order_release);
                canon_failed.store(!r1.has_value(), std::memory_order_release);
                alias_failed.store(!r2.has_value(), std::memory_order_release);
            });
            t.join();
            STRATUM_EXPECT_TRUE(canon_failed.load(std::memory_order_acquire));
            STRATUM_EXPECT_TRUE(alias_failed.load(std::memory_order_acquire));
            STRATUM_EXPECT_TRUE(elapsed_ms.load(std::memory_order_acquire) < 500);
        }

        // Positive timeout waits until deadline (spurious-wakeup safe) when lock remains held.
        {
            std::atomic<bool> timed_out{false};
            std::atomic<int64_t> waited_ms{-1};
            std::thread t([&]() {
                const auto t0 = std::chrono::steady_clock::now();
                SceneLockOptions opts{};
                opts.timeout_ms = 60u;
                auto res = SceneFileLock::acquire(scene_a, opts);
                waited_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count(),
                                std::memory_order_release);
                timed_out.store(!res.has_value(), std::memory_order_release);
            });
            t.join();
            STRATUM_EXPECT_TRUE(timed_out.load(std::memory_order_acquire));
            STRATUM_EXPECT_TRUE(waited_ms.load(std::memory_order_acquire) >= 40);
        }

        // Waiting thread with long timeout wakes promptly when holder releases lock.
        {
            std::mutex ready_mu;
            std::condition_variable ready_cv;
            bool waiter_started = false;
            std::atomic<bool> acquired{false};
            std::atomic<int64_t> wake_ms{-1};
            uint64_t shared_payload = 0u;

            std::thread waiter([&]() {
                {
                    std::lock_guard<std::mutex> lk(ready_mu);
                    waiter_started = true;
                }
                ready_cv.notify_one();

                const auto t0 = std::chrono::steady_clock::now();
                SceneLockOptions opts{};
                opts.timeout_ms = 5000u;
                auto res = SceneFileLock::acquire(scene_a, opts);
                wake_ms.store(std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count(),
                              std::memory_order_release);
                if (res && res->is_locked()) {
                    // Non-atomic read synchronized strictly via SceneFileLock unlock -> acquire!
                    if (shared_payload == 0xC0FFEE42ULL) {
                        acquired.store(true, std::memory_order_release);
                    }
                    res->unlock();
                }
            });

            {
                std::unique_lock<std::mutex> lk(ready_mu);
                ready_cv.wait(lk, [&]() { return waiter_started; });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            shared_payload = 0xC0FFEE42ULL;
            lock_a->unlock();
            waiter.join();

            STRATUM_EXPECT_TRUE(acquired.load(std::memory_order_acquire));
            STRATUM_EXPECT_TRUE(wake_ms.load(std::memory_order_acquire) < 2500);
        }

        // 2. Move construction, move assignment (into empty & already-locked), double-unlock, and
        //    cross-thread ownership handoff (legal & TSan-clean with cv+bool lock).
        {
            auto lk_a = SceneFileLock::acquire(scene_a);
            auto lk_b = SceneFileLock::acquire(scene_b);
            STRATUM_EXPECT_TRUE(lk_a.has_value() && lk_a->is_locked());
            STRATUM_EXPECT_TRUE(lk_b.has_value() && lk_b->is_locked());

            // Move-construct from lk_a
            SceneFileLock moved_a(std::move(*lk_a));
            STRATUM_EXPECT_FALSE(lk_a->is_locked());
            STRATUM_EXPECT_TRUE(moved_a.is_locked());
            STRATUM_EXPECT_TRUE(moved_a.matches_path(scene_a));

            // Move-assign moved_a into lk_b -> MUST release scene_b and keep scene_a locked!
            *lk_b = std::move(moved_a);
            STRATUM_EXPECT_FALSE(moved_a.is_locked());
            STRATUM_EXPECT_TRUE(lk_b->is_locked());
            STRATUM_EXPECT_TRUE(lk_b->matches_path(scene_a));
            STRATUM_EXPECT_FALSE(lk_b->matches_path(scene_b));

            {
                SceneLockOptions zero_opts{};
                zero_opts.timeout_ms = 0u;
                // scene_b was unlocked by move-assignment -> immediately acquirable!
                auto probe_b = SceneFileLock::acquire(scene_b, zero_opts);
                STRATUM_EXPECT_TRUE(probe_b.has_value() && probe_b->is_locked());
                probe_b->unlock();
                probe_b->unlock(); // idempotent double unlock
                // scene_a is STILL locked by *lk_b -> immediate try fails!
                auto probe_a = SceneFileLock::acquire(scene_a, zero_opts);
                STRATUM_EXPECT_FALSE(probe_a.has_value());
            }

            // Cross-thread move handoff: unlock *lk_b on a different thread while a waiter blocks!
            uint64_t handoff_value = 100u;
            SceneFileLock transfer_lock = std::move(*lk_b);
            STRATUM_EXPECT_FALSE(lk_b->is_locked());
            STRATUM_EXPECT_TRUE(transfer_lock.is_locked());

            std::atomic<bool> next_holder_ok{false};
            std::thread releaser([lk = std::move(transfer_lock), &handoff_value]() mutable {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                handoff_value = 200u;
                lk.unlock();
            });
            std::thread waiter([&]() {
                SceneLockOptions opts{};
                opts.timeout_ms = 5000u;
                auto res = SceneFileLock::acquire(scene_a, opts);
                if (res && res->is_locked()) {
                    if (handoff_value == 200u) {
                        next_holder_ok.store(true, std::memory_order_release);
                    }
                    res->unlock();
                }
            });
            releaser.join();
            waiter.join();
            STRATUM_EXPECT_TRUE(next_holder_ok.load(std::memory_order_acquire));
            STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
        }

        // 3. 8-thread contention storm mixing generous, short, and zero timeouts on canonical + alias paths.
        {
            constexpr uint32_t kGenerousThreads = 4u;
            constexpr uint32_t kTimeoutThreads = 4u;
            constexpr uint32_t kTotalThreads = kGenerousThreads + kTimeoutThreads;
            constexpr uint32_t kRounds = 20u;

            std::mutex start_mu;
            std::condition_variable start_cv;
            uint32_t ready_count = 0u;
            bool go = false;

            std::atomic<bool> in_cs{false};
            std::atomic<uint32_t> overlap_violations{0u};
            std::atomic<uint32_t> generous_acquisitions{0u};
            std::atomic<uint32_t> short_acquisitions{0u};
            std::atomic<uint32_t> short_timeouts{0u};
            uint64_t unprotected_shared_counter = 0u; // Strictly guarded by SceneFileLock (TSan checks!)

            std::vector<std::thread> workers;
            workers.reserve(kTotalThreads);
            for (uint32_t tid = 0u; tid < kTotalThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    {
                        std::unique_lock<std::mutex> lk(start_mu);
                        ++ready_count;
                        start_cv.notify_all();
                        start_cv.wait(lk, [&]() { return go; });
                    }
                    const bool generous = (tid < kGenerousThreads);
                    for (uint32_t r = 0u; r < kRounds; ++r) {
                        const fs::path& target = ((tid + r) % 2u == 0u) ? scene_a : scene_a_alias;
                        SceneLockOptions opts{};
                        if (generous) {
                            opts.timeout_ms = 5000u;
                        } else {
                            opts.timeout_ms = (r % 2u == 0u) ? 0u : 5u;
                        }
                        auto lk = SceneFileLock::acquire(target, opts);
                        if (lk) {
                            if (in_cs.exchange(true, std::memory_order_acq_rel)) {
                                overlap_violations.fetch_add(1u, std::memory_order_relaxed);
                            }
                            ++unprotected_shared_counter;
                            if (generous && (r % 4u == 0u)) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            } else {
                                std::this_thread::yield();
                            }
                            in_cs.store(false, std::memory_order_release);
                            lk->unlock();
                            if (generous) {
                                generous_acquisitions.fetch_add(1u, std::memory_order_relaxed);
                            } else {
                                short_acquisitions.fetch_add(1u, std::memory_order_relaxed);
                            }
                        } else if (!generous) {
                            short_timeouts.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                });
            }

            {
                std::unique_lock<std::mutex> lk(start_mu);
                start_cv.wait(lk, [&]() { return ready_count == kTotalThreads; });
                go = true;
            }
            start_cv.notify_all();

            for (auto& w : workers) {
                w.join();
            }

            STRATUM_EXPECT_EQ(overlap_violations.load(), 0u);
            STRATUM_EXPECT_EQ(generous_acquisitions.load(), kGenerousThreads * kRounds);
            STRATUM_EXPECT_EQ(short_acquisitions.load() + short_timeouts.load(), kTimeoutThreads * kRounds);
            STRATUM_EXPECT_EQ(unprotected_shared_counter,
                              static_cast<uint64_t>(generous_acquisitions.load() + short_acquisitions.load()));
            STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_revision_mt_concurrent_first_save_and_merge_stress) {
    TempDirGuard tmp("r3_mt_first_merge");

    {
        // Part A: 6 threads racing on MustBeAbsent first-save across 5 fresh scene paths ->
        // EXACTLY 1 winner and EXACTLY 5 Conflicts with target_already_exists == true per trial!
        constexpr uint32_t kTrials = 5u;
        constexpr uint32_t kThreads = 6u;

        for (uint32_t trial = 0u; trial < kTrials; ++trial) {
            const fs::path trial_scene = tmp.path / std::format("mt_first_save_{}.stscene", trial);

            std::mutex start_mu;
            std::condition_variable start_cv;
            uint32_t ready_count = 0u;
            bool go = false;

            std::atomic<uint32_t> winners{0u};
            std::atomic<uint32_t> conflicts{0u};
            std::atomic<uint32_t> unexpected_errors{0u};
            std::mutex rev_mu;
            std::string winner_rev;
            std::vector<std::string> observed_actual_revs;

            std::vector<std::thread> threads;
            threads.reserve(kThreads);
            for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                threads.emplace_back([&, tid]() {
                    SceneDocument doc{};
                    doc.name = "MtFirstSaveTrial";
                    doc.schema_version = kCurrentSceneSchemaVersion;
                    SceneEntity ent{};
                    ent.name = std::format("FirstSave_T{}", tid);
                    ent.pos = Float3{static_cast<float>(tid), 1.0f, 0.0f};
                    ent.mesh = "proc://cube";
                    doc.entities.push_back(std::move(ent));

                    {
                        std::unique_lock<std::mutex> lk(start_mu);
                        ++ready_count;
                        start_cv.notify_all();
                        start_cv.wait(lk, [&]() { return go; });
                    }

                    SceneRevision new_rev{};
                    SaveConflictInfo cinfo{};
                    SceneLockOptions opts{};
                    opts.timeout_ms = 5000u;
                    Status st = save_stscene_atomic(
                        trial_scene, doc, SceneWriteCondition::must_be_absent(), &new_rev, &cinfo, opts);
                    if (st) {
                        winners.fetch_add(1u, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(rev_mu);
                        winner_rev = new_rev.token;
                    } else if (st.error().code == ErrorCode::Conflict &&
                               cinfo.target_already_exists &&
                               cinfo.expected_revision == "<absent>" &&
                               !cinfo.actual_revision.empty()) {
                        conflicts.fetch_add(1u, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(rev_mu);
                        observed_actual_revs.push_back(cinfo.actual_revision);
                    } else {
                        unexpected_errors.fetch_add(1u, std::memory_order_relaxed);
                    }
                });
            }

            {
                std::unique_lock<std::mutex> lk(start_mu);
                start_cv.wait(lk, [&]() { return ready_count == kThreads; });
                go = true;
            }
            start_cv.notify_all();

            for (auto& t : threads) {
                t.join();
            }

            STRATUM_EXPECT_EQ(unexpected_errors.load(), 0u);
            STRATUM_EXPECT_EQ(winners.load(), 1u);
            STRATUM_EXPECT_EQ(conflicts.load(), kThreads - 1u);
            STRATUM_EXPECT_FALSE(winner_rev.empty());
            for (const std::string& rev : observed_actual_revs) {
                STRATUM_EXPECT_EQ(rev, winner_rev);
            }
            auto loaded = load_stscene(trial_scene);
            STRATUM_EXPECT_TRUE(loaded.has_value());
            if (loaded) {
                STRATUM_EXPECT_TRUE(validate_scene(*loaded).has_value());
                STRATUM_EXPECT_EQ(loaded->entities.size(), 1u);
            }
        }
        STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

        // Part B: 6 threads racing on an initially nonexistent scene with MustBeAbsent -> 3-way merge
        //         -> ExpectedRevision CAS retry -> ALL 6 unique entities preserved with 0 lost updates!
        {
            const fs::path merge_scene = tmp.path / "mt_first_merge.stscene";
            SceneDocument empty_base{};
            empty_base.name = "MtFirstMerge";
            empty_base.schema_version = kCurrentSceneSchemaVersion;

            std::mutex start_mu;
            std::condition_variable start_cv;
            uint32_t ready_count = 0u;
            bool go = false;

            std::atomic<uint32_t> committed{0u};
            std::atomic<uint32_t> merge_failures{0u};

            std::vector<std::thread> threads;
            threads.reserve(kThreads);
            for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                threads.emplace_back([&, tid]() {
                    SceneDocument local_doc = empty_base;
                    SceneEntity ent{};
                    ent.name = std::format("Merged_T{}", tid);
                    ent.pos = Float3{static_cast<float>(tid) * 2.0f, 1.5f, 0.0f};
                    ent.mesh = "proc://sphere";
                    local_doc.entities.push_back(std::move(ent));

                    {
                        std::unique_lock<std::mutex> lk(start_mu);
                        ++ready_count;
                        start_cv.notify_all();
                        start_cv.wait(lk, [&]() { return go; });
                    }

                    bool saved = false;
                    SceneLockOptions opts{};
                    opts.timeout_ms = 5000u;
                    for (uint32_t attempt = 0u; attempt < 64u && !saved; ++attempt) {
                        if (attempt == 0u) {
                            Status st = save_stscene_atomic(
                                merge_scene, local_doc, SceneWriteCondition::must_be_absent(), nullptr, nullptr, opts);
                            if (st) {
                                saved = true;
                                break;
                            }
                            if (st.error().code != ErrorCode::Conflict) {
                                merge_failures.fetch_add(1u, std::memory_order_relaxed);
                                break;
                            }
                        }

                        auto lk = SceneFileLock::acquire(merge_scene, opts);
                        if (!lk) {
                            merge_failures.fetch_add(1u, std::memory_order_relaxed);
                            break;
                        }
                        auto disk_doc = load_stscene(merge_scene);
                        if (!disk_doc) {
                            merge_failures.fetch_add(1u, std::memory_order_relaxed);
                            break;
                        }
                        const SceneRevision disk_rev = compute_scene_revision(*disk_doc);
                        const SceneMergeResult merged = merge_scene_documents(empty_base, local_doc, *disk_doc);
                        if (merged.has_conflicts()) {
                            merge_failures.fetch_add(1u, std::memory_order_relaxed);
                            break;
                        }
                        Status st = save_stscene_atomic_locked(
                            *lk, merge_scene, merged.merged_doc, SceneWriteCondition::expected(disk_rev.token));
                        if (st) {
                            saved = true;
                        } else if (st.error().code != ErrorCode::Conflict) {
                            merge_failures.fetch_add(1u, std::memory_order_relaxed);
                            break;
                        }
                    }
                    if (saved) {
                        committed.fetch_add(1u, std::memory_order_relaxed);
                    }
                });
            }

            {
                std::unique_lock<std::mutex> lk(start_mu);
                start_cv.wait(lk, [&]() { return ready_count == kThreads; });
                go = true;
            }
            start_cv.notify_all();

            for (auto& t : threads) {
                t.join();
            }

            STRATUM_EXPECT_EQ(merge_failures.load(), 0u);
            STRATUM_EXPECT_EQ(committed.load(), kThreads);
            STRATUM_EXPECT_FALSE(has_sidecar_lock_or_tmp_files(tmp.path));

            auto final_doc = load_stscene(merge_scene);
            STRATUM_EXPECT_TRUE(final_doc.has_value());
            if (final_doc) {
                STRATUM_EXPECT_TRUE(validate_scene(*final_doc).has_value());
                STRATUM_EXPECT_EQ(final_doc->entities.size(), kThreads);
                for (uint32_t tid = 0u; tid < kThreads; ++tid) {
                    STRATUM_EXPECT_TRUE(find_entity(*final_doc, std::format("Merged_T{}", tid)) != nullptr);
                }
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--worker") == 0) {
        return run_worker_mode(argc, argv);
    }
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
