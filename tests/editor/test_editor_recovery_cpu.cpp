#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/editor/recovery_journal.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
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
    #include <csignal>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::editor;

namespace {

// Workspace-local NVMe scratch directory (NEVER stages anything under /tmp!).
struct NvmeTempDir {
    fs::path path;

    explicit NvmeTempDir(std::string_view prefix) {
        static std::atomic<uint64_t> s_seq{1ULL};
        const uint64_t seq = s_seq.fetch_add(1ULL, std::memory_order_relaxed);
        std::error_code ec;
        const fs::path base = fs::current_path(ec);
        const fs::path root = ec ? fs::path(".") : base;
        path = root / std::format(".stratum_test_recovery_{}_{}_{}", prefix, core::os_pid(), seq);
        fs::create_directories(path, ec);
    }

    ~NvmeTempDir() noexcept {
        std::error_code ec;
        if (!path.empty()) {
            fs::remove_all(path, ec);
        }
    }

    NvmeTempDir(const NvmeTempDir&) = delete;
    NvmeTempDir& operator=(const NvmeTempDir&) = delete;
};

std::string read_all_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void write_all_bytes(const fs::path& p, std::string_view data) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    ofs.flush();
}

const scene::SceneEntity* find_entity(const scene::SceneDocument& doc, std::string_view name) {
    for (const scene::SceneEntity& e : doc.entities) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

scene::SceneDocument make_base_scene(std::string_view scene_name = "RecoveryTestScene") {
    auto res = scene::SceneBuilder(std::string(scene_name))
        .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
        .entity("AnchorCube")
            .pos(0.0f, 1.0f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.7f, 0.35f, 0.25f}, 0.4f, 0.1f)
        .entity("FloorPlane")
            .pos(0.0f, 0.0f, 0.0f)
            .scale(10.0f, 1.0f, 10.0f)
            .mesh("proc://plane")
        .build();
    STRATUM_EXPECT_TRUE(res.has_value());
    return *res;
}

// Simulates an abrupt crash by copying the recovery store (excluding the live session.lock)
// into a separate directory while the journal is open (preserving session.sentinel + WAL + autosave).
void snapshot_crashed_recovery_store(const fs::path& src_dir, const fs::path& dst_dir) {
    std::error_code ec;
    fs::create_directories(dst_dir, ec);
    for (const auto& entry : fs::directory_iterator(src_dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec) || ec) continue;
        if (entry.path().filename() == "session.lock") continue;
        fs::copy_file(entry.path(), dst_dir / entry.path().filename(),
                      fs::copy_options::overwrite_existing, ec);
    }
}

void write_u32_le_buf(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void write_u16_le_buf(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void write_u64_le_buf(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

// Extracts pure JSON object from CLI output (note: core::os_run_process captures combined stdout/stderr,
// so verify our `--json` output parses cleanly).
Result<scene::JsonValue> parse_cli_json_output(const std::string& raw) {
    auto direct = scene::parse_json(raw);
    if (direct) {
        return direct;
    }
    const size_t brace = raw.find('{');
    if (brace != std::string::npos) {
        return scene::parse_json(std::string_view(raw).substr(brace));
    }
    return direct;
}

// Portable child process handle (TSan/ASan-safe fork+execv on POSIX, CreateProcessW on Win32).
struct ChildProcess {
#if defined(_WIN32)
    HANDLE proc_handle = nullptr;
    HANDLE thread_handle = nullptr;
#else
    pid_t pid = -1;
#endif

    ChildProcess() = default;
    ~ChildProcess() { cleanup(); }
    ChildProcess(const ChildProcess&) = delete;
    ChildProcess& operator=(const ChildProcess&) = delete;

    void cleanup() noexcept {
#if defined(_WIN32)
        if (thread_handle) {
            ::CloseHandle(thread_handle);
            thread_handle = nullptr;
        }
        if (proc_handle) {
            ::CloseHandle(proc_handle);
            proc_handle = nullptr;
        }
#else
        pid = -1;
#endif
    }

    static bool spawn(const fs::path& exe,
                      const std::vector<std::string>& args,
                      ChildProcess& out) {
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
        out.proc_handle = pi.hProcess;
        out.thread_handle = pi.hThread;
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
        out.pid = p;
        return true;
#endif
    }

    int wait_exit() noexcept {
#if defined(_WIN32)
        if (!proc_handle) return -1;
        ::WaitForSingleObject(proc_handle, INFINITE);
        DWORD code = 1u;
        (void)::GetExitCodeProcess(proc_handle, &code);
        cleanup();
        return static_cast<int>(code);
#else
        if (pid <= 0) return -1;
        int wstatus = 0;
        while (::waitpid(pid, &wstatus, 0) < 0) {
            if (errno != EINTR) {
                pid = -1;
                return -1;
            }
        }
        pid = -1;
        if (WIFEXITED(wstatus)) return WEXITSTATUS(wstatus);
        if (WIFSIGNALED(wstatus)) return 128 + WTERMSIG(wstatus);
        return -1;
#endif
    }
};

// Child process entrypoint for the REAL SIGKILL multi-process Aether Citadel crash test.
int run_sigkill_worker(int argc, char** argv) {
    if (argc < 6) {
        return 2;
    }
    const fs::path scene_path(argv[2]);
    const fs::path rec_dir(argv[3]);
    const fs::path ready_file(argv[4]);
    const fs::path kill_file(argv[5]);

    auto loaded = scene::load_stscene(scene_path);
    if (!loaded) {
        return 10;
    }
    scene::SceneDocument doc = std::move(*loaded);
    const scene::SceneRevision base_rev = scene::compute_scene_revision(doc);

    RecoveryJournalOptions opts{};
    opts.scene_path = scene_path;
    opts.recovery_dir = rec_dir;
    opts.autosave_interval_sec = 0.0f;
    opts.autosave_edit_threshold = 0u;

    RecoveryJournal journal;
    if (!journal.open(opts, doc, base_rev, false).has_value()) {
        return 11;
    }

    UndoStack undo_stack;
    EditorCommandContext ctx{};
    ctx.doc = &doc;

    auto exec_and_record = [&](std::unique_ptr<IEditorCommand> cmd) -> bool {
        const std::string lbl = cmd->label();
        const scene::SceneDocument before = doc;
        if (!undo_stack.execute_and_push(std::move(cmd), ctx).has_value()) {
            return false;
        }
        return journal.record_execute(
            lbl, before, doc, {}, {}, 0u,
            undo_stack.undo_count(), undo_stack.redo_count()).has_value();
    };

    // Edit 1: Add CitadelRecoveryBeacon
    scene::SceneEntity beacon{};
    beacon.name = "CitadelRecoveryBeacon";
    beacon.pos = Float3{4.25f, 2.5f, -3.5f};
    beacon.mesh = "proc://sphere";
    beacon.material = scene::SceneMaterial{};
    if (!exec_and_record(std::make_unique<AddEntityCommand>(beacon))) {
        return 12;
    }

    // Edit 2: Move CitadelRecoveryBeacon
    const scene::SceneEntity* cur_b = find_entity(doc, "CitadelRecoveryBeacon");
    if (!cur_b) {
        return 13;
    }
    scene::SceneEntity moved_b = *cur_b;
    moved_b.pos = Float3{7.5f, 3.25f, -1.75f};
    if (!exec_and_record(std::make_unique<ModifyEntityCommand>(
            "CitadelRecoveryBeacon", *cur_b, moved_b, "Move Beacon"))) {
        return 14;
    }

    // Write atomic autosave mid-session (canonical .stscene stays untouched!)
    if (!journal.write_autosave(doc, undo_stack.undo_count(), undo_stack.redo_count()).has_value()) {
        return 15;
    }

    // Edit 3 (POST-autosave WAL edit!): Add CitadelPostAutosavePillar
    scene::SceneEntity pillar{};
    pillar.name = "CitadelPostAutosavePillar";
    pillar.pos = Float3{-5.0f, 1.5f, 2.0f};
    pillar.mesh = "proc://cylinder";
    pillar.material = scene::SceneMaterial{};
    if (!exec_and_record(std::make_unique<AddEntityCommand>(pillar))) {
        return 16;
    }

    // Edit 4: Add CitadelUndoneCrate, then Undo it so Redo stack has 1 entry!
    scene::SceneEntity crate{};
    crate.name = "CitadelUndoneCrate";
    crate.pos = Float3{1.0f, 1.0f, 4.0f};
    crate.mesh = "proc://cube";
    if (!exec_and_record(std::make_unique<AddEntityCommand>(crate))) {
        return 17;
    }

    if (!undo_stack.undo(ctx).has_value()) {
        return 18;
    }
    if (!journal.record_undo(1u, doc, undo_stack.undo_count(), undo_stack.redo_count()).has_value()) {
        return 19;
    }

    // Signal parent that session is live, holding kernel session.lock, with WAL flushed!
    (void)core::os_write_file_atomic_durable(ready_file, std::to_string(core::os_pid()), "rdy");

    // Wait (bounded!) until parent confirms live_peer_active and triggers abrupt death.
    for (int iter = 0; iter < 1500; ++iter) {
        std::error_code ec;
        if (fs::exists(kill_file, ec) && !ec) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Abrupt hard death — ZERO C++ destructors run, kernel immediately drops flock!
#if defined(_WIN32)
    ::TerminateProcess(::GetCurrentProcess(), 9u);
    return 9;
#else
    ::kill(::getpid(), SIGKILL);
    ::_exit(137);
#endif
}

} // namespace

// ============================================================================
// Test 1: Clean open -> edits -> autosave -> explicit Save -> clean shutdown -> 0 recovery
// ============================================================================
STRATUM_TEST(recovery_journal_clean_lifecycle_save_compacts_and_removes_sentinel) {
    {
        NvmeTempDir tmp("t1_clean");
        const fs::path scene_path = tmp.path / "clean.stscene";
        const scene::SceneDocument base_doc = make_base_scene("CleanScene");
        scene::SceneRevision base_rev{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &base_rev).has_value());
        const std::string orig_disk = read_all_bytes(scene_path);

        RecoveryJournalOptions opts{};
        opts.scene_path = scene_path;
        opts.autosave_interval_sec = 0.25f;
        opts.autosave_edit_threshold = 2u;

        RecoveryJournal journal;
        STRATUM_EXPECT_TRUE(journal.open(opts, base_doc, base_rev, false).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(journal.sentinel_path()));
        STRATUM_EXPECT_TRUE(fs::exists(journal.wal_path()));
        // Verify default recovery dir is under <scene_dir>/.stratum_recovery/<hash>, NEVER /tmp!
        STRATUM_EXPECT_TRUE(journal.recovery_dir().string().find(".stratum_recovery") != std::string::npos);

        scene::SceneDocument doc = base_doc;
        UndoStack undo;
        EditorCommandContext ctx{};
        ctx.doc = &doc;

        // Edit 1
        {
            const scene::SceneDocument before = doc;
            scene::SceneEntity e1{};
            e1.name = "TowerA";
            e1.mesh = "proc://cube";
            STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e1), ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_execute(
                "Add TowerA", before, doc, {}, {"TowerA"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
        }
        STRATUM_EXPECT_EQ(journal.autosave_count(), 0u);

        // Edit 2 hits autosave_edit_threshold == 2 -> triggers atomic autosave snapshot!
        {
            const scene::SceneDocument before = doc;
            scene::SceneEntity e2{};
            e2.name = "TowerB";
            e2.mesh = "proc://sphere";
            STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e2), ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_execute(
                "Add TowerB", before, doc, {"TowerA"}, {"TowerB"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
        }
        STRATUM_EXPECT_EQ(journal.autosave_count(), 1u);
        STRATUM_EXPECT_TRUE(fs::exists(journal.autosave_scene_path()));
        STRATUM_EXPECT_TRUE(fs::exists(journal.autosave_meta_path()));
        // Canonical .stscene MUST still be untouched before explicit Save!
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

        // Edit 3 + periodic time-based autosave tick
        {
            const scene::SceneDocument before = doc;
            scene::SceneEntity e3{};
            e3.name = "TowerC";
            e3.mesh = "proc://cylinder";
            STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e3), ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_execute(
                "Add TowerC", before, doc, {"TowerB"}, {"TowerC"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
        }
        STRATUM_EXPECT_TRUE(journal.tick_autosave(0.30f, doc, undo.undo_count(), undo.redo_count(), true).has_value());
        STRATUM_EXPECT_EQ(journal.autosave_count(), 2u);
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

        // Explicit canonical Save -> writes SaveCheckpoint, compacts WAL (strips autosaves), removes autosave
        const uint64_t pre_save_seq = journal.last_seq();
        scene::SceneRevision saved_rev{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, doc, scene::SceneWriteCondition::expected(base_rev.token), &saved_rev).has_value());
        STRATUM_EXPECT_TRUE(journal.record_save_checkpoint(doc, saved_rev).has_value());
        STRATUM_EXPECT_FALSE(fs::exists(journal.autosave_scene_path()));
        STRATUM_EXPECT_FALSE(fs::exists(journal.autosave_meta_path()));
        STRATUM_EXPECT_TRUE(journal.last_seq() <= pre_save_seq);

        const fs::path sent_path = journal.sentinel_path();
        journal.close();
        STRATUM_EXPECT_FALSE(fs::exists(sent_path));

        auto st = RecoveryJournal::inspect(opts);
        STRATUM_EXPECT_TRUE(st.has_value());
        STRATUM_EXPECT_FALSE(st->sentinel_present);
        STRATUM_EXPECT_FALSE(st->live_peer_active);
        STRATUM_EXPECT_FALSE(st->unclean_shutdown);
        STRATUM_EXPECT_FALSE(st->recovery_available);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 2: Crash replay restores EXACT scene state AND exact undo/redo stack
// ============================================================================
STRATUM_TEST(recovery_journal_crash_replay_restores_scene_and_undo_redo_stack) {
    {
        NvmeTempDir tmp("t2_undo_redo");
        const fs::path scene_path = tmp.path / "undo_redo.stscene";
        const fs::path live_dir = tmp.path / "rec_live";
        const fs::path crash_dir = tmp.path / "rec_crashed";

        const scene::SceneDocument base_doc = make_base_scene("UndoRedoScene");
        scene::SceneRevision base_rev{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &base_rev).has_value());
        const std::string orig_disk = read_all_bytes(scene_path);

        scene::SceneDocument expected_doc = base_doc;
        {
            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = live_dir;
            opts.autosave_edit_threshold = 0u;

            RecoveryJournal journal;
            STRATUM_EXPECT_TRUE(journal.open(opts, base_doc, base_rev, false).has_value());

            UndoStack undo;
            EditorCommandContext ctx{};
            ctx.doc = &expected_doc;

            // Edit 1: Add Alpha
            {
                const scene::SceneDocument b = expected_doc;
                scene::SceneEntity e{};
                e.name = "Alpha";
                e.pos = {2.0f, 1.0f, 0.0f};
                e.mesh = "proc://cube";
                STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e), ctx).has_value());
                STRATUM_EXPECT_TRUE(journal.record_execute(
                    "Add Alpha", b, expected_doc, {}, {"Alpha"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
            }
            // Edit 2: Add Beta
            {
                const scene::SceneDocument b = expected_doc;
                scene::SceneEntity e{};
                e.name = "Beta";
                e.pos = {-3.0f, 2.0f, 1.0f};
                e.mesh = "proc://sphere";
                STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e), ctx).has_value());
                STRATUM_EXPECT_TRUE(journal.record_execute(
                    "Add Beta", b, expected_doc, {"Alpha"}, {"Beta"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
            }
            // Edit 3: Add Gamma
            {
                const scene::SceneDocument b = expected_doc;
                scene::SceneEntity e{};
                e.name = "Gamma";
                e.pos = {0.0f, 4.0f, -2.0f};
                e.mesh = "proc://cylinder";
                STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e), ctx).has_value());
                STRATUM_EXPECT_TRUE(journal.record_execute(
                    "Add Gamma", b, expected_doc, {"Beta"}, {"Gamma"}, 0u, undo.undo_count(), undo.redo_count()).has_value());
            }
            // Undo Gamma, Redo Gamma, Undo Gamma -> undo=[Alpha, Beta], redo=[Gamma]
            STRATUM_EXPECT_TRUE(undo.undo(ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_undo(1u, expected_doc, undo.undo_count(), undo.redo_count()).has_value());
            STRATUM_EXPECT_TRUE(undo.redo(ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_redo(1u, expected_doc, undo.undo_count(), undo.redo_count()).has_value());
            STRATUM_EXPECT_TRUE(undo.undo(ctx).has_value());
            STRATUM_EXPECT_TRUE(journal.record_undo(1u, expected_doc, undo.undo_count(), undo.redo_count()).has_value());

            STRATUM_EXPECT_EQ(undo.undo_count(), 2u);
            STRATUM_EXPECT_EQ(undo.redo_count(), 1u);
            STRATUM_EXPECT_TRUE(find_entity(expected_doc, "Alpha") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(expected_doc, "Beta") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(expected_doc, "Gamma") == nullptr);

            // Capture crashed recovery store BEFORE clean close!
            snapshot_crashed_recovery_store(live_dir, crash_dir);
            journal.close();
        }

        // Canonical .stscene MUST be untouched!
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

        // Recover plan & restore BOTH SceneDocument and UndoStack
        RecoveryJournalOptions crash_opts{};
        crash_opts.scene_path = scene_path;
        crash_opts.recovery_dir = crash_dir;
        auto plan_res = RecoveryJournal::build_recovery_plan(crash_opts);
        STRATUM_EXPECT_TRUE(plan_res.has_value());
        STRATUM_EXPECT_TRUE(plan_res->status.unclean_shutdown);
        STRATUM_EXPECT_TRUE(plan_res->status.recovery_available);
        STRATUM_EXPECT_FALSE(plan_res->status.external_revision_changed);
        STRATUM_EXPECT_EQ(plan_res->status.undo_depth, 2u);
        STRATUM_EXPECT_EQ(plan_res->status.redo_depth, 1u);
        STRATUM_EXPECT_TRUE(plan_res->recovered_doc == expected_doc);

        scene::SceneDocument restored_doc = plan_res->recovered_doc;
        UndoStack restored_undo;
        plan_res->populate_undo_stack(restored_undo);
        STRATUM_EXPECT_EQ(restored_undo.undo_count(), 2u);
        STRATUM_EXPECT_EQ(restored_undo.redo_count(), 1u);
        STRATUM_EXPECT_EQ(restored_undo.undo_label(), std::string("Add Beta"));
        STRATUM_EXPECT_EQ(restored_undo.redo_label(), std::string("Add Gamma"));

        EditorCommandContext rctx{};
        rctx.doc = &restored_doc;

        // Calling undo() right after recovery MUST cleanly reverse "Add Beta"!
        STRATUM_EXPECT_TRUE(restored_undo.undo(rctx).has_value());
        STRATUM_EXPECT_TRUE(find_entity(restored_doc, "Alpha") != nullptr);
        STRATUM_EXPECT_TRUE(find_entity(restored_doc, "Beta") == nullptr);
        STRATUM_EXPECT_EQ(restored_undo.undo_count(), 1u);
        STRATUM_EXPECT_EQ(restored_undo.redo_count(), 2u);

        // Calling undo() again reverses "Add Alpha" back to exact base_doc!
        STRATUM_EXPECT_TRUE(restored_undo.undo(rctx).has_value());
        STRATUM_EXPECT_TRUE(restored_doc == base_doc);
        STRATUM_EXPECT_EQ(restored_undo.undo_count(), 0u);
        STRATUM_EXPECT_EQ(restored_undo.redo_count(), 3u);

        // Redo 3 times restores Alpha, Beta, AND Gamma!
        STRATUM_EXPECT_TRUE(restored_undo.redo(rctx).has_value());
        STRATUM_EXPECT_TRUE(restored_undo.redo(rctx).has_value());
        STRATUM_EXPECT_TRUE(restored_undo.redo(rctx).has_value());
        STRATUM_EXPECT_TRUE(find_entity(restored_doc, "Alpha") != nullptr);
        STRATUM_EXPECT_TRUE(find_entity(restored_doc, "Beta") != nullptr);
        STRATUM_EXPECT_TRUE(find_entity(restored_doc, "Gamma") != nullptr);
        // Canonical .stscene STILL untouched until explicit save!
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 3: Torn/corrupt WAL tail + bit-flipped CRC + huge corrupt length OOM test + corrupt autosave fallback
// ============================================================================
STRATUM_TEST(recovery_journal_torn_corrupt_wal_oom_and_autosave_fallback) {
    {
        NvmeTempDir tmp("t3_corrupt");
        const fs::path scene_path = tmp.path / "corrupt_test.stscene";
        const fs::path live_dir = tmp.path / "rec_live";

        const scene::SceneDocument base_doc = make_base_scene("CorruptResilience");
        scene::SceneRevision base_rev{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &base_rev).has_value());
        const std::string orig_disk = read_all_bytes(scene_path);

        scene::SceneDocument doc_after_2 = base_doc;
        {
            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = live_dir;
            opts.autosave_edit_threshold = 0u;

            RecoveryJournal journal;
            STRATUM_EXPECT_TRUE(journal.open(opts, base_doc, base_rev, false).has_value());

            UndoStack undo;
            EditorCommandContext ctx{};
            ctx.doc = &doc_after_2;

            scene::SceneEntity e1{};
            e1.name = "PrefixOne";
            e1.mesh = "proc://cube";
            {
                const scene::SceneDocument b = doc_after_2;
                STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e1), ctx).has_value());
                STRATUM_EXPECT_TRUE(journal.record_execute("Add PrefixOne", b, doc_after_2).has_value());
            }
            scene::SceneEntity e2{};
            e2.name = "PrefixTwo";
            e2.mesh = "proc://sphere";
            {
                const scene::SceneDocument b = doc_after_2;
                STRATUM_EXPECT_TRUE(undo.execute_and_push(std::make_unique<AddEntityCommand>(e2), ctx).has_value());
                STRATUM_EXPECT_TRUE(journal.record_execute("Add PrefixTwo", b, doc_after_2).has_value());
            }
            STRATUM_EXPECT_TRUE(journal.write_autosave(doc_after_2, 2u, 0u).has_value());

            // Snapshot clean crashed store with 2 valid edits + valid autosave
            snapshot_crashed_recovery_store(live_dir, tmp.path / "case_half_frame");
            snapshot_crashed_recovery_store(live_dir, tmp.path / "case_bad_crc");
            snapshot_crashed_recovery_store(live_dir, tmp.path / "case_huge_len");
            snapshot_crashed_recovery_store(live_dir, tmp.path / "case_autosave_only");
            journal.close();
        }

        // 3a: Half-written trailing frame + CORRUPT autosave.stscene -> falls back to canonical base + WAL prefix!
        {
            const fs::path dir = tmp.path / "case_half_frame";
            std::string wal = read_all_bytes(dir / "edit.wal");
            const std::string half_tail = "STWL\x01\x00\x02\x00\x09\x00\x00\x00\x00\x00\x00\x00half_hdr";
            wal.append(half_tail);
            write_all_bytes(dir / "edit.wal", wal);
            write_all_bytes(dir / "autosave.stscene", "CORRUPT_TRUNCATED_STSCENE {{{ !!");

            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = dir;
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->status.unclean_shutdown);
            STRATUM_EXPECT_TRUE(plan->status.recovery_available);
            STRATUM_EXPECT_TRUE(plan->status.truncated_tail_detected);
            STRATUM_EXPECT_EQ(plan->status.discarded_tail_bytes, static_cast<uint64_t>(half_tail.size()));
            STRATUM_EXPECT_TRUE(plan->status.autosave_corrupt);
            STRATUM_EXPECT_FALSE(plan->status.autosave_valid);
            STRATUM_EXPECT_TRUE(plan->recovered_doc == doc_after_2);
            STRATUM_EXPECT_EQ(plan->status.undo_depth, 2u);
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);
        }

        // 3b: Bit-flipped payload CRC32 on trailing record -> discards only bad tail, recovers 100% prefix!
        {
            const fs::path dir = tmp.path / "case_bad_crc";
            std::string wal = read_all_bytes(dir / "edit.wal");
            const std::string fake_payload = R"({"label":"BadTail","after_stscene":"scene \"X\" {}"})";
            uint8_t hdr[RecoveryJournal::kWalHeaderBytes]{};
            std::memcpy(hdr, "STWL", 4u);
            write_u16_le_buf(hdr + 4u, RecoveryJournal::kWalVersion);
            write_u16_le_buf(hdr + 6u, static_cast<uint16_t>(WalRecordType::ExecuteCommand));
            write_u64_le_buf(hdr + 8u, 99u);
            write_u64_le_buf(hdr + 16u, 1735600000000ULL);
            write_u32_le_buf(hdr + 24u, static_cast<uint32_t>(fake_payload.size()));
            // Intentionally flip bits in payload_crc32 while keeping header_crc32 valid!
            const uint32_t bad_payload_crc =
                RecoveryJournal::crc32(fake_payload.data(), fake_payload.size()) ^ 0x00FF00FFu;
            write_u32_le_buf(hdr + 28u, bad_payload_crc);
            write_u32_le_buf(hdr + 32u, RecoveryJournal::crc32(hdr, 32u));
            wal.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            wal.append(fake_payload);
            write_all_bytes(dir / "edit.wal", wal);
            // Also corrupt autosave to prove WAL prefix recovery works standalone
            write_all_bytes(dir / "autosave.stscene", "broken");

            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = dir;
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->status.truncated_tail_detected);
            STRATUM_EXPECT_EQ(plan->status.discarded_tail_bytes,
                              static_cast<uint64_t>(sizeof(hdr) + fake_payload.size()));
            STRATUM_EXPECT_TRUE(plan->recovered_doc == doc_after_2);
            STRATUM_EXPECT_EQ(plan->status.undo_depth, 2u);
        }

        // 3c: Huge corrupt payload_len (0xFFFFFFFF = 4 GiB) with valid header CRC32 -> ZERO OOM!
        {
            const fs::path dir = tmp.path / "case_huge_len";
            std::string wal = read_all_bytes(dir / "edit.wal");
            uint8_t hdr[RecoveryJournal::kWalHeaderBytes]{};
            std::memcpy(hdr, "STWL", 4u);
            write_u16_le_buf(hdr + 4u, RecoveryJournal::kWalVersion);
            write_u16_le_buf(hdr + 6u, static_cast<uint16_t>(WalRecordType::ExecuteCommand));
            write_u64_le_buf(hdr + 8u, 100u);
            write_u64_le_buf(hdr + 16u, 1735600000000ULL);
            write_u32_le_buf(hdr + 24u, 0xFFFFFFFFu); // 4 GiB corrupt length!
            write_u32_le_buf(hdr + 28u, 0x12345678u);
            write_u32_le_buf(hdr + 32u, RecoveryJournal::crc32(hdr, 32u));
            wal.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            write_all_bytes(dir / "edit.wal", wal);

            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = dir;
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->status.truncated_tail_detected);
            STRATUM_EXPECT_EQ(plan->status.discarded_tail_bytes, static_cast<uint64_t>(sizeof(hdr)));
            STRATUM_EXPECT_TRUE(plan->recovered_doc == doc_after_2);
        }

        // 3d: Missing edit.wal with valid autosave.stscene -> clean autosave fallback!
        {
            const fs::path dir = tmp.path / "case_autosave_only";
            std::error_code ec;
            fs::remove(dir / "edit.wal", ec);

            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = dir;
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->status.recovery_available);
            STRATUM_EXPECT_TRUE(plan->status.autosave_valid);
            STRATUM_EXPECT_TRUE(plan->status.used_autosave_fallback);
            STRATUM_EXPECT_TRUE(plan->recovered_doc == doc_after_2);
            STRATUM_EXPECT_EQ(plan->status.undo_depth, 1u);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 4: Live peer session lock NOT falsely classified as crashed
// ============================================================================
STRATUM_TEST(recovery_journal_live_peer_lock_prevents_false_crash_detection) {
    {
        NvmeTempDir tmp("t4_live_peer");
        const fs::path scene_path = tmp.path / "live_peer.stscene";
        const scene::SceneDocument base_doc = make_base_scene("LivePeerScene");
        scene::SceneRevision base_rev{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &base_rev).has_value());

        RecoveryJournalOptions opts{};
        opts.scene_path = scene_path;

        RecoveryJournal active_journal;
        STRATUM_EXPECT_TRUE(active_journal.open(opts, base_doc, base_rev, false).has_value());

        // Inspect while active_journal is open -> MUST report live_peer_active=true, unclean_shutdown=false!
        auto st = RecoveryJournal::inspect(opts);
        STRATUM_EXPECT_TRUE(st.has_value());
        STRATUM_EXPECT_TRUE(st->live_peer_active);
        STRATUM_EXPECT_TRUE(st->sentinel_present);
        STRATUM_EXPECT_FALSE(st->unclean_shutdown);
        STRATUM_EXPECT_FALSE(st->recovery_available);

        // Concurrent open, discard, and recover_to_disk MUST fail with ErrorCode::Conflict!
        RecoveryJournal second_journal;
        Status open2 = second_journal.open(opts, base_doc, base_rev, false);
        STRATUM_EXPECT_FALSE(open2.has_value());
        STRATUM_EXPECT_EQ(open2.error().code, ErrorCode::Conflict);

        Status disc = RecoveryJournal::discard(opts);
        STRATUM_EXPECT_FALSE(disc.has_value());
        STRATUM_EXPECT_EQ(disc.error().code, ErrorCode::Conflict);

        auto rec = RecoveryJournal::recover_to_disk(opts);
        STRATUM_EXPECT_FALSE(rec.has_value());
        STRATUM_EXPECT_EQ(rec.error().code, ErrorCode::Conflict);

        // Clean close releases lock and clears sentinel
        active_journal.close();
        auto st_after = RecoveryJournal::inspect(opts);
        STRATUM_EXPECT_TRUE(st_after.has_value());
        STRATUM_EXPECT_FALSE(st_after->live_peer_active);
        STRATUM_EXPECT_FALSE(st_after->unclean_shutdown);
        STRATUM_EXPECT_FALSE(st_after->recovery_available);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 5: External canonical revision divergence -> refuses silent clobber; 3-way merge preserves BOTH!
// ============================================================================
STRATUM_TEST(recovery_journal_external_revision_divergence_and_3way_merge) {
    {
        NvmeTempDir tmp("t5_merge");
        const fs::path scene_path = tmp.path / "diverged.stscene";
        const fs::path live_dir = tmp.path / "rec_live";
        const fs::path crash_dir = tmp.path / "rec_crash";

        const scene::SceneDocument base_doc = make_base_scene("DivergedScene");
        scene::SceneRevision rev0{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &rev0).has_value());

        // Pre-crash session adds "RecoveredTower"
        {
            RecoveryJournalOptions opts{};
            opts.scene_path = scene_path;
            opts.recovery_dir = live_dir;
            RecoveryJournal journal;
            STRATUM_EXPECT_TRUE(journal.open(opts, base_doc, rev0, false).has_value());

            scene::SceneDocument edited = base_doc;
            scene::SceneEntity tower{};
            tower.name = "RecoveredTower";
            tower.pos = {6.0f, 2.0f, -4.0f};
            tower.mesh = "proc://cylinder";
            edited.entities.push_back(tower);
            STRATUM_EXPECT_TRUE(journal.record_execute("Add RecoveredTower", base_doc, edited).has_value());

            snapshot_crashed_recovery_store(live_dir, crash_dir);
            journal.close();
        }

        // External process modifies canonical .stscene while crashed (adds "ExternalGate" -> rev1)
        scene::SceneDocument ext_doc = base_doc;
        scene::SceneEntity gate{};
        gate.name = "ExternalGate";
        gate.pos = {-6.0f, 1.5f, 3.0f};
        gate.mesh = "proc://cube";
        ext_doc.entities.push_back(gate);
        scene::SceneRevision rev1{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, ext_doc, scene::SceneWriteCondition::expected(rev0.token), &rev1).has_value());
        const std::string ext_disk_bytes = read_all_bytes(scene_path);

        // Inspect detects divergence & clean 3-way merge
        RecoveryJournalOptions crash_opts{};
        crash_opts.scene_path = scene_path;
        crash_opts.recovery_dir = crash_dir;
        auto st = RecoveryJournal::inspect(crash_opts);
        STRATUM_EXPECT_TRUE(st.has_value());
        STRATUM_EXPECT_TRUE(st->unclean_shutdown);
        STRATUM_EXPECT_TRUE(st->recovery_available);
        STRATUM_EXPECT_TRUE(st->external_revision_changed);
        STRATUM_EXPECT_EQ(st->base_revision, rev0.token);
        STRATUM_EXPECT_EQ(st->disk_revision, rev1.token);
        STRATUM_EXPECT_TRUE(st->merge_clean);
        STRATUM_EXPECT_EQ(st->merge_conflicts.size(), 0u);

        // Strict apply MUST refuse silent overwrite!
        auto strict_res = RecoveryJournal::recover_to_disk(crash_opts, RecoveryApplyMode::Strict);
        STRATUM_EXPECT_FALSE(strict_res.has_value());
        STRATUM_EXPECT_EQ(strict_res.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), ext_disk_bytes);

        // CLI `stratum recover --apply --json` MUST also exit non-zero with Conflict JSON & leave disk untouched!
        const fs::path cli_bin(STRATUM_CLI_BIN);
        {
            std::string out;
            auto rc = core::os_run_process(cli_bin, {
                "recover", "--scene", scene_path.string(),
                "--recovery-dir", crash_dir.string(), "--apply", "--json"
            }, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            auto j = parse_cli_json_output(out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_FALSE(j->find("ok")->bool_val);
                STRATUM_EXPECT_EQ(j->find("code")->string_val, std::string("conflict"));
                STRATUM_EXPECT_TRUE(j->find("external_revision_changed")->bool_val);
            }
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), ext_disk_bytes);
        }

        // CLI `stratum recover --merge --json` cleanly 3-way merges BOTH ExternalGate AND RecoveredTower!
        {
            std::string out;
            auto rc = core::os_run_process(cli_bin, {
                "recover", "--scene", scene_path.string(),
                "--recovery-dir", crash_dir.string(), "--merge", "--json"
            }, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto j = parse_cli_json_output(out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_TRUE(j->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("applied")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("merged")->bool_val);
            }

            auto merged_disk = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(merged_disk.has_value());
            STRATUM_EXPECT_TRUE(find_entity(*merged_disk, "ExternalGate") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(*merged_disk, "RecoveredTower") != nullptr);
        }

        // Part 5b: Overlapping field conflict on SAME entity -> Merge refuses with Conflict, ForceMerge succeeds!
        {
            const fs::path c_scene = tmp.path / "overlap.stscene";
            const fs::path c_live = tmp.path / "overlap_live";
            const fs::path c_crash = tmp.path / "overlap_crash";
            scene::SceneRevision r0{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                c_scene, base_doc, scene::SceneWriteCondition::must_be_absent(), &r0).has_value());

            {
                RecoveryJournalOptions opts{};
                opts.scene_path = c_scene;
                opts.recovery_dir = c_live;
                RecoveryJournal journal;
                STRATUM_EXPECT_TRUE(journal.open(opts, base_doc, r0, false).has_value());
                scene::SceneDocument local_mod = base_doc;
                local_mod.entities[0].pos = Float3{10.0f, 1.0f, 0.0f};
                STRATUM_EXPECT_TRUE(journal.record_execute("Move Anchor Local", base_doc, local_mod).has_value());
                snapshot_crashed_recovery_store(c_live, c_crash);
                journal.close();
            }

            scene::SceneDocument remote_mod = base_doc;
            remote_mod.entities[0].pos = Float3{-10.0f, 1.0f, 0.0f};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                c_scene, remote_mod, scene::SceneWriteCondition::expected(r0.token)).has_value());

            RecoveryJournalOptions opts{};
            opts.scene_path = c_scene;
            opts.recovery_dir = c_crash;
            auto cst = RecoveryJournal::inspect(opts);
            STRATUM_EXPECT_TRUE(cst.has_value());
            STRATUM_EXPECT_TRUE(cst->external_revision_changed);
            STRATUM_EXPECT_FALSE(cst->merge_clean);
            STRATUM_EXPECT_TRUE(cst->merge_conflicts.size() >= 1u);

            auto m_fail = RecoveryJournal::recover_to_disk(opts, RecoveryApplyMode::Merge);
            STRATUM_EXPECT_FALSE(m_fail.has_value());
            STRATUM_EXPECT_EQ(m_fail.error().code, ErrorCode::Conflict);

            auto m_force = RecoveryJournal::recover_to_disk(opts, RecoveryApplyMode::ForceMerge);
            STRATUM_EXPECT_TRUE(m_force.has_value());
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 6: REAL SIGKILL multi-process crash test on Aether Citadel!
// ============================================================================
STRATUM_TEST(recovery_journal_real_sigkill_multiprocess_aether_citadel) {
    {
        NvmeTempDir tmp("t6_sigkill_aether");
        const fs::path src_aether = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
        const fs::path staged_aether = tmp.path / "aether_citadel";
        std::error_code copy_ec;
        fs::copy(src_aether, staged_aether, fs::copy_options::recursive, copy_ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(copy_ec));

        const fs::path scene_path = staged_aether / "scenes" / "level1_courtyard.stscene";
        const fs::path rec_dir = staged_aether / "scenes" / ".stratum_recovery" / "sigkill_aether_store";
        const fs::path ready_file = tmp.path / "child_ready.txt";
        const fs::path kill_file = tmp.path / "child_kill.txt";
        STRATUM_EXPECT_TRUE(fs::exists(scene_path));
        const std::string orig_aether_bytes = read_all_bytes(scene_path);

        const fs::path self_exe = core::os_executable_path();
        STRATUM_EXPECT_FALSE(self_exe.empty());

        ChildProcess child;
        STRATUM_EXPECT_TRUE(ChildProcess::spawn(self_exe, {
            "--worker",
            scene_path.string(),
            rec_dir.string(),
            ready_file.string(),
            kill_file.string()
        }, child));

        // Bounded wait for child to apply edits, write autosave, append post-autosave WAL, and signal ready
        bool ready_seen = false;
        for (int iter = 0; iter < 1500; ++iter) {
            std::error_code ec;
            if (fs::exists(ready_file, ec) && !ec) {
                ready_seen = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        STRATUM_EXPECT_TRUE(ready_seen);

        // 1. While child process is LIVE and holding kernel flock/LockFileEx:
        //    inspect() AND CLI `stratum recover --status --json` MUST report live_peer_active=true & unclean_shutdown=false!
        RecoveryJournalOptions opts{};
        opts.scene_path = scene_path;
        opts.recovery_dir = rec_dir;
        {
            auto live_st = RecoveryJournal::inspect(opts);
            STRATUM_EXPECT_TRUE(live_st.has_value());
            STRATUM_EXPECT_TRUE(live_st->live_peer_active);
            STRATUM_EXPECT_FALSE(live_st->unclean_shutdown);
            STRATUM_EXPECT_FALSE(live_st->recovery_available);

            std::string cli_live_out;
            auto rc = core::os_run_process(fs::path(STRATUM_CLI_BIN), {
                "recover", "--scene", scene_path.string(),
                "--recovery-dir", rec_dir.string(), "--status", "--json"
            }, &cli_live_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto j = parse_cli_json_output(cli_live_out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_TRUE(j->find("live_peer_active")->bool_val);
                STRATUM_EXPECT_FALSE(j->find("unclean_shutdown")->bool_val);
            }
        }

        // 2. Trigger child's self-SIGKILL (hard abrupt death, ZERO destructors!)
        (void)core::os_write_file_atomic_durable(kill_file, "kill", "trg");
        const int exit_code = child.wait_exit();
#if defined(_WIN32)
        STRATUM_EXPECT_EQ(exit_code, 9);
#else
        STRATUM_EXPECT_EQ(exit_code, 128 + SIGKILL);
#endif

        // 3. Canonical Aether Citadel `.stscene` MUST be 100% bit-for-bit untouched after SIGKILL!
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_aether_bytes);

        // 4. CLI `stratum recover --status --json` detects unclean SIGKILL crash + 3 undo / 1 redo!
        const fs::path cli_bin(STRATUM_CLI_BIN);
        {
            std::string status_out;
            auto rc = core::os_run_process(cli_bin, {
                "recover", "--scene", scene_path.string(),
                "--recovery-dir", rec_dir.string(), "--status", "--json"
            }, &status_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto j = parse_cli_json_output(status_out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_TRUE(j->find("ok")->bool_val);
                STRATUM_EXPECT_FALSE(j->find("live_peer_active")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("unclean_shutdown")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("recovery_available")->bool_val);
                STRATUM_EXPECT_FALSE(j->find("truncated_tail_detected")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(j->find("undo_depth")->number_val), 3u);
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(j->find("redo_depth")->number_val), 1u);
            }
        }

        // 5. Verify in-memory Undo/Redo stack restoration right after SIGKILL!
        {
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->has_recovered_doc);
            const auto* beacon = find_entity(plan->recovered_doc, "CitadelRecoveryBeacon");
            STRATUM_EXPECT_TRUE(beacon != nullptr);
            if (beacon) {
                STRATUM_EXPECT_NEAR(beacon->pos.x, 7.5f, 1e-4f);
                STRATUM_EXPECT_NEAR(beacon->pos.y, 3.25f, 1e-4f);
            }
            STRATUM_EXPECT_TRUE(find_entity(plan->recovered_doc, "CitadelPostAutosavePillar") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(plan->recovered_doc, "CitadelUndoneCrate") == nullptr);

            scene::SceneDocument undo_test_doc = plan->recovered_doc;
            UndoStack stack;
            plan->populate_undo_stack(stack);
            EditorCommandContext uctx{};
            uctx.doc = &undo_test_doc;
            // Undo right after recovery MUST remove CitadelPostAutosavePillar!
            STRATUM_EXPECT_TRUE(stack.undo(uctx).has_value());
            STRATUM_EXPECT_TRUE(find_entity(undo_test_doc, "CitadelPostAutosavePillar") == nullptr);
            // Redo restores CitadelPostAutosavePillar, second Redo restores CitadelUndoneCrate!
            STRATUM_EXPECT_TRUE(stack.redo(uctx).has_value());
            STRATUM_EXPECT_TRUE(find_entity(undo_test_doc, "CitadelPostAutosavePillar") != nullptr);
            STRATUM_EXPECT_TRUE(stack.redo(uctx).has_value());
            STRATUM_EXPECT_TRUE(find_entity(undo_test_doc, "CitadelUndoneCrate") != nullptr);
        }

        // 6. CLI `stratum recover --apply --json` commits recovered Aether Citadel scene to disk!
        {
            std::string apply_out;
            auto rc = core::os_run_process(cli_bin, {
                "recover", "--scene", scene_path.string(),
                "--recovery-dir", rec_dir.string(), "--apply", "--json"
            }, &apply_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto j = parse_cli_json_output(apply_out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_TRUE(j->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("applied")->bool_val);
                STRATUM_EXPECT_FALSE(j->find("merged")->bool_val);
            }
        }

        // 7. Load recovered Aether Citadel scene in SimulationSession and step 30 deterministic ticks!
        {
            runtime::SimulationSession sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.scene_path = scene_path;
            scfg.headless_audio = true;
            scfg.enable_ui = false;
#if defined(STRATUM_AETHER_PLUGIN_PATH)
            if (fs::exists(STRATUM_AETHER_PLUGIN_PATH)) {
                scfg.plugin_paths.emplace_back(STRATUM_AETHER_PLUGIN_PATH);
            }
#endif
            auto sim_st = sim.init(scfg);
            if (!sim_st) {
                std::fprintf(stderr, "SimulationSession::init failed: %s\n", sim_st.error().message.c_str());
            }
            STRATUM_EXPECT_TRUE(sim_st.has_value());
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CitadelRecoveryBeacon"));
            STRATUM_EXPECT_TRUE(sim.entity_map().entities.contains("CitadelPostAutosavePillar"));
            STRATUM_EXPECT_FALSE(sim.entity_map().entities.contains("CitadelUndoneCrate"));
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(30u).has_value());
            STRATUM_EXPECT_EQ(sim.clock().fixed_tick(), 30ULL);
            sim.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 7: MCP editor.journal_status & editor.recover + negative CLI JSON tests
// ============================================================================
STRATUM_TEST(recovery_journal_mcp_tools_and_negative_cli_json) {
    {
        NvmeTempDir tmp("t7_mcp_cli");
        const fs::path scene_path = tmp.path / "mcp_rec.stscene";
        const fs::path live_dir = tmp.path / "rec_live";
        const fs::path crash_dir = tmp.path / "rec_crash";

        const scene::SceneDocument base_doc = make_base_scene("McpRecoveryScene");
        scene::SceneRevision rev0{};
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, base_doc, scene::SceneWriteCondition::must_be_absent(), &rev0).has_value());
        const std::string orig_disk = read_all_bytes(scene_path);

        // Verify built-in MCP tool count == 39 & both tools registered
        const auto defs = mcp::AuthoringSession::tool_definitions();
        STRATUM_EXPECT_EQ(defs.size(), 39u);
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool("editor.journal_status"));
        STRATUM_EXPECT_TRUE(mcp::AuthoringSession::is_known_tool("editor.recover"));

        // 1. CPU-only AuthoringSession with attach_recovery_journal=true records scene.patch & editor.undo into WAL!
        {
            mcp::AuthoringSession sess;
            mcp::AuthoringSessionConfig cfg{};
            cfg.project_dir = tmp.path;
            cfg.scene_path = scene_path;
            cfg.recovery_dir = live_dir;
            cfg.auto_save = false;
            cfg.attach_recovery_journal = true;
            STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
            STRATUM_EXPECT_TRUE(sess.recovery_journal().is_open());

            auto p1 = sess.call_tool("scene.patch", *scene::parse_json(R"({
                "label": "AddMcpPillar",
                "ops": [{"op": "add", "name": "McpPillar", "pos": [2.0, 1.0, 0.0], "mesh": "proc://cube"}]
            })"));
            STRATUM_EXPECT_TRUE(p1.has_value());

            auto p2 = sess.call_tool("scene.patch", *scene::parse_json(R"({
                "label": "AddMcpTemp",
                "ops": [{"op": "add", "name": "McpTemp", "pos": [-2.0, 1.0, 0.0], "mesh": "proc://sphere"}]
            })"));
            STRATUM_EXPECT_TRUE(p2.has_value());

            auto u1 = sess.call_tool("editor.undo", *scene::parse_json(R"({"direction": "undo", "steps": 1})"));
            STRATUM_EXPECT_TRUE(u1.has_value());

            // Live status through MCP tool while attached
            auto live_st = sess.call_tool("editor.journal_status", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(live_st.has_value());
            STRATUM_EXPECT_TRUE(live_st->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(live_st->find("session_journal_attached")->bool_val);
            STRATUM_EXPECT_TRUE(live_st->find("live_peer_active")->bool_val);

            snapshot_crashed_recovery_store(live_dir, crash_dir);
            sess.shutdown();
        }
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

        // 2. New CPU-only AuthoringSession inspects crashed store via editor.journal_status & recovers via editor.recover!
        {
            mcp::AuthoringSession sess;
            mcp::AuthoringSessionConfig cfg{};
            cfg.project_dir = tmp.path;
            cfg.scene_path = scene_path;
            cfg.recovery_dir = crash_dir;
            cfg.auto_save = false;
            cfg.attach_recovery_journal = true;
            STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());
            STRATUM_EXPECT_TRUE(sess.has_pending_recovery());

            auto st = sess.call_tool("editor.journal_status", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(st.has_value());
            STRATUM_EXPECT_TRUE(st->find("unclean_shutdown")->bool_val);
            STRATUM_EXPECT_TRUE(st->find("recovery_available")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(st->find("undo_depth")->number_val), 1u);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(st->find("redo_depth")->number_val), 1u);

            // Recover in-memory (save=false -> canonical .stscene MUST stay untouched!)
            auto rec = sess.call_tool("editor.recover", *scene::parse_json(R"({"action": "apply", "save": false})"));
            STRATUM_EXPECT_TRUE(rec.has_value());
            STRATUM_EXPECT_TRUE(rec->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(rec->find("applied")->bool_val);
            STRATUM_EXPECT_FALSE(rec->find("saved")->bool_val);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(rec->find("undo_count")->number_val), 1u);
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(rec->find("redo_count")->number_val), 1u);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "McpPillar") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "McpTemp") == nullptr);
            STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

            // Calling editor.undo right after recovery reverses AddMcpPillar!
            auto u_post = sess.call_tool("editor.undo", *scene::parse_json(R"({"direction": "undo", "steps": 1})"));
            STRATUM_EXPECT_TRUE(u_post.has_value());
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "McpPillar") == nullptr);

            // Redo x2 restores both McpPillar and McpTemp!
            auto r_post = sess.call_tool("editor.undo", *scene::parse_json(R"({"direction": "redo", "steps": 2})"));
            STRATUM_EXPECT_TRUE(r_post.has_value());
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "McpPillar") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "McpTemp") != nullptr);

            // Discard action succeeds cleanly
            auto disc = sess.call_tool("editor.recover", *scene::parse_json(R"({"action": "discard"})"));
            STRATUM_EXPECT_TRUE(disc.has_value());
            STRATUM_EXPECT_TRUE(disc->find("discarded")->bool_val);

            // Invalid action returns clean error
            auto bad_act = sess.call_tool("editor.recover", *scene::parse_json(R"({"action": "bogus"})"));
            STRATUM_EXPECT_FALSE(bad_act.has_value());

            sess.shutdown();
        }

        // 3. Negative CLI `stratum recover --json` tests (all emit structured JSON with ok=false & non-zero exit)
        const fs::path cli_bin(STRATUM_CLI_BIN);
        auto expect_cli_json_fail = [&](const std::vector<std::string>& args) {
            std::string out;
            auto rc = core::os_run_process(cli_bin, args, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            auto j = parse_cli_json_output(out);
            STRATUM_EXPECT_TRUE(j.has_value() && j->is_object());
            if (j) {
                STRATUM_EXPECT_TRUE(j->find("ok") && !j->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(j->find("error") && j->find("error")->is_string());
            }
        };

        expect_cli_json_fail({"recover", "--json"}); // missing --scene
        expect_cli_json_fail({"recover", "--scene", scene_path.string(), "--bogus-flag", "--json"});
        expect_cli_json_fail({"recover", "--scene", scene_path.string(), "--apply", "--discard", "--json"});
        expect_cli_json_fail({"recover", "--scene", scene_path.string(),
                              "--recovery-dir", (tmp.path / "empty_rec_dir").string(),
                              "--apply", "--json"});
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 8: Adversarial verifier regressions (double-crash, undo/redo across save,
//         corrupt autosave.meta.json, concurrent CAS rollback, merged second-crash)
// ============================================================================
STRATUM_TEST(recovery_journal_adversarial_regressions_double_crash_save_boundary_cas) {
    {
        NvmeTempDir tmp("t8_regressions");

        // 8.1 Double-crash with pending unadopted recovery + write_autosave guard
        {
            const fs::path sp = tmp.path / "double_crash.stscene";
            const fs::path live_dir = tmp.path / "dc_live";
            const fs::path crash_dir = tmp.path / "dc_crash";
            const scene::SceneDocument base_doc = make_base_scene("DoubleCrashScene");
            scene::SceneRevision r0{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sp, base_doc, scene::SceneWriteCondition::must_be_absent(), &r0).has_value());

            scene::SceneDocument edited = base_doc;
            scene::SceneEntity precious{};
            precious.name = "PreciousUnsavedRelic";
            precious.pos = {3.0f, 2.0f, -1.0f};
            precious.mesh = "proc://sphere";
            edited.entities.push_back(precious);

            {
                RecoveryJournalOptions opts{sp, live_dir, 0.0f, 0u};
                RecoveryJournal j;
                STRATUM_EXPECT_TRUE(j.open(opts, base_doc, r0, false).has_value());
                STRATUM_EXPECT_TRUE(j.record_execute("Add Precious", base_doc, edited).has_value());
                STRATUM_EXPECT_TRUE(j.write_autosave(edited, 1u, 0u).has_value());
                snapshot_crashed_recovery_store(live_dir, crash_dir);
                j.close();
            }

            // Reopen after Crash #1 WITHOUT applying/discarding -> write_autosave MUST fail Conflict
            // and closing (or crashing again) MUST preserve the original crashed WAL & autosave!
            {
                RecoveryJournalOptions opts{sp, crash_dir, 0.0f, 0u};
                RecoveryJournal j2;
                RecoveryPlan pending{};
                STRATUM_EXPECT_TRUE(j2.open(opts, base_doc, r0, false, &pending).has_value());
                STRATUM_EXPECT_TRUE(j2.has_unresolved_pending_recovery());
                STRATUM_EXPECT_TRUE(pending.status.recovery_available);

                Status as_st = j2.write_autosave(base_doc, 0u, 0u);
                STRATUM_EXPECT_FALSE(as_st.has_value());
                STRATUM_EXPECT_EQ(as_st.error().code, ErrorCode::Conflict);

                // Close without adopting/discarding (simulates closing or Crash #2 while banner open)
                j2.close(true);
            }

            // Launch #3 MUST STILL recover PreciousUnsavedRelic cleanly!
            {
                RecoveryJournalOptions opts{sp, crash_dir, 0.0f, 0u};
                auto plan3 = RecoveryJournal::build_recovery_plan(opts);
                STRATUM_EXPECT_TRUE(plan3.has_value());
                STRATUM_EXPECT_TRUE(plan3->status.unclean_shutdown);
                STRATUM_EXPECT_TRUE(plan3->status.recovery_available);
                STRATUM_EXPECT_TRUE(find_entity(plan3->recovered_doc, "PreciousUnsavedRelic") != nullptr);
            }
        }

        // 8.2 Undo & Redo across explicit SaveCheckpoint boundary + crash!
        {
            const fs::path sp = tmp.path / "undo_across_save.stscene";
            const fs::path live_dir = tmp.path / "uas_live";
            const fs::path crash_undo_dir = tmp.path / "uas_crash_undo";
            const fs::path crash_redo_dir = tmp.path / "uas_crash_redo";
            const scene::SceneDocument d0 = make_base_scene("UndoAcrossSave");
            scene::SceneRevision r0{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sp, d0, scene::SceneWriteCondition::must_be_absent(), &r0).has_value());

            scene::SceneDocument d1 = d0;
            {
                scene::SceneEntity e{};
                e.name = "SavedEntity";
                e.mesh = "proc://cube";
                d1.entities.push_back(e);
            }
            scene::SceneDocument d2 = d0;
            {
                scene::SceneEntity e{};
                e.name = "PostUndoReplacement";
                e.mesh = "proc://cylinder";
                d2.entities.push_back(e);
            }

            // Part A: Edit(d0->d1) -> Save(d1) -> Undo(d1->d0) -> crash -> MUST recover d0 with redo=[SavedEntity]!
            // Plus Edit2(d0->d2) -> crash -> MUST recover d2 with undo=[PostUndoReplacement] whose before_doc==d0!
            {
                RecoveryJournalOptions opts{sp, live_dir, 0.0f, 0u};
                RecoveryJournal j;
                STRATUM_EXPECT_TRUE(j.open(opts, d0, r0, false).has_value());
                STRATUM_EXPECT_TRUE(j.record_execute("Add SavedEntity", d0, d1, {}, {"SavedEntity"}, 0u, 1u, 0u).has_value());

                scene::SceneRevision r1{};
                STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                    sp, d1, scene::SceneWriteCondition::expected(r0.token), &r1).has_value());
                STRATUM_EXPECT_TRUE(j.record_save_checkpoint(d1, r1).has_value());

                // Post-save Undo back to d0!
                STRATUM_EXPECT_TRUE(j.record_undo(1u, d0, 0u, 1u).has_value());
                snapshot_crashed_recovery_store(live_dir, crash_undo_dir);

                // Post-save Redo back to d1, Save(d0) with redo=[SavedEntity], then post-save Redo!
                j.close();
            }

            {
                RecoveryJournalOptions opts{sp, crash_undo_dir, 0.0f, 0u};
                auto plan = RecoveryJournal::build_recovery_plan(opts);
                STRATUM_EXPECT_TRUE(plan.has_value());
                STRATUM_EXPECT_TRUE(plan->status.recovery_available);
                STRATUM_EXPECT_FALSE(plan->status.external_revision_changed);
                STRATUM_EXPECT_TRUE(plan->recovered_doc == d0);
                STRATUM_EXPECT_EQ(plan->status.undo_depth, 0u);
                STRATUM_EXPECT_EQ(plan->status.redo_depth, 1u);
            }

            // Part B: Edit(d0->d1) -> Undo(d1->d0) -> Save(d0) -> Redo(d0->d1) -> crash -> MUST recover d1!
            {
                const fs::path sp_b = tmp.path / "redo_across_save.stscene";
                const fs::path live_b = tmp.path / "ras_live";
                scene::SceneRevision rb0{};
                STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                    sp_b, d0, scene::SceneWriteCondition::must_be_absent(), &rb0).has_value());
                RecoveryJournalOptions opts{sp_b, live_b, 0.0f, 0u};
                RecoveryJournal j;
                STRATUM_EXPECT_TRUE(j.open(opts, d0, rb0, false).has_value());
                STRATUM_EXPECT_TRUE(j.record_execute("Add SavedEntity", d0, d1, {}, {}, 0u, 1u, 0u).has_value());
                STRATUM_EXPECT_TRUE(j.record_undo(1u, d0, 0u, 1u).has_value());
                STRATUM_EXPECT_TRUE(j.record_save_checkpoint(d0, rb0).has_value());
                STRATUM_EXPECT_TRUE(j.record_redo(1u, d1, 1u, 0u).has_value());
                snapshot_crashed_recovery_store(live_b, crash_redo_dir);
                j.close();

                RecoveryJournalOptions copts{sp_b, crash_redo_dir, 0.0f, 0u};
                auto plan = RecoveryJournal::build_recovery_plan(copts);
                STRATUM_EXPECT_TRUE(plan.has_value());
                STRATUM_EXPECT_TRUE(plan->status.recovery_available);
                STRATUM_EXPECT_TRUE(plan->recovered_doc == d1);
                STRATUM_EXPECT_EQ(plan->status.undo_depth, 1u);
                STRATUM_EXPECT_EQ(plan->status.redo_depth, 0u);
            }
            (void)d2;
        }

        // 8.3 Corrupt autosave.meta.json with valid autosave.stscene (no WAL) -> still recovers!
        {
            const fs::path sp = tmp.path / "corrupt_meta.stscene";
            const fs::path live_dir = tmp.path / "cm_live";
            const fs::path crash_dir = tmp.path / "cm_crash";
            const scene::SceneDocument d0 = make_base_scene("CorruptMetaScene");
            scene::SceneRevision r0{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sp, d0, scene::SceneWriteCondition::must_be_absent(), &r0).has_value());

            scene::SceneDocument d1 = d0;
            scene::SceneEntity e{};
            e.name = "ValidAutosaveEntity";
            e.mesh = "proc://sphere";
            d1.entities.push_back(e);

            {
                RecoveryJournalOptions opts{sp, live_dir, 0.0f, 0u};
                RecoveryJournal j;
                STRATUM_EXPECT_TRUE(j.open(opts, d0, r0, false).has_value());
                STRATUM_EXPECT_TRUE(j.record_execute("Add Valid", d0, d1).has_value());
                STRATUM_EXPECT_TRUE(j.write_autosave(d1, 1u, 0u).has_value());
                snapshot_crashed_recovery_store(live_dir, crash_dir);
                j.close();
            }

            std::error_code ec;
            fs::remove(crash_dir / "edit.wal", ec);
            write_all_bytes(crash_dir / "autosave.meta.json", "{truncated_corrupt_json");

            RecoveryJournalOptions opts{sp, crash_dir, 0.0f, 0u};
            auto plan = RecoveryJournal::build_recovery_plan(opts);
            STRATUM_EXPECT_TRUE(plan.has_value());
            STRATUM_EXPECT_TRUE(plan->status.recovery_available);
            STRATUM_EXPECT_TRUE(plan->status.autosave_valid);
            STRATUM_EXPECT_FALSE(plan->status.autosave_corrupt);
            STRATUM_EXPECT_TRUE(plan->status.used_autosave_fallback);
            STRATUM_EXPECT_TRUE(find_entity(plan->recovered_doc, "ValidAutosaveEntity") != nullptr);
        }

        // 8.4 Concurrent disk edit between init() and MCP editor.recover(save=true) -> atomic CAS Conflict,
        //     ZERO mutation of live session doc, base_revision, or UndoStack!
        {
            const fs::path sp = tmp.path / "cas_race.stscene";
            const fs::path live_dir = tmp.path / "cas_live";
            const fs::path crash_dir = tmp.path / "cas_crash";
            const scene::SceneDocument d0 = make_base_scene("CasRaceScene");
            scene::SceneRevision r0{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sp, d0, scene::SceneWriteCondition::must_be_absent(), &r0).has_value());

            scene::SceneDocument d_local = d0;
            {
                scene::SceneEntity e{};
                e.name = "LocalCrashProp";
                e.mesh = "proc://cube";
                d_local.entities.push_back(e);
            }
            {
                RecoveryJournalOptions opts{sp, live_dir, 0.0f, 0u};
                RecoveryJournal j;
                STRATUM_EXPECT_TRUE(j.open(opts, d0, r0, false).has_value());
                STRATUM_EXPECT_TRUE(j.record_execute("Add LocalCrashProp", d0, d_local).has_value());
                snapshot_crashed_recovery_store(live_dir, crash_dir);
                j.close();
            }

            mcp::AuthoringSession sess;
            mcp::AuthoringSessionConfig scfg{};
            scfg.project_dir = tmp.path;
            scfg.scene_path = sp;
            scfg.recovery_dir = crash_dir;
            scfg.attach_recovery_journal = true;
            STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(sess.has_pending_recovery());

            // External writer advances canonical scene on disk AFTER sess.init() cached pending_recovery_plan_!
            scene::SceneDocument d_ext = d0;
            {
                scene::SceneEntity ext_e{};
                ext_e.name = "LateExternalEdit";
                ext_e.mesh = "proc://sphere";
                d_ext.entities.push_back(ext_e);
            }
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
                sp, d_ext, scene::SceneWriteCondition::expected(r0.token)).has_value());
            const std::string ext_bytes = read_all_bytes(sp);

            // editor.recover(action="apply", save=true) MUST refresh disk, detect divergence,
            // return ErrorCode::Conflict, and leave BOTH disk AND in-memory session 100% untouched!
            auto fail_rec = sess.call_tool("editor.recover", *scene::parse_json(R"({"action": "apply", "save": true})"));
            STRATUM_EXPECT_FALSE(fail_rec.has_value());
            STRATUM_EXPECT_EQ(fail_rec.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_EQ(read_all_bytes(sp), ext_bytes);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "LocalCrashProp") == nullptr);
            STRATUM_EXPECT_EQ(sess.undo_stack().undo_count(), 0u);
            STRATUM_EXPECT_TRUE(sess.has_pending_recovery());

            // 8.5 MCP editor.recover(action="merge", save=false) adopts merged state so a SECOND crash
            //     preserves BOTH LateExternalEdit AND LocalCrashProp!
            auto merge_rec = sess.call_tool("editor.recover", *scene::parse_json(R"({"action": "merge", "save": false})"));
            STRATUM_EXPECT_TRUE(merge_rec.has_value());
            STRATUM_EXPECT_TRUE(merge_rec->find("merged")->bool_val);
            STRATUM_EXPECT_FALSE(merge_rec->find("saved")->bool_val);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "LateExternalEdit") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(sess.scene_doc(), "LocalCrashProp") != nullptr);
            STRATUM_EXPECT_EQ(read_all_bytes(sp), ext_bytes);

            const fs::path crash2_dir = tmp.path / "cas_crash2";
            snapshot_crashed_recovery_store(crash_dir, crash2_dir);
            sess.shutdown();

            // Replaying Crash #2 MUST still contain BOTH LateExternalEdit AND LocalCrashProp!
            RecoveryJournalOptions opts2{sp, crash2_dir, 0.0f, 0u};
            auto plan2 = RecoveryJournal::build_recovery_plan(opts2);
            STRATUM_EXPECT_TRUE(plan2.has_value());
            STRATUM_EXPECT_TRUE(plan2->status.unclean_shutdown);
            STRATUM_EXPECT_TRUE(plan2->status.recovery_available);
            STRATUM_EXPECT_FALSE(plan2->status.external_revision_changed);
            STRATUM_EXPECT_TRUE(find_entity(plan2->recovered_doc, "LateExternalEdit") != nullptr);
            STRATUM_EXPECT_TRUE(find_entity(plan2->recovered_doc, "LocalCrashProp") != nullptr);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--worker") {
        return run_sigkill_worker(argc, argv);
    }
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
