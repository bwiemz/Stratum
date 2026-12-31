#pragma once

#include "stratum/core/error.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::editor {

enum class WalRecordType : uint16_t {
    BaseSnapshot       = 1,
    ExecuteCommand     = 2,
    Undo               = 3,
    Redo               = 4,
    SaveCheckpoint     = 5,
    AutosaveCheckpoint = 6
};

struct RecoveryJournalOptions {
    std::filesystem::path scene_path;
    // Optional explicit recovery store directory. When empty, defaults to
    // `<scene_dir>/.stratum_recovery/<16-hex-hash>/` (NEVER under `/tmp`).
    std::filesystem::path recovery_dir;
    float autosave_interval_sec = 30.0f;
    uint32_t autosave_edit_threshold = 5u;
};

struct RecoveredUndoEntry {
    std::string label;
    scene::SceneDocument before_doc{};
    scene::SceneDocument after_doc{};
    std::vector<std::string> before_selection;
    std::vector<std::string> after_selection;
    uint64_t merge_token = 0u;
};

struct RecoveryStatus {
    std::filesystem::path scene_path;
    std::filesystem::path recovery_dir;

    bool sentinel_present = false;
    bool live_peer_active = false;
    bool unclean_shutdown = false;
    bool recovery_available = false;

    std::string session_id;
    uint64_t session_pid = 0u;
    std::string session_host;
    int64_t session_start_epoch_ms = 0;

    std::string base_revision;
    bool base_absent = false;
    std::string disk_revision;
    std::string recovered_revision;
    bool external_revision_changed = false;
    bool merge_clean = false;
    std::vector<scene::SceneMergeConflict> merge_conflicts;

    bool wal_present = false;
    uint64_t wal_valid_records = 0u;
    uint64_t wal_last_seq = 0u;
    uint64_t wal_file_bytes = 0u;
    bool truncated_tail_detected = false;
    uint64_t discarded_tail_bytes = 0u;
    std::string truncation_reason;

    bool autosave_present = false;
    bool autosave_valid = false;
    bool autosave_corrupt = false;
    bool used_autosave_fallback = false;
    uint64_t autosave_wal_seq = 0u;
    int64_t autosave_timestamp_ms = 0;

    uint32_t undo_depth = 0u;
    uint32_t redo_depth = 0u;
    std::vector<std::string> undo_labels;
    std::vector<std::string> redo_labels;
};

struct RecoveryPlan {
    RecoveryStatus status{};
    bool has_base_doc = false;
    scene::SceneDocument base_doc{};
    bool has_disk_doc = false;
    scene::SceneDocument disk_doc{};
    bool has_recovered_doc = false;
    scene::SceneDocument recovered_doc{};
    bool has_merged_doc = false;
    scene::SceneDocument merged_doc{};
    std::vector<RecoveredUndoEntry> undo_entries;
    std::vector<RecoveredUndoEntry> redo_entries;
    std::vector<std::string> recovered_selection;

    // Populates an UndoStack with exact pre-crash undo/redo SceneSnapshotCommand entries
    // without re-executing them (assuming the caller already loaded `recovered_doc`).
    void populate_undo_stack(UndoStack& stack) const;
};

enum class RecoveryApplyMode : uint8_t {
    Strict = 0,     // Fail with ErrorCode::Conflict if canonical disk revision diverged
    Merge = 1,      // 3-way merge with external disk changes; fail if overlapping conflicts exist
    ForceLocal = 2, // Apply recovered pre-crash doc even if disk diverged
    ForceMerge = 3  // Apply local-biased 3-way merge candidate even if conflicts exist
};

struct RecoveryApplyResult {
    RecoveryStatus status{};
    scene::SceneDocument applied_doc{};
    scene::SceneRevision new_revision{};
    bool merged = false;
    bool wrote_disk = false;
    uint32_t restored_undo_depth = 0u;
    uint32_t restored_redo_depth = 0u;
};

// Pure-CPU Write-Ahead Editing Journal (WAL), Crash Sentinel, Kernel Session Lock,
// Periodic Atomic Autosave Snapshot, and Revision-Aware 3-Way Crash Recovery Engine.
class RecoveryJournal {
public:
    static constexpr uint16_t kWalVersion = 1u;
    static constexpr size_t kWalHeaderBytes = 36u;
    static constexpr uint32_t kMaxWalPayloadBytes = 16u * 1024u * 1024u;
    static constexpr uint32_t kMaxWalRecords = 65536u;

    RecoveryJournal() noexcept;
    ~RecoveryJournal() noexcept;

    RecoveryJournal(const RecoveryJournal&) = delete;
    RecoveryJournal& operator=(const RecoveryJournal&) = delete;

    // Deterministic per-scene recovery directory under `<scene_dir>/.stratum_recovery/<16-hex-hash>/`.
    [[nodiscard]] static std::filesystem::path default_recovery_dir(const std::filesystem::path& scene_path);
    [[nodiscard]] static std::filesystem::path resolve_recovery_dir(const RecoveryJournalOptions& opts);

    // Non-destructive inspection & recovery planning (respects live peer kernel lock).
    [[nodiscard]] static Result<RecoveryStatus> inspect(const RecoveryJournalOptions& opts);
    [[nodiscard]] static Result<RecoveryPlan> build_recovery_plan(const RecoveryJournalOptions& opts);
    // Re-reads canonical `.stscene` on disk and refreshes disk_doc, disk_revision,
    // external_revision_changed, and 3-way merge plan against live disk state.
    static void refresh_plan_against_disk(RecoveryPlan& plan);

    // Applies pending recovery directly to canonical `scene_path` using SceneFileLock + CAS
    // and removes the recovery store upon successful durable write.
    [[nodiscard]] static Result<RecoveryApplyResult> recover_to_disk(
        const RecoveryJournalOptions& opts,
        RecoveryApplyMode mode = RecoveryApplyMode::Strict,
        const scene::SceneLockOptions& lock_opts = {});

    // Discards stale crash sentinel, WAL, autosave snapshot, and base snapshot.
    // Fails with ErrorCode::Conflict if a live peer process holds the recovery session lock.
    [[nodiscard]] static Status discard(const RecoveryJournalOptions& opts);

    // Formats RecoveryStatus into deterministic structured JSON (used by CLI & MCP).
    [[nodiscard]] static scene::JsonValue status_to_json(const RecoveryStatus& status);

    // Computes IEEE 802.3 CRC32 (exposed for unit & adversarial corruption tests).
    [[nodiscard]] static uint32_t crc32(const void* data, size_t size) noexcept;

    // Opens a live recovery session under a non-blocking OS kernel lock (`flock` / `LockFileEx`).
    // Returns ErrorCode::Conflict if another live process/instance holds the session lock.
    // If an unclean prior crash left recoverable state on disk, populates `*out_pending_plan`
    // (when non-null) and keeps the crash artifacts intact until `adopt_recovered_state(...)`
    // or `discard_pending_and_start_fresh(...)` is called.
    [[nodiscard]] Status open(const RecoveryJournalOptions& opts,
                              const scene::SceneDocument& base_doc,
                              const scene::SceneRevision& base_revision,
                              bool base_absent = false,
                              RecoveryPlan* out_pending_plan = nullptr);

    // Adopts a recovered state into the active session so subsequent edits & crashes remain protected
    // without touching the canonical `.stscene` on disk.
    [[nodiscard]] Status adopt_recovered_state(const scene::SceneDocument& current_doc,
                                               const scene::SceneDocument& new_base_doc,
                                               const scene::SceneRevision& new_base_revision,
                                               bool base_absent,
                                               const std::vector<RecoveredUndoEntry>& undo_entries,
                                               const std::vector<RecoveredUndoEntry>& redo_entries,
                                               const std::vector<std::string>& selection);

    // Clears any pending crash artifacts and initializes a fresh session sentinel + base snapshot + WAL.
    [[nodiscard]] Status discard_pending_and_start_fresh(const scene::SceneDocument& base_doc,
                                                         const scene::SceneRevision& base_revision,
                                                         bool base_absent = false);

    // Appends CRC32-framed WAL records with immediate durable flush (`fsync` / `FlushFileBuffers`).
    [[nodiscard]] Status record_execute(std::string_view label,
                                        const scene::SceneDocument& before_doc,
                                        const scene::SceneDocument& after_doc,
                                        const std::vector<std::string>& before_selection = {},
                                        const std::vector<std::string>& after_selection = {},
                                        uint64_t merge_token = 0u,
                                        size_t current_undo_depth = 0u,
                                        size_t current_redo_depth = 0u);
    [[nodiscard]] Status record_undo(uint32_t steps,
                                     const scene::SceneDocument& current_doc,
                                     size_t current_undo_depth,
                                     size_t current_redo_depth);
    [[nodiscard]] Status record_redo(uint32_t steps,
                                     const scene::SceneDocument& current_doc,
                                     size_t current_undo_depth,
                                     size_t current_redo_depth);

    // Periodic & on-demand atomic autosave snapshot (`autosave.stscene` + `autosave.meta.json`).
    // NEVER mutates canonical `.stscene`.
    [[nodiscard]] Status write_autosave(const scene::SceneDocument& current_doc,
                                        size_t undo_depth,
                                        size_t redo_depth);
    [[nodiscard]] Status tick_autosave(float dt_sec,
                                       const scene::SceneDocument& current_doc,
                                       size_t undo_depth,
                                       size_t redo_depth,
                                       bool has_unsaved_edits);

    // Called after an explicit canonical `.stscene` save succeeds: updates base snapshot & sentinel,
    // writes a SaveCheckpoint, compacts/truncates stale WAL, and removes superseded autosave files.
    [[nodiscard]] Status record_save_checkpoint(const scene::SceneDocument& saved_doc,
                                                const scene::SceneRevision& new_base_revision);

    // Clean session shutdown: removes `session.sentinel` and stale WAL/autosave (unless
    // `preserve_pending_recovery` is true while an unresolved prior crash is still pending),
    // then releases the kernel session lock.
    void close(bool preserve_pending_recovery = false) noexcept;

    [[nodiscard]] bool is_open() const noexcept { return open_; }
    [[nodiscard]] bool has_unresolved_pending_recovery() const noexcept { return pending_recovery_unadopted_; }
    [[nodiscard]] const RecoveryJournalOptions& options() const noexcept { return options_; }
    [[nodiscard]] const std::filesystem::path& scene_path() const noexcept { return options_.scene_path; }
    [[nodiscard]] const std::filesystem::path& recovery_dir() const noexcept { return recovery_dir_; }
    [[nodiscard]] const std::string& session_id() const noexcept { return session_id_; }
    [[nodiscard]] const scene::SceneRevision& base_revision() const noexcept { return base_revision_; }
    [[nodiscard]] uint64_t last_seq() const noexcept { return next_seq_ > 1u ? (next_seq_ - 1u) : 0u; }
    [[nodiscard]] uint64_t autosave_count() const noexcept { return autosave_count_; }
    [[nodiscard]] uint32_t edits_since_autosave() const noexcept { return edits_since_autosave_; }

    [[nodiscard]] std::filesystem::path wal_path() const { return recovery_dir_ / "edit.wal"; }
    [[nodiscard]] std::filesystem::path sentinel_path() const { return recovery_dir_ / "session.sentinel"; }
    [[nodiscard]] std::filesystem::path lock_path() const { return recovery_dir_ / "session.lock"; }
    [[nodiscard]] std::filesystem::path autosave_scene_path() const { return recovery_dir_ / "autosave.stscene"; }
    [[nodiscard]] std::filesystem::path autosave_meta_path() const { return recovery_dir_ / "autosave.meta.json"; }
    [[nodiscard]] std::filesystem::path base_scene_path() const { return recovery_dir_ / "base.stscene"; }

private:
    [[nodiscard]] Status start_fresh_locked(const scene::SceneDocument& base_doc,
                                            const scene::SceneRevision& base_revision,
                                            bool base_absent);
    [[nodiscard]] Status write_sentinel_atomic();
    [[nodiscard]] Status append_wal_frame(WalRecordType type, const scene::JsonValue& payload);
    [[nodiscard]] Status open_wal_for_append(bool truncate);
    void close_wal_handle() noexcept;
    void release_session_lock() noexcept;

    RecoveryJournalOptions options_{};
    std::filesystem::path recovery_dir_;
    std::string canonical_lock_key_;
    std::string session_id_;
    int64_t start_epoch_ms_ = 0;

    scene::SceneDocument base_doc_{};
    scene::SceneRevision base_revision_{};
    bool base_absent_ = false;
    scene::SceneRevision last_wal_doc_rev_{};
    std::vector<RecoveredUndoEntry> undo_history_;
    std::vector<RecoveredUndoEntry> redo_history_;

    uint64_t next_seq_ = 1u;
    uint32_t edits_since_autosave_ = 0u;
    uint64_t autosave_count_ = 0u;
    double elapsed_since_autosave_sec_ = 0.0;

#if defined(_WIN32)
    void* lock_handle_ = nullptr;
    void* wal_handle_ = nullptr;
#else
    int lock_fd_ = -1;
    int wal_fd_ = -1;
#endif

    bool inproc_locked_ = false;
    bool pending_recovery_unadopted_ = false;
    bool open_ = false;
};

} // namespace stratum::editor
