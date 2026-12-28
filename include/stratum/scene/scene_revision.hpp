#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::scene {

struct SceneRevision {
    uint64_t hash = 0;
    std::string token; // Canonical "rev:<16-lowercase-hex>"

    [[nodiscard]] bool empty() const noexcept { return token.empty(); }
    [[nodiscard]] bool valid() const noexcept { return !token.empty(); }

    bool operator==(const SceneRevision& other) const noexcept = default;
};

struct SceneLockOptions {
    uint32_t timeout_ms = 5000u;
    uint32_t stale_age_ms = 30000u;
    uint32_t retry_sleep_ms = 2u;
};

struct SaveConflictInfo {
    std::string expected_revision;
    std::string actual_revision;
};

struct SceneMergeConflict {
    std::string entity_name;
    std::string field;
    std::string base_value;
    std::string local_value;
    std::string remote_value;

    bool operator==(const SceneMergeConflict& other) const = default;
};

struct SceneMergeResult {
    SceneDocument merged_doc{};
    std::vector<SceneMergeConflict> conflicts;

    [[nodiscard]] bool has_conflicts() const noexcept { return !conflicts.empty(); }
};

// RAII OS-kernel advisory sidecar lock (`<scene_path>.lock`) using POSIX `flock` + inode
// verification (Win32 `LockFileEx` + file-ID verification), PID/host/timestamp/token ownership
// verification, race-free stale lock recovery, and per-path in-process timed mutex serialization.
class SceneFileLock {
public:
    SceneFileLock() = default;
    ~SceneFileLock() noexcept;

    SceneFileLock(const SceneFileLock&) = delete;
    SceneFileLock& operator=(const SceneFileLock&) = delete;

    SceneFileLock(SceneFileLock&& other) noexcept;
    SceneFileLock& operator=(SceneFileLock&& other) noexcept;

    void unlock() noexcept;

    [[nodiscard]] bool is_locked() const noexcept { return file_locked_; }
    [[nodiscard]] const std::filesystem::path& lock_path() const noexcept { return lock_path_; }
    [[nodiscard]] const std::string& owner_token() const noexcept { return owner_token_; }
    [[nodiscard]] bool matches_path(const std::filesystem::path& scene_path) const;

    [[nodiscard]] static std::filesystem::path lock_path_for(const std::filesystem::path& scene_path);
    [[nodiscard]] static Result<SceneFileLock> acquire(const std::filesystem::path& scene_path,
                                                       const SceneLockOptions& opts = {});

private:
    // Note: inproc_mutex_ MUST precede inproc_lock_ so inproc_lock_ unlocks before mutex release.
    std::shared_ptr<std::timed_mutex> inproc_mutex_;
    std::unique_lock<std::timed_mutex> inproc_lock_;
    std::filesystem::path lock_path_;
    std::string canonical_scene_key_;
    std::string owner_token_;
    int native_fd_ = -1;
    void* native_handle_ = nullptr;
    uint64_t lock_dev_ = 0u;
    uint64_t lock_ino_ = 0u;
    bool file_locked_ = false;
};

// Computes the canonical deterministic content revision ("rev:<16-hex>") from canonicalized `.stscene`.
[[nodiscard]] SceneRevision compute_scene_revision(const SceneDocument& doc);
[[nodiscard]] SceneRevision compute_scene_revision_from_canonical_text(std::string_view canonical_text);

// Parses and normalizes a "rev:<16-hex>" revision token.
[[nodiscard]] Result<SceneRevision> parse_scene_revision(std::string_view token);

// Reads, parses, migrates, and computes the canonical SceneRevision of a `.stscene` file on disk.
[[nodiscard]] Result<SceneRevision> read_scene_revision(const std::filesystem::path& path);

// Sweeps orphaned dead-PID temporary files (`.tmp.<pid>.*`, `.restore.<pid>.*`,
// `.lock.stale.<pid>.*`) belonging to `scene_path`. Safe to call while holding SceneFileLock.
void cleanup_orphaned_scene_temps(const std::filesystem::path& scene_path) noexcept;

// Performs a CAS-checked durable atomic save using a caller-held SceneFileLock covering a wider
// read-modify-write critical section (eliminating TOCTOU between read/check/merge and save).
[[nodiscard]] Status save_stscene_atomic_locked(const SceneFileLock& held_lock,
                                                const std::filesystem::path& path,
                                                const SceneDocument& doc,
                                                std::string_view expected_disk_rev = {},
                                                SceneRevision* out_new_rev = nullptr,
                                                SaveConflictInfo* out_conflict = nullptr,
                                                std::string* out_written_text = nullptr);

// Acquires advisory lock -> optionally verifies on-disk revision matches `expected_disk_rev` ->
// writes collision-proof durable fsync'd temp file -> atomically replaces `path` (with parent dir fsync).
// On revision mismatch, returns ErrorCode::Conflict without modifying disk.
[[nodiscard]] Status save_stscene_atomic(const std::filesystem::path& path,
                                         const SceneDocument& doc,
                                         std::string_view expected_disk_rev = {},
                                         SceneRevision* out_new_rev = nullptr,
                                         SaveConflictInfo* out_conflict = nullptr,
                                         const SceneLockOptions& lock_opts = {});

// Deterministic 3-way merge across settings, cameras, lights, entities, and prefab instances.
// Disjoint edits auto-merge cleanly; overlapping edits emit structured SceneMergeConflict entries
// while preserving local values in `merged_doc` as a conflict-resolution candidate.
[[nodiscard]] SceneMergeResult merge_scene_documents(const SceneDocument& base_doc,
                                                     const SceneDocument& local_doc,
                                                     const SceneDocument& remote_doc);

} // namespace stratum::scene
