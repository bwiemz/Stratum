#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/scene/scene_transaction.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::runtime {
class EngineRuntime;
}

namespace stratum::editor {

enum class ConflictResolution : uint8_t {
    KeepLocal = 0,
    AcceptDisk = 1,
    ApplyMerged = 2
};

enum class SyncDiskBaseState : uint8_t {
    Unbound = 0,       // No bound scene path on disk
    Absent = 1,        // Bound to a scene path that did not exist when opened -> MustBeAbsent
    KnownRevision = 2  // Bound to an existing scene file with canonical base_revision_ -> ExpectedRevision
};

struct SyncConflictState {
    bool active = false;
    std::string base_revision;
    std::string local_revision;
    std::string disk_revision;
    scene::SceneDocument disk_doc{};
    scene::SceneDocument merged_doc{};
    std::vector<scene::SceneMergeConflict> conflicts;

    void clear() noexcept {
        active = false;
        base_revision.clear();
        local_revision.clear();
        disk_revision.clear();
        disk_doc = {};
        merged_doc = {};
        conflicts.clear();
    }
};

class LiveSceneSync {
public:
    void reset() noexcept;
    void set_asset_database(const assets::AssetDatabase* db) noexcept { asset_db_ = db; }
    [[nodiscard]] const assets::AssetDatabase* asset_database() const noexcept { return asset_db_; }
    void set_lock_options(const scene::SceneLockOptions& opts) noexcept { lock_options_ = opts; }
    [[nodiscard]] const scene::SceneLockOptions& lock_options() const noexcept { return lock_options_; }

    [[nodiscard]] Status bind_file(const std::filesystem::path& path);
    // Binds to an initially nonexistent `path` using `initial_doc` as the 3-way merge base while
    // enforcing SceneWritePrecondition::MustBeAbsent on first non-force save.
    [[nodiscard]] Status bind_new_file(const std::filesystem::path& path,
                                       const scene::SceneDocument& initial_doc);
    // Binds to `path` using the exact already-loaded `loaded_doc` as base_doc_/base_revision_,
    // preventing TOCTOU if an external process modified `path` between load and bind.
    [[nodiscard]] Status bind_loaded_document(const std::filesystem::path& path,
                                              const scene::SceneDocument& loaded_doc);
    void sync_base_snapshot(const scene::SceneDocument& doc);

    // Unconditional locked atomic save (updates base snapshot & clears dirty/conflict).
    [[nodiscard]] Status save_atomic(const std::filesystem::path& path,
                                     const scene::SceneDocument& doc);

    // Compare-and-swap atomic save against `base_revision_` unless `force == true`.
    // Returns ErrorCode::Conflict without modifying disk when disk has diverged.
    [[nodiscard]] Status save_cas(const std::filesystem::path& path,
                                  const scene::SceneDocument& doc,
                                  bool force = false);

    // Updates tracked base snapshot to `disk_doc` after conflict resolution and clears conflict state.
    void accept_disk_as_base(const scene::SceneDocument& disk_doc,
                             const std::filesystem::path& path,
                             bool mark_clean);

    // Crash-safe autosave recovery helpers (`<scene_path>.autosave`).
    [[nodiscard]] static std::filesystem::path autosave_path_for(const std::filesystem::path& scene_path);
    [[nodiscard]] static Status write_autosave(const std::filesystem::path& scene_path,
                                               const scene::SceneDocument& doc);
    static void remove_autosave(const std::filesystem::path& scene_path) noexcept;
    [[nodiscard]] static Result<std::optional<scene::SceneDocument>> detect_pending_autosave(
        const std::filesystem::path& scene_path);

    [[nodiscard]] Status apply_editor_mutation(scene::SceneDocument& doc,
                                               ecs::World& world,
                                               assets::AssetRegistry& assets,
                                               scene::EntityMap& entity_map,
                                               const std::filesystem::path& scene_path,
                                               const std::filesystem::path& base_dir = {},
                                               bool save_to_disk = true);

    [[nodiscard]] Result<bool> poll_disk_changes(scene::SceneDocument& doc,
                                                 ecs::World& world,
                                                 assets::AssetRegistry& assets,
                                                 scene::EntityMap& entity_map,
                                                 const std::filesystem::path& base_dir = {});

    [[nodiscard]] Result<bool> poll_disk_changes(runtime::EngineRuntime& runtime,
                                                 const scene::ReconcileOptions& opts = {});

    [[nodiscard]] static Status add_entity(scene::SceneDocument& doc,
                                           ecs::World& world,
                                           assets::AssetRegistry& assets,
                                           scene::EntityMap& entity_map,
                                           const scene::SceneEntity& entity_desc,
                                           const std::filesystem::path& base_dir = {});

    [[nodiscard]] static Status remove_entity(scene::SceneDocument& doc,
                                              ecs::World& world,
                                              scene::EntityMap& entity_map,
                                              std::string_view name);

    [[nodiscard]] static Status reparent_entity(scene::SceneDocument& doc,
                                                ecs::World& world,
                                                scene::EntityMap& entity_map,
                                                std::string_view child_name,
                                                std::string_view new_parent_name);

    static void sync_ecs_transform_to_doc(const ecs::World& world,
                                          ecs::Entity entity,
                                          scene::SceneEntity& out_doc_entity) noexcept;

    [[nodiscard]] static Status sync_doc_entity_to_ecs(const scene::SceneEntity& doc_entity,
                                                       ecs::World& world,
                                                       assets::AssetRegistry& assets,
                                                       ecs::Entity entity,
                                                       const std::filesystem::path& base_dir = {});

    [[nodiscard]] static Vec3 quat_to_euler_xyz_deg(Quat q) noexcept;

    [[nodiscard]] uint64_t last_written_hash() const noexcept { return last_written_hash_; }
    [[nodiscard]] uint64_t last_loaded_hash() const noexcept { return last_loaded_hash_; }
    [[nodiscard]] uint64_t last_failed_hash() const noexcept { return last_failed_hash_; }
    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    void clear_failed_hash() noexcept {
        last_failed_hash_ = 0;
        last_error_.clear();
    }
    [[nodiscard]] bool is_dirty() const noexcept { return dirty_; }
    void mark_dirty() noexcept { dirty_ = true; }
    void set_dirty(bool dirty) noexcept { dirty_ = dirty; }
    [[nodiscard]] const std::filesystem::path& bound_path() const noexcept { return bound_path_; }
    [[nodiscard]] const scene::SceneRevision& base_revision() const noexcept { return base_revision_; }
    [[nodiscard]] const scene::SceneDocument& base_document() const noexcept { return base_doc_; }
    [[nodiscard]] bool has_base_document() const noexcept { return has_base_doc_; }
    [[nodiscard]] SyncDiskBaseState disk_base_state() const noexcept { return disk_base_state_; }
    [[nodiscard]] bool expect_disk_absent() const noexcept {
        return disk_base_state_ == SyncDiskBaseState::Absent;
    }
    [[nodiscard]] bool has_conflict() const noexcept { return conflict_.active; }
    [[nodiscard]] const SyncConflictState& conflict_state() const noexcept { return conflict_; }
    [[nodiscard]] uint64_t conflict_disk_hash() const noexcept { return conflict_disk_hash_; }
    struct StateSnapshot {
        std::filesystem::path bound_path;
        std::filesystem::file_time_type last_mtime{};
        bool has_mtime = false;
        uint64_t last_written_hash = 0;
        uint64_t last_loaded_hash = 0;
        uint64_t last_failed_hash = 0;
        uint64_t conflict_disk_hash = 0;
        std::string last_error;
        bool dirty = false;
        bool has_base_doc = false;
        bool last_poll_merged = false;
        SyncDiskBaseState disk_base_state = SyncDiskBaseState::Unbound;
        scene::SceneDocument base_doc{};
        scene::SceneRevision base_revision{};
        SyncConflictState conflict{};
    };

    [[nodiscard]] StateSnapshot snapshot_state() const;
    void restore_state(const StateSnapshot& snap);

    void clear_conflict() noexcept {
        conflict_.clear();
        conflict_disk_hash_ = 0u;
    }
    void restore_conflict_state(const SyncConflictState& state, uint64_t disk_hash) {
        conflict_ = state;
        conflict_disk_hash_ = disk_hash;
    }
    [[nodiscard]] bool last_poll_merged() const noexcept { return last_poll_merged_; }

private:
    const assets::AssetDatabase* asset_db_ = nullptr;
    scene::SceneLockOptions lock_options_{};
    std::filesystem::path bound_path_;
    std::filesystem::file_time_type last_mtime_{};
    bool has_mtime_ = false;
    uint64_t last_written_hash_ = 0;
    uint64_t last_loaded_hash_ = 0;
    uint64_t last_failed_hash_ = 0;
    uint64_t conflict_disk_hash_ = 0;
    std::string last_error_;
    bool dirty_ = false;
    bool has_base_doc_ = false;
    bool last_poll_merged_ = false;
    SyncDiskBaseState disk_base_state_ = SyncDiskBaseState::Unbound;
    scene::SceneDocument base_doc_{};
    scene::SceneRevision base_revision_{};
    SyncConflictState conflict_{};
};

} // namespace stratum::editor
