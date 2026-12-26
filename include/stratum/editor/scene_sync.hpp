#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace stratum::runtime {
class EngineRuntime;
}

namespace stratum::editor {

class LiveSceneSync {
public:
    void reset() noexcept;
    void set_asset_database(const assets::AssetDatabase* db) noexcept { asset_db_ = db; }
    [[nodiscard]] const assets::AssetDatabase* asset_database() const noexcept { return asset_db_; }

    [[nodiscard]] Status bind_file(const std::filesystem::path& path);

    [[nodiscard]] Status save_atomic(const std::filesystem::path& path,
                                     const scene::SceneDocument& doc);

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

private:
    const assets::AssetDatabase* asset_db_ = nullptr;
    std::filesystem::path bound_path_;
    std::filesystem::file_time_type last_mtime_{};
    bool has_mtime_ = false;
    uint64_t last_written_hash_ = 0;
    uint64_t last_loaded_hash_ = 0;
    uint64_t last_failed_hash_ = 0;
    std::string last_error_;
    bool dirty_ = false;
};

} // namespace stratum::editor
