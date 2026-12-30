#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

namespace stratum::scene {

struct ResolvedEntityAssets {
    bool has_mesh = false;
    uint64_t mesh_id = 0;
    Float3 bounds_min{0.0f, 0.0f, 0.0f};
    Float3 bounds_max{0.0f, 0.0f, 0.0f};

    uint64_t albedo_tex_id = 0;
    uint64_t normal_tex_id = 0;
    uint64_t orm_tex_id = 0;
    uint64_t emissive_tex_id = 0;
    uint64_t virtual_tex_id = 0;
    uint64_t particle_tex_id = 0;
    uint64_t custom_material_id = 0;
    std::optional<SceneMaterial> baked_material_graph{};
    std::array<uint64_t, 4> terrain_layer_tex_ids{0u, 0u, 0u, 0u};
    std::shared_ptr<terrain::TerrainData> terrain_data{};
    std::vector<uint64_t> foliage_layer_mesh_ids;
    std::vector<uint64_t> foliage_layer_tex_ids;
    std::shared_ptr<terrain::FoliageData> foliage_data{};
    uint64_t foliage_desc_hash = 0u;
};

struct ReconcileOptions {
    bool preserve_cameras = true;
    bool update_lights = true;
    // Optional set of live packed ecs::Entity IDs owned externally (e.g. by WorldStreamer)
    // that must NOT be stripped of hierarchy, destroyed, or evicted from EntityMap during
    // an in-place base-scene reconciliation.
    const std::unordered_set<uint64_t>* protected_entities = nullptr;
};

// Move-only RAII two-phase transactional scene staging handle.
//
// Phase 1 (`stage_document` / `stage_file`) validates the scene schema, loads all meshes
// and all 4 PBR material texture slots (albedo/emissive sRGB, normal/ORM linear) while
// recording only newly introduced asset IDs, and optionally verifies external skeleton,
// audio, and script file dependencies before mutating any live world or entity map.
//
// If destroyed uncommitted (or explicitly rolled back), `StagedScene` unloads ONLY the
// meshes and textures newly introduced by this staging pass, leaving all assets used by
// the active scene completely intact.
//
// Phase 2 commits either into a fresh world (`commit_instantiate`) or reconciles an
// active world in place (`commit_reconcile`), preserving surviving `ecs::Entity` handles,
// hierarchies, and optional editor cameras.
class StagedScene {
public:
    StagedScene() = default;
    ~StagedScene() noexcept;

    StagedScene(StagedScene&& other) noexcept;
    StagedScene& operator=(StagedScene&& other) noexcept;

    StagedScene(const StagedScene&) = delete;
    StagedScene& operator=(const StagedScene&) = delete;

    [[nodiscard]] static Result<StagedScene> stage_document(
        const SceneDocument& doc,
        assets::AssetRegistry& assets,
        const std::filesystem::path& base_dir = {},
        bool verify_external_deps = true);

    [[nodiscard]] static Result<StagedScene> stage_file(
        const std::filesystem::path& path,
        assets::AssetRegistry& assets,
        bool verify_external_deps = true);

    // Phase 2A: Clean instantiation into `world` under defense-in-depth WorldRollbackGuard.
    [[nodiscard]] Result<EntityMap> commit_instantiate(ecs::World& world);

    // Phase 2B: In-place reconciliation preserving surviving ecs::Entity handles (index+gen),
    // hierarchies, and (by default) existing cameras while syncing all entity components,
    // resource bindings, and lights.
    [[nodiscard]] Status commit_reconcile(SceneDocument& out_doc,
                                          ecs::World& world,
                                          EntityMap& entity_map,
                                          const ReconcileOptions& opts = {});

    // Unloads any uncommitted assets newly loaded during Phase 1.
    void rollback() noexcept;

    // Marks newly loaded assets as owned by the caller / active world.
    void mark_committed() noexcept { committed_ = true; }

    [[nodiscard]] bool is_valid() const noexcept { return assets_ != nullptr; }
    [[nodiscard]] bool is_committed() const noexcept { return committed_; }
    [[nodiscard]] const SceneDocument& document() const noexcept { return doc_; }
    [[nodiscard]] const SceneDocument& expanded_document() const noexcept { return expanded_doc_; }
    [[nodiscard]] const std::vector<std::filesystem::path>& prefab_files() const noexcept {
        return prefab_files_;
    }
    [[nodiscard]] const std::filesystem::path& source_path() const noexcept { return source_path_; }
    [[nodiscard]] const std::filesystem::path& base_dir() const noexcept { return base_dir_; }
    [[nodiscard]] const std::vector<ResolvedEntityAssets>& resolved_entities() const noexcept {
        return resolved_entities_;
    }
    [[nodiscard]] const std::vector<uint64_t>& newly_loaded_meshes() const noexcept {
        return newly_loaded_meshes_;
    }
    [[nodiscard]] const std::vector<uint64_t>& newly_loaded_textures() const noexcept {
        return newly_loaded_textures_;
    }

    // Resolves mesh + 4 PBR texture slots for a single SceneEntity with atomic asset rollback
    // on failure; optionally returns the IDs newly introduced into `assets`.
    [[nodiscard]] static Result<ResolvedEntityAssets> resolve_single_entity_assets(
        const SceneEntity& entity_desc,
        assets::AssetRegistry& assets,
        const std::filesystem::path& base_dir = {},
        std::vector<uint64_t>* out_new_meshes = nullptr,
        std::vector<uint64_t>* out_new_textures = nullptr);

    // Applies all components of `se` (transform, mesh, material, physics, skeleton, audio,
    // script, network) onto `target`, optionally appending resource bindings to `out_bindings`.
    static void apply_entity_components(const SceneEntity& se,
                                        const ResolvedEntityAssets& resolved,
                                        ecs::World& world,
                                        ecs::Entity target,
                                        EntityMap* out_bindings = nullptr);

private:
    assets::AssetRegistry* assets_ = nullptr;
    SceneDocument doc_{};
    SceneDocument expanded_doc_{};
    std::vector<std::filesystem::path> prefab_files_;
    std::filesystem::path source_path_;
    std::filesystem::path base_dir_;
    std::vector<ResolvedEntityAssets> resolved_entities_;
    std::vector<uint64_t> newly_loaded_meshes_;
    std::vector<uint64_t> newly_loaded_textures_;
    bool committed_ = false;
};

} // namespace stratum::scene
