#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/animation/anim_graph.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/scripting/blueprint_graph.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_brush.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::editor {

// Pure-CPU execution context for transactional editor commands.
// Works both in CPU-only builds (direct StagedScene commit against SceneDocument + World)
// and in EditorApp (via `commit_doc` routed through EngineRuntime::load_scene_document_transactional).
struct EditorCommandContext {
    scene::SceneDocument* doc = nullptr;
    ecs::World* world = nullptr;
    assets::AssetRegistry* assets = nullptr;
    scene::EntityMap* entity_map = nullptr;
    std::filesystem::path base_dir{};

    // Optional full-subsystem transactional commit callback (used by EditorApp).
    // If unset, commands commit directly against doc + (world, assets, entity_map) via StagedScene.
    std::function<Status(const scene::SceneDocument& next_doc)> commit_doc;

    // Optional selection list updated by add/delete/duplicate/paste commands if provided.
    std::vector<std::string>* selected_names = nullptr;

    // Optional callback invoked after TerrainBrushCommand mutates a TerrainComponent in-place
    // (allows EditorApp/Runtime to refresh PhysicsWorld heightfield AABB & wake sleeping bodies).
    std::function<void(ecs::Entity entity, const AABB& dirty_world_aabb)> on_terrain_edited;
};

[[nodiscard]] std::string generate_unique_entity_name(const scene::SceneDocument& doc,
                                                      std::string_view base);

[[nodiscard]] std::vector<scene::SceneEntity> collect_subtree_entities(
    const scene::SceneDocument& doc,
    const std::vector<std::string>& root_names);

[[nodiscard]] bool would_create_hierarchy_cycle(const scene::SceneDocument& doc,
                                                std::string_view child_name,
                                                std::string_view new_parent_name) noexcept;

class IEditorCommand {
public:
    virtual ~IEditorCommand() = default;

    [[nodiscard]] virtual Status execute(EditorCommandContext& ctx) = 0;
    [[nodiscard]] virtual Status undo(EditorCommandContext& ctx) = 0;
    [[nodiscard]] virtual bool try_merge(const IEditorCommand& /*next*/) { return false; }
    [[nodiscard]] virtual std::string label() const = 0;
};

class UndoStack {
public:
    static constexpr size_t kMaxUndoDepth = 256;

    // RAII transactional guard for UndoStack mutations (push, undo, redo, clear).
    // Preserves BOTH undo_stack_ and redo_stack_ (including the previous redo_stack_
    // and any oldest command evicted at kMaxUndoDepth) until `commit()` is called.
    // On `rollback()` or destruction without `commit()`, reverses all staged mutations
    // (and, when `ctx != nullptr`, reverses executed command effects in reverse order).
    class TransactionGuard {
    public:
        explicit TransactionGuard(UndoStack& stack, EditorCommandContext* ctx = nullptr) noexcept;
        ~TransactionGuard() noexcept;

        TransactionGuard(const TransactionGuard&) = delete;
        TransactionGuard& operator=(const TransactionGuard&) = delete;
        TransactionGuard(TransactionGuard&& other) noexcept;
        TransactionGuard& operator=(TransactionGuard&& other) noexcept = delete;

        [[nodiscard]] Status execute_and_push(std::unique_ptr<IEditorCommand> cmd,
                                              EditorCommandContext& ctx);
        [[nodiscard]] Status undo(EditorCommandContext& ctx);
        [[nodiscard]] Status redo(EditorCommandContext& ctx);
        void clear() noexcept;

        void commit() noexcept;
        void rollback() noexcept;
        void rollback(EditorCommandContext* override_ctx) noexcept;
        [[nodiscard]] bool is_active() const noexcept { return active_; }

    private:
        enum class OpKind : uint8_t {
            Push = 0,
            Undo = 1,
            Redo = 2,
            Clear = 3,
        };

        struct StepRecord {
            OpKind kind = OpKind::Push;
            std::vector<std::unique_ptr<IEditorCommand>> saved_redo;
            std::vector<std::unique_ptr<IEditorCommand>> saved_undo;
            std::unique_ptr<IEditorCommand> evicted_oldest;
        };

        UndoStack* stack_ = nullptr;
        EditorCommandContext* ctx_ = nullptr;
        std::vector<StepRecord> log_;
        uint64_t saved_next_merge_token_ = 1;
        uint64_t saved_active_merge_token_ = 0;
        bool active_ = false;
    };

    [[nodiscard]] TransactionGuard begin_transaction(EditorCommandContext* ctx = nullptr) noexcept {
        return TransactionGuard(*this, ctx);
    }

    [[nodiscard]] Status execute_and_push(std::unique_ptr<IEditorCommand> cmd,
                                          EditorCommandContext& ctx);
    [[nodiscard]] Status undo(EditorCommandContext& ctx);
    [[nodiscard]] Status redo(EditorCommandContext& ctx);

    [[nodiscard]] bool can_undo() const noexcept { return !locked_ && !undo_stack_.empty(); }
    [[nodiscard]] bool can_redo() const noexcept { return !locked_ && !redo_stack_.empty(); }
    [[nodiscard]] size_t undo_count() const noexcept { return undo_stack_.size(); }
    [[nodiscard]] size_t redo_count() const noexcept { return redo_stack_.size(); }
    [[nodiscard]] std::string undo_label() const;
    [[nodiscard]] std::string redo_label() const;

    void set_locked(bool locked) noexcept { locked_ = locked; }
    [[nodiscard]] bool is_locked() const noexcept { return locked_; }

    [[nodiscard]] uint64_t begin_merge_group() noexcept;
    void end_merge_group() noexcept { active_merge_token_ = 0; }
    [[nodiscard]] uint64_t active_merge_token() const noexcept { return active_merge_token_; }
    void discard_top_undo() noexcept;

    // Replaces undo & redo stacks directly (used by crash recovery to restore pre-crash undo/redo history
    // without re-executing commands). Clamps both stacks to kMaxUndoDepth.
    void restore_stacks(std::vector<std::unique_ptr<IEditorCommand>> undo_entries,
                        std::vector<std::unique_ptr<IEditorCommand>> redo_entries) noexcept;

    void clear() noexcept;

private:
    std::vector<std::unique_ptr<IEditorCommand>> undo_stack_;
    std::vector<std::unique_ptr<IEditorCommand>> redo_stack_;
    uint64_t next_merge_token_ = 1;
    uint64_t active_merge_token_ = 0;
    bool locked_ = false;
};

class AddEntityCommand final : public IEditorCommand {
public:
    explicit AddEntityCommand(scene::SceneEntity entity);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return "Add " + entity_.name; }
    [[nodiscard]] const std::string& entity_name() const noexcept { return entity_.name; }

private:
    scene::SceneEntity entity_;
    std::vector<std::string> prev_selection_;
};

class DeleteEntitiesCommand final : public IEditorCommand {
public:
    explicit DeleteEntitiesCommand(std::vector<std::string> names,
                                   bool include_descendants = false);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override;
    [[nodiscard]] const std::vector<std::string>& deleted_names() const noexcept { return deleted_names_; }

private:
    struct SavedEntity {
        size_t original_index = 0;
        scene::SceneEntity entity;
    };
    struct ReparentedChild {
        std::string child_name;
        std::string previous_parent;
        bool is_prefab_instance = false;
    };

    std::vector<std::string> requested_names_;
    bool include_descendants_ = false;
    std::vector<std::string> deleted_names_;
    std::vector<SavedEntity> saved_entities_;
    std::vector<ReparentedChild> reparented_children_;
    std::vector<std::string> prev_selection_;
    bool captured_ = false;
};

struct EntityTransformDelta {
    std::string name;
    Float3 before_pos{0.0f, 0.0f, 0.0f};
    Float3 before_rot{0.0f, 0.0f, 0.0f};
    Float3 before_scale{1.0f, 1.0f, 1.0f};
    Float3 after_pos{0.0f, 0.0f, 0.0f};
    Float3 after_rot{0.0f, 0.0f, 0.0f};
    Float3 after_scale{1.0f, 1.0f, 1.0f};
};

class TransformCommand final : public IEditorCommand {
public:
    TransformCommand(std::vector<EntityTransformDelta> deltas,
                     uint64_t merge_token = 0,
                     std::string action_label = "Transform");

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] uint64_t merge_token() const noexcept { return merge_token_; }
    [[nodiscard]] const std::vector<EntityTransformDelta>& deltas() const noexcept { return deltas_; }

private:
    [[nodiscard]] Status apply_transforms(EditorCommandContext& ctx, bool use_after) const;

    std::vector<EntityTransformDelta> deltas_;
    uint64_t merge_token_ = 0;
    std::string label_;
};

class ModifyEntityCommand final : public IEditorCommand {
public:
    ModifyEntityCommand(std::string entity_name,
                        scene::SceneEntity before,
                        scene::SceneEntity after,
                        std::string action_label = "Modify Entity",
                        uint64_t merge_token = 0);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }

private:
    [[nodiscard]] Status apply_state(EditorCommandContext& ctx,
                                     const scene::SceneEntity& target_state) const;

    std::string entity_name_;
    scene::SceneEntity before_;
    scene::SceneEntity after_;
    std::string label_;
    uint64_t merge_token_ = 0;
};

class ModifySceneExtrasCommand final : public IEditorCommand {
public:
    ModifySceneExtrasCommand(std::vector<scene::SceneCamera> before_cameras,
                             std::vector<scene::SceneCamera> after_cameras,
                             std::vector<scene::SceneLight> before_lights,
                             std::vector<scene::SceneLight> after_lights,
                             std::string action_label = "Modify Scene Cameras/Lights");

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return label_; }

private:
    [[nodiscard]] Status apply_extras(EditorCommandContext& ctx,
                                      const std::vector<scene::SceneCamera>& cams,
                                      const std::vector<scene::SceneLight>& lights) const;

    std::vector<scene::SceneCamera> before_cameras_;
    std::vector<scene::SceneCamera> after_cameras_;
    std::vector<scene::SceneLight> before_lights_;
    std::vector<scene::SceneLight> after_lights_;
    std::string label_;
};

class ReparentEntityCommand final : public IEditorCommand {
public:
    ReparentEntityCommand(std::string child_name,
                          std::string old_parent,
                          std::string new_parent);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override {
        return "Reparent " + child_name_;
    }

private:
    [[nodiscard]] Status apply_parent(EditorCommandContext& ctx,
                                      const std::string& parent_name) const;

    std::string child_name_;
    std::string old_parent_;
    std::string new_parent_;
};

class DuplicateEntitiesCommand final : public IEditorCommand {
public:
    explicit DuplicateEntitiesCommand(std::vector<std::string> source_names,
                                      Float3 root_offset = Float3{0.5f, 0.0f, 0.5f});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return "Duplicate"; }
    [[nodiscard]] const std::vector<std::string>& created_names() const noexcept { return created_names_; }

private:
    std::vector<std::string> source_names_;
    Float3 root_offset_{0.5f, 0.0f, 0.5f};
    std::vector<scene::SceneEntity> materialized_;
    std::vector<std::string> created_names_;
    std::vector<std::string> prev_selection_;
    bool materialized_ready_ = false;
};

class PasteEntitiesCommand final : public IEditorCommand {
public:
    explicit PasteEntitiesCommand(std::vector<scene::SceneEntity> clipboard_entities,
                                  Float3 root_offset = Float3{0.5f, 0.0f, 0.5f});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return "Paste"; }
    [[nodiscard]] const std::vector<std::string>& created_names() const noexcept { return created_names_; }

private:
    std::vector<scene::SceneEntity> clipboard_;
    Float3 root_offset_{0.5f, 0.0f, 0.5f};
    std::vector<scene::SceneEntity> materialized_;
    std::vector<std::string> created_names_;
    std::vector<std::string> prev_selection_;
    bool materialized_ready_ = false;
};

class AddPrefabInstanceCommand final : public IEditorCommand {
public:
    explicit AddPrefabInstanceCommand(scene::ScenePrefabInstance instance);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return "Add Prefab " + instance_.name; }
    [[nodiscard]] const std::string& instance_name() const noexcept { return instance_.name; }

private:
    scene::ScenePrefabInstance instance_;
    std::vector<std::string> prev_selection_;
};

class DeletePrefabInstancesCommand final : public IEditorCommand {
public:
    explicit DeletePrefabInstancesCommand(std::vector<std::string> names);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override;

private:
    struct SavedInstance {
        size_t original_index = 0;
        scene::ScenePrefabInstance instance;
    };
    struct ReparentedNode {
        std::string name;
        std::string previous_parent;
        bool is_prefab_instance = false;
    };

    std::vector<std::string> requested_names_;
    std::vector<SavedInstance> saved_;
    std::vector<ReparentedNode> reparented_;
    std::vector<std::string> prev_selection_;
    bool captured_ = false;
};

class ModifyPrefabInstanceCommand final : public IEditorCommand {
public:
    ModifyPrefabInstanceCommand(std::string instance_name,
                                scene::ScenePrefabInstance before,
                                scene::ScenePrefabInstance after,
                                std::string action_label = "Edit Prefab Instance",
                                uint64_t merge_token = 0);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }

private:
    [[nodiscard]] Status apply_state(EditorCommandContext& ctx,
                                     const scene::ScenePrefabInstance& state) const;

    std::string instance_name_;
    scene::ScenePrefabInstance before_;
    scene::ScenePrefabInstance after_;
    std::string label_;
    uint64_t merge_token_ = 0;
};

class CompoundCommand final : public IEditorCommand {
public:
    CompoundCommand(std::string action_label,
                    std::vector<std::unique_ptr<IEditorCommand>> children);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return label_; }

private:
    std::string label_;
    std::vector<std::unique_ptr<IEditorCommand>> children_;
};

class TerrainBrushCommand final : public IEditorCommand {
public:
    TerrainBrushCommand(std::string entity_name,
                        terrain::TerrainBrushDelta delta,
                        uint64_t merge_token = 0u,
                        std::string action_label = "Terrain Brush");

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const terrain::TerrainBrushDelta& delta() const noexcept { return delta_; }

private:
    [[nodiscard]] Status apply_direction(EditorCommandContext& ctx, bool use_after);

    std::string entity_name_;
    terrain::TerrainBrushDelta delta_{};
    uint64_t merge_token_ = 0u;
    std::string label_;
    std::weak_ptr<const terrain::TerrainData> last_applied_data_{};
};

class FoliageBrushCommand final : public IEditorCommand {
public:
    FoliageBrushCommand(std::string entity_name,
                        terrain::FoliageBrushDelta delta,
                        uint64_t merge_token = 0u,
                        std::string action_label = "Foliage Brush");

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const terrain::FoliageBrushDelta& delta() const noexcept { return delta_; }

private:
    [[nodiscard]] Status apply_direction(EditorCommandContext& ctx, bool use_after);

    std::string entity_name_;
    terrain::FoliageBrushDelta delta_{};
    uint64_t merge_token_ = 0u;
    std::string label_;
    std::weak_ptr<const terrain::FoliageData> last_applied_data_{};
};

// Rank 20 Visual Material Graph undoable command (pure-CPU testable in stratum_editor_core).
// Validates the target MaterialGraph (cycles, pin types, NaN/bounds, MasterPBR) before mutating.
class ModifyMaterialGraphCommand final : public IEditorCommand {
public:
    using ApplyCallback = std::function<Status(const scene::MaterialGraph&)>;

    ModifyMaterialGraphCommand(scene::MaterialGraph* target_graph,
                               scene::MaterialGraph before,
                               scene::MaterialGraph after,
                               std::string action_label = "Edit Material Graph",
                               uint64_t merge_token = 0u,
                               ApplyCallback on_apply = {});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const scene::MaterialGraph& before() const noexcept { return before_; }
    [[nodiscard]] const scene::MaterialGraph& after() const noexcept { return after_; }

private:
    [[nodiscard]] Status apply_graph(const scene::MaterialGraph& candidate) const;

    scene::MaterialGraph* target_graph_ = nullptr;
    scene::MaterialGraph before_{};
    scene::MaterialGraph after_{};
    std::string label_;
    uint64_t merge_token_ = 0u;
    ApplyCallback on_apply_;
};

// Rank 21 Visual Animation Graph undoable command (pure-CPU testable in stratum_editor_core).
// Validates the target AnimGraph (pose-DAG cycles, transitions, params, OutputPose) before mutating.
class ModifyAnimGraphCommand final : public IEditorCommand {
public:
    using ApplyCallback = std::function<Status(const animation::AnimGraph&)>;

    ModifyAnimGraphCommand(animation::AnimGraph* target_graph,
                           animation::AnimGraph before,
                           animation::AnimGraph after,
                           std::string action_label = "Edit Anim Graph",
                           uint64_t merge_token = 0u,
                           ApplyCallback on_apply = {});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const animation::AnimGraph& before() const noexcept { return before_; }
    [[nodiscard]] const animation::AnimGraph& after() const noexcept { return after_; }

private:
    [[nodiscard]] Status apply_graph(const animation::AnimGraph& candidate) const;

    animation::AnimGraph* target_graph_ = nullptr;
    animation::AnimGraph before_{};
    animation::AnimGraph after_{};
    std::string label_;
    uint64_t merge_token_ = 0u;
    ApplyCallback on_apply_;
};

// Rank 24 Cinematic Timeline Sequence undoable command (pure-CPU testable in stratum_editor_core).
// Validates the target SequenceDocument (monotonic non-negative times, finite bounds) before mutating.
class ModifySequenceCommand final : public IEditorCommand {
public:
    using ApplyCallback = std::function<Status(const scene::SequenceDocument&)>;

    ModifySequenceCommand(scene::SequenceDocument* target_seq,
                          scene::SequenceDocument before,
                          scene::SequenceDocument after,
                          std::string action_label = "Edit Sequence",
                          uint64_t merge_token = 0u,
                          ApplyCallback on_apply = {});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const scene::SequenceDocument& before() const noexcept { return before_; }
    [[nodiscard]] const scene::SequenceDocument& after() const noexcept { return after_; }

private:
    [[nodiscard]] Status apply_sequence(const scene::SequenceDocument& candidate) const;

    scene::SequenceDocument* target_seq_ = nullptr;
    scene::SequenceDocument before_{};
    scene::SequenceDocument after_{};
    std::string label_;
    uint64_t merge_token_ = 0u;
    ApplyCallback on_apply_;
};

// Rank 34 Visual Gameplay Blueprint undoable command (pure-CPU testable in stratum_editor_core).
// Validates the target BlueprintGraph (pin types, data-DAG acyclicity, variables) before mutating.
class ModifyBlueprintGraphCommand final : public IEditorCommand {
public:
    using ApplyCallback = std::function<Status(const scripting::BlueprintGraph&)>;

    ModifyBlueprintGraphCommand(scripting::BlueprintGraph* target_graph,
                                scripting::BlueprintGraph before,
                                scripting::BlueprintGraph after,
                                std::string action_label = "Edit Blueprint",
                                uint64_t merge_token = 0u,
                                ApplyCallback on_apply = {});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const scripting::BlueprintGraph& before() const noexcept { return before_; }
    [[nodiscard]] const scripting::BlueprintGraph& after() const noexcept { return after_; }

private:
    [[nodiscard]] Status apply_graph(const scripting::BlueprintGraph& candidate) const;

    scripting::BlueprintGraph* target_graph_ = nullptr;
    scripting::BlueprintGraph before_{};
    scripting::BlueprintGraph after_{};
    std::string label_;
    uint64_t merge_token_ = 0u;
    ApplyCallback on_apply_;
};

// Rank 9 Undoable glTF/GLB Reimport Command (pure-CPU testable in stratum_editor_core).
// Performs full atomic undo/redo rollback of SceneDocument, live ECS world, and selection!
class ReimportGltfCommand final : public IEditorCommand {
public:
    using ReloadAssetsCallback = std::function<Status(const scene::SceneDocument&)>;

    ReimportGltfCommand(scene::SceneDocument before_doc,
                        scene::SceneDocument after_doc,
                        std::vector<std::string> before_selection,
                        std::vector<std::string> after_selection,
                        scene::GltfReimportDiff diff = {},
                        std::string action_label = "Reimport GLB",
                        ReloadAssetsCallback on_reload_assets = {});

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const scene::GltfReimportDiff& diff() const noexcept { return diff_; }
    [[nodiscard]] const scene::SceneDocument& before_doc() const noexcept { return before_doc_; }
    [[nodiscard]] const scene::SceneDocument& after_doc() const noexcept { return after_doc_; }

private:
    [[nodiscard]] Status apply_transition(EditorCommandContext& ctx,
                                          const scene::SceneDocument& target_doc,
                                          const std::vector<std::string>& target_selection) const;

    scene::SceneDocument before_doc_{};
    scene::SceneDocument after_doc_{};
    std::vector<std::string> before_selection_;
    std::vector<std::string> after_selection_;
    scene::GltfReimportDiff diff_{};
    std::string label_;
    ReloadAssetsCallback on_reload_assets_;
};

// Pure-CPU reversible full-document snapshot command used by crash recovery (Rank 12)
// to restore exact pre-crash Undo/Redo stack entries across all command types.
class SceneSnapshotCommand final : public IEditorCommand {
public:
    SceneSnapshotCommand(scene::SceneDocument before_doc,
                         scene::SceneDocument after_doc,
                         std::string action_label = "Edit Scene",
                         std::vector<std::string> before_selection = {},
                         std::vector<std::string> after_selection = {},
                         uint64_t merge_token = 0u);

    [[nodiscard]] Status execute(EditorCommandContext& ctx) override;
    [[nodiscard]] Status undo(EditorCommandContext& ctx) override;
    [[nodiscard]] bool try_merge(const IEditorCommand& next) override;
    [[nodiscard]] std::string label() const override { return label_; }
    [[nodiscard]] const scene::SceneDocument& before_doc() const noexcept { return before_doc_; }
    [[nodiscard]] const scene::SceneDocument& after_doc() const noexcept { return after_doc_; }
    [[nodiscard]] uint64_t merge_token() const noexcept { return merge_token_; }

private:
    [[nodiscard]] Status apply_transition(EditorCommandContext& ctx,
                                          const scene::SceneDocument& target_doc,
                                          const std::vector<std::string>& target_selection) const;

    scene::SceneDocument before_doc_{};
    scene::SceneDocument after_doc_{};
    std::vector<std::string> before_selection_;
    std::vector<std::string> after_selection_;
    std::string label_;
    uint64_t merge_token_ = 0u;
};

} // namespace stratum::editor
