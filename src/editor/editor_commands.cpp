#include "stratum/editor/editor_commands.hpp"

#include "stratum/ecs/components.hpp"
#include "stratum/scene/scene_transaction.hpp"

#include <algorithm>
#include <format>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace stratum::editor {

namespace {

Quat euler_xyz_deg_to_quat(Float3 deg) noexcept {
    const Quat qx = Quat::from_axis_angle(Vec3::unit_x(), radians(deg.x));
    const Quat qy = Quat::from_axis_angle(Vec3::unit_y(), radians(deg.y));
    const Quat qz = Quat::from_axis_angle(Vec3::unit_z(), radians(deg.z));
    return (qz * qy * qx).normalized();
}

Status commit_candidate_doc(EditorCommandContext& ctx, const scene::SceneDocument& candidate) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "EditorCommandContext missing doc"));
    }
    if (auto vst = scene::validate_scene(candidate); !vst) {
        return vst;
    }
    if (ctx.commit_doc) {
        return ctx.commit_doc(candidate);
    }
    if (ctx.world && ctx.assets && ctx.entity_map) {
        auto staged = scene::StagedScene::stage_document(candidate, *ctx.assets, ctx.base_dir, true);
        if (!staged) {
            return std::unexpected(staged.error());
        }
        return staged->commit_reconcile(
            *ctx.doc, *ctx.world, *ctx.entity_map, scene::ReconcileOptions{true, true});
    }
    *ctx.doc = candidate;
    return {};
}

std::vector<scene::SceneEntity> materialize_cloned_entities(
    const scene::SceneDocument& existing_doc,
    const std::vector<scene::SceneEntity>& templates,
    Float3 root_offset,
    std::vector<std::string>& out_created_names) {
    scene::SceneDocument scratch = existing_doc;
    std::unordered_set<std::string> template_names;
    template_names.reserve(templates.size());
    for (const scene::SceneEntity& t : templates) {
        template_names.insert(t.name);
    }

    std::unordered_map<std::string, std::string> remap;
    remap.reserve(templates.size());

    std::vector<scene::SceneEntity> result;
    result.reserve(templates.size());
    out_created_names.clear();
    out_created_names.reserve(templates.size());

    for (const scene::SceneEntity& t : templates) {
        const std::string new_name = generate_unique_entity_name(scratch, t.name + "_Copy");
        remap.emplace(t.name, new_name);
        scene::SceneEntity placeholder{};
        placeholder.name = new_name;
        scratch.entities.push_back(std::move(placeholder));
        out_created_names.push_back(new_name);
    }

    for (const scene::SceneEntity& t : templates) {
        scene::SceneEntity clone = t;
        clone.id = scene::EntityId::generate();
        clone.name = remap.at(t.name);
        const bool parent_inside_clone = !t.parent.empty() && template_names.contains(t.parent);
        if (parent_inside_clone) {
            clone.parent = remap.at(t.parent);
        } else {
            // If the original parent no longer exists in the document, attach at root.
            if (!t.parent.empty()) {
                const bool parent_exists = std::any_of(
                    existing_doc.entities.begin(), existing_doc.entities.end(),
                    [&](const scene::SceneEntity& e) { return e.name == t.parent; });
                if (!parent_exists) {
                    clone.parent.clear();
                }
            }
            // Offset only top-level cloned roots so internal subtree offsets stay intact.
            clone.pos.x += root_offset.x;
            clone.pos.y += root_offset.y;
            clone.pos.z += root_offset.z;
        }
        result.push_back(std::move(clone));
    }

    return result;
}

} // namespace

std::string generate_unique_entity_name(const scene::SceneDocument& doc,
                                        std::string_view base) {
    const std::string stem = base.empty() ? std::string("Entity") : std::string(base);
    auto exists = [&](std::string_view cand) {
        return std::any_of(doc.entities.begin(), doc.entities.end(),
                           [&](const scene::SceneEntity& e) { return e.name == cand; }) ||
               std::any_of(doc.prefab_instances.begin(), doc.prefab_instances.end(),
                           [&](const scene::ScenePrefabInstance& p) { return p.name == cand; });
    };
    if (!exists(stem)) {
        return stem;
    }
    uint32_t suffix = 2;
    while (true) {
        std::string cand = std::format("{}_{}", stem, suffix++);
        if (!exists(cand)) {
            return cand;
        }
    }
}

std::vector<scene::SceneEntity> collect_subtree_entities(
    const scene::SceneDocument& doc,
    const std::vector<std::string>& root_names) {
    std::unordered_set<std::string> included;
    for (const std::string& rn : root_names) {
        included.insert(rn);
    }

    // Fixed-point expansion to gather all descendants in arbitrary parent order
    bool grew = true;
    while (grew) {
        grew = false;
        for (const scene::SceneEntity& e : doc.entities) {
            if (!e.parent.empty() && included.contains(e.parent) && !included.contains(e.name)) {
                included.insert(e.name);
                grew = true;
            }
        }
    }

    std::vector<scene::SceneEntity> ordered;
    ordered.reserve(included.size());
    for (const scene::SceneEntity& e : doc.entities) {
        if (included.contains(e.name)) {
            ordered.push_back(e);
        }
    }
    return ordered;
}

bool would_create_hierarchy_cycle(const scene::SceneDocument& doc,
                                  std::string_view child_name,
                                  std::string_view new_parent_name) noexcept {
    if (new_parent_name.empty()) {
        return false;
    }
    if (child_name == new_parent_name) {
        return true;
    }
    std::unordered_map<std::string_view, std::string_view> parent_of;
    parent_of.reserve(doc.entities.size() + doc.prefab_instances.size());
    for (const scene::SceneEntity& e : doc.entities) {
        parent_of.emplace(e.name, e.parent);
    }
    for (const scene::ScenePrefabInstance& pi : doc.prefab_instances) {
        parent_of.emplace(pi.name, pi.parent);
    }

    std::string_view cur = new_parent_name;
    size_t hops = 0;
    const size_t max_hops = doc.entities.size() + doc.prefab_instances.size() + 1;
    while (!cur.empty() && hops <= max_hops) {
        if (cur == child_name) {
            return true;
        }
        auto it = parent_of.find(cur);
        if (it == parent_of.end()) {
            break;
        }
        cur = it->second;
        ++hops;
    }
    return false;
}

// --- UndoStack::TransactionGuard ---

UndoStack::TransactionGuard::TransactionGuard(UndoStack& stack, EditorCommandContext* ctx) noexcept
    : stack_(&stack),
      ctx_(ctx),
      saved_next_merge_token_(stack.next_merge_token_),
      saved_active_merge_token_(stack.active_merge_token_),
      active_(true) {}

UndoStack::TransactionGuard::~TransactionGuard() noexcept {
    if (active_) {
        rollback();
    }
}

UndoStack::TransactionGuard::TransactionGuard(TransactionGuard&& other) noexcept
    : stack_(other.stack_),
      ctx_(other.ctx_),
      log_(std::move(other.log_)),
      saved_next_merge_token_(other.saved_next_merge_token_),
      saved_active_merge_token_(other.saved_active_merge_token_),
      active_(other.active_) {
    other.stack_ = nullptr;
    other.ctx_ = nullptr;
    other.active_ = false;
}

Status UndoStack::TransactionGuard::execute_and_push(std::unique_ptr<IEditorCommand> cmd,
                                                     EditorCommandContext& ctx) {
    if (!active_ || !stack_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack::TransactionGuard is no longer active"));
    }
    if (stack_->locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (!cmd) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null editor command"));
    }

    if (auto st = cmd->execute(ctx); !st) {
        return st;
    }

    // Coalesce consecutive mergeable commands pushed within THIS SAME transaction
    // (preserving the transaction's initial pre-state on rollback and preventing unbounded
    // stack growth / eviction during multi-frame drags).
    if (!log_.empty() && log_.back().kind == OpKind::Push &&
        !stack_->undo_stack_.empty() && stack_->undo_stack_.back()->try_merge(*cmd)) {
        return {};
    }

    StepRecord rec{};
    rec.kind = OpKind::Push;
    rec.saved_redo = std::move(stack_->redo_stack_);
    stack_->redo_stack_.clear();

    stack_->undo_stack_.push_back(std::move(cmd));
    if (stack_->undo_stack_.size() > kMaxUndoDepth) {
        rec.evicted_oldest = std::move(stack_->undo_stack_.front());
        stack_->undo_stack_.erase(stack_->undo_stack_.begin());
    }
    log_.push_back(std::move(rec));
    return {};
}

Status UndoStack::TransactionGuard::undo(EditorCommandContext& ctx) {
    if (!active_ || !stack_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack::TransactionGuard is no longer active"));
    }
    if (stack_->locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (stack_->undo_stack_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Nothing to undo"));
    }

    std::unique_ptr<IEditorCommand> cmd = std::move(stack_->undo_stack_.back());
    stack_->undo_stack_.pop_back();
    if (auto st = cmd->undo(ctx); !st) {
        stack_->undo_stack_.push_back(std::move(cmd));
        return st;
    }
    stack_->redo_stack_.push_back(std::move(cmd));

    StepRecord rec{};
    rec.kind = OpKind::Undo;
    log_.push_back(std::move(rec));
    return {};
}

Status UndoStack::TransactionGuard::redo(EditorCommandContext& ctx) {
    if (!active_ || !stack_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack::TransactionGuard is no longer active"));
    }
    if (stack_->locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (stack_->redo_stack_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Nothing to redo"));
    }

    std::unique_ptr<IEditorCommand> cmd = std::move(stack_->redo_stack_.back());
    stack_->redo_stack_.pop_back();
    if (auto st = cmd->execute(ctx); !st) {
        stack_->redo_stack_.push_back(std::move(cmd));
        return st;
    }
    stack_->undo_stack_.push_back(std::move(cmd));

    StepRecord rec{};
    rec.kind = OpKind::Redo;
    log_.push_back(std::move(rec));
    return {};
}

void UndoStack::TransactionGuard::clear() noexcept {
    if (!active_ || !stack_) {
        return;
    }
    StepRecord rec{};
    rec.kind = OpKind::Clear;
    rec.saved_undo = std::move(stack_->undo_stack_);
    rec.saved_redo = std::move(stack_->redo_stack_);
    stack_->undo_stack_.clear();
    stack_->redo_stack_.clear();
    stack_->active_merge_token_ = 0;
    log_.push_back(std::move(rec));
}

void UndoStack::TransactionGuard::commit() noexcept {
    if (!active_ || !stack_) {
        return;
    }
    // Apply command coalescing only on commit so uncommitted pushes remain 100% reversible.
    bool had_push = false;
    for (const StepRecord& rec : log_) {
        if (rec.kind == OpKind::Push) {
            had_push = true;
            break;
        }
    }
    if (had_push && stack_->undo_stack_.size() >= 2u) {
        for (size_t i = 1u; i < stack_->undo_stack_.size();) {
            if (stack_->undo_stack_[i - 1u]->try_merge(*stack_->undo_stack_[i])) {
                stack_->undo_stack_.erase(stack_->undo_stack_.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }
    log_.clear();
    active_ = false;
}

void UndoStack::TransactionGuard::rollback() noexcept {
    rollback(ctx_);
}

void UndoStack::TransactionGuard::rollback(EditorCommandContext* override_ctx) noexcept {
    if (!active_ || !stack_) {
        return;
    }
    EditorCommandContext* const eff_ctx = override_ctx ? override_ctx : ctx_;
    for (auto it = log_.rbegin(); it != log_.rend(); ++it) {
        StepRecord& rec = *it;
        switch (rec.kind) {
            case OpKind::Push: {
                if (!stack_->undo_stack_.empty()) {
                    std::unique_ptr<IEditorCommand> cmd = std::move(stack_->undo_stack_.back());
                    stack_->undo_stack_.pop_back();
                    if (eff_ctx != nullptr && cmd) {
                        (void)cmd->undo(*eff_ctx);
                    }
                }
                if (rec.evicted_oldest) {
                    stack_->undo_stack_.insert(stack_->undo_stack_.begin(),
                                               std::move(rec.evicted_oldest));
                }
                stack_->redo_stack_ = std::move(rec.saved_redo);
                break;
            }
            case OpKind::Undo: {
                if (!stack_->redo_stack_.empty()) {
                    std::unique_ptr<IEditorCommand> cmd = std::move(stack_->redo_stack_.back());
                    stack_->redo_stack_.pop_back();
                    if (eff_ctx != nullptr && cmd) {
                        (void)cmd->execute(*eff_ctx);
                    }
                    stack_->undo_stack_.push_back(std::move(cmd));
                }
                break;
            }
            case OpKind::Redo: {
                if (!stack_->undo_stack_.empty()) {
                    std::unique_ptr<IEditorCommand> cmd = std::move(stack_->undo_stack_.back());
                    stack_->undo_stack_.pop_back();
                    if (eff_ctx != nullptr && cmd) {
                        (void)cmd->undo(*eff_ctx);
                    }
                    stack_->redo_stack_.push_back(std::move(cmd));
                }
                break;
            }
            case OpKind::Clear: {
                stack_->undo_stack_ = std::move(rec.saved_undo);
                stack_->redo_stack_ = std::move(rec.saved_redo);
                break;
            }
        }
    }
    stack_->next_merge_token_ = saved_next_merge_token_;
    stack_->active_merge_token_ = saved_active_merge_token_;
    log_.clear();
    active_ = false;
}

// --- UndoStack ---

Status UndoStack::execute_and_push(std::unique_ptr<IEditorCommand> cmd,
                                   EditorCommandContext& ctx) {
    if (locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (!cmd) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Null editor command"));
    }

    if (auto st = cmd->execute(ctx); !st) {
        return st;
    }

    redo_stack_.clear();
    if (!undo_stack_.empty() && undo_stack_.back()->try_merge(*cmd)) {
        return {};
    }

    undo_stack_.push_back(std::move(cmd));
    if (undo_stack_.size() > kMaxUndoDepth) {
        undo_stack_.erase(undo_stack_.begin());
    }
    return {};
}

Status UndoStack::undo(EditorCommandContext& ctx) {
    if (locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (undo_stack_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Nothing to undo"));
    }

    std::unique_ptr<IEditorCommand> cmd = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    if (auto st = cmd->undo(ctx); !st) {
        undo_stack_.push_back(std::move(cmd));
        return st;
    }
    redo_stack_.push_back(std::move(cmd));
    return {};
}

Status UndoStack::redo(EditorCommandContext& ctx) {
    if (locked_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "UndoStack is locked during Play mode"));
    }
    if (redo_stack_.empty()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Nothing to redo"));
    }

    std::unique_ptr<IEditorCommand> cmd = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    if (auto st = cmd->execute(ctx); !st) {
        redo_stack_.push_back(std::move(cmd));
        return st;
    }
    undo_stack_.push_back(std::move(cmd));
    return {};
}

std::string UndoStack::undo_label() const {
    return undo_stack_.empty() ? std::string{} : undo_stack_.back()->label();
}

std::string UndoStack::redo_label() const {
    return redo_stack_.empty() ? std::string{} : redo_stack_.back()->label();
}

uint64_t UndoStack::begin_merge_group() noexcept {
    active_merge_token_ = next_merge_token_++;
    if (active_merge_token_ == 0) {
        active_merge_token_ = next_merge_token_++;
    }
    return active_merge_token_;
}

void UndoStack::discard_top_undo() noexcept {
    if (!undo_stack_.empty()) {
        undo_stack_.pop_back();
    }
}

void UndoStack::clear() noexcept {
    undo_stack_.clear();
    redo_stack_.clear();
    active_merge_token_ = 0;
}

void UndoStack::restore_stacks(std::vector<std::unique_ptr<IEditorCommand>> undo_entries,
                               std::vector<std::unique_ptr<IEditorCommand>> redo_entries) noexcept {
    undo_stack_.clear();
    redo_stack_.clear();
    active_merge_token_ = 0;

    if (undo_entries.size() > kMaxUndoDepth) {
        const size_t drop = undo_entries.size() - kMaxUndoDepth;
        undo_entries.erase(undo_entries.begin(),
                           undo_entries.begin() + static_cast<std::ptrdiff_t>(drop));
    }
    if (redo_entries.size() > kMaxUndoDepth) {
        const size_t drop = redo_entries.size() - kMaxUndoDepth;
        redo_entries.erase(redo_entries.begin(),
                           redo_entries.begin() + static_cast<std::ptrdiff_t>(drop));
    }

    for (auto& cmd : undo_entries) {
        if (cmd) {
            undo_stack_.push_back(std::move(cmd));
        }
    }
    for (auto& cmd : redo_entries) {
        if (cmd) {
            redo_stack_.push_back(std::move(cmd));
        }
    }
}

// --- AddEntityCommand ---

AddEntityCommand::AddEntityCommand(scene::SceneEntity entity)
    : entity_(std::move(entity)) {}

Status AddEntityCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (!entity_.id.is_valid()) {
        entity_.id = scene::EntityId::generate();
    }
    if (ctx.selected_names) {
        prev_selection_ = *ctx.selected_names;
    }
    scene::SceneDocument candidate = *ctx.doc;
    candidate.entities.push_back(entity_);
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = {entity_.name};
    }
    return {};
}

Status AddEntityCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    auto it = std::find_if(candidate.entities.begin(), candidate.entities.end(),
                           [&](const scene::SceneEntity& e) { return e.name == entity_.name; });
    if (it == candidate.entities.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Cannot undo AddEntity: missing " + entity_.name));
    }
    for (scene::SceneEntity& se : candidate.entities) {
        if (se.parent == entity_.name) {
            se.parent.clear();
        }
    }
    for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
        if (pi.parent == entity_.name) {
            pi.parent.clear();
        }
    }
    candidate.entities.erase(it);
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- DeleteEntitiesCommand ---

DeleteEntitiesCommand::DeleteEntitiesCommand(std::vector<std::string> names,
                                             bool include_descendants)
    : requested_names_(std::move(names)),
      include_descendants_(include_descendants) {}

std::string DeleteEntitiesCommand::label() const {
    if (deleted_names_.size() == 1) {
        return "Delete " + deleted_names_[0];
    }
    if (!deleted_names_.empty()) {
        return std::format("Delete {} Entities", deleted_names_.size());
    }
    return "Delete Entities";
}

Status DeleteEntitiesCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (requested_names_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "No entities to delete"));
    }

    if (!captured_) {
        if (ctx.selected_names) {
            prev_selection_ = *ctx.selected_names;
        }
        std::unordered_set<std::string> del_set;
        for (const std::string& n : requested_names_) {
            del_set.insert(n);
        }
        if (include_descendants_) {
            const auto subtree = collect_subtree_entities(*ctx.doc, requested_names_);
            for (const scene::SceneEntity& e : subtree) {
                del_set.insert(e.name);
            }
        }

        saved_entities_.clear();
        deleted_names_.clear();
        reparented_children_.clear();

        for (size_t i = 0; i < ctx.doc->entities.size(); ++i) {
            const scene::SceneEntity& e = ctx.doc->entities[i];
            if (del_set.contains(e.name)) {
                saved_entities_.push_back(SavedEntity{i, e});
                deleted_names_.push_back(e.name);
            } else if (!e.parent.empty() && del_set.contains(e.parent)) {
                reparented_children_.push_back(ReparentedChild{e.name, e.parent, false});
            }
        }
        for (const scene::ScenePrefabInstance& pi : ctx.doc->prefab_instances) {
            if (!pi.parent.empty() && del_set.contains(pi.parent)) {
                reparented_children_.push_back(ReparentedChild{pi.name, pi.parent, true});
            }
        }
        if (saved_entities_.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "Requested entities not found"));
        }
        captured_ = true;
    }

    std::unordered_set<std::string> del_set(deleted_names_.begin(), deleted_names_.end());
    scene::SceneDocument candidate = *ctx.doc;
    std::vector<scene::SceneEntity> kept;
    kept.reserve(candidate.entities.size());
    for (scene::SceneEntity& e : candidate.entities) {
        if (del_set.contains(e.name)) {
            continue;
        }
        if (!e.parent.empty() && del_set.contains(e.parent)) {
            e.parent.clear();
        }
        kept.push_back(std::move(e));
    }
    candidate.entities = std::move(kept);
    for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
        if (!pi.parent.empty() && del_set.contains(pi.parent)) {
            pi.parent.clear();
        }
    }

    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        std::erase_if(*ctx.selected_names, [&](const std::string& n) { return del_set.contains(n); });
    }
    return {};
}

Status DeleteEntitiesCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc || !captured_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DeleteEntitiesCommand not executed"));
    }

    scene::SceneDocument candidate = *ctx.doc;

    // Re-insert deleted entities in ascending original_index order so exact document indices are restored
    std::vector<SavedEntity> sorted = saved_entities_;
    std::sort(sorted.begin(), sorted.end(),
              [](const SavedEntity& a, const SavedEntity& b) noexcept {
                  return a.original_index < b.original_index;
              });
    for (const SavedEntity& se : sorted) {
        const size_t idx = std::min(se.original_index, candidate.entities.size());
        candidate.entities.insert(candidate.entities.begin() + static_cast<ptrdiff_t>(idx), se.entity);
    }

    // Restore surviving children's prior parent links (both entities and prefab instances)
    for (const ReparentedChild& rc : reparented_children_) {
        if (rc.is_prefab_instance) {
            for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
                if (pi.name == rc.child_name) {
                    pi.parent = rc.previous_parent;
                    break;
                }
            }
        } else {
            for (scene::SceneEntity& e : candidate.entities) {
                if (e.name == rc.child_name) {
                    e.parent = rc.previous_parent;
                    break;
                }
            }
        }
    }

    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- TransformCommand ---

TransformCommand::TransformCommand(std::vector<EntityTransformDelta> deltas,
                                   uint64_t merge_token,
                                   std::string action_label)
    : deltas_(std::move(deltas)),
      merge_token_(merge_token),
      label_(std::move(action_label)) {}

Status TransformCommand::apply_transforms(EditorCommandContext& ctx, bool use_after) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (deltas_.empty()) {
        return {};
    }

    // Fast path: verify all target entities exist first (atomic check)
    std::vector<size_t> indices;
    indices.reserve(deltas_.size());
    for (const EntityTransformDelta& d : deltas_) {
        bool found = false;
        for (size_t i = 0; i < ctx.doc->entities.size(); ++i) {
            if (ctx.doc->entities[i].name == d.name) {
                indices.push_back(i);
                found = true;
                break;
            }
        }
        if (!found) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "TransformCommand entity not found: " + d.name));
        }
    }

    for (size_t k = 0; k < deltas_.size(); ++k) {
        const EntityTransformDelta& d = deltas_[k];
        scene::SceneEntity& se = ctx.doc->entities[indices[k]];
        se.pos = use_after ? d.after_pos : d.before_pos;
        se.rot = use_after ? d.after_rot : d.before_rot;
        se.scale = use_after ? d.after_scale : d.before_scale;

        if (ctx.world && ctx.entity_map) {
            auto it = ctx.entity_map->entities.find(se.name);
            if (it != ctx.entity_map->entities.end() && ctx.world->is_alive(it->second)) {
                if (auto* tf = ctx.world->get<ecs::TransformComponent>(it->second)) {
                    tf->position = se.pos;
                    tf->rotation = euler_xyz_deg_to_quat(se.rot);
                    tf->scale = se.scale;
                    tf->dirty = true;
                }
            }
        }
    }

    if (ctx.world) {
        ecs::propagate_transforms(*ctx.world);
    }
    return {};
}

Status TransformCommand::execute(EditorCommandContext& ctx) {
    return apply_transforms(ctx, true);
}

Status TransformCommand::undo(EditorCommandContext& ctx) {
    return apply_transforms(ctx, false);
}

bool TransformCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0) {
        return false;
    }
    const auto* other = dynamic_cast<const TransformCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->deltas_.size() != deltas_.size()) {
        return false;
    }
    for (size_t i = 0; i < deltas_.size(); ++i) {
        if (deltas_[i].name != other->deltas_[i].name) {
            return false;
        }
    }
    for (size_t i = 0; i < deltas_.size(); ++i) {
        deltas_[i].after_pos = other->deltas_[i].after_pos;
        deltas_[i].after_rot = other->deltas_[i].after_rot;
        deltas_[i].after_scale = other->deltas_[i].after_scale;
    }
    return true;
}

// --- ModifyEntityCommand ---

ModifyEntityCommand::ModifyEntityCommand(std::string entity_name,
                                         scene::SceneEntity before,
                                         scene::SceneEntity after,
                                         std::string action_label,
                                         uint64_t merge_token)
    : entity_name_(std::move(entity_name)),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token) {}

Status ModifyEntityCommand::apply_state(EditorCommandContext& ctx,
                                        const scene::SceneEntity& target_state) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    bool found = false;
    for (scene::SceneEntity& se : candidate.entities) {
        if (se.name == entity_name_) {
            se = target_state;
            found = true;
            break;
        }
    }
    if (!found) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "ModifyEntityCommand entity not found: " + entity_name_));
    }
    return commit_candidate_doc(ctx, candidate);
}

Status ModifyEntityCommand::execute(EditorCommandContext& ctx) {
    return apply_state(ctx, after_);
}

Status ModifyEntityCommand::undo(EditorCommandContext& ctx) {
    return apply_state(ctx, before_);
}

bool ModifyEntityCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifyEntityCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->entity_name_ != entity_name_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- ModifySceneExtrasCommand ---

ModifySceneExtrasCommand::ModifySceneExtrasCommand(std::vector<scene::SceneCamera> before_cameras,
                                                   std::vector<scene::SceneCamera> after_cameras,
                                                   std::vector<scene::SceneLight> before_lights,
                                                   std::vector<scene::SceneLight> after_lights,
                                                   std::string action_label)
    : before_cameras_(std::move(before_cameras)),
      after_cameras_(std::move(after_cameras)),
      before_lights_(std::move(before_lights)),
      after_lights_(std::move(after_lights)),
      label_(std::move(action_label)) {}

Status ModifySceneExtrasCommand::apply_extras(EditorCommandContext& ctx,
                                              const std::vector<scene::SceneCamera>& cams,
                                              const std::vector<scene::SceneLight>& lights) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    candidate.cameras = cams;
    candidate.lights = lights;
    return commit_candidate_doc(ctx, candidate);
}

Status ModifySceneExtrasCommand::execute(EditorCommandContext& ctx) {
    return apply_extras(ctx, after_cameras_, after_lights_);
}

Status ModifySceneExtrasCommand::undo(EditorCommandContext& ctx) {
    return apply_extras(ctx, before_cameras_, before_lights_);
}

// --- ReparentEntityCommand ---

ReparentEntityCommand::ReparentEntityCommand(std::string child_name,
                                             std::string old_parent,
                                             std::string new_parent)
    : child_name_(std::move(child_name)),
      old_parent_(std::move(old_parent)),
      new_parent_(std::move(new_parent)) {}

Status ReparentEntityCommand::apply_parent(EditorCommandContext& ctx,
                                           const std::string& parent_name) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (would_create_hierarchy_cycle(*ctx.doc, child_name_, parent_name)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Reparenting '" + child_name_ + "' under '" + parent_name + "' would create a cycle"));
    }

    scene::SceneDocument candidate = *ctx.doc;
    bool found = false;
    for (scene::SceneEntity& se : candidate.entities) {
        if (se.name == child_name_) {
            se.parent = parent_name;
            found = true;
            break;
        }
    }
    if (!found) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "ReparentEntityCommand entity not found: " + child_name_));
    }
    return commit_candidate_doc(ctx, candidate);
}

Status ReparentEntityCommand::execute(EditorCommandContext& ctx) {
    return apply_parent(ctx, new_parent_);
}

Status ReparentEntityCommand::undo(EditorCommandContext& ctx) {
    return apply_parent(ctx, old_parent_);
}

// --- DuplicateEntitiesCommand ---

DuplicateEntitiesCommand::DuplicateEntitiesCommand(std::vector<std::string> source_names,
                                                   Float3 root_offset)
    : source_names_(std::move(source_names)),
      root_offset_(root_offset) {}

Status DuplicateEntitiesCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (!materialized_ready_) {
        if (ctx.selected_names) {
            prev_selection_ = *ctx.selected_names;
        }
        const auto templates = collect_subtree_entities(*ctx.doc, source_names_);
        if (templates.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "No entities to duplicate"));
        }
        materialized_ = materialize_cloned_entities(*ctx.doc, templates, root_offset_, created_names_);
        materialized_ready_ = true;
    }

    scene::SceneDocument candidate = *ctx.doc;
    for (const scene::SceneEntity& se : materialized_) {
        candidate.entities.push_back(se);
    }
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = created_names_;
    }
    return {};
}

Status DuplicateEntitiesCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc || !materialized_ready_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DuplicateEntitiesCommand not executed"));
    }
    std::unordered_set<std::string> created_set(created_names_.begin(), created_names_.end());
    scene::SceneDocument candidate = *ctx.doc;
    std::erase_if(candidate.entities,
                  [&](const scene::SceneEntity& se) { return created_set.contains(se.name); });
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- PasteEntitiesCommand ---

PasteEntitiesCommand::PasteEntitiesCommand(std::vector<scene::SceneEntity> clipboard_entities,
                                           Float3 root_offset)
    : clipboard_(std::move(clipboard_entities)),
      root_offset_(root_offset) {}

Status PasteEntitiesCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (clipboard_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Clipboard is empty"));
    }
    if (!materialized_ready_) {
        if (ctx.selected_names) {
            prev_selection_ = *ctx.selected_names;
        }
        materialized_ = materialize_cloned_entities(*ctx.doc, clipboard_, root_offset_, created_names_);
        materialized_ready_ = true;
    }

    scene::SceneDocument candidate = *ctx.doc;
    for (const scene::SceneEntity& se : materialized_) {
        candidate.entities.push_back(se);
    }
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = created_names_;
    }
    return {};
}

Status PasteEntitiesCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc || !materialized_ready_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "PasteEntitiesCommand not executed"));
    }
    std::unordered_set<std::string> created_set(created_names_.begin(), created_names_.end());
    scene::SceneDocument candidate = *ctx.doc;
    std::erase_if(candidate.entities,
                  [&](const scene::SceneEntity& se) { return created_set.contains(se.name); });
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- AddPrefabInstanceCommand ---

AddPrefabInstanceCommand::AddPrefabInstanceCommand(scene::ScenePrefabInstance instance)
    : instance_(std::move(instance)) {}

Status AddPrefabInstanceCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    if (!instance_.instance_id.is_valid()) {
        instance_.instance_id = scene::EntityId::generate();
    }
    if (ctx.selected_names) {
        prev_selection_ = *ctx.selected_names;
    }
    scene::SceneDocument candidate = *ctx.doc;
    candidate.prefab_instances.push_back(instance_);
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = {instance_.name};
    }
    return {};
}

Status AddPrefabInstanceCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    auto it = std::find_if(candidate.prefab_instances.begin(), candidate.prefab_instances.end(),
                           [&](const scene::ScenePrefabInstance& p) { return p.name == instance_.name; });
    if (it == candidate.prefab_instances.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Cannot undo AddPrefabInstance: missing " + instance_.name));
    }
    for (scene::SceneEntity& se : candidate.entities) {
        if (se.parent == instance_.name) se.parent.clear();
    }
    for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
        if (pi.parent == instance_.name) pi.parent.clear();
    }
    candidate.prefab_instances.erase(it);
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- DeletePrefabInstancesCommand ---

DeletePrefabInstancesCommand::DeletePrefabInstancesCommand(std::vector<std::string> names)
    : requested_names_(std::move(names)) {}

std::string DeletePrefabInstancesCommand::label() const {
    if (requested_names_.size() == 1) {
        return "Delete Prefab " + requested_names_[0];
    }
    return std::format("Delete {} Prefabs", requested_names_.size());
}

Status DeletePrefabInstancesCommand::execute(EditorCommandContext& ctx) {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    std::unordered_set<std::string> to_delete(requested_names_.begin(), requested_names_.end());
    if (!captured_) {
        if (ctx.selected_names) {
            prev_selection_ = *ctx.selected_names;
        }
        saved_.clear();
        reparented_.clear();
        for (size_t i = 0; i < ctx.doc->prefab_instances.size(); ++i) {
            if (to_delete.contains(ctx.doc->prefab_instances[i].name)) {
                saved_.push_back(SavedInstance{i, ctx.doc->prefab_instances[i]});
            }
        }
        if (saved_.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound, "No matching prefab instances to delete"));
        }
        for (const scene::SceneEntity& se : ctx.doc->entities) {
            if (!se.parent.empty() && to_delete.contains(se.parent)) {
                reparented_.push_back(ReparentedNode{se.name, se.parent, false});
            }
        }
        for (const scene::ScenePrefabInstance& pi : ctx.doc->prefab_instances) {
            if (!to_delete.contains(pi.name) && !pi.parent.empty() && to_delete.contains(pi.parent)) {
                reparented_.push_back(ReparentedNode{pi.name, pi.parent, true});
            }
        }
        captured_ = true;
    }

    scene::SceneDocument candidate = *ctx.doc;
    for (scene::SceneEntity& se : candidate.entities) {
        if (!se.parent.empty() && to_delete.contains(se.parent)) {
            se.parent.clear();
        }
    }
    for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
        if (!to_delete.contains(pi.name) && !pi.parent.empty() && to_delete.contains(pi.parent)) {
            pi.parent.clear();
        }
    }
    std::erase_if(candidate.prefab_instances,
                  [&](const scene::ScenePrefabInstance& pi) { return to_delete.contains(pi.name); });
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        std::erase_if(*ctx.selected_names, [&](const std::string& n) { return to_delete.contains(n); });
    }
    return {};
}

Status DeletePrefabInstancesCommand::undo(EditorCommandContext& ctx) {
    if (!ctx.doc || !captured_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DeletePrefabInstancesCommand not executed"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    auto sorted = saved_;
    std::sort(sorted.begin(), sorted.end(),
              [](const SavedInstance& a, const SavedInstance& b) noexcept {
                  return a.original_index < b.original_index;
              });
    for (const SavedInstance& si : sorted) {
        const size_t idx = std::min(si.original_index, candidate.prefab_instances.size());
        candidate.prefab_instances.insert(
            candidate.prefab_instances.begin() + static_cast<ptrdiff_t>(idx), si.instance);
    }
    for (const ReparentedNode& rn : reparented_) {
        if (rn.is_prefab_instance) {
            for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
                if (pi.name == rn.name) { pi.parent = rn.previous_parent; break; }
            }
        } else {
            for (scene::SceneEntity& se : candidate.entities) {
                if (se.name == rn.name) { se.parent = rn.previous_parent; break; }
            }
        }
    }
    if (auto st = commit_candidate_doc(ctx, candidate); !st) {
        return st;
    }
    if (ctx.selected_names) {
        *ctx.selected_names = prev_selection_;
    }
    return {};
}

// --- ModifyPrefabInstanceCommand ---

ModifyPrefabInstanceCommand::ModifyPrefabInstanceCommand(std::string instance_name,
                                                         scene::ScenePrefabInstance before,
                                                         scene::ScenePrefabInstance after,
                                                         std::string action_label,
                                                         uint64_t merge_token)
    : instance_name_(std::move(instance_name)),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token) {}

Status ModifyPrefabInstanceCommand::apply_state(EditorCommandContext& ctx,
                                                const scene::ScenePrefabInstance& state) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Missing SceneDocument"));
    }
    scene::SceneDocument candidate = *ctx.doc;
    bool found = false;
    for (scene::ScenePrefabInstance& pi : candidate.prefab_instances) {
        if (pi.name == instance_name_ || pi.name == state.name ||
            (state.instance_id.is_valid() && pi.instance_id == state.instance_id)) {
            pi = state;
            found = true;
            break;
        }
    }
    if (!found) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "ModifyPrefabInstanceCommand target not found: " + instance_name_));
    }
    return commit_candidate_doc(ctx, candidate);
}

Status ModifyPrefabInstanceCommand::execute(EditorCommandContext& ctx) {
    return apply_state(ctx, after_);
}

Status ModifyPrefabInstanceCommand::undo(EditorCommandContext& ctx) {
    return apply_state(ctx, before_);
}

bool ModifyPrefabInstanceCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifyPrefabInstanceCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->instance_name_ != instance_name_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- CompoundCommand ---

CompoundCommand::CompoundCommand(std::string action_label,
                                 std::vector<std::unique_ptr<IEditorCommand>> children)
    : label_(std::move(action_label)),
      children_(std::move(children)) {}

Status CompoundCommand::execute(EditorCommandContext& ctx) {
    size_t executed = 0;
    for (; executed < children_.size(); ++executed) {
        if (!children_[executed]) {
            continue;
        }
        if (auto st = children_[executed]->execute(ctx); !st) {
            for (size_t r = executed; r > 0; --r) {
                if (children_[r - 1]) {
                    (void)children_[r - 1]->undo(ctx);
                }
            }
            return st;
        }
    }
    return {};
}

Status CompoundCommand::undo(EditorCommandContext& ctx) {
    for (size_t r = children_.size(); r > 0; --r) {
        if (!children_[r - 1]) {
            continue;
        }
        if (auto st = children_[r - 1]->undo(ctx); !st) {
            return st;
        }
    }
    return {};
}

// --- TerrainBrushCommand ---

TerrainBrushCommand::TerrainBrushCommand(std::string entity_name,
                                         terrain::TerrainBrushDelta delta,
                                         uint64_t merge_token,
                                         std::string action_label)
    : entity_name_(std::move(entity_name)),
      delta_(std::move(delta)),
      merge_token_(merge_token),
      label_(std::move(action_label)) {}

Status TerrainBrushCommand::apply_direction(EditorCommandContext& ctx, bool use_after) {
    if (!ctx.world || !ctx.entity_map) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "TerrainBrushCommand requires world and entity_map"));
    }
    auto it = ctx.entity_map->entities.find(entity_name_);
    if (it == ctx.entity_map->entities.end() || !ctx.world->is_alive(it->second)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Terrain entity not found: " + entity_name_));
    }
    ecs::Entity ent = it->second;
    auto* tc = ctx.world->get<ecs::TerrainComponent>(ent);
    auto* tf = ctx.world->get<ecs::TransformComponent>(ent);
    if (!tc) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity has no TerrainComponent: " + entity_name_));
    }
    auto td = terrain::terrain_data_from_component(*tc);
    if (!td || !td->is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "TerrainComponent has invalid TerrainData"));
    }
    terrain::apply_terrain_delta(*td, delta_, use_after);
    last_applied_data_ = td;

    if (ctx.on_terrain_edited) {
        const Vec3 origin = tf ? Vec3(tf->position) : Vec3::zero();
        const AABB dirty = terrain::terrain_delta_world_aabb(*td, origin, delta_);
        ctx.on_terrain_edited(ent, dirty);
    }
    return {};
}

Status TerrainBrushCommand::execute(EditorCommandContext& ctx) {
    return apply_direction(ctx, true);
}

Status TerrainBrushCommand::undo(EditorCommandContext& ctx) {
    return apply_direction(ctx, false);
}

bool TerrainBrushCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) return false;
    auto locked_self = last_applied_data_.lock();
    if (!locked_self || !locked_self->is_valid()) return false;
    const auto* other = dynamic_cast<const TerrainBrushCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->entity_name_ != entity_name_) {
        return false;
    }
    auto locked_other = other->last_applied_data_.lock();
    if (!locked_other || locked_other.get() != locked_self.get()) {
        return false;
    }
    terrain::merge_terrain_deltas(*locked_self, delta_, other->delta_);
    return true;
}

// --- FoliageBrushCommand ---

FoliageBrushCommand::FoliageBrushCommand(std::string entity_name,
                                         terrain::FoliageBrushDelta delta,
                                         uint64_t merge_token,
                                         std::string action_label)
    : entity_name_(std::move(entity_name)),
      delta_(std::move(delta)),
      merge_token_(merge_token),
      label_(std::move(action_label)) {}

Status FoliageBrushCommand::apply_direction(EditorCommandContext& ctx, bool use_after) {
    if (!ctx.world || !ctx.entity_map) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "FoliageBrushCommand requires world and entity_map"));
    }
    auto it = ctx.entity_map->entities.find(entity_name_);
    if (it == ctx.entity_map->entities.end() || !ctx.world->is_alive(it->second)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Foliage entity not found: " + entity_name_));
    }
    ecs::Entity ent = it->second;
    auto* fc = ctx.world->get<ecs::FoliageComponent>(ent);
    if (!fc) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Entity has no FoliageComponent: " + entity_name_));
    }
    auto fd = terrain::foliage_data_from_component(*fc);
    if (!fd || delta_.layer_index >= fd->layer_count()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "FoliageComponent has invalid FoliageData or layer index"));
    }
    terrain::apply_foliage_delta(*fd, delta_, use_after);
    last_applied_data_ = fd;
    return {};
}

Status FoliageBrushCommand::execute(EditorCommandContext& ctx) {
    return apply_direction(ctx, true);
}

Status FoliageBrushCommand::undo(EditorCommandContext& ctx) {
    return apply_direction(ctx, false);
}

bool FoliageBrushCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) return false;
    auto locked_self = last_applied_data_.lock();
    if (!locked_self) return false;
    const auto* other = dynamic_cast<const FoliageBrushCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ ||
        other->entity_name_ != entity_name_ ||
        other->delta_.layer_index != delta_.layer_index) {
        return false;
    }
    auto locked_other = other->last_applied_data_.lock();
    if (!locked_other || locked_other.get() != locked_self.get()) {
        return false;
    }
    terrain::merge_foliage_deltas(delta_, other->delta_);
    return true;
}

// --- ModifyMaterialGraphCommand ---

ModifyMaterialGraphCommand::ModifyMaterialGraphCommand(scene::MaterialGraph* target_graph,
                                                       scene::MaterialGraph before,
                                                       scene::MaterialGraph after,
                                                       std::string action_label,
                                                       uint64_t merge_token,
                                                       ApplyCallback on_apply)
    : target_graph_(target_graph),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token),
      on_apply_(std::move(on_apply)) {}

Status ModifyMaterialGraphCommand::apply_graph(const scene::MaterialGraph& candidate) const {
    if (!target_graph_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ModifyMaterialGraphCommand has null target graph"));
    }
    if (auto vst = scene::validate_material_graph(candidate); !vst) {
        return vst;
    }
    scene::MaterialGraph previous = *target_graph_;
    *target_graph_ = candidate;
    if (on_apply_) {
        if (auto st = on_apply_(*target_graph_); !st) {
            *target_graph_ = std::move(previous);
            return st;
        }
    }
    return {};
}

Status ModifyMaterialGraphCommand::execute(EditorCommandContext& /*ctx*/) {
    return apply_graph(after_);
}

Status ModifyMaterialGraphCommand::undo(EditorCommandContext& /*ctx*/) {
    return apply_graph(before_);
}

bool ModifyMaterialGraphCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifyMaterialGraphCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->target_graph_ != target_graph_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- ModifyAnimGraphCommand ---

ModifyAnimGraphCommand::ModifyAnimGraphCommand(animation::AnimGraph* target_graph,
                                               animation::AnimGraph before,
                                               animation::AnimGraph after,
                                               std::string action_label,
                                               uint64_t merge_token,
                                               ApplyCallback on_apply)
    : target_graph_(target_graph),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token),
      on_apply_(std::move(on_apply)) {}

Status ModifyAnimGraphCommand::apply_graph(const animation::AnimGraph& candidate) const {
    if (!target_graph_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ModifyAnimGraphCommand has null target graph"));
    }
    if (auto vst = animation::validate_anim_graph(candidate); !vst) {
        return vst;
    }
    animation::AnimGraph previous = *target_graph_;
    *target_graph_ = candidate;
    if (on_apply_) {
        if (auto st = on_apply_(*target_graph_); !st) {
            *target_graph_ = std::move(previous);
            return st;
        }
    }
    return {};
}

Status ModifyAnimGraphCommand::execute(EditorCommandContext& /*ctx*/) {
    return apply_graph(after_);
}

Status ModifyAnimGraphCommand::undo(EditorCommandContext& /*ctx*/) {
    return apply_graph(before_);
}

bool ModifyAnimGraphCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifyAnimGraphCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->target_graph_ != target_graph_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- ModifySequenceCommand ---

ModifySequenceCommand::ModifySequenceCommand(scene::SequenceDocument* target_seq,
                                             scene::SequenceDocument before,
                                             scene::SequenceDocument after,
                                             std::string action_label,
                                             uint64_t merge_token,
                                             ApplyCallback on_apply)
    : target_seq_(target_seq),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token),
      on_apply_(std::move(on_apply)) {}

Status ModifySequenceCommand::apply_sequence(const scene::SequenceDocument& candidate) const {
    if (!target_seq_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ModifySequenceCommand has null target sequence"));
    }
    if (auto vst = scene::validate_sequence(candidate); !vst) {
        return vst;
    }
    scene::SequenceDocument previous = *target_seq_;
    *target_seq_ = candidate;
    if (on_apply_) {
        if (auto st = on_apply_(*target_seq_); !st) {
            *target_seq_ = std::move(previous);
            return st;
        }
    }
    return {};
}

Status ModifySequenceCommand::execute(EditorCommandContext& /*ctx*/) {
    return apply_sequence(after_);
}

Status ModifySequenceCommand::undo(EditorCommandContext& /*ctx*/) {
    return apply_sequence(before_);
}

bool ModifySequenceCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifySequenceCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->target_seq_ != target_seq_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- ModifyBlueprintGraphCommand ---

ModifyBlueprintGraphCommand::ModifyBlueprintGraphCommand(scripting::BlueprintGraph* target_graph,
                                                         scripting::BlueprintGraph before,
                                                         scripting::BlueprintGraph after,
                                                         std::string action_label,
                                                         uint64_t merge_token,
                                                         ApplyCallback on_apply)
    : target_graph_(target_graph),
      before_(std::move(before)),
      after_(std::move(after)),
      label_(std::move(action_label)),
      merge_token_(merge_token),
      on_apply_(std::move(on_apply)) {}

Status ModifyBlueprintGraphCommand::apply_graph(const scripting::BlueprintGraph& candidate) const {
    if (!target_graph_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ModifyBlueprintGraphCommand has null target graph"));
    }
    if (auto vst = scripting::validate_blueprint_graph(candidate); !vst) {
        return vst;
    }
    scripting::BlueprintGraph previous = *target_graph_;
    *target_graph_ = candidate;
    if (on_apply_) {
        if (auto st = on_apply_(*target_graph_); !st) {
            *target_graph_ = std::move(previous);
            return st;
        }
    }
    return {};
}

Status ModifyBlueprintGraphCommand::execute(EditorCommandContext& /*ctx*/) {
    return apply_graph(after_);
}

Status ModifyBlueprintGraphCommand::undo(EditorCommandContext& /*ctx*/) {
    return apply_graph(before_);
}

bool ModifyBlueprintGraphCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) {
        return false;
    }
    const auto* other = dynamic_cast<const ModifyBlueprintGraphCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_ || other->target_graph_ != target_graph_) {
        return false;
    }
    after_ = other->after_;
    return true;
}

// --- ReimportGltfCommand ---

ReimportGltfCommand::ReimportGltfCommand(scene::SceneDocument before_doc,
                                         scene::SceneDocument after_doc,
                                         std::vector<std::string> before_selection,
                                         std::vector<std::string> after_selection,
                                         scene::GltfReimportDiff diff,
                                         std::string action_label,
                                         ReloadAssetsCallback on_reload_assets)
    : before_doc_(std::move(before_doc)),
      after_doc_(std::move(after_doc)),
      before_selection_(std::move(before_selection)),
      after_selection_(std::move(after_selection)),
      diff_(std::move(diff)),
      label_(std::move(action_label)),
      on_reload_assets_(std::move(on_reload_assets)) {}

Status ReimportGltfCommand::apply_transition(EditorCommandContext& ctx,
                                             const scene::SceneDocument& target_doc,
                                             const std::vector<std::string>& target_selection) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "ReimportGltfCommand missing SceneDocument"));
    }
    if (on_reload_assets_) {
        if (auto rst = on_reload_assets_(target_doc); !rst) {
            return rst;
        }
    }
    if (auto st = commit_candidate_doc(ctx, target_doc); !st) {
        return st;
    }
    if (ctx.selected_names) {
        std::unordered_set<std::string_view> valid_names;
        valid_names.reserve(target_doc.entities.size() + target_doc.prefab_instances.size());
        for (const auto& e : target_doc.entities) valid_names.insert(e.name);
        for (const auto& pi : target_doc.prefab_instances) valid_names.insert(pi.name);

        std::vector<std::string> pruned;
        pruned.reserve(target_selection.size());
        for (const std::string& nm : target_selection) {
            if (valid_names.contains(nm)) {
                pruned.push_back(nm);
            }
        }
        *ctx.selected_names = std::move(pruned);
    }
    return {};
}

Status ReimportGltfCommand::execute(EditorCommandContext& ctx) {
    return apply_transition(ctx, after_doc_, after_selection_);
}

Status ReimportGltfCommand::undo(EditorCommandContext& ctx) {
    return apply_transition(ctx, before_doc_, before_selection_);
}

// --- SceneSnapshotCommand ---

SceneSnapshotCommand::SceneSnapshotCommand(scene::SceneDocument before_doc,
                                           scene::SceneDocument after_doc,
                                           std::string action_label,
                                           std::vector<std::string> before_selection,
                                           std::vector<std::string> after_selection,
                                           uint64_t merge_token)
    : before_doc_(std::move(before_doc)),
      after_doc_(std::move(after_doc)),
      before_selection_(std::move(before_selection)),
      after_selection_(std::move(after_selection)),
      label_(std::move(action_label)),
      merge_token_(merge_token) {}

Status SceneSnapshotCommand::apply_transition(EditorCommandContext& ctx,
                                              const scene::SceneDocument& target_doc,
                                              const std::vector<std::string>& target_selection) const {
    if (!ctx.doc) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "SceneSnapshotCommand missing SceneDocument"));
    }
    if (auto st = commit_candidate_doc(ctx, target_doc); !st) {
        return st;
    }
    if (ctx.selected_names) {
        std::unordered_set<std::string_view> valid_names;
        valid_names.reserve(target_doc.entities.size() + target_doc.prefab_instances.size());
        for (const auto& e : target_doc.entities) valid_names.insert(e.name);
        for (const auto& pi : target_doc.prefab_instances) valid_names.insert(pi.name);

        std::vector<std::string> pruned;
        pruned.reserve(target_selection.size());
        for (const std::string& nm : target_selection) {
            if (valid_names.contains(nm)) {
                pruned.push_back(nm);
            }
        }
        *ctx.selected_names = std::move(pruned);
    }
    return {};
}

Status SceneSnapshotCommand::execute(EditorCommandContext& ctx) {
    return apply_transition(ctx, after_doc_, after_selection_);
}

Status SceneSnapshotCommand::undo(EditorCommandContext& ctx) {
    return apply_transition(ctx, before_doc_, before_selection_);
}

bool SceneSnapshotCommand::try_merge(const IEditorCommand& next) {
    if (merge_token_ == 0u) {
        return false;
    }
    const auto* other = dynamic_cast<const SceneSnapshotCommand*>(&next);
    if (!other || other->merge_token_ != merge_token_) {
        return false;
    }
    after_doc_ = other->after_doc_;
    after_selection_ = other->after_selection_;
    if (!other->label_.empty()) {
        label_ = other->label_;
    }
    return true;
}

} // namespace stratum::editor
