#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/test/test_harness.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::editor;

namespace {

scene::SceneDocument make_base_doc() {
    auto res = scene::SceneBuilder("UndoCommandsTest")
        .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
        .entity("RootA")
            .pos(0.0f, 1.0f, 0.0f)
            .mesh("proc://cube")
            .pbr({0.8f, 0.3f, 0.2f}, 0.4f, 0.1f)
        .entity("ChildA1")
            .parent("RootA")
            .pos(2.0f, 0.5f, 0.0f)
            .mesh("proc://sphere")
            .pbr({0.2f, 0.8f, 0.4f}, 0.3f, 0.2f)
        .entity("GrandChildA2")
            .parent("ChildA1")
            .pos(0.0f, 1.5f, 0.0f)
            .mesh("proc://cylinder")
        .entity("RootB")
            .pos(-3.0f, 1.0f, 0.0f)
            .mesh("proc://capsule")
            .pbr({0.2f, 0.5f, 0.9f}, 0.5f, 0.0f)
        .build();
    STRATUM_EXPECT_TRUE(res.has_value());
    return *res;
}

} // namespace

STRATUM_TEST(editor_commands_full_lifecycle_undo_all_redo_all_exact_equality) {
    {
        scene::SceneDocument doc = make_base_doc();
        const scene::SceneDocument initial_doc = doc;

        ecs::World world;
        assets::AssetRegistry assets;
        auto map_res = scene::instantiate_scene(doc, world, assets);
        STRATUM_EXPECT_TRUE(map_res.has_value());
        scene::EntityMap emap = std::move(*map_res);
        std::vector<std::string> selection = {"RootA"};

        EditorCommandContext ctx{};
        ctx.doc = &doc;
        ctx.world = &world;
        ctx.assets = &assets;
        ctx.entity_map = &emap;
        ctx.selected_names = &selection;

        UndoStack stack;
        STRATUM_EXPECT_FALSE(stack.can_undo());
        STRATUM_EXPECT_FALSE(stack.can_redo());

        // 1. AddEntityCommand
        {
            scene::SceneEntity ne{};
            ne.name = "AddedOrb";
            ne.pos = {4.0f, 2.0f, -1.0f};
            ne.mesh = "proc://sphere";
            ne.material = scene::SceneMaterial{};
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<AddEntityCommand>(ne), ctx).has_value());
            STRATUM_EXPECT_EQ(doc.entities.size(), 5u);
            STRATUM_EXPECT_TRUE(emap.entities.contains("AddedOrb"));
            STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        }

        // 2. Coalesced 30-frame multi-entity TransformCommand drag -> MUST collapse into 1 undo step!
        {
            const uint64_t tok = stack.begin_merge_group();
            const Float3 orig_a = doc.entities[0].pos;
            const Float3 orig_b = doc.entities[3].pos;
            for (int f = 1; f <= 30; ++f) {
                const float dx = static_cast<float>(f) * 0.1f;
                std::vector<EntityTransformDelta> deltas = {
                    EntityTransformDelta{
                        "RootA",
                        orig_a, doc.entities[0].rot, doc.entities[0].scale,
                        Float3{orig_a.x + dx, orig_a.y, orig_a.z}, doc.entities[0].rot, doc.entities[0].scale
                    },
                    EntityTransformDelta{
                        "RootB",
                        orig_b, doc.entities[3].rot, doc.entities[3].scale,
                        Float3{orig_b.x + dx, orig_b.y, orig_b.z}, doc.entities[3].rot, doc.entities[3].scale
                    }
                };
                STRATUM_EXPECT_TRUE(stack.execute_and_push(
                    std::make_unique<TransformCommand>(std::move(deltas), tok, "Gizmo Move"), ctx).has_value());
            }
            stack.end_merge_group();
            STRATUM_EXPECT_EQ(stack.undo_count(), 2u); // 30 frames coalesced into 1 single command!
            STRATUM_EXPECT_NEAR(doc.entities[0].pos.x, 3.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(doc.entities[3].pos.x, 0.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(emap.entities.at("RootA"))->position.x, 3.0f, 1e-4f);
            // Child world transform propagated cleanly (RootA.x=3 + ChildA1.local.x=2 = 5)
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(emap.entities.at("ChildA1"))->world_matrix.cols[3].x, 5.0f, 1e-4f);
        }

        // 3. ModifyEntityCommand: add Physics + Network components, edit Material, and reset defaults
        {
            scene::SceneEntity before = doc.entities[3]; // RootB
            scene::SceneEntity after = before;
            after.physics = scene::ScenePhysics{};
            after.physics->mass = 5.0f;
            after.network = scene::SceneNetwork{};
            after.network->net_id = 77u;
            after.material->roughness = 0.9f;
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<ModifyEntityCommand>("RootB", before, after, "Edit RootB"), ctx).has_value());
            STRATUM_EXPECT_TRUE(doc.entities[3].physics.has_value());
            STRATUM_EXPECT_TRUE(world.has<ecs::RigidBodyDescComponent>(emap.entities.at("RootB")));
            STRATUM_EXPECT_TRUE(world.has<ecs::NetworkIdentityComponent>(emap.entities.at("RootB")));
            STRATUM_EXPECT_EQ(stack.undo_count(), 3u);
        }

        // 4. ReparentEntityCommand: cycle rejection leaves stack/doc untouched; valid reparent succeeds
        {
            // Cycle: RootA under GrandChildA2 MUST fail cleanly
            STRATUM_EXPECT_TRUE(would_create_hierarchy_cycle(doc, "RootA", "GrandChildA2"));
            auto cyc = stack.execute_and_push(
                std::make_unique<ReparentEntityCommand>("RootA", "", "GrandChildA2"), ctx);
            STRATUM_EXPECT_FALSE(cyc.has_value());
            STRATUM_EXPECT_EQ(cyc.error().code, ErrorCode::ValidationError);
            STRATUM_EXPECT_EQ(stack.undo_count(), 3u); // Failed command not pushed

            // Valid: RootB under RootA
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<ReparentEntityCommand>("RootB", "", "RootA"), ctx).has_value());
            STRATUM_EXPECT_EQ(doc.entities[3].parent, std::string("RootA"));
            STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(emap.entities.at("RootB"))->parent,
                              emap.entities.at("RootA"));
            STRATUM_EXPECT_EQ(stack.undo_count(), 4u);
        }

        // 5. DuplicateEntitiesCommand on subtree (RootA -> ChildA1 -> GrandChildA2, RootB) preserves internal parenting
        {
            auto dup_cmd = std::make_unique<DuplicateEntitiesCommand>(std::vector<std::string>{"ChildA1"});
            const auto* dup_ptr = dup_cmd.get();
            STRATUM_EXPECT_TRUE(stack.execute_and_push(std::move(dup_cmd), ctx).has_value());
            STRATUM_EXPECT_EQ(dup_ptr->created_names().size(), 2u); // ChildA1_Copy + GrandChildA2_Copy
            const std::string dup_child = dup_ptr->created_names()[0];
            const std::string dup_grand = dup_ptr->created_names()[1];
            STRATUM_EXPECT_TRUE(emap.entities.contains(dup_child));
            STRATUM_EXPECT_TRUE(emap.entities.contains(dup_grand));
            // GrandChildA2_Copy MUST be parented to ChildA1_Copy (internal subtree preserved!)
            STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(emap.entities.at(dup_grand))->parent,
                              emap.entities.at(dup_child));
            STRATUM_EXPECT_EQ(stack.undo_count(), 5u);
        }

        // 6. PasteEntitiesCommand from copied subtree
        {
            const auto clip = collect_subtree_entities(doc, {"ChildA1"});
            auto paste_cmd = std::make_unique<PasteEntitiesCommand>(clip, Float3{1.0f, 0.0f, 0.0f});
            const auto* paste_ptr = paste_cmd.get();
            STRATUM_EXPECT_TRUE(stack.execute_and_push(std::move(paste_cmd), ctx).has_value());
            STRATUM_EXPECT_EQ(paste_ptr->created_names().size(), 2u);
            STRATUM_EXPECT_EQ(stack.undo_count(), 6u);
        }

        // 7. ModifySceneExtrasCommand (add Camera + Light)
        {
            auto after_cams = doc.cameras;
            scene::SceneCamera cam2{};
            cam2.name = "SideCam";
            cam2.primary = false;
            after_cams.push_back(cam2);

            auto after_lights = doc.lights;
            scene::SceneLight fill{};
            fill.name = "FillLight";
            fill.intensity = 1.2f;
            after_lights.push_back(fill);

            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<ModifySceneExtrasCommand>(
                    doc.cameras, after_cams, doc.lights, after_lights, "Add Cam & Light"),
                ctx).has_value());
            STRATUM_EXPECT_EQ(doc.cameras.size(), 2u);
            STRATUM_EXPECT_EQ(doc.lights.size(), 2u);
            STRATUM_EXPECT_EQ(stack.undo_count(), 7u);
        }

        // 8. DeleteEntitiesCommand: delete RootA & AddedOrb (RootB + ChildA1 orphaned -> restored on undo!)
        {
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<DeleteEntitiesCommand>(std::vector<std::string>{"RootA", "AddedOrb"}),
                ctx).has_value());
            STRATUM_EXPECT_FALSE(emap.entities.contains("RootA"));
            STRATUM_EXPECT_FALSE(emap.entities.contains("AddedOrb"));
            STRATUM_EXPECT_EQ(stack.undo_count(), 8u);
        }

        const scene::SceneDocument final_doc = doc;

        // Play-mode lock rejects mutations, undo, and redo cleanly
        stack.set_locked(true);
        STRATUM_EXPECT_FALSE(stack.can_undo());
        STRATUM_EXPECT_FALSE(stack.undo(ctx).has_value());
        stack.set_locked(false);

        // Undo ALL 8 commands -> MUST equal initial_doc & initial ECS transforms/hierarchy EXACTLY!
        while (stack.can_undo()) {
            STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        }
        STRATUM_EXPECT_EQ(stack.undo_count(), 0u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 8u);
        STRATUM_EXPECT_TRUE(doc == initial_doc);
        STRATUM_EXPECT_EQ(emap.entities.size(), 4u);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(emap.entities.at("RootA"))->position.x, 0.0f, 1e-5f);
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(emap.entities.at("ChildA1"))->parent,
                          emap.entities.at("RootA"));
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(emap.entities.at("GrandChildA2"))->parent,
                          emap.entities.at("ChildA1"));

        // Redo ALL 8 commands -> MUST equal final_doc EXACTLY!
        while (stack.can_redo()) {
            STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        }
        STRATUM_EXPECT_EQ(stack.undo_count(), 8u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 0u);
        STRATUM_EXPECT_TRUE(doc == final_doc);
        STRATUM_EXPECT_FALSE(emap.entities.contains("RootA"));

        stack.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(editor_commands_compound_rollback_and_depth_limit) {
    {
        scene::SceneDocument doc = make_base_doc();
        const scene::SceneDocument snapshot = doc;

        ecs::World world;
        assets::AssetRegistry assets;
        auto map_res = scene::instantiate_scene(doc, world, assets);
        STRATUM_EXPECT_TRUE(map_res.has_value());
        scene::EntityMap emap = std::move(*map_res);

        EditorCommandContext ctx{};
        ctx.doc = &doc;
        ctx.world = &world;
        ctx.assets = &assets;
        ctx.entity_map = &emap;

        UndoStack stack;

        // CompoundCommand where child #2 fails (cycle reparent) -> child #1 MUST be rolled back!
        std::vector<std::unique_ptr<IEditorCommand>> batch;
        scene::SceneEntity extra{};
        extra.name = "ShouldRollback";
        extra.mesh = "proc://cube";
        batch.push_back(std::make_unique<AddEntityCommand>(extra));
        batch.push_back(std::make_unique<ReparentEntityCommand>("RootA", "", "GrandChildA2"));

        auto st = stack.execute_and_push(
            std::make_unique<CompoundCommand>("AtomicBatch", std::move(batch)), ctx);
        STRATUM_EXPECT_FALSE(st.has_value());
        STRATUM_EXPECT_TRUE(doc == snapshot);
        STRATUM_EXPECT_FALSE(emap.entities.contains("ShouldRollback"));
        STRATUM_EXPECT_EQ(stack.undo_count(), 0u);

        // Max depth capping (kMaxUndoDepth = 256)
        for (size_t i = 0; i < UndoStack::kMaxUndoDepth + 20u; ++i) {
            const Float3 before = doc.entities[0].pos;
            const Float3 after{static_cast<float>(i + 1), before.y, before.z};
            std::vector<EntityTransformDelta> d = {
                EntityTransformDelta{"RootA", before, doc.entities[0].rot, doc.entities[0].scale,
                                     after, doc.entities[0].rot, doc.entities[0].scale}
            };
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<TransformCommand>(std::move(d), 0u), ctx).has_value());
        }
        STRATUM_EXPECT_EQ(stack.undo_count(), UndoStack::kMaxUndoDepth);

        stack.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_undo_stack_transaction_guard_preserves_undo_redo_and_evicted_history) {
    {
        scene::SceneDocument doc = make_base_doc();
        ecs::World world;
        assets::AssetRegistry assets;
        auto map_res = scene::instantiate_scene(doc, world, assets);
        STRATUM_EXPECT_TRUE(map_res.has_value());
        scene::EntityMap emap = std::move(*map_res);

        EditorCommandContext ctx{};
        ctx.doc = &doc;
        ctx.world = &world;
        ctx.assets = &assets;
        ctx.entity_map = &emap;

        UndoStack stack;

        // 1. Push Edit #1 & Edit #2, then undo Edit #2 -> undo_count == 1, redo_count == 1
        scene::SceneEntity e1{};
        e1.name = "Edit1Box";
        e1.pos = {1.0f, 2.0f, 3.0f};
        e1.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(stack.execute_and_push(std::make_unique<AddEntityCommand>(e1), ctx).has_value());

        scene::SceneEntity e2{};
        e2.name = "Edit2Sphere";
        e2.pos = {4.0f, 5.0f, 6.0f};
        e2.mesh = "proc://sphere";
        STRATUM_EXPECT_TRUE(stack.execute_and_push(std::make_unique<AddEntityCommand>(e2), ctx).has_value());
        const scene::SceneDocument after_e2_doc = doc;

        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        const scene::SceneDocument mid_doc = doc;
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.undo_label(), std::string("Add Edit1Box"));
        STRATUM_EXPECT_EQ(stack.redo_label(), std::string("Add Edit2Sphere"));

        // 2. Uncommitted TransactionGuard push (RAII rollback on scope exit) MUST preserve redo_stack_!
        {
            auto tx = stack.begin_transaction(&ctx);
            scene::SceneEntity e3{};
            e3.name = "TransientBox";
            e3.mesh = "proc://cube";
            STRATUM_EXPECT_TRUE(tx.execute_and_push(std::make_unique<AddEntityCommand>(e3), ctx).has_value());
            STRATUM_EXPECT_EQ(stack.undo_count(), 2u);
            STRATUM_EXPECT_EQ(stack.redo_count(), 0u);
            STRATUM_EXPECT_TRUE(emap.entities.contains("TransientBox"));
            // Do NOT commit -> destructor rolls back!
        }
        STRATUM_EXPECT_TRUE(doc == mid_doc);
        STRATUM_EXPECT_FALSE(emap.entities.contains("TransientBox"));
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.undo_label(), std::string("Add Edit1Box"));
        STRATUM_EXPECT_EQ(stack.redo_label(), std::string("Add Edit2Sphere"));

        // 3. Multi-step undo + explicit rollback restores doc, world, and both stacks identically!
        {
            auto tx = stack.begin_transaction(&ctx);
            STRATUM_EXPECT_TRUE(tx.undo(ctx).has_value());
            STRATUM_EXPECT_EQ(stack.undo_count(), 0u);
            STRATUM_EXPECT_EQ(stack.redo_count(), 2u);
            tx.rollback();
        }
        STRATUM_EXPECT_TRUE(doc == mid_doc);
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 1u);

        // 4. Clear + rollback preserves BOTH undo_stack_ and redo_stack_!
        {
            auto tx = stack.begin_transaction(&ctx);
            tx.clear();
            STRATUM_EXPECT_EQ(stack.undo_count(), 0u);
            STRATUM_EXPECT_EQ(stack.redo_count(), 0u);
            tx.rollback();
        }
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 1u);

        // 5. Subsequent redo STILL replays Edit #2 identically!
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_TRUE(doc == after_e2_doc);
        STRATUM_EXPECT_TRUE(emap.entities.contains("Edit2Sphere"));
        STRATUM_EXPECT_EQ(stack.undo_count(), 2u);
        STRATUM_EXPECT_EQ(stack.redo_count(), 0u);

        // 6. kMaxUndoDepth eviction rollback restores evicted oldest command!
        while (stack.undo_count() < UndoStack::kMaxUndoDepth) {
            const Float3 before = doc.entities[0].pos;
            const Float3 after{before.x + 0.25f, before.y, before.z};
            std::vector<EntityTransformDelta> d = {
                EntityTransformDelta{"RootA", before, doc.entities[0].rot, doc.entities[0].scale,
                                     after, doc.entities[0].rot, doc.entities[0].scale}
            };
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<TransformCommand>(std::move(d), 0u), ctx).has_value());
        }
        STRATUM_EXPECT_EQ(stack.undo_count(), UndoStack::kMaxUndoDepth);
        const scene::SceneDocument at_cap_doc = doc;
        {
            auto tx = stack.begin_transaction(&ctx);
            const Float3 before = doc.entities[0].pos;
            const Float3 after{before.x + 1.0f, before.y, before.z};
            std::vector<EntityTransformDelta> d = {
                EntityTransformDelta{"RootA", before, doc.entities[0].rot, doc.entities[0].scale,
                                     after, doc.entities[0].rot, doc.entities[0].scale}
            };
            STRATUM_EXPECT_TRUE(tx.execute_and_push(
                std::make_unique<TransformCommand>(std::move(d), 0u, "OverflowMove"), ctx).has_value());
            STRATUM_EXPECT_EQ(stack.undo_count(), UndoStack::kMaxUndoDepth);
            tx.rollback();
        }
        STRATUM_EXPECT_TRUE(doc == at_cap_doc);
        STRATUM_EXPECT_EQ(stack.undo_count(), UndoStack::kMaxUndoDepth);
        STRATUM_EXPECT_NE(stack.undo_label(), std::string("OverflowMove"));

        // Undo all 256 steps -> oldest command (Edit1Box) MUST still be intact at the bottom!
        while (stack.can_undo()) {
            STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        }
        STRATUM_EXPECT_FALSE(emap.entities.contains("Edit1Box"));
        STRATUM_EXPECT_EQ(stack.redo_count(), UndoStack::kMaxUndoDepth);

        // 7. Multi-step coalesced drag inside TransactionGuard + rollback(&ctx):
        //    coalesces in-place within the transaction (undo_count grows by 1, not N)
        //    and rollback(&ctx) restores doc, undo_stack_, redo_stack_, and merge tokens!
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        const scene::SceneDocument pre_drag_doc = doc;
        const size_t pre_drag_undo = stack.undo_count();
        const size_t pre_drag_redo = stack.redo_count();
        STRATUM_EXPECT_TRUE(pre_drag_redo > 0u);
        {
            auto drag_tx = stack.begin_transaction(nullptr);
            const uint64_t tok = stack.begin_merge_group();
            const Float3 start_pos = doc.entities[0].pos;
            for (int step = 1; step <= 5; ++step) {
                const Float3 step_pos{start_pos.x + static_cast<float>(step) * 0.5f, start_pos.y, start_pos.z};
                std::vector<EntityTransformDelta> d = {
                    EntityTransformDelta{"RootA", start_pos, doc.entities[0].rot, doc.entities[0].scale,
                                         step_pos, doc.entities[0].rot, doc.entities[0].scale}
                };
                STRATUM_EXPECT_TRUE(drag_tx.execute_and_push(
                    std::make_unique<TransformCommand>(std::move(d), tok, "Gizmo Drag"), ctx).has_value());
                // All 5 frames coalesce into a single undo entry inside the transaction!
                STRATUM_EXPECT_EQ(stack.undo_count(), pre_drag_undo + 1u);
            }
            STRATUM_EXPECT_NEAR(doc.entities[0].pos.x, start_pos.x + 2.5f, 1e-4f);
            STRATUM_EXPECT_EQ(stack.redo_count(), 0u);
            stack.end_merge_group();
            drag_tx.rollback(&ctx);
        }
        STRATUM_EXPECT_TRUE(doc == pre_drag_doc);
        STRATUM_EXPECT_EQ(stack.undo_count(), pre_drag_undo);
        STRATUM_EXPECT_EQ(stack.redo_count(), pre_drag_redo);
        STRATUM_EXPECT_EQ(stack.active_merge_token(), 0u);

        stack.clear();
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
