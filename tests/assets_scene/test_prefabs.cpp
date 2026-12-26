#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_migration.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(std::string_view prefix) {
        static std::atomic<uint64_t> s_id{0};
        const uint64_t n = s_id.fetch_add(1, std::memory_order_relaxed);
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) + "_" + std::to_string(n));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text(const fs::path& p, std::string_view text) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void write_ppm(const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << "P6\n4 4\n255\n";
    for (int i = 0; i < 16; ++i) {
        ofs.put(static_cast<char>(r));
        ofs.put(static_cast<char>(g));
        ofs.put(static_cast<char>(b));
    }
}

} // namespace

STRATUM_TEST(rank6_schema_v1_to_v2_migration_and_future_version_rejection) {
    TempDir tmp("rank6_mig");
    const fs::path v1_path = tmp.path / "legacy_v1.stscene";
    const EntityId explicit_id = EntityId::from_path("explicit", "Hero");

    const std::string v1_src = std::format(R"stscene(
scene "LegacyV1" {{
  settings {{ gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.14] }}
  camera "MainCam" {{ pos: [0, 4, 10], look_at: [0, 0, 0] }}
  light "Sun" {{ type: directional, dir: [-0.4, -1.0, -0.3] }}
  entity "Hero" {{
    id: "{0}"
    pos: [0, 1, 0]
    mesh: "proc://cube"
  }}
  entity "Crate" {{
    parent: "Hero"
    pos: [2, 0, 0]
    mesh: "proc://sphere"
  }}
}}
)stscene", explicit_id.to_string());
    write_text(v1_path, v1_src);

    // Raw parse preserves v1 version and exact DSL + JSON roundtrip
    auto raw = parse_stscene(v1_src);
    STRATUM_EXPECT_TRUE(raw.has_value());
    STRATUM_EXPECT_EQ(raw->schema_version, 1u);
    STRATUM_EXPECT_EQ(raw->entities[0].id, explicit_id);
    STRATUM_EXPECT_FALSE(raw->entities[1].id.is_valid());

    auto reparsed = parse_stscene(format_stscene(*raw));
    STRATUM_EXPECT_TRUE(reparsed.has_value());
    STRATUM_EXPECT_TRUE(*reparsed == *raw);

    auto from_j = scene_from_json(scene_to_json(*raw));
    STRATUM_EXPECT_TRUE(from_j.has_value());
    STRATUM_EXPECT_TRUE(*from_j == *raw);

    // Sequential v1 -> v2 migration preserves explicit ID & deterministically assigns missing IDs
    SceneDocument mig_a = *raw;
    auto rep_a = migrate_scene_document(mig_a);
    STRATUM_EXPECT_TRUE(rep_a.has_value());
    STRATUM_EXPECT_TRUE(rep_a->migrated);
    STRATUM_EXPECT_EQ(rep_a->from_version, 1u);
    STRATUM_EXPECT_EQ(rep_a->to_version, kCurrentSceneSchemaVersion);
    STRATUM_EXPECT_EQ(rep_a->assigned_entity_ids, 1u);
    STRATUM_EXPECT_EQ(mig_a.schema_version, kCurrentSceneSchemaVersion);
    STRATUM_EXPECT_EQ(mig_a.entities[0].id, explicit_id);
    STRATUM_EXPECT_TRUE(mig_a.entities[1].id.is_valid());
    STRATUM_EXPECT_NE(mig_a.entities[1].id, explicit_id);

    // load_stscene auto-migrates deterministically to identical IDs every time
    auto loaded_1 = load_stscene(v1_path);
    auto loaded_2 = load_stscene(v1_path);
    STRATUM_EXPECT_TRUE(loaded_1.has_value() && loaded_2.has_value());
    STRATUM_EXPECT_EQ(loaded_1->schema_version, kCurrentSceneSchemaVersion);
    STRATUM_EXPECT_TRUE(*loaded_1 == mig_a);
    STRATUM_EXPECT_TRUE(*loaded_1 == *loaded_2);

    // Format v2 -> parse v2 preserves version: 2 and EntityIds losslessly
    const std::string v2_text = format_stscene(*loaded_1);
    STRATUM_EXPECT_TRUE(v2_text.find("version: 2") != std::string::npos);
    auto v2_reparsed = parse_stscene(v2_text);
    STRATUM_EXPECT_TRUE(v2_reparsed.has_value());
    STRATUM_EXPECT_TRUE(*v2_reparsed == *loaded_1);

    // Future schema versions MUST be rejected with ErrorCode::Unsupported
    const std::string future_src = R"stscene(
scene "FutureScene" {
  version: 99
  entity "E" { mesh: "proc://cube" }
}
)stscene";
    auto fut_parse = parse_stscene(future_src);
    STRATUM_EXPECT_FALSE(fut_parse.has_value());
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(fut_parse.error().code),
                      static_cast<uint32_t>(ErrorCode::Unsupported));

    SceneDocument future_doc{};
    future_doc.schema_version = kCurrentSceneSchemaVersion + 1u;
    future_doc.name = "TooNew";
    auto fut_mig = migrate_scene_document(future_doc);
    STRATUM_EXPECT_FALSE(fut_mig.has_value());
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(fut_mig.error().code),
                      static_cast<uint32_t>(ErrorCode::Unsupported));

    auto fut_val = validate_scene(future_doc);
    STRATUM_EXPECT_FALSE(fut_val.has_value());
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(fut_val.error().code),
                      static_cast<uint32_t>(ErrorCode::Unsupported));

    JsonValue fut_json = scene_to_json(*loaded_1);
    fut_json.set("version", 42u);
    auto fut_from_j = scene_from_json(fut_json);
    STRATUM_EXPECT_FALSE(fut_from_j.has_value());
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(fut_from_j.error().code),
                      static_cast<uint32_t>(ErrorCode::Unsupported));

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_persistent_entity_id_survives_rename_and_reparent) {
    {
        SceneDocument doc{};
        doc.name = "RenameSurvive";
        doc.cameras.push_back(SceneCamera{});
        doc.lights.push_back(SceneLight{});

        const EntityId hero_id = EntityId::generate();
        const EntityId squad_id = EntityId::generate();
        const EntityId other_id = EntityId::generate();

        SceneEntity hero{};
        hero.id = hero_id;
        hero.name = "Hero";
        hero.pos = {1.0f, 2.0f, 3.0f};
        hero.mesh = "proc://cube";

        SceneEntity squad{};
        squad.id = squad_id;
        squad.name = "Squad";
        squad.pos = {10.0f, 0.0f, 0.0f};
        squad.mesh = "proc://sphere";

        SceneEntity other{};
        other.id = other_id;
        other.name = "Temporary";
        other.mesh = "proc://cylinder";

        doc.entities = {hero, squad, other};

        ecs::World world;
        assets::AssetRegistry assets;
        auto map_res = instantiate_scene(doc, world, assets);
        STRATUM_EXPECT_TRUE(map_res.has_value());
        EntityMap emap = std::move(*map_res);

        const ecs::Entity orig_hero_ent = emap.entities.at("Hero");
        const ecs::Entity orig_squad_ent = emap.entities.at("Squad");
        const ecs::Entity orig_other_ent = emap.entities.at("Temporary");
        STRATUM_EXPECT_EQ(emap.by_id.at(hero_id), orig_hero_ent);
        STRATUM_EXPECT_EQ(emap.by_id.at(squad_id), orig_squad_ent);

        const auto* pid = world.get<ecs::PersistentIdComponent>(orig_hero_ent);
        STRATUM_EXPECT_TRUE(pid != nullptr);
        STRATUM_EXPECT_EQ(pid->hi, hero_id.hi);
        STRATUM_EXPECT_EQ(pid->lo, hero_id.lo);

        // Rename Hero -> Champion AND reparent under Squad; reuse old name "Hero" for a brand-new
        // entity with a NEW EntityId; remove "Temporary".
        SceneDocument next_doc = doc;
        next_doc.entities.clear();

        SceneEntity renamed_hero = hero;
        renamed_hero.name = "Champion";
        renamed_hero.parent = "Squad";
        renamed_hero.pos = {2.0f, 0.0f, 0.0f};

        SceneEntity brand_new_hero{};
        brand_new_hero.id = EntityId::generate();
        brand_new_hero.name = "Hero";
        brand_new_hero.mesh = "proc://capsule";

        next_doc.entities = {squad, renamed_hero, brand_new_hero};

        auto staged = StagedScene::stage_document(next_doc, assets);
        STRATUM_EXPECT_TRUE(staged.has_value());
        STRATUM_EXPECT_TRUE(staged->commit_reconcile(doc, world, emap).has_value());

        // Champion MUST retain the EXACT original ecs::Entity handle (index + generation)!
        STRATUM_EXPECT_EQ(emap.entities.at("Champion"), orig_hero_ent);
        STRATUM_EXPECT_EQ(emap.by_id.at(hero_id), orig_hero_ent);
        STRATUM_EXPECT_TRUE(world.is_alive(orig_hero_ent));
        STRATUM_EXPECT_EQ(std::string(world.get<ecs::NameComponent>(orig_hero_ent)->view()),
                          std::string("Champion"));
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(orig_hero_ent)->parent, orig_squad_ent);
        // World matrix reflects Squad(10,0,0) + Champion local(2,0,0) = (12,0,0)
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(orig_hero_ent)->world_matrix.cols[3].x,
                            12.0f, 1e-4f);

        // Brand-new entity reusing old name "Hero" MUST get a fresh handle (not steal Champion's!)
        STRATUM_EXPECT_NE(emap.entities.at("Hero"), orig_hero_ent);
        STRATUM_EXPECT_EQ(emap.by_id.at(brand_new_hero.id), emap.entities.at("Hero"));
        // Removed entity MUST be destroyed
        STRATUM_EXPECT_FALSE(world.is_alive(orig_other_ent));
        STRATUM_EXPECT_FALSE(emap.by_id.contains(other_id));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_prefab_nested_variants_100_instances_propagation_and_overrides) {
    TempDir tmp("rank6_100inst");
    const fs::path prefabs_dir = tmp.path / "prefabs";
    const fs::path assets_dir = tmp.path / "assets";
    const fs::path scenes_dir = tmp.path / "scenes";
    write_ppm(assets_dir / "armor.ppm", 180, 195, 220);
    write_text(assets_dir / "patrol.stscript", "on_update { add_pos(0.0, 0.0, 0.0) }\n");

    const fs::path shield_path = prefabs_dir / "Shield.stprefab";
    const fs::path base_path = prefabs_dir / "BaseEnemy.stprefab";
    const fs::path armored_path = prefabs_dir / "ArmoredEnemy.stprefab";
    const fs::path scene_path = scenes_dir / "battlefield.stscene";

    write_text(shield_path, R"stprefab(
prefab "Shield" {
  version: 2
  entity "ShieldBody" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    material: { albedo: [0.3, 0.5, 0.8], roughness: 0.35, metallic: 0.7 }
    physics: { body: kinematic, mass: 0.0, shape: box, half_extents: [0.2, 0.4, 0.1] }
  }
}
)stprefab");

    write_text(base_path, R"stprefab(
prefab "BaseEnemy" {
  version: 2
  entity "Root" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.8, 0.2, 0.2], roughness: 0.5, metallic: 0.1, albedo_tex: "../assets/armor.ppm" }
    physics: { body: dynamic, mass: 2.0, shape: capsule, radius: 0.4, half_height: 0.6 }
    script: { uri: "../assets/patrol.stscript", kind: "vm", enabled: true }
  }
  entity "Weapon" {
    parent: "Root"
    pos: [0.6, 0.8, 0.0]
    scale: [0.2, 1.0, 0.2]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.2, 0.25], roughness: 0.4, metallic: 0.8 }
  }
  prefab_instance "Shield" {
    prefab: "Shield.stprefab"
    parent: "Root"
    pos: [-0.6, 0.6, 0.2]
  }
}
)stprefab");

    write_text(armored_path, R"stprefab(
prefab "ArmoredEnemy" {
  version: 2
  base: "BaseEnemy.stprefab"
  override { target: "Root", field: "material.metallic", value: 0.85 }
  entity "Helmet" {
    parent: "Root"
    pos: [0.0, 1.2, 0.0]
    scale: [0.45, 0.45, 0.45]
    mesh: "proc://sphere"
    material: { albedo: [0.75, 0.78, 0.82], roughness: 0.25, metallic: 0.9 }
  }
}
)stprefab");

    // Verify lossless .stprefab DSL & JSON roundtrip on ArmoredEnemy
    {
        auto loaded_p = load_stprefab(armored_path);
        STRATUM_EXPECT_TRUE(loaded_p.has_value());
        STRATUM_EXPECT_EQ(loaded_p->base_uri, std::string("BaseEnemy.stprefab"));
        STRATUM_EXPECT_EQ(loaded_p->base_overrides.size(), 1u);

        auto reparsed_p = parse_stprefab(format_stprefab(*loaded_p));
        STRATUM_EXPECT_TRUE(reparsed_p.has_value());
        STRATUM_EXPECT_TRUE(*reparsed_p == *loaded_p);

        auto from_j = prefab_from_json(prefab_to_json(*loaded_p));
        STRATUM_EXPECT_TRUE(from_j.has_value());
        STRATUM_EXPECT_TRUE(*from_j == *loaded_p);
    }

    // Build a scene with 100 instances of ArmoredEnemy with diverse per-instance overrides
    SceneDocument doc{};
    doc.schema_version = kCurrentSceneSchemaVersion;
    doc.name = "Battlefield100";
    doc.cameras.push_back(SceneCamera{});
    doc.lights.push_back(SceneLight{});

    for (uint32_t i = 0; i < 100; ++i) {
        ScenePrefabInstance inst{};
        inst.instance_id = EntityId::from_path("battlefield.inst", std::format("Enemy_{:03}", i));
        inst.name = std::format("Enemy_{:03}", i);
        inst.prefab_uri = "../prefabs/ArmoredEnemy.stprefab";
        inst.pos = {static_cast<float>(i % 10) * 3.0f, 0.0f, static_cast<float>(i / 10) * 3.0f};

        if (i % 2 == 0) {
            PrefabOverride ov{};
            ov.target_path = "Root";
            ov.field_path = "material.albedo";
            JsonValue arr = JsonValue::make_array();
            arr.push_back(0.1 + 0.005 * static_cast<double>(i));
            arr.push_back(0.9);
            arr.push_back(0.2);
            arr.push_back(1.0);
            ov.value = std::move(arr);
            inst.overrides.push_back(std::move(ov));
        }
        if (i % 5 == 0) {
            PrefabOverride ov_pos{};
            ov_pos.target_path = "Weapon";
            ov_pos.field_path = "pos";
            JsonValue p = JsonValue::make_array();
            p.push_back(1.25);
            p.push_back(1.5);
            p.push_back(0.0);
            ov_pos.value = std::move(p);
            inst.overrides.push_back(std::move(ov_pos));

            PrefabOverride ov_rm{};
            ov_rm.target_path = "Shield";
            ov_rm.field_path = "physics";
            ov_rm.remove_component = true;
            inst.overrides.push_back(std::move(ov_rm));
        }
        if (i % 10 == 0) {
            PrefabOverride ov_mass{};
            ov_mass.target_path = "Root";
            ov_mass.field_path = "physics.mass";
            ov_mass.value = JsonValue(8.5);
            inst.overrides.push_back(std::move(ov_mass));
        }
        doc.prefab_instances.push_back(std::move(inst));
    }

    STRATUM_EXPECT_TRUE(save_stscene(scene_path, doc).has_value());
    auto reloaded_scene = load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(reloaded_scene.has_value());
    STRATUM_EXPECT_TRUE(*reloaded_scene == doc);

    {
        ecs::World world;
        assets::AssetRegistry assets;
        auto staged = StagedScene::stage_document(doc, assets, scenes_dir, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        // 100 instances * 4 entities each (Root, Weapon, Shield, Helmet) = 400 entities
        STRATUM_EXPECT_EQ(staged->expanded_document().entities.size(), 400u);
        STRATUM_EXPECT_EQ(staged->prefab_files().size(), 3u);

        auto map_res = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(map_res.has_value());
        EntityMap emap = std::move(*map_res);
        STRATUM_EXPECT_EQ(emap.entities.size(), 400u);
        STRATUM_EXPECT_EQ(emap.by_id.size(), 400u);

        // Save all 400 live handles + persistent IDs before editing BaseEnemy.stprefab
        std::unordered_map<std::string, ecs::Entity> handles_before = emap.entities;
        std::unordered_map<std::string, EntityId> ids_before;
        for (const auto& [eid, ent] : emap.by_id) {
            ids_before.emplace(std::string(world.get<ecs::NameComponent>(ent)->view()), eid);
        }

        // Verify initial variant & per-instance overrides
        const ecs::Entity e0 = emap.entities.at("Enemy_000");
        const ecs::Entity e1 = emap.entities.at("Enemy_001");
        const ecs::Entity e0_shield = emap.entities.at("Enemy_000/Shield");
        const ecs::Entity e1_shield = emap.entities.at("Enemy_001/Shield");
        STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(e0)->metallic, 0.85f, 1e-5f);
        STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(e0)->roughness, 0.5f, 1e-5f);
        STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(e0)->base_color.y, 0.9f, 1e-5f); // even override
        STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(e1)->base_color.x, 0.8f, 1e-5f); // base default
        STRATUM_EXPECT_NEAR(world.get<ecs::RigidBodyDescComponent>(e0)->mass, 8.5f, 1e-5f);    // i%10 override
        STRATUM_EXPECT_NEAR(world.get<ecs::RigidBodyDescComponent>(e1)->mass, 2.0f, 1e-5f);    // base default
        STRATUM_EXPECT_FALSE(world.has<ecs::RigidBodyDescComponent>(e0_shield));               // i%5 remove_component
        STRATUM_EXPECT_TRUE(world.has<ecs::RigidBodyDescComponent>(e1_shield));                // base shield has physics

        // EDIT BaseEnemy.stprefab: update roughness (0.5 -> 0.18), Weapon scale -> [0.4, 1.8, 0.4],
        // and add a brand-new child entity "Backpack"!
        write_text(base_path, R"stprefab(
prefab "BaseEnemy" {
  version: 2
  entity "Root" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.8, 0.2, 0.2], roughness: 0.18, metallic: 0.1, albedo_tex: "../assets/armor.ppm" }
    physics: { body: dynamic, mass: 2.0, shape: capsule, radius: 0.4, half_height: 0.6 }
    script: { uri: "../assets/patrol.stscript", kind: "vm", enabled: true }
  }
  entity "Weapon" {
    parent: "Root"
    pos: [0.6, 0.8, 0.0]
    scale: [0.4, 1.8, 0.4]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.2, 0.25], roughness: 0.4, metallic: 0.8 }
  }
  entity "Backpack" {
    parent: "Root"
    pos: [0.0, 0.7, -0.45]
    scale: [0.35, 0.45, 0.2]
    mesh: "proc://cube"
  }
  prefab_instance "Shield" {
    prefab: "Shield.stprefab"
    parent: "Root"
    pos: [-0.6, 0.6, 0.2]
  }
}
)stprefab");

        // Re-stage & reconcile scene -> ALL 100 instances update in place preserving handles & overrides!
        auto staged2 = StagedScene::stage_document(doc, assets, scenes_dir, true);
        STRATUM_EXPECT_TRUE(staged2.has_value());
        STRATUM_EXPECT_EQ(staged2->expanded_document().entities.size(), 500u); // +100 Backpacks!
        STRATUM_EXPECT_TRUE(staged2->commit_reconcile(doc, world, emap).has_value());
        STRATUM_EXPECT_EQ(emap.entities.size(), 500u);
        STRATUM_EXPECT_EQ(emap.by_id.size(), 500u);

        // Verify ALL 400 original entities kept EXACT live ecs::Entity handles AND exact EntityIds!
        for (const auto& [name, orig_ent] : handles_before) {
            STRATUM_EXPECT_EQ(emap.entities.at(name), orig_ent);
            const auto* cur_pid = world.get<ecs::PersistentIdComponent>(orig_ent);
            STRATUM_EXPECT_TRUE(cur_pid != nullptr);
            const EntityId expected_id = ids_before.at(name);
            STRATUM_EXPECT_EQ(cur_pid->hi, expected_id.hi);
            STRATUM_EXPECT_EQ(cur_pid->lo, expected_id.lo);
        }

        // Verify propagation + override preservation across ALL 100 instances!
        for (uint32_t i = 0; i < 100; ++i) {
            const std::string root_n = std::format("Enemy_{:03}", i);
            const std::string weap_n = root_n + "/Weapon";
            const std::string shld_n = root_n + "/Shield";
            const std::string pack_n = root_n + "/Backpack";

            const ecs::Entity re = emap.entities.at(root_n);
            const ecs::Entity we = emap.entities.at(weap_n);
            const ecs::Entity se = emap.entities.at(shld_n);
            const ecs::Entity pe = emap.entities.at(pack_n);

            // Propagated from edited BaseEnemy.stprefab:
            STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(re)->roughness, 0.18f, 1e-5f);
            STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(re)->metallic, 0.85f, 1e-5f); // variant override preserved!
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(we)->scale.y, 1.8f, 1e-5f);
            STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(pe)->parent, re);

            // Per-instance overrides preserved:
            if (i % 2 == 0) {
                STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(re)->base_color.y, 0.9f, 1e-5f);
            } else {
                STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(re)->base_color.x, 0.8f, 1e-5f);
            }
            if (i % 5 == 0) {
                STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(we)->position.x, 1.25f, 1e-5f);
                STRATUM_EXPECT_FALSE(world.has<ecs::RigidBodyDescComponent>(se));
            } else {
                STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(we)->position.x, 0.6f, 1e-5f);
                STRATUM_EXPECT_TRUE(world.has<ecs::RigidBodyDescComponent>(se));
            }
            if (i % 10 == 0) {
                STRATUM_EXPECT_NEAR(world.get<ecs::RigidBodyDescComponent>(re)->mass, 8.5f, 1e-5f);
            } else {
                STRATUM_EXPECT_NEAR(world.get<ecs::RigidBodyDescComponent>(re)->mass, 2.0f, 1e-5f);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_prefab_cycles_depth_limit_and_atomic_rollback) {
    TempDir tmp("rank6_cycles");

    // 1. Direct self-inheritance cycle
    write_text(tmp.path / "self.stprefab", R"stprefab(
prefab "Self" { version: 2, base: "self.stprefab", entity "A" { mesh: "proc://cube" } }
)stprefab");
    {
        auto r = flatten_prefab(tmp.path / "self.stprefab");
        STRATUM_EXPECT_FALSE(r.has_value());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(r.error().code),
                          static_cast<uint32_t>(ErrorCode::ValidationError));
    }

    // 2. Mutual nested prefab cycle (A -> B -> A)
    write_text(tmp.path / "cyc_a.stprefab", R"stprefab(
prefab "CycA" { version: 2, entity "R" { mesh: "proc://cube" }, prefab_instance "B" { prefab: "cyc_b.stprefab", parent: "R" } }
)stprefab");
    write_text(tmp.path / "cyc_b.stprefab", R"stprefab(
prefab "CycB" { version: 2, entity "R" { mesh: "proc://cube" }, prefab_instance "A" { prefab: "cyc_a.stprefab", parent: "R" } }
)stprefab");
    {
        auto r = flatten_prefab(tmp.path / "cyc_a.stprefab");
        STRATUM_EXPECT_FALSE(r.has_value());
        STRATUM_EXPECT_TRUE(r.error().message.find("cycle") != std::string::npos);
    }

    // 3. Nesting depth exceeding kMaxPrefabDepth (16)
    for (uint32_t d = 0; d <= kMaxPrefabDepth + 2u; ++d) {
        std::string txt;
        if (d == kMaxPrefabDepth + 2u) {
            txt = std::format("prefab \"D{}\" {{ version: 2, entity \"Leaf\" {{ mesh: \"proc://cube\" }} }}\n", d);
        } else {
            txt = std::format(
                "prefab \"D{0}\" {{ version: 2, entity \"N\" {{ mesh: \"proc://cube\" }}, "
                "prefab_instance \"Child\" {{ prefab: \"d_{1}.stprefab\", parent: \"N\" }} }}\n",
                d, d + 1u);
        }
        write_text(tmp.path / std::format("d_{}.stprefab", d), txt);
    }
    {
        auto r = flatten_prefab(tmp.path / "d_0.stprefab");
        STRATUM_EXPECT_FALSE(r.has_value());
        STRATUM_EXPECT_TRUE(r.error().message.find("depth") != std::string::npos);
    }

    // 4. Atomic rollback when prefab references a missing asset or missing nested prefab
    write_ppm(tmp.path / "good.ppm", 200, 100, 50);
    write_text(tmp.path / "broken_asset.stprefab", R"stprefab(
prefab "BrokenAsset" {
  version: 2
  entity "Good" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], albedo_tex: "good.ppm" }
  }
  entity "Bad" {
    parent: "Good"
    mesh: "missing_mesh_404.obj"
  }
}
)stprefab");

    {
        ecs::World world;
        assets::AssetRegistry assets;
        auto pre_mesh = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(pre_mesh.has_value());
        const ecs::Entity existing = world.create_entity();
        const uint64_t bytes_before = assets.tracked_bytes();

        SceneDocument bad_scene{};
        bad_scene.name = "BadPrefabScene";
        ScenePrefabInstance pi{};
        pi.name = "BrokenInst";
        pi.prefab_uri = "broken_asset.stprefab";
        bad_scene.prefab_instances.push_back(pi);

        auto staged = StagedScene::stage_document(bad_scene, assets, tmp.path, true);
        STRATUM_EXPECT_FALSE(staged.has_value());
        STRATUM_EXPECT_EQ(world.alive_count(), 1u);
        STRATUM_EXPECT_TRUE(world.is_alive(existing));
        STRATUM_EXPECT_EQ(assets.mesh_count(), 1u);
        STRATUM_EXPECT_EQ(assets.texture_count(), 0u);
        STRATUM_EXPECT_EQ(assets.tracked_bytes(), bytes_before);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_asset_database_relocatable_build_and_undo_prefab_commands) {
    TempDir tmp("rank6_build_undo");
    const fs::path proj = tmp.path / "proj";
    const fs::path dist = tmp.path / "dist";
    const fs::path moved = tmp.path / "moved_dist";

    write_ppm(proj / "assets" / "hull.ppm", 210, 70, 45);
    write_ppm(proj / "assets" / "override_tex.ppm", 45, 210, 90);
    write_text(proj / "assets" / "spin.stscript", "on_update { add_pos(0.0, 0.0, 0.0) }\n");

    write_text(proj / "prefabs" / "Pod.stprefab", R"stprefab(
prefab "Pod" {
  version: 2
  entity "PodMesh" {
    mesh: "proc://sphere"
    material: { albedo: [0.3, 0.8, 0.9], roughness: 0.3, metallic: 0.5 }
  }
}
)stprefab");

    write_text(proj / "prefabs" / "BaseShip.stprefab", R"stprefab(
prefab "BaseShip" {
  version: 2
  entity "Hull" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1], roughness: 0.4, metallic: 0.2, albedo_tex: "../assets/hull.ppm" }
    script: { uri: "../assets/spin.stscript", kind: "vm", enabled: true }
  }
  prefab_instance "LeftPod" {
    prefab: "Pod.stprefab"
    parent: "Hull"
    pos: [-1.5, 0, 0]
  }
}
)stprefab");

    write_text(proj / "prefabs" / "HeavyShip.stprefab", R"stprefab(
prefab "HeavyShip" {
  version: 2
  base: "BaseShip.stprefab"
  override { target: "Hull", field: "scale", value: [2, 1, 3] }
}
)stprefab");

    const fs::path scene_path = proj / "scenes" / "fleet.stscene";
    write_text(scene_path, R"stscene(
scene "FleetScene" {
  version: 2
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.12, 0.14] }
  camera "MainCam" { pos: [0, 5, 12], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  prefab_instance "Flagship" {
    prefab: "../prefabs/HeavyShip.stprefab"
    pos: [0, 1, 0]
    override { target: "Hull", field: "material.albedo_tex", value: "../assets/override_tex.ppm" }
  }
}
)stscene");

    // 1. AssetDatabase discovers AssetType::Prefab and builds full transitive dependency graph
    {
        assets::AssetDatabase db;
        db.set_scene_dependency_extractor([](const fs::path& sp) { return extract_scene_dependencies(sp); });
        db.set_prefab_dependency_extractor([](const fs::path& pp) { return extract_prefab_dependencies(pp); });
        STRATUM_EXPECT_TRUE(db.scan(proj, true).has_value());

        const auto* scene_rec = db.find_by_path(scene_path);
        const auto* heavy_rec = db.find_by_path(proj / "prefabs" / "HeavyShip.stprefab");
        const auto* base_rec = db.find_by_path(proj / "prefabs" / "BaseShip.stprefab");
        const auto* pod_rec = db.find_by_path(proj / "prefabs" / "Pod.stprefab");
        const auto* hull_tex = db.find_by_path(proj / "assets" / "hull.ppm");
        const auto* ov_tex = db.find_by_path(proj / "assets" / "override_tex.ppm");
        const auto* spin_sc = db.find_by_path(proj / "assets" / "spin.stscript");
        STRATUM_EXPECT_TRUE(scene_rec && heavy_rec && base_rec && pod_rec && hull_tex && ov_tex && spin_sc);
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(heavy_rec->type), static_cast<uint8_t>(assets::AssetType::Prefab));

        const auto tdeps = db.dependencies_of(scene_rec->uuid, true);
        std::unordered_set<assets::AssetUuid> dep_set(tdeps.begin(), tdeps.end());
        STRATUM_EXPECT_TRUE(dep_set.contains(heavy_rec->uuid));
        STRATUM_EXPECT_TRUE(dep_set.contains(base_rec->uuid));
        STRATUM_EXPECT_TRUE(dep_set.contains(pod_rec->uuid));
        STRATUM_EXPECT_TRUE(dep_set.contains(hull_tex->uuid));
        STRATUM_EXPECT_TRUE(dep_set.contains(ov_tex->uuid));
        STRATUM_EXPECT_TRUE(dep_set.contains(spin_sc->uuid));

        const auto rev = db.dependents_of(pod_rec->uuid, true);
        std::unordered_set<assets::AssetUuid> rev_set(rev.begin(), rev.end());
        STRATUM_EXPECT_TRUE(rev_set.contains(base_rec->uuid));
        STRATUM_EXPECT_TRUE(rev_set.contains(heavy_rec->uuid));
        STRATUM_EXPECT_TRUE(rev_set.contains(scene_rec->uuid));
    }

    // 2. Capture exact EntityIds from source scene BEFORE packaging
    std::unordered_map<std::string, EntityId> src_ids;
    {
        auto src_doc = load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(src_doc.has_value());
        auto resolved = resolve_scene_prefabs(*src_doc, scene_path.parent_path());
        STRATUM_EXPECT_TRUE(resolved.has_value());
        for (const SceneEntity& e : resolved->expanded_doc.entities) {
            src_ids.emplace(e.name, e.id);
        }
        STRATUM_EXPECT_EQ(src_ids.size(), 2u); // Flagship + Flagship/LeftPod
    }

    // 3. Package via cmd_build, relocate bundle, DELETE entire original project dir -> IDs & assets survive!
    cli::BuildOptions bopts{};
    bopts.out_dir = dist;
    STRATUM_EXPECT_TRUE(cli::cmd_build(scene_path, bopts).has_value());
    {
        std::error_code ec;
        fs::rename(dist, moved, ec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(ec));
        fs::remove_all(proj, ec);
        STRATUM_EXPECT_FALSE(fs::exists(proj));
    }

    // Verify packed main.stscene preserved prefab_instances & identical derived EntityIds!
    {
        const fs::path packed_scene = moved / "main.stscene";
        auto packed_doc = load_stscene(packed_scene);
        STRATUM_EXPECT_TRUE(packed_doc.has_value());
        STRATUM_EXPECT_EQ(packed_doc->schema_version, kCurrentSceneSchemaVersion);
        STRATUM_EXPECT_EQ(packed_doc->prefab_instances.size(), 1u);

        ecs::World world;
        assets::AssetRegistry assets;
        auto staged = StagedScene::stage_document(*packed_doc, assets, moved, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        STRATUM_EXPECT_EQ(staged->prefab_files().size(), 3u);
        auto emap = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);

        for (const auto& [name, expected_id] : src_ids) {
            STRATUM_EXPECT_TRUE(emap->by_id.contains(expected_id));
            STRATUM_EXPECT_EQ(emap->by_id.at(expected_id), emap->entities.at(name));
        }

        // Verify override texture from packed bundle loaded properly (green [45, 210, 90]!)
        const ecs::Entity flagship = emap->entities.at("Flagship");
        const uint64_t tid = world.get<ecs::MaterialComponent>(flagship)->albedo_tex_id;
        STRATUM_EXPECT_NE(tid, 0ULL);
        const auto* td = assets.get_texture(tid);
        STRATUM_EXPECT_TRUE(td != nullptr);
        if (td && td->rgba8.size() >= 4) {
            STRATUM_EXPECT_EQ(td->rgba8[1], 210u);
        }

        // 4. Pure-CPU UndoStack test for AddPrefabInstance / ModifyPrefabInstance / DeletePrefabInstances
        SceneDocument work_doc = *packed_doc;
        const SceneDocument init_doc = work_doc;
        std::vector<std::string> sel;
        editor::EditorCommandContext ctx{};
        ctx.doc = &work_doc;
        ctx.world = &world;
        ctx.assets = &assets;
        ctx.entity_map = &(*emap);
        ctx.base_dir = moved;
        ctx.selected_names = &sel;

        editor::UndoStack stack;

        ScenePrefabInstance wingman{};
        wingman.name = "Wingman";
        wingman.prefab_uri = packed_doc->prefab_instances[0].prefab_uri;
        wingman.pos = {5.0f, 1.0f, 0.0f};
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::AddPrefabInstanceCommand>(wingman), ctx).has_value());
        STRATUM_EXPECT_EQ(work_doc.prefab_instances.size(), 2u);
        STRATUM_EXPECT_EQ(emap->entities.size(), 4u);

        ScenePrefabInstance modified = work_doc.prefab_instances[1];
        PrefabOverride ov{};
        ov.target_path = "Hull";
        ov.field_path = "material.roughness";
        ov.value = JsonValue(0.92);
        modified.overrides.push_back(ov);
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::ModifyPrefabInstanceCommand>(
                "Wingman", work_doc.prefab_instances[1], modified, "Override Wingman"), ctx).has_value());
        STRATUM_EXPECT_NEAR(world.get<ecs::MaterialComponent>(emap->entities.at("Wingman"))->roughness, 0.92f, 1e-5f);

        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::DeletePrefabInstancesCommand>(std::vector<std::string>{"Wingman"}), ctx).has_value());
        STRATUM_EXPECT_EQ(work_doc.prefab_instances.size(), 1u);
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);

        const SceneDocument final_doc = work_doc;
        while (stack.can_undo()) {
            STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        }
        STRATUM_EXPECT_TRUE(work_doc == init_doc);
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);

        while (stack.can_redo()) {
            STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        }
        STRATUM_EXPECT_TRUE(work_doc == final_doc);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_verifier_regressions_id_steal_variant_rename_and_parent_delete) {
    TempDir tmp("rank6_vreg");

    // Regression #2: Reconciling entity "Boss" (ID_OLD) -> brand-new entity "Boss" (ID_NEW != ID_OLD)
    // MUST NOT recycle ID_OLD's ecs::Entity handle via Pass 2 name fallback!
    {
        SceneDocument doc{};
        doc.name = "NoHandleSteal";
        const EntityId old_id = EntityId::generate();
        const EntityId new_id = EntityId::generate();

        SceneEntity boss_old{};
        boss_old.id = old_id;
        boss_old.name = "Boss";
        boss_old.mesh = "proc://cube";
        doc.entities.push_back(boss_old);

        ecs::World world;
        assets::AssetRegistry assets;
        auto emap_res = instantiate_scene(doc, world, assets);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        EntityMap emap = std::move(*emap_res);
        const ecs::Entity orig_handle = emap.entities.at("Boss");

        SceneDocument next_doc = doc;
        next_doc.entities[0].id = new_id;
        auto staged = StagedScene::stage_document(next_doc, assets);
        STRATUM_EXPECT_TRUE(staged.has_value());
        STRATUM_EXPECT_TRUE(staged->commit_reconcile(doc, world, emap).has_value());

        const ecs::Entity new_handle = emap.entities.at("Boss");
        STRATUM_EXPECT_NE(new_handle, orig_handle);
        STRATUM_EXPECT_FALSE(world.is_alive(orig_handle));
        STRATUM_EXPECT_EQ(emap.by_id.at(new_id), new_handle);
        STRATUM_EXPECT_FALSE(emap.by_id.contains(old_id));
    }

    // Regression #3: Variant child `name` override ("Weapon" -> "Claymore") stays scoped across
    // multiple instances ("Knight_0/Claymore", "Knight_1/Claymore") without colliding!
    write_text(tmp.path / "BaseKnight.stprefab", R"stprefab(
prefab "BaseKnight" {
  version: 2
  entity "Body" { mesh: "proc://capsule" }
  entity "Weapon" { parent: "Body", pos: [0.5, 0.5, 0], mesh: "proc://cube" }
  entity "Gem" { parent: "Weapon", pos: [0, 0.2, 0], mesh: "proc://sphere" }
}
)stprefab");
    write_text(tmp.path / "ClaymoreKnight.stprefab", R"stprefab(
prefab "ClaymoreKnight" {
  version: 2
  base: "BaseKnight.stprefab"
  override { target: "Weapon", field: "name", value: "Claymore" }
}
)stprefab");
    {
        SceneDocument sdoc{};
        sdoc.name = "TwoKnights";
        for (int i = 0; i < 2; ++i) {
            ScenePrefabInstance pi{};
            pi.name = std::format("Knight_{}", i);
            pi.prefab_uri = "ClaymoreKnight.stprefab";
            pi.pos = {static_cast<float>(i * 3), 0.0f, 0.0f};
            sdoc.prefab_instances.push_back(std::move(pi));
        }
        auto resolved = resolve_scene_prefabs(sdoc, tmp.path);
        STRATUM_EXPECT_TRUE(resolved.has_value());
        STRATUM_EXPECT_EQ(resolved->expanded_doc.entities.size(), 6u);
        std::unordered_set<std::string> names;
        for (const SceneEntity& e : resolved->expanded_doc.entities) {
            names.insert(e.name);
        }
        STRATUM_EXPECT_TRUE(names.contains("Knight_0"));
        STRATUM_EXPECT_TRUE(names.contains("Knight_0/Claymore"));
        STRATUM_EXPECT_TRUE(names.contains("Knight_0/Gem"));
        STRATUM_EXPECT_TRUE(names.contains("Knight_1"));
        STRATUM_EXPECT_TRUE(names.contains("Knight_1/Claymore"));
        STRATUM_EXPECT_TRUE(names.contains("Knight_1/Gem"));
        // Verify Gem's parent remapped cleanly to Knight_0/Claymore & Knight_1/Claymore!
        for (const SceneEntity& e : resolved->expanded_doc.entities) {
            if (e.name == "Knight_0/Gem") STRATUM_EXPECT_EQ(e.parent, std::string("Knight_0/Claymore"));
            if (e.name == "Knight_1/Gem") STRATUM_EXPECT_EQ(e.parent, std::string("Knight_1/Claymore"));
        }
    }

    // Regression #4: DeleteEntitiesCommand (and AddEntityCommand::undo) cleanly unparent/restore
    // child ScenePrefabInstances, and would_create_hierarchy_cycle includes prefab_instances!
    {
        SceneDocument sdoc{};
        sdoc.name = "SquadDelete";
        SceneEntity leader{};
        leader.id = EntityId::generate();
        leader.name = "SquadLeader";
        leader.mesh = "proc://cube";
        sdoc.entities.push_back(leader);

        ScenePrefabInstance soldier{};
        soldier.instance_id = EntityId::generate();
        soldier.name = "Soldier_1";
        soldier.prefab_uri = "BaseKnight.stprefab";
        soldier.parent = "SquadLeader";
        sdoc.prefab_instances.push_back(soldier);

        STRATUM_EXPECT_TRUE(editor::would_create_hierarchy_cycle(sdoc, "SquadLeader", "Soldier_1"));

        const SceneDocument snap = sdoc;
        ecs::World world;
        assets::AssetRegistry assets;
        auto staged = StagedScene::stage_document(sdoc, assets, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        auto emap_res = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        EntityMap emap = std::move(*emap_res);

        std::vector<std::string> sel = {"SquadLeader"};
        editor::EditorCommandContext ctx{};
        ctx.doc = &sdoc;
        ctx.world = &world;
        ctx.assets = &assets;
        ctx.entity_map = &emap;
        ctx.base_dir = tmp.path;
        ctx.selected_names = &sel;

        editor::UndoStack stack;
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::DeleteEntitiesCommand>(std::vector<std::string>{"SquadLeader"}),
            ctx).has_value());
        STRATUM_EXPECT_EQ(sdoc.entities.size(), 0u);
        STRATUM_EXPECT_EQ(sdoc.prefab_instances.size(), 1u);
        STRATUM_EXPECT_EQ(sdoc.prefab_instances[0].parent, std::string(""));

        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_TRUE(sdoc == snap);
        STRATUM_EXPECT_EQ(sdoc.prefab_instances[0].parent, std::string("SquadLeader"));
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
