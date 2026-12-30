#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace stratum;
using namespace stratum::scene;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
        path = core::os_temp_dir() /
               ("stratum_save_test_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

SaveGameData make_rich_sample_save() {
    SaveGameData data{};
    std::memcpy(data.header.magic, kSaveMagic, 4u);
    data.header.version = kCurrentSaveVersion;
    data.header.scene_hash = 0xCAFEBABE12345678ULL;
    data.header.timestamp_unix = 1766700000ULL;

    data.meta.scene_uri = "scenes/citadel.stscene";
    data.meta.scene_schema_version = kCurrentSceneSchemaVersion;
    data.meta.sim_time = 12.5;
    data.meta.fixed_tick = 750ULL;
    data.meta.fixed_dt = 1.0 / 60.0;
    data.meta.time_scale = 1.0f;
    data.meta.clock_accumulator = 0.00425;
    data.meta.render_frame = 752ULL;
    data.meta.paused = false;
    data.meta.rng_seed = 0xDEADBEEFCAFE1234ULL;
    data.meta.gravity = Float3{0.0f, -9.81f, 0.0f};
    data.meta.has_streaming_source = true;
    data.meta.streaming_source_pos = Float3{-3.5f, 1.05f, 1.5f};
    data.meta.loaded_stream_cells = {GridCoord{-1, 0}, GridCoord{0, 0}, GridCoord{1, 0}};

    // All 5 SaveCustomBag value types (including full 64-bit integer extremes!)
    data.custom_bag.set_bool("checkpoint_reached", true);
    data.custom_bag.set_bool("boss_defeated", false);
    data.custom_bag.set_int("relic_score", 4250);
    data.custom_bag.set_int("int64_max", std::numeric_limits<int64_t>::max());
    data.custom_bag.set_int("int64_min", std::numeric_limits<int64_t>::min());
    data.custom_bag.set_double("hero_hp", 87.625);
    data.custom_bag.set_string("quest_note", "Citadel \"Gate\" -> Sector 4\nLine 2");
    data.custom_bag.set_vec3("respawn_pos", Vec3(-3.5f, 1.05f, 1.5f));

    const EntityId hero_id = EntityId::from_path("test.save", "Hero");
    const EntityId orb_id = EntityId::from_path("test.save", "RelicOrb");
    const EntityId despawned_id = EntityId::from_path("test.save", "BrokenCrate");

    SaveEntitySnapshot hero{};
    hero.id = hero_id;
    hero.name = "Hero";
    hero.spawned_dynamically = false;
    hero.has_mesh_renderer = true;
    hero.mesh_asset_id = 0x1122334455667788ULL;
    hero.visible = true;
    hero.cast_shadows = true;
    hero.transform = SaveTransformState{
        Float3{-1.25f, 1.05f, 1.5f},
        Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.75f).normalized(),
        Float3{1.0f, 1.0f, 1.0f}
    };
    hero.character_controller = SaveCharacterControllerState{
        .radius = 0.35f,
        .half_height = 0.55f,
        .max_slope_deg = 45.0f,
        .step_height = 0.35f,
        .skin_width = 0.02f,
        .collision_layer = 2u,
        .collision_mask = 1u,
        .velocity = Float3{2.4f, 0.0f, -0.3f},
        .ground_normal = Float3{0.0f, 1.0f, 0.0f},
        .grounded = true,
        .hit_ceiling = false,
        .hit_wall = false,
        .stepped_up = true
    };
    hero.skinned_mesh = SaveSkinnedState{
        .skeleton_asset_id = 0x9988776655443322ULL,
        .active_clip_index = 2u,
        .time_sec = 0.625f,
        .speed = 1.25f,
        .playing = true,
        .looping = true,
        .layers = {
            SaveAnimLayerState{0u, 2u, 0.625f, 1.0f, 1.0f, true, true, 0.0f, Float2{0.9f, -0.1f}, 0.42f},
            SaveAnimLayerState{1u, 4u, 0.15f, 1.0f, 0.95f, true, true, 0.5f, Float2{0.0f, 0.0f}, 0.0f}
        }
    };
    hero.audio_source = SaveAudioState{
        .clip_id = 0xABCD0001ULL,
        .volume = 0.8f,
        .pitch = 1.05f,
        .min_distance = 1.0f,
        .max_distance = 30.0f,
        .looping = true,
        .spatial = true,
        .playing = true,
        .streamed = false
    };
    hero.nav_agent = SaveNavAgentState{
        .radius = 0.35f,
        .height = 1.8f,
        .max_speed = 4.2f,
        .max_acceleration = 14.0f,
        .target = Float3{5.0f, 0.0f, -2.0f},
        .has_target = true,
        .enabled = true
    };
    hero.script = SaveScriptState{
        .script_id = fnv1a_64("hero_logic.stscript"),
        .script_uri = "hero_logic.stscript",
        .is_native_module = false,
        .enabled = true,
        .vm_initialized = true,
        .vm_vars = {
            SaveScriptVmVar{fnv1a_64("stamina"), 0u, 73.5f},
            SaveScriptVmVar{fnv1a_64("combo"), 1u, 4.0f}
        },
        .vm_registers = {73.5f, 4.0f, 1.5f},
        .native_state = {}
    };

    SaveEntitySnapshot orb{};
    orb.id = orb_id;
    orb.name = "RelicOrb";
    orb.parent_id = hero_id;
    orb.spawned_dynamically = true;
    orb.has_mesh_renderer = true;
    orb.mesh_asset_id = 0x554433221100AABBULL;
    orb.visible = true;
    orb.cast_shadows = true;
    orb.transform = SaveTransformState{
        Float3{1.5f, 2.25f, 1.5f},
        Quat::identity(),
        Float3{0.9f, 0.9f, 0.9f}
    };
    orb.rigid_body = SaveRigidBodyState{
        .type = ecs::BodyType::Dynamic,
        .mass = 1.5f,
        .restitution = 0.35f,
        .friction = 0.4f,
        .linear_damping = 0.05f,
        .angular_damping = 0.05f,
        .linear_velocity = Float3{1.8f, 2.2f, -0.6f},
        .angular_velocity = Float3{0.1f, -0.4f, 0.25f},
        .sleeping = false,
        .sleep_timer = 0.125f
    };
    orb.collider = SaveColliderState{
        .shape = ecs::ShapeType::Sphere,
        .half_extents = Float3{0.45f, 0.45f, 0.45f},
        .radius = 0.45f,
        .half_height = 0.0f,
        .plane_normal = Float3{0.0f, 1.0f, 0.0f},
        .plane_offset = 0.0f,
        .collision_layer = 1u,
        .collision_mask = 7u,
        .is_trigger = false,
        .enable_ccd = true
    };
    orb.particle_emitter = SaveParticleEmitterState{
        .seed = 303u,
        .max_particles = 96u,
        .spawn_rate = 28.0f,
        .burst_count = 12u,
        .burst_interval = 0.5f,
        .looping = true,
        .enabled = true
    };
    orb.script = SaveScriptState{
        .script_id = fnv1a_64("orb_native.so"),
        .script_uri = "orb_native.so",
        .is_native_module = true,
        .enabled = true,
        .vm_initialized = false,
        .vm_vars = {},
        .vm_registers = {},
        .native_state = {0x00u, 0x11u, 0x22u, 0xDEu, 0xADu, 0xBEu, 0xEFu, 0xFFu}
    };

    data.entities.push_back(std::move(hero));
    data.entities.push_back(std::move(orb));
    data.despawned_entities.push_back(despawned_id);

    SavePhysicsManifold man{};
    man.entity_a = hero_id;
    man.entity_b = orb_id;
    man.normal = Float3{0.0f, 1.0f, 0.0f};
    man.t1 = Float3{1.0f, 0.0f, 0.0f};
    man.t2 = Float3{0.0f, 0.0f, 1.0f};
    man.point_count = 1u;
    man.points[0] = SavePhysicsContactPoint{Float3{1.5f, 0.0f, 1.5f}, 42u, 14.5f, 0.25f, -0.125f};
    data.physics_manifolds.push_back(man);

    return data;
}

} // namespace

STRATUM_TEST(save_game_dual_format_lossless_roundtrip_and_custom_bag) {
    const uint64_t allocs_before = MemoryTracker::stats(MemoryTag::Scene).total_allocs;

    {
        SaveGameData src = make_rich_sample_save();
        SaveHeader bin_hdr{};
        auto bin_res = serialize_save_binary(src, &bin_hdr);
        STRATUM_EXPECT_TRUE(bin_res.has_value());
        if (!bin_res) return;

        STRATUM_EXPECT_EQ(bin_res->size(), kSaveHeaderBytes + static_cast<size_t>(bin_hdr.payload_bytes));
        STRATUM_EXPECT_EQ(std::memcmp(bin_hdr.magic, kSaveMagic, 4u), 0);
        STRATUM_EXPECT_EQ(bin_hdr.version, kCurrentSaveVersion);
        STRATUM_EXPECT_NE(bin_hdr.checksum_fnv1a64, 0ULL);

        SaveHeader json_hdr{};
        auto json_res = serialize_save_json(src, 2, &json_hdr);
        STRATUM_EXPECT_TRUE(json_res.has_value());
        if (!json_res) return;

        // Binary and JSON MUST share the exact same SaveHeader (payload_bytes & checksum_fnv1a64)!
        STRATUM_EXPECT_EQ(bin_hdr, json_hdr);

        auto from_bin = deserialize_save_binary(*bin_res);
        STRATUM_EXPECT_TRUE(from_bin.has_value());
        auto from_json = deserialize_save_json(*json_res);
        STRATUM_EXPECT_TRUE(from_json.has_value());
        if (!from_bin || !from_json) return;

        STRATUM_EXPECT_EQ(*from_bin, *from_json);
        STRATUM_EXPECT_EQ(from_bin->header, bin_hdr);
        STRATUM_EXPECT_EQ(from_json->header, json_hdr);

        // Verify all 5 SaveCustomBag types including 64-bit integer extremes
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_bool("checkpoint_reached"), std::optional<bool>(true));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_bool("boss_defeated"), std::optional<bool>(false));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_int("relic_score"), std::optional<int64_t>(4250));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_int("int64_max"),
                          std::optional<int64_t>(std::numeric_limits<int64_t>::max()));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_int("int64_min"),
                          std::optional<int64_t>(std::numeric_limits<int64_t>::min()));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_double("hero_hp"), std::optional<double>(87.625));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_string("quest_note"),
                          std::optional<std::string_view>("Citadel \"Gate\" -> Sector 4\nLine 2"));
        STRATUM_EXPECT_EQ(from_json->custom_bag.get_vec3("respawn_pos"),
                          std::optional<Vec3>(Vec3(-3.5f, 1.05f, 1.5f)));

        // Cross-format roundtrip: JSON -> Binary must be byte-for-byte identical to original Binary!
        auto bin2 = serialize_save_binary(*from_json);
        STRATUM_EXPECT_TRUE(bin2.has_value());
        if (bin2) {
            STRATUM_EXPECT_EQ(*bin2, *bin_res);
        }
    }

    STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Scene).total_allocs > allocs_before);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_entity_id_snapshot_restore_spawns_despawns_and_hooks) {
    {
        ecs::World world;
        EntityMap entity_map{};

        const EntityId base_hero_id = EntityId::from_path("world", "Hero");
        const EntityId base_crate_id = EntityId::from_path("world", "Crate");
        const EntityId dynamic_drone_id = EntityId::from_path("world", "SpawnedDrone");
        const std::vector<EntityId> base_ids = {base_hero_id, base_crate_id};

        // Create Hero (survives) and Crate (will be despawned before save)
        const ecs::Entity hero = world.create_entity();
        world.add_component(hero, ecs::PersistentIdComponent{base_hero_id.hi, base_hero_id.lo});
        ecs::NameComponent hero_name{};
        hero_name.set_name("Hero");
        world.add_component(hero, hero_name);
        world.add_component(hero, ecs::TransformComponent{
            Float3{3.5f, 1.2f, -4.0f},
            Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.5f).normalized(),
            Float3{1.0f, 1.0f, 1.0f}
        });
        ecs::RigidBodyDescComponent hero_rb{};
        hero_rb.type = ecs::BodyType::Dynamic;
        hero_rb.mass = 2.0f;
        hero_rb.linear_velocity = Float3{1.5f, 0.0f, -2.5f};
        hero_rb.angular_velocity = Float3{0.0f, 0.8f, 0.0f};
        world.add_component(hero, hero_rb);
        ecs::CharacterControllerComponent hero_cc{};
        hero_cc.velocity = Float3{1.5f, 0.0f, -2.5f};
        hero_cc.grounded = true;
        hero_cc.ground_normal = Float3{0.0f, 1.0f, 0.0f};
        world.add_component(hero, hero_cc);
        ecs::SkinnedMeshComponent hero_sk{};
        hero_sk.skeleton_asset_id = 777ULL;
        hero_sk.active_clip_index = 1u;
        hero_sk.time_sec = 0.45f;
        hero_sk.speed = 1.1f;
        hero_sk.playing = true;
        world.add_component(hero, hero_sk);
        ecs::AudioSourceComponent hero_au{};
        hero_au.clip_id = 9001ULL;
        hero_au.volume = 0.65f;
        hero_au.playing = true;
        world.add_component(hero, hero_au);
        ecs::ParticleEmitterComponent hero_pe{};
        hero_pe.seed = 4242u;
        hero_pe.spawn_rate = 55.0f;
        hero_pe.enabled = true;
        world.add_component(hero, hero_pe);
        ecs::NavAgentComponent hero_na{};
        hero_na.target = Float3{9.0f, 0.0f, 2.0f};
        hero_na.has_target = true;
        world.add_component(hero, hero_na);
        ecs::ScriptComponent hero_sc{};
        hero_sc.script_id = fnv1a_64("hero.stscript");
        hero_sc.enabled = true;
        world.add_component(hero, hero_sc);

        entity_map.by_id[base_hero_id] = hero;
        entity_map.entities["Hero"] = hero;

        // Dynamically spawned Drone parented under Hero with a native script buffer
        const ecs::Entity drone = world.create_entity();
        world.add_component(drone, ecs::PersistentIdComponent{dynamic_drone_id.hi, dynamic_drone_id.lo});
        ecs::NameComponent drone_name{};
        drone_name.set_name("SpawnedDrone");
        world.add_component(drone, drone_name);
        world.add_component(drone, ecs::TransformComponent{
            Float3{0.5f, 1.8f, 0.0f}, Quat::identity(), Float3{0.5f, 0.5f, 0.5f}
        });
        ecs::ScriptComponent drone_sc{};
        drone_sc.script_id = fnv1a_64("drone_native.so");
        drone_sc.enabled = true;
        world.add_component(drone, drone_sc);
        ecs::attach_child(world, drone, hero);
        entity_map.by_id[dynamic_drone_id] = drone;
        entity_map.entities["SpawnedDrone"] = drone;

        // Add a non-saveable camera entity and verify restore NEVER touches it!
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::CameraComponent{});
        world.add_component(cam, ecs::TransformComponent{Float3{0.0f, 5.0f, 10.0f}});

        // Mock subsystem state (sleeping physics, VM variable, native .so buffer)
        std::unordered_map<uint64_t, float> mock_vm_energy{{hero.packed(), 88.5f}};
        std::unordered_map<uint64_t, std::vector<uint8_t>> mock_native_buf{
            {drone.packed(), {0x01u, 0x23u, 0x45u, 0x67u, 0x89u}}
        };
        bool mock_hero_sleeping = true;
        float mock_hero_sleep_timer = 0.625f;

        SaveCaptureContext ctx{};
        ctx.scene_uri = "test_world.stscene";
        ctx.sim_time = 4.0;
        ctx.fixed_tick = 240ULL;
        ctx.fixed_dt = 1.0 / 60.0;
        ctx.time_scale = 1.0f;
        ctx.rng_seed = 987654321ULL;
        ctx.base_scene_entity_ids = &base_ids;
        ctx.custom_bag.set_int("relic_score", 500);
        ctx.custom_bag.set_bool("checkpoint_reached", true);

        SaveCaptureHooks cap_hooks{};
        cap_hooks.query_physics_body = [&](ecs::Entity e,
                                           Float3& pos,
                                           Quat& rot,
                                           Float3& lv,
                                           Float3& av,
                                           bool& sleeping,
                                           float& stimer) -> bool {
            if (e != hero) return false;
            pos = world.get<ecs::TransformComponent>(e)->position;
            rot = world.get<ecs::TransformComponent>(e)->rotation;
            lv = world.get<ecs::RigidBodyDescComponent>(e)->linear_velocity;
            av = world.get<ecs::RigidBodyDescComponent>(e)->angular_velocity;
            sleeping = mock_hero_sleeping;
            stimer = mock_hero_sleep_timer;
            return true;
        };
        cap_hooks.capture_script_state = [&](ecs::Entity e,
                                             const ecs::ScriptComponent& sc,
                                             SaveScriptState& out) -> Status {
            out.script_id = sc.script_id;
            out.enabled = sc.enabled;
            if (e == hero) {
                out.script_uri = "hero.stscript";
                out.is_native_module = false;
                out.vm_initialized = true;
                out.vm_vars.push_back(SaveScriptVmVar{fnv1a_64("energy"), 0u, mock_vm_energy[e.packed()]});
                out.vm_registers.assign(1u, mock_vm_energy[e.packed()]);
            } else if (e == drone) {
                out.script_uri = "drone_native.so";
                out.is_native_module = true;
                out.native_state = mock_native_buf[e.packed()];
            }
            return {};
        };

        auto captured = capture_save_state(world, ctx, cap_hooks);
        STRATUM_EXPECT_TRUE(captured.has_value());
        if (!captured) return;

        STRATUM_EXPECT_EQ(captured->entities.size(), 2u);
        STRATUM_EXPECT_EQ(captured->despawned_entities.size(), 1u);
        STRATUM_EXPECT_EQ(captured->despawned_entities[0], base_crate_id);

        // Mutate live world heavily after save:
        // 1. Move Hero and scramble components/mock state
        world.get<ecs::TransformComponent>(hero)->position = Float3{99.0f, -50.0f, 12.0f};
        world.get<ecs::RigidBodyDescComponent>(hero)->linear_velocity = Float3{0.0f, 0.0f, 0.0f};
        world.get<ecs::CharacterControllerComponent>(hero)->grounded = false;
        world.get<ecs::SkinnedMeshComponent>(hero)->time_sec = 9.9f;
        world.get<ecs::AudioSourceComponent>(hero)->playing = false;
        world.get<ecs::ParticleEmitterComponent>(hero)->enabled = false;
        world.get<ecs::NavAgentComponent>(hero)->has_target = false;
        mock_vm_energy[hero.packed()] = 0.0f;
        mock_hero_sleeping = false;
        mock_hero_sleep_timer = 0.0f;

        // 2. Destroy dynamically spawned Drone
        ecs::unlink_hierarchy(world, drone);
        entity_map.by_id.erase(dynamic_drone_id);
        entity_map.entities.erase("SpawnedDrone");
        world.destroy_entity(drone);

        // 3. Spawn an extraneous post-save entity AND recreate previously despawned Crate
        const EntityId extra_id = EntityId::from_path("world", "PostSaveEnemy");
        const ecs::Entity extra = world.create_entity();
        world.add_component(extra, ecs::PersistentIdComponent{extra_id.hi, extra_id.lo});
        world.add_component(extra, ecs::TransformComponent{});

        const ecs::Entity crate_revived = world.create_entity();
        world.add_component(crate_revived, ecs::PersistentIdComponent{base_crate_id.hi, base_crate_id.lo});
        world.add_component(crate_revived, ecs::TransformComponent{});

        uint32_t despawn_hook_calls = 0u;
        bool restored_sleeping = false;
        float restored_sleep_timer = 0.0f;
        std::vector<uint8_t> restored_native_bytes;
        float restored_vm_energy = -1.0f;

        SaveRestoreHooks res_hooks{};
        res_hooks.on_entity_despawning = [&](ecs::Entity) { ++despawn_hook_calls; };
        res_hooks.apply_physics_body = [&](ecs::Entity e, const SaveTransformState*, const SaveRigidBodyState& rbs) {
            if (e == hero) {
                restored_sleeping = rbs.sleeping;
                restored_sleep_timer = rbs.sleep_timer;
            }
        };
        res_hooks.restore_script_state = [&](ecs::Entity e, const SaveScriptState& sc) -> Status {
            ecs::ScriptComponent comp{};
            comp.script_id = sc.script_id;
            comp.enabled = sc.enabled;
            world.add_component(e, comp);
            if (!sc.is_native_module && !sc.vm_vars.empty()) {
                restored_vm_energy = sc.vm_vars[0].value;
            }
            if (sc.is_native_module) {
                restored_native_bytes = sc.native_state;
            }
            return {};
        };

        auto restored = restore_save_state(*captured, world, &entity_map, res_hooks);
        STRATUM_EXPECT_TRUE(restored.has_value());
        if (!restored) return;

        STRATUM_EXPECT_EQ(restored->entities_restored, 1u); // Hero survived in-place
        STRATUM_EXPECT_EQ(restored->entities_spawned, 1u);  // Drone respawned
        STRATUM_EXPECT_EQ(restored->entities_despawned, 2u); // PostSaveEnemy + Crate despawned
        STRATUM_EXPECT_EQ(despawn_hook_calls, 2u);

        // Auxiliary camera remained alive and untouched
        STRATUM_EXPECT_TRUE(world.is_alive(cam));
        STRATUM_EXPECT_FALSE(world.is_alive(extra));
        STRATUM_EXPECT_FALSE(world.is_alive(crate_revived));

        // Hero restored in-place with exact component & subsystem values
        STRATUM_EXPECT_EQ(entity_map.by_id.at(base_hero_id), hero);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(hero)->position.x, 3.5f, 1e-6f);
        STRATUM_EXPECT_NEAR(world.get<ecs::RigidBodyDescComponent>(hero)->linear_velocity.z, -2.5f, 1e-6f);
        STRATUM_EXPECT_TRUE(world.get<ecs::CharacterControllerComponent>(hero)->grounded);
        STRATUM_EXPECT_NEAR(world.get<ecs::SkinnedMeshComponent>(hero)->time_sec, 0.45f, 1e-6f);
        STRATUM_EXPECT_TRUE(world.get<ecs::AudioSourceComponent>(hero)->playing);
        STRATUM_EXPECT_TRUE(world.get<ecs::ParticleEmitterComponent>(hero)->enabled);
        STRATUM_EXPECT_TRUE(world.get<ecs::NavAgentComponent>(hero)->has_target);
        STRATUM_EXPECT_TRUE(restored_sleeping);
        STRATUM_EXPECT_NEAR(restored_sleep_timer, 0.625f, 1e-6f);
        STRATUM_EXPECT_NEAR(restored_vm_energy, 88.5f, 1e-6f);

        // Respawned Drone restored with parent link & native script state buffer
        const ecs::Entity drone_new = entity_map.by_id.at(dynamic_drone_id);
        STRATUM_EXPECT_TRUE(world.is_alive(drone_new));
        const auto* drone_hc = world.get<ecs::HierarchyComponent>(drone_new);
        STRATUM_EXPECT_TRUE(drone_hc != nullptr && drone_hc->parent == hero);
        STRATUM_EXPECT_EQ(restored_native_bytes, (std::vector<uint8_t>{0x01u, 0x23u, 0x45u, 0x67u, 0x89u}));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_corruption_truncation_and_live_world_isolation) {
    {
        const SaveGameData src = make_rich_sample_save();
        auto bin_res = serialize_save_binary(src);
        auto json_res = serialize_save_json(src);
        STRATUM_EXPECT_TRUE(bin_res.has_value());
        STRATUM_EXPECT_TRUE(json_res.has_value());
        if (!bin_res || !json_res) return;

        // 1. Bit-flip across header (magic, scene_hash, payload_bytes, checksum, timestamp) & payload
        const std::vector<size_t> flip_offsets = {
            0u, 3u, 8u, 16u, 24u, 32u, 39u, kSaveHeaderBytes, bin_res->size() / 2u, bin_res->size() - 1u
        };
        for (size_t off : flip_offsets) {
            std::vector<uint8_t> bad = *bin_res;
            bad[off] ^= 0x01u;
            auto r = deserialize_save_binary(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) {
                STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
            }
        }

        // 2. Truncations (empty, sub-header, mid-payload, 1-byte short) + trailing byte
        for (size_t trunc_len : {size_t{0u}, size_t{12u}, kSaveHeaderBytes, bin_res->size() - 1u}) {
            std::vector<uint8_t> trunc(bin_res->begin(), bin_res->begin() + static_cast<std::ptrdiff_t>(trunc_len));
            auto r = deserialize_save_binary(trunc);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }
        {
            std::vector<uint8_t> extra = *bin_res;
            extra.push_back(0x00u);
            auto r = deserialize_save_binary(extra);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }

        // 3. JSON tampering (valid JSON syntax, single value altered -> FNV-1a checksum catches it!)
        {
            std::string tampered = *json_res;
            const size_t pos = tampered.find("4250");
            STRATUM_EXPECT_NE(pos, std::string::npos);
            if (pos != std::string::npos) {
                tampered[pos + 3u] = '1'; // 4250 -> 4251
            }
            auto r = deserialize_save_json(tampered);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }
        {
            std::string trunc_json = json_res->substr(0u, json_res->size() / 2u);
            auto r = deserialize_save_json(trunc_json);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }

        // 4. Live world untouched if invalid SaveGameData passed to restore_save_state
        ecs::World live_world;
        const EntityId live_id = EntityId::from_path("live", "Guardian");
        const ecs::Entity e = live_world.create_entity();
        live_world.add_component(e, ecs::PersistentIdComponent{live_id.hi, live_id.lo});
        live_world.add_component(e, ecs::TransformComponent{Float3{7.0f, 8.0f, 9.0f}});

        SaveGameData bad_save = src;
        bad_save.entities[0].transform->position.x = std::numeric_limits<float>::quiet_NaN();
        auto rr = restore_save_state(bad_save, live_world);
        STRATUM_EXPECT_FALSE(rr.has_value());
        STRATUM_EXPECT_EQ(rr.error().code, ErrorCode::ParseError);
        STRATUM_EXPECT_TRUE(live_world.is_alive(e));
        STRATUM_EXPECT_EQ(live_world.alive_count(), 1u);
        STRATUM_EXPECT_NEAR(live_world.get<ecs::TransformComponent>(e)->position.x, 7.0f, 1e-6f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_atomic_backup_rotation_and_fallback_recovery) {
    TempDirGuard tmp("backup_rotation");
    const std::filesystem::path slot_bin = tmp.path / "slot1.stsave";
    const std::filesystem::path slot_json = tmp.path / "slot1.stsave.json";

    {
        SaveGameData v1 = make_rich_sample_save();
        v1.meta.fixed_tick = 100ULL;
        v1.custom_bag.set_int("relic_score", 100);

        SaveGameData v2 = make_rich_sample_save();
        v2.meta.fixed_tick = 200ULL;
        v2.custom_bag.set_int("relic_score", 250);

        // First write: no previous file -> rotated_backup == false
        auto w1 = write_save_file(slot_bin, v1, SaveFormat::Binary, true);
        STRATUM_EXPECT_TRUE(w1.has_value());
        STRATUM_EXPECT_FALSE(w1->rotated_backup);
        STRATUM_EXPECT_FALSE(std::filesystem::exists(save_backup_path(slot_bin)));

        // Second write: atomically rotates slot1.stsave -> slot1.stsave.bak!
        auto w2 = write_save_file(slot_bin, v2, SaveFormat::Binary, true);
        STRATUM_EXPECT_TRUE(w2.has_value());
        STRATUM_EXPECT_TRUE(w2->rotated_backup);
        STRATUM_EXPECT_TRUE(std::filesystem::exists(save_backup_path(slot_bin)));

        auto direct = load_save_file(slot_bin);
        STRATUM_EXPECT_TRUE(direct.has_value());
        STRATUM_EXPECT_EQ(direct->meta.fixed_tick, 200ULL);
        STRATUM_EXPECT_EQ(direct->custom_bag.get_int("relic_score"), std::optional<int64_t>(250));

        // Corrupt primary slot1.stsave -> load_save_file fails, fallback cleanly loads .bak (v1)!
        {
            std::ifstream ifs(slot_bin, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            bytes[bytes.size() - 2u] ^= 0xAAu;
            std::ofstream ofs(slot_bin, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }

        auto fail_primary = load_save_file(slot_bin);
        STRATUM_EXPECT_FALSE(fail_primary.has_value());
        STRATUM_EXPECT_EQ(fail_primary.error().code, ErrorCode::ParseError);

        auto fb = load_save_file_with_fallback(slot_bin);
        STRATUM_EXPECT_TRUE(fb.has_value());
        if (fb) {
            STRATUM_EXPECT_TRUE(fb->used_backup);
            STRATUM_EXPECT_FALSE(fb->primary_error.empty());
            STRATUM_EXPECT_EQ(fb->data.meta.fixed_tick, 100ULL);
            STRATUM_EXPECT_EQ(fb->data.custom_bag.get_int("relic_score"), std::optional<int64_t>(100));
        }

        // Deleted primary also falls back cleanly to .bak
        std::filesystem::remove(slot_bin);
        auto fb_missing = load_save_file_with_fallback(slot_bin);
        STRATUM_EXPECT_TRUE(fb_missing.has_value());
        if (fb_missing) {
            STRATUM_EXPECT_TRUE(fb_missing->used_backup);
            STRATUM_EXPECT_EQ(fb_missing->data.meta.fixed_tick, 100ULL);
        }

        // JSON backup rotation & fallback too!
        STRATUM_EXPECT_TRUE(write_save_file(slot_json, v1, SaveFormat::Json, true).has_value());
        auto wj2 = write_save_file(slot_json, v2, SaveFormat::Json, true);
        STRATUM_EXPECT_TRUE(wj2.has_value());
        STRATUM_EXPECT_TRUE(wj2->rotated_backup);
        {
            std::ofstream ofs(slot_json, std::ios::binary | std::ios::trunc);
            ofs << "{ corrupt json";
        }
        auto fb_json = load_save_file_with_fallback(slot_json);
        STRATUM_EXPECT_TRUE(fb_json.has_value());
        if (fb_json) {
            STRATUM_EXPECT_TRUE(fb_json->used_backup);
            STRATUM_EXPECT_EQ(fb_json->data.custom_bag.get_int("relic_score"), std::optional<int64_t>(100));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_migration_registry_v1_to_v2_and_future_version_rejection) {
    TempDirGuard tmp("migrations");
    const std::filesystem::path p_bin = tmp.path / "old_v1.stsave";
    const std::filesystem::path p_json = tmp.path / "old_v1.stsave.json";

    {
        SaveGameData v1 = make_rich_sample_save();
        v1.header.version = 1u;
        v1.custom_bag.set_int("legacy_gold", 75);

        STRATUM_EXPECT_TRUE(write_save_file(p_bin, v1, SaveFormat::Binary, false).has_value());
        STRATUM_EXPECT_TRUE(write_save_file(p_json, v1, SaveFormat::Json, false).has_value());

        // 1. Register v1 -> v2 and v2 -> v3 sequential migrators
        SaveMigrationRegistry reg_v2;
        STRATUM_EXPECT_TRUE(reg_v2.register_migrator(1u, 2u, [](SaveGameData& d) -> Status {
            const int64_t gold = d.custom_bag.get_int("legacy_gold").value_or(0);
            d.custom_bag.erase("legacy_gold");
            d.custom_bag.set_int("credits_v2", gold * 10);
            d.custom_bag.set_bool("migrated_v1_to_v2", true);
            return {};
        }).has_value());
        STRATUM_EXPECT_EQ(reg_v2.target_version(), 2u);

        auto up_bin = load_save_file(p_bin, &reg_v2);
        auto up_json = load_save_file(p_json, &reg_v2);
        STRATUM_EXPECT_TRUE(up_bin.has_value());
        STRATUM_EXPECT_TRUE(up_json.has_value());
        if (up_bin && up_json) {
            STRATUM_EXPECT_EQ(up_bin->header.version, 2u);
            STRATUM_EXPECT_EQ(up_json->header.version, 2u);
            STRATUM_EXPECT_FALSE(up_bin->custom_bag.contains("legacy_gold"));
            STRATUM_EXPECT_EQ(up_bin->custom_bag.get_int("credits_v2"), std::optional<int64_t>(750));
            STRATUM_EXPECT_EQ(up_bin->custom_bag.get_bool("migrated_v1_to_v2"), std::optional<bool>(true));
            STRATUM_EXPECT_EQ(*up_bin, *up_json);

            // Writing the upgraded v2 save and loading it WITHOUT a v2 registry MUST return Unsupported!
            const std::filesystem::path p_v2_bin = tmp.path / "future_v2.stsave";
            const std::filesystem::path p_v2_json = tmp.path / "future_v2.stsave.json";
            STRATUM_EXPECT_TRUE(write_save_file(p_v2_bin, *up_bin, SaveFormat::Binary, false).has_value());
            STRATUM_EXPECT_TRUE(write_save_file(p_v2_json, *up_json, SaveFormat::Json, false).has_value());

            auto fut_bin = load_save_file(p_v2_bin, nullptr);
            STRATUM_EXPECT_FALSE(fut_bin.has_value());
            if (!fut_bin) STRATUM_EXPECT_EQ(fut_bin.error().code, ErrorCode::Unsupported);

            auto fut_json = load_save_file(p_v2_json, nullptr);
            STRATUM_EXPECT_FALSE(fut_json.has_value());
            if (!fut_json) STRATUM_EXPECT_EQ(fut_json.error().code, ErrorCode::Unsupported);
        }

        // 2. Multi-step chain v1 -> v2 -> v3
        SaveMigrationRegistry reg_v3 = reg_v2;
        STRATUM_EXPECT_TRUE(reg_v3.register_migrator(2u, 3u, [](SaveGameData& d) -> Status {
            const int64_t c = d.custom_bag.get_int("credits_v2").value_or(0);
            d.custom_bag.set_int("credits_v3", c + 50);
            return {};
        }).has_value());
        auto up_v3 = load_save_file(p_bin, &reg_v3);
        STRATUM_EXPECT_TRUE(up_v3.has_value());
        if (up_v3) {
            STRATUM_EXPECT_EQ(up_v3->header.version, 3u);
            STRATUM_EXPECT_EQ(up_v3->custom_bag.get_int("credits_v3"), std::optional<int64_t>(800));
        }

        // 3. Invalid migrator registration rejected
        STRATUM_EXPECT_FALSE(reg_v3.register_migrator(0u, 1u, [](SaveGameData&) -> Status { return {}; }).has_value());
        STRATUM_EXPECT_FALSE(reg_v3.register_migrator(2u, 2u, [](SaveGameData&) -> Status { return {}; }).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_hostile_nan_inf_bounds_and_oversized_payload_rejection) {
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        const double nan_d = std::numeric_limits<double>::quiet_NaN();

        auto expect_rejected = [](const SaveGameData& d) {
            auto vst = validate_save_data(d);
            STRATUM_EXPECT_FALSE(vst.has_value());
            if (!vst) STRATUM_EXPECT_EQ(vst.error().code, ErrorCode::ParseError);
            auto b = serialize_save_binary(d);
            STRATUM_EXPECT_FALSE(b.has_value());
            auto j = serialize_save_json(d);
            STRATUM_EXPECT_FALSE(j.has_value());
        };

        { SaveGameData d = make_rich_sample_save(); d.meta.sim_time = nan_d; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.meta.fixed_dt = 0.0; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.meta.time_scale = inf_f; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.custom_bag.set_double("bad", nan_d); expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.custom_bag.set_vec3("badv", Vec3(inf_f, 0.0f, 0.0f)); expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.entities[0].transform->position.y = nan_f; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.entities[0].transform->rotation = Quat(0.0f, 0.0f, 0.0f, 0.0f); expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.entities[1].rigid_body->mass = -1.0f; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.entities[1].rigid_body->restitution = 1.5f; expect_rejected(d); }
        { SaveGameData d = make_rich_sample_save(); d.entities[0].id = EntityId{}; expect_rejected(d); }
        {
            // Duplicate EntityId
            SaveGameData d = make_rich_sample_save();
            d.entities[1].id = d.entities[0].id;
            expect_rejected(d);
        }
        {
            // Same EntityId in both entities and despawned_entities
            SaveGameData d = make_rich_sample_save();
            d.despawned_entities.push_back(d.entities[0].id);
            expect_rejected(d);
        }
        {
            // 2-node parent hierarchy cycle (A -> B -> A)
            SaveGameData d = make_rich_sample_save();
            d.entities[0].parent_id = d.entities[1].id;
            d.entities[1].parent_id = d.entities[0].id;
            expect_rejected(d);
        }
        {
            // JSON float32 overflow value (1e100) must fail cleanly without float-cast-overflow UB
            auto jres = serialize_save_json(make_rich_sample_save());
            STRATUM_EXPECT_TRUE(jres.has_value());
            if (jres) {
                std::string bad_json = *jres;
                const size_t pos = bad_json.find("\"time_scale\": 1");
                STRATUM_EXPECT_NE(pos, std::string::npos);
                if (pos != std::string::npos) {
                    bad_json.replace(pos, std::strlen("\"time_scale\": 1"), "\"time_scale\": 1e100");
                }
                auto r = deserialize_save_json(bad_json);
                STRATUM_EXPECT_FALSE(r.has_value());
                if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
            }
        }

        // Hostile binary with oversized payload_bytes (must reject before allocating!)
        {
            std::vector<uint8_t> hostile(kSaveHeaderBytes, 0u);
            std::memcpy(hostile.data(), kSaveMagic, 4u);
            hostile[4] = 1u; // version = 1
            // payload_bytes = kMaxSavePayloadBytes + 1 at offset 16..23
            const uint64_t huge = kMaxSavePayloadBytes + 1ULL;
            for (size_t i = 0; i < 8u; ++i) {
                hostile[16u + i] = static_cast<uint8_t>((huge >> (i * 8u)) & 0xFFu);
            }
            auto r = deserialize_save_binary(hostile);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }

        // Hostile valid-checksum payload claiming 500,000 stream cells in a tiny 80-byte payload!
        {
            std::vector<uint8_t> payload(84u, 0u);
            // scene_uri len = 0 (0..3), scene_schema_version = 2 (4..7)
            payload[4] = 2u;
            // fixed_dt at offset 24..31 = 1/60
            const uint64_t fdt_bits = std::bit_cast<uint64_t>(1.0 / 60.0);
            for (size_t i = 0; i < 8u; ++i) payload[24u + i] = static_cast<uint8_t>((fdt_bits >> (i * 8u)) & 0xFFu);
            // time_scale at 32..35 = 1.0f
            const uint32_t ts_bits = std::bit_cast<uint32_t>(1.0f);
            for (size_t i = 0; i < 4u; ++i) payload[32u + i] = static_cast<uint8_t>((ts_bits >> (i * 8u)) & 0xFFu);
            // loaded_stream_cells_count sits at byte 80..83 -> set to 500000 (invalid!)
            const uint32_t bad_cnt = 500000u;
            for (size_t i = 0; i < 4u; ++i) payload[80u + i] = static_cast<uint8_t>((bad_cnt >> (i * 8u)) & 0xFFu);

            SaveHeader hdr{};
            std::memcpy(hdr.magic, kSaveMagic, 4u);
            hdr.version = 1u;
            hdr.payload_bytes = static_cast<uint64_t>(payload.size());
            hdr.checksum_fnv1a64 = compute_save_checksum(hdr, payload);

            std::vector<uint8_t> pkt(kSaveHeaderBytes + payload.size(), 0u);
            std::memcpy(pkt.data(), hdr.magic, 4u);
            auto put32 = [&](size_t o, uint32_t v) {
                for (size_t i = 0; i < 4u; ++i) pkt[o + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            };
            auto put64 = [&](size_t o, uint64_t v) {
                for (size_t i = 0; i < 8u; ++i) pkt[o + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            };
            put32(4u, hdr.version);
            put64(8u, hdr.scene_hash);
            put64(16u, hdr.payload_bytes);
            put64(24u, hdr.checksum_fnv1a64);
            put64(32u, hdr.timestamp_unix);
            std::memcpy(pkt.data() + kSaveHeaderBytes, payload.data(), payload.size());

            auto r = deserialize_save_binary(pkt);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(save_game_hierarchy_detach_siblings_stale_components_and_symmetric_indexing) {
    {
        // Regression #1: Detaching entity B from a post-save parent A must NOT orphan B's sibling children
        // (C0, C1, C2), even when children's EntityIds sort BEFORE B's EntityId!
        ecs::World world;
        EntityMap entity_map{};

        const EntityId id_c0{0x0000000000000001ULL, 1ULL};
        const EntityId id_c1{0x0000000000000002ULL, 2ULL};
        const EntityId id_c2{0x0000000000000003ULL, 3ULL};
        const EntityId id_b{0x0000000000000010ULL, 10ULL};
        const EntityId id_a{0x0000000000000020ULL, 20ULL};

        auto make_ent = [&](EntityId eid, std::string_view name, Float3 pos) {
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::PersistentIdComponent{eid.hi, eid.lo});
            ecs::NameComponent nc{};
            nc.set_name(name);
            world.add_component(e, nc);
            world.add_component(e, ecs::TransformComponent{pos, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});
            entity_map.by_id[eid] = e;
            entity_map.entities[std::string(name)] = e;
            return e;
        };

        const ecs::Entity ent_a = make_ent(id_a, "RootA", Float3{100.0f, 0.0f, 0.0f});
        const ecs::Entity ent_b = make_ent(id_b, "NodeB", Float3{10.0f, 0.0f, 0.0f});
        const ecs::Entity ent_c0 = make_ent(id_c0, "Child0", Float3{1.0f, 0.0f, 0.0f});
        const ecs::Entity ent_c1 = make_ent(id_c1, "Child1", Float3{2.0f, 0.0f, 0.0f});
        const ecs::Entity ent_c2 = make_ent(id_c2, "Child2", Float3{3.0f, 0.0f, 0.0f});
        ecs::attach_child(world, ent_c0, ent_b);
        ecs::attach_child(world, ent_c1, ent_b);
        ecs::attach_child(world, ent_c2, ent_b);

        // Regression #2b: Pre-save audio-only entity (NO PersistentIdComponent, NO TransformComponent!)
        const ecs::Entity audio_only = world.create_entity();
        {
            ecs::NameComponent nc{};
            nc.set_name("AmbientAudioOnly");
            world.add_component(audio_only, nc);
            ecs::AudioSourceComponent au{};
            au.clip_id = 4242ULL;
            au.volume = 0.5f;
            au.playing = true;
            world.add_component(audio_only, au);
        }

        ecs::propagate_transforms(world);
        SaveCaptureContext ctx{};
        ctx.scene_uri = "hierarchy_regression.stscene";
        auto saved = capture_save_state(world, ctx);
        STRATUM_EXPECT_TRUE(saved.has_value());
        if (!saved) return;

        // Post-save mutations:
        // 1. Reparent B under A (so reload must detach B back to root while keeping C0, C1, C2!)
        ecs::attach_child(world, ent_b, ent_a);
        // 2. Add stale post-save components onto NodeB (Regression #2a)
        world.add_component(ent_b, ecs::RigidBodyDescComponent{});
        world.add_component(ent_b, ecs::ColliderDescComponent{});
        world.add_component(ent_b, ecs::CharacterControllerComponent{});
        world.add_component(ent_b, ecs::SkinnedMeshComponent{});
        world.add_component(ent_b, ecs::AudioSourceComponent{});
        world.add_component(ent_b, ecs::ParticleEmitterComponent{});
        world.add_component(ent_b, ecs::NavAgentComponent{});
        world.add_component(ent_b, ecs::ScriptComponent{});
        world.add_component(ent_b, ecs::MeshRendererComponent{});
        // 3. Create post-save particle-only entity without PersistentId/Transform (Regression #2b)
        const ecs::Entity post_particle_only = world.create_entity();
        {
            ecs::NameComponent nc{};
            nc.set_name("PostSaveParticleOnly");
            world.add_component(post_particle_only, nc);
            world.add_component(post_particle_only, ecs::ParticleEmitterComponent{});
        }

        uint32_t stale_hook_calls = 0u;
        SaveRestoreHooks hooks{};
        hooks.on_cleaning_stale_components = [&](ecs::Entity e, const SaveEntitySnapshot&) {
            if (e == ent_b) {
                ++stale_hook_calls;
            }
        };

        auto res = restore_save_state(*saved, world, &entity_map, hooks);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (!res) return;

        // Verify #1: B is detached from A AND ALL 3 children (C0, C1, C2) remain attached to B with exact world_matrix!
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ent_b)->parent, ecs::Entity::null());
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ent_c0)->parent, ent_b);
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ent_c1)->parent, ent_b);
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ent_c2)->parent, ent_b);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(ent_c0)->world_matrix.cols[3].x, 11.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(ent_c1)->world_matrix.cols[3].x, 12.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(ent_c2)->world_matrix.cols[3].x, 13.0f, 1e-5f);

        // Verify #2a: ALL stale post-save components were removed from NodeB!
        STRATUM_EXPECT_EQ(stale_hook_calls, 1u);
        STRATUM_EXPECT_FALSE(world.has<ecs::RigidBodyDescComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::ColliderDescComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::CharacterControllerComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::SkinnedMeshComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::AudioSourceComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::ParticleEmitterComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::NavAgentComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::ScriptComponent>(ent_b));
        STRATUM_EXPECT_FALSE(world.has<ecs::MeshRendererComponent>(ent_b));

        // Verify #2b: Audio-only entity restored in-place (NOT duplicated), and post-save particle-only despawned!
        STRATUM_EXPECT_TRUE(world.is_alive(audio_only));
        STRATUM_EXPECT_FALSE(world.is_alive(post_particle_only));
        uint32_t audio_count = 0u;
        world.each<ecs::AudioSourceComponent>([&](ecs::Entity, const ecs::AudioSourceComponent&) { ++audio_count; });
        STRATUM_EXPECT_EQ(audio_count, 1u);
        STRATUM_EXPECT_EQ(res->entities_spawned, 0u);
        STRATUM_EXPECT_EQ(res->entities_despawned, 1u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_transactional_restore_save_state_mid_loop_rollback_all_hooks) {
    {
        ecs::World world;
        EntityMap entity_map{};

        const std::array<EntityId, 5> ids = {
            EntityId{0x1001ULL, 1ULL},
            EntityId{0x1001ULL, 2ULL},
            EntityId{0x1001ULL, 3ULL},
            EntityId{0x1001ULL, 4ULL},
            EntityId{0x1001ULL, 5ULL}
        };
        const EntityId extra_live_id{0x2002ULL, 99ULL};
        const EntityId respawn_id{0x3003ULL, 77ULL};

        auto spawn_actor = [&](EntityId eid, std::string_view name, Float3 pos, uint64_t sid) {
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::PersistentIdComponent{eid.hi, eid.lo});
            ecs::NameComponent nc{};
            nc.set_name(name);
            world.add_component(e, nc);
            world.add_component(e, ecs::TransformComponent{pos, Quat::identity(), Float3{1.0f, 1.0f, 1.0f}});
            ecs::ScriptComponent sc{};
            sc.script_id = sid;
            sc.enabled = true;
            world.add_component(e, sc);
            ecs::SkinnedMeshComponent sk{};
            sk.skeleton_asset_id = 0x555ULL;
            sk.time_sec = 0.25f;
            world.add_component(e, sk);
            ecs::AudioSourceComponent au{};
            au.clip_id = 0x666ULL;
            au.volume = 0.7f;
            world.add_component(e, au);
            ecs::AiAgentComponent ai{};
            ai.bt_asset_id = 0x777ULL;
            ai.sight_range = 12.0f;
            world.add_component(e, ai);
            ecs::ClothComponent cl{};
            cl.cols = 4u;
            cl.rows = 4u;
            world.add_component(e, std::move(cl));
            ecs::HairComponent hr{};
            hr.guide_strand_count = 8u;
            hr.points_per_strand = 6u;
            world.add_component(e, std::move(hr));
            entity_map.by_id[eid] = e;
            entity_map.entities[std::string(name)] = e;
            return e;
        };

        std::array<ecs::Entity, 5> ents{};
        for (size_t i = 0u; i < 5u; ++i) {
            ents[i] = spawn_actor(
                ids[i],
                "Actor" + std::to_string(i),
                Float3{static_cast<float>(i) * 2.0f, 1.0f, -static_cast<float>(i)},
                0xA000ULL + static_cast<uint64_t>(i));
        }
        // Build parent-child links: Actor1 & Actor2 parented under Actor0
        ecs::attach_child(world, ents[1], ents[0]);
        ecs::attach_child(world, ents[2], ents[0]);

        // Extra entity alive in current world that target save wants to despawn
        const ecs::Entity extra_live = world.create_entity();
        world.add_component(extra_live, ecs::PersistentIdComponent{extra_live_id.hi, extra_live_id.lo});
        {
            ecs::NameComponent nc{};
            nc.set_name("ExtraPostSave");
            world.add_component(extra_live, nc);
        }
        world.add_component(extra_live, ecs::TransformComponent{Float3{99.0f, 2.0f, 3.0f}});
        entity_map.by_id[extra_live_id] = extra_live;
        entity_map.entities["ExtraPostSave"] = extra_live;

        ecs::propagate_transforms(world);

        // Build target save that mutates ALL 5 actors, reparents Actor1 to root,
        // adds a RigidBodyDescComponent onto Actor0 (which didn't have one!),
        // despawns ExtraPostSave, and spawns missing RespawnedEntity!
        SaveGameData target{};
        std::memcpy(target.header.magic, kSaveMagic, 4u);
        target.header.version = kCurrentSaveVersion;
        target.meta.scene_uri = "transactional_test.stscene";
        target.meta.fixed_tick = 42u;
        target.despawned_entities.push_back(extra_live_id);

        for (size_t i = 0u; i < 5u; ++i) {
            SaveEntitySnapshot se{};
            se.id = ids[i];
            se.name = "MutatedActor" + std::to_string(i);
            se.transform = SaveTransformState{
                Float3{100.0f + static_cast<float>(i), 50.0f, 25.0f},
                Quat::identity(),
                Float3{2.0f, 2.0f, 2.0f}
            };
            if (i == 0u) {
                se.rigid_body = SaveRigidBodyState{};
                se.collider = SaveColliderState{};
            }
            SaveScriptState sc{};
            sc.script_id = 0xB000ULL + static_cast<uint64_t>(i);
            sc.script_uri = "mut.stscript";
            sc.enabled = true;
            se.script = std::move(sc);
            SaveSkinnedState sk{};
            sk.skeleton_asset_id = 0x555ULL;
            sk.time_sec = 3.5f;
            se.skinned_mesh = std::move(sk);
            SaveAudioState au{};
            au.clip_id = 0x666ULL;
            au.volume = 0.2f;
            se.audio_source = au;
            SaveAiAgentState ai{};
            ai.bt_asset_id = 0x777ULL;
            ai.sight_range = 30.0f;
            se.ai_agent = std::move(ai);
            SaveClothState cl{};
            cl.cols = 4u;
            cl.rows = 4u;
            se.cloth = std::move(cl);
            SaveHairState hr{};
            hr.guide_strand_count = 8u;
            hr.points_per_strand = 6u;
            se.hair = std::move(hr);
            target.entities.push_back(std::move(se));
        }
        {
            SaveEntitySnapshot respawn{};
            respawn.id = respawn_id;
            respawn.name = "RespawnedEntity";
            respawn.spawned_dynamically = true;
            respawn.transform = SaveTransformState{Float3{-7.0f, 3.0f, 1.0f}};
            target.entities.push_back(std::move(respawn));
        }
        SavePhysicsManifold man{};
        man.entity_a = ids[0];
        man.entity_b = ids[1];
        man.point_count = 1u;
        target.physics_manifolds.push_back(man);

        // Snapshot exact pre-call live state for bit-for-bit verification
        const size_t pre_alive = world.alive_count();
        const EntityMap pre_map = entity_map;
        std::array<Float3, 5> pre_pos{};
        std::array<Float3, 5> pre_world_pos{};
        for (size_t i = 0u; i < 5u; ++i) {
            const auto* tf = world.get<ecs::TransformComponent>(ents[i]);
            pre_pos[i] = tf->position;
            pre_world_pos[i] = tf->world_matrix.cols[3].xyz().to_float3();
        }
        auto collect_children = [&](ecs::Entity p) {
            std::vector<ecs::Entity> out;
            if (const auto* hc = world.get<ecs::HierarchyComponent>(p)) {
                ecs::Entity cur = hc->first_child;
                while (cur.is_valid()) {
                    out.push_back(cur);
                    const auto* ch = world.get<ecs::HierarchyComponent>(cur);
                    cur = ch ? ch->next_sibling : ecs::Entity::null();
                }
            }
            return out;
        };
        const std::vector<ecs::Entity> pre_children_0 = collect_children(ents[0]);

        auto verify_bit_exact_unchanged = [&]() {
            STRATUM_EXPECT_EQ(world.alive_count(), pre_alive);
            STRATUM_EXPECT_TRUE(world.is_alive(extra_live));
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(extra_live)->position.x, 99.0f, 1e-6f);
            STRATUM_EXPECT_EQ(entity_map.by_id, pre_map.by_id);
            STRATUM_EXPECT_EQ(entity_map.entities, pre_map.entities);
            STRATUM_EXPECT_FALSE(entity_map.by_id.contains(respawn_id));
            for (size_t i = 0u; i < 5u; ++i) {
                STRATUM_EXPECT_TRUE(world.is_alive(ents[i]));
                STRATUM_EXPECT_EQ(entity_map.by_id.at(ids[i]), ents[i]);
                STRATUM_EXPECT_EQ(world.get<ecs::NameComponent>(ents[i])->view(),
                                  "Actor" + std::to_string(i));
                const auto* tf = world.get<ecs::TransformComponent>(ents[i]);
                STRATUM_EXPECT_NEAR(tf->position.x, pre_pos[i].x, 1e-6f);
                STRATUM_EXPECT_NEAR(tf->position.y, pre_pos[i].y, 1e-6f);
                STRATUM_EXPECT_NEAR(tf->position.z, pre_pos[i].z, 1e-6f);
                STRATUM_EXPECT_NEAR(tf->world_matrix.cols[3].x, pre_world_pos[i].x, 1e-5f);
                STRATUM_EXPECT_NEAR(tf->world_matrix.cols[3].y, pre_world_pos[i].y, 1e-5f);
                STRATUM_EXPECT_NEAR(tf->world_matrix.cols[3].z, pre_world_pos[i].z, 1e-5f);
                STRATUM_EXPECT_EQ(world.get<ecs::ScriptComponent>(ents[i])->script_id,
                                  0xA000ULL + static_cast<uint64_t>(i));
                STRATUM_EXPECT_NEAR(world.get<ecs::SkinnedMeshComponent>(ents[i])->time_sec, 0.25f, 1e-6f);
                STRATUM_EXPECT_NEAR(world.get<ecs::AudioSourceComponent>(ents[i])->volume, 0.7f, 1e-6f);
                STRATUM_EXPECT_NEAR(world.get<ecs::AiAgentComponent>(ents[i])->sight_range, 12.0f, 1e-6f);
                STRATUM_EXPECT_FALSE(world.has<ecs::RigidBodyDescComponent>(ents[i]));
                STRATUM_EXPECT_FALSE(world.has<ecs::ColliderDescComponent>(ents[i]));
            }
            STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ents[1])->parent, ents[0]);
            STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(ents[2])->parent, ents[0]);
            STRATUM_EXPECT_EQ(collect_children(ents[0]), pre_children_0);
        };

        // Test EVERY fallible restore hook failing mid-loop on entity #3 of 5!
        enum class FailHook : uint8_t {
            Script = 0, Anim = 1, Audio = 2, Ai = 3, Cloth = 4, Hair = 5, Manifolds = 6
        };
        for (uint8_t mode_u = 0u; mode_u <= 6u; ++mode_u) {
            const auto mode = static_cast<FailHook>(mode_u);
            uint32_t call_count = 0u;
            bool extra_despawned = false;
            bool cleaned_added_rb_on_rollback = false;

            SaveRestoreHooks hooks{};
            hooks.on_entity_despawning = [&](ecs::Entity e) {
                if (e == extra_live) extra_despawned = true;
            };
            hooks.on_cleaning_stale_components = [&](ecs::Entity e, const SaveEntitySnapshot& se) {
                if (e == ents[0] && !se.rigid_body && world.has<ecs::RigidBodyDescComponent>(e)) {
                    cleaned_added_rb_on_rollback = true;
                }
            };
            hooks.restore_script_state = [&](ecs::Entity e, const SaveScriptState& sc) -> Status {
                if (mode == FailHook::Script && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ScriptError, "Injected script fault #3/5"));
                }
                ecs::ScriptComponent comp{};
                comp.script_id = sc.script_id;
                comp.enabled = sc.enabled;
                world.add_component(e, comp);
                return {};
            };
            hooks.restore_animation_state = [&](ecs::Entity, const SaveSkinnedState&) -> Status {
                if (mode == FailHook::Anim && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected anim fault #3/5"));
                }
                return {};
            };
            hooks.restore_audio_state = [&](ecs::Entity, const SaveAudioState&) -> Status {
                if (mode == FailHook::Audio && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected audio fault #3/5"));
                }
                return {};
            };
            hooks.restore_ai_state = [&](ecs::Entity, const SaveAiAgentState&) -> Status {
                if (mode == FailHook::Ai && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected AI fault #3/5"));
                }
                return {};
            };
            hooks.restore_cloth_state = [&](ecs::Entity, const SaveClothState&) -> Status {
                if (mode == FailHook::Cloth && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected cloth fault #3/5"));
                }
                return {};
            };
            hooks.restore_hair_state = [&](ecs::Entity, const SaveHairState&) -> Status {
                if (mode == FailHook::Hair && ++call_count == 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected hair fault #3/5"));
                }
                return {};
            };
            hooks.restore_physics_manifolds = [&](std::span<const SavePhysicsManifold>) -> Status {
                if (mode == FailHook::Manifolds) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Injected manifold fault"));
                }
                return {};
            };

            auto res = restore_save_state(target, world, &entity_map, hooks);
            STRATUM_EXPECT_FALSE(res.has_value());
            STRATUM_EXPECT_FALSE(extra_despawned);
            STRATUM_EXPECT_TRUE(cleaned_added_rb_on_rollback);
            verify_bit_exact_unchanged();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_corrupt_primary_and_corrupt_bak_fallback_rejection) {
    TempDirGuard tmp("double_corrupt_bak");
    const std::filesystem::path slot = tmp.path / "slot.stsave";
    const std::filesystem::path bak = save_backup_path(slot);

    {
        SaveGameData d1 = make_rich_sample_save();
        d1.meta.fixed_tick = 111u;
        SaveGameData d2 = make_rich_sample_save();
        d2.meta.fixed_tick = 222u;

        STRATUM_EXPECT_TRUE(write_save_file(slot, d1, SaveFormat::Binary, true).has_value());
        STRATUM_EXPECT_TRUE(write_save_file(slot, d2, SaveFormat::Binary, true).has_value());
        STRATUM_EXPECT_TRUE(std::filesystem::exists(bak));

        auto corrupt_file = [](const std::filesystem::path& p) {
            std::ifstream ifs(p, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            bytes[bytes.size() / 2u] ^= 0xFFu;
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        };

        // 1. Corrupt primary only -> valid .bak succeeds
        corrupt_file(slot);
        auto fb_ok = load_save_file_with_fallback(slot);
        STRATUM_EXPECT_TRUE(fb_ok.has_value());
        if (fb_ok) {
            STRATUM_EXPECT_TRUE(fb_ok->used_backup);
            STRATUM_EXPECT_EQ(fb_ok->data.meta.fixed_tick, 111u);
        }

        // 2. Corrupt BOTH primary AND .bak -> fails cleanly with combined error
        corrupt_file(bak);
        auto fb_both_bad = load_save_file_with_fallback(slot);
        STRATUM_EXPECT_FALSE(fb_both_bad.has_value());
        if (!fb_both_bad) {
            STRATUM_EXPECT_EQ(fb_both_bad.error().code, ErrorCode::ParseError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_corrupt_det2_particles_crowd_and_script_pass4) {
    // Helper to patch a serialized STSV binary buffer's payload_bytes + FNV-1a header+payload checksum
    // cleanly so adversarial tests pass checksum verification and exercise decode_payload() directly.
    auto restamp_stsv = [](std::vector<uint8_t>& blob) {
        STRATUM_EXPECT_TRUE(blob.size() >= kSaveHeaderBytes);
        auto read_u32 = [&](size_t off) -> uint32_t {
            return static_cast<uint32_t>(blob[off + 0u]) |
                   (static_cast<uint32_t>(blob[off + 1u]) << 8u) |
                   (static_cast<uint32_t>(blob[off + 2u]) << 16u) |
                   (static_cast<uint32_t>(blob[off + 3u]) << 24u);
        };
        auto read_u64 = [&](size_t off) -> uint64_t {
            uint64_t v = 0ULL;
            for (size_t i = 0u; i < 8u; ++i) {
                v |= (static_cast<uint64_t>(blob[off + i]) << (i * 8u));
            }
            return v;
        };
        auto write_u64 = [&](size_t off, uint64_t v) {
            for (size_t i = 0u; i < 8u; ++i) {
                blob[off + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            }
        };
        SaveHeader hdr{};
        std::memcpy(hdr.magic, blob.data(), 4u);
        hdr.version = read_u32(4u);
        hdr.scene_hash = read_u64(8u);
        hdr.payload_bytes = static_cast<uint64_t>(blob.size() - kSaveHeaderBytes);
        hdr.timestamp_unix = read_u64(32u);
        const std::span<const uint8_t> payload_span(
            blob.data() + kSaveHeaderBytes, static_cast<size_t>(hdr.payload_bytes));
        hdr.checksum_fnv1a64 = compute_save_checksum(hdr, payload_span);
        write_u64(16u, hdr.payload_bytes);
        write_u64(24u, hdr.checksum_fnv1a64);
    };

    // 1. Bug 2: Corrupt DET2 particles (parent_cap=64, sub_slots=0, particles.size()=0, ring_cursor=99999)
    //    must be rejected by BOTH validate_save_data() AND deserialize_save_binary()!
    {
        SaveGameData bad = make_rich_sample_save();
        SaveParticleSystemState ps{};
        SaveParticleEmitterRuntime em{};
        em.entity_id = EntityId::from_path("test", "emitter0");
        em.entity_name = "Emitter0";
        em.parent_cap = 64u;
        em.sub_slots = 0u;
        em.ring_cursor = 99999u;
        em.alive_count = 0u;
        ps.emitters.push_back(em);
        bad.particles = ps;
        STRATUM_EXPECT_FALSE(validate_save_data(bad).has_value());

        // Also reject alive_count > particles.size() and sub_slots > 8
        SaveGameData bad_alive = bad;
        bad_alive.particles->emitters[0].parent_cap = 2u;
        bad_alive.particles->emitters[0].ring_cursor = 0u;
        bad_alive.particles->emitters[0].particles.resize(2u);
        bad_alive.particles->emitters[0].alive_count = 5u;
        STRATUM_EXPECT_FALSE(validate_save_data(bad_alive).has_value());

        SaveGameData bad_sub = bad;
        bad_sub.particles->emitters[0].parent_cap = 1u;
        bad_sub.particles->emitters[0].sub_slots = 9u;
        bad_sub.particles->emitters[0].ring_cursor = 0u;
        bad_sub.particles->emitters[0].particles.resize(10u);
        STRATUM_EXPECT_FALSE(validate_save_data(bad_sub).has_value());

        // Valid particles save -> mutate raw binary bytes for parent_cap=64, ring_cursor=99999 with 0 particles
        SaveGameData good = make_rich_sample_save();
        SaveParticleSystemState gps{};
        SaveParticleEmitterRuntime gem{};
        gem.entity_id = EntityId::from_path("test", "emitter_good");
        gem.entity_name = "EmitterGood";
        gem.parent_cap = 0u;
        gem.sub_slots = 0u;
        gem.ring_cursor = 0u;
        gem.alive_count = 0u;
        gps.emitters.push_back(gem);
        good.particles = gps;
        auto bin = serialize_save_binary(good);
        STRATUM_EXPECT_TRUE(bin.has_value());
        if (bin) {
            std::vector<uint8_t> tampered = *bin;
            const std::string needle = "EmitterGood";
            auto it = std::search(tampered.begin(), tampered.end(), needle.begin(), needle.end());
            STRATUM_EXPECT_TRUE(it != tampered.end());
            if (it != tampered.end()) {
                const size_t base = static_cast<size_t>(it - tampered.begin()) + needle.size();
                // Immediately after entity_name: parent_cap (u32), sub_slots (u32), ring_cursor (u32)
                auto patch_u32 = [&](size_t off, uint32_t v) {
                    tampered[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
                    tampered[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                    tampered[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
                    tampered[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
                };
                patch_u32(base + 0u, 64u);    // parent_cap = 64 (mismatching pcnt = 0)
                patch_u32(base + 8u, 99999u); // ring_cursor = 99999
                restamp_stsv(tampered);
                auto dec = deserialize_save_binary(tampered);
                STRATUM_EXPECT_FALSE(dec.has_value());
                if (!dec) {
                    STRATUM_EXPECT_EQ(dec.error().message.find("checksum"), std::string::npos);
                }
            }
        }
    }

    // 2. Bug 3: Corrupt DET2 crowd (max_agents=0xFFFFFFFF, handle=50000000, OOB waypoint_index)
    //    must be rejected by BOTH validate_save_data() AND deserialize_save_binary() with zero OOM!
    {
        SaveGameData bad = make_rich_sample_save();
        SaveCrowdState cr{};
        cr.max_agents = 0xFFFFFFFFu;
        SaveCrowdAgent ag{};
        ag.handle = 50000000u;
        ag.entity_id = EntityId::from_path("test", "crowd_bad");
        ag.entity_name = "CrowdBad";
        cr.agents.push_back(ag);
        bad.crowd = cr;
        STRATUM_EXPECT_FALSE(validate_save_data(bad).has_value());

        SaveGameData bad_wp = make_rich_sample_save();
        SaveCrowdState cr2{};
        cr2.max_agents = 4u;
        SaveCrowdAgent ag2{};
        ag2.handle = 0u;
        ag2.entity_id = EntityId::from_path("test", "crowd_wp");
        ag2.entity_name = "CrowdWp";
        ag2.waypoint_index = 7u; // > waypoints.size() == 0
        cr2.agents.push_back(ag2);
        bad_wp.crowd = cr2;
        STRATUM_EXPECT_FALSE(validate_save_data(bad_wp).has_value());

        // Patch raw valid-checksum DET2 binary for max_agents=0xFFFFFFFF & handle=50000000
        SaveGameData good = make_rich_sample_save();
        SaveCrowdState gcr{};
        gcr.max_agents = 8u;
        SaveCrowdAgent gag{};
        gag.handle = 0u;
        gag.entity_id = EntityId::from_path("test", "crowd_good");
        gag.entity_name = "CrowdGood";
        gcr.agents.push_back(gag);
        good.crowd = gcr;
        auto bin = serialize_save_binary(good);
        STRATUM_EXPECT_TRUE(bin.has_value());
        if (bin) {
            std::vector<uint8_t> tampered = *bin;
            const std::string needle = "CrowdGood";
            auto it = std::search(tampered.begin(), tampered.end(), needle.begin(), needle.end());
            STRATUM_EXPECT_TRUE(it != tampered.end());
            if (it != tampered.end()) {
                // Layout before entity_name bytes:
                // max_agents (4) + acnt (4) + handle (4) + entity_id (16) + name_len (4) = 32 bytes
                const size_t name_off = static_cast<size_t>(it - tampered.begin());
                STRATUM_EXPECT_TRUE(name_off >= 32u);
                auto patch_u32_vec = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
                    buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
                    buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                    buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
                    buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
                };

                // Case A: max_agents = 0xFFFFFFFF (caught by crowd header check in decode_payload)
                patch_u32_vec(tampered, name_off - 32u, 0xFFFFFFFFu);
                patch_u32_vec(tampered, name_off - 24u, 50000000u);
                restamp_stsv(tampered);
                auto dec = deserialize_save_binary(tampered);
                STRATUM_EXPECT_FALSE(dec.has_value());
                if (!dec) {
                    STRATUM_EXPECT_EQ(dec.error().message.find("checksum"), std::string::npos);
                }

                // Case B: valid max_agents = 8 with OOB handle = 50000000 (directly reaches ag.handle check)
                std::vector<uint8_t> bad_handle = *bin;
                patch_u32_vec(bad_handle, name_off - 24u, 50000000u);
                restamp_stsv(bad_handle);
                auto dec_handle = deserialize_save_binary(bad_handle);
                STRATUM_EXPECT_FALSE(dec_handle.has_value());
                if (!dec_handle) {
                    STRATUM_EXPECT_EQ(dec_handle.error().message.find("checksum"), std::string::npos);
                }

                // Case C: valid max_agents = 4096 and acnt = 4096 in a ~1KB buffer (directly reaches has_at_least)
                std::vector<uint8_t> trunc = *bin;
                patch_u32_vec(trunc, name_off - 32u, 4096u);
                patch_u32_vec(trunc, name_off - 28u, 4096u);
                restamp_stsv(trunc);
                auto dec_trunc = deserialize_save_binary(trunc);
                STRATUM_EXPECT_FALSE(dec_trunc.has_value());
                if (!dec_trunc) {
                    STRATUM_EXPECT_EQ(dec_trunc.error().message.find("checksum"), std::string::npos);
                }
            }
        }
    }

    // 3. Bug 4: hooks.restore_script_state MUST execute in Pass 4 AFTER all entities
    //    (including dynamically spawned ones with larger EntityIds) are in entity_map.by_id!
    {
        ecs::World world;
        EntityMap entity_map{};
        SaveGameData save = make_rich_sample_save();
        save.entities.clear();

        const EntityId id_a{0x0000000000004001ULL, 0x8000000000000001ULL};
        const EntityId id_b{0xFFFFFFFFFFFF4FFFULL, 0xBFFFFFFFFFFFFFFFULL};
        STRATUM_EXPECT_TRUE(id_a < id_b);

        SaveEntitySnapshot ent_a{};
        ent_a.id = id_a;
        ent_a.name = "ScriptOwnerA";
        ent_a.transform = SaveTransformState{};
        ent_a.script = SaveScriptState{};
        ent_a.script->script_id = 42ULL;
        ent_a.script->enabled = true;
        ent_a.script->has_extended_vm_state = true;
        ent_a.script->vm_entity_regs.assign(1u, id_b);
        ent_a.script->last_event_entity = id_b;

        SaveEntitySnapshot ent_b{};
        ent_b.id = id_b;
        ent_b.name = "DynamicTargetB";
        ent_b.transform = SaveTransformState{};

        save.entities.push_back(ent_a);
        save.entities.push_back(ent_b);

        bool script_hook_called = false;
        bool resolved_b_during_script_restore = false;
        SaveRestoreHooks hooks{};
        hooks.restore_script_state = [&](ecs::Entity, const SaveScriptState& sc) -> Status {
            script_hook_called = true;
            if (!sc.vm_entity_regs.empty()) {
                auto it = entity_map.by_id.find(sc.vm_entity_regs[0]);
                resolved_b_during_script_restore =
                    (it != entity_map.by_id.end() && world.is_alive(it->second));
            }
            return {};
        };

        auto res = restore_save_state(save, world, &entity_map, hooks);
        STRATUM_EXPECT_TRUE(res.has_value());
        STRATUM_EXPECT_TRUE(script_hook_called);
        STRATUM_EXPECT_TRUE(resolved_b_during_script_restore);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_save_game: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
