#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/destruction.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::world;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / std::format("tmp_{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

ecs::Entity spawn_floor_and_pillar(ecs::World& world,
                                   physics::PhysicsWorld& physics,
                                   assets::AssetRegistry& assets,
                                   Float3 pillar_pos,
                                   Float3 pillar_half_extents,
                                   scene::EntityId pillar_pid,
                                   bool add_floor = true) {
    const auto cube_res = assets.load_mesh("proc://cube");
    const uint64_t cube_id = cube_res.has_value() ? *cube_res : 0ULL;

    if (add_floor) {
        const ecs::Entity fl = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("TestGround");
        world.add_component(fl, nc);
        world.add_component(fl, ecs::PersistentIdComponent{0x17000001ULL, 0x00000001ULL});
        world.add_component(fl, ecs::TransformComponent{.position = Float3{0.0f, 0.0f, 0.0f}, .dirty = true});
        physics::BodyDesc bd{};
        bd.type = ecs::BodyType::Static;
        bd.collider.type = ecs::ShapeType::Plane;
        bd.collider.plane_normal = Vec3::unit_y();
        bd.collider.plane_offset = 0.0f;
        bd.collision_layer = 1u;
        bd.collision_mask = 0xFFFFFFFFu;
        bd.entity = fl;
        const physics::BodyHandle bh = physics.create_body(bd);
        physics.set_body_persistent_id(bh, 0x17000001ULL, 0x00000001ULL);
        ecs::RigidBodyDescComponent rbc{};
        rbc.type = ecs::BodyType::Static;
        rbc.mass = 0.0f;
        rbc.body_handle = bh;
        world.add_component(fl, rbc);
        ecs::ColliderDescComponent cdc{};
        cdc.shape = ecs::ShapeType::Plane;
        cdc.plane_normal = Float3{0.0f, 1.0f, 0.0f};
        cdc.collision_layer = 1u;
        cdc.collision_mask = 0xFFFFFFFFu;
        world.add_component(fl, cdc);
    }

    const ecs::Entity pe = world.create_entity();
    ecs::NameComponent nc{};
    nc.set_name("DestructiblePillar");
    world.add_component(pe, nc);
    world.add_component(pe, ecs::PersistentIdComponent{pillar_pid.hi, pillar_pid.lo});
    world.add_component(pe, ecs::TransformComponent{
        .position = pillar_pos,
        .scale = Float3{pillar_half_extents.x * 2.0f, pillar_half_extents.y * 2.0f, pillar_half_extents.z * 2.0f},
        .dirty = true
    });
    if (cube_id != 0ULL) {
        world.add_component(pe, ecs::MeshRendererComponent{
            .mesh_asset_id = cube_id,
            .bounds_min = Float3{-0.5f, -0.5f, -0.5f},
            .bounds_max = Float3{ 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(pe, ecs::MaterialComponent{
            .base_color = Float4{0.75f, 0.45f, 0.22f, 1.0f},
            .metallic = 0.2f,
            .roughness = 0.55f
        });
    }
    physics::BodyDesc pbd{};
    pbd.type = ecs::BodyType::Static;
    pbd.collider.type = ecs::ShapeType::Box;
    pbd.collider.half_extents = Vec3(pillar_half_extents);
    pbd.position = Vec3(pillar_pos);
    pbd.collision_layer = 1u;
    pbd.collision_mask = 0xFFFFFFFFu;
    pbd.entity = pe;
    const physics::BodyHandle pbh = physics.create_body(pbd);
    physics.set_body_persistent_id(pbh, pillar_pid.hi, pillar_pid.lo);
    ecs::RigidBodyDescComponent prb{};
    prb.type = ecs::BodyType::Static;
    prb.mass = 0.0f;
    prb.body_handle = pbh;
    world.add_component(pe, prb);
    ecs::ColliderDescComponent pcd{};
    pcd.shape = ecs::ShapeType::Box;
    pcd.half_extents = pillar_half_extents;
    pcd.collision_layer = 1u;
    pcd.collision_mask = 0xFFFFFFFFu;
    world.add_component(pe, pcd);
    return pe;
}

STRATUM_TEST(voronoi_fracture_determinism_mass_and_negative_inputs) {
    {
        auto p1 = generate_voronoi_fracture_pattern(Float3{0.8f, 2.0f, 0.8f}, 16u, 17017ULL, true);
        auto p2 = generate_voronoi_fracture_pattern(Float3{0.8f, 2.0f, 0.8f}, 16u, 17017ULL, true);
        auto p3 = generate_voronoi_fracture_pattern(Float3{0.8f, 2.0f, 0.8f}, 16u, 99999ULL, true);

        STRATUM_EXPECT_TRUE(p1.has_value());
        STRATUM_EXPECT_TRUE(p2.has_value());
        STRATUM_EXPECT_TRUE(p3.has_value());
        if (!p1 || !p2 || !p3) return;

        STRATUM_EXPECT_TRUE(*p1 == *p2);
        STRATUM_EXPECT_TRUE(*p1 != *p3);
        STRATUM_EXPECT_TRUE(p1->is_valid());
        STRATUM_EXPECT_EQ(p1->chunks.size(), 16u);
        STRATUM_EXPECT_TRUE(p1->grounded_chunk_count() > 0u);
        STRATUM_EXPECT_TRUE(p1->grounded_chunk_count() < 16u);

        double mass_sum = 0.0;
        for (const FractureChunkDesc& ch : p1->chunks) {
            STRATUM_EXPECT_TRUE(ch.mass_fraction > 0.0f);
            mass_sum += static_cast<double>(ch.mass_fraction);
            STRATUM_EXPECT_TRUE(!ch.neighbors.empty());
            // Verify symmetric adjacency graph
            for (uint32_t nb : ch.neighbors) {
                STRATUM_EXPECT_TRUE(nb < 16u);
                const auto& nb_list = p1->chunks[nb].neighbors;
                STRATUM_EXPECT_TRUE(std::find(nb_list.begin(), nb_list.end(), ch.chunk_index) != nb_list.end());
            }
        }
        STRATUM_EXPECT_NEAR(mass_sum, 1.0, 1e-5);

        // Negative & OOM chunk count / invalid half_extents rejections
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{1.0f, 1.0f, 1.0f}, 0u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{1.0f, 1.0f, 1.0f}, 1u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{1.0f, 1.0f, 1.0f}, 1000000u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{0.0f, 1.0f, 1.0f}, 8u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{-1.0f, 1.0f, 1.0f}, 8u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{qnan, 1.0f, 1.0f}, 8u, 1ULL).has_value());
        STRATUM_EXPECT_FALSE(generate_voronoi_fracture_pattern(Float3{inf, 1.0f, 1.0f}, 8u, 1ULL).has_value());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(structural_support_collapse_and_bounded_debris_pool) {
    {
        ecs::World world;
        physics::PhysicsWorld physics;
        assets::AssetRegistry assets;
        DestructionSystem destruction;
        EnvironmentInteractionSystem env;

        const Float3 half_ext{0.6f, 2.4f, 0.6f};
        const Float3 pillar_pos{0.0f, 2.4f, 0.0f};
        const ecs::Entity pillar = spawn_floor_and_pillar(
            world, physics, assets, pillar_pos, half_ext, scene::EntityId{0x17000002ULL, 0x00000010ULL});

        auto pat = generate_voronoi_fracture_pattern(half_ext, 16u, 5517ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        if (!pat) return;

        DestructibleDesc desc{};
        desc.max_health = 100.0f;
        desc.fracture_threshold = 25.0f;
        desc.total_mass = 120.0f;
        desc.material_tag = 1u;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(destruction.register_destructible(pillar, desc, world).has_value());

        // Cap debris pool strictly at 6 to exercise ring-buffer oldest-first eviction!
        destruction.set_max_active_debris(6u);
        destruction.set_debris_lifetime(1.0f);

        // Negative API validation: NaN / zero radius / negative damage rejected
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(destruction.apply_impact_damage(
            pillar, Vec3(0.0f, 0.2f, 0.0f), 0.0f, 50.0f, 10.0f, world, physics, &assets).has_value());
        STRATUM_EXPECT_FALSE(destruction.apply_impact_damage(
            pillar, Vec3(qnan, 0.2f, 0.0f), 1.0f, 50.0f, 10.0f, world, physics, &assets).has_value());
        STRATUM_EXPECT_FALSE(destruction.apply_impact_damage(
            pillar, Vec3(0.0f, 0.2f, 0.0f), 1.0f, -5.0f, 10.0f, world, physics, &assets).has_value());

        // Strike ONLY the bottom base support (y = 0.2m, tight radius 0.95m — upper chunks at y = 2.5..4.8m are NOT inside radius!)
        auto hit = destruction.apply_impact_damage(
            pillar, Vec3(0.0f, 0.20f, 0.0f), 0.95f, 150.0f, 14.0f, world, physics, &assets, nullptr, nullptr, &env, 1ULL);
        STRATUM_EXPECT_TRUE(hit.has_value());
        if (!hit) return;

        STRATUM_EXPECT_TRUE(hit->chunks_fractured_direct > 0u);
        STRATUM_EXPECT_TRUE(hit->chunks_collapsed_unsupported > 0u);
        STRATUM_EXPECT_TRUE(hit->structure_fully_destroyed);
        STRATUM_EXPECT_EQ(hit->debris_spawned, 16u);
        STRATUM_EXPECT_EQ(hit->debris_evicted, 10u);
        STRATUM_EXPECT_TRUE(destruction.active_debris_count() <= 6u);
        STRATUM_EXPECT_EQ(destruction.active_debris_count(), 6u);

        // Verify surviving debris chunks are real dynamic PhysicsWorld bodies moving under impulse + gravity
        float max_speed = 0.0f;
        for (const DebrisPieceInfo& dp : destruction.debris_pool()) {
            STRATUM_EXPECT_TRUE(world.is_alive(dp.entity));
            const auto* rb = world.get<ecs::RigidBodyDescComponent>(dp.entity);
            STRATUM_EXPECT_TRUE(rb != nullptr && physics.is_valid_body(rb->body_handle));
            if (rb) {
                max_speed = std::max(max_speed, length(physics.body_linear_velocity(rb->body_handle)));
            }
        }
        STRATUM_EXPECT_TRUE(max_speed > 0.2f);

        // Step physics + destruction lifetime past 1.0s (70 ticks @ 60Hz) -> ALL debris must expire & free cleanly!
        for (uint32_t t = 0u; t < 70u; ++t) {
            physics.step_fixed(1.0f / 60.0f);
            physics.sync_to_ecs(world);
            destruction.step(1.0f / 60.0f, world, physics, &env, static_cast<uint64_t>(t + 2u));
            env.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(destruction.active_debris_count(), 0u);
        STRATUM_EXPECT_EQ(destruction.total_debris_evicted(), 16ULL);
        STRATUM_EXPECT_EQ(world.alive_count(), 2u); // Floor + original (hidden) pillar only
        STRATUM_EXPECT_EQ(physics.stats().body_count, 2u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// Between loading and breaking, no entity uses the mesh of the pieces, so a streamed world may have thrown it away.
STRATUM_TEST(debris_keeps_a_mesh_after_unused_assets_are_evicted) {
    {
        ecs::World world;
        physics::PhysicsWorld physics;
        assets::AssetRegistry assets;
        DestructionSystem destruction;
        const Float3 half_ext{0.6f, 2.4f, 0.6f};
        const ecs::Entity pillar = spawn_floor_and_pillar(
            world, physics, assets, Float3{0.0f, 2.4f, 0.0f}, half_ext, scene::EntityId{0x17000003ULL, 0x00000010ULL});
        auto pat = generate_voronoi_fracture_pattern(half_ext, 16u, 5517ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        if (!pat) return;
        DestructibleDesc desc{};
        desc.pattern = *pat;
        desc.debris_mesh_asset_id = assets.register_mesh("proc://own_debris", assets::make_cube_mesh());
        STRATUM_EXPECT_TRUE(destruction.register_destructible(pillar, desc, world).has_value());

        std::unordered_set<uint64_t> keep_meshes;
        std::unordered_set<uint64_t> keep_textures;
        scene::collect_world_asset_refs(world, keep_meshes, keep_textures);
        (void)assets.evict_unused(keep_meshes, keep_textures);
        STRATUM_EXPECT_TRUE(assets.get_mesh(desc.debris_mesh_asset_id) == nullptr);

        auto hit = destruction.apply_impact_damage(
            pillar, Vec3(0.0f, 0.20f, 0.0f), 0.95f, 150.0f, 14.0f, world, physics, &assets);
        STRATUM_EXPECT_TRUE(hit.has_value() && hit->debris_spawned > 0u);
        for (const DebrisPieceInfo& piece : destruction.debris_pool()) {
            const auto* mr = world.get<ecs::MeshRendererComponent>(piece.entity);
            STRATUM_EXPECT_TRUE(mr != nullptr && assets.get_mesh(mr->mesh_asset_id) != nullptr);
        }
        destruction.clear(&world, &physics);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(dynamic_navmesh_breach_opens_blocked_corridor) {
    {
        ecs::World world;
        physics::PhysicsWorld physics;
        assets::AssetRegistry assets;
        DestructionSystem destruction;

        // Narrow corridor floor (x in [-6, 6], z in [-1.5, 1.5])
        nav::NavGeometryInput geom{};
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 6.0f, 1.5f);
        nav::NavMeshConfig ncfg{};
        ncfg.cell_size = 0.25f;
        ncfg.cell_height = 0.2f;
        ncfg.agent_radius = 0.35f;
        ncfg.agent_height = 1.8f;
        ncfg.tile_size_cells = 16;
        ncfg.bounds_min = Float3{-6.5f, -1.0f, -2.0f};
        ncfg.bounds_max = Float3{ 6.5f,  4.0f,  2.0f};

        nav::NavMesh navmesh;
        STRATUM_EXPECT_TRUE(navmesh.build(geom, ncfg).has_value());

        const Vec3 start_p(-4.5f, 0.0f, 0.0f);
        const Vec3 goal_p(4.5f, 0.0f, 0.0f);

        // Unobstructed corridor has a direct path
        auto open_path = nav::NavPathfinder::find_path(navmesh, start_p, goal_p);
        STRATUM_EXPECT_TRUE(open_path.has_value() && open_path->complete);

        // Place destructible barricade spanning full corridor width across x = 0
        const Float3 bar_he{0.6f, 1.0f, 1.8f};
        const ecs::Entity barricade = spawn_floor_and_pillar(
            world, physics, assets, Float3{0.0f, 1.0f, 0.0f}, bar_he,
            scene::EntityId{0x17000003ULL, 0x00000020ULL});

        ecs::NavObstacleComponent noc{};
        noc.shape = 0u;
        noc.half_extents = bar_he;
        noc.carve = true;
        world.add_component(barricade, noc);

        nav::NavObstacleManager obstacles;
        const uint32_t carved_tiles = obstacles.sync_from_ecs(navmesh, world);
        STRATUM_EXPECT_TRUE(carved_tiles > 0u);

        // BEFORE destruction: path across corridor MUST be completely blocked!
        auto blocked_path = nav::NavPathfinder::find_path(navmesh, start_p, goal_p);
        STRATUM_EXPECT_TRUE(!blocked_path.has_value() || !blocked_path->complete);

        auto pat = generate_voronoi_fracture_pattern(bar_he, 10u, 8817ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc desc{};
        desc.max_health = 80.0f;
        desc.fracture_threshold = 25.0f;
        desc.breach_fraction = 0.25f;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(destruction.register_destructible(barricade, desc, world).has_value());

        // Breach barricade via impact damage!
        auto hit = destruction.apply_impact_damage(
            barricade, Vec3(0.0f, 0.3f, 0.0f), 1.8f, 120.0f, 16.0f,
            world, physics, &assets, &navmesh, &obstacles, nullptr, 10ULL);
        STRATUM_EXPECT_TRUE(hit.has_value());
        STRATUM_EXPECT_TRUE(hit->navmesh_breached_now);
        STRATUM_EXPECT_EQ(obstacles.obstacle_count(), 0u);

        // Verify NavMeshBreached event emitted
        bool saw_breach_event = false;
        for (const DestructionEvent& ev : destruction.events()) {
            if (ev.kind == DestructionEventKind::NavMeshBreached) {
                saw_breach_event = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_breach_event);

        // AFTER destruction: path routes cleanly straight through breached opening!
        auto breached_path = nav::NavPathfinder::find_path(navmesh, start_p, goal_p);
        STRATUM_EXPECT_TRUE(breached_path.has_value() && breached_path->complete);
        if (breached_path && open_path) {
            STRATUM_EXPECT_NEAR(breached_path->total_length, open_path->total_length, 0.75f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(foliage_bending_springback_ripples_and_rank16_rebase_invariance) {
    {
        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ai = false;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());

        auto& env = session.environment_interaction();
        auto& destr = session.destruction();

        // Negative environment interaction checks
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(env.stamp_foliage_bend(Float3{qnan, 0.0f, 0.0f}, Float3{1.0f, 0.0f, 0.0f}, 2.0f, 1.0f).has_value());
        STRATUM_EXPECT_FALSE(env.stamp_foliage_bend(Float3{0.0f, 0.0f, 0.0f}, Float3{1.0f, 0.0f, 0.0f}, 0.0f, 1.0f).has_value());
        STRATUM_EXPECT_FALSE(env.emit_surface_ripple(Float3{0.0f, 0.0f, 0.0f}, 0.0f, 3.0f, 1.0f, 0.1f).has_value());
        STRATUM_EXPECT_FALSE(env.emit_surface_ripple(Float3{0.0f, 0.0f, 0.0f}, 5.0f, -1.0f, 1.0f, 0.1f).has_value());

        // 1. Stamp foliage bend & verify smooth spring-back
        STRATUM_EXPECT_TRUE(env.stamp_foliage_bend(
            Float3{2.0f, 0.0f, 3.0f}, Float3{1.0f, 0.0f, 0.0f}, 3.0f, 1.2f, 2.5f).has_value());
        const Vec3 b0 = env.sample_foliage_bend(Vec3(2.8f, 0.0f, 3.0f));
        STRATUM_EXPECT_TRUE(b0.x > 0.25f);
        STRATUM_EXPECT_TRUE(b0.y < 0.0f);

        terrain::FoliageInstance finst{};
        finst.position = Float3{2.8f, 0.0f, 3.0f};
        finst.rotation = Quat::identity();
        STRATUM_EXPECT_TRUE(terrain::apply_foliage_bend_to_instance(finst, env.foliage_bends()));
        STRATUM_EXPECT_NEAR(finst.position.x, 2.8f, 1e-6f); // root stays pinned!
        STRATUM_EXPECT_TRUE(std::abs(finst.rotation.w) < 0.995f);

        // 2. Emit expanding surface ripple & verify wavefront propagation + perturbed normal + mesh generation
        STRATUM_EXPECT_TRUE(env.emit_surface_ripple(
            Float3{0.0f, 0.0f, 0.0f}, 10.0f, 4.0f, 1.2f, 0.20f, 0.6f).has_value());
        for (int i = 0; i < 30; ++i) { // 0.5s -> wavefront at radius = 2.0m
            env.step(1.0f / 60.0f);
        }
        const float h_front = env.sample_ripple_height(Float2{2.0f, 0.0f});
        const float h_far = env.sample_ripple_height(Float2{9.5f, 0.0f});
        STRATUM_EXPECT_TRUE(std::abs(h_front) > 0.04f);
        STRATUM_EXPECT_TRUE(std::abs(h_front) > std::abs(h_far) * 5.0f);

        const Vec3 n_flank = env.sample_ripple_normal(Float2{2.3f, 0.0f});
        STRATUM_EXPECT_NEAR(length(n_flank), 1.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(n_flank.y > 0.5f && n_flank.y < 0.9999f);

        auto wmesh = env.build_water_ripple_mesh(Float3{0.0f, 0.0f, 0.0f}, Float2{3.0f, 3.0f}, 12u, 12u);
        STRATUM_EXPECT_TRUE(wmesh.has_value());
        if (wmesh) {
            STRATUM_EXPECT_EQ(wmesh->vertices.size(), 13u * 13u);
            STRATUM_EXPECT_TRUE(wmesh->aabb_max.y > 0.01f);
        }

        // 3. Rank 16 Floating-Origin Rebase Invariance across destructibles, debris, foliage bends, and ripples!
        const ecs::Entity pillar = spawn_floor_and_pillar(
            session.world(), session.physics(), session.assets(),
            Float3{5.0f, 1.0f, -2.0f}, Float3{0.5f, 1.0f, 0.5f},
            scene::EntityId{0x17000004ULL, 0x00000030ULL});
        auto pat = generate_voronoi_fracture_pattern(Float3{0.5f, 1.0f, 0.5f}, 8u, 1617ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc dd{};
        dd.pattern = *pat;
        STRATUM_EXPECT_TRUE(destr.register_destructible(pillar, dd, session.world()).has_value());
        STRATUM_EXPECT_TRUE(session.apply_destruction_impact(
            pillar, Vec3(5.0f, 0.2f, -2.0f), 1.2f, 100.0f, 10.0f).has_value());

        const Vec3 probe_bend_before(2.8f, 0.0f, 3.0f);
        const Float2 probe_rip_before{2.1f, 0.1f};
        const Vec3 bend_before = env.sample_foliage_bend(probe_bend_before);
        const float rip_h_before = env.sample_ripple_height(probe_rip_before);
        const Vec3 rip_n_before = env.sample_ripple_normal(probe_rip_before);
        const auto dview_before = destr.inspect(pillar);
        STRATUM_EXPECT_TRUE(dview_before.has_value());

        auto rebase_res = session.rebase_world_origin(WorldCoord3{4096.0, 0.0, -4096.0});
        STRATUM_EXPECT_TRUE(rebase_res.has_value());
        if (!rebase_res) return;
        const Vec3 shift = rebase_res->local_shift;

        const Vec3 bend_after = env.sample_foliage_bend(probe_bend_before + shift);
        const float rip_h_after = env.sample_ripple_height(Float2{probe_rip_before.x + shift.x, probe_rip_before.y + shift.z});
        const Vec3 rip_n_after = env.sample_ripple_normal(Float2{probe_rip_before.x + shift.x, probe_rip_before.y + shift.z});
        const auto dview_after = destr.inspect(pillar);

        STRATUM_EXPECT_NEAR(bend_after.x, bend_before.x, 1e-4f);
        STRATUM_EXPECT_NEAR(bend_after.y, bend_before.y, 1e-4f);
        STRATUM_EXPECT_NEAR(bend_after.z, bend_before.z, 1e-4f);
        STRATUM_EXPECT_NEAR(rip_h_after, rip_h_before, 1e-4f);
        STRATUM_EXPECT_NEAR(rip_n_after.x, rip_n_before.x, 5e-4f);
        STRATUM_EXPECT_NEAR(rip_n_after.y, rip_n_before.y, 5e-4f);
        STRATUM_EXPECT_NEAR(rip_n_after.z, rip_n_before.z, 5e-4f);
        if (dview_before && dview_after) {
            STRATUM_EXPECT_NEAR(dview_after->anchor_pos.x, dview_before->anchor_pos.x + shift.x, 1e-3f);
            STRATUM_EXPECT_NEAR(dview_after->anchor_pos.z, dview_before->anchor_pos.z + shift.z, 1e-3f);
        }

        // Continue stepping until bends spring back and ripples dissipate cleanly to 0
        for (int i = 0; i < 600; ++i) {
            env.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(env.active_foliage_bend_count(), 0u);
        STRATUM_EXPECT_EQ(env.active_surface_ripple_count(), 0u);
        session.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(deterministic_network_wire_replication_and_negative_packets) {
    {
        // Setup identical server and client worlds
        ecs::World srv_world, cli_world;
        physics::PhysicsWorld srv_phys, cli_phys;
        assets::AssetRegistry srv_assets, cli_assets;
        DestructionSystem srv_destr, cli_destr;

        const Float3 pos{0.0f, 1.5f, 0.0f};
        const Float3 he{0.6f, 1.5f, 0.6f};
        const scene::EntityId pid{0x17000005ULL, 0x00000040ULL};
        const ecs::Entity srv_ent = spawn_floor_and_pillar(srv_world, srv_phys, srv_assets, pos, he, pid);
        const ecs::Entity cli_ent = spawn_floor_and_pillar(cli_world, cli_phys, cli_assets, pos, he, pid);

        auto pat = generate_voronoi_fracture_pattern(he, 12u, 4217ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc desc{};
        desc.max_health = 100.0f;
        desc.fracture_threshold = 25.0f;
        desc.net_id = 9017u;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(srv_destr.register_destructible(srv_ent, desc, srv_world).has_value());
        STRATUM_EXPECT_TRUE(cli_destr.register_destructible(cli_ent, desc, cli_world).has_value());

        // Server applies impact
        auto srv_hit = srv_destr.apply_impact_damage(
            srv_ent, Vec3(0.0f, 0.25f, 0.0f), 1.2f, 140.0f, 15.0f,
            srv_world, srv_phys, &srv_assets, nullptr, nullptr, nullptr, 25ULL);
        STRATUM_EXPECT_TRUE(srv_hit.has_value());

        // Encode server fracture event onto deterministic wire bytes
        std::vector<DestructionEvent> tx_events;
        for (const DestructionEvent& ev : srv_destr.events()) {
            if (ev.kind == DestructionEventKind::ChunkFractured ||
                ev.kind == DestructionEventKind::StructuralCollapse) {
                tx_events.push_back(ev);
            }
        }
        STRATUM_EXPECT_EQ(tx_events.size(), 1u);

        std::vector<uint8_t> wire(1024u, 0u);
        network::SpanWriter writer(wire);
        STRATUM_EXPECT_TRUE(write_destruction_event_batch(writer, tx_events).has_value());
        const auto packet_span = writer.written();
        STRATUM_EXPECT_EQ(packet_span.size(), 2u + kDestructionEventWireBytes);

        // Decode on client and verify exact field round-trip
        std::vector<DestructionEvent> rx_events;
        network::ByteReader reader(packet_span);
        STRATUM_EXPECT_TRUE(read_destruction_event_batch(reader, rx_events).has_value());
        STRATUM_EXPECT_EQ(rx_events.size(), 1u);
        STRATUM_EXPECT_EQ(rx_events[0].event_id, tx_events[0].event_id);
        STRATUM_EXPECT_EQ(rx_events[0].net_id, 9017u);
        STRATUM_EXPECT_EQ(rx_events[0].fracture_seed, tx_events[0].fracture_seed);

        // Client reproduces identical fracture + debris simulation!
        auto cli_hit = cli_destr.apply_replicated_event(rx_events[0], cli_world, cli_phys, &cli_assets);
        STRATUM_EXPECT_TRUE(cli_hit.has_value());
        for (int i = 0; i < 30; ++i) {
            srv_phys.step_fixed(1.0f / 60.0f);
            srv_phys.sync_to_ecs(srv_world);
            srv_destr.step(1.0f / 60.0f, srv_world, srv_phys);
            cli_phys.step_fixed(1.0f / 60.0f);
            cli_phys.sync_to_ecs(cli_world);
            cli_destr.step(1.0f / 60.0f, cli_world, cli_phys);
        }
        STRATUM_EXPECT_EQ(cli_destr.compute_state_hash(&cli_world), srv_destr.compute_state_hash(&srv_world));
        STRATUM_EXPECT_EQ(cli_phys.compute_state_hash(), srv_phys.compute_state_hash());

        // Negative wire codec tests: NaN, truncated, invalid enum, huge batch count
        DestructionEvent nan_ev = tx_events[0];
        nan_ev.world_pos.x = std::numeric_limits<float>::quiet_NaN();
        {
            std::vector<uint8_t> tmp(256u, 0u);
            network::SpanWriter nw(tmp);
            STRATUM_EXPECT_FALSE(write_destruction_event(nw, nan_ev).has_value());
        }
        {
            // Truncated payload
            network::ByteReader tr(packet_span.subspan(0u, packet_span.size() - 5u));
            std::vector<DestructionEvent> dummy;
            STRATUM_EXPECT_FALSE(read_destruction_event_batch(tr, dummy).has_value());
        }
        {
            // Corrupt NaN directly on wire bytes
            std::vector<uint8_t> bad(packet_span.begin(), packet_span.end());
            // world_pos.x starts at offset 2 + 8 + 8 + 1 + 8 + 8 + 4 + 4 + 4 + 4 = 51
            network::write_f32_le(bad.data() + 51u, std::numeric_limits<float>::quiet_NaN());
            network::ByteReader br(bad);
            std::vector<DestructionEvent> dummy;
            STRATUM_EXPECT_FALSE(read_destruction_event_batch(br, dummy).has_value());
        }
        {
            // Corrupt invalid enum kind = 99 at offset 2 + 16 = 18
            std::vector<uint8_t> bad(packet_span.begin(), packet_span.end());
            bad[18u] = 99u;
            network::ByteReader br(bad);
            std::vector<DestructionEvent> dummy;
            STRATUM_EXPECT_FALSE(read_destruction_event_batch(br, dummy).has_value());
        }
        {
            // Huge count header (65000 > kMaxDestructionWireEvents)
            std::vector<uint8_t> huge(16u, 0u);
            network::write_u16_le(huge.data(), 65000u);
            network::ByteReader br(huge);
            std::vector<DestructionEvent> dummy;
            STRATUM_EXPECT_FALSE(read_destruction_event_batch(br, dummy).has_value());
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cross_fps_det2_save_load_mid_collapse_and_backward_compat) {
    TempDirGuard tmp("destr_det2");
    const fs::path bin_slot = tmp.path / "mid_collapse.stsave";
    const fs::path json_slot = tmp.path / "mid_collapse.stsave.json";

    auto make_test_scene_doc = []() -> scene::SceneDocument {
        static constexpr std::string_view kSceneSrc = R"(
scene "DestructionDet2TestScene" {
  version: 2
  settings { gravity: [0, -9.81, 0] }
  entity "TestGround" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    physics: { body: static, mass: 0, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0, collision_layer: 1, collision_mask: 255 }
  }
  entity "DestructiblePillar" {
    pos: [0, 1.8, 0], scale: [1.2, 3.6, 1.2]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.6, 1.8, 0.6], collision_layer: 1, collision_mask: 255 }
  }
}
)";
        auto parsed = scene::parse_stscene(kSceneSrc);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        return parsed ? std::move(*parsed) : scene::SceneDocument{};
    };

    auto run_scenario = [&](uint32_t fps,
                            bool save_mid,
                            bool reload_mid_bin,
                            bool reload_mid_json,
                            uint64_t& out_mid_hash) -> uint64_t {
        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ai = false;
        scfg.rng_seed = 0x171717ULL;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(session.load_scene_document(make_test_scene_doc()).has_value());

        const Float3 he{0.6f, 1.8f, 0.6f};
        auto pit = session.entity_map().entities.find("DestructiblePillar");
        STRATUM_EXPECT_TRUE(pit != session.entity_map().entities.end());
        const ecs::Entity pillar = (pit != session.entity_map().entities.end()) ? pit->second : ecs::Entity::null();
        auto pat = generate_voronoi_fracture_pattern(he, 12u, 71717ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc desc{};
        desc.max_health = 100.0f;
        desc.fracture_threshold = 30.0f;
        desc.total_mass = 90.0f;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(session.destruction().register_destructible(pillar, desc, session.world()).has_value());
        session.destruction().set_max_active_debris(24u);
        session.destruction().set_debris_lifetime(5.0f);

        const float frame_dt = 1.0f / static_cast<float>(fps);
        const uint64_t mid_tick = 36ULL;
        const uint64_t total_ticks = 90ULL;
        bool impact_done = false;
        bool mid_done = false;

        runtime::SimulationStepCallbacks cbs{};
        cbs.on_fixed_update = [&](float) {
            const uint64_t t = session.clock().fixed_tick();
            if (t == 12ULL && !impact_done) {
                impact_done = true;
                STRATUM_EXPECT_TRUE(session.apply_destruction_impact(
                    pillar, Vec3(0.0f, 0.25f, 0.0f), 1.4f, 140.0f, 14.0f).has_value());
                STRATUM_EXPECT_TRUE(session.environment_interaction().stamp_foliage_bend(
                    Float3{1.0f, 0.0f, 1.0f}, Float3{1.0f, 0.0f, 0.0f}, 2.5f, 1.1f, 1.8f).has_value());
                STRATUM_EXPECT_TRUE(session.environment_interaction().emit_surface_ripple(
                    Float3{0.0f, 0.0f, 0.0f}, 8.0f, 3.0f, 1.0f, 0.16f, 0.7f).has_value());
            }
        };

        auto advance_to = [&](uint64_t target) {
            session.set_target_tick(target);
            uint32_t guard = 0u;
            while (!session.target_tick_reached() && guard < 2000u) {
                ++guard;
                STRATUM_EXPECT_TRUE(session.step_frame_simulation(frame_dt, cbs).has_value());
            }
            STRATUM_EXPECT_EQ(session.clock().fixed_tick(), target);
        };

        advance_to(mid_tick);
        out_mid_hash = session.compute_simulation_state_hash();
        STRATUM_EXPECT_TRUE(session.destruction().active_debris_count() > 0u);
        STRATUM_EXPECT_TRUE(session.environment_interaction().active_foliage_bend_count() > 0u);
        STRATUM_EXPECT_TRUE(session.environment_interaction().active_surface_ripple_count() > 0u);

        if (save_mid) {
            STRATUM_EXPECT_TRUE(session.save_to_slot(bin_slot, {}, scene::SaveFormat::Binary, false).has_value());
            STRATUM_EXPECT_TRUE(session.save_to_slot(json_slot, {}, scene::SaveFormat::Json, false).has_value());
        }
        if (reload_mid_bin || reload_mid_json) {
            mid_done = true;
            // Mutate 15 throwaway ticks so live state diverges completely before reload
            session.clear_target_tick();
            for (int k = 0; k < 15; ++k) {
                STRATUM_EXPECT_TRUE(session.step_exact_ticks(1u, cbs).has_value());
            }
            STRATUM_EXPECT_NE(session.compute_simulation_state_hash(), out_mid_hash);
            const fs::path& src = reload_mid_bin ? bin_slot : json_slot;
            const auto fmt = reload_mid_bin ? scene::SaveFormat::Binary : scene::SaveFormat::Json;
            STRATUM_EXPECT_TRUE(session.load_from_slot(src, nullptr, nullptr, fmt).has_value());
            STRATUM_EXPECT_EQ(session.compute_simulation_state_hash(), out_mid_hash);
        }
        (void)mid_done;

        advance_to(total_ticks);
        const uint64_t final_h = session.compute_simulation_state_hash();
        session.shutdown();
        return final_h;
    };

    uint64_t mid30 = 0ULL, mid60 = 0ULL, mid120 = 0ULL, mid240 = 0ULL, mid_bin = 0ULL, mid_json = 0ULL;
    const uint64_t h60 = run_scenario(60u, true, false, false, mid60);
    const uint64_t h30 = run_scenario(30u, false, false, false, mid30);
    const uint64_t h120 = run_scenario(120u, false, false, false, mid120);
    const uint64_t h240 = run_scenario(240u, false, false, false, mid240);
    const uint64_t h_bin = run_scenario(60u, false, true, false, mid_bin);
    const uint64_t h_json = run_scenario(120u, false, false, true, mid_json);

    STRATUM_EXPECT_EQ(mid30, mid60);
    STRATUM_EXPECT_EQ(mid120, mid60);
    STRATUM_EXPECT_EQ(mid240, mid60);
    STRATUM_EXPECT_EQ(h30, h60);
    STRATUM_EXPECT_EQ(h120, h60);
    STRATUM_EXPECT_EQ(h240, h60);
    STRATUM_EXPECT_EQ(h_bin, h60);
    STRATUM_EXPECT_EQ(h_json, h60);

    // Pre-Rank-17 backward compatibility + corrupt DET2 rejection tests
    {
        auto loaded_bin = scene::load_save_file(bin_slot);
        STRATUM_EXPECT_TRUE(loaded_bin.has_value());
        if (!loaded_bin) return;
        STRATUM_EXPECT_TRUE(loaded_bin->destruction_env.has_value());

        // 1. Pre-Rank-17 save (destruction_env cleared) round-trips cleanly and loads into live session clearing Rank 17 state
        scene::SaveGameData legacy_save = *loaded_bin;
        legacy_save.destruction_env.reset();
        auto legacy_bytes = scene::serialize_save_binary(legacy_save);
        STRATUM_EXPECT_TRUE(legacy_bytes.has_value());
        if (legacy_bytes) {
            auto decoded_legacy = scene::deserialize_save_binary(*legacy_bytes);
            STRATUM_EXPECT_TRUE(decoded_legacy.has_value());
            if (decoded_legacy) {
                STRATUM_EXPECT_FALSE(decoded_legacy->destruction_env.has_value());
                runtime::SimulationSession leg_sess;
                runtime::SimulationSessionConfig lcfg{};
                lcfg.enable_audio = false;
                lcfg.enable_scripts = false;
                lcfg.enable_ai = false;
                STRATUM_EXPECT_TRUE(leg_sess.init(lcfg).has_value());
                STRATUM_EXPECT_TRUE(leg_sess.load_scene_document(make_test_scene_doc()).has_value());
                STRATUM_EXPECT_TRUE(leg_sess.environment_interaction().emit_surface_ripple(
                    Float3{0.0f, 0.0f, 0.0f}, 5.0f, 2.0f, 1.0f, 0.1f).has_value());
                STRATUM_EXPECT_TRUE(leg_sess.apply_save_data(*decoded_legacy).has_value());
                STRATUM_EXPECT_TRUE(leg_sess.destruction().empty());
                STRATUM_EXPECT_TRUE(leg_sess.environment_interaction().empty());
                leg_sess.shutdown();
            }
        }

        // 2. Corrupt NaN chunk_health in SaveGameData -> rejected by validate_save_data & serialize_save_binary
        scene::SaveGameData nan_save = *loaded_bin;
        nan_save.destruction_env->destructibles[0].chunk_health[0] = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(scene::validate_save_data(nan_save).has_value());
        STRATUM_EXPECT_FALSE(scene::serialize_save_binary(nan_save).has_value());

        // 3. OOM huge chunk_count in SaveGameData -> rejected cleanly
        scene::SaveGameData oom_save = *loaded_bin;
        oom_save.destruction_env->destructibles[0].chunk_count = 999999u;
        STRATUM_EXPECT_FALSE(scene::validate_save_data(oom_save).has_value());

        // 4. Bit-flip corruption in binary save -> rejected with ParseError
        auto good_bytes = scene::serialize_save_binary(*loaded_bin);
        STRATUM_EXPECT_TRUE(good_bytes.has_value());
        if (good_bytes && good_bytes->size() > scene::kSaveHeaderBytes + 8u) {
            std::vector<uint8_t> corrupt = *good_bytes;
            corrupt[corrupt.size() - 4u] ^= 0x5Au;
            auto bad_dec = scene::deserialize_save_binary(corrupt);
            STRATUM_EXPECT_FALSE(bad_dec.has_value());

            // Truncated binary save -> rejected cleanly
            auto trunc_dec = scene::deserialize_save_binary(
                std::span<const uint8_t>(good_bytes->data(), good_bytes->size() - 16u));
            STRATUM_EXPECT_FALSE(trunc_dec.has_value());
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rebased_navmesh_breach_transactional_rollback_and_external_debris_cleanup) {
    // 1. Rebased NavMesh breach (both NavObstacleManager & fallback rebuild_tiles_in_bounds)
    //    and rebased pre-breach save/reload re-carve at the exact offset position.
    {
        ecs::World world;
        physics::PhysicsWorld physics;
        assets::AssetRegistry assets;
        DestructionSystem destruction;

        // Build NavMesh centered near (0, 0, 0) in nav-build space
        nav::NavGeometryInput geom{};
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 8.0f, 8.0f);
        nav::NavMesh nm;
        nav::NavMeshConfig ncfg{};
        ncfg.cell_size = 0.4f;
        ncfg.cell_height = 0.2f;
        ncfg.agent_radius = 0.35f;
        ncfg.agent_height = 1.8f;
        ncfg.tile_size_cells = 16;
        ncfg.bounds_min = Float3{-8.5f, -1.0f, -8.5f};
        ncfg.bounds_max = Float3{ 8.5f,  4.0f,  8.5f};
        STRATUM_EXPECT_TRUE(nm.build(geom, ncfg).has_value());

        const Float3 wall_he{0.55f, 1.0f, 7.2f};
        const ecs::Entity wall = world.create_entity();
        world.add_component(wall, ecs::PersistentIdComponent{0x17BB0001ULL, 0x00000001ULL});
        world.add_component(wall, ecs::TransformComponent{
            .position = Float3{0.0f, 1.0f, 0.0f}, .dirty = true
        });
        world.add_component(wall, ecs::NavObstacleComponent{
            .shape = 0u,
            .half_extents = wall_he,
            .carve = true,
            .obstacle_handle = nav::kInvalidNavObstacle
        });

        nav::NavObstacleManager obs_mgr;
        (void)obs_mgr.sync_from_ecs(nm, world);

        auto pat = generate_voronoi_fracture_pattern(wall_he, 8u, 7717ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc desc{};
        desc.max_health = 100.0f;
        desc.fracture_threshold = 20.0f;
        desc.breach_fraction = 0.25f;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(destruction.register_destructible(wall, desc, world).has_value());

        // Rebase floating origin by (+4096, 0, -2048): local coords shift by (-4096, 0, +2048)
        const WorldCoord3 new_origin{4096.0, 0.0, -2048.0};
        const Vec3 local_shift(-4096.0f, 0.0f, 2048.0f);
        nm.set_query_origin_world(new_origin);
        destruction.rebase_origin(local_shift);
        if (auto* tf = world.get<ecs::TransformComponent>(wall)) {
            tf->position = (Vec3(tf->position) + local_shift).to_float3();
            tf->dirty = true;
        }

        const Vec3 start_local = Vec3(-5.0f, 0.0f, 0.0f) + local_shift;
        const Vec3 end_local   = Vec3( 5.0f, 0.0f, 0.0f) + local_shift;
        auto blocked_pre = nav::NavPathfinder::find_path(nm, start_local, end_local);
        const bool blocked_before = (!blocked_pre.has_value() || !blocked_pre->complete || blocked_pre->total_length > 13.5f);
        STRATUM_EXPECT_TRUE(blocked_before);

        // Capture pre-breach snapshot while rebased
        const DestructionSystemSnapshot pre_breach_snap = destruction.capture_snapshot(world);

        // Fracture & breach while rebased -> obstacle handle cleared & path opens!
        auto hit = destruction.apply_impact_damage(
            wall, Vec3(0.0f, 0.5f, 0.0f) + local_shift, 4.0f, 200.0f, 10.0f,
            world, physics, &assets, &nm, &obs_mgr, nullptr, 1ULL);
        STRATUM_EXPECT_TRUE(hit.has_value());
        STRATUM_EXPECT_TRUE(hit->navmesh_breached_now);
        auto open_post = nav::NavPathfinder::find_path(nm, start_local, end_local);
        STRATUM_EXPECT_TRUE(open_post.has_value() && open_post->complete);
        if (open_post) {
            STRATUM_EXPECT_TRUE(open_post->total_length < 11.5f);
        }

        // Restore pre-breach snapshot while rebased -> obstacle MUST re-carve in nav-build space
        // (using tf->position + navmesh->query_origin_offset()) so the wall blocks again!
        STRATUM_EXPECT_TRUE(destruction.restore_snapshot(pre_breach_snap, world, physics, &nm, &obs_mgr).has_value());
        auto reblocked = nav::NavPathfinder::find_path(nm, start_local, end_local);
        const bool blocked_after_restore = (!reblocked.has_value() || !reblocked->complete || reblocked->total_length > 13.5f);
        STRATUM_EXPECT_TRUE(blocked_after_restore);

        // Also test fallback rebuild_tiles_in_bounds path (no NavObstacleManager) while rebased
        const ecs::Entity wall2 = world.create_entity();
        world.add_component(wall2, ecs::PersistentIdComponent{0x17BB0002ULL, 0x00000002ULL});
        world.add_component(wall2, ecs::TransformComponent{
            .position = (Vec3(0.0f, 1.0f, 0.0f) + local_shift).to_float3(), .dirty = true
        });
        DestructibleDesc desc2 = desc;
        desc2.nav_obstacle_handle = nav::kInvalidNavObstacle;
        desc2.nav_obstacle_bounds = AABB{
            Vec3(-1.0f, 0.0f, -1.0f) + local_shift,
            Vec3( 1.0f, 2.0f,  1.0f) + local_shift
        };
        STRATUM_EXPECT_TRUE(destruction.register_destructible(wall2, desc2, world).has_value());
        auto hit2 = destruction.apply_impact_damage(
            wall2, Vec3(0.0f, 0.5f, 0.0f) + local_shift, 4.0f, 200.0f, 8.0f,
            world, physics, &assets, &nm, nullptr, nullptr, 2ULL);
        STRATUM_EXPECT_TRUE(hit2.has_value() && hit2->navmesh_breached_now);

        // 2. External debris ECS entity destruction MUST still destroy cached PhysicsWorld body!
        STRATUM_EXPECT_TRUE(destruction.active_debris_count() > 0u);
        const DebrisPieceInfo victim = destruction.debris_pool().front();
        STRATUM_EXPECT_TRUE(victim.body_handle != physics::kInvalidBody);
        STRATUM_EXPECT_TRUE(physics.is_valid_body(victim.body_handle));
        const uint32_t bodies_before = physics.stats().body_count;
        world.destroy_entity(victim.entity);
        STRATUM_EXPECT_FALSE(world.is_alive(victim.entity));
        destruction.step(1.0f / 60.0f, world, physics, nullptr, 3ULL);
        STRATUM_EXPECT_FALSE(physics.is_valid_body(victim.body_handle));
        STRATUM_EXPECT_EQ(physics.stats().body_count, bodies_before - 1u);

        destruction.clear(&world, &physics);
        STRATUM_EXPECT_EQ(destruction.active_debris_count(), 0u);
    }

    // 3. Transactional DET2 rollback on corrupt/out-of-range destruction payload
    //    AND SimulationSession::reset_simulation_for_play() debris/proxy cleanup!
    {
        static constexpr std::string_view kSceneSrc = R"(
scene "DestrRollbackScene" {
  version: 2
  settings { gravity: [0, -9.81, 0] }
  entity "Ground" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
    physics: { body: static, mass: 0, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0, collision_layer: 1, collision_mask: 255 }
  }
  entity "Pillar" {
    pos: [0, 1.5, 0], scale: [1.0, 3.0, 1.0]
    mesh: "proc://cube"
    physics: { body: static, mass: 0, shape: box, half_extents: [0.5, 1.5, 0.5], collision_layer: 1, collision_mask: 255 }
  }
}
)";
        auto doc = scene::parse_stscene(kSceneSrc);
        STRATUM_EXPECT_TRUE(doc.has_value());
        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        scfg.enable_ai = false;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());
        STRATUM_EXPECT_TRUE(session.load_scene_document(*doc).has_value());

        const uint32_t base_body_count = session.physics().stats().body_count;
        const size_t base_alive_count = session.world().alive_count();

        auto pit = session.entity_map().entities.find("Pillar");
        STRATUM_EXPECT_TRUE(pit != session.entity_map().entities.end());
        const ecs::Entity pillar = pit->second;
        auto pat = generate_voronoi_fracture_pattern(Float3{0.5f, 1.5f, 0.5f}, 10u, 8818ULL, true);
        STRATUM_EXPECT_TRUE(pat.has_value());
        DestructibleDesc desc{};
        desc.max_health = 100.0f;
        desc.fracture_threshold = 30.0f;
        desc.pattern = *pat;
        STRATUM_EXPECT_TRUE(session.destruction().register_destructible(pillar, desc, session.world()).has_value());
        auto hit = session.apply_destruction_impact(pillar, Vec3(0.0f, 0.3f, 0.0f), 1.0f, 80.0f, 10.0f);
        STRATUM_EXPECT_TRUE(hit.has_value() && hit->debris_spawned > 0u);
        STRATUM_EXPECT_TRUE(session.environment_interaction().emit_surface_ripple(
            Float3{0.0f, 0.0f, 0.0f}, 6.0f, 2.0f, 1.0f, 0.1f).has_value());

        auto cap = session.capture_save_data();
        STRATUM_EXPECT_TRUE(cap.has_value() && cap->destruction_env.has_value());
        const uint64_t live_hash_before = session.compute_simulation_state_hash();
        const uint64_t destr_hash_before = session.destruction().compute_state_hash(&session.world());
        const uint64_t env_hash_before = session.environment_interaction().compute_state_hash();

        // Crafted save with oversized pattern_half_extents (> 1000.0f) -> rejected & live world untouched!
        scene::SaveGameData bad_save = *cap;
        bad_save.destruction_env->destructibles[0].pattern_half_extents = Float3{5000.0f, 1.0f, 1.0f};
        STRATUM_EXPECT_FALSE(scene::validate_save_data(bad_save).has_value());
        STRATUM_EXPECT_FALSE(session.apply_save_data(bad_save).has_value());
        STRATUM_EXPECT_EQ(session.compute_simulation_state_hash(), live_hash_before);
        STRATUM_EXPECT_EQ(session.destruction().compute_state_hash(&session.world()), destr_hash_before);
        STRATUM_EXPECT_EQ(session.environment_interaction().compute_state_hash(), env_hash_before);

        // reset_simulation_for_play() MUST clean up spawned debris entities, intact proxies & physics bodies!
        STRATUM_EXPECT_TRUE(session.physics().stats().body_count > base_body_count);
        STRATUM_EXPECT_TRUE(session.world().alive_count() > base_alive_count);
        session.reset_simulation_for_play();
        STRATUM_EXPECT_TRUE(session.destruction().empty());
        STRATUM_EXPECT_EQ(session.physics().stats().body_count, base_body_count);
        STRATUM_EXPECT_EQ(session.world().alive_count(), base_alive_count);
        session.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_destruction_env_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
