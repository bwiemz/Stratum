#include "stratum/assets/asset_registry.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
        path = core::os_temp_dir() /
               ("stratum_world_part_test_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_solid_ppm(const std::filesystem::path& p, uint8_t r, uint8_t g, uint8_t b, uint32_t dim = 32u) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    const std::string hdr = std::format("P6\n{} {}\n255\n", dim, dim);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::vector<uint8_t> px(static_cast<size_t>(dim) * dim * 3u);
    for (size_t i = 0u; i < static_cast<size_t>(dim) * dim; ++i) {
        px[i * 3u + 0u] = r;
        px[i * 3u + 1u] = g;
        px[i * 3u + 2u] = b;
    }
    ofs.write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size()));
}

void write_unit_cube_obj(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << "v -0.5 -0.5 0.5\n"
        << "v 0.5 -0.5 0.5\n"
        << "v 0.5 0.5 0.5\n"
        << "v -0.5 0.5 0.5\n"
        << "v -0.5 -0.5 -0.5\n"
        << "v 0.5 -0.5 -0.5\n"
        << "v 0.5 0.5 -0.5\n"
        << "v -0.5 0.5 -0.5\n"
        << "f 1 2 3 4\n"
        << "f 5 8 7 6\n"
        << "f 1 5 6 2\n"
        << "f 4 3 7 8\n"
        << "f 2 6 7 3\n"
        << "f 1 4 8 5\n";
}

// Builds a rich 4x4 (16-cell) source SceneDocument with unique per-cell file textures & meshes,
// a parent-child hierarchy in cell (0,0), and a dynamic Rover rigid body in cell (0,0).
scene::SceneDocument make_4x4_world_scene(const std::filesystem::path& src_dir, float cell_size_m) {
    scene::SceneDocument doc{};
    doc.schema_version = scene::kCurrentSceneSchemaVersion;
    doc.name = "Grid4x4World";
    doc.settings.gravity = Float3{0.0f, -9.81f, 0.0f};

    scene::SceneCamera cam{};
    cam.name = "MainCam";
    cam.pos = Float3{cell_size_m * 0.5f, 12.0f, cell_size_m * 0.5f + 16.0f};
    cam.look_at = Float3{cell_size_m * 0.5f, 1.0f, cell_size_m * 0.5f};
    cam.primary = true;
    doc.cameras.push_back(cam);

    scene::SceneLight sun{};
    sun.name = "Sun";
    sun.type = "directional";
    sun.dir = Float3{-0.4f, -1.0f, -0.3f};
    doc.lights.push_back(sun);

    // Always-resident global ground plane
    {
        scene::SceneEntity floor{};
        floor.name = "GlobalFloor";
        floor.pos = Float3{0.0f, 0.0f, 0.0f};
        floor.scale = Float3{256.0f, 1.0f, 256.0f};
        floor.mesh = "proc://plane";
        scene::SceneMaterial m{};
        m.albedo = Float4{0.35f, 0.38f, 0.42f, 1.0f};
        floor.material = m;
        scene::ScenePhysics ph{};
        ph.body = ecs::BodyType::Static;
        ph.shape = ecs::ShapeType::Plane;
        floor.physics = ph;
        doc.entities.push_back(std::move(floor));
    }

    for (int32_t cz = 0; cz < 4; ++cz) {
        for (int32_t cx = 0; cx < 4; ++cx) {
            const float wx = (static_cast<float>(cx) + 0.5f) * cell_size_m;
            const float wz = (static_cast<float>(cz) + 0.5f) * cell_size_m;
            const std::string tex_rel = std::format("assets/tex_{}_{}.ppm", cx, cz);
            const std::string mesh_rel = std::format("assets/mesh_{}_{}.obj", cx, cz);
            write_solid_ppm(src_dir / tex_rel,
                            static_cast<uint8_t>(60u + static_cast<uint32_t>(cx) * 55u),
                            static_cast<uint8_t>(70u + static_cast<uint32_t>(cz) * 50u),
                            static_cast<uint8_t>(110u + static_cast<uint32_t>(cx + cz) * 20u),
                            32u);
            write_unit_cube_obj(src_dir / mesh_rel);

            scene::SceneEntity tower{};
            tower.name = std::format("Outpost_{}_{}", cx, cz);
            tower.pos = Float3{wx, 2.0f, wz};
            tower.scale = Float3{3.0f, 4.0f, 3.0f};
            tower.mesh = mesh_rel;
            scene::SceneMaterial mat{};
            mat.albedo = Float4{0.2f + 0.2f * static_cast<float>(cx),
                                0.25f + 0.18f * static_cast<float>(cz),
                                0.55f, 1.0f};
            mat.roughness = 0.65f;
            mat.metallic = 0.15f;
            mat.albedo_tex = tex_rel;
            tower.material = mat;
            scene::ScenePhysics ph{};
            ph.body = ecs::BodyType::Static;
            ph.shape = ecs::ShapeType::Box;
            ph.half_extents = Float3{1.5f, 2.0f, 1.5f};
            tower.physics = ph;
            doc.entities.push_back(std::move(tower));

            if (cx == 0 && cz == 0) {
                // Child entity with large local offset (would cross into (1,0) if split naively!)
                // MUST stay in root parent's owning cell (0,0).
                scene::SceneEntity banner{};
                banner.name = "Outpost_0_0_Banner";
                banner.parent = "Outpost_0_0";
                banner.pos = Float3{cell_size_m * 0.8f, 3.5f, 0.0f};
                banner.scale = Float3{1.0f, 1.5f, 0.2f};
                banner.mesh = "proc://cube";
                doc.entities.push_back(std::move(banner));

                // Dynamic Rover entity with PhysicsWorld rigid body for seamless cell migration test
                scene::SceneEntity rover{};
                rover.name = "Rover_0_0";
                rover.pos = Float3{cell_size_m - 2.0f, 1.2f, cell_size_m * 0.5f};
                rover.scale = Float3{1.0f, 1.0f, 1.0f};
                rover.mesh = "proc://sphere";
                scene::ScenePhysics rph{};
                rph.body = ecs::BodyType::Dynamic;
                rph.mass = 2.0f;
                rph.shape = ecs::ShapeType::Sphere;
                rph.radius = 0.5f;
                rover.physics = rph;
                doc.entities.push_back(std::move(rover));
            }
        }
    }
    return doc;
}

} // namespace

STRATUM_TEST(world_partition_4x4_generation_manifest_roundtrip_and_hostile_rejection) {
    TempDirGuard tmp("gen_roundtrip");
    {
        const std::filesystem::path src_dir = tmp.path / "src";
        const std::filesystem::path out_dir = tmp.path / "part";
        const scene::SceneDocument src_doc = make_4x4_world_scene(src_dir, 32.0f);

        scene::PartitionOptions opts{};
        opts.grid.cell_size_m = 32.0f;
        opts.grid.load_radius_m = 20.0f;
        opts.grid.unload_radius_m = 34.0f;
        opts.grid.hlod_radius_m = 120.0f;
        opts.grid.max_commits_per_frame = 2u;

        auto pres = scene::partition_scene_to_grid(src_doc, src_dir, out_dir, opts);
        STRATUM_EXPECT_TRUE(pres.has_value());
        if (!pres) return;

        STRATUM_EXPECT_EQ(pres->cell_count, 16u);
        STRATUM_EXPECT_EQ(pres->base_entities_count, 1u); // GlobalFloor
        STRATUM_EXPECT_EQ(pres->total_entities_partitioned, 18u); // 16 towers + 1 banner + 1 rover

        // Verify manifest roundtrip via disk + JSON
        auto loaded = scene::load_world_partition(pres->manifest_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_TRUE(*loaded == pres->manifest);
            STRATUM_EXPECT_EQ(loaded->cells.size(), 16u);
            // Verify cell (0,0) kept parent + child banner + rover together
            bool found_00 = false;
            for (const auto& c : loaded->cells) {
                STRATUM_EXPECT_TRUE(c.hlod.enabled);
                STRATUM_EXPECT_TRUE(c.hlod.scale.x > 0.0f && c.hlod.scale.y > 0.0f && c.hlod.scale.z > 0.0f);
                if (c.coord == scene::GridCoord{0, 0}) {
                    found_00 = true;
                    STRATUM_EXPECT_EQ(c.entity_count, 3u);
                }
            }
            STRATUM_EXPECT_TRUE(found_00);
        }

        // UBSan-safe world_to_cell & distance_to_cell_xz on NaN / Inf / extreme coordinates
        scene::WorldPartitionGrid g(opts.grid);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_EQ(g.world_to_cell(Vec3(qnan, 0.0f, inf)), (scene::GridCoord{0, 0}));
        STRATUM_EXPECT_TRUE(std::abs(g.world_to_cell(Vec3(1e12f, 0.0f, -1e12f)).x) <= 1000000);
        STRATUM_EXPECT_FALSE(std::isfinite(g.distance_to_cell_xz(Vec3(qnan, 0.0f, 0.0f), scene::GridCoord{0, 0})));

        // Hostile / corrupt manifest rejections
        {
            scene::WorldPartitionManifest bad = pres->manifest;
            bad.cells[0].scene_path = "../escape.stscene";
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.cells[0].scene_path = "/etc/passwd";
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.grid.unload_radius_m = bad.grid.load_radius_m - 1.0f; // inverted hysteresis
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.grid.hlod_radius_m = bad.grid.unload_radius_m - 2.0f; // invalid HLOD < unload
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.cells[1].coord = bad.cells[0].coord; // duplicate coord
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.schema_version = 99u;
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            bad = pres->manifest;
            bad.cells[0].hlod.scale.x = 0.0f;
            STRATUM_EXPECT_FALSE(scene::validate_world_partition(bad).has_value());

            const std::filesystem::path bad_json_path = tmp.path / "corrupt.stpartition";
            std::ofstream ofs(bad_json_path, std::ios::binary | std::ios::trunc);
            ofs << "{ \"schema_version\": 1, \"name\": \"Broken\", \"grid\": ";
            ofs.close();
            STRATUM_EXPECT_FALSE(scene::load_world_partition(bad_json_path).has_value());
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_hysteresis_streaming_volumes_hlod_and_bounded_commits) {
    TempDirGuard tmp("hysteresis_vol");
    {
        const std::filesystem::path src_dir = tmp.path / "src";
        const std::filesystem::path out_dir = tmp.path / "part";
        const scene::SceneDocument src_doc = make_4x4_world_scene(src_dir, 32.0f);

        scene::PartitionOptions opts{};
        opts.grid.cell_size_m = 32.0f;
        opts.grid.load_radius_m = 20.0f;
        opts.grid.unload_radius_m = 34.0f;
        opts.grid.hlod_radius_m = 140.0f;
        opts.grid.max_commits_per_frame = 2u;

        auto pres = scene::partition_scene_to_grid(src_doc, src_dir, out_dir, opts);
        STRATUM_EXPECT_TRUE(pres.has_value());
        if (!pres) return;

        JobSystem jobs(2u);
        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;

        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        scfg.auto_evict_on_unload = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init_from_file(
            pres->manifest_path, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        // Start near corner of (0,0): cells (0,0), (1,0), (0,1), (1,1) are within load_radius=20m!
        // With max_commits_per_frame == 2, first update MUST commit at most 2 cells (bounded budget!).
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(26.0f, 2.0f, 26.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.stats().commits_last_update <= 2u);
        STRATUM_EXPECT_TRUE(streamer.stats().commits_last_update >= 1u);
        STRATUM_EXPECT_TRUE(streamer.stats().hlod_cells >= 4u);

        // Next update commits the remaining 2 ready cells
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(26.0f, 2.0f, 26.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 3}), runtime::CellStreamState::HlodOnly);
        STRATUM_EXPECT_TRUE(world.is_alive(streamer.cell_hlod_entity(scene::GridCoord{3, 3})));

        // Hysteresis anti-thrash: oscillate camera inside [load=20m, unload=34m] from cell (0,0) (x in [54..61])
        // Note: at (61, 16), dist to (0,0)=29m and dist to (0,1)=33.1m (both strictly inside unload=34m!).
        const uint64_t unloads_before = streamer.stats().total_cells_unloaded;
        for (int iter = 0; iter < 20; ++iter) {
            const float x = (iter % 2 == 0) ? 54.0f : 61.0f;
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(x, 2.0f, 16.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        }
        STRATUM_EXPECT_EQ(streamer.stats().total_cells_unloaded, unloads_before);

        // Cross beyond unload_radius (dist = 42m > 34m, <= hlod=140m) -> (0,0) unloads cleanly to HlodOnly!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(74.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::HlodOnly);
        STRATUM_EXPECT_TRUE(world.is_alive(streamer.cell_hlod_entity(scene::GridCoord{0, 0})));

        // StreamingVolume override: force distant cell (3,3) always loaded even while camera is near (0,0)
        scene::StreamingVolume vol{};
        vol.name = "RemoteBossArena";
        vol.bounds = AABB{Vec3(100.0f, -5.0f, 100.0f), Vec3(120.0f, 20.0f, 120.0f)};
        vol.always_loaded = true;
        vol.enabled = true;
        streamer.add_volume(vol);
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 3}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_FALSE(streamer.cell_hlod_entity(scene::GridCoord{3, 3}).is_valid());

        // Disable StreamingVolume -> (3,3) cleanly swaps back to HLOD / Unloaded
        STRATUM_EXPECT_TRUE(streamer.set_volume_enabled("RemoteBossArena", false));
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_NE(streamer.cell_state(scene::GridCoord{3, 3}), runtime::CellStreamState::Loaded);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_4x4_traversal_entity_migration_eviction_and_mcp_inspect) {
    TempDirGuard tmp("traverse_migrate");
    {
        const std::filesystem::path src_dir = tmp.path / "src";
        const std::filesystem::path out_dir = tmp.path / "part";
        const scene::SceneDocument src_doc = make_4x4_world_scene(src_dir, 32.0f);

        scene::PartitionOptions opts{};
        opts.grid.cell_size_m = 32.0f;
        opts.grid.load_radius_m = 18.0f;
        opts.grid.unload_radius_m = 26.0f;
        opts.grid.hlod_radius_m = 100.0f;
        opts.grid.max_commits_per_frame = 4u;

        auto pres = scene::partition_scene_to_grid(src_doc, src_dir, out_dir, opts);
        STRATUM_EXPECT_TRUE(pres.has_value());
        if (!pres) return;

        JobSystem jobs(4u);
        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;

        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;
        scfg.auto_evict_on_unload = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init_from_file(
            pres->manifest_path, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        // 1. Load origin (0,0) and capture baseline asset footprint at origin
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        const uint64_t origin_bytes = assets.tracked_bytes();
        const size_t origin_tex = assets.texture_count();
        const size_t origin_mesh = assets.mesh_count();
        STRATUM_EXPECT_TRUE(origin_bytes > 0ULL);

        // 2. Seamless Entity Cell Migration: move Rover_0_0 from (0,0) into loaded (1,0), then unload (0,0)!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(32.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::Loaded);

        auto rit = emap.entities.find("Rover_0_0");
        STRATUM_EXPECT_TRUE(rit != emap.entities.end());
        if (rit == emap.entities.end()) return;
        const ecs::Entity rover_e = rit->second;
        const physics::BodyHandle rover_body_before =
            world.get<ecs::RigidBodyDescComponent>(rover_e)->body_handle;
        STRATUM_EXPECT_TRUE(physics.is_valid_body(rover_body_before));

        // Drive Rover_0_0 across x = 32 into cell (1,0)
        world.get<ecs::TransformComponent>(rover_e)->position = Float3{42.0f, 1.2f, 16.0f};
        world.get<ecs::TransformComponent>(rover_e)->dirty = true;
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(42.0f, 2.0f, 16.0f)).has_value());

        scene::GridCoord owner{};
        STRATUM_EXPECT_TRUE(streamer.entity_owning_cell(rover_e, owner));
        STRATUM_EXPECT_EQ(owner, (scene::GridCoord{1, 0}));
        STRATUM_EXPECT_TRUE(streamer.stats().total_migrations >= 1u);

        // Move camera far east so cell (0,0) unloads (dist > 26m) while (1,0) stays loaded!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(60.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_NE(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::Loaded);
        // Migrated Rover_0_0 entity handle & PhysicsWorld body MUST survive intact!
        STRATUM_EXPECT_TRUE(world.is_alive(rover_e));
        STRATUM_EXPECT_EQ(world.get<ecs::RigidBodyDescComponent>(rover_e)->body_handle, rover_body_before);
        STRATUM_EXPECT_TRUE(physics.is_valid_body(rover_body_before));

        // 3. Traverse all 16 cells in a serpentine sweep so EVERY cell loads & unloads
        for (int32_t cz = 0; cz < 4; ++cz) {
            for (int32_t step = 0; step < 4; ++step) {
                const int32_t cx = (cz % 2 == 0) ? step : (3 - step);
                const Vec3 pos((static_cast<float>(cx) + 0.5f) * 32.0f, 2.0f,
                               (static_cast<float>(cz) + 0.5f) * 32.0f);
                STRATUM_EXPECT_TRUE(streamer.update(pos).has_value());
                STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
                STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{cx, cz}), runtime::CellStreamState::Loaded);
            }
        }
        STRATUM_EXPECT_TRUE(streamer.stats().total_cells_committed >= 16u);
        STRATUM_EXPECT_TRUE(streamer.stats().total_cells_unloaded >= 10u);

        // 4. Return to origin (0,0) -> eviction MUST return asset memory strictly to steady origin baseline!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 2.0f, 16.0f)).has_value());
        STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
        STRATUM_EXPECT_EQ(assets.tracked_bytes(), origin_bytes);
        STRATUM_EXPECT_EQ(assets.texture_count(), origin_tex);
        STRATUM_EXPECT_EQ(assets.mesh_count(), origin_mesh);
        STRATUM_EXPECT_TRUE(streamer.stats().evicted_meshes >= 10u);
        STRATUM_EXPECT_TRUE(streamer.stats().evicted_textures >= 10u);

        // 5. Rank 10 MCP runtime.inspect reports live streaming telemetry!
        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = out_dir;
        mcfg.scene_path = pres->base_scene_path;
        STRATUM_EXPECT_TRUE(sess.init(mcfg).has_value());
        sess.set_world_streamer(&streamer);
        auto ires = sess.call_tool("runtime.inspect", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(ires.has_value());
        if (ires) {
            const auto* sj = ires->find("streaming");
            STRATUM_EXPECT_TRUE(sj && sj->is_object());
            if (sj) {
                STRATUM_EXPECT_TRUE(sj->find("active") && sj->find("active")->bool_val);
                STRATUM_EXPECT_EQ(static_cast<uint32_t>(sj->find("total_cells")->number_val), 16u);
                STRATUM_EXPECT_TRUE(sj->find("loaded_cells")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(sj->find("migrations")->number_val >= 1.0);
                STRATUM_EXPECT_TRUE(sj->find("evicted_textures")->number_val >= 10.0);
            }
        }
        sess.set_world_streamer(nullptr);
        sess.shutdown();

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_async_mid_flight_cancellation_stress_tsan_asan) {
    TempDirGuard tmp("tsan_cancel");
    {
        const std::filesystem::path src_dir = tmp.path / "src";
        const std::filesystem::path out_dir = tmp.path / "part";
        const scene::SceneDocument src_doc = make_4x4_world_scene(src_dir, 32.0f);

        scene::PartitionOptions opts{};
        opts.grid.cell_size_m = 32.0f;
        opts.grid.load_radius_m = 24.0f;
        opts.grid.unload_radius_m = 30.0f;
        opts.grid.hlod_radius_m = 100.0f;
        opts.grid.max_commits_per_frame = 2u;

        auto pres = scene::partition_scene_to_grid(src_doc, src_dir, out_dir, opts);
        STRATUM_EXPECT_TRUE(pres.has_value());
        if (!pres) return;

        JobSystem jobs(4u);

        // Rapidly dispatch truly asynchronous (non-blocking) loads, teleport far away to cancel
        // mid-flight jobs, and destroy WorldStreamer while workers are still active!
        for (int round = 0; round < 8; ++round) {
            ecs::World world;
            assets::AssetRegistry assets;
            physics::PhysicsWorld physics;
            runtime::WorldStreamerConfig scfg{};
            scfg.deterministic_sync = false; // TRUE async background execution on JobSystem!
            scfg.auto_evict_on_unload = true;

            runtime::WorldStreamer streamer;
            STRATUM_EXPECT_TRUE(streamer.init_from_file(
                pres->manifest_path, world, assets, &physics, nullptr, &jobs, {}, scfg).has_value());

            const Vec3 teleports[4] = {
                Vec3(16.0f, 2.0f, 16.0f),
                Vec3(112.0f, 2.0f, 112.0f),
                Vec3(16.0f, 2.0f, 112.0f),
                Vec3(112.0f, 2.0f, 16.0f)
            };
            for (int step = 0; step < 6; ++step) {
                STRATUM_EXPECT_TRUE(streamer.update(teleports[(round + step) % 4]).has_value());
            }
            // Immediately destroy streamer with in-flight JobSystem workers -> must cancel & join cleanly!
            streamer.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_failed_load_latch_and_recovery_no_spin_loop) {
    TempDirGuard tmp("failed_load_latch");
    {
        const std::filesystem::path cells_dir = tmp.path / "cells";
        std::filesystem::create_directories(cells_dir);

        scene::SceneDocument valid_doc{};
        valid_doc.schema_version = scene::kCurrentSceneSchemaVersion;
        valid_doc.name = "ValidCell";
        scene::SceneEntity prop{};
        prop.name = "RecoveredBeacon";
        prop.pos = Float3{48.0f, 1.0f, 16.0f};
        prop.mesh = "proc://cube";
        valid_doc.entities.push_back(prop);

        scene::WorldPartitionManifest man{};
        man.name = "MissingCellTest";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 90.0f;
        man.grid.max_commits_per_frame = 2u;

        scene::WorldCellDesc broken{};
        broken.coord = scene::GridCoord{1, 0};
        broken.scene_path = "cells/cell_1_0.stscene"; // Intentionally missing!
        broken.world_bounds = AABB{Vec3(32.0f, 0.0f, 0.0f), Vec3(64.0f, 10.0f, 32.0f)};
        broken.hlod.enabled = true;
        broken.hlod.mesh_uri = "proc://cube";
        broken.hlod.center = Float3{48.0f, 2.0f, 16.0f};
        broken.hlod.scale = Float3{4.0f, 4.0f, 4.0f};
        broken.hlod.bounds = AABB{Vec3(46.0f, 0.0f, 14.0f), Vec3(50.0f, 4.0f, 18.0f)};
        man.cells.push_back(broken);

        // Exercise both deterministic_sync and true async modes
        for (bool sync_mode : {true, false}) {
            std::error_code ec;
            std::filesystem::remove(cells_dir / "cell_1_0.stscene", ec);

            ecs::World world;
            assets::AssetRegistry assets;
            physics::PhysicsWorld physics;
            JobSystem jobs(2u);
            runtime::WorldStreamerConfig scfg{};
            scfg.deterministic_sync = sync_mode;

            runtime::WorldStreamer streamer;
            STRATUM_EXPECT_TRUE(streamer.init(man, tmp.path, world, assets, &physics, nullptr, &jobs, {}, scfg).has_value());

            // Stay inside load_radius_m of missing cell (1,0) for 20 frames -> MUST fail once, NEVER spin-loop!
            for (int f = 0; f < 20; ++f) {
                STRATUM_EXPECT_TRUE(streamer.update(Vec3(48.0f, 2.0f, 16.0f)).has_value());
                if (!sync_mode && f == 0) {
                    STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
                }
            }
            const auto st = streamer.stats();
            STRATUM_EXPECT_EQ(st.total_loads_dispatched, 1ULL);
            STRATUM_EXPECT_EQ(st.total_failed_loads, 1ULL);
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::HlodOnly);

            // Exit past unload_radius_m (resets load_failed latch), create valid cell file, then return -> loads cleanly!
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(200.0f, 2.0f, 200.0f)).has_value());
            STRATUM_EXPECT_TRUE(scene::save_stscene(cells_dir / "cell_1_0.stscene", valid_doc).has_value());

            STRATUM_EXPECT_TRUE(streamer.update(Vec3(48.0f, 2.0f, 16.0f)).has_value());
            STRATUM_EXPECT_TRUE(streamer.flush_pending(true).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::Loaded);
            STRATUM_EXPECT_EQ(streamer.stats().total_loads_dispatched, 2ULL);
            STRATUM_EXPECT_EQ(streamer.stats().total_failed_loads, 1ULL);

            streamer.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_3d_triggered_volume_respects_y_bounds) {
    TempDirGuard tmp("volume_3d_y");
    {
        const std::filesystem::path cells_dir = tmp.path / "cells";
        std::filesystem::create_directories(cells_dir);

        scene::SceneDocument cell_doc{};
        cell_doc.schema_version = scene::kCurrentSceneSchemaVersion;
        cell_doc.name = "SkyCell";
        scene::SceneEntity spire{};
        spire.name = "SkyPlatform";
        spire.pos = Float3{112.0f, 15.0f, 16.0f};
        spire.mesh = "proc://cube";
        cell_doc.entities.push_back(spire);
        STRATUM_EXPECT_TRUE(scene::save_stscene(cells_dir / "cell_3_0.stscene", cell_doc).has_value());

        scene::WorldPartitionManifest man{};
        man.name = "SkyVolumeTest";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 12.0f;
        man.grid.unload_radius_m = 18.0f;
        man.grid.hlod_radius_m = 0.0f;
        man.grid.max_commits_per_frame = 4u;

        scene::WorldCellDesc sky_cell{};
        sky_cell.coord = scene::GridCoord{3, 0};
        sky_cell.scene_path = "cells/cell_3_0.stscene";
        sky_cell.world_bounds = AABB{Vec3(96.0f, 0.0f, 0.0f), Vec3(128.0f, 24.0f, 32.0f)};
        sky_cell.hlod.enabled = false;
        man.cells.push_back(sky_cell);

        // Triggered (non-always_loaded) elevated volume: spans XZ [0, 128] x [0, 32] so it intersects cell (3,0),
        // with Y strictly in [10.0, 20.0]. Source at X=10 is 86 m from cell (3,0) so ONLY the 3D volume can load it!
        scene::StreamingVolume vol{};
        vol.name = "ElevatedTrigger";
        vol.bounds = AABB{Vec3(0.0f, 10.0f, 0.0f), Vec3(128.0f, 20.0f, 32.0f)};
        vol.always_loaded = false;
        vol.enabled = true;
        man.volumes.push_back(vol);

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        JobSystem jobs(2u);
        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(man, tmp.path, world, assets, &physics, nullptr, &jobs, {}, scfg).has_value());

        // Below Y range (Y = 1.0) inside XZ -> MUST NOT trigger!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(10.0f, 1.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 0}), runtime::CellStreamState::Unloaded);

        // Above Y range (Y = 25.0) inside XZ -> MUST NOT trigger!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(10.0f, 25.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 0}), runtime::CellStreamState::Unloaded);

        // Inside full 3D AABB (Y = 15.0) -> MUST trigger load!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(10.0f, 15.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 0}), runtime::CellStreamState::Loaded);

        // Drop back below Y range (Y = 1.0) -> MUST unload!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(10.0f, 1.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{3, 0}), runtime::CellStreamState::Unloaded);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(world_streamer_entity_map_bindings_pruned_across_reload_cycles) {
    TempDirGuard tmp("bindings_prune");
    {
        const std::filesystem::path cells_dir = tmp.path / "cells";
        std::filesystem::create_directories(cells_dir);
        {
            std::ofstream sfs(cells_dir / "dummy.stscript", std::ios::binary | std::ios::trunc);
            sfs << "on_update { }\n";
            std::ofstream gfs(cells_dir / "dummy.glb", std::ios::binary | std::ios::trunc);
            gfs << "glTF";
        }

        scene::SceneDocument cell_doc{};
        cell_doc.schema_version = scene::kCurrentSceneSchemaVersion;
        cell_doc.name = "BindingCell";
        scene::SceneEntity e{};
        e.name = "BoundProp";
        e.pos = Float3{16.0f, 1.0f, 16.0f};
        e.mesh = "proc://cube";
        e.audio = scene::SceneAudio{.uri = "audio://sine/440", .volume = 0.5f, .looping = true, .playing = true};
        e.script = scene::SceneScript{.uri = "dummy.stscript", .kind = "vm", .enabled = true};
        e.skeleton = scene::SceneSkeleton{.uri = "dummy.glb", .clip = 0u, .speed = 1.0f, .playing = true, .looping = true};
        cell_doc.entities.push_back(e);
        STRATUM_EXPECT_TRUE(scene::save_stscene(cells_dir / "cell_0_0.stscene", cell_doc).has_value());

        scene::WorldPartitionManifest man{};
        man.name = "BindingsPruneTest";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 0.0f;
        man.grid.max_commits_per_frame = 2u;

        scene::WorldCellDesc c0{};
        c0.coord = scene::GridCoord{0, 0};
        c0.scene_path = "cells/cell_0_0.stscene";
        c0.world_bounds = AABB{Vec3(0.0f, 0.0f, 0.0f), Vec3(32.0f, 10.0f, 32.0f)};
        man.cells.push_back(c0);

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(2u);
        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(man, tmp.path, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        for (int cycle = 0; cycle < 8; ++cycle) {
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 1.0f, 16.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
            STRATUM_EXPECT_EQ(emap.audio_bindings.size(), 1u);
            STRATUM_EXPECT_EQ(emap.script_bindings.size(), 1u);
            STRATUM_EXPECT_EQ(emap.skeleton_bindings.size(), 1u);

            STRATUM_EXPECT_TRUE(streamer.update(Vec3(200.0f, 1.0f, 200.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Unloaded);
            STRATUM_EXPECT_EQ(emap.audio_bindings.size(), 0u);
            STRATUM_EXPECT_EQ(emap.script_bindings.size(), 0u);
            STRATUM_EXPECT_EQ(emap.skeleton_bindings.size(), 0u);
        }

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_world_streamer_restore_cell_states_transactional_fault_injection) {
    TempDirGuard tmp("rank3_tx");
    const std::filesystem::path cells_dir = tmp.path / "cells";
    std::filesystem::create_directories(cells_dir);

    auto write_text_file = [](const std::filesystem::path& p, std::string_view text) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    };

    const std::filesystem::path cell0_path = cells_dir / "cell_0_0.stscene";
    const std::filesystem::path cell1_path = cells_dir / "cell_1_0.stscene";
    write_text_file(cell0_path, R"stscene(
scene "Cell00" {
  version: 2
  entity "Tower00" {
    pos: [10, 1, 10]
    mesh: "proc://cube"
  }
}
)stscene");
    write_text_file(cell1_path, R"stscene(
scene "Cell10" {
  version: 2
  entity "Tower10" {
    pos: [42, 1, 10]
    mesh: "proc://sphere"
  }
}
)stscene");

    {
        scene::WorldPartitionManifest man{};
        man.name = "Rank3TxPartition";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 20.0f;
        man.grid.unload_radius_m = 28.0f;
        man.grid.hlod_radius_m = 80.0f;

        scene::WorldCellDesc c0{};
        c0.coord = scene::GridCoord{0, 0};
        c0.scene_path = "cells/cell_0_0.stscene";
        c0.world_bounds = AABB{Vec3(0.0f, 0.0f, 0.0f), Vec3(32.0f, 10.0f, 32.0f)};
        man.cells.push_back(c0);

        scene::WorldCellDesc c1{};
        c1.coord = scene::GridCoord{1, 0};
        c1.scene_path = "cells/cell_1_0.stscene";
        c1.world_bounds = AABB{Vec3(32.0f, 0.0f, 0.0f), Vec3(64.0f, 10.0f, 32.0f)};
        man.cells.push_back(c1);

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(2u);
        runtime::WorldStreamerConfig scfg{};
        scfg.deterministic_sync = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(man, tmp.path, world, assets, &physics, &emap, &jobs, {}, scfg).has_value());

        // Stream in cell (0,0) only (x=4 is 28m from cell (1,0) > load_radius_m=20m)
        const Vec3 init_src(4.0f, 1.0f, 16.0f);
        STRATUM_EXPECT_TRUE(streamer.update(init_src).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_NE(streamer.cell_state(scene::GridCoord{1, 0}), runtime::CellStreamState::Loaded);
        const ecs::Entity tower00_ent = emap.entities.at("Tower00");
        const size_t alive_before = world.alive_count();

        // 1. Unknown cell coordinate (9, 9) must fail without unloading (0, 0) or altering source!
        const std::vector<scene::GridCoord> unknown_cells = {scene::GridCoord{9, 9}};
        auto r_unknown = streamer.restore_cell_states(Vec3(300.0f, 0.0f, 300.0f), unknown_cells);
        STRATUM_EXPECT_FALSE(r_unknown.has_value());
        STRATUM_EXPECT_EQ(r_unknown.error().code, ErrorCode::NotFound);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(world.is_alive(tower00_ent));
        STRATUM_EXPECT_EQ(world.alive_count(), alive_before);
        STRATUM_EXPECT_NEAR(streamer.sources().front().position.x, init_src.x, 1e-6f);

        // 2. Corrupt cell (1, 0) on disk -> requesting only (1, 0) must NOT unload live cell (0, 0)!
        write_text_file(cell1_path, "scene \"Broken\" { invalid syntax {{{");
        const std::vector<scene::GridCoord> bad_cells = {scene::GridCoord{1, 0}};
        auto r_corrupt = streamer.restore_cell_states(Vec3(48.0f, 1.0f, 16.0f), bad_cells);
        STRATUM_EXPECT_FALSE(r_corrupt.has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(world.is_alive(tower00_ent));
        STRATUM_EXPECT_EQ(world.alive_count(), alive_before);
        STRATUM_EXPECT_NEAR(streamer.sources().front().position.x, init_src.x, 1e-6f);

        // 3. Delete cell (1, 0) on disk -> must fail with NotFound and preserve cell (0, 0)!
        std::filesystem::remove(cell1_path);
        auto r_missing = streamer.restore_cell_states(Vec3(48.0f, 1.0f, 16.0f), bad_cells);
        STRATUM_EXPECT_FALSE(r_missing.has_value());
        STRATUM_EXPECT_EQ(r_missing.error().code, ErrorCode::NotFound);
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(world.is_alive(tower00_ent));
        STRATUM_EXPECT_EQ(world.alive_count(), alive_before);
        STRATUM_EXPECT_NEAR(streamer.sources().front().position.x, init_src.x, 1e-6f);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_world_partition_residency_priority_and_budget_enforcement) {
    TempDirGuard tmp("wp_rank13_residency");
    {
        scene::WorldPartitionManifest man{};
        man.name = "ResidencyPartition";
        man.grid.cell_size_m = 32.0f;
        man.grid.load_radius_m = 12.0f;
        man.grid.unload_radius_m = 14.0f;
        man.grid.hlod_radius_m = 0.0f;
        man.grid.max_commits_per_frame = 2u;

        for (int32_t cx = 0; cx < 4; ++cx) {
            const std::filesystem::path tex_p = tmp.path / std::format("cell_tex_{}.sttex", cx);
            assets::TextureData td{};
            td.width = 512u;
            td.height = 512u;
            td.mip_levels = 1u;
            td.srgb = true;
            td.format = assets::TextureFormat::RGBA8;
            td.rgba8.assign(512u * 512u * 4u, static_cast<uint8_t>(40 + cx * 30));
            STRATUM_EXPECT_TRUE(assets::save_sttex(tex_p, td).has_value());

            const std::filesystem::path cell_p = tmp.path / std::format("cell_{}.stscene", cx);
            scene::SceneDocument cell_doc{};
            cell_doc.schema_version = scene::kCurrentSceneSchemaVersion;
            cell_doc.name = std::format("Cell{}", cx);
            scene::SceneEntity ent{};
            ent.name = std::format("Pillar{}", cx);
            ent.pos = Float3{static_cast<float>(cx) * 32.0f + 16.0f, 0.0f, 16.0f};
            ent.mesh = "proc://cube";
            scene::SceneMaterial smat{};
            smat.albedo_tex = std::format("cell_tex_{}.sttex", cx);
            ent.material = smat;
            cell_doc.entities.push_back(std::move(ent));
            STRATUM_EXPECT_TRUE(scene::save_stscene(cell_p, cell_doc).has_value());

            scene::WorldCellDesc cd{};
            cd.coord = scene::GridCoord{cx, 0};
            cd.scene_path = cell_p.filename().string();
            man.cells.push_back(std::move(cd));
        }

        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        scene::EntityMap emap;
        JobSystem jobs(2u);

        // Tight 2 MiB hard budget across 4 MiB of cell textures
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 2ULL * 1024ULL * 1024ULL;
        bcfg.cpu_hard_budget_bytes = 2ULL * 1024ULL * 1024ULL;
        bcfg.min_frames_before_evict = 0u;
        assets.set_residency_budget(bcfg);

        uint32_t evict_cb_hits = 0u;
        runtime::WorldStreamerCallbacks cbs{};
        cbs.on_residency_evict = [&](uint64_t, assets::AssetKind) { ++evict_cb_hits; };

        runtime::WorldStreamerConfig scfg{};
        scfg.auto_evict_on_unload = true;
        scfg.deterministic_sync = true;

        runtime::WorldStreamer streamer;
        STRATUM_EXPECT_TRUE(streamer.init(man, tmp.path, world, assets, &physics, &emap, &jobs, cbs, scfg).has_value());

        for (int32_t cx = 0; cx < 4; ++cx) {
            STRATUM_EXPECT_TRUE(streamer.update(Vec3(static_cast<float>(cx) * 32.0f + 16.0f, 1.0f, 16.0f)).has_value());
            STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{cx, 0}), runtime::CellStreamState::Loaded);
            STRATUM_EXPECT_TRUE(assets.residency_stats().cpu_used_bytes <= 2ULL * 1024ULL * 1024ULL);
        }
        STRATUM_EXPECT_TRUE(assets.residency_stats().evictions_total >= 2ULL);
        STRATUM_EXPECT_TRUE(evict_cb_hits >= 2u);

        // Return to cell 0 -> seamlessly re-streams evicted cell texture!
        STRATUM_EXPECT_TRUE(streamer.update(Vec3(16.0f, 1.0f, 16.0f)).has_value());
        STRATUM_EXPECT_EQ(streamer.cell_state(scene::GridCoord{0, 0}), runtime::CellStreamState::Loaded);
        STRATUM_EXPECT_TRUE(assets.residency_stats().reloads_total >= 1ULL);
        STRATUM_EXPECT_TRUE(assets.residency_stats().cpu_used_bytes <= 2ULL * 1024ULL * 1024ULL);

        streamer.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
