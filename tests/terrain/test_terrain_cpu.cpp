#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/terrain/terrain_brush.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/terrain/terrain_lod.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
        path = core::os_temp_dir() /
               ("stratum_terrain_test_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Builds a controlled test terrain with:
//   - flat lowlands on the left (x <= -4, y = 0)
//   - gentle walkable ~18-deg slope in center (-4 < x <= 8, rising to y = 3.8)
//   - plateau (8 < x <= 14, y = 3.8)
//   - steep ~68-deg cliff wall (14 < x <= 16, jumping from 3.8 to 9.0)
//   - upper highland (x > 16, y = 9.0)
std::shared_ptr<terrain::TerrainData> make_ramp_and_cliff_terrain() {
    auto td = std::make_shared<terrain::TerrainData>();
    (void)td->create_flat(49u, 33u, 48.0f, 32.0f, 0.0f, 10.0f);
    for (uint32_t z = 0u; z < td->depth(); ++z) {
        for (uint32_t x = 0u; x < td->width(); ++x) {
            const float lx = td->origin().x + static_cast<float>(x) * td->cell_size_x();
            float h = 0.0f;
            if (lx <= -4.0f) {
                h = 0.0f;
            } else if (lx <= 8.0f) {
                h = (lx + 4.0f) * 0.32f; // ~17.7 deg gentle walkable ramp
            } else if (lx <= 14.0f) {
                h = 3.84f;
            } else if (lx <= 16.0f) {
                h = 3.84f + (lx - 14.0f) * 2.58f; // ~68.8 deg steep cliff
            } else {
                h = 9.0f;
            }
            td->set_height_at(x, z, h);
        }
    }
    td->recompute_bounds();
    td->auto_splat_by_height_and_slope();
    td->bump_revision();
    return td;
}

} // namespace

STRATUM_TEST(terrain_heightmap_procedural_sampling_and_serialization) {
    TempDirGuard tmp("data_io");
    {
        terrain::TerrainData td;
        terrain::TerrainProceduralParams pp{};
        pp.seed = 4242u;
        pp.octaves = 5u;
        pp.frequency = 0.05f;
        pp.ridge_weight = 0.35f;
        pp.flat_center_radius = 6.0f;
        pp.flat_center_blend = 4.0f;
        pp.flat_center_height = 0.25f;
        pp.flat_center_xz = Float2{0.0f, 0.0f};

        STRATUM_EXPECT_TRUE(td.generate_procedural(65u, 65u, 64.0f, 64.0f, 14.0f, pp).has_value());
        STRATUM_EXPECT_TRUE(td.is_valid());
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Terrain).current_bytes > 0ULL);

        // Flat center plateau must be exact
        STRATUM_EXPECT_NEAR(td.sample_height(0.0f, 0.0f), 0.25f, 1e-4f);
        STRATUM_EXPECT_NEAR(td.sample_height(3.0f, -2.5f), 0.25f, 1e-4f);
        // Outside plateau must have non-trivial procedural relief
        STRATUM_EXPECT_TRUE(td.max_height() > td.min_height() + 2.0f);

        // Exact triangle-consistent sampling at grid vertices and barycentric triangle midpoints
        for (uint32_t z = 0u; z + 1u < td.depth(); z += 8u) {
            for (uint32_t x = 0u; x + 1u < td.width(); x += 8u) {
                const Vec3 p00 = td.vertex_local_pos(x, z);
                const Vec3 p10 = td.vertex_local_pos(x + 1u, z);
                const Vec3 p01 = td.vertex_local_pos(x, z + 1u);
                const Vec3 p11 = td.vertex_local_pos(x + 1u, z + 1u);
                STRATUM_EXPECT_NEAR(td.sample_height_local(p00.x, p00.z), p00.y, 1e-4f);

                // Tri A centroid (p00, p01, p11): u = 1/3, v = 2/3 -> u <= v
                const Vec3 ca = (p00 + p01 + p11) * (1.0f / 3.0f);
                STRATUM_EXPECT_NEAR(td.sample_height_local(ca.x, ca.z), ca.y, 1e-4f);
                const Vec3 na = normalize(cross(p01 - p00, p11 - p00));
                const Vec3 sna = td.sample_triangle_normal_local(ca.x, ca.z);
                STRATUM_EXPECT_TRUE(dot(na, sna) > 0.9999f);

                // Tri B centroid (p00, p11, p10): u = 2/3, v = 1/3 -> u > v
                const Vec3 cb = (p00 + p11 + p10) * (1.0f / 3.0f);
                STRATUM_EXPECT_NEAR(td.sample_height_local(cb.x, cb.z), cb.y, 1e-4f);
                const Vec3 nb = normalize(cross(p11 - p00, p10 - p00));
                const Vec3 snb = td.sample_triangle_normal_local(cb.x, cb.z);
                STRATUM_EXPECT_TRUE(dot(nb, snb) > 0.9999f);
            }
        }

        // Every RGBA8 splat pixel MUST sum to exactly 255
        const size_t count = static_cast<size_t>(td.width()) * td.depth();
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t s = static_cast<uint32_t>(td.splat()[i * 4u + 0u]) +
                               static_cast<uint32_t>(td.splat()[i * 4u + 1u]) +
                               static_cast<uint32_t>(td.splat()[i * 4u + 2u]) +
                               static_cast<uint32_t>(td.splat()[i * 4u + 3u]);
            STRATUM_EXPECT_EQ(s, 255u);
        }

        // Determinism check: identical seed produces bit-identical checksum
        terrain::TerrainData td2;
        STRATUM_EXPECT_TRUE(td2.generate_procedural(65u, 65u, 64.0f, 64.0f, 14.0f, pp).has_value());
        STRATUM_EXPECT_EQ(td.compute_checksum(), td2.compute_checksum());

        // .stheight binary save + load roundtrip (exact bit-for-bit equality)
        const std::filesystem::path sth = tmp.path / "landscape.stheight";
        STRATUM_EXPECT_TRUE(td.save_stheight(sth).has_value());
        auto loaded = terrain::TerrainData::load_stheight(sth);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_EQ(loaded->width(), td.width());
            STRATUM_EXPECT_EQ(loaded->depth(), td.depth());
            STRATUM_EXPECT_EQ(loaded->compute_checksum(), td.compute_checksum());
        }

        // Corrupt .stheight byte flip MUST be rejected by FNV-1a checksum!
        {
            std::fstream fs(sth, std::ios::binary | std::ios::in | std::ios::out);
            STRATUM_EXPECT_TRUE(fs.is_open());
            fs.seekp(64, std::ios::beg);
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x5A;
            fs.seekp(64, std::ios::beg);
            fs.write(&b, 1);
        }
        auto corrupt = terrain::TerrainData::load_stheight(sth);
        STRATUM_EXPECT_FALSE(corrupt.has_value());

        // Grayscale PPM export + reload roundtrip
        const std::filesystem::path ppm = tmp.path / "height.ppm";
        STRATUM_EXPECT_TRUE(td.save_heightmap_ppm(ppm).has_value());
        auto from_ppm = terrain::TerrainData::load_heightmap_image(ppm, 64.0f, 64.0f, 14.0f);
        STRATUM_EXPECT_TRUE(from_ppm.has_value());
        if (from_ppm) {
            STRATUM_EXPECT_EQ(from_ppm->width(), 65u);
            STRATUM_EXPECT_EQ(from_ppm->depth(), 65u);
            STRATUM_EXPECT_NEAR(from_ppm->sample_height(0.0f, 0.0f), 0.25f, 0.12f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cdlod_quadtree_selection_and_crack_free_stitching_skirts) {
    {
        terrain::TerrainData td;
        terrain::TerrainProceduralParams pp{};
        pp.seed = 9001u;
        pp.octaves = 5u;
        pp.frequency = 0.06f;
        pp.ridge_weight = 0.45f;
        STRATUM_EXPECT_TRUE(td.generate_procedural(65u, 65u, 96.0f, 96.0f, 16.0f, pp).has_value());

        terrain::TerrainLodConfig cfg{};
        cfg.max_lod_levels = 4u;
        cfg.leaf_grid_cells = 8u;
        cfg.lod_distance_scale = 1.15f;
        cfg.geometric_error_threshold = 0.05f;
        cfg.skirt_depth = 0.8f;

        terrain::TerrainQuadtree qt;
        qt.build(td, cfg);
        STRATUM_EXPECT_TRUE(qt.is_built());

        std::vector<terrain::TerrainChunkDesc> chunks;
        // Place camera near corner (-40, 4, -40) so near chunks pick LOD 0 and far chunks pick coarser LODs
        const auto stats = qt.select_chunks(Vec3(-40.0f, 4.0f, -40.0f), chunks);
        STRATUM_EXPECT_TRUE(stats.chunk_count >= 7u);
        STRATUM_EXPECT_TRUE(stats.distinct_lod_count >= 2u);
        STRATUM_EXPECT_TRUE(stats.stitched_chunks > 0u);

        // 1. Verify 2:1 neighbor balance across all adjacent chunks
        for (size_t i = 0u; i < chunks.size(); ++i) {
            const auto& a = chunks[i];
            for (size_t j = i + 1u; j < chunks.size(); ++j) {
                const auto& b = chunks[j];
                const bool ov_x = (a.x0 < b.x0 + b.size_x) && (b.x0 < a.x0 + a.size_x);
                const bool ov_z = (a.z0 < b.z0 + b.size_z) && (b.z0 < a.z0 + a.size_z);
                const bool adj_x = (a.x0 + a.size_x == b.x0 || b.x0 + b.size_x == a.x0) && ov_z;
                const bool adj_z = (a.z0 + a.size_z == b.z0 || b.z0 + b.size_z == a.z0) && ov_x;
                if (adj_x || adj_z) {
                    const uint32_t diff = (a.lod_level > b.lod_level)
                        ? (a.lod_level - b.lod_level)
                        : (b.lod_level - a.lod_level);
                    STRATUM_EXPECT_TRUE(diff <= 1u);
                }
            }
        }

        // 2. Build all chunk meshes & verify crack-free edge stitching + skirts
        std::vector<terrain::TerrainChunkMesh> meshes(chunks.size());
        for (size_t i = 0u; i < chunks.size(); ++i) {
            terrain::TerrainQuadtree::build_chunk_mesh(td, chunks[i], cfg.skirt_depth, meshes[i]);
            STRATUM_EXPECT_TRUE(meshes[i].surface_vertex_count >= 4u);
            STRATUM_EXPECT_TRUE(meshes[i].vertices.size() > meshes[i].surface_vertex_count); // skirts present!
            STRATUM_EXPECT_TRUE(meshes[i].indices.size() > meshes[i].surface_index_count);

            // Verify every skirt vertex drops exactly skirt_depth below its surface border vertex
            const uint32_t surf_n = meshes[i].surface_vertex_count;
            for (size_t vi = surf_n; vi < meshes[i].vertices.size(); ++vi) {
                const auto& sv = meshes[i].vertices[vi];
                bool matched_border = false;
                for (uint32_t bi = 0u; bi < surf_n; ++bi) {
                    const auto& bv = meshes[i].vertices[bi];
                    if (std::abs(bv.position.x - sv.position.x) < 1e-4f &&
                        std::abs(bv.position.z - sv.position.z) < 1e-4f) {
                        STRATUM_EXPECT_NEAR(sv.position.y, bv.position.y - cfg.skirt_depth, 1e-4f);
                        matched_border = true;
                        break;
                    }
                }
                STRATUM_EXPECT_TRUE(matched_border);
            }
        }

        // 3. Verify exact 0-crack mathematical continuity on every stitched border:
        //    Every odd vertex along a stitched edge equals midpoint of its two even neighbors!
        for (size_t i = 0u; i < chunks.size(); ++i) {
            const auto& c = chunks[i];
            if (c.stitch_mask == 0u) continue;
            const auto& m = meshes[i];
            const uint32_t nx = (c.size_x + c.stride - 1u) / c.stride + 1u;
            const uint32_t nz = (c.size_z + c.stride - 1u) / c.stride + 1u;
            if ((c.stitch_mask & terrain::kStitchPosX) != 0u && nz >= 3u) {
                const uint32_t col = nx - 1u;
                for (uint32_t gz = 1u; gz + 1u < nz; gz += 2u) {
                    const float y_odd = m.vertices[gz * nx + col].position.y;
                    const float y_mid = 0.5f * (m.vertices[(gz - 1u) * nx + col].position.y +
                                                m.vertices[(gz + 1u) * nx + col].position.y);
                    STRATUM_EXPECT_NEAR(y_odd, y_mid, 1e-5f);
                }
            }
            if ((c.stitch_mask & terrain::kStitchPosZ) != 0u && nx >= 3u) {
                const uint32_t row = (nz - 1u) * nx;
                for (uint32_t gx = 1u; gx + 1u < nx; gx += 2u) {
                    const float y_odd = m.vertices[row + gx].position.y;
                    const float y_mid = 0.5f * (m.vertices[row + gx - 1u].position.y +
                                                m.vertices[row + gx + 1u].position.y);
                    STRATUM_EXPECT_NEAR(y_odd, y_mid, 1e-5f);
                }
            }
        }

        // 4. Non-power-of-2 terrain (17x23) + NaN/Inf resilience check
        {
            terrain::TerrainData npot;
            STRATUM_EXPECT_TRUE(npot.generate_procedural(17u, 23u, 30.0f, 42.0f, 9.0f, pp).has_value());
            terrain::TerrainQuadtree nqt;
            nqt.build(npot, cfg);
            std::vector<terrain::TerrainChunkDesc> nchunks;
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const auto nstats = nqt.select_chunks(Vec3(qnan, qnan, qnan), nchunks);
            STRATUM_EXPECT_TRUE(nstats.chunk_count >= 1u);
            terrain::TerrainChunkMesh nmesh;
            for (const auto& nc : nchunks) {
                terrain::TerrainQuadtree::build_chunk_mesh(npot, nc, 0.4f, nmesh);
                STRATUM_EXPECT_TRUE(nmesh.surface_vertex_count >= 4u);
            }
            terrain::TerrainBrushParams bad_p{terrain::TerrainBrushMode::Raise, qnan, 1.0f, 0.5f, 0.0f, 0u};
            STRATUM_EXPECT_FALSE(terrain::apply_terrain_brush(npot, Vec3::zero(), Vec3::zero(), bad_p));
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(heightfield_physics_rigid_bodies_raycast_sweep_and_character_controller) {
    {
        auto td = make_ramp_and_cliff_terrain();
        physics::PhysicsWorld pw;
        pw.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        physics::BodyDesc hf_desc{};
        hf_desc.type = ecs::BodyType::Static;
        hf_desc.collider = physics::ColliderShape::heightfield_shape(td);
        hf_desc.position = Vec3(0.0f, 0.0f, 0.0f);
        hf_desc.friction = 0.8f;
        hf_desc.restitution = 0.1f;
        const physics::BodyHandle hf_handle = pw.create_body(hf_desc);
        STRATUM_EXPECT_TRUE(pw.is_valid_body(hf_handle));

        // 1. Exact vertical and slanted raycasts against heightfield
        {
            const float expected_y = td->sample_height(2.3f, -1.7f);
            const auto hit = pw.raycast(Vec3(2.3f, 20.0f, -1.7f), Vec3(0.0f, -1.0f, 0.0f), 40.0f);
            STRATUM_EXPECT_TRUE(hit.hit);
            STRATUM_EXPECT_EQ(hit.body_handle, hf_handle);
            STRATUM_EXPECT_NEAR(hit.point.y, expected_y, 2e-3f);
            STRATUM_EXPECT_TRUE(hit.normal.y > 0.85f);

            // Slanted ray hitting the steep cliff face
            const auto cliff_hit = pw.raycast(Vec3(11.0f, 6.0f, 0.0f), Vec3(1.0f, -0.1f, 0.0f), 15.0f);
            STRATUM_EXPECT_TRUE(cliff_hit.hit);
            STRATUM_EXPECT_TRUE(cliff_hit.point.x >= 13.5f && cliff_hit.point.x <= 16.5f);
        }

        // 2. Shape sweeps (SphereCast, CapsuleCast, BoxCast) & overlap_shape
        {
            const float flat_y = td->sample_height(-10.0f, 0.0f);
            const auto sh = physics::sphere_cast(pw, 0.5f, Vec3(-10.0f, 5.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 10.0f);
            STRATUM_EXPECT_TRUE(sh.hit);
            STRATUM_EXPECT_NEAR(sh.distance, 5.0f - flat_y - 0.5f, 0.03f);

            const auto ch = physics::capsule_cast(pw, 0.35f, 0.5f, Vec3(-10.0f, 5.0f, 0.0f),
                                                  Quat::identity(), Vec3(0.0f, -1.0f, 0.0f), 10.0f);
            STRATUM_EXPECT_TRUE(ch.hit);
            STRATUM_EXPECT_NEAR(ch.distance, 5.0f - flat_y - 0.85f, 0.04f);

            const auto bh = physics::box_cast(pw, Vec3(0.5f, 0.5f, 0.5f), Vec3(-10.0f, 5.0f, 0.0f),
                                              Quat::identity(), Vec3(0.0f, -1.0f, 0.0f), 10.0f);
            STRATUM_EXPECT_TRUE(bh.hit);
            STRATUM_EXPECT_NEAR(bh.distance, 5.0f - flat_y - 0.5f, 0.04f);

            std::vector<physics::OverlapHit> ov;
            pw.overlap_shape(physics::ColliderShape::sphere(0.6f), Vec3(-10.0f, 0.2f, 0.0f),
                             Quat::identity(), {}, ov);
            STRATUM_EXPECT_EQ(ov.size(), 1u);
            STRATUM_EXPECT_EQ(ov[0].body_handle, hf_handle);
        }

        // 3. Dynamic Sphere, Box & Capsule drop + settle cleanly on terrain without tunneling!
        physics::BodyDesc s_desc{};
        s_desc.type = ecs::BodyType::Dynamic;
        s_desc.collider = physics::ColliderShape::sphere(0.45f);
        s_desc.position = Vec3(-10.0f, 3.0f, -2.0f);
        s_desc.mass = 1.0f;
        const auto sb = pw.create_body(s_desc);

        physics::BodyDesc b_desc{};
        b_desc.type = ecs::BodyType::Dynamic;
        b_desc.collider = physics::ColliderShape::box(Vec3(0.45f, 0.45f, 0.45f));
        b_desc.position = Vec3(-10.0f, 3.0f, 2.0f);
        b_desc.mass = 1.5f;
        const auto bb = pw.create_body(b_desc);

        physics::BodyDesc c_desc{};
        c_desc.type = ecs::BodyType::Dynamic;
        c_desc.collider = physics::ColliderShape::capsule(0.35f, 0.45f);
        c_desc.position = Vec3(10.5f, 6.5f, 0.0f); // drops onto y=3.84 plateau!
        c_desc.mass = 1.2f;
        const auto cb = pw.create_body(c_desc);

        for (int i = 0; i < 150; ++i) {
            pw.step_fixed(1.0f / 60.0f);
        }

        const Vec3 sp = pw.body_position(sb);
        const Vec3 bp = pw.body_position(bb);
        const Vec3 cp = pw.body_position(cb);
        STRATUM_EXPECT_NEAR(sp.y, td->sample_height(sp.x, sp.z) + 0.45f, 0.08f);
        STRATUM_EXPECT_NEAR(bp.y, td->sample_height(bp.x, bp.z) + 0.45f, 0.08f);
        STRATUM_EXPECT_NEAR(cp.y, td->sample_height(cp.x, cp.z) + 0.80f, 0.12f);

        // 4. Rank 7 CharacterController walking smoothly UP gentle ~18-deg slope and blocked by ~69-deg cliff!
        physics::CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f;
        ccd.max_slope_deg = 42.0f;
        ccd.step_height = 0.35f;
        physics::CharacterController cc(ccd, Vec3(-6.0f, 1.05f, 4.0f));

        // Walk east (+X) across flat ground (-6..-4), UP the ~18-deg ramp (-4..8), onto plateau (~10)
        for (int i = 0; i < 240; ++i) {
            (void)cc.move(pw, Vec3(4.5f, 0.0f, 0.0f), 1.0f / 60.0f);
        }
        const Vec3 mid_pos = cc.position();
        STRATUM_EXPECT_TRUE(cc.is_grounded());
        STRATUM_EXPECT_TRUE(mid_pos.x > 8.5f);
        STRATUM_EXPECT_NEAR(mid_pos.y - 0.90f, td->sample_height(mid_pos.x, mid_pos.z), 0.15f);

        // Keep pushing east (+X) into the steep ~69-deg cliff (x in [14..16]): MUST NOT climb to y=9!
        for (int i = 0; i < 180; ++i) {
            (void)cc.move(pw, Vec3(4.5f, 0.0f, 0.0f), 1.0f / 60.0f);
        }
        const Vec3 blocked_pos = cc.position();
        STRATUM_EXPECT_TRUE(blocked_pos.x < 15.8f);
        STRATUM_EXPECT_TRUE(blocked_pos.y < 6.5f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(navmesh_over_terrain_hills_and_cliff_rejection) {
    {
        auto td = make_ramp_and_cliff_terrain();
        ecs::World world;
        assets::AssetRegistry reg;

        const ecs::Entity e = world.create_entity();
        world.add_component(e, ecs::TransformComponent{});
        ecs::TerrainComponent tc{};
        tc.width = td->width();
        tc.depth = td->depth();
        tc.world_size_x = td->world_size_x();
        tc.world_size_z = td->world_size_z();
        tc.height_scale = td->height_scale();
        tc.terrain_data = td;
        world.add_component(e, std::move(tc));

        const nav::NavGeometryInput geom = nav::collect_nav_geometry(world, reg, true);
        STRATUM_EXPECT_TRUE(geom.indices.size() >= 3u * 100u);

        nav::NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.cell_height = 0.2f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.max_slope_deg = 40.0f;
        cfg.max_climb_height = 0.45f;
        cfg.tile_size_cells = 16;

        nav::NavMesh nm;
        STRATUM_EXPECT_TRUE(nm.build(geom, cfg).has_value());
        STRATUM_EXPECT_TRUE(nm.total_poly_count() > 10u);

        // Path UP the gentle ~18-deg terrain ramp (-10, 0, 0) -> (10, 3.84, 0) MUST succeed!
        auto ramp_path = nav::NavPathfinder::find_path(nm, Vec3(-10.0f, 0.0f, 0.0f), Vec3(10.0f, 3.84f, 0.0f));
        STRATUM_EXPECT_TRUE(ramp_path.has_value());
        if (ramp_path) {
            STRATUM_EXPECT_TRUE(ramp_path->complete);
            STRATUM_EXPECT_TRUE(ramp_path->waypoints.size() >= 2u);
            STRATUM_EXPECT_NEAR(ramp_path->waypoints.back().position.y, 3.84f, 0.45f);
        }

        // Path ACROSS the steep ~69-deg cliff (10, 3.84, 0) -> (20, 9.0, 0) MUST NOT be complete!
        auto cliff_path = nav::NavPathfinder::find_path(nm, Vec3(10.0f, 3.84f, 0.0f), Vec3(20.0f, 9.0f, 0.0f));
        STRATUM_EXPECT_TRUE(!cliff_path.has_value() || !cliff_path->complete);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(terrain_brush_sculpt_paint_undo_redo_and_scene_mcp_roundtrip) {
    TempDirGuard tmp("brush_mcp");
    {
        // 1. .stscene DSL + JSON roundtrip + StagedScene instantiation
        const std::string dsl = R"stscene(
scene "TerrainRoundtrip" {
  version: 2
  camera "MainCamera" { pos: [0, 8, 16], look_at: [0, 0, 0], fov: 60, near: 0.1, far: 300, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 1, 1], intensity: 3.0 }
  entity "Landscape" {
    pos: [0, 0, 0]
    terrain: {
      width: 33, depth: 33, world_size_x: 32.0, world_size_z: 32.0, height_scale: 8.0,
      procedural_seed: 777, procedural_octaves: 4, procedural_frequency: 0.06,
      flat_center_radius: 4.0, flat_center_blend: 3.0, flat_center_height: 0.5, flat_center_xz: [0, 0],
      layer_albedo: [[0.2, 0.45, 0.18], [0.45, 0.32, 0.2], [0.4, 0.4, 0.42], [0.9, 0.92, 0.96]],
      layer_roughness: [0.85, 0.9, 0.75, 0.55],
      layer_metallic: [0.0, 0.0, 0.05, 0.0],
      layer_tiling: [10.0, 10.0, 8.0, 8.0],
      lod_max_depth: 3, leaf_grid_cells: 8, lod_distance_scale: 1.5, skirt_depth: 0.5,
      visible: true, cast_shadows: true, enable_collider: true
    }
  }
}
)stscene";
        auto doc_res = scene::parse_stscene(dsl);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        if (!doc_res) return;

        const std::string formatted = scene::format_stscene(*doc_res);
        auto doc_res2 = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(doc_res2.has_value());
        STRATUM_EXPECT_TRUE(doc_res2 && *doc_res2 == *doc_res);

        const auto json = scene::scene_to_json(*doc_res);
        auto from_json = scene::scene_from_json(json);
        STRATUM_EXPECT_TRUE(from_json.has_value());
        STRATUM_EXPECT_TRUE(from_json && *from_json == *doc_res);

        // 2. Instantiate + PhysicsWorld sync + Sculpt/Paint Brushes via UndoStack
        ecs::World world;
        assets::AssetRegistry reg;
        auto emap_res = scene::instantiate_scene(*doc_res, world, reg);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        if (!emap_res) return;

        physics::PhysicsWorld pw;
        pw.sync_from_ecs(world);

        const ecs::Entity tent = emap_res->entities.at("Landscape");
        auto* tc = world.get<ecs::TerrainComponent>(tent);
        STRATUM_EXPECT_TRUE(tc != nullptr);
        auto td = terrain::terrain_data_from_component(*tc);
        STRATUM_EXPECT_TRUE(td != nullptr && td->is_valid());

        const uint64_t orig_checksum = td->compute_checksum();
        const float orig_h = td->sample_height(0.0f, 0.0f);
        STRATUM_EXPECT_NEAR(orig_h, 0.5f, 1e-3f);

        editor::EditorCommandContext ctx{};
        ctx.doc = &(*doc_res);
        ctx.world = &world;
        ctx.assets = &reg;
        ctx.entity_map = &(*emap_res);
        ctx.on_terrain_edited = [&](ecs::Entity ent, const AABB& dirty) {
            if (auto* c = world.get<ecs::TerrainComponent>(ent); c && c->physics_body_handle != UINT32_MAX) {
                pw.refresh_heightfield_body(c->physics_body_handle, &dirty);
            }
        };

        editor::UndoStack stack;
        const uint64_t stroke_tok = stack.begin_merge_group();

        auto push_brush = [&](Vec3 hit_p, const terrain::TerrainBrushParams& bp, uint64_t tok) {
            terrain::TerrainBrushDelta delta{};
            STRATUM_EXPECT_TRUE(terrain::apply_terrain_brush(*td, Vec3::zero(), hit_p, bp, &delta));
            terrain::apply_terrain_delta(*td, delta, false);
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<editor::TerrainBrushCommand>("Landscape", std::move(delta), tok, "Brush"),
                ctx).has_value());
        };

        // Coalesced two-dab Raise stroke + separate SplatPaint stroke
        terrain::TerrainBrushParams raise_p{terrain::TerrainBrushMode::Raise, 4.0f, 2.0f, 0.5f, 0.0f, 0u};
        push_brush(Vec3(0.0f, 0.0f, 0.0f), raise_p, stroke_tok);
        push_brush(Vec3(1.0f, 0.0f, 0.0f), raise_p, stroke_tok);
        stack.end_merge_group();
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u); // merged into 1 stroke!

        const float raised_h = td->sample_height(0.0f, 0.0f);
        STRATUM_EXPECT_TRUE(raised_h > orig_h + 2.5f);
        const auto ray_raised = pw.raycast(Vec3(0.0f, 20.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 40.0f);
        STRATUM_EXPECT_TRUE(ray_raised.hit);
        STRATUM_EXPECT_NEAR(ray_raised.point.y, raised_h, 0.05f);

        // Paint layer 3 (Snow) at center
        terrain::TerrainBrushParams paint_p{terrain::TerrainBrushMode::SplatPaint, 3.0f, 1.0f, 0.2f, 0.0f, 3u};
        push_brush(Vec3(0.0f, 0.0f, 0.0f), paint_p, 0u);
        STRATUM_EXPECT_EQ(stack.undo_count(), 2u);
        STRATUM_EXPECT_TRUE(td->sample_splat_local(0.0f, 0.0f).w > 0.9f);

        // Smooth & Flatten sanity checks
        terrain::TerrainBrushParams smooth_p{terrain::TerrainBrushMode::Smooth, 3.0f, 0.5f, 0.5f, 0.0f, 0u};
        push_brush(Vec3(0.0f, 0.0f, 0.0f), smooth_p, 0u);
        terrain::TerrainBrushParams flat_p{terrain::TerrainBrushMode::Flatten, 3.0f, 1.0f, 0.2f, 1.25f, 0u};
        push_brush(Vec3(0.0f, 0.0f, 0.0f), flat_p, 0u);
        STRATUM_EXPECT_NEAR(td->sample_height(0.0f, 0.0f), 1.25f, 0.05f);

        // Undo ALL 4 commands -> bit-exact original checksum & physics raycast height!
        while (stack.can_undo()) {
            STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        }
        STRATUM_EXPECT_EQ(td->compute_checksum(), orig_checksum);
        const auto ray_undone = pw.raycast(Vec3(0.0f, 20.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 40.0f);
        STRATUM_EXPECT_TRUE(ray_undone.hit);
        STRATUM_EXPECT_NEAR(ray_undone.point.y, orig_h, 0.02f);

        // Redo all -> restores flattened 1.25 height!
        while (stack.can_redo()) {
            STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        }
        STRATUM_EXPECT_NEAR(td->sample_height(0.0f, 0.0f), 1.25f, 0.05f);

        // 3. Rank 10 MCP scene.query / scene.patch / scene.diff roundtrip with terrain
        const std::filesystem::path spath = tmp.path / "mcp_terrain.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stscene(spath, *doc_res).has_value());

        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.scene_path = spath;
        mcp::AuthoringSession sess;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        scene::JsonValue qargs = scene::JsonValue::make_object();
        qargs.set("component", "terrain");
        auto qres = sess.call_tool("scene.query", qargs);
        STRATUM_EXPECT_TRUE(qres.has_value());
        if (qres) {
            const auto* ents = qres->find("entities");
            STRATUM_EXPECT_TRUE(ents && ents->is_array() && ents->array_val.size() == 1u);
        }

        scene::JsonValue ops = scene::JsonValue::make_array();
        scene::JsonValue op = scene::JsonValue::make_object();
        op.set("op", "set");
        op.set("entity", "Landscape");
        op.set("field", "terrain.height_scale");
        op.set("value", 11.5);
        ops.push_back(std::move(op));
        scene::JsonValue pargs = scene::JsonValue::make_object();
        pargs.set("ops", std::move(ops));
        auto pres = sess.call_tool("scene.patch", pargs);
        STRATUM_EXPECT_TRUE(pres.has_value());

        auto dres = sess.call_tool("scene.diff", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            const auto* mods = dres->find("modified_entities");
            STRATUM_EXPECT_TRUE(mods && mods->is_array() && !mods->array_val.empty());
        }

        // Reject unknown terrain patch field cleanly (Regression #6)
        {
            scene::JsonValue bad_ops = scene::JsonValue::make_array();
            scene::JsonValue bop = scene::JsonValue::make_object();
            bop.set("op", "set");
            bop.set("entity", "Landscape");
            bop.set("field", "terrain.totally_bogus_key");
            bop.set("value", 42.0);
            bad_ops.push_back(std::move(bop));
            scene::JsonValue bargs = scene::JsonValue::make_object();
            bargs.set("ops", std::move(bad_ops));
            auto bres = sess.call_tool("scene.patch", bargs);
            STRATUM_EXPECT_FALSE(bres.has_value());
        }
        sess.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank17_verifier_regressions_npot_cracks_uaf_ubsan_and_validation) {
    TempDirGuard tmp("r17_reg");
    {
        // 1. True shared-border polyline crack test on POT & NPOT grids (17x23, 36x36, 68x68, 65x65)
        struct GridCase { uint32_t w; uint32_t d; float dist_scale; };
        const GridCase cases[] = {
            {17u, 23u, 0.55f},
            {36u, 36u, 0.55f},
            {68u, 68u, 0.58f},
            {65u, 65u, 0.60f}
        };

        auto eval_polyline = [](const std::vector<std::pair<float, float>>& pts, float t) -> float {
            if (pts.empty()) return 0.0f;
            if (t <= pts.front().first) return pts.front().second;
            if (t >= pts.back().first) return pts.back().second;
            for (size_t k = 0u; k + 1u < pts.size(); ++k) {
                if (t >= pts[k].first - 1e-5f && t <= pts[k + 1u].first + 1e-5f) {
                    const float span = pts[k + 1u].first - pts[k].first;
                    const float a = (span > 1e-6f) ? std::clamp((t - pts[k].first) / span, 0.0f, 1.0f) : 0.0f;
                    return pts[k].second + a * (pts[k + 1u].second - pts[k].second);
                }
            }
            return pts.back().second;
        };

        for (const GridCase& gc : cases) {
            terrain::TerrainData td;
            terrain::TerrainProceduralParams pp{};
            pp.seed = 1337u + gc.w * 31u + gc.d;
            pp.octaves = 5u;
            pp.frequency = 0.08f;
            pp.ridge_weight = 0.5f;
            STRATUM_EXPECT_TRUE(td.generate_procedural(gc.w, gc.d, 80.0f, 80.0f, 18.0f, pp).has_value());

            terrain::TerrainLodConfig lcfg{};
            lcfg.max_lod_levels = 4u;
            lcfg.leaf_grid_cells = 8u;
            lcfg.lod_distance_scale = gc.dist_scale;
            lcfg.geometric_error_threshold = 100.0f;
            lcfg.skirt_depth = 0.0f;

            terrain::TerrainQuadtree qt;
            qt.build(td, lcfg);
            std::vector<terrain::TerrainChunkDesc> chunks;
            const auto stats = qt.select_chunks(Vec3(-38.0f, 2.0f, -38.0f), chunks);
            STRATUM_EXPECT_TRUE(stats.chunk_count >= 2u);
            if (gc.w >= 36u) {
                STRATUM_EXPECT_TRUE(stats.distinct_lod_count >= 2u);
            }

            std::vector<terrain::TerrainChunkMesh> meshes(chunks.size());
            for (size_t i = 0u; i < chunks.size(); ++i) {
                terrain::TerrainQuadtree::build_chunk_mesh(td, chunks[i], 0.0f, meshes[i]);
            }

            // Extract border polylines on EVERY adjacent chunk pair and verify max gap < 1e-4f
            float max_gap = 0.0f;
            for (size_t i = 0u; i < chunks.size(); ++i) {
                const auto& a = chunks[i];
                const uint32_t anx = (a.size_x + a.stride - 1u) / a.stride + 1u;
                const uint32_t anz = (a.size_z + a.stride - 1u) / a.stride + 1u;
                for (size_t j = i + 1u; j < chunks.size(); ++j) {
                    const auto& b = chunks[j];
                    const uint32_t bnx = (b.size_x + b.stride - 1u) / b.stride + 1u;
                    const uint32_t bnz = (b.size_z + b.stride - 1u) / b.stride + 1u;

                    const bool ov_x = (a.x0 < b.x0 + b.size_x) && (b.x0 < a.x0 + a.size_x);
                    const bool ov_z = (a.z0 < b.z0 + b.size_z) && (b.z0 < a.z0 + a.size_z);

                    // Shared vertical (constant X) border
                    if ((a.x0 + a.size_x == b.x0 || b.x0 + b.size_x == a.x0) && ov_z) {
                        const uint32_t acol = (a.x0 + a.size_x == b.x0) ? (anx - 1u) : 0u;
                        const uint32_t bcol = (a.x0 + a.size_x == b.x0) ? 0u : (bnx - 1u);
                        std::vector<std::pair<float, float>> pa, pb;
                        for (uint32_t gz = 0u; gz < anz; ++gz) {
                            const auto& v = meshes[i].vertices[gz * anx + acol];
                            pa.emplace_back(v.position.z, v.position.y);
                        }
                        for (uint32_t gz = 0u; gz < bnz; ++gz) {
                            const auto& v = meshes[j].vertices[gz * bnx + bcol];
                            pb.emplace_back(v.position.z, v.position.y);
                        }
                        const float lo = std::max(pa.front().first, pb.front().first);
                        const float hi = std::min(pa.back().first, pb.back().first);
                        for (const auto& [tz, y] : pa) {
                            if (tz >= lo - 1e-4f && tz <= hi + 1e-4f) {
                                max_gap = std::max(max_gap, std::abs(y - eval_polyline(pb, tz)));
                            }
                        }
                        for (const auto& [tz, y] : pb) {
                            if (tz >= lo - 1e-4f && tz <= hi + 1e-4f) {
                                max_gap = std::max(max_gap, std::abs(y - eval_polyline(pa, tz)));
                            }
                        }
                    }

                    // Shared horizontal (constant Z) border
                    if ((a.z0 + a.size_z == b.z0 || b.z0 + b.size_z == a.z0) && ov_x) {
                        const uint32_t arow = (a.z0 + a.size_z == b.z0) ? (anz - 1u) : 0u;
                        const uint32_t brow = (a.z0 + a.size_z == b.z0) ? 0u : (bnz - 1u);
                        std::vector<std::pair<float, float>> pa, pb;
                        for (uint32_t gx = 0u; gx < anx; ++gx) {
                            const auto& v = meshes[i].vertices[arow * anx + gx];
                            pa.emplace_back(v.position.x, v.position.y);
                        }
                        for (uint32_t gx = 0u; gx < bnx; ++gx) {
                            const auto& v = meshes[j].vertices[brow * bnx + gx];
                            pb.emplace_back(v.position.x, v.position.y);
                        }
                        const float lo = std::max(pa.front().first, pb.front().first);
                        const float hi = std::min(pa.back().first, pb.back().first);
                        for (const auto& [tx, y] : pa) {
                            if (tx >= lo - 1e-4f && tx <= hi + 1e-4f) {
                                max_gap = std::max(max_gap, std::abs(y - eval_polyline(pb, tx)));
                            }
                        }
                        for (const auto& [tx, y] : pb) {
                            if (tx >= lo - 1e-4f && tx <= hi + 1e-4f) {
                                max_gap = std::max(max_gap, std::abs(y - eval_polyline(pa, tx)));
                            }
                        }
                    }
                }
            }
            STRATUM_EXPECT_TRUE(max_gap < 1e-4f);
        }

        // 2. Regression #1: TerrainBrushCommand::try_merge safe against replaced/freed TerrainData (no UAF)
        {
            ecs::World world;
            scene::SceneDocument doc{};
            scene::EntityMap emap{};
            assets::AssetRegistry reg;
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{});
            auto td1 = std::make_shared<terrain::TerrainData>();
            STRATUM_EXPECT_TRUE(td1->create_flat(17u, 17u, 16.0f, 16.0f, 0.0f, 8.0f).has_value());
            ecs::TerrainComponent tc{};
            tc.width = 17u;
            tc.depth = 17u;
            tc.terrain_data = td1;
            world.add_component(e, std::move(tc));
            emap.entities.emplace("Land", e);

            editor::UndoStack stack;
            editor::EditorCommandContext ctx{};
            ctx.doc = &doc;
            ctx.world = &world;
            ctx.assets = &reg;
            ctx.entity_map = &emap;

            terrain::TerrainBrushDelta d1{};
            STRATUM_EXPECT_TRUE(terrain::apply_terrain_brush(*td1, Vec3::zero(), Vec3::zero(),
                terrain::TerrainBrushParams{terrain::TerrainBrushMode::Raise, 3.0f, 1.0f, 0.5f, 0.0f, 0u}, &d1));
            terrain::apply_terrain_delta(*td1, d1, false);
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<editor::TerrainBrushCommand>("Land", d1, 99u, "Stroke1"), ctx).has_value());

            // Replace & free td1 (simulating Play->Stop or external terrain reload) under active merge token 99!
            auto td2 = std::make_shared<terrain::TerrainData>();
            STRATUM_EXPECT_TRUE(td2->create_flat(17u, 17u, 16.0f, 16.0f, 0.0f, 8.0f).has_value());
            world.get<ecs::TerrainComponent>(e)->terrain_data = td2;
            td1.reset(); // td1 is now freed!

            terrain::TerrainBrushDelta d2{};
            STRATUM_EXPECT_TRUE(terrain::apply_terrain_brush(*td2, Vec3::zero(), Vec3(1.0f, 0.0f, 0.0f),
                terrain::TerrainBrushParams{terrain::TerrainBrushMode::Raise, 3.0f, 1.5f, 0.5f, 0.0f, 0u}, &d2));
            terrain::apply_terrain_delta(*td2, d2, false);
            // Must NOT UAF on freed td1, and must NOT merge across distinct TerrainData instances!
            STRATUM_EXPECT_TRUE(stack.execute_and_push(
                std::make_unique<editor::TerrainBrushCommand>("Land", d2, 99u, "Stroke2"), ctx).has_value());
            STRATUM_EXPECT_EQ(stack.undo_count(), 2u);
        }

        // 3. Regression #5: UBSan float-cast-overflow & NaN/Inf resilience across TerrainData, Brush, Heightfield
        {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();

            terrain::TerrainData td;
            terrain::TerrainProceduralParams bad_pp{};
            bad_pp.frequency = qnan;
            STRATUM_EXPECT_FALSE(td.generate_procedural(17u, 17u, 16.0f, 16.0f, 8.0f, bad_pp).has_value());

            terrain::TerrainProceduralParams huge_pp{};
            huge_pp.frequency = 500.0f;
            STRATUM_EXPECT_TRUE(td.generate_procedural(17u, 17u, 10000.0f, 10000.0f, 8.0f, huge_pp).has_value());
            STRATUM_EXPECT_TRUE(std::isfinite(td.sample_height_local(0.0f, 0.0f)));

            // NaN/Inf sampling must never UB or return NaN
            STRATUM_EXPECT_TRUE(std::isfinite(td.sample_height_local(qnan, 0.0f)));
            STRATUM_EXPECT_TRUE(std::isfinite(td.sample_height_local(inf, -inf)));
            const Vec3 tn = td.sample_triangle_normal_local(qnan, inf);
            const Vec3 sn = td.sample_normal_local(-inf, qnan);
            const Float4 sp = td.sample_splat_local(qnan, qnan);
            STRATUM_EXPECT_TRUE(std::isfinite(tn.y) && std::isfinite(sn.y) && std::isfinite(sp.x));

            // set_origin ignores NaN
            const Float3 orig_before = td.origin();
            td.set_origin(Float3{qnan, 0.0f, 0.0f});
            STRATUM_EXPECT_EQ(td.origin().x, orig_before.x);

            // Huge world_hit_pos brush must early-out cleanly without float-cast-overflow
            terrain::TerrainBrushParams ok_p{terrain::TerrainBrushMode::Raise, 5.0f, 1.0f, 0.5f, 0.0f, 0u};
            STRATUM_EXPECT_FALSE(terrain::apply_terrain_brush(td, Vec3::zero(), Vec3(1e12f, 0.0f, -1e12f), ok_p));

            // Huge-span sphere sweep across heightfield must NOT overflow cell indices and MUST hit!
            auto flat_hf = std::make_shared<terrain::TerrainData>();
            STRATUM_EXPECT_TRUE(flat_hf->create_flat(17u, 17u, 32.0f, 32.0f, 0.0f, 8.0f).has_value());
            physics::PhysicsWorld pw;
            physics::BodyDesc hfd{};
            hfd.type = ecs::BodyType::Static;
            hfd.collider = physics::ColliderShape::heightfield_shape(flat_hf);
            STRATUM_EXPECT_TRUE(pw.create_body(hfd) != physics::kInvalidBody);

            // Huge-span horizontal sphere sweep starting at x = -1e10 across heightfield
            const auto sw_x = pw.sweep_shape(
                physics::ColliderShape::sphere(0.5f),
                Vec3(-1e10f, 0.25f, 0.0f),
                Quat::identity(),
                Vec3(1.0f, 0.0f, 0.0f),
                2e10f);
            STRATUM_EXPECT_TRUE(sw_x.hit);

            // Huge-span downward sphere sweep from y = 1e10
            const auto sw_y = pw.sweep_shape(
                physics::ColliderShape::sphere(0.5f),
                Vec3(0.0f, 1e10f, 0.0f),
                Quat::identity(),
                Vec3(0.0f, -1.0f, 0.0f),
                2e10f);
            STRATUM_EXPECT_TRUE(sw_y.hit);
            STRATUM_EXPECT_NEAR(sw_y.point.y, 0.0f, 0.05f);
        }

        // 4. Regression #6: Lossless DSL roundtrip when flat_center_radius==0 + validate_scene checks
        {
            scene::SceneDocument d{};
            d.schema_version = 2u;
            d.name = "DslFlatCenterRoundtrip";
            scene::SceneEntity e{};
            e.name = "Land";
            scene::SceneTerrain tr{};
            tr.width = 17u;
            tr.depth = 17u;
            tr.flat_center_radius = 0.0f;
            tr.flat_center_blend = 0.0f;
            tr.flat_center_height = 2.5f;
            tr.flat_center_xz = Float2{3.0f, -4.0f};
            e.terrain = tr;
            d.entities.push_back(e);

            STRATUM_EXPECT_TRUE(scene::validate_scene(d).has_value());
            const std::string text = scene::format_stscene(d);
            auto parsed = scene::parse_stscene(text);
            STRATUM_EXPECT_TRUE(parsed.has_value());
            if (parsed) {
                STRATUM_EXPECT_TRUE(*parsed == d);
            }

            // Validation rejects invalid procedural / error threshold params
            scene::SceneDocument bad = d;
            bad.entities[0].terrain->procedural_octaves = 0u;
            STRATUM_EXPECT_FALSE(scene::validate_scene(bad).has_value());

            bad = d;
            bad.entities[0].terrain->geometric_error_threshold = -0.5f;
            STRATUM_EXPECT_FALSE(scene::validate_scene(bad).has_value());

            bad = d;
            bad.entities[0].terrain->rock_slope_deg = 95.0f;
            STRATUM_EXPECT_FALSE(scene::validate_scene(bad).has_value());
        }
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
