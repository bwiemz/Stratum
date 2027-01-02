#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const char* prefix) {
        const auto base = core::os_temp_dir();
        const uint64_t pid = core::os_pid();
        static uint64_t seq = 0u;
        path = base / (std::string(prefix) + "_" + std::to_string(pid) + "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

terrain::TerrainData make_test_hill_terrain() {
    terrain::TerrainData td;
    terrain::TerrainProceduralParams pp{};
    pp.seed = 2300u;
    pp.octaves = 4u;
    pp.frequency = 0.055f;
    pp.lacunarity = 2.0f;
    pp.gain = 0.5f;
    pp.ridge_weight = 0.35f;
    pp.flat_center_radius = 6.0f;
    pp.flat_center_blend = 4.0f;
    pp.flat_center_height = 0.0f;

    terrain::TerrainAutoSplatParams sp{};
    sp.rock_slope_deg = 28.0f;
    sp.snow_height_frac = 0.70f;
    sp.dirt_height_frac = 0.25f;

    auto st = td.generate_procedural(65u, 65u, 64.0f, 64.0f, 12.0f, pp, sp);
    STRATUM_EXPECT_TRUE(st.has_value());
    return td;
}

} // namespace

STRATUM_TEST(rank23_procedural_foliage_meshes_root_pinned_and_valid) {
    {
        assets::AssetRegistry reg;
        for (const char* uri : {"proc://grass_tuft", "proc://pine_tree", "proc://shrub"}) {
            STRATUM_EXPECT_TRUE(assets::is_supported_procedural_uri(uri));
            auto id = reg.load_mesh(uri);
            STRATUM_EXPECT_TRUE(id.has_value());
            if (!id) continue;
            const assets::MeshData* md = reg.get_mesh(*id);
            STRATUM_EXPECT_TRUE(md != nullptr);
            if (!md) continue;
            STRATUM_EXPECT_TRUE(md->vertices.size() >= 12u);
            STRATUM_EXPECT_TRUE(md->indices.size() >= 18u);
            STRATUM_EXPECT_TRUE(md->aabb_min.y >= -1e-4f);
            STRATUM_EXPECT_TRUE(md->aabb_max.y > 0.5f);
            STRATUM_EXPECT_TRUE(md->bounding_sphere.w > 0.1f);
            bool has_root_at_zero = false;
            for (const auto& v : md->vertices) {
                STRATUM_EXPECT_TRUE(std::isfinite(v.pos[0]) && std::isfinite(v.pos[1]) && std::isfinite(v.pos[2]));
                if (v.pos[1] <= 1e-4f) has_root_at_zero = true;
            }
            STRATUM_EXPECT_TRUE(has_root_at_zero);

            // Regression #1: verify 100% outward-CCW triangle winding vs decoded vertex normals (0 inward!)
            uint32_t non_degen = 0u;
            uint32_t inward = 0u;
            uint32_t down_caps = 0u;
            for (size_t i = 0u; i + 2u < md->indices.size(); i += 3u) {
                const auto& v0 = md->vertices[md->indices[i + 0u]];
                const auto& v1 = md->vertices[md->indices[i + 1u]];
                const auto& v2 = md->vertices[md->indices[i + 2u]];
                const Vec3 p0(v0.pos[0], v0.pos[1], v0.pos[2]);
                const Vec3 p1(v1.pos[0], v1.pos[1], v1.pos[2]);
                const Vec3 p2(v2.pos[0], v2.pos[1], v2.pos[2]);
                const Vec3 tn = cross(p1 - p0, p2 - p0);
                if (length_sq(tn) <= 1e-10f) continue;
                ++non_degen;
                const Vec3 n0(assets::decode_oct_snorm16x2(v0.normal_oct));
                const Vec3 n1(assets::decode_oct_snorm16x2(v1.normal_oct));
                const Vec3 n2(assets::decode_oct_snorm16x2(v2.normal_oct));
                const Vec3 avg_n = n0 + n1 + n2;
                if (dot(tn, avg_n) <= 0.0f) {
                    ++inward;
                }
                if (normalize(tn).y < -0.95f) {
                    ++down_caps;
                }
            }
            STRATUM_EXPECT_TRUE(non_degen > 10u);
            STRATUM_EXPECT_EQ(inward, 0u);
            if (std::string_view(uri) == "proc://pine_tree") {
                STRATUM_EXPECT_TRUE(down_caps >= 30u); // 3 closed canopy undersides
            }
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_bridson_poisson_disk_spacing_determinism_and_grid_mode) {
    {
        const terrain::TerrainData td = make_test_hill_terrain();
        const Vec3 origin(4.0f, 1.0f, -3.0f);

        terrain::FoliageLayerDesc desc{};
        desc.name = "PoissonGrass";
        desc.placement_mode = terrain::FoliagePlacementMode::PoissonDisk;
        desc.min_spacing_m = 2.25f;
        desc.density_scale = 1.0f;
        desc.max_slope_deg = 85.0f;
        desc.splat_layer_index = -1;
        desc.seed = 4242u;

        terrain::detail::TerrainVector<terrain::FoliageInstance> run_a;
        terrain::detail::TerrainVector<terrain::FoliageInstance> run_b;
        terrain::detail::TerrainVector<terrain::FoliageInstance> run_seed2;

        terrain::generate_foliage_layer(desc, td, origin, 0u, run_a);
        terrain::generate_foliage_layer(desc, td, origin, 0u, run_b);
        desc.seed = 9999u;
        terrain::generate_foliage_layer(desc, td, origin, 0u, run_seed2);

        STRATUM_EXPECT_TRUE(run_a.size() > 150u);
        STRATUM_EXPECT_EQ(run_a.size(), run_b.size());
        for (size_t i = 0u; i < run_a.size(); ++i) {
            STRATUM_EXPECT_TRUE(run_a[i] == run_b[i]);
        }
        STRATUM_EXPECT_TRUE(run_seed2.size() > 150u);
        STRATUM_EXPECT_TRUE(!(run_a[0] == run_seed2[0]));

        // Exact all-pairs Bridson Poisson-disk invariant: dist_xz(i, j) >= min_spacing_m!
        const float min_sp = desc.min_spacing_m;
        for (size_t i = 0u; i < run_a.size(); ++i) {
            const float expected_y = td.sample_height(run_a[i].position.x, run_a[i].position.z, origin);
            STRATUM_EXPECT_NEAR(run_a[i].position.y, expected_y, 1e-4f);
            STRATUM_EXPECT_TRUE(run_a[i].scale >= desc.min_scale && run_a[i].scale <= desc.max_scale);
            for (size_t j = i + 1u; j < run_a.size(); ++j) {
                const float dx = run_a[i].position.x - run_a[j].position.x;
                const float dz = run_a[i].position.z - run_a[j].position.z;
                const float dist = std::hypot(dx, dz);
                STRATUM_EXPECT_TRUE(dist >= min_sp - 1e-4f);
            }
        }

        // Density thinning (< 1.0) reduces instance count while keeping exact min_spacing_m!
        desc.seed = 4242u;
        desc.density_scale = 0.35f;
        terrain::detail::TerrainVector<terrain::FoliageInstance> run_thin;
        terrain::generate_foliage_layer(desc, td, origin, 0u, run_thin);
        STRATUM_EXPECT_TRUE(run_thin.size() > 20u && run_thin.size() < run_a.size());
        for (size_t i = 0u; i < run_thin.size(); ++i) {
            for (size_t j = i + 1u; j < run_thin.size(); ++j) {
                const float dist = std::hypot(run_thin[i].position.x - run_thin[j].position.x,
                                              run_thin[i].position.z - run_thin[j].position.z);
                STRATUM_EXPECT_TRUE(dist >= min_sp - 1e-4f);
            }
        }

        // Jittered-grid mode determinism
        desc.placement_mode = terrain::FoliagePlacementMode::JitteredGrid;
        desc.density_scale = 1.0f;
        desc.min_spacing_m = 4.0f;
        terrain::detail::TerrainVector<terrain::FoliageInstance> grid_a;
        terrain::detail::TerrainVector<terrain::FoliageInstance> grid_b;
        terrain::generate_foliage_layer(desc, td, origin, 1u, grid_a);
        terrain::generate_foliage_layer(desc, td, origin, 1u, grid_b);
        STRATUM_EXPECT_TRUE(grid_a.size() >= 200u);
        STRATUM_EXPECT_EQ(grid_a.size(), grid_b.size());
        for (size_t i = 0u; i < grid_a.size(); ++i) {
            STRATUM_EXPECT_TRUE(grid_a[i] == grid_b[i]);
            STRATUM_EXPECT_EQ(grid_a[i].layer_index, 1u);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Terrain).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_height_slope_splat_density_map_and_exclusion_filters) {
    {
        const terrain::TerrainData td = make_test_hill_terrain();
        const Vec3 origin(0.0f, 0.0f, 0.0f);

        terrain::FoliageLayerDesc desc{};
        desc.placement_mode = terrain::FoliagePlacementMode::PoissonDisk;
        desc.min_spacing_m = 1.6f;
        desc.min_height = 0.5f;
        desc.max_height = 7.5f;
        desc.max_slope_deg = 22.0f;
        desc.splat_layer_index = 0; // Grass
        desc.min_splat_weight = 0.45f;
        desc.exclusion_boxes.push_back(terrain::FoliageExclusionBox{
            {-10.0f, -5.0f, -10.0f},
            {10.0f, 20.0f, 10.0f}
        });

        // 2D density map masking out the right half (u >= 0.5 -> 0.0, u < 0.5 -> 1.0)
        desc.density_map.width = 4u;
        desc.density_map.height = 4u;
        desc.density_map.values.resize(16u, 0.0f);
        for (uint32_t z = 0u; z < 4u; ++z) {
            desc.density_map.values[static_cast<size_t>(z) * 4u + 0u] = 1.0f;
            desc.density_map.values[static_cast<size_t>(z) * 4u + 1u] = 0.0f;
            desc.density_map.values[static_cast<size_t>(z) * 4u + 2u] = 0.0f;
            desc.density_map.values[static_cast<size_t>(z) * 4u + 3u] = 0.0f;
        }

        terrain::detail::TerrainVector<terrain::FoliageInstance> out;
        terrain::generate_foliage_layer(desc, td, origin, 0u, out);
        STRATUM_EXPECT_TRUE(!out.empty());

        const float min_ny = std::cos(radians(desc.max_slope_deg));
        for (const auto& inst : out) {
            STRATUM_EXPECT_TRUE(inst.position.y >= desc.min_height - 1e-4f &&
                                inst.position.y <= desc.max_height + 1e-4f);
            STRATUM_EXPECT_FALSE(desc.exclusion_boxes[0].contains(
                inst.position.x, inst.position.y, inst.position.z));

            const Vec3 n = normalize(td.sample_normal(inst.position.x, inst.position.z, origin));
            STRATUM_EXPECT_TRUE(n.y >= min_ny - 1e-3f);

            const Float4 sw = td.sample_splat(inst.position.x, inst.position.z, origin);
            STRATUM_EXPECT_TRUE(sw.x >= desc.min_splat_weight - 1e-4f);

            // Density map is strictly 0 for u >= 1/3 (x >= origin.x + world_size_x/3 = -32 + 21.33 = -10.67)
            const float u = (inst.position.x - td.origin().x) / td.world_size_x();
            STRATUM_EXPECT_TRUE(u < 0.34f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_hostile_nan_inf_bounds_guards_and_stfoliage_roundtrip) {
    TempDirGuard tmp("foliage_hostile");
    {
        const terrain::TerrainData td = make_test_hill_terrain();
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();

        terrain::detail::TerrainVector<terrain::FoliageInstance> out;

        // Invalid / NaN / Inf / negative / reversed bounds must NEVER crash or trigger float-cast-overflow UB
        {
            terrain::FoliageLayerDesc bad{};
            bad.min_spacing_m = kNan;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.min_spacing_m = -1.0f;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.min_spacing_m = kInf;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.min_height = 10.0f;
            bad.max_height = 2.0f;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.max_slope_deg = kNan;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.density_scale = kNan;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            bad.cull_distance_m = 0.0f;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            bad = {};
            terrain::generate_foliage_layer(bad, td, Vec3(kNan, 0.0f, kInf), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());

            // Extreme tiny spacing capped cleanly without OOM or hang
            bad = {};
            bad.min_spacing_m = 0.0001f;
            bad.max_instances = 32u;
            terrain::generate_foliage_layer(bad, td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.size() <= 32u);

            // Empty invalid terrain
            terrain::TerrainData empty_td;
            terrain::generate_foliage_layer(terrain::FoliageLayerDesc{}, empty_td, Vec3::zero(), 0u, out);
            STRATUM_EXPECT_TRUE(out.empty());
        }

        // .stfoliage binary save/load lossless roundtrip + corrupt checksum rejection
        terrain::FoliageData fd;
        terrain::FoliageLayerDesc d0{};
        d0.name = "MeadowGrass";
        d0.min_spacing_m = 3.0f;
        d0.exclusion_boxes.push_back({{-4.0f, -2.0f, -4.0f}, {4.0f, 6.0f, 4.0f}});
        d0.density_map.width = 2u;
        d0.density_map.height = 2u;
        d0.density_map.values = {1.0f, 0.8f, 0.6f, 0.9f};
        (void)fd.add_layer(d0);
        terrain::regenerate_foliage(fd, td, Vec3::zero());
        STRATUM_EXPECT_TRUE(fd.total_instance_count() > 20u);

        const fs::path fpath = tmp.path / "meadow.stfoliage";
        STRATUM_EXPECT_TRUE(fd.save_stfoliage(fpath).has_value());
        auto loaded = terrain::FoliageData::load_stfoliage(fpath);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        if (loaded) {
            STRATUM_EXPECT_EQ(loaded->compute_checksum(), fd.compute_checksum());
            STRATUM_EXPECT_EQ(loaded->layer_count(), 1u);
            STRATUM_EXPECT_EQ(loaded->layers()[0].desc.density_map.values.size(), 4u);
        }

        // Corrupt 1 byte -> rejected with ParseError
        {
            std::ifstream ifs(fpath, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            raw[raw.size() / 2u] ^= 0x5Au;
            const fs::path bad_path = tmp.path / "corrupt.stfoliage";
            std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            ofs.close();
            auto bad_res = terrain::FoliageData::load_stfoliage(bad_path);
            STRATUM_EXPECT_FALSE(bad_res.has_value());
            STRATUM_EXPECT_EQ(bad_res.error().code, ErrorCode::ParseError);
        }

        // Regression #4: valid-checksum allocation bombs (dm_w=4096,dm_h=4096 / inst_cnt=1048576),
        // half-zero density dims, and trailing garbage bytes must all be rejected cleanly!
        {
            auto write_with_valid_checksum = [](const fs::path& p, std::vector<uint8_t> body) {
                uint64_t h = 14695981039346656037ULL;
                for (uint8_t b : body) {
                    h ^= static_cast<uint64_t>(b);
                    h *= 1099511628211ULL;
                }
                for (uint32_t s = 0u; s < 8u; ++s) {
                    body.push_back(static_cast<uint8_t>((h >> (s * 8u)) & 0xFFu));
                }
                std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
            };
            auto append_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
                for (uint32_t s = 0u; s < 4u; ++s) v.push_back(static_cast<uint8_t>((x >> (s * 8u)) & 0xFFu));
            };
            auto append_f32 = [&](std::vector<uint8_t>& v, float f) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &f, sizeof(bits));
                append_u32(v, bits);
            };
            auto build_layer_prefix = [&](uint32_t ex_cnt, uint32_t dm_w, uint32_t dm_h, uint32_t inst_cnt) {
                std::vector<uint8_t> body;
                append_u32(body, terrain::kStFoliageMagic);
                append_u32(body, terrain::kStFoliageVersion);
                append_u32(body, 1u); // layer_cnt
                append_u32(body, 1u); append_u32(body, 0u); // next_uid = 1
                append_u32(body, 0u); append_u32(body, 0u); append_u32(body, 0u); // 3 empty strings
                for (int k = 0; k < 7; ++k) append_f32(body, 0.5f); // albedo + pbr
                append_u32(body, 0u); // placement_mode
                for (int k = 0; k < 5; ++k) append_f32(body, 1.0f); // spacing..slope
                append_u32(body, 0xFFFFFFFFu); // splat_layer = -1
                for (int k = 0; k < 7; ++k) append_f32(body, 1.0f); // splat_w..cull_dist
                append_u32(body, 1u); // seed
                append_u32(body, 16u); // max_instances
                append_u32(body, 7u); // flags
                append_u32(body, ex_cnt);
                if (ex_cnt == 0u) {
                    append_u32(body, dm_w);
                    append_u32(body, dm_h);
                    if (dm_w == 0u && dm_h == 0u) {
                        append_u32(body, inst_cnt);
                    }
                }
                return body;
            };

            // 4a. Density map allocation bomb (4096x4096 with 0 data bytes)
            const fs::path p_dmbomb = tmp.path / "dm_bomb.stfoliage";
            write_with_valid_checksum(p_dmbomb, build_layer_prefix(0u, 4096u, 4096u, 0u));
            auto r_dm = terrain::FoliageData::load_stfoliage(p_dmbomb);
            STRATUM_EXPECT_FALSE(r_dm.has_value());
            STRATUM_EXPECT_EQ(r_dm.error().code, ErrorCode::ParseError);

            // 4b. Instance count allocation bomb (1048576 with 0 data bytes)
            const fs::path p_ibomb = tmp.path / "inst_bomb.stfoliage";
            write_with_valid_checksum(p_ibomb, build_layer_prefix(0u, 0u, 0u, 1048576u));
            auto r_inst = terrain::FoliageData::load_stfoliage(p_ibomb);
            STRATUM_EXPECT_FALSE(r_inst.has_value());
            STRATUM_EXPECT_EQ(r_inst.error().code, ErrorCode::ParseError);

            // 4c. Half-zero density map dimensions (4 x 0)
            const fs::path p_half = tmp.path / "dm_half_zero.stfoliage";
            write_with_valid_checksum(p_half, build_layer_prefix(0u, 4u, 0u, 0u));
            auto r_half = terrain::FoliageData::load_stfoliage(p_half);
            STRATUM_EXPECT_FALSE(r_half.has_value());
            STRATUM_EXPECT_EQ(r_half.error().code, ErrorCode::ParseError);

            // 4d. Valid file + trailing garbage bytes with valid checksum
            std::ifstream ifs(fpath, std::ios::binary);
            std::vector<uint8_t> valid_raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            STRATUM_EXPECT_TRUE(valid_raw.size() > 8u);
            valid_raw.resize(valid_raw.size() - 8u); // strip old checksum
            valid_raw.push_back(0xDEu);
            valid_raw.push_back(0xADu);
            valid_raw.push_back(0xBEu);
            valid_raw.push_back(0xEFu);
            const fs::path p_trail = tmp.path / "trailing.stfoliage";
            write_with_valid_checksum(p_trail, std::move(valid_raw));
            auto r_trail = terrain::FoliageData::load_stfoliage(p_trail);
            STRATUM_EXPECT_FALSE(r_trail.has_value());
            STRATUM_EXPECT_EQ(r_trail.error().code, ErrorCode::ParseError);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(foliage_bend_area_never_leaves_out_a_plant_that_bends) {
    using stratum::Vec3;
    using stratum::terrain::FoliageBendInteract;
    const auto stamp = [](float x, float z, float radius, float strength = 1.0f) {
        FoliageBendInteract s{};
        s.pos = {x, 0.0f, z};
        s.radius = radius;
        s.strength = strength;
        return s;
    };
    STRATUM_EXPECT_FALSE(stratum::terrain::foliage_bend_area({}).contains({0.0f, 0.0f, 0.0f}));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<FoliageBendInteract> useless{stamp(nan, 0.0f, 2.0f), stamp(0.0f, 0.0f, 0.0f), stamp(0.0f, 0.0f, 2.0f, 0.0f)};
    STRATUM_EXPECT_FALSE(stratum::terrain::foliage_bend_area(useless).contains({0.0f, 0.0f, 0.0f}));

    uint32_t state = 12345u;
    const auto random01 = [&state] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8u) / 16777216.0f;
    };
    uint64_t bent = 0u;
    uint64_t skipped = 0u;
    uint64_t wrong = 0u;
    for (const float origin : {0.0f, 150.0f, -3000.0f, 50000.0f}) {
        const std::vector<FoliageBendInteract> stamps{
            stamp(origin, origin, 1.5f), stamp(origin + 3.0f, origin - 1.0f, 2.3f), stamp(nan, origin, 50.0f)};
        const auto area = stratum::terrain::foliage_bend_area(stamps);
        for (int i = 0; i < 50000; ++i) {
            const Vec3 p(origin + 12.0f * (random01() - 0.5f), 0.2f, origin + 12.0f * (random01() - 0.5f));
            const Vec3 bend = stratum::terrain::evaluate_foliage_bend_vector(p, stamps);
            const bool bends = bend.x != 0.0f || bend.y != 0.0f || bend.z != 0.0f;
            const bool inside = area.contains(p.to_float3());
            bent += bends ? 1u : 0u;
            skipped += inside ? 0u : 1u;
            wrong += bends && !inside ? 1u : 0u;
        }
    }
    STRATUM_EXPECT_EQ(wrong, 0ULL);
    STRATUM_EXPECT_TRUE(bent > 10000ULL);
    STRATUM_EXPECT_TRUE(skipped > 100000ULL);
}

STRATUM_TEST(rank23_foliage_brush_command_undo_redo_and_merge) {
    {
        const terrain::TerrainData td = make_test_hill_terrain();
        ecs::World world;
        scene::EntityMap emap;
        const ecs::Entity ent = world.create_entity();
        emap.entities["Hills"] = ent;

        auto fd = std::make_shared<terrain::FoliageData>();
        terrain::FoliageLayerDesc d0{};
        d0.name = "PaintedGrass";
        d0.min_spacing_m = 1.2f;
        d0.max_slope_deg = 85.0f;
        (void)fd->add_layer(d0);
        ecs::FoliageComponent fc{};
        fc.foliage_data = fd;
        world.add_component(ent, fc);

        editor::EditorCommandContext ctx{};
        ctx.world = &world;
        ctx.entity_map = &emap;
        editor::UndoStack stack;

        const uint64_t chk_initial = fd->compute_checksum();
        STRATUM_EXPECT_EQ(fd->total_instance_count(), 0u);

        // Two Paint strokes sharing merge_token -> coalesced into 1 Undo command!
        const uint64_t tok = stack.begin_merge_group();
        terrain::FoliageBrushParams p1{};
        p1.mode = terrain::FoliageBrushMode::Paint;
        p1.layer_index = 0u;
        p1.radius = 4.0f;
        p1.stroke_seed = 11u;
        terrain::FoliageBrushDelta d_paint1{};
        STRATUM_EXPECT_TRUE(terrain::apply_foliage_brush(*fd, &td, Vec3::zero(), Vec3(12.0f, 0.0f, 12.0f), p1, &d_paint1));
        terrain::apply_foliage_delta(*fd, d_paint1, false);
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::FoliageBrushCommand>("Hills", std::move(d_paint1), tok, "Paint"),
            ctx).has_value());

        const size_t after_p1 = fd->total_instance_count();
        STRATUM_EXPECT_TRUE(after_p1 >= 3u);

        p1.stroke_seed = 22u;
        terrain::FoliageBrushDelta d_paint2{};
        STRATUM_EXPECT_TRUE(terrain::apply_foliage_brush(*fd, &td, Vec3::zero(), Vec3(14.5f, 0.0f, 12.0f), p1, &d_paint2));
        terrain::apply_foliage_delta(*fd, d_paint2, false);
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::FoliageBrushCommand>("Hills", std::move(d_paint2), tok, "Paint"),
            ctx).has_value());
        stack.end_merge_group();

        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        const size_t after_p2 = fd->total_instance_count();
        STRATUM_EXPECT_TRUE(after_p2 > after_p1);
        const uint64_t chk_painted = fd->compute_checksum();

        // Erase brush removes instances inside radius
        terrain::FoliageBrushParams pe{};
        pe.mode = terrain::FoliageBrushMode::Erase;
        pe.layer_index = 0u;
        pe.radius = 3.0f;
        terrain::FoliageBrushDelta d_erase{};
        STRATUM_EXPECT_TRUE(terrain::apply_foliage_brush(*fd, &td, Vec3::zero(), Vec3(12.0f, 0.0f, 12.0f), pe, &d_erase));
        terrain::apply_foliage_delta(*fd, d_erase, false);
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::FoliageBrushCommand>("Hills", std::move(d_erase), 0u, "Erase"),
            ctx).has_value());

        const size_t after_erase = fd->total_instance_count();
        STRATUM_EXPECT_TRUE(after_erase < after_p2);
        const uint64_t chk_erased = fd->compute_checksum();

        // Undo Erase -> exact painted state; Undo merged Paint -> exact initial empty state!
        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_EQ(fd->total_instance_count(), after_p2);
        STRATUM_EXPECT_EQ(fd->compute_checksum(), chk_painted);

        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_EQ(fd->total_instance_count(), 0u);
        STRATUM_EXPECT_EQ(fd->compute_checksum(), chk_initial);

        // Redo Paint -> Redo Erase -> exact checksums restored!
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_EQ(fd->compute_checksum(), chk_painted);
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_EQ(fd->compute_checksum(), chk_erased);

        // Hostile NaN brush hit returns false without mutating
        terrain::FoliageBrushDelta noop{};
        STRATUM_EXPECT_FALSE(terrain::apply_foliage_brush(
            *fd, &td, Vec3::zero(), Vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f), pe, &noop));
        STRATUM_EXPECT_EQ(fd->compute_checksum(), chk_erased);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_stscene_stprefab_staged_reconcile_and_mcp_roundtrip) {
    TempDirGuard tmp("foliage_scene_mcp");
    {
        // 1. Author prefab with foliage + override in scene
        const fs::path prefab_path = tmp.path / "grove.stprefab";
        {
            std::ofstream ofs(prefab_path);
            ofs << R"stprefab(
prefab "AlpineGrove" {
  entity "GroveFoliage" {
    pos: [0, 0, 0]
    foliage: {
      terrain_entity: "MainHills",
      visible: true,
      cast_shadows: true,
      global_wind_strength: 1.0,
      global_cull_scale: 1.0,
      layers: [
        {
          name: "Pines",
          mesh: "proc://pine_tree",
          albedo: [0.14, 0.36, 0.16, 1.0],
          min_spacing: 5.0,
          cull_distance: 80.0,
          seed: 777
        }
      ]
    }
  }
}
)stprefab";
        }

        const char* scene_src = R"stscene(
scene "FoliageRoundtrip" {
  version: 2
  camera "MainCam" { pos: [0, 5, 12], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "MainHills" {
    pos: [0, 0, 0]
    terrain: { width: 33, depth: 33, world_size_x: 48.0, world_size_z: 48.0, height_scale: 6.0, procedural_seed: 2300 }
    foliage: {
      visible: true,
      cast_shadows: true,
      global_wind_strength: 1.2,
      global_cull_scale: 0.9,
      layers: [
        {
          name: "MeadowGrass",
          mesh: "proc://grass_tuft",
          albedo: [0.22, 0.50, 0.16, 1.0],
          roughness: 0.78,
          metallic: 0.0,
          alpha_cutoff: 0.5,
          placement_mode: "poisson_disk",
          min_spacing: 2.0,
          density_scale: 0.9,
          min_height: -1.0,
          max_height: 8.0,
          max_slope_deg: 35.0,
          splat_layer: 0,
          min_splat_weight: 0.2,
          min_scale: 0.8,
          max_scale: 1.3,
          align_to_normal: 0.6,
          wind_strength: 0.25,
          wind_frequency: 1.8,
          cull_distance: 70.0,
          seed: 1234,
          max_instances: 2048,
          cast_shadows: false,
          double_sided: true,
          visible: true,
          exclusion_boxes: [
            { min: [-5.0, -2.0, -5.0], max: [5.0, 10.0, 5.0] }
          ]
        }
      ]
    }
  }
  prefab_instance "NorthGrove" {
    prefab: "grove.stprefab"
    pos: [0, 0, 0]
    override { target: "GroveFoliage", field: "foliage.layer.0.min_spacing", value: 4.0 }
    override { target: "GroveFoliage", field: "foliage.layer.0.cull_distance", value: 95.0 }
  }
}
)stscene";

        auto parsed = scene::parse_stscene(scene_src);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (!parsed) return;

        // DSL lossless roundtrip
        const std::string formatted = scene::format_stscene(*parsed);
        auto reparsed = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        if (reparsed) {
            STRATUM_EXPECT_TRUE(*reparsed == *parsed);
        }

        // JSON lossless roundtrip
        const scene::JsonValue j = scene::scene_to_json(*parsed);
        auto from_j = scene::scene_from_json(j);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        if (from_j) {
            STRATUM_EXPECT_TRUE(*from_j == *parsed);
        }

        // Stage + instantiate -> both direct entity foliage AND prefab-overridden cross-entity foliage scatter!
        assets::AssetRegistry reg;
        auto staged = scene::StagedScene::stage_document(*parsed, reg, tmp.path, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        if (!staged) return;

        ecs::World world;
        auto emap = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (!emap) return;

        const ecs::Entity hills = emap->entities.at("MainHills");
        const auto* fc_hills = world.get<ecs::FoliageComponent>(hills);
        STRATUM_EXPECT_TRUE(fc_hills != nullptr);
        auto fd_hills = terrain::foliage_data_from_component(*fc_hills);
        STRATUM_EXPECT_TRUE(fd_hills && fd_hills->total_instance_count() > 50u);

        // Verify prefab instance override applied (single-root prefab expands under instance name "NorthGrove")
        bool found_grove = false;
        world.each<ecs::NameComponent, ecs::FoliageComponent>(
            [&](ecs::Entity, const ecs::NameComponent& nc, const ecs::FoliageComponent& fc) {
                if (nc.view() == "NorthGrove" || nc.view().find("GroveFoliage") != std::string_view::npos) {
                    found_grove = true;
                    auto fd = terrain::foliage_data_from_component(fc);
                    STRATUM_EXPECT_TRUE(fd && fd->layer_count() == 1u);
                    if (fd && fd->layer_count() == 1u) {
                        STRATUM_EXPECT_NEAR(fd->layers()[0].desc.min_spacing_m, 4.0f, 1e-4f);
                        STRATUM_EXPECT_NEAR(fd->layers()[0].desc.cull_distance_m, 95.0f, 1e-4f);
                        STRATUM_EXPECT_TRUE(!fd->layers()[0].instances.empty());
                    }
                }
            });
        STRATUM_EXPECT_TRUE(found_grove);

        // collect_world_asset_refs includes foliage mesh IDs so asset eviction keeps them alive
        std::unordered_set<uint64_t> ref_meshes, ref_tex;
        scene::collect_world_asset_refs(world, ref_meshes, ref_tex);
        STRATUM_EXPECT_TRUE(ref_meshes.contains(fd_hills->layers()[0].desc.mesh_asset_id));

        // Regression #3: ReconcileInPlace when moving MainHills to x=50 MUST re-scatter BOTH own-entity
        // and cross-entity (NorthGrove) foliage onto the moved terrain instead of leaving them at x=0!
        {
            scene::SceneDocument moved_doc = *parsed;
            for (auto& se : moved_doc.entities) {
                if (se.name == "MainHills") {
                    se.pos.x = 50.0f;
                    // Also clear the courtyard exclusion box around origin so full moved terrain scatters
                    if (se.foliage && !se.foliage->layers.empty()) {
                        se.foliage->layers[0].exclusion_boxes.clear();
                    }
                }
            }
            auto staged_moved = scene::StagedScene::stage_document(moved_doc, reg, tmp.path, true);
            STRATUM_EXPECT_TRUE(staged_moved.has_value());
            scene::SceneDocument cur_doc = *parsed;
            STRATUM_EXPECT_TRUE(staged_moved->commit_reconcile(cur_doc, world, *emap).has_value());

            auto compute_avg_x = [](const terrain::FoliageData& fd) -> float {
                double sum = 0.0;
                size_t cnt = 0u;
                for (const auto& l : fd.layers()) {
                    for (const auto& inst : l.instances) {
                        sum += static_cast<double>(inst.position.x);
                        ++cnt;
                    }
                }
                return cnt > 0u ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
            };

            auto fd_hills_moved = terrain::foliage_data_from_component(
                *world.get<ecs::FoliageComponent>(emap->entities.at("MainHills")));
            STRATUM_EXPECT_TRUE(fd_hills_moved && fd_hills_moved->total_instance_count() > 50u);
            STRATUM_EXPECT_TRUE(compute_avg_x(*fd_hills_moved) > 35.0f);

            auto fd_grove_moved = terrain::foliage_data_from_component(
                *world.get<ecs::FoliageComponent>(emap->entities.at("NorthGrove")));
            STRATUM_EXPECT_TRUE(fd_grove_moved && fd_grove_moved->total_instance_count() > 10u);
            STRATUM_EXPECT_TRUE(compute_avg_x(*fd_grove_moved) > 35.0f);
        }

        // MCP AuthoringSession: scene.query, scene.patch, scene.diff, runtime.inspect
        const fs::path scene_file = tmp.path / "roundtrip.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_file, *parsed).has_value());

        mcp::AuthoringSession mcp_sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = tmp.path;
        mcfg.scene_path = scene_file;
        STRATUM_EXPECT_TRUE(mcp_sess.init(mcfg).has_value());

        // scene.query filtering by component == "foliage"
        scene::JsonValue q_args = scene::JsonValue::make_object();
        q_args.set("component", "foliage");
        auto q_res = mcp_sess.call_tool("scene.query", q_args);
        STRATUM_EXPECT_TRUE(q_res.has_value());
        if (q_res) {
            const auto* ents = q_res->find("entities");
            STRATUM_EXPECT_TRUE(ents && ents->is_array() && !ents->array_val.empty());
        }

        // scene.patch updating foliage.global_wind_strength
        scene::JsonValue p_args = scene::JsonValue::make_object();
        scene::JsonValue ops = scene::JsonValue::make_array();
        scene::JsonValue op = scene::JsonValue::make_object();
        op.set("op", "set");
        op.set("entity", "MainHills");
        op.set("field", "foliage.global_wind_strength");
        op.set("value", 2.25);
        ops.push_back(std::move(op));
        p_args.set("ops", std::move(ops));
        auto p_res = mcp_sess.call_tool("scene.patch", p_args);
        STRATUM_EXPECT_TRUE(p_res.has_value());

        // scene.diff reports "foliage" changed!
        scene::JsonValue d_args = scene::JsonValue::make_object();
        auto d_res = mcp_sess.call_tool("scene.diff", d_args);
        STRATUM_EXPECT_TRUE(d_res.has_value());
        if (d_res) {
            const std::string diff_txt = scene::dump_json(*d_res);
            STRATUM_EXPECT_TRUE(diff_txt.find("foliage") != std::string::npos);
        }

        // runtime.inspect reports live foliage_layers & total_instances!
        scene::JsonValue ri_args = scene::JsonValue::make_object();
        auto ri_res = mcp_sess.call_tool("runtime.inspect", ri_args);
        STRATUM_EXPECT_TRUE(ri_res.has_value());
        if (ri_res) {
            const std::string insp_txt = scene::dump_json(*ri_res);
            STRATUM_EXPECT_TRUE(insp_txt.find("\"foliage\"") != std::string::npos);
            STRATUM_EXPECT_TRUE(insp_txt.find("\"total_instances\"") != std::string::npos);
        }

        mcp_sess.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_foliage_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
