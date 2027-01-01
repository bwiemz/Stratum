#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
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

struct CellPairKey {
    int32_t gx = 0;
    int32_t gz = 0;
    bool operator==(const CellPairKey&) const = default;
};

struct CellPairHash {
    size_t operator()(const CellPairKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.gx)) << 32u) |
                     static_cast<uint64_t>(static_cast<uint32_t>(k.gz));
        h ^= (h >> 33u);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33u);
        return static_cast<size_t>(h);
    }
};

// The outline of a town piece on the ground, and how far a point is from it. Own geometry on purpose: the generator
// must not be checked with its own helpers.
struct PieceOutline {
    Float2 center{};
    Float2 along_x{}; // direction of the piece's own x axis on the ground
    Float2 along_z{}; // and of its own z axis
    float half_x = 0.0f;
    float half_z = 0.0f;

    explicit PieceOutline(const SettlementSlot& s) {
        const Quat q = Quat::from_axis_angle(Vec3::unit_y(), s.yaw_rad);
        const Vec3 x = q.rotate(Vec3(1.0f, 0.0f, 0.0f));
        const Vec3 z = q.rotate(Vec3(0.0f, 0.0f, 1.0f));
        center = Float2{s.position.x, s.position.z};
        along_x = Float2{x.x, x.z};
        along_z = Float2{z.x, z.z};
        half_x = s.size.x * 0.5f;
        half_z = s.size.z * 0.5f;
    }
    [[nodiscard]] float distance_to(Float2 p) const {
        const float dx = p.x - center.x;
        const float dz = p.y - center.y;
        const float u = std::max(0.0f, std::abs(dx * along_x.x + dz * along_x.y) - half_x);
        const float v = std::max(0.0f, std::abs(dx * along_z.x + dz * along_z.y) - half_z);
        return std::hypot(u, v);
    }
};

// Calls fn(point, road) every quarter of a metre along every road.
template <typename Fn>
void walk_roads(const PcgEnvironmentResult& env, Fn&& fn) {
    for (const CarvedSplineResult& road : env.carved_splines) {
        if (road.kind != SplineKind::Road) continue;
        for (size_t i = 0u; i + 1u < road.sampled_points.size(); ++i) {
            const Float3 a = road.sampled_points[i];
            const Float3 b = road.sampled_points[i + 1u];
            const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(b.x - a.x, b.z - a.z) / 0.25f)));
            for (int k = 0; k < steps; ++k) {
                const float u = static_cast<float>(k) / static_cast<float>(steps);
                fn(Float2{a.x + (b.x - a.x) * u, a.z + (b.z - a.z) * u}, road);
            }
        }
    }
}

// Checks one town's wall: every piece follows the ring, nothing solid stands on a road, each road has a gate, and the
// wall is closed everywhere else. Returns the number of gates.
uint32_t check_town_wall(const PcgEnvironmentResult& env, const SettlementResult& town) {
    std::vector<PieceOutline> ring; // walls and towers
    std::vector<PieceOutline> gates;
    float ring_radius = 0.0f;
    uint32_t askew = 0u;
    for (const SettlementSlot& s : town.slots) {
        const bool gate = s.kind == SettlementSlotKind::Gate;
        if (!gate && s.kind != SettlementSlotKind::WallSegment && s.kind != SettlementSlotKind::Watchtower) continue;
        const PieceOutline o(s);
        const float rx = o.center.x - town.center_xz.x;
        const float rz = o.center.y - town.center_xz.y;
        const float r = std::hypot(rx, rz);
        // A piece's long side (its z axis) runs along the ring, so it is at a right angle to the line from the centre.
        if (std::abs(rx * o.along_z.x + rz * o.along_z.y) > 0.01f * r) ++askew;
        ring_radius = std::max(ring_radius, r);
        (gate ? gates : ring).push_back(o);
    }
    STRATUM_EXPECT_EQ(askew, 0u);
    STRATUM_EXPECT_TRUE(ring_radius > 0.0f);

    uint32_t blocked_road_points = 0u;
    for (const SettlementSlot& s : town.slots) {
        if (s.kind != SettlementSlotKind::TownHall && s.kind != SettlementSlotKind::House &&
            s.kind != SettlementSlotKind::WallSegment && s.kind != SettlementSlotKind::Watchtower) {
            continue;
        }
        const PieceOutline o(s);
        walk_roads(env, [&](Float2 p, const CarvedSplineResult& road) {
            if (o.distance_to(p) < road.half_width_m) ++blocked_road_points;
        });
    }
    STRATUM_EXPECT_EQ(blocked_road_points, 0u);

    // Where a road passes the ring there must be a gate above it
    uint32_t crossings_without_gate = 0u;
    walk_roads(env, [&](Float2 p, const CarvedSplineResult&) {
        const float r = std::hypot(p.x - town.center_xz.x, p.y - town.center_xz.y);
        if (std::abs(r - ring_radius) > 0.2f) return;
        if (std::none_of(gates.begin(), gates.end(), [&](const PieceOutline& g) { return g.distance_to(p) < 1.0f; })) {
            ++crossings_without_gate;
        }
    });
    STRATUM_EXPECT_EQ(crossings_without_gate, 0u);

    // And everywhere else the wall has no hole a person could walk through
    uint32_t holes = 0u;
    const int steps = std::max(8, static_cast<int>(2.0f * kPi * ring_radius / 0.25f));
    for (int i = 0; i < steps; ++i) {
        const float a = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(steps);
        // The pieces are straight, so between its ends a piece lies a little inside the ring.
        bool covered = false;
        for (float inward = 0.0f; inward <= ring_radius * 0.1f + 0.5f && !covered; inward += 0.25f) {
            const Float2 p{town.center_xz.x + std::cos(a) * (ring_radius - inward),
                           town.center_xz.y + std::sin(a) * (ring_radius - inward)};
            const auto hit = [&](const PieceOutline& o) { return o.distance_to(p) < 0.15f; };
            covered = std::any_of(ring.begin(), ring.end(), hit) || std::any_of(gates.begin(), gates.end(), hit);
        }
        if (!covered) ++holes;
    }
    STRATUM_EXPECT_EQ(holes, 0u);
    return static_cast<uint32_t>(gates.size());
}

STRATUM_TEST(pcg_determinism_and_seed_sensitivity) {
    {
        const PcgEnvironmentSpec spec_a = make_pcg_preset_demo(123456ULL);
        auto res_a1 = generate_pcg_environment(spec_a);
        auto res_a2 = generate_pcg_environment(spec_a);
        STRATUM_EXPECT_TRUE(res_a1.has_value());
        STRATUM_EXPECT_TRUE(res_a2.has_value());
        if (res_a1 && res_a2) {
            STRATUM_EXPECT_EQ(res_a1->hashes, res_a2->hashes);
            STRATUM_EXPECT_TRUE(res_a1->hashes.combined_fnv1a != 0ULL);
            STRATUM_EXPECT_EQ(res_a1->hashes.combined_sha256.size(), 64u);
            STRATUM_EXPECT_EQ(res_a1->terrain->heights().size(), res_a2->terrain->heights().size());
            STRATUM_EXPECT_EQ(res_a1->scatter_instances.size(), res_a2->scatter_instances.size());
            STRATUM_EXPECT_EQ(res_a1->total_settlement_slots, res_a2->total_settlement_slots);
            for (size_t i = 0u; i < res_a1->terrain->heights().size(); ++i) {
                STRATUM_EXPECT_EQ(res_a1->terrain->heights()[i], res_a2->terrain->heights()[i]);
            }
        }

        const PcgEnvironmentSpec spec_b = make_pcg_preset_demo(987654ULL);
        auto res_b = generate_pcg_environment(spec_b);
        STRATUM_EXPECT_TRUE(res_b.has_value());
        if (res_a1 && res_b) {
            STRATUM_EXPECT_TRUE(res_a1->hashes.combined_fnv1a != res_b->hashes.combined_fnv1a);
            STRATUM_EXPECT_TRUE(res_a1->hashes.combined_sha256 != res_b->hashes.combined_sha256);
            STRATUM_EXPECT_TRUE(res_a1->hashes.heightmap_fnv1a != res_b->hashes.heightmap_fnv1a);
            STRATUM_EXPECT_TRUE(res_a1->hashes.scatter_fnv1a != res_b->hashes.scatter_fnv1a);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_4x4km_multibiome_and_erosion) {
    {
        const PcgEnvironmentSpec spec = make_pcg_preset_4x4km(42015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;
        const PcgEnvironmentResult& env = *env_res;

        // 4x4 km dimensions & grid size
        STRATUM_EXPECT_NEAR(env.terrain->world_size_x(), 4000.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(env.terrain->world_size_z(), 4000.0f, 1e-3f);
        STRATUM_EXPECT_EQ(env.terrain->width(), 513u);
        STRATUM_EXPECT_EQ(env.terrain->depth(), 513u);

        // Multi-biome coverage: all 5 biomes present & sum == 100%
        STRATUM_EXPECT_TRUE(env.biome_count_present >= 4u);
        STRATUM_EXPECT_EQ(env.biome_count_present, 5u);
        double pct_sum = 0.0;
        for (size_t b = 0u; b < kBiomeCount; ++b) {
            STRATUM_EXPECT_TRUE(env.biome_percentages[b] > 0.5);
            pct_sum += env.biome_percentages[b];
        }
        STRATUM_EXPECT_NEAR(pct_sum, 100.0, 1e-3);

        // Hydraulic + Thermal erosion measurable sediment delta
        STRATUM_EXPECT_TRUE(env.erosion_stats.enabled);
        STRATUM_EXPECT_EQ(env.erosion_stats.hydraulic_droplets_executed, spec.erosion.hydraulic_droplets);
        STRATUM_EXPECT_EQ(env.erosion_stats.thermal_iterations_executed, spec.erosion.thermal_iterations);
        STRATUM_EXPECT_TRUE(env.erosion_stats.total_eroded_volume_m3 > 1000.0);
        STRATUM_EXPECT_TRUE(env.erosion_stats.total_deposited_volume_m3 > 1000.0);
        STRATUM_EXPECT_TRUE(env.erosion_stats.mean_abs_height_delta_m > 0.005);
        STRATUM_EXPECT_TRUE(env.erosion_stats.max_abs_height_delta_m > 0.25);

        // Compare against erosion-disabled run -> measurable difference in heightmap hash
        PcgEnvironmentSpec no_erosion = spec;
        no_erosion.erosion.enabled = false;
        no_erosion.scatter_rules.clear(); // fast comparison
        auto no_er_res = generate_pcg_environment(no_erosion);
        STRATUM_EXPECT_TRUE(no_er_res.has_value());
        if (no_er_res) {
            STRATUM_EXPECT_EQ(no_er_res->erosion_stats.hydraulic_droplets_executed, 0u);
            STRATUM_EXPECT_NEAR(no_er_res->erosion_stats.mean_abs_height_delta_m, 0.0, 1e-9);
            STRATUM_EXPECT_TRUE(no_er_res->hashes.heightmap_fnv1a != env.hashes.heightmap_fnv1a);
        }

        // Zero NaN/Inf across all heightmap & splatmap vertices + splat sum == 1.0 (255)
        const auto& heights = env.terrain->heights();
        const auto& splat = env.terrain->splat();
        STRATUM_EXPECT_EQ(heights.size(), 513u * 513u);
        STRATUM_EXPECT_EQ(splat.size(), 513u * 513u * 4u);
        uint32_t non_finite_h = 0u;
        uint32_t bad_splat = 0u;
        for (size_t i = 0u; i < heights.size(); ++i) {
            if (!std::isfinite(heights[i])) ++non_finite_h;
            const uint32_t ssum = static_cast<uint32_t>(splat[i * 4u + 0u]) +
                                  static_cast<uint32_t>(splat[i * 4u + 1u]) +
                                  static_cast<uint32_t>(splat[i * 4u + 2u]) +
                                  static_cast<uint32_t>(splat[i * 4u + 3u]);
            if (ssum != 255u) ++bad_splat;
        }
        STRATUM_EXPECT_EQ(non_finite_h, 0u);
        STRATUM_EXPECT_EQ(bad_splat, 0u);

        // Verify interpolated splat sum == 1.0 at sample points
        for (int s = -4; s <= 4; ++s) {
            const Float4 sp = env.terrain->sample_splat(static_cast<float>(s) * 350.0f, static_cast<float>(-s) * 290.0f);
            STRATUM_EXPECT_TRUE(std::isfinite(sp.x) && std::isfinite(sp.y) && std::isfinite(sp.z) && std::isfinite(sp.w));
            STRATUM_EXPECT_NEAR(sp.x + sp.y + sp.z + sp.w, 1.0f, 1e-4f);
        }

        // Road & river carving lengths
        STRATUM_EXPECT_EQ(env.road_count, 2u);
        STRATUM_EXPECT_EQ(env.river_count, 1u);
        STRATUM_EXPECT_TRUE(env.carved_road_length_m > 3000.0);
        STRATUM_EXPECT_TRUE(env.carved_river_length_m > 3000.0);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_settlement_flatness_and_zero_exclusion_overlap) {
    {
        const PcgEnvironmentSpec spec = make_pcg_preset_4x4km(42015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;
        const PcgEnvironmentResult& env = *env_res;

        // 2 distinct populated settlements on 4x4 km world
        STRATUM_EXPECT_EQ(env.settlements.size(), 2u);
        STRATUM_EXPECT_TRUE(env.total_settlement_slots >= 70u);
        STRATUM_EXPECT_TRUE(env.max_settlement_interior_slope_deg < 2.0f);

        for (const SettlementResult& sr : env.settlements) {
            STRATUM_EXPECT_TRUE(sr.max_interior_slope_deg < 2.0f);
            STRATUM_EXPECT_TRUE(sr.slots.size() >= 30u);

            // Independent dense verification grid across town interior
            uint32_t steep_probes = 0u;
            for (int pz = -16; pz <= 16; ++pz) {
                for (int px = -16; px <= 16; ++px) {
                    const float ox = (sr.radius_m * static_cast<float>(px)) / 16.0f;
                    const float oz = (sr.radius_m * static_cast<float>(pz)) / 16.0f;
                    if (std::hypot(ox, oz) > sr.radius_m) continue;
                    const float wx = sr.center_xz.x + ox;
                    const float wz = sr.center_xz.y + oz;
                    const Vec3 tn = env.terrain->sample_triangle_normal_local(wx, wz);
                    const Vec3 vn = env.terrain->sample_normal_local(wx, wz);
                    const float sd_t = degrees(std::acos(std::clamp(tn.y, -1.0f, 1.0f)));
                    const float sd_v = degrees(std::acos(std::clamp(vn.y, -1.0f, 1.0f)));
                    if (sd_t >= 2.0f || sd_v >= 2.0f) {
                        ++steep_probes;
                    }
                }
            }
            STRATUM_EXPECT_EQ(steep_probes, 0u);
        }

        // Strict exclusion mask: ZERO scatter instances overlapping roads, rivers, or settlements!
        STRATUM_EXPECT_TRUE(env.scatter_instances.size() > 500u);
        STRATUM_EXPECT_EQ(env.excluded_scatter_violations, 0u);

        uint32_t height_mismatch = 0u;
        uint32_t excl_overlap = 0u;
        for (const PcgScatterInstance& inst : env.scatter_instances) {
            STRATUM_EXPECT_TRUE(std::isfinite(inst.position.x) && std::isfinite(inst.position.y) && std::isfinite(inst.position.z));
            STRATUM_EXPECT_TRUE(std::isfinite(inst.scale) && inst.scale > 0.0f);
            const float expected_y = env.terrain->sample_height(inst.position.x, inst.position.z);
            if (std::abs(inst.position.y - expected_y) > 1e-2f) {
                ++height_mismatch;
            }
            const bool allow_edge = (inst.category == ScatterCategory::RoadsideLantern);
            if (env.is_point_strictly_excluded(inst.position.x, inst.position.z, allow_edge)) {
                ++excl_overlap;
            }
        }
        STRATUM_EXPECT_EQ(height_mismatch, 0u);
        STRATUM_EXPECT_EQ(excl_overlap, 0u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_town_walls_follow_the_ring_and_open_for_roads) {
    {
        for (const uint64_t seed : {42015ULL, 7ULL}) {
            auto env = generate_pcg_environment(make_pcg_preset_4x4km(seed));
            STRATUM_EXPECT_TRUE(env.has_value());
            if (!env) return;
            STRATUM_EXPECT_EQ(env->settlements.size(), 2u);
            // Two roads meet in Riverwatch: one goes through, one starts there. One road goes through MesaOutpost.
            STRATUM_EXPECT_EQ(check_town_wall(*env, env->settlements[0]), 3u);
            STRATUM_EXPECT_EQ(check_town_wall(*env, env->settlements[1]), 2u);
        }

        // A town without roads has a closed wall and no gate, at any size and number of pieces
        PcgEnvironmentSpec lonely = make_pcg_preset_demo(555ULL);
        lonely.splines.clear();
        lonely.scatter_rules.clear();
        lonely.settlements.resize(1u);
        lonely.settlements[0].center_xz = Float2{0.0f, 0.0f};
        for (const uint32_t pieces : {3u, 8u, 64u}) {
            lonely.settlements[0].wall_segment_count = pieces;
            auto env = generate_pcg_environment(lonely);
            STRATUM_EXPECT_TRUE(env.has_value());
            if (!env) return;
            STRATUM_EXPECT_EQ(check_town_wall(*env, env->settlements[0]), 0u);
        }

        // No wall was asked for
        lonely.settlements[0].wall_segment_count = 0u;
        auto open = generate_pcg_environment(lonely);
        STRATUM_EXPECT_TRUE(open.has_value());
        if (!open) return;
        for (const SettlementSlot& s : open->settlements[0].slots) {
            STRATUM_EXPECT_TRUE(s.kind != SettlementSlotKind::WallSegment && s.kind != SettlementSlotKind::Gate &&
                                s.kind != SettlementSlotKind::Watchtower);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// Writes a prefab with a mesh, a texture and a nested prefab into `dir`, each naming the next by relative path.
void write_test_kit(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir / "kit" / "assets", ec);
    STRATUM_EXPECT_TRUE(assets::save_stmesh(dir / "kit" / "assets" / "house.stmesh", assets::make_cube_mesh()).has_value());
    STRATUM_EXPECT_TRUE(assets::save_stmesh(dir / "kit" / "assets" / "tree.stmesh", assets::make_cube_mesh()).has_value());
    assets::TextureData tex{};
    tex.width = 4u;
    tex.height = 4u;
    tex.rgba8.assign(4u * 4u * 4u, uint8_t{200u});
    STRATUM_EXPECT_TRUE(assets::save_sttex(dir / "kit" / "assets" / "house.sttex", tex).has_value());
    std::ofstream(dir / "kit" / "assets" / "house.sttex.stmeta") << "{}";
    std::ofstream(dir / "kit" / "sign.stprefab") << "prefab \"Sign\" {\n  version: 2\n  entity \"Board\" {\n"
        "    pos: [0, 1, 0], rot: [0, 0, 0], scale: [1, 1, 1]\n    mesh: \"assets/house.stmesh\"\n  }\n}\n";
    std::ofstream(dir / "kit" / "house.stprefab") << "prefab \"House\" {\n  version: 2\n  entity \"Body\" {\n"
        "    pos: [0, 3, 0], rot: [0, 0, 0], scale: [8, 6, 5]\n    mesh: \"assets/house.stmesh\"\n"
        "    material: { albedo: [1, 1, 1], roughness: 0.8, metallic: 0, emissive: 0, albedo_tex: \"assets/house.sttex\" }\n  }\n"
        "  prefab_instance \"HouseSign\" { prefab: \"sign.stprefab\", parent: \"Body\" }\n}\n";
    std::ofstream(dir / "kit" / "wall.stprefab") << "prefab \"Wall\" {\n  version: 2\n  entity \"Body\" {\n"
        "    pos: [0, 2, 0], rot: [0, 0, 0], scale: [1.5, 4, 8]\n    mesh: \"assets/house.stmesh\"\n  }\n}\n";
}

STRATUM_TEST(pcg_town_kit_replaces_boxes_with_models) {
    TempDirGuard tmp("pcg_kit");
    {
        write_test_kit(tmp.path);
        PcgEnvironmentSpec spec = make_pcg_preset_demo(555ULL);
        const SettlementSpec plain = spec.settlements[0];
        spec.settlements[0].kit = {
            {SettlementSlotKind::House, "kit/house.stprefab", Float3{8.0f, 6.0f, 5.0f}},
            {SettlementSlotKind::WallSegment, "kit/wall.stprefab", Float3{1.5f, 4.0f, 8.0f}},
        };
        STRATUM_EXPECT_TRUE(!spec.scatter_rules.empty());
        spec.scatter_rules[0].mesh_uri = "kit/assets/tree.stmesh";
        spec.scatter_rules[0].albedo_tex_uri = "kit/assets/house.sttex";

        // The world file keeps the kit, and a town without one is written as before
        auto parsed = parse_stpcg_json(serialize_stpcg_json(spec));
        STRATUM_EXPECT_TRUE(parsed.has_value() && *parsed == spec);
        PcgEnvironmentSpec no_kit = spec;
        no_kit.settlements[0].kit.clear();
        STRATUM_EXPECT_TRUE(serialize_stpcg_json(no_kit).find("\"kit\"") == std::string::npos);

        // Kinds with a model use it, the others keep their boxes
        auto env = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env.has_value());
        if (!env) return;
        const SettlementResult& town = env->settlements[0];
        uint32_t houses = 0u;
        uint32_t walls = 0u;
        for (const SettlementSlot& s : town.slots) {
            const bool has_model = s.kind == SettlementSlotKind::House || s.kind == SettlementSlotKind::WallSegment;
            STRATUM_EXPECT_EQ(!s.prefab_uri.empty(), has_model);
            if (!has_model) continue;
            const Float3 grow{s.size.x / s.prefab_size.x, s.size.y / s.prefab_size.y, s.size.z / s.prefab_size.z};
            STRATUM_EXPECT_NEAR(s.position.y - s.size.y * 0.5f, town.plateau_elevation_m, 1e-3f);
            STRATUM_EXPECT_NEAR(grow.x, grow.y, 1e-4f);
            if (s.kind == SettlementSlotKind::House) { // a house is not squeezed
                ++houses;
                STRATUM_EXPECT_NEAR(grow.x, grow.z, 1e-4f);
                STRATUM_EXPECT_TRUE(grow.x > 0.9f && grow.x < 1.1f);
            } else { // a wall keeps its thickness and height, and its length within reason
                ++walls;
                STRATUM_EXPECT_NEAR(grow.x, 1.0f, 1e-4f);
                STRATUM_EXPECT_TRUE(grow.z > 0.6f && grow.z < 1.5f);
            }
        }
        STRATUM_EXPECT_TRUE(houses > 3u); // its plaza has no room for the first stall, which must not stop the others
        STRATUM_EXPECT_TRUE(walls > plain.wall_segment_count); // 8 m pieces instead of the coarse boxes
        STRATUM_EXPECT_EQ(check_town_wall(*env, town), 2u);

        // Every model of a kind gets its turn, although every fourth building is a stall, and a lantern faces the plaza
        PcgEnvironmentSpec varied = spec;
        varied.settlements[0].radius_m = 60.0f;
        varied.settlements[0].plaza_radius_m = 16.0f;
        varied.settlements[0].building_count = 16u;
        varied.settlements[0].kit = {
            {SettlementSlotKind::House, "kit/house.stprefab", Float3{8.0f, 6.0f, 5.0f}},
            {SettlementSlotKind::House, "kit/wall.stprefab", Float3{8.0f, 6.0f, 5.0f}},
            {SettlementSlotKind::MarketStall, "kit/house.stprefab", Float3{3.5f, 2.8f, 3.0f}},
            {SettlementSlotKind::MarketStall, "kit/wall.stprefab", Float3{3.5f, 2.8f, 3.0f}},
            {SettlementSlotKind::Lantern, "kit/sign.stprefab", Float3{0.5f, 3.6f, 0.5f}},
        };
        auto env_varied = generate_pcg_environment(varied);
        STRATUM_EXPECT_TRUE(env_varied.has_value());
        if (!env_varied) return;
        std::map<std::pair<SettlementSlotKind, std::string>, uint32_t> used;
        const SettlementSpec& vs = varied.settlements[0];
        for (const SettlementSlot& s : env_varied->settlements[0].slots) {
            ++used[{s.kind, s.prefab_uri}];
            if (s.kind != SettlementSlotKind::Lantern) continue;
            const Vec3 to_plaza = normalize(Vec3(vs.center_xz.x - s.position.x, 0.0f, vs.center_xz.y - s.position.z));
            STRATUM_EXPECT_NEAR(std::sin(s.yaw_rad), to_plaza.x, 1e-3f); // where the model's +Z ends up
            STRATUM_EXPECT_NEAR(std::cos(s.yaw_rad), to_plaza.z, 1e-3f);
        }
        for (const SettlementSlotKind kind : {SettlementSlotKind::House, SettlementSlotKind::MarketStall}) {
            const uint32_t first = used[{kind, "kit/house.stprefab"}];
            const uint32_t second = used[{kind, "kit/wall.stprefab"}];
            STRATUM_EXPECT_TRUE(second > 0u && first >= second && first - second <= 1u);
        }

        // A different kit is a different world
        PcgEnvironmentSpec other = spec;
        other.settlements[0].kit[0].prefab = "kit/sign.stprefab";
        auto env_other = generate_pcg_environment(other);
        STRATUM_EXPECT_TRUE(env_other.has_value());
        if (!env_other) return;
        STRATUM_EXPECT_TRUE(env->hashes.combined_sha256 != env_other->hashes.combined_sha256);

        // The baked world has every file it needs, so it still works after its source is gone
        const fs::path world_dir = tmp.path / "baked";
        PcgBakeOptions options{};
        options.asset_dir = tmp.path;
        auto bake = bake_pcg_streaming_cells(*env, world_dir, options);
        STRATUM_EXPECT_TRUE(bake.has_value());
        if (!bake) {
            std::fprintf(stderr, "bake: %s\n", bake.error().message.c_str());
            return;
        }
        STRATUM_EXPECT_EQ(bake->copied_asset_files, 6u); // three prefabs, two meshes, one texture
        STRATUM_EXPECT_TRUE(fs::is_regular_file(world_dir / "kit" / "assets" / "house.sttex.stmeta"));
        const fs::path moved = tmp.path / "moved";
        std::error_code ec;
        fs::rename(world_dir, moved, ec);
        STRATUM_EXPECT_TRUE(!ec);
        fs::remove_all(tmp.path / "kit", ec);

        uint32_t instances = 0u;
        uint32_t bodies = 0u;
        uint32_t signs = 0u;
        uint32_t trees = 0u;
        for (const scene::WorldCellDesc& cell : bake->partition_manifest.cells) {
            auto doc = scene::load_stscene(moved / cell.scene_path);
            STRATUM_EXPECT_TRUE(doc.has_value());
            if (!doc) return;
            STRATUM_EXPECT_EQ(cell.entity_count, static_cast<uint32_t>(doc->entities.size() + doc->prefab_instances.size()));
            instances += static_cast<uint32_t>(doc->prefab_instances.size());
            auto expanded = scene::resolve_scene_prefabs(*doc, moved / "cells");
            STRATUM_EXPECT_TRUE(expanded.has_value());
            if (!expanded) {
                std::fprintf(stderr, "resolve: %s\n", expanded.error().message.c_str());
                return;
            }
            for (const scene::SceneEntity& e : expanded->expanded_doc.entities) {
                if (e.mesh.find("house.stmesh") == std::string::npos) continue;
                STRATUM_EXPECT_TRUE(fs::is_regular_file(moved / "cells" / e.mesh));
                if (e.name.find("HouseSign") != std::string::npos) { // the nested prefab
                    ++signs;
                    continue;
                }
                ++bodies;
                if (e.material && !e.material->albedo_tex.empty()) {
                    STRATUM_EXPECT_TRUE(fs::is_regular_file(moved / "cells" / e.material->albedo_tex));
                }
            }
            for (const scene::SceneEntity& e : doc->entities) {
                if (!e.foliage) continue;
                auto tile = terrain::FoliageData::load_stfoliage(moved / "cells" / e.foliage->foliage_uri);
                STRATUM_EXPECT_TRUE(tile.has_value());
                if (!tile || tile->layers().empty()) return;
                const terrain::FoliageLayerDesc& desc = tile->layers()[0].desc;
                STRATUM_EXPECT_TRUE(fs::is_regular_file(moved / "cells" / desc.mesh_uri));
                STRATUM_EXPECT_TRUE(fs::is_regular_file(moved / "cells" / desc.albedo_tex_uri));
                trees += static_cast<uint32_t>(tile->layers()[0].instances.size());
            }
        }
        STRATUM_EXPECT_EQ(instances, houses + walls);
        STRATUM_EXPECT_EQ(bodies, houses + walls);
        STRATUM_EXPECT_EQ(signs, houses);
        STRATUM_EXPECT_TRUE(trees > 0u);

        // Packing and cooking find the kit through the world file
        STRATUM_EXPECT_TRUE(save_stpcg(moved / "world.stpcg", spec).has_value());
        auto refs = assets::extract_asset_file_references(moved / "world.stpcg");
        STRATUM_EXPECT_TRUE(refs.has_value());
        if (!refs) return;
        std::vector<std::string> named;
        for (const assets::AssetDependencyEdge& r : *refs) named.push_back(r.raw_uri);
        std::sort(named.begin(), named.end());
        STRATUM_EXPECT_TRUE(named == (std::vector<std::string>{"kit/assets/house.sttex", "kit/assets/tree.stmesh",
                                                                "kit/house.stprefab", "kit/wall.stprefab"}));

        // A missing model stops the bake and is named
        auto missing = bake_pcg_streaming_cells(*env, tmp.path / "missing", options);
        STRATUM_EXPECT_TRUE(!missing.has_value() && missing.error().message.find("kit/house.stprefab") != std::string::npos);

        // Mistakes in a kit are refused
        const auto refused = [&](auto&& change) {
            PcgEnvironmentSpec bad = spec;
            change(bad.settlements[0].kit[0]);
            return !validate_pcg_spec(bad).has_value();
        };
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.prefab = "../house.stprefab"; }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.prefab = "/kit/house.stprefab"; }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.prefab = "kit/house.glb"; }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.prefab.clear(); }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.size.y = 0.0f; }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.size.x = std::nanf(""); }));
        STRATUM_EXPECT_TRUE(refused([](SettlementKitPiece& p) { p.kind = SettlementSlotKind::NpcSpawn; }));
        PcgEnvironmentSpec outside = spec;
        outside.scatter_rules[0].mesh_uri = "../tree.stmesh";
        STRATUM_EXPECT_FALSE(validate_pcg_spec(outside).has_value());
        const auto parses = [](std::string_view kit) {
            return parse_stpcg_json(std::format("{{\"schema_version\": 1, \"settlements\": [{{\"name\": \"T\", \"kit\": {}}}]}}",
                                                kit)).has_value();
        };
        STRATUM_EXPECT_TRUE(parses(R"([{"kind": "house", "prefab": "a.stprefab", "size": [1, 2, 3]}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "castle", "prefab": "a.stprefab", "size": [1, 2, 3]}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "house", "prefab": "a.stprefab", "size": [1, 2]}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "house", "prefab": "a.stprefab"}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "house", "prefab": "a.stprefab", "size": [1, 2, 3], "colour": "red"}])"));
        STRATUM_EXPECT_FALSE(parses(R"({"kind": "house"})"));
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_distant_cells_keep_the_shape_of_the_land) {
    TempDirGuard tmp("pcg_distant");
    {
        PcgEnvironmentSpec spec = make_pcg_preset_demo(77ULL);
        spec.scatter_rules.clear();
        auto env = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env.has_value());
        if (!env) return;
        auto bake = bake_pcg_streaming_cells(*env, tmp.path / "baked");
        STRATUM_EXPECT_TRUE(bake.has_value());
        if (!bake) return;
        const float cell_size = spec.world_size_m / static_cast<float>(spec.partition.cells_x);
        for (const scene::WorldCellDesc& cell : bake->partition_manifest.cells) {
            STRATUM_EXPECT_TRUE(cell.hlod.enabled && !cell.hlod.mesh_uri.starts_with("proc://"));
            auto mesh = assets::load_stmesh(tmp.path / "baked" / cell.hlod.mesh_uri);
            STRATUM_EXPECT_TRUE(mesh.has_value());
            if (!mesh) return;
            STRATUM_EXPECT_NEAR(mesh->aabb_max.x - mesh->aabb_min.x, cell_size, 0.01f); // no gap to the next cell
            STRATUM_EXPECT_NEAR(mesh->aabb_max.z - mesh->aabb_min.z, cell_size, 0.01f);
            const auto place = [&](uint32_t vertex) {
                const auto& p = mesh->vertices[vertex].pos;
                return Vec3(cell.hlod.center) + Vec3(p[0], p[1], p[2]) * Vec3(cell.hlod.scale);
            };
            float land_area = 0.0f;
            uint32_t not_on_land = 0u;
            uint32_t facing_down = 0u;
            for (size_t i = 0u; i + 2u < mesh->indices.size(); i += 3u) {
                const Vec3 a = place(mesh->indices[i]);
                const Vec3 b = place(mesh->indices[i + 1u]);
                const Vec3 c = place(mesh->indices[i + 2u]);
                const Vec3 normal = cross(b - a, c - a);
                const Vec3 middle = (a + b + c) * (1.0f / 3.0f) - Vec3(cell.hlod.center);
                if (std::abs(normal.y) < 1e-3f * length(normal)) { // the edge that hangs down shows its outer side
                    facing_down += normal.x * middle.x + normal.z * middle.z < 0.0f ? 1u : 0u;
                    continue;
                }
                facing_down += normal.y < 0.0f ? 1u : 0u;
                land_area += normal.y * 0.5f;
                for (const Vec3& p : {a, b, c}) {
                    not_on_land += std::abs(p.y - env->terrain->sample_height(p.x, p.z)) > 0.05f ? 1u : 0u;
                }
            }
            STRATUM_EXPECT_NEAR(land_area, cell_size * cell_size, cell_size);
            STRATUM_EXPECT_EQ(not_on_land, 0u);
            STRATUM_EXPECT_EQ(facing_down, 0u);
        }
    }
    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_ground_pictures_reach_every_cell) {
    TempDirGuard tmp("pcg_ground");
    {
        write_test_kit(tmp.path);
        PcgEnvironmentSpec plain = make_pcg_preset_demo(555ULL);
        plain.scatter_rules.clear();
        STRATUM_EXPECT_TRUE(serialize_stpcg_json(plain).find("\"ground\"") == std::string::npos);
        PcgEnvironmentSpec spec = plain;
        spec.ground = {
            {GroundKind::Grass, "kit/assets/house.sttex", 4.0f, Float3{0.9f, 1.0f, 0.8f}, 0.95f},
            {GroundKind::Rock, "kit/assets/house.sttex", 7.0f, Float3{1.0f, 1.0f, 1.0f}, 0.8f},
        };
        auto parsed = parse_stpcg_json(serialize_stpcg_json(spec));
        STRATUM_EXPECT_TRUE(parsed.has_value() && *parsed == spec);

        auto env_plain = generate_pcg_environment(plain);
        auto env = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_plain.has_value() && env.has_value());
        if (!env_plain || !env) return;
        STRATUM_EXPECT_TRUE(env->hashes.combined_sha256 == env_plain->hashes.combined_sha256); // the land is the same
        PcgBakeOptions options{};
        options.asset_dir = tmp.path;
        auto bake_plain = bake_pcg_streaming_cells(*env_plain, tmp.path / "plain", options);
        auto bake = bake_pcg_streaming_cells(*env, tmp.path / "baked", options);
        STRATUM_EXPECT_TRUE(bake_plain.has_value() && bake.has_value());
        if (!bake_plain || !bake) return;
        STRATUM_EXPECT_EQ(bake->copied_asset_files, 1u);

        const auto& cells = bake->partition_manifest.cells;
        const auto& plain_cells = bake_plain->partition_manifest.cells;
        STRATUM_EXPECT_EQ(cells.size(), plain_cells.size());
        if (cells.size() != plain_cells.size()) return;
        const float cell_size = spec.world_size_m / static_cast<float>(spec.partition.cells_x);
        for (size_t i = 0u; i < cells.size(); ++i) {
            // Far away the land keeps its average colour and does not take the tint of the picture
            STRATUM_EXPECT_TRUE(cells[i].hlod.albedo == plain_cells[i].hlod.albedo);
            auto doc = scene::load_stscene(tmp.path / "baked" / cells[i].scene_path);
            auto plain_doc = scene::load_stscene(tmp.path / "plain" / plain_cells[i].scene_path);
            STRATUM_EXPECT_TRUE(doc.has_value() && plain_doc.has_value());
            if (!doc || !plain_doc || doc->entities.empty() || plain_doc->entities.empty()) return;
            STRATUM_EXPECT_TRUE(doc->entities[0].terrain.has_value() && plain_doc->entities[0].terrain.has_value());
            if (!doc->entities[0].terrain || !plain_doc->entities[0].terrain) return;
            const scene::SceneTerrain& land = *doc->entities[0].terrain;
            const scene::SceneTerrain& before = *plain_doc->entities[0].terrain;
            for (const size_t li : {0u, 2u}) {
                STRATUM_EXPECT_TRUE(fs::is_regular_file(tmp.path / "baked" / "cells" / land.layer_albedo_uri[li]));
                STRATUM_EXPECT_TRUE(before.layer_albedo_uri[li].empty());
                STRATUM_EXPECT_NEAR(land.layer_tiling[li], std::round(land.layer_tiling[li]), 1e-4f); // no seam between cells
            }
            STRATUM_EXPECT_NEAR(land.layer_tiling[0], cell_size / 4.0f, 0.5f);
            STRATUM_EXPECT_NEAR(land.layer_tiling[2], cell_size / 7.0f, 0.5f);
            STRATUM_EXPECT_NEAR(land.layer_albedo[0].z, 0.8f, 1e-5f);
            STRATUM_EXPECT_NEAR(land.layer_roughness[0], 0.95f, 1e-5f);
            for (const size_t li : {1u, 3u}) { // kinds without a picture stay as they were
                STRATUM_EXPECT_TRUE(land.layer_albedo_uri[li].empty());
                STRATUM_EXPECT_TRUE(land.layer_albedo[li] == before.layer_albedo[li]);
                STRATUM_EXPECT_TRUE(land.layer_tiling[li] == before.layer_tiling[li]);
            }
        }

        STRATUM_EXPECT_TRUE(save_stpcg(tmp.path / "world.stpcg", spec).has_value());
        auto refs = assets::extract_asset_file_references(tmp.path / "world.stpcg");
        STRATUM_EXPECT_TRUE(refs.has_value() && !refs->empty() && refs->front().raw_uri == "kit/assets/house.sttex");

        const auto refused = [&](auto&& change) {
            PcgEnvironmentSpec bad = spec;
            change(bad.ground[0]);
            return !validate_pcg_spec(bad).has_value();
        };
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.albedo_tex_uri = "../grass.sttex"; }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.albedo_tex_uri.clear(); }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.albedo_tex_uri = "proc://cube"; }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.tile_m = 0.0f; }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.tile_m = std::nanf(""); }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.tint.y = 1.5f; }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.roughness = -0.1f; }));
        STRATUM_EXPECT_TRUE(refused([](GroundTextureSpec& g) { g.kind = GroundKind::Rock; })); // rock twice
        const auto parses = [](std::string_view ground) {
            return parse_stpcg_json(std::format("{{\"schema_version\": 1, \"ground\": {}}}", ground)).has_value();
        };
        STRATUM_EXPECT_TRUE(parses(R"([{"kind": "snow", "albedo_tex_uri": "a.sttex"}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "lava", "albedo_tex_uri": "a.sttex"}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"albedo_tex_uri": "a.sttex"}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "snow"}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "snow", "albedo_tex_uri": "a.sttex", "tint": [1, 1]}])"));
        STRATUM_EXPECT_FALSE(parses(R"([{"kind": "snow", "albedo_tex_uri": "a.sttex", "size": 3}])"));
        STRATUM_EXPECT_FALSE(parses(R"({"kind": "snow"})"));
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_poisson_disc_spacing_and_filters) {
    {
        const PcgEnvironmentSpec spec = make_pcg_preset_demo(7777ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;
        const PcgEnvironmentResult& env = *env_res;

        STRATUM_EXPECT_TRUE(env.scatter_instances.size() > 150u);

        // Group instances by rule_index and verify pairwise minimum spacing + biome/height/slope filters
        std::vector<std::vector<const PcgScatterInstance*>> by_rule(spec.scatter_rules.size());
        for (const PcgScatterInstance& inst : env.scatter_instances) {
            STRATUM_EXPECT_TRUE(inst.rule_index < spec.scatter_rules.size());
            if (inst.rule_index < spec.scatter_rules.size()) {
                by_rule[inst.rule_index].push_back(&inst);
            }
        }

        for (size_t ri = 0u; ri < spec.scatter_rules.size(); ++ri) {
            const ScatterRuleSpec& rule = spec.scatter_rules[ri];
            const auto& list = by_rule[ri];
            const float min_r = rule.min_spacing_m;
            const float cell = min_r * 0.70710678f;

            std::unordered_map<CellPairKey, std::vector<size_t>, CellPairHash> hash_grid;
            uint32_t spacing_violations = 0u;
            uint32_t filter_violations = 0u;

            for (size_t i = 0u; i < list.size(); ++i) {
                const PcgScatterInstance& inst = *list[i];
                // Filter checks
                if (inst.position.y < rule.min_height_m - 1e-3f || inst.position.y > rule.max_height_m + 1e-3f) {
                    ++filter_violations;
                }
                const Vec3 nrm = env.terrain->sample_normal(inst.position.x, inst.position.z);
                const float sdeg = degrees(std::acos(std::clamp(nrm.y, -1.0f, 1.0f)));
                if (sdeg < rule.min_slope_deg - 0.1f || sdeg > rule.max_slope_deg + 0.1f) {
                    ++filter_violations;
                }
                if (!rule.allowed_biomes.empty()) {
                    const BiomeType b = env.biome_at_world(inst.position.x, inst.position.z);
                    bool found_b = false;
                    for (BiomeType ab : rule.allowed_biomes) {
                        if (ab == b) { found_b = true; break; }
                    }
                    if (!found_b) ++filter_violations;
                }

                // Pairwise spacing check via spatial hash
                const CellPairKey ck{
                    static_cast<int32_t>(std::floor(inst.position.x / cell)),
                    static_cast<int32_t>(std::floor(inst.position.z / cell))
                };
                for (int32_t dz = -2; dz <= 2; ++dz) {
                    for (int32_t dx = -2; dx <= 2; ++dx) {
                        auto it = hash_grid.find(CellPairKey{ck.gx + dx, ck.gz + dz});
                        if (it == hash_grid.end()) continue;
                        for (size_t j : it->second) {
                            const float d = std::hypot(list[j]->position.x - inst.position.x,
                                                       list[j]->position.z - inst.position.z);
                            if (d < min_r - 1e-3f) {
                                ++spacing_violations;
                            }
                        }
                    }
                }
                hash_grid[ck].push_back(i);
            }
            STRATUM_EXPECT_EQ(spacing_violations, 0u);
            STRATUM_EXPECT_EQ(filter_violations, 0u);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_streaming_cell_bake_and_world_streamer_simulation) {
    TempDirGuard tmp("pcg_bake_cpu");
    {
        const PcgEnvironmentSpec spec = make_pcg_preset_4x4km(42015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;

        auto bake_res = bake_pcg_streaming_cells(*env_res, tmp.path);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;

        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 16u);
        STRATUM_EXPECT_EQ(bake_res->total_baked_foliage_instances, static_cast<uint32_t>(env_res->scatter_instances.size()));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bake_res->world_manifest_path));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bake_res->partition_manifest_path));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bake_res->base_scene_path));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(bake_res->spec_path));

        auto reloaded_manifest = scene::load_world_partition(bake_res->partition_manifest_path);
        STRATUM_EXPECT_TRUE(reloaded_manifest.has_value());
        if (reloaded_manifest) {
            STRATUM_EXPECT_EQ(reloaded_manifest->cells.size(), 16u);
            STRATUM_EXPECT_TRUE(scene::validate_world_partition(*reloaded_manifest).has_value());
        }

        // Load baked streaming cells cleanly through SimulationSession + WorldStreamer!
        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());

        runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        wcfg.max_commits_per_frame_override = 8u;
        STRATUM_EXPECT_TRUE(session.load_world_partition(bake_res->partition_manifest_path, wcfg).has_value());
        STRATUM_EXPECT_TRUE(session.world_streamer() != nullptr);

        // Stream around Town 1 (Riverwatch at -680, -420)
        session.world_streamer()->set_primary_source(Vec3(-680.0f, 30.0f, -420.0f));
        auto step1 = session.step_exact_ticks(6u);
        STRATUM_EXPECT_TRUE(step1.has_value());
        STRATUM_EXPECT_TRUE(session.world_streamer()->flush_pending(true).has_value());

        const auto st1 = session.world_streamer()->stats();
        STRATUM_EXPECT_TRUE(st1.loaded_cells >= 1u);
        STRATUM_EXPECT_EQ(st1.failed_cells, 0u);

        uint32_t live_terrains = 0u;
        uint32_t live_foliage_entities = 0u;
        size_t live_foliage_instances = 0u;
        session.world().each<ecs::TerrainComponent>([&](ecs::Entity, const ecs::TerrainComponent& tc) {
            if (auto td = terrain::terrain_data_from_component(tc); td && td->is_valid()) {
                ++live_terrains;
            }
        });
        session.world().each<ecs::FoliageComponent>([&](ecs::Entity, const ecs::FoliageComponent& fc) {
            if (auto fd = terrain::foliage_data_from_component(fc)) {
                ++live_foliage_entities;
                live_foliage_instances += fd->total_instance_count();
            }
        });
        STRATUM_EXPECT_TRUE(live_terrains >= 1u);
        STRATUM_EXPECT_TRUE(live_foliage_entities >= 1u);
        STRATUM_EXPECT_TRUE(live_foliage_instances > 0u);

        // Move player/source to far corner near Town 2 (MesaOutpost at +1650, +1650) -> unload old & load new!
        session.world_streamer()->set_primary_source(Vec3(1650.0f, 30.0f, 1650.0f));
        auto step2 = session.step_exact_ticks(8u);
        STRATUM_EXPECT_TRUE(step2.has_value());
        STRATUM_EXPECT_TRUE(session.world_streamer()->flush_pending(true).has_value());

        const auto st2 = session.world_streamer()->stats();
        STRATUM_EXPECT_TRUE(st2.total_cells_unloaded >= 1u);
        STRATUM_EXPECT_TRUE(st2.loaded_cells >= 1u);
        STRATUM_EXPECT_EQ(st2.failed_cells, 0u);

        session.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_strict_stpcg_json_codec_positive_and_negative) {
    TempDirGuard tmp("pcg_codec");
    {
        // Positive roundtrips: demo, 4x4km, and large uint64 seed > 2^53
        const PcgEnvironmentSpec demo = make_pcg_preset_demo(18446744073709551001ULL);
        const std::string demo_json = serialize_stpcg_json(demo, 2);
        auto parsed_demo = parse_stpcg_json(demo_json);
        STRATUM_EXPECT_TRUE(parsed_demo.has_value());
        if (parsed_demo) {
            STRATUM_EXPECT_EQ(*parsed_demo, demo);
        }

        const PcgEnvironmentSpec big = make_pcg_preset_4x4km(42015ULL);
        const fs::path big_path = tmp.path / "world_4x4km.stpcg";
        STRATUM_EXPECT_TRUE(save_stpcg(big_path, big).has_value());
        auto loaded_big = load_stpcg(big_path);
        STRATUM_EXPECT_TRUE(loaded_big.has_value());
        if (loaded_big) {
            STRATUM_EXPECT_EQ(*loaded_big, big);
        }

        // Strict negative cases (all MUST fail cleanly with 0 UB & 0 leaks)
        const std::vector<std::string> bad_payloads = {
            // Missing schema_version
            R"({"name": "NoVer"})",
            // Unsupported schema_version
            R"({"schema_version": 99, "name": "BadVer"})",
            // Unknown top-level key
            R"({"schema_version": 1, "name": "X", "unknown_field": 123})",
            // Unknown nested key
            R"({"schema_version": 1, "name": "X", "macro": {"octaves": 4, "bogus": 1}})",
            R"({"schema_version": 1, "name": "X", "erosion": {"enabled": true, "bogus": 1}})",
            R"({"schema_version": 1, "name": "X", "partition": {"cells_x": 2, "cells_z": 2, "bogus": 1}})",
            // Duplicate keys (top-level & nested)
            R"({"schema_version": 1, "name": "A", "name": "B"})",
            R"({"schema_version": 1, "name": "A", "macro": {"octaves": 4, "octaves": 5}})",
            // UBSan float/u32/u64 overflow tests (1e100, 1e20, > UINT32_MAX, negative unsigned, fractional int)
            R"({"schema_version": 1, "name": "A", "world_size_m": 1e100})",
            R"({"schema_version": 1, "name": "A", "height_scale_m": 1e20})",
            R"({"schema_version": 1, "name": "A", "resolution": 1e20})",
            R"({"schema_version": 1, "name": "A", "resolution": 4294967296})",
            R"({"schema_version": 1, "name": "A", "resolution": -5})",
            R"({"schema_version": 1, "name": "A", "resolution": 64.5})",
            R"({"schema_version": 1, "name": "A", "seed": 1e20})",
            R"({"schema_version": 1, "name": "A", "seed": -1})",
            R"({"schema_version": 1, "name": "A", "seed": "999999999999999999999999999999"})",
            // Non-finite tokens
            R"({"schema_version": 1, "name": "A", "world_size_m": NaN})",
            R"({"schema_version": 1, "name": "A", "world_size_m": Infinity})",
            // Grid bounds & OOM DoS guards
            R"({"schema_version": 1, "name": "A", "resolution": 8})",
            R"({"schema_version": 1, "name": "A", "resolution": 100000})",
            R"({"schema_version": 1, "name": "A", "erosion": {"hydraulic_droplets": 999999999}})",
            R"({"schema_version": 1, "name": "A", "scatter_rules": [{"name": "Bomb", "max_instances": 999999999}]})",
            // Invalid biome / spline / category enums & geometry
            R"({"schema_version": 1, "name": "A", "scatter_rules": [{"name": "R", "allowed_biomes": ["lava_moon"]}]})",
            R"({"schema_version": 1, "name": "A", "scatter_rules": [{"name": "R", "category": "spaceship"}]})",
            R"({"schema_version": 1, "name": "A", "splines": [{"name": "S", "kind": "highway", "control_points_xz": [[0,0],[10,10]]}]})",
            R"({"schema_version": 1, "name": "A", "splines": [{"name": "S", "kind": "road", "control_points_xz": [[0,0]]}]})",
            // Invalid settlement radii
            R"({"schema_version": 1, "name": "A", "settlements": [{"name": "T", "radius_m": 20, "plaza_radius_m": 25}]})",
            // Inverted scatter filters
            R"({"schema_version": 1, "name": "A", "scatter_rules": [{"name": "R", "min_height_m": 50, "max_height_m": 10}]})",
            R"({"schema_version": 1, "name": "A", "scatter_rules": [{"name": "R", "min_slope_deg": 40, "max_slope_deg": 10}]})",
            // Partition hysteresis / non-square cells
            R"({"schema_version": 1, "name": "A", "partition": {"cells_x": 4, "cells_z": 2}})",
            R"({"schema_version": 1, "name": "A", "partition": {"cells_x": 2, "cells_z": 2, "load_radius_m": 500, "unload_radius_m": 200}})",
            // Trailing garbage / malformed JSON
            R"({"schema_version": 1, "name": "A"} trailing)",
            R"({"schema_version": 1, "name": "A",})",
            R"({truncated)",
        };

        for (size_t i = 0u; i < bad_payloads.size(); ++i) {
            auto r = parse_stpcg_json(bad_payloads[i]);
            STRATUM_EXPECT_FALSE(r.has_value());
        }

        auto missing = load_stpcg(tmp.path / "does_not_exist.stpcg");
        STRATUM_EXPECT_FALSE(missing.has_value());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_cli_positive_and_negative_json) {
#if defined(STRATUM_CLI_PATH)
    TempDirGuard tmp("pcg_cli");
    {
        const fs::path out_a = tmp.path / "out_a";
        const fs::path out_b = tmp.path / "out_b";

        // 1. Positive preset + --bake-cells + --json
        std::string cli_out_a;
        auto rc_a = core::os_run_process(STRATUM_CLI_PATH, {
            "pcg-generate", "--preset", "demo", "--seed", "9001",
            "--out", out_a.string(), "--bake-cells", "--json"
        }, &cli_out_a);
        STRATUM_EXPECT_TRUE(rc_a.has_value() && *rc_a == 0);
        auto ja = scene::parse_json(cli_out_a);
        STRATUM_EXPECT_TRUE(ja.has_value() && ja->is_object());
        if (ja) {
            STRATUM_EXPECT_TRUE(ja->find("ok") && ja->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(ja->find("command") && ja->find("command")->string_val == "pcg-generate");
            STRATUM_EXPECT_TRUE(ja->find("baked_cells") && ja->find("baked_cells")->number_val == 4.0);
            STRATUM_EXPECT_TRUE(ja->find("live_bytes") && ja->find("live_bytes")->number_val == 0.0);
            STRATUM_EXPECT_TRUE(ja->find("content_hash") && ja->find("content_hash")->is_string());
            STRATUM_EXPECT_TRUE(ja->find("content_sha256") && ja->find("content_sha256")->string_val.size() == 64u);
            STRATUM_EXPECT_TRUE(ja->find("biomes") && ja->find("biomes")->is_object());
            STRATUM_EXPECT_TRUE(ja->find("erosion") && ja->find("erosion")->is_object());
            STRATUM_EXPECT_TRUE(ja->find("splines") && ja->find("splines")->is_object());
            STRATUM_EXPECT_TRUE(ja->find("settlements") && ja->find("settlements")->is_object());
            STRATUM_EXPECT_TRUE(ja->find("scatter") && ja->find("scatter")->is_object());
            STRATUM_EXPECT_TRUE(ja->find("scatter")->find("excluded_violations")->number_val == 0.0);
        }

        // 2. Repeat from exported --spec -> bit-exact hash match!
        std::string cli_out_b;
        auto rc_b = core::os_run_process(STRATUM_CLI_PATH, {
            "pcg-generate", "--spec", (out_a / "world.stpcg").string(),
            "--out", out_b.string(), "--bake-cells", "--json"
        }, &cli_out_b);
        STRATUM_EXPECT_TRUE(rc_b.has_value() && *rc_b == 0);
        auto jb = scene::parse_json(cli_out_b);
        STRATUM_EXPECT_TRUE(jb.has_value() && jb->is_object());
        if (ja && jb) {
            STRATUM_EXPECT_EQ(ja->find("content_hash")->string_val, jb->find("content_hash")->string_val);
            STRATUM_EXPECT_EQ(ja->find("content_sha256")->string_val, jb->find("content_sha256")->string_val);
        }

        // 3. Negative CLI JSON invocations (must all return non-zero & pure JSON with ok=false)
        const fs::path bad_spec = tmp.path / "bad.stpcg";
        {
            std::ofstream ofs(bad_spec, std::ios::binary | std::ios::trunc);
            ofs << R"({"schema_version": 1, "name": "Bad", "unknown_key": 1})";
        }
        const std::vector<std::vector<std::string>> bad_cmds = {
            {"pcg-generate", "--unknown-flag", "--json"},
            {"pcg-generate", "--preset", "invalid_preset", "--json"},
            {"pcg-generate", "--seed", "not_a_number", "--json"},
            {"pcg-generate", "--resolution", "999999", "--json"},
            {"pcg-generate", "--size-m", "NaN", "--json"},
            {"pcg-generate", "--bake-cells", "--json"},
            {"pcg-generate", "--spec", bad_spec.string(), "--json"},
            {"pcg-generate", "--spec", (tmp.path / "missing.stpcg").string(), "--json"},
        };
        for (const auto& args : bad_cmds) {
            std::string err_out;
            auto rc = core::os_run_process(STRATUM_CLI_PATH, args, &err_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            auto ej = scene::parse_json(err_out);
            STRATUM_EXPECT_TRUE(ej.has_value() && ej->is_object());
            if (ej) {
                STRATUM_EXPECT_TRUE(ej->find("ok") && !ej->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(ej->find("error") && !ej->find("error")->string_val.empty());
                STRATUM_EXPECT_TRUE(ej->find("live_bytes") && ej->find("live_bytes")->number_val == 0.0);
            }
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
#endif
}

STRATUM_TEST(pcg_foliage_uri_3way_merge_revision_and_prefab_parity) {
    TempDirGuard tmp("pcg_parity");
    {
        // 1. Canonical SceneRevision + 3-way merge of SceneFoliage::foliage_uri
        scene::SceneDocument base_doc{};
        base_doc.name = "FoliageMergeScene";
        scene::SceneEntity e{};
        e.name = "Meadow";
        e.id = scene::EntityId::from_path("test", "Meadow");
        scene::SceneFoliage fl{};
        fl.foliage_uri = "meadow_base.stfoliage";
        fl.terrain_entity = "Ground";
        e.foliage = fl;
        base_doc.entities.push_back(e);

        scene::SceneDocument left_doc = base_doc;
        left_doc.entities[0].foliage->foliage_uri = "meadow_left.stfoliage";

        scene::SceneDocument right_doc = base_doc;
        right_doc.entities[0].foliage->visible = false;

        // Canonical revision must reflect foliage_uri change
        const auto rev_base = scene::compute_scene_revision(base_doc);
        const auto rev_left = scene::compute_scene_revision(left_doc);
        STRATUM_EXPECT_TRUE(rev_base.hash != rev_left.hash);

        // Clean disjoint 3-way merge preserves left's foliage_uri AND right's visible=false
        const auto merged_ok = scene::merge_scene_documents(base_doc, left_doc, right_doc);
        STRATUM_EXPECT_TRUE(merged_ok.conflicts.empty());
        STRATUM_EXPECT_EQ(merged_ok.merged_doc.entities.size(), 1u);
        STRATUM_EXPECT_TRUE(merged_ok.merged_doc.entities[0].foliage.has_value());
        if (merged_ok.merged_doc.entities[0].foliage) {
            STRATUM_EXPECT_EQ(merged_ok.merged_doc.entities[0].foliage->foliage_uri, std::string("meadow_left.stfoliage"));
            STRATUM_EXPECT_FALSE(merged_ok.merged_doc.entities[0].foliage->visible);
        }

        // Conflicting foliage_uri edits on both sides must produce a structured conflict!
        scene::SceneDocument right_conflict = base_doc;
        right_conflict.entities[0].foliage->foliage_uri = "meadow_right.stfoliage";
        const auto merged_cf = scene::merge_scene_documents(base_doc, left_doc, right_conflict);
        STRATUM_EXPECT_FALSE(merged_cf.conflicts.empty());
        bool found_furi_conflict = false;
        for (const auto& c : merged_cf.conflicts) {
            if (c.field == "foliage.foliage_uri") found_furi_conflict = true;
        }
        STRATUM_EXPECT_TRUE(found_furi_conflict);

        // 2. Prefab override dependency extraction + remove_component parity
        scene::PrefabDocument pdoc{};
        pdoc.name = "FoliagePrefab";
        scene::PrefabOverride ov_set{};
        ov_set.target_path = "Meadow";
        ov_set.field_path = "foliage.foliage_uri";
        ov_set.value = scene::JsonValue(std::string("custom_meadow.stfoliage"));
        pdoc.base_overrides.push_back(ov_set);
        scene::PrefabOverride ov_hm{};
        ov_hm.target_path = "Ground";
        ov_hm.field_path = "terrain.heightmap_uri";
        ov_hm.value = scene::JsonValue(std::string("custom_ground.stheight"));
        pdoc.base_overrides.push_back(ov_hm);

        const auto pdeps = scene::extract_prefab_dependencies(pdoc);
        STRATUM_EXPECT_TRUE(std::find(pdeps.begin(), pdeps.end(), "custom_meadow.stfoliage") != pdeps.end());
        STRATUM_EXPECT_TRUE(std::find(pdeps.begin(), pdeps.end(), "custom_ground.stheight") != pdeps.end());

        scene::SceneDocument sdoc_ov{};
        sdoc_ov.name = "SceneWithPrefabOverride";
        scene::ScenePrefabInstance pi{};
        pi.name = "Inst";
        pi.prefab_uri = "base.stprefab";
        pi.overrides = pdoc.base_overrides;
        sdoc_ov.prefab_instances.push_back(pi);
        const auto sdeps = scene::extract_scene_dependencies(sdoc_ov);
        STRATUM_EXPECT_TRUE(std::find(sdeps.begin(), sdeps.end(), "custom_meadow.stfoliage") != sdeps.end());
        STRATUM_EXPECT_TRUE(std::find(sdeps.begin(), sdeps.end(), "custom_ground.stheight") != sdeps.end());

        scene::SceneEntity target_e = e;
        target_e.terrain = scene::SceneTerrain{};
        target_e.terrain->heightmap_uri = "h.stheight";
        STRATUM_EXPECT_TRUE(scene::apply_prefab_override(target_e, ov_set).has_value());
        STRATUM_EXPECT_EQ(target_e.foliage->foliage_uri, std::string("custom_meadow.stfoliage"));

        scene::PrefabOverride rm_furi{};
        rm_furi.field_path = "foliage.foliage_uri";
        rm_furi.remove_component = true;
        STRATUM_EXPECT_TRUE(scene::apply_prefab_override(target_e, rm_furi).has_value());
        STRATUM_EXPECT_TRUE(target_e.foliage.has_value() && target_e.foliage->foliage_uri.empty());

        scene::PrefabOverride rm_fol{};
        rm_fol.field_path = "foliage";
        rm_fol.remove_component = true;
        STRATUM_EXPECT_TRUE(scene::apply_prefab_override(target_e, rm_fol).has_value());
        STRATUM_EXPECT_FALSE(target_e.foliage.has_value());

        scene::PrefabOverride rm_ter{};
        rm_ter.field_path = "terrain";
        rm_ter.remove_component = true;
        STRATUM_EXPECT_TRUE(scene::apply_prefab_override(target_e, rm_ter).has_value());
        STRATUM_EXPECT_FALSE(target_e.terrain.has_value());

        // 3. Rank 10 AssetDependencyGraph + cook_incremental on baked PCG world.stworld + bare-filename foliage_uri
        const fs::path proj_dir = tmp.path / "pcg_cook_proj";
        const fs::path cook_out = tmp.path / "pcg_cook_out";
        const PcgEnvironmentSpec spec = make_pcg_preset_demo(42015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;
        auto bake_res = bake_pcg_streaming_cells(*env_res, proj_dir);
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;

        // Also place a bare same-directory .stfoliage file referenced without '/' or './'
        const fs::path bare_fol = proj_dir / "bare_meadow.stfoliage";
        STRATUM_EXPECT_TRUE(env_res->foliage->save_stfoliage(bare_fol).has_value());
        scene::SceneDocument bare_scene{};
        bare_scene.name = "BareFoliageScene";
        scene::SceneEntity be{};
        be.name = "BareMeadow";
        be.id = scene::EntityId::from_path("bare", "BareMeadow");
        scene::SceneFoliage bfl{};
        bfl.foliage_uri = "bare_meadow.stfoliage";
        be.foliage = bfl;
        bare_scene.entities.push_back(be);
        const fs::path bare_scene_path = proj_dir / "bare_scene.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stscene(bare_scene_path, bare_scene).has_value());

        assets::DependencyGraphBuildOptions gopts{};
        gopts.project_root = proj_dir;
        gopts.root_assets = {bake_res->world_manifest_path, bare_scene_path};
        gopts.scan_project_for_orphans = true;
        auto gres = assets::AssetDependencyGraph::build(gopts);
        STRATUM_EXPECT_TRUE(gres.has_value());
        if (gres) {
            STRATUM_EXPECT_FALSE(gres->diagnostics().has_missing_dependencies());
            STRATUM_EXPECT_TRUE(gres->find_node("world.stworld") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("world.stpartition") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("base_scene.stscene") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("world.stpcg") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("cells/cell_0_0.stscene") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("tiles/terrain_0_0.stheight") != nullptr);
            STRATUM_EXPECT_TRUE(gres->find_node("bare_meadow.stfoliage") != nullptr);
            bool found_any_stfoliage_tile = false;
            for (const auto& node : gres->nodes()) {
                if (node.uri.starts_with("tiles/foliage_") && node.uri.ends_with(".stfoliage")) {
                    found_any_stfoliage_tile = true;
                    break;
                }
            }
            STRATUM_EXPECT_TRUE(found_any_stfoliage_tile);
        }

        assets::IncrementalCookConfig ccfg{};
        ccfg.project_root = proj_dir;
        ccfg.root_scenes = {bake_res->world_manifest_path, bare_scene_path};
        ccfg.out_dir = cook_out;
        ccfg.cache_dir = tmp.path / "pcg_cook_cache";
        ccfg.strict = true;
        auto cres = assets::cook_incremental(ccfg);
        STRATUM_EXPECT_TRUE(cres.has_value());
        if (cres) {
            STRATUM_EXPECT_TRUE(cres->ok);
            STRATUM_EXPECT_TRUE(cres->stats.cooked_count >= 10u);
            STRATUM_EXPECT_EQ(cres->stats.failed_count, 0u);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_bounds_small_settlement_path_traversal_and_overlap_guards) {
    TempDirGuard tmp("pcg_guards");
    {
        // 1. Small settlement radius (5 <= radius_m < 14.5) must NOT trigger std::clamp UB!
        PcgEnvironmentSpec small_s = make_pcg_preset_demo(555ULL);
        small_s.world_size_m = 80.0f;
        small_s.resolution = 33u;
        small_s.macro.warp_strength_m = 4.0f;
        small_s.splines.clear();
        small_s.scatter_rules.clear();
        small_s.settlements.resize(1u);
        small_s.settlements[0].name = "TinyHamlet";
        small_s.settlements[0].center_xz = Float2{0.0f, 0.0f};
        small_s.settlements[0].radius_m = 6.0f;
        small_s.settlements[0].blend_margin_m = 4.0f;
        small_s.settlements[0].plaza_radius_m = 2.0f;
        small_s.settlements[0].ring_road_width_m = 1.5f;
        small_s.settlements[0].building_count = 6u;
        small_s.settlements[0].wall_segment_count = 8u;
        small_s.partition.cells_x = 2u;
        small_s.partition.cells_z = 2u;
        small_s.partition.load_radius_m = 50.0f;
        small_s.partition.unload_radius_m = 60.0f;
        small_s.partition.hlod_radius_m = 100.0f;

        auto small_res = generate_pcg_environment(small_s);
        STRATUM_EXPECT_TRUE(small_res.has_value());
        if (small_res) {
            STRATUM_EXPECT_EQ(small_res->settlements.size(), 1u);
            STRATUM_EXPECT_TRUE(small_res->settlements[0].max_interior_slope_deg < 2.0f);
        }

        // 2. Degenerate exact_slice guard: resolution=17, cells=16 must resample to valid >= 17x17 tiles!
        PcgEnvironmentSpec tiny_grid = small_s;
        tiny_grid.resolution = 17u;
        tiny_grid.partition.cells_x = 4u;
        tiny_grid.partition.cells_z = 4u;
        auto tiny_env = generate_pcg_environment(tiny_grid);
        STRATUM_EXPECT_TRUE(tiny_env.has_value());
        if (tiny_env) {
            auto tiny_bake = bake_pcg_streaming_cells(*tiny_env, tmp.path / "tiny_bake");
            STRATUM_EXPECT_TRUE(tiny_bake.has_value());
            if (tiny_bake) {
                auto tile0 = terrain::TerrainData::load_stheight(tmp.path / "tiny_bake" / "tiles" / "terrain_0_0.stheight");
                STRATUM_EXPECT_TRUE(tile0.has_value());
                if (tile0) {
                    STRATUM_EXPECT_TRUE(tile0->width() >= kMinPcgGridResolution);
                    STRATUM_EXPECT_TRUE(tile0->depth() >= kMinPcgGridResolution);
                }
            }

            // 3. Path traversal & colliding PcgBakeOptions must all be rejected!
            const std::vector<PcgBakeOptions> bad_opts = {
                PcgBakeOptions{.world_manifest_filename = "../escape.stworld"},
                PcgBakeOptions{.partition_manifest_filename = "/abs/world.stpartition"},
                PcgBakeOptions{.base_scene_filename = "sub/base.stscene"},
                PcgBakeOptions{.spec_filename = ""},
                PcgBakeOptions{.cells_subdir = "../cells"},
                PcgBakeOptions{.tiles_subdir = "a/b"},
                PcgBakeOptions{.cells_subdir = "same", .tiles_subdir = "same"},
            };
            for (const PcgBakeOptions& bo : bad_opts) {
                auto br = bake_pcg_streaming_cells(*tiny_env, tmp.path / "bad_bake", bo);
                STRATUM_EXPECT_FALSE(br.has_value());
            }
        }

        // 4. Negative spec guards: unsafe names, duplicate settlement names, out-of-bounds/overlapping settlements, duplicate spline points
        {
            PcgEnvironmentSpec bad = small_s;
            bad.name = "../escape";
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());

            bad = small_s;
            bad.settlements[0].name = "Bad/Town";
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());

            // Settlement spilling outside world boundary (|38| + 6 = 44 > 40)
            bad = small_s;
            bad.settlements[0].center_xz = Float2{38.0f, 0.0f};
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());

            // Overlapping settlements
            bad = small_s;
            SettlementSpec s2 = bad.settlements[0];
            s2.name = "SecondTown";
            s2.center_xz = Float2{8.0f, 0.0f}; // dist 8 < 6 + 6 = 12
            bad.settlements.push_back(s2);
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());

            // Duplicate settlement names
            bad = small_s;
            SettlementSpec sdup = bad.settlements[0];
            sdup.center_xz = Float2{20.0f, 0.0f};
            bad.settlements.push_back(sdup);
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());

            // Zero-length / duplicate consecutive spline control points
            bad = small_s;
            SplineCarveSpec zsp{};
            zsp.name = "ZeroRoad";
            zsp.kind = SplineKind::Road;
            zsp.control_points_xz = {Float2{0.0f, 0.0f}, Float2{0.0f, 0.0f}};
            zsp.half_width_m = 2.0f;
            zsp.blend_width_m = 2.0f;
            bad.splines.push_back(zsp);
            STRATUM_EXPECT_FALSE(validate_pcg_spec(bad).has_value());
        }

        // 5. CLI --size-m scaling with small world sizes (demo 80m & 4x4km scaled down to 64m!)
#if defined(STRATUM_CLI_PATH)
        {
            std::string out_80;
            auto rc_80 = core::os_run_process(STRATUM_CLI_PATH, {
                "pcg-generate", "--preset", "demo", "--size-m", "80", "--resolution", "33", "--json"
            }, &out_80);
            STRATUM_EXPECT_TRUE(rc_80.has_value() && *rc_80 == 0);
            auto j80 = scene::parse_json(out_80);
            STRATUM_EXPECT_TRUE(j80.has_value() && j80->find("ok") && j80->find("ok")->bool_val);

            std::string out_64;
            auto rc_64 = core::os_run_process(STRATUM_CLI_PATH, {
                "pcg-generate", "--preset", "4x4km", "--size-m", "64", "--resolution", "33", "--json"
            }, &out_64);
            STRATUM_EXPECT_TRUE(rc_64.has_value() && *rc_64 == 0);
            auto j64 = scene::parse_json(out_64);
            STRATUM_EXPECT_TRUE(j64.has_value() && j64->find("ok") && j64->find("ok")->bool_val);
        }
#endif
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_pcg_environment_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
