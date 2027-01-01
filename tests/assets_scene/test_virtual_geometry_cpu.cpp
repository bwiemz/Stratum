#include "stratum/assets/mesh.hpp"
#include "stratum/assets/meshlet.hpp"
#include "stratum/assets/virtual_geometry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>
#include <vector>

using namespace stratum;
using namespace stratum::assets;

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    TempDirGuard() {
        dir = std::filesystem::temp_directory_path() / "stratum_test_vgeo_cpu";
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// A block with hard edges: every face has its own four vertices, and its picture is laid out at one tile per metre.
void add_block(MeshData& mesh, Vec3 lo, Vec3 hi) {
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3;
        const int v = (axis + 2) % 3;
        for (const float side : {-1.0f, 1.0f}) {
            Vec3 normal(0.0f, 0.0f, 0.0f);
            normal[axis] = side;
            Vec3 tangent(0.0f, 0.0f, 0.0f);
            tangent[u] = 1.0f;
            const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
            for (const auto& [at_u, at_v] : {std::pair{0, 0}, std::pair{1, 0}, std::pair{1, 1}, std::pair{0, 1}}) {
                Vec3 pos(0.0f, 0.0f, 0.0f);
                pos[axis] = side < 0.0f ? lo[axis] : hi[axis];
                pos[u] = at_u == 0 ? lo[u] : hi[u];
                pos[v] = at_v == 0 ? lo[v] : hi[v];
                mesh.vertices.push_back(pack_vertex(Float3(pos), Float3(normal), Float3(tangent), Float2{pos[u], pos[v]}));
            }
            for (const uint32_t corner : side > 0.0f ? std::array{0u, 1u, 2u, 0u, 2u, 3u} : std::array{0u, 2u, 1u, 0u, 3u, 2u}) {
                mesh.indices.push_back(base + corner);
            }
        }
    }
}

// What one level of detail looks like from outside, in square metres.
struct LodSurface {
    double area = 0.0;
    double wrong_normal = 0.0;  // the corner's normal belongs to another face
    double wrong_picture = 0.0; // the picture is stretched or squeezed to less than half or more than twice its size
    double up = 0.0;            // faces +Z
    double down = 0.0;          // faces -Z
};

LodSurface measure_lod(const MeshData& mesh, const MeshletBuildResult& built, uint32_t lod) {
    LodSurface out{};
    const MeshLodInfo& info = built.lods[lod];
    for (uint32_t i = info.index_offset; i + 2u < info.index_offset + info.index_count; i += 3u) {
        const PackedVertex* corner[3]{};
        Vec3 pos[3]{};
        float uv[3][2]{};
        for (uint32_t k = 0u; k < 3u; ++k) {
            corner[k] = &mesh.vertices[built.indices[i + k]];
            pos[k] = Vec3(corner[k]->pos[0], corner[k]->pos[1], corner[k]->pos[2]);
            uv[k][0] = f16_to_float(corner[k]->uv[0]);
            uv[k][1] = f16_to_float(corner[k]->uv[1]);
        }
        const Vec3 normal = cross(pos[1] - pos[0], pos[2] - pos[0]);
        const double twice = static_cast<double>(length(normal));
        if (twice < 1e-9) {
            continue;
        }
        const double area = twice * 0.5;
        out.area += area;
        for (const PackedVertex* c : corner) {
            if (static_cast<double>(dot(Vec3(decode_oct_snorm16x2(c->normal_oct)), normal)) < 0.5 * twice) {
                out.wrong_normal += area / 3.0;
            }
        }
        const double uv_twice = std::abs(static_cast<double>((uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) -
                                                             (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1])));
        if (uv_twice < 0.5 * twice || uv_twice > 2.0 * twice) {
            out.wrong_picture += area;
        }
        (normal.z > 0.0f ? out.up : out.down) += static_cast<double>(std::abs(normal.z)) * 0.5;
    }
    return out;
}

} // namespace

STRATUM_TEST(mesh_lods_keep_the_normals_and_pictures_of_hard_edged_models) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();
    {
        // A town wall: a long body, a parapet with merlons, buttresses, and a rail on posts.
        MeshData wall;
        add_block(wall, Vec3(-0.72f, -0.6f, -4.0f), Vec3(0.72f, 3.3f, 4.0f));
        add_block(wall, Vec3(0.42f, 3.3f, -4.0f), Vec3(0.8f, 3.66f, 4.0f));
        for (uint32_t k = 0u; k < 10u; ++k) {
            const float z = -4.0f + 0.8f * (static_cast<float>(k) + 0.5f);
            add_block(wall, Vec3(0.42f, 3.66f, z - 0.25f), Vec3(0.8f, 4.1f, z + 0.25f));
            add_block(wall, Vec3(0.36f, 4.1f, z - 0.28f), Vec3(0.86f, 4.2f, z + 0.28f));
            add_block(wall, Vec3(-0.82f, 3.2f, z - 0.05f), Vec3(-0.72f, 3.52f, z + 0.05f));
        }
        for (const float z : {-2.4f, 2.4f}) {
            add_block(wall, Vec3(0.6f, -0.6f, z - 0.45f), Vec3(1.1f, 2.4f, z + 0.45f));
        }
        compute_mesh_bounds(wall);

        const MeshletBuildResult built = build_mesh_lods_and_meshlets(wall);
        const LodSurface full = measure_lod(wall, built, 0u);
        STRATUM_EXPECT_TRUE(full.wrong_normal == 0.0);
        STRATUM_EXPECT_TRUE(full.wrong_picture == 0.0);
        STRATUM_EXPECT_TRUE(built.lods[1].index_count < built.lods[0].index_count);
        STRATUM_EXPECT_TRUE(built.lods[2].index_count <= built.lods[1].index_count);
        for (uint32_t lod = 1u; lod < kMaxMeshLods; ++lod) {
            const LodSurface s = measure_lod(wall, built, lod);
            std::printf("  wall LOD%u: %u triangles, %.1f of %.1f m2, wrong normals %.1f m2, wrong picture %.1f m2\n", lod,
                        built.lods[lod].index_count / 3u, s.area, full.area, s.wrong_normal, s.wrong_picture);
            STRATUM_EXPECT_TRUE(s.area > 0.85 * full.area);
            STRATUM_EXPECT_TRUE(s.wrong_normal < 0.05 * s.area);
            STRATUM_EXPECT_TRUE(s.wrong_picture < 0.1 * s.area);
        }
    }
    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(mesh_lods_keep_both_sides_of_a_sheet_and_leave_small_meshes_alone) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();
    {
        // Cloth is made of two layers in the same place that face opposite ways.
        constexpr uint32_t kCells = 20u;
        MeshData sheet;
        for (const float side : {1.0f, -1.0f}) {
            const uint32_t base = static_cast<uint32_t>(sheet.vertices.size());
            for (uint32_t y = 0u; y <= kCells; ++y) {
                for (uint32_t x = 0u; x <= kCells; ++x) {
                    const float px = static_cast<float>(x) * 0.1f;
                    const float py = static_cast<float>(y) * 0.1f;
                    sheet.vertices.push_back(pack_vertex({px, py, 0.0f}, {0.0f, 0.0f, side}, {1.0f, 0.0f, 0.0f}, {px, py}));
                }
            }
            for (uint32_t y = 0u; y < kCells; ++y) {
                for (uint32_t x = 0u; x < kCells; ++x) {
                    const uint32_t a = base + y * (kCells + 1u) + x;
                    const uint32_t b = a + 1u;
                    const uint32_t c = a + kCells + 2u;
                    const uint32_t d = a + kCells + 1u;
                    for (const uint32_t i : side > 0.0f ? std::array{a, b, c, a, c, d} : std::array{a, c, b, a, d, c}) {
                        sheet.indices.push_back(i);
                    }
                }
            }
        }
        compute_mesh_bounds(sheet);
        const MeshletBuildResult built = build_mesh_lods_and_meshlets(sheet);
        STRATUM_EXPECT_TRUE(built.lods[1].index_count < built.lods[0].index_count);
        for (uint32_t lod = 0u; lod < kMaxMeshLods; ++lod) {
            const LodSurface s = measure_lod(sheet, built, lod);
            STRATUM_EXPECT_TRUE(std::abs(s.up - 4.0) < 0.01);
            STRATUM_EXPECT_TRUE(std::abs(s.down - 4.0) < 0.01);
            STRATUM_EXPECT_TRUE(s.wrong_normal == 0.0);
        }

        // A rounded model can lose half of its triangles at every step.
        const MeshletBuildResult sphere = build_mesh_lods_and_meshlets(make_sphere_mesh(32u, 64u));
        for (uint32_t lod = 1u; lod < kMaxMeshLods; ++lod) {
            STRATUM_EXPECT_TRUE(sphere.lods[lod].index_count < sphere.lods[lod - 1u].index_count * 7u / 10u);
        }

        // A fence of thin boards cannot: its boards would be crushed into slivers, so it stays as it is.
        MeshData fence;
        for (uint32_t k = 0u; k < 40u; ++k) {
            const float x = static_cast<float>(k) * 0.25f;
            add_block(fence, Vec3(x, 0.0f, 0.0f), Vec3(x + 0.08f, 2.0f, 0.03f));
        }
        compute_mesh_bounds(fence);
        const MeshletBuildResult boards = build_mesh_lods_and_meshlets(fence);
        const double boards_area = measure_lod(fence, boards, 0u).area;
        for (uint32_t lod = 1u; lod < kMaxMeshLods; ++lod) {
            const LodSurface s = measure_lod(fence, boards, lod);
            STRATUM_EXPECT_TRUE(s.area > 0.85 * boards_area);
            STRATUM_EXPECT_TRUE(s.wrong_normal < 0.05 * s.area);
        }

        // One draw holds a whole cube, so leaving triangles out would only cost quality.
        const MeshletBuildResult cube = build_mesh_lods_and_meshlets(make_cube_mesh());
        for (const MeshLodInfo& lod : cube.lods) {
            STRATUM_EXPECT_EQ(lod.index_count, 36u);
            STRATUM_EXPECT_EQ(lod.meshlet_count, 1u);
        }
    }
    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(vgeo_cpu_monolith_dag_hierarchy_and_monotonic_bounds) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();

    // Build a medium-high-poly watertight sculpted monolith (~16,448 triangles)
    const MeshData monolith = make_sculpted_monolith_mesh(90u, 90u, 0.85f, 4.4f);
    STRATUM_EXPECT_TRUE(monolith.indices.size() >= 30000u);

    const ClusterDag dag = build_cluster_dag(monolith);
    STRATUM_EXPECT_TRUE(!dag.empty());
    STRATUM_EXPECT_TRUE(dag.lod_count >= 4u);
    STRATUM_EXPECT_TRUE(dag.leaf_cluster_count >= 100u);
    STRATUM_EXPECT_TRUE(dag.root_cluster_count < dag.leaf_cluster_count);
    STRATUM_EXPECT_TRUE(!dag.groups.empty());

    // Verify every cluster satisfies vertex/triangle limits and strict monotonic error & sphere bounds
    uint32_t locked_groups = 0u;
    for (const ClusterGroup& cg : dag.groups) {
        if (cg.locked_boundary_vertices > 0u) {
            ++locked_groups;
        }
        STRATUM_EXPECT_TRUE(cg.input_count >= 2u);
        STRATUM_EXPECT_TRUE(cg.output_count >= 1u);
        for (uint32_t ii = 0u; ii < cg.input_count; ++ii) {
            const DagCluster& child = dag.clusters[dag.group_input_clusters[cg.input_offset + ii]];
            STRATUM_EXPECT_TRUE(child.parent_error > child.lod_error);
            // Parent sphere must mathematically contain child lod_sphere
            const Vec3 pc(child.parent_sphere[0], child.parent_sphere[1], child.parent_sphere[2]);
            const Vec3 cc(child.lod_sphere[0], child.lod_sphere[1], child.lod_sphere[2]);
            const float dist = length(pc - cc) + child.lod_sphere[3];
            STRATUM_EXPECT_TRUE(dist <= child.parent_sphere[3] + 1e-4f);
        }
    }
    STRATUM_EXPECT_TRUE(locked_groups > 0u);

    for (const DagCluster& cl : dag.clusters) {
        STRATUM_EXPECT_TRUE(cl.vertex_count > 0u && cl.vertex_count <= kVgeoMaxClusterVertices);
        STRATUM_EXPECT_TRUE(cl.triangle_count > 0u && cl.triangle_count <= kVgeoMaxClusterTriangles);
        STRATUM_EXPECT_TRUE(cl.parent_error > cl.lod_error);
    }

    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(vgeo_cpu_watertight_cuts_and_crack_free_mixed_lod) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();

    const MeshData monolith = make_sculpted_monolith_mesh(80u, 80u, 0.85f, 4.4f);
    const ClusterDag dag = build_cluster_dag(monolith);
    STRATUM_EXPECT_TRUE(dag.lod_count >= 4u);

    const Mat4 model = Mat4::identity();
    const float proj_scale_px = 720.0f;

    // Sweep cameras from ultra-near (pure LOD 0) through mid-range (mixed-LOD cuts!) to far (roots)
    const Vec3 cameras[] = {
        Vec3(0.0f, 2.2f, 2.4f),
        Vec3(1.5f, 2.0f, 4.5f),
        Vec3(0.0f, 2.2f, 12.0f),
        Vec3(-6.0f, 3.5f, 28.0f),
        Vec3(0.0f, 2.2f, 120.0f),
        Vec3(0.0f, 2.2f, 600.0f),
    };
    const float thresholds[] = {0.0f, 0.25f, 1.0f, 3.0f, 12.0f, 100.0f};

    bool saw_mixed_lod_cut = false;
    uint32_t near_tris = 0u;
    uint32_t far_tris = 0u;

    for (const Vec3& cam : cameras) {
        for (float thresh : thresholds) {
            const std::vector<uint32_t> cut = evaluate_dag_cut(dag, model, cam, proj_scale_px, thresh);
            const DagCutValidationResult val = validate_watertight_cut(dag, cut);
            STRATUM_EXPECT_TRUE(val.valid);
            STRATUM_EXPECT_EQ(val.uncovered_leaf_count, 0u);
            STRATUM_EXPECT_EQ(val.double_covered_leaf_count, 0u);
            STRATUM_EXPECT_EQ(val.inconsistent_group_count, 0u);
            // Closed watertight 2-manifold + locked group boundaries => ZERO cracks/open edges on EVERY cut!
            STRATUM_EXPECT_EQ(val.open_boundary_edge_count, 0u);

            std::set<uint32_t> lods_in_cut;
            for (uint32_t cid : cut) {
                lods_in_cut.insert(dag.clusters[cid].lod_level);
            }
            if (lods_in_cut.size() >= 2u) {
                saw_mixed_lod_cut = true;
            }
        }
    }

    // Verify dynamic LOD triangle reduction with distance at fixed 1.5px error threshold
    const auto near_cut = evaluate_dag_cut(dag, model, Vec3(0.0f, 2.2f, 2.5f), proj_scale_px, 1.5f);
    const auto far_cut = evaluate_dag_cut(dag, model, Vec3(0.0f, 2.2f, 220.0f), proj_scale_px, 1.5f);
    const auto near_val = validate_watertight_cut(dag, near_cut);
    const auto far_val = validate_watertight_cut(dag, far_cut);
    near_tris = near_val.active_triangle_count;
    far_tris = far_val.active_triangle_count;

    STRATUM_EXPECT_TRUE(saw_mixed_lod_cut);
    STRATUM_EXPECT_TRUE(near_tris > far_tris * 2u);
    STRATUM_EXPECT_EQ(near_val.open_boundary_edge_count, 0u);
    STRATUM_EXPECT_EQ(far_val.open_boundary_edge_count, 0u);

    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(vgeo_cpu_stvgeo_binary_roundtrip_and_corruption_rejection) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();
    TempDirGuard tmp;

    const MeshData sphere = make_sphere_mesh(32u, 48u);
    const ClusterDag orig = build_cluster_dag(sphere);
    STRATUM_EXPECT_TRUE(!orig.empty());

    const std::filesystem::path stvgeo_path = tmp.dir / "sphere.stvgeo";
    STRATUM_EXPECT_TRUE(save_stvgeo(stvgeo_path, orig).has_value());

    auto loaded_res = load_stvgeo(stvgeo_path);
    STRATUM_EXPECT_TRUE(loaded_res.has_value());
    const ClusterDag& loaded = *loaded_res;

    STRATUM_EXPECT_EQ(loaded.vertices.size(), orig.vertices.size());
    STRATUM_EXPECT_EQ(loaded.clusters.size(), orig.clusters.size());
    STRATUM_EXPECT_EQ(loaded.groups.size(), orig.groups.size());
    STRATUM_EXPECT_EQ(loaded.cluster_vertices.size(), orig.cluster_vertices.size());
    STRATUM_EXPECT_EQ(loaded.cluster_triangles.size(), orig.cluster_triangles.size());
    STRATUM_EXPECT_EQ(loaded.flat_indices.size(), orig.flat_indices.size());
    STRATUM_EXPECT_EQ(loaded.lod_count, orig.lod_count);
    STRATUM_EXPECT_EQ(loaded.leaf_cluster_count, orig.leaf_cluster_count);
    STRATUM_EXPECT_EQ(loaded.root_cluster_count, orig.root_cluster_count);

    // Cut parity between original and deserialized DAG
    const auto cut_orig = evaluate_dag_cut(orig, Mat4::identity(), Vec3(0.0f, 0.0f, 6.0f), 720.0f, 1.5f);
    const auto cut_load = evaluate_dag_cut(loaded, Mat4::identity(), Vec3(0.0f, 0.0f, 6.0f), 720.0f, 1.5f);
    STRATUM_EXPECT_EQ(cut_orig.size(), cut_load.size());
    for (size_t i = 0u; i < cut_orig.size(); ++i) {
        STRATUM_EXPECT_EQ(cut_orig[i], cut_load[i]);
    }
    const auto val_load = validate_watertight_cut(loaded, cut_load);
    STRATUM_EXPECT_TRUE(val_load.valid);

    // Flip a payload byte -> checksum must reject corrupt .stvgeo cleanly
    {
        std::fstream f(stvgeo_path, std::ios::binary | std::ios::in | std::ios::out);
        STRATUM_EXPECT_TRUE(f.is_open());
        f.seekg(static_cast<std::streamoff>(sizeof(StVgeoHeader) + 8u));
        char b = 0;
        f.read(&b, 1);
        b ^= 0x5A;
        f.seekp(static_cast<std::streamoff>(sizeof(StVgeoHeader) + 8u));
        f.write(&b, 1);
    }
    auto corrupt_res = load_stvgeo(stvgeo_path);
    STRATUM_EXPECT_TRUE(!corrupt_res.has_value());

    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

STRATUM_TEST(vgeo_cpu_50k_monolith_procedural_uri_and_small_mesh_edge_case) {
    const uint64_t live_before = core::MemoryTracker::total_live_bytes();

    STRATUM_EXPECT_TRUE(is_supported_procedural_uri("proc://monolith"));
    auto mono_res = generate_procedural_mesh("proc://monolith");
    STRATUM_EXPECT_TRUE(mono_res.has_value());
    STRATUM_EXPECT_TRUE(mono_res->indices.size() / 3u >= 50000u);

    const ClusterDag mono_dag = build_cluster_dag(*mono_res);
    STRATUM_EXPECT_TRUE(mono_dag.lod_count >= 5u);
    const auto cut = evaluate_dag_cut(mono_dag, Mat4::identity(), Vec3(0.0f, 2.2f, 10.0f), 720.0f, 1.5f);
    const auto val = validate_watertight_cut(mono_dag, cut);
    STRATUM_EXPECT_TRUE(val.valid);
    STRATUM_EXPECT_EQ(val.open_boundary_edge_count, 0u);

    // Small single-cluster mesh (cube = 12 tris) still forms a valid 1-level watertight DAG
    const ClusterDag cube_dag = build_cluster_dag(make_cube_mesh());
    STRATUM_EXPECT_EQ(cube_dag.lod_count, 1u);
    STRATUM_EXPECT_EQ(cube_dag.leaf_cluster_count, 1u);
    STRATUM_EXPECT_EQ(cube_dag.root_cluster_count, 1u);
    const auto cube_cut = evaluate_dag_cut(cube_dag, Mat4::identity(), Vec3(0.0f, 0.0f, 5.0f), 720.0f, 1.5f);
    STRATUM_EXPECT_EQ(cube_cut.size(), 1u);
    const auto cube_val = validate_watertight_cut(cube_dag, cube_cut);
    STRATUM_EXPECT_TRUE(cube_val.valid);
    STRATUM_EXPECT_EQ(cube_val.open_boundary_edge_count, 0u);

    STRATUM_EXPECT_EQ(core::MemoryTracker::total_live_bytes(), live_before);
}

int main() {
    return stratum::test::run_all_tests();
}
