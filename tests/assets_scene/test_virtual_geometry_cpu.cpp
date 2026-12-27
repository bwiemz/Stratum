#include "stratum/assets/mesh.hpp"
#include "stratum/assets/virtual_geometry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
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

} // namespace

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
