#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::physics;

STRATUM_TEST(cloth_xpbd_energy_stability_and_normals) {
    {
        ClothSim sim;
        ClothSimDesc desc{};
        desc.cols = 10u;
        desc.rows = 12u;
        desc.width = 1.4f;
        desc.height = 1.8f;
        desc.pin_mode = ClothPinMode::TopEdge;
        desc.wind_velocity = {0.0f, 0.0f, 0.0f};
        desc.wind_turbulence = 0.0f;
        desc.damping = 0.06f;
        desc.stretch_compliance = 1e-5f;
        desc.bend_compliance = 1e-3f;
        desc.substeps = 4u;
        desc.solver_iterations = 4u;

        // Tilt initial cloth 35 deg so gravity swings it and damping settles it smoothly
        const Mat4 tilt = Mat4::trs(Vec3(0.0f, 3.0f, 0.0f),
                                    Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), 0.6f),
                                    Vec3(1.0f));
        sim.init_grid(desc, tilt);
        STRATUM_EXPECT_TRUE(sim.is_initialized());
        STRATUM_EXPECT_EQ(sim.vertex_count(), 11u * 13u);
        STRATUM_EXPECT_EQ(sim.triangle_count(), 10u * 12u * 2u);
        STRATUM_EXPECT_TRUE(!sim.stretch_color_batches().empty());
        STRATUM_EXPECT_TRUE(!sim.bend_color_batches().empty());
        STRATUM_EXPECT_TRUE(!sim.tether_constraints().empty());

        float peak_ke = 0.0f;
        for (uint32_t f = 0u; f < 30u; ++f) {
            sim.step(1.0f / 60.0f);
            peak_ke = std::max(peak_ke, sim.stats().kinetic_energy);
        }
        STRATUM_EXPECT_TRUE(peak_ke > 1e-3f);

        for (uint32_t f = 0u; f < 180u; ++f) {
            sim.step(1.0f / 60.0f);
        }
        const ClothSimStats st = sim.stats();
        STRATUM_EXPECT_FALSE(st.has_non_finite);
        STRATUM_EXPECT_TRUE(st.kinetic_energy < peak_ke * 0.25f);
        STRATUM_EXPECT_TRUE(st.max_stretch_strain < 0.05f);

        // Verify smooth deformed vertex normals are finite & unit-length
        for (const Float3& n : sim.normals()) {
            const float nl = length(Vec3(n));
            STRATUM_EXPECT_TRUE(std::isfinite(nl));
            STRATUM_EXPECT_TRUE(std::abs(nl - 1.0f) < 1e-3f);
        }

        const assets::MeshData render_mesh = sim.build_render_mesh_data(Mat4::identity());
        STRATUM_EXPECT_EQ(render_mesh.vertices.size(), static_cast<size_t>(sim.vertex_count()) * 2u);
        STRATUM_EXPECT_EQ(render_mesh.indices.size(), static_cast<size_t>(sim.triangle_count()) * 6u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_extreme_wind_zero_nan_and_bounded) {
    {
        ClothSim sim;
        ClothSimDesc desc{};
        desc.cols = 10u;
        desc.rows = 12u;
        desc.width = 1.2f;
        desc.height = 1.8f;
        desc.pin_mode = ClothPinMode::TopEdge;
        desc.wind_velocity = {260.0f, 85.0f, -190.0f};
        desc.wind_turbulence = 45.0f;
        desc.drag_coeff = 0.85f;
        desc.lift_coeff = 0.65f;
        desc.damping = 0.02f;
        desc.substeps = 4u;
        desc.solver_iterations = 4u;

        sim.init_grid(desc, Mat4::translate(Vec3(0.0f, 4.0f, 0.0f)));

        float max_deflection_x = 0.0f;
        float max_deflection_neg_z = 0.0f;
        for (uint32_t f = 0u; f < 120u; ++f) {
            sim.step(1.0f / 60.0f);
            for (const Float3& p : sim.positions()) {
                STRATUM_EXPECT_TRUE(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
                // Tethered to top edge at y=4, length=1.8 -> must never explode
                STRATUM_EXPECT_TRUE(length(Vec3(p) - Vec3(0.0f, 4.0f, 0.0f)) < 3.5f);
                max_deflection_x = std::max(max_deflection_x, p.x);
                max_deflection_neg_z = std::max(max_deflection_neg_z, -p.z);
            }
        }
        STRATUM_EXPECT_FALSE(sim.stats().has_non_finite);
        // Strong (-Z, +X) wind must visibly billow the top-pinned XY banner in -Z and shear it in +X
        STRATUM_EXPECT_TRUE(max_deflection_neg_z > 1.2f);
        STRATUM_EXPECT_TRUE(max_deflection_x > 0.70f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_sphere_capsule_plane_non_penetration_and_friction) {
    {
        // 1. Drop unpinned cloth horizontally onto a sphere + ground plane
        ClothSim sim_low_fric;
        ClothSim sim_high_fric;
        ClothSimDesc desc{};
        desc.cols = 10u;
        desc.rows = 10u;
        desc.width = 1.6f;
        desc.height = 1.6f;
        desc.pin_mode = ClothPinMode::None;
        desc.wind_velocity = {0.0f, 0.0f, 0.0f};
        desc.wind_turbulence = 0.0f;
        desc.damping = 0.02f;
        desc.substeps = 4u;
        desc.solver_iterations = 6u;
        desc.enable_self_collision = false;

        // Horizontal cloth at y = 1.4 centered over sphere at (0, 0.7, 0) r=0.45
        const Mat4 horiz = Mat4::trs(Vec3(0.0f, 1.4f, 0.8f),
                                     Quat::from_axis_angle(Vec3(1.0f, 0.0f, 0.0f), -std::numbers::pi_v<float> * 0.5f),
                                     Vec3(1.0f));
        desc.friction = 0.0f;
        sim_low_fric.init_grid(desc, horiz);
        desc.friction = 0.95f;
        sim_high_fric.init_grid(desc, horiz);

        // Slightly off-center sphere so low-friction slides off faster than high-friction
        const ClothCollider sphere = ClothCollider::make_sphere(Float3{0.18f, 0.7f, 0.0f}, 0.45f, 1.0f, 0.015f);
        const ClothCollider ground = ClothCollider::make_plane(Float3{0.0f, 1.0f, 0.0f}, 0.0f, 1.0f, 0.01f);
        const ClothCollider cols[2] = {sphere, ground};

        for (uint32_t f = 0u; f < 90u; ++f) {
            sim_low_fric.step(1.0f / 60.0f, cols);
            sim_high_fric.step(1.0f / 60.0f, cols);
        }

        auto check_no_pen = [&](const ClothSim& s) {
            float min_sphere_dist = 1e9f;
            float min_y = 1e9f;
            for (const Float3& p : s.positions()) {
                const float sd = length(Vec3(p) - Vec3(sphere.center_a));
                min_sphere_dist = std::min(min_sphere_dist, sd);
                min_y = std::min(min_y, p.y);
            }
            STRATUM_EXPECT_TRUE(min_sphere_dist >= sphere.radius + sphere.margin - 2e-3f);
            STRATUM_EXPECT_TRUE(min_y >= ground.margin - 2e-3f);
        };
        check_no_pen(sim_low_fric);
        check_no_pen(sim_high_fric);

        // Higher friction keeps cloth centroid closer to sphere center (less sliding)
        auto mean_x = [](const ClothSim& s) {
            float sum = 0.0f;
            for (const Float3& p : s.positions()) sum += p.x;
            return sum / static_cast<float>(s.vertex_count());
        };
        STRATUM_EXPECT_TRUE(std::abs(mean_x(sim_high_fric)) < std::abs(mean_x(sim_low_fric)) + 0.05f);

        // 2. Cape draped over vertical body capsule -> zero capsule penetration
        ClothSim cape;
        ClothSimDesc cdesc{};
        cdesc.cols = 8u;
        cdesc.rows = 12u;
        cdesc.width = 0.7f;
        cdesc.bottom_width = 1.05f;
        cdesc.height = 1.35f;
        cdesc.pin_mode = ClothPinMode::CapeShoulders;
        cdesc.wind_velocity = {0.0f, 0.0f, 4.5f}; // Push cape forward INTO body capsule!
        cdesc.wind_turbulence = 0.2f;
        cdesc.substeps = 4u;
        cdesc.solver_iterations = 6u;
        cape.init_grid(cdesc, Mat4::translate(Vec3(0.0f, 1.55f, 0.0f)));

        const ClothCollider body_cap = ClothCollider::make_capsule(
            Float3{0.0f, 0.35f, 0.0f}, Float3{0.0f, 1.35f, 0.0f}, 0.36f, 0.6f, 0.02f);
        const ClothCollider cap_cols[2] = {body_cap, ground};
        for (uint32_t f = 0u; f < 60u; ++f) {
            cape.step(1.0f / 60.0f, cap_cols);
        }
        for (uint32_t i = 0u; i < cape.vertex_count(); ++i) {
            if (cape.inv_masses()[i] <= 0.0f) continue;
            const Vec3 p(cape.positions()[i]);
            const Vec3 a(body_cap.center_a);
            const Vec3 b(body_cap.center_b);
            const Vec3 ab = b - a;
            const float t = std::clamp(dot(p - a, ab) / length_sq(ab), 0.0f, 1.0f);
            const float dist = length(p - (a + ab * t));
            STRATUM_EXPECT_TRUE(dist >= body_cap.radius + body_cap.margin - 2e-3f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_spatial_hash_self_collision_separation) {
    {
        // Construct two disconnected overlapping cloth triangles/quads in the same ClothSim
        // pushed directly toward each other -> spatial-hash self-collision must separate them!
        ClothSim sim;
        ClothSimDesc desc{};
        desc.gravity = {0.0f, 0.0f, 0.0f};
        desc.wind_velocity = {0.0f, 0.0f, 0.0f};
        desc.wind_turbulence = 0.0f;
        desc.damping = 0.01f;
        desc.substeps = 2u;
        desc.solver_iterations = 2u;
        desc.enable_self_collision = true;
        desc.self_collision_thickness = 0.08f;

        // Patch A at z = -0.01, Patch B at z = +0.01 (initial separation 0.02 < thickness 0.08)
        std::vector<Float3> pos = {
            {-0.2f, -0.2f, -0.01f}, {0.2f, -0.2f, -0.01f}, {0.2f, 0.2f, -0.01f}, {-0.2f, 0.2f, -0.01f},
            {-0.2f, -0.2f,  0.01f}, {0.2f, -0.2f,  0.01f}, {0.2f, 0.2f,  0.01f}, {-0.2f, 0.2f,  0.01f},
        };
        std::vector<Float2> uvs(8, Float2{0.0f, 0.0f});
        std::vector<uint32_t> idx = {
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7
        };
        std::vector<float> im(8, 1.0f);
        sim.init_from_mesh(desc, pos, uvs, idx, im);

        uint32_t total_pairs = 0u;
        for (uint32_t f = 0u; f < 10u; ++f) {
            sim.step(1.0f / 60.0f);
            total_pairs += sim.stats().self_collision_pairs_last_step;
        }
        STRATUM_EXPECT_TRUE(total_pairs > 0u);

        // Verify all non-adjacent cross-patch vertex pairs are now separated >= thickness * 0.85
        float min_cross_dist = 1e9f;
        for (uint32_t a = 0u; a < 4u; ++a) {
            for (uint32_t b = 4u; b < 8u; ++b) {
                min_cross_dist = std::min(min_cross_dist, length(Vec3(sim.positions()[a]) - Vec3(sim.positions()[b])));
            }
        }
        STRATUM_EXPECT_TRUE(min_cross_dist >= desc.self_collision_thickness * 0.85f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_stress_tearing_threshold) {
    {
        ClothSim sim;
        ClothSimDesc desc{};
        desc.cols = 6u;
        desc.rows = 6u;
        desc.width = 1.0f;
        desc.height = 1.0f;
        desc.pin_mode = ClothPinMode::TopEdge;
        desc.gravity = {0.0f, -9.81f, 0.0f};
        desc.wind_velocity = {0.0f, 0.0f, 0.0f};
        desc.wind_turbulence = 0.0f;
        desc.stretch_compliance = 1e-4f;
        desc.enable_self_collision = false;
        desc.enable_tearing = true;
        desc.tear_strain_threshold = 1.35f;
        desc.substeps = 2u;
        desc.solver_iterations = 2u;

        sim.init_grid(desc, Mat4::translate(Vec3(0.0f, 2.0f, 0.0f)));
        STRATUM_EXPECT_EQ(sim.stats().torn_edge_count, 0u);

        // Pin bottom row and pull downward rapidly past the 1.35x strain threshold
        const uint32_t cols = desc.cols;
        const uint32_t rows = desc.rows;
        for (uint32_t c = 0u; c <= cols; ++c) {
            const uint32_t bi = rows * (cols + 1u) + c;
            sim.set_pin(bi, true, sim.positions()[bi]);
        }

        for (uint32_t f = 0u; f < 30u; ++f) {
            const float drop = static_cast<float>(f + 1u) * 0.05f;
            for (uint32_t c = 0u; c <= cols; ++c) {
                const uint32_t bi = rows * (cols + 1u) + c;
                Float3 p = sim.positions()[bi];
                p.y = 1.0f - drop;
                sim.set_pin_world_position(bi, p);
            }
            sim.step(1.0f / 60.0f);
        }

        const ClothSimStats st = sim.stats();
        STRATUM_EXPECT_FALSE(st.has_non_finite);
        STRATUM_EXPECT_TRUE(st.torn_edge_count > 0u);
        STRATUM_EXPECT_TRUE(st.torn_triangle_count > 0u);

        // Torn triangles must emit zero-area collapsed vertices in render mesh (front + back faces)
        const assets::MeshData rm = sim.build_render_mesh_data(Mat4::identity());
        uint32_t degen_tris = 0u;
        for (size_t i = 0u; i + 2u < rm.indices.size(); i += 3u) {
            const auto& v0 = rm.vertices[rm.indices[i + 0u]];
            const auto& v1 = rm.vertices[rm.indices[i + 1u]];
            const auto& v2 = rm.vertices[rm.indices[i + 2u]];
            if (v0.pos[0] == v1.pos[0] && v1.pos[0] == v2.pos[0] &&
                v0.pos[1] == v1.pos[1] && v1.pos[1] == v2.pos[1] &&
                v0.pos[2] == v1.pos[2] && v1.pos[2] == v2.pos[2]) {
                ++degen_tris;
            }
        }
        STRATUM_EXPECT_EQ(degen_tris, st.torn_triangle_count * 2u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_skinned_bone_pin_tracking) {
    {
        ClothSim sim;
        ClothSimDesc desc{};
        desc.cols = 6u;
        desc.rows = 8u;
        desc.width = 0.65f;
        desc.bottom_width = 0.95f;
        desc.height = 1.2f;
        desc.pin_mode = ClothPinMode::CapeShoulders;
        desc.wind_velocity = {0.0f, 0.0f, 0.0f};
        desc.wind_turbulence = 0.0f;
        desc.substeps = 4u;
        desc.solver_iterations = 4u;

        // Bone 0 = root, Bone 1 = animated Spine/Shoulders bone
        const Mat4 bone0_init = Mat4::identity();
        const Mat4 bone1_init = Mat4::translate(Vec3(0.0f, 1.5f, 0.0f));
        sim.init_grid(desc, bone1_init);
        sim.attach_pinned_vertices_to_bone(1u, bone1_init);
        STRATUM_EXPECT_EQ(sim.bone_pins().size(), 7u);

        // Animate bone 1 moving forward + rotating in yaw across 40 frames
        Mat4 bones[2] = {bone0_init, bone1_init};
        for (uint32_t f = 0u; f < 40u; ++f) {
            const float t = static_cast<float>(f + 1u) * (1.0f / 60.0f);
            bones[1] = Mat4::trs(Vec3(t * 2.4f, 1.5f + 0.1f * std::sin(t * 6.0f), -t * 0.8f),
                                 Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), t * 0.9f),
                                 Vec3(1.0f));
            sim.step(1.0f / 60.0f, {}, bones);

            // Every pinned vertex must track live bone transform within < 1e-4m
            for (const ClothBonePin& bp : sim.bone_pins()) {
                const Vec3 expected = bones[bp.bone_index].transform_point(Vec3(bp.local_offset));
                const Vec3 actual(sim.positions()[bp.vertex_index]);
                STRATUM_EXPECT_TRUE(length(actual - expected) < 1e-4f);
            }
        }
        // Bottom hem must have followed along behind the moving character
        const Vec3 hem_pos(sim.positions()[sim.vertex_count() - 1u]);
        STRATUM_EXPECT_TRUE(hem_pos.x > 0.4f);
        STRATUM_EXPECT_FALSE(sim.stats().has_non_finite);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(hair_xpbd_guide_capsule_and_catmull_rom_interpolation) {
    {
        HairSim hair;
        HairSimDesc desc{};
        desc.guide_strand_count = 32u;
        desc.points_per_strand = 10u;
        desc.child_strands_per_guide = 4u;
        desc.spline_subdivisions = 2u;
        desc.strand_length = 0.55f;
        desc.root_width = 0.018f;
        desc.tip_width = 0.003f;
        desc.scalp_radius = 0.20f;
        desc.wind_velocity = {3.5f, 0.2f, -1.2f};
        desc.wind_turbulence = 0.85f;
        desc.substeps = 4u;
        desc.solver_iterations = 4u;

        const Mat4 scalp_init = Mat4::translate(Vec3(0.0f, 1.75f, 0.0f));
        hair.init_scalp_cap(desc, scalp_init);
        STRATUM_EXPECT_TRUE(hair.is_initialized());
        STRATUM_EXPECT_EQ(hair.guide_strand_count(), 32u);
        STRATUM_EXPECT_EQ(hair.total_child_strands(), 128u);
        STRATUM_EXPECT_EQ(hair.interpolated_points_per_strand(), 19u);

        // Move head bone horizontally & rotate while colliding against head + shoulder capsules
        Mat4 scalp = scalp_init;
        ClothCollider head_col{};
        ClothCollider sh_col{};
        for (uint32_t f = 0u; f < 45u; ++f) {
            const float t = static_cast<float>(f + 1u) * (1.0f / 60.0f);
            scalp = Mat4::trs(Vec3(0.35f * std::sin(t * 4.0f), 1.75f, 0.2f * t),
                              Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.35f * std::sin(t * 3.0f)),
                              Vec3(1.0f));
            head_col = ClothCollider::make_capsule(
                scalp.transform_point(Vec3(0.0f, -0.05f, 0.0f)).to_float3(),
                scalp.transform_point(Vec3(0.0f,  0.04f, 0.0f)).to_float3(),
                0.18f, 0.4f, 0.01f);
            sh_col = ClothCollider::make_capsule(
                scalp.transform_point(Vec3(-0.28f, -0.32f, 0.0f)).to_float3(),
                scalp.transform_point(Vec3( 0.28f, -0.32f, 0.0f)).to_float3(),
                0.17f, 0.4f, 0.015f);
            const ClothCollider cols[2] = {head_col, sh_col};
            hair.step(1.0f / 60.0f, scalp, cols);

            // Roots must track scalp transform to < 1e-4m and dynamic points must not penetrate capsules
            const uint32_t P = hair.points_per_strand();
            for (uint32_t s = 0u; s < hair.guide_strand_count(); ++s) {
                const uint32_t base = s * P;
                const Vec3 exp_root = scalp.transform_point(Vec3(hair.rest_local_positions()[base]));
                STRATUM_EXPECT_TRUE(length(Vec3(hair.positions()[base]) - exp_root) < 1e-4f);

                for (uint32_t k = 1u; k < P; ++k) {
                    const Vec3 pk(hair.positions()[base + k]);
                    for (const ClothCollider& col : cols) {
                        const Vec3 a(col.center_a), b(col.center_b);
                        const Vec3 ab = b - a;
                        const float u = std::clamp(dot(pk - a, ab) / length_sq(ab), 0.0f, 1.0f);
                        const float d = length(pk - (a + ab * u));
                        STRATUM_EXPECT_TRUE(d >= col.radius + col.margin - 2e-3f);
                    }
                }
            }
        }

        const HairSimStats hst = hair.stats();
        STRATUM_EXPECT_FALSE(hst.has_non_finite);
        STRATUM_EXPECT_TRUE(hst.max_segment_strain < 0.04f);

        // Catmull-Rom spline child-strand interpolation check
        std::vector<HairRibbonVertex> ribbons;
        hair.interpolate_child_strands(ribbons);
        STRATUM_EXPECT_EQ(ribbons.size(), static_cast<size_t>(hair.total_ribbon_vertices()));

        const uint32_t pts = hair.interpolated_points_per_strand();
        bool found_nonzero_velocity = false;
        for (uint32_t c = 0u; c < hair.total_child_strands(); ++c) {
            const size_t base = static_cast<size_t>(c) * pts;
            for (uint32_t i = 0u; i < pts; ++i) {
                const HairRibbonVertex& rv = ribbons[base + i];
                const Vec3 curr(rv.curr_pos_width.x, rv.curr_pos_width.y, rv.curr_pos_width.z);
                const Vec3 prev(rv.prev_pos_t.x, rv.prev_pos_t.y, rv.prev_pos_t.z);
                const Vec3 tan(rv.tangent_seed.x, rv.tangent_seed.y, rv.tangent_seed.z);
                STRATUM_EXPECT_TRUE(std::isfinite(curr.x) && std::isfinite(prev.x));
                STRATUM_EXPECT_TRUE(std::abs(length(tan) - 1.0f) < 1e-3f);
                if (length(curr - prev) > 1e-4f) {
                    found_nonzero_velocity = true;
                }
                if (i > 0u) {
                    STRATUM_EXPECT_TRUE(rv.prev_pos_t.w > ribbons[base + i - 1u].prev_pos_t.w);
                    STRATUM_EXPECT_TRUE(rv.curr_pos_width.w <= ribbons[base + i - 1u].curr_pos_width.w + 1e-6f);
                }
            }
        }
        STRATUM_EXPECT_TRUE(found_nonzero_velocity);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_hair_determinism_stscene_and_save_reload_roundtrip) {
    {
        // 1. Bit-exact deterministic replay hash across two independent runs
        ClothSim c1, c2;
        HairSim h1, h2;
        ClothSimDesc cd{};
        cd.cols = 8u; cd.rows = 10u; cd.wind_velocity = {3.8f, 0.3f, 1.1f}; cd.wind_turbulence = 1.2f;
        HairSimDesc hd{};
        hd.guide_strand_count = 24u; hd.points_per_strand = 8u; hd.wind_velocity = {2.9f, 0.1f, -0.7f};

        const Mat4 wm = Mat4::translate(Vec3(1.5f, 3.0f, -2.0f));
        c1.init_grid(cd, wm); c2.init_grid(cd, wm);
        h1.init_scalp_cap(hd, wm); h2.init_scalp_cap(hd, wm);

        const ClothCollider col = ClothCollider::make_sphere(Float3{1.5f, 2.2f, -2.0f}, 0.35f, 0.5f, 0.015f);
        for (uint32_t f = 0u; f < 60u; ++f) {
            c1.step(1.0f / 60.0f, {&col, 1});
            c2.step(1.0f / 60.0f, {&col, 1});
            h1.step(1.0f / 60.0f, wm, {&col, 1});
            h2.step(1.0f / 60.0f, wm, {&col, 1});
        }
        STRATUM_EXPECT_EQ(c1.compute_state_hash(), c2.compute_state_hash());
        STRATUM_EXPECT_EQ(h1.compute_state_hash(), h2.compute_state_hash());

        // 2. .stscene parse/format/JSON roundtrip with cloth & hair blocks
        const char* stscene_src = R"(
scene "ClothHairTest" {
  version: 2
  entity "Banner" {
    pos: [-4, 4.5, -2]
    cloth: {
      cols: 10, rows: 14, width: 1.2, height: 2.0, bottom_width: 1.2,
      pin_mode: top_edge, wind_velocity: [4.2, 0.2, 0.8], wind_turbulence: 0.9,
      enable_self_collision: true, enable_tearing: false, use_gpu_compute: true
    }
  }
  entity "HeroHair" {
    pos: [0, 1.8, 0]
    hair: {
      guide_strand_count: 36, points_per_strand: 10, child_strands_per_guide: 4,
      spline_subdivisions: 2, strand_length: 0.62, root_color: [0.15, 0.06, 0.03],
      tip_color: [0.48, 0.22, 0.09], shift_deg: -7.0, has_head_capsule: true,
      has_shoulder_capsule: true, use_gpu_compute: true
    }
  }
}
)";
        auto parsed = scene::parse_stscene(stscene_src);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        STRATUM_EXPECT_TRUE(scene::validate_scene(*parsed).has_value());
        STRATUM_EXPECT_EQ(parsed->entities.size(), 2u);
        STRATUM_EXPECT_TRUE(parsed->entities[0].cloth.has_value());
        STRATUM_EXPECT_TRUE(parsed->entities[1].hair.has_value());

        const std::string formatted = scene::format_stscene(*parsed);
        auto reparsed = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        STRATUM_EXPECT_TRUE(*reparsed == *parsed);

        const scene::JsonValue jv = scene::scene_to_json(*parsed);
        auto from_j = scene::scene_from_json(jv);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        STRATUM_EXPECT_TRUE(*from_j == *parsed);

        // 3. SaveGame binary (.stsave) & JSON (.stsave.json) exact cloth/hair state roundtrip
        ecs::World world;
        const ecs::Entity e_cloth = world.create_entity();
        world.add_component(e_cloth, ecs::PersistentIdComponent{101u, 202u});
        world.add_component(e_cloth, ecs::TransformComponent{.position = {1.5f, 3.0f, -2.0f}, .dirty = true});
        ecs::ClothComponent ccomp{};
        ccomp.cols = cd.cols; ccomp.rows = cd.rows; ccomp.wind_velocity = cd.wind_velocity; ccomp.wind_turbulence = cd.wind_turbulence;
        ccomp.cloth_sim = std::make_shared<ClothSim>(c1);
        world.add_component(e_cloth, ccomp);

        const ecs::Entity e_hair = world.create_entity();
        world.add_component(e_hair, ecs::PersistentIdComponent{303u, 404u});
        world.add_component(e_hair, ecs::TransformComponent{.position = {1.5f, 3.0f, -2.0f}, .dirty = true});
        ecs::HairComponent hcomp{};
        hcomp.guide_strand_count = hd.guide_strand_count; hcomp.points_per_strand = hd.points_per_strand;
        hcomp.hair_sim = std::make_shared<HairSim>(h1);
        world.add_component(e_hair, hcomp);

        scene::SaveCaptureContext sctx{};
        sctx.scene_uri = "ClothHairTest";
        scene::SaveCaptureHooks chooks{};
        chooks.capture_cloth_state = [&](ecs::Entity e, scene::SaveClothState& io) {
            const auto* cc = world.get<ecs::ClothComponent>(e);
            const ClothSim* s = cc ? get_cloth_sim(*cc) : nullptr;
            if (!s) return;
            const ClothSimSnapshot snap = s->capture_snapshot();
            io.sim_time = snap.sim_time; io.step_count = snap.step_count;
            io.positions = snap.positions; io.prev_positions = snap.prev_positions;
            io.velocities = snap.velocities; io.inv_masses = snap.inv_masses;
            io.stretch_active = snap.stretch_active; io.bend_active = snap.bend_active;
            io.tri_torn = snap.tri_torn;
        };
        chooks.capture_hair_state = [&](ecs::Entity e, scene::SaveHairState& io) {
            const auto* hc = world.get<ecs::HairComponent>(e);
            const HairSim* s = hc ? get_hair_sim(*hc) : nullptr;
            if (!s) return;
            const HairSimSnapshot snap = s->capture_snapshot();
            io.sim_time = snap.sim_time; io.step_count = snap.step_count;
            io.positions = snap.positions; io.prev_positions = snap.prev_positions;
            io.prev_frame_positions = snap.prev_frame_positions; io.velocities = snap.velocities;
        };

        auto captured = scene::capture_save_state(world, sctx, chooks);
        STRATUM_EXPECT_TRUE(captured.has_value());

        auto bin_bytes = scene::serialize_save_binary(*captured);
        STRATUM_EXPECT_TRUE(bin_bytes.has_value());
        auto from_bin = scene::deserialize_save_binary(*bin_bytes);
        STRATUM_EXPECT_TRUE(from_bin.has_value());
        STRATUM_EXPECT_TRUE(*from_bin == *captured);

        auto json_str = scene::serialize_save_json(*captured);
        STRATUM_EXPECT_TRUE(json_str.has_value());
        auto from_json = scene::deserialize_save_json(*json_str);
        STRATUM_EXPECT_TRUE(from_json.has_value());
        STRATUM_EXPECT_TRUE(*from_json == *captured);

        // Restore into fresh ClothSim/HairSim, step 30 more frames, verify bit-exact match with uninterrupted c1/h1!
        ClothSim c_restored;
        HairSim h_restored;
        c_restored.init_grid(cd, wm);
        h_restored.init_scalp_cap(hd, wm);
        for (const auto& se : from_bin->entities) {
            if (se.cloth) {
                ClothSimSnapshot cs{};
                cs.positions = se.cloth->positions; cs.prev_positions = se.cloth->prev_positions;
                cs.velocities = se.cloth->velocities; cs.inv_masses = se.cloth->inv_masses;
                cs.stretch_active = se.cloth->stretch_active; cs.bend_active = se.cloth->bend_active;
                cs.tri_torn = se.cloth->tri_torn; cs.sim_time = se.cloth->sim_time; cs.step_count = se.cloth->step_count;
                STRATUM_EXPECT_TRUE(c_restored.restore_snapshot(cs));
            }
            if (se.hair) {
                HairSimSnapshot hs{};
                hs.positions = se.hair->positions; hs.prev_positions = se.hair->prev_positions;
                hs.prev_frame_positions = se.hair->prev_frame_positions; hs.velocities = se.hair->velocities;
                hs.sim_time = se.hair->sim_time; hs.step_count = se.hair->step_count;
                STRATUM_EXPECT_TRUE(h_restored.restore_snapshot(hs));
            }
        }
        STRATUM_EXPECT_EQ(c_restored.compute_state_hash(), c1.compute_state_hash());
        STRATUM_EXPECT_EQ(h_restored.compute_state_hash(), h1.compute_state_hash());

        for (uint32_t f = 0u; f < 30u; ++f) {
            c1.step(1.0f / 60.0f, {&col, 1});
            c_restored.step(1.0f / 60.0f, {&col, 1});
            h1.step(1.0f / 60.0f, wm, {&col, 1});
            h_restored.step(1.0f / 60.0f, wm, {&col, 1});
        }
        STRATUM_EXPECT_EQ(c_restored.compute_state_hash(), c1.compute_state_hash());
        STRATUM_EXPECT_EQ(h_restored.compute_state_hash(), h1.compute_state_hash());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cloth_shear_compliance_tearing_mesh_collapse_and_bone_pin_cold_save_reload) {
    {
        // 1. Verify shear edges are tagged `is_shear=1` with `desc.shear_compliance`
        ClothSim s_stiff, s_soft;
        ClothSimDesc d_stiff{};
        d_stiff.cols = 6u;
        d_stiff.rows = 6u;
        d_stiff.width = 1.2f;
        d_stiff.height = 1.2f;
        d_stiff.pin_mode = ClothPinMode::TopCorners;
        d_stiff.stretch_compliance = 1e-5f;
        d_stiff.shear_compliance = 1e-5f;
        d_stiff.bend_compliance = 1e-3f;
        d_stiff.wind_velocity = {6.0f, 0.0f, 0.0f};
        d_stiff.wind_turbulence = 0.0f;

        ClothSimDesc d_soft = d_stiff;
        d_soft.shear_compliance = 5e-2f;

        s_stiff.init_grid(d_stiff, Mat4::translate(Vec3(0.0f, 3.0f, 0.0f)));
        s_soft.init_grid(d_soft, Mat4::translate(Vec3(0.0f, 3.0f, 0.0f)));

        uint32_t shear_cnt = 0u;
        uint32_t struct_cnt = 0u;
        for (const auto& sc : s_soft.stretch_constraints()) {
            if (sc.is_shear != 0u) {
                ++shear_cnt;
                STRATUM_EXPECT_TRUE(std::abs(sc.compliance - d_soft.shear_compliance) < 1e-6f);
            } else {
                ++struct_cnt;
                STRATUM_EXPECT_TRUE(std::abs(sc.compliance - d_soft.stretch_compliance) < 1e-6f);
            }
        }
        STRATUM_EXPECT_EQ(shear_cnt, d_soft.cols * d_soft.rows);
        STRATUM_EXPECT_TRUE(struct_cnt > 0u);

        // 2. Verify live tearing render mesh uses 6*T vertices & collapses torn triangles to zero area
        ClothSim tear_sim;
        ClothSimDesc td{};
        td.cols = 4u;
        td.rows = 4u;
        td.width = 1.0f;
        td.height = 1.0f;
        td.pin_mode = ClothPinMode::TopEdge;
        td.enable_tearing = true;
        td.tear_strain_threshold = 1.20f;
        td.stretch_compliance = 1e-3f;
        td.wind_velocity = {0.0f, 0.0f, 0.0f};
        td.wind_turbulence = 0.0f;
        tear_sim.init_grid(td, Mat4::translate(Vec3(0.0f, 2.0f, 0.0f)));
        STRATUM_EXPECT_EQ(tear_sim.render_vertex_count(), tear_sim.triangle_count() * 6u);
        for (uint32_t c = 0u; c <= td.cols; ++c) {
            const uint32_t bot = td.rows * (td.cols + 1u) + c;
            const Float3 p = tear_sim.positions()[bot];
            tear_sim.set_pin(bot, true, Float3{p.x, p.y - 1.5f, p.z});
        }
        for (uint32_t f = 0u; f < 10u; ++f) {
            tear_sim.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(tear_sim.stats().torn_triangle_count > 0u);
        const assets::MeshData torn_mesh = tear_sim.build_render_mesh_data(Mat4::identity());
        STRATUM_EXPECT_EQ(torn_mesh.vertices.size(), static_cast<size_t>(tear_sim.triangle_count()) * 6u);
        uint32_t collapsed_tris = 0u;
        for (uint32_t t = 0u; t < tear_sim.triangle_count(); ++t) {
            if (tear_sim.triangles()[t].torn != 0u) {
                const auto& v0 = torn_mesh.vertices[static_cast<size_t>(t) * 6u + 0u];
                const auto& v1 = torn_mesh.vertices[static_cast<size_t>(t) * 6u + 1u];
                const auto& v2 = torn_mesh.vertices[static_cast<size_t>(t) * 6u + 2u];
                STRATUM_EXPECT_TRUE(v0.pos[0] == v1.pos[0] && v1.pos[0] == v2.pos[0] &&
                                    v0.pos[1] == v1.pos[1] && v1.pos[1] == v2.pos[1] &&
                                    v0.pos[2] == v1.pos[2] && v1.pos[2] == v2.pos[2]);
                ++collapsed_tris;
            }
        }
        STRATUM_EXPECT_EQ(collapsed_tris, tear_sim.stats().torn_triangle_count);

        // 3. Cold save/reload of a bone-pinned cloth into a brand-new World & fresh ClothSim
        //    must preserve bone_pins, positions, velocities, sim_time, step_count, and step bit-exact!
        auto build_bone_world = [](ecs::World& w, ecs::Entity& out_rig, ecs::Entity& out_cape) {
            out_rig = w.create_entity();
            ecs::NameComponent rnc{}; rnc.set_name("HeroRig");
            w.add_component(out_rig, rnc);
            w.add_component(out_rig, ecs::PersistentIdComponent{7001u, 1u});
            w.add_component(out_rig, ecs::TransformComponent{.position = {0.0f, 1.0f, 0.0f}, .dirty = true});

            out_cape = w.create_entity();
            ecs::NameComponent cnc{}; cnc.set_name("HeroCape");
            w.add_component(out_cape, cnc);
            w.add_component(out_cape, ecs::PersistentIdComponent{7002u, 2u});
            w.add_component(out_cape, ecs::TransformComponent{.position = {0.0f, 1.5f, -0.2f}, .dirty = true});
            ecs::ClothComponent cape{};
            cape.cols = 6u;
            cape.rows = 8u;
            cape.width = 0.8f;
            cape.bottom_width = 1.2f;
            cape.height = 1.2f;
            cape.pin_mode = 3u;
            cape.skeleton_entity_name = "HeroRig";
            cape.attach_bone_name = "Spine";
            cape.attach_offset = {0.0f, 0.4f, -0.2f};
            cape.wind_velocity = {2.5f, 0.1f, -1.2f};
            cape.wind_turbulence = 0.6f;
            w.add_component(out_cape, cape);
            ecs::propagate_transforms(w);
        };

        float bone_phase = 0.0f;
        auto make_bone_lookup = [&](ecs::Entity rig_e) -> BoneMatrixLookupFn {
            return [rig_e, &bone_phase](ecs::Entity sk, std::vector<Mat4>& out_m) -> bool {
                if (sk != rig_e) return false;
                out_m.assign(4u, Mat4::identity());
                out_m[2] = Mat4::translate(Vec3(0.45f * std::sin(bone_phase), 1.35f, 0.25f * std::cos(bone_phase)));
                return true;
            };
        };
        BoneIndexLookupFn bone_idx_fn = [](ecs::Entity, std::string_view name) -> int32_t {
            return (name == "Spine") ? 2 : -1;
        };

        ecs::World orig_world;
        ecs::Entity orig_rig{}, orig_cape{};
        build_bone_world(orig_world, orig_rig, orig_cape);
        auto orig_bl = make_bone_lookup(orig_rig);

        for (uint32_t f = 0u; f < 20u; ++f) {
            bone_phase = static_cast<float>(f) * 0.12f;
            step_world_cloth(orig_world, nullptr, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), orig_bl, bone_idx_fn);
        }
        const ClothSim* orig_sim = get_cloth_sim(*orig_world.get<ecs::ClothComponent>(orig_cape));
        STRATUM_EXPECT_TRUE(orig_sim != nullptr);
        STRATUM_EXPECT_EQ(orig_sim->step_count(), 20u);
        STRATUM_EXPECT_EQ(orig_sim->bone_pins().size(), 7u); // cols + 1 = 7 collar vertices
        const uint64_t hash_at_save = orig_sim->compute_state_hash();

        // Capture save with bone_pins -> roundtrip through BOTH binary & JSON codecs
        scene::SaveCaptureContext sctx{};
        sctx.scene_uri = "BonePinSaveTest";
        scene::SaveCaptureHooks chooks{};
        chooks.capture_cloth_state = [&](ecs::Entity e, scene::SaveClothState& io) {
            const auto* cc = orig_world.get<ecs::ClothComponent>(e);
            const ClothSim* s = cc ? get_cloth_sim(*cc) : nullptr;
            if (!s) return;
            const ClothSimSnapshot snap = s->capture_snapshot();
            io.sim_time = snap.sim_time; io.step_count = snap.step_count;
            io.torn_edge_count = snap.torn_edge_count; io.torn_triangle_count = snap.torn_triangle_count;
            io.positions = snap.positions; io.prev_positions = snap.prev_positions;
            io.velocities = snap.velocities; io.inv_masses = snap.inv_masses;
            io.stretch_active = snap.stretch_active; io.bend_active = snap.bend_active;
            io.tri_torn = snap.tri_torn;
            io.bone_pins.clear();
            for (const ClothBonePin& bp : snap.bone_pins) {
                io.bone_pins.push_back(scene::SaveClothBonePin{bp.vertex_index, bp.bone_index, bp.local_offset});
            }
        };
        auto captured = scene::capture_save_state(orig_world, sctx, chooks);
        STRATUM_EXPECT_TRUE(captured.has_value());
        auto bin = scene::serialize_save_binary(*captured);
        STRATUM_EXPECT_TRUE(bin.has_value());
        auto dec_bin = scene::deserialize_save_binary(*bin);
        STRATUM_EXPECT_TRUE(dec_bin.has_value());
        STRATUM_EXPECT_TRUE(*dec_bin == *captured);
        auto jstr = scene::serialize_save_json(*captured);
        STRATUM_EXPECT_TRUE(jstr.has_value());
        auto dec_json = scene::deserialize_save_json(*jstr);
        STRATUM_EXPECT_TRUE(dec_json.has_value());
        STRATUM_EXPECT_TRUE(*dec_json == *captured);

        // Cold restore into a brand-new World with a fresh ClothSim (NO shared pointers!)
        ecs::World cold_world;
        ecs::Entity cold_rig{}, cold_cape{};
        build_bone_world(cold_world, cold_rig, cold_cape);
        auto cold_bl = make_bone_lookup(cold_rig);

        for (const auto& se : dec_bin->entities) {
            if (se.cloth) {
                auto* cc = cold_world.get<ecs::ClothComponent>(cold_cape);
                const Mat4 wm = cold_world.get<ecs::TransformComponent>(cold_cape)->world_matrix;
                ClothSim& fresh_sim = ensure_cloth_sim(*cc, wm);
                ClothSimSnapshot snap{};
                snap.positions = se.cloth->positions; snap.prev_positions = se.cloth->prev_positions;
                snap.velocities = se.cloth->velocities; snap.inv_masses = se.cloth->inv_masses;
                snap.stretch_active = se.cloth->stretch_active; snap.bend_active = se.cloth->bend_active;
                snap.tri_torn = se.cloth->tri_torn;
                for (const auto& bp : se.cloth->bone_pins) {
                    snap.bone_pins.push_back(ClothBonePin{bp.vertex_index, bp.bone_index, bp.local_offset});
                }
                snap.sim_time = se.cloth->sim_time; snap.step_count = se.cloth->step_count;
                snap.torn_edge_count = se.cloth->torn_edge_count; snap.torn_triangle_count = se.cloth->torn_triangle_count;
                STRATUM_EXPECT_TRUE(fresh_sim.restore_snapshot(snap));
            }
        }

        const ClothSim* cold_sim = get_cloth_sim(*cold_world.get<ecs::ClothComponent>(cold_cape));
        STRATUM_EXPECT_TRUE(cold_sim != nullptr);
        STRATUM_EXPECT_EQ(cold_sim->bone_pins().size(), 7u);
        STRATUM_EXPECT_EQ(cold_sim->compute_state_hash(), hash_at_save);

        // Step BOTH original and cold-restored worlds 25 more ticks with moving bone -> must stay bit-exact!
        for (uint32_t f = 20u; f < 45u; ++f) {
            bone_phase = static_cast<float>(f) * 0.12f;
            step_world_cloth(orig_world, nullptr, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), orig_bl, bone_idx_fn);
            step_world_cloth(cold_world, nullptr, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), cold_bl, bone_idx_fn);
        }
        STRATUM_EXPECT_EQ(cold_sim->step_count(), orig_sim->step_count());
        STRATUM_EXPECT_EQ(cold_sim->compute_state_hash(), orig_sim->compute_state_hash());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak in test_cloth_hair_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
