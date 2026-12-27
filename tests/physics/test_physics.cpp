#include "stratum/core/memory.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/bvh.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <vector>

using namespace stratum;
using namespace stratum::ecs;
using namespace stratum::physics;

STRATUM_TEST(physics_dynamic_bvh_recall_balance_and_raycast) {
    {
        DynamicBvh bvh(0.08f);
        STRATUM_EXPECT_NEAR(bvh.fat_margin(), 0.08f, 1e-6f);

        Xoroshiro128Plus rng(0xDEADBEEFCAFE1234ULL);
        constexpr uint32_t kCount = 512;
        std::vector<AABB> boxes(kCount);
        std::vector<int32_t> nodes(kCount);

        for (uint32_t i = 0; i < kCount; ++i) {
            const Vec3 c(rng.range_f32(-50.0f, 50.0f),
                         rng.range_f32(-50.0f, 50.0f),
                         rng.range_f32(-50.0f, 50.0f));
            const Vec3 e(rng.range_f32(0.2f, 2.0f),
                         rng.range_f32(0.2f, 2.0f),
                         rng.range_f32(0.2f, 2.0f));
            boxes[i] = AABB{c - e, c + e};
            nodes[i] = bvh.insert(i, boxes[i]);
            STRATUM_EXPECT_TRUE(bvh.is_valid_node(nodes[i]));
            STRATUM_EXPECT_EQ(bvh.get_user_id(nodes[i]), i);
        }

        STRATUM_EXPECT_EQ(bvh.leaf_count(), kCount);
        // AVL-balanced binary tree of 512 leaves should have height well below 2*log2(512)=18
        STRATUM_EXPECT_TRUE(bvh.height() <= 18);
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Physics).current_bytes > 0);

        // Fat AABB margin check
        const AABB& fat0 = bvh.get_fat_aabb(nodes[0]);
        STRATUM_EXPECT_NEAR(fat0.min.x, boxes[0].min.x - 0.08f, 1e-5f);
        STRATUM_EXPECT_NEAR(fat0.max.y, boxes[0].max.y + 0.08f, 1e-5f);

        // Small jitter inside fat AABB must NOT trigger reinsertion
        AABB jitter = boxes[0];
        jitter.min += Vec3(0.02f);
        jitter.max += Vec3(0.02f);
        STRATUM_EXPECT_FALSE(bvh.update(nodes[0], jitter, Vec3(0.02f)));

        // Large move outside fat AABB MUST update
        AABB moved = boxes[0];
        moved.min += Vec3(5.0f, 0.0f, 0.0f);
        moved.max += Vec3(5.0f, 0.0f, 0.0f);
        boxes[0] = moved;
        STRATUM_EXPECT_TRUE(bvh.update(nodes[0], moved, Vec3(5.0f, 0.0f, 0.0f)));

        // Verify 100% recall against brute-force AABB queries
        for (int q = 0; q < 32; ++q) {
            const Vec3 qc(rng.range_f32(-40.0f, 40.0f),
                          rng.range_f32(-40.0f, 40.0f),
                          rng.range_f32(-40.0f, 40.0f));
            const Vec3 qe(6.0f, 6.0f, 6.0f);
            const AABB query{qc - qe, qc + qe};

            std::vector<uint32_t> bvh_hits;
            bvh.query_aabb(query, bvh_hits);
            std::unordered_set<uint32_t> hit_set(bvh_hits.begin(), bvh_hits.end());

            for (uint32_t i = 0; i < kCount; ++i) {
                if (boxes[i].intersects(query)) {
                    STRATUM_EXPECT_TRUE(hit_set.contains(i));
                }
            }
        }

        // Remove half the nodes and verify recall + raycast
        for (uint32_t i = 0; i < kCount; i += 2) {
            bvh.remove(nodes[i]);
            STRATUM_EXPECT_FALSE(bvh.is_valid_node(nodes[i]));
        }
        STRATUM_EXPECT_EQ(bvh.leaf_count(), kCount / 2);

        const uint32_t target_id = 1;
        const Vec3 tc = boxes[target_id].center();
        bool saw_target = false;
        bvh.raycast(tc + Vec3(0.0f, 20.0f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 40.0f,
                    [&](uint32_t uid, float max_t) -> float {
                        if (uid == target_id) {
                            saw_target = true;
                        }
                        return max_t;
                    });
        STRATUM_EXPECT_TRUE(saw_target);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_narrowphase_analytic_and_gjk_epa_accuracy) {
    // 1. Sphere - Sphere
    {
        const ColliderShape s1 = ColliderShape::sphere(1.0f);
        const ColliderShape s2 = ColliderShape::sphere(0.5f);
        ContactManifold m{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(s1, Vec3(0, 0, 0), Quat::identity(),
                                                     s2, Vec3(1.2f, 0, 0), Quat::identity(), m));
        STRATUM_EXPECT_EQ(m.point_count, 1u);
        STRATUM_EXPECT_NEAR(m.normal.x, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.3f, 1e-4f);

        STRATUM_EXPECT_FALSE(compute_contact_manifold(s1, Vec3(0, 0, 0), Quat::identity(),
                                                      s2, Vec3(2.0f, 0, 0), Quat::identity(), m));
    }

    // 2. Sphere - Box (outside & inside)
    {
        const ColliderShape sph = ColliderShape::sphere(0.5f);
        const ColliderShape bx = ColliderShape::box(Vec3(1.0f, 1.0f, 1.0f));
        ContactManifold m{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(sph, Vec3(0, 1.3f, 0), Quat::identity(),
                                                     bx, Vec3(0, 0, 0), Quat::identity(), m));
        STRATUM_EXPECT_NEAR(m.normal.y, -1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.2f, 1e-4f);

        // Deep inside box
        STRATUM_EXPECT_TRUE(compute_contact_manifold(sph, Vec3(0, 0.8f, 0), Quat::identity(),
                                                     bx, Vec3(0, 0, 0), Quat::identity(), m));
        STRATUM_EXPECT_NEAR(m.normal.y, -1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.7f, 1e-4f);
    }

    // 3. Sphere - Plane, Box - Plane (4-point), Capsule - Plane
    {
        const ColliderShape plane = ColliderShape::plane(Vec3(0, 1, 0), 0.0f);
        ContactManifold m{};

        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            ColliderShape::sphere(0.5f), Vec3(0, 0.3f, 0), Quat::identity(),
            plane, Vec3::zero(), Quat::identity(), m));
        STRATUM_EXPECT_NEAR(m.normal.y, -1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.2f, 1e-4f);

        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f)), Vec3(0, 0.45f, 0), Quat::identity(),
            plane, Vec3::zero(), Quat::identity(), m));
        STRATUM_EXPECT_EQ(m.point_count, 4u);
        STRATUM_EXPECT_NEAR(m.normal.y, -1.0f, 1e-4f);
        for (uint32_t i = 0; i < m.point_count; ++i) {
            STRATUM_EXPECT_NEAR(m.points[i].penetration, 0.05f, 1e-4f);
        }

        // Horizontal capsule on plane -> 2 contacts
        const Quat horiz = Quat::from_axis_angle(Vec3::unit_z(), kHalfPi);
        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            ColliderShape::capsule(0.25f, 0.5f), Vec3(0, 0.2f, 0), horiz,
            plane, Vec3::zero(), Quat::identity(), m));
        STRATUM_EXPECT_EQ(m.point_count, 2u);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.05f, 1e-4f);
        STRATUM_EXPECT_NEAR(m.points[1].penetration, 0.05f, 1e-4f);
    }

    // 4. Box - Box clipped 4-point manifold
    {
        const ColliderShape b1 = ColliderShape::box(Vec3(1.0f, 0.5f, 1.0f));
        const ColliderShape b2 = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        ContactManifold m{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            b1, Vec3(0, 0, 0), Quat::identity(),
            b2, Vec3(0, 0.9f, 0), Quat::from_axis_angle(Vec3::unit_y(), 0.4f), m));
        STRATUM_EXPECT_EQ(m.point_count, 4u);
        STRATUM_EXPECT_NEAR(m.normal.y, 1.0f, 1e-4f);
        for (uint32_t i = 0; i < 4; ++i) {
            STRATUM_EXPECT_NEAR(m.points[i].penetration, 0.1f, 1e-4f);
        }
    }

    // 5. General GJK + EPA accuracy across Sphere, Box, Capsule
    {
        const ColliderShape cap = ColliderShape::capsule(0.4f, 0.6f);
        const ColliderShape sph = ColliderShape::sphere(0.5f);
        const ColliderShape bx = ColliderShape::box(Vec3(0.8f, 0.8f, 0.8f));
        ContactManifold m{};

        // Capsule (total half-height along Y = 1.0) vs Sphere directly above top cap
        // Cap top sphere center at (0, 0.6, 0) with r=0.4 -> top surface at y=1.0
        // Sphere at (0, 1.35, 0) with r=0.5 -> bottom surface at y=0.85 -> penetration = 0.15
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            cap, Vec3(0, 0, 0), Quat::identity(),
            sph, Vec3(0, 1.35f, 0), Quat::identity(), m));
        STRATUM_EXPECT_NEAR(m.normal.y, 1.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.15f, 2e-3f);

        // Capsule vs rotated Box overlapping by 0.2m along X
        const Quat rot45 = Quat::from_axis_angle(Vec3::unit_y(), kPi * 0.25f);
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            bx, Vec3(0, 0, 0), Quat::identity(),
            cap, Vec3(1.0f, 0, 0), Quat::identity(), m));
        // Box extends to x=0.8, capsule reaches x=1.0-0.4=0.6 -> penetration = 0.2
        STRATUM_EXPECT_NEAR(m.normal.x, 1.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.2f, 2e-3f);

        // Separated capsule vs rotated box
        STRATUM_EXPECT_FALSE(collide_gjk_epa(
            bx, Vec3(0, 0, 0), rot45,
            cap, Vec3(2.5f, 0, 0), Quat::identity(), m));

        // Box vs Box via GJK/EPA directly (verifies degenerate simplex expansion too)
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            bx, Vec3(0, 0, 0), Quat::identity(),
            bx, Vec3(0, 1.45f, 0), Quat::identity(), m));
        STRATUM_EXPECT_NEAR(m.normal.y, 1.0f, 1e-2f);
        STRATUM_EXPECT_NEAR(m.points[0].penetration, 0.15f, 2e-3f);

        // Analytic Capsule-Sphere, Capsule-Capsule, Capsule-Box parity vs GJK/EPA
        ContactManifold ma{}, mg{};
        const Quat cap_tilt = Quat::from_euler_xyz(0.35f, 0.5f, -0.25f);
        const Quat box_tilt = Quat::from_euler_xyz(-0.2f, 0.4f, 0.15f);

        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            cap, Vec3(0, 0, 0), cap_tilt,
            sph, Vec3(0.4f, 0.6f, 0.2f), Quat::identity(), ma));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            cap, Vec3(0, 0, 0), cap_tilt,
            sph, Vec3(0.4f, 0.6f, 0.2f), Quat::identity(), mg));
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, mg.points[0].penetration, 2e-3f);
        STRATUM_EXPECT_NEAR(dot(ma.normal, mg.normal), 1.0f, 1e-2f);

        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            cap, Vec3(0, 0, 0), cap_tilt,
            cap, Vec3(0.65f, 0.2f, 0.1f), box_tilt, ma));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            cap, Vec3(0, 0, 0), cap_tilt,
            cap, Vec3(0.65f, 0.2f, 0.1f), box_tilt, mg));
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, mg.points[0].penetration, 2e-3f);
        STRATUM_EXPECT_NEAR(dot(ma.normal, mg.normal), 1.0f, 1e-2f);

        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            cap, Vec3(0.95f, 0.35f, 0.15f), cap_tilt,
            bx, Vec3(0, 0, 0), box_tilt, ma));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            cap, Vec3(0.95f, 0.35f, 0.15f), cap_tilt,
            bx, Vec3(0, 0, 0), box_tilt, mg));
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, mg.points[0].penetration, 2e-3f);
        STRATUM_EXPECT_NEAR(dot(ma.normal, mg.normal), 1.0f, 1e-2f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_static_planes_outside_bvh_and_multi_box_stacking) {
    {
        PhysicsWorld world;

        // Ground plane MUST live outside DynamicBvh
        BodyDesc ground{};
        ground.type = BodyType::Static;
        ground.collider = ColliderShape::plane(Vec3(0, 1, 0), 0.0f);
        uint32_t ground_h = world.create_body(ground);
        STRATUM_EXPECT_TRUE(world.is_valid_body(ground_h));
        STRATUM_EXPECT_EQ(world.bvh().leaf_count(), 0u);
        STRATUM_EXPECT_EQ(world.plane_count(), 1u);

        // Stack 5 unit boxes (1x1x1, half_extents = 0.5)
        constexpr int kStackSize = 5;
        std::vector<uint32_t> boxes;
        for (int i = 0; i < kStackSize; ++i) {
            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
            bd.position = Vec3(0.0f, 0.55f + static_cast<float>(i) * 1.02f, 0.0f);
            bd.mass = 2.0f;
            bd.restitution = 0.0f;
            bd.friction = 0.8f;
            boxes.push_back(world.create_body(bd));
        }

        STRATUM_EXPECT_EQ(world.bvh().leaf_count(), static_cast<size_t>(kStackSize));
        STRATUM_EXPECT_EQ(world.plane_count(), 1u);

        // Simulate 3.0 seconds (180 frames at 60 Hz)
        for (int frame = 0; frame < 180; ++frame) {
            world.step(1.0f / 60.0f);
        }

        // Verify stack height and lateral stability
        for (size_t i = 0; i < static_cast<size_t>(kStackSize); ++i) {
            const Vec3 p = world.body_position(boxes[i]);
            const float expected_y = 0.5f + static_cast<float>(i) * 1.0f;
            STRATUM_EXPECT_NEAR(p.y, expected_y, 0.03f);
            STRATUM_EXPECT_NEAR(p.x, 0.0f, 0.02f);
            STRATUM_EXPECT_NEAR(p.z, 0.0f, 0.02f);
            STRATUM_EXPECT_TRUE(world.is_sleeping(boxes[i]));
        }

        const PhysicsStats st = world.stats();
        STRATUM_EXPECT_EQ(st.body_count, static_cast<uint32_t>(kStackSize + 1));
        STRATUM_EXPECT_EQ(st.sleeping_count, static_cast<uint32_t>(kStackSize));
        STRATUM_EXPECT_EQ(st.awake_count, 0u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_sleeping_wakeup_on_support_move_remove_and_impulse) {
    {
        PhysicsWorld world;

        BodyDesc ground{};
        ground.type = BodyType::Static;
        ground.collider = ColliderShape::plane(Vec3(0, 1, 0), 0.0f);
        uint32_t ground_h = world.create_body(ground);

        // Supporting static platform box at y = 0.5 (top at y = 1.0)
        BodyDesc plat{};
        plat.type = BodyType::Static;
        plat.collider = ColliderShape::box(Vec3(2.0f, 0.5f, 2.0f));
        plat.position = Vec3(0.0f, 0.5f, 0.0f);
        uint32_t plat_h = world.create_body(plat);

        // Two stacked dynamic boxes on top of platform
        BodyDesc bdesc{};
        bdesc.type = BodyType::Dynamic;
        bdesc.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        bdesc.mass = 1.0f;
        bdesc.restitution = 0.0f;
        bdesc.position = Vec3(0.0f, 1.5f, 0.0f);
        uint32_t b1 = world.create_body(bdesc);
        bdesc.position = Vec3(0.0f, 2.5f, 0.0f);
        uint32_t b2 = world.create_body(bdesc);

        // Let them settle to sleep (>= 0.5s calm)
        for (int i = 0; i < 90; ++i) {
            world.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_sleeping(b1));
        STRATUM_EXPECT_TRUE(world.is_sleeping(b2));

        // 1. Move supporting platform away -> BOTH stacked boxes must wake and fall to ground!
        world.set_body_transform(plat_h, Vec3(20.0f, 0.5f, 0.0f), Quat::identity());
        STRATUM_EXPECT_FALSE(world.is_sleeping(b1));
        STRATUM_EXPECT_FALSE(world.is_sleeping(b2));

        for (int i = 0; i < 150; ++i) {
            world.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_NEAR(world.body_position(b1).y, 0.5f, 0.03f);
        STRATUM_EXPECT_NEAR(world.body_position(b2).y, 1.5f, 0.03f);
        STRATUM_EXPECT_TRUE(world.is_sleeping(b1));
        STRATUM_EXPECT_TRUE(world.is_sleeping(b2));

        // Put platform back under ground-level? No, destroy plat_h cleanly and test wake by impulse
        world.destroy_body(plat_h);
        world.apply_impulse(b1, Vec3(0.0f, 0.1f, 0.0f));
        STRATUM_EXPECT_FALSE(world.is_sleeping(b1));
        for (int i = 0; i < 90; ++i) {
            world.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_sleeping(b1));
        STRATUM_EXPECT_TRUE(world.is_sleeping(b2));

        // 2. Wake on collision with incoming sphere
        BodyDesc proj{};
        proj.type = BodyType::Dynamic;
        proj.collider = ColliderShape::sphere(0.4f);
        proj.position = Vec3(-3.0f, 1.5f, 0.0f);
        proj.linear_velocity = Vec3(12.0f, 0.0f, 0.0f);
        proj.mass = 2.0f;
        uint32_t proj_h = world.create_body(proj);
        (void)proj_h;

        bool woke_b2 = false;
        for (int i = 0; i < 60; ++i) {
            world.step(1.0f / 60.0f);
            if (!world.is_sleeping(b2)) {
                woke_b2 = true;
                break;
            }
        }
        STRATUM_EXPECT_TRUE(woke_b2);

        // 3. Test plane support removal wakeup
        for (int i = 0; i < 180; ++i) {
            world.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_sleeping(b1));
        const float y_before = world.body_position(b1).y;
        world.destroy_body(ground_h);
        STRATUM_EXPECT_FALSE(world.is_sleeping(b1));
        for (int i = 0; i < 20; ++i) {
            world.step(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.body_position(b1).y < y_before - 0.1f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_inertia_friction_restitution_and_raycast) {
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        BodyDesc ground{};
        ground.type = BodyType::Static;
        ground.collider = ColliderShape::plane(Vec3(0, 1, 0), 0.0f);
        ground.restitution = 0.8f;
        ground.friction = 0.5f;
        uint32_t ground_h = world.create_body(ground);

        // Bouncy sphere dropped from y = 4.0
        BodyDesc ball{};
        ball.type = BodyType::Dynamic;
        ball.collider = ColliderShape::sphere(0.5f);
        ball.position = Vec3(0.0f, 4.0f, 0.0f);
        ball.restitution = 0.8f;
        uint32_t ball_h = world.create_body(ball);

        float min_y = 4.0f;
        float max_y_after_bounce = 0.0f;
        bool bounced = false;
        for (int i = 0; i < 120; ++i) {
            world.step(1.0f / 60.0f);
            const float y = world.body_position(ball_h).y;
            min_y = std::min(min_y, y);
            if (world.body_linear_velocity(ball_h).y > 1.0f) {
                bounced = true;
            }
            if (bounced) {
                max_y_after_bounce = std::max(max_y_after_bounce, y);
            }
        }
        STRATUM_EXPECT_TRUE(bounced);
        STRATUM_EXPECT_TRUE(min_y >= 0.4f);
        STRATUM_EXPECT_TRUE(max_y_after_bounce > 1.8f);

        // Off-center impulse induces rotation via world-space inertia tensor R * I^-1 * R^T
        BodyDesc rot_box{};
        rot_box.type = BodyType::Dynamic;
        rot_box.collider = ColliderShape::box(Vec3(1.0f, 0.25f, 0.5f));
        rot_box.position = Vec3(10.0f, 5.0f, 0.0f);
        rot_box.rotation = Quat::from_axis_angle(Vec3::unit_y(), kPi * 0.25f);
        rot_box.mass = 2.0f;
        uint32_t rb_h = world.create_body(rot_box);
        world.apply_impulse_at_point(rb_h, Vec3(0, 4.0f, 0), Vec3(10.5f, 5.0f, 0.5f));
        STRATUM_EXPECT_TRUE(length(world.body_angular_velocity(rb_h)) > 0.5f);

        // Raycasting against Sphere, Rotated Box, Capsule, and Plane
        BodyDesc cap{};
        cap.type = BodyType::Static;
        cap.collider = ColliderShape::capsule(0.5f, 1.0f);
        cap.position = Vec3(-6.0f, 1.5f, 0.0f);
        uint32_t cap_h = world.create_body(cap);

        RaycastHit hit_cap = world.raycast(Vec3(-6.0f, 1.5f, 5.0f), Vec3(0, 0, -1), 20.0f);
        STRATUM_EXPECT_TRUE(hit_cap.hit);
        STRATUM_EXPECT_EQ(hit_cap.body_handle, cap_h);
        STRATUM_EXPECT_NEAR(hit_cap.distance, 4.5f, 1e-3f);
        STRATUM_EXPECT_NEAR(hit_cap.normal.z, 1.0f, 1e-3f);

        RaycastHit hit_plane = world.raycast(Vec3(20.0f, 5.0f, 0.0f), Vec3(0, -1, 0), 20.0f);
        STRATUM_EXPECT_TRUE(hit_plane.hit);
        STRATUM_EXPECT_EQ(hit_plane.body_handle, ground_h);
        STRATUM_EXPECT_NEAR(hit_plane.distance, 5.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(hit_plane.normal.y, 1.0f, 1e-3f);

        RaycastHit miss = world.raycast(Vec3(20.0f, 5.0f, 0.0f), Vec3(0, 1, 0), 20.0f);
        STRATUM_EXPECT_FALSE(miss.hit);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_ecs_lifecycle_sync) {
    {
        ecs::World ecs_world;
        PhysicsWorld phys_world;

        // Ground plane entity
        Entity ground = ecs_world.create_entity();
        ecs_world.add_component<TransformComponent>(ground, TransformComponent{});
        RigidBodyDescComponent ground_rb{};
        ground_rb.type = BodyType::Static;
        ecs_world.add_component<RigidBodyDescComponent>(ground, ground_rb);
        ColliderDescComponent ground_col{};
        ground_col.shape = ShapeType::Plane;
        ground_col.plane_normal = Float3{0.0f, 1.0f, 0.0f};
        ground_col.plane_offset = 0.0f;
        ecs_world.add_component<ColliderDescComponent>(ground, ground_col);

        // Kinematic platform entity
        Entity kin = ecs_world.create_entity();
        TransformComponent kin_tf{};
        kin_tf.position = Float3{0.0f, 0.5f, 0.0f};
        ecs_world.add_component<TransformComponent>(kin, kin_tf);
        RigidBodyDescComponent kin_rb{};
        kin_rb.type = BodyType::Kinematic;
        ecs_world.add_component<RigidBodyDescComponent>(kin, kin_rb);
        ColliderDescComponent kin_col{};
        kin_col.shape = ShapeType::Box;
        kin_col.half_extents = Float3{1.5f, 0.5f, 1.5f};
        ecs_world.add_component<ColliderDescComponent>(kin, kin_col);

        // Dynamic box entity resting on kinematic platform
        Entity box = ecs_world.create_entity();
        TransformComponent box_tf{};
        box_tf.position = Float3{0.0f, 1.5f, 0.0f};
        ecs_world.add_component<TransformComponent>(box, box_tf);
        RigidBodyDescComponent box_rb{};
        box_rb.type = BodyType::Dynamic;
        box_rb.mass = 1.0f;
        box_rb.restitution = 0.0f;
        ecs_world.add_component<RigidBodyDescComponent>(box, box_rb);
        ColliderDescComponent box_col{};
        box_col.shape = ShapeType::Box;
        box_col.half_extents = Float3{0.5f, 0.5f, 0.5f};
        ecs_world.add_component<ColliderDescComponent>(box, box_col);

        phys_world.sync_from_ecs(ecs_world);

        const uint32_t box_handle = ecs_world.get<RigidBodyDescComponent>(box)->body_handle;
        STRATUM_EXPECT_NE(box_handle, UINT32_MAX);
        STRATUM_EXPECT_TRUE(phys_world.is_valid_body(box_handle));
        STRATUM_EXPECT_EQ(phys_world.stats().body_count, 3u);

        // Settle to sleep
        for (int i = 0; i < 60; ++i) {
            phys_world.sync_from_ecs(ecs_world);
            phys_world.step(1.0f / 60.0f);
            phys_world.sync_to_ecs(ecs_world);
        }
        STRATUM_EXPECT_TRUE(phys_world.is_sleeping(box_handle));

        // Move kinematic platform away via ECS TransformComponent -> wakes dynamic box
        ecs_world.get<TransformComponent>(kin)->position = Float3{10.0f, 0.5f, 0.0f};
        phys_world.sync_from_ecs(ecs_world);
        STRATUM_EXPECT_FALSE(phys_world.is_sleeping(box_handle));

        for (int i = 0; i < 90; ++i) {
            phys_world.sync_from_ecs(ecs_world);
            phys_world.step(1.0f / 60.0f);
            phys_world.sync_to_ecs(ecs_world);
        }
        STRATUM_EXPECT_NEAR(ecs_world.get<TransformComponent>(box)->position.y, 0.5f, 0.03f);
        STRATUM_EXPECT_TRUE(ecs_world.get<TransformComponent>(box)->dirty);

        // External velocity edit via ECS RigidBodyDescComponent
        ecs_world.get<RigidBodyDescComponent>(box)->linear_velocity = Float3{0.0f, 6.0f, 0.0f};
        phys_world.sync_from_ecs(ecs_world);
        STRATUM_EXPECT_FALSE(phys_world.is_sleeping(box_handle));
        phys_world.step(1.0f / 60.0f);
        phys_world.sync_to_ecs(ecs_world);
        STRATUM_EXPECT_TRUE(ecs_world.get<TransformComponent>(box)->position.y > 0.55f);

        // Destroy box entity in ECS -> PhysicsWorld cleans up stale body
        ecs_world.destroy_entity(box);
        phys_world.sync_from_ecs(ecs_world);
        STRATUM_EXPECT_FALSE(phys_world.is_valid_body(box_handle));
        STRATUM_EXPECT_EQ(phys_world.stats().body_count, 2u);

        // Remove RigidBodyDescComponent from kin -> PhysicsWorld cleans up stale body
        const uint32_t kin_handle = ecs_world.get<RigidBodyDescComponent>(kin)->body_handle;
        ecs_world.remove_component<RigidBodyDescComponent>(kin);
        phys_world.sync_from_ecs(ecs_world);
        STRATUM_EXPECT_FALSE(phys_world.is_valid_body(kin_handle));
        STRATUM_EXPECT_EQ(phys_world.stats().body_count, 1u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_capsule_dynamics_and_multi_body_stress) {
    {
        PhysicsWorld world;

        BodyDesc ground{};
        ground.type = BodyType::Static;
        ground.collider = ColliderShape::plane(Vec3(0, 1, 0), 0.0f);
        const uint32_t ground_h = world.create_body(ground);
        STRATUM_EXPECT_TRUE(world.is_valid_body(ground_h));

        // Horizontal capsule resting on a box
        BodyDesc base_box{};
        base_box.type = BodyType::Static;
        base_box.collider = ColliderShape::box(Vec3(2.0f, 0.5f, 2.0f));
        base_box.position = Vec3(0.0f, 0.5f, 0.0f);
        const uint32_t base_h = world.create_body(base_box);
        STRATUM_EXPECT_TRUE(world.is_valid_body(base_h));

        BodyDesc cap{};
        cap.type = BodyType::Dynamic;
        cap.collider = ColliderShape::capsule(0.25f, 0.5f);
        cap.position = Vec3(0.0f, 1.3f, 0.0f);
        cap.rotation = Quat::from_axis_angle(Vec3::unit_z(), kHalfPi);
        cap.restitution = 0.0f;
        cap.friction = 0.8f;
        uint32_t cap_h = world.create_body(cap);

        // Drop a grid of 125 mixed spheres & boxes
        std::vector<uint32_t> bodies;
        bodies.reserve(125);
        for (int ix = 0; ix < 5; ++ix) {
            for (int iy = 0; iy < 5; ++iy) {
                for (int iz = 0; iz < 5; ++iz) {
                    BodyDesc bd{};
                    bd.type = BodyType::Dynamic;
                    bd.collider = ((ix + iz) % 2 == 0)
                                      ? ColliderShape::box(Vec3(0.35f, 0.35f, 0.35f))
                                      : ColliderShape::sphere(0.35f);
                    bd.position = Vec3(6.0f + static_cast<float>(ix) * 1.1f,
                                       1.0f + static_cast<float>(iy) * 1.1f,
                                       static_cast<float>(iz) * 1.1f);
                    bd.restitution = 0.1f;
                    bd.friction = 0.6f;
                    bodies.push_back(world.create_body(bd));
                }
            }
        }

        for (int i = 0; i < 120; ++i) {
            world.step(1.0f / 60.0f);
        }

        const Vec3 cap_p = world.body_position(cap_h);
        STRATUM_EXPECT_NEAR(cap_p.y, 1.25f, 0.03f);
        STRATUM_EXPECT_TRUE(world.is_sleeping(cap_h));

        for (uint32_t h : bodies) {
            const Vec3 p = world.body_position(h);
            STRATUM_EXPECT_TRUE(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
            STRATUM_EXPECT_TRUE(p.y > 0.2f);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_framerate_independent_constant_force) {
    // Build deterministic variable/jittered frame delta sequence summing to exactly 1.0 s
    // (individual frames span ~3 ms to ~42 ms, well within spiral-of-death clamp).
    auto make_jittered_dts = []() -> std::vector<float> {
        Xoroshiro128Plus rng(0xF1CED57E9001ULL);
        std::vector<float> dts;
        double elapsed = 0.0;
        while (elapsed < 1.0 - 0.004) {
            const float raw = rng.range_f32(0.003f, 0.042f);
            const double remaining = 1.0 - elapsed;
            const float dt = static_cast<float>(std::min<double>(raw, remaining));
            dts.push_back(dt);
            elapsed += static_cast<double>(dt);
        }
        if (elapsed < 1.0) {
            dts.push_back(static_cast<float>(1.0 - elapsed));
        }
        return dts;
    };

    struct FrameSchedule {
        const char* label;
        std::vector<float> dts;
    };

    auto make_uniform_schedule = [](const char* label, uint32_t fps) -> FrameSchedule {
        FrameSchedule s{label, {}};
        s.dts.assign(fps, 1.0f / static_cast<float>(fps));
        return s;
    };

    const std::vector<FrameSchedule> schedules = {
        make_uniform_schedule("30fps", 30u),
        make_uniform_schedule("60fps", 60u),
        make_uniform_schedule("100fps", 100u),
        make_uniform_schedule("120fps", 120u),
        make_uniform_schedule("144fps", 144u),
        make_uniform_schedule("240fps", 240u),
        FrameSchedule{"jittered", make_jittered_dts()},
    };

    // Exact 60-step semi-implicit Euler reference for 1 kg body under 10 N for 1.0 s:
    // v = 60 * 10 * (1/60) = 10.0 m/s
    // x = sum_{k=1..60} (k * 10 / 60) * (1/60) = (60 * 61 / 2) * 10 / 3600 = 5.0833333 m
    constexpr float kExpectedVel = 10.0f;
    constexpr float kExpectedPos = (60.0f * 61.0f * 0.5f) * 10.0f * (1.0f / 3600.0f);

    // 1. Fixed-step callback pattern AND per-frame apply_force pattern across all rates
    for (int mode = 0; mode < 2; ++mode) {
        for (const FrameSchedule& sched : schedules) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::sphere(0.5f);
            bd.position = Vec3::zero();
            bd.mass = 1.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t body = world.create_body(bd);

            uint32_t total_substeps = 0;
            for (float dt : sched.dts) {
                if (mode == 0) {
                    total_substeps += world.step(dt, [&](float /*fixed_dt*/) {
                        world.apply_force(body, Vec3(10.0f, 0.0f, 0.0f));
                    });
                } else {
                    world.apply_force(body, Vec3(10.0f, 0.0f, 0.0f));
                    total_substeps += world.step(dt);
                }
            }

            STRATUM_EXPECT_EQ(total_substeps, 60u);
            const Vec3 vel = world.body_linear_velocity(body);
            const Vec3 pos = world.body_position(body);
            STRATUM_EXPECT_NEAR(vel.x, kExpectedVel, 1e-4f);
            STRATUM_EXPECT_NEAR(vel.y, 0.0f, 1e-6f);
            STRATUM_EXPECT_NEAR(vel.z, 0.0f, 1e-6f);
            STRATUM_EXPECT_NEAR(pos.x, kExpectedPos, 1e-4f);
        }
    }

    // 2. Constant torque across 30, 60, 120, 240 FPS and jittered dt
    // Sphere r=0.5, m=1.0 -> I = 0.4 * 1 * 0.25 = 0.1 -> alpha = tau / I = 1.0 / 0.1 = 10 rad/s^2
    {
        for (const FrameSchedule& sched : schedules) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::sphere(0.5f);
            bd.mass = 1.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t body = world.create_body(bd);

            for (float dt : sched.dts) {
                world.step(dt, [&](float /*fixed_dt*/) {
                    world.apply_torque(body, Vec3(0.0f, 1.0f, 0.0f));
                });
            }

            const Vec3 w = world.body_angular_velocity(body);
            STRATUM_EXPECT_NEAR(w.y, 10.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(w.x, 0.0f, 1e-6f);
            STRATUM_EXPECT_NEAR(w.z, 0.0f, 1e-6f);
        }
    }

    // 3. State-dependent gameplay force (speed-capped thruster inside fixed-step callback)
    // Must produce bit-identical trajectories across 30, 60, 120, 240 FPS and jittered dt.
    {
        Vec3 ref_pos = Vec3::zero();
        Vec3 ref_vel = Vec3::zero();
        bool have_ref = false;

        for (const FrameSchedule& sched : schedules) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
            bd.mass = 1.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t body = world.create_body(bd);

            for (float dt : sched.dts) {
                world.step(dt, [&](float /*fixed_dt*/) {
                    const Vec3 v = world.body_linear_velocity(body);
                    if (v.x < 5.95f) {
                        world.apply_force(body, Vec3(12.0f, 0.0f, 0.0f));
                    }
                });
            }

            const Vec3 pos = world.body_position(body);
            const Vec3 vel = world.body_linear_velocity(body);
            if (!have_ref) {
                ref_pos = pos;
                ref_vel = vel;
                have_ref = true;
                STRATUM_EXPECT_NEAR(ref_vel.x, 6.0f, 1e-4f);
            } else {
                STRATUM_EXPECT_NEAR(vel.x, ref_vel.x, 1e-5f);
                STRATUM_EXPECT_NEAR(pos.x, ref_pos.x, 1e-5f);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_framerate_independent_impulses_gravity_and_multibody) {
    struct RateSpec {
        std::vector<float> dts;
    };
    auto make_uniform = [](uint32_t fps) -> RateSpec {
        return RateSpec{std::vector<float>(fps, 1.0f / static_cast<float>(fps))};
    };
    auto make_jittered = []() -> RateSpec {
        Xoroshiro128Plus rng(0x51A7C0DE2026ULL);
        std::vector<float> dts;
        double t = 0.0;
        while (t < 1.0 - 0.005) {
            const float raw = rng.range_f32(0.004f, 0.045f);
            const float dt = static_cast<float>(std::min<double>(raw, 1.0 - t));
            dts.push_back(dt);
            t += static_cast<double>(dt);
        }
        if (t < 1.0) {
            dts.push_back(static_cast<float>(1.0 - t));
        }
        return RateSpec{std::move(dts)};
    };

    const std::vector<RateSpec> rates = {
        make_uniform(30u),
        make_uniform(60u),
        make_uniform(120u),
        make_uniform(240u),
        make_jittered(),
    };

    // 1. Instantaneous impulse application (t=0 and mid-simulation latched impulse)
    {
        for (const RateSpec& r : rates) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::sphere(0.5f);
            bd.mass = 1.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t b_t0 = world.create_body(bd);
            bd.position = Vec3(0.0f, 5.0f, 0.0f);
            const uint32_t b_mid = world.create_body(bd);

            world.apply_impulse(b_t0, Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_NEAR(world.body_linear_velocity(b_t0).x, 10.0f, 1e-5f);

            uint32_t step_idx = 0;
            for (float dt : r.dts) {
                world.step(dt, [&](float /*fixed_dt*/) {
                    if (step_idx == 15u) {
                        world.apply_impulse(b_mid, Vec3(8.0f, 0.0f, 0.0f));
                    }
                    ++step_idx;
                });
            }

            STRATUM_EXPECT_EQ(step_idx, 60u);
            STRATUM_EXPECT_NEAR(world.body_linear_velocity(b_t0).x, 10.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(world.body_position(b_t0).x, 10.0f, 1e-4f);

            // Mid-sim impulse applied at step 15 -> active for 45 steps (0.75 s)
            STRATUM_EXPECT_NEAR(world.body_linear_velocity(b_mid).x, 8.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(world.body_position(b_mid).x, 8.0f * 0.75f, 1e-4f);
        }
    }

    // 2. Gravity + external force combination (2 kg body, g = (0, -9.81, 0), F = (4, 29.62, 0))
    // Net acceleration = (2.0, +5.0, 0.0) m/s^2 -> after 1.0 s: v = (2.0, 5.0, 0.0)
    {
        Vec3 ref_pos = Vec3::zero();
        bool have_ref = false;

        for (const RateSpec& r : rates) {
            PhysicsWorld world;
            world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::sphere(0.4f);
            bd.mass = 2.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t body = world.create_body(bd);

            for (float dt : r.dts) {
                world.step(dt, [&](float /*fixed_dt*/) {
                    world.apply_force(body, Vec3(4.0f, 29.62f, 0.0f));
                });
            }

            const Vec3 v = world.body_linear_velocity(body);
            const Vec3 p = world.body_position(body);
            STRATUM_EXPECT_NEAR(v.x, 2.0f, 1e-4f);
            STRATUM_EXPECT_NEAR(v.y, 5.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(v.z, 0.0f, 1e-6f);
            if (!have_ref) {
                ref_pos = p;
                have_ref = true;
            } else {
                STRATUM_EXPECT_NEAR(p.x, ref_pos.x, 1e-4f);
                STRATUM_EXPECT_NEAR(p.y, ref_pos.y, 1e-4f);
            }
        }
    }

    // 3. Multi-body collision interaction driven by continuous force (must match across all rates)
    {
        Vec3 ref_pos_a = Vec3::zero(), ref_vel_a = Vec3::zero();
        Vec3 ref_pos_b = Vec3::zero(), ref_vel_b = Vec3::zero();
        bool have_ref = false;

        for (const RateSpec& r : rates) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd_a{};
            bd_a.type = BodyType::Dynamic;
            bd_a.collider = ColliderShape::sphere(0.5f);
            bd_a.position = Vec3(0.0f, 0.0f, 0.0f);
            bd_a.mass = 1.0f;
            bd_a.restitution = 0.8f;
            bd_a.friction = 0.0f;
            bd_a.linear_damping = 0.0f;
            bd_a.angular_damping = 0.0f;
            const uint32_t a = world.create_body(bd_a);

            BodyDesc bd_b = bd_a;
            bd_b.position = Vec3(2.0f, 0.0f, 0.0f);
            const uint32_t b = world.create_body(bd_b);

            for (float dt : r.dts) {
                world.step(dt, [&](float /*fixed_dt*/) {
                    world.apply_force(a, Vec3(15.0f, 0.0f, 0.0f));
                });
            }

            const Vec3 pa = world.body_position(a);
            const Vec3 va = world.body_linear_velocity(a);
            const Vec3 pb = world.body_position(b);
            const Vec3 vb = world.body_linear_velocity(b);

            // Sphere B must have been struck and accelerated forward
            STRATUM_EXPECT_TRUE(vb.x > 5.0f);
            STRATUM_EXPECT_TRUE(pb.x > 2.5f);
            // Total horizontal momentum of the two 1 kg spheres equals applied impulse (15 N * 1 s)
            STRATUM_EXPECT_NEAR(va.x + vb.x, 15.0f, 5e-3f);

            if (!have_ref) {
                ref_pos_a = pa;
                ref_vel_a = va;
                ref_pos_b = pb;
                ref_vel_b = vb;
                have_ref = true;
            } else {
                STRATUM_EXPECT_NEAR(pa.x, ref_pos_a.x, 1e-4f);
                STRATUM_EXPECT_NEAR(va.x, ref_vel_a.x, 1e-4f);
                STRATUM_EXPECT_NEAR(pb.x, ref_pos_b.x, 1e-4f);
                STRATUM_EXPECT_NEAR(vb.x, ref_vel_b.x, 1e-4f);
            }
        }
    }

    // 4. Mixed pre-step frame force + in-step callback force, spiral-of-death clamping,
    //    NaN/Inf/<=0 safety, clear_forces, and step_fixed
    {
        for (const RateSpec& r : rates) {
            PhysicsWorld world;
            world.set_gravity(Vec3::zero());

            BodyDesc bd{};
            bd.type = BodyType::Dynamic;
            bd.collider = ColliderShape::sphere(0.5f);
            bd.mass = 1.0f;
            bd.linear_damping = 0.0f;
            bd.angular_damping = 0.0f;
            const uint32_t body = world.create_body(bd);

            for (float dt : r.dts) {
                world.apply_force(body, Vec3(4.0f, 0.0f, 0.0f));
                world.step(dt, [&](float /*fixed_dt*/) {
                    world.apply_force(body, Vec3(6.0f, 0.0f, 0.0f));
                });
            }

            STRATUM_EXPECT_NEAR(world.body_linear_velocity(body).x, 10.0f, 1e-4f);
        }

        // Spiral-of-death & invalid dt safety
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());
        BodyDesc bd{};
        bd.type = BodyType::Dynamic;
        bd.collider = ColliderShape::sphere(0.5f);
        bd.mass = 1.0f;
        bd.linear_damping = 0.0f;
        bd.angular_damping = 0.0f;
        const uint32_t body = world.create_body(bd);

        // Large 2.0 s hitch must clamp to kMaxSubsteps (4) and leave accumulator < 1 step
        world.apply_force(body, Vec3(10.0f, 0.0f, 0.0f));
        const uint32_t hitch_steps = world.step(2.0f);
        STRATUM_EXPECT_EQ(hitch_steps, PhysicsWorld::kMaxSubsteps);
        STRATUM_EXPECT_EQ(world.stats().last_substeps, PhysicsWorld::kMaxSubsteps);
        STRATUM_EXPECT_TRUE(world.accumulator() < PhysicsWorld::kFixedTimestepSec);
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(body).x,
                            10.0f * static_cast<float>(PhysicsWorld::kMaxSubsteps) * PhysicsWorld::kFixedTimestep,
                            1e-4f);

        // Invalid dt values (0, negative, NaN, +Inf) must execute 0 substeps, clear pending
        // frame forces, and not corrupt accumulator state.
        const float vel_before = world.body_linear_velocity(body).x;
        world.apply_force(body, Vec3(100.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_EQ(world.step(0.0f), 0u);
        world.apply_force(body, Vec3(100.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_EQ(world.step(-0.5f), 0u);
        world.apply_force(body, Vec3(100.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_EQ(world.step(std::numeric_limits<float>::quiet_NaN()), 0u);
        world.apply_force(body, Vec3(100.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_EQ(world.step(std::numeric_limits<float>::infinity()), 0u);

        // Subsequent normal step must execute cleanly with zero residual force from invalid calls
        STRATUM_EXPECT_EQ(world.step(PhysicsWorld::kFixedTimestep), 1u);
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(body).x, vel_before, 1e-5f);

        // clear_forces cancels pending force before step
        world.apply_force(body, Vec3(50.0f, 0.0f, 0.0f));
        world.clear_forces(body);
        STRATUM_EXPECT_EQ(world.step(PhysicsWorld::kFixedTimestep), 1u);
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(body).x, vel_before, 1e-5f);

        // step_fixed advances exactly one step without touching accumulator
        world.reset_accumulator();
        STRATUM_EXPECT_EQ(world.step(PhysicsWorld::kFixedTimestep * 0.5f), 0u);
        STRATUM_EXPECT_NEAR(world.interpolation_alpha(), 0.5f, 1e-4f);
        world.apply_force(body, Vec3(6.0f, 0.0f, 0.0f));
        world.step_fixed();
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(body).x,
                            vel_before + 6.0f * PhysicsWorld::kFixedTimestep, 1e-4f);
        STRATUM_EXPECT_NEAR(world.interpolation_alpha(), 0.5f, 1e-4f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(physics_capsule_sphere_epa_optimization_invariance_sweep) {
    struct CapSphCase {
        ColliderShape cap;
        Vec3 cap_pos;
        Quat cap_rot;
        ColliderShape sph;
        Vec3 sph_pos;
    };

    const ColliderShape std_cap = ColliderShape::capsule(0.4f, 0.6f);
    const ColliderShape std_sph = ColliderShape::sphere(0.5f);
    const Quat q_repro = Quat::from_euler_xyz(0.35f, 0.5f, -0.25f);
    const Quat q_rot1 = Quat::from_euler_xyz(0.9f, -0.4f, 0.7f);
    const Quat q_rot2 = Quat::from_euler_xyz(-1.1f, 0.8f, 0.3f);
    const Quat q_horiz_x = Quat::from_axis_angle(Vec3::unit_z(), kHalfPi);
    const Quat q_horiz_z = Quat::from_axis_angle(Vec3::unit_x(), kHalfPi);
    const Quat q_diag = Quat::from_euler_xyz(0.6f, 1.2f, -0.8f);

    // 24 non-degenerate cases spanning the exact repro, top/bottom caps, cylinder sides,
    // deep near-concentric overlaps, shallow glancing touches, arbitrary rotations & offsets.
    const std::vector<CapSphCase> cases = {
        // 1. Exact bug 0.7 repro (tilted capsule vs sphere, deep near-concentric top-cap)
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_repro, std_sph, Vec3(0.4f, 0.6f, 0.2f)},
        // 2-5. Deep near-concentric overlaps around capsule centerline & caps
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_repro, std_sph, Vec3(0.12f, 0.05f, -0.08f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.08f, 0.0f, 0.06f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_rot1, std_sph, Vec3(-0.05f, 0.10f, 0.07f)},
        {std_cap, Vec3(2.0f, -1.0f, 3.0f), q_rot2, std_sph, Vec3(2.09f, -0.92f, 3.04f)},
        // 6-9. Top cap contacts (upright & tilted, shallow to deep)
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.0f, 1.45f, 0.0f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.15f, 1.30f, -0.10f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_repro, std_sph, q_repro.rotate(Vec3(0.2f, 1.25f, 0.1f))},
        {std_cap, Vec3(-3.0f, 4.0f, 1.0f), q_diag, std_sph, Vec3(-3.0f, 4.0f, 1.0f) + q_diag.rotate(Vec3(-0.15f, 1.38f, 0.2f))},
        // 10-13. Bottom cap contacts (upright & tilted)
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.0f, -1.42f, 0.0f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(-0.25f, -1.25f, 0.15f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_rot1, std_sph, q_rot1.rotate(Vec3(0.1f, -1.32f, -0.25f))},
        {std_cap, Vec3(5.0f, 2.0f, -4.0f), q_rot2, std_sph, Vec3(5.0f, 2.0f, -4.0f) + q_rot2.rotate(Vec3(0.3f, -1.15f, 0.2f))},
        // 14-17. Side cylinder contacts (upright, horizontal X/Z, tilted)
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.75f, 0.20f, 0.0f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_horiz_x, std_sph, Vec3(0.25f, 0.65f, 0.30f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_horiz_z, std_sph, Vec3(-0.55f, 0.45f, -0.20f)},
        {std_cap, Vec3(1.0f, 1.0f, 1.0f), q_diag, std_sph, Vec3(1.0f, 1.0f, 1.0f) + q_diag.rotate(Vec3(0.45f, -0.25f, 0.50f))},
        // 18-21. Shallow glancing contacts (pen ~ 0.02..0.05)
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), Quat::identity(), std_sph, Vec3(0.87f, 0.0f, 0.0f)},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_repro, std_sph, q_repro.rotate(Vec3(0.86f, 0.35f, 0.0f))},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_rot1, std_sph, q_rot1.rotate(Vec3(0.0f, 1.47f, 0.0f))},
        {std_cap, Vec3(0.0f, 0.0f, 0.0f), q_rot2, std_sph, q_rot2.rotate(Vec3(-0.62f, 0.60f, 0.62f))},
        // 22-24. Varied capsule/sphere aspect ratios (tall thin, stubby wide, large sphere)
        {ColliderShape::capsule(0.2f, 1.5f), Vec3(0.0f, 0.0f, 0.0f), q_rot1, ColliderShape::sphere(0.8f), Vec3(0.35f, 0.70f, -0.20f)},
        {ColliderShape::capsule(0.8f, 0.2f), Vec3(0.0f, 0.0f, 0.0f), q_diag, ColliderShape::sphere(0.3f), Vec3(-0.25f, 0.55f, 0.45f)},
        {ColliderShape::capsule(0.35f, 0.9f), Vec3(-1.5f, 0.5f, 2.0f), q_repro, ColliderShape::sphere(0.65f), Vec3(-1.25f, 0.95f, 2.15f)},
    };

    STRATUM_EXPECT_EQ(cases.size(), 24u);

    for (const CapSphCase& c : cases) {
        ContactManifold ma{}, mg{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            c.cap, c.cap_pos, c.cap_rot,
            c.sph, c.sph_pos, Quat::identity(), ma));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            c.cap, c.cap_pos, c.cap_rot,
            c.sph, c.sph_pos, Quat::identity(), mg));

        STRATUM_EXPECT_NEAR(length(ma.normal), 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(length(mg.normal), 1.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(dot(ma.normal, mg.normal) > 0.999f);
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, mg.points[0].penetration, 1e-3f);

        // Reversed shape order (Sphere vs Capsule) must also match with negated normal
        ContactManifold ma_rev{}, mg_rev{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            c.sph, c.sph_pos, Quat::identity(),
            c.cap, c.cap_pos, c.cap_rot, ma_rev));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            c.sph, c.sph_pos, Quat::identity(),
            c.cap, c.cap_pos, c.cap_rot, mg_rev));
        STRATUM_EXPECT_TRUE(dot(ma_rev.normal, mg_rev.normal) > 0.999f);
        STRATUM_EXPECT_TRUE(dot(ma_rev.normal, -ma.normal) > 0.9999f);
        STRATUM_EXPECT_NEAR(ma_rev.points[0].penetration, mg_rev.points[0].penetration, 1e-3f);
    }

    // Centerline degeneracy cases: sphere center directly on capsule axis.
    // Both analytic & EPA must return unit normals perpendicular to the capsule axis with pen = r_c + r_s.
    const std::vector<std::pair<Quat, float>> center_cases = {
        {Quat::identity(), 0.0f},
        {Quat::identity(), 0.3f},
        {q_repro, 0.0f},
        {q_diag, -0.25f},
    };
    const float expected_center_pen = std_cap.radius + std_sph.radius;
    for (const auto& [rot, axial_off] : center_cases) {
        const Vec3 axis = normalize(rot.rotate(Vec3::unit_y()));
        const Vec3 cap_pos(1.0f, -0.5f, 0.25f);
        const Vec3 sph_pos = cap_pos + axis * axial_off;

        ContactManifold ma{}, mg{};
        STRATUM_EXPECT_TRUE(compute_contact_manifold(
            std_cap, cap_pos, rot,
            std_sph, sph_pos, Quat::identity(), ma));
        STRATUM_EXPECT_TRUE(collide_gjk_epa(
            std_cap, cap_pos, rot,
            std_sph, sph_pos, Quat::identity(), mg));

        STRATUM_EXPECT_NEAR(length(ma.normal), 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(length(mg.normal), 1.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(std::abs(dot(ma.normal, axis)) < 1e-3f);
        STRATUM_EXPECT_TRUE(std::abs(dot(mg.normal, axis)) < 2e-2f);
        STRATUM_EXPECT_NEAR(ma.points[0].penetration, expected_center_pen, 1e-4f);
        STRATUM_EXPECT_NEAR(mg.points[0].penetration, expected_center_pen, 1e-3f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

int main() {
    return run_all_tests();
}
