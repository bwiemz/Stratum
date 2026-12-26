#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/physics/queries.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

using namespace stratum;
using namespace stratum::ecs;
using namespace stratum::physics;

namespace {

constexpr uint32_t kLayerDefault = 1u << 0;
constexpr uint32_t kLayerPlayer  = 1u << 1;
constexpr uint32_t kLayerEnemy   = 1u << 2;
constexpr uint32_t kLayerGhost   = 1u << 3;

} // namespace

STRATUM_TEST(gameplay_collision_layers_and_masks) {
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -10.0f, 0.0f));

        // Static floor on LayerDefault, accepts Player only (NOT Enemy)
        BodyDesc floor_desc{};
        floor_desc.type = BodyType::Static;
        floor_desc.collider = ColliderShape::box(Vec3(10.0f, 0.5f, 10.0f));
        floor_desc.position = Vec3(0.0f, -0.5f, 0.0f);
        floor_desc.collision_layer = kLayerDefault;
        floor_desc.collision_mask = kLayerPlayer;
        const BodyHandle floor_h = world.create_body(floor_desc);
        STRATUM_EXPECT_TRUE(world.is_valid_body(floor_h));

        // Player sphere on kLayerPlayer, mask includes kLayerDefault -> MUST collide with floor
        BodyDesc player_desc{};
        player_desc.type = BodyType::Dynamic;
        player_desc.collider = ColliderShape::sphere(0.5f);
        player_desc.position = Vec3(-2.0f, 1.5f, 0.0f);
        player_desc.restitution = 0.0f;
        player_desc.collision_layer = kLayerPlayer;
        player_desc.collision_mask = kLayerDefault;
        const BodyHandle player_h = world.create_body(player_desc);

        // Enemy sphere on kLayerEnemy, mask includes kLayerDefault, BUT floor mask excludes Enemy!
        // Mutual pair filtering requires (a.layer & b.mask) && (b.layer & a.mask) -> MUST pass through!
        BodyDesc enemy_desc{};
        enemy_desc.type = BodyType::Dynamic;
        enemy_desc.collider = ColliderShape::sphere(0.5f);
        enemy_desc.position = Vec3(2.0f, 1.5f, 0.0f);
        enemy_desc.restitution = 0.0f;
        enemy_desc.collision_layer = kLayerEnemy;
        enemy_desc.collision_mask = kLayerDefault;
        const BodyHandle enemy_h = world.create_body(enemy_desc);

        // Ghost sphere whose mask is 0 -> never collides with anything
        BodyDesc ghost_desc{};
        ghost_desc.type = BodyType::Dynamic;
        ghost_desc.collider = ColliderShape::sphere(0.5f);
        ghost_desc.position = Vec3(-2.0f, 3.0f, 0.0f);
        ghost_desc.collision_layer = kLayerGhost;
        ghost_desc.collision_mask = 0u;
        const BodyHandle ghost_h = world.create_body(ghost_desc);

        uint32_t enemy_contacts = 0;
        uint32_t ghost_contacts = 0;
        uint32_t player_contacts = 0;
        world.set_collision_callback([&](const ContactEvent& ev) {
            if (ev.body_a == enemy_h || ev.body_b == enemy_h) ++enemy_contacts;
            if (ev.body_a == ghost_h || ev.body_b == ghost_h) ++ghost_contacts;
            if (ev.body_a == player_h || ev.body_b == player_h) ++player_contacts;
        });

        for (int i = 0; i < 90; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }

        // Player rests on floor y=0 (center at y ~= 0.5)
        STRATUM_EXPECT_NEAR(world.body_position(player_h).y, 0.5f, 0.05f);
        STRATUM_EXPECT_TRUE(player_contacts > 0u);

        // Enemy & Ghost fell straight through the floor with zero contacts
        STRATUM_EXPECT_TRUE(world.body_position(enemy_h).y < -3.0f);
        STRATUM_EXPECT_EQ(enemy_contacts, 0u);
        STRATUM_EXPECT_TRUE(world.body_position(ghost_h).y < -2.0f);
        STRATUM_EXPECT_EQ(ghost_contacts, 0u);

        // Dynamically enable Enemy on floor mask and re-drop Enemy -> now collides cleanly
        world.set_collision_filter(floor_h, kLayerDefault, kLayerPlayer | kLayerEnemy);
        world.set_body_transform(enemy_h, Vec3(2.0f, 1.5f, 0.0f), Quat::identity());
        world.set_linear_velocity(enemy_h, Vec3::zero());
        for (int i = 0; i < 90; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_NEAR(world.body_position(enemy_h).y, 0.5f, 0.05f);
        STRATUM_EXPECT_TRUE(enemy_contacts > 0u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_collision_and_trigger_callbacks_lifecycle) {
    {
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());

        // 1. Static Trigger Zone at origin: half-extents (1, 1, 1)
        BodyDesc trig_desc{};
        trig_desc.type = BodyType::Static;
        trig_desc.collider = ColliderShape::box(Vec3(1.0f, 1.0f, 1.0f));
        trig_desc.position = Vec3(0.0f, 0.0f, 0.0f);
        trig_desc.is_trigger = true;
        trig_desc.entity = Entity{10u, 1u};
        const BodyHandle trig_h = world.create_body(trig_desc);

        // 2. Dynamic sphere flying straight through the trigger at +6 m/s (offset z=-0.5 so it doesn't hit kin_h)
        BodyDesc mover_desc{};
        mover_desc.type = BodyType::Dynamic;
        mover_desc.collider = ColliderShape::sphere(0.4f);
        mover_desc.position = Vec3(-3.0f, 0.0f, -0.5f);
        mover_desc.linear_velocity = Vec3(6.0f, 0.0f, 0.0f);
        mover_desc.linear_damping = 0.0f;
        mover_desc.angular_damping = 0.0f;
        mover_desc.entity = Entity{20u, 1u};
        const BodyHandle mover_h = world.create_body(mover_desc);

        // 3. Kinematic body entering and exiting the trigger (offset z=+0.5)
        BodyDesc kin_desc{};
        kin_desc.type = BodyType::Kinematic;
        kin_desc.collider = ColliderShape::sphere(0.3f);
        kin_desc.position = Vec3(0.0f, 2.5f, 0.5f);
        kin_desc.linear_velocity = Vec3(0.0f, -6.0f, 0.0f);
        kin_desc.entity = Entity{30u, 1u};
        const BodyHandle kin_h = world.create_body(kin_desc);

        uint32_t dyn_enter = 0, dyn_stay = 0, dyn_exit = 0;
        uint32_t kin_enter = 0, kin_stay = 0, kin_exit = 0;
        uint32_t solid_events = 0;

        world.set_collision_callback([&](const ContactEvent&) {
            ++solid_events;
        });
        world.set_trigger_callback([&](const ContactEvent& ev) {
            STRATUM_EXPECT_TRUE(ev.is_trigger);
            STRATUM_EXPECT_NEAR(ev.impulse, 0.0f, 1e-6f);
            const bool involves_dyn = (ev.body_a == mover_h || ev.body_b == mover_h);
            const bool involves_kin = (ev.body_a == kin_h || ev.body_b == kin_h);
            if (involves_dyn) {
                if (ev.type == ContactEventType::Enter) ++dyn_enter;
                else if (ev.type == ContactEventType::Stay) ++dyn_stay;
                else if (ev.type == ContactEventType::Exit) ++dyn_exit;
            }
            if (involves_kin) {
                if (ev.type == ContactEventType::Enter) ++kin_enter;
                else if (ev.type == ContactEventType::Stay) ++kin_stay;
                else if (ev.type == ContactEventType::Exit) ++kin_exit;
            }
        });

        for (int i = 0; i < 80; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }

        // Dynamic body passed straight through trigger with ZERO velocity change!
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(mover_h).x, 6.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(world.body_linear_velocity(mover_h).y, 0.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(world.body_position(mover_h).x > 3.0f);

        // Exact Enter -> Stay -> Exit lifecycle for BOTH Dynamic & Kinematic bodies
        STRATUM_EXPECT_EQ(dyn_enter, 1u);
        STRATUM_EXPECT_TRUE(dyn_stay > 5u);
        STRATUM_EXPECT_EQ(dyn_exit, 1u);
        STRATUM_EXPECT_EQ(kin_enter, 1u);
        STRATUM_EXPECT_TRUE(kin_stay > 5u);
        STRATUM_EXPECT_EQ(kin_exit, 1u);
        STRATUM_EXPECT_EQ(solid_events, 0u);

        // 4. Solid collision Enter / Stay / Exit + sleeping Stay + destroy_body Exit cleanup
        BodyDesc wall_desc{};
        wall_desc.type = BodyType::Static;
        wall_desc.collider = ColliderShape::box(Vec3(1.0f, 1.0f, 1.0f));
        wall_desc.position = Vec3(10.0f, -10.0f, 0.0f);
        const BodyHandle wall_h = world.create_body(wall_desc);

        BodyDesc box_desc{};
        box_desc.type = BodyType::Dynamic;
        box_desc.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        box_desc.position = Vec3(10.0f, -8.55f, 0.0f); // resting on top of wall (-9.0)
        box_desc.restitution = 0.0f;
        box_desc.linear_velocity = Vec3(0.0f, -1.0f, 0.0f);
        const BodyHandle box_h = world.create_body(box_desc);

        // Also place a kinematic body inside the trigger (stays inside under gravity) and destroy it while overlapping
        BodyDesc victim_desc{};
        victim_desc.type = BodyType::Kinematic;
        victim_desc.collider = ColliderShape::sphere(0.3f);
        victim_desc.position = Vec3(0.0f, 0.0f, 0.0f);
        const BodyHandle victim_h = world.create_body(victim_desc);

        uint32_t box_enter = 0, box_stay = 0, box_exit = 0;
        float max_box_impulse = 0.0f;
        uint32_t victim_enter = 0, victim_exit = 0;

        world.set_collision_callback([&](const ContactEvent& ev) {
            if ((ev.body_a == box_h && ev.body_b == wall_h) ||
                (ev.body_a == wall_h && ev.body_b == box_h)) {
                STRATUM_EXPECT_FALSE(ev.is_trigger);
                max_box_impulse = std::max(max_box_impulse, ev.impulse);
                if (ev.type == ContactEventType::Enter) ++box_enter;
                else if (ev.type == ContactEventType::Stay) ++box_stay;
                else if (ev.type == ContactEventType::Exit) ++box_exit;
            }
        });
        world.set_trigger_callback([&](const ContactEvent& ev) {
            if (ev.body_a == victim_h || ev.body_b == victim_h) {
                if (ev.type == ContactEventType::Enter) ++victim_enter;
                else if (ev.type == ContactEventType::Exit) ++victim_exit;
            }
        });

        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));
        for (int i = 0; i < 40; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(box_enter, 1u);
        STRATUM_EXPECT_TRUE(box_stay > 10u);
        STRATUM_EXPECT_EQ(box_exit, 0u);
        STRATUM_EXPECT_TRUE(max_box_impulse > 0.1f);
        STRATUM_EXPECT_EQ(victim_enter, 1u);
        STRATUM_EXPECT_EQ(victim_exit, 0u);

        // Destroy both box_h (colliding) and victim_h (inside trigger), then step once -> clean Exit events!
        world.destroy_body(box_h);
        world.destroy_body(victim_h);
        world.step_fixed(1.0f / 60.0f);

        STRATUM_EXPECT_EQ(box_exit, 1u);
        STRATUM_EXPECT_EQ(victim_exit, 1u);

        bool saw_box_exit_in_span = false;
        bool saw_victim_exit_in_span = false;
        for (const ContactEvent& ev : world.last_step_events()) {
            if (ev.type == ContactEventType::Exit && !ev.is_trigger &&
                (ev.body_a == box_h || ev.body_b == box_h)) {
                saw_box_exit_in_span = true;
            }
            if (ev.type == ContactEventType::Exit && ev.is_trigger &&
                (ev.body_a == victim_h || ev.body_b == victim_h)) {
                saw_victim_exit_in_span = true;
            }
        }
        STRATUM_EXPECT_TRUE(saw_box_exit_in_span);
        STRATUM_EXPECT_TRUE(saw_victim_exit_in_span);
        (void)trig_h;
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_overlap_and_shape_sweeps_sphere_capsule_box) {
    {
        PhysicsWorld world;

        BodyDesc plane_d{};
        plane_d.type = BodyType::Static;
        plane_d.collider = ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        plane_d.collision_layer = kLayerDefault;
        const BodyHandle floor_h = world.create_body(plane_d);

        BodyDesc box_d{};
        box_d.type = BodyType::Static;
        box_d.collider = ColliderShape::box(Vec3(1.0f, 1.0f, 1.0f));
        box_d.position = Vec3(5.0f, 1.0f, 0.0f);
        box_d.collision_layer = kLayerDefault;
        box_d.entity = Entity{101u, 1u};
        const BodyHandle box_h = world.create_body(box_d);

        BodyDesc sph_d{};
        sph_d.type = BodyType::Static;
        sph_d.collider = ColliderShape::sphere(1.0f);
        sph_d.position = Vec3(0.0f, 1.0f, 5.0f);
        sph_d.collision_layer = kLayerEnemy;
        sph_d.entity = Entity{102u, 1u};
        const BodyHandle sph_h = world.create_body(sph_d);

        BodyDesc cap_d{};
        cap_d.type = BodyType::Static;
        cap_d.collider = ColliderShape::capsule(0.5f, 0.75f);
        cap_d.position = Vec3(-5.0f, 1.25f, 0.0f);
        cap_d.collision_layer = kLayerDefault;
        cap_d.entity = Entity{103u, 1u};
        const BodyHandle cap_h = world.create_body(cap_d);

        BodyDesc trig_d{};
        trig_d.type = BodyType::Static;
        trig_d.collider = ColliderShape::box(Vec3(0.5f, 1.0f, 1.0f));
        trig_d.position = Vec3(2.5f, 1.0f, 0.0f);
        trig_d.is_trigger = true;
        trig_d.collision_layer = kLayerDefault;
        const BodyHandle trig_h = world.create_body(trig_d);

        // 1. SphereCast along +X toward box at x=5 (left face x=4): trigger at x=2.5 ignored by default
        {
            const SweepHit h = sphere_cast(world, 0.5f, Vec3(0.0f, 1.0f, 0.0f),
                                           Vec3(1.0f, 0.0f, 0.0f), 10.0f);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_FALSE(h.started_overlapping);
            STRATUM_EXPECT_EQ(h.body_handle, box_h);
            STRATUM_EXPECT_EQ(h.entity, Entity(101u, 1u));
            STRATUM_EXPECT_NEAR(h.distance, 3.5f, 5e-3f);
            STRATUM_EXPECT_NEAR(h.toi, 0.35f, 1e-3f);
            STRATUM_EXPECT_NEAR(h.normal.x, -1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(h.point.x, 4.0f, 5e-3f);
        }

        // Same SphereCast WITH include_triggers=true hits the trigger at x=2.5 (left face x=2.0) -> dist 1.5
        {
            QueryFilter qf{};
            qf.include_triggers = true;
            const SweepHit h = sphere_cast(world, 0.5f, Vec3(0.0f, 1.0f, 0.0f),
                                           Vec3(1.0f, 0.0f, 0.0f), 10.0f, qf);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_TRUE(h.is_trigger);
            STRATUM_EXPECT_EQ(h.body_handle, trig_h);
            STRATUM_EXPECT_NEAR(h.distance, 1.5f, 5e-3f);
        }

        // 2. CapsuleCast along -X toward capsule at x=-5 (r=0.5) using capsule r=0.4 -> center stops at -4.1 (dist=4.1)
        {
            const SweepHit h = capsule_cast(world, 0.4f, 0.6f, Vec3(0.0f, 1.25f, 0.0f),
                                            Quat::identity(), Vec3(-1.0f, 0.0f, 0.0f), 10.0f);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_FALSE(h.started_overlapping);
            STRATUM_EXPECT_EQ(h.body_handle, cap_h);
            STRATUM_EXPECT_NEAR(h.distance, 4.1f, 5e-3f);
            STRATUM_EXPECT_NEAR(h.normal.x, 1.0f, 1e-3f);
        }

        // 3. BoxCast along +Z toward sphere on kLayerEnemy at z=5 (r=1.0), box half_extents=(0.5,0.5,0.5) -> dist=3.5
        {
            QueryFilter enemy_only{};
            enemy_only.layer_mask = kLayerEnemy;
            const SweepHit h = box_cast(world, Vec3(0.5f, 0.5f, 0.5f), Vec3(0.0f, 1.0f, 0.0f),
                                        Quat::identity(), Vec3(0.0f, 0.0f, 1.0f), 10.0f, enemy_only);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_EQ(h.body_handle, sph_h);
            STRATUM_EXPECT_NEAR(h.distance, 3.5f, 5e-3f);
            STRATUM_EXPECT_NEAR(h.normal.z, -1.0f, 1e-3f);

            // Excluding kLayerEnemy misses the sphere completely
            QueryFilter no_enemy{};
            no_enemy.layer_mask = kLayerDefault;
            const SweepHit miss = box_cast(world, Vec3(0.5f, 0.5f, 0.5f), Vec3(0.0f, 1.0f, 0.0f),
                                           Quat::identity(), Vec3(0.0f, 0.0f, 1.0f), 10.0f, no_enemy);
            STRATUM_EXPECT_FALSE(miss.hit);
        }

        // 4. Rotated BoxCast (45 deg yaw) downward onto plane y=0 -> hits at exact half-height 0.5
        {
            const Quat rot45 = Quat::from_axis_angle(Vec3::unit_y(), kPi * 0.25f);
            const SweepHit h = box_cast(world, Vec3(0.5f, 0.5f, 0.5f), Vec3(0.0f, 3.0f, 0.0f),
                                        rot45, Vec3(0.0f, -1.0f, 0.0f), 5.0f);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_EQ(h.body_handle, floor_h);
            STRATUM_EXPECT_NEAR(h.distance, 2.5f, 5e-3f);
            STRATUM_EXPECT_NEAR(h.normal.y, 1.0f, 1e-3f);
        }

        // 5. Initial overlap sweep reports started_overlapping=true, toi=0
        {
            const SweepHit h = sphere_cast(world, 0.5f, Vec3(4.2f, 1.0f, 0.0f),
                                           Vec3(1.0f, 0.0f, 0.0f), 5.0f);
            STRATUM_EXPECT_TRUE(h.hit);
            STRATUM_EXPECT_TRUE(h.started_overlapping);
            STRATUM_EXPECT_NEAR(h.toi, 0.0f, 1e-6f);
            STRATUM_EXPECT_EQ(h.body_handle, box_h);
        }

        // 6. overlap_shape (ignoring triggers vs including triggers, ignore_body)
        {
            std::vector<OverlapHit> hits;
            QueryFilter f{};
            f.include_triggers = false;
            overlap_shape(world, ColliderShape::sphere(2.5f), Vec3(3.0f, 1.0f, 0.0f),
                          Quat::identity(), f, hits);
            bool found_box = false, found_trig = false, found_floor = false;
            for (const OverlapHit& oh : hits) {
                if (oh.body_handle == box_h) found_box = true;
                if (oh.body_handle == trig_h) found_trig = true;
                if (oh.body_handle == floor_h) found_floor = true;
            }
            STRATUM_EXPECT_TRUE(found_box);
            STRATUM_EXPECT_TRUE(found_floor);
            STRATUM_EXPECT_FALSE(found_trig);

            f.include_triggers = true;
            f.ignore_body = box_h;
            overlap_shape(world, ColliderShape::sphere(2.5f), Vec3(3.0f, 1.0f, 0.0f),
                          Quat::identity(), f, hits);
            found_box = false;
            found_trig = false;
            for (const OverlapHit& oh : hits) {
                if (oh.body_handle == box_h) found_box = true;
                if (oh.body_handle == trig_h) found_trig = true;
            }
            STRATUM_EXPECT_FALSE(found_box);
            STRATUM_EXPECT_TRUE(found_trig);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_swept_ccd_anti_tunneling_thin_wall) {
    {
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());

        // 0.05 m thick static wall centered at x=5.0 (front face at x=4.975, back face at x=5.025)
        BodyDesc wall_d{};
        wall_d.type = BodyType::Static;
        wall_d.collider = ColliderShape::box(Vec3(0.025f, 4.0f, 4.0f));
        wall_d.position = Vec3(5.0f, 0.0f, 0.0f);
        wall_d.restitution = 0.0f;
        const BodyHandle wall_h = world.create_body(wall_d);

        // Trigger volume placed in front of the wall at x=2.5 (MUST NOT block CCD bullet!)
        BodyDesc trig_d{};
        trig_d.type = BodyType::Static;
        trig_d.collider = ColliderShape::box(Vec3(0.5f, 4.0f, 4.0f));
        trig_d.position = Vec3(2.5f, 0.0f, 0.0f);
        trig_d.is_trigger = true;
        (void)world.create_body(trig_d);

        // 200 m/s CCD sphere projectile (displaces 3.33 m/substep >> 0.05 m wall)
        BodyDesc ccd_sph{};
        ccd_sph.type = BodyType::Dynamic;
        ccd_sph.collider = ColliderShape::sphere(0.10f);
        ccd_sph.position = Vec3(0.0f, 1.0f, 0.0f);
        ccd_sph.linear_velocity = Vec3(200.0f, 0.0f, 0.0f);
        ccd_sph.linear_damping = 0.0f;
        ccd_sph.restitution = 0.0f;
        ccd_sph.enable_ccd = true;
        const BodyHandle ccd_sph_h = world.create_body(ccd_sph);

        // 200 m/s CCD bouncy box projectile
        BodyDesc ccd_box{};
        ccd_box.type = BodyType::Dynamic;
        ccd_box.collider = ColliderShape::box(Vec3(0.10f, 0.10f, 0.10f));
        ccd_box.position = Vec3(0.0f, -1.0f, 0.0f);
        ccd_box.linear_velocity = Vec3(200.0f, 0.0f, 0.0f);
        ccd_box.linear_damping = 0.0f;
        ccd_box.restitution = 0.8f;
        ccd_box.enable_ccd = true;
        const BodyHandle ccd_box_h = world.create_body(ccd_box);

        // Control: non-CCD sphere at 200 m/s tunnels cleanly past the 0.05 m wall
        BodyDesc non_ccd{};
        non_ccd.type = BodyType::Dynamic;
        non_ccd.collider = ColliderShape::sphere(0.10f);
        non_ccd.position = Vec3(0.0f, 2.0f, 0.0f);
        non_ccd.linear_velocity = Vec3(200.0f, 0.0f, 0.0f);
        non_ccd.linear_damping = 0.0f;
        non_ccd.enable_ccd = false;
        const BodyHandle non_ccd_h = world.create_body(non_ccd);

        bool saw_ccd_contact = false;
        world.set_collision_callback([&](const ContactEvent& ev) {
            if (!ev.is_trigger &&
                ((ev.body_a == ccd_sph_h && ev.body_b == wall_h) ||
                 (ev.body_a == wall_h && ev.body_b == ccd_sph_h))) {
                saw_ccd_contact = true;
            }
        });

        for (int i = 0; i < 15; ++i) {
            world.step_fixed(1.0f / 60.0f);
            // At EVERY single substep, neither CCD projectile may ever cross the wall!
            STRATUM_EXPECT_TRUE(world.body_position(ccd_sph_h).x < 4.975f);
            STRATUM_EXPECT_TRUE(world.body_position(ccd_box_h).x < 4.975f);
        }

        // Non-elastic CCD sphere stopped right against the front face (~4.875)
        STRATUM_EXPECT_NEAR(world.body_position(ccd_sph_h).x, 4.875f, 0.05f);
        STRATUM_EXPECT_TRUE(saw_ccd_contact);

        // Elastic CCD box reflected backward cleanly
        STRATUM_EXPECT_TRUE(world.body_linear_velocity(ccd_box_h).x < -100.0f);
        STRATUM_EXPECT_TRUE(world.body_position(ccd_box_h).x < 0.0f);

        // Control non-CCD sphere tunneled straight through the thin wall
        STRATUM_EXPECT_TRUE(world.body_position(non_ccd_h).x > 20.0f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_all_five_joints_limits_motors_breakage_and_fps_stability) {
    // 1. Fixed, Distance (rigid + limits + soft), Hinge (motor + limits), BallSocket, Slider (motor + limits)
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        // --- A. Fixed joint welded to static anchor ---
        BodyDesc static_anchor{};
        static_anchor.type = BodyType::Static;
        static_anchor.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        static_anchor.position = Vec3(-10.0f, 5.0f, 0.0f);
        const BodyHandle fix_a = world.create_body(static_anchor);

        BodyDesc fix_body{};
        fix_body.type = BodyType::Dynamic;
        fix_body.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        fix_body.position = Vec3(-8.5f, 5.0f, 0.0f);
        fix_body.mass = 2.0f;
        const BodyHandle fix_b = world.create_body(fix_body);

        JointDesc fix_j{};
        fix_j.type = JointType::Fixed;
        fix_j.body_a = fix_a;
        fix_j.body_b = fix_b;
        fix_j.local_anchor_a = Vec3(0.75f, 0.0f, 0.0f);
        fix_j.local_anchor_b = Vec3(-0.75f, 0.0f, 0.0f);
        const JointHandle fix_jh = world.create_joint(fix_j);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(fix_jh));

        // --- B. Distance joint pendulum (world-anchored) ---
        BodyDesc pend_d{};
        pend_d.type = BodyType::Dynamic;
        pend_d.collider = ColliderShape::sphere(0.3f);
        pend_d.position = Vec3(2.0f, 5.0f, 0.0f); // 2.0 m to the right of world pivot (0, 5, 0)
        pend_d.mass = 1.0f;
        pend_d.linear_damping = 0.01f;
        const BodyHandle pend_b = world.create_body(pend_d);

        JointDesc dist_j{};
        dist_j.type = JointType::Distance;
        dist_j.body_a = kInvalidBody;
        dist_j.body_b = pend_b;
        dist_j.local_anchor_a = Vec3(0.0f, 5.0f, 0.0f);
        dist_j.local_anchor_b = Vec3::zero();
        dist_j.rest_length = 2.0f;
        const JointHandle dist_jh = world.create_joint(dist_j);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(dist_jh));

        // --- C. BallSocket joint 3D pendulum ---
        BodyDesc ball_d{};
        ball_d.type = BodyType::Dynamic;
        ball_d.collider = ColliderShape::box(Vec3(0.25f, 0.6f, 0.25f));
        ball_d.position = Vec3(6.0f, 4.4f, 0.0f);
        ball_d.linear_velocity = Vec3(0.0f, 0.0f, 2.5f);
        ball_d.mass = 1.0f;
        const BodyHandle ball_b = world.create_body(ball_d);

        JointDesc bs_j{};
        bs_j.type = JointType::BallSocket;
        bs_j.body_a = kInvalidBody;
        bs_j.body_b = ball_b;
        bs_j.local_anchor_a = Vec3(6.0f, 5.0f, 0.0f);
        bs_j.local_anchor_b = Vec3(0.0f, 0.6f, 0.0f);
        const JointHandle bs_jh = world.create_joint(bs_j);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(bs_jh));

        // --- D. Hinge joint with motor + angular limits [-pi/4, +pi/2] ---
        BodyDesc door_d{};
        door_d.type = BodyType::Dynamic;
        door_d.collider = ColliderShape::box(Vec3(0.6f, 1.0f, 0.1f));
        door_d.position = Vec3(12.6f, 5.0f, 0.0f);
        door_d.mass = 2.0f;
        door_d.linear_damping = 0.0f;
        door_d.angular_damping = 0.0f;
        const BodyHandle door_b = world.create_body(door_d);

        JointDesc hinge_j{};
        hinge_j.type = JointType::Hinge;
        hinge_j.body_a = kInvalidBody;
        hinge_j.body_b = door_b;
        hinge_j.local_anchor_a = Vec3(12.0f, 5.0f, 0.0f);
        hinge_j.local_anchor_b = Vec3(-0.6f, 0.0f, 0.0f);
        hinge_j.local_axis_a = Vec3::unit_y();
        hinge_j.local_axis_b = Vec3::unit_y();
        hinge_j.enable_limits = true;
        hinge_j.lower_limit = -kPi * 0.25f;
        hinge_j.upper_limit = kPi * 0.5f;
        hinge_j.enable_motor = true;
        hinge_j.motor_target_velocity = 3.5f;
        hinge_j.max_motor_force = 30.0f;
        const JointHandle hinge_jh = world.create_joint(hinge_j);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(hinge_jh));

        // --- E. Slider joint along +X with motor + linear limits [0.0, 2.0] ---
        BodyDesc slider_d{};
        slider_d.type = BodyType::Dynamic;
        slider_d.collider = ColliderShape::box(Vec3(0.4f, 0.4f, 0.4f));
        slider_d.position = Vec3(20.0f, 5.0f, 0.0f);
        slider_d.mass = 1.5f;
        const BodyHandle slider_b = world.create_body(slider_d);

        JointDesc slider_j{};
        slider_j.type = JointType::Slider;
        slider_j.body_a = kInvalidBody;
        slider_j.body_b = slider_b;
        slider_j.local_anchor_a = Vec3(20.0f, 5.0f, 0.0f);
        slider_j.local_anchor_b = Vec3::zero();
        slider_j.local_axis_a = Vec3::unit_x();
        slider_j.local_axis_b = Vec3::unit_x();
        slider_j.enable_limits = true;
        slider_j.lower_limit = 0.0f;
        slider_j.upper_limit = 2.0f;
        slider_j.enable_motor = true;
        slider_j.motor_target_velocity = 3.0f;
        slider_j.max_motor_force = 40.0f;
        const JointHandle slider_jh = world.create_joint(slider_j);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(slider_jh));
        STRATUM_EXPECT_EQ(world.joint_count(), 5u);

        for (int i = 0; i < 120; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }

        // Verify Fixed joint stayed rigidly locked under gravity
        STRATUM_EXPECT_NEAR(length(world.body_position(fix_b) - Vec3(-8.5f, 5.0f, 0.0f)), 0.0f, 0.05f);

        // Verify Distance pendulum maintained exact 2.0 m radius while swinging
        const float pend_dist = length(world.body_position(pend_b) - Vec3(0.0f, 5.0f, 0.0f));
        STRATUM_EXPECT_NEAR(pend_dist, 2.0f, 0.04f);
        STRATUM_EXPECT_TRUE(world.body_position(pend_b).y < 4.5f); // actually swung down!

        // Verify BallSocket top anchor stayed pinned to (6, 5, 0) while swinging in Z
        const Vec3 bs_world_anchor =
            world.body_position(ball_b) + world.body_rotation(ball_b).rotate(Vec3(0.0f, 0.6f, 0.0f));
        STRATUM_EXPECT_NEAR(length(bs_world_anchor - Vec3(6.0f, 5.0f, 0.0f)), 0.0f, 0.05f);

        // Verify Hinge rotated up to +pi/2 upper limit and held there cleanly!
        auto measure_yaw = [](Quat q) {
            const Vec3 fwd = q.rotate(Vec3(0.0f, 0.0f, 1.0f));
            return std::atan2(fwd.x, fwd.z);
        };
        const float door_angle_hi = measure_yaw(world.body_rotation(door_b));
        STRATUM_EXPECT_NEAR(door_angle_hi, kPi * 0.5f, 0.08f);
        const Vec3 door_pivot =
            world.body_position(door_b) + world.body_rotation(door_b).rotate(Vec3(-0.6f, 0.0f, 0.0f));
        STRATUM_EXPECT_NEAR(length(door_pivot - Vec3(12.0f, 5.0f, 0.0f)), 0.0f, 0.05f);

        // Reverse Hinge motor -> swings to -pi/4 lower limit and holds!
        world.set_joint_motor(hinge_jh, true, -3.5f, 30.0f);
        for (int i = 0; i < 120; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        const float door_angle_lo = measure_yaw(world.body_rotation(door_b));
        STRATUM_EXPECT_NEAR(door_angle_lo, -kPi * 0.25f, 0.08f);

        // Verify Slider reached upper limit x=22.0 while staying locked on y=5.0, z=0.0
        const Vec3 sp = world.body_position(slider_b);
        STRATUM_EXPECT_NEAR(sp.x, 22.0f, 0.06f);
        STRATUM_EXPECT_NEAR(sp.y, 5.0f, 0.05f);
        STRATUM_EXPECT_NEAR(sp.z, 0.0f, 0.05f);

        // Destroy bodies -> automatic joint removal with zero leaks
        world.destroy_body(fix_b);
        STRATUM_EXPECT_FALSE(world.is_valid_joint(fix_jh));
        STRATUM_EXPECT_EQ(world.joint_count(), 4u);
        world.destroy_body(pend_b);
        world.destroy_body(ball_b);
        world.destroy_body(door_b);
        world.destroy_body(slider_b);
        STRATUM_EXPECT_EQ(world.joint_count(), 0u);
    }

    // 2. Joint Breakage (break_force)
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -10.0f, 0.0f));

        BodyDesc weight_d{};
        weight_d.type = BodyType::Dynamic;
        weight_d.collider = ColliderShape::sphere(0.3f);
        weight_d.position = Vec3(0.0f, 4.0f, 0.0f);
        weight_d.mass = 2.0f; // 20 N gravity load
        const BodyHandle w_h = world.create_body(weight_d);

        JointDesc j{};
        j.type = JointType::Distance;
        j.body_a = kInvalidBody;
        j.body_b = w_h;
        j.local_anchor_a = Vec3(0.0f, 5.0f, 0.0f);
        j.local_anchor_b = Vec3::zero();
        j.rest_length = 1.0f;
        j.break_force = 60.0f; // Holds 20 N easily, breaks under 200 N pull!
        const JointHandle jh = world.create_joint(j);

        for (int i = 0; i < 30; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_FALSE(world.is_joint_broken(jh));
        STRATUM_EXPECT_NEAR(world.body_position(w_h).y, 4.0f, 0.08f);

        // Apply strong downward force exceeding break_force -> joint snaps and body falls!
        for (int i = 0; i < 30; ++i) {
            world.apply_force(w_h, Vec3(0.0f, -200.0f, 0.0f));
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_joint_broken(jh));
        STRATUM_EXPECT_TRUE(world.body_position(w_h).y < 1.0f);
    }

    // 3. Chained 0.1 + 0.7 FPS Stability across 60 / 120 / 240 FPS
    auto run_fps_joint_sim = [](int fps) -> Vec3 {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        BodyDesc b_d{};
        b_d.type = BodyType::Dynamic;
        b_d.collider = ColliderShape::sphere(0.25f);
        b_d.position = Vec3(1.5f, 4.0f, 0.0f);
        b_d.mass = 1.0f;
        b_d.linear_damping = 0.0f;
        b_d.angular_damping = 0.0f;
        const BodyHandle bh = world.create_body(b_d);

        JointDesc j{};
        j.type = JointType::Distance;
        j.body_a = kInvalidBody;
        j.body_b = bh;
        j.local_anchor_a = Vec3(0.0f, 4.0f, 0.0f);
        j.local_anchor_b = Vec3::zero();
        j.rest_length = 1.5f;
        (void)world.create_joint(j);

        const float dt = 1.0f / static_cast<float>(fps);
        for (int f = 0; f < fps; ++f) {
            (void)world.step(dt);
        }
        return world.body_position(bh);
    };

    const Vec3 p60 = run_fps_joint_sim(60);
    const Vec3 p120 = run_fps_joint_sim(120);
    const Vec3 p240 = run_fps_joint_sim(240);
    STRATUM_EXPECT_NEAR(length(p60 - p120), 0.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(length(p60 - p240), 0.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(length(p60 - Vec3(0.0f, 4.0f, 0.0f)), 1.5f, 0.04f);

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_character_controller_comprehensive) {
    // 1. Flat walking, Step Climbing (pass <= 0.35 m, block > 0.35 m), Ceiling Bump, Triggers & Layers
    {
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());

        // Floor plane y = 0
        BodyDesc floor_d{};
        floor_d.type = BodyType::Static;
        floor_d.collider = ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        floor_d.collision_layer = kLayerDefault;
        const BodyHandle floor_h = world.create_body(floor_d);

        // 3 climbable steps along +X (each 0.25 m high <= max_step 0.35 m, 0.8 m deep)
        for (int s = 0; s < 3; ++s) {
            const float top_y = 0.25f * static_cast<float>(s + 1);
            BodyDesc step_d{};
            step_d.type = BodyType::Static;
            step_d.collider = ColliderShape::box(Vec3(0.4f, top_y * 0.5f, 2.0f));
            step_d.position = Vec3(2.4f + 0.8f * static_cast<float>(s), top_y * 0.5f, 0.0f);
            step_d.collision_layer = kLayerDefault;
            (void)world.create_body(step_d);
        }

        // Tall un-climbable ledge at x = 6.0 (height = 0.60 m above top step -> total top y = 1.35 m;
        // step rise = 0.60 m > max_step 0.35 m!)
        BodyDesc tall_d{};
        tall_d.type = BodyType::Static;
        tall_d.collider = ColliderShape::box(Vec3(0.5f, 0.675f, 2.0f));
        tall_d.position = Vec3(5.3f, 0.675f, 0.0f);
        tall_d.collision_layer = kLayerDefault;
        (void)world.create_body(tall_d);

        // Non-blocking Trigger Volume along walking path at x = 1.0
        BodyDesc trig_d{};
        trig_d.type = BodyType::Static;
        trig_d.collider = ColliderShape::box(Vec3(0.35f, 1.5f, 2.0f));
        trig_d.position = Vec3(1.0f, 1.5f, 0.0f);
        trig_d.is_trigger = true;
        trig_d.collision_layer = kLayerDefault;
        trig_d.entity = Entity{555u, 1u};
        const BodyHandle trig_h = world.create_body(trig_d);

        // Wall on kLayerGhost at x = 1.5 (ignored by player mask!)
        BodyDesc ghost_wall{};
        ghost_wall.type = BodyType::Static;
        ghost_wall.collider = ColliderShape::box(Vec3(0.1f, 2.0f, 2.0f));
        ghost_wall.position = Vec3(1.5f, 2.0f, 0.0f);
        ghost_wall.collision_layer = kLayerGhost;
        (void)world.create_body(ghost_wall);

        // Low ceiling above x = -4.0 (bottom face at y = 2.15 m; capsule total height = 1.8 m)
        BodyDesc ceil_d{};
        ceil_d.type = BodyType::Static;
        ceil_d.collider = ColliderShape::box(Vec3(1.5f, 0.25f, 2.0f));
        ceil_d.position = Vec3(-4.0f, 2.4f, 0.0f);
        ceil_d.collision_layer = kLayerDefault;
        (void)world.create_body(ceil_d);

        CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f; // bottom offset = 0.90 m, top offset = 0.90 m
        ccd.max_slope_deg = 45.0f;
        ccd.step_height = 0.35f;
        ccd.skin_width = 0.02f;
        ccd.collision_layer = kLayerPlayer;
        ccd.collision_mask = kLayerDefault;
        ccd.entity = Entity{1u, 1u};

        CharacterController cc(ccd, Vec3(0.0f, 1.2f, 0.0f));

        uint32_t cc_trig_enter = 0, cc_trig_stay = 0, cc_trig_exit = 0;
        uint32_t world_trig_enter = 0, world_trig_exit = 0;
        cc.set_trigger_callback([&](const ContactEvent& ev) {
            STRATUM_EXPECT_TRUE(ev.is_trigger);
            STRATUM_EXPECT_EQ(ev.body_b, trig_h);
            if (ev.type == ContactEventType::Enter) ++cc_trig_enter;
            else if (ev.type == ContactEventType::Stay) ++cc_trig_stay;
            else if (ev.type == ContactEventType::Exit) ++cc_trig_exit;
        });
        world.set_trigger_callback([&](const ContactEvent& ev) {
            if (ev.body_b == trig_h) {
                if (ev.type == ContactEventType::Enter) ++world_trig_enter;
                else if (ev.type == ContactEventType::Exit) ++world_trig_exit;
            }
        });

        constexpr float dt = 1.0f / 60.0f;
        // Land on floor
        for (int i = 0; i < 20; ++i) {
            (void)cc.move(world, Vec3(0.0f, -5.0f, 0.0f), dt);
        }
        STRATUM_EXPECT_TRUE(cc.is_grounded());
        STRATUM_EXPECT_EQ(cc.ground_body(), floor_h);
        STRATUM_EXPECT_NEAR(cc.position().y, 0.92f, 0.03f);

        // Walk forward at 3.5 m/s across trigger, ghost wall, up all 3 climbable steps, into tall 0.60 m wall!
        bool ever_stepped_up = false;
        bool ever_hit_wall = false;
        for (int i = 0; i < 150; ++i) {
            const CharacterMoveResult r = cc.move(world, Vec3(3.5f, -4.0f, 0.0f), dt);
            if (r.stepped_up) ever_stepped_up = true;
            if (r.hit_wall) ever_hit_wall = true;
        }

        // Passed through trigger (Enter -> Stay -> Exit) & ghost wall cleanly
        STRATUM_EXPECT_EQ(cc_trig_enter, 1u);
        STRATUM_EXPECT_TRUE(cc_trig_stay > 0u);
        STRATUM_EXPECT_EQ(cc_trig_exit, 1u);
        STRATUM_EXPECT_EQ(world_trig_enter, 1u);
        STRATUM_EXPECT_EQ(world_trig_exit, 1u);

        // Climbed all 3 steps (top step y=0.75 -> center ~= 0.75 + 0.92 = 1.67 m)
        STRATUM_EXPECT_TRUE(ever_stepped_up);
        STRATUM_EXPECT_TRUE(cc.is_grounded());
        STRATUM_EXPECT_NEAR(cc.position().y, 0.75f + 0.92f, 0.05f);

        // Blocked by the 0.60 m tall ledge (front face x = 4.8 -> center <= 4.8 - 0.35 = 4.45)
        STRATUM_EXPECT_TRUE(ever_hit_wall);
        STRATUM_EXPECT_TRUE(cc.position().x < 4.50f);

        // Ceiling bump check under x = -4.0 (ceiling bottom at y = 2.15 m)
        cc.set_position(Vec3(-4.0f, 0.92f, 0.0f));
        bool ever_hit_ceiling = false;
        for (int i = 0; i < 30; ++i) {
            const CharacterMoveResult r = cc.move(world, Vec3(0.0f, 6.0f, 0.0f), dt);
            if (r.hit_ceiling) ever_hit_ceiling = true;
        }
        STRATUM_EXPECT_TRUE(ever_hit_ceiling);
        // Capsule top (pos.y + 0.90) must stay below ceiling bottom (2.15) -> pos.y <= 1.25
        STRATUM_EXPECT_TRUE(cc.position().y <= 1.26f);
    }

    // 2. Walkable 30-deg Slope Climb vs Steep 60-deg Slope Slide
    {
        PhysicsWorld world;
        constexpr float dt = 1.0f / 60.0f;

        // Flat floor y = 0
        BodyDesc floor_d{};
        floor_d.type = BodyType::Static;
        floor_d.collider = ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        (void)world.create_body(floor_d);

        // Walkable 30-degree ramp rising in +X (rotated +30 deg around +Z -> top normal tilts toward -X)
        const float a30 = 30.0f * (kPi / 180.0f);
        BodyDesc ramp30{};
        ramp30.type = BodyType::Static;
        ramp30.collider = ColliderShape::box(Vec3(3.0f, 0.25f, 2.0f));
        ramp30.position = Vec3(3.0f, 1.0f, 0.0f);
        ramp30.rotation = Quat::from_axis_angle(Vec3::unit_z(), a30);
        (void)world.create_body(ramp30);

        // Steep 60-degree ramp rising in +X at z = 8.0
        const float a60 = 60.0f * (kPi / 180.0f);
        BodyDesc ramp60{};
        ramp60.type = BodyType::Static;
        ramp60.collider = ColliderShape::box(Vec3(3.0f, 0.25f, 2.0f));
        ramp60.position = Vec3(3.0f, 2.2f, 8.0f);
        ramp60.rotation = Quat::from_axis_angle(Vec3::unit_z(), a60);
        (void)world.create_body(ramp60);

        CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f;
        ccd.max_slope_deg = 45.0f;
        ccd.step_height = 0.0f; // Isolate pure slope physics
        ccd.skin_width = 0.02f;

        // A. Walkable 30-deg slope: stand still (no slip) then climb smoothly up!
        CharacterController cc_walk(ccd, Vec3(2.0f, 2.5f, 0.0f));
        for (int i = 0; i < 40; ++i) {
            (void)cc_walk.move(world, Vec3(0.0f, -6.0f, 0.0f), dt);
        }
        STRATUM_EXPECT_TRUE(cc_walk.is_grounded());
        const Vec3 stand_pos = cc_walk.position();
        for (int i = 0; i < 30; ++i) {
            (void)cc_walk.move(world, Vec3(0.0f, -6.0f, 0.0f), dt);
        }
        // Standing still on 30-deg walkable slope must NOT slide downhill!
        STRATUM_EXPECT_NEAR(length(cc_walk.position() - stand_pos), 0.0f, 0.02f);

        // Walk uphill +X on 30-deg ramp
        for (int i = 0; i < 45; ++i) {
            (void)cc_walk.move(world, Vec3(3.0f, -4.0f, 0.0f), dt);
        }
        STRATUM_EXPECT_TRUE(cc_walk.is_grounded());
        STRATUM_EXPECT_TRUE(cc_walk.position().x > stand_pos.x + 1.5f);
        STRATUM_EXPECT_TRUE(cc_walk.position().y > stand_pos.y + 0.8f);

        // B. Steep 60-deg slope: drop onto slope -> NOT grounded, slides smoothly downhill!
        CharacterController cc_steep(ccd, Vec3(3.0f, 4.2f, 8.0f));
        for (int i = 0; i < 30; ++i) {
            (void)cc_steep.move(world, Vec3(0.0f, -6.0f, 0.0f), dt);
        }
        const Vec3 slope_hit_pos = cc_steep.position();
        STRATUM_EXPECT_FALSE(cc_steep.is_grounded());

        // Even while pushing uphill (+2 m/s X) against gravity (-6 m/s Y), must slide DOWN the 60-deg face!
        for (int i = 0; i < 35; ++i) {
            (void)cc_steep.move(world, Vec3(0.0f, -6.0f, 0.0f), dt);
        }
        STRATUM_EXPECT_TRUE(cc_steep.position().y < slope_hit_pos.y - 0.5f);
        STRATUM_EXPECT_TRUE(cc_steep.position().x < slope_hit_pos.x - 0.25f);
    }

    // 3. Moving Platform Carry (Translation + Yaw Rotation!)
    {
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());
        constexpr float dt = 1.0f / 60.0f;

        BodyDesc plat_d{};
        plat_d.type = BodyType::Kinematic;
        plat_d.collider = ColliderShape::box(Vec3(3.0f, 0.25f, 3.0f));
        plat_d.position = Vec3(0.0f, 0.0f, 0.0f);
        plat_d.linear_velocity = Vec3(3.0f, 0.5f, -1.0f);
        plat_d.angular_velocity = Vec3(0.0f, 0.6f, 0.0f); // +0.6 rad/s yaw!
        const BodyHandle plat_h = world.create_body(plat_d);

        CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f;
        ccd.skin_width = 0.02f;

        // Spawn character off-center at local (1.5, 0, 0) on top of platform (top face y=0.25 -> center y=1.17)
        const Vec3 local_offset(1.5f, 0.0f, 0.0f);
        CharacterController cc(ccd, Vec3(local_offset.x, 1.25f, local_offset.z));

        // Settle onto platform before platform starts moving (0 velocity for 5 ticks)
        world.set_linear_velocity(plat_h, Vec3::zero());
        world.set_angular_velocity(plat_h, Vec3::zero());
        for (int i = 0; i < 5; ++i) {
            (void)cc.move(world, Vec3(0.0f, -4.0f, 0.0f), dt);
        }
        STRATUM_EXPECT_TRUE(cc.is_grounded());
        STRATUM_EXPECT_EQ(cc.ground_body(), plat_h);
        const float local_y = cc.position().y - world.body_position(plat_h).y;

        // Now start moving + rotating the platform for 1.0 s (60 fixed steps)
        world.set_linear_velocity(plat_h, Vec3(3.0f, 0.5f, -1.0f));
        world.set_angular_velocity(plat_h, Vec3(0.0f, 0.6f, 0.0f));
        for (int i = 0; i < 60; ++i) {
            world.step_fixed(dt);
            const CharacterMoveResult r = cc.move(world, Vec3(0.0f, -3.0f, 0.0f), dt);
            STRATUM_EXPECT_TRUE(r.grounded);
            STRATUM_EXPECT_EQ(r.ground_body, plat_h);
        }

        const Vec3 final_plat_pos = world.body_position(plat_h);
        const Quat final_plat_rot = world.body_rotation(plat_h);
        const Vec3 expected_pos = final_plat_pos + final_plat_rot.rotate(Vec3(local_offset.x, local_y, local_offset.z));

        STRATUM_EXPECT_NEAR(length(cc.position() - expected_pos), 0.0f, 0.06f);
        STRATUM_EXPECT_NEAR(cc.yaw(), 0.6f, 0.03f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_scene_dsl_json_prefab_roundtrip) {
    {
        scene::SceneBuilder sb("GameplayPhysicsRoundtrip");
        scene::ScenePhysics trig_p{};
        trig_p.body = BodyType::Static;
        trig_p.mass = 0.0f;
        trig_p.shape = ShapeType::Box;
        trig_p.half_extents = {1.0f, 1.5f, 1.0f};
        trig_p.collision_layer = 4u;
        trig_p.collision_mask = 3u;
        trig_p.is_trigger = true;
        trig_p.enable_ccd = false;

        scene::ScenePhysics bullet_p{};
        bullet_p.body = BodyType::Dynamic;
        bullet_p.mass = 0.5f;
        bullet_p.shape = ShapeType::Sphere;
        bullet_p.radius = 0.1f;
        bullet_p.collision_layer = 2u;
        bullet_p.collision_mask = 5u;
        bullet_p.is_trigger = false;
        bullet_p.enable_ccd = true;

        scene::SceneCharacterController cc{};
        cc.radius = 0.4f;
        cc.half_height = 0.6f;
        cc.max_slope_deg = 42.0f;
        cc.step_height = 0.3f;
        cc.skin_width = 0.025f;
        cc.collision_layer = 2u;
        cc.collision_mask = 7u;

        sb.entity("TriggerZone").pos(0.0f, 1.0f, 0.0f).physics(trig_p);
        sb.entity("CcdBullet").pos(-5.0f, 1.0f, 0.0f).physics(bullet_p);
        sb.entity("Hero").pos(0.0f, 2.0f, 0.0f).character_controller(cc);

        auto doc_res = sb.build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());

        // 1. DSL roundtrip
        const std::string dsl = scene::format_stscene(*doc_res);
        STRATUM_EXPECT_TRUE(dsl.find("is_trigger: true") != std::string::npos);
        STRATUM_EXPECT_TRUE(dsl.find("enable_ccd: true") != std::string::npos);
        STRATUM_EXPECT_TRUE(dsl.find("character_controller:") != std::string::npos);

        auto parsed_dsl = scene::parse_stscene(dsl);
        STRATUM_EXPECT_TRUE(parsed_dsl.has_value());
        STRATUM_EXPECT_TRUE(*parsed_dsl == *doc_res);

        // 2. JSON roundtrip
        const scene::JsonValue j = scene::scene_to_json(*doc_res);
        auto parsed_json = scene::scene_from_json(j);
        STRATUM_EXPECT_TRUE(parsed_json.has_value());
        STRATUM_EXPECT_TRUE(*parsed_json == *doc_res);

        // 3. Instantiate via StagedScene -> ECS -> PhysicsWorld sync
        assets::AssetRegistry reg;
        ecs::World ecs_world;
        auto emap_res = scene::instantiate_scene(*doc_res, ecs_world, reg);
        STRATUM_EXPECT_TRUE(emap_res.has_value());

        const Entity trig_e = emap_res->entities.at("TriggerZone");
        const Entity bullet_e = emap_res->entities.at("CcdBullet");
        const Entity hero_e = emap_res->entities.at("Hero");

        const auto* trig_col = ecs_world.get<ColliderDescComponent>(trig_e);
        STRATUM_EXPECT_TRUE(trig_col != nullptr);
        STRATUM_EXPECT_EQ(trig_col->collision_layer, 4u);
        STRATUM_EXPECT_EQ(trig_col->collision_mask, 3u);
        STRATUM_EXPECT_TRUE(trig_col->is_trigger);
        STRATUM_EXPECT_FALSE(trig_col->enable_ccd);

        const auto* bullet_col = ecs_world.get<ColliderDescComponent>(bullet_e);
        STRATUM_EXPECT_TRUE(bullet_col != nullptr);
        STRATUM_EXPECT_EQ(bullet_col->collision_layer, 2u);
        STRATUM_EXPECT_EQ(bullet_col->collision_mask, 5u);
        STRATUM_EXPECT_FALSE(bullet_col->is_trigger);
        STRATUM_EXPECT_TRUE(bullet_col->enable_ccd);

        const auto* hero_cc = ecs_world.get<CharacterControllerComponent>(hero_e);
        STRATUM_EXPECT_TRUE(hero_cc != nullptr);
        STRATUM_EXPECT_NEAR(hero_cc->radius, 0.4f, 1e-6f);
        STRATUM_EXPECT_NEAR(hero_cc->step_height, 0.3f, 1e-6f);
        STRATUM_EXPECT_EQ(hero_cc->collision_layer, 2u);
        STRATUM_EXPECT_EQ(hero_cc->collision_mask, 7u);

        PhysicsWorld phys;
        phys.sync_from_ecs(ecs_world);
        const BodyHandle trig_bh = ecs_world.get<RigidBodyDescComponent>(trig_e)->body_handle;
        const BodyHandle bullet_bh = ecs_world.get<RigidBodyDescComponent>(bullet_e)->body_handle;
        STRATUM_EXPECT_TRUE(phys.body_is_trigger(trig_bh));
        STRATUM_EXPECT_EQ(phys.body_collision_layer(trig_bh), 4u);
        STRATUM_EXPECT_EQ(phys.body_collision_mask(trig_bh), 3u);
        STRATUM_EXPECT_TRUE(phys.body_ccd_enabled(bullet_bh));
        STRATUM_EXPECT_EQ(phys.body_collision_layer(bullet_bh), 2u);
        STRATUM_EXPECT_EQ(phys.body_collision_mask(bullet_bh), 5u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_ccd_joint_partner_does_not_mask_wall) {
    {
        PhysicsWorld world;
        world.set_gravity(Vec3::zero());

        // Static sleeve along the rod's trajectory at x = 1.5
        BodyDesc sleeve_d{};
        sleeve_d.type = BodyType::Static;
        sleeve_d.collider = ColliderShape::box(Vec3(0.2f, 0.5f, 0.5f));
        sleeve_d.position = Vec3(1.5f, 0.0f, 0.0f);
        const BodyHandle sleeve_h = world.create_body(sleeve_d);

        // Thin 0.05 m static wall BEHIND the sleeve at x = 3.0 (front face x = 2.975)
        BodyDesc wall_d{};
        wall_d.type = BodyType::Static;
        wall_d.collider = ColliderShape::box(Vec3(0.025f, 2.0f, 2.0f));
        wall_d.position = Vec3(3.0f, 0.0f, 0.0f);
        wall_d.restitution = 0.0f;
        const BodyHandle wall_h = world.create_body(wall_d);

        // Fast 240 m/s CCD rod (4.0 m per 1/60s step -> sweeps past sleeve at 1.5 AND wall at 3.0)
        BodyDesc rod_d{};
        rod_d.type = BodyType::Dynamic;
        rod_d.collider = ColliderShape::box(Vec3(0.15f, 0.15f, 0.15f));
        rod_d.position = Vec3(0.0f, 0.0f, 0.0f);
        rod_d.linear_velocity = Vec3(240.0f, 0.0f, 0.0f);
        rod_d.linear_damping = 0.0f;
        rod_d.angular_damping = 0.0f;
        rod_d.restitution = 0.0f;
        rod_d.enable_ccd = true;
        const BodyHandle rod_h = world.create_body(rod_d);

        // Slider joint with collide_connected = false linking sleeve and rod along +X
        JointDesc slider{};
        slider.type = JointType::Slider;
        slider.body_a = sleeve_h;
        slider.body_b = rod_h;
        slider.local_anchor_a = Vec3(-1.5f, 0.0f, 0.0f);
        slider.local_anchor_b = Vec3::zero();
        slider.local_axis_a = Vec3::unit_x();
        slider.local_axis_b = Vec3::unit_x();
        slider.collide_connected = false;
        const JointHandle jh = world.create_joint(slider);
        STRATUM_EXPECT_TRUE(world.is_valid_joint(jh));

        bool saw_wall_hit = false;
        world.set_collision_callback([&](const ContactEvent& ev) {
            if (!ev.is_trigger &&
                ((ev.body_a == rod_h && ev.body_b == wall_h) ||
                 (ev.body_a == wall_h && ev.body_b == rod_h))) {
                saw_wall_hit = true;
            }
        });

        for (int i = 0; i < 10; ++i) {
            world.step_fixed(1.0f / 60.0f);
            // Rod MUST pass the sleeve at x=1.5 and stop cleanly in front of the thin wall at x=2.975
            STRATUM_EXPECT_TRUE(world.body_position(rod_h).x < 2.975f);
        }
        STRATUM_EXPECT_TRUE(saw_wall_hit);
        STRATUM_EXPECT_NEAR(world.body_position(rod_h).x, 2.825f, 0.06f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(gameplay_static_trigger_and_filter_mutation_wakes_sleepers) {
    // 1. Direct API: set_is_trigger(floor, true) on static box & plane wakes sleeping dynamic boxes
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        BodyDesc floor_box{};
        floor_box.type = BodyType::Static;
        floor_box.collider = ColliderShape::box(Vec3(4.0f, 0.5f, 4.0f));
        floor_box.position = Vec3(0.0f, -0.5f, 0.0f);
        const BodyHandle floor_box_h = world.create_body(floor_box);

        BodyDesc box_a{};
        box_a.type = BodyType::Dynamic;
        box_a.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        box_a.position = Vec3(0.0f, 0.5f, 0.0f);
        box_a.restitution = 0.0f;
        const BodyHandle box_a_h = world.create_body(box_a);

        // Second box stacked on top of box_a (verifies transitive island waking too!)
        BodyDesc box_top = box_a;
        box_top.position = Vec3(0.0f, 1.5f, 0.0f);
        const BodyHandle box_top_h = world.create_body(box_top);

        // Wait until both dynamic boxes fall asleep on the static box floor
        for (int i = 0; i < 120; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_sleeping(box_a_h));
        STRATUM_EXPECT_TRUE(world.is_sleeping(box_top_h));

        // Flip static floor to trigger -> MUST wake sleeping stack and let both fall!
        world.set_is_trigger(floor_box_h, true);
        STRATUM_EXPECT_FALSE(world.is_sleeping(box_a_h));
        STRATUM_EXPECT_FALSE(world.is_sleeping(box_top_h));

        for (int i = 0; i < 45; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.body_position(box_a_h).y < -1.5f);
        STRATUM_EXPECT_TRUE(world.body_position(box_top_h).y < -0.5f);
    }

    // 2. Direct API: set_collision_filter(plane, 1u, 0u) on static plane wakes sleeping dynamic box
    {
        PhysicsWorld world;
        world.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        BodyDesc plane_d{};
        plane_d.type = BodyType::Static;
        plane_d.collider = ColliderShape::plane(Vec3(0.0f, 1.0f, 0.0f), 0.0f);
        const BodyHandle plane_h = world.create_body(plane_d);

        BodyDesc box_d{};
        box_d.type = BodyType::Dynamic;
        box_d.collider = ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        box_d.position = Vec3(0.0f, 0.5f, 0.0f);
        box_d.restitution = 0.0f;
        const BodyHandle box_h = world.create_body(box_d);

        for (int i = 0; i < 120; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.is_sleeping(box_h));

        world.set_collision_filter(plane_h, 1u, 0u);
        STRATUM_EXPECT_FALSE(world.is_sleeping(box_h));

        for (int i = 0; i < 45; ++i) {
            world.step_fixed(1.0f / 60.0f);
        }
        STRATUM_EXPECT_TRUE(world.body_position(box_h).y < -1.5f);
    }

    // 3. ECS sync_from_ecs(): mutating ColliderDescComponent::is_trigger / collision_mask on static floor wakes sleeper
    {
        ecs::World ecs_world;
        PhysicsWorld phys;
        phys.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        const Entity floor_e = ecs_world.create_entity();
        ecs_world.add_component(floor_e, TransformComponent{{0.0f, -0.5f, 0.0f}, Quat::identity(), {1.0f, 1.0f, 1.0f}});
        RigidBodyDescComponent floor_rb{};
        floor_rb.type = BodyType::Static;
        floor_rb.mass = 0.0f;
        ecs_world.add_component(floor_e, floor_rb);
        ColliderDescComponent floor_col{};
        floor_col.shape = ShapeType::Box;
        floor_col.half_extents = {4.0f, 0.5f, 4.0f};
        ecs_world.add_component(floor_e, floor_col);

        const Entity box_e = ecs_world.create_entity();
        ecs_world.add_component(box_e, TransformComponent{{0.0f, 0.5f, 0.0f}, Quat::identity(), {1.0f, 1.0f, 1.0f}});
        RigidBodyDescComponent box_rb{};
        box_rb.type = BodyType::Dynamic;
        box_rb.mass = 1.0f;
        box_rb.restitution = 0.0f;
        ecs_world.add_component(box_e, box_rb);
        ColliderDescComponent box_col{};
        box_col.shape = ShapeType::Box;
        box_col.half_extents = {0.5f, 0.5f, 0.5f};
        ecs_world.add_component(box_e, box_col);

        phys.sync_from_ecs(ecs_world);
        const BodyHandle box_bh = ecs_world.get<RigidBodyDescComponent>(box_e)->body_handle;

        for (int i = 0; i < 120; ++i) {
            phys.step_fixed(1.0f / 60.0f);
            phys.sync_to_ecs(ecs_world);
        }
        STRATUM_EXPECT_TRUE(phys.is_sleeping(box_bh));

        // Mutate static floor via ECS component -> sync_from_ecs MUST wake sleeping box!
        ecs_world.get<ColliderDescComponent>(floor_e)->collision_mask = 0u;
        phys.sync_from_ecs(ecs_world);
        STRATUM_EXPECT_FALSE(phys.is_sleeping(box_bh));

        for (int i = 0; i < 45; ++i) {
            phys.step_fixed(1.0f / 60.0f);
            phys.sync_to_ecs(ecs_world);
        }
        STRATUM_EXPECT_TRUE(ecs_world.get<TransformComponent>(box_e)->position.y < -1.5f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Physics).current_bytes, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
