#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/particle_types.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_transaction.hpp"

#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

using namespace stratum;

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
        path = core::os_temp_dir() /
               ("stratum_particles_cpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

ecs::Entity spawn_emitter_entity(ecs::World& world,
                                 std::string_view name,
                                 Float3 pos,
                                 const ecs::ParticleEmitterComponent& pec) {
    ecs::Entity e = world.create_entity();
    ecs::NameComponent nc{};
    nc.set_name(name);
    world.add_component(e, nc);
    ecs::TransformComponent tf{};
    tf.position = pos;
    tf.dirty = true;
    world.add_component(e, tf);
    world.add_component(e, pec);
    ecs::propagate_transforms(world);
    return e;
}

} // namespace

STRATUM_TEST(rate_burst_all_five_shapes_and_local_vs_world_space) {
    {
        // 1. Continuous spawn rate + initial/periodic burst + manual trigger_burst
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 42u;
        pec.max_particles = 256u;
        pec.spawn_rate = 60.0f; // 1 particle per 1/60s tick
        pec.burst_count = 10u;
        pec.burst_interval = 0.5f;
        pec.lifetime_min = 2.0f;
        pec.lifetime_max = 2.0f;
        pec.shape = static_cast<uint8_t>(particles::EmitterShape::Point);
        pec.speed_min = 2.0f;
        pec.speed_max = 2.0f;
        pec.spread_deg = 0.0f;
        pec.gravity_scale = 0.0f;
        pec.drag = 0.0f;
        const ecs::Entity em_ent = spawn_emitter_entity(world, "RateBurst", {0.0f, 1.0f, 0.0f}, pec);

        particles::ParticleSystemCpu sys;
        // Tick 1: 1 rate + 10 initial burst = 11 spawned
        sys.step(world, 1.0f / 60.0f);
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Particles).current_bytes > 0ULL);
        STRATUM_EXPECT_EQ(sys.stats().particles_alive, 11u);
        STRATUM_EXPECT_EQ(sys.stats().total_spawned, 11ULL);

        // 30 more ticks (0.5s): +30 rate + 10 periodic burst = 51 total
        for (int i = 0; i < 30; ++i) {
            sys.step(world, 1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(sys.stats().total_spawned, 51ULL);

        // Manual triggered burst of 15
        STRATUM_EXPECT_TRUE(sys.trigger_burst(em_ent, 15u));
        sys.step(world, 1.0f / 60.0f);
        STRATUM_EXPECT_EQ(sys.stats().total_spawned, 67ULL); // +1 rate + 15 manual
        sys.clear();
    }

    // 2. Geometric bounds verification for all 5 emitter shapes: Point, Sphere, Cone, Box, Circle
    for (uint8_t shape_idx = 0u; shape_idx <= 4u; ++shape_idx) {
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 1000u + shape_idx;
        pec.max_particles = 128u;
        pec.spawn_rate = 0.0f;
        pec.burst_count = 128u;
        pec.lifetime_min = 2.0f;
        pec.lifetime_max = 2.0f;
        pec.shape = shape_idx;
        pec.shape_radius = 1.5f;
        pec.cone_angle_deg = 30.0f;
        pec.box_extents = {1.0f, 2.0f, 0.5f};
        pec.emit_direction = {0.0f, 1.0f, 0.0f};
        pec.speed_min = 1.0f;
        pec.speed_max = 1.0f;
        pec.spread_deg = 10.0f;
        pec.gravity_scale = 0.0f;
        pec.drag = 0.0f;
        const ecs::Entity e = spawn_emitter_entity(world, "ShapeTest", {0.0f, 0.0f, 0.0f}, pec);

        particles::ParticleSystemCpu sys;
        sys.step(world, 1.0f / 60.0f);
        const auto* rt = sys.find_emitter(e);
        STRATUM_EXPECT_TRUE(rt != nullptr);
        if (!rt) continue;
        STRATUM_EXPECT_EQ(rt->alive_count, 128u);

        float max_rad = 0.0f;
        float max_y = -1e9f;
        float min_y = 1e9f;
        uint32_t valid_dirs = 0u;
        for (uint32_t i = 0u; i < rt->parent_cap; ++i) {
            const auto& p = rt->particles[i];
            STRATUM_EXPECT_TRUE(p.is_alive());
            const Vec3 pos(p.pos_age.x, p.pos_age.y, p.pos_age.z);
            const Vec3 vel(p.vel_lifetime.x, p.vel_lifetime.y, p.vel_lifetime.z);
            const float r = length(pos);
            max_rad = std::max(max_rad, r);
            max_y = std::max(max_y, pos.y);
            min_y = std::min(min_y, pos.y);
            STRATUM_EXPECT_NEAR(length(vel), 1.0f, 1e-4f);

            if (shape_idx == 0u) { // Point
                STRATUM_EXPECT_NEAR(r, 0.0f, 1e-5f);
                if (vel.y >= std::cos(radians(10.5f))) ++valid_dirs;
            } else if (shape_idx == 1u) { // Sphere
                STRATUM_EXPECT_TRUE(r <= pec.shape_radius + 1e-4f);
                ++valid_dirs;
            } else if (shape_idx == 2u) { // Cone
                STRATUM_EXPECT_NEAR(pos.y, 0.0f, 1e-4f);
                STRATUM_EXPECT_TRUE(r <= pec.shape_radius + 1e-4f);
                if (vel.y >= std::cos(radians(30.5f))) ++valid_dirs;
            } else if (shape_idx == 3u) { // Box
                STRATUM_EXPECT_TRUE(std::abs(pos.x) <= pec.box_extents.x + 1e-4f);
                STRATUM_EXPECT_TRUE(std::abs(pos.y) <= pec.box_extents.y + 1e-4f);
                STRATUM_EXPECT_TRUE(std::abs(pos.z) <= pec.box_extents.z + 1e-4f);
                ++valid_dirs;
            } else { // Circle
                STRATUM_EXPECT_NEAR(pos.y, 0.0f, 1e-4f);
                STRATUM_EXPECT_TRUE(r <= pec.shape_radius + 1e-4f);
                ++valid_dirs;
            }
        }
        STRATUM_EXPECT_EQ(valid_dirs, 128u);
        if (shape_idx != 0u) {
            STRATUM_EXPECT_TRUE(max_rad > 0.5f);
        }
        if (shape_idx == 1u || shape_idx == 3u) {
            STRATUM_EXPECT_TRUE(max_y > 0.5f && min_y < -0.5f);
        }
        sys.clear();
    }

    // 3. Local vs World space behavior when moving the emitter after spawn
    {
        ecs::World world;
        ecs::ParticleEmitterComponent p_world{};
        p_world.spawn_rate = 0.0f;
        p_world.burst_count = 4u;
        p_world.speed_min = 0.0f;
        p_world.speed_max = 0.0f;
        p_world.lifetime_min = 2.0f;
        p_world.lifetime_max = 2.0f;
        p_world.space = static_cast<uint8_t>(particles::ParticleSpace::World);
        p_world.blend_mode = static_cast<uint8_t>(particles::ParticleBlendMode::Additive);

        ecs::ParticleEmitterComponent p_local = p_world;
        p_local.space = static_cast<uint8_t>(particles::ParticleSpace::Local);
        p_local.blend_mode = static_cast<uint8_t>(particles::ParticleBlendMode::AlphaBlend);

        const ecs::Entity ew = spawn_emitter_entity(world, "WorldEm", {1.0f, 0.0f, 0.0f}, p_world);
        const ecs::Entity el = spawn_emitter_entity(world, "LocalEm", {1.0f, 0.0f, 0.0f}, p_local);

        particles::ParticleSystemCpu sys;
        sys.step(world, 1.0f / 60.0f, Vec3::zero());

        // Move both emitters by +10 on X
        world.get<ecs::TransformComponent>(ew)->position = {11.0f, 0.0f, 0.0f};
        world.get<ecs::TransformComponent>(ew)->dirty = true;
        world.get<ecs::TransformComponent>(el)->position = {11.0f, 0.0f, 0.0f};
        world.get<ecs::TransformComponent>(el)->dirty = true;
        ecs::propagate_transforms(world);
        sys.step(world, 1.0f / 60.0f, Vec3::zero());

        particles::ParticleRenderData rd;
        sys.build_render_data(Vec3(0.0f, 0.0f, 10.0f), rd);
        STRATUM_EXPECT_EQ(rd.additive_billboards.size(), 4u);
        STRATUM_EXPECT_EQ(rd.alpha_billboards.size(), 4u);
        // World-space particles stayed at x=1; Local-space particles followed emitter to x=11!
        STRATUM_EXPECT_NEAR(rd.additive_billboards[0].pos_age.x, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(rd.alpha_billboards[0].pos_age.x, 11.0f, 1e-4f);
        sys.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gravity_drag_angular_velocity_and_color_size_curves) {
    {
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 77u;
        pec.max_particles = 4u;
        pec.spawn_rate = 0.0f;
        pec.burst_count = 1u;
        pec.lifetime_min = 1.0f;
        pec.lifetime_max = 1.0f;
        pec.shape = static_cast<uint8_t>(particles::EmitterShape::Point);
        pec.emit_direction = {1.0f, 0.0f, 0.0f};
        pec.speed_min = 10.0f;
        pec.speed_max = 10.0f;
        pec.spread_deg = 0.0f;
        pec.gravity_scale = 1.0f;
        pec.drag = 2.0f;
        pec.angular_vel_min = 3.0f;
        pec.angular_vel_max = 3.0f;
        pec.color_key_count = 3u;
        pec.color_keys[0] = {1.0f, 0.0f, 0.0f, 1.0f};
        pec.color_keys[1] = {0.0f, 1.0f, 0.0f, 0.5f};
        pec.color_keys[2] = {0.0f, 0.0f, 1.0f, 0.0f};
        pec.color_times[0] = 0.0f;
        pec.color_times[1] = 0.5f;
        pec.color_times[2] = 1.0f;
        pec.size_key_count = 3u;
        pec.size_keys[0] = 0.2f;
        pec.size_keys[1] = 1.0f;
        pec.size_keys[2] = 0.1f;
        pec.size_times[0] = 0.0f;
        pec.size_times[1] = 0.5f;
        pec.size_times[2] = 1.0f;
        const ecs::Entity e = spawn_emitter_entity(world, "PhysicsCurve", {0.0f, 5.0f, 0.0f}, pec);

        particles::ParticleSystemCpu sys;
        // Tick 0: spawn at age=0
        sys.step(world, 0.1f, Vec3(0.0f, -10.0f, 0.0f));
        const auto* rt = sys.find_emitter(e);
        STRATUM_EXPECT_TRUE(rt != nullptr);
        if (!rt) return;

        const float init_rot = rt->particles[0].size_rot_ang_flags.y;
        STRATUM_EXPECT_NEAR(rt->particles[0].color.x, 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(rt->particles[0].size_rot_ang_flags.x, 0.2f, 1e-5f);

        // Advance 5 steps of 0.1s -> age = 0.5s (exact curve midpoint!)
        for (int s = 0; s < 5; ++s) {
            sys.step(world, 0.1f, Vec3(0.0f, -10.0f, 0.0f));
        }
        const auto& mid = rt->particles[0];
        STRATUM_EXPECT_TRUE(mid.is_alive());
        STRATUM_EXPECT_NEAR(mid.pos_age.w, 0.5f, 1e-5f);
        // Drag slowed X speed below 10.0, gravity accelerated Y downward below 0
        STRATUM_EXPECT_TRUE(mid.vel_lifetime.x < 5.0f && mid.vel_lifetime.x > 0.0f);
        STRATUM_EXPECT_TRUE(mid.vel_lifetime.y < -1.0f);
        STRATUM_EXPECT_TRUE(mid.pos_age.y < 5.0f);
        // Angular velocity rotated by 3.0 * 0.5 = 1.5 rad
        STRATUM_EXPECT_NEAR(mid.size_rot_ang_flags.y - init_rot, 1.5f, 1e-4f);
        // Color & size curves evaluated at t = 0.5 -> green (0,1,0,0.5) and size 1.0!
        STRATUM_EXPECT_NEAR(mid.color.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(mid.color.y, 1.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(mid.color.w, 0.5f, 1e-4f);
        STRATUM_EXPECT_NEAR(mid.size_rot_ang_flags.x, 1.0f, 1e-4f);

        // Advance past lifetime (another 0.6s) -> particle expires cleanly
        for (int s = 0; s < 6; ++s) {
            sys.step(world, 0.1f, Vec3(0.0f, -10.0f, 0.0f));
        }
        STRATUM_EXPECT_EQ(rt->alive_count, 0u);
        sys.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(sub_emitters_on_death_on_birth_and_named_target) {
    // 1. Inline OnDeath sub-emitter spawns sparks at exact parent death location
    {
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 505u;
        pec.max_particles = 16u;
        pec.spawn_rate = 0.0f;
        pec.burst_count = 4u;
        pec.lifetime_min = 0.25f;
        pec.lifetime_max = 0.25f;
        pec.emit_direction = {0.0f, 1.0f, 0.0f};
        pec.speed_min = 4.0f;
        pec.speed_max = 4.0f;
        pec.spread_deg = 0.0f;
        pec.gravity_scale = 0.0f;
        pec.drag = 0.0f;
        pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnDeath);
        pec.sub_emitter_count = 3u;
        pec.sub_emitter_lifetime_min = 0.4f;
        pec.sub_emitter_lifetime_max = 0.4f;
        const ecs::Entity e = spawn_emitter_entity(world, "FireDeath", {0.0f, 0.0f, 0.0f}, pec);

        particles::ParticleSystemCpu sys;
        sys.step(world, 0.05f, Vec3::zero()); // Spawn 4 parents
        STRATUM_EXPECT_EQ(sys.stats().particles_alive, 4u);
        STRATUM_EXPECT_EQ(sys.stats().sub_emits, 0ULL);

        // 5 ticks * 0.05 = 0.25s -> all 4 parents die at y ~ 0.8m and trigger 4 * 3 = 12 sparks!
        for (int i = 0; i < 5; ++i) {
            sys.step(world, 0.05f, Vec3::zero());
        }
        STRATUM_EXPECT_EQ(sys.stats().sub_emits, 12ULL);
        STRATUM_EXPECT_EQ(sys.stats().particles_alive, 12u);

        const auto* rt = sys.find_emitter(e);
        STRATUM_EXPECT_TRUE(rt != nullptr);
        if (rt) {
            uint32_t sub_alive = 0u;
            for (size_t i = rt->parent_cap; i < rt->particles.size(); ++i) {
                if (rt->particles[i].is_alive()) {
                    STRATUM_EXPECT_TRUE(rt->particles[i].is_sub_particle());
                    STRATUM_EXPECT_TRUE(rt->particles[i].pos_age.y > 0.7f);
                    ++sub_alive;
                }
            }
            STRATUM_EXPECT_EQ(sub_alive, 12u);
        }
        sys.clear();
    }

    // 2. Inline OnBirth sub-emitter fires immediately on spawn with zero infinite recursion
    {
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 606u;
        pec.max_particles = 8u;
        pec.spawn_rate = 0.0f;
        pec.burst_count = 3u;
        pec.lifetime_min = 1.0f;
        pec.lifetime_max = 1.0f;
        pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnBirth);
        pec.sub_emitter_count = 2u;
        pec.sub_emitter_lifetime_min = 0.5f;
        pec.sub_emitter_lifetime_max = 0.5f;
        (void)spawn_emitter_entity(world, "BirthFlash", {2.0f, 1.0f, 0.0f}, pec);

        particles::ParticleSystemCpu sys;
        sys.step(world, 1.0f / 60.0f, Vec3::zero());
        STRATUM_EXPECT_EQ(sys.stats().sub_emits, 6ULL);        // 3 parents * 2 children
        STRATUM_EXPECT_EQ(sys.stats().particles_alive, 9u);    // 3 parents + 6 children
        sys.clear();
    }

    // 3. Cross-emitter named sub-emitter target (`sub_emitter_target`)
    {
        ecs::World world;
        ecs::ParticleEmitterComponent parent_pec{};
        parent_pec.max_particles = 8u;
        parent_pec.spawn_rate = 0.0f;
        parent_pec.burst_count = 2u;
        parent_pec.lifetime_min = 0.1f;
        parent_pec.lifetime_max = 0.1f;
        parent_pec.emit_direction = {1.0f, 0.0f, 0.0f};
        parent_pec.speed_min = 10.0f;
        parent_pec.speed_max = 10.0f;
        parent_pec.spread_deg = 0.0f;
        parent_pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnDeath);
        parent_pec.sub_emitter_count = 5u;
        parent_pec.sub_emitter_target = "SparkTarget";

        ecs::ParticleEmitterComponent child_pec{};
        child_pec.max_particles = 32u;
        child_pec.spawn_rate = 0.0f;
        child_pec.burst_count = 0u;
        child_pec.lifetime_min = 1.0f;
        child_pec.lifetime_max = 1.0f;

        (void)spawn_emitter_entity(world, "Rocket", {0.0f, 0.0f, 0.0f}, parent_pec);
        const ecs::Entity target_e = spawn_emitter_entity(world, "SparkTarget", {-99.0f, 0.0f, 0.0f}, child_pec);

        particles::ParticleSystemCpu sys;
        sys.step(world, 0.05f, Vec3::zero()); // Spawn 2 rockets
        sys.step(world, 0.05f, Vec3::zero()); // Advance to x=0.5
        sys.step(world, 0.05f, Vec3::zero()); // Die -> burst 10 sparks on SparkTarget at x=0.5!

        const auto* target_rt = sys.find_emitter(target_e);
        STRATUM_EXPECT_TRUE(target_rt != nullptr);
        if (target_rt) {
            STRATUM_EXPECT_EQ(target_rt->alive_count, 10u);
            STRATUM_EXPECT_NEAR(target_rt->particles[0].pos_age.x, 0.5f, 0.05f);
        }
        sys.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ribbon_trail_mesh_generation_taper_and_expiry) {
    {
        particles::RibbonTrailConfig cfg{};
        cfg.enabled = true;
        cfg.max_points = 12u;
        cfg.lifetime_sec = 0.4f;
        cfg.min_vertex_distance = 0.1f;
        cfg.width_start = 0.6f;
        cfg.width_end = 0.06f;
        cfg.color_start = {1.0f, 0.9f, 0.2f, 1.0f};
        cfg.color_end = {0.8f, 0.1f, 0.0f, 0.1f};

        particles::RibbonTrail trail;
        for (int i = 0; i < 10; ++i) {
            trail.step(Vec3(static_cast<float>(i) * 0.25f, 1.0f, 0.0f), 0.02f, cfg);
        }
        STRATUM_EXPECT_EQ(trail.point_count(), 10u);
        STRATUM_EXPECT_EQ(trail.vertex_count(), 20u);

        particles::ParticleVec<particles::RibbonVertex> verts;
        particles::ParticleVec<uint32_t> indices;
        trail.build_mesh(Vec3(1.0f, 1.0f, 8.0f), cfg, verts, indices);
        STRATUM_EXPECT_EQ(verts.size(), 20u);
        STRATUM_EXPECT_EQ(indices.size(), 9u * 6u);

        // Head (last 2 verts, u=0) must be wider & higher alpha than tail (first 2 verts, u=1)!
        const Vec3 tail_l(verts[0].position);
        const Vec3 tail_r(verts[1].position);
        const Vec3 head_l(verts[18].position);
        const Vec3 head_r(verts[19].position);
        STRATUM_EXPECT_NEAR(verts[0].u, 1.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(verts[18].u, 0.0f, 1e-5f);
        STRATUM_EXPECT_TRUE(length(head_r - head_l) > length(tail_r - tail_l) * 2.0f);
        STRATUM_EXPECT_TRUE(verts[18].color.w > verts[0].color.w);

        // Advance time beyond lifetime without moving -> all points expire cleanly!
        for (int i = 0; i < 30; ++i) {
            trail.update_age_only(0.02f);
        }
        STRATUM_EXPECT_EQ(trail.point_count(), 0u);
        STRATUM_EXPECT_EQ(trail.vertex_count(), 0u);

        verts.clear();
        indices.clear();
        trail.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(determinism_30_60_120_fps_pause_and_time_scale) {
    auto run_fixed_clock_sim = [](uint32_t frame_hz,
                                  uint32_t seed,
                                  float time_scale,
                                  bool pause_second_half,
                                  particles::ParticleSystemStats& out_stats) -> uint64_t {
        ecs::World world;
        ecs::ParticleEmitterComponent pec{};
        pec.seed = seed;
        pec.max_particles = 128u;
        pec.spawn_rate = 45.0f;
        pec.burst_count = 16u;
        pec.burst_interval = 0.4f;
        pec.lifetime_min = 0.25f;
        pec.lifetime_max = 0.50f;
        pec.shape = static_cast<uint8_t>(particles::EmitterShape::Cone);
        pec.cone_angle_deg = 22.0f;
        pec.gravity_scale = 0.35f;
        pec.drag = 0.4f;
        pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnDeath);
        pec.sub_emitter_count = 2u;
        pec.ribbon_enabled = true;
        pec.ribbon_max_points = 32u;
        pec.ribbon_lifetime = 0.8f;
        pec.ribbon_min_dist = 0.04f;
        const ecs::Entity ent = spawn_emitter_entity(world, "DetEmitter", {0.0f, 1.0f, 0.0f}, pec);

        runtime::SimulationClock clock;
        runtime::SimulationClockConfig ccfg{};
        ccfg.fixed_dt = 1.0 / 60.0;
        ccfg.time_scale = time_scale;
        clock.configure(ccfg);

        particles::ParticleSystemCpu sys;
        float t = 0.0f;
        const float raw_dt = 1.0f / static_cast<float>(frame_hz);
        for (uint32_t f = 0u; f < frame_hz; ++f) {
            if (pause_second_half && f >= frame_hz / 2u) {
                clock.set_paused(true);
            }
            (void)clock.step(raw_dt, [&](float fixed_dt) {
                t += fixed_dt;
                if (auto* tf = world.get<ecs::TransformComponent>(ent)) {
                    tf->position = {std::sin(t * 3.0f) * 2.0f, 1.0f + t * 0.4f, std::cos(t * 3.0f) * 2.0f};
                    tf->dirty = true;
                }
                ecs::propagate_transforms(world);
                sys.step(world, fixed_dt, Vec3(0.0f, -9.81f, 0.0f));
            });
        }

        out_stats = sys.stats();
        const uint64_t h = sys.compute_state_hash();
        sys.clear();
        return h;
    };

    particles::ParticleSystemStats s30{}, s60{}, s120{}, s_other_seed{}, s_paused{}, s_half{};
    const uint64_t h30 = run_fixed_clock_sim(30u, 9001u, 1.0f, false, s30);
    const uint64_t h60 = run_fixed_clock_sim(60u, 9001u, 1.0f, false, s60);
    const uint64_t h120 = run_fixed_clock_sim(120u, 9001u, 1.0f, false, s120);
    const uint64_t h_seed2 = run_fixed_clock_sim(60u, 9002u, 1.0f, false, s_other_seed);
    const uint64_t h_paused = run_fixed_clock_sim(60u, 9001u, 1.0f, true, s_paused);
    const uint64_t h_half = run_fixed_clock_sim(60u, 9001u, 0.5f, false, s_half);

    // 30 / 60 / 120 FPS MUST produce bit-exact identical state hash, counts, sub-emits, & ribbons!
    STRATUM_EXPECT_EQ(h30, h60);
    STRATUM_EXPECT_EQ(h120, h60);
    STRATUM_EXPECT_EQ(s30.particles_alive, s60.particles_alive);
    STRATUM_EXPECT_EQ(s120.particles_alive, s60.particles_alive);
    STRATUM_EXPECT_EQ(s30.sub_emits, s60.sub_emits);
    STRATUM_EXPECT_EQ(s120.sub_emits, s60.sub_emits);
    STRATUM_EXPECT_EQ(s30.ribbon_verts, s60.ribbon_verts);
    STRATUM_EXPECT_EQ(s120.ribbon_verts, s60.ribbon_verts);
    STRATUM_EXPECT_TRUE(s60.particles_alive > 20u);
    STRATUM_EXPECT_TRUE(s60.sub_emits > 10ULL);
    STRATUM_EXPECT_TRUE(s60.ribbon_verts >= 16u);

    // Different seed produces distinct trajectory hash
    STRATUM_EXPECT_NE(h_seed2, h60);

    // Paused second half == half time_scale (both execute 30 fixed ticks over 1.0s)!
    STRATUM_EXPECT_EQ(h_paused, h_half);
    STRATUM_EXPECT_NE(h_paused, h60);

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(stscene_stprefab_staged_scene_and_mcp_particle_roundtrip) {
    TempDirGuard tmp("scene_mcp");

    {
        // 1. .stscene DSL + JSON + StagedScene roundtrip
        const std::string dsl = R"stscene(
scene "ParticleSchemaTest" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 1, 0] }
  entity "Brazier" {
    pos: [-2, 1.5, 0]
    particle_emitter: {
      seed: 777, max_particles: 128, spawn_rate: 40, burst_count: 12, burst_interval: 0.8,
      lifetime_min: 0.4, lifetime_max: 0.9, shape: cone, shape_radius: 0.25, cone_angle_deg: 20,
      emit_direction: [0, 1, 0], speed_min: 1.5, speed_max: 3.0, spread_deg: 12,
      gravity_scale: -0.2, drag: 0.3, space: world, blend_mode: additive, soft_fade_dist: 0.5,
      color_curve: [[1, 0.9, 0.5, 1], [1, 0.4, 0.1, 0.7], [0.2, 0.05, 0.0, 0]],
      size_curve: [0.15, 0.35, 0.05],
      sub_emitter_trigger: on_death, sub_emitter_count: 4,
      ribbon_enabled: true, ribbon_max_points: 24, ribbon_lifetime: 0.75,
      ribbon_width_start: 0.3, ribbon_width_end: 0.02,
      texture_uri: "tex://white"
    }
  }
}
)stscene";

        auto parsed = scene::parse_stscene(dsl);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (!parsed) return;
        STRATUM_EXPECT_TRUE(scene::validate_scene(*parsed).has_value());

        const std::string formatted = scene::format_stscene(*parsed);
        auto reparsed = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(reparsed.has_value());
        if (reparsed) {
            STRATUM_EXPECT_TRUE(*reparsed == *parsed);
        }

        const scene::JsonValue j = scene::scene_to_json(*parsed);
        auto from_j = scene::scene_from_json(j);
        STRATUM_EXPECT_TRUE(from_j.has_value());
        if (from_j) {
            STRATUM_EXPECT_TRUE(*from_j == *parsed);
        }

        // Instantiate via StagedScene and verify ParticleEmitterComponent + texture asset tracking
        ecs::World world;
        assets::AssetRegistry assets;
        auto staged = scene::StagedScene::stage_document(*parsed, assets);
        STRATUM_EXPECT_TRUE(staged.has_value());
        auto emap = staged->commit_instantiate(world);
        STRATUM_EXPECT_TRUE(emap.has_value());
        const ecs::Entity brazier = emap->entities.at("Brazier");
        const auto* pec = world.get<ecs::ParticleEmitterComponent>(brazier);
        STRATUM_EXPECT_TRUE(pec != nullptr);
        if (pec) {
            STRATUM_EXPECT_EQ(pec->seed, 777u);
            STRATUM_EXPECT_EQ(pec->max_particles, 128u);
            STRATUM_EXPECT_NEAR(pec->spawn_rate, 40.0f, 1e-5f);
            STRATUM_EXPECT_EQ(pec->shape, 2u);
            STRATUM_EXPECT_EQ(pec->sub_emitter_trigger, 1u);
            STRATUM_EXPECT_EQ(pec->sub_emitter_count, 4u);
            STRATUM_EXPECT_TRUE(pec->ribbon_enabled);
            STRATUM_EXPECT_TRUE(pec->texture_asset_id != 0u);

            std::unordered_set<uint64_t> used_meshes, used_textures;
            scene::collect_world_asset_refs(world, used_meshes, used_textures);
            STRATUM_EXPECT_TRUE(used_textures.contains(pec->texture_asset_id));
        }

        // 2. .stprefab with particle_emitter.* overrides
        const auto prefab_path = tmp.path / "torch.stprefab";
        {
            std::ofstream ofs(prefab_path, std::ios::binary | std::ios::trunc);
            ofs << R"stprefab(
prefab "Torch" {
  version: 2
  entity "Flame" {
    pos: [0, 1, 0]
    particle_emitter: { spawn_rate: 20, shape: cone, blend_mode: additive }
  }
}
)stprefab";
        }
        const std::string pscene_txt = R"stscene(
scene "PrefabVfxScene" {
  version: 2
  prefab_instance "MainTorch" {
    prefab: "torch.stprefab"
    pos: [3, 0, -1]
    override { target: "Flame", field: "particle_emitter.spawn_rate", value: 90 }
    override { target: "Flame", field: "particle_emitter.sub_emitter_trigger", value: "on_death" }
    override { target: "Flame", field: "particle_emitter.ribbon_enabled", value: true }
  }
}
)stscene";
        auto pdoc = scene::parse_stscene(pscene_txt);
        STRATUM_EXPECT_TRUE(pdoc.has_value());
        auto resolved = scene::resolve_scene_prefabs(*pdoc, tmp.path, nullptr);
        STRATUM_EXPECT_TRUE(resolved.has_value());
        if (resolved) {
            STRATUM_EXPECT_EQ(resolved->expanded_doc.entities.size(), 1u);
            const auto& pe = resolved->expanded_doc.entities[0].particle_emitter;
            STRATUM_EXPECT_TRUE(pe.has_value());
            if (pe) {
                STRATUM_EXPECT_NEAR(pe->spawn_rate, 90.0f, 1e-4f);
                STRATUM_EXPECT_EQ(pe->sub_emitter_trigger, 1u);
                STRATUM_EXPECT_TRUE(pe->ribbon_enabled);
            }
        }

        // 3. Rank 10 MCP AuthoringSession: scene.query, scene.patch, scene.diff, runtime.inspect
        const auto mcp_scene_path = tmp.path / "mcp_vfx.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stscene(mcp_scene_path, *parsed).has_value());

        mcp::AuthoringSession session;
        STRATUM_EXPECT_TRUE(session.load_scene(mcp_scene_path).has_value());

        // scene.query filtering by component == "particle_emitter"
        {
            scene::JsonValue q_args = scene::JsonValue::make_object();
            q_args.set("component", "particle_emitter");
            auto qres = session.call_tool("scene.query", q_args);
            STRATUM_EXPECT_TRUE(qres.has_value());
            if (qres) {
                STRATUM_EXPECT_EQ(static_cast<int>(qres->find("entity_count")->number_val), 1);
            }
        }

        // scene.patch: mutate Brazier.particle_emitter.spawn_rate + add new emitter entity via add_component
        {
            scene::JsonValue ops = scene::JsonValue::make_array();
            {
                scene::JsonValue op = scene::JsonValue::make_object();
                op.set("op", "set");
                op.set("entity", "Brazier");
                op.set("field", "particle_emitter.spawn_rate");
                op.set("value", 75.0);
                ops.push_back(std::move(op));
            }
            {
                scene::JsonValue op = scene::JsonValue::make_object();
                op.set("op", "add");
                op.set("name", "ArcaneSpark");
                scene::JsonValue pos = scene::JsonValue::make_array();
                pos.push_back(2.0); pos.push_back(1.0); pos.push_back(0.0);
                op.set("pos", std::move(pos));
                ops.push_back(std::move(op));
            }
            {
                scene::JsonValue op = scene::JsonValue::make_object();
                op.set("op", "add_component");
                op.set("entity", "ArcaneSpark");
                op.set("component", "particle_emitter");
                scene::JsonValue data = scene::JsonValue::make_object();
                data.set("shape", "sphere");
                data.set("burst_count", 32.0);
                data.set("blend_mode", "alpha");
                op.set("data", std::move(data));
                ops.push_back(std::move(op));
            }
            scene::JsonValue patch_args = scene::JsonValue::make_object();
            patch_args.set("ops", std::move(ops));
            auto pres = session.call_tool("scene.patch", patch_args);
            STRATUM_EXPECT_TRUE(pres.has_value());
        }

        // scene.diff against disk detects modified Brazier + added ArcaneSpark
        {
            scene::JsonValue d_args = scene::JsonValue::make_object();
            d_args.set("against", "disk");
            auto dres = session.call_tool("scene.diff", d_args);
            STRATUM_EXPECT_TRUE(dres.has_value());
            if (dres) {
                STRATUM_EXPECT_TRUE(dres->find("has_changes")->bool_val);
                STRATUM_EXPECT_EQ(dres->find("added_entities")->array_val.size(), 1u);
                STRATUM_EXPECT_EQ(dres->find("modified_entities")->array_val.size(), 1u);
            }
        }

        // runtime.inspect reports particle_emitter component on live ECS entities
        {
            scene::JsonValue i_args = scene::JsonValue::make_object();
            i_args.set("entity", "ArcaneSpark");
            auto ires = session.call_tool("runtime.inspect", i_args);
            STRATUM_EXPECT_TRUE(ires.has_value());
            if (ires) {
                const auto* ents = ires->find("entities");
                STRATUM_EXPECT_TRUE(ents && ents->is_array() && ents->array_val.size() == 1u);
                if (ents && ents->array_val.size() == 1u) {
                    const auto* pej = ents->array_val[0].find("particle_emitter");
                    STRATUM_EXPECT_TRUE(pej && pej->is_object());
                    if (pej) {
                        STRATUM_EXPECT_EQ(pej->find("shape")->string_val, std::string("sphere"));
                        STRATUM_EXPECT_EQ(pej->find("blend_mode")->string_val, std::string("alpha"));
                        STRATUM_EXPECT_EQ(static_cast<uint32_t>(pej->find("burst_count")->number_val), 32u);
                    }
                }
            }
        }

        world.clear();
        assets.clear();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(hostile_nan_inf_huge_rate_tiny_interval_and_validation_guards) {
    {
        ecs::World world;
        ecs::ParticleEmitterComponent hostile{};
        hostile.max_particles = 32u;
        hostile.spawn_rate = 1.0e12f; // Huge rate that would overflow uint32 without clamping!
        hostile.burst_count = 999999u;
        hostile.burst_interval = 1e-4f; // Tiny interval with large dt must not hang or overflow!
        hostile.lifetime_min = std::numeric_limits<float>::quiet_NaN();
        hostile.lifetime_max = std::numeric_limits<float>::infinity();
        hostile.shape = 99u; // Invalid shape enum -> fallback Point
        hostile.shape_radius = -5.0f;
        hostile.speed_min = std::numeric_limits<float>::quiet_NaN();
        hostile.speed_max = std::numeric_limits<float>::infinity();
        hostile.gravity_scale = std::numeric_limits<float>::quiet_NaN();
        hostile.drag = -2.0f;
        hostile.sub_emitter_trigger = 1u;
        hostile.sub_emitter_count = 999u; // Clamped to kMaxSubSlotsPerParent (8)
        hostile.ribbon_enabled = true;
        hostile.ribbon_max_points = 99999u; // Clamped to kMaxRibbonPoints (256)
        hostile.ribbon_lifetime = std::numeric_limits<float>::quiet_NaN();
        const ecs::Entity e = spawn_emitter_entity(world, "Hostile", {0.0f, 1.0f, 0.0f}, hostile);

        particles::ParticleSystemCpu sys;
        // Negative / NaN / Inf dt must be harmless no-ops; huge dt must remain finite without UBSan overflow!
        sys.step(world, -1.0f);
        sys.step(world, std::numeric_limits<float>::quiet_NaN());
        sys.step(world, std::numeric_limits<float>::infinity());
        sys.step(world, 10.0f);
        sys.step(world, 0.05f);

        const auto* rt = sys.find_emitter(e);
        STRATUM_EXPECT_TRUE(rt != nullptr);
        if (rt) {
            STRATUM_EXPECT_TRUE(rt->alive_count <= rt->parent_cap * (1u + rt->sub_slots));
            for (const auto& p : rt->particles) {
                if (p.is_alive()) {
                    STRATUM_EXPECT_TRUE(std::isfinite(p.pos_age.x) && std::isfinite(p.pos_age.y) && std::isfinite(p.pos_age.z));
                    STRATUM_EXPECT_TRUE(std::isfinite(p.vel_lifetime.x) && std::isfinite(p.vel_lifetime.y) && std::isfinite(p.vel_lifetime.z));
                    STRATUM_EXPECT_TRUE(std::isfinite(p.size_rot_ang_flags.x));
                }
            }
        }
        sys.clear();
    }

    // Scene validator rejects invalid particle_emitter fields cleanly
    {
        auto bad_zero_max = scene::parse_stscene(R"(
scene "BadMax" {
  entity "E" { particle_emitter: { max_particles: 0 } }
})");
        STRATUM_EXPECT_TRUE(bad_zero_max.has_value());
        if (bad_zero_max) {
            STRATUM_EXPECT_FALSE(scene::validate_scene(*bad_zero_max).has_value());
        }

        auto bad_life = scene::parse_stscene(R"(
scene "BadLife" {
  entity "E" { particle_emitter: { lifetime_min: 2.0, lifetime_max: 0.5 } }
})");
        STRATUM_EXPECT_TRUE(bad_life.has_value());
        if (bad_life) {
            STRATUM_EXPECT_FALSE(scene::validate_scene(*bad_life).has_value());
        }

        auto bad_sub = scene::parse_stscene(R"(
scene "BadSub" {
  entity "E" { particle_emitter: { sub_emitter_trigger: on_death, sub_emitter_count: 64 } }
})");
        STRATUM_EXPECT_TRUE(bad_sub.has_value());
        if (bad_sub) {
            STRATUM_EXPECT_FALSE(scene::validate_scene(*bad_sub).has_value());
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_parent_rotation_ribbon_nan_burst_saturation_and_hostile_step) {
    // 1. Parented rotated emitter inherits parent world rotation (both propagated & dirty)
    {
        for (bool propagate : {true, false}) {
            ecs::World world;
            const ecs::Entity parent = world.create_entity();
            ecs::NameComponent pnc{};
            pnc.set_name("RotParent");
            world.add_component(parent, pnc);
            world.add_component(parent, ecs::TransformComponent{
                .position = {1.0f, 2.0f, 0.0f},
                .rotation = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(90.0f)),
                .scale = {1.0f, 1.0f, 1.0f}
            });

            const ecs::Entity child = world.create_entity();
            ecs::NameComponent cnc{};
            cnc.set_name("RotChild");
            world.add_component(child, cnc);
            world.add_component(child, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .rotation = Quat::identity(),
                .scale = {1.0f, 1.0f, 1.0f}
            });
            ecs::ParticleEmitterComponent pec{};
            pec.seed = 42u;
            pec.max_particles = 8u;
            pec.spawn_rate = 0.0f;
            pec.burst_count = 4u;
            pec.lifetime_min = 2.0f;
            pec.lifetime_max = 2.0f;
            pec.shape = static_cast<uint8_t>(particles::EmitterShape::Point);
            pec.emit_direction = {0.0f, 1.0f, 0.0f};
            pec.speed_min = 10.0f;
            pec.speed_max = 10.0f;
            pec.spread_deg = 0.0f;
            pec.gravity_scale = 0.0f;
            pec.drag = 0.0f;
            pec.space = static_cast<uint8_t>(particles::ParticleSpace::World);
            world.add_component(child, pec);

            ecs::attach_child(world, child, parent);
            if (propagate) {
                ecs::propagate_transforms(world);
            }

            particles::ParticleSystemCpu sys;
            sys.step(world, 0.016f, Vec3::zero());
            const auto* rt = sys.find_emitter(child);
            STRATUM_EXPECT_TRUE(rt != nullptr);
            STRATUM_EXPECT_EQ(rt->alive_count, 4u);
            for (uint32_t i = 0u; i < 4u; ++i) {
                const auto& p = rt->particles[i];
                STRATUM_EXPECT_TRUE(p.is_alive());
                STRATUM_EXPECT_NEAR(p.pos_age.x, 1.0f, 1e-3f);
                STRATUM_EXPECT_NEAR(p.pos_age.y, 2.0f, 1e-3f);
                STRATUM_EXPECT_NEAR(p.vel_lifetime.x, -10.0f, 1e-3f);
                STRATUM_EXPECT_NEAR(p.vel_lifetime.y, 0.0f, 1e-3f);
                STRATUM_EXPECT_NEAR(p.vel_lifetime.z, 0.0f, 1e-3f);
            }
            sys.clear();
        }
    }

    // 4. RibbonTrail NaN/Inf dt & world_pos guards
    {
        particles::RibbonTrailConfig rcfg{};
        rcfg.enabled = true;
        rcfg.max_points = 16u;
        rcfg.lifetime_sec = 0.5f;
        rcfg.min_vertex_distance = 0.1f;

        particles::RibbonTrail trail;
        trail.step(Vec3(0.0f, 0.0f, 0.0f), 0.05f, rcfg);
        trail.step(Vec3(1.0f, 0.0f, 0.0f), 0.05f, rcfg);
        trail.step(Vec3(2.0f, 0.0f, 0.0f), 0.05f, rcfg);
        STRATUM_EXPECT_EQ(trail.point_count(), 3u);

        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        trail.step(Vec3(nan_f, 0.0f, 0.0f), 0.05f, rcfg);
        trail.step(Vec3(inf_f, 0.0f, 0.0f), 0.05f, rcfg);
        trail.update_age_only(nan_f);
        trail.update_age_only(inf_f);
        STRATUM_EXPECT_EQ(trail.point_count(), 3u);

        particles::ParticleVec<particles::RibbonVertex> verts;
        particles::ParticleVec<uint32_t> indices;
        trail.build_mesh(Vec3(nan_f, nan_f, nan_f), rcfg, verts, indices);
        STRATUM_EXPECT_EQ(verts.size(), 6u);
        for (const auto& v : verts) {
            STRATUM_EXPECT_TRUE(std::isfinite(v.position.x) && std::isfinite(v.position.y) && std::isfinite(v.position.z));
            STRATUM_EXPECT_TRUE(std::isfinite(v.color.w));
        }

        // Points still expire cleanly after lifetime elapses
        trail.update_age_only(1.0f);
        STRATUM_EXPECT_EQ(trail.point_count(), 0u);
    }

    // 5. trigger_burst uint32 saturation, pre-sync queueing, and disabled-emitter parity
    {
        ecs::World world;
        ecs::ParticleEmitterComponent en_cfg{};
        en_cfg.max_particles = 16u;
        en_cfg.spawn_rate = 0.0f;
        en_cfg.burst_count = 0u;
        en_cfg.lifetime_min = 2.0f;
        en_cfg.lifetime_max = 2.0f;
        en_cfg.enabled = true;
        const ecs::Entity e_pre = spawn_emitter_entity(world, "PreSync", {0.0f, 0.0f, 0.0f}, en_cfg);
        const ecs::Entity e_sat = spawn_emitter_entity(world, "SatBurst", {1.0f, 0.0f, 0.0f}, en_cfg);

        ecs::ParticleEmitterComponent dis_cfg = en_cfg;
        dis_cfg.enabled = false;
        const ecs::Entity e_dis = spawn_emitter_entity(world, "Disabled", {2.0f, 0.0f, 0.0f}, dis_cfg);

        particles::ParticleSystemCpu sys;
        // Pre-sync burst queued BEFORE first step/sync_from_ecs must NOT be dropped!
        STRATUM_EXPECT_TRUE(sys.trigger_burst(e_pre, 6u));
        // uint32 overflow saturation: 0xFFFFFFFFu + 1u must saturate and spawn parent_cap (16), NOT wrap to 0!
        STRATUM_EXPECT_TRUE(sys.trigger_burst(e_sat, 0xFFFFFFFFu));
        STRATUM_EXPECT_TRUE(sys.trigger_burst(e_sat, 1u));
        // Disabled emitter ignores bursts (matches GPU behavior)
        STRATUM_EXPECT_TRUE(sys.trigger_burst(e_dis, 10u));

        sys.step(world, 0.016f);
        STRATUM_EXPECT_EQ(sys.find_emitter(e_pre)->alive_count, 6u);
        STRATUM_EXPECT_EQ(sys.find_emitter(e_sat)->alive_count, 16u);
        STRATUM_EXPECT_EQ(sys.find_emitter(e_dis)->alive_count, 0u);
        sys.clear();
    }

    // 6. Hostile NaN/Inf transforms, zero/NaN quaternion, non-finite gravity, and huge dt (1e20f, drag=0)
    {
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();

        ecs::World world;
        const ecs::Entity e = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("HostileTf");
        world.add_component(e, nc);
        ecs::TransformComponent tf{};
        tf.position = {nan_f, inf_f, 1.0e30f};
        tf.rotation = Quat(0.0f, 0.0f, 0.0f, 0.0f);
        tf.scale = {nan_f, inf_f, 0.0f};
        tf.world_matrix.cols[3] = Vec4(nan_f, inf_f, nan_f, 1.0f);
        tf.dirty = false;
        world.add_component(e, tf);

        ecs::ParticleEmitterComponent pec{};
        pec.max_particles = 24u;
        pec.spawn_rate = 100.0f;
        pec.burst_count = 8u;
        pec.lifetime_min = 10.0f;
        pec.lifetime_max = 10.0f;
        pec.gravity_scale = 1.0f;
        pec.drag = 0.0f;
        pec.ribbon_enabled = true;
        world.add_component(e, pec);

        particles::ParticleSystemCpu sys;
        sys.step(world, 0.05f, Vec3(nan_f, inf_f, -inf_f));
        sys.step(world, 1.0e20f, Vec3(0.0f, -9.81f, 0.0f));
        sys.step(world, 0.05f, Vec3(0.0f, -1.0e35f, 0.0f));

        const auto* rt = sys.find_emitter(e);
        STRATUM_EXPECT_TRUE(rt != nullptr);
        for (const auto& p : rt->particles) {
            if (p.is_alive()) {
                STRATUM_EXPECT_TRUE(std::isfinite(p.pos_age.x) && std::isfinite(p.pos_age.y) && std::isfinite(p.pos_age.z));
                STRATUM_EXPECT_TRUE(std::isfinite(p.vel_lifetime.x) && std::isfinite(p.vel_lifetime.y) && std::isfinite(p.vel_lifetime.z));
                STRATUM_EXPECT_TRUE(std::isfinite(p.size_rot_ang_flags.x) && std::isfinite(p.size_rot_ang_flags.y));
            }
        }
        sys.clear();
    }

    // 7. Scene curve monotonicity, curve/times length-mismatch rejection, and lossless DSL/JSON roundtrip
    {
        auto non_mono_c = scene::parse_stscene(R"(
scene "NonMonoColor" {
  entity "E" {
    particle_emitter: {
      color_curve: [[1,1,1,1], [1,0,0,1], [0,0,0,0]],
      color_times: [0.0, 0.8, 0.2]
    }
  }
})");
        STRATUM_EXPECT_TRUE(non_mono_c.has_value());
        if (non_mono_c) {
            STRATUM_EXPECT_FALSE(scene::validate_scene(*non_mono_c).has_value());
        }

        auto non_mono_s = scene::parse_stscene(R"(
scene "NonMonoSize" {
  entity "E" {
    particle_emitter: {
      size_curve: [0.1, 0.4, 0.2],
      size_times: [0.0, 0.9, 0.1]
    }
  }
})");
        STRATUM_EXPECT_TRUE(non_mono_s.has_value());
        if (non_mono_s) {
            STRATUM_EXPECT_FALSE(scene::validate_scene(*non_mono_s).has_value());
        }

        // Mismatched lengths rejected by DSL parser
        auto mismatch_dsl_c = scene::parse_stscene(R"(
scene "MismatchC" {
  entity "E" {
    particle_emitter: {
      color_curve: [[1,1,1,1], [0,0,0,0]],
      color_times: [0.0, 0.5, 1.0]
    }
  }
})");
        STRATUM_EXPECT_FALSE(mismatch_dsl_c.has_value());

        auto mismatch_dsl_s = scene::parse_stscene(R"(
scene "MismatchS" {
  entity "E" {
    particle_emitter: {
      size_curve: [0.2, 0.5],
      size_times: [0.0]
    }
  }
})");
        STRATUM_EXPECT_FALSE(mismatch_dsl_s.has_value());

        // Mismatched lengths rejected by JSON parser
        scene::SceneDocument valid_doc;
        valid_doc.name = "JsonMismatchBase";
        scene::SceneEntity ent;
        ent.name = "E";
        scene::SceneParticleEmitter pe{};
        pe.color_key_count = 2u;
        pe.color_times = {0.0f, 1.0f, 0.72f, 1.0f};
        pe.sub_emitter_trigger = 0u;
        pe.sub_emitter_count = 6u;
        pe.sub_emitter_target = "Sparks";
        pe.ribbon_enabled = false;
        pe.ribbon_max_points = 72u;
        pe.ribbon_width_start = 0.75f;
        ent.particle_emitter = pe;
        valid_doc.entities.push_back(ent);

        // Lossless DSL & JSON roundtrip when disabled sub_emitter / ribbon blocks hold non-default values
        const std::string dsl_text = scene::format_stscene(valid_doc);
        auto parsed_dsl = scene::parse_stscene(dsl_text);
        STRATUM_EXPECT_TRUE(parsed_dsl.has_value());
        if (parsed_dsl) {
            STRATUM_EXPECT_TRUE(*parsed_dsl == valid_doc);
        }

        scene::JsonValue j = scene::scene_to_json(valid_doc);
        auto parsed_json = scene::scene_from_json(j);
        STRATUM_EXPECT_TRUE(parsed_json.has_value());
        if (parsed_json) {
            STRATUM_EXPECT_TRUE(*parsed_json == valid_doc);
        }

        // Mutate JSON color_times to wrong length -> scene_from_json must reject
        scene::JsonValue bad_j = j;
        scene::JsonValue* ents = bad_j.find("entities");
        STRATUM_EXPECT_TRUE(ents && ents->is_array() && !ents->array_val.empty());
        if (ents && ents->is_array() && !ents->array_val.empty()) {
            scene::JsonValue* pej = ents->array_val[0].find("particle_emitter");
            STRATUM_EXPECT_TRUE(pej && pej->is_object());
            if (pej && pej->is_object()) {
                scene::JsonValue bad_ct = scene::JsonValue::make_array();
                bad_ct.push_back(0.0);
                bad_ct.push_back(0.5);
                bad_ct.push_back(1.0);
                pej->set("color_times", std::move(bad_ct));
                STRATUM_EXPECT_FALSE(scene::scene_from_json(bad_j).has_value());
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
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
