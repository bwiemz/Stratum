#include "stratum/ai/ai_system.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/debug_draw.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/runtime/world_streamer.hpp"
#include "stratum/scene/world_partition.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <limits>
#include <span>

using namespace stratum;
using namespace stratum::editor;

namespace {

void expect_all_finite(std::span<const DebugLineVertex> verts) {
    STRATUM_EXPECT_EQ(verts.size() % 2u, 0u);
    for (const DebugLineVertex& v : verts) {
        STRATUM_EXPECT_TRUE(std::isfinite(v.x));
        STRATUM_EXPECT_TRUE(std::isfinite(v.y));
        STRATUM_EXPECT_TRUE(std::isfinite(v.z));
    }
}

} // namespace

STRATUM_TEST(rank16_debug_view_mode_and_overlay_flag_parsing) {
    // All 11 modes round-trip name <-> parse cleanly and cycle modulo Count
    DebugViewMode cur = DebugViewMode::Lit;
    for (uint32_t i = 0u; i < rhi::kDebugViewModeCount; ++i) {
        const std::string_view nm = rhi::debug_view_mode_name(cur);
        STRATUM_EXPECT_FALSE(nm.empty());
        STRATUM_EXPECT_FALSE(rhi::debug_view_mode_display_name(cur).empty());
        const auto parsed = rhi::parse_debug_view_mode(nm);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(*parsed), i);
        cur = rhi::cycle_debug_view_mode(cur, 1);
    }
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(cur), static_cast<uint32_t>(DebugViewMode::Lit));
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(rhi::cycle_debug_view_mode(DebugViewMode::Lit, -1)),
                      static_cast<uint32_t>(DebugViewMode::ReactiveMask));

    // Case-insensitive & alias parsing + invalid rejection
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("SHADOW-CASCADES").value(), DebugViewMode::ShadowCascades);
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("Meshlet Clusters").value(), DebugViewMode::MeshletClusters);
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("shader_complexity").value(), DebugViewMode::ShaderComplexity);
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("complexity").value(), DebugViewMode::ShaderComplexity);
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("reactive_mask").value(), DebugViewMode::ReactiveMask);
    STRATUM_EXPECT_EQ(rhi::parse_debug_view_mode("reactive").value(), DebugViewMode::ReactiveMask);
    STRATUM_EXPECT_FALSE(rhi::parse_debug_view_mode("not_a_real_mode").has_value());

    // Overlay flag parsing & bitmask operations
    DebugOverlayFlags mask = DebugOverlayFlags::None;
    mask |= *parse_debug_overlay_flag("physics");
    mask |= *parse_debug_overlay_flag("NAV");
    mask |= *parse_debug_overlay_flag("ai_perception");
    mask |= *parse_debug_overlay_flag("lights");
    mask |= *parse_debug_overlay_flag("ddgi");
    mask |= *parse_debug_overlay_flag("cells");
    STRATUM_EXPECT_EQ(mask, DebugOverlayFlags::All);
    STRATUM_EXPECT_TRUE(has_overlay(mask, DebugOverlayFlags::PhysicsColliders));
    STRATUM_EXPECT_TRUE(has_overlay(mask, DebugOverlayFlags::WorldPartitionCells));
    STRATUM_EXPECT_FALSE(parse_debug_overlay_flag("unknown_overlay").has_value());
    STRATUM_EXPECT_EQ(debug_overlay_flag_name(DebugOverlayFlags::AiPerception), std::string_view("ai"));

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_debug_draw_batch_all_primitives_and_memory_tracking) {
    {
        DebugDrawBatch batch;
        batch.reserve(128u, 32u);

        const uint32_t col_d = pack_debug_rgba(50, 220, 255, 255);
        const uint32_t col_x = pack_debug_rgba(255, 90, 40, 255);

        batch.add_line(Vec3(0.0f, 0.0f, 0.0f), Vec3(1.0f, 2.0f, 3.0f), col_d, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), 1u);
        STRATUM_EXPECT_EQ(batch.xray_line_count(), 0u);

        // Non-finite inputs must be rejected cleanly without corrupting batch
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        batch.add_line(Vec3(nan_v, 0.0f, 0.0f), Vec3(1.0f, 0.0f, 0.0f), col_d, false);
        batch.add_sphere(Vec3(0.0f, inf_v, 0.0f), 1.0f, col_d, 12u, false);
        batch.add_sphere(Vec3(0.0f, 0.0f, 0.0f), -2.0f, col_d, 12u, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), 1u);

        batch.add_aabb(Vec3(-1.0f, 0.0f, -1.0f), Vec3(1.0f, 2.0f, 1.0f), col_d, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), 13u); // +12 edges

        batch.add_obb(Vec3(2.0f, 1.0f, 0.0f), Vec3(0.5f, 1.0f, 0.5f),
                      Quat::from_axis_angle(Vec3::unit_y(), 0.75f), col_d, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), 25u); // +12 edges

        const size_t before_sph = batch.depth_line_count();
        batch.add_sphere(Vec3(-2.0f, 1.0f, 0.0f), 1.25f, col_d, 16u, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), before_sph + 48u); // 3 great circles * 16

        const size_t before_cap = batch.depth_line_count();
        batch.add_capsule(Vec3(0.0f, 1.5f, 2.0f), 0.4f, 0.6f, Quat::identity(), col_d, 12u, false);
        STRATUM_EXPECT_TRUE(batch.depth_line_count() > before_cap + 30u);

        const size_t before_cone = batch.depth_line_count();
        batch.add_cone(Vec3(0.0f, 2.0f, 0.0f), Vec3(0.0f, -1.0f, 0.2f), 5.0f, 0.45f, col_d, 16u, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), before_cone + 24u); // 16 rim + 8 ribs

        const Mat4 view = Mat4::look_at(Vec3(0.0f, 3.0f, 8.0f), Vec3::zero(), Vec3::unit_y());
        const Mat4 proj = Mat4::perspective_vk(radians(60.0f), 16.0f / 9.0f, 0.1f, 20.0f);
        const size_t before_frust = batch.depth_line_count();
        batch.add_frustum((proj * view).inverse(), col_d, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), before_frust + 12u);

        batch.add_arrow(Vec3::zero(), Vec3(0.0f, 3.0f, 0.0f), col_x, 0.25f, true);
        STRATUM_EXPECT_EQ(batch.xray_line_count(), 5u);

        const size_t before_grid = batch.depth_line_count();
        batch.add_grid(Vec3::zero(), 4.0f, 1.0f, col_d, col_x, false);
        STRATUM_EXPECT_EQ(batch.depth_line_count(), before_grid + 18u); // 9 + 9 lines

        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Editor).current_bytes > 0ULL);

        batch.release_memory();
        STRATUM_EXPECT_TRUE(batch.empty());
        STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Editor).current_bytes, 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_debug_draw_live_subsystem_extractors_all_six_overlays) {
    {
        ecs::World world;
        physics::PhysicsWorld phys;
        phys.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        // 1. Physics bodies: static floor, dynamic box & sphere touching floor, capsule, trigger, CC
        physics::BodyDesc floor_b{};
        floor_b.type = ecs::BodyType::Static;
        floor_b.collider = physics::ColliderShape::box(Vec3(12.0f, 0.5f, 12.0f));
        floor_b.position = Vec3(0.0f, -0.5f, 0.0f);
        (void)phys.create_body(floor_b);

        physics::BodyDesc box_b{};
        box_b.type = ecs::BodyType::Dynamic;
        box_b.collider = physics::ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
        box_b.position = Vec3(0.0f, 0.45f, 0.0f); // Slightly intersecting floor -> generates contact event!
        (void)phys.create_body(box_b);

        physics::BodyDesc sph_b{};
        sph_b.type = ecs::BodyType::Dynamic;
        sph_b.collider = physics::ColliderShape::sphere(0.5f);
        sph_b.position = Vec3(2.0f, 1.0f, 0.0f);
        (void)phys.create_body(sph_b);

        physics::BodyDesc cap_b{};
        cap_b.type = ecs::BodyType::Kinematic;
        cap_b.collider = physics::ColliderShape::capsule(0.35f, 0.55f);
        cap_b.position = Vec3(-2.0f, 1.0f, 0.0f);
        (void)phys.create_body(cap_b);

        physics::BodyDesc trig_b{};
        trig_b.type = ecs::BodyType::Static;
        trig_b.collider = physics::ColliderShape::box(Vec3(1.0f, 1.0f, 1.0f));
        trig_b.position = Vec3(0.0f, 1.0f, 3.0f);
        trig_b.is_trigger = true;
        (void)phys.create_body(trig_b);

        phys.step_fixed(1.0f / 60.0f);

        const ecs::Entity player = world.create_entity();
        world.add_component(player, ecs::TransformComponent{.position = {0.0f, 1.0f, 2.0f}});
        world.add_component(player, ecs::CharacterControllerComponent{});

        // 2. NavMesh + OffMeshLink + CrowdManager
        nav::NavGeometryInput nav_geom;
        nav_geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 8.0f, 8.0f);
        nav::NavMesh navmesh;
        STRATUM_EXPECT_TRUE(navmesh.build(nav_geom).has_value());
        nav::OffMeshLink link{};
        link.start = Vec3(-3.0f, 0.0f, 0.0f);
        link.end = Vec3(3.0f, 0.0f, 0.0f);
        (void)navmesh.add_off_mesh_link(link);

        nav::CrowdManager crowd;
        crowd.init(&navmesh, 8u);
        auto ah = crowd.add_agent(Vec3(-4.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(ah.has_value());
        if (ah) {
            STRATUM_EXPECT_TRUE(crowd.set_agent_target(*ah, Vec3(4.0f, 0.0f, 2.0f)).has_value());
            crowd.update(0.1f);
        }

        // 3. AI Agent + Perception
        ai::AiSystem ai_sys;
        const ecs::Entity guard = world.create_entity();
        world.add_component(guard, ecs::TransformComponent{.position = {0.0f, 0.0f, -4.0f}});
        ecs::AiAgentComponent aic{};
        aic.sight_range = 14.0f;
        aic.fov_deg = 90.0f;
        aic.hearing_range = 10.0f;
        aic.has_patrol = true;
        aic.patrol_a = {-3.0f, 0.0f, -4.0f};
        aic.patrol_b = {3.0f, 0.0f, -4.0f};
        world.add_component(guard, aic);
        (void)ai_sys.report_sound_stimulus(Vec3(0.0f, 0.5f, 1.0f), 2.5f, player, "footstep", 0u);

        // 4. Lights + Camera
        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{});
        const ecs::Entity pl = world.create_entity();
        world.add_component(pl, ecs::TransformComponent{.position = {3.0f, 3.0f, 1.0f}});
        world.add_component(pl, ecs::PointLightComponent{.color = {1.0f, 0.7f, 0.3f}, .intensity = 12.0f, .range = 6.0f});
        const ecs::Entity sl = world.create_entity();
        world.add_component(sl, ecs::TransformComponent{.position = {-3.0f, 4.0f, 1.0f}});
        world.add_component(sl, ecs::SpotLightComponent{.range = 9.0f, .inner_cone_deg = 15.0f, .outer_cone_deg = 32.0f});
        const ecs::Entity al = world.create_entity();
        world.add_component(al, ecs::TransformComponent{.position = {0.0f, 4.0f, -2.0f}});
        world.add_component(al, ecs::AreaLightComponent{});
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{.position = {0.0f, 4.0f, 10.0f}});
        world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 100.0f, true});

        ecs::propagate_transforms(world);

        // 5. DDGI Volume Config
        render::DdgiVolumeConfig ddgi_cfg{};
        ddgi_cfg.probe_count_x = 4u;
        ddgi_cfg.probe_count_y = 2u;
        ddgi_cfg.probe_count_z = 4u;

        // 6. World Partition Manifest (cells)
        scene::WorldPartitionManifest part_manifest{};
        part_manifest.name = "TestPartition";
        part_manifest.grid.cell_size_m = 32.0f;
        scene::WorldCellDesc c0{};
        c0.coord = {0, 0};
        c0.world_bounds = AABB{Vec3(0.0f, 0.0f, 0.0f), Vec3(32.0f, 10.0f, 32.0f)};
        c0.always_loaded = true;
        scene::WorldCellDesc c1{};
        c1.coord = {1, 0};
        c1.world_bounds = AABB{Vec3(32.0f, 0.0f, 0.0f), Vec3(64.0f, 10.0f, 32.0f)};
        c1.always_loaded = false;
        part_manifest.cells.push_back(c0);
        part_manifest.cells.push_back(c1);

        DebugOverlayContext dctx{};
        dctx.world = &world;
        dctx.physics = &phys;
        dctx.navmesh = &navmesh;
        dctx.crowd = &crowd;
        dctx.ai_system = &ai_sys;
        dctx.ddgi_config = &ddgi_cfg;
        dctx.ddgi_active = true;
        dctx.partition_manifest = &part_manifest;

        DebugDrawBatch batch;

        // Each overlay bit independently produces primitives and finite vertices
        batch.populate(DebugOverlayFlags::PhysicsColliders, dctx);
        STRATUM_EXPECT_TRUE(batch.stats().physics_primitives >= 6u);
        STRATUM_EXPECT_TRUE(batch.total_line_count() > 80u);
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        batch.populate(DebugOverlayFlags::NavMeshAndCrowd, dctx);
        STRATUM_EXPECT_TRUE(batch.stats().nav_primitives >= 3u);
        STRATUM_EXPECT_TRUE(batch.total_line_count() > 20u);
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        batch.populate(DebugOverlayFlags::AiPerception, dctx);
        STRATUM_EXPECT_EQ(batch.stats().ai_primitives, 1u);
        STRATUM_EXPECT_TRUE(batch.total_line_count() > 40u);
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        batch.populate(DebugOverlayFlags::LightBounds, dctx);
        STRATUM_EXPECT_EQ(batch.stats().light_primitives, 5u);
        STRATUM_EXPECT_TRUE(batch.total_line_count() > 100u);
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        batch.populate(DebugOverlayFlags::DdgiProbes, dctx);
        STRATUM_EXPECT_EQ(batch.stats().ddgi_primitives, 32u); // 4*2*4
        STRATUM_EXPECT_TRUE(batch.total_line_count() > 300u);
        expect_all_finite(batch.depth_vertices());

        batch.populate(DebugOverlayFlags::WorldPartitionCells, dctx);
        STRATUM_EXPECT_EQ(batch.stats().cell_primitives, 2u);
        STRATUM_EXPECT_EQ(batch.total_line_count(), 24u); // 2 AABBs * 12 edges
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        // All 6 combined
        batch.populate(DebugOverlayFlags::All, dctx);
        const DebugDrawStats all_st = batch.stats();
        STRATUM_EXPECT_TRUE(all_st.physics_primitives >= 6u);
        STRATUM_EXPECT_TRUE(all_st.nav_primitives >= 3u);
        STRATUM_EXPECT_EQ(all_st.ai_primitives, 1u);
        STRATUM_EXPECT_EQ(all_st.light_primitives, 5u);
        STRATUM_EXPECT_EQ(all_st.ddgi_primitives, 32u);
        STRATUM_EXPECT_EQ(all_st.cell_primitives, 2u);
        STRATUM_EXPECT_TRUE(all_st.depth_lines > 400u);
        STRATUM_EXPECT_TRUE(all_st.xray_lines > 10u);
        expect_all_finite(batch.depth_vertices());
        expect_all_finite(batch.xray_vertices());

        batch.release_memory();
        ai_sys.shutdown();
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
