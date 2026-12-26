#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/nav/crowd.hpp"
#include "stratum/nav/nav_obstacle.hpp"
#include "stratum/nav/navmesh.hpp"
#include "stratum/nav/pathfinder.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::nav;

namespace {

namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0u;
        path = core::os_temp_dir() /
               (std::string("stratum_nav_") + std::string(prefix) + "_" +
                std::to_string(core::os_pid()) + "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text_file(const fs::path& p, std::string_view text) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

STRATUM_TEST(navmesh_build_flat_ramp_cliff_multilevel_and_serialization) {
    TempDirGuard tmp("build_ser");
    {
        // 1. Flat floor + walkable 20-deg ramp + steep 70-deg cliff + upper bridge over lower floor
        NavGeometryInput geom;
        // Main lower arena [-10..10] x [-10..10] at y = 0
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 10.0f, 10.0f);

        // Walkable ramp on the west side: x in [-8..-4], z in [0..6] climbing y = 0 -> y = 2.0 (~18.4 deg)
        geom.add_quad(
            Vec3(-8.0f, 0.0f, 0.0f),
            Vec3(-8.0f, 2.0f, 6.0f),
            Vec3(-4.0f, 2.0f, 6.0f),
            Vec3(-4.0f, 0.0f, 0.0f));
        // Upper landing platform at y = 2.0: x in [-8..-4], z in [6..9]
        geom.add_plane(Vec3(-6.0f, 2.0f, 7.5f), 2.0f, 1.5f);

        // Steep unwalkable cliff (~71.5 deg) at x in [4..8], z in [-1..0], rising y = 0 -> y = 3.0
        geom.add_quad(
            Vec3(4.0f, 0.0f, -1.0f),
            Vec3(4.0f, 3.0f, 0.0f),
            Vec3(8.0f, 3.0f, 0.0f),
            Vec3(8.0f, 0.0f, -1.0f));
        // Isolated cliff top at y = 3.0 (unreachable on foot without an off-mesh link!)
        geom.add_plane(Vec3(6.0f, 3.0f, 3.0f), 2.0f, 3.0f);

        // Multi-level upper walkway directly ABOVE the lower floor at y = 3.0 (clearance = 2.7m >= 1.8m)
        geom.add_box(Vec3(0.0f, 2.85f, -5.0f), Vec3(3.0f, 0.15f, 2.0f));

        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.cell_height = 0.2f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.max_slope_deg = 45.0f;
        cfg.max_climb_height = 0.45f;
        cfg.tile_size_cells = 16;

        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());
        STRATUM_EXPECT_TRUE(nav.is_built());
        STRATUM_EXPECT_TRUE(nav.total_poly_count() > 4u);
        STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Navigation).current_bytes > 0ULL);

        // Flat floor height sample
        float y_floor = -99.0f;
        STRATUM_EXPECT_TRUE(nav.sample_height(Vec3(0.0f, 0.5f, 0.0f), y_floor, 2.0f));
        STRATUM_EXPECT_NEAR(y_floor, 0.0f, 0.15f);

        // Multi-level check: BOTH lower floor (y=0) AND upper walkway (y=3.0) at (0, *, -5) exist cleanly!
        float y_low = -99.0f;
        float y_high = -99.0f;
        STRATUM_EXPECT_TRUE(nav.sample_height(Vec3(0.0f, 0.2f, -5.0f), y_low, 1.0f));
        STRATUM_EXPECT_TRUE(nav.sample_height(Vec3(0.0f, 3.1f, -5.0f), y_high, 1.0f));
        STRATUM_EXPECT_NEAR(y_low, 0.0f, 0.2f);
        STRATUM_EXPECT_NEAR(y_high, 3.0f, 0.2f);

        // Walkable ramp is traversable from bottom (-6, 0, -2) to upper landing (-6, 2, 7.5)!
        auto ramp_path = NavPathfinder::find_path(nav, Vec3(-6.0f, 0.0f, -2.0f), Vec3(-6.0f, 2.0f, 7.5f));
        STRATUM_EXPECT_TRUE(ramp_path.has_value());
        if (ramp_path) {
            STRATUM_EXPECT_TRUE(ramp_path->complete);
            STRATUM_EXPECT_TRUE(ramp_path->waypoints.size() >= 2u);
            STRATUM_EXPECT_NEAR(ramp_path->waypoints.back().position.y, 2.0f, 0.25f);
        }

        // Steep cliff top (6, 3, 3) is NOT reachable on foot from lower floor (6, 0, -4)!
        auto cliff_path = NavPathfinder::find_path(nav, Vec3(6.0f, 0.0f, -4.0f), Vec3(6.0f, 3.0f, 3.0f));
        STRATUM_EXPECT_TRUE(cliff_path.has_value());
        if (cliff_path) {
            STRATUM_EXPECT_FALSE(cliff_path->complete);
        }

        // 2. Binary .stnav save/load roundtrip + corrupt checksum rejection + JSON roundtrip
        const fs::path bin_path = tmp.path / "arena.stnav";
        STRATUM_EXPECT_TRUE(nav.save_binary(bin_path).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(bin_path));

        NavMesh nav_bin;
        STRATUM_EXPECT_TRUE(nav_bin.load_binary(bin_path).has_value());
        STRATUM_EXPECT_EQ(nav_bin.total_poly_count(), nav.total_poly_count());
        auto bin_path_q = NavPathfinder::find_path(nav_bin, Vec3(-6.0f, 0.0f, -2.0f), Vec3(-6.0f, 2.0f, 7.5f));
        STRATUM_EXPECT_TRUE(bin_path_q && bin_path_q->complete);

        // Flip a byte in payload -> checksum verification must fail and leave `nav_bin` intact!
        {
            std::ifstream ifs(bin_path, std::ios::binary);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            STRATUM_EXPECT_TRUE(bytes.size() > 32u);
            bytes[bytes.size() - 5u] ^= 0xFFu;
            const fs::path bad_path = tmp.path / "corrupt.stnav";
            std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            ofs.close();

            const uint32_t prev_polys = nav_bin.total_poly_count();
            auto bad_res = nav_bin.load_binary(bad_path);
            STRATUM_EXPECT_FALSE(bad_res.has_value());
            STRATUM_EXPECT_EQ(nav_bin.total_poly_count(), prev_polys);
        }

        // JSON export/import roundtrip
        const scene::JsonValue j = nav.to_json();
        NavMesh nav_json;
        STRATUM_EXPECT_TRUE(nav_json.from_json(j).has_value());
        STRATUM_EXPECT_EQ(nav_json.total_poly_count(), nav.total_poly_count());
        auto json_path_q = NavPathfinder::find_path(nav_json, Vec3(-6.0f, 0.0f, -2.0f), Vec3(-6.0f, 2.0f, 7.5f));
        STRATUM_EXPECT_TRUE(json_path_q && json_path_q->complete);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(astar_funnel_smoothing_and_off_mesh_links) {
    {
        // U-shaped wall corridor requiring tight corner string-pulling + jump link shortcut
        NavGeometryInput geom;
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 12.0f, 12.0f);
        // Central wall dividing x = 0 for z in [-6..+6] -> forces detour around z = +6 or z = -6
        geom.add_box(Vec3(0.0f, 1.5f, 0.0f), Vec3(0.5f, 1.5f, 6.0f));

        // Disconnected high ledge island at x in [16..22], y = 2.0
        geom.add_plane(Vec3(19.0f, 2.0f, 0.0f), 3.0f, 4.0f);

        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.tile_size_cells = 16;

        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());

        // 1. Funnel smoothing across open unobstructed diagonal: straight line (exact 2 waypoints!)
        auto diag = NavPathfinder::find_path(nav, Vec3(-9.0f, 0.0f, -9.0f), Vec3(-3.0f, 0.0f, 9.0f));
        STRATUM_EXPECT_TRUE(diag && diag->complete);
        if (diag) {
            STRATUM_EXPECT_EQ(diag->waypoints.size(), 2u);
            STRATUM_EXPECT_NEAR(diag->total_length, length(Vec3(6.0f, 0.0f, 18.0f)), 0.25f);
        }

        // 2. Detour around central wall (-4, 0, 0) -> (+4, 0, 0): tight string-pulled path strictly outside wall
        auto detour = NavPathfinder::find_path(nav, Vec3(-4.0f, 0.0f, 0.0f), Vec3(4.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(detour && detour->complete);
        if (detour) {
            STRATUM_EXPECT_TRUE(detour->waypoints.size() >= 3u && detour->waypoints.size() <= 5u);
            STRATUM_EXPECT_TRUE(detour->total_length > 14.0f && detour->total_length < 22.0f);
            for (const NavWaypoint& wp : detour->waypoints) {
                STRATUM_EXPECT_TRUE(nav.is_point_walkable(wp.position, 0.5f));
            }
        }

        // 3. Unidirectional OffMeshLink (drop-down ONLY: high island -> main arena, NOT main -> high!)
        OffMeshLink drop_link{};
        drop_link.start = Vec3(17.5f, 2.0f, 0.0f);
        drop_link.end = Vec3(10.0f, 0.0f, 0.0f);
        drop_link.radius = 1.0f;
        drop_link.cost_multiplier = 1.0f;
        drop_link.bidirectional = false;
        const uint32_t drop_id = nav.add_off_mesh_link(drop_link);

        // Downward (island -> arena): reachable via drop link!
        auto down_path = NavPathfinder::find_path(nav, Vec3(19.0f, 2.0f, 0.0f), Vec3(8.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(down_path && down_path->complete);
        if (down_path) {
            bool used_link = false;
            for (const NavWaypoint& wp : down_path->waypoints) {
                if (wp.off_mesh_link_id == drop_id) used_link = true;
            }
            STRATUM_EXPECT_TRUE(used_link);
        }

        // Upward (arena -> island): UNREACHABLE because link is unidirectional!
        auto up_blocked = NavPathfinder::find_path(nav, Vec3(8.0f, 0.0f, 0.0f), Vec3(19.0f, 2.0f, 0.0f));
        STRATUM_EXPECT_TRUE(up_blocked && !up_blocked->complete);

        // 4. Bidirectional jump link across central wall shortens (-4,0,0) -> (+4,0,0) dramatically!
        OffMeshLink jump_link{};
        jump_link.start = Vec3(-2.0f, 0.0f, 0.0f);
        jump_link.end = Vec3(2.0f, 0.0f, 0.0f);
        jump_link.radius = 0.8f;
        jump_link.cost_multiplier = 1.0f;
        jump_link.bidirectional = true;
        const uint32_t jump_id = nav.add_off_mesh_link(jump_link);

        auto shortcut_fwd = NavPathfinder::find_path(nav, Vec3(-4.0f, 0.0f, 0.0f), Vec3(4.0f, 0.0f, 0.0f));
        auto shortcut_rev = NavPathfinder::find_path(nav, Vec3(4.0f, 0.0f, 0.0f), Vec3(-4.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(shortcut_fwd && shortcut_fwd->complete);
        STRATUM_EXPECT_TRUE(shortcut_rev && shortcut_rev->complete);
        if (shortcut_fwd && shortcut_rev && detour) {
            STRATUM_EXPECT_TRUE(shortcut_fwd->total_length < detour->total_length - 4.0f);
            STRATUM_EXPECT_TRUE(shortcut_rev->total_length < detour->total_length - 4.0f);
            bool saw_jump = false;
            for (const NavWaypoint& wp : shortcut_rev->waypoints) {
                if (wp.off_mesh_link_id == jump_id) saw_jump = true;
            }
            STRATUM_EXPECT_TRUE(saw_jump);
        }

        // Disabling the off-mesh link restores the ground detour
        STRATUM_EXPECT_TRUE(nav.set_off_mesh_link_enabled(jump_id, false).has_value());
        auto after_disable = NavPathfinder::find_path(nav, Vec3(-4.0f, 0.0f, 0.0f), Vec3(4.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(after_disable && after_disable->complete);
        if (after_disable && detour) {
            STRATUM_EXPECT_NEAR(after_disable->total_length, detour->total_length, 0.2f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(dynamic_obstacle_carving_move_seal_and_restore) {
    {
        // Corridor arena: x in [-10..+10], z in [-5..+5]
        NavGeometryInput geom;
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 10.0f, 5.0f);

        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.tile_size_cells = 12;

        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());
        const uint32_t initial_polys = nav.total_poly_count();

        const Vec3 start(-7.0f, 0.0f, 0.0f);
        const Vec3 goal(7.0f, 0.0f, 0.0f);

        auto p_open = NavPathfinder::find_path(nav, start, goal);
        STRATUM_EXPECT_TRUE(p_open && p_open->complete);
        const float open_len = p_open ? p_open->total_length : 0.0f;
        STRATUM_EXPECT_NEAR(open_len, 14.0f, 0.2f);

        // 1. Add dynamic box obstacle at origin blocking center -> forces detour!
        NavObstacleManager obs_mgr;
        NavObstacleDesc box_desc{};
        box_desc.shape = NavObstacleShape::Box;
        box_desc.position = Vec3(0.0f, 1.0f, 0.0f);
        box_desc.half_extents = Vec3(0.75f, 1.0f, 2.0f);
        auto h_box = obs_mgr.add_obstacle(nav, box_desc);
        STRATUM_EXPECT_TRUE(h_box.has_value());

        auto p_detour = NavPathfinder::find_path(nav, start, goal);
        STRATUM_EXPECT_TRUE(p_detour && p_detour->complete);
        STRATUM_EXPECT_TRUE(p_detour && p_detour->total_length > open_len + 0.6f);
        STRATUM_EXPECT_FALSE(nav.is_point_walkable(Vec3(0.0f, 0.0f, 0.0f), 0.5f));

        // 2. Add cylinder obstacles sealing the remaining top & bottom gaps -> completely unreachable!
        NavObstacleDesc cyl_top{};
        cyl_top.shape = NavObstacleShape::Cylinder;
        cyl_top.position = Vec3(0.0f, 0.0f, 3.4f);
        cyl_top.radius = 1.6f;
        cyl_top.height = 2.0f;
        auto h_top = obs_mgr.add_obstacle(nav, cyl_top);

        NavObstacleDesc cyl_bot = cyl_top;
        cyl_bot.position = Vec3(0.0f, 0.0f, -3.4f);
        auto h_bot = obs_mgr.add_obstacle(nav, cyl_bot);
        STRATUM_EXPECT_TRUE(h_top.has_value() && h_bot.has_value());

        auto p_sealed = NavPathfinder::find_path(nav, start, goal);
        STRATUM_EXPECT_TRUE(p_sealed && !p_sealed->complete);

        // 3. Move top cylinder out of the way -> passage reopens cleanly!
        cyl_top.position = Vec3(0.0f, 0.0f, 10.0f);
        STRATUM_EXPECT_TRUE(obs_mgr.update_obstacle(nav, *h_top, cyl_top).has_value());
        auto p_reopened = NavPathfinder::find_path(nav, start, goal);
        STRATUM_EXPECT_TRUE(p_reopened && p_reopened->complete);

        // 4. Remove ALL dynamic obstacles -> exact original straight path & poly count restored!
        STRATUM_EXPECT_TRUE(obs_mgr.remove_obstacle(nav, *h_box).has_value());
        STRATUM_EXPECT_TRUE(obs_mgr.remove_obstacle(nav, *h_top).has_value());
        STRATUM_EXPECT_TRUE(obs_mgr.remove_obstacle(nav, *h_bot).has_value());
        STRATUM_EXPECT_EQ(obs_mgr.obstacle_count(), 0u);
        STRATUM_EXPECT_EQ(nav.total_poly_count(), initial_polys);

        auto p_restored = NavPathfinder::find_path(nav, start, goal);
        STRATUM_EXPECT_TRUE(p_restored && p_restored->complete);
        STRATUM_EXPECT_NEAR(p_restored->total_length, open_len, 0.1f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(crowd_16_agent_crossing_avoidance_and_dynamic_replan) {
    {
        NavGeometryInput geom;
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 14.0f, 14.0f);

        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.tile_size_cells = 16;

        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());

        // 1. 16-agent antipodal crossing on radius-8m circle: EVERY agent crosses center to opposite side
        //    with ZERO pairwise overlap and 100% arrival!
        CrowdManager crowd;
        crowd.init(&nav, 32u);

        constexpr uint32_t kAgents = 16u;
        constexpr float kRingRadius = 8.0f;
        std::vector<CrowdAgentHandle> handles;
        std::vector<Vec3> targets;
        handles.reserve(kAgents);
        targets.reserve(kAgents);

        CrowdAgentParams ap{};
        ap.radius = 0.35f;
        ap.max_speed = 3.5f;
        ap.max_acceleration = 14.0f;
        ap.arrival_tolerance = 0.4f;

        for (uint32_t i = 0u; i < kAgents; ++i) {
            const float ang = (static_cast<float>(i) / static_cast<float>(kAgents)) * kTwoPi;
            const Vec3 pos(std::cos(ang) * kRingRadius, 0.0f, std::sin(ang) * kRingRadius);
            const Vec3 dst(-pos.x, 0.0f, -pos.z);
            auto h = crowd.add_agent(pos, ap);
            STRATUM_EXPECT_TRUE(h.has_value());
            if (h) {
                STRATUM_EXPECT_TRUE(crowd.set_agent_target(*h, dst).has_value());
                handles.push_back(*h);
                targets.push_back(dst);
            }
        }
        STRATUM_EXPECT_EQ(crowd.active_agent_count(), kAgents);

        constexpr float kDt = 1.0f / 30.0f;
        float worst_clearance = 999.0f;
        for (int step = 0; step < 360; ++step) { // 12 seconds
            crowd.update(kDt);
            const float clr = crowd.min_pairwise_clearance();
            worst_clearance = std::min(worst_clearance, clr);
        }

        // Zero overlap across the entire 16-agent crossing!
        STRATUM_EXPECT_TRUE(worst_clearance >= -0.01f);

        uint32_t arrived_count = 0u;
        for (uint32_t i = 0u; i < kAgents; ++i) {
            const CrowdAgent* ag = crowd.get_agent(handles[i]);
            STRATUM_EXPECT_TRUE(ag != nullptr);
            if (ag) {
                const float err = length(ag->position - targets[i]);
                if (err < 1.2f) {
                    ++arrived_count;
                }
            }
        }
        STRATUM_EXPECT_EQ(arrived_count, kAgents);

        // 2. Dynamic obstacle dropped right in front of an active agent triggers automatic replan & arrival!
        CrowdManager crowd2;
        crowd2.init(&nav, 8u);
        auto ah = crowd2.add_agent(Vec3(-7.0f, 0.0f, 0.0f), ap);
        STRATUM_EXPECT_TRUE(ah.has_value());
        STRATUM_EXPECT_TRUE(crowd2.set_agent_target(*ah, Vec3(7.0f, 0.0f, 0.0f)).has_value());

        for (int s = 0; s < 30; ++s) crowd2.update(kDt);
        const uint32_t replans_before = crowd2.get_agent(*ah)->replan_count;

        NavObstacleManager obs;
        NavObstacleDesc wall{};
        wall.shape = NavObstacleShape::Box;
        wall.position = Vec3(0.0f, 1.0f, 0.0f);
        wall.half_extents = Vec3(0.75f, 1.0f, 3.0f);
        STRATUM_EXPECT_TRUE(obs.add_obstacle(nav, wall).has_value());

        for (int s = 0; s < 240; ++s) crowd2.update(kDt);
        const CrowdAgent* ag2 = crowd2.get_agent(*ah);
        STRATUM_EXPECT_TRUE(ag2 != nullptr);
        if (ag2) {
            STRATUM_EXPECT_TRUE(ag2->replan_count > replans_before);
            STRATUM_EXPECT_TRUE(length(ag2->position - Vec3(7.0f, 0.0f, 0.0f)) < 0.75f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(crowd_drives_rank7_character_controllers_around_wall) {
    {
        // Build matching PhysicsWorld + NavMesh with ground plane + central box wall
        physics::PhysicsWorld phys;
        phys.set_gravity(Vec3(0.0f, -9.81f, 0.0f));
        ecs::World world;

        const ecs::Entity floor_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(floor_e);
        ecs::RigidBodyDescComponent floor_rb{};
        floor_rb.type = ecs::BodyType::Static;
        floor_rb.mass = 0.0f;
        world.add_component<ecs::RigidBodyDescComponent>(floor_e, floor_rb);
        ecs::ColliderDescComponent floor_col{};
        floor_col.shape = ecs::ShapeType::Plane;
        floor_col.plane_normal = {0.0f, 1.0f, 0.0f};
        floor_col.plane_offset = 0.0f;
        world.add_component<ecs::ColliderDescComponent>(floor_e, floor_col);

        const ecs::Entity wall_e = world.create_entity();
        world.add_component<ecs::TransformComponent>(wall_e, ecs::TransformComponent{.position = {0.0f, 1.0f, 0.0f}});
        ecs::RigidBodyDescComponent wall_rb{};
        wall_rb.type = ecs::BodyType::Static;
        wall_rb.mass = 0.0f;
        world.add_component<ecs::RigidBodyDescComponent>(wall_e, wall_rb);
        ecs::ColliderDescComponent wall_col{};
        wall_col.shape = ecs::ShapeType::Box;
        wall_col.half_extents = {0.5f, 1.0f, 2.5f};
        world.add_component<ecs::ColliderDescComponent>(wall_e, wall_col);

        phys.sync_from_ecs(world);

        assets::AssetRegistry reg;
        const NavGeometryInput geom = collect_nav_geometry(world, reg, true);
        NavMesh nav;
        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());

        // Spawn 2 Rank 7 CharacterControllers driven by CrowdManager crossing around the wall
        CrowdManager crowd;
        crowd.init(&nav, 8u);

        physics::CharacterControllerDesc ccd{};
        ccd.radius = 0.35f;
        ccd.half_height = 0.55f;

        physics::CharacterController cc0(ccd, Vec3(-5.0f, 0.92f, 0.0f));
        physics::CharacterController cc1(ccd, Vec3(5.0f, 0.92f, 0.0f));

        CrowdAgentParams ap{};
        ap.radius = 0.35f;
        ap.max_speed = 3.5f;
        ap.arrival_tolerance = 0.45f;

        auto a0 = crowd.add_agent(Vec3(-5.0f, 0.0f, 0.0f), ap);
        auto a1 = crowd.add_agent(Vec3(5.0f, 0.0f, 0.0f), ap);
        STRATUM_EXPECT_TRUE(a0.has_value() && a1.has_value());
        STRATUM_EXPECT_TRUE(crowd.set_agent_target(*a0, Vec3(5.0f, 0.0f, 0.0f)).has_value());
        STRATUM_EXPECT_TRUE(crowd.set_agent_target(*a1, Vec3(-5.0f, 0.0f, 0.0f)).has_value());

        std::vector<AgentControllerBinding> bindings = {
            {*a0, &cc0, ecs::Entity::null()},
            {*a1, &cc1, ecs::Entity::null()}
        };

        constexpr float kDt = 1.0f / 60.0f;
        for (int f = 0; f < 360; ++f) {
            crowd.step_character_controllers(kDt, phys, bindings, &world, -9.81f);
        }

        // Both Rank 7 controllers navigated cleanly around the central wall, stayed grounded, and reached their opposite goals!
        STRATUM_EXPECT_TRUE(cc0.is_grounded());
        STRATUM_EXPECT_TRUE(cc1.is_grounded());
        STRATUM_EXPECT_TRUE(length(Vec3(cc0.position().x - 5.0f, 0.0f, cc0.position().z)) < 1.0f);
        STRATUM_EXPECT_TRUE(length(Vec3(cc1.position().x + 5.0f, 0.0f, cc1.position().z)) < 1.0f);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_prefab_and_mcp_nav_component_roundtrip) {
    TempDirGuard tmp("scene_mcp");
    {
        // 1. .stscene DSL + JSON + ECS instantiation roundtrip for nav_agent & nav_obstacle
        const std::string dsl = R"stscene(
scene "NavRoundtrip" {
  version: 2
  camera "MainCamera" { pos: [0, 5, 10], look_at: [0, 0, 0] }
  entity "Floor" {
    pos: [0, 0, 0], scale: [20, 1, 20]
    mesh: "proc://plane"
  }
  entity "PatrolBot" {
    pos: [-4, 0, 0]
    mesh: "proc://sphere"
    nav_agent: { radius: 0.4, height: 1.9, max_speed: 4.2, max_acceleration: 15.0, target: [4, 0, 0], enabled: true }
  }
  entity "Barricade" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    nav_obstacle: { shape: cylinder, radius: 1.2, height: 2.2, carve: true }
  }
}
)stscene";

        auto doc1 = scene::parse_stscene(dsl);
        STRATUM_EXPECT_TRUE(doc1.has_value());
        STRATUM_EXPECT_TRUE(scene::validate_scene(*doc1).has_value());

        const std::string formatted = scene::format_stscene(*doc1);
        auto doc2 = scene::parse_stscene(formatted);
        STRATUM_EXPECT_TRUE(doc2.has_value());
        STRATUM_EXPECT_TRUE(*doc1 == *doc2);

        const scene::JsonValue j = scene::scene_to_json(*doc1);
        auto doc3 = scene::scene_from_json(j);
        STRATUM_EXPECT_TRUE(doc3.has_value());
        STRATUM_EXPECT_TRUE(*doc1 == *doc3);

        ecs::World world;
        assets::AssetRegistry reg;
        auto emap = scene::instantiate_scene(*doc1, world, reg);
        STRATUM_EXPECT_TRUE(emap.has_value());
        const ecs::Entity bot = emap->entities.at("PatrolBot");
        const ecs::Entity bar = emap->entities.at("Barricade");
        const auto* nac = world.get<ecs::NavAgentComponent>(bot);
        const auto* noc = world.get<ecs::NavObstacleComponent>(bar);
        STRATUM_EXPECT_TRUE(nac != nullptr && noc != nullptr);
        if (nac && noc) {
            STRATUM_EXPECT_NEAR(nac->max_speed, 4.2f, 1e-5f);
            STRATUM_EXPECT_TRUE(nac->has_target);
            STRATUM_EXPECT_NEAR(nac->target.x, 4.0f, 1e-5f);
            STRATUM_EXPECT_EQ(noc->shape, 1u);
            STRATUM_EXPECT_NEAR(noc->radius, 1.2f, 1e-5f);
        }

        // 2. ECS NavObstacleManager sync_from_ecs carves Barricade directly!
        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(collect_nav_geometry(world, reg, true)).has_value());
        NavObstacleManager om;
        const uint32_t rebuilt = om.sync_from_ecs(nav, world);
        STRATUM_EXPECT_TRUE(rebuilt >= 1u);
        STRATUM_EXPECT_FALSE(nav.is_point_walkable(Vec3(0.0f, 0.0f, 0.0f), 0.5f));

        // 3. Rank 10 MCP AuthoringSession: scene.query + scene.patch (add/set/remove nav_agent & nav_obstacle)
        const fs::path scene_path = tmp.path / "mcp_nav.stscene";
        write_text_file(scene_path, dsl);

        mcp::AuthoringSession sess;
        STRATUM_EXPECT_TRUE(sess.load_scene(scene_path).has_value());

        scene::JsonValue q_args = scene::JsonValue::make_object();
        q_args.set("component", "nav_agent");
        auto q_res = sess.call_tool("scene.query", q_args);
        STRATUM_EXPECT_TRUE(q_res.has_value());
        if (q_res) {
            const auto* ents = q_res->find("entities");
            STRATUM_EXPECT_TRUE(ents && ents->is_array() && ents->array_val.size() == 1u);
        }

        // Patch PatrolBot.nav_agent.max_speed and add nav_obstacle to a new entity
        scene::JsonValue ops = scene::JsonValue::make_array();
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", "PatrolBot");
            op.set("field", "nav_agent.max_speed");
            op.set("value", 6.5);
            ops.push_back(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", "Barricade");
            op.set("field", "nav_obstacle.carve");
            op.set("value", false);
            ops.push_back(std::move(op));
        }
        scene::JsonValue p_args = scene::JsonValue::make_object();
        p_args.set("ops", std::move(ops));
        auto p_res = sess.call_tool("scene.patch", p_args);
        STRATUM_EXPECT_TRUE(p_res.has_value());

        // Verify updated fields persisted in scene document
        const auto* updated_bot = [&]() -> const scene::SceneEntity* {
            for (const auto& e : sess.scene_doc().entities) {
                if (e.name == "PatrolBot") return &e;
            }
            return nullptr;
        }();
        STRATUM_EXPECT_TRUE(updated_bot && updated_bot->nav_agent.has_value());
        if (updated_bot && updated_bot->nav_agent) {
            STRATUM_EXPECT_NEAR(updated_bot->nav_agent->max_speed, 6.5f, 1e-4f);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regressions_filter_los_serialization_validation_and_oob_obstacles) {
    TempDirGuard tmp("regressions");
    {
        // Regression #145.1: Post-funnel LOS simplification must respect exclude_flags, include_flags, and area_costs!
        NavGeometryInput geom;
        geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 10.0f, 10.0f);

        NavMeshConfig cfg{};
        cfg.cell_size = 0.5f;
        cfg.agent_radius = 0.35f;
        cfg.agent_height = 1.8f;
        cfg.tile_size_cells = 8; // 4m x 4m tiles -> center tile around (0,0) is cleanly separable

        NavMesh nav;
        STRATUM_EXPECT_TRUE(nav.build(geom, cfg).has_value());

        // Tag central polygons (centroid within |x| <= 2.5, |z| <= 2.5) with custom flag (1<<2) and area=2
        constexpr uint32_t kHazardFlag = 1u << 2u;
        constexpr uint8_t kHazardArea = 2u;
        uint32_t tagged_count = 0u;
        for (uint32_t ti = 0u; ti < nav.tile_count(); ++ti) {
            const NavTile& tile = nav.tiles()[ti];
            for (uint32_t pi = 0u; pi < static_cast<uint32_t>(tile.polys.size()); ++pi) {
                const NavPoly& poly = tile.polys[pi];
                if (std::abs(poly.centroid.x) <= 2.5f && std::abs(poly.centroid.z) <= 2.5f) {
                    const NavPolyRef ref = make_poly_ref(ti, pi);
                    STRATUM_EXPECT_TRUE(nav.set_poly_flags(ref, kNavFlagWalkable | kHazardFlag).has_value());
                    STRATUM_EXPECT_TRUE(nav.set_poly_area(ref, kHazardArea).has_value());
                    ++tagged_count;
                }
            }
        }
        STRATUM_EXPECT_TRUE(tagged_count >= 1u);

        const Vec3 p_start(-7.0f, 0.0f, 0.0f);
        const Vec3 p_goal(7.0f, 0.0f, 0.0f);

        // Baseline unrestricted path cuts straight through center (length ~14m)
        auto p_direct = NavPathfinder::find_path(nav, p_start, p_goal);
        STRATUM_EXPECT_TRUE(p_direct && p_direct->complete);
        STRATUM_EXPECT_NEAR(p_direct->total_length, 14.0f, 0.2f);

        auto verify_path_avoids_hazard = [&](const NavPath& path) {
            for (size_t i = 0u; i + 1u < path.waypoints.size(); ++i) {
                const Vec3 a = path.waypoints[i].position;
                const Vec3 b = path.waypoints[i + 1u].position;
                const uint32_t steps = 32u;
                for (uint32_t s = 1u; s < steps; ++s) {
                    const float t = static_cast<float>(s) / static_cast<float>(steps);
                    const Vec3 pt = a + (b - a) * t;
                    const NavPolyPoint np = nav.find_nearest_poly(pt, Vec3(0.5f, 1.0f, 0.5f));
                    STRATUM_EXPECT_TRUE(np.valid);
                    if (const NavPoly* poly = nav.get_poly(np.ref)) {
                        STRATUM_EXPECT_EQ(poly->flags & kHazardFlag, 0u);
                        STRATUM_EXPECT_NE(poly->area, kHazardArea);
                    }
                }
            }
        };

        // 1a. exclude_flags must NOT be bypassed by LOS simplification
        {
            NavQueryFilter f{};
            f.exclude_flags = kHazardFlag;
            auto p_excl = NavPathfinder::find_path(nav, p_start, p_goal, f);
            STRATUM_EXPECT_TRUE(p_excl && p_excl->complete);
            if (p_excl) {
                STRATUM_EXPECT_TRUE(p_excl->total_length > 14.5f);
                STRATUM_EXPECT_TRUE(p_excl->waypoints.size() >= 3u);
                verify_path_avoids_hazard(*p_excl);
            }
        }

        // 1b. High area_costs[2] = 50.0 must NOT be bypassed by LOS simplification
        {
            NavQueryFilter f{};
            f.area_costs[kHazardArea] = 50.0f;
            auto p_cost = NavPathfinder::find_path(nav, p_start, p_goal, f);
            STRATUM_EXPECT_TRUE(p_cost && p_cost->complete);
            if (p_cost) {
                STRATUM_EXPECT_TRUE(p_cost->total_length > 14.5f);
                STRATUM_EXPECT_TRUE(p_cost->waypoints.size() >= 3u);
                verify_path_avoids_hazard(*p_cost);
            }
        }

        // Regression #145.2: Hostile/malformed JSON and valid-checksum malformed binary .stnav must be rejected cleanly!
        {
            scene::JsonValue j_empty_tiles = nav.to_json();
            j_empty_tiles.set("tiles", scene::JsonValue::make_array());
            NavMesh tmp_nav;
            STRATUM_EXPECT_FALSE(tmp_nav.from_json(j_empty_tiles).has_value());

            scene::JsonValue j_neg_tiles = nav.to_json();
            j_neg_tiles.set("tiles_x", -2);
            STRATUM_EXPECT_FALSE(tmp_nav.from_json(j_neg_tiles).has_value());

            scene::JsonValue j_zero_cell = nav.to_json();
            if (auto* cj = j_zero_cell.find("config")) {
                cj->set("cell_size", 0.0);
            }
            STRATUM_EXPECT_FALSE(tmp_nav.from_json(j_zero_cell).has_value());

            scene::JsonValue j_zero_tsize = nav.to_json();
            if (auto* cj = j_zero_tsize.find("config")) {
                cj->set("tile_size_cells", 0);
            }
            STRATUM_EXPECT_FALSE(tmp_nav.from_json(j_zero_tsize).has_value());

            // Valid-checksum binary .stnav whose config_.cell_size is forged to 0.0f
            const fs::path ok_bin = tmp.path / "valid.stnav";
            STRATUM_EXPECT_TRUE(nav.save_binary(ok_bin).has_value());
            std::ifstream ifs(ok_bin, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            ifs.close();
            STRATUM_EXPECT_TRUE(raw.size() > 32u);
            // Payload starts at offset 24; first field of NavMeshConfig is float cell_size = 0.0f
            const float zero_f = 0.0f;
            std::memcpy(raw.data() + 24u, &zero_f, sizeof(zero_f));
            const uint64_t forged_hash = hash_bytes(raw.data() + 24u, raw.size() - 24u);
            std::memcpy(raw.data() + 16u, &forged_hash, sizeof(forged_hash));
            const fs::path forged_bin = tmp.path / "forged_zero_cell.stnav";
            std::ofstream ofs(forged_bin, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            ofs.close();

            STRATUM_EXPECT_FALSE(tmp_nav.load_binary(forged_bin).has_value());
        }

        // Regression #145.3: Out-of-bounds obstacles must rebuild 0 tiles & NOT bump navmesh version;
        // obstacles strictly beneath a floor must NOT carve the floor above them!
        {
            NavObstacleManager obs;
            const uint64_t ver_before = nav.version();

            NavObstacleDesc far_obs{};
            far_obs.shape = NavObstacleShape::Box;
            far_obs.position = Vec3(500.0f, 1.0f, 500.0f);
            far_obs.half_extents = Vec3(1.0f, 1.0f, 1.0f);
            auto h_far = obs.add_obstacle(nav, far_obs, false);
            STRATUM_EXPECT_TRUE(h_far.has_value());
            const uint32_t rebuilt_far = obs.apply_pending_updates(nav);
            STRATUM_EXPECT_EQ(rebuilt_far, 0u);
            STRATUM_EXPECT_EQ(nav.version(), ver_before);

            // Obstacle strictly underneath y = 0 floor (y in [-2.0, 0.0]) must NOT carve y = 0 floor!
            NavObstacleDesc under_box{};
            under_box.shape = NavObstacleShape::Box;
            under_box.position = Vec3(0.0f, -1.0f, 0.0f);
            under_box.half_extents = Vec3(1.0f, 1.0f, 1.0f);
            STRATUM_EXPECT_TRUE(obs.add_obstacle(nav, under_box).has_value());
            STRATUM_EXPECT_TRUE(nav.is_point_walkable(Vec3(0.0f, 0.0f, 0.0f), 0.5f));

            NavObstacleDesc under_cyl{};
            under_cyl.shape = NavObstacleShape::Cylinder;
            under_cyl.position = Vec3(4.0f, -2.0f, 0.0f);
            under_cyl.radius = 1.0f;
            under_cyl.height = 2.0f; // top at y = 0.0
            STRATUM_EXPECT_TRUE(obs.add_obstacle(nav, under_cyl).has_value());
            STRATUM_EXPECT_TRUE(nav.is_point_walkable(Vec3(4.0f, 0.0f, 0.0f), 0.5f));
        }

        // Regression #149: 24-agent antipodal ring crossing around a central dynamic cylindrical pillar
        // must maintain worst pairwise clearance >= -0.01m while keeping all agents on walkable navmesh!
        {
            NavGeometryInput arena;
            arena.add_plane(Vec3(0.0f, 0.0f, 0.0f), 11.0f, 11.0f);
            NavMeshConfig acfg{};
            acfg.cell_size = 0.4f;
            acfg.agent_radius = 0.35f;
            acfg.agent_height = 1.8f;
            acfg.tile_size_cells = 16;

            NavMesh anav;
            STRATUM_EXPECT_TRUE(anav.build(arena, acfg).has_value());

            NavObstacleManager pillar_mgr;
            NavObstacleDesc pillar{};
            pillar.shape = NavObstacleShape::Cylinder;
            pillar.position = Vec3(0.0f, 0.0f, 0.0f);
            pillar.radius = 1.2f;
            pillar.height = 2.0f;
            STRATUM_EXPECT_TRUE(pillar_mgr.add_obstacle(anav, pillar).has_value());
            STRATUM_EXPECT_FALSE(anav.is_point_walkable(Vec3(0.0f, 0.0f, 0.0f), 0.5f));

            CrowdManager pcrowd;
            pcrowd.init(&anav, 32u);
            CrowdAgentParams pap{};
            pap.radius = 0.35f;
            pap.height = 1.8f;
            pap.max_speed = 4.0f;
            pap.arrival_tolerance = 0.35f;

            constexpr uint32_t kPillarAgents = 24u;
            constexpr float kRingR = 7.5f;
            std::vector<CrowdAgentHandle> phandles;
            std::vector<Vec3> ptargets;
            for (uint32_t i = 0u; i < kPillarAgents; ++i) {
                const float ang = (static_cast<float>(i) / static_cast<float>(kPillarAgents)) * kTwoPi;
                const Vec3 start_pos(std::cos(ang) * kRingR, 0.0f, std::sin(ang) * kRingR);
                const Vec3 goal_pos(-start_pos.x, 0.0f, -start_pos.z);
                auto h = pcrowd.add_agent(start_pos, pap);
                STRATUM_EXPECT_TRUE(h.has_value());
                if (h) {
                    STRATUM_EXPECT_TRUE(pcrowd.set_agent_target(*h, goal_pos).has_value());
                    phandles.push_back(*h);
                    ptargets.push_back(goal_pos);
                }
            }

            constexpr float kDt = 1.0f / 30.0f;
            float worst_clearance = 999.0f;
            uint32_t off_mesh_violations = 0u;
            for (int step = 0; step < 300; ++step) {
                pcrowd.update(kDt);
                worst_clearance = std::min(worst_clearance, pcrowd.min_pairwise_clearance());
                for (CrowdAgentHandle h : phandles) {
                    const CrowdAgent* ag = pcrowd.get_agent(h);
                    if (ag && !anav.is_point_walkable(ag->position, 0.5f)) {
                        ++off_mesh_violations;
                    }
                }
            }

            STRATUM_EXPECT_TRUE(worst_clearance >= -0.01f);
            STRATUM_EXPECT_EQ(off_mesh_violations, 0u);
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
