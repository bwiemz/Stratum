#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/editor/editor_ui.hpp"
#include "stratum/editor/editor_viewport.hpp"
#include "stratum/editor/gizmo.hpp"
#include "stratum/editor/scene_sync.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <numbers>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::editor;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

Float2 project_world_to_screen(const EditorViewport& vp,
                               Vec3 world_pos,
                               uint32_t vp_w,
                               uint32_t vp_h) {
    const Mat4 view_proj = vp.view_proj_matrix(vp_w, vp_h);
    const Vec4 clip = view_proj * Vec4(world_pos, 1.0f);
    const float ndc_x = clip.x / clip.w;
    const float ndc_y = clip.y / clip.w;
    // Vulkan perspective uses negative Y scale in proj[1][1] (ndc_y = -1 top, +1 bottom)
    const float px = (ndc_x * 0.5f + 0.5f) * static_cast<float>(vp_w);
    const float py = (ndc_y * 0.5f + 0.5f) * static_cast<float>(vp_h);
    return Float2{px, py};
}

void write_text(const fs::path& p, std::string_view txt) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
}

std::string read_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

} // namespace

STRATUM_TEST(viewport_camera_controls_and_ray_picking) {
    {
        EditorViewport vp;
        vp.yaw = 0.0f;
        vp.pitch = 0.0f;
        vp.distance = 10.0f;
        vp.target = Vec3(0.0f, 0.0f, 0.0f);

        const Vec3 init_pos = vp.camera_position();
        STRATUM_EXPECT_NEAR(init_pos.x, 0.0f, 1e-4);
        STRATUM_EXPECT_NEAR(init_pos.y, 0.0f, 1e-4);
        STRATUM_EXPECT_NEAR(init_pos.z, 10.0f, 1e-4);

        // Pick entities via screen_to_ray against MeshRendererComponent bounds
        ecs::World world;
        auto spawn_box = [&](Float3 pos) {
            ecs::Entity e = world.create_entity();
            ecs::TransformComponent tf{};
            tf.position = pos;
            tf.world_matrix = Mat4::trs(Vec3(pos), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));
            tf.dirty = false;
            world.add_component(e, tf);

            ecs::MeshRendererComponent mr{};
            mr.mesh_asset_id = 1u;
            mr.bounds_min = {-0.5f, -0.5f, -0.5f};
            mr.bounds_max = {0.5f, 0.5f, 0.5f};
            mr.visible = true;
            world.add_component(e, mr);
            return e;
        };

        const ecs::Entity ent_a = spawn_box({0.0f, 0.0f, 0.0f});
        const ecs::Entity ent_b = spawn_box({3.0f, 0.0f, 0.0f});

        const Float2 px_a = project_world_to_screen(vp, Vec3(0.0f, 0.0f, 0.0f), 640u, 480u);
        const Float2 px_b = project_world_to_screen(vp, Vec3(3.0f, 0.0f, 0.0f), 640u, 480u);

        const PickResult hit_a = vp.pick_entity(world, px_a.x, px_a.y, 640u, 480u);
        STRATUM_EXPECT_TRUE(hit_a.hit);
        STRATUM_EXPECT_EQ(hit_a.entity, ent_a);

        const PickResult hit_b = vp.pick_entity(world, px_b.x, px_b.y, 640u, 480u);
        STRATUM_EXPECT_TRUE(hit_b.hit);
        STRATUM_EXPECT_EQ(hit_b.entity, ent_b);

        const PickResult miss = vp.pick_entity(world, 20.0f, 20.0f, 640u, 480u);
        STRATUM_EXPECT_FALSE(miss.hit);

        // Orbit & zoom controls via InputSystem
        platform::InputSystem input;
        input.begin_frame();
        input.inject_mouse_position(320.0f, 240.0f);
        input.inject_mouse_button(3, true); // right mouse button -> orbit
        vp.update(input, 1.0f / 60.0f, true, false);

        input.begin_frame();
        input.inject_mouse_position(420.0f, 200.0f);
        input.inject_axis(platform::AxisId::Zoom, 1.0f);
        vp.update(input, 1.0f / 60.0f, true, false);

        STRATUM_EXPECT_TRUE(std::abs(vp.yaw) > 0.1f);
        STRATUM_EXPECT_TRUE(vp.distance < 10.0f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(transform_gizmo_modes_hit_test_and_drag) {
    {
        ecs::World world;
        const ecs::Entity ent = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 0.0f, 0.0f};
        tf.rotation = Quat::identity();
        tf.scale = {1.0f, 1.0f, 1.0f};
        tf.world_matrix = Mat4::identity();
        tf.dirty = false;
        world.add_component(ent, tf);

        const Vec3 cam_pos(0.0f, 2.0f, 10.0f);
        TransformGizmo gizmo;
        const float gscale = gizmo.compute_scale(Vec3(0.0f, 0.0f, 0.0f), cam_pos);
        STRATUM_EXPECT_TRUE(gscale > 0.1f);

        auto ray_from_cam_to = [&](Vec3 target_pt) -> Ray {
            return Ray{cam_pos, normalize(target_pt - cam_pos)};
        };

        // 1. Translate along X axis
        gizmo.mode = GizmoMode::Translate;
        const Ray ray_x_start = ray_from_cam_to(Vec3(0.55f * gscale, 0.0f, 0.0f));
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(gizmo.hit_test(ray_x_start, Vec3::zero(), Quat::identity(), gscale)),
                          static_cast<uint8_t>(GizmoAxis::X));
        STRATUM_EXPECT_TRUE(gizmo.begin_drag(ray_x_start, world, ent, cam_pos));
        STRATUM_EXPECT_TRUE(gizmo.dragging);
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(gizmo.active_axis), static_cast<uint8_t>(GizmoAxis::X));

        const Ray ray_x_drag = ray_from_cam_to(Vec3(0.55f * gscale + 2.0f, 0.0f, 0.0f));
        STRATUM_EXPECT_TRUE(gizmo.update_drag(ray_x_drag, world, ent));
        gizmo.end_drag();
        STRATUM_EXPECT_FALSE(gizmo.dragging);

        const auto* after_tr = world.get<ecs::TransformComponent>(ent);
        STRATUM_EXPECT_TRUE(after_tr != nullptr);
        if (after_tr) {
            STRATUM_EXPECT_NEAR(after_tr->position.x, 2.0f, 0.05);
            STRATUM_EXPECT_NEAR(after_tr->position.y, 0.0f, 1e-4);
        }

        // 2. Scale along Y axis
        if (auto* reset_tf = world.get<ecs::TransformComponent>(ent)) {
            reset_tf->position = {0.0f, 0.0f, 0.0f};
            reset_tf->world_matrix = Mat4::identity();
            reset_tf->dirty = false;
        }
        gizmo.mode = GizmoMode::Scale;
        const Ray ray_y_start = ray_from_cam_to(Vec3(0.0f, 0.55f * gscale, 0.0f));
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(gizmo.hit_test(ray_y_start, Vec3::zero(), Quat::identity(), gscale)),
                          static_cast<uint8_t>(GizmoAxis::Y));
        STRATUM_EXPECT_TRUE(gizmo.begin_drag(ray_y_start, world, ent, cam_pos));
        const Ray ray_y_drag = ray_from_cam_to(Vec3(0.0f, 0.55f * gscale + 1.0f, 0.0f));
        STRATUM_EXPECT_TRUE(gizmo.update_drag(ray_y_drag, world, ent));
        gizmo.end_drag();

        const auto* after_sc = world.get<ecs::TransformComponent>(ent);
        STRATUM_EXPECT_TRUE(after_sc != nullptr && after_sc->scale.y > 1.2f);

        // 3. Rotate around Z axis (ring radius = 0.90 * gscale in XY plane; use 45 deg to avoid Y-ring overlap)
        gizmo.mode = GizmoMode::Rotate;
        const float r45 = 0.90f * gscale * 0.70710678f;
        const Ray ray_z_ring = ray_from_cam_to(Vec3(r45, r45, 0.0f));
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(gizmo.hit_test(ray_z_ring, Vec3::zero(), Quat::identity(), gscale)),
                          static_cast<uint8_t>(GizmoAxis::Z));
        STRATUM_EXPECT_TRUE(gizmo.begin_drag(ray_z_ring, world, ent, cam_pos));
        const Ray ray_z_drag = ray_from_cam_to(Vec3(-r45, r45, 0.0f));
        STRATUM_EXPECT_TRUE(gizmo.update_drag(ray_z_drag, world, ent));
        gizmo.end_drag();

        const auto* after_rot = world.get<ecs::TransformComponent>(ent);
        STRATUM_EXPECT_TRUE(after_rot != nullptr && std::abs(after_rot->rotation.z) > 0.2f);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(live_scene_sync_roundtrip_and_external_edit_reconcile) {
    TempDirGuard tmp("editor_sync");
    const fs::path scene_path = tmp.path / "live.stscene";

    {
        auto doc_res = scene::SceneBuilder("LiveSyncTest")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f})
            .entity("Crate")
                .pos(1.0f, 2.0f, 3.0f)
                .mesh("proc://cube")
                .pbr({0.8f, 0.3f, 0.2f}, 0.4f, 0.1f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        scene::SceneDocument doc = *doc_res;
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

        ecs::World world;
        assets::AssetRegistry assets;
        auto emap_res = scene::instantiate_scene(doc, world, assets, tmp.path);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        scene::EntityMap emap = std::move(*emap_res);

        LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(scene_path).has_value());

        // No external change -> poll returns false
        auto poll0 = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(poll0.has_value() && !*poll0);

        // Editor mutation -> save_atomic -> self-reload prevented by last_written_hash_
        const ecs::Entity crate_ent = emap.entities.at("Crate");
        if (auto* tf = world.get<ecs::TransformComponent>(crate_ent)) {
            tf->position = {4.5f, 2.0f, -1.5f};
        }
        LiveSceneSync::sync_ecs_transform_to_doc(world, crate_ent, doc.entities[0]);
        STRATUM_EXPECT_TRUE(sync.apply_editor_mutation(doc, world, assets, emap, scene_path, tmp.path, true).has_value());
        STRATUM_EXPECT_NE(sync.last_written_hash(), 0ULL);

        auto poll_self = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(poll_self.has_value() && !*poll_self);

        const std::string saved_txt = read_text(scene_path);
        STRATUM_EXPECT_TRUE(saved_txt.find("4.5") != std::string::npos);

        // Transient empty / partial external write is ignored cleanly without corrupting world
        write_text(scene_path, "");
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }
        auto poll_empty = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(!poll_empty.has_value() || !*poll_empty);
        STRATUM_EXPECT_TRUE(world.is_alive(crate_ent));

        write_text(scene_path, "scene \"Partial\" {\n  entity \"Broken\" {");
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        auto poll_partial = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(!poll_partial.has_value() || !*poll_partial);
        STRATUM_EXPECT_TRUE(world.is_alive(crate_ent));

        // Valid external edit adding ExternalOrb and moving Crate to [7, 3, -1]
        auto ext_doc_res = scene::SceneBuilder("LiveSyncTest")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f})
            .entity("Crate")
                .pos(7.0f, 3.0f, -1.0f)
                .mesh("proc://cube")
                .pbr({0.8f, 0.3f, 0.2f}, 0.4f, 0.1f)
            .entity("ExternalOrb")
                .pos(-2.0f, 1.5f, 0.0f)
                .mesh("proc://sphere")
            .build();
        STRATUM_EXPECT_TRUE(ext_doc_res.has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *ext_doc_res).has_value());
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(3), ec);
        }

        auto poll_ext = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(poll_ext.has_value() && *poll_ext);
        STRATUM_EXPECT_TRUE(emap.entities.contains("ExternalOrb"));
        const auto* crate_tf_after = world.get<ecs::TransformComponent>(emap.entities.at("Crate"));
        STRATUM_EXPECT_TRUE(crate_tf_after != nullptr);
        if (crate_tf_after) {
            STRATUM_EXPECT_NEAR(crate_tf_after->position.x, 7.0f, 1e-4);
            STRATUM_EXPECT_NEAR(crate_tf_after->position.y, 3.0f, 1e-4);
            STRATUM_EXPECT_NEAR(crate_tf_after->position.z, -1.0f, 1e-4);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(headless_editor_app_ui_gizmo_and_overlay_ppm) {
    TempDirGuard tmp("editor_app");
    const fs::path scene_path = tmp.path / "editor_scene.stscene";
    const fs::path ppm_path = tmp.path / "editor_overlay.ppm";

    {
        auto doc_res = scene::SceneBuilder("EditorScene")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 1.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
            .entity("Ground")
                .scale(20.0f, 1.0f, 20.0f)
                .mesh("proc://plane")
                .pbr({0.35f, 0.38f, 0.42f}, 0.7f, 0.0f)
            .entity("PlayerCrate")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.9f, 0.3f, 0.15f}, 0.3f, 0.15f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *doc_res).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = true;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.is_initialized());
        STRATUM_EXPECT_TRUE(app.ui().is_initialized());
        STRATUM_EXPECT_TRUE(app.gizmo().is_initialized());

        // Frame 0: initial build
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.ui().vertex_count() > 0u);

        // Helper for synthetic press+release UI button click (UiCanvas triggers buttons on release)
        auto click_ui = [&](float px, float py) {
            app.input().inject_mouse_position(px, py);
            app.input().inject_mouse_button(1, true);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
            app.input().inject_mouse_button(1, false);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        };

        // 1. Click Toolbar "Rotate" button (x=76..144, y=4..28) -> switches gizmo mode
        click_ui(110.0f, 16.0f);
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.gizmo().mode), static_cast<uint8_t>(GizmoMode::Rotate));

        // Switch back to Translate via "Move" button (x=8..70, y=4..28)
        click_ui(39.0f, 16.0f);
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.gizmo().mode), static_cast<uint8_t>(GizmoMode::Translate));

        // 2. Click Hierarchy text_input ("hier_new_name" at x=8..142, y=62..84) and inject UTF-8 text
        app.input().inject_mouse_position(70.0f, 73.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.ui().wants_keyboard());

        app.input().inject_mouse_button(1, false);
        app.input().inject_text_input("_Test");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // Click Hierarchy "+Add" button (x=148..190, y=62..84)
        click_ui(168.0f, 73.0f);
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("Entity_Test"));

        // 3. Select PlayerCrate, drag its Translate X gizmo handle in viewport
        app.select_entity("PlayerCrate");
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("PlayerCrate"));
        const float pre_drag_x = app.world().get<ecs::TransformComponent>(app.selected_entity())->position.x;

        // Position camera squarely in front of PlayerCrate at (0, 1, 8) so viewport_rect contains gizmo X handle
        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.0f;
        app.viewport().distance = 8.0f;
        app.viewport().target = Vec3(0.0f, 1.0f, 0.0f);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const Vec3 crate_pos(0.0f, 1.0f, 0.0f);
        const float gscale = app.gizmo().compute_scale(crate_pos, app.viewport().camera_position());
        const Float2 px_start = project_world_to_screen(app.viewport(), crate_pos + Vec3(0.55f * gscale, 0.0f, 0.0f), 1280u, 720u);
        const Float2 px_drag = project_world_to_screen(app.viewport(), crate_pos + Vec3(0.55f * gscale + 1.5f, 0.0f, 0.0f), 1280u, 720u);

        app.input().inject_mouse_position(px_start.x, px_start.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.gizmo().dragging);

        app.input().inject_mouse_position(px_drag.x, px_drag.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.gizmo().dragging);

        const float post_drag_x = app.world().get<ecs::TransformComponent>(app.selected_entity())->position.x;
        STRATUM_EXPECT_TRUE(post_drag_x > pre_drag_x + 0.5f);

        // 4. External disk edit preserves editor camera & selection while reconciling scene
        app.viewport().yaw = 0.85f;
        {
            scene::SceneDocument ext_doc = app.scene_doc();
            ext_doc.entities[0].material->albedo = {0.2f, 0.6f, 0.4f, 1.0f};
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, ext_doc).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(4), ec);
        }
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("PlayerCrate"));
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.85f, 1e-4);

        // 5. Render final frame & verify headless Vulkan composited PPM (scene + gizmo + UI)
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_path).has_value());
        {
            std::ifstream ifs(ppm_path, std::ios::binary);
            STRATUM_EXPECT_TRUE(ifs.is_open());
            std::string magic;
            uint32_t pw = 0, ph = 0, pmax = 0;
            ifs >> magic >> pw >> ph >> pmax;
            char nl = 0;
            ifs.get(nl);
            STRATUM_EXPECT_EQ(magic, std::string("P6"));
            STRATUM_EXPECT_EQ(pw, 1280u);
            STRATUM_EXPECT_EQ(ph, 720u);
            std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3u);
            ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
            STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), pixels.size());

            std::unordered_set<uint32_t> unique_colors;
            for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
                unique_colors.insert((uint32_t(pixels[i]) << 16) | (uint32_t(pixels[i + 1]) << 8) | pixels[i + 2]);
                if (unique_colors.size() > 64) break;
            }
            STRATUM_EXPECT_TRUE(unique_colors.size() > 32);
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_concurrent_save_atomic_and_nextgen_depth_gizmo) {
    TempDirGuard tmp("editor_reg");
    const fs::path scene_path = tmp.path / "concurrent.stscene";
    const fs::path ppm_path = tmp.path / "nextgen_depth_gizmo.ppm";

    {
        auto doc_res = scene::SceneBuilder("ConcurrentNextGen")
            .camera("MainCam", {0.0f, 3.0f, 8.0f}, {0.0f, 0.5f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
            .entity("Ground")
                .scale(20.0f, 1.0f, 20.0f)
                .mesh("proc://plane")
                .pbr({0.35f, 0.4f, 0.45f}, 0.6f, 0.1f)
            .entity("Box")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.9f, 0.35f, 0.2f}, 0.35f, 0.2f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        const scene::SceneDocument doc = *doc_res;
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

        // 1. Concurrent 2-thread LiveSceneSync::save_atomic (50 saves/thread) -> 0 ENOENT errors
        std::atomic<uint32_t> failures{0};
        auto writer_fn = [&](float offset_x) {
            LiveSceneSync local_sync;
            scene::SceneDocument local_doc = doc;
            for (int i = 0; i < 50; ++i) {
                local_doc.entities[1].pos.x = offset_x + static_cast<float>(i) * 0.01f;
                if (!local_sync.save_atomic(scene_path, local_doc).has_value()) {
                    failures.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        };
        std::thread t1(writer_fn, 0.0f);
        std::thread t2(writer_fn, 10.0f);
        t1.join();
        t2.join();
        STRATUM_EXPECT_EQ(failures.load(), 0u);

        auto reloaded = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(reloaded.has_value());

        // 2. EditorApp with nextgen_rendering = true and gizmo().depth_test = true
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        app.gizmo().depth_test = true;
        app.select_entity("Box");

        for (int f = 0; f < 4; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        }
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_path).has_value());
        {
            std::ifstream ifs(ppm_path, std::ios::binary);
            STRATUM_EXPECT_TRUE(ifs.is_open());
            std::string magic;
            uint32_t pw = 0, ph = 0, pmax = 0;
            ifs >> magic >> pw >> ph >> pmax;
            char nl = 0;
            ifs.get(nl);
            STRATUM_EXPECT_EQ(magic, std::string("P6"));
            STRATUM_EXPECT_EQ(pw, 640u);
            STRATUM_EXPECT_EQ(ph, 480u);
            std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3u);
            ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
            STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), pixels.size());
        }
        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(failed_scene_reload_preserves_world_and_assets) {
    TempDirGuard tmp("editor_failed_reload");
    const fs::path scene_path = tmp.path / "reload_safety.stscene";

    {
        auto doc_res = scene::SceneBuilder("ReloadSafety")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f})
            .entity("Crate")
                .pos(1.0f, 2.0f, 3.0f)
                .mesh("proc://cube")
                .pbr({0.8f, 0.3f, 0.2f}, 0.4f, 0.1f)
            .entity("ChildOrb")
                .parent("Crate")
                .pos(0.0f, 1.5f, 0.0f)
                .mesh("proc://sphere")
                .pbr({0.2f, 0.7f, 0.9f}, 0.2f, 0.6f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        scene::SceneDocument doc = *doc_res;
        doc.entities[0].material->albedo_tex = "tex://checker";
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

        ecs::World world;
        assets::AssetRegistry assets;
        auto emap_res = scene::instantiate_scene(doc, world, assets, tmp.path);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        scene::EntityMap emap = std::move(*emap_res);

        LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(scene_path).has_value());

        const ecs::Entity crate_ent = emap.entities.at("Crate");
        const ecs::Entity child_ent = emap.entities.at("ChildOrb");
        const uint64_t orig_crate_mesh_id = world.get<ecs::MeshRendererComponent>(crate_ent)->mesh_asset_id;
        const uint64_t orig_crate_tex_id = world.get<ecs::MaterialComponent>(crate_ent)->albedo_tex_id;
        const size_t orig_mesh_count = assets.mesh_count();
        const size_t orig_tex_count = assets.texture_count();
        const uint64_t orig_tracked_bytes = assets.tracked_bytes();
        STRATUM_EXPECT_NE(orig_crate_tex_id, 0ULL);

        // 1. Exact repro: replace existing entities with one referencing a missing mesh
        {
            auto broken_res = scene::SceneBuilder("ReloadSafety")
                .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("Missing")
                    .pos(0.0f, 0.0f, 0.0f)
                    .mesh("does_not_exist.obj")
                .build();
            STRATUM_EXPECT_TRUE(broken_res.has_value());
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *broken_res).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }

        auto poll_missing = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_FALSE(poll_missing.has_value());

        // Active world, doc, entity_map, surviving handles, hierarchy, transforms, and assets must be untouched
        STRATUM_EXPECT_EQ(doc.entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap.entities.size(), 2u);
        STRATUM_EXPECT_TRUE(emap.entities.contains("Crate"));
        STRATUM_EXPECT_TRUE(emap.entities.contains("ChildOrb"));
        STRATUM_EXPECT_EQ(emap.entities.at("Crate"), crate_ent);
        STRATUM_EXPECT_EQ(emap.entities.at("ChildOrb"), child_ent);
        STRATUM_EXPECT_TRUE(world.is_alive(crate_ent));
        STRATUM_EXPECT_TRUE(world.is_alive(child_ent));
        STRATUM_EXPECT_TRUE(world.has<ecs::HierarchyComponent>(child_ent));
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(child_ent)->parent, crate_ent);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.x, 1.0f, 1e-5);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.y, 2.0f, 1e-5);
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(child_ent)->world_matrix.cols[3].y, 3.5f, 1e-4);
        STRATUM_EXPECT_EQ(assets.mesh_count(), orig_mesh_count);
        STRATUM_EXPECT_EQ(assets.texture_count(), orig_tex_count);
        STRATUM_EXPECT_EQ(assets.tracked_bytes(), orig_tracked_bytes);

        // 2. Multi-entity partial failure (valid new mesh/texture + missing texture on later entity)
        {
            auto partial_res = scene::SceneBuilder("ReloadSafety")
                .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("Crate")
                    .pos(9.0f, 8.0f, 7.0f)
                    .mesh("proc://torus")
                    .pbr({0.1f, 0.9f, 0.2f}, 0.5f, 0.2f)
                .entity("NewValid")
                    .pos(-4.0f, 1.0f, 0.0f)
                    .mesh("proc://cylinder")
                .entity("BrokenTex")
                    .pos(2.0f, 1.0f, 0.0f)
                    .mesh("proc://cube")
                    .pbr({1.0f, 1.0f, 1.0f}, 0.5f, 0.0f)
                .build();
            STRATUM_EXPECT_TRUE(partial_res.has_value());
            partial_res->entities[0].material->normal_tex = "tex://brick_normal";
            partial_res->entities[2].material->albedo_tex = "missing_texture_file.png";
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *partial_res).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }

        auto poll_partial = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_FALSE(poll_partial.has_value());

        // Zero partial mutations and newly loaded torus/cylinder/brick_normal rolled back
        STRATUM_EXPECT_EQ(doc.entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap.entities.size(), 2u);
        STRATUM_EXPECT_FALSE(emap.entities.contains("NewValid"));
        STRATUM_EXPECT_FALSE(emap.entities.contains("BrokenTex"));
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.x, 1.0f, 1e-5);
        STRATUM_EXPECT_EQ(world.get<ecs::MeshRendererComponent>(crate_ent)->mesh_asset_id, orig_crate_mesh_id);
        STRATUM_EXPECT_EQ(world.get<ecs::MaterialComponent>(crate_ent)->albedo_tex_id, orig_crate_tex_id);
        STRATUM_EXPECT_EQ(world.get<ecs::HierarchyComponent>(child_ent)->parent, crate_ent);
        STRATUM_EXPECT_EQ(assets.mesh_count(), orig_mesh_count);
        STRATUM_EXPECT_EQ(assets.texture_count(), orig_tex_count);
        STRATUM_EXPECT_EQ(assets.tracked_bytes(), orig_tracked_bytes);

        // 3. Direct sync_doc_entity_to_ecs and apply_editor_mutation atomicity on asset failure
        {
            scene::SceneEntity bad_desc = doc.entities[0];
            bad_desc.name = "RenamedBeforeFail";
            bad_desc.pos = {99.0f, 99.0f, 99.0f};
            bad_desc.mesh = "missing_direct.obj";
            auto st = LiveSceneSync::sync_doc_entity_to_ecs(bad_desc, world, assets, crate_ent, tmp.path);
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(world.get<ecs::NameComponent>(crate_ent)->view(), std::string_view("Crate"));
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.x, 1.0f, 1e-5);
            STRATUM_EXPECT_EQ(assets.mesh_count(), orig_mesh_count);
        }
        {
            scene::SceneDocument bad_doc = doc;
            bad_doc.entities[0].pos = {55.0f, 0.0f, 0.0f};
            bad_doc.entities[0].mesh = "proc://cone";
            bad_doc.entities[1].mesh = "missing_mutation.obj";
            auto st = sync.apply_editor_mutation(bad_doc, world, assets, emap, scene_path, tmp.path, false);
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.x, 1.0f, 1e-5);
            STRATUM_EXPECT_EQ(world.get<ecs::MeshRendererComponent>(crate_ent)->mesh_asset_id, orig_crate_mesh_id);
            STRATUM_EXPECT_EQ(assets.mesh_count(), orig_mesh_count);
            STRATUM_EXPECT_EQ(assets.tracked_bytes(), orig_tracked_bytes);
        }

        // 4. Subsequent valid external edit recovers cleanly while preserving surviving entity handle
        {
            auto valid_res = scene::SceneBuilder("ReloadSafety")
                .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 0.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("Crate")
                    .pos(5.0f, 2.0f, -1.0f)
                    .mesh("proc://cube")
                    .pbr({0.4f, 0.8f, 0.3f}, 0.3f, 0.1f)
                .entity("RecoveredOrb")
                    .parent("Crate")
                    .pos(0.0f, 2.0f, 0.0f)
                    .mesh("proc://sphere")
                .build();
            STRATUM_EXPECT_TRUE(valid_res.has_value());
            valid_res->entities[0].material->normal_tex = "tex://brick_normal";
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *valid_res).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(3), ec);
        }

        auto poll_ok = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(poll_ok.has_value() && *poll_ok);
        STRATUM_EXPECT_EQ(emap.entities.at("Crate"), crate_ent);
        STRATUM_EXPECT_TRUE(emap.entities.contains("RecoveredOrb"));
        STRATUM_EXPECT_FALSE(emap.entities.contains("ChildOrb"));
        STRATUM_EXPECT_FALSE(world.is_alive(child_ent));
        STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(crate_ent)->position.x, 5.0f, 1e-5);
        STRATUM_EXPECT_EQ(world.get<ecs::MaterialComponent>(crate_ent)->albedo_tex_id, 0ULL);
        STRATUM_EXPECT_NE(world.get<ecs::MaterialComponent>(crate_ent)->normal_tex_id, 0ULL);
        STRATUM_EXPECT_EQ(
            world.get<ecs::HierarchyComponent>(emap.entities.at("RecoveredOrb"))->parent,
            crate_ent);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(chained_editor_failed_reload_and_fixed_step_play) {
    TempDirGuard tmp("editor_chain_01_02");
    const fs::path scene_path = tmp.path / "chain.stscene";

    {
        auto doc_res = scene::SceneBuilder("Chain0102")
            .settings({0.0f, 0.0f, 0.0f}, {0.1f, 0.1f, 0.12f})
            .camera("MainCam", {0.0f, 4.0f, 12.0f}, {0.0f, 1.0f, 0.0f})
            .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f)
            .entity("Ground")
                .pos(0.0f, -2.0f, 0.0f)
                .scale(20.0f, 1.0f, 20.0f)
                .mesh("proc://plane")
                .pbr({0.35f, 0.38f, 0.42f}, 0.7f, 0.0f)
            .entity("DynamicCrate")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.9f, 0.3f, 0.15f}, 0.3f, 0.15f)
                .box_physics(ecs::BodyType::Dynamic, 1.0f, {0.5f, 0.5f, 0.5f}, 0.0f, 0.5f)
            .build();
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        doc_res->entities[1].physics->linear_damping = 0.0f;
        doc_res->entities[1].physics->angular_damping = 0.0f;
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *doc_res).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.select_entity("DynamicCrate");
        app.viewport().yaw = 0.65f;
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const ecs::Entity crate_handle = app.selected_entity();
        const size_t orig_mesh_count = app.assets().mesh_count();
        const uint64_t orig_bytes = app.assets().tracked_bytes();
        STRATUM_EXPECT_TRUE(app.world().is_alive(crate_handle));

        // 1. Write broken external scene replacing DynamicCrate with missing mesh (Item 0.2)
        {
            auto broken_res = scene::SceneBuilder("Chain0102")
                .settings({0.0f, 0.0f, 0.0f}, {0.1f, 0.1f, 0.12f})
                .camera("MainCam", {0.0f, 4.0f, 12.0f}, {0.0f, 1.0f, 0.0f})
                .light("Sun", {-0.4f, -1.0f, -0.3f})
                .entity("BrokenEntity")
                    .mesh("nonexistent_asset.obj")
                .build();
            STRATUM_EXPECT_TRUE(broken_res.has_value());
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, *broken_res).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }

        auto poll_fail = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(poll_fail.has_value());
        STRATUM_EXPECT_TRUE(app.status_message().find("Reload failed:") != std::string::npos);

        // Selection, entity handle, doc, camera, and AssetRegistry remain completely undamaged
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 2u);
        STRATUM_EXPECT_EQ(app.selected_entity(), crate_handle);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("DynamicCrate"));
        STRATUM_EXPECT_TRUE(app.world().is_alive(crate_handle));
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.65f, 1e-5);
        STRATUM_EXPECT_EQ(app.assets().mesh_count(), orig_mesh_count);
        STRATUM_EXPECT_EQ(app.assets().tracked_bytes(), orig_bytes);

        // 2. Restore valid scene on disk (with extra marker) -> clean recovery preserving handle/selection/camera
        {
            scene::SceneDocument valid_doc = *doc_res;
            scene::SceneEntity marker{};
            marker.name = "Marker";
            marker.pos = {0.0f, 4.0f, 0.0f};
            marker.mesh = "proc://sphere";
            valid_doc.entities.push_back(marker);
            STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, valid_doc).has_value());
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }

        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Reloaded from disk"));
        STRATUM_EXPECT_EQ(app.selected_entity(), crate_handle);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("DynamicCrate"));
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.65f, 1e-5);
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("Marker"));

        // 3. Chain Item 0.1 + Rank 5: Play mode fixed-step physics runs cleanly at 30 FPS (2 substeps/frame)
        //    while keeping authoring scene_doc() strictly isolated and restoring pre-Play poses on Stop!
        app.set_sim_running(true);
        const auto* rb = app.world().get<ecs::RigidBodyDescComponent>(crate_handle);
        STRATUM_EXPECT_TRUE(rb != nullptr && app.physics().is_valid_body(rb->body_handle));
        const uint32_t body_h = rb->body_handle;

        // Constant 10 N force for 1.0 s at 30 FPS (1 kg, gravity=0, damping=0) -> 10.0 m/s
        for (int f = 0; f < 30; ++f) {
            app.physics().apply_force(body_h, Vec3(10.0f, 0.0f, 0.0f));
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 30.0f).has_value());
        }

        STRATUM_EXPECT_NEAR(app.physics().body_linear_velocity(body_h).x, 10.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(crate_handle)->position.x,
                            (60.0f * 61.0f * 0.5f) * 10.0f / 3600.0f, 1e-3f);
        // Rank 5 Play/Stop isolation: authoring SceneDocument MUST remain completely untouched during Play
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[1].pos.x, 0.0f, 1e-5f);

        // Stopping Play mode restores exact pre-Play ECS transform and zero velocity
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        const ecs::Entity restored_crate = app.entity_map().entities.at("DynamicCrate");
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(restored_crate)->position.x, 0.0f, 1e-5f);
        const auto* restored_rb = app.world().get<ecs::RigidBodyDescComponent>(restored_crate);
        STRATUM_EXPECT_TRUE(restored_rb != nullptr);
        if (restored_rb) {
            STRATUM_EXPECT_NEAR(app.physics().body_linear_velocity(restored_rb->body_handle).x, 0.0f, 1e-5f);
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(editor_transactional_hot_reload_subsystems_and_antithrash) {
    TempDirGuard tmp("editor_rank2_tx");
    const fs::path scene_path = tmp.path / "tx_editor.stscene";
    const fs::path good_script = tmp.path / "good.stscript";
    const fs::path bad_script = tmp.path / "bad.stscript";
    const fs::path bad_wav = tmp.path / "bad.wav";

    auto write_text = [](const fs::path& p, std::string_view s) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    auto write_ppm = [](const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs << "P6\n2 2\n255\n";
        for (int i = 0; i < 4; ++i) {
            ofs.put(static_cast<char>(r));
            ofs.put(static_cast<char>(g));
            ofs.put(static_cast<char>(b));
        }
    };

    write_ppm(tmp.path / "dir_a" / "tex.ppm", 230, 60, 40);
    write_ppm(tmp.path / "dir_b" / "tex.ppm", 40, 210, 80);
    write_text(good_script, "var step_v = 1.0\non_update { add_pos(step_v * dt, 0.0, 0.0) }\n");
    write_text(bad_script, "on_update { invalid_syntax((( }\n");
    write_text(bad_wav, "NOT_A_WAV_FILE");

    write_text(scene_path, R"stscene(
scene "EditorTxReload" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.12, 0.14] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "ParentCrate" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.3, 0.2], roughness: 0.4, metallic: 0.1, albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm" }
    script: { uri: "good.stscript", kind: "vm", enabled: true }
  }
  entity "ChildSphere" {
    parent: "ParentCrate"
    pos: [0, 2, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.8, 0.9], roughness: 0.3, metallic: 0.2 }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.select_entity("ChildSphere");
        app.viewport().yaw = 0.85f;
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const ecs::Entity parent_h = app.entity_map().entities.at("ParentCrate");
        const ecs::Entity child_h = app.selected_entity();
        const size_t meshes_before = app.assets().mesh_count();
        const size_t tex_before = app.assets().texture_count();
        const uint64_t bytes_before = app.assets().tracked_bytes();
        STRATUM_EXPECT_EQ(tex_before, 2u); // sRGB + linear dir_a/tex.ppm

        // 1. Broken .stscript external edit fails atomically & sets anti-thrash hash
        write_text(scene_path, R"stscene(
scene "EditorTxReload" {
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0.5, 0] }
  entity "NewTorus" {
    mesh: "proc://torus"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_b/tex.ppm" }
    script: { uri: "bad.stscript", kind: "vm", enabled: true }
  }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }

        auto fail1 = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(fail1.has_value());
        STRATUM_EXPECT_TRUE(app.status_message().find("Reload failed:") != std::string::npos);
        STRATUM_EXPECT_NE(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_FALSE(app.sync().last_error().empty());

        // Selection, handles, hierarchy, camera, and AssetRegistry completely undamaged
        STRATUM_EXPECT_EQ(app.selected_entity(), child_h);
        STRATUM_EXPECT_EQ(app.entity_map().entities.at("ParentCrate"), parent_h);
        STRATUM_EXPECT_EQ(app.world().get<ecs::HierarchyComponent>(child_h)->parent, parent_h);
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.85f, 1e-5f);
        STRATUM_EXPECT_EQ(app.assets().mesh_count(), meshes_before);
        STRATUM_EXPECT_EQ(app.assets().texture_count(), tex_before);
        STRATUM_EXPECT_EQ(app.assets().tracked_bytes(), bytes_before);

        // 2. Anti-thrash: unchanged broken file returns false on subsequent frame so editor keeps rendering
        auto poll_same_broken = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll_same_broken.has_value() && !*poll_same_broken);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // 3. Corrupt audio WAV edit also fails atomically with 0 asset leaks
        write_text(scene_path, R"stscene(
scene "EditorTxReload" {
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0.5, 0] }
  entity "BadAudio" {
    mesh: "proc://capsule"
    material: { albedo: [1, 1, 1], albedo_tex: "dir_b/tex.ppm" }
    audio: { uri: "bad.wav" }
  }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        STRATUM_EXPECT_FALSE(app.poll_disk_changes().has_value());
        STRATUM_EXPECT_EQ(app.selected_entity(), child_h);
        STRATUM_EXPECT_EQ(app.assets().mesh_count(), meshes_before);
        STRATUM_EXPECT_EQ(app.assets().texture_count(), tex_before);
        STRATUM_EXPECT_EQ(app.assets().tracked_bytes(), bytes_before);

        // 4. Valid external edit recovers cleanly, preserving handles, selection, & camera
        write_text(scene_path, R"stscene(
scene "EditorTxReload" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.12, 0.14] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "ParentCrate" {
    pos: [3, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.3, 0.2], roughness: 0.4, metallic: 0.1, albedo_tex: "dir_a/tex.ppm", orm_tex: "dir_a/tex.ppm", normal_tex: "dir_b/tex.ppm" }
    script: { uri: "good.stscript", kind: "vm", enabled: true }
  }
  entity "ChildSphere" {
    parent: "ParentCrate"
    pos: [0, 2.5, 0]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.8, 0.9], roughness: 0.3, metallic: 0.2 }
  }
  entity "NewBeacon" {
    pos: [-2, 1, 0]
    mesh: "proc://cylinder"
  }
}
)stscene");
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(3), ec);
        }

        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Reloaded from disk"));
        STRATUM_EXPECT_EQ(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_EQ(app.entity_map().entities.at("ParentCrate"), parent_h);
        STRATUM_EXPECT_EQ(app.selected_entity(), child_h);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("ChildSphere"));
        STRATUM_EXPECT_EQ(app.world().get<ecs::HierarchyComponent>(child_h)->parent, parent_h);
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.85f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("NewBeacon"));
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(child_h)->world_matrix.cols[3].x, 3.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(child_h)->world_matrix.cols[3].y, 3.5f, 1e-4f);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(editor_step_frame_survives_broken_reload_and_revert_clears_failed_hash) {
    TempDirGuard tmp("editor_rank2_revert");
    const fs::path scene_path = tmp.path / "revert.stscene";

    auto write_text = [](const fs::path& p, std::string_view s) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    const std::string valid_v1 = R"stscene(
scene "RevertScene" {
  settings { gravity: [0, 0, 0], ambient: [0.1, 0.1, 0.12] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Anchor" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
    material: { albedo: [0.8, 0.4, 0.2], roughness: 0.4, metallic: 0.1 }
  }
}
)stscene";

    const std::string broken_b1 = R"stscene(
scene "RevertScene" {
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0] }
  entity "BrokenMesh" {
    mesh: "definitely_missing_mesh.obj"
  }
}
)stscene";

    // 1. EditorApp::step_frame() survives broken external edit & V1 -> B1 -> V1 -> B1 clears failed hash
    {
        write_text(scene_path, valid_v1);

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        app.select_entity("Anchor");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const ecs::Entity anchor_h = app.selected_entity();
        const size_t meshes_before = app.assets().mesh_count();

        // Write broken B1 and call step_frame() DIRECTLY (simulating EditorApp::run())
        write_text(scene_path, broken_b1);
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(1), ec);
        }

        // Regression #4: step_frame() MUST NOT return error/abort run() on broken external edit
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.status_message().starts_with("Reload failed:"));
        STRATUM_EXPECT_NE(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_FALSE(app.sync().last_error().empty());
        STRATUM_EXPECT_EQ(app.selected_entity(), anchor_h);
        STRATUM_EXPECT_EQ(app.assets().mesh_count(), meshes_before);

        // Anti-thrash: unchanged B1 returns false and keeps "Reload failed:" banner
        auto poll_unchanged = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll_unchanged.has_value() && !*poll_unchanged);
        STRATUM_EXPECT_NE(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_TRUE(app.status_message().starts_with("Reload failed:"));

        // Regression #6: Reverting file back to original valid V1 clears last_failed_hash, last_error, & banner
        write_text(scene_path, valid_v1);
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(2), ec);
        }
        auto poll_reverted = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll_reverted.has_value() && !*poll_reverted);
        STRATUM_EXPECT_EQ(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_TRUE(app.sync().last_error().empty());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Ready"));

        // Re-introducing identical broken B1 MUST diagnose failure again (NOT silently suppressed!)
        write_text(scene_path, broken_b1);
        {
            std::error_code ec;
            fs::last_write_time(scene_path, fs::file_time_type::clock::now() + std::chrono::seconds(3), ec);
        }
        auto poll_rebroken = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(poll_rebroken.has_value());
        STRATUM_EXPECT_NE(app.sync().last_failed_hash(), 0ULL);
        STRATUM_EXPECT_TRUE(app.status_message().starts_with("Reload failed:"));
        STRATUM_EXPECT_EQ(app.selected_entity(), anchor_h);

        app.shutdown();
    }

    // 2. Standalone LiveSceneSync::poll_disk_changes(doc, world, assets, emap, base_dir) revert clearing
    {
        write_text(scene_path, valid_v1);
        auto doc_res = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        scene::SceneDocument doc = *doc_res;
        ecs::World world;
        assets::AssetRegistry assets;
        auto emap_res = scene::instantiate_scene(doc, world, assets, tmp.path);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        scene::EntityMap emap = std::move(*emap_res);

        LiveSceneSync sync;
        STRATUM_EXPECT_TRUE(sync.bind_file(scene_path).has_value());

        write_text(scene_path, broken_b1);
        STRATUM_EXPECT_FALSE(sync.poll_disk_changes(doc, world, assets, emap, tmp.path).has_value());
        STRATUM_EXPECT_NE(sync.last_failed_hash(), 0ULL);

        // Revert to valid V1 clears failed hash & error
        write_text(scene_path, valid_v1);
        auto rev = sync.poll_disk_changes(doc, world, assets, emap, tmp.path);
        STRATUM_EXPECT_TRUE(rev.has_value() && !*rev);
        STRATUM_EXPECT_EQ(sync.last_failed_hash(), 0ULL);
        STRATUM_EXPECT_TRUE(sync.last_error().empty());

        // Re-introducing broken B1 fails again cleanly
        write_text(scene_path, broken_b1);
        STRATUM_EXPECT_FALSE(sync.poll_disk_changes(doc, world, assets, emap, tmp.path).has_value());
        STRATUM_EXPECT_NE(sync.last_failed_hash(), 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_editor_asset_browser_filter_assign_reimport_and_evict) {
    TempDirGuard tmp("editor_rank3_ab");
    const fs::path scene_path = tmp.path / "browser.stscene";
    const fs::path ppm_out = tmp.path / "editor_ab.ppm";

    auto write_bin = [](const fs::path& p, const std::vector<uint8_t>& b) {
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    };
    auto make_ppm = [](uint8_t r, uint8_t g, uint8_t b) {
        const std::string h = "P6\n16 16\n255\n";
        std::vector<uint8_t> out(h.begin(), h.end());
        for (int i = 0; i < 256; ++i) { out.push_back(r); out.push_back(g); out.push_back(b); }
        return out;
    };

    fs::create_directories(tmp.path / "assets");
    write_text(tmp.path / "assets" / "custom_tri.obj",
               "v -0.5 0 0\nv 0.5 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0.5 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\n");
    write_bin(tmp.path / "assets" / "brick_albedo.ppm", make_ppm(220, 90, 60));
    write_bin(tmp.path / "assets" / "unused_extra.ppm", make_ppm(40, 120, 230));
    write_text(tmp.path / "assets" / "ai.stscript", "on_update { add_pos(0.0, 0.0, 0.0) }\n");
    write_text(tmp.path / "assets" / "broken.stscript", "on_update { syntax_error_here((( }\n");
    write_text(scene_path, R"stscene(
scene "AssetBrowserScene" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 3, 9], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "ShowcaseCube" {
    pos: [0, 0.5, 0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.9, 0.9], roughness: 0.4, metallic: 0.1 }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        cfg.nextgen_rendering = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        // Verify Asset Browser bottom dock layout & populated AssetDatabase
        const UiRect ab_rect = app.asset_browser_rect();
        STRATUM_EXPECT_NEAR(ab_rect.h, EditorApp::kAssetBrowserHeight, 1e-4f);
        STRATUM_EXPECT_TRUE(app.asset_database().asset_count() >= 5u);

        // Filter by Texture & search substring
        app.set_asset_filter(assets::AssetType::Texture);
        STRATUM_EXPECT_EQ(app.filtered_assets().size(), 2u);
        app.set_asset_search("brick");
        const auto matched = app.filtered_assets();
        STRATUM_EXPECT_EQ(matched.size(), 1u);
        const assets::AssetUuid brick_uuid = matched[0]->uuid;

        // Assign brick_albedo.ppm to ShowcaseCube via Asset Browser action
        app.select_entity("ShowcaseCube");
        app.select_asset(brick_uuid);
        STRATUM_EXPECT_TRUE(app.assign_selected_asset_to_entity().has_value());
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const ecs::Entity cube_ent = app.selected_entity();
        STRATUM_EXPECT_NE(app.world().get<ecs::MaterialComponent>(cube_ent)->albedo_tex_id, 0ULL);
        STRATUM_EXPECT_EQ(app.renderer().uploaded_texture_count(), 1u);

        // Regression #1: Failed assign_selected_asset_to_entity() must NOT poison runtime_.scene_doc()!
        const auto* broken_rec = app.asset_database().find_by_path("assets/broken.stscript");
        STRATUM_EXPECT_TRUE(broken_rec != nullptr);
        if (broken_rec) {
            app.select_asset(broken_rec->uuid);
            STRATUM_EXPECT_FALSE(app.assign_selected_asset_to_entity().has_value());
            STRATUM_EXPECT_TRUE(app.status_message().starts_with("Assign failed:"));
            STRATUM_EXPECT_FALSE(app.scene_doc().entities[0].script.has_value());
            // Subsequent inspector mutation and save_scene MUST still succeed cleanly
            STRATUM_EXPECT_TRUE(app.commit_inspector_mutation().has_value());
            STRATUM_EXPECT_TRUE(app.save_scene().has_value());
            // Re-select brick texture for reimport test below
            app.select_asset(brick_uuid);
        }

        // Reimport selected texture with BC3 compression & verify .stmeta updated + GPU texture re-uploaded as BC3!
        STRATUM_EXPECT_TRUE(app.reimport_selected_asset(assets::TextureCompression::BC3, true).has_value());
        const auto* brick_rec = app.asset_database().find_by_uuid(brick_uuid);
        STRATUM_EXPECT_TRUE(brick_rec != nullptr);
        STRATUM_EXPECT_EQ(brick_rec->meta.texture.compression, assets::TextureCompression::BC3);
        STRATUM_EXPECT_EQ(app.renderer().uploaded_texture_count(), 0u); // invalidated prior to next frame
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const uint64_t reloaded_albedo = app.world().get<ecs::MaterialComponent>(cube_ent)->albedo_tex_id;
        STRATUM_EXPECT_NE(reloaded_albedo, 0ULL);
        STRATUM_EXPECT_EQ(app.renderer().uploaded_texture_count(), 1u);
        if (app.renderer().context().has_texture_compression_bc()) {
            STRATUM_EXPECT_EQ(app.renderer().texture_gpu_format(reloaded_albedo), VK_FORMAT_BC3_SRGB_BLOCK);
        }

        // Load an unused texture into AssetRegistry + upload to GPU -> Evict Unused reclaims it
        auto unused_id = app.assets().load_texture("assets/unused_extra.ppm", tmp.path, true);
        STRATUM_EXPECT_TRUE(unused_id.has_value());
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.renderer().uploaded_texture_count() >= 1u);

        uint32_t gpu_evicted = 0;
        const assets::EvictionReport ev = app.evict_unused_assets(&gpu_evicted);
        STRATUM_EXPECT_TRUE(ev.evicted_textures >= 1u);
        STRATUM_EXPECT_TRUE(gpu_evicted >= 1u);
        STRATUM_EXPECT_EQ(app.assets().get_texture(*unused_id), nullptr);

        // Reset filter & render final headless PPM with Asset Browser visible
        app.set_asset_filter(std::nullopt);
        app.set_asset_search("");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_out).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(ppm_out) && fs::file_size(ppm_out) > 1000u);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_play_pause_step_stop_isolation_and_midplay_shutdown) {
    TempDirGuard tmp("editor_rank5_play");
    const fs::path scene_path = tmp.path / "play_iso.stscene";
    const fs::path script_path = tmp.path / "mover.stscript";

    auto read_all_bytes = [](const fs::path& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };

    write_text(script_path, "var count = 0.0\non_update {\n  count = count + 1.0\n  add_pos(2.0 * dt, 0.0, 0.0)\n}\n");
    write_text(scene_path, R"stscene(
scene "PlayIsolation" {
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "FallingBox" {
    pos: [-2, 6, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5], linear_damping: 0.0 }
  }
  entity "ScriptedOrb" {
    pos: [2, 1, 0]
    mesh: "proc://sphere"
    script: { uri: "mover.stscript", kind: "vm", enabled: true }
    audio: { uri: "audio://sine/440", volume: 0.4, looping: true, spatial: false, playing: true }
  }
}
)stscene");

    const std::string orig_disk = read_all_bytes(scene_path);

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = true;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.select_entity("FallingBox");
        app.viewport().yaw = 0.72f;
        app.viewport().pitch = 0.28f;
        app.viewport().distance = 11.5f;
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // In Edit mode: audio voices remain silent (paused) & authoring doc matches initial state
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.play_state()), static_cast<uint8_t>(EditorPlayState::Edit));
        STRATUM_EXPECT_FALSE(app.is_in_play_mode());
        if (app.runtime().audio()) {
            STRATUM_EXPECT_EQ(app.runtime().audio()->stats().active_voices, 0u);
        }
        const scene::SceneDocument pre_play_doc = app.scene_doc();

        // Enter Play mode: mutations, undo/redo, and saving MUST be blocked
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.play_state()), static_cast<uint8_t>(EditorPlayState::Playing));
        STRATUM_EXPECT_TRUE(app.is_in_play_mode());
        STRATUM_EXPECT_TRUE(app.undo_stack().is_locked());

        scene::SceneEntity blocked{};
        blocked.name = "ShouldNotExist";
        blocked.mesh = "proc://cube";
        STRATUM_EXPECT_FALSE(app.add_entity(blocked).has_value());
        STRATUM_EXPECT_FALSE(app.save_scene().has_value());
        STRATUM_EXPECT_FALSE(app.undo().has_value());
        STRATUM_EXPECT_FALSE(app.reparent_entity("ScriptedOrb", "FallingBox").has_value());

        // Run 20 fixed-step frames during Play; mutate camera & selection mid-Play
        app.select_entity("ScriptedOrb");
        app.viewport().yaw = 1.95f;
        for (int i = 0; i < 20; ++i) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }

        const ecs::Entity box_play = app.entity_map().entities.at("FallingBox");
        const ecs::Entity orb_play = app.entity_map().entities.at("ScriptedOrb");
        const float box_y_after_20 = app.world().get<ecs::TransformComponent>(box_play)->position.y;
        const float orb_x_after_20 = app.world().get<ecs::TransformComponent>(orb_play)->position.x;
        STRATUM_EXPECT_TRUE(box_y_after_20 < 5.7f);
        STRATUM_EXPECT_TRUE(orb_x_after_20 > 2.5f);
        STRATUM_EXPECT_TRUE(app.runtime().audio() != nullptr);
        if (app.runtime().audio()) {
            STRATUM_EXPECT_TRUE(app.runtime().audio()->stats().active_voices >= 1u);
        }
        // Strict isolation: authoring SceneDocument and disk file MUST be 100% untouched!
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

        // Pause freezes simulation across frames
        app.pause_play_mode();
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.play_state()), static_cast<uint8_t>(EditorPlayState::Paused));
        for (int i = 0; i < 5; ++i) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(box_play)->position.y, box_y_after_20, 1e-6f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(orb_play)->position.x, orb_x_after_20, 1e-6f);

        // Step advances exactly 1 fixed tick, then remains paused
        STRATUM_EXPECT_TRUE(app.step_play_tick().has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        const float orb_x_after_step = app.world().get<ecs::TransformComponent>(orb_play)->position.x;
        STRATUM_EXPECT_NEAR(orb_x_after_step - orb_x_after_20, 2.0f / 60.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(orb_play)->position.x, orb_x_after_step, 1e-6f);

        // Stop destroys transient state and restores exact pre-Play authoring world, selection, camera & audio
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(app.play_state()), static_cast<uint8_t>(EditorPlayState::Edit));
        STRATUM_EXPECT_FALSE(app.undo_stack().is_locked());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("FallingBox"));
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 0.72f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.viewport().pitch, 0.28f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.viewport().distance, 11.5f, 1e-5f);

        const ecs::Entity box_restored = app.entity_map().entities.at("FallingBox");
        const ecs::Entity orb_restored = app.entity_map().entities.at("ScriptedOrb");
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(box_restored)->position.y, 6.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(orb_restored)->position.x, 2.0f, 1e-5f);
        const auto* rb_restored = app.world().get<ecs::RigidBodyDescComponent>(box_restored);
        STRATUM_EXPECT_TRUE(rb_restored != nullptr);
        if (rb_restored) {
            STRATUM_EXPECT_NEAR(app.physics().body_linear_velocity(rb_restored->body_handle).y, 0.0f, 1e-5f);
        }
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        if (app.runtime().audio()) {
            STRATUM_EXPECT_EQ(app.runtime().audio()->stats().active_voices, 0u);
        }

        // Second Play run starts from identical initial state and matches first 20-frame outcome!
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        for (int i = 0; i < 20; ++i) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::TransformComponent>(app.entity_map().entities.at("FallingBox"))->position.y,
            box_y_after_20, 1e-5f);
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::TransformComponent>(app.entity_map().entities.at("ScriptedOrb"))->position.x,
            orb_x_after_20, 1e-5f);

        // Mid-Play shutdown MUST leak zero bytes!
        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_multi_select_marquee_gizmo_shortcuts_components_reparent) {
    TempDirGuard tmp("editor_rank5_ergo");
    const fs::path scene_path = tmp.path / "ergo.stscene";
    fs::create_directories(tmp.path / "assets");
    write_text(tmp.path / "assets" / "idle.stscript", "on_update { add_pos(0.0, 0.0, 0.0) }\n");

    write_text(scene_path, R"stscene(
scene "Rank5Ergonomics" {
  settings { gravity: [0, 0, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 1, 10], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "CrateA" {
    pos: [-1.5, 1.0, 0.0]
    mesh: "proc://cube"
    material: { albedo: [0.9, 0.3, 0.2], roughness: 0.4, metallic: 0.1 }
  }
  entity "CrateB" {
    pos: [1.5, 1.0, 0.0]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.7, 0.9], roughness: 0.4, metallic: 0.1 }
  }
  entity "FarOrb" {
    pos: [24.0, 1.0, 0.0]
    mesh: "proc://sphere"
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.0f;
        app.viewport().distance = 10.0f;
        app.viewport().target = Vec3(0.0f, 1.0f, 0.0f);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        const scene::SceneDocument initial_doc = app.scene_doc();

        // 1. Viewport Ctrl-click multi-selection toggle
        const Float2 px_a = project_world_to_screen(app.viewport(), Vec3(-1.5f, 1.0f, 0.0f), 1280u, 720u);
        const Float2 px_b = project_world_to_screen(app.viewport(), Vec3(1.5f, 1.0f, 0.0f), 1280u, 720u);

        app.input().inject_key_mods(platform::KeyMod_None);
        app.input().inject_mouse_position(px_a.x, px_a.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.selected_count(), 1u);
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateA"));

        app.input().inject_key_mods(platform::KeyMod_Ctrl);
        app.input().inject_mouse_position(px_b.x, px_b.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.selected_count(), 2u);
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateA"));
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateB"));

        // Ctrl-click CrateA again -> toggles CrateA off
        app.input().inject_mouse_position(px_a.x, px_a.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_key_mods(platform::KeyMod_None);
        STRATUM_EXPECT_EQ(app.selected_count(), 1u);
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateB"));

        // 2. Viewport Marquee box selection (drag over CrateA + CrateB, excluding FarOrb)
        app.clear_selection();
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const float box_x0 = std::min(px_a.x, px_b.x) - 100.0f;
        const float box_y0 = std::min(px_a.y, px_b.y) - 100.0f;
        const float box_x1 = std::max(px_a.x, px_b.x) + 100.0f;
        const float box_y1 = std::max(px_a.y, px_b.y) + 100.0f;
        app.input().inject_mouse_position(box_x0, box_y0);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_position(box_x1, box_y1);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.selected_count(), 2u);
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateA"));
        STRATUM_EXPECT_TRUE(app.is_entity_selected("CrateB"));
        STRATUM_EXPECT_FALSE(app.is_entity_selected("FarOrb"));

        // 3. Multi-entity gizmo Translate X drag across 3 frames -> coalesced into 1 Undo step!
        const Vec3 centroid(0.0f, 1.0f, 0.0f);
        const float gscale = app.gizmo().compute_scale(centroid, app.viewport().camera_position());
        const Float2 gx0 = project_world_to_screen(app.viewport(), centroid + Vec3(0.55f * gscale, 0.0f, 0.0f), 1280u, 720u);
        const Float2 gx1 = project_world_to_screen(app.viewport(), centroid + Vec3(0.55f * gscale + 0.8f, 0.0f, 0.0f), 1280u, 720u);
        const Float2 gx2 = project_world_to_screen(app.viewport(), centroid + Vec3(0.55f * gscale + 1.6f, 0.0f, 0.0f), 1280u, 720u);

        const size_t undo_before_drag = app.undo_stack().undo_count();
        app.input().inject_mouse_position(gx0.x, gx0.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.gizmo().dragging);

        app.input().inject_mouse_position(gx1.x, gx1.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_position(gx2.x, gx2.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.gizmo().dragging);

        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), undo_before_drag + 1u);
        const float ax_after = app.scene_doc().entities[0].pos.x;
        const float bx_after = app.scene_doc().entities[1].pos.x;
        STRATUM_EXPECT_TRUE(ax_after > -1.5f + 1.0f);
        STRATUM_EXPECT_NEAR((bx_after - 1.5f), (ax_after - (-1.5f)), 1e-3f);

        // Helper for synthetic keyboard shortcut press+release
        auto press_shortcut = [&](uint8_t mods, uint16_t sc) {
            app.input().inject_key_mods(mods);
            app.input().inject_key(sc, true);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
            app.input().inject_key(sc, false);
            app.input().inject_key_mods(platform::KeyMod_None);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        };

        // 4. Ctrl+Z reverts BOTH entities in 1 undo step; Ctrl+Shift+Z redoes BOTH!
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kZ);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, -1.5f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[1].pos.x, 1.5f, 1e-4f);

        press_shortcut(static_cast<uint8_t>(platform::KeyMod_Ctrl | platform::KeyMod_Shift),
                       platform::scancode::kZ);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, ax_after, 1e-4f);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[1].pos.x, bx_after, 1e-4f);

        // 5. Ctrl+D duplicates selection; Ctrl+Z undoes; Ctrl+Y redoes; Delete removes; Ctrl+Z restores
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kD);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 5u);
        STRATUM_EXPECT_EQ(app.selected_count(), 2u);

        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kZ);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 3u);

        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kY);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 5u);

        // Ctrl+C / Ctrl+V clipboard copy/paste + Delete
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kC);
        STRATUM_EXPECT_EQ(app.clipboard().size(), 2u);
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kV);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 7u);

        press_shortcut(platform::KeyMod_None, platform::scancode::kDelete);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 5u);

        // 6. Keyboard shortcut gating when text_input has focus (`ui_.wants_keyboard() == true`)
        app.input().inject_mouse_position(70.0f, 73.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.ui().wants_keyboard());

        const size_t count_before_gated = app.scene_doc().entities.size();
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kZ);
        press_shortcut(platform::KeyMod_None, platform::scancode::kDelete);
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), count_before_gated);

        // Click empty viewport area to blur text input
        app.input().inject_mouse_position(900.0f, 100.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.ui().wants_keyboard());

        // 7. Inspector component +Add / Reset / Remove + Camera/Light + Hierarchy reparent & cycle reject
        app.select_entity("CrateA");
        STRATUM_EXPECT_TRUE(app.add_component_to_selected(ComponentKind::Physics).has_value());
        STRATUM_EXPECT_TRUE(app.add_component_to_selected(ComponentKind::Audio).has_value());
        STRATUM_EXPECT_TRUE(app.add_component_to_selected(ComponentKind::Script, "assets/idle.stscript").has_value());
        STRATUM_EXPECT_TRUE(app.add_component_to_selected(ComponentKind::Network).has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].physics.has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].audio.has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].script.has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].network.has_value());

        STRATUM_EXPECT_TRUE(app.reset_selected_transform().has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, 0.0f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.reset_selected_component(ComponentKind::Material).has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->albedo.x, 1.0f, 1e-5f);

        STRATUM_EXPECT_TRUE(app.remove_component_from_selected(ComponentKind::Network).has_value());
        STRATUM_EXPECT_FALSE(app.scene_doc().entities[0].network.has_value());

        scene::SceneCamera cam2{};
        cam2.name = "SideCam";
        cam2.primary = false;
        STRATUM_EXPECT_TRUE(app.add_scene_camera(cam2).has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 2u);
        STRATUM_EXPECT_TRUE(app.remove_scene_camera("SideCam").has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 1u);

        scene::SceneLight fill{};
        fill.name = "FillLight";
        STRATUM_EXPECT_TRUE(app.add_scene_light(fill).has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 2u);
        STRATUM_EXPECT_TRUE(app.remove_scene_light("FillLight").has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 1u);

        // Reparent CrateB under CrateA + reject cyclic reparent CrateA under CrateB
        STRATUM_EXPECT_TRUE(app.reparent_entity("CrateB", "CrateA").has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities[1].parent, std::string("CrateA"));
        STRATUM_EXPECT_FALSE(app.reparent_entity("CrateA", "CrateB").has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities[0].parent, std::string(""));
        STRATUM_EXPECT_TRUE(app.reparent_entity("CrateB", "").has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities[1].parent, std::string(""));

        // Undo ALL edits back to exact initial SceneDocument!
        uint32_t undo_iters = 0u;
        while (app.can_undo() && undo_iters < 256u) {
            auto ures = app.undo();
            STRATUM_EXPECT_TRUE(ures.has_value());
            if (!ures) {
                break;
            }
            ++undo_iters;
        }
        STRATUM_EXPECT_FALSE(app.can_undo());
        STRATUM_EXPECT_TRUE(app.scene_doc() == initial_doc);

        // Ctrl+S saves cleanly to disk
        press_shortcut(platform::KeyMod_Ctrl, platform::scancode::kS);
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Saved scene"));
        STRATUM_EXPECT_FALSE(app.sync().is_dirty());

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_crash_safe_autosave_recovery_and_discard) {
    TempDirGuard tmp("editor_rank5_autosave");
    const fs::path scene_path = tmp.path / "recoverable.stscene";
    const fs::path autosave_path = LiveSceneSync::autosave_path_for(scene_path);

    auto read_all_bytes = [](const fs::path& p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    };

    write_text(scene_path, R"stscene(
scene "AutosaveDemo" {
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.14] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "OriginalCube" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
  }
}
)stscene");
    const std::string orig_disk = read_all_bytes(scene_path);

    // Session 1: make unsaved edits with auto_save=false, then shut down dirty (simulates crash)
    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_FALSE(app.has_pending_recovery());

        scene::SceneEntity added{};
        added.name = "RecoveredBox";
        added.pos = {3.5f, 2.0f, -1.0f};
        added.mesh = "proc://sphere";
        STRATUM_EXPECT_TRUE(app.add_entity(added).has_value());
        STRATUM_EXPECT_TRUE(app.sync().is_dirty());
        STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);
        STRATUM_EXPECT_TRUE(fs::exists(autosave_path));

        // Dirty shutdown preserves .autosave sidecar for crash recovery
        app.shutdown();
    }
    STRATUM_EXPECT_TRUE(fs::exists(autosave_path));
    STRATUM_EXPECT_EQ(read_all_bytes(scene_path), orig_disk);

    // Session 2: reopen -> detect pending recovery -> recover -> save removes .autosave
    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.has_pending_recovery());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 1u);

        STRATUM_EXPECT_TRUE(app.recover_autosave().has_value());
        STRATUM_EXPECT_FALSE(app.has_pending_recovery());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredBox"));
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[1].pos.x, 3.5f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.sync().is_dirty());

        // Saving commits recovered scene to disk and deletes .autosave
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());
        STRATUM_EXPECT_FALSE(fs::exists(autosave_path));
        STRATUM_EXPECT_FALSE(app.sync().is_dirty());

        // Make another unsaved edit and leave dirty on shutdown to test Discard in Session 3
        scene::SceneEntity temp{};
        temp.name = "DiscardMe";
        temp.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app.add_entity(temp).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(autosave_path));
        app.shutdown();
    }
    STRATUM_EXPECT_TRUE(fs::exists(autosave_path));

    // Session 3: reopen -> discard pending autosave -> clean shutdown leaves zero sidecar
    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.has_pending_recovery());

        app.discard_autosave();
        STRATUM_EXPECT_FALSE(app.has_pending_recovery());
        STRATUM_EXPECT_FALSE(fs::exists(autosave_path));
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_FALSE(app.entity_map().entities.contains("DiscardMe"));

        app.shutdown();
    }
    STRATUM_EXPECT_FALSE(fs::exists(autosave_path));

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank5_verifier_regressions_drag_coalescing_dnd_material_reimport) {
    TempDirGuard tmp("editor_rank5_reg");
    const fs::path scene_path = tmp.path / "reg.stscene";
    fs::create_directories(tmp.path / "assets");

    {
        const std::string hdr = "P6\n16 16\n255\n";
        std::vector<uint8_t> tex(hdr.begin(), hdr.end());
        for (int i = 0; i < 256; ++i) {
            tex.push_back(220u);
            tex.push_back(80u);
            tex.push_back(40u);
        }
        std::ofstream ofs(tmp.path / "assets" / "brick.ppm", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(tex.data()), static_cast<std::streamsize>(tex.size()));
    }

    write_text(scene_path, R"stscene(
scene "Rank5Regressions" {
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 1, 8], look_at: [0, 1, 0] }
  camera "ExtraCam" { pos: [3, 4, 9], look_at: [0, 1, 0], primary: false }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  light "Fill" { type: directional, dir: [0.5, -0.5, 0.2], intensity: 1.0 }
  entity "RowA" {
    pos: [0.0, 1.0, 0.0]
    mesh: "proc://cube"
    material: { albedo: [0.2, 0.85, 0.3], roughness: 0.25, metallic: 0.9, emissive: 2.5, albedo_tex: "assets/brick.ppm" }
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5], linear_damping: 0.0 }
  }
  entity "RowB" {
    pos: [4.0, 1.0, 0.0]
    mesh: "proc://sphere"
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.0f;
        app.viewport().distance = 8.0f;
        app.viewport().target = Vec3(0.0f, 1.0f, 0.0f);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // Regression #1: Gizmo drag away to +2 then back to origin before release MUST sync doc+world & leave no stale undo entry
        app.select_entity("RowA");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const Vec3 origin_pos(0.0f, 1.0f, 0.0f);
        const float gscale = app.gizmo().compute_scale(origin_pos, app.viewport().camera_position());
        const Float2 px0 = project_world_to_screen(app.viewport(), origin_pos + Vec3(0.55f * gscale, 0.0f, 0.0f), 1280u, 720u);
        const Float2 px2 = project_world_to_screen(app.viewport(), origin_pos + Vec3(0.55f * gscale + 2.0f, 0.0f, 0.0f), 1280u, 720u);

        const size_t undo_before_roundtrip = app.undo_stack().undo_count();
        app.input().inject_mouse_position(px0.x, px0.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.gizmo().dragging);

        app.input().inject_mouse_position(px2.x, px2.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].pos.x > 1.5f);

        // Drag back to exact start point and release
        app.input().inject_mouse_position(px0.x, px0.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.gizmo().dragging);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(app.selected_entity())->position.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), undo_before_roundtrip);

        // Regression #6: Pressing Ctrl+Z mid-gizmo-drag while holding LMB cancels drag & stays reverted
        app.input().inject_mouse_position(px0.x, px0.y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.gizmo().dragging);
        app.input().inject_mouse_position(px2.x, px2.y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].pos.x > 1.5f);

        // While LMB is STILL held at px2, press Ctrl+Z
        app.input().inject_key_mods(platform::KeyMod_Ctrl);
        app.input().inject_key(platform::scancode::kZ, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_key(platform::scancode::kZ, false);
        app.input().inject_key_mods(platform::KeyMod_None);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.gizmo().dragging);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].pos.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(app.selected_entity())->position.x, 0.0f, 1e-4f);

        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // Regression #2: Back-to-back checkbox clicks NEVER coalesce; back-to-back slider drags without idle frame produce 2 undo steps
        // Inspector panel: px = 1280 - 280 = 1000, x = 1010, full_w = 256.
        // view_y = 60, y starts at 64: header(+18=82), Transform(+22=104), pos(+26=130), rot(+26=156), scl(+28=184) -> insp_vis is y=184..206!
        const float vis_x = 1040.0f;
        const float vis_y = 195.0f;
        const size_t undo_before_vis = app.undo_stack().undo_count();
        // Click 1: true -> false
        app.input().inject_mouse_position(vis_x, vis_y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_FALSE(app.scene_doc().entities[0].visible);
        // Click 2 immediately on next frame (no idle frame): false -> true
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].visible);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), undo_before_vis + 2u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_FALSE(app.scene_doc().entities[0].visible);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc().entities[0].visible);

        // mat_r slider: vis(+28=212), Mesh(+22=234), Material(+22=256) -> mat_r is y=256..276, x=1010..1266
        const float sl_y = 266.0f;
        const size_t undo_before_sl = app.undo_stack().undo_count();
        // Drag 1 (2 frames -> 1 coalesced step)
        app.input().inject_mouse_position(1060.0f, sl_y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_position(1120.0f, sl_y);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        const float r_after_drag1 = app.scene_doc().entities[0].material->albedo.x;
        // Drag 2 immediately (no idle frame between!) -> MUST push a separate 2nd undo step!
        app.input().inject_mouse_position(1230.0f, sl_y);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), undo_before_sl + 2u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->albedo.x, r_after_drag1, 1e-4f);

        // Regression #3: Hierarchy 2-frame drag-and-drop reparent (RowB -> RowA, then RowB -> root header)
        // Hierarchy rows: y = 32 + 30 + 28 = 90; RowA is y=90..112, RowB is y=112..134; root header is y=32..58.
        app.input().inject_mouse_position(80.0f, 122.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_position(80.0f, 100.0f);
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities[1].parent, std::string("RowA"));

        // 2-frame drag back to root header unparents RowB cleanly
        app.input().inject_mouse_position(80.0f, 122.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_position(80.0f, 44.0f);
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities[1].parent, std::string(""));

        // Regression #5: reimport_selected_asset() MUST be blocked during Play mode and NOT snap falling bodies
        const auto* brick_rec = app.asset_database().find_by_path("assets/brick.ppm");
        STRATUM_EXPECT_TRUE(brick_rec != nullptr);
        if (brick_rec) {
            app.select_asset(brick_rec->uuid);
            STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
            for (int i = 0; i < 15; ++i) {
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            }
            const ecs::Entity rowa_play = app.entity_map().entities.at("RowA");
            const float y_falling = app.world().get<ecs::TransformComponent>(rowa_play)->position.y;
            STRATUM_EXPECT_TRUE(y_falling < 0.8f);
            STRATUM_EXPECT_FALSE(app.reimport_selected_asset(assets::TextureCompression::BC3, true).has_value());
            STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(rowa_play)->position.y, y_falling, 1e-5f);
            STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        }

        // Regression #4: Removing Material component on a mesh entity MUST reset ECS MaterialComponent to defaults
        app.select_entity("RowA");
        const ecs::Entity rowa_ent = app.selected_entity();
        STRATUM_EXPECT_TRUE(app.world().get<ecs::MaterialComponent>(rowa_ent)->metallic > 0.5f);
        STRATUM_EXPECT_TRUE(app.remove_component_from_selected(ComponentKind::Material).has_value());
        STRATUM_EXPECT_FALSE(app.scene_doc().entities[0].material.has_value());
        const auto* mc_after = app.world().get<ecs::MaterialComponent>(rowa_ent);
        STRATUM_EXPECT_TRUE(mc_after != nullptr);
        if (mc_after) {
            STRATUM_EXPECT_NEAR(mc_after->base_color.x, 1.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(mc_after->base_color.y, 1.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(mc_after->base_color.z, 1.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(mc_after->metallic, 0.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(mc_after->emissive, 0.0f, 1e-5f);
            STRATUM_EXPECT_EQ(mc_after->albedo_tex_id, 0ULL);
        }

        // Regression #7: Inspector no-selection UI per-camera / per-light Remove buttons work & are undoable
        app.clear_selection();
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        // No-selection layout: view_y=60, y=64; title(+18=82), +Add buttons(+28=110), "Cameras (2)"(+18=128),
        // cam 0 ("MainCam") y=128..146, cam 1 ("ExtraCam") y=150..168, Remove button x = 1010 + 256 - 56 = 1210..1266.
        app.input().inject_mouse_position(1235.0f, 159.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 1u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 2u);

        // Lights section: after 2 cams (128+44=172), +6=178 ("Lights (2)"), +18=196:
        // lgt 0 ("Sun") y=196..214, lgt 1 ("Fill") y=218..236.
        app.input().inject_mouse_position(1235.0f, 227.0f);
        app.input().inject_mouse_button(1, true);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        app.input().inject_mouse_button(1, false);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 1u);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 2u);

        // Regression #7b: Clicking +Add Camera / +Add Light repeatedly (and add-delete-add) generates unique names
        // +Add Camera button: x=1010..1132.88, y=82..104; +Add Light button: x=1143.12..1266, y=82..104.
        auto click_btn = [&](float bx, float by) {
            app.input().inject_mouse_position(bx, by);
            app.input().inject_mouse_button(1, true);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
            app.input().inject_mouse_button(1, false);
            STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        };
        click_btn(1070.0f, 93.0f); // +Add Camera -> Camera_1
        click_btn(1070.0f, 93.0f); // +Add Camera -> Camera_2
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 4u);
        STRATUM_EXPECT_TRUE(app.remove_scene_camera("Camera_1").has_value());
        click_btn(1070.0f, 93.0f); // add-delete-add skips Camera_2 and picks free name without collision!
        STRATUM_EXPECT_EQ(app.scene_doc().cameras.size(), 4u);

        click_btn(1200.0f, 93.0f); // +Add Light in scene with existing "Sun" -> Light_1
        click_btn(1200.0f, 93.0f); // +Add Light -> Light_2
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 4u);
        STRATUM_EXPECT_TRUE(app.remove_scene_light("Light_1").has_value());
        click_btn(1200.0f, 93.0f); // add-delete-add never collides
        STRATUM_EXPECT_EQ(app.scene_doc().lights.size(), 4u);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_editor_prefab_undo_live_reload_and_play_isolation) {
    TempDirGuard tmp("editor_rank6_prefab");
    const fs::path base_prefab = tmp.path / "prefabs" / "BaseBot.stprefab";
    const fs::path var_prefab = tmp.path / "prefabs" / "HeavyBot.stprefab";
    const fs::path scene_path = tmp.path / "arena.stscene";

    write_text(base_prefab, R"stprefab(
prefab "BaseBot" {
  version: 2
  entity "Chassis" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.8, 0.25, 0.2], roughness: 0.6, metallic: 0.1 }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.5, linear_damping: 0.0 }
  }
  entity "Turret" {
    parent: "Chassis"
    pos: [0, 0.9, 0]
    scale: [0.4, 0.4, 0.4]
    mesh: "proc://cube"
  }
}
)stprefab");

    write_text(var_prefab, R"stprefab(
prefab "HeavyBot" {
  version: 2
  base: "BaseBot.stprefab"
  override { target: "Chassis", field: "material.metallic", value: 0.75 }
}
)stprefab");

    write_text(scene_path, R"stscene(
scene "PrefabArena" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  prefab_instance "BotA" {
    prefab: "prefabs/HeavyBot.stprefab"
    pos: [-2, 4, 0]
    override { target: "Chassis", field: "material.albedo", value: [0.15, 0.85, 0.25, 1] }
  }
  prefab_instance "BotB" {
    prefab: "prefabs/HeavyBot.stprefab"
    pos: [2, 4, 0]
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = true;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        STRATUM_EXPECT_EQ(app.scene_doc().prefab_instances.size(), 2u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 4u);
        STRATUM_EXPECT_EQ(app.entity_map().by_id.size(), 4u);

        const ecs::Entity bota_handle = app.entity_map().entities.at("BotA");
        const ecs::Entity botb_handle = app.entity_map().entities.at("BotB");
        const scene::EntityId bota_id{
            app.world().get<ecs::PersistentIdComponent>(bota_handle)->hi,
            app.world().get<ecs::PersistentIdComponent>(bota_handle)->lo};
        STRATUM_EXPECT_TRUE(bota_id.is_valid());

        // 1. Undoable prefab instance add, override, clear, delete (Rank 5 + Rank 6)
        scene::ScenePrefabInstance botc{};
        botc.name = "BotC";
        botc.prefab_uri = "prefabs/HeavyBot.stprefab";
        botc.pos = {0.0f, 5.0f, 0.0f};
        STRATUM_EXPECT_TRUE(app.add_prefab_instance(botc).has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().prefab_instances.size(), 3u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 6u);

        scene::PrefabOverride ov{};
        ov.target_path = "Chassis";
        ov.field_path = "material.roughness";
        ov.value = scene::JsonValue(0.95);
        STRATUM_EXPECT_TRUE(app.set_prefab_override("BotC", ov).has_value());
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::MaterialComponent>(app.entity_map().entities.at("BotC"))->roughness,
            0.95f, 1e-5f);

        STRATUM_EXPECT_TRUE(app.undo().has_value()); // undo override
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::MaterialComponent>(app.entity_map().entities.at("BotC"))->roughness,
            0.6f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.undo().has_value()); // undo add BotC
        STRATUM_EXPECT_EQ(app.scene_doc().prefab_instances.size(), 2u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 4u);

        // 2. Live .stprefab hot reload (Rank 2 + Rank 6): edit BaseBot.stprefab on disk ->
        //    LiveSceneSync detects prefab change, propagates to BotA + BotB preserving handles & overrides!
        write_text(base_prefab, R"stprefab(
prefab "BaseBot" {
  version: 2
  entity "Chassis" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.8, 0.25, 0.2], roughness: 0.22, metallic: 0.1 }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.5, linear_damping: 0.0 }
  }
  entity "Turret" {
    parent: "Chassis"
    pos: [0, 1.3, 0]
    scale: [0.5, 0.5, 0.5]
    mesh: "proc://cube"
  }
}
)stprefab");

        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Reloaded from disk"));
        // Surviving handles preserved across live .stprefab edit!
        STRATUM_EXPECT_EQ(app.entity_map().entities.at("BotA"), bota_handle);
        STRATUM_EXPECT_EQ(app.entity_map().entities.at("BotB"), botb_handle);
        STRATUM_EXPECT_EQ(app.entity_map().by_id.at(bota_id), bota_handle);
        // Base roughness propagated to both, variant metallic & BotA albedo override preserved!
        STRATUM_EXPECT_NEAR(app.world().get<ecs::MaterialComponent>(bota_handle)->roughness, 0.22f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::MaterialComponent>(botb_handle)->roughness, 0.22f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::MaterialComponent>(bota_handle)->metallic, 0.75f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::MaterialComponent>(bota_handle)->base_color.y, 0.85f, 1e-5f);
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::TransformComponent>(app.entity_map().entities.at("BotA/Turret"))->position.y,
            1.3f, 1e-5f);

        // 3. Broken .stprefab edit fails atomically (anti-thrash) without damaging world or handles!
        write_text(base_prefab, R"stprefab(
prefab "BaseBot" {
  version: 2
  base: "BaseBot.stprefab"
  entity "Chassis" { mesh: "proc://capsule" }
}
)stprefab");
        auto broken_poll = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(broken_poll.has_value());
        STRATUM_EXPECT_EQ(app.entity_map().entities.at("BotA"), bota_handle);
        STRATUM_EXPECT_TRUE(app.world().is_alive(bota_handle));
        // Anti-thrash: second poll does not re-fail
        auto second_poll = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(second_poll.has_value() && !*second_poll);

        // Restore valid BaseBot.stprefab before Play mode
        write_text(base_prefab, R"stprefab(
prefab "BaseBot" {
  version: 2
  entity "Chassis" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    material: { albedo: [0.8, 0.25, 0.2], roughness: 0.22, metallic: 0.1 }
    physics: { body: dynamic, mass: 1.0, shape: capsule, radius: 0.4, half_height: 0.5, linear_damping: 0.0 }
  }
  entity "Turret" {
    parent: "Chassis"
    pos: [0, 1.3, 0]
    scale: [0.5, 0.5, 0.5]
    mesh: "proc://cube"
  }
}
)stprefab");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());

        // 4. Isolated Play / Stop preserves prefab authoring doc & restores pre-Play poses and IDs!
        const scene::SceneDocument pre_play_doc = app.scene_doc();
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        for (int i = 0; i < 20; ++i) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        const ecs::Entity bota_play = app.entity_map().entities.at("BotA");
        STRATUM_EXPECT_TRUE(app.world().get<ecs::TransformComponent>(bota_play)->position.y < 3.6f);
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);

        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.scene_doc() == pre_play_doc);
        const ecs::Entity bota_restored = app.entity_map().entities.at("BotA");
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(bota_restored)->position.y, 4.0f, 1e-5f);
        STRATUM_EXPECT_EQ(app.entity_map().by_id.at(bota_id), bota_restored);

        app.shutdown();
    }

    // Regression #1: asset://<uuid> prefab scene MUST NOT spuriously reload after init() or
    // save_scene(), and MUST preserve UndoStack across save_scene() + step_frame()!
    {
        TempDirGuard uuid_tmp("editor_rank6_uuid_sync");
        const fs::path pf_path = uuid_tmp.path / "prefabs" / "Drone.stprefab";
        const fs::path sc_path = uuid_tmp.path / "scenes" / "uuid_scene.stscene";
        write_text(pf_path, R"stprefab(
prefab "Drone" {
  version: 2
  entity "Hull" {
    mesh: "proc://sphere"
    material: { albedo: [0.3, 0.7, 0.9], roughness: 0.4, metallic: 0.2 }
  }
}
)stprefab");

        // Pre-scan to assign deterministic .stmeta UUID for Drone.stprefab
        assets::AssetDatabase scan_db;
        STRATUM_EXPECT_TRUE(scan_db.scan(uuid_tmp.path, true).has_value());
        const auto* pf_rec = scan_db.find_by_path(pf_path);
        STRATUM_EXPECT_TRUE(pf_rec != nullptr);
        const std::string pf_uri = pf_rec ? pf_rec->uuid.to_uri() : std::string("prefabs/Drone.stprefab");

        write_text(sc_path, std::format(R"stscene(
scene "UuidPrefabScene" {{
  version: 2
  camera "MainCam" {{ pos: [0, 3, 8], look_at: [0, 0, 0] }}
  light "Sun" {{ type: directional, dir: [-0.4, -1.0, -0.3] }}
  prefab_instance "Drone_1" {{
    prefab: "{0}"
    pos: [0, 1, 0]
  }}
}}
)stscene", pf_uri));

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = sc_path;
        cfg.auto_save = false;
        cfg.poll_disk = true;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        // Step right after init(): MUST NOT trigger a spurious disk reload!
        auto poll0 = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll0.has_value() && !*poll0);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_NE(app.status_message(), std::string("Reloaded from disk"));

        // Apply an undoable prefab override, save_scene(), then step_frame() ->
        // MUST NOT spuriously reload and MUST keep UndoStack intact!
        scene::PrefabOverride ov{};
        ov.target_path = "Hull";
        ov.field_path = "material.roughness";
        ov.value = scene::JsonValue(0.88);
        STRATUM_EXPECT_TRUE(app.set_prefab_override("Drone_1", ov).has_value());
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());

        auto poll1 = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll1.has_value() && !*poll1);
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_TRUE(app.can_undo());

        // Editing the asset://<uuid>-referenced .stprefab on disk STILL triggers a real live reload!
        write_text(pf_path, R"stprefab(
prefab "Drone" {
  version: 2
  entity "Hull" {
    mesh: "proc://sphere"
    material: { albedo: [0.3, 0.7, 0.9], roughness: 0.4, metallic: 0.95 }
  }
}
)stprefab");
        STRATUM_EXPECT_TRUE(app.step_frame().has_value());
        STRATUM_EXPECT_EQ(app.status_message(), std::string("Reloaded from disk"));
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::MaterialComponent>(app.entity_map().entities.at("Drone_1"))->metallic,
            0.95f, 1e-5f);
        STRATUM_EXPECT_NEAR(
            app.world().get<ecs::MaterialComponent>(app.entity_map().entities.at("Drone_1"))->roughness,
            0.88f, 1e-5f);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_editor_profiler_overlay_toggle_f3_visual_and_trace_export) {
    TempDirGuard tmp("editor_rank16_prof");
    const fs::path scene_path = tmp.path / "prof_editor.stscene";
    const fs::path ppm_off = tmp.path / "overlay_off.ppm";
    const fs::path ppm_on = tmp.path / "overlay_on.ppm";
    const fs::path trace_path = tmp.path / "editor_trace.json";

    write_text(scene_path, R"stscene(
scene "EditorProfScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.14, 0.16, 0.20] }
  camera "MainCam" { pos: [0, 3.0, 9.0], look_at: [0, 0.5, 0], fov: 55 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Cube" {
    pos: [0, 0.5, 0]
    mesh: "proc://cube"
    material: { albedo: [0.25, 0.72, 0.92], roughness: 0.4, metallic: 0.15 }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 540;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_FALSE(app.is_profiler_overlay_visible());

        // Render baseline without profiler overlay
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_off).has_value());

        // Toggle overlay ON via F3 shortcut (headless input injection!)
        app.input().inject_key(platform::scancode::kF3, true);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.is_profiler_overlay_visible());
        app.input().inject_key(platform::scancode::kF3, false);

        for (int f = 0; f < 6; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_on).has_value());

        // Overlay must visibly alter rendered frame
        auto cmp = stratum::test::compare_ppm(ppm_off, ppm_on);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_TRUE(cmp->dimensions_match);
            STRATUM_EXPECT_TRUE(cmp->ssim < 0.999);
        }

        // FrameStats + PipelineCache telemetry exposed live in Editor runtime
        const auto& efs = app.runtime().last_frame_stats();
        STRATUM_EXPECT_TRUE(efs.pipeline_cache_bytes > 0u ||
                            app.runtime().renderer().pipeline_cache_stats().live_bytes > 0u);

        // Export Chrome Trace JSON directly from EditorApp and validate contents
        STRATUM_EXPECT_TRUE(app.export_profiler_trace(trace_path).has_value());
        STRATUM_EXPECT_EQ(app.last_profiler_trace_path(), trace_path);
        STRATUM_EXPECT_TRUE(fs::exists(trace_path) && fs::file_size(trace_path) > 200u);

        std::ifstream ifs(trace_path, std::ios::binary);
        std::string json_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parsed = scene::parse_json(json_text);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        bool saw_editor_ui = false;
        bool saw_step_frame = false;
        bool saw_gpu_pbr = false;
        if (parsed) {
            const auto* evs = parsed->find("traceEvents");
            STRATUM_EXPECT_TRUE(evs != nullptr && evs->is_array());
            if (evs && evs->is_array()) {
                for (const auto& ev : evs->array_val) {
                    const auto* ph = ev.find("ph");
                    const auto* nm = ev.find("name");
                    if (!ph || !nm || !ph->is_string() || !nm->is_string()) continue;
                    if (ph->string_val == "X") {
                        if (nm->string_val == "EditorApp::build_ui") saw_editor_ui = true;
                        if (nm->string_val == "EngineRuntime::step_frame") saw_step_frame = true;
                        if (nm->string_val == "PBR") saw_gpu_pbr = true;
                    }
                }
            }
        }
        STRATUM_EXPECT_TRUE(saw_editor_ui);
        STRATUM_EXPECT_TRUE(saw_step_frame);
        STRATUM_EXPECT_TRUE(saw_gpu_pbr);

        // Programmatic hide
        app.set_profiler_overlay_visible(false);
        STRATUM_EXPECT_FALSE(app.is_profiler_overlay_visible());

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank17_editor_terrain_sculpt_paint_undo_redo_and_play_stop_isolation) {
    TempDirGuard tmp("editor_rank17_terrain");
    const fs::path scene_path = tmp.path / "terrain_edit.stscene";
    const fs::path ppm_before = tmp.path / "terrain_before.ppm";
    const fs::path ppm_after = tmp.path / "terrain_after.ppm";

    write_text(scene_path, R"stscene(
scene "EditorTerrainScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.16, 0.18, 0.22] }
  camera "MainCam" { pos: [0, 8, 16], look_at: [0, 1, 0], fov: 58, near: 0.1, far: 250, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 0.96, 0.9], intensity: 3.0 }
  entity "EditLandscape" {
    pos: [0, 0, 0]
    terrain: {
      width: 33, depth: 33, world_size_x: 32.0, world_size_z: 32.0, height_scale: 8.0,
      procedural_seed: 17, procedural_octaves: 3, procedural_frequency: 0.04,
      flat_center_radius: 12.0, flat_center_blend: 3.0, flat_center_height: 0.0, flat_center_xz: [0, 0],
      lod_max_depth: 3, leaf_grid_cells: 8, lod_distance_scale: 1.5, skirt_depth: 0.5,
      visible: true, cast_shadows: true, enable_collider: true
    }
  }
  entity "TestBall" {
    pos: [0, 7.0, 0], scale: [0.8, 0.8, 0.8]
    mesh: "proc://sphere"
    material: { albedo: [0.95, 0.35, 0.2, 1.0], roughness: 0.3, metallic: 0.2 }
    physics: { body: dynamic, mass: 1.0, shape: sphere, radius: 0.4, restitution: 0.1, friction: 0.6 }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 540;
        cfg.scene_path = scene_path;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_before).has_value());

        auto get_terrain_data = [&]() -> std::shared_ptr<terrain::TerrainData> {
            auto it = app.entity_map().entities.find("EditLandscape");
            if (it == app.entity_map().entities.end()) return nullptr;
            const auto* tc = app.world().get<ecs::TerrainComponent>(it->second);
            return tc ? terrain::terrain_data_from_component(*tc) : nullptr;
        };

        auto td0 = get_terrain_data();
        STRATUM_EXPECT_TRUE(td0 != nullptr);
        const uint64_t orig_checksum = td0->compute_checksum();
        STRATUM_EXPECT_NEAR(td0->sample_height(0.0f, 0.0f), 0.0f, 1e-3f);

        // 1. Sculpt Raise mound + Paint Snow layer at origin via UndoStack
        terrain::TerrainBrushParams raise_p{terrain::TerrainBrushMode::Raise, 5.0f, 3.5f, 0.5f, 0.0f, 0u};
        STRATUM_EXPECT_TRUE(app.apply_terrain_brush("EditLandscape", Vec3(0.0f, 0.0f, 0.0f), raise_p).has_value());
        terrain::TerrainBrushParams paint_p{terrain::TerrainBrushMode::SplatPaint, 4.5f, 1.0f, 0.25f, 0.0f, 3u};
        STRATUM_EXPECT_TRUE(app.apply_terrain_brush("EditLandscape", Vec3(0.0f, 0.0f, 0.0f), paint_p).has_value());

        const float sculpted_h = get_terrain_data()->sample_height(0.0f, 0.0f);
        STRATUM_EXPECT_TRUE(sculpted_h > 3.0f);
        STRATUM_EXPECT_TRUE(get_terrain_data()->sample_splat_local(0.0f, 0.0f).w > 0.9f);
        const uint64_t sculpted_checksum = get_terrain_data()->compute_checksum();

        // Physics heightfield collider MUST immediately reflect sculpted mound!
        // Start ray at y=5.5 (below TestBall at y=7.0, above sculpted peak at y=3.5).
        const auto ray_sculpt = app.physics().raycast(Vec3(0.0f, 5.5f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 20.0f);
        STRATUM_EXPECT_TRUE(ray_sculpt.hit);
        STRATUM_EXPECT_NEAR(ray_sculpt.point.y, sculpted_h, 0.05f);

        // Regression #3: Adding an unrelated entity triggers StagedScene::commit_reconcile and
        // MUST preserve live sculpted terrain data AND heightfield collider (never reset to 0.0m)!
        {
            scene::SceneEntity prop{};
            prop.name = "PropCube";
            prop.pos = Float3{8.0f, 1.0f, 0.0f};
            prop.mesh = "proc://cube";
            STRATUM_EXPECT_TRUE(app.add_entity(prop).has_value());
            STRATUM_EXPECT_EQ(get_terrain_data()->compute_checksum(), sculpted_checksum);
            STRATUM_EXPECT_NEAR(get_terrain_data()->sample_height(0.0f, 0.0f), sculpted_h, 1e-4f);
            const auto ray_after_add = app.physics().raycast(Vec3(0.0f, 5.5f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 20.0f);
            STRATUM_EXPECT_TRUE(ray_after_add.hit);
            STRATUM_EXPECT_NEAR(ray_after_add.point.y, sculpted_h, 0.05f);
            // Undo PropCube addition so remaining undo checks cleanly test the 2 terrain strokes
            STRATUM_EXPECT_TRUE(app.undo().has_value());
            STRATUM_EXPECT_EQ(get_terrain_data()->compute_checksum(), sculpted_checksum);
        }

        // GPU terrain renderer MUST rebuild & visibly reflect mound + snow splat!
        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_after).has_value());
        auto cmp = stratum::test::compare_ppm(ppm_before, ppm_after);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_TRUE(cmp->ssim < 0.999);
        }

        // 2. Enter Play mode -> brush MUST be locked; dynamic ball settles ON TOP of sculpted mound!
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_terrain_brush("EditLandscape", Vec3(0.0f, 0.0f, 0.0f), raise_p).has_value());
        for (int f = 0; f < 90; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        const auto ball_it = app.entity_map().entities.find("TestBall");
        STRATUM_EXPECT_TRUE(ball_it != app.entity_map().entities.end());
        if (ball_it != app.entity_map().entities.end()) {
            const float by = app.world().get<ecs::TransformComponent>(ball_it->second)->position.y;
            STRATUM_EXPECT_TRUE(by > 2.5f); // Rested on the 3.5m sculpted hill, NOT fallen to y=0!
        }

        // Stop Play mode -> exact sculpted Edit-mode terrain preserved, TestBall back at y=7.0!
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(get_terrain_data()->compute_checksum(), sculpted_checksum);
        const auto ball_after = app.entity_map().entities.find("TestBall");
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(ball_after->second)->position.y, 7.0f, 1e-3f);

        // 3. Undo both brush edits -> exact pre-sculpt checksum & raycast height restored!
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(get_terrain_data()->compute_checksum(), orig_checksum);
        const auto ray_undone = app.physics().raycast(Vec3(0.0f, 5.5f, 0.0f), Vec3(0.0f, -1.0f, 0.0f), 20.0f);
        STRATUM_EXPECT_TRUE(ray_undone.hit);
        STRATUM_EXPECT_NEAR(ray_undone.point.y, 0.0f, 0.05f);

        // Redo restores sculpted hill!
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(get_terrain_data()->compute_checksum(), sculpted_checksum);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Terrain).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank20_editor_material_graph_panel_undo_redo_play_isolation) {
    TempDirGuard tmp("editor_rank20_material");
    const fs::path mat_path = tmp.path / "materials" / "orb_glow.stmat";
    const fs::path scene_path = tmp.path / "scenes" / "mat_editor.stscene";
    const fs::path ppm_before = tmp.path / "before.ppm";
    const fs::path ppm_after = tmp.path / "after.ppm";

    scene::MaterialGraph init_graph = scene::make_default_material_graph("OrbGlow");
    init_graph.nodes[0].vec4_val = {0.10f, 0.35f, 0.95f, 1.0f};
    STRATUM_EXPECT_TRUE(scene::save_stmat(mat_path, init_graph).has_value());

    fs::create_directories(scene_path.parent_path());
    write_text(scene_path, R"stscene(
scene "Rank20MatEditor" {
  settings { gravity: [0, -9.81, 0], ambient: [0.16, 0.18, 0.22] }
  camera "MainCam" { pos: [0, 1.4, 4.5], look_at: [0, 1.0, 0] }
  light "Sun" { type: directional, dir: [-0.35, -0.95, -0.25], intensity: 2.8 }
  entity "CrystalOrb" {
    pos: [0.0, 1.0, 0.0], scale: [1.8, 1.8, 1.8]
    mesh: "proc://sphere"
    material_graph: "../materials/orb_glow.stmat"
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 540;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.15f;
        app.viewport().distance = 4.5f;
        app.viewport().target = Vec3(0.0f, 1.0f, 0.0f);
        app.select_entity("CrystalOrb");

        // Open Material Graph panel (builds NodeGraphCanvas UI with Bezier wires & typed pins)
        app.set_material_editor_visible(true);
        STRATUM_EXPECT_TRUE(app.is_material_editor_visible());
        STRATUM_EXPECT_TRUE(app.has_material_graph());
        STRATUM_EXPECT_EQ(app.material_graph().name, "OrbGlow");
        const uint64_t hash_initial = app.active_material_graph_id();
        STRATUM_EXPECT_TRUE(hash_initial != 0ULL);

        // Render initial live viewport + Material Graph panel UI
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_before).has_value());

        // Edit graph: add Fresnel + bright emissive orange-gold glow via ModifyMaterialGraphCommand
        scene::MaterialGraph edited = app.material_graph();
        edited.nodes[0].vec4_val = {1.0f, 0.25f, 0.05f, 1.0f};
        scene::MaterialNode fr{};
        fr.id = 3u; fr.kind = scene::MaterialNodeKind::Fresnel; fr.name = "RimFresnel";
        fr.pos = {140.0f, 220.0f}; fr.float_val = 2.0f; fr.float_val2 = 0.35f;
        scene::MaterialNode em_mul{};
        em_mul.id = 4u; em_mul.kind = scene::MaterialNodeKind::Math; em_mul.name = "EmScale";
        em_mul.pos = {280.0f, 220.0f}; em_mul.math_op = scene::MaterialMathOp::Mul; em_mul.float_val2 = 3.0f;
        edited.nodes.push_back(fr);
        edited.nodes.push_back(em_mul);
        edited.links.push_back({1u, "rgb", 4u, "a"});
        edited.links.push_back({4u, "out", 2u, "Emissive"});

        STRATUM_EXPECT_TRUE(app.apply_material_graph_edit(edited, "Add Emissive Glow").has_value());
        const uint64_t hash_edited = app.active_material_graph_id();
        STRATUM_EXPECT_TRUE(hash_edited != hash_initial);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_after).has_value());

        // Live viewport + panel MUST visually reflect edited emissive custom shader!
        auto cmp = stratum::test::compare_ppm(ppm_before, ppm_after);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        if (cmp) {
            STRATUM_EXPECT_TRUE(cmp->ssim < 0.999);
        }

        // Cyclic wire edit MUST be rejected without mutating graph or UndoStack
        scene::MaterialGraph bad_cycle = app.material_graph();
        bad_cycle.links.push_back({4u, "out", 4u, "a"});
        STRATUM_EXPECT_FALSE(app.apply_material_graph_edit(bad_cycle, "Cycle").has_value());
        STRATUM_EXPECT_EQ(app.active_material_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Play/Stop isolation: material graph edits locked during Play, preserved on Stop
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_material_graph_edit(init_graph, "Blocked").has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(app.active_material_graph_id(), hash_edited);

        // Undo restores initial material graph & custom_material_id; Redo restores edited!
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.active_material_graph_id(), hash_initial);
        STRATUM_EXPECT_EQ(app.material_graph().nodes.size(), 2u);

        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(app.active_material_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.material_graph().nodes.size(), 4u);

        // Save .stmat atomically & verify disk roundtrip
        STRATUM_EXPECT_TRUE(app.save_material_graph().has_value());
        auto on_disk = scene::load_stmat(mat_path);
        STRATUM_EXPECT_TRUE(on_disk.has_value());
        if (on_disk) {
            STRATUM_EXPECT_EQ(*on_disk, app.material_graph());
        }

        // Select a node so the live parameter strip draws cleanly during step_frame
        app.material_graph_canvas().select_node(1u, false);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        // Regression #2 + #3: Adding a linear (srgb=false) TextureSample in slot 0 honors srgb=false,
        // and deleting that TextureSample clears albedo_tex_id back to 0 (no stale texture leak)!
        const fs::path lin_tex = tmp.path / "assets" / "lin_nrm.ppm";
        fs::create_directories(lin_tex.parent_path());
        {
            std::ofstream tfs(lin_tex, std::ios::binary | std::ios::trunc);
            tfs << "P6\n4 4\n255\n";
            for (int i = 0; i < 16; ++i) {
                const char px[3] = {static_cast<char>(128), static_cast<char>(128), static_cast<char>(255)};
                tfs.write(px, 3);
            }
        }
        scene::MaterialGraph with_tex = app.material_graph();
        scene::MaterialNode tn{};
        tn.id = 10u; tn.kind = scene::MaterialNodeKind::TextureSample; tn.name = "LinTex";
        tn.texture_uri = "../assets/lin_nrm.ppm"; tn.texture_srgb = false;
        with_tex.nodes.push_back(tn);
        STRATUM_EXPECT_TRUE(app.apply_material_graph_edit(with_tex, "Add Linear Tex").has_value());
        const ecs::Entity orb_ent = app.runtime().entity_map().entities.at("CrystalOrb");
        const auto* mc_tex = app.runtime().world().get<ecs::MaterialComponent>(orb_ent);
        STRATUM_EXPECT_TRUE(mc_tex != nullptr && mc_tex->albedo_tex_id != 0ULL);
        if (mc_tex && mc_tex->albedo_tex_id != 0ULL) {
            const auto* tinfo = app.runtime().assets().get_texture(mc_tex->albedo_tex_id);
            STRATUM_EXPECT_TRUE(tinfo != nullptr && !tinfo->srgb);
        }

        // Delete TextureSample node -> albedo_tex_id MUST reset to 0ULL!
        scene::MaterialGraph without_tex = app.material_graph();
        std::erase_if(without_tex.nodes, [](const scene::MaterialNode& n) { return n.id == 10u; });
        STRATUM_EXPECT_TRUE(app.apply_material_graph_edit(without_tex, "Delete Linear Tex").has_value());
        const auto* mc_cleared = app.runtime().world().get<ecs::MaterialComponent>(orb_ent);
        STRATUM_EXPECT_TRUE(mc_cleared != nullptr && mc_cleared->albedo_tex_id == 0ULL);

        // Undo restores the texture binding cleanly
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        const auto* mc_restored = app.runtime().world().get<ecs::MaterialComponent>(orb_ent);
        STRATUM_EXPECT_TRUE(mc_restored != nullptr && mc_restored->albedo_tex_id != 0ULL);

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank20_node_graph_canvas_interactive_wiring_box_select_and_pan_zoom) {
    {
        UiCanvas ui;
        platform::InputSystem input;
        NodeGraphCanvas canvas;
        const UiRect rect{40.0f, 60.0f, 700.0f, 400.0f};

        std::vector<NodeGraphNodeView> nodes(2);
        nodes[0].id = 1u;
        nodes[0].title = "Color";
        nodes[0].subtitle = "ConstantColor";
        nodes[0].pos = {60.0f, 80.0f};
        nodes[0].outputs.push_back(NodeGraphPinView{"rgb", "rgb", 2u, pack_rgba(120, 195, 255, 255), true});

        nodes[1].id = 2u;
        nodes[1].title = "Master";
        nodes[1].subtitle = "MasterPBR";
        nodes[1].pos = {340.0f, 80.0f};
        nodes[1].inputs.push_back(NodeGraphPinView{"BaseColor", "BaseColor", 2u, pack_rgba(120, 195, 255, 255), false});
        nodes[1].inputs.push_back(NodeGraphPinView{"Roughness", "Roughness", 0u, pack_rgba(135, 225, 165, 255), false});

        std::vector<NodeGraphLinkView> links;

        NodeGraphCallbacks cbs{};
        cbs.can_connect = [](uint32_t fn, std::string_view fp, uint32_t tn, std::string_view tp) -> bool {
            return fn == 1u && fp == "rgb" && tn == 2u && tp == "BaseColor";
        };

        auto run_frame = [&](bool read_only = false) -> NodeGraphInteraction {
            ui.begin_frame(960u, 540u, input);
            auto inter = canvas.draw_and_update(ui, input, rect, nodes, links, cbs, read_only);
            ui.end_frame();
            return inter;
        };

        // 1. Pan/zoom world <-> screen roundtrip
        canvas.set_pan({25.0f, -15.0f});
        canvas.set_zoom(1.25f);
        const Float2 scr = canvas.world_to_screen(rect, {100.0f, 120.0f});
        const Float2 back = canvas.screen_to_world(rect, scr);
        STRATUM_EXPECT_NEAR(back.x, 100.0f, 1e-3f);
        STRATUM_EXPECT_NEAR(back.y, 120.0f, 1e-3f);
        canvas.reset_view();

        // 2. Drag valid wire from node 1.rgb -> node 2.BaseColor
        const Float2 p_out = canvas.compute_pin_screen_pos(rect, nodes[0], true, 0u);
        const Float2 p_in_ok = canvas.compute_pin_screen_pos(rect, nodes[1], false, 0u);
        const Float2 p_in_bad = canvas.compute_pin_screen_pos(rect, nodes[1], false, 1u);

        input.begin_frame();
        input.inject_mouse_position(p_out.x, p_out.y);
        input.inject_mouse_button(1, true);
        (void)run_frame();

        input.begin_frame();
        input.inject_mouse_position(p_in_ok.x, p_in_ok.y);
        input.inject_mouse_button(1, false);
        const NodeGraphInteraction wire_ok = run_frame();
        STRATUM_EXPECT_TRUE(wire_ok.link_created);
        STRATUM_EXPECT_EQ(wire_ok.new_link_from_node, 1u);
        STRATUM_EXPECT_EQ(wire_ok.new_link_to_node, 2u);
        STRATUM_EXPECT_EQ(wire_ok.new_link_to_pin, "BaseColor");
        links.push_back(NodeGraphLinkView{1u, 1u, "rgb", 2u, "BaseColor", pack_rgba(145, 215, 255, 235)});

        // 3. Drag invalid wire from node 1.rgb -> node 2.Roughness (callback rejects)
        input.begin_frame();
        input.inject_mouse_position(p_out.x, p_out.y);
        input.inject_mouse_button(1, true);
        (void)run_frame();

        input.begin_frame();
        input.inject_mouse_position(p_in_bad.x, p_in_bad.y);
        input.inject_mouse_button(1, false);
        const NodeGraphInteraction wire_bad = run_frame();
        STRATUM_EXPECT_FALSE(wire_bad.link_created);
        STRATUM_EXPECT_TRUE(wire_bad.link_rejected);

        // 4. Click midpoint of Bezier wire to disconnect
        const Float2 mid{(p_out.x + p_in_ok.x) * 0.5f, (p_out.y + p_in_ok.y) * 0.5f};
        STRATUM_EXPECT_TRUE(NodeGraphCanvas::distance_to_bezier_wire(mid, p_out, p_in_ok) < 2.0f);
        input.begin_frame();
        input.inject_mouse_position(mid.x, mid.y);
        input.inject_mouse_button(1, true);
        const NodeGraphInteraction del_inter = run_frame();
        STRATUM_EXPECT_TRUE(del_inter.link_deleted);
        STRATUM_EXPECT_EQ(del_inter.deleted_link_id, 1u);
        links.clear();
        input.begin_frame();
        input.inject_mouse_button(1, false);
        (void)run_frame();

        // 5. Multi-node box select + group drag
        input.begin_frame();
        input.inject_mouse_position(rect.x + 10.0f, rect.y + 10.0f);
        input.inject_mouse_button(1, true);
        (void)run_frame();

        input.begin_frame();
        input.inject_mouse_position(rect.x + 620.0f, rect.y + 260.0f);
        input.inject_mouse_button(1, false);
        const NodeGraphInteraction box_inter = run_frame();
        STRATUM_EXPECT_TRUE(box_inter.selection_changed);
        STRATUM_EXPECT_TRUE(canvas.is_node_selected(1u));
        STRATUM_EXPECT_TRUE(canvas.is_node_selected(2u));

        const UiRect n0_rect = canvas.compute_node_screen_rect(rect, nodes[0]);
        input.begin_frame();
        input.inject_mouse_position(n0_rect.x + 30.0f, n0_rect.y + 12.0f);
        input.inject_mouse_button(1, true);
        (void)run_frame();

        input.begin_frame();
        input.inject_mouse_position(n0_rect.x + 70.0f, n0_rect.y + 32.0f);
        input.inject_mouse_button(1, false);
        const NodeGraphInteraction drag_inter = run_frame();
        STRATUM_EXPECT_TRUE(drag_inter.nodes_moved);
        STRATUM_EXPECT_TRUE(drag_inter.drag_finished);
        STRATUM_EXPECT_EQ(drag_inter.moved_nodes.size(), 2u);

        // 6. Read-only mode blocks mutations cleanly
        input.begin_frame();
        input.inject_mouse_position(p_out.x, p_out.y);
        input.inject_mouse_button(1, true);
        const NodeGraphInteraction ro_inter = run_frame(true);
        STRATUM_EXPECT_FALSE(ro_inter.link_created);
        STRATUM_EXPECT_FALSE(ro_inter.nodes_moved);

        ui.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank21_editor_anim_graph_panel_params_scrub_undo_redo_play_isolation) {
    TempDirGuard tmp("editor_rank21_anim_graph");
    const fs::path src_demo = fs::path(STRATUM_SOURCE_DIR) / "samples" / "stratum_demo";
    const fs::path dst_glb = tmp.path / "assets" / "guardian.glb";
    const fs::path dst_ag = tmp.path / "animations" / "guardian.stanim";
    const fs::path scene_path = tmp.path / "scenes" / "anim_editor.stscene";
    const fs::path ppm_t0 = tmp.path / "scrub_t0.ppm";
    const fs::path ppm_t1 = tmp.path / "scrub_t1.ppm";

    fs::create_directories(dst_glb.parent_path());
    fs::create_directories(dst_ag.parent_path());
    fs::create_directories(scene_path.parent_path());
    fs::copy_file(src_demo / "assets" / "guardian.glb", dst_glb, fs::copy_options::overwrite_existing);
    fs::copy_file(src_demo / "animations" / "guardian.stanim", dst_ag, fs::copy_options::overwrite_existing);

    write_text(scene_path, R"stscene(
scene "Rank21AnimEditor" {
  settings { gravity: [0, -9.81, 0], ambient: [0.20, 0.22, 0.26] }
  camera "MainCam" { pos: [0, 1.4, 3.8], look_at: [0, 1.0, 0] }
  light "Sun" { type: directional, dir: [-0.35, -0.95, -0.25], intensity: 2.8 }
  entity "Guardian" {
    pos: [0.0, 0.0, 0.0]
    skeleton: { uri: "../assets/guardian.glb", anim_graph: "../animations/guardian.stanim", clip: 0, speed: 1.0, playing: true, looping: true }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 540;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.12f;
        app.viewport().distance = 3.8f;
        app.viewport().target = Vec3(0.0f, 1.0f, 0.0f);
        app.select_entity("Guardian");

        // 1. Open AnimGraph panel (reusing NodeGraphCanvas)
        app.set_anim_graph_editor_visible(true);
        STRATUM_EXPECT_TRUE(app.is_anim_graph_editor_visible());
        STRATUM_EXPECT_TRUE(app.has_anim_graph());
        STRATUM_EXPECT_EQ(app.anim_graph().name, "GuardianLocomotion");
        const uint64_t hash_init = app.active_anim_graph_id();
        STRATUM_EXPECT_TRUE(hash_init != 0ULL);

        // 2. Drive live parameters & verify active state transition Idle -> Patrol -> Idle
        STRATUM_EXPECT_EQ(app.active_anim_graph_state(), "Idle");
        STRATUM_EXPECT_TRUE(app.set_anim_graph_float_param("speed", 0.90f));
        for (int i = 0; i < 6; ++i) {
            STRATUM_EXPECT_TRUE(app.set_anim_graph_float_param("speed", 0.90f));
        }
        STRATUM_EXPECT_EQ(app.active_anim_graph_state(), "Patrol");
        STRATUM_EXPECT_TRUE(app.trigger_anim_graph_param("salute"));

        // 3. Live timeline scrubbing updates pose & rendered viewport + panel UI
        STRATUM_EXPECT_TRUE(app.scrub_anim_graph_time(0.0f));
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_t0).has_value());

        STRATUM_EXPECT_TRUE(app.scrub_anim_graph_time(0.45f));
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_t1).has_value());

        auto cmp_scrub = stratum::test::compare_ppm(ppm_t0, ppm_t1);
        STRATUM_EXPECT_TRUE(cmp_scrub.has_value());
        if (cmp_scrub) {
            STRATUM_EXPECT_TRUE(cmp_scrub->ssim < 0.9999);
        }

        // 4. Graph edit via ModifyAnimGraphCommand + cyclic rejection + Play/Stop isolation + Undo/Redo
        animation::AnimGraph edited = app.anim_graph();
        animation::AnimGraphNode extra_st{};
        extra_st.id = 20u;
        extra_st.kind = animation::AnimGraphNodeKind::State;
        extra_st.name = "Victory";
        extra_st.pos = {240.0f, 480.0f};
        extra_st.clip_name = "SaluteAdditive";
        edited.nodes.push_back(extra_st);
        STRATUM_EXPECT_TRUE(app.apply_anim_graph_edit(edited, "Add Victory State").has_value());
        const uint64_t hash_edited = app.active_anim_graph_id();
        STRATUM_EXPECT_TRUE(hash_edited != hash_init);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Cyclic pose link rejected cleanly
        animation::AnimGraph bad_cyc = app.anim_graph();
        bad_cyc.links.push_back({10u, "pose", 6u, "base"});
        STRATUM_EXPECT_FALSE(app.apply_anim_graph_edit(bad_cyc, "Bad Cycle").has_value());
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Regression #4a: Compile-time rejected edit (unknown bone) preserves BOTH anim_graph() and active_anim_graph_id()
        animation::AnimGraph bad_bone_edit = app.anim_graph();
        for (auto& n : bad_bone_edit.nodes) {
            if (n.kind == animation::AnimGraphNodeKind::TwoBoneIK) {
                n.end_bone = "DragonTail";
                break;
            }
        }
        STRATUM_EXPECT_FALSE(app.apply_anim_graph_edit(bad_bone_edit, "Bad Bone").has_value());
        STRATUM_EXPECT_EQ(app.anim_graph(), edited);
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Regression #4b: open_anim_graph failing compile (valid .stanim with unknown bone) leaves prior editor state untouched
        animation::AnimGraph bad_bone_file = app.anim_graph();
        bad_bone_file.name = "BadBoneGraph";
        for (auto& n : bad_bone_file.nodes) {
            if (n.kind == animation::AnimGraphNodeKind::TwoBoneIK) {
                n.end_bone = "DragonTail";
                break;
            }
        }
        const fs::path bad_bone_path = tmp.path / "animations" / "bad_bone.stanim";
        STRATUM_EXPECT_TRUE(animation::save_stanim(bad_bone_path, bad_bone_file).has_value());
        const fs::path prev_path = app.anim_graph_path();
        STRATUM_EXPECT_FALSE(app.open_anim_graph(bad_bone_path, "Player").has_value());
        STRATUM_EXPECT_EQ(app.anim_graph().name, "GuardianLocomotion");
        STRATUM_EXPECT_EQ(app.anim_graph(), edited);
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.anim_graph_path(), prev_path);
        STRATUM_EXPECT_EQ(app.anim_graph_path().lexically_normal(), dst_ag.lexically_normal());

        // Play/Stop isolation
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_anim_graph_edit(edited, "Blocked").has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_edited);

        // Undo / Redo exact restore
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_init);
        STRATUM_EXPECT_EQ(app.anim_graph().nodes.size(), 11u);

        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(app.active_anim_graph_id(), hash_edited);
        STRATUM_EXPECT_EQ(app.anim_graph().nodes.size(), 12u);

        // Save .stanim atomically & verify disk roundtrip
        STRATUM_EXPECT_TRUE(app.save_anim_graph().has_value());
        auto on_disk = animation::load_stanim(dst_ag);
        STRATUM_EXPECT_TRUE(on_disk.has_value());
        if (on_disk) {
            STRATUM_EXPECT_EQ(*on_disk, app.anim_graph());
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_editor_foliage_brush_undo_redo_and_play_stop_isolation) {
    TempDirGuard tmp("editor_rank23_foliage");
    const fs::path scene_path = tmp.path / "foliage_editor.stscene";
    const fs::path ppm_before = tmp.path / "foliage_before.ppm";
    const fs::path ppm_after = tmp.path / "foliage_after.ppm";

    write_text(scene_path, R"stscene(
scene "Rank23FoliageEditor" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.16, 0.18, 0.22] }
  camera "MainCam" { pos: [0, 6, 12], look_at: [0, 0.5, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.8 }
  entity "Hills" {
    pos: [0, 0, 0]
    terrain: { width: 33, depth: 33, world_size_x: 32.0, world_size_z: 32.0, height_scale: 3.5, procedural_seed: 2300 }
    foliage: {
      visible: true, cast_shadows: true,
      layers: [
        {
          name: "BrushGrass",
          mesh: "proc://grass_tuft",
          albedo: [0.22, 0.58, 0.16, 1.0],
          min_spacing: 1.0, max_slope_deg: 70.0,
          min_scale: 1.2, max_scale: 1.8,
          wind_strength: 0.25, wind_frequency: 1.8, cull_distance: 80.0,
          seed: 901,
          exclusion_boxes: [
            { min: [-20.0, -5.0, -20.0], max: [20.0, 20.0, 20.0] }
          ]
        }
      ]
    }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 480;
        cfg.height = 270;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.viewport().yaw = 0.0f;
        app.viewport().pitch = 0.45f;
        app.viewport().distance = 10.0f;
        app.viewport().target = Vec3(0.0f, 0.5f, 0.0f);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_before).has_value());

        const ecs::Entity hills = app.entity_map().entities.at("Hills");
        auto get_fd = [&]() {
            return terrain::foliage_data_from_component(*app.world().get<ecs::FoliageComponent>(hills));
        };
        STRATUM_EXPECT_EQ(get_fd()->total_instance_count(), 0u);
        const uint64_t chk_empty = get_fd()->compute_checksum();

        // 1. Paint foliage with respect_layer_filters=false (paints right in front of viewport camera)
        terrain::FoliageBrushParams p{};
        p.mode = terrain::FoliageBrushMode::Paint;
        p.layer_index = 0u;
        p.radius = 4.5f;
        p.stroke_seed = 77u;
        p.respect_layer_filters = false;
        app.set_foliage_brush_params(p);
        STRATUM_EXPECT_TRUE(app.apply_foliage_brush("Hills", Vec3(0.0f, 0.0f, 0.0f), p).has_value());

        const size_t painted_cnt = get_fd()->total_instance_count();
        STRATUM_EXPECT_TRUE(painted_cnt >= 6u);
        const uint64_t chk_painted = get_fd()->compute_checksum();

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_after).has_value());

        // 2. Erase half the painted foliage
        terrain::FoliageBrushParams pe{};
        pe.mode = terrain::FoliageBrushMode::Erase;
        pe.layer_index = 0u;
        pe.radius = 2.5f;
        STRATUM_EXPECT_TRUE(app.apply_foliage_brush("Hills", Vec3(0.0f, 0.0f, 0.0f), pe).has_value());
        const size_t erased_cnt = get_fd()->total_instance_count();
        STRATUM_EXPECT_TRUE(erased_cnt < painted_cnt);
        const uint64_t chk_erased = get_fd()->compute_checksum();

        // 3. Undo Erase -> Undo Paint -> Redo Paint -> Redo Erase
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(get_fd()->total_instance_count(), painted_cnt);
        STRATUM_EXPECT_EQ(get_fd()->compute_checksum(), chk_painted);

        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(get_fd()->total_instance_count(), 0u);
        STRATUM_EXPECT_EQ(get_fd()->compute_checksum(), chk_empty);

        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(get_fd()->compute_checksum(), chk_painted);
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(get_fd()->compute_checksum(), chk_erased);

        // 4. Play/Stop isolation: brush blocked in Play; live play mutations reverted cleanly on Stop!
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_foliage_brush("Hills", Vec3(0.0f, 0.0f, 0.0f), p).has_value());
        // Mutate live play-mode clone directly
        auto play_fd = get_fd();
        play_fd->layers()[0].instances.clear();
        play_fd->bump_revision();
        STRATUM_EXPECT_EQ(get_fd()->total_instance_count(), 0u);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(get_fd()->total_instance_count(), erased_cnt);
        STRATUM_EXPECT_EQ(get_fd()->compute_checksum(), chk_erased);

        app.shutdown();
    }

    auto cmp = stratum::test::compare_ppm(ppm_before, ppm_after);
    STRATUM_EXPECT_TRUE(cmp.has_value());
    if (cmp) {
        STRATUM_EXPECT_TRUE(cmp->ssim < 0.995);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank24_editor_timeline_scrubber_undo_redo_camera_restore_and_play_isolation) {
    TempDirGuard tmp("editor_rank24_timeline");
    const fs::path seq_path = tmp.path / "sequences" / "intro.stseq";
    const fs::path scene_path = tmp.path / "scenes" / "stage.stscene";
    const fs::path ppm_default = tmp.path / "timeline_default.ppm";
    const fs::path ppm_scrub = tmp.path / "timeline_scrub.ppm";
    const fs::path ppm_restored = tmp.path / "timeline_restored.ppm";

    scene::SequenceDocument init_seq{};
    init_seq.name = "EditorIntro";
    init_seq.duration_sec = 1.0f;
    init_seq.loop = false;
    init_seq.camera_rail = {
        scene::CameraRailKey{0.0f, Float3{-8.0f, 5.0f, 9.0f}, Float3{0.0f, 1.0f, 0.0f}, 58.0f},
        scene::CameraRailKey{0.5f, Float3{8.0f, 4.0f, 9.0f}, Float3{0.0f, 1.0f, 0.0f}, 52.0f},
    };
    init_seq.camera_cuts = {
        scene::CameraCutKey{0.6f, "CloseCam"}
    };
    init_seq.event_cues = {
        scene::EventCueKey{0.0f, "start", "a"}
    };
    STRATUM_EXPECT_TRUE(scene::save_stseq(seq_path, init_seq).has_value());

    auto doc_res = scene::SceneBuilder("TimelineStage")
        .camera("MainCamera", {0.0f, 4.0f, 12.0f}, {0.0f, 1.0f, 0.0f}, 58.0f, 0.1f, 200.0f, true)
        .camera("CloseCam", {1.5f, 2.0f, 4.5f}, {0.0f, 1.0f, 0.0f}, 45.0f, 0.1f, 200.0f, false)
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.0f)
        .entity("Ground").pos(0.0f, 0.0f, 0.0f).scale(14.0f, 1.0f, 14.0f).mesh("proc://plane").pbr({0.3f, 0.35f, 0.4f}, 0.7f, 0.0f)
        .entity("Pillar").pos(0.0f, 1.5f, 0.0f).scale(1.5f, 3.0f, 1.5f).mesh("proc://cube").pbr({0.85f, 0.35f, 0.2f}, 0.4f, 0.1f)
        .build();
    STRATUM_EXPECT_TRUE(doc_res.has_value());
    scene::SceneDocument doc = std::move(*doc_res);
    doc.settings.intro_sequence = "../sequences/intro.stseq";
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, doc).has_value());

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.scene_path = scene_path;
        cfg.headless = true;
        cfg.width = 480;
        cfg.height = 270;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_default).has_value());

        const Vec3 orig_vp_cam = app.viewport().camera_position();

        // 1. Open Timeline Scrubber panel (auto-loads scene's intro_sequence)
        app.set_timeline_editor_visible(true);
        STRATUM_EXPECT_TRUE(app.is_timeline_editor_visible());
        STRATUM_EXPECT_TRUE(app.has_timeline_sequence());
        STRATUM_EXPECT_EQ(app.timeline_sequence().name, std::string("EditorIntro"));
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        // 2. Edit sequence via UndoStack (add rail key + event cue) -> Undo -> Redo -> Save
        scene::SequenceDocument edited = app.timeline_sequence();
        edited.camera_rail.push_back(
            scene::CameraRailKey{0.9f, Float3{0.0f, 7.0f, 11.0f}, Float3{0.0f, 1.0f, 0.0f}, 60.0f});
        edited.event_cues.push_back(scene::EventCueKey{0.5f, "mid_beat", "editor"});
        STRATUM_EXPECT_TRUE(app.apply_sequence_edit(edited, "Add Timeline Keys").has_value());
        STRATUM_EXPECT_EQ(app.timeline_sequence().camera_rail.size(), 3u);
        STRATUM_EXPECT_EQ(app.timeline_sequence().event_cues.size(), 2u);

        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.timeline_sequence().camera_rail.size(), 2u);
        STRATUM_EXPECT_EQ(app.timeline_sequence().event_cues.size(), 1u);

        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(app.timeline_sequence().camera_rail.size(), 3u);
        STRATUM_EXPECT_TRUE(app.save_sequence().has_value());

        auto disk_seq = scene::load_stseq(seq_path);
        STRATUM_EXPECT_TRUE(disk_seq.has_value());
        STRATUM_EXPECT_EQ(disk_seq->camera_rail.size(), 3u);

        // 3. Live viewport scrubbing: scrub along rail -> cut to CloseCam -> Stop restores exact EditorCamera!
        STRATUM_EXPECT_TRUE(app.scrub_sequence_time(0.25f).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_scrub).has_value());

        STRATUM_EXPECT_TRUE(app.scrub_sequence_time(0.70f).has_value());
        const ecs::Entity close_cam = app.entity_map().cameras.at("CloseCam");
        STRATUM_EXPECT_TRUE(app.world().get<ecs::CameraComponent>(close_cam)->primary);

        app.stop_sequence();
        STRATUM_EXPECT_FALSE(app.world().get<ecs::CameraComponent>(close_cam)->primary);
        STRATUM_EXPECT_NEAR(length(app.viewport().camera_position() - orig_vp_cam), 0.0f, 1e-5f);
        app.set_timeline_editor_visible(false);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_restored).has_value());

        // 4. Play preview + Play/Stop isolation
        STRATUM_EXPECT_TRUE(app.play_sequence(true).has_value());
        STRATUM_EXPECT_TRUE(app.is_timeline_playing());
        STRATUM_EXPECT_TRUE(app.step_frame(0.1f).has_value());
        STRATUM_EXPECT_TRUE(app.timeline_scrub_time_sec() > 0.05f);

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_sequence_edit(init_seq, "BlockedInPlay").has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(app.timeline_sequence().camera_rail.size(), 3u);

        app.shutdown();
    }

    auto cmp_scrub = stratum::test::compare_ppm(ppm_default, ppm_scrub);
    STRATUM_EXPECT_TRUE(cmp_scrub.has_value());
    if (cmp_scrub) {
        STRATUM_EXPECT_TRUE(cmp_scrub->ssim < 0.97);
    }
    auto cmp_restored = stratum::test::compare_ppm(ppm_default, ppm_restored);
    STRATUM_EXPECT_TRUE(cmp_restored.has_value());
    if (cmp_restored) {
        STRATUM_EXPECT_EQ(cmp_restored->max_channel_diff, 0u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank34_editor_blueprint_panel_edit_undo_debug_play_isolation_and_render) {
    TempDirGuard tmp("editor_rank34_blueprint");
    const fs::path scene_path = tmp.path / "scenes" / "bp_editor.stscene";
    const fs::path bp_path = tmp.path / "scripts" / "beacon.stbp";
    const fs::path ppm_edit = tmp.path / "blueprint_edit.ppm";
    const fs::path ppm_live = tmp.path / "blueprint_live.ppm";
    fs::create_directories(scene_path.parent_path());
    fs::create_directories(bp_path.parent_path());

    write_text(bp_path, R"stbp(
blueprint "EditorBeaconBP" version 1 {
  var Float charge = 0
  var Bool active = true

  node 1 OnInit @(20, 20) { title "On Init" }
  node 2 Log @(240, 20) { title "Log Init" str "EditorBeaconBP ready" }

  node 3 OnUpdate @(20, 120) { title "On Update" }
  node 4 GetVar @(20, 240) { title "Get charge" str "charge" }
  node 5 FloatMath @(240, 220) { title "charge + dt" op "add" }
  node 6 SetVar @(460, 120) { title "Set charge" str "charge" }

  exec 1.exec -> 2.exec
  exec 3.exec -> 6.exec
  data 4.value -> 5.a
  data 3.dt -> 5.b
  data 5.result -> 6.value
}
)stbp");

    write_text(scene_path, R"stscene(
scene "Rank34BlueprintEditor" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.18, 0.22, 0.30] }
  camera "MainCam" { pos: [0, 3.2, 7.2], look_at: [0, 1.0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], intensity: 2.8 }
  entity "BeaconCube" {
    pos: [0.0, 1.0, 0.0], scale: [1.4, 1.4, 1.4]
    mesh: "proc://cube"
    material: { albedo: [0.22, 0.84, 0.98, 1.0], metallic: 0.45, roughness: 0.25, emissive: 0.8 }
    script: { uri: "../scripts/beacon.stbp", kind: "blueprint", enabled: true }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.select_entity("BeaconCube");
        app.set_blueprint_editor_visible(true);
        STRATUM_EXPECT_TRUE(app.is_blueprint_editor_visible());
        STRATUM_EXPECT_TRUE(app.has_blueprint_graph());
        STRATUM_EXPECT_EQ(app.blueprint_graph().name, std::string("EditorBeaconBP"));
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 6u);
        STRATUM_EXPECT_EQ(app.blueprint_graph().links.size(), 5u);

        // 1. Render Edit-mode [Blueprint] panel
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_edit).has_value());

        // 2. Edit Blueprint via ModifyBlueprintGraphCommand (add Log node + Exec wire) -> Undo -> Redo
        scripting::BlueprintGraph edited = app.blueprint_graph();
        scripting::BlueprintNode log_tick{};
        log_tick.id = 7u;
        log_tick.kind = scripting::BlueprintNodeKind::Log;
        log_tick.title = "Tick Log";
        log_tick.str_param = "Tick updated";
        log_tick.pos = Float2{680.0f, 120.0f};
        edited.nodes.push_back(log_tick);
        edited.links.push_back(scripting::BlueprintLink{6u, "exec", 7u, "exec", true});

        STRATUM_EXPECT_TRUE(app.apply_blueprint_edit(edited, "Add Tick Log").has_value());
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 7u);
        STRATUM_EXPECT_EQ(app.blueprint_graph().links.size(), 6u);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Invalid data cycle must be rejected cleanly without polluting UndoStack
        scripting::BlueprintGraph bad_cycle = app.blueprint_graph();
        bad_cycle.links.push_back(scripting::BlueprintLink{5u, "result", 5u, "a", false});
        STRATUM_EXPECT_FALSE(app.apply_blueprint_edit(bad_cycle, "Reject Cycle").has_value());
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 7u);
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);

        // Undo -> Redo parity
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 6u);
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 7u);

        // 3. Save .stbp atomically & verify roundtrip
        STRATUM_EXPECT_TRUE(app.save_blueprint().has_value());
        auto disk_bp = scripting::load_stbp(bp_path);
        STRATUM_EXPECT_TRUE(disk_bp.has_value());
        if (disk_bp) {
            STRATUM_EXPECT_EQ(disk_bp->nodes.size(), 7u);
        }

        // 4. Breakpoint + Play Mode + Pause + Step-Over + Resume + Live Execution Highlight + Variable Watch!
        STRATUM_EXPECT_TRUE(app.toggle_blueprint_breakpoint(6u));
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().has_breakpoint(6u));

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.apply_blueprint_edit(edited, "Blocked In Play").has_value());

        // Advance one frame -> hits breakpoint at node 6!
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().is_paused());
        STRATUM_EXPECT_EQ(app.blueprint_debugger().paused_node_id(), 6u);

        // Step over node 6 -> pauses at node 7!
        app.blueprint_step_over();
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().is_paused());
        STRATUM_EXPECT_EQ(app.blueprint_debugger().paused_node_id(), 7u);

        // Clear breakpoint and resume -> run 10 live frames so `charge` accumulates and nodes glow live!
        STRATUM_EXPECT_FALSE(app.toggle_blueprint_breakpoint(6u));
        app.blueprint_resume();
        STRATUM_EXPECT_FALSE(app.blueprint_debugger().is_paused());

        for (int f = 0; f < 10; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().was_node_executed(3u));
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().was_node_executed(6u));
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().was_node_executed(7u));

        const auto watch = app.blueprint_variable_watch();
        STRATUM_EXPECT_TRUE(!watch.empty());
        bool saw_charge = false;
        for (const auto& w : watch) {
            if (w.name == "charge") {
                saw_charge = true;
                STRATUM_EXPECT_TRUE(w.float_val > 0.10f);
            }
        }
        STRATUM_EXPECT_TRUE(saw_charge);

        // Dump live Play-mode [Blueprint] panel (active green glowing nodes + illuminated exec wires + live Watch bar!)
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_live).has_value());
        if (const char* dump_env = std::getenv("STRATUM_DUMP_BLUEPRINT_PPM"); dump_env && dump_env[0] != '\0') {
            std::error_code ec;
            fs::copy_file(ppm_live, fs::path(dump_env), fs::copy_options::overwrite_existing, ec);
        }

        // 5. Stop Play mode -> exact pre-Play graph & world restored, trace cleared!
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_EQ(app.blueprint_graph().nodes.size(), 7u);
        STRATUM_EXPECT_TRUE(app.blueprint_debugger().active_nodes().empty());

        // Compare Edit vs Live Blueprint panel frames (must visually differ due to live execution glow + watch readout!)
        auto cmp_bp = stratum::test::compare_ppm(ppm_edit, ppm_live);
        STRATUM_EXPECT_TRUE(cmp_bp.has_value());
        if (cmp_bp) {
            STRATUM_EXPECT_TRUE(cmp_bp->ssim < 0.999);
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_editor_concurrent_sync_merge_and_conflict_banner) {
    TempDirGuard tmp("r2_editor_sync");
    const fs::path scene_path = tmp.path / "concurrent_editor.stscene";
    const fs::path ppm_clean = tmp.path / "editor_clean.ppm";
    const fs::path ppm_conflict = tmp.path / "editor_conflict_banner.ppm";

    {
        auto base_res = scene::SceneBuilder("ConcurrentEditorScene")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 1.0f, 0.0f}, 60.0f)
            .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.90f}, 3.2f)
            .entity("Floor")
                .scale(20.0f, 1.0f, 20.0f)
                .mesh("proc://plane")
                .pbr({0.32f, 0.36f, 0.42f}, 0.65f, 0.05f)
            .entity("EntityA")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.90f, 0.28f, 0.22f}, 0.40f, 0.10f)
            .entity("EntityB")
                .pos(3.5f, 1.0f, 0.0f)
                .mesh("proc://sphere")
                .pbr({0.22f, 0.60f, 0.92f}, 0.35f, 0.15f)
            .build();
        STRATUM_EXPECT_TRUE(base_res.has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *base_res).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960u;
        cfg.height = 540u;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_clean).has_value());

        auto find_ent = [](const scene::SceneDocument& d, std::string_view name) -> const scene::SceneEntity* {
            for (const auto& e : d.entities) {
                if (e.name == name) return &e;
            }
            return nullptr;
        };

        // 1. Disjoint local Editor edit (EntityA) + external disk edit (EntityB + add EntityC) -> clean 3-way auto-merge!
        scene::SceneEntity added_local{};
        added_local.name = "EditorLocalCrate";
        added_local.pos = Float3{-3.0f, 1.5f, 1.0f};
        added_local.mesh = "proc://cube";
        added_local.material = scene::SceneMaterial{};
        STRATUM_EXPECT_TRUE(app.add_entity(added_local).has_value());
        STRATUM_EXPECT_TRUE(app.sync().is_dirty());
        STRATUM_EXPECT_TRUE(app.can_undo());

        auto ext_doc = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(ext_doc.has_value());
        for (auto& e : ext_doc->entities) {
            if (e.name == "EntityB") e.pos = Float3{7.0f, 2.5f, -1.0f};
        }
        scene::SceneEntity ext_prop{};
        ext_prop.name = "McpRemotePillar";
        ext_prop.pos = Float3{5.0f, 1.0f, 2.0f};
        ext_prop.mesh = "proc://cylinder";
        ext_prop.material = scene::SceneMaterial{};
        ext_doc->entities.push_back(ext_prop);
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_doc).has_value());

        auto poll_merge = app.poll_disk_changes();
        STRATUM_EXPECT_TRUE(poll_merge.has_value() && *poll_merge);
        STRATUM_EXPECT_FALSE(app.has_sync_conflict());
        STRATUM_EXPECT_TRUE(app.sync().last_poll_merged());
        STRATUM_EXPECT_TRUE(app.sync().is_dirty());
        STRATUM_EXPECT_TRUE(app.can_undo()); // UndoStack preserved across conflict-free 3-way merge!

        STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "EditorLocalCrate") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "McpRemotePillar") != nullptr);
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityB")->pos.x, 7.0f, 1e-4f);

        // Undo reverts ONLY local EditorLocalCrate while preserving merged McpRemotePillar & EntityB!
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "EditorLocalCrate") == nullptr);
        STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "McpRemotePillar") != nullptr);
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityB")->pos.x, 7.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "EditorLocalCrate") != nullptr);

        // CAS save_scene() succeeds cleanly after merge updated base_revision_!
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());
        STRATUM_EXPECT_FALSE(app.sync().is_dirty());

        // 2. Overlapping conflict on EntityA.pos -> save_scene() rejects with Conflict, poll enters SyncConflictState,
        //    local dirty edits NEVER discarded, conflict banner visibly renders!
        auto patch_entity_pos = [&](std::string_view name, double x, double y, double z) {
            scene::JsonValue args = scene::JsonValue::make_object();
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set");
            op.set("entity", name);
            op.set("field", "pos");
            scene::JsonValue arr = scene::JsonValue::make_array();
            arr.push_back(x);
            arr.push_back(y);
            arr.push_back(z);
            op.set("value", std::move(arr));
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            return app.apply_scene_patch(args);
        };

        STRATUM_EXPECT_TRUE(patch_entity_pos("EntityA", 10.0, 2.0, 0.0).has_value());
        STRATUM_EXPECT_TRUE(app.sync().is_dirty());

        // External writer modifies BOTH EntityA.pos (conflicting) and EntityB.pos (disjoint)
        auto ext_c1 = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(ext_c1.has_value());
        for (auto& e : ext_c1->entities) {
            if (e.name == "EntityA") e.pos = Float3{-10.0f, 4.0f, 0.0f};
            if (e.name == "EntityB") e.pos = Float3{0.0f, 7.0f, 0.0f};
        }
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_c1).has_value());

        // Non-force save_scene() returns Conflict without clobbering disk or losing local edits
        Status cas_fail = app.save_scene(false);
        STRATUM_EXPECT_FALSE(cas_fail.has_value());
        STRATUM_EXPECT_EQ(cas_fail.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(app.has_sync_conflict());
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityA")->pos.x, 10.0f, 1e-4f);

        // Render frame with Sync Conflict banner visible and verify visual diff vs clean frame!
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_conflict).has_value());
        auto cmp_banner = stratum::test::compare_ppm(ppm_clean, ppm_conflict);
        STRATUM_EXPECT_TRUE(cmp_banner.has_value());
        if (cmp_banner) {
            STRATUM_EXPECT_TRUE(cmp_banner->ssim < 0.999);
        }

        // Resolution A: KeepLocal preserves local EntityA=[10,2,0] and allows CAS save_scene()
        STRATUM_EXPECT_TRUE(app.resolve_conflict(ConflictResolution::KeepLocal).has_value());
        STRATUM_EXPECT_FALSE(app.has_sync_conflict());
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityA")->pos.x, 10.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());
        auto after_keep = scene::load_stscene(scene_path);
        STRATUM_EXPECT_NEAR(find_ent(*after_keep, "EntityA")->pos.x, 10.0f, 1e-4f);

        // Resolution B: Trigger fresh conflict via poll_disk_changes() -> ApplyMerged keeps local EntityA & merges remote EntityB!
        STRATUM_EXPECT_TRUE(patch_entity_pos("EntityA", 20.0, 2.0, 0.0).has_value());
        auto ext_c2 = scene::load_stscene(scene_path);
        for (auto& e : ext_c2->entities) {
            if (e.name == "EntityA") e.pos = Float3{-20.0f, 4.0f, 0.0f};
            if (e.name == "EntityB") e.pos = Float3{1.0f, 9.0f, 2.0f};
        }
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_c2).has_value());

        auto poll_c2 = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(poll_c2.has_value());
        STRATUM_EXPECT_EQ(poll_c2.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(app.has_sync_conflict());
        STRATUM_EXPECT_EQ(app.sync_conflict().conflicts.size(), 1u);
        STRATUM_EXPECT_EQ(app.sync_conflict().conflicts[0].entity_name, std::string("EntityA"));
        STRATUM_EXPECT_EQ(app.sync_conflict().conflicts[0].field, std::string("pos"));
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityA")->pos.x, 20.0f, 1e-4f); // Local untouched!

        STRATUM_EXPECT_TRUE(app.resolve_conflict(ConflictResolution::ApplyMerged).has_value());
        STRATUM_EXPECT_FALSE(app.has_sync_conflict());
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityA")->pos.x, 20.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityB")->pos.y, 9.0f, 1e-4f);
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());

        // Resolution C: Trigger fresh conflict -> AcceptDisk replaces local with disk version cleanly
        STRATUM_EXPECT_TRUE(patch_entity_pos("EntityA", 30.0, 2.0, 0.0).has_value());
        auto ext_c3 = scene::load_stscene(scene_path);
        for (auto& e : ext_c3->entities) {
            if (e.name == "EntityA") e.pos = Float3{-30.0f, 5.0f, 0.0f};
        }
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_c3).has_value());

        auto poll_c3 = app.poll_disk_changes();
        STRATUM_EXPECT_FALSE(poll_c3.has_value());
        STRATUM_EXPECT_TRUE(app.has_sync_conflict());
        STRATUM_EXPECT_TRUE(app.resolve_conflict(ConflictResolution::AcceptDisk).has_value());
        STRATUM_EXPECT_FALSE(app.has_sync_conflict());
        STRATUM_EXPECT_FALSE(app.sync().is_dirty());
        STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "EntityA")->pos.x, -30.0f, 1e-4f);

        // Verify force save_scene(true) overrides even during an active conflict
        STRATUM_EXPECT_TRUE(patch_entity_pos("EntityA", 42.0, 2.0, 0.0).has_value());
        auto ext_c4 = scene::load_stscene(scene_path);
        for (auto& e : ext_c4->entities) {
            if (e.name == "EntityA") e.pos = Float3{-42.0f, 5.0f, 0.0f};
        }
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_c4).has_value());
        STRATUM_EXPECT_FALSE(app.poll_disk_changes().has_value());
        STRATUM_EXPECT_TRUE(app.has_sync_conflict());
        STRATUM_EXPECT_TRUE(app.save_scene(true).has_value());
        STRATUM_EXPECT_FALSE(app.has_sync_conflict());
        auto after_force = scene::load_stscene(scene_path);
        STRATUM_EXPECT_NEAR(find_ent(*after_force, "EntityA")->pos.x, 42.0f, 1e-4f);

        // Zero leaked lock/temp files
        for (const auto& entry : fs::directory_iterator(tmp.path)) {
            const std::string fn = entry.path().filename().string();
            STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
            STRATUM_EXPECT_TRUE(fn.find(".tmp") == std::string::npos);
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank6_editor_play_runs_audio_ai_cloth_and_restores_camera_on_stop) {
    TempDirGuard tmp("editor_r6_parity");
    fs::create_directories(tmp.path / "ai");
    write_text(tmp.path / "ai" / "ear.stbt", R"(behavior_tree "EarGuard" {
  version: 1
  root: 1
  node 1 "Root" { kind: Selector, children: [2, 4] }
  node 2 "Heard" { kind: Condition, children: [3], key: "has_target", op: ==, value: Bool true }
  node 3 "SetHeard" { kind: SetBlackboard, key: "mode", value: String "heard" }
  node 4 "SetIdle" { kind: SetBlackboard, key: "mode", value: String "idle" }
}
)");
    const fs::path scene_path = tmp.path / "editor_r6.stscene";
    write_text(scene_path, R"stscene(
scene "EditorRank6Play" {
  version: 2
  settings { gravity: [0, -9.81, 0] }
  camera "MainCamera" { pos: [0, 3, 10], look_at: [0, 1, 0], primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Beacon" {
    pos: [2, 1, 0], mesh: "proc://sphere"
    audio: { uri: "audio://sine/440", volume: 0.9, looping: true, spatial: true, playing: true, min_distance: 1.0, max_distance: 20.0 }
  }
  entity "Guard" {
    pos: [-2, 1, 0], mesh: "proc://capsule"
    ai_agent: { behavior_tree: "ai/ear.stbt", sight_range: 0.5, fov_deg: 60.0, hearing_range: 18.0, hearing_threshold: 0.05, memory_duration: 5.0 }
  }
  entity "Banner" {
    pos: [0, 3, -2]
    cloth: { cols: 4, rows: 4, width: 1.0, height: 1.0, pin_mode: top_edge, wind_velocity: [2.5, 0.0, 0.0], use_gpu_compute: false }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 180;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        // Orbit viewport in Edit mode (moves MainCamera away from authored pos [0,3,10])
        app.viewport().yaw = 1.15f;
        app.viewport().distance = 22.0f;
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        const ecs::Entity cam_e = app.entity_map().cameras.at("MainCamera");
        STRATUM_EXPECT_TRUE(std::abs(app.world().get<ecs::TransformComponent>(cam_e)->position.x) > 1.0f);

        // Entering Play mode MUST restore authored camera [0,3,10] and run headless audio -> AI hearing + cloth!
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(cam_e)->position.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(cam_e)->position.y, 3.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(cam_e)->position.z, 10.0f, 1e-4f);

        for (int f = 0; f < 20; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        // Camera stayed at authored pose during Play (Edit orbit did not overwrite it!)
        STRATUM_EXPECT_NEAR(app.world().get<ecs::TransformComponent>(cam_e)->position.x, 0.0f, 1e-4f);
        // Audio -> AI hearing stimulus fired identically to Standalone & MCP!
        const ecs::Entity guard_e = app.entity_map().entities.at("Guard");
        STRATUM_EXPECT_TRUE(app.runtime().audio() != nullptr && app.runtime().audio()->is_headless());
        STRATUM_EXPECT_TRUE(app.runtime().ai() != nullptr);
        if (app.runtime().ai()) {
            const auto* bb = app.runtime().ai()->get_blackboard(guard_e);
            STRATUM_EXPECT_TRUE(bb != nullptr && bb->get_bool("has_target").value_or(false));
            STRATUM_EXPECT_EQ(bb ? bb->get_string("mode").value_or("") : "", std::string("heard"));
        }

        // Stopping Play mode restores Edit orbit camera cleanly!
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        STRATUM_EXPECT_NEAR(app.viewport().yaw, 1.15f, 1e-5f);
        STRATUM_EXPECT_NEAR(app.viewport().distance, 22.0f, 1e-4f);
        app.shutdown();
    }

    // Verify bit-exact 3-way hash parity: EditorApp Play mode == Standalone EngineRuntime == pure-CPU SimulationSession!
    {
        uint64_t h_ed = 0, h_rt = 0, h_sim = 0;
        uint64_t ed_wp = 0, ed_p = 0, ed_ai = 0, ed_sc = 0, ed_an = 0, ed_sq = 0;
        uint64_t rt_wp = 0, rt_p = 0, rt_ai = 0, rt_sc = 0, rt_an = 0, rt_sq = 0;
        {
            EditorApp app;
            EditorConfig cfg{};
            cfg.headless = true;
            cfg.width = 320;
            cfg.height = 180;
            cfg.scene_path = scene_path;
            cfg.auto_save = false;
            cfg.poll_disk = false;
            STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
            app.viewport().yaw = 1.15f;
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
            for (int f = 0; f < 20; ++f) STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            h_ed = app.runtime().compute_simulation_state_hash();
            ed_wp = runtime::compute_simulation_state_hash(app.world(), app.physics());
            ed_p = app.runtime().particles().compute_state_hash();
            ed_ai = app.runtime().ai() ? app.runtime().ai()->compute_state_hash() : 0ULL;
            ed_sc = app.runtime().scripts() ? app.runtime().scripts()->compute_state_hash(&app.world()) : 0ULL;
            ed_an = app.runtime().animation() ? app.runtime().animation()->compute_state_hash() : 0ULL;
            ed_sq = app.runtime().sequence_player().compute_state_hash();
            app.shutdown();
        }
        {
            runtime::EngineRuntime rt;
            runtime::RuntimeConfig rcfg{};
            rcfg.headless = true;
            rcfg.enable_renderer = true;
            rcfg.width = 320;
            rcfg.height = 180;
            rcfg.enable_audio = true;
            rcfg.headless_audio = true;
            rcfg.enable_cloth_hair = true;
            rcfg.scene_path = scene_path;
            STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
            for (int f = 0; f < 20; ++f) STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            h_rt = rt.compute_simulation_state_hash();
            rt_wp = runtime::compute_simulation_state_hash(rt.world(), rt.physics());
            rt_p = rt.particles().compute_state_hash();
            rt_ai = rt.ai() ? rt.ai()->compute_state_hash() : 0ULL;
            rt_sc = rt.scripts() ? rt.scripts()->compute_state_hash(&rt.world()) : 0ULL;
            rt_an = rt.animation() ? rt.animation()->compute_state_hash() : 0ULL;
            rt_sq = rt.sequence_player().compute_state_hash();
            rt.shutdown();
        }
        {
            runtime::SimulationSession sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.headless_audio = true;
            scfg.enable_ui = false;
            scfg.scene_path = scene_path;
            STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(20u).has_value());
            h_sim = sim.compute_simulation_state_hash();
            sim.shutdown();
        }
        if (h_ed != h_rt) {
            std::fprintf(stderr,
                "DIFF ed vs rt: wp=%llu/%llu p=%llu/%llu ai=%llu/%llu sc=%llu/%llu an=%llu/%llu sq=%llu/%llu\n",
                (unsigned long long)ed_wp, (unsigned long long)rt_wp,
                (unsigned long long)ed_p, (unsigned long long)rt_p,
                (unsigned long long)ed_ai, (unsigned long long)rt_ai,
                (unsigned long long)ed_sc, (unsigned long long)rt_sc,
                (unsigned long long)ed_an, (unsigned long long)rt_an,
                (unsigned long long)ed_sq, (unsigned long long)rt_sq);
        }
        STRATUM_EXPECT_EQ(h_ed, h_rt);
        STRATUM_EXPECT_EQ(h_sim, h_rt);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_editor_reflection_inspector_builtin_plugin_undo_reset_and_visual_capture) {
    TempDirGuard tmp("stratum_rank11_editor_refl");
    const fs::path scene_path = tmp.path / "editor_refl.stscene";
    {
        std::ofstream ofs(scene_path);
        ofs << R"stscene(scene "EditorReflTest" {
  version: 2
  camera "Main" { pos: [0, 2.5, 6.0], look_at: [0, 0.8, 0], fov: 60, primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1, 0.96, 0.9], intensity: 3.5 }
  entity "RelicPedestal" {
    pos: [0, 0.8, 0]
    mesh: "proc://cube"
    material: { albedo: [0.22, 0.56, 0.88, 1.0], metallic: 0.35, roughness: 0.40, clearcoat: 0.15 }
    particle_emitter: { seed: 42, max_particles: 128, spawn_rate: 18.0, lifetime_min: 0.5, lifetime_max: 1.2, shape: cone, cone_angle_deg: 20.0 }
  }
}
)stscene";
    }

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = true;
        cfg.poll_disk = false;
#ifdef STRATUM_AETHER_PLUGIN_PATH
        if (fs::exists(STRATUM_AETHER_PLUGIN_PATH)) {
            cfg.plugin_paths.emplace_back(STRATUM_AETHER_PLUGIN_PATH);
        }
#elif defined(STRATUM_SAMPLE_PLUGIN_PATH)
        if (fs::exists(STRATUM_SAMPLE_PLUGIN_PATH)) {
            cfg.plugin_paths.emplace_back(STRATUM_SAMPLE_PLUGIN_PATH);
        }
#endif
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        app.select_entity("RelicPedestal");
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        // 1. Built-in reflected components appear in Inspector with editable metadata
        const auto comps_before = app.inspected_reflected_components();
        STRATUM_EXPECT_TRUE(comps_before.size() >= 4u); // Transform, MeshRenderer, Material, ParticleEmitter
        STRATUM_EXPECT_TRUE(app.inspector_reflected_property_count() >= 20u);

        // Edit built-in reflected properties with range clamping, Undo/Redo, and per-property reset
        STRATUM_EXPECT_TRUE(app.set_selected_reflected_property("MaterialComponent", "clearcoat", scene::JsonValue(0.85)).has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 0.85f, 1e-5f);

        // Out-of-range clamps cleanly under Inspector Clamp policy
        STRATUM_EXPECT_TRUE(app.set_selected_reflected_property("MaterialComponent", "clearcoat", scene::JsonValue(5.0)).has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 1.0f, 1e-5f);

        // Read-only property rejected cleanly
        STRATUM_EXPECT_FALSE(app.set_selected_reflected_property("TransformComponent", "dirty", scene::JsonValue(false)).has_value());

        // Unbacked runtime-only properties rejected with Unsupported (never silent no-op!)
        auto unbacked_cast = app.set_selected_reflected_property("MeshRendererComponent", "cast_shadows", scene::JsonValue(false));
        STRATUM_EXPECT_FALSE(unbacked_cast.has_value());
        STRATUM_EXPECT_EQ(unbacked_cast.error().code, ErrorCode::Unsupported);

        auto unbacked_tex = app.set_selected_reflected_property("MaterialComponent", "albedo_tex_id", scene::JsonValue(42));
        STRATUM_EXPECT_FALSE(unbacked_tex.has_value());
        STRATUM_EXPECT_EQ(unbacked_tex.error().code, ErrorCode::Unsupported);

        // Per-property reset restores clearcoat to default (0.0) and is undoable!
        STRATUM_EXPECT_TRUE(app.reset_selected_reflected_property("MaterialComponent", "clearcoat").has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 0.0f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 1.0f, 1e-5f);
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 0.0f, 1e-5f);

        // 2. Attach & edit custom plugin component (AetherRelicCharge) with Undo/Redo + Reset!
        const bool has_aether = ecs::TypeRegistry::instance().has_type("AetherRelicCharge");
        if (has_aether) {
            STRATUM_EXPECT_TRUE(app.attach_reflected_component_to_selected("AetherRelicCharge").has_value());
            STRATUM_EXPECT_TRUE(app.set_selected_reflected_property("AetherRelicCharge", "charge", scene::JsonValue(68.5)).has_value());
            STRATUM_EXPECT_TRUE(app.set_selected_reflected_property("AetherRelicCharge", "resonance_mode", scene::JsonValue("Overcharged")).has_value());
            STRATUM_EXPECT_TRUE(app.set_selected_reflected_property("AetherRelicCharge", "relic_tier", scene::JsonValue(4)).has_value());
            // Read-only plugin property rejected
            STRATUM_EXPECT_FALSE(app.set_selected_reflected_property("AetherRelicCharge", "relic_id", scene::JsonValue("bad")).has_value());

            auto got_charge = app.get_selected_reflected_property("AetherRelicCharge", "charge");
            STRATUM_EXPECT_TRUE(got_charge.has_value() && std::abs(got_charge->number_val - 68.5) < 1e-4);
            auto got_mode = app.get_selected_reflected_property("AetherRelicCharge", "resonance_mode");
            STRATUM_EXPECT_TRUE(got_mode.has_value() && got_mode->string_val == "Overcharged");

            // Whole-component reset_defaults restores all plugin properties & is Undoable!
            STRATUM_EXPECT_TRUE(app.reset_selected_reflected_component("AetherRelicCharge").has_value());
            auto got_rst = app.get_selected_reflected_property("AetherRelicCharge", "charge");
            STRATUM_EXPECT_TRUE(got_rst.has_value() && std::abs(got_rst->number_val - 25.0) < 1e-4);
            auto got_rst_mode = app.get_selected_reflected_property("AetherRelicCharge", "resonance_mode");
            STRATUM_EXPECT_TRUE(got_rst_mode.has_value() && got_rst_mode->string_val == "Charging");

            // Undo brings back customized values so visual capture shows rich live values
            STRATUM_EXPECT_TRUE(app.undo().has_value());
            auto got_back = app.get_selected_reflected_property("AetherRelicCharge", "charge");
            STRATUM_EXPECT_TRUE(got_back.has_value() && std::abs(got_back->number_val - 68.5) < 1e-4);
        }

        // 3. Scroll Inspector to the Reflected Components section & render visual capture!
        app.set_inspector_scroll_y(440.0f);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        const fs::path ppm_path = tmp.path / "editor_inspector_reflected.ppm";
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_path).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(ppm_path) && fs::file_size(ppm_path) > 1280u * 720u * 3u);

        // Verify Inspector region (x in [1000..1279], y in [60..540]) contains rendered widgets/text (non-uniform pixels)
        {
            std::ifstream ifs(ppm_path, std::ios::binary);
            std::string magic;
            uint32_t pw = 0, ph = 0, pmax = 0;
            ifs >> magic >> pw >> ph >> pmax;
            ifs.get();
            STRATUM_EXPECT_EQ(magic, std::string("P6"));
            STRATUM_EXPECT_EQ(pw, 1280u);
            STRATUM_EXPECT_EQ(ph, 720u);
            std::vector<uint8_t> rgb(static_cast<size_t>(pw) * ph * 3u);
            ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
            uint32_t bright_ui_pixels = 0u;
            uint32_t accent_header_pixels = 0u;
            for (uint32_t py = 64u; py < 520u; ++py) {
                for (uint32_t px = 1008u; px < 1268u; ++px) {
                    const size_t idx = (static_cast<size_t>(py) * pw + px) * 3u;
                    const uint8_t r = rgb[idx + 0u];
                    const uint8_t g = rgb[idx + 1u];
                    const uint8_t b = rgb[idx + 2u];
                    if (r > 130u || g > 170u || b > 190u) ++bright_ui_pixels;
                    if (b > r + 15u && b > 50u) ++accent_header_pixels;
                }
            }
            STRATUM_EXPECT_TRUE(bright_ui_pixels > 400u);
            STRATUM_EXPECT_TRUE(accent_header_pixels > 1000u);
        }

        // 4. Play mode blocks reflected edits cleanly
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_FALSE(app.set_selected_reflected_property("MaterialComponent", "roughness", scene::JsonValue(0.9)).has_value());
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank14_editor_diagnostic_snapshot_and_breadcrumbs) {
    TempDirGuard tmp("editor_diag_snap");
    const fs::path scene_path = tmp.path / "editor_diag.stscene";
    write_text(scene_path, R"stscene(
scene "EditorDiagScene" {
  version: 2
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 60 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Hero" { pos: [0, 1, 0] mesh: "proc://cube" }
}
)stscene");

    const fs::path snap_path = tmp.path / "editor_diag.stcrash.json";
    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 360;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        app.set_profiler_overlay_visible(true);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        auto snap = app.capture_diagnostic_snapshot(snap_path, "editor_test_snapshot");
        STRATUM_EXPECT_TRUE(snap.has_value());
        STRATUM_EXPECT_EQ(app.last_diagnostic_snapshot_path(), snap_path);
        STRATUM_EXPECT_TRUE(fs::exists(snap_path));

        const std::string raw = read_text(snap_path);
        auto parsed = scene::parse_json(raw);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            STRATUM_EXPECT_TRUE(parsed->find("fatal") && !parsed->find("fatal")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("reason")->string_val, std::string("editor_test_snapshot"));
            const auto* bc = parsed->find("breadcrumbs");
            STRATUM_EXPECT_TRUE(bc && bc->is_object());
            if (bc) {
                STRATUM_EXPECT_TRUE(bc->find("scene_path")->string_val.find("editor_diag.stscene") != std::string::npos);
                STRATUM_EXPECT_EQ(bc->find("last_action")->string_val, std::string("editor.diagnostic_snapshot"));
                STRATUM_EXPECT_TRUE(bc->find("frame_index")->number_val >= 2.0);
                STRATUM_EXPECT_FALSE(bc->find("backend")->string_val.empty());
            }
            const auto* frames = parsed->find("stack_frames");
            STRATUM_EXPECT_TRUE(frames && frames->is_array() && !frames->array_val.empty());
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_editor_debug_views_overlays_scheduler_dag_and_entity_watch) {
    TempDirGuard tmp("editor_rank16_debug");
    const fs::path scene_path = tmp.path / "debug_editor.stscene";
    const fs::path ppm_lit = tmp.path / "lit.ppm";
    const fs::path ppm_normals = tmp.path / "normals.ppm";
    const fs::path ppm_overlays = tmp.path / "overlays_panels.ppm";

    write_text(scene_path, R"stscene(
scene "EditorDebugScene" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.16, 0.18, 0.22] }
  camera "MainCam" { pos: [0, 3.5, 9.5], look_at: [0, 1.0, 0], fov: 56 }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3], color: [1.0, 0.96, 0.9], intensity: 3.0 }
  light "WarmPoint" { type: point, pos: [2.4, 2.2, 1.0], color: [1.0, 0.65, 0.25], intensity: 14.0, range: 6.5 }
  light "SpotBeacon" { type: spot, pos: [-2.4, 3.6, 1.0], dir: [0.3, -1.0, -0.2], color: [0.35, 0.8, 1.0], intensity: 18.0, range: 9.0, inner_cone: 18, outer_cone: 34 }
  entity "Floor" {
    pos: [0, -0.5, 0], scale: [18, 1, 18]
    mesh: "proc://cube"
    material: { albedo: [0.36, 0.40, 0.46], roughness: 0.72, metallic: 0.08 }
    physics: { body: static, shape: box, half_extents: [9, 0.5, 9] }
  }
  entity "HeroCrate" {
    pos: [-1.4, 1.2, 0.0], scale: [1.2, 1.2, 1.2]
    mesh: "proc://cube"
    material: { albedo: [0.88, 0.30, 0.18], roughness: 0.32, metallic: 0.25 }
    physics: { body: dynamic, mass: 2.0, shape: box, half_extents: [0.6, 0.6, 0.6] }
  }
  entity "ChromeOrb" {
    pos: [1.6, 1.0, -0.8], scale: [1.3, 1.3, 1.3]
    mesh: "proc://sphere"
    material: { albedo: [0.92, 0.84, 0.55], roughness: 0.15, metallic: 0.95 }
    physics: { body: static, shape: sphere, radius: 0.65 }
  }
  entity "Sentry" {
    pos: [0.0, 0.0, -3.5]
    mesh: "proc://capsule"
    material: { albedo: [0.22, 0.75, 0.88], roughness: 0.45, metallic: 0.15 }
    ai_agent: { sight_range: 12.0, fov_deg: 85.0, hearing_range: 8.5, patrol_a: [-3.0, 0.0, -3.5], patrol_b: [3.0, 0.0, -3.5] }
  }
}
)stscene");

    {
        nav::NavGeometryInput nav_geom;
        nav_geom.add_plane(Vec3(0.0f, 0.0f, 0.0f), 8.0f, 8.0f);
        nav::NavMesh navmesh;
        STRATUM_EXPECT_TRUE(navmesh.build(nav_geom).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280;
        cfg.height = 720;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        cfg.enable_validation = (std::getenv("STRATUM_REQUIRE_VK_VALIDATION") != nullptr);
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        app.set_debug_navmesh(&navmesh);
        app.select_entity("HeroCrate");
        STRATUM_EXPECT_EQ(app.debug_view_mode(), DebugViewMode::Lit);
        STRATUM_EXPECT_EQ(app.debug_overlay_flags(), DebugOverlayFlags::None);

        // 1. Baseline Lit capture
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_lit).has_value());

        // 2. Press F4 twice -> Lit -> Wireframe -> Normals (verifies keyboard shortcut + toolbar activation)
        app.input().inject_key(platform::scancode::kF4, true);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(app.debug_view_mode(), DebugViewMode::Wireframe);
        STRATUM_EXPECT_TRUE(app.is_debug_toolbar_visible());
        app.input().inject_key(platform::scancode::kF4, false);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        app.input().inject_key(platform::scancode::kF4, true);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_EQ(app.debug_view_mode(), DebugViewMode::Normals);
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_normals).has_value());
        app.input().inject_key(platform::scancode::kF4, false);

        auto cmp_norm = stratum::test::compare_ppm(ppm_lit, ppm_normals);
        STRATUM_EXPECT_TRUE(cmp_norm.has_value() && cmp_norm->dimensions_match && cmp_norm->ssim < 0.96);

        // 3. Return to Lit, enable Physics + Nav + AI + Lights + DDGI overlays + Scheduler DAG + Entity Watch panels
        app.set_debug_view_mode(DebugViewMode::Lit);
        app.toggle_debug_overlay(DebugOverlayFlags::PhysicsColliders);
        app.toggle_debug_overlay(DebugOverlayFlags::NavMeshAndCrowd);
        app.toggle_debug_overlay(DebugOverlayFlags::AiPerception);
        app.toggle_debug_overlay(DebugOverlayFlags::LightBounds);
        app.toggle_debug_overlay(DebugOverlayFlags::DdgiProbes);
        STRATUM_EXPECT_TRUE(app.debug_draw_batch().total_line_count() > 150u);

        app.set_scheduler_dag_visible(true);
        app.set_entity_watch_visible(true);
        app.add_watched_entity("HeroCrate");
        app.add_watched_entity("ChromeOrb");
        STRATUM_EXPECT_TRUE(app.is_scheduler_dag_visible());
        STRATUM_EXPECT_TRUE(app.is_entity_watch_visible());

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.dump_ppm(ppm_overlays).has_value());

        auto cmp_ov = stratum::test::compare_ppm(ppm_lit, ppm_overlays);
        STRATUM_EXPECT_TRUE(cmp_ov.has_value() && cmp_ov->dimensions_match && cmp_ov->ssim < 0.98);

        // 4. Verify Live Entity Watch reflects live ECS properties & updates during Play mode
        const auto edit_watch = app.sample_entity_watch();
        STRATUM_EXPECT_EQ(edit_watch.size(), 2u);
        STRATUM_EXPECT_TRUE(edit_watch[0].alive);
        STRATUM_EXPECT_TRUE(edit_watch[0].properties.size() >= 6u);
        const float edit_y = edit_watch[0].world_pos.y;

        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        for (int i = 0; i < 12; ++i) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }
        const auto play_watch = app.sample_entity_watch();
        STRATUM_EXPECT_EQ(play_watch.size(), 2u);
        STRATUM_EXPECT_TRUE(play_watch[0].alive);
        STRATUM_EXPECT_TRUE(play_watch[0].world_pos.y < edit_y - 0.05f); // HeroCrate fell under gravity!
        STRATUM_EXPECT_TRUE(app.runtime().schedule_report().total_systems >= 1u);

        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        if (app.runtime().renderer().context().validation_enabled()) {
            STRATUM_EXPECT_EQ(app.runtime().renderer().context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(app.runtime().renderer().context().validation_sync_error_count(), 0ULL);
        }

        app.set_debug_navmesh(nullptr);
        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank1_editor_autosave_rollback_and_live_multiprocess_aether_citadel) {
    // --- Part 1: Auto-save Conflict & Lock-Timeout Rollback (doc + ECS + selection + undo & redo!) ---
    {
        TempDirGuard tmp("r1_editor_rollback");
        const fs::path scene_path = tmp.path / "autosave_rb.stscene";

        auto base_res = scene::SceneBuilder("RollbackEditorScene")
            .camera("MainCam", {0.0f, 4.0f, 10.0f}, {0.0f, 1.0f, 0.0f}, 60.0f)
            .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.90f}, 3.0f)
            .entity("Floor")
                .scale(20.0f, 1.0f, 20.0f)
                .mesh("proc://plane")
                .pbr({0.35f, 0.38f, 0.42f}, 0.7f, 0.05f)
            .entity("Anchor")
                .pos(0.0f, 1.0f, 0.0f)
                .mesh("proc://cube")
                .pbr({0.85f, 0.25f, 0.20f}, 0.4f, 0.1f)
            .build();
        STRATUM_EXPECT_TRUE(base_res.has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *base_res).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640u;
        cfg.height = 360u;
        cfg.scene_path = scene_path;
        cfg.auto_save = true;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        scene::SceneLockOptions fast_lock{};
        fast_lock.timeout_ms = 60u;
        fast_lock.stale_age_ms = 60000u;
        fast_lock.retry_sleep_ms = 2u;
        app.set_lock_options(fast_lock);

        scene::SceneEntity e1{};
        e1.name = "SavedProp1";
        e1.pos = Float3{2.0f, 1.0f, 0.0f};
        e1.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app.add_entity(e1).has_value());

        scene::SceneEntity e2{};
        e2.name = "SavedProp2";
        e2.pos = Float3{-2.0f, 1.0f, 0.0f};
        e2.mesh = "proc://sphere";
        STRATUM_EXPECT_TRUE(app.add_entity(e2).has_value());

        STRATUM_EXPECT_TRUE(app.undo().has_value()); // undo SavedProp2 -> undo_count=1, redo_count=1
        app.select_entity("Anchor");
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_EQ(app.undo_stack().redo_count(), 1u);

        const scene::SceneDocument pre_doc = app.scene_doc();
        const std::string pre_rev = scene::compute_scene_revision(pre_doc).token;
        const size_t pre_ecs_entities = app.entity_map().entities.size();
        const std::string pre_sel = app.selected_entity_name();
        const std::vector<std::string> pre_sel_list = app.selected_entity_names();

        auto assert_editor_untouched = [&]() {
            STRATUM_EXPECT_TRUE(app.scene_doc() == pre_doc);
            STRATUM_EXPECT_EQ(app.entity_map().entities.size(), pre_ecs_entities);
            STRATUM_EXPECT_FALSE(app.entity_map().entities.contains("GhostRollbackProp"));
            STRATUM_EXPECT_EQ(app.selected_entity_name(), pre_sel);
            STRATUM_EXPECT_TRUE(app.selected_entity_names() == pre_sel_list);
            STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 1u);
            STRATUM_EXPECT_EQ(app.undo_stack().redo_count(), 1u);
            STRATUM_EXPECT_FALSE(app.sync().is_dirty());
        };

        // 1A. Stale expected_revision on apply_scene_patch rejected cleanly without touching state
        {
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("expected_revision", "rev:0000000000000000");
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "add");
            op.set("name", "GhostRollbackProp");
            op.set("mesh", "proc://cube");
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            auto st = app.apply_scene_patch(args);
            STRATUM_EXPECT_FALSE(st.has_value());
            STRATUM_EXPECT_EQ(st.error().code, ErrorCode::Conflict);
            assert_editor_untouched();
        }

        // 1B. External CLI process modifies disk -> Conflict rollback on add_entity, undo, redo, apply_scene_patch!
        {
            std::ifstream ifs(scene_path, std::ios::binary);
            const std::string orig_bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
#ifdef STRATUM_CLI_BIN
            const fs::path cli_bin(STRATUM_CLI_BIN);
            if (fs::exists(cli_bin)) {
                auto rc = core::os_run_process(cli_bin, {"set", scene_path.string(), "Anchor", "pos", "5,1,0"});
                STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            } else
#endif
            {
                auto ext = scene::load_stscene(scene_path);
                ext->entities[1].pos = Float3{5.0f, 1.0f, 0.0f};
                STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext).has_value());
            }

            scene::SceneEntity ghost{};
            ghost.name = "GhostRollbackProp";
            ghost.mesh = "proc://cube";
            Status add_st = app.add_entity(ghost);
            STRATUM_EXPECT_FALSE(add_st.has_value());
            STRATUM_EXPECT_EQ(add_st.error().code, ErrorCode::Conflict);
            assert_editor_untouched();

            Status undo_st = app.undo();
            STRATUM_EXPECT_FALSE(undo_st.has_value());
            STRATUM_EXPECT_EQ(undo_st.error().code, ErrorCode::Conflict);
            assert_editor_untouched();

            Status redo_st = app.redo();
            STRATUM_EXPECT_FALSE(redo_st.has_value());
            STRATUM_EXPECT_EQ(redo_st.error().code, ErrorCode::Conflict);
            assert_editor_untouched();

            // Restore original disk bytes matching base_revision_
            std::ofstream ofs(scene_path, std::ios::binary | std::ios::trunc);
            ofs.write(orig_bytes.data(), static_cast<std::streamsize>(orig_bytes.size()));
        }

        // 1C. Lock timeout rollback while another thread holds SceneFileLock
        {
            std::atomic<bool> lock_ready{false};
            std::atomic<bool> release_lock{false};
            std::thread holder([&]() {
                auto lk = scene::SceneFileLock::acquire(scene_path);
                lock_ready.store(lk.has_value(), std::memory_order_release);
                while (!release_lock.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            });
            while (!lock_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }

            scene::SceneEntity ghost{};
            ghost.name = "GhostRollbackProp";
            ghost.mesh = "proc://cube";
            Status add_st = app.add_entity(ghost);
            STRATUM_EXPECT_FALSE(add_st.has_value());
            STRATUM_EXPECT_EQ(add_st.error().code, ErrorCode::IoError);
            assert_editor_untouched();

            Status undo_st = app.undo();
            STRATUM_EXPECT_FALSE(undo_st.has_value());
            STRATUM_EXPECT_EQ(undo_st.error().code, ErrorCode::IoError);
            assert_editor_untouched();

            Status redo_st = app.redo();
            STRATUM_EXPECT_FALSE(redo_st.has_value());
            STRATUM_EXPECT_EQ(redo_st.error().code, ErrorCode::IoError);
            assert_editor_untouched();

            release_lock.store(true, std::memory_order_release);
            holder.join();
        }

        // Proof that redo stack survived ALL Conflict & lock-timeout rollbacks above!
        STRATUM_EXPECT_EQ(scene::read_scene_revision(scene_path)->token, pre_rev);
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("SavedProp2"));
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 2u);
        STRATUM_EXPECT_EQ(app.undo_stack().redo_count(), 0u);

        app.shutdown();

        // 1D & 1E. Regression for audit #688 defects #5 & #6:
        //   - Rolled-back mutation when prev_dirty==true (after recover_autosave) MUST NOT leak
        //     GhostLeakedProp into sync_.conflict_.merged_doc.
        //   - resolve_conflict(KeepLocal) & resolve_conflict(ApplyMerged) MUST roll back 100% of
        //     LiveSceneSync (base_doc_, base_revision_, hashes, dirty, conflict) on lock timeout
        //     AND on a second concurrent disk conflict!
        {
            const std::string base_r0 = scene::read_scene_revision(scene_path)->token;
            auto as_doc = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(as_doc.has_value());
            scene::SceneEntity as_prop{};
            as_prop.name = "RecoveredAutosaveProp";
            as_prop.pos = Float3{1.5f, 1.0f, 0.0f};
            as_prop.mesh = "proc://cube";
            as_doc->entities.push_back(as_prop);
            STRATUM_EXPECT_TRUE(LiveSceneSync::write_autosave(scene_path, *as_doc).has_value());

            EditorApp app2;
            STRATUM_EXPECT_TRUE(app2.init(cfg).has_value());
            scene::SceneLockOptions fast_lock2{};
            fast_lock2.timeout_ms = 40u;
            fast_lock2.retry_sleep_ms = 2u;
            app2.set_lock_options(fast_lock2);
            STRATUM_EXPECT_TRUE(app2.has_pending_recovery());
            STRATUM_EXPECT_TRUE(app2.recover_autosave().has_value());
            STRATUM_EXPECT_TRUE(app2.sync().is_dirty());
            STRATUM_EXPECT_FALSE(app2.has_sync_conflict());
            STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
            STRATUM_EXPECT_TRUE(app2.entity_map().entities.contains("RecoveredAutosaveProp"));

            // External writer advances disk to R1
            auto ext_r1 = scene::load_stscene(scene_path);
            STRATUM_EXPECT_TRUE(ext_r1.has_value());
            scene::SceneEntity remote_r1{};
            remote_r1.name = "RemoteR1Prop";
            remote_r1.pos = Float3{-4.0f, 1.0f, 0.0f};
            remote_r1.mesh = "proc://sphere";
            ext_r1->entities.push_back(remote_r1);
            scene::SceneRevision rev_r1{};
            STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_r1, base_r0, &rev_r1).has_value());

            // 1D: add_entity fails with Conflict -> GhostLeakedProp rolled back AND absent from conflict state!
            scene::SceneEntity ghost{};
            ghost.name = "GhostLeakedProp";
            ghost.mesh = "proc://cube";
            Status add_st = app2.add_entity(ghost);
            STRATUM_EXPECT_FALSE(add_st.has_value());
            STRATUM_EXPECT_EQ(add_st.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_FALSE(app2.entity_map().entities.contains("GhostLeakedProp"));
            STRATUM_EXPECT_FALSE(app2.has_sync_conflict());
            STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
            STRATUM_EXPECT_TRUE(app2.sync().is_dirty());

            // Trigger real conflict snapshot via save_scene(false): merged_doc has RecoveredAutosaveProp + RemoteR1Prop
            // (so merged_doc != disk_doc R1!), and MUST NOT contain GhostLeakedProp!
            Status real_conflict = app2.save_scene(false);
            STRATUM_EXPECT_FALSE(real_conflict.has_value());
            STRATUM_EXPECT_EQ(real_conflict.error().code, ErrorCode::Conflict);
            STRATUM_EXPECT_TRUE(app2.has_sync_conflict());
            STRATUM_EXPECT_EQ(app2.sync_conflict().disk_revision, rev_r1.token);
            bool merged_has_local = false;
            bool merged_has_remote = false;
            for (const auto& e : app2.sync_conflict().merged_doc.entities) {
                STRATUM_EXPECT_NE(e.name, std::string("GhostLeakedProp"));
                if (e.name == "RecoveredAutosaveProp") merged_has_local = true;
                if (e.name == "RemoteR1Prop") merged_has_remote = true;
            }
            STRATUM_EXPECT_TRUE(merged_has_local);
            STRATUM_EXPECT_TRUE(merged_has_remote);

            // 1E: Hold SceneFileLock so resolve_conflict(KeepLocal) & resolve_conflict(ApplyMerged) time out
            const scene::SceneDocument pre_resolve_doc = app2.scene_doc();
            const std::vector<std::string> pre_resolve_sel = app2.selected_entity_names();
            {
                std::atomic<bool> lock_ready{false};
                std::atomic<bool> release_lock{false};
                std::thread holder([&]() {
                    auto lk = scene::SceneFileLock::acquire(scene_path);
                    lock_ready.store(lk.has_value(), std::memory_order_release);
                    while (!release_lock.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                });
                while (!lock_ready.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                Status kl_to = app2.resolve_conflict(ConflictResolution::KeepLocal);
                STRATUM_EXPECT_FALSE(kl_to.has_value());
                STRATUM_EXPECT_EQ(kl_to.error().code, ErrorCode::IoError);
                STRATUM_EXPECT_TRUE(app2.has_sync_conflict());
                STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
                STRATUM_EXPECT_EQ(app2.sync_conflict().disk_revision, rev_r1.token);

                Status am_to = app2.resolve_conflict(ConflictResolution::ApplyMerged);
                STRATUM_EXPECT_FALSE(am_to.has_value());
                STRATUM_EXPECT_EQ(am_to.error().code, ErrorCode::IoError);
                STRATUM_EXPECT_TRUE(app2.has_sync_conflict());
                STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
                STRATUM_EXPECT_EQ(app2.sync_conflict().disk_revision, rev_r1.token);
                STRATUM_EXPECT_TRUE(app2.scene_doc() == pre_resolve_doc);
                STRATUM_EXPECT_EQ(app2.selected_entity_names(), pre_resolve_sel);

                release_lock.store(true, std::memory_order_release);
                holder.join();
            }

            // Second concurrent disk edit R1 -> R2 while conflict banner (base=R0, disk=R1) is active:
            // Both ApplyMerged and KeepLocal auto-saves fail with Conflict and roll back 100% of sync_!
            {
                auto ext_r2 = scene::load_stscene(scene_path);
                STRATUM_EXPECT_TRUE(ext_r2.has_value());
                scene::SceneEntity remote_r2{};
                remote_r2.name = "RemoteR2Prop";
                remote_r2.pos = Float3{-8.0f, 1.0f, 0.0f};
                remote_r2.mesh = "proc://cylinder";
                ext_r2->entities.push_back(remote_r2);
                scene::SceneRevision rev_r2{};
                STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(scene_path, *ext_r2, rev_r1.token, &rev_r2).has_value());

                Status am_c2 = app2.resolve_conflict(ConflictResolution::ApplyMerged);
                STRATUM_EXPECT_FALSE(am_c2.has_value());
                STRATUM_EXPECT_EQ(am_c2.error().code, ErrorCode::Conflict);
                STRATUM_EXPECT_TRUE(app2.scene_doc() == pre_resolve_doc);
                STRATUM_EXPECT_TRUE(app2.has_sync_conflict());
                STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
                STRATUM_EXPECT_EQ(app2.sync_conflict().disk_revision, rev_r1.token);

                Status kl_c2 = app2.resolve_conflict(ConflictResolution::KeepLocal);
                STRATUM_EXPECT_FALSE(kl_c2.has_value());
                STRATUM_EXPECT_EQ(kl_c2.error().code, ErrorCode::Conflict);
                STRATUM_EXPECT_TRUE(app2.has_sync_conflict());
                STRATUM_EXPECT_EQ(app2.sync().base_revision().token, base_r0);
                STRATUM_EXPECT_EQ(app2.sync_conflict().disk_revision, rev_r1.token);
            }

            app2.shutdown();
        }
    }

    // --- Part 2: Live Multi-Process Editor + CLI + MCP Sync on Aether Citadel ---
#if defined(STRATUM_SOURCE_DIR) && defined(STRATUM_CLI_BIN)
    {
        const fs::path src_citadel = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel";
        const fs::path cli_bin(STRATUM_CLI_BIN);
        if (fs::exists(src_citadel / "scenes" / "level1_courtyard.stscene") && fs::exists(cli_bin)) {
            TempDirGuard tmp("r1_aether_live_mp");
            const std::array<const char*, 9> subdirs = {
                "scenes", "prefabs", "materials", "animations", "ai", "sequences", "quests", "assets", "scripts"
            };
            std::error_code cp_ec;
            for (const char* sub : subdirs) {
                const fs::path sdir = src_citadel / sub;
                if (fs::exists(sdir, cp_ec)) {
                    fs::copy(sdir, tmp.path / sub, fs::copy_options::recursive | fs::copy_options::overwrite_existing, cp_ec);
                    STRATUM_EXPECT_FALSE(static_cast<bool>(cp_ec));
                }
            }
            const fs::path citadel_scene = tmp.path / "scenes" / "level1_courtyard.stscene";
            STRATUM_EXPECT_TRUE(fs::exists(citadel_scene));

            auto find_ent = [](const scene::SceneDocument& d, std::string_view name) -> const scene::SceneEntity* {
                for (const auto& e : d.entities) {
                    if (e.name == name) return &e;
                }
                return nullptr;
            };

            EditorApp app;
            EditorConfig cfg{};
            cfg.headless = true;
            cfg.width = 640u;
            cfg.height = 360u;
            cfg.scene_path = citadel_scene;
            cfg.auto_save = false;
            cfg.poll_disk = true;
#ifdef STRATUM_AETHER_PLUGIN_PATH
            cfg.plugin_paths.emplace_back(STRATUM_AETHER_PLUGIN_PATH);
#endif
            STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "NorthArchWall") != nullptr);

            // 2A. External CLI `stratum add` while Editor is clean -> live reload on next step_frame!
            {
                auto rc = core::os_run_process(
                    cli_bin,
                    {"add", citadel_scene.string(), "--name", "ExternalCitadelObelisk",
                     "--mesh", "proc://cube", "--pos", "2,1,-2"});
                STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            }
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "ExternalCitadelObelisk") != nullptr);
            STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("ExternalCitadelObelisk"));

            // 2B. Play-mode isolation under concurrent external CLI + MCP edits!
            const float pre_play_north_y = find_ent(app.scene_doc(), "NorthArchWall")->pos.y;
            STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
            for (int f = 0; f < 5; ++f) {
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            }

            // Mutate disk from BOTH external CLI AND external MCP while Editor is in Play mode!
            {
                auto rc1 = core::os_run_process(
                    cli_bin,
                    {"set", citadel_scene.string(), "NorthArchWall", "pos", "-4.5,3.75,-8.5"});
                STRATUM_EXPECT_TRUE(rc1.has_value() && *rc1 == 0);

                std::vector<std::string> mcp_args = {
                    "tool", "scene.patch",
                    "--scene", citadel_scene.string(),
                    "--args", R"({"save":true,"conflict_policy":"merge","ops":[{"op":"add","name":"PlayModeMcpLantern","pos":[1,2,-3],"mesh":"proc://sphere"}]})"
                };
#ifdef STRATUM_AETHER_PLUGIN_PATH
                mcp_args.push_back("--plugin");
                mcp_args.push_back(STRATUM_AETHER_PLUGIN_PATH);
#endif
                auto rc2 = core::os_run_process(cli_bin, mcp_args);
                STRATUM_EXPECT_TRUE(rc2.has_value() && *rc2 == 0);
            }

            // During Play mode: authoring scene_doc MUST NOT reload or mutate, and NO autosave is written!
            for (int f = 0; f < 5; ++f) {
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            }
            STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "NorthArchWall")->pos.y, pre_play_north_y, 1e-4f);
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "PlayModeMcpLantern") == nullptr);
            STRATUM_EXPECT_FALSE(fs::exists(LiveSceneSync::autosave_path_for(citadel_scene)));

            // Stop Play mode -> next step_frame cleanly live-reloads BOTH external CLI & MCP mutations!
            STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "NorthArchWall")->pos.y, 3.75f, 1e-4f);
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "PlayModeMcpLantern") != nullptr);

            // 2C. Disjoint local Editor edit (writes .autosave) + external MCP edit -> clean 3-way auto-merge!
            scene::SceneEntity local_crate{};
            local_crate.name = "EditorCitadelCrate";
            local_crate.pos = Float3{-2.0f, 1.0f, 3.0f};
            local_crate.mesh = "proc://cube";
            STRATUM_EXPECT_TRUE(app.add_entity(local_crate).has_value());
            STRATUM_EXPECT_TRUE(app.sync().is_dirty());
            STRATUM_EXPECT_TRUE(fs::exists(LiveSceneSync::autosave_path_for(citadel_scene)));

            {
                std::vector<std::string> mcp_args = {
                    "tool", "scene.patch",
                    "--scene", citadel_scene.string(),
                    "--args", R"({"save":true,"conflict_policy":"merge","ops":[{"op":"set","entity":"SouthArchWall","field":"pos","value":[4.5,3.5,-8.5]}]})"
                };
#ifdef STRATUM_AETHER_PLUGIN_PATH
                mcp_args.push_back("--plugin");
                mcp_args.push_back(STRATUM_AETHER_PLUGIN_PATH);
#endif
                auto rc = core::os_run_process(cli_bin, mcp_args);
                STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            }

            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_FALSE(app.has_sync_conflict());
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "EditorCitadelCrate") != nullptr);
            STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "SouthArchWall")->pos.y, 3.5f, 1e-4f);
            STRATUM_EXPECT_TRUE(app.save_scene().has_value());
            STRATUM_EXPECT_FALSE(fs::exists(LiveSceneSync::autosave_path_for(citadel_scene)));

            // 2D. Overlapping edit on SouthArchWall.pos + remote add -> Conflict Banner -> ApplyMerged!
            {
                scene::JsonValue pargs = scene::JsonValue::make_object();
                scene::JsonValue ops = scene::JsonValue::make_array();
                scene::JsonValue op = scene::JsonValue::make_object();
                op.set("op", "set");
                op.set("entity", "SouthArchWall");
                op.set("field", "pos");
                scene::JsonValue arr = scene::JsonValue::make_array();
                arr.push_back(4.5);
                arr.push_back(4.25);
                arr.push_back(-8.5);
                op.set("value", std::move(arr));
                ops.push_back(std::move(op));
                pargs.set("ops", std::move(ops));
                STRATUM_EXPECT_TRUE(app.apply_scene_patch(pargs).has_value());
            }
            {
                auto rc1 = core::os_run_process(
                    cli_bin, {"set", citadel_scene.string(), "SouthArchWall", "pos", "4.5,5.25,-8.5"});
                STRATUM_EXPECT_TRUE(rc1.has_value() && *rc1 == 0);
                auto rc2 = core::os_run_process(
                    cli_bin, {"add", citadel_scene.string(), "--name", "RemoteConflictStatue", "--mesh", "proc://sphere"});
                STRATUM_EXPECT_TRUE(rc2.has_value() && *rc2 == 0);
            }

            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(app.has_sync_conflict());
            STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "SouthArchWall")->pos.y, 4.25f, 1e-4f);

            STRATUM_EXPECT_TRUE(app.resolve_conflict(ConflictResolution::ApplyMerged).has_value());
            STRATUM_EXPECT_FALSE(app.has_sync_conflict());
            STRATUM_EXPECT_NEAR(find_ent(app.scene_doc(), "SouthArchWall")->pos.y, 4.25f, 1e-4f);
            STRATUM_EXPECT_TRUE(find_ent(app.scene_doc(), "RemoteConflictStatue") != nullptr);
            STRATUM_EXPECT_TRUE(app.save_scene().has_value());

            // Verify zero stray lock/tmp/autosave sidecar files remain
            for (const auto& entry : fs::directory_iterator(tmp.path / "scenes")) {
                const std::string fn = entry.path().filename().string();
                STRATUM_EXPECT_TRUE(fn.find(".lock") == std::string::npos);
                STRATUM_EXPECT_TRUE(fn.find(".tmp") == std::string::npos);
                STRATUM_EXPECT_TRUE(fn.find(".autosave") == std::string::npos);
            }

            app.shutdown();
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank2_editor_play_reset_replay_record_playback_and_mid_save_resume) {
    TempDirGuard tmp("editor_rank2_replay");
    const fs::path scene_path = tmp.path / "editor_replay.stscene";
    const fs::path script_path = tmp.path / "pusher.stscript";
    const fs::path replay_path = tmp.path / "editor_30.streplay";
    const fs::path save_path = tmp.path / "editor_mid15.stsave";

    write_text(script_path, R"stscript(
var steps = 0.0
on_update {
    steps = steps + 1.0
    if (pressed("MoveRight")) {
        add_pos(2.0 * dt, 0.0, 0.0)
    }
    if (just_pressed("Jump")) {
        add_pos(0.0, 1.5, 0.0)
    }
}
)stscript");

    write_text(scene_path, R"stscene(
scene "EditorReplayTest" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 4, 12], look_at: [0, 1, 0], primary: true }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "Floor" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    physics: { body: static, shape: plane, plane_normal: [0, 1, 0], plane_offset: 0.0 }
  }
  entity "DropCrate" {
    pos: [-2, 5, 0]
    mesh: "proc://cube"
    physics: { body: dynamic, mass: 1.0, shape: box, half_extents: [0.5, 0.5, 0.5] }
    particle_emitter: { enabled: true, max_particles: 32, spawn_rate: 30.0, looping: true, seed: 11 }
  }
  entity "Mover" {
    pos: [2, 1, 0]
    mesh: "proc://sphere"
    script: { uri: "pusher.stscript", kind: "vm", enabled: true }
  }
}
)stscene");

    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        auto init_res = app.init(cfg);
        if (!init_res) {
            std::fprintf(stderr, "editor rank2 init failed: %s\n", init_res.error().message.c_str());
        }
        STRATUM_EXPECT_TRUE(init_res.has_value());
        if (!init_res) {
            app.shutdown();
            return;
        }

        // 1. Pollute transient input/physics state before entering Play -> enter_play_mode() MUST reset cleanly!
        app.input().inject_action(platform::ActionId::MoveRight, true);
        app.input().inject_action(platform::ActionId::Jump, true);
        STRATUM_EXPECT_TRUE(app.enter_play_mode().has_value());
        STRATUM_EXPECT_TRUE(app.start_play_replay_recording(1u).has_value());
        STRATUM_EXPECT_TRUE(app.is_play_replay_recording());

        constexpr uint32_t kTicks = 30u;
        for (uint32_t t = 1u; t <= kTicks; ++t) {
            app.input().inject_action(platform::ActionId::MoveRight, t <= 20u);
            app.input().inject_action(platform::ActionId::Jump, t == 10u || t == 22u);
            auto sres = app.step_frame(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (!sres) {
                std::fprintf(stderr, "editor rank2 record tick %u failed: %s\n",
                             t, sres.error().message.c_str());
                break;
            }
        }
        const uint64_t rec_final_hash = app.runtime().compute_simulation_state_hash();
        STRATUM_EXPECT_TRUE(app.stop_play_replay_recording(replay_path).has_value());
        STRATUM_EXPECT_FALSE(app.is_play_replay_recording());
        STRATUM_EXPECT_TRUE(fs::exists(replay_path));
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());

        // 2. Full playback in Editor at 120 FPS (variable refresh rate) -> bit-exact match!
        STRATUM_EXPECT_TRUE(app.start_play_replay_playback(replay_path).has_value());
        STRATUM_EXPECT_TRUE(app.is_play_replay_playing());
        STRATUM_EXPECT_TRUE(app.is_in_play_mode());
        {
            constexpr uint32_t kMaxPbIters = kTicks * 8u + 32u;
            uint32_t pb_iters = 0u;
            while (app.runtime().clock().fixed_tick() < kTicks && pb_iters < kMaxPbIters) {
                auto sres = app.step_frame(1.0f / 120.0f);
                STRATUM_EXPECT_TRUE(sres.has_value());
                if (!sres) {
                    std::fprintf(stderr, "editor rank2 120fps playback failed at tick %llu: %s\n",
                                 static_cast<unsigned long long>(app.runtime().clock().fixed_tick()),
                                 sres.error().message.c_str());
                    break;
                }
                ++pb_iters;
            }
            STRATUM_EXPECT_EQ(app.runtime().clock().fixed_tick(), static_cast<uint64_t>(kTicks));
        }
        STRATUM_EXPECT_TRUE(app.verify_play_replay_complete().has_value());
        STRATUM_EXPECT_TRUE(app.play_replay_player().verify_result().verified);
        STRATUM_EXPECT_EQ(app.runtime().compute_simulation_state_hash(), rec_final_hash);
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());

        // 3. Mid-replay save at tick 15 -> stop Play -> resume_play_replay_from_save() -> ticks 16..30 bit-exact!
        STRATUM_EXPECT_TRUE(app.start_play_replay_playback(replay_path).has_value());
        for (uint32_t t = 1u; t <= 15u; ++t) {
            auto sres = app.step_frame(1.0f / 60.0f);
            STRATUM_EXPECT_TRUE(sres.has_value());
            if (!sres) {
                std::fprintf(stderr, "editor rank2 pre-save playback failed at tick %u: %s\n",
                             t, sres.error().message.c_str());
                break;
            }
        }
        STRATUM_EXPECT_EQ(app.runtime().clock().fixed_tick(), 15ULL);
        STRATUM_EXPECT_TRUE(app.runtime().save_to_slot(save_path).has_value());
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());

        STRATUM_EXPECT_TRUE(app.resume_play_replay_from_save(save_path, replay_path).has_value());
        STRATUM_EXPECT_TRUE(app.is_play_replay_playing());
        STRATUM_EXPECT_EQ(app.runtime().clock().fixed_tick(), 15ULL);
        {
            constexpr uint32_t kMaxResIters = kTicks * 4u + 32u;
            uint32_t res_iters = 0u;
            while (app.runtime().clock().fixed_tick() < kTicks && res_iters < kMaxResIters) {
                auto sres = app.step_frame(1.0f / 30.0f);
                STRATUM_EXPECT_TRUE(sres.has_value());
                if (!sres) {
                    std::fprintf(stderr, "editor rank2 resumed playback failed at tick %llu: %s\n",
                                 static_cast<unsigned long long>(app.runtime().clock().fixed_tick()),
                                 sres.error().message.c_str());
                    break;
                }
                ++res_iters;
            }
            STRATUM_EXPECT_EQ(app.runtime().clock().fixed_tick(), static_cast<uint64_t>(kTicks));
        }
        STRATUM_EXPECT_TRUE(app.verify_play_replay_complete().has_value());
        STRATUM_EXPECT_EQ(app.runtime().compute_simulation_state_hash(), rec_final_hash);

        // 4. Negative: tampered checkpoint in replay MUST fail playback cleanly!
        STRATUM_EXPECT_TRUE(app.stop_play_mode().has_value());
        auto tampered = runtime::load_replay(replay_path);
        STRATUM_EXPECT_TRUE(tampered.has_value());
        if (tampered) {
            tampered->checkpoints[4].state_hash ^= 0x1ULL;
            STRATUM_EXPECT_TRUE(app.start_play_replay_playback(std::move(*tampered)).has_value());
            bool failed = false;
            for (uint32_t t = 1u; t <= 10u; ++t) {
                if (!app.step_frame(1.0f / 60.0f).has_value()) {
                    failed = true;
                    break;
                }
            }
            STRATUM_EXPECT_TRUE(failed);
            STRATUM_EXPECT_FALSE(app.verify_play_replay_complete().has_value());
        }

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank14_editor_upscaler_controls_reactive_preview_and_toolbar_layout) {
    TempDirGuard tmp("editor_rank14_upscaler");
    const fs::path scene_path = tmp.path / "upscaler_toolbar.stscene";
    write_text(scene_path, R"stscene(
scene "Rank14EditorToolbar" {
  settings { gravity: [0, -9.81, 0], ambient: [0.14, 0.16, 0.22] }
  camera "MainCam" { pos: [0, 3.2, 8.5], look_at: [0, 1.0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.35], intensity: 2.6 }
  entity "Floor" {
    pos: [0, 0, 0]
    scale: [12, 0.4, 12]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.38, 0.44], roughness: 0.7 }
  }
  entity "Beacon" {
    pos: [0, 1.2, 0]
    scale: [1.4, 1.4, 1.4]
    mesh: "proc://sphere"
    material: { albedo: [0.2, 0.75, 0.95], roughness: 0.2, metallic: 0.6, emissive: 2.5 }
  }
  entity "GlassPane" {
    pos: [2.2, 1.2, 1.2]
    scale: [1.6, 1.6, 0.12]
    mesh: "proc://cube"
    material: { albedo: [0.35, 0.85, 0.95], roughness: 0.08, alpha_mode: "blend" }
  }
}
)stscene");

    const char* dump_env = std::getenv("STRATUM_EDITOR_UPSCALER_DUMP_DIR");
    const fs::path dump_dir = (dump_env && dump_env[0] != '\0') ? fs::path(dump_env) : fs::path{};
    if (!dump_dir.empty()) {
        std::error_code ec;
        fs::create_directories(dump_dir, ec);
    }

    auto verify_layout = [&](uint32_t w, uint32_t h, bool expect_two_rows, const char* png_tag) {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = w;
        cfg.height = h;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());

        // Exercise Rank 14 upscaler control API & ReactiveMask preview toggle
        STRATUM_EXPECT_FALSE(app.upscaler_enabled());
        app.set_upscaler_enabled(true);
        STRATUM_EXPECT_TRUE(app.upscaler_enabled());
        app.set_upscaler_backend(render::UpscalerBackend::Dlss);
        STRATUM_EXPECT_EQ(app.upscaler_backend(), render::UpscalerBackend::Dlss);
        app.set_upscaler_quality(render::UpscalerQuality::UltraPerformance);
        STRATUM_EXPECT_EQ(app.upscaler_quality(), render::UpscalerQuality::UltraPerformance);
        app.set_upscaler_sharpness(0.6f);
        STRATUM_EXPECT_NEAR(app.upscaler_sharpness(), 0.6f, 1e-4f);

        // Verify backend & quality cycling through all modes
        app.cycle_upscaler_backend();
        STRATUM_EXPECT_EQ(app.upscaler_backend(), render::UpscalerBackend::Fsr);
        app.cycle_upscaler_backend();
        STRATUM_EXPECT_EQ(app.upscaler_backend(), render::UpscalerBackend::Xess);
        app.cycle_upscaler_backend();
        STRATUM_EXPECT_FALSE(app.upscaler_enabled());
        app.cycle_upscaler_backend();
        STRATUM_EXPECT_TRUE(app.upscaler_enabled());
        STRATUM_EXPECT_EQ(app.upscaler_backend(), render::UpscalerBackend::Auto);

        app.set_upscaler_backend(render::UpscalerBackend::NativeTsr);
        app.set_upscaler_quality(render::UpscalerQuality::Quality);
        app.cycle_upscaler_quality();
        STRATUM_EXPECT_EQ(app.upscaler_quality(), render::UpscalerQuality::Balanced);
        app.set_upscaler_quality(render::UpscalerQuality::UltraPerformance);

        // Toggle ReactiveMask preview on and back to Lit cleanly
        app.set_debug_view_mode(rhi::DebugViewMode::Normals);
        app.toggle_reactive_mask_preview();
        STRATUM_EXPECT_EQ(app.debug_view_mode(), rhi::DebugViewMode::ReactiveMask);
        app.toggle_reactive_mask_preview();
        STRATUM_EXPECT_EQ(app.debug_view_mode(), rhi::DebugViewMode::Lit);

        // Show debug toolbar with worst-case 7-char compact labels (Up:DLSS + Q:UPerf + React)
        app.set_debug_toolbar_visible(true);
        app.set_upscaler_backend(render::UpscalerBackend::Dlss);
        app.set_upscaler_quality(render::UpscalerQuality::UltraPerformance);

        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        }

        const UiRect vp = app.viewport_rect();
        const float sx = vp.x + 8.0f;
        const float sy = vp.y + 6.0f;
        const float sw = std::max(220.0f, vp.w - 16.0f);
        const float expected_sh = expect_two_rows ? 54.0f : 28.0f;

        bool found_strip_blocker = false;
        for (const UiRect& br : app.ui().blocker_rects()) {
            if (std::abs(br.x - sx) < 1.0f && std::abs(br.y - sy) < 1.0f &&
                std::abs(br.w - sw) < 1.0f) {
                found_strip_blocker = true;
                STRATUM_EXPECT_NEAR(br.h, expected_sh, 0.5f);
                STRATUM_EXPECT_TRUE(br.x + br.w <= vp.x + vp.w - 7.5f);
            }
        }
        STRATUM_EXPECT_TRUE(found_strip_blocker);

        // Every quad originating inside the debug toolbar must end strictly inside [sx, sx + sw]
        // (proving zero button overflow into Inspector and zero clipped glyphs even before scissor).
        const auto& verts = app.ui().vertices();
        STRATUM_EXPECT_EQ(verts.size() % 4u, 0u);
        uint32_t toolbar_quads = 0u;
        for (size_t i = 0; i + 3 < verts.size(); i += 4u) {
            const float x0 = std::min({verts[i].x, verts[i + 1].x, verts[i + 2].x, verts[i + 3].x});
            const float x1 = std::max({verts[i].x, verts[i + 1].x, verts[i + 2].x, verts[i + 3].x});
            const float y0 = std::min({verts[i].y, verts[i + 1].y, verts[i + 2].y, verts[i + 3].y});
            const float y1 = std::max({verts[i].y, verts[i + 1].y, verts[i + 2].y, verts[i + 3].y});
            if (x0 >= sx - 0.5f && x0 < sx + sw && y0 >= sy - 0.5f && y1 <= sy + expected_sh + 0.5f) {
                ++toolbar_quads;
                STRATUM_EXPECT_TRUE(x1 <= sx + sw + 0.5f);
            }
        }
        STRATUM_EXPECT_TRUE(toolbar_quads >= 20u);

        if (!dump_dir.empty() && png_tag) {
            STRATUM_EXPECT_TRUE(app.dump_png(dump_dir / std::format("editor_toolbar_{}.png", png_tag)).has_value());
            if (w == 1280u && h == 720u) {
                app.toggle_reactive_mask_preview();
                STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
                STRATUM_EXPECT_TRUE(app.dump_png(dump_dir / "editor_reactive_1280x720.png").has_value());
            }
        }

        app.shutdown();
    };

    verify_layout(1280u, 720u, /*expect_two_rows=*/true, "1280x720");
    verify_layout(960u, 600u, /*expect_two_rows=*/true, "960x600");
    verify_layout(1920u, 1080u, /*expect_two_rows=*/false, nullptr);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank1_editor_concurrent_first_save_conflict_and_merge) {
    TempDirGuard tmp("r1_ed_first_save");

    auto find_ent = [](const scene::SceneDocument& doc, std::string_view name) -> const scene::SceneEntity* {
        for (const auto& e : doc.entities) {
            if (e.name == name) return &e;
        }
        return nullptr;
    };

    // Part A: LiveSceneSync standalone concurrent first-save on initially nonexistent scene
    {
        const fs::path sync_scene = tmp.path / "sync_first_save.stscene";
        scene::SceneDocument empty_doc{};
        empty_doc.name = "EditorFirstSave";
        empty_doc.schema_version = scene::kCurrentSceneSchemaVersion;

        LiveSceneSync sync_a;
        LiveSceneSync sync_b;
        STRATUM_EXPECT_TRUE(sync_a.bind_new_file(sync_scene, empty_doc).has_value());
        STRATUM_EXPECT_TRUE(sync_b.bind_new_file(sync_scene, empty_doc).has_value());
        STRATUM_EXPECT_TRUE(sync_a.expect_disk_absent());
        STRATUM_EXPECT_TRUE(sync_b.expect_disk_absent());

        scene::SceneDocument doc_a = empty_doc;
        scene::SceneEntity arch{};
        arch.name = "Arch";
        arch.pos = Float3{1.0f, 2.0f, 0.0f};
        arch.mesh = "proc://cube";
        doc_a.entities.push_back(arch);

        scene::SceneDocument doc_b = empty_doc;
        scene::SceneEntity bridge{};
        bridge.name = "Bridge";
        bridge.pos = Float3{6.0f, 2.0f, 0.0f};
        bridge.mesh = "proc://sphere";
        doc_b.entities.push_back(bridge);

        STRATUM_EXPECT_TRUE(sync_a.save_cas(sync_scene, doc_a, false).has_value());
        STRATUM_EXPECT_EQ(sync_a.disk_base_state(), SyncDiskBaseState::KnownRevision);

        Status st_b = sync_b.save_cas(sync_scene, doc_b, false);
        STRATUM_EXPECT_FALSE(st_b.has_value());
        STRATUM_EXPECT_EQ(st_b.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(sync_b.has_conflict());
        STRATUM_EXPECT_EQ(sync_b.conflict_state().base_revision, std::string("<absent>"));
        STRATUM_EXPECT_TRUE(find_ent(sync_b.conflict_state().merged_doc, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(sync_b.conflict_state().merged_doc, "Bridge") != nullptr);

        // Disk still contains ONLY Arch!
        auto disk_only_arch = scene::load_stscene(sync_scene);
        STRATUM_EXPECT_TRUE(disk_only_arch.has_value());
        STRATUM_EXPECT_TRUE(find_ent(*disk_only_arch, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(*disk_only_arch, "Bridge") == nullptr);

        // Unbound sync (after sync_base_snapshot) saving to existing target preserves BOTH Arch & Bridge in conflict merged_doc!
        LiveSceneSync sync_unbound;
        sync_unbound.sync_base_snapshot(doc_b);
        STRATUM_EXPECT_EQ(sync_unbound.disk_base_state(), SyncDiskBaseState::Unbound);
        Status st_unbound = sync_unbound.save_cas(sync_scene, doc_b, false);
        STRATUM_EXPECT_FALSE(st_unbound.has_value());
        STRATUM_EXPECT_EQ(st_unbound.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(sync_unbound.has_conflict());
        STRATUM_EXPECT_TRUE(find_ent(sync_unbound.conflict_state().merged_doc, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(sync_unbound.conflict_state().merged_doc, "Bridge") != nullptr);

        // Cross-path save_cas (bound to other_scene with Foo, saving to sync_scene with Arch) preserves Foo + Bridge + Arch!
        const fs::path other_scene = tmp.path / "sync_other.stscene";
        scene::SceneDocument doc_foo = empty_doc;
        scene::SceneEntity foo{};
        foo.name = "Foo";
        foo.mesh = "proc://cube";
        doc_foo.entities.push_back(foo);
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            other_scene, doc_foo, scene::SceneWriteCondition::must_be_absent()).has_value());
        LiveSceneSync sync_cross;
        STRATUM_EXPECT_TRUE(sync_cross.bind_file(other_scene).has_value());
        scene::SceneDocument doc_foo_bridge = doc_foo;
        doc_foo_bridge.entities.push_back(bridge);
        Status st_cross = sync_cross.save_cas(sync_scene, doc_foo_bridge, false);
        STRATUM_EXPECT_FALSE(st_cross.has_value());
        STRATUM_EXPECT_EQ(st_cross.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(sync_cross.has_conflict());
        STRATUM_EXPECT_TRUE(find_ent(sync_cross.conflict_state().merged_doc, "Foo") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(sync_cross.conflict_state().merged_doc, "Bridge") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(sync_cross.conflict_state().merged_doc, "Arch") != nullptr);
    }

    // Part B: Two EditorApp instances opening the same nonexistent scene (allow_missing_scene=true)
    {
        const fs::path ed_scene = tmp.path / "editor_first_save.stscene";
        EditorApp app_a;
        EditorApp app_b;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.scene_path = ed_scene;
        cfg.allow_missing_scene = true;
        cfg.auto_save = false;
        cfg.poll_disk = false;

        STRATUM_EXPECT_TRUE(app_a.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app_b.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app_a.sync().expect_disk_absent());
        STRATUM_EXPECT_TRUE(app_b.sync().expect_disk_absent());

        scene::SceneEntity arch{};
        arch.name = "Arch";
        arch.pos = Float3{-3.0f, 1.0f, 0.0f};
        arch.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app_a.add_entity(arch).has_value());
        STRATUM_EXPECT_TRUE(app_a.save_scene(false).has_value());

        scene::SceneEntity bridge{};
        bridge.name = "Bridge";
        bridge.pos = Float3{4.0f, 1.0f, 0.0f};
        bridge.mesh = "proc://sphere";
        STRATUM_EXPECT_TRUE(app_b.add_entity(bridge).has_value());
        STRATUM_EXPECT_EQ(app_b.undo_stack().undo_count(), 1u);

        // Non-force save_scene in Editor B MUST fail with Conflict and preserve Arch on disk + Bridge & undo in memory!
        Status b_save = app_b.save_scene(false);
        STRATUM_EXPECT_FALSE(b_save.has_value());
        STRATUM_EXPECT_EQ(b_save.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_TRUE(app_b.has_sync_conflict());
        STRATUM_EXPECT_EQ(app_b.sync_conflict().base_revision, std::string("<absent>"));
        STRATUM_EXPECT_EQ(app_b.undo_stack().undo_count(), 1u);
        STRATUM_EXPECT_TRUE(find_ent(app_b.scene_doc(), "Bridge") != nullptr);

        auto disk_arch = scene::load_stscene(ed_scene);
        STRATUM_EXPECT_TRUE(disk_arch.has_value());
        STRATUM_EXPECT_TRUE(find_ent(*disk_arch, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(*disk_arch, "Bridge") == nullptr);

        // Resolving via ApplyMerged + save_scene(false) preserves BOTH Arch AND Bridge on disk!
        STRATUM_EXPECT_TRUE(app_b.resolve_conflict(ConflictResolution::ApplyMerged).has_value());
        STRATUM_EXPECT_TRUE(app_b.save_scene(false).has_value());
        auto disk_merged = scene::load_stscene(ed_scene);
        STRATUM_EXPECT_TRUE(disk_merged.has_value());
        STRATUM_EXPECT_TRUE(find_ent(*disk_merged, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(*disk_merged, "Bridge") != nullptr);

        app_a.shutdown();
        app_b.shutdown();
    }

    // Part C: EditorApp with auto_save=true rolls back add_entity + undo stack cleanly on first-save conflict!
    {
        const fs::path auto_scene = tmp.path / "editor_autosave_first_conflict.stscene";
        EditorApp app_a;
        EditorApp app_b;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.scene_path = auto_scene;
        cfg.allow_missing_scene = true;
        cfg.auto_save = true;
        cfg.poll_disk = false;

        STRATUM_EXPECT_TRUE(app_a.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app_b.init(cfg).has_value());

        scene::SceneEntity arch{};
        arch.name = "Arch";
        arch.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app_a.add_entity(arch).has_value());

        scene::SceneEntity bridge{};
        bridge.name = "Bridge";
        bridge.mesh = "proc://sphere";
        Status b_add = app_b.add_entity(bridge);
        STRATUM_EXPECT_FALSE(b_add.has_value());
        STRATUM_EXPECT_EQ(b_add.error().code, ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(app_b.undo_stack().undo_count(), 0u);
        STRATUM_EXPECT_TRUE(find_ent(app_b.scene_doc(), "Bridge") == nullptr);
        STRATUM_EXPECT_TRUE(app_b.sync().expect_disk_absent());

        auto disk_check = scene::load_stscene(auto_scene);
        STRATUM_EXPECT_TRUE(disk_check.has_value());
        STRATUM_EXPECT_TRUE(find_ent(*disk_check, "Arch") != nullptr);
        STRATUM_EXPECT_TRUE(find_ent(*disk_check, "Bridge") == nullptr);

        app_a.shutdown();
        app_b.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_editor_wal_recovery_undo_stack_merge_and_banner_ui) {
    struct NvmeScratchDir {
        fs::path path;
        explicit NvmeScratchDir(std::string_view pfx) {
            std::error_code ec;
            const fs::path base = fs::current_path(ec);
            path = (ec ? fs::path(".") : base) /
                   (std::string(".stratum_") + std::string(pfx) + "_" + std::to_string(stratum::core::os_pid()));
            fs::remove_all(path, ec);
            fs::create_directories(path, ec);
        }
        ~NvmeScratchDir() noexcept {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } tmp("editor_rank12_recovery");
    const fs::path scene_path = tmp.path / "citadel_rec.stscene";
    const fs::path rec_dir_live = tmp.path / "rec_live";
    const fs::path rec_dir_crash = tmp.path / "rec_crash";
    const fs::path rec_dir_div = tmp.path / "rec_div";

    write_text(scene_path, R"stscene(
scene "Rank12RecoveryDemo" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.12, 0.14, 0.18] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0] }
  light "Sun" { type: directional, dir: [-0.4, -1.0, -0.3] }
  entity "OriginPillar" {
    pos: [0, 1, 0]
    mesh: "proc://cube"
  }
}
)stscene");
    const std::string orig_disk = read_text(scene_path);

    auto copy_crash_store = [](const fs::path& src, const fs::path& dst) {
        std::error_code ec;
        fs::create_directories(dst, ec);
        for (const auto& entry : fs::directory_iterator(src, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            if (entry.path().filename() == "session.lock") continue;
            fs::copy_file(entry.path(), dst / entry.path().filename(),
                          fs::copy_options::overwrite_existing, ec);
        }
    };

    // 1. Live Editor session records WAL edits + Undo, snapshots crashed store before clean shutdown
    {
        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 600;
        cfg.scene_path = scene_path;
        cfg.recovery_dir = rec_dir_live;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        cfg.autosave_edit_threshold = 2u;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_FALSE(app.has_pending_recovery());

        scene::SceneEntity e1{};
        e1.name = "RecoveredStatue";
        e1.pos = Float3{2.5f, 1.0f, -1.5f};
        e1.mesh = "proc://sphere";
        STRATUM_EXPECT_TRUE(app.add_entity(e1).has_value());

        scene::SceneEntity e2{};
        e2.name = "RecoveredArch";
        e2.pos = Float3{-2.5f, 1.5f, 0.0f};
        e2.mesh = "proc://cylinder";
        STRATUM_EXPECT_TRUE(app.add_entity(e2).has_value());

        scene::SceneEntity e3{};
        e3.name = "UndoneLantern";
        e3.pos = Float3{0.0f, 3.0f, 2.0f};
        e3.mesh = "proc://cube";
        STRATUM_EXPECT_TRUE(app.add_entity(e3).has_value());
        STRATUM_EXPECT_TRUE(app.undo().has_value());

        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 2u);
        STRATUM_EXPECT_EQ(app.undo_stack().redo_count(), 1u);
        STRATUM_EXPECT_EQ(read_text(scene_path), orig_disk);
        STRATUM_EXPECT_TRUE(app.recovery_journal().autosave_count() >= 1u);

        copy_crash_store(rec_dir_live, rec_dir_crash);
        copy_crash_store(rec_dir_live, rec_dir_div);

        app.shutdown();
        LiveSceneSync::remove_autosave(scene_path);
    }

    // 2. Reopen in 960x600 AND 1280x720: render Recovery Banner cleanly under VVL+SyncVal,
    //    apply recovery restoring BOTH SceneDocument AND exact Undo/Redo stack!
    for (auto [w, h] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{960u, 600u}, {1280u, 720u}}}) {
        const fs::path run_dir = tmp.path / std::format("rec_run_{}x{}", w, h);
        copy_crash_store(rec_dir_crash, run_dir);

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = w;
        cfg.height = h;
        cfg.scene_path = scene_path;
        cfg.recovery_dir = run_dir;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.has_pending_recovery());
        const RecoveryStatus rst = app.recovery_status();
        STRATUM_EXPECT_TRUE(rst.unclean_shutdown);
        STRATUM_EXPECT_EQ(rst.undo_depth, 2u);
        STRATUM_EXPECT_EQ(rst.redo_depth, 1u);

        // Step frame to render interactive Recovery Banner UI cleanly (0 VVL/SyncVal errors!)
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        STRATUM_EXPECT_TRUE(app.ui().vertex_count() > 0u);

        // Apply recovery -> restores BOTH scene AND Undo/Redo stack while canonical .stscene stays untouched!
        STRATUM_EXPECT_TRUE(app.apply_recovery(false).has_value());
        STRATUM_EXPECT_FALSE(app.has_pending_recovery());
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredStatue"));
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredArch"));
        STRATUM_EXPECT_FALSE(app.entity_map().entities.contains("UndoneLantern"));
        STRATUM_EXPECT_EQ(app.undo_stack().undo_count(), 2u);
        STRATUM_EXPECT_EQ(app.undo_stack().redo_count(), 1u);
        STRATUM_EXPECT_EQ(read_text(scene_path), orig_disk);

        // Calling undo() right after recovery reverses "Add RecoveredArch"!
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_FALSE(app.entity_map().entities.contains("RecoveredArch"));
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredStatue"));
        // Redo x2 restores RecoveredArch AND UndoneLantern!
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("UndoneLantern"));
        STRATUM_EXPECT_EQ(read_text(scene_path), orig_disk);

        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        app.shutdown();
        LiveSceneSync::remove_autosave(scene_path);
    }

    // 3. External canonical scene edit while crashed -> refuses silent apply; merge_if_diverged=true preserves BOTH!
    {
        auto ext_doc = scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(ext_doc.has_value());
        scene::SceneEntity ext_ent{};
        ext_ent.name = "ExternalCitadelGate";
        ext_ent.pos = Float3{0.0f, 1.0f, -6.0f};
        ext_ent.mesh = "proc://cube";
        ext_doc->entities.push_back(ext_ent);
        STRATUM_EXPECT_TRUE(scene::save_stscene_atomic(
            scene_path, *ext_doc, scene::SceneWriteCondition::force_replace()).has_value());

        EditorApp app;
        EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 960;
        cfg.height = 600;
        cfg.scene_path = scene_path;
        cfg.recovery_dir = rec_dir_div;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        STRATUM_EXPECT_TRUE(app.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(app.has_pending_recovery());
        STRATUM_EXPECT_TRUE(app.recovery_status().external_revision_changed);
        STRATUM_EXPECT_TRUE(app.recovery_status().merge_clean);

        // Render divergent recovery banner at 960x600 cleanly
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        // Strict apply_recovery(false) MUST refuse silent overwrite
        Status strict_st = app.apply_recovery(false);
        STRATUM_EXPECT_FALSE(strict_st.has_value());
        STRATUM_EXPECT_EQ(strict_st.error().code, ErrorCode::Conflict);

        // 3-way merge apply_recovery(true) preserves ExternalCitadelGate + RecoveredStatue + RecoveredArch!
        STRATUM_EXPECT_TRUE(app.apply_recovery(true).has_value());
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("ExternalCitadelGate"));
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredStatue"));
        STRATUM_EXPECT_TRUE(app.entity_map().entities.contains("RecoveredArch"));
        STRATUM_EXPECT_TRUE(app.save_scene().has_value());
        app.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
