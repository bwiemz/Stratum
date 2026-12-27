#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/runtime/fixed_step_clock.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace stratum;
namespace fs = std::filesystem;

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        static std::atomic<uint64_t> counter{0u};
        path = core::os_temp_dir() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" +
                std::to_string(counter.fetch_add(1u)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

scene::SequenceDocument make_rich_sequence() {
    scene::SequenceDocument doc{};
    doc.name = "CitadelTestSeq";
    doc.version = scene::kCurrentSequenceSchemaVersion;
    doc.duration_sec = 2.0f;
    doc.loop = false;

    doc.camera_rail = {
        scene::CameraRailKey{0.0f, Float3{-10.0f, 6.0f, 12.0f}, Float3{0.0f, 1.0f, 0.0f}, 60.0f},
        scene::CameraRailKey{0.5f, Float3{-2.0f, 5.0f, 10.0f}, Float3{0.0f, 1.2f, 0.0f}, 54.0f},
        scene::CameraRailKey{1.0f, Float3{6.0f, 4.0f, 8.0f}, Float3{0.0f, 1.4f, 0.0f}, 48.0f},
        scene::CameraRailKey{1.5f, Float3{2.0f, 3.0f, 6.0f}, Float3{0.0f, 1.0f, 0.0f}, 50.0f},
    };
    doc.camera_cuts = {
        scene::CameraCutKey{1.5f, "CutCam"},
        scene::CameraCutKey{1.8f, "rail"},
    };

    scene::TransformTrack ttr{};
    ttr.target_entity = "Hero";
    ttr.keys = {
        scene::TransformKey{0.0f, Float3{0.0f, 0.0f, 0.0f}, Float3{0.0f, 0.0f, 0.0f},
                            Float3{1.0f, 1.0f, 1.0f}, true, scene::SequenceEasing::EaseInOutCubic},
        scene::TransformKey{1.0f, Float3{4.0f, 2.0f, -2.0f}, Float3{0.0f, 90.0f, 0.0f},
                            Float3{2.0f, 2.0f, 2.0f}, false, scene::SequenceEasing::Linear},
        scene::TransformKey{2.0f, Float3{8.0f, 0.0f, 0.0f}, Float3{0.0f, 180.0f, 0.0f},
                            Float3{1.0f, 1.0f, 1.0f}, true, scene::SequenceEasing::Step},
    };
    doc.transform_tracks.push_back(std::move(ttr));

    scene::MaterialTrack mtr{};
    mtr.target_entity = "Hero";
    mtr.keys = {
        scene::MaterialKey{0.0f, Float4{0.2f, 0.4f, 0.8f, 1.0f}, 0.0f, 0.8f, 0.1f, scene::SequenceEasing::EaseOutQuad},
        scene::MaterialKey{1.0f, Float4{1.0f, 0.6f, 0.2f, 0.5f}, 4.5f, 0.2f, 0.9f, scene::SequenceEasing::Smoothstep},
        scene::MaterialKey{2.0f, Float4{0.2f, 0.4f, 0.8f, 1.0f}, 0.0f, 0.8f, 0.1f, scene::SequenceEasing::Linear},
    };
    doc.material_tracks.push_back(std::move(mtr));

    scene::AnimCueKey ac1{};
    ac1.time_sec = 0.0f;
    ac1.target_entity = "Hero";
    ac1.state_name = "Patrol";
    ac1.param_name = "alert";
    ac1.param_value = 0.85f;
    ac1.has_param = true;
    doc.anim_cues.push_back(ac1);

    scene::AnimCueKey ac2{};
    ac2.time_sec = 1.0f;
    ac2.target_entity = "Hero";
    ac2.param_name = "salute";
    ac2.trigger_param = true;
    ac2.clip_index = 4u;
    ac2.has_clip = true;
    doc.anim_cues.push_back(ac2);

    scene::AudioCueKey auc{};
    auc.time_sec = 0.5f;
    auc.clip_uri = "proc://horn";
    auc.target_entity = "Hero";
    auc.pos = Float3{1.0f, 2.0f, 3.0f};
    auc.volume = 0.75f;
    auc.pitch = 1.1f;
    auc.min_distance = 1.5f;
    auc.max_distance = 40.0f;
    auc.spatial = true;
    doc.audio_cues.push_back(auc);

    scene::ParticleCueKey pc{};
    pc.time_sec = 1.25f;
    pc.target_entity = "BeaconVfx";
    pc.burst_count = 32u;
    pc.set_enabled = true;
    pc.enabled_value = true;
    doc.particle_cues.push_back(pc);

    doc.event_cues = {
        scene::EventCueKey{0.0f, "intro_begin", "start"},
        scene::EventCueKey{1.5f, "cut_to_hero", "focus"},
        scene::EventCueKey{2.0f, "intro_end", "done"},
    };
    return doc;
}

} // namespace

STRATUM_TEST(rank24_stseq_dsl_json_disk_roundtrip_and_hostile_validation) {
    TempDir tmp("seq_roundtrip");

    const scene::SequenceDocument orig = make_rich_sequence();
    STRATUM_EXPECT_TRUE(scene::validate_sequence(orig).has_value());

    // 1. DSL parse/format roundtrip (including full 32-bit float precision: 1/3, 12345.678f, etc.)
    const std::string dsl = scene::format_stseq(orig);
    auto parsed = scene::parse_stseq(dsl);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    STRATUM_EXPECT_TRUE(*parsed == orig);
    STRATUM_EXPECT_EQ(scene::compute_sequence_hash(*parsed), scene::compute_sequence_hash(orig));

    {
        scene::SequenceDocument prec = orig;
        prec.duration_sec = 1.0f / 3.0f;
        prec.camera_rail = {
            scene::CameraRailKey{0.0f, Float3{12345.678f, -0.00012345679f, 3.1415927f},
                                 Float3{-9876.543f, 1.0f / 7.0f, 2.7182817f}, 53.333332f},
            scene::CameraRailKey{std::nextafter(0.15f, 1.0f),
                                 Float3{std::nextafter(1.0f, 2.0f), std::numeric_limits<float>::min(), 1e-30f},
                                 Float3{std::nextafter(0.6f, 0.0f), 1.0f / 9.0f, -1.0f / 11.0f}, 49.123455f},
            scene::CameraRailKey{1.0f / 3.0f, Float3{0.1f, 0.2f, 0.3f},
                                 Float3{0.0f, 1.0f, 0.0f}, 45.678902f},
        };
        prec.camera_cuts.clear();
        prec.transform_tracks.clear();
        prec.material_tracks.clear();
        prec.anim_cues.clear();
        prec.audio_cues.clear();
        prec.particle_cues.clear();
        prec.event_cues.clear();
        const std::string prec_dsl = scene::format_stseq(prec);
        auto prec_parsed = scene::parse_stseq(prec_dsl);
        STRATUM_EXPECT_TRUE(prec_parsed.has_value());
        STRATUM_EXPECT_TRUE(*prec_parsed == prec);
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(prec_parsed->duration_sec),
                          std::bit_cast<uint32_t>(prec.duration_sec));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(prec_parsed->camera_rail[0].pos.x),
                          std::bit_cast<uint32_t>(prec.camera_rail[0].pos.x));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(prec_parsed->camera_rail[1].pos.x),
                          std::bit_cast<uint32_t>(prec.camera_rail[1].pos.x));
        STRATUM_EXPECT_EQ(std::bit_cast<uint32_t>(prec_parsed->camera_rail[1].pos.y),
                          std::bit_cast<uint32_t>(prec.camera_rail[1].pos.y));
        const fs::path prec_json_path = tmp.path / "prec.stseq.json";
        STRATUM_EXPECT_TRUE(scene::save_stseq(prec_json_path, prec).has_value());
        auto prec_json_loaded = scene::load_stseq(prec_json_path);
        STRATUM_EXPECT_TRUE(prec_json_loaded.has_value());
        STRATUM_EXPECT_TRUE(*prec_json_loaded == prec);
    }

    // 2. Lossless JSON roundtrip
    const scene::JsonValue jv = scene::sequence_to_json(orig);
    auto from_j = scene::sequence_from_json(jv);
    STRATUM_EXPECT_TRUE(from_j.has_value());
    STRATUM_EXPECT_TRUE(*from_j == orig);

    // 3. Atomic save & load (both .stseq DSL and .stseq.json)
    const fs::path dsl_path = tmp.path / "intro.stseq";
    const fs::path json_path = tmp.path / "intro.stseq.json";
    STRATUM_EXPECT_TRUE(scene::save_stseq(dsl_path, orig).has_value());
    STRATUM_EXPECT_TRUE(scene::save_stseq(json_path, orig).has_value());

    auto loaded_dsl = scene::load_stseq(dsl_path);
    auto loaded_json = scene::load_stseq(json_path);
    STRATUM_EXPECT_TRUE(loaded_dsl.has_value());
    STRATUM_EXPECT_TRUE(loaded_json.has_value());
    STRATUM_EXPECT_TRUE(*loaded_dsl == orig);
    STRATUM_EXPECT_TRUE(*loaded_json == orig);

    // 4. Dependency extraction (skips proc://, collects file audio URIs)
    scene::SequenceDocument with_deps = orig;
    with_deps.audio_cues.push_back(scene::AudioCueKey{1.75f, "../audio/fanfare.wav", "", {0, 0, 0}, 1.0f, 1.0f, 1.0f, 50.0f, true});
    const auto deps = scene::extract_sequence_dependencies(with_deps);
    STRATUM_EXPECT_EQ(deps.size(), 1u);
    STRATUM_EXPECT_EQ(deps[0], std::string("../audio/fanfare.wav"));

    // 5. Hostile & malformed validation guards (0 UB / 0 crashes)
    {
        scene::SequenceDocument bad = orig;
        bad.duration_sec = -1.0f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.duration_sec = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rail[1].time_sec = 0.8f;
        bad.camera_rail[2].time_sec = 0.4f; // non-monotonic!
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rail[0].time_sec = -0.1f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rail.back().time_sec = 2.5f; // exceeds duration!
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rail[0].fov_deg = 180.0f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rail[0].pos.x = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.material_tracks[0].keys[0].roughness = 1.5f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.event_cues[0].event_name.clear();
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.particle_cues[0].burst_count = 9999999u;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        STRATUM_EXPECT_FALSE(scene::parse_stseq("not_a_sequence {}").has_value());
        STRATUM_EXPECT_FALSE(scene::parse_stseq("sequence \"Bad\" { unknown_block: 1 }").has_value());
        STRATUM_EXPECT_FALSE(scene::parse_stseq("sequence \"Bad\" { duration: 1e400 }").has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank24_catmull_rom_coincident_safety_easings_and_tracks) {
    // 1. Centripetal Catmull-Rom passes cleanly through control points & handles coincident points NaN-safely
    const Float3 p0{-4.0f, 2.0f, 6.0f};
    const Float3 p1{0.0f, 3.0f, 5.0f};
    const Float3 p2{4.0f, 4.0f, 2.0f};
    const Float3 p3{8.0f, 2.0f, -2.0f};

    const Float3 start = scene::evaluate_centripetal_catmull_rom(p0, p1, p2, p3, 0.0f);
    const Float3 mid = scene::evaluate_centripetal_catmull_rom(p0, p1, p2, p3, 0.5f);
    const Float3 end = scene::evaluate_centripetal_catmull_rom(p0, p1, p2, p3, 1.0f);
    STRATUM_EXPECT_NEAR(start.x, p1.x, 1e-4f);
    STRATUM_EXPECT_NEAR(start.y, p1.y, 1e-4f);
    STRATUM_EXPECT_NEAR(end.x, p2.x, 1e-4f);
    STRATUM_EXPECT_NEAR(end.z, p2.z, 1e-4f);
    STRATUM_EXPECT_TRUE(std::isfinite(mid.x) && std::isfinite(mid.y) && std::isfinite(mid.z));
    STRATUM_EXPECT_TRUE(mid.x > p1.x && mid.x < p2.x);

    // Coincident control points (all identical + segment endpoints identical + NaN u) -> ZERO NaN!
    const Float3 c_all = scene::evaluate_centripetal_catmull_rom(p1, p1, p1, p1, 0.37f);
    STRATUM_EXPECT_NEAR(c_all.x, p1.x, 1e-5f);
    STRATUM_EXPECT_NEAR(c_all.y, p1.y, 1e-5f);
    STRATUM_EXPECT_NEAR(c_all.z, p1.z, 1e-5f);

    const Float3 c_seg = scene::evaluate_centripetal_catmull_rom(p0, p1, p1, p3, 0.5f);
    STRATUM_EXPECT_NEAR(c_seg.x, p1.x, 1e-5f);
    STRATUM_EXPECT_NEAR(c_seg.y, p1.y, 1e-5f);

    const Float3 c_nan = scene::evaluate_centripetal_catmull_rom(p0, p1, p2, p3, std::numeric_limits<float>::quiet_NaN());
    STRATUM_EXPECT_TRUE(std::isfinite(c_nan.x) && std::isfinite(c_nan.y) && std::isfinite(c_nan.z));

    // Coincident rail keys in evaluate_sequence_camera (stationary camera pan)
    scene::SequenceDocument pan_doc{};
    pan_doc.name = "StationaryPan";
    pan_doc.duration_sec = 1.0f;
    pan_doc.camera_rail = {
        scene::CameraRailKey{0.0f, Float3{0.0f, 3.0f, 8.0f}, Float3{-4.0f, 1.0f, 0.0f}, 60.0f},
        scene::CameraRailKey{1.0f, Float3{0.0f, 3.0f, 8.0f}, Float3{4.0f, 1.0f, 0.0f}, 45.0f},
    };
    const scene::EvaluatedCamera cam_mid = scene::evaluate_sequence_camera(pan_doc, 0.5f);
    STRATUM_EXPECT_EQ(cam_mid.mode, scene::EvaluatedCameraMode::Rail);
    STRATUM_EXPECT_NEAR(cam_mid.pos.x, 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(cam_mid.look_at.x, 0.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(cam_mid.fov_deg, 52.5f, 1e-4f);
    STRATUM_EXPECT_TRUE(std::isfinite(cam_mid.rotation.w));

    // Stationary-pos pan/zoom with coincident prefix (p0==p1) and coincident suffix (p2==p3):
    // look_at & fov MUST stay smooth and bounded (never blow up from pos's degenerate knot delta!).
    {
        scene::SequenceDocument hold_prefix{};
        hold_prefix.name = "HoldPrefixPanZoom";
        hold_prefix.duration_sec = 1.0f;
        hold_prefix.camera_rail = {
            scene::CameraRailKey{0.0f, Float3{0.0f, 3.0f, 8.0f}, Float3{-5.0f, 1.0f, 0.0f}, 60.0f},
            scene::CameraRailKey{0.5f, Float3{0.0f, 3.0f, 8.0f}, Float3{5.0f, 1.0f, 0.0f}, 45.0f},
            scene::CameraRailKey{1.0f, Float3{10.0f, 3.0f, 8.0f}, Float3{5.0f, 1.0f, 0.0f}, 45.0f},
        };
        const scene::EvaluatedCamera c = scene::evaluate_sequence_camera(hold_prefix, 0.75f);
        STRATUM_EXPECT_EQ(c.mode, scene::EvaluatedCameraMode::Rail);
        STRATUM_EXPECT_TRUE(c.pos.x >= -1.0f && c.pos.x <= 11.0f);
        STRATUM_EXPECT_NEAR(c.look_at.x, 5.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(c.fov_deg, 45.0f, 1e-4f);
    }
    {
        scene::SequenceDocument hold_suffix{};
        hold_suffix.name = "HoldSuffixPanZoom";
        hold_suffix.duration_sec = 1.0f;
        hold_suffix.camera_rail = {
            scene::CameraRailKey{0.0f, Float3{0.0f, 3.0f, 8.0f}, Float3{0.0f, 1.0f, 0.0f}, 50.0f},
            scene::CameraRailKey{0.5f, Float3{10.0f, 3.0f, 8.0f}, Float3{0.0f, 1.0f, 0.0f}, 50.0f},
            scene::CameraRailKey{1.0f, Float3{10.0f, 3.0f, 8.0f}, Float3{8.0f, 1.0f, 0.0f}, 35.0f},
        };
        const scene::EvaluatedCamera c = scene::evaluate_sequence_camera(hold_suffix, 0.25f);
        STRATUM_EXPECT_EQ(c.mode, scene::EvaluatedCameraMode::Rail);
        STRATUM_EXPECT_TRUE(c.pos.x >= -1.0f && c.pos.x <= 11.0f);
        STRATUM_EXPECT_NEAR(c.look_at.x, 0.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(c.fov_deg, 50.0f, 1e-4f);
    }
    // Also exercise Barry-Goldman directly when p0==p1 (or p2==p3) AND look_at & fov actively vary on the segment
    {
        scene::SequenceDocument active_pan_zoom{};
        active_pan_zoom.name = "StationaryPosActivePanZoom";
        active_pan_zoom.duration_sec = 1.5f;
        active_pan_zoom.camera_rail = {
            scene::CameraRailKey{0.0f, Float3{0.0f, 3.0f, 8.0f}, Float3{-5.0f, 1.0f, 0.0f}, 60.0f},
            scene::CameraRailKey{0.5f, Float3{0.0f, 3.0f, 8.0f}, Float3{0.0f, 1.0f, 0.0f}, 50.0f},
            scene::CameraRailKey{1.0f, Float3{10.0f, 3.0f, 8.0f}, Float3{5.0f, 1.0f, 0.0f}, 40.0f},
            scene::CameraRailKey{1.5f, Float3{10.0f, 3.0f, 8.0f}, Float3{10.0f, 1.0f, 0.0f}, 30.0f},
        };
        const scene::EvaluatedCamera c = scene::evaluate_sequence_camera(active_pan_zoom, 0.75f);
        STRATUM_EXPECT_EQ(c.mode, scene::EvaluatedCameraMode::Rail);
        STRATUM_EXPECT_TRUE(c.pos.x >= 0.0f && c.pos.x <= 10.0f);
        STRATUM_EXPECT_NEAR(c.look_at.x, 2.5f, 1e-3f);
        STRATUM_EXPECT_NEAR(c.fov_deg, 45.0f, 1e-3f);
    }

    // 2. All 6 easings verified
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::Step, 0.5f), 0.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::Step, 1.0f), 1.0f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::Linear, 0.25f), 0.25f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::EaseInQuad, 0.5f), 0.25f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::EaseOutQuad, 0.5f), 0.75f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::EaseInOutCubic, 0.5f), 0.5f, 1e-6f);
    STRATUM_EXPECT_NEAR(scene::evaluate_sequence_easing(scene::SequenceEasing::Smoothstep, 0.5f), 0.5f, 1e-6f);

    // 3. Transform SLERP + step visibility & Material evaluation
    const scene::SequenceDocument rich = make_rich_sequence();
    const auto tf_mid = scene::evaluate_transform_track(rich.transform_tracks[0], 0.5f);
    STRATUM_EXPECT_TRUE(tf_mid.has_value());
    STRATUM_EXPECT_NEAR(tf_mid->pos.x, 2.0f, 1e-4f);
    STRATUM_EXPECT_TRUE(tf_mid->visible);
    // At t=1.5 (between t=1.0 visible=false and t=2.0 visible=true), step visibility holds false
    const auto tf_hid = scene::evaluate_transform_track(rich.transform_tracks[0], 1.5f);
    STRATUM_EXPECT_TRUE(tf_hid.has_value());
    STRATUM_EXPECT_FALSE(tf_hid->visible);

    const auto mat_mid = scene::evaluate_material_track(rich.material_tracks[0], 0.5f);
    STRATUM_EXPECT_TRUE(mat_mid.has_value());
    // EaseOutQuad at 0.5 = 0.75 -> emissive = 0.75 * 4.5 = 3.375
    STRATUM_EXPECT_NEAR(mat_mid->emissive, 3.375f, 1e-4f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank24_sequence_player_cues_clock_camera_restore_and_loop) {
    ecs::World world;
    scene::EntityMap emap;

    const ecs::Entity main_cam = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("MainCamera"); world.add_component(main_cam, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 4.2f, 11.5f};
        tf.rotation = scene::sequence_look_at_rotation(tf.position, Float3{0.0f, 1.4f, -1.0f});
        world.add_component(main_cam, tf);
        ecs::CameraComponent cc{}; cc.fov_y_deg = 56.0f; cc.near_z = 0.1f; cc.far_z = 260.0f; cc.primary = true;
        world.add_component(main_cam, cc);
        emap.cameras["MainCamera"] = main_cam;
    }
    const ecs::Entity cut_cam = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("CutCam"); world.add_component(cut_cam, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{2.5f, 2.0f, 4.0f};
        tf.rotation = scene::sequence_look_at_rotation(tf.position, Float3{0.0f, 1.0f, 0.0f});
        world.add_component(cut_cam, tf);
        ecs::CameraComponent cc{}; cc.fov_y_deg = 42.0f; cc.near_z = 0.1f; cc.far_z = 200.0f; cc.primary = false;
        world.add_component(cut_cam, cc);
        emap.cameras["CutCam"] = cut_cam;
    }
    const ecs::Entity hero = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("Hero"); world.add_component(hero, nc);
        world.add_component(hero, ecs::TransformComponent{});
        world.add_component(hero, ecs::MeshRendererComponent{});
        world.add_component(hero, ecs::MaterialComponent{});
        emap.entities["Hero"] = hero;
    }
    const ecs::Entity vfx = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("BeaconVfx"); world.add_component(vfx, nc);
        world.add_component(vfx, ecs::TransformComponent{});
        emap.entities["BeaconVfx"] = vfx;
    }

    const Float3 orig_cam_pos = world.get<ecs::TransformComponent>(main_cam)->position;
    const Quat orig_cam_rot = world.get<ecs::TransformComponent>(main_cam)->rotation;
    const float orig_cam_fov = world.get<ecs::CameraComponent>(main_cam)->fov_y_deg;

    runtime::SequencePlayer player;
    uint32_t anim_hits = 0u;
    uint32_t audio_hits = 0u;
    uint32_t particle_hits = 0u;
    std::vector<std::string> events;

    runtime::SequenceCueCallbacks cbs{};
    cbs.on_anim_cue = [&](const scene::AnimCueKey&, ecs::Entity tgt) {
        STRATUM_EXPECT_EQ(tgt, hero);
        ++anim_hits;
    };
    cbs.on_audio_cue = [&](const scene::AudioCueKey&, ecs::Entity tgt, Vec3) {
        STRATUM_EXPECT_EQ(tgt, hero);
        ++audio_hits;
    };
    cbs.on_particle_cue = [&](const scene::ParticleCueKey& c, ecs::Entity tgt) {
        STRATUM_EXPECT_EQ(tgt, vfx);
        STRATUM_EXPECT_EQ(c.burst_count, 32u);
        ++particle_hits;
    };
    cbs.on_event_cue = [&](const scene::EventCueKey& c) {
        events.push_back(c.event_name);
    };
    player.set_callbacks(std::move(cbs));

    STRATUM_EXPECT_TRUE(player.load(make_rich_sequence(), "sequences/test.stseq").has_value());
    STRATUM_EXPECT_TRUE(player.play(world, emap, true).has_value());

    // t == 0 cues fire ONCE at play()
    STRATUM_EXPECT_EQ(anim_hits, 1u);
    STRATUM_EXPECT_EQ(events.size(), 1u);
    STRATUM_EXPECT_EQ(events[0], std::string("intro_begin"));
    STRATUM_EXPECT_TRUE(player.camera_overridden());
    STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(main_cam)->position.x, -10.0f, 1e-4f);

    // Pause blocks stepping; SimulationClock pause also blocks stepping
    player.pause();
    player.step(0.25f, world, emap, false, 1.0f);
    STRATUM_EXPECT_NEAR(player.time_sec(), 0.0f, 1e-6f);
    player.resume();
    player.step(0.25f, world, emap, /*clock_paused=*/true, 1.0f);
    STRATUM_EXPECT_NEAR(player.time_sec(), 0.0f, 1e-6f);

    // Step with clock time_scale = 2.0 -> 0.25s * 2.0 = 0.50s (fires audio cue at 0.5s, never double-fires t=0!)
    player.step(0.25f, world, emap, false, 2.0f);
    STRATUM_EXPECT_NEAR(player.time_sec(), 0.5f, 1e-5f);
    STRATUM_EXPECT_EQ(anim_hits, 1u);
    STRATUM_EXPECT_EQ(audio_hits, 1u);
    STRATUM_EXPECT_EQ(events.size(), 1u);

    // Step to t=1.55s -> crosses anim cue (1.0), particle cue (1.25), event cue (1.5), and camera cut to CutCam!
    player.step(1.05f, world, emap, false, 1.0f);
    STRATUM_EXPECT_EQ(anim_hits, 2u);
    STRATUM_EXPECT_EQ(particle_hits, 1u);
    STRATUM_EXPECT_EQ(events.size(), 2u);
    STRATUM_EXPECT_EQ(events[1], std::string("cut_to_hero"));
    STRATUM_EXPECT_TRUE(world.get<ecs::CameraComponent>(cut_cam)->primary);
    STRATUM_EXPECT_FALSE(world.get<ecs::CameraComponent>(main_cam)->primary);

    // Step to t=1.85s -> cut back to "rail" restores MainCamera as primary rail camera!
    player.step(0.30f, world, emap, false, 1.0f);
    STRATUM_EXPECT_TRUE(world.get<ecs::CameraComponent>(main_cam)->primary);
    STRATUM_EXPECT_FALSE(world.get<ecs::CameraComponent>(cut_cam)->primary);

    // Step past duration (2.0s) -> fires intro_end cue, stops, and EXACTLY restores MainCamera!
    player.step(0.25f, world, emap, false, 1.0f);
    STRATUM_EXPECT_FALSE(player.is_playing());
    STRATUM_EXPECT_FALSE(player.camera_overridden());
    STRATUM_EXPECT_TRUE(player.camera_restored());
    STRATUM_EXPECT_EQ(events.size(), 3u);
    STRATUM_EXPECT_EQ(events[2], std::string("intro_end"));
    STRATUM_EXPECT_EQ(player.cues_fired_total(), 7u);

    const auto* rest_tf = world.get<ecs::TransformComponent>(main_cam);
    const auto* rest_cc = world.get<ecs::CameraComponent>(main_cam);
    STRATUM_EXPECT_TRUE(rest_cc->primary);
    STRATUM_EXPECT_FALSE(world.get<ecs::CameraComponent>(cut_cam)->primary);
    STRATUM_EXPECT_NEAR(rest_tf->position.x, orig_cam_pos.x, 1e-6f);
    STRATUM_EXPECT_NEAR(rest_tf->position.y, orig_cam_pos.y, 1e-6f);
    STRATUM_EXPECT_NEAR(rest_tf->position.z, orig_cam_pos.z, 1e-6f);
    STRATUM_EXPECT_NEAR(rest_tf->rotation.w, orig_cam_rot.w, 1e-6f);
    STRATUM_EXPECT_NEAR(rest_cc->fov_y_deg, orig_cam_fov, 1e-6f);

    // Looping playback + wrap cue firing + Stop camera restoration
    events.clear();
    player.set_loop(true);
    player.set_playback_rate(2.0f);
    STRATUM_EXPECT_TRUE(player.play(world, emap, true).has_value());
    STRATUM_EXPECT_EQ(events.size(), 1u); // intro_begin at t=0
    // dt=1.25s * rate 2.0 = 2.50s -> wraps 2.0s once to t=0.5s, firing cut_to_hero (1.5), intro_end (2.0), and intro_begin (0.0 on wrap)!
    player.step(1.25f, world, emap, false, 1.0f);
    STRATUM_EXPECT_TRUE(player.is_playing());
    STRATUM_EXPECT_NEAR(player.time_sec(), 0.5f, 1e-4f);
    STRATUM_EXPECT_EQ(events.size(), 4u);
    STRATUM_EXPECT_EQ(events[3], std::string("intro_begin"));

    player.stop(world);
    STRATUM_EXPECT_FALSE(player.is_playing());
    STRATUM_EXPECT_FALSE(player.camera_overridden());
    STRATUM_EXPECT_TRUE(player.camera_restored());
    STRATUM_EXPECT_NEAR(world.get<ecs::TransformComponent>(main_cam)->position.z, orig_cam_pos.z, 1e-6f);

    // Zero-camera world creates & destroys owned rail camera cleanly with 0 leaked entities
    {
        ecs::World empty_world;
        scene::EntityMap empty_map;
        runtime::SequencePlayer ep;
        STRATUM_EXPECT_TRUE(ep.load(make_rich_sequence(), "empty.stseq").has_value());
        STRATUM_EXPECT_TRUE(ep.play(empty_world, empty_map, true).has_value());
        STRATUM_EXPECT_EQ(empty_world.alive_count(), 1u);
        ep.stop(empty_world);
        STRATUM_EXPECT_EQ(empty_world.alive_count(), 0u);
    }

    world.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank24_save_game_assets_packaging_undo_and_mcp_inspect) {
    TempDir tmp("seq_integration_cpu");

    // 1. AssetDatabase recognizes AssetType::Sequence for .stseq
    STRATUM_EXPECT_EQ(assets::asset_type_to_string(assets::AssetType::Sequence), std::string_view("sequence"));
    STRATUM_EXPECT_EQ(assets::parse_asset_type("sequence"), assets::AssetType::Sequence);
    STRATUM_EXPECT_EQ(assets::infer_asset_type_from_path("sequences/citadel_intro.stseq"), assets::AssetType::Sequence);

    const fs::path src_dir = tmp.path / "project";
    const fs::path seq_file = src_dir / "sequences" / "intro.stseq";
    const fs::path audio_file = src_dir / "audio" / "fanfare.wav";
    const fs::path scene_file = src_dir / "scenes" / "level.stscene";
    {
        std::error_code aec;
        fs::create_directories(audio_file.parent_path(), aec);
        std::ofstream wav_ofs(audio_file, std::ios::binary | std::ios::trunc);
        wav_ofs << "RIFF";
    }
    scene::SequenceDocument seq_with_wav = make_rich_sequence();
    seq_with_wav.audio_cues.push_back(scene::AudioCueKey{
        1.75f, "../audio/fanfare.wav", "", Float3{0.0f, 1.0f, 0.0f}, 0.8f, 1.0f, 1.0f, 40.0f, true
    });
    STRATUM_EXPECT_TRUE(scene::save_stseq(seq_file, seq_with_wav).has_value());

    // 2. SceneSettings::intro_sequence DSL/JSON roundtrip & AssetDatabase dependency discovery
    auto sdoc_res = scene::SceneBuilder("SeqPackTest")
        .camera("MainCamera", {0.0f, 4.0f, 10.0f}, {0.0f, 1.0f, 0.0f}, 56.0f, 0.1f, 200.0f, true)
        .camera("CutCam", {2.0f, 2.0f, 4.0f}, {0.0f, 1.0f, 0.0f}, 42.0f, 0.1f, 200.0f, false)
        .light("Sun", {-0.4f, -1.0f, -0.3f}, {1.0f, 1.0f, 1.0f}, 3.0f)
        .entity("Hero").pos(0.0f, 1.0f, 0.0f).mesh("proc://cube").pbr({0.5f, 0.5f, 0.8f}, 0.4f, 0.1f)
        .build();
    STRATUM_EXPECT_TRUE(sdoc_res.has_value());
    scene::SceneDocument sdoc = std::move(*sdoc_res);
    sdoc.settings.intro_sequence = "../sequences/intro.stseq";
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_file, sdoc).has_value());

    {
        assets::AssetDatabase db;
        STRATUM_EXPECT_TRUE(db.scan(src_dir, true).has_value());
        const assets::AssetRecord* seq_rec = db.find_by_path(seq_file);
        const assets::AssetRecord* wav_rec = db.find_by_path(audio_file);
        const assets::AssetRecord* scn_rec = db.find_by_path(scene_file);
        STRATUM_EXPECT_TRUE(seq_rec != nullptr && wav_rec != nullptr && scn_rec != nullptr);
        if (seq_rec && wav_rec && scn_rec) {
            STRATUM_EXPECT_EQ(seq_rec->type, assets::AssetType::Sequence);
            const auto seq_deps = db.dependencies_of(seq_rec->uuid, false);
            STRATUM_EXPECT_EQ(seq_deps.size(), 1u);
            STRATUM_EXPECT_EQ(seq_deps[0], wav_rec->uuid);
            const auto scn_deps = db.dependencies_of(scn_rec->uuid, false);
            STRATUM_EXPECT_EQ(scn_deps.size(), 1u);
            STRATUM_EXPECT_EQ(scn_deps[0], seq_rec->uuid);
            // Transitive scene dependencies reach both .stseq and .wav!
            const auto scn_trans = db.dependencies_of(scn_rec->uuid, true);
            STRATUM_EXPECT_EQ(scn_trans.size(), 2u);

            // Verify AssetCooker invalidates AssetType::Sequence cook key when its audio dependency changes
            const fs::path cook_cache = tmp.path / "seq_cook_cache";
            assets::AssetCooker cooker;
            assets::CookOptions copts{};
            copts.cache_dir = cook_cache;
            auto cook1 = cooker.cook_scene(db, scn_rec->uuid, copts);
            STRATUM_EXPECT_TRUE(cook1.has_value());
            uint64_t seq_cook_key_1 = 0ULL;
            if (cook1) {
                STRATUM_EXPECT_EQ(cook1->entries.size(), 2u);
                for (const auto& ce : cook1->entries) {
                    if (ce.uuid == seq_rec->uuid) {
                        seq_cook_key_1 = ce.cook_key;
                        STRATUM_EXPECT_FALSE(ce.was_cached);
                    }
                }
            }
            STRATUM_EXPECT_TRUE(seq_cook_key_1 != 0ULL);

            // Second cook with unchanged files serves sequence from cache
            auto cook2 = cooker.cook_scene(db, scn_rec->uuid, copts);
            STRATUM_EXPECT_TRUE(cook2.has_value());
            if (cook2) {
                for (const auto& ce : cook2->entries) {
                    if (ce.uuid == seq_rec->uuid) {
                        STRATUM_EXPECT_EQ(ce.cook_key, seq_cook_key_1);
                        STRATUM_EXPECT_TRUE(ce.was_cached);
                    }
                }
            }

            // Modify fanfare.wav -> re-scan & re-cook -> intro.stseq cook_key MUST invalidate!
            {
                std::ofstream wav_ofs(audio_file, std::ios::binary | std::ios::trunc);
                wav_ofs << "RIFF_UPDATED";
            }
            STRATUM_EXPECT_TRUE(db.scan(src_dir, true).has_value());
            const assets::AssetRecord* seq_rec2 = db.find_by_path(seq_file);
            const assets::AssetRecord* scn_rec2 = db.find_by_path(scene_file);
            STRATUM_EXPECT_TRUE(seq_rec2 != nullptr && scn_rec2 != nullptr);
            auto cook3 = cooker.cook_scene(db, scn_rec2->uuid, copts);
            STRATUM_EXPECT_TRUE(cook3.has_value());
            if (cook3 && seq_rec2) {
                for (const auto& ce : cook3->entries) {
                    if (ce.uuid == seq_rec2->uuid) {
                        STRATUM_EXPECT_TRUE(ce.cook_key != seq_cook_key_1);
                        STRATUM_EXPECT_FALSE(ce.was_cached);
                    }
                }
            }
        }
    }

    const auto reloaded_sdoc = scene::load_stscene(scene_file);
    STRATUM_EXPECT_TRUE(reloaded_sdoc.has_value());
    STRATUM_EXPECT_EQ(reloaded_sdoc->settings.intro_sequence, std::string("../sequences/intro.stseq"));
    const auto sdoc_from_j = scene::scene_from_json(scene::scene_to_json(*reloaded_sdoc));
    STRATUM_EXPECT_TRUE(sdoc_from_j.has_value());
    STRATUM_EXPECT_EQ(sdoc_from_j->settings.intro_sequence, std::string("../sequences/intro.stseq"));

    const fs::path dist_dir = tmp.path / "dist";
    const fs::path moved_dir = tmp.path / "moved_bundle";
    cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "cache";
    STRATUM_EXPECT_TRUE(cli::cmd_build(scene_file, bopts).has_value());

    std::error_code ec;
    fs::rename(dist_dir, moved_dir, ec);
    STRATUM_EXPECT_FALSE(ec);
    fs::remove_all(src_dir, ec); // Delete original source to prove 100% relocatability!

    auto packed_scene = scene::load_stscene(moved_dir / "main.stscene");
    STRATUM_EXPECT_TRUE(packed_scene.has_value());
    STRATUM_EXPECT_TRUE(packed_scene->settings.intro_sequence.starts_with("assets/intro_"));
    STRATUM_EXPECT_TRUE(packed_scene->settings.intro_sequence.ends_with(".stseq"));
    auto packed_seq = scene::load_stseq(moved_dir / packed_scene->settings.intro_sequence);
    STRATUM_EXPECT_TRUE(packed_seq.has_value());
    STRATUM_EXPECT_EQ(packed_seq->audio_cues.size(), 2u);
    STRATUM_EXPECT_TRUE(packed_seq->audio_cues[1].clip_uri.starts_with("fanfare_"));
    STRATUM_EXPECT_TRUE(packed_seq->audio_cues[1].clip_uri.ends_with(".wav"));
    STRATUM_EXPECT_TRUE(fs::exists(moved_dir / "assets" / packed_seq->audio_cues[1].clip_uri));

    // 3. Rank 19 Save-Game Binary & JSON mid-sequence roundtrip (identical canonical checksum!)
    {
        ecs::World w;
        scene::EntityMap em;
        const ecs::Entity cam = w.create_entity();
        ecs::NameComponent nc{}; nc.set_name("MainCamera"); w.add_component(cam, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 4.0f, 10.0f};
        tf.rotation = scene::sequence_look_at_rotation(tf.position, Float3{0.0f, 1.0f, 0.0f});
        w.add_component(cam, tf);
        ecs::CameraComponent cc{}; cc.fov_y_deg = 56.0f; cc.primary = true;
        w.add_component(cam, cc);
        em.cameras["MainCamera"] = cam;

        runtime::SequencePlayer sp;
        STRATUM_EXPECT_TRUE(sp.load(make_rich_sequence(), packed_scene->settings.intro_sequence).has_value());
        STRATUM_EXPECT_TRUE(sp.play(w, em, true).has_value());
        sp.step(0.75f, w, em, false, 1.0f);
        const uint64_t saved_player_hash = sp.compute_state_hash();
        const Float3 saved_cam_pos = w.get<ecs::TransformComponent>(cam)->position;

        scene::SaveCaptureContext sctx{};
        sctx.scene_uri = "main.stscene";
        sctx.sim_time = 0.75;
        sctx.fixed_tick = 45u;
        sctx.active_sequence = sp.capture_save_state();
        STRATUM_EXPECT_TRUE(sctx.active_sequence.has_value());

        auto captured = scene::capture_save_state(w, sctx);
        STRATUM_EXPECT_TRUE(captured.has_value());

        scene::SaveHeader bin_hdr{};
        auto bin_bytes = scene::serialize_save_binary(*captured, &bin_hdr);
        STRATUM_EXPECT_TRUE(bin_bytes.has_value());

        scene::SaveHeader json_hdr{};
        auto json_txt = scene::serialize_save_json(*captured, 2, &json_hdr);
        STRATUM_EXPECT_TRUE(json_txt.has_value());
        STRATUM_EXPECT_EQ(bin_hdr.checksum_fnv1a64, json_hdr.checksum_fnv1a64);
        STRATUM_EXPECT_EQ(bin_hdr.payload_bytes, json_hdr.payload_bytes);

        auto dec_bin = scene::deserialize_save_binary(*bin_bytes);
        auto dec_json = scene::deserialize_save_json(*json_txt);
        STRATUM_EXPECT_TRUE(dec_bin.has_value());
        STRATUM_EXPECT_TRUE(dec_json.has_value());
        STRATUM_EXPECT_TRUE(dec_bin->meta.active_sequence.has_value());
        STRATUM_EXPECT_TRUE(dec_bin->meta.active_sequence == dec_json->meta.active_sequence);

        // Mutate player past completion, then restore from binary save and verify exact restoration!
        sp.step(2.0f, w, em, false, 1.0f);
        STRATUM_EXPECT_FALSE(sp.is_playing());
        STRATUM_EXPECT_TRUE(sp.camera_restored());

        STRATUM_EXPECT_TRUE(sp.restore_save_state(*dec_bin->meta.active_sequence, make_rich_sequence(), w, em).has_value());
        STRATUM_EXPECT_EQ(sp.compute_state_hash(), saved_player_hash);
        STRATUM_EXPECT_NEAR(w.get<ecs::TransformComponent>(cam)->position.x, saved_cam_pos.x, 1e-5f);
        STRATUM_EXPECT_NEAR(w.get<ecs::TransformComponent>(cam)->position.z, saved_cam_pos.z, 1e-5f);

        // Finish sequence after reload -> original camera [0, 4, 10] restored cleanly!
        sp.step(2.0f, w, em, false, 1.0f);
        STRATUM_EXPECT_FALSE(sp.is_playing());
        STRATUM_EXPECT_TRUE(sp.camera_restored());
        STRATUM_EXPECT_NEAR(w.get<ecs::TransformComponent>(cam)->position.x, 0.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(w.get<ecs::TransformComponent>(cam)->position.y, 4.0f, 1e-5f);
        STRATUM_EXPECT_NEAR(w.get<ecs::TransformComponent>(cam)->position.z, 10.0f, 1e-5f);

        // 4. Rank 10 MCP runtime.inspect exposes active sequence state
        mcp::AuthoringSession mcp_sess;
        mcp::AuthoringSessionConfig mcfg{};
        mcfg.project_dir = moved_dir;
        mcfg.headless = true;
        STRATUM_EXPECT_TRUE(mcp_sess.init(mcfg).has_value());
        STRATUM_EXPECT_TRUE(mcp_sess.load_scene(moved_dir / "main.stscene").has_value());
        STRATUM_EXPECT_TRUE(sp.play(w, em, true).has_value());
        sp.step(0.25f, w, em, false, 1.0f);
        mcp_sess.set_sequence_player(&sp);

        auto insp = mcp_sess.call_tool("runtime.inspect", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(insp.has_value());
        const scene::JsonValue* jseq = insp->find("sequence");
        STRATUM_EXPECT_TRUE(jseq != nullptr && jseq->is_object());
        if (jseq) {
            STRATUM_EXPECT_TRUE(jseq->find("loaded")->bool_val);
            STRATUM_EXPECT_TRUE(jseq->find("active")->bool_val);
            STRATUM_EXPECT_EQ(jseq->find("name")->string_val, std::string("CitadelTestSeq"));
            STRATUM_EXPECT_NEAR(static_cast<float>(jseq->find("time_sec")->number_val), 0.25f, 1e-4f);
            STRATUM_EXPECT_TRUE(jseq->find("camera_overridden")->bool_val);
        }
        mcp_sess.set_sequence_player(nullptr);
        mcp_sess.shutdown();
        w.clear();
    }

    // 5. Pure-CPU ModifySequenceCommand Undo / Redo / Merge coalescing & validation guard
    {
        scene::SequenceDocument seq = make_rich_sequence();
        const scene::SequenceDocument initial = seq;
        editor::UndoStack stack;
        editor::EditorCommandContext ctx{};
        uint32_t apply_calls = 0u;

        scene::SequenceDocument edit1 = seq;
        edit1.event_cues.push_back(scene::EventCueKey{2.0f, "added_marker", "v1"});
        const uint64_t tok = stack.begin_merge_group();
        auto c1 = std::make_unique<editor::ModifySequenceCommand>(
            &seq, seq, edit1, "Add Marker", tok,
            [&](const scene::SequenceDocument&) -> Status { ++apply_calls; return {}; });
        STRATUM_EXPECT_TRUE(stack.execute_and_push(std::move(c1), ctx).has_value());
        STRATUM_EXPECT_EQ(seq.event_cues.size(), 4u);

        scene::SequenceDocument edit2 = seq;
        edit2.event_cues.back().payload = "v2_coalesced";
        auto c2 = std::make_unique<editor::ModifySequenceCommand>(
            &seq, seq, edit2, "Update Marker", tok,
            [&](const scene::SequenceDocument&) -> Status { ++apply_calls; return {}; });
        STRATUM_EXPECT_TRUE(stack.execute_and_push(std::move(c2), ctx).has_value());
        stack.end_merge_group();
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u); // Coalesced into 1 Undo entry!
        STRATUM_EXPECT_EQ(seq.event_cues.back().payload, std::string("v2_coalesced"));

        // Invalid edit rejected without mutating target
        scene::SequenceDocument bad = seq;
        bad.duration_sec = -5.0f;
        auto cbad = std::make_unique<editor::ModifySequenceCommand>(&seq, seq, bad, "Invalid");
        STRATUM_EXPECT_FALSE(stack.execute_and_push(std::move(cbad), ctx).has_value());
        STRATUM_EXPECT_EQ(seq.event_cues.back().payload, std::string("v2_coalesced"));

        // Undo reverts both coalesced edits back to initial, Redo restores v2_coalesced
        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_TRUE(seq == initial);
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_EQ(seq.event_cues.back().payload, std::string("v2_coalesced"));
        STRATUM_EXPECT_TRUE(apply_calls >= 4u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank32_sequence_player_drives_atmosphere_and_clouds_live) {
    ecs::World world;
    scene::EntityMap emap;

    const ecs::Entity sky = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("CitadelSky"); world.add_component(sky, nc);
        world.add_component(sky, ecs::TransformComponent{});
        world.add_component(sky, ecs::AtmosphereComponent{});
        world.add_component(sky, ecs::VolumetricCloudComponent{});
        emap.entities["CitadelSky"] = sky;
    }
    const ecs::Entity sun = world.create_entity();
    {
        ecs::NameComponent nc{}; nc.set_name("Sun"); world.add_component(sun, nc);
        world.add_component(sun, ecs::DirectionalLightComponent{});
        emap.lights["Sun"] = sun;
    }

    const char* seq_src = R"(
sequence "DayNightArc" {
  version: 1
  duration: 10.0
  atmosphere_track "CitadelSky" {
    key { time: 0.0, sun_elevation: 6.0, sun_azimuth: 20.0, cloud_coverage: 0.30, cloud_wind: [10, 0, 5], aerial_perspective: 1.0, easing: linear }
    key { time: 10.0, sun_elevation: 56.0, sun_azimuth: 80.0, cloud_coverage: 0.90, cloud_wind: [30, 0, 15], aerial_perspective: 1.6, easing: linear }
  }
}
)";
    auto parsed = scene::parse_stseq(seq_src);
    STRATUM_EXPECT_TRUE(parsed.has_value());

    runtime::SequencePlayer player;
    STRATUM_EXPECT_TRUE(player.load(*parsed).has_value());
    STRATUM_EXPECT_TRUE(player.play(world, emap).has_value());
    STRATUM_EXPECT_TRUE(player.seek(5.0f, world, emap).has_value());

    const auto* ac = world.get<ecs::AtmosphereComponent>(sky);
    const auto* vc = world.get<ecs::VolumetricCloudComponent>(sky);
    const auto* dl = world.get<ecs::DirectionalLightComponent>(sun);
    STRATUM_EXPECT_TRUE(ac != nullptr && vc != nullptr && dl != nullptr);
    STRATUM_EXPECT_NEAR(ac->sun_elevation_deg, 31.0f, 1e-2f);
    STRATUM_EXPECT_NEAR(ac->sun_azimuth_deg, 50.0f, 1e-2f);
    STRATUM_EXPECT_NEAR(vc->coverage, 0.60f, 1e-2f);
    STRATUM_EXPECT_NEAR(vc->wind_velocity.x, 20.0f, 1e-2f);
    STRATUM_EXPECT_NEAR(ac->aerial_perspective_strength, 1.30f, 1e-2f);
    // Directional light Y component matches -sin(31 deg)
    STRATUM_EXPECT_NEAR(dl->direction.y, -std::sin(31.0f * 3.14159265f / 180.0f), 1e-2f);

    player.stop(world);
    world.clear();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected in test_sequence: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
