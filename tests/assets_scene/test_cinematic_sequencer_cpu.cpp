#include "stratum/assets/texture.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/editor/timeline_ui.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/runtime/sequence_exporter.hpp"
#include "stratum/runtime/sequence_player.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_builder.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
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
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_TEST_BINARY_DIR)
        const fs::path base(STRATUM_TEST_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / (std::string("tmp_") + prefix + "_" + std::to_string(core::os_pid()) +
                       "_" + std::to_string(seq.fetch_add(1u, std::memory_order_relaxed)));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

scene::SequenceDocument make_full_v2_sequence() {
    scene::SequenceDocument doc{};
    doc.name = "Rank12FullV2Test";
    doc.version = scene::kCurrentSequenceSchemaVersion;
    doc.duration_sec = 2.0f;
    doc.loop = false;

    // 1. CameraRigTrack (Crane + Look-At Entity + Dutch Roll + Seeded Handheld Shake + Hermite/Bezier)
    {
        scene::CameraRigKey k0{};
        k0.time_sec = 0.0f;
        k0.mode = scene::CameraRigMode::Crane;
        k0.crane_pivot = Float3{0.0f, 1.5f, 0.0f};
        k0.crane_arm_length = 8.0f;
        k0.crane_pitch_deg = 18.0f;
        k0.crane_yaw_deg = -40.0f;
        k0.crane_roll_deg = 0.0f;
        k0.fov_deg = 58.0f;
        k0.roll_deg = -4.0f;
        k0.look_at_entity = "HeroTarget";
        k0.look_at_offset = Float3{0.0f, 0.5f, 0.0f};
        k0.shake_amplitude = 0.06f;
        k0.shake_frequency = 2.5f;
        k0.shake_seed = 4242u;
        k0.curve_mode = scene::CurveInterpMode::Hermite;
        k0.tangent = scene::KeyTangent{scene::TangentMode::ClampedAuto, 0.0f, 0.0f, 1.0f / 3.0f, 1.0f / 3.0f};

        scene::CameraRigKey k1 = k0;
        k1.time_sec = 1.0f;
        k1.crane_arm_length = 5.5f;
        k1.crane_pitch_deg = 12.0f;
        k1.crane_yaw_deg = 25.0f;
        k1.fov_deg = 46.0f;
        k1.roll_deg = 3.5f;
        k1.curve_mode = scene::CurveInterpMode::Bezier;
        k1.tangent = scene::KeyTangent{scene::TangentMode::Auto, 0.0f, 0.0f, 0.40f, 0.40f};

        scene::CameraRigKey k2 = k0;
        k2.time_sec = 2.0f;
        k2.crane_arm_length = 9.0f;
        k2.crane_pitch_deg = 20.0f;
        k2.crane_yaw_deg = 70.0f;
        k2.fov_deg = 52.0f;
        k2.roll_deg = 0.0f;
        k2.shake_amplitude = 0.0f;
        k2.curve_mode = scene::CurveInterpMode::Hermite;
        doc.camera_rig = {k0, k1, k2};
    }

    // 2. CameraCutKey with smooth SE(3) + Quat SLERP + FOV cross-blend
    {
        scene::CameraCutKey c0{};
        c0.time_sec = 0.8f;
        c0.camera_entity = "CutCam";
        c0.blend_duration_sec = 0.4f;
        c0.blend_easing = scene::SequenceEasing::EaseInOutCubic;

        scene::CameraCutKey c1{};
        c1.time_sec = 1.5f;
        c1.camera_entity = "rail";
        c1.blend_duration_sec = 0.3f;
        c1.blend_easing = scene::SequenceEasing::Smoothstep;
        doc.camera_cuts = {c0, c1};
    }

    // 3. PostProcessTrack (fade-in, letterbox 2.39:1, DOF, exposure, bloom)
    {
        scene::PostProcessKey p0{};
        p0.time_sec = 0.0f;
        p0.exposure = 0.8f;
        p0.dof_focus_dist = 8.0f;
        p0.dof_aperture = 4.0f;
        p0.dof_focal_length = 50.0f;
        p0.bloom_intensity = 0.35f;
        p0.letterbox_aspect = 2.39f;
        p0.fade_rgba = Float4{0.0f, 0.0f, 0.0f, 0.95f};
        p0.curve_mode = scene::CurveInterpMode::Bezier;
        p0.tangent.mode = scene::TangentMode::ClampedAuto;

        scene::PostProcessKey p1 = p0;
        p1.time_sec = 0.5f;
        p1.exposure = 1.25f;
        p1.dof_focus_dist = 5.0f;
        p1.dof_aperture = 6.0f;
        p1.dof_focal_length = 75.0f;
        p1.bloom_intensity = 0.75f;
        p1.fade_rgba = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        p1.curve_mode = scene::CurveInterpMode::Hermite;

        scene::PostProcessKey p2 = p1;
        p2.time_sec = 2.0f;
        p2.exposure = 1.0f;
        p2.dof_aperture = 0.0f;
        p2.bloom_intensity = 0.45f;
        doc.post_process_keys = {p0, p1, p2};
    }

    // 4. Continuous MaterialParamTrack (scalar + vec4 driving MaterialComponent::param_overrides)
    {
        scene::MaterialParamTrack s_tr{};
        s_tr.target_entity = "HeroTarget";
        s_tr.param_name = "EmissiveGain";
        s_tr.value_kind = 0u; // Scalar
        s_tr.keys = {
            scene::MaterialParamKey{0.0f, Float4{0.2f, 0.0f, 0.0f, 1.0f}, scene::SequenceEasing::Linear,
                                    scene::KeyTangent{scene::TangentMode::ClampedAuto, 0.0f, 0.0f, 1.0f / 3.0f, 1.0f / 3.0f},
                                    scene::CurveInterpMode::Hermite},
            scene::MaterialParamKey{1.0f, Float4{2.4f, 0.0f, 0.0f, 1.0f}, scene::SequenceEasing::Linear,
                                    scene::KeyTangent{scene::TangentMode::Auto, 0.0f, 0.0f, 0.4f, 0.4f},
                                    scene::CurveInterpMode::Bezier},
            scene::MaterialParamKey{2.0f, Float4{0.6f, 0.0f, 0.0f, 1.0f}, scene::SequenceEasing::Linear,
                                    scene::KeyTangent{scene::TangentMode::ClampedAuto, 0.0f, 0.0f, 1.0f / 3.0f, 1.0f / 3.0f},
                                    scene::CurveInterpMode::Hermite},
        };
        doc.material_param_tracks.push_back(std::move(s_tr));

        scene::MaterialParamTrack c_tr{};
        c_tr.target_entity = "HeroTarget";
        c_tr.param_name = "TintColor";
        c_tr.value_kind = 3u; // Vec4/Color
        c_tr.keys = {
            scene::MaterialParamKey{0.0f, Float4{0.1f, 0.6f, 1.0f, 1.0f}, scene::SequenceEasing::EaseInOutSine, {}, scene::CurveInterpMode::Easing},
            scene::MaterialParamKey{2.0f, Float4{1.0f, 0.2f, 0.1f, 1.0f}, scene::SequenceEasing::Linear, {}, scene::CurveInterpMode::Easing},
        };
        doc.material_param_tracks.push_back(std::move(c_tr));
    }

    // 5. Continuous AnimBlendTrack (clip + layer weight + param + morph)
    {
        scene::AnimBlendTrack a_tr{};
        a_tr.target_entity = "HeroTarget";
        scene::AnimBlendKey ak0{};
        ak0.time_sec = 0.0f;
        ak0.clip_index = 0u;
        ak0.has_clip = true;
        ak0.clip_time_sec = 0.0f;
        ak0.layer_index = 0u;
        ak0.layer_weight = 0.25f;
        ak0.param_name = "alert";
        ak0.param_value = 0.1f;
        ak0.has_param = true;
        ak0.morph_index = 0u;
        ak0.morph_weight = 0.0f;
        ak0.has_morph = true;
        ak0.curve_mode = scene::CurveInterpMode::Hermite;

        scene::AnimBlendKey ak1 = ak0;
        ak1.time_sec = 1.0f;
        ak1.clip_time_sec = 0.5f;
        ak1.layer_weight = 0.95f;
        ak1.param_value = 0.9f;
        ak1.morph_weight = 0.8f;

        scene::AnimBlendKey ak2 = ak0;
        ak2.time_sec = 2.0f;
        ak2.clip_time_sec = 1.0f;
        ak2.layer_weight = 0.4f;
        ak2.param_value = 0.3f;
        ak2.morph_weight = 0.2f;
        a_tr.keys = {ak0, ak1, ak2};
        doc.anim_blend_tracks.push_back(std::move(a_tr));
    }

    // 6. SubtitleTrack
    {
        scene::SubtitleEntry s0{};
        s0.start_sec = 0.2f;
        s0.end_sec = 1.1f;
        s0.speaker = "Lyra";
        s0.text = "Hold the courtyard!";
        s0.color = Float4{1.0f, 0.95f, 0.82f, 1.0f};

        scene::SubtitleEntry s1{};
        s1.start_sec = 1.2f;
        s1.end_sec = 1.9f;
        s1.speaker = "Vanguard";
        s1.text = "Engaging relic barrier.";
        s1.color = Float4{0.82f, 0.96f, 1.0f, 1.0f};
        doc.subtitles = {s0, s1};
    }

    // 7. Transform + Event cues
    {
        scene::TransformTrack tt{};
        tt.target_entity = "HeroTarget";
        tt.keys = {
            scene::TransformKey{0.0f, Float3{0.0f, 1.0f, 0.0f}, Float3{0.0f, 0.0f, 0.0f}, Float3{1.0f, 1.0f, 1.0f},
                                true, scene::SequenceEasing::EaseInOutCubic,
                                scene::KeyTangent{scene::TangentMode::ClampedAuto, 0.0f, 0.0f, 1.0f / 3.0f, 1.0f / 3.0f},
                                scene::CurveInterpMode::Hermite},
            scene::TransformKey{2.0f, Float3{3.0f, 2.0f, -1.0f}, Float3{0.0f, 90.0f, 0.0f}, Float3{1.2f, 1.2f, 1.2f},
                                true, scene::SequenceEasing::Linear,
                                scene::KeyTangent{scene::TangentMode::ClampedAuto, 0.0f, 0.0f, 1.0f / 3.0f, 1.0f / 3.0f},
                                scene::CurveInterpMode::Hermite},
        };
        doc.transform_tracks.push_back(std::move(tt));
    }

    doc.event_cues = {
        scene::EventCueKey{0.0f, "seq_begin", "v2"},
        scene::EventCueKey{0.8f, "cut_blend", "hero"},
        scene::EventCueKey{1.9f, "seq_end", "done"},
    };
    return doc;
}

scene::SceneDocument make_test_scene() {
    scene::SceneDocument s{};
    s.name = "Rank12CpuScene";
    s.settings.ambient = Float3{0.25f, 0.28f, 0.35f};

    scene::SceneCamera main_cam{};
    main_cam.name = "MainCam";
    main_cam.pos = Float3{0.0f, 3.0f, 9.0f};
    main_cam.look_at = Float3{0.0f, 1.0f, 0.0f};
    main_cam.fov = 56.0f;
    main_cam.primary = true;
    s.cameras.push_back(main_cam);

    scene::SceneCamera cut_cam{};
    cut_cam.name = "CutCam";
    cut_cam.pos = Float3{-4.0f, 2.0f, 4.0f};
    cut_cam.look_at = Float3{0.0f, 1.2f, 0.0f};
    cut_cam.fov = 40.0f;
    cut_cam.primary = false;
    s.cameras.push_back(cut_cam);

    scene::SceneLight sun{};
    sun.name = "Sun";
    sun.type = "directional";
    sun.dir = Float3{-0.4f, -0.9f, -0.3f};
    sun.color = Float3{1.0f, 0.96f, 0.90f};
    sun.intensity = 2.8f;
    s.lights.push_back(sun);

    scene::SceneEntity floor_e{};
    floor_e.name = "Floor";
    floor_e.mesh = "proc://plane";
    floor_e.scale = Float3{12.0f, 1.0f, 12.0f};
    scene::SceneMaterial fm{};
    fm.albedo = Float4{0.35f, 0.38f, 0.44f, 1.0f};
    floor_e.material = fm;
    s.entities.push_back(floor_e);

    scene::SceneEntity hero{};
    hero.name = "HeroTarget";
    hero.mesh = "proc://sphere";
    hero.pos = Float3{0.0f, 1.0f, 0.0f};
    hero.scale = Float3{1.3f, 1.3f, 1.3f};
    scene::SceneMaterial hm{};
    hm.albedo = Float4{0.22f, 0.72f, 0.96f, 1.0f};
    hm.roughness = 0.25f;
    hero.material = hm;
    s.entities.push_back(hero);
    return s;
}

} // namespace

STRATUM_TEST(rank12_v2_schema_roundtrip_and_v1_compat) {
    TempDir tmp("r12_schema");

    // 1. v2 DSL & JSON round-trip + deterministic hash
    const scene::SequenceDocument orig = make_full_v2_sequence();
    STRATUM_EXPECT_TRUE(scene::validate_sequence(orig).has_value());

    const std::string dsl = scene::format_stseq(orig);
    auto parsed_dsl = scene::parse_stseq(dsl);
    STRATUM_EXPECT_TRUE(parsed_dsl.has_value());
    STRATUM_EXPECT_TRUE(*parsed_dsl == orig);
    STRATUM_EXPECT_EQ(scene::compute_sequence_hash(*parsed_dsl), scene::compute_sequence_hash(orig));

    const scene::JsonValue jv = scene::sequence_to_json(orig);
    auto parsed_json = scene::sequence_from_json(jv);
    STRATUM_EXPECT_TRUE(parsed_json.has_value());
    STRATUM_EXPECT_TRUE(*parsed_json == orig);
    STRATUM_EXPECT_EQ(scene::compute_sequence_hash(*parsed_json), scene::compute_sequence_hash(orig));

    const fs::path p_dsl = tmp.path / "v2.stseq";
    const fs::path p_json = tmp.path / "v2.stseq.json";
    STRATUM_EXPECT_TRUE(scene::save_stseq(p_dsl, orig).has_value());
    STRATUM_EXPECT_TRUE(scene::save_stseq(p_json, orig).has_value());
    auto loaded_dsl = scene::load_stseq(p_dsl);
    auto loaded_json = scene::load_stseq(p_json);
    STRATUM_EXPECT_TRUE(loaded_dsl.has_value() && *loaded_dsl == orig);
    STRATUM_EXPECT_TRUE(loaded_json.has_value() && *loaded_json == orig);

    // 2. Existing v1 Aether Citadel opening sequence remains 100% compatible and untouched
#if defined(STRATUM_TEST_SOURCE_DIR)
    const fs::path v1_path = fs::path(STRATUM_TEST_SOURCE_DIR) / "samples" / "aether_citadel" / "sequences" / "citadel_opening.stseq";
    auto v1_doc = scene::load_stseq(v1_path);
    STRATUM_EXPECT_TRUE(v1_doc.has_value());
    if (v1_doc) {
        STRATUM_EXPECT_EQ(v1_doc->version, 1u);
        STRATUM_EXPECT_TRUE(scene::validate_sequence(*v1_doc).has_value());
        const std::string v1_fmt = scene::format_stseq(*v1_doc);
        auto v1_re = scene::parse_stseq(v1_fmt);
        STRATUM_EXPECT_TRUE(v1_re.has_value() && *v1_re == *v1_doc);
        STRATUM_EXPECT_EQ(scene::compute_sequence_hash(*v1_re), scene::compute_sequence_hash(*v1_doc));
    }

    const fs::path v2_showcase = fs::path(STRATUM_TEST_SOURCE_DIR) / "samples" / "aether_citadel" / "sequences" / "citadel_cinematic_v2.stseq";
    auto v2_doc = scene::load_stseq(v2_showcase);
    STRATUM_EXPECT_TRUE(v2_doc.has_value());
    if (v2_doc) {
        STRATUM_EXPECT_EQ(v2_doc->version, 2u);
        STRATUM_EXPECT_TRUE(scene::validate_sequence(*v2_doc).has_value());
        STRATUM_EXPECT_FALSE(v2_doc->camera_rig.empty());
        STRATUM_EXPECT_FALSE(v2_doc->post_process_keys.empty());
        STRATUM_EXPECT_FALSE(v2_doc->subtitles.empty());
        STRATUM_EXPECT_FALSE(v2_doc->material_param_tracks.empty());
        STRATUM_EXPECT_FALSE(v2_doc->anim_blend_tracks.empty());
    }
#endif

    // 3. Hostile v2 validation checks (NaN/Inf/bad weights/inverted subtitles/negative blend)
    {
        scene::SequenceDocument bad = orig;
        bad.camera_cuts[0].blend_duration_sec = -0.5f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.subtitles[0].end_sec = bad.subtitles[0].start_sec - 0.1f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.post_process_keys[0].dof_aperture = -1.0f;
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rig[0].tangent.in_tangent = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());

        bad = orig;
        bad.camera_rig[0].shake_amplitude = std::numeric_limits<float>::infinity();
        STRATUM_EXPECT_FALSE(scene::validate_sequence(bad).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_curve_math_and_nan_safety) {
    // 1. Cubic Hermite endpoint & midpoint accuracy + NaN safety
    const float h0 = scene::evaluate_cubic_hermite(2.0f, 0.0f, 10.0f, 0.0f, 1.0f, 0.0f);
    const float hm = scene::evaluate_cubic_hermite(2.0f, 0.0f, 10.0f, 0.0f, 1.0f, 0.5f);
    const float h1 = scene::evaluate_cubic_hermite(2.0f, 0.0f, 10.0f, 0.0f, 1.0f, 1.0f);
    STRATUM_EXPECT_TRUE(std::abs(h0 - 2.0f) < 1e-5f);
    STRATUM_EXPECT_TRUE(std::abs(hm - 6.0f) < 1e-5f);
    STRATUM_EXPECT_TRUE(std::abs(h1 - 10.0f) < 1e-5f);

    const float h_nan = scene::evaluate_cubic_hermite(
        std::numeric_limits<float>::quiet_NaN(), 0.0f, 10.0f, 0.0f, 0.0f, 0.5f);
    STRATUM_EXPECT_TRUE(std::isfinite(h_nan));

    // 2. Monotone Cubic Bezier (strictly monotone on non-decreasing keys + zero overshoot under ClampedAuto)
    const std::vector<float> ts = {0.0f, 1.0f, 2.0f, 3.0f};
    const std::vector<float> vs = {0.0f, 1.0f, 1.0f, 3.0f};
    std::vector<scene::KeyTangent> tans(4u);
    for (auto& kt : tans) kt.mode = scene::TangentMode::ClampedAuto;
    scene::compute_auto_tangents(ts, vs, tans);
    // Flat plateau [1..2] must clamp slopes to 0 (no overshoot!)
    STRATUM_EXPECT_TRUE(std::abs(tans[1].out_tangent) < 1e-5f);
    STRATUM_EXPECT_TRUE(std::abs(tans[2].in_tangent) < 1e-5f);

    const std::vector<scene::SequenceEasing> es(4u, scene::SequenceEasing::Linear);
    const std::vector<scene::CurveInterpMode> cms(4u, scene::CurveInterpMode::Bezier);
    float prev = -1.0f;
    for (int i = 0; i <= 60; ++i) {
        const float t = static_cast<float>(i) / 20.0f;
        const float y = scene::evaluate_scalar_curve(ts, vs, es, tans, cms, t);
        STRATUM_EXPECT_TRUE(std::isfinite(y));
        STRATUM_EXPECT_TRUE(y >= prev - 1e-4f);
        if (t >= 1.0f && t <= 2.0f) {
            STRATUM_EXPECT_TRUE(std::abs(y - 1.0f) < 1e-4f);
        }
        prev = y;
    }

    // 3. Step mode holds v0 until t1
    const std::vector<scene::CurveInterpMode> step_cms(4u, scene::CurveInterpMode::Step);
    STRATUM_EXPECT_TRUE(std::abs(scene::evaluate_scalar_curve(ts, vs, es, tans, step_cms, 0.99f) - 0.0f) < 1e-5f);
    STRATUM_EXPECT_TRUE(std::abs(scene::evaluate_scalar_curve(ts, vs, es, tans, step_cms, 1.0f) - 1.0f) < 1e-5f);

    // 4. Centripetal Catmull-Rom coincident-knot safety
    const Float3 p_coinc = scene::evaluate_centripetal_catmull_rom(
        Float3{1, 2, 3}, Float3{1, 2, 3}, Float3{1, 2, 3}, Float3{4, 5, 6}, 0.5f);
    STRATUM_EXPECT_TRUE(std::isfinite(p_coinc.x) && std::isfinite(p_coinc.y) && std::isfinite(p_coinc.z));

    // 5. Easing presets bounds [0..1]
    for (const auto e : {scene::SequenceEasing::EaseInCubic,
                         scene::SequenceEasing::EaseOutCubic,
                         scene::SequenceEasing::EaseInOutSine}) {
        STRATUM_EXPECT_TRUE(std::abs(scene::evaluate_sequence_easing(e, 0.0f)) < 1e-5f);
        STRATUM_EXPECT_TRUE(std::abs(scene::evaluate_sequence_easing(e, 1.0f) - 1.0f) < 1e-5f);
        const float mid = scene::evaluate_sequence_easing(e, 0.5f);
        STRATUM_EXPECT_TRUE(mid > 0.0f && mid < 1.0f);
    }

    // 6. Deterministic seeded handheld shake
    Float3 pA{}, rA{}, pA2{}, rA2{}, pB{}, rB{};
    scene::evaluate_handheld_shake(0.73f, 0.08f, 3.0f, 1337u, pA, rA);
    scene::evaluate_handheld_shake(0.73f, 0.08f, 3.0f, 1337u, pA2, rA2);
    scene::evaluate_handheld_shake(0.73f, 0.08f, 3.0f, 9999u, pB, rB);
    STRATUM_EXPECT_EQ(pA.x, pA2.x);
    STRATUM_EXPECT_EQ(pA.y, pA2.y);
    STRATUM_EXPECT_EQ(rA.z, rA2.z);
    STRATUM_EXPECT_TRUE(std::abs(pA.x - pB.x) > 1e-5f || std::abs(pA.y - pB.y) > 1e-5f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_crane_lookat_crossblend_and_scrub_invariance) {
    const scene::SceneDocument sdoc = make_test_scene();
    const scene::SequenceDocument seq = make_full_v2_sequence();

    auto run_eval = [&](const std::vector<float>& seek_path, float& out_fov, Float3& out_pos,
                        Quat& out_rot, Float4& out_tint, float& out_gain,
                        rhi::CinematicPostParams& out_pp, size_t& out_subs, uint64_t& out_hash) {
        ecs::World world;
        assets::AssetRegistry assets;
        auto emap_res = scene::instantiate_scene(sdoc, world, assets);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        scene::EntityMap emap = std::move(*emap_res);
        ecs::propagate_transforms(world);

        runtime::SequencePlayer player;
        STRATUM_EXPECT_TRUE(player.load(seq, "mem://v2.stseq").has_value());
        STRATUM_EXPECT_TRUE(player.play(world, emap, true).has_value());
        for (float t : seek_path) {
            STRATUM_EXPECT_TRUE(player.seek(t, world, emap, false).has_value());
            ecs::propagate_transforms(world);
        }

        const ecs::Entity main_cam = emap.cameras.at("MainCam");
        const auto* tf = world.get<ecs::TransformComponent>(main_cam);
        const auto* cc = world.get<ecs::CameraComponent>(main_cam);
        STRATUM_EXPECT_TRUE(tf != nullptr && cc != nullptr);
        out_pos = tf->position;
        out_rot = tf->rotation;
        out_fov = cc->fov_y_deg;

        const ecs::Entity hero = emap.entities.at("HeroTarget");
        const auto* mc = world.get<ecs::MaterialComponent>(hero);
        STRATUM_EXPECT_TRUE(mc != nullptr);
        auto find_ov = [&](std::string_view key) -> std::optional<Float4> {
            for (const auto& [k, v] : mc->param_overrides) {
                if (k == key) return v;
            }
            return std::nullopt;
        };
        const auto gain_ov = find_ov("EmissiveGain");
        const auto tint_ov = find_ov("TintColor");
        STRATUM_EXPECT_TRUE(gain_ov.has_value());
        STRATUM_EXPECT_TRUE(tint_ov.has_value());
        out_gain = gain_ov ? gain_ov->x : 0.0f;
        out_tint = tint_ov ? *tint_ov : Float4{};

        out_pp = player.cinematic_post_params();
        out_subs = player.active_subtitles().size();
        out_hash = player.compute_state_hash();
    };

    // Direct seek to t = 1.0s (midway through CameraCut SLERP cross-blend into CutCam!)
    float fov_direct = 0.0f, gain_direct = 0.0f;
    Float3 pos_direct{};
    Quat rot_direct{};
    Float4 tint_direct{};
    rhi::CinematicPostParams pp_direct{};
    size_t subs_direct = 0u;
    uint64_t hash_direct = 0ULL;
    run_eval({1.0f}, fov_direct, pos_direct, rot_direct, tint_direct, gain_direct, pp_direct, subs_direct, hash_direct);

    // Forward + backward + forward + backward scrub back to t = 1.0s MUST be 100% invariant!
    float fov_scrub = 0.0f, gain_scrub = 0.0f;
    Float3 pos_scrub{};
    Quat rot_scrub{};
    Float4 tint_scrub{};
    rhi::CinematicPostParams pp_scrub{};
    size_t subs_scrub = 0u;
    uint64_t hash_scrub = 0ULL;
    run_eval({0.0f, 0.4f, 1.3f, 2.0f, 0.2f, 1.85f, 0.9f, 1.0f},
             fov_scrub, pos_scrub, rot_scrub, tint_scrub, gain_scrub, pp_scrub, subs_scrub, hash_scrub);

    STRATUM_EXPECT_EQ(hash_direct, hash_scrub);
    STRATUM_EXPECT_EQ(fov_direct, fov_scrub);
    STRATUM_EXPECT_EQ(pos_direct.x, pos_scrub.x);
    STRATUM_EXPECT_EQ(pos_direct.y, pos_scrub.y);
    STRATUM_EXPECT_EQ(pos_direct.z, pos_scrub.z);
    STRATUM_EXPECT_EQ(rot_direct.x, rot_scrub.x);
    STRATUM_EXPECT_EQ(rot_direct.w, rot_scrub.w);
    STRATUM_EXPECT_EQ(gain_direct, gain_scrub);
    STRATUM_EXPECT_EQ(tint_direct.x, tint_scrub.x);
    STRATUM_EXPECT_EQ(subs_direct, 1u);
    STRATUM_EXPECT_EQ(subs_direct, subs_scrub);
    STRATUM_EXPECT_TRUE(pp_direct.active);
    STRATUM_EXPECT_TRUE(std::abs(pp_direct.letterbox_aspect - 2.39f) < 1e-4f);
    // Mid-crossblend FOV is strictly between CutCam (40 deg) and Rig (46 deg)
    STRATUM_EXPECT_TRUE(fov_direct > 40.5f && fov_direct < 45.5f);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_det2_save_reload_replay_parity_and_hostile_bounds) {
    TempDir tmp("r12_det2");
    const scene::SceneDocument sdoc = make_test_scene();
    const scene::SequenceDocument seq = make_full_v2_sequence();
    const fs::path seq_path = tmp.path / "v2.stseq";
    STRATUM_EXPECT_TRUE(scene::save_stseq(seq_path, seq).has_value());

    {
        // Run A: Continuous uninterrupted playback for 120 ticks @ 60Hz (2.0s)
        runtime::SimulationSession sim_a;
        runtime::SimulationSessionConfig cfg{};
        cfg.headless_audio = true;
        cfg.enable_audio = false;
        cfg.rng_seed = 0x12345678ULL;
        STRATUM_EXPECT_TRUE(sim_a.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim_a.load_scene_document(sdoc, tmp.path, false).has_value());
        STRATUM_EXPECT_TRUE(sim_a.load_sequence(seq_path).has_value());
        STRATUM_EXPECT_TRUE(sim_a.play_sequence(true).has_value());

        STRATUM_EXPECT_TRUE(sim_a.step_exact_ticks(54u).has_value()); // t = 0.90s (mid-cut crossblend + subtitle + DOF + MaterialParam!)
        const auto mid_save = sim_a.capture_save_data();
        STRATUM_EXPECT_TRUE(mid_save.has_value());
        STRATUM_EXPECT_TRUE(mid_save->meta.active_sequence.has_value());
        STRATUM_EXPECT_TRUE(mid_save->meta.active_sequence->playing);
        STRATUM_EXPECT_TRUE(mid_save->meta.active_sequence->has_v2_state());
        STRATUM_EXPECT_FALSE(mid_save->meta.active_sequence->active_subtitles.empty());
        STRATUM_EXPECT_FALSE(mid_save->meta.active_sequence->active_material_params.empty());

        // Save DET2 binary + JSON and reload both!
        const fs::path bin_path = tmp.path / "mid_v2.stsave";
        const fs::path json_path = tmp.path / "mid_v2.stsave.json";
        STRATUM_EXPECT_TRUE(scene::write_save_file(bin_path, *mid_save, scene::SaveFormat::Binary, false).has_value());
        STRATUM_EXPECT_TRUE(scene::write_save_file(json_path, *mid_save, scene::SaveFormat::Json, false).has_value());

        auto loaded_bin = scene::load_save_file(bin_path);
        auto loaded_json = scene::load_save_file(json_path);
        STRATUM_EXPECT_TRUE(loaded_bin.has_value());
        STRATUM_EXPECT_TRUE(loaded_json.has_value());
        STRATUM_EXPECT_TRUE(loaded_bin->meta.active_sequence == mid_save->meta.active_sequence);
        STRATUM_EXPECT_TRUE(loaded_json->meta.active_sequence == mid_save->meta.active_sequence);

        // Hostile DET2 v2 bounds & truncation tests (zero UB / clean errors)
        {
            auto raw_bytes = scene::serialize_save_binary(*mid_save);
            STRATUM_EXPECT_TRUE(raw_bytes.has_value() && raw_bytes->size() > 64u);
            std::vector<uint8_t> trunc(raw_bytes->begin(), raw_bytes->end() - 12);
            STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(trunc).has_value());

            scene::SaveGameData huge = *mid_save;
            huge.meta.active_sequence->active_subtitles.resize(scene::kMaxSaveSequenceSubtitles + 1u);
            STRATUM_EXPECT_FALSE(scene::validate_save_data(huge).has_value());
        }

        // Finish Run A (remaining 66 ticks -> total 120 ticks)
        STRATUM_EXPECT_TRUE(sim_a.step_exact_ticks(66u).has_value());
        const uint64_t final_hash_a = sim_a.compute_simulation_state_hash();
        const uint64_t seq_hash_a = sim_a.sequence_player().compute_state_hash();

        // Run B: Fresh SimulationSession restored from DET2 binary at tick 54 -> step remaining 66 ticks!
        runtime::SimulationSession sim_b;
        STRATUM_EXPECT_TRUE(sim_b.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sim_b.load_scene_document(sdoc, tmp.path, false).has_value());
        STRATUM_EXPECT_TRUE(sim_b.load_sequence(seq_path).has_value());
        STRATUM_EXPECT_TRUE(sim_b.apply_save_data(*loaded_bin).has_value());

        STRATUM_EXPECT_TRUE(sim_b.step_exact_ticks(66u).has_value());
        STRATUM_EXPECT_EQ(sim_b.compute_simulation_state_hash(), final_hash_a);
        STRATUM_EXPECT_EQ(sim_b.sequence_player().compute_state_hash(), seq_hash_a);

        sim_a.shutdown();
        sim_b.shutdown();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_timeline_ui_helpers_undo_merge_and_mcp_tools) {
    TempDir tmp("r12_mcp_undo");

    // 1. Timecode formatting & 24/30/60fps snapping
    STRATUM_EXPECT_EQ(editor::format_timeline_timecode(0.0f, 24u), std::string("00:00:00"));
    STRATUM_EXPECT_EQ(editor::format_timeline_timecode(1.5f, 24u), std::string("00:01:12"));
    STRATUM_EXPECT_EQ(editor::format_timeline_timecode(61.5f, 30u), std::string("01:01:15"));
    STRATUM_EXPECT_EQ(editor::format_timeline_timecode(0.5f, 60u), std::string("00:00:30"));

    const float s24 = editor::snap_timeline_time(0.51f, 2.0f, 24u, true);
    STRATUM_EXPECT_TRUE(std::abs(s24 - 0.5f) < 1e-4f);
    const float s60 = editor::snap_timeline_time(0.504f, 2.0f, 60u, true);
    STRATUM_EXPECT_TRUE(std::abs(s60 - 0.5f) < 1e-4f);

    // 2. ModifySequenceCommand undo/redo with drag merge tokens
    {
        scene::SequenceDocument doc = make_full_v2_sequence();
        const uint64_t orig_hash = scene::compute_sequence_hash(doc);
        editor::UndoStack stack;
        ecs::World dummy_world;
        assets::AssetRegistry dummy_assets;
        scene::SceneDocument dummy_scene;
        scene::EntityMap dummy_map;
        std::vector<std::string> dummy_sel;
        editor::EditorCommandContext ctx{};
        ctx.doc = &dummy_scene;
        ctx.world = &dummy_world;
        ctx.assets = &dummy_assets;
        ctx.entity_map = &dummy_map;
        ctx.selected_names = &dummy_sel;

        const uint64_t tok = stack.begin_merge_group();
        scene::SequenceDocument step1 = doc;
        STRATUM_EXPECT_TRUE(editor::move_timeline_key_time(
            step1, {editor::TimelineTrackKind::CameraRig, 0u, 1u, true}, 1.12f, 24u, true));
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::ModifySequenceCommand>(&doc, doc, step1, "Drag Key", tok), ctx).has_value());

        scene::SequenceDocument step2 = doc;
        STRATUM_EXPECT_TRUE(editor::move_timeline_key_time(
            step2, {editor::TimelineTrackKind::CameraRig, 0u, 1u, true}, 1.25f, 24u, true));
        STRATUM_EXPECT_TRUE(stack.execute_and_push(
            std::make_unique<editor::ModifySequenceCommand>(&doc, doc, step2, "Drag Key", tok), ctx).has_value());
        stack.end_merge_group();

        // Both drags merged into 1 single UndoStack entry!
        STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
        STRATUM_EXPECT_TRUE(std::abs(doc.camera_rig[1].time_sec - 1.25f) < 1e-3f);

        // Curve sampling + tangent cycling
        const auto channels = editor::collect_timeline_curve_channels(doc);
        STRATUM_EXPECT_TRUE(channels.size() >= 7u);
        const auto samples = editor::sample_timeline_curve_channel(doc, channels[0], 32u);
        STRATUM_EXPECT_EQ(samples.size(), 32u);

        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_EQ(scene::compute_sequence_hash(doc), orig_hash);
        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_TRUE(std::abs(doc.camera_rig[1].time_sec - 1.25f) < 1e-3f);
    }

    // 3. MCP sequence.inspect & sequence.edit + editor.undo
    {
        const fs::path seq_path = tmp.path / "mcp_v2.stseq";
        const fs::path scene_path = tmp.path / "mcp_scene.stscene";
        STRATUM_EXPECT_TRUE(scene::save_stseq(seq_path, make_full_v2_sequence()).has_value());
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, make_test_scene()).has_value());

        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.scene_path = scene_path;
        scfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        STRATUM_EXPECT_EQ(mcp::AuthoringSession::tool_definitions().size(), 34u);

        scene::JsonValue ins_args = scene::JsonValue::make_object();
        ins_args.set("path", seq_path.string());
        ins_args.set("time_sec", 0.75);
        ins_args.set("fps", 24u);
        auto ins = sess.call_tool("sequence.inspect", ins_args);
        STRATUM_EXPECT_TRUE(ins.has_value());
        if (ins) {
            const auto* jv = ins->find("version");
            const auto* jtc = ins->find("timecode");
            const auto* jtr = ins->find("tracks");
            STRATUM_EXPECT_TRUE(jv && jv->number_val == 2.0);
            STRATUM_EXPECT_TRUE(jtc && jtc->string_val == std::string("00:00:18"));
            STRATUM_EXPECT_TRUE(jtr && jtr->find("camera_rig") && jtr->find("camera_rig")->number_val == 3.0);
            STRATUM_EXPECT_TRUE(jtr && jtr->find("post_process_keys") && jtr->find("post_process_keys")->number_val == 3.0);
            STRATUM_EXPECT_TRUE(jtr && jtr->find("subtitles") && jtr->find("subtitles")->number_val == 2.0);
        }

        // Atomic sequence.edit adding a subtitle + post-process key + auto_tangents
        scene::JsonValue edit_args = scene::JsonValue::make_object();
        edit_args.set("path", seq_path.string());
        edit_args.set("save", true);
        scene::JsonValue ops = scene::JsonValue::make_array();
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_subtitle");
            op.set("start_sec", 0.05);
            op.set("end_sec", 0.18);
            op.set("speaker", "Narrator");
            op.set("text", "Opening beat.");
            ops.push_back(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "auto_tangents");
            op.set("mode", "clamped_auto");
            ops.push_back(std::move(op));
        }
        edit_args.set("ops", std::move(ops));
        auto ed = sess.call_tool("sequence.edit", edit_args);
        STRATUM_EXPECT_TRUE(ed.has_value());
        if (ed) {
            const auto* okv = ed->find("ok");
            const auto* trv = ed->find("tracks");
            STRATUM_EXPECT_TRUE(okv && okv->bool_val);
            STRATUM_EXPECT_TRUE(trv && trv->find("subtitles") && trv->find("subtitles")->number_val == 3.0);
        }

        // Undo rolls back both in-memory sequence and disk file cleanly!
        scene::JsonValue undo_args = scene::JsonValue::make_object();
        undo_args.set("action", "undo");
        auto ur = sess.call_tool("editor.undo", undo_args);
        STRATUM_EXPECT_TRUE(ur.has_value());
        auto reloaded = scene::load_stseq(seq_path);
        STRATUM_EXPECT_TRUE(reloaded.has_value() && reloaded->subtitles.size() == 2u);

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_software_exporter_deterministic_repeat_and_pixels) {
    TempDir tmp("r12_sw_export");
    const fs::path scene_path = tmp.path / "sw_scene.stscene";
    const fs::path seq_path = tmp.path / "sw_v2.stseq";
    STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, make_test_scene()).has_value());
    STRATUM_EXPECT_TRUE(scene::save_stseq(seq_path, make_full_v2_sequence()).has_value());

    runtime::SequenceExportConfig cfg{};
    cfg.scene_path = scene_path;
    cfg.sequence_path = seq_path;
    cfg.out_dir = tmp.path / "run1";
    cfg.fps = 24u;
    cfg.start_sec = 0.0f;
    cfg.end_sec = 0.6f;
    cfg.width = 160u;
    cfg.height = 90u;
    cfg.backend = rhi::RhiBackendKind::Software;
    cfg.warmup_frames = 1u;
    cfg.write_manifest = true;

    auto r1 = runtime::export_sequence_frames(cfg);
    STRATUM_EXPECT_TRUE(r1.has_value());
    if (!r1) return;
    STRATUM_EXPECT_EQ(r1->backend_name, std::string("software"));
    STRATUM_EXPECT_EQ(r1->frames.size(), 15u);
    STRATUM_EXPECT_TRUE(fs::exists(r1->manifest_path));
    STRATUM_EXPECT_TRUE(fs::exists(cfg.out_dir / "frame_000001.png"));
    STRATUM_EXPECT_TRUE(fs::exists(cfg.out_dir / "frame_000015.png"));

    // Repeat run into run2 MUST match bit-for-bit on every frame hash & combined hash!
    cfg.out_dir = tmp.path / "run2";
    auto r2 = runtime::export_sequence_frames(cfg);
    STRATUM_EXPECT_TRUE(r2.has_value());
    if (!r2) return;
    STRATUM_EXPECT_EQ(r1->combined_frames_hash, r2->combined_frames_hash);
    STRATUM_EXPECT_EQ(r1->frames.size(), r2->frames.size());
    for (size_t i = 0u; i < r1->frames.size(); ++i) {
        STRATUM_EXPECT_EQ(r1->frames[i].rgba_fnv1a64, r2->frames[i].rgba_fnv1a64);
        STRATUM_EXPECT_EQ(r1->frames[i].state_hash, r2->frames[i].state_hash);
    }

    // Verify 2.39:1 letterbox top bar is pure black & fade-in brightens from frame 1 to frame 15
    auto img1 = assets::load_png(tmp.path / "run1" / "frame_000001.png");
    auto img15 = assets::load_png(tmp.path / "run1" / "frame_000015.png");
    STRATUM_EXPECT_TRUE(img1.has_value() && img15.has_value());
    if (img1 && img15) {
        // Row y=2 is strictly inside the top 2.39:1 letterbox bar (bar ~13% => ~11px)
        for (uint32_t x = 0u; x < img15->width; ++x) {
            const size_t o = (2u * img15->width + x) * 4u;
            STRATUM_EXPECT_EQ(img15->rgba8[o + 0u], 0u);
            STRATUM_EXPECT_EQ(img15->rgba8[o + 1u], 0u);
            STRATUM_EXPECT_EQ(img15->rgba8[o + 2u], 0u);
        }
        // Center ROI brightness rises sharply as fade-in clears from alpha 0.95 -> 0.0
        auto center_luma = [](const assets::TextureData& td) -> double {
            double sum = 0.0;
            uint64_t n = 0u;
            for (uint32_t y = td.height / 3u; y < (td.height * 2u) / 3u; ++y) {
                for (uint32_t x = td.width / 4u; x < (td.width * 3u) / 4u; ++x) {
                    const size_t o = (static_cast<size_t>(y) * td.width + x) * 4u;
                    sum += static_cast<double>(td.rgba8[o + 0u]) +
                           static_cast<double>(td.rgba8[o + 1u]) +
                           static_cast<double>(td.rgba8[o + 2u]);
                    ++n;
                }
            }
            return n > 0u ? (sum / static_cast<double>(n * 3u)) : 0.0;
        };
        STRATUM_EXPECT_TRUE(center_luma(*img15) > center_luma(*img1) + 25.0);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank12_adversarial_audit_regressions) {
    TempDir tmp("r12_adv_audit");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float fmax = std::numeric_limits<float>::max();

    // 1. Curve & track NaN / Inf / overflow safety (Step, Easing, CatmullRom, Hermite, Bezier, PostProcess, Rig)
    {
        const std::vector<float> ts = {0.0f, 1.0f};
        const std::vector<scene::SequenceEasing> es = {scene::SequenceEasing::Linear, scene::SequenceEasing::Linear};
        const std::vector<scene::KeyTangent> kts(2u);

        const std::vector<float> v_nan = {qnan, 1.0f};
        const std::vector<float> v_inf = {1.0f, pinf};
        const std::vector<float> v_max = {-fmax, fmax};

        for (const auto cm : {scene::CurveInterpMode::Step,
                              scene::CurveInterpMode::Easing,
                              scene::CurveInterpMode::CatmullRom,
                              scene::CurveInterpMode::Hermite,
                              scene::CurveInterpMode::Bezier}) {
            const std::vector<scene::CurveInterpMode> cms = {cm, cm};
            STRATUM_EXPECT_TRUE(std::isfinite(scene::evaluate_scalar_curve(ts, v_nan, es, kts, cms, 0.5f)));
            STRATUM_EXPECT_TRUE(std::isfinite(scene::evaluate_scalar_curve(ts, v_inf, es, kts, cms, 0.5f)));
            STRATUM_EXPECT_TRUE(std::isfinite(scene::evaluate_scalar_curve(ts, v_max, es, kts, cms, 0.5f)));
        }

        scene::SequenceDocument nan_doc{};
        nan_doc.version = 2u;
        nan_doc.duration_sec = 2.0f;
        scene::PostProcessKey ppk{};
        ppk.time_sec = 0.0f;
        ppk.exposure = qnan;
        ppk.dof_focus_dist = qnan;
        ppk.dof_aperture = pinf;
        ppk.dof_focal_length = qnan;
        ppk.bloom_intensity = qnan;
        ppk.letterbox_aspect = qnan;
        ppk.fade_rgba = Float4{qnan, pinf, -pinf, qnan};
        nan_doc.post_process_keys.assign(1u, ppk);
        const auto ep = scene::evaluate_post_process_track(nan_doc, 0.5f);
        STRATUM_EXPECT_TRUE(std::isfinite(ep.exposure) && std::isfinite(ep.dof_focus_dist) &&
                            std::isfinite(ep.dof_aperture) && std::isfinite(ep.dof_focal_length) &&
                            std::isfinite(ep.bloom_intensity) && std::isfinite(ep.letterbox_aspect) &&
                            std::isfinite(ep.fade_rgba.x) && std::isfinite(ep.fade_rgba.w));

        scene::CameraRigKey rk{};
        rk.time_sec = 0.0f;
        rk.mode = scene::CameraRigMode::Crane;
        rk.crane_pivot = Float3{1.0f, 2.0f, 3.0f};
        rk.crane_arm_length = qnan;
        rk.fov_deg = qnan;
        rk.roll_deg = qnan;
        rk.crane_roll_deg = pinf;
        rk.look_at_entity = "MissingEntity";
        nan_doc.camera_rig.assign(1u, rk);
        const auto ec = scene::evaluate_sequence_camera_resolved(nan_doc, 0.5f, {}, {});
        STRATUM_EXPECT_TRUE(std::isfinite(ec.pos.x) && std::isfinite(ec.fov_deg) &&
                            std::isfinite(ec.roll_deg) && std::isfinite(ec.rotation.w));
    }

    // 2. Overlapping CameraCutKey cross-blends stay C0-continuous (no 5m camera snap!)
    {
        scene::SequenceDocument ov{};
        ov.version = 2u;
        ov.duration_sec = 5.0f;
        ov.camera_cuts = {
            scene::CameraCutKey{0.0f, "CamA", 0.0f, scene::SequenceEasing::Linear},
            scene::CameraCutKey{1.0f, "CamB", 2.0f, scene::SequenceEasing::Linear},
            scene::CameraCutKey{2.0f, "CamC", 2.0f, scene::SequenceEasing::Linear},
        };
        auto pose_lookup = [](std::string_view name) -> std::optional<scene::CameraPose> {
            if (name == "CamA") return scene::CameraPose{Float3{0.0f, 1.0f, 0.0f}, Quat::identity(), 50.0f};
            if (name == "CamB") return scene::CameraPose{Float3{10.0f, 1.0f, 0.0f}, Quat::identity(), 60.0f};
            if (name == "CamC") return scene::CameraPose{Float3{20.0f, 1.0f, 0.0f}, Quat::identity(), 70.0f};
            return std::nullopt;
        };
        const auto before_c2 = scene::evaluate_sequence_camera_resolved(ov, 1.999f, {}, pose_lookup);
        const auto at_c2 = scene::evaluate_sequence_camera_resolved(ov, 2.0f, {}, pose_lookup);
        const auto after_c2 = scene::evaluate_sequence_camera_resolved(ov, 2.001f, {}, pose_lookup);
        const auto mid_c2 = scene::evaluate_sequence_camera_resolved(ov, 3.0f, {}, pose_lookup);
        const auto end_c2 = scene::evaluate_sequence_camera_resolved(ov, 4.0f, {}, pose_lookup);
        STRATUM_EXPECT_TRUE(std::abs(before_c2.pos.x - 4.995f) < 0.02f);
        STRATUM_EXPECT_TRUE(std::abs(at_c2.pos.x - 5.0f) < 0.02f);
        STRATUM_EXPECT_TRUE(std::abs(after_c2.pos.x - before_c2.pos.x) < 0.05f); // C0 continuous!
        STRATUM_EXPECT_TRUE(std::abs(mid_c2.pos.x - 12.5f) < 0.05f);
        STRATUM_EXPECT_TRUE(std::abs(end_c2.pos.x - 20.0f) < 0.05f);
    }

    // 3. Scrub-invariance when CameraCutKey cuts back to the primary camera driven by camera_rig
    {
        const scene::SceneDocument sdoc = make_test_scene();
        scene::SequenceDocument seq{};
        seq.name = "PrimaryCutScrub";
        seq.version = 2u;
        seq.duration_sec = 2.0f;
        scene::CameraRigKey k0{};
        k0.time_sec = 0.0f;
        k0.mode = scene::CameraRigMode::Rail;
        k0.pos = Float3{10.0f, 3.0f, 9.0f};
        k0.look_at = Float3{0.0f, 1.0f, 0.0f};
        scene::CameraRigKey k1 = k0;
        k1.time_sec = 1.0f;
        k1.pos = Float3{15.0f, 3.0f, 9.0f};
        seq.camera_rig = {k0, k1};
        seq.camera_cuts = {scene::CameraCutKey{1.5f, "MainCam", 0.0f, scene::SequenceEasing::Linear}};

        auto run_cut_path = [&](const std::vector<float>& ts) -> Float3 {
            ecs::World w;
            assets::AssetRegistry reg;
            auto em = scene::instantiate_scene(sdoc, w, reg);
            STRATUM_EXPECT_TRUE(em.has_value());
            ecs::propagate_transforms(w);
            runtime::SequencePlayer pl;
            STRATUM_EXPECT_TRUE(pl.load(seq, "mem://primary_cut.stseq").has_value());
            for (float t : ts) {
                STRATUM_EXPECT_TRUE(pl.seek(t, w, *em, false).has_value());
            }
            const auto* tf = w.get<ecs::TransformComponent>(em->cameras.at("MainCam"));
            return tf ? tf->position : Float3{999.0f, 999.0f, 999.0f};
        };

        const Float3 p_a = run_cut_path({0.0f, 1.5f});
        const Float3 p_b = run_cut_path({0.5f, 1.5f});
        STRATUM_EXPECT_TRUE(std::abs(p_a.x - 0.0f) < 1e-4f);
        STRATUM_EXPECT_TRUE(std::abs(p_b.x - 0.0f) < 1e-4f);
        STRATUM_EXPECT_EQ(p_a.x, p_b.x);
        STRATUM_EXPECT_EQ(p_a.y, p_b.y);
        STRATUM_EXPECT_EQ(p_a.z, p_b.z);
    }

    // 4. Loading an older v1 save over a live v2 sequence clears stale subtitle UI, param_overrides & PostFX!
    {
        const scene::SceneDocument sdoc = make_test_scene();
        const fs::path v2_path = tmp.path / "live_v2.stseq";
        STRATUM_EXPECT_TRUE(scene::save_stseq(v2_path, make_full_v2_sequence()).has_value());

        // Capture a clean v1 save (no v2 sequence active)
        scene::SaveGameData v1_save{};
        {
            runtime::SimulationSession clean_sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.headless_audio = true;
            STRATUM_EXPECT_TRUE(clean_sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(clean_sim.load_scene_document(sdoc, tmp.path, false).has_value());
            STRATUM_EXPECT_TRUE(clean_sim.step_exact_ticks(2u).has_value());
            auto cap = clean_sim.capture_save_data();
            STRATUM_EXPECT_TRUE(cap.has_value());
            v1_save = std::move(*cap);
            clean_sim.shutdown();
        }

        // Now run live v2 sequence -> subtitles, param_overrides, PostFX are all active -> apply v1_save!
        {
            runtime::SimulationSession live_sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.headless_audio = true;
            STRATUM_EXPECT_TRUE(live_sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(live_sim.load_scene_document(sdoc, tmp.path, false).has_value());
            STRATUM_EXPECT_TRUE(live_sim.load_sequence(v2_path).has_value());
            STRATUM_EXPECT_TRUE(live_sim.play_sequence(true).has_value());
            STRATUM_EXPECT_TRUE(live_sim.step_exact_ticks(45u).has_value()); // t=0.75s: subtitle ON, DOF/letterbox ON, EmissiveGain/TintColor injected!

            STRATUM_EXPECT_TRUE(live_sim.ui().tree().find_by_name("__stratum_cine_sub_panel__").is_valid());
            STRATUM_EXPECT_TRUE(live_sim.sequence_player().cinematic_post_params().active);
            const ecs::Entity hero_ent = live_sim.entity_map().entities.at("HeroTarget");
            const auto* mc_before = live_sim.world().get<ecs::MaterialComponent>(hero_ent);
            STRATUM_EXPECT_TRUE(mc_before && !mc_before->param_overrides.empty());

            // Apply older v1 save -> ALL v2 residue must vanish immediately!
            STRATUM_EXPECT_TRUE(live_sim.apply_save_data(v1_save).has_value());
            STRATUM_EXPECT_FALSE(live_sim.ui().tree().find_by_name("__stratum_cine_sub_panel__").is_valid());
            STRATUM_EXPECT_FALSE(live_sim.sequence_player().cinematic_post_params().active);
            const auto* mc_after = live_sim.world().get<ecs::MaterialComponent>(hero_ent);
            STRATUM_EXPECT_TRUE(mc_after && mc_after->param_overrides.empty());
            live_sim.shutdown();
        }
    }

    // 5. DET2 v2 binary & JSON value_kind symmetry (invalid value_kind = 1 or 255 rejected everywhere!)
    {
        scene::SaveGameData base_save{};
        {
            const fs::path v2_path = tmp.path / "det2_vk.stseq";
            STRATUM_EXPECT_TRUE(scene::save_stseq(v2_path, make_full_v2_sequence()).has_value());
            runtime::SimulationSession sim;
            runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.headless_audio = true;
            STRATUM_EXPECT_TRUE(sim.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(sim.load_scene_document(make_test_scene(), tmp.path, false).has_value());
            STRATUM_EXPECT_TRUE(sim.load_sequence(v2_path).has_value());
            STRATUM_EXPECT_TRUE(sim.play_sequence(true).has_value());
            STRATUM_EXPECT_TRUE(sim.step_exact_ticks(30u).has_value());
            auto cap = sim.capture_save_data();
            STRATUM_EXPECT_TRUE(cap.has_value());
            base_save = std::move(*cap);
            sim.shutdown();
        }
        STRATUM_EXPECT_TRUE(base_save.meta.active_sequence.has_value() &&
                            !base_save.meta.active_sequence->active_material_params.empty());

        for (const uint8_t bad_vk : {uint8_t{1u}, uint8_t{255u}}) {
            scene::SaveGameData bad = base_save;
            bad.meta.active_sequence->active_material_params[0].value_kind = bad_vk;
            STRATUM_EXPECT_FALSE(scene::validate_save_data(bad).has_value());
            STRATUM_EXPECT_FALSE(scene::serialize_save_binary(bad).has_value());
        }

        // Tamper value_kind directly in serialized JSON -> must be rejected by deserialize_save_json!
        auto good_json = scene::serialize_save_json(base_save);
        STRATUM_EXPECT_TRUE(good_json.has_value());
        if (good_json) {
            std::string tampered = *good_json;
            const size_t pos = tampered.find("\"value_kind\": 0");
            STRATUM_EXPECT_TRUE(pos != std::string::npos);
            if (pos != std::string::npos) {
                tampered.replace(pos, 15u, "\"value_kind\": 1");
                STRATUM_EXPECT_FALSE(scene::deserialize_save_json(tampered).has_value());
            }
        }

        // Tamper value_kind directly in serialized DET2 binary AND re-stamp FNV-1a64 checksum so
        // checksum validation passes and decode_payload() itself must reject value_kind = 255!
        auto good_bin = scene::serialize_save_binary(base_save);
        STRATUM_EXPECT_TRUE(good_bin.has_value());
        if (good_bin && good_bin->size() >= scene::kSaveHeaderBytes) {
            std::vector<uint8_t> tampered_bin = *good_bin;
            const std::string needle = "EmissiveGain";
            auto it = std::find_end(tampered_bin.begin(), tampered_bin.end(),
                                    needle.begin(), needle.end());
            STRATUM_EXPECT_TRUE(it != tampered_bin.end());
            if (it != tampered_bin.end()) {
                const size_t vk_off = static_cast<size_t>(it - tampered_bin.begin()) + needle.size();
                STRATUM_EXPECT_TRUE(vk_off < tampered_bin.size());
                if (vk_off < tampered_bin.size()) {
                    STRATUM_EXPECT_EQ(tampered_bin[vk_off], 0u);
                    tampered_bin[vk_off] = 255u;

                    auto read_u32 = [&](size_t off) -> uint32_t {
                        return static_cast<uint32_t>(tampered_bin[off + 0u]) |
                               (static_cast<uint32_t>(tampered_bin[off + 1u]) << 8u) |
                               (static_cast<uint32_t>(tampered_bin[off + 2u]) << 16u) |
                               (static_cast<uint32_t>(tampered_bin[off + 3u]) << 24u);
                    };
                    auto read_u64 = [&](size_t off) -> uint64_t {
                        uint64_t v = 0ULL;
                        for (size_t i = 0u; i < 8u; ++i) {
                            v |= (static_cast<uint64_t>(tampered_bin[off + i]) << (i * 8u));
                        }
                        return v;
                    };
                    scene::SaveHeader hdr{};
                    std::memcpy(hdr.magic, tampered_bin.data(), 4u);
                    hdr.version = read_u32(4u);
                    hdr.scene_hash = read_u64(8u);
                    hdr.payload_bytes = static_cast<uint64_t>(tampered_bin.size() - scene::kSaveHeaderBytes);
                    hdr.timestamp_unix = read_u64(32u);
                    const std::span<const uint8_t> payload_span(
                        tampered_bin.data() + scene::kSaveHeaderBytes,
                        static_cast<size_t>(hdr.payload_bytes));
                    hdr.checksum_fnv1a64 = scene::compute_save_checksum(hdr, payload_span);
                    for (size_t i = 0u; i < 8u; ++i) {
                        tampered_bin[24u + i] = static_cast<uint8_t>((hdr.checksum_fnv1a64 >> (i * 8u)) & 0xFFu);
                    }
                    STRATUM_EXPECT_FALSE(scene::deserialize_save_binary(tampered_bin).has_value());
                }
            }
        }
    }

    // 6. MCP sequence.edit: atomic rollback on read-only target, JSON inline source, upsert_camera_rail_key, strict validation
    {
        const fs::path scene_path = tmp.path / "mcp_adv.stscene";
        const fs::path seq_good = tmp.path / "good.stseq";
        STRATUM_EXPECT_TRUE(scene::save_stscene(scene_path, make_test_scene()).has_value());
        STRATUM_EXPECT_TRUE(scene::save_stseq(seq_good, make_full_v2_sequence()).has_value());

        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.scene_path = scene_path;
        scfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        // Establish active sequence via valid edit
        {
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("path", seq_good.string());
            args.set("save", true);
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_camera_rail_key");
            op.set("time_sec", 0.5);
            scene::JsonValue pos = scene::JsonValue::make_array();
            pos.push_back(1.0); pos.push_back(2.0); pos.push_back(3.0);
            op.set("pos", std::move(pos));
            op.set("fov_deg", 54.0);
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            auto res = sess.call_tool("sequence.edit", args);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_EQ(res->find("tracks")->find("camera_rail")->number_val, 1.0);
            }
        }
        const auto before_fail = sess.call_tool("sequence.inspect", scene::JsonValue::make_object());
        STRATUM_EXPECT_TRUE(before_fail.has_value());
        const std::string before_name = before_fail ? before_fail->find("name")->string_val : "";

        // Disk-write failure rollback test (parent is a regular file so create_if_missing passes load,
        // then save_stseq fails INSIDE execute_and_push -> active sequence & undo depth MUST roll back!)
        {
            const fs::path blocker_file = tmp.path / "not_a_dir_blocker";
            {
                std::ofstream ofs(blocker_file, std::ios::binary | std::ios::trunc);
                ofs << "blocker";
            }
            const fs::path unwritable_path = blocker_file / "child.stseq";
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("path", unwritable_path.string());
            args.set("create_if_missing", true);
            args.set("save", true);
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set_meta");
            op.set("name", "ShouldRollback");
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            auto failed = sess.call_tool("sequence.edit", args);
            STRATUM_EXPECT_FALSE(failed.has_value());

            // Prior active session sequence MUST remain completely untouched!
            const auto after_fail = sess.call_tool("sequence.inspect", scene::JsonValue::make_object());
            STRATUM_EXPECT_TRUE(after_fail.has_value());
            if (after_fail) {
                STRATUM_EXPECT_EQ(after_fail->find("name")->string_val, before_name);
            }
        }

        // Inline JSON source support
        {
            const std::string json_src = scene::dump_json(scene::sequence_to_json(make_full_v2_sequence()));
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("source", json_src);
            args.set("save", false);
            scene::JsonValue ops = scene::JsonValue::make_array();
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set_meta");
            op.set("name", "EditedFromJsonSource");
            ops.push_back(std::move(op));
            args.set("ops", std::move(ops));
            auto res = sess.call_tool("sequence.edit", args);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_EQ(res->find("name")->string_val, std::string("EditedFromJsonSource"));
            }
        }

        // Strict argument validation (reject negative unsigneds, malformed arrays/tangents/enums)
        auto expect_edit_rejected = [&](scene::JsonValue bad_op) {
            scene::JsonValue args = scene::JsonValue::make_object();
            args.set("path", seq_good.string());
            args.set("save", false);
            scene::JsonValue ops = scene::JsonValue::make_array();
            ops.push_back(std::move(bad_op));
            args.set("ops", std::move(ops));
            STRATUM_EXPECT_FALSE(sess.call_tool("sequence.edit", args).has_value());
        };
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "set_meta"); op.set("version", -1.0);
            expect_edit_rejected(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_camera_rig_key"); op.set("time_sec", 0.5); op.set("shake_seed", -5.0);
            expect_edit_rejected(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_camera_rig_key"); op.set("time_sec", 0.5); op.set("pos", "not_an_array");
            expect_edit_rejected(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_post_process_key"); op.set("time_sec", 0.5); op.set("curve_mode", "bogus_curve");
            expect_edit_rejected(std::move(op));
        }
        {
            scene::JsonValue op = scene::JsonValue::make_object();
            op.set("op", "upsert_material_param_key");
            op.set("target_entity", "HeroTarget"); op.set("param_name", "Foo");
            op.set("time_sec", 0.5); op.set("value_kind", 1.0);
            expect_edit_rejected(std::move(op));
        }

        sess.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected in test_cinematic_sequencer_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
