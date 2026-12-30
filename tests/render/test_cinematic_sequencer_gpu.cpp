#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/editor/editor_app.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/mcp/mcp_server.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/engine_runtime.hpp"
#include "stratum/runtime/sequence_exporter.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / std::format("tmp_{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool ensure_host_vvl_layer_path() {
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available) {
        return true;
    }
    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    const fs::path manifest = fs::path(kHostVvlDir) / "VkLayer_khronos_validation.json";
    if (fs::is_regular_file(manifest, ec) && !ec) {
#if !defined(_WIN32)
        setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
#endif
        avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available;
    }
    return false;
}

MaterialGraph make_param_animated_v2_material() {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = "Rank12AnimParamMat";
    g.alpha_mode = 0u;

    MaterialNode n_tint{};
    n_tint.id = 1u;
    n_tint.kind = MaterialNodeKind::ColorParam;
    n_tint.name = "TintColor";
    n_tint.param_name = "TintColor";
    n_tint.vec4_val = {0.08f, 0.72f, 0.98f, 1.0f}; // cyan default

    MaterialNode n_gain{};
    n_gain.id = 2u;
    n_gain.kind = MaterialNodeKind::ScalarParam;
    n_gain.name = "EmissiveGain";
    n_gain.param_name = "EmissiveGain";
    n_gain.float_val = 0.35f;

    MaterialNode n_mul{};
    n_mul.id = 3u;
    n_mul.kind = MaterialNodeKind::Math;
    n_mul.name = "EmissiveMul";
    n_mul.math_op = MaterialMathOp::Mul;

    MaterialNode n_master{};
    n_master.id = 4u;
    n_master.kind = MaterialNodeKind::MasterPBR;
    n_master.name = "Master";
    n_master.master_metallic = 0.15f;
    n_master.master_roughness = 0.25f;

    g.nodes = {n_tint, n_gain, n_mul, n_master};
    g.links = {
        {1u, "rgb",   4u, "BaseColor"},
        {1u, "rgb",   3u, "a"},
        {2u, "value", 3u, "b"},
        {3u, "out",   4u, "Emissive"},
    };
    return g;
}

SceneDocument make_cine_test_scene(const fs::path& mat_rel_uri) {
    SceneDocument doc{};
    doc.name = "Rank12GpuCinematicScene";
    doc.settings.ambient = Float3{0.20f, 0.22f, 0.28f};

    SceneCamera main_cam{};
    main_cam.name = "MainCam";
    main_cam.pos = Float3{0.0f, 1.8f, 6.2f};
    main_cam.look_at = Float3{0.0f, 1.15f, 0.0f};
    main_cam.fov = 50.0f;
    main_cam.near_z = 0.1f;
    main_cam.far_z = 120.0f;
    main_cam.primary = true;
    doc.cameras.push_back(main_cam);

    SceneCamera hero_cam{};
    hero_cam.name = "HeroCam";
    hero_cam.pos = Float3{-2.2f, 1.5f, 4.4f};
    hero_cam.look_at = Float3{0.0f, 1.15f, 0.0f};
    hero_cam.fov = 42.0f;
    hero_cam.near_z = 0.1f;
    hero_cam.far_z = 120.0f;
    hero_cam.primary = false;
    doc.cameras.push_back(hero_cam);

    SceneLight sun{};
    sun.name = "Sun";
    sun.type = "directional";
    sun.dir = Float3{-0.4f, -0.9f, -0.35f};
    sun.color = Float3{1.0f, 0.96f, 0.92f};
    sun.intensity = 3.2f;
    sun.cast_shadows = true;
    doc.lights.push_back(sun);

    SceneEntity floor_e{};
    floor_e.name = "Ground";
    floor_e.mesh = "proc://plane";
    floor_e.scale = Float3{16.0f, 1.0f, 16.0f};
    SceneMaterial fm{};
    fm.albedo = Float4{0.34f, 0.36f, 0.42f, 1.0f};
    fm.roughness = 0.72f;
    floor_e.material = fm;
    doc.entities.push_back(floor_e);

    // High-contrast striped background pillars behind HeroSphere so DOF blur produces strong measurable delta!
    for (int i = -3; i <= 3; ++i) {
        SceneEntity pillar{};
        pillar.name = std::format("BgPillar_{}", i + 3);
        pillar.mesh = "proc://cube";
        pillar.pos = Float3{static_cast<float>(i) * 1.15f, 1.8f, -6.5f};
        pillar.scale = Float3{0.45f, 3.6f, 0.45f};
        SceneMaterial pm{};
        pm.albedo = (i % 2 == 0) ? Float4{0.95f, 0.92f, 0.85f, 1.0f} : Float4{0.08f, 0.10f, 0.14f, 1.0f};
        pm.roughness = 0.4f;
        pillar.material = pm;
        doc.entities.push_back(pillar);
    }

    SceneEntity hero{};
    hero.name = "HeroSphere";
    hero.mesh = "proc://sphere";
    hero.pos = Float3{0.0f, 1.15f, 0.0f};
    hero.scale = Float3{1.35f, 1.35f, 1.35f};
    if (!mat_rel_uri.empty()) {
        hero.material_graph_uri = mat_rel_uri.generic_string();
    }
    doc.entities.push_back(hero);

    return doc;
}

SequenceDocument make_gpu_cinematic_v2_sequence() {
    SequenceDocument seq{};
    seq.name = "Rank12GpuVerifySeq";
    seq.version = kCurrentSequenceSchemaVersion;
    seq.duration_sec = 1.2f;
    seq.loop = false;

    // Stationary camera framing HeroSphere cleanly in center so isolated DOF/Exposure/MaterialParam ROI assertions are exact!
    CameraRigKey r0{};
    r0.time_sec = 0.0f;
    r0.mode = CameraRigMode::Rail;
    r0.pos = Float3{0.0f, 1.6f, 5.2f};
    r0.look_at = Float3{0.0f, 1.15f, 0.0f};
    r0.look_at_entity = "HeroSphere";
    r0.fov_deg = 48.0f;
    r0.curve_mode = CurveInterpMode::Easing;
    r0.easing = SequenceEasing::Linear;

    CameraRigKey r1 = r0;
    r1.time_sec = 1.2f;
    seq.camera_rig = {r0, r1};

    // PostProcess: t=0.0 black fade-in (0.96) + 2.39:1 letterbox + DOF off
    //              t=0.40 fade cleared (0.0) + 2.39:1 letterbox + DOF off + baseline exposure (0.8)
    //              t=0.60 fade cleared (0.0) + 2.39:1 letterbox + DOF STRONG (aperture=8.5, focus=1.8) + same exposure (0.8)
    //              t=0.80 fade cleared (0.0) + 2.39:1 letterbox + DOF off + HIGH exposure (1.9)
    //              t=1.20 fade cleared (0.0) + 2.39:1 letterbox + DOF off + exposure (1.0)
    PostProcessKey p0{};
    p0.time_sec = 0.0f;
    p0.exposure = 0.8f;
    p0.dof_focus_dist = 1.8f;
    p0.dof_aperture = 0.0f;
    p0.dof_focal_length = 85.0f;
    p0.bloom_intensity = 0.4f;
    p0.letterbox_aspect = 2.39f;
    p0.fade_rgba = Float4{0.0f, 0.0f, 0.0f, 0.96f};
    p0.curve_mode = CurveInterpMode::Easing;
    p0.easing = SequenceEasing::Linear;

    PostProcessKey p1 = p0;
    p1.time_sec = 0.4f;
    p1.exposure = 0.8f;
    p1.dof_aperture = 0.0f;
    p1.fade_rgba = Float4{0.0f, 0.0f, 0.0f, 0.0f};

    PostProcessKey p2 = p1;
    p2.time_sec = 0.6f;
    p2.exposure = 0.8f;
    p2.dof_focus_dist = 1.8f;
    p2.dof_aperture = 8.5f;
    p2.dof_focal_length = 85.0f;

    PostProcessKey p3 = p1;
    p3.time_sec = 0.8f;
    p3.exposure = 1.9f;
    p3.dof_aperture = 0.0f;

    PostProcessKey p4 = p1;
    p4.time_sec = 1.2f;
    p4.exposure = 1.0f;
    p4.dof_aperture = 0.0f;
    seq.post_process_keys = {p0, p1, p2, p3, p4};

    // MaterialParamTrack animating Rank 11 .stmat v2 TintColor (cyan on t<=0.8 -> vivid red at t>=1.0)
    MaterialParamTrack tint_tr{};
    tint_tr.target_entity = "HeroSphere";
    tint_tr.param_name = "TintColor";
    tint_tr.value_kind = 3u; // Vec4/Color
    tint_tr.keys = {
        MaterialParamKey{0.0f, Float4{0.06f, 0.72f, 0.98f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{0.8f, Float4{0.06f, 0.72f, 0.98f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{1.05f, Float4{0.98f, 0.10f, 0.06f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{1.2f, Float4{0.98f, 0.10f, 0.06f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
    };
    seq.material_param_tracks.push_back(std::move(tint_tr));

    MaterialParamTrack gain_tr{};
    gain_tr.target_entity = "HeroSphere";
    gain_tr.param_name = "EmissiveGain";
    gain_tr.value_kind = 0u; // Scalar
    gain_tr.keys = {
        MaterialParamKey{0.0f, Float4{0.35f, 0.0f, 0.0f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{0.8f, Float4{0.35f, 0.0f, 0.0f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{1.05f, Float4{1.65f, 0.0f, 0.0f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
        MaterialParamKey{1.2f, Float4{1.65f, 0.0f, 0.0f, 1.0f}, SequenceEasing::Linear, {}, CurveInterpMode::Easing},
    };
    seq.material_param_tracks.push_back(std::move(gain_tr));

    // Timed Subtitle: OFF at t=0.0..0.3, ON at t=0.35..0.95, OFF at t=1.0..1.2
    SubtitleEntry sub{};
    sub.start_sec = 0.35f;
    sub.end_sec = 0.95f;
    sub.speaker = "Commander";
    sub.text = "CINEMATIC SUBTITLE VERIFIED";
    sub.color = Float4{1.0f, 0.98f, 0.90f, 1.0f};
    seq.subtitles.push_back(sub);

    return seq;
}

double roi_mean_rgb(const std::vector<uint8_t>& rgba,
                    uint32_t w,
                    uint32_t h,
                    uint32_t x0,
                    uint32_t y0,
                    uint32_t x1,
                    uint32_t y1,
                    double& out_r,
                    double& out_g,
                    double& out_b) {
    out_r = out_g = out_b = 0.0;
    const uint32_t cx0 = std::min(x0, w);
    const uint32_t cx1 = std::min(x1, w);
    const uint32_t cy0 = std::min(y0, h);
    const uint32_t cy1 = std::min(y1, h);
    uint64_t n = 0u;
    for (uint32_t y = cy0; y < cy1; ++y) {
        for (uint32_t x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            out_r += rgba[o + 0u];
            out_g += rgba[o + 1u];
            out_b += rgba[o + 2u];
            ++n;
        }
    }
    if (n > 0u) {
        out_r /= static_cast<double>(n);
        out_g /= static_cast<double>(n);
        out_b /= static_cast<double>(n);
    }
    return (out_r + out_g + out_b) / 3.0;
}

double roi_mae(const std::vector<uint8_t>& a,
               const std::vector<uint8_t>& b,
               uint32_t w,
               uint32_t h,
               uint32_t x0,
               uint32_t y0,
               uint32_t x1,
               uint32_t y1) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    const uint32_t cx0 = std::min(x0, w);
    const uint32_t cx1 = std::min(x1, w);
    const uint32_t cy0 = std::min(y0, h);
    const uint32_t cy1 = std::min(y1, h);
    double sum = 0.0;
    uint64_t n = 0u;
    for (uint32_t y = cy0; y < cy1; ++y) {
        for (uint32_t x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            sum += std::abs(static_cast<double>(a[o + 0u]) - static_cast<double>(b[o + 0u]));
            sum += std::abs(static_cast<double>(a[o + 1u]) - static_cast<double>(b[o + 1u]));
            sum += std::abs(static_cast<double>(a[o + 2u]) - static_cast<double>(b[o + 2u]));
            ++n;
        }
    }
    return n > 0u ? (sum / static_cast<double>(n * 3u)) : 0.0;
}

uint64_t count_bright_pixels(const std::vector<uint8_t>& rgba,
                             uint32_t w,
                             uint32_t h,
                             uint32_t x0,
                             uint32_t y0,
                             uint32_t x1,
                             uint32_t y1,
                             uint8_t thresh) {
    uint64_t cnt = 0u;
    const uint32_t cx0 = std::min(x0, w);
    const uint32_t cx1 = std::min(x1, w);
    const uint32_t cy0 = std::min(y0, h);
    const uint32_t cy1 = std::min(y1, h);
    for (uint32_t y = cy0; y < cy1; ++y) {
        for (uint32_t x = cx0; x < cx1; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            if (rgba[o + 0u] >= thresh && rgba[o + 1u] >= thresh && rgba[o + 2u] >= thresh) {
                ++cnt;
            }
        }
    }
    return cnt;
}

void run_gpu_cinematic_pass(const rhi::VkDeviceSelection& dev_sel,
                            std::string_view gpu_tag,
                            const fs::path& tmp_dir,
                            bool vvl_available) {
    const fs::path gpu_dir = tmp_dir / std::string(gpu_tag);
    const fs::path mat_path = gpu_dir / "anim_v2.stmat";
    const fs::path scene_path = gpu_dir / "cine_scene.stscene";
    const fs::path seq_path = gpu_dir / "cine_seq.stseq";

    STRATUM_EXPECT_TRUE(save_stmat(mat_path, make_param_animated_v2_material()).has_value());
    STRATUM_EXPECT_TRUE(save_stscene(scene_path, make_cine_test_scene("anim_v2.stmat")).has_value());
    STRATUM_EXPECT_TRUE(save_stseq(seq_path, make_gpu_cinematic_v2_sequence()).has_value());

    // 1. Live export_sequence_frames deterministic repeat-run hash parity UNDER VVL + SyncVal!
    {
        runtime::SequenceExportConfig ecfg{};
        ecfg.scene_path = scene_path;
        ecfg.sequence_path = seq_path;
        ecfg.out_dir = gpu_dir / "export_a";
        ecfg.fps = 24u;
        ecfg.start_sec = 0.0f;
        ecfg.end_sec = 0.5f;
        ecfg.width = 480u;
        ecfg.height = 270u;
        ecfg.backend = rhi::RhiBackendKind::Vulkan;
        ecfg.device_selection = dev_sel;
        ecfg.nextgen = true;
        ecfg.warmup_frames = 2u;
        ecfg.write_manifest = true;
        ecfg.enable_validation = true;
        ecfg.require_validation = vvl_available;
        ecfg.enable_sync_validation = true;

        auto r1 = runtime::export_sequence_frames(ecfg);
        STRATUM_EXPECT_TRUE(r1.has_value());
        if (!r1) return;
        STRATUM_EXPECT_EQ(r1->backend_name, std::string("vulkan"));
        STRATUM_EXPECT_EQ(r1->frames.size(), 13u);
        STRATUM_EXPECT_TRUE(fs::exists(r1->manifest_path));

        ecfg.out_dir = gpu_dir / "export_b";
        auto r2 = runtime::export_sequence_frames(ecfg);
        STRATUM_EXPECT_TRUE(r2.has_value());
        if (!r2) return;
        STRATUM_EXPECT_EQ(r1->combined_frames_hash, r2->combined_frames_hash);
        for (size_t i = 0u; i < r1->frames.size(); ++i) {
            STRATUM_EXPECT_EQ(r1->frames[i].rgba_fnv1a64, r2->frames[i].rgba_fnv1a64);
            STRATUM_EXPECT_EQ(r1->frames[i].state_hash, r2->frames[i].state_hash);
        }
        std::printf("[CinematicGPU %.*s] Repeat export parity OK (%zu frames, hash=0x%016llx)\n",
                    static_cast<int>(gpu_tag.size()), gpu_tag.data(),
                    r1->frames.size(), static_cast<unsigned long long>(r1->combined_frames_hash));
    }

    // 2. Direct live EngineRuntime verification of Letterbox, Fade, Exposure, DOF toggle, Subtitles,
    //    and live .stmat v2 MaterialParamTrack animation with ZERO shader recompiles + 0 VVL/SyncVal hazards!
    {
        runtime::EngineRuntime rt;
        runtime::RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 480u;
        rcfg.height = 270u;
        rcfg.enable_validation = true;
        rcfg.require_validation = vvl_available;
        rcfg.enable_sync_validation = true;
        rcfg.device_selection = dev_sel;
        rcfg.nextgen = true;
        rcfg.enable_audio = false;
        rcfg.headless_audio = true;
        rcfg.scene_path = scene_path;

        STRATUM_EXPECT_TRUE(rt.init(rcfg).has_value());
        STRATUM_EXPECT_TRUE(rt.load_sequence(seq_path).has_value());

        const uint64_t glslc_before = material_glslc_invocation_count();

        auto capture_at = [&](float t_sec, std::vector<uint8_t>& out_rgba, uint32_t& out_w, uint32_t& out_h) {
            STRATUM_EXPECT_TRUE(rt.seek_sequence(t_sec, false).has_value());
            STRATUM_EXPECT_TRUE(rt.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(rt.readback_rgba8(out_rgba, out_w, out_h).has_value());
        };

        std::vector<uint8_t> f_fade, f_base_nodof, f_withdof, f_highexp, f_red_nosub;
        uint32_t rw = 0u, rh = 0u;
        capture_at(0.0f, f_fade, rw, rh);        // fade=0.96, letterbox=2.39, sub OFF, cyan, DOF=0
        capture_at(0.40f, f_base_nodof, rw, rh); // fade=0.0, letterbox=2.39, sub ON, cyan, exposure=0.8, DOF=0
        capture_at(0.60f, f_withdof, rw, rh);    // fade=0.0, letterbox=2.39, sub ON, cyan, exposure=0.8, DOF=8.5
        capture_at(0.80f, f_highexp, rw, rh);    // fade=0.0, letterbox=2.39, sub ON, cyan, exposure=1.9, DOF=0
        capture_at(1.10f, f_red_nosub, rw, rh);  // fade=0.0, letterbox=2.39, sub OFF, vivid red, exposure~1.2, DOF=0

        // ZERO glslc recompiles during MaterialParamTrack animation!
        STRATUM_EXPECT_EQ(material_glslc_invocation_count(), glslc_before);

        // (a) 2.39:1 Letterbox top bar (row y=4) MUST be strictly pure black (0, 0, 0)
        for (uint32_t x = 0u; x < rw; ++x) {
            const size_t o = (4u * rw + x) * 4u;
            STRATUM_EXPECT_EQ(f_base_nodof[o + 0u], 0u);
            STRATUM_EXPECT_EQ(f_base_nodof[o + 1u], 0u);
            STRATUM_EXPECT_EQ(f_base_nodof[o + 2u], 0u);
        }

        // (b) Fade-in: center scene interior brightens dramatically from t=0.0 -> t=0.40
        double r0, g0, b0, r1, g1, b1;
        const double luma_fade = roi_mean_rgb(f_fade, rw, rh, 120u, 80u, 360u, 190u, r0, g0, b0);
        const double luma_open = roi_mean_rgb(f_base_nodof, rw, rh, 120u, 80u, 360u, 190u, r1, g1, b1);
        STRATUM_EXPECT_TRUE(luma_fade < 22.0);
        STRATUM_EXPECT_TRUE(luma_open > luma_fade + 30.0);

        // (c) MaterialParamTrack live .stmat v2 animation: HeroSphere center shifts from cyan -> vivid red!
        double cr, cg, cb, rr, rg, rb;
        (void)roi_mean_rgb(f_base_nodof, rw, rh, 210u, 105u, 270u, 165u, cr, cg, cb);
        (void)roi_mean_rgb(f_red_nosub, rw, rh, 210u, 105u, 270u, 165u, rr, rg, rb);
        STRATUM_EXPECT_TRUE(rr > cr + 35.0);

        // (d) Subtitles: strictly inside bottom 2.39:1 letterbox bar (y=238..268), bright text when ON and 0 when OFF!
        const uint64_t sub_on_px = count_bright_pixels(f_base_nodof, rw, rh, 60u, 238u, 420u, 268u, 150u);
        const uint64_t sub_off_px = count_bright_pixels(f_red_nosub, rw, rh, 60u, 238u, 420u, 268u, 150u);
        STRATUM_EXPECT_TRUE(sub_on_px >= 60u);
        STRATUM_EXPECT_EQ(sub_off_px, 0ULL);

        // (e) Real sequencer-driven DOF (t=0.40 aperture=0 vs t=0.60 aperture=8.5, identical exposure/camera/material!)
        const double dof_delta = roi_mae(f_base_nodof, f_withdof, rw, rh, 40u, 60u, 440u, 210u);
        STRATUM_EXPECT_TRUE(dof_delta > 0.6);

        // (f) Real sequencer-driven Exposure ramp (t=0.40 exp=0.8 vs t=0.80 exp=1.9, identical camera/DOF/material!)
        double er0, eg0, eb0, er1, eg1, eb1;
        const double l_exp1 = roi_mean_rgb(f_base_nodof, rw, rh, 80u, 70u, 400u, 200u, er0, eg0, eb0);
        const double l_exp2 = roi_mean_rgb(f_highexp, rw, rh, 80u, 70u, 400u, 200u, er1, eg1, eb1);
        STRATUM_EXPECT_TRUE(l_exp2 > l_exp1 + 12.0);

        // (f) ZERO VVL & ZERO SyncVal errors on this GPU!
        const auto vrep = rt.renderer().context().validation_report();
        std::printf("[CinematicGPU %.*s] vvl=%s syncval=%s vvl_err=%llu sync_err=%llu dof_mae=%.2f sub_px=%llu\n",
                    static_cast<int>(gpu_tag.size()), gpu_tag.data(),
                    vrep.validation_enabled ? "on" : "off",
                    vrep.sync_validation_enabled ? "on" : "off",
                    static_cast<unsigned long long>(vrep.error_count),
                    static_cast<unsigned long long>(vrep.sync_error_count),
                    dof_delta,
                    static_cast<unsigned long long>(sub_on_px));
        if (vvl_available) {
            STRATUM_EXPECT_TRUE(vrep.validation_enabled);
            STRATUM_EXPECT_TRUE(vrep.sync_validation_enabled);
        }
        STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
        STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);
        STRATUM_EXPECT_TRUE(rt.renderer().context().check_validation_errors().has_value());

        rt.shutdown();
    }
}

} // namespace

STRATUM_TEST(cinematic_sequencer_gpu_multigpu_vvl_syncval) {
    TempDirGuard tmp("cine_gpu_multi");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    const auto gpus_res = rhi::enumerate_vulkan_devices();
    STRATUM_EXPECT_TRUE(gpus_res.has_value());
    if (!gpus_res || gpus_res->empty()) {
        return;
    }

    uint32_t tested_gpus = 0u;
    for (size_t i = 0u; i < gpus_res->size(); ++i) {
        if (!(*gpus_res)[i].meets_minimum_requirements) {
            continue;
        }
        rhi::VkDeviceSelection sel{};
        sel.gpu_index = static_cast<int32_t>(i);
        const std::string tag = std::format("gpu{}", i);
        std::printf("[CinematicSequencerGPU] Running VVL+SyncVal pass on GPU%zu: %s\n",
                    i, (*gpus_res)[i].device_name.c_str());
        run_gpu_cinematic_pass(sel, tag, tmp.path, vvl_avail);
        ++tested_gpus;
    }
    STRATUM_EXPECT_TRUE(tested_gpus >= 1u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cinematic_sequencer_cli_showcase_mcp_stdio_and_editor_captures) {
    TempDirGuard tmp("cine_cli_mcp_ed");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    // 1. Live CLI `stratum render-sequence` on Aether Citadel Courtyard v2 showcase (repeat-run determinism!)
#if defined(STRATUM_SOURCE_DIR) && defined(STRATUM_CLI_PATH)
    {
        const fs::path citadel_scene = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene";
        const fs::path citadel_v2_seq = fs::path(STRATUM_SOURCE_DIR) / "samples" / "aether_citadel" / "sequences" / "citadel_cinematic_v2.stseq";
        const fs::path out_a = tmp.path / "citadel_run_a";
        const fs::path out_b = tmp.path / "citadel_run_b";

        auto run_cli_export = [&](const fs::path& out_dir, std::string& out_json) {
            const std::vector<std::string> args = {
                "render-sequence",
                citadel_scene.string(),
                "--sequence", citadel_v2_seq.string(),
                "--out-dir", out_dir.string(),
                "--fps", "24",
                "--start", "0.0",
                "--end", "0.45",
                "--width", "480",
                "--height", "270",
                "--nextgen",
                "--warmup", "2",
                "--manifest",
                "--json"
            };
            auto rc = core::os_run_process(STRATUM_CLI_PATH, args, &out_json);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        };

        std::string out_a_str, out_b_str;
        run_cli_export(out_a, out_a_str);
        run_cli_export(out_b, out_b_str);

        auto extract_json_obj = [](const std::string& raw) -> Result<JsonValue> {
            const size_t pos = raw.find('{');
            if (pos == std::string::npos) {
                return std::unexpected(make_error(ErrorCode::ParseError, "No JSON object in CLI output"));
            }
            return parse_json(std::string_view(raw).substr(pos));
        };

        const auto ja = extract_json_obj(out_a_str);
        const auto jb = extract_json_obj(out_b_str);
        STRATUM_EXPECT_TRUE(ja.has_value() && jb.has_value());
        if (ja && jb) {
            STRATUM_EXPECT_EQ(ja->find("combined_frames_hash")->string_val,
                              jb->find("combined_frames_hash")->string_val);
            STRATUM_EXPECT_TRUE(ja->find("frame_count")->number_val >= 11.0);
        }
        STRATUM_EXPECT_TRUE(fs::exists(out_a / "frame_000001.png"));
        STRATUM_EXPECT_TRUE(fs::exists(out_a / "manifest.json"));
        // Also verify manifest.json on disk is pure valid JSON and matches stdout combined_frames_hash
        {
            std::ifstream ifs(out_a / "manifest.json", std::ios::binary);
            std::string mtext((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            auto jm = parse_json(mtext);
            STRATUM_EXPECT_TRUE(jm.has_value() && ja.has_value());
            if (jm && ja) {
                STRATUM_EXPECT_EQ(jm->find("combined_frames_hash")->string_val,
                                  ja->find("combined_frames_hash")->string_val);
            }
        }
    }
#endif

    // 2. Live stdio JSON-RPC 2.0 MCP Server: tools/list == 29, sequence.inspect, sequence.edit!
    {
        const fs::path seq_path = tmp.path / "stdio_v2.stseq";
        const fs::path scene_path = tmp.path / "stdio_scene.stscene";
        STRATUM_EXPECT_TRUE(save_stseq(seq_path, make_gpu_cinematic_v2_sequence()).has_value());
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, make_cine_test_scene({})).has_value());

        mcp::AuthoringSession sess;
        sess.set_gpu_backend(mcp::create_vulkan_mcp_backend());
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.scene_path = scene_path;
        scfg.headless = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        mcp::McpServer srv(sess);
        std::ostringstream reqs;
        reqs << R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"r12","version":"1.0"}}})" << "\n";
        reqs << R"({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}})" << "\n";
        reqs << std::format(R"({{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"sequence.inspect","arguments":{{"path":"{}","time_sec":0.5,"fps":24}}}}}})",
                            seq_path.generic_string()) << "\n";
        reqs << std::format(R"({{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"sequence.edit","arguments":{{"path":"{}","save":true,"ops":[{{"op":"upsert_subtitle","start_sec":1.0,"end_sec":1.18,"speaker":"AI","text":"Stdio edit ok."}}]}}}}}})",
                            seq_path.generic_string()) << "\n";

        std::istringstream in(reqs.str());
        std::ostringstream out;
        STRATUM_EXPECT_EQ(srv.serve(in, out), 0);

        std::istringstream resp_lines(out.str());
        std::string line;
        std::vector<JsonValue> responses;
        while (std::getline(resp_lines, line)) {
            if (line.empty()) continue;
            auto pj = parse_json(line);
            STRATUM_EXPECT_TRUE(pj.has_value());
            if (pj) responses.push_back(std::move(*pj));
        }
        STRATUM_EXPECT_EQ(responses.size(), 4u);
        if (responses.size() == 4u) {
            const auto* tools = responses[1].find("result") ? responses[1].find("result")->find("tools") : nullptr;
            STRATUM_EXPECT_TRUE(tools && tools->is_array() && tools->array_val.size() == 29u);
            STRATUM_EXPECT_TRUE(responses[2].find("result") != nullptr);
            STRATUM_EXPECT_TRUE(responses[3].find("result") != nullptr);
        }
        auto edited = load_stseq(seq_path);
        STRATUM_EXPECT_TRUE(edited.has_value() && edited->subtitles.size() == 2u);
        sess.shutdown();
    }

    // 3. Headless EditorApp captures at BOTH 1280x720 AND 960x600 with Timeline + Curve Editor open!
    {
        const fs::path scene_path = tmp.path / "ed_scene.stscene";
        const fs::path seq_path = tmp.path / "ed_seq.stseq";
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, make_cine_test_scene({})).has_value());
        STRATUM_EXPECT_TRUE(save_stseq(seq_path, make_gpu_cinematic_v2_sequence()).has_value());

        for (const auto [w, h] : std::vector<std::pair<uint32_t, uint32_t>>{{1280u, 720u}, {960u, 600u}}) {
            editor::EditorApp app;
            editor::EditorConfig ecfg{};
            ecfg.scene_path = scene_path;
            ecfg.headless = true;
            ecfg.width = w;
            ecfg.height = h;
            ecfg.enable_validation = vvl_avail;
            ecfg.open_timeline = true;
            ecfg.open_curve_editor = (w == 960u);
            ecfg.open_sequence_path = seq_path;
            ecfg.initial_timeline_time_sec = 0.5f;

            STRATUM_EXPECT_TRUE(app.init(ecfg).has_value());
            STRATUM_EXPECT_TRUE(app.is_timeline_editor_visible());
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
            STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

            const fs::path out_png = tmp.path / std::format("ed_{}x{}.png", w, h);
            STRATUM_EXPECT_TRUE(app.runtime().dump_png(out_png).has_value());
            STRATUM_EXPECT_TRUE(fs::exists(out_png));

            const auto vrep = app.runtime().renderer().context().validation_report();
            STRATUM_EXPECT_EQ(vrep.error_count, 0ULL);
            STRATUM_EXPECT_EQ(vrep.sync_error_count, 0ULL);
            app.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected in test_cinematic_sequencer_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
