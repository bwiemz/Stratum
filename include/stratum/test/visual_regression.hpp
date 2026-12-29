#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/image_regression.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::ui {
class FontAtlas;
class UiContext;
class UiDrawList;
} // namespace stratum::ui

namespace stratum::test {

struct RoiRect {
    std::string name;
    uint32_t x = 0u;
    uint32_t y = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;

    // Optional per-ROI threshold overrides (< 0 means inherit parent threshold)
    double min_psnr_db = -1.0;
    double min_ssim = -1.0;
    double max_rmse = -1.0;
    int32_t max_channel_delta = -1;
    double max_outlier_pixel_fraction = -1.0;
    double min_mean_luma = -1.0;
};

struct VisualThresholds {
    double min_psnr_db = 42.0;
    double min_ssim = 0.995;
    double max_rmse = 2.0;
    uint32_t max_channel_delta = 32u;
    uint8_t outlier_channel_threshold = 4u;
    double max_outlier_pixel_fraction = 0.01;
    double min_mean_luma = 8.0;
};

struct VisualMetrics {
    bool dimensions_match = false;
    uint32_t actual_width = 0u;
    uint32_t actual_height = 0u;
    uint32_t golden_width = 0u;
    uint32_t golden_height = 0u;
    double psnr_db = 0.0;
    double ssim = 0.0;
    double rmse = 0.0;
    double mae = 0.0;
    uint8_t max_channel_delta = 0u;
    uint8_t outlier_channel_threshold = 4u;
    double outlier_pixel_fraction = 0.0;
    double mean_luma_actual = 0.0;
    double mean_luma_golden = 0.0;
    uint64_t pixel_count = 0ULL;
    uint64_t outlier_pixel_count = 0ULL;
};

struct RoiEvalResult {
    std::string name;
    RoiRect rect{};
    VisualMetrics metrics{};
    bool passed = false;
    std::string failure_reason;
};

struct GoldenCameraOverride {
    Float3 pos{0.0f, 3.5f, 8.0f};
    Float3 look_at{0.0f, 1.0f, 0.0f};
    float fov = 50.0f;
    float near_z = 0.1f;
    float far_z = 250.0f;
};

struct GoldenCaseSpec {
    std::string name;
    std::string scene_type = "procedural"; // "procedural" | "file"
    std::string scene_id;                  // canonical procedural scene id
    std::string scene_path;                // relative path to .stscene (when scene_type == "file")
    uint64_t seed = 1337ULL;
    uint32_t width = 640u;
    uint32_t height = 360u;
    uint32_t frames = 1u;
    uint32_t sim_ticks = 0u;               // Fixed-dt (1/60s) simulation ticks to step before capture
    std::string backend = "all";           // "all" | "software" | "vulkan" | "opengl"
    std::string debug_view_mode = "lit";   // "lit" | "normals" | "wireframe" | "albedo" | ...
    bool enable_ui_overlay = false;
    bool enable_nextgen = false;
    bool enable_ddgi = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    bool enable_cloth_hair = false;
    bool enable_bloom = false;
    bool enable_taa = false;
    std::optional<GoldenCameraOverride> camera;
    std::string golden_path;               // Default / Software golden (.png or .ppm) relative to manifest dir
    std::string vulkan_golden_path;        // Vulkan-native golden (.png or .ppm) relative to manifest dir
    std::string opengl_golden_path;        // OpenGL-native golden (.png or .ppm) relative to manifest dir
    VisualThresholds thresholds{};         // Software-RHI (deterministic CPU) thresholds
    VisualThresholds vulkan_thresholds{    // Hardware Vulkan (Blackwell / RADV) native golden thresholds
        .min_psnr_db = 36.0,
        .min_ssim = 0.990,
        .max_rmse = 4.5,
        .max_channel_delta = 128u,
        .outlier_channel_threshold = 6u,
        .max_outlier_pixel_fraction = 0.02,
        .min_mean_luma = 8.0
    };
    VisualThresholds vulkan_software_thresholds{ // Software Vulkan (Lavapipe/CPU ICD) calibrated thresholds
        .min_psnr_db = 30.0,
        .min_ssim = 0.970,
        .max_rmse = 8.5,
        .max_channel_delta = 160u,
        .outlier_channel_threshold = 8u,
        .max_outlier_pixel_fraction = 0.04,
        .min_mean_luma = 8.0
    };
    VisualThresholds opengl_thresholds{    // Native OpenGL 4.6 (NVIDIA / radeonsi / llvmpipe) golden thresholds
        .min_psnr_db = 36.0,
        .min_ssim = 0.990,
        .max_rmse = 4.5,
        .max_channel_delta = 128u,
        .outlier_channel_threshold = 6u,
        .max_outlier_pixel_fraction = 0.02,
        .min_mean_luma = 8.0
    };
    VisualThresholds gpu_thresholds{       // Fallback cross-backend GPU thresholds (bounded, zero loopholes)
        .min_psnr_db = 28.0,
        .min_ssim = 0.940,
        .max_rmse = 11.0,
        .max_channel_delta = 160u,
        .outlier_channel_threshold = 12u,
        .max_outlier_pixel_fraction = 0.06,
        .min_mean_luma = 8.0
    };
    std::vector<RoiRect> rois;
};

struct GoldenManifest {
    uint32_t version = 1u;
    std::string description;
    std::vector<GoldenCaseSpec> cases;
};

struct VisualDiffArtifactPaths {
    std::filesystem::path actual_path;
    std::filesystem::path diff_path;
    std::filesystem::path heatmap_path;
};

struct VisualCaseResult {
    std::string name;
    std::string backend;
    uint32_t width = 0u;
    uint32_t height = 0u;
    VisualMetrics metrics{};
    bool self_consistency_checked = false;
    bool self_consistency_passed = true;
    VisualMetrics self_consistency_metrics{};
    std::vector<RoiEvalResult> roi_results;
    uint64_t vk_validation_errors = 0ULL;
    uint64_t vk_sync_errors = 0ULL;
    uint64_t vk_validation_warnings = 0ULL;
    bool vk_validation_enabled = false;
    bool vk_sync_validation_enabled = false;
    bool updated_golden = false;
    bool passed = false;
    std::vector<std::string> failure_reasons;
    std::string diff_path;
    std::string actual_path;
    std::string golden_path;
    std::string heatmap_path;
};

struct VisualTestReport {
    std::string manifest_path;
    std::string backend;
    bool sync_validation_requested = false;
    bool update_golden = false;
    uint32_t total_cases = 0u;
    uint32_t passed_cases = 0u;
    uint32_t failed_cases = 0u;
    uint64_t total_vk_validation_errors = 0ULL;
    uint64_t total_vk_sync_errors = 0ULL;
    uint64_t leaked_bytes_after_teardown = 0ULL;
    bool passed = false;
    std::vector<VisualCaseResult> cases;
};

struct VisualEvalOptions {
    std::filesystem::path diff_dir;
    bool update_golden = false;
    bool always_write_diffs = false;
    bool use_gpu_thresholds = false;
    bool require_validation = false;
    bool require_sync_validation = false;
    bool is_software_vulkan = false;
    uint32_t diff_amplify = 4u;
    std::vector<std::filesystem::path> plugin_paths;
    bool auto_discover_plugins = true;
};

// Loads or saves a lossless visual image (.png or .ppm based on path extension).
[[nodiscard]] Result<PpmImage> load_visual_image(const std::filesystem::path& path);
[[nodiscard]] Status save_visual_image(const std::filesystem::path& path, const PpmImage& img);

// Converts packed RGBA8 buffer into RGB24 PpmImage.
[[nodiscard]] Result<PpmImage> ppm_from_rgba8(std::span<const uint8_t> rgba8,
                                              uint32_t width,
                                              uint32_t height);

// Computes perceptual & diagnostic visual regression metrics (PSNR, SSIM in [0,1], RMSE,
// MAE, max_channel_delta, outlier_pixel_fraction) over the full image or an optional ROI.
[[nodiscard]] VisualMetrics compute_visual_metrics(
    const PpmImage& actual,
    const PpmImage& golden,
    uint8_t outlier_channel_threshold = 4u,
    const std::optional<RoiRect>& roi = std::nullopt) noexcept;

// Generates an amplified thermal-colormap diff heatmap over a dimmed scene silhouette.
[[nodiscard]] Result<PpmImage> generate_diff_heatmap(
    const PpmImage& actual,
    const PpmImage& golden,
    uint32_t amplify = 4u,
    std::span<const RoiEvalResult> rois = {});

// Generates a labeled side-by-side comparison PPM: [ Actual | Golden | 4x Amplified Diff ].
[[nodiscard]] Result<PpmImage> generate_side_by_side_comparison(
    const PpmImage& actual,
    const PpmImage& golden,
    uint32_t amplify = 4u,
    std::span<const RoiEvalResult> rois = {});

// Writes actual, side-by-side comparison, and standalone heatmap PPMs to `diff_dir`.
[[nodiscard]] Result<VisualDiffArtifactPaths> write_visual_diff_artifacts(
    const std::filesystem::path& diff_dir,
    std::string_view case_name,
    std::string_view backend,
    const PpmImage& actual,
    const PpmImage& golden,
    uint32_t amplify = 4u,
    std::span<const RoiEvalResult> rois = {});

// Evaluates a rendered image against a GoldenCaseSpec (thresholds, ROIs, optional GPU
// self-consistency, Vulkan validation/sync error counts, --update-golden, and diff artifacts).
[[nodiscard]] VisualCaseResult evaluate_visual_case(
    const GoldenCaseSpec& spec,
    const std::filesystem::path& manifest_dir,
    std::string_view backend_name,
    const PpmImage& actual,
    const VisualEvalOptions& opts = {},
    uint64_t vk_validation_errors = 0ULL,
    uint64_t vk_sync_errors = 0ULL,
    uint64_t vk_validation_warnings = 0ULL,
    bool vk_validation_enabled = false,
    bool vk_sync_validation_enabled = false,
    const PpmImage* second_frame_for_consistency = nullptr);

// Golden manifest JSON persistence & path helpers.
[[nodiscard]] Result<GoldenManifest> load_golden_manifest(const std::filesystem::path& path);
[[nodiscard]] Status save_golden_manifest(const std::filesystem::path& path,
                                          const GoldenManifest& manifest);
[[nodiscard]] std::filesystem::path resolve_golden_image_path(
    const GoldenCaseSpec& spec,
    const std::filesystem::path& manifest_dir,
    std::string_view backend_name = "software");

// Structured RFC-8259 JSON report formatting & file persistence.
[[nodiscard]] scene::JsonValue visual_report_to_json(const VisualTestReport& report);
[[nodiscard]] std::string format_visual_report_json(const VisualTestReport& report, int indent = 2);
[[nodiscard]] Status write_visual_report_json(const std::filesystem::path& path,
                                              const VisualTestReport& report);

// Canonical deterministic golden scene builders (pure CPU, 0 GPU deps).
// Supported procedural IDs:
//   - "pbr_materials_shadows"
//   - "clustered_lights_emissive_glass"
//   - "terrain_foliage"
//   - "ui_overlay"
[[nodiscard]] Result<scene::SceneDocument> build_golden_scene_document(
    std::string_view scene_id,
    uint64_t seed = 1337ULL,
    const std::optional<GoldenCameraOverride>& camera_override = std::nullopt);

// Loads or builds the SceneDocument for a GoldenCaseSpec (resolving relative scene_path
// against `manifest_dir` and ancestor repo directories when `scene_type == "file"`).
[[nodiscard]] Status resolve_golden_case_scene(
    const GoldenCaseSpec& spec,
    const std::filesystem::path& manifest_dir,
    scene::SceneDocument& out_doc,
    std::filesystem::path& out_base_dir);

// --- Pure-CPU Software-RHI & Runtime UI Overlay Helpers (implemented in stratum_runtime_cpu) ---

// Populates the canonical visual-regression HUD overlay into `ui_ctx` and lays it out.
[[nodiscard]] Status populate_golden_ui_overlay(
    ui::UiContext& ui_ctx,
    uint32_t width,
    uint32_t height,
    std::string_view title = "STRATUM VISUAL GATE");

// Pure-CPU alpha-blended compositor for UiDrawList (solid quads, textured quads, and
// anti-aliased SDF glyphs matching shaders/runtime_ui.frag) onto a PpmImage.
[[nodiscard]] Status composite_ui_draw_list_cpu(
    PpmImage& target_img,
    const ui::UiDrawList& draw_list,
    const ui::FontAtlas& font_atlas,
    const assets::AssetRegistry* assets = nullptr);

// Deterministically stages and renders a single golden case on SoftwareRhiBackend (+ CPU UI overlay).
[[nodiscard]] Result<PpmImage> render_golden_case_software(
    const GoldenCaseSpec& spec,
    const std::filesystem::path& manifest_dir,
    const scene::SceneDocument* doc_override = nullptr,
    std::span<const std::filesystem::path> plugin_paths = {},
    bool auto_discover_plugins = true);

// Runs all matching cases in a GoldenManifest using SoftwareRhiBackend and produces a VisualTestReport.
[[nodiscard]] VisualTestReport run_golden_manifest_software(
    const GoldenManifest& manifest,
    const std::filesystem::path& manifest_dir,
    const VisualEvalOptions& eval_opts = {},
    std::string_view case_filter = {});

} // namespace stratum::test
