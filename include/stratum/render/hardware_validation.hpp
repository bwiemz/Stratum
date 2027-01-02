#pragma once

#include "stratum/core/error.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/scene/json.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::render {

// ============================================================================
// Comprehensive Hardware Rendering Validation Subsystem
// (Zero Vulkan/GL/SDL3 header dependencies — compiles identically across
//  full GPU, CPU-only, sanitizer, Windows MSVC, and macOS presets.)
// ============================================================================

inline constexpr uint32_t kHardwareValidationSchemaVersion = 1u;

// Canonical 9 validation cases covering all 8 required rendering feature domains
// (including both real demo-game scenes independently).
inline constexpr std::string_view kValFeaturePbrCsm = "pbr_csm_shadows";
inline constexpr std::string_view kValFeatureSkinnedIk = "skinned_animation_ik";
inline constexpr std::string_view kValFeatureDdgiAtmo = "ddgi_atmosphere_clouds";
inline constexpr std::string_view kValFeatureVgeoVt = "vgeo_virtual_texturing";
inline constexpr std::string_view kValFeatureRayTracing = "ray_tracing_fallback";
inline constexpr std::string_view kValFeatureClothHairPostFx = "cloth_hair_particles_postfx";
inline constexpr std::string_view kValFeatureCustomMatUi = "custom_stmat_v2_ui_overlay";
inline constexpr std::string_view kValFeatureAetherCitadel = "demo_aether_citadel_p3";
inline constexpr std::string_view kValFeatureSolarisVanguard = "demo_solaris_vanguard_orbital";

[[nodiscard]] std::vector<std::string_view> canonical_hardware_validation_features();
[[nodiscard]] bool is_valid_hardware_validation_feature(std::string_view feature_id) noexcept;
[[nodiscard]] std::string_view hardware_validation_feature_display_name(std::string_view feature_id) noexcept;

struct PixelIntegrityThresholds {
    double min_mean_luma = 4.0;          // Rejects black frames
    double max_mean_luma = 252.0;        // Rejects blown-out white frames
    double min_luma_stddev = 1.5;        // Rejects uniform/solid-color frames
    double min_dynamic_range = 12.0;     // Rejects flat/collapsed dynamic range
    uint32_t min_unique_luma_levels = 4u;// Rejects constant or 2-level corrupted output
    bool allow_nan_inf = false;          // Must stay false for production validation

    bool operator==(const PixelIntegrityThresholds&) const = default;
};

struct PixelIntegrityStats {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint64_t pixel_count = 0ULL;
    bool hdr_checked = false;
    uint64_t nan_sample_count = 0ULL;
    uint64_t inf_sample_count = 0ULL;
    uint64_t negative_hdr_sample_count = 0ULL;
    double hdr_max_channel = 0.0;
    double min_luma = 0.0;
    double max_luma = 0.0;
    double mean_luma = 0.0;
    double luma_stddev = 0.0;
    double dynamic_range = 0.0;
    uint32_t unique_luma_levels = 0u;
    uint8_t min_channel = 0u;
    uint8_t max_channel = 0u;
    bool is_black_frame = false;
    bool is_uniform_frame = false;
    bool passed = false;
    std::string failure_reason;

    bool operator==(const PixelIntegrityStats&) const = default;
};

struct ImageParityMetrics {
    bool dimensions_match = false;
    uint32_t width_a = 0u;
    uint32_t height_a = 0u;
    uint32_t width_b = 0u;
    uint32_t height_b = 0u;
    double psnr_db = 0.0; // Capped to 999.0 when bit-exact (MSE == 0) for strict JSON round-trip
    double ssim = 0.0;
    double mae = 0.0;
    double rmse = 0.0;
    uint8_t max_channel_diff = 0u;
    uint8_t channel_threshold = 4u;
    double pct_pixels_over_threshold = 0.0;

    bool operator==(const ImageParityMetrics&) const = default;
};

struct ValidationLayerProbeInfo {
    bool validation_layer_available = false;
    bool sync_validation_available = false;
    bool best_practices_available = false;
    bool gpu_assisted_available = false;
    std::string validation_layer_description;
    uint32_t validation_spec_version = 0u;
    uint32_t validation_impl_version = 0u;
    bool best_practices_probed = false;
    bool best_practices_active = false;
    uint64_t best_practices_warnings = 0ULL;
    uint64_t best_practices_errors = 0ULL;
    std::string best_practices_detail;
    bool gpu_assisted_probed = false;
    bool gpu_assisted_active = false;
    uint64_t gpu_assisted_warnings = 0ULL;
    uint64_t gpu_assisted_errors = 0ULL;
    std::string gpu_assisted_detail;

    bool operator==(const ValidationLayerProbeInfo&) const = default;
};

struct FeatureValidationResult {
    std::string feature_id;
    std::string display_name;
    bool executed = false;
    bool passed = false;
    bool hardware_path_active = false;
    bool fallback_path_active = false;
    std::string active_path;
    std::string detail;
    uint32_t frames_rendered = 0u;
    double render_ms = 0.0;
    PixelIntegrityStats pixels{};
    uint64_t vk_validation_errors = 0ULL;
    uint64_t vk_sync_errors = 0ULL;
    uint64_t vk_validation_warnings = 0ULL;
    uint64_t leaked_bytes_after_pass = 0ULL;
    std::string capture_path;
    std::vector<std::string> failure_reasons;

    bool operator==(const FeatureValidationResult&) const = default;
};

struct HardwareDeviceValidationResult {
    std::string device_id;      // e.g. "vulkan:gpu0", "vulkan:gpu1", "opengl", "software"
    std::string backend;        // "vulkan" | "opengl" | "software"
    int32_t gpu_index = -1;
    std::string device_name;
    uint32_t vendor_id = 0u;
    std::string vendor_name;
    std::string driver_name;
    std::string driver_info;
    std::string api_version;
    uint64_t dedicated_vram_bytes = 0ULL;
    bool hardware_accelerated = false;
    bool vk_validation_enabled = false;
    bool vk_sync_validation_enabled = false;
    uint64_t total_vk_validation_errors = 0ULL;
    uint64_t total_vk_sync_errors = 0ULL;
    uint64_t total_vk_validation_warnings = 0ULL;
    uint64_t leaked_bytes_after_teardown = 0ULL;
    uint32_t passed_features = 0u;
    uint32_t failed_features = 0u;
    bool passed = false;
    ValidationLayerProbeInfo validation_probe{};
    rhi::UpscalerEvidence upscaler_evidence{};
    std::vector<std::string> active_hardware_features;
    std::vector<std::string> fallback_hardware_features;
    std::vector<FeatureValidationResult> features;
    std::vector<std::string> failure_reasons;

    bool operator==(const HardwareDeviceValidationResult&) const = default;
};

struct CrossGpuParityFeatureResult {
    std::string feature_id;
    ImageParityMetrics metrics{};
    double min_psnr_db = 0.0;
    double min_ssim = 0.0;
    bool is_capability_divergent = false;
    bool passed = false;
    std::string diff_path;
    std::string note;
    std::string failure_reason;

    bool operator==(const CrossGpuParityFeatureResult&) const = default;
};

struct CrossGpuParityResult {
    std::string device_a_id;
    std::string device_a_name;
    std::string device_b_id;
    std::string device_b_name;
    double avg_psnr_db = 0.0;
    double min_psnr_db = 0.0;
    double avg_ssim = 0.0;
    double min_ssim = 0.0;
    uint32_t passed_features = 0u;
    uint32_t failed_features = 0u;
    bool passed = false;
    std::vector<CrossGpuParityFeatureResult> features;
    std::vector<std::string> failure_reasons;

    bool operator==(const CrossGpuParityResult&) const = default;
};

struct HardwareRenderValidationConfig {
    std::string backend = "all"; // "all" | "vulkan" | "opengl" | "software"
    bool all_gpus = false;
    rhi::VkDeviceSelection gpu_selection{};
    bool sync_validation = false;
    bool require_validation = false;
    bool enable_best_practices = false;
    bool enable_gpu_assisted = false;
    bool probe_optional_validation = true;
    bool strict = false;
    bool run_cross_gpu_parity = true;
    bool verify_upscaler_recovery = true;
    uint32_t width = 320u;
    uint32_t height = 180u;
    std::vector<std::string> feature_filter;
    std::filesystem::path save_captures_dir;
    std::filesystem::path project_root;
    std::vector<std::filesystem::path> plugin_paths;
    std::vector<std::string> allowed_vuids;
    PixelIntegrityThresholds pixel_thresholds{};
    double min_cross_gpu_psnr_db = 28.0;
    double min_cross_gpu_ssim = 0.94;
    double min_divergent_cross_gpu_psnr_db = 16.0;
    double min_divergent_cross_gpu_ssim = 0.78;
    uint8_t parity_channel_threshold = 4u;
};

struct HardwareRenderValidationReport {
    uint32_t schema_version = kHardwareValidationSchemaVersion;
    std::string requested_backend = "all";
    bool all_gpus_requested = false;
    bool sync_validation_requested = false;
    bool strict_mode = false;
    bool cpu_only_build = false;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t total_devices = 0u;
    uint32_t passed_devices = 0u;
    uint32_t failed_devices = 0u;
    uint32_t total_feature_runs = 0u;
    uint32_t passed_feature_runs = 0u;
    uint32_t failed_feature_runs = 0u;
    uint64_t total_vk_validation_errors = 0ULL;
    uint64_t total_vk_sync_errors = 0ULL;
    uint64_t total_vk_validation_warnings = 0ULL;
    uint64_t leaked_bytes_after_teardown = 0ULL;
    bool passed = false;
    std::vector<HardwareDeviceValidationResult> devices;
    std::vector<CrossGpuParityResult> cross_gpu_parity;
    std::vector<std::string> failure_reasons;

    bool operator==(const HardwareRenderValidationReport&) const = default;
};

// ============================================================================
// Pure-CPU Pixel Integrity & Image Comparison Utilities
// ============================================================================

[[nodiscard]] PixelIntegrityStats analyze_rgba8_pixels(
    std::span<const uint8_t> rgba8,
    uint32_t width,
    uint32_t height,
    const PixelIntegrityThresholds& thresholds = {}) noexcept;

[[nodiscard]] PixelIntegrityStats analyze_rgba32f_pixels(
    std::span<const float> rgba32f,
    uint32_t width,
    uint32_t height,
    const PixelIntegrityThresholds& thresholds = {}) noexcept;

// Merges HDR float32 NaN/Inf/dynamic-range diagnostics into an LDR RGBA8 integrity result.
[[nodiscard]] PixelIntegrityStats combine_ldr_and_hdr_integrity(
    const PixelIntegrityStats& ldr_stats,
    const PixelIntegrityStats& hdr_stats,
    const PixelIntegrityThresholds& thresholds = {}) noexcept;

[[nodiscard]] ImageParityMetrics compare_rgba8_images(
    std::span<const uint8_t> rgba8_a,
    uint32_t width_a,
    uint32_t height_a,
    std::span<const uint8_t> rgba8_b,
    uint32_t width_b,
    uint32_t height_b,
    uint8_t channel_threshold = 4u) noexcept;

// Evaluates cross-GPU parity over paired feature captures from two devices.
[[nodiscard]] CrossGpuParityFeatureResult evaluate_cross_gpu_feature_parity(
    std::string_view feature_id,
    std::span<const uint8_t> rgba8_a,
    uint32_t width_a,
    uint32_t height_a,
    std::span<const uint8_t> rgba8_b,
    uint32_t width_b,
    uint32_t height_b,
    bool is_capability_divergent,
    double min_psnr_db,
    double min_ssim,
    uint8_t channel_threshold = 4u,
    std::string_view note = {});

// ============================================================================
// Deterministic JSON Serialization & Strict Validation Parser
// ============================================================================

[[nodiscard]] scene::JsonValue to_json_value(const HardwareRenderValidationReport& report);
[[nodiscard]] std::string to_json(const HardwareRenderValidationReport& report, int indent = 2);
[[nodiscard]] Status write_hardware_validation_report_json(
    const std::filesystem::path& out_path,
    const HardwareRenderValidationReport& report);
[[nodiscard]] Result<HardwareRenderValidationReport> parse_hardware_validation_report_json(
    std::string_view json_text);

// ============================================================================
// Validation Execution Entry Points
// ============================================================================

// Pure-CPU Software RHI validation runner (always compiled in stratum_runtime_cpu;
// zero Vulkan/GL/SDL3 linkage). Executes all 9 validation cases on SoftwareRhiBackend.
[[nodiscard]] Result<HardwareRenderValidationReport> run_software_hardware_validation(
    const HardwareRenderValidationConfig& config = {});

// Full hardware validation runner:
// - In GPU builds (NOT STRATUM_NO_VULKAN): validates Vulkan GPU0 / GPU1 / all GPUs,
//   OpenGL 4.6, and Software RHI with Khronos VVL + SyncVal, optional Best-Practices /
//   GPU-Assisted validation probes, HDR NaN/Inf readback, upscaler failure recovery,
//   cross-GPU GPU0-vs-GPU1 PSNR/SSIM parity, and exact zero-leak teardown.
// - In CPU-only builds (STRATUM_NO_VULKAN): honestly runs Software RHI validation and
//   returns ErrorCode::Unsupported for explicit Vulkan/OpenGL/GPU selector requests.
[[nodiscard]] Result<HardwareRenderValidationReport> run_hardware_render_validation(
    const HardwareRenderValidationConfig& config = {});

// Answers the four questions of rhi::UpscalerEvidence for one GPU, with a small scene of its own. In CPU-only builds
// only the simulated part can be answered.
[[nodiscard]] Result<rhi::UpscalerEvidence> verify_upscaler_on_gpu(const rhi::VkDeviceSelection& gpu = {});

} // namespace stratum::render
