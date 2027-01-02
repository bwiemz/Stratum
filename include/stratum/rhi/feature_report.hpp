#pragma once

#include "stratum/core/error.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

// ============================================================================
// Pure-CPU Hardware Feature Report & Vulkan Device Selection Model
// (0 Vulkan / 0 SDL3 / 0 OpenGL link dependencies — compiled in stratum_rhi_core
//  across all presets including cpu-only-release, sanitizers, and WebAssembly)
// ============================================================================

enum class FeatureState : uint8_t {
    Unsupported = 0,
    SupportedInactive = 1,
    Active = 2,
    FallbackActive = 3
};

[[nodiscard]] constexpr std::string_view to_string(FeatureState state) noexcept {
    switch (state) {
        case FeatureState::Unsupported: return "unsupported";
        case FeatureState::SupportedInactive: return "supported_inactive";
        case FeatureState::Active: return "active";
        case FeatureState::FallbackActive: return "fallback_active";
    }
    return "unsupported";
}

[[nodiscard]] bool parse_feature_state(std::string_view text, FeatureState& out) noexcept;

// Numeric values intentionally match VkPhysicalDeviceType without requiring Vulkan headers.
enum class VulkanDeviceType : uint32_t {
    Other = 0u,
    IntegratedGpu = 1u,
    DiscreteGpu = 2u,
    VirtualGpu = 3u,
    Cpu = 4u
};

[[nodiscard]] std::string_view vulkan_device_type_name(uint32_t raw_device_type) noexcept;
[[nodiscard]] bool parse_vulkan_device_type(std::string_view text, uint32_t& out_device_type) noexcept;
[[nodiscard]] std::string_view vulkan_vendor_name(uint32_t vendor_id) noexcept;
[[nodiscard]] std::string_view vulkan_driver_id_name(uint32_t driver_id) noexcept;
[[nodiscard]] std::string format_vulkan_api_version(uint32_t raw_api_version);

struct FeatureStatusEntry {
    std::string name;
    bool hardware_supported = false;
    bool requested = false;
    bool active = false;
    bool fallback_active = false;
    std::string active_path;
    std::string reason;

    [[nodiscard]] constexpr FeatureState state() const noexcept {
        if (active && !fallback_active) {
            return FeatureState::Active;
        }
        if (fallback_active) {
            return FeatureState::FallbackActive;
        }
        if (!hardware_supported) {
            return FeatureState::Unsupported;
        }
        return FeatureState::SupportedInactive;
    }

    bool operator==(const FeatureStatusEntry&) const = default;
};

struct VkDeviceSelection {
    int32_t gpu_index = -1;
    std::string name_substr;
    uint32_t vendor_id = 0u;
    std::optional<uint32_t> device_type;

    [[nodiscard]] bool is_empty() const noexcept {
        return gpu_index < 0 && name_substr.empty() && vendor_id == 0u && !device_type.has_value();
    }

    [[nodiscard]] std::string describe() const;

    bool operator==(const VkDeviceSelection&) const = default;
};

// Parses CLI/env selector strings such as:
//   "auto" | ""                     -> empty (automatic scoring)
//   "0", "1", "index=1", "gpu=0"    -> gpu_index
//   "discrete"|"integrated"|"cpu"|"virtual"|"type=integrated" -> device_type
//   "nvidia"|"amd"|"intel"|"vendor=0x10de"                    -> vendor_id
//   "name=RADV" or arbitrary substring ("Blackwell", "RADV")  -> name_substr
// Multiple clauses may be comma-separated (e.g. "vendor=amd,type=integrated").
[[nodiscard]] Result<VkDeviceSelection> parse_vk_device_selection(std::string_view spec);

// Reads STRATUM_VK_DEVICE and STRATUM_VK_GPU_TYPE environment variables.
// Returns empty VkDeviceSelection if neither is set, or ErrorCode::InvalidArgument if malformed.
[[nodiscard]] Result<VkDeviceSelection> parse_vk_device_selection_from_env();

struct VulkanDeviceSummary {
    uint32_t index = 0u;
    std::string device_name;
    uint32_t vendor_id = 0u;
    std::string vendor_name;
    uint32_t device_id = 0u;
    uint32_t device_type = 0u;
    std::string device_type_name;
    uint32_t driver_id = 0u;
    std::string driver_name;
    std::string driver_info;
    uint32_t raw_driver_version = 0u;
    uint32_t raw_api_version = 0u;
    std::string api_version;
    std::string conformance_version;
    uint64_t dedicated_vram_bytes = 0ULL;
    bool hardware_accelerated = false;
    bool meets_minimum_requirements = false;
    std::string ineligible_reason;

    // Fine-grained Vulkan capability booleans
    bool has_memory_budget = false;
    bool has_swapchain = false;
    bool has_swapchain_colorspace = false;
    bool has_hdr10_st2084 = false;
    bool has_scrgb_linear = false;
    bool has_bindless_textures = false;
    bool has_fill_mode_non_solid = false;
    bool has_texture_compression_bc = false;
    bool has_mesh_shader = false;
    bool has_fragment_stores_and_atomics = false;
    bool has_sparse_binding = false;
    bool has_sparse_residency_image2d = false;
    bool has_acceleration_structure = false;
    bool has_ray_query = false;
    bool has_ray_tracing_pipeline = false;
    bool has_timeline_semaphore = false;
    bool has_timestamps = false;
    uint32_t timestamp_valid_bits = 0u;
    float timestamp_period_ns = 0.0f;
    bool has_multi_draw_indirect = false;
    bool has_draw_indirect_first_instance = false;
    bool has_dynamic_rendering = false;
    bool has_synchronization2 = false;
    uint32_t max_image_dimension_2d = 0u;

    bool operator==(const VulkanDeviceSummary&) const = default;
};

[[nodiscard]] bool matches_vk_device_selection(const VulkanDeviceSummary& dev,
                                               const VkDeviceSelection& sel) noexcept;

struct UpscalerBackendReport {
    std::string name; // "dlss", "fsr", "xess", "native_tsr"
    bool runtime_library_found = false;
    bool sdk_payload_present = false;
    bool hardware_supported = false;
    bool requested = false;
    bool active = false;
    bool fallback_active = false;
    std::string active_path;
    uint32_t render_width = 0u;
    uint32_t render_height = 0u;
    uint32_t display_width = 0u;
    uint32_t display_height = 0u;
    float mip_lod_bias = 0.0f;
    uint32_t jitter_phase_count = 0u;
    std::string reason;

    bool operator==(const UpscalerBackendReport&) const = default;
};

struct UpscalerTelemetryReport {
    uint64_t dispatch_failures = 0ULL;
    uint32_t consecutive_failures = 0u;
    uint64_t recovery_fallbacks = 0ULL;
    uint64_t history_resets = 0ULL;
    uint32_t circuit_breaker_threshold = 1u;
    bool fallback_active = false;
    bool circuit_breaker_tripped = false;
    std::string last_error_code;
    std::string last_error_message;
    std::string fallback_reason;

    bool operator==(const UpscalerTelemetryReport&) const = default;
};

// Whether something was really checked. Only Passed means that it was done and worked.
enum class CheckState : uint8_t { NotRun = 0, Passed = 1, Failed = 2, Unavailable = 3 };

[[nodiscard]] std::string_view to_string(CheckState state) noexcept;
[[nodiscard]] bool parse_check_state(std::string_view text, CheckState& out) noexcept;

struct CheckResult {
    CheckState state = CheckState::NotRun;
    std::string detail;

    bool operator==(const CheckResult&) const = default;
};

// Four separate questions about vendor upscaling (DLSS, FSR, XeSS). The answer to one says nothing about the others.
struct UpscalerEvidence {
    CheckResult simulated_recovery;      // the recovery logic reacts correctly to made-up errors; needs no GPU
    CheckResult vendor_initialization;   // the vendors' own libraries that fit this GPU started on it
    CheckResult vendor_dispatch;         // they upscaled frames without reporting an error; the picture is not judged
    CheckResult hardware_fallback_image; // on a real GPU a failing call was replaced in the same frame and the picture is right

    [[nodiscard]] bool any_failed() const noexcept;
    // Adds what another run found out. For each part the stronger answer stays: failed, passed, unavailable, not_run.
    void merge(const UpscalerEvidence& other);
    bool operator==(const UpscalerEvidence&) const = default;
};

struct UpscalerEvidencePart {
    std::string_view name; // also the key in JSON
    CheckResult UpscalerEvidence::* result;
};
inline constexpr std::array<UpscalerEvidencePart, 4> kUpscalerEvidenceParts{{
    {"simulated_recovery", &UpscalerEvidence::simulated_recovery},
    {"vendor_initialization", &UpscalerEvidence::vendor_initialization},
    {"vendor_dispatch", &UpscalerEvidence::vendor_dispatch},
    {"hardware_fallback_image", &UpscalerEvidence::hardware_fallback_image},
}};

struct HardwareFeatureReport {
    std::string backend = "software";
    bool vulkan_active = false;
    std::optional<VulkanDeviceSummary> selected_device;
    std::vector<VulkanDeviceSummary> enumerated_devices;

    bool validation_layer_available = false;
    bool sync_validation_available = false;
    bool sparse_probe_verified = false;
    std::string vt_active_mode = "inactive";

    bool webgpu_compiled_in = false;
    bool webgpu_runtime_available = false;
    std::string webgpu_detail;

    std::string upscaler_requested = "auto";
    std::string upscaler_active = "none";
    std::string upscaler_quality = "quality";
    bool upscaler_ngx_detected = false;
    bool upscaler_dlss_supported = false;
    bool upscaler_fsr_detected = false;
    bool upscaler_fsr_supported = false;
    bool upscaler_xess_detected = false;
    bool upscaler_xess_supported = false;
    uint32_t upscaler_render_width = 0u;
    uint32_t upscaler_render_height = 0u;
    uint32_t upscaler_display_width = 0u;
    uint32_t upscaler_display_height = 0u;
    float upscaler_mip_lod_bias = 0.0f;
    uint32_t upscaler_jitter_phase_count = 0u;
    UpscalerTelemetryReport upscaler_telemetry{};
    UpscalerEvidence upscaler_evidence{};
    std::vector<UpscalerBackendReport> upscalers;

    std::vector<FeatureStatusEntry> features;

    [[nodiscard]] const FeatureStatusEntry* find_feature(std::string_view name) const noexcept;
    [[nodiscard]] const UpscalerBackendReport* find_upscaler(std::string_view name) const noexcept;
    [[nodiscard]] uint32_t count_by_state(FeatureState st) const noexcept;
    [[nodiscard]] std::vector<std::string> feature_names_with_state(FeatureState st) const;
    [[nodiscard]] std::vector<std::string> active_feature_names() const;
    [[nodiscard]] std::vector<std::string> fallback_feature_names() const;

    bool operator==(const HardwareFeatureReport&) const = default;
};

// Canonical 13 feature track names reported by Renderer::hardware_feature_report().
inline constexpr std::string_view kFeatureMeshShader = "mesh_shader";
inline constexpr std::string_view kFeatureRayQuery = "ray_query";
inline constexpr std::string_view kFeatureRtPipeline = "rt_pipeline";
inline constexpr std::string_view kFeatureSparseResidency2D = "sparse_residency_2d";
inline constexpr std::string_view kFeatureFragmentStores = "fragment_stores";
inline constexpr std::string_view kFeatureDescriptorIndexing = "descriptor_indexing";
inline constexpr std::string_view kFeatureTimelineSemaphore = "timeline_semaphore";
inline constexpr std::string_view kFeatureTimestamps = "timestamps";
inline constexpr std::string_view kFeatureDynamicRenderingSync2 = "dynamic_rendering_sync2";
inline constexpr std::string_view kFeatureHdrSwapchain = "hdr_swapchain";
inline constexpr std::string_view kFeatureUpscaler = "upscaler";
inline constexpr std::string_view kFeaturePipelineCache = "pipeline_cache";
inline constexpr std::string_view kFeatureSyncValidation = "sync_validation";

// Builds an honest 13-track report for non-Vulkan / pure-CPU backends (e.g. software, opengl).
[[nodiscard]] HardwareFeatureReport make_non_vulkan_feature_report(
    std::string_view backend_name,
    std::string_view reason = "");

// Deterministic JSON serialization & strict round-trip parsing (zero external deps).
[[nodiscard]] std::string to_json(const UpscalerEvidence& evidence, int indent = 2);
[[nodiscard]] std::string to_json(const FeatureStatusEntry& entry, int indent = 2);
[[nodiscard]] std::string to_json(const UpscalerBackendReport& entry, int indent = 2);
[[nodiscard]] std::string to_json(const VulkanDeviceSummary& dev, int indent = 2);
[[nodiscard]] std::string to_json(const HardwareFeatureReport& report, int indent = 2);

[[nodiscard]] Result<VulkanDeviceSummary> parse_vulkan_device_summary_json(std::string_view json_text);
[[nodiscard]] Result<HardwareFeatureReport> parse_hardware_feature_report_json(std::string_view json_text);

} // namespace stratum::rhi
