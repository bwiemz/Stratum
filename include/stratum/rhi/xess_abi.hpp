#pragma once

#include "stratum/rhi/vk_abi.hpp"

#include <cstdint>

// ============================================================================
// Clean-Room MIT C ABI Declarations for Intel XeSS Vulkan SDK Runtime Bridge
// Dynamically loaded at runtime via os_load_library("libxess.so" / "libxess.dll")
// or STRATUM_XESS_LIBRARY — zero proprietary headers or binaries vendored.
// ============================================================================

namespace stratum::rhi::xess {

using XessResult = int32_t;

inline constexpr XessResult kXessResultSuccess = 0;
inline constexpr XessResult kXessResultWarningNonexistingFolder = 1;
inline constexpr XessResult kXessResultErrorUnsupportedDevice = -1;
inline constexpr XessResult kXessResultErrorUnsupportedDriver = -2;
inline constexpr XessResult kXessResultErrorUninitialized = -3;
inline constexpr XessResult kXessResultErrorInvalidArgument = -4;
inline constexpr XessResult kXessResultErrorDeviceOutOfMemory = -5;
inline constexpr XessResult kXessResultErrorDevice = -6;
inline constexpr XessResult kXessResultErrorNotImplemented = -7;

inline constexpr uint32_t kXessVendorIdIntel = 0x8086u;

// Standard XeSS quality setting enum values
inline constexpr uint32_t kXessQualityUltraPerformance = 100u;
inline constexpr uint32_t kXessQualityPerformance = 101u;
inline constexpr uint32_t kXessQualityBalanced = 102u;
inline constexpr uint32_t kXessQualityQuality = 103u;
inline constexpr uint32_t kXessQualityUltraQuality = 104u;
inline constexpr uint32_t kXessQualityUltraQualityPlus = 105u;
inline constexpr uint32_t kXessQualityAA = 106u;

// Standard XeSS initialization flags
inline constexpr uint32_t kXessInitFlagNone = 0u;
inline constexpr uint32_t kXessInitFlagVelocityInNdc = 1u << 0u;
inline constexpr uint32_t kXessInitFlagInvertedDepth = 1u << 1u;
inline constexpr uint32_t kXessInitFlagJitteredMv = 1u << 2u;
inline constexpr uint32_t kXessInitFlagHighResMv = 1u << 3u;
inline constexpr uint32_t kXessInitFlagLdrInputColor = 1u << 4u;
inline constexpr uint32_t kXessInitFlagUseLdrOutput = 1u << 5u;
inline constexpr uint32_t kXessInitFlagResponsivePixelMask = 1u << 6u;
inline constexpr uint32_t kXessInitFlagEnableAutoExposure = 1u << 7u;

struct XessContextHandle;

struct XessVersion {
    uint16_t major = 0u;
    uint16_t minor = 0u;
    uint16_t patch = 0u;
    uint16_t reserved = 0u;
};

struct Xess2d {
    uint32_t x = 0u;
    uint32_t y = 0u;
};

struct XessVkImageViewInfo {
    VkImageView image_view = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkImageSubresourceRange subresource_range{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct XessVkInitParams {
    Xess2d output_resolution{};
    uint32_t quality_setting = kXessQualityQuality;
    uint32_t init_flags = kXessInitFlagNone;
    uint32_t creation_node_mask = 0u;
    uint32_t visible_node_mask = 0u;
    VkDeviceMemory temp_buffer_heap = VK_NULL_HANDLE;
    uint64_t buffer_heap_offset = 0ULL;
    VkDeviceMemory temp_texture_heap = VK_NULL_HANDLE;
    uint64_t texture_heap_offset = 0ULL;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
};

struct XessVkExecuteParams {
    XessVkImageViewInfo color_texture{};
    XessVkImageViewInfo velocity_texture{};
    XessVkImageViewInfo depth_texture{};
    XessVkImageViewInfo exposure_scale_texture{};
    XessVkImageViewInfo responsive_pixel_mask_texture{};
    XessVkImageViewInfo output_texture{};
    float jitter_offset_x = 0.0f;
    float jitter_offset_y = 0.0f;
    float exposure_scale = 1.0f;
    uint32_t reset_history = 0u;
    uint32_t input_width = 0u;
    uint32_t input_height = 0u;
    Xess2d input_color_base{};
    Xess2d input_motion_vector_base{};
    Xess2d input_depth_base{};
    Xess2d input_responsive_mask_base{};
    Xess2d output_color_base{};
};

// Standard C entry points exported by libxess.so / libxess.dll
using PfnXessGetVersion = XessResult (*)(XessVersion* out_version);
using PfnXessGetOptimalInputResolution = XessResult (*)(XessContextHandle* context,
                                                        const Xess2d* output_resolution,
                                                        uint32_t quality_setting,
                                                        Xess2d* out_optimal_input_resolution,
                                                        Xess2d* out_min_input_resolution,
                                                        Xess2d* out_max_input_resolution);
using PfnXessVkGetRequiredInstanceExtensions = XessResult (*)(uint32_t* out_instance_ext_count,
                                                              const char* const** out_instance_exts,
                                                              uint32_t* out_min_vk_api_version);
using PfnXessVkGetRequiredDeviceExtensions = XessResult (*)(VkInstance instance,
                                                            VkPhysicalDevice physical_device,
                                                            uint32_t* out_device_ext_count,
                                                            const char* const** out_device_exts);
using PfnXessVkCreateContext = XessResult (*)(VkInstance instance,
                                              VkPhysicalDevice physical_device,
                                              VkDevice device,
                                              XessContextHandle** out_context);
using PfnXessVkInit = XessResult (*)(XessContextHandle* context,
                                     const XessVkInitParams* init_params);
using PfnXessVkExecute = XessResult (*)(XessContextHandle* context,
                                        VkCommandBuffer command_buffer,
                                        const XessVkExecuteParams* exec_params);
using PfnXessDestroyContext = XessResult (*)(XessContextHandle* context);
using PfnXessSetJitterScale = XessResult (*)(XessContextHandle* context, float x, float y);
using PfnXessSetVelocityScale = XessResult (*)(XessContextHandle* context, float x, float y);

struct XessVulkanDispatchTable {
    PfnXessGetVersion get_version = nullptr;
    PfnXessGetOptimalInputResolution get_optimal_input_resolution = nullptr;
    PfnXessVkGetRequiredInstanceExtensions get_required_instance_extensions = nullptr;
    PfnXessVkGetRequiredDeviceExtensions get_required_device_extensions = nullptr;
    PfnXessVkCreateContext create_context = nullptr;
    PfnXessVkInit init = nullptr;
    PfnXessVkExecute execute = nullptr;
    PfnXessDestroyContext destroy_context = nullptr;
    PfnXessSetJitterScale set_jitter_scale = nullptr;
    PfnXessSetVelocityScale set_velocity_scale = nullptr;

    [[nodiscard]] bool has_core_entry_points() const noexcept {
        return create_context != nullptr &&
               init != nullptr &&
               execute != nullptr &&
               destroy_context != nullptr;
    }
};

} // namespace stratum::rhi::xess
