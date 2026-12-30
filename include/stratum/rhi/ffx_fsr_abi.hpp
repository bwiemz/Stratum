#pragma once

#include "stratum/rhi/vk_abi.hpp"

#include <cstddef>
#include <cstdint>

// ============================================================================
// Clean-Room MIT C ABI Declarations for AMD FidelityFX FSR 3 / FSR 2 Vulkan
// Dynamically loaded at runtime via os_load_library("libffx_fsr3_x64.so" /
// "libffx_fsr2_api_vk_x64.so" / DLLs) or STRATUM_FSR_LIBRARY — zero external
// SDK headers or proprietary binaries vendored.
// ============================================================================

namespace stratum::rhi::ffx {

using FfxErrorCode = int32_t;

inline constexpr FfxErrorCode kFfxOk = 0;
inline constexpr FfxErrorCode kFfxErrorInvalidPointer = -2147483647;
inline constexpr FfxErrorCode kFfxErrorInvalidArgument = -2147483645;
inline constexpr FfxErrorCode kFfxErrorBackendApiError = -2147483635;

inline constexpr uint32_t kFfxFsr3FlagEnableHighDynamicRange = 1u << 0u;
inline constexpr uint32_t kFfxFsr3FlagEnableDisplayResolutionMotionVectors = 1u << 1u;
inline constexpr uint32_t kFfxFsr3FlagEnableMotionVectorsJitterCancellation = 1u << 2u;
inline constexpr uint32_t kFfxFsr3FlagEnableDepthInverted = 1u << 3u;
inline constexpr uint32_t kFfxFsr3FlagEnableDepthInfinite = 1u << 4u;
inline constexpr uint32_t kFfxFsr3FlagEnableAutoExposure = 1u << 5u;
inline constexpr uint32_t kFfxFsr3FlagEnableDynamicResolution = 1u << 6u;

inline constexpr uint32_t kFfxResourceStateComputeRead = 1u << 1u;
inline constexpr uint32_t kFfxResourceStateUnorderedAccess = 1u << 2u;

inline constexpr uint32_t kFfxResourceTypeTexture2D = 1u;

inline constexpr uint32_t kFfxSurfaceFormatUnknown = 0u;
inline constexpr uint32_t kFfxSurfaceFormatR32G32B32A32Float = 2u;
inline constexpr uint32_t kFfxSurfaceFormatR16G16B16A16Float = 6u;
inline constexpr uint32_t kFfxSurfaceFormatR32Float = 9u;
inline constexpr uint32_t kFfxSurfaceFormatR16G16Float = 14u;
inline constexpr uint32_t kFfxSurfaceFormatR8Unorm = 17u;

inline constexpr uint32_t kFfxQualityModeNativeAA = 0u;
inline constexpr uint32_t kFfxQualityModeQuality = 1u;
inline constexpr uint32_t kFfxQualityModeBalanced = 2u;
inline constexpr uint32_t kFfxQualityModePerformance = 3u;
inline constexpr uint32_t kFfxQualityModeUltraPerformance = 4u;

struct FfxDimensions2D {
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct FfxFloatCoords2D {
    float x = 0.0f;
    float y = 0.0f;
};

struct FfxResourceDescription {
    uint32_t type = kFfxResourceTypeTexture2D;
    uint32_t format = kFfxSurfaceFormatUnknown;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t depth = 1u;
    uint32_t mip_count = 1u;
    uint32_t flags = 0u;
    uint32_t usage = 0u;
};

struct FfxResource {
    void* resource = nullptr;
    FfxResourceDescription description{};
    uint32_t state = kFfxResourceStateComputeRead;
    wchar_t name[64]{};
};

struct FfxVkDeviceContext {
    VkDevice vk_device = VK_NULL_HANDLE;
    VkPhysicalDevice vk_physical_device = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr vk_device_proc_addr = nullptr;
};

// Opaque backend interface handle buffer (sufficient for FidelityFX 2.x & 3.x FfxInterface)
struct alignas(16) FfxInterface {
    uint64_t opaque[32]{};
};

// Opaque FidelityFX upscaler context storage (sufficient for FfxFsr3UpscalerContext / FfxFsr2Context)
struct alignas(16) FfxUpscalerContext {
    uint32_t data[16384]{};
};

using PfnFfxMessageCallback = void (*)(uint32_t type, const wchar_t* message);

struct FfxFsr3UpscalerContextDescription {
    uint32_t flags = 0u;
    FfxDimensions2D max_render_size{};
    FfxDimensions2D max_upscale_size{};
    FfxInterface backend_interface{};
    PfnFfxMessageCallback fp_message = nullptr;
};

struct FfxFsr3UpscalerDispatchDescription {
    void* command_list = nullptr; // VkCommandBuffer
    FfxResource color{};
    FfxResource depth{};
    FfxResource motion_vectors{};
    FfxResource exposure{};
    FfxResource reactive{};
    FfxResource transparency_and_composition{};
    FfxResource dilated_depth{};
    FfxResource dilated_motion_vectors{};
    FfxResource reconstructed_prev_nearest_depth{};
    FfxResource output{};
    FfxFloatCoords2D jitter_offset{};
    FfxFloatCoords2D motion_vector_scale{};
    FfxDimensions2D render_size{};
    FfxDimensions2D upscale_size{};
    bool enable_sharpening = true;
    float sharpness = 0.35f;
    float frame_time_delta_ms = 16.6667f;
    float pre_exposure = 1.0f;
    bool reset = false;
    float camera_near = 0.1f;
    float camera_far = 500.0f;
    float camera_fov_angle_vertical = 1.0471976f;
    float view_space_to_meters_factor = 1.0f;
    uint32_t flags = 0u;
};

struct FfxFsr3GenerateReactiveDescription {
    void* command_list = nullptr;
    FfxResource color_opaque_only{};
    FfxResource color_pre_upscale{};
    FfxResource out_reactive{};
    FfxDimensions2D render_size{};
    float scale = 1.0f;
    float cutoff_threshold = 0.2f;
    float binary_value = 0.9f;
    uint32_t flags = 0u;
};

// FidelityFX FSR 3 / FSR 2 Vulkan C entry points
using PfnFfxGetScratchMemorySizeVk = size_t (*)(VkPhysicalDevice physical_device, size_t max_contexts);
using PfnFfxGetInterfaceVk = FfxErrorCode (*)(FfxInterface* out_interface,
                                              void* device_context,
                                              void* scratch_buffer,
                                              size_t scratch_buffer_size,
                                              size_t max_contexts);
using PfnFfxGetResourceVk = FfxResource (*)(void* vk_image,
                                            FfxResourceDescription desc,
                                            const wchar_t* name,
                                            uint32_t state);
using PfnFfxFsr3ContextCreate = FfxErrorCode (*)(FfxUpscalerContext* context,
                                                 const FfxFsr3UpscalerContextDescription* desc);
using PfnFfxFsr3ContextDispatch = FfxErrorCode (*)(FfxUpscalerContext* context,
                                                   const FfxFsr3UpscalerDispatchDescription* desc);
using PfnFfxFsr3ContextDestroy = FfxErrorCode (*)(FfxUpscalerContext* context);
using PfnFfxFsr3GenerateReactiveMask = FfxErrorCode (*)(FfxUpscalerContext* context,
                                                        const FfxFsr3GenerateReactiveDescription* desc);

struct FfxFsrDispatchTable {
    bool is_fsr3 = false;
    PfnFfxGetScratchMemorySizeVk get_scratch_memory_size_vk = nullptr;
    PfnFfxGetInterfaceVk get_interface_vk = nullptr;
    PfnFfxGetResourceVk get_resource_vk = nullptr;
    PfnFfxFsr3ContextCreate context_create = nullptr;
    PfnFfxFsr3ContextDispatch context_dispatch = nullptr;
    PfnFfxFsr3ContextDestroy context_destroy = nullptr;
    PfnFfxFsr3GenerateReactiveMask generate_reactive_mask = nullptr;

    [[nodiscard]] bool has_core_entry_points() const noexcept {
        return context_create != nullptr &&
               context_dispatch != nullptr &&
               context_destroy != nullptr;
    }

    [[nodiscard]] bool has_vk_backend_helpers() const noexcept {
        return get_scratch_memory_size_vk != nullptr &&
               get_interface_vk != nullptr;
    }
};

} // namespace stratum::rhi::ffx
