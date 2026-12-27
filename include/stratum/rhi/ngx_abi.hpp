#pragma once

#include "stratum/rhi/vk_abi.hpp"

#include <cstdint>

// ============================================================================
// Clean-Room MIT C ABI Declarations for NVIDIA NGX Vulkan Runtime Bridge
// Dynamically loaded at runtime via os_load_library("libnvidia-ngx.so.1" /
// "nvngx_dlss.dll") — zero proprietary headers or binaries vendored.
// ============================================================================

namespace stratum::rhi::ngx {

using NgxResult = uint32_t;

inline constexpr NgxResult kNgxSuccess = 0x00000001u;
inline constexpr NgxResult kNgxFailBase = 0xBAD00000u;

inline constexpr uint32_t kNgxVersionApi = 0x00000015u; // NGX API 1.5
inline constexpr uint32_t kNgxFeatureSuperSampling = 1u;

inline constexpr uint32_t kNgxPerfQualityMaxPerf = 0u;
inline constexpr uint32_t kNgxPerfQualityBalanced = 1u;
inline constexpr uint32_t kNgxPerfQualityMaxQuality = 2u;
inline constexpr uint32_t kNgxPerfQualityUltraPerf = 3u;
inline constexpr uint32_t kNgxPerfQualityUltraQuality = 4u;
inline constexpr uint32_t kNgxPerfQualityDlaa = 5u;

inline constexpr uint32_t kNgxFeatureFlagIsHdr = 1u << 0u;
inline constexpr uint32_t kNgxFeatureFlagMvLowRes = 1u << 1u;
inline constexpr uint32_t kNgxFeatureFlagMvJittered = 1u << 2u;
inline constexpr uint32_t kNgxFeatureFlagDepthInverted = 1u << 3u;
inline constexpr uint32_t kNgxFeatureFlagDoSharpening = 1u << 4u;

inline constexpr uint32_t kNgxResourceTypeVkImage = 0u;
inline constexpr uint32_t kNgxResourceTypeVkBuffer = 1u;

inline constexpr uint32_t kNgxFeatureSupportFlagSupported = 0u;
inline constexpr uint32_t kNgxVendorIdNvidia = 0x10DEu;

// Opaque NGX runtime handles
struct NgxParameter;
struct NgxHandle;

struct NgxImageViewInfoVk {
    VkImageView image_view = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkImageSubresourceRange subresource_range{};
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct NgxBufferInfoVk {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint32_t size_in_bytes = 0u;
};

struct NgxResourceVk {
    union {
        NgxImageViewInfoVk image_view_info;
        NgxBufferInfoVk buffer_info;
    } resource{};
    uint32_t type = kNgxResourceTypeVkImage;
    uint32_t read_write = 0u;
};

struct NgxFeatureRequirement {
    int32_t feature_supported = -1; // 0 == supported
    uint32_t min_hw_architecture = 0u;
    char min_os_version[255]{};
};

// Standard C entry points exported by libnvidia-ngx.so.1 / nvngx_dlss.dll
using PfnNgxVulkanRequiredExtensions = NgxResult (*)(unsigned int* out_instance_ext_count,
                                                     const char*** out_instance_exts,
                                                     unsigned int* out_device_ext_count,
                                                     const char*** out_device_exts);

using PfnNgxVulkanInit = NgxResult (*)(unsigned long long application_id,
                                       const wchar_t* application_data_path,
                                       VkInstance instance,
                                       VkPhysicalDevice physical_device,
                                       VkDevice device,
                                       uint32_t sdk_version);

using PfnNgxVulkanInitExt2 = NgxResult (*)(unsigned long long application_id,
                                           const wchar_t* application_data_path,
                                           VkInstance instance,
                                           VkPhysicalDevice physical_device,
                                           VkDevice device,
                                           PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                           PFN_vkGetDeviceProcAddr get_device_proc_addr,
                                           uint32_t sdk_version,
                                           const void* parameters);

using PfnNgxVulkanShutdown = NgxResult (*)();

using PfnNgxVulkanGetCapabilityParameters = NgxResult (*)(NgxParameter** out_parameters);
using PfnNgxVulkanAllocateParameters = NgxResult (*)(NgxParameter** out_parameters);
using PfnNgxVulkanDestroyParameters = NgxResult (*)(NgxParameter* parameters);

using PfnNgxVulkanCreateFeature1 = NgxResult (*)(VkDevice device,
                                                 VkCommandBuffer cmd,
                                                 uint32_t feature_id,
                                                 NgxParameter* parameters,
                                                 NgxHandle** out_handle);

using PfnNgxVulkanReleaseFeature = NgxResult (*)(NgxHandle* handle);

using PfnNgxVulkanEvaluateFeature = NgxResult (*)(VkCommandBuffer cmd,
                                                  const NgxHandle* handle,
                                                  const NgxParameter* parameters,
                                                  void* callback);

struct NgxVulkanDispatchTable {
    PfnNgxVulkanRequiredExtensions required_extensions = nullptr;
    PfnNgxVulkanInit init = nullptr;
    PfnNgxVulkanInitExt2 init_ext2 = nullptr;
    PfnNgxVulkanShutdown shutdown = nullptr;
    PfnNgxVulkanGetCapabilityParameters get_capability_parameters = nullptr;
    PfnNgxVulkanAllocateParameters allocate_parameters = nullptr;
    PfnNgxVulkanDestroyParameters destroy_parameters = nullptr;
    PfnNgxVulkanCreateFeature1 create_feature1 = nullptr;
    PfnNgxVulkanReleaseFeature release_feature = nullptr;
    PfnNgxVulkanEvaluateFeature evaluate_feature = nullptr;

    [[nodiscard]] bool has_core_entry_points() const noexcept {
        return required_extensions != nullptr &&
               (init_ext2 != nullptr || init != nullptr) &&
               shutdown != nullptr &&
               get_capability_parameters != nullptr &&
               destroy_parameters != nullptr;
    }

    [[nodiscard]] bool has_eval_entry_points() const noexcept {
        return has_core_entry_points() &&
               allocate_parameters != nullptr &&
               create_feature1 != nullptr &&
               release_feature != nullptr &&
               evaluate_feature != nullptr;
    }
};

} // namespace stratum::rhi::ngx
