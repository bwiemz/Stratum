#pragma once

#include "stratum/rhi/vk_abi.hpp"

#include <cstddef>
#include <cstdint>

// ============================================================================
// Clean-Room MIT C/C++ ABI Declarations for NVIDIA NGX / DLSS Vulkan Bridge
// Dynamically loaded at runtime via os_load_library("libnvidia-ngx.so.1" /
// "nvngx_dlss.dll") or STRATUM_DLSS_LIBRARY — zero proprietary headers or
// binaries vendored.
// ============================================================================

namespace stratum::rhi::ngx {

using NgxResult = uint32_t;

inline constexpr NgxResult kNgxSuccess = 0x00000001u;
inline constexpr NgxResult kNgxFailBase = 0xBAD00000u;
inline constexpr NgxResult kNgxFailFeatureNotSupported = 0xBAD00001u;
inline constexpr NgxResult kNgxFailInvalidParameter = 0xBAD00005u;
inline constexpr NgxResult kNgxFailFeatureNotFound = 0xBAD00009u;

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
inline constexpr uint32_t kNgxFeatureFlagAutoExposure = 1u << 5u;

inline constexpr uint32_t kNgxResourceTypeVkImage = 0u;
inline constexpr uint32_t kNgxResourceTypeVkBuffer = 1u;

inline constexpr uint32_t kNgxFeatureSupportFlagSupported = 0u;
inline constexpr uint32_t kNgxVendorIdNvidia = 0x10DEu;
inline constexpr uint32_t kNgxOptLevelUndefined = 0u;
inline constexpr uint32_t kNgxEngineTypeCustom = 0u;

// Standard NGX Super Resolution parameter keys (UTF-8 null-terminated C strings)
inline constexpr const char* kNgxParamWidth = "Width";
inline constexpr const char* kNgxParamHeight = "Height";
inline constexpr const char* kNgxParamOutWidth = "OutWidth";
inline constexpr const char* kNgxParamOutHeight = "OutHeight";
inline constexpr const char* kNgxParamPerfQualityValue = "PerfQualityValue";
inline constexpr const char* kNgxParamDlssFeatureCreateFlags = "DLSS.Feature.Create.Flags";
inline constexpr const char* kNgxParamDlssEnableOutputSubrects = "DLSS.Enable.Output.Subrects";
inline constexpr const char* kNgxParamColor = "Color";
inline constexpr const char* kNgxParamOutput = "Output";
inline constexpr const char* kNgxParamDepth = "Depth";
inline constexpr const char* kNgxParamMotionVectors = "MotionVectors";
inline constexpr const char* kNgxParamTransparencyMask = "TransparencyMask";
inline constexpr const char* kNgxParamReactiveMask = "DLSS.Input.Bias.Current.Color.Mask";
inline constexpr const char* kNgxParamExposureTexture = "ExposureTexture";
inline constexpr const char* kNgxParamReset = "Reset";
inline constexpr const char* kNgxParamJitterOffsetX = "Jitter.Offset.X";
inline constexpr const char* kNgxParamJitterOffsetY = "Jitter.Offset.Y";
inline constexpr const char* kNgxParamMvScaleX = "MV.Scale.X";
inline constexpr const char* kNgxParamMvScaleY = "MV.Scale.Y";
inline constexpr const char* kNgxParamSharpness = "Sharpness";
inline constexpr const char* kNgxParamPreExposure = "PreExposure";
inline constexpr const char* kNgxParamSuperSamplingAvailable = "SuperSampling.Available";
inline constexpr const char* kNgxParamDlssRenderSubrectDimW = "DLSS.Render.Subrect.Dimensions.Width";
inline constexpr const char* kNgxParamDlssRenderSubrectDimH = "DLSS.Render.Subrect.Dimensions.Height";

// Opaque NGX feature handle and D3D resource forward declarations (unconditionally
// present in NVIDIA's NVSDK_NGX_Parameter 17-slot vtable on both Linux and Windows).
struct NgxHandle;
struct NgxD3d11Resource;
struct NgxD3d12Resource;

// Clean-room virtual parameter bag matching NVIDIA NGX NVSDK_NGX_Parameter
// 17-slot vtable order on both Linux (libnvidia-ngx.so.1) and Windows (_nvngx.dll):
//   [0..4]   Set(ull, float, double, uint, int)
//   [5..6]   Set(ID3D11Resource*, ID3D12Resource*)   [stubbed on Linux]
//   [7]      Set(void*)
//   [8..12]  Get(ull*, float*, double*, uint*, int*) const
//   [13..14] Get(ID3D11Resource**, ID3D12Resource**) const [stubbed on Linux]
//   [15]     Get(void**) const
//   [16]     Reset()
struct NgxParameter {
    virtual void Set(const char* name, unsigned long long value) = 0;
    virtual void Set(const char* name, float value) = 0;
    virtual void Set(const char* name, double value) = 0;
    virtual void Set(const char* name, unsigned int value) = 0;
    virtual void Set(const char* name, int value) = 0;
    virtual void Set(const char* name, NgxD3d11Resource* value) = 0;
    virtual void Set(const char* name, NgxD3d12Resource* value) = 0;
    virtual void Set(const char* name, void* value) = 0;

    virtual NgxResult Get(const char* name, unsigned long long* out_value) const = 0;
    virtual NgxResult Get(const char* name, float* out_value) const = 0;
    virtual NgxResult Get(const char* name, double* out_value) const = 0;
    virtual NgxResult Get(const char* name, unsigned int* out_value) const = 0;
    virtual NgxResult Get(const char* name, int* out_value) const = 0;
    virtual NgxResult Get(const char* name, NgxD3d11Resource** out_value) const = 0;
    virtual NgxResult Get(const char* name, NgxD3d12Resource** out_value) const = 0;
    virtual NgxResult Get(const char* name, void** out_value) const = 0;

    virtual void Reset() = 0;

protected:
    ~NgxParameter() = default;
};

struct NgxPathListInfo {
    const wchar_t* const* path = nullptr;
    unsigned int length = 0u;
};

using PfnNgxAppLogCallback = void (*)(const char* message, uint32_t logging_level, uint32_t source_component);

struct NgxLoggingInfo {
    PfnNgxAppLogCallback logging_callback = nullptr;
    uint32_t minimum_logging_level = 0u;
    bool disable_other_logging_sinks = false;
};

struct NgxFeatureCommonInfo {
    NgxPathListInfo path_list_info{};
    NgxParameter* internal_data = nullptr;
    NgxLoggingInfo logging_info{};
};

struct NgxProjectIdDescription {
    const char* project_id;
    uint32_t engine_type;
    const char* engine_version;
};

struct NgxApplicationIdentifier {
    uint32_t identifier_type = 0u; // 0 = ApplicationId, 1 = ProjectId
    union Value {
        NgxProjectIdDescription project_desc;
        unsigned long long application_id;
    } v{};
};

struct NgxFeatureDiscoveryInfo {
    uint32_t sdk_version = kNgxVersionApi;
    uint32_t feature_id = kNgxFeatureSuperSampling;
    NgxApplicationIdentifier identifier{};
    const wchar_t* application_data_path = nullptr;
    const NgxFeatureCommonInfo* feature_info = nullptr;
};

#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(NgxProjectIdDescription) == 0x18u);
static_assert(sizeof(NgxApplicationIdentifier) == 0x20u);
static_assert(offsetof(NgxFeatureDiscoveryInfo, sdk_version) == 0x00u);
static_assert(offsetof(NgxFeatureDiscoveryInfo, feature_id) == 0x04u);
static_assert(offsetof(NgxFeatureDiscoveryInfo, identifier) == 0x08u);
static_assert(offsetof(NgxFeatureDiscoveryInfo, application_data_path) == 0x28u);
static_assert(offsetof(NgxFeatureDiscoveryInfo, feature_info) == 0x30u);
static_assert(sizeof(NgxFeatureDiscoveryInfo) == 0x38u);
#endif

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

using PfnNgxVulkanGetFeatureInstanceExtReqs = NgxResult (*)(const NgxFeatureDiscoveryInfo* discovery_info,
                                                            uint32_t* out_ext_count,
                                                            VkExtensionProperties** out_ext_props);

using PfnNgxVulkanGetFeatureDeviceExtReqs = NgxResult (*)(VkInstance instance,
                                                          VkPhysicalDevice physical_device,
                                                          const NgxFeatureDiscoveryInfo* discovery_info,
                                                          uint32_t* out_ext_count,
                                                          VkExtensionProperties** out_ext_props);

using PfnNgxVulkanGetFeatureRequirements = NgxResult (*)(VkInstance instance,
                                                         VkPhysicalDevice physical_device,
                                                         const NgxFeatureDiscoveryInfo* discovery_info,
                                                         NgxFeatureRequirement* out_supported);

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
                                           const NgxFeatureCommonInfo* feature_info);

using PfnNgxVulkanInitProjectIdExt = NgxResult (*)(const char* project_id,
                                                   uint32_t engine_type,
                                                   const char* engine_version,
                                                   const wchar_t* application_data_path,
                                                   VkInstance instance,
                                                   VkPhysicalDevice physical_device,
                                                   VkDevice device,
                                                   PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                                                   PFN_vkGetDeviceProcAddr get_device_proc_addr,
                                                   uint32_t sdk_version,
                                                   const NgxFeatureCommonInfo* feature_info);

using PfnNgxVulkanShutdown = NgxResult (*)();
using PfnNgxVulkanShutdown1 = NgxResult (*)(VkDevice device);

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
    PfnNgxVulkanGetFeatureInstanceExtReqs get_feature_instance_ext_reqs = nullptr;
    PfnNgxVulkanGetFeatureDeviceExtReqs get_feature_device_ext_reqs = nullptr;
    PfnNgxVulkanGetFeatureRequirements get_feature_requirements = nullptr;
    PfnNgxVulkanInit init = nullptr;
    PfnNgxVulkanInitExt2 init_ext2 = nullptr;
    PfnNgxVulkanInitProjectIdExt init_project_id_ext = nullptr;
    PfnNgxVulkanShutdown shutdown = nullptr;
    PfnNgxVulkanShutdown1 shutdown1 = nullptr;
    PfnNgxVulkanGetCapabilityParameters get_capability_parameters = nullptr;
    PfnNgxVulkanAllocateParameters allocate_parameters = nullptr;
    PfnNgxVulkanDestroyParameters destroy_parameters = nullptr;
    PfnNgxVulkanCreateFeature1 create_feature1 = nullptr;
    PfnNgxVulkanReleaseFeature release_feature = nullptr;
    PfnNgxVulkanEvaluateFeature evaluate_feature = nullptr;

    [[nodiscard]] bool has_core_entry_points() const noexcept {
        return required_extensions != nullptr &&
               (init_ext2 != nullptr || init_project_id_ext != nullptr || init != nullptr) &&
               (shutdown1 != nullptr || shutdown != nullptr) &&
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
