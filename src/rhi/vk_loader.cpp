#include "stratum/rhi/vk_loader.hpp"
#include "stratum/core/os.hpp"

#include <array>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
    #include <dlfcn.h>
    #include <link.h>
#endif

namespace stratum::rhi {

namespace {

// Process-lifetime dynamic handle for the system Vulkan loader library (mirrors gl_loader.cpp)
// so driver ICD dispatch hooks and loader symbol tables are never prematurely unmapped across
// repeated Vulkan device init/shutdown cycles.
struct CachedVkLoader {
    std::mutex mutex;
    bool probed = false;
    void* handle = nullptr;
    std::string error_msg;
};

CachedVkLoader& vk_loader_cache() {
    static CachedVkLoader s_cache;
    return s_cache;
}

Result<void*> acquire_vulkan_loader_library() {
    auto& cache = vk_loader_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    if (cache.handle != nullptr) {
        return cache.handle;
    }
    if (cache.probed) {
        return std::unexpected(make_error(ErrorCode::VulkanError, cache.error_msg));
    }
    cache.probed = true;
#if defined(_WIN32)
    auto res = core::os_load_library("vulkan-1.dll");
    if (!res) {
        cache.error_msg = "Failed to load vulkan-1.dll: " + res.error().message;
        return std::unexpected(make_error(ErrorCode::VulkanError, cache.error_msg));
    }
    cache.handle = *res;
#elif defined(__APPLE__)
    auto res = core::os_load_library("libvulkan.1.dylib");
    if (!res) {
        res = core::os_load_library("libMoltenVK.dylib");
    }
    if (!res) {
        cache.error_msg = "Failed to load Vulkan library: " + res.error().message;
        return std::unexpected(make_error(ErrorCode::VulkanError, cache.error_msg));
    }
    cache.handle = *res;
#else
    auto res = core::os_load_library("libvulkan.so.1");
    if (!res) {
        res = core::os_load_library("libvulkan.so");
    }
    if (!res) {
        cache.error_msg = "Failed to load libvulkan.so.1: " + res.error().message;
        return std::unexpected(make_error(ErrorCode::VulkanError, cache.error_msg));
    }
    cache.handle = *res;
#endif
    return cache.handle;
}

template <typename Fn>
[[nodiscard]] bool resolve_instance_fn(PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                                       const char* name, Fn& out_fn, bool required = true,
                                       std::string* missing = nullptr) {
    out_fn = reinterpret_cast<Fn>(gipa(instance, name));
    if (!out_fn && required && missing) {
        *missing = name;
        return false;
    }
    return out_fn != nullptr || !required;
}

template <typename Fn>
[[nodiscard]] bool resolve_device_fn(PFN_vkGetDeviceProcAddr gdpa, VkDevice device,
                                     const char* name, Fn& out_fn, bool required = true,
                                     std::string* missing = nullptr) {
    out_fn = reinterpret_cast<Fn>(gdpa(device, name));
    if (!out_fn && required && missing) {
        *missing = name;
        return false;
    }
    return out_fn != nullptr || !required;
}

} // namespace

Status VkDispatchTable::load_global() {
    if (!lib_handle) {
        auto res = acquire_vulkan_loader_library();
        if (!res) {
            return std::unexpected(res.error());
        }
        lib_handle = *res;
    }

    auto gipa_res = core::os_get_symbol(lib_handle, "vkGetInstanceProcAddr");
    if (!gipa_res) {
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            "Failed to resolve vkGetInstanceProcAddr: " + gipa_res.error().message));
    }
    void* gipa_ptr = *gipa_res;
    std::memcpy(&get_instance_proc_addr, &gipa_ptr, sizeof(get_instance_proc_addr));
    if (!get_instance_proc_addr) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkGetInstanceProcAddr resolved to null"));
    }

    std::string missing;
    if (!resolve_instance_fn(get_instance_proc_addr, nullptr, "vkEnumerateInstanceVersion",
                             enumerate_instance_version, false, &missing) ||
        !resolve_instance_fn(get_instance_proc_addr, nullptr, "vkEnumerateInstanceLayerProperties",
                             enumerate_instance_layer_properties, true, &missing) ||
        !resolve_instance_fn(get_instance_proc_addr, nullptr, "vkEnumerateInstanceExtensionProperties",
                             enumerate_instance_extension_properties, true, &missing) ||
        !resolve_instance_fn(get_instance_proc_addr, nullptr, "vkCreateInstance",
                             create_instance, true, &missing)) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "Failed to resolve global Vulkan symbol: " + missing));
    }
    return {};
}

Status VkDispatchTable::load_instance(VkInstance instance, bool load_surface_ext) {
    if (!get_instance_proc_addr || !instance) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "load_instance requires loaded global table and valid VkInstance"));
    }

    std::string missing;
    const bool ok =
        resolve_instance_fn(get_instance_proc_addr, instance, "vkDestroyInstance", destroy_instance, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkEnumeratePhysicalDevices", enumerate_physical_devices, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceProperties", get_physical_device_properties, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceProperties2", get_physical_device_properties2, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceFeatures2", get_physical_device_features2, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceQueueFamilyProperties", get_physical_device_queue_family_properties, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceMemoryProperties", get_physical_device_memory_properties, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceMemoryProperties2", get_physical_device_memory_properties2, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkEnumerateDeviceExtensionProperties", enumerate_device_extension_properties, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkCreateDevice", create_device, true, &missing) &&
        resolve_instance_fn(get_instance_proc_addr, instance, "vkGetDeviceProcAddr", get_device_proc_addr, true, &missing);

    if (!ok) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "Failed to resolve Vulkan instance symbol: " + missing));
    }

    (void)resolve_instance_fn(get_instance_proc_addr, instance,
                              "vkCreateDebugUtilsMessengerEXT",
                              create_debug_utils_messenger_ext, false, nullptr);
    (void)resolve_instance_fn(get_instance_proc_addr, instance,
                              "vkDestroyDebugUtilsMessengerEXT",
                              destroy_debug_utils_messenger_ext, false, nullptr);

    if (load_surface_ext) {
        const bool surf_ok =
            resolve_instance_fn(get_instance_proc_addr, instance, "vkDestroySurfaceKHR", destroy_surface_khr, true, &missing) &&
            resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceSurfaceSupportKHR", get_physical_device_surface_support_khr, true, &missing) &&
            resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR", get_physical_device_surface_capabilities_khr, true, &missing) &&
            resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceSurfaceFormatsKHR", get_physical_device_surface_formats_khr, true, &missing) &&
            resolve_instance_fn(get_instance_proc_addr, instance, "vkGetPhysicalDeviceSurfacePresentModesKHR", get_physical_device_surface_present_modes_khr, true, &missing);
        if (!surf_ok) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to resolve VK_KHR_surface symbol: " + missing));
        }
    }
    return {};
}

Status VkDispatchTable::load_device(VkDevice device,
                                    bool load_swapchain_ext,
                                    bool load_mesh_shader_ext,
                                    bool load_accel_struct_ext,
                                    bool load_rt_pipeline_ext) {
    if (!get_device_proc_addr || !device) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "load_device requires valid vkGetDeviceProcAddr and VkDevice"));
    }

    std::string missing;
    const bool ok =
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyDevice", destroy_device, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetDeviceQueue", get_device_queue, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDeviceWaitIdle", device_wait_idle, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkQueueSubmit", queue_submit, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkQueueBindSparse", queue_bind_sparse, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkQueueWaitIdle", queue_wait_idle, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkAllocateMemory", allocate_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkFreeMemory", free_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkMapMemory", map_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkUnmapMemory", unmap_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateBuffer", create_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyBuffer", destroy_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetBufferMemoryRequirements", get_buffer_memory_requirements, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkBindBufferMemory", bind_buffer_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetBufferDeviceAddress", get_buffer_device_address, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateImage", create_image, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyImage", destroy_image, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetImageMemoryRequirements", get_image_memory_requirements, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetImageSparseMemoryRequirements", get_image_sparse_memory_requirements, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkBindImageMemory", bind_image_memory, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateImageView", create_image_view, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyImageView", destroy_image_view, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateSampler", create_sampler, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroySampler", destroy_sampler, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateShaderModule", create_shader_module, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyShaderModule", destroy_shader_module, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateDescriptorSetLayout", create_descriptor_set_layout, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyDescriptorSetLayout", destroy_descriptor_set_layout, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateDescriptorPool", create_descriptor_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyDescriptorPool", destroy_descriptor_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkAllocateDescriptorSets", allocate_descriptor_sets, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkUpdateDescriptorSets", update_descriptor_sets, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreatePipelineCache", create_pipeline_cache, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyPipelineCache", destroy_pipeline_cache, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetPipelineCacheData", get_pipeline_cache_data, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkMergePipelineCaches", merge_pipeline_caches, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreatePipelineLayout", create_pipeline_layout, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyPipelineLayout", destroy_pipeline_layout, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateGraphicsPipelines", create_graphics_pipelines, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateComputePipelines", create_compute_pipelines, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyPipeline", destroy_pipeline, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateCommandPool", create_command_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyCommandPool", destroy_command_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkResetCommandPool", reset_command_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkAllocateCommandBuffers", allocate_command_buffers, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkFreeCommandBuffers", free_command_buffers, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkBeginCommandBuffer", begin_command_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkEndCommandBuffer", end_command_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkResetCommandBuffer", reset_command_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateSemaphore", create_semaphore, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroySemaphore", destroy_semaphore, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateFence", create_fence, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyFence", destroy_fence, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkWaitForFences", wait_for_fences, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkResetFences", reset_fences, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCreateQueryPool", create_query_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkDestroyQueryPool", destroy_query_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkGetQueryPoolResults", get_query_pool_results, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdPipelineBarrier2", cmd_pipeline_barrier2, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBeginRendering", cmd_begin_rendering, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdEndRendering", cmd_end_rendering, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBindPipeline", cmd_bind_pipeline, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBindDescriptorSets", cmd_bind_descriptor_sets, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdPushConstants", cmd_push_constants, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBindVertexBuffers", cmd_bind_vertex_buffers, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBindIndexBuffer", cmd_bind_index_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdSetViewport", cmd_set_viewport, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdSetScissor", cmd_set_scissor, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdSetDepthBias", cmd_set_depth_bias, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdDispatch", cmd_dispatch, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdDispatchIndirect", cmd_dispatch_indirect, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdDrawIndexedIndirectCount", cmd_draw_indexed_indirect_count, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdDraw", cmd_draw, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdDrawIndexed", cmd_draw_indexed, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdCopyBuffer", cmd_copy_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdCopyBufferToImage", cmd_copy_buffer_to_image, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdCopyImageToBuffer", cmd_copy_image_to_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdBlitImage", cmd_blit_image, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdFillBuffer", cmd_fill_buffer, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdClearColorImage", cmd_clear_color_image, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdResetQueryPool", cmd_reset_query_pool, true, &missing) &&
        resolve_device_fn(get_device_proc_addr, device, "vkCmdWriteTimestamp", cmd_write_timestamp, true, &missing);

    if (!ok) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "Failed to resolve Vulkan device symbol: " + missing));
    }

    if (load_swapchain_ext) {
        const bool sw_ok =
            resolve_device_fn(get_device_proc_addr, device, "vkCreateSwapchainKHR", create_swapchain_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkDestroySwapchainKHR", destroy_swapchain_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkGetSwapchainImagesKHR", get_swapchain_images_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkAcquireNextImageKHR", acquire_next_image_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkQueuePresentKHR", queue_present_khr, true, &missing);
        if (!sw_ok) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to resolve VK_KHR_swapchain symbol: " + missing));
        }
    }

    if (load_mesh_shader_ext) {
        const bool ms_ok =
            resolve_device_fn(get_device_proc_addr, device, "vkCmdDrawMeshTasksEXT", cmd_draw_mesh_tasks_ext, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdDrawMeshTasksIndirectEXT", cmd_draw_mesh_tasks_indirect_ext, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdDrawMeshTasksIndirectCountEXT", cmd_draw_mesh_tasks_indirect_count_ext, true, &missing);
        if (!ms_ok) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to resolve VK_EXT_mesh_shader symbol: " + missing));
        }
    }

    if (load_accel_struct_ext) {
        const bool as_ok =
            resolve_device_fn(get_device_proc_addr, device, "vkCreateAccelerationStructureKHR", create_acceleration_structure_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkDestroyAccelerationStructureKHR", destroy_acceleration_structure_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkGetAccelerationStructureBuildSizesKHR", get_acceleration_structure_build_sizes_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkGetAccelerationStructureDeviceAddressKHR", get_acceleration_structure_device_address_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdBuildAccelerationStructuresKHR", cmd_build_acceleration_structures_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdCopyAccelerationStructureKHR", cmd_copy_acceleration_structure_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdWriteAccelerationStructuresPropertiesKHR", cmd_write_acceleration_structures_properties_khr, true, &missing);
        if (!as_ok) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to resolve VK_KHR_acceleration_structure symbol: " + missing));
        }
    }

    if (load_rt_pipeline_ext) {
        const bool rtp_ok =
            resolve_device_fn(get_device_proc_addr, device, "vkCreateRayTracingPipelinesKHR", create_ray_tracing_pipelines_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkGetRayTracingShaderGroupHandlesKHR", get_ray_tracing_shader_group_handles_khr, true, &missing) &&
            resolve_device_fn(get_device_proc_addr, device, "vkCmdTraceRaysKHR", cmd_trace_rays_khr, true, &missing);
        if (!rtp_ok) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "Failed to resolve VK_KHR_ray_tracing_pipeline symbol: " + missing));
        }
    }
    return {};
}

void VkDispatchTable::load_debug_labels(VkDevice device) noexcept {
    (void)resolve_device_fn(get_device_proc_addr, device, "vkCmdBeginDebugUtilsLabelEXT",
                            cmd_begin_debug_utils_label_ext, false, nullptr);
    (void)resolve_device_fn(get_device_proc_addr, device, "vkCmdEndDebugUtilsLabelEXT",
                            cmd_end_debug_utils_label_ext, false, nullptr);
    if (!cmd_end_debug_utils_label_ext) {
        cmd_begin_debug_utils_label_ext = nullptr;
    }
}

void VkDispatchTable::pin_driver_modules_for_sanitizer() noexcept {
#if defined(__linux__)
    bool under_asan = false;
#if defined(__SANITIZE_ADDRESS__)
    under_asan = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    under_asan = true;
#endif
#endif
    // On Linux glibc, NVIDIA Vulkan ICD DSOs (`libGLX_nvidia.so.*`, `libnvidia-tls.so.*`)
    // use initial-exec static TLS (`DF_STATIC_TLS`). Repeated vkCreateInstance/vkDestroyInstance
    // cycles (e.g. multi-GPU enumeration, probing, or device switching) repeatedly dlopen/dlclose
    // these DSOs and can exhaust glibc's static TLS surplus once threads exist, causing
    // `libnvidia-tls.so: cannot allocate memory in static TLS block` and hiding NVIDIA GPUs.
    // Pin NVIDIA static-TLS DSOs with RTLD_NODELETE in all Linux builds; under ASan/LSan, pin
    // the full external graphics driver stack so LSan never reports `(<unknown module>)`.
    std::vector<std::string> driver_paths;
    struct CallbackCtx {
        std::vector<std::string>* paths;
        bool pin_all_for_asan;
    };
    CallbackCtx cb_ctx{&driver_paths, under_asan};
    ::dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t /*size*/, void* data) -> int {
            if (!info || !info->dlpi_name || info->dlpi_name[0] == '\0' || !data) {
                return 0;
            }
            const auto* ctx = static_cast<const CallbackCtx*>(data);
            const std::string_view name(info->dlpi_name);
            if (!ctx->pin_all_for_asan) {
                static constexpr std::array<std::string_view, 2> kStaticTlsTokens = {
                    "libGLX_nvidia", "libnvidia-"
                };
                for (std::string_view tok : kStaticTlsTokens) {
                    if (name.find(tok) != std::string_view::npos) {
                        ctx->paths->emplace_back(name);
                        break;
                    }
                }
                return 0;
            }
            static constexpr std::array<std::string_view, 20> kDriverTokens = {
                "libvulkan", "libVkLayer_", "libGLX_nvidia", "libnvidia-",
                "libEGL", "libGL", "libglapi", "libLLVM", "libgallium",
                "libdrm", "libgbm", "libmesa", "swrast", "libcuda",
                "libxcb", "libX11", "libwayland", "libdbus", "libexpat", "libzstd"
            };
            for (std::string_view tok : kDriverTokens) {
                if (name.find(tok) != std::string_view::npos) {
                    ctx->paths->emplace_back(name);
                    break;
                }
            }
            return 0;
        },
        &cb_ctx);
    for (const std::string& path : driver_paths) {
        (void)::dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
    }
#endif
}

void VkDispatchTable::unload() noexcept {
    // Keep the process-lifetime Vulkan loader handle cached (like gl_loader.cpp)
    // so driver ICDs and symbol tables are not prematurely unmapped before exit.
    *this = VkDispatchTable{};
}

} // namespace stratum::rhi
