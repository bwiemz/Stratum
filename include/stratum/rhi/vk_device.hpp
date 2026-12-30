#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_loader.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

struct VramStats {
    uint64_t tracked_used_bytes = 0;
    uint64_t tracked_peak_bytes = 0;
    uint64_t tracked_allocated_bytes = 0;
    uint64_t driver_usage_bytes = 0;
    uint64_t driver_budget_bytes = 0;
};

struct GpuAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint32_t memory_type_index = 0;
    uint32_t slab_index = UINT32_MAX;
    void* mapped = nullptr;
    core::GpuMemoryCategory category = core::GpuMemoryCategory::Misc;

    [[nodiscard]] bool is_valid() const noexcept { return memory != VK_NULL_HANDLE; }
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    GpuAllocation alloc{};
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    VkDeviceAddress device_address = 0;

    [[nodiscard]] bool is_valid() const noexcept { return buffer != VK_NULL_HANDLE; }
};

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    GpuAllocation alloc{};
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;

    [[nodiscard]] bool is_valid() const noexcept { return image != VK_NULL_HANDLE; }
};

class GpuAllocator {
public:
    GpuAllocator() = default;
    ~GpuAllocator();

    GpuAllocator(const GpuAllocator&) = delete;
    GpuAllocator& operator=(const GpuAllocator&) = delete;

    void init(const VkDispatchTable* vk,
              VkPhysicalDevice physical_device,
              VkDevice device,
              bool has_memory_budget,
              bool enable_bda,
              uint64_t initial_slab_bytes = 8ULL * 1024ULL * 1024ULL,
              uint64_t slab_bytes = 32ULL * 1024ULL * 1024ULL);

    void shutdown() noexcept;

    [[nodiscard]] Result<uint32_t> find_memory_type(uint32_t type_bits,
                                                    VkMemoryPropertyFlags required_flags,
                                                    VkMemoryPropertyFlags preferred_flags = 0) const;

    [[nodiscard]] Result<GpuAllocation> alloc(const VkMemoryRequirements& reqs,
                                              VkMemoryPropertyFlags required_flags,
                                              VkMemoryPropertyFlags preferred_flags = 0,
                                              bool is_optimal_image = false,
                                              core::GpuMemoryCategory category = core::GpuMemoryCategory::Count);

    void free(const GpuAllocation& alloc) noexcept;

    // Dedicated raw memory block for RenderGraph transient heap aliasing
    [[nodiscard]] Result<GpuAllocation> alloc_raw(VkDeviceSize size,
                                                  uint32_t memory_type_index,
                                                  bool map_memory = false,
                                                  core::GpuMemoryCategory category = core::GpuMemoryCategory::RenderGraph);
    void free_raw(const GpuAllocation& alloc) noexcept;

    // Optional scoped default category for attributing sub-renderer GPU allocations cleanly.
    void push_default_category(core::GpuMemoryCategory category) noexcept;
    void pop_default_category() noexcept;
    [[nodiscard]] core::GpuMemoryCategory active_default_category() const noexcept;

    [[nodiscard]] VramStats query_vram_stats() const;
    [[nodiscard]] std::vector<core::GpuSlabDebugInfo> slab_snapshots() const;
    [[nodiscard]] std::vector<core::GpuMemoryCategoryStats> category_snapshots() const;
    [[nodiscard]] double overall_fragmentation_pct() const noexcept;
    [[nodiscard]] uint32_t slab_count() const noexcept { return static_cast<uint32_t>(slabs_.size()); }
    [[nodiscard]] uint64_t used_bytes() const noexcept { return used_bytes_; }
    [[nodiscard]] uint64_t peak_used_bytes() const noexcept { return peak_used_bytes_; }
    [[nodiscard]] uint64_t allocated_bytes() const noexcept { return allocated_bytes_; }

private:
    struct CategoryCounter {
        uint64_t current_bytes = 0;
        uint64_t peak_bytes = 0;
        uint64_t allocation_count = 0;
    };

    void record_category_alloc(core::GpuMemoryCategory cat, uint64_t bytes) noexcept;
    void record_category_free(core::GpuMemoryCategory cat, uint64_t bytes) noexcept;
    [[nodiscard]] core::GpuMemoryCategory resolve_category(core::GpuMemoryCategory explicit_cat,
                                                           core::GpuMemoryCategory fallback_cat) const noexcept;
    struct FreeRange {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
    };

    struct Slab {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        uint32_t memory_type_index = 0;
        uint32_t heap_index = 0;
        bool host_visible = false;
        bool optimal_image = false;
        void* mapped = nullptr;
        std::vector<FreeRange> free_ranges;
    };

    const VkDispatchTable* vk_ = nullptr;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    bool has_memory_budget_ = false;
    bool enable_bda_ = false;
    uint64_t initial_slab_bytes_ = 8ULL * 1024ULL * 1024ULL;
    uint64_t slab_bytes_ = 32ULL * 1024ULL * 1024ULL;

    std::vector<Slab> slabs_;
    uint64_t used_bytes_ = 0;
    uint64_t peak_used_bytes_ = 0;
    uint64_t allocated_bytes_ = 0;
    CategoryCounter category_counters_[static_cast<size_t>(core::GpuMemoryCategory::Count)]{};
    std::vector<core::GpuMemoryCategory> category_stack_;
};

class ScopedGpuMemoryCategory {
public:
    ScopedGpuMemoryCategory(GpuAllocator& allocator, core::GpuMemoryCategory cat) noexcept
        : allocator_(&allocator) {
        allocator_->push_default_category(cat);
    }
    ~ScopedGpuMemoryCategory() noexcept {
        if (allocator_) {
            allocator_->pop_default_category();
        }
    }
    ScopedGpuMemoryCategory(const ScopedGpuMemoryCategory&) = delete;
    ScopedGpuMemoryCategory& operator=(const ScopedGpuMemoryCategory&) = delete;

private:
    GpuAllocator* allocator_ = nullptr;
};

struct ImageMipCopy {
    uint32_t mip_level = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    size_t data_offset = 0;
    size_t data_size = 0;
};

enum class ValidationSeverity : uint8_t {
    Info = 0,
    Warning = 1,
    Error = 2,
};

struct ValidationMessage {
    ValidationSeverity severity = ValidationSeverity::Error;
    bool is_sync_hazard = false;
    int32_t message_id_number = 0;
    std::string vuid;
    std::string message_id;
    std::string message;
};

struct ValidationReport {
    bool validation_enabled = false;
    bool sync_validation_enabled = false;
    bool best_practices_enabled = false;
    bool gpu_assisted_enabled = false;
    uint64_t error_count = 0;
    uint64_t sync_error_count = 0;
    uint64_t warning_count = 0;
    uint64_t filtered_count = 0;
    std::vector<ValidationMessage> recent_messages;
};

[[nodiscard]] std::string extract_vulkan_vuid(std::string_view message_id,
                                              std::string_view message);
[[nodiscard]] bool is_vulkan_sync_hazard(std::string_view vuid,
                                         std::string_view message_id,
                                         std::string_view message) noexcept;

struct VulkanLayerAvailability {
    bool validation_layer_available = false;
    bool sync_validation_available = false;
    std::string validation_layer_description;
    uint32_t validation_spec_version = 0u;
    uint32_t validation_impl_version = 0u;
};

[[nodiscard]] VulkanLayerAvailability probe_vulkan_validation_layers();
[[nodiscard]] Result<std::vector<VulkanDeviceSummary>> enumerate_vulkan_devices(
    VkSurfaceKHR surface = VK_NULL_HANDLE);

struct VkContextConfig {
    std::string app_name = "Stratum";
    bool enable_validation = false;
    bool require_validation = false;
    bool enable_sync_validation = false;
    bool enable_best_practices = false;
    bool enable_gpu_assisted = false;
    std::vector<std::string> allowed_vuids;
    uint32_t max_validation_messages = 64u;
    bool enable_surface = false;
    bool enable_hdr_swapchain = false;
    VkDeviceSelection device_selection{};
    std::vector<const char*> instance_extensions;
    uint64_t initial_slab_bytes = 8ULL * 1024ULL * 1024ULL;
    uint64_t slab_bytes = 32ULL * 1024ULL * 1024ULL;
    std::filesystem::path pipeline_cache_dir;
    bool enable_pipeline_cache = true;
};

class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    // Two-phase init allows creating a VkSurfaceKHR between instance and device creation.
    [[nodiscard]] Status init_instance(const VkContextConfig& config);
    [[nodiscard]] Status init_device(VkSurfaceKHR surface = VK_NULL_HANDLE);

    // Single-call convenience for headless initialization
    [[nodiscard]] Status init(const VkContextConfig& config);

    void shutdown() noexcept;

    [[nodiscard]] Result<GpuBuffer> create_buffer(VkDeviceSize size,
                                                  VkBufferUsageFlags usage,
                                                  VkMemoryPropertyFlags required_mem_flags,
                                                  VkMemoryPropertyFlags preferred_mem_flags = 0,
                                                  core::GpuMemoryCategory category = core::GpuMemoryCategory::Count);
    [[nodiscard]] Result<GpuBuffer> create_buffer_aligned(VkDeviceSize size,
                                                          VkBufferUsageFlags usage,
                                                          VkMemoryPropertyFlags required_mem_flags,
                                                          VkMemoryPropertyFlags preferred_mem_flags,
                                                          VkDeviceSize min_alignment,
                                                          core::GpuMemoryCategory category = core::GpuMemoryCategory::Count);
    void destroy_buffer(GpuBuffer& buf) noexcept;

    [[nodiscard]] Result<GpuImage> create_image(uint32_t width,
                                                uint32_t height,
                                                VkFormat format,
                                                VkImageUsageFlags usage,
                                                VkImageAspectFlags aspect,
                                                VkMemoryPropertyFlags mem_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                core::GpuMemoryCategory category = core::GpuMemoryCategory::Count);

    [[nodiscard]] Result<GpuImage> create_image_ex(uint32_t width,
                                                   uint32_t height,
                                                   uint32_t depth,
                                                   uint32_t mip_levels,
                                                   VkFormat format,
                                                   VkImageUsageFlags usage,
                                                   VkImageAspectFlags aspect,
                                                   VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D,
                                                   VkMemoryPropertyFlags mem_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                   uint32_t array_layers = 1,
                                                   VkImageCreateFlags create_flags = 0,
                                                   core::GpuMemoryCategory category = core::GpuMemoryCategory::Count);

    [[nodiscard]] Status upload_image_data(GpuImage& dst_image,
                                           const void* pixel_data,
                                           size_t byte_size,
                                           bool generate_mipmaps = true);

    // Uploads pre-generated mip levels (including BC1/BC3/BC5 block-compressed mipchains)
    // via multi-region vkCmdCopyBufferToImage without calling vkCmdBlitImage.
    [[nodiscard]] Status upload_image_mips(GpuImage& dst_image,
                                           const void* data,
                                           size_t total_byte_size,
                                           std::span<const ImageMipCopy> mips);

    void destroy_image(GpuImage& img) noexcept;

    [[nodiscard]] Status immediate_submit(const std::function<void(VkCommandBuffer)>& fn);

    [[nodiscard]] const VkDispatchTable& vk() const noexcept { return vk_; }
    [[nodiscard]] VkInstance instance() const noexcept { return instance_; }
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept { return physical_device_; }
    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] VkQueue graphics_queue() const noexcept { return graphics_queue_; }
    [[nodiscard]] uint32_t graphics_queue_family() const noexcept { return graphics_queue_family_; }
    [[nodiscard]] uint32_t selected_device_index() const noexcept { return selected_device_index_; }
    [[nodiscard]] const VkPhysicalDeviceProperties& device_properties() const noexcept { return device_props_; }
    [[nodiscard]] const VkPhysicalDeviceVulkan12Properties& vulkan12_properties() const noexcept {
        return vulkan12_props_;
    }
    [[nodiscard]] uint64_t dedicated_vram_bytes() const noexcept { return dedicated_vram_bytes_; }
    [[nodiscard]] uint32_t timestamp_valid_bits() const noexcept { return timestamp_valid_bits_; }
    [[nodiscard]] float timestamp_period_ns() const noexcept { return device_props_.limits.timestampPeriod; }
    [[nodiscard]] bool has_timestamps() const noexcept {
        return timestamp_valid_bits_ > 0u && device_props_.limits.timestampPeriod > 0.0f;
    }
    [[nodiscard]] bool has_memory_budget() const noexcept { return has_memory_budget_; }
    [[nodiscard]] bool has_swapchain() const noexcept { return has_swapchain_; }
    [[nodiscard]] bool has_swapchain_colorspace() const noexcept { return has_swapchain_colorspace_; }
    [[nodiscard]] bool instance_has_swapchain_colorspace() const noexcept {
        return instance_has_swapchain_colorspace_;
    }
    [[nodiscard]] bool has_hdr10_st2084() const noexcept { return has_hdr10_st2084_; }
    [[nodiscard]] bool has_scrgb_linear() const noexcept { return has_scrgb_linear_; }
    [[nodiscard]] bool has_bindless_textures() const noexcept { return has_bindless_textures_; }
    [[nodiscard]] bool has_fill_mode_non_solid() const noexcept { return has_fill_mode_non_solid_; }
    [[nodiscard]] bool has_independent_blend() const noexcept { return has_independent_blend_; }
    [[nodiscard]] bool has_texture_compression_bc() const noexcept { return has_texture_compression_bc_; }
    [[nodiscard]] bool has_mesh_shader() const noexcept { return has_mesh_shader_; }
    [[nodiscard]] bool mesh_shader_errata_disabled() const noexcept { return mesh_shader_errata_disabled_; }
    [[nodiscard]] bool has_fragment_stores_and_atomics() const noexcept { return has_fragment_stores_and_atomics_; }
    [[nodiscard]] bool has_sparse_binding() const noexcept { return has_sparse_binding_; }
    [[nodiscard]] bool has_sparse_residency_image2d() const noexcept { return has_sparse_residency_image2d_; }
    [[nodiscard]] bool has_acceleration_structure() const noexcept { return has_acceleration_structure_; }
    [[nodiscard]] bool has_ray_query() const noexcept { return has_ray_query_; }
    [[nodiscard]] bool has_ray_tracing_pipeline() const noexcept { return has_ray_tracing_pipeline_; }
    [[nodiscard]] bool has_timeline_semaphore() const noexcept { return has_timeline_semaphore_; }
    [[nodiscard]] bool has_multi_draw_indirect() const noexcept { return has_multi_draw_indirect_; }
    [[nodiscard]] bool has_draw_indirect_first_instance() const noexcept {
        return has_draw_indirect_first_instance_;
    }
    [[nodiscard]] bool has_device_extension(std::string_view name) const noexcept;
    [[nodiscard]] VulkanDeviceSummary device_summary() const;
    [[nodiscard]] const std::vector<VulkanDeviceSummary>& enumerated_devices() const noexcept {
        return enumerated_devices_;
    }
    [[nodiscard]] bool validation_layer_available() const noexcept { return validation_layer_available_; }
    [[nodiscard]] bool sync_validation_available() const noexcept { return sync_validation_available_; }
    [[nodiscard]] bool sync_validation_requested() const noexcept { return sync_validation_requested_; }
    [[nodiscard]] const std::string& sync_validation_reason() const noexcept { return sync_validation_reason_; }
    [[nodiscard]] const VkPhysicalDeviceMeshShaderPropertiesEXT& mesh_shader_properties() const noexcept {
        return mesh_shader_props_;
    }
    [[nodiscard]] const VkPhysicalDeviceAccelerationStructurePropertiesKHR& acceleration_structure_properties() const noexcept {
        return accel_struct_props_;
    }
    [[nodiscard]] const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& ray_tracing_pipeline_properties() const noexcept {
        return rt_pipeline_props_;
    }
    [[nodiscard]] bool validation_enabled() const noexcept { return validation_enabled_; }
    [[nodiscard]] bool validation_required() const noexcept { return validation_required_; }
    [[nodiscard]] bool sync_validation_enabled() const noexcept { return sync_validation_enabled_; }
    [[nodiscard]] bool best_practices_enabled() const noexcept { return best_practices_enabled_; }
    [[nodiscard]] bool gpu_assisted_enabled() const noexcept { return gpu_assisted_enabled_; }
    [[nodiscard]] uint64_t validation_error_count() const noexcept {
        return validation_error_count_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t validation_sync_error_count() const noexcept {
        return validation_sync_error_count_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t validation_warning_count() const noexcept {
        return validation_warning_count_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t validation_filtered_count() const noexcept {
        return validation_filtered_count_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::string last_validation_error() const;
    [[nodiscard]] ValidationReport validation_report() const;
    void clear_validation_report() noexcept;
    void set_allowed_vuids(std::vector<std::string> vuids);
    void add_allowed_vuid(std::string vuid);
    void clear_allowed_vuids();
    [[nodiscard]] bool is_vuid_allowed(std::string_view vuid) const;
    void record_validation_event_for_test(ValidationSeverity severity,
                                          std::string_view message_id,
                                          int32_t message_id_number,
                                          std::string_view message);
    [[nodiscard]] Status check_validation_errors() const;
    [[nodiscard]] bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    [[nodiscard]] GpuAllocator& allocator() noexcept { return allocator_; }
    [[nodiscard]] const GpuAllocator& allocator() const noexcept { return allocator_; }

    // Rank 15 Persistent VkPipelineCache
    [[nodiscard]] VkPipelineCache pipeline_cache() const noexcept { return pipeline_cache_; }
    [[nodiscard]] const PipelineCacheStats& pipeline_cache_stats() const noexcept {
        return pipeline_cache_stats_;
    }
    [[nodiscard]] const PipelineCacheDeviceKey& pipeline_cache_device_key() const noexcept {
        return pipeline_cache_key_;
    }
    [[nodiscard]] uint64_t query_pipeline_cache_bytes() const noexcept;
    void refresh_pipeline_cache_live_bytes() noexcept;
    [[nodiscard]] Status flush_pipeline_cache();

private:
    static VkBool32 debug_utils_callback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT types,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void* user_data);

    void record_validation_message(ValidationSeverity severity,
                                   std::string_view message_id,
                                   int32_t message_id_number,
                                   std::string_view message);
    [[nodiscard]] bool is_vuid_allowed_locked(std::string_view vuid,
                                              std::string_view message_id) const noexcept;

    VkDispatchTable vk_{};
    VkContextConfig config_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    uint32_t graphics_queue_family_ = UINT32_MAX;
    uint32_t selected_device_index_ = UINT32_MAX;
    VkPhysicalDeviceProperties device_props_{};
    VkPhysicalDeviceVulkan12Properties vulkan12_props_{};
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_shader_props_{};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR accel_struct_props_{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_pipeline_props_{};
    uint64_t dedicated_vram_bytes_ = 0ULL;
    uint32_t timestamp_valid_bits_ = 0u;
    VulkanDeviceSummary selected_device_summary_{};
    std::vector<VulkanDeviceSummary> enumerated_devices_;
    VkCommandPool immediate_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer immediate_cmd_ = VK_NULL_HANDLE;
    VkFence immediate_fence_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    PipelineCacheStats pipeline_cache_stats_{};
    PipelineCacheDeviceKey pipeline_cache_key_{};
    std::filesystem::path pipeline_cache_path_;
    GpuAllocator allocator_{};
    bool has_memory_budget_ = false;
    bool has_swapchain_ = false;
    bool has_swapchain_colorspace_ = false;
    bool instance_has_swapchain_colorspace_ = false;
    bool has_hdr10_st2084_ = false;
    bool has_scrgb_linear_ = false;
    bool has_bindless_textures_ = false;
    bool has_fill_mode_non_solid_ = false;
    bool has_independent_blend_ = false;
    bool has_texture_compression_bc_ = false;
    bool has_mesh_shader_ = false;
    bool mesh_shader_errata_disabled_ = false;
    bool has_fragment_stores_and_atomics_ = false;
    bool has_sparse_binding_ = false;
    bool has_sparse_residency_image2d_ = false;
    bool has_acceleration_structure_ = false;
    bool has_ray_query_ = false;
    bool has_ray_tracing_pipeline_ = false;
    bool has_timeline_semaphore_ = false;
    bool has_multi_draw_indirect_ = false;
    bool has_draw_indirect_first_instance_ = false;
    std::vector<std::string> enabled_device_extensions_;
    bool validation_layer_available_ = false;
    bool sync_validation_available_ = false;
    bool sync_validation_requested_ = false;
    std::string sync_validation_reason_;
    bool validation_enabled_ = false;
    bool validation_required_ = false;
    bool sync_validation_enabled_ = false;
    bool best_practices_enabled_ = false;
    bool gpu_assisted_enabled_ = false;
    // Preserved across shutdown() so post-teardown validation_report() reflects the
    // validation state active during the run alongside teardown error counts.
    bool report_validation_enabled_ = false;
    bool report_sync_validation_enabled_ = false;
    bool report_best_practices_enabled_ = false;
    bool report_gpu_assisted_enabled_ = false;
    uint32_t max_validation_messages_ = 64u;
    std::atomic<uint64_t> validation_error_count_{0};
    std::atomic<uint64_t> validation_sync_error_count_{0};
    std::atomic<uint64_t> validation_warning_count_{0};
    std::atomic<uint64_t> validation_filtered_count_{0};
    mutable std::mutex validation_mutex_{};
    std::string last_validation_error_;
    std::vector<ValidationMessage> validation_messages_;
    std::vector<std::string> allowed_vuids_;
};

} // namespace stratum::rhi
