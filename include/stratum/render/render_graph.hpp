#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::render {

struct RGImageHandle {
    uint32_t index = UINT32_MAX;
    [[nodiscard]] bool is_valid() const noexcept { return index != UINT32_MAX; }
    constexpr bool operator==(const RGImageHandle&) const = default;
};

struct RGBufferHandle {
    uint32_t index = UINT32_MAX;
    [[nodiscard]] bool is_valid() const noexcept { return index != UINT32_MAX; }
    constexpr bool operator==(const RGBufferHandle&) const = default;
};

enum class RGPassType : uint8_t {
    Compute = 0,
    Graphics = 1,
    Transfer = 2,
    RayTracing = 3
};

enum class RGUsage : uint8_t {
    ShaderRead = 0,
    ColorAttachment,
    DepthAttachment,
    StorageWrite,
    StorageRead,
    IndirectRead,
    TransferSrc,
    TransferDst
};

struct RGImageDesc {
    std::string name;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool transient = true;
    VkImage external_image = VK_NULL_HANDLE;
    VkImageView external_view = VK_NULL_HANDLE;
    VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct RGBufferDesc {
    std::string name;
    VkDeviceSize size = 256;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bool transient = true;
    VkBuffer external_buffer = VK_NULL_HANDLE;
};

struct RGLifetime {
    uint32_t first_pass = UINT32_MAX;
    uint32_t last_pass = 0;
    bool alive = false;
};

class RenderGraph;

// Zero-overhead opt-in observer attached to RenderGraph::execute() only when
// frame debugging is explicitly armed for a capture frame.
class IRenderGraphObserver {
public:
    virtual ~IRenderGraphObserver() = default;

    virtual void on_pass_barriers(uint32_t exec_idx,
                                  uint32_t decl_idx,
                                  std::string_view pass_name,
                                  const std::vector<core::FrameDebugBarrier>& barriers) {
        (void)exec_idx;
        (void)decl_idx;
        (void)pass_name;
        (void)barriers;
    }

    virtual void on_pass_executed(uint32_t exec_idx,
                                  uint32_t decl_idx,
                                  std::string_view pass_name,
                                  double cpu_submit_ms) {
        (void)exec_idx;
        (void)decl_idx;
        (void)pass_name;
        (void)cpu_submit_ms;
    }
};

class RGPassBuilder {
public:
    RGPassBuilder(RenderGraph& graph, uint32_t pass_index) noexcept
        : graph_(graph), pass_index_(pass_index) {}

    RGImageHandle read(RGImageHandle img, RGUsage usage = RGUsage::ShaderRead);
    RGImageHandle write(RGImageHandle img, RGUsage usage = RGUsage::ColorAttachment);
    RGBufferHandle read(RGBufferHandle buf, RGUsage usage = RGUsage::StorageRead);
    RGBufferHandle write(RGBufferHandle buf, RGUsage usage = RGUsage::StorageWrite);
    void set_side_effect(bool enabled = true);

private:
    RenderGraph& graph_;
    uint32_t pass_index_;
};

class RenderGraph {
public:
    using SetupFn = std::function<void(RGPassBuilder&)>;
    using ExecFn = std::function<void(VkCommandBuffer, const RenderGraph&)>;

    RenderGraph() = default;
    ~RenderGraph();

    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    void reset(rhi::VkContext* ctx = nullptr) noexcept;

    RGImageHandle create_image(const RGImageDesc& desc);
    RGBufferHandle create_buffer(const RGBufferDesc& desc);

    RGImageHandle import_image(std::string name,
                               VkImage image,
                               VkImageView view,
                               uint32_t width,
                               uint32_t height,
                               VkFormat format,
                               VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                               VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED,
                               uint32_t mip_levels = 1,
                               VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D,
                               uint32_t depth = 1,
                               uint32_t array_layers = 1);

    RGBufferHandle import_buffer(std::string name,
                                 VkBuffer buffer,
                                 VkDeviceSize size);

    void mark_output(RGImageHandle img);
    void mark_output(RGBufferHandle buf);

    uint32_t add_compute_pass(std::string name, SetupFn setup, ExecFn exec);
    uint32_t add_graphics_pass(std::string name, SetupFn setup, ExecFn exec);
    uint32_t add_transfer_pass(std::string name, SetupFn setup, ExecFn exec);
    uint32_t add_ray_tracing_pass(std::string name, SetupFn setup, ExecFn exec);

    // Compiles DAG: dead-pass culling, topological sort, lifetime intervals,
    // and transient memory aliasing. Passing ctx == nullptr runs virtual-only
    // compilation (ideal for unit tests without GPU allocations).
    [[nodiscard]] Status compile(rhi::VkContext* ctx = nullptr);

    void execute(VkCommandBuffer cmd,
                 const rhi::VkDispatchTable& vk,
                 IRenderGraphObserver* observer = nullptr);

    // Populates RenderGraph pass DAG, dependencies, resource reads/writes, lifetimes,
    // and aliasing metrics into `out`. When `simulate_barriers` is true (e.g. virtual
    // CPU-only graphs), simulates Sync2 barrier transitions without issuing Vulkan calls.
    void inspect_capture(core::FrameDebugCapture& out,
                         bool include_culled = true,
                         bool simulate_barriers = false) const;

    // Human-readable Vulkan Sync2 / format stringifiers for frame-capture diagnostics
    [[nodiscard]] static std::string vk_format_name(VkFormat format);
    [[nodiscard]] static std::string vk_layout_name(VkImageLayout layout);
    [[nodiscard]] static std::string vk_stage2_name(VkPipelineStageFlags2 stage);
    [[nodiscard]] static std::string vk_access2_name(VkAccessFlags2 access);
    [[nodiscard]] static const char* pass_type_name(RGPassType type) noexcept;

    // For cached per-frame RenderGraph reuse without reallocation/recompilation
    struct RGImageState {
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;
    };

    void reset_transient_states() noexcept;
    void set_image_state(RGImageHandle h,
                         VkImageLayout layout,
                         VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                         VkAccessFlags2 access = VK_ACCESS_2_NONE) noexcept;
    void set_image_state(RGImageHandle h, const RGImageState& state) noexcept;
    void set_imported_buffer(RGBufferHandle h, VkBuffer buffer, VkDeviceSize size) noexcept;
    [[nodiscard]] VkImageLayout get_image_layout(RGImageHandle h) const noexcept;
    [[nodiscard]] RGImageState get_image_state(RGImageHandle h) const noexcept;

    [[nodiscard]] VkImage get_image(RGImageHandle h) const noexcept;
    [[nodiscard]] VkImageView get_image_view(RGImageHandle h) const noexcept;
    [[nodiscard]] VkBuffer get_buffer(RGBufferHandle h) const noexcept;

    [[nodiscard]] uint32_t compiled_pass_count() const noexcept {
        return static_cast<uint32_t>(compiled_order_.size());
    }
    [[nodiscard]] uint32_t total_pass_count() const noexcept {
        return static_cast<uint32_t>(passes_.size());
    }
    [[nodiscard]] uint32_t culled_pass_count() const noexcept {
        return static_cast<uint32_t>(passes_.size() - compiled_order_.size());
    }
    [[nodiscard]] bool is_pass_culled(uint32_t pass_index) const noexcept;
    [[nodiscard]] bool is_pass_culled(std::string_view name) const noexcept;

    [[nodiscard]] RGLifetime image_lifetime(RGImageHandle h) const noexcept;
    [[nodiscard]] RGLifetime buffer_lifetime(RGBufferHandle h) const noexcept;

    [[nodiscard]] uint64_t total_unaliased_bytes() const noexcept { return unaliased_bytes_; }
    [[nodiscard]] uint64_t total_aliased_bytes() const noexcept { return aliased_bytes_; }
    [[nodiscard]] uint64_t alias_savings_bytes() const noexcept {
        return unaliased_bytes_ > aliased_bytes_ ? (unaliased_bytes_ - aliased_bytes_) : 0ULL;
    }
    [[nodiscard]] uint32_t last_barrier_batch_count() const noexcept { return last_barrier_batches_; }

    // Helper mapping RGUsage + pass type to Vulkan synchronization2 masks & layout
    static void usage_to_sync2(RGPassType pass_type,
                               RGUsage usage,
                               VkPipelineStageFlags2& out_stage,
                               VkAccessFlags2& out_access,
                               VkImageLayout& out_layout);

private:
    friend class RGPassBuilder;

    struct ResourceAccess {
        bool is_image = true;
        uint32_t resource_index = 0;
        RGUsage usage = RGUsage::ShaderRead;
        bool is_write = false;
    };

    struct PassNode {
        std::string name;
        RGPassType type = RGPassType::Compute;
        ExecFn exec;
        std::vector<ResourceAccess> accesses;
        bool side_effect = false;
        bool culled = false;
    };

    struct ImageResource {
        RGImageDesc desc;
        bool is_output = false;
        RGLifetime lifetime{};
        VkImage vk_image = VK_NULL_HANDLE;
        VkImageView vk_view = VK_NULL_HANDLE;
        VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 last_access = VK_ACCESS_2_NONE;
        VkDeviceSize aliased_offset = 0;
        VkDeviceSize mem_size = 0;
        VkDeviceSize mem_align = 65536;
        uint32_t mem_type_bits = 0xFFFFFFFFu;
        bool owns_vk_handles = false;
    };

    struct BufferResource {
        RGBufferDesc desc;
        bool is_output = false;
        RGLifetime lifetime{};
        VkBuffer vk_buffer = VK_NULL_HANDLE;
        VkPipelineStageFlags2 last_stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 last_access = VK_ACCESS_2_NONE;
        VkDeviceSize aliased_offset = 0;
        VkDeviceSize mem_size = 0;
        VkDeviceSize mem_align = 256;
        uint32_t mem_type_bits = 0xFFFFFFFFu;
        bool owns_vk_handles = false;
    };

    // Everything one pass does to one resource, merged so that it needs a single barrier.
    struct PassSync {
        uint32_t resource_index = 0;
        bool is_image = true;
        bool is_write = false;
        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };
    static void collect_pass_sync(const PassNode& node, std::vector<PassSync>& out);

    // Moves a resource's tracked state past `use` and returns whether a barrier must come first.
    // Consecutive reads accumulate in `stage`/`access`: a reader in a stage the last write (or
    // layout transition) was not made visible to needs its own barrier, and the next write has to
    // wait for every reader, not only the latest.
    [[nodiscard]] static bool advance_sync_state(const PassSync& use,
                                                 VkImageLayout& layout,
                                                 VkPipelineStageFlags2& stage,
                                                 VkAccessFlags2& access) noexcept;

    uint32_t add_pass_internal(std::string name, RGPassType type, SetupFn setup, ExecFn exec);
    void release_transient_vk_resources(rhi::VkContext* ctx) noexcept;

    std::vector<ImageResource> images_;
    std::vector<BufferResource> buffers_;
    std::vector<PassNode> passes_;
    std::vector<uint32_t> compiled_order_;
    std::vector<std::vector<uint32_t>> compiled_pass_deps_;

    rhi::VkContext* bound_ctx_ = nullptr;
    rhi::GpuAllocation transient_image_heap_{};
    rhi::GpuAllocation transient_buffer_heap_{};
    uint64_t unaliased_bytes_ = 0;
    uint64_t aliased_bytes_ = 0;
    uint32_t last_barrier_batches_ = 0;
};

} // namespace stratum::render
