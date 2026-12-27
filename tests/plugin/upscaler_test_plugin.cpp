#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/rhi/vk_abi.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>

namespace {

struct UpscalerPluginState {
    const StratumPluginHost* host = nullptr;
    StratumPluginContext* ctx = nullptr;
    void* scratch_buf = nullptr;

    int32_t dup_rc = STRATUM_PLUGIN_OK;
    int32_t invalid_null_name_rc = STRATUM_PLUGIN_OK;
    int32_t invalid_null_eval_rc = STRATUM_PLUGIN_OK;

    std::atomic<uint32_t> unsupported_probes{0u};
    std::atomic<uint32_t> supported_probes{0u};
    std::atomic<uint32_t> init_count{0u};
    std::atomic<uint32_t> eval_count{0u};
    std::atomic<uint32_t> shutdown_count{0u};
    std::atomic<uint32_t> last_render_w{0u};
    std::atomic<uint32_t> last_display_w{0u};
    std::atomic<bool> valid_vk_handles{false};

    PFN_vkCmdPipelineBarrier2 cmd_barrier2 = nullptr;
    PFN_vkCmdClearColorImage cmd_clear_color = nullptr;
};

UpscalerPluginState* g_state = nullptr;

void write_cstr(char* dst, size_t cap, const std::string& s) {
    if (!dst || cap == 0u) return;
    const size_t n = (s.size() < cap - 1u) ? s.size() : (cap - 1u);
    if (n > 0u) std::memcpy(dst, s.data(), n);
    dst[n] = '\0';
}

int32_t unsupported_is_supported(const StratumPluginUpscalerInitDesc* desc, void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (st && desc && desc->struct_size >= sizeof(StratumPluginUpscalerInitDesc)) {
        st->unsupported_probes.fetch_add(1u, std::memory_order_relaxed);
    }
    return 0; // Explicitly report unsupported so UpscalerManager falls through to lower-priority provider
}

int32_t unsupported_init(const StratumPluginUpscalerInitDesc*, void*) {
    return STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t unsupported_eval(const StratumPluginUpscalerDispatchDesc*, void*) {
    return STRATUM_PLUGIN_ERR_INTERNAL;
}

void unsupported_shutdown(void*) {}

int32_t active_is_supported(const StratumPluginUpscalerInitDesc* desc, void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (!st || !desc || desc->struct_size < sizeof(StratumPluginUpscalerInitDesc)) {
        return 0;
    }
    st->supported_probes.fetch_add(1u, std::memory_order_relaxed);
    return (desc->vk_device != nullptr && desc->vk_get_device_proc_addr != nullptr) ? 1 : 0;
}

int32_t active_init(const StratumPluginUpscalerInitDesc* desc, void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (!st || !desc || desc->vk_device == nullptr || desc->vk_get_device_proc_addr == nullptr) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(desc->vk_get_device_proc_addr);
    auto dev = reinterpret_cast<VkDevice>(desc->vk_device);
    st->cmd_barrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(gdpa(dev, "vkCmdPipelineBarrier2"));
    st->cmd_clear_color = reinterpret_cast<PFN_vkCmdClearColorImage>(gdpa(dev, "vkCmdClearColorImage"));
    st->last_render_w.store(desc->render_width, std::memory_order_relaxed);
    st->last_display_w.store(desc->display_width, std::memory_order_relaxed);
    st->valid_vk_handles.store(
        desc->vk_instance != nullptr &&
        desc->vk_physical_device != nullptr &&
        desc->vk_device != nullptr &&
        st->cmd_barrier2 != nullptr &&
        st->cmd_clear_color != nullptr,
        std::memory_order_relaxed);
    st->init_count.fetch_add(1u, std::memory_order_relaxed);
    return st->valid_vk_handles.load(std::memory_order_relaxed)
        ? STRATUM_PLUGIN_OK
        : STRATUM_PLUGIN_ERR_INTERNAL;
}

int32_t active_eval(const StratumPluginUpscalerDispatchDesc* desc, void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (!st || !desc || !desc->vk_command_buffer || !desc->output_image ||
        !desc->color_image || !desc->color_view || !desc->depth_image ||
        !desc->velocity_image || !desc->output_view ||
        !st->cmd_barrier2 || !st->cmd_clear_color) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }

    auto cmd = reinterpret_cast<VkCommandBuffer>(desc->vk_command_buffer);
    auto out_img = reinterpret_cast<VkImage>(desc->output_image);

    // Transition/sync within VK_IMAGE_LAYOUT_GENERAL for clear write, then back to compute storage write
    VkImageMemoryBarrier2 to_clear{};
    to_clear.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    to_clear.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    to_clear.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    to_clear.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    to_clear.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    to_clear.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_clear.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_clear.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_clear.image = out_img;
    to_clear.subresourceRange = VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep0{};
    dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep0.imageMemoryBarrierCount = 1u;
    dep0.pImageMemoryBarriers = &to_clear;
    st->cmd_barrier2(cmd, &dep0);

    // Distinct HDR emerald green output so GPU test verifies plugin evaluate() wrote out_upscaled_hdr
    const VkClearColorValue emerald{{0.08f, 0.90f, 0.25f, 1.0f}};
    const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    st->cmd_clear_color(cmd, out_img, VK_IMAGE_LAYOUT_GENERAL, &emerald, 1u, &rng);

    VkImageMemoryBarrier2 to_storage = to_clear;
    to_storage.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    to_storage.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    to_storage.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    to_storage.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

    VkDependencyInfo dep1{};
    dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep1.imageMemoryBarrierCount = 1u;
    dep1.pImageMemoryBarriers = &to_storage;
    st->cmd_barrier2(cmd, &dep1);

    st->eval_count.fetch_add(1u, std::memory_order_relaxed);
    return STRATUM_PLUGIN_OK;
}

void active_shutdown(void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (st) {
        st->shutdown_count.fetch_add(1u, std::memory_order_relaxed);
    }
}

int32_t mcp_upscaler_stats(StratumPluginMcpCallContext* mctx, void* ud) {
    auto* st = static_cast<UpscalerPluginState*>(ud);
    if (!mctx || !st) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    char buf[512]{};
    std::snprintf(
        buf, sizeof(buf),
        "{\"dup_rc\":%d,\"invalid_null_name_rc\":%d,\"invalid_null_eval_rc\":%d,"
        "\"unsupported_probes\":%u,\"supported_probes\":%u,\"init_count\":%u,"
        "\"eval_count\":%u,\"shutdown_count\":%u,\"last_render_w\":%u,"
        "\"last_display_w\":%u,\"valid_vk_handles\":%s}",
        st->dup_rc,
        st->invalid_null_name_rc,
        st->invalid_null_eval_rc,
        st->unsupported_probes.load(std::memory_order_relaxed),
        st->supported_probes.load(std::memory_order_relaxed),
        st->init_count.load(std::memory_order_relaxed),
        st->eval_count.load(std::memory_order_relaxed),
        st->shutdown_count.load(std::memory_order_relaxed),
        st->last_render_w.load(std::memory_order_relaxed),
        st->last_display_w.load(std::memory_order_relaxed),
        st->valid_vk_handles.load(std::memory_order_relaxed) ? "true" : "false");
    write_cstr(mctx->out_json, mctx->out_json_cap, buf);
    if (mctx->out_json_len) {
        *mctx->out_json_len = std::strlen(mctx->out_json);
    }
    return STRATUM_PLUGIN_OK;
}

int32_t plugin_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || !ctx || !host->register_upscaler_provider) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }

    auto* st = new (std::nothrow) UpscalerPluginState();
    if (!st) return STRATUM_PLUGIN_ERR_INTERNAL;
    st->host = host;
    st->ctx = ctx;
    st->scratch_buf = host->alloc(ctx, 128u, 16u);
    g_state = st;

    // 1. Register lower-priority active provider first (priority = 100)
    StratumPluginUpscalerProviderDesc active_desc{};
    active_desc.name = "TestUpscalerActive";
    active_desc.priority = 100;
    active_desc.is_supported = &active_is_supported;
    active_desc.init = &active_init;
    active_desc.evaluate = &active_eval;
    active_desc.shutdown = &active_shutdown;
    active_desc.user_data = st;
    if (const int32_t rc = host->register_upscaler_provider(ctx, &active_desc); rc != STRATUM_PLUGIN_OK) {
        return rc;
    }

    // 2. Register higher-priority unsupported provider second (priority = 200) to test descending priority sort
    StratumPluginUpscalerProviderDesc unsup_desc{};
    unsup_desc.name = "TestUpscalerUnsupported";
    unsup_desc.priority = 200;
    unsup_desc.is_supported = &unsupported_is_supported;
    unsup_desc.init = &unsupported_init;
    unsup_desc.evaluate = &unsupported_eval;
    unsup_desc.shutdown = &unsupported_shutdown;
    unsup_desc.user_data = st;
    if (const int32_t rc = host->register_upscaler_provider(ctx, &unsup_desc); rc != STRATUM_PLUGIN_OK) {
        return rc;
    }

    // 3. Exercise duplicate & invalid-arg validation
    st->dup_rc = host->register_upscaler_provider(ctx, &active_desc);

    StratumPluginUpscalerProviderDesc bad_name = active_desc;
    bad_name.name = nullptr;
    st->invalid_null_name_rc = host->register_upscaler_provider(ctx, &bad_name);

    StratumPluginUpscalerProviderDesc bad_eval = active_desc;
    bad_eval.name = "TestUpscalerMissingEval";
    bad_eval.evaluate = nullptr;
    st->invalid_null_eval_rc = host->register_upscaler_provider(ctx, &bad_eval);

    // 4. Expose stats via MCP tool for test verification
    if (const int32_t rc = host->register_mcp_tool(
            ctx, "upscaler_test.stats", "Return Rank 30 plugin upscaler test stats",
            "{\"type\":\"object\"}", &mcp_upscaler_stats, st);
        rc != STRATUM_PLUGIN_OK) {
        return rc;
    }
    return STRATUM_PLUGIN_OK;
}

void plugin_on_unload(StratumPluginContext* ctx) {
    if (g_state) {
        if (g_state->host && g_state->scratch_buf) {
            g_state->host->free(ctx, g_state->scratch_buf, 128u);
            g_state->scratch_buf = nullptr;
        }
        delete g_state;
        g_state = nullptr;
    }
}

const StratumPluginDesc kDesc{
    STRATUM_PLUGIN_API_VERSION,
    "UpscalerTestPlugin",
    "1.0.0",
    &plugin_on_load,
    &plugin_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kDesc;
}
