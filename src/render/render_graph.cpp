#include "stratum/render/render_graph.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/profiler.hpp"

#include <algorithm>
#include <cstdio>
#include <queue>
#include <unordered_set>

namespace stratum::render {

namespace {

uint64_t estimate_format_bpp(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM: return 1;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R16_SFLOAT: return 2;
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
        default:
            return 4;
    }
}

struct PlacedBlock {
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint32_t first_pass = 0;
    uint32_t last_pass = 0;
};

struct AliasCandidate {
    uint32_t index = 0;
    VkDeviceSize size = 0;
    VkDeviceSize align = 256;
    uint32_t first_pass = 0;
    uint32_t last_pass = 0;
};

VkDeviceSize pack_aliased_candidates(std::vector<AliasCandidate>& items,
                                     std::vector<VkDeviceSize>& out_offsets,
                                     uint64_t& out_unaliased) {
    out_unaliased = 0;
    if (items.empty()) {
        return 0;
    }

    // Sort by first_pass ascending, then largest size first
    std::sort(items.begin(), items.end(), [](const AliasCandidate& a, const AliasCandidate& b) {
        if (a.first_pass != b.first_pass) return a.first_pass < b.first_pass;
        return a.size > b.size;
    });

    std::vector<PlacedBlock> placed;
    placed.reserve(items.size());
    VkDeviceSize heap_top = 0;

    for (const AliasCandidate& item : items) {
        const VkDeviceSize aligned_sz = stratum::align_up(item.size, item.align);
        out_unaliased += aligned_sz;

        // Collect intervals of already-placed blocks that overlap in pass lifetime
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> busy;
        for (const PlacedBlock& pb : placed) {
            const bool overlaps = !(pb.last_pass < item.first_pass || item.last_pass < pb.first_pass);
            if (overlaps) {
                busy.emplace_back(pb.offset, pb.offset + pb.size);
            }
        }
        std::sort(busy.begin(), busy.end());

        VkDeviceSize candidate_off = 0;
        for (const auto& [b_start, b_end] : busy) {
            const VkDeviceSize aligned_cand = stratum::align_up(candidate_off, item.align);
            if (aligned_cand + item.size <= b_start) {
                candidate_off = aligned_cand;
                break;
            }
            candidate_off = std::max(candidate_off, b_end);
        }
        candidate_off = stratum::align_up(candidate_off, item.align);

        out_offsets[item.index] = candidate_off;
        placed.push_back(PlacedBlock{candidate_off, item.size, item.first_pass, item.last_pass});
        heap_top = std::max(heap_top, candidate_off + item.size);
    }

    return heap_top;
}

} // namespace

// --- RGPassBuilder ---

RGImageHandle RGPassBuilder::read(RGImageHandle img, RGUsage usage) {
    if (img.is_valid() && pass_index_ < graph_.passes_.size()) {
        graph_.passes_[pass_index_].accesses.push_back(
            RenderGraph::ResourceAccess{true, img.index, usage, false});
    }
    return img;
}

RGImageHandle RGPassBuilder::write(RGImageHandle img, RGUsage usage) {
    if (img.is_valid() && pass_index_ < graph_.passes_.size()) {
        graph_.passes_[pass_index_].accesses.push_back(
            RenderGraph::ResourceAccess{true, img.index, usage, true});
    }
    return img;
}

RGBufferHandle RGPassBuilder::read(RGBufferHandle buf, RGUsage usage) {
    if (buf.is_valid() && pass_index_ < graph_.passes_.size()) {
        graph_.passes_[pass_index_].accesses.push_back(
            RenderGraph::ResourceAccess{false, buf.index, usage, false});
    }
    return buf;
}

RGBufferHandle RGPassBuilder::write(RGBufferHandle buf, RGUsage usage) {
    if (buf.is_valid() && pass_index_ < graph_.passes_.size()) {
        graph_.passes_[pass_index_].accesses.push_back(
            RenderGraph::ResourceAccess{false, buf.index, usage, true});
    }
    return buf;
}

void RGPassBuilder::set_side_effect(bool enabled) {
    if (pass_index_ < graph_.passes_.size()) {
        graph_.passes_[pass_index_].side_effect = enabled;
    }
}

// --- RenderGraph ---

RenderGraph::~RenderGraph() {
    reset(bound_ctx_);
}

void RenderGraph::release_transient_vk_resources(rhi::VkContext* ctx) noexcept {
    if (ctx && ctx->is_initialized()) {
        const auto& vk = ctx->vk();
        VkDevice dev = ctx->device();

        for (ImageResource& img : images_) {
            if (img.owns_vk_handles) {
                if (img.vk_view != VK_NULL_HANDLE && vk.destroy_image_view) {
                    vk.destroy_image_view(dev, img.vk_view, nullptr);
                }
                if (img.vk_image != VK_NULL_HANDLE && vk.destroy_image) {
                    vk.destroy_image(dev, img.vk_image, nullptr);
                }
                img.vk_view = VK_NULL_HANDLE;
                img.vk_image = VK_NULL_HANDLE;
                img.owns_vk_handles = false;
            }
        }
        for (BufferResource& buf : buffers_) {
            if (buf.owns_vk_handles) {
                if (buf.vk_buffer != VK_NULL_HANDLE && vk.destroy_buffer) {
                    vk.destroy_buffer(dev, buf.vk_buffer, nullptr);
                }
                buf.vk_buffer = VK_NULL_HANDLE;
                buf.owns_vk_handles = false;
            }
        }

        if (transient_image_heap_.is_valid()) {
            ctx->allocator().free_raw(transient_image_heap_);
            transient_image_heap_ = {};
        }
        if (transient_buffer_heap_.is_valid()) {
            ctx->allocator().free_raw(transient_buffer_heap_);
            transient_buffer_heap_ = {};
        }
    }
}

void RenderGraph::reset(rhi::VkContext* ctx) noexcept {
    release_transient_vk_resources(ctx ? ctx : bound_ctx_);
    images_.clear();
    buffers_.clear();
    passes_.clear();
    compiled_order_.clear();
    compiled_pass_deps_.clear();
    bound_ctx_ = ctx;
    unaliased_bytes_ = 0;
    aliased_bytes_ = 0;
    last_barrier_batches_ = 0;
}

RGImageHandle RenderGraph::create_image(const RGImageDesc& desc) {
    ImageResource res{};
    res.desc = desc;
    res.desc.transient = true;
    res.vk_image = desc.external_image;
    res.vk_view = desc.external_view;
    res.current_layout = desc.initial_layout;
    const uint32_t idx = static_cast<uint32_t>(images_.size());
    images_.push_back(std::move(res));
    return RGImageHandle{idx};
}

RGBufferHandle RenderGraph::create_buffer(const RGBufferDesc& desc) {
    BufferResource res{};
    res.desc = desc;
    res.desc.transient = true;
    res.vk_buffer = desc.external_buffer;
    const uint32_t idx = static_cast<uint32_t>(buffers_.size());
    buffers_.push_back(std::move(res));
    return RGBufferHandle{idx};
}

RGImageHandle RenderGraph::import_image(std::string name,
                                        VkImage image,
                                        VkImageView view,
                                        uint32_t width,
                                        uint32_t height,
                                        VkFormat format,
                                        VkImageAspectFlags aspect,
                                        VkImageLayout initial_layout,
                                        uint32_t mip_levels,
                                        VkImageViewType view_type,
                                        uint32_t depth,
                                        uint32_t array_layers) {
    ImageResource res{};
    res.desc.name = std::move(name);
    res.desc.width = width;
    res.desc.height = height;
    res.desc.depth = std::max(1u, depth);
    res.desc.mip_levels = std::max(1u, mip_levels);
    res.desc.array_layers = std::max(1u, array_layers);
    res.desc.format = format;
    res.desc.view_type = view_type;
    res.desc.aspect = aspect;
    res.desc.transient = false;
    res.desc.external_image = image;
    res.desc.external_view = view;
    res.desc.initial_layout = initial_layout;
    res.vk_image = image;
    res.vk_view = view;
    res.current_layout = initial_layout;
    const uint32_t idx = static_cast<uint32_t>(images_.size());
    images_.push_back(std::move(res));
    return RGImageHandle{idx};
}

RGBufferHandle RenderGraph::import_buffer(std::string name,
                                          VkBuffer buffer,
                                          VkDeviceSize size) {
    BufferResource res{};
    res.desc.name = std::move(name);
    res.desc.size = size;
    res.desc.transient = false;
    res.desc.external_buffer = buffer;
    res.vk_buffer = buffer;
    const uint32_t idx = static_cast<uint32_t>(buffers_.size());
    buffers_.push_back(std::move(res));
    return RGBufferHandle{idx};
}

void RenderGraph::mark_output(RGImageHandle img) {
    if (img.index < images_.size()) {
        images_[img.index].is_output = true;
    }
}

void RenderGraph::mark_output(RGBufferHandle buf) {
    if (buf.index < buffers_.size()) {
        buffers_[buf.index].is_output = true;
    }
}

uint32_t RenderGraph::add_pass_internal(std::string name, RGPassType type, SetupFn setup, ExecFn exec) {
    const uint32_t idx = static_cast<uint32_t>(passes_.size());
    PassNode node{};
    node.name = std::move(name);
    node.type = type;
    node.exec = std::move(exec);
    passes_.push_back(std::move(node));

    if (setup) {
        RGPassBuilder builder(*this, idx);
        setup(builder);
    }
    return idx;
}

uint32_t RenderGraph::add_compute_pass(std::string name, SetupFn setup, ExecFn exec) {
    return add_pass_internal(std::move(name), RGPassType::Compute, std::move(setup), std::move(exec));
}

uint32_t RenderGraph::add_graphics_pass(std::string name, SetupFn setup, ExecFn exec) {
    return add_pass_internal(std::move(name), RGPassType::Graphics, std::move(setup), std::move(exec));
}

uint32_t RenderGraph::add_transfer_pass(std::string name, SetupFn setup, ExecFn exec) {
    return add_pass_internal(std::move(name), RGPassType::Transfer, std::move(setup), std::move(exec));
}

uint32_t RenderGraph::add_ray_tracing_pass(std::string name, SetupFn setup, ExecFn exec) {
    return add_pass_internal(std::move(name), RGPassType::RayTracing, std::move(setup), std::move(exec));
}

Status RenderGraph::compile(rhi::VkContext* ctx) {
    release_transient_vk_resources(ctx ? ctx : bound_ctx_);
    bound_ctx_ = ctx;
    compiled_order_.clear();
    compiled_pass_deps_.clear();
    unaliased_bytes_ = 0;
    aliased_bytes_ = 0;

    const uint32_t n_passes = static_cast<uint32_t>(passes_.size());
    if (n_passes == 0) {
        return {};
    }

    for (PassNode& p : passes_) {
        p.culled = false;
    }
    for (ImageResource& img : images_) {
        img.lifetime = RGLifetime{};
        img.current_layout = img.desc.initial_layout;
        img.last_stage = VK_PIPELINE_STAGE_2_NONE;
        img.last_access = VK_ACCESS_2_NONE;
    }
    for (BufferResource& buf : buffers_) {
        buf.lifetime = RGLifetime{};
        buf.last_stage = VK_PIPELINE_STAGE_2_NONE;
        buf.last_access = VK_ACCESS_2_NONE;
    }

    // Build DAG edges (RAW, WAW, WAR) and reverse edges for dead-pass culling
    std::vector<std::vector<uint32_t>> adj(n_passes);
    std::vector<std::vector<uint32_t>> rev_adj(n_passes);
    std::vector<uint32_t> last_img_writer(images_.size(), UINT32_MAX);
    std::vector<uint32_t> last_buf_writer(buffers_.size(), UINT32_MAX);
    std::vector<std::vector<uint32_t>> last_img_readers(images_.size());
    std::vector<std::vector<uint32_t>> last_buf_readers(buffers_.size());

    auto add_edge = [&](uint32_t u, uint32_t v) {
        if (u == UINT32_MAX || u == v) return;
        adj[u].push_back(v);
        rev_adj[v].push_back(u);
    };

    for (uint32_t p = 0; p < n_passes; ++p) {
        // Phase 1: Reads depend on previous writer (RAW) and register p as a reader
        for (const ResourceAccess& acc : passes_[p].accesses) {
            if (acc.is_write) continue;
            if (acc.is_image) {
                add_edge(last_img_writer[acc.resource_index], p);
                last_img_readers[acc.resource_index].push_back(p);
            } else {
                add_edge(last_buf_writer[acc.resource_index], p);
                last_buf_readers[acc.resource_index].push_back(p);
            }
        }
        // Phase 2: Writes depend on previous writer (WAW) and all prior readers (WAR)
        for (const ResourceAccess& acc : passes_[p].accesses) {
            if (!acc.is_write) continue;
            if (acc.is_image) {
                add_edge(last_img_writer[acc.resource_index], p);
                for (uint32_t r : last_img_readers[acc.resource_index]) {
                    add_edge(r, p);
                }
                last_img_readers[acc.resource_index].clear();
                last_img_writer[acc.resource_index] = p;
            } else {
                add_edge(last_buf_writer[acc.resource_index], p);
                for (uint32_t r : last_buf_readers[acc.resource_index]) {
                    add_edge(r, p);
                }
                last_buf_readers[acc.resource_index].clear();
                last_buf_writer[acc.resource_index] = p;
            }
        }
    }

    // Dead-pass culling: mark passes reachable backward from side-effect passes or marked outputs
    std::vector<bool> live(n_passes, false);
    std::queue<uint32_t> q;

    for (uint32_t p = 0; p < n_passes; ++p) {
        if (passes_[p].side_effect) {
            live[p] = true;
            q.push(p);
        }
    }
    for (size_t i = 0; i < images_.size(); ++i) {
        if (images_[i].is_output && last_img_writer[i] != UINT32_MAX && !live[last_img_writer[i]]) {
            live[last_img_writer[i]] = true;
            q.push(last_img_writer[i]);
        }
    }
    for (size_t i = 0; i < buffers_.size(); ++i) {
        if (buffers_[i].is_output && last_buf_writer[i] != UINT32_MAX && !live[last_buf_writer[i]]) {
            live[last_buf_writer[i]] = true;
            q.push(last_buf_writer[i]);
        }
    }

    while (!q.empty()) {
        const uint32_t cur = q.front();
        q.pop();
        for (uint32_t prev : rev_adj[cur]) {
            if (!live[prev]) {
                live[prev] = true;
                q.push(prev);
            }
        }
    }

    for (uint32_t p = 0; p < n_passes; ++p) {
        passes_[p].culled = !live[p];
    }

    // Kahn's topological sort over live passes (min-heap preserves declaration order)
    std::vector<uint32_t> indegree(n_passes, 0);
    for (uint32_t u = 0; u < n_passes; ++u) {
        if (!live[u]) continue;
        // Deduplicate outgoing edges
        std::sort(adj[u].begin(), adj[u].end());
        adj[u].erase(std::unique(adj[u].begin(), adj[u].end()), adj[u].end());
        for (uint32_t v : adj[u]) {
            if (live[v]) {
                ++indegree[v];
            }
        }
    }

    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t p = 0; p < n_passes; ++p) {
        if (live[p] && indegree[p] == 0) {
            ready.push(p);
        }
    }

    while (!ready.empty()) {
        const uint32_t u = ready.top();
        ready.pop();
        compiled_order_.push_back(u);
        for (uint32_t v : adj[u]) {
            if (live[v] && --indegree[v] == 0) {
                ready.push(v);
            }
        }
    }

    uint32_t live_count = 0;
    for (bool b : live) {
        if (b) ++live_count;
    }
    if (compiled_order_.size() != live_count) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Cycle detected in RenderGraph pass DAG"));
    }

    // Record compiled execution-index dependency edges for O(1) frame debugger inspection
    std::vector<uint32_t> decl_to_exec(n_passes, UINT32_MAX);
    for (uint32_t exec_idx = 0u; exec_idx < compiled_order_.size(); ++exec_idx) {
        decl_to_exec[compiled_order_[exec_idx]] = exec_idx;
    }
    compiled_pass_deps_.assign(compiled_order_.size(), {});
    for (uint32_t exec_idx = 0u; exec_idx < compiled_order_.size(); ++exec_idx) {
        const uint32_t decl_idx = compiled_order_[exec_idx];
        auto& deps = compiled_pass_deps_[exec_idx];
        for (uint32_t prev_decl : rev_adj[decl_idx]) {
            if (prev_decl < n_passes && decl_to_exec[prev_decl] != UINT32_MAX) {
                deps.push_back(decl_to_exec[prev_decl]);
            }
        }
        std::sort(deps.begin(), deps.end());
        deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
    }

    // Compute exact resource lifetimes [first_pass, last_pass] in compiled execution order
    for (uint32_t exec_idx = 0; exec_idx < compiled_order_.size(); ++exec_idx) {
        const PassNode& node = passes_[compiled_order_[exec_idx]];
        for (const ResourceAccess& acc : node.accesses) {
            if (acc.is_image) {
                RGLifetime& lt = images_[acc.resource_index].lifetime;
                if (!lt.alive) {
                    lt.alive = true;
                    lt.first_pass = exec_idx;
                    lt.last_pass = exec_idx;
                } else {
                    lt.first_pass = std::min(lt.first_pass, exec_idx);
                    lt.last_pass = std::max(lt.last_pass, exec_idx);
                }
            } else {
                RGLifetime& lt = buffers_[acc.resource_index].lifetime;
                if (!lt.alive) {
                    lt.alive = true;
                    lt.first_pass = exec_idx;
                    lt.last_pass = exec_idx;
                } else {
                    lt.first_pass = std::min(lt.first_pass, exec_idx);
                    lt.last_pass = std::max(lt.last_pass, exec_idx);
                }
            }
        }
    }

    // Prepare transient resource memory requirements (live GPU handles if ctx != nullptr, else virtual sizes)
    std::vector<AliasCandidate> img_candidates;
    std::vector<AliasCandidate> buf_candidates;

    if (ctx && ctx->is_initialized()) {
        const auto& vk = ctx->vk();
        VkDevice dev = ctx->device();

        for (uint32_t i = 0; i < images_.size(); ++i) {
            ImageResource& img = images_[i];
            if (!img.desc.transient || !img.lifetime.alive || img.desc.external_image != VK_NULL_HANDLE) {
                continue;
            }
            const uint32_t mips = std::max(1u, img.desc.mip_levels);
            const uint32_t depth = std::max(1u, img.desc.depth);
            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType = (img.desc.view_type == VK_IMAGE_VIEW_TYPE_3D || depth > 1)
                ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
            ici.format = img.desc.format;
            ici.extent = VkExtent3D{img.desc.width, img.desc.height, depth};
            ici.mipLevels = mips;
            ici.arrayLayers = std::max(1u, img.desc.array_layers);
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = img.desc.usage;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            if (const VkResult r = vk.create_image(dev, &ici, nullptr, &img.vk_image); r != VK_SUCCESS) {
                release_transient_vk_resources(ctx);
                return std::unexpected(make_error(ErrorCode::VulkanError,
                                                  "RenderGraph vkCreateImage failed"));
            }
            img.owns_vk_handles = true;

            VkMemoryRequirements reqs{};
            vk.get_image_memory_requirements(dev, img.vk_image, &reqs);
            img.mem_size = reqs.size;
            img.mem_align = std::max<VkDeviceSize>(reqs.alignment, 4096ULL);
            img.mem_type_bits = reqs.memoryTypeBits;

            img_candidates.push_back(AliasCandidate{
                i, img.mem_size, img.mem_align, img.lifetime.first_pass, img.lifetime.last_pass
            });
        }

        for (uint32_t i = 0; i < buffers_.size(); ++i) {
            BufferResource& buf = buffers_[i];
            if (!buf.desc.transient || !buf.lifetime.alive || buf.desc.external_buffer != VK_NULL_HANDLE) {
                continue;
            }
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = std::max<VkDeviceSize>(buf.desc.size, 16ULL);
            bci.usage = buf.desc.usage;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            if (const VkResult r = vk.create_buffer(dev, &bci, nullptr, &buf.vk_buffer); r != VK_SUCCESS) {
                release_transient_vk_resources(ctx);
                return std::unexpected(make_error(ErrorCode::VulkanError,
                                                  "RenderGraph vkCreateBuffer failed"));
            }
            buf.owns_vk_handles = true;

            VkMemoryRequirements reqs{};
            vk.get_buffer_memory_requirements(dev, buf.vk_buffer, &reqs);
            buf.mem_size = reqs.size;
            buf.mem_align = std::max<VkDeviceSize>(reqs.alignment, 256ULL);
            buf.mem_type_bits = reqs.memoryTypeBits;

            buf_candidates.push_back(AliasCandidate{
                i, buf.mem_size, buf.mem_align, buf.lifetime.first_pass, buf.lifetime.last_pass
            });
        }
    } else {
        // Virtual-only estimation mode (no GPU required)
        for (uint32_t i = 0; i < images_.size(); ++i) {
            ImageResource& img = images_[i];
            if (!img.desc.transient || !img.lifetime.alive) {
                continue;
            }
            img.mem_align = 65536ULL;
            const VkDeviceSize base_bytes = static_cast<VkDeviceSize>(img.desc.width) *
                                            img.desc.height *
                                            std::max<uint32_t>(1u, img.desc.depth) *
                                            estimate_format_bpp(img.desc.format);
            const VkDeviceSize mip_bytes = (img.desc.mip_levels > 1) ? ((base_bytes * 4ULL) / 3ULL) : base_bytes;
            img.mem_size = stratum::align_up(mip_bytes, img.mem_align);
            img_candidates.push_back(AliasCandidate{
                i, img.mem_size, img.mem_align, img.lifetime.first_pass, img.lifetime.last_pass
            });
        }
        for (uint32_t i = 0; i < buffers_.size(); ++i) {
            BufferResource& buf = buffers_[i];
            if (!buf.desc.transient || !buf.lifetime.alive) {
                continue;
            }
            buf.mem_align = 256ULL;
            buf.mem_size = stratum::align_up(std::max<VkDeviceSize>(buf.desc.size, 256ULL), buf.mem_align);
            buf_candidates.push_back(AliasCandidate{
                i, buf.mem_size, buf.mem_align, buf.lifetime.first_pass, buf.lifetime.last_pass
            });
        }
    }

    // Perform transient memory aliasing on images and buffers separately
    std::vector<VkDeviceSize> img_offsets(images_.size(), 0);
    std::vector<VkDeviceSize> buf_offsets(buffers_.size(), 0);
    uint64_t img_unaliased = 0;
    uint64_t buf_unaliased = 0;
    const VkDeviceSize img_heap_size = pack_aliased_candidates(img_candidates, img_offsets, img_unaliased);
    const VkDeviceSize buf_heap_size = pack_aliased_candidates(buf_candidates, buf_offsets, buf_unaliased);

    for (const AliasCandidate& c : img_candidates) {
        images_[c.index].aliased_offset = img_offsets[c.index];
    }
    for (const AliasCandidate& c : buf_candidates) {
        buffers_[c.index].aliased_offset = buf_offsets[c.index];
    }

    unaliased_bytes_ = img_unaliased + buf_unaliased;
    aliased_bytes_ = img_heap_size + buf_heap_size;

    // Bind live Vulkan transient resources into their aliased heaps
    if (ctx && ctx->is_initialized()) {
        const auto& vk = ctx->vk();
        VkDevice dev = ctx->device();

        if (img_heap_size > 0 && !img_candidates.empty()) {
            uint32_t common_bits = 0xFFFFFFFFu;
            for (const AliasCandidate& c : img_candidates) {
                common_bits &= images_[c.index].mem_type_bits;
            }
            auto mem_type = ctx->allocator().find_memory_type(common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!mem_type) {
                release_transient_vk_resources(ctx);
                return std::unexpected(mem_type.error());
            }
            auto heap_res = ctx->allocator().alloc_raw(img_heap_size, *mem_type, false,
                                                       core::GpuMemoryCategory::RenderGraph);
            if (!heap_res) {
                release_transient_vk_resources(ctx);
                return std::unexpected(heap_res.error());
            }
            transient_image_heap_ = *heap_res;

            for (const AliasCandidate& c : img_candidates) {
                ImageResource& img = images_[c.index];
                if (vk.bind_image_memory(dev, img.vk_image, transient_image_heap_.memory, img.aliased_offset) != VK_SUCCESS) {
                    release_transient_vk_resources(ctx);
                    return std::unexpected(make_error(ErrorCode::VulkanError, "vkBindImageMemory(RG) failed"));
                }
                VkImageViewCreateInfo ivci{};
                ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                ivci.image = img.vk_image;
                ivci.viewType = img.desc.view_type;
                ivci.format = img.desc.format;
                ivci.components = VkComponentMapping{
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY,
                    VK_COMPONENT_SWIZZLE_IDENTITY
                };
                ivci.subresourceRange = VkImageSubresourceRange{img.desc.aspect, 0, std::max(1u, img.desc.mip_levels), 0, std::max(1u, img.desc.array_layers)};
                if (vk.create_image_view(dev, &ivci, nullptr, &img.vk_view) != VK_SUCCESS) {
                    release_transient_vk_resources(ctx);
                    return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateImageView(RG) failed"));
                }
            }
        }

        if (buf_heap_size > 0 && !buf_candidates.empty()) {
            uint32_t common_bits = 0xFFFFFFFFu;
            for (const AliasCandidate& c : buf_candidates) {
                common_bits &= buffers_[c.index].mem_type_bits;
            }
            auto mem_type = ctx->allocator().find_memory_type(common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (!mem_type) {
                release_transient_vk_resources(ctx);
                return std::unexpected(mem_type.error());
            }
            auto heap_res = ctx->allocator().alloc_raw(buf_heap_size, *mem_type, false,
                                                       core::GpuMemoryCategory::RenderGraph);
            if (!heap_res) {
                release_transient_vk_resources(ctx);
                return std::unexpected(heap_res.error());
            }
            transient_buffer_heap_ = *heap_res;

            for (const AliasCandidate& c : buf_candidates) {
                BufferResource& buf = buffers_[c.index];
                if (vk.bind_buffer_memory(dev, buf.vk_buffer, transient_buffer_heap_.memory, buf.aliased_offset) != VK_SUCCESS) {
                    release_transient_vk_resources(ctx);
                    return std::unexpected(make_error(ErrorCode::VulkanError, "vkBindBufferMemory(RG) failed"));
                }
            }
        }
    }

    return {};
}

void RenderGraph::usage_to_sync2(RGPassType pass_type,
                                 RGUsage usage,
                                 VkPipelineStageFlags2& out_stage,
                                 VkAccessFlags2& out_access,
                                 VkImageLayout& out_layout) {
    switch (usage) {
        case RGUsage::ShaderRead:
            out_stage = (pass_type == RGPassType::RayTracing)
                ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                : ((pass_type == RGPassType::Compute)
                    ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            out_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            break;
        case RGUsage::ColorAttachment:
            out_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            out_access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            break;
        case RGUsage::DepthAttachment:
            out_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            out_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            break;
        case RGUsage::StorageWrite:
            out_stage = (pass_type == RGPassType::RayTracing)
                ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                : ((pass_type == RGPassType::Compute)
                    ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    : VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
            out_access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            out_layout = VK_IMAGE_LAYOUT_GENERAL;
            break;
        case RGUsage::StorageRead:
            out_stage = (pass_type == RGPassType::RayTracing)
                ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
                : ((pass_type == RGPassType::Compute)
                    ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    : (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT));
            out_access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_GENERAL;
            break;
        case RGUsage::IndirectRead:
            out_stage = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            out_access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            break;
        case RGUsage::TransferSrc:
            out_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            out_access = VK_ACCESS_2_TRANSFER_READ_BIT;
            out_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            break;
        case RGUsage::TransferDst:
            out_stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            out_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            out_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            break;
    }
}

const char* RenderGraph::pass_type_name(RGPassType type) noexcept {
    switch (type) {
        case RGPassType::Compute:    return "Compute";
        case RGPassType::Graphics:   return "Graphics";
        case RGPassType::Transfer:   return "Transfer";
        case RGPassType::RayTracing: return "RayTracing";
    }
    return "Compute";
}

std::string RenderGraph::vk_format_name(VkFormat format) {
    switch (format) {
        case VK_FORMAT_R8_UNORM:               return "R8_UNORM";
        case VK_FORMAT_R8G8_UNORM:             return "R8G8_UNORM";
        case VK_FORMAT_R8G8B8A8_UNORM:         return "R8G8B8A8_UNORM";
        case VK_FORMAT_R8G8B8A8_SRGB:          return "R8G8B8A8_SRGB";
        case VK_FORMAT_B8G8R8A8_UNORM:         return "B8G8R8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_SRGB:          return "B8G8R8A8_SRGB";
        case VK_FORMAT_R16_SFLOAT:             return "R16_SFLOAT";
        case VK_FORMAT_R16G16_SFLOAT:          return "R16G16_SFLOAT";
        case VK_FORMAT_R16G16B16A16_SFLOAT:    return "R16G16B16A16_SFLOAT";
        case VK_FORMAT_R32_UINT:               return "R32_UINT";
        case VK_FORMAT_R32_SFLOAT:             return "R32_SFLOAT";
        case VK_FORMAT_R32G32B32A32_SFLOAT:    return "R32G32B32A32_SFLOAT";
        case VK_FORMAT_D32_SFLOAT:             return "D32_SFLOAT";
        case VK_FORMAT_D24_UNORM_S8_UINT:      return "D24_UNORM_S8_UINT";
        default: {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "VK_FORMAT_%d", static_cast<int>(format));
            return std::string(buf);
        }
    }
}

std::string RenderGraph::vk_layout_name(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:                  return "UNDEFINED";
        case VK_IMAGE_LAYOUT_GENERAL:                    return "GENERAL";
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:   return "COLOR_ATTACHMENT";
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:   return "DEPTH_ATTACHMENT";
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:   return "SHADER_READ_ONLY";
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:       return "TRANSFER_SRC";
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:       return "TRANSFER_DST";
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:            return "PRESENT_SRC";
        default: {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "LAYOUT_%d", static_cast<int>(layout));
            return std::string(buf);
        }
    }
}

std::string RenderGraph::vk_stage2_name(VkPipelineStageFlags2 stage) {
    if (stage == 0ULL) return "NONE";
    std::string out;
    auto add = [&](VkPipelineStageFlags2 bit, const char* lbl) {
        if ((stage & bit) != 0ULL) {
            if (!out.empty()) out += "|";
            out += lbl;
        }
    };
    add(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, "TOP_OF_PIPE");
    add(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, "DRAW_INDIRECT");
    add(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, "VERTEX_SHADER");
    add(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, "FRAGMENT_SHADER");
    add(VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT, "EARLY_FRAG_TESTS");
    add(VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, "LATE_FRAG_TESTS");
    add(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, "COLOR_ATTACHMENT_OUT");
    add(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, "COMPUTE_SHADER");
    add(VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, "ALL_TRANSFER");
    add(VK_PIPELINE_STAGE_2_COPY_BIT, "COPY");
    add(VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, "ALL_GRAPHICS");
    add(VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, "RAY_TRACING_SHADER");
    add(VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, "BOTTOM_OF_PIPE");
    if (out.empty()) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "STAGE_0x%llx", static_cast<unsigned long long>(stage));
        out = buf;
    }
    return out;
}

std::string RenderGraph::vk_access2_name(VkAccessFlags2 access) {
    if (access == 0ULL) return "NONE";
    std::string out;
    auto add = [&](VkAccessFlags2 bit, const char* lbl) {
        if ((access & bit) != 0ULL) {
            if (!out.empty()) out += "|";
            out += lbl;
        }
    };
    add(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, "INDIRECT_READ");
    add(VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, "SAMPLED_READ");
    add(VK_ACCESS_2_SHADER_STORAGE_READ_BIT, "STORAGE_READ");
    add(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, "STORAGE_WRITE");
    add(VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT, "COLOR_READ");
    add(VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, "COLOR_WRITE");
    add(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT, "DEPTH_READ");
    add(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, "DEPTH_WRITE");
    add(VK_ACCESS_2_TRANSFER_READ_BIT, "TRANSFER_READ");
    add(VK_ACCESS_2_TRANSFER_WRITE_BIT, "TRANSFER_WRITE");
    add(VK_ACCESS_2_HOST_WRITE_BIT, "HOST_WRITE");
    if (out.empty()) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "ACCESS_0x%llx", static_cast<unsigned long long>(access));
        out = buf;
    }
    return out;
}

void RenderGraph::inspect_capture(core::FrameDebugCapture& out,
                                  bool include_culled,
                                  bool simulate_barriers) const {
    out.passes.clear();
    out.resources.clear();
    out.total_unaliased_bytes = unaliased_bytes_;
    out.total_aliased_bytes = aliased_bytes_;
    out.alias_savings_bytes = alias_savings_bytes();
    out.total_barrier_batches = last_barrier_batches_;

    // Optional simulated layout/stage tracking for virtual CPU-only graphs
    struct SimImg {
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;
    };
    struct SimBuf {
        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 access = VK_ACCESS_2_NONE;
    };
    std::vector<SimImg> sim_imgs;
    std::vector<SimBuf> sim_bufs;
    uint32_t sim_batches = 0u;
    if (simulate_barriers) {
        sim_imgs.resize(images_.size());
        for (size_t i = 0u; i < images_.size(); ++i) {
            sim_imgs[i].layout = images_[i].desc.initial_layout;
        }
        sim_bufs.resize(buffers_.size());
    }

    auto fill_pass_io = [&](const PassNode& node, core::FrameDebugPass& dst) {
        std::unordered_set<std::string> seen_reads;
        std::unordered_set<std::string> seen_writes;
        for (const ResourceAccess& acc : node.accesses) {
            const std::string& rname = acc.is_image
                ? images_[acc.resource_index].desc.name
                : buffers_[acc.resource_index].desc.name;
            if (acc.is_write) {
                if (seen_writes.insert(rname).second) dst.writes.push_back(rname);
            } else {
                if (seen_reads.insert(rname).second) dst.reads.push_back(rname);
            }
        }
    };

    out.passes.reserve(include_culled ? passes_.size() : compiled_order_.size());
    for (uint32_t exec_idx = 0u; exec_idx < static_cast<uint32_t>(compiled_order_.size()); ++exec_idx) {
        const uint32_t decl_idx = compiled_order_[exec_idx];
        const PassNode& node = passes_[decl_idx];

        core::FrameDebugPass p{};
        p.pass_index = exec_idx;
        p.declaration_index = decl_idx;
        p.name = node.name;
        p.stage = pass_type_name(node.type);
        p.culled = false;
        if (exec_idx < compiled_pass_deps_.size()) {
            p.depends_on = compiled_pass_deps_[exec_idx];
        }
        fill_pass_io(node, p);

        if (simulate_barriers) {
            for (const ResourceAccess& acc : node.accesses) {
                VkPipelineStageFlags2 dst_stage = 0;
                VkAccessFlags2 dst_access = 0;
                VkImageLayout dst_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                usage_to_sync2(node.type, acc.usage, dst_stage, dst_access, dst_layout);
                if (acc.is_image) {
                    SimImg& si = sim_imgs[acc.resource_index];
                    const bool needs_barrier =
                        (si.layout != dst_layout) ||
                        ((si.access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT)) != 0) ||
                        acc.is_write;
                    if (needs_barrier) {
                        const VkPipelineStageFlags2 src_st = (si.stage == 0ULL)
                            ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : si.stage;
                        p.barriers.push_back(core::FrameDebugBarrier{
                            images_[acc.resource_index].desc.name,
                            true,
                            vk_layout_name(si.layout),
                            vk_layout_name(dst_layout),
                            vk_stage2_name(src_st),
                            vk_stage2_name(dst_stage),
                            vk_access2_name(si.access),
                            vk_access2_name(dst_access)
                        });
                    }
                    si.layout = dst_layout;
                    si.stage = dst_stage;
                    si.access = dst_access;
                } else {
                    SimBuf& sb = sim_bufs[acc.resource_index];
                    const bool prev_write = (sb.access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                                          VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                                          VK_ACCESS_2_HOST_WRITE_BIT)) != 0;
                    if (prev_write || (acc.is_write && sb.stage != VK_PIPELINE_STAGE_2_NONE)) {
                        const VkPipelineStageFlags2 src_st = (sb.stage == 0ULL)
                            ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : sb.stage;
                        p.barriers.push_back(core::FrameDebugBarrier{
                            buffers_[acc.resource_index].desc.name,
                            false,
                            "BUFFER",
                            "BUFFER",
                            vk_stage2_name(src_st),
                            vk_stage2_name(dst_stage),
                            vk_access2_name(sb.access),
                            vk_access2_name(dst_access)
                        });
                    }
                    sb.stage = dst_stage;
                    sb.access = dst_access;
                }
            }
            if (!p.barriers.empty()) {
                ++sim_batches;
            }
        }

        out.passes.push_back(std::move(p));
    }

    if (simulate_barriers) {
        out.total_barrier_batches = sim_batches;
    }

    if (include_culled) {
        uint32_t next_idx = static_cast<uint32_t>(compiled_order_.size());
        for (uint32_t decl_idx = 0u; decl_idx < static_cast<uint32_t>(passes_.size()); ++decl_idx) {
            const PassNode& node = passes_[decl_idx];
            if (!node.culled) continue;
            core::FrameDebugPass p{};
            p.pass_index = next_idx++;
            p.declaration_index = decl_idx;
            p.name = node.name;
            p.stage = pass_type_name(node.type);
            p.culled = true;
            fill_pass_io(node, p);
            out.passes.push_back(std::move(p));
        }
    }

    out.resources.reserve(images_.size() + buffers_.size());
    for (const ImageResource& img : images_) {
        uint64_t sz = img.mem_size;
        if (sz == 0ULL) {
            const uint64_t base_bytes = static_cast<uint64_t>(img.desc.width) *
                                        img.desc.height *
                                        std::max<uint32_t>(1u, img.desc.depth) *
                                        std::max<uint32_t>(1u, img.desc.array_layers) *
                                        estimate_format_bpp(img.desc.format);
            sz = (img.desc.mip_levels > 1u) ? ((base_bytes * 4ULL) / 3ULL) : base_bytes;
        }
        out.resources.push_back(core::FrameDebugResource{
            img.desc.name,
            true,
            vk_format_name(img.desc.format),
            img.desc.width,
            img.desc.height,
            img.desc.depth,
            img.desc.mip_levels,
            img.desc.array_layers,
            img.desc.transient,
            img.lifetime.alive,
            img.is_output,
            img.lifetime.alive ? img.lifetime.first_pass : 0u,
            img.lifetime.alive ? img.lifetime.last_pass : 0u,
            sz,
            img.aliased_offset
        });
    }
    for (const BufferResource& buf : buffers_) {
        const uint64_t sz = (buf.mem_size > 0ULL) ? buf.mem_size : static_cast<uint64_t>(buf.desc.size);
        out.resources.push_back(core::FrameDebugResource{
            buf.desc.name,
            false,
            "BUFFER",
            static_cast<uint32_t>(std::min<uint64_t>(sz, UINT32_MAX)),
            1u,
            1u,
            1u,
            1u,
            buf.desc.transient,
            buf.lifetime.alive,
            buf.is_output,
            buf.lifetime.alive ? buf.lifetime.first_pass : 0u,
            buf.lifetime.alive ? buf.lifetime.last_pass : 0u,
            sz,
            buf.aliased_offset
        });
    }
}

void RenderGraph::execute(VkCommandBuffer cmd,
                          const rhi::VkDispatchTable& vk,
                          IRenderGraphObserver* observer) {
    last_barrier_batches_ = 0;
    std::vector<VkImageMemoryBarrier2> img_barriers;
    std::vector<VkBufferMemoryBarrier2> buf_barriers;
    std::vector<core::FrameDebugBarrier> observed_barriers;

    for (uint32_t exec_idx = 0u; exec_idx < static_cast<uint32_t>(compiled_order_.size()); ++exec_idx) {
        const uint32_t pass_idx = compiled_order_[exec_idx];
        const PassNode& node = passes_[pass_idx];
        img_barriers.clear();
        buf_barriers.clear();
        if (observer) [[unlikely]] {
            observed_barriers.clear();
        }

        for (const ResourceAccess& acc : node.accesses) {
            VkPipelineStageFlags2 dst_stage = 0;
            VkAccessFlags2 dst_access = 0;
            VkImageLayout dst_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            usage_to_sync2(node.type, acc.usage, dst_stage, dst_access, dst_layout);

            if (acc.is_image) {
                ImageResource& img = images_[acc.resource_index];
                const bool needs_barrier =
                    (img.current_layout != dst_layout) ||
                    ((img.last_access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                         VK_ACCESS_2_TRANSFER_WRITE_BIT)) != 0) ||
                    acc.is_write;

                if (needs_barrier && img.vk_image != VK_NULL_HANDLE) {
                    VkImageMemoryBarrier2 b{};
                    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    b.srcStageMask = img.last_stage == 0 ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : img.last_stage;
                    b.srcAccessMask = img.last_access;
                    b.dstStageMask = dst_stage;
                    b.dstAccessMask = dst_access;
                    b.oldLayout = img.current_layout;
                    b.newLayout = dst_layout;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = img.vk_image;
                    b.subresourceRange = VkImageSubresourceRange{img.desc.aspect, 0, std::max(1u, img.desc.mip_levels), 0, std::max(1u, img.desc.array_layers)};
                    img_barriers.push_back(b);
                    if (observer) [[unlikely]] {
                        observed_barriers.push_back(core::FrameDebugBarrier{
                            img.desc.name,
                            true,
                            vk_layout_name(b.oldLayout),
                            vk_layout_name(b.newLayout),
                            vk_stage2_name(b.srcStageMask),
                            vk_stage2_name(b.dstStageMask),
                            vk_access2_name(b.srcAccessMask),
                            vk_access2_name(b.dstAccessMask)
                        });
                    }
                }

                img.current_layout = dst_layout;
                img.last_stage = dst_stage;
                img.last_access = dst_access;
            } else {
                BufferResource& buf = buffers_[acc.resource_index];
                const bool prev_write = (buf.last_access & (VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                                            VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                                            VK_ACCESS_2_HOST_WRITE_BIT)) != 0;
                if ((prev_write || (acc.is_write && buf.last_stage != VK_PIPELINE_STAGE_2_NONE)) &&
                    buf.vk_buffer != VK_NULL_HANDLE) {
                    VkBufferMemoryBarrier2 b{};
                    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                    b.srcStageMask = buf.last_stage == 0 ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : buf.last_stage;
                    b.srcAccessMask = buf.last_access;
                    b.dstStageMask = dst_stage;
                    b.dstAccessMask = dst_access;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.buffer = buf.vk_buffer;
                    b.offset = 0;
                    b.size = VK_WHOLE_SIZE;
                    buf_barriers.push_back(b);
                    if (observer) [[unlikely]] {
                        observed_barriers.push_back(core::FrameDebugBarrier{
                            buf.desc.name,
                            false,
                            "BUFFER",
                            "BUFFER",
                            vk_stage2_name(b.srcStageMask),
                            vk_stage2_name(b.dstStageMask),
                            vk_access2_name(b.srcAccessMask),
                            vk_access2_name(b.dstAccessMask)
                        });
                    }
                }

                buf.last_stage = dst_stage;
                buf.last_access = dst_access;
            }
        }

        if (observer) [[unlikely]] {
            observer->on_pass_barriers(exec_idx, pass_idx, node.name, observed_barriers);
        }

        if ((!img_barriers.empty() || !buf_barriers.empty()) && vk.cmd_pipeline_barrier2) {
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.bufferMemoryBarrierCount = static_cast<uint32_t>(buf_barriers.size());
            dep.pBufferMemoryBarriers = buf_barriers.empty() ? nullptr : buf_barriers.data();
            dep.imageMemoryBarrierCount = static_cast<uint32_t>(img_barriers.size());
            dep.pImageMemoryBarriers = img_barriers.empty() ? nullptr : img_barriers.data();
            vk.cmd_pipeline_barrier2(cmd, &dep);
            ++last_barrier_batches_;
        }

        if (observer) [[unlikely]] {
            const uint64_t t0 = core::Profiler::now_ns();
            if (node.exec) {
                node.exec(cmd, *this);
            }
            const uint64_t t1 = core::Profiler::now_ns();
            const double submit_ms = (t1 >= t0) ? static_cast<double>(t1 - t0) * 1e-6 : 0.0;
            observer->on_pass_executed(exec_idx, pass_idx, node.name, submit_ms);
        } else if (node.exec) {
            node.exec(cmd, *this);
        }
    }
}

VkImage RenderGraph::get_image(RGImageHandle h) const noexcept {
    return h.index < images_.size() ? images_[h.index].vk_image : VK_NULL_HANDLE;
}

VkImageView RenderGraph::get_image_view(RGImageHandle h) const noexcept {
    return h.index < images_.size() ? images_[h.index].vk_view : VK_NULL_HANDLE;
}

VkBuffer RenderGraph::get_buffer(RGBufferHandle h) const noexcept {
    return h.index < buffers_.size() ? buffers_[h.index].vk_buffer : VK_NULL_HANDLE;
}

bool RenderGraph::is_pass_culled(uint32_t pass_index) const noexcept {
    return pass_index < passes_.size() ? passes_[pass_index].culled : true;
}

bool RenderGraph::is_pass_culled(std::string_view name) const noexcept {
    for (const PassNode& p : passes_) {
        if (p.name == name) {
            return p.culled;
        }
    }
    return true;
}

RGLifetime RenderGraph::image_lifetime(RGImageHandle h) const noexcept {
    return h.index < images_.size() ? images_[h.index].lifetime : RGLifetime{};
}

RGLifetime RenderGraph::buffer_lifetime(RGBufferHandle h) const noexcept {
    return h.index < buffers_.size() ? buffers_[h.index].lifetime : RGLifetime{};
}

void RenderGraph::reset_transient_states() noexcept {
    for (ImageResource& img : images_) {
        if (img.desc.transient) {
            img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            img.last_stage = VK_PIPELINE_STAGE_2_NONE;
            img.last_access = VK_ACCESS_2_NONE;
        }
    }
    for (BufferResource& buf : buffers_) {
        if (buf.desc.transient) {
            buf.last_stage = VK_PIPELINE_STAGE_2_NONE;
            buf.last_access = VK_ACCESS_2_NONE;
        }
    }
}

void RenderGraph::set_image_state(RGImageHandle h,
                                  VkImageLayout layout,
                                  VkPipelineStageFlags2 stage,
                                  VkAccessFlags2 access) noexcept {
    if (h.index < images_.size()) {
        images_[h.index].current_layout = layout;
        images_[h.index].last_stage = stage;
        images_[h.index].last_access = access;
    }
}

void RenderGraph::set_image_state(RGImageHandle h, const RGImageState& state) noexcept {
    set_image_state(h, state.layout, state.stage, state.access);
}

void RenderGraph::set_imported_buffer(RGBufferHandle h, VkBuffer buffer, VkDeviceSize size) noexcept {
    if (h.index < buffers_.size()) {
        buffers_[h.index].desc.external_buffer = buffer;
        buffers_[h.index].desc.size = size;
        buffers_[h.index].vk_buffer = buffer;
        buffers_[h.index].last_stage = VK_PIPELINE_STAGE_2_NONE;
        buffers_[h.index].last_access = VK_ACCESS_2_NONE;
    }
}

VkImageLayout RenderGraph::get_image_layout(RGImageHandle h) const noexcept {
    return h.index < images_.size() ? images_[h.index].current_layout : VK_IMAGE_LAYOUT_UNDEFINED;
}

RenderGraph::RGImageState RenderGraph::get_image_state(RGImageHandle h) const noexcept {
    if (h.index < images_.size()) {
        const ImageResource& img = images_[h.index];
        return RGImageState{img.current_layout, img.last_stage, img.last_access};
    }
    return RGImageState{};
}

} // namespace stratum::render
