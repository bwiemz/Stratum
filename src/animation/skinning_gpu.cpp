#include "stratum/animation/skinning_gpu.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/rhi/vk_barriers.hpp"
#include "stratum_animation_shaders.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace stratum::animation {

namespace {

struct SkinPushConstants {
    uint32_t vertex_count = 0;
    uint32_t palette_offset = 0;
    uint32_t dst_vertex_offset = 0;
    uint32_t morph_target_count = 0;
    uint32_t morph_weight_offset = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(SkinPushConstants) == 32);

constexpr uint32_t kSetsPerPool = 256;

} // namespace

size_t GpuSkinningSystem::DescKeyHash::operator()(const DescKey& k) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, k.frame_slot);
    h = hash_combine(h, std::bit_cast<uint64_t>(k.rest_buf));
    h = hash_combine(h, std::bit_cast<uint64_t>(k.palette_buf));
    h = hash_combine(h, std::bit_cast<uint64_t>(k.dst_buf));
    h = hash_combine(h, static_cast<uint64_t>(k.dst_bind_offset));
    h = hash_combine(h, std::bit_cast<uint64_t>(k.morph_buf));
    h = hash_combine(h, std::bit_cast<uint64_t>(k.morph_weight_buf));
    h = hash_combine(h, k.dst_buf_generation);
    return static_cast<size_t>(h);
}

GpuSkinningSystem::~GpuSkinningSystem() {
    shutdown();
}

Status GpuSkinningSystem::init(rhi::VkContext& ctx) {
    shutdown();
    if (!ctx.is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkContext is not initialized"));
    }
    ctx_ = &ctx;

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    const VkDescriptorSetLayoutBinding bindings[5] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 5;
    dslci.pBindings = bindings;
    if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &set_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create skinning descriptor set layout"));
    }

    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SkinPushConstants)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vk.create_pipeline_layout(dev, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create skinning pipeline layout"));
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = shaders::skinning_comp_spv_size;
    smci.pCode = shaders::skinning_comp_spv;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    if (vk.create_shader_module(dev, &smci, nullptr, &shader_mod) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create skinning shader module"));
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader_mod;
    cpci.stage.pName = "main";
    cpci.layout = pipe_layout_;
    const VkResult pr = vk.create_compute_pipelines(dev, ctx_->pipeline_cache(), 1, &cpci, nullptr, &pipeline_);
    vk.destroy_shader_module(dev, shader_mod, nullptr);
    if (pr != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create skinning compute pipeline"));
    }

    // Create 32-byte dummy morph delta buffer so meshes without morph targets bind a valid SSBO
    {
        auto dummy_res = ctx_->create_buffer(
            sizeof(MorphVertexDelta),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!dummy_res) {
            shutdown();
            return std::unexpected(dummy_res.error());
        }
        dummy_morph_buf_ = *dummy_res;
        std::memset(dummy_morph_buf_.alloc.mapped, 0, sizeof(MorphVertexDelta));
    }

    if (auto st = allocate_descriptor_pool(); !st) {
        shutdown();
        return st;
    }

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (auto st = ensure_palette_capacity(i, kDefaultPaletteCapacity); !st) {
            shutdown();
            return st;
        }
        if (auto st = ensure_morph_weight_capacity(i, kDefaultMorphWeightCapacity); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    return {};
}

void GpuSkinningSystem::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }
        for (auto& [id, rm] : rest_meshes_) {
            (void)id;
            ctx_->destroy_buffer(rm.buffer);
            if (rm.morph_buf.is_valid()) {
                ctx_->destroy_buffer(rm.morph_buf);
            }
        }
        if (dummy_morph_buf_.is_valid()) {
            ctx_->destroy_buffer(dummy_morph_buf_);
        }
        for (FramePalette& fp : frames_) {
            ctx_->destroy_buffer(fp.palette_buf);
            ctx_->destroy_buffer(fp.morph_weight_buf);
            fp.capacity = 0;
            fp.cursor = 0;
            fp.morph_capacity = 0;
            fp.morph_cursor = 0;
        }
        for (VkDescriptorPool pool : desc_pools_) {
            if (pool != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
                vk.destroy_descriptor_pool(dev, pool, nullptr);
            }
        }
        if (pipeline_ != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, pipeline_, nullptr);
        }
        if (pipe_layout_ != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, pipe_layout_, nullptr);
        }
        if (set_layout_ != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
            vk.destroy_descriptor_set_layout(dev, set_layout_, nullptr);
        }
    }

    rest_meshes_.clear();
    desc_cache_.clear();
    free_desc_sets_.clear();
    retired_desc_sets_.clear();
    desc_pools_.clear();
    current_pool_remaining_ = 0;
    frame_counter_ = 0ULL;
    dummy_morph_buf_ = {};
    pipeline_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    ctx_ = nullptr;
    initialized_ = false;
}

Status GpuSkinningSystem::allocate_descriptor_pool() {
    const VkDescriptorPoolSize pool_size{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * 5u
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kSetsPerPool;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (ctx_->vk().create_descriptor_pool(ctx_->device(), &dpci, nullptr, &pool) != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create skinning descriptor pool"));
    }
    desc_pools_.push_back(pool);
    current_pool_remaining_ = kSetsPerPool;
    return {};
}

Status GpuSkinningSystem::ensure_palette_capacity(uint32_t frame_slot, uint32_t min_matrices) {
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FramePalette& fp = frames_[slot];
    const uint32_t req = std::max<uint32_t>(min_matrices, kDefaultPaletteCapacity);
    if (req <= fp.capacity && fp.palette_buf.is_valid()) {
        return {};
    }

    const uint32_t new_cap = std::max<uint32_t>(req, fp.capacity * 2u);
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(new_cap) * sizeof(Mat4);

    if (fp.palette_buf.is_valid()) {
        const VkBuffer old_buf = fp.palette_buf.buffer;
        for (auto it = desc_cache_.begin(); it != desc_cache_.end();) {
            if (it->first.palette_buf == old_buf) {
                retired_desc_sets_.push_back(RetiredDescSet{it->second, frame_counter_ + kMaxFramesInFlight});
                it = desc_cache_.erase(it);
            } else {
                ++it;
            }
        }
        ctx_->destroy_buffer(fp.palette_buf);
    }

    auto res = ctx_->create_buffer(
        byte_size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) {
        return std::unexpected(res.error());
    }
    fp.palette_buf = *res;
    fp.capacity = new_cap;
    return {};
}

Status GpuSkinningSystem::ensure_morph_weight_capacity(uint32_t frame_slot, uint32_t min_weights) {
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FramePalette& fp = frames_[slot];
    const uint32_t req = std::max<uint32_t>(min_weights, kDefaultMorphWeightCapacity);
    if (req <= fp.morph_capacity && fp.morph_weight_buf.is_valid()) {
        return {};
    }

    const uint32_t new_cap = std::max<uint32_t>(req, fp.morph_capacity * 2u);
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(new_cap) * sizeof(float);

    if (fp.morph_weight_buf.is_valid()) {
        const VkBuffer old_buf = fp.morph_weight_buf.buffer;
        for (auto it = desc_cache_.begin(); it != desc_cache_.end();) {
            if (it->first.morph_weight_buf == old_buf) {
                retired_desc_sets_.push_back(RetiredDescSet{it->second, frame_counter_ + kMaxFramesInFlight});
                it = desc_cache_.erase(it);
            } else {
                ++it;
            }
        }
        ctx_->destroy_buffer(fp.morph_weight_buf);
    }

    auto res = ctx_->create_buffer(
        byte_size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) {
        return std::unexpected(res.error());
    }
    fp.morph_weight_buf = *res;
    fp.morph_capacity = new_cap;
    return {};
}

Status GpuSkinningSystem::upload_rest_mesh(uint64_t asset_id,
                                           std::span<const SkinnedVertex> vertices,
                                           const MorphTargetData* morph_targets) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GpuSkinningSystem not initialized"));
    }
    if (vertices.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot upload empty skinned vertex list"));
    }

    release_rest_mesh(asset_id);

    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(vertices.size()) * sizeof(SkinnedVertex);
    auto staging_res = ctx_->create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) {
        return std::unexpected(staging_res.error());
    }
    rhi::GpuBuffer staging = *staging_res;
    std::memcpy(staging.alloc.mapped, vertices.data(), byte_size);

    auto dev_res = ctx_->create_buffer(
        byte_size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dev_res) {
        ctx_->destroy_buffer(staging);
        return std::unexpected(dev_res.error());
    }
    rhi::GpuBuffer dev_buf = *dev_res;

    // Optional target-major morph delta buffer
    rhi::GpuBuffer morph_dev_buf{};
    uint32_t morph_target_count = 0;
    const bool has_morph = (morph_targets != nullptr && !morph_targets->empty() &&
                            morph_targets->vertex_count == vertices.size());
    rhi::GpuBuffer morph_staging{};
    VkDeviceSize morph_bytes = 0;
    if (has_morph) {
        morph_target_count = morph_targets->target_count;
        morph_bytes = static_cast<VkDeviceSize>(morph_targets->deltas.size()) * sizeof(MorphVertexDelta);
        auto mstg = ctx_->create_buffer(
            morph_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!mstg) {
            ctx_->destroy_buffer(staging);
            ctx_->destroy_buffer(dev_buf);
            return std::unexpected(mstg.error());
        }
        morph_staging = *mstg;
        std::memcpy(morph_staging.alloc.mapped, morph_targets->deltas.data(), morph_bytes);

        auto mdev = ctx_->create_buffer(
            morph_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!mdev) {
            ctx_->destroy_buffer(morph_staging);
            ctx_->destroy_buffer(staging);
            ctx_->destroy_buffer(dev_buf);
            return std::unexpected(mdev.error());
        }
        morph_dev_buf = *mdev;
    }

    Status st = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        VkBufferCopy cpy{0, 0, byte_size};
        ctx_->vk().cmd_copy_buffer(cmd, staging.buffer, dev_buf.buffer, 1, &cpy);
        if (has_morph) {
            VkBufferCopy mcpy{0, 0, morph_bytes};
            ctx_->vk().cmd_copy_buffer(cmd, morph_staging.buffer, morph_dev_buf.buffer, 1, &mcpy);
        }
    });
    ctx_->destroy_buffer(staging);
    if (morph_staging.is_valid()) {
        ctx_->destroy_buffer(morph_staging);
    }
    if (!st) {
        ctx_->destroy_buffer(dev_buf);
        if (morph_dev_buf.is_valid()) {
            ctx_->destroy_buffer(morph_dev_buf);
        }
        return st;
    }

    rest_meshes_.emplace(asset_id, RestMeshGpu{
        dev_buf, morph_dev_buf, static_cast<uint32_t>(vertices.size()), morph_target_count
    });
    return {};
}

void GpuSkinningSystem::release_rest_mesh(uint64_t asset_id) noexcept {
    auto it = rest_meshes_.find(asset_id);
    if (it == rest_meshes_.end()) {
        return;
    }
    const VkBuffer old_buf = it->second.buffer.buffer;
    const VkBuffer old_mbuf = it->second.morph_buf.buffer;
    for (auto dit = desc_cache_.begin(); dit != desc_cache_.end();) {
        if (dit->first.rest_buf == old_buf ||
            (old_mbuf != VK_NULL_HANDLE && dit->first.morph_buf == old_mbuf)) {
            retired_desc_sets_.push_back(RetiredDescSet{dit->second, frame_counter_ + kMaxFramesInFlight});
            dit = desc_cache_.erase(dit);
        } else {
            ++dit;
        }
    }
    if (ctx_ && ctx_->is_initialized()) {
        ctx_->destroy_buffer(it->second.buffer);
        if (it->second.morph_buf.is_valid()) {
            ctx_->destroy_buffer(it->second.morph_buf);
        }
    }
    rest_meshes_.erase(it);
}

uint32_t GpuSkinningSystem::rest_vertex_count(uint64_t asset_id) const noexcept {
    auto it = rest_meshes_.find(asset_id);
    return (it != rest_meshes_.end()) ? it->second.vertex_count : 0u;
}

uint32_t GpuSkinningSystem::rest_morph_target_count(uint64_t asset_id) const noexcept {
    auto it = rest_meshes_.find(asset_id);
    return (it != rest_meshes_.end()) ? it->second.morph_target_count : 0u;
}

Status GpuSkinningSystem::begin_frame(uint32_t frame_slot,
                                      uint32_t min_palette_matrices,
                                      uint32_t min_morph_weights) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GpuSkinningSystem not initialized"));
    }
    ++frame_counter_;
    if (!retired_desc_sets_.empty()) {
        size_t write = 0u;
        for (size_t i = 0u; i < retired_desc_sets_.size(); ++i) {
            if (retired_desc_sets_[i].retire_at_frame <= frame_counter_) {
                if (retired_desc_sets_[i].set != VK_NULL_HANDLE) {
                    free_desc_sets_.push_back(retired_desc_sets_[i].set);
                }
            } else {
                if (write != i) {
                    retired_desc_sets_[write] = retired_desc_sets_[i];
                }
                ++write;
            }
        }
        retired_desc_sets_.resize(write);
    }
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    frames_[slot].cursor = 0;
    frames_[slot].morph_cursor = 0;
    if (auto st = ensure_palette_capacity(slot, min_palette_matrices); !st) {
        return st;
    }
    return ensure_morph_weight_capacity(slot, min_morph_weights);
}

Result<uint32_t> GpuSkinningSystem::push_palette(uint32_t frame_slot,
                                                 std::span<const Mat4> matrices) {
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FramePalette& fp = frames_[slot];
    const uint32_t count = static_cast<uint32_t>(matrices.size());
    if (count == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Skin matrix palette is empty"));
    }

    if (fp.cursor + count > fp.capacity) {
        if (fp.cursor == 0) {
            if (auto st = ensure_palette_capacity(slot, count); !st) {
                return std::unexpected(st.error());
            }
        } else {
            return std::unexpected(make_error(
                ErrorCode::OutOfMemory,
                "Per-frame skinning palette buffer exhausted; call begin_frame() with total matrix count"));
        }
    }

    const uint32_t offset = fp.cursor;
    auto* dst = static_cast<Mat4*>(fp.palette_buf.alloc.mapped);
    std::memcpy(dst + offset, matrices.data(), static_cast<size_t>(count) * sizeof(Mat4));
    fp.cursor += count;
    return offset;
}

Result<uint32_t> GpuSkinningSystem::push_morph_weights(uint32_t frame_slot,
                                                       std::span<const float> weights,
                                                       uint32_t target_count) {
    if (target_count == 0u) {
        return 0u;
    }
    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FramePalette& fp = frames_[slot];
    if (fp.morph_cursor + target_count > fp.morph_capacity) {
        if (fp.morph_cursor == 0) {
            if (auto st = ensure_morph_weight_capacity(slot, target_count); !st) {
                return std::unexpected(st.error());
            }
        } else {
            return std::unexpected(make_error(
                ErrorCode::OutOfMemory,
                "Per-frame morph weight buffer exhausted; call begin_frame() with total morph weight count"));
        }
    }

    const uint32_t offset = fp.morph_cursor;
    auto* dst = static_cast<float*>(fp.morph_weight_buf.alloc.mapped) + offset;
    for (uint32_t i = 0; i < target_count; ++i) {
        dst[i] = (i < weights.size()) ? weights[i] : 0.0f;
    }
    fp.morph_cursor += target_count;
    return offset;
}

Result<VkDescriptorSet> GpuSkinningSystem::acquire_descriptor_set(const DescKey& key) {
    if (auto it = desc_cache_.find(key); it != desc_cache_.end()) {
        return it->second;
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (!free_desc_sets_.empty()) {
        set = free_desc_sets_.back();
        free_desc_sets_.pop_back();
    } else {
        if (desc_pools_.empty() || current_pool_remaining_ == 0) {
            if (auto st = allocate_descriptor_pool(); !st) {
                return std::unexpected(st.error());
            }
        }

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pools_.back();
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout_;
        if (ctx_->vk().allocate_descriptor_sets(ctx_->device(), &dsai, &set) != VK_SUCCESS) {
            return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate skinning descriptor set"));
        }
        --current_pool_remaining_;
    }

    const VkDescriptorBufferInfo rest_info{key.rest_buf, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo pal_info{key.palette_buf, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo dst_info{key.dst_buf, key.dst_bind_offset, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo morph_info{key.morph_buf, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo mw_info{key.morph_weight_buf, 0, VK_WHOLE_SIZE};

    const VkWriteDescriptorSet writes[5] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &rest_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pal_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dst_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &morph_info, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mw_info, nullptr},
    };
    ctx_->vk().update_descriptor_sets(ctx_->device(), 5, writes, 0, nullptr);
    desc_cache_.emplace(key, set);
    return set;
}

void GpuSkinningSystem::invalidate_dst_buffer(VkBuffer dst_buf) noexcept {
    if (dst_buf == VK_NULL_HANDLE) {
        return;
    }
    for (auto it = desc_cache_.begin(); it != desc_cache_.end();) {
        if (it->first.dst_buf == dst_buf) {
            retired_desc_sets_.push_back(RetiredDescSet{it->second, frame_counter_ + kMaxFramesInFlight});
            it = desc_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

Status GpuSkinningSystem::dispatch(VkCommandBuffer cmd,
                                   uint32_t frame_slot,
                                   uint64_t asset_id,
                                   std::span<const Mat4> skin_matrices,
                                   VkBuffer dst_buf,
                                   VkDeviceSize dst_byte_offset,
                                   std::span<const float> morph_weights,
                                   uint64_t dst_buf_generation) {
    if (!initialized_ || cmd == VK_NULL_HANDLE || dst_buf == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid GpuSkinningSystem::dispatch arguments"));
    }
    if (dst_buf_generation != 0ULL) {
        for (auto dit = desc_cache_.begin(); dit != desc_cache_.end();) {
            if (dit->first.dst_buf_generation != 0ULL &&
                dit->first.dst_buf_generation != dst_buf_generation) {
                retired_desc_sets_.push_back(
                    RetiredDescSet{dit->second, frame_counter_ + kMaxFramesInFlight});
                dit = desc_cache_.erase(dit);
            } else {
                ++dit;
            }
        }
    }
    auto it = rest_meshes_.find(asset_id);
    if (it == rest_meshes_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Skinned rest mesh not uploaded to GPU"));
    }
    const RestMeshGpu& rm = it->second;
    if (rm.vertex_count == 0) {
        return {};
    }

    auto pal_off_res = push_palette(frame_slot, skin_matrices);
    if (!pal_off_res) {
        return std::unexpected(pal_off_res.error());
    }

    const uint32_t active_morph_count =
        (rm.morph_target_count > 0u && rm.morph_buf.is_valid() && !morph_weights.empty())
            ? rm.morph_target_count
            : 0u;
    auto morph_off_res = push_morph_weights(frame_slot, morph_weights, active_morph_count);
    if (!morph_off_res) {
        return std::unexpected(morph_off_res.error());
    }

    VkDeviceSize bind_offset = 0;
    uint32_t dst_vertex_offset = 0;
    if (dst_byte_offset % sizeof(assets::PackedVertex) == 0) {
        bind_offset = 0;
        dst_vertex_offset = static_cast<uint32_t>(dst_byte_offset / sizeof(assets::PackedVertex));
    } else {
        bind_offset = dst_byte_offset;
        dst_vertex_offset = 0;
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    const DescKey key{
        slot,
        rm.buffer.buffer,
        frames_[slot].palette_buf.buffer,
        dst_buf,
        bind_offset,
        rm.morph_buf.is_valid() ? rm.morph_buf.buffer : dummy_morph_buf_.buffer,
        frames_[slot].morph_weight_buf.buffer,
        dst_buf_generation
    };
    auto set_res = acquire_descriptor_set(key);
    if (!set_res) {
        return std::unexpected(set_res.error());
    }

    const auto& vk = ctx_->vk();
    vk.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    VkDescriptorSet set = *set_res;
    vk.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                pipe_layout_, 0, 1, &set, 0, nullptr);
    const SkinPushConstants pc{
        rm.vertex_count,
        *pal_off_res,
        dst_vertex_offset,
        active_morph_count,
        *morph_off_res,
        0u, 0u, 0u
    };
    vk.cmd_push_constants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    // Every skinned instance owns its own vertex range, and every frame slot its own region
    rhi::declare_disjoint_compute_writes(
        vk, cmd, dst_buf,
        VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
            (ctx_->has_acceleration_structure()
                ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                : 0ULL));
    vk.cmd_dispatch(cmd, (rm.vertex_count + 63u) / 64u, 1, 1);
    return {};
}

void GpuSkinningSystem::insert_post_skinning_barrier(VkCommandBuffer cmd,
                                                     VkBuffer dst_buf,
                                                     VkDeviceSize offset,
                                                     VkDeviceSize size,
                                                     VkPipelineStageFlags2 dst_stage,
                                                     VkAccessFlags2 dst_access) const noexcept {
    if (!ctx_ || cmd == VK_NULL_HANDLE || dst_buf == VK_NULL_HANDLE) {
        return;
    }
    VkBufferMemoryBarrier2 bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bmb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bmb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bmb.dstStageMask = dst_stage;
    bmb.dstAccessMask = dst_access;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = dst_buf;
    bmb.offset = offset;
    bmb.size = size;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1;
    dep.pBufferMemoryBarriers = &bmb;
    ctx_->vk().cmd_pipeline_barrier2(cmd, &dep);
}

} // namespace stratum::animation
