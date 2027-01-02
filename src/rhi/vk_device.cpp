#include "stratum/rhi/vk_device.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <string_view>
#include <system_error>
#include <vector>

namespace stratum::rhi {

namespace {

bool env_flag_enabled(const char* name) noexcept {
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return false;
    }
    const std::string_view sv(val);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
}

std::string vk_err_str(VkResult res) {
    return std::format("VkResult({})", static_cast<int32_t>(res));
}

bool contains_cstr(const std::vector<const char*>& list, const char* needle) {
    for (const char* item : list) {
        if (std::strcmp(item, needle) == 0) {
            return true;
        }
    }
    return false;
}

bool has_extension_prop(const std::vector<VkExtensionProperties>& props, std::string_view name) noexcept {
    for (const VkExtensionProperties& ep : props) {
        if (std::string_view(ep.extensionName) == name) {
            return true;
        }
    }
    return false;
}

bool is_vuid_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ||
           (u >= 'a' && u <= 'z') ||
           (u >= '0' && u <= '9') ||
           c == '-' || c == '_' || c == ':' || c == '.';
}

std::string trim_sv(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

bool ascii_contains_ci(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > haystack.size()) {
        return false;
    }
    auto lower_ascii = [](char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (lower_ascii(haystack[i + j]) != lower_ascii(needle[j])) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

} // namespace

std::string extract_vulkan_vuid(std::string_view message_id, std::string_view message) {
    constexpr std::string_view kPrefixes[] = {
        "VUID-", "SYNC-", "BestPractices-", "UNASSIGNED-", "WARNING-", "GPUAV-"
    };
    auto find_in = [&](std::string_view text) -> std::string {
        for (std::string_view prefix : kPrefixes) {
            const size_t pos = text.find(prefix);
            if (pos != std::string_view::npos) {
                size_t end = pos;
                while (end < text.size() && is_vuid_char(text[end])) {
                    ++end;
                }
                while (end > pos && (text[end - 1] == ':' || text[end - 1] == '.' || text[end - 1] == '-')) {
                    --end;
                }
                if (end > pos) {
                    return std::string(text.substr(pos, end - pos));
                }
            }
        }
        return {};
    };

    if (std::string v = find_in(message_id); !v.empty()) {
        return v;
    }
    if (std::string v = find_in(message); !v.empty()) {
        return v;
    }
    // Check bracketed token like "[ MyVuid ]"
    const size_t lb = message.find('[');
    if (lb != std::string_view::npos) {
        const size_t rb = message.find(']', lb + 1);
        if (rb != std::string_view::npos && rb > lb + 1 && (rb - lb) <= 160u) {
            std::string tok = trim_sv(message.substr(lb + 1, rb - lb - 1));
            if (!tok.empty() && tok.find(' ') == std::string::npos) {
                return tok;
            }
        }
    }
    return trim_sv(message_id.empty() ? std::string_view("VULKAN") : message_id);
}

bool is_vulkan_sync_hazard(std::string_view vuid,
                           std::string_view message_id,
                           std::string_view message) noexcept {
    if (vuid.starts_with("SYNC-") || message_id.starts_with("SYNC-")) {
        return true;
    }
    if (ascii_contains_ci(vuid, "sync-hazard") ||
        ascii_contains_ci(message_id, "sync-hazard") ||
        ascii_contains_ci(vuid, "synchronization")) {
        return true;
    }
    if (message.find("[ SYNC-") != std::string_view::npos ||
        message.find("[SYNC-") != std::string_view::npos) {
        return true;
    }
    return false;
}

// --- GpuAllocator ---

GpuAllocator::~GpuAllocator() {
    shutdown();
}

void GpuAllocator::init(const VkDispatchTable* vk,
                        VkPhysicalDevice physical_device,
                        VkDevice device,
                        bool has_memory_budget,
                        bool enable_bda,
                        uint64_t initial_slab_bytes,
                        uint64_t slab_bytes) {
    shutdown();
    vk_ = vk;
    physical_device_ = physical_device;
    device_ = device;
    has_memory_budget_ = has_memory_budget;
    enable_bda_ = enable_bda;
    initial_slab_bytes_ = std::max<uint64_t>(initial_slab_bytes, 64ULL * 1024ULL);
    slab_bytes_ = std::max<uint64_t>(slab_bytes, initial_slab_bytes_);

    if (vk_ && vk_->get_physical_device_memory_properties && physical_device_) {
        vk_->get_physical_device_memory_properties(physical_device_, &mem_props_);
    }
}

void GpuAllocator::shutdown() noexcept {
    if (vk_ && device_) {
        for (Slab& slab : slabs_) {
            if (slab.mapped && vk_->unmap_memory) {
                vk_->unmap_memory(device_, slab.memory);
                slab.mapped = nullptr;
            }
            if (slab.memory != VK_NULL_HANDLE && vk_->free_memory) {
                vk_->free_memory(device_, slab.memory, nullptr);
                slab.memory = VK_NULL_HANDLE;
            }
        }
    }
    slabs_.clear();
    used_bytes_ = 0;
    peak_used_bytes_ = 0;
    allocated_bytes_ = 0;
    for (auto& cc : category_counters_) {
        cc = CategoryCounter{};
    }
    category_stack_.clear();
    vk_ = nullptr;
    physical_device_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

void GpuAllocator::push_default_category(core::GpuMemoryCategory category) noexcept {
    if (category != core::GpuMemoryCategory::Count) {
        try {
            category_stack_.push_back(category);
        } catch (...) {
        }
    }
}

void GpuAllocator::pop_default_category() noexcept {
    if (!category_stack_.empty()) {
        category_stack_.pop_back();
    }
}

core::GpuMemoryCategory GpuAllocator::active_default_category() const noexcept {
    return category_stack_.empty() ? core::GpuMemoryCategory::Count : category_stack_.back();
}

void GpuAllocator::record_category_alloc(core::GpuMemoryCategory cat, uint64_t bytes) noexcept {
    const size_t idx = static_cast<size_t>(cat);
    if (idx >= static_cast<size_t>(core::GpuMemoryCategory::Count)) {
        return;
    }
    CategoryCounter& cc = category_counters_[idx];
    cc.current_bytes += bytes;
    cc.peak_bytes = std::max(cc.peak_bytes, cc.current_bytes);
    ++cc.allocation_count;
}

void GpuAllocator::record_category_free(core::GpuMemoryCategory cat, uint64_t bytes) noexcept {
    const size_t idx = static_cast<size_t>(cat);
    if (idx >= static_cast<size_t>(core::GpuMemoryCategory::Count)) {
        return;
    }
    CategoryCounter& cc = category_counters_[idx];
    cc.current_bytes = (cc.current_bytes >= bytes) ? (cc.current_bytes - bytes) : 0ULL;
    if (cc.allocation_count > 0ULL) {
        --cc.allocation_count;
    }
}

core::GpuMemoryCategory GpuAllocator::resolve_category(core::GpuMemoryCategory explicit_cat,
                                                       core::GpuMemoryCategory fallback_cat) const noexcept {
    if (explicit_cat != core::GpuMemoryCategory::Count) {
        return explicit_cat;
    }
    if (!category_stack_.empty()) {
        return category_stack_.back();
    }
    return fallback_cat != core::GpuMemoryCategory::Count ? fallback_cat : core::GpuMemoryCategory::Misc;
}

Result<uint32_t> GpuAllocator::find_memory_type(uint32_t type_bits,
                                                VkMemoryPropertyFlags required_flags,
                                                VkMemoryPropertyFlags preferred_flags) const {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) {
            continue;
        }
        const VkMemoryPropertyFlags flags = mem_props_.memoryTypes[i].propertyFlags;
        if ((flags & required_flags) == required_flags) {
            if ((flags & preferred_flags) == preferred_flags) {
                return i;
            }
            if (fallback == UINT32_MAX) {
                fallback = i;
            }
        }
    }
    if (fallback != UINT32_MAX) {
        return fallback;
    }
    return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                      "No suitable Vulkan memory type found"));
}

Result<GpuAllocation> GpuAllocator::alloc(const VkMemoryRequirements& reqs,
                                          VkMemoryPropertyFlags required_flags,
                                          VkMemoryPropertyFlags preferred_flags,
                                          bool is_optimal_image,
                                          core::GpuMemoryCategory category) {
    if (!vk_ || !device_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GpuAllocator not initialized"));
    }

    auto type_res = find_memory_type(reqs.memoryTypeBits, required_flags, preferred_flags);
    if (!type_res) {
        return std::unexpected(type_res.error());
    }
    const uint32_t mem_type = *type_res;
    const VkDeviceSize align = std::max<VkDeviceSize>(reqs.alignment, 16ULL);
    const VkDeviceSize alloc_size = std::max<VkDeviceSize>(reqs.size, 1ULL);
    const core::GpuMemoryCategory resolved_cat = resolve_category(
        category,
        is_optimal_image ? core::GpuMemoryCategory::Textures : core::GpuMemoryCategory::Misc);

    // Search existing slabs of matching memory type & resource tiling class.
    // Linear buffers (including RT acceleration structures) and VK_IMAGE_TILING_OPTIMAL images
    // MUST never share a VkDeviceMemory slab without bufferImageGranularity separation
    // (Vulkan spec 12.6), or GPU image writes/compression metadata corrupt adjacent buffers!
    for (uint32_t si = 0; si < slabs_.size(); ++si) {
        Slab& slab = slabs_[si];
        if (slab.memory_type_index != mem_type || slab.optimal_image != is_optimal_image) {
            continue;
        }
        for (size_t ri = 0; ri < slab.free_ranges.size(); ++ri) {
            const FreeRange fr = slab.free_ranges[ri];
            const VkDeviceSize aligned_off = stratum::align_up(fr.offset, align);
            const VkDeviceSize pad = aligned_off - fr.offset;
            if (fr.size >= pad + alloc_size) {
                // Consume [aligned_off, aligned_off + alloc_size)
                const VkDeviceSize tail_off = aligned_off + alloc_size;
                const VkDeviceSize tail_size = (fr.offset + fr.size) - tail_off;

                slab.free_ranges.erase(slab.free_ranges.begin() + static_cast<ptrdiff_t>(ri));
                if (pad > 0) {
                    slab.free_ranges.insert(slab.free_ranges.begin() + static_cast<ptrdiff_t>(ri),
                                            FreeRange{fr.offset, pad});
                    ++ri;
                }
                if (tail_size > 0) {
                    slab.free_ranges.insert(slab.free_ranges.begin() + static_cast<ptrdiff_t>(ri),
                                            FreeRange{tail_off, tail_size});
                }

                used_bytes_ += alloc_size;
                peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes_);
                record_category_alloc(resolved_cat, alloc_size);

                GpuAllocation out{};
                out.memory = slab.memory;
                out.offset = aligned_off;
                out.size = alloc_size;
                out.memory_type_index = mem_type;
                out.slab_index = si;
                out.category = resolved_cat;
                if (slab.mapped) {
                    out.mapped = static_cast<uint8_t*>(slab.mapped) + aligned_off;
                }
                return out;
            }
        }
    }

    // Allocate a new slab: lean initial slab on first allocation for this type/class, larger slabs thereafter
    bool has_type_slab = false;
    for (const Slab& s : slabs_) {
        if (s.memory_type_index == mem_type && s.optimal_image == is_optimal_image) {
            has_type_slab = true;
            break;
        }
    }
    const uint64_t target_slab = has_type_slab ? slab_bytes_ : initial_slab_bytes_;
    const VkDeviceSize new_slab_size = std::max<VkDeviceSize>(
        target_slab, stratum::align_up(alloc_size, 4096ULL));

    // Slab backing memory is tracked via sub-allocations, not as a raw RenderGraph allocation.
    auto raw_res = alloc_raw(new_slab_size, mem_type,
                             (mem_props_.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
                             core::GpuMemoryCategory::Count);
    if (!raw_res) {
        return std::unexpected(raw_res.error());
    }

    Slab slab{};
    slab.memory = raw_res->memory;
    slab.size = new_slab_size;
    slab.memory_type_index = mem_type;
    slab.heap_index = mem_props_.memoryTypes[mem_type].heapIndex;
    slab.host_visible = (mem_props_.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    slab.optimal_image = is_optimal_image;
    slab.mapped = raw_res->mapped;

    if (new_slab_size > alloc_size) {
        slab.free_ranges.push_back(FreeRange{alloc_size, new_slab_size - alloc_size});
    }

    const uint32_t si = static_cast<uint32_t>(slabs_.size());
    slabs_.push_back(std::move(slab));

    // alloc_raw already added new_slab_size to allocated_bytes_
    used_bytes_ += alloc_size;
    peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes_);
    record_category_alloc(resolved_cat, alloc_size);

    GpuAllocation out{};
    out.memory = slabs_[si].memory;
    out.offset = 0;
    out.size = alloc_size;
    out.memory_type_index = mem_type;
    out.slab_index = si;
    out.mapped = slabs_[si].mapped;
    out.category = resolved_cat;
    return out;
}

void GpuAllocator::free(const GpuAllocation& alloc) noexcept {
    if (!alloc.is_valid() || alloc.slab_index >= slabs_.size()) {
        return;
    }
    Slab& slab = slabs_[alloc.slab_index];
    if (slab.memory != alloc.memory) {
        return;
    }

    if (used_bytes_ >= alloc.size) {
        used_bytes_ -= alloc.size;
    } else {
        used_bytes_ = 0;
    }
    record_category_free(alloc.category, alloc.size);

    // Insert free range sorted by offset and coalesce neighbors
    FreeRange freed{alloc.offset, alloc.size};
    auto it = std::lower_bound(slab.free_ranges.begin(), slab.free_ranges.end(), freed.offset,
                               [](const FreeRange& r, VkDeviceSize off) { return r.offset < off; });
    it = slab.free_ranges.insert(it, freed);

    // Coalesce with next
    if (it + 1 != slab.free_ranges.end() && it->offset + it->size == (it + 1)->offset) {
        it->size += (it + 1)->size;
        slab.free_ranges.erase(it + 1);
    }
    // Coalesce with previous
    if (it != slab.free_ranges.begin() && (it - 1)->offset + (it - 1)->size == it->offset) {
        (it - 1)->size += it->size;
        slab.free_ranges.erase(it);
    }
}

Result<GpuAllocation> GpuAllocator::alloc_raw(VkDeviceSize size,
                                              uint32_t memory_type_index,
                                              bool map_memory,
                                              core::GpuMemoryCategory category) {
    if (!vk_ || !device_ || size == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid alloc_raw call"));
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.pNext = enable_bda_ ? &flags_info : nullptr;
    alloc_info.allocationSize = size;
    alloc_info.memoryTypeIndex = memory_type_index;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    const VkResult res = vk_->allocate_memory(device_, &alloc_info, nullptr, &mem);
    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                          "vkAllocateMemory failed: " + vk_err_str(res)));
    }

    void* mapped = nullptr;
    if (map_memory) {
        const VkResult map_res = vk_->map_memory(device_, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
        if (map_res != VK_SUCCESS) {
            vk_->free_memory(device_, mem, nullptr);
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "vkMapMemory failed: " + vk_err_str(map_res)));
        }
    }

    allocated_bytes_ += size;
    if (category != core::GpuMemoryCategory::Count) {
        used_bytes_ += size;
        peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes_);
        record_category_alloc(category, size);
    }

    GpuAllocation out{};
    out.memory = mem;
    out.offset = 0;
    out.size = size;
    out.memory_type_index = memory_type_index;
    out.slab_index = UINT32_MAX;
    out.mapped = mapped;
    out.category = category;
    return out;
}

void GpuAllocator::free_raw(const GpuAllocation& alloc) noexcept {
    if (!vk_ || !device_ || !alloc.is_valid() || alloc.slab_index != UINT32_MAX) {
        return;
    }
    if (alloc.mapped && vk_->unmap_memory) {
        vk_->unmap_memory(device_, alloc.memory);
    }
    vk_->free_memory(device_, alloc.memory, nullptr);
    if (allocated_bytes_ >= alloc.size) {
        allocated_bytes_ -= alloc.size;
    } else {
        allocated_bytes_ = 0;
    }
    if (alloc.category != core::GpuMemoryCategory::Count) {
        if (used_bytes_ >= alloc.size) {
            used_bytes_ -= alloc.size;
        } else {
            used_bytes_ = 0;
        }
        record_category_free(alloc.category, alloc.size);
    }
}

std::vector<core::GpuSlabDebugInfo> GpuAllocator::slab_snapshots() const {
    std::vector<core::GpuSlabDebugInfo> out;
    out.reserve(slabs_.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(slabs_.size()); ++i) {
        const Slab& s = slabs_[i];
        uint64_t free_bytes = 0ULL;
        uint64_t largest_free = 0ULL;
        for (const FreeRange& fr : s.free_ranges) {
            free_bytes += fr.size;
            largest_free = std::max<uint64_t>(largest_free, fr.size);
        }
        const uint64_t used_b = (s.size > free_bytes) ? (s.size - free_bytes) : 0ULL;
        const double util_pct = (s.size > 0ULL)
            ? (static_cast<double>(used_b) * 100.0 / static_cast<double>(s.size))
            : 0.0;
        const double frag_pct = (free_bytes > 0ULL)
            ? ((1.0 - static_cast<double>(largest_free) / static_cast<double>(free_bytes)) * 100.0)
            : 0.0;

        out.push_back(core::GpuSlabDebugInfo{
            i,
            s.memory_type_index,
            s.heap_index,
            s.host_visible,
            s.optimal_image,
            s.size,
            used_b,
            free_bytes,
            largest_free,
            static_cast<uint32_t>(s.free_ranges.size()),
            util_pct,
            frag_pct
        });
    }
    return out;
}

std::vector<core::GpuMemoryCategoryStats> GpuAllocator::category_snapshots() const {
    constexpr size_t kCount = static_cast<size_t>(core::GpuMemoryCategory::Count);
    std::vector<core::GpuMemoryCategoryStats> out;
    out.reserve(kCount);
    for (size_t i = 0u; i < kCount; ++i) {
        const auto cat = static_cast<core::GpuMemoryCategory>(i);
        const CategoryCounter& cc = category_counters_[i];
        if (cc.current_bytes == 0ULL && cc.peak_bytes == 0ULL && cc.allocation_count == 0ULL) {
            continue;
        }
        out.push_back(core::GpuMemoryCategoryStats{
            cat,
            core::gpu_memory_category_name(cat),
            cc.current_bytes,
            cc.peak_bytes,
            cc.allocation_count
        });
    }
    std::sort(out.begin(), out.end(), [](const core::GpuMemoryCategoryStats& a,
                                         const core::GpuMemoryCategoryStats& b) {
        if (a.current_bytes != b.current_bytes) return a.current_bytes > b.current_bytes;
        return a.name < b.name;
    });
    return out;
}

double GpuAllocator::overall_fragmentation_pct() const noexcept {
    uint64_t total_free = 0ULL;
    uint64_t sum_largest_free = 0ULL;
    for (const Slab& s : slabs_) {
        uint64_t largest = 0ULL;
        for (const FreeRange& fr : s.free_ranges) {
            total_free += fr.size;
            largest = std::max<uint64_t>(largest, fr.size);
        }
        sum_largest_free += largest;
    }
    if (total_free == 0ULL) {
        return 0.0;
    }
    return std::clamp((1.0 - static_cast<double>(sum_largest_free) / static_cast<double>(total_free)) * 100.0,
                      0.0, 100.0);
}

VramStats GpuAllocator::query_vram_stats() const {
    VramStats stats{};
    stats.tracked_used_bytes = used_bytes_;
    stats.tracked_peak_bytes = peak_used_bytes_;
    stats.tracked_allocated_bytes = allocated_bytes_;

    if (has_memory_budget_ && vk_ && vk_->get_physical_device_memory_properties2 && physical_device_) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

        VkPhysicalDeviceMemoryProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        props2.pNext = &budget;

        vk_->get_physical_device_memory_properties2(physical_device_, &props2);

        for (uint32_t h = 0; h < props2.memoryProperties.memoryHeapCount; ++h) {
            if ((props2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                stats.driver_usage_bytes += budget.heapUsage[h];
                stats.driver_budget_bytes += budget.heapBudget[h];
            }
        }
    } else {
        stats.driver_usage_bytes = allocated_bytes_;
        for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h) {
            if ((mem_props_.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                stats.driver_budget_bytes += mem_props_.memoryHeaps[h].size;
            }
        }
    }
    return stats;
}

// --- VkContext ---

VkContext::~VkContext() {
    shutdown();
}

bool VkContext::is_vuid_allowed_locked(std::string_view vuid,
                                       std::string_view message_id) const noexcept {
    for (const std::string& pattern : allowed_vuids_) {
        if (pattern.empty()) {
            continue;
        }
        if (pattern.back() == '*') {
            const std::string_view prefix(pattern.data(), pattern.size() - 1u);
            if (vuid.starts_with(prefix) || message_id.starts_with(prefix)) {
                return true;
            }
        } else if (vuid == pattern || message_id == pattern) {
            return true;
        }
    }
    return false;
}

void VkContext::record_validation_message(ValidationSeverity severity,
                                          std::string_view message_id,
                                          int32_t message_id_number,
                                          std::string_view message) {
    const std::string_view safe_id = message_id.empty() ? std::string_view("VULKAN") : message_id;
    const std::string_view safe_msg = message.empty() ? std::string_view("(null validation message)") : message;
    const std::string vuid = extract_vulkan_vuid(safe_id, safe_msg);
    const bool sync_hazard = is_vulkan_sync_hazard(vuid, safe_id, safe_msg);

    bool filtered = false;
    {
        std::lock_guard<std::mutex> lock(validation_mutex_);
        filtered = is_vuid_allowed_locked(vuid, safe_id);
        if (!filtered) {
            if (severity == ValidationSeverity::Error) {
                last_validation_error_ = std::string(safe_id) + ": " + std::string(safe_msg);
            }
            if (max_validation_messages_ > 0u) {
                if (validation_messages_.size() >= max_validation_messages_) {
                    validation_messages_.erase(validation_messages_.begin());
                }
                constexpr size_t kMaxMsgChars = 1024u;
                std::string bounded_msg(safe_msg.substr(0, std::min(safe_msg.size(), kMaxMsgChars)));
                validation_messages_.push_back(ValidationMessage{
                    severity,
                    sync_hazard,
                    message_id_number,
                    vuid,
                    std::string(safe_id),
                    std::move(bounded_msg)
                });
            }
        }
    }

    if (filtered) {
        validation_filtered_count_.fetch_add(1, std::memory_order_acq_rel);
        return;
    }

    if (severity == ValidationSeverity::Error) {
        validation_error_count_.fetch_add(1, std::memory_order_acq_rel);
        if (sync_hazard) {
            validation_sync_error_count_.fetch_add(1, std::memory_order_acq_rel);
        }
        core::log_error("VulkanValidation", "[{}] {}", safe_id, safe_msg);
    } else if (severity == ValidationSeverity::Warning) {
        validation_warning_count_.fetch_add(1, std::memory_order_acq_rel);
        core::log_warn("VulkanValidation", "[{}] {}", safe_id, safe_msg);
    }
}

void VkContext::record_validation_event_for_test(ValidationSeverity severity,
                                                 std::string_view message_id,
                                                 int32_t message_id_number,
                                                 std::string_view message) {
    record_validation_message(severity, message_id, message_id_number, message);
}

VkBool32 VkContext::debug_utils_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*types*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
    auto* self = static_cast<VkContext*>(user_data);
    std::string msg = (data && data->pMessage) ? data->pMessage : "(null validation message)";
    if (data && data->cmdBufLabelCount > 0u && data->pCmdBufLabels && data->pCmdBufLabels[0].pLabelName) {
        msg += std::string(" [pass: ") + data->pCmdBufLabels[0].pLabelName + "]";
    }
    const char* id = (data && data->pMessageIdName) ? data->pMessageIdName : "VULKAN";
    const int32_t id_num = data ? data->messageIdNumber : 0;

    ValidationSeverity sev = ValidationSeverity::Info;
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        sev = ValidationSeverity::Error;
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
        sev = ValidationSeverity::Warning;
    }

    if (self) {
        if (sev != ValidationSeverity::Info) {
            self->record_validation_message(sev, id, id_num, msg);
        }
    } else if (sev == ValidationSeverity::Error) {
        core::log_error("VulkanValidation", "[{}] {}", id, msg);
    } else if (sev == ValidationSeverity::Warning) {
        core::log_warn("VulkanValidation", "[{}] {}", id, msg);
    }
    return VK_FALSE;
}

std::string VkContext::last_validation_error() const {
    std::lock_guard<std::mutex> lock(validation_mutex_);
    return last_validation_error_;
}

ValidationReport VkContext::validation_report() const {
    ValidationReport rep{};
    rep.validation_enabled = validation_enabled_ || report_validation_enabled_;
    rep.sync_validation_enabled = sync_validation_enabled_ || report_sync_validation_enabled_;
    rep.best_practices_enabled = best_practices_enabled_ || report_best_practices_enabled_;
    rep.gpu_assisted_enabled = gpu_assisted_enabled_ || report_gpu_assisted_enabled_;
    rep.error_count = validation_error_count();
    rep.sync_error_count = validation_sync_error_count();
    rep.warning_count = validation_warning_count();
    rep.filtered_count = validation_filtered_count();
    {
        std::lock_guard<std::mutex> lock(validation_mutex_);
        rep.recent_messages = validation_messages_;
    }
    return rep;
}

void VkContext::clear_validation_report() noexcept {
    validation_error_count_.store(0, std::memory_order_release);
    validation_sync_error_count_.store(0, std::memory_order_release);
    validation_warning_count_.store(0, std::memory_order_release);
    validation_filtered_count_.store(0, std::memory_order_release);
    std::lock_guard<std::mutex> lock(validation_mutex_);
    last_validation_error_.clear();
    validation_messages_.clear();
}

void VkContext::set_allowed_vuids(std::vector<std::string> vuids) {
    std::lock_guard<std::mutex> lock(validation_mutex_);
    allowed_vuids_.clear();
    allowed_vuids_.reserve(vuids.size());
    for (std::string& v : vuids) {
        std::string trimmed = trim_sv(v);
        if (!trimmed.empty()) {
            allowed_vuids_.push_back(std::move(trimmed));
        }
    }
}

void VkContext::add_allowed_vuid(std::string vuid) {
    std::string trimmed = trim_sv(vuid);
    if (trimmed.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(validation_mutex_);
    if (std::find(allowed_vuids_.begin(), allowed_vuids_.end(), trimmed) == allowed_vuids_.end()) {
        allowed_vuids_.push_back(std::move(trimmed));
    }
}

void VkContext::clear_allowed_vuids() {
    std::lock_guard<std::mutex> lock(validation_mutex_);
    allowed_vuids_.clear();
}

bool VkContext::is_vuid_allowed(std::string_view vuid) const {
    std::lock_guard<std::mutex> lock(validation_mutex_);
    return is_vuid_allowed_locked(vuid, vuid);
}

Status VkContext::check_validation_errors() const {
    const uint64_t errs = validation_error_count();
    if (errs == 0) {
        return {};
    }
    return std::unexpected(make_error(
        ErrorCode::VulkanError,
        std::format("Vulkan validation reported {} error(s) ({} sync): {}",
                    errs, validation_sync_error_count(), last_validation_error())));
}

Status VkContext::init_instance(const VkContextConfig& config) {
    shutdown();
    config_ = config;
    validation_layer_available_ = false;
    sync_validation_available_ = false;
    sync_validation_requested_ = false;
    sync_validation_reason_.clear();
    validation_enabled_ = false;
    sync_validation_enabled_ = false;
    best_practices_enabled_ = false;
    gpu_assisted_enabled_ = false;
    report_validation_enabled_ = false;
    report_sync_validation_enabled_ = false;
    report_best_practices_enabled_ = false;
    report_gpu_assisted_enabled_ = false;
    has_swapchain_colorspace_ = false;
    instance_has_swapchain_colorspace_ = false;
    max_validation_messages_ = config_.max_validation_messages;

    const bool want_sync = config_.enable_sync_validation ||
                           env_flag_enabled("STRATUM_VK_SYNC_VALIDATION");
    sync_validation_requested_ = want_sync;
    const bool want_best_practices = config_.enable_best_practices ||
                                     env_flag_enabled("STRATUM_VK_BEST_PRACTICES");
    const bool want_gpu_assisted = config_.enable_gpu_assisted ||
                                   env_flag_enabled("STRATUM_VK_GPU_ASSISTED");
    validation_required_ = config_.require_validation ||
                           env_flag_enabled("STRATUM_REQUIRE_VK_VALIDATION") ||
                           env_flag_enabled("STRATUM_VK_SYNC_VALIDATION");
    const bool want_validation = config_.enable_validation ||
                                 validation_required_ ||
                                 want_sync ||
                                 want_best_practices ||
                                 want_gpu_assisted;

    clear_validation_report();
    set_allowed_vuids(config_.allowed_vuids);
    if (const char* env_allow = std::getenv("STRATUM_VK_ALLOW_VUIDS"); env_allow && env_allow[0] != '\0') {
        std::string_view rest(env_allow);
        while (!rest.empty()) {
            const size_t sep = rest.find(',');
            const std::string_view tok = (sep == std::string_view::npos) ? rest : rest.substr(0, sep);
            add_allowed_vuid(std::string(tok));
            if (sep == std::string_view::npos) {
                break;
            }
            rest.remove_prefix(sep + 1);
        }
    }

    if (auto st = vk_.load_global(); !st) {
        return st;
    }

    uint32_t layer_count = 0;
    vk_.enumerate_instance_layer_properties(&layer_count, nullptr);
    std::vector<VkLayerProperties> avail_layers(layer_count);
    if (layer_count > 0) {
        vk_.enumerate_instance_layer_properties(&layer_count, avail_layers.data());
    }

    constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
    for (const VkLayerProperties& lp : avail_layers) {
        if (std::string_view(lp.layerName) == kValidationLayer) {
            validation_layer_available_ = true;
            // Layers before 1.3.290 forget the viewport and scissor calls of earlier draws only when a graphics
            // pipeline is bound, so every trace after a draw is reported even though its pipeline was just bound.
            if (lp.specVersion < VK_MAKE_API_VERSION(0, 1, 3, 290)) {
                add_allowed_vuid("VUID-vkCmdTraceRaysKHR-None-08608");
            }
            break;
        }
    }

    std::vector<const char*> enabled_layers;
    if (want_validation) {
        if (validation_layer_available_) {
            enabled_layers.push_back(kValidationLayer);
            validation_enabled_ = true;
        } else if (validation_required_) {
            vk_.unload();
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Required Vulkan validation layer VK_LAYER_KHRONOS_validation is not installed"));
        } else {
            core::log_warn("RHI", "Validation layer {} not installed on host; continuing without it",
                           kValidationLayer);
        }
    }

    uint32_t ext_count = 0;
    vk_.enumerate_instance_extension_properties(nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    if (ext_count > 0) {
        vk_.enumerate_instance_extension_properties(nullptr, &ext_count, avail_exts.data());
    }
    if (validation_layer_available_) {
        uint32_t layer_ext_count = 0;
        vk_.enumerate_instance_extension_properties(kValidationLayer, &layer_ext_count, nullptr);
        std::vector<VkExtensionProperties> layer_exts(layer_ext_count);
        if (layer_ext_count > 0) {
            vk_.enumerate_instance_extension_properties(kValidationLayer, &layer_ext_count, layer_exts.data());
        }
        sync_validation_available_ =
            has_extension_prop(avail_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) ||
            has_extension_prop(layer_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
        if (validation_enabled_) {
            for (const VkExtensionProperties& ep : layer_exts) {
                if (!has_extension_prop(avail_exts, ep.extensionName)) {
                    avail_exts.push_back(ep);
                }
            }
        }
    }

    instance_has_swapchain_colorspace_ =
        has_extension_prop(avail_exts, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);

    std::vector<const char*> enabled_exts;
    for (const char* req : config_.instance_extensions) {
        if (!contains_cstr(enabled_exts, req)) {
            enabled_exts.push_back(req);
        }
    }
    if (config_.enable_surface && !contains_cstr(enabled_exts, "VK_KHR_surface")) {
        enabled_exts.push_back("VK_KHR_surface");
    }
    if (contains_cstr(enabled_exts, "VK_KHR_surface") && instance_has_swapchain_colorspace_) {
        if (!contains_cstr(enabled_exts, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
            enabled_exts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
        }
        has_swapchain_colorspace_ = true;
    }

    bool enable_debug_utils = false;
    // Current validation layers skip hazards caused by shader reads and writes unless asked.
    bool want_shader_access_checks = false;
    std::vector<VkValidationFeatureEnableEXT> enabled_val_features;
    if (validation_enabled_) {
        constexpr const char* kDebugUtilsExt = "VK_EXT_debug_utils";
        if (has_extension_prop(avail_exts, kDebugUtilsExt)) {
            if (!contains_cstr(enabled_exts, kDebugUtilsExt)) {
                enabled_exts.push_back(kDebugUtilsExt);
            }
            enable_debug_utils = true;
        } else if (validation_required_) {
            vk_.unload();
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Required VK_EXT_debug_utils extension unavailable for Vulkan validation"));
        }

        if (want_sync || want_best_practices || want_gpu_assisted) {
            if (has_extension_prop(avail_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
                if (want_sync) {
                    want_shader_access_checks = has_extension_prop(avail_exts, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
                    enabled_val_features.push_back(
                        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);
                    sync_validation_enabled_ = true;
                }
                if (want_best_practices) {
                    enabled_val_features.push_back(
                        VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT);
                    best_practices_enabled_ = true;
                }
                if (want_gpu_assisted) {
                    enabled_val_features.push_back(
                        VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT);
                    gpu_assisted_enabled_ = true;
                }
                if (!enabled_val_features.empty() &&
                    !contains_cstr(enabled_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
                    enabled_exts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
                }
                if (want_shader_access_checks &&
                    !contains_cstr(enabled_exts, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME)) {
                    enabled_exts.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
                }
            } else if (validation_required_ && want_sync) {
                vk_.unload();
                return std::unexpected(make_error(
                    ErrorCode::Unsupported,
                    "Required Vulkan synchronization validation unavailable (missing VK_EXT_validation_features)"));
            } else {
                core::log_warn("RHI", "VK_EXT_validation_features unavailable; skipping extra validation features");
            }
        }
        if (env_flag_enabled("VK_KHRONOS_VALIDATION_VALIDATE_SYNC")) {
            sync_validation_enabled_ = true;
        }
        if (validation_required_ && want_sync && !sync_validation_enabled_) {
            vk_.unload();
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                "Required Vulkan synchronization validation could not be enabled"));
        }
    }

    if (sync_validation_enabled_) {
        sync_validation_reason_ =
            "VK_LAYER_KHRONOS_validation + VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT active";
    } else if (want_sync) {
        if (!validation_layer_available_) {
            sync_validation_reason_ = "Sync validation requested but VK_LAYER_KHRONOS_validation is not installed";
        } else if (!sync_validation_available_) {
            sync_validation_reason_ = "Sync validation requested but VK_EXT_validation_features is unavailable";
        } else {
            sync_validation_reason_ = "Sync validation requested but could not be enabled";
        }
    } else if (sync_validation_available_) {
        sync_validation_reason_ = validation_enabled_
            ? "VVL active without synchronization validation (not requested)"
            : "VK_LAYER_KHRONOS_validation + VK_EXT_validation_features available on host; not requested";
    } else if (validation_layer_available_) {
        sync_validation_reason_ = "VK_LAYER_KHRONOS_validation present without VK_EXT_validation_features";
    } else {
        sync_validation_reason_ = "VK_LAYER_KHRONOS_validation unavailable on host";
    }

    // Enable optional promoted instance extension queried by external runtimes (e.g. NGX).
    {
        constexpr const char* kGetPhysDevProps2Ext = "VK_KHR_get_physical_device_properties2";
        if (has_extension_prop(avail_exts, kGetPhysDevProps2Ext)) {
            if (!contains_cstr(enabled_exts, kGetPhysDevProps2Ext)) {
                enabled_exts.push_back(kGetPhysDevProps2Ext);
            }
        }
    }

    for (const char* req : enabled_exts) {
        if (!has_extension_prop(avail_exts, req)) {
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              std::string("Missing required Vulkan instance extension: ") + req));
        }
    }

    uint32_t api_version = VK_API_VERSION_1_3;
    if (vk_.enumerate_instance_version) {
        uint32_t loader_ver = 0;
        if (vk_.enumerate_instance_version(&loader_ver) == VK_SUCCESS && loader_ver < VK_API_VERSION_1_3) {
            return std::unexpected(make_error(ErrorCode::Unsupported,
                                              "Vulkan 1.3+ loader required"));
        }
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = config_.app_name.c_str();
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.pEngineName = "Stratum";
    app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.apiVersion = api_version;

    VkDebugUtilsMessengerCreateInfoEXT dbg_ci{};
    dbg_ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    dbg_ci.pNext = nullptr;
    dbg_ci.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dbg_ci.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dbg_ci.pfnUserCallback = &VkContext::debug_utils_callback;
    dbg_ci.pUserData = this;

    VkValidationFeaturesEXT val_features{};
    val_features.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    const VkBool32 shader_access_checks_on = VK_TRUE;
    VkLayerSettingEXT shader_access_setting{};
    shader_access_setting.pLayerName = kValidationLayer;
    shader_access_setting.pSettingName = "syncval_shader_accesses_heuristic";
    shader_access_setting.type = VK_LAYER_SETTING_TYPE_BOOL32_EXT;
    shader_access_setting.valueCount = 1u;
    shader_access_setting.pValues = &shader_access_checks_on;
    VkLayerSettingsCreateInfoEXT layer_settings{};
    layer_settings.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
    layer_settings.pNext = enable_debug_utils ? &dbg_ci : nullptr;
    layer_settings.settingCount = 1u;
    layer_settings.pSettings = &shader_access_setting;

    val_features.pNext = want_shader_access_checks ? static_cast<const void*>(&layer_settings) : layer_settings.pNext;
    val_features.enabledValidationFeatureCount = static_cast<uint32_t>(enabled_val_features.size());
    val_features.pEnabledValidationFeatures =
        enabled_val_features.empty() ? nullptr : enabled_val_features.data();

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    if (!enabled_val_features.empty()) {
        ci.pNext = &val_features;
    } else if (enable_debug_utils) {
        ci.pNext = &dbg_ci;
    } else {
        ci.pNext = nullptr;
    }
    ci.pApplicationInfo = &app_info;
    ci.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
    ci.ppEnabledLayerNames = enabled_layers.empty() ? nullptr : enabled_layers.data();
    ci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    const VkResult res = vk_.create_instance(&ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateInstance failed: " + vk_err_str(res)));
    }

    if (auto st = vk_.load_instance(instance_, config_.enable_surface); !st) {
        return st;
    }

    report_validation_enabled_ = validation_enabled_;
    report_sync_validation_enabled_ = sync_validation_enabled_;
    report_best_practices_enabled_ = best_practices_enabled_;
    report_gpu_assisted_enabled_ = gpu_assisted_enabled_;

    if (enable_debug_utils) {
        if (!vk_.create_debug_utils_messenger_ext) {
            if (validation_required_) {
                shutdown();
                return std::unexpected(make_error(
                    ErrorCode::Unsupported,
                    "Required vkCreateDebugUtilsMessengerEXT entry point is unavailable"));
            }
            core::log_warn("RHI", "vkCreateDebugUtilsMessengerEXT entry point unavailable");
        } else {
            const VkResult mres = vk_.create_debug_utils_messenger_ext(
                instance_, &dbg_ci, nullptr, &debug_messenger_);
            if (mres != VK_SUCCESS) {
                if (validation_required_) {
                    shutdown();
                    return std::unexpected(make_error(
                        ErrorCode::VulkanError,
                        "Required vkCreateDebugUtilsMessengerEXT failed: " + vk_err_str(mres)));
                }
                core::log_warn("RHI", "vkCreateDebugUtilsMessengerEXT failed ({})", vk_err_str(mres));
            }
        }
    }

    return {};
}

namespace {

struct ProbedPhysicalDevice {
    VkPhysicalDevice dev = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceVulkan12Properties vk12_props{};
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props{};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtp_props{};
    VulkanDeviceSummary summary{};
    uint32_t queue_family = UINT32_MAX;
    bool has_dyn_sampled_array = false;
    bool has_independent_blend = false;
    bool has_demote_to_helper = false;
    bool has_maintenance4 = false;
    bool has_push_descriptor = false;
    bool has_buffer_device_address_ext = false;
    bool has_nvx_binary_import = false;
    bool has_nvx_image_view_handle = false;
    bool mesh_shader_errata_disabled = false;
    int32_t score = -1;
};

uint64_t compute_device_local_vram_bytes(const VkDispatchTable& vk, VkPhysicalDevice pd) noexcept {
    if (!vk.get_physical_device_memory_properties || pd == VK_NULL_HANDLE) {
        return 0ULL;
    }
    VkPhysicalDeviceMemoryProperties mprops{};
    vk.get_physical_device_memory_properties(pd, &mprops);
    uint64_t total = 0ULL;
    const uint32_t heap_count = std::min<uint32_t>(mprops.memoryHeapCount, VK_MAX_MEMORY_HEAPS);
    for (uint32_t i = 0u; i < heap_count; ++i) {
        if ((mprops.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
            total += static_cast<uint64_t>(mprops.memoryHeaps[i].size);
        }
    }
    return total;
}

std::string bounded_cstr(const char* buf, size_t max_len) {
    if (!buf) return {};
    size_t len = 0u;
    while (len < max_len && buf[len] != '\0') {
        ++len;
    }
    return std::string(buf, len);
}

ProbedPhysicalDevice probe_physical_device(const VkDispatchTable& vk,
                                           VkPhysicalDevice pd,
                                           uint32_t index,
                                           VkSurfaceKHR surface,
                                           bool instance_has_colorspace_ext) {
    ProbedPhysicalDevice out{};
    out.dev = pd;
    vk.get_physical_device_properties(pd, &out.props);

    VulkanDeviceSummary& s = out.summary;
    s.index = index;
    s.device_name = bounded_cstr(out.props.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
    s.vendor_id = out.props.vendorID;
    s.vendor_name = std::string(vulkan_vendor_name(out.props.vendorID));
    s.device_id = out.props.deviceID;
    s.device_type = static_cast<uint32_t>(out.props.deviceType);
    s.device_type_name = std::string(vulkan_device_type_name(s.device_type));
    s.raw_driver_version = out.props.driverVersion;
    s.raw_api_version = out.props.apiVersion;
    s.api_version = format_vulkan_api_version(out.props.apiVersion);
    s.dedicated_vram_bytes = compute_device_local_vram_bytes(vk, pd);
    s.hardware_accelerated = (out.props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU);
    s.timestamp_period_ns = out.props.limits.timestampPeriod;
    s.max_image_dimension_2d = out.props.limits.maxImageDimension2D;
    s.has_swapchain_colorspace = instance_has_colorspace_ext;

    uint32_t dext_count = 0u;
    vk.enumerate_device_extension_properties(pd, nullptr, &dext_count, nullptr);
    std::vector<VkExtensionProperties> dexts(dext_count);
    if (dext_count > 0u) {
        vk.enumerate_device_extension_properties(pd, nullptr, &dext_count, dexts.data());
    }

    bool has_mem_budget = false;
    bool has_swapchain = false;
    bool has_mesh_shader_ext = false;
    bool has_deferred_host_ext = false;
    bool has_accel_struct_ext = false;
    bool has_ray_query_ext = false;
    bool has_rt_pipeline_ext = false;
    for (const VkExtensionProperties& ep : dexts) {
        const std::string_view name(ep.extensionName);
        if (name == "VK_EXT_memory_budget") has_mem_budget = true;
        if (name == "VK_KHR_swapchain") has_swapchain = true;
        if (name == VK_EXT_MESH_SHADER_EXTENSION_NAME) has_mesh_shader_ext = true;
        if (name == VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) has_deferred_host_ext = true;
        if (name == VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) has_accel_struct_ext = true;
        if (name == VK_KHR_RAY_QUERY_EXTENSION_NAME) has_ray_query_ext = true;
        if (name == VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) has_rt_pipeline_ext = true;
        if (name == "VK_KHR_push_descriptor") out.has_push_descriptor = true;
        if (name == "VK_KHR_buffer_device_address") out.has_buffer_device_address_ext = true;
        if (name == "VK_NVX_binary_import") out.has_nvx_binary_import = true;
        if (name == "VK_NVX_image_view_handle") out.has_nvx_image_view_handle = true;
    }
    s.has_memory_budget = has_mem_budget;
    s.has_swapchain = has_swapchain;

    const bool has_vk12 = (out.props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 2, 0));
    const bool has_vk13 = (out.props.apiVersion >= VK_API_VERSION_1_3);

    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void** f_tail = &f2.pNext;
    if (has_vk12) {
        *f_tail = &f11;
        f_tail = &f11.pNext;
        *f_tail = &f12;
        f_tail = &f12.pNext;
    }
    if (has_vk13) {
        *f_tail = &f13;
        f_tail = &f13.pNext;
    }

    VkPhysicalDeviceMeshShaderFeaturesEXT fmesh{};
    fmesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    if (has_mesh_shader_ext) {
        *f_tail = &fmesh;
        f_tail = &fmesh.pNext;
    }

    const bool probe_as = has_deferred_host_ext && has_accel_struct_ext;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR fas{};
    fas.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    if (probe_as) {
        *f_tail = &fas;
        f_tail = &fas.pNext;
    }

    VkPhysicalDeviceRayQueryFeaturesKHR frq{};
    frq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    if (probe_as && has_ray_query_ext) {
        *f_tail = &frq;
        f_tail = &frq.pNext;
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR frtp{};
    frtp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    if (probe_as && has_rt_pipeline_ext) {
        *f_tail = &frtp;
        f_tail = &frtp.pNext;
    }

    if (vk.get_physical_device_features2) {
        vk.get_physical_device_features2(pd, &f2);
    }

    const bool mesh_shader_ok = has_mesh_shader_ext && (fmesh.taskShader != 0) && (fmesh.meshShader != 0);
    const bool accel_struct_ok = probe_as && (fas.accelerationStructure != 0);
    const bool ray_query_ok = accel_struct_ok && has_ray_query_ext && (frq.rayQuery != 0);
    const bool rt_pipeline_ok = accel_struct_ok && has_rt_pipeline_ext && (frtp.rayTracingPipeline != 0);

    if (vk.get_physical_device_properties2 && (has_vk12 || mesh_shader_ok || accel_struct_ok || rt_pipeline_ok)) {
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        void** p_tail = &p2.pNext;
        if (has_vk12) {
            out.vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
            *p_tail = &out.vk12_props;
            p_tail = &out.vk12_props.pNext;
        }
        if (mesh_shader_ok) {
            out.mesh_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
            *p_tail = &out.mesh_props;
            p_tail = &out.mesh_props.pNext;
        }
        if (accel_struct_ok) {
            out.as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
            *p_tail = &out.as_props;
            p_tail = &out.as_props.pNext;
        }
        if (rt_pipeline_ok) {
            out.rtp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
            *p_tail = &out.rtp_props;
            p_tail = &out.rtp_props.pNext;
        }
        vk.get_physical_device_properties2(pd, &p2);
    }

    if (has_vk12) {
        s.driver_id = static_cast<uint32_t>(out.vk12_props.driverID);
        s.driver_name = bounded_cstr(out.vk12_props.driverName, VK_MAX_DRIVER_NAME_SIZE);
        s.driver_info = bounded_cstr(out.vk12_props.driverInfo, VK_MAX_DRIVER_INFO_SIZE);
        s.conformance_version = std::format("{}.{}.{}.{}",
                                            static_cast<unsigned>(out.vk12_props.conformanceVersion.major),
                                            static_cast<unsigned>(out.vk12_props.conformanceVersion.minor),
                                            static_cast<unsigned>(out.vk12_props.conformanceVersion.subminor),
                                            static_cast<unsigned>(out.vk12_props.conformanceVersion.patch));
    }
    if (s.driver_name.empty()) {
        s.driver_name = (s.driver_id != 0u)
            ? std::string(vulkan_driver_id_name(s.driver_id))
            : s.vendor_name;
    }
    if (s.driver_info.empty()) {
        s.driver_info = std::format("Driver 0x{:X}", out.props.driverVersion);
    }

    uint32_t qf_count = 0u;
    vk.get_physical_device_queue_family_properties(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    if (qf_count > 0u) {
        vk.get_physical_device_queue_family_properties(pd, &qf_count, qfs.data());
    }

    uint32_t chosen_qf = UINT32_MAX;
    for (uint32_t q = 0u; q < qf_count; ++q) {
        const VkQueueFlags req = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((qfs[q].queueFlags & req) != req || qfs[q].queueCount == 0u) {
            continue;
        }
        if (surface != VK_NULL_HANDLE && vk.get_physical_device_surface_support_khr) {
            VkBool32 present_supported = VK_FALSE;
            vk.get_physical_device_surface_support_khr(pd, q, surface, &present_supported);
            if (!present_supported) {
                continue;
            }
        }
        chosen_qf = q;
        break;
    }
    out.queue_family = chosen_qf;

    const bool bindless_ok =
        (f12.shaderSampledImageArrayNonUniformIndexing != 0) &&
        (f12.descriptorBindingSampledImageUpdateAfterBind != 0) &&
        (f12.descriptorBindingPartiallyBound != 0) &&
        (f12.descriptorBindingVariableDescriptorCount != 0) &&
        (f12.runtimeDescriptorArray != 0);

    const bool queue_supports_sparse =
        (chosen_qf != UINT32_MAX) && ((qfs[chosen_qf].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0u);
    const bool sparse_binding_ok = queue_supports_sparse && (f2.features.sparseBinding != 0);
    const bool sparse_residency_2d_ok = sparse_binding_ok && (f2.features.sparseResidencyImage2D != 0);

    s.has_bindless_textures = bindless_ok;
    s.has_fill_mode_non_solid = (f2.features.fillModeNonSolid != 0);
    s.has_texture_compression_bc = (f2.features.textureCompressionBC != 0);
    // AMD RADV GFX10.3 2-CU Raphael/Mendocino iGPUs (PCI 0x13c0/0x164e/0x1506) hit
    // intermittent NGG mesh-shader hardware hangs (GE/PA/SPI lockup, VK_ERROR_DEVICE_LOST)
    // under sustained multi-frame mesh-shader rendering; fall back cleanly to compute-cull
    // + vkCmdDrawIndexedIndirectCount unless explicitly overridden.
    const bool is_radv_gfx103_igpu_mesh_errata =
        (out.props.vendorID == 0x1002u) &&
        (out.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) &&
        (s.driver_id == static_cast<uint32_t>(VK_DRIVER_ID_MESA_RADV)) &&
        (out.props.deviceID == 0x13c0u || out.props.deviceID == 0x164eu || out.props.deviceID == 0x1506u) &&
        !env_flag_enabled("STRATUM_ALLOW_RADV_IGPU_MESH_SHADER");
    out.mesh_shader_errata_disabled = mesh_shader_ok && is_radv_gfx103_igpu_mesh_errata;
    s.has_mesh_shader = mesh_shader_ok && !is_radv_gfx103_igpu_mesh_errata;
    s.has_fragment_stores_and_atomics = (f2.features.fragmentStoresAndAtomics != 0);
    s.has_sparse_binding = sparse_binding_ok;
    s.has_sparse_residency_image2d = sparse_residency_2d_ok;
    s.has_acceleration_structure = accel_struct_ok;
    s.has_ray_query = ray_query_ok;
    s.has_ray_tracing_pipeline = rt_pipeline_ok;
    s.has_timeline_semaphore = (f12.timelineSemaphore != 0);
    s.timestamp_valid_bits = (chosen_qf != UINT32_MAX) ? qfs[chosen_qf].timestampValidBits : 0u;
    s.has_timestamps = (s.timestamp_valid_bits > 0u) && (out.props.limits.timestampPeriod > 0.0f);
    s.has_multi_draw_indirect = (f2.features.multiDrawIndirect != 0);
    s.has_draw_indirect_first_instance = (f2.features.drawIndirectFirstInstance != 0);
    s.has_dynamic_rendering = (f13.dynamicRendering != 0);
    s.has_synchronization2 = (f13.synchronization2 != 0);

    out.has_dyn_sampled_array = (f2.features.shaderSampledImageArrayDynamicIndexing != 0);
    out.has_independent_blend = (f2.features.independentBlend != 0);
    out.has_demote_to_helper = (f13.shaderDemoteToHelperInvocation != 0);
    out.has_maintenance4 = (f13.maintenance4 != 0);

    if (surface != VK_NULL_HANDLE && has_swapchain && vk.get_physical_device_surface_formats_khr) {
        uint32_t sf_count = 0u;
        if (vk.get_physical_device_surface_formats_khr(pd, surface, &sf_count, nullptr) == VK_SUCCESS && sf_count > 0u) {
            std::vector<VkSurfaceFormatKHR> sfs(sf_count);
            if (vk.get_physical_device_surface_formats_khr(pd, surface, &sf_count, sfs.data()) == VK_SUCCESS) {
                for (const VkSurfaceFormatKHR& sf : sfs) {
                    if (sf.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
                        (sf.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                         sf.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
                         sf.format == VK_FORMAT_R16G16B16A16_SFLOAT)) {
                        s.has_hdr10_st2084 = true;
                    }
                    if (sf.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT &&
                        sf.format == VK_FORMAT_R16G16B16A16_SFLOAT) {
                        s.has_scrgb_linear = true;
                    }
                }
            }
        }
    }

    if (!has_vk13) {
        s.meets_minimum_requirements = false;
        s.ineligible_reason = "Vulkan API version < 1.3 (" + s.api_version + ")";
    } else if (surface != VK_NULL_HANDLE && !has_swapchain) {
        s.meets_minimum_requirements = false;
        s.ineligible_reason = "Missing VK_KHR_swapchain extension for surface presentation";
    } else if (!f11.shaderDrawParameters || !f12.drawIndirectCount || !f12.descriptorIndexing ||
               !f12.bufferDeviceAddress || !f13.synchronization2 || !f13.dynamicRendering) {
        s.meets_minimum_requirements = false;
        s.ineligible_reason =
            "Missing required Vulkan 1.3 core features (dynamicRendering/synchronization2/drawIndirectCount/descriptorIndexing/bufferDeviceAddress)";
    } else if (chosen_qf == UINT32_MAX) {
        s.meets_minimum_requirements = false;
        s.ineligible_reason = (surface != VK_NULL_HANDLE)
            ? "No queue family supports graphics + compute + surface present"
            : "No queue family supports graphics + compute";
    } else {
        s.meets_minimum_requirements = true;
    }

    int32_t score = 0;
    switch (out.props.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   score = 10000; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score = 1000; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    score = 100; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            score = 10; break;
        default:                                     score = 1; break;
    }
    if (has_mem_budget) score += 50;
    if (bindless_ok) score += 25;
    if (s.has_mesh_shader) score += 25;
    if (ray_query_ok) score += 25;
    if (rt_pipeline_ok) score += 25;
    out.score = s.meets_minimum_requirements ? score : -1;
    return out;
}

std::string format_available_devices_list(const std::vector<VulkanDeviceSummary>& devices) {
    if (devices.empty()) return "<none>";
    std::string out;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i > 0u) out += "; ";
        const auto& d = devices[i];
        out += std::format("[{}] {} ({}, vendor=0x{:04x}, driver={})",
                           d.index, d.device_name, d.device_type_name, d.vendor_id, d.driver_name);
    }
    return out;
}

} // namespace

VulkanLayerAvailability probe_vulkan_validation_layers() {
    VulkanLayerAvailability avail{};
    VkDispatchTable vk{};
    if (!vk.load_global()) {
        return avail;
    }

    uint32_t layer_count = 0u;
    vk.enumerate_instance_layer_properties(&layer_count, nullptr);
    std::vector<VkLayerProperties> layers(layer_count);
    if (layer_count > 0u) {
        vk.enumerate_instance_layer_properties(&layer_count, layers.data());
    }

    constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
    for (const VkLayerProperties& lp : layers) {
        if (std::string_view(lp.layerName) == kValidationLayer) {
            avail.validation_layer_available = true;
            avail.validation_layer_description = bounded_cstr(lp.description, VK_MAX_DESCRIPTION_SIZE);
            avail.validation_spec_version = lp.specVersion;
            avail.validation_impl_version = lp.implementationVersion;
            break;
        }
    }

    if (avail.validation_layer_available) {
        uint32_t ext_count = 0u;
        vk.enumerate_instance_extension_properties(nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        if (ext_count > 0u) {
            vk.enumerate_instance_extension_properties(nullptr, &ext_count, exts.data());
        }
        uint32_t layer_ext_count = 0u;
        vk.enumerate_instance_extension_properties(kValidationLayer, &layer_ext_count, nullptr);
        std::vector<VkExtensionProperties> layer_exts(layer_ext_count);
        if (layer_ext_count > 0u) {
            vk.enumerate_instance_extension_properties(kValidationLayer, &layer_ext_count, layer_exts.data());
        }
        avail.sync_validation_available =
            has_extension_prop(exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) ||
            has_extension_prop(layer_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
    }

    vk.unload();
    return avail;
}

Result<std::vector<VulkanDeviceSummary>> enumerate_vulkan_devices(VkSurfaceKHR surface) {
    VkContext ctx{};
    VkContextConfig cfg{};
    cfg.app_name = "StratumEnumerate";
    cfg.enable_validation = false;
    cfg.enable_surface = (surface != VK_NULL_HANDLE);
    cfg.enable_pipeline_cache = false;

    if (auto st = ctx.init_instance(cfg); !st) {
        return std::unexpected(st.error());
    }

    const VkDispatchTable& vk = ctx.vk();
    uint32_t phys_count = 0u;
    vk.enumerate_physical_devices(ctx.instance(), &phys_count, nullptr);
    std::vector<VkPhysicalDevice> phys_devs(phys_count);
    if (phys_count > 0u) {
        vk.enumerate_physical_devices(ctx.instance(), &phys_count, phys_devs.data());
    }

    std::vector<VulkanDeviceSummary> out;
    out.reserve(phys_devs.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(phys_devs.size()); ++i) {
        ProbedPhysicalDevice cand = probe_physical_device(
            vk, phys_devs[i], i, surface, ctx.instance_has_swapchain_colorspace());
        out.push_back(std::move(cand.summary));
    }

    ctx.shutdown();
    return out;
}

VulkanDeviceSummary VkContext::device_summary() const {
    return selected_device_summary_;
}

Status VkContext::init_device(VkSurfaceKHR surface) {
    if (!instance_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "init_device called before init_instance"));
    }

    VkDeviceSelection active_selection = config_.device_selection;
    if (active_selection.is_empty()) {
        auto env_sel = parse_vk_device_selection_from_env();
        if (!env_sel) {
            return std::unexpected(env_sel.error());
        }
        active_selection = *env_sel;
    }

    uint32_t phys_count = 0;
    vk_.enumerate_physical_devices(instance_, &phys_count, nullptr);
    if (phys_count == 0) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "No Vulkan physical devices found"));
    }
    std::vector<VkPhysicalDevice> phys_devs(phys_count);
    vk_.enumerate_physical_devices(instance_, &phys_count, phys_devs.data());

    std::vector<ProbedPhysicalDevice> candidates;
    candidates.reserve(phys_devs.size());
    enumerated_devices_.clear();
    enumerated_devices_.reserve(phys_devs.size());
    for (uint32_t i = 0u; i < static_cast<uint32_t>(phys_devs.size()); ++i) {
        ProbedPhysicalDevice c = probe_physical_device(
            vk_, phys_devs[i], i, surface, instance_has_swapchain_colorspace_);
        enumerated_devices_.push_back(c.summary);
        candidates.push_back(std::move(c));
    }

    const ProbedPhysicalDevice* chosen = nullptr;
    if (!active_selection.is_empty()) {
        std::vector<const ProbedPhysicalDevice*> matched;
        for (const ProbedPhysicalDevice& c : candidates) {
            if (matches_vk_device_selection(c.summary, active_selection)) {
                matched.push_back(&c);
            }
        }
        if (matched.empty()) {
            return std::unexpected(make_error(
                ErrorCode::NotFound,
                std::format("No Vulkan GPU matched selector '{}' (available: {})",
                            active_selection.describe(),
                            format_available_devices_list(enumerated_devices_))));
        }
        for (const ProbedPhysicalDevice* c : matched) {
            if (c->summary.meets_minimum_requirements &&
                (!chosen || c->score > chosen->score)) {
                chosen = c;
            }
        }
        if (!chosen) {
            return std::unexpected(make_error(
                ErrorCode::Unsupported,
                std::format("Vulkan GPU matched selector '{}' ({}) does not meet Stratum minimum requirements: {}",
                            active_selection.describe(),
                            matched.front()->summary.device_name,
                            matched.front()->summary.ineligible_reason)));
        }
    } else {
        for (const ProbedPhysicalDevice& c : candidates) {
            if (c.summary.meets_minimum_requirements &&
                (!chosen || c.score > chosen->score)) {
                chosen = &c;
            }
        }
    }

    if (!chosen) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "No Vulkan 1.3 GPU supporting dynamicRendering, synchronization2, and drawIndirectCount found"));
    }

    const ProbedPhysicalDevice& best = *chosen;
    physical_device_ = best.dev;
    selected_device_index_ = best.summary.index;
    device_props_ = best.props;
    vulkan12_props_ = best.vk12_props;
    mesh_shader_props_ = best.mesh_props;
    accel_struct_props_ = best.as_props;
    rt_pipeline_props_ = best.rtp_props;
    dedicated_vram_bytes_ = best.summary.dedicated_vram_bytes;
    timestamp_valid_bits_ = best.summary.timestamp_valid_bits;
    selected_device_summary_ = best.summary;
    graphics_queue_family_ = best.queue_family;
    has_memory_budget_ = best.summary.has_memory_budget;
    has_swapchain_ = (surface != VK_NULL_HANDLE) && best.summary.has_swapchain;
    has_hdr10_st2084_ = best.summary.has_hdr10_st2084;
    has_scrgb_linear_ = best.summary.has_scrgb_linear;
    has_bindless_textures_ = best.summary.has_bindless_textures;
    has_fill_mode_non_solid_ = best.summary.has_fill_mode_non_solid;
    has_independent_blend_ = best.has_independent_blend;
    has_texture_compression_bc_ = best.summary.has_texture_compression_bc;
    has_mesh_shader_ = best.summary.has_mesh_shader;
    mesh_shader_errata_disabled_ = best.mesh_shader_errata_disabled;
    if (mesh_shader_errata_disabled_) {
        core::log_info("RHI",
                       "Disabling VK_EXT_mesh_shader on {} (AMD RADV GFX10.3 iGPU NGG errata); "
                       "using compute+indirect fallback (set STRATUM_ALLOW_RADV_IGPU_MESH_SHADER=1 to override)",
                       device_props_.deviceName);
    }
    has_fragment_stores_and_atomics_ = best.summary.has_fragment_stores_and_atomics;
    has_sparse_binding_ = best.summary.has_sparse_binding;
    has_sparse_residency_image2d_ = best.summary.has_sparse_residency_image2d;
    has_acceleration_structure_ = best.summary.has_acceleration_structure;
    has_ray_query_ = best.summary.has_ray_query;
    has_ray_tracing_pipeline_ = best.summary.has_ray_tracing_pipeline;
    has_timeline_semaphore_ = best.summary.has_timeline_semaphore;
    has_multi_draw_indirect_ = best.summary.has_multi_draw_indirect;
    has_draw_indirect_first_instance_ = best.summary.has_draw_indirect_first_instance;

    if (!has_memory_budget_) {
        core::log_warn("RHI", "VK_EXT_memory_budget absent on {}; using GpuAllocator tracked stats",
                       device_props_.deviceName);
    }

    std::vector<const char*> device_exts;
    if (has_swapchain_) {
        device_exts.push_back("VK_KHR_swapchain");
    }
    if (has_memory_budget_) {
        device_exts.push_back("VK_EXT_memory_budget");
    }
    if (has_mesh_shader_) {
        device_exts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    }
    if (has_acceleration_structure_) {
        device_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        device_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        if (has_ray_query_) {
            device_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        }
        if (has_ray_tracing_pipeline_) {
            device_exts.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        }
    }
    if (best.has_push_descriptor) {
        device_exts.push_back("VK_KHR_push_descriptor");
    }
    if (best.has_buffer_device_address_ext) {
        device_exts.push_back("VK_KHR_buffer_device_address");
    }
    if (best.has_nvx_binary_import) {
        device_exts.push_back("VK_NVX_binary_import");
    }
    if (best.has_nvx_image_view_handle) {
        device_exts.push_back("VK_NVX_image_view_handle");
    }

    const float queue_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = graphics_queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queue_prio;

    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.shaderDrawParameters = VK_TRUE;

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.drawIndirectCount = VK_TRUE;
    en12.descriptorIndexing = VK_TRUE;
    en12.bufferDeviceAddress = VK_TRUE;
    en12.timelineSemaphore = has_timeline_semaphore_ ? VK_TRUE : VK_FALSE;
    if (has_bindless_textures_) {
        en12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        en12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        en12.descriptorBindingPartiallyBound = VK_TRUE;
        en12.descriptorBindingVariableDescriptorCount = VK_TRUE;
        en12.runtimeDescriptorArray = VK_TRUE;
    }
    en11.pNext = &en12;

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.synchronization2 = VK_TRUE;
    en13.dynamicRendering = VK_TRUE;
    en13.shaderDemoteToHelperInvocation = best.has_demote_to_helper ? VK_TRUE : VK_FALSE;
    en13.maintenance4 = best.has_maintenance4 ? VK_TRUE : VK_FALSE;
    en12.pNext = &en13;
    void** en_tail = &en13.pNext;

    VkPhysicalDeviceMeshShaderFeaturesEXT en_mesh{};
    en_mesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    if (has_mesh_shader_) {
        en_mesh.taskShader = VK_TRUE;
        en_mesh.meshShader = VK_TRUE;
        *en_tail = &en_mesh;
        en_tail = &en_mesh.pNext;
    }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as{};
    en_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    if (has_acceleration_structure_) {
        en_as.accelerationStructure = VK_TRUE;
        *en_tail = &en_as;
        en_tail = &en_as.pNext;
    }

    VkPhysicalDeviceRayQueryFeaturesKHR en_rq{};
    en_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    if (has_ray_query_) {
        en_rq.rayQuery = VK_TRUE;
        *en_tail = &en_rq;
        en_tail = &en_rq.pNext;
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR en_rtp{};
    en_rtp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
    if (has_ray_tracing_pipeline_) {
        en_rtp.rayTracingPipeline = VK_TRUE;
        *en_tail = &en_rtp;
        en_tail = &en_rtp.pNext;
    }

    VkPhysicalDeviceFeatures2 en2{};
    en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en2.pNext = &en11;
    en2.features.multiDrawIndirect = has_multi_draw_indirect_ ? VK_TRUE : VK_FALSE;
    en2.features.drawIndirectFirstInstance = has_draw_indirect_first_instance_ ? VK_TRUE : VK_FALSE;
    en2.features.fillModeNonSolid = has_fill_mode_non_solid_ ? VK_TRUE : VK_FALSE;
    en2.features.shaderSampledImageArrayDynamicIndexing = best.has_dyn_sampled_array ? VK_TRUE : VK_FALSE;
    en2.features.independentBlend = has_independent_blend_ ? VK_TRUE : VK_FALSE;
    en2.features.textureCompressionBC = has_texture_compression_bc_ ? VK_TRUE : VK_FALSE;
    en2.features.fragmentStoresAndAtomics = has_fragment_stores_and_atomics_ ? VK_TRUE : VK_FALSE;
    en2.features.sparseBinding = has_sparse_binding_ ? VK_TRUE : VK_FALSE;
    en2.features.sparseResidencyImage2D = has_sparse_residency_image2d_ ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(device_exts.size());
    dci.ppEnabledExtensionNames = device_exts.empty() ? nullptr : device_exts.data();

    const VkResult res = vk_.create_device(physical_device_, &dci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateDevice failed: " + vk_err_str(res)));
    }

    enabled_device_extensions_.clear();
    enabled_device_extensions_.reserve(device_exts.size());
    for (const char* ext : device_exts) {
        enabled_device_extensions_.emplace_back(ext);
    }

    if (auto st = vk_.load_device(device_, has_swapchain_, has_mesh_shader_,
                                  has_acceleration_structure_, has_ray_tracing_pipeline_); !st) {
        return st;
    }
    if (debug_messenger_ != VK_NULL_HANDLE) {
        vk_.load_debug_labels(device_);
    }

    vk_.get_device_queue(device_, graphics_queue_family_, 0, &graphics_queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = graphics_queue_family_;
    if (const VkResult r = vk_.create_command_pool(device_, &cpci, nullptr, &immediate_pool_); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateCommandPool(immediate) failed: " + vk_err_str(r)));
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = immediate_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (const VkResult r = vk_.allocate_command_buffers(device_, &cbai, &immediate_cmd_); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkAllocateCommandBuffers(immediate) failed: " + vk_err_str(r)));
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (const VkResult r = vk_.create_fence(device_, &fci, nullptr, &immediate_fence_); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateFence(immediate) failed: " + vk_err_str(r)));
    }

    allocator_.init(&vk_, physical_device_, device_, has_memory_budget_, true,
                    config_.initial_slab_bytes, config_.slab_bytes);

    // Rank 15 / Rank 9: Persistent VkPipelineCache load, strict STPC validation & quarantine
    pipeline_cache_ = VK_NULL_HANDLE;
    pipeline_cache_stats_ = PipelineCacheStats{};
    pipeline_cache_key_ = PipelineCacheDeviceKey{};
    pipeline_cache_key_.vendor_id = device_props_.vendorID;
    pipeline_cache_key_.device_id = device_props_.deviceID;
    pipeline_cache_key_.driver_version = device_props_.driverVersion;
    pipeline_cache_key_.engine_abi_version = kPipelineCacheEngineAbiVersion;
    std::memcpy(pipeline_cache_key_.pipeline_cache_uuid.data(),
                device_props_.pipelineCacheUUID,
                kPipelineCacheUuidSize);
    pipeline_cache_path_.clear();

    if (config_.enable_pipeline_cache && vk_.create_pipeline_cache) {
        const auto cache_t0 = std::chrono::steady_clock::now();

        const std::filesystem::path cache_dir = !config_.pipeline_cache_dir.empty()
            ? config_.pipeline_cache_dir
            : resolve_default_cache_dir();
        if (!cache_dir.empty()) {
            pipeline_cache_path_ = pipeline_cache_file_path(cache_dir, pipeline_cache_key_);
            pipeline_cache_stats_.cache_path = pipeline_cache_path_.string();
        }

        std::vector<uint8_t> initial_cache_data;
        if (!pipeline_cache_path_.empty()) {
            PipelineCacheLoadResult load_res =
                load_pipeline_cache_file(pipeline_cache_path_, pipeline_cache_key_);
            pipeline_cache_stats_.load_status = load_res.status;
            if (load_res.ok()) {
                initial_cache_data = std::move(load_res.payload);
                pipeline_cache_stats_.warm_loaded = true;
                pipeline_cache_stats_.loaded_bytes = static_cast<uint64_t>(initial_cache_data.size());
            } else if (load_res.status != PipelineCacheValidationStatus::Missing) {
                pipeline_cache_stats_.corrupt_or_mismatched_rebuilt = true;
                core::log_warn("RHI", "Quarantining invalid pipeline cache '{}' ({}): {}",
                               pipeline_cache_path_.string(),
                               to_string(load_res.status),
                               load_res.diagnostic);
                const std::filesystem::path qpath = quarantine_corrupt_cache_file(pipeline_cache_path_);
                if (!qpath.empty()) {
                    pipeline_cache_stats_.quarantined_files += 1u;
                    pipeline_cache_stats_.quarantined_path = qpath.string();
                }
            }
        }

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = initial_cache_data.size();
        pcci.pInitialData = initial_cache_data.empty() ? nullptr : initial_cache_data.data();

        VkResult pcr = vk_.create_pipeline_cache(device_, &pcci, nullptr, &pipeline_cache_);
        if (pcr != VK_SUCCESS && !initial_cache_data.empty()) {
            core::log_warn("RHI", "vkCreatePipelineCache rejected warm data ({}); rebuilding empty cache",
                           vk_err_str(pcr));
            pipeline_cache_stats_.warm_loaded = false;
            pipeline_cache_stats_.loaded_bytes = 0u;
            pipeline_cache_stats_.corrupt_or_mismatched_rebuilt = true;
            pcci.initialDataSize = 0u;
            pcci.pInitialData = nullptr;
            pcr = vk_.create_pipeline_cache(device_, &pcci, nullptr, &pipeline_cache_);
        }
        if (pcr != VK_SUCCESS) {
            core::log_warn("RHI", "vkCreatePipelineCache failed ({}); continuing without cache",
                           vk_err_str(pcr));
            pipeline_cache_ = VK_NULL_HANDLE;
        } else {
            pipeline_cache_stats_.live_bytes = query_pipeline_cache_bytes();
        }
        const auto cache_t1 = std::chrono::steady_clock::now();
        pipeline_cache_stats_.warm_load_ms =
            std::chrono::duration<double, std::milli>(cache_t1 - cache_t0).count();
    }

    core::log_info("RHI", "Initialized Vulkan 1.3 device: {} (timestampPeriod={} ns, mesh_shader={}, frag_stores={}, sparse_2d={}, rt_as={}, ray_query={}, rt_pipe={}, pipeline_cache={})",
                   device_props_.deviceName, device_props_.limits.timestampPeriod,
                   has_mesh_shader_ ? "yes" : "no",
                   has_fragment_stores_and_atomics_ ? "yes" : "no",
                   has_sparse_residency_image2d_ ? "yes" : "no",
                   has_acceleration_structure_ ? "yes" : "no",
                   has_ray_query_ ? "yes" : "no",
                   has_ray_tracing_pipeline_ ? "yes" : "no",
                   pipeline_cache_stats_.warm_loaded ? "warm" : "cold");
    return {};
}

uint64_t VkContext::query_pipeline_cache_bytes() const noexcept {
    if (device_ == VK_NULL_HANDLE || pipeline_cache_ == VK_NULL_HANDLE || !vk_.get_pipeline_cache_data) {
        return 0u;
    }
    size_t sz = 0u;
    const VkResult r = vk_.get_pipeline_cache_data(device_, pipeline_cache_, &sz, nullptr);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        return 0u;
    }
    return static_cast<uint64_t>(sz);
}

void VkContext::refresh_pipeline_cache_live_bytes() noexcept {
    const uint64_t live = query_pipeline_cache_bytes();
    if (live > 0u) {
        pipeline_cache_stats_.live_bytes = live;
    }
}

Status VkContext::flush_pipeline_cache() {
    if (device_ == VK_NULL_HANDLE || pipeline_cache_ == VK_NULL_HANDLE ||
        !config_.enable_pipeline_cache || pipeline_cache_path_.empty() ||
        !vk_.get_pipeline_cache_data) {
        return {};
    }

    std::vector<uint8_t> data;
    for (int attempt = 0; attempt < 3; ++attempt) {
        size_t sz = 0u;
        VkResult r = vk_.get_pipeline_cache_data(device_, pipeline_cache_, &sz, nullptr);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "vkGetPipelineCacheData(size) failed: " + vk_err_str(r)));
        }
        if (sz == 0u) {
            return {};
        }
        data.resize(sz);
        size_t actual_sz = sz;
        r = vk_.get_pipeline_cache_data(device_, pipeline_cache_, &actual_sz, data.data());
        if (r == VK_SUCCESS) {
            data.resize(actual_sz);
            break;
        }
        if (r != VK_INCOMPLETE) {
            return std::unexpected(make_error(ErrorCode::VulkanError,
                                              "vkGetPipelineCacheData(data) failed: " + vk_err_str(r)));
        }
        data.clear();
    }

    if (data.empty()) {
        return {};
    }

    pipeline_cache_stats_.live_bytes = static_cast<uint64_t>(data.size());
    if (auto st = save_pipeline_cache_file(pipeline_cache_path_, pipeline_cache_key_, data); !st) {
        pipeline_cache_stats_.read_only_skipped = true;
        core::log_warn("RHI", "Skipping persistent pipeline cache write to '{}': {}",
                       pipeline_cache_path_.string(), st.error().message);
        return st;
    }

    pipeline_cache_stats_.saved_on_shutdown = true;
    pipeline_cache_stats_.saved_bytes = static_cast<uint64_t>(data.size());
    pipeline_cache_stats_.read_only_skipped = false;
    return {};
}

Status VkContext::init(const VkContextConfig& config) {
    if (auto st = init_instance(config); !st) {
        return st;
    }
    return init_device(VK_NULL_HANDLE);
}

void VkContext::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        if (vk_.device_wait_idle) {
            vk_.device_wait_idle(device_);
        }
        if (pipeline_cache_ != VK_NULL_HANDLE) {
            try {
                (void)flush_pipeline_cache();
            } catch (...) {
                // Shutdown is noexcept; never terminate on filesystem or allocation failure.
            }
            if (vk_.destroy_pipeline_cache) {
                vk_.destroy_pipeline_cache(device_, pipeline_cache_, nullptr);
            }
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        if (immediate_fence_ != VK_NULL_HANDLE && vk_.destroy_fence) {
            vk_.destroy_fence(device_, immediate_fence_, nullptr);
            immediate_fence_ = VK_NULL_HANDLE;
        }
        if (immediate_pool_ != VK_NULL_HANDLE && vk_.destroy_command_pool) {
            vk_.destroy_command_pool(device_, immediate_pool_, nullptr);
            immediate_pool_ = VK_NULL_HANDLE;
            immediate_cmd_ = VK_NULL_HANDLE;
        }
        allocator_.shutdown();
        if (vk_.destroy_device) {
            vk_.destroy_device(device_, nullptr);
        }
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        if (debug_messenger_ != VK_NULL_HANDLE && vk_.destroy_debug_utils_messenger_ext) {
            vk_.destroy_debug_utils_messenger_ext(instance_, debug_messenger_, nullptr);
            debug_messenger_ = VK_NULL_HANDLE;
        }
        if (vk_.destroy_instance) {
            VkDispatchTable::pin_driver_modules_for_sanitizer();
            vk_.destroy_instance(instance_, nullptr);
        }
        instance_ = VK_NULL_HANDLE;
    }
    vk_.unload();
    physical_device_ = VK_NULL_HANDLE;
    graphics_queue_ = VK_NULL_HANDLE;
    graphics_queue_family_ = UINT32_MAX;
    selected_device_index_ = UINT32_MAX;
    dedicated_vram_bytes_ = 0ULL;
    timestamp_valid_bits_ = 0u;
    selected_device_summary_ = VulkanDeviceSummary{};
    enumerated_devices_.clear();
    has_memory_budget_ = false;
    has_swapchain_ = false;
    has_swapchain_colorspace_ = false;
    instance_has_swapchain_colorspace_ = false;
    has_hdr10_st2084_ = false;
    has_scrgb_linear_ = false;
    has_bindless_textures_ = false;
    has_fill_mode_non_solid_ = false;
    has_texture_compression_bc_ = false;
    has_mesh_shader_ = false;
    mesh_shader_errata_disabled_ = false;
    has_fragment_stores_and_atomics_ = false;
    has_sparse_binding_ = false;
    has_sparse_residency_image2d_ = false;
    has_acceleration_structure_ = false;
    has_ray_query_ = false;
    has_ray_tracing_pipeline_ = false;
    has_timeline_semaphore_ = false;
    has_multi_draw_indirect_ = false;
    has_draw_indirect_first_instance_ = false;
    has_independent_blend_ = false;
    validation_layer_available_ = false;
    sync_validation_available_ = false;
    sync_validation_requested_ = false;
    sync_validation_reason_.clear();
    validation_enabled_ = false;
    validation_required_ = false;
    sync_validation_enabled_ = false;
    best_practices_enabled_ = false;
    gpu_assisted_enabled_ = false;
    enabled_device_extensions_.clear();
    device_props_ = {};
    vulkan12_props_ = {};
    mesh_shader_props_ = {};
    accel_struct_props_ = {};
    rt_pipeline_props_ = {};
}

bool VkContext::has_device_extension(std::string_view name) const noexcept {
    for (const std::string& ext : enabled_device_extensions_) {
        if (ext == name) {
            return true;
        }
    }
    return false;
}

Result<GpuBuffer> VkContext::create_buffer(VkDeviceSize size,
                                           VkBufferUsageFlags usage,
                                           VkMemoryPropertyFlags required_mem_flags,
                                           VkMemoryPropertyFlags preferred_mem_flags,
                                           core::GpuMemoryCategory category) {
    return create_buffer_aligned(size, usage, required_mem_flags, preferred_mem_flags, 16ULL, category);
}

Result<GpuBuffer> VkContext::create_buffer_aligned(VkDeviceSize size,
                                                   VkBufferUsageFlags usage,
                                                   VkMemoryPropertyFlags required_mem_flags,
                                                   VkMemoryPropertyFlags preferred_mem_flags,
                                                   VkDeviceSize min_alignment,
                                                   core::GpuMemoryCategory category) {
    if (!device_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkContext not initialized"));
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<VkDeviceSize>(size, 16ULL);
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buffer = VK_NULL_HANDLE;
    const VkResult res = vk_.create_buffer(device_, &bci, nullptr, &buffer);
    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateBuffer failed: " + vk_err_str(res)));
    }

    VkMemoryRequirements reqs{};
    vk_.get_buffer_memory_requirements(device_, buffer, &reqs);
    reqs.alignment = std::max<VkDeviceSize>(reqs.alignment, std::max<VkDeviceSize>(min_alignment, 16ULL));

    core::GpuMemoryCategory inferred = category;
    if (inferred == core::GpuMemoryCategory::Count &&
        allocator_.active_default_category() == core::GpuMemoryCategory::Count) {
        if ((usage & (VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                      VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR)) != 0u) {
            inferred = core::GpuMemoryCategory::RayTracing;
        } else if ((usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) != 0u) {
            inferred = core::GpuMemoryCategory::Meshes;
        } else if ((required_mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u &&
                   (usage & (VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0u &&
                   (usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) == 0u) {
            inferred = core::GpuMemoryCategory::Staging;
        } else if ((usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) != 0u) {
            inferred = core::GpuMemoryCategory::Lighting;
        } else {
            inferred = core::GpuMemoryCategory::RenderGraph;
        }
    }

    auto alloc_res = allocator_.alloc(reqs, required_mem_flags, preferred_mem_flags, false, inferred);
    if (!alloc_res) {
        vk_.destroy_buffer(device_, buffer, nullptr);
        return std::unexpected(alloc_res.error());
    }

    const VkResult bind_res = vk_.bind_buffer_memory(device_, buffer, alloc_res->memory, alloc_res->offset);
    if (bind_res != VK_SUCCESS) {
        allocator_.free(*alloc_res);
        vk_.destroy_buffer(device_, buffer, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkBindBufferMemory failed: " + vk_err_str(bind_res)));
    }

    GpuBuffer out{};
    out.buffer = buffer;
    out.alloc = *alloc_res;
    out.size = bci.size;
    out.usage = usage;
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0 && vk_.get_buffer_device_address) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = buffer;
        out.device_address = vk_.get_buffer_device_address(device_, &bdai);
    }
    return out;
}

void VkContext::destroy_buffer(GpuBuffer& buf) noexcept {
    if (!device_ || buf.buffer == VK_NULL_HANDLE) {
        buf = GpuBuffer{};
        return;
    }
    if (vk_.destroy_buffer) {
        vk_.destroy_buffer(device_, buf.buffer, nullptr);
    }
    allocator_.free(buf.alloc);
    buf = GpuBuffer{};
}

Result<GpuImage> VkContext::create_image(uint32_t width,
                                         uint32_t height,
                                         VkFormat format,
                                         VkImageUsageFlags usage,
                                         VkImageAspectFlags aspect,
                                         VkMemoryPropertyFlags mem_flags,
                                         core::GpuMemoryCategory category) {
    return create_image_ex(width, height, 1, 1, format, usage, aspect, VK_IMAGE_VIEW_TYPE_2D, mem_flags, 1, 0, category);
}

Result<GpuImage> VkContext::create_image_ex(uint32_t width,
                                            uint32_t height,
                                            uint32_t depth,
                                            uint32_t mip_levels,
                                            VkFormat format,
                                            VkImageUsageFlags usage,
                                            VkImageAspectFlags aspect,
                                            VkImageViewType view_type,
                                            VkMemoryPropertyFlags mem_flags,
                                            uint32_t array_layers,
                                            VkImageCreateFlags create_flags,
                                            core::GpuMemoryCategory category) {
    if (!device_ || width == 0 || height == 0 || depth == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid create_image_ex arguments"));
    }

    const uint32_t mips = std::max<uint32_t>(mip_levels, 1u);
    const uint32_t layers = std::max<uint32_t>(array_layers, 1u);
    const VkImageType img_type = (view_type == VK_IMAGE_VIEW_TYPE_3D || depth > 1)
        ? VK_IMAGE_TYPE_3D
        : VK_IMAGE_TYPE_2D;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = create_flags;
    ici.imageType = img_type;
    ici.format = format;
    ici.extent = VkExtent3D{width, height, depth};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage image = VK_NULL_HANDLE;
    if (const VkResult r = vk_.create_image(device_, &ici, nullptr, &image); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateImage failed: " + vk_err_str(r)));
    }

    VkMemoryRequirements reqs{};
    vk_.get_image_memory_requirements(device_, image, &reqs);

    core::GpuMemoryCategory inferred = category;
    if (inferred == core::GpuMemoryCategory::Count &&
        allocator_.active_default_category() == core::GpuMemoryCategory::Count) {
        if ((usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT)) != 0u) {
            inferred = core::GpuMemoryCategory::RenderGraph;
        } else {
            inferred = core::GpuMemoryCategory::Textures;
        }
    }

    auto alloc_res = allocator_.alloc(reqs, mem_flags, mem_flags, /*is_optimal_image=*/true, inferred);
    if (!alloc_res) {
        vk_.destroy_image(device_, image, nullptr);
        return std::unexpected(alloc_res.error());
    }

    if (const VkResult r = vk_.bind_image_memory(device_, image, alloc_res->memory, alloc_res->offset); r != VK_SUCCESS) {
        allocator_.free(*alloc_res);
        vk_.destroy_image(device_, image, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkBindImageMemory failed: " + vk_err_str(r)));
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = image;
    ivci.viewType = view_type;
    ivci.format = format;
    ivci.components = VkComponentMapping{
        VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY,
        VK_COMPONENT_SWIZZLE_IDENTITY
    };
    ivci.subresourceRange = VkImageSubresourceRange{aspect, 0, mips, 0, layers};

    VkImageView view = VK_NULL_HANDLE;
    if (const VkResult r = vk_.create_image_view(device_, &ivci, nullptr, &view); r != VK_SUCCESS) {
        allocator_.free(*alloc_res);
        vk_.destroy_image(device_, image, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkCreateImageView failed: " + vk_err_str(r)));
    }

    GpuImage out{};
    out.image = image;
    out.view = view;
    out.alloc = *alloc_res;
    out.width = width;
    out.height = height;
    out.depth = depth;
    out.mip_levels = mips;
    out.array_layers = layers;
    out.format = format;
    out.aspect = aspect;
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return out;
}

Status VkContext::upload_image_data(GpuImage& dst_image,
                                    const void* pixel_data,
                                    size_t byte_size,
                                    bool generate_mipmaps) {
    if (!device_ || !dst_image.is_valid() || !pixel_data || byte_size == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid upload_image_data arguments"));
    }

    auto staging_res = create_buffer(
        byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) {
        return std::unexpected(staging_res.error());
    }
    GpuBuffer staging = *staging_res;
    std::memcpy(staging.alloc.mapped, pixel_data, byte_size);

    const bool do_mips = generate_mipmaps && dst_image.mip_levels > 1 && dst_image.depth == 1;
    const VkImageLayout old_layout = dst_image.layout;

    Status st = immediate_submit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_dst.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        to_dst.srcAccessMask = VK_ACCESS_2_NONE;
        to_dst.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        to_dst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = old_layout;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = dst_image.image;
        to_dst.subresourceRange = VkImageSubresourceRange{dst_image.aspect, 0, dst_image.mip_levels, 0, 1};

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &to_dst;
        vk_.cmd_pipeline_barrier2(cmd, &dep);

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource = VkImageSubresourceLayers{dst_image.aspect, 0, 0, 1};
        region.imageOffset = VkOffset3D{0, 0, 0};
        region.imageExtent = VkExtent3D{dst_image.width, dst_image.height, dst_image.depth};
        vk_.cmd_copy_buffer_to_image(cmd, staging.buffer, dst_image.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        if (do_mips) {
            int32_t mip_w = static_cast<int32_t>(dst_image.width);
            int32_t mip_h = static_cast<int32_t>(dst_image.height);

            for (uint32_t i = 1; i < dst_image.mip_levels; ++i) {
                VkImageMemoryBarrier2 src_bar{};
                src_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                src_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                src_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                src_bar.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                src_bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                src_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                src_bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                src_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                src_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                src_bar.image = dst_image.image;
                src_bar.subresourceRange = VkImageSubresourceRange{dst_image.aspect, i - 1, 1, 0, 1};

                VkDependencyInfo dep_src{};
                dep_src.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep_src.imageMemoryBarrierCount = 1;
                dep_src.pImageMemoryBarriers = &src_bar;
                vk_.cmd_pipeline_barrier2(cmd, &dep_src);

                const int32_t next_w = std::max<int32_t>(1, mip_w / 2);
                const int32_t next_h = std::max<int32_t>(1, mip_h / 2);

                VkImageBlit blit{};
                blit.srcSubresource = VkImageSubresourceLayers{dst_image.aspect, i - 1, 0, 1};
                blit.srcOffsets[0] = VkOffset3D{0, 0, 0};
                blit.srcOffsets[1] = VkOffset3D{mip_w, mip_h, 1};
                blit.dstSubresource = VkImageSubresourceLayers{dst_image.aspect, i, 0, 1};
                blit.dstOffsets[0] = VkOffset3D{0, 0, 0};
                blit.dstOffsets[1] = VkOffset3D{next_w, next_h, 1};

                vk_.cmd_blit_image(cmd,
                                  dst_image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  dst_image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  1, &blit, VK_FILTER_LINEAR);

                VkImageMemoryBarrier2 done_bar{};
                done_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                done_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                done_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                done_bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                done_bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                done_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                done_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                done_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                done_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                done_bar.image = dst_image.image;
                done_bar.subresourceRange = VkImageSubresourceRange{dst_image.aspect, i - 1, 1, 0, 1};

                VkDependencyInfo dep_done{};
                dep_done.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dep_done.imageMemoryBarrierCount = 1;
                dep_done.pImageMemoryBarriers = &done_bar;
                vk_.cmd_pipeline_barrier2(cmd, &dep_done);

                mip_w = next_w;
                mip_h = next_h;
            }

            VkImageMemoryBarrier2 last_bar{};
            last_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            last_bar.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            last_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            last_bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            last_bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            last_bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            last_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            last_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            last_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            last_bar.image = dst_image.image;
            last_bar.subresourceRange = VkImageSubresourceRange{dst_image.aspect, dst_image.mip_levels - 1, 1, 0, 1};

            VkDependencyInfo dep_last{};
            dep_last.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_last.imageMemoryBarrierCount = 1;
            dep_last.pImageMemoryBarriers = &last_bar;
            vk_.cmd_pipeline_barrier2(cmd, &dep_last);
        } else {
            VkImageMemoryBarrier2 to_ro{};
            to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            to_ro.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            to_ro.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            to_ro.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_ro.image = dst_image.image;
            to_ro.subresourceRange = VkImageSubresourceRange{dst_image.aspect, 0, dst_image.mip_levels, 0, 1};

            VkDependencyInfo dep_ro{};
            dep_ro.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep_ro.imageMemoryBarrierCount = 1;
            dep_ro.pImageMemoryBarriers = &to_ro;
            vk_.cmd_pipeline_barrier2(cmd, &dep_ro);
        }
    });

    destroy_buffer(staging);
    if (st) {
        dst_image.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    return st;
}

Status VkContext::upload_image_mips(GpuImage& dst_image,
                                    const void* data,
                                    size_t total_byte_size,
                                    std::span<const ImageMipCopy> mips) {
    if (!device_ || !dst_image.is_valid() || !data || total_byte_size == 0 || mips.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid upload_image_mips arguments"));
    }

    for (const ImageMipCopy& m : mips) {
        if (m.mip_level >= dst_image.mip_levels || m.width == 0 || m.height == 0 ||
            m.data_size == 0 || m.data_offset + m.data_size > total_byte_size) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Out-of-bounds ImageMipCopy descriptor"));
        }
    }

    auto staging_res = create_buffer(
        total_byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!staging_res) {
        return std::unexpected(staging_res.error());
    }
    GpuBuffer staging = *staging_res;
    std::memcpy(staging.alloc.mapped, data, total_byte_size);

    std::vector<VkBufferImageCopy> regions;
    regions.reserve(mips.size());
    for (const ImageMipCopy& m : mips) {
        VkBufferImageCopy r{};
        r.bufferOffset = static_cast<VkDeviceSize>(m.data_offset);
        r.bufferRowLength = 0;
        r.bufferImageHeight = 0;
        r.imageSubresource = VkImageSubresourceLayers{dst_image.aspect, m.mip_level, 0, 1};
        r.imageOffset = VkOffset3D{0, 0, 0};
        r.imageExtent = VkExtent3D{m.width, m.height, 1u};
        regions.push_back(r);
    }

    const VkImageLayout old_layout = dst_image.layout;
    Status st = immediate_submit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_dst.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        to_dst.srcAccessMask = VK_ACCESS_2_NONE;
        to_dst.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        to_dst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = old_layout;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = dst_image.image;
        to_dst.subresourceRange = VkImageSubresourceRange{dst_image.aspect, 0, dst_image.mip_levels, 0, 1};

        VkDependencyInfo dep1{};
        dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep1.imageMemoryBarrierCount = 1;
        dep1.pImageMemoryBarriers = &to_dst;
        vk_.cmd_pipeline_barrier2(cmd, &dep1);

        vk_.cmd_copy_buffer_to_image(cmd,
                                    staging.buffer,
                                    dst_image.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    static_cast<uint32_t>(regions.size()),
                                    regions.data());

        VkImageMemoryBarrier2 to_ro{};
        to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        to_ro.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        to_ro.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        to_ro.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        to_ro.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_ro.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_ro.image = dst_image.image;
        to_ro.subresourceRange = VkImageSubresourceRange{dst_image.aspect, 0, dst_image.mip_levels, 0, 1};

        VkDependencyInfo dep2{};
        dep2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep2.imageMemoryBarrierCount = 1;
        dep2.pImageMemoryBarriers = &to_ro;
        vk_.cmd_pipeline_barrier2(cmd, &dep2);
    });

    destroy_buffer(staging);
    if (st) {
        dst_image.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    return st;
}

void VkContext::destroy_image(GpuImage& img) noexcept {
    if (!device_) {
        img = GpuImage{};
        return;
    }
    if (img.view != VK_NULL_HANDLE && vk_.destroy_image_view) {
        vk_.destroy_image_view(device_, img.view, nullptr);
    }
    if (img.image != VK_NULL_HANDLE && vk_.destroy_image) {
        vk_.destroy_image(device_, img.image, nullptr);
    }
    allocator_.free(img.alloc);
    img = GpuImage{};
}

Status VkContext::immediate_submit(const std::function<void(VkCommandBuffer)>& fn) {
    if (!device_ || !immediate_pool_ || !immediate_cmd_ || !immediate_fence_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "VkContext not initialized"));
    }

    vk_.reset_fences(device_, 1, &immediate_fence_);
    vk_.reset_command_pool(device_, immediate_pool_, 0);

    VkCommandBuffer cmd = immediate_cmd_;

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_.begin_command_buffer(cmd, &cbbi);

    fn(cmd);

    vk_.end_command_buffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    if (const VkResult r = vk_.queue_submit(graphics_queue_, 1, &si, immediate_fence_); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkQueueSubmit(immediate) failed: " + vk_err_str(r)));
    }

    if (const VkResult r = vk_.wait_for_fences(device_, 1, &immediate_fence_, VK_TRUE, UINT64_MAX); r != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError,
                                          "vkWaitForFences(immediate) failed: " + vk_err_str(r)));
    }

    return {};
}

} // namespace stratum::rhi
