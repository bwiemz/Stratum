#include "stratum/core/memory.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace stratum {
namespace {

struct AtomicTagCounters {
    std::atomic<uint64_t> current_bytes{0};
    std::atomic<uint64_t> peak_bytes{0};
    std::atomic<uint64_t> total_allocs{0};
    std::atomic<uint64_t> total_frees{0};
};

constexpr size_t kTagCount = static_cast<size_t>(MemoryTag::Count);
AtomicTagCounters g_tag_counters[kTagCount];
std::atomic<uint64_t> g_total_live_bytes{0};
std::atomic<uint64_t> g_total_peak_bytes{0};

void update_max(std::atomic<uint64_t>& target, uint64_t value) noexcept {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (value > cur &&
           !target.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}

size_t sanitize_align(size_t align, size_t min_align = 1) noexcept {
    const size_t clamped = std::max(align, min_align);
    return std::bit_ceil(clamped);
}

} // namespace

void MemoryTracker::record_alloc(MemoryTag tag, size_t bytes) noexcept {
    const size_t idx = static_cast<size_t>(tag);
    if (idx >= kTagCount) {
        return;
    }

    auto& tc = g_tag_counters[idx];
    tc.total_allocs.fetch_add(1, std::memory_order_relaxed);
    const uint64_t tag_live =
        tc.current_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    update_max(tc.peak_bytes, tag_live);

    const uint64_t total_live =
        g_total_live_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    update_max(g_total_peak_bytes, total_live);
}

void MemoryTracker::record_free(MemoryTag tag, size_t bytes) noexcept {
    const size_t idx = static_cast<size_t>(tag);
    if (idx >= kTagCount) {
        return;
    }

    auto& tc = g_tag_counters[idx];
    tc.total_frees.fetch_add(1, std::memory_order_relaxed);
    tc.current_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    g_total_live_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

TagStats MemoryTracker::stats(MemoryTag tag) noexcept {
    const size_t idx = static_cast<size_t>(tag);
    if (idx >= kTagCount) {
        return TagStats{};
    }
    const auto& tc = g_tag_counters[idx];
    return TagStats{
        .current_bytes = tc.current_bytes.load(std::memory_order_relaxed),
        .peak_bytes = tc.peak_bytes.load(std::memory_order_relaxed),
        .total_allocs = tc.total_allocs.load(std::memory_order_relaxed),
        .total_frees = tc.total_frees.load(std::memory_order_relaxed),
    };
}

uint64_t MemoryTracker::total_live_bytes() noexcept {
    return g_total_live_bytes.load(std::memory_order_relaxed);
}

uint64_t MemoryTracker::total_peak_bytes() noexcept {
    return g_total_peak_bytes.load(std::memory_order_relaxed);
}

void MemoryTracker::reset_peaks() noexcept {
    for (auto& tc : g_tag_counters) {
        tc.peak_bytes.store(tc.current_bytes.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);
    }
    g_total_peak_bytes.store(g_total_live_bytes.load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
}

void* tracked_alloc(size_t size, size_t align, MemoryTag tag) {
    const size_t actual_align = sanitize_align(align, sizeof(void*));
    const size_t alloc_bytes = std::max<size_t>(size, 1);
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = ::_aligned_malloc(alloc_bytes, actual_align);
    if (!ptr) {
        throw std::bad_alloc();
    }
#else
    if (posix_memalign(&ptr, actual_align, alloc_bytes) != 0 || !ptr) {
        throw std::bad_alloc();
    }
#endif
    MemoryTracker::record_alloc(tag, size);
    return ptr;
}

void tracked_free(void* ptr, size_t size, MemoryTag tag) noexcept {
    if (!ptr) {
        return;
    }
    MemoryTracker::record_free(tag, size);
#if defined(_WIN32)
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// --- ArenaAllocator ---

ArenaAllocator::ArenaAllocator(size_t block_size, MemoryTag tag)
    : block_size_(std::max<size_t>(block_size, 4096)), tag_(tag) {}

ArenaAllocator::~ArenaAllocator() {
    release_all();
}

ArenaAllocator::ArenaAllocator(ArenaAllocator&& other) noexcept
    : blocks_(std::move(other.blocks_)),
      block_size_(other.block_size_),
      current_block_(other.current_block_),
      tag_(other.tag_) {
    other.current_block_ = 0;
}

ArenaAllocator& ArenaAllocator::operator=(ArenaAllocator&& other) noexcept {
    if (this != &other) {
        release_all();
        blocks_ = std::move(other.blocks_);
        block_size_ = other.block_size_;
        current_block_ = other.current_block_;
        tag_ = other.tag_;
        other.current_block_ = 0;
    }
    return *this;
}

void ArenaAllocator::release_all() noexcept {
    for (const Block& b : blocks_) {
        tracked_free(b.data, b.size, tag_);
    }
    blocks_.clear();
    current_block_ = 0;
}

void ArenaAllocator::allocate_block(size_t min_size) {
    const size_t cap = align_up(std::max(block_size_, min_size), 4096);
    auto* data = static_cast<uint8_t*>(tracked_alloc(cap, 4096, tag_));
    blocks_.push_back(Block{data, cap, 0});
}

void* ArenaAllocator::alloc(size_t size, size_t align) {
    const size_t actual_align = sanitize_align(align, 1);
    if (blocks_.empty()) {
        allocate_block(size + actual_align);
        current_block_ = 0;
    }

    while (true) {
        Block& blk = blocks_[current_block_];
        const size_t aligned = align_up(blk.used, actual_align);
        if (aligned + size <= blk.size) {
            blk.used = aligned + size;
            return blk.data + aligned;
        }
        if (current_block_ + 1 < blocks_.size()) {
            ++current_block_;
            blocks_[current_block_].used = 0;
        } else {
            allocate_block(size + actual_align);
            current_block_ = blocks_.size() - 1;
        }
    }
}

size_t ArenaAllocator::mark() const noexcept {
    if (blocks_.empty()) {
        return 0;
    }
    return (current_block_ << 40) | blocks_[current_block_].used;
}

void ArenaAllocator::rewind(size_t m) noexcept {
    if (blocks_.empty()) {
        return;
    }
    const size_t target_block = m >> 40;
    const size_t target_used = m & ((size_t(1) << 40) - 1);
    if (target_block >= blocks_.size()) {
        return;
    }
    current_block_ = target_block;
    blocks_[target_block].used = std::min(target_used, blocks_[target_block].size);
    for (size_t i = target_block + 1; i < blocks_.size(); ++i) {
        blocks_[i].used = 0;
    }
}

void ArenaAllocator::reset() noexcept {
    current_block_ = 0;
    for (Block& b : blocks_) {
        b.used = 0;
    }
}

size_t ArenaAllocator::total_allocated() const noexcept {
    size_t total = 0;
    for (const Block& b : blocks_) {
        total += b.size;
    }
    return total;
}

size_t ArenaAllocator::total_used() const noexcept {
    if (blocks_.empty()) {
        return 0;
    }
    size_t total = 0;
    for (size_t i = 0; i <= current_block_ && i < blocks_.size(); ++i) {
        total += blocks_[i].used;
    }
    return total;
}

// --- LinearFrameAllocator ---

LinearFrameAllocator::LinearFrameAllocator(size_t capacity_per_buffer,
                                           uint32_t buffer_count,
                                           MemoryTag tag)
    : capacity_per_buffer_(std::max<size_t>(capacity_per_buffer, 64)),
      current_(0),
      tag_(tag) {
    const uint32_t count = std::max<uint32_t>(buffer_count, 1);
    buffers_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto* data = static_cast<uint8_t*>(tracked_alloc(capacity_per_buffer_, 64, tag_));
        buffers_.push_back(Buffer{data, 0});
    }
}

LinearFrameAllocator::~LinearFrameAllocator() {
    release_all();
}

LinearFrameAllocator::LinearFrameAllocator(LinearFrameAllocator&& other) noexcept
    : buffers_(std::move(other.buffers_)),
      capacity_per_buffer_(other.capacity_per_buffer_),
      current_(other.current_),
      tag_(other.tag_) {
    other.capacity_per_buffer_ = 0;
    other.current_ = 0;
}

LinearFrameAllocator& LinearFrameAllocator::operator=(LinearFrameAllocator&& other) noexcept {
    if (this != &other) {
        release_all();
        buffers_ = std::move(other.buffers_);
        capacity_per_buffer_ = other.capacity_per_buffer_;
        current_ = other.current_;
        tag_ = other.tag_;
        other.capacity_per_buffer_ = 0;
        other.current_ = 0;
    }
    return *this;
}

void LinearFrameAllocator::release_all() noexcept {
    for (const Buffer& b : buffers_) {
        tracked_free(b.data, capacity_per_buffer_, tag_);
    }
    buffers_.clear();
}

void* LinearFrameAllocator::alloc(size_t size, size_t align) noexcept {
    if (buffers_.empty()) {
        return nullptr;
    }
    const size_t actual_align = sanitize_align(align, 1);
    Buffer& buf = buffers_[current_];
    const size_t aligned = align_up(buf.used, actual_align);
    if (aligned + size > capacity_per_buffer_) {
        return nullptr;
    }
    buf.used = aligned + size;
    return buf.data + aligned;
}

void LinearFrameAllocator::reset() noexcept {
    if (buffers_.empty()) {
        return;
    }
    current_ = (current_ + 1u) % static_cast<uint32_t>(buffers_.size());
    buffers_[current_].used = 0;
}

size_t LinearFrameAllocator::used() const noexcept {
    return buffers_.empty() ? 0 : buffers_[current_].used;
}

// --- FixedPoolAllocator ---

FixedPoolAllocator::FixedPoolAllocator(size_t slot_size,
                                           size_t alignment,
                                           size_t slots_per_slab,
                                           MemoryTag tag)
    : alignment_(sanitize_align(alignment, 8)),
      slots_per_slab_(std::max<size_t>(slots_per_slab, 1)),
      tag_(tag) {
    slot_size_ = align_up(std::max(slot_size, sizeof(void*)), alignment_);
}

FixedPoolAllocator::~FixedPoolAllocator() {
    release_all();
}

FixedPoolAllocator::FixedPoolAllocator(FixedPoolAllocator&& other) noexcept
    : slabs_(std::move(other.slabs_)),
      free_head_(other.free_head_),
      slot_size_(other.slot_size_),
      alignment_(other.alignment_),
      slots_per_slab_(other.slots_per_slab_),
      live_count_(other.live_count_),
      capacity_(other.capacity_),
      tag_(other.tag_) {
    other.free_head_ = nullptr;
    other.live_count_ = 0;
    other.capacity_ = 0;
}

FixedPoolAllocator& FixedPoolAllocator::operator=(FixedPoolAllocator&& other) noexcept {
    if (this != &other) {
        release_all();
        slabs_ = std::move(other.slabs_);
        free_head_ = other.free_head_;
        slot_size_ = other.slot_size_;
        alignment_ = other.alignment_;
        slots_per_slab_ = other.slots_per_slab_;
        live_count_ = other.live_count_;
        capacity_ = other.capacity_;
        tag_ = other.tag_;
        other.free_head_ = nullptr;
        other.live_count_ = 0;
        other.capacity_ = 0;
    }
    return *this;
}

void FixedPoolAllocator::release_all() noexcept {
    for (const Slab& s : slabs_) {
        tracked_free(s.data, s.bytes, tag_);
    }
    slabs_.clear();
    free_head_ = nullptr;
    live_count_ = 0;
    capacity_ = 0;
}

void FixedPoolAllocator::expand() {
    const size_t slab_bytes = slots_per_slab_ * slot_size_;
    auto* data = static_cast<uint8_t*>(tracked_alloc(slab_bytes, alignment_, tag_));
    slabs_.push_back(Slab{data, slab_bytes});

    // Thread slots into freelist in forward order
    for (size_t i = slots_per_slab_; i > 0; --i) {
        void* slot = data + (i - 1) * slot_size_;
        std::memcpy(slot, &free_head_, sizeof(void*));
        free_head_ = slot;
    }
    capacity_ += slots_per_slab_;
}

void* FixedPoolAllocator::alloc() {
    if (!free_head_) {
        expand();
    }
    void* slot = free_head_;
    std::memcpy(&free_head_, slot, sizeof(void*));
    ++live_count_;
    return slot;
}

void FixedPoolAllocator::free(void* ptr) noexcept {
    if (!ptr) {
        return;
    }
    std::memcpy(ptr, &free_head_, sizeof(void*));
    free_head_ = ptr;
    --live_count_;
}

} // namespace stratum
