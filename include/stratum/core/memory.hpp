#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace stratum {

enum class MemoryTag : uint8_t {
    Core = 0,
    ECS,
    Render,
    Physics,
    Assets,
    Scene,
    Temp,
    Animation,
    Editor,
    Audio,
    Scripting,
    Network,
    UI,
    Navigation,
    Particles,
    Terrain,
    AI,
    Plugin,
    Count
};

struct TagStats {
    uint64_t current_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t total_allocs = 0;
    uint64_t total_frees = 0;
};

class MemoryTracker {
public:
    static void record_alloc(MemoryTag tag, size_t bytes) noexcept;
    static void record_free(MemoryTag tag, size_t bytes) noexcept;
    [[nodiscard]] static TagStats stats(MemoryTag tag) noexcept;
    [[nodiscard]] static uint64_t total_live_bytes() noexcept;
    [[nodiscard]] static uint64_t total_peak_bytes() noexcept;
    static void reset_peaks() noexcept;
    [[nodiscard]] static constexpr const char* tag_name(MemoryTag tag) noexcept {
        switch (tag) {
            case MemoryTag::Core:       return "Core";
            case MemoryTag::ECS:        return "ECS";
            case MemoryTag::Render:     return "Render";
            case MemoryTag::Physics:    return "Physics";
            case MemoryTag::Assets:     return "Assets";
            case MemoryTag::Scene:      return "Scene";
            case MemoryTag::Temp:       return "Temp";
            case MemoryTag::Animation:  return "Animation";
            case MemoryTag::Editor:     return "Editor";
            case MemoryTag::Audio:      return "Audio";
            case MemoryTag::Scripting:  return "Scripting";
            case MemoryTag::Network:    return "Network";
            case MemoryTag::UI:         return "UI";
            case MemoryTag::Navigation: return "Navigation";
            case MemoryTag::Particles:  return "Particles";
            case MemoryTag::Terrain:    return "Terrain";
            case MemoryTag::AI:         return "AI";
            case MemoryTag::Plugin:     return "Plugin";
            case MemoryTag::Count:      return "Unknown";
        }
        return "Unknown";
    }
};

[[nodiscard]] void* tracked_alloc(size_t size, size_t align, MemoryTag tag);
void tracked_free(void* ptr, size_t size, MemoryTag tag) noexcept;

[[nodiscard]] constexpr size_t align_up(size_t value, size_t alignment) noexcept {
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

class ArenaAllocator {
public:
    explicit ArenaAllocator(size_t block_size = 64 * 1024, MemoryTag tag = MemoryTag::Core);
    ~ArenaAllocator();

    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;
    ArenaAllocator(ArenaAllocator&& other) noexcept;
    ArenaAllocator& operator=(ArenaAllocator&& other) noexcept;

    [[nodiscard]] void* alloc(size_t size, size_t align = 16);

    template <typename T, typename... Args>
    [[nodiscard]] T* emplace(Args&&... args) {
        void* mem = alloc(sizeof(T), alignof(T));
        return std::construct_at(static_cast<T*>(mem), std::forward<Args>(args)...);
    }

    [[nodiscard]] size_t mark() const noexcept;
    void rewind(size_t m) noexcept;
    void reset() noexcept;

    [[nodiscard]] size_t total_allocated() const noexcept;
    [[nodiscard]] size_t total_used() const noexcept;

private:
    struct Block {
        uint8_t* data = nullptr;
        size_t size = 0;
        size_t used = 0;
    };

    void allocate_block(size_t min_size);
    void release_all() noexcept;

    std::vector<Block> blocks_;
    size_t block_size_ = 64 * 1024;
    size_t current_block_ = 0;
    MemoryTag tag_ = MemoryTag::Core;
};

class LinearFrameAllocator {
public:
    explicit LinearFrameAllocator(size_t capacity_per_buffer = 1024 * 1024,
                                  uint32_t buffer_count = 3,
                                  MemoryTag tag = MemoryTag::Temp);
    ~LinearFrameAllocator();

    LinearFrameAllocator(const LinearFrameAllocator&) = delete;
    LinearFrameAllocator& operator=(const LinearFrameAllocator&) = delete;
    LinearFrameAllocator(LinearFrameAllocator&& other) noexcept;
    LinearFrameAllocator& operator=(LinearFrameAllocator&& other) noexcept;

    [[nodiscard]] void* alloc(size_t size, size_t align = 16) noexcept;

    template <typename T, typename... Args>
    [[nodiscard]] T* emplace(Args&&... args) {
        void* mem = alloc(sizeof(T), alignof(T));
        if (!mem) {
            return nullptr;
        }
        return std::construct_at(static_cast<T*>(mem), std::forward<Args>(args)...);
    }

    void reset() noexcept;

    [[nodiscard]] size_t used() const noexcept;
    [[nodiscard]] size_t capacity() const noexcept { return capacity_per_buffer_; }
    [[nodiscard]] uint32_t buffer_count() const noexcept { return static_cast<uint32_t>(buffers_.size()); }
    [[nodiscard]] uint32_t current_buffer_index() const noexcept { return current_; }

private:
    struct Buffer {
        uint8_t* data = nullptr;
        size_t used = 0;
    };

    void release_all() noexcept;

    std::vector<Buffer> buffers_;
    size_t capacity_per_buffer_ = 0;
    uint32_t current_ = 0;
    MemoryTag tag_ = MemoryTag::Temp;
};

class FixedPoolAllocator {
public:
    explicit FixedPoolAllocator(size_t slot_size,
                                  size_t alignment = 16,
                                  size_t slots_per_slab = 256,
                                  MemoryTag tag = MemoryTag::Core);
    ~FixedPoolAllocator();

    FixedPoolAllocator(const FixedPoolAllocator&) = delete;
    FixedPoolAllocator& operator=(const FixedPoolAllocator&) = delete;
    FixedPoolAllocator(FixedPoolAllocator&& other) noexcept;
    FixedPoolAllocator& operator=(FixedPoolAllocator&& other) noexcept;

    [[nodiscard]] void* alloc();
    void free(void* ptr) noexcept;

    template <typename T, typename... Args>
    [[nodiscard]] T* create(Args&&... args) {
        static_assert(sizeof(T) <= 65536, "Unreasonable object size for FixedPoolAllocator");
        void* mem = alloc();
        return std::construct_at(static_cast<T*>(mem), std::forward<Args>(args)...);
    }

    template <typename T>
    void destroy(T* ptr) noexcept {
        if (!ptr) {
            return;
        }
        std::destroy_at(ptr);
        free(ptr);
    }

    [[nodiscard]] size_t live_count() const noexcept { return live_count_; }
    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_t slot_size() const noexcept { return slot_size_; }

private:
    struct Slab {
        uint8_t* data = nullptr;
        size_t bytes = 0;
    };

    void expand();
    void release_all() noexcept;

    std::vector<Slab> slabs_;
    void* free_head_ = nullptr;
    size_t slot_size_ = 0;
    size_t alignment_ = 16;
    size_t slots_per_slab_ = 256;
    size_t live_count_ = 0;
    size_t capacity_ = 0;
    MemoryTag tag_ = MemoryTag::Core;
};

} // namespace stratum

namespace stratum::core {
using stratum::ArenaAllocator;
using stratum::FixedPoolAllocator;
using stratum::LinearFrameAllocator;
using stratum::MemoryTag;
using stratum::MemoryTracker;
using stratum::TagStats;
using stratum::align_up;
using stratum::tracked_alloc;
using stratum::tracked_free;
} // namespace stratum::core
