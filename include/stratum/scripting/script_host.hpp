#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/scripting/script_abi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace stratum::scripting {

template <typename T>
class ScriptingAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr ScriptingAllocator() noexcept = default;

    template <typename U>
    constexpr ScriptingAllocator(const ScriptingAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        const size_t align = std::max<size_t>(alignof(T), 16);
        return tracked_container_alloc<T>(n * sizeof(T), align, MemoryTag::Scripting);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Scripting);
    }

    template <typename U>
    constexpr bool operator==(const ScriptingAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using ScriptingVector = std::vector<T, ScriptingAllocator<T>>;

// RAII guard owning a unique temporary .so copy in /tmp.
// Unlinks the temporary file on destruction unless released.
class TempSoGuard {
public:
    TempSoGuard() = default;
    explicit TempSoGuard(std::filesystem::path path);
    ~TempSoGuard();

    TempSoGuard(const TempSoGuard&) = delete;
    TempSoGuard& operator=(const TempSoGuard&) = delete;
    TempSoGuard(TempSoGuard&& other) noexcept;
    TempSoGuard& operator=(TempSoGuard&& other) noexcept;

    void reset(std::filesystem::path new_path = {}) noexcept;
    [[nodiscard]] std::filesystem::path release() noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
    [[nodiscard]] bool valid() const noexcept { return !path_.empty(); }

private:
    std::filesystem::path path_;
};

// Manages loading, instance lifecycle, state-preserving hot-reload, and teardown
// of a native C++23 script module (.so) implementing StratumScriptModuleDesc.
class ScriptModuleHost {
public:
    ScriptModuleHost() = default;
    ~ScriptModuleHost();

    ScriptModuleHost(const ScriptModuleHost&) = delete;
    ScriptModuleHost& operator=(const ScriptModuleHost&) = delete;
    ScriptModuleHost(ScriptModuleHost&&) noexcept = delete;
    ScriptModuleHost& operator=(ScriptModuleHost&&) noexcept = delete;

    // Loads a dynamic module from `so_path` by copying to a unique /tmp file
    // and resolving `stratum_script_get_descriptor`.
    [[nodiscard]] Status load(const std::filesystem::path& so_path,
                              const StratumScriptHostApi* host_api,
                              void* host_ctx);

    // Binds an in-process static module descriptor (no dlopen/dlclose).
    [[nodiscard]] Status load_static(const StratumScriptModuleDesc* desc,
                                     const StratumScriptHostApi* host_api,
                                     void* host_ctx);

    // Destroys all live instances before closing the dynamic library and unlinking temp files.
    void unload() noexcept;

    // Unconditionally reloads `module_path_` preserving all live instances' serialized state.
    [[nodiscard]] Status reload();

    // Hot-reloads from `new_so_path` preserving all live instances' serialized state.
    [[nodiscard]] Status reload_from(const std::filesystem::path& new_so_path);

    // Polls `module_path_` mtime and FNV-1a content hash; reloads if changed.
    [[nodiscard]] Result<bool> poll_reload();

    // Instance lifecycle
    [[nodiscard]] Result<uint32_t> create_instance(uint64_t entity_packed);
    void destroy_instance(uint32_t handle) noexcept;
    template <typename KeepPred>
    void destroy_instances_if_not(KeepPred&& keep_pred) noexcept {
        for (uint32_t i = 0; i < static_cast<uint32_t>(instances_.size()); ++i) {
            const InstanceSlot& slot = instances_[i];
            if (!slot.alive) {
                continue;
            }
            const uint32_t handle = pack_handle(i, slot.generation);
            if (!keep_pred(slot.entity_packed, handle)) {
                destroy_instance(handle);
            }
        }
    }
    void update_instance(uint32_t handle, float dt);
    void update_all(float dt);
    [[nodiscard]] bool is_valid_instance(uint32_t handle) const noexcept;

    // Rank 19 Save-Game state serialization / deserialization for native script instances.
    [[nodiscard]] Result<std::vector<uint8_t>> serialize_instance_state(uint32_t handle) const;
    [[nodiscard]] Status deserialize_instance_state(uint32_t handle, std::span<const uint8_t> bytes);

    [[nodiscard]] bool is_loaded() const noexcept { return desc_ != nullptr; }
    [[nodiscard]] bool is_dynamic() const noexcept { return dl_handle_ != nullptr; }
    [[nodiscard]] const std::filesystem::path& module_path() const noexcept { return module_path_; }
    [[nodiscard]] const std::filesystem::path& temp_path() const noexcept { return temp_so_.path(); }
    [[nodiscard]] uint64_t content_hash() const noexcept { return content_hash_; }
    [[nodiscard]] uint32_t reload_count() const noexcept { return reload_count_; }
    [[nodiscard]] size_t live_instance_count() const noexcept;
    [[nodiscard]] const StratumScriptModuleDesc* descriptor() const noexcept { return desc_; }

private:
    struct InstanceSlot {
        void* ptr = nullptr;
        uint64_t entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
        uint32_t generation = 1;
        bool alive = false;
    };

    static constexpr uint32_t kIndexBits = 20u;
    static constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1u;

    [[nodiscard]] static uint32_t pack_handle(uint32_t idx, uint32_t gen) noexcept {
        return (gen << kIndexBits) | (idx & kIndexMask);
    }

    [[nodiscard]] int32_t resolve_index(uint32_t handle) const noexcept;
    [[nodiscard]] Status reload_internal(const std::filesystem::path& target_path);

    std::filesystem::path module_path_;
    std::filesystem::file_time_type last_mtime_{};
    uint64_t content_hash_ = 0;
    uint32_t reload_count_ = 0;

    void* dl_handle_ = nullptr;
    TempSoGuard temp_so_;
    const StratumScriptModuleDesc* desc_ = nullptr;

    const StratumScriptHostApi* host_api_ = nullptr;
    void* host_ctx_ = nullptr;

    ScriptingVector<InstanceSlot> instances_;
    ScriptingVector<uint32_t> free_indices_;
};

} // namespace stratum::scripting
