#pragma once

#include "stratum/core/error.hpp"
#include "stratum/rhi/shader_cross.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::rhi {

// Little-endian magic bytes 'S','T','S','C'
inline constexpr uint32_t kShaderCacheMagic = 0x43535453u;
inline constexpr uint32_t kShaderCacheFormatVersion = 1u;
inline constexpr uint32_t kShaderCacheCompilerAbiVersion = 2u;
inline constexpr size_t kShaderCacheHeaderSize = 64u;
inline constexpr uint64_t kMaxShaderCachePayloadBytes = 64ULL * 1024ULL * 1024ULL;

enum class ShaderCacheEntryKind : uint8_t {
    CrossCompiled = 0, // ShaderCrossCompiler reflection + emitted GLSL/HLSL/MSL/WGSL + remapped bindings
    MaterialSpv = 1,   // Compiled .stmat Visual Material Graph SPIR-V binary
};

struct ShaderCacheKey {
    uint64_t source_hash = 0u;
    ShaderStage stage = ShaderStage::Unknown;
    uint8_t target_backend = 0u;
    ShaderCacheEntryKind kind = ShaderCacheEntryKind::CrossCompiled;
    uint32_t compiler_abi_version = kShaderCacheCompilerAbiVersion;
    uint64_t options_hash = 0u;

    [[nodiscard]] bool operator==(const ShaderCacheKey&) const noexcept = default;
};

struct ShaderCacheKeyHash {
    [[nodiscard]] size_t operator()(const ShaderCacheKey& key) const noexcept;
};

struct ShaderCacheConfig {
    std::filesystem::path cache_dir;
    size_t max_memory_entries = 512u;
    uint64_t max_memory_bytes = 64ULL * 1024ULL * 1024ULL;
    uint64_t max_disk_bytes = 256ULL * 1024ULL * 1024ULL;
    bool enable_disk_persistence = true;
};

struct ShaderCacheStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t disk_loads = 0u;
    uint64_t disk_writes = 0u;
    uint64_t corrupt_discards = 0u;
    uint64_t evictions = 0u;
    uint64_t cached_entries = 0u;
    uint64_t cached_bytes = 0u;
};

[[nodiscard]] uint64_t compute_shader_cross_options_hash(const ShaderCrossOptions& opts) noexcept;

[[nodiscard]] ShaderCacheKey make_shader_cross_cache_key(
    std::span<const uint32_t> spv_words,
    ShaderStage stage,
    const ShaderCrossOptions& opts,
    uint32_t compiler_abi_version = kShaderCacheCompilerAbiVersion) noexcept;

[[nodiscard]] ShaderCacheKey make_material_spv_cache_key(
    std::string_view glsl_source,
    uint8_t target_backend = 0u,
    uint64_t options_hash = 0u,
    uint32_t compiler_abi_version = kShaderCacheCompilerAbiVersion) noexcept;

// Thread-safe content-addressed in-memory + persistent disk shader cache (STSC binary format).
// Pure CPU (0 Vulkan/GL/SDL3 dependencies), TSan-clean, atomic writes, self-healing on corrupt disk entries.
class ShaderCache {
public:
    ShaderCache();
    explicit ShaderCache(ShaderCacheConfig config);
    ~ShaderCache() = default;

    ShaderCache(const ShaderCache&) = delete;
    ShaderCache& operator=(const ShaderCache&) = delete;

    void configure(ShaderCacheConfig config);
    void set_cache_dir(std::filesystem::path cache_dir);
    [[nodiscard]] ShaderCacheConfig config() const;

    [[nodiscard]] std::filesystem::path entry_file_path(const ShaderCacheKey& key) const;

    [[nodiscard]] std::optional<ShaderCrossResult> lookup_cross_compiled(const ShaderCacheKey& key);
    void store_cross_compiled(const ShaderCacheKey& key, const ShaderCrossResult& result);

    [[nodiscard]] std::optional<std::vector<uint32_t>> lookup_material_spv(const ShaderCacheKey& key);
    void store_material_spv(const ShaderCacheKey& key, std::span<const uint32_t> spv_words);

    // Non-mutating probe (does NOT alter hit/miss telemetry counters).
    [[nodiscard]] bool has_cached_entry(const ShaderCacheKey& key) const;

    void invalidate(const ShaderCacheKey& key, bool remove_from_disk = true);
    void clear(bool clear_disk = false);
    void reset_stats();

    [[nodiscard]] ShaderCacheStats stats() const;

    // Low-level STSC binary serialization/deserialization (public for direct unit/corruption tests).
    [[nodiscard]] static Result<std::vector<uint8_t>> serialize_cross_blob(
        const ShaderCacheKey& key,
        const ShaderCrossResult& result);
    [[nodiscard]] static Result<ShaderCrossResult> deserialize_cross_blob(
        std::span<const uint8_t> blob,
        const ShaderCacheKey& expected_key);
    [[nodiscard]] static Result<std::vector<uint8_t>> serialize_material_spv_blob(
        const ShaderCacheKey& key,
        std::span<const uint32_t> spv_words);
    [[nodiscard]] static Result<std::vector<uint32_t>> deserialize_material_spv_blob(
        std::span<const uint8_t> blob,
        const ShaderCacheKey& expected_key);

private:
    struct MemoryEntry {
        ShaderCacheEntryKind kind = ShaderCacheEntryKind::CrossCompiled;
        ShaderCrossResult cross_result{};
        std::vector<uint32_t> material_spv;
        uint64_t approx_bytes = 0u;
        std::list<ShaderCacheKey>::iterator lru_it{};
    };

    void evict_memory_locked() noexcept;
    void insert_memory_locked(const ShaderCacheKey& key, MemoryEntry&& entry);
    void maybe_enforce_disk_budget(const std::filesystem::path& cache_dir,
                                   uint64_t max_disk_bytes,
                                   const std::filesystem::path& keep_path);
    [[nodiscard]] static std::filesystem::path compute_entry_path(
        const std::filesystem::path& cache_dir,
        const ShaderCacheKey& key);

    mutable std::mutex mutex_;
    ShaderCacheConfig config_{};
    std::list<ShaderCacheKey> lru_order_;
    std::unordered_map<ShaderCacheKey, MemoryEntry, ShaderCacheKeyHash> entries_;
    ShaderCacheStats stats_{};
    uint64_t writes_since_disk_prune_ = 0u;
};

// Process-wide default shader cache backed by resolve_default_cache_dir() / "shaders".
[[nodiscard]] ShaderCache& global_shader_cache();

} // namespace stratum::rhi
