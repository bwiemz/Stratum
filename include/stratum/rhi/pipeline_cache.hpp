#pragma once

#include "stratum/core/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

// Little-endian magic bytes 'S','T','P','C'
inline constexpr uint32_t kPipelineCacheMagic = 0x43505453u;
inline constexpr uint32_t kPipelineCacheFormatVersion = 1u;
inline constexpr uint32_t kPipelineCacheEngineAbiVersion = 1u;
inline constexpr size_t kPipelineCacheUuidSize = 16u;
inline constexpr size_t kPipelineCacheHeaderSize = 64u;
inline constexpr uint64_t kMaxPipelineCachePayloadBytes = 512ULL * 1024ULL * 1024ULL;

struct PipelineCacheDeviceKey {
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t driver_version = 0u;
    uint32_t engine_abi_version = kPipelineCacheEngineAbiVersion;
    std::array<uint8_t, kPipelineCacheUuidSize> pipeline_cache_uuid{};

    [[nodiscard]] bool operator==(const PipelineCacheDeviceKey&) const noexcept = default;
};

struct PipelineCacheHeader {
    uint32_t magic = kPipelineCacheMagic;
    uint32_t format_version = kPipelineCacheFormatVersion;
    PipelineCacheDeviceKey device_key{};
    uint64_t payload_size = 0u;
    uint64_t payload_fnv1a64 = 0u;
    uint32_t payload_crc32 = 0u;
    uint32_t header_crc32 = 0u;
};

enum class PipelineCacheValidationStatus : uint8_t {
    Valid = 0,
    Missing,
    EmptyOrTruncated,
    BadMagic,
    UnsupportedVersion,
    HeaderChecksumMismatch,
    DeviceMismatch,
    UuidMismatch,
    PayloadSizeMismatch,
    PayloadChecksumMismatch,
    IoError
};

[[nodiscard]] constexpr std::string_view to_string(PipelineCacheValidationStatus status) noexcept {
    switch (status) {
        case PipelineCacheValidationStatus::Valid: return "valid";
        case PipelineCacheValidationStatus::Missing: return "missing";
        case PipelineCacheValidationStatus::EmptyOrTruncated: return "empty_or_truncated";
        case PipelineCacheValidationStatus::BadMagic: return "bad_magic";
        case PipelineCacheValidationStatus::UnsupportedVersion: return "unsupported_version";
        case PipelineCacheValidationStatus::HeaderChecksumMismatch: return "header_checksum_mismatch";
        case PipelineCacheValidationStatus::DeviceMismatch: return "device_mismatch";
        case PipelineCacheValidationStatus::UuidMismatch: return "uuid_mismatch";
        case PipelineCacheValidationStatus::PayloadSizeMismatch: return "payload_size_mismatch";
        case PipelineCacheValidationStatus::PayloadChecksumMismatch: return "payload_checksum_mismatch";
        case PipelineCacheValidationStatus::IoError: return "io_error";
    }
    return "unknown";
}

struct PipelineCacheLoadResult {
    PipelineCacheValidationStatus status = PipelineCacheValidationStatus::Missing;
    PipelineCacheHeader header{};
    std::vector<uint8_t> payload;
    std::string diagnostic;

    [[nodiscard]] bool ok() const noexcept {
        return status == PipelineCacheValidationStatus::Valid;
    }
};

struct PipelineCacheStats {
    bool warm_loaded = false;
    bool corrupt_or_mismatched_rebuilt = false;
    bool saved_on_shutdown = false;
    bool read_only_skipped = false;
    uint64_t loaded_bytes = 0u;
    uint64_t saved_bytes = 0u;
    uint64_t live_bytes = 0u;
    uint64_t quarantined_files = 0u;
    double warm_load_ms = 0.0;
    std::string cache_path;
    std::string quarantined_path;
    PipelineCacheValidationStatus load_status = PipelineCacheValidationStatus::Missing;
};

struct CacheDirectorySummary {
    std::filesystem::path cache_dir;
    std::filesystem::path shader_cache_dir;
    std::filesystem::path prewarm_cache_dir;
    uint64_t pipeline_cache_files = 0u;
    uint64_t pipeline_cache_bytes = 0u;
    bool pipeline_cache_warm = false;
    uint64_t shader_cache_files = 0u;
    uint64_t shader_cache_disk_bytes = 0u;
    uint64_t prewarm_cache_files = 0u;
    uint64_t prewarm_cache_bytes = 0u;
    uint64_t quarantined_files = 0u;
};

// Pure-CPU IEEE 802.3 CRC32 (polynomial 0xEDB88320).
[[nodiscard]] uint32_t compute_crc32(const void* data, size_t size) noexcept;

// Resolves the default persistent cache root directory:
//   1. STRATUM_CACHE_DIR environment variable ("none"/"off"/"disabled" disables disk caching)
//   2. OS user cache directory (%LOCALAPPDATA%/Stratum/cache, ~/Library/Caches/Stratum, $XDG_CACHE_HOME/stratum or ~/.cache/stratum)
//   3. Fallback to os_temp_dir()/stratum_cache
[[nodiscard]] std::filesystem::path resolve_default_cache_dir();

// Deterministic per-device .stpc filename inside `cache_dir`.
[[nodiscard]] std::filesystem::path pipeline_cache_file_path(
    const std::filesystem::path& cache_dir,
    const PipelineCacheDeviceKey& key);

// Pure-CPU STPC binary serialization and strict validation (0 Vulkan/GL/SDL3 deps).
[[nodiscard]] Result<std::vector<uint8_t>> serialize_pipeline_cache_blob(
    const PipelineCacheDeviceKey& key,
    std::span<const uint8_t> payload);

[[nodiscard]] PipelineCacheLoadResult validate_pipeline_cache_blob(
    std::span<const uint8_t> blob,
    const PipelineCacheDeviceKey& expected_key);

// Disk load & atomic save (.tmp.<pid>.<seq> + core::os_atomic_replace_file).
[[nodiscard]] PipelineCacheLoadResult load_pipeline_cache_file(
    const std::filesystem::path& path,
    const PipelineCacheDeviceKey& expected_key);

[[nodiscard]] Status save_pipeline_cache_file(
    const std::filesystem::path& path,
    const PipelineCacheDeviceKey& key,
    std::span<const uint8_t> payload);

// Moves a corrupt, truncated, or driver/ABI-mismatched cache file into `<quarantine_dir>`
// (default: `<path.parent_path()>/quarantine`) so the active slot can rebuild cleanly.
// Falls back to deleting `bad_file` if moving into quarantine fails. Returns the quarantine path
// on move success or an empty path if removed/missing.
[[nodiscard]] std::filesystem::path quarantine_corrupt_cache_file(
    const std::filesystem::path& bad_file,
    const std::filesystem::path& quarantine_dir = {});

// Non-mutating inspection of on-disk .stpc, .stsc, and .stpw cache directories for CLI/telemetry.
[[nodiscard]] CacheDirectorySummary inspect_cache_directory(
    const std::filesystem::path& cache_dir = {});

} // namespace stratum::rhi
