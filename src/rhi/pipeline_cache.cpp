#include "stratum/rhi/pipeline_cache.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <system_error>

namespace stratum::rhi {

namespace {

constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            c = ((c & 1u) != 0u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        tbl[i] = c;
    }
    return tbl;
}

constexpr std::array<uint32_t, 256> kCrc32Table = make_crc32_table();

void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

[[nodiscard]] uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

[[nodiscard]] uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0u;
    for (size_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

bool eq_icase_ascii(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0u; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

bool has_valid_stpc_header_file(const std::filesystem::path& file_path, uint64_t& out_payload_bytes) noexcept {
    out_payload_bytes = 0u;
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(file_path, ec);
    if (ec || fsize <= kPipelineCacheHeaderSize ||
        fsize > kPipelineCacheHeaderSize + kMaxPipelineCachePayloadBytes) {
        return false;
    }
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    uint8_t hdr[kPipelineCacheHeaderSize]{};
    ifs.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(kPipelineCacheHeaderSize));
    if (static_cast<size_t>(ifs.gcount()) != kPipelineCacheHeaderSize) {
        return false;
    }
    if (read_u32_le(hdr + 0u) != kPipelineCacheMagic) {
        return false;
    }
    if (read_u32_le(hdr + 4u) != kPipelineCacheFormatVersion) {
        return false;
    }
    const uint32_t expected_hcrc = read_u32_le(hdr + 60u);
    if (compute_crc32(hdr, 60u) != expected_hcrc) {
        return false;
    }
    const uint64_t payload_sz = read_u64_le(hdr + 40u);
    if (payload_sz == 0u || fsize - kPipelineCacheHeaderSize != payload_sz) {
        return false;
    }
    out_payload_bytes = payload_sz;
    return true;
}

} // namespace

uint32_t compute_crc32(const void* data, size_t size) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    if (!data || size == 0u) {
        return crc ^ 0xFFFFFFFFu;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < size; ++i) {
        const uint8_t idx = static_cast<uint8_t>((crc ^ bytes[i]) & 0xFFu);
        crc = kCrc32Table[idx] ^ (crc >> 8u);
    }
    return crc ^ 0xFFFFFFFFu;
}

std::filesystem::path resolve_default_cache_dir() {
    if (const char* env_dir = std::getenv("STRATUM_CACHE_DIR"); env_dir != nullptr && env_dir[0] != '\0') {
        const std::string_view sv(env_dir);
        if (eq_icase_ascii(sv, "none") || eq_icase_ascii(sv, "off") || eq_icase_ascii(sv, "disabled")) {
            return {};
        }
        return std::filesystem::path(env_dir);
    }

#if defined(_WIN32)
    if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app != nullptr && local_app[0] != '\0') {
        return std::filesystem::path(local_app) / "Stratum" / "cache";
    }
    return core::os_temp_dir() / "Stratum" / "cache";
#elif defined(__APPLE__)
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / "Library" / "Caches" / "Stratum";
    }
    return core::os_temp_dir() / "stratum_cache";
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return std::filesystem::path(xdg) / "stratum";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / ".cache" / "stratum";
    }
    return core::os_temp_dir() / "stratum_cache";
#endif
}

std::filesystem::path pipeline_cache_file_path(
    const std::filesystem::path& cache_dir,
    const PipelineCacheDeviceKey& key) {
    if (cache_dir.empty()) {
        return {};
    }
    return cache_dir / std::format("vk_pipeline_{:04x}_{:04x}.stpc",
                                   key.vendor_id, key.device_id);
}

Result<std::vector<uint8_t>> serialize_pipeline_cache_blob(
    const PipelineCacheDeviceKey& key,
    std::span<const uint8_t> payload) {
    if (payload.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Pipeline cache payload must be non-empty"));
    }
    if (payload.size() > kMaxPipelineCachePayloadBytes) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Pipeline cache payload exceeds maximum allowed size"));
    }

    std::vector<uint8_t> out(kPipelineCacheHeaderSize + payload.size());
    uint8_t* hdr = out.data();

    const uint64_t payload_fnv = hash_bytes(payload.data(), payload.size());
    const uint32_t payload_crc = compute_crc32(payload.data(), payload.size());

    write_u32_le(hdr + 0u, kPipelineCacheMagic);
    write_u32_le(hdr + 4u, kPipelineCacheFormatVersion);
    write_u32_le(hdr + 8u, key.vendor_id);
    write_u32_le(hdr + 12u, key.device_id);
    write_u32_le(hdr + 16u, key.driver_version);
    write_u32_le(hdr + 20u, key.engine_abi_version);
    std::memcpy(hdr + 24u, key.pipeline_cache_uuid.data(), kPipelineCacheUuidSize);
    write_u64_le(hdr + 40u, static_cast<uint64_t>(payload.size()));
    write_u64_le(hdr + 48u, payload_fnv);
    write_u32_le(hdr + 56u, payload_crc);
    const uint32_t header_crc = compute_crc32(hdr, 60u);
    write_u32_le(hdr + 60u, header_crc);

    std::memcpy(out.data() + kPipelineCacheHeaderSize, payload.data(), payload.size());
    return out;
}

PipelineCacheLoadResult validate_pipeline_cache_blob(
    std::span<const uint8_t> blob,
    const PipelineCacheDeviceKey& expected_key) {
    PipelineCacheLoadResult result{};

    if (blob.size() < kPipelineCacheHeaderSize) {
        result.status = PipelineCacheValidationStatus::EmptyOrTruncated;
        result.diagnostic = std::format("Blob too small ({} bytes, need >= {})",
                                        blob.size(), kPipelineCacheHeaderSize);
        return result;
    }

    const uint8_t* hdr = blob.data();
    PipelineCacheHeader h{};
    h.magic = read_u32_le(hdr + 0u);
    h.format_version = read_u32_le(hdr + 4u);
    h.device_key.vendor_id = read_u32_le(hdr + 8u);
    h.device_key.device_id = read_u32_le(hdr + 12u);
    h.device_key.driver_version = read_u32_le(hdr + 16u);
    h.device_key.engine_abi_version = read_u32_le(hdr + 20u);
    std::memcpy(h.device_key.pipeline_cache_uuid.data(), hdr + 24u, kPipelineCacheUuidSize);
    h.payload_size = read_u64_le(hdr + 40u);
    h.payload_fnv1a64 = read_u64_le(hdr + 48u);
    h.payload_crc32 = read_u32_le(hdr + 56u);
    h.header_crc32 = read_u32_le(hdr + 60u);
    result.header = h;

    if (h.magic != kPipelineCacheMagic) {
        result.status = PipelineCacheValidationStatus::BadMagic;
        result.diagnostic = std::format("Invalid STPC magic 0x{:08x} (expected 0x{:08x})",
                                        h.magic, kPipelineCacheMagic);
        return result;
    }

    if (h.format_version != kPipelineCacheFormatVersion) {
        result.status = PipelineCacheValidationStatus::UnsupportedVersion;
        result.diagnostic = std::format("Unsupported STPC version {} (expected {})",
                                        h.format_version, kPipelineCacheFormatVersion);
        return result;
    }

    const uint32_t actual_hcrc = compute_crc32(hdr, 60u);
    if (actual_hcrc != h.header_crc32) {
        result.status = PipelineCacheValidationStatus::HeaderChecksumMismatch;
        result.diagnostic = std::format("Header CRC32 mismatch (got 0x{:08x}, expected 0x{:08x})",
                                        actual_hcrc, h.header_crc32);
        return result;
    }

    if (h.device_key.vendor_id != expected_key.vendor_id ||
        h.device_key.device_id != expected_key.device_id ||
        h.device_key.driver_version != expected_key.driver_version ||
        h.device_key.engine_abi_version != expected_key.engine_abi_version) {
        result.status = PipelineCacheValidationStatus::DeviceMismatch;
        result.diagnostic = std::format(
            "Device/driver/ABI mismatch (cache={:04x}:{:04x}:drv={:08x}:abi={} vs device={:04x}:{:04x}:drv={:08x}:abi={})",
            h.device_key.vendor_id, h.device_key.device_id, h.device_key.driver_version, h.device_key.engine_abi_version,
            expected_key.vendor_id, expected_key.device_id, expected_key.driver_version, expected_key.engine_abi_version);
        return result;
    }

    if (h.device_key.pipeline_cache_uuid != expected_key.pipeline_cache_uuid) {
        result.status = PipelineCacheValidationStatus::UuidMismatch;
        result.diagnostic = "VkPhysicalDevice pipelineCacheUUID mismatch";
        return result;
    }

    if (h.payload_size == 0u) {
        result.status = PipelineCacheValidationStatus::EmptyOrTruncated;
        result.diagnostic = "Empty STPC payload";
        return result;
    }

    if (h.payload_size > kMaxPipelineCachePayloadBytes) {
        result.status = PipelineCacheValidationStatus::PayloadSizeMismatch;
        result.diagnostic = std::format("Payload size {} exceeds maximum allowed {}",
                                        h.payload_size, kMaxPipelineCachePayloadBytes);
        return result;
    }

    const uint64_t actual_payload_bytes = static_cast<uint64_t>(blob.size() - kPipelineCacheHeaderSize);
    if (actual_payload_bytes != h.payload_size) {
        result.status = (actual_payload_bytes < h.payload_size)
            ? PipelineCacheValidationStatus::EmptyOrTruncated
            : PipelineCacheValidationStatus::PayloadSizeMismatch;
        result.diagnostic = std::format("Payload size mismatch (file has {} bytes, header expects {})",
                                        actual_payload_bytes, h.payload_size);
        return result;
    }

    const uint8_t* payload_ptr = blob.data() + kPipelineCacheHeaderSize;
    const size_t payload_sz = static_cast<size_t>(h.payload_size);
    const uint32_t actual_crc = compute_crc32(payload_ptr, payload_sz);
    const uint64_t actual_fnv = hash_bytes(payload_ptr, payload_sz);
    if (actual_crc != h.payload_crc32 || actual_fnv != h.payload_fnv1a64) {
        result.status = PipelineCacheValidationStatus::PayloadChecksumMismatch;
        result.diagnostic = std::format(
            "Payload checksum mismatch (crc=0x{:08x}/0x{:08x}, fnv=0x{:016x}/0x{:016x})",
            actual_crc, h.payload_crc32, actual_fnv, h.payload_fnv1a64);
        return result;
    }

    result.payload.assign(payload_ptr, payload_ptr + payload_sz);
    result.status = PipelineCacheValidationStatus::Valid;
    return result;
}

PipelineCacheLoadResult load_pipeline_cache_file(
    const std::filesystem::path& path,
    const PipelineCacheDeviceKey& expected_key) {
    PipelineCacheLoadResult result{};
    if (path.empty()) {
        result.status = PipelineCacheValidationStatus::Missing;
        result.diagnostic = "Empty pipeline cache path";
        return result;
    }

    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        result.status = PipelineCacheValidationStatus::Missing;
        result.diagnostic = "Cache file does not exist";
        return result;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        result.status = PipelineCacheValidationStatus::IoError;
        result.diagnostic = "Cache path is not a regular file";
        return result;
    }

    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        result.status = PipelineCacheValidationStatus::IoError;
        result.diagnostic = "Failed to query cache file size: " + ec.message();
        return result;
    }
    if (fsize > kPipelineCacheHeaderSize + kMaxPipelineCachePayloadBytes) {
        result.status = PipelineCacheValidationStatus::PayloadSizeMismatch;
        result.diagnostic = std::format("Cache file size {} exceeds limit", fsize);
        return result;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        result.status = PipelineCacheValidationStatus::IoError;
        result.diagnostic = "Failed to open pipeline cache file for reading";
        return result;
    }

    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    if (fsize > 0u) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize));
        if (static_cast<uint64_t>(ifs.gcount()) != fsize) {
            result.status = PipelineCacheValidationStatus::EmptyOrTruncated;
            result.diagnostic = "Short read while loading pipeline cache file";
            return result;
        }
    }

    return validate_pipeline_cache_blob(bytes, expected_key);
}

Status save_pipeline_cache_file(
    const std::filesystem::path& path,
    const PipelineCacheDeviceKey& key,
    std::span<const uint8_t> payload) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty pipeline cache path"));
    }

    auto blob_res = serialize_pipeline_cache_blob(key, payload);
    if (!blob_res) {
        return std::unexpected(blob_res.error());
    }

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating pipeline cache directory '" + path.parent_path().string() + "': " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_tmp_seq{0u};
    const uint64_t seq = s_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed opening temp pipeline cache file '" + tmp_path.string() + "'"));
        }
        ofs.write(reinterpret_cast<const char*>(blob_res->data()),
                  static_cast<std::streamsize>(blob_res->size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed writing temp pipeline cache file '" + tmp_path.string() + "'"));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    return {};
}

std::filesystem::path quarantine_corrupt_cache_file(
    const std::filesystem::path& bad_file,
    const std::filesystem::path& quarantine_dir) {
    if (bad_file.empty()) {
        return {};
    }
    std::error_code ec;
    if (!std::filesystem::exists(bad_file, ec) || ec) {
        return {};
    }

    const std::filesystem::path qdir = quarantine_dir.empty()
        ? (bad_file.parent_path() / "quarantine")
        : quarantine_dir;
    std::filesystem::create_directories(qdir, ec);
    if (!ec) {
        static std::atomic<uint64_t> s_q_seq{0u};
        const uint64_t seq = s_q_seq.fetch_add(1u, std::memory_order_relaxed);
        const std::filesystem::path dst =
            qdir / std::format("{}.bad.{}.{}",
                               bad_file.filename().string(),
                               core::os_pid(),
                               seq);
        if (auto st = core::os_atomic_replace_file(bad_file, dst); st.has_value()) {
            return dst;
        }
        std::filesystem::rename(bad_file, dst, ec);
        if (!ec) {
            return dst;
        }
    }

    // Fallback: remove corrupt file so the cache slot can rebuild cleanly even on restricted FS.
    ec.clear();
    std::filesystem::remove(bad_file, ec);
    return {};
}

CacheDirectorySummary inspect_cache_directory(const std::filesystem::path& cache_dir) {
    CacheDirectorySummary summary{};
    summary.cache_dir = cache_dir.empty() ? resolve_default_cache_dir() : cache_dir;
    if (summary.cache_dir.empty()) {
        return summary;
    }
    summary.shader_cache_dir = summary.cache_dir / "shaders";
    summary.prewarm_cache_dir = summary.cache_dir / "prewarm";

    std::error_code ec;
    if (std::filesystem::is_directory(summary.cache_dir, ec) && !ec) {
        for (const auto& entry : std::filesystem::directory_iterator(summary.cache_dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            if (entry.path().extension() == ".stpc") {
                const uint64_t fsz = entry.file_size(ec);
                if (!ec) {
                    ++summary.pipeline_cache_files;
                    summary.pipeline_cache_bytes += fsz;
                }
                uint64_t payload_sz = 0u;
                if (has_valid_stpc_header_file(entry.path(), payload_sz) && payload_sz > 0u) {
                    summary.pipeline_cache_warm = true;
                }
            }
        }
    }

    ec.clear();
    if (std::filesystem::is_directory(summary.shader_cache_dir, ec) && !ec) {
        for (const auto& entry : std::filesystem::directory_iterator(summary.shader_cache_dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            if (entry.path().extension() == ".stsc") {
                const uint64_t fsz = entry.file_size(ec);
                if (!ec) {
                    ++summary.shader_cache_files;
                    summary.shader_cache_disk_bytes += fsz;
                }
            }
        }
    }

    ec.clear();
    if (std::filesystem::is_directory(summary.prewarm_cache_dir, ec) && !ec) {
        for (const auto& entry : std::filesystem::directory_iterator(summary.prewarm_cache_dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec) || ec) continue;
            if (entry.path().extension() == ".stpw") {
                const uint64_t fsz = entry.file_size(ec);
                if (!ec) {
                    ++summary.prewarm_cache_files;
                    summary.prewarm_cache_bytes += fsz;
                }
            }
        }
    }

    auto count_quarantine = [&](const std::filesystem::path& qdir) {
        std::error_code qec;
        if (std::filesystem::is_directory(qdir, qec) && !qec) {
            for (const auto& entry : std::filesystem::directory_iterator(qdir, qec)) {
                if (qec) break;
                if (entry.is_regular_file(qec) && !qec) {
                    ++summary.quarantined_files;
                }
            }
        }
    };
    count_quarantine(summary.cache_dir / "quarantine");
    count_quarantine(summary.prewarm_cache_dir / "quarantine");

    return summary;
}

} // namespace stratum::rhi
