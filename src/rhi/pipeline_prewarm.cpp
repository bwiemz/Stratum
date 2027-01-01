#include "stratum/rhi/pipeline_prewarm.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <system_error>

namespace stratum::rhi {

namespace {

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
    uint64_t v = 0ULL;
    for (size_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

[[nodiscard]] uint64_t estimate_entry_bytes(const PrewarmCacheEntry& entry) noexcept {
    return sizeof(PrewarmCacheEntry) +
           static_cast<uint64_t>(entry.spv_words.size()) * sizeof(uint32_t) +
           static_cast<uint64_t>(entry.pso_blob.size());
}

[[nodiscard]] Status write_bytes_atomic_durable(const std::filesystem::path& path,
                                                std::span<const uint8_t> bytes) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty prewarm cache file path"));
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed creating prewarm cache directory '" + path.parent_path().string() + "': " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_seq{0ULL};
    const uint64_t seq = s_seq.fetch_add(1ULL, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed opening temp prewarm cache file '" + tmp_path.string() + "'"));
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed writing temp prewarm cache file '" + tmp_path.string() + "'"));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    return {};
}

[[nodiscard]] double compute_sorted_percentile(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1u) {
        return sorted[0];
    }
    const double clamped_p = std::clamp(p, 0.0, 1.0);
    const double idx = clamped_p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1u, sorted.size() - 1u);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

} // namespace

// ============================================================================
// PrewarmCacheKey helpers
// ============================================================================

size_t PrewarmCacheKeyHash::operator()(const PrewarmCacheKey& key) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, key.content_hash);
    h = hash_combine(h, key.material_graph_hash);
    h = hash_combine(h, key.pipeline_state_hash);
    h = hash_combine(h, static_cast<uint64_t>(key.vk_vendor_id));
    h = hash_combine(h, static_cast<uint64_t>(key.vk_device_id));
    h = hash_combine(h, static_cast<uint64_t>(key.vk_driver_version));
    h = hash_combine(h, static_cast<uint64_t>(key.abi_version));
    h = hash_bytes(key.pipeline_cache_uuid.data(), key.pipeline_cache_uuid.size(), h);
    return static_cast<size_t>(h);
}

uint64_t compute_pipeline_state_hash(
    bool alpha_blend,
    bool bindless_textures,
    bool nextgen_outputs,
    uint32_t attachment_layout_tag) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, alpha_blend ? 1ULL : 0ULL);
    h = hash_combine(h, bindless_textures ? 2ULL : 0ULL);
    h = hash_combine(h, nextgen_outputs ? 4ULL : 0ULL);
    h = hash_combine(h, static_cast<uint64_t>(attachment_layout_tag));
    return h;
}

PrewarmCacheKey make_prewarm_cache_key(
    uint64_t content_hash,
    uint64_t material_graph_hash,
    uint64_t pipeline_state_hash,
    const PipelineCacheDeviceKey& device_key,
    uint32_t abi_version) noexcept {
    PrewarmCacheKey key{};
    key.content_hash = content_hash;
    key.material_graph_hash = material_graph_hash;
    key.pipeline_state_hash = pipeline_state_hash;
    key.vk_vendor_id = device_key.vendor_id;
    key.vk_device_id = device_key.device_id;
    key.vk_driver_version = device_key.driver_version;
    key.pipeline_cache_uuid = device_key.pipeline_cache_uuid;
    key.abi_version = abi_version;
    return key;
}

// ============================================================================
// PersistentPrewarmCache (STPW binary format)
// ============================================================================
// Header layout (128 bytes, little-endian):
//   [  0..  3] uint32 magic ('S','T','P','W')
//   [  4..  7] uint32 format_version (1)
//   [  8.. 15] uint64 content_hash
//   [ 16.. 23] uint64 material_graph_hash
//   [ 24.. 31] uint64 pipeline_state_hash
//   [ 32.. 35] uint32 vk_vendor_id
//   [ 36.. 39] uint32 vk_device_id
//   [ 40.. 43] uint32 vk_driver_version
//   [ 44.. 47] uint32 abi_version
//   [ 48.. 63] uint8  pipeline_cache_uuid[16]
//   [ 64.. 71] uint64 payload_size
//   [ 72.. 79] uint64 payload_fnv1a64
//   [ 80.. 83] uint32 payload_crc32
//   [ 84.. 87] uint32 entry_flags
//   [ 88.. 91] uint32 spv_word_count
//   [ 92.. 99] uint64 pso_blob_size
//   [100..123] reserved (zeros)
//   [124..127] uint32 header_crc32 (CRC32 over bytes [0..124))
// Payload layout:
//   spv_word_count * 4 bytes (little-endian u32 words)
//   pso_blob_size bytes

PersistentPrewarmCache::PersistentPrewarmCache(PersistentPrewarmCacheConfig cfg)
    : config_(std::move(cfg)) {}

void PersistentPrewarmCache::configure(PersistentPrewarmCacheConfig cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = std::move(cfg);
    evict_memory_locked();
}

PersistentPrewarmCacheConfig PersistentPrewarmCache::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

std::filesystem::path PersistentPrewarmCache::quarantine_dir() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.cache_dir.empty()) {
        return {};
    }
    return config_.cache_dir / "quarantine";
}

std::filesystem::path PersistentPrewarmCache::compute_entry_path(
    const std::filesystem::path& cache_dir,
    const PrewarmCacheKey& key) {
    if (cache_dir.empty()) {
        return {};
    }
    // Intentionally omit driver_version, pipeline_cache_uuid, and abi_version from the filename
    // so driver updates or engine ABI bumps hit the existing slot, detect mismatch in the STPW
    // header, quarantine the stale artifact, increment invalidations, and rebuild cleanly!
    return cache_dir / std::format("pso_{:04x}_{:04x}_{:016x}_{:016x}_{:016x}.stpw",
                                   key.vk_vendor_id,
                                   key.vk_device_id,
                                   key.content_hash,
                                   key.material_graph_hash,
                                   key.pipeline_state_hash);
}

std::filesystem::path PersistentPrewarmCache::entry_file_path(const PrewarmCacheKey& key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compute_entry_path(config_.cache_dir, key);
}

void PersistentPrewarmCache::evict_memory_locked() noexcept {
    const size_t max_entries = config_.max_memory_entries;
    const uint64_t max_bytes = config_.max_memory_bytes;
    while (!lru_order_.empty() &&
           ((max_entries > 0u && entries_.size() > max_entries) ||
            (max_bytes > 0ULL && stats_.memory_bytes > max_bytes))) {
        const PrewarmCacheKey victim = lru_order_.back();
        lru_order_.pop_back();
        if (auto it = entries_.find(victim); it != entries_.end()) {
            if (stats_.memory_bytes >= it->second.approx_bytes) {
                stats_.memory_bytes -= it->second.approx_bytes;
            } else {
                stats_.memory_bytes = 0ULL;
            }
            entries_.erase(it);
        }
    }
    stats_.memory_entries = static_cast<uint64_t>(entries_.size());
}

void PersistentPrewarmCache::insert_memory_locked(const PrewarmCacheKey& key, MemorySlot&& slot) {
    if (config_.max_memory_entries == 0u ||
        (config_.max_memory_bytes > 0ULL && slot.approx_bytes > config_.max_memory_bytes)) {
        return;
    }
    if (auto it = entries_.find(key); it != entries_.end()) {
        lru_order_.erase(it->second.lru_it);
        if (stats_.memory_bytes >= it->second.approx_bytes) {
            stats_.memory_bytes -= it->second.approx_bytes;
        } else {
            stats_.memory_bytes = 0ULL;
        }
        entries_.erase(it);
    }
    lru_order_.push_front(key);
    slot.lru_it = lru_order_.begin();
    stats_.memory_bytes += slot.approx_bytes;
    entries_.emplace(key, std::move(slot));
    evict_memory_locked();
}

Result<std::vector<uint8_t>> PersistentPrewarmCache::serialize_blob(
    const PrewarmCacheKey& key,
    const PrewarmCacheEntry& entry) {
    if (entry.spv_words.empty() && entry.pso_blob.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Prewarm cache entry must contain SPIR-V words and/or PSO blob"));
    }
    if (!entry.spv_words.empty()) {
        if (entry.spv_words.size() < 5u || entry.spv_words[0] != kPrewarmSpirvMagic) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Invalid SPIR-V bytecode in prewarm cache entry"));
        }
    }

    const uint64_t spv_bytes = static_cast<uint64_t>(entry.spv_words.size()) * sizeof(uint32_t);
    const uint64_t pso_bytes = static_cast<uint64_t>(entry.pso_blob.size());
    if (spv_bytes > kMaxPrewarmCachePayloadBytes ||
        pso_bytes > kMaxPrewarmCachePayloadBytes ||
        spv_bytes + pso_bytes > kMaxPrewarmCachePayloadBytes) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Prewarm cache payload exceeds maximum size limit"));
    }
    const uint64_t payload_size = spv_bytes + pso_bytes;
    std::vector<uint8_t> out(kPrewarmCacheHeaderSize + static_cast<size_t>(payload_size), 0u);

    uint8_t* payload_ptr = out.data() + kPrewarmCacheHeaderSize;
    for (size_t i = 0u; i < entry.spv_words.size(); ++i) {
        write_u32_le(payload_ptr + i * sizeof(uint32_t), entry.spv_words[i]);
    }
    if (!entry.pso_blob.empty()) {
        std::memcpy(payload_ptr + static_cast<size_t>(spv_bytes),
                    entry.pso_blob.data(),
                    entry.pso_blob.size());
    }

    const uint64_t payload_fnv = hash_bytes(payload_ptr, static_cast<size_t>(payload_size));
    const uint32_t payload_crc = compute_crc32(payload_ptr, static_cast<size_t>(payload_size));

    uint8_t* hdr = out.data();
    write_u32_le(hdr + 0u, kPrewarmCacheMagic);
    write_u32_le(hdr + 4u, kPrewarmCacheFormatVersion);
    write_u64_le(hdr + 8u, key.content_hash);
    write_u64_le(hdr + 16u, key.material_graph_hash);
    write_u64_le(hdr + 24u, key.pipeline_state_hash);
    write_u32_le(hdr + 32u, key.vk_vendor_id);
    write_u32_le(hdr + 36u, key.vk_device_id);
    write_u32_le(hdr + 40u, key.vk_driver_version);
    write_u32_le(hdr + 44u, key.abi_version);
    std::memcpy(hdr + 48u, key.pipeline_cache_uuid.data(), kPipelineCacheUuidSize);
    write_u64_le(hdr + 64u, payload_size);
    write_u64_le(hdr + 72u, payload_fnv);
    write_u32_le(hdr + 80u, payload_crc);
    write_u32_le(hdr + 84u, entry.flags);
    write_u32_le(hdr + 88u, static_cast<uint32_t>(entry.spv_words.size()));
    write_u64_le(hdr + 92u, pso_bytes);
    const uint32_t hcrc = compute_crc32(hdr, 124u);
    write_u32_le(hdr + 124u, hcrc);

    return out;
}

PrewarmCacheLoadResult PersistentPrewarmCache::deserialize_blob(
    std::span<const uint8_t> blob,
    const PrewarmCacheKey& expected_key) {
    PrewarmCacheLoadResult res{};
    if (blob.size() < kPrewarmCacheHeaderSize) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = std::format("STPW blob truncated ({} bytes, need >= {})",
                                     blob.size(), kPrewarmCacheHeaderSize);
        return res;
    }

    const uint8_t* hdr = blob.data();
    const uint32_t magic = read_u32_le(hdr + 0u);
    if (magic != kPrewarmCacheMagic) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = std::format("Bad STPW magic 0x{:08x}", magic);
        return res;
    }

    const uint32_t stored_hcrc = read_u32_le(hdr + 124u);
    const uint32_t actual_hcrc = compute_crc32(hdr, 124u);
    if (stored_hcrc != actual_hcrc) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = std::format("STPW header CRC32 mismatch (got 0x{:08x}, expected 0x{:08x})",
                                     actual_hcrc, stored_hcrc);
        return res;
    }

    const uint32_t fmt_ver = read_u32_le(hdr + 4u);
    PrewarmCacheKey dk{};
    dk.content_hash = read_u64_le(hdr + 8u);
    dk.material_graph_hash = read_u64_le(hdr + 16u);
    dk.pipeline_state_hash = read_u64_le(hdr + 24u);
    dk.vk_vendor_id = read_u32_le(hdr + 32u);
    dk.vk_device_id = read_u32_le(hdr + 36u);
    dk.vk_driver_version = read_u32_le(hdr + 40u);
    dk.abi_version = read_u32_le(hdr + 44u);
    std::memcpy(dk.pipeline_cache_uuid.data(), hdr + 48u, kPipelineCacheUuidSize);
    res.disk_key = dk;

    if (fmt_ver != kPrewarmCacheFormatVersion || dk.abi_version != expected_key.abi_version) {
        res.status = PrewarmCacheStatus::AbiMismatch;
        res.diagnostic = std::format("STPW format/ABI mismatch (fmt={}/{}, abi={}/{})",
                                     fmt_ver, kPrewarmCacheFormatVersion,
                                     dk.abi_version, expected_key.abi_version);
        return res;
    }

    if (dk.vk_vendor_id != expected_key.vk_vendor_id ||
        dk.vk_device_id != expected_key.vk_device_id ||
        dk.vk_driver_version != expected_key.vk_driver_version) {
        res.status = PrewarmCacheStatus::DriverMismatch;
        res.diagnostic = std::format(
            "STPW driver mismatch (cache={:04x}:{:04x}:drv={:08x} vs expected={:04x}:{:04x}:drv={:08x})",
            dk.vk_vendor_id, dk.vk_device_id, dk.vk_driver_version,
            expected_key.vk_vendor_id, expected_key.vk_device_id, expected_key.vk_driver_version);
        return res;
    }

    if (dk.pipeline_cache_uuid != expected_key.pipeline_cache_uuid) {
        res.status = PrewarmCacheStatus::UuidMismatch;
        res.diagnostic = "STPW VkPhysicalDevice pipelineCacheUUID mismatch";
        return res;
    }

    if (dk.content_hash != expected_key.content_hash ||
        dk.material_graph_hash != expected_key.material_graph_hash ||
        dk.pipeline_state_hash != expected_key.pipeline_state_hash) {
        res.status = PrewarmCacheStatus::KeyMismatch;
        res.diagnostic = "STPW content/material/pipeline state hash mismatch";
        return res;
    }

    const uint64_t payload_size = read_u64_le(hdr + 64u);
    const uint64_t payload_fnv = read_u64_le(hdr + 72u);
    const uint32_t payload_crc = read_u32_le(hdr + 80u);
    const uint32_t entry_flags = read_u32_le(hdr + 84u);
    const uint32_t spv_word_count = read_u32_le(hdr + 88u);
    const uint64_t pso_blob_size = read_u64_le(hdr + 92u);

    if (payload_size == 0ULL || payload_size > kMaxPrewarmCachePayloadBytes) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = "STPW invalid payload size";
        return res;
    }
    const uint64_t actual_payload_size = static_cast<uint64_t>(blob.size() - kPrewarmCacheHeaderSize);
    if (actual_payload_size != payload_size) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = std::format("STPW payload length mismatch (actual={}, expected={})",
                                     actual_payload_size, payload_size);
        return res;
    }

    const uint64_t spv_bytes = static_cast<uint64_t>(spv_word_count) * sizeof(uint32_t);
    if (spv_bytes > payload_size || pso_blob_size > payload_size || spv_bytes + pso_blob_size != payload_size) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = "STPW sub-section sizes do not match payload length";
        return res;
    }

    const uint8_t* payload_ptr = blob.data() + kPrewarmCacheHeaderSize;
    const uint32_t actual_crc = compute_crc32(payload_ptr, static_cast<size_t>(payload_size));
    const uint64_t actual_fnv = hash_bytes(payload_ptr, static_cast<size_t>(payload_size));
    if (actual_crc != payload_crc || actual_fnv != payload_fnv) {
        res.status = PrewarmCacheStatus::CorruptOrTruncated;
        res.diagnostic = "STPW payload checksum mismatch";
        return res;
    }

    PrewarmCacheEntry entry{};
    entry.flags = entry_flags;
    if (spv_word_count > 0u) {
        if (spv_word_count < 5u) {
            res.status = PrewarmCacheStatus::CorruptOrTruncated;
            res.diagnostic = "STPW SPIR-V section truncated";
            return res;
        }
        entry.spv_words.resize(spv_word_count);
        for (uint32_t i = 0u; i < spv_word_count; ++i) {
            entry.spv_words[i] = read_u32_le(payload_ptr + static_cast<size_t>(i) * sizeof(uint32_t));
        }
        if (entry.spv_words[0] != kPrewarmSpirvMagic) {
            res.status = PrewarmCacheStatus::CorruptOrTruncated;
            res.diagnostic = "STPW SPIR-V magic mismatch";
            return res;
        }
    }
    if (pso_blob_size > 0ULL) {
        const uint8_t* pso_ptr = payload_ptr + static_cast<size_t>(spv_bytes);
        entry.pso_blob.assign(pso_ptr, pso_ptr + static_cast<size_t>(pso_blob_size));
    }

    res.entry = std::move(entry);
    res.status = PrewarmCacheStatus::Valid;
    return res;
}

PrewarmCacheLoadResult PersistentPrewarmCache::lookup(const PrewarmCacheKey& key) {
    std::filesystem::path disk_path;
    std::filesystem::path qdir;
    bool allow_quarantine = true;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
            ++stats_.hits;
            PrewarmCacheLoadResult hit{};
            hit.status = PrewarmCacheStatus::Valid;
            hit.disk_key = key;
            hit.entry = it->second.entry;
            return hit;
        }
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
            qdir = config_.cache_dir / "quarantine";
            allow_quarantine = config_.quarantine_corrupt_entries;
        }
    }

    if (!disk_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(disk_path, ec) && !ec) {
            PrewarmCacheLoadResult disk_res{};
            if (!std::filesystem::is_regular_file(disk_path, ec) || ec) {
                disk_res.status = PrewarmCacheStatus::IoError;
                disk_res.diagnostic = "Prewarm cache entry path is not a regular file";
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.misses;
                return disk_res;
            }

            const uint64_t fsize = std::filesystem::file_size(disk_path, ec);
            if (ec) {
                disk_res.status = PrewarmCacheStatus::IoError;
                disk_res.diagnostic = "Failed to stat prewarm cache file: " + ec.message();
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.misses;
                return disk_res;
            }

            if (fsize == 0ULL || fsize > kPrewarmCacheHeaderSize + kMaxPrewarmCachePayloadBytes) {
                disk_res.status = PrewarmCacheStatus::CorruptOrTruncated;
                disk_res.diagnostic = std::format("Prewarm cache file size {} out of bounds", fsize);
            } else {
                std::ifstream ifs(disk_path, std::ios::binary);
                if (!ifs.is_open()) {
                    disk_res.status = PrewarmCacheStatus::IoError;
                    disk_res.diagnostic = "Failed to open prewarm cache file";
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++stats_.misses;
                    return disk_res;
                }
                std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
                ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize));
                if (static_cast<uint64_t>(ifs.gcount()) != fsize) {
                    disk_res.status = PrewarmCacheStatus::CorruptOrTruncated;
                    disk_res.diagnostic = "Short read while loading STPW file";
                } else {
                    disk_res = deserialize_blob(bytes, key);
                }
            }

            if (disk_res.ok()) {
                MemorySlot slot{};
                slot.entry = disk_res.entry;
                slot.approx_bytes = estimate_entry_bytes(disk_res.entry);
                std::lock_guard<std::mutex> lock(mutex_);
                insert_memory_locked(key, std::move(slot));
                ++stats_.hits;
                ++stats_.disk_loads;
                return disk_res;
            }

            // Corrupt, truncated, or driver/UUID/ABI mismatched: quarantine and invalidate cleanly!
            if (allow_quarantine) {
                disk_res.quarantined_path = quarantine_corrupt_cache_file(disk_path, qdir);
                disk_res.quarantined = !disk_res.quarantined_path.empty();
            } else {
                std::filesystem::remove(disk_path, ec);
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.misses;
                ++stats_.invalidations;
                if (disk_res.quarantined) {
                    ++stats_.quarantined;
                }
            }
            return disk_res;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.misses;
    PrewarmCacheLoadResult miss{};
    miss.status = PrewarmCacheStatus::Missing;
    miss.diagnostic = "Prewarm cache entry not found";
    return miss;
}

Status PersistentPrewarmCache::store(const PrewarmCacheKey& key, const PrewarmCacheEntry& entry) {
    auto blob_res = serialize_blob(key, entry);
    if (!blob_res) {
        return std::unexpected(blob_res.error());
    }

    std::filesystem::path disk_path;
    {
        MemorySlot slot{};
        slot.entry = entry;
        slot.approx_bytes = estimate_entry_bytes(entry);
        std::lock_guard<std::mutex> lock(mutex_);
        insert_memory_locked(key, std::move(slot));
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }

    if (!disk_path.empty()) {
        if (auto st = write_bytes_atomic_durable(disk_path, *blob_res); !st) {
            return st;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.disk_writes;
    }
    return {};
}

void PersistentPrewarmCache::invalidate(const PrewarmCacheKey& key, bool remove_from_disk) {
    std::filesystem::path disk_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            lru_order_.erase(it->second.lru_it);
            if (stats_.memory_bytes >= it->second.approx_bytes) {
                stats_.memory_bytes -= it->second.approx_bytes;
            } else {
                stats_.memory_bytes = 0ULL;
            }
            entries_.erase(it);
            stats_.memory_entries = static_cast<uint64_t>(entries_.size());
        }
        ++stats_.invalidations;
        if (remove_from_disk && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }
    if (!disk_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(disk_path, ec);
    }
}

void PersistentPrewarmCache::clear(bool clear_disk) {
    std::filesystem::path dir_to_clear;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        lru_order_.clear();
        stats_.memory_entries = 0ULL;
        stats_.memory_bytes = 0ULL;
        if (clear_disk && !config_.cache_dir.empty()) {
            dir_to_clear = config_.cache_dir;
        }
    }
    if (!dir_to_clear.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(dir_to_clear, ec) && !ec) {
            for (const auto& de : std::filesystem::directory_iterator(dir_to_clear, ec)) {
                if (ec) break;
                if (de.is_regular_file(ec) && !ec && de.path().extension() == ".stpw") {
                    std::filesystem::remove(de.path(), ec);
                }
            }
        }
    }
}

void PersistentPrewarmCache::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t mem_entries = static_cast<uint64_t>(entries_.size());
    const uint64_t mem_bytes = stats_.memory_bytes;
    stats_ = PrewarmCacheStats{};
    stats_.memory_entries = mem_entries;
    stats_.memory_bytes = mem_bytes;
}

PrewarmCacheStats PersistentPrewarmCache::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

// ============================================================================
// FrameHitchTracker
// ============================================================================

FrameHitchTracker::FrameHitchTracker(double hitch_threshold_ms) noexcept
    : hitch_threshold_ms_((std::isfinite(hitch_threshold_ms) && hitch_threshold_ms > 0.0)
                              ? hitch_threshold_ms
                              : 33.33) {}

void FrameHitchTracker::set_hitch_threshold_ms(double threshold_ms) noexcept {
    if (!std::isfinite(threshold_ms) || threshold_ms <= 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    hitch_threshold_ms_ = threshold_ms;
}

double FrameHitchTracker::hitch_threshold_ms() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return hitch_threshold_ms_;
}

void FrameHitchTracker::record_frame_ms(double frame_ms) noexcept {
    if (!std::isfinite(frame_ms) || frame_ms < 0.0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ring_[write_cursor_] = frame_ms;
    write_cursor_ = (write_cursor_ + 1u) % kMaxWindowSamples;
    if (sample_count_ < kMaxWindowSamples) {
        ++sample_count_;
    }
    ++total_frames_;
    if (frame_ms > hitch_threshold_ms_) {
        ++hitch_count_;
    }
}

void FrameHitchTracker::record_main_thread_compile(double compile_ms, bool is_sync_stall) noexcept {
    const double safe_ms = (std::isfinite(compile_ms) && compile_ms >= 0.0) ? compile_ms : 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    if (safe_ms > max_main_thread_compile_ms_) {
        max_main_thread_compile_ms_ = safe_ms;
    }
    if (is_sync_stall) {
        ++sync_compile_stalls_;
    }
}

void FrameHitchTracker::reset() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    write_cursor_ = 0u;
    sample_count_ = 0u;
    total_frames_ = 0ULL;
    hitch_count_ = 0ULL;
    sync_compile_stalls_ = 0ULL;
    max_main_thread_compile_ms_ = 0.0;
}

void FrameHitchTracker::populate_stats(PipelineHitchStats& out) const noexcept {
    std::vector<double> samples;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        out.sync_compile_stalls = sync_compile_stalls_;
        out.max_main_thread_compile_ms = max_main_thread_compile_ms_;
        out.hitch_count = hitch_count_;
        out.hitch_threshold_ms = hitch_threshold_ms_;
        out.total_frames_recorded = total_frames_;
        samples.assign(ring_.begin(), ring_.begin() + static_cast<std::ptrdiff_t>(sample_count_));
    }
    if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        out.p99_frame_ms = compute_sorted_percentile(samples, 0.99);
        out.p999_frame_ms = compute_sorted_percentile(samples, 0.999);
    } else {
        out.p99_frame_ms = 0.0;
        out.p999_frame_ms = 0.0;
    }
}

// ============================================================================
// PipelinePrewarmQueue (portable std::thread + std::mutex + std::condition_variable)
// ============================================================================

size_t PipelinePrewarmQueue::DedupKeyHash::operator()(const DedupKey& k) const noexcept {
    return static_cast<size_t>(hash_combine(k.material_id, k.dedup_hash));
}

PipelinePrewarmQueue::~PipelinePrewarmQueue() noexcept {
    shutdown();
}

void PipelinePrewarmQueue::start(PipelinePrewarmQueueConfig cfg) {
    shutdown();
    cfg.worker_threads = std::clamp(cfg.worker_threads, 1u, 4u);
    if (cfg.max_queued_jobs == 0u) {
        cfg.max_queued_jobs = 512u;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    config_ = cfg;
    stopping_ = false;
    running_ = true;
    workers_.reserve(cfg.worker_threads);
    for (uint32_t i = 0u; i < cfg.worker_threads; ++i) {
        workers_.emplace_back(&PipelinePrewarmQueue::worker_loop, this);
    }
}

void PipelinePrewarmQueue::shutdown() noexcept {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!running_ && workers_.empty()) {
            completed_.clear();
            return;
        }
        stopping_ = true;
        // Cancel all active queued & in-flight jobs so workers exit promptly.
        for (auto& [jid, rec] : active_by_id_) {
            (void)jid;
            if (rec.cancel_flag) {
                rec.cancel_flag->store(true, std::memory_order_release);
            }
        }
        to_join.swap(workers_);
        cv_work_.notify_all();
    }

    for (std::thread& t : to_join) {
        if (t.joinable()) {
            t.join();
        }
    }

    std::deque<PrewarmCompletedJob> orphan_completed;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!queue_.empty()) {
            queue_.pop();
        }
        orphan_completed.swap(completed_);
        active_by_id_.clear();
        active_by_dedup_.clear();
        material_latest_gen_.clear();
        pending_live_jobs_ = 0ULL;
        in_flight_jobs_ = 0ULL;
        running_ = false;
        stopping_ = false;
        cv_idle_.notify_all();
    }
    // Destroy any unconsumed completed artifacts outside lock (invoking custom deleters cleanly).
    orphan_completed.clear();
}

bool PipelinePrewarmQueue::is_running() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_ && !stopping_;
}

PrewarmSubmitResult PipelinePrewarmQueue::submit(PrewarmJobRequest req) {
    PrewarmSubmitResult res{};
    if (!req.compile_fn) {
        return res;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_ || stopping_) {
        return res;
    }

    // 1. Deduplicate identical (material_id, dedup_hash) already queued or compiling.
    if (req.dedup_hash != 0ULL) {
        const DedupKey dk{req.material_id, req.dedup_hash};
        if (auto dit = active_by_dedup_.find(dk); dit != active_by_dedup_.end()) {
            auto ait = active_by_id_.find(dit->second);
            if (ait != active_by_id_.end() &&
                (!ait->second.cancel_flag || !ait->second.cancel_flag->load(std::memory_order_acquire))) {
                ++stats_.deduped;
                res.job_id = ait->second.job_id;
                res.material_generation = ait->second.material_generation;
                res.accepted = true;
                res.deduplicated = true;
                return res;
            }
        }
    }

    if (pending_live_jobs_ >= config_.max_queued_jobs) {
        return res;
    }

    // 2. If submitting a NEW version of an existing material_id, bump generation and supersede
    //    any older queued/in-flight jobs for that material_id so stale compiles never win!
    uint64_t mat_gen = 1ULL;
    if (req.material_id != 0ULL) {
        mat_gen = ++material_latest_gen_[req.material_id];
        for (auto& [jid, rec] : active_by_id_) {
            (void)jid;
            if (rec.material_id == req.material_id && rec.material_generation < mat_gen) {
                if (rec.cancel_flag) {
                    rec.cancel_flag->store(true, std::memory_order_release);
                }
                if (rec.dedup_hash != 0ULL) {
                    active_by_dedup_.erase(DedupKey{rec.material_id, rec.dedup_hash});
                }
                if (!rec.counted_cancelled) {
                    rec.counted_cancelled = true;
                    ++stats_.cancelled;
                }
            }
        }
    }

    auto job = std::make_shared<QueuedJob>();
    job->job_id = next_job_id_++;
    job->submit_seq = next_submit_seq_++;
    job->material_id = req.material_id;
    job->dedup_hash = req.dedup_hash;
    job->material_generation = mat_gen;
    job->priority = req.priority;
    job->alpha_blend = req.alpha_blend;
    job->debug_name = std::move(req.debug_name);
    job->cancel_flag = std::make_shared<std::atomic<bool>>(false);
    job->compile_fn = std::move(req.compile_fn);

    ActiveJobRecord rec{};
    rec.job_id = job->job_id;
    rec.material_id = job->material_id;
    rec.dedup_hash = job->dedup_hash;
    rec.material_generation = job->material_generation;
    rec.cancel_flag = job->cancel_flag;
    active_by_id_.emplace(job->job_id, std::move(rec));
    if (job->dedup_hash != 0ULL) {
        active_by_dedup_.insert_or_assign(DedupKey{job->material_id, job->dedup_hash}, job->job_id);
    }

    queue_.push(job);
    ++pending_live_jobs_;
    ++stats_.submitted;

    res.job_id = job->job_id;
    res.material_generation = job->material_generation;
    res.accepted = true;
    res.deduplicated = false;

    cv_work_.notify_one();
    return res;
}

bool PipelinePrewarmQueue::cancel_job(uint64_t job_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_by_id_.find(job_id);
    if (it == active_by_id_.end()) {
        return false;
    }
    if (it->second.cancel_flag) {
        it->second.cancel_flag->store(true, std::memory_order_release);
    }
    if (it->second.dedup_hash != 0ULL) {
        auto dit = active_by_dedup_.find(DedupKey{it->second.material_id, it->second.dedup_hash});
        if (dit != active_by_dedup_.end() && dit->second == job_id) {
            active_by_dedup_.erase(dit);
        }
    }
    if (!it->second.counted_cancelled) {
        it->second.counted_cancelled = true;
        ++stats_.cancelled;
    }
    return true;
}

uint32_t PipelinePrewarmQueue::cancel_material(uint64_t material_id) {
    if (material_id == 0ULL) {
        return 0u;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++material_latest_gen_[material_id];
    uint32_t count = 0u;
    for (auto& [jid, rec] : active_by_id_) {
        (void)jid;
        if (rec.material_id == material_id) {
            if (rec.cancel_flag) {
                rec.cancel_flag->store(true, std::memory_order_release);
            }
            if (rec.dedup_hash != 0ULL) {
                active_by_dedup_.erase(DedupKey{rec.material_id, rec.dedup_hash});
            }
            if (!rec.counted_cancelled) {
                rec.counted_cancelled = true;
                ++stats_.cancelled;
                ++count;
            }
        }
    }
    return count;
}

void PipelinePrewarmQueue::cancel_all() {
    std::deque<PrewarmCompletedJob> discarded_completed;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [jid, rec] : active_by_id_) {
            (void)jid;
            if (rec.cancel_flag) {
                rec.cancel_flag->store(true, std::memory_order_release);
            }
            if (!rec.counted_cancelled) {
                rec.counted_cancelled = true;
                ++stats_.cancelled;
            }
        }
        // Bump every tracked material generation so neither already-completed nor racing
        // in-flight jobs can ever resurrect cleared materials on a subsequent poll.
        for (auto& [mid, gen] : material_latest_gen_) {
            (void)mid;
            ++gen;
        }
        active_by_dedup_.clear();
        discarded_completed.swap(completed_);
    }
    // Destroy discarded artifacts (e.g. Vulkan VkPipeline payloads) outside mutex_.
    discarded_completed.clear();
}

size_t PipelinePrewarmQueue::poll_completed(std::vector<PrewarmCompletedJob>& out, size_t max_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t limit = (max_count == 0u) ? completed_.size() : std::min(max_count, completed_.size());
    size_t popped = 0u;
    while (popped < limit && !completed_.empty()) {
        out.push_back(std::move(completed_.front()));
        completed_.pop_front();
        ++popped;
    }
    return popped;
}

bool PipelinePrewarmQueue::wait_idle(uint32_t timeout_ms) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto is_idle = [&]() noexcept {
        return pending_live_jobs_ == 0ULL && in_flight_jobs_ == 0ULL;
    };
    if (timeout_ms == 0u) {
        cv_idle_.wait(lock, is_idle);
        return true;
    }
    return cv_idle_.wait_for(lock, std::chrono::milliseconds(timeout_ms), is_idle);
}

size_t PipelinePrewarmQueue::pending_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<size_t>(pending_live_jobs_ + in_flight_jobs_);
}

size_t PipelinePrewarmQueue::completed_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return completed_.size();
}

uint64_t PipelinePrewarmQueue::latest_material_generation(uint64_t material_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = material_latest_gen_.find(material_id);
    return (it != material_latest_gen_.end()) ? it->second : 0ULL;
}

PrewarmQueueStats PipelinePrewarmQueue::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PrewarmQueueStats s = stats_;
    s.pending = pending_live_jobs_;
    s.in_flight = in_flight_jobs_;
    return s;
}

void PipelinePrewarmQueue::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_ = PrewarmQueueStats{};
}

void PipelinePrewarmQueue::worker_loop() {
    for (;;) {
        std::shared_ptr<QueuedJob> job;
        bool pre_cancelled = false;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_work_.wait(lock, [&]() noexcept {
                return stopping_ || !queue_.empty();
            });
            if (stopping_) {
                return;
            }
            if (queue_.empty()) {
                continue;
            }
            job = queue_.top();
            queue_.pop();
            pre_cancelled = (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire));
            if (pre_cancelled) {
                // Release what the callback holds outside mutex_, and while the job still counts as pending:
                // after wait_idle() the caller may destroy things that it refers to.
                lock.unlock();
                job->compile_fn = nullptr;
                lock.lock();
            }
            if (pending_live_jobs_ > 0ULL) {
                --pending_live_jobs_;
            }
            if (pre_cancelled) {
                active_by_id_.erase(job->job_id);
                if (job->dedup_hash != 0ULL) {
                    auto dit = active_by_dedup_.find(DedupKey{job->material_id, job->dedup_hash});
                    if (dit != active_by_dedup_.end() && dit->second == job->job_id) {
                        active_by_dedup_.erase(dit);
                    }
                }
                PrewarmCompletedJob cj{};
                cj.job_id = job->job_id;
                cj.material_id = job->material_id;
                cj.dedup_hash = job->dedup_hash;
                cj.material_generation = job->material_generation;
                cj.alpha_blend = job->alpha_blend;
                cj.cancelled = true;
                if (job->material_id != 0ULL) {
                    auto git = material_latest_gen_.find(job->material_id);
                    cj.superseded = (git != material_latest_gen_.end() && git->second > job->material_generation);
                }
                cj.debug_name = std::move(job->debug_name);
                cj.result = std::unexpected(make_error(ErrorCode::Internal, "Prewarm job cancelled before start"));
                completed_.push_back(std::move(cj));
                if (pending_live_jobs_ == 0ULL && in_flight_jobs_ == 0ULL) {
                    cv_idle_.notify_all();
                }
                continue;
            }
            ++in_flight_jobs_;
        }

        // Execute compile_fn completely outside mutex_!
        const auto t0 = std::chrono::steady_clock::now();
        Result<PrewarmJobArtifact> compile_res =
            std::unexpected(make_error(ErrorCode::Internal, "Missing prewarm compile callback"));
        try {
            compile_res = job->compile_fn(*job->cancel_flag);
        } catch (const std::exception& ex) {
            compile_res = std::unexpected(make_error(
                ErrorCode::Internal,
                std::string("Prewarm worker exception: ") + ex.what()));
        } catch (...) {
            compile_res = std::unexpected(make_error(
                ErrorCode::Internal,
                "Prewarm worker unknown exception"));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        job->compile_fn = nullptr; // releases its captures before the job counts as done

        {
            std::unique_lock<std::mutex> lock(mutex_);
            // Load cancellation flag strictly INSIDE mutex_ so a concurrent cancel_job() /
            // cancel_material() / cancel_all() is serialized with completion and can never race.
            const bool was_cancelled =
                (job->cancel_flag && job->cancel_flag->load(std::memory_order_acquire));
            bool is_superseded = false;
            if (job->material_id != 0ULL) {
                auto git = material_latest_gen_.find(job->material_id);
                is_superseded = (git != material_latest_gen_.end() && git->second > job->material_generation);
            }
            if (was_cancelled || is_superseded) {
                // Destroy the artifact outside mutex_, but while the job still counts as in flight: after
                // wait_idle() the caller may destroy the device that a discarded pipeline belongs to.
                lock.unlock();
                compile_res = std::unexpected(make_error(ErrorCode::Internal, "Prewarm job superseded or cancelled"));
                lock.lock();
            }

            if (in_flight_jobs_ > 0ULL) {
                --in_flight_jobs_;
            }
            active_by_id_.erase(job->job_id);
            if (job->dedup_hash != 0ULL) {
                auto dit = active_by_dedup_.find(DedupKey{job->material_id, job->dedup_hash});
                if (dit != active_by_dedup_.end() && dit->second == job->job_id) {
                    active_by_dedup_.erase(dit);
                }
            }

            stats_.total_bg_compile_ms += elapsed_ms;

            if (was_cancelled || is_superseded) {
                PrewarmCompletedJob cj{};
                cj.job_id = job->job_id;
                cj.material_id = job->material_id;
                cj.dedup_hash = job->dedup_hash;
                cj.material_generation = job->material_generation;
                cj.alpha_blend = job->alpha_blend;
                cj.cancelled = was_cancelled;
                cj.superseded = is_superseded;
                cj.bg_compile_ms = elapsed_ms;
                cj.debug_name = std::move(job->debug_name);
                cj.result = std::move(compile_res);
                completed_.push_back(std::move(cj));
            } else {
                if (compile_res.has_value()) {
                    ++stats_.completed;
                } else {
                    ++stats_.failed;
                }
                PrewarmCompletedJob cj{};
                cj.job_id = job->job_id;
                cj.material_id = job->material_id;
                cj.dedup_hash = job->dedup_hash;
                cj.material_generation = job->material_generation;
                cj.alpha_blend = job->alpha_blend;
                cj.cancelled = false;
                cj.superseded = false;
                cj.bg_compile_ms = elapsed_ms;
                cj.debug_name = std::move(job->debug_name);
                cj.result = std::move(compile_res);
                completed_.push_back(std::move(cj));
            }

            if (pending_live_jobs_ == 0ULL && in_flight_jobs_ == 0ULL) {
                cv_idle_.notify_all();
            }
        }
    }
}

} // namespace stratum::rhi
