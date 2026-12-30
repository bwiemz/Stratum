#include "stratum/rhi/shader_cache.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/pipeline_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <fstream>
#include <system_error>

namespace stratum::rhi {

namespace {

constexpr uint32_t kMaxVecElements = 65536u;
constexpr uint32_t kMaxStringBytes = 16u * 1024u * 1024u;

void write_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void write_string(std::vector<uint8_t>& buf, std::string_view sv) {
    write_u32(buf, static_cast<uint32_t>(sv.size()));
    if (!sv.empty()) {
        const size_t old_sz = buf.size();
        buf.resize(old_sz + sv.size());
        std::memcpy(buf.data() + old_sz, sv.data(), sv.size());
    }
}

void write_u32_at(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void write_u64_at(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

[[nodiscard]] uint32_t read_u32_at(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

[[nodiscard]] uint64_t read_u64_at(const uint8_t* src) noexcept {
    uint64_t v = 0u;
    for (size_t i = 0u; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

class BinaryReader {
public:
    explicit BinaryReader(std::span<const uint8_t> data) noexcept : data_(data) {}

    [[nodiscard]] bool read_u8(uint8_t& out) noexcept {
        if (pos_ + 1u > data_.size()) {
            return false;
        }
        out = data_[pos_++];
        return true;
    }

    [[nodiscard]] bool read_u32(uint32_t& out) noexcept {
        if (pos_ + 4u > data_.size()) {
            return false;
        }
        out = read_u32_at(data_.data() + pos_);
        pos_ += 4u;
        return true;
    }

    [[nodiscard]] bool read_string(std::string& out) {
        uint32_t len = 0u;
        if (!read_u32(len) || len > kMaxStringBytes) {
            return false;
        }
        if (len > data_.size() - pos_) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(data_.data() + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return true;
    }

    [[nodiscard]] bool at_end() const noexcept { return pos_ == data_.size(); }

private:
    std::span<const uint8_t> data_;
    size_t pos_ = 0u;
};

void write_type_desc(std::vector<uint8_t>& buf, const SpirvTypeDesc& td) {
    write_u8(buf, static_cast<uint8_t>(td.scalar));
    write_u32(buf, td.bit_width);
    write_u32(buf, td.vector_size);
    write_u32(buf, td.matrix_cols);
    write_u32(buf, td.array_size);
    write_string(buf, td.struct_name);
}

[[nodiscard]] bool read_type_desc(BinaryReader& r, SpirvTypeDesc& td) {
    uint8_t sk = 0u;
    if (!r.read_u8(sk) || sk > static_cast<uint8_t>(SpirvScalarKind::Struct)) {
        return false;
    }
    td.scalar = static_cast<SpirvScalarKind>(sk);
    return r.read_u32(td.bit_width) &&
           r.read_u32(td.vector_size) &&
           r.read_u32(td.matrix_cols) &&
           r.read_u32(td.array_size) &&
           r.read_string(td.struct_name);
}

void write_struct_member(std::vector<uint8_t>& buf, const SpirvStructMember& m) {
    write_string(buf, m.name);
    write_type_desc(buf, m.type);
    write_u32(buf, m.offset);
    write_u32(buf, m.size_bytes);
}

[[nodiscard]] bool read_struct_member(BinaryReader& r, SpirvStructMember& m) {
    return r.read_string(m.name) &&
           read_type_desc(r, m.type) &&
           r.read_u32(m.offset) &&
           r.read_u32(m.size_bytes);
}

void write_stage_io(std::vector<uint8_t>& buf, const SpirvStageIo& io) {
    write_string(buf, io.name);
    write_u32(buf, io.location);
    write_type_desc(buf, io.type);
    write_u8(buf, io.is_flat ? 1u : 0u);
}

[[nodiscard]] bool read_stage_io(BinaryReader& r, SpirvStageIo& io) {
    uint8_t flat = 0u;
    if (!r.read_string(io.name) ||
        !r.read_u32(io.location) ||
        !read_type_desc(r, io.type) ||
        !r.read_u8(flat)) {
        return false;
    }
    io.is_flat = (flat != 0u);
    return true;
}

void write_resource_binding(std::vector<uint8_t>& buf, const SpirvResourceBinding& b) {
    write_string(buf, b.name);
    write_string(buf, b.type_name);
    write_u32(buf, b.set);
    write_u32(buf, b.binding);
    write_u8(buf, static_cast<uint8_t>(b.kind));
    write_u32(buf, b.array_size);
    write_u8(buf, b.readonly ? 1u : 0u);
    write_u8(buf, b.writeonly ? 1u : 0u);
    write_u8(buf, static_cast<uint8_t>(b.image_dim));
    write_u8(buf, b.image_arrayed ? 1u : 0u);
    write_u32(buf, b.image_format);
    write_u8(buf, static_cast<uint8_t>(b.image_scalar));
    write_u32(buf, b.block_size_bytes);
    write_u32(buf, static_cast<uint32_t>(b.members.size()));
    for (const SpirvStructMember& m : b.members) {
        write_struct_member(buf, m);
    }
}

[[nodiscard]] bool read_resource_binding(BinaryReader& r, SpirvResourceBinding& b) {
    uint8_t kind_u8 = 0u;
    uint8_t ro_u8 = 0u;
    uint8_t wo_u8 = 0u;
    uint8_t dim_u8 = 0u;
    uint8_t arr_u8 = 0u;
    uint8_t img_sc_u8 = 0u;
    uint32_t member_count = 0u;
    if (!r.read_string(b.name) ||
        !r.read_string(b.type_name) ||
        !r.read_u32(b.set) ||
        !r.read_u32(b.binding) ||
        !r.read_u8(kind_u8) ||
        kind_u8 > static_cast<uint8_t>(SpirvResourceKind::AccelerationStructure) ||
        !r.read_u32(b.array_size) ||
        !r.read_u8(ro_u8) ||
        !r.read_u8(wo_u8) ||
        !r.read_u8(dim_u8) ||
        dim_u8 > static_cast<uint8_t>(SpirvImageDim::Cube) ||
        !r.read_u8(arr_u8) ||
        !r.read_u32(b.image_format) ||
        !r.read_u8(img_sc_u8) ||
        img_sc_u8 > static_cast<uint8_t>(SpirvScalarKind::Struct) ||
        !r.read_u32(b.block_size_bytes) ||
        !r.read_u32(member_count) ||
        member_count > kMaxVecElements) {
        return false;
    }
    b.kind = static_cast<SpirvResourceKind>(kind_u8);
    b.readonly = (ro_u8 != 0u);
    b.writeonly = (wo_u8 != 0u);
    b.image_dim = static_cast<SpirvImageDim>(dim_u8);
    b.image_arrayed = (arr_u8 != 0u);
    b.image_scalar = static_cast<SpirvScalarKind>(img_sc_u8);
    b.members.resize(member_count);
    for (uint32_t i = 0u; i < member_count; ++i) {
        if (!read_struct_member(r, b.members[i])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] Result<std::vector<uint8_t>> wrap_stsc_envelope(
    const ShaderCacheKey& key,
    std::span<const uint8_t> payload) {
    if (payload.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty STSC payload"));
    }
    if (payload.size() > kMaxShaderCachePayloadBytes) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "STSC payload exceeds size limit"));
    }

    std::vector<uint8_t> out(kShaderCacheHeaderSize + payload.size(), 0u);
    uint8_t* hdr = out.data();
    const uint64_t payload_fnv = hash_bytes(payload.data(), payload.size());
    const uint32_t payload_crc = compute_crc32(payload.data(), payload.size());

    write_u32_at(hdr + 0u, kShaderCacheMagic);
    write_u32_at(hdr + 4u, kShaderCacheFormatVersion);
    write_u64_at(hdr + 8u, key.source_hash);
    write_u64_at(hdr + 16u, key.options_hash);
    write_u32_at(hdr + 24u, key.compiler_abi_version);
    hdr[28u] = static_cast<uint8_t>(key.stage);
    hdr[29u] = key.target_backend;
    hdr[30u] = static_cast<uint8_t>(key.kind);
    hdr[31u] = 0u;
    write_u64_at(hdr + 32u, static_cast<uint64_t>(payload.size()));
    write_u64_at(hdr + 40u, payload_fnv);
    write_u32_at(hdr + 48u, payload_crc);
    write_u32_at(hdr + 52u, 0u);
    write_u32_at(hdr + 56u, 0u);
    const uint32_t hcrc = compute_crc32(hdr, 60u);
    write_u32_at(hdr + 60u, hcrc);

    std::memcpy(out.data() + kShaderCacheHeaderSize, payload.data(), payload.size());
    return out;
}

[[nodiscard]] Result<std::span<const uint8_t>> validate_stsc_envelope(
    std::span<const uint8_t> blob,
    const ShaderCacheKey& expected_key) {
    if (blob.size() < kShaderCacheHeaderSize) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC blob truncated"));
    }
    const uint8_t* hdr = blob.data();
    const uint32_t magic = read_u32_at(hdr + 0u);
    if (magic != kShaderCacheMagic) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid STSC magic"));
    }
    const uint32_t ver = read_u32_at(hdr + 4u);
    if (ver != kShaderCacheFormatVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unsupported STSC version"));
    }
    const uint32_t stored_hcrc = read_u32_at(hdr + 60u);
    if (compute_crc32(hdr, 60u) != stored_hcrc) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC header CRC32 mismatch"));
    }

    ShaderCacheKey disk_key{};
    disk_key.source_hash = read_u64_at(hdr + 8u);
    disk_key.options_hash = read_u64_at(hdr + 16u);
    disk_key.compiler_abi_version = read_u32_at(hdr + 24u);
    disk_key.stage = static_cast<ShaderStage>(hdr[28u]);
    disk_key.target_backend = hdr[29u];
    disk_key.kind = static_cast<ShaderCacheEntryKind>(hdr[30u]);

    if (!(disk_key == expected_key)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC key mismatch"));
    }

    const uint64_t payload_sz = read_u64_at(hdr + 32u);
    if (payload_sz == 0u || payload_sz > kMaxShaderCachePayloadBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid STSC payload size"));
    }
    if (static_cast<uint64_t>(blob.size() - kShaderCacheHeaderSize) != payload_sz) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC payload size mismatch"));
    }

    const std::span<const uint8_t> payload = blob.subspan(kShaderCacheHeaderSize, static_cast<size_t>(payload_sz));
    const uint64_t stored_fnv = read_u64_at(hdr + 40u);
    const uint32_t stored_crc = read_u32_at(hdr + 48u);
    if (compute_crc32(payload.data(), payload.size()) != stored_crc ||
        hash_bytes(payload.data(), payload.size()) != stored_fnv) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC payload checksum mismatch"));
    }
    return payload;
}

[[nodiscard]] uint64_t estimate_cross_result_bytes(const ShaderCrossResult& r) noexcept {
    uint64_t total = sizeof(ShaderCrossResult) + r.source.size() + r.reflection.entry_point.size();
    total += r.reflection.capabilities.size() * sizeof(uint32_t);
    for (const SpirvStageIo& io : r.reflection.inputs) {
        total += sizeof(SpirvStageIo) + io.name.size() + io.type.struct_name.size();
    }
    for (const SpirvStageIo& io : r.reflection.outputs) {
        total += sizeof(SpirvStageIo) + io.name.size() + io.type.struct_name.size();
    }
    for (const SpirvStructDef& sd : r.reflection.struct_defs) {
        total += sizeof(SpirvStructDef) + sd.name.size();
        for (const SpirvStructMember& m : sd.members) {
            total += sizeof(SpirvStructMember) + m.name.size() + m.type.struct_name.size();
        }
    }
    for (const SpirvResourceBinding& b : r.reflection.bindings) {
        total += sizeof(SpirvResourceBinding) + b.name.size() + b.type_name.size();
        for (const SpirvStructMember& m : b.members) {
            total += sizeof(SpirvStructMember) + m.name.size() + m.type.struct_name.size();
        }
    }
    if (r.reflection.push_constants.has_value()) {
        total += sizeof(SpirvPushConstantBlock) + r.reflection.push_constants->name.size();
        for (const SpirvStructMember& m : r.reflection.push_constants->members) {
            total += sizeof(SpirvStructMember) + m.name.size() + m.type.struct_name.size();
        }
    }
    for (const TargetBindingSlot& s : r.remapped_bindings) {
        total += sizeof(TargetBindingSlot) + s.name.size();
    }
    return total;
}

[[nodiscard]] Result<std::vector<uint8_t>> read_file_bytes_bounded(
    const std::filesystem::path& path,
    uint64_t max_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Cache entry missing"));
    }
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to stat cache entry"));
    }
    if (fsz == 0u || fsz > max_bytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Cache entry size out of bounds"));
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to open cache entry"));
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
    ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsz));
    if (static_cast<uint64_t>(ifs.gcount()) != fsz) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Short read on cache entry"));
    }
    return bytes;
}

[[nodiscard]] Status write_file_bytes_atomic(
    const std::filesystem::path& path,
    std::span<const uint8_t> bytes) {
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to create shader cache dir"));
        }
    }
    static std::atomic<uint64_t> s_seq{0u};
    const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmp_path = path;
    tmp_path += std::format(".tmp.{}.{}", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to create temp shader cache file"));
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write temp shader cache file"));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp_path, path); !st) {
        std::filesystem::remove(tmp_path, ec);
        return st;
    }
    return {};
}

} // namespace

size_t ShaderCacheKeyHash::operator()(const ShaderCacheKey& key) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, key.source_hash);
    h = hash_combine(h, static_cast<uint64_t>(key.stage));
    h = hash_combine(h, static_cast<uint64_t>(key.target_backend));
    h = hash_combine(h, static_cast<uint64_t>(key.kind));
    h = hash_combine(h, static_cast<uint64_t>(key.compiler_abi_version));
    h = hash_combine(h, key.options_hash);
    return static_cast<size_t>(h);
}

uint64_t compute_shader_cross_options_hash(const ShaderCrossOptions& opts) noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, static_cast<uint64_t>(opts.target));
    h = hash_combine(h, static_cast<uint64_t>(opts.gl_set_stride));
    h = hash_combine(h, static_cast<uint64_t>(opts.gl_push_constant_slot));
    h = hash_combine(h, static_cast<uint64_t>(opts.msl_vertex_buffer_base));
    h = hash_combine(h, opts.emit_entry_stub ? 1ULL : 0ULL);
    return h;
}

ShaderCacheKey make_shader_cross_cache_key(
    std::span<const uint32_t> spv_words,
    ShaderStage stage,
    const ShaderCrossOptions& opts,
    uint32_t compiler_abi_version) noexcept {
    ShaderCacheKey key{};
    key.source_hash = hash_bytes(spv_words.data(), spv_words.size() * sizeof(uint32_t));
    key.stage = stage;
    key.target_backend = static_cast<uint8_t>(opts.target);
    key.kind = ShaderCacheEntryKind::CrossCompiled;
    key.compiler_abi_version = compiler_abi_version;
    key.options_hash = compute_shader_cross_options_hash(opts);
    return key;
}

ShaderCacheKey make_material_spv_cache_key(
    std::string_view glsl_source,
    uint8_t target_backend,
    uint64_t options_hash,
    uint32_t compiler_abi_version) noexcept {
    ShaderCacheKey key{};
    key.source_hash = fnv1a_64(glsl_source);
    key.stage = ShaderStage::Fragment;
    key.target_backend = target_backend;
    key.kind = ShaderCacheEntryKind::MaterialSpv;
    key.compiler_abi_version = compiler_abi_version;
    key.options_hash = options_hash;
    return key;
}

ShaderCache::ShaderCache() = default;

ShaderCache::ShaderCache(ShaderCacheConfig cfg)
    : config_(std::move(cfg)) {}

void ShaderCache::configure(ShaderCacheConfig cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = std::move(cfg);
    evict_memory_locked();
}

void ShaderCache::set_cache_dir(std::filesystem::path cache_dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.cache_dir = std::move(cache_dir);
    config_.enable_disk_persistence = !config_.cache_dir.empty();
}

ShaderCacheConfig ShaderCache::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

std::filesystem::path ShaderCache::compute_entry_path(
    const std::filesystem::path& cache_dir,
    const ShaderCacheKey& key) {
    if (cache_dir.empty()) {
        return {};
    }
    uint64_t h1 = kFnv1a64OffsetBasis;
    h1 = hash_combine(h1, key.source_hash);
    h1 = hash_combine(h1, key.options_hash);
    h1 = hash_combine(h1, static_cast<uint64_t>(key.compiler_abi_version));
    uint64_t h2 = kFnv1a64OffsetBasis ^ 0xA5A5A5A55A5A5A5AULL;
    h2 = hash_combine(h2, static_cast<uint64_t>(key.stage));
    h2 = hash_combine(h2, static_cast<uint64_t>(key.target_backend));
    h2 = hash_combine(h2, static_cast<uint64_t>(key.kind));
    h2 = hash_combine(h2, key.source_hash ^ (key.options_hash * 0x9E3779B97F4A7C15ULL));
    return cache_dir / std::format("{:016x}_{:016x}.stsc", h1, h2);
}

std::filesystem::path ShaderCache::entry_file_path(const ShaderCacheKey& key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return compute_entry_path(config_.cache_dir, key);
}

void ShaderCache::evict_memory_locked() noexcept {
    const size_t max_entries = config_.max_memory_entries;
    const uint64_t max_bytes = config_.max_memory_bytes;
    while (!lru_order_.empty() &&
           ((max_entries > 0u && entries_.size() > max_entries) ||
            (max_bytes > 0u && stats_.cached_bytes > max_bytes))) {
        const ShaderCacheKey victim_key = lru_order_.back();
        lru_order_.pop_back();
        if (auto it = entries_.find(victim_key); it != entries_.end()) {
            if (stats_.cached_bytes >= it->second.approx_bytes) {
                stats_.cached_bytes -= it->second.approx_bytes;
            } else {
                stats_.cached_bytes = 0u;
            }
            entries_.erase(it);
            ++stats_.evictions;
        }
    }
    stats_.cached_entries = static_cast<uint64_t>(entries_.size());
}

void ShaderCache::insert_memory_locked(const ShaderCacheKey& key, MemoryEntry&& entry) {
    if (config_.max_memory_entries == 0u ||
        (config_.max_memory_bytes > 0u && entry.approx_bytes > config_.max_memory_bytes)) {
        return;
    }

    if (auto it = entries_.find(key); it != entries_.end()) {
        lru_order_.erase(it->second.lru_it);
        if (stats_.cached_bytes >= it->second.approx_bytes) {
            stats_.cached_bytes -= it->second.approx_bytes;
        } else {
            stats_.cached_bytes = 0u;
        }
        entries_.erase(it);
    }

    lru_order_.push_front(key);
    entry.lru_it = lru_order_.begin();
    stats_.cached_bytes += entry.approx_bytes;
    entries_.emplace(key, std::move(entry));
    evict_memory_locked();
}

void ShaderCache::maybe_enforce_disk_budget(
    const std::filesystem::path& cache_dir,
    uint64_t max_disk_bytes,
    const std::filesystem::path& keep_path) {
    if (cache_dir.empty() || max_disk_bytes == 0u) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(cache_dir, ec) || ec) {
        return;
    }

    struct DiskFile {
        std::filesystem::path path;
        uint64_t size = 0u;
        std::filesystem::file_time_type mtime{};
    };
    std::vector<DiskFile> files;
    uint64_t total_bytes = 0u;

    for (const auto& de : std::filesystem::directory_iterator(cache_dir, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec) || ec) continue;
        if (de.path().extension() != ".stsc") continue;
        const uint64_t fsz = de.file_size(ec);
        if (ec) continue;
        const auto mt = de.last_write_time(ec);
        if (ec) continue;
        total_bytes += fsz;
        files.push_back(DiskFile{de.path(), fsz, mt});
    }

    if (total_bytes <= max_disk_bytes) {
        return;
    }

    std::sort(files.begin(), files.end(),
              [](const DiskFile& a, const DiskFile& b) { return a.mtime < b.mtime; });

    for (const DiskFile& f : files) {
        if (total_bytes <= max_disk_bytes) {
            break;
        }
        if (f.path == keep_path) {
            continue;
        }
        std::filesystem::remove(f.path, ec);
        if (!ec) {
            total_bytes = (total_bytes >= f.size) ? (total_bytes - f.size) : 0u;
        }
    }
}

Result<std::vector<uint8_t>> ShaderCache::serialize_cross_blob(
    const ShaderCacheKey& key,
    const ShaderCrossResult& result) {
    std::vector<uint8_t> payload;
    payload.reserve(result.source.size() + 256u);

    write_u8(payload, static_cast<uint8_t>(result.target));
    write_string(payload, result.source);

    const SpirvReflection& r = result.reflection;
    write_u32(payload, r.spirv_version_major);
    write_u32(payload, r.spirv_version_minor);
    write_u32(payload, r.generator_id);
    write_u32(payload, r.id_bound);
    write_u8(payload, static_cast<uint8_t>(r.stage));
    write_string(payload, r.entry_point);
    write_u32(payload, r.local_size[0]);
    write_u32(payload, r.local_size[1]);
    write_u32(payload, r.local_size[2]);

    write_u32(payload, static_cast<uint32_t>(r.capabilities.size()));
    for (uint32_t cap : r.capabilities) {
        write_u32(payload, cap);
    }

    write_u32(payload, static_cast<uint32_t>(r.inputs.size()));
    for (const SpirvStageIo& io : r.inputs) {
        write_stage_io(payload, io);
    }

    write_u32(payload, static_cast<uint32_t>(r.outputs.size()));
    for (const SpirvStageIo& io : r.outputs) {
        write_stage_io(payload, io);
    }

    write_u32(payload, static_cast<uint32_t>(r.struct_defs.size()));
    for (const SpirvStructDef& sd : r.struct_defs) {
        write_string(payload, sd.name);
        write_u32(payload, sd.size_bytes);
        write_u32(payload, static_cast<uint32_t>(sd.members.size()));
        for (const SpirvStructMember& m : sd.members) {
            write_struct_member(payload, m);
        }
    }

    write_u32(payload, static_cast<uint32_t>(r.bindings.size()));
    for (const SpirvResourceBinding& b : r.bindings) {
        write_resource_binding(payload, b);
    }

    write_u8(payload, r.push_constants.has_value() ? 1u : 0u);
    if (r.push_constants.has_value()) {
        write_string(payload, r.push_constants->name);
        write_u32(payload, r.push_constants->size_bytes);
        write_u32(payload, static_cast<uint32_t>(r.push_constants->members.size()));
        for (const SpirvStructMember& m : r.push_constants->members) {
            write_struct_member(payload, m);
        }
    }

    write_u32(payload, static_cast<uint32_t>(result.remapped_bindings.size()));
    for (const TargetBindingSlot& s : result.remapped_bindings) {
        write_string(payload, s.name);
        write_u32(payload, s.vk_set);
        write_u32(payload, s.vk_binding);
        write_u8(payload, static_cast<uint8_t>(s.kind));
        write_u32(payload, s.target_index);
        write_u32(payload, s.target_space);
        write_u8(payload, static_cast<uint8_t>(s.hlsl_register_kind));
    }

    write_u8(payload, result.decompiled_body ? 1u : 0u);
    write_u32(payload, result.translated_instruction_count);

    return wrap_stsc_envelope(key, payload);
}

Result<ShaderCrossResult> ShaderCache::deserialize_cross_blob(
    std::span<const uint8_t> blob,
    const ShaderCacheKey& expected_key) {
    auto payload_res = validate_stsc_envelope(blob, expected_key);
    if (!payload_res) {
        return std::unexpected(payload_res.error());
    }

    BinaryReader r(*payload_res);
    ShaderCrossResult out{};

    uint8_t target_u8 = 0u;
    if (!r.read_u8(target_u8) || target_u8 > static_cast<uint8_t>(ShaderTargetLanguage::Wgsl)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC target language"));
    }
    out.target = static_cast<ShaderTargetLanguage>(target_u8);
    if (!r.read_string(out.source) || out.source.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC shader source"));
    }

    SpirvReflection& refl = out.reflection;
    uint8_t stage_u8 = 0u;
    if (!r.read_u32(refl.spirv_version_major) ||
        !r.read_u32(refl.spirv_version_minor) ||
        !r.read_u32(refl.generator_id) ||
        !r.read_u32(refl.id_bound) ||
        !r.read_u8(stage_u8) ||
        stage_u8 > static_cast<uint8_t>(ShaderStage::ClosestHit) ||
        !r.read_string(refl.entry_point) ||
        !r.read_u32(refl.local_size[0]) ||
        !r.read_u32(refl.local_size[1]) ||
        !r.read_u32(refl.local_size[2])) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC reflection header"));
    }
    refl.stage = static_cast<ShaderStage>(stage_u8);

    uint32_t cap_count = 0u;
    if (!r.read_u32(cap_count) || cap_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC capability count"));
    }
    refl.capabilities.resize(cap_count);
    for (uint32_t i = 0u; i < cap_count; ++i) {
        if (!r.read_u32(refl.capabilities[i])) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC capabilities"));
        }
    }

    uint32_t in_count = 0u;
    if (!r.read_u32(in_count) || in_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC input count"));
    }
    refl.inputs.resize(in_count);
    for (uint32_t i = 0u; i < in_count; ++i) {
        if (!read_stage_io(r, refl.inputs[i])) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC input"));
        }
    }

    uint32_t out_count = 0u;
    if (!r.read_u32(out_count) || out_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC output count"));
    }
    refl.outputs.resize(out_count);
    for (uint32_t i = 0u; i < out_count; ++i) {
        if (!read_stage_io(r, refl.outputs[i])) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC output"));
        }
    }

    uint32_t sd_count = 0u;
    if (!r.read_u32(sd_count) || sd_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC struct def count"));
    }
    refl.struct_defs.resize(sd_count);
    for (uint32_t i = 0u; i < sd_count; ++i) {
        SpirvStructDef& sd = refl.struct_defs[i];
        uint32_t mc = 0u;
        if (!r.read_string(sd.name) || !r.read_u32(sd.size_bytes) ||
            !r.read_u32(mc) || mc > kMaxVecElements) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC struct def header"));
        }
        sd.members.resize(mc);
        for (uint32_t mi = 0u; mi < mc; ++mi) {
            if (!read_struct_member(r, sd.members[mi])) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC struct def member"));
            }
        }
    }

    uint32_t bind_count = 0u;
    if (!r.read_u32(bind_count) || bind_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC binding count"));
    }
    refl.bindings.resize(bind_count);
    for (uint32_t i = 0u; i < bind_count; ++i) {
        if (!read_resource_binding(r, refl.bindings[i])) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC binding"));
        }
    }

    uint8_t has_pc = 0u;
    if (!r.read_u8(has_pc)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC push constant flag"));
    }
    if (has_pc != 0u) {
        SpirvPushConstantBlock pc{};
        uint32_t pc_members = 0u;
        if (!r.read_string(pc.name) ||
            !r.read_u32(pc.size_bytes) ||
            !r.read_u32(pc_members) ||
            pc_members > kMaxVecElements) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC push constant header"));
        }
        pc.members.resize(pc_members);
        for (uint32_t i = 0u; i < pc_members; ++i) {
            if (!read_struct_member(r, pc.members[i])) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC push constant member"));
            }
        }
        refl.push_constants = std::move(pc);
    }

    uint32_t remap_count = 0u;
    if (!r.read_u32(remap_count) || remap_count > kMaxVecElements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC remapped binding count"));
    }
    out.remapped_bindings.resize(remap_count);
    for (uint32_t i = 0u; i < remap_count; ++i) {
        TargetBindingSlot& s = out.remapped_bindings[i];
        uint8_t k_u8 = 0u;
        uint8_t reg_u8 = 0u;
        if (!r.read_string(s.name) ||
            !r.read_u32(s.vk_set) ||
            !r.read_u32(s.vk_binding) ||
            !r.read_u8(k_u8) ||
            k_u8 > static_cast<uint8_t>(SpirvResourceKind::AccelerationStructure) ||
            !r.read_u32(s.target_index) ||
            !r.read_u32(s.target_space) ||
            !r.read_u8(reg_u8)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC remapped binding"));
        }
        s.kind = static_cast<SpirvResourceKind>(k_u8);
        s.hlsl_register_kind = static_cast<char>(reg_u8);
    }

    uint8_t decomp_u8 = 0u;
    if (!r.read_u8(decomp_u8) || !r.read_u32(out.translated_instruction_count)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Corrupt STSC decompile metadata"));
    }
    out.decompiled_body = (decomp_u8 != 0u);

    if (!r.at_end()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Trailing bytes in STSC cross payload"));
    }
    return out;
}

Result<std::vector<uint8_t>> ShaderCache::serialize_material_spv_blob(
    const ShaderCacheKey& key,
    std::span<const uint32_t> spv_words) {
    if (spv_words.size() < 5u || spv_words[0] != ShaderCrossCompiler::kSpirvMagic) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SPIR-V words for STSC cache"));
    }
    size_t byte_len = 0u;
    if (!core::checked_mul<size_t>(spv_words.size(), sizeof(uint32_t), byte_len) ||
        byte_len + 4u > kMaxShaderCachePayloadBytes) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SPIR-V payload exceeds STSC limit"));
    }

    std::vector<uint8_t> payload;
    payload.reserve(4u + byte_len);
    write_u32(payload, static_cast<uint32_t>(spv_words.size()));
    for (uint32_t w : spv_words) {
        write_u32(payload, w);
    }
    return wrap_stsc_envelope(key, payload);
}

Result<std::vector<uint32_t>> ShaderCache::deserialize_material_spv_blob(
    std::span<const uint8_t> blob,
    const ShaderCacheKey& expected_key) {
    auto payload_res = validate_stsc_envelope(blob, expected_key);
    if (!payload_res) {
        return std::unexpected(payload_res.error());
    }

    BinaryReader r(*payload_res);
    uint32_t word_count = 0u;
    if (!r.read_u32(word_count) || word_count < 5u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid STSC SPIR-V word count"));
    }
    size_t expected_bytes = 0u;
    if (!core::checked_mul<size_t>(static_cast<size_t>(word_count), sizeof(uint32_t), expected_bytes) ||
        expected_bytes + 4u != payload_res->size()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "STSC SPIR-V byte length mismatch"));
    }

    std::vector<uint32_t> words(word_count);
    for (uint32_t i = 0u; i < word_count; ++i) {
        if (!r.read_u32(words[i])) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Truncated STSC SPIR-V words"));
        }
    }
    if (words[0] != ShaderCrossCompiler::kSpirvMagic || !r.at_end()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid STSC SPIR-V magic"));
    }
    return words;
}

std::optional<ShaderCrossResult> ShaderCache::lookup_cross_compiled(const ShaderCacheKey& key) {
    std::filesystem::path disk_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            if (it->second.kind == ShaderCacheEntryKind::CrossCompiled) {
                lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
                ++stats_.hits;
                return it->second.cross_result;
            }
        }
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }

    if (!disk_path.empty()) {
        auto bytes_res = read_file_bytes_bounded(disk_path, kShaderCacheHeaderSize + kMaxShaderCachePayloadBytes);
        if (bytes_res) {
            auto parsed = deserialize_cross_blob(*bytes_res, key);
            if (parsed) {
                MemoryEntry me{};
                me.kind = ShaderCacheEntryKind::CrossCompiled;
                me.cross_result = *parsed;
                me.approx_bytes = estimate_cross_result_bytes(*parsed);
                std::lock_guard<std::mutex> lock(mutex_);
                insert_memory_locked(key, std::move(me));
                ++stats_.hits;
                ++stats_.disk_loads;
                return *parsed;
            }
            // Corrupt disk entry: discard and self-heal on subsequent store
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.corrupt_discards;
            ++stats_.misses;
            return std::nullopt;
        } else if (bytes_res.error().code == ErrorCode::ValidationError) {
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.corrupt_discards;
            ++stats_.misses;
            return std::nullopt;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.misses;
    return std::nullopt;
}

void ShaderCache::store_cross_compiled(const ShaderCacheKey& key, const ShaderCrossResult& result) {
    std::filesystem::path disk_path;
    std::filesystem::path cache_dir_copy;
    uint64_t max_disk_bytes = 0u;
    bool should_prune = false;

    {
        MemoryEntry me{};
        me.kind = ShaderCacheEntryKind::CrossCompiled;
        me.cross_result = result;
        me.approx_bytes = estimate_cross_result_bytes(result);

        std::lock_guard<std::mutex> lock(mutex_);
        insert_memory_locked(key, std::move(me));
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            cache_dir_copy = config_.cache_dir;
            disk_path = compute_entry_path(cache_dir_copy, key);
            max_disk_bytes = config_.max_disk_bytes;
        }
    }

    if (!disk_path.empty()) {
        if (auto blob_res = serialize_cross_blob(key, result)) {
            if (write_file_bytes_atomic(disk_path, *blob_res).has_value()) {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.disk_writes;
                ++writes_since_disk_prune_;
                if (max_disk_bytes > 0u && writes_since_disk_prune_ >= 16u) {
                    writes_since_disk_prune_ = 0u;
                    should_prune = true;
                }
            }
        }
    }

    if (should_prune) {
        maybe_enforce_disk_budget(cache_dir_copy, max_disk_bytes, disk_path);
    }
}

std::optional<std::vector<uint32_t>> ShaderCache::lookup_material_spv(const ShaderCacheKey& key) {
    std::filesystem::path disk_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            if (it->second.kind == ShaderCacheEntryKind::MaterialSpv) {
                lru_order_.splice(lru_order_.begin(), lru_order_, it->second.lru_it);
                ++stats_.hits;
                return it->second.material_spv;
            }
        }
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }

    if (!disk_path.empty()) {
        auto bytes_res = read_file_bytes_bounded(disk_path, kShaderCacheHeaderSize + kMaxShaderCachePayloadBytes);
        if (bytes_res) {
            auto parsed = deserialize_material_spv_blob(*bytes_res, key);
            if (parsed) {
                MemoryEntry me{};
                me.kind = ShaderCacheEntryKind::MaterialSpv;
                me.material_spv = *parsed;
                me.approx_bytes = sizeof(MemoryEntry) + parsed->size() * sizeof(uint32_t);
                std::lock_guard<std::mutex> lock(mutex_);
                insert_memory_locked(key, std::move(me));
                ++stats_.hits;
                ++stats_.disk_loads;
                return *parsed;
            }
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.corrupt_discards;
            ++stats_.misses;
            return std::nullopt;
        } else if (bytes_res.error().code == ErrorCode::ValidationError) {
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.corrupt_discards;
            ++stats_.misses;
            return std::nullopt;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.misses;
    return std::nullopt;
}

void ShaderCache::store_material_spv(const ShaderCacheKey& key, std::span<const uint32_t> spv_words) {
    if (spv_words.size() < 5u || spv_words[0] != ShaderCrossCompiler::kSpirvMagic) {
        return;
    }

    std::filesystem::path disk_path;
    std::filesystem::path cache_dir_copy;
    uint64_t max_disk_bytes = 0u;
    bool should_prune = false;

    {
        MemoryEntry me{};
        me.kind = ShaderCacheEntryKind::MaterialSpv;
        me.material_spv.assign(spv_words.begin(), spv_words.end());
        me.approx_bytes = sizeof(MemoryEntry) + spv_words.size() * sizeof(uint32_t);

        std::lock_guard<std::mutex> lock(mutex_);
        insert_memory_locked(key, std::move(me));
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            cache_dir_copy = config_.cache_dir;
            disk_path = compute_entry_path(cache_dir_copy, key);
            max_disk_bytes = config_.max_disk_bytes;
        }
    }

    if (!disk_path.empty()) {
        if (auto blob_res = serialize_material_spv_blob(key, spv_words)) {
            if (write_file_bytes_atomic(disk_path, *blob_res).has_value()) {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.disk_writes;
                ++writes_since_disk_prune_;
                if (max_disk_bytes > 0u && writes_since_disk_prune_ >= 16u) {
                    writes_since_disk_prune_ = 0u;
                    should_prune = true;
                }
            }
        }
    }

    if (should_prune) {
        maybe_enforce_disk_budget(cache_dir_copy, max_disk_bytes, disk_path);
    }
}

bool ShaderCache::has_cached_entry(const ShaderCacheKey& key) const {
    std::filesystem::path disk_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (entries_.contains(key)) {
            return true;
        }
        if (config_.enable_disk_persistence && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }
    if (!disk_path.empty()) {
        std::error_code ec;
        return std::filesystem::is_regular_file(disk_path, ec) && !ec;
    }
    return false;
}

void ShaderCache::invalidate(const ShaderCacheKey& key, bool remove_from_disk) {
    std::filesystem::path disk_path;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (auto it = entries_.find(key); it != entries_.end()) {
            lru_order_.erase(it->second.lru_it);
            if (stats_.cached_bytes >= it->second.approx_bytes) {
                stats_.cached_bytes -= it->second.approx_bytes;
            } else {
                stats_.cached_bytes = 0u;
            }
            entries_.erase(it);
            stats_.cached_entries = static_cast<uint64_t>(entries_.size());
        }
        if (remove_from_disk && !config_.cache_dir.empty()) {
            disk_path = compute_entry_path(config_.cache_dir, key);
        }
    }
    if (!disk_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(disk_path, ec);
    }
}

void ShaderCache::clear(bool clear_disk) {
    std::filesystem::path dir_to_clear;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_.clear();
        lru_order_.clear();
        stats_.cached_entries = 0u;
        stats_.cached_bytes = 0u;
        if (clear_disk && !config_.cache_dir.empty()) {
            dir_to_clear = config_.cache_dir;
        }
    }
    if (!dir_to_clear.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(dir_to_clear, ec) && !ec) {
            for (const auto& de : std::filesystem::directory_iterator(dir_to_clear, ec)) {
                if (ec) break;
                if (de.is_regular_file(ec) && !ec && de.path().extension() == ".stsc") {
                    std::filesystem::remove(de.path(), ec);
                }
            }
        }
    }
}

void ShaderCache::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t cached_entries = static_cast<uint64_t>(entries_.size());
    const uint64_t cached_bytes = stats_.cached_bytes;
    stats_ = ShaderCacheStats{};
    stats_.cached_entries = cached_entries;
    stats_.cached_bytes = cached_bytes;
}

ShaderCacheStats ShaderCache::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

ShaderCache& global_shader_cache() {
    static ShaderCache s_cache([]() {
        ShaderCacheConfig cfg{};
        const std::filesystem::path root = resolve_default_cache_dir();
        if (!root.empty()) {
            cfg.cache_dir = root / "shaders";
            cfg.enable_disk_persistence = true;
        } else {
            cfg.enable_disk_persistence = false;
        }
        return cfg;
    }());
    return s_cache;
}

} // namespace stratum::rhi
