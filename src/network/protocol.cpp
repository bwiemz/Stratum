#include "stratum/network/protocol.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace stratum::network {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr uint32_t kSmallest3Bits = 20u;
constexpr uint32_t kSmallest3Mask = (1u << kSmallest3Bits) - 1u;

bool is_acked_by(uint16_t seq, uint16_t ack, uint32_t ack_bits) noexcept {
    if (seq == ack) {
        return true;
    }
    const int32_t d = seq_diff(ack, seq);
    if (d >= 1 && d <= 32) {
        return (ack_bits & (1u << static_cast<uint32_t>(d - 1))) != 0u;
    }
    return false;
}

} // namespace

void write_u8(uint8_t* dst, uint8_t v) noexcept {
    dst[0] = v;
}

void write_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

void write_i16_le(uint8_t* dst, int16_t v) noexcept {
    write_u16_le(dst, static_cast<uint16_t>(v));
}

void write_i32_le(uint8_t* dst, int32_t v) noexcept {
    write_u32_le(dst, static_cast<uint32_t>(v));
}

void write_f32_le(uint8_t* dst, float v) noexcept {
    write_u32_le(dst, std::bit_cast<uint32_t>(v));
}

void write_f64_le(uint8_t* dst, double v) noexcept {
    write_u64_le(dst, std::bit_cast<uint64_t>(v));
}

uint8_t read_u8(const uint8_t* src) noexcept {
    return src[0];
}

uint16_t read_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8u));
}

uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(src[i]) << (i * 8));
    }
    return v;
}

int16_t read_i16_le(const uint8_t* src) noexcept {
    return static_cast<int16_t>(read_u16_le(src));
}

int32_t read_i32_le(const uint8_t* src) noexcept {
    return static_cast<int32_t>(read_u32_le(src));
}

float read_f32_le(const uint8_t* src) noexcept {
    return std::bit_cast<float>(read_u32_le(src));
}

double read_f64_le(const uint8_t* src) noexcept {
    return std::bit_cast<double>(read_u64_le(src));
}

// --- SpanWriter ---

bool SpanWriter::write_u8(uint8_t v) noexcept {
    if (remaining() < 1) return false;
    network::write_u8(buf_.data() + offset_, v);
    offset_ += 1;
    return true;
}

bool SpanWriter::write_u16_le(uint16_t v) noexcept {
    if (remaining() < 2) return false;
    network::write_u16_le(buf_.data() + offset_, v);
    offset_ += 2;
    return true;
}

bool SpanWriter::write_u32_le(uint32_t v) noexcept {
    if (remaining() < 4) return false;
    network::write_u32_le(buf_.data() + offset_, v);
    offset_ += 4;
    return true;
}

bool SpanWriter::write_u64_le(uint64_t v) noexcept {
    if (remaining() < 8) return false;
    network::write_u64_le(buf_.data() + offset_, v);
    offset_ += 8;
    return true;
}

bool SpanWriter::write_i16_le(int16_t v) noexcept {
    return write_u16_le(static_cast<uint16_t>(v));
}

bool SpanWriter::write_i32_le(int32_t v) noexcept {
    return write_u32_le(static_cast<uint32_t>(v));
}

bool SpanWriter::write_f32_le(float v) noexcept {
    return write_u32_le(std::bit_cast<uint32_t>(v));
}

bool SpanWriter::write_f64_le(double v) noexcept {
    return write_u64_le(std::bit_cast<uint64_t>(v));
}

bool SpanWriter::write_bytes(std::span<const uint8_t> bytes) noexcept {
    if (remaining() < bytes.size()) return false;
    if (!bytes.empty()) {
        std::memcpy(buf_.data() + offset_, bytes.data(), bytes.size());
        offset_ += bytes.size();
    }
    return true;
}

// --- ByteReader ---

bool ByteReader::read_u8(uint8_t& out) noexcept {
    if (remaining() < 1) return false;
    out = network::read_u8(buf_.data() + offset_);
    offset_ += 1;
    return true;
}

bool ByteReader::read_u16_le(uint16_t& out) noexcept {
    if (remaining() < 2) return false;
    out = network::read_u16_le(buf_.data() + offset_);
    offset_ += 2;
    return true;
}

bool ByteReader::read_u32_le(uint32_t& out) noexcept {
    if (remaining() < 4) return false;
    out = network::read_u32_le(buf_.data() + offset_);
    offset_ += 4;
    return true;
}

bool ByteReader::read_u64_le(uint64_t& out) noexcept {
    if (remaining() < 8) return false;
    out = network::read_u64_le(buf_.data() + offset_);
    offset_ += 8;
    return true;
}

bool ByteReader::read_i16_le(int16_t& out) noexcept {
    uint16_t u = 0;
    if (!read_u16_le(u)) return false;
    out = static_cast<int16_t>(u);
    return true;
}

bool ByteReader::read_i32_le(int32_t& out) noexcept {
    uint32_t u = 0;
    if (!read_u32_le(u)) return false;
    out = static_cast<int32_t>(u);
    return true;
}

bool ByteReader::read_f32_le(float& out) noexcept {
    uint32_t u = 0;
    if (!read_u32_le(u)) return false;
    out = std::bit_cast<float>(u);
    return true;
}

bool ByteReader::read_f64_le(double& out) noexcept {
    uint64_t u = 0;
    if (!read_u64_le(u)) return false;
    out = std::bit_cast<double>(u);
    return true;
}

bool ByteReader::read_bytes(std::span<uint8_t> out) noexcept {
    if (remaining() < out.size()) return false;
    if (!out.empty()) {
        std::memcpy(out.data(), buf_.data() + offset_, out.size());
        offset_ += out.size();
    }
    return true;
}

// --- Packet Encode / Decode ---

Status encode_packet_header(const PacketHeader& hdr, std::span<uint8_t> out_16_bytes) noexcept {
    if (out_16_bytes.size() < kPacketHeaderSize) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Output buffer too small for PacketHeader"));
    }
    if (hdr.payload_len > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Packet payload_len exceeds kMaxPacketPayload"));
    }
    uint8_t* p = out_16_bytes.data();
    write_u32_le(p + 0, hdr.magic);
    write_u8(p + 4, hdr.version);
    write_u8(p + 5, static_cast<uint8_t>(hdr.type));
    write_u16_le(p + 6, hdr.sequence);
    write_u16_le(p + 8, hdr.ack);
    write_u32_le(p + 10, hdr.ack_bits);
    write_u16_le(p + 14, hdr.payload_len);
    return {};
}

Status decode_packet_header(std::span<const uint8_t> datagram, PacketHeader& out_hdr) noexcept {
    if (datagram.size() < kPacketHeaderSize) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Datagram smaller than 16-byte PacketHeader"));
    }
    const uint8_t* p = datagram.data();
    const uint32_t magic = read_u32_le(p + 0);
    if (magic != kPacketMagic) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Invalid packet magic"));
    }
    const uint8_t version = read_u8(p + 4);
    if (version != kProtocolVersion) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Unsupported protocol version"));
    }
    const uint8_t type_raw = read_u8(p + 5);
    if (type_raw > static_cast<uint8_t>(PacketType::SnapshotLwc)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Invalid PacketType"));
    }
    const uint16_t payload_len = read_u16_le(p + 14);
    if (payload_len > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Packet payload_len exceeds MTU"));
    }

    out_hdr.magic = magic;
    out_hdr.version = version;
    out_hdr.type = static_cast<PacketType>(type_raw);
    out_hdr.sequence = read_u16_le(p + 6);
    out_hdr.ack = read_u16_le(p + 8);
    out_hdr.ack_bits = read_u32_le(p + 10);
    out_hdr.payload_len = payload_len;
    return {};
}

Status encode_packet(const PacketHeader& hdr,
                     std::span<const uint8_t> payload,
                     std::vector<uint8_t>& out_datagram) {
    if (payload.size() > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Payload exceeds kMaxPacketPayload"));
    }
    out_datagram.resize(kPacketHeaderSize + payload.size());
    size_t written = 0;
    return encode_packet(hdr, payload, out_datagram, written);
}

Status encode_packet(const PacketHeader& hdr,
                     std::span<const uint8_t> payload,
                     NetworkVector<uint8_t>& out_datagram) {
    if (payload.size() > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Payload exceeds kMaxPacketPayload"));
    }
    out_datagram.resize(kPacketHeaderSize + payload.size());
    size_t written = 0;
    return encode_packet(hdr, payload, out_datagram, written);
}

Status encode_packet(const PacketHeader& hdr,
                     std::span<const uint8_t> payload,
                     std::span<uint8_t> out_datagram,
                     size_t& out_size) noexcept {
    if (payload.size() > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Payload exceeds kMaxPacketPayload"));
    }
    const size_t total = kPacketHeaderSize + payload.size();
    if (out_datagram.size() < total) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Destination buffer too small for packet"));
    }
    PacketHeader final_hdr = hdr;
    final_hdr.magic = kPacketMagic;
    final_hdr.version = kProtocolVersion;
    final_hdr.payload_len = static_cast<uint16_t>(payload.size());
    if (auto st = encode_packet_header(final_hdr, out_datagram.subspan(0, kPacketHeaderSize)); !st) {
        return st;
    }
    if (!payload.empty()) {
        std::memcpy(out_datagram.data() + kPacketHeaderSize, payload.data(), payload.size());
    }
    out_size = total;
    return {};
}

Status decode_packet(std::span<const uint8_t> datagram,
                     PacketHeader& out_hdr,
                     std::span<const uint8_t>& out_payload) noexcept {
    if (auto st = decode_packet_header(datagram, out_hdr); !st) {
        return st;
    }
    if (static_cast<size_t>(out_hdr.payload_len) != datagram.size() - kPacketHeaderSize) {
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "Datagram length mismatch against header payload_len"));
    }
    out_payload = datagram.subspan(kPacketHeaderSize, out_hdr.payload_len);
    return {};
}

// --- Quantization & Smallest-3 Quaternion Packing ---

uint64_t pack_quat_smallest3(Quat q) noexcept {
    q = q.normalized();
    const float comps[4] = {q.x, q.y, q.z, q.w};
    uint32_t largest_idx = 0;
    float largest_abs = std::abs(comps[0]);
    for (uint32_t i = 1; i < 4; ++i) {
        const float a = std::abs(comps[i]);
        if (a > largest_abs) {
            largest_abs = a;
            largest_idx = i;
        }
    }

    const float sign = (comps[largest_idx] < 0.0f) ? -1.0f : 1.0f;
    uint64_t packed = static_cast<uint64_t>(largest_idx) << 60;
    uint32_t shift = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (i == largest_idx) {
            continue;
        }
        const float v = comps[i] * sign;
        const float norm = std::clamp((v + kInvSqrt2) / (2.0f * kInvSqrt2), 0.0f, 1.0f);
        const uint64_t qval = static_cast<uint64_t>(std::lround(norm * static_cast<float>(kSmallest3Mask))) &
                              static_cast<uint64_t>(kSmallest3Mask);
        packed |= (qval << shift);
        shift += kSmallest3Bits;
    }
    return packed;
}

Quat unpack_quat_smallest3(uint64_t packed) noexcept {
    const uint32_t largest_idx = static_cast<uint32_t>((packed >> 60) & 0x3u);
    float comps[4]{};
    float sum_sq = 0.0f;
    uint32_t shift = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        if (i == largest_idx) {
            continue;
        }
        const uint32_t qval = static_cast<uint32_t>((packed >> shift) & static_cast<uint64_t>(kSmallest3Mask));
        const float norm = static_cast<float>(qval) / static_cast<float>(kSmallest3Mask);
        const float v = norm * (2.0f * kInvSqrt2) - kInvSqrt2;
        comps[i] = v;
        sum_sq += v * v;
        shift += kSmallest3Bits;
    }
    comps[largest_idx] = std::sqrt(std::max(0.0f, 1.0f - sum_sq));
    return Quat(comps[0], comps[1], comps[2], comps[3]).normalized();
}

int32_t quantize_coord(float v) noexcept {
    if (!std::isfinite(v)) {
        return 0;
    }
    const double scaled = std::clamp(
        static_cast<double>(v) * static_cast<double>(kPosQuantScale),
        static_cast<double>(std::numeric_limits<int32_t>::min()),
        static_cast<double>(std::numeric_limits<int32_t>::max())
    );
    return static_cast<int32_t>(std::llround(scaled));
}

float dequantize_coord(int32_t q) noexcept {
    return static_cast<float>(static_cast<double>(q) / static_cast<double>(kPosQuantScale));
}

bool NetEntityState::wire_equals(const NetEntityState& other) const noexcept {
    if (net_id != other.net_id || flags != other.flags) {
        return false;
    }
    if (quantize_coord(position.x) != quantize_coord(other.position.x) ||
        quantize_coord(position.y) != quantize_coord(other.position.y) ||
        quantize_coord(position.z) != quantize_coord(other.position.z)) {
        return false;
    }
    if (pack_quat_smallest3(rotation) != pack_quat_smallest3(other.rotation)) {
        return false;
    }
    if (velocity.x != other.velocity.x ||
        velocity.y != other.velocity.y ||
        velocity.z != other.velocity.z) {
        return false;
    }
    return true;
}

Status write_entity_state(SpanWriter& w, const NetEntityState& s) noexcept {
    if (!w.write_u32_le(s.net_id) ||
        !w.write_i32_le(quantize_coord(s.position.x)) ||
        !w.write_i32_le(quantize_coord(s.position.y)) ||
        !w.write_i32_le(quantize_coord(s.position.z)) ||
        !w.write_u64_le(pack_quat_smallest3(s.rotation)) ||
        !w.write_f32_le(s.velocity.x) ||
        !w.write_f32_le(s.velocity.y) ||
        !w.write_f32_le(s.velocity.z) ||
        !w.write_u16_le(s.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Insufficient buffer space for NetEntityState"));
    }
    return {};
}

Status read_entity_state(ByteReader& r, NetEntityState& out) noexcept {
    int32_t qx = 0, qy = 0, qz = 0;
    uint64_t rot_packed = 0;
    if (!r.read_u32_le(out.net_id) ||
        !r.read_i32_le(qx) ||
        !r.read_i32_le(qy) ||
        !r.read_i32_le(qz) ||
        !r.read_u64_le(rot_packed) ||
        !r.read_f32_le(out.velocity.x) ||
        !r.read_f32_le(out.velocity.y) ||
        !r.read_f32_le(out.velocity.z) ||
        !r.read_u16_le(out.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated NetEntityState in packet"));
    }
    if (!std::isfinite(out.velocity.x) || !std::isfinite(out.velocity.y) || !std::isfinite(out.velocity.z)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite velocity in NetEntityState"));
    }
    out.position = Float3{dequantize_coord(qx), dequantize_coord(qy), dequantize_coord(qz)};
    out.rotation = unpack_quat_smallest3(rot_packed);
    return {};
}

bool NetLwcEntityState::wire_equals(const NetLwcEntityState& other, double sector_size_m) const noexcept {
    if (net_id != other.net_id || flags != other.flags) {
        return false;
    }
    SectorQuantizedCoord qa{};
    SectorQuantizedCoord qb{};
    if (!encode_sector_quantized_coord(world_position, qa, sector_size_m) ||
        !encode_sector_quantized_coord(other.world_position, qb, sector_size_m) ||
        qa != qb) {
        return false;
    }
    if (pack_quat_smallest3(rotation) != pack_quat_smallest3(other.rotation)) {
        return false;
    }
    if (velocity.x != other.velocity.x ||
        velocity.y != other.velocity.y ||
        velocity.z != other.velocity.z) {
        return false;
    }
    return true;
}

Status write_lwc_entity_state(SpanWriter& w, const NetLwcEntityState& s, double sector_size_m) noexcept {
    if (!std::isfinite(s.velocity.x) || !std::isfinite(s.velocity.y) || !std::isfinite(s.velocity.z)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite velocity in NetLwcEntityState"));
    }
    if (!std::isfinite(s.rotation.x) || !std::isfinite(s.rotation.y) ||
        !std::isfinite(s.rotation.z) || !std::isfinite(s.rotation.w)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Non-finite rotation in NetLwcEntityState"));
    }
    const float qlen_sq = s.rotation.x * s.rotation.x + s.rotation.y * s.rotation.y +
                          s.rotation.z * s.rotation.z + s.rotation.w * s.rotation.w;
    if (!std::isfinite(qlen_sq) || qlen_sq <= 1e-24f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Zero-norm rotation in NetLwcEntityState"));
    }
    SectorQuantizedCoord q{};
    if (auto st = encode_sector_quantized_coord(s.world_position, q, sector_size_m); !st) {
        return st;
    }
    if (!w.write_u32_le(s.net_id) ||
        !w.write_i32_le(q.sector_x) ||
        !w.write_i32_le(q.sector_y) ||
        !w.write_i32_le(q.sector_z) ||
        !w.write_u32_le(q.local_q_x) ||
        !w.write_u32_le(q.local_q_y) ||
        !w.write_u32_le(q.local_q_z) ||
        !w.write_u64_le(pack_quat_smallest3(s.rotation)) ||
        !w.write_f32_le(s.velocity.x) ||
        !w.write_f32_le(s.velocity.y) ||
        !w.write_f32_le(s.velocity.z) ||
        !w.write_u16_le(s.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Insufficient buffer space for NetLwcEntityState"));
    }
    return {};
}

Status read_lwc_entity_state(ByteReader& r, NetLwcEntityState& out, double sector_size_m) noexcept {
    SectorQuantizedCoord q{};
    uint64_t rot_packed = 0u;
    if (!r.read_u32_le(out.net_id) ||
        !r.read_i32_le(q.sector_x) ||
        !r.read_i32_le(q.sector_y) ||
        !r.read_i32_le(q.sector_z) ||
        !r.read_u32_le(q.local_q_x) ||
        !r.read_u32_le(q.local_q_y) ||
        !r.read_u32_le(q.local_q_z) ||
        !r.read_u64_le(rot_packed) ||
        !r.read_f32_le(out.velocity.x) ||
        !r.read_f32_le(out.velocity.y) ||
        !r.read_f32_le(out.velocity.z) ||
        !r.read_u16_le(out.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated NetLwcEntityState in packet"));
    }
    if (!std::isfinite(out.velocity.x) || !std::isfinite(out.velocity.y) || !std::isfinite(out.velocity.z)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite velocity in NetLwcEntityState"));
    }
    // Validate smallest-3 packed quaternion reserved top 2 bits and unit-sphere sum_sq bound!
    if ((rot_packed >> 62u) != 0u) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Corrupt packed quaternion reserved bits in NetLwcEntityState"));
    }
    {
        float sum_sq = 0.0f;
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint64_t qval = (rot_packed >> (k * kSmallest3Bits)) & static_cast<uint64_t>(kSmallest3Mask);
            const float norm = static_cast<float>(qval) / static_cast<float>(kSmallest3Mask);
            const float comp = norm * (2.0f * kInvSqrt2) - kInvSqrt2;
            sum_sq += comp * comp;
        }
        if (!std::isfinite(sum_sq) || sum_sq > 1.01f) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Non-unit packed quaternion in NetLwcEntityState"));
        }
    }
    if (auto st = decode_sector_quantized_coord(q, out.world_position, sector_size_m); !st) {
        return st;
    }
    out.rotation = unpack_quat_smallest3(rot_packed);
    if (!std::isfinite(out.rotation.x) || !std::isfinite(out.rotation.y) ||
        !std::isfinite(out.rotation.z) || !std::isfinite(out.rotation.w)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite unpacked quaternion in NetLwcEntityState"));
    }
    return {};
}

// --- Rank 33 Large-Scale Multiplayer Wire Codecs ---

Status write_handoff_prepare(SpanWriter& w, const HandoffPreparePayload& p) noexcept {
    if (!w.write_u64_le(p.handoff_id) ||
        !w.write_u32_le(p.net_id) ||
        !w.write_u32_le(p.source_shard_id) ||
        !w.write_u32_le(p.target_shard_id) ||
        !w.write_u32_le(p.transfer_tick) ||
        !w.write_u32_le(p.owner_client_id) ||
        !w.write_u8(p.accepted)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for HandoffPreparePayload"));
    }
    return {};
}

Status read_handoff_prepare(ByteReader& r, HandoffPreparePayload& out) noexcept {
    if (!r.read_u64_le(out.handoff_id) ||
        !r.read_u32_le(out.net_id) ||
        !r.read_u32_le(out.source_shard_id) ||
        !r.read_u32_le(out.target_shard_id) ||
        !r.read_u32_le(out.transfer_tick) ||
        !r.read_u32_le(out.owner_client_id) ||
        !r.read_u8(out.accepted)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated HandoffPreparePayload"));
    }
    return {};
}

Status write_handoff_state(SpanWriter& w, const HandoffStatePayload& p) noexcept {
    if (!w.write_u64_le(p.handoff_id) ||
        !w.write_u32_le(p.net_id) ||
        !w.write_u32_le(p.source_shard_id) ||
        !w.write_u32_le(p.target_shard_id) ||
        !w.write_u32_le(p.transfer_tick) ||
        !w.write_u32_le(p.last_simulated_tick) ||
        !w.write_u32_le(p.sim_tick_count) ||
        !w.write_u32_le(p.owner_client_id) ||
        !w.write_u16_le(p.last_input_seq) ||
        !w.write_u16_le(p.flags) ||
        !w.write_u32_le(p.dirty_mask) ||
        !w.write_f32_le(p.interest_radius) ||
        !w.write_f32_le(p.position.x) ||
        !w.write_f32_le(p.position.y) ||
        !w.write_f32_le(p.position.z) ||
        !w.write_f32_le(p.rotation.x) ||
        !w.write_f32_le(p.rotation.y) ||
        !w.write_f32_le(p.rotation.z) ||
        !w.write_f32_le(p.rotation.w) ||
        !w.write_f32_le(p.velocity.x) ||
        !w.write_f32_le(p.velocity.y) ||
        !w.write_f32_le(p.velocity.z) ||
        !w.write_f32_le(p.angular_velocity.x) ||
        !w.write_f32_le(p.angular_velocity.y) ||
        !w.write_f32_le(p.angular_velocity.z) ||
        !w.write_u32_le(p.custom_state)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for HandoffStatePayload"));
    }
    return {};
}

Status read_handoff_state(ByteReader& r, HandoffStatePayload& out) noexcept {
    if (!r.read_u64_le(out.handoff_id) ||
        !r.read_u32_le(out.net_id) ||
        !r.read_u32_le(out.source_shard_id) ||
        !r.read_u32_le(out.target_shard_id) ||
        !r.read_u32_le(out.transfer_tick) ||
        !r.read_u32_le(out.last_simulated_tick) ||
        !r.read_u32_le(out.sim_tick_count) ||
        !r.read_u32_le(out.owner_client_id) ||
        !r.read_u16_le(out.last_input_seq) ||
        !r.read_u16_le(out.flags) ||
        !r.read_u32_le(out.dirty_mask) ||
        !r.read_f32_le(out.interest_radius) ||
        !r.read_f32_le(out.position.x) ||
        !r.read_f32_le(out.position.y) ||
        !r.read_f32_le(out.position.z) ||
        !r.read_f32_le(out.rotation.x) ||
        !r.read_f32_le(out.rotation.y) ||
        !r.read_f32_le(out.rotation.z) ||
        !r.read_f32_le(out.rotation.w) ||
        !r.read_f32_le(out.velocity.x) ||
        !r.read_f32_le(out.velocity.y) ||
        !r.read_f32_le(out.velocity.z) ||
        !r.read_f32_le(out.angular_velocity.x) ||
        !r.read_f32_le(out.angular_velocity.y) ||
        !r.read_f32_le(out.angular_velocity.z) ||
        !r.read_u32_le(out.custom_state)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated HandoffStatePayload"));
    }
    return {};
}

Status write_handoff_commit(SpanWriter& w, const HandoffCommitPayload& p) noexcept {
    if (!w.write_u64_le(p.handoff_id) ||
        !w.write_u32_le(p.net_id) ||
        !w.write_u32_le(p.source_shard_id) ||
        !w.write_u32_le(p.target_shard_id) ||
        !w.write_u32_le(p.commit_tick) ||
        !w.write_u8(p.committed)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for HandoffCommitPayload"));
    }
    return {};
}

Status read_handoff_commit(ByteReader& r, HandoffCommitPayload& out) noexcept {
    if (!r.read_u64_le(out.handoff_id) ||
        !r.read_u32_le(out.net_id) ||
        !r.read_u32_le(out.source_shard_id) ||
        !r.read_u32_le(out.target_shard_id) ||
        !r.read_u32_le(out.commit_tick) ||
        !r.read_u8(out.committed)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated HandoffCommitPayload"));
    }
    return {};
}

Status write_client_redirect(SpanWriter& w, const ClientRedirectPayload& p) noexcept {
    if (!w.write_u64_le(p.handoff_id) ||
        !w.write_u32_le(p.client_id) ||
        !w.write_u32_le(p.net_id) ||
        !w.write_u32_le(p.from_shard_id) ||
        !w.write_u32_le(p.to_shard_id) ||
        !w.write_u8(p.address_family) ||
        !w.write_bytes(p.address_bytes) ||
        !w.write_u16_le(p.address_port) ||
        !w.write_u32_le(p.effective_tick) ||
        !w.write_u64_le(p.session_nonce)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for ClientRedirectPayload"));
    }
    return {};
}

Status read_client_redirect(ByteReader& r, ClientRedirectPayload& out) noexcept {
    if (!r.read_u64_le(out.handoff_id) ||
        !r.read_u32_le(out.client_id) ||
        !r.read_u32_le(out.net_id) ||
        !r.read_u32_le(out.from_shard_id) ||
        !r.read_u32_le(out.to_shard_id) ||
        !r.read_u8(out.address_family) ||
        !r.read_bytes(out.address_bytes) ||
        !r.read_u16_le(out.address_port) ||
        !r.read_u32_le(out.effective_tick) ||
        !r.read_u64_le(out.session_nonce)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated ClientRedirectPayload"));
    }
    if (out.address_family > 1u) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Invalid address family in ClientRedirectPayload"));
    }
    return {};
}

Status write_heartbeat(SpanWriter& w, const HeartbeatPayload& p) noexcept {
    if (!w.write_u32_le(p.client_id) ||
        !w.write_u32_le(p.sequence_token) ||
        !w.write_f64_le(p.client_time_sec) ||
        !w.write_f64_le(p.server_time_sec) ||
        !w.write_u32_le(p.shard_id) ||
        !w.write_u16_le(p.rtt_ms_estimate) ||
        !w.write_u8(p.is_reply)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for HeartbeatPayload"));
    }
    return {};
}

Status read_heartbeat(ByteReader& r, HeartbeatPayload& out) noexcept {
    if (!r.read_u32_le(out.client_id) ||
        !r.read_u32_le(out.sequence_token) ||
        !r.read_f64_le(out.client_time_sec) ||
        !r.read_f64_le(out.server_time_sec) ||
        !r.read_u32_le(out.shard_id) ||
        !r.read_u16_le(out.rtt_ms_estimate) ||
        !r.read_u8(out.is_reply)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated HeartbeatPayload"));
    }
    return {};
}

Status write_match_token_payload(SpanWriter& w, const MatchTokenPayload& p) noexcept {
    if (p.region_len > MatchTokenPayload::kMaxRegionLen) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "MatchTokenPayload region_len exceeds max"));
    }
    std::array<uint8_t, MatchTokenPayload::kMaxRegionLen> reg_bytes{};
    for (size_t i = 0; i < MatchTokenPayload::kMaxRegionLen; ++i) {
        reg_bytes[i] = static_cast<uint8_t>(p.region[i]);
    }
    if (!w.write_u64_le(p.session_id) ||
        !w.write_u64_le(p.issued_at_ms) ||
        !w.write_u64_le(p.expires_at_ms) ||
        !w.write_u32_le(p.player_id) ||
        !w.write_u32_le(p.shard_id) ||
        !w.write_u16_le(p.skill_rating) ||
        !w.write_u8(p.region_len) ||
        !w.write_bytes(reg_bytes) ||
        !w.write_bytes(p.signature)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for MatchTokenPayload"));
    }
    return {};
}

Status read_match_token_payload(ByteReader& r, MatchTokenPayload& out) noexcept {
    std::array<uint8_t, MatchTokenPayload::kMaxRegionLen> reg_bytes{};
    if (!r.read_u64_le(out.session_id) ||
        !r.read_u64_le(out.issued_at_ms) ||
        !r.read_u64_le(out.expires_at_ms) ||
        !r.read_u32_le(out.player_id) ||
        !r.read_u32_le(out.shard_id) ||
        !r.read_u16_le(out.skill_rating) ||
        !r.read_u8(out.region_len) ||
        !r.read_bytes(reg_bytes) ||
        !r.read_bytes(out.signature)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated MatchTokenPayload"));
    }
    if (out.region_len > MatchTokenPayload::kMaxRegionLen) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Invalid MatchTokenPayload region_len"));
    }
    for (size_t i = 0; i < MatchTokenPayload::kMaxRegionLen; ++i) {
        out.region[i] = static_cast<char>(reg_bytes[i]);
    }
    return {};
}

// --- AckTracker ---

bool AckTracker::record_received(uint16_t seq) noexcept {
    if (!has_received_) {
        has_received_ = true;
        remote_seq_ = seq;
        ack_bits_ = 0;
        return true;
    }

    if (seq == remote_seq_) {
        return false;
    }

    if (seq_greater_than(seq, remote_seq_)) {
        const uint32_t diff = static_cast<uint32_t>(seq_diff(seq, remote_seq_));
        if (diff >= 32u) {
            ack_bits_ = (diff == 32u) ? (1u << 31) : 0u;
        } else {
            ack_bits_ = (ack_bits_ << diff) | (1u << (diff - 1u));
        }
        remote_seq_ = seq;
        return true;
    }

    const uint32_t diff = static_cast<uint32_t>(seq_diff(remote_seq_, seq));
    if (diff >= 1u && diff <= 32u) {
        const uint32_t bit = 1u << (diff - 1u);
        const bool already_seen = (ack_bits_ & bit) != 0u;
        ack_bits_ |= bit;
        return !already_seen;
    }
    return false;
}

void AckTracker::reset() noexcept {
    remote_seq_ = 0;
    ack_bits_ = 0;
    has_received_ = false;
}

// --- ReliableChannel ---

Result<uint16_t> ReliableChannel::enqueue(PacketType type,
                                          std::span<const uint8_t> payload,
                                          double now_sec) {
    if (in_flight_.size() >= kMaxReliableInFlight) {
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "ReliableChannel queue full (64 unacked messages)"));
    }
    if (payload.size() > kMaxPacketPayload) {
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "Reliable message payload exceeds kMaxPacketPayload"));
    }
    const uint16_t seq = next_seq_++;
    ReliableEntry entry;
    entry.primary_seq = seq;
    entry.sent_seqs[0] = seq;
    entry.sent_seq_count = 1;
    entry.packet_type = type;
    entry.last_sent_sec = now_sec;
    entry.send_count = 0;
    entry.payload.assign(payload.begin(), payload.end());
    in_flight_.push_back(std::move(entry));
    return seq;
}

void ReliableChannel::on_ack(uint16_t ack, uint32_t ack_bits) noexcept {
    size_t write_idx = 0;
    for (size_t i = 0; i < in_flight_.size(); ++i) {
        const ReliableEntry& e = in_flight_[i];
        bool acked = false;
        for (uint8_t k = 0; k < e.sent_seq_count; ++k) {
            if (is_acked_by(e.sent_seqs[k], ack, ack_bits)) {
                acked = true;
                break;
            }
        }
        if (!acked) {
            if (write_idx != i) {
                in_flight_[write_idx] = std::move(in_flight_[i]);
            }
            ++write_idx;
        }
    }
    in_flight_.resize(write_idx);
}

void ReliableChannel::remove_by_type(PacketType type) noexcept {
    size_t write_idx = 0;
    for (size_t i = 0; i < in_flight_.size(); ++i) {
        if (in_flight_[i].packet_type != type) {
            if (write_idx != i) {
                in_flight_[write_idx] = std::move(in_flight_[i]);
            }
            ++write_idx;
        }
    }
    in_flight_.resize(write_idx);
}

void ReliableChannel::clear() noexcept {
    in_flight_.clear();
    in_flight_.shrink_to_fit();
    next_seq_ = 1;
}

} // namespace stratum::network
