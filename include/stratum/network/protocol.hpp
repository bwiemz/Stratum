#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace stratum::network {

template <typename T>
class NetworkAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr NetworkAllocator() noexcept = default;

    template <typename U>
    constexpr NetworkAllocator(const NetworkAllocator<U>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0) {
            return nullptr;
        }
        const size_t align = std::max<size_t>(alignof(T), 16);
        return tracked_container_alloc<T>(n * sizeof(T), align, MemoryTag::Network);
    }

    void deallocate(T* p, size_t n) noexcept {
        tracked_container_free(p, n * sizeof(T), MemoryTag::Network);
    }

    template <typename U>
    constexpr bool operator==(const NetworkAllocator<U>&) const noexcept {
        return true;
    }
};

template <typename T>
using NetworkVector = std::vector<T, NetworkAllocator<T>>;

inline constexpr uint32_t kPacketMagic = 0x53544E54u; // "STNT"
inline constexpr uint8_t kProtocolVersion = 1u;
inline constexpr size_t kPacketHeaderSize = 16u;
inline constexpr size_t kMaxPacketPayload = 1200u;
inline constexpr size_t kMaxDatagramSize = kPacketHeaderSize + kMaxPacketPayload;
inline constexpr size_t kMaxReliableInFlight = 64u;
inline constexpr float kPosQuantScale = 4096.0f;

enum class PacketType : uint8_t {
    Connect = 0,
    Accept = 1,
    Input = 2,
    Snapshot = 3,
    Reliable = 4,
    Disconnect = 5,
    HandoffPrepare = 6,
    HandoffState = 7,
    HandoffCommit = 8,
    ClientRedirect = 9,
    Heartbeat = 10,
    MatchToken = 11,
    SnapshotLwc = 12
};

struct PacketHeader {
    uint32_t magic = kPacketMagic;
    uint8_t version = kProtocolVersion;
    PacketType type = PacketType::Connect;
    uint16_t sequence = 0;
    uint16_t ack = 0;
    uint32_t ack_bits = 0;
    uint16_t payload_len = 0;
};

// Explicit little-endian byte packing / unpacking helpers (never raw struct memcpy)
void write_u8(uint8_t* dst, uint8_t v) noexcept;
void write_u16_le(uint8_t* dst, uint16_t v) noexcept;
void write_u32_le(uint8_t* dst, uint32_t v) noexcept;
void write_u64_le(uint8_t* dst, uint64_t v) noexcept;
void write_i16_le(uint8_t* dst, int16_t v) noexcept;
void write_i32_le(uint8_t* dst, int32_t v) noexcept;
void write_f32_le(uint8_t* dst, float v) noexcept;
void write_f64_le(uint8_t* dst, double v) noexcept;

[[nodiscard]] uint8_t read_u8(const uint8_t* src) noexcept;
[[nodiscard]] uint16_t read_u16_le(const uint8_t* src) noexcept;
[[nodiscard]] uint32_t read_u32_le(const uint8_t* src) noexcept;
[[nodiscard]] uint64_t read_u64_le(const uint8_t* src) noexcept;
[[nodiscard]] int16_t read_i16_le(const uint8_t* src) noexcept;
[[nodiscard]] int32_t read_i32_le(const uint8_t* src) noexcept;
[[nodiscard]] float read_f32_le(const uint8_t* src) noexcept;
[[nodiscard]] double read_f64_le(const uint8_t* src) noexcept;

class SpanWriter {
public:
    explicit SpanWriter(std::span<uint8_t> buf) noexcept : buf_(buf) {}

    [[nodiscard]] bool write_u8(uint8_t v) noexcept;
    [[nodiscard]] bool write_u16_le(uint16_t v) noexcept;
    [[nodiscard]] bool write_u32_le(uint32_t v) noexcept;
    [[nodiscard]] bool write_u64_le(uint64_t v) noexcept;
    [[nodiscard]] bool write_i16_le(int16_t v) noexcept;
    [[nodiscard]] bool write_i32_le(int32_t v) noexcept;
    [[nodiscard]] bool write_f32_le(float v) noexcept;
    [[nodiscard]] bool write_f64_le(double v) noexcept;
    [[nodiscard]] bool write_bytes(std::span<const uint8_t> bytes) noexcept;

    [[nodiscard]] size_t offset() const noexcept { return offset_; }
    [[nodiscard]] size_t remaining() const noexcept { return buf_.size() - offset_; }
    [[nodiscard]] std::span<const uint8_t> written() const noexcept {
        return buf_.subspan(0, offset_);
    }

private:
    std::span<uint8_t> buf_;
    size_t offset_ = 0;
};

class ByteReader {
public:
    explicit ByteReader(std::span<const uint8_t> buf) noexcept : buf_(buf) {}

    [[nodiscard]] bool read_u8(uint8_t& out) noexcept;
    [[nodiscard]] bool read_u16_le(uint16_t& out) noexcept;
    [[nodiscard]] bool read_u32_le(uint32_t& out) noexcept;
    [[nodiscard]] bool read_u64_le(uint64_t& out) noexcept;
    [[nodiscard]] bool read_i16_le(int16_t& out) noexcept;
    [[nodiscard]] bool read_i32_le(int32_t& out) noexcept;
    [[nodiscard]] bool read_f32_le(float& out) noexcept;
    [[nodiscard]] bool read_f64_le(double& out) noexcept;
    [[nodiscard]] bool read_bytes(std::span<uint8_t> out) noexcept;

    [[nodiscard]] size_t offset() const noexcept { return offset_; }
    [[nodiscard]] size_t remaining() const noexcept { return buf_.size() - offset_; }

private:
    std::span<const uint8_t> buf_;
    size_t offset_ = 0;
};

// Wrap-safe 16-bit half-range sequence arithmetic
[[nodiscard]] constexpr bool seq_greater_than(uint16_t a, uint16_t b) noexcept {
    const uint16_t diff = static_cast<uint16_t>(a - b);
    return diff != 0u && diff < 32768u;
}

[[nodiscard]] constexpr bool seq_greater_or_equal(uint16_t a, uint16_t b) noexcept {
    return a == b || seq_greater_than(a, b);
}

[[nodiscard]] constexpr int32_t seq_diff(uint16_t a, uint16_t b) noexcept {
    return static_cast<int32_t>(static_cast<int16_t>(a - b));
}

[[nodiscard]] constexpr bool seq_in_range(uint16_t seq, uint16_t oldest, uint16_t latest) noexcept {
    if (!seq_greater_or_equal(latest, oldest)) {
        return false;
    }
    const uint16_t span = static_cast<uint16_t>(latest - oldest);
    const uint16_t offset = static_cast<uint16_t>(seq - oldest);
    return offset <= span;
}

// Packet header & datagram codecs
[[nodiscard]] Status encode_packet_header(const PacketHeader& hdr,
                                          std::span<uint8_t> out_16_bytes) noexcept;

[[nodiscard]] Status decode_packet_header(std::span<const uint8_t> datagram,
                                          PacketHeader& out_hdr) noexcept;

[[nodiscard]] Status encode_packet(const PacketHeader& hdr,
                                   std::span<const uint8_t> payload,
                                   std::vector<uint8_t>& out_datagram);

[[nodiscard]] Status encode_packet(const PacketHeader& hdr,
                                   std::span<const uint8_t> payload,
                                   NetworkVector<uint8_t>& out_datagram);

[[nodiscard]] Status encode_packet(const PacketHeader& hdr,
                                   std::span<const uint8_t> payload,
                                   std::span<uint8_t> out_datagram,
                                   size_t& out_size) noexcept;

[[nodiscard]] Status decode_packet(std::span<const uint8_t> datagram,
                                   PacketHeader& out_hdr,
                                   std::span<const uint8_t>& out_payload) noexcept;

// Smallest-3 quaternion packing (2-bit largest index + 3x 20-bit components in uint64_t)
[[nodiscard]] uint64_t pack_quat_smallest3(Quat q) noexcept;
[[nodiscard]] Quat unpack_quat_smallest3(uint64_t packed) noexcept;

[[nodiscard]] int32_t quantize_coord(float v) noexcept;
[[nodiscard]] float dequantize_coord(int32_t q) noexcept;

struct NetEntityState {
    static constexpr uint16_t kFlagSleeping = 1u << 0;
    static constexpr uint16_t kFlagOwned = 1u << 1;
    static constexpr size_t kWireSize = 38u; // net_id(4) + pos_q(12) + rot_s3(8) + vel(12) + flags(2)

    uint32_t net_id = 0;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    uint16_t flags = 0;

    [[nodiscard]] bool wire_equals(const NetEntityState& other) const noexcept;
};

[[nodiscard]] Status write_entity_state(SpanWriter& w, const NetEntityState& s) noexcept;
[[nodiscard]] Status read_entity_state(ByteReader& r, NetEntityState& out) noexcept;

// Sector+local quantized Large-World Coordinate entity wire state (< 0.008 mm precision across +/-10,000 km).
struct NetLwcEntityState {
    static constexpr size_t kWireSize = 50u; // net_id(4) + sector(12) + local_q(12) + rot_s3(8) + vel(12) + flags(2)

    uint32_t net_id = 0u;
    WorldCoord3 world_position{0.0, 0.0, 0.0};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    uint16_t flags = 0u;

    [[nodiscard]] bool wire_equals(const NetLwcEntityState& other,
                                   double sector_size_m = kDefaultSectorSizeMeters) const noexcept;
};

[[nodiscard]] Status write_lwc_entity_state(SpanWriter& w,
                                            const NetLwcEntityState& s,
                                            double sector_size_m = kDefaultSectorSizeMeters) noexcept;
[[nodiscard]] Status read_lwc_entity_state(ByteReader& r,
                                           NetLwcEntityState& out,
                                           double sector_size_m = kDefaultSectorSizeMeters) noexcept;

// --- Rank 33 Large-Scale Multiplayer Protocol Payloads ---

struct HandoffPreparePayload {
    static constexpr size_t kWireSize = 29u;

    uint64_t handoff_id = 0;
    uint32_t net_id = 0;
    uint32_t source_shard_id = 0;
    uint32_t target_shard_id = 0;
    uint32_t transfer_tick = 0;
    uint32_t owner_client_id = 0;
    uint8_t accepted = 0;
};

struct HandoffStatePayload {
    static constexpr size_t kWireSize = 104u;

    uint64_t handoff_id = 0;
    uint32_t net_id = 0;
    uint32_t source_shard_id = 0;
    uint32_t target_shard_id = 0;
    uint32_t transfer_tick = 0;
    uint32_t last_simulated_tick = 0;
    uint32_t sim_tick_count = 0;
    uint32_t owner_client_id = 0;
    uint16_t last_input_seq = 0;
    uint16_t flags = 0;
    uint32_t dirty_mask = 0;
    float interest_radius = 100.0f;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 angular_velocity{0.0f, 0.0f, 0.0f};
    uint32_t custom_state = 0;
};

struct HandoffCommitPayload {
    static constexpr size_t kWireSize = 25u;

    uint64_t handoff_id = 0;
    uint32_t net_id = 0;
    uint32_t source_shard_id = 0;
    uint32_t target_shard_id = 0;
    uint32_t commit_tick = 0;
    uint8_t committed = 1;
};

struct ClientRedirectPayload {
    static constexpr size_t kWireSize = 55u;

    uint64_t handoff_id = 0;
    uint32_t client_id = 0;
    uint32_t net_id = 0;
    uint32_t from_shard_id = 0;
    uint32_t to_shard_id = 0;
    uint8_t address_family = 0; // 0 = IPv4, 1 = IPv6
    std::array<uint8_t, 16> address_bytes{};
    uint16_t address_port = 0;
    uint32_t effective_tick = 0;
    uint64_t session_nonce = 0;
};

struct HeartbeatPayload {
    static constexpr size_t kWireSize = 31u;

    uint32_t client_id = 0;
    uint32_t sequence_token = 0;
    double client_time_sec = 0.0;
    double server_time_sec = 0.0;
    uint32_t shard_id = 0;
    uint16_t rtt_ms_estimate = 0;
    uint8_t is_reply = 0;
};

struct MatchTokenPayload {
    static constexpr size_t kMaxRegionLen = 16u;
    static constexpr size_t kSignatureSize = 32u;
    static constexpr size_t kWireSize = 83u; // 8+8+8+4+4+2+1+16+32

    uint64_t session_id = 0;
    uint64_t issued_at_ms = 0;
    uint64_t expires_at_ms = 0;
    uint32_t player_id = 0;
    uint32_t shard_id = 0;
    uint16_t skill_rating = 1000;
    uint8_t region_len = 0;
    std::array<char, kMaxRegionLen> region{};
    std::array<uint8_t, kSignatureSize> signature{};
};

[[nodiscard]] Status write_handoff_prepare(SpanWriter& w, const HandoffPreparePayload& p) noexcept;
[[nodiscard]] Status read_handoff_prepare(ByteReader& r, HandoffPreparePayload& out) noexcept;

[[nodiscard]] Status write_handoff_state(SpanWriter& w, const HandoffStatePayload& p) noexcept;
[[nodiscard]] Status read_handoff_state(ByteReader& r, HandoffStatePayload& out) noexcept;

[[nodiscard]] Status write_handoff_commit(SpanWriter& w, const HandoffCommitPayload& p) noexcept;
[[nodiscard]] Status read_handoff_commit(ByteReader& r, HandoffCommitPayload& out) noexcept;

[[nodiscard]] Status write_client_redirect(SpanWriter& w, const ClientRedirectPayload& p) noexcept;
[[nodiscard]] Status read_client_redirect(ByteReader& r, ClientRedirectPayload& out) noexcept;

[[nodiscard]] Status write_heartbeat(SpanWriter& w, const HeartbeatPayload& p) noexcept;
[[nodiscard]] Status read_heartbeat(ByteReader& r, HeartbeatPayload& out) noexcept;

[[nodiscard]] Status write_match_token_payload(SpanWriter& w, const MatchTokenPayload& p) noexcept;
[[nodiscard]] Status read_match_token_payload(ByteReader& r, MatchTokenPayload& out) noexcept;

class AckTracker {
public:
    // Records received packet sequence. Returns true if newly seen (not a duplicate within 32-pkt window).
    bool record_received(uint16_t seq) noexcept;

    [[nodiscard]] uint16_t ack() const noexcept { return remote_seq_; }
    [[nodiscard]] uint32_t ack_bits() const noexcept { return ack_bits_; }
    [[nodiscard]] bool has_received() const noexcept { return has_received_; }
    void reset() noexcept;

private:
    uint16_t remote_seq_ = 0;
    uint32_t ack_bits_ = 0;
    bool has_received_ = false;
};

struct ReliableEntry {
    uint16_t primary_seq = 0;
    std::array<uint16_t, 4> sent_seqs{};
    uint8_t sent_seq_count = 0;
    PacketType packet_type = PacketType::Reliable;
    double last_sent_sec = 0.0;
    uint32_t send_count = 0;
    NetworkVector<uint8_t> payload;
};

class ReliableChannel {
public:
    // Enqueues a reliable message up to kMaxReliableInFlight (64).
    // Returns assigned primary packet sequence, or ErrorCode::NetworkError if full.
    [[nodiscard]] Result<uint16_t> enqueue(PacketType type,
                                           std::span<const uint8_t> payload,
                                           double now_sec);

    // Marks any in-flight messages acknowledged by (ack, ack_bits) and removes them.
    void on_ack(uint16_t ack, uint32_t ack_bits) noexcept;

    // Allocates an outgoing sequence number for unreliable packets sharing the sequence space.
    [[nodiscard]] uint16_t allocate_sequence() noexcept { return next_seq_++; }

    // Collects messages due for initial send (send_count == 0) or RTT timeout retransmission.
    // Callback receives (const ReliableEntry& entry, uint16_t tx_seq).
    template <typename Fn>
    void collect_due(double now_sec, double rtt_timeout_sec, Fn&& on_send) {
        for (ReliableEntry& entry : in_flight_) {
            const bool initial = (entry.send_count == 0);
            const bool timed_out = !initial && ((now_sec - entry.last_sent_sec) >= rtt_timeout_sec);
            if (!initial && !timed_out) {
                continue;
            }
            uint16_t tx_seq = entry.primary_seq;
            if (!initial) {
                // If original sequence has fallen out of the 32-bit ack_bits window,
                // assign a fresh packet sequence alias so ack/ack_bits can still confirm it.
                if (seq_diff(next_seq_, entry.sent_seqs[entry.sent_seq_count - 1]) >= 28) {
                    tx_seq = next_seq_++;
                    if (entry.sent_seq_count < entry.sent_seqs.size()) {
                        entry.sent_seqs[entry.sent_seq_count++] = tx_seq;
                    } else {
                        entry.sent_seqs[1] = entry.sent_seqs[2];
                        entry.sent_seqs[2] = entry.sent_seqs[3];
                        entry.sent_seqs[3] = tx_seq;
                    }
                } else {
                    tx_seq = entry.sent_seqs[entry.sent_seq_count - 1];
                }
            }
            entry.last_sent_sec = now_sec;
            ++entry.send_count;
            on_send(entry, tx_seq);
        }
    }

    [[nodiscard]] size_t in_flight_count() const noexcept { return in_flight_.size(); }
    [[nodiscard]] uint16_t next_sequence() const noexcept { return next_seq_; }
    void remove_by_type(PacketType type) noexcept;
    void clear() noexcept;

private:
    NetworkVector<ReliableEntry> in_flight_;
    uint16_t next_seq_ = 1;
};

} // namespace stratum::network
