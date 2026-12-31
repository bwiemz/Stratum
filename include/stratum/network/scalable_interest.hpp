#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/network/protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::network {

enum class ReplicationTier : uint8_t {
    Near = 0,   // Default 20 Hz
    Mid = 1,    // Default 10 Hz
    Far = 2,    // Default 4 Hz
    Culled = 3
};

struct ComponentGroupMask {
    static constexpr uint8_t kNone = 0u;
    static constexpr uint8_t kPosition = 1u << 0;     // 12 bytes quantized
    static constexpr uint8_t kOrientation = 1u << 1;  // 8 bytes smallest-3
    static constexpr uint8_t kVelocity = 1u << 2;     // 12 bytes
    static constexpr uint8_t kFlags = 1u << 3;        // 2 bytes
    static constexpr uint8_t kCustom = 1u << 4;       // 4 bytes gameplay word
    static constexpr uint8_t kAll = kPosition | kOrientation | kVelocity | kFlags | kCustom;
};

struct ScalableEntityState {
    uint32_t net_id = 0;
    uint32_t owner_client_id = 0;
    uint32_t shard_id = 0;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    uint16_t flags = 0;
    uint32_t custom_state = 0;
    float interest_radius = 120.0f;
    float base_priority = 1.0f;
    uint8_t dirty_groups = ComponentGroupMask::kAll;

    [[nodiscard]] NetEntityState to_net_entity_state() const noexcept;
};

struct DeltaEntityRecord {
    uint32_t net_id = 0;
    uint8_t group_mask = 0;
    ReplicationTier tier = ReplicationTier::Near;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    uint16_t flags = 0;
    uint32_t custom_state = 0;
};

struct DeltaSnapshotHeader {
    static constexpr size_t kWireSize = 16u;

    uint32_t server_tick = 0;
    uint32_t baseline_tick = 0;
    uint16_t ack_input_seq = 0;
    uint16_t entity_count = 0;
    uint16_t removed_count = 0;
    uint16_t flags = 0; // bit 0 = full resync
    static constexpr uint16_t kFlagFullResync = 1u << 0;
};

[[nodiscard]] uint8_t compute_component_delta_mask(const ScalableEntityState& current,
                                                   const ScalableEntityState& baseline) noexcept;
[[nodiscard]] size_t delta_record_wire_size(uint8_t group_mask) noexcept;
[[nodiscard]] Status write_delta_snapshot_header(SpanWriter& w, const DeltaSnapshotHeader& hdr) noexcept;
[[nodiscard]] Status read_delta_snapshot_header(ByteReader& r, DeltaSnapshotHeader& out) noexcept;
[[nodiscard]] Status write_delta_entity(SpanWriter& w, const DeltaEntityRecord& rec) noexcept;
[[nodiscard]] Status read_delta_entity(ByteReader& r, DeltaEntityRecord& out) noexcept;

struct ScalableInterestConfig {
    float cell_size = 32.0f;
    float near_radius = 45.0f;
    float mid_radius = 120.0f;
    float far_radius = 280.0f;
    float server_tick_hz = 20.0f;
    float near_hz = 20.0f;
    float mid_hz = 10.0f;
    float far_hz = 4.0f;
    float default_client_kbps = 64.0f;
    size_t mtu_bytes = kMaxPacketPayload;
    float priority_accum_rate = 1.25f;
    float aoi_exit_hysteresis = 0.10f;
    bool strict_kbps_cap = true;
};

class ClientBandwidthBudget {
public:
    explicit ClientBandwidthBudget(double max_kbps = 64.0,
                                   size_t mtu_bytes = kMaxPacketPayload,
                                   bool strict_cap = true) noexcept;

    void configure(double max_kbps, size_t mtu_bytes, bool strict_cap = true) noexcept;
    void reset() noexcept;

    // Refills token bucket for a tick of duration dt_sec and returns max bytes allowed this tick.
    [[nodiscard]] size_t begin_tick(double dt_sec) noexcept;

    // Records actual bytes consumed in this tick (including packet header overhead).
    void record_bytes_sent(size_t bytes) noexcept;

    // Updates AIMD congestion scale based on packet delivery feedback (lost=true decreases rate).
    void on_delivery_feedback(bool packet_lost) noexcept;

    [[nodiscard]] double max_kbps() const noexcept { return max_kbps_; }
    [[nodiscard]] double effective_kbps() const noexcept { return max_kbps_ * congestion_scale_; }
    [[nodiscard]] double congestion_scale() const noexcept { return congestion_scale_; }
    [[nodiscard]] double observed_kbps() const noexcept;
    [[nodiscard]] double smoothed_loss_rate() const noexcept { return smoothed_loss_; }
    [[nodiscard]] uint64_t packets_acked() const noexcept { return packets_acked_; }
    [[nodiscard]] uint64_t packets_lost() const noexcept { return packets_lost_; }
    [[nodiscard]] uint64_t total_bytes_sent() const noexcept { return total_bytes_sent_; }
    [[nodiscard]] double total_elapsed_sec() const noexcept { return total_elapsed_sec_; }
    [[nodiscard]] bool within_cap(double tolerance_kbps = 0.5) const noexcept;

private:
    double max_kbps_ = 64.0;
    size_t mtu_bytes_ = kMaxPacketPayload;
    bool strict_cap_ = true;
    double token_bytes_ = 0.0;
    double congestion_scale_ = 1.0;
    double smoothed_loss_ = 0.0;
    uint64_t packets_acked_ = 0;
    uint64_t packets_lost_ = 0;
    uint64_t total_bytes_sent_ = 0;
    double total_elapsed_sec_ = 0.0;
};

struct ScalableClientView {
    uint32_t client_id = 0;
    uint32_t shard_id = 0;
    Float3 view_position{0.0f, 0.0f, 0.0f};
    float view_radius = 280.0f;
    double max_kbps = 64.0;
    uint16_t ack_input_seq = 0;
    bool force_full_resync = false;
};

struct EncodedClientSnapshot {
    uint32_t client_id = 0;
    uint32_t server_tick = 0;
    uint32_t baseline_tick = 0;
    uint16_t packet_seq = 0;
    uint16_t entity_count = 0;
    uint16_t removed_count = 0;
    uint32_t near_count = 0;
    uint32_t mid_count = 0;
    uint32_t far_count = 0;
    uint32_t deferred_count = 0;
    uint32_t aoi_visible_count = 0;
    uint32_t aoi_culled_count = 0;
    uint32_t spatial_cells_probed = 0;
    size_t payload_bytes = 0;
    size_t datagram_bytes = 0;
    size_t full_state_equivalent_bytes = 0;
    size_t delta_encoded_bytes = 0;
    double observed_kbps = 0.0;
    bool full_resync = false;
    bool bw_throttled = false;
    bool used_full_scan_fallback = false;
    NetworkVector<uint8_t> datagram;
};

struct ScalableEncodeStats {
    uint32_t client_count = 0;
    uint32_t entity_count = 0;
    uint64_t total_bytes = 0;
    uint64_t total_entities_encoded = 0;
    uint64_t near_updates = 0;
    uint64_t mid_updates = 0;
    uint64_t far_updates = 0;
    uint64_t deferred_entities = 0;
    uint64_t aoi_total_pairs = 0;
    uint64_t aoi_culled_pairs = 0;
    uint64_t spatial_cells_probed = 0;
    uint64_t full_scan_fallbacks = 0;
    uint64_t bw_throttled_packets = 0;
    uint64_t full_state_equivalent_bytes = 0;
    uint64_t delta_encoded_bytes = 0;
    double avg_client_kbps = 0.0;
    double max_client_kbps = 0.0;
    bool all_within_budget = true;
};

class ScalableInterestManager {
public:
    explicit ScalableInterestManager(const ScalableInterestConfig& cfg = {}) noexcept;
    ~ScalableInterestManager();

    ScalableInterestManager(const ScalableInterestManager&) = delete;
    ScalableInterestManager& operator=(const ScalableInterestManager&) = delete;
    ScalableInterestManager(ScalableInterestManager&&) noexcept = default;
    ScalableInterestManager& operator=(ScalableInterestManager&&) noexcept = default;

    void set_config(const ScalableInterestConfig& cfg) noexcept;
    [[nodiscard]] const ScalableInterestConfig& config() const noexcept { return config_; }

    // Registers / updates / removes client slots (call on main thread before parallel encode).
    void upsert_client(const ScalableClientView& view);
    void remove_client(uint32_t client_id);
    void reset_client_baseline(uint32_t client_id);
    void notify_client_packet_delivery(uint32_t client_id, uint16_t packet_seq, bool delivered);

    // Processes (ack, ack_bits) from a client's snapshot AckTracker:
    // confirms acked snapshot sequences and marks unacked snapshots past the reorder window as lost.
    void process_client_acks(uint32_t client_id,
                             uint16_t ack,
                             uint32_t ack_bits,
                             uint32_t* out_acked = nullptr,
                             uint32_t* out_lost = nullptr);

    [[nodiscard]] size_t client_count() const noexcept { return clients_.size(); }
    [[nodiscard]] const ClientBandwidthBudget* client_budget(uint32_t client_id) const noexcept;
    [[nodiscard]] uint32_t client_unique_entities_sent(uint32_t client_id) const noexcept;
    [[nodiscard]] int32_t client_reorder_window(uint32_t client_id) const noexcept;
    [[nodiscard]] bool client_needs_full_resync(uint32_t client_id) const noexcept;

    // Rebuilds immutable CSR spatial hash over entities (main thread).
    void rebuild_entities(std::span<const ScalableEntityState> entities);

    [[nodiscard]] ReplicationTier classify_tier(float distance, float client_view_radius) const noexcept;
    [[nodiscard]] uint32_t tier_interval_ticks(ReplicationTier tier) const noexcept;

    // Encodes per-client delta snapshots in parallel via core::JobSystem (or serially if jobs == nullptr).
    // Guaranteed lock-free and data-race-free under TSan: each worker accesses disjoint client slots.
    ScalableEncodeStats encode_snapshots(uint32_t server_tick,
                                         double dt_sec,
                                         core::JobSystem* jobs,
                                         NetworkVector<EncodedClientSnapshot>& out_snapshots);

    void clear() noexcept;

private:
    struct CellCoord {
        int32_t x = 0;
        int32_t y = 0;
        int32_t z = 0;
        bool operator==(const CellCoord& other) const noexcept = default;
    };

    struct CellCoordHash {
        [[nodiscard]] size_t operator()(const CellCoord& c) const noexcept;
    };

    struct EntityBaseline {
        ScalableEntityState state{};
        uint32_t last_sent_tick = 0;
        uint32_t removal_sent_tick = 0;
        float priority_accum = 0.0f;
        bool ever_sent = false;
        bool ever_counted = false;
        bool pending_removal = false;
    };

    struct SentPacketRecord {
        uint16_t packet_seq = 0;
        uint32_t server_tick = 0;
        bool is_full_resync = false;
        NetworkVector<ScalableEntityState> sent_states;
        NetworkVector<uint32_t> sent_removed_ids;
    };

    using BaselineMap = std::unordered_map<
        uint32_t,
        EntityBaseline,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, EntityBaseline>>>;

    using EntityIndexMap = std::unordered_map<
        uint32_t,
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, uint32_t>>>;

    using IdSet = std::unordered_set<
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<uint32_t>>;

    struct CandidateItem {
        uint32_t entity_idx = 0;
        uint32_t net_id = 0;
        float score = 0.0f;
        float distance = 0.0f;
        ReplicationTier tier = ReplicationTier::Near;
        uint8_t delta_mask = ComponentGroupMask::kAll;
        bool is_new = false;
    };

    struct ClientSlot {
        ScalableClientView view{};
        ClientBandwidthBudget budget{};
        uint16_t next_packet_seq = 1;
        uint32_t acked_baseline_tick = 0;
        uint32_t unique_entities_replicated = 0;
        bool has_received_any_ack = false;
        bool resync_in_flight = false;
        uint16_t resync_in_flight_seq = 0;
        uint32_t resync_sent_tick = 0;
        uint16_t highest_acked_seq = 0;
        uint32_t prev_ack_bits = 0;
        bool has_highest_acked = false;
        int32_t adaptive_reorder_window = 3;
        uint32_t clean_ack_streak = 0;
        BaselineMap baselines;
        IdSet ever_replicated_ids;
        NetworkVector<SentPacketRecord> pending_packets;
        NetworkVector<CandidateItem> scratch_candidates;
        NetworkVector<uint32_t> scratch_removed;
    };

    struct CellBucket {
        CellCoord coord{};
        uint32_t offset = 0;
        uint32_t count = 0;
    };

    using CellLookupMap = std::unordered_map<
        CellCoord,
        uint32_t,
        CellCoordHash,
        std::equal_to<CellCoord>,
        NetworkAllocator<std::pair<const CellCoord, uint32_t>>>;

    using ClientIndexMap = std::unordered_map<
        uint32_t,
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, uint32_t>>>;

    [[nodiscard]] CellCoord to_cell(Float3 p) const noexcept;
    static void revert_lost_packet_baselines(ClientSlot& slot, const SentPacketRecord& pkt) noexcept;
    static void confirm_acked_packet(ClientSlot& slot, const SentPacketRecord& pkt) noexcept;
    void encode_single_client(uint32_t client_slot_idx,
                              uint32_t server_tick,
                              double dt_sec,
                              EncodedClientSnapshot& out) const;

    ScalableInterestConfig config_{};
    float inv_cell_size_ = 1.0f / 32.0f;
    float max_grid_entity_radius_ = 0.0f;
    bool has_grid_cells_ = false;
    CellCoord occupied_min_cell_{};
    CellCoord occupied_max_cell_{};

    // Immutable spatial index during parallel encode
    NetworkVector<ScalableEntityState> entities_;
    EntityIndexMap entity_id_to_idx_;
    NetworkVector<uint32_t> global_indices_;
    NetworkVector<uint32_t> cell_entity_indices_;
    NetworkVector<CellBucket> cell_buckets_;
    CellLookupMap cell_lookup_;

    // Disjoint per-client mutable slots (mutable so encode_single_client can stay const on shared grid)
    mutable NetworkVector<ClientSlot> clients_;
    ClientIndexMap client_id_to_slot_;
};

} // namespace stratum::network
