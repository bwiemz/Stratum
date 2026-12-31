#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/interest.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/transport.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::physics {
class PhysicsWorld;
}

namespace stratum::network {

struct ClientInputCmd {
    uint16_t input_seq = 0;
    uint32_t client_tick = 0;
    float move_x = 0.0f;
    float move_y = 0.0f;
    float move_z = 0.0f;
    uint32_t action_bits = 0;
    float dt = 1.0f / 60.0f;
    bool has_view_pos = false;
    Float3 view_pos{0.0f, 0.0f, 0.0f};
};

struct SnapshotHeader {
    static constexpr size_t kWireSize = 14u;

    uint32_t server_tick = 0;
    uint32_t baseline_tick = 0;
    uint16_t ack_input_seq = 0;
    uint16_t entity_count = 0;
    uint16_t removed_count = 0;
};

[[nodiscard]] Status write_input_cmd(SpanWriter& w, const ClientInputCmd& cmd) noexcept;
[[nodiscard]] Status read_input_cmd(ByteReader& r, ClientInputCmd& out) noexcept;

[[nodiscard]] Status write_snapshot_header(SpanWriter& w, const SnapshotHeader& hdr) noexcept;
[[nodiscard]] Status read_snapshot_header(ByteReader& r, SnapshotHeader& out) noexcept;

class SnapshotInterpolator {
public:
    static constexpr size_t kMaxBufferedSnapshots = 32u;

    explicit SnapshotInterpolator(double jitter_buffer_sec = 0.05) noexcept;

    void set_jitter_buffer(double sec) noexcept { jitter_buffer_sec_ = std::max(0.0, sec); }
    [[nodiscard]] double jitter_buffer() const noexcept { return jitter_buffer_sec_; }

    void push_snapshot(uint32_t server_tick,
                       double server_time_sec,
                       std::span<const NetEntityState> states,
                       std::span<const uint32_t> removed_ids = {});

    void sample(double render_time_sec,
                std::vector<NetEntityState>& out_states,
                std::vector<uint32_t>* out_removed = nullptr) const;

    void clear() noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;

    [[nodiscard]] size_t snapshot_count() const noexcept { return snapshots_.size(); }
    [[nodiscard]] uint32_t latest_tick() const noexcept;

private:
    struct BufferedSnapshot {
        uint32_t server_tick = 0;
        double time_sec = 0.0;
        NetworkVector<NetEntityState> states;
        NetworkVector<uint32_t> removed_ids;
    };

    double jitter_buffer_sec_ = 0.05;
    NetworkVector<BufferedSnapshot> snapshots_;
};

class ReplicationServer {
public:
    struct Config {
        float idle_timeout_sec = 5.0f;
        double rtt_resend_sec = 0.05;
        float default_view_radius = 100.0f;
        float aoi_exit_hysteresis = 0.10f; // Relative exit margin to prevent AOI boundary thrashing
        size_t mtu_bytes = kMaxPacketPayload;
        bool use_lwc_wire_coords = false;  // Emit sector+local quantized WorldCoord3 snapshots (<0.01 mm at +/-100 km)
    };

    ReplicationServer() = default;
    explicit ReplicationServer(const Config& cfg) noexcept : config_(cfg) {}
    ~ReplicationServer();

    ReplicationServer(const ReplicationServer&) = delete;
    ReplicationServer& operator=(const ReplicationServer&) = delete;
    ReplicationServer(ReplicationServer&&) noexcept = default;
    ReplicationServer& operator=(ReplicationServer&&) noexcept = default;

    void set_config(const Config& cfg) noexcept { config_ = cfg; }
    [[nodiscard]] const Config& config() const noexcept { return config_; }
    void set_world_origin(const WorldOriginState& origin) noexcept { world_origin_ = origin; }
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return world_origin_; }

    void receive_packets(double now_sec, ITransport& transport);
    void send_snapshots(double now_sec,
                        ecs::World& world,
                        ITransport& transport,
                        const physics::PhysicsWorld* physics = nullptr);
    void tick(double now_sec,
              ecs::World& world,
              ITransport& transport,
              const physics::PhysicsWorld* physics = nullptr);

    [[nodiscard]] Status send_reliable(uint32_t client_id,
                                       std::span<const uint8_t> payload,
                                       double now_sec,
                                       ITransport& transport);

    void set_client_view(uint32_t client_id, Float3 view_pos, float view_radius);
    void drain_inputs(uint32_t client_id, std::vector<ClientInputCmd>& out);

    [[nodiscard]] size_t client_count() const noexcept { return clients_.size(); }
    [[nodiscard]] bool has_client(uint32_t client_id) const noexcept;
    [[nodiscard]] std::optional<ClientInputCmd> last_input(uint32_t client_id) const noexcept;
    [[nodiscard]] uint32_t server_tick() const noexcept { return server_tick_; }
    [[nodiscard]] size_t last_snapshot_bytes_sent() const noexcept { return last_snapshot_bytes_sent_; }
    [[nodiscard]] size_t last_snapshot_entities_sent() const noexcept { return last_snapshot_entities_sent_; }
    [[nodiscard]] uint64_t resync_requests_handled() const noexcept { return resync_requests_handled_; }

    void clear() noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;

private:
    static constexpr size_t kMaxSentHistory = 32u;

    using WorldCoordMap = std::unordered_map<
        uint32_t,
        WorldCoord3,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, WorldCoord3>>>;

    struct SentSnapshotRecord {
        uint16_t packet_seq = 0;
        uint32_t server_tick = 0;
        bool is_full_resync = false;
        NetworkVector<NetEntityState> full_view;
        WorldCoordMap full_world_coords;
    };

    using StateMap = std::unordered_map<
        uint32_t,
        NetEntityState,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, NetEntityState>>>;

    struct ClientSession {
        uint32_t client_id = 0;
        NetAddress address{};
        Float3 view_position{0.0f, 0.0f, 0.0f};
        float view_radius = 100.0f;
        double last_heard_sec = 0.0;
        uint32_t acked_tick = 0;
        uint32_t resync_min_tick = 0;
        bool force_full_resync = false;
        uint16_t last_input_seq = 0;
        bool has_input_seq = false;
        bool input_ack_dirty = false;
        ClientInputCmd last_input{};
        NetworkVector<ClientInputCmd> received_inputs;
        ReliableChannel reliable_tx;
        AckTracker ack_rx;
        StateMap acked_states;
        WorldCoordMap acked_world_coords;
        NetworkVector<SentSnapshotRecord> sent_snapshots;
    };

    using ClientMap = std::unordered_map<
        uint32_t,
        ClientSession,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, ClientSession>>>;

    using AddressToClientMap = std::unordered_map<
        NetAddress,
        uint32_t,
        NetAddressHash,
        std::equal_to<NetAddress>,
        NetworkAllocator<std::pair<const NetAddress, uint32_t>>>;

    void flush_reliable(ClientSession& client, double now_sec, ITransport& transport);
    void process_ack_for_snapshots(ClientSession& client, uint16_t ack, uint32_t ack_bits);
    void remove_client(uint32_t client_id) noexcept;

    Config config_{};
    WorldOriginState world_origin_{};
    uint32_t server_tick_ = 0;
    uint32_t next_client_id_ = 1;
    size_t last_snapshot_bytes_sent_ = 0;
    size_t last_snapshot_entities_sent_ = 0;
    uint64_t resync_requests_handled_ = 0;

    InterestManager interest_;
    ClientMap clients_;
    AddressToClientMap addr_to_client_;
};

class ReplicationClient {
public:
    static constexpr size_t kMaxRedundantInputs = 6u;

    explicit ReplicationClient(double jitter_buffer_sec = 0.05);
    ~ReplicationClient();

    ReplicationClient(const ReplicationClient&) = delete;
    ReplicationClient& operator=(const ReplicationClient&) = delete;
    ReplicationClient(ReplicationClient&&) noexcept = default;
    ReplicationClient& operator=(ReplicationClient&&) noexcept = default;

    [[nodiscard]] Status connect(const NetAddress& server_addr,
                                 double now_sec,
                                 ITransport& transport,
                                 Float3 view_pos = {},
                                 float view_radius = 100.0f);

    [[nodiscard]] Status disconnect(double now_sec, ITransport& transport);

    [[nodiscard]] Status send_input(const ClientInputCmd& cmd,
                                    double now_sec,
                                    ITransport& transport);

    [[nodiscard]] Status send_reliable(std::span<const uint8_t> payload,
                                       double now_sec,
                                       ITransport& transport);

    void poll(double now_sec, ITransport& transport);

    void apply_to_world(double render_time_sec,
                        ecs::World& world,
                        uint32_t skip_predicted_net_id = 0);

    [[nodiscard]] bool is_connected() const noexcept { return connected_; }
    [[nodiscard]] uint32_t client_id() const noexcept { return client_id_; }
    [[nodiscard]] uint16_t last_ack_input_seq() const noexcept { return last_ack_input_seq_; }
    [[nodiscard]] uint32_t last_server_tick() const noexcept { return last_server_tick_; }
    [[nodiscard]] bool has_received_snapshot() const noexcept { return last_server_tick_ > 0; }
    [[nodiscard]] uint64_t stale_snapshots_dropped() const noexcept { return stale_snapshots_dropped_; }
    [[nodiscard]] uint64_t baseline_misses() const noexcept { return baseline_misses_; }
    [[nodiscard]] uint64_t resync_requests_sent() const noexcept { return resync_requests_sent_; }
    [[nodiscard]] uint64_t full_resyncs_received() const noexcept { return full_resyncs_received_; }
    [[nodiscard]] size_t reliable_in_flight_count() const noexcept { return reliable_tx_.in_flight_count(); }
    [[nodiscard]] uint16_t last_acked_packet_seq() const noexcept { return ack_rx_.ack(); }
    void set_world_origin(const WorldOriginState& origin);
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return world_origin_; }
    [[nodiscard]] const NetEntityState* latest_authoritative_state(uint32_t net_id) const noexcept;
    [[nodiscard]] std::optional<WorldCoord3> latest_authoritative_world_coord(uint32_t net_id) const noexcept;
    [[nodiscard]] bool pop_reliable_message(std::vector<uint8_t>& out_payload);
    [[nodiscard]] const SnapshotInterpolator& interpolator() const noexcept { return interpolator_; }
    [[nodiscard]] SnapshotInterpolator& interpolator() noexcept { return interpolator_; }

    void clear() noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;

private:
    static constexpr size_t kMaxBaselineHistory = 32u;

    using LwcWorldMap = std::unordered_map<
        uint32_t,
        WorldCoord3,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, WorldCoord3>>>;

    struct ReconstructedTick {
        uint32_t tick = 0;
        NetworkVector<NetEntityState> states;
        LwcWorldMap world_coords;
    };

    using AuthStateMap = std::unordered_map<
        uint32_t,
        NetEntityState,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, NetEntityState>>>;

    void flush_reliable(double now_sec, ITransport& transport);
    void send_resync_request(uint32_t missing_baseline_tick, double now_sec, ITransport& transport);
    const ReconstructedTick* find_baseline(uint32_t tick) const noexcept;

    WorldOriginState world_origin_{};
    NetAddress server_addr_{};
    bool connecting_ = false;
    bool connected_ = false;
    bool resync_requested_ = false;
    uint32_t client_id_ = 0;
    uint32_t last_server_tick_ = 0;
    uint16_t last_ack_input_seq_ = 0;
    double rtt_resend_sec_ = 0.05;
    double last_resync_req_sec_ = -1e9;
    uint64_t stale_snapshots_dropped_ = 0;
    uint64_t baseline_misses_ = 0;
    uint64_t resync_requests_sent_ = 0;
    uint64_t full_resyncs_received_ = 0;

    ReliableChannel reliable_tx_;
    AckTracker ack_rx_;
    SnapshotInterpolator interpolator_;
    AuthStateMap latest_auth_states_;
    LwcWorldMap latest_lwc_world_coords_;
    NetworkVector<ReconstructedTick> baseline_history_;
    NetworkVector<NetworkVector<uint8_t>> reliable_inbox_;
    NetworkVector<uint32_t> pending_removals_;
    NetworkVector<ClientInputCmd> recent_inputs_;
};

} // namespace stratum::network
