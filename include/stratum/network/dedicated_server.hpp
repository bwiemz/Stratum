#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/job_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/lag_compensation.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/network/scalable_interest.hpp"
#include "stratum/network/shard.hpp"
#include "stratum/network/transport.hpp"
#include "stratum/physics/physics_world.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::network {

struct DedicatedServerConfig {
    uint16_t port = 0; // 0 = ephemeral when use_udp = true
    bool use_udp = false;
    bool use_simulated_impairment_clock = false; // If true, ImpairedTransport uses simulated time even with UdpTransport
    uint32_t shard_count = 2;
    uint32_t max_clients = 256;
    float tick_rate_hz = 20.0f;
    double client_budget_kbps = 64.0;
    double heartbeat_timeout_sec = 2.0;
    double reconnect_grace_sec = 2.0;
    double default_interp_delay_sec = 0.05;
    double max_lag_comp_rewind_sec = 0.5;
    Float3 world_min{-160.0f, -50.0f, -160.0f};
    Float3 world_max{160.0f, 50.0f, 160.0f};
    float ghost_border = 8.0f;
    float aoi_cell_size = 32.0f;
    float aoi_near_radius = 45.0f;
    float aoi_mid_radius = 120.0f;
    float aoi_far_radius = 280.0f;
    float client_view_radius = 280.0f;
    float entity_interest_radius = 280.0f;
    bool spread_client_spawns = false;
    std::string region = "us-east";
    std::string token_secret = "stratum-dedicated-secret";
    bool require_match_token = true;
    uint32_t worker_threads = 2;
    uint32_t extra_world_entities = 0;
    uint32_t loopback_bot_count = 0;
    LoopbackConfig loopback_config{};
    NetworkImpairmentProfile impairment_profile{};
};

struct DedicatedServerStats {
    uint32_t ticks_executed = 0;
    uint32_t shard_count = 0;
    uint32_t active_clients = 0;
    uint32_t peak_clients = 0;
    uint32_t replicated_entities = 0;
    uint32_t ghost_entities = 0;
    uint64_t packets_sent = 0;
    uint64_t packets_received = 0;
    uint64_t bytes_sent = 0;
    uint64_t bytes_received = 0;
    uint64_t handoffs_started = 0;
    uint64_t handoffs_completed = 0;
    uint64_t client_redirects_sent = 0;
    uint64_t heartbeats_received = 0;
    uint64_t heartbeat_evictions = 0;
    uint64_t reconnect_resyncs = 0;
    uint64_t orphaned_entities_reclaimed = 0;
    uint64_t stale_inputs_dropped = 0;
    uint64_t tokens_accepted = 0;
    uint64_t tokens_rejected = 0;
    uint64_t total_connects = 0;
    uint64_t total_disconnects = 0;
    uint64_t total_reconnects = 0;
    uint64_t lag_comp_queries = 0;
    uint64_t lag_comp_hits = 0;
    uint64_t lag_comp_rejected = 0;
    uint64_t near_updates = 0;
    uint64_t mid_updates = 0;
    uint64_t far_updates = 0;
    uint64_t aoi_total_pairs = 0;
    uint64_t aoi_culled_pairs = 0;
    uint64_t full_scan_fallbacks = 0;
    uint64_t bw_throttled_packets = 0;
    uint64_t full_state_equivalent_bytes = 0;
    uint64_t delta_encoded_bytes = 0;
    uint64_t snapshot_acks_received = 0;
    uint64_t snapshot_losses_detected = 0;
    double avg_congestion_scale = 1.0;
    double avg_srtt_ms = 0.0;
    double avg_client_kbps = 0.0;
    double peak_client_kbps = 0.0;
    double budget_kbps_cap = 64.0;
    bool budget_compliant = true;
    uint16_t bound_port = 0;
    double elapsed_sim_sec = 0.0;
};

// Lightweight client speaking Rank 33 MatchToken / Heartbeat / Input / DeltaSnapshot / ClientRedirect.
class DedicatedServerClient {
public:
    static constexpr size_t kMaxRedundantInputs = 6u;

    DedicatedServerClient() = default;
    ~DedicatedServerClient();

    DedicatedServerClient(const DedicatedServerClient&) = delete;
    DedicatedServerClient& operator=(const DedicatedServerClient&) = delete;

    [[nodiscard]] Status connect_with_token(const MatchToken& token,
                                            const NetAddress& server_addr,
                                            ITransport& transport,
                                            double now_sec);

    [[nodiscard]] Status send_heartbeat(ITransport& transport, double now_sec);
    [[nodiscard]] Status request_resync(ITransport& transport, double now_sec);
    [[nodiscard]] Status send_input(const ClientInputCmd& cmd, ITransport& transport);
    [[nodiscard]] Status disconnect(ITransport& transport);

    void poll(ITransport& transport, double now_sec);

    [[nodiscard]] bool is_connected() const noexcept { return connected_; }
    [[nodiscard]] uint32_t client_id() const noexcept { return client_id_; }
    [[nodiscard]] uint32_t current_shard_id() const noexcept { return current_shard_id_; }
    [[nodiscard]] uint32_t last_server_tick() const noexcept { return last_server_tick_; }
    [[nodiscard]] uint32_t last_baseline_tick() const noexcept { return last_baseline_tick_; }
    [[nodiscard]] uint16_t last_ack_input_seq() const noexcept { return last_ack_input_seq_; }
    [[nodiscard]] bool last_snapshot_was_full_resync() const noexcept { return last_full_resync_; }
    [[nodiscard]] uint64_t snapshots_received() const noexcept { return snapshots_received_; }
    [[nodiscard]] uint64_t stale_snapshots_dropped() const noexcept { return stale_snapshots_dropped_; }
    [[nodiscard]] uint64_t entities_removed() const noexcept { return entities_removed_; }
    [[nodiscard]] uint64_t heartbeats_acked() const noexcept { return heartbeats_acked_; }
    [[nodiscard]] uint64_t redirects_received() const noexcept { return redirects_received_; }
    [[nodiscard]] double measured_rtt_sec() const noexcept { return measured_rtt_sec_; }
    [[nodiscard]] size_t known_entity_count() const noexcept { return known_entities_.size(); }
    [[nodiscard]] const DeltaEntityRecord* find_entity(uint32_t net_id) const noexcept;
    void clear_local_state() noexcept;

private:
    using EntityMap = std::unordered_map<
        uint32_t,
        DeltaEntityRecord,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, DeltaEntityRecord>>>;

    NetAddress server_addr_{};
    bool connected_ = false;
    uint32_t client_id_ = 0;
    uint32_t current_shard_id_ = 0;
    uint16_t tx_seq_ = 1;
    uint32_t hb_seq_ = 1;
    uint32_t last_server_tick_ = 0;
    uint32_t last_baseline_tick_ = 0;
    uint16_t last_ack_input_seq_ = 0;
    bool last_full_resync_ = false;
    uint64_t snapshots_received_ = 0;
    uint64_t stale_snapshots_dropped_ = 0;
    uint64_t entities_removed_ = 0;
    uint64_t heartbeats_acked_ = 0;
    uint64_t redirects_received_ = 0;
    double measured_rtt_sec_ = 0.0;
    AckTracker ack_rx_;
    EntityMap known_entities_;
    NetworkVector<ClientInputCmd> recent_inputs_;
};

class DedicatedServer {
public:
    DedicatedServer() = default;
    ~DedicatedServer();

    DedicatedServer(const DedicatedServer&) = delete;
    DedicatedServer& operator=(const DedicatedServer&) = delete;

    [[nodiscard]] Status init(const DedicatedServerConfig& cfg,
                              std::shared_ptr<LoopbackHub> external_hub = nullptr);

    void shutdown() noexcept;

    // Seed or remove a world entity (e.g. from a .stscene or stress test setup).
    [[nodiscard]] Result<uint32_t> spawn_world_entity(uint32_t net_id,
                                                      Float3 pos,
                                                      Float3 vel,
                                                      float radius = 0.75f,
                                                      uint32_t owner_client_id = 0);
    bool remove_world_entity(uint32_t net_id);

    // Executes one authoritative tick (polling network, stepping bots/shards, lag-comp history, parallel snapshots).
    void tick(double dt_sec = 0.0);

    // Runs N ticks deterministically.
    void run_ticks(uint32_t tick_count);

    // Executes a lag-compensated raycast through the server's authoritative LagCompensationHistory + PhysicsWorld.
    [[nodiscard]] LagCompRaycastResult validate_hit_raycast(Vec3 origin,
                                                            Vec3 direction,
                                                            float max_dist,
                                                            double client_rtt_sec,
                                                            uint32_t shooter_net_id = 0,
                                                            double interp_delay_sec = 0.0);

    // Executes strict authoritative lag-compensated hit validation (raycast/sphere, tick/timestamp, NaN/future/expired checks).
    [[nodiscard]] LagCompHitResult verify_lag_compensated_hit(const LagCompHitRequest& req);

    [[nodiscard]] bool is_running() const noexcept { return initialized_; }
    [[nodiscard]] NetAddress server_address() const noexcept;
    [[nodiscard]] uint16_t bound_port() const noexcept;
    [[nodiscard]] double now_sec() const noexcept { return now_sec_; }
    [[nodiscard]] uint32_t current_tick() const noexcept { return current_tick_; }
    [[nodiscard]] uint64_t session_id() const noexcept { return session_id_; }
    [[nodiscard]] DedicatedServerStats stats() const noexcept;
    [[nodiscard]] ImpairmentTelemetry impairment_telemetry() const;
    [[nodiscard]] double client_smoothed_rtt_sec(uint32_t client_id) const noexcept;
    [[nodiscard]] double client_rtt_var_sec(uint32_t client_id) const noexcept;
    [[nodiscard]] size_t physics_body_count() const noexcept { return entity_physics_bodies_.size(); }
    [[nodiscard]] ImpairedTransport* impaired_transport() noexcept { return impaired_transport_; }

    [[nodiscard]] ShardCoordinator& shards() noexcept { return shards_; }
    [[nodiscard]] const ShardCoordinator& shards() const noexcept { return shards_; }
    [[nodiscard]] ScalableInterestManager& interest() noexcept { return interest_; }
    [[nodiscard]] const ScalableInterestManager& interest() const noexcept { return interest_; }
    [[nodiscard]] LagCompensationHistory& lag_comp() noexcept { return lag_comp_; }
    [[nodiscard]] const LagCompensationHistory& lag_comp() const noexcept { return lag_comp_; }
    [[nodiscard]] SessionDirectory& directory() noexcept { return directory_; }
    [[nodiscard]] Matchmaker& matchmaker() noexcept { return matchmaker_; }
    [[nodiscard]] physics::PhysicsWorld& physics() noexcept { return physics_; }
    [[nodiscard]] std::shared_ptr<LoopbackHub> loopback_hub() const noexcept { return loopback_hub_; }

private:
    struct ConnectedClient {
        uint32_t client_id = 0;
        uint32_t player_id = 0;
        uint32_t owned_net_id = 0;
        uint32_t shard_id = 0;
        NetAddress address{};
        Float3 view_position{0.0f, 0.0f, 0.0f};
        double last_heard_sec = 0.0;
        double last_rtt_sec = 0.05;
        double srtt_sec = 0.05;
        double rttvar_sec = 0.025;
        bool has_rtt_sample = false;
        double interp_delay_sec = 0.05;
        uint16_t last_input_seq = 0;
        bool has_input_seq = false;
        uint16_t tx_seq = 1;
        AckTracker ack_rx;
    };

    struct DisconnectedEntityGrace {
        uint32_t player_id = 0;
        uint32_t net_id = 0;
        double evicted_at_sec = 0.0;
    };

    struct LoopbackBot {
        uint32_t player_id = 0;
        std::unique_ptr<ITransport> transport;
        ImpairedTransport* impaired_transport = nullptr;
        DedicatedServerClient client;
        MatchToken token{};
        Float3 home_pos{0.0f, 1.0f, 0.0f};
        Float3 move_dir{1.0f, 0.0f, 0.0f};
        float speed = 16.0f;
        uint16_t input_seq = 1;
    };

    using ClientMap = std::unordered_map<
        uint32_t,
        ConnectedClient,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, ConnectedClient>>>;

    using AddrMap = std::unordered_map<
        NetAddress,
        uint32_t,
        NetAddressHash,
        std::equal_to<NetAddress>,
        NetworkAllocator<std::pair<const NetAddress, uint32_t>>>;

    using PlayerToNetIdMap = std::unordered_map<
        uint32_t,
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, uint32_t>>>;

    using NetToBodyMap = std::unordered_map<
        uint32_t,
        physics::BodyHandle,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, physics::BodyHandle>>>;

    using PlayerIdSet = std::unordered_set<
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<uint32_t>>;

    void poll_incoming_packets();
    void handle_packet(const NetAddress& src, const PacketHeader& hdr, std::span<const uint8_t> payload);
    void accept_client_connection(const NetAddress& src,
                                  uint32_t player_id,
                                  uint32_t requested_shard,
                                  const PacketHeader& rx_hdr);
    void evict_timed_out_clients();
    void reap_expired_disconnected_entities();
    void destroy_owned_entity(uint32_t net_id, uint32_t player_id);
    void step_loopback_bots(double dt_sec);
    void sync_physics_and_record_history();
    void broadcast_snapshots(double dt_sec);
    void send_client_redirects();
    void send_raw_packet(const NetAddress& dst, const PacketHeader& hdr, std::span<const uint8_t> payload);

    DedicatedServerConfig config_{};
    bool initialized_ = false;
    uint32_t current_tick_ = 0;
    double now_sec_ = 0.0;
    uint32_t next_client_id_ = 1;
    uint32_t next_entity_net_id_ = 1000;
    uint64_t session_id_ = 0;

    std::unique_ptr<core::JobSystem> jobs_;
    std::shared_ptr<LoopbackHub> loopback_hub_;
    std::unique_ptr<ITransport> transport_;
    ImpairedTransport* impaired_transport_ = nullptr;

    ShardCoordinator shards_;
    ScalableInterestManager interest_;
    LagCompensationHistory lag_comp_;
    SessionDirectory directory_;
    Matchmaker matchmaker_;
    physics::PhysicsWorld physics_;

    ClientMap clients_;
    AddrMap addr_to_client_;
    PlayerToNetIdMap player_owned_entity_;
    PlayerIdSet seen_player_ids_;
    NetToBodyMap entity_physics_bodies_;
    NetworkVector<DisconnectedEntityGrace> disconnected_grace_;
    std::vector<std::unique_ptr<LoopbackBot>> bots_;

    NetworkVector<ScalableEntityState> scratch_entities_;
    NetworkVector<EncodedClientSnapshot> scratch_snapshots_;

    DedicatedServerStats stats_{};
};

} // namespace stratum::network
