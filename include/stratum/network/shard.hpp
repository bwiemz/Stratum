#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/scalable_interest.hpp"
#include "stratum/network/transport.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::network {

inline constexpr uint32_t kInvalidShardId = UINT32_MAX;

[[nodiscard]] NetAddress redirect_payload_to_address(const ClientRedirectPayload& p) noexcept;
void set_redirect_payload_address(ClientRedirectPayload& p, const NetAddress& addr) noexcept;

struct ShardZone {
    uint32_t shard_id = 0;
    uint32_t col = 0;
    uint32_t row = 0;
    Float3 bounds_min{0.0f, -1000.0f, 0.0f};
    Float3 bounds_max{0.0f, 1000.0f, 0.0f};
    float ghost_border = 8.0f;
};

class WorldShardGrid {
public:
    WorldShardGrid() = default;
    WorldShardGrid(Float3 world_min,
                   Float3 world_max,
                   uint32_t cols,
                   uint32_t rows,
                   float ghost_border = 8.0f) noexcept;

    void configure(Float3 world_min,
                   Float3 world_max,
                   uint32_t cols,
                   uint32_t rows,
                   float ghost_border = 8.0f);

    // Automatically factors shard_count into balanced (cols, rows) with cols * rows == shard_count.
    static void compute_grid_dims(uint32_t shard_count, uint32_t& out_cols, uint32_t& out_rows) noexcept;

    [[nodiscard]] uint32_t shard_count() const noexcept { return static_cast<uint32_t>(zones_.size()); }
    [[nodiscard]] uint32_t cols() const noexcept { return cols_; }
    [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] float ghost_border() const noexcept { return ghost_border_; }
    [[nodiscard]] Float3 world_min() const noexcept { return world_min_; }
    [[nodiscard]] Float3 world_max() const noexcept { return world_max_; }
    [[nodiscard]] const ShardZone* zone(uint32_t shard_id) const noexcept;

    [[nodiscard]] uint32_t shard_for_position(Float3 pos) const noexcept;
    [[nodiscard]] bool is_inside_authoritative(uint32_t shard_id, Float3 pos) const noexcept;
    [[nodiscard]] bool is_inside_ghost_zone(uint32_t shard_id, Float3 pos) const noexcept;
    void ghost_shards_for_position(Float3 pos, std::vector<uint32_t>& out_shards) const;

    void clear() noexcept;

private:
    Float3 world_min_{-200.0f, -1000.0f, -200.0f};
    Float3 world_max_{200.0f, 1000.0f, 200.0f};
    uint32_t cols_ = 1;
    uint32_t rows_ = 1;
    float ghost_border_ = 8.0f;
    NetworkVector<ShardZone> zones_;
};

struct ShardEntityRecord {
    uint32_t net_id = 0;
    ecs::Entity ecs_entity = ecs::Entity::null();
    uint32_t owner_client_id = 0;
    uint32_t shard_id = 0;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 angular_velocity{0.0f, 0.0f, 0.0f};
    uint16_t last_input_seq = 0;
    uint16_t flags = 0;
    uint32_t dirty_mask = 0xFFFFFFFFu;
    uint32_t custom_state = 0;
    float interest_radius = 120.0f;
    uint32_t last_simulated_tick = 0;
    uint32_t sim_tick_count = 0;
    bool handoff_in_progress = false;
    uint64_t active_handoff_id = 0;
};

struct GhostEntityRecord {
    uint32_t net_id = 0;
    uint32_t authoritative_shard_id = 0;
    uint32_t owner_client_id = 0;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    uint32_t last_synced_tick = 0;
    bool read_only = true;
};

enum class HandoffPhase : uint8_t {
    None = 0,
    Prepare = 1,
    StateTransfer = 2,
    OwnershipCommit = 3,
    ClientRedirect = 4,
    Completed = 5,
    Aborted = 6
};

struct HandoffEventRecord {
    uint64_t handoff_id = 0;
    uint32_t net_id = 0;
    uint32_t owner_client_id = 0;
    uint32_t source_shard_id = 0;
    uint32_t target_shard_id = 0;
    uint32_t commit_tick = 0;
    HandoffPhase final_phase = HandoffPhase::None;
    bool prepare_wire_verified = false;
    bool state_wire_verified = false;
    bool commit_wire_verified = false;
    bool redirect_wire_verified = false;
    Float3 transferred_velocity{0.0f, 0.0f, 0.0f};
    uint16_t transferred_input_seq = 0;
};

class ServerShard {
public:
    ServerShard(const ShardZone& zone, NetAddress bind_addr, uint32_t max_entities = 8192u);
    ~ServerShard();

    ServerShard(const ServerShard&) = delete;
    ServerShard& operator=(const ServerShard&) = delete;

    [[nodiscard]] uint32_t shard_id() const noexcept { return zone_.shard_id; }
    [[nodiscard]] const ShardZone& zone() const noexcept { return zone_; }
    [[nodiscard]] const NetAddress& address() const noexcept { return address_; }
    void set_address(const NetAddress& addr) noexcept { address_ = addr; }

    [[nodiscard]] Status spawn_authoritative(const ShardEntityRecord& rec);
    [[nodiscard]] bool remove_authoritative(uint32_t net_id);
    [[nodiscard]] ShardEntityRecord* find_authoritative(uint32_t net_id) noexcept;
    [[nodiscard]] const ShardEntityRecord* find_authoritative(uint32_t net_id) const noexcept;
    [[nodiscard]] size_t authoritative_count() const noexcept { return authoritative_.size(); }

    void upsert_ghost(const GhostEntityRecord& ghost);
    void remove_ghost(uint32_t net_id);
    [[nodiscard]] const GhostEntityRecord* find_ghost(uint32_t net_id) const noexcept;
    [[nodiscard]] size_t ghost_count() const noexcept { return ghosts_.size(); }
    [[nodiscard]] size_t staged_handoff_count() const noexcept { return staged_handoffs_.size(); }
    void clear_ghosts() noexcept { ghosts_.clear(); }

    // 4-phase wire protocol handlers
    [[nodiscard]] Status handle_handoff_prepare(const HandoffPreparePayload& req,
                                                HandoffPreparePayload& out_ack);
    [[nodiscard]] Status handle_handoff_state(const HandoffStatePayload& state);
    [[nodiscard]] Status handle_handoff_commit_target(const HandoffCommitPayload& commit);
    [[nodiscard]] Status handle_handoff_commit_source(const HandoffCommitPayload& commit,
                                                      bool retain_as_ghost);

    void simulate_tick(uint32_t world_tick, float dt_sec);

    void collect_authoritative_states(NetworkVector<ScalableEntityState>& out) const;
    void collect_authoritative_records(std::vector<ShardEntityRecord>& out) const;

    [[nodiscard]] ecs::World& world() noexcept { return world_; }
    [[nodiscard]] const ecs::World& world() const noexcept { return world_; }
    [[nodiscard]] uint64_t total_sim_entity_ticks() const noexcept { return total_sim_entity_ticks_; }
    [[nodiscard]] uint64_t duplicate_tick_errors() const noexcept { return duplicate_tick_errors_; }
    [[nodiscard]] uint64_t dropped_tick_errors() const noexcept { return dropped_tick_errors_; }

    void clear() noexcept;

private:
    using AuthMap = std::unordered_map<
        uint32_t,
        ShardEntityRecord,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, ShardEntityRecord>>>;

    using GhostMap = std::unordered_map<
        uint32_t,
        GhostEntityRecord,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, GhostEntityRecord>>>;

    using StagedMap = std::unordered_map<
        uint64_t,
        HandoffStatePayload,
        std::hash<uint64_t>,
        std::equal_to<uint64_t>,
        NetworkAllocator<std::pair<const uint64_t, HandoffStatePayload>>>;

    void sync_entity_to_ecs(ShardEntityRecord& rec);

    ShardZone zone_{};
    NetAddress address_{};
    uint32_t max_entities_ = 8192u;
    ecs::World world_;
    AuthMap authoritative_;
    GhostMap ghosts_;
    StagedMap staged_handoffs_;
    uint64_t total_sim_entity_ticks_ = 0;
    uint64_t duplicate_tick_errors_ = 0;
    uint64_t dropped_tick_errors_ = 0;
};

struct ShardCoordinatorConfig {
    Float3 world_min{-200.0f, -1000.0f, -200.0f};
    Float3 world_max{200.0f, 1000.0f, 200.0f};
    uint32_t cols = 2;
    uint32_t rows = 1;
    float ghost_border = 8.0f;
    float handoff_hysteresis = 0.25f;
    uint16_t base_shard_port = 19000u;
    uint32_t max_entities_per_shard = 8192u;
};

class ShardCoordinator {
public:
    ShardCoordinator() = default;
    explicit ShardCoordinator(const ShardCoordinatorConfig& cfg);
    ~ShardCoordinator();

    ShardCoordinator(const ShardCoordinator&) = delete;
    ShardCoordinator& operator=(const ShardCoordinator&) = delete;

    void init(const ShardCoordinatorConfig& cfg);
    void clear() noexcept;

    [[nodiscard]] const WorldShardGrid& grid() const noexcept { return grid_; }
    [[nodiscard]] uint32_t shard_count() const noexcept { return static_cast<uint32_t>(shards_.size()); }
    [[nodiscard]] ServerShard* shard(uint32_t shard_id) noexcept;
    [[nodiscard]] const ServerShard* shard(uint32_t shard_id) const noexcept;

    // Spawns an entity on the shard owning its initial position. Returns assigned shard_id.
    [[nodiscard]] Result<uint32_t> spawn_entity(const ShardEntityRecord& rec);
    [[nodiscard]] bool remove_entity(uint32_t net_id);

    // Finds the sole authoritative shard currently owning net_id (or kInvalidShardId).
    [[nodiscard]] uint32_t authoritative_shard_of(uint32_t net_id) const noexcept;
    [[nodiscard]] ShardEntityRecord* find_authoritative_entity(uint32_t net_id) noexcept;
    [[nodiscard]] const ShardEntityRecord* find_authoritative_entity(uint32_t net_id) const noexcept;

    // Updates client input state on whichever shard owns their entity.
    [[nodiscard]] bool apply_entity_input(uint32_t net_id,
                                          uint16_t input_seq,
                                          Float3 velocity,
                                          Float3 angular_velocity = {});

    // Executes one cluster tick: simulates all shards, mirrors ghost border zones, and runs 4-phase handoffs.
    void step_tick(uint32_t world_tick, float dt_sec);

    // Manually triggers ghost synchronization and border crossing handoffs for world_tick.
    void sync_ghosts(uint32_t world_tick);
    uint32_t process_border_handoffs(uint32_t world_tick);

    // Collects all authoritative entities across all shards into a flat array for scalable interest.
    void collect_all_entities(NetworkVector<ScalableEntityState>& out) const;

    // Pops queued ClientRedirect packets generated by Phase 4 of authority handoffs.
    void drain_client_redirects(std::vector<ClientRedirectPayload>& out);

    [[nodiscard]] uint64_t handoffs_started() const noexcept { return handoffs_started_; }
    [[nodiscard]] uint64_t handoffs_completed() const noexcept { return handoffs_completed_; }
    [[nodiscard]] uint64_t handoffs_aborted() const noexcept { return handoffs_aborted_; }
    [[nodiscard]] uint64_t client_redirects_emitted() const noexcept { return client_redirects_emitted_; }
    [[nodiscard]] uint32_t total_ghost_count() const noexcept;
    [[nodiscard]] uint32_t total_authoritative_count() const noexcept;
    [[nodiscard]] uint64_t total_duplicate_tick_errors() const noexcept;
    [[nodiscard]] uint64_t total_dropped_tick_errors() const noexcept;
    [[nodiscard]] std::span<const HandoffEventRecord> handoff_history() const noexcept {
        return std::span<const HandoffEventRecord>(handoff_history_.data(), handoff_history_.size());
    }

private:
    using EntityOwnerMap = std::unordered_map<
        uint32_t,
        uint32_t,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, uint32_t>>>;

    [[nodiscard]] bool execute_four_phase_handoff(uint32_t net_id,
                                                  uint32_t src_shard_id,
                                                  uint32_t dst_shard_id,
                                                  uint32_t world_tick);

    ShardCoordinatorConfig config_{};
    WorldShardGrid grid_;
    std::vector<std::unique_ptr<ServerShard>> shards_;
    EntityOwnerMap entity_to_shard_;
    NetworkVector<ClientRedirectPayload> pending_redirects_;
    NetworkVector<HandoffEventRecord> handoff_history_;
    uint64_t next_handoff_id_ = 1;
    uint64_t handoffs_started_ = 0;
    uint64_t handoffs_completed_ = 0;
    uint64_t handoffs_aborted_ = 0;
    uint64_t client_redirects_emitted_ = 0;
};

} // namespace stratum::network
