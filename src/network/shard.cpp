#include "stratum/network/shard.hpp"

#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace stratum::network {

NetAddress redirect_payload_to_address(const ClientRedirectPayload& p) noexcept {
    NetAddress addr{};
    addr.family = (p.address_family == 1u) ? AddressFamily::IPv6 : AddressFamily::IPv4;
    addr.bytes = p.address_bytes;
    addr.port = p.address_port;
    return addr;
}

void set_redirect_payload_address(ClientRedirectPayload& p, const NetAddress& addr) noexcept {
    p.address_family = (addr.family == AddressFamily::IPv6) ? 1u : 0u;
    p.address_bytes = addr.bytes;
    p.address_port = addr.port;
}

// --- WorldShardGrid ---

WorldShardGrid::WorldShardGrid(Float3 world_min,
                               Float3 world_max,
                               uint32_t cols,
                               uint32_t rows,
                               float ghost_border) noexcept {
    configure(world_min, world_max, cols, rows, ghost_border);
}

void WorldShardGrid::compute_grid_dims(uint32_t shard_count, uint32_t& out_cols, uint32_t& out_rows) noexcept {
    const uint32_t n = std::max<uint32_t>(1u, shard_count);
    uint32_t best_rows = 1u;
    const uint32_t limit = static_cast<uint32_t>(std::sqrt(static_cast<double>(n)));
    for (uint32_t r = limit; r >= 1u; --r) {
        if ((n % r) == 0u) {
            best_rows = r;
            break;
        }
    }
    out_rows = best_rows;
    out_cols = n / best_rows;
}

void WorldShardGrid::configure(Float3 world_min,
                               Float3 world_max,
                               uint32_t cols,
                               uint32_t rows,
                               float ghost_border) {
    world_min_ = world_min;
    world_max_ = Float3{
        std::max(world_max.x, world_min.x + 1.0f),
        std::max(world_max.y, world_min.y + 1.0f),
        std::max(world_max.z, world_min.z + 1.0f)
    };
    cols_ = std::max<uint32_t>(1u, cols);
    rows_ = std::max<uint32_t>(1u, rows);
    ghost_border_ = std::max(0.0f, ghost_border);

    zones_.clear();
    zones_.reserve(static_cast<size_t>(cols_) * static_cast<size_t>(rows_));

    const float cell_w = (world_max_.x - world_min_.x) / static_cast<float>(cols_);
    const float cell_d = (world_max_.z - world_min_.z) / static_cast<float>(rows_);

    for (uint32_t r = 0; r < rows_; ++r) {
        for (uint32_t c = 0; c < cols_; ++c) {
            ShardZone z{};
            z.shard_id = r * cols_ + c;
            z.col = c;
            z.row = r;
            z.bounds_min = Float3{
                world_min_.x + static_cast<float>(c) * cell_w,
                world_min_.y,
                world_min_.z + static_cast<float>(r) * cell_d
            };
            z.bounds_max = Float3{
                (c + 1u == cols_) ? world_max_.x : (world_min_.x + static_cast<float>(c + 1u) * cell_w),
                world_max_.y,
                (r + 1u == rows_) ? world_max_.z : (world_min_.z + static_cast<float>(r + 1u) * cell_d)
            };
            z.ghost_border = ghost_border_;
            zones_.push_back(z);
        }
    }
}

void WorldShardGrid::clear() noexcept {
    zones_.clear();
    zones_.shrink_to_fit();
    cols_ = 1;
    rows_ = 1;
}

const ShardZone* WorldShardGrid::zone(uint32_t shard_id) const noexcept {
    if (shard_id >= zones_.size()) {
        return nullptr;
    }
    return &zones_[shard_id];
}

uint32_t WorldShardGrid::shard_for_position(Float3 pos) const noexcept {
    if (zones_.empty()) {
        return kInvalidShardId;
    }
    const float span_x = std::max(1e-4f, world_max_.x - world_min_.x);
    const float span_z = std::max(1e-4f, world_max_.z - world_min_.z);
    const float nx = std::clamp((pos.x - world_min_.x) / span_x, 0.0f, 1.0f);
    const float nz = std::clamp((pos.z - world_min_.z) / span_z, 0.0f, 1.0f);

    uint32_t c = static_cast<uint32_t>(std::floor(nx * static_cast<float>(cols_)));
    uint32_t r = static_cast<uint32_t>(std::floor(nz * static_cast<float>(rows_)));
    if (c >= cols_) c = cols_ - 1u;
    if (r >= rows_) r = rows_ - 1u;
    return r * cols_ + c;
}

bool WorldShardGrid::is_inside_authoritative(uint32_t shard_id, Float3 pos) const noexcept {
    const ShardZone* z = zone(shard_id);
    if (!z) {
        return false;
    }
    const bool x_ok = (pos.x >= z->bounds_min.x) &&
                      ((z->col + 1u == cols_) ? (pos.x <= z->bounds_max.x) : (pos.x < z->bounds_max.x));
    const bool z_ok = (pos.z >= z->bounds_min.z) &&
                      ((z->row + 1u == rows_) ? (pos.z <= z->bounds_max.z) : (pos.z < z->bounds_max.z));
    return x_ok && z_ok;
}

bool WorldShardGrid::is_inside_ghost_zone(uint32_t shard_id, Float3 pos) const noexcept {
    const ShardZone* z = zone(shard_id);
    if (!z) {
        return false;
    }
    const float g = z->ghost_border;
    const bool in_expanded = (pos.x >= z->bounds_min.x - g) && (pos.x <= z->bounds_max.x + g) &&
                             (pos.z >= z->bounds_min.z - g) && (pos.z <= z->bounds_max.z + g);
    return in_expanded && (shard_for_position(pos) != shard_id);
}

void WorldShardGrid::ghost_shards_for_position(Float3 pos, std::vector<uint32_t>& out_shards) const {
    out_shards.clear();
    const uint32_t auth_id = shard_for_position(pos);
    for (const ShardZone& z : zones_) {
        if (z.shard_id == auth_id) {
            continue;
        }
        const float g = z.ghost_border;
        if (pos.x >= z.bounds_min.x - g && pos.x <= z.bounds_max.x + g &&
            pos.z >= z.bounds_min.z - g && pos.z <= z.bounds_max.z + g) {
            out_shards.push_back(z.shard_id);
        }
    }
}

// --- ServerShard ---

ServerShard::ServerShard(const ShardZone& zone, NetAddress bind_addr, uint32_t max_entities)
    : zone_(zone), address_(bind_addr), max_entities_(std::max<uint32_t>(1u, max_entities)) {}

ServerShard::~ServerShard() {
    clear();
}

void ServerShard::clear() noexcept {
    authoritative_.clear();
    ghosts_.clear();
    staged_handoffs_.clear();
    world_.clear();
    total_sim_entity_ticks_ = 0;
    duplicate_tick_errors_ = 0;
    dropped_tick_errors_ = 0;
}

void ServerShard::sync_entity_to_ecs(ShardEntityRecord& rec) {
    if (!rec.ecs_entity.is_valid() || !world_.is_alive(rec.ecs_entity)) {
        rec.ecs_entity = world_.create_entity();
        ecs::TransformComponent tf{};
        tf.position = rec.position;
        tf.rotation = rec.rotation;
        tf.world_matrix = Mat4::trs(Vec3(rec.position), rec.rotation, Vec3(1.0f, 1.0f, 1.0f));
        tf.dirty = false;
        world_.add_component<ecs::TransformComponent>(rec.ecs_entity, tf);

        ecs::NetworkIdentityComponent nid{};
        nid.net_id = rec.net_id;
        nid.owner_client_id = rec.owner_client_id;
        nid.interest_radius = rec.interest_radius;
        nid.authority = static_cast<uint8_t>(zone_.shard_id & 0xFFu);
        nid.replicated = true;
        nid.dirty_mask = rec.dirty_mask;
        world_.add_component<ecs::NetworkIdentityComponent>(rec.ecs_entity, nid);
    } else {
        if (auto* tf = world_.get<ecs::TransformComponent>(rec.ecs_entity)) {
            tf->position = rec.position;
            tf->rotation = rec.rotation;
            tf->world_matrix = Mat4::trs(Vec3(rec.position), rec.rotation, Vec3(1.0f, 1.0f, 1.0f));
            tf->dirty = false;
        }
        if (auto* nid = world_.get<ecs::NetworkIdentityComponent>(rec.ecs_entity)) {
            nid->owner_client_id = rec.owner_client_id;
            nid->authority = static_cast<uint8_t>(zone_.shard_id & 0xFFu);
            nid->dirty_mask = rec.dirty_mask;
        }
    }
}

Status ServerShard::spawn_authoritative(const ShardEntityRecord& rec) {
    if (authoritative_.size() >= max_entities_ && authoritative_.find(rec.net_id) == authoritative_.end()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ServerShard entity capacity reached"));
    }
    ShardEntityRecord stored = rec;
    stored.shard_id = zone_.shard_id;
    stored.ecs_entity = ecs::Entity::null();
    sync_entity_to_ecs(stored);
    authoritative_[stored.net_id] = stored;
    ghosts_.erase(stored.net_id);
    return {};
}

bool ServerShard::remove_authoritative(uint32_t net_id) {
    auto it = authoritative_.find(net_id);
    if (it == authoritative_.end()) {
        return false;
    }
    if (it->second.ecs_entity.is_valid() && world_.is_alive(it->second.ecs_entity)) {
        world_.destroy_entity(it->second.ecs_entity);
    }
    authoritative_.erase(it);
    return true;
}

ShardEntityRecord* ServerShard::find_authoritative(uint32_t net_id) noexcept {
    auto it = authoritative_.find(net_id);
    return (it != authoritative_.end()) ? &it->second : nullptr;
}

const ShardEntityRecord* ServerShard::find_authoritative(uint32_t net_id) const noexcept {
    auto it = authoritative_.find(net_id);
    return (it != authoritative_.end()) ? &it->second : nullptr;
}

void ServerShard::upsert_ghost(const GhostEntityRecord& ghost) {
    if (authoritative_.find(ghost.net_id) != authoritative_.end()) {
        return; // Never shadow an authoritative entity with a ghost
    }
    GhostEntityRecord g = ghost;
    g.read_only = true;
    ghosts_[g.net_id] = g;
}

void ServerShard::remove_ghost(uint32_t net_id) {
    ghosts_.erase(net_id);
}

const GhostEntityRecord* ServerShard::find_ghost(uint32_t net_id) const noexcept {
    auto it = ghosts_.find(net_id);
    return (it != ghosts_.end()) ? &it->second : nullptr;
}

Status ServerShard::handle_handoff_prepare(const HandoffPreparePayload& req,
                                           HandoffPreparePayload& out_ack) {
    out_ack = req;
    if (req.target_shard_id != zone_.shard_id) {
        out_ack.accepted = 0;
        return std::unexpected(make_error(ErrorCode::NetworkError, "HandoffPrepare target shard mismatch"));
    }
    if (authoritative_.size() + staged_handoffs_.size() >= max_entities_) {
        out_ack.accepted = 0;
        return std::unexpected(make_error(ErrorCode::NetworkError, "Target shard at entity capacity"));
    }
    HandoffStatePayload placeholder{};
    placeholder.handoff_id = req.handoff_id;
    placeholder.net_id = req.net_id;
    placeholder.source_shard_id = req.source_shard_id;
    placeholder.target_shard_id = req.target_shard_id;
    placeholder.transfer_tick = req.transfer_tick;
    placeholder.owner_client_id = req.owner_client_id;
    staged_handoffs_[req.handoff_id] = placeholder;
    out_ack.accepted = 1;
    return {};
}

Status ServerShard::handle_handoff_state(const HandoffStatePayload& state) {
    auto it = staged_handoffs_.find(state.handoff_id);
    if (it == staged_handoffs_.end()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "HandoffState received for unprepared handoff_id"));
    }
    if (state.target_shard_id != zone_.shard_id || state.net_id != it->second.net_id) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "HandoffState target or net_id mismatch"));
    }
    it->second = state;
    return {};
}

Status ServerShard::handle_handoff_commit_target(const HandoffCommitPayload& commit) {
    auto it = staged_handoffs_.find(commit.handoff_id);
    if (it == staged_handoffs_.end()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "HandoffCommit for unknown handoff_id"));
    }
    if (commit.committed == 0u) {
        staged_handoffs_.erase(it);
        return {};
    }

    const HandoffStatePayload st = it->second;
    staged_handoffs_.erase(it);

    ShardEntityRecord rec{};
    rec.net_id = st.net_id;
    rec.owner_client_id = st.owner_client_id;
    rec.shard_id = zone_.shard_id;
    rec.position = st.position;
    rec.rotation = st.rotation;
    rec.velocity = st.velocity;
    rec.angular_velocity = st.angular_velocity;
    rec.last_input_seq = st.last_input_seq;
    rec.flags = st.flags;
    rec.dirty_mask = st.dirty_mask;
    rec.custom_state = st.custom_state;
    rec.interest_radius = st.interest_radius;
    rec.last_simulated_tick = st.last_simulated_tick;
    rec.sim_tick_count = st.sim_tick_count;
    rec.handoff_in_progress = false;
    rec.active_handoff_id = 0;
    return spawn_authoritative(rec);
}

Status ServerShard::handle_handoff_commit_source(const HandoffCommitPayload& commit,
                                                 bool retain_as_ghost) {
    auto it = authoritative_.find(commit.net_id);
    if (it == authoritative_.end()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Source shard missing entity during HandoffCommit"));
    }
    if (commit.committed == 0u) {
        it->second.handoff_in_progress = false;
        it->second.active_handoff_id = 0;
        return {};
    }

    GhostEntityRecord ghost{};
    ghost.net_id = it->second.net_id;
    ghost.authoritative_shard_id = commit.target_shard_id;
    ghost.owner_client_id = it->second.owner_client_id;
    ghost.position = it->second.position;
    ghost.rotation = it->second.rotation;
    ghost.velocity = it->second.velocity;
    ghost.last_synced_tick = commit.commit_tick;
    ghost.read_only = true;

    if (it->second.ecs_entity.is_valid() && world_.is_alive(it->second.ecs_entity)) {
        world_.destroy_entity(it->second.ecs_entity);
    }
    authoritative_.erase(it);

    if (retain_as_ghost) {
        ghosts_[ghost.net_id] = ghost;
    }
    return {};
}

void ServerShard::simulate_tick(uint32_t world_tick, float dt_sec) {
    for (auto& kv : authoritative_) {
        ShardEntityRecord& rec = kv.second;
        if (rec.last_simulated_tick == world_tick) {
            ++duplicate_tick_errors_;
            continue;
        }
        if (rec.last_simulated_tick != 0u && world_tick > rec.last_simulated_tick + 1u) {
            dropped_tick_errors_ += static_cast<uint64_t>(world_tick - rec.last_simulated_tick - 1u);
        }

        rec.position.x += rec.velocity.x * dt_sec;
        rec.position.y += rec.velocity.y * dt_sec;
        rec.position.z += rec.velocity.z * dt_sec;

        const float ang_mag = std::sqrt(rec.angular_velocity.x * rec.angular_velocity.x +
                                        rec.angular_velocity.y * rec.angular_velocity.y +
                                        rec.angular_velocity.z * rec.angular_velocity.z);
        if (ang_mag > 1e-6f) {
            const Vec3 axis(rec.angular_velocity.x / ang_mag,
                            rec.angular_velocity.y / ang_mag,
                            rec.angular_velocity.z / ang_mag);
            const Quat dq = Quat::from_axis_angle(axis, ang_mag * dt_sec);
            rec.rotation = (dq * rec.rotation).normalized();
        }

        rec.last_simulated_tick = world_tick;
        ++rec.sim_tick_count;
        ++total_sim_entity_ticks_;
        sync_entity_to_ecs(rec);
    }
}

void ServerShard::collect_authoritative_states(NetworkVector<ScalableEntityState>& out) const {
    for (const auto& kv : authoritative_) {
        const ShardEntityRecord& r = kv.second;
        ScalableEntityState st{};
        st.net_id = r.net_id;
        st.owner_client_id = r.owner_client_id;
        st.shard_id = zone_.shard_id;
        st.position = r.position;
        st.rotation = r.rotation;
        st.velocity = r.velocity;
        st.flags = r.flags;
        st.custom_state = r.custom_state;
        st.interest_radius = r.interest_radius;
        st.base_priority = (r.owner_client_id != 0u) ? 2.0f : 1.0f;
        st.dirty_groups = ComponentGroupMask::kAll;
        out.push_back(st);
    }
}

void ServerShard::collect_authoritative_records(std::vector<ShardEntityRecord>& out) const {
    out.reserve(out.size() + authoritative_.size());
    for (const auto& kv : authoritative_) {
        out.push_back(kv.second);
    }
}

// --- ShardCoordinator ---

ShardCoordinator::ShardCoordinator(const ShardCoordinatorConfig& cfg) {
    init(cfg);
}

ShardCoordinator::~ShardCoordinator() {
    clear();
}

void ShardCoordinator::init(const ShardCoordinatorConfig& cfg) {
    clear();
    config_ = cfg;
    grid_.configure(cfg.world_min, cfg.world_max, cfg.cols, cfg.rows, cfg.ghost_border);

    const uint32_t count = grid_.shard_count();
    shards_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const ShardZone* z = grid_.zone(i);
        const uint16_t port = static_cast<uint16_t>(cfg.base_shard_port + i);
        shards_.push_back(std::make_unique<ServerShard>(
            *z, NetAddress::loopback_v4(port), cfg.max_entities_per_shard));
    }
}

void ShardCoordinator::clear() noexcept {
    for (auto& s : shards_) {
        if (s) {
            s->clear();
        }
    }
    shards_.clear();
    grid_.clear();
    entity_to_shard_.clear();
    pending_redirects_.clear();
    pending_redirects_.shrink_to_fit();
    handoff_history_.clear();
    handoff_history_.shrink_to_fit();
    next_handoff_id_ = 1;
    handoffs_started_ = 0;
    handoffs_completed_ = 0;
    handoffs_aborted_ = 0;
    client_redirects_emitted_ = 0;
}

ServerShard* ShardCoordinator::shard(uint32_t shard_id) noexcept {
    return (shard_id < shards_.size()) ? shards_[shard_id].get() : nullptr;
}

const ServerShard* ShardCoordinator::shard(uint32_t shard_id) const noexcept {
    return (shard_id < shards_.size()) ? shards_[shard_id].get() : nullptr;
}

Result<uint32_t> ShardCoordinator::spawn_entity(const ShardEntityRecord& rec) {
    if (shards_.empty()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ShardCoordinator not initialized"));
    }
    const uint32_t sid = grid_.shard_for_position(rec.position);
    if (sid == kInvalidShardId || sid >= shards_.size()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Unable to assign shard for position"));
    }
    // Remove if already present elsewhere
    if (auto it = entity_to_shard_.find(rec.net_id); it != entity_to_shard_.end()) {
        if (it->second < shards_.size()) {
            (void)shards_[it->second]->remove_authoritative(rec.net_id);
        }
    }
    if (auto st = shards_[sid]->spawn_authoritative(rec); !st) {
        return std::unexpected(st.error());
    }
    entity_to_shard_[rec.net_id] = sid;
    return sid;
}

bool ShardCoordinator::remove_entity(uint32_t net_id) {
    auto it = entity_to_shard_.find(net_id);
    if (it == entity_to_shard_.end()) {
        return false;
    }
    const uint32_t sid = it->second;
    entity_to_shard_.erase(it);
    for (auto& s : shards_) {
        s->remove_ghost(net_id);
    }
    return (sid < shards_.size()) && shards_[sid]->remove_authoritative(net_id);
}

uint32_t ShardCoordinator::authoritative_shard_of(uint32_t net_id) const noexcept {
    auto it = entity_to_shard_.find(net_id);
    return (it != entity_to_shard_.end()) ? it->second : kInvalidShardId;
}

ShardEntityRecord* ShardCoordinator::find_authoritative_entity(uint32_t net_id) noexcept {
    const uint32_t sid = authoritative_shard_of(net_id);
    if (sid == kInvalidShardId || sid >= shards_.size()) {
        return nullptr;
    }
    return shards_[sid]->find_authoritative(net_id);
}

const ShardEntityRecord* ShardCoordinator::find_authoritative_entity(uint32_t net_id) const noexcept {
    const uint32_t sid = authoritative_shard_of(net_id);
    if (sid == kInvalidShardId || sid >= shards_.size()) {
        return nullptr;
    }
    return shards_[sid]->find_authoritative(net_id);
}

bool ShardCoordinator::apply_entity_input(uint32_t net_id,
                                          uint16_t input_seq,
                                          Float3 velocity,
                                          Float3 angular_velocity) {
    ShardEntityRecord* rec = find_authoritative_entity(net_id);
    if (!rec) {
        return false;
    }
    rec->last_input_seq = input_seq;
    rec->velocity = velocity;
    rec->angular_velocity = angular_velocity;
    return true;
}

void ShardCoordinator::step_tick(uint32_t world_tick, float dt_sec) {
    for (auto& s : shards_) {
        s->simulate_tick(world_tick, dt_sec);
    }
    (void)process_border_handoffs(world_tick);
    sync_ghosts(world_tick);
}

void ShardCoordinator::sync_ghosts(uint32_t world_tick) {
    for (auto& s : shards_) {
        s->clear_ghosts();
    }
    if (shards_.size() <= 1u) {
        return;
    }

    std::vector<uint32_t> neighbor_shards;
    std::vector<ShardEntityRecord> records;
    for (uint32_t sid = 0; sid < static_cast<uint32_t>(shards_.size()); ++sid) {
        records.clear();
        shards_[sid]->collect_authoritative_records(records);
        for (const ShardEntityRecord& r : records) {
            grid_.ghost_shards_for_position(r.position, neighbor_shards);
            for (uint32_t nsid : neighbor_shards) {
                GhostEntityRecord ghost{};
                ghost.net_id = r.net_id;
                ghost.authoritative_shard_id = sid;
                ghost.owner_client_id = r.owner_client_id;
                ghost.position = r.position;
                ghost.rotation = r.rotation;
                ghost.velocity = r.velocity;
                ghost.last_synced_tick = world_tick;
                ghost.read_only = true;
                shards_[nsid]->upsert_ghost(ghost);
            }
        }
    }
}

uint32_t ShardCoordinator::process_border_handoffs(uint32_t world_tick) {
    if (shards_.size() <= 1u) {
        return 0u;
    }

    struct PendingCross {
        uint32_t net_id = 0;
        uint32_t src_shard = 0;
        uint32_t dst_shard = 0;
    };

    std::vector<PendingCross> crossings;
    std::vector<ShardEntityRecord> records;
    const float hyst = std::max(0.0f, config_.handoff_hysteresis);

    for (uint32_t sid = 0; sid < static_cast<uint32_t>(shards_.size()); ++sid) {
        const ShardZone& z = shards_[sid]->zone();
        records.clear();
        shards_[sid]->collect_authoritative_records(records);
        for (const ShardEntityRecord& r : records) {
            const uint32_t desired = grid_.shard_for_position(r.position);
            if (desired == sid || desired == kInvalidShardId) {
                continue;
            }
            const bool past_x = (r.position.x < z.bounds_min.x - hyst) || (r.position.x > z.bounds_max.x + hyst);
            const bool past_z = (r.position.z < z.bounds_min.z - hyst) || (r.position.z > z.bounds_max.z + hyst);
            if (past_x || past_z) {
                crossings.push_back(PendingCross{r.net_id, sid, desired});
            }
        }
    }

    std::sort(crossings.begin(), crossings.end(), [](const PendingCross& a, const PendingCross& b) {
        return a.net_id < b.net_id;
    });

    uint32_t completed = 0;
    for (const PendingCross& c : crossings) {
        if (execute_four_phase_handoff(c.net_id, c.src_shard, c.dst_shard, world_tick)) {
            ++completed;
        }
    }
    return completed;
}

bool ShardCoordinator::execute_four_phase_handoff(uint32_t net_id,
                                                  uint32_t src_shard_id,
                                                  uint32_t dst_shard_id,
                                                  uint32_t world_tick) {
    if (src_shard_id >= shards_.size() || dst_shard_id >= shards_.size() || src_shard_id == dst_shard_id) {
        return false;
    }
    ServerShard* src = shards_[src_shard_id].get();
    ServerShard* dst = shards_[dst_shard_id].get();
    ShardEntityRecord* rec = src->find_authoritative(net_id);
    if (!rec) {
        return false;
    }

    const uint64_t handoff_id = next_handoff_id_++;
    ++handoffs_started_;
    rec->handoff_in_progress = true;
    rec->active_handoff_id = handoff_id;

    HandoffEventRecord audit{};
    audit.handoff_id = handoff_id;
    audit.net_id = net_id;
    audit.owner_client_id = rec->owner_client_id;
    audit.source_shard_id = src_shard_id;
    audit.target_shard_id = dst_shard_id;
    audit.commit_tick = world_tick;
    audit.transferred_velocity = rec->velocity;
    audit.transferred_input_seq = rec->last_input_seq;

    std::array<uint8_t, kMaxPacketPayload> payload_buf{};
    std::array<uint8_t, kMaxDatagramSize> dg_buf{};
    size_t dg_len = 0;

    auto abort_handoff = [&](bool cleanup_target_staged) {
        if (cleanup_target_staged) {
            HandoffCommitPayload abort_commit{};
            abort_commit.handoff_id = handoff_id;
            abort_commit.net_id = net_id;
            abort_commit.source_shard_id = src_shard_id;
            abort_commit.target_shard_id = dst_shard_id;
            abort_commit.commit_tick = world_tick;
            abort_commit.committed = 0u;
            (void)dst->handle_handoff_commit_target(abort_commit);
        }
        ++handoffs_aborted_;
        rec->handoff_in_progress = false;
        rec->active_handoff_id = 0;
        audit.final_phase = HandoffPhase::Aborted;
        handoff_history_.push_back(audit);
    };

    // Phase 1: HandoffPrepare (wire-encoded & decoded)
    HandoffPreparePayload prep{};
    prep.handoff_id = handoff_id;
    prep.net_id = net_id;
    prep.source_shard_id = src_shard_id;
    prep.target_shard_id = dst_shard_id;
    prep.transfer_tick = world_tick;
    prep.owner_client_id = rec->owner_client_id;
    prep.accepted = 0;

    {
        SpanWriter sw(payload_buf);
        if (!write_handoff_prepare(sw, prep)) {
            abort_handoff(false);
            return false;
        }
        PacketHeader ph{};
        ph.type = PacketType::HandoffPrepare;
        ph.sequence = static_cast<uint16_t>(handoff_id & 0xFFFFu);
        if (!encode_packet(ph, sw.written(), dg_buf, dg_len)) {
            abort_handoff(false);
            return false;
        }
        PacketHeader rx_hdr{};
        std::span<const uint8_t> rx_pl;
        if (!decode_packet(std::span<const uint8_t>(dg_buf.data(), dg_len), rx_hdr, rx_pl) ||
            rx_hdr.type != PacketType::HandoffPrepare) {
            abort_handoff(false);
            return false;
        }
        ByteReader br(rx_pl);
        HandoffPreparePayload rx_prep{};
        HandoffPreparePayload ack_prep{};
        if (!read_handoff_prepare(br, rx_prep) || !dst->handle_handoff_prepare(rx_prep, ack_prep) || ack_prep.accepted == 0u) {
            abort_handoff(false);
            return false;
        }
        audit.prepare_wire_verified = true;
    }

    // Phase 2: StateTransfer (HandoffState wire-encoded & decoded)
    HandoffStatePayload state{};
    state.handoff_id = handoff_id;
    state.net_id = rec->net_id;
    state.source_shard_id = src_shard_id;
    state.target_shard_id = dst_shard_id;
    state.transfer_tick = world_tick;
    state.last_simulated_tick = rec->last_simulated_tick;
    state.sim_tick_count = rec->sim_tick_count;
    state.owner_client_id = rec->owner_client_id;
    state.last_input_seq = rec->last_input_seq;
    state.flags = rec->flags;
    state.dirty_mask = rec->dirty_mask;
    state.interest_radius = rec->interest_radius;
    state.position = rec->position;
    state.rotation = rec->rotation;
    state.velocity = rec->velocity;
    state.angular_velocity = rec->angular_velocity;
    state.custom_state = rec->custom_state;

    {
        SpanWriter sw(payload_buf);
        if (!write_handoff_state(sw, state)) {
            abort_handoff(true);
            return false;
        }
        PacketHeader ph{};
        ph.type = PacketType::HandoffState;
        ph.sequence = static_cast<uint16_t>((handoff_id + 1u) & 0xFFFFu);
        if (!encode_packet(ph, sw.written(), dg_buf, dg_len)) {
            abort_handoff(true);
            return false;
        }
        PacketHeader rx_hdr{};
        std::span<const uint8_t> rx_pl;
        if (!decode_packet(std::span<const uint8_t>(dg_buf.data(), dg_len), rx_hdr, rx_pl) ||
            rx_hdr.type != PacketType::HandoffState) {
            abort_handoff(true);
            return false;
        }
        ByteReader br(rx_pl);
        HandoffStatePayload rx_state{};
        if (!read_handoff_state(br, rx_state) || !dst->handle_handoff_state(rx_state)) {
            abort_handoff(true);
            return false;
        }
        audit.state_wire_verified = true;
    }

    // Phase 3: OwnershipCommit (HandoffCommit atomic authority transfer)
    HandoffCommitPayload commit{};
    commit.handoff_id = handoff_id;
    commit.net_id = net_id;
    commit.source_shard_id = src_shard_id;
    commit.target_shard_id = dst_shard_id;
    commit.commit_tick = world_tick;
    commit.committed = 1u;

    {
        SpanWriter sw(payload_buf);
        if (!write_handoff_commit(sw, commit)) {
            abort_handoff(true);
            return false;
        }
        PacketHeader ph{};
        ph.type = PacketType::HandoffCommit;
        ph.sequence = static_cast<uint16_t>((handoff_id + 2u) & 0xFFFFu);
        if (!encode_packet(ph, sw.written(), dg_buf, dg_len)) {
            abort_handoff(true);
            return false;
        }
        PacketHeader rx_hdr{};
        std::span<const uint8_t> rx_pl;
        if (!decode_packet(std::span<const uint8_t>(dg_buf.data(), dg_len), rx_hdr, rx_pl) ||
            rx_hdr.type != PacketType::HandoffCommit) {
            abort_handoff(true);
            return false;
        }
        ByteReader br(rx_pl);
        HandoffCommitPayload rx_commit{};
        if (!read_handoff_commit(br, rx_commit)) {
            abort_handoff(true);
            return false;
        }
        if (!dst->handle_handoff_commit_target(rx_commit)) {
            abort_handoff(true);
            return false;
        }
        const bool keep_ghost = grid_.is_inside_ghost_zone(src_shard_id, state.position);
        (void)src->handle_handoff_commit_source(rx_commit, keep_ghost);
        entity_to_shard_[net_id] = dst_shard_id;
        audit.commit_wire_verified = true;
    }

    // Phase 4: ClientRedirect (wire-encoded & queued for owning client)
    ClientRedirectPayload redir{};
    redir.handoff_id = handoff_id;
    redir.client_id = state.owner_client_id;
    redir.net_id = net_id;
    redir.from_shard_id = src_shard_id;
    redir.to_shard_id = dst_shard_id;
    set_redirect_payload_address(redir, dst->address());
    redir.effective_tick = world_tick + 1u;
    redir.session_nonce = (handoff_id << 16u) ^ static_cast<uint64_t>(net_id);

    {
        SpanWriter sw(payload_buf);
        if (write_client_redirect(sw, redir).has_value()) {
            PacketHeader ph{};
            ph.type = PacketType::ClientRedirect;
            ph.sequence = static_cast<uint16_t>((handoff_id + 3u) & 0xFFFFu);
            if (encode_packet(ph, sw.written(), dg_buf, dg_len).has_value()) {
                PacketHeader rx_hdr{};
                std::span<const uint8_t> rx_pl;
                ClientRedirectPayload rx_redir{};
                if (decode_packet(std::span<const uint8_t>(dg_buf.data(), dg_len), rx_hdr, rx_pl).has_value() &&
                    rx_hdr.type == PacketType::ClientRedirect) {
                    ByteReader br(rx_pl);
                    if (read_client_redirect(br, rx_redir).has_value()) {
                        pending_redirects_.push_back(rx_redir);
                        ++client_redirects_emitted_;
                        audit.redirect_wire_verified = true;
                    }
                }
            }
        }
    }

    audit.final_phase = HandoffPhase::Completed;
    handoff_history_.push_back(audit);
    ++handoffs_completed_;
    return true;
}

void ShardCoordinator::collect_all_entities(NetworkVector<ScalableEntityState>& out) const {
    out.clear();
    out.reserve(entity_to_shard_.size());
    for (const auto& s : shards_) {
        s->collect_authoritative_states(out);
    }
}

void ShardCoordinator::drain_client_redirects(std::vector<ClientRedirectPayload>& out) {
    out.insert(out.end(), pending_redirects_.begin(), pending_redirects_.end());
    pending_redirects_.clear();
}

uint32_t ShardCoordinator::total_ghost_count() const noexcept {
    uint32_t total = 0;
    for (const auto& s : shards_) {
        total += static_cast<uint32_t>(s->ghost_count());
    }
    return total;
}

uint32_t ShardCoordinator::total_authoritative_count() const noexcept {
    uint32_t total = 0;
    for (const auto& s : shards_) {
        total += static_cast<uint32_t>(s->authoritative_count());
    }
    return total;
}

uint64_t ShardCoordinator::total_duplicate_tick_errors() const noexcept {
    uint64_t total = 0;
    for (const auto& s : shards_) {
        total += s->duplicate_tick_errors();
    }
    return total;
}

uint64_t ShardCoordinator::total_dropped_tick_errors() const noexcept {
    uint64_t total = 0;
    for (const auto& s : shards_) {
        total += s->dropped_tick_errors();
    }
    return total;
}

} // namespace stratum::network
