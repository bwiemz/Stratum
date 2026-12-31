#include "stratum/network/replication.hpp"

#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_set>

namespace stratum::network {

namespace {

constexpr uint32_t kResyncRequestMagic = 0x5253594Eu; // "RSYN"

bool is_seq_acked(uint16_t seq, uint16_t ack, uint32_t ack_bits) noexcept {
    if (seq == ack) {
        return true;
    }
    const int32_t d = seq_diff(ack, seq);
    if (d >= 1 && d <= 32) {
        return (ack_bits & (1u << static_cast<uint32_t>(d - 1))) != 0u;
    }
    return false;
}

NetEntityState interpolate_state(const NetEntityState& a, const NetEntityState& b, float alpha) noexcept {
    NetEntityState out = b;
    out.position = Float3{
        a.position.x + (b.position.x - a.position.x) * alpha,
        a.position.y + (b.position.y - a.position.y) * alpha,
        a.position.z + (b.position.z - a.position.z) * alpha
    };
    out.rotation = Quat::slerp(a.rotation, b.rotation, alpha);
    out.velocity = Float3{
        a.velocity.x + (b.velocity.x - a.velocity.x) * alpha,
        a.velocity.y + (b.velocity.y - a.velocity.y) * alpha,
        a.velocity.z + (b.velocity.z - a.velocity.z) * alpha
    };
    return out;
}

Status send_encoded_packet(ITransport& transport,
                           const NetAddress& dst,
                           const PacketHeader& hdr,
                           std::span<const uint8_t> payload) {
    std::array<uint8_t, kMaxDatagramSize> buf{};
    size_t len = 0;
    if (auto st = encode_packet(hdr, payload, buf, len); !st) {
        return st;
    }
    return transport.send(dst, std::span<const uint8_t>(buf.data(), len));
}

} // namespace

// --- Input / Snapshot Wire Serialization ---

Status write_input_cmd(SpanWriter& w, const ClientInputCmd& cmd) noexcept {
    if (!w.write_u16_le(cmd.input_seq) ||
        !w.write_u32_le(cmd.client_tick) ||
        !w.write_f32_le(cmd.move_x) ||
        !w.write_f32_le(cmd.move_y) ||
        !w.write_f32_le(cmd.move_z) ||
        !w.write_u32_le(cmd.action_bits) ||
        !w.write_f32_le(cmd.dt) ||
        !w.write_u8(cmd.has_view_pos ? 1u : 0u)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for ClientInputCmd"));
    }
    if (cmd.has_view_pos) {
        if (!w.write_f32_le(cmd.view_pos.x) ||
            !w.write_f32_le(cmd.view_pos.y) ||
            !w.write_f32_le(cmd.view_pos.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for ClientInputCmd view_pos"));
        }
    }
    return {};
}

Status read_input_cmd(ByteReader& r, ClientInputCmd& out) noexcept {
    uint8_t has_view = 0;
    if (!r.read_u16_le(out.input_seq) ||
        !r.read_u32_le(out.client_tick) ||
        !r.read_f32_le(out.move_x) ||
        !r.read_f32_le(out.move_y) ||
        !r.read_f32_le(out.move_z) ||
        !r.read_u32_le(out.action_bits) ||
        !r.read_f32_le(out.dt) ||
        !r.read_u8(has_view)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated ClientInputCmd"));
    }
    if (!std::isfinite(out.move_x) || !std::isfinite(out.move_y) || !std::isfinite(out.move_z) ||
        !std::isfinite(out.dt) || out.dt < 0.0f || out.dt > 1.0f) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite or out-of-range float in ClientInputCmd"));
    }
    out.has_view_pos = (has_view != 0u);
    if (out.has_view_pos) {
        if (!r.read_f32_le(out.view_pos.x) ||
            !r.read_f32_le(out.view_pos.y) ||
            !r.read_f32_le(out.view_pos.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated ClientInputCmd view_pos"));
        }
        if (!std::isfinite(out.view_pos.x) || !std::isfinite(out.view_pos.y) || !std::isfinite(out.view_pos.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite view_pos in ClientInputCmd"));
        }
    }
    return {};
}

Status write_snapshot_header(SpanWriter& w, const SnapshotHeader& hdr) noexcept {
    if (!w.write_u32_le(hdr.server_tick) ||
        !w.write_u32_le(hdr.baseline_tick) ||
        !w.write_u16_le(hdr.ack_input_seq) ||
        !w.write_u16_le(hdr.entity_count) ||
        !w.write_u16_le(hdr.removed_count)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for SnapshotHeader"));
    }
    return {};
}

Status read_snapshot_header(ByteReader& r, SnapshotHeader& out) noexcept {
    if (!r.read_u32_le(out.server_tick) ||
        !r.read_u32_le(out.baseline_tick) ||
        !r.read_u16_le(out.ack_input_seq) ||
        !r.read_u16_le(out.entity_count) ||
        !r.read_u16_le(out.removed_count)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated SnapshotHeader"));
    }
    return {};
}

// --- SnapshotInterpolator ---

SnapshotInterpolator::SnapshotInterpolator(double jitter_buffer_sec) noexcept
    : jitter_buffer_sec_(std::max(0.0, jitter_buffer_sec)) {}

void SnapshotInterpolator::push_snapshot(uint32_t server_tick,
                                         double server_time_sec,
                                         std::span<const NetEntityState> states,
                                         std::span<const uint32_t> removed_ids) {
    if (!snapshots_.empty() && server_tick <= snapshots_.back().server_tick) {
        return;
    }
    BufferedSnapshot snap;
    snap.server_tick = server_tick;
    snap.time_sec = server_time_sec;
    snap.states.assign(states.begin(), states.end());
    snap.removed_ids.assign(removed_ids.begin(), removed_ids.end());

    if (snapshots_.size() >= kMaxBufferedSnapshots) {
        snapshots_.erase(snapshots_.begin());
    }
    snapshots_.push_back(std::move(snap));
}

void SnapshotInterpolator::sample(double render_time_sec,
                                  std::vector<NetEntityState>& out_states,
                                  std::vector<uint32_t>* out_removed) const {
    out_states.clear();
    if (out_removed) {
        out_removed->clear();
    }
    if (snapshots_.empty()) {
        return;
    }

    const double target_time = render_time_sec - jitter_buffer_sec_;
    if (target_time <= snapshots_.front().time_sec || snapshots_.size() == 1) {
        const auto& s = snapshots_.front();
        out_states.assign(s.states.begin(), s.states.end());
        if (out_removed) {
            out_removed->assign(s.removed_ids.begin(), s.removed_ids.end());
        }
        return;
    }

    if (target_time >= snapshots_.back().time_sec) {
        const auto& s = snapshots_.back();
        out_states.assign(s.states.begin(), s.states.end());
        if (out_removed) {
            out_removed->assign(s.removed_ids.begin(), s.removed_ids.end());
        }
        return;
    }

    size_t idx1 = 1;
    while (idx1 < snapshots_.size() && snapshots_[idx1].time_sec < target_time) {
        ++idx1;
    }
    const BufferedSnapshot& s0 = snapshots_[idx1 - 1];
    const BufferedSnapshot& s1 = snapshots_[idx1];
    const double span = s1.time_sec - s0.time_sec;
    const float alpha = (span > 1e-9)
                            ? static_cast<float>(std::clamp((target_time - s0.time_sec) / span, 0.0, 1.0))
                            : 1.0f;

    out_states.reserve(s1.states.size());
    for (const NetEntityState& b : s1.states) {
        const NetEntityState* match_a = nullptr;
        for (const NetEntityState& a : s0.states) {
            if (a.net_id == b.net_id) {
                match_a = &a;
                break;
            }
        }
        if (match_a) {
            out_states.push_back(interpolate_state(*match_a, b, alpha));
        } else {
            out_states.push_back(b);
        }
    }
    if (out_removed) {
        out_removed->assign(s1.removed_ids.begin(), s1.removed_ids.end());
    }
}

void SnapshotInterpolator::clear() noexcept {
    snapshots_.clear();
    snapshots_.shrink_to_fit();
}

void SnapshotInterpolator::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (BufferedSnapshot& snap : snapshots_) {
        for (NetEntityState& st : snap.states) {
            st.position.x += local_shift.x;
            st.position.y += local_shift.y;
            st.position.z += local_shift.z;
        }
    }
}

uint32_t SnapshotInterpolator::latest_tick() const noexcept {
    return snapshots_.empty() ? 0u : snapshots_.back().server_tick;
}

// --- ReplicationServer ---

ReplicationServer::~ReplicationServer() {
    clear();
}

void ReplicationServer::clear() noexcept {
    clients_.clear();
    addr_to_client_.clear();
    interest_.clear();
    server_tick_ = 0;
    next_client_id_ = 1;
    last_snapshot_bytes_sent_ = 0;
    last_snapshot_entities_sent_ = 0;
    resync_requests_handled_ = 0;
}

bool ReplicationServer::has_client(uint32_t client_id) const noexcept {
    return clients_.find(client_id) != clients_.end();
}

std::optional<ClientInputCmd> ReplicationServer::last_input(uint32_t client_id) const noexcept {
    auto it = clients_.find(client_id);
    if (it == clients_.end() || !it->second.has_input_seq) {
        return std::nullopt;
    }
    return it->second.last_input;
}

void ReplicationServer::set_client_view(uint32_t client_id, Float3 view_pos, float view_radius) {
    auto it = clients_.find(client_id);
    if (it != clients_.end()) {
        it->second.view_position = view_pos;
        it->second.view_radius = std::max(0.0f, view_radius);
    }
}

void ReplicationServer::drain_inputs(uint32_t client_id, std::vector<ClientInputCmd>& out) {
    out.clear();
    auto it = clients_.find(client_id);
    if (it == clients_.end()) {
        return;
    }
    out.assign(it->second.received_inputs.begin(), it->second.received_inputs.end());
    it->second.received_inputs.clear();
}

void ReplicationServer::remove_client(uint32_t client_id) noexcept {
    auto it = clients_.find(client_id);
    if (it == clients_.end()) {
        return;
    }
    addr_to_client_.erase(it->second.address);
    clients_.erase(it);
}

void ReplicationServer::flush_reliable(ClientSession& client, double now_sec, ITransport& transport) {
    client.reliable_tx.collect_due(
        now_sec,
        config_.rtt_resend_sec,
        [&](const ReliableEntry& entry, uint16_t tx_seq) {
            PacketHeader hdr;
            hdr.type = entry.packet_type;
            hdr.sequence = tx_seq;
            hdr.ack = client.ack_rx.ack();
            hdr.ack_bits = client.ack_rx.ack_bits();
            (void)send_encoded_packet(transport, client.address, hdr, entry.payload);
        });
}

void ReplicationServer::process_ack_for_snapshots(ClientSession& client,
                                                  uint16_t ack,
                                                  uint32_t ack_bits) {
    uint32_t newest_acked_tick = client.acked_tick;
    size_t newest_idx = client.sent_snapshots.size();
    for (size_t i = 0; i < client.sent_snapshots.size(); ++i) {
        const auto& rec = client.sent_snapshots[i];
        if (is_seq_acked(rec.packet_seq, ack, ack_bits)) {
            if (rec.server_tick > newest_acked_tick) {
                newest_acked_tick = rec.server_tick;
                newest_idx = i;
            }
        }
    }

    if (newest_idx < client.sent_snapshots.size()) {
        const auto& acked_rec = client.sent_snapshots[newest_idx];
        client.acked_tick = newest_acked_tick;
        client.acked_states.clear();
        for (const NetEntityState& s : acked_rec.full_view) {
            client.acked_states.insert_or_assign(s.net_id, s);
        }
        client.acked_world_coords = acked_rec.full_world_coords;
        if (client.force_full_resync && newest_acked_tick >= client.resync_min_tick) {
            client.force_full_resync = false;
        }
    }
}

Status ReplicationServer::send_reliable(uint32_t client_id,
                                        std::span<const uint8_t> payload,
                                        double now_sec,
                                        ITransport& transport) {
    auto it = clients_.find(client_id);
    if (it == clients_.end()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Client not connected"));
    }
    auto seq_res = it->second.reliable_tx.enqueue(PacketType::Reliable, payload, now_sec);
    if (!seq_res) {
        return std::unexpected(seq_res.error());
    }
    flush_reliable(it->second, now_sec, transport);
    return {};
}

void ReplicationServer::receive_packets(double now_sec, ITransport& transport) {
    std::array<uint8_t, 2048> rx_buf{};
    NetAddress src{};

    while (true) {
        auto recv_res = transport.recv(src, rx_buf);
        if (!recv_res || *recv_res == 0) {
            break;
        }

        PacketHeader hdr{};
        std::span<const uint8_t> payload;
        if (!decode_packet(std::span<const uint8_t>(rx_buf.data(), *recv_res), hdr, payload)) {
            continue;
        }

        if (hdr.type == PacketType::Connect) {
            Float3 init_pos{0.0f, 0.0f, 0.0f};
            float init_radius = config_.default_view_radius;
            if (payload.size() >= 20) {
                ByteReader r(payload);
                uint32_t nonce = 0;
                float raw_radius = init_radius;
                Float3 raw_pos = init_pos;
                (void)r.read_u32_le(nonce);
                (void)r.read_f32_le(raw_radius);
                (void)r.read_f32_le(raw_pos.x);
                (void)r.read_f32_le(raw_pos.y);
                (void)r.read_f32_le(raw_pos.z);
                if (std::isfinite(raw_radius) && raw_radius >= 0.0f) {
                    init_radius = raw_radius;
                }
                if (std::isfinite(raw_pos.x) && std::isfinite(raw_pos.y) && std::isfinite(raw_pos.z)) {
                    init_pos = raw_pos;
                }
            }

            auto existing_it = addr_to_client_.find(src);
            if (existing_it == addr_to_client_.end()) {
                const uint32_t cid = next_client_id_++;
                ClientSession session;
                session.client_id = cid;
                session.address = src;
                session.view_position = init_pos;
                session.view_radius = std::max(0.0f, init_radius);
                session.last_heard_sec = now_sec;
                (void)session.ack_rx.record_received(hdr.sequence);

                std::array<uint8_t, 8> accept_payload{};
                SpanWriter w(accept_payload);
                (void)w.write_u32_le(cid);
                (void)w.write_u32_le(server_tick_);
                (void)session.reliable_tx.enqueue(PacketType::Accept, accept_payload, now_sec);

                auto [ins_it, inserted] = clients_.emplace(cid, std::move(session));
                addr_to_client_.emplace(src, cid);
                if (inserted) {
                    flush_reliable(ins_it->second, now_sec, transport);
                }
            } else {
                auto cit = clients_.find(existing_it->second);
                if (cit != clients_.end()) {
                    cit->second.last_heard_sec = now_sec;
                    (void)cit->second.ack_rx.record_received(hdr.sequence);
                    cit->second.reliable_tx.on_ack(hdr.ack, hdr.ack_bits);
                    flush_reliable(cit->second, now_sec, transport);
                }
            }
            continue;
        }

        auto addr_it = addr_to_client_.find(src);
        if (addr_it == addr_to_client_.end()) {
            continue;
        }
        auto cit = clients_.find(addr_it->second);
        if (cit == clients_.end()) {
            continue;
        }

        ClientSession& client = cit->second;
        client.last_heard_sec = now_sec;
        (void)client.ack_rx.record_received(hdr.sequence);
        client.reliable_tx.on_ack(hdr.ack, hdr.ack_bits);
        process_ack_for_snapshots(client, hdr.ack, hdr.ack_bits);

        if (hdr.type == PacketType::Disconnect) {
            remove_client(client.client_id);
            continue;
        }

        if (hdr.type == PacketType::Heartbeat && payload.size() >= 12u) {
            ByteReader r(payload);
            uint32_t magic = 0;
            uint32_t client_last_tick = 0;
            uint32_t missing_baseline = 0;
            if (r.read_u32_le(magic) &&
                r.read_u32_le(client_last_tick) &&
                r.read_u32_le(missing_baseline) &&
                magic == kResyncRequestMagic) {
                (void)client_last_tick;
                (void)missing_baseline;
                client.acked_tick = 0;
                client.acked_states.clear();
                client.sent_snapshots.clear();
                client.force_full_resync = true;
                client.resync_min_tick = server_tick_ + 1u;
                ++resync_requests_handled_;
            }
            continue;
        }

        if (hdr.type == PacketType::Input) {
            ByteReader r(payload);
            while (r.remaining() > 0u) {
                ClientInputCmd cmd{};
                if (!read_input_cmd(r, cmd)) {
                    break;
                }
                if (!client.has_input_seq || seq_greater_than(cmd.input_seq, client.last_input_seq)) {
                    client.last_input_seq = cmd.input_seq;
                    client.last_input = cmd;
                    client.has_input_seq = true;
                    client.input_ack_dirty = true;
                    if (client.received_inputs.size() >= 64u) {
                        client.received_inputs.erase(client.received_inputs.begin());
                    }
                    client.received_inputs.push_back(cmd);
                    if (cmd.has_view_pos) {
                        client.view_position = cmd.view_pos;
                    }
                }
            }
        }
    }

    // Idle timeout cleanup (sorted canonically by client_id)
    NetworkVector<uint32_t> timed_out;
    for (const auto& [cid, session] : clients_) {
        if ((now_sec - session.last_heard_sec) >= static_cast<double>(config_.idle_timeout_sec)) {
            timed_out.push_back(cid);
        }
    }
    std::sort(timed_out.begin(), timed_out.end());
    for (uint32_t cid : timed_out) {
        remove_client(cid);
    }
}

void ReplicationServer::send_snapshots(double now_sec,
                                       ecs::World& world,
                                       ITransport& transport,
                                       const physics::PhysicsWorld* physics) {
    ++server_tick_;
    last_snapshot_bytes_sent_ = 0;
    last_snapshot_entities_sent_ = 0;

    if (clients_.empty()) {
        return;
    }

    NetworkVector<NetEntityState> world_states;
    NetworkVector<InterestEntity> interest_entities;
    std::unordered_map<uint32_t, size_t, std::hash<uint32_t>, std::equal_to<uint32_t>,
                       NetworkAllocator<std::pair<const uint32_t, size_t>>> id_to_idx;
    std::unordered_map<uint32_t, WorldCoord3, std::hash<uint32_t>, std::equal_to<uint32_t>,
                       NetworkAllocator<std::pair<const uint32_t, WorldCoord3>>> id_to_world_coord;

    const bool use_lwc_wire = config_.use_lwc_wire_coords || !world_origin_.is_default_origin();
    const size_t entity_wire_size = use_lwc_wire ? NetLwcEntityState::kWireSize : NetEntityState::kWireSize;

    world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::NetworkIdentityComponent& net, const ecs::TransformComponent& xf) {
            if (!net.replicated || net.net_id == 0) {
                return;
            }
            NetEntityState state;
            state.net_id = net.net_id;
            state.position = xf.position;
            state.rotation = xf.rotation;

            if (use_lwc_wire) {
                WorldCoord3 wc = local_to_world(Vec3(xf.position), world_origin_);
                if (const auto* wcomp = world.get<ecs::WorldCoordComponent>(e)) {
                    wc = wcomp->position;
                }
                id_to_world_coord.emplace(net.net_id, wc);
            }

            if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e)) {
                state.velocity = rb->linear_velocity;
                if (physics && physics->is_valid_body(rb->body_handle)) {
                    if (physics->is_sleeping(rb->body_handle)) {
                        state.flags |= NetEntityState::kFlagSleeping;
                    }
                } else if (rb->type == ecs::BodyType::Static || (net.dirty_mask & 0x80000000u) != 0u) {
                    state.flags |= NetEntityState::kFlagSleeping;
                }
            } else if ((net.dirty_mask & 0x80000000u) != 0u) {
                state.flags |= NetEntityState::kFlagSleeping;
            }

            const size_t idx = world_states.size();
            world_states.push_back(state);
            (void)idx;

            interest_entities.push_back(InterestEntity{
                net.net_id,
                xf.position,
                net.interest_radius,
                1.0f,
                0,
                (state.flags & NetEntityState::kFlagSleeping) == 0u
            });
        });

    // Sort world_states and interest_entities canonically by net_id for ECS chunk-order independence.
    std::sort(world_states.begin(), world_states.end(),
              [](const NetEntityState& a, const NetEntityState& b) { return a.net_id < b.net_id; });
    std::sort(interest_entities.begin(), interest_entities.end(),
              [](const InterestEntity& a, const InterestEntity& b) { return a.net_id < b.net_id; });
    id_to_idx.reserve(world_states.size());
    for (size_t i = 0u; i < world_states.size(); ++i) {
        id_to_idx.emplace(world_states[i].net_id, i);
    }

    interest_.rebuild(interest_entities);

    NetworkVector<uint32_t> sorted_client_ids;
    sorted_client_ids.reserve(clients_.size());
    for (const auto& [cid, _] : clients_) {
        sorted_client_ids.push_back(cid);
    }
    std::sort(sorted_client_ids.begin(), sorted_client_ids.end());

    std::vector<uint32_t> relevant_ids;
    for (uint32_t cid : sorted_client_ids) {
        auto client_it = clients_.find(cid);
        if (client_it == clients_.end()) continue;
        ClientSession& client = client_it->second;
        flush_reliable(client, now_sec, transport);

        const size_t max_payload = std::min(config_.mtu_bytes, kMaxPacketPayload);
        const size_t entity_budget = (max_payload > SnapshotHeader::kWireSize)
                                         ? (max_payload - SnapshotHeader::kWireSize)
                                         : 0;
        const InterestClient ic{cid, client.view_position, client.view_radius};
        interest_.query_relevant(ic, entity_budget, relevant_ids, entity_wire_size);

        // Force full resync if requested or if acked baseline fell beyond client's 32-tick history window
        const bool baseline_expired =
            (client.acked_tick != 0u &&
             server_tick_ > client.acked_tick &&
             (server_tick_ - client.acked_tick) >= kMaxSentHistory);
        const bool use_full_snapshot =
            client.force_full_resync || client.acked_tick == 0u || baseline_expired;
        if (baseline_expired && !client.force_full_resync) {
            client.force_full_resync = true;
            client.resync_min_tick = server_tick_;
        }

        using IdSet = std::unordered_set<
            uint32_t,
            std::hash<uint32_t>,
            std::equal_to<uint32_t>,
            NetworkAllocator<uint32_t>>;
        IdSet relevant_set;
        relevant_set.reserve(relevant_ids.size());
        for (uint32_t nid : relevant_ids) {
            relevant_set.insert(nid);
        }

        NetworkVector<uint32_t> removed_ids;
        NetworkVector<uint32_t> hysteresis_keep_ids;
        if (!use_full_snapshot && client.acked_tick != 0u) {
            const float exit_mult = 1.0f + std::max(0.0f, config_.aoi_exit_hysteresis);
            for (const auto& [acked_id, acked_state] : client.acked_states) {
                (void)acked_state;
                auto idx_it = id_to_idx.find(acked_id);
                if (idx_it == id_to_idx.end()) {
                    // Entity despawned on server
                    removed_ids.push_back(acked_id);
                    continue;
                }
                if (relevant_set.find(acked_id) != relevant_set.end()) {
                    continue;
                }
                // Entity exists in world but not in enter-AOI query: check AOI exit hysteresis
                const InterestEntity& ie = interest_entities[idx_it->second];
                const float max_enter = std::max(0.0f, ie.interest_radius) + std::max(0.0f, client.view_radius);
                const float max_exit = max_enter * exit_mult;
                const float dx = ie.position.x - client.view_position.x;
                const float dy = ie.position.y - client.view_position.y;
                const float dz = ie.position.z - client.view_position.z;
                const float dist_sq = dx * dx + dy * dy + dz * dz;
                if (dist_sq > max_exit * max_exit) {
                    removed_ids.push_back(acked_id);
                } else {
                    hysteresis_keep_ids.push_back(acked_id);
                }
            }
            std::sort(removed_ids.begin(), removed_ids.end());
            std::sort(hysteresis_keep_ids.begin(), hysteresis_keep_ids.end());
        }

        NetworkVector<NetEntityState> delta_entities;
        NetworkVector<uint32_t> view_ids;
        view_ids.reserve(relevant_ids.size() + hysteresis_keep_ids.size());
        for (uint32_t nid : relevant_ids) {
            view_ids.push_back(nid);
        }
        for (uint32_t nid : hysteresis_keep_ids) {
            view_ids.push_back(nid);
        }

        for (uint32_t net_id : view_ids) {
            auto idx_it = id_to_idx.find(net_id);
            if (idx_it == id_to_idx.end()) {
                continue;
            }
            const NetEntityState& cur = world_states[idx_it->second];

            bool changed = true;
            if (!use_full_snapshot && client.acked_tick != 0u) {
                auto prev_it = client.acked_states.find(net_id);
                if (prev_it != client.acked_states.end() && prev_it->second.wire_equals(cur)) {
                    changed = false;
                    if (use_lwc_wire) {
                        auto cur_wit = id_to_world_coord.find(net_id);
                        const WorldCoord3 cur_wc = (cur_wit != id_to_world_coord.end())
                            ? cur_wit->second
                            : local_to_world(Vec3(cur.position), world_origin_);
                        auto prev_wit = client.acked_world_coords.find(net_id);
                        if (prev_wit == client.acked_world_coords.end()) {
                            changed = true;
                        } else {
                            SectorQuantizedCoord q_cur{};
                            SectorQuantizedCoord q_prev{};
                            const bool ok_cur =
                                encode_sector_quantized_coord(cur_wc, q_cur, kDefaultSectorSizeMeters).has_value();
                            const bool ok_prev =
                                encode_sector_quantized_coord(prev_wit->second, q_prev, kDefaultSectorSizeMeters).has_value();
                            if (!ok_cur || !ok_prev || q_cur != q_prev) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if (changed) {
                if (use_lwc_wire) {
                    // Pre-validate LWC wire eligibility BEFORE SnapshotHeader entity_count is emitted!
                    auto cur_wit = id_to_world_coord.find(net_id);
                    const WorldCoord3 cur_wc = (cur_wit != id_to_world_coord.end())
                        ? cur_wit->second
                        : local_to_world(Vec3(cur.position), world_origin_);
                    const bool vel_ok = std::isfinite(cur.velocity.x) &&
                                        std::isfinite(cur.velocity.y) &&
                                        std::isfinite(cur.velocity.z);
                    const bool rot_ok = std::isfinite(cur.rotation.x) &&
                                        std::isfinite(cur.rotation.y) &&
                                        std::isfinite(cur.rotation.z) &&
                                        std::isfinite(cur.rotation.w) &&
                                        (cur.rotation.x * cur.rotation.x + cur.rotation.y * cur.rotation.y +
                                         cur.rotation.z * cur.rotation.z + cur.rotation.w * cur.rotation.w) > 1e-24f;
                    SectorQuantizedCoord q_chk{};
                    if (!vel_ok || !rot_ok ||
                        !encode_sector_quantized_coord(cur_wc, q_chk, kDefaultSectorSizeMeters).has_value()) {
                        continue;
                    }
                }
                delta_entities.push_back(cur);
            }
        }

        // Enforce strict MTU budget across delta_entities + removed_ids without starving removals
        size_t reserved_removed_bytes = 0u;
        if (!removed_ids.empty() && entity_budget >= sizeof(uint32_t)) {
            const size_t wanted_rem_bytes = removed_ids.size() * sizeof(uint32_t);
            const size_t max_reserved = std::max(sizeof(uint32_t), entity_budget / 4u);
            reserved_removed_bytes = std::min(wanted_rem_bytes, max_reserved);
        }
        const size_t max_entities = (entity_budget > reserved_removed_bytes)
                                        ? ((entity_budget - reserved_removed_bytes) / entity_wire_size)
                                        : 0u;
        if (delta_entities.size() > max_entities) {
            delta_entities.resize(max_entities);
        }
        const size_t used_by_entities = delta_entities.size() * entity_wire_size;
        const size_t rem_bytes = (entity_budget > used_by_entities) ? (entity_budget - used_by_entities) : 0u;
        const size_t max_removed = rem_bytes / sizeof(uint32_t);
        if (removed_ids.size() > max_removed) {
            removed_ids.resize(max_removed);
        }

        // Build exact reconstructed full_view matching what the client will produce upon receiving this snapshot
        StateMap next_view_map;
        WorldCoordMap next_wc_map;
        if (!use_full_snapshot && client.acked_tick != 0u) {
            next_view_map = client.acked_states;
            if (use_lwc_wire) {
                next_wc_map = client.acked_world_coords;
            }
            for (uint32_t rid : removed_ids) {
                next_view_map.erase(rid);
                next_wc_map.erase(rid);
            }
        }
        for (const NetEntityState& s : delta_entities) {
            next_view_map.insert_or_assign(s.net_id, s);
            if (use_lwc_wire) {
                auto wit = id_to_world_coord.find(s.net_id);
                const WorldCoord3 wc = (wit != id_to_world_coord.end())
                    ? wit->second
                    : local_to_world(Vec3(s.position), world_origin_);
                next_wc_map.insert_or_assign(s.net_id, wc);
            }
        }
        NetworkVector<NetEntityState> full_view;
        full_view.reserve(next_view_map.size());
        for (const auto& [nid, st] : next_view_map) {
            (void)nid;
            full_view.push_back(st);
        }
        std::sort(full_view.begin(), full_view.end(),
                  [](const NetEntityState& a, const NetEntityState& b) { return a.net_id < b.net_id; });

        std::array<uint8_t, kMaxPacketPayload> payload_buf{};
        SpanWriter w(std::span<uint8_t>(payload_buf.data(), max_payload));
        SnapshotHeader sh;
        sh.server_tick = server_tick_;
        sh.baseline_tick = use_full_snapshot ? 0u : client.acked_tick;
        sh.ack_input_seq = client.last_input_seq;
        sh.entity_count = static_cast<uint16_t>(delta_entities.size());
        sh.removed_count = static_cast<uint16_t>(removed_ids.size());
        (void)write_snapshot_header(w, sh);

        for (const NetEntityState& s : delta_entities) {
            if (use_lwc_wire) {
                NetLwcEntityState lwc{};
                lwc.net_id = s.net_id;
                auto wit = id_to_world_coord.find(s.net_id);
                lwc.world_position = (wit != id_to_world_coord.end())
                    ? wit->second
                    : local_to_world(Vec3(s.position), world_origin_);
                lwc.rotation = s.rotation;
                lwc.velocity = s.velocity;
                lwc.flags = s.flags;
                (void)write_lwc_entity_state(w, lwc, kDefaultSectorSizeMeters);
            } else {
                (void)write_entity_state(w, s);
            }
        }
        for (uint32_t rid : removed_ids) {
            (void)w.write_u32_le(rid);
        }

        const uint16_t pkt_seq = client.reliable_tx.allocate_sequence();
        PacketHeader ph;
        ph.type = use_lwc_wire ? PacketType::SnapshotLwc : PacketType::Snapshot;
        ph.sequence = pkt_seq;
        ph.ack = client.ack_rx.ack();
        ph.ack_bits = client.ack_rx.ack_bits();

        if (send_encoded_packet(transport, client.address, ph, w.written())) {
            last_snapshot_bytes_sent_ += kPacketHeaderSize + w.offset();
            last_snapshot_entities_sent_ += delta_entities.size();
        }
        client.input_ack_dirty = false;

        if (client.sent_snapshots.size() >= kMaxSentHistory) {
            client.sent_snapshots.erase(client.sent_snapshots.begin());
        }
        SentSnapshotRecord rec;
        rec.packet_seq = pkt_seq;
        rec.server_tick = server_tick_;
        rec.is_full_resync = use_full_snapshot;
        rec.full_view = std::move(full_view);
        rec.full_world_coords = std::move(next_wc_map);
        client.sent_snapshots.push_back(std::move(rec));
    }
}

void ReplicationServer::tick(double now_sec,
                             ecs::World& world,
                             ITransport& transport,
                             const physics::PhysicsWorld* physics) {
    receive_packets(now_sec, transport);
    send_snapshots(now_sec, world, transport, physics);
}

// --- ReplicationClient ---

ReplicationClient::ReplicationClient(double jitter_buffer_sec)
    : interpolator_(jitter_buffer_sec) {}

ReplicationClient::~ReplicationClient() {
    clear();
}

void ReplicationClient::clear() noexcept {
    server_addr_ = NetAddress{};
    connecting_ = false;
    connected_ = false;
    resync_requested_ = false;
    client_id_ = 0;
    last_server_tick_ = 0;
    last_ack_input_seq_ = 0;
    last_resync_req_sec_ = -1e9;
    stale_snapshots_dropped_ = 0;
    baseline_misses_ = 0;
    resync_requests_sent_ = 0;
    full_resyncs_received_ = 0;
    reliable_tx_.clear();
    ack_rx_.reset();
    interpolator_.clear();
    latest_auth_states_.clear();
    latest_lwc_world_coords_.clear();
    baseline_history_.clear();
    baseline_history_.shrink_to_fit();
    reliable_inbox_.clear();
    reliable_inbox_.shrink_to_fit();
    pending_removals_.clear();
    pending_removals_.shrink_to_fit();
    recent_inputs_.clear();
    recent_inputs_.shrink_to_fit();
}

void ReplicationClient::flush_reliable(double now_sec, ITransport& transport) {
    reliable_tx_.collect_due(
        now_sec,
        rtt_resend_sec_,
        [&](const ReliableEntry& entry, uint16_t tx_seq) {
            PacketHeader hdr;
            hdr.type = entry.packet_type;
            hdr.sequence = tx_seq;
            hdr.ack = ack_rx_.ack();
            hdr.ack_bits = ack_rx_.ack_bits();
            (void)send_encoded_packet(transport, server_addr_, hdr, entry.payload);
        });
}

void ReplicationClient::send_resync_request(uint32_t missing_baseline_tick,
                                            double now_sec,
                                            ITransport& transport) {
    std::array<uint8_t, 12> payload{};
    SpanWriter w(payload);
    (void)w.write_u32_le(kResyncRequestMagic);
    (void)w.write_u32_le(last_server_tick_);
    (void)w.write_u32_le(missing_baseline_tick);

    PacketHeader hdr{};
    hdr.type = PacketType::Heartbeat;
    hdr.sequence = reliable_tx_.allocate_sequence();
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    if (send_encoded_packet(transport, server_addr_, hdr, w.written()).has_value()) {
        ++resync_requests_sent_;
        last_resync_req_sec_ = now_sec;
    }
}

const ReplicationClient::ReconstructedTick* ReplicationClient::find_baseline(uint32_t tick) const noexcept {
    for (const auto& rec : baseline_history_) {
        if (rec.tick == tick) {
            return &rec;
        }
    }
    return nullptr;
}

Status ReplicationClient::connect(const NetAddress& server_addr,
                                  double now_sec,
                                  ITransport& transport,
                                  Float3 view_pos,
                                  float view_radius) {
    clear();
    server_addr_ = server_addr;
    connecting_ = true;

    std::array<uint8_t, 20> payload{};
    SpanWriter w(payload);
    (void)w.write_u32_le(0x5354524Du);
    (void)w.write_f32_le(view_radius);
    (void)w.write_f32_le(view_pos.x);
    (void)w.write_f32_le(view_pos.y);
    (void)w.write_f32_le(view_pos.z);

    auto seq_res = reliable_tx_.enqueue(PacketType::Connect, payload, now_sec);
    if (!seq_res) {
        return std::unexpected(seq_res.error());
    }
    flush_reliable(now_sec, transport);
    return {};
}

Status ReplicationClient::disconnect(double now_sec, ITransport& transport) {
    (void)now_sec;
    if (!connected_ && !connecting_) {
        return {};
    }
    PacketHeader hdr;
    hdr.type = PacketType::Disconnect;
    hdr.sequence = reliable_tx_.allocate_sequence();
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    Status st = send_encoded_packet(transport, server_addr_, hdr, {});
    clear();
    return st;
}

Status ReplicationClient::send_reliable(std::span<const uint8_t> payload,
                                        double now_sec,
                                        ITransport& transport) {
    if (!connected_ && !connecting_) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ReplicationClient is not connected"));
    }
    auto seq_res = reliable_tx_.enqueue(PacketType::Reliable, payload, now_sec);
    if (!seq_res) {
        return std::unexpected(seq_res.error());
    }
    if (connected_) {
        flush_reliable(now_sec, transport);
    }
    return {};
}

Status ReplicationClient::send_input(const ClientInputCmd& cmd,
                                     double now_sec,
                                     ITransport& transport) {
    if (!connected_) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "ReplicationClient is not connected"));
    }
    (void)now_sec;

    // Maintain redundant unacked input history so single/burst drops rarely lose inputs
    bool updated_existing = false;
    for (ClientInputCmd& existing : recent_inputs_) {
        if (existing.input_seq == cmd.input_seq) {
            existing = cmd;
            updated_existing = true;
            break;
        }
    }
    if (!updated_existing) {
        if (recent_inputs_.size() >= kMaxRedundantInputs) {
            recent_inputs_.erase(recent_inputs_.begin());
        }
        recent_inputs_.push_back(cmd);
    }

    std::array<uint8_t, 512> payload{};
    SpanWriter w(payload);
    for (const ClientInputCmd& c : recent_inputs_) {
        if (auto st = write_input_cmd(w, c); !st) {
            break;
        }
    }
    if (w.offset() == 0u) {
        if (auto st = write_input_cmd(w, cmd); !st) {
            return st;
        }
    }

    PacketHeader hdr;
    hdr.type = PacketType::Input;
    hdr.sequence = reliable_tx_.allocate_sequence();
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    return send_encoded_packet(transport, server_addr_, hdr, w.written());
}

void ReplicationClient::poll(double now_sec, ITransport& transport) {
    if (connecting_ || connected_) {
        flush_reliable(now_sec, transport);
    }
    if (connected_ && resync_requested_ && (now_sec - last_resync_req_sec_) >= rtt_resend_sec_) {
        send_resync_request(0u, now_sec, transport);
    }

    std::array<uint8_t, 2048> rx_buf{};
    NetAddress src{};
    bool received_snapshot = false;

    while (true) {
        auto recv_res = transport.recv(src, rx_buf);
        if (!recv_res || *recv_res == 0) {
            break;
        }
        PacketHeader hdr{};
        std::span<const uint8_t> payload;
        if (!decode_packet(std::span<const uint8_t>(rx_buf.data(), *recv_res), hdr, payload)) {
            continue;
        }

        if (hdr.type == PacketType::Accept) {
            ByteReader r(payload);
            uint32_t assigned_id = 0;
            uint32_t srv_tick = 0;
            if (r.read_u32_le(assigned_id) && r.read_u32_le(srv_tick)) {
                (void)srv_tick;
                (void)ack_rx_.record_received(hdr.sequence);
                reliable_tx_.on_ack(hdr.ack, hdr.ack_bits);
                if (!connected_) {
                    client_id_ = assigned_id;
                    connected_ = true;
                    connecting_ = false;
                }
                // Remove only Connect entries without wiping queued reliables or resetting next_seq_
                reliable_tx_.remove_by_type(PacketType::Connect);
                // Send immediate lightweight ACK so server knows Accept arrived
                PacketHeader ack_hdr;
                ack_hdr.type = PacketType::Reliable;
                ack_hdr.sequence = reliable_tx_.allocate_sequence();
                ack_hdr.ack = ack_rx_.ack();
                ack_hdr.ack_bits = ack_rx_.ack_bits();
                (void)send_encoded_packet(transport, server_addr_, ack_hdr, {});
                flush_reliable(now_sec, transport);
            }
            continue;
        }

        if (hdr.type == PacketType::Reliable) {
            const bool newly_seen = ack_rx_.record_received(hdr.sequence);
            reliable_tx_.on_ack(hdr.ack, hdr.ack_bits);
            if (newly_seen && !payload.empty()) {
                NetworkVector<uint8_t> msg;
                msg.assign(payload.begin(), payload.end());
                reliable_inbox_.push_back(std::move(msg));
            }
            continue;
        }

        if (hdr.type == PacketType::Snapshot || hdr.type == PacketType::SnapshotLwc) {
            const bool is_lwc = (hdr.type == PacketType::SnapshotLwc);
            const size_t wire_ent_size = is_lwc ? NetLwcEntityState::kWireSize : NetEntityState::kWireSize;
            ByteReader r(payload);
            SnapshotHeader sh{};
            if (!read_snapshot_header(r, sh)) {
                continue;
            }
            if (sh.server_tick <= last_server_tick_) {
                ++stale_snapshots_dropped_;
                continue;
            }

            if (static_cast<size_t>(sh.entity_count) > r.remaining() / wire_ent_size) {
                continue;
            }
            const size_t entity_bytes =
                static_cast<size_t>(sh.entity_count) * wire_ent_size;
            const size_t rem_after_entities = r.remaining() - entity_bytes;
            if (static_cast<size_t>(sh.removed_count) > rem_after_entities / sizeof(uint32_t)) {
                continue;
            }
            const size_t removed_bytes =
                static_cast<size_t>(sh.removed_count) * sizeof(uint32_t);
            if (removed_bytes != rem_after_entities) {
                continue;
            }

            NetworkVector<NetEntityState> delta_states;
            delta_states.reserve(sh.entity_count);
            NetworkVector<std::pair<uint32_t, WorldCoord3>> delta_lwc_coords;
            if (is_lwc) {
                delta_lwc_coords.reserve(sh.entity_count);
            }
            bool parse_ok = true;
            for (uint16_t i = 0; i < sh.entity_count; ++i) {
                if (is_lwc) {
                    NetLwcEntityState lwc{};
                    if (!read_lwc_entity_state(r, lwc, kDefaultSectorSizeMeters)) {
                        parse_ok = false;
                        break;
                    }
                    NetEntityState st{};
                    st.net_id = lwc.net_id;
                    st.position = world_to_local(lwc.world_position, world_origin_).to_float3();
                    st.rotation = lwc.rotation;
                    st.velocity = lwc.velocity;
                    st.flags = lwc.flags;
                    delta_states.push_back(st);
                    delta_lwc_coords.emplace_back(lwc.net_id, lwc.world_position);
                } else {
                    NetEntityState st;
                    if (!read_entity_state(r, st)) {
                        parse_ok = false;
                        break;
                    }
                    delta_states.push_back(st);
                }
            }
            if (!parse_ok) {
                continue;
            }

            NetworkVector<uint32_t> removed_ids;
            removed_ids.reserve(sh.removed_count);
            for (uint16_t i = 0; i < sh.removed_count; ++i) {
                uint32_t rid = 0;
                if (!r.read_u32_le(rid)) {
                    parse_ok = false;
                    break;
                }
                removed_ids.push_back(rid);
            }
            if (!parse_ok) {
                continue;
            }

            // Reconstruct full world view from baseline_tick + delta_states - removed_ids.
            // If baseline_tick is missing (window overrun / blackout), do NOT corrupt latest_auth_states_
            // and do NOT ACK this snapshot — explicitly request a full resync instead!
            NetworkVector<NetEntityState> full_states;
            LwcWorldMap full_world_coords;
            if (sh.baseline_tick != 0u) {
                const ReconstructedTick* base = find_baseline(sh.baseline_tick);
                if (!base) {
                    ++baseline_misses_;
                    resync_requested_ = true;
                    send_resync_request(sh.baseline_tick, now_sec, transport);
                    continue;
                }
                full_states.assign(base->states.begin(), base->states.end());
                full_world_coords = base->world_coords;
            }

            // Snapshot is valid, fresh, and reconstructable — NOW record received sequence & process ACKs!
            (void)ack_rx_.record_received(hdr.sequence);
            reliable_tx_.on_ack(hdr.ack, hdr.ack_bits);

            if (sh.baseline_tick == 0u) {
                resync_requested_ = false;
                ++full_resyncs_received_;
                using IdSet = std::unordered_set<
                    uint32_t,
                    std::hash<uint32_t>,
                    std::equal_to<uint32_t>,
                    NetworkAllocator<uint32_t>>;
                IdSet present;
                present.reserve(delta_states.size());
                for (const NetEntityState& d : delta_states) {
                    present.insert(d.net_id);
                }
                NetworkVector<uint32_t> obsolete_ids;
                for (const auto& [nid, st] : latest_auth_states_) {
                    (void)st;
                    if (present.find(nid) == present.end()) {
                        obsolete_ids.push_back(nid);
                    }
                }
                for (uint32_t oid : obsolete_ids) {
                    latest_auth_states_.erase(oid);
                    pending_removals_.push_back(oid);
                    removed_ids.push_back(oid);
                }
            }

            // Remove destroyed or AOI-exited IDs
            for (uint32_t rid : removed_ids) {
                std::erase_if(full_states, [rid](const NetEntityState& s) { return s.net_id == rid; });
                full_world_coords.erase(rid);
                latest_auth_states_.erase(rid);
                latest_lwc_world_coords_.erase(rid);
                pending_removals_.push_back(rid);
            }

            // Apply delta updates
            for (const NetEntityState& d : delta_states) {
                latest_auth_states_.insert_or_assign(d.net_id, d);
                auto it = std::find_if(full_states.begin(), full_states.end(),
                                       [&](const NetEntityState& s) { return s.net_id == d.net_id; });
                if (it != full_states.end()) {
                    *it = d;
                } else {
                    full_states.push_back(d);
                }
            }
            for (const auto& [nid, wc] : delta_lwc_coords) {
                latest_lwc_world_coords_.insert_or_assign(nid, wc);
                full_world_coords.insert_or_assign(nid, wc);
            }

            last_server_tick_ = sh.server_tick;
            last_ack_input_seq_ = sh.ack_input_seq;

            // Prune acknowledged redundant inputs (wrap-safe)
            std::erase_if(recent_inputs_, [&](const ClientInputCmd& c) {
                const int32_t d = seq_diff(last_ack_input_seq_, c.input_seq);
                return d >= 0 && d < 256;
            });

            if (baseline_history_.size() >= kMaxBaselineHistory) {
                baseline_history_.erase(baseline_history_.begin());
            }
            ReconstructedTick rec;
            rec.tick = sh.server_tick;
            rec.states = full_states;
            rec.world_coords = std::move(full_world_coords);
            baseline_history_.push_back(std::move(rec));

            interpolator_.push_snapshot(sh.server_tick, now_sec, full_states, removed_ids);
            received_snapshot = true;
        }
    }

    if (received_snapshot && connected_) {
        PacketHeader ack_hdr;
        ack_hdr.type = PacketType::Reliable;
        ack_hdr.sequence = reliable_tx_.allocate_sequence();
        ack_hdr.ack = ack_rx_.ack();
        ack_hdr.ack_bits = ack_rx_.ack_bits();
        (void)send_encoded_packet(transport, server_addr_, ack_hdr, {});
    }
}

void ReplicationClient::set_world_origin(const WorldOriginState& origin) {
    const WorldCoord3 old_origin = world_origin_.origin_world_m;
    world_origin_ = origin;
    if (old_origin == origin.origin_world_m) {
        return;
    }
    const Vec3 local_shift = world_to_local(old_origin, origin.origin_world_m);
    for (auto& [nid, st] : latest_auth_states_) {
        if (auto wit = latest_lwc_world_coords_.find(nid); wit != latest_lwc_world_coords_.end()) {
            st.position = world_to_local(wit->second, world_origin_).to_float3();
        } else {
            st.position.x += local_shift.x;
            st.position.y += local_shift.y;
            st.position.z += local_shift.z;
        }
    }
    for (ReconstructedTick& rec : baseline_history_) {
        for (NetEntityState& st : rec.states) {
            if (auto wit = rec.world_coords.find(st.net_id); wit != rec.world_coords.end()) {
                st.position = world_to_local(wit->second, world_origin_).to_float3();
            } else {
                st.position.x += local_shift.x;
                st.position.y += local_shift.y;
                st.position.z += local_shift.z;
            }
        }
    }
    interpolator_.rebase_origin(local_shift);
}

const NetEntityState* ReplicationClient::latest_authoritative_state(uint32_t net_id) const noexcept {
    auto it = latest_auth_states_.find(net_id);
    if (it == latest_auth_states_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::optional<WorldCoord3> ReplicationClient::latest_authoritative_world_coord(uint32_t net_id) const noexcept {
    if (auto it = latest_lwc_world_coords_.find(net_id); it != latest_lwc_world_coords_.end()) {
        return it->second;
    }
    if (auto it = latest_auth_states_.find(net_id); it != latest_auth_states_.end()) {
        return local_to_world(Vec3(it->second.position), world_origin_);
    }
    return std::nullopt;
}

bool ReplicationClient::pop_reliable_message(std::vector<uint8_t>& out_payload) {
    if (reliable_inbox_.empty()) {
        return false;
    }
    out_payload.assign(reliable_inbox_.front().begin(), reliable_inbox_.front().end());
    reliable_inbox_.erase(reliable_inbox_.begin());
    return true;
}

void ReplicationClient::apply_to_world(double render_time_sec,
                                       ecs::World& world,
                                       uint32_t skip_predicted_net_id) {
    std::vector<NetEntityState> sampled;
    std::vector<uint32_t> removed;
    interpolator_.sample(render_time_sec, sampled, &removed);

    std::unordered_map<uint32_t, ecs::Entity, std::hash<uint32_t>, std::equal_to<uint32_t>,
                       NetworkAllocator<std::pair<const uint32_t, ecs::Entity>>> net_to_entity;
    world.each<ecs::NetworkIdentityComponent>(
        [&](ecs::Entity e, const ecs::NetworkIdentityComponent& net) {
            if (net.net_id != 0) {
                net_to_entity.emplace(net.net_id, e);
            }
        });

    for (uint32_t rid : pending_removals_) {
        if (rid == skip_predicted_net_id) {
            continue;
        }
        auto it = net_to_entity.find(rid);
        if (it != net_to_entity.end() && world.is_alive(it->second)) {
            world.destroy_entity(it->second);
            net_to_entity.erase(it);
        }
    }
    pending_removals_.clear();
    for (uint32_t rid : removed) {
        if (rid == skip_predicted_net_id) {
            continue;
        }
        auto it = net_to_entity.find(rid);
        if (it != net_to_entity.end() && world.is_alive(it->second)) {
            world.destroy_entity(it->second);
            net_to_entity.erase(it);
        }
    }

    // Reconcile against sampled AOI view so skipped snapshots or full resyncs never leave frozen ghosts
    if (interpolator_.snapshot_count() > 0u) {
        using IdSet = std::unordered_set<
            uint32_t,
            std::hash<uint32_t>,
            std::equal_to<uint32_t>,
            NetworkAllocator<uint32_t>>;
        IdSet sampled_ids;
        sampled_ids.reserve(sampled.size());
        for (const NetEntityState& s : sampled) {
            sampled_ids.insert(s.net_id);
        }
        NetworkVector<uint32_t> ghost_ids;
        for (const auto& [nid, ent] : net_to_entity) {
            (void)ent;
            if (nid != skip_predicted_net_id && sampled_ids.find(nid) == sampled_ids.end()) {
                ghost_ids.push_back(nid);
            }
        }
        for (uint32_t gid : ghost_ids) {
            auto it = net_to_entity.find(gid);
            if (it != net_to_entity.end() && world.is_alive(it->second)) {
                world.destroy_entity(it->second);
                net_to_entity.erase(it);
            }
        }
    }

    for (const NetEntityState& s : sampled) {
        if (s.net_id == 0 || s.net_id == skip_predicted_net_id) {
            continue;
        }
        ecs::Entity target = ecs::Entity::null();
        auto it = net_to_entity.find(s.net_id);
        if (it != net_to_entity.end() && world.is_alive(it->second)) {
            target = it->second;
        } else {
            target = world.create_entity();
            ecs::NetworkIdentityComponent nid{};
            nid.net_id = s.net_id;
            nid.replicated = true;
            world.add_component<ecs::NetworkIdentityComponent>(target, nid);
            world.add_component<ecs::TransformComponent>(target, ecs::TransformComponent{});
            net_to_entity.emplace(s.net_id, target);
        }

        if (auto* xf = world.get<ecs::TransformComponent>(target)) {
            xf->position = s.position;
            xf->rotation = s.rotation;
            xf->dirty = true;
        }
        if (auto* wc = world.get<ecs::WorldCoordComponent>(target)) {
            if (auto lwc_it = latest_lwc_world_coords_.find(s.net_id);
                lwc_it != latest_lwc_world_coords_.end()) {
                wc->position = lwc_it->second;
            } else {
                wc->position = local_to_world(Vec3(s.position), world_origin_);
            }
        }
        if (auto* rb = world.get<ecs::RigidBodyDescComponent>(target)) {
            rb->linear_velocity = s.velocity;
        }
    }
}

} // namespace stratum::network
