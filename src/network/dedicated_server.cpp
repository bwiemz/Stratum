#include "stratum/network/dedicated_server.hpp"

#include "stratum/network/replication.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace stratum::network {

namespace {

Status send_packet_datagram(ITransport& transport,
                            const NetAddress& dst,
                            const PacketHeader& hdr,
                            std::span<const uint8_t> payload,
                            size_t* out_bytes = nullptr) {
    std::array<uint8_t, kMaxDatagramSize> dg{};
    size_t dg_len = 0;
    if (auto st = encode_packet(hdr, payload, dg, dg_len); !st) {
        return st;
    }
    if (out_bytes) {
        *out_bytes = dg_len;
    }
    return transport.send(dst, std::span<const uint8_t>(dg.data(), dg_len));
}

} // namespace

// --- DedicatedServerClient ---

DedicatedServerClient::~DedicatedServerClient() {
    clear_local_state();
}

void DedicatedServerClient::clear_local_state() noexcept {
    connected_ = false;
    client_id_ = 0;
    current_shard_id_ = 0;
    last_server_tick_ = 0;
    last_baseline_tick_ = 0;
    last_ack_input_seq_ = 0;
    last_full_resync_ = false;
    ack_rx_.reset();
    known_entities_.clear();
    recent_inputs_.clear();
    recent_inputs_.shrink_to_fit();
}

Status DedicatedServerClient::connect_with_token(const MatchToken& token,
                                                 const NetAddress& server_addr,
                                                 ITransport& transport,
                                                 double now_sec) {
    (void)now_sec;
    server_addr_ = server_addr;
    connected_ = false;
    current_shard_id_ = token.shard_id;

    std::array<uint8_t, MatchTokenPayload::kWireSize> payload{};
    SpanWriter sw(payload);
    if (auto st = write_match_token_payload(sw, token.to_wire_payload()); !st) {
        return st;
    }
    PacketHeader hdr{};
    hdr.type = PacketType::MatchToken;
    hdr.sequence = tx_seq_++;
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    return send_packet_datagram(transport, server_addr_, hdr, sw.written());
}

Status DedicatedServerClient::send_heartbeat(ITransport& transport, double now_sec) {
    std::array<uint8_t, HeartbeatPayload::kWireSize> payload{};
    SpanWriter sw(payload);
    HeartbeatPayload hb{};
    hb.client_id = client_id_;
    hb.sequence_token = hb_seq_++;
    hb.client_time_sec = now_sec;
    hb.server_time_sec = 0.0;
    hb.shard_id = current_shard_id_;
    hb.rtt_ms_estimate = static_cast<uint16_t>(std::clamp(measured_rtt_sec_ * 1000.0, 0.0, 65000.0));
    hb.is_reply = 0u;
    if (auto st = write_heartbeat(sw, hb); !st) {
        return st;
    }
    PacketHeader hdr{};
    hdr.type = PacketType::Heartbeat;
    hdr.sequence = tx_seq_++;
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    return send_packet_datagram(transport, server_addr_, hdr, sw.written());
}

Status DedicatedServerClient::request_resync(ITransport& transport, double now_sec) {
    std::array<uint8_t, HeartbeatPayload::kWireSize> payload{};
    SpanWriter sw(payload);
    HeartbeatPayload hb{};
    hb.client_id = client_id_;
    hb.sequence_token = hb_seq_++;
    hb.client_time_sec = now_sec;
    hb.server_time_sec = 0.0;
    hb.shard_id = current_shard_id_;
    hb.rtt_ms_estimate = static_cast<uint16_t>(std::clamp(measured_rtt_sec_ * 1000.0, 0.0, 65000.0));
    hb.is_reply = 2u; // Request explicit full resync
    if (auto st = write_heartbeat(sw, hb); !st) {
        return st;
    }
    PacketHeader hdr{};
    hdr.type = PacketType::Heartbeat;
    hdr.sequence = tx_seq_++;
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    return send_packet_datagram(transport, server_addr_, hdr, sw.written());
}

Status DedicatedServerClient::send_input(const ClientInputCmd& cmd, ITransport& transport) {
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
    SpanWriter sw(payload);
    for (const ClientInputCmd& c : recent_inputs_) {
        if (!write_input_cmd(sw, c).has_value()) {
            break;
        }
    }
    if (sw.offset() == 0u) {
        if (auto st = write_input_cmd(sw, cmd); !st) {
            return st;
        }
    }

    PacketHeader hdr{};
    hdr.type = PacketType::Input;
    hdr.sequence = tx_seq_++;
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    return send_packet_datagram(transport, server_addr_, hdr, sw.written());
}

Status DedicatedServerClient::disconnect(ITransport& transport) {
    std::array<uint8_t, 4> payload{};
    SpanWriter sw(payload);
    (void)sw.write_u32_le(client_id_);
    PacketHeader hdr{};
    hdr.type = PacketType::Disconnect;
    hdr.sequence = tx_seq_++;
    hdr.ack = ack_rx_.ack();
    hdr.ack_bits = ack_rx_.ack_bits();
    connected_ = false;
    return send_packet_datagram(transport, server_addr_, hdr, sw.written());
}

void DedicatedServerClient::poll(ITransport& transport, double now_sec) {
    std::array<uint8_t, kMaxDatagramSize> buf{};
    for (int iter = 0; iter < 128; ++iter) {
        NetAddress src{};
        auto rres = transport.recv(src, buf);
        if (!rres.has_value() || *rres == 0u) {
            break;
        }
        PacketHeader hdr{};
        std::span<const uint8_t> pl;
        if (!decode_packet(std::span<const uint8_t>(buf.data(), *rres), hdr, pl)) {
            continue;
        }
        ByteReader br(pl);

        switch (hdr.type) {
            case PacketType::Accept: {
                uint32_t cid = 0;
                uint32_t sid = 0;
                if (br.read_u32_le(cid)) {
                    (void)br.read_u32_le(sid);
                    client_id_ = cid;
                    current_shard_id_ = sid;
                    connected_ = true;
                }
                break;
            }
            case PacketType::Heartbeat: {
                HeartbeatPayload hb{};
                if (read_heartbeat(br, hb).has_value() && hb.is_reply != 0u) {
                    if (std::isfinite(hb.client_time_sec) &&
                        std::isfinite(hb.server_time_sec) &&
                        hb.client_time_sec >= 0.0 &&
                        hb.client_time_sec <= now_sec + 1e-6) {
                        const double rtt = std::max(0.0, now_sec - hb.client_time_sec);
                        if (std::isfinite(rtt)) {
                            measured_rtt_sec_ = (heartbeats_acked_ == 0u)
                                                    ? rtt
                                                    : (measured_rtt_sec_ * 0.75 + rtt * 0.25);
                            ++heartbeats_acked_;
                        }
                    }
                }
                break;
            }
            case PacketType::Snapshot: {
                DeltaSnapshotHeader dsh{};
                if (!read_delta_snapshot_header(br, dsh)) {
                    break;
                }
                // Guard against stale / reordered snapshots overwriting newer state backwards!
                if (dsh.server_tick <= last_server_tick_) {
                    ++stale_snapshots_dropped_;
                    break;
                }
                // Validate integrity of all entity records and removed IDs BEFORE recording ACK or mutating state
                NetworkVector<DeltaEntityRecord> parsed_records;
                parsed_records.reserve(std::min<size_t>(dsh.entity_count, 128u));
                bool parse_ok = true;
                for (uint16_t i = 0; i < dsh.entity_count; ++i) {
                    DeltaEntityRecord rec{};
                    if (!read_delta_entity(br, rec)) {
                        parse_ok = false;
                        break;
                    }
                    parsed_records.push_back(rec);
                }
                if (!parse_ok) {
                    break;
                }
                if (static_cast<size_t>(dsh.removed_count) > br.remaining() / sizeof(uint32_t)) {
                    break;
                }
                NetworkVector<uint32_t> removed_ids;
                removed_ids.reserve(dsh.removed_count);
                for (uint16_t i = 0; i < dsh.removed_count; ++i) {
                    uint32_t rid = 0;
                    if (!br.read_u32_le(rid)) {
                        parse_ok = false;
                        break;
                    }
                    removed_ids.push_back(rid);
                }
                if (!parse_ok || br.remaining() != 0u) {
                    break;
                }

                // Track only valid, fresh Snapshot sequences in ack_rx_
                (void)ack_rx_.record_received(hdr.sequence);

                last_server_tick_ = dsh.server_tick;
                last_baseline_tick_ = dsh.baseline_tick;
                last_ack_input_seq_ = dsh.ack_input_seq;
                last_full_resync_ = (dsh.flags & DeltaSnapshotHeader::kFlagFullResync) != 0u;
                if (last_full_resync_) {
                    known_entities_.clear();
                }
                for (uint32_t rid : removed_ids) {
                    if (known_entities_.erase(rid) > 0u) {
                        ++entities_removed_;
                    }
                }
                for (const DeltaEntityRecord& rec : parsed_records) {
                    DeltaEntityRecord& dst = known_entities_[rec.net_id];
                    dst.net_id = rec.net_id;
                    dst.tier = rec.tier;
                    dst.group_mask |= rec.group_mask;
                    if ((rec.group_mask & ComponentGroupMask::kPosition) != 0u) dst.position = rec.position;
                    if ((rec.group_mask & ComponentGroupMask::kOrientation) != 0u) dst.rotation = rec.rotation;
                    if ((rec.group_mask & ComponentGroupMask::kVelocity) != 0u) dst.velocity = rec.velocity;
                    if ((rec.group_mask & ComponentGroupMask::kFlags) != 0u) dst.flags = rec.flags;
                    if ((rec.group_mask & ComponentGroupMask::kCustom) != 0u) dst.custom_state = rec.custom_state;
                }
                std::erase_if(recent_inputs_, [&](const ClientInputCmd& c) {
                    const int32_t d = seq_diff(last_ack_input_seq_, c.input_seq);
                    return d >= 0 && d < 256;
                });
                ++snapshots_received_;
                break;
            }
            case PacketType::ClientRedirect: {
                ClientRedirectPayload redir{};
                if (read_client_redirect(br, redir).has_value()) {
                    current_shard_id_ = redir.to_shard_id;
                    ++redirects_received_;
                }
                break;
            }
            case PacketType::Disconnect: {
                connected_ = false;
                break;
            }
            default:
                break;
        }
    }
}

const DeltaEntityRecord* DedicatedServerClient::find_entity(uint32_t net_id) const noexcept {
    auto it = known_entities_.find(net_id);
    return (it != known_entities_.end()) ? &it->second : nullptr;
}

// --- DedicatedServer ---

DedicatedServer::~DedicatedServer() {
    shutdown();
}

Status DedicatedServer::init(const DedicatedServerConfig& cfg,
                             std::shared_ptr<LoopbackHub> external_hub) {
    shutdown();
    config_ = cfg;
    config_.shard_count = std::clamp<uint32_t>(config_.shard_count, 1u, 64u);
    config_.max_clients = std::clamp<uint32_t>(config_.max_clients, 1u, 4096u);
    config_.tick_rate_hz = std::clamp(config_.tick_rate_hz, 1.0f, 240.0f);
    config_.client_budget_kbps = std::max(4.0, config_.client_budget_kbps);
    config_.heartbeat_timeout_sec = std::max(0.1, config_.heartbeat_timeout_sec);

    uint32_t cols = 1;
    uint32_t rows = 1;
    WorldShardGrid::compute_grid_dims(config_.shard_count, cols, rows);

    ShardCoordinatorConfig scfg{};
    scfg.world_min = config_.world_min;
    scfg.world_max = config_.world_max;
    scfg.cols = cols;
    scfg.rows = rows;
    scfg.ghost_border = config_.ghost_border;
    scfg.handoff_hysteresis = 0.25f;
    shards_.init(scfg);

    ScalableInterestConfig icfg{};
    icfg.cell_size = std::max(1.0f, config_.aoi_cell_size);
    icfg.near_radius = std::max(1.0f, config_.aoi_near_radius);
    icfg.mid_radius = std::max(icfg.near_radius, config_.aoi_mid_radius);
    icfg.far_radius = std::max(icfg.mid_radius, config_.aoi_far_radius);
    icfg.server_tick_hz = config_.tick_rate_hz;
    icfg.near_hz = std::min(20.0f, config_.tick_rate_hz);
    icfg.mid_hz = std::min(10.0f, icfg.near_hz);
    icfg.far_hz = std::min(4.0f, icfg.mid_hz);
    icfg.default_client_kbps = static_cast<float>(config_.client_budget_kbps);
    icfg.strict_kbps_cap = true;
    interest_.set_config(icfg);

    lag_comp_.set_max_rewind_sec(config_.max_lag_comp_rewind_sec);
    physics_.set_gravity(Vec3(0.0f, 0.0f, 0.0f)); // Authoritative kinematic/ballistic bodies

    matchmaker_.set_signer(MatchTokenSigner(config_.token_secret));

    if (config_.worker_threads > 0u) {
        jobs_ = std::make_unique<core::JobSystem>(config_.worker_threads);
    }

    const bool use_impairment = config_.impairment_profile.is_active();
    if (config_.use_udp) {
        auto udp = std::make_unique<UdpTransport>();
        if (auto st = udp->bind(NetAddress::loopback_v4(config_.port)); !st) {
            shutdown();
            return st;
        }
        if (use_impairment) {
            const ImpairmentClockMode clk_mode = config_.use_simulated_impairment_clock
                                                     ? ImpairmentClockMode::Simulated
                                                     : ImpairmentClockMode::WallClock;
            auto imp = std::make_unique<ImpairedTransport>(
                std::move(udp), config_.impairment_profile, clk_mode);
            if (clk_mode == ImpairmentClockMode::Simulated) {
                imp->set_time(now_sec_);
            }
            impaired_transport_ = imp.get();
            transport_ = std::move(imp);
        } else {
            transport_ = std::move(udp);
        }
    } else {
        loopback_hub_ = external_hub ? std::move(external_hub) : std::make_shared<LoopbackHub>();
        const uint16_t srv_port = (config_.port != 0u) ? config_.port : 7777u;
        // When universal ImpairedTransport is active, keep LoopbackHub clean so impairment is not double-applied
        const LoopbackConfig hub_cfg = use_impairment ? LoopbackConfig{} : config_.loopback_config;
        auto lb = loopback_hub_->create_endpoint(NetAddress::loopback_v4(srv_port), hub_cfg);
        if (use_impairment) {
            auto imp = std::make_unique<ImpairedTransport>(
                std::move(lb), config_.impairment_profile, ImpairmentClockMode::Simulated);
            imp->set_time(now_sec_);
            impaired_transport_ = imp.get();
            transport_ = std::move(imp);
        } else {
            transport_ = std::move(lb);
        }
    }

    SessionInfo sinfo{};
    sinfo.name = "StratumDedicatedServer";
    sinfo.region = config_.region;
    sinfo.address = transport_->local_address();
    sinfo.shard_count = shards_.shard_count();
    sinfo.max_players = config_.max_clients;
    sinfo.current_players = 0;
    sinfo.min_skill = 0;
    sinfo.max_skill = 5000;
    sinfo.avg_skill = 1200;
    sinfo.accepting_players = true;
    session_id_ = directory_.register_session(sinfo, now_sec_);

    stats_ = DedicatedServerStats{};
    stats_.shard_count = shards_.shard_count();
    stats_.budget_kbps_cap = config_.client_budget_kbps;
    stats_.bound_port = transport_->local_port();

    // Optional ambient world entities spread across shards
    if (config_.extra_world_entities > 0u) {
        const float span_x = config_.world_max.x - config_.world_min.x;
        const float span_z = config_.world_max.z - config_.world_min.z;
        for (uint32_t i = 0; i < config_.extra_world_entities; ++i) {
            const float fx = static_cast<float>((i * 73u + 19u) % 997u) / 997.0f;
            const float fz = static_cast<float>((i * 137u + 41u) % 991u) / 991.0f;
            const Float3 pos{
                config_.world_min.x + 8.0f + fx * std::max(1.0f, span_x - 16.0f),
                1.0f,
                config_.world_min.z + 8.0f + fz * std::max(1.0f, span_z - 16.0f)
            };
            const float vx = ((i & 1u) == 0u ? 1.0f : -1.0f) * (2.0f + static_cast<float>(i % 5u));
            const float vz = ((i & 2u) == 0u ? 1.0f : -1.0f) * (1.5f + static_cast<float>((i + 2u) % 4u));
            (void)spawn_world_entity(next_entity_net_id_++, pos, Float3{vx, 0.0f, vz}, 0.65f, 0u);
        }
    }

    // Spawn simulated loopback bots if requested (requires loopback mode)
    if (!config_.use_udp && config_.loopback_bot_count > 0u && loopback_hub_ != nullptr) {
        const uint32_t bot_n = std::min(config_.loopback_bot_count, config_.max_clients);
        bots_.reserve(bot_n);

        // Compute shard border centers so bots actively cross boundaries during matches.
        const float mid_x = 0.5f * (config_.world_min.x + config_.world_max.x);
        const float mid_z = 0.5f * (config_.world_min.z + config_.world_max.z);

        for (uint32_t i = 0; i < bot_n; ++i) {
            auto bot = std::make_unique<LoopbackBot>();
            bot->player_id = 5000u + i;

            MatchTicket ticket{};
            ticket.player_id = bot->player_id;
            ticket.region = config_.region;
            ticket.skill_rating = static_cast<uint16_t>(1100u + (i % 10u) * 20u);
            ticket.max_skill_delta = 500u;
            ticket.queued_at_sec = now_sec_;

            auto assign = matchmaker_.match_single_player(directory_, ticket, now_sec_, 1000ULL);
            if (!assign.has_value()) {
                continue;
            }
            bot->token = assign->token;

            LoopbackConfig bcfg = use_impairment ? LoopbackConfig{} : config_.loopback_config;
            bcfg.seed = config_.loopback_config.seed ^ (static_cast<uint64_t>(i + 1u) * 0x9e3779b97f4a7c15ULL);
            const uint16_t bot_port = static_cast<uint16_t>(20000u + (i % 40000u));
            auto bot_lb = loopback_hub_->create_endpoint(NetAddress::loopback_v4(bot_port), bcfg);
            if (use_impairment) {
                NetworkImpairmentProfile bprof = config_.impairment_profile;
                bprof.seed = config_.impairment_profile.seed ^
                             (static_cast<uint64_t>(i + 1u) * 0x9e3779b97f4a7c15ULL);
                auto bot_imp = std::make_unique<ImpairedTransport>(
                    std::move(bot_lb), bprof, ImpairmentClockMode::Simulated);
                bot_imp->set_time(now_sec_);
                bot->impaired_transport = bot_imp.get();
                bot->transport = std::move(bot_imp);
            } else {
                bot->transport = std::move(bot_lb);
            }

            // Place bots near shard seams so movement produces deterministic cross-shard handoffs.
            const float sign_x = ((i & 1u) == 0u) ? -1.0f : 1.0f;
            const float lane_z = mid_z + (static_cast<float>(i) - 0.5f * static_cast<float>(bot_n)) * 4.5f;
            bot->home_pos = Float3{mid_x + sign_x * 6.0f, 1.0f, std::clamp(lane_z, config_.world_min.z + 10.0f, config_.world_max.z - 10.0f)};
            bot->move_dir = Float3{-sign_x, 0.0f, (shards_.grid().rows() > 1u) ? (sign_x * 0.35f) : 0.0f};
            bot->speed = 14.0f + static_cast<float>(i % 4u) * 2.5f;

            (void)bot->client.connect_with_token(bot->token, transport_->local_address(), *bot->transport, now_sec_);
            bots_.push_back(std::move(bot));
        }
    }

    initialized_ = true;
    return {};
}

void DedicatedServer::shutdown() noexcept {
    initialized_ = false;
    bots_.clear();
    impaired_transport_ = nullptr;
    if (transport_) {
        transport_->close();
        transport_.reset();
    }
    loopback_hub_.reset();
    jobs_.reset();

    clients_.clear();
    addr_to_client_.clear();
    player_owned_entity_.clear();
    seen_player_ids_.clear();
    entity_physics_bodies_.clear();
    disconnected_grace_.clear();
    disconnected_grace_.shrink_to_fit();
    scratch_entities_.clear();
    scratch_entities_.shrink_to_fit();
    scratch_snapshots_.clear();
    scratch_snapshots_.shrink_to_fit();

    shards_.clear();
    interest_.clear();
    lag_comp_.clear();
    directory_.clear();
    matchmaker_.clear();
    physics_.clear();

    current_tick_ = 0;
    now_sec_ = 0.0;
    next_client_id_ = 1;
    next_entity_net_id_ = 1000;
    session_id_ = 0;
}

Result<uint32_t> DedicatedServer::spawn_world_entity(uint32_t net_id,
                                                     Float3 pos,
                                                     Float3 vel,
                                                     float radius,
                                                     uint32_t owner_client_id) {
    if (net_id == 0u) {
        net_id = next_entity_net_id_++;
    } else if (net_id >= next_entity_net_id_) {
        next_entity_net_id_ = net_id + 1u;
    }

    ShardEntityRecord rec{};
    rec.net_id = net_id;
    rec.owner_client_id = owner_client_id;
    rec.position = pos;
    rec.rotation = Quat::identity();
    rec.velocity = vel;
    rec.interest_radius = std::max(1.0f, config_.entity_interest_radius);
    rec.flags = (owner_client_id != 0u) ? NetEntityState::kFlagOwned : 0u;
    rec.last_simulated_tick = (current_tick_ > 0u) ? (current_tick_ - 1u) : 0u;

    auto sres = shards_.spawn_entity(rec);
    if (!sres.has_value()) {
        return std::unexpected(sres.error());
    }

    physics::BodyDesc bdesc{};
    bdesc.type = ecs::BodyType::Kinematic;
    bdesc.collider = physics::ColliderShape::sphere(std::max(0.25f, radius));
    bdesc.position = Vec3(pos);
    bdesc.rotation = Quat::identity();
    bdesc.linear_velocity = Vec3(vel);
    const physics::BodyHandle bh = physics_.create_body(bdesc);
    entity_physics_bodies_[net_id] = bh;

    lag_comp_.record_entity_pose(net_id, current_tick_, now_sec_,
                                 pos, Quat::identity(), vel,
                                 bdesc.collider, ecs::Entity::null(), bh, 1u);
    return net_id;
}

bool DedicatedServer::remove_world_entity(uint32_t net_id) {
    if (net_id == 0u) {
        return false;
    }
    const bool removed = shards_.remove_entity(net_id);
    auto bit = entity_physics_bodies_.find(net_id);
    if (bit != entity_physics_bodies_.end()) {
        if (physics_.is_valid_body(bit->second)) {
            physics_.destroy_body(bit->second);
        }
        entity_physics_bodies_.erase(bit);
    }
    lag_comp_.remove_entity(net_id);
    return removed;
}

NetAddress DedicatedServer::server_address() const noexcept {
    return transport_ ? transport_->local_address() : NetAddress{};
}

uint16_t DedicatedServer::bound_port() const noexcept {
    return transport_ ? transport_->local_port() : 0u;
}

void DedicatedServer::send_raw_packet(const NetAddress& dst,
                                      const PacketHeader& hdr,
                                      std::span<const uint8_t> payload) {
    if (!transport_) {
        return;
    }
    size_t sent_bytes = 0;
    if (send_packet_datagram(*transport_, dst, hdr, payload, &sent_bytes).has_value()) {
        ++stats_.packets_sent;
        stats_.bytes_sent += static_cast<uint64_t>(sent_bytes);
    }
}

void DedicatedServer::accept_client_connection(const NetAddress& src,
                                               uint32_t player_id,
                                               uint32_t requested_shard,
                                               const PacketHeader& rx_hdr) {
    auto existing_addr = addr_to_client_.find(src);
    if (existing_addr != addr_to_client_.end()) {
        auto cit = clients_.find(existing_addr->second);
        if (cit != clients_.end()) {
            if (cit->second.player_id == player_id) {
                cit->second.last_heard_sec = now_sec_;
                std::array<uint8_t, 8> reply{};
                SpanWriter sw(reply);
                (void)sw.write_u32_le(cit->second.client_id);
                (void)sw.write_u32_le(cit->second.shard_id);
                PacketHeader ph{};
                ph.type = PacketType::Accept;
                ph.sequence = cit->second.tx_seq++;
                ph.ack = cit->second.ack_rx.ack();
                ph.ack_bits = cit->second.ack_rx.ack_bits();
                send_raw_packet(src, ph, sw.written());
                return;
            }
            // Different player_id reusing a vacated ephemeral port before the prior slot timed out:
            // evict the stale slot cleanly so the new player NEVER hijacks the old session or entity!
            const uint32_t stale_cid = cit->second.client_id;
            const uint32_t stale_pid = cit->second.player_id;
            const uint32_t stale_owned = cit->second.owned_net_id;
            addr_to_client_.erase(existing_addr);
            clients_.erase(cit);
            interest_.remove_client(stale_cid);
            ++stats_.heartbeat_evictions;
            ++stats_.total_disconnects;
            if (stale_pid != 0u) {
                (void)directory_.release_slot(session_id_, stale_pid);
            }
            if (stale_owned != 0u) {
                if (stale_pid == 0u || config_.reconnect_grace_sec <= 0.0) {
                    destroy_owned_entity(stale_owned, stale_pid);
                    ++stats_.orphaned_entities_reclaimed;
                } else {
                    disconnected_grace_.push_back(DisconnectedEntityGrace{stale_pid, stale_owned, now_sec_});
                }
            }
        } else {
            addr_to_client_.erase(existing_addr);
        }
    }

    // If the same player_id is reconnecting from a new UDP port before its prior slot timed out,
    // cleanly supersede the stale slot first so evict_timed_out_clients() never destroys the live entity!
    bool superseded_active_slot = false;
    if (player_id != 0u) {
        uint32_t old_cid = 0u;
        NetAddress old_addr{};
        for (const auto& [cid_existing, cc_existing] : clients_) {
            if (cc_existing.player_id == player_id) {
                old_cid = cid_existing;
                old_addr = cc_existing.address;
                break;
            }
        }
        if (old_cid != 0u) {
            addr_to_client_.erase(old_addr);
            clients_.erase(old_cid);
            interest_.remove_client(old_cid);
            ++stats_.total_disconnects;
            superseded_active_slot = true;
        }
    }

    if (clients_.size() >= config_.max_clients) {
        return;
    }

    const uint32_t cid = next_client_id_++;
    const bool seen_before = (player_id != 0u) && !seen_player_ids_.insert(player_id).second;
    const bool has_existing_entity =
        (player_id != 0u && player_owned_entity_.find(player_id) != player_owned_entity_.end());
    const bool is_reconnect = superseded_active_slot || has_existing_entity || seen_before;
    uint32_t owned_net_id = 0;

    if (has_existing_entity || superseded_active_slot) {
        auto pit = player_owned_entity_.find(player_id);
        if (pit != player_owned_entity_.end()) {
            owned_net_id = pit->second;
            if (ShardEntityRecord* rec = shards_.find_authoritative_entity(owned_net_id)) {
                rec->owner_client_id = cid;
            } else {
                owned_net_id = 0;
            }
        }
        std::erase_if(disconnected_grace_, [player_id](const DisconnectedEntityGrace& g) {
            return g.player_id == player_id;
        });
        ++stats_.reconnect_resyncs;
    }
    if (is_reconnect) {
        ++stats_.total_reconnects;
    }
    ++stats_.total_connects;

    Float3 spawn_pos{0.0f, 1.0f, 0.0f};
    if (owned_net_id == 0u) {
        if (config_.spread_client_spawns) {
            const float span_x = std::max(1.0f, (config_.world_max.x - config_.world_min.x) - 24.0f);
            const float span_z = std::max(1.0f, (config_.world_max.z - config_.world_min.z) - 24.0f);
            const uint32_t seed_id = (player_id != 0u) ? player_id : cid;
            const float fx = static_cast<float>((seed_id * 167u + 31u) % 997u) / 997.0f;
            const float fz = static_cast<float>((seed_id * 293u + 59u) % 991u) / 991.0f;
            spawn_pos = Float3{
                config_.world_min.x + 12.0f + fx * span_x,
                1.0f,
                config_.world_min.z + 12.0f + fz * span_z
            };
        } else {
            const float mid_x = 0.5f * (config_.world_min.x + config_.world_max.x);
            const float mid_z = 0.5f * (config_.world_min.z + config_.world_max.z);
            const float sign_x = ((cid & 1u) == 0u) ? 1.0f : -1.0f;
            spawn_pos = Float3{mid_x + sign_x * 3.5f, 1.0f, mid_z + static_cast<float>(static_cast<int32_t>(cid % 9u) - 4) * 3.5f};
        }
        if (auto nres = spawn_world_entity(0u, spawn_pos, Float3{0.0f, 0.0f, 0.0f}, 0.75f, cid); nres.has_value()) {
            owned_net_id = *nres;
            if (player_id != 0u) {
                player_owned_entity_[player_id] = owned_net_id;
            }
        }
    } else if (const ShardEntityRecord* rec = shards_.find_authoritative_entity(owned_net_id)) {
        spawn_pos = rec->position;
    }

    const uint32_t auth_shard = (owned_net_id != 0u)
                                    ? shards_.authoritative_shard_of(owned_net_id)
                                    : (requested_shard % std::max<uint32_t>(1u, shards_.shard_count()));

    ConnectedClient cc{};
    cc.client_id = cid;
    cc.player_id = player_id;
    cc.owned_net_id = owned_net_id;
    cc.shard_id = (auth_shard == kInvalidShardId) ? 0u : auth_shard;
    cc.address = src;
    cc.view_position = spawn_pos;
    cc.last_heard_sec = now_sec_;
    cc.interp_delay_sec = std::max(0.0, config_.default_interp_delay_sec);
    (void)cc.ack_rx.record_received(rx_hdr.sequence);

    clients_[cid] = cc;
    addr_to_client_[src] = cid;

    ScalableClientView view{};
    view.client_id = cid;
    view.shard_id = cc.shard_id;
    view.view_position = cc.view_position;
    view.view_radius = std::max(1.0f, config_.client_view_radius);
    view.max_kbps = config_.client_budget_kbps;
    view.force_full_resync = true;
    interest_.upsert_client(view);
    if (is_reconnect) {
        interest_.reset_client_baseline(cid);
    }

    stats_.peak_clients = std::max<uint32_t>(stats_.peak_clients, static_cast<uint32_t>(clients_.size()));
    (void)directory_.update_heartbeat(session_id_, now_sec_, static_cast<uint32_t>(clients_.size()));

    std::array<uint8_t, 8> reply{};
    SpanWriter sw(reply);
    (void)sw.write_u32_le(cid);
    (void)sw.write_u32_le(cc.shard_id);
    PacketHeader ph{};
    ph.type = PacketType::Accept;
    ph.sequence = clients_[cid].tx_seq++;
    ph.ack = clients_[cid].ack_rx.ack();
    ph.ack_bits = clients_[cid].ack_rx.ack_bits();
    send_raw_packet(src, ph, sw.written());
}

void DedicatedServer::handle_packet(const NetAddress& src,
                                    const PacketHeader& hdr,
                                    std::span<const uint8_t> payload) {
    ByteReader br(payload);
    switch (hdr.type) {
        case PacketType::MatchToken: {
            MatchTokenPayload wire{};
            if (!read_match_token_payload(br, wire)) {
                ++stats_.tokens_rejected;
                return;
            }
            const uint64_t now_ms = 1000ULL + static_cast<uint64_t>(std::max(0.0, now_sec_) * 1000.0);
            if (wire.session_id != session_id_ || !matchmaker_.signer().verify_wire(wire, now_ms)) {
                ++stats_.tokens_rejected;
                return;
            }
            ++stats_.tokens_accepted;
            accept_client_connection(src, wire.player_id, wire.shard_id, hdr);
            return;
        }
        case PacketType::Connect: {
            if (config_.require_match_token) {
                ++stats_.tokens_rejected;
                return;
            }
            uint32_t player_id = 0;
            (void)br.read_u32_le(player_id);
            accept_client_connection(src, player_id, 0u, hdr);
            return;
        }
        default:
            break;
    }

    auto ait = addr_to_client_.find(src);
    if (ait == addr_to_client_.end()) {
        return;
    }
    auto cit = clients_.find(ait->second);
    if (cit == clients_.end()) {
        return;
    }
    ConnectedClient& client = cit->second;
    client.last_heard_sec = now_sec_;
    (void)client.ack_rx.record_received(hdr.sequence);
    uint32_t snap_acked = 0;
    uint32_t snap_lost = 0;
    interest_.process_client_acks(client.client_id, hdr.ack, hdr.ack_bits, &snap_acked, &snap_lost);
    stats_.snapshot_acks_received += static_cast<uint64_t>(snap_acked);
    stats_.snapshot_losses_detected += static_cast<uint64_t>(snap_lost);

    switch (hdr.type) {
        case PacketType::Heartbeat: {
            HeartbeatPayload hb{};
            if (!read_heartbeat(br, hb)) {
                return;
            }
            ++stats_.heartbeats_received;
            if (hb.is_reply == 2u) {
                interest_.reset_client_baseline(client.client_id);
                ++stats_.reconnect_resyncs;
            }
            if (hb.rtt_ms_estimate > 0u) {
                const double sample = static_cast<double>(hb.rtt_ms_estimate) * 0.001;
                if (!client.has_rtt_sample) {
                    client.srtt_sec = sample;
                    client.rttvar_sec = sample * 0.5;
                    client.has_rtt_sample = true;
                } else {
                    // RFC 6298 EWMA SRTT + RTTVAR estimator
                    constexpr double kAlpha = 0.125;
                    constexpr double kBeta = 0.25;
                    client.rttvar_sec = (1.0 - kBeta) * client.rttvar_sec +
                                        kBeta * std::abs(client.srtt_sec - sample);
                    client.srtt_sec = (1.0 - kAlpha) * client.srtt_sec + kAlpha * sample;
                }
                client.last_rtt_sec = client.srtt_sec;
            }
            HeartbeatPayload reply = hb;
            reply.client_id = client.client_id;
            reply.server_time_sec = now_sec_;
            reply.shard_id = client.shard_id;
            reply.is_reply = 1u;
            std::array<uint8_t, HeartbeatPayload::kWireSize> out_pl{};
            SpanWriter sw(out_pl);
            if (write_heartbeat(sw, reply).has_value()) {
                PacketHeader ph{};
                ph.type = PacketType::Heartbeat;
                ph.sequence = client.tx_seq++;
                ph.ack = client.ack_rx.ack();
                ph.ack_bits = client.ack_rx.ack_bits();
                send_raw_packet(src, ph, sw.written());
            }
            break;
        }
        case PacketType::Input: {
            bool applied_any = false;
            bool saw_any = false;
            while (br.remaining() > 0u) {
                ClientInputCmd cmd{};
                if (!read_input_cmd(br, cmd)) {
                    break;
                }
                saw_any = true;
                // Guard against stale / reordered inputs driving entity backwards!
                if (!client.has_input_seq || seq_greater_than(cmd.input_seq, client.last_input_seq)) {
                    client.last_input_seq = cmd.input_seq;
                    client.has_input_seq = true;
                    applied_any = true;
                    if (cmd.has_view_pos) {
                        client.view_position = cmd.view_pos;
                    }
                    if (client.owned_net_id != 0u) {
                        (void)shards_.apply_entity_input(client.owned_net_id, cmd.input_seq,
                                                         Float3{cmd.move_x, cmd.move_y, cmd.move_z});
                    }
                }
            }
            if (saw_any && !applied_any) {
                ++stats_.stale_inputs_dropped;
            }
            break;
        }
        case PacketType::Disconnect: {
            const uint32_t cid = client.client_id;
            const uint32_t pid = client.player_id;
            const uint32_t owned = client.owned_net_id;
            addr_to_client_.erase(src);
            clients_.erase(cid);
            interest_.remove_client(cid);
            ++stats_.total_disconnects;
            if (pid != 0u) {
                (void)directory_.release_slot(session_id_, pid);
            }
            if (owned != 0u) {
                destroy_owned_entity(owned, pid);
            }
            break;
        }
        default:
            break;
    }
}

void DedicatedServer::poll_incoming_packets() {
    if (!transport_) {
        return;
    }
    std::array<uint8_t, kMaxDatagramSize> buf{};
    for (int iter = 0; iter < 4096; ++iter) {
        NetAddress src{};
        auto rres = transport_->recv(src, buf);
        if (!rres.has_value() || *rres == 0u) {
            break;
        }
        ++stats_.packets_received;
        stats_.bytes_received += static_cast<uint64_t>(*rres);

        PacketHeader hdr{};
        std::span<const uint8_t> pl;
        if (decode_packet(std::span<const uint8_t>(buf.data(), *rres), hdr, pl).has_value()) {
            handle_packet(src, hdr, pl);
        }
    }
}

void DedicatedServer::destroy_owned_entity(uint32_t net_id, uint32_t player_id) {
    if (net_id != 0u) {
        (void)shards_.remove_entity(net_id);
        auto bit = entity_physics_bodies_.find(net_id);
        if (bit != entity_physics_bodies_.end()) {
            if (physics_.is_valid_body(bit->second)) {
                physics_.destroy_body(bit->second);
            }
            entity_physics_bodies_.erase(bit);
        }
        lag_comp_.remove_entity(net_id);
    }
    if (player_id != 0u) {
        auto pit = player_owned_entity_.find(player_id);
        if (pit != player_owned_entity_.end() && (net_id == 0u || pit->second == net_id)) {
            player_owned_entity_.erase(pit);
        }
    }
    std::erase_if(disconnected_grace_, [&](const DisconnectedEntityGrace& g) {
        return g.net_id == net_id || (player_id != 0u && g.player_id == player_id);
    });
}

void DedicatedServer::evict_timed_out_clients() {
    NetworkVector<uint32_t> expired;
    for (const auto& kv : clients_) {
        if ((now_sec_ - kv.second.last_heard_sec) > config_.heartbeat_timeout_sec) {
            expired.push_back(kv.first);
        }
    }
    std::sort(expired.begin(), expired.end());
    for (uint32_t cid : expired) {
        auto it = clients_.find(cid);
        if (it == clients_.end()) {
            continue;
        }
        const uint32_t pid = it->second.player_id;
        const uint32_t owned = it->second.owned_net_id;
        addr_to_client_.erase(it->second.address);
        if (pid != 0u) {
            (void)directory_.release_slot(session_id_, pid);
        }
        clients_.erase(it);
        interest_.remove_client(cid);
        ++stats_.heartbeat_evictions;
        ++stats_.total_disconnects;

        if (owned != 0u) {
            if (pid == 0u || config_.reconnect_grace_sec <= 0.0) {
                destroy_owned_entity(owned, pid);
                ++stats_.orphaned_entities_reclaimed;
            } else {
                disconnected_grace_.push_back(DisconnectedEntityGrace{pid, owned, now_sec_});
            }
        }
    }
}

void DedicatedServer::reap_expired_disconnected_entities() {
    if (disconnected_grace_.empty()) {
        return;
    }
    NetworkVector<DisconnectedEntityGrace> to_reap;
    for (const DisconnectedEntityGrace& g : disconnected_grace_) {
        if ((now_sec_ - g.evicted_at_sec) >= config_.reconnect_grace_sec) {
            to_reap.push_back(g);
        }
    }
    for (const DisconnectedEntityGrace& g : to_reap) {
        destroy_owned_entity(g.net_id, g.player_id);
        ++stats_.orphaned_entities_reclaimed;
    }
}

void DedicatedServer::step_loopback_bots(double dt_sec) {
    if (bots_.empty() || !transport_) {
        return;
    }
    const NetAddress srv_addr = transport_->local_address();
    for (size_t i = 0; i < bots_.size(); ++i) {
        LoopbackBot& bot = *bots_[i];
        if (bot.impaired_transport != nullptr) {
            bot.impaired_transport->pump(now_sec_);
        }
        bot.client.poll(*bot.transport, now_sec_);

        if (!bot.client.is_connected()) {
            // Re-send MatchToken if initial datagram was dropped under packet loss.
            if ((current_tick_ % 3u) == 0u) {
                (void)bot.client.connect_with_token(bot.token, srv_addr, *bot.transport, now_sec_);
            }
            continue;
        }

        if ((current_tick_ % 5u) == (i % 5u)) {
            (void)bot.client.send_heartbeat(*bot.transport, now_sec_);
        }

        // Oscillate across shard seams to continuously exercise 4-phase handoffs.
        const float phase = std::cos(static_cast<float>(now_sec_) * 2.2f + static_cast<float>(i) * 0.25f);
        const float dir_sign = (phase >= 0.0f) ? 1.0f : -1.0f;
        ClientInputCmd cmd{};
        cmd.input_seq = bot.input_seq++;
        cmd.client_tick = current_tick_;
        cmd.move_x = bot.move_dir.x * bot.speed * dir_sign;
        cmd.move_y = 0.0f;
        cmd.move_z = bot.move_dir.z * bot.speed * dir_sign;
        cmd.dt = static_cast<float>(dt_sec);
        (void)bot.client.send_input(cmd, *bot.transport);
        if (bot.impaired_transport != nullptr) {
            bot.impaired_transport->pump(now_sec_);
        }
    }

    // Periodically validate lag-compensated raycasts using measured/smoothed RTT + client interp delay
    if (current_tick_ >= 6u && (current_tick_ % 4u) == 0u && !bots_.empty()) {
        const size_t target_bot_idx = (current_tick_ / 4u) % bots_.size();
        const LoopbackBot& target_bot = *bots_[target_bot_idx];
        const uint32_t target_pid = target_bot.player_id;
        auto pit = player_owned_entity_.find(target_pid);
        if (pit != player_owned_entity_.end()) {
            const uint32_t target_net_id = pit->second;
            double bot_rtt = target_bot.client.measured_rtt_sec();
            if (bot_rtt <= 1e-4) {
                const uint32_t cid = target_bot.client.client_id();
                if (cid != 0u) {
                    bot_rtt = client_smoothed_rtt_sec(cid);
                }
            }
            if (bot_rtt <= 1e-4) {
                bot_rtt = config_.impairment_profile.is_active()
                              ? (config_.impairment_profile.base_latency_ms * 0.002)
                              : std::max(0.02, config_.loopback_config.base_latency_sec * 2.0);
            }
            const double interp_delay = std::max(0.0, config_.default_interp_delay_sec);
            const double total_rewind = std::clamp(bot_rtt * 0.5 + interp_delay, 0.0, config_.max_lag_comp_rewind_sec);
            HistoricalPose hist{};
            if (lag_comp_.sample_pose(target_net_id, now_sec_ - total_rewind, hist)) {
                const Vec3 aim_target(hist.position);
                const Vec3 ray_origin = aim_target + Vec3(0.0f, 0.0f, -12.0f);
                const Vec3 ray_dir = normalize(aim_target - ray_origin);
                (void)validate_hit_raycast(ray_origin, ray_dir, 40.0f, bot_rtt, 0u, interp_delay);
            }
        }
    }
}

void DedicatedServer::sync_physics_and_record_history() {
    shards_.collect_all_entities(scratch_entities_);
    std::sort(scratch_entities_.begin(), scratch_entities_.end(),
              [](const ScalableEntityState& a, const ScalableEntityState& b) {
                  return a.net_id < b.net_id;
              });
    for (const ScalableEntityState& st : scratch_entities_) {
        physics::BodyHandle bh = physics::kInvalidBody;
        auto bit = entity_physics_bodies_.find(st.net_id);
        if (bit != entity_physics_bodies_.end() && physics_.is_valid_body(bit->second)) {
            bh = bit->second;
            physics_.set_body_transform(bh, Vec3(st.position), st.rotation);
            physics_.set_linear_velocity(bh, Vec3(st.velocity));
        }
        const physics::ColliderShape col = (bh != physics::kInvalidBody)
                                               ? physics_.body_collider(bh)
                                               : physics::ColliderShape::sphere(0.75f);
        lag_comp_.record_entity_pose(st.net_id, current_tick_, now_sec_,
                                     st.position, st.rotation, st.velocity,
                                     col, ecs::Entity::null(), bh, 1u);
    }

    // Keep client views synced with their owned entity positions in deterministic client_id order.
    NetworkVector<uint32_t> sorted_cids;
    sorted_cids.reserve(clients_.size());
    for (const auto& kv : clients_) {
        sorted_cids.push_back(kv.first);
    }
    std::sort(sorted_cids.begin(), sorted_cids.end());
    for (uint32_t cid : sorted_cids) {
        auto cit = clients_.find(cid);
        if (cit == clients_.end()) continue;
        ConnectedClient& c = cit->second;
        if (c.owned_net_id != 0u) {
            if (const ShardEntityRecord* rec = shards_.find_authoritative_entity(c.owned_net_id)) {
                c.view_position = rec->position;
                c.shard_id = rec->shard_id;
            }
        }
        ScalableClientView view{};
        view.client_id = c.client_id;
        view.shard_id = c.shard_id;
        view.view_position = c.view_position;
        view.view_radius = std::max(1.0f, config_.client_view_radius);
        view.max_kbps = config_.client_budget_kbps;
        view.ack_input_seq = c.last_input_seq;
        interest_.upsert_client(view);
    }
}

void DedicatedServer::send_client_redirects() {
    std::vector<ClientRedirectPayload> redirs;
    shards_.drain_client_redirects(redirs);
    if (redirs.empty() || !transport_) {
        return;
    }

    std::array<uint8_t, ClientRedirectPayload::kWireSize> pl{};
    for (const ClientRedirectPayload& r : redirs) {
        auto cit = clients_.find(r.client_id);
        if (cit == clients_.end()) {
            continue;
        }
        cit->second.shard_id = r.to_shard_id;
        SpanWriter sw(pl);
        if (write_client_redirect(sw, r).has_value()) {
            PacketHeader ph{};
            ph.type = PacketType::ClientRedirect;
            ph.sequence = cit->second.tx_seq++;
            ph.ack = cit->second.ack_rx.ack();
            ph.ack_bits = cit->second.ack_rx.ack_bits();
            send_raw_packet(cit->second.address, ph, sw.written());
            ++stats_.client_redirects_sent;
        }
    }
}

void DedicatedServer::broadcast_snapshots(double dt_sec) {
    if (!transport_ || clients_.empty()) {
        return;
    }
    interest_.rebuild_entities(scratch_entities_);
    const ScalableEncodeStats estats = interest_.encode_snapshots(
        current_tick_, dt_sec, jobs_.get(), scratch_snapshots_);

    stats_.near_updates += estats.near_updates;
    stats_.mid_updates += estats.mid_updates;
    stats_.far_updates += estats.far_updates;
    stats_.aoi_total_pairs += estats.aoi_total_pairs;
    stats_.aoi_culled_pairs += estats.aoi_culled_pairs;
    stats_.full_scan_fallbacks += estats.full_scan_fallbacks;
    stats_.bw_throttled_packets += estats.bw_throttled_packets;
    stats_.full_state_equivalent_bytes += estats.full_state_equivalent_bytes;
    stats_.delta_encoded_bytes += estats.delta_encoded_bytes;
    stats_.avg_client_kbps = estats.avg_client_kbps;
    stats_.peak_client_kbps = std::max(stats_.peak_client_kbps, estats.max_client_kbps);
    if (!estats.all_within_budget) {
        stats_.budget_compliant = false;
    }

    for (const EncodedClientSnapshot& snap : scratch_snapshots_) {
        if (snap.datagram.empty()) {
            continue;
        }
        auto cit = clients_.find(snap.client_id);
        if (cit == clients_.end()) {
            continue;
        }
        if (transport_->send(cit->second.address, snap.datagram).has_value()) {
            ++stats_.packets_sent;
            stats_.bytes_sent += static_cast<uint64_t>(snap.datagram.size());
        }
    }
}

void DedicatedServer::tick(double dt_sec) {
    if (!initialized_) {
        return;
    }
    const double step_dt = (dt_sec > 0.0) ? dt_sec : (1.0 / static_cast<double>(config_.tick_rate_hz));
    now_sec_ += step_dt;
    ++current_tick_;
    if (loopback_hub_) {
        loopback_hub_->set_time(now_sec_);
    }
    if (impaired_transport_ != nullptr) {
        if (!config_.use_udp || config_.use_simulated_impairment_clock) {
            impaired_transport_->pump(now_sec_);
        } else {
            impaired_transport_->pump();
        }
    }

    // 1. Bots send inputs/heartbeats & consume previous server responses
    step_loopback_bots(step_dt);

    // 2. Server ingests incoming packets
    poll_incoming_packets();

    // 3. Evict silent clients past heartbeat timeout & reap expired orphaned entities
    evict_timed_out_clients();
    reap_expired_disconnected_entities();

    // 4. Advance all spatial shards + 4-phase border handoffs + ghost borders
    shards_.step_tick(current_tick_, static_cast<float>(step_dt));

    // 5. Push Phase-4 ClientRedirect packets
    send_client_redirects();

    // 6. Sync kinematic physics bodies & record 64-tick lag-compensation history
    sync_physics_and_record_history();

    // 7. Parallel per-client multi-tier snapshot encode & transmit
    broadcast_snapshots(step_dt);
    if (impaired_transport_ != nullptr) {
        if (!config_.use_udp || config_.use_simulated_impairment_clock) {
            impaired_transport_->pump(now_sec_);
        } else {
            impaired_transport_->pump();
        }
    }

    // 8. Refresh stats snapshot
    stats_.ticks_executed = current_tick_;
    stats_.shard_count = shards_.shard_count();
    stats_.active_clients = static_cast<uint32_t>(clients_.size());
    stats_.replicated_entities = shards_.total_authoritative_count();
    stats_.ghost_entities = shards_.total_ghost_count();
    stats_.handoffs_started = shards_.handoffs_started();
    stats_.handoffs_completed = shards_.handoffs_completed();
    stats_.elapsed_sim_sec = now_sec_;
    if (!clients_.empty()) {
        NetworkVector<uint32_t> sorted_cids;
        sorted_cids.reserve(clients_.size());
        for (const auto& kv : clients_) {
            sorted_cids.push_back(kv.first);
        }
        std::sort(sorted_cids.begin(), sorted_cids.end());
        double sum_scale = 0.0;
        double sum_srtt = 0.0;
        size_t counted = 0;
        size_t rtt_counted = 0;
        for (uint32_t cid : sorted_cids) {
            if (const ClientBandwidthBudget* b = interest_.client_budget(cid)) {
                sum_scale += b->congestion_scale();
                ++counted;
            }
            if (auto cit = clients_.find(cid); cit != clients_.end() && cit->second.has_rtt_sample) {
                sum_srtt += cit->second.srtt_sec * 1000.0;
                ++rtt_counted;
            }
        }
        stats_.avg_congestion_scale = (counted > 0u) ? (sum_scale / static_cast<double>(counted)) : 1.0;
        stats_.avg_srtt_ms = (rtt_counted > 0u) ? (sum_srtt / static_cast<double>(rtt_counted)) : 0.0;
    } else {
        stats_.avg_congestion_scale = 1.0;
        stats_.avg_srtt_ms = 0.0;
    }
    (void)directory_.update_heartbeat(session_id_, now_sec_, stats_.active_clients);
}

void DedicatedServer::run_ticks(uint32_t tick_count) {
    const double dt = 1.0 / static_cast<double>(config_.tick_rate_hz);
    for (uint32_t i = 0; i < tick_count; ++i) {
        tick(dt);
    }
}

LagCompRaycastResult DedicatedServer::validate_hit_raycast(Vec3 origin,
                                                           Vec3 direction,
                                                           float max_dist,
                                                           double client_rtt_sec,
                                                           uint32_t shooter_net_id,
                                                           double interp_delay_sec) {
    ++stats_.lag_comp_queries;
    const LagCompRaycastResult res = lag_comp_.rewind_and_raycast(
        origin, direction, max_dist, now_sec_, client_rtt_sec, &physics_, shooter_net_id,
        physics::QueryFilter{}, interp_delay_sec);
    if (res.hit && !res.hit_world_geometry) {
        ++stats_.lag_comp_hits;
    } else {
        ++stats_.lag_comp_rejected;
    }
    return res;
}

LagCompHitResult DedicatedServer::verify_lag_compensated_hit(const LagCompHitRequest& req) {
    ++stats_.lag_comp_queries;
    LagCompHitRequest effective = req;
    if (effective.server_time_sec == 0.0 && now_sec_ > 0.0) {
        effective.server_time_sec = now_sec_;
    }
    if (effective.current_server_tick == 0u && current_tick_ > 0u) {
        effective.current_server_tick = current_tick_;
    }
    if (effective.tick_dt_sec == 0.0 && config_.tick_rate_hz > 0.0f) {
        effective.tick_dt_sec = 1.0 / static_cast<double>(config_.tick_rate_hz);
    }
    const LagCompHitResult res = lag_comp_.verify_lag_compensated_hit(effective, &physics_);
    if (res.hit) {
        ++stats_.lag_comp_hits;
    } else {
        ++stats_.lag_comp_rejected;
    }
    return res;
}

DedicatedServerStats DedicatedServer::stats() const noexcept {
    return stats_;
}

ImpairmentTelemetry DedicatedServer::impairment_telemetry() const {
    ImpairmentTelemetry agg{};
    if (impaired_transport_ != nullptr) {
        agg.merge_from(impaired_transport_->telemetry());
    }
    for (const auto& bot : bots_) {
        if (bot && bot->impaired_transport != nullptr) {
            agg.merge_from(bot->impaired_transport->telemetry());
        }
    }
    return agg;
}

double DedicatedServer::client_smoothed_rtt_sec(uint32_t client_id) const noexcept {
    auto it = clients_.find(client_id);
    if (it == clients_.end()) {
        return 0.0;
    }
    return it->second.srtt_sec;
}

double DedicatedServer::client_rtt_var_sec(uint32_t client_id) const noexcept {
    auto it = clients_.find(client_id);
    if (it == clients_.end()) {
        return 0.0;
    }
    return it->second.rttvar_sec;
}

} // namespace stratum::network
