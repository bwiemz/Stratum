#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/interest.hpp"
#include "stratum/network/network_system.hpp"
#include "stratum/network/prediction.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/network/transport.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::network;

ecs::Entity spawn_net_entity(ecs::World& world,
                             uint32_t net_id,
                             Float3 pos,
                             Quat rot = Quat::identity(),
                             float interest_radius = 100.0f) {
    const ecs::Entity e = world.create_entity();
    ecs::TransformComponent tf{};
    tf.position = pos;
    tf.rotation = rot;
    tf.world_matrix = Mat4::trs(Vec3(pos), rot, Vec3(1.0f, 1.0f, 1.0f));
    tf.dirty = false;
    world.add_component<ecs::TransformComponent>(e, tf);

    ecs::NetworkIdentityComponent nid{};
    nid.net_id = net_id;
    nid.interest_radius = interest_radius;
    nid.replicated = true;
    world.add_component<ecs::NetworkIdentityComponent>(e, nid);
    return e;
}

float quat_dot(Quat a, Quat b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

} // namespace

STRATUM_TEST(wire_protocol_bounds_and_seq_wraparound) {
    {
        // 1. PacketHeader + NetEntityState encode/decode roundtrip (with smallest-3 quat precision)
        const Quat test_rot = Quat::from_axis_angle(normalize(Vec3(1.0f, 2.0f, -1.0f)), 1.23f);
        NetEntityState src_state{};
        src_state.net_id = 0x12345678u;
        src_state.position = {12.345f, -6.75f, 42.125f};
        src_state.rotation = test_rot;
        src_state.velocity = {1.5f, -2.25f, 0.75f};
        src_state.flags = NetEntityState::kFlagOwned | NetEntityState::kFlagSleeping;

        std::array<uint8_t, NetEntityState::kWireSize> payload_buf{};
        SpanWriter sw(payload_buf);
        STRATUM_EXPECT_TRUE(write_entity_state(sw, src_state).has_value());
        STRATUM_EXPECT_EQ(sw.offset(), NetEntityState::kWireSize);

        PacketHeader tx_hdr{};
        tx_hdr.type = PacketType::Snapshot;
        tx_hdr.sequence = 65535u;
        tx_hdr.ack = 65534u;
        tx_hdr.ack_bits = 0xA5A55A5Au;
        tx_hdr.payload_len = static_cast<uint16_t>(sw.offset());

        std::vector<uint8_t> datagram;
        STRATUM_EXPECT_TRUE(encode_packet(tx_hdr, sw.written(), datagram).has_value());
        STRATUM_EXPECT_EQ(datagram.size(), kPacketHeaderSize + NetEntityState::kWireSize);

        PacketHeader rx_hdr{};
        std::span<const uint8_t> rx_payload;
        STRATUM_EXPECT_TRUE(decode_packet(datagram, rx_hdr, rx_payload).has_value());
        STRATUM_EXPECT_EQ(rx_hdr.magic, kPacketMagic);
        STRATUM_EXPECT_EQ(rx_hdr.version, kProtocolVersion);
        STRATUM_EXPECT_EQ(static_cast<uint8_t>(rx_hdr.type), static_cast<uint8_t>(PacketType::Snapshot));
        STRATUM_EXPECT_EQ(rx_hdr.sequence, 65535u);
        STRATUM_EXPECT_EQ(rx_hdr.ack, 65534u);
        STRATUM_EXPECT_EQ(rx_hdr.ack_bits, 0xA5A55A5Au);
        STRATUM_EXPECT_EQ(rx_payload.size(), NetEntityState::kWireSize);

        ByteReader br(rx_payload);
        NetEntityState dst_state{};
        STRATUM_EXPECT_TRUE(read_entity_state(br, dst_state).has_value());
        STRATUM_EXPECT_EQ(dst_state.net_id, src_state.net_id);
        STRATUM_EXPECT_NEAR(dst_state.position.x, src_state.position.x, 1e-3);
        STRATUM_EXPECT_NEAR(dst_state.position.y, src_state.position.y, 1e-3);
        STRATUM_EXPECT_NEAR(dst_state.position.z, src_state.position.z, 1e-3);
        STRATUM_EXPECT_NEAR(dst_state.velocity.x, src_state.velocity.x, 1e-6);
        STRATUM_EXPECT_NEAR(dst_state.velocity.y, src_state.velocity.y, 1e-6);
        STRATUM_EXPECT_NEAR(dst_state.velocity.z, src_state.velocity.z, 1e-6);
        STRATUM_EXPECT_EQ(dst_state.flags, src_state.flags);
        const float qdot = std::abs(quat_dot(dst_state.rotation, test_rot));
        STRATUM_EXPECT_NEAR(qdot, 1.0, 1e-4);

        // 2. Malformed packet rejection (must return ErrorCode::NetworkError)
        auto expect_net_err = [&](std::span<const uint8_t> bad_dg) {
            PacketHeader h{};
            std::span<const uint8_t> p;
            const Status st = decode_packet(bad_dg, h, p);
            STRATUM_EXPECT_FALSE(st.has_value());
            if (!st) {
                STRATUM_EXPECT_EQ(st.error().code, ErrorCode::NetworkError);
            }
        };

        // < 16B
        const std::array<uint8_t, 15> short_dg{};
        expect_net_err(short_dg);
        expect_net_err(std::span<const uint8_t>{});

        // Wrong magic
        auto bad_magic = datagram;
        bad_magic[0] ^= 0xFFu;
        expect_net_err(bad_magic);

        // Wrong version
        auto bad_ver = datagram;
        bad_ver[4] = 99u;
        expect_net_err(bad_ver);

        // payload_len > kMaxPacketPayload (1200)
        std::vector<uint8_t> oversize(kPacketHeaderSize + kMaxPacketPayload + 1u, 0u);
        write_u32_le(oversize.data(), kPacketMagic);
        oversize[4] = kProtocolVersion;
        oversize[5] = static_cast<uint8_t>(PacketType::Snapshot);
        write_u16_le(oversize.data() + 14, static_cast<uint16_t>(kMaxPacketPayload + 1u));
        expect_net_err(oversize);

        // payload_len != datagram.size() - 16
        auto mismatch_len = datagram;
        write_u16_le(mismatch_len.data() + 14, static_cast<uint16_t>(NetEntityState::kWireSize - 1u));
        expect_net_err(mismatch_len);

        // 3. Wrap-safe 16-bit sequence comparisons across 65535 -> 0
        STRATUM_EXPECT_TRUE(seq_greater_than(0u, 65535u));
        STRATUM_EXPECT_FALSE(seq_greater_than(65535u, 0u));
        STRATUM_EXPECT_TRUE(seq_greater_than(10u, 65530u));
        STRATUM_EXPECT_FALSE(seq_greater_than(65530u, 10u));
        STRATUM_EXPECT_EQ(seq_diff(0u, 65535u), 1);
        STRATUM_EXPECT_EQ(seq_diff(65535u, 0u), -1);
        STRATUM_EXPECT_TRUE(seq_in_range(0u, 65534u, 2u));
        STRATUM_EXPECT_FALSE(seq_in_range(65533u, 65534u, 2u));
        STRATUM_EXPECT_FALSE(seq_in_range(3u, 65534u, 2u));

        // AckTracker across wraparound
        AckTracker ack_rx;
        STRATUM_EXPECT_TRUE(ack_rx.record_received(65534u));
        STRATUM_EXPECT_TRUE(ack_rx.record_received(65535u));
        STRATUM_EXPECT_TRUE(ack_rx.record_received(0u));
        STRATUM_EXPECT_FALSE(ack_rx.record_received(65535u)); // duplicate
        STRATUM_EXPECT_EQ(ack_rx.ack(), 0u);
        STRATUM_EXPECT_EQ(ack_rx.ack_bits() & 0b11u, 0b11u);

        // ReliableChannel in-flight cap (<= 64)
        ReliableChannel rchan;
        const std::array<uint8_t, 4> msg{1, 2, 3, 4};
        for (size_t i = 0; i < kMaxReliableInFlight; ++i) {
            STRATUM_EXPECT_TRUE(rchan.enqueue(PacketType::Reliable, msg, 0.0).has_value());
        }
        auto overflow_res = rchan.enqueue(PacketType::Reliable, msg, 0.0);
        STRATUM_EXPECT_FALSE(overflow_res.has_value());
        if (!overflow_res) {
            STRATUM_EXPECT_EQ(overflow_res.error().code, ErrorCode::NetworkError);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(udp_loopback_handshake_replication_and_disconnect_cleanup) {
    {
        UdpTransport server_tx;
        UdpTransport client_tx;
        STRATUM_EXPECT_TRUE(server_tx.bind(NetAddress::loopback_v4(0)).has_value());
        STRATUM_EXPECT_TRUE(client_tx.bind(NetAddress::loopback_v4(0)).has_value());
        STRATUM_EXPECT_TRUE(server_tx.is_open());
        STRATUM_EXPECT_TRUE(client_tx.is_open());
        STRATUM_EXPECT_NE(server_tx.local_port(), 0u);
        STRATUM_EXPECT_NE(client_tx.local_port(), 0u);

        ReplicationServer::Config scfg{};
        scfg.idle_timeout_sec = 0.4f;
        scfg.rtt_resend_sec = 0.02;
        ReplicationServer server(scfg);
        ReplicationClient client(0.0); // zero jitter buffer for immediate sample

        ecs::World server_world;
        ecs::World client_world;
        const Quat crate_rot = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.7f);
        const ecs::Entity srv_ent = spawn_net_entity(server_world, 101u, {3.0f, 1.5f, -4.0f}, crate_rot);

        double t = 0.0;
        STRATUM_EXPECT_TRUE(client.connect(server_tx.local_address(), t, client_tx).has_value());

        for (int i = 0; i < 60 && !client.is_connected(); ++i) {
            t += 0.01;
            server.tick(t, server_world, server_tx);
            client.poll(t, client_tx);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(client.is_connected());
        STRATUM_EXPECT_NE(client.client_id(), 0u);
        STRATUM_EXPECT_EQ(server.client_count(), 1u);

        for (int i = 0; i < 10; ++i) {
            t += 0.02;
            server.tick(t, server_world, server_tx);
            client.poll(t, client_tx);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(client.has_received_snapshot());
        client.apply_to_world(t, client_world);

        bool found_101 = false;
        client_world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
            [&](ecs::Entity, const ecs::NetworkIdentityComponent& nid, const ecs::TransformComponent& tf) {
                if (nid.net_id == 101u) {
                    found_101 = true;
                    STRATUM_EXPECT_NEAR(tf.position.x, 3.0f, 1e-2);
                    STRATUM_EXPECT_NEAR(tf.position.y, 1.5f, 1e-2);
                    STRATUM_EXPECT_NEAR(tf.position.z, -4.0f, 1e-2);
                    STRATUM_EXPECT_NEAR(std::abs(quat_dot(tf.rotation, crate_rot)), 1.0, 1e-3);
                }
            });
        STRATUM_EXPECT_TRUE(found_101);

        // Move entity on server and verify update replicates over UDP
        if (auto* tf = server_world.get<ecs::TransformComponent>(srv_ent)) {
            tf->position = {8.5f, 2.0f, 1.0f};
        }
        for (int i = 0; i < 10; ++i) {
            t += 0.02;
            server.tick(t, server_world, server_tx);
            client.poll(t, client_tx);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        client.apply_to_world(t, client_world);

        bool updated_101 = false;
        client_world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
            [&](ecs::Entity, const ecs::NetworkIdentityComponent& nid, const ecs::TransformComponent& tf) {
                if (nid.net_id == 101u) {
                    updated_101 = true;
                    STRATUM_EXPECT_NEAR(tf.position.x, 8.5f, 1e-2);
                    STRATUM_EXPECT_NEAR(tf.position.y, 2.0f, 1e-2);
                    STRATUM_EXPECT_NEAR(tf.position.z, 1.0f, 1e-2);
                }
            });
        STRATUM_EXPECT_TRUE(updated_101);

        // Explicit disconnect cleanup
        STRATUM_EXPECT_TRUE(client.disconnect(t, client_tx).has_value());
        for (int i = 0; i < 10 && server.client_count() > 0; ++i) {
            t += 0.01;
            server.receive_packets(t, server_tx);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_EQ(server.client_count(), 0u);
        STRATUM_EXPECT_FALSE(client.is_connected());

        // Idle timeout cleanup for silent UDP client
        UdpTransport idle_tx;
        STRATUM_EXPECT_TRUE(idle_tx.bind(NetAddress::loopback_v4(0)).has_value());
        ReplicationClient idle_client(0.0);
        STRATUM_EXPECT_TRUE(idle_client.connect(server_tx.local_address(), t, idle_tx).has_value());
        for (int i = 0; i < 40 && !idle_client.is_connected(); ++i) {
            t += 0.01;
            server.tick(t, server_world, server_tx);
            idle_client.poll(t, idle_tx);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_EQ(server.client_count(), 1u);

        // Drain any final handshake ACK so the OS socket buffer is empty before silence
        t += 0.02;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        server.tick(t, server_world, server_tx);
        STRATUM_EXPECT_EQ(server.client_count(), 1u);

        // Advance past idle_timeout_sec (0.4s) without client packets
        t += 0.6;
        server.tick(t, server_world, server_tx);
        STRATUM_EXPECT_EQ(server.client_count(), 0u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(lossy_loopback_reliable_delta_and_interpolation) {
    {
        LoopbackConfig lossy_cfg{};
        lossy_cfg.base_latency_sec = 0.015;
        lossy_cfg.jitter_sec = 0.005;
        lossy_cfg.drop_rate = 0.25f;
        lossy_cfg.seed = 0x123456789ABCDEF0ULL;

        auto [srv_tx, cli_tx] = LoopbackTransport::create_pair(lossy_cfg, lossy_cfg);
        auto hub = srv_tx->hub();

        ReplicationServer::Config scfg{};
        scfg.rtt_resend_sec = 0.03;
        scfg.idle_timeout_sec = 10.0f;
        ReplicationServer server(scfg);
        ReplicationClient client(0.04); // 40ms jitter buffer

        ecs::World srv_world;
        ecs::World cli_world;
        const ecs::Entity mover = spawn_net_entity(srv_world, 1u, {0.0f, 0.0f, 0.0f});
        spawn_net_entity(srv_world, 2u, {5.0f, 0.0f, 0.0f});

        STRATUM_EXPECT_TRUE(client.connect(srv_tx->local_address(), hub->now_sec(), *cli_tx).has_value());
        for (int i = 0; i < 100 && !client.is_connected(); ++i) {
            hub->advance_time(0.02);
            const double now = hub->now_sec();
            server.tick(now, srv_world, *srv_tx);
            client.poll(now, *cli_tx);
        }
        STRATUM_EXPECT_TRUE(client.is_connected());

        // Reliable control message delivery under 25% packet loss
        const std::vector<uint8_t> ctrl_msg{0xCA, 0xFE, 0xBA, 0xBE, 0x42};
        STRATUM_EXPECT_TRUE(server.send_reliable(client.client_id(), ctrl_msg, hub->now_sec(), *srv_tx).has_value());

        std::vector<uint8_t> popped;
        bool got_reliable = false;
        for (int i = 0; i < 100; ++i) {
            hub->advance_time(0.02);
            const double now = hub->now_sec();
            server.tick(now, srv_world, *srv_tx);
            client.poll(now, *cli_tx);
            if (client.pop_reliable_message(popped)) {
                got_reliable = true;
                break;
            }
        }
        STRATUM_EXPECT_TRUE(got_reliable);
        STRATUM_EXPECT_TRUE(popped == ctrl_msg);

        // Switch to lossless zero-latency to deterministically verify delta compression skip
        hub->set_config(srv_tx->local_address(), LoopbackConfig{});
        hub->set_config(cli_tx->local_address(), LoopbackConfig{});

        // Establish baseline ack for static state
        for (int i = 0; i < 6; ++i) {
            hub->advance_time(0.02);
            const double now = hub->now_sec();
            server.tick(now, srv_world, *srv_tx);
            client.poll(now, *cli_tx);
        }
        // Unchanged entities should be skipped (0 entities sent in delta snapshot)
        hub->advance_time(0.02);
        server.tick(hub->now_sec(), srv_world, *srv_tx);
        STRATUM_EXPECT_EQ(server.last_snapshot_entities_sent(), 0u);

        // Move only entity 1; entity 2 stays sleeping/unchanged -> only 1 entity sent in delta
        for (int step = 1; step <= 5; ++step) {
            if (auto* tf = srv_world.get<ecs::TransformComponent>(mover)) {
                tf->position.x = static_cast<float>(step) * 2.0f;
            }
            hub->advance_time(0.05);
            const double now = hub->now_sec();
            server.tick(now, srv_world, *srv_tx);
            STRATUM_EXPECT_EQ(server.last_snapshot_entities_sent(), 1u);
            client.poll(now, *cli_tx);
        }

        // Sample interpolator slightly behind latest tick -> smooth intermediate position
        const double render_t = hub->now_sec();
        client.apply_to_world(render_t, cli_world);
        bool saw_interp = false;
        cli_world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
            [&](ecs::Entity, const ecs::NetworkIdentityComponent& nid, const ecs::TransformComponent& tf) {
                if (nid.net_id == 1u) {
                    saw_interp = true;
                    STRATUM_EXPECT_TRUE(tf.position.x > 6.0f && tf.position.x < 10.0f);
                }
            });
        STRATUM_EXPECT_TRUE(saw_interp);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(spatial_interest_management_and_mtu_budget) {
    {
        // 1. Direct InterestManager spatial filtering & MTU budget
        InterestManager mgr(32.0f);
        std::vector<InterestEntity> entities;
        entities.push_back(InterestEntity{.net_id = 1u, .position = {10.0f, 0.0f, 0.0f}, .interest_radius = 20.0f, .base_priority = 2.0f});
        entities.push_back(InterestEntity{.net_id = 2u, .position = {65.0f, 0.0f, 0.0f}, .interest_radius = 20.0f, .base_priority = 1.0f});
        entities.push_back(InterestEntity{.net_id = 3u, .position = {500.0f, 0.0f, 0.0f}, .interest_radius = 20.0f, .base_priority = 10.0f});
        for (uint32_t i = 10u; i < 60u; ++i) {
            entities.push_back(InterestEntity{
                .net_id = i,
                .position = {static_cast<float>(i - 10u) * 0.5f, 0.0f, 5.0f},
                .interest_radius = 20.0f,
                .base_priority = 1.0f
            });
        }
        mgr.rebuild(entities);

        const InterestClient client{.client_id = 1u, .view_position = {0.0f, 0.0f, 0.0f}, .view_radius = 50.0f};
        std::vector<uint32_t> out_ids;
        mgr.query_relevant(client, kMaxPacketPayload, out_ids, NetEntityState::kWireSize);

        const size_t max_mtu_entities = kMaxPacketPayload / NetEntityState::kWireSize;
        STRATUM_EXPECT_TRUE(!out_ids.empty());
        STRATUM_EXPECT_TRUE(out_ids.size() <= max_mtu_entities);
        STRATUM_EXPECT_TRUE(out_ids.size() * NetEntityState::kWireSize <= kMaxPacketPayload);

        std::unordered_set<uint32_t> id_set(out_ids.begin(), out_ids.end());
        STRATUM_EXPECT_TRUE(id_set.contains(1u));
        STRATUM_EXPECT_FALSE(id_set.contains(3u)); // out of range (500 > 20 + 50)

        // Query without MTU congestion for net_id 1 and 2 vs 3
        std::vector<InterestEntity> small_set{entities[0], entities[1], entities[2]};
        mgr.rebuild(small_set);
        mgr.query_relevant(client, kMaxPacketPayload, out_ids, NetEntityState::kWireSize);
        STRATUM_EXPECT_EQ(out_ids.size(), 2u);
        STRATUM_EXPECT_TRUE(std::find(out_ids.begin(), out_ids.end(), 1u) != out_ids.end());
        STRATUM_EXPECT_TRUE(std::find(out_ids.begin(), out_ids.end(), 2u) != out_ids.end());
        STRATUM_EXPECT_TRUE(std::find(out_ids.begin(), out_ids.end(), 3u) == out_ids.end());

        // 2. End-to-end ReplicationServer interest filtering per client view
        auto hub = std::make_shared<LoopbackHub>();
        auto srv_tx = hub->create_endpoint(NetAddress::loopback_v4(9000));
        auto cli_a_tx = hub->create_endpoint(NetAddress::loopback_v4(9001));
        auto cli_b_tx = hub->create_endpoint(NetAddress::loopback_v4(9002));

        ReplicationServer::Config scfg{};
        scfg.default_view_radius = 40.0f;
        ReplicationServer server(scfg);
        ReplicationClient cli_a(0.0);
        ReplicationClient cli_b(0.0);

        ecs::World srv_world;
        spawn_net_entity(srv_world, 201u, {5.0f, 0.0f, 0.0f}, Quat::identity(), 10.0f);
        spawn_net_entity(srv_world, 202u, {1000.0f, 0.0f, 0.0f}, Quat::identity(), 10.0f);

        STRATUM_EXPECT_TRUE(cli_a.connect(srv_tx->local_address(), 0.0, *cli_a_tx, {0.0f, 0.0f, 0.0f}, 40.0f).has_value());
        STRATUM_EXPECT_TRUE(cli_b.connect(srv_tx->local_address(), 0.0, *cli_b_tx, {1000.0f, 0.0f, 0.0f}, 40.0f).has_value());

        for (int i = 0; i < 15; ++i) {
            hub->advance_time(0.02);
            const double now = hub->now_sec();
            server.tick(now, srv_world, *srv_tx);
            cli_a.poll(now, *cli_a_tx);
            cli_b.poll(now, *cli_b_tx);
        }

        STRATUM_EXPECT_TRUE(cli_a.is_connected());
        STRATUM_EXPECT_TRUE(cli_b.is_connected());
        STRATUM_EXPECT_TRUE(cli_a.latest_authoritative_state(201u) != nullptr);
        STRATUM_EXPECT_TRUE(cli_a.latest_authoritative_state(202u) == nullptr);
        STRATUM_EXPECT_TRUE(cli_b.latest_authoritative_state(202u) != nullptr);
        STRATUM_EXPECT_TRUE(cli_b.latest_authoritative_state(201u) == nullptr);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(client_prediction_reconciliation_and_wraparound) {
    {
        PredictionController pred;
        PredictionState state{};

        // Record 6 inputs crossing 16-bit sequence wraparound: 65533..2
        const std::array<uint16_t, 6> seqs{65533u, 65534u, 65535u, 0u, 1u, 2u};
        std::vector<PredictionState> recorded_states;
        for (size_t i = 0; i < seqs.size(); ++i) {
            ClientInputCmd cmd{};
            cmd.input_seq = seqs[i];
            cmd.client_tick = static_cast<uint32_t>(i + 1);
            cmd.move_x = 1.0f;
            cmd.dt = 1.0f / 60.0f;
            state = PredictionController::default_step(state, cmd);
            pred.record_input(seqs[i], cmd, state);
            recorded_states.push_back(state);
        }

        STRATUM_EXPECT_EQ(pred.unacked_count(), 6u);
        STRATUM_EXPECT_EQ(pred.oldest_unacked_seq(), 65533u);
        STRATUM_EXPECT_EQ(pred.latest_input_seq(), 2u);

        // Stale & out-of-window ACKs must be rejected
        const ReconcileResult stale = pred.reconcile(ServerSnapshot{.ack_input_seq = 65530u});
        STRATUM_EXPECT_FALSE(stale.accepted);
        const ReconcileResult future_ack = pred.reconcile(ServerSnapshot{.ack_input_seq = 5u});
        STRATUM_EXPECT_FALSE(future_ack.accepted);
        STRATUM_EXPECT_EQ(pred.unacked_count(), 6u);

        // Matching prediction at seq 65535 -> no misprediction, 3 unacked remain (0, 1, 2)
        const ReconcileResult exact = pred.reconcile(ServerSnapshot{
            .ack_input_seq = 65535u,
            .auth_position = recorded_states[2].position,
            .auth_velocity = recorded_states[2].velocity
        });
        STRATUM_EXPECT_TRUE(exact.accepted);
        STRATUM_EXPECT_FALSE(exact.mispredicted);
        STRATUM_EXPECT_EQ(pred.unacked_count(), 3u);
        STRATUM_EXPECT_EQ(pred.oldest_unacked_seq(), 0u);

        // Misprediction at wrapped seq 0 (+0.5m X correction) -> rewind + replay seqs 1 and 2
        const Vec3 corrected_pos = recorded_states[3].position + Vec3(0.5f, 0.0f, 0.0f);
        const ReconcileResult mispred = pred.reconcile(ServerSnapshot{
            .ack_input_seq = 0u,
            .auth_position = corrected_pos,
            .auth_velocity = recorded_states[3].velocity
        });
        STRATUM_EXPECT_TRUE(mispred.accepted);
        STRATUM_EXPECT_TRUE(mispred.mispredicted);
        STRATUM_EXPECT_TRUE(mispred.error_distance >= 0.49f);
        STRATUM_EXPECT_EQ(mispred.replayed_count, 2u);
        STRATUM_EXPECT_EQ(pred.unacked_count(), 2u);

        // Final position must equal server corrected_pos + exact replay of inputs 1 and 2
        PredictionState expected = {.position = corrected_pos, .velocity = recorded_states[3].velocity};
        for (uint16_t rseq : {uint16_t(1u), uint16_t(2u)}) {
            const PredictionEntry* e = pred.find_entry(rseq);
            STRATUM_EXPECT_TRUE(e != nullptr);
            if (e) expected = PredictionController::default_step(expected, e->cmd);
        }
        STRATUM_EXPECT_NEAR(mispred.final_state.position.x, expected.position.x, 1e-4);
        STRATUM_EXPECT_NEAR(mispred.final_state.position.y, expected.position.y, 1e-4);
        STRATUM_EXPECT_NEAR(mispred.final_state.position.z, expected.position.z, 1e-4);

        // Ring buffer capacity wrap (128+ inputs)
        pred.reset();
        PredictionState ring_s{};
        for (uint32_t i = 0; i < 140; ++i) {
            ClientInputCmd cmd{};
            cmd.input_seq = static_cast<uint16_t>(i + 1u);
            cmd.move_x = 1.0f;
            cmd.dt = 1.0f / 60.0f;
            ring_s = PredictionController::default_step(ring_s, cmd);
            pred.record_input(cmd.input_seq, cmd, ring_s);
        }
        STRATUM_EXPECT_EQ(pred.unacked_count(), PredictionController::kRingCapacity);

        // NetworkSystem end-to-end integration + clean shutdown
        auto [net_srv_tx, net_cli_tx] = LoopbackTransport::create_pair();
        const NetAddress srv_addr = net_srv_tx->local_address();
        auto net_hub = net_srv_tx->hub();

        NetworkSystem net_srv;
        NetworkSystem net_cli;
        NetworkConfig ncfg{};
        ncfg.role = NetworkRole::Server;
        STRATUM_EXPECT_TRUE(net_srv.init_server(std::move(net_srv_tx), ncfg).has_value());
        ncfg.role = NetworkRole::Client;
        STRATUM_EXPECT_TRUE(net_cli.init_client(std::move(net_cli_tx), srv_addr, ncfg).has_value());

        ecs::World sw;
        ecs::World cw;
        spawn_net_entity(sw, 50u, {0.0f, 0.0f, 0.0f});
        const ecs::Entity cli_ent = spawn_net_entity(cw, 50u, {0.0f, 0.0f, 0.0f});
        net_cli.set_predicted_entity(cli_ent, 50u);

        for (int i = 0; i < 10; ++i) {
            net_hub->advance_time(0.05);
            net_srv.update(sw, 0.05f);
            net_cli.update(cw, 0.05f);
        }
        STRATUM_EXPECT_TRUE(net_cli.is_connected());

        ClientInputCmd local_cmd{};
        local_cmd.move_x = 1.0f;
        local_cmd.dt = 1.0f / 60.0f;
        STRATUM_EXPECT_TRUE(net_cli.submit_local_input(local_cmd, cw).has_value());
        const auto* cli_tf = cw.get<ecs::TransformComponent>(cli_ent);
        STRATUM_EXPECT_TRUE(cli_tf != nullptr && cli_tf->position.x > 0.0f);

        net_cli.shutdown();
        net_srv.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(regression_forged_snapshot_count_no_alloc_spike) {
    {
        auto [srv_tx, cli_tx] = LoopbackTransport::create_pair();
        auto hub = srv_tx->hub();
        ReplicationServer server;
        ReplicationClient client(0.0);
        ecs::World srv_world;

        STRATUM_EXPECT_TRUE(client.connect(srv_tx->local_address(), 0.0, *cli_tx).has_value());
        for (int i = 0; i < 10 && !client.is_connected(); ++i) {
            hub->advance_time(0.02);
            server.tick(hub->now_sec(), srv_world, *srv_tx);
            client.poll(hub->now_sec(), *cli_tx);
        }
        STRATUM_EXPECT_TRUE(client.is_connected());

        // Forge a 30-byte Snapshot packet: 16B PacketHeader + 14B SnapshotHeader
        // with entity_count=65535, removed_count=65535 (14B payload)
        std::array<uint8_t, SnapshotHeader::kWireSize> snap_hdr_buf{};
        SpanWriter sw(snap_hdr_buf);
        SnapshotHeader sh{};
        sh.server_tick = 99u;
        sh.baseline_tick = 0u;
        sh.ack_input_seq = 0u;
        sh.entity_count = 65535u;
        sh.removed_count = 65535u;
        STRATUM_EXPECT_TRUE(write_snapshot_header(sw, sh).has_value());

        PacketHeader ph{};
        ph.type = PacketType::Snapshot;
        ph.sequence = 50u;
        ph.ack = 1u;
        ph.ack_bits = 1u;
        ph.payload_len = static_cast<uint16_t>(SnapshotHeader::kWireSize);

        std::vector<uint8_t> forged_dg;
        STRATUM_EXPECT_TRUE(encode_packet(ph, snap_hdr_buf, forged_dg).has_value());
        STRATUM_EXPECT_EQ(forged_dg.size(), 30u);

        const uint32_t tick_before = client.last_server_tick();
        const uint64_t net_bytes_before = MemoryTracker::stats(MemoryTag::Network).current_bytes;
        STRATUM_EXPECT_TRUE(srv_tx->send(cli_tx->local_address(), forged_dg).has_value());
        hub->advance_time(0.01);
        client.poll(hub->now_sec(), *cli_tx);
        const uint64_t net_bytes_after = MemoryTracker::stats(MemoryTag::Network).current_bytes;

        STRATUM_EXPECT_EQ(client.last_server_tick(), tick_before);
        STRATUM_EXPECT_NE(client.last_server_tick(), 99u);
        STRATUM_EXPECT_TRUE(net_bytes_after <= net_bytes_before + 16384ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0u);
}

STRATUM_TEST(udp_keeps_receiving_after_peers_closed_their_ports) {
    UdpTransport server;
    UdpTransport live_peer;
    STRATUM_EXPECT_TRUE(server.bind(NetAddress::loopback_v4(0u)).has_value());
    STRATUM_EXPECT_TRUE(live_peer.bind(NetAddress::loopback_v4(0u)).has_value());

    std::vector<NetAddress> closed_ports;
    for (int i = 0; i < 8; ++i) {
        UdpTransport gone;
        STRATUM_EXPECT_TRUE(gone.bind(NetAddress::loopback_v4(0u)).has_value());
        closed_ports.push_back(gone.local_address());
    }

    // Winsock reports each datagram sent to a closed port as an error of a later receive call on the same socket.
    const std::array<uint8_t, 3> payload{1u, 2u, 3u};
    for (const NetAddress& dst : closed_ports) {
        (void)server.send(dst, payload);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    STRATUM_EXPECT_TRUE(live_peer.send(server.local_address(), payload).has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    std::array<uint8_t, 64> buf{};
    NetAddress src{};
    const auto received = server.recv(src, buf);
    STRATUM_EXPECT_TRUE(received.has_value() && *received == payload.size());
    STRATUM_EXPECT_TRUE(src == live_peer.local_address());

    // A datagram larger than the buffer is cut to its size on every platform.
    std::array<uint8_t, 2> small{};
    STRATUM_EXPECT_TRUE(live_peer.send(server.local_address(), payload).has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto cut = server.recv(src, small);
    STRATUM_EXPECT_TRUE(cut.has_value() && *cut == small.size());
    STRATUM_EXPECT_EQ(small[1], payload[1]);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
