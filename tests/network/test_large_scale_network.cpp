#include "stratum/core/job_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/lag_compensation.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/scalable_interest.hpp"
#include "stratum/network/shard.hpp"
#include "stratum/network/transport.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace stratum;
using namespace stratum::network;

float quat_dot_abs(Quat a, Quat b) noexcept {
    return std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w);
}

} // namespace

STRATUM_TEST(r33_protocol_extensions_roundtrip_and_bounds) {
    {
        std::array<uint8_t, kMaxPacketPayload> payload{};
        std::array<uint8_t, kMaxDatagramSize> dg{};
        size_t dg_len = 0;

        // 1. HandoffPrepare
        HandoffPreparePayload prep{};
        prep.handoff_id = 0x1122334455667788ULL;
        prep.net_id = 42u;
        prep.source_shard_id = 1u;
        prep.target_shard_id = 2u;
        prep.transfer_tick = 1234u;
        prep.owner_client_id = 77u;
        prep.accepted = 1u;
        {
            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_handoff_prepare(sw, prep).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), HandoffPreparePayload::kWireSize);
            PacketHeader ph{};
            ph.type = PacketType::HandoffPrepare;
            ph.sequence = 10u;
            STRATUM_EXPECT_TRUE(encode_packet(ph, sw.written(), dg, dg_len).has_value());
            PacketHeader rx_hdr{};
            std::span<const uint8_t> rx_pl;
            STRATUM_EXPECT_TRUE(decode_packet(std::span<const uint8_t>(dg.data(), dg_len), rx_hdr, rx_pl).has_value());
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(rx_hdr.type), static_cast<uint8_t>(PacketType::HandoffPrepare));
            ByteReader br(rx_pl);
            HandoffPreparePayload out{};
            STRATUM_EXPECT_TRUE(read_handoff_prepare(br, out).has_value());
            STRATUM_EXPECT_EQ(out.handoff_id, prep.handoff_id);
            STRATUM_EXPECT_EQ(out.net_id, prep.net_id);
            STRATUM_EXPECT_EQ(out.source_shard_id, prep.source_shard_id);
            STRATUM_EXPECT_EQ(out.target_shard_id, prep.target_shard_id);
            STRATUM_EXPECT_EQ(out.transfer_tick, prep.transfer_tick);
            STRATUM_EXPECT_EQ(out.owner_client_id, prep.owner_client_id);
            STRATUM_EXPECT_EQ(out.accepted, prep.accepted);
        }

        // 2. HandoffState
        HandoffStatePayload hs{};
        hs.handoff_id = 999ULL;
        hs.net_id = 500u;
        hs.source_shard_id = 0u;
        hs.target_shard_id = 3u;
        hs.transfer_tick = 88u;
        hs.last_simulated_tick = 88u;
        hs.sim_tick_count = 88u;
        hs.owner_client_id = 12u;
        hs.last_input_seq = 4321u;
        hs.flags = NetEntityState::kFlagOwned;
        hs.dirty_mask = 0x5Au;
        hs.interest_radius = 150.0f;
        hs.position = {12.5f, 3.25f, -44.75f};
        hs.rotation = Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), 0.85f);
        hs.velocity = {18.5f, -1.25f, 4.5f};
        hs.angular_velocity = {0.1f, 1.5f, -0.25f};
        hs.custom_state = 0xCAFEBABEu;
        {
            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_handoff_state(sw, hs).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), HandoffStatePayload::kWireSize);
            PacketHeader ph{};
            ph.type = PacketType::HandoffState;
            STRATUM_EXPECT_TRUE(encode_packet(ph, sw.written(), dg, dg_len).has_value());
            PacketHeader rx_hdr{};
            std::span<const uint8_t> rx_pl;
            STRATUM_EXPECT_TRUE(decode_packet(std::span<const uint8_t>(dg.data(), dg_len), rx_hdr, rx_pl).has_value());
            ByteReader br(rx_pl);
            HandoffStatePayload out{};
            STRATUM_EXPECT_TRUE(read_handoff_state(br, out).has_value());
            STRATUM_EXPECT_EQ(out.last_input_seq, hs.last_input_seq);
            STRATUM_EXPECT_EQ(out.sim_tick_count, hs.sim_tick_count);
            STRATUM_EXPECT_NEAR(out.velocity.x, hs.velocity.x, 1e-6);
            STRATUM_EXPECT_NEAR(out.angular_velocity.y, hs.angular_velocity.y, 1e-6);
            STRATUM_EXPECT_NEAR(quat_dot_abs(out.rotation, hs.rotation), 1.0, 1e-6);
            STRATUM_EXPECT_EQ(out.custom_state, hs.custom_state);
        }

        // 3. HandoffCommit + ClientRedirect + Heartbeat + MatchToken
        {
            HandoffCommitPayload hc{777ULL, 500u, 0u, 3u, 88u, 1u};
            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_handoff_commit(sw, hc).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), HandoffCommitPayload::kWireSize);
            ByteReader br(sw.written());
            HandoffCommitPayload out{};
            STRATUM_EXPECT_TRUE(read_handoff_commit(br, out).has_value());
            STRATUM_EXPECT_EQ(out.commit_tick, 88u);
            STRATUM_EXPECT_EQ(out.committed, 1u);
        }
        {
            ClientRedirectPayload cr{};
            cr.handoff_id = 777ULL;
            cr.client_id = 12u;
            cr.net_id = 500u;
            cr.from_shard_id = 0u;
            cr.to_shard_id = 3u;
            set_redirect_payload_address(cr, NetAddress::loopback_v4(19003u));
            cr.effective_tick = 89u;
            cr.session_nonce = 0xDEADBEEFULL;
            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_client_redirect(sw, cr).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), ClientRedirectPayload::kWireSize);
            ByteReader br(sw.written());
            ClientRedirectPayload out{};
            STRATUM_EXPECT_TRUE(read_client_redirect(br, out).has_value());
            STRATUM_EXPECT_EQ(redirect_payload_to_address(out), NetAddress::loopback_v4(19003u));
            STRATUM_EXPECT_EQ(out.effective_tick, 89u);
            STRATUM_EXPECT_EQ(out.session_nonce, cr.session_nonce);
        }
        {
            HeartbeatPayload hb{12u, 99u, 12.345, 12.395, 2u, 50u, 1u};
            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_heartbeat(sw, hb).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), HeartbeatPayload::kWireSize);
            ByteReader br(sw.written());
            HeartbeatPayload out{};
            STRATUM_EXPECT_TRUE(read_heartbeat(br, out).has_value());
            STRATUM_EXPECT_NEAR(out.client_time_sec, 12.345, 1e-9);
            STRATUM_EXPECT_NEAR(out.server_time_sec, 12.395, 1e-9);
            STRATUM_EXPECT_EQ(out.rtt_ms_estimate, 50u);
        }
        {
            MatchToken tok{};
            tok.session_id = 404ULL;
            tok.issued_at_ms = 1000ULL;
            tok.expires_at_ms = 31000ULL;
            tok.player_id = 9001u;
            tok.shard_id = 1u;
            tok.skill_rating = 1550u;
            tok.region = "eu-west";
            MatchTokenSigner signer("test-secret-key");
            signer.sign(tok);

            SpanWriter sw(payload);
            STRATUM_EXPECT_TRUE(write_match_token_payload(sw, tok.to_wire_payload()).has_value());
            STRATUM_EXPECT_EQ(sw.offset(), MatchTokenPayload::kWireSize);
            ByteReader br(sw.written());
            MatchTokenPayload wire_out{};
            STRATUM_EXPECT_TRUE(read_match_token_payload(br, wire_out).has_value());
            STRATUM_EXPECT_TRUE(signer.verify_wire(wire_out, 5000ULL));

            // Truncated payload must cleanly fail with NetworkError
            ByteReader trunc_br(sw.written().subspan(0, 10u));
            MatchTokenPayload bad_out{};
            STRATUM_EXPECT_FALSE(read_match_token_payload(trunc_br, bad_out).has_value());
        }

        // Invalid PacketType > SnapshotLwc rejected
        std::array<uint8_t, kPacketHeaderSize> bad_hdr{};
        write_u32_le(bad_hdr.data(), kPacketMagic);
        bad_hdr[4] = kProtocolVersion;
        bad_hdr[5] = static_cast<uint8_t>(PacketType::SnapshotLwc) + 1u;
        PacketHeader parsed{};
        STRATUM_EXPECT_FALSE(decode_packet_header(bad_hdr, parsed).has_value());
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scalable_interest_256_clients_2048_entities_tsan_budget_lod_and_starvation) {
    {
        constexpr uint32_t kClients = 256u;
        constexpr uint32_t kEntities = 2048u;
        constexpr uint32_t kTicks = 40u; // 2.0 simulated seconds at 20 Hz
        constexpr double kDt = 0.05;
        constexpr double kBudgetKbps = 64.0;

        ScalableInterestConfig cfg{};
        cfg.cell_size = 32.0f;
        cfg.near_radius = 40.0f;
        cfg.mid_radius = 110.0f;
        cfg.far_radius = 240.0f;
        cfg.server_tick_hz = 20.0f;
        cfg.near_hz = 20.0f;
        cfg.mid_hz = 10.0f;
        cfg.far_hz = 4.0f;
        cfg.default_client_kbps = static_cast<float>(kBudgetKbps);
        cfg.priority_accum_rate = 1.5f;
        cfg.strict_kbps_cap = true;

        ScalableInterestManager par_mgr(cfg);
        ScalableInterestManager ser_mgr(cfg);

        Xoroshiro128Plus rng(0xCAFEBABE12345678ULL);

        // 256 clients distributed across a 512m x 512m world
        for (uint32_t c = 0; c < kClients; ++c) {
            const float gx = -240.0f + static_cast<float>(c % 16u) * 32.0f;
            const float gz = -240.0f + static_cast<float>(c / 16u) * 32.0f;
            ScalableClientView view{};
            view.client_id = c + 1u;
            view.view_position = Float3{gx, 0.0f, gz};
            view.view_radius = 240.0f;
            view.max_kbps = kBudgetKbps;
            par_mgr.upsert_client(view);
            ser_mgr.upsert_client(view);
        }

        // 2,048 replicated entities distributed across the world
        NetworkVector<ScalableEntityState> entities(kEntities);
        for (uint32_t i = 0; i < kEntities; ++i) {
            ScalableEntityState& e = entities[i];
            e.net_id = i + 1u;
            e.position = Float3{rng.range_f32(-250.0f, 250.0f), 0.0f, rng.range_f32(-250.0f, 250.0f)};
            e.rotation = Quat::identity();
            e.velocity = Float3{rng.range_f32(-4.0f, 4.0f), 0.0f, rng.range_f32(-4.0f, 4.0f)};
            e.interest_radius = 240.0f;
            e.base_priority = 1.0f;
            e.dirty_groups = ComponentGroupMask::kAll;
        }

        core::JobSystem jobs(4u);
        NetworkVector<EncodedClientSnapshot> par_out;
        NetworkVector<EncodedClientSnapshot> ser_out;

        uint64_t total_near = 0;
        uint64_t total_mid = 0;
        uint64_t total_far = 0;
        uint64_t dropped_packets = 0;
        uint64_t delivered_packets = 0;

        Xoroshiro128Plus loss_rng(0x987654321ABCDEF0ULL);

        for (uint32_t tick = 1u; tick <= kTicks; ++tick) {
            // Move entities (only position changes on most ticks to exercise component-group delta masks)
            for (uint32_t i = 0; i < kEntities; ++i) {
                entities[i].position.x += entities[i].velocity.x * static_cast<float>(kDt);
                entities[i].position.z += entities[i].velocity.z * static_cast<float>(kDt);
            }

            par_mgr.rebuild_entities(entities);
            const ScalableEncodeStats pstats = par_mgr.encode_snapshots(tick, kDt, &jobs, par_out);

            // Check serial parity on first 3 ticks to verify JobSystem parallel encode is bit-identical
            if (tick <= 3u) {
                ser_mgr.rebuild_entities(entities);
                const ScalableEncodeStats sstats = ser_mgr.encode_snapshots(tick, kDt, nullptr, ser_out);
                STRATUM_EXPECT_EQ(pstats.total_bytes, sstats.total_bytes);
                STRATUM_EXPECT_EQ(pstats.total_entities_encoded, sstats.total_entities_encoded);
                STRATUM_EXPECT_EQ(par_out.size(), ser_out.size());
                for (size_t c = 0; c < par_out.size(); ++c) {
                    STRATUM_EXPECT_EQ(par_out[c].datagram.size(), ser_out[c].datagram.size());
                    STRATUM_EXPECT_TRUE(std::equal(par_out[c].datagram.begin(), par_out[c].datagram.end(),
                                                   ser_out[c].datagram.begin()));
                }
            }

            STRATUM_EXPECT_TRUE(pstats.all_within_budget);
            STRATUM_EXPECT_TRUE(pstats.max_client_kbps <= kBudgetKbps + 0.1);
            total_near += pstats.near_updates;
            total_mid += pstats.mid_updates;
            total_far += pstats.far_updates;

            // Simulate 5% packet loss + jitter feedback on encoded snapshots
            for (uint32_t c = 0; c < kClients; ++c) {
                if (par_out[c].datagram.empty()) {
                    continue;
                }
                const bool lost = (loss_rng.next_f32() < 0.05f);
                if (lost) {
                    ++dropped_packets;
                } else {
                    ++delivered_packets;
                }
                par_mgr.notify_client_packet_delivery(par_out[c].client_id, par_out[c].packet_seq, !lost);
                if (tick <= 3u) {
                    ser_mgr.notify_client_packet_delivery(ser_out[c].client_id, ser_out[c].packet_seq, !lost);
                }
            }
        }

        STRATUM_EXPECT_TRUE(delivered_packets > 1000ULL);
        STRATUM_EXPECT_TRUE(dropped_packets > 50ULL);
        STRATUM_EXPECT_TRUE(total_near > 0ULL);
        STRATUM_EXPECT_TRUE(total_mid > 0ULL);
        STRATUM_EXPECT_TRUE(total_far > 0ULL);

        // Verify strict per-client kbps compliance AND unique entity count bound across ALL 256 clients!
        for (uint32_t c = 1u; c <= kClients; ++c) {
            const ClientBandwidthBudget* b = par_mgr.client_budget(c);
            STRATUM_EXPECT_TRUE(b != nullptr);
            if (b) {
                STRATUM_EXPECT_TRUE(b->within_cap(0.05));
                STRATUM_EXPECT_TRUE(b->observed_kbps() <= kBudgetKbps + 0.05);
                STRATUM_EXPECT_TRUE(b->total_bytes_sent() > 0ULL);
            }
            STRATUM_EXPECT_TRUE(par_mgr.client_unique_entities_sent(c) <= kEntities);
        }

        // Verify exact LOD update rate ratios (Near 20Hz / Mid 10Hz / Far 4Hz) & zero starvation!
        {
            ScalableInterestManager lod_mgr(cfg);
            ScalableClientView cv{};
            cv.client_id = 1u;
            cv.view_position = Float3{0.0f, 0.0f, 0.0f};
            cv.view_radius = 240.0f;
            cv.max_kbps = 256.0; // Generous budget to observe exact tier rates
            lod_mgr.upsert_client(cv);

            NetworkVector<ScalableEntityState> three(3);
            three[0].net_id = 10u; three[0].position = {10.0f, 0.0f, 0.0f};  three[0].interest_radius = 240.0f; // Near
            three[1].net_id = 20u; three[1].position = {80.0f, 0.0f, 0.0f};  three[1].interest_radius = 240.0f; // Mid
            three[2].net_id = 30u; three[2].position = {180.0f, 0.0f, 0.0f}; three[2].interest_radius = 240.0f; // Far

            uint32_t near_hits = 0;
            uint32_t mid_hits = 0;
            uint32_t far_hits = 0;
            size_t first_tick_bytes = 0;
            size_t delta_tick_bytes = 0;
            NetworkVector<EncodedClientSnapshot> snaps;

            for (uint32_t tick = 1u; tick <= 20u; ++tick) {
                for (auto& e : three) {
                    e.position.x += 0.25f; // Position-only delta (orientation/vel/flags/custom unchanged!)
                }
                lod_mgr.rebuild_entities(three);
                (void)lod_mgr.encode_snapshots(tick, kDt, nullptr, snaps);
                if (!snaps.empty() && !snaps[0].datagram.empty()) {
                    if (tick == 1u) first_tick_bytes = snaps[0].payload_bytes;
                    if (tick == 11u) delta_tick_bytes = snaps[0].payload_bytes; // tick 11 hits Near + Mid + Far
                    near_hits += snaps[0].near_count;
                    mid_hits += snaps[0].mid_count;
                    far_hits += snaps[0].far_count;
                    lod_mgr.notify_client_packet_delivery(1u, snaps[0].packet_seq, true);
                }
            }
            // Over 20 ticks at 20Hz: Near=20 (every 1 tick), Mid=10 (every 2 ticks), Far=4 (every 5 ticks)
            STRATUM_EXPECT_EQ(near_hits, 20u);
            STRATUM_EXPECT_EQ(mid_hits, 10u);
            STRATUM_EXPECT_EQ(far_hits, 4u);
            // Component-group delta mask sends only 18B/entity (pos only) vs 44B/entity (full kAll)!
            STRATUM_EXPECT_TRUE(delta_tick_bytes < first_tick_bytes);
        }

        // Priority accumulator anti-starvation under tight kbps cap:
        // 30 moving entities under 16 kbps cap (~100B/tick, fits ~2-4 entities/tick) -> ALL 30 get replicated within 35 ticks!
        {
            ScalableInterestManager fair_mgr(cfg);
            ScalableClientView cv{};
            cv.client_id = 1u;
            cv.view_position = Float3{0.0f, 0.0f, 0.0f};
            cv.view_radius = 240.0f;
            cv.max_kbps = 24.0;
            fair_mgr.upsert_client(cv);

            NetworkVector<ScalableEntityState> group(30);
            for (uint32_t i = 0; i < 30u; ++i) {
                group[i].net_id = 100u + i;
                // Mix of Near and Far entities
                group[i].position = Float3{10.0f + static_cast<float>(i) * 5.0f, 0.0f, 0.0f};
                group[i].interest_radius = 240.0f;
                group[i].base_priority = 1.0f;
            }
            NetworkVector<EncodedClientSnapshot> snaps;
            for (uint32_t tick = 1u; tick <= 100u; ++tick) {
                for (auto& e : group) {
                    e.position.y += 0.1f;
                }
                fair_mgr.rebuild_entities(group);
                (void)fair_mgr.encode_snapshots(tick, kDt, nullptr, snaps);
                if (!snaps.empty() && !snaps[0].datagram.empty()) {
                    // Alternate loss & delivery to verify unique count never exceeds 30 even under 50% packet loss!
                    const bool delivered = ((tick & 1u) == 0u);
                    fair_mgr.notify_client_packet_delivery(1u, snaps[0].packet_seq, delivered);
                }
                STRATUM_EXPECT_TRUE(fair_mgr.client_unique_entities_sent(1u) <= 30u);
            }
            // Zero starvation and zero overcounting under 50% loss: unique count == 30 (never > 30)!
            STRATUM_EXPECT_EQ(fair_mgr.client_unique_entities_sent(1u), 30u);
            STRATUM_EXPECT_TRUE(fair_mgr.client_budget(1u)->within_cap(0.05));
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(spatial_sharding_4phase_atomic_handoff_zero_drop_zero_dup) {
    {
        ShardCoordinatorConfig cfg{};
        cfg.world_min = {-100.0f, -50.0f, -100.0f};
        cfg.world_max = {100.0f, 50.0f, 100.0f};
        cfg.cols = 2u;
        cfg.rows = 2u; // 4 shards: 0=[-100..0,-100..0], 1=[0..100,-100..0], 2=[-100..0,0..100], 3=[0..100,0..100]
        cfg.ghost_border = 8.0f;
        cfg.handoff_hysteresis = 0.25f;

        ShardCoordinator coord(cfg);
        STRATUM_EXPECT_EQ(coord.shard_count(), 4u);

        // Spawn a moving entity in Shard 0 heading diagonally across Shard 1 and into Shard 3!
        ShardEntityRecord ent{};
        ent.net_id = 777u;
        ent.owner_client_id = 42u;
        ent.position = {-12.0f, 1.0f, -6.0f};
        ent.velocity = {20.0f, 0.0f, 10.0f}; // Crosses x=0 at t=0.6s (Shard 0->1), crosses z=0 at t=0.6s or staggered
        ent.angular_velocity = {0.0f, 1.25f, 0.0f};
        ent.last_input_seq = 314u;
        ent.flags = NetEntityState::kFlagOwned;
        ent.custom_state = 0x13579BDFu;

        // Adjust initial z so x=0 crossing (Shard 0 -> 1) happens first, then z=0 crossing (Shard 1 -> 3)!
        ent.position = {-10.0f, 1.0f, -15.0f};
        ent.velocity = {20.0f, 0.0f, 12.0f};

        auto init_shard = coord.spawn_entity(ent);
        STRATUM_EXPECT_TRUE(init_shard.has_value());
        STRATUM_EXPECT_EQ(*init_shard, 0u);

        bool saw_ghost_before_crossing = false;
        bool saw_shard_1 = false;
        bool saw_shard_3 = false;
        uint32_t prev_sim_ticks = 0u;

        constexpr float kDt = 0.05f; // 20 Hz
        constexpr uint32_t kTotalTicks = 40u; // 2.0s -> x: -10 -> +30, z: -15 -> +9

        for (uint32_t tick = 1u; tick <= kTotalTicks; ++tick) {
            // Advance input seq monotonically before each tick
            const uint16_t expected_seq = static_cast<uint16_t>(314u + tick);
            STRATUM_EXPECT_TRUE(coord.apply_entity_input(777u, expected_seq, ent.velocity, ent.angular_velocity));

            coord.step_tick(tick, kDt);

            const uint32_t auth_sid = coord.authoritative_shard_of(777u);
            STRATUM_EXPECT_NE(auth_sid, kInvalidShardId);

            // Exactly ONE shard owns authority at all times
            uint32_t auth_owners = 0;
            for (uint32_t s = 0; s < coord.shard_count(); ++s) {
                if (coord.shard(s)->find_authoritative(777u) != nullptr) {
                    ++auth_owners;
                }
            }
            STRATUM_EXPECT_EQ(auth_owners, 1u);

            const ShardEntityRecord* cur = coord.find_authoritative_entity(777u);
            STRATUM_EXPECT_TRUE(cur != nullptr);
            if (cur) {
                // Zero dropped AND zero duplicated simulation ticks!
                STRATUM_EXPECT_EQ(cur->last_simulated_tick, tick);
                STRATUM_EXPECT_EQ(cur->sim_tick_count, prev_sim_ticks + 1u);
                prev_sim_ticks = cur->sim_tick_count;

                // Exact velocity, angular velocity, input seq, custom state preserved!
                STRATUM_EXPECT_NEAR(cur->velocity.x, 20.0f, 1e-5);
                STRATUM_EXPECT_NEAR(cur->velocity.z, 12.0f, 1e-5);
                STRATUM_EXPECT_NEAR(cur->angular_velocity.y, 1.25f, 1e-5);
                STRATUM_EXPECT_EQ(cur->last_input_seq, expected_seq);
                STRATUM_EXPECT_EQ(cur->custom_state, 0x13579BDFu);

                // Exact continuous trajectory (no stutter/skip/double-step at border!)
                const float exp_x = -10.0f + 20.0f * (static_cast<float>(tick) * kDt);
                const float exp_z = -15.0f + 12.0f * (static_cast<float>(tick) * kDt);
                STRATUM_EXPECT_NEAR(cur->position.x, exp_x, 1e-3);
                STRATUM_EXPECT_NEAR(cur->position.z, exp_z, 1e-3);

                if (auth_sid == 0u && cur->position.x > -8.0f && cur->position.x < 0.0f) {
                    if (coord.shard(1u)->find_ghost(777u) != nullptr) {
                        saw_ghost_before_crossing = true;
                    }
                }
                if (auth_sid == 1u) saw_shard_1 = true;
                if (auth_sid == 3u) saw_shard_3 = true;
            }
        }

        STRATUM_EXPECT_TRUE(saw_ghost_before_crossing);
        STRATUM_EXPECT_TRUE(saw_shard_1);
        STRATUM_EXPECT_TRUE(saw_shard_3);
        STRATUM_EXPECT_EQ(coord.authoritative_shard_of(777u), 3u);
        STRATUM_EXPECT_EQ(prev_sim_ticks, kTotalTicks);
        STRATUM_EXPECT_EQ(coord.total_duplicate_tick_errors(), 0ULL);
        STRATUM_EXPECT_EQ(coord.total_dropped_tick_errors(), 0ULL);
        STRATUM_EXPECT_EQ(coord.handoffs_completed(), 2ULL); // 0->1 and 1->3
        STRATUM_EXPECT_EQ(coord.handoffs_aborted(), 0ULL);

        // Verify all 4 wire phases succeeded for every handoff!
        for (const HandoffEventRecord& ev : coord.handoff_history()) {
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(ev.final_phase), static_cast<uint8_t>(HandoffPhase::Completed));
            STRATUM_EXPECT_TRUE(ev.prepare_wire_verified);
            STRATUM_EXPECT_TRUE(ev.state_wire_verified);
            STRATUM_EXPECT_TRUE(ev.commit_wire_verified);
            STRATUM_EXPECT_TRUE(ev.redirect_wire_verified);
        }

        std::vector<ClientRedirectPayload> redirs;
        coord.drain_client_redirects(redirs);
        STRATUM_EXPECT_EQ(redirs.size(), 2u);
        STRATUM_EXPECT_EQ(redirs[0].from_shard_id, 0u);
        STRATUM_EXPECT_EQ(redirs[0].to_shard_id, 1u);
        STRATUM_EXPECT_EQ(redirs[1].from_shard_id, 1u);
        STRATUM_EXPECT_EQ(redirs[1].to_shard_id, 3u);

        // Verify staged handoff abort cleanup leaves staged_handoff_count() == 0
        HandoffPreparePayload abort_prep{9999ULL, 777u, 3u, 2u, 41u, 42u, 0u};
        HandoffPreparePayload abort_ack{};
        STRATUM_EXPECT_TRUE(coord.shard(2u)->handle_handoff_prepare(abort_prep, abort_ack).has_value());
        STRATUM_EXPECT_EQ(coord.shard(2u)->staged_handoff_count(), 1u);
        HandoffCommitPayload abort_commit{9999ULL, 777u, 3u, 2u, 41u, 0u};
        STRATUM_EXPECT_TRUE(coord.shard(2u)->handle_handoff_commit_target(abort_commit).has_value());
        STRATUM_EXPECT_EQ(coord.shard(2u)->staged_handoff_count(), 0u);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(lag_compensation_100ms_rtt_rewind_raycast_and_world_invariance) {
    {
        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(0.0f, 0.0f, 0.0f));
        ecs::World world;

        // Moving target (Capsule collider, speed 20 m/s along +X)
        const ecs::Entity target_ent = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 1.0f, 0.0f};
        world.add_component<ecs::TransformComponent>(target_ent, tf);

        ecs::NetworkIdentityComponent nid{};
        nid.net_id = 555u;
        nid.replicated = true;
        world.add_component<ecs::NetworkIdentityComponent>(target_ent, nid);

        physics::BodyDesc target_desc{};
        target_desc.type = ecs::BodyType::Kinematic;
        target_desc.collider = physics::ColliderShape::capsule(0.45f, 0.75f);
        target_desc.position = Vec3(0.0f, 1.0f, 0.0f);
        target_desc.linear_velocity = Vec3(20.0f, 0.0f, 0.0f);
        target_desc.entity = target_ent;
        const physics::BodyHandle target_body = physics.create_body(target_desc);

        ecs::RigidBodyDescComponent rbc{};
        rbc.body_handle = target_body;
        rbc.type = ecs::BodyType::Kinematic;
        world.add_component<ecs::RigidBodyDescComponent>(target_ent, rbc);

        LagCompensationHistory history(0.5);

        // Record 80 ticks (exceeds 64-tick ring capacity to verify bounded ring wraparound!)
        constexpr double kDt = 1.0 / 60.0;
        double t = 0.0;
        for (uint32_t tick = 1u; tick <= 80u; ++tick) {
            t = static_cast<double>(tick) * kDt;
            const Vec3 pos(20.0f * static_cast<float>(t), 1.0f, 0.0f);
            physics.set_body_transform(target_body, pos, Quat::identity());
            if (auto* tcomp = world.get<ecs::TransformComponent>(target_ent)) {
                tcomp->position = pos.to_float3();
            }
            history.record_world(tick, t, world, &physics);
        }

        // Bounded 64-tick ring buffer!
        STRATUM_EXPECT_EQ(history.entity_sample_count(555u), LagCompensationHistory::kHistoryCapacity);

        const uint64_t hash_before = physics.compute_state_hash();
        const Vec3 live_pos_before = physics.body_position(target_body);

        // Client with 100ms RTT fires at target's historical position 50ms ago:
        // x_now = 20 * t, x_hist = 20 * (t - 0.05) = x_now - 1.0m (more than 2x capsule radius 0.45m!)
        constexpr double kClientRtt = 0.100;
        const float x_hist = 20.0f * static_cast<float>(t - kClientRtt * 0.5);
        const Vec3 ray_origin(x_hist, 1.0f, -10.0f);
        const Vec3 ray_dir(0.0f, 0.0f, 1.0f);

        // 1. Live un-rewound physics raycast MUST MISS (target already moved 1.0m ahead!)
        const physics::RaycastHit live_hit = physics.raycast(ray_origin, ray_dir, 25.0f);
        STRATUM_EXPECT_FALSE(live_hit.hit);

        // 2. Lag-compensated rewind_and_raycast MUST HIT target at exact historical pose!
        const LagCompRaycastResult rewound = history.rewind_and_raycast(
            ray_origin, ray_dir, 25.0f, t, kClientRtt, &physics);
        STRATUM_EXPECT_TRUE(rewound.hit);
        STRATUM_EXPECT_FALSE(rewound.hit_world_geometry);
        STRATUM_EXPECT_EQ(rewound.net_id, 555u);
        STRATUM_EXPECT_EQ(rewound.body_handle, target_body);
        STRATUM_EXPECT_NEAR(rewound.rewound_time_sec, t - 0.050, 1e-6);
        STRATUM_EXPECT_NEAR(rewound.target_rewound_position.x, x_hist, 1e-3);
        STRATUM_EXPECT_NEAR(rewound.distance, 10.0f - 0.45f, 1e-2);

        // 3. Verify live PhysicsWorld was NOT mutated at all!
        STRATUM_EXPECT_EQ(physics.compute_state_hash(), hash_before);
        STRATUM_EXPECT_NEAR(physics.body_position(target_body).x, live_pos_before.x, 1e-6);

        // 4. Verify static world wall occludes the rewound shot!
        physics::BodyDesc wall_desc{};
        wall_desc.type = ecs::BodyType::Static;
        wall_desc.collider = physics::ColliderShape::box(Vec3(2.0f, 2.0f, 0.5f));
        wall_desc.position = Vec3(x_hist, 1.0f, -5.0f);
        const physics::BodyHandle wall_body = physics.create_body(wall_desc);

        const LagCompRaycastResult occluded = history.rewind_and_raycast(
            ray_origin, ray_dir, 25.0f, t, kClientRtt, &physics);
        STRATUM_EXPECT_TRUE(occluded.hit);
        STRATUM_EXPECT_TRUE(occluded.hit_world_geometry);
        STRATUM_EXPECT_EQ(occluded.net_id, 0u);
        STRATUM_EXPECT_EQ(occluded.body_handle, wall_body);
        STRATUM_EXPECT_NEAR(occluded.distance, 4.5f, 1e-2);

        // 5. Verify RTT clamp prevents excessive rewind (> max_rewind_sec)
        const LagCompRaycastResult clamped = history.rewind_and_raycast(
            ray_origin, ray_dir, 25.0f, t, 4.0 /* 4000ms RTT */, &physics);
        STRATUM_EXPECT_NEAR(clamped.clamped_rtt_sec, 1.0, 1e-6);
        STRATUM_EXPECT_NEAR(clamped.rewound_time_sec, t - 0.5, 1e-6);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(matchmaking_tokens_heartbeat_eviction_reconnect_and_live_udp) {
    {
        // 1. Matchmaker region / skill / capacity matching + signed token validation
        MatchTokenSigner signer("rank33-hmac-secret-key");
        SessionDirectory dir;
        Matchmaker mm(signer);

        SessionInfo us_low{};
        us_low.name = "US-Casual";
        us_low.region = "us-east";
        us_low.address = NetAddress::loopback_v4(17001u);
        us_low.shard_count = 2u;
        us_low.max_players = 2u;
        us_low.min_skill = 800u;
        us_low.max_skill = 1400u;
        us_low.avg_skill = 1100u;
        const uint64_t sid_us_low = dir.register_session(us_low, 0.0);

        SessionInfo eu_pro{};
        eu_pro.name = "EU-Ranked";
        eu_pro.region = "eu-west";
        eu_pro.address = NetAddress::loopback_v4(17002u);
        eu_pro.shard_count = 4u;
        eu_pro.max_players = 16u;
        eu_pro.min_skill = 1800u;
        eu_pro.max_skill = 2800u;
        eu_pro.avg_skill = 2200u;
        const uint64_t sid_eu_pro = dir.register_session(eu_pro, 0.0);

        STRATUM_EXPECT_TRUE(mm.enqueue_ticket(MatchTicket{101u, "us-east", 1120u, 200u, 0.0, 0u}).has_value());
        STRATUM_EXPECT_TRUE(mm.enqueue_ticket(MatchTicket{102u, "us-east", 1090u, 200u, 0.0, 1u}).has_value());
        STRATUM_EXPECT_TRUE(mm.enqueue_ticket(MatchTicket{103u, "us-east", 1100u, 200u, 0.0, 0u}).has_value()); // Exceeds cap=2!
        STRATUM_EXPECT_TRUE(mm.enqueue_ticket(MatchTicket{201u, "eu-west", 2180u, 200u, 0.0, 2u}).has_value());

        std::vector<MatchAssignment> assigned;
        const size_t n_matched = mm.match_tick(dir, 0.5, 10000ULL, assigned);
        STRATUM_EXPECT_EQ(n_matched, 3u);
        STRATUM_EXPECT_EQ(mm.queued_count(), 1u); // Player 103 remains queued due to capacity cap=2!

        bool saw_101 = false, saw_102 = false, saw_201 = false;
        for (const MatchAssignment& a : assigned) {
            STRATUM_EXPECT_TRUE(signer.verify(a.token, 15000ULL));
            STRATUM_EXPECT_FALSE(signer.verify(a.token, 50000ULL)); // Expired!

            // Tampered token MUST fail HMAC verification
            MatchToken tampered = a.token;
            tampered.player_id ^= 1u;
            STRATUM_EXPECT_FALSE(signer.verify(tampered, 15000ULL));

            if (a.player_id == 101u) { saw_101 = true; STRATUM_EXPECT_EQ(a.session_id, sid_us_low); }
            if (a.player_id == 102u) { saw_102 = true; STRATUM_EXPECT_EQ(a.session_id, sid_us_low); }
            if (a.player_id == 201u) { saw_201 = true; STRATUM_EXPECT_EQ(a.session_id, sid_eu_pro); }
        }
        STRATUM_EXPECT_TRUE(saw_101 && saw_102 && saw_201);

        // Stale session eviction
        std::vector<uint64_t> evicted_sessions;
        STRATUM_EXPECT_EQ(dir.evict_stale_sessions(12.0, 5.0, &evicted_sessions), 2u);
        STRATUM_EXPECT_EQ(dir.session_count(), 0u);

        // 2. Live Loopback UdpTransport DedicatedServer roundtrip + Heartbeat Eviction + Reconnect Resync!
        DedicatedServerConfig scfg{};
        scfg.use_udp = true;
        scfg.port = 0u; // Ephemeral OS UDP port
        scfg.shard_count = 2u;
        scfg.max_clients = 32u;
        scfg.tick_rate_hz = 20.0f;
        scfg.heartbeat_timeout_sec = 0.4;
        scfg.require_match_token = true;
        scfg.token_secret = "udp-live-secret";
        scfg.extra_world_entities = 6u;
        scfg.worker_threads = 2u;

        DedicatedServer server;
        STRATUM_EXPECT_TRUE(server.init(scfg).has_value());
        STRATUM_EXPECT_NE(server.bound_port(), 0u);

        UdpTransport client_udp;
        STRATUM_EXPECT_TRUE(client_udp.bind(NetAddress::loopback_v4(0u)).has_value());
        DedicatedServerClient client;

        // First try a forged token -> MUST be rejected!
        MatchToken forged{};
        forged.session_id = server.session_id();
        forged.issued_at_ms = 1000ULL;
        forged.expires_at_ms = 60000ULL;
        forged.player_id = 888u;
        forged.region = "us-east";
        STRATUM_EXPECT_TRUE(client.connect_with_token(forged, server.server_address(), client_udp, 0.0).has_value());
        for (int i = 0; i < 4; ++i) {
            server.tick(0.05);
            client.poll(client_udp, server.now_sec());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_FALSE(client.is_connected());
        STRATUM_EXPECT_TRUE(server.stats().tokens_rejected >= 1ULL);

        // Next try a validly-signed token (same secret) minted for a DIFFERENT session_id -> MUST be rejected!
        const uint64_t rejected_before_wrong_sid = server.stats().tokens_rejected;
        MatchToken wrong_session{};
        wrong_session.session_id = server.session_id() + 999ULL;
        wrong_session.issued_at_ms = 1000ULL;
        wrong_session.expires_at_ms = 60000ULL;
        wrong_session.player_id = 888u;
        wrong_session.shard_id = 0u;
        wrong_session.skill_rating = 1200u;
        wrong_session.region = "us-east";
        MatchTokenSigner same_secret("udp-live-secret");
        same_secret.sign(wrong_session);
        STRATUM_EXPECT_TRUE(same_secret.verify(wrong_session, 2000ULL));
        STRATUM_EXPECT_TRUE(client.connect_with_token(wrong_session, server.server_address(), client_udp, server.now_sec()).has_value());
        for (int i = 0; i < 4; ++i) {
            server.tick(0.05);
            client.poll(client_udp, server.now_sec());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_FALSE(client.is_connected());
        STRATUM_EXPECT_TRUE(server.stats().tokens_rejected > rejected_before_wrong_sid);

        // Mint genuine signed token via server's Matchmaker
        const uint64_t now_ms = 1000ULL + static_cast<uint64_t>(server.now_sec() * 1000.0);
        auto assign = server.matchmaker().match_single_player(
            server.directory(), MatchTicket{888u, "us-east", 1200u, 400u, server.now_sec(), 0u},
            server.now_sec(), now_ms);
        STRATUM_EXPECT_TRUE(assign.has_value());

        STRATUM_EXPECT_TRUE(client.connect_with_token(assign->token, server.server_address(), client_udp, server.now_sec()).has_value());
        for (int i = 0; i < 15 && !client.is_connected(); ++i) {
            server.tick(0.05);
            client.poll(client_udp, server.now_sec());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(client.is_connected());
        STRATUM_EXPECT_EQ(server.stats().active_clients, 1u);

        // Exchange heartbeats & inputs over live UDP
        STRATUM_EXPECT_TRUE(client.send_heartbeat(client_udp, server.now_sec()).has_value());
        ClientInputCmd cmd{};
        cmd.input_seq = 1u;
        cmd.move_x = 5.0f;
        cmd.dt = 0.05f;
        STRATUM_EXPECT_TRUE(client.send_input(cmd, client_udp).has_value());

        for (int i = 0; i < 10; ++i) {
            server.tick(0.05);
            client.poll(client_udp, server.now_sec());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(client.heartbeats_acked() >= 1ULL);
        STRATUM_EXPECT_TRUE(client.snapshots_received() >= 1ULL);
        STRATUM_EXPECT_TRUE(client.known_entity_count() >= 1u);

        // Stop sending heartbeats -> server MUST evict client past heartbeat_timeout_sec (0.4s = 8 ticks)
        for (int i = 0; i < 12; ++i) {
            server.tick(0.05);
        }
        STRATUM_EXPECT_EQ(server.stats().active_clients, 0u);
        STRATUM_EXPECT_TRUE(server.stats().heartbeat_evictions >= 1ULL);

        // Reconnect with same player_id -> server MUST perform full-state resync!
        client.clear_local_state();
        STRATUM_EXPECT_EQ(client.known_entity_count(), 0u);

        const uint64_t recon_ms = 1000ULL + static_cast<uint64_t>(server.now_sec() * 1000.0);
        auto recon_assign = server.matchmaker().match_single_player(
            server.directory(), MatchTicket{888u, "us-east", 1200u, 400u, server.now_sec(), 0u},
            server.now_sec(), recon_ms);
        STRATUM_EXPECT_TRUE(recon_assign.has_value());
        STRATUM_EXPECT_TRUE(client.connect_with_token(recon_assign->token, server.server_address(), client_udp, server.now_sec()).has_value());

        bool saw_full_resync = false;
        for (int i = 0; i < 20; ++i) {
            server.tick(0.05);
            client.poll(client_udp, server.now_sec());
            if (client.last_snapshot_was_full_resync() && client.known_entity_count() > 0u) {
                saw_full_resync = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        STRATUM_EXPECT_TRUE(client.is_connected());
        STRATUM_EXPECT_TRUE(saw_full_resync);
        STRATUM_EXPECT_TRUE(server.stats().reconnect_resyncs >= 1ULL);
        STRATUM_EXPECT_TRUE(client.known_entity_count() >= 1u);

        server.shutdown();
        client_udp.close();
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(dedicated_server_loopback_multi_shard_stress_and_zero_leaks) {
    {
        DedicatedServerConfig cfg{};
        cfg.use_udp = false;
        cfg.shard_count = 4u;
        cfg.max_clients = 64u;
        cfg.tick_rate_hz = 20.0f;
        cfg.client_budget_kbps = 64.0;
        cfg.loopback_bot_count = 16u;
        cfg.extra_world_entities = 64u;
        cfg.worker_threads = 4u;
        cfg.loopback_config.base_latency_sec = 0.02;
        cfg.loopback_config.jitter_sec = 0.01;
        cfg.loopback_config.drop_rate = 0.05f;

        DedicatedServer server;
        STRATUM_EXPECT_TRUE(server.init(cfg).has_value());
        server.run_ticks(60u);

        const DedicatedServerStats st = server.stats();
        STRATUM_EXPECT_EQ(st.ticks_executed, 60u);
        STRATUM_EXPECT_EQ(st.shard_count, 4u);
        STRATUM_EXPECT_EQ(st.peak_clients, 16u);
        STRATUM_EXPECT_TRUE(st.replicated_entities >= 80u);
        STRATUM_EXPECT_TRUE(st.handoffs_completed > 0ULL);
        STRATUM_EXPECT_TRUE(st.client_redirects_sent > 0ULL);
        STRATUM_EXPECT_TRUE(st.lag_comp_hits > 0ULL);
        STRATUM_EXPECT_TRUE(st.heartbeats_received > 0ULL);
        STRATUM_EXPECT_TRUE(st.budget_compliant);
        STRATUM_EXPECT_TRUE(st.peak_client_kbps <= cfg.client_budget_kbps + 0.5);
        STRATUM_EXPECT_EQ(server.shards().total_dropped_tick_errors(), 0ULL);
        STRATUM_EXPECT_EQ(server.shards().total_duplicate_tick_errors(), 0ULL);

        server.shutdown();

        // Verify AIMD congestion backoff & lost-baseline recovery under 25% loss vs 0% loss on DedicatedServer!
        DedicatedServerConfig clean_cfg{};
        clean_cfg.use_udp = false;
        clean_cfg.shard_count = 4u;
        clean_cfg.max_clients = 64u;
        clean_cfg.tick_rate_hz = 20.0f;
        clean_cfg.client_budget_kbps = 64.0;
        clean_cfg.loopback_bot_count = 16u;
        clean_cfg.extra_world_entities = 64u;
        clean_cfg.worker_threads = 2u;
        clean_cfg.loopback_config.drop_rate = 0.0f;

        DedicatedServer clean_srv;
        STRATUM_EXPECT_TRUE(clean_srv.init(clean_cfg).has_value());
        clean_srv.run_ticks(80u);
        const DedicatedServerStats clean_st = clean_srv.stats();
        clean_srv.shutdown();

        DedicatedServerConfig lossy_cfg = clean_cfg;
        lossy_cfg.loopback_config.drop_rate = 0.25f;
        lossy_cfg.loopback_config.jitter_sec = 0.01;
        DedicatedServer lossy_srv;
        STRATUM_EXPECT_TRUE(lossy_srv.init(lossy_cfg).has_value());
        lossy_srv.run_ticks(80u);
        const DedicatedServerStats lossy_st = lossy_srv.stats();
        lossy_srv.shutdown();

        STRATUM_EXPECT_TRUE(clean_st.snapshot_acks_received > 500ULL);
        STRATUM_EXPECT_EQ(clean_st.snapshot_losses_detected, 0ULL);
        STRATUM_EXPECT_TRUE(clean_st.avg_congestion_scale >= 0.99);

        STRATUM_EXPECT_TRUE(lossy_st.snapshot_losses_detected > 50ULL);
        STRATUM_EXPECT_TRUE(lossy_st.avg_congestion_scale < 0.85);
        STRATUM_EXPECT_TRUE(lossy_st.avg_client_kbps < clean_st.avg_client_kbps - 5.0);
        STRATUM_EXPECT_TRUE(lossy_st.budget_compliant);

        // Direct lost-baseline recovery test via process_client_acks():
        // Drop packet seq=1 (client receives seq=4 with ack_bits=0 -> seq=1 marked lost),
        // then verify entity 901 is re-emitted with full ComponentGroupMask::kAll!
        {
            ScalableInterestConfig rcfg{};
            rcfg.server_tick_hz = 20.0f;
            rcfg.near_hz = 20.0f;
            rcfg.default_client_kbps = 256.0f;
            ScalableInterestManager rmgr(rcfg);
            ScalableClientView rv{};
            rv.client_id = 1u;
            rv.view_position = {0.0f, 0.0f, 0.0f};
            rv.view_radius = 200.0f;
            rv.max_kbps = 256.0;
            rmgr.upsert_client(rv);

            NetworkVector<ScalableEntityState> ents(2);
            ents[0].net_id = 901u; ents[0].position = {5.0f, 0.0f, 0.0f}; ents[0].interest_radius = 200.0f;
            ents[1].net_id = 902u; ents[1].position = {8.0f, 0.0f, 0.0f}; ents[1].interest_radius = 200.0f;

            NetworkVector<EncodedClientSnapshot> out;
            // Tick 1: both 901 and 902 encoded in packet seq=1 (this packet will be dropped!)
            rmgr.rebuild_entities(ents);
            (void)rmgr.encode_snapshots(1u, 0.05, nullptr, out);
            const uint16_t seq1 = out[0].packet_seq;
            STRATUM_EXPECT_EQ(seq1, 1u);

            // Ticks 2..4: only 902 moves (901 stays stationary so it is NOT resent during ticks 2..4!)
            uint16_t seq4 = 0;
            for (uint32_t tk = 2u; tk <= 4u; ++tk) {
                ents[1].position.x += 1.0f;
                rmgr.rebuild_entities(ents);
                (void)rmgr.encode_snapshots(tk, 0.05, nullptr, out);
                seq4 = out[0].packet_seq;
            }
            STRATUM_EXPECT_EQ(seq4, 4u);

            // Client reports ack=4, ack_bits=0b11 (received 4,3,2; MISSED seq=1!)
            uint32_t acked = 0, lost = 0;
            rmgr.process_client_acks(1u, seq4, 0b11u, &acked, &lost);
            STRATUM_EXPECT_EQ(acked, 3u);
            STRATUM_EXPECT_EQ(lost, 1u);

            // Tick 5: even though 901 did NOT move, lost-baseline recovery MUST re-emit 901 with kAll!
            rmgr.rebuild_entities(ents);
            (void)rmgr.encode_snapshots(5u, 0.05, nullptr, out);
            STRATUM_EXPECT_TRUE(!out[0].datagram.empty());
            PacketHeader ph{};
            std::span<const uint8_t> pl;
            STRATUM_EXPECT_TRUE(decode_packet(out[0].datagram, ph, pl).has_value());
            ByteReader br(pl);
            DeltaSnapshotHeader dsh{};
            STRATUM_EXPECT_TRUE(read_delta_snapshot_header(br, dsh).has_value());
            bool recovered_901_full = false;
            for (uint16_t i = 0; i < dsh.entity_count; ++i) {
                DeltaEntityRecord rec{};
                STRATUM_EXPECT_TRUE(read_delta_entity(br, rec).has_value());
                if (rec.net_id == 901u && rec.group_mask == ComponentGroupMask::kAll) {
                    recovered_901_full = true;
                }
            }
            STRATUM_EXPECT_TRUE(recovered_901_full);
            STRATUM_EXPECT_EQ(rmgr.client_unique_entities_sent(1u), 2u);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_large_scale_network: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
