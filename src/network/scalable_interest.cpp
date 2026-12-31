#include "stratum/network/scalable_interest.hpp"

#include "stratum/core/hash.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace stratum::network {

namespace {

constexpr uint32_t kMaxPendingPacketRecords = 64u;

float tier_priority_weight(ReplicationTier tier) noexcept {
    switch (tier) {
        case ReplicationTier::Near: return 4.0f;
        case ReplicationTier::Mid: return 2.0f;
        case ReplicationTier::Far: return 1.0f;
        case ReplicationTier::Culled: return 0.0f;
    }
    return 0.0f;
}

} // namespace

NetEntityState ScalableEntityState::to_net_entity_state() const noexcept {
    NetEntityState out{};
    out.net_id = net_id;
    out.position = position;
    out.rotation = rotation;
    out.velocity = velocity;
    out.flags = flags;
    return out;
}

uint8_t compute_component_delta_mask(const ScalableEntityState& current,
                                     const ScalableEntityState& baseline) noexcept {
    uint8_t mask = ComponentGroupMask::kNone;
    if (quantize_coord(current.position.x) != quantize_coord(baseline.position.x) ||
        quantize_coord(current.position.y) != quantize_coord(baseline.position.y) ||
        quantize_coord(current.position.z) != quantize_coord(baseline.position.z)) {
        mask |= ComponentGroupMask::kPosition;
    }
    if (pack_quat_smallest3(current.rotation) != pack_quat_smallest3(baseline.rotation)) {
        mask |= ComponentGroupMask::kOrientation;
    }
    if (current.velocity.x != baseline.velocity.x ||
        current.velocity.y != baseline.velocity.y ||
        current.velocity.z != baseline.velocity.z) {
        mask |= ComponentGroupMask::kVelocity;
    }
    if (current.flags != baseline.flags) {
        mask |= ComponentGroupMask::kFlags;
    }
    if (current.custom_state != baseline.custom_state) {
        mask |= ComponentGroupMask::kCustom;
    }
    return static_cast<uint8_t>(mask & current.dirty_groups);
}

size_t delta_record_wire_size(uint8_t group_mask) noexcept {
    size_t sz = 6u; // net_id(4) + group_mask(1) + tier(1)
    if ((group_mask & ComponentGroupMask::kPosition) != 0u) sz += 12u;
    if ((group_mask & ComponentGroupMask::kOrientation) != 0u) sz += 8u;
    if ((group_mask & ComponentGroupMask::kVelocity) != 0u) sz += 12u;
    if ((group_mask & ComponentGroupMask::kFlags) != 0u) sz += 2u;
    if ((group_mask & ComponentGroupMask::kCustom) != 0u) sz += 4u;
    return sz;
}

Status write_delta_snapshot_header(SpanWriter& w, const DeltaSnapshotHeader& hdr) noexcept {
    if (!w.write_u32_le(hdr.server_tick) ||
        !w.write_u32_le(hdr.baseline_tick) ||
        !w.write_u16_le(hdr.ack_input_seq) ||
        !w.write_u16_le(hdr.entity_count) ||
        !w.write_u16_le(hdr.removed_count) ||
        !w.write_u16_le(hdr.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for DeltaSnapshotHeader"));
    }
    return {};
}

Status read_delta_snapshot_header(ByteReader& r, DeltaSnapshotHeader& out) noexcept {
    if (!r.read_u32_le(out.server_tick) ||
        !r.read_u32_le(out.baseline_tick) ||
        !r.read_u16_le(out.ack_input_seq) ||
        !r.read_u16_le(out.entity_count) ||
        !r.read_u16_le(out.removed_count) ||
        !r.read_u16_le(out.flags)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated DeltaSnapshotHeader"));
    }
    return {};
}

Status write_delta_entity(SpanWriter& w, const DeltaEntityRecord& rec) noexcept {
    if (!w.write_u32_le(rec.net_id) ||
        !w.write_u8(rec.group_mask) ||
        !w.write_u8(static_cast<uint8_t>(rec.tier))) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for DeltaEntityRecord header"));
    }
    if ((rec.group_mask & ComponentGroupMask::kPosition) != 0u) {
        if (!w.write_i32_le(quantize_coord(rec.position.x)) ||
            !w.write_i32_le(quantize_coord(rec.position.y)) ||
            !w.write_i32_le(quantize_coord(rec.position.z))) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for delta position"));
        }
    }
    if ((rec.group_mask & ComponentGroupMask::kOrientation) != 0u) {
        if (!w.write_u64_le(pack_quat_smallest3(rec.rotation))) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for delta orientation"));
        }
    }
    if ((rec.group_mask & ComponentGroupMask::kVelocity) != 0u) {
        if (!w.write_f32_le(rec.velocity.x) ||
            !w.write_f32_le(rec.velocity.y) ||
            !w.write_f32_le(rec.velocity.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for delta velocity"));
        }
    }
    if ((rec.group_mask & ComponentGroupMask::kFlags) != 0u) {
        if (!w.write_u16_le(rec.flags)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for delta flags"));
        }
    }
    if ((rec.group_mask & ComponentGroupMask::kCustom) != 0u) {
        if (!w.write_u32_le(rec.custom_state)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Buffer too small for delta custom state"));
        }
    }
    return {};
}

Status read_delta_entity(ByteReader& r, DeltaEntityRecord& out) noexcept {
    uint8_t tier_raw = 0;
    if (!r.read_u32_le(out.net_id) ||
        !r.read_u8(out.group_mask) ||
        !r.read_u8(tier_raw)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated DeltaEntityRecord header"));
    }
    if (tier_raw > static_cast<uint8_t>(ReplicationTier::Culled)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Invalid ReplicationTier in DeltaEntityRecord"));
    }
    out.tier = static_cast<ReplicationTier>(tier_raw);
    if ((out.group_mask & ComponentGroupMask::kPosition) != 0u) {
        int32_t qx = 0, qy = 0, qz = 0;
        if (!r.read_i32_le(qx) || !r.read_i32_le(qy) || !r.read_i32_le(qz)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated delta position"));
        }
        out.position = Float3{dequantize_coord(qx), dequantize_coord(qy), dequantize_coord(qz)};
    }
    if ((out.group_mask & ComponentGroupMask::kOrientation) != 0u) {
        uint64_t qpacked = 0;
        if (!r.read_u64_le(qpacked)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated delta orientation"));
        }
        out.rotation = unpack_quat_smallest3(qpacked);
    }
    if ((out.group_mask & ComponentGroupMask::kVelocity) != 0u) {
        if (!r.read_f32_le(out.velocity.x) ||
            !r.read_f32_le(out.velocity.y) ||
            !r.read_f32_le(out.velocity.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated delta velocity"));
        }
        if (!std::isfinite(out.velocity.x) || !std::isfinite(out.velocity.y) || !std::isfinite(out.velocity.z)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Non-finite delta velocity"));
        }
    }
    if ((out.group_mask & ComponentGroupMask::kFlags) != 0u) {
        if (!r.read_u16_le(out.flags)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated delta flags"));
        }
    }
    if ((out.group_mask & ComponentGroupMask::kCustom) != 0u) {
        if (!r.read_u32_le(out.custom_state)) {
            return std::unexpected(make_error(ErrorCode::NetworkError, "Truncated delta custom state"));
        }
    }
    return {};
}

// --- ClientBandwidthBudget ---

ClientBandwidthBudget::ClientBandwidthBudget(double max_kbps,
                                             size_t mtu_bytes,
                                             bool strict_cap) noexcept {
    configure(max_kbps, mtu_bytes, strict_cap);
}

void ClientBandwidthBudget::configure(double max_kbps, size_t mtu_bytes, bool strict_cap) noexcept {
    max_kbps_ = std::max(1.0, max_kbps);
    mtu_bytes_ = std::clamp<size_t>(mtu_bytes, DeltaSnapshotHeader::kWireSize + 6u, kMaxPacketPayload);
    strict_cap_ = strict_cap;
}

void ClientBandwidthBudget::reset() noexcept {
    token_bytes_ = 0.0;
    congestion_scale_ = 1.0;
    smoothed_loss_ = 0.0;
    packets_acked_ = 0;
    packets_lost_ = 0;
    total_bytes_sent_ = 0;
    total_elapsed_sec_ = 0.0;
}

size_t ClientBandwidthBudget::begin_tick(double dt_sec) noexcept {
    const double dt = std::max(0.0, dt_sec);
    total_elapsed_sec_ += dt;

    const double max_bytes_per_sec = max_kbps_ * 125.0; // 1 kbps = 1000 bits/s = 125 bytes/s
    const double eff_bytes_per_sec = max_bytes_per_sec * congestion_scale_;
    const double refill = eff_bytes_per_sec * dt;
    const double max_single_datagram = static_cast<double>(kPacketHeaderSize + mtu_bytes_);

    const double bucket_cap = strict_cap_
                                  ? std::min(max_single_datagram, std::max(refill, static_cast<double>(kPacketHeaderSize + DeltaSnapshotHeader::kWireSize + 44u)))
                                  : std::min(max_single_datagram, std::max(refill * 2.0, max_single_datagram));
    token_bytes_ = std::min(token_bytes_ + refill, bucket_cap);

    double allowed = token_bytes_;
    if (strict_cap_) {
        const double cumulative_cap = max_bytes_per_sec * total_elapsed_sec_;
        const double cumulative_remaining = std::max(0.0, cumulative_cap - static_cast<double>(total_bytes_sent_));
        allowed = std::min(allowed, cumulative_remaining);
    }

    const size_t min_datagram = kPacketHeaderSize + DeltaSnapshotHeader::kWireSize;
    if (allowed < static_cast<double>(min_datagram)) {
        return 0u;
    }
    return static_cast<size_t>(std::min(allowed, max_single_datagram));
}

void ClientBandwidthBudget::record_bytes_sent(size_t bytes) noexcept {
    const double b = static_cast<double>(bytes);
    token_bytes_ = std::max(0.0, token_bytes_ - b);
    total_bytes_sent_ += static_cast<uint64_t>(bytes);
}

void ClientBandwidthBudget::on_delivery_feedback(bool packet_lost) noexcept {
    smoothed_loss_ = smoothed_loss_ * 0.85 + (packet_lost ? 0.15 : 0.0);
    if (packet_lost) {
        ++packets_lost_;
        if (smoothed_loss_ > 0.03) {
            congestion_scale_ = std::max(0.55, congestion_scale_ * 0.92);
        }
    } else {
        ++packets_acked_;
        congestion_scale_ = std::min(1.0, congestion_scale_ + 0.02);
    }
}

double ClientBandwidthBudget::observed_kbps() const noexcept {
    if (total_elapsed_sec_ <= 1e-9) {
        return 0.0;
    }
    return (static_cast<double>(total_bytes_sent_) * 8.0) / (total_elapsed_sec_ * 1000.0);
}

bool ClientBandwidthBudget::within_cap(double tolerance_kbps) const noexcept {
    return observed_kbps() <= (max_kbps_ + std::max(0.0, tolerance_kbps));
}

// --- ScalableInterestManager ---

size_t ScalableInterestManager::CellCoordHash::operator()(const CellCoord& c) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.x)));
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.y)));
    h = hash_combine(h, static_cast<uint64_t>(static_cast<uint32_t>(c.z)));
    return static_cast<size_t>(h);
}

ScalableInterestManager::ScalableInterestManager(const ScalableInterestConfig& cfg) noexcept {
    set_config(cfg);
}

ScalableInterestManager::~ScalableInterestManager() {
    clear();
}

void ScalableInterestManager::set_config(const ScalableInterestConfig& cfg) noexcept {
    config_ = cfg;
    config_.cell_size = std::max(1.0f, config_.cell_size);
    config_.near_radius = std::max(1.0f, config_.near_radius);
    config_.mid_radius = std::max(config_.near_radius, config_.mid_radius);
    config_.far_radius = std::max(config_.mid_radius, config_.far_radius);
    config_.server_tick_hz = std::max(1.0f, config_.server_tick_hz);
    config_.near_hz = std::clamp(config_.near_hz, 0.5f, config_.server_tick_hz);
    config_.mid_hz = std::clamp(config_.mid_hz, 0.5f, config_.near_hz);
    config_.far_hz = std::clamp(config_.far_hz, 0.5f, config_.mid_hz);
    config_.mtu_bytes = std::clamp<size_t>(config_.mtu_bytes, DeltaSnapshotHeader::kWireSize + 6u, kMaxPacketPayload);
    inv_cell_size_ = 1.0f / config_.cell_size;
}

ScalableInterestManager::CellCoord ScalableInterestManager::to_cell(Float3 p) const noexcept {
    auto safe_cell = [&](float coord) noexcept -> int32_t {
        const double scaled = static_cast<double>(coord) * static_cast<double>(inv_cell_size_);
        if (!std::isfinite(scaled)) {
            return 0;
        }
        constexpr double kMinCell = static_cast<double>(INT32_MIN / 2);
        constexpr double kMaxCell = static_cast<double>(INT32_MAX / 2);
        return static_cast<int32_t>(std::floor(std::clamp(scaled, kMinCell, kMaxCell)));
    };
    return CellCoord{safe_cell(p.x), safe_cell(p.y), safe_cell(p.z)};
}

void ScalableInterestManager::clear() noexcept {
    entities_.clear();
    entities_.shrink_to_fit();
    entity_id_to_idx_.clear();
    global_indices_.clear();
    global_indices_.shrink_to_fit();
    cell_entity_indices_.clear();
    cell_entity_indices_.shrink_to_fit();
    cell_buckets_.clear();
    cell_buckets_.shrink_to_fit();
    cell_lookup_.clear();
    clients_.clear();
    clients_.shrink_to_fit();
    client_id_to_slot_.clear();
    max_grid_entity_radius_ = 0.0f;
    has_grid_cells_ = false;
    occupied_min_cell_ = CellCoord{};
    occupied_max_cell_ = CellCoord{};
}

void ScalableInterestManager::upsert_client(const ScalableClientView& view) {
    const double kbps = (view.max_kbps > 0.0) ? view.max_kbps : static_cast<double>(config_.default_client_kbps);
    auto it = client_id_to_slot_.find(view.client_id);
    if (it != client_id_to_slot_.end()) {
        ClientSlot& slot = clients_[it->second];
        const bool keep_resync = slot.view.force_full_resync;
        slot.view = view;
        slot.view.force_full_resync = keep_resync || view.force_full_resync;
        slot.budget.configure(kbps, config_.mtu_bytes, config_.strict_kbps_cap);
        return;
    }

    const uint32_t slot_idx = static_cast<uint32_t>(clients_.size());
    ClientSlot slot{};
    slot.view = view;
    slot.budget.configure(kbps, config_.mtu_bytes, config_.strict_kbps_cap);
    clients_.push_back(std::move(slot));
    client_id_to_slot_.emplace(view.client_id, slot_idx);
}

void ScalableInterestManager::remove_client(uint32_t client_id) {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return;
    }
    const uint32_t idx = it->second;
    const uint32_t last = static_cast<uint32_t>(clients_.size() - 1u);
    if (idx != last) {
        const uint32_t moved_id = clients_[last].view.client_id;
        clients_[idx] = std::move(clients_[last]);
        client_id_to_slot_[moved_id] = idx;
    }
    clients_.pop_back();
    client_id_to_slot_.erase(it);
}

void ScalableInterestManager::reset_client_baseline(uint32_t client_id) {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return;
    }
    ClientSlot& slot = clients_[it->second];
    slot.baselines.clear();
    slot.ever_replicated_ids.clear();
    slot.pending_packets.clear();
    slot.acked_baseline_tick = 0;
    slot.unique_entities_replicated = 0;
    slot.has_received_any_ack = false;
    slot.resync_in_flight = false;
    slot.resync_in_flight_seq = 0;
    slot.resync_sent_tick = 0;
    slot.has_highest_acked = false;
    slot.highest_acked_seq = 0;
    slot.prev_ack_bits = 0;
    slot.adaptive_reorder_window = 3;
    slot.clean_ack_streak = 0;
    slot.view.force_full_resync = true;
}

void ScalableInterestManager::revert_lost_packet_baselines(ClientSlot& slot,
                                                           const SentPacketRecord& pkt) noexcept {
    const uint32_t lost_tick = pkt.server_tick;
    for (const ScalableEntityState& lost_st : pkt.sent_states) {
        auto bit = slot.baselines.find(lost_st.net_id);
        if (bit != slot.baselines.end() && bit->second.last_sent_tick == lost_tick) {
            bit->second.ever_sent = false;
            bit->second.last_sent_tick = 0;
            bit->second.priority_accum += 4.0f;
        }
    }
    for (uint32_t rid : pkt.sent_removed_ids) {
        auto bit = slot.baselines.find(rid);
        if (bit != slot.baselines.end() &&
            bit->second.pending_removal &&
            bit->second.removal_sent_tick == lost_tick) {
            bit->second.pending_removal = false;
            bit->second.removal_sent_tick = 0;
        }
    }
    if (pkt.is_full_resync) {
        // Resync packet was lost: keep force_full_resync armed and allow immediate retry!
        slot.resync_in_flight = false;
        slot.view.force_full_resync = true;
    }
}

void ScalableInterestManager::confirm_acked_packet(ClientSlot& slot,
                                                   const SentPacketRecord& pkt) noexcept {
    slot.acked_baseline_tick = std::max(slot.acked_baseline_tick, pkt.server_tick);
    if (pkt.is_full_resync) {
        slot.view.force_full_resync = false;
        slot.resync_in_flight = false;
    }
    for (uint32_t rid : pkt.sent_removed_ids) {
        auto bit = slot.baselines.find(rid);
        if (bit != slot.baselines.end() &&
            bit->second.pending_removal &&
            pkt.server_tick >= bit->second.last_sent_tick) {
            slot.baselines.erase(bit);
        }
    }
}

void ScalableInterestManager::notify_client_packet_delivery(uint32_t client_id,
                                                            uint16_t packet_seq,
                                                            bool delivered) {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return;
    }
    ClientSlot& slot = clients_[it->second];
    slot.budget.on_delivery_feedback(!delivered);

    for (size_t i = 0; i < slot.pending_packets.size(); ++i) {
        if (slot.pending_packets[i].packet_seq != packet_seq) {
            continue;
        }
        if (delivered) {
            confirm_acked_packet(slot, slot.pending_packets[i]);
        } else {
            revert_lost_packet_baselines(slot, slot.pending_packets[i]);
        }
        slot.pending_packets.erase(slot.pending_packets.begin() + static_cast<std::ptrdiff_t>(i));
        break;
    }
}

void ScalableInterestManager::process_client_acks(uint32_t client_id,
                                                  uint16_t ack,
                                                  uint32_t ack_bits,
                                                  uint32_t* out_acked,
                                                  uint32_t* out_lost) {
    if (out_acked) *out_acked = 0;
    if (out_lost) *out_lost = 0;

    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return;
    }
    ClientSlot& slot = clients_[it->second];
    if (slot.pending_packets.empty()) {
        return;
    }

    // If client hasn't received any snapshot yet (ack == 0 && ack_bits == 0), do not falsely ack/NACK
    // until enough snapshots have been sent without receipt to infer initial loss.
    if (!slot.has_received_any_ack && ack == 0u && ack_bits == 0u) {
        if (slot.pending_packets.size() >= 6u) {
            const SentPacketRecord lost_pkt = std::move(slot.pending_packets.front());
            slot.pending_packets.erase(slot.pending_packets.begin());
            slot.budget.on_delivery_feedback(true);
            revert_lost_packet_baselines(slot, lost_pkt);
            if (out_lost) *out_lost = 1u;
        }
        return;
    }
    slot.has_received_any_ack = true;

    const bool had_highest_before = slot.has_highest_acked;
    const uint16_t prev_highest_acked = slot.highest_acked_seq;
    const uint32_t prev_bits = slot.prev_ack_bits;

    uint32_t acked_count = 0;
    uint32_t lost_count = 0;
    bool observed_reorder = false;

    // First pass: detect late out-of-order arrivals (including spurious-loss packets already evicted
    // from pending_packets!) by inspecting newly-set bits in ack_bits older than prev_highest_acked.
    if (had_highest_before) {
        for (uint32_t bit_idx = 0u; bit_idx < 32u; ++bit_idx) {
            if ((ack_bits & (1u << bit_idx)) == 0u) {
                continue;
            }
            const uint16_t acked_seq = static_cast<uint16_t>(ack - static_cast<uint16_t>(bit_idx + 1u));
            if (seq_greater_than(prev_highest_acked, acked_seq)) {
                const int32_t prev_d = seq_diff(prev_highest_acked, acked_seq);
                if (prev_d >= 1 && prev_d <= 32) {
                    const bool was_previously_acked =
                        (prev_bits & (1u << static_cast<uint32_t>(prev_d - 1))) != 0u;
                    if (!was_previously_acked) {
                        slot.adaptive_reorder_window = std::clamp(
                            std::max(slot.adaptive_reorder_window, prev_d + 2), 3, 16);
                        slot.clean_ack_streak = 0u;
                        observed_reorder = true;
                    }
                }
            }
        }
    }

    for (size_t i = 0; i < slot.pending_packets.size(); ++i) {
        const SentPacketRecord& pkt = slot.pending_packets[i];
        const int32_t d = seq_diff(ack, pkt.packet_seq);
        bool is_acked = (pkt.packet_seq == ack);
        if (!is_acked && d >= 1 && d <= 32) {
            is_acked = (ack_bits & (1u << static_cast<uint32_t>(d - 1))) != 0u;
        }
        if (is_acked && had_highest_before && seq_greater_than(prev_highest_acked, pkt.packet_seq)) {
            const int32_t reorder_depth = seq_diff(prev_highest_acked, pkt.packet_seq);
            slot.adaptive_reorder_window = std::clamp(
                std::max(slot.adaptive_reorder_window, reorder_depth + 2), 3, 16);
            slot.clean_ack_streak = 0u;
            observed_reorder = true;
        }
    }

    const int32_t reorder_window = std::clamp(slot.adaptive_reorder_window, 3, 16);

    size_t write_idx = 0;
    for (size_t i = 0; i < slot.pending_packets.size(); ++i) {
        SentPacketRecord& pkt = slot.pending_packets[i];
        const int32_t d = seq_diff(ack, pkt.packet_seq);
        bool is_acked = (pkt.packet_seq == ack);
        if (!is_acked && d >= 1 && d <= 32) {
            is_acked = (ack_bits & (1u << static_cast<uint32_t>(d - 1))) != 0u;
        }

        if (is_acked) {
            confirm_acked_packet(slot, pkt);
            slot.budget.on_delivery_feedback(false);
            ++acked_count;
            if (!observed_reorder) {
                ++slot.clean_ack_streak;
                if (slot.clean_ack_streak >= 32u && slot.adaptive_reorder_window > 3) {
                    --slot.adaptive_reorder_window;
                    slot.clean_ack_streak = 0u;
                }
            }
            continue;
        }

        const bool is_lost = (d >= reorder_window);
        if (is_lost) {
            slot.budget.on_delivery_feedback(true);
            revert_lost_packet_baselines(slot, pkt);
            ++lost_count;
            continue;
        }

        if (write_idx != i) {
            slot.pending_packets[write_idx] = std::move(slot.pending_packets[i]);
        }
        ++write_idx;
    }
    slot.pending_packets.resize(write_idx);

    if (!slot.has_highest_acked || seq_greater_than(ack, slot.highest_acked_seq)) {
        slot.highest_acked_seq = ack;
        slot.prev_ack_bits = ack_bits;
        slot.has_highest_acked = true;
    } else if (ack == slot.highest_acked_seq) {
        slot.prev_ack_bits |= ack_bits;
    }

    if (out_acked) *out_acked = acked_count;
    if (out_lost) *out_lost = lost_count;
}

const ClientBandwidthBudget* ScalableInterestManager::client_budget(uint32_t client_id) const noexcept {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return nullptr;
    }
    return &clients_[it->second].budget;
}

uint32_t ScalableInterestManager::client_unique_entities_sent(uint32_t client_id) const noexcept {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return 0u;
    }
    return clients_[it->second].unique_entities_replicated;
}

int32_t ScalableInterestManager::client_reorder_window(uint32_t client_id) const noexcept {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return 3;
    }
    return clients_[it->second].adaptive_reorder_window;
}

bool ScalableInterestManager::client_needs_full_resync(uint32_t client_id) const noexcept {
    auto it = client_id_to_slot_.find(client_id);
    if (it == client_id_to_slot_.end()) {
        return false;
    }
    return clients_[it->second].view.force_full_resync;
}

void ScalableInterestManager::rebuild_entities(std::span<const ScalableEntityState> entities) {
    entities_.assign(entities.begin(), entities.end());
    entity_id_to_idx_.clear();
    global_indices_.clear();
    cell_entity_indices_.clear();
    cell_buckets_.clear();
    cell_lookup_.clear();
    max_grid_entity_radius_ = 0.0f;
    has_grid_cells_ = false;
    occupied_min_cell_ = CellCoord{};
    occupied_max_cell_ = CellCoord{};

    if (entities_.empty()) {
        return;
    }

    entity_id_to_idx_.reserve(entities_.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(entities_.size()); ++i) {
        entity_id_to_idx_.emplace(entities_[i].net_id, i);
    }

    struct CellEntry {
        CellCoord coord{};
        uint32_t entity_idx = 0;
    };

    NetworkVector<CellEntry> entries;
    entries.reserve(entities_.size());

    const float large_threshold = config_.cell_size * 16.0f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(entities_.size()); ++i) {
        const float r = std::max(0.0f, entities_[i].interest_radius);
        if (r > large_threshold) {
            global_indices_.push_back(i);
        } else {
            max_grid_entity_radius_ = std::max(max_grid_entity_radius_, r);
            const CellCoord c = to_cell(entities_[i].position);
            if (!has_grid_cells_) {
                occupied_min_cell_ = c;
                occupied_max_cell_ = c;
                has_grid_cells_ = true;
            } else {
                occupied_min_cell_.x = std::min(occupied_min_cell_.x, c.x);
                occupied_min_cell_.y = std::min(occupied_min_cell_.y, c.y);
                occupied_min_cell_.z = std::min(occupied_min_cell_.z, c.z);
                occupied_max_cell_.x = std::max(occupied_max_cell_.x, c.x);
                occupied_max_cell_.y = std::max(occupied_max_cell_.y, c.y);
                occupied_max_cell_.z = std::max(occupied_max_cell_.z, c.z);
            }
            entries.push_back(CellEntry{c, i});
        }
    }

    std::sort(entries.begin(), entries.end(), [](const CellEntry& a, const CellEntry& b) {
        if (a.coord.x != b.coord.x) return a.coord.x < b.coord.x;
        if (a.coord.y != b.coord.y) return a.coord.y < b.coord.y;
        if (a.coord.z != b.coord.z) return a.coord.z < b.coord.z;
        return a.entity_idx < b.entity_idx;
    });

    cell_entity_indices_.reserve(entries.size());
    size_t idx = 0;
    while (idx < entries.size()) {
        const CellCoord coord = entries[idx].coord;
        const uint32_t start = static_cast<uint32_t>(cell_entity_indices_.size());
        while (idx < entries.size() && entries[idx].coord == coord) {
            cell_entity_indices_.push_back(entries[idx].entity_idx);
            ++idx;
        }
        const uint32_t count = static_cast<uint32_t>(cell_entity_indices_.size()) - start;
        const uint32_t bucket_idx = static_cast<uint32_t>(cell_buckets_.size());
        cell_buckets_.push_back(CellBucket{coord, start, count});
        cell_lookup_.emplace(coord, bucket_idx);
    }
}

ReplicationTier ScalableInterestManager::classify_tier(float distance, float client_view_radius) const noexcept {
    const float max_r = std::min(config_.far_radius, std::max(0.0f, client_view_radius));
    if (distance > max_r) {
        return ReplicationTier::Culled;
    }
    if (distance <= config_.near_radius) {
        return ReplicationTier::Near;
    }
    if (distance <= config_.mid_radius) {
        return ReplicationTier::Mid;
    }
    return ReplicationTier::Far;
}

uint32_t ScalableInterestManager::tier_interval_ticks(ReplicationTier tier) const noexcept {
    float target_hz = config_.near_hz;
    switch (tier) {
        case ReplicationTier::Near: target_hz = config_.near_hz; break;
        case ReplicationTier::Mid: target_hz = config_.mid_hz; break;
        case ReplicationTier::Far: target_hz = config_.far_hz; break;
        case ReplicationTier::Culled: return UINT32_MAX;
    }
    const long rounded = std::lround(static_cast<double>(config_.server_tick_hz) / static_cast<double>(std::max(0.1f, target_hz)));
    return static_cast<uint32_t>(std::max<long>(1L, rounded));
}

void ScalableInterestManager::encode_single_client(uint32_t client_slot_idx,
                                                   uint32_t server_tick,
                                                   double dt_sec,
                                                   EncodedClientSnapshot& out) const {
    ClientSlot& slot = clients_[client_slot_idx];

    // Keep force_full_resync armed until ACKed; retry if an in-flight resync went unacked past timeout
    bool emit_full_resync = false;
    if (slot.view.force_full_resync) {
        if (!slot.resync_in_flight) {
            emit_full_resync = true;
        } else if (server_tick >= slot.resync_sent_tick + 6u) {
            slot.resync_in_flight = false;
            emit_full_resync = true;
            for (auto& [nid, base] : slot.baselines) {
                (void)nid;
                base.ever_sent = false;
                base.pending_removal = false;
                base.last_sent_tick = 0;
            }
        }
    }

    out.client_id = slot.view.client_id;
    out.server_tick = server_tick;
    out.baseline_tick = emit_full_resync ? 0u : slot.acked_baseline_tick;
    out.packet_seq = 0;
    out.entity_count = 0;
    out.removed_count = 0;
    out.near_count = 0;
    out.mid_count = 0;
    out.far_count = 0;
    out.deferred_count = 0;
    out.aoi_visible_count = 0;
    out.aoi_culled_count = 0;
    out.spatial_cells_probed = 0;
    out.payload_bytes = 0;
    out.datagram_bytes = 0;
    out.full_state_equivalent_bytes = 0;
    out.delta_encoded_bytes = 0;
    out.full_resync = emit_full_resync;
    out.bw_throttled = false;
    out.used_full_scan_fallback = false;
    out.datagram.clear();

    const size_t max_datagram_bytes = slot.budget.begin_tick(dt_sec);
    if (max_datagram_bytes < kPacketHeaderSize + DeltaSnapshotHeader::kWireSize) {
        out.bw_throttled = !entities_.empty();
        out.observed_kbps = slot.budget.observed_kbps();
        return;
    }
    const size_t max_payload_bytes = std::min(config_.mtu_bytes, max_datagram_bytes - kPacketHeaderSize);

    auto& candidates = slot.scratch_candidates;
    candidates.clear();
    auto& removed_ids = slot.scratch_removed;
    removed_ids.clear();

    const float view_r = std::min(config_.far_radius, std::max(0.0f, slot.view.view_radius));
    const float view_r_sq = view_r * view_r;

    // Identify despawned or AOI-exited entities (with hysteresis) so client known_entities_ never leaks ghosts.
    // Also prune dead !ever_sent entries and retry unacked pending_removal packets after timeout (quiet-world recovery).
    constexpr uint32_t kRemovalRetryTicks = 6u;
    {
        NetworkVector<uint32_t> dead_unsent;
        const float exit_mult = 1.0f + std::max(0.0f, config_.aoi_exit_hysteresis);
        for (const auto& [nid, base] : slot.baselines) {
            auto eit = entity_id_to_idx_.find(nid);
            if (!base.ever_sent) {
                if (eit == entity_id_to_idx_.end()) {
                    dead_unsent.push_back(nid);
                }
                continue;
            }
            if (emit_full_resync) {
                continue;
            }
            if (base.pending_removal && server_tick < base.removal_sent_tick + kRemovalRetryTicks) {
                continue;
            }
            if (eit == entity_id_to_idx_.end()) {
                removed_ids.push_back(nid);
                continue;
            }
            const ScalableEntityState& ent = entities_[eit->second];
            const float dx = ent.position.x - slot.view.view_position.x;
            const float dy = ent.position.y - slot.view.view_position.y;
            const float dz = ent.position.z - slot.view.view_position.z;
            const float dist_sq = dx * dx + dy * dy + dz * dz;
            const float max_r = std::min(view_r, std::max(0.0f, ent.interest_radius));
            const float exit_r = max_r * exit_mult;
            if (dist_sq > exit_r * exit_r) {
                removed_ids.push_back(nid);
            }
        }
        for (uint32_t dead_id : dead_unsent) {
            slot.baselines.erase(dead_id);
        }
        std::sort(removed_ids.begin(), removed_ids.end());
    }

    const size_t full_record_bytes = delta_record_wire_size(ComponentGroupMask::kAll);
    auto consider_entity = [&](uint32_t entity_idx) {
        const ScalableEntityState& ent = entities_[entity_idx];
        const float dx = ent.position.x - slot.view.view_position.x;
        const float dy = ent.position.y - slot.view.view_position.y;
        const float dz = ent.position.z - slot.view.view_position.z;
        const float dist_sq = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(dist_sq) || dist_sq > view_r_sq) {
            return;
        }
        const float ent_r = std::isfinite(ent.interest_radius) ? std::max(0.0f, ent.interest_radius) : 0.0f;
        if (dist_sq > (ent_r * ent_r)) {
            return;
        }
        const float dist = std::sqrt(dist_sq);
        const ReplicationTier tier = classify_tier(dist, slot.view.view_radius);
        if (tier == ReplicationTier::Culled) {
            return;
        }
        ++out.aoi_visible_count;
        const uint32_t interval = tier_interval_ticks(tier);

        auto bit = slot.baselines.find(ent.net_id);
        const bool has_baseline =
            (bit != slot.baselines.end() && bit->second.ever_sent && !bit->second.pending_removal);
        const float accum = (bit != slot.baselines.end()) ? bit->second.priority_accum : 0.0f;

        if (has_baseline && !emit_full_resync) {
            const uint32_t elapsed = (server_tick >= bit->second.last_sent_tick)
                                         ? (server_tick - bit->second.last_sent_tick)
                                         : interval;
            if (elapsed < interval) {
                return;
            }
        }

        const uint8_t delta_mask = (!has_baseline || emit_full_resync)
                                       ? ComponentGroupMask::kAll
                                       : compute_component_delta_mask(ent, bit->second.state);
        if (delta_mask == ComponentGroupMask::kNone) {
            // Unchanged AOI-visible & tier-due entity skipped by delta compression (0 bytes vs full state).
            out.full_state_equivalent_bytes += full_record_bytes;
            return;
        }

        const float tier_w = tier_priority_weight(tier);
        const float owned_boost = (ent.owner_client_id != 0u && ent.owner_client_id == slot.view.client_id) ? 8.0f : 1.0f;
        const float base_score = (std::max(0.05f, ent.base_priority) * tier_w * owned_boost) / std::max(dist, 1.0f);
        const float total_score = base_score + accum;

        candidates.push_back(CandidateItem{
            entity_idx,
            ent.net_id,
            total_score,
            dist,
            tier,
            delta_mask,
            !has_baseline
        });
    };

    const bool view_finite = std::isfinite(slot.view.view_position.x) &&
                             std::isfinite(slot.view.view_position.y) &&
                             std::isfinite(slot.view.view_position.z) &&
                             std::isfinite(view_r);
    if (view_finite && has_grid_cells_ && !cell_lookup_.empty()) {
        const float search_r = view_r;
        const CellCoord raw_cmin = to_cell(Float3{
            slot.view.view_position.x - search_r,
            slot.view.view_position.y - search_r,
            slot.view.view_position.z - search_r
        });
        const CellCoord raw_cmax = to_cell(Float3{
            slot.view.view_position.x + search_r,
            slot.view.view_position.y + search_r,
            slot.view.view_position.z + search_r
        });

        // Clamp cell query volume strictly to the occupied spatial hash bounding box so 2.5D/planar
        // worlds never inflate Y-axis probes and trigger O(N*M) all-pairs fallback scans!
        const CellCoord cmin{
            std::max(raw_cmin.x, occupied_min_cell_.x),
            std::max(raw_cmin.y, occupied_min_cell_.y),
            std::max(raw_cmin.z, occupied_min_cell_.z)
        };
        const CellCoord cmax{
            std::min(raw_cmax.x, occupied_max_cell_.x),
            std::min(raw_cmax.y, occupied_max_cell_.y),
            std::min(raw_cmax.z, occupied_max_cell_.z)
        };

        for (uint32_t gidx : global_indices_) {
            consider_entity(gidx);
        }

        if (cmin.x <= cmax.x && cmin.y <= cmax.y && cmin.z <= cmax.z) {
            const uint64_t probe_limit = std::max<uint64_t>(cell_buckets_.size(), 256ULL);
            const int64_t nx = static_cast<int64_t>(cmax.x) - static_cast<int64_t>(cmin.x) + 1;
            const int64_t ny = static_cast<int64_t>(cmax.y) - static_cast<int64_t>(cmin.y) + 1;
            const int64_t nz = static_cast<int64_t>(cmax.z) - static_cast<int64_t>(cmin.z) + 1;

            bool within_probe_limit = (nx > 0 && ny > 0 && nz > 0);
            if (within_probe_limit) {
                const uint64_t unx = static_cast<uint64_t>(nx);
                const uint64_t uny = static_cast<uint64_t>(ny);
                const uint64_t unz = static_cast<uint64_t>(nz);
                if (unx > probe_limit || uny > probe_limit / unx) {
                    within_probe_limit = false;
                } else {
                    const uint64_t xy = unx * uny;
                    if (unz > probe_limit / xy) {
                        within_probe_limit = false;
                    } else {
                        within_probe_limit = ((xy * unz) <= probe_limit);
                    }
                }
            }

            if (within_probe_limit) {
                for (int64_t cx = cmin.x; cx <= cmax.x; ++cx) {
                    for (int64_t cy = cmin.y; cy <= cmax.y; ++cy) {
                        for (int64_t cz = cmin.z; cz <= cmax.z; ++cz) {
                            ++out.spatial_cells_probed;
                            auto cit = cell_lookup_.find(CellCoord{
                                static_cast<int32_t>(cx),
                                static_cast<int32_t>(cy),
                                static_cast<int32_t>(cz)
                            });
                            if (cit == cell_lookup_.end()) {
                                continue;
                            }
                            const CellBucket& bucket = cell_buckets_[cit->second];
                            for (uint32_t k = 0; k < bucket.count; ++k) {
                                consider_entity(cell_entity_indices_[bucket.offset + k]);
                            }
                        }
                    }
                }
            } else {
                // Only fall back to iterating occupied cell buckets (bounded by occupied cells, never raw all-pairs!)
                out.used_full_scan_fallback = true;
                for (const CellBucket& bucket : cell_buckets_) {
                    if (bucket.coord.x < cmin.x || bucket.coord.x > cmax.x ||
                        bucket.coord.y < cmin.y || bucket.coord.y > cmax.y ||
                        bucket.coord.z < cmin.z || bucket.coord.z > cmax.z) {
                        continue;
                    }
                    ++out.spatial_cells_probed;
                    for (uint32_t k = 0; k < bucket.count; ++k) {
                        consider_entity(cell_entity_indices_[bucket.offset + k]);
                    }
                }
            }
        }
    } else if (view_finite && !global_indices_.empty()) {
        for (uint32_t gidx : global_indices_) {
            consider_entity(gidx);
        }
    }

    const uint32_t total_ents = static_cast<uint32_t>(entities_.size());
    out.aoi_culled_count = (total_ents >= out.aoi_visible_count) ? (total_ents - out.aoi_visible_count) : 0u;

    if (candidates.empty() && removed_ids.empty() && !emit_full_resync) {
        out.observed_kbps = slot.budget.observed_kbps();
        return;
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidateItem& a, const CandidateItem& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.net_id < b.net_id;
    });

    std::array<uint8_t, kMaxPacketPayload> payload_buf{};
    size_t used_payload = DeltaSnapshotHeader::kWireSize;

    // Reserve a modest slice for removals when present so ghost cleanup is never starved
    size_t reserved_removed_bytes = 0u;
    if (!removed_ids.empty() && max_payload_bytes > used_payload + sizeof(uint32_t)) {
        const size_t avail = max_payload_bytes - used_payload;
        const size_t wanted = removed_ids.size() * sizeof(uint32_t);
        reserved_removed_bytes = std::min(wanted, std::max(sizeof(uint32_t), avail / 4u));
    }
    const size_t entity_payload_limit = max_payload_bytes - reserved_removed_bytes;

    NetworkVector<uint32_t> selected_indices;
    selected_indices.reserve(std::min<size_t>(candidates.size(), 64u));

    for (uint32_t ci = 0; ci < static_cast<uint32_t>(candidates.size()); ++ci) {
        const CandidateItem& cand = candidates[ci];
        const size_t rec_size = delta_record_wire_size(cand.delta_mask);
        if (used_payload + rec_size <= entity_payload_limit) {
            used_payload += rec_size;
            selected_indices.push_back(ci);
        } else {
            // Priority accumulator prevents starvation across ticks.
            const ScalableEntityState& ent = entities_[cand.entity_idx];
            EntityBaseline& base = slot.baselines[cand.net_id];
            base.priority_accum += config_.priority_accum_rate *
                                   std::max(0.1f, ent.base_priority) *
                                   tier_priority_weight(cand.tier);
            ++out.deferred_count;
            out.bw_throttled = true;
        }
    }

    const size_t rem_payload_avail = (max_payload_bytes > used_payload) ? (max_payload_bytes - used_payload) : 0u;
    const size_t max_removed_fit = rem_payload_avail / sizeof(uint32_t);
    const size_t removed_to_emit = std::min(removed_ids.size(), max_removed_fit);

    if (selected_indices.empty() && removed_to_emit == 0u && !emit_full_resync) {
        out.observed_kbps = slot.budget.observed_kbps();
        return;
    }

    DeltaSnapshotHeader dsh{};
    dsh.server_tick = server_tick;
    dsh.baseline_tick = emit_full_resync ? 0u : slot.acked_baseline_tick;
    dsh.ack_input_seq = slot.view.ack_input_seq;
    dsh.entity_count = static_cast<uint16_t>(selected_indices.size());
    dsh.removed_count = static_cast<uint16_t>(removed_to_emit);
    dsh.flags = emit_full_resync ? DeltaSnapshotHeader::kFlagFullResync : 0u;

    SpanWriter sw(std::span<uint8_t>(payload_buf.data(), max_payload_bytes));
    if (!write_delta_snapshot_header(sw, dsh)) {
        out.observed_kbps = slot.budget.observed_kbps();
        return;
    }

    SentPacketRecord sent_rec{};
    if (slot.next_packet_seq == 0u) {
        slot.next_packet_seq = 1u;
    }
    sent_rec.packet_seq = slot.next_packet_seq++;
    if (slot.next_packet_seq == 0u) {
        slot.next_packet_seq = 1u;
    }
    sent_rec.server_tick = server_tick;
    sent_rec.is_full_resync = emit_full_resync;
    sent_rec.sent_states.reserve(selected_indices.size());
    sent_rec.sent_removed_ids.reserve(removed_to_emit);

    for (uint32_t ci : selected_indices) {
        const CandidateItem& cand = candidates[ci];
        const ScalableEntityState& ent = entities_[cand.entity_idx];

        DeltaEntityRecord rec{};
        rec.net_id = ent.net_id;
        rec.group_mask = cand.delta_mask;
        rec.tier = cand.tier;
        rec.position = ent.position;
        rec.rotation = ent.rotation;
        rec.velocity = ent.velocity;
        rec.flags = ent.flags;
        rec.custom_state = ent.custom_state;

        if (!write_delta_entity(sw, rec)) {
            break;
        }
        out.full_state_equivalent_bytes += full_record_bytes;
        out.delta_encoded_bytes += delta_record_wire_size(rec.group_mask);

        EntityBaseline& base = slot.baselines[ent.net_id];
        if (slot.ever_replicated_ids.insert(ent.net_id).second) {
            base.ever_counted = true;
            ++slot.unique_entities_replicated;
        }
        base.ever_sent = true;
        base.pending_removal = false;
        base.removal_sent_tick = 0;
        base.state = ent;
        base.last_sent_tick = server_tick;
        base.priority_accum = 0.0f;

        sent_rec.sent_states.push_back(ent);
        ++out.entity_count;
        switch (cand.tier) {
            case ReplicationTier::Near: ++out.near_count; break;
            case ReplicationTier::Mid: ++out.mid_count; break;
            case ReplicationTier::Far: ++out.far_count; break;
            case ReplicationTier::Culled: break;
        }
    }

    for (size_t ri = 0; ri < removed_to_emit; ++ri) {
        const uint32_t rid = removed_ids[ri];
        if (!sw.write_u32_le(rid)) {
            break;
        }
        auto bit = slot.baselines.find(rid);
        if (bit != slot.baselines.end()) {
            bit->second.pending_removal = true;
            bit->second.removal_sent_tick = server_tick;
        }
        sent_rec.sent_removed_ids.push_back(rid);
        ++out.removed_count;
    }

    if (out.entity_count != dsh.entity_count) {
        dsh.entity_count = out.entity_count;
        write_u16_le(payload_buf.data() + 10u, dsh.entity_count);
    }
    if (out.removed_count != dsh.removed_count) {
        dsh.removed_count = out.removed_count;
        write_u16_le(payload_buf.data() + 12u, dsh.removed_count);
    }

    PacketHeader ph{};
    ph.type = PacketType::Snapshot;
    ph.sequence = sent_rec.packet_seq;
    ph.ack = slot.view.ack_input_seq;
    ph.payload_len = static_cast<uint16_t>(sw.offset());

    if (encode_packet(ph, sw.written(), out.datagram).has_value()) {
        out.packet_seq = sent_rec.packet_seq;
        out.payload_bytes = sw.offset();
        out.datagram_bytes = out.datagram.size();
        slot.budget.record_bytes_sent(out.datagram_bytes);

        if (emit_full_resync) {
            // Keep slot.view.force_full_resync armed until an ACK confirms delivery!
            slot.resync_in_flight = true;
            slot.resync_in_flight_seq = sent_rec.packet_seq;
            slot.resync_sent_tick = server_tick;
        }

        if (slot.pending_packets.size() >= kMaxPendingPacketRecords) {
            // Ring overflow (e.g. prolonged blackout): revert evicted baselines, prune despawned, & force full resync!
            const SentPacketRecord evicted = std::move(slot.pending_packets.front());
            slot.pending_packets.erase(slot.pending_packets.begin());
            revert_lost_packet_baselines(slot, evicted);
            NetworkVector<uint32_t> dead_ids;
            for (auto& [nid, base] : slot.baselines) {
                if (entity_id_to_idx_.find(nid) == entity_id_to_idx_.end()) {
                    dead_ids.push_back(nid);
                } else {
                    base.ever_sent = false;
                    base.pending_removal = false;
                    base.last_sent_tick = 0;
                    base.removal_sent_tick = 0;
                }
            }
            for (uint32_t dead_id : dead_ids) {
                slot.baselines.erase(dead_id);
            }
            slot.view.force_full_resync = true;
            slot.resync_in_flight = false;
        }
        slot.pending_packets.push_back(std::move(sent_rec));
    }
    out.observed_kbps = slot.budget.observed_kbps();
}

ScalableEncodeStats ScalableInterestManager::encode_snapshots(
    uint32_t server_tick,
    double dt_sec,
    core::JobSystem* jobs,
    NetworkVector<EncodedClientSnapshot>& out_snapshots) {
    ScalableEncodeStats stats{};
    const uint32_t n_clients = static_cast<uint32_t>(clients_.size());
    stats.client_count = n_clients;
    stats.entity_count = static_cast<uint32_t>(entities_.size());

    out_snapshots.resize(n_clients);
    if (n_clients == 0u) {
        return stats;
    }

    if (jobs != nullptr && jobs->worker_count() > 0u && n_clients > 1u) {
        const uint32_t grain = std::max<uint32_t>(1u, n_clients / std::max<uint32_t>(1u, jobs->worker_count() * 4u));
        const JobHandle handle = jobs->parallel_for(n_clients, grain,
            [this, server_tick, dt_sec, &out_snapshots](uint32_t begin, uint32_t end) {
                for (uint32_t i = begin; i < end; ++i) {
                    encode_single_client(i, server_tick, dt_sec, out_snapshots[i]);
                }
            });
        jobs->wait(handle);
    } else {
        for (uint32_t i = 0; i < n_clients; ++i) {
            encode_single_client(i, server_tick, dt_sec, out_snapshots[i]);
        }
    }

    double sum_kbps = 0.0;
    for (uint32_t i = 0; i < n_clients; ++i) {
        const EncodedClientSnapshot& snap = out_snapshots[i];
        stats.total_bytes += static_cast<uint64_t>(snap.datagram_bytes);
        stats.total_entities_encoded += static_cast<uint64_t>(snap.entity_count);
        stats.near_updates += static_cast<uint64_t>(snap.near_count);
        stats.mid_updates += static_cast<uint64_t>(snap.mid_count);
        stats.far_updates += static_cast<uint64_t>(snap.far_count);
        stats.deferred_entities += static_cast<uint64_t>(snap.deferred_count);
        if (snap.aoi_visible_count + snap.aoi_culled_count > 0u) {
            stats.aoi_total_pairs += static_cast<uint64_t>(snap.aoi_visible_count + snap.aoi_culled_count);
            stats.aoi_culled_pairs += static_cast<uint64_t>(snap.aoi_culled_count);
        }
        stats.spatial_cells_probed += static_cast<uint64_t>(snap.spatial_cells_probed);
        if (snap.used_full_scan_fallback) {
            ++stats.full_scan_fallbacks;
        }
        if (snap.bw_throttled) {
            ++stats.bw_throttled_packets;
        }
        stats.full_state_equivalent_bytes += static_cast<uint64_t>(snap.full_state_equivalent_bytes);
        stats.delta_encoded_bytes += static_cast<uint64_t>(snap.delta_encoded_bytes);
        sum_kbps += snap.observed_kbps;
        stats.max_client_kbps = std::max(stats.max_client_kbps, snap.observed_kbps);
        if (!clients_[i].budget.within_cap(0.5)) {
            stats.all_within_budget = false;
        }
    }
    stats.avg_client_kbps = sum_kbps / static_cast<double>(n_clients);
    return stats;
}

} // namespace stratum::network
