#include "stratum/network/matchmaking.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace stratum::network {

namespace {

// FIPS 180-4 SHA-256 round constants
constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64]{};
    size_t block_len = 0;
    uint64_t total_bits = 0;

    void transform(const uint8_t b[64]) noexcept {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(b[i * 4 + 0]) << 24u) |
                   (static_cast<uint32_t>(b[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(b[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t bv = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kSha256K[static_cast<size_t>(i)] + w[i];
            const uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const uint32_t maj = (a & bv) ^ (a & c) ^ (bv & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = bv;
            bv = a;
            a = temp1 + temp2;
        }

        state[0] += a;
        state[1] += bv;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(std::span<const uint8_t> data) noexcept {
        for (uint8_t byte : data) {
            block[block_len++] = byte;
            total_bits += 8ULL;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() noexcept {
        const uint64_t bit_len = total_bits;
        block[block_len++] = 0x80u;
        if (block_len > 56u) {
            while (block_len < 64u) {
                block[block_len++] = 0u;
            }
            transform(block);
            block_len = 0;
        }
        while (block_len < 56u) {
            block[block_len++] = 0u;
        }
        for (int i = 0; i < 8; ++i) {
            block[56 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        transform(block);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return out;
    }
};

bool constant_time_eq32(const std::array<uint8_t, 32>& a,
                        const std::array<uint8_t, 32>& b) noexcept {
    uint8_t diff = 0u;
    for (size_t i = 0; i < 32u; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0u;
}

} // namespace

std::array<uint8_t, 32> sha256(std::span<const uint8_t> data) noexcept {
    Sha256Ctx ctx{};
    ctx.update(data);
    return ctx.finish();
}

std::array<uint8_t, 32> hmac_sha256(std::span<const uint8_t> key,
                                    std::span<const uint8_t> message) noexcept {
    std::array<uint8_t, 64> key_block{};
    if (key.size() > 64u) {
        const auto hk = sha256(key);
        std::memcpy(key_block.data(), hk.data(), 32u);
    } else if (!key.empty()) {
        std::memcpy(key_block.data(), key.data(), key.size());
    }

    std::array<uint8_t, 64> ipad{};
    std::array<uint8_t, 64> opad{};
    for (size_t i = 0; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(key_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(key_block[i] ^ 0x5cu);
    }

    Sha256Ctx inner{};
    inner.update(ipad);
    inner.update(message);
    const auto inner_hash = inner.finish();

    Sha256Ctx outer{};
    outer.update(opad);
    outer.update(inner_hash);
    return outer.finish();
}

// --- MatchToken ---

MatchTokenPayload MatchToken::to_wire_payload() const noexcept {
    MatchTokenPayload wire{};
    wire.session_id = session_id;
    wire.issued_at_ms = issued_at_ms;
    wire.expires_at_ms = expires_at_ms;
    wire.player_id = player_id;
    wire.shard_id = shard_id;
    wire.skill_rating = skill_rating;
    const size_t n = std::min(region.size(), MatchTokenPayload::kMaxRegionLen);
    wire.region_len = static_cast<uint8_t>(n);
    for (size_t i = 0; i < n; ++i) {
        wire.region[i] = region[i];
    }
    wire.signature = signature;
    return wire;
}

MatchToken MatchToken::from_wire_payload(const MatchTokenPayload& wire) {
    MatchToken tok{};
    tok.session_id = wire.session_id;
    tok.issued_at_ms = wire.issued_at_ms;
    tok.expires_at_ms = wire.expires_at_ms;
    tok.player_id = wire.player_id;
    tok.shard_id = wire.shard_id;
    tok.skill_rating = wire.skill_rating;
    const size_t n = std::min<size_t>(wire.region_len, MatchTokenPayload::kMaxRegionLen);
    tok.region.assign(wire.region.data(), n);
    tok.signature = wire.signature;
    return tok;
}

// --- MatchTokenSigner ---

MatchTokenSigner::MatchTokenSigner(std::string_view secret_key) noexcept {
    set_secret(secret_key);
}

MatchTokenSigner::MatchTokenSigner(const std::array<uint8_t, 32>& raw_key) noexcept
    : key_(raw_key) {}

void MatchTokenSigner::set_secret(std::string_view secret_key) noexcept {
    const auto* ptr = reinterpret_cast<const uint8_t*>(secret_key.data());
    key_ = sha256(std::span<const uint8_t>(ptr, secret_key.size()));
}

std::array<uint8_t, 32> MatchTokenSigner::compute_tag(const MatchTokenPayload& wire) const noexcept {
    std::array<uint8_t, MatchTokenPayload::kWireSize - MatchTokenPayload::kSignatureSize> body{};
    SpanWriter sw(body);
    (void)sw.write_u64_le(wire.session_id);
    (void)sw.write_u64_le(wire.issued_at_ms);
    (void)sw.write_u64_le(wire.expires_at_ms);
    (void)sw.write_u32_le(wire.player_id);
    (void)sw.write_u32_le(wire.shard_id);
    (void)sw.write_u16_le(wire.skill_rating);
    (void)sw.write_u8(wire.region_len);
    std::array<uint8_t, MatchTokenPayload::kMaxRegionLen> reg_bytes{};
    for (size_t i = 0; i < MatchTokenPayload::kMaxRegionLen; ++i) {
        reg_bytes[i] = static_cast<uint8_t>(wire.region[i]);
    }
    (void)sw.write_bytes(reg_bytes);
    return hmac_sha256(key_, sw.written());
}

void MatchTokenSigner::sign(MatchToken& token) const noexcept {
    const MatchTokenPayload wire = token.to_wire_payload();
    token.signature = compute_tag(wire);
}

bool MatchTokenSigner::verify(const MatchToken& token, uint64_t now_ms) const noexcept {
    return verify_wire(token.to_wire_payload(), now_ms);
}

bool MatchTokenSigner::verify_wire(const MatchTokenPayload& wire, uint64_t now_ms) const noexcept {
    if (wire.region_len > MatchTokenPayload::kMaxRegionLen) {
        return false;
    }
    if (wire.expires_at_ms < wire.issued_at_ms) {
        return false;
    }
    if (now_ms < wire.issued_at_ms || now_ms > wire.expires_at_ms) {
        return false;
    }
    const auto expected = compute_tag(wire);
    return constant_time_eq32(expected, wire.signature);
}

// --- SessionDirectory ---

SessionDirectory::~SessionDirectory() {
    clear();
}

void SessionDirectory::clear() noexcept {
    sessions_.clear();
    next_session_id_ = 1;
}

uint64_t SessionDirectory::register_session(const SessionInfo& info, double now_sec) {
    SessionInfo stored = info;
    stored.session_id = (info.session_id != 0ULL) ? info.session_id : next_session_id_++;
    if (stored.session_id >= next_session_id_) {
        next_session_id_ = stored.session_id + 1ULL;
    }
    stored.last_heartbeat_sec = now_sec;
    stored.shard_count = std::max<uint32_t>(1u, stored.shard_count);
    stored.max_players = std::max<uint32_t>(1u, stored.max_players);
    sessions_[stored.session_id] = std::move(stored);
    return stored.session_id;
}

bool SessionDirectory::unregister_session(uint64_t session_id) {
    return sessions_.erase(session_id) > 0u;
}

bool SessionDirectory::update_heartbeat(uint64_t session_id, double now_sec, uint32_t current_players) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    it->second.last_heartbeat_sec = now_sec;
    it->second.current_players = current_players;
    return true;
}

size_t SessionDirectory::evict_stale_sessions(double now_sec,
                                              double timeout_sec,
                                              std::vector<uint64_t>* out_evicted) {
    size_t evicted = 0;
    for (auto it = sessions_.begin(); it != sessions_.end();) {
        if ((now_sec - it->second.last_heartbeat_sec) > timeout_sec) {
            if (out_evicted) {
                out_evicted->push_back(it->first);
            }
            it = sessions_.erase(it);
            ++evicted;
        } else {
            ++it;
        }
    }
    return evicted;
}

SessionInfo* SessionDirectory::find_session(uint64_t session_id) noexcept {
    auto it = sessions_.find(session_id);
    return (it != sessions_.end()) ? &it->second : nullptr;
}

const SessionInfo* SessionDirectory::find_session(uint64_t session_id) const noexcept {
    auto it = sessions_.find(session_id);
    return (it != sessions_.end()) ? &it->second : nullptr;
}

void SessionDirectory::query_sessions(std::string_view region_filter,
                                      bool only_with_capacity,
                                      std::vector<SessionInfo>& out_sessions) const {
    out_sessions.clear();
    for (const auto& kv : sessions_) {
        const SessionInfo& s = kv.second;
        if (!region_filter.empty() && s.region != region_filter) {
            continue;
        }
        if (only_with_capacity && (!s.accepting_players || s.current_players >= s.max_players)) {
            continue;
        }
        out_sessions.push_back(s);
    }
    std::sort(out_sessions.begin(), out_sessions.end(), [](const SessionInfo& a, const SessionInfo& b) {
        return a.session_id < b.session_id;
    });
}

bool SessionDirectory::reserve_slot(uint64_t session_id, uint32_t player_id) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    SessionInfo& s = it->second;
    if (!s.accepting_players) {
        return false;
    }
    for (uint32_t pid : s.roster_player_ids) {
        if (pid == player_id) {
            return true; // Idempotent re-reservation for reconnect
        }
    }
    if (s.current_players >= s.max_players) {
        return false;
    }
    s.roster_player_ids.push_back(player_id);
    ++s.current_players;
    return true;
}

bool SessionDirectory::release_slot(uint64_t session_id, uint32_t player_id) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    SessionInfo& s = it->second;
    for (size_t i = 0; i < s.roster_player_ids.size(); ++i) {
        if (s.roster_player_ids[i] == player_id) {
            s.roster_player_ids.erase(s.roster_player_ids.begin() + static_cast<std::ptrdiff_t>(i));
            if (s.current_players > 0u) {
                --s.current_players;
            }
            return true;
        }
    }
    return false;
}

// --- Matchmaker ---

Matchmaker::Matchmaker(const MatchTokenSigner& signer, const MatchmakerConfig& cfg)
    : signer_(signer), config_(cfg) {}

Matchmaker::~Matchmaker() {
    clear();
}

void Matchmaker::clear() noexcept {
    queue_.clear();
    queue_.shrink_to_fit();
}

Status Matchmaker::enqueue_ticket(const MatchTicket& ticket) {
    if (ticket.player_id == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "MatchTicket player_id must be non-zero"));
    }
    for (MatchTicket& existing : queue_) {
        if (existing.player_id == ticket.player_id) {
            existing = ticket;
            return {};
        }
    }
    queue_.push_back(ticket);
    return {};
}

bool Matchmaker::cancel_ticket(uint32_t player_id) {
    for (size_t i = 0; i < queue_.size(); ++i) {
        if (queue_[i].player_id == player_id) {
            queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(i));
            return true;
        }
    }
    return false;
}

Result<MatchAssignment> Matchmaker::match_single_player(SessionDirectory& directory,
                                                        const MatchTicket& ticket,
                                                        double now_sec,
                                                        uint64_t now_ms) {
    const double waited_sec = std::max(0.0, now_sec - ticket.queued_at_sec);
    const double expanded = static_cast<double>(ticket.max_skill_delta) + waited_sec * config_.skill_expand_per_sec;
    const uint32_t effective_delta = static_cast<uint32_t>(
        std::min<double>(expanded, static_cast<double>(config_.max_expanded_skill_delta)));

    std::vector<SessionInfo> candidates;
    directory.query_sessions(ticket.region, true, candidates);
    if (candidates.empty() && config_.allow_cross_region_fallback && waited_sec >= config_.cross_region_wait_sec) {
        directory.query_sessions("", true, candidates);
    }

    uint64_t best_session_id = 0;
    double best_score = 1e18;
    bool found = false;

    for (const SessionInfo& s : candidates) {
        if (ticket.skill_rating < s.min_skill || ticket.skill_rating > s.max_skill) {
            continue;
        }
        const uint32_t skill_diff = (ticket.skill_rating >= s.avg_skill)
                                        ? static_cast<uint32_t>(ticket.skill_rating - s.avg_skill)
                                        : static_cast<uint32_t>(s.avg_skill - ticket.skill_rating);
        if (skill_diff > effective_delta) {
            continue;
        }
        const double region_penalty = (s.region == ticket.region) ? 0.0 : 500.0;
        const double fill_ratio = static_cast<double>(s.current_players) / static_cast<double>(std::max<uint32_t>(1u, s.max_players));
        const double fill_bonus = -50.0 * fill_ratio; // Prefer populating active sessions
        const double score = static_cast<double>(skill_diff) + region_penalty + fill_bonus;
        if (!found || score < best_score) {
            found = true;
            best_score = score;
            best_session_id = s.session_id;
        }
    }

    if (!found) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No matching session found for player"));
    }

    SessionInfo* chosen = directory.find_session(best_session_id);
    if (!chosen || !directory.reserve_slot(best_session_id, ticket.player_id)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Failed to reserve slot in chosen session"));
    }

    const uint32_t assigned_shard = (ticket.preferred_shard_id < chosen->shard_count)
                                        ? ticket.preferred_shard_id
                                        : (ticket.player_id % std::max<uint32_t>(1u, chosen->shard_count));

    MatchToken token{};
    token.session_id = chosen->session_id;
    token.issued_at_ms = now_ms;
    token.expires_at_ms = now_ms + config_.token_ttl_ms;
    token.player_id = ticket.player_id;
    token.shard_id = assigned_shard;
    token.skill_rating = ticket.skill_rating;
    token.region = chosen->region;
    signer_.sign(token);

    MatchAssignment out{};
    out.player_id = ticket.player_id;
    out.session_id = chosen->session_id;
    out.shard_id = assigned_shard;
    out.server_address = chosen->address;
    out.token = std::move(token);
    return out;
}

size_t Matchmaker::match_tick(SessionDirectory& directory,
                              double now_sec,
                              uint64_t now_ms,
                              std::vector<MatchAssignment>& out_assignments) {
    size_t matched = 0;
    NetworkVector<MatchTicket> remaining;
    remaining.reserve(queue_.size());

    for (const MatchTicket& ticket : queue_) {
        auto res = match_single_player(directory, ticket, now_sec, now_ms);
        if (res.has_value()) {
            out_assignments.push_back(std::move(*res));
            ++matched;
        } else {
            remaining.push_back(ticket);
        }
    }
    queue_ = std::move(remaining);
    return matched;
}

} // namespace stratum::network
