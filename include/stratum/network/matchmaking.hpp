#pragma once

#include "stratum/core/error.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/transport.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::network {

// Clean-room SHA-256 and HMAC-SHA256 for cryptographically signed join tokens (zero external deps).
[[nodiscard]] std::array<uint8_t, 32> sha256(std::span<const uint8_t> data) noexcept;
[[nodiscard]] std::array<uint8_t, 32> hmac_sha256(std::span<const uint8_t> key,
                                                  std::span<const uint8_t> message) noexcept;

struct MatchToken {
    uint64_t session_id = 0;
    uint64_t issued_at_ms = 0;
    uint64_t expires_at_ms = 0;
    uint32_t player_id = 0;
    uint32_t shard_id = 0;
    uint16_t skill_rating = 1000;
    std::string region;
    std::array<uint8_t, 32> signature{};

    [[nodiscard]] MatchTokenPayload to_wire_payload() const noexcept;
    [[nodiscard]] static MatchToken from_wire_payload(const MatchTokenPayload& wire);
};

class MatchTokenSigner {
public:
    explicit MatchTokenSigner(std::string_view secret_key = "stratum-default-match-secret") noexcept;
    explicit MatchTokenSigner(const std::array<uint8_t, 32>& raw_key) noexcept;

    void set_secret(std::string_view secret_key) noexcept;
    void set_key(const std::array<uint8_t, 32>& raw_key) noexcept { key_ = raw_key; }

    void sign(MatchToken& token) const noexcept;
    [[nodiscard]] bool verify(const MatchToken& token, uint64_t now_ms) const noexcept;
    [[nodiscard]] bool verify_wire(const MatchTokenPayload& wire, uint64_t now_ms) const noexcept;

private:
    [[nodiscard]] std::array<uint8_t, 32> compute_tag(const MatchTokenPayload& wire) const noexcept;

    std::array<uint8_t, 32> key_{};
};

struct SessionInfo {
    uint64_t session_id = 0;
    std::string name;
    std::string region;
    NetAddress address{};
    uint32_t shard_count = 1;
    uint32_t max_players = 64;
    uint32_t current_players = 0;
    uint16_t min_skill = 0;
    uint16_t max_skill = 5000;
    uint16_t avg_skill = 1000;
    double last_heartbeat_sec = 0.0;
    bool accepting_players = true;
    NetworkVector<uint32_t> roster_player_ids;
};

class SessionDirectory {
public:
    SessionDirectory() = default;
    ~SessionDirectory();

    SessionDirectory(const SessionDirectory&) = delete;
    SessionDirectory& operator=(const SessionDirectory&) = delete;

    [[nodiscard]] uint64_t register_session(const SessionInfo& info, double now_sec);
    bool unregister_session(uint64_t session_id);
    bool update_heartbeat(uint64_t session_id, double now_sec, uint32_t current_players);
    size_t evict_stale_sessions(double now_sec,
                                double timeout_sec,
                                std::vector<uint64_t>* out_evicted = nullptr);

    [[nodiscard]] SessionInfo* find_session(uint64_t session_id) noexcept;
    [[nodiscard]] const SessionInfo* find_session(uint64_t session_id) const noexcept;
    void query_sessions(std::string_view region_filter,
                        bool only_with_capacity,
                        std::vector<SessionInfo>& out_sessions) const;

    [[nodiscard]] bool reserve_slot(uint64_t session_id, uint32_t player_id);
    [[nodiscard]] bool release_slot(uint64_t session_id, uint32_t player_id);
    [[nodiscard]] size_t session_count() const noexcept { return sessions_.size(); }

    void clear() noexcept;

private:
    using SessionMap = std::unordered_map<
        uint64_t,
        SessionInfo,
        std::hash<uint64_t>,
        std::equal_to<uint64_t>,
        NetworkAllocator<std::pair<const uint64_t, SessionInfo>>>;

    uint64_t next_session_id_ = 1;
    SessionMap sessions_;
};

struct MatchTicket {
    uint32_t player_id = 0;
    std::string region;
    uint16_t skill_rating = 1000;
    uint16_t max_skill_delta = 250;
    double queued_at_sec = 0.0;
    uint32_t preferred_shard_id = 0;
};

struct MatchAssignment {
    uint32_t player_id = 0;
    uint64_t session_id = 0;
    uint32_t shard_id = 0;
    NetAddress server_address{};
    MatchToken token{};
};

struct MatchmakerConfig {
    uint64_t token_ttl_ms = 30000ULL;
    double skill_expand_per_sec = 25.0;
    uint16_t max_expanded_skill_delta = 1000;
    bool allow_cross_region_fallback = false;
    double cross_region_wait_sec = 10.0;
};

class Matchmaker {
public:
    explicit Matchmaker(const MatchTokenSigner& signer = MatchTokenSigner{},
                        const MatchmakerConfig& cfg = {});
    ~Matchmaker();

    Matchmaker(const Matchmaker&) = delete;
    Matchmaker& operator=(const Matchmaker&) = delete;
    Matchmaker(Matchmaker&&) noexcept = default;
    Matchmaker& operator=(Matchmaker&&) noexcept = default;

    void set_signer(const MatchTokenSigner& signer) noexcept { signer_ = signer; }
    void set_config(const MatchmakerConfig& cfg) noexcept { config_ = cfg; }
    [[nodiscard]] const MatchmakerConfig& config() const noexcept { return config_; }
    [[nodiscard]] const MatchTokenSigner& signer() const noexcept { return signer_; }

    [[nodiscard]] Status enqueue_ticket(const MatchTicket& ticket);
    bool cancel_ticket(uint32_t player_id);
    [[nodiscard]] size_t queued_count() const noexcept { return queue_.size(); }

    size_t match_tick(SessionDirectory& directory,
                      double now_sec,
                      uint64_t now_ms,
                      std::vector<MatchAssignment>& out_assignments);

    [[nodiscard]] Result<MatchAssignment> match_single_player(SessionDirectory& directory,
                                                              const MatchTicket& ticket,
                                                              double now_sec,
                                                              uint64_t now_ms);

    void clear() noexcept;

private:
    MatchTokenSigner signer_;
    MatchmakerConfig config_{};
    NetworkVector<MatchTicket> queue_;
};

} // namespace stratum::network
