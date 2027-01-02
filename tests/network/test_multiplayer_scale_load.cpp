#include "stratum/core/crash_reporter.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/lag_compensation.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/scalable_interest.hpp"
#include "stratum/network/scale_load_harness.hpp"
#include "stratum/network/transport.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
    #include <cerrno>
    #include <csignal>
    #include <spawn.h>
    #include <sys/resource.h>
    #include <sys/wait.h>
    #include <unistd.h>
    #if defined(__APPLE__)
        #include <crt_externs.h>
    #else
        extern char** environ;
    #endif
#endif

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::network;

namespace {

#if defined(NDEBUG)
constexpr bool kRelaxedPerfBuild = core::is_compiled_with_sanitizer();
#else
constexpr bool kRelaxedPerfBuild = true;
#endif
constexpr double kScaleTickP99BudgetMs = kRelaxedPerfBuild ? 180.0 : 25.0;

fs::path g_self_exe_path;

#if !defined(_WIN32) || defined(STRATUM_AETHER_CITADEL_PATH)
std::atomic<uint64_t> g_scratch_seq{0ULL};

struct NvmeScratchDir {
    fs::path path;
    explicit NvmeScratchDir(std::string_view tag) {
        const uint64_t seq = g_scratch_seq.fetch_add(1ULL, std::memory_order_relaxed);
        const fs::path base = g_self_exe_path.empty() ? fs::current_path() : g_self_exe_path.parent_path();
        path = base / ("_mp_scale_" + std::string(tag) + "_" +
                       std::to_string(core::os_pid()) + "_" + std::to_string(seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeScratchDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string path_to_utf8(const fs::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}
#endif

#if defined(STRATUM_AETHER_CITADEL_PATH)
std::string read_all_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}
#endif

#if !defined(_WIN32)
bool parse_u64_sv(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t val = 0ULL;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = val;
    return true;
}

double parse_f64_str(const std::string& s, double def = 0.0) noexcept {
    char* endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (!endp || endp == s.c_str() || !std::isfinite(v)) return def;
    return v;
}

std::unordered_map<std::string, std::string> read_kv_file(const fs::path& p) {
    std::unordered_map<std::string, std::string> out;
    std::ifstream ifs(p, std::ios::binary);
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0u) continue;
        out.emplace(line.substr(0u, eq), line.substr(eq + 1u));
    }
    return out;
}

uint64_t kv_u64(const std::unordered_map<std::string, std::string>& m, const std::string& k, uint64_t def = 0ULL) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    uint64_t v = def;
    return parse_u64_sv(it->second, v) ? v : def;
}

double kv_f64(const std::unordered_map<std::string, std::string>& m, const std::string& k, double def = 0.0) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    return parse_f64_str(it->second, def);
}

bool write_text_atomic(const fs::path& dst, const std::string& content) {
    const fs::path tmp = fs::path(dst.string() + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs) return false;
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    return !ec;
}

bool wait_for_file(const fs::path& p, uint32_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (int iter = 0; iter < 10000; ++iter) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) {
            return true;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

// POSIX async child process launcher (posix_spawn from main thread: zero fork-in-threads TSan hazards).
class PosixChildProcess {
public:
    PosixChildProcess() = default;
    ~PosixChildProcess() {
        if (running_) {
            terminate_and_reap();
        }
    }

    PosixChildProcess(const PosixChildProcess&) = delete;
    PosixChildProcess& operator=(const PosixChildProcess&) = delete;

    PosixChildProcess(PosixChildProcess&& other) noexcept { *this = std::move(other); }
    PosixChildProcess& operator=(PosixChildProcess&& other) noexcept {
        if (this != &other) {
            if (running_) terminate_and_reap();
            pid_ = other.pid_;
            running_ = other.running_;
            other.pid_ = -1;
            other.running_ = false;
        }
        return *this;
    }

    bool spawn(const fs::path& exe, const std::vector<std::string>& args) {
        std::string exe_str = path_to_utf8(exe);
        std::vector<std::string> storage;
        storage.reserve(args.size() + 1u);
        storage.push_back(exe_str);
        for (const std::string& a : args) {
            storage.push_back(a);
        }
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(storage.size() + 1u);
        for (std::string& s : storage) {
            argv_ptrs.push_back(s.data());
        }
        argv_ptrs.push_back(nullptr);

#if defined(__APPLE__)
        char** envp = *_NSGetEnviron();
#else
        char** envp = environ;
#endif
        pid_t child_pid = -1;
        const int rc = ::posix_spawn(&child_pid, exe_str.c_str(), nullptr, nullptr, argv_ptrs.data(), envp);
        if (rc != 0) {
            return false;
        }
        pid_ = child_pid;
        running_ = true;
        return true;
    }

    int wait(uint32_t timeout_ms = 35000u) {
        if (!running_) return -1;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        int status = 0;
        for (int iter = 0; iter < 12000; ++iter) {
            const pid_t w = ::waitpid(pid_, &status, WNOHANG);
            if (w == pid_) {
                pid_ = -1;
                running_ = false;
                if (WIFEXITED(status)) return WEXITSTATUS(status);
                if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
                return -1;
            }
            if (w < 0 && errno != EINTR) {
                pid_ = -1;
                running_ = false;
                return -1;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                terminate_and_reap();
                return -2;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        terminate_and_reap();
        return -2;
    }

    void terminate_and_reap() noexcept {
        if (!running_) return;
        running_ = false;
        if (pid_ > 0) {
            (void)::kill(pid_, SIGKILL);
            int status = 0;
            for (int iter = 0; iter < 200; ++iter) {
                const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                if (w == pid_ || (w < 0 && errno != EINTR)) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            pid_ = -1;
        }
    }

private:
    pid_t pid_ = -1;
    bool running_ = false;
};

// ============================================================================
// POSIX Multi-Process OS UDP Server & Worker Entrypoints (64 Concurrent Clients)
// ============================================================================

int run_worker_scale_server(const std::unordered_map<std::string, std::string>& opts) {
    const fs::path ready_file(opts.at("ready"));
    const fs::path stop_file(opts.at("stop"));
    const fs::path report_file(opts.at("report"));
    const uint32_t max_duration_ms = static_cast<uint32_t>(kv_u64(opts, "max-ms", 25000ULL));

    uint32_t peak_clients = 0u;
    uint64_t total_connects = 0ULL;
    uint64_t total_disconnects = 0ULL;
    uint64_t total_reconnects = 0ULL;
    uint64_t lag_hits = 0ULL;
    uint64_t lag_rejected = 0ULL;
    uint64_t full_scan_fallbacks = 0ULL;
    double aoi_cull_ratio = 0.0;
    uint32_t ghost_remaining = 0u;
    uint32_t leaked_slots = 0u;

    {
        DedicatedServerConfig scfg{};
        scfg.use_udp = true;
        scfg.use_simulated_impairment_clock = false; // Real WallClock OS UDP!
        scfg.port = 0u;
        scfg.shard_count = 4u;
        scfg.max_clients = 128u;
        scfg.tick_rate_hz = 20.0f;
        scfg.client_budget_kbps = 64.0;
        scfg.heartbeat_timeout_sec = 1.4;
        scfg.reconnect_grace_sec = 0.6;
        scfg.world_min = Float3{-320.0f, -50.0f, -320.0f};
        scfg.world_max = Float3{320.0f, 50.0f, 320.0f};
        scfg.aoi_cell_size = 32.0f;
        scfg.aoi_near_radius = 45.0f;
        scfg.aoi_mid_radius = 85.0f;
        scfg.aoi_far_radius = 135.0f;
        scfg.client_view_radius = 135.0f;
        scfg.entity_interest_radius = 135.0f;
        scfg.spread_client_spawns = true;
        scfg.worker_threads = 2u;
        scfg.require_match_token = true;
        scfg.token_secret = "stratum-mp-scale-udp-secret";
        scfg.impairment_profile = make_impairment_profile(NetworkImpairmentPreset::Wifi, 0x5CA1E001ULL);
        scfg.impairment_profile.bandwidth_kbps *= 64.0; // Aggregate datacenter NIC for 64 real UDP clients

        DedicatedServer srv;
        if (auto st = srv.init(scfg); !st) {
            std::fprintf(stderr, "scale-server init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        std::vector<uint32_t> ambient_ids;
        std::vector<uint32_t> moving_ids;
        ambient_ids.reserve(128u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            const float fx = static_cast<float>((i * 73u + 19u) % 997u) / 997.0f;
            const float fz = static_cast<float>((i * 137u + 41u) % 991u) / 991.0f;
            const Float3 pos{-300.0f + fx * 600.0f, 1.0f, -300.0f + fz * 600.0f};
            const bool moving = ((i & 1u) == 0u);
            const Float3 vel = moving ? Float3{(i & 2u) ? 4.5f : -4.5f, 0.0f, (i & 4u) ? 3.0f : -3.0f}
                                      : Float3{0.0f, 0.0f, 0.0f};
            if (auto r = srv.spawn_world_entity(60000u + i, pos, vel, 0.85f, 0u); r.has_value()) {
                ambient_ids.push_back(*r);
                if (moving) moving_ids.push_back(*r);
            }
        }

        std::ostringstream rdy;
        rdy << "port=" << srv.bound_port() << "\n"
            << "session_id=" << srv.session_id() << "\n";
        if (!write_text_atomic(ready_file, rdy.str())) {
            srv.shutdown();
            return 2;
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kStepMs = std::chrono::milliseconds(50);
        uint32_t tick_idx = 0u;
        bool stop_seen = false;
        uint32_t post_stop_ticks = 0u;

        // Bounded loop (max 8000 iterations)
        for (int iter = 0; iter < 8000; ++iter) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(now - t_start).count();
            if (elapsed_ms >= static_cast<double>(max_duration_ms)) {
                break;
            }
            if (!stop_seen) {
                std::error_code ec;
                if (fs::is_regular_file(stop_file, ec)) {
                    stop_seen = true;
                    if (srv.impaired_transport() != nullptr) {
                        srv.impaired_transport()->set_profile(NetworkImpairmentProfile{});
                    }
                }
            }

            if (srv.impaired_transport() != nullptr) {
                srv.impaired_transport()->pump();
            }

            if (now >= next_tick) {
                next_tick += kStepMs;
                ++tick_idx;

                for (uint32_t mid : moving_ids) {
                    if (ShardEntityRecord* rec = srv.shards().find_authoritative_entity(mid)) {
                        if (rec->position.x < -305.0f || rec->position.x > 305.0f) rec->velocity.x = -rec->velocity.x;
                        if (rec->position.z < -305.0f || rec->position.z > 305.0f) rec->velocity.z = -rec->velocity.z;
                    }
                }

                srv.tick(0.05);

                if (!stop_seen && tick_idx >= 12u && (tick_idx % 4u) == 0u && !moving_ids.empty()) {
                    const uint32_t tid = moving_ids[(tick_idx / 4u) % moving_ids.size()];
                    HistoricalPose hp{};
                    const double rtt_sec = 0.120;
                    const double interp_sec = 0.050;
                    if (srv.lag_comp().sample_pose_strict(tid, srv.now_sec() - (rtt_sec * 0.5 + interp_sec), hp)) {
                        const Vec3 tp(hp.position);
                        const Vec3 orig = tp + Vec3(0.0f, 0.0f, -10.0f);
                        LagCompHitRequest good{};
                        good.origin = orig;
                        good.direction = normalize(tp - orig);
                        good.max_dist = 30.0f;
                        good.expected_target_net_id = tid;
                        good.client_rtt_sec = rtt_sec;
                        good.interp_delay_sec = interp_sec;
                        const auto gres = srv.verify_lag_compensated_hit(good);
                        if (gres.hit && gres.hit_net_id == tid) {
                            ++lag_hits;
                        }
                        LagCompHitRequest bad = good;
                        bad.use_shot_time = true;
                        bad.shot_time_sec = srv.now_sec() + 1.0; // future timestamp
                        const auto bres = srv.verify_lag_compensated_hit(bad);
                        if (!bres.hit && bres.reject_reason == LagCompRejectReason::FutureTimestamp) {
                            ++lag_rejected;
                        }
                    }
                }

                if (stop_seen) {
                    ++post_stop_ticks;
                    if ((srv.stats().active_clients == 0u &&
                         srv.shards().total_authoritative_count() <= static_cast<uint32_t>(ambient_ids.size())) ||
                        post_stop_ticks >= 55u) {
                        break;
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        const DedicatedServerStats active_st = srv.stats();
        for (uint32_t aid : ambient_ids) {
            (void)srv.remove_world_entity(aid);
        }
        srv.tick(0.05);

        const DedicatedServerStats st = srv.stats();
        peak_clients = active_st.peak_clients;
        total_connects = st.total_connects;
        total_disconnects = st.total_disconnects;
        total_reconnects = st.total_reconnects;
        full_scan_fallbacks = active_st.full_scan_fallbacks;
        aoi_cull_ratio = (active_st.aoi_total_pairs > 0ULL)
                             ? (static_cast<double>(active_st.aoi_culled_pairs) /
                                static_cast<double>(active_st.aoi_total_pairs))
                             : 0.0;
        ghost_remaining = std::max({
            srv.shards().total_authoritative_count(),
            srv.shards().total_ghost_count(),
            static_cast<uint32_t>(srv.physics_body_count()),
            static_cast<uint32_t>(srv.lag_comp().tracked_entity_count())
        });
        leaked_slots = st.active_clients + static_cast<uint32_t>(srv.interest().client_count());
        srv.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rep;
    rep << "peak_clients=" << peak_clients << "\n"
        << "total_connects=" << total_connects << "\n"
        << "total_disconnects=" << total_disconnects << "\n"
        << "total_reconnects=" << total_reconnects << "\n"
        << "lag_hits=" << lag_hits << "\n"
        << "lag_rejected=" << lag_rejected << "\n"
        << "aoi_cull_ratio=" << aoi_cull_ratio << "\n"
        << "full_scan_fallbacks=" << full_scan_fallbacks << "\n"
        << "ghost_remaining=" << ghost_remaining << "\n"
        << "leaked_slots=" << leaked_slots << "\n"
        << "live_bytes=" << live_bytes << "\n";
    (void)write_text_atomic(report_file, rep.str());
    return (live_bytes == 0ULL) ? 0 : 3;
}

int run_worker_scale_clients(const std::unordered_map<std::string, std::string>& opts) {
    const uint32_t worker_idx = static_cast<uint32_t>(kv_u64(opts, "worker", 0ULL));
    const uint16_t port = static_cast<uint16_t>(kv_u64(opts, "port", 0ULL));
    const uint64_t session_id = kv_u64(opts, "session", 0ULL);
    const uint32_t count = static_cast<uint32_t>(kv_u64(opts, "clients", 16ULL));
    const uint32_t duration_ms = static_cast<uint32_t>(kv_u64(opts, "duration-ms", 6500ULL));
    const fs::path report_file(opts.at("report"));

    uint32_t connected_count = 0u;
    uint64_t total_snapshots_rx = 0ULL;
    uint64_t total_backward = 0ULL;
    uint64_t reconnects_done = 0ULL;
    uint64_t blackout_recoveries = 0ULL;

    {
        const NetAddress srv_addr = NetAddress::loopback_v4(port);
        MatchTokenSigner signer("stratum-mp-scale-udp-secret");
        const NetworkImpairmentProfile base_prof =
            make_impairment_profile(NetworkImpairmentPreset::Wifi, 0x777000ULL + worker_idx * 97ULL);

        enum class Phase : uint8_t { Active = 0, CleanOffline = 1, SilentTimeout = 2, Blackout = 3 };
        struct UdpSlot {
            uint32_t local_idx = 0u;
            uint32_t player_id = 0u;
            uint32_t gen = 0u;
            std::unique_ptr<ImpairedTransport> transport;
            DedicatedServerClient client;
            MatchToken token{};
            uint16_t input_seq = 1u;
            uint32_t max_tick = 0u;
            bool ever_connected = false;
            Phase phase = Phase::Active;
            double resume_at_sec = 0.0;
            bool pending_reconnect = false;
            bool awaiting_blackout_recovery = false;
            uint32_t pre_blackout_tick = 0u;
        };

        auto open_slot_transport = [&](uint32_t idx, uint32_t gen) -> std::unique_ptr<ImpairedTransport> {
            auto udp = std::make_unique<UdpTransport>();
            if (!udp->bind(NetAddress::loopback_v4(0u)).has_value()) {
                return nullptr;
            }
            NetworkImpairmentProfile p = base_prof;
            p.seed = base_prof.seed ^ (static_cast<uint64_t>(idx + 1u) * 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<uint64_t>(gen + 1u) * 0xbf58476d1ce4e5b9ULL);
            return std::make_unique<ImpairedTransport>(std::move(udp), p, ImpairmentClockMode::WallClock);
        };

        std::vector<std::unique_ptr<UdpSlot>> slots;
        slots.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            auto s = std::make_unique<UdpSlot>();
            s->local_idx = i;
            s->player_id = 20000u + worker_idx * 100u + i;
            s->token.session_id = session_id;
            s->token.issued_at_ms = 1000ULL;
            s->token.expires_at_ms = 6000000ULL;
            s->token.player_id = s->player_id;
            s->token.shard_id = (worker_idx + i) % 4u;
            s->token.skill_rating = 1200u;
            s->token.region = "us-east";
            signer.sign(s->token);
            s->transport = open_slot_transport(i, 0u);
            if (!s->transport) {
                return 2;
            }
            (void)s->client.connect_with_token(s->token, srv_addr, *s->transport, 0.0);
            s->transport->pump();
            slots.push_back(std::move(s));
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kStepMs = std::chrono::milliseconds(50);
        uint32_t tick_idx = 0u;
        bool churn_triggered = false;

        // Strictly bounded loop
        for (int iter = 0; iter < 6000; ++iter) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_sec = std::chrono::duration<double>(now - t_start).count();
            if (elapsed_sec * 1000.0 >= static_cast<double>(duration_ms)) {
                break;
            }

            if (!churn_triggered && elapsed_sec >= 1.0) {
                churn_triggered = true;
                // Indices 0..1: clean disconnect & fresh-port reconnect
                for (uint32_t i = 0u; i < std::min<uint32_t>(2u, count); ++i) {
                    auto& s = *slots[i];
                    if (s.client.is_connected()) {
                        s.transport->set_profile(NetworkImpairmentProfile{});
                        (void)s.client.disconnect(*s.transport);
                        s.transport->pump();
                        s.transport->close();
                        s.client.clear_local_state();
                        s.max_tick = 0u;
                        s.phase = Phase::CleanOffline;
                        s.resume_at_sec = elapsed_sec + 0.5;
                        s.pending_reconnect = true;
                    }
                }
                // Indices 2..3: sudden silent drop -> timeout eviction -> reconnect
                for (uint32_t i = 2u; i < std::min<uint32_t>(4u, count); ++i) {
                    auto& s = *slots[i];
                    if (s.client.is_connected()) {
                        s.transport->close();
                        s.client.clear_local_state();
                        s.max_tick = 0u;
                        s.phase = Phase::SilentTimeout;
                        s.resume_at_sec = elapsed_sec + 1.8;
                        s.pending_reconnect = true;
                    }
                }
                // Indices 4..5: real 3.05s wall-clock blackout -> recovery
                for (uint32_t i = 4u; i < std::min<uint32_t>(6u, count); ++i) {
                    auto& s = *slots[i];
                    if (s.client.is_connected()) {
                        s.pre_blackout_tick = s.client.last_server_tick();
                        s.transport->trigger_blackout(3.05);
                        s.phase = Phase::Blackout;
                        s.resume_at_sec = elapsed_sec + 3.15;
                        s.awaiting_blackout_recovery = true;
                        s.pending_reconnect = true;
                    }
                }
            }

            for (auto& s_ptr : slots) {
                UdpSlot& s = *s_ptr;
                if (s.phase == Phase::CleanOffline || s.phase == Phase::SilentTimeout) {
                    if (elapsed_sec >= s.resume_at_sec) {
                        ++s.gen;
                        s.transport = open_slot_transport(s.local_idx, s.gen);
                        s.phase = Phase::Active;
                        (void)s.client.connect_with_token(s.token, srv_addr, *s.transport, elapsed_sec);
                        s.transport->pump();
                    }
                    continue;
                }
                if (s.phase == Phase::Blackout) {
                    s.transport->pump();
                    if (elapsed_sec >= s.resume_at_sec) {
                        s.transport->clear_blackout();
                        s.transport->close();
                        s.client.clear_local_state();
                        s.max_tick = 0u;
                        ++s.gen;
                        s.transport = open_slot_transport(s.local_idx, s.gen);
                        s.phase = Phase::Active;
                        (void)s.client.connect_with_token(s.token, srv_addr, *s.transport, elapsed_sec);
                        s.transport->pump();
                    }
                    continue;
                }

                s.transport->pump();
                const uint64_t prev_rx = s.client.snapshots_received();
                s.client.poll(*s.transport, elapsed_sec);
                if (s.client.is_connected()) {
                    s.ever_connected = true;
                    if (s.pending_reconnect) {
                        s.pending_reconnect = false;
                        ++reconnects_done;
                    }
                }
                if (s.client.snapshots_received() > prev_rx) {
                    total_snapshots_rx += (s.client.snapshots_received() - prev_rx);
                    if (s.client.last_server_tick() < s.max_tick) {
                        ++total_backward;
                    } else {
                        s.max_tick = s.client.last_server_tick();
                    }
                    if (s.awaiting_blackout_recovery && s.client.last_server_tick() > s.pre_blackout_tick) {
                        s.awaiting_blackout_recovery = false;
                        ++blackout_recoveries;
                    }
                }
            }

            if (now >= next_tick) {
                next_tick += kStepMs;
                ++tick_idx;
                for (auto& s_ptr : slots) {
                    UdpSlot& s = *s_ptr;
                    if (s.phase != Phase::Active || !s.transport || !s.transport->is_open()) continue;
                    if (!s.client.is_connected()) {
                        if ((tick_idx % 2u) == (s.local_idx % 2u)) {
                            (void)s.client.connect_with_token(s.token, srv_addr, *s.transport, elapsed_sec);
                        }
                    } else {
                        if ((tick_idx % 4u) == (s.local_idx % 4u)) {
                            (void)s.client.send_heartbeat(*s.transport, elapsed_sec);
                        }
                        ClientInputCmd cmd{};
                        cmd.input_seq = s.input_seq++;
                        cmd.client_tick = tick_idx;
                        const float a = static_cast<float>(elapsed_sec) + static_cast<float>(s.player_id) * 0.13f;
                        cmd.move_x = 5.0f * std::cos(a);
                        cmd.move_z = 5.0f * std::sin(a);
                        cmd.dt = 0.05f;
                        (void)s.client.send_input(cmd, *s.transport);
                    }
                    s.transport->pump();
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        // Clean disconnect all clients before exiting worker process
        for (auto& s_ptr : slots) {
            UdpSlot& s = *s_ptr;
            if (s.ever_connected) ++connected_count;
            if (s.transport && s.transport->is_open()) {
                s.transport->clear_blackout();
                s.transport->set_profile(NetworkImpairmentProfile{});
                if (s.client.is_connected()) {
                    (void)s.client.disconnect(*s.transport);
                    s.transport->pump();
                }
                s.transport->close();
            }
        }
        slots.clear();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rep;
    rep << "connected=" << connected_count << "\n"
        << "snapshots_rx=" << total_snapshots_rx << "\n"
        << "backward_snaps=" << total_backward << "\n"
        << "reconnects=" << reconnects_done << "\n"
        << "blackout_recoveries=" << blackout_recoveries << "\n"
        << "live_bytes=" << live_bytes << "\n";
    (void)write_text_atomic(report_file, rep.str());
    return (live_bytes == 0ULL) ? 0 : 4;
}
#endif

} // namespace

// ============================================================================
// Test 1: 64-client & 100-client spatial AOI + bandwidth throttling + delta compression
// ============================================================================
STRATUM_TEST(scale_load_64_and_100_clients_spatial_aoi_bandwidth_and_delta) {
    // 1A: 64 clients under Wi-Fi profile
    {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 64u;
        cfg.extra_world_entities = 200u;
        cfg.ticks = 120u;
        cfg.enable_churn = false;
        cfg.profile = NetworkImpairmentPreset::Wifi;
        cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
        cfg.max_bw_kbps = 48.0;
        cfg.min_aoi_cull_ratio = 0.50;

        auto res = run_net_scale_load(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res.has_value()) {
            const NetScaleLoadReport& r = *res;
            if (!r.passed) {
                std::fprintf(stderr, "64-client scale load failed: %s\n", r.failure_reason.c_str());
            }
            STRATUM_EXPECT_TRUE(r.passed);
            STRATUM_EXPECT_EQ(r.peak_clients, 64u);
            STRATUM_EXPECT_TRUE(r.server_tick_p99_ms <= kScaleTickP99BudgetMs);
            STRATUM_EXPECT_TRUE(r.aoi_cull_ratio > 0.50);
            STRATUM_EXPECT_TRUE(r.delta_compression_ratio > 0.25);
            STRATUM_EXPECT_EQ(r.full_scan_fallbacks, 0ULL);
            STRATUM_EXPECT_TRUE(r.peak_client_tx_kbps <= cfg.max_bw_kbps + 1e-6);
            STRATUM_EXPECT_EQ(r.ghost_entities_remaining, 0u);
            STRATUM_EXPECT_EQ(r.leaked_client_slots, 0u);
            STRATUM_EXPECT_EQ(r.live_bytes, 0ULL);
        }
    }

    // 1B: 100 clients × 200 entities × 180 ticks under Hostile profile + rolling churn
    {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 100u;
        cfg.extra_world_entities = 200u;
        cfg.ticks = 180u;
        cfg.enable_churn = true;
        cfg.profile = NetworkImpairmentPreset::Hostile;
        cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
        cfg.max_bw_kbps = 64.0;
        cfg.min_aoi_cull_ratio = 0.50;

        auto res = run_net_scale_load(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res.has_value()) {
            const NetScaleLoadReport& r = *res;
            if (!r.passed) {
                std::fprintf(stderr, "100-client scale load failed: %s\n", r.failure_reason.c_str());
            }
            STRATUM_EXPECT_TRUE(r.passed);
            STRATUM_EXPECT_EQ(r.peak_clients, 100u);
            STRATUM_EXPECT_TRUE(r.server_tick_p99_ms <= kScaleTickP99BudgetMs);
            STRATUM_EXPECT_TRUE(r.aoi_cull_ratio > 0.50);
            STRATUM_EXPECT_TRUE(r.delta_compression_ratio > 0.25);
            STRATUM_EXPECT_EQ(r.full_scan_fallbacks, 0ULL);
            STRATUM_EXPECT_TRUE(r.peak_client_tx_kbps <= cfg.max_bw_kbps + 1e-6);
            STRATUM_EXPECT_TRUE(r.lag_comp_hits_verified > 0ULL);
            STRATUM_EXPECT_TRUE(r.lag_comp_hits_rejected > 0ULL);
            STRATUM_EXPECT_EQ(r.ghost_entities_remaining, 0u);
            STRATUM_EXPECT_EQ(r.leaked_client_slots, 0u);
            STRATUM_EXPECT_EQ(r.live_bytes, 0ULL);
        }
    }

    // 1C: Tight bandwidth cap proves priority throttling engages and strictly caps peak kbps
    {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 64u;
        cfg.extra_world_entities = 200u;
        cfg.ticks = 80u;
        cfg.enable_churn = false;
        cfg.profile = NetworkImpairmentPreset::None;
        cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
        cfg.max_bw_kbps = 16.0;
        cfg.min_aoi_cull_ratio = 0.50;

        auto res = run_net_scale_load(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res.has_value()) {
            STRATUM_EXPECT_TRUE(res->passed);
            STRATUM_EXPECT_TRUE(res->bw_throttled_packets > 0ULL);
            STRATUM_EXPECT_TRUE(res->peak_client_tx_kbps <= 16.0 + 1e-6);
            STRATUM_EXPECT_EQ(res->ghost_entities_remaining, 0u);
            STRATUM_EXPECT_EQ(res->live_bytes, 0ULL);
        }
    }

    // 1C-2: Extreme/NaN/Inf spatial AOI coordinates must NEVER overflow, hang, or bypass culling;
    // tight bandwidth cap (4 kbps) must NEVER inflate delta_compression_ratio via deferred entities!
    {
        ScalableInterestConfig icfg{};
        icfg.cell_size = 32.0f;
        icfg.near_radius = 40.0f;
        icfg.mid_radius = 80.0f;
        icfg.far_radius = 120.0f;
        icfg.default_client_kbps = 4.0f;
        icfg.strict_kbps_cap = true;

        ScalableInterestManager mgr(icfg);
        ScalableClientView v_origin{};
        v_origin.client_id = 1u;
        v_origin.view_position = Float3{0.0f, 0.0f, 0.0f};
        v_origin.view_radius = 1e20f; // extreme view radius must not overflow cell span
        v_origin.max_kbps = 4.0;
        mgr.upsert_client(v_origin);

        ScalableClientView v_nan{};
        v_nan.client_id = 2u;
        v_nan.view_position = Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        v_nan.view_radius = 120.0f;
        v_nan.max_kbps = 4.0;
        mgr.upsert_client(v_nan);

        NetworkVector<ScalableEntityState> extreme_ents;
        // Two opposite extreme coords that would trigger huge 3D cell bounding box (nx*ny*nz > 2^64 without check!)
        ScalableEntityState e1{};
        e1.net_id = 10u;
        e1.position = Float3{-1e11f, -1e11f, -1e11f};
        e1.interest_radius = 120.0f;
        extreme_ents.push_back(e1);

        ScalableEntityState e2{};
        e2.net_id = 11u;
        e2.position = Float3{1e11f, 1e11f, 1e11f};
        e2.interest_radius = 120.0f;
        extreme_ents.push_back(e2);

        ScalableEntityState e_nan{};
        e_nan.net_id = 12u;
        e_nan.position = Float3{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        e_nan.interest_radius = 120.0f;
        extreme_ents.push_back(e_nan);

        // Nearby entities so tick 1 defers many entities at 4 kbps without inflating delta compression ratio!
        for (uint32_t k = 0u; k < 20u; ++k) {
            ScalableEntityState en{};
            en.net_id = 100u + k;
            en.position = Float3{static_cast<float>(k) * 1.5f, 0.0f, 0.0f};
            en.interest_radius = 120.0f;
            extreme_ents.push_back(en);
        }

        mgr.rebuild_entities(extreme_ents);
        NetworkVector<EncodedClientSnapshot> snaps;
        const ScalableEncodeStats est = mgr.encode_snapshots(1u, 0.05, nullptr, snaps);
        STRATUM_EXPECT_EQ(est.client_count, 2u);
        STRATUM_EXPECT_TRUE(est.all_within_budget);
        // NaN client sees 0 entities; NaN entity is never encoded
        STRATUM_EXPECT_EQ(snaps[1].aoi_visible_count, 0u);
        // First tick sends full-state ComponentGroupMask::kAll for emitted entities -> delta_encoded_bytes == full_state_equivalent_bytes (0% fake inflation!)
        STRATUM_EXPECT_EQ(est.delta_encoded_bytes, est.full_state_equivalent_bytes);
    }

    // 1D: Direct 128-client × 512-entity O(1) spatial hash grid partition verification
    {
        ScalableInterestConfig icfg{};
        icfg.cell_size = 32.0f;
        icfg.near_radius = 40.0f;
        icfg.mid_radius = 80.0f;
        icfg.far_radius = 120.0f;
        icfg.default_client_kbps = 48.0f;
        icfg.strict_kbps_cap = true;

        ScalableInterestManager mgr(icfg);
        for (uint32_t c = 0u; c < 128u; ++c) {
            const float fx = static_cast<float>((c * 167u + 13u) % 997u) / 997.0f;
            const float fz = static_cast<float>((c * 293u + 29u) % 991u) / 991.0f;
            ScalableClientView v{};
            v.client_id = c + 1u;
            v.view_position = Float3{-400.0f + fx * 800.0f, 1.0f, -400.0f + fz * 800.0f};
            v.view_radius = 120.0f;
            v.max_kbps = 48.0;
            mgr.upsert_client(v);
        }

        NetworkVector<ScalableEntityState> ents;
        ents.reserve(512u);
        for (uint32_t e = 0u; e < 512u; ++e) {
            const float fx = static_cast<float>((e * 73u + 19u) % 997u) / 997.0f;
            const float fz = static_cast<float>((e * 137u + 41u) % 991u) / 991.0f;
            ScalableEntityState st{};
            st.net_id = 1000u + e;
            st.position = Float3{-400.0f + fx * 800.0f, 1.0f, -400.0f + fz * 800.0f};
            st.interest_radius = 120.0f;
            ents.push_back(st);
        }
        mgr.rebuild_entities(ents);

        NetworkVector<EncodedClientSnapshot> snaps;
        const ScalableEncodeStats est = mgr.encode_snapshots(1u, 0.05, nullptr, snaps);
        STRATUM_EXPECT_EQ(est.client_count, 128u);
        STRATUM_EXPECT_EQ(est.full_scan_fallbacks, 0ULL);
        STRATUM_EXPECT_TRUE(est.all_within_budget);
        const double cull_ratio = (est.aoi_total_pairs > 0ULL)
                                      ? (static_cast<double>(est.aoi_culled_pairs) /
                                         static_cast<double>(est.aoi_total_pairs))
                                      : 0.0;
        STRATUM_EXPECT_TRUE(cull_ratio > 0.75);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 2: Server-side lag compensation & authoritative hit validation
// ============================================================================
STRATUM_TEST(server_side_lag_compensation_hit_validation_and_adversarial_rejection) {
    {
        physics::PhysicsWorld world;
        world.set_gravity(Vec3::zero());

        // Static occlusion wall at x = 0, y = 1, z = -3 (thin slab blocking rays from z = -10 to target at z = 0)
        physics::BodyDesc wall_desc{};
        wall_desc.type = ecs::BodyType::Static;
        wall_desc.collider = physics::ColliderShape::box(Vec3(1.0f, 3.0f, 0.25f));
        wall_desc.position = Vec3(0.0f, 1.0f, -3.0f);
        (void)world.create_body(wall_desc);

        LagCompensationHistory hist(0.5); // 500ms max rewind (10 ticks @ 20Hz)
        const double dt = 0.05;
        const uint32_t target_id = 42u;
        const uint32_t shooter_id = 7u;
        const physics::ColliderShape target_shape = physics::ColliderShape::sphere(0.5f);

        // Target moves along +X at 20 m/s from x = 5.0 (well clear of the x=0 wall)
        // At tick 40 (t=2.00s): live position x = 5.0 + 40.0 = 45.0
        // Rewound by 120ms RTT/2 + 50ms interp = 110ms -> t=1.89s -> x = 5.0 + 37.8 = 42.8 (2.2m behind live!)
        for (uint32_t tk = 1u; tk <= 40u; ++tk) {
            const double t = static_cast<double>(tk) * dt;
            const Float3 pos{5.0f + 20.0f * static_cast<float>(t), 1.0f, 0.0f};
            hist.record_entity_pose(target_id, tk, t, pos, Quat::identity(), Float3{20.0f, 0.0f, 0.0f}, target_shape);
            hist.record_entity_pose(shooter_id, tk, t, Float3{0.0f, 1.0f, -10.0f}, Quat::identity(),
                                    Float3{0.0f, 0.0f, 0.0f}, target_shape);
        }

        // Also track an entity right behind the static occlusion wall at x = 0, z = 0
        const uint32_t occluded_id = 99u;
        for (uint32_t tk = 1u; tk <= 40u; ++tk) {
            const double t = static_cast<double>(tk) * dt;
            hist.record_entity_pose(occluded_id, tk, t, Float3{0.0f, 1.0f, 0.0f}, Quat::identity(),
                                    Float3{0.0f, 0.0f, 0.0f}, target_shape);
        }

        const double now_t = 40.0 * dt;
        const float expected_x = 5.0f + 20.0f * static_cast<float>(now_t - 0.11); // 42.8

        // 2A: Positive raycast hit under 120ms RTT + 50ms interp (misses current x=45.0, hits rewound x=42.8!)
        {
            LagCompHitRequest req{};
            req.origin = Vec3(expected_x, 1.0f, -10.0f);
            req.direction = Vec3(0.0f, 0.0f, 1.0f);
            req.max_dist = 30.0f;
            req.shooter_net_id = shooter_id;
            req.current_server_tick = 40u;
            req.server_time_sec = now_t;
            req.client_rtt_sec = 0.120;
            req.interp_delay_sec = 0.050;
            const LagCompHitResult r = hist.verify_lag_compensated_hit(req, &world);
            STRATUM_EXPECT_TRUE(r.valid_request);
            STRATUM_EXPECT_TRUE(r.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r.reject_reason), static_cast<uint8_t>(LagCompRejectReason::None));
            STRATUM_EXPECT_EQ(r.hit_net_id, target_id);
            STRATUM_EXPECT_NEAR(r.target_rewound_position.x, expected_x, 1e-3);

            // Confirm zero-rewind ray at the exact same aim line misses live target at x=45.0
            LagCompHitRequest live_req = req;
            live_req.client_rtt_sec = 0.0;
            live_req.interp_delay_sec = 0.0;
            const LagCompHitResult lr = hist.verify_lag_compensated_hit(live_req, &world);
            STRATUM_EXPECT_FALSE(lr.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(lr.reject_reason), static_cast<uint8_t>(LagCompRejectReason::Miss));
        }

        // 2B: Positive swept-sphere hit check (grazing 0.70m off center: misses 0-radius ray, hits 0.35m sphere!)
        {
            LagCompHitRequest ray_only{};
            ray_only.origin = Vec3(expected_x + 0.70f, 1.0f, -10.0f);
            ray_only.direction = Vec3(0.0f, 0.0f, 1.0f);
            ray_only.max_dist = 30.0f;
            ray_only.hit_radius = 0.0f;
            ray_only.current_server_tick = 40u;
            ray_only.server_time_sec = now_t;
            ray_only.client_rtt_sec = 0.120;
            ray_only.interp_delay_sec = 0.050;
            STRATUM_EXPECT_FALSE(hist.verify_lag_compensated_hit(ray_only, &world).hit);

            LagCompHitRequest sphere_hit = ray_only;
            sphere_hit.hit_radius = 0.35f;
            const LagCompHitResult sr = hist.verify_lag_compensated_hit(sphere_hit, &world);
            STRATUM_EXPECT_TRUE(sr.hit);
            STRATUM_EXPECT_EQ(sr.hit_net_id, target_id);
        }

        // 2C: Positive compensated server tick check (`use_shot_tick = true`)
        {
            const uint32_t shot_tk = 36u; // 4 ticks = 200ms rewind
            const float x_at_36 = 5.0f + 20.0f * static_cast<float>(36.0 * dt);
            LagCompHitRequest req{};
            req.origin = Vec3(x_at_36, 1.0f, -10.0f);
            req.direction = Vec3(0.0f, 0.0f, 1.0f);
            req.max_dist = 30.0f;
            req.use_shot_tick = true;
            req.shot_tick = shot_tk;
            req.current_server_tick = 40u;
            req.tick_dt_sec = dt;
            req.server_time_sec = now_t;
            req.max_rewind_ticks = 10u;
            const LagCompHitResult r = hist.verify_lag_compensated_hit(req, &world);
            STRATUM_EXPECT_TRUE(r.valid_request && r.hit);
            STRATUM_EXPECT_EQ(r.hit_net_id, target_id);
            STRATUM_EXPECT_EQ(r.rewound_tick, shot_tk);
        }

        // 2D: Static world occlusion rejection
        {
            LagCompHitRequest occ{};
            occ.origin = Vec3(0.0f, 1.0f, -10.0f);
            occ.direction = Vec3(0.0f, 0.0f, 1.0f);
            occ.max_dist = 30.0f;
            occ.shooter_net_id = shooter_id;
            occ.current_server_tick = 40u;
            occ.server_time_sec = now_t;
            const LagCompHitResult r = hist.verify_lag_compensated_hit(occ, &world);
            STRATUM_EXPECT_FALSE(r.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::OccludedByWorld));
        }

        // 2E: Strict rejection of future, expired, and NaN/Inf/invalid requests
        {
            const float fnan = std::numeric_limits<float>::quiet_NaN();
            const float finf = std::numeric_limits<float>::infinity();
            const double dnan = std::numeric_limits<double>::quiet_NaN();
            const double dinf = std::numeric_limits<double>::infinity();

            // Future timestamp
            LagCompHitRequest fut{};
            fut.origin = Vec3(expected_x, 1.0f, -10.0f);
            fut.direction = Vec3(0.0f, 0.0f, 1.0f);
            fut.max_dist = 30.0f;
            fut.use_shot_time = true;
            fut.shot_time_sec = now_t + 0.1;
            fut.server_time_sec = now_t;
            const auto r_fut = hist.verify_lag_compensated_hit(fut, &world);
            STRATUM_EXPECT_FALSE(r_fut.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_fut.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::FutureTimestamp));

            // Future tick
            LagCompHitRequest fut_tk = fut;
            fut_tk.use_shot_time = false;
            fut_tk.use_shot_tick = true;
            fut_tk.shot_tick = 42u;
            fut_tk.current_server_tick = 40u;
            const auto r_fut_tk = hist.verify_lag_compensated_hit(fut_tk, &world);
            STRATUM_EXPECT_FALSE(r_fut_tk.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_fut_tk.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::FutureTimestamp));

            // Expired timestamp (> max_rewind_sec = 0.5)
            LagCompHitRequest exp = fut;
            exp.shot_time_sec = now_t - 0.8;
            const auto r_exp = hist.verify_lag_compensated_hit(exp, &world);
            STRATUM_EXPECT_FALSE(r_exp.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_exp.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::ExpiredTimestamp));

            // Expired tick (> max_rewind_ticks)
            LagCompHitRequest exp_tk = fut_tk;
            exp_tk.shot_tick = 20u;
            exp_tk.max_rewind_ticks = 8u;
            const auto r_exp_tk = hist.verify_lag_compensated_hit(exp_tk, &world);
            STRATUM_EXPECT_FALSE(r_exp_tk.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_exp_tk.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::ExpiredTimestamp));

            // NaN origin
            LagCompHitRequest bad_nan = fut;
            bad_nan.use_shot_time = false;
            bad_nan.origin = Vec3(fnan, 1.0f, -10.0f);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_nan, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));

            // Inf direction
            LagCompHitRequest bad_inf = fut;
            bad_inf.use_shot_time = false;
            bad_inf.direction = Vec3(0.0f, 0.0f, finf);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_inf, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));

            // NaN shot_time / Inf RTT / negative hit_radius / zero dir
            LagCompHitRequest bad_ts = fut;
            bad_ts.shot_time_sec = dnan;
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_ts, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));

            LagCompHitRequest bad_rtt = fut;
            bad_rtt.use_shot_time = false;
            bad_rtt.client_rtt_sec = dinf;
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_rtt, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));

            LagCompHitRequest bad_neg = fut;
            bad_neg.use_shot_time = false;
            bad_neg.hit_radius = -0.2f;
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_neg, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));

            LagCompHitRequest bad_dir = fut;
            bad_dir.use_shot_time = false;
            bad_dir.direction = Vec3::zero();
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(hist.verify_lag_compensated_hit(bad_dir, &world).reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));
        }

        // 2F: Adversarial edge cases: behind-origin sphere, spawned-after, destroyed-before,
        // occluder behind vs in front, thin-wall swept-sphere occlusion, NaN pose, tiny/negative tick_dt_sec!
        {
            // Behind-origin sphere (shooter looking +Z away from target behind at z=-15) -> Miss
            LagCompHitRequest behind{};
            behind.origin = Vec3(expected_x, 1.0f, 5.0f);
            behind.direction = Vec3(0.0f, 0.0f, 1.0f);
            behind.max_dist = 30.0f;
            behind.hit_radius = 0.35f;
            behind.current_server_tick = 40u;
            behind.server_time_sec = now_t;
            behind.client_rtt_sec = 0.120;
            behind.interp_delay_sec = 0.050;
            const auto r_beh = hist.verify_lag_compensated_hit(behind, &world);
            STRATUM_EXPECT_TRUE(r_beh.valid_request && !r_beh.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_beh.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::Miss));

            // Thin static wall swept-sphere occlusion (wall at x=0, z=-3, box half_extents=(1,3,0.25) -> x in [-1, 1]):
            // Shoot along x=1.15 (0-radius ray MISSES wall edge at x=1.0, but hit_radius=0.35 sphere clips the wall
            // before reaching target at x=1.15, z=0 -> MUST return OccludedByWorld, never punching through wall edge!)
            const uint32_t edge_target_id = 198u;
            hist.record_entity_pose(edge_target_id, 40u, now_t, Float3{1.15f, 1.0f, 0.0f},
                                    Quat::identity(), Float3{0.0f, 0.0f, 0.0f}, target_shape);
            LagCompHitRequest wall_sweep{};
            wall_sweep.origin = Vec3(1.15f, 1.0f, -10.0f);
            wall_sweep.direction = Vec3(0.0f, 0.0f, 1.0f);
            wall_sweep.max_dist = 30.0f;
            wall_sweep.hit_radius = 0.35f;
            wall_sweep.expected_target_net_id = edge_target_id;
            wall_sweep.shooter_net_id = shooter_id;
            wall_sweep.current_server_tick = 40u;
            wall_sweep.server_time_sec = now_t;
            const auto r_ws = hist.verify_lag_compensated_hit(wall_sweep, &world);
            STRATUM_EXPECT_FALSE(r_ws.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_ws.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::OccludedByWorld));
            hist.remove_entity(edge_target_id);

            // Occluder BEHIND target (shoot from z=+5 toward -Z: hits occluded_id at z=0 before wall at z=-3!)
            LagCompHitRequest wall_behind{};
            wall_behind.origin = Vec3(0.0f, 1.0f, 5.0f);
            wall_behind.direction = Vec3(0.0f, 0.0f, -1.0f);
            wall_behind.max_dist = 30.0f;
            wall_behind.hit_radius = 0.25f;
            wall_behind.shooter_net_id = shooter_id;
            wall_behind.current_server_tick = 40u;
            wall_behind.server_time_sec = now_t;
            const auto r_wb = hist.verify_lag_compensated_hit(wall_behind, &world);
            STRATUM_EXPECT_TRUE(r_wb.valid_request && r_wb.hit);
            STRATUM_EXPECT_EQ(r_wb.hit_net_id, occluded_id);

            // Entity spawned AFTER target_time_sec (only recorded at tick 40) -> valid Miss, NOT ExpiredTimestamp!
            const uint32_t late_spawn_id = 555u;
            hist.record_entity_pose(late_spawn_id, 40u, now_t, Float3{100.0f, 1.0f, 0.0f},
                                    Quat::identity(), Float3{0.0f, 0.0f, 0.0f}, target_shape);
            LagCompHitRequest late_req{};
            late_req.origin = Vec3(100.0f, 1.0f, -10.0f);
            late_req.direction = Vec3(0.0f, 0.0f, 1.0f);
            late_req.max_dist = 30.0f;
            late_req.expected_target_net_id = late_spawn_id;
            late_req.use_shot_time = true;
            late_req.shot_time_sec = now_t - 0.2;
            late_req.server_time_sec = now_t;
            late_req.current_server_tick = 40u;
            const auto r_late = hist.verify_lag_compensated_hit(late_req, &world);
            STRATUM_EXPECT_TRUE(r_late.valid_request && !r_late.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_late.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::Miss));

            // Entity destroyed BEFORE query (`remove_entity`) -> valid Miss (zero phantom hit!)
            hist.remove_entity(late_spawn_id);
            late_req.shot_time_sec = now_t;
            const auto r_gone = hist.verify_lag_compensated_hit(late_req, &world);
            STRATUM_EXPECT_TRUE(r_gone.valid_request && !r_gone.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_gone.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::Miss));

            // Non-finite recorded pose MUST be ignored by record_entity_pose (never poisons raycast!)
            const uint32_t nan_ent = 666u;
            hist.record_entity_pose(nan_ent, 40u, now_t,
                                    Float3{std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f},
                                    Quat::identity(), Float3{0.0f, 0.0f, 0.0f}, target_shape);
            STRATUM_EXPECT_EQ(hist.entity_sample_count(nan_ent), 0u);

            // Tiny positive tick_dt_sec (1e-300) must NEVER overflow lround (UB)!
            LagCompHitRequest tiny_dt{};
            tiny_dt.origin = Vec3(expected_x, 1.0f, -10.0f);
            tiny_dt.direction = Vec3(0.0f, 0.0f, 1.0f);
            tiny_dt.max_dist = 30.0f;
            tiny_dt.tick_dt_sec = 1e-300;
            tiny_dt.current_server_tick = 40u;
            tiny_dt.server_time_sec = now_t;
            tiny_dt.client_rtt_sec = 0.120;
            const auto r_tiny = hist.verify_lag_compensated_hit(tiny_dt, &world);
            STRATUM_EXPECT_FALSE(r_tiny.hit);

            // DedicatedServer::verify_lag_compensated_hit MUST reject negative tick_dt_sec as InvalidInput!
            DedicatedServerConfig dcfg{};
            dcfg.use_udp = false;
            dcfg.worker_threads = 0u;
            DedicatedServer dsrv;
            STRATUM_EXPECT_TRUE(dsrv.init(dcfg).has_value());
            dsrv.run_ticks(2u);
            LagCompHitRequest neg_dt{};
            neg_dt.origin = Vec3(0.0f, 1.0f, -5.0f);
            neg_dt.direction = Vec3(0.0f, 0.0f, 1.0f);
            neg_dt.max_dist = 20.0f;
            neg_dt.tick_dt_sec = -0.05;
            const auto r_neg_dt = dsrv.verify_lag_compensated_hit(neg_dt);
            STRATUM_EXPECT_FALSE(r_neg_dt.valid_request || r_neg_dt.hit);
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(r_neg_dt.reject_reason),
                              static_cast<uint8_t>(LagCompRejectReason::InvalidInput));
            dsrv.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 3: Rolling disconnect/timeout/3s-blackout/reconnect storm across 64 clients
// ============================================================================
STRATUM_TEST(rolling_churn_timeout_blackout_3s_storm_64_clients_hostile) {
    // 3A: 64-client hostile churn storm (clean disconnects + timeouts + 3.1s blackout cohort + reconnects)
    {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 64u;
        cfg.extra_world_entities = 180u;
        cfg.ticks = 180u;
        cfg.enable_churn = true;
        cfg.profile = NetworkImpairmentPreset::Hostile;
        cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
        cfg.max_bw_kbps = 64.0;
        cfg.min_aoi_cull_ratio = 0.50;

        auto res = run_net_scale_load(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res.has_value()) {
            const NetScaleLoadReport& r = *res;
            if (!r.passed) {
                std::fprintf(stderr, "64-client hostile churn storm failed: %s\n", r.failure_reason.c_str());
            }
            STRATUM_EXPECT_TRUE(r.passed);
            STRATUM_EXPECT_EQ(r.peak_clients, 64u);
            STRATUM_EXPECT_TRUE(r.total_connects > 64ULL);
            STRATUM_EXPECT_TRUE(r.total_disconnects > 0ULL);
            STRATUM_EXPECT_TRUE(r.total_reconnects > 0ULL);
            STRATUM_EXPECT_TRUE(r.baseline_resyncs > 0ULL);
            STRATUM_EXPECT_TRUE(r.blackout_recoveries > 0ULL);
            STRATUM_EXPECT_EQ(r.backward_snapshots, 0ULL);
            STRATUM_EXPECT_EQ(r.ghost_entities_remaining, 0u);
            STRATUM_EXPECT_EQ(r.leaked_client_slots, 0u);
            STRATUM_EXPECT_EQ(r.live_bytes, 0ULL);
        }
    }

    // 3B: 64-client global 3.0s blackout & full baseline resync recovery
    {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 64u;
        cfg.extra_world_entities = 140u;
        cfg.ticks = 150u; // 7.5s sim covers 0.8s..3.8s blackout + full recovery
        cfg.enable_churn = false;
        cfg.profile = NetworkImpairmentPreset::Blackout3s;
        cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
        cfg.max_bw_kbps = 64.0;
        cfg.min_aoi_cull_ratio = 0.50;

        auto res = run_net_scale_load(cfg);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res.has_value()) {
            const NetScaleLoadReport& r = *res;
            if (!r.passed) {
                std::fprintf(stderr, "64-client global blackout_3s failed: %s\n", r.failure_reason.c_str());
            }
            STRATUM_EXPECT_TRUE(r.passed);
            STRATUM_EXPECT_EQ(r.peak_clients, 64u);
            STRATUM_EXPECT_TRUE(r.blackout_recoveries >= 48ULL);
            STRATUM_EXPECT_TRUE(r.baseline_resyncs >= 48ULL);
            STRATUM_EXPECT_EQ(r.backward_snapshots, 0ULL);
            STRATUM_EXPECT_EQ(r.ghost_entities_remaining, 0u);
            STRATUM_EXPECT_EQ(r.leaked_client_slots, 0u);
            STRATUM_EXPECT_EQ(r.live_bytes, 0ULL);
        }
    }

    // 3C: Rapid reconnect from new port BEFORE old slot times out must supersede cleanly (0 ghosts, 0 leaked slots)
    {
        DedicatedServerConfig scfg{};
        scfg.use_udp = false;
        scfg.shard_count = 2u;
        scfg.max_clients = 32u;
        scfg.tick_rate_hz = 20.0f;
        scfg.heartbeat_timeout_sec = 1.0;
        scfg.reconnect_grace_sec = 0.5;
        scfg.worker_threads = 0u;
        scfg.token_secret = "rapid-reconn-secret";

        DedicatedServer srv;
        STRATUM_EXPECT_TRUE(srv.init(scfg).has_value());
        auto hub = srv.loopback_hub();
        MatchTokenSigner signer(scfg.token_secret);

        MatchToken tok{};
        tok.session_id = srv.session_id();
        tok.issued_at_ms = 1000ULL;
        tok.expires_at_ms = 600000ULL;
        tok.player_id = 7777u;
        tok.shard_id = 0u;
        tok.region = scfg.region;
        signer.sign(tok);

        auto tr1 = hub->create_endpoint(NetAddress::loopback_v4(31001u));
        DedicatedServerClient c1;
        STRATUM_EXPECT_TRUE(c1.connect_with_token(tok, srv.server_address(), *tr1, 0.0).has_value());
        srv.run_ticks(3u);
        c1.poll(*tr1, srv.now_sec());
        STRATUM_EXPECT_TRUE(c1.is_connected());
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 1u);

        // Crash client 1 without Disconnect, immediately reconnect same player_id from new port 31002!
        tr1->close();
        auto tr2 = hub->create_endpoint(NetAddress::loopback_v4(31002u));
        DedicatedServerClient c2;
        STRATUM_EXPECT_TRUE(c2.connect_with_token(tok, srv.server_address(), *tr2, srv.now_sec()).has_value());
        srv.run_ticks(3u);
        c2.poll(*tr2, srv.now_sec());
        STRATUM_EXPECT_TRUE(c2.is_connected());
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);
        STRATUM_EXPECT_EQ(srv.interest().client_count(), 1u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 1u);

        // Keep c2 alive PAST old slot's heartbeat_timeout_sec + reconnect_grace_sec -> entity MUST remain alive!
        for (int k = 0; k < 40; ++k) {
            if ((k % 4) == 0) {
                (void)c2.send_heartbeat(*tr2, srv.now_sec());
            }
            srv.tick(0.05);
            c2.poll(*tr2, srv.now_sec());
        }
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 1u);

        // Clean disconnect c2 -> 0 entities, 0 slots
        (void)c2.disconnect(*tr2);
        srv.run_ticks(3u);
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 0u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 0u);
        tr2->close();

        // 3D: Port-reuse session/entity hijack regression:
        // Player A connects on port 31010, crashes; Player B binds the SAME port 31010 before timeout
        // with Player B's own valid MatchToken -> B MUST get a new client_id & new entity, NEVER A's!
        MatchToken tok_a = tok;
        tok_a.player_id = 8801u;
        signer.sign(tok_a);
        MatchToken tok_b = tok;
        tok_b.player_id = 8802u;
        signer.sign(tok_b);

        auto tr_a = hub->create_endpoint(NetAddress::loopback_v4(31010u));
        DedicatedServerClient ca;
        STRATUM_EXPECT_TRUE(ca.connect_with_token(tok_a, srv.server_address(), *tr_a, srv.now_sec()).has_value());
        srv.run_ticks(3u);
        ca.poll(*tr_a, srv.now_sec());
        STRATUM_EXPECT_TRUE(ca.is_connected());
        const uint32_t cid_a = ca.client_id();
        tr_a->close();

        // Player B reuses port 31010 immediately before Player A's heartbeat timeout
        auto tr_b = hub->create_endpoint(NetAddress::loopback_v4(31010u));
        DedicatedServerClient cb;
        STRATUM_EXPECT_TRUE(cb.connect_with_token(tok_b, srv.server_address(), *tr_b, srv.now_sec()).has_value());
        srv.run_ticks(3u);
        cb.poll(*tr_b, srv.now_sec());
        STRATUM_EXPECT_TRUE(cb.is_connected());
        STRATUM_EXPECT_TRUE(cb.client_id() != cid_a);
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);

        // Advance past reconnect_grace_sec so Player A's orphaned entity is reaped while Player B stays alive!
        for (int k = 0; k < 20; ++k) {
            if ((k % 4) == 0) {
                (void)cb.send_heartbeat(*tr_b, srv.now_sec());
            }
            srv.tick(0.05);
            cb.poll(*tr_b, srv.now_sec());
        }
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 1u);

        (void)cb.disconnect(*tr_b);
        srv.run_ticks(3u);
        STRATUM_EXPECT_EQ(srv.stats().active_clients, 0u);
        STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 0u);
        tr_b->close();
        srv.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 4: Real multi-process OS UDP 64-client load test (POSIX: 1 server + 4 workers; Windows: real UDP sockets)
// ============================================================================
STRATUM_TEST(multiprocess_real_os_udp_64_clients_churn_and_blackout) {
#if !defined(_WIN32)
    STRATUM_EXPECT_FALSE(g_self_exe_path.empty());
    NvmeScratchDir scratch("udp64");
    const fs::path ready_file = scratch.path / "server.ready";
    const fs::path stop_file = scratch.path / "server.stop";
    const fs::path srv_report = scratch.path / "server.report";

    PosixChildProcess srv_proc;
    STRATUM_EXPECT_TRUE(srv_proc.spawn(g_self_exe_path, {
        "--role=scale-server",
        "--ready=" + path_to_utf8(ready_file),
        "--stop=" + path_to_utf8(stop_file),
        "--report=" + path_to_utf8(srv_report),
        "--max-ms=28000"
    }));

    STRATUM_EXPECT_TRUE(wait_for_file(ready_file, 10000u));
    const auto rkv = read_kv_file(ready_file);
    const uint64_t srv_port = kv_u64(rkv, "port", 0ULL);
    const uint64_t session_id = kv_u64(rkv, "session_id", 0ULL);
    STRATUM_EXPECT_TRUE(srv_port > 0ULL && session_id > 0ULL);

    constexpr uint32_t kWorkers = 4u;
    constexpr uint32_t kClientsPerWorker = 16u;
    std::vector<PosixChildProcess> workers;
    std::vector<fs::path> worker_reports;
    workers.reserve(kWorkers);
    worker_reports.reserve(kWorkers);

    for (uint32_t w = 0u; w < kWorkers; ++w) {
        const fs::path wrep = scratch.path / ("worker_" + std::to_string(w) + ".report");
        worker_reports.push_back(wrep);
        PosixChildProcess wp;
        STRATUM_EXPECT_TRUE(wp.spawn(g_self_exe_path, {
            "--role=scale-worker",
            "--worker=" + std::to_string(w),
            "--port=" + std::to_string(srv_port),
            "--session=" + std::to_string(session_id),
            "--clients=" + std::to_string(kClientsPerWorker),
            "--duration-ms=6500",
            "--report=" + path_to_utf8(wrep)
        }));
        workers.push_back(std::move(wp));
    }

    uint64_t total_connected = 0ULL;
    uint64_t total_snapshots_rx = 0ULL;
    uint64_t total_backward = 0ULL;
    uint64_t total_reconnects = 0ULL;
    uint64_t total_blackout_recoveries = 0ULL;
    uint64_t total_worker_live_bytes = 0ULL;

    for (uint32_t w = 0u; w < kWorkers; ++w) {
        const int wrc = workers[w].wait(35000u);
        STRATUM_EXPECT_EQ(wrc, 0);
        const auto wkv = read_kv_file(worker_reports[w]);
        total_connected += kv_u64(wkv, "connected", 0ULL);
        total_snapshots_rx += kv_u64(wkv, "snapshots_rx", 0ULL);
        total_backward += kv_u64(wkv, "backward_snaps", 0ULL);
        total_reconnects += kv_u64(wkv, "reconnects", 0ULL);
        total_blackout_recoveries += kv_u64(wkv, "blackout_recoveries", 0ULL);
        total_worker_live_bytes += kv_u64(wkv, "live_bytes", 1ULL);
    }

    // Signal server to cleanly drain and shut down
    STRATUM_EXPECT_TRUE(write_text_atomic(stop_file, "stop\n"));
    const int src = srv_proc.wait(30000u);
    STRATUM_EXPECT_EQ(src, 0);

    const auto skv = read_kv_file(srv_report);
    const uint64_t srv_peak = kv_u64(skv, "peak_clients", 0ULL);
    const uint64_t srv_lag_hits = kv_u64(skv, "lag_hits", 0ULL);
    const uint64_t srv_lag_rej = kv_u64(skv, "lag_rejected", 0ULL);
    const double srv_aoi_cull = kv_f64(skv, "aoi_cull_ratio", 0.0);
    const uint64_t srv_fallbacks = kv_u64(skv, "full_scan_fallbacks", 99ULL);
    const uint64_t srv_ghosts = kv_u64(skv, "ghost_remaining", 99ULL);
    const uint64_t srv_leaked = kv_u64(skv, "leaked_slots", 99ULL);
    const uint64_t srv_live_bytes = kv_u64(skv, "live_bytes", 1ULL);

    STRATUM_EXPECT_EQ(total_connected, static_cast<uint64_t>(kWorkers * kClientsPerWorker));
    STRATUM_EXPECT_TRUE(total_snapshots_rx >= 64ULL);
    STRATUM_EXPECT_EQ(total_backward, 0ULL);
    STRATUM_EXPECT_TRUE(total_reconnects >= 8ULL);
    STRATUM_EXPECT_TRUE(total_blackout_recoveries >= 4ULL);
    STRATUM_EXPECT_EQ(total_worker_live_bytes, 0ULL);

    STRATUM_EXPECT_TRUE(srv_peak >= 48ULL);
    STRATUM_EXPECT_TRUE(srv_lag_hits > 0ULL);
    STRATUM_EXPECT_TRUE(srv_lag_rej > 0ULL);
    STRATUM_EXPECT_TRUE(srv_aoi_cull > 0.50);
    STRATUM_EXPECT_EQ(srv_fallbacks, 0ULL);
    STRATUM_EXPECT_EQ(srv_ghosts, 0ULL);
    STRATUM_EXPECT_EQ(srv_leaked, 0ULL);
    STRATUM_EXPECT_EQ(srv_live_bytes, 0ULL);
#else
    // Windows: in-process real OS Winsock UdpTransport 64-client scale load with churn & blackout recovery
    NetScaleLoadConfig cfg{};
    cfg.client_count = 64u;
    cfg.extra_world_entities = 160u;
    cfg.ticks = 140u;
    cfg.use_udp = true;
    cfg.enable_churn = true;
    cfg.profile = NetworkImpairmentPreset::Wifi;
    cfg.max_tick_p99_ms = kScaleTickP99BudgetMs;
    cfg.max_bw_kbps = 64.0;
    cfg.min_aoi_cull_ratio = 0.50;

    auto res = run_net_scale_load(cfg);
    STRATUM_EXPECT_TRUE(res.has_value());
    if (res.has_value()) {
        STRATUM_EXPECT_TRUE(res->passed);
        STRATUM_EXPECT_EQ(res->transport, std::string("udp"));
        STRATUM_EXPECT_EQ(res->peak_clients, 64u);
        STRATUM_EXPECT_TRUE(res->total_reconnects > 0ULL);
        STRATUM_EXPECT_TRUE(res->blackout_recoveries > 0ULL);
        STRATUM_EXPECT_EQ(res->ghost_entities_remaining, 0u);
        STRATUM_EXPECT_EQ(res->leaked_client_slots, 0u);
        STRATUM_EXPECT_EQ(res->live_bytes, 0ULL);
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// A failed run must still say what was measured, and why it failed
// ============================================================================
STRATUM_TEST(a_failed_run_keeps_its_measurements_and_says_why) {
    const auto small = [] {
        NetScaleLoadConfig cfg{};
        cfg.client_count = 16u;
        cfg.extra_world_entities = 40u;
        cfg.ticks = 40u;
        cfg.enable_churn = false;
        cfg.profile = NetworkImpairmentPreset::None;
        cfg.max_tick_p99_ms = 10000.0;
        return cfg;
    };
    const auto keeps_everything = [](const NetScaleLoadReport& r) {
        STRATUM_EXPECT_FALSE(r.passed);
        STRATUM_EXPECT_FALSE(r.failure_reason.empty());
        const auto back = parse_net_scale_load_report_json(net_scale_load_report_to_json(r, 0));
        STRATUM_EXPECT_TRUE(back.has_value());
        if (!back) std::fprintf(stderr, "  %s\n", back.error().message.c_str());
        STRATUM_EXPECT_TRUE(back && back->outcome == r.outcome && back->peak_clients == r.peak_clients &&
                            back->ticks_executed == r.ticks_executed && back->failure_reason == r.failure_reason);
    };

    // Too slow for an impossible limit, and nothing else.
    NetScaleLoadConfig cfg = small();
    cfg.max_tick_p99_ms = 0.0001;
    auto slow = run_net_scale_load(cfg);
    STRATUM_EXPECT_TRUE(slow.has_value());
    if (slow) {
        keeps_everything(*slow);
        STRATUM_EXPECT_TRUE(slow->outcome == NetScaleLoadOutcome::TooSlow);
        STRATUM_EXPECT_EQ(slow->peak_clients, 16u);
        STRATUM_EXPECT_EQ(slow->ticks_executed, 40u);
        STRATUM_EXPECT_EQ(slow->ticks_over_budget, 40u);
        STRATUM_EXPECT_TRUE(slow->slowest_tick >= 1u && slow->slowest_tick <= 40u);
        STRATUM_EXPECT_TRUE(slow->server_tick_p50_ms > 0.0 && slow->server_tick_max_ms >= slow->server_tick_p99_ms);
        STRATUM_EXPECT_TRUE(slow->failure_reason.starts_with("server_tick_p99_ms="));
    }

    // A functional fault stays one when the run was slow as well.
    cfg.min_aoi_cull_ratio = 1.0;
    auto failed = run_net_scale_load(cfg);
    STRATUM_EXPECT_TRUE(failed.has_value());
    if (failed) {
        keeps_everything(*failed);
        STRATUM_EXPECT_TRUE(failed->outcome == NetScaleLoadOutcome::Failed);
        STRATUM_EXPECT_TRUE(failed->failure_reason.find("aoi_cull_ratio=") != std::string::npos);
        STRATUM_EXPECT_TRUE(failed->failure_reason.find("server_tick_p99_ms=") != std::string::npos);
    }

    const NetScaleLoadReport not_started = make_net_scale_load_error_report(small(), "no network");
    keeps_everything(not_started);
    STRATUM_EXPECT_TRUE(not_started.outcome == NetScaleLoadOutcome::HarnessError);
    STRATUM_EXPECT_EQ(not_started.configured_clients, 16u);

#if !defined(_WIN32)
    // The system runs out of sockets while the clients connect.
    rlimit before{};
    STRATUM_EXPECT_EQ(getrlimit(RLIMIT_NOFILE, &before), 0);
    const int next_free = dup(0);
    STRATUM_EXPECT_TRUE(next_free >= 0);
    (void)close(next_free);
    rlimit few = before;
    few.rlim_cur = static_cast<rlim_t>(next_free) + 8u;
    STRATUM_EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &few), 0);
    cfg = small();
    cfg.use_udp = true;
    auto broken = run_net_scale_load(cfg);
    // The same with memory left over, which is a fault of its own that must not hide behind the missing sockets.
    MemoryTracker::record_alloc(MemoryTag::Core, 64u);
    auto leaking = run_net_scale_load(cfg);
    MemoryTracker::record_free(MemoryTag::Core, 64u);
    STRATUM_EXPECT_EQ(setrlimit(RLIMIT_NOFILE, &before), 0);
    STRATUM_EXPECT_TRUE(leaking.has_value());
    if (leaking) {
        keeps_everything(*leaking);
        STRATUM_EXPECT_TRUE(leaking->outcome == NetScaleLoadOutcome::Failed);
        STRATUM_EXPECT_TRUE(leaking->failure_reason.starts_with("harness_error: "));
        STRATUM_EXPECT_TRUE(leaking->failure_reason.find("memory_leak: ") != std::string::npos);
    }
    STRATUM_EXPECT_TRUE(broken.has_value());
    if (broken) {
        keeps_everything(*broken);
        STRATUM_EXPECT_TRUE(broken->outcome == NetScaleLoadOutcome::HarnessError);
        STRATUM_EXPECT_TRUE(broken->failure_reason.starts_with("harness_error: "));
        STRATUM_EXPECT_EQ(broken->configured_clients, 16u);
        STRATUM_EXPECT_EQ(broken->leaked_client_slots, 0u);
        STRATUM_EXPECT_EQ(broken->live_bytes, 0ULL);
        std::printf("  %s\n", broken->failure_reason.c_str());
    }
#endif
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 5: Strict JSON parser & negative/positive CLI tests
// ============================================================================
STRATUM_TEST(strict_json_parser_and_negative_cli_tests) {
    // 5A: Round-trip & strict parser rejections
    {
        NetScaleLoadReport rep{};
        rep.schema_version = kNetScaleLoadSchemaVersion;
        rep.passed = true;
        rep.outcome = NetScaleLoadOutcome::Passed;
        rep.transport = "udp";
        rep.profile = "hostile";
        rep.configured_clients = 64u;
        rep.configured_entities = 200u;
        rep.configured_ticks = 180u;
        rep.ticks_executed = 180u;
        rep.churn_enabled = true;
        rep.peak_clients = 64u;
        rep.total_connects = 80ULL;
        rep.total_disconnects = 80ULL;
        rep.total_reconnects = 16ULL;
        rep.server_tick_p50_ms = 0.45;
        rep.server_tick_p95_ms = 0.92;
        rep.server_tick_p99_ms = 1.35;
        rep.server_tick_max_ms = 1.6;
        rep.slowest_tick = 41u;
        rep.max_tick_p99_ms = 25.0;
        rep.aoi_cull_ratio = 0.78;
        rep.delta_compression_ratio = 0.64;
        rep.avg_client_tx_kbps = 28.4;
        rep.peak_client_tx_kbps = 54.2;
        rep.max_bw_kbps = 64.0;
        rep.bw_throttled_packets = 12ULL;
        rep.lag_comp_hits_verified = 40ULL;
        rep.lag_comp_hits_rejected = 40ULL;
        rep.ghost_entities_remaining = 0u;
        rep.leaked_client_slots = 0u;
        rep.baseline_resyncs = 24ULL;
        rep.blackout_recoveries = 6ULL;
        rep.snapshots_received = 5400ULL;
        rep.backward_snapshots = 0ULL;
        rep.full_scan_fallbacks = 0ULL;
        rep.live_bytes = 0ULL;

        const std::string valid_json = net_scale_load_report_to_json(rep, 2);
        auto parsed = parse_net_scale_load_report_json(valid_json);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed.has_value()) {
            STRATUM_EXPECT_EQ(parsed->peak_clients, 64u);
            STRATUM_EXPECT_EQ(parsed->total_connects, 80ULL);
            STRATUM_EXPECT_EQ(parsed->total_reconnects, 16ULL);
            STRATUM_EXPECT_NEAR(parsed->server_tick_p99_ms, 1.35, 1e-5);
            STRATUM_EXPECT_NEAR(parsed->aoi_cull_ratio, 0.78, 1e-5);
            STRATUM_EXPECT_NEAR(parsed->delta_compression_ratio, 0.64, 1e-5);
            STRATUM_EXPECT_EQ(parsed->bw_throttled_packets, 12ULL);
            STRATUM_EXPECT_EQ(parsed->blackout_recoveries, 6ULL);
            STRATUM_EXPECT_EQ(parsed->live_bytes, 0ULL);
        }

        // Unknown key MUST be rejected
        {
            std::string bad = valid_json;
            const size_t pos = bad.rfind('}');
            bad.insert(pos, ",\n  \"rogue_unknown_key\": 123\n");
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(bad).has_value());
        }

        // Duplicate key MUST be rejected
        {
            std::string bad = valid_json;
            const size_t pos = bad.rfind('}');
            bad.insert(pos, ",\n  \"peak_clients\": 64\n");
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(bad).has_value());
        }

        // Trailing garbage MUST be rejected
        STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(valid_json + " trailing").has_value());

        // Inconsistent counts: total_connects < peak_clients MUST be rejected
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.total_connects = 32ULL;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }

        // Non-monotonic percentiles (p99 < p95) MUST be rejected
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.server_tick_p99_ms = 0.50;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }

        // Dishonest passed=true with ghosts or live_bytes > 0 MUST be rejected
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.ghost_entities_remaining = 1u;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.live_bytes = 64ULL;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }

        // Out-of-range aoi_cull_ratio MUST be rejected
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.aoi_cull_ratio = 1.25;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }

        // Tightened invariant checks: peak_clients > configured_clients, non-positive caps,
        // and dishonest passed=true with peak < configured, bw cap breach, fallbacks > 0, or missing lag-comp!
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.peak_clients = 99u;
            bad_rep.total_connects = 120ULL;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.max_tick_p99_ms = 0.0;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.max_bw_kbps = 0.0;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.peak_clients = 32u;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.peak_client_tx_kbps = 64.5; // > max_bw_kbps (64.0) with strict check
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.full_scan_fallbacks = 1ULL;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.lag_comp_hits_verified = 0ULL;
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }
        {
            NetScaleLoadReport bad_rep = rep;
            bad_rep.failure_reason = "should not pass with non-empty failure_reason";
            STRATUM_EXPECT_FALSE(parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value());
        }

        // The outcome, the ticks and the reason must agree with each other.
        const auto rejects = [&](auto change) {
            NetScaleLoadReport bad_rep = rep;
            change(bad_rep);
            return !parse_net_scale_load_report_json(net_scale_load_report_to_json(bad_rep, 0)).has_value();
        };
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.outcome = NetScaleLoadOutcome::TooSlow; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.passed = false; r.failure_reason = "x"; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.passed = false; r.outcome = NetScaleLoadOutcome::Failed; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.ticks_executed = 179u; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.slowest_tick = 181u; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.slowest_tick = 0u; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.ticks_over_budget = 181u; }));
        STRATUM_EXPECT_TRUE(rejects([](auto& r) { r.server_tick_max_ms = 1.0; }));
    }

    // 5B: Negative & Positive CLI tests against real `stratum` executable
#if defined(STRATUM_CLI_BIN)
    {
        const fs::path cli_bin(STRATUM_CLI_BIN);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(cli_bin));

        // --clients 0 -> non-zero + structured JSON error
        {
            std::string out;
            auto rc = core::os_run_process(cli_bin, {"net-test", "--scale-load", "--clients", "0", "--json"}, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            STRATUM_EXPECT_TRUE(out.find("\"passed\": false") != std::string::npos);
            STRATUM_EXPECT_TRUE(out.find("\"error\":") != std::string::npos);
        }

        // --profile bogus -> non-zero + structured JSON error
        {
            std::string out;
            auto rc = core::os_run_process(cli_bin, {"net-test", "--scale-load", "--profile", "bogus", "--json"}, &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            STRATUM_EXPECT_TRUE(out.find("\"passed\": false") != std::string::npos);
            STRATUM_EXPECT_TRUE(out.find("\"error\":") != std::string::npos);
        }

        // Impossible --max-tick-p99-ms 0.0001 -> non-zero + valid strict-parsed JSON report with passed=false!
        {
            std::string out;
            auto rc = core::os_run_process(
                cli_bin,
                {"net-test", "--scale-load", "--clients", "16", "--entities", "40",
                 "--ticks", "40", "--no-churn", "--profile", "clean",
                 "--max-tick-p99-ms", "0.0001", "--json"},
                &out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
            auto parsed = parse_net_scale_load_report_json(out);
            STRATUM_EXPECT_TRUE(parsed.has_value());
            if (parsed.has_value()) {
                STRATUM_EXPECT_FALSE(parsed->passed);
                STRATUM_EXPECT_TRUE(parsed->server_tick_p99_ms > 0.0001);
                STRATUM_EXPECT_TRUE(parsed->outcome == NetScaleLoadOutcome::TooSlow);
                STRATUM_EXPECT_EQ(parsed->peak_clients, 16u);
                STRATUM_EXPECT_EQ(parsed->live_bytes, 0ULL);
            }
        }

        // Positive CLI scale-load run -> exit 0 + strict JSON report pass + 0 live bytes!
        {
            std::string out;
            const std::string budget_str = kRelaxedPerfBuild ? "180.0" : "25.0";
            auto rc = core::os_run_process(
                cli_bin,
                {"net-test", "--scale-load", "--clients", "64", "--entities", "120",
                 "--ticks", "100", "--churn", "--profile", "hostile",
                 "--max-tick-p99-ms", budget_str, "--json"},
                &out);
            if (!rc.has_value() || *rc != 0) {
                std::fprintf(stderr, "Positive CLI scale-load failed (rc=%d):\n%s\n",
                             rc.has_value() ? *rc : -1, out.c_str());
            }
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto parsed = parse_net_scale_load_report_json(out);
            STRATUM_EXPECT_TRUE(parsed.has_value());
            if (parsed.has_value()) {
                STRATUM_EXPECT_TRUE(parsed->passed);
                STRATUM_EXPECT_EQ(parsed->peak_clients, 64u);
                STRATUM_EXPECT_EQ(parsed->ghost_entities_remaining, 0u);
                STRATUM_EXPECT_EQ(parsed->live_bytes, 0ULL);
            }
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 6: Aether Citadel live multiplayer scale-load + lag-comp combat + churn integration
// ============================================================================
STRATUM_TEST(aether_citadel_multiplayer_scale_load_and_combat_integration) {
#if defined(STRATUM_AETHER_CITADEL_PATH)
    {
        const fs::path game_bin(STRATUM_AETHER_CITADEL_PATH);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(game_bin));
        NvmeScratchDir scratch("aether_mp");
        const fs::path report_path = scratch.path / "aether_mp_scale_report.json";

        std::string out;
        auto rc = core::os_run_process(
            game_bin,
            {
                "--headless",
                "--backend", "software",
                "--width", "160",
                "--height", "90",
                "--sim-ticks", "180",
                "--multiplayer-test",
                "--mp-scale-load",
                "--mp-clients", "64",
                "--net-profile", "hostile",
                "--verify-completion",
                "--json-report", path_to_utf8(report_path)
            },
            &out);
        if (!rc.has_value() || *rc != 0) {
            std::fprintf(stderr, "Aether Citadel --mp-scale-load failed (rc=%d):\n%s\n",
                         rc.has_value() ? *rc : -1, out.c_str());
        }
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        STRATUM_EXPECT_TRUE(out.find("victory=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("mp_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("mp_scale_ok=true") != std::string::npos);
        STRATUM_EXPECT_TRUE(out.find("live_bytes=0") != std::string::npos);

        const std::string rep_text = read_all_text(report_path);
        STRATUM_EXPECT_TRUE(rep_text.find("\"mp_scale_load\"") != std::string::npos);
        STRATUM_EXPECT_TRUE(rep_text.find("\"mp_combat_hits_verified\"") != std::string::npos);
        STRATUM_EXPECT_TRUE(rep_text.find("\"mp_combat_hits_rejected\"") != std::string::npos);
    }
#endif
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    g_self_exe_path = core::os_executable_path();
    if (g_self_exe_path.empty() && argc > 0 && argv[0] != nullptr) {
        std::error_code ec;
        g_self_exe_path = fs::weakly_canonical(fs::path(argv[0]), ec);
    }

#if !defined(_WIN32)
    std::unordered_map<std::string, std::string> opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg.starts_with("--")) {
            const size_t eq = arg.find('=');
            if (eq != std::string_view::npos) {
                opts.emplace(std::string(arg.substr(2u, eq - 2u)), std::string(arg.substr(eq + 1u)));
            }
        }
    }
    if (auto it = opts.find("role"); it != opts.end()) {
        if (it->second == "scale-server") return run_worker_scale_server(opts);
        if (it->second == "scale-worker") return run_worker_scale_clients(opts);
        std::fprintf(stderr, "Unknown --role: %s\n", it->second.c_str());
        return 2;
    }
#endif

    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_multiplayer_scale_load: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
