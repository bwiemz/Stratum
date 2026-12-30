#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/dedicated_server.hpp"
#include "stratum/network/impairment.hpp"
#include "stratum/network/lag_compensation.hpp"
#include "stratum/network/matchmaking.hpp"
#include "stratum/network/network_system.hpp"
#include "stratum/network/prediction.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/network/scalable_interest.hpp"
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
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <cerrno>
    #include <csignal>
    #include <fcntl.h>
    #include <spawn.h>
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

std::atomic<uint64_t> g_tmp_seq{0ULL};
fs::path g_self_exe_path;

struct NvmeTmpDir {
    fs::path path;
    explicit NvmeTmpDir(std::string_view tag) {
        const uint64_t seq = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        const fs::path base = g_self_exe_path.empty() ? fs::current_path() : g_self_exe_path.parent_path();
        path = base / ("_mp_impair_" + std::string(tag) + "_" +
                       std::to_string(core::os_pid()) + "_" + std::to_string(seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeTmpDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool parse_u64_sv(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

double parse_f64_str(const std::string& s, double def = 0.0) noexcept {
    char* endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (!endp || endp == s.c_str()) return def;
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

std::string path_to_utf8(const fs::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

fs::path utf8_to_path(std::string_view sv) {
    std::u8string u8(sv.size(), char8_t{0});
    for (size_t i = 0; i < sv.size(); ++i) {
        u8[i] = static_cast<char8_t>(static_cast<unsigned char>(sv[i]));
    }
    return fs::path(u8);
}

// Portable async OS child process launcher (posix_spawn on POSIX, CreateProcessW on Win32).
// Launches strictly from the main thread with zero fork-in-threads TSan hazards, proper
// CommandLineToArgvW backslash/quote escaping, UTF-8 path roundtripping, and bounded wait +
// forced termination cleanup on hang or early scope exit.
class ChildProcess {
public:
    ChildProcess() = default;
    ~ChildProcess() {
        if (running_) {
            terminate_and_reap();
        }
    }

    ChildProcess(const ChildProcess&) = delete;
    ChildProcess& operator=(const ChildProcess&) = delete;

    ChildProcess(ChildProcess&& other) noexcept { *this = std::move(other); }
    ChildProcess& operator=(ChildProcess&& other) noexcept {
        if (this != &other) {
            if (running_) terminate_and_reap();
#if defined(_WIN32)
            proc_handle_ = other.proc_handle_;
            other.proc_handle_ = nullptr;
#else
            pid_ = other.pid_;
            other.pid_ = -1;
#endif
            running_ = other.running_;
            other.running_ = false;
        }
        return *this;
    }

    bool spawn(const fs::path& exe, const std::vector<std::string>& args) {
#if defined(_WIN32)
        // Standard Microsoft CRT CommandLineToArgvW quoting rule:
        // backslashes before '"' or the closing '"' must be doubled.
        auto quote_w = [](const std::wstring& s) -> std::wstring {
            std::wstring out;
            out.reserve(s.size() + 4u);
            out.push_back(L'\"');
            size_t backslashes = 0u;
            for (wchar_t c : s) {
                if (c == L'\\') {
                    ++backslashes;
                } else if (c == L'\"') {
                    out.append(backslashes * 2u + 1u, L'\\');
                    out.push_back(L'\"');
                    backslashes = 0u;
                } else {
                    if (backslashes > 0u) {
                        out.append(backslashes, L'\\');
                        backslashes = 0u;
                    }
                    out.push_back(c);
                }
            }
            if (backslashes > 0u) {
                out.append(backslashes * 2u, L'\\');
            }
            out.push_back(L'\"');
            return out;
        };
        auto to_wide = [](const std::string& s) -> std::wstring {
            if (s.empty()) return {};
            const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
            std::wstring w(static_cast<size_t>(std::max(0, n)), L'\0');
            if (n > 0) {
                ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
            }
            return w;
        };
        std::wstring cmdline = quote_w(exe.wstring());
        for (const std::string& a : args) {
            cmdline += L" ";
            cmdline += quote_w(to_wide(a));
        }
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back(L'\0');
        if (!::CreateProcessW(exe.c_str(), mutable_cmd.data(), nullptr, nullptr, FALSE,
                              CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
            return false;
        }
        ::CloseHandle(pi.hThread);
        proc_handle_ = pi.hProcess;
        running_ = true;
        return true;
#else
        std::string exe_str = path_to_utf8(exe);
        std::vector<std::string> storage;
        storage.reserve(args.size() + 1u);
        storage.push_back(exe_str);
        for (const std::string& a : args) storage.push_back(a);
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(storage.size() + 1u);
        for (std::string& s : storage) argv_ptrs.push_back(s.data());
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
#endif
    }

    int wait(uint32_t timeout_ms = 30000u) {
        if (!running_) return -1;
#if defined(_WIN32)
        const DWORD wr = ::WaitForSingleObject(proc_handle_, static_cast<DWORD>(timeout_ms));
        if (wr == WAIT_TIMEOUT) {
            (void)::TerminateProcess(proc_handle_, 1u);
            (void)::WaitForSingleObject(proc_handle_, 5000u);
            ::CloseHandle(proc_handle_);
            proc_handle_ = nullptr;
            running_ = false;
            return -2;
        }
        DWORD code = 1;
        (void)::GetExitCodeProcess(proc_handle_, &code);
        ::CloseHandle(proc_handle_);
        proc_handle_ = nullptr;
        running_ = false;
        return static_cast<int>(code);
#else
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        int status = 0;
        while (true) {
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
#endif
    }

    void terminate_and_reap() noexcept {
        if (!running_) return;
        running_ = false;
#if defined(_WIN32)
        if (proc_handle_ != nullptr) {
            (void)::TerminateProcess(proc_handle_, 1u);
            (void)::WaitForSingleObject(proc_handle_, 5000u);
            ::CloseHandle(proc_handle_);
            proc_handle_ = nullptr;
        }
#else
        if (pid_ > 0) {
            (void)::kill(pid_, SIGTERM);
            int status = 0;
            bool reaped = false;
            for (int i = 0; i < 40; ++i) {
                const pid_t w = ::waitpid(pid_, &status, WNOHANG);
                if (w == pid_ || (w < 0 && errno != EINTR)) {
                    reaped = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (!reaped) {
                (void)::kill(pid_, SIGKILL);
                while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
            }
            pid_ = -1;
        }
#endif
    }

private:
#if defined(_WIN32)
    HANDLE proc_handle_ = nullptr;
#else
    pid_t pid_ = -1;
#endif
    bool running_ = false;
};

bool wait_for_file(const fs::path& p, uint32_t timeout_ms = 15000u) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    std::error_code ec;
    while (std::chrono::steady_clock::now() < deadline) {
        if (fs::is_regular_file(p, ec) && !ec && fs::file_size(p, ec) > 0u) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

ecs::Entity spawn_rep_entity(ecs::World& world,
                             uint32_t net_id,
                             Float3 pos,
                             float interest_radius = 40.0f) {
    const ecs::Entity e = world.create_entity();
    ecs::TransformComponent tf{};
    tf.position = pos;
    tf.rotation = Quat::identity();
    tf.dirty = false;
    world.add_component<ecs::TransformComponent>(e, tf);

    ecs::NetworkIdentityComponent nid{};
    nid.net_id = net_id;
    nid.interest_radius = interest_radius;
    nid.replicated = true;
    world.add_component<ecs::NetworkIdentityComponent>(e, nid);
    return e;
}

// --- Multi-process OS Worker Implementations (Real 127.0.0.1 UdpTransport + ImpairedTransport) ---

int run_worker_dedicated_server(const std::unordered_map<std::string, std::string>& opts) {
    const std::string profile_name = opts.contains("profile") ? opts.at("profile") : "hostile";
    const std::string scenario = opts.contains("scenario") ? opts.at("scenario") : "stress";
    const fs::path port_file = utf8_to_path(opts.at("port-file"));
    const fs::path result_file = utf8_to_path(opts.at("result-file"));
    const uint32_t duration_ms = static_cast<uint32_t>(kv_u64(opts, "duration-ms", 2200u));
    const uint64_t seed = kv_u64(opts, "seed", 0xD00D1337ULL);

    NetworkImpairmentPreset preset = NetworkImpairmentPreset::Hostile;
    if (!parse_impairment_preset(profile_name, preset)) {
        std::fprintf(stderr, "Worker server: invalid profile %s\n", profile_name.c_str());
        return 2;
    }

    NetworkImpairmentProfile prof = make_impairment_profile(preset, seed);
    if (scenario == "blackout_ds") {
        prof.blackout_start_sec = 0.7;
        prof.blackout_duration_sec = 2.5;
    } else if (scenario == "cleanup") {
        prof = make_impairment_profile(NetworkImpairmentPreset::Wifi, seed);
    }

    DedicatedServerStats final_stats{};
    ImpairmentTelemetry final_telem{};
    size_t final_phys_bodies = 0u;
    size_t final_lag_tracks = 0u;
    uint32_t final_shard_auth = 0u;
    uint64_t lag_hits_manual = 0ULL;
    uint64_t lag_queries_manual = 0ULL;
    uint64_t dropped_ticks = 0ULL;

    {
        DedicatedServerConfig cfg{};
        cfg.use_udp = true;
        cfg.port = 0u; // Ephemeral OS UDP port
        cfg.shard_count = 2u;
        cfg.max_clients = 16u;
        cfg.tick_rate_hz = 20.0f;
        cfg.client_budget_kbps = 96.0;
        cfg.worker_threads = 2u;
        cfg.require_match_token = true;
        cfg.token_secret = "mp-impairment-test-secret";
        cfg.default_interp_delay_sec = 0.05;
        cfg.impairment_profile = prof;

        if (scenario == "blackout_ds") {
            cfg.heartbeat_timeout_sec = 1.2;
            cfg.reconnect_grace_sec = 5.0;
            cfg.extra_world_entities = 6u;
        } else if (scenario == "cleanup") {
            cfg.heartbeat_timeout_sec = 0.5;
            cfg.reconnect_grace_sec = 0.4;
            cfg.extra_world_entities = 0u;
        } else {
            cfg.heartbeat_timeout_sec = 6.0;
            cfg.reconnect_grace_sec = 4.0;
            cfg.extra_world_entities = 4u;
        }

        DedicatedServer srv;
        if (auto st = srv.init(cfg); !st) {
            std::fprintf(stderr, "Worker server init failed: %s\n", st.error().message.c_str());
            return 1;
        }

        // Spawn a dedicated AOI-orbiting moving target for AOI enter/exit/re-enter + lag-comp validation
        uint32_t orbit_net_id = 0u;
        if (scenario != "cleanup") {
            if (auto r = srv.spawn_world_entity(9001u, Float3{10.0f, 1.0f, 0.0f}, Float3{0.0f, 0.0f, 0.0f}, 1.0f, 0u)) {
                orbit_net_id = *r;
            }
        }

        // Publish ephemeral port + session_id atomically for parent & clients
        std::ostringstream pf;
        pf << "port=" << srv.bound_port() << "\n"
           << "session_id=" << srv.session_id() << "\n";
        if (!core::os_write_file_atomic_durable(port_file, pf.str(), "port").has_value()) {
            return 1;
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kTickInterval = std::chrono::milliseconds(50);

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (elapsed * 1000.0 >= static_cast<double>(duration_ms)) {
                break;
            }
            if (srv.impaired_transport() != nullptr) {
                srv.impaired_transport()->pump();
            }
            if (now >= next_tick) {
                next_tick += kTickInterval;

                // Drive orbiting target to exercise AOI enter -> exit -> re-enter in stress scenario
                if (orbit_net_id != 0u) {
                    if (ShardEntityRecord* rec = srv.shards().find_authoritative_entity(orbit_net_id)) {
                        const float vx = (elapsed < 0.7) ? 14.0f : (elapsed < 1.3 ? 120.0f : -120.0f);
                        rec->velocity = Float3{vx, 0.0f, 0.0f};
                        if (scenario == "stress" && elapsed >= 0.7 && elapsed < 1.3) {
                            // Push beyond far_radius * 1.1 (280 * 1.1 = 308) to verify AOI exit removal!
                            rec->position = Float3{360.0f, 1.0f, 0.0f};
                            rec->velocity = Float3{0.0f, 0.0f, 0.0f};
                        } else if (scenario == "stress" && elapsed >= 1.3) {
                            // Bring back inside AOI for clean re-enter!
                            rec->position = Float3{12.0f + static_cast<float>(elapsed - 1.3) * 8.0f, 1.0f, 0.0f};
                            rec->velocity = Float3{8.0f, 0.0f, 0.0f};
                        }
                    }
                }

                srv.tick(0.05);

                // Validate lag-compensated hit raycast under jitter + interp_delay
                if (orbit_net_id != 0u && srv.current_tick() >= 8u && (srv.current_tick() % 3u) == 0u) {
                    const double sim_rtt = std::max(0.04, prof.base_latency_ms * 0.002);
                    const double interp_d = 0.05;
                    const double total_rewind = std::clamp(sim_rtt * 0.5 + interp_d, 0.0, 0.5);
                    HistoricalPose hp{};
                    if (srv.lag_comp().sample_pose(orbit_net_id, srv.now_sec() - total_rewind, hp)) {
                        const Vec3 target_p(hp.position);
                        const Vec3 orig = target_p + Vec3(0.0f, 0.0f, -10.0f);
                        const Vec3 dir = normalize(target_p - orig);
                        const LagCompRaycastResult hit = srv.validate_hit_raycast(
                            orig, dir, 30.0f, sim_rtt, 0u, interp_d);
                        ++lag_queries_manual;
                        if (hit.hit && !hit.hit_world_geometry && hit.net_id == orbit_net_id) {
                            ++lag_hits_manual;
                        }
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        final_stats = srv.stats();
        final_telem = srv.impairment_telemetry();
        final_phys_bodies = srv.physics_body_count();
        final_lag_tracks = srv.lag_comp().tracked_entity_count();
        final_shard_auth = srv.shards().total_authoritative_count();
        dropped_ticks = srv.shards().total_dropped_tick_errors();
        srv.shutdown();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rf;
    rf << "ticks=" << final_stats.ticks_executed << "\n"
       << "active_clients=" << final_stats.active_clients << "\n"
       << "peak_clients=" << final_stats.peak_clients << "\n"
       << "tokens_accepted=" << final_stats.tokens_accepted << "\n"
       << "heartbeats_received=" << final_stats.heartbeats_received << "\n"
       << "heartbeat_evictions=" << final_stats.heartbeat_evictions << "\n"
       << "reconnect_resyncs=" << final_stats.reconnect_resyncs << "\n"
       << "orphaned_reclaimed=" << final_stats.orphaned_entities_reclaimed << "\n"
       << "stale_inputs_dropped=" << final_stats.stale_inputs_dropped << "\n"
       << "lag_comp_queries=" << lag_queries_manual << "\n"
       << "lag_comp_hits=" << lag_hits_manual << "\n"
       << "dropped_ticks=" << dropped_ticks << "\n"
       << "final_phys_bodies=" << final_phys_bodies << "\n"
       << "final_lag_tracks=" << final_lag_tracks << "\n"
       << "final_shard_auth=" << final_shard_auth << "\n"
       << "packets_sent=" << final_telem.packets_sent << "\n"
       << "packets_delivered=" << final_telem.packets_delivered << "\n"
       << "dropped_loss=" << final_telem.dropped_loss << "\n"
       << "dropped_blackout=" << final_telem.dropped_blackout << "\n"
       << "dropped_mtu=" << final_telem.dropped_mtu << "\n"
       << "dropped_bw=" << final_telem.dropped_bw << "\n"
       << "duplicated=" << final_telem.duplicated << "\n"
       << "reordered=" << final_telem.reordered << "\n"
       << "avg_delay_ms=" << final_telem.avg_added_delay_ms << "\n"
       << "p95_delay_ms=" << final_telem.p95_added_delay_ms << "\n"
       << "avg_srtt_ms=" << final_stats.avg_srtt_ms << "\n"
       << "live_bytes=" << live_bytes << "\n";
    (void)core::os_write_file_atomic_durable(result_file, rf.str(), "res");
    return (live_bytes == 0ULL) ? 0 : 1;
}

int run_worker_dedicated_client(const std::unordered_map<std::string, std::string>& opts) {
    const uint16_t srv_port = static_cast<uint16_t>(kv_u64(opts, "server-port", 0u));
    const uint64_t session_id = kv_u64(opts, "session-id", 0u);
    const uint32_t player_id = static_cast<uint32_t>(kv_u64(opts, "player-id", 101u));
    const std::string profile_name = opts.contains("profile") ? opts.at("profile") : "hostile";
    const std::string scenario = opts.contains("scenario") ? opts.at("scenario") : "stress";
    const fs::path result_file = utf8_to_path(opts.at("result-file"));
    const uint32_t duration_ms = static_cast<uint32_t>(kv_u64(opts, "duration-ms", 1900u));
    const uint32_t disconnect_at_ms = static_cast<uint32_t>(kv_u64(opts, "disconnect-at-ms", 0u));
    const uint32_t silent_at_ms = static_cast<uint32_t>(kv_u64(opts, "silent-at-ms", 0u));
    const uint64_t seed = kv_u64(opts, "seed", 0xC11E0000ULL + player_id);

    NetworkImpairmentPreset preset = NetworkImpairmentPreset::Hostile;
    if (!parse_impairment_preset(profile_name, preset)) {
        return 2;
    }
    NetworkImpairmentProfile prof = make_impairment_profile(preset, seed);
    if (scenario == "blackout_ds") {
        prof.blackout_start_sec = 0.7;
        prof.blackout_duration_sec = 2.5;
    } else if (scenario == "cleanup") {
        prof = make_impairment_profile(NetworkImpairmentPreset::Wifi, seed);
    }

    bool connected_ever = false;
    bool recovered_post_blackout = false;
    bool saw_orbit_enter = false;
    bool saw_orbit_exit = false;
    bool saw_orbit_reenter = false;
    uint32_t backward_tick_snaps = 0u;
    uint64_t snapshots_rx = 0ULL;
    uint64_t stale_snaps = 0ULL;
    uint64_t entities_removed = 0ULL;
    uint64_t heartbeats_acked = 0ULL;
    size_t final_known_entities = 0u;
    double max_visual_jump = 0.0;
    uint32_t pred_reconciles = 0u;
    ImpairmentTelemetry final_telem{};

    {
        auto udp = std::make_unique<UdpTransport>();
        if (!udp->bind(NetAddress::loopback_v4(0u)).has_value()) {
            return 1;
        }
        ImpairedTransport imp(std::move(udp), prof, ImpairmentClockMode::WallClock);

        MatchToken tok{};
        tok.session_id = session_id;
        tok.issued_at_ms = 1000ULL;
        tok.expires_at_ms = 600000ULL;
        tok.player_id = player_id;
        tok.shard_id = player_id % 2u;
        tok.skill_rating = 1200u;
        tok.region = "us-east";
        MatchTokenSigner signer("mp-impairment-test-secret");
        signer.sign(tok);

        const NetAddress srv_addr = NetAddress::loopback_v4(srv_port);
        DedicatedServerClient client;
        PredictionController pred;
        pred.set_smoothing_config(PredictionSmoothingConfig{.decay_rate = 12.0f, .snap_threshold = 4.0f});
        PredictionState pred_state{};
        Vec3 prev_visual_pos(0.0f, 0.0f, 0.0f);
        bool has_prev_visual = false;

        uint16_t input_seq = 1u;
        uint32_t tick_idx = 0u;
        uint32_t max_seen_tick = 0u;
        uint32_t pre_blackout_tick = 0u;
        bool reconnect_sent = false;
        bool disconnected_explicitly = false;
        double last_snap_time = 0.0;

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kTickInterval = std::chrono::milliseconds(50);

        (void)client.connect_with_token(tok, srv_addr, imp, 0.0);

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t_start).count();
            const uint32_t elapsed_ms = static_cast<uint32_t>(elapsed * 1000.0);
            if (elapsed_ms >= duration_ms) {
                break;
            }

            if (silent_at_ms > 0u && elapsed_ms >= silent_at_ms) {
                // Simulate hard crash / network cut: stop all TX/RX!
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }

            if (disconnect_at_ms > 0u && elapsed_ms >= disconnect_at_ms && !disconnected_explicitly) {
                if (client.is_connected()) {
                    (void)client.disconnect(imp);
                    imp.pump();
                }
                disconnected_explicitly = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                break;
            }

            imp.pump();
            const uint64_t prev_snaps = client.snapshots_received();
            client.poll(imp, elapsed);

            if (client.is_connected()) {
                connected_ever = true;
            }
            if (client.snapshots_received() > prev_snaps) {
                last_snap_time = elapsed;
                if (client.last_server_tick() < max_seen_tick) {
                    ++backward_tick_snaps;
                } else {
                    max_seen_tick = client.last_server_tick();
                }

                // Track AOI enter -> exit -> re-enter on entity 9001
                const bool has_9001 = (client.find_entity(9001u) != nullptr);
                if (!saw_orbit_enter && has_9001) {
                    saw_orbit_enter = true;
                } else if (saw_orbit_enter && !saw_orbit_exit && !has_9001) {
                    saw_orbit_exit = true;
                } else if (saw_orbit_exit && has_9001) {
                    saw_orbit_reenter = true;
                }

                // Track post-blackout recovery
                if (scenario == "blackout_ds") {
                    if (elapsed < 0.7) {
                        pre_blackout_tick = std::max(pre_blackout_tick, client.last_server_tick());
                    } else if (elapsed > 3.3 &&
                               client.last_server_tick() > pre_blackout_tick &&
                               client.known_entity_count() > 0u) {
                        recovered_post_blackout = true;
                    }
                }

                // Exercise smooth prediction reconciliation against server acked input
                if (client.last_ack_input_seq() != 0u) {
                    if (const auto* self_ent = client.find_entity(1000u)) {
                        (void)self_ent;
                    }
                    // Reconcile against synthetic small authoritative correction to verify smoothness
                    if (const PredictionEntry* pe = pred.find_entry(client.last_ack_input_seq())) {
                        ServerSnapshot ssnap{};
                        ssnap.ack_input_seq = client.last_ack_input_seq();
                        ssnap.auth_position = pe->state.position + Vec3(0.08f, 0.0f, 0.0f);
                        ssnap.auth_velocity = pe->state.velocity;
                        const ReconcileResult rr = pred.reconcile(ssnap);
                        if (rr.accepted) {
                            ++pred_reconciles;
                        }
                    }
                }
            }

            if (now >= next_tick) {
                next_tick += kTickInterval;
                ++tick_idx;

                pred.decay_visual_error(0.05f);

                // After blackout ends, if client hasn't received snapshots for >1.4s, reconnect with token!
                if (scenario == "blackout_ds" && elapsed > 3.25 && !reconnect_sent &&
                    (elapsed - last_snap_time) > 1.2) {
                    reconnect_sent = true;
                    client.clear_local_state();
                    (void)client.connect_with_token(tok, srv_addr, imp, elapsed);
                }

                if (!client.is_connected()) {
                    if ((tick_idx % 2u) == 0u) {
                        (void)client.connect_with_token(tok, srv_addr, imp, elapsed);
                    }
                } else {
                    if ((tick_idx % 4u) == 0u) {
                        (void)client.send_heartbeat(imp, elapsed);
                    }
                    ClientInputCmd cmd{};
                    cmd.input_seq = input_seq++;
                    cmd.client_tick = tick_idx;
                    cmd.move_x = 4.0f * std::cos(static_cast<float>(elapsed) * 1.5f);
                    cmd.move_y = 0.0f;
                    cmd.move_z = 3.0f * std::sin(static_cast<float>(elapsed) * 1.5f);
                    cmd.dt = 0.05f;

                    pred_state = PredictionController::default_step(pred.has_history() ? pred.latest_state() : pred_state, cmd);
                    pred.record_input(cmd.input_seq, cmd, pred_state);

                    const Vec3 cur_vis = pred.smoothed_position();
                    if (has_prev_visual) {
                        const double step_d = static_cast<double>(length(cur_vis - prev_visual_pos));
                        max_visual_jump = std::max(max_visual_jump, step_d);
                    }
                    prev_visual_pos = cur_vis;
                    has_prev_visual = true;

                    (void)client.send_input(cmd, imp);
                }
                imp.pump();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        if (scenario == "cleanup" && disconnect_at_ms == 0u && silent_at_ms == 0u && client.is_connected()) {
            // Observer client records final known_entities_ before disconnecting cleanly
            final_known_entities = client.known_entity_count();
            (void)client.disconnect(imp);
            imp.pump();
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            imp.pump();
        } else {
            final_known_entities = client.known_entity_count();
        }

        snapshots_rx = client.snapshots_received();
        stale_snaps = client.stale_snapshots_dropped();
        entities_removed = client.entities_removed();
        heartbeats_acked = client.heartbeats_acked();
        final_telem = imp.telemetry();
        imp.close();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rf;
    rf << "connected=" << (connected_ever ? 1 : 0) << "\n"
       << "recovered_post_blackout=" << (recovered_post_blackout ? 1 : 0) << "\n"
       << "saw_orbit_enter=" << (saw_orbit_enter ? 1 : 0) << "\n"
       << "saw_orbit_exit=" << (saw_orbit_exit ? 1 : 0) << "\n"
       << "saw_orbit_reenter=" << (saw_orbit_reenter ? 1 : 0) << "\n"
       << "backward_tick_snaps=" << backward_tick_snaps << "\n"
       << "snapshots_rx=" << snapshots_rx << "\n"
       << "stale_snaps=" << stale_snaps << "\n"
       << "entities_removed=" << entities_removed << "\n"
       << "heartbeats_acked=" << heartbeats_acked << "\n"
       << "final_known_entities=" << final_known_entities << "\n"
       << "pred_reconciles=" << pred_reconciles << "\n"
       << "max_visual_jump=" << max_visual_jump << "\n"
       << "packets_sent=" << final_telem.packets_sent << "\n"
       << "packets_delivered=" << final_telem.packets_delivered << "\n"
       << "dropped_loss=" << final_telem.dropped_loss << "\n"
       << "dropped_blackout=" << final_telem.dropped_blackout << "\n"
       << "duplicated=" << final_telem.duplicated << "\n"
       << "reordered=" << final_telem.reordered << "\n"
       << "avg_delay_ms=" << final_telem.avg_added_delay_ms << "\n"
       << "p95_delay_ms=" << final_telem.p95_added_delay_ms << "\n"
       << "live_bytes=" << live_bytes << "\n";
    (void)core::os_write_file_atomic_durable(result_file, rf.str(), "cres");
    return (live_bytes == 0ULL) ? 0 : 1;
}

int run_worker_rep_blackout_server(const std::unordered_map<std::string, std::string>& opts) {
    const fs::path port_file = utf8_to_path(opts.at("port-file"));
    const fs::path result_file = utf8_to_path(opts.at("result-file"));
    const uint32_t duration_ms = static_cast<uint32_t>(kv_u64(opts, "duration-ms", 4800u));
    const uint64_t seed = kv_u64(opts, "seed", 0xB1AC0001ULL);

    NetworkImpairmentProfile prof = make_impairment_profile(NetworkImpairmentPreset::Blackout3s, seed);
    prof.blackout_start_sec = 0.6;
    prof.blackout_duration_sec = 2.6; // 52 ticks > 32-tick baseline history!

    uint64_t resync_handled = 0ULL;
    ImpairmentTelemetry telem{};

    {
        auto udp = std::make_unique<UdpTransport>();
        if (!udp->bind(NetAddress::loopback_v4(0u)).has_value()) return 1;
        const uint16_t port = udp->local_port();
        ImpairedTransport imp(std::move(udp), prof, ImpairmentClockMode::WallClock);

        ReplicationServer::Config scfg{};
        scfg.idle_timeout_sec = 10.0f; // Stay alive across 2.6s blackout to verify in-session resync!
        scfg.rtt_resend_sec = 0.04;
        scfg.default_view_radius = 80.0f;
        scfg.aoi_exit_hysteresis = 0.10f;
        ReplicationServer server(scfg);

        ecs::World world;
        const ecs::Entity e_persist = spawn_rep_entity(world, 10u, {5.0f, 0.0f, 0.0f}, 80.0f);
        const ecs::Entity e_despawn = spawn_rep_entity(world, 20u, {8.0f, 0.0f, 0.0f}, 80.0f);
        bool mutated_during_blackout = false;

        std::ostringstream pf;
        pf << "port=" << port << "\n";
        if (!core::os_write_file_atomic_durable(port_file, pf.str(), "rport").has_value()) return 1;

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kTickInterval = std::chrono::milliseconds(50);

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (elapsed * 1000.0 >= static_cast<double>(duration_ms)) break;

            imp.pump();
            if (now >= next_tick) {
                next_tick += kTickInterval;
                if (auto* tf = world.get<ecs::TransformComponent>(e_persist)) {
                    tf->position.x = 5.0f + static_cast<float>(elapsed) * 2.0f;
                }
                if (!mutated_during_blackout && elapsed >= 1.5) {
                    // During blackout: destroy entity 20 and spawn entity 30!
                    // Client MUST have 0 ghost for entity 20 and cleanly receive entity 30 after resync!
                    if (world.is_alive(e_despawn)) {
                        world.destroy_entity(e_despawn);
                    }
                    (void)spawn_rep_entity(world, 30u, {15.0f, 0.0f, 0.0f}, 80.0f);
                    mutated_during_blackout = true;
                }
                server.tick(elapsed, world, imp);
                imp.pump();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        resync_handled = server.resync_requests_handled();
        telem = imp.telemetry();
        server.clear();
        imp.close();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rf;
    rf << "resync_handled=" << resync_handled << "\n"
       << "dropped_blackout=" << telem.dropped_blackout << "\n"
       << "packets_sent=" << telem.packets_sent << "\n"
       << "packets_delivered=" << telem.packets_delivered << "\n"
       << "live_bytes=" << live_bytes << "\n";
    (void)core::os_write_file_atomic_durable(result_file, rf.str(), "rsres");
    return (live_bytes == 0ULL) ? 0 : 1;
}

int run_worker_rep_blackout_client(const std::unordered_map<std::string, std::string>& opts) {
    const uint16_t srv_port = static_cast<uint16_t>(kv_u64(opts, "server-port", 0u));
    const fs::path result_file = utf8_to_path(opts.at("result-file"));
    const uint32_t duration_ms = static_cast<uint32_t>(kv_u64(opts, "duration-ms", 4500u));
    const uint64_t seed = kv_u64(opts, "seed", 0xB1AC0002ULL);

    NetworkImpairmentProfile prof = make_impairment_profile(NetworkImpairmentPreset::Blackout3s, seed);
    prof.blackout_start_sec = 0.6;
    prof.blackout_duration_sec = 2.6;

    bool saw_20_pre = false;
    bool ghost_20_post = false;
    bool has_30_post = false;
    bool has_10_post = false;
    bool world_has_20_post = false;
    bool world_has_30_post = false;
    uint64_t full_resyncs = 0ULL;
    uint64_t stale_snaps = 0ULL;
    ImpairmentTelemetry telem{};

    {
        auto udp = std::make_unique<UdpTransport>();
        if (!udp->bind(NetAddress::loopback_v4(0u)).has_value()) return 1;
        ImpairedTransport imp(std::move(udp), prof, ImpairmentClockMode::WallClock);

        ReplicationClient client(0.04);
        ecs::World cli_world;
        (void)client.connect(NetAddress::loopback_v4(srv_port), 0.0, imp, {0.0f, 0.0f, 0.0f}, 80.0f);

        const auto t_start = std::chrono::steady_clock::now();
        auto next_tick = t_start;
        constexpr auto kTickInterval = std::chrono::milliseconds(50);
        uint16_t input_seq = 1u;

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (elapsed * 1000.0 >= static_cast<double>(duration_ms)) break;

            imp.pump();
            client.poll(elapsed, imp);
            client.apply_to_world(elapsed, cli_world);

            if (elapsed < 0.6 && client.latest_authoritative_state(20u) != nullptr) {
                saw_20_pre = true;
            }

            if (now >= next_tick) {
                next_tick += kTickInterval;
                if (client.is_connected()) {
                    ClientInputCmd cmd{};
                    cmd.input_seq = input_seq++;
                    cmd.move_x = 1.0f;
                    cmd.dt = 0.05f;
                    (void)client.send_input(cmd, elapsed, imp);
                }
                imp.pump();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }

        // Advance render time past jitter buffer to ensure latest state is applied to ECS world
        client.apply_to_world(10.0, cli_world);
        has_10_post = (client.latest_authoritative_state(10u) != nullptr);
        ghost_20_post = (client.latest_authoritative_state(20u) != nullptr);
        has_30_post = (client.latest_authoritative_state(30u) != nullptr);

        cli_world.each<ecs::NetworkIdentityComponent>(
            [&](ecs::Entity, const ecs::NetworkIdentityComponent& nid) {
                if (nid.net_id == 20u) world_has_20_post = true;
                if (nid.net_id == 30u) world_has_30_post = true;
            });

        full_resyncs = client.full_resyncs_received();
        stale_snaps = client.stale_snapshots_dropped();
        telem = imp.telemetry();
        client.clear();
        imp.close();
    }

    const uint64_t live_bytes = MemoryTracker::total_live_bytes();
    std::ostringstream rf;
    rf << "saw_20_pre=" << (saw_20_pre ? 1 : 0) << "\n"
       << "has_10_post=" << (has_10_post ? 1 : 0) << "\n"
       << "ghost_20_post=" << (ghost_20_post ? 1 : 0) << "\n"
       << "has_30_post=" << (has_30_post ? 1 : 0) << "\n"
       << "world_has_20_post=" << (world_has_20_post ? 1 : 0) << "\n"
       << "world_has_30_post=" << (world_has_30_post ? 1 : 0) << "\n"
       << "full_resyncs=" << full_resyncs << "\n"
       << "stale_snaps=" << stale_snaps << "\n"
       << "dropped_blackout=" << telem.dropped_blackout << "\n"
       << "live_bytes=" << live_bytes << "\n";
    (void)core::os_write_file_atomic_durable(result_file, rf.str(), "rcres");
    return (live_bytes == 0ULL) ? 0 : 1;
}

} // namespace

// ============================================================================
// TEST 1: Universal Network Impairment Layer Models, Determinism & Decorators
// ============================================================================
STRATUM_TEST(impairment_layer_models_determinism_and_dual_transport) {
    {
        // 1. Named presets parse + stringify roundtrip
        for (NetworkImpairmentPreset p : {
                 NetworkImpairmentPreset::None,
                 NetworkImpairmentPreset::Lan,
                 NetworkImpairmentPreset::Wifi,
                 NetworkImpairmentPreset::Mobile4G,
                 NetworkImpairmentPreset::Hostile,
                 NetworkImpairmentPreset::Blackout3s}) {
            NetworkImpairmentPreset parsed = NetworkImpairmentPreset::None;
            STRATUM_EXPECT_TRUE(parse_impairment_preset(to_string(p), parsed));
            STRATUM_EXPECT_EQ(static_cast<uint8_t>(parsed), static_cast<uint8_t>(p));
            const NetworkImpairmentProfile prof = make_impairment_profile(p, 42ULL);
            if (p == NetworkImpairmentPreset::None) {
                STRATUM_EXPECT_FALSE(prof.is_active());
            } else {
                STRATUM_EXPECT_TRUE(prof.is_active());
            }
        }

        // 2. Deterministic seeded replay over LoopbackTransport: identical arrival sequence & telemetry!
        auto run_seeded_sequence = [](uint64_t seed, std::vector<uint32_t>& out_seq, ImpairmentTelemetry& out_t) {
            auto [a_lb, b_lb] = LoopbackTransport::create_pair();
            const NetAddress dst = b_lb->local_address();
            auto hub = a_lb->hub();

            NetworkImpairmentProfile prof = make_impairment_profile(NetworkImpairmentPreset::Hostile, seed);
            prof.bandwidth_kbps = 0.0; // Focus on loss/jitter/dup/reorder
            ImpairedTransport imp_a(std::move(a_lb), prof, ImpairmentClockMode::Simulated);

            double now = 0.0;
            for (uint32_t i = 1u; i <= 400u; ++i) {
                now += 0.01;
                hub->set_time(now);
                imp_a.pump(now);

                std::array<uint8_t, 64> pkt{};
                write_u32_le(pkt.data(), i);
                STRATUM_EXPECT_TRUE(imp_a.send(dst, pkt).has_value());

                NetAddress src{};
                std::array<uint8_t, 128> rx{};
                while (true) {
                    auto r = b_lb->recv(src, rx);
                    if (!r.has_value() || *r < 4u) break;
                    out_seq.push_back(read_u32_le(rx.data()));
                }
            }
            for (int f = 0; f < 50; ++f) {
                now += 0.02;
                hub->set_time(now);
                imp_a.pump(now);
                NetAddress src{};
                std::array<uint8_t, 128> rx{};
                while (true) {
                    auto r = b_lb->recv(src, rx);
                    if (!r.has_value() || *r < 4u) break;
                    out_seq.push_back(read_u32_le(rx.data()));
                }
            }
            out_t = imp_a.telemetry();
        };

        std::vector<uint32_t> seq1, seq2;
        ImpairmentTelemetry t1{}, t2{};
        run_seeded_sequence(0xCAFE12345678ULL, seq1, t1);
        run_seeded_sequence(0xCAFE12345678ULL, seq2, t2);
        STRATUM_EXPECT_TRUE(seq1 == seq2);
        STRATUM_EXPECT_EQ(t1.packets_sent, 400ULL);
        STRATUM_EXPECT_EQ(t1.dropped_loss, t2.dropped_loss);
        STRATUM_EXPECT_EQ(t1.duplicated, t2.duplicated);
        STRATUM_EXPECT_EQ(t1.reordered, t2.reordered);
        STRATUM_EXPECT_TRUE(t1.dropped_loss > 15ULL);
        STRATUM_EXPECT_TRUE(t1.duplicated > 5ULL);
        STRATUM_EXPECT_TRUE(t1.reordered > 20ULL);
        STRATUM_EXPECT_TRUE(t1.p95_added_delay_ms >= t1.avg_added_delay_ms);
        STRATUM_EXPECT_TRUE(t1.avg_added_delay_ms >= t1.min_added_delay_ms);
        STRATUM_EXPECT_TRUE(t1.max_added_delay_ms >= t1.p95_added_delay_ms);

        // Verify actual out-of-order arrivals occurred!
        uint32_t inversions = 0u;
        for (size_t i = 1u; i < seq1.size(); ++i) {
            if (seq1[i] < seq1[i - 1u]) ++inversions;
        }
        STRATUM_EXPECT_TRUE(inversions > 10u);

        // 3. Verify Gilbert-Elliott burstiness (conditional burst drops), MTU guard, token-bucket BW cap, and blackout
        {
            auto udp_tx = std::make_unique<UdpTransport>();
            auto udp_rx = std::make_unique<UdpTransport>();
            STRATUM_EXPECT_TRUE(udp_tx->bind(NetAddress::loopback_v4(0u)).has_value());
            STRATUM_EXPECT_TRUE(udp_rx->bind(NetAddress::loopback_v4(0u)).has_value());
            const NetAddress dst = udp_rx->local_address();

            NetworkImpairmentProfile prof{};
            prof.base_latency_ms = 0.0;
            prof.mtu_bytes = 256u;
            prof.bandwidth_kbps = 64.0; // 8000 B/s
            prof.blackout_start_sec = 2.0;
            prof.blackout_duration_sec = 1.0;
            prof.seed = 0x7777ULL;

            ImpairedTransport imp_udp(std::move(udp_tx), prof, ImpairmentClockMode::Simulated);

            // Oversized > 256B -> dropped_mtu
            std::vector<uint8_t> big(300u, 0xABu);
            imp_udp.set_time(0.0);
            STRATUM_EXPECT_TRUE(imp_udp.send(dst, big).has_value());
            STRATUM_EXPECT_EQ(imp_udp.telemetry().dropped_mtu, 1ULL);

            // Burst 40 * 200B = 8000B at t=0.0 -> exceeds burst bucket -> dropped_bw > 0
            std::vector<uint8_t> med(200u, 0xCDu);
            for (int i = 0; i < 40; ++i) {
                STRATUM_EXPECT_TRUE(imp_udp.send(dst, med).has_value());
            }
            STRATUM_EXPECT_TRUE(imp_udp.telemetry().dropped_bw > 0ULL);

            // Inside blackout [2.0, 3.0) -> 100% dropped_blackout
            imp_udp.set_time(2.5);
            for (int i = 0; i < 10; ++i) {
                STRATUM_EXPECT_TRUE(imp_udp.send(dst, med).has_value());
            }
            STRATUM_EXPECT_EQ(imp_udp.telemetry().dropped_blackout, 10ULL);
            STRATUM_EXPECT_TRUE(imp_udp.telemetry().in_blackout);

            // After blackout t=3.5 -> delivers over real OS UDP socket!
            imp_udp.set_time(3.5);
            STRATUM_EXPECT_FALSE(imp_udp.telemetry().in_blackout);
            const uint64_t deliv_before = imp_udp.telemetry().packets_delivered;
            STRATUM_EXPECT_TRUE(imp_udp.send(dst, med).has_value());
            STRATUM_EXPECT_EQ(imp_udp.telemetry().packets_delivered, deliv_before + 1ULL);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// TEST 2: Deterministic Unit Verification of EVERY #938 Protocol & Recovery Fix
// ============================================================================
STRATUM_TEST(protocol_fixes_aoi_baseline_ack_reorder_inputs_smoothing_lagcomp_cleanup) {
    {
        // A. ReplicationServer AOI enter / hysteresis stay / exit ghost elimination / re-enter
        {
            auto [srv_tx, cli_tx] = LoopbackTransport::create_pair();
            auto hub = srv_tx->hub();
            ReplicationServer::Config scfg{};
            scfg.default_view_radius = 30.0f;
            scfg.aoi_exit_hysteresis = 0.10f; // Enter <= 30+10=40m, Exit > 44m
            ReplicationServer server(scfg);
            ReplicationClient client(0.0);

            ecs::World sw, cw;
            const ecs::Entity mover = spawn_rep_entity(sw, 501u, {10.0f, 0.0f, 0.0f}, 10.0f);
            STRATUM_EXPECT_TRUE(client.connect(srv_tx->local_address(), 0.0, *cli_tx, {0.0f, 0.0f, 0.0f}, 30.0f).has_value());

            for (int i = 0; i < 8; ++i) {
                hub->advance_time(0.05);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
                client.apply_to_world(hub->now_sec(), cw);
            }
            STRATUM_EXPECT_TRUE(client.is_connected());
            STRATUM_EXPECT_TRUE(client.latest_authoritative_state(501u) != nullptr);
            STRATUM_EXPECT_EQ(cw.alive_count(), 1u);

            // Move to 42m (between enter=40m and exit=44m): hysteresis MUST keep entity alive (no thrash!)
            sw.get<ecs::TransformComponent>(mover)->position = {42.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                hub->advance_time(0.05);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
                client.apply_to_world(hub->now_sec(), cw);
            }
            STRATUM_EXPECT_TRUE(client.latest_authoritative_state(501u) != nullptr);
            STRATUM_EXPECT_EQ(cw.alive_count(), 1u);

            // Move to 50m (> exit=44m): entity MUST be removed from client (0 frozen ghosts!)
            sw.get<ecs::TransformComponent>(mover)->position = {50.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                hub->advance_time(0.05);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
                client.apply_to_world(hub->now_sec(), cw);
            }
            STRATUM_EXPECT_TRUE(client.latest_authoritative_state(501u) == nullptr);
            STRATUM_EXPECT_EQ(cw.alive_count(), 0u);

            // Move back to 15m (<= enter=40m): entity MUST cleanly re-enter!
            sw.get<ecs::TransformComponent>(mover)->position = {15.0f, 0.0f, 0.0f};
            for (int i = 0; i < 4; ++i) {
                hub->advance_time(0.05);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
                client.apply_to_world(hub->now_sec(), cw);
            }
            STRATUM_EXPECT_TRUE(client.latest_authoritative_state(501u) != nullptr);
            STRATUM_EXPECT_EQ(cw.alive_count(), 1u);
        }

        // B. ReplicationClient: Accept does NOT wipe queued reliables; ACK recorded AFTER validation;
        //    missing delta baseline triggers explicit full resync without corrupting latest_auth_states_!
        {
            auto [srv_tx, cli_tx] = LoopbackTransport::create_pair();
            auto hub = srv_tx->hub();
            ReplicationServer server;
            ReplicationClient client(0.0);
            ecs::World sw;
            spawn_rep_entity(sw, 601u, {2.0f, 0.0f, 0.0f}, 100.0f);

            STRATUM_EXPECT_TRUE(client.connect(srv_tx->local_address(), 0.0, *cli_tx).has_value());
            // Enqueue a reliable message BEFORE Accept arrives: Accept must NOT wipe it!
            const std::array<uint8_t, 4> pre_msg{0xDE, 0xAD, 0xBE, 0xEF};
            STRATUM_EXPECT_TRUE(client.send_reliable(pre_msg, 0.0, *cli_tx).has_value());
            STRATUM_EXPECT_EQ(client.reliable_in_flight_count(), 2u); // Connect + Reliable

            hub->advance_time(0.02);
            server.tick(hub->now_sec(), sw, *srv_tx);
            client.poll(hub->now_sec(), *cli_tx);
            STRATUM_EXPECT_TRUE(client.is_connected());
            // Connect removed, pre_msg STILL queued/in-flight until server ACKs it (NOT wiped by Accept!)
            STRATUM_EXPECT_EQ(client.reliable_in_flight_count(), 1u);

            // Sync clean snapshot first
            for (int i = 0; i < 6; ++i) {
                hub->advance_time(0.05);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
            }
            const uint16_t ack_before = client.last_acked_packet_seq();
            const uint32_t tick_before = client.last_server_tick();

            // Inject a STALE snapshot with higher packet sequence -> MUST NOT advance ack_rx_!
            {
                std::array<uint8_t, SnapshotHeader::kWireSize> sh_buf{};
                SpanWriter swr(sh_buf);
                SnapshotHeader stale_sh{};
                stale_sh.server_tick = tick_before; // stale!
                stale_sh.baseline_tick = 0u;
                STRATUM_EXPECT_TRUE(write_snapshot_header(swr, stale_sh).has_value());

                PacketHeader ph{};
                ph.type = PacketType::Snapshot;
                ph.sequence = static_cast<uint16_t>(ack_before + 5u);
                std::vector<uint8_t> dg;
                STRATUM_EXPECT_TRUE(encode_packet(ph, sh_buf, dg).has_value());
                STRATUM_EXPECT_TRUE(srv_tx->send(cli_tx->local_address(), dg).has_value());
                hub->advance_time(0.01);
                client.poll(hub->now_sec(), *cli_tx);
                STRATUM_EXPECT_EQ(client.last_acked_packet_seq(), ack_before);
                STRATUM_EXPECT_EQ(client.stale_snapshots_dropped(), 1ULL);
            }

            // Inject a delta snapshot referencing a MISSING baseline_tick (9999) -> MUST NOT corrupt
            // latest_auth_states_, MUST NOT advance ack_rx_, and MUST request full resync!
            {
                std::array<uint8_t, SnapshotHeader::kWireSize + NetEntityState::kWireSize> buf{};
                SpanWriter swr(buf);
                SnapshotHeader miss_sh{};
                miss_sh.server_tick = tick_before + 50u;
                miss_sh.baseline_tick = 9999u; // Missing baseline!
                miss_sh.entity_count = 1u;
                STRATUM_EXPECT_TRUE(write_snapshot_header(swr, miss_sh).has_value());
                NetEntityState bogus{};
                bogus.net_id = 601u;
                bogus.position = {999.0f, 0.0f, 0.0f};
                STRATUM_EXPECT_TRUE(write_entity_state(swr, bogus).has_value());

                PacketHeader ph{};
                ph.type = PacketType::Snapshot;
                ph.sequence = static_cast<uint16_t>(ack_before + 9u);
                std::vector<uint8_t> dg;
                STRATUM_EXPECT_TRUE(encode_packet(ph, swr.written(), dg).has_value());
                STRATUM_EXPECT_TRUE(srv_tx->send(cli_tx->local_address(), dg).has_value());

                hub->advance_time(0.05);
                client.poll(hub->now_sec(), *cli_tx);
                STRATUM_EXPECT_EQ(client.baseline_misses(), 1ULL);
                STRATUM_EXPECT_TRUE(client.resync_requests_sent() >= 1ULL);
                STRATUM_EXPECT_EQ(client.last_acked_packet_seq(), ack_before);
                // Entity 601 MUST NOT be corrupted to x=999!
                STRATUM_EXPECT_NEAR(client.latest_authoritative_state(601u)->position.x, 2.0f, 1e-2);

                // Server processes resync request and sends full snapshot (baseline_tick == 0)!
                const uint64_t full_before = client.full_resyncs_received();
                for (int i = 0; i < 4; ++i) {
                    hub->advance_time(0.05);
                    server.tick(hub->now_sec(), sw, *srv_tx);
                    client.poll(hub->now_sec(), *cli_tx);
                }
                STRATUM_EXPECT_TRUE(server.resync_requests_handled() >= 1ULL);
                STRATUM_EXPECT_TRUE(client.full_resyncs_received() > full_before);
            }
        }

        // C. Redundant unacked inputs recover burst-dropped packets on ReplicationServer!
        {
            auto [srv_tx, cli_tx] = LoopbackTransport::create_pair();
            auto hub = srv_tx->hub();
            ReplicationServer server;
            ReplicationClient client(0.0);
            ecs::World sw;
            STRATUM_EXPECT_TRUE(client.connect(srv_tx->local_address(), 0.0, *cli_tx).has_value());
            for (int i = 0; i < 5; ++i) {
                hub->advance_time(0.02);
                server.tick(hub->now_sec(), sw, *srv_tx);
                client.poll(hub->now_sec(), *cli_tx);
            }
            STRATUM_EXPECT_TRUE(client.is_connected());

            // Drop 3 consecutive input packets (#1, #2, #3), then deliver #4!
            LoopbackConfig drop_all{};
            drop_all.drop_rate = 1.0f;
            hub->set_config(srv_tx->local_address(), drop_all);
            for (uint16_t s = 1u; s <= 3u; ++s) {
                ClientInputCmd cmd{};
                cmd.input_seq = s;
                cmd.move_x = static_cast<float>(s);
                STRATUM_EXPECT_TRUE(client.send_input(cmd, hub->now_sec(), *cli_tx).has_value());
            }
            hub->set_config(srv_tx->local_address(), LoopbackConfig{});
            ClientInputCmd cmd4{};
            cmd4.input_seq = 4u;
            cmd4.move_x = 4.0f;
            STRATUM_EXPECT_TRUE(client.send_input(cmd4, hub->now_sec(), *cli_tx).has_value());

            hub->advance_time(0.02);
            server.receive_packets(hub->now_sec(), *srv_tx);
            std::vector<ClientInputCmd> drained;
            server.drain_inputs(client.client_id(), drained);
            // All 4 inputs recovered in exact ascending sequence order!
            STRATUM_EXPECT_EQ(drained.size(), 4u);
            for (size_t i = 0; i < drained.size(); ++i) {
                STRATUM_EXPECT_EQ(drained[i].input_seq, static_cast<uint16_t>(i + 1u));
            }
        }

        // D. ScalableInterestManager: sticky force_full_resync until ACK, ring-overflow baseline reset,
        //    adaptive reorder window, AND DeltaSnapshotHeader removed_ids!
        {
            ScalableInterestConfig cfg{};
            cfg.server_tick_hz = 20.0f;
            cfg.near_hz = 20.0f;
            cfg.default_client_kbps = 256.0f;
            cfg.aoi_exit_hysteresis = 0.10f;
            ScalableInterestManager mgr(cfg);
            ScalableClientView cv{};
            cv.client_id = 1u;
            cv.view_position = {0.0f, 0.0f, 0.0f};
            cv.view_radius = 100.0f;
            cv.max_kbps = 256.0;
            cv.force_full_resync = true;
            mgr.upsert_client(cv);

            NetworkVector<ScalableEntityState> ents(2);
            ents[0].net_id = 11u; ents[0].position = {5.0f, 0.0f, 0.0f}; ents[0].interest_radius = 100.0f;
            ents[1].net_id = 12u; ents[1].position = {10.0f, 0.0f, 0.0f}; ents[1].interest_radius = 100.0f;
            mgr.rebuild_entities(ents);

            NetworkVector<EncodedClientSnapshot> out;
            (void)mgr.encode_snapshots(1u, 0.05, nullptr, out);
            STRATUM_EXPECT_TRUE(out[0].full_resync);
            // force_full_resync MUST stay armed BEFORE ACK!
            STRATUM_EXPECT_TRUE(mgr.client_needs_full_resync(1u));

            // Drop the resync packet -> force_full_resync stays armed and next tick retries full resync!
            mgr.notify_client_packet_delivery(1u, out[0].packet_seq, false);
            STRATUM_EXPECT_TRUE(mgr.client_needs_full_resync(1u));
            (void)mgr.encode_snapshots(2u, 0.05, nullptr, out);
            STRATUM_EXPECT_TRUE(out[0].full_resync);

            // ACK the retry -> NOW force_full_resync clears!
            mgr.notify_client_packet_delivery(1u, out[0].packet_seq, true);
            STRATUM_EXPECT_FALSE(mgr.client_needs_full_resync(1u));

            // Despawn entity 12 -> next snapshot emits removed_count == 1 with net_id 12!
            ents.pop_back();
            mgr.rebuild_entities(ents);
            (void)mgr.encode_snapshots(3u, 0.05, nullptr, out);
            STRATUM_EXPECT_EQ(out[0].removed_count, 1u);
            mgr.notify_client_packet_delivery(1u, out[0].packet_seq, true);

            // Adaptive reorder window: deliver seqs out of order (gap = 5) -> window adapts upward!
            uint16_t first_seq = 0;
            for (uint32_t tk = 4u; tk <= 12u; ++tk) {
                ents[0].position.x += 0.5f;
                mgr.rebuild_entities(ents);
                (void)mgr.encode_snapshots(tk, 0.05, nullptr, out);
                if (tk == 4u) first_seq = out[0].packet_seq;
            }
            // Client first ACKs seq (first_seq + 5), then on next ACK reports earlier (first_seq + 1) arrived late!
            uint32_t a1 = 0, l1 = 0;
            mgr.process_client_acks(1u, static_cast<uint16_t>(first_seq + 5u), 0b0011u, &a1, &l1);
            // Late arrival of first_seq + 2 (depth 3 behind highest_acked = first_seq+5)
            uint32_t a2 = 0, l2 = 0;
            mgr.process_client_acks(1u, static_cast<uint16_t>(first_seq + 6u), 0b00001111u, &a2, &l2);
            STRATUM_EXPECT_TRUE(mgr.client_reorder_window(1u) > 3);

            // Pending packet ring overflow (>64 unacked): must re-arm force_full_resync & reset baselines!
            for (uint32_t tk = 13u; tk <= 85u; ++tk) {
                ents[0].position.x += 0.5f;
                mgr.rebuild_entities(ents);
                (void)mgr.encode_snapshots(tk, 0.05, nullptr, out);
            }
            STRATUM_EXPECT_TRUE(mgr.client_needs_full_resync(1u));
        }

        // E. PredictionController visual error smoothing + snap threshold
        {
            PredictionController pred;
            pred.set_smoothing_config(PredictionSmoothingConfig{.decay_rate = 10.0f, .snap_threshold = 3.0f});
            PredictionState s{};
            ClientInputCmd c1{.input_seq = 1u, .move_x = 10.0f, .dt = 0.05f};
            s = PredictionController::default_step(s, c1);
            pred.record_input(1u, c1, s);

            // 0.5m error (< 3.0m snap threshold): smooths without jumping!
            const Vec3 vis_before = pred.smoothed_position();
            const ReconcileResult r1 = pred.reconcile(ServerSnapshot{
                .ack_input_seq = 1u,
                .auth_position = s.position + Vec3(0.5f, 0.0f, 0.0f),
                .auth_velocity = s.velocity
            });
            STRATUM_EXPECT_TRUE(r1.accepted && r1.mispredicted && !r1.snapped);
            STRATUM_EXPECT_NEAR(r1.visual_position.x, vis_before.x, 1e-4);
            STRATUM_EXPECT_NEAR(length(pred.visual_error_offset()), 0.5f, 1e-4);

            // Exponential decay over 0.3s reduces visual error smoothly toward 0
            for (int i = 0; i < 6; ++i) {
                pred.decay_visual_error(0.05f);
            }
            STRATUM_EXPECT_TRUE(length(pred.visual_error_offset()) < 0.05f);

            // 5.0m error (>= 3.0m snap threshold): snaps immediately!
            ClientInputCmd c2{.input_seq = 2u, .move_x = 10.0f, .dt = 0.05f};
            s = PredictionController::default_step(pred.latest_state(), c2);
            pred.record_input(2u, c2, s);
            const ReconcileResult r2 = pred.reconcile(ServerSnapshot{
                .ack_input_seq = 2u,
                .auth_position = s.position + Vec3(5.0f, 0.0f, 0.0f),
                .auth_velocity = s.velocity
            });
            STRATUM_EXPECT_TRUE(r2.accepted && r2.mispredicted && r2.snapped);
            STRATUM_EXPECT_NEAR(length(pred.visual_error_offset()), 0.0f, 1e-5);
        }

        // F. LagCompensationHistory rewind_and_raycast with interp_delay_sec
        {
            LagCompensationHistory lc(0.5);
            for (uint32_t tk = 1u; tk <= 40u; ++tk) {
                const double t = static_cast<double>(tk) * 0.05;
                lc.record_entity_pose(
                    77u, tk, t,
                    Float3{static_cast<float>(t * 10.0), 1.0f, 0.0f},
                    Quat::identity(), Float3{10.0f, 0.0f, 0.0f},
                    physics::ColliderShape::sphere(0.5f));
            }
            // At t=2.0, RTT=0.160s (half=0.080s) + interp_delay=0.050s => total rewind = 0.130s (t=1.87s, x=18.7)
            const LagCompRaycastResult hit = lc.rewind_and_raycast(
                Vec3(18.7f, 1.0f, -10.0f), Vec3(0.0f, 0.0f, 1.0f), 25.0f,
                2.0, 0.160, nullptr, 0u, physics::QueryFilter{}, 0.050);
            STRATUM_EXPECT_TRUE(hit.hit);
            STRATUM_EXPECT_EQ(hit.net_id, 77u);
            STRATUM_EXPECT_NEAR(hit.rewound_time_sec, 1.87, 1e-6);
            STRATUM_EXPECT_NEAR(hit.clamped_interp_delay_sec, 0.050, 1e-6);
            STRATUM_EXPECT_NEAR(hit.target_rewound_position.x, 18.7f, 1e-2);
        }

        // G. DedicatedServer stale input rejection + Disconnect & timeout entity cleanup across shards/physics/lag_comp
        {
            auto hub = std::make_shared<LoopbackHub>();
            DedicatedServerConfig cfg{};
            cfg.use_udp = false;
            cfg.shard_count = 2u;
            cfg.heartbeat_timeout_sec = 0.45;
            cfg.reconnect_grace_sec = 0.25;
            cfg.worker_threads = 1u;
            cfg.require_match_token = false;
            DedicatedServer srv;
            STRATUM_EXPECT_TRUE(srv.init(cfg, hub).has_value());

            auto c1_tx = hub->create_endpoint(NetAddress::loopback_v4(31001u));
            auto c2_tx = hub->create_endpoint(NetAddress::loopback_v4(31002u));
            DedicatedServerClient c1, c2;

            // Connect c1 (player 11) and c2 (player 12) via Connect packet
            auto send_connect = [&](ITransport& tx, uint32_t pid) {
                std::array<uint8_t, 4> pl{};
                SpanWriter w(pl);
                (void)w.write_u32_le(pid);
                PacketHeader ph{};
                ph.type = PacketType::Connect;
                ph.sequence = 1u;
                std::vector<uint8_t> dg;
                (void)encode_packet(ph, pl, dg);
                (void)tx.send(srv.server_address(), dg);
            };
            send_connect(*c1_tx, 11u);
            send_connect(*c2_tx, 12u);
            for (int i = 0; i < 4; ++i) {
                srv.tick(0.05);
                c1.poll(*c1_tx, srv.now_sec());
                c2.poll(*c2_tx, srv.now_sec());
            }
            STRATUM_EXPECT_EQ(srv.stats().active_clients, 2u);
            STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 2u);
            STRATUM_EXPECT_EQ(srv.physics_body_count(), 2u);
            STRATUM_EXPECT_EQ(srv.lag_comp().tracked_entity_count(), 2u);

            // Send input seq=10, then stale out-of-order input seq=5 -> server MUST drop seq=5!
            auto send_raw_input = [&](ITransport& tx, uint16_t iseq, float vx) {
                ClientInputCmd cmd{};
                cmd.input_seq = iseq;
                cmd.move_x = vx;
                std::array<uint8_t, 64> pl{};
                SpanWriter w(pl);
                (void)write_input_cmd(w, cmd);
                PacketHeader ph{};
                ph.type = PacketType::Input;
                ph.sequence = static_cast<uint16_t>(10u + iseq);
                std::vector<uint8_t> dg;
                (void)encode_packet(ph, w.written(), dg);
                (void)tx.send(srv.server_address(), dg);
            };
            send_raw_input(*c1_tx, 10u, 8.0f);
            srv.tick(0.05);
            send_raw_input(*c1_tx, 5u, -99.0f); // Stale!
            srv.tick(0.05);
            STRATUM_EXPECT_TRUE(srv.stats().stale_inputs_dropped >= 1ULL);

            // Explicit disconnect of c1 -> MUST immediately purge c1's entity from shards/physics/lag_comp!
            {
                std::array<uint8_t, 4> pl{};
                SpanWriter w(pl);
                (void)w.write_u32_le(c1.client_id());
                PacketHeader ph{};
                ph.type = PacketType::Disconnect;
                ph.sequence = 50u;
                std::vector<uint8_t> dg;
                (void)encode_packet(ph, pl, dg);
                (void)c1_tx->send(srv.server_address(), dg);
            }
            srv.tick(0.05);
            STRATUM_EXPECT_EQ(srv.stats().active_clients, 1u);
            STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 1u);
            STRATUM_EXPECT_EQ(srv.physics_body_count(), 1u);
            STRATUM_EXPECT_EQ(srv.lag_comp().tracked_entity_count(), 1u);

            // Let c2 go silent -> evicted after 0.45s, then entity reaped after 0.25s grace!
            for (int i = 0; i < 20; ++i) {
                srv.tick(0.05);
            }
            STRATUM_EXPECT_EQ(srv.stats().active_clients, 0u);
            STRATUM_EXPECT_EQ(srv.shards().total_authoritative_count(), 0u);
            STRATUM_EXPECT_EQ(srv.physics_body_count(), 0u);
            STRATUM_EXPECT_EQ(srv.lag_comp().tracked_entity_count(), 0u);
            STRATUM_EXPECT_TRUE(srv.stats().orphaned_entities_reclaimed >= 1ULL);
            srv.shutdown();
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// TEST 3: Real Multi-Process OS Loopback UDP under wifi, mobile_4g, and hostile
// ============================================================================
STRATUM_TEST(multiprocess_real_udp_wifi_mobile4g_and_hostile) {
    STRATUM_EXPECT_FALSE(g_self_exe_path.empty());
    if (g_self_exe_path.empty()) return;

    struct ProfileCase {
        const char* name;
        uint32_t srv_ms;
        uint32_t cli_ms;
        bool require_loss_and_reorder;
    };
    const std::array<ProfileCase, 3> cases = {{
        {"wifi", 1800u, 1500u, false},
        {"mobile_4g", 2000u, 1700u, true},
        {"hostile", 2600u, 2200u, true}
    }};

    for (const ProfileCase& pc : cases) {
        NvmeTmpDir work(pc.name);
        const fs::path port_file = work.path / "server.port";
        const fs::path srv_res_file = work.path / "server.res";

        ChildProcess server_proc;
        STRATUM_EXPECT_TRUE(server_proc.spawn(g_self_exe_path, {
            "--role=mp-server",
            "--scenario=stress",
            std::string("--profile=") + pc.name,
            "--duration-ms=" + std::to_string(pc.srv_ms),
            "--port-file=" + path_to_utf8(port_file),
            "--result-file=" + path_to_utf8(srv_res_file),
            "--seed=133701"
        }));

        STRATUM_EXPECT_TRUE(wait_for_file(port_file));
        const auto pkv = read_kv_file(port_file);
        const uint64_t srv_port = kv_u64(pkv, "port", 0ULL);
        const uint64_t session_id = kv_u64(pkv, "session_id", 0ULL);
        STRATUM_EXPECT_NE(srv_port, 0ULL);
        STRATUM_EXPECT_NE(session_id, 0ULL);

        constexpr uint32_t kNumClients = 3u;
        std::vector<ChildProcess> client_procs(kNumClients);
        std::vector<fs::path> cli_res_files;
        for (uint32_t i = 0u; i < kNumClients; ++i) {
            const fs::path rf = work.path / ("client_" + std::to_string(i) + ".res");
            cli_res_files.push_back(rf);
            STRATUM_EXPECT_TRUE(client_procs[i].spawn(g_self_exe_path, {
                "--role=mp-client",
                "--scenario=stress",
                std::string("--profile=") + pc.name,
                "--server-port=" + std::to_string(srv_port),
                "--session-id=" + std::to_string(session_id),
                "--player-id=" + std::to_string(700u + i),
                "--duration-ms=" + std::to_string(pc.cli_ms),
                "--result-file=" + path_to_utf8(rf),
                "--seed=" + std::to_string(90001u + i * 17u)
            }));
        }

        for (uint32_t i = 0u; i < kNumClients; ++i) {
            STRATUM_EXPECT_EQ(client_procs[i].wait(), 0);
        }
        STRATUM_EXPECT_EQ(server_proc.wait(), 0);

        const auto skv = read_kv_file(srv_res_file);
        STRATUM_EXPECT_EQ(kv_u64(skv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(skv, "dropped_ticks", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(skv, "peak_clients", 0ULL), kNumClients);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "lag_comp_hits", 0ULL) > 0ULL);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "packets_delivered", 0ULL) > 20ULL);
        STRATUM_EXPECT_TRUE(kv_f64(skv, "avg_delay_ms", 0.0) > 10.0);

        uint64_t total_loss = kv_u64(skv, "dropped_loss", 0ULL);
        uint64_t total_reorder = kv_u64(skv, "reordered", 0ULL);
        uint64_t total_dup = kv_u64(skv, "duplicated", 0ULL);
        uint32_t clients_saw_aoi_cycle = 0u;

        for (uint32_t i = 0u; i < kNumClients; ++i) {
            const auto ckv = read_kv_file(cli_res_files[i]);
            STRATUM_EXPECT_EQ(kv_u64(ckv, "live_bytes", 1ULL), 0ULL);
            STRATUM_EXPECT_EQ(kv_u64(ckv, "connected", 0ULL), 1ULL);
            STRATUM_EXPECT_EQ(kv_u64(ckv, "backward_tick_snaps", 1ULL), 0ULL);
            STRATUM_EXPECT_TRUE(kv_u64(ckv, "snapshots_rx", 0ULL) >= 3ULL);
            STRATUM_EXPECT_TRUE(kv_f64(ckv, "max_visual_jump", 99.0) < 2.0);
            total_loss += kv_u64(ckv, "dropped_loss", 0ULL);
            total_reorder += kv_u64(ckv, "reordered", 0ULL);
            total_dup += kv_u64(ckv, "duplicated", 0ULL);
            if (kv_u64(ckv, "saw_orbit_enter", 0ULL) == 1ULL &&
                kv_u64(ckv, "saw_orbit_exit", 0ULL) == 1ULL &&
                kv_u64(ckv, "saw_orbit_reenter", 0ULL) == 1ULL) {
                ++clients_saw_aoi_cycle;
            }
        }
        STRATUM_EXPECT_TRUE(clients_saw_aoi_cycle >= 1u);
        if (pc.require_loss_and_reorder) {
            STRATUM_EXPECT_TRUE(total_loss > 0ULL);
            STRATUM_EXPECT_TRUE(total_reorder > 0ULL);
        }
        if (std::string_view(pc.name) == "hostile") {
            STRATUM_EXPECT_TRUE(total_dup > 0ULL);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// TEST 4: Real Multi-Process OS Loopback UDP 2.5-3s Blackout -> Full Resync Recovery
// ============================================================================
STRATUM_TEST(multiprocess_real_udp_blackout_3s_full_resync_recovery) {
    STRATUM_EXPECT_FALSE(g_self_exe_path.empty());
    if (g_self_exe_path.empty()) return;

    // Part A: ReplicationServer + ReplicationClient across 2.6s blackout (52 ticks > 32-tick history)
    // Entity 20 despawns & Entity 30 spawns DURING blackout -> 0 ghosts & clean Entity 30 post-resync!
    {
        NvmeTmpDir work("blackout_rep");
        const fs::path port_file = work.path / "rep.port";
        const fs::path srv_res = work.path / "rep_srv.res";
        const fs::path cli_res = work.path / "rep_cli.res";

        ChildProcess srv_p;
        STRATUM_EXPECT_TRUE(srv_p.spawn(g_self_exe_path, {
            "--role=rep-blackout-server",
            "--duration-ms=4700",
            "--port-file=" + path_to_utf8(port_file),
            "--result-file=" + path_to_utf8(srv_res)
        }));
        STRATUM_EXPECT_TRUE(wait_for_file(port_file));
        const uint64_t srv_port = kv_u64(read_kv_file(port_file), "port", 0ULL);
        STRATUM_EXPECT_NE(srv_port, 0ULL);

        ChildProcess cli_p;
        STRATUM_EXPECT_TRUE(cli_p.spawn(g_self_exe_path, {
            "--role=rep-blackout-client",
            "--server-port=" + std::to_string(srv_port),
            "--duration-ms=4400",
            "--result-file=" + path_to_utf8(cli_res)
        }));

        STRATUM_EXPECT_EQ(cli_p.wait(), 0);
        STRATUM_EXPECT_EQ(srv_p.wait(), 0);

        const auto skv = read_kv_file(srv_res);
        const auto ckv = read_kv_file(cli_res);
        STRATUM_EXPECT_EQ(kv_u64(skv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "dropped_blackout", 0ULL) >= 20ULL);
        STRATUM_EXPECT_TRUE(kv_u64(ckv, "dropped_blackout", 0ULL) >= 20ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "saw_20_pre", 0ULL), 1ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "has_10_post", 0ULL), 1ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "ghost_20_post", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "world_has_20_post", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "has_30_post", 0ULL), 1ULL);
        STRATUM_EXPECT_EQ(kv_u64(ckv, "world_has_30_post", 0ULL), 1ULL);
        STRATUM_EXPECT_TRUE(kv_u64(ckv, "full_resyncs", 0ULL) >= 2ULL); // Initial + post-blackout resync!
    }

    // Part B: DedicatedServer + 2 OS clients across 2.5s blackout -> eviction + automatic reconnect full resync!
    {
        NvmeTmpDir work("blackout_ds");
        const fs::path port_file = work.path / "ds.port";
        const fs::path srv_res = work.path / "ds_srv.res";
        const fs::path c0_res = work.path / "ds_c0.res";
        const fs::path c1_res = work.path / "ds_c1.res";

        ChildProcess srv_p;
        STRATUM_EXPECT_TRUE(srv_p.spawn(g_self_exe_path, {
            "--role=mp-server",
            "--scenario=blackout_ds",
            "--profile=blackout_3s",
            "--duration-ms=4900",
            "--port-file=" + path_to_utf8(port_file),
            "--result-file=" + path_to_utf8(srv_res)
        }));
        STRATUM_EXPECT_TRUE(wait_for_file(port_file));
        const auto pkv = read_kv_file(port_file);
        const uint64_t srv_port = kv_u64(pkv, "port", 0ULL);
        const uint64_t session_id = kv_u64(pkv, "session_id", 0ULL);

        ChildProcess c0_p, c1_p;
        STRATUM_EXPECT_TRUE(c0_p.spawn(g_self_exe_path, {
            "--role=mp-client",
            "--scenario=blackout_ds",
            "--profile=blackout_3s",
            "--server-port=" + std::to_string(srv_port),
            "--session-id=" + std::to_string(session_id),
            "--player-id=801",
            "--duration-ms=4600",
            "--result-file=" + path_to_utf8(c0_res)
        }));
        STRATUM_EXPECT_TRUE(c1_p.spawn(g_self_exe_path, {
            "--role=mp-client",
            "--scenario=blackout_ds",
            "--profile=blackout_3s",
            "--server-port=" + std::to_string(srv_port),
            "--session-id=" + std::to_string(session_id),
            "--player-id=802",
            "--duration-ms=4600",
            "--result-file=" + path_to_utf8(c1_res)
        }));

        STRATUM_EXPECT_EQ(c0_p.wait(), 0);
        STRATUM_EXPECT_EQ(c1_p.wait(), 0);
        STRATUM_EXPECT_EQ(srv_p.wait(), 0);

        const auto skv = read_kv_file(srv_res);
        const auto c0kv = read_kv_file(c0_res);
        const auto c1kv = read_kv_file(c1_res);
        STRATUM_EXPECT_EQ(kv_u64(skv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(c0kv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(c1kv, "live_bytes", 1ULL), 0ULL);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "dropped_blackout", 0ULL) >= 20ULL);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "heartbeat_evictions", 0ULL) >= 2ULL);
        STRATUM_EXPECT_TRUE(kv_u64(skv, "reconnect_resyncs", 0ULL) >= 2ULL);
        STRATUM_EXPECT_EQ(kv_u64(c0kv, "recovered_post_blackout", 0ULL), 1ULL);
        STRATUM_EXPECT_EQ(kv_u64(c1kv, "recovered_post_blackout", 0ULL), 1ULL);
        STRATUM_EXPECT_EQ(kv_u64(c0kv, "backward_tick_snaps", 1ULL), 0ULL);
        STRATUM_EXPECT_EQ(kv_u64(c1kv, "backward_tick_snaps", 1ULL), 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// TEST 5: Real Multi-Process Disconnect + Timeout Eviction + Zero Entity Leaks
// ============================================================================
STRATUM_TEST(multiprocess_real_udp_disconnect_timeout_cleanup_zero_ghosts) {
    STRATUM_EXPECT_FALSE(g_self_exe_path.empty());
    if (g_self_exe_path.empty()) return;

    NvmeTmpDir work("cleanup");
    const fs::path port_file = work.path / "cln.port";
    const fs::path srv_res = work.path / "cln_srv.res";
    const fs::path c1_res = work.path / "cln_c1.res";
    const fs::path c2_res = work.path / "cln_c2.res";
    const fs::path c3_res = work.path / "cln_c3.res";

    ChildProcess srv_p;
    STRATUM_EXPECT_TRUE(srv_p.spawn(g_self_exe_path, {
        "--role=mp-server",
        "--scenario=cleanup",
        "--profile=wifi",
        "--duration-ms=2800",
        "--port-file=" + path_to_utf8(port_file),
        "--result-file=" + path_to_utf8(srv_res)
    }));
    STRATUM_EXPECT_TRUE(wait_for_file(port_file));
    const auto pkv = read_kv_file(port_file);
    const uint64_t srv_port = kv_u64(pkv, "port", 0ULL);
    const uint64_t session_id = kv_u64(pkv, "session_id", 0ULL);

    // Client 1: explicit Disconnect at 600ms
    ChildProcess c1_p;
    STRATUM_EXPECT_TRUE(c1_p.spawn(g_self_exe_path, {
        "--role=mp-client",
        "--scenario=cleanup",
        "--profile=wifi",
        "--server-port=" + std::to_string(srv_port),
        "--session-id=" + std::to_string(session_id),
        "--player-id=901",
        "--duration-ms=2000",
        "--disconnect-at-ms=600",
        "--result-file=" + path_to_utf8(c1_res)
    }));

    // Client 2: hard silence at 700ms -> evicted after 500ms + reaped after 400ms grace
    ChildProcess c2_p;
    STRATUM_EXPECT_TRUE(c2_p.spawn(g_self_exe_path, {
        "--role=mp-client",
        "--scenario=cleanup",
        "--profile=wifi",
        "--server-port=" + std::to_string(srv_port),
        "--session-id=" + std::to_string(session_id),
        "--player-id=902",
        "--duration-ms=2000",
        "--silent-at-ms=700",
        "--result-file=" + path_to_utf8(c2_res)
    }));

    // Client 3: observer stays until 2200ms (sees c1 & c2 removed!), then disconnects cleanly before server finishes!
    ChildProcess c3_p;
    STRATUM_EXPECT_TRUE(c3_p.spawn(g_self_exe_path, {
        "--role=mp-client",
        "--scenario=cleanup",
        "--profile=wifi",
        "--server-port=" + std::to_string(srv_port),
        "--session-id=" + std::to_string(session_id),
        "--player-id=903",
        "--duration-ms=2200",
        "--result-file=" + path_to_utf8(c3_res)
    }));

    STRATUM_EXPECT_EQ(c1_p.wait(), 0);
    STRATUM_EXPECT_EQ(c2_p.wait(), 0);
    STRATUM_EXPECT_EQ(c3_p.wait(), 0);
    STRATUM_EXPECT_EQ(srv_p.wait(), 0);

    const auto skv = read_kv_file(srv_res);
    const auto c3kv = read_kv_file(c3_res);
    STRATUM_EXPECT_EQ(kv_u64(skv, "live_bytes", 1ULL), 0ULL);
    STRATUM_EXPECT_EQ(kv_u64(c3kv, "live_bytes", 1ULL), 0ULL);
    STRATUM_EXPECT_EQ(kv_u64(skv, "peak_clients", 0ULL), 3ULL);
    STRATUM_EXPECT_TRUE(kv_u64(skv, "heartbeat_evictions", 0ULL) >= 1ULL);
    STRATUM_EXPECT_TRUE(kv_u64(skv, "orphaned_reclaimed", 0ULL) >= 1ULL);
    // Observer Client 3 saw c1 & c2 removed via DeltaSnapshotHeader::removed_ids, leaving only itself (<=1 entity)!
    STRATUM_EXPECT_TRUE(kv_u64(c3kv, "entities_removed", 0ULL) >= 1ULL);
    STRATUM_EXPECT_TRUE(kv_u64(c3kv, "final_known_entities", 99ULL) <= 1ULL);
    // Server ends with ZERO active clients and ZERO leaked entities in shards / physics / lag_comp!
    STRATUM_EXPECT_EQ(kv_u64(skv, "active_clients", 99ULL), 0ULL);
    STRATUM_EXPECT_EQ(kv_u64(skv, "final_shard_auth", 99ULL), 0ULL);
    STRATUM_EXPECT_EQ(kv_u64(skv, "final_phys_bodies", 99ULL), 0ULL);
    STRATUM_EXPECT_EQ(kv_u64(skv, "final_lag_tracks", 99ULL), 0ULL);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// TEST 6: Adversarial Regressions (Quiet-World Dropped Removal Retry, NaN/Inf
//         Wire Payloads, ImpairedTransport Clamp/Clock/Blackout-Drain/Teardown,
//         PredictionController NaN/+Inf Smoothing)
// ============================================================================
STRATUM_TEST(regression_adversarial_edge_cases_and_bounds) {
    {
        const double d_nan = std::numeric_limits<double>::quiet_NaN();
        const double d_inf = std::numeric_limits<double>::infinity();
        const float f_nan = std::numeric_limits<float>::quiet_NaN();
        const float f_inf = std::numeric_limits<float>::infinity();

        // 1. Quiet-world dropped removal packet MUST retry automatically and eliminate ghost entity 7777!
        {
            auto hub = std::make_shared<LoopbackHub>();
            DedicatedServerConfig cfg{};
            cfg.use_udp = false;
            cfg.shard_count = 1u;
            cfg.heartbeat_timeout_sec = 10.0;
            cfg.worker_threads = 1u;
            cfg.require_match_token = true;
            cfg.token_secret = "quiet-world-removal-secret";
            DedicatedServer srv;
            STRATUM_EXPECT_TRUE(srv.init(cfg, hub).has_value());

            auto cli_tx = hub->create_endpoint(NetAddress::loopback_v4(32001u));
            DedicatedServerClient client;

            // Spawn static ambient entity 7777 & connect properly with MatchToken so heartbeats/ACKs flow!
            STRATUM_EXPECT_TRUE(srv.spawn_world_entity(7777u, {4.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.75f, 0u).has_value());
            MatchToken tok{};
            tok.session_id = srv.session_id();
            tok.issued_at_ms = 1000ULL;
            tok.expires_at_ms = 600000ULL;
            tok.player_id = 55u;
            tok.shard_id = 0u;
            tok.skill_rating = 1200u;
            tok.region = cfg.region;
            MatchTokenSigner signer(cfg.token_secret);
            signer.sign(tok);
            STRATUM_EXPECT_TRUE(client.connect_with_token(tok, srv.server_address(), *cli_tx, 0.0).has_value());

            for (int i = 0; i < 8; ++i) {
                srv.tick(0.05);
                client.poll(*cli_tx, srv.now_sec());
                if (client.is_connected()) {
                    (void)client.send_heartbeat(*cli_tx, srv.now_sec());
                }
            }
            STRATUM_EXPECT_TRUE(client.is_connected());
            STRATUM_EXPECT_TRUE(client.heartbeats_acked() >= 1ULL);
            STRATUM_EXPECT_FALSE(srv.interest().client_needs_full_resync(client.client_id()));
            STRATUM_EXPECT_TRUE(client.find_entity(7777u) != nullptr);

            // Drop the removal packet for entity 7777 (100% drop on client inbox for 1 tick)
            LoopbackConfig drop_all{};
            drop_all.drop_rate = 1.0f;
            hub->set_config(cli_tx->local_address(), drop_all);
            STRATUM_EXPECT_TRUE(srv.shards().remove_entity(7777u));
            srv.lag_comp().remove_entity(7777u);
            srv.tick(0.05); // Removal delta emitted AND dropped!

            // Restore clean link in a completely quiet world (zero entity movement, only heartbeats)
            hub->set_config(cli_tx->local_address(), LoopbackConfig{});
            for (int i = 0; i < 20; ++i) {
                srv.tick(0.05);
                client.poll(*cli_tx, srv.now_sec());
                (void)client.send_heartbeat(*cli_tx, srv.now_sec());
            }
            // Retry timeout MUST have re-emitted removal delta & purged ghost 7777!
            STRATUM_EXPECT_TRUE(client.find_entity(7777u) == nullptr);
            STRATUM_EXPECT_TRUE(client.entities_removed() >= 1ULL);
            srv.shutdown();
        }

        // 2. Corrupt / 0xFFFF / truncated / NaN / +Inf wire payloads rejected cleanly (0 OOB, 0 NaN state)!
        {
            auto hub = std::make_shared<LoopbackHub>();
            DedicatedServerConfig cfg{};
            cfg.use_udp = false;
            cfg.shard_count = 1u;
            cfg.heartbeat_timeout_sec = 10.0;
            cfg.worker_threads = 1u;
            cfg.require_match_token = false;
            DedicatedServer srv;
            STRATUM_EXPECT_TRUE(srv.init(cfg, hub).has_value());
            auto cli_tx = hub->create_endpoint(NetAddress::loopback_v4(32002u));
            DedicatedServerClient client;

            // Connect client (player 77)
            {
                std::array<uint8_t, 4> pl{};
                SpanWriter w(pl);
                (void)w.write_u32_le(77u);
                PacketHeader ph{};
                ph.type = PacketType::Connect;
                ph.sequence = 1u;
                std::vector<uint8_t> dg;
                (void)encode_packet(ph, pl, dg);
                (void)cli_tx->send(srv.server_address(), dg);
            }
            for (int i = 0; i < 5; ++i) {
                srv.tick(0.05);
                client.poll(*cli_tx, srv.now_sec());
            }
            STRATUM_EXPECT_TRUE(client.is_connected());

            // Send PacketType::Input with move_x=NaN, move_y=+Inf -> MUST be rejected by read_input_cmd()!
            {
                ClientInputCmd bad_cmd{};
                bad_cmd.input_seq = 1u;
                bad_cmd.move_x = f_nan;
                bad_cmd.move_y = f_inf;
                bad_cmd.move_z = 0.0f;
                bad_cmd.dt = 0.05f;
                std::array<uint8_t, 64> pl{};
                SpanWriter w(pl);
                STRATUM_EXPECT_TRUE(write_input_cmd(w, bad_cmd).has_value());
                ByteReader check_br(w.written());
                ClientInputCmd parsed{};
                STRATUM_EXPECT_FALSE(read_input_cmd(check_br, parsed).has_value());

                PacketHeader ph{};
                ph.type = PacketType::Input;
                ph.sequence = 2u;
                std::vector<uint8_t> dg;
                STRATUM_EXPECT_TRUE(encode_packet(ph, w.written(), dg).has_value());
                STRATUM_EXPECT_TRUE(cli_tx->send(srv.server_address(), dg).has_value());
                srv.tick(0.05);

                NetworkVector<ScalableEntityState> ents;
                srv.shards().collect_all_entities(ents);
                STRATUM_EXPECT_EQ(ents.size(), 1u);
                STRATUM_EXPECT_TRUE(std::isfinite(ents[0].position.x) && std::isfinite(ents[0].position.y));
                STRATUM_EXPECT_TRUE(std::isfinite(ents[0].velocity.x) && std::isfinite(ents[0].velocity.y));
            }

            // Inject forged DeltaSnapshotHeader with removed_count=0xFFFF & truncated payload into client!
            const uint32_t tick_before = client.last_server_tick();
            const uint64_t net_bytes_before = MemoryTracker::stats(MemoryTag::Network).current_bytes;
            {
                std::array<uint8_t, DeltaSnapshotHeader::kWireSize> hdr_buf{};
                SpanWriter w(hdr_buf);
                DeltaSnapshotHeader bad_dsh{};
                bad_dsh.server_tick = tick_before + 10u;
                bad_dsh.entity_count = 0u;
                bad_dsh.removed_count = 0xFFFFu; // Forged count with 0 trailing bytes!
                STRATUM_EXPECT_TRUE(write_delta_snapshot_header(w, bad_dsh).has_value());

                PacketHeader ph{};
                ph.type = PacketType::Snapshot;
                ph.sequence = 99u;
                std::vector<uint8_t> dg;
                STRATUM_EXPECT_TRUE(encode_packet(ph, w.written(), dg).has_value());
                // Inject directly into client's inbox from server address
                auto spoof_tx = hub->create_endpoint(NetAddress::loopback_v4(32099u));
                STRATUM_EXPECT_TRUE(spoof_tx->send(cli_tx->local_address(), dg).has_value());
                client.poll(*cli_tx, srv.now_sec());

                STRATUM_EXPECT_EQ(client.last_server_tick(), tick_before);
                STRATUM_EXPECT_TRUE(MemoryTracker::stats(MemoryTag::Network).current_bytes <= net_bytes_before + 16384ULL);

                // Also inject Heartbeat with NaN client_time_sec -> measured_rtt_sec stays finite!
                std::array<uint8_t, HeartbeatPayload::kWireSize> hb_buf{};
                SpanWriter hbw(hb_buf);
                HeartbeatPayload bad_hb{};
                bad_hb.client_time_sec = d_nan;
                bad_hb.server_time_sec = d_inf;
                bad_hb.is_reply = 1u;
                STRATUM_EXPECT_TRUE(write_heartbeat(hbw, bad_hb).has_value());
                PacketHeader hph{};
                hph.type = PacketType::Heartbeat;
                hph.sequence = 100u;
                std::vector<uint8_t> hdg;
                STRATUM_EXPECT_TRUE(encode_packet(hph, hbw.written(), hdg).has_value());
                STRATUM_EXPECT_TRUE(spoof_tx->send(cli_tx->local_address(), hdg).has_value());
                client.poll(*cli_tx, srv.now_sec());
                STRATUM_EXPECT_TRUE(std::isfinite(client.measured_rtt_sec()));
            }
            srv.shutdown();
        }

        // 3. ImpairedTransport: negative base_latency + Gaussian clamp, NaN/Inf sanitization,
        //    WallClock->advance_time monotonicity, blackout recv() full drain, and queued teardown == 0 leaks!
        {
            // Negative base_latency + Gaussian jitter + NaN/Inf profile fields
            NetworkImpairmentProfile ugly{};
            ugly.base_latency_ms = -50.0;
            ugly.jitter_ms = 10.0;
            ugly.max_jitter_ms = 20.0;
            ugly.jitter_model = JitterModel::Gaussian;
            ugly.p_g2b = d_nan;
            ugly.loss_good = d_inf;
            ugly.loss_bad = d_nan;
            ugly.pareto_alpha = d_nan;
            ugly.reorder_delay_ms = d_inf;
            ugly.bandwidth_kbps = d_nan;
            STRATUM_EXPECT_TRUE(std::isfinite(ugly.expected_loss_rate()));

            NetworkImpairmentProfile burst_nan{};
            burst_nan.set_burst_loss(d_nan, d_nan);
            STRATUM_EXPECT_TRUE(std::isfinite(burst_nan.expected_loss_rate()));
            STRATUM_EXPECT_NEAR(burst_nan.expected_loss_rate(), 0.0, 1e-9);

            auto [a_lb, b_lb] = LoopbackTransport::create_pair();
            const NetAddress dst = b_lb->local_address();
            ImpairedTransport imp_a(std::move(a_lb), ugly, ImpairmentClockMode::Simulated);
            imp_a.set_time(d_nan); // Ignored cleanly
            imp_a.pump(d_nan);     // Ignored cleanly
            std::array<uint8_t, 32> pkt{1, 2, 3, 4};
            for (int i = 0; i < 16; ++i) {
                STRATUM_EXPECT_TRUE(imp_a.send(dst, pkt).has_value());
            }
            const ImpairmentTelemetry tm = imp_a.telemetry();
            STRATUM_EXPECT_TRUE(std::isfinite(tm.min_added_delay_ms));
            STRATUM_EXPECT_TRUE(std::isfinite(tm.avg_added_delay_ms));
            STRATUM_EXPECT_TRUE(std::isfinite(tm.max_added_delay_ms));
            STRATUM_EXPECT_TRUE(std::isfinite(tm.p95_added_delay_ms));

            // WallClock -> advance_time(0.01) MUST NOT jump backwards!
            auto [w_a, w_b] = LoopbackTransport::create_pair();
            ImpairedTransport wall_imp(std::move(w_a), NetworkImpairmentProfile{}, ImpairmentClockMode::WallClock);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const double before_adv = wall_imp.now_sec();
            wall_imp.advance_time(0.01);
            const double after_adv = wall_imp.now_sec();
            STRATUM_EXPECT_TRUE(after_adv >= before_adv + 0.009);

            // Blackout recv() drain when impair_inbound == false: 5 packets buffered during blackout MUST NOT leak post-blackout!
            auto [blk_tx, blk_rx_lb] = LoopbackTransport::create_pair();
            NetworkImpairmentProfile blk_prof{};
            blk_prof.impair_outbound = true;
            blk_prof.impair_inbound = false;
            blk_prof.blackout_start_sec = 1.0;
            blk_prof.blackout_duration_sec = 2.0;
            ImpairedTransport blk_rx(std::move(blk_rx_lb), blk_prof, ImpairmentClockMode::Simulated);
            blk_rx.set_time(1.5); // Inside blackout [1.0, 3.0)
            for (int i = 0; i < 5; ++i) {
                STRATUM_EXPECT_TRUE(blk_tx->send(blk_rx.local_address(), pkt).has_value());
            }
            NetAddress src{};
            std::array<uint8_t, 64> rx_buf{};
            auto r_during = blk_rx.recv(src, rx_buf);
            STRATUM_EXPECT_TRUE(r_during.has_value() && *r_during == 0u);
            STRATUM_EXPECT_EQ(blk_rx.telemetry().dropped_blackout, 5ULL);

            // After blackout ends at t=3.5, ZERO blackout packets may leak out!
            blk_rx.set_time(3.5);
            auto r_after = blk_rx.recv(src, rx_buf);
            STRATUM_EXPECT_TRUE(r_after.has_value() && *r_after == 0u);

            // Destruction with packets still queued in outbound_ MUST release all tracked memory!
            {
                auto [q_a, q_b] = LoopbackTransport::create_pair();
                NetworkImpairmentProfile delay_prof{};
                delay_prof.base_latency_ms = 500.0;
                ImpairedTransport q_imp(std::move(q_a), delay_prof, ImpairmentClockMode::Simulated);
                q_imp.set_time(0.0);
                for (int i = 0; i < 8; ++i) {
                    STRATUM_EXPECT_TRUE(q_imp.send(q_b->local_address(), pkt).has_value());
                }
                STRATUM_EXPECT_EQ(q_imp.telemetry().queued_outbound, 8ULL);
            }
        }

        // 4. PredictionController NaN / dt=0 / +Inf smoothing resilience
        {
            PredictionController pred;
            pred.set_smoothing_config(PredictionSmoothingConfig{.decay_rate = f_nan, .snap_threshold = -5.0f});
            STRATUM_EXPECT_TRUE(std::isfinite(pred.smoothing_config().decay_rate));
            STRATUM_EXPECT_TRUE(std::isfinite(pred.smoothing_config().snap_threshold));

            pred.set_smoothing_config(PredictionSmoothingConfig{.decay_rate = 0.0f, .snap_threshold = 3.0f});
            PredictionState s{};
            ClientInputCmd c1{.input_seq = 1u, .move_x = 10.0f, .dt = 0.05f};
            s = PredictionController::default_step(s, c1);
            pred.record_input(1u, c1, s);

            // Non-finite auth snapshot MUST be rejected without poisoning state or offset
            const ReconcileResult bad_rec = pred.reconcile(ServerSnapshot{
                .ack_input_seq = 1u,
                .auth_position = Vec3(f_nan, 0.0f, 0.0f),
                .auth_velocity = Vec3(f_inf, 0.0f, 0.0f)
            });
            STRATUM_EXPECT_FALSE(bad_rec.accepted);
            STRATUM_EXPECT_TRUE(std::isfinite(pred.latest_state().position.x));

            // Valid 0.5m misprediction creates finite visual offset
            const ReconcileResult ok_rec = pred.reconcile(ServerSnapshot{
                .ack_input_seq = 1u,
                .auth_position = s.position + Vec3(0.5f, 0.0f, 0.0f),
                .auth_velocity = s.velocity
            });
            STRATUM_EXPECT_TRUE(ok_rec.accepted && ok_rec.mispredicted && !ok_rec.snapped);

            // dt=0, dt=NaN, dt=+Inf with decay_rate=0.0f MUST NEVER produce NaN!
            pred.decay_visual_error(0.0f);
            pred.decay_visual_error(f_nan);
            pred.decay_visual_error(f_inf);
            const Vec3 off = pred.visual_error_offset();
            STRATUM_EXPECT_TRUE(std::isfinite(off.x) && std::isfinite(off.y) && std::isfinite(off.z));
            STRATUM_EXPECT_NEAR(length(off), 0.5f, 1e-4);
        }
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main(int argc, char** argv) {
    g_self_exe_path = core::os_executable_path();
    if (g_self_exe_path.empty() && argc > 0 && argv[0] != nullptr) {
        std::error_code ec;
        g_self_exe_path = fs::weakly_canonical(fs::path(argv[0]), ec);
    }

    // Parse optional --role=... worker invocation for multi-process OS UDP testing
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
        if (it->second == "mp-server") return run_worker_dedicated_server(opts);
        if (it->second == "mp-client") return run_worker_dedicated_client(opts);
        if (it->second == "rep-blackout-server") return run_worker_rep_blackout_server(opts);
        if (it->second == "rep-blackout-client") return run_worker_rep_blackout_client(opts);
        std::fprintf(stderr, "Unknown --role: %s\n", it->second.c_str());
        return 2;
    }

    const int rc = stratum::run_all_tests();
    if (MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_multiplayer_impairment: %llu bytes live\n",
                     static_cast<unsigned long long>(MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
