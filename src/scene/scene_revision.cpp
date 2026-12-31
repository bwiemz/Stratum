#include "stratum/scene/scene_revision.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifdef DeleteFile
        #undef DeleteFile
    #endif
#else
    #include <fcntl.h>
    #include <signal.h>
    #include <sys/file.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <unistd.h>
#endif

namespace stratum::scene {

namespace detail {

// Portable, TSan-clean per-path in-process timed lock built on std::mutex +
// std::condition_variable + boolean locked state. Avoids std::timed_mutex::try_lock_until,
// which lowers to pthread_mutex_clocklock (unintercepted by GCC libtsan and broken under
// Clang + libstdc++ 14).
struct SceneInprocLockState {
    std::mutex mutex;
    std::condition_variable cv;
    bool locked = false;

    [[nodiscard]] bool try_lock_until(std::chrono::steady_clock::time_point deadline,
                                      uint32_t timeout_ms) {
        std::unique_lock<std::mutex> lk(mutex);
        if (!locked) {
            locked = true;
            return true;
        }
        if (timeout_ms == 0u) {
            return false;
        }
        if (!cv.wait_until(lk, deadline, [this]() noexcept { return !locked; })) {
            return false;
        }
        locked = true;
        return true;
    }

    void unlock() noexcept {
        {
            std::lock_guard<std::mutex> lk(mutex);
            locked = false;
        }
        cv.notify_one();
    }
};

} // namespace detail

namespace {

// ============================================================================
// Per-Path In-Process Timed Lock Registry (Zero Hash-Stripe Collisions)
// ============================================================================

std::string canonical_lock_key(const std::filesystem::path& path) {
    std::error_code ec;
    const std::filesystem::path norm = std::filesystem::weakly_canonical(path, ec);
    if (!ec && !norm.empty()) {
        return norm.generic_string();
    }
    const std::filesystem::path abs_p = std::filesystem::absolute(path, ec);
    if (!ec && !abs_p.empty()) {
        return abs_p.lexically_normal().generic_string();
    }
    return path.lexically_normal().generic_string();
}

struct InprocLockRegistry {
    std::mutex guard;
    std::unordered_map<std::string, std::weak_ptr<detail::SceneInprocLockState>> table;

    std::shared_ptr<detail::SceneInprocLockState> get_or_create(const std::string& key) {
        std::lock_guard<std::mutex> lk(guard);
        auto it = table.find(key);
        if (it != table.end()) {
            if (auto existing = it->second.lock()) {
                return existing;
            }
        }
        auto created = std::make_shared<detail::SceneInprocLockState>();
        table[key] = created;
        if (table.size() > 128u) {
            std::erase_if(table, [](const auto& kv) { return kv.second.expired(); });
        }
        return created;
    }

    void prune_if_expired(const std::string& key) noexcept {
        try {
            std::lock_guard<std::mutex> lk(guard);
            auto it = table.find(key);
            if (it != table.end() && it->second.expired()) {
                table.erase(it);
            }
        } catch (...) {
        }
    }
};

InprocLockRegistry& inproc_lock_registry() {
    static InprocLockRegistry reg;
    return reg;
}

class ScopedInprocLock {
public:
    ScopedInprocLock(std::shared_ptr<detail::SceneInprocLockState> state, std::string key) noexcept
        : state_(std::move(state)), key_(std::move(key)) {}

    ~ScopedInprocLock() noexcept { release(); }

    ScopedInprocLock(const ScopedInprocLock&) = delete;
    ScopedInprocLock& operator=(const ScopedInprocLock&) = delete;

    [[nodiscard]] bool try_lock_until(std::chrono::steady_clock::time_point deadline,
                                      uint32_t timeout_ms) {
        if (!state_) {
            return false;
        }
        if (state_->try_lock_until(deadline, timeout_ms)) {
            owns_ = true;
            return true;
        }
        return false;
    }

    void release() noexcept {
        if (owns_ && state_) {
            state_->unlock();
            owns_ = false;
        }
        state_.reset();
        if (!key_.empty()) {
            inproc_lock_registry().prune_if_expired(key_);
            key_.clear();
        }
    }

    [[nodiscard]] std::shared_ptr<detail::SceneInprocLockState> detach() noexcept {
        owns_ = false;
        key_.clear();
        return std::move(state_);
    }

private:
    std::shared_ptr<detail::SceneInprocLockState> state_;
    std::string key_;
    bool owns_ = false;
};

int64_t unix_epoch_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

std::string generate_owner_token(uint64_t pid, uint64_t seq) {
    uint64_t entropy = 0u;
    try {
        std::random_device rd;
        entropy = (static_cast<uint64_t>(rd()) << 32u) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        entropy = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    }
    const uint64_t mix = fnv1a_64(std::format("{}:{}:{}", pid, seq, entropy));
    return std::format("{:x}-{:x}-{:016x}", pid, seq, mix);
}

bool is_process_definitely_dead(uint64_t pid) noexcept {
    if (pid == 0u || pid == core::os_pid()) {
        return false;
    }
#if defined(_WIN32)
    if (pid > static_cast<uint64_t>(std::numeric_limits<DWORD>::max())) {
        return true;
    }
    HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        const DWORD err = ::GetLastError();
        return err == ERROR_INVALID_PARAMETER;
    }
    DWORD exit_code = 0;
    const BOOL ok = ::GetExitCodeProcess(h, &exit_code);
    ::CloseHandle(h);
    return ok != FALSE && exit_code != STILL_ACTIVE;
#else
    if (pid > static_cast<uint64_t>(std::numeric_limits<pid_t>::max())) {
        return true;
    }
    if (::kill(static_cast<pid_t>(pid), 0) == -1) {
        return errno == ESRCH;
    }
#if defined(__linux__)
    // A zombie ('Z') or dead ('X') process still answers kill(pid, 0) == 0 until reaped.
    const std::string stat_path = "/proc/" + std::to_string(pid) + "/stat";
    std::ifstream ifs(stat_path, std::ios::binary);
    if (ifs.is_open()) {
        std::string line;
        if (std::getline(ifs, line)) {
            const size_t rparen = line.rfind(')');
            if (rparen != std::string::npos && rparen + 2u < line.size()) {
                const char state = line[rparen + 2u];
                if (state == 'Z' || state == 'X' || state == 'x') {
                    return true;
                }
            }
        }
    }
#endif
    return false;
#endif
}

struct LockFileInfo {
    uint64_t pid = 0u;
    int64_t time_ms = 0;
    std::string mode;
    std::string host;
    std::string token;
    bool has_pid = false;
    bool has_time = false;
    bool has_host = false;
    bool has_token = false;
};

LockFileInfo parse_lock_payload(std::string_view payload) {
    LockFileInfo info{};
    size_t pos = 0u;
    while (pos < payload.size()) {
        size_t nl = payload.find('\n', pos);
        if (nl == std::string_view::npos) {
            nl = payload.size();
        }
        std::string_view line = payload.substr(pos, nl - pos);
        pos = (nl < payload.size()) ? (nl + 1u) : payload.size();
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
            line.remove_suffix(1u);
        }
        if (line.starts_with("pid=")) {
            const std::string_view sv = line.substr(4u);
            uint64_t parsed_pid = 0u;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed_pid);
            if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
                info.pid = parsed_pid;
                info.has_pid = true;
            }
        } else if (line.starts_with("time_ms=")) {
            const std::string_view sv = line.substr(8u);
            int64_t parsed_time = 0;
            const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), parsed_time);
            if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
                info.time_ms = parsed_time;
                info.has_time = true;
            }
        } else if (line.starts_with("mode=")) {
            info.mode = std::string(line.substr(5u));
        } else if (line.starts_with("host=")) {
            info.host = std::string(line.substr(5u));
            info.has_host = !info.host.empty();
        } else if (line.starts_with("token=")) {
            info.token = std::string(line.substr(6u));
            info.has_token = !info.token.empty();
        }
    }
    return info;
}

bool is_legacy_lock_payload_stale(const LockFileInfo& info,
                                  const std::filesystem::path& lock_path,
                                  uint32_t stale_age_ms,
                                  std::string_view local_host) {
    // Only test local PID liveness if host matches or was omitted (legacy lock format).
    if (info.has_pid && (!info.has_host || info.host == local_host)) {
        if (is_process_definitely_dead(info.pid)) {
            return true;
        }
    }

    const int64_t now_ms = unix_epoch_ms();
    if (info.has_time && now_ms > info.time_ms &&
        static_cast<uint64_t>(now_ms - info.time_ms) >= static_cast<uint64_t>(stale_age_ms)) {
        return true;
    }

    // Corrupt/partial legacy file without valid pid/time metadata: reclaim after grace window.
    if (!info.has_pid && !info.has_time) {
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(lock_path, ec);
        if (!ec) {
            const auto now_ft = std::filesystem::file_time_type::clock::now();
            if (now_ft > mtime) {
                const auto age_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(now_ft - mtime).count();
                const int64_t grace_ms = std::min<int64_t>(50, static_cast<int64_t>(stale_age_ms));
                if (age_ms >= grace_ms) {
                    return true;
                }
            }
        }
    }
    return false;
}

void sleep_with_backoff(std::chrono::steady_clock::time_point deadline,
                        uint32_t base_sleep_ms,
                        uint32_t attempt,
                        uint64_t jitter_seed) noexcept {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
        return;
    }
    const auto remaining_us =
        std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
    if (remaining_us <= 0) {
        return;
    }
    const uint32_t shift = std::min<uint32_t>(attempt, 4u);
    const uint32_t base = std::max<uint32_t>(1u, base_sleep_ms);
    const uint32_t backoff_ms = std::min<uint32_t>(25u, base << shift);
    const uint32_t jitter_us = static_cast<uint32_t>((jitter_seed ^ (static_cast<uint64_t>(attempt) * 2654435761ULL)) % 750u);
    const int64_t desired_us = static_cast<int64_t>(backoff_ms) * 1000 + static_cast<int64_t>(jitter_us);
    const int64_t clamped_us = std::min<int64_t>(remaining_us, desired_us);
    if (clamped_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(clamped_us));
    }
}

#if !defined(_WIN32)

std::string read_posix_fd_all(int fd) {
    std::string out;
    char buf[512];
    off_t offset = 0;
    while (out.size() < 4096u) {
        const ssize_t n = ::pread(fd, buf, sizeof(buf), offset);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        out.append(buf, static_cast<size_t>(n));
        offset += static_cast<off_t>(n);
    }
    return out;
}

bool write_posix_fd_payload(int fd, std::string_view payload, std::string& out_error) {
    int tr_rc = 0;
    do {
        tr_rc = ::ftruncate(fd, 0);
    } while (tr_rc < 0 && errno == EINTR);
    if (tr_rc < 0) {
        out_error = "ftruncate() failed on lock file: " +
                    std::error_code(errno, std::generic_category()).message();
        return false;
    }

    size_t total = 0u;
    while (total < payload.size()) {
        const ssize_t n = ::pwrite(fd, payload.data() + total, payload.size() - total,
                                   static_cast<off_t>(total));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            out_error = "pwrite() failed on lock file: " +
                        std::error_code(errno, std::generic_category()).message();
            return false;
        }
        if (n == 0) {
            out_error = "pwrite() returned 0 bytes on lock file";
            return false;
        }
        total += static_cast<size_t>(n);
    }
    int sync_rc = 0;
    do {
        sync_rc = ::fsync(fd);
    } while (sync_rc < 0 && errno == EINTR);
    (void)sync_rc;
    return true;
}

#else

std::string read_win32_handle_all(HANDLE h) {
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        return {};
    }
    std::string out;
    char buf[512];
    while (out.size() < 4096u) {
        DWORD got = 0u;
        if (!::ReadFile(h, buf, static_cast<DWORD>(sizeof(buf)), &got, nullptr) || got == 0u) {
            break;
        }
        out.append(buf, static_cast<size_t>(got));
    }
    return out;
}

bool write_win32_handle_payload(HANDLE h, std::string_view payload, std::string& out_error) {
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        out_error = "SetFilePointerEx failed writing lock payload";
        return false;
    }
    size_t total = 0u;
    while (total < payload.size()) {
        const DWORD chunk = static_cast<DWORD>(payload.size() - total);
        DWORD written = 0u;
        if (!::WriteFile(h, payload.data() + total, chunk, &written, nullptr) || written == 0u) {
            out_error = "WriteFile failed writing lock payload";
            return false;
        }
        total += static_cast<size_t>(written);
    }
    if (!::SetEndOfFile(h)) {
        out_error = "SetEndOfFile failed writing lock payload";
        return false;
    }
    (void)::FlushFileBuffers(h);
    return true;
}

bool query_win32_file_id(HANDLE h, uint64_t& out_vol, uint64_t& out_idx) noexcept {
    BY_HANDLE_FILE_INFORMATION fi{};
    if (!::GetFileInformationByHandle(h, &fi)) {
        return false;
    }
    out_vol = static_cast<uint64_t>(fi.dwVolumeSerialNumber);
    out_idx = (static_cast<uint64_t>(fi.nFileIndexHigh) << 32u) |
              static_cast<uint64_t>(fi.nFileIndexLow);
    return true;
}

bool win32_path_matches_file_id(const std::filesystem::path& p,
                                uint64_t expected_vol,
                                uint64_t expected_idx) noexcept {
    const std::wstring wp = p.wstring();
    HANDLE probe = ::CreateFileW(
        wp.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (probe == INVALID_HANDLE_VALUE) {
        return false;
    }
    uint64_t vol = 0u;
    uint64_t idx = 0u;
    const bool ok = query_win32_file_id(probe, vol, idx);
    ::CloseHandle(probe);
    return ok && vol == expected_vol && idx == expected_idx;
}

#endif

// ============================================================================
// Canonicalization Helpers (Deterministic Key Order, Float & Newline Stability)
// ============================================================================

JsonValue canonicalize_json(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Type::Null:
        case JsonValue::Type::Bool:
        case JsonValue::Type::String:
            return v;
        case JsonValue::Type::Number: {
            if (!std::isfinite(v.number_val)) {
                return JsonValue::make_null();
            }
            const double d = (v.number_val == 0.0) ? 0.0 : v.number_val;
            return JsonValue(d);
        }
        case JsonValue::Type::Array: {
            JsonValue out = JsonValue::make_array();
            out.array_val.reserve(v.array_val.size());
            for (const JsonValue& elem : v.array_val) {
                out.array_val.push_back(canonicalize_json(elem));
            }
            return out;
        }
        case JsonValue::Type::Object: {
            JsonValue out = JsonValue::make_object();
            out.object_val.reserve(v.object_val.size());
            for (const auto& [k, val] : v.object_val) {
                out.object_val.emplace_back(k, canonicalize_json(val));
            }
            std::sort(out.object_val.begin(), out.object_val.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            return out;
        }
    }
    return JsonValue::make_null();
}

auto override_sort_tuple(const PrefabOverride& ov) {
    return std::tuple<uint64_t, uint64_t, std::string_view, std::string_view, bool>{
        ov.target_local_id.hi,
        ov.target_local_id.lo,
        ov.target_path,
        ov.field_path,
        ov.remove_component
    };
}

void canonicalize_document_bags(SceneDocument& doc) {
    for (SceneEntity& e : doc.entities) {
        for (auto& [cname, cprops] : e.custom_components) {
            (void)cname;
            cprops = canonicalize_json(cprops);
        }
        std::sort(e.custom_components.begin(), e.custom_components.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    for (ScenePrefabInstance& pi : doc.prefab_instances) {
        for (PrefabOverride& ov : pi.overrides) {
            ov.value = canonicalize_json(ov.value);
        }
        std::stable_sort(pi.overrides.begin(), pi.overrides.end(),
                         [](const PrefabOverride& a, const PrefabOverride& b) {
                             return override_sort_tuple(a) < override_sort_tuple(b);
                         });
    }
}

SceneDocument make_canonical_document_for_hash(const SceneDocument& doc) {
    SceneDocument canonical = doc;
    if (canonical.schema_version >= 1u && canonical.schema_version < kCurrentSceneSchemaVersion) {
        (void)migrate_scene_document(canonical);
    }
    ensure_scene_entity_ids(canonical);
    canonicalize_document_bags(canonical);
    return canonical;
}

// ============================================================================
// Formatting Helpers for Structured Conflict Values
// ============================================================================

std::string fmt_f(float v) {
    if (std::abs(v) < 1e-6f) {
        v = 0.0f;
    }
    return std::format("{:.6g}", v);
}

std::string fmt_f2(const Float2& v) {
    return std::format("[{}, {}]", fmt_f(v.x), fmt_f(v.y));
}

std::string fmt_f3(const Float3& v) {
    return std::format("[{}, {}, {}]", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z));
}

std::string fmt_f4(const Float4& v) {
    return std::format("[{}, {}, {}, {}]", fmt_f(v.x), fmt_f(v.y), fmt_f(v.z), fmt_f(v.w));
}

std::string fmt_bool(bool b) {
    return b ? "true" : "false";
}

std::string fmt_str(const std::string& s) {
    return s;
}

std::string fmt_u8(uint8_t v) {
    return std::to_string(static_cast<unsigned>(v));
}

std::string fmt_i32(int32_t v) {
    return std::to_string(v);
}

std::string fmt_u32(uint32_t v) {
    return std::to_string(v);
}

std::string fmt_json(const JsonValue& v) {
    return dump_json(canonicalize_json(v), 0);
}

template <size_t N>
std::string fmt_f_arr(const std::array<float, N>& a) {
    std::string out = "[";
    for (size_t i = 0u; i < N; ++i) {
        if (i > 0u) out += ", ";
        out += fmt_f(a[i]);
    }
    out.push_back(']');
    return out;
}

template <size_t N>
std::string fmt_f3_arr(const std::array<Float3, N>& a) {
    std::string out = "[";
    for (size_t i = 0u; i < N; ++i) {
        if (i > 0u) out += ", ";
        out += fmt_f3(a[i]);
    }
    out.push_back(']');
    return out;
}

template <size_t N>
std::string fmt_f4_arr(const std::array<Float4, N>& a) {
    std::string out = "[";
    for (size_t i = 0u; i < N; ++i) {
        if (i > 0u) out += ", ";
        out += fmt_f4(a[i]);
    }
    out.push_back(']');
    return out;
}

template <size_t N>
std::string fmt_str_arr(const std::array<std::string, N>& a) {
    std::string out = "[";
    for (size_t i = 0u; i < N; ++i) {
        if (i > 0u) out += ", ";
        out += a[i];
    }
    out.push_back(']');
    return out;
}

std::string fmt_body_type(ecs::BodyType b) {
    switch (b) {
        case ecs::BodyType::Static: return "static";
        case ecs::BodyType::Dynamic: return "dynamic";
        case ecs::BodyType::Kinematic: return "kinematic";
    }
    return "unknown";
}

std::string fmt_shape_type(ecs::ShapeType s) {
    switch (s) {
        case ecs::ShapeType::Box: return "box";
        case ecs::ShapeType::Sphere: return "sphere";
        case ecs::ShapeType::Capsule: return "capsule";
        case ecs::ShapeType::Plane: return "plane";
        case ecs::ShapeType::Heightfield: return "heightfield";
    }
    return "unknown";
}

// ============================================================================
// 3-Way Merge Primitives
// ============================================================================

template <typename T, typename FmtFn>
void merge_field_3way(const T& base,
                      const T& local,
                      const T& remote,
                      T& out,
                      std::string_view owner_name,
                      std::string_view field_name,
                      FmtFn&& fmt_fn,
                      std::vector<SceneMergeConflict>& conflicts) {
    if (local == remote) {
        out = local;
        return;
    }
    if (local == base) {
        out = remote;
        return;
    }
    if (remote == base) {
        out = local;
        return;
    }
    out = local;
    conflicts.push_back(SceneMergeConflict{
        std::string(owner_name),
        std::string(field_name),
        fmt_fn(base),
        fmt_fn(local),
        fmt_fn(remote)
    });
}

template <typename T, typename FieldMergeFn>
void merge_optional_struct_3way(const std::optional<T>& base,
                                const std::optional<T>& local,
                                const std::optional<T>& remote,
                                std::optional<T>& out,
                                std::string_view owner_name,
                                std::string_view comp_name,
                                FieldMergeFn&& field_merge_fn,
                                std::vector<SceneMergeConflict>& conflicts) {
    const bool in_b = base.has_value();
    const bool in_l = local.has_value();
    const bool in_r = remote.has_value();

    if (in_b && in_l && in_r) {
        if (*local == *remote) {
            out = local;
        } else if (*local == *base) {
            out = remote;
        } else if (*remote == *base) {
            out = local;
        } else {
            out.emplace();
            field_merge_fn(*base, *local, *remote, *out, owner_name, conflicts);
        }
    } else if (in_b && in_l && !in_r) {
        if (*local == *base) {
            out.reset();
        } else {
            out = local;
            conflicts.push_back(SceneMergeConflict{
                std::string(owner_name),
                std::string(comp_name),
                "<present>",
                "<modified>",
                "<removed>"
            });
        }
    } else if (in_b && !in_l && in_r) {
        if (*remote == *base) {
            out.reset();
        } else {
            out.reset();
            conflicts.push_back(SceneMergeConflict{
                std::string(owner_name),
                std::string(comp_name),
                "<present>",
                "<removed>",
                "<modified>"
            });
        }
    } else if (in_b && !in_l && !in_r) {
        out.reset();
    } else if (!in_b && in_l && !in_r) {
        out = local;
    } else if (!in_b && !in_l && in_r) {
        out = remote;
    } else if (!in_b && in_l && in_r) {
        if (*local == *remote) {
            out = local;
        } else {
            out = local;
            conflicts.push_back(SceneMergeConflict{
                std::string(owner_name),
                std::string(comp_name),
                "<absent>",
                "<added_local>",
                "<added_remote>"
            });
        }
    } else {
        out.reset();
    }
}

void merge_settings_3way(const SceneSettings& b,
                         const SceneSettings& l,
                         const SceneSettings& r,
                         SceneSettings& out,
                         std::vector<SceneMergeConflict>& conflicts) {
    constexpr std::string_view kOwner = "<settings>";
    merge_field_3way(b.gravity, l.gravity, r.gravity, out.gravity, kOwner, "gravity", fmt_f3, conflicts);
    merge_field_3way(b.ambient, l.ambient, r.ambient, out.ambient, kOwner, "ambient", fmt_f3, conflicts);
    merge_field_3way(b.sky_hdr, l.sky_hdr, r.sky_hdr, out.sky_hdr, kOwner, "sky_hdr", fmt_str, conflicts);
    merge_field_3way(b.ibl_intensity, l.ibl_intensity, r.ibl_intensity, out.ibl_intensity, kOwner, "ibl_intensity", fmt_f, conflicts);
    merge_field_3way(b.fog_density, l.fog_density, r.fog_density, out.fog_density, kOwner, "fog_density", fmt_f, conflicts);
    merge_field_3way(b.fog_height_falloff, l.fog_height_falloff, r.fog_height_falloff, out.fog_height_falloff, kOwner, "fog_height_falloff", fmt_f, conflicts);
    merge_field_3way(b.fog_start, l.fog_start, r.fog_start, out.fog_start, kOwner, "fog_start", fmt_f, conflicts);
    merge_field_3way(b.fog_color, l.fog_color, r.fog_color, out.fog_color, kOwner, "fog_color", fmt_f3, conflicts);
    merge_field_3way(b.intro_sequence, l.intro_sequence, r.intro_sequence, out.intro_sequence, kOwner, "intro_sequence", fmt_str, conflicts);
}

void merge_camera_3way(const SceneCamera& b,
                       const SceneCamera& l,
                       const SceneCamera& r,
                       SceneCamera& out,
                       std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    const std::string owner = "camera:" + b.name;
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.look_at, l.look_at, r.look_at, out.look_at, owner, "look_at", fmt_f3, conflicts);
    merge_field_3way(b.fov, l.fov, r.fov, out.fov, owner, "fov", fmt_f, conflicts);
    merge_field_3way(b.near_z, l.near_z, r.near_z, out.near_z, owner, "near_z", fmt_f, conflicts);
    merge_field_3way(b.far_z, l.far_z, r.far_z, out.far_z, owner, "far_z", fmt_f, conflicts);
    merge_field_3way(b.primary, l.primary, r.primary, out.primary, owner, "primary", fmt_bool, conflicts);
}

void merge_light_3way(const SceneLight& b,
                      const SceneLight& l,
                      const SceneLight& r,
                      SceneLight& out,
                      std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    const std::string owner = "light:" + b.name;
    merge_field_3way(b.type, l.type, r.type, out.type, owner, "type", fmt_str, conflicts);
    merge_field_3way(b.dir, l.dir, r.dir, out.dir, owner, "dir", fmt_f3, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.color, l.color, r.color, out.color, owner, "color", fmt_f3, conflicts);
    merge_field_3way(b.intensity, l.intensity, r.intensity, out.intensity, owner, "intensity", fmt_f, conflicts);
    merge_field_3way(b.range, l.range, r.range, out.range, owner, "range", fmt_f, conflicts);
    merge_field_3way(b.inner_cone_deg, l.inner_cone_deg, r.inner_cone_deg, out.inner_cone_deg, owner, "inner_cone_deg", fmt_f, conflicts);
    merge_field_3way(b.outer_cone_deg, l.outer_cone_deg, r.outer_cone_deg, out.outer_cone_deg, owner, "outer_cone_deg", fmt_f, conflicts);
    merge_field_3way(b.size, l.size, r.size, out.size, owner, "size", fmt_f2, conflicts);
    merge_field_3way(b.right, l.right, r.right, out.right, owner, "right", fmt_f3, conflicts);
    merge_field_3way(b.up, l.up, r.up, out.up, owner, "up", fmt_f3, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, owner, "cast_shadows", fmt_bool, conflicts);
}

void merge_material_3way(const SceneMaterial& b,
                         const SceneMaterial& l,
                         const SceneMaterial& r,
                         SceneMaterial& out,
                         std::string_view entity_name,
                         std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.albedo, l.albedo, r.albedo, out.albedo, entity_name, "material.albedo", fmt_f4, conflicts);
    merge_field_3way(b.roughness, l.roughness, r.roughness, out.roughness, entity_name, "material.roughness", fmt_f, conflicts);
    merge_field_3way(b.metallic, l.metallic, r.metallic, out.metallic, entity_name, "material.metallic", fmt_f, conflicts);
    merge_field_3way(b.emissive, l.emissive, r.emissive, out.emissive, entity_name, "material.emissive", fmt_f, conflicts);
    merge_field_3way(b.flags, l.flags, r.flags, out.flags, entity_name, "material.flags", fmt_u32, conflicts);
    merge_field_3way(b.albedo_tex, l.albedo_tex, r.albedo_tex, out.albedo_tex, entity_name, "material.albedo_tex", fmt_str, conflicts);
    merge_field_3way(b.normal_tex, l.normal_tex, r.normal_tex, out.normal_tex, entity_name, "material.normal_tex", fmt_str, conflicts);
    merge_field_3way(b.orm_tex, l.orm_tex, r.orm_tex, out.orm_tex, entity_name, "material.orm_tex", fmt_str, conflicts);
    merge_field_3way(b.emissive_tex, l.emissive_tex, r.emissive_tex, out.emissive_tex, entity_name, "material.emissive_tex", fmt_str, conflicts);
    merge_field_3way(b.virtual_tex, l.virtual_tex, r.virtual_tex, out.virtual_tex, entity_name, "material.virtual_tex", fmt_str, conflicts);
    merge_field_3way(b.clearcoat, l.clearcoat, r.clearcoat, out.clearcoat, entity_name, "material.clearcoat", fmt_f, conflicts);
    merge_field_3way(b.clearcoat_roughness, l.clearcoat_roughness, r.clearcoat_roughness, out.clearcoat_roughness, entity_name, "material.clearcoat_roughness", fmt_f, conflicts);
    merge_field_3way(b.sheen, l.sheen, r.sheen, out.sheen, entity_name, "material.sheen", fmt_f, conflicts);
    merge_field_3way(b.sheen_color, l.sheen_color, r.sheen_color, out.sheen_color, entity_name, "material.sheen_color", fmt_f3, conflicts);
    merge_field_3way(b.subsurface, l.subsurface, r.subsurface, out.subsurface, entity_name, "material.subsurface", fmt_f, conflicts);
    merge_field_3way(b.subsurface_color, l.subsurface_color, r.subsurface_color, out.subsurface_color, entity_name, "material.subsurface_color", fmt_f3, conflicts);
    merge_field_3way(b.alpha_mode, l.alpha_mode, r.alpha_mode, out.alpha_mode, entity_name, "material.alpha_mode", fmt_u8, conflicts);
    merge_field_3way(b.alpha_cutoff, l.alpha_cutoff, r.alpha_cutoff, out.alpha_cutoff, entity_name, "material.alpha_cutoff", fmt_f, conflicts);
}

void merge_physics_3way(const ScenePhysics& b,
                        const ScenePhysics& l,
                        const ScenePhysics& r,
                        ScenePhysics& out,
                        std::string_view entity_name,
                        std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.body, l.body, r.body, out.body, entity_name, "physics.body", fmt_body_type, conflicts);
    merge_field_3way(b.mass, l.mass, r.mass, out.mass, entity_name, "physics.mass", fmt_f, conflicts);
    merge_field_3way(b.restitution, l.restitution, r.restitution, out.restitution, entity_name, "physics.restitution", fmt_f, conflicts);
    merge_field_3way(b.friction, l.friction, r.friction, out.friction, entity_name, "physics.friction", fmt_f, conflicts);
    merge_field_3way(b.linear_damping, l.linear_damping, r.linear_damping, out.linear_damping, entity_name, "physics.linear_damping", fmt_f, conflicts);
    merge_field_3way(b.angular_damping, l.angular_damping, r.angular_damping, out.angular_damping, entity_name, "physics.angular_damping", fmt_f, conflicts);
    merge_field_3way(b.shape, l.shape, r.shape, out.shape, entity_name, "physics.shape", fmt_shape_type, conflicts);
    merge_field_3way(b.half_extents, l.half_extents, r.half_extents, out.half_extents, entity_name, "physics.half_extents", fmt_f3, conflicts);
    merge_field_3way(b.radius, l.radius, r.radius, out.radius, entity_name, "physics.radius", fmt_f, conflicts);
    merge_field_3way(b.half_height, l.half_height, r.half_height, out.half_height, entity_name, "physics.half_height", fmt_f, conflicts);
    merge_field_3way(b.plane_normal, l.plane_normal, r.plane_normal, out.plane_normal, entity_name, "physics.plane_normal", fmt_f3, conflicts);
    merge_field_3way(b.plane_offset, l.plane_offset, r.plane_offset, out.plane_offset, entity_name, "physics.plane_offset", fmt_f, conflicts);
    merge_field_3way(b.collision_layer, l.collision_layer, r.collision_layer, out.collision_layer, entity_name, "physics.collision_layer", fmt_u32, conflicts);
    merge_field_3way(b.collision_mask, l.collision_mask, r.collision_mask, out.collision_mask, entity_name, "physics.collision_mask", fmt_u32, conflicts);
    merge_field_3way(b.is_trigger, l.is_trigger, r.is_trigger, out.is_trigger, entity_name, "physics.is_trigger", fmt_bool, conflicts);
    merge_field_3way(b.enable_ccd, l.enable_ccd, r.enable_ccd, out.enable_ccd, entity_name, "physics.enable_ccd", fmt_bool, conflicts);
}

void merge_script_3way(const SceneScript& b,
                       const SceneScript& l,
                       const SceneScript& r,
                       SceneScript& out,
                       std::string_view entity_name,
                       std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.uri, l.uri, r.uri, out.uri, entity_name, "script.uri", fmt_str, conflicts);
    merge_field_3way(b.kind, l.kind, r.kind, out.kind, entity_name, "script.kind", fmt_str, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "script.enabled", fmt_bool, conflicts);
}

void merge_character_controller_3way(const SceneCharacterController& b,
                                     const SceneCharacterController& l,
                                     const SceneCharacterController& r,
                                     SceneCharacterController& out,
                                     std::string_view entity_name,
                                     std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.radius, l.radius, r.radius, out.radius, entity_name, "character_controller.radius", fmt_f, conflicts);
    merge_field_3way(b.half_height, l.half_height, r.half_height, out.half_height, entity_name, "character_controller.half_height", fmt_f, conflicts);
    merge_field_3way(b.max_slope_deg, l.max_slope_deg, r.max_slope_deg, out.max_slope_deg, entity_name, "character_controller.max_slope_deg", fmt_f, conflicts);
    merge_field_3way(b.step_height, l.step_height, r.step_height, out.step_height, entity_name, "character_controller.step_height", fmt_f, conflicts);
    merge_field_3way(b.skin_width, l.skin_width, r.skin_width, out.skin_width, entity_name, "character_controller.skin_width", fmt_f, conflicts);
    merge_field_3way(b.collision_layer, l.collision_layer, r.collision_layer, out.collision_layer, entity_name, "character_controller.collision_layer", fmt_u32, conflicts);
    merge_field_3way(b.collision_mask, l.collision_mask, r.collision_mask, out.collision_mask, entity_name, "character_controller.collision_mask", fmt_u32, conflicts);
}

void merge_nav_agent_3way(const SceneNavAgent& b,
                          const SceneNavAgent& l,
                          const SceneNavAgent& r,
                          SceneNavAgent& out,
                          std::string_view entity_name,
                          std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.radius, l.radius, r.radius, out.radius, entity_name, "nav_agent.radius", fmt_f, conflicts);
    merge_field_3way(b.height, l.height, r.height, out.height, entity_name, "nav_agent.height", fmt_f, conflicts);
    merge_field_3way(b.max_speed, l.max_speed, r.max_speed, out.max_speed, entity_name, "nav_agent.max_speed", fmt_f, conflicts);
    merge_field_3way(b.max_acceleration, l.max_acceleration, r.max_acceleration, out.max_acceleration, entity_name, "nav_agent.max_acceleration", fmt_f, conflicts);
    merge_field_3way(b.target, l.target, r.target, out.target, entity_name, "nav_agent.target", fmt_f3, conflicts);
    merge_field_3way(b.has_target, l.has_target, r.has_target, out.has_target, entity_name, "nav_agent.has_target", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "nav_agent.enabled", fmt_bool, conflicts);
}

void merge_nav_obstacle_3way(const SceneNavObstacle& b,
                             const SceneNavObstacle& l,
                             const SceneNavObstacle& r,
                             SceneNavObstacle& out,
                             std::string_view entity_name,
                             std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.shape, l.shape, r.shape, out.shape, entity_name, "nav_obstacle.shape", fmt_u8, conflicts);
    merge_field_3way(b.half_extents, l.half_extents, r.half_extents, out.half_extents, entity_name, "nav_obstacle.half_extents", fmt_f3, conflicts);
    merge_field_3way(b.radius, l.radius, r.radius, out.radius, entity_name, "nav_obstacle.radius", fmt_f, conflicts);
    merge_field_3way(b.height, l.height, r.height, out.height, entity_name, "nav_obstacle.height", fmt_f, conflicts);
    merge_field_3way(b.carve, l.carve, r.carve, out.carve, entity_name, "nav_obstacle.carve", fmt_bool, conflicts);
}

void merge_skeleton_3way(const SceneSkeleton& b,
                         const SceneSkeleton& l,
                         const SceneSkeleton& r,
                         SceneSkeleton& out,
                         std::string_view entity_name,
                         std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.uri, l.uri, r.uri, out.uri, entity_name, "skeleton.uri", fmt_str, conflicts);
    merge_field_3way(b.clip, l.clip, r.clip, out.clip, entity_name, "skeleton.clip", fmt_u32, conflicts);
    merge_field_3way(b.speed, l.speed, r.speed, out.speed, entity_name, "skeleton.speed", fmt_f, conflicts);
    merge_field_3way(b.playing, l.playing, r.playing, out.playing, entity_name, "skeleton.playing", fmt_bool, conflicts);
    merge_field_3way(b.looping, l.looping, r.looping, out.looping, entity_name, "skeleton.looping", fmt_bool, conflicts);
    merge_field_3way(b.anim_graph_uri, l.anim_graph_uri, r.anim_graph_uri, out.anim_graph_uri, entity_name, "skeleton.anim_graph_uri", fmt_str, conflicts);
}

void merge_audio_3way(const SceneAudio& b,
                      const SceneAudio& l,
                      const SceneAudio& r,
                      SceneAudio& out,
                      std::string_view entity_name,
                      std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.uri, l.uri, r.uri, out.uri, entity_name, "audio.uri", fmt_str, conflicts);
    merge_field_3way(b.volume, l.volume, r.volume, out.volume, entity_name, "audio.volume", fmt_f, conflicts);
    merge_field_3way(b.pitch, l.pitch, r.pitch, out.pitch, entity_name, "audio.pitch", fmt_f, conflicts);
    merge_field_3way(b.min_distance, l.min_distance, r.min_distance, out.min_distance, entity_name, "audio.min_distance", fmt_f, conflicts);
    merge_field_3way(b.max_distance, l.max_distance, r.max_distance, out.max_distance, entity_name, "audio.max_distance", fmt_f, conflicts);
    merge_field_3way(b.looping, l.looping, r.looping, out.looping, entity_name, "audio.looping", fmt_bool, conflicts);
    merge_field_3way(b.spatial, l.spatial, r.spatial, out.spatial, entity_name, "audio.spatial", fmt_bool, conflicts);
    merge_field_3way(b.playing, l.playing, r.playing, out.playing, entity_name, "audio.playing", fmt_bool, conflicts);
    merge_field_3way(b.streamed, l.streamed, r.streamed, out.streamed, entity_name, "audio.streamed", fmt_bool, conflicts);
}

void merge_network_3way(const SceneNetwork& b,
                        const SceneNetwork& l,
                        const SceneNetwork& r,
                        SceneNetwork& out,
                        std::string_view entity_name,
                        std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.net_id, l.net_id, r.net_id, out.net_id, entity_name, "network.net_id", fmt_u32, conflicts);
    merge_field_3way(b.owner_client_id, l.owner_client_id, r.owner_client_id, out.owner_client_id, entity_name, "network.owner_client_id", fmt_u32, conflicts);
    merge_field_3way(b.interest_radius, l.interest_radius, r.interest_radius, out.interest_radius, entity_name, "network.interest_radius", fmt_f, conflicts);
    merge_field_3way(b.authority, l.authority, r.authority, out.authority, entity_name, "network.authority", fmt_u8, conflicts);
    merge_field_3way(b.replicated, l.replicated, r.replicated, out.replicated, entity_name, "network.replicated", fmt_bool, conflicts);
}

void merge_ai_agent_3way(const SceneAiAgent& b,
                         const SceneAiAgent& l,
                         const SceneAiAgent& r,
                         SceneAiAgent& out,
                         std::string_view entity_name,
                         std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.behavior_tree_uri, l.behavior_tree_uri, r.behavior_tree_uri, out.behavior_tree_uri, entity_name, "ai_agent.behavior_tree_uri", fmt_str, conflicts);
    merge_field_3way(b.sight_range, l.sight_range, r.sight_range, out.sight_range, entity_name, "ai_agent.sight_range", fmt_f, conflicts);
    merge_field_3way(b.fov_deg, l.fov_deg, r.fov_deg, out.fov_deg, entity_name, "ai_agent.fov_deg", fmt_f, conflicts);
    merge_field_3way(b.eye_height, l.eye_height, r.eye_height, out.eye_height, entity_name, "ai_agent.eye_height", fmt_f, conflicts);
    merge_field_3way(b.hearing_range, l.hearing_range, r.hearing_range, out.hearing_range, entity_name, "ai_agent.hearing_range", fmt_f, conflicts);
    merge_field_3way(b.hearing_threshold, l.hearing_threshold, r.hearing_threshold, out.hearing_threshold, entity_name, "ai_agent.hearing_threshold", fmt_f, conflicts);
    merge_field_3way(b.memory_duration_sec, l.memory_duration_sec, r.memory_duration_sec, out.memory_duration_sec, entity_name, "ai_agent.memory_duration_sec", fmt_f, conflicts);
    merge_field_3way(b.los_collision_mask, l.los_collision_mask, r.los_collision_mask, out.los_collision_mask, entity_name, "ai_agent.los_collision_mask", fmt_u32, conflicts);
    merge_field_3way(b.team_id, l.team_id, r.team_id, out.team_id, entity_name, "ai_agent.team_id", fmt_u32, conflicts);
    merge_field_3way(b.patrol_a, l.patrol_a, r.patrol_a, out.patrol_a, entity_name, "ai_agent.patrol_a", fmt_f3, conflicts);
    merge_field_3way(b.patrol_b, l.patrol_b, r.patrol_b, out.patrol_b, entity_name, "ai_agent.patrol_b", fmt_f3, conflicts);
    merge_field_3way(b.has_patrol, l.has_patrol, r.has_patrol, out.has_patrol, entity_name, "ai_agent.has_patrol", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "ai_agent.enabled", fmt_bool, conflicts);
}

void merge_particle_emitter_3way(const SceneParticleEmitter& b,
                                 const SceneParticleEmitter& l,
                                 const SceneParticleEmitter& r,
                                 SceneParticleEmitter& out,
                                 std::string_view entity_name,
                                 std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.seed, l.seed, r.seed, out.seed, entity_name, "particle_emitter.seed", fmt_u32, conflicts);
    merge_field_3way(b.max_particles, l.max_particles, r.max_particles, out.max_particles, entity_name, "particle_emitter.max_particles", fmt_u32, conflicts);
    merge_field_3way(b.spawn_rate, l.spawn_rate, r.spawn_rate, out.spawn_rate, entity_name, "particle_emitter.spawn_rate", fmt_f, conflicts);
    merge_field_3way(b.burst_count, l.burst_count, r.burst_count, out.burst_count, entity_name, "particle_emitter.burst_count", fmt_u32, conflicts);
    merge_field_3way(b.burst_interval, l.burst_interval, r.burst_interval, out.burst_interval, entity_name, "particle_emitter.burst_interval", fmt_f, conflicts);
    merge_field_3way(b.lifetime_min, l.lifetime_min, r.lifetime_min, out.lifetime_min, entity_name, "particle_emitter.lifetime_min", fmt_f, conflicts);
    merge_field_3way(b.lifetime_max, l.lifetime_max, r.lifetime_max, out.lifetime_max, entity_name, "particle_emitter.lifetime_max", fmt_f, conflicts);
    merge_field_3way(b.shape, l.shape, r.shape, out.shape, entity_name, "particle_emitter.shape", fmt_u8, conflicts);
    merge_field_3way(b.shape_radius, l.shape_radius, r.shape_radius, out.shape_radius, entity_name, "particle_emitter.shape_radius", fmt_f, conflicts);
    merge_field_3way(b.cone_angle_deg, l.cone_angle_deg, r.cone_angle_deg, out.cone_angle_deg, entity_name, "particle_emitter.cone_angle_deg", fmt_f, conflicts);
    merge_field_3way(b.box_extents, l.box_extents, r.box_extents, out.box_extents, entity_name, "particle_emitter.box_extents", fmt_f3, conflicts);
    merge_field_3way(b.emit_direction, l.emit_direction, r.emit_direction, out.emit_direction, entity_name, "particle_emitter.emit_direction", fmt_f3, conflicts);
    merge_field_3way(b.speed_min, l.speed_min, r.speed_min, out.speed_min, entity_name, "particle_emitter.speed_min", fmt_f, conflicts);
    merge_field_3way(b.speed_max, l.speed_max, r.speed_max, out.speed_max, entity_name, "particle_emitter.speed_max", fmt_f, conflicts);
    merge_field_3way(b.spread_deg, l.spread_deg, r.spread_deg, out.spread_deg, entity_name, "particle_emitter.spread_deg", fmt_f, conflicts);
    merge_field_3way(b.gravity_scale, l.gravity_scale, r.gravity_scale, out.gravity_scale, entity_name, "particle_emitter.gravity_scale", fmt_f, conflicts);
    merge_field_3way(b.drag, l.drag, r.drag, out.drag, entity_name, "particle_emitter.drag", fmt_f, conflicts);
    merge_field_3way(b.angular_vel_min, l.angular_vel_min, r.angular_vel_min, out.angular_vel_min, entity_name, "particle_emitter.angular_vel_min", fmt_f, conflicts);
    merge_field_3way(b.angular_vel_max, l.angular_vel_max, r.angular_vel_max, out.angular_vel_max, entity_name, "particle_emitter.angular_vel_max", fmt_f, conflicts);
    merge_field_3way(b.space, l.space, r.space, out.space, entity_name, "particle_emitter.space", fmt_u8, conflicts);
    merge_field_3way(b.blend_mode, l.blend_mode, r.blend_mode, out.blend_mode, entity_name, "particle_emitter.blend_mode", fmt_u8, conflicts);
    merge_field_3way(b.soft_fade_dist, l.soft_fade_dist, r.soft_fade_dist, out.soft_fade_dist, entity_name, "particle_emitter.soft_fade_dist", fmt_f, conflicts);
    merge_field_3way(b.color_keys, l.color_keys, r.color_keys, out.color_keys, entity_name, "particle_emitter.color_keys", fmt_f4_arr<4>, conflicts);
    merge_field_3way(b.color_times, l.color_times, r.color_times, out.color_times, entity_name, "particle_emitter.color_times", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.color_key_count, l.color_key_count, r.color_key_count, out.color_key_count, entity_name, "particle_emitter.color_key_count", fmt_u32, conflicts);
    merge_field_3way(b.size_keys, l.size_keys, r.size_keys, out.size_keys, entity_name, "particle_emitter.size_keys", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.size_times, l.size_times, r.size_times, out.size_times, entity_name, "particle_emitter.size_times", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.size_key_count, l.size_key_count, r.size_key_count, out.size_key_count, entity_name, "particle_emitter.size_key_count", fmt_u32, conflicts);
    merge_field_3way(b.sub_emitter_trigger, l.sub_emitter_trigger, r.sub_emitter_trigger, out.sub_emitter_trigger, entity_name, "particle_emitter.sub_emitter_trigger", fmt_u8, conflicts);
    merge_field_3way(b.sub_emitter_count, l.sub_emitter_count, r.sub_emitter_count, out.sub_emitter_count, entity_name, "particle_emitter.sub_emitter_count", fmt_u32, conflicts);
    merge_field_3way(b.sub_emitter_speed_min, l.sub_emitter_speed_min, r.sub_emitter_speed_min, out.sub_emitter_speed_min, entity_name, "particle_emitter.sub_emitter_speed_min", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_speed_max, l.sub_emitter_speed_max, r.sub_emitter_speed_max, out.sub_emitter_speed_max, entity_name, "particle_emitter.sub_emitter_speed_max", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_lifetime_min, l.sub_emitter_lifetime_min, r.sub_emitter_lifetime_min, out.sub_emitter_lifetime_min, entity_name, "particle_emitter.sub_emitter_lifetime_min", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_lifetime_max, l.sub_emitter_lifetime_max, r.sub_emitter_lifetime_max, out.sub_emitter_lifetime_max, entity_name, "particle_emitter.sub_emitter_lifetime_max", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_size_start, l.sub_emitter_size_start, r.sub_emitter_size_start, out.sub_emitter_size_start, entity_name, "particle_emitter.sub_emitter_size_start", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_size_end, l.sub_emitter_size_end, r.sub_emitter_size_end, out.sub_emitter_size_end, entity_name, "particle_emitter.sub_emitter_size_end", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_color_start, l.sub_emitter_color_start, r.sub_emitter_color_start, out.sub_emitter_color_start, entity_name, "particle_emitter.sub_emitter_color_start", fmt_f4, conflicts);
    merge_field_3way(b.sub_emitter_color_end, l.sub_emitter_color_end, r.sub_emitter_color_end, out.sub_emitter_color_end, entity_name, "particle_emitter.sub_emitter_color_end", fmt_f4, conflicts);
    merge_field_3way(b.sub_emitter_gravity_scale, l.sub_emitter_gravity_scale, r.sub_emitter_gravity_scale, out.sub_emitter_gravity_scale, entity_name, "particle_emitter.sub_emitter_gravity_scale", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_drag, l.sub_emitter_drag, r.sub_emitter_drag, out.sub_emitter_drag, entity_name, "particle_emitter.sub_emitter_drag", fmt_f, conflicts);
    merge_field_3way(b.sub_emitter_target, l.sub_emitter_target, r.sub_emitter_target, out.sub_emitter_target, entity_name, "particle_emitter.sub_emitter_target", fmt_str, conflicts);
    merge_field_3way(b.ribbon_enabled, l.ribbon_enabled, r.ribbon_enabled, out.ribbon_enabled, entity_name, "particle_emitter.ribbon_enabled", fmt_bool, conflicts);
    merge_field_3way(b.ribbon_max_points, l.ribbon_max_points, r.ribbon_max_points, out.ribbon_max_points, entity_name, "particle_emitter.ribbon_max_points", fmt_u32, conflicts);
    merge_field_3way(b.ribbon_lifetime, l.ribbon_lifetime, r.ribbon_lifetime, out.ribbon_lifetime, entity_name, "particle_emitter.ribbon_lifetime", fmt_f, conflicts);
    merge_field_3way(b.ribbon_min_dist, l.ribbon_min_dist, r.ribbon_min_dist, out.ribbon_min_dist, entity_name, "particle_emitter.ribbon_min_dist", fmt_f, conflicts);
    merge_field_3way(b.ribbon_width_start, l.ribbon_width_start, r.ribbon_width_start, out.ribbon_width_start, entity_name, "particle_emitter.ribbon_width_start", fmt_f, conflicts);
    merge_field_3way(b.ribbon_width_end, l.ribbon_width_end, r.ribbon_width_end, out.ribbon_width_end, entity_name, "particle_emitter.ribbon_width_end", fmt_f, conflicts);
    merge_field_3way(b.ribbon_color_start, l.ribbon_color_start, r.ribbon_color_start, out.ribbon_color_start, entity_name, "particle_emitter.ribbon_color_start", fmt_f4, conflicts);
    merge_field_3way(b.ribbon_color_end, l.ribbon_color_end, r.ribbon_color_end, out.ribbon_color_end, entity_name, "particle_emitter.ribbon_color_end", fmt_f4, conflicts);
    merge_field_3way(b.texture_uri, l.texture_uri, r.texture_uri, out.texture_uri, entity_name, "particle_emitter.texture_uri", fmt_str, conflicts);
    merge_field_3way(b.vfx_uri, l.vfx_uri, r.vfx_uri, out.vfx_uri, entity_name, "particle_emitter.vfx_uri", fmt_str, conflicts);
    merge_field_3way(b.looping, l.looping, r.looping, out.looping, entity_name, "particle_emitter.looping", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "particle_emitter.enabled", fmt_bool, conflicts);
    merge_field_3way(b.use_gpu_compute, l.use_gpu_compute, r.use_gpu_compute, out.use_gpu_compute, entity_name, "particle_emitter.use_gpu_compute", fmt_bool, conflicts);
}

void merge_terrain_3way(const SceneTerrain& b,
                        const SceneTerrain& l,
                        const SceneTerrain& r,
                        SceneTerrain& out,
                        std::string_view entity_name,
                        std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.heightmap_uri, l.heightmap_uri, r.heightmap_uri, out.heightmap_uri, entity_name, "terrain.heightmap_uri", fmt_str, conflicts);
    merge_field_3way(b.width, l.width, r.width, out.width, entity_name, "terrain.width", fmt_u32, conflicts);
    merge_field_3way(b.depth, l.depth, r.depth, out.depth, entity_name, "terrain.depth", fmt_u32, conflicts);
    merge_field_3way(b.world_size_x, l.world_size_x, r.world_size_x, out.world_size_x, entity_name, "terrain.world_size_x", fmt_f, conflicts);
    merge_field_3way(b.world_size_z, l.world_size_z, r.world_size_z, out.world_size_z, entity_name, "terrain.world_size_z", fmt_f, conflicts);
    merge_field_3way(b.height_scale, l.height_scale, r.height_scale, out.height_scale, entity_name, "terrain.height_scale", fmt_f, conflicts);
    merge_field_3way(b.procedural_seed, l.procedural_seed, r.procedural_seed, out.procedural_seed, entity_name, "terrain.procedural_seed", fmt_u32, conflicts);
    merge_field_3way(b.procedural_octaves, l.procedural_octaves, r.procedural_octaves, out.procedural_octaves, entity_name, "terrain.procedural_octaves", fmt_u32, conflicts);
    merge_field_3way(b.procedural_frequency, l.procedural_frequency, r.procedural_frequency, out.procedural_frequency, entity_name, "terrain.procedural_frequency", fmt_f, conflicts);
    merge_field_3way(b.procedural_lacunarity, l.procedural_lacunarity, r.procedural_lacunarity, out.procedural_lacunarity, entity_name, "terrain.procedural_lacunarity", fmt_f, conflicts);
    merge_field_3way(b.procedural_gain, l.procedural_gain, r.procedural_gain, out.procedural_gain, entity_name, "terrain.procedural_gain", fmt_f, conflicts);
    merge_field_3way(b.procedural_ridge, l.procedural_ridge, r.procedural_ridge, out.procedural_ridge, entity_name, "terrain.procedural_ridge", fmt_f, conflicts);
    merge_field_3way(b.flat_center_radius, l.flat_center_radius, r.flat_center_radius, out.flat_center_radius, entity_name, "terrain.flat_center_radius", fmt_f, conflicts);
    merge_field_3way(b.flat_center_blend, l.flat_center_blend, r.flat_center_blend, out.flat_center_blend, entity_name, "terrain.flat_center_blend", fmt_f, conflicts);
    merge_field_3way(b.flat_center_height, l.flat_center_height, r.flat_center_height, out.flat_center_height, entity_name, "terrain.flat_center_height", fmt_f, conflicts);
    merge_field_3way(b.flat_center_xz, l.flat_center_xz, r.flat_center_xz, out.flat_center_xz, entity_name, "terrain.flat_center_xz", fmt_f2, conflicts);
    merge_field_3way(b.rock_slope_deg, l.rock_slope_deg, r.rock_slope_deg, out.rock_slope_deg, entity_name, "terrain.rock_slope_deg", fmt_f, conflicts);
    merge_field_3way(b.snow_height_frac, l.snow_height_frac, r.snow_height_frac, out.snow_height_frac, entity_name, "terrain.snow_height_frac", fmt_f, conflicts);
    merge_field_3way(b.dirt_height_frac, l.dirt_height_frac, r.dirt_height_frac, out.dirt_height_frac, entity_name, "terrain.dirt_height_frac", fmt_f, conflicts);
    merge_field_3way(b.layer_albedo, l.layer_albedo, r.layer_albedo, out.layer_albedo, entity_name, "terrain.layer_albedo", fmt_f3_arr<4>, conflicts);
    merge_field_3way(b.layer_roughness, l.layer_roughness, r.layer_roughness, out.layer_roughness, entity_name, "terrain.layer_roughness", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.layer_metallic, l.layer_metallic, r.layer_metallic, out.layer_metallic, entity_name, "terrain.layer_metallic", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.layer_tiling, l.layer_tiling, r.layer_tiling, out.layer_tiling, entity_name, "terrain.layer_tiling", fmt_f_arr<4>, conflicts);
    merge_field_3way(b.layer_albedo_uri, l.layer_albedo_uri, r.layer_albedo_uri, out.layer_albedo_uri, entity_name, "terrain.layer_albedo_uri", fmt_str_arr<4>, conflicts);
    merge_field_3way(b.lod_max_depth, l.lod_max_depth, r.lod_max_depth, out.lod_max_depth, entity_name, "terrain.lod_max_depth", fmt_u32, conflicts);
    merge_field_3way(b.leaf_grid_cells, l.leaf_grid_cells, r.leaf_grid_cells, out.leaf_grid_cells, entity_name, "terrain.leaf_grid_cells", fmt_u32, conflicts);
    merge_field_3way(b.lod_distance_scale, l.lod_distance_scale, r.lod_distance_scale, out.lod_distance_scale, entity_name, "terrain.lod_distance_scale", fmt_f, conflicts);
    merge_field_3way(b.geometric_error_threshold, l.geometric_error_threshold, r.geometric_error_threshold, out.geometric_error_threshold, entity_name, "terrain.geometric_error_threshold", fmt_f, conflicts);
    merge_field_3way(b.skirt_depth, l.skirt_depth, r.skirt_depth, out.skirt_depth, entity_name, "terrain.skirt_depth", fmt_f, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, entity_name, "terrain.visible", fmt_bool, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, entity_name, "terrain.cast_shadows", fmt_bool, conflicts);
    merge_field_3way(b.enable_collider, l.enable_collider, r.enable_collider, out.enable_collider, entity_name, "terrain.enable_collider", fmt_bool, conflicts);
}

void merge_foliage_layer_3way(const SceneFoliageLayer& b,
                              const SceneFoliageLayer& l,
                              const SceneFoliageLayer& r,
                              SceneFoliageLayer& out,
                              std::string_view entity_name,
                              std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    const std::string pfx = "foliage.layers." + b.name + ".";
    merge_field_3way(b.mesh, l.mesh, r.mesh, out.mesh, entity_name, pfx + "mesh", fmt_str, conflicts);
    merge_field_3way(b.albedo, l.albedo, r.albedo, out.albedo, entity_name, pfx + "albedo", fmt_f4, conflicts);
    merge_field_3way(b.roughness, l.roughness, r.roughness, out.roughness, entity_name, pfx + "roughness", fmt_f, conflicts);
    merge_field_3way(b.metallic, l.metallic, r.metallic, out.metallic, entity_name, pfx + "metallic", fmt_f, conflicts);
    merge_field_3way(b.alpha_cutoff, l.alpha_cutoff, r.alpha_cutoff, out.alpha_cutoff, entity_name, pfx + "alpha_cutoff", fmt_f, conflicts);
    merge_field_3way(b.albedo_tex, l.albedo_tex, r.albedo_tex, out.albedo_tex, entity_name, pfx + "albedo_tex", fmt_str, conflicts);
    merge_field_3way(b.placement_mode, l.placement_mode, r.placement_mode, out.placement_mode, entity_name, pfx + "placement_mode", fmt_u8, conflicts);
    merge_field_3way(b.min_spacing, l.min_spacing, r.min_spacing, out.min_spacing, entity_name, pfx + "min_spacing", fmt_f, conflicts);
    merge_field_3way(b.density_scale, l.density_scale, r.density_scale, out.density_scale, entity_name, pfx + "density_scale", fmt_f, conflicts);
    merge_field_3way(b.min_height, l.min_height, r.min_height, out.min_height, entity_name, pfx + "min_height", fmt_f, conflicts);
    merge_field_3way(b.max_height, l.max_height, r.max_height, out.max_height, entity_name, pfx + "max_height", fmt_f, conflicts);
    merge_field_3way(b.max_slope_deg, l.max_slope_deg, r.max_slope_deg, out.max_slope_deg, entity_name, pfx + "max_slope_deg", fmt_f, conflicts);
    merge_field_3way(b.splat_layer, l.splat_layer, r.splat_layer, out.splat_layer, entity_name, pfx + "splat_layer", fmt_i32, conflicts);
    merge_field_3way(b.min_splat_weight, l.min_splat_weight, r.min_splat_weight, out.min_splat_weight, entity_name, pfx + "min_splat_weight", fmt_f, conflicts);
    merge_field_3way(b.min_scale, l.min_scale, r.min_scale, out.min_scale, entity_name, pfx + "min_scale", fmt_f, conflicts);
    merge_field_3way(b.max_scale, l.max_scale, r.max_scale, out.max_scale, entity_name, pfx + "max_scale", fmt_f, conflicts);
    merge_field_3way(b.align_to_normal, l.align_to_normal, r.align_to_normal, out.align_to_normal, entity_name, pfx + "align_to_normal", fmt_f, conflicts);
    merge_field_3way(b.wind_strength, l.wind_strength, r.wind_strength, out.wind_strength, entity_name, pfx + "wind_strength", fmt_f, conflicts);
    merge_field_3way(b.wind_frequency, l.wind_frequency, r.wind_frequency, out.wind_frequency, entity_name, pfx + "wind_frequency", fmt_f, conflicts);
    merge_field_3way(b.cull_distance, l.cull_distance, r.cull_distance, out.cull_distance, entity_name, pfx + "cull_distance", fmt_f, conflicts);
    merge_field_3way(b.seed, l.seed, r.seed, out.seed, entity_name, pfx + "seed", fmt_u32, conflicts);
    merge_field_3way(b.max_instances, l.max_instances, r.max_instances, out.max_instances, entity_name, pfx + "max_instances", fmt_u32, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, entity_name, pfx + "cast_shadows", fmt_bool, conflicts);
    merge_field_3way(b.double_sided, l.double_sided, r.double_sided, out.double_sided, entity_name, pfx + "double_sided", fmt_bool, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, entity_name, pfx + "visible", fmt_bool, conflicts);
    auto fmt_boxes = [](const std::vector<SceneFoliageExclusionBox>& v) {
        return std::format("{} exclusion box(es)", v.size());
    };
    merge_field_3way(b.exclusion_boxes, l.exclusion_boxes, r.exclusion_boxes, out.exclusion_boxes, entity_name, pfx + "exclusion_boxes", fmt_boxes, conflicts);
    merge_field_3way(b.density_map_width, l.density_map_width, r.density_map_width, out.density_map_width, entity_name, pfx + "density_map_width", fmt_u32, conflicts);
    merge_field_3way(b.density_map_height, l.density_map_height, r.density_map_height, out.density_map_height, entity_name, pfx + "density_map_height", fmt_u32, conflicts);
    auto fmt_dmap = [](const std::vector<float>& v) {
        return std::format("{} density sample(s)", v.size());
    };
    merge_field_3way(b.density_map_values, l.density_map_values, r.density_map_values, out.density_map_values, entity_name, pfx + "density_map_values", fmt_dmap, conflicts);
}

void merge_foliage_3way(const SceneFoliage& b,
                        const SceneFoliage& l,
                        const SceneFoliage& r,
                        SceneFoliage& out,
                        std::string_view entity_name,
                        std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.foliage_uri, l.foliage_uri, r.foliage_uri, out.foliage_uri, entity_name, "foliage.foliage_uri", fmt_str, conflicts);
    merge_field_3way(b.terrain_entity, l.terrain_entity, r.terrain_entity, out.terrain_entity, entity_name, "foliage.terrain_entity", fmt_str, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, entity_name, "foliage.visible", fmt_bool, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, entity_name, "foliage.cast_shadows", fmt_bool, conflicts);
    merge_field_3way(b.global_wind_strength, l.global_wind_strength, r.global_wind_strength, out.global_wind_strength, entity_name, "foliage.global_wind_strength", fmt_f, conflicts);
    merge_field_3way(b.global_cull_scale, l.global_cull_scale, r.global_cull_scale, out.global_cull_scale, entity_name, "foliage.global_cull_scale", fmt_f, conflicts);

    std::unordered_map<std::string, size_t> b_idx, l_idx, r_idx;
    std::vector<std::string> names;
    std::unordered_set<std::string> seen;
    auto reg = [&](const std::vector<SceneFoliageLayer>& vec, std::unordered_map<std::string, size_t>& m) {
        for (size_t i = 0u; i < vec.size(); ++i) {
            m.emplace(vec[i].name, i);
            if (seen.insert(vec[i].name).second) names.push_back(vec[i].name);
        }
    };
    reg(b.layers, b_idx);
    reg(l.layers, l_idx);
    reg(r.layers, r_idx);

    for (const std::string& lname : names) {
        const auto bit = b_idx.find(lname);
        const auto lit = l_idx.find(lname);
        const auto rit = r_idx.find(lname);
        const bool in_b = (bit != b_idx.end());
        const bool in_l = (lit != l_idx.end());
        const bool in_r = (rit != r_idx.end());
        const std::string field_lbl = "foliage.layers." + lname;
        if (in_b && in_l && in_r) {
            SceneFoliageLayer merged{};
            merge_foliage_layer_3way(b.layers[bit->second], l.layers[lit->second], r.layers[rit->second],
                                     merged, entity_name, conflicts);
            out.layers.push_back(std::move(merged));
        } else if (in_b && in_l && !in_r) {
            if (l.layers[lit->second] != b.layers[bit->second]) {
                conflicts.push_back(SceneMergeConflict{std::string(entity_name), field_lbl, "<present>", "<modified>", "<deleted>"});
                out.layers.push_back(l.layers[lit->second]);
            }
        } else if (in_b && !in_l && in_r) {
            if (r.layers[rit->second] != b.layers[bit->second]) {
                conflicts.push_back(SceneMergeConflict{std::string(entity_name), field_lbl, "<present>", "<deleted>", "<modified>"});
            }
        } else if (!in_b && in_l && !in_r) {
            out.layers.push_back(l.layers[lit->second]);
        } else if (!in_b && !in_l && in_r) {
            out.layers.push_back(r.layers[rit->second]);
        } else if (!in_b && in_l && in_r) {
            if (l.layers[lit->second] != r.layers[rit->second]) {
                conflicts.push_back(SceneMergeConflict{std::string(entity_name), field_lbl, "<absent>", "<added_local>", "<added_remote>"});
            }
            out.layers.push_back(l.layers[lit->second]);
        }
    }
}

void merge_cloth_3way(const SceneCloth& b,
                      const SceneCloth& l,
                      const SceneCloth& r,
                      SceneCloth& out,
                      std::string_view entity_name,
                      std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.cols, l.cols, r.cols, out.cols, entity_name, "cloth.cols", fmt_u32, conflicts);
    merge_field_3way(b.rows, l.rows, r.rows, out.rows, entity_name, "cloth.rows", fmt_u32, conflicts);
    merge_field_3way(b.width, l.width, r.width, out.width, entity_name, "cloth.width", fmt_f, conflicts);
    merge_field_3way(b.height, l.height, r.height, out.height, entity_name, "cloth.height", fmt_f, conflicts);
    merge_field_3way(b.bottom_width, l.bottom_width, r.bottom_width, out.bottom_width, entity_name, "cloth.bottom_width", fmt_f, conflicts);
    merge_field_3way(b.pin_mode, l.pin_mode, r.pin_mode, out.pin_mode, entity_name, "cloth.pin_mode", fmt_u8, conflicts);
    merge_field_3way(b.stretch_compliance, l.stretch_compliance, r.stretch_compliance, out.stretch_compliance, entity_name, "cloth.stretch_compliance", fmt_f, conflicts);
    merge_field_3way(b.shear_compliance, l.shear_compliance, r.shear_compliance, out.shear_compliance, entity_name, "cloth.shear_compliance", fmt_f, conflicts);
    merge_field_3way(b.bend_compliance, l.bend_compliance, r.bend_compliance, out.bend_compliance, entity_name, "cloth.bend_compliance", fmt_f, conflicts);
    merge_field_3way(b.tether_max_stretch, l.tether_max_stretch, r.tether_max_stretch, out.tether_max_stretch, entity_name, "cloth.tether_max_stretch", fmt_f, conflicts);
    merge_field_3way(b.damping, l.damping, r.damping, out.damping, entity_name, "cloth.damping", fmt_f, conflicts);
    merge_field_3way(b.drag_coeff, l.drag_coeff, r.drag_coeff, out.drag_coeff, entity_name, "cloth.drag_coeff", fmt_f, conflicts);
    merge_field_3way(b.lift_coeff, l.lift_coeff, r.lift_coeff, out.lift_coeff, entity_name, "cloth.lift_coeff", fmt_f, conflicts);
    merge_field_3way(b.wind_velocity, l.wind_velocity, r.wind_velocity, out.wind_velocity, entity_name, "cloth.wind_velocity", fmt_f3, conflicts);
    merge_field_3way(b.wind_turbulence, l.wind_turbulence, r.wind_turbulence, out.wind_turbulence, entity_name, "cloth.wind_turbulence", fmt_f, conflicts);
    merge_field_3way(b.gravity_scale, l.gravity_scale, r.gravity_scale, out.gravity_scale, entity_name, "cloth.gravity_scale", fmt_f, conflicts);
    merge_field_3way(b.friction, l.friction, r.friction, out.friction, entity_name, "cloth.friction", fmt_f, conflicts);
    merge_field_3way(b.half_thickness, l.half_thickness, r.half_thickness, out.half_thickness, entity_name, "cloth.half_thickness", fmt_f, conflicts);
    merge_field_3way(b.substeps, l.substeps, r.substeps, out.substeps, entity_name, "cloth.substeps", fmt_u32, conflicts);
    merge_field_3way(b.solver_iterations, l.solver_iterations, r.solver_iterations, out.solver_iterations, entity_name, "cloth.solver_iterations", fmt_u32, conflicts);
    merge_field_3way(b.enable_self_collision, l.enable_self_collision, r.enable_self_collision, out.enable_self_collision, entity_name, "cloth.enable_self_collision", fmt_bool, conflicts);
    merge_field_3way(b.self_collision_thickness, l.self_collision_thickness, r.self_collision_thickness, out.self_collision_thickness, entity_name, "cloth.self_collision_thickness", fmt_f, conflicts);
    merge_field_3way(b.enable_tearing, l.enable_tearing, r.enable_tearing, out.enable_tearing, entity_name, "cloth.enable_tearing", fmt_bool, conflicts);
    merge_field_3way(b.tear_strain_threshold, l.tear_strain_threshold, r.tear_strain_threshold, out.tear_strain_threshold, entity_name, "cloth.tear_strain_threshold", fmt_f, conflicts);
    merge_field_3way(b.skeleton_entity, l.skeleton_entity, r.skeleton_entity, out.skeleton_entity, entity_name, "cloth.skeleton_entity", fmt_str, conflicts);
    merge_field_3way(b.attach_bone, l.attach_bone, r.attach_bone, out.attach_bone, entity_name, "cloth.attach_bone", fmt_str, conflicts);
    merge_field_3way(b.attach_offset, l.attach_offset, r.attach_offset, out.attach_offset, entity_name, "cloth.attach_offset", fmt_f3, conflicts);
    merge_field_3way(b.collide_with_physics_world, l.collide_with_physics_world, r.collide_with_physics_world, out.collide_with_physics_world, entity_name, "cloth.collide_with_physics_world", fmt_bool, conflicts);
    merge_field_3way(b.collide_with_ground, l.collide_with_ground, r.collide_with_ground, out.collide_with_ground, entity_name, "cloth.collide_with_ground", fmt_bool, conflicts);
    merge_field_3way(b.ground_y, l.ground_y, r.ground_y, out.ground_y, entity_name, "cloth.ground_y", fmt_f, conflicts);
    merge_field_3way(b.has_body_capsule, l.has_body_capsule, r.has_body_capsule, out.has_body_capsule, entity_name, "cloth.has_body_capsule", fmt_bool, conflicts);
    merge_field_3way(b.capsule_entity, l.capsule_entity, r.capsule_entity, out.capsule_entity, entity_name, "cloth.capsule_entity", fmt_str, conflicts);
    merge_field_3way(b.capsule_a, l.capsule_a, r.capsule_a, out.capsule_a, entity_name, "cloth.capsule_a", fmt_f3, conflicts);
    merge_field_3way(b.capsule_b, l.capsule_b, r.capsule_b, out.capsule_b, entity_name, "cloth.capsule_b", fmt_f3, conflicts);
    merge_field_3way(b.capsule_radius, l.capsule_radius, r.capsule_radius, out.capsule_radius, entity_name, "cloth.capsule_radius", fmt_f, conflicts);
    merge_field_3way(b.use_gpu_compute, l.use_gpu_compute, r.use_gpu_compute, out.use_gpu_compute, entity_name, "cloth.use_gpu_compute", fmt_bool, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, entity_name, "cloth.visible", fmt_bool, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, entity_name, "cloth.cast_shadows", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "cloth.enabled", fmt_bool, conflicts);
}

void merge_hair_3way(const SceneHair& b,
                     const SceneHair& l,
                     const SceneHair& r,
                     SceneHair& out,
                     std::string_view entity_name,
                     std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.guide_strand_count, l.guide_strand_count, r.guide_strand_count, out.guide_strand_count, entity_name, "hair.guide_strand_count", fmt_u32, conflicts);
    merge_field_3way(b.points_per_strand, l.points_per_strand, r.points_per_strand, out.points_per_strand, entity_name, "hair.points_per_strand", fmt_u32, conflicts);
    merge_field_3way(b.child_strands_per_guide, l.child_strands_per_guide, r.child_strands_per_guide, out.child_strands_per_guide, entity_name, "hair.child_strands_per_guide", fmt_u32, conflicts);
    merge_field_3way(b.spline_subdivisions, l.spline_subdivisions, r.spline_subdivisions, out.spline_subdivisions, entity_name, "hair.spline_subdivisions", fmt_u32, conflicts);
    merge_field_3way(b.strand_length, l.strand_length, r.strand_length, out.strand_length, entity_name, "hair.strand_length", fmt_f, conflicts);
    merge_field_3way(b.root_width, l.root_width, r.root_width, out.root_width, entity_name, "hair.root_width", fmt_f, conflicts);
    merge_field_3way(b.tip_width, l.tip_width, r.tip_width, out.tip_width, entity_name, "hair.tip_width", fmt_f, conflicts);
    merge_field_3way(b.scalp_radius, l.scalp_radius, r.scalp_radius, out.scalp_radius, entity_name, "hair.scalp_radius", fmt_f, conflicts);
    merge_field_3way(b.clump_radius, l.clump_radius, r.clump_radius, out.clump_radius, entity_name, "hair.clump_radius", fmt_f, conflicts);
    merge_field_3way(b.frizz_amplitude, l.frizz_amplitude, r.frizz_amplitude, out.frizz_amplitude, entity_name, "hair.frizz_amplitude", fmt_f, conflicts);
    merge_field_3way(b.stretch_compliance, l.stretch_compliance, r.stretch_compliance, out.stretch_compliance, entity_name, "hair.stretch_compliance", fmt_f, conflicts);
    merge_field_3way(b.bend_compliance, l.bend_compliance, r.bend_compliance, out.bend_compliance, entity_name, "hair.bend_compliance", fmt_f, conflicts);
    merge_field_3way(b.lra_max_stretch, l.lra_max_stretch, r.lra_max_stretch, out.lra_max_stretch, entity_name, "hair.lra_max_stretch", fmt_f, conflicts);
    merge_field_3way(b.damping, l.damping, r.damping, out.damping, entity_name, "hair.damping", fmt_f, conflicts);
    merge_field_3way(b.friction, l.friction, r.friction, out.friction, entity_name, "hair.friction", fmt_f, conflicts);
    merge_field_3way(b.wind_velocity, l.wind_velocity, r.wind_velocity, out.wind_velocity, entity_name, "hair.wind_velocity", fmt_f3, conflicts);
    merge_field_3way(b.wind_turbulence, l.wind_turbulence, r.wind_turbulence, out.wind_turbulence, entity_name, "hair.wind_turbulence", fmt_f, conflicts);
    merge_field_3way(b.gravity_scale, l.gravity_scale, r.gravity_scale, out.gravity_scale, entity_name, "hair.gravity_scale", fmt_f, conflicts);
    merge_field_3way(b.substeps, l.substeps, r.substeps, out.substeps, entity_name, "hair.substeps", fmt_u32, conflicts);
    merge_field_3way(b.solver_iterations, l.solver_iterations, r.solver_iterations, out.solver_iterations, entity_name, "hair.solver_iterations", fmt_u32, conflicts);
    merge_field_3way(b.seed, l.seed, r.seed, out.seed, entity_name, "hair.seed", fmt_u32, conflicts);
    merge_field_3way(b.root_color, l.root_color, r.root_color, out.root_color, entity_name, "hair.root_color", fmt_f3, conflicts);
    merge_field_3way(b.tip_color, l.tip_color, r.tip_color, out.tip_color, entity_name, "hair.tip_color", fmt_f3, conflicts);
    merge_field_3way(b.roughness, l.roughness, r.roughness, out.roughness, entity_name, "hair.roughness", fmt_f, conflicts);
    merge_field_3way(b.azimuthal_roughness, l.azimuthal_roughness, r.azimuthal_roughness, out.azimuthal_roughness, entity_name, "hair.azimuthal_roughness", fmt_f, conflicts);
    merge_field_3way(b.shift_deg, l.shift_deg, r.shift_deg, out.shift_deg, entity_name, "hair.shift_deg", fmt_f, conflicts);
    merge_field_3way(b.specular_intensity, l.specular_intensity, r.specular_intensity, out.specular_intensity, entity_name, "hair.specular_intensity", fmt_f, conflicts);
    merge_field_3way(b.secondary_specular_intensity, l.secondary_specular_intensity, r.secondary_specular_intensity, out.secondary_specular_intensity, entity_name, "hair.secondary_specular_intensity", fmt_f, conflicts);
    merge_field_3way(b.transmission_intensity, l.transmission_intensity, r.transmission_intensity, out.transmission_intensity, entity_name, "hair.transmission_intensity", fmt_f, conflicts);
    merge_field_3way(b.root_ao, l.root_ao, r.root_ao, out.root_ao, entity_name, "hair.root_ao", fmt_f, conflicts);
    merge_field_3way(b.skeleton_entity, l.skeleton_entity, r.skeleton_entity, out.skeleton_entity, entity_name, "hair.skeleton_entity", fmt_str, conflicts);
    merge_field_3way(b.scalp_bone, l.scalp_bone, r.scalp_bone, out.scalp_bone, entity_name, "hair.scalp_bone", fmt_str, conflicts);
    merge_field_3way(b.scalp_offset, l.scalp_offset, r.scalp_offset, out.scalp_offset, entity_name, "hair.scalp_offset", fmt_f3, conflicts);
    merge_field_3way(b.has_head_capsule, l.has_head_capsule, r.has_head_capsule, out.has_head_capsule, entity_name, "hair.has_head_capsule", fmt_bool, conflicts);
    merge_field_3way(b.head_capsule_a, l.head_capsule_a, r.head_capsule_a, out.head_capsule_a, entity_name, "hair.head_capsule_a", fmt_f3, conflicts);
    merge_field_3way(b.head_capsule_b, l.head_capsule_b, r.head_capsule_b, out.head_capsule_b, entity_name, "hair.head_capsule_b", fmt_f3, conflicts);
    merge_field_3way(b.head_capsule_radius, l.head_capsule_radius, r.head_capsule_radius, out.head_capsule_radius, entity_name, "hair.head_capsule_radius", fmt_f, conflicts);
    merge_field_3way(b.has_shoulder_capsule, l.has_shoulder_capsule, r.has_shoulder_capsule, out.has_shoulder_capsule, entity_name, "hair.has_shoulder_capsule", fmt_bool, conflicts);
    merge_field_3way(b.shoulder_capsule_a, l.shoulder_capsule_a, r.shoulder_capsule_a, out.shoulder_capsule_a, entity_name, "hair.shoulder_capsule_a", fmt_f3, conflicts);
    merge_field_3way(b.shoulder_capsule_b, l.shoulder_capsule_b, r.shoulder_capsule_b, out.shoulder_capsule_b, entity_name, "hair.shoulder_capsule_b", fmt_f3, conflicts);
    merge_field_3way(b.shoulder_capsule_radius, l.shoulder_capsule_radius, r.shoulder_capsule_radius, out.shoulder_capsule_radius, entity_name, "hair.shoulder_capsule_radius", fmt_f, conflicts);
    merge_field_3way(b.use_gpu_compute, l.use_gpu_compute, r.use_gpu_compute, out.use_gpu_compute, entity_name, "hair.use_gpu_compute", fmt_bool, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, entity_name, "hair.visible", fmt_bool, conflicts);
    merge_field_3way(b.cast_shadows, l.cast_shadows, r.cast_shadows, out.cast_shadows, entity_name, "hair.cast_shadows", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "hair.enabled", fmt_bool, conflicts);
}

void merge_atmosphere_3way(const SceneAtmosphere& b,
                           const SceneAtmosphere& l,
                           const SceneAtmosphere& r,
                           SceneAtmosphere& out,
                           std::string_view entity_name,
                           std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.planet_radius_km, l.planet_radius_km, r.planet_radius_km, out.planet_radius_km, entity_name, "atmosphere.planet_radius_km", fmt_f, conflicts);
    merge_field_3way(b.atmosphere_height_km, l.atmosphere_height_km, r.atmosphere_height_km, out.atmosphere_height_km, entity_name, "atmosphere.atmosphere_height_km", fmt_f, conflicts);
    merge_field_3way(b.rayleigh_scattering_km, l.rayleigh_scattering_km, r.rayleigh_scattering_km, out.rayleigh_scattering_km, entity_name, "atmosphere.rayleigh_scattering_km", fmt_f3, conflicts);
    merge_field_3way(b.rayleigh_scale_height_km, l.rayleigh_scale_height_km, r.rayleigh_scale_height_km, out.rayleigh_scale_height_km, entity_name, "atmosphere.rayleigh_scale_height_km", fmt_f, conflicts);
    merge_field_3way(b.mie_scattering_km, l.mie_scattering_km, r.mie_scattering_km, out.mie_scattering_km, entity_name, "atmosphere.mie_scattering_km", fmt_f, conflicts);
    merge_field_3way(b.mie_absorption_km, l.mie_absorption_km, r.mie_absorption_km, out.mie_absorption_km, entity_name, "atmosphere.mie_absorption_km", fmt_f, conflicts);
    merge_field_3way(b.mie_scale_height_km, l.mie_scale_height_km, r.mie_scale_height_km, out.mie_scale_height_km, entity_name, "atmosphere.mie_scale_height_km", fmt_f, conflicts);
    merge_field_3way(b.mie_anisotropy, l.mie_anisotropy, r.mie_anisotropy, out.mie_anisotropy, entity_name, "atmosphere.mie_anisotropy", fmt_f, conflicts);
    merge_field_3way(b.ozone_absorption_km, l.ozone_absorption_km, r.ozone_absorption_km, out.ozone_absorption_km, entity_name, "atmosphere.ozone_absorption_km", fmt_f3, conflicts);
    merge_field_3way(b.ozone_center_altitude_km, l.ozone_center_altitude_km, r.ozone_center_altitude_km, out.ozone_center_altitude_km, entity_name, "atmosphere.ozone_center_altitude_km", fmt_f, conflicts);
    merge_field_3way(b.ozone_half_width_km, l.ozone_half_width_km, r.ozone_half_width_km, out.ozone_half_width_km, entity_name, "atmosphere.ozone_half_width_km", fmt_f, conflicts);
    merge_field_3way(b.ground_albedo, l.ground_albedo, r.ground_albedo, out.ground_albedo, entity_name, "atmosphere.ground_albedo", fmt_f3, conflicts);
    merge_field_3way(b.sun_angular_radius_deg, l.sun_angular_radius_deg, r.sun_angular_radius_deg, out.sun_angular_radius_deg, entity_name, "atmosphere.sun_angular_radius_deg", fmt_f, conflicts);
    merge_field_3way(b.sun_illuminance, l.sun_illuminance, r.sun_illuminance, out.sun_illuminance, entity_name, "atmosphere.sun_illuminance", fmt_f, conflicts);
    merge_field_3way(b.aerial_perspective_strength, l.aerial_perspective_strength, r.aerial_perspective_strength, out.aerial_perspective_strength, entity_name, "atmosphere.aerial_perspective_strength", fmt_f, conflicts);
    merge_field_3way(b.multi_scattering_factor, l.multi_scattering_factor, r.multi_scattering_factor, out.multi_scattering_factor, entity_name, "atmosphere.multi_scattering_factor", fmt_f, conflicts);
    merge_field_3way(b.aerial_max_distance_km, l.aerial_max_distance_km, r.aerial_max_distance_km, out.aerial_max_distance_km, entity_name, "atmosphere.aerial_max_distance_km", fmt_f, conflicts);
    merge_field_3way(b.sun_elevation_deg, l.sun_elevation_deg, r.sun_elevation_deg, out.sun_elevation_deg, entity_name, "atmosphere.sun_elevation_deg", fmt_f, conflicts);
    merge_field_3way(b.sun_azimuth_deg, l.sun_azimuth_deg, r.sun_azimuth_deg, out.sun_azimuth_deg, entity_name, "atmosphere.sun_azimuth_deg", fmt_f, conflicts);
    merge_field_3way(b.drive_directional_sun, l.drive_directional_sun, r.drive_directional_sun, out.drive_directional_sun, entity_name, "atmosphere.drive_directional_sun", fmt_bool, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "atmosphere.enabled", fmt_bool, conflicts);
}

void merge_volumetric_clouds_3way(const SceneVolumetricClouds& b,
                                  const SceneVolumetricClouds& l,
                                  const SceneVolumetricClouds& r,
                                  SceneVolumetricClouds& out,
                                  std::string_view entity_name,
                                  std::vector<SceneMergeConflict>& conflicts) {
    merge_field_3way(b.altitude_bottom_m, l.altitude_bottom_m, r.altitude_bottom_m, out.altitude_bottom_m, entity_name, "volumetric_clouds.altitude_bottom_m", fmt_f, conflicts);
    merge_field_3way(b.altitude_top_m, l.altitude_top_m, r.altitude_top_m, out.altitude_top_m, entity_name, "volumetric_clouds.altitude_top_m", fmt_f, conflicts);
    merge_field_3way(b.coverage, l.coverage, r.coverage, out.coverage, entity_name, "volumetric_clouds.coverage", fmt_f, conflicts);
    merge_field_3way(b.density, l.density, r.density, out.density, entity_name, "volumetric_clouds.density", fmt_f, conflicts);
    merge_field_3way(b.silver_lining_g0, l.silver_lining_g0, r.silver_lining_g0, out.silver_lining_g0, entity_name, "volumetric_clouds.silver_lining_g0", fmt_f, conflicts);
    merge_field_3way(b.silver_lining_g1, l.silver_lining_g1, r.silver_lining_g1, out.silver_lining_g1, entity_name, "volumetric_clouds.silver_lining_g1", fmt_f, conflicts);
    merge_field_3way(b.phase_blend, l.phase_blend, r.phase_blend, out.phase_blend, entity_name, "volumetric_clouds.phase_blend", fmt_f, conflicts);
    merge_field_3way(b.powder_strength, l.powder_strength, r.powder_strength, out.powder_strength, entity_name, "volumetric_clouds.powder_strength", fmt_f, conflicts);
    merge_field_3way(b.multi_scatter_atten, l.multi_scatter_atten, r.multi_scatter_atten, out.multi_scatter_atten, entity_name, "volumetric_clouds.multi_scatter_atten", fmt_f, conflicts);
    merge_field_3way(b.multi_scatter_contrib, l.multi_scatter_contrib, r.multi_scatter_contrib, out.multi_scatter_contrib, entity_name, "volumetric_clouds.multi_scatter_contrib", fmt_f, conflicts);
    merge_field_3way(b.multi_scatter_eccen, l.multi_scatter_eccen, r.multi_scatter_eccen, out.multi_scatter_eccen, entity_name, "volumetric_clouds.multi_scatter_eccen", fmt_f, conflicts);
    merge_field_3way(b.wind_velocity, l.wind_velocity, r.wind_velocity, out.wind_velocity, entity_name, "volumetric_clouds.wind_velocity", fmt_f3, conflicts);
    merge_field_3way(b.shadow_strength, l.shadow_strength, r.shadow_strength, out.shadow_strength, entity_name, "volumetric_clouds.shadow_strength", fmt_f, conflicts);
    merge_field_3way(b.shape_scale, l.shape_scale, r.shape_scale, out.shape_scale, entity_name, "volumetric_clouds.shape_scale", fmt_f, conflicts);
    merge_field_3way(b.detail_scale, l.detail_scale, r.detail_scale, out.detail_scale, entity_name, "volumetric_clouds.detail_scale", fmt_f, conflicts);
    merge_field_3way(b.weather_scale, l.weather_scale, r.weather_scale, out.weather_scale, entity_name, "volumetric_clouds.weather_scale", fmt_f, conflicts);
    merge_field_3way(b.temporal_blend, l.temporal_blend, r.temporal_blend, out.temporal_blend, entity_name, "volumetric_clouds.temporal_blend", fmt_f, conflicts);
    merge_field_3way(b.noise_seed, l.noise_seed, r.noise_seed, out.noise_seed, entity_name, "volumetric_clouds.noise_seed", fmt_u32, conflicts);
    merge_field_3way(b.enabled, l.enabled, r.enabled, out.enabled, entity_name, "volumetric_clouds.enabled", fmt_bool, conflicts);
}

void merge_json_value_3way(const JsonValue& b,
                           const JsonValue& l,
                           const JsonValue& r,
                           JsonValue& out,
                           std::string_view owner_name,
                           const std::string& field_path,
                           std::vector<SceneMergeConflict>& conflicts) {
    if (l == r) {
        out = l;
        return;
    }
    if (l == b) {
        out = r;
        return;
    }
    if (r == b) {
        out = l;
        return;
    }
    if (b.is_object() && l.is_object() && r.is_object()) {
        std::vector<std::string> keys;
        std::unordered_set<std::string> seen;
        auto add_keys = [&](const JsonValue& obj) {
            for (const auto& [k, _] : obj.object_val) {
                if (seen.insert(k).second) keys.push_back(k);
            }
        };
        add_keys(b);
        add_keys(l);
        add_keys(r);
        std::sort(keys.begin(), keys.end());

        out = JsonValue::make_object();
        for (const std::string& k : keys) {
            const JsonValue* bv = b.find(k);
            const JsonValue* lv = l.find(k);
            const JsonValue* rv = r.find(k);
            const std::string sub_path = field_path + "." + k;
            if (bv && lv && rv) {
                JsonValue merged_val;
                merge_json_value_3way(*bv, *lv, *rv, merged_val, owner_name, sub_path, conflicts);
                out.set(k, std::move(merged_val));
            } else if (bv && lv && !rv) {
                if (*lv != *bv) {
                    conflicts.push_back(SceneMergeConflict{
                        std::string(owner_name), sub_path, fmt_json(*bv), fmt_json(*lv), "<removed>"});
                    out.set(k, *lv);
                }
            } else if (bv && !lv && rv) {
                if (*rv != *bv) {
                    conflicts.push_back(SceneMergeConflict{
                        std::string(owner_name), sub_path, fmt_json(*bv), "<removed>", fmt_json(*rv)});
                }
            } else if (!bv && lv && !rv) {
                out.set(k, *lv);
            } else if (!bv && !lv && rv) {
                out.set(k, *rv);
            } else if (!bv && lv && rv) {
                if (*lv == *rv) {
                    out.set(k, *lv);
                } else {
                    conflicts.push_back(SceneMergeConflict{
                        std::string(owner_name), sub_path, "<absent>", fmt_json(*lv), fmt_json(*rv)});
                    out.set(k, *lv);
                }
            }
        }
        return;
    }

    out = l;
    conflicts.push_back(SceneMergeConflict{
        std::string(owner_name),
        field_path,
        fmt_json(b),
        fmt_json(l),
        fmt_json(r)
    });
}

void merge_custom_components_3way(const std::vector<std::pair<std::string, JsonValue>>& b,
                                  const std::vector<std::pair<std::string, JsonValue>>& l,
                                  const std::vector<std::pair<std::string, JsonValue>>& r,
                                  std::vector<std::pair<std::string, JsonValue>>& out,
                                  std::string_view entity_name,
                                  std::vector<SceneMergeConflict>& conflicts) {
    std::unordered_map<std::string, const JsonValue*> b_map, l_map, r_map;
    std::vector<std::string> names;
    std::unordered_set<std::string> seen;
    auto reg = [&](const std::vector<std::pair<std::string, JsonValue>>& vec,
                   std::unordered_map<std::string, const JsonValue*>& m) {
        for (const auto& [k, v] : vec) {
            m[k] = &v;
            if (seen.insert(k).second) names.push_back(k);
        }
    };
    reg(b, b_map);
    reg(l, l_map);
    reg(r, r_map);
    std::sort(names.begin(), names.end());

    out.clear();
    for (const std::string& cname : names) {
        const auto bit = b_map.find(cname);
        const auto lit = l_map.find(cname);
        const auto rit = r_map.find(cname);
        const bool in_b = (bit != b_map.end());
        const bool in_l = (lit != l_map.end());
        const bool in_r = (rit != r_map.end());
        const std::string field_path = "custom_components." + cname;

        if (in_b && in_l && in_r) {
            JsonValue merged_obj;
            merge_json_value_3way(*bit->second, *lit->second, *rit->second,
                                  merged_obj, entity_name, field_path, conflicts);
            out.emplace_back(cname, std::move(merged_obj));
        } else if (in_b && in_l && !in_r) {
            if (*lit->second != *bit->second) {
                conflicts.push_back(SceneMergeConflict{
                    std::string(entity_name), field_path, fmt_json(*bit->second), fmt_json(*lit->second), "<removed>"});
                out.emplace_back(cname, *lit->second);
            }
        } else if (in_b && !in_l && in_r) {
            if (*rit->second != *bit->second) {
                conflicts.push_back(SceneMergeConflict{
                    std::string(entity_name), field_path, fmt_json(*bit->second), "<removed>", fmt_json(*rit->second)});
            }
        } else if (!in_b && in_l && !in_r) {
            out.emplace_back(cname, *lit->second);
        } else if (!in_b && !in_l && in_r) {
            out.emplace_back(cname, *rit->second);
        } else if (!in_b && in_l && in_r) {
            if (*lit->second == *rit->second) {
                out.emplace_back(cname, *lit->second);
            } else {
                conflicts.push_back(SceneMergeConflict{
                    std::string(entity_name), field_path, "<absent>", fmt_json(*lit->second), fmt_json(*rit->second)});
                out.emplace_back(cname, *lit->second);
            }
        }
    }
}

std::string override_merge_key(const PrefabOverride& ov) {
    std::string id_part = ov.target_local_id.is_valid() ? ov.target_local_id.to_string() : std::string{};
    return id_part + "\x1f" + ov.target_path + "\x1f" + ov.field_path;
}

std::string override_field_label(const PrefabOverride& ov) {
    const std::string target = !ov.target_path.empty()
        ? ov.target_path
        : (ov.target_local_id.is_valid() ? ov.target_local_id.to_string() : std::string("<root>"));
    return "override:" + target + "." + ov.field_path;
}

std::string fmt_override(const PrefabOverride& ov) {
    if (ov.remove_component) {
        return "<remove_component>";
    }
    return fmt_json(ov.value);
}

void merge_prefab_overrides_3way(const std::vector<PrefabOverride>& b,
                                 const std::vector<PrefabOverride>& l,
                                 const std::vector<PrefabOverride>& r,
                                 std::vector<PrefabOverride>& out,
                                 std::string_view owner_name,
                                 std::vector<SceneMergeConflict>& conflicts) {
    std::unordered_map<std::string, size_t> b_idx, l_idx, r_idx;
    std::vector<std::string> ordered_keys;
    std::unordered_set<std::string> seen;
    auto reg = [&](const std::vector<PrefabOverride>& vec, std::unordered_map<std::string, size_t>& m) {
        for (size_t i = 0u; i < vec.size(); ++i) {
            const std::string k = override_merge_key(vec[i]);
            m[k] = i;
            if (seen.insert(k).second) ordered_keys.push_back(k);
        }
    };
    reg(b, b_idx);
    reg(l, l_idx);
    reg(r, r_idx);

    out.clear();
    for (const std::string& k : ordered_keys) {
        const auto bit = b_idx.find(k);
        const auto lit = l_idx.find(k);
        const auto rit = r_idx.find(k);
        const bool in_b = (bit != b_idx.end());
        const bool in_l = (lit != l_idx.end());
        const bool in_r = (rit != r_idx.end());

        if (in_b && in_l && in_r) {
            const PrefabOverride& bo = b[bit->second];
            const PrefabOverride& lo = l[lit->second];
            const PrefabOverride& ro = r[rit->second];
            if (lo == ro) {
                out.push_back(lo);
            } else if (lo == bo) {
                out.push_back(ro);
            } else if (ro == bo) {
                out.push_back(lo);
            } else {
                conflicts.push_back(SceneMergeConflict{
                    std::string(owner_name),
                    override_field_label(bo),
                    fmt_override(bo),
                    fmt_override(lo),
                    fmt_override(ro)
                });
                out.push_back(lo);
            }
        } else if (in_b && in_l && !in_r) {
            const PrefabOverride& bo = b[bit->second];
            const PrefabOverride& lo = l[lit->second];
            if (lo != bo) {
                conflicts.push_back(SceneMergeConflict{
                    std::string(owner_name),
                    override_field_label(bo),
                    fmt_override(bo),
                    fmt_override(lo),
                    "<removed>"
                });
                out.push_back(lo);
            }
        } else if (in_b && !in_l && in_r) {
            const PrefabOverride& bo = b[bit->second];
            const PrefabOverride& ro = r[rit->second];
            if (ro != bo) {
                conflicts.push_back(SceneMergeConflict{
                    std::string(owner_name),
                    override_field_label(bo),
                    fmt_override(bo),
                    "<removed>",
                    fmt_override(ro)
                });
            }
        } else if (!in_b && in_l && !in_r) {
            out.push_back(l[lit->second]);
        } else if (!in_b && !in_l && in_r) {
            out.push_back(r[rit->second]);
        } else if (!in_b && in_l && in_r) {
            const PrefabOverride& lo = l[lit->second];
            const PrefabOverride& ro = r[rit->second];
            if (lo == ro) {
                out.push_back(lo);
            } else {
                conflicts.push_back(SceneMergeConflict{
                    std::string(owner_name),
                    override_field_label(lo),
                    "<absent>",
                    fmt_override(lo),
                    fmt_override(ro)
                });
                out.push_back(lo);
            }
        }
    }
}

void merge_entity_3way(const SceneEntity& b,
                       const SceneEntity& l,
                       const SceneEntity& r,
                       SceneEntity& out,
                       std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    if (l.id == r.id) {
        out.id = l.id;
    } else if (l.id == b.id) {
        out.id = r.id;
    } else if (r.id == b.id) {
        out.id = l.id;
    } else {
        out.id = l.id.is_valid() ? l.id : r.id;
    }

    const std::string_view owner = b.name;
    merge_field_3way(b.parent, l.parent, r.parent, out.parent, owner, "parent", fmt_str, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.rot, l.rot, r.rot, out.rot, owner, "rot", fmt_f3, conflicts);
    merge_field_3way(b.scale, l.scale, r.scale, out.scale, owner, "scale", fmt_f3, conflicts);
    merge_field_3way(b.mesh, l.mesh, r.mesh, out.mesh, owner, "mesh", fmt_str, conflicts);
    merge_field_3way(b.material_graph_uri, l.material_graph_uri, r.material_graph_uri, out.material_graph_uri, owner, "material_graph_uri", fmt_str, conflicts);
    merge_field_3way(b.visible, l.visible, r.visible, out.visible, owner, "visible", fmt_bool, conflicts);

    merge_optional_struct_3way(b.material, l.material, r.material, out.material, owner, "material", merge_material_3way, conflicts);
    merge_optional_struct_3way(b.physics, l.physics, r.physics, out.physics, owner, "physics", merge_physics_3way, conflicts);
    merge_optional_struct_3way(b.script, l.script, r.script, out.script, owner, "script", merge_script_3way, conflicts);
    merge_optional_struct_3way(b.character_controller, l.character_controller, r.character_controller, out.character_controller, owner, "character_controller", merge_character_controller_3way, conflicts);
    merge_optional_struct_3way(b.nav_agent, l.nav_agent, r.nav_agent, out.nav_agent, owner, "nav_agent", merge_nav_agent_3way, conflicts);
    merge_optional_struct_3way(b.nav_obstacle, l.nav_obstacle, r.nav_obstacle, out.nav_obstacle, owner, "nav_obstacle", merge_nav_obstacle_3way, conflicts);
    merge_optional_struct_3way(b.particle_emitter, l.particle_emitter, r.particle_emitter, out.particle_emitter, owner, "particle_emitter", merge_particle_emitter_3way, conflicts);
    merge_optional_struct_3way(b.terrain, l.terrain, r.terrain, out.terrain, owner, "terrain", merge_terrain_3way, conflicts);
    merge_optional_struct_3way(b.foliage, l.foliage, r.foliage, out.foliage, owner, "foliage", merge_foliage_3way, conflicts);
    merge_optional_struct_3way(b.skeleton, l.skeleton, r.skeleton, out.skeleton, owner, "skeleton", merge_skeleton_3way, conflicts);
    merge_optional_struct_3way(b.audio, l.audio, r.audio, out.audio, owner, "audio", merge_audio_3way, conflicts);
    merge_optional_struct_3way(b.network, l.network, r.network, out.network, owner, "network", merge_network_3way, conflicts);
    merge_optional_struct_3way(b.ai_agent, l.ai_agent, r.ai_agent, out.ai_agent, owner, "ai_agent", merge_ai_agent_3way, conflicts);
    merge_optional_struct_3way(b.cloth, l.cloth, r.cloth, out.cloth, owner, "cloth", merge_cloth_3way, conflicts);
    merge_optional_struct_3way(b.hair, l.hair, r.hair, out.hair, owner, "hair", merge_hair_3way, conflicts);
    merge_optional_struct_3way(b.atmosphere, l.atmosphere, r.atmosphere, out.atmosphere, owner, "atmosphere", merge_atmosphere_3way, conflicts);
    merge_optional_struct_3way(b.volumetric_clouds, l.volumetric_clouds, r.volumetric_clouds, out.volumetric_clouds, owner, "volumetric_clouds", merge_volumetric_clouds_3way, conflicts);
    merge_custom_components_3way(b.custom_components, l.custom_components, r.custom_components, out.custom_components, owner, conflicts);
}

void merge_prefab_instance_3way(const ScenePrefabInstance& b,
                                const ScenePrefabInstance& l,
                                const ScenePrefabInstance& r,
                                ScenePrefabInstance& out,
                                std::vector<SceneMergeConflict>& conflicts) {
    out.name = b.name;
    if (l.instance_id == r.instance_id) {
        out.instance_id = l.instance_id;
    } else if (l.instance_id == b.instance_id) {
        out.instance_id = r.instance_id;
    } else if (r.instance_id == b.instance_id) {
        out.instance_id = l.instance_id;
    } else {
        out.instance_id = l.instance_id.is_valid() ? l.instance_id : r.instance_id;
    }
    const std::string owner = "prefab:" + b.name;
    merge_field_3way(b.prefab_uri, l.prefab_uri, r.prefab_uri, out.prefab_uri, owner, "prefab_uri", fmt_str, conflicts);
    merge_field_3way(b.parent, l.parent, r.parent, out.parent, owner, "parent", fmt_str, conflicts);
    merge_field_3way(b.pos, l.pos, r.pos, out.pos, owner, "pos", fmt_f3, conflicts);
    merge_field_3way(b.rot, l.rot, r.rot, out.rot, owner, "rot", fmt_f3, conflicts);
    merge_field_3way(b.scale, l.scale, r.scale, out.scale, owner, "scale", fmt_f3, conflicts);
    merge_prefab_overrides_3way(b.overrides, l.overrides, r.overrides, out.overrides, owner, conflicts);
}

template <typename Item, typename MergeFn>
void merge_named_collection_3way(const std::vector<Item>& base_items,
                                 const std::vector<Item>& local_items,
                                 const std::vector<Item>& remote_items,
                                 std::vector<Item>& out_items,
                                 std::string_view kind_prefix,
                                 std::string_view kind_field,
                                 MergeFn&& merge_fn,
                                 std::vector<SceneMergeConflict>& conflicts) {
    std::unordered_map<std::string, size_t> base_idx;
    std::unordered_map<std::string, size_t> local_idx;
    std::unordered_map<std::string, size_t> remote_idx;
    base_idx.reserve(base_items.size());
    local_idx.reserve(local_items.size());
    remote_idx.reserve(remote_items.size());

    std::vector<std::string> ordered_names;
    ordered_names.reserve(base_items.size() + local_items.size() + remote_items.size());
    std::unordered_set<std::string> seen;

    auto register_items = [&](const std::vector<Item>& vec, std::unordered_map<std::string, size_t>& idx_map) {
        for (size_t i = 0u; i < vec.size(); ++i) {
            idx_map.emplace(vec[i].name, i);
            if (seen.insert(vec[i].name).second) {
                ordered_names.push_back(vec[i].name);
            }
        }
    };
    register_items(base_items, base_idx);
    register_items(local_items, local_idx);
    register_items(remote_items, remote_idx);

    for (const std::string& name : ordered_names) {
        const auto bit = base_idx.find(name);
        const auto lit = local_idx.find(name);
        const auto rit = remote_idx.find(name);

        const bool in_b = (bit != base_idx.end());
        const bool in_l = (lit != local_idx.end());
        const bool in_r = (rit != remote_idx.end());

        const std::string owner_label = kind_prefix.empty() ? name : (std::string(kind_prefix) + name);

        if (in_b && in_l && in_r) {
            Item merged{};
            merge_fn(base_items[bit->second], local_items[lit->second], remote_items[rit->second], merged, conflicts);
            out_items.push_back(std::move(merged));
        } else if (in_b && in_l && !in_r) {
            if (local_items[lit->second] == base_items[bit->second]) {
                // Local untouched -> honor remote deletion
            } else {
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<present>",
                    "<modified>",
                    "<deleted>"
                });
                out_items.push_back(local_items[lit->second]);
            }
        } else if (in_b && !in_l && in_r) {
            if (remote_items[rit->second] == base_items[bit->second]) {
                // Remote untouched -> honor local deletion
            } else {
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<present>",
                    "<deleted>",
                    "<modified>"
                });
            }
        } else if (in_b && !in_l && !in_r) {
            // Both deleted -> cleanly removed
        } else if (!in_b && in_l && !in_r) {
            out_items.push_back(local_items[lit->second]);
        } else if (!in_b && !in_l && in_r) {
            out_items.push_back(remote_items[rit->second]);
        } else if (!in_b && in_l && in_r) {
            if (local_items[lit->second] == remote_items[rit->second]) {
                out_items.push_back(local_items[lit->second]);
            } else {
                conflicts.push_back(SceneMergeConflict{
                    owner_label,
                    std::string(kind_field),
                    "<absent>",
                    "<added_local>",
                    "<added_remote>"
                });
                out_items.push_back(local_items[lit->second]);
            }
        }
    }
}

bool try_parse_embedded_pid(std::string_view suffix, uint64_t& out_pid) noexcept {
    const size_t dot = suffix.find('.');
    const std::string_view pid_sv = (dot == std::string_view::npos) ? suffix : suffix.substr(0u, dot);
    if (pid_sv.empty()) {
        return false;
    }
    uint64_t parsed = 0u;
    const auto [ptr, ec] = std::from_chars(pid_sv.data(), pid_sv.data() + pid_sv.size(), parsed);
    if (ec != std::errc{} || ptr != pid_sv.data() + pid_sv.size() || parsed == 0u) {
        return false;
    }
    out_pid = parsed;
    return true;
}

} // namespace

// ============================================================================
// SceneFileLock
// ============================================================================

SceneFileLock::SceneFileLock() noexcept = default;

SceneFileLock::~SceneFileLock() noexcept {
    unlock();
}

SceneFileLock::SceneFileLock(SceneFileLock&& other) noexcept
    : inproc_state_(std::move(other.inproc_state_)),
      inproc_locked_(other.inproc_locked_),
      lock_path_(std::move(other.lock_path_)),
      canonical_scene_key_(std::move(other.canonical_scene_key_)),
      owner_token_(std::move(other.owner_token_)),
      native_fd_(other.native_fd_),
      native_handle_(other.native_handle_),
      lock_dev_(other.lock_dev_),
      lock_ino_(other.lock_ino_),
      file_locked_(other.file_locked_) {
    other.inproc_locked_ = false;
    other.native_fd_ = -1;
    other.native_handle_ = nullptr;
    other.lock_dev_ = 0u;
    other.lock_ino_ = 0u;
    other.file_locked_ = false;
    other.lock_path_.clear();
    other.canonical_scene_key_.clear();
    other.owner_token_.clear();
}

SceneFileLock& SceneFileLock::operator=(SceneFileLock&& other) noexcept {
    if (this != &other) {
        unlock();
        inproc_state_ = std::move(other.inproc_state_);
        inproc_locked_ = other.inproc_locked_;
        lock_path_ = std::move(other.lock_path_);
        canonical_scene_key_ = std::move(other.canonical_scene_key_);
        owner_token_ = std::move(other.owner_token_);
        native_fd_ = other.native_fd_;
        native_handle_ = other.native_handle_;
        lock_dev_ = other.lock_dev_;
        lock_ino_ = other.lock_ino_;
        file_locked_ = other.file_locked_;

        other.inproc_locked_ = false;
        other.native_fd_ = -1;
        other.native_handle_ = nullptr;
        other.lock_dev_ = 0u;
        other.lock_ino_ = 0u;
        other.file_locked_ = false;
        other.lock_path_.clear();
        other.canonical_scene_key_.clear();
        other.owner_token_.clear();
    }
    return *this;
}

void SceneFileLock::unlock() noexcept {
    const std::string key_to_prune = std::move(canonical_scene_key_);
    canonical_scene_key_.clear();
    if (file_locked_) {
#if defined(_WIN32)
        if (native_handle_ != nullptr) {
            HANDLE h = static_cast<HANDLE>(native_handle_);
            if (!lock_path_.empty() && win32_path_matches_file_id(lock_path_, lock_dev_, lock_ino_)) {
                const LockFileInfo cur = parse_lock_payload(read_win32_handle_all(h));
                if (cur.has_token && cur.token == owner_token_) {
                    // Positional, because <windows.h> can rename the DeleteFile member through a macro of that name
                    FILE_DISPOSITION_INFO fdi{TRUE};
                    (void)::SetFileInformationByHandle(h, FileDispositionInfo, &fdi, sizeof(fdi));
                }
            }
            OVERLAPPED ov{};
            (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
            ::CloseHandle(h);
            native_handle_ = nullptr;
        }
#else
        if (native_fd_ >= 0) {
            if (!lock_path_.empty()) {
                struct stat st_path{};
                if (::lstat(lock_path_.c_str(), &st_path) == 0 &&
                    static_cast<uint64_t>(st_path.st_dev) == lock_dev_ &&
                    static_cast<uint64_t>(st_path.st_ino) == lock_ino_) {
                    const LockFileInfo cur = parse_lock_payload(read_posix_fd_all(native_fd_));
                    if (cur.has_token && cur.token == owner_token_) {
                        (void)::unlink(lock_path_.c_str());
                    }
                }
            }
            // Close AFTER unlinking while still holding kernel flock on our exact inode!
            ::close(native_fd_);
            native_fd_ = -1;
        }
#endif
        file_locked_ = false;
    }
    lock_path_.clear();
    owner_token_.clear();
    lock_dev_ = 0u;
    lock_ino_ = 0u;
    if (inproc_locked_ && inproc_state_) {
        inproc_state_->unlock();
    }
    inproc_locked_ = false;
    inproc_state_.reset();
    if (!key_to_prune.empty()) {
        inproc_lock_registry().prune_if_expired(key_to_prune);
    }
}

bool SceneFileLock::matches_path(const std::filesystem::path& scene_path) const {
    if (!file_locked_ || scene_path.empty() || canonical_scene_key_.empty()) {
        return false;
    }
    return canonical_lock_key(scene_path) == canonical_scene_key_;
}

std::filesystem::path SceneFileLock::lock_path_for(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) {
        return {};
    }
    std::filesystem::path p = scene_path;
    p += ".lock";
    return p;
}

Result<SceneFileLock> SceneFileLock::acquire(const std::filesystem::path& scene_path,
                                             const SceneLockOptions& opts) {
    if (scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty scene path for SceneFileLock"));
    }

    if (scene_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(scene_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create directory for scene lock: " + ec.message()));
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opts.timeout_ms);
    std::string scene_key = canonical_lock_key(scene_path);
    ScopedInprocLock inproc_guard(inproc_lock_registry().get_or_create(scene_key), scene_key);
    if (!inproc_guard.try_lock_until(deadline, opts.timeout_ms)) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Timed out waiting for in-process scene lock on '" + scene_path.string() + "'"));
    }

    std::filesystem::path lock_path = lock_path_for(scene_path);
    static std::atomic<uint64_t> s_lock_seq{0u};
    const uint64_t seq = s_lock_seq.fetch_add(1u, std::memory_order_relaxed);
    const uint64_t my_pid = core::os_pid();
    const std::string my_host = core::os_hostname();
    std::string my_token = generate_owner_token(my_pid, seq);
    const uint64_t jitter_seed = fnv1a_64(my_token);

    uint32_t attempt = 0u;
    for (;;) {
#if defined(_WIN32)
        const std::wstring wpath = lock_path.wstring();
        HANDLE h = ::CreateFileW(
            wpath.c_str(),
            GENERIC_READ | GENERIC_WRITE | DELETE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD err = ::GetLastError();
            if (err == ERROR_ACCESS_DENIED || err == ERROR_SHARING_VIOLATION) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Timed out acquiring scene file lock: " + lock_path.string()));
                }
                sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
                continue;
            }
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "CreateFileW failed for lock '" + lock_path.string() + "' (Win32 error " +
                    std::to_string(static_cast<unsigned long>(err)) + ")"));
        }

        OVERLAPPED ov{};
        if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, MAXDWORD, MAXDWORD, &ov)) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(h);
            if (err == ERROR_LOCK_VIOLATION) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Timed out acquiring scene file lock: " + lock_path.string()));
                }
                sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
                continue;
            }
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "LockFileEx failed for lock '" + lock_path.string() + "' (Win32 error " +
                    std::to_string(static_cast<unsigned long>(err)) + ")"));
        }

        uint64_t vol_id = 0u;
        uint64_t file_idx = 0u;
        if (!query_win32_file_id(h, vol_id, file_idx) ||
            !win32_path_matches_file_id(lock_path, vol_id, file_idx)) {
            (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
            ::CloseHandle(h);
            if (std::chrono::steady_clock::now() >= deadline) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Timed out acquiring scene file lock: " + lock_path.string()));
            }
            sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
            continue;
        }

        const std::string existing_bytes = read_win32_handle_all(h);
        if (!existing_bytes.empty()) {
            const LockFileInfo existing = parse_lock_payload(existing_bytes);
            const bool kernel_managed = (existing.mode == "lockfile_ex" || existing.mode == "flock");
            if (!kernel_managed && !is_legacy_lock_payload_stale(existing, lock_path, opts.stale_age_ms, my_host)) {
                (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
                ::CloseHandle(h);
                if (std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Timed out acquiring scene file lock: " + lock_path.string()));
                }
                sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
                continue;
            }
        }

        const std::string payload = std::format(
            "version=2\nmode=lockfile_ex\npid={}\nhost={}\nseq={}\ntime_ms={}\ntoken={}\n",
            my_pid, my_host, seq, unix_epoch_ms(), my_token);
        std::string write_err;
        if (!write_win32_handle_payload(h, payload, write_err)) {
            (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
            ::CloseHandle(h);
            return std::unexpected(make_error(ErrorCode::IoError, std::move(write_err)));
        }

        SceneFileLock guard;
        guard.inproc_state_ = inproc_guard.detach();
        guard.inproc_locked_ = true;
        guard.lock_path_ = std::move(lock_path);
        guard.canonical_scene_key_ = std::move(scene_key);
        guard.owner_token_ = std::move(my_token);
        guard.native_handle_ = static_cast<void*>(h);
        guard.lock_dev_ = vol_id;
        guard.lock_ino_ = file_idx;
        guard.file_locked_ = true;
        return guard;
#else
        int open_flags = O_CREAT | O_RDWR | O_CLOEXEC;
#if defined(O_NOFOLLOW)
        open_flags |= O_NOFOLLOW;
#endif
        int fd = -1;
        do {
            fd = ::open(lock_path.c_str(), open_flags, 0644);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            const int err = errno;
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "open() failed for lock '" + lock_path.string() + "': " +
                    std::error_code(err, std::generic_category()).message()));
        }

        int fl_rc = 0;
        do {
            fl_rc = ::flock(fd, LOCK_EX | LOCK_NB);
        } while (fl_rc < 0 && errno == EINTR);
        if (fl_rc < 0) {
            const int err = errno;
            ::close(fd);
            if (err == EWOULDBLOCK || err == EAGAIN) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Timed out acquiring scene file lock: " + lock_path.string()));
                }
                sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
                continue;
            }
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "flock(LOCK_EX|LOCK_NB) failed for lock '" + lock_path.string() + "': " +
                    std::error_code(err, std::generic_category()).message()));
        }

        // Verify the locked fd still corresponds to the exact inode linked at lock_path
        // (eliminates the classic POSIX flock + unlink race completely).
        struct stat st_fd{};
        struct stat st_path{};
        if (::fstat(fd, &st_fd) != 0 || ::lstat(lock_path.c_str(), &st_path) != 0 ||
            st_fd.st_dev != st_path.st_dev || st_fd.st_ino != st_path.st_ino) {
            ::close(fd);
            if (std::chrono::steady_clock::now() >= deadline) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Timed out acquiring scene file lock: " + lock_path.string()));
            }
            sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
            continue;
        }

        // Check pre-existing payload: kernel-locked files are immediately reclaimable because
        // acquiring flock(LOCK_EX) proves the previous holder closed/crashed. Legacy non-flock
        // lockfiles are respected until stale (dead PID on same host, or expired timestamp).
        const std::string existing_bytes = read_posix_fd_all(fd);
        if (!existing_bytes.empty()) {
            const LockFileInfo existing = parse_lock_payload(existing_bytes);
            const bool kernel_managed = (existing.mode == "flock" || existing.mode == "lockfile_ex");
            if (!kernel_managed && !is_legacy_lock_payload_stale(existing, lock_path, opts.stale_age_ms, my_host)) {
                ::close(fd);
                if (std::chrono::steady_clock::now() >= deadline) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Timed out acquiring scene file lock: " + lock_path.string()));
                }
                sleep_with_backoff(deadline, opts.retry_sleep_ms, attempt++, jitter_seed);
                continue;
            }
        }

        const std::string payload = std::format(
            "version=2\nmode=flock\npid={}\nhost={}\nseq={}\ntime_ms={}\ntoken={}\n",
            my_pid, my_host, seq, unix_epoch_ms(), my_token);
        std::string write_err;
        if (!write_posix_fd_payload(fd, payload, write_err)) {
            ::close(fd);
            return std::unexpected(make_error(ErrorCode::IoError, std::move(write_err)));
        }

        SceneFileLock guard;
        guard.inproc_state_ = inproc_guard.detach();
        guard.inproc_locked_ = true;
        guard.lock_path_ = std::move(lock_path);
        guard.canonical_scene_key_ = std::move(scene_key);
        guard.owner_token_ = std::move(my_token);
        guard.native_fd_ = fd;
        guard.lock_dev_ = static_cast<uint64_t>(st_fd.st_dev);
        guard.lock_ino_ = static_cast<uint64_t>(st_fd.st_ino);
        guard.file_locked_ = true;
        return guard;
#endif
    }
}

// ============================================================================
// SceneRevision, Orphan Temp Cleanup & Durable Atomic CAS Save
// ============================================================================

SceneRevision compute_scene_revision_from_canonical_text(std::string_view canonical_text) {
    if (canonical_text.find('\r') == std::string_view::npos) {
        const uint64_t h = fnv1a_64(canonical_text);
        return SceneRevision{h, std::format("rev:{:016x}", h)};
    }
    std::string normalized;
    normalized.reserve(canonical_text.size());
    for (size_t i = 0u; i < canonical_text.size(); ++i) {
        if (canonical_text[i] == '\r' && i + 1u < canonical_text.size() && canonical_text[i + 1u] == '\n') {
            continue;
        }
        normalized.push_back(canonical_text[i]);
    }
    const uint64_t h = fnv1a_64(normalized);
    return SceneRevision{h, std::format("rev:{:016x}", h)};
}

SceneRevision compute_scene_revision(const SceneDocument& doc) {
    const SceneDocument canonical = make_canonical_document_for_hash(doc);
    return compute_scene_revision_from_canonical_text(format_stscene(canonical));
}

Result<SceneRevision> parse_scene_revision(std::string_view token) {
    if (token.size() != 20u || !token.starts_with("rev:")) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Invalid scene revision format (expected 'rev:<16-hex>'): " + std::string(token)));
    }
    uint64_t hash = 0u;
    std::string norm = "rev:";
    norm.reserve(20u);
    for (size_t i = 4u; i < 20u; ++i) {
        const char c = token[i];
        uint64_t nib = 0u;
        if (c >= '0' && c <= '9') {
            nib = static_cast<uint64_t>(c - '0');
            norm.push_back(c);
        } else if (c >= 'a' && c <= 'f') {
            nib = static_cast<uint64_t>(10 + (c - 'a'));
            norm.push_back(c);
        } else if (c >= 'A' && c <= 'F') {
            nib = static_cast<uint64_t>(10 + (c - 'A'));
            norm.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Invalid hex digit in scene revision: " + std::string(token)));
        }
        hash = (hash << 4u) | nib;
    }
    return SceneRevision{hash, std::move(norm)};
}

Result<SceneRevision> read_scene_revision(const std::filesystem::path& path) {
    auto doc_res = load_stscene(path);
    if (!doc_res) {
        return std::unexpected(doc_res.error());
    }
    return compute_scene_revision(*doc_res);
}

void cleanup_orphaned_scene_temps(const std::filesystem::path& scene_path) noexcept {
    if (scene_path.empty()) {
        return;
    }
    try {
        const std::filesystem::path dir = scene_path.has_parent_path()
            ? scene_path.parent_path()
            : std::filesystem::path(".");
        const std::string base = scene_path.filename().string();
        if (base.empty()) {
            return;
        }
        const std::array<std::string, 4> prefixes{
            base + ".tmp.",
            base + ".restore.",
            base + ".lock.stale.",
            base + ".autosave.tmp."
        };

        std::error_code ec;
        if (!std::filesystem::exists(dir, ec) || ec || !std::filesystem::is_directory(dir, ec) || ec) {
            return;
        }
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) {
                break;
            }
            std::error_code fec;
            if (!entry.is_regular_file(fec) || fec) {
                continue;
            }
            const std::string fname = entry.path().filename().string();
            for (const std::string& pfx : prefixes) {
                if (fname.starts_with(pfx)) {
                    uint64_t orphan_pid = 0u;
                    if (try_parse_embedded_pid(std::string_view(fname).substr(pfx.size()), orphan_pid) &&
                        is_process_definitely_dead(orphan_pid)) {
                        std::filesystem::remove(entry.path(), fec);
                    }
                    break;
                }
            }
        }
    } catch (...) {
    }
}

Status save_stscene_atomic_locked(const SceneFileLock& held_lock,
                                  const std::filesystem::path& path,
                                  const SceneDocument& doc,
                                  const SceneWriteCondition& condition,
                                  SceneRevision* out_new_rev,
                                  SaveConflictInfo* out_conflict,
                                  std::string* out_written_text) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stscene_atomic_locked"));
    }
    if (!held_lock.is_locked() || !held_lock.matches_path(path)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "save_stscene_atomic_locked requires an active SceneFileLock matching target path: " + path.string()));
    }

    std::string expected_norm;
    if (condition.precondition == SceneWritePrecondition::ExpectedRevision) {
        if (condition.expected_revision.empty()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "SceneWritePrecondition::ExpectedRevision requires a non-empty expected_revision token"));
        }
        auto parsed_rev = parse_scene_revision(condition.expected_revision);
        if (!parsed_rev) {
            return std::unexpected(parsed_rev.error());
        }
        expected_norm = std::move(parsed_rev->token);
    }

    // Re-inspect exact on-disk state while holding SceneFileLock (eliminating TOCTOU).
    std::error_code sym_ec;
    const std::filesystem::file_status sym_st = std::filesystem::symlink_status(path, sym_ec);
    const bool sym_not_found = (sym_st.type() == std::filesystem::file_type::not_found);
    if (sym_ec && !sym_not_found) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed checking scene existence: " + sym_ec.message()));
    }
    const bool entry_exists = !sym_not_found;
    if (entry_exists) {
        std::error_code dir_ec;
        if (std::filesystem::is_directory(path, dir_ec) && !dir_ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target scene path is a directory: " + path.string()));
        }
    }

    if (condition.precondition == SceneWritePrecondition::MustBeAbsent) {
        if (entry_exists) {
            auto disk_rev_res = read_scene_revision(path);
            const std::string actual_token = disk_rev_res ? disk_rev_res->token : std::string("<unparseable>");
            if (out_conflict) {
                *out_conflict = SaveConflictInfo{"<absent>", actual_token, true};
            }
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Scene creation conflict on '{}': file already exists on disk (expected <absent>, actual {})",
                            path.filename().string(), actual_token)));
        }
    } else if (condition.precondition == SceneWritePrecondition::ExpectedRevision) {
        if (!entry_exists) {
            if (out_conflict) {
                *out_conflict = SaveConflictInfo{expected_norm, "", false};
            }
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Scene revision conflict on '{}': expected {}, actual <missing>",
                            path.filename().string(), expected_norm)));
        }

        auto disk_rev_res = read_scene_revision(path);
        std::string actual_token;
        if (disk_rev_res) {
            actual_token = disk_rev_res->token;
        } else {
            // File exists on disk but is unparseable -> refuse silent CAS clobber
            actual_token = "<unparseable>";
        }

        if (actual_token != expected_norm) {
            if (out_conflict) {
                *out_conflict = SaveConflictInfo{expected_norm, actual_token, false};
            }
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Scene revision conflict on '{}': expected {}, actual {}",
                            path.filename().string(), expected_norm, actual_token)));
        }
    }

    if (entry_exists) {
        std::error_code perm_ec;
        const auto perms = std::filesystem::status(path, perm_ec).permissions();
        if (!perm_ec && (perms & (std::filesystem::perms::owner_write |
                                  std::filesystem::perms::group_write |
                                  std::filesystem::perms::others_write)) == std::filesystem::perms::none) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target scene file is read-only: " + path.string()));
        }
    }

    // Sweep any dead-PID temp orphans while holding the scene lock.
    cleanup_orphaned_scene_temps(path);

    const std::string text = format_stscene(doc);
    const SceneRevision new_rev = compute_scene_revision(doc);

    if (auto st = core::os_write_file_atomic_durable(path, text, "tmp"); !st) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic replace failed for '" + path.string() + "': " + st.error().message));
    }

    if (out_new_rev) {
        *out_new_rev = new_rev;
    }
    if (out_written_text) {
        *out_written_text = text;
    }
    return {};
}

Status save_stscene_atomic_locked(const SceneFileLock& held_lock,
                                  const std::filesystem::path& path,
                                  const SceneDocument& doc,
                                  std::string_view expected_disk_rev,
                                  SceneRevision* out_new_rev,
                                  SaveConflictInfo* out_conflict,
                                  std::string* out_written_text) {
    const SceneWriteCondition condition = expected_disk_rev.empty()
        ? SceneWriteCondition::force_replace()
        : SceneWriteCondition::expected(expected_disk_rev);
    return save_stscene_atomic_locked(
        held_lock, path, doc, condition, out_new_rev, out_conflict, out_written_text);
}

Status save_stscene_atomic(const std::filesystem::path& path,
                           const SceneDocument& doc,
                           const SceneWriteCondition& condition,
                           SceneRevision* out_new_rev,
                           SaveConflictInfo* out_conflict,
                           const SceneLockOptions& lock_opts) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stscene_atomic"));
    }

    // Fast-fail validation before creating directories or acquiring locks.
    if (condition.precondition == SceneWritePrecondition::ExpectedRevision) {
        if (condition.expected_revision.empty()) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "SceneWritePrecondition::ExpectedRevision requires a non-empty expected_revision token"));
        }
        auto parsed_rev = parse_scene_revision(condition.expected_revision);
        if (!parsed_rev) {
            return std::unexpected(parsed_rev.error());
        }
    }
    {
        std::error_code pre_ec;
        if (std::filesystem::exists(path, pre_ec) && !pre_ec) {
            if (std::filesystem::is_directory(path, pre_ec) && !pre_ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Target scene path is a directory: " + path.string()));
            }
            if (condition.precondition == SceneWritePrecondition::ForceReplace) {
                const auto perms = std::filesystem::status(path, pre_ec).permissions();
                if (!pre_ec && (perms & (std::filesystem::perms::owner_write |
                                         std::filesystem::perms::group_write |
                                         std::filesystem::perms::others_write)) == std::filesystem::perms::none) {
                    return std::unexpected(make_error(
                        ErrorCode::IoError,
                        "Target scene file is read-only: " + path.string()));
                }
            }
        }
    }

    auto lock_res = SceneFileLock::acquire(path, lock_opts);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    return save_stscene_atomic_locked(*lock_res, path, doc, condition, out_new_rev, out_conflict, nullptr);
}

Status save_stscene_atomic(const std::filesystem::path& path,
                           const SceneDocument& doc,
                           std::string_view expected_disk_rev,
                           SceneRevision* out_new_rev,
                           SaveConflictInfo* out_conflict,
                           const SceneLockOptions& lock_opts) {
    const SceneWriteCondition condition = expected_disk_rev.empty()
        ? SceneWriteCondition::force_replace()
        : SceneWriteCondition::expected(expected_disk_rev);
    return save_stscene_atomic(path, doc, condition, out_new_rev, out_conflict, lock_opts);
}

// ============================================================================
// 3-Way SceneDocument Merge
// ============================================================================

SceneMergeResult merge_scene_documents(const SceneDocument& base_doc,
                                       const SceneDocument& local_doc,
                                       const SceneDocument& remote_doc) {
    SceneDocument norm_base = base_doc;
    SceneDocument norm_local = local_doc;
    SceneDocument norm_remote = remote_doc;
    ensure_scene_entity_ids(norm_base);
    ensure_scene_entity_ids(norm_local);
    ensure_scene_entity_ids(norm_remote);
    canonicalize_document_bags(norm_base);
    canonicalize_document_bags(norm_local);
    canonicalize_document_bags(norm_remote);

    SceneMergeResult result{};
    SceneDocument& out = result.merged_doc;

    out.schema_version = std::max({norm_base.schema_version, norm_local.schema_version, norm_remote.schema_version});
    merge_field_3way(norm_base.name, norm_local.name, norm_remote.name, out.name,
                     "<scene>", "name", fmt_str, result.conflicts);

    merge_settings_3way(norm_base.settings, norm_local.settings, norm_remote.settings,
                        out.settings, result.conflicts);

    merge_named_collection_3way(norm_base.cameras, norm_local.cameras, norm_remote.cameras,
                                out.cameras, "camera:", "camera", merge_camera_3way, result.conflicts);

    merge_named_collection_3way(norm_base.lights, norm_local.lights, norm_remote.lights,
                                out.lights, "light:", "light", merge_light_3way, result.conflicts);

    merge_named_collection_3way(norm_base.entities, norm_local.entities, norm_remote.entities,
                                out.entities, "", "entity", merge_entity_3way, result.conflicts);

    merge_named_collection_3way(norm_base.prefab_instances, norm_local.prefab_instances, norm_remote.prefab_instances,
                                out.prefab_instances, "prefab:", "prefab_instance",
                                merge_prefab_instance_3way, result.conflicts);

    // 1. Detect & resolve cross-collection name collisions (entity vs prefab_instance sharing a name).
    {
        std::unordered_set<std::string> entity_names;
        entity_names.reserve(out.entities.size());
        for (const SceneEntity& e : out.entities) {
            entity_names.insert(e.name);
        }
        std::unordered_set<std::string> local_entity_names;
        for (const SceneEntity& e : norm_local.entities) {
            local_entity_names.insert(e.name);
        }

        std::vector<ScenePrefabInstance> kept_prefabs;
        kept_prefabs.reserve(out.prefab_instances.size());
        std::unordered_set<std::string> drop_entities;
        for (ScenePrefabInstance& pi : out.prefab_instances) {
            if (entity_names.contains(pi.name)) {
                const bool local_is_entity = local_entity_names.contains(pi.name);
                result.conflicts.push_back(SceneMergeConflict{
                    pi.name,
                    "name_collision",
                    "<absent>",
                    local_is_entity ? "<entity>" : "<prefab_instance>",
                    local_is_entity ? "<prefab_instance>" : "<entity>"
                });
                if (local_is_entity) {
                    // Keep local entity, drop colliding remote prefab_instance from merged_doc candidate
                    continue;
                }
                // Local was prefab_instance -> drop colliding remote entity
                drop_entities.insert(pi.name);
            }
            kept_prefabs.push_back(std::move(pi));
        }
        out.prefab_instances = std::move(kept_prefabs);
        if (!drop_entities.empty()) {
            std::erase_if(out.entities, [&](const SceneEntity& e) {
                return drop_entities.contains(e.name);
            });
        }
    }

    // 2. Ensure EntityIds remain unique across merged entities + prefab_instances.
    {
        std::unordered_set<EntityId> used_ids;
        used_ids.reserve(out.entities.size() + out.prefab_instances.size());
        uint32_t rehash_salt = 1u;
        auto allocate_unique_id = [&](std::string_view domain, std::string_view key) -> EntityId {
            for (;;) {
                EntityId cand = EntityId::from_path(domain, std::format("{}#merge{}", key, rehash_salt++));
                if (used_ids.insert(cand).second) {
                    return cand;
                }
            }
        };
        for (SceneEntity& e : out.entities) {
            if (!e.id.is_valid() || !used_ids.insert(e.id).second) {
                e.id = allocate_unique_id("stratum.scene.entity:" + out.name, e.name);
            }
        }
        for (ScenePrefabInstance& pi : out.prefab_instances) {
            if (!pi.instance_id.is_valid() || !used_ids.insert(pi.instance_id).second) {
                pi.instance_id = allocate_unique_id("stratum.scene.prefab_inst:" + out.name, pi.name);
            }
        }
    }

    // 3. Ensure no dangling parent references exist across BOTH entities AND prefab_instances.
    std::unordered_map<std::string, std::string> base_parent_of;
    std::unordered_map<std::string, std::string> local_parent_of;
    std::unordered_map<std::string, std::string> remote_parent_of;
    for (const SceneEntity& e : norm_base.entities) base_parent_of.emplace(e.name, e.parent);
    for (const ScenePrefabInstance& pi : norm_base.prefab_instances) base_parent_of.emplace(pi.name, pi.parent);
    for (const SceneEntity& e : norm_local.entities) local_parent_of.emplace(e.name, e.parent);
    for (const ScenePrefabInstance& pi : norm_local.prefab_instances) local_parent_of.emplace(pi.name, pi.parent);
    for (const SceneEntity& e : norm_remote.entities) remote_parent_of.emplace(e.name, e.parent);
    for (const ScenePrefabInstance& pi : norm_remote.prefab_instances) remote_parent_of.emplace(pi.name, pi.parent);

    auto lookup_str = [](const std::unordered_map<std::string, std::string>& m,
                         const std::string& k) -> std::string {
        const auto it = m.find(k);
        return (it != m.end()) ? it->second : std::string{};
    };

    const size_t entity_count = out.entities.size();
    const size_t total_nodes = entity_count + out.prefab_instances.size();
    std::unordered_map<std::string, size_t> node_index;
    node_index.reserve(total_nodes);
    for (size_t i = 0u; i < entity_count; ++i) {
        node_index.emplace(out.entities[i].name, i);
    }
    for (size_t k = 0u; k < out.prefab_instances.size(); ++k) {
        node_index.emplace(out.prefab_instances[k].name, entity_count + k);
    }

    auto node_name = [&](size_t idx) -> const std::string& {
        return idx < entity_count ? out.entities[idx].name : out.prefab_instances[idx - entity_count].name;
    };
    auto node_owner_label = [&](size_t idx) -> std::string {
        return idx < entity_count ? out.entities[idx].name : ("prefab:" + out.prefab_instances[idx - entity_count].name);
    };
    auto node_parent = [&](size_t idx) -> std::string& {
        return idx < entity_count ? out.entities[idx].parent : out.prefab_instances[idx - entity_count].parent;
    };

    for (size_t i = 0u; i < total_nodes; ++i) {
        std::string& p = node_parent(i);
        if (p.empty()) {
            continue;
        }
        if (p == node_name(i)) {
            const std::string& n = node_name(i);
            result.conflicts.push_back(SceneMergeConflict{
                node_owner_label(i),
                "parent",
                lookup_str(base_parent_of, n),
                "<cycle:" + n + "->" + n + ">",
                lookup_str(remote_parent_of, n)
            });
            p.clear();
            continue;
        }
        if (!node_index.contains(p)) {
            const std::string& n = node_name(i);
            result.conflicts.push_back(SceneMergeConflict{
                node_owner_label(i),
                "parent",
                lookup_str(base_parent_of, n),
                p,
                "<parent_deleted>"
            });
            p.clear();
        }
    }

    // 4. Detect & reject hierarchy cycles formed by concurrent reparenting (entities + prefab_instances).
    for (;;) {
        std::vector<uint8_t> visit_state(total_nodes, 0u); // 0=unvisited, 1=visiting, 2=safe
        bool found_cycle = false;

        for (size_t i = 0u; i < total_nodes; ++i) {
            if (visit_state[i] == 2u) {
                continue;
            }
            std::vector<size_t> path;
            size_t cur = i;
            while (true) {
                if (visit_state[cur] == 2u) {
                    break;
                }
                if (visit_state[cur] == 1u) {
                    // Extract exact cycle members starting at `cur`
                    auto cyc_start = std::find(path.begin(), path.end(), cur);
                    std::vector<size_t> cycle_nodes(cyc_start, path.end());

                    std::string cycle_desc;
                    for (size_t ci = 0u; ci < cycle_nodes.size(); ++ci) {
                        if (ci > 0u) cycle_desc += "->";
                        cycle_desc += node_name(cycle_nodes[ci]);
                    }
                    cycle_desc += "->" + node_name(cycle_nodes.front());

                    // Prefer breaking a node whose parent came from remote (preserving local bias in merged_doc),
                    // otherwise break the lexicographically last node for 100% determinism.
                    size_t break_node = cycle_nodes.front();
                    bool picked_remote_edge = false;
                    for (size_t cn : cycle_nodes) {
                        const std::string& nm = node_name(cn);
                        const std::string bp = lookup_str(base_parent_of, nm);
                        const std::string lp = lookup_str(local_parent_of, nm);
                        const std::string rp = lookup_str(remote_parent_of, nm);
                        const bool remote_changed = (rp != bp && lp == bp);
                        if (remote_changed) {
                            if (!picked_remote_edge || node_name(cn) < node_name(break_node)) {
                                break_node = cn;
                                picked_remote_edge = true;
                            }
                        } else if (!picked_remote_edge && node_name(cn) > node_name(break_node)) {
                            break_node = cn;
                        }
                    }

                    const std::string& bname = node_name(break_node);
                    const std::string b_base = lookup_str(base_parent_of, bname);
                    const std::string b_local = lookup_str(local_parent_of, bname);
                    const std::string b_remote = lookup_str(remote_parent_of, bname);

                    result.conflicts.push_back(SceneMergeConflict{
                        node_owner_label(break_node),
                        "parent",
                        b_base,
                        b_local.empty() ? ("<cycle:" + cycle_desc + ">") : b_local,
                        b_remote.empty() ? ("<cycle:" + cycle_desc + ">") : ("<cycle:" + cycle_desc + ">:" + b_remote)
                    });

                    // Break the cycle cleanly in merged_doc so the candidate remains acyclic.
                    std::string& broken_p = node_parent(break_node);
                    if (!b_base.empty() && b_base != bname && node_index.contains(b_base) &&
                        std::find_if(cycle_nodes.begin(), cycle_nodes.end(), [&](size_t cn) {
                            return node_name(cn) == b_base;
                        }) == cycle_nodes.end()) {
                        broken_p = b_base;
                    } else {
                        broken_p.clear();
                    }
                    found_cycle = true;
                    break;
                }
                visit_state[cur] = 1u;
                path.push_back(cur);
                const std::string& p_name = node_parent(cur);
                if (p_name.empty()) {
                    break;
                }
                const auto pit = node_index.find(p_name);
                if (pit == node_index.end()) {
                    break;
                }
                cur = pit->second;
            }
            if (found_cycle) {
                break;
            }
            for (size_t idx : path) {
                visit_state[idx] = 2u;
            }
        }

        if (!found_cycle) {
            break;
        }
    }

    return result;
}

} // namespace stratum::scene
