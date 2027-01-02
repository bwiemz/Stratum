#include "stratum/editor/recovery_journal.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>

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
    #include <sys/file.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

namespace stratum::editor {

namespace {

constexpr std::array<uint8_t, 4> kWalMagic = {'S', 'T', 'W', 'L'};
constexpr uint64_t kMaxWalFileBytes = 128ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxReadTextBytes = 32u * 1024u * 1024u;

constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        tbl[i] = c;
    }
    return tbl;
}

constexpr std::array<uint32_t, 256> kCrc32Table = make_crc32_table();

void write_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (size_t i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

[[nodiscard]] uint16_t read_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        (static_cast<uint16_t>(src[1]) << 8u));
}

[[nodiscard]] uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

[[nodiscard]] uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t out = 0u;
    for (size_t i = 0u; i < 8u; ++i) {
        out |= (static_cast<uint64_t>(src[i]) << (i * 8u));
    }
    return out;
}

[[nodiscard]] int64_t now_epoch_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

[[nodiscard]] std::string canonical_path_key(const std::filesystem::path& path) {
    if (path.empty()) {
        return {};
    }
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(path, ec);
    if (!ec && !canon.empty()) {
        return canon.generic_string();
    }
    const std::filesystem::path abs_p = std::filesystem::absolute(path, ec);
    if (!ec && !abs_p.empty()) {
        return abs_p.lexically_normal().generic_string();
    }
    return path.lexically_normal().generic_string();
}

[[nodiscard]] std::string make_session_id() {
    static std::atomic<uint64_t> s_seq{1ULL};
    const uint64_t pid = core::os_pid();
    const uint64_t seq = s_seq.fetch_add(1ULL, std::memory_order_relaxed);
    uint64_t entropy = 0ULL;
    try {
        std::random_device rd;
        entropy = (static_cast<uint64_t>(rd()) << 32u) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        entropy = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    }
    const uint64_t mix = fnv1a_64(std::format("{}:{}:{}", pid, seq, entropy));
    return std::format("{}-{}-{:016x}", pid, seq, mix);
}

void remove_file_quiet(const std::filesystem::path& p) noexcept {
    if (p.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(p, ec);
}

// Per-process active session lock set (portable, TSan-clean, mutex-guarded).
struct InprocSessionLockSet {
    std::mutex guard;
    std::unordered_set<std::string> held_keys;

    [[nodiscard]] bool try_acquire(const std::string& key) {
        std::lock_guard<std::mutex> lk(guard);
        return held_keys.insert(key).second;
    }

    void release(const std::string& key) noexcept {
        try {
            std::lock_guard<std::mutex> lk(guard);
            held_keys.erase(key);
        } catch (...) {
        }
    }

    [[nodiscard]] bool contains(const std::string& key) {
        std::lock_guard<std::mutex> lk(guard);
        return held_keys.contains(key);
    }
};

InprocSessionLockSet& inproc_session_locks() {
    static InprocSessionLockSet set;
    return set;
}

#if defined(_WIN32)
[[nodiscard]] bool query_win32_file_id(HANDLE h, uint64_t& out_vol, uint64_t& out_idx) noexcept {
    BY_HANDLE_FILE_INFORMATION fi{};
    if (!::GetFileInformationByHandle(h, &fi)) {
        return false;
    }
    out_vol = static_cast<uint64_t>(fi.dwVolumeSerialNumber);
    out_idx = (static_cast<uint64_t>(fi.nFileIndexHigh) << 32u) |
              static_cast<uint64_t>(fi.nFileIndexLow);
    return true;
}

[[nodiscard]] bool win32_path_matches_file_id(const std::filesystem::path& p,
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

// Non-blocking RAII exclusive recovery session lock (in-process + OS kernel flock / LockFileEx).
// Eliminates TOCTOU races across open(), recover_to_disk(), and discard().
class ScopedRecoverySessionLock {
public:
    ScopedRecoverySessionLock() noexcept = default;
    ~ScopedRecoverySessionLock() noexcept { release(false); }

    ScopedRecoverySessionLock(const ScopedRecoverySessionLock&) = delete;
    ScopedRecoverySessionLock& operator=(const ScopedRecoverySessionLock&) = delete;

    ScopedRecoverySessionLock(ScopedRecoverySessionLock&& other) noexcept
        : lock_path_(std::move(other.lock_path_)),
          lock_key_(std::move(other.lock_key_)),
          inproc_locked_(other.inproc_locked_)
#if defined(_WIN32)
          , handle_(other.handle_)
#else
          , fd_(other.fd_)
#endif
    {
        other.inproc_locked_ = false;
#if defined(_WIN32)
        other.handle_ = nullptr;
#else
        other.fd_ = -1;
#endif
    }

    [[nodiscard]] static Result<ScopedRecoverySessionLock> try_acquire(
        const std::filesystem::path& lock_path) {
        const std::string key = canonical_path_key(lock_path);
        if (key.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty recovery lock path"));
        }
        if (!inproc_session_locks().try_acquire(key)) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Recovery session lock is already held in-process: " + lock_path.string()));
        }

        ScopedRecoverySessionLock guard;
        guard.lock_path_ = lock_path;
        guard.lock_key_ = key;
        guard.inproc_locked_ = true;

#if defined(_WIN32)
        const std::wstring wlock = lock_path.wstring();
        DWORD last_err = 0u;
        for (int attempt = 0; attempt < 5; ++attempt) {
            HANDLE h = ::CreateFileW(
                wlock.c_str(),
                GENERIC_READ | GENERIC_WRITE | DELETE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                last_err = ::GetLastError();
                if (last_err == ERROR_ACCESS_DENIED || last_err == ERROR_SHARING_VIOLATION) {
                    // Brief retry for delete-pending transition while peer closes lock handle.
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    continue;
                }
                guard.release(false);
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Failed opening recovery session lock '" + lock_path.string() +
                        "' (Win32 error " + std::to_string(static_cast<unsigned long>(last_err)) + ")"));
            }

            OVERLAPPED ov{};
            if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                              0, MAXDWORD, MAXDWORD, &ov)) {
                last_err = ::GetLastError();
                ::CloseHandle(h);
                guard.release(false);
                const ErrorCode code = (last_err == ERROR_LOCK_VIOLATION ||
                                        last_err == ERROR_SHARING_VIOLATION ||
                                        last_err == ERROR_ACCESS_DENIED)
                    ? ErrorCode::Conflict
                    : ErrorCode::IoError;
                return std::unexpected(make_error(
                    code,
                    "Recovery session lock is held by a live peer process: " + lock_path.string()));
            }

            uint64_t vol_id = 0u;
            uint64_t file_idx = 0u;
            if (query_win32_file_id(h, vol_id, file_idx) &&
                win32_path_matches_file_id(lock_path, vol_id, file_idx)) {
                guard.handle_ = static_cast<void*>(h);
                return guard;
            }
            (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
            ::CloseHandle(h);
            last_err = ERROR_ACCESS_DENIED;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        guard.release(false);
        const ErrorCode code = (last_err == ERROR_ACCESS_DENIED ||
                                last_err == ERROR_SHARING_VIOLATION ||
                                last_err == ERROR_LOCK_VIOLATION)
            ? ErrorCode::Conflict
            : ErrorCode::IoError;
        return std::unexpected(make_error(
            code,
            "Recovery session lock is held by a live peer process: " + lock_path.string()));
#else
        int open_flags = O_CREAT | O_RDWR | O_CLOEXEC;
#if defined(O_NOFOLLOW)
        open_flags |= O_NOFOLLOW;
#endif
        for (int attempt = 0; attempt < 4; ++attempt) {
            int fd = -1;
            do {
                fd = ::open(lock_path.c_str(), open_flags, 0644);
            } while (fd < 0 && errno == EINTR);
            if (fd < 0) {
                const int err = errno;
                guard.release(false);
                return std::unexpected(make_error(
                    ErrorCode::IoError,
                    "Failed opening recovery session lock '" + lock_path.string() + "': " +
                        std::error_code(err, std::generic_category()).message()));
            }
            int fl_rc = 0;
            do {
                fl_rc = ::flock(fd, LOCK_EX | LOCK_NB);
            } while (fl_rc < 0 && errno == EINTR);
            if (fl_rc < 0) {
                const int err = errno;
                ::close(fd);
                guard.release(false);
                const ErrorCode code = (err == EWOULDBLOCK || err == EAGAIN)
                    ? ErrorCode::Conflict
                    : ErrorCode::IoError;
                return std::unexpected(make_error(
                    code,
                    "Recovery session lock is held by a live peer process: " + lock_path.string()));
            }
            struct stat st_fd{};
            struct stat st_path{};
            if (::fstat(fd, &st_fd) == 0 && ::lstat(lock_path.c_str(), &st_path) == 0 &&
                st_fd.st_dev == st_path.st_dev && st_fd.st_ino == st_path.st_ino) {
                guard.fd_ = fd;
                return guard;
            }
            ::close(fd);
        }
        guard.release(false);
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Recovery session lock raced during cleanup: " + lock_path.string()));
#endif
    }

    void release(bool unlink_lock_file) noexcept {
#if defined(_WIN32)
        if (handle_ != nullptr) {
            HANDLE h = static_cast<HANDLE>(handle_);
            if (unlink_lock_file) {
                // Positional, because <windows.h> can rename the DeleteFile member through a macro of that name
                FILE_DISPOSITION_INFO fdi{TRUE};
                (void)::SetFileInformationByHandle(h, FileDispositionInfo, &fdi, sizeof(fdi));
            }
            OVERLAPPED ov{};
            (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
            ::CloseHandle(h);
            handle_ = nullptr;
        }
#else
        if (fd_ >= 0) {
            if (unlink_lock_file) {
                remove_file_quiet(lock_path_);
            }
            ::close(fd_);
            fd_ = -1;
        }
#endif
        if (inproc_locked_ && !lock_key_.empty()) {
            inproc_session_locks().release(lock_key_);
        }
        inproc_locked_ = false;
        lock_key_.clear();
        lock_path_.clear();
    }

#if defined(_WIN32)
    [[nodiscard]] void* detach_handle() noexcept {
        void* h = handle_;
        handle_ = nullptr;
        inproc_locked_ = false;
        lock_key_.clear();
        lock_path_.clear();
        return h;
    }
#else
    [[nodiscard]] int detach_fd() noexcept {
        const int f = fd_;
        fd_ = -1;
        inproc_locked_ = false;
        lock_key_.clear();
        lock_path_.clear();
        return f;
    }
#endif

    [[nodiscard]] const std::string& key() const noexcept { return lock_key_; }

private:
    std::filesystem::path lock_path_;
    std::string lock_key_;
    bool inproc_locked_ = false;
#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// Non-blocking check whether ANY live peer (in-process or another OS process) holds `lock_path`.
[[nodiscard]] bool probe_live_peer_lock(const std::filesystem::path& lock_path) noexcept {
    if (lock_path.empty()) {
        return false;
    }
    const std::string key = canonical_path_key(lock_path);
    if (!key.empty() && inproc_session_locks().contains(key)) {
        return true;
    }
    std::error_code ec;
    if (!std::filesystem::exists(lock_path, ec) || ec) {
        return false;
    }

#if defined(_WIN32)
    const std::wstring wpath = lock_path.wstring();
    for (int attempt = 0; attempt < 3; ++attempt) {
        HANDLE h = ::CreateFileW(
            wpath.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            const DWORD err = ::GetLastError();
            if (err == ERROR_ACCESS_DENIED) {
                // Delete-pending transition while peer closes: retry briefly before deciding.
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                std::error_code ex_ec;
                if (!std::filesystem::exists(lock_path, ex_ec)) {
                    return false;
                }
                continue;
            }
            return err == ERROR_SHARING_VIOLATION || err == ERROR_LOCK_VIOLATION;
        }
        OVERLAPPED ov{};
        const BOOL locked = ::LockFileEx(
            h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, MAXDWORD, MAXDWORD, &ov);
        if (!locked) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(h);
            return err == ERROR_LOCK_VIOLATION || err == ERROR_SHARING_VIOLATION ||
                   err == ERROR_ACCESS_DENIED;
        }
        (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
        ::CloseHandle(h);
        return false;
    }
    return false;
#else
    int open_flags = O_RDWR | O_CLOEXEC;
#if defined(O_NOFOLLOW)
    open_flags |= O_NOFOLLOW;
#endif
    int fd = -1;
    do {
        fd = ::open(lock_path.c_str(), open_flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return false;
    }
    int rc = 0;
    do {
        rc = ::flock(fd, LOCK_EX | LOCK_NB);
    } while (rc < 0 && errno == EINTR);
    const int saved_err = errno;
    ::close(fd);
    return (rc < 0 && (saved_err == EWOULDBLOCK || saved_err == EAGAIN));
#endif
}

[[nodiscard]] Result<std::string> read_bounded_file(const std::filesystem::path& path,
                                                    size_t max_bytes = kMaxReadTextBytes) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed sizing '" + path.string() + "': " + ec.message()));
    }
    if (fsize > static_cast<uintmax_t>(max_bytes)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "File exceeds safety cap: " + path.string()));
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed opening file: " + path.string()));
    }
    std::string data;
    data.resize(static_cast<size_t>(fsize));
    if (fsize > 0u) {
        ifs.read(data.data(), static_cast<std::streamsize>(fsize));
        const std::streamsize got = ifs.gcount();
        if (got < 0) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed reading file: " + path.string()));
        }
        data.resize(static_cast<size_t>(got));
    }
    return data;
}

[[nodiscard]] Result<scene::SceneDocument> parse_validated_scene(std::string_view text) {
    auto parsed = scene::parse_stscene(text);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    if (auto mst = scene::migrate_scene_document(*parsed); !mst) {
        return std::unexpected(mst.error());
    }
    if (auto vst = scene::validate_scene(*parsed); !vst) {
        return std::unexpected(vst.error());
    }
    return parsed;
}

[[nodiscard]] bool json_get_string(const scene::JsonValue& obj,
                                   std::string_view key,
                                   std::string& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_string()) {
        return false;
    }
    out = v->string_val;
    return true;
}

[[nodiscard]] bool json_get_bool(const scene::JsonValue& obj,
                                 std::string_view key,
                                 bool& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_bool()) {
        return false;
    }
    out = v->bool_val;
    return true;
}

[[nodiscard]] bool json_get_u64(const scene::JsonValue& obj,
                                std::string_view key,
                                uint64_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) {
        return false;
    }
    out = static_cast<uint64_t>(v->number_val);
    return true;
}

[[nodiscard]] bool json_get_i64(const scene::JsonValue& obj,
                                std::string_view key,
                                int64_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) {
        return false;
    }
    out = static_cast<int64_t>(v->number_val);
    return true;
}

[[nodiscard]] std::vector<std::string> json_get_string_array(const scene::JsonValue& obj,
                                                             std::string_view key) {
    std::vector<std::string> out;
    const auto* v = obj.find(key);
    if (!v || !v->is_array()) {
        return out;
    }
    const size_t cap = std::min<size_t>(v->array_val.size(), 4096u);
    out.reserve(cap);
    for (size_t i = 0u; i < cap; ++i) {
        if (v->array_val[i].is_string()) {
            out.push_back(v->array_val[i].string_val);
        }
    }
    return out;
}

[[nodiscard]] scene::JsonValue make_string_array_json(const std::vector<std::string>& items) {
    scene::JsonValue arr = scene::JsonValue::make_array();
    arr.array_val.reserve(items.size());
    for (const std::string& s : items) {
        arr.push_back(scene::JsonValue(s));
    }
    return arr;
}

[[nodiscard]] Result<std::string> encode_wal_frame(WalRecordType type,
                                                   uint64_t seq,
                                                   const scene::JsonValue& payload) {
    const std::string payload_bytes = scene::dump_json(payload, 0);
    if (payload_bytes.size() > static_cast<size_t>(RecoveryJournal::kMaxWalPayloadBytes)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "WAL record payload exceeds maximum safety limit"));
    }

    const uint32_t plen = static_cast<uint32_t>(payload_bytes.size());
    const uint64_t ts = static_cast<uint64_t>(now_epoch_ms());
    const uint32_t payload_crc = RecoveryJournal::crc32(payload_bytes.data(), payload_bytes.size());

    std::string frame;
    frame.resize(RecoveryJournal::kWalHeaderBytes + payload_bytes.size());
    auto* bytes = reinterpret_cast<uint8_t*>(frame.data());
    std::memcpy(bytes, kWalMagic.data(), kWalMagic.size());
    write_u16_le(bytes + 4u, RecoveryJournal::kWalVersion);
    write_u16_le(bytes + 6u, static_cast<uint16_t>(type));
    write_u64_le(bytes + 8u, seq);
    write_u64_le(bytes + 16u, ts);
    write_u32_le(bytes + 24u, plen);
    write_u32_le(bytes + 28u, payload_crc);
    const uint32_t header_crc = RecoveryJournal::crc32(bytes, 32u);
    write_u32_le(bytes + 32u, header_crc);
    if (!payload_bytes.empty()) {
        std::memcpy(bytes + RecoveryJournal::kWalHeaderBytes, payload_bytes.data(), payload_bytes.size());
    }
    return frame;
}

struct ParsedSentinel {
    std::string session_id;
    uint64_t pid = 0u;
    std::string host;
    int64_t start_epoch_ms = 0;
    std::string canonical_scene_path;
    std::string base_revision;
    bool base_absent = false;
    bool valid = false;
};

[[nodiscard]] ParsedSentinel load_sentinel(const std::filesystem::path& path) {
    ParsedSentinel out{};
    auto bytes = read_bounded_file(path, 256u * 1024u);
    if (!bytes) {
        return out;
    }
    auto jres = scene::parse_json(*bytes);
    if (!jres || !jres->is_object()) {
        return out;
    }
    (void)json_get_string(*jres, "session_id", out.session_id);
    (void)json_get_u64(*jres, "pid", out.pid);
    (void)json_get_string(*jres, "host", out.host);
    (void)json_get_i64(*jres, "start_epoch_ms", out.start_epoch_ms);
    (void)json_get_string(*jres, "canonical_scene_path", out.canonical_scene_path);
    (void)json_get_string(*jres, "base_revision", out.base_revision);
    (void)json_get_bool(*jres, "base_absent", out.base_absent);
    out.valid = true;
    return out;
}

struct ParsedAutosave {
    bool present = false;
    bool valid = false;
    bool corrupt = false;
    scene::SceneDocument doc{};
    std::string base_revision;
    uint64_t wal_seq_watermark = 0u;
    uint32_t undo_depth = 0u;
    uint32_t redo_depth = 0u;
    int64_t timestamp_ms = 0;
};

[[nodiscard]] ParsedAutosave load_autosave_snapshot(const std::filesystem::path& scene_file,
                                                    const std::filesystem::path& meta_file) {
    ParsedAutosave out{};
    std::error_code ec_s;
    std::error_code ec_m;
    const bool has_scene = std::filesystem::exists(scene_file, ec_s) && !ec_s;
    const bool has_meta = std::filesystem::exists(meta_file, ec_m) && !ec_m;
    out.present = has_scene || has_meta;
    if (!out.present) {
        return out;
    }
    if (!has_scene) {
        out.corrupt = true;
        return out;
    }

    auto sbytes = read_bounded_file(scene_file, kMaxReadTextBytes);
    if (!sbytes || sbytes->empty()) {
        out.corrupt = true;
        return out;
    }

    // Validate autosave.stscene first: even if autosave.meta.json was truncated or mismatched due to
    // a crash between the atomic writes of autosave.stscene and autosave.meta.json, a validated
    // autosave.stscene remains recoverable as a fallback (with wal_seq_watermark=0 so intact WAL wins!).
    auto parsed_doc = parse_validated_scene(*sbytes);
    if (!parsed_doc) {
        out.corrupt = true;
        return out;
    }

    if (has_meta) {
        bool meta_usable = false;
        if (auto mbytes = read_bounded_file(meta_file, 256u * 1024u)) {
            if (auto mj = scene::parse_json(*mbytes); mj && mj->is_object()) {
                bool crc_ok = true;
                uint64_t expected_crc = 0u;
                if (json_get_u64(*mj, "autosave_crc32", expected_crc)) {
                    const uint32_t actual_crc = RecoveryJournal::crc32(sbytes->data(), sbytes->size());
                    crc_ok = (actual_crc == static_cast<uint32_t>(expected_crc));
                }
                if (crc_ok) {
                    (void)json_get_string(*mj, "base_revision", out.base_revision);
                    (void)json_get_u64(*mj, "wal_seq_watermark", out.wal_seq_watermark);
                    uint64_t u64_tmp = 0u;
                    if (json_get_u64(*mj, "undo_depth", u64_tmp)) {
                        out.undo_depth = static_cast<uint32_t>(
                            std::min<uint64_t>(u64_tmp, UndoStack::kMaxUndoDepth));
                    }
                    if (json_get_u64(*mj, "redo_depth", u64_tmp)) {
                        out.redo_depth = static_cast<uint32_t>(
                            std::min<uint64_t>(u64_tmp, UndoStack::kMaxUndoDepth));
                    }
                    (void)json_get_i64(*mj, "timestamp_ms", out.timestamp_ms);
                    meta_usable = true;
                }
            }
        }
        if (!meta_usable) {
            out.wal_seq_watermark = 0u;
        }
    }

    out.doc = std::move(*parsed_doc);
    out.valid = true;
    return out;
}

struct WalReplayResult {
    bool wal_present = false;
    uint64_t file_bytes = 0u;
    uint64_t valid_records = 0u;
    uint64_t last_seq = 0u;
    bool truncated_tail_detected = false;
    uint64_t discarded_tail_bytes = 0u;
    std::string truncation_reason;

    bool has_base_doc = false;
    scene::SceneDocument base_doc{};
    std::string base_revision;

    bool has_doc = false;
    scene::SceneDocument current_doc{};
    bool has_unsaved_edits = false;
    std::vector<RecoveredUndoEntry> undo_entries;
    std::vector<RecoveredUndoEntry> redo_entries;
    std::vector<std::string> selection;
};

[[nodiscard]] WalReplayResult replay_wal_file(const std::filesystem::path& wal_path,
                                              const scene::SceneDocument* initial_base_doc,
                                              std::string_view initial_base_rev) {
    WalReplayResult res{};
    if (initial_base_doc) {
        res.has_base_doc = true;
        res.base_doc = *initial_base_doc;
        res.has_doc = true;
        res.current_doc = *initial_base_doc;
    }
    res.base_revision = std::string(initial_base_rev);

    std::error_code ec;
    if (!std::filesystem::exists(wal_path, ec) || ec) {
        return res;
    }
    res.wal_present = true;

    const uintmax_t raw_size = std::filesystem::file_size(wal_path, ec);
    if (ec) {
        res.truncated_tail_detected = true;
        res.truncation_reason = "Failed querying WAL file size";
        return res;
    }
    res.file_bytes = static_cast<uint64_t>(raw_size);
    if (raw_size == 0u) {
        return res;
    }
    if (raw_size > kMaxWalFileBytes) {
        res.truncated_tail_detected = true;
        res.discarded_tail_bytes = static_cast<uint64_t>(raw_size);
        res.truncation_reason = "WAL file size exceeds maximum safety cap";
        return res;
    }

    std::ifstream ifs(wal_path, std::ios::binary);
    if (!ifs.is_open()) {
        res.truncated_tail_detected = true;
        res.discarded_tail_bytes = res.file_bytes;
        res.truncation_reason = "Unable to open WAL file";
        return res;
    }

    uint64_t offset = 0u;
    uint64_t prev_seq = 0u;
    uint32_t records_seen = 0u;

    auto mark_truncated = [&](std::string reason) {
        res.truncated_tail_detected = true;
        res.discarded_tail_bytes = (res.file_bytes >= offset) ? (res.file_bytes - offset) : 0u;
        res.truncation_reason = std::move(reason);
    };

    while (offset < res.file_bytes && records_seen < RecoveryJournal::kMaxWalRecords) {
        const uint64_t remaining = res.file_bytes - offset;
        if (remaining < RecoveryJournal::kWalHeaderBytes) {
            mark_truncated("Truncated WAL record header at tail");
            break;
        }

        uint8_t hdr[RecoveryJournal::kWalHeaderBytes]{};
        ifs.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(RecoveryJournal::kWalHeaderBytes));
        if (static_cast<size_t>(ifs.gcount()) != RecoveryJournal::kWalHeaderBytes) {
            mark_truncated("Short read on WAL header");
            break;
        }

        if (std::memcmp(hdr, kWalMagic.data(), kWalMagic.size()) != 0) {
            mark_truncated("Invalid WAL magic bytes");
            break;
        }
        const uint16_t version = read_u16_le(hdr + 4u);
        if (version != RecoveryJournal::kWalVersion) {
            mark_truncated("Unsupported WAL version");
            break;
        }
        const uint32_t expected_hdr_crc = read_u32_le(hdr + 32u);
        const uint32_t actual_hdr_crc = RecoveryJournal::crc32(hdr, 32u);
        if (actual_hdr_crc != expected_hdr_crc) {
            mark_truncated("WAL header CRC32 mismatch");
            break;
        }

        const uint16_t raw_type = read_u16_le(hdr + 6u);
        if (raw_type < static_cast<uint16_t>(WalRecordType::BaseSnapshot) ||
            raw_type > static_cast<uint16_t>(WalRecordType::AutosaveCheckpoint)) {
            mark_truncated("Unknown WAL record type");
            break;
        }
        const uint64_t seq = read_u64_le(hdr + 8u);
        if (seq == 0u || seq <= prev_seq) {
            mark_truncated("Non-monotonic WAL sequence number");
            break;
        }

        const uint32_t payload_len = read_u32_le(hdr + 24u);
        const uint32_t expected_payload_crc = read_u32_le(hdr + 28u);

        // Strict OOM defense BEFORE any allocation!
        if (payload_len > RecoveryJournal::kMaxWalPayloadBytes) {
            mark_truncated("Corrupt WAL payload length exceeds safety cap");
            break;
        }
        const uint64_t remaining_after_hdr = remaining - RecoveryJournal::kWalHeaderBytes;
        if (static_cast<uint64_t>(payload_len) > remaining_after_hdr) {
            mark_truncated("Truncated WAL payload at tail");
            break;
        }

        std::string payload;
        payload.resize(payload_len);
        if (payload_len > 0u) {
            ifs.read(payload.data(), static_cast<std::streamsize>(payload_len));
            if (static_cast<uint32_t>(ifs.gcount()) != payload_len) {
                mark_truncated("Short read on WAL payload");
                break;
            }
        }

        const uint32_t actual_payload_crc = RecoveryJournal::crc32(payload.data(), payload.size());
        if (actual_payload_crc != expected_payload_crc) {
            mark_truncated("WAL payload CRC32 mismatch");
            break;
        }

        auto jres = scene::parse_json(payload);
        if (!jres || !jres->is_object()) {
            mark_truncated("Corrupt JSON payload inside WAL record");
            break;
        }

        const auto rec_type = static_cast<WalRecordType>(raw_type);
        bool apply_ok = true;

        switch (rec_type) {
            case WalRecordType::BaseSnapshot: {
                std::string stscene_text;
                if (!json_get_string(*jres, "stscene", stscene_text)) {
                    apply_ok = false;
                    break;
                }
                auto parsed = parse_validated_scene(stscene_text);
                if (!parsed) {
                    apply_ok = false;
                    break;
                }
                res.base_doc = *parsed;
                res.has_base_doc = true;
                if (!res.has_doc) {
                    res.current_doc = *parsed;
                    res.has_doc = true;
                }
                std::string brev;
                if (json_get_string(*jres, "base_revision", brev) && !brev.empty()) {
                    res.base_revision = std::move(brev);
                } else {
                    res.base_revision = scene::compute_scene_revision(*parsed).token;
                }
                break;
            }
            case WalRecordType::ExecuteCommand: {
                std::string label;
                (void)json_get_string(*jres, "label", label);
                if (label.empty()) {
                    label = "Edit";
                }
                uint64_t merge_token = 0u;
                (void)json_get_u64(*jres, "merge_token", merge_token);

                std::string after_text;
                if (!json_get_string(*jres, "after_stscene", after_text)) {
                    apply_ok = false;
                    break;
                }
                auto after_parsed = parse_validated_scene(after_text);
                if (!after_parsed) {
                    apply_ok = false;
                    break;
                }

                scene::SceneDocument before_doc{};
                std::string before_text;
                if (json_get_string(*jres, "before_stscene", before_text) && !before_text.empty()) {
                    auto before_parsed = parse_validated_scene(before_text);
                    if (!before_parsed) {
                        apply_ok = false;
                        break;
                    }
                    before_doc = std::move(*before_parsed);
                    if (!res.has_base_doc) {
                        res.base_doc = before_doc;
                        res.has_base_doc = true;
                        if (res.base_revision.empty()) {
                            res.base_revision = scene::compute_scene_revision(before_doc).token;
                        }
                    }
                } else if (res.has_doc) {
                    before_doc = res.current_doc;
                } else {
                    apply_ok = false;
                    break;
                }

                std::vector<std::string> before_sel = json_get_string_array(*jres, "before_selection");
                std::vector<std::string> after_sel = json_get_string_array(*jres, "after_selection");

                res.redo_entries.clear();
                if (merge_token != 0u && !res.undo_entries.empty() &&
                    res.undo_entries.back().merge_token == merge_token) {
                    res.undo_entries.back().after_doc = *after_parsed;
                    res.undo_entries.back().after_selection = after_sel;
                    res.undo_entries.back().label = std::move(label);
                } else {
                    RecoveredUndoEntry entry{};
                    entry.label = std::move(label);
                    entry.before_doc = std::move(before_doc);
                    entry.after_doc = *after_parsed;
                    entry.before_selection = std::move(before_sel);
                    entry.after_selection = after_sel;
                    entry.merge_token = merge_token;
                    res.undo_entries.push_back(std::move(entry));
                    if (res.undo_entries.size() > UndoStack::kMaxUndoDepth) {
                        res.undo_entries.erase(res.undo_entries.begin());
                    }
                }
                res.current_doc = std::move(*after_parsed);
                res.has_doc = true;
                res.selection = std::move(after_sel);
                res.has_unsaved_edits = true;
                break;
            }
            case WalRecordType::Undo: {
                uint64_t steps = 1u;
                (void)json_get_u64(*jres, "steps", steps);
                const uint64_t bounded_steps = std::min<uint64_t>(steps, res.undo_entries.size());
                for (uint64_t s = 0u; s < bounded_steps; ++s) {
                    RecoveredUndoEntry top = std::move(res.undo_entries.back());
                    res.undo_entries.pop_back();
                    res.current_doc = top.before_doc;
                    res.has_doc = true;
                    res.selection = top.before_selection;
                    res.redo_entries.push_back(std::move(top));
                    if (res.redo_entries.size() > UndoStack::kMaxUndoDepth) {
                        res.redo_entries.erase(res.redo_entries.begin());
                    }
                }
                // Fallback if undo stack was truncated/evicted: apply explicit after_stscene snapshot.
                std::string after_text;
                if (bounded_steps < steps &&
                    json_get_string(*jres, "after_stscene", after_text) && !after_text.empty()) {
                    auto after_parsed = parse_validated_scene(after_text);
                    if (!after_parsed) {
                        apply_ok = false;
                        break;
                    }
                    if (res.has_doc && !(*after_parsed == res.current_doc)) {
                        RecoveredUndoEntry synth{};
                        synth.label = "Undo";
                        synth.before_doc = *after_parsed;
                        synth.after_doc = res.current_doc;
                        res.redo_entries.push_back(std::move(synth));
                        if (res.redo_entries.size() > UndoStack::kMaxUndoDepth) {
                            res.redo_entries.erase(res.redo_entries.begin());
                        }
                    }
                    res.current_doc = std::move(*after_parsed);
                    res.has_doc = true;
                }
                res.has_unsaved_edits = true;
                break;
            }
            case WalRecordType::Redo: {
                uint64_t steps = 1u;
                (void)json_get_u64(*jres, "steps", steps);
                const uint64_t bounded_steps = std::min<uint64_t>(steps, res.redo_entries.size());
                for (uint64_t s = 0u; s < bounded_steps; ++s) {
                    RecoveredUndoEntry top = std::move(res.redo_entries.back());
                    res.redo_entries.pop_back();
                    res.current_doc = top.after_doc;
                    res.has_doc = true;
                    res.selection = top.after_selection;
                    res.undo_entries.push_back(std::move(top));
                    if (res.undo_entries.size() > UndoStack::kMaxUndoDepth) {
                        res.undo_entries.erase(res.undo_entries.begin());
                    }
                }
                // Fallback if redo stack was unavailable: apply explicit after_stscene snapshot.
                std::string after_text;
                if (bounded_steps < steps &&
                    json_get_string(*jres, "after_stscene", after_text) && !after_text.empty()) {
                    auto after_parsed = parse_validated_scene(after_text);
                    if (!after_parsed) {
                        apply_ok = false;
                        break;
                    }
                    if (res.has_doc && !(*after_parsed == res.current_doc)) {
                        RecoveredUndoEntry synth{};
                        synth.label = "Redo";
                        synth.before_doc = res.current_doc;
                        synth.after_doc = *after_parsed;
                        res.undo_entries.push_back(std::move(synth));
                        if (res.undo_entries.size() > UndoStack::kMaxUndoDepth) {
                            res.undo_entries.erase(res.undo_entries.begin());
                        }
                    }
                    res.current_doc = std::move(*after_parsed);
                    res.has_doc = true;
                }
                res.has_unsaved_edits = true;
                break;
            }
            case WalRecordType::SaveCheckpoint: {
                std::string saved_rev;
                if (json_get_string(*jres, "base_revision", saved_rev) && !saved_rev.empty()) {
                    res.base_revision = std::move(saved_rev);
                }
                std::string stscene_text;
                if (json_get_string(*jres, "stscene", stscene_text) && !stscene_text.empty()) {
                    auto parsed = parse_validated_scene(stscene_text);
                    if (!parsed) {
                        apply_ok = false;
                        break;
                    }
                    res.base_doc = *parsed;
                    res.has_base_doc = true;
                    res.current_doc = std::move(*parsed);
                    res.has_doc = true;
                }
                // Note: undo_entries & redo_entries stay intact across SaveCheckpoint so post-save
                // Undo/Redo across a Save boundary replays with 100% fidelity!
                res.has_unsaved_edits = false;
                break;
            }
            case WalRecordType::AutosaveCheckpoint: {
                // Informational watermark record; no doc mutation required.
                break;
            }
        }

        if (!apply_ok) {
            mark_truncated("Invalid scene document or schema inside WAL record");
            break;
        }

        offset += RecoveryJournal::kWalHeaderBytes + static_cast<uint64_t>(payload_len);
        prev_seq = seq;
        res.last_seq = seq;
        ++res.valid_records;
        ++records_seen;
    }

    if (!res.truncated_tail_detected && offset < res.file_bytes) {
        mark_truncated("WAL record count exceeded maximum safety cap");
    }

    return res;
}

void recompute_plan_disk_and_merge(RecoveryPlan& plan) {
    plan.has_disk_doc = false;
    plan.disk_doc = {};
    plan.status.disk_revision.clear();
    plan.has_merged_doc = false;
    plan.merged_doc = {};
    plan.status.external_revision_changed = false;
    plan.status.merge_clean = false;
    plan.status.merge_conflicts.clear();

    std::error_code disk_ec;
    const auto disk_sym = std::filesystem::symlink_status(plan.status.scene_path, disk_ec);
    const bool disk_exists = !disk_ec && disk_sym.type() != std::filesystem::file_type::not_found;
    if (disk_exists) {
        auto disk_bytes = read_bounded_file(plan.status.scene_path, kMaxReadTextBytes);
        if (disk_bytes) {
            auto disk_parsed = parse_validated_scene(*disk_bytes);
            if (disk_parsed) {
                plan.disk_doc = std::move(*disk_parsed);
                plan.has_disk_doc = true;
                plan.status.disk_revision = scene::compute_scene_revision(plan.disk_doc).token;
            } else {
                plan.status.disk_revision = "<unparseable>";
            }
        } else {
            plan.status.disk_revision = "<unparseable>";
        }
    }

    if (plan.status.base_absent) {
        if (disk_exists) {
            plan.status.external_revision_changed = true;
        }
    } else if (!plan.status.base_revision.empty() &&
               plan.status.disk_revision != plan.status.base_revision) {
        plan.status.external_revision_changed = true;
    }

    if (plan.status.external_revision_changed && plan.has_recovered_doc &&
        plan.has_base_doc && plan.has_disk_doc) {
        scene::SceneMergeResult mres =
            scene::merge_scene_documents(plan.base_doc, plan.recovered_doc, plan.disk_doc);
        plan.merged_doc = std::move(mres.merged_doc);
        plan.has_merged_doc = true;
        plan.status.merge_conflicts = std::move(mres.conflicts);
        plan.status.merge_clean = plan.status.merge_conflicts.empty();
    } else if (!plan.status.external_revision_changed && plan.has_recovered_doc) {
        plan.status.merge_clean = true;
    }
}

[[nodiscard]] Result<RecoveryPlan> build_plan_internal(const RecoveryJournalOptions& opts,
                                                       bool assume_lock_held_by_self) {
    if (opts.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "RecoveryJournal requires non-empty scene_path"));
    }

    RecoveryPlan plan{};
    plan.status.scene_path = opts.scene_path;
    plan.status.recovery_dir = RecoveryJournal::resolve_recovery_dir(opts);

    const std::filesystem::path lock_p = plan.status.recovery_dir / "session.lock";
    const std::filesystem::path sentinel_p = plan.status.recovery_dir / "session.sentinel";
    const std::filesystem::path wal_p = plan.status.recovery_dir / "edit.wal";
    const std::filesystem::path autosave_p = plan.status.recovery_dir / "autosave.stscene";
    const std::filesystem::path autosave_meta_p = plan.status.recovery_dir / "autosave.meta.json";
    const std::filesystem::path base_p = plan.status.recovery_dir / "base.stscene";

    if (!assume_lock_held_by_self && probe_live_peer_lock(lock_p)) {
        plan.status.live_peer_active = true;
        plan.status.unclean_shutdown = false;
        plan.status.recovery_available = false;
        std::error_code sec;
        if (std::filesystem::exists(sentinel_p, sec) && !sec) {
            plan.status.sentinel_present = true;
            const ParsedSentinel sent = load_sentinel(sentinel_p);
            if (sent.valid) {
                plan.status.session_id = sent.session_id;
                plan.status.session_pid = sent.pid;
                plan.status.session_host = sent.host;
                plan.status.session_start_epoch_ms = sent.start_epoch_ms;
                plan.status.base_revision = sent.base_revision;
                plan.status.base_absent = sent.base_absent;
            }
        }
        return plan;
    }

    std::error_code ec;
    plan.status.sentinel_present = std::filesystem::exists(sentinel_p, ec) && !ec;
    ParsedSentinel sent{};
    if (plan.status.sentinel_present) {
        sent = load_sentinel(sentinel_p);
        plan.status.unclean_shutdown = true;
        if (sent.valid) {
            plan.status.session_id = sent.session_id;
            plan.status.session_pid = sent.pid;
            plan.status.session_host = sent.host;
            plan.status.session_start_epoch_ms = sent.start_epoch_ms;
            plan.status.base_revision = sent.base_revision;
            plan.status.base_absent = sent.base_absent;
        }
    }

    // Preliminary disk read so canonical doc can serve as fallback base_doc if base.stscene is absent.
    recompute_plan_disk_and_merge(plan);

    // Load stored base snapshot (`base.stscene`), falling back to canonical disk doc if revisions match.
    if (std::filesystem::exists(base_p, ec) && !ec) {
        if (auto bbytes = read_bounded_file(base_p, kMaxReadTextBytes)) {
            if (auto bparsed = parse_validated_scene(*bbytes)) {
                plan.base_doc = std::move(*bparsed);
                plan.has_base_doc = true;
                if (plan.status.base_revision.empty() && !plan.status.base_absent) {
                    plan.status.base_revision = scene::compute_scene_revision(plan.base_doc).token;
                }
            }
        }
    }
    if (!plan.has_base_doc && plan.has_disk_doc &&
        (plan.status.base_revision.empty() || plan.status.base_revision == plan.status.disk_revision)) {
        plan.base_doc = plan.disk_doc;
        plan.has_base_doc = true;
        if (plan.status.base_revision.empty()) {
            plan.status.base_revision = plan.status.disk_revision;
        }
    }

    // Load & verify optional atomic autosave snapshot.
    ParsedAutosave autosave = load_autosave_snapshot(autosave_p, autosave_meta_p);
    plan.status.autosave_present = autosave.present;
    plan.status.autosave_valid = autosave.valid;
    plan.status.autosave_corrupt = autosave.corrupt;
    plan.status.autosave_wal_seq = autosave.wal_seq_watermark;
    plan.status.autosave_timestamp_ms = autosave.timestamp_ms;
    if (plan.status.base_revision.empty() && !autosave.base_revision.empty()) {
        plan.status.base_revision = autosave.base_revision;
    }

    // Replay WAL (tolerates torn/corrupt tails with strict payload & record caps).
    WalReplayResult wal = replay_wal_file(
        wal_p,
        plan.has_base_doc ? &plan.base_doc : nullptr,
        plan.status.base_revision);
    plan.status.wal_present = wal.wal_present;
    plan.status.wal_valid_records = wal.valid_records;
    plan.status.wal_last_seq = wal.last_seq;
    plan.status.wal_file_bytes = wal.file_bytes;
    plan.status.truncated_tail_detected = wal.truncated_tail_detected;
    plan.status.discarded_tail_bytes = wal.discarded_tail_bytes;
    plan.status.truncation_reason = wal.truncation_reason;
    if (wal.has_base_doc) {
        // SaveCheckpoint inside WAL may have updated base_doc / base_revision cleanly.
        if (!plan.has_base_doc || (!wal.base_revision.empty() && wal.base_revision != plan.status.base_revision)) {
            plan.base_doc = wal.base_doc;
            plan.has_base_doc = true;
        }
    }
    if (!wal.base_revision.empty() && plan.status.base_revision.empty()) {
        plan.status.base_revision = wal.base_revision;
    }

    // Choose best recovered state: WAL replay (with full undo/redo history) preferred whenever
    // WAL has unsaved edits at or ahead of autosave; fallback to autosave if WAL is absent or
    // lost records that were already captured in autosave.
    const bool wal_has_state = wal.has_doc && wal.has_unsaved_edits;
    const bool autosave_strictly_newer =
        autosave.valid && (!wal_has_state || (autosave.wal_seq_watermark > wal.last_seq));

    if (autosave_strictly_newer) {
        plan.recovered_doc = autosave.doc;
        plan.has_recovered_doc = true;
        plan.status.used_autosave_fallback = true;
        if (plan.has_base_doc && !(plan.base_doc == plan.recovered_doc)) {
            RecoveredUndoEntry synth{};
            synth.label = "Recovered Autosave";
            synth.before_doc = plan.base_doc;
            synth.after_doc = plan.recovered_doc;
            plan.undo_entries.push_back(std::move(synth));
        }
    } else if (wal_has_state) {
        plan.recovered_doc = std::move(wal.current_doc);
        plan.has_recovered_doc = true;
        plan.undo_entries = std::move(wal.undo_entries);
        plan.redo_entries = std::move(wal.redo_entries);
        plan.recovered_selection = std::move(wal.selection);
    }

    if (plan.has_recovered_doc) {
        plan.status.recovered_revision = scene::compute_scene_revision(plan.recovered_doc).token;
    }

    plan.status.undo_depth = static_cast<uint32_t>(plan.undo_entries.size());
    plan.status.redo_depth = static_cast<uint32_t>(plan.redo_entries.size());
    plan.status.undo_labels.reserve(plan.undo_entries.size());
    for (const RecoveredUndoEntry& e : plan.undo_entries) {
        plan.status.undo_labels.push_back(e.label);
    }
    plan.status.redo_labels.reserve(plan.redo_entries.size());
    for (const RecoveredUndoEntry& e : plan.redo_entries) {
        plan.status.redo_labels.push_back(e.label);
    }

    // Recompute external canonical divergence & 3-way merge now that recovered_doc & base_doc are finalized.
    recompute_plan_disk_and_merge(plan);

    // Determine whether actionable recovery is available.
    if (plan.has_recovered_doc) {
        const bool differs_from_disk = !plan.has_disk_doc ||
            (plan.status.recovered_revision != plan.status.disk_revision);
        const bool has_history = !plan.undo_entries.empty() || !plan.redo_entries.empty();
        if (differs_from_disk || (plan.status.unclean_shutdown && has_history)) {
            plan.status.recovery_available = true;
        }
    }

    return plan;
}

void remove_recovery_artifacts(const std::filesystem::path& dir) noexcept {
    remove_file_quiet(dir / "session.sentinel");
    remove_file_quiet(dir / "edit.wal");
    remove_file_quiet(dir / "autosave.stscene");
    remove_file_quiet(dir / "autosave.meta.json");
    remove_file_quiet(dir / "base.stscene");
}

void prune_empty_recovery_dirs(const std::filesystem::path& dir) noexcept {
    if (dir.empty()) {
        return;
    }
    std::error_code ec;
    // std::filesystem::remove only removes a directory if it is completely empty.
    (void)std::filesystem::remove(dir, ec);
    if (dir.has_parent_path()) {
        const std::filesystem::path parent = dir.parent_path();
        if (parent.filename() == ".stratum_recovery") {
            std::error_code pec;
            (void)std::filesystem::remove(parent, pec);
        }
    }
}

[[nodiscard]] Result<std::string> build_compacted_wal_bytes(
    const scene::SceneDocument& base_doc,
    const scene::SceneRevision& base_revision,
    bool base_absent,
    const std::vector<RecoveredUndoEntry>& undo_entries,
    const std::vector<RecoveredUndoEntry>& redo_entries,
    const scene::SceneDocument& current_doc,
    bool include_save_checkpoint,
    const scene::SceneDocument* autosave_doc,
    uint64_t& out_next_seq,
    uint64_t* out_autosave_watermark = nullptr) {
    std::string out_bytes;
    uint64_t seq = 1u;

    auto append_encoded = [&](WalRecordType t, const scene::JsonValue& payload) -> Status {
        auto enc = encode_wal_frame(t, seq, payload);
        if (!enc) {
            return std::unexpected(enc.error());
        }
        out_bytes.append(*enc);
        ++seq;
        return {};
    };

    // Initial BaseSnapshot
    {
        scene::JsonValue bp = scene::JsonValue::make_object();
        bp.set("base_revision", base_revision.token);
        bp.set("base_absent", base_absent);
        bp.set("stscene", scene::format_stscene(base_doc));
        if (auto st = append_encoded(WalRecordType::BaseSnapshot, bp); !st) {
            return std::unexpected(st.error());
        }
    }

    scene::SceneRevision running_rev = scene::compute_scene_revision(base_doc);
    auto append_exec_entry = [&](const RecoveredUndoEntry& e) -> Status {
        const scene::SceneRevision b_rev = scene::compute_scene_revision(e.before_doc);
        const scene::SceneRevision a_rev = scene::compute_scene_revision(e.after_doc);
        scene::JsonValue ep = scene::JsonValue::make_object();
        ep.set("label", e.label.empty() ? std::string("Edit") : e.label);
        ep.set("merge_token", e.merge_token);
        ep.set("before_rev", b_rev.token);
        ep.set("after_rev", a_rev.token);
        if (seq <= 2u || b_rev != running_rev) {
            ep.set("before_stscene", scene::format_stscene(e.before_doc));
        }
        ep.set("after_stscene", scene::format_stscene(e.after_doc));
        if (!e.before_selection.empty()) {
            ep.set("before_selection", make_string_array_json(e.before_selection));
        }
        if (!e.after_selection.empty()) {
            ep.set("after_selection", make_string_array_json(e.after_selection));
        }
        if (auto st = append_encoded(WalRecordType::ExecuteCommand, ep); !st) {
            return st;
        }
        running_rev = a_rev;
        return {};
    };

    for (const RecoveredUndoEntry& e : undo_entries) {
        if (auto st = append_exec_entry(e); !st) {
            return std::unexpected(st.error());
        }
    }

    if (!redo_entries.empty()) {
        for (auto it = redo_entries.rbegin(); it != redo_entries.rend(); ++it) {
            if (auto st = append_exec_entry(*it); !st) {
                return std::unexpected(st.error());
            }
        }
        scene::JsonValue up = scene::JsonValue::make_object();
        up.set("steps", static_cast<uint32_t>(redo_entries.size()));
        up.set("undo_depth", static_cast<uint64_t>(undo_entries.size()));
        up.set("redo_depth", static_cast<uint64_t>(redo_entries.size()));
        up.set("after_stscene", scene::format_stscene(current_doc));
        if (auto st = append_encoded(WalRecordType::Undo, up); !st) {
            return std::unexpected(st.error());
        }
    }

    if (include_save_checkpoint) {
        scene::JsonValue cp = scene::JsonValue::make_object();
        cp.set("base_revision", base_revision.token);
        cp.set("stscene", scene::format_stscene(current_doc));
        if (auto st = append_encoded(WalRecordType::SaveCheckpoint, cp); !st) {
            return std::unexpected(st.error());
        }
    }

    const uint64_t watermark = (seq > 1u) ? (seq - 1u) : 0u;
    if (out_autosave_watermark) {
        *out_autosave_watermark = watermark;
    }

    if (autosave_doc) {
        scene::JsonValue acp = scene::JsonValue::make_object();
        acp.set("autosave_revision", scene::compute_scene_revision(*autosave_doc).token);
        acp.set("wal_seq_watermark", watermark);
        acp.set("undo_depth", static_cast<uint64_t>(undo_entries.size()));
        acp.set("redo_depth", static_cast<uint64_t>(redo_entries.size()));
        if (auto st = append_encoded(WalRecordType::AutosaveCheckpoint, acp); !st) {
            return std::unexpected(st.error());
        }
    }

    out_next_seq = seq;
    return out_bytes;
}

} // namespace

// ============================================================================
// RecoveryPlan Helpers
// ============================================================================

void RecoveryPlan::populate_undo_stack(UndoStack& stack) const {
    std::vector<std::unique_ptr<IEditorCommand>> ucmds;
    ucmds.reserve(undo_entries.size());
    for (const RecoveredUndoEntry& e : undo_entries) {
        ucmds.push_back(std::make_unique<SceneSnapshotCommand>(
            e.before_doc, e.after_doc, e.label, e.before_selection, e.after_selection, e.merge_token));
    }

    std::vector<std::unique_ptr<IEditorCommand>> rcmds;
    rcmds.reserve(redo_entries.size());
    for (const RecoveredUndoEntry& e : redo_entries) {
        rcmds.push_back(std::make_unique<SceneSnapshotCommand>(
            e.before_doc, e.after_doc, e.label, e.before_selection, e.after_selection, e.merge_token));
    }

    stack.restore_stacks(std::move(ucmds), std::move(rcmds));
}

// ============================================================================
// RecoveryJournal Static Helpers
// ============================================================================

uint32_t RecoveryJournal::crc32(const void* data, size_t size) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    if (!data || size == 0u) {
        return crc ^ 0xFFFFFFFFu;
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < size; ++i) {
        crc = kCrc32Table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return crc ^ 0xFFFFFFFFu;
}

std::filesystem::path RecoveryJournal::default_recovery_dir(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) {
        return {};
    }
    const std::filesystem::path parent = scene_path.has_parent_path()
        ? scene_path.parent_path()
        : std::filesystem::path(".");
    const std::string key_str = canonical_path_key(scene_path);
    const uint64_t hash = fnv1a_64(key_str);
    return parent / ".stratum_recovery" / std::format("{:016x}", hash);
}

std::filesystem::path RecoveryJournal::resolve_recovery_dir(const RecoveryJournalOptions& opts) {
    if (!opts.recovery_dir.empty()) {
        return opts.recovery_dir;
    }
    return default_recovery_dir(opts.scene_path);
}

Result<RecoveryStatus> RecoveryJournal::inspect(const RecoveryJournalOptions& opts) {
    auto plan = build_plan_internal(opts, false);
    if (!plan) {
        return std::unexpected(plan.error());
    }
    return std::move(plan->status);
}

Result<RecoveryPlan> RecoveryJournal::build_recovery_plan(const RecoveryJournalOptions& opts) {
    return build_plan_internal(opts, false);
}

void RecoveryJournal::refresh_plan_against_disk(RecoveryPlan& plan) {
    recompute_plan_disk_and_merge(plan);
}

Result<RecoveryApplyResult> RecoveryJournal::recover_to_disk(const RecoveryJournalOptions& opts,
                                                             RecoveryApplyMode mode,
                                                             const scene::SceneLockOptions& lock_opts) {
    if (opts.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "RecoveryJournal::recover_to_disk requires non-empty scene_path"));
    }

    const std::filesystem::path dir = resolve_recovery_dir(opts);
    std::error_code dir_ec;
    if (!std::filesystem::exists(dir, dir_ec) || dir_ec) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "No pending crash recovery found for scene: " + opts.scene_path.string()));
    }

    // Hold exclusive non-blocking session.lock across the ENTIRE inspect -> CAS save -> cleanup window!
    auto lock_res = ScopedRecoverySessionLock::try_acquire(dir / "session.lock");
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }
    ScopedRecoverySessionLock held_session_lock = std::move(*lock_res);

    auto plan_res = build_plan_internal(opts, true);
    if (!plan_res) {
        return std::unexpected(plan_res.error());
    }
    RecoveryPlan plan = std::move(*plan_res);
    if (!plan.status.recovery_available || !plan.has_recovered_doc) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "No pending crash recovery found for scene: " + opts.scene_path.string()));
    }

    scene::SceneDocument target_doc{};
    bool used_merge = false;
    scene::SceneWriteCondition write_cond = scene::SceneWriteCondition::force_replace();

    if (plan.status.external_revision_changed) {
        if (mode == RecoveryApplyMode::Strict) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Canonical scene '{}' changed externally since crash (base={}, disk={}, merge_conflicts={}); "
                            "refusing silent overwrite (use --merge or --force)",
                            opts.scene_path.filename().string(),
                            plan.status.base_revision.empty() ? "<absent>" : plan.status.base_revision,
                            plan.status.disk_revision.empty() ? "<missing>" : plan.status.disk_revision,
                            plan.status.merge_conflicts.size())));
        }
        if (mode == RecoveryApplyMode::Merge || mode == RecoveryApplyMode::ForceMerge) {
            if (!plan.has_merged_doc) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Cannot 3-way merge recovery: canonical disk scene or base snapshot is unavailable/unparseable"));
            }
            if (!plan.status.merge_clean && mode == RecoveryApplyMode::Merge) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("3-way recovery merge has {} overlapping conflict(s); resolve manually or pass --force",
                                plan.status.merge_conflicts.size())));
            }
            target_doc = plan.merged_doc;
            used_merge = true;
            write_cond = (!plan.status.disk_revision.empty() && plan.status.disk_revision != "<unparseable>")
                ? scene::SceneWriteCondition::expected(plan.status.disk_revision)
                : scene::SceneWriteCondition::force_replace();
        } else {
            // ForceLocal
            target_doc = plan.recovered_doc;
            write_cond = scene::SceneWriteCondition::force_replace();
        }
    } else {
        target_doc = plan.recovered_doc;
        if (plan.status.base_absent && plan.status.disk_revision.empty()) {
            write_cond = scene::SceneWriteCondition::must_be_absent();
        } else if (!plan.status.disk_revision.empty() && plan.status.disk_revision != "<unparseable>") {
            write_cond = scene::SceneWriteCondition::expected(plan.status.disk_revision);
        } else {
            write_cond = scene::SceneWriteCondition::force_replace();
        }
    }

    if (auto vst = scene::validate_scene(target_doc); !vst) {
        return std::unexpected(vst.error());
    }

    scene::SceneRevision new_rev{};
    scene::SaveConflictInfo cinfo{};
    if (auto sst = scene::save_stscene_atomic(
            opts.scene_path, target_doc, write_cond, &new_rev, &cinfo, lock_opts); !sst) {
        return std::unexpected(sst.error());
    }

    // Remove recovery artifacts & session.lock while STILL holding held_session_lock!
    remove_recovery_artifacts(plan.status.recovery_dir);
    held_session_lock.release(true);
    prune_empty_recovery_dirs(plan.status.recovery_dir);
    std::filesystem::path legacy_autosave = opts.scene_path;
    legacy_autosave += ".autosave";
    remove_file_quiet(legacy_autosave);

    RecoveryApplyResult result{};
    result.status = std::move(plan.status);
    result.applied_doc = std::move(target_doc);
    result.new_revision = std::move(new_rev);
    result.merged = used_merge;
    result.wrote_disk = true;
    result.restored_undo_depth = static_cast<uint32_t>(plan.undo_entries.size());
    result.restored_redo_depth = static_cast<uint32_t>(plan.redo_entries.size());
    return result;
}

Status RecoveryJournal::discard(const RecoveryJournalOptions& opts) {
    if (opts.scene_path.empty() && opts.recovery_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "RecoveryJournal::discard requires scene_path or recovery_dir"));
    }
    const std::filesystem::path dir = resolve_recovery_dir(opts);
    std::error_code ex_ec;
    if (std::filesystem::exists(dir, ex_ec) && !ex_ec) {
        // Acquire and hold exclusive non-blocking session.lock across the ENTIRE artifact removal!
        auto lock_res = ScopedRecoverySessionLock::try_acquire(dir / "session.lock");
        if (!lock_res) {
            return std::unexpected(lock_res.error());
        }
        remove_recovery_artifacts(dir);
        lock_res->release(true);
        prune_empty_recovery_dirs(dir);
    }
    if (!opts.scene_path.empty()) {
        std::filesystem::path legacy_autosave = opts.scene_path;
        legacy_autosave += ".autosave";
        remove_file_quiet(legacy_autosave);
    }
    return {};
}

scene::JsonValue RecoveryJournal::status_to_json(const RecoveryStatus& st) {
    scene::JsonValue obj = scene::JsonValue::make_object();
    obj.set("scene_path", st.scene_path.string());
    obj.set("recovery_dir", st.recovery_dir.string());
    obj.set("sentinel_present", st.sentinel_present);
    obj.set("live_peer_active", st.live_peer_active);
    obj.set("unclean_shutdown", st.unclean_shutdown);
    obj.set("recovery_available", st.recovery_available);
    obj.set("session_id", st.session_id);
    obj.set("session_pid", st.session_pid);
    obj.set("session_host", st.session_host);
    obj.set("session_start_epoch_ms", st.session_start_epoch_ms);
    obj.set("base_revision", st.base_revision);
    obj.set("base_absent", st.base_absent);
    obj.set("disk_revision", st.disk_revision);
    obj.set("recovered_revision", st.recovered_revision);
    obj.set("external_revision_changed", st.external_revision_changed);
    obj.set("merge_clean", st.merge_clean);
    obj.set("merge_conflict_count", static_cast<uint64_t>(st.merge_conflicts.size()));

    scene::JsonValue conflicts = scene::JsonValue::make_array();
    conflicts.array_val.reserve(st.merge_conflicts.size());
    for (const scene::SceneMergeConflict& c : st.merge_conflicts) {
        scene::JsonValue co = scene::JsonValue::make_object();
        co.set("entity_name", c.entity_name);
        co.set("field", c.field);
        co.set("base_value", c.base_value);
        co.set("local_value", c.local_value);
        co.set("remote_value", c.remote_value);
        conflicts.push_back(std::move(co));
    }
    obj.set("merge_conflicts", std::move(conflicts));

    obj.set("wal_present", st.wal_present);
    obj.set("wal_valid_records", st.wal_valid_records);
    obj.set("wal_last_seq", st.wal_last_seq);
    obj.set("wal_file_bytes", st.wal_file_bytes);
    obj.set("truncated_tail_detected", st.truncated_tail_detected);
    obj.set("discarded_tail_bytes", st.discarded_tail_bytes);
    obj.set("truncation_reason", st.truncation_reason);

    obj.set("autosave_present", st.autosave_present);
    obj.set("autosave_valid", st.autosave_valid);
    obj.set("autosave_corrupt", st.autosave_corrupt);
    obj.set("used_autosave_fallback", st.used_autosave_fallback);
    obj.set("autosave_wal_seq", st.autosave_wal_seq);
    obj.set("autosave_timestamp_ms", st.autosave_timestamp_ms);

    obj.set("undo_depth", st.undo_depth);
    obj.set("redo_depth", st.redo_depth);
    obj.set("undo_labels", make_string_array_json(st.undo_labels));
    obj.set("redo_labels", make_string_array_json(st.redo_labels));
    return obj;
}

// ============================================================================
// RecoveryJournal Live Session Lifecycle
// ============================================================================

RecoveryJournal::RecoveryJournal() noexcept = default;

RecoveryJournal::~RecoveryJournal() noexcept {
    close(pending_recovery_unadopted_);
}

Status RecoveryJournal::open(const RecoveryJournalOptions& opts,
                             const scene::SceneDocument& base_doc,
                             const scene::SceneRevision& base_revision,
                             bool base_absent,
                             RecoveryPlan* out_pending_plan) {
    close(false);

    if (opts.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "RecoveryJournal::open requires non-empty scene_path"));
    }

    const std::filesystem::path dir = resolve_recovery_dir(opts);
    std::error_code mk_ec;
    std::filesystem::create_directories(dir, mk_ec);
    if (mk_ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating recovery directory '" + dir.string() +
                                              "': " + mk_ec.message()));
    }

    const std::filesystem::path lock_p = dir / "session.lock";
    auto lock_res = ScopedRecoverySessionLock::try_acquire(lock_p);
    if (!lock_res) {
        return std::unexpected(lock_res.error());
    }

    canonical_lock_key_ = lock_res->key();
#if defined(_WIN32)
    lock_handle_ = lock_res->detach_handle();
#else
    lock_fd_ = lock_res->detach_fd();
#endif
    inproc_locked_ = true;

    options_ = opts;
    recovery_dir_ = dir;
    session_id_ = make_session_id();
    start_epoch_ms_ = now_epoch_ms();
    base_doc_ = base_doc;
    base_revision_ = base_revision;
    base_absent_ = base_absent;
    last_wal_doc_rev_ = scene::compute_scene_revision(base_doc);
    undo_history_.clear();
    redo_history_.clear();
    open_ = true;

    // Inspect any pre-existing crash artifacts while holding the exclusive session lock.
    auto prior_plan = build_plan_internal(options_, true);
    if (prior_plan && prior_plan->status.unclean_shutdown && prior_plan->status.recovery_available) {
        pending_recovery_unadopted_ = true;
        if (out_pending_plan) {
            *out_pending_plan = std::move(*prior_plan);
        }
        return {};
    }
    if (out_pending_plan && prior_plan) {
        *out_pending_plan = std::move(*prior_plan);
    }

    if (auto st = start_fresh_locked(base_doc, base_revision, base_absent); !st) {
        close(false);
        return st;
    }
    return {};
}

Status RecoveryJournal::start_fresh_locked(const scene::SceneDocument& base_doc,
                                           const scene::SceneRevision& base_revision,
                                           bool base_absent) {
    close_wal_handle();
    remove_recovery_artifacts(recovery_dir_);

    base_doc_ = base_doc;
    base_revision_ = base_revision.valid()
        ? base_revision
        : (base_absent ? scene::SceneRevision{} : scene::compute_scene_revision(base_doc));
    base_absent_ = base_absent;
    last_wal_doc_rev_ = scene::compute_scene_revision(base_doc);
    undo_history_.clear();
    redo_history_.clear();
    next_seq_ = 1u;
    edits_since_autosave_ = 0u;
    elapsed_since_autosave_sec_ = 0.0;
    pending_recovery_unadopted_ = false;

    const std::string base_text = scene::format_stscene(base_doc_);
    if (auto bst = core::os_write_file_atomic_durable(base_scene_path(), base_text, "base.tmp"); !bst) {
        return bst;
    }
    if (auto sst = write_sentinel_atomic(); !sst) {
        return sst;
    }
    if (auto wst = open_wal_for_append(true); !wst) {
        return wst;
    }

    scene::JsonValue payload = scene::JsonValue::make_object();
    payload.set("base_revision", base_revision_.token);
    payload.set("base_absent", base_absent_);
    payload.set("stscene", base_text);
    if (auto ast = append_wal_frame(WalRecordType::BaseSnapshot, payload); !ast) {
        return ast;
    }
    return {};
}

Status RecoveryJournal::write_sentinel_atomic() {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("version", static_cast<uint32_t>(1u));
    j.set("session_id", session_id_);
    j.set("pid", core::os_pid());
    j.set("host", core::os_hostname());
    j.set("start_epoch_ms", start_epoch_ms_);
    j.set("canonical_scene_path", canonical_path_key(options_.scene_path));
    j.set("base_revision", base_revision_.token);
    j.set("base_absent", base_absent_);
    const std::string text = scene::dump_json(j, 2);
    return core::os_write_file_atomic_durable(sentinel_path(), text, "sent.tmp");
}

Status RecoveryJournal::adopt_recovered_state(const scene::SceneDocument& current_doc,
                                              const scene::SceneDocument& new_base_doc,
                                              const scene::SceneRevision& new_base_revision,
                                              bool base_absent,
                                              const std::vector<RecoveredUndoEntry>& undo_entries,
                                              const std::vector<RecoveredUndoEntry>& redo_entries,
                                              const std::vector<std::string>& selection) {
    if (!open_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RecoveryJournal is not open"));
    }
    if (auto vst = scene::validate_scene(current_doc); !vst) {
        return vst;
    }

    const scene::SceneRevision eff_base_rev = new_base_revision.valid()
        ? new_base_revision
        : (base_absent ? scene::SceneRevision{} : scene::compute_scene_revision(new_base_doc));

    std::vector<RecoveredUndoEntry> eff_undo = undo_entries;
    if (eff_undo.empty() && redo_entries.empty() && !(current_doc == new_base_doc)) {
        eff_undo.push_back(RecoveredUndoEntry{
            "Recovered Scene", new_base_doc, current_doc, {}, selection, 0u
        });
    }

    // Build ALL adopted artifacts in memory and write them atomically via os_write_file_atomic_durable
    // WITHOUT deleting old WAL/autosave first — zero double-crash data-loss window!
    uint64_t new_next_seq = 1u;
    uint64_t watermark_seq = 0u;
    auto wal_bytes_res = build_compacted_wal_bytes(
        new_base_doc, eff_base_rev, base_absent,
        eff_undo, redo_entries, current_doc,
        false, &current_doc, new_next_seq, &watermark_seq);
    if (!wal_bytes_res) {
        return std::unexpected(wal_bytes_res.error());
    }

    const std::string base_text = scene::format_stscene(new_base_doc);
    const std::string autosave_text = scene::format_stscene(current_doc);
    const uint32_t autosave_crc = crc32(autosave_text.data(), autosave_text.size());
    const scene::SceneRevision cur_rev = scene::compute_scene_revision(current_doc);

    scene::JsonValue meta = scene::JsonValue::make_object();
    meta.set("version", static_cast<uint32_t>(1u));
    meta.set("session_id", session_id_);
    meta.set("canonical_scene_path", canonical_path_key(options_.scene_path));
    meta.set("base_revision", eff_base_rev.token);
    meta.set("autosave_revision", cur_rev.token);
    meta.set("wal_seq_watermark", watermark_seq);
    meta.set("undo_depth", static_cast<uint64_t>(eff_undo.size()));
    meta.set("redo_depth", static_cast<uint64_t>(redo_entries.size()));
    meta.set("timestamp_ms", now_epoch_ms());
    meta.set("autosave_crc32", autosave_crc);
    const std::string meta_text = scene::dump_json(meta, 2);

    close_wal_handle();
    if (auto st = core::os_write_file_atomic_durable(base_scene_path(), base_text, "base.tmp"); !st) {
        return st;
    }
    if (auto st = core::os_write_file_atomic_durable(autosave_scene_path(), autosave_text, "autosave.tmp"); !st) {
        return st;
    }
    if (auto st = core::os_write_file_atomic_durable(autosave_meta_path(), meta_text, "meta.tmp"); !st) {
        return st;
    }
    if (auto st = core::os_write_file_atomic_durable(wal_path(), *wal_bytes_res, "wal.tmp"); !st) {
        return st;
    }

    base_doc_ = new_base_doc;
    base_revision_ = eff_base_rev;
    base_absent_ = base_absent;
    if (auto st = write_sentinel_atomic(); !st) {
        return st;
    }
    if (auto st = open_wal_for_append(false); !st) {
        return st;
    }

    undo_history_ = std::move(eff_undo);
    redo_history_ = redo_entries;
    last_wal_doc_rev_ = cur_rev;
    next_seq_ = new_next_seq;
    edits_since_autosave_ = 0u;
    elapsed_since_autosave_sec_ = 0.0;
    ++autosave_count_;
    pending_recovery_unadopted_ = false;
    return {};
}

Status RecoveryJournal::discard_pending_and_start_fresh(const scene::SceneDocument& base_doc,
                                                        const scene::SceneRevision& base_revision,
                                                        bool base_absent) {
    if (!open_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RecoveryJournal is not open"));
    }
    return start_fresh_locked(base_doc, base_revision, base_absent);
}

Status RecoveryJournal::open_wal_for_append(bool truncate) {
    close_wal_handle();
    const std::filesystem::path wp = wal_path();

#if defined(_WIN32)
    const std::wstring wwp = wp.wstring();
    const DWORD disp = truncate ? CREATE_ALWAYS : OPEN_ALWAYS;
    HANDLE h = ::CreateFileW(
        wwp.c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        disp,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = ::GetLastError();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "CreateFileW failed for WAL '" + wp.string() +
                "' (Win32 error " + std::to_string(static_cast<unsigned long>(err)) + ")"));
    }
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_END)) {
        ::CloseHandle(h);
        return std::unexpected(make_error(ErrorCode::IoError, "SetFilePointerEx failed for WAL"));
    }
    wal_handle_ = static_cast<void*>(h);
#else
    int flags = O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC;
    if (truncate) {
        flags |= O_TRUNC;
    }
    int fd = -1;
    do {
        fd = ::open(wp.c_str(), flags, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        const int err = errno;
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "open() failed for WAL '" + wp.string() + "': " +
                std::error_code(err, std::generic_category()).message()));
    }
    wal_fd_ = fd;
    (void)core::os_sync_directory(recovery_dir_);
#endif
    return {};
}

void RecoveryJournal::close_wal_handle() noexcept {
#if defined(_WIN32)
    if (wal_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(wal_handle_));
        wal_handle_ = nullptr;
    }
#else
    if (wal_fd_ >= 0) {
        ::close(wal_fd_);
        wal_fd_ = -1;
    }
#endif
}

void RecoveryJournal::release_session_lock() noexcept {
#if defined(_WIN32)
    if (lock_handle_ != nullptr) {
        HANDLE h = static_cast<HANDLE>(lock_handle_);
        OVERLAPPED ov{};
        (void)::UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &ov);
        ::CloseHandle(h);
        lock_handle_ = nullptr;
    }
#else
    if (lock_fd_ >= 0) {
        ::close(lock_fd_);
        lock_fd_ = -1;
    }
#endif
    if (inproc_locked_ && !canonical_lock_key_.empty()) {
        inproc_session_locks().release(canonical_lock_key_);
    }
    inproc_locked_ = false;
    canonical_lock_key_.clear();
}

Status RecoveryJournal::append_wal_frame(WalRecordType type, const scene::JsonValue& payload) {
    if (!open_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RecoveryJournal is not open"));
    }
    if (pending_recovery_unadopted_) {
        if (auto st = start_fresh_locked(base_doc_, base_revision_, base_absent_); !st) {
            return st;
        }
    }

    auto frame_res = encode_wal_frame(type, next_seq_, payload);
    if (!frame_res) {
        return std::unexpected(frame_res.error());
    }
    const std::string& frame = *frame_res;

#if defined(_WIN32)
    if (wal_handle_ == nullptr) {
        if (auto st = open_wal_for_append(false); !st) {
            return st;
        }
    }
    HANDLE h = static_cast<HANDLE>(wal_handle_);
    size_t written_total = 0u;
    while (written_total < frame.size()) {
        const size_t rem = frame.size() - written_total;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 1024u * 1024u));
        DWORD written = 0u;
        if (!::WriteFile(h, frame.data() + written_total, chunk, &written, nullptr) || written == 0u) {
            return std::unexpected(make_error(ErrorCode::IoError, "WriteFile failed appending WAL record"));
        }
        written_total += static_cast<size_t>(written);
    }
    if (!::FlushFileBuffers(h)) {
        return std::unexpected(make_error(ErrorCode::IoError, "FlushFileBuffers failed on WAL"));
    }
#else
    if (wal_fd_ < 0) {
        if (auto st = open_wal_for_append(false); !st) {
            return st;
        }
    }
    size_t written_total = 0u;
    while (written_total < frame.size()) {
        const ssize_t n = ::write(wal_fd_, frame.data() + written_total, frame.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int err = errno;
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "write() failed appending WAL record: " +
                    std::error_code(err, std::generic_category()).message()));
        }
        if (n == 0) {
            return std::unexpected(make_error(ErrorCode::IoError, "write() returned 0 bytes on WAL"));
        }
        written_total += static_cast<size_t>(n);
    }
    int fsync_rc = 0;
    do {
        fsync_rc = ::fsync(wal_fd_);
    } while (fsync_rc < 0 && errno == EINTR);
    if (fsync_rc < 0) {
        const int err = errno;
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "fsync() failed on WAL: " +
                std::error_code(err, std::generic_category()).message()));
    }
#endif

    ++next_seq_;
    return {};
}

Status RecoveryJournal::record_execute(std::string_view label,
                                       const scene::SceneDocument& before_doc,
                                       const scene::SceneDocument& after_doc,
                                       const std::vector<std::string>& before_selection,
                                       const std::vector<std::string>& after_selection,
                                       uint64_t merge_token,
                                       size_t current_undo_depth,
                                       size_t current_redo_depth) {
    if (!open_) {
        return {};
    }
    if (pending_recovery_unadopted_) {
        if (auto st = start_fresh_locked(base_doc_, base_revision_, base_absent_); !st) {
            return st;
        }
    }

    const std::string eff_label = label.empty() ? std::string("Edit") : std::string(label);
    const scene::SceneRevision before_rev = scene::compute_scene_revision(before_doc);
    const scene::SceneRevision after_rev = scene::compute_scene_revision(after_doc);

    scene::JsonValue payload = scene::JsonValue::make_object();
    payload.set("label", eff_label);
    payload.set("merge_token", merge_token);
    payload.set("before_rev", before_rev.token);
    payload.set("after_rev", after_rev.token);
    if (next_seq_ <= 2u || before_rev != last_wal_doc_rev_) {
        payload.set("before_stscene", scene::format_stscene(before_doc));
    }
    payload.set("after_stscene", scene::format_stscene(after_doc));
    if (!before_selection.empty()) {
        payload.set("before_selection", make_string_array_json(before_selection));
    }
    if (!after_selection.empty()) {
        payload.set("after_selection", make_string_array_json(after_selection));
    }

    if (auto st = append_wal_frame(WalRecordType::ExecuteCommand, payload); !st) {
        return st;
    }

    // Mirror active undo/redo timeline for lossless compaction across SaveCheckpoint.
    redo_history_.clear();
    if (merge_token != 0u && !undo_history_.empty() &&
        undo_history_.back().merge_token == merge_token) {
        undo_history_.back().after_doc = after_doc;
        undo_history_.back().after_selection = after_selection;
        undo_history_.back().label = eff_label;
    } else {
        undo_history_.push_back(RecoveredUndoEntry{
            eff_label, before_doc, after_doc, before_selection, after_selection, merge_token
        });
        if (undo_history_.size() > UndoStack::kMaxUndoDepth) {
            undo_history_.erase(undo_history_.begin());
        }
    }

    last_wal_doc_rev_ = after_rev;
    ++edits_since_autosave_;

    if (options_.autosave_edit_threshold > 0u &&
        edits_since_autosave_ >= options_.autosave_edit_threshold) {
        return write_autosave(after_doc, current_undo_depth, current_redo_depth);
    }
    return {};
}

Status RecoveryJournal::record_undo(uint32_t steps,
                                    const scene::SceneDocument& current_doc,
                                    size_t current_undo_depth,
                                    size_t current_redo_depth) {
    if (!open_ || steps == 0u) {
        return {};
    }
    scene::JsonValue payload = scene::JsonValue::make_object();
    payload.set("steps", steps);
    payload.set("undo_depth", static_cast<uint64_t>(current_undo_depth));
    payload.set("redo_depth", static_cast<uint64_t>(current_redo_depth));
    payload.set("after_stscene", scene::format_stscene(current_doc));
    if (auto st = append_wal_frame(WalRecordType::Undo, payload); !st) {
        return st;
    }

    const size_t bounded = std::min<size_t>(static_cast<size_t>(steps), undo_history_.size());
    for (size_t i = 0u; i < bounded; ++i) {
        redo_history_.push_back(std::move(undo_history_.back()));
        undo_history_.pop_back();
        if (redo_history_.size() > UndoStack::kMaxUndoDepth) {
            redo_history_.erase(redo_history_.begin());
        }
    }

    last_wal_doc_rev_ = scene::compute_scene_revision(current_doc);
    ++edits_since_autosave_;
    if (options_.autosave_edit_threshold > 0u &&
        edits_since_autosave_ >= options_.autosave_edit_threshold) {
        return write_autosave(current_doc, current_undo_depth, current_redo_depth);
    }
    return {};
}

Status RecoveryJournal::record_redo(uint32_t steps,
                                    const scene::SceneDocument& current_doc,
                                    size_t current_undo_depth,
                                    size_t current_redo_depth) {
    if (!open_ || steps == 0u) {
        return {};
    }
    scene::JsonValue payload = scene::JsonValue::make_object();
    payload.set("steps", steps);
    payload.set("undo_depth", static_cast<uint64_t>(current_undo_depth));
    payload.set("redo_depth", static_cast<uint64_t>(current_redo_depth));
    payload.set("after_stscene", scene::format_stscene(current_doc));
    if (auto st = append_wal_frame(WalRecordType::Redo, payload); !st) {
        return st;
    }

    const size_t bounded = std::min<size_t>(static_cast<size_t>(steps), redo_history_.size());
    for (size_t i = 0u; i < bounded; ++i) {
        undo_history_.push_back(std::move(redo_history_.back()));
        redo_history_.pop_back();
        if (undo_history_.size() > UndoStack::kMaxUndoDepth) {
            undo_history_.erase(undo_history_.begin());
        }
    }

    last_wal_doc_rev_ = scene::compute_scene_revision(current_doc);
    ++edits_since_autosave_;
    if (options_.autosave_edit_threshold > 0u &&
        edits_since_autosave_ >= options_.autosave_edit_threshold) {
        return write_autosave(current_doc, current_undo_depth, current_redo_depth);
    }
    return {};
}

Status RecoveryJournal::write_autosave(const scene::SceneDocument& current_doc,
                                       size_t undo_depth,
                                       size_t redo_depth) {
    if (!open_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RecoveryJournal is not open"));
    }
    if (pending_recovery_unadopted_) {
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            "Cannot write autosave while prior crash recovery is pending; apply or discard recovery first"));
    }
    if (auto vst = scene::validate_scene(current_doc); !vst) {
        return vst;
    }

    const std::string text = scene::format_stscene(current_doc);
    const uint32_t content_crc = crc32(text.data(), text.size());
    const scene::SceneRevision rev = scene::compute_scene_revision(current_doc);
    const int64_t ts_ms = now_epoch_ms();
    const uint64_t watermark_seq = last_seq();

    if (auto st = core::os_write_file_atomic_durable(autosave_scene_path(), text, "autosave.tmp"); !st) {
        return st;
    }

    scene::JsonValue meta = scene::JsonValue::make_object();
    meta.set("version", static_cast<uint32_t>(1u));
    meta.set("session_id", session_id_);
    meta.set("canonical_scene_path", canonical_path_key(options_.scene_path));
    meta.set("base_revision", base_revision_.token);
    meta.set("autosave_revision", rev.token);
    meta.set("wal_seq_watermark", watermark_seq);
    meta.set("undo_depth", static_cast<uint64_t>(undo_depth));
    meta.set("redo_depth", static_cast<uint64_t>(redo_depth));
    meta.set("timestamp_ms", ts_ms);
    meta.set("autosave_crc32", content_crc);
    const std::string meta_text = scene::dump_json(meta, 2);
    if (auto st = core::os_write_file_atomic_durable(autosave_meta_path(), meta_text, "meta.tmp"); !st) {
        return st;
    }

    scene::JsonValue wal_cp = scene::JsonValue::make_object();
    wal_cp.set("autosave_revision", rev.token);
    wal_cp.set("wal_seq_watermark", watermark_seq);
    wal_cp.set("undo_depth", static_cast<uint64_t>(undo_depth));
    wal_cp.set("redo_depth", static_cast<uint64_t>(redo_depth));
    if (auto st = append_wal_frame(WalRecordType::AutosaveCheckpoint, wal_cp); !st) {
        return st;
    }

    edits_since_autosave_ = 0u;
    elapsed_since_autosave_sec_ = 0.0;
    ++autosave_count_;
    return {};
}

Status RecoveryJournal::tick_autosave(float dt_sec,
                                      const scene::SceneDocument& current_doc,
                                      size_t undo_depth,
                                      size_t redo_depth,
                                      bool has_unsaved_edits) {
    if (!open_ || pending_recovery_unadopted_ || !has_unsaved_edits) {
        return {};
    }
    if (options_.autosave_interval_sec <= 0.0f) {
        return {};
    }
    if (!std::isfinite(dt_sec) || dt_sec <= 0.0f) {
        return {};
    }
    elapsed_since_autosave_sec_ += static_cast<double>(dt_sec);
    if (elapsed_since_autosave_sec_ >= static_cast<double>(options_.autosave_interval_sec) &&
        edits_since_autosave_ > 0u) {
        return write_autosave(current_doc, undo_depth, redo_depth);
    }
    return {};
}

Status RecoveryJournal::record_save_checkpoint(const scene::SceneDocument& saved_doc,
                                               const scene::SceneRevision& new_base_revision) {
    if (!open_) {
        return {};
    }
    const scene::SceneRevision eff_rev = new_base_revision.valid()
        ? new_base_revision
        : scene::compute_scene_revision(saved_doc);

    // Compact WAL atomically while preserving active undo_history_ & redo_history_ so post-save
    // Undo/Redo across a Save boundary replays losslessly even after a subsequent SIGKILL!
    uint64_t new_next_seq = 1u;
    auto compacted_wal = build_compacted_wal_bytes(
        saved_doc, eff_rev, false,
        undo_history_, redo_history_, saved_doc,
        true, nullptr, new_next_seq, nullptr);
    if (!compacted_wal) {
        return std::unexpected(compacted_wal.error());
    }

    const std::string saved_text = scene::format_stscene(saved_doc);
    close_wal_handle();
    if (auto st = core::os_write_file_atomic_durable(base_scene_path(), saved_text, "base.tmp"); !st) {
        return st;
    }
    if (auto st = core::os_write_file_atomic_durable(wal_path(), *compacted_wal, "wal.tmp"); !st) {
        return st;
    }

    base_doc_ = saved_doc;
    base_revision_ = eff_rev;
    base_absent_ = false;
    if (auto st = write_sentinel_atomic(); !st) {
        return st;
    }
    remove_file_quiet(autosave_scene_path());
    remove_file_quiet(autosave_meta_path());
    if (auto st = open_wal_for_append(false); !st) {
        return st;
    }

    last_wal_doc_rev_ = eff_rev;
    next_seq_ = new_next_seq;
    edits_since_autosave_ = 0u;
    elapsed_since_autosave_sec_ = 0.0;
    pending_recovery_unadopted_ = false;
    return {};
}

void RecoveryJournal::close(bool preserve_pending_recovery) noexcept {
    if (!open_) {
        close_wal_handle();
        release_session_lock();
        return;
    }
    const std::filesystem::path dir_to_clean = recovery_dir_;
    const bool should_clean = !preserve_pending_recovery && !pending_recovery_unadopted_;
    close_wal_handle();
    if (should_clean) {
        remove_recovery_artifacts(dir_to_clean);
#if defined(_WIN32)
        if (lock_handle_ != nullptr) {
            // Positional, because <windows.h> can rename the DeleteFile member through a macro of that name
            FILE_DISPOSITION_INFO fdi{TRUE};
            (void)::SetFileInformationByHandle(
                static_cast<HANDLE>(lock_handle_), FileDispositionInfo, &fdi, sizeof(fdi));
        }
#else
        if (lock_fd_ >= 0) {
            remove_file_quiet(dir_to_clean / "session.lock");
        }
#endif
    }
    release_session_lock();
    if (should_clean) {
        prune_empty_recovery_dirs(dir_to_clean);
    }

    options_ = {};
    recovery_dir_.clear();
    session_id_.clear();
    start_epoch_ms_ = 0;
    base_doc_ = {};
    base_revision_ = {};
    base_absent_ = false;
    last_wal_doc_rev_ = {};
    undo_history_.clear();
    redo_history_.clear();
    next_seq_ = 1u;
    edits_since_autosave_ = 0u;
    autosave_count_ = 0u;
    elapsed_since_autosave_sec_ = 0.0;
    pending_recovery_unadopted_ = false;
    open_ = false;
}

} // namespace stratum::editor
