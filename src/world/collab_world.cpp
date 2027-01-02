#include "stratum/world/collab_world.hpp"

#include "stratum/assets/dependency_graph.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/scene_migration.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <system_error>
#include <tuple>
#include <unordered_map>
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
    #include <signal.h>
    #include <sys/file.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <unistd.h>
#endif

namespace stratum::world {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kMaxCollabJsonDepth = 64u;
constexpr size_t kMaxHistoryRevisionsPerLayer = 64u;
constexpr size_t kMaxLeaseFilesPerDir = 4096u;
#if defined(_WIN32)
constexpr DWORD kWin32LeaseLockByteOffset = 0x7FFF0000u;
#endif

// ============================================================================
// String, Time & Path Validation Helpers
// ============================================================================

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool is_valid_sha256_revision_token(std::string_view tok) noexcept {
    if (!tok.starts_with("sha256:")) return false;
    const std::string_view hex = tok.substr(7u);
    if (hex.size() != 64u) return false;
    for (char c : hex) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string canonical_path_key(const fs::path& p) {
    std::error_code ec;
    const fs::path c = core::os_weakly_canonical(p, ec);
    if (!ec && !c.empty()) return c.generic_string();
    const fs::path a = fs::absolute(p, ec);
    if (!ec && !a.empty()) return a.lexically_normal().generic_string();
    return p.lexically_normal().generic_string();
}

fs::path strip_trailing_separators(const fs::path& p) {
    std::string s = p.string();
    const size_t min_len = p.root_path().string().size();
    while (s.size() > min_len && s.size() > 1u && (s.back() == '/' || s.back() == '\\')) {
        s.pop_back();
    }
    return fs::path(s);
}

Status verify_world_dir_safe(const fs::path& world_dir) {
    if (world_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty world directory path"));
    }
    const fs::path clean_dir = strip_trailing_separators(world_dir);
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(clean_dir, ec);
    if (ec || !fs::exists(st)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "World directory does not exist: " + world_dir.string()));
    }
    if (fs::is_symlink(st)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Refusing symlinked world directory: " + world_dir.string()));
    }
    if (!fs::is_directory(st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "World path is not a directory: " + world_dir.string()));
    }
    return {};
}

Status verify_contained_file_path(const fs::path& world_dir, std::string_view safe_rel) {
    if (!is_safe_collab_relative_path(safe_rel)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unsafe relative path inside world_dir: " + std::string(safe_rel)));
    }
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return st;
    }

    const fs::path clean_world = strip_trailing_separators(world_dir);
    std::error_code ec;
    fs::path cur = clean_world;
    for (const fs::path& part : fs::path(safe_rel)) {
        cur /= part;
        const fs::file_status fst = fs::symlink_status(cur, ec);
        if (!ec && fs::is_symlink(fst)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Refusing symlink escape inside world_dir: " + std::string(safe_rel)));
        }
    }

    const fs::path canon_base = core::os_weakly_canonical(clean_world, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed resolving canonical world_dir: " + ec.message()));
    }
    const fs::path canon_target = core::os_weakly_canonical(clean_world / fs::path(safe_rel), ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed resolving target path: " + ec.message()));
    }
    auto it_b = canon_base.begin();
    auto it_t = canon_target.begin();
    while (it_b != canon_base.end() && it_t != canon_target.end() && *it_b == *it_t) {
        ++it_b;
        ++it_t;
    }
    if (it_b != canon_base.end() || it_t == canon_target.end()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Target path escapes world_dir: " + std::string(safe_rel)));
    }
    return {};
}

Result<std::string> read_file_bounded(const fs::path& p, size_t max_bytes = kMaxCollabJsonBytes) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || !fs::exists(st)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "File not found: " + p.string()));
    }
    if (fs::is_symlink(st)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Refusing symlink file: " + p.string()));
    }
    if (!fs::is_regular_file(st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Path is not a regular file: " + p.string()));
    }
    const uint64_t fsz = fs::file_size(p, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed querying file size: " + ec.message()));
    }
    if (fsz > static_cast<uint64_t>(max_bytes)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "File exceeds maximum allowed size: " + p.string()));
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to open file: " + p.string()));
    }
    std::string out(static_cast<size_t>(fsz), '\0');
    if (fsz > 0ULL) {
        ifs.read(out.data(), static_cast<std::streamsize>(fsz));
        if (!ifs.good() && !ifs.eof()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed reading file: " + p.string()));
        }
        out.resize(static_cast<size_t>(ifs.gcount()));
    }
    return out;
}

Result<std::string> read_lease_file_shared(const fs::path& p, size_t max_bytes = 65536u) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || !fs::exists(st)) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Lease file not found: " + p.string()));
    }
    if (fs::is_symlink(st)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Refusing symlink lease file: " + p.string()));
    }
    if (!fs::is_regular_file(st)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Lease path is not a regular file: " + p.string()));
    }
#if defined(_WIN32)
    const std::wstring wpath = p.wstring();
    HANDLE h = ::CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return std::unexpected(make_error(ErrorCode::IoError, "CreateFileW failed reading lease file: " + p.string()));
    }
    LARGE_INTEGER fsz_li{};
    if (!::GetFileSizeEx(h, &fsz_li) || fsz_li.QuadPart < 0 ||
        static_cast<uint64_t>(fsz_li.QuadPart) > static_cast<uint64_t>(max_bytes)) {
        ::CloseHandle(h);
        return std::unexpected(make_error(ErrorCode::ParseError, "Lease file size invalid or exceeds limit"));
    }
    std::string out(static_cast<size_t>(fsz_li.QuadPart), '\0');
    size_t total = 0u;
    while (total < out.size()) {
        const DWORD chunk = static_cast<DWORD>(out.size() - total);
        DWORD got = 0u;
        if (!::ReadFile(h, out.data() + total, chunk, &got, nullptr) || got == 0u) {
            break;
        }
        total += static_cast<size_t>(got);
    }
    ::CloseHandle(h);
    out.resize(total);
    return out;
#else
    return read_file_bounded(p, max_bytes);
#endif
}

Status verify_leases_dir_and_coord_safe(const fs::path& world_dir, std::string_view cell_id = {}) {
    if (auto st = verify_contained_file_path(world_dir, ".stratum_leases"); !st) {
        return st;
    }
    if (!cell_id.empty()) {
        if (!is_valid_collab_segment(cell_id)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid cell_id for lease coordination"));
        }
        const std::string coord_rel = ".stratum_leases/.cell_" + std::string(cell_id) + ".coord";
        if (auto st = verify_contained_file_path(world_dir, coord_rel); !st) {
            return st;
        }
        if (auto st = verify_contained_file_path(world_dir, coord_rel + ".lock"); !st) {
            return st;
        }
    }
    return {};
}

bool is_process_definitely_dead(uint64_t pid) noexcept {
    if (pid == 0ULL || pid == core::os_pid()) {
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
    DWORD exit_code = 0u;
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

std::string generate_lease_id(std::string_view cell_id, std::string_view author_id) {
    static std::atomic<uint64_t> s_lease_seq{1ULL};
    const uint64_t seq = s_lease_seq.fetch_add(1ULL, std::memory_order_relaxed);
    const uint64_t pid = core::os_pid();
    const uint64_t now_ms = collab_now_epoch_ms();
    uint64_t entropy = 0ULL;
    try {
        std::random_device rd;
        entropy = (static_cast<uint64_t>(rd()) << 32u) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        entropy = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
    }
    const uint64_t h = fnv1a_64(std::format("{}:{}:{}:{}:{}:{}", cell_id, author_id, pid, seq, now_ms, entropy));
    return std::format("lease-{:x}-{:x}-{:016x}", pid, seq, h);
}

// ============================================================================
// Strict Lossless JSON DOM, Parser & Exact-Decimal Serializer
// ============================================================================

struct StrictJson {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    double dval = 0.0;
    uint64_t uval = 0ULL;
    int64_t ival = 0LL;
    bool has_uval = false;
    bool has_ival = false;
    std::string sval;
    std::vector<StrictJson> aval;
    std::vector<std::string> okeys;
    std::vector<StrictJson> ovals;

    [[nodiscard]] const StrictJson* find(std::string_view key) const noexcept;
    [[nodiscard]] StrictJson* find(std::string_view key) noexcept;
    void set(std::string_view key, StrictJson value);
};

const StrictJson* StrictJson::find(std::string_view key) const noexcept {
    if (kind != Kind::Object) return nullptr;
    for (size_t i = 0u; i < okeys.size(); ++i) {
        if (okeys[i] == key) return &ovals[i];
    }
    return nullptr;
}

StrictJson* StrictJson::find(std::string_view key) noexcept {
    if (kind != Kind::Object) return nullptr;
    for (size_t i = 0u; i < okeys.size(); ++i) {
        if (okeys[i] == key) return &ovals[i];
    }
    return nullptr;
}

void StrictJson::set(std::string_view key, StrictJson value) {
    if (kind != Kind::Object) {
        *this = StrictJson{};
        kind = Kind::Object;
    }
    for (size_t i = 0u; i < okeys.size(); ++i) {
        if (okeys[i] == key) {
            ovals[i] = std::move(value);
            return;
        }
    }
    okeys.emplace_back(key);
    ovals.push_back(std::move(value));
}

StrictJson make_sjson_object() {
    StrictJson v{};
    v.kind = StrictJson::Kind::Object;
    return v;
}

StrictJson make_sjson_array() {
    StrictJson v{};
    v.kind = StrictJson::Kind::Array;
    return v;
}

StrictJson make_sjson_bool(bool b) {
    StrictJson v{};
    v.kind = StrictJson::Kind::Bool;
    v.bval = b;
    return v;
}

StrictJson make_sjson_string(std::string s) {
    StrictJson v{};
    v.kind = StrictJson::Kind::String;
    v.sval = std::move(s);
    return v;
}

StrictJson make_sjson_u64(uint64_t u) {
    StrictJson v{};
    v.kind = StrictJson::Kind::Number;
    v.uval = u;
    v.has_uval = true;
    v.dval = static_cast<double>(u);
    if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        v.ival = static_cast<int64_t>(u);
        v.has_ival = true;
    }
    return v;
}

StrictJson make_sjson_i64(int64_t i) {
    StrictJson v{};
    v.kind = StrictJson::Kind::Number;
    v.ival = i;
    v.has_ival = true;
    v.dval = static_cast<double>(i);
    if (i >= 0) {
        v.uval = static_cast<uint64_t>(i);
        v.has_uval = true;
    }
    return v;
}

class StrictCollabJsonParser {
public:
    explicit StrictCollabJsonParser(std::string_view src) noexcept : src_(src) {}

    Result<StrictJson> parse() {
        if (src_.size() > kMaxCollabJsonBytes) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON exceeds maximum size limit"));
        }
        skip_ws();
        auto val = parse_value(0u);
        if (!val) return val;
        skip_ws();
        if (pos_ != src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Trailing bytes after JSON root"));
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size() &&
               (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\r' || src_[pos_] == '\n')) {
            ++pos_;
        }
    }

    Result<StrictJson> parse_value(uint32_t depth) {
        if (depth > kMaxCollabJsonDepth) {
            return std::unexpected(make_error(ErrorCode::ParseError, "JSON nesting exceeds maximum depth"));
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected end of JSON input"));
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(depth + 1u);
        if (c == '[') return parse_array(depth + 1u);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            return make_sjson_string(std::move(*s));
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            pos_ += 4u;
            return make_sjson_bool(true);
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            pos_ += 5u;
            return make_sjson_bool(false);
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            pos_ += 4u;
            return StrictJson{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected JSON token"));
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    Result<uint32_t> parse_hex4() {
        if (pos_ + 4u > src_.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated \\u escape in JSON"));
        }
        uint32_t cp = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const int nib = hex_nibble(src_[pos_++]);
            if (nib < 0) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid \\u hex digit in JSON"));
            }
            cp = (cp << 4u) | static_cast<uint32_t>(nib);
        }
        return cp;
    }

    Result<std::string> parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected '\"' in JSON"));
        }
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(src_[pos_]);
            if (uc == '"') {
                ++pos_;
                return out;
            }
            if (uc < 0x20u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Unescaped control char in JSON string"));
            }
            ++pos_;
            if (uc == '\\') {
                if (pos_ >= src_.size()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Truncated string escape in JSON"));
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        auto cp1 = parse_hex4();
                        if (!cp1) return std::unexpected(cp1.error());
                        uint32_t cp = *cp1;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1u] == 'u') {
                                pos_ += 2u;
                                auto cp2 = parse_hex4();
                                if (!cp2) return std::unexpected(cp2.error());
                                if (*cp2 < 0xDC00u || *cp2 > 0xDFFFu) {
                                    return std::unexpected(make_error(ErrorCode::ParseError, "Invalid UTF-16 low surrogate"));
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (*cp2 - 0xDC00u));
                            } else {
                                return std::unexpected(make_error(ErrorCode::ParseError, "Unpaired UTF-16 high surrogate"));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid escape in JSON string"));
                }
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON string"));
    }

    Result<StrictJson> parse_number() {
        const size_t start = pos_;
        const bool neg = (src_[pos_] == '-');
        if (neg) ++pos_;
        if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid JSON number"));
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Leading zeros not allowed in JSON number"));
            }
        } else {
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        bool has_frac_or_exp = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid fractional JSON number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            has_frac_or_exp = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= src_.size() || !std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid exponent in JSON number"));
            }
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                ++pos_;
            }
        }

        const std::string_view tok = src_.substr(start, pos_ - start);
        double dval = 0.0;
        const auto [dptr, dec] = core::from_chars_fp(tok.data(), tok.data() + tok.size(), dval);
        if (dec != std::errc{} || dptr != tok.data() + tok.size() || !std::isfinite(dval)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Out-of-range or non-finite JSON number"));
        }

        StrictJson v{};
        v.kind = StrictJson::Kind::Number;
        v.dval = dval;
        if (!has_frac_or_exp) {
            if (!neg) {
                uint64_t uv = 0ULL;
                const auto [uptr, uec] = std::from_chars(tok.data(), tok.data() + tok.size(), uv, 10);
                if (uec == std::errc{} && uptr == tok.data() + tok.size()) {
                    v.uval = uv;
                    v.has_uval = true;
                }
            }
            int64_t iv = 0LL;
            const auto [iptr, iec] = std::from_chars(tok.data(), tok.data() + tok.size(), iv, 10);
            if (iec == std::errc{} && iptr == tok.data() + tok.size()) {
                v.ival = iv;
                v.has_ival = true;
            }
        }
        return v;
    }

    Result<StrictJson> parse_array(uint32_t depth) {
        ++pos_; // '['
        StrictJson v = make_sjson_array();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return v;
        }
        while (pos_ < src_.size()) {
            auto elem = parse_value(depth);
            if (!elem) return elem;
            v.aval.push_back(std::move(*elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or ']' in JSON array"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON array"));
    }

    Result<StrictJson> parse_object(uint32_t depth) {
        ++pos_; // '{'
        StrictJson v = make_sjson_object();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return v;
        }
        std::unordered_set<std::string> seen_keys;
        while (pos_ < src_.size()) {
            skip_ws();
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                return std::unexpected(make_error(ErrorCode::ParseError, "Expected ':' after JSON key"));
            }
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            if (!seen_keys.insert(*key).second) {
                return std::unexpected(make_error(ErrorCode::ParseError,
                                                  "Duplicate key in JSON object: " + *key));
            }
            v.okeys.push_back(std::move(*key));
            v.ovals.push_back(std::move(*val));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return v;
            }
            return std::unexpected(make_error(ErrorCode::ParseError, "Expected ',' or '}' in JSON object"));
        }
        return std::unexpected(make_error(ErrorCode::ParseError, "Unterminated JSON object"));
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

void append_escaped_json_str(std::string& out, std::string_view s) {
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += std::format("\\u{:04x}", static_cast<uint32_t>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void dump_strict_json_impl(std::string& out, const StrictJson& v, int indent, int depth) {
    const bool pretty = indent > 0;
    auto pad = [&](int d) {
        if (pretty && d > 0) {
            out.append(static_cast<size_t>(d * indent), ' ');
        }
    };
    switch (v.kind) {
        case StrictJson::Kind::Null:
            out += "null";
            break;
        case StrictJson::Kind::Bool:
            out += (v.bval ? "true" : "false");
            break;
        case StrictJson::Kind::Number:
            if (v.has_uval) {
                out += std::to_string(v.uval);
            } else if (v.has_ival) {
                out += std::to_string(v.ival);
            } else if (!std::isfinite(v.dval)) {
                out += "null";
            } else if (v.dval == 0.0) {
                out.push_back('0');
            } else {
                char buf[64];
                const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v.dval);
                if (ec == std::errc{}) {
                    out.append(buf, static_cast<size_t>(ptr - buf));
                } else {
                    out += "0";
                }
            }
            break;
        case StrictJson::Kind::String:
            append_escaped_json_str(out, v.sval);
            break;
        case StrictJson::Kind::Array:
            if (v.aval.empty()) {
                out += "[]";
                break;
            }
            out.push_back('[');
            for (size_t i = 0u; i < v.aval.size(); ++i) {
                if (i > 0u) out.push_back(',');
                if (pretty) {
                    out.push_back('\n');
                    pad(depth + 1);
                }
                dump_strict_json_impl(out, v.aval[i], indent, depth + 1);
            }
            if (pretty) {
                out.push_back('\n');
                pad(depth);
            }
            out.push_back(']');
            break;
        case StrictJson::Kind::Object:
            if (v.okeys.empty()) {
                out += "{}";
                break;
            }
            out.push_back('{');
            for (size_t i = 0u; i < v.okeys.size(); ++i) {
                if (i > 0u) out.push_back(',');
                if (pretty) {
                    out.push_back('\n');
                    pad(depth + 1);
                }
                append_escaped_json_str(out, v.okeys[i]);
                out += (pretty ? ": " : ":");
                dump_strict_json_impl(out, v.ovals[i], indent, depth + 1);
            }
            if (pretty) {
                out.push_back('\n');
                pad(depth);
            }
            out.push_back('}');
            break;
    }
}

std::string dump_strict_json(const StrictJson& v, int indent) {
    std::string out;
    dump_strict_json_impl(out, v, indent, 0);
    return out;
}

// Converts scene::JsonValue -> StrictJson preserving canonical key order & exact decimal integers for <= 2^53.
StrictJson scene_json_to_strict(const scene::JsonValue& j) {
    switch (j.type) {
        case scene::JsonValue::Type::Null:
            return StrictJson{};
        case scene::JsonValue::Type::Bool:
            return make_sjson_bool(j.bool_val);
        case scene::JsonValue::Type::Number: {
            if (!std::isfinite(j.number_val)) {
                return StrictJson{};
            }
            const double d = (j.number_val == 0.0) ? 0.0 : j.number_val;
            if (d >= 0.0 && d <= 9007199254740991.0 && std::floor(d) == d) {
                return make_sjson_u64(static_cast<uint64_t>(d));
            }
            if (d < 0.0 && d >= -9007199254740991.0 && std::floor(d) == d) {
                return make_sjson_i64(static_cast<int64_t>(d));
            }
            StrictJson out{};
            out.kind = StrictJson::Kind::Number;
            out.dval = d;
            return out;
        }
        case scene::JsonValue::Type::String:
            return make_sjson_string(j.string_val);
        case scene::JsonValue::Type::Array: {
            StrictJson arr = make_sjson_array();
            arr.aval.reserve(j.array_val.size());
            for (const auto& elem : j.array_val) {
                arr.aval.push_back(scene_json_to_strict(elem));
            }
            return arr;
        }
        case scene::JsonValue::Type::Object: {
            StrictJson obj = make_sjson_object();
            obj.okeys.reserve(j.object_val.size());
            obj.ovals.reserve(j.object_val.size());
            std::vector<size_t> order(j.object_val.size());
            for (size_t i = 0u; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return j.object_val[a].first < j.object_val[b].first;
            });
            for (size_t idx : order) {
                obj.okeys.push_back(j.object_val[idx].first);
                obj.ovals.push_back(scene_json_to_strict(j.object_val[idx].second));
            }
            return obj;
        }
    }
    return StrictJson{};
}

// Converts StrictJson -> scene::JsonValue while rejecting UBSan float-overflow values (> FLT_MAX) inside scene payloads.
Result<scene::JsonValue> strict_to_scene_json(const StrictJson& s, uint32_t depth = 0u) {
    if (depth > kMaxCollabJsonDepth) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Scene JSON nesting exceeds limit"));
    }
    switch (s.kind) {
        case StrictJson::Kind::Null:
            return scene::JsonValue::make_null();
        case StrictJson::Kind::Bool:
            return scene::JsonValue(s.bval);
        case StrictJson::Kind::Number: {
            const double fmax = static_cast<double>(std::numeric_limits<float>::max());
            if (!std::isfinite(s.dval) || std::fabs(s.dval) > fmax) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Scene JSON numeric value overflows finite float range"));
            }
            return scene::JsonValue(s.dval);
        }
        case StrictJson::Kind::String:
            return scene::JsonValue(s.sval);
        case StrictJson::Kind::Array: {
            scene::JsonValue arr = scene::JsonValue::make_array();
            arr.array_val.reserve(s.aval.size());
            for (const StrictJson& elem : s.aval) {
                auto conv = strict_to_scene_json(elem, depth + 1u);
                if (!conv) return conv;
                arr.array_val.push_back(std::move(*conv));
            }
            return arr;
        }
        case StrictJson::Kind::Object: {
            scene::JsonValue obj = scene::JsonValue::make_object();
            obj.object_val.reserve(s.okeys.size());
            for (size_t i = 0u; i < s.okeys.size(); ++i) {
                auto conv = strict_to_scene_json(s.ovals[i], depth + 1u);
                if (!conv) return conv;
                obj.object_val.emplace_back(s.okeys[i], std::move(*conv));
            }
            return obj;
        }
    }
    return scene::JsonValue::make_null();
}

Status verify_allowed_keys(const StrictJson& obj,
                           std::initializer_list<std::string_view> allowed,
                           std::string_view ctx) {
    if (obj.kind != StrictJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          std::string(ctx) + " must be a JSON object"));
    }
    for (const std::string& k : obj.okeys) {
        bool ok = false;
        for (std::string_view a : allowed) {
            if (k == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Unknown key '" + k + "' in " + std::string(ctx)));
        }
    }
    return {};
}

Result<uint64_t> require_exact_u64(const StrictJson& obj, std::string_view key, std::string_view ctx) {
    const StrictJson* v = obj.find(key);
    if (!v || v->kind != StrictJson::Kind::Number || !v->has_uval) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Missing or invalid unsigned 64-bit integer '" + std::string(key) +
                                              "' in " + std::string(ctx)));
    }
    return v->uval;
}

Result<uint32_t> require_exact_u32(const StrictJson& obj, std::string_view key, std::string_view ctx) {
    auto r = require_exact_u64(obj, key, ctx);
    if (!r) return std::unexpected(r.error());
    if (*r > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Unsigned 32-bit overflow for '" + std::string(key) + "' in " + std::string(ctx)));
    }
    return static_cast<uint32_t>(*r);
}

Result<int32_t> require_exact_i32(const StrictJson& obj, std::string_view key, std::string_view ctx) {
    const StrictJson* v = obj.find(key);
    if (!v || v->kind != StrictJson::Kind::Number || !v->has_ival ||
        v->ival < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        v->ival > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Missing or invalid 32-bit integer '" + std::string(key) +
                                              "' in " + std::string(ctx)));
    }
    return static_cast<int32_t>(v->ival);
}

Result<std::string> require_string(const StrictJson& obj, std::string_view key, std::string_view ctx) {
    const StrictJson* v = obj.find(key);
    if (!v || v->kind != StrictJson::Kind::String) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Missing or non-string '" + std::string(key) + "' in " + std::string(ctx)));
    }
    return v->sval;
}

Result<bool> require_bool(const StrictJson& obj, std::string_view key, std::string_view ctx) {
    const StrictJson* v = obj.find(key);
    if (!v || v->kind != StrictJson::Kind::Bool) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Missing or non-boolean '" + std::string(key) + "' in " + std::string(ctx)));
    }
    return v->bval;
}

// ============================================================================
// Native OS Kernel-Backed Lease Handle Registry (TSan-clean std::mutex)
// ============================================================================

struct HeldLeaseHandle {
    std::string world_key;
    std::string lease_file_key;
    CollabLease lease{};
#if defined(_WIN32)
    void* native_handle = nullptr;
#else
    int native_fd = -1;
#endif
};

void close_held_lease_handle(HeldLeaseHandle& h) noexcept {
#if defined(_WIN32)
    if (h.native_handle != nullptr) {
        HANDLE wh = static_cast<HANDLE>(h.native_handle);
        OVERLAPPED ov{};
        ov.Offset = kWin32LeaseLockByteOffset;
        (void)::UnlockFileEx(wh, 0, 1u, 0u, &ov);
        ::CloseHandle(wh);
        h.native_handle = nullptr;
    }
#else
    if (h.native_fd >= 0) {
        ::close(h.native_fd);
        h.native_fd = -1;
    }
#endif
}

class InprocLeaseRegistry {
public:
    ~InprocLeaseRegistry() noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto& [k, h] : by_file_key_) {
            (void)k;
            close_held_lease_handle(h);
        }
        by_file_key_.clear();
        lease_id_to_file_key_.clear();
    }

    bool find_by_file_key(const std::string& file_key, CollabLease& out_lease) const {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = by_file_key_.find(file_key);
        if (it == by_file_key_.end()) return false;
        out_lease = it->second.lease;
        return true;
    }

    bool has_file_key(const std::string& file_key) const {
        std::lock_guard<std::mutex> lk(mutex_);
        return by_file_key_.contains(file_key);
    }

    void insert_or_replace(HeldLeaseHandle handle) {
        std::lock_guard<std::mutex> lk(mutex_);
        auto existing = by_file_key_.find(handle.lease_file_key);
        if (existing != by_file_key_.end()) {
            lease_id_to_file_key_.erase(existing->second.lease.lease_id);
            close_held_lease_handle(existing->second);
            by_file_key_.erase(existing);
        }
        const std::string fk = handle.lease_file_key;
        const std::string lid = handle.lease.lease_id;
        by_file_key_.emplace(fk, std::move(handle));
        lease_id_to_file_key_.insert_or_assign(lid, fk);
    }

    bool update_lease_metadata(const std::string& lease_id, const CollabLease& updated) {
        std::lock_guard<std::mutex> lk(mutex_);
        auto lit = lease_id_to_file_key_.find(lease_id);
        if (lit == lease_id_to_file_key_.end()) return false;
        auto fit = by_file_key_.find(lit->second);
        if (fit == by_file_key_.end()) return false;
        fit->second.lease = updated;
        return true;
    }

    bool rewrite_held_fd(const std::string& lease_id, std::string_view payload) {
        std::lock_guard<std::mutex> lk(mutex_);
        auto lit = lease_id_to_file_key_.find(lease_id);
        if (lit == lease_id_to_file_key_.end()) return false;
        auto fit = by_file_key_.find(lit->second);
        if (fit == by_file_key_.end()) return false;
#if defined(_WIN32)
        if (fit->second.native_handle == nullptr) return false;
        HANDLE wh = static_cast<HANDLE>(fit->second.native_handle);
        LARGE_INTEGER zero{};
        if (!::SetFilePointerEx(wh, zero, nullptr, FILE_BEGIN)) return false;
        size_t total = 0u;
        while (total < payload.size()) {
            const DWORD chunk = static_cast<DWORD>(payload.size() - total);
            DWORD written = 0u;
            if (!::WriteFile(wh, payload.data() + total, chunk, &written, nullptr) || written == 0u) {
                return false;
            }
            total += static_cast<size_t>(written);
        }
        if (!::SetEndOfFile(wh)) return false;
        (void)::FlushFileBuffers(wh);
        return true;
#else
        const int fd = fit->second.native_fd;
        if (fd < 0) return false;
        int tr_rc = 0;
        do {
            tr_rc = ::ftruncate(fd, 0);
        } while (tr_rc < 0 && errno == EINTR);
        if (tr_rc < 0) return false;
        size_t total = 0u;
        while (total < payload.size()) {
            const ssize_t n = ::pwrite(fd, payload.data() + total, payload.size() - total,
                                       static_cast<off_t>(total));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            total += static_cast<size_t>(n);
        }
        int s_rc = 0;
        do {
            s_rc = ::fsync(fd);
        } while (s_rc < 0 && errno == EINTR);
        (void)s_rc;
        return true;
#endif
    }

    void remove_by_lease_id_if_owner(const std::string& lease_id, std::string_view author_id) noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        auto lit = lease_id_to_file_key_.find(lease_id);
        if (lit == lease_id_to_file_key_.end()) return;
        const std::string fk = lit->second;
        auto fit = by_file_key_.find(fk);
        if (fit == by_file_key_.end()) {
            lease_id_to_file_key_.erase(lit);
            return;
        }
        if (fit->second.lease.author_id != author_id) {
            return;
        }
        lease_id_to_file_key_.erase(lit);
        close_held_lease_handle(fit->second);
        by_file_key_.erase(fit);
    }

    void remove_by_file_key(const std::string& file_key) noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        auto fit = by_file_key_.find(file_key);
        if (fit == by_file_key_.end()) return;
        lease_id_to_file_key_.erase(fit->second.lease.lease_id);
        close_held_lease_handle(fit->second);
        by_file_key_.erase(fit);
    }

    void release_all(const std::string& world_key) noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        for (auto it = by_file_key_.begin(); it != by_file_key_.end(); ) {
            if (world_key.empty() || it->second.world_key == world_key) {
                lease_id_to_file_key_.erase(it->second.lease.lease_id);
                close_held_lease_handle(it->second);
                it = by_file_key_.erase(it);
            } else {
                ++it;
            }
        }
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, HeldLeaseHandle> by_file_key_;
    std::unordered_map<std::string, std::string> lease_id_to_file_key_;
};

InprocLeaseRegistry& inproc_lease_registry() {
    static InprocLeaseRegistry reg;
    return reg;
}

bool probe_external_kernel_lock_held(const fs::path& lease_path) noexcept {
#if defined(_WIN32)
    const std::wstring wpath = lease_path.wstring();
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
        return err == ERROR_SHARING_VIOLATION || err == ERROR_LOCK_VIOLATION;
    }
    OVERLAPPED ov{};
    ov.Offset = kWin32LeaseLockByteOffset;
    if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1u, 0u, &ov)) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(h);
        return err == ERROR_LOCK_VIOLATION;
    }
    (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
    ::CloseHandle(h);
    return false;
#else
    int open_flags = O_RDONLY | O_CLOEXEC;
#if defined(O_NOFOLLOW)
    open_flags |= O_NOFOLLOW;
#endif
    int fd = -1;
    do {
        fd = ::open(lease_path.c_str(), open_flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return false;
    }
    int rc = 0;
    do {
        rc = ::flock(fd, LOCK_EX | LOCK_NB);
    } while (rc < 0 && errno == EINTR);
    const int err = (rc < 0) ? errno : 0;
    ::close(fd);
    return rc < 0 && (err == EWOULDBLOCK || err == EAGAIN);
#endif
}

Result<HeldLeaseHandle> open_and_lock_lease_file(const fs::path& world_dir,
                                                 const fs::path& lease_path,
                                                 const CollabLease& lease,
                                                 std::string_view payload,
                                                 bool keep_kernel_lock,
                                                 bool& out_busy_conflict) {
    out_busy_conflict = false;
    const std::string world_key = canonical_path_key(world_dir);
    const std::string file_key = canonical_path_key(lease_path);

#if defined(_WIN32)
    const std::wstring wpath = lease_path.wstring();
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
        if (err == ERROR_SHARING_VIOLATION || err == ERROR_ACCESS_DENIED) {
            out_busy_conflict = true;
            return std::unexpected(make_error(ErrorCode::Conflict, "Lease file locked by peer"));
        }
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "CreateFileW failed for lease file: " + lease_path.string()));
    }
    OVERLAPPED ov{};
    ov.Offset = kWin32LeaseLockByteOffset;
    if (!::LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1u, 0u, &ov)) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(h);
        if (err == ERROR_LOCK_VIOLATION) {
            out_busy_conflict = true;
            return std::unexpected(make_error(ErrorCode::Conflict, "Lease file locked by peer"));
        }
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "LockFileEx failed for lease file: " + lease_path.string()));
    }
    // Verify locked handle still matches the exact file-ID currently linked at lease_path
    {
        BY_HANDLE_FILE_INFORMATION fi_h{};
        HANDLE probe = ::CreateFileW(
            wpath.c_str(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        BY_HANDLE_FILE_INFORMATION fi_p{};
        const bool ok_id = (probe != INVALID_HANDLE_VALUE) &&
                           ::GetFileInformationByHandle(h, &fi_h) &&
                           ::GetFileInformationByHandle(probe, &fi_p) &&
                           fi_h.dwVolumeSerialNumber == fi_p.dwVolumeSerialNumber &&
                           fi_h.nFileIndexHigh == fi_p.nFileIndexHigh &&
                           fi_h.nFileIndexLow == fi_p.nFileIndexLow;
        if (probe != INVALID_HANDLE_VALUE) ::CloseHandle(probe);
        if (!ok_id) {
            (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
            ::CloseHandle(h);
            out_busy_conflict = true;
            return std::unexpected(make_error(ErrorCode::Conflict, "Lease file replaced concurrently"));
        }
    }
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
        ::CloseHandle(h);
        return std::unexpected(make_error(ErrorCode::IoError, "SetFilePointerEx failed on lease file"));
    }
    size_t total = 0u;
    while (total < payload.size()) {
        const DWORD chunk = static_cast<DWORD>(payload.size() - total);
        DWORD written = 0u;
        if (!::WriteFile(h, payload.data() + total, chunk, &written, nullptr) || written == 0u) {
            (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
            ::CloseHandle(h);
            return std::unexpected(make_error(ErrorCode::IoError, "WriteFile failed on lease file"));
        }
        total += static_cast<size_t>(written);
    }
    if (!::SetEndOfFile(h)) {
        (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
        ::CloseHandle(h);
        return std::unexpected(make_error(ErrorCode::IoError, "SetEndOfFile failed on lease file"));
    }
    (void)::FlushFileBuffers(h);

    HeldLeaseHandle handle{};
    handle.world_key = world_key;
    handle.lease_file_key = file_key;
    handle.lease = lease;
    if (keep_kernel_lock) {
        handle.native_handle = static_cast<void*>(h);
    } else {
        (void)::UnlockFileEx(h, 0, 1u, 0u, &ov);
        ::CloseHandle(h);
    }
    return handle;
#else
    int open_flags = O_CREAT | O_RDWR | O_CLOEXEC;
#if defined(O_NOFOLLOW)
    open_flags |= O_NOFOLLOW;
#endif
    int fd = -1;
    do {
        fd = ::open(lease_path.c_str(), open_flags, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "open() failed for lease file '" + lease_path.string() + "': " +
                std::error_code(errno, std::generic_category()).message()));
    }
    int fl_rc = 0;
    do {
        fl_rc = ::flock(fd, LOCK_EX | LOCK_NB);
    } while (fl_rc < 0 && errno == EINTR);
    if (fl_rc < 0) {
        const int err = errno;
        ::close(fd);
        if (err == EWOULDBLOCK || err == EAGAIN) {
            out_busy_conflict = true;
            return std::unexpected(make_error(ErrorCode::Conflict, "Lease file locked by live peer"));
        }
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "flock() failed for lease file '" + lease_path.string() + "': " +
                std::error_code(err, std::generic_category()).message()));
    }
    // Verify locked fd still matches the exact inode currently linked at lease_path (eliminates flock+unlink race)
    {
        struct stat st_fd{};
        struct stat st_path{};
        if (::fstat(fd, &st_fd) != 0 || ::lstat(lease_path.c_str(), &st_path) != 0 ||
            st_fd.st_dev != st_path.st_dev || st_fd.st_ino != st_path.st_ino) {
            ::close(fd);
            out_busy_conflict = true;
            return std::unexpected(make_error(ErrorCode::Conflict, "Lease file inode replaced concurrently"));
        }
    }
    int tr_rc = 0;
    do {
        tr_rc = ::ftruncate(fd, 0);
    } while (tr_rc < 0 && errno == EINTR);
    if (tr_rc < 0) {
        ::close(fd);
        return std::unexpected(make_error(ErrorCode::IoError, "ftruncate() failed on lease file"));
    }
    size_t total = 0u;
    while (total < payload.size()) {
        const ssize_t n = ::pwrite(fd, payload.data() + total, payload.size() - total,
                                   static_cast<off_t>(total));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return std::unexpected(make_error(ErrorCode::IoError, "pwrite() failed on lease file"));
        }
        if (n == 0) {
            ::close(fd);
            return std::unexpected(make_error(ErrorCode::IoError, "pwrite() returned 0 on lease file"));
        }
        total += static_cast<size_t>(n);
    }
    int s_rc = 0;
    do {
        s_rc = ::fsync(fd);
    } while (s_rc < 0 && errno == EINTR);
    (void)s_rc;

    HeldLeaseHandle handle{};
    handle.world_key = world_key;
    handle.lease_file_key = file_key;
    handle.lease = lease;
    if (keep_kernel_lock) {
        handle.native_fd = fd;
    } else {
        ::close(fd);
    }
    return handle;
#endif
}

// ============================================================================
// Lease Path, Overlap & Liveness Helpers
// ============================================================================

std::string lease_filename_for(LeaseScope scope,
                               std::string_view cell_id,
                               std::string_view layer_name,
                               std::string_view entity_name) {
    if (scope == LeaseScope::CellLayer) {
        const uint64_t h = fnv1a_64(std::format("cl|{}|{}", cell_id, layer_name));
        return std::format("cl_{}_{}_{:016x}.lease", cell_id, layer_name, h);
    }
    const uint64_t h = fnv1a_64(std::format("en|{}|{}", cell_id, entity_name));
    return std::format("en_{}_{}_{:016x}.lease", cell_id, entity_name, h);
}

std::string layer_rel_path_for(std::string_view cell_id, std::string_view layer_name) {
    return std::format("layers/{}/{}.stlayer", cell_id, layer_name);
}

fs::path cell_lease_coord_lock_path(const fs::path& world_dir, std::string_view cell_id) {
    return world_dir / ".stratum_leases" / (".cell_" + std::string(cell_id) + ".coord");
}

bool leases_overlap(const CollabLease& a, const CollabLease& b) noexcept {
    if (a.cell_id != b.cell_id) return false;
    if (a.scope == LeaseScope::CellLayer && b.scope == LeaseScope::CellLayer) {
        return a.layer_name == b.layer_name;
    }
    if (a.scope == LeaseScope::Entity && b.scope == LeaseScope::Entity) {
        return a.entity_name == b.entity_name;
    }
    const CollabLease& cl = (a.scope == LeaseScope::CellLayer) ? a : b;
    const CollabLease& en = (a.scope == LeaseScope::Entity) ? a : b;
    return en.layer_name.empty() || en.layer_name == cl.layer_name;
}

bool is_same_exact_lease_target(const CollabLease& a, const AcquireLeaseRequest& b) noexcept {
    if (a.scope != b.scope || a.cell_id != b.cell_id) return false;
    if (a.scope == LeaseScope::CellLayer) {
        return a.layer_name == b.layer_name;
    }
    return a.entity_name == b.entity_name && a.layer_name == b.layer_name;
}

void evaluate_lease_liveness(const fs::path& lease_path,
                             CollabLease& lease,
                             uint64_t now_ms,
                             std::string_view local_host) {
    const std::string file_key = canonical_path_key(lease_path);
    const bool inproc_held = inproc_lease_registry().has_file_key(file_key);
    const bool ext_kernel_held = inproc_held ? false : probe_external_kernel_lock_held(lease_path);
    const bool kernel_held = inproc_held || ext_kernel_held;
    const bool pid_alive = (lease.holder_host == local_host) && !is_process_definitely_dead(lease.holder_pid);

    lease.is_expired = (now_ms >= lease.expires_epoch_ms);
    lease.owner_alive = kernel_held || pid_alive;
    // Live kernel flock/LockFileEx ownership prevents lease theft even past wall-clock TTL;
    // non-expired TTL leases (including CLI leases) remain active until expires_epoch_ms;
    // expired leases without an active kernel lock (including crashed/recycled-PID owners) reclaim cleanly.
    lease.is_active = kernel_held || !lease.is_expired;
}

LeaseConflictInfo make_lease_conflict(const CollabLease& holder, std::string reason) {
    LeaseConflictInfo info{};
    info.holder_author_id = holder.author_id;
    info.holder_session_id = holder.session_id;
    info.lease_id = holder.lease_id;
    info.scope = holder.scope;
    info.cell_id = holder.cell_id;
    info.layer_name = holder.layer_name;
    info.entity_name = holder.entity_name;
    info.holder_pid = holder.holder_pid;
    info.expires_epoch_ms = holder.expires_epoch_ms;
    info.reason = std::move(reason);
    return info;
}

// Scans `.stratum_leases/*.lease` for all valid lease files (optionally filtered to `cell_id`).
Result<std::vector<std::pair<fs::path, CollabLease>>> scan_lease_files_locked(
    const fs::path& world_dir,
    std::string_view cell_filter) {
    std::vector<std::pair<fs::path, CollabLease>> out;
    const fs::path leases_dir = world_dir / ".stratum_leases";
    std::error_code ec;
    if (!fs::exists(leases_dir, ec) || ec) {
        return out;
    }
    const fs::file_status dst = fs::symlink_status(leases_dir, ec);
    if (ec || fs::is_symlink(dst) || !fs::is_directory(dst)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid or symlinked .stratum_leases directory"));
    }

    const uint64_t now_ms = collab_now_epoch_ms();
    const std::string local_host = core::os_hostname();
    size_t scanned = 0u;
    for (fs::directory_iterator it(leases_dir, ec), end; !ec && it != end && scanned < kMaxLeaseFilesPerDir;
         it.increment(ec), ++scanned) {
        const fs::path p = it->path();
        if (p.extension() != ".lease") continue;
        std::error_code fec;
        const fs::file_status fst = fs::symlink_status(p, fec);
        if (fec || fs::is_symlink(fst) || !fs::is_regular_file(fst)) continue;

        auto bytes = read_lease_file_shared(p, 65536u);
        if (!bytes) continue;
        auto parsed = parse_stlease_json(*bytes);
        if (!parsed) continue;
        if (!cell_filter.empty() && parsed->cell_id != cell_filter) continue;
        evaluate_lease_liveness(p, *parsed, now_ms, local_host);
        out.emplace_back(p, std::move(*parsed));
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second.cell_id, a.second.scope, a.second.layer_name,
                        a.second.entity_name, a.second.lease_id) <
               std::tie(b.second.cell_id, b.second.scope, b.second.layer_name,
                        b.second.entity_name, b.second.lease_id);
    });
    return out;
}

// ============================================================================
// World Partition Cell Lookup & Relative URI Rebasing
// ============================================================================

Result<std::pair<std::string, fs::path>> resolve_cell_base_scene(
    const fs::path& world_dir,
    std::string_view cell_id) {
    if (!is_valid_collab_segment(cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid cell_id: " + std::string(cell_id)));
    }
    const fs::path part_path = world_dir / "world.stpartition";
    std::error_code ec;
    if (fs::is_regular_file(part_path, ec) && !ec) {
        auto mres = scene::load_world_partition(part_path);
        if (!mres) {
            return std::unexpected(mres.error());
        }
        for (const scene::WorldCellDesc& c : mres->cells) {
            const std::string cid_from_coord = std::format("cell_{}_{}", c.coord.x, c.coord.z);
            const std::string cid_from_stem = fs::path(c.scene_path).stem().string();
            if (cell_id == cid_from_coord || cell_id == cid_from_stem) {
                if (auto vst = verify_contained_file_path(world_dir, c.scene_path); !vst) {
                    return std::unexpected(vst.error());
                }
                return std::make_pair(c.scene_path, world_dir / fs::path(c.scene_path));
            }
        }
    }

    const std::string fallback_rel = "cells/" + std::string(cell_id) + ".stscene";
    if (auto vst = verify_contained_file_path(world_dir, fallback_rel); !vst) {
        return std::unexpected(vst.error());
    }
    const fs::path fallback_abs = world_dir / fs::path(fallback_rel);
    if (fs::is_regular_file(fallback_abs, ec) && !ec) {
        return std::make_pair(fallback_rel, fallback_abs);
    }
    return std::unexpected(make_error(ErrorCode::NotFound,
                                      "Base cell scene not found for cell_id '" + std::string(cell_id) + "'"));
}

bool is_virtual_uri(std::string_view uri) noexcept {
    return uri.empty() ||
           uri.starts_with("proc://") ||
           uri.starts_with("tex://") ||
           uri.starts_with("vt://") ||
           uri.starts_with("audio://") ||
           uri.starts_with("asset://") ||
           uri.starts_with("data:");
}

std::string rebase_layer_uri_for_cell(const std::string& uri,
                                      const fs::path& world_dir,
                                      const fs::path& layer_dir,
                                      const fs::path& cell_base_dir) {
    if (is_virtual_uri(uri)) return uri;
    if (uri.starts_with("file://")) return uri;
    const fs::path raw(uri);
    if (raw.is_absolute()) return uri;

    std::error_code ec;
    const fs::path canon_world = fs::weakly_canonical(world_dir, ec);
    if (ec) return uri;

    auto inside_world = [&](const fs::path& candidate) -> std::optional<fs::path> {
        std::error_code cec;
        if (!fs::is_regular_file(candidate, cec) || cec) return std::nullopt;
        const fs::path cc = fs::weakly_canonical(candidate, cec);
        if (cec) return std::nullopt;
        auto it_w = canon_world.begin();
        auto it_c = cc.begin();
        while (it_w != canon_world.end() && it_c != cc.end() && *it_w == *it_c) {
            ++it_w;
            ++it_c;
        }
        if (it_w != canon_world.end()) return std::nullopt;
        return cc;
    };

    // Already resolves cleanly from cell_base_dir (e.g. "../tiles/terrain_0_0.stheight")
    if (inside_world(cell_base_dir / raw).has_value()) {
        return uri;
    }

    // Check relative to layer_dir (e.g. "../../assets/prop.obj") or project root world_dir (e.g. "assets/prop.obj")
    std::optional<fs::path> resolved = inside_world(layer_dir / raw);
    if (!resolved) {
        resolved = inside_world(world_dir / raw);
    }
    if (!resolved) {
        return uri;
    }

    const fs::path canon_cell_dir = fs::weakly_canonical(cell_base_dir, ec);
    if (ec) return uri;
    const fs::path rel = resolved->lexically_relative(canon_cell_dir);
    if (rel.empty()) return uri;
    return rel.lexically_normal().generic_string();
}

void rebase_entity_uris_for_cell(scene::SceneEntity& e,
                                 const fs::path& world_dir,
                                 const fs::path& layer_dir,
                                 const fs::path& cell_base_dir) {
    auto fix = [&](std::string& u) {
        if (!u.empty()) u = rebase_layer_uri_for_cell(u, world_dir, layer_dir, cell_base_dir);
    };
    fix(e.mesh);
    fix(e.material_graph_uri);
    if (e.material) {
        fix(e.material->albedo_tex);
        fix(e.material->normal_tex);
        fix(e.material->orm_tex);
        fix(e.material->emissive_tex);
        fix(e.material->virtual_tex);
    }
    if (e.particle_emitter) {
        fix(e.particle_emitter->texture_uri);
        fix(e.particle_emitter->vfx_uri);
    }
    if (e.terrain) {
        fix(e.terrain->heightmap_uri);
        for (std::string& lu : e.terrain->layer_albedo_uri) fix(lu);
    }
    if (e.foliage) {
        fix(e.foliage->foliage_uri);
        for (scene::SceneFoliageLayer& fl : e.foliage->layers) {
            fix(fl.mesh);
            fix(fl.albedo_tex);
        }
    }
    if (e.skeleton) {
        fix(e.skeleton->uri);
        fix(e.skeleton->anim_graph_uri);
    }
    if (e.audio) {
        fix(e.audio->uri);
    }
    if (e.script) {
        fix(e.script->uri);
    }
    if (e.ai_agent) {
        fix(e.ai_agent->behavior_tree_uri);
    }
}

// ============================================================================
// Provenance Diffing & Per-Field Conflict Resolution
// ============================================================================

std::vector<std::string> diff_entity_field_paths(const scene::SceneEntity* prev,
                                                 const scene::SceneEntity& cur) {
    std::vector<std::string> changed;
    if (prev == nullptr) {
        changed.push_back("<entity>");
        changed.push_back("pos");
        changed.push_back("rot");
        changed.push_back("scale");
        if (!cur.mesh.empty()) changed.push_back("mesh");
        if (!cur.parent.empty()) changed.push_back("parent");
        if (!cur.material_graph_uri.empty()) changed.push_back("material_graph_uri");
        if (cur.material) changed.push_back("material");
        if (cur.physics) changed.push_back("physics");
        if (cur.particle_emitter) changed.push_back("particle_emitter");
        if (cur.terrain) changed.push_back("terrain");
        if (cur.foliage) changed.push_back("foliage");
        if (cur.audio) changed.push_back("audio");
        if (cur.script) changed.push_back("script");
        if (cur.ai_agent) changed.push_back("ai_agent");
        if (cur.skeleton) changed.push_back("skeleton");
        for (const auto& [cname, _] : cur.custom_components) {
            changed.push_back("custom_components." + cname);
        }
        std::sort(changed.begin(), changed.end());
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
        return changed;
    }

    if (prev->parent != cur.parent) changed.push_back("parent");
    if (prev->pos != cur.pos) changed.push_back("pos");
    if (prev->rot != cur.rot) changed.push_back("rot");
    if (prev->scale != cur.scale) changed.push_back("scale");
    if (prev->mesh != cur.mesh) changed.push_back("mesh");
    if (prev->material_graph_uri != cur.material_graph_uri) changed.push_back("material_graph_uri");
    if (prev->visible != cur.visible) changed.push_back("visible");

    if (prev->material != cur.material) {
        if (prev->material && cur.material) {
            const auto& a = *prev->material;
            const auto& b = *cur.material;
            if (a.albedo != b.albedo) changed.push_back("material.albedo");
            if (a.roughness != b.roughness) changed.push_back("material.roughness");
            if (a.metallic != b.metallic) changed.push_back("material.metallic");
            if (a.emissive != b.emissive) changed.push_back("material.emissive");
            if (a.emissive_color != b.emissive_color) changed.push_back("material.emissive_color");
            if (a.albedo_tex != b.albedo_tex) changed.push_back("material.albedo_tex");
            if (a.normal_tex != b.normal_tex) changed.push_back("material.normal_tex");
            if (a.orm_tex != b.orm_tex) changed.push_back("material.orm_tex");
            if (a.emissive_tex != b.emissive_tex) changed.push_back("material.emissive_tex");
            if (a.virtual_tex != b.virtual_tex) changed.push_back("material.virtual_tex");
            if (a.clearcoat != b.clearcoat) changed.push_back("material.clearcoat");
            if (a.clearcoat_roughness != b.clearcoat_roughness) changed.push_back("material.clearcoat_roughness");
            if (a.sheen != b.sheen) changed.push_back("material.sheen");
            if (a.subsurface != b.subsurface) changed.push_back("material.subsurface");
            if (a.alpha_mode != b.alpha_mode) changed.push_back("material.alpha_mode");
            if (a.alpha_cutoff != b.alpha_cutoff) changed.push_back("material.alpha_cutoff");
            if (changed.empty() || changed.back().rfind("material.", 0u) != 0u) {
                changed.push_back("material");
            }
        } else {
            changed.push_back("material");
        }
    }
    if (prev->physics != cur.physics) {
        if (prev->physics && cur.physics) {
            const auto& a = *prev->physics;
            const auto& b = *cur.physics;
            if (a.body != b.body) changed.push_back("physics.body");
            if (a.mass != b.mass) changed.push_back("physics.mass");
            if (a.restitution != b.restitution) changed.push_back("physics.restitution");
            if (a.friction != b.friction) changed.push_back("physics.friction");
            if (a.half_extents != b.half_extents) changed.push_back("physics.half_extents");
            if (a.radius != b.radius) changed.push_back("physics.radius");
            if (a.is_trigger != b.is_trigger) changed.push_back("physics.is_trigger");
            if (changed.empty() || changed.back().rfind("physics.", 0u) != 0u) {
                changed.push_back("physics");
            }
        } else {
            changed.push_back("physics");
        }
    }
    if (prev->particle_emitter != cur.particle_emitter) {
        if (prev->particle_emitter && cur.particle_emitter) {
            const auto& a = *prev->particle_emitter;
            const auto& b = *cur.particle_emitter;
            if (a.vfx_uri != b.vfx_uri) changed.push_back("particle_emitter.vfx_uri");
            if (a.texture_uri != b.texture_uri) changed.push_back("particle_emitter.texture_uri");
            if (a.spawn_rate != b.spawn_rate) changed.push_back("particle_emitter.spawn_rate");
            if (a.max_particles != b.max_particles) changed.push_back("particle_emitter.max_particles");
            if (a.enabled != b.enabled) changed.push_back("particle_emitter.enabled");
            if (changed.empty() || changed.back().rfind("particle_emitter.", 0u) != 0u) {
                changed.push_back("particle_emitter");
            }
        } else {
            changed.push_back("particle_emitter");
        }
    }
    if (prev->terrain != cur.terrain) changed.push_back("terrain");
    if (prev->foliage != cur.foliage) changed.push_back("foliage");
    if (prev->skeleton != cur.skeleton) changed.push_back("skeleton");
    if (prev->audio != cur.audio) changed.push_back("audio");
    if (prev->script != cur.script) changed.push_back("script");
    if (prev->network != cur.network) changed.push_back("network");
    if (prev->ai_agent != cur.ai_agent) changed.push_back("ai_agent");
    if (prev->character_controller != cur.character_controller) changed.push_back("character_controller");
    if (prev->nav_agent != cur.nav_agent) changed.push_back("nav_agent");
    if (prev->nav_obstacle != cur.nav_obstacle) changed.push_back("nav_obstacle");
    if (prev->cloth != cur.cloth) changed.push_back("cloth");
    if (prev->hair != cur.hair) changed.push_back("hair");
    if (prev->atmosphere != cur.atmosphere) changed.push_back("atmosphere");
    if (prev->volumetric_clouds != cur.volumetric_clouds) changed.push_back("volumetric_clouds");
    if (prev->custom_components != cur.custom_components) {
        std::unordered_map<std::string_view, const scene::JsonValue*> prev_cc;
        for (const auto& [k, v] : prev->custom_components) prev_cc.emplace(k, &v);
        std::unordered_map<std::string_view, const scene::JsonValue*> cur_cc;
        for (const auto& [k, v] : cur.custom_components) cur_cc.emplace(k, &v);
        for (const auto& [k, v] : cur.custom_components) {
            auto it = prev_cc.find(k);
            if (it == prev_cc.end() || *(it->second) != v) {
                changed.push_back("custom_components." + k);
            }
        }
        for (const auto& [k, _] : prev->custom_components) {
            if (!cur_cc.contains(k)) {
                changed.push_back("custom_components." + k);
            }
        }
    }

    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    return changed;
}

const scene::SceneEntity* find_entity_by_name(const scene::SceneDocument& doc, std::string_view name) noexcept {
    for (const scene::SceneEntity& e : doc.entities) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

scene::SceneEntity* find_entity_by_name_mut(scene::SceneDocument& doc, std::string_view name) noexcept {
    for (scene::SceneEntity& e : doc.entities) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

bool json_to_float(const scene::JsonValue& v, float& out) noexcept {
    if (!v.is_number() || !std::isfinite(v.number_val) ||
        std::fabs(v.number_val) > static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(v.number_val);
    return true;
}

bool json_to_float3(const scene::JsonValue& v, Float3& out) noexcept {
    if (!v.is_array() || v.array_val.size() != 3u) return false;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (!json_to_float(v.array_val[0], x) ||
        !json_to_float(v.array_val[1], y) ||
        !json_to_float(v.array_val[2], z)) {
        return false;
    }
    out = Float3{x, y, z};
    return true;
}

bool json_to_float4(const scene::JsonValue& v, Float4& out) noexcept {
    if (!v.is_array() || v.array_val.size() != 4u) return false;
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    if (!json_to_float(v.array_val[0], x) ||
        !json_to_float(v.array_val[1], y) ||
        !json_to_float(v.array_val[2], z) ||
        !json_to_float(v.array_val[3], w)) {
        return false;
    }
    out = Float4{x, y, z, w};
    return true;
}

bool copy_entity_field_from_source(scene::SceneEntity& dst,
                                   const scene::SceneEntity& src,
                                   std::string_view field_path) {
    if (field_path == "entity" || field_path == "<entity>") {
        dst = src;
        return true;
    }
    if (field_path == "parent") { dst.parent = src.parent; return true; }
    if (field_path == "pos") { dst.pos = src.pos; return true; }
    if (field_path == "rot") { dst.rot = src.rot; return true; }
    if (field_path == "scale") { dst.scale = src.scale; return true; }
    if (field_path == "mesh") { dst.mesh = src.mesh; return true; }
    if (field_path == "material_graph_uri") { dst.material_graph_uri = src.material_graph_uri; return true; }
    if (field_path == "visible") { dst.visible = src.visible; return true; }

    if (field_path == "material") { dst.material = src.material; return true; }
    if (field_path.starts_with("material.")) {
        if (!src.material) { dst.material.reset(); return true; }
        if (!dst.material) dst.material.emplace();
        const std::string_view sub = field_path.substr(9u);
        if (sub == "albedo") { dst.material->albedo = src.material->albedo; return true; }
        if (sub == "roughness") { dst.material->roughness = src.material->roughness; return true; }
        if (sub == "metallic") { dst.material->metallic = src.material->metallic; return true; }
        if (sub == "emissive") { dst.material->emissive = src.material->emissive; return true; }
        if (sub == "emissive_color") { dst.material->emissive_color = src.material->emissive_color; return true; }
        if (sub == "flags") { dst.material->flags = src.material->flags; return true; }
        if (sub == "albedo_tex") { dst.material->albedo_tex = src.material->albedo_tex; return true; }
        if (sub == "normal_tex") { dst.material->normal_tex = src.material->normal_tex; return true; }
        if (sub == "orm_tex") { dst.material->orm_tex = src.material->orm_tex; return true; }
        if (sub == "emissive_tex") { dst.material->emissive_tex = src.material->emissive_tex; return true; }
        if (sub == "virtual_tex") { dst.material->virtual_tex = src.material->virtual_tex; return true; }
        if (sub == "clearcoat") { dst.material->clearcoat = src.material->clearcoat; return true; }
        if (sub == "clearcoat_roughness") { dst.material->clearcoat_roughness = src.material->clearcoat_roughness; return true; }
        if (sub == "sheen") { dst.material->sheen = src.material->sheen; return true; }
        if (sub == "sheen_color") { dst.material->sheen_color = src.material->sheen_color; return true; }
        if (sub == "subsurface") { dst.material->subsurface = src.material->subsurface; return true; }
        if (sub == "subsurface_color") { dst.material->subsurface_color = src.material->subsurface_color; return true; }
        if (sub == "alpha_mode") { dst.material->alpha_mode = src.material->alpha_mode; return true; }
        if (sub == "alpha_cutoff") { dst.material->alpha_cutoff = src.material->alpha_cutoff; return true; }
        dst.material = src.material;
        return true;
    }
    if (field_path == "physics") { dst.physics = src.physics; return true; }
    if (field_path.starts_with("physics.")) {
        if (!src.physics) { dst.physics.reset(); return true; }
        if (!dst.physics) dst.physics.emplace();
        const std::string_view sub = field_path.substr(8u);
        if (sub == "body") { dst.physics->body = src.physics->body; return true; }
        if (sub == "mass") { dst.physics->mass = src.physics->mass; return true; }
        if (sub == "restitution") { dst.physics->restitution = src.physics->restitution; return true; }
        if (sub == "friction") { dst.physics->friction = src.physics->friction; return true; }
        if (sub == "linear_damping") { dst.physics->linear_damping = src.physics->linear_damping; return true; }
        if (sub == "angular_damping") { dst.physics->angular_damping = src.physics->angular_damping; return true; }
        if (sub == "shape") { dst.physics->shape = src.physics->shape; return true; }
        if (sub == "half_extents") { dst.physics->half_extents = src.physics->half_extents; return true; }
        if (sub == "radius") { dst.physics->radius = src.physics->radius; return true; }
        if (sub == "half_height") { dst.physics->half_height = src.physics->half_height; return true; }
        if (sub == "is_trigger") { dst.physics->is_trigger = src.physics->is_trigger; return true; }
        if (sub == "enable_ccd") { dst.physics->enable_ccd = src.physics->enable_ccd; return true; }
        dst.physics = src.physics;
        return true;
    }
    if (field_path == "particle_emitter") { dst.particle_emitter = src.particle_emitter; return true; }
    if (field_path.starts_with("particle_emitter.")) {
        if (!src.particle_emitter) { dst.particle_emitter.reset(); return true; }
        if (!dst.particle_emitter) dst.particle_emitter.emplace();
        const std::string_view sub = field_path.substr(17u);
        if (sub == "vfx_uri") { dst.particle_emitter->vfx_uri = src.particle_emitter->vfx_uri; return true; }
        if (sub == "texture_uri") { dst.particle_emitter->texture_uri = src.particle_emitter->texture_uri; return true; }
        if (sub == "spawn_rate") { dst.particle_emitter->spawn_rate = src.particle_emitter->spawn_rate; return true; }
        if (sub == "max_particles") { dst.particle_emitter->max_particles = src.particle_emitter->max_particles; return true; }
        if (sub == "enabled") { dst.particle_emitter->enabled = src.particle_emitter->enabled; return true; }
        if (sub == "looping") { dst.particle_emitter->looping = src.particle_emitter->looping; return true; }
        dst.particle_emitter = src.particle_emitter;
        return true;
    }
    if (field_path == "terrain" || field_path.starts_with("terrain.")) { dst.terrain = src.terrain; return true; }
    if (field_path == "foliage" || field_path.starts_with("foliage.")) { dst.foliage = src.foliage; return true; }
    if (field_path == "skeleton" || field_path.starts_with("skeleton.")) { dst.skeleton = src.skeleton; return true; }
    if (field_path == "audio" || field_path.starts_with("audio.")) { dst.audio = src.audio; return true; }
    if (field_path == "script" || field_path.starts_with("script.")) { dst.script = src.script; return true; }
    if (field_path == "network" || field_path.starts_with("network.")) { dst.network = src.network; return true; }
    if (field_path == "ai_agent" || field_path.starts_with("ai_agent.")) { dst.ai_agent = src.ai_agent; return true; }
    if (field_path == "character_controller" || field_path.starts_with("character_controller.")) {
        dst.character_controller = src.character_controller;
        return true;
    }
    if (field_path == "nav_agent" || field_path.starts_with("nav_agent.")) { dst.nav_agent = src.nav_agent; return true; }
    if (field_path == "nav_obstacle" || field_path.starts_with("nav_obstacle.")) { dst.nav_obstacle = src.nav_obstacle; return true; }
    if (field_path == "cloth" || field_path.starts_with("cloth.")) { dst.cloth = src.cloth; return true; }
    if (field_path == "hair" || field_path.starts_with("hair.")) { dst.hair = src.hair; return true; }
    if (field_path == "atmosphere" || field_path.starts_with("atmosphere.")) { dst.atmosphere = src.atmosphere; return true; }
    if (field_path == "volumetric_clouds" || field_path.starts_with("volumetric_clouds.")) {
        dst.volumetric_clouds = src.volumetric_clouds;
        return true;
    }
    if (field_path.starts_with("custom_components.")) {
        const std::string_view rest = field_path.substr(18u);
        const size_t dot = rest.find('.');
        const std::string_view cname = (dot == std::string_view::npos) ? rest : rest.substr(0u, dot);
        if (const auto* sc = src.find_custom_component(cname)) {
            dst.set_custom_component(std::string(cname), *sc);
        } else {
            dst.remove_custom_component(cname);
        }
        return true;
    }
    return false;
}

Status apply_manual_override_value(scene::SceneDocument& merged,
                                   const CollabConflictResolution& res) {
    if (res.manual_entity.has_value()) {
        scene::SceneEntity replacement = *res.manual_entity;
        if (replacement.name.empty()) replacement.name = res.entity_name;
        if (scene::SceneEntity* existing = find_entity_by_name_mut(merged, res.entity_name)) {
            *existing = std::move(replacement);
        } else {
            merged.entities.push_back(std::move(replacement));
        }
        return {};
    }

    if (res.entity_name == "<settings>") {
        if (res.field_path == "settings.ambient") {
            Float3 v{};
            if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for settings.ambient"));
            merged.settings.ambient = v;
            return {};
        }
        if (res.field_path == "settings.gravity") {
            Float3 v{};
            if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for settings.gravity"));
            merged.settings.gravity = v;
            return {};
        }
        if (res.field_path == "settings.fog_density") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for settings.fog_density"));
            merged.settings.fog_density = v;
            return {};
        }
        if (res.field_path == "settings.fog_color") {
            Float3 v{};
            if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for settings.fog_color"));
            merged.settings.fog_color = v;
            return {};
        }
        if (res.field_path == "settings.ibl_intensity") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for settings.ibl_intensity"));
            merged.settings.ibl_intensity = v;
            return {};
        }
        if (res.field_path == "settings.sky_hdr" && res.manual_value.is_string()) {
            merged.settings.sky_hdr = res.manual_value.string_val;
            return {};
        }
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unsupported manual override settings field: " + res.field_path));
    }

    if (res.entity_name.starts_with("light:")) {
        const std::string_view lname = std::string_view(res.entity_name).substr(6u);
        for (scene::SceneLight& l : merged.lights) {
            if (l.name != lname) continue;
            if (res.field_path == "intensity") {
                float v = 0.0f;
                if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid light intensity"));
                l.intensity = v;
                return {};
            }
            if (res.field_path == "color") {
                Float3 v{};
                if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid light color"));
                l.color = v;
                return {};
            }
            if (res.field_path == "pos") {
                Float3 v{};
                if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid light pos"));
                l.pos = v;
                return {};
            }
            if (res.field_path == "dir") {
                Float3 v{};
                if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid light dir"));
                l.dir = v;
                return {};
            }
            if (res.field_path == "range") {
                float v = 0.0f;
                if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid light range"));
                l.range = v;
                return {};
            }
        }
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Manual override light/field not found: " + res.entity_name + "." + res.field_path));
    }

    scene::SceneEntity* ent = find_entity_by_name_mut(merged, res.entity_name);
    if (!ent) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Manual override target entity not found: " + res.entity_name));
    }
    const std::string_view fp = res.field_path;
    if (fp == "pos") {
        Float3 v{};
        if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for pos"));
        ent->pos = v;
        return {};
    }
    if (fp == "rot") {
        Float3 v{};
        if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for rot"));
        ent->rot = v;
        return {};
    }
    if (fp == "scale") {
        Float3 v{};
        if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid manual_value for scale"));
        ent->scale = v;
        return {};
    }
    if (fp == "mesh" && res.manual_value.is_string()) { ent->mesh = res.manual_value.string_val; return {}; }
    if (fp == "parent" && res.manual_value.is_string()) { ent->parent = res.manual_value.string_val; return {}; }
    if (fp == "material_graph_uri" && res.manual_value.is_string()) { ent->material_graph_uri = res.manual_value.string_val; return {}; }
    if (fp == "visible" && res.manual_value.is_bool()) { ent->visible = res.manual_value.bool_val; return {}; }

    if (fp.starts_with("material.")) {
        if (!ent->material) ent->material.emplace();
        const std::string_view sub = fp.substr(9u);
        if (sub == "albedo") {
            Float4 v{};
            if (!json_to_float4(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.albedo"));
            ent->material->albedo = v;
            return {};
        }
        if (sub == "roughness") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.roughness"));
            ent->material->roughness = v;
            return {};
        }
        if (sub == "metallic") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.metallic"));
            ent->material->metallic = v;
            return {};
        }
        if (sub == "emissive") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.emissive"));
            ent->material->emissive = v;
            return {};
        }
        if (sub == "emissive_color") {
            Float3 v{};
            if (!json_to_float3(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid material.emissive_color"));
            ent->material->emissive_color = v;
            return {};
        }
        if (sub == "albedo_tex" && res.manual_value.is_string()) { ent->material->albedo_tex = res.manual_value.string_val; return {}; }
        if (sub == "normal_tex" && res.manual_value.is_string()) { ent->material->normal_tex = res.manual_value.string_val; return {}; }
        if (sub == "orm_tex" && res.manual_value.is_string()) { ent->material->orm_tex = res.manual_value.string_val; return {}; }
        if (sub == "emissive_tex" && res.manual_value.is_string()) { ent->material->emissive_tex = res.manual_value.string_val; return {}; }
    }

    if (fp.starts_with("physics.")) {
        if (!ent->physics) ent->physics.emplace();
        const std::string_view sub = fp.substr(8u);
        if (sub == "mass") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid physics.mass"));
            ent->physics->mass = v;
            return {};
        }
        if (sub == "friction") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid physics.friction"));
            ent->physics->friction = v;
            return {};
        }
        if (sub == "restitution") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid physics.restitution"));
            ent->physics->restitution = v;
            return {};
        }
    }

    if (fp.starts_with("particle_emitter.")) {
        if (!ent->particle_emitter) ent->particle_emitter.emplace();
        const std::string_view sub = fp.substr(17u);
        if (sub == "vfx_uri" && res.manual_value.is_string()) { ent->particle_emitter->vfx_uri = res.manual_value.string_val; return {}; }
        if (sub == "texture_uri" && res.manual_value.is_string()) { ent->particle_emitter->texture_uri = res.manual_value.string_val; return {}; }
        if (sub == "spawn_rate") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid particle_emitter.spawn_rate"));
            ent->particle_emitter->spawn_rate = v;
            return {};
        }
    }

    if (fp.starts_with("audio.")) {
        if (!ent->audio) ent->audio.emplace();
        const std::string_view sub = fp.substr(6u);
        if (sub == "uri" && res.manual_value.is_string()) { ent->audio->uri = res.manual_value.string_val; return {}; }
        if (sub == "volume") {
            float v = 0.0f;
            if (!json_to_float(res.manual_value, v)) return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid audio.volume"));
            ent->audio->volume = v;
            return {};
        }
    }

    if (fp.starts_with("script.")) {
        if (!ent->script) ent->script.emplace();
        const std::string_view sub = fp.substr(7u);
        if (sub == "uri" && res.manual_value.is_string()) { ent->script->uri = res.manual_value.string_val; return {}; }
        if (sub == "enabled" && res.manual_value.is_bool()) { ent->script->enabled = res.manual_value.bool_val; return {}; }
    }

    // Fallback: try reflected component property (e.g. "Component.prop")
    const size_t dot = fp.find('.');
    if (dot != std::string_view::npos && dot > 0u && dot + 1u < fp.size()) {
        if (auto st = scene::set_entity_reflected_property(
                *ent, fp.substr(0u, dot), fp.substr(dot + 1u), res.manual_value, ecs::RangePolicy::Reject);
            st.has_value()) {
            return {};
        }
    }
    return std::unexpected(make_error(ErrorCode::ValidationError,
                                      "Unsupported manual override target: " + res.entity_name + "." + res.field_path));
}

Status apply_source_choice_to_merged(scene::SceneDocument& merged,
                                     const scene::SceneDocument& chosen_src,
                                     std::string_view entity_name,
                                     std::string_view field_path) {
    if (entity_name == "<settings>") {
        if (field_path == "settings.ambient") merged.settings.ambient = chosen_src.settings.ambient;
        else if (field_path == "settings.gravity") merged.settings.gravity = chosen_src.settings.gravity;
        else if (field_path == "settings.fog_density") merged.settings.fog_density = chosen_src.settings.fog_density;
        else if (field_path == "settings.fog_height_falloff") merged.settings.fog_height_falloff = chosen_src.settings.fog_height_falloff;
        else if (field_path == "settings.fog_start") merged.settings.fog_start = chosen_src.settings.fog_start;
        else if (field_path == "settings.fog_color") merged.settings.fog_color = chosen_src.settings.fog_color;
        else if (field_path == "settings.ibl_intensity") merged.settings.ibl_intensity = chosen_src.settings.ibl_intensity;
        else if (field_path == "settings.sky_hdr") merged.settings.sky_hdr = chosen_src.settings.sky_hdr;
        else if (field_path == "settings.intro_sequence") merged.settings.intro_sequence = chosen_src.settings.intro_sequence;
        else merged.settings = chosen_src.settings;
        return {};
    }
    if (entity_name.starts_with("light:")) {
        const std::string_view lname = entity_name.substr(6u);
        const scene::SceneLight* src_l = nullptr;
        for (const auto& l : chosen_src.lights) {
            if (l.name == lname) { src_l = &l; break; }
        }
        auto it = std::find_if(merged.lights.begin(), merged.lights.end(),
                               [&](const scene::SceneLight& l) { return l.name == lname; });
        if (!src_l) {
            if (it != merged.lights.end()) merged.lights.erase(it);
        } else if (it != merged.lights.end()) {
            if (field_path == "intensity") it->intensity = src_l->intensity;
            else if (field_path == "color") it->color = src_l->color;
            else if (field_path == "dir") it->dir = src_l->dir;
            else if (field_path == "pos") it->pos = src_l->pos;
            else if (field_path == "range") it->range = src_l->range;
            else *it = *src_l;
        } else {
            merged.lights.push_back(*src_l);
        }
        return {};
    }
    if (entity_name.starts_with("camera:")) {
        const std::string_view cname = entity_name.substr(7u);
        const scene::SceneCamera* src_c = nullptr;
        for (const auto& c : chosen_src.cameras) {
            if (c.name == cname) { src_c = &c; break; }
        }
        auto it = std::find_if(merged.cameras.begin(), merged.cameras.end(),
                               [&](const scene::SceneCamera& c) { return c.name == cname; });
        if (!src_c) {
            if (it != merged.cameras.end()) merged.cameras.erase(it);
        } else if (it != merged.cameras.end()) {
            *it = *src_c;
        } else {
            merged.cameras.push_back(*src_c);
        }
        return {};
    }
    if (entity_name.starts_with("prefab:")) {
        const std::string_view pname = entity_name.substr(7u);
        const scene::ScenePrefabInstance* src_p = nullptr;
        for (const auto& pi : chosen_src.prefab_instances) {
            if (pi.name == pname) { src_p = &pi; break; }
        }
        auto it = std::find_if(merged.prefab_instances.begin(), merged.prefab_instances.end(),
                               [&](const scene::ScenePrefabInstance& pi) { return pi.name == pname; });
        if (!src_p) {
            if (it != merged.prefab_instances.end()) merged.prefab_instances.erase(it);
        } else if (it != merged.prefab_instances.end()) {
            *it = *src_p;
        } else {
            merged.prefab_instances.push_back(*src_p);
        }
        return {};
    }

    const scene::SceneEntity* src_e = find_entity_by_name(chosen_src, entity_name);
    scene::SceneEntity* dst_e = find_entity_by_name_mut(merged, entity_name);
    if (!src_e) {
        if (dst_e) {
            merged.entities.erase(
                std::remove_if(merged.entities.begin(), merged.entities.end(),
                               [&](const scene::SceneEntity& e) { return e.name == entity_name; }),
                merged.entities.end());
        }
        return {};
    }
    if (!dst_e) {
        merged.entities.push_back(*src_e);
        return {};
    }
    if (!copy_entity_field_from_source(*dst_e, *src_e, field_path)) {
        *dst_e = *src_e;
    }
    return {};
}

std::string lookup_remote_author(const CollabLayerDocument& remote_layer,
                                 std::string_view entity_name,
                                 std::string_view field_path) {
    for (const EntityProvenance& ep : remote_layer.provenance) {
        if (ep.entity_name != entity_name) continue;
        for (const FieldProvenance& fp : ep.fields) {
            if (fp.field_path == field_path && !fp.author_id.empty()) {
                return fp.author_id;
            }
        }
        if (!ep.author_id.empty()) return ep.author_id;
    }
    return remote_layer.author_id;
}

std::vector<EntityProvenance> build_merged_provenance(
    const scene::SceneDocument& base_doc,
    const scene::SceneDocument& local_doc,
    const CollabLayerDocument* remote_layer,
    const scene::SceneDocument& final_doc,
    std::string_view cell_id,
    std::string_view layer_name,
    std::string_view local_author,
    std::string_view new_revision,
    uint64_t now_ms,
    const std::unordered_map<std::string, ConflictResolutionChoice>& resolved_choices) {
    std::unordered_map<std::string_view, const EntityProvenance*> remote_prov_map;
    if (remote_layer != nullptr) {
        for (const EntityProvenance& ep : remote_layer->provenance) {
            remote_prov_map.emplace(ep.entity_name, &ep);
        }
    }

    std::vector<EntityProvenance> out;
    out.reserve(final_doc.entities.size());

    for (const scene::SceneEntity& fe : final_doc.entities) {
        const scene::SceneEntity* be = find_entity_by_name(base_doc, fe.name);
        const scene::SceneEntity* le = find_entity_by_name(local_doc, fe.name);
        const scene::SceneEntity* re = (remote_layer != nullptr)
            ? find_entity_by_name(remote_layer->scene, fe.name)
            : nullptr;

        const bool remote_touched = (re != nullptr && (be == nullptr || *re != *be));
        const bool local_touched = (le != nullptr && (be == nullptr || *le != *be));

        EntityProvenance ep{};
        ep.entity_name = fe.name;
        ep.cell_id = std::string(cell_id);
        ep.layer_name = std::string(layer_name);

        // Start from remote provenance when present
        std::unordered_map<std::string, FieldProvenance> field_map;
        if (auto rit = remote_prov_map.find(fe.name); rit != remote_prov_map.end()) {
            ep.author_id = rit->second->author_id;
            ep.revision = rit->second->revision;
            ep.updated_epoch_ms = rit->second->updated_epoch_ms;
            for (const FieldProvenance& fp : rit->second->fields) {
                field_map.insert_or_assign(fp.field_path, fp);
            }
        } else if (re != nullptr && remote_layer != nullptr) {
            ep.author_id = remote_layer->author_id;
            ep.revision = remote_layer->revision;
            ep.updated_epoch_ms = remote_layer->updated_epoch_ms;
        }

        const std::vector<std::string> local_fields =
            (le != nullptr) ? diff_entity_field_paths(be, *le) : std::vector<std::string>{};
        const std::vector<std::string> remote_fields =
            (re != nullptr) ? diff_entity_field_paths(be, *re) : std::vector<std::string>{};
        const std::vector<std::string> final_vs_remote_fields =
            (re != nullptr) ? diff_entity_field_paths(re, fe) : diff_entity_field_paths(be, fe);

        // Ensure remote-touched fields carry remote provenance if not already recorded
        if (remote_touched && remote_layer != nullptr) {
            for (const std::string& rf : remote_fields) {
                if (!field_map.contains(rf)) {
                    FieldProvenance fp{};
                    fp.field_path = rf;
                    fp.author_id = ep.author_id.empty() ? remote_layer->author_id : ep.author_id;
                    fp.layer_name = std::string(layer_name);
                    fp.cell_id = std::string(cell_id);
                    fp.revision = ep.revision.empty() ? remote_layer->revision : ep.revision;
                    fp.updated_epoch_ms = ep.updated_epoch_ms != 0ULL
                        ? ep.updated_epoch_ms
                        : remote_layer->updated_epoch_ms;
                    field_map.insert_or_assign(rf, std::move(fp));
                }
            }
        }

        // Apply local provenance for every field modified by local (unless explicitly resolved as AcceptRemote)
        bool any_local_won = false;
        auto stamp_local_field = [&](const std::string& field) {
            const std::string rk = fe.name + "|" + field;
            if (auto cit = resolved_choices.find(rk);
                cit != resolved_choices.end() && cit->second == ConflictResolutionChoice::AcceptRemote) {
                return;
            }
            FieldProvenance fp{};
            fp.field_path = field;
            fp.author_id = std::string(local_author);
            fp.layer_name = std::string(layer_name);
            fp.cell_id = std::string(cell_id);
            fp.revision = std::string(new_revision);
            fp.updated_epoch_ms = now_ms;
            field_map.insert_or_assign(field, std::move(fp));
            any_local_won = true;
        };

        if (local_touched) {
            for (const std::string& lf : local_fields) {
                stamp_local_field(lf);
            }
        }
        // Any field differing from remote (including ManualOverride!) belongs to local_author
        for (const std::string& df : final_vs_remote_fields) {
            stamp_local_field(df);
        }

        if (any_local_won || ep.author_id.empty()) {
            ep.author_id = std::string(local_author);
            ep.revision = std::string(new_revision);
            ep.updated_epoch_ms = now_ms;
        }

        ep.fields.reserve(field_map.size());
        for (auto& [_, fp] : field_map) {
            ep.fields.push_back(std::move(fp));
        }
        std::sort(ep.fields.begin(), ep.fields.end(),
                  [](const FieldProvenance& a, const FieldProvenance& b) {
                      return a.field_path < b.field_path;
                  });
        out.push_back(std::move(ep));
    }

    std::sort(out.begin(), out.end(),
              [](const EntityProvenance& a, const EntityProvenance& b) {
                  return a.entity_name < b.entity_name;
              });
    return out;
}

// ============================================================================
// Layer Revision History Archive (.stratum_revisions/<cell>/<layer>/<hex>.stlayer)
// ============================================================================

Status archive_layer_revision(const fs::path& world_dir, const CollabLayerDocument& layer) {
    if (!is_valid_sha256_revision_token(layer.revision)) {
        return {};
    }
    const std::string hex = layer.revision.substr(7u);
    const std::string rel_hist_file = std::format(
        ".stratum_revisions/{}/{}/{}.stlayer", layer.cell_id, layer.layer_name, hex);
    if (auto vst = verify_contained_file_path(world_dir, rel_hist_file); !vst) {
        return vst;
    }
    const fs::path hist_dir = world_dir / ".stratum_revisions" / layer.cell_id / layer.layer_name;
    std::error_code ec;
    fs::create_directories(hist_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating layer revision history dir: " + ec.message()));
    }
    if (auto vst2 = verify_contained_file_path(world_dir, rel_hist_file); !vst2) {
        return vst2;
    }
    const fs::path snap_path = world_dir / fs::path(rel_hist_file);
    if (!fs::exists(snap_path, ec)) {
        const std::string text = serialize_stlayer_json(layer, 2) + "\n";
        if (auto st = core::os_write_file_atomic_durable(snap_path, text, "stlayer_hist"); !st) {
            return st;
        }
    }

    // Bound stored revisions per layer to prevent unbounded disk growth
    std::vector<std::pair<fs::file_time_type, fs::path>> files;
    for (fs::directory_iterator it(hist_dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".stlayer") {
            std::error_code tec;
            const fs::file_status fst = fs::symlink_status(it->path(), tec);
            if (tec || fs::is_symlink(fst) || !fs::is_regular_file(fst)) continue;
            const auto mt = fs::last_write_time(it->path(), tec);
            if (!tec) files.emplace_back(mt, it->path());
        }
    }
    if (files.size() > kMaxHistoryRevisionsPerLayer) {
        std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        const size_t to_remove = files.size() - kMaxHistoryRevisionsPerLayer;
        for (size_t i = 0u; i < to_remove; ++i) {
            if (files[i].second == snap_path) continue;
            std::error_code rec;
            fs::remove(files[i].second, rec);
        }
    }
    return {};
}

Result<CollabLayerDocument> load_archived_layer_revision(const fs::path& world_dir,
                                                         std::string_view cell_id,
                                                         std::string_view layer_name,
                                                         std::string_view revision) {
    if (!is_valid_sha256_revision_token(revision)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid SHA-256 base revision token: " + std::string(revision)));
    }
    const std::string hex = std::string(revision.substr(7u));
    const std::string rel_hist_file = std::format(
        ".stratum_revisions/{}/{}/{}.stlayer", cell_id, layer_name, hex);
    if (auto vst = verify_contained_file_path(world_dir, rel_hist_file); !vst) {
        return std::unexpected(vst.error());
    }
    return load_stlayer(world_dir / fs::path(rel_hist_file));
}

// ============================================================================
// Sync `world.stworld` Collaborative Layer Index (Short Atomic Upsert)
// ============================================================================

StrictJson layer_summary_to_strict_json(const CollabLayerSummary& s) {
    StrictJson j = make_sjson_object();
    j.set("cell_id", make_sjson_string(s.cell_id));
    j.set("layer_name", make_sjson_string(s.layer_name));
    j.set("layer_path", make_sjson_string(s.layer_path));
    j.set("layer_priority", make_sjson_i64(s.layer_priority));
    j.set("active", make_sjson_bool(s.active));
    j.set("revision", make_sjson_string(s.revision));
    j.set("author_id", make_sjson_string(s.author_id));
    j.set("updated_epoch_ms", make_sjson_u64(s.updated_epoch_ms));
    j.set("entity_count", make_sjson_u64(s.entity_count));
    j.set("removed_entity_count", make_sjson_u64(s.removed_entity_count));
    return j;
}

Status upsert_world_manifest_collab_entry(const fs::path& world_dir,
                                          const CollabLayerSummary* upsert_entry,
                                          const CollabWorldInitOptions* init_opts) {
    if (auto vst = verify_contained_file_path(world_dir, "world.stworld"); !vst) {
        return vst;
    }
    if (auto vst2 = verify_contained_file_path(world_dir, "world.stworld.lock"); !vst2) {
        return vst2;
    }
    const fs::path manifest_path = world_dir / "world.stworld";
    scene::SceneLockOptions lopts{};
    lopts.timeout_ms = 5000u;
    auto lock = scene::SceneFileLock::acquire(manifest_path, lopts);
    if (!lock) {
        return std::unexpected(lock.error());
    }

    StrictJson root = make_sjson_object();
    std::error_code ec;
    if (fs::exists(manifest_path, ec) && !ec) {
        auto bytes = read_file_bounded(manifest_path);
        if (!bytes) return std::unexpected(bytes.error());
        StrictCollabJsonParser parser(*bytes);
        auto parsed = parser.parse();
        if (!parsed || parsed->kind != StrictJson::Kind::Object) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Failed parsing existing world.stworld JSON"));
        }
        root = std::move(*parsed);
    } else {
        root.set("schema_version", make_sjson_u64(kCollabWorldSchemaVersion));
        if (fs::is_regular_file(world_dir / "world.stpartition", ec) && !ec) {
            root.set("partition_manifest", make_sjson_string("world.stpartition"));
        }
        if (fs::is_regular_file(world_dir / "base_scene.stscene", ec) && !ec) {
            root.set("base_scene", make_sjson_string("base_scene.stscene"));
        }
    }

    StrictJson collab = make_sjson_object();
    std::vector<CollabLayerSummary> layers;
    std::string layers_dir_rel = init_opts ? init_opts->layers_subdir : std::string("layers");
    std::string leases_dir_rel = init_opts ? init_opts->leases_subdir : std::string(".stratum_leases");

    if (const StrictJson* existing_collab = root.find("collab");
        existing_collab && existing_collab->kind == StrictJson::Kind::Object) {
        if (const StrictJson* ld = existing_collab->find("layers_dir");
            ld && ld->kind == StrictJson::Kind::String && is_safe_collab_relative_path(ld->sval)) {
            layers_dir_rel = ld->sval;
        }
        if (const StrictJson* lsd = existing_collab->find("leases_dir");
            lsd && lsd->kind == StrictJson::Kind::String && !lsd->sval.empty()) {
            leases_dir_rel = lsd->sval;
        }
        if (const StrictJson* arr = existing_collab->find("layers");
            arr && arr->kind == StrictJson::Kind::Array) {
            for (const StrictJson& item : arr->aval) {
                if (item.kind != StrictJson::Kind::Object) continue;
                auto cid = require_string(item, "cell_id", "world.stworld collab layer");
                auto ln = require_string(item, "layer_name", "world.stworld collab layer");
                auto lp = require_string(item, "layer_path", "world.stworld collab layer");
                if (!cid || !ln || !lp) continue;
                CollabLayerSummary s{};
                s.cell_id = *cid;
                s.layer_name = *ln;
                s.layer_path = *lp;
                if (const StrictJson* pr = item.find("layer_priority"); pr && pr->has_ival) {
                    s.layer_priority = static_cast<int32_t>(pr->ival);
                } else {
                    s.layer_priority = default_collab_layer_priority(s.layer_name);
                }
                if (const StrictJson* ac = item.find("active"); ac && ac->kind == StrictJson::Kind::Bool) {
                    s.active = ac->bval;
                }
                if (const StrictJson* rv = item.find("revision"); rv && rv->kind == StrictJson::Kind::String) {
                    s.revision = rv->sval;
                }
                if (const StrictJson* au = item.find("author_id"); au && au->kind == StrictJson::Kind::String) {
                    s.author_id = au->sval;
                }
                if (const StrictJson* ts = item.find("updated_epoch_ms"); ts && ts->has_uval) {
                    s.updated_epoch_ms = ts->uval;
                }
                if (const StrictJson* ecnt = item.find("entity_count"); ecnt && ecnt->has_uval) {
                    s.entity_count = static_cast<uint32_t>(ecnt->uval);
                }
                if (const StrictJson* rcnt = item.find("removed_entity_count"); rcnt && rcnt->has_uval) {
                    s.removed_entity_count = static_cast<uint32_t>(rcnt->uval);
                }
                layers.push_back(std::move(s));
            }
        }
    }

    if (upsert_entry != nullptr) {
        bool replaced = false;
        for (CollabLayerSummary& s : layers) {
            if (s.cell_id == upsert_entry->cell_id && s.layer_name == upsert_entry->layer_name) {
                s = *upsert_entry;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            layers.push_back(*upsert_entry);
        }
    }

    std::sort(layers.begin(), layers.end(), [](const CollabLayerSummary& a, const CollabLayerSummary& b) {
        return std::tie(a.cell_id, a.layer_priority, a.layer_name) <
               std::tie(b.cell_id, b.layer_priority, b.layer_name);
    });

    collab.set("schema_version", make_sjson_u64(kCollabWorldSchemaVersion));
    collab.set("layers_dir", make_sjson_string(layers_dir_rel));
    collab.set("leases_dir", make_sjson_string(leases_dir_rel));
    StrictJson arr = make_sjson_array();
    arr.aval.reserve(layers.size());
    for (const CollabLayerSummary& s : layers) {
        arr.aval.push_back(layer_summary_to_strict_json(s));
    }
    collab.set("layers", std::move(arr));
    root.set("collab", std::move(collab));

    const std::string out_text = dump_strict_json(root, 2) + "\n";
    return core::os_write_file_atomic_durable(manifest_path, out_text, "stworld");
}

} // namespace

// ============================================================================
// Public Validation & Enum Helpers
// ============================================================================

bool is_valid_collab_segment(std::string_view segment) noexcept {
    if (segment.empty() || segment.size() > kMaxCollabSegmentLen) {
        return false;
    }
    if (segment == "." || segment == "..") {
        return false;
    }
    const unsigned char first = static_cast<unsigned char>(segment.front());
    if (!(std::isalnum(first) || first == '_')) {
        return false;
    }
    if (segment.back() == '.') {
        return false;
    }
    for (size_t i = 0u; i < segment.size(); ++i) {
        const char ch = segment[i];
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c == 0x7Fu) return false;
        if (ch == '/' || ch == '\\' || ch == ':' || ch == ' ' || ch == '\t') return false;
        if (ch == '.' && i + 1u < segment.size() && segment[i + 1u] == '.') return false;
        if (!(std::isalnum(c) || ch == '_' || ch == '-' || ch == '.')) {
            return false;
        }
    }
    return true;
}

bool is_safe_collab_relative_path(std::string_view rel_path) noexcept {
    if (rel_path.empty() || rel_path.size() > 512u) return false;
    if (rel_path.front() == '/' || rel_path.back() == '/') return false;
    if (rel_path.size() >= 2u && std::isalpha(static_cast<unsigned char>(rel_path[0])) && rel_path[1] == ':') {
        return false;
    }
    for (char ch : rel_path) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x20u || c == 0x7Fu || ch == '\\' || ch == ':') {
            return false;
        }
    }
    size_t start = 0u;
    while (start <= rel_path.size()) {
        const size_t slash = rel_path.find('/', start);
        const std::string_view seg = (slash == std::string_view::npos)
            ? rel_path.substr(start)
            : rel_path.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return false;
        }
        if (slash == std::string_view::npos) break;
        start = slash + 1u;
    }
    return true;
}

int32_t default_collab_layer_priority(std::string_view layer_name) noexcept {
    if (layer_name == "base_terrain")        return 10;
    if (layer_name == "architecture")        return 100;
    if (layer_name == "lighting")            return 200;
    if (layer_name == "gameplay_encounters") return 300;
    if (layer_name == "foliage_dressing")    return 400;
    if (layer_name == "vfx_dressing")        return 500;
    if (layer_name == "audio_zones")         return 600;
    return 1000;
}

uint64_t collab_now_epoch_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    return (ms > 0) ? static_cast<uint64_t>(ms) : 0ULL;
}

std::string_view lease_scope_to_string(LeaseScope scope) noexcept {
    switch (scope) {
        case LeaseScope::CellLayer: return "cell_layer";
        case LeaseScope::Entity:    return "entity";
    }
    return "cell_layer";
}

bool parse_lease_scope(std::string_view text, LeaseScope& out) noexcept {
    const std::string low = to_lower_ascii(text);
    if (low == "cell_layer" || low == "celllayer" || low == "layer") {
        out = LeaseScope::CellLayer;
        return true;
    }
    if (low == "entity") {
        out = LeaseScope::Entity;
        return true;
    }
    return false;
}

std::string_view collab_commit_policy_to_string(CollabCommitPolicy policy) noexcept {
    switch (policy) {
        case CollabCommitPolicy::FailOnConflict: return "fail";
        case CollabCommitPolicy::Merge3Way:      return "merge";
        case CollabCommitPolicy::ForceReplace:   return "force";
    }
    return "fail";
}

bool parse_collab_commit_policy(std::string_view text, CollabCommitPolicy& out) noexcept {
    const std::string low = to_lower_ascii(text);
    if (low == "fail" || low == "fail_on_conflict") {
        out = CollabCommitPolicy::FailOnConflict;
        return true;
    }
    if (low == "merge" || low == "merge_3way" || low == "3way") {
        out = CollabCommitPolicy::Merge3Way;
        return true;
    }
    if (low == "force" || low == "force_replace") {
        out = CollabCommitPolicy::ForceReplace;
        return true;
    }
    return false;
}

std::string_view conflict_resolution_choice_to_string(ConflictResolutionChoice choice) noexcept {
    switch (choice) {
        case ConflictResolutionChoice::AcceptLocal:    return "accept_local";
        case ConflictResolutionChoice::AcceptRemote:   return "accept_remote";
        case ConflictResolutionChoice::ManualOverride: return "manual_override";
    }
    return "accept_local";
}

bool parse_conflict_resolution_choice(std::string_view text, ConflictResolutionChoice& out) noexcept {
    const std::string low = to_lower_ascii(text);
    if (low == "accept_local" || low == "local") {
        out = ConflictResolutionChoice::AcceptLocal;
        return true;
    }
    if (low == "accept_remote" || low == "remote") {
        out = ConflictResolutionChoice::AcceptRemote;
        return true;
    }
    if (low == "manual_override" || low == "manual") {
        out = ConflictResolutionChoice::ManualOverride;
        return true;
    }
    return false;
}

// ============================================================================
// CollabLeaseGuard RAII Wrapper
// ============================================================================

CollabLeaseGuard::CollabLeaseGuard(std::filesystem::path world_dir, CollabLease lease) noexcept
    : world_dir_(std::move(world_dir)), lease_(std::move(lease)), active_(true) {}

CollabLeaseGuard::~CollabLeaseGuard() noexcept {
    release();
}

CollabLeaseGuard::CollabLeaseGuard(CollabLeaseGuard&& other) noexcept
    : world_dir_(std::move(other.world_dir_)),
      lease_(std::move(other.lease_)),
      active_(other.active_) {
    other.active_ = false;
    other.world_dir_.clear();
}

CollabLeaseGuard& CollabLeaseGuard::operator=(CollabLeaseGuard&& other) noexcept {
    if (this != &other) {
        release();
        world_dir_ = std::move(other.world_dir_);
        lease_ = std::move(other.lease_);
        active_ = other.active_;
        other.active_ = false;
        other.world_dir_.clear();
    }
    return *this;
}

void CollabLeaseGuard::release() noexcept {
    if (active_) {
        ReleaseLeaseRequest req{};
        req.lease_id = lease_.lease_id;
        req.author_id = lease_.author_id;
        req.cell_id = lease_.cell_id;
        (void)release_lease(world_dir_, req);
        active_ = false;
    }
}

// ============================================================================
// Canonical Revision & Strict .stlayer / .stlease Codecs
// ============================================================================

std::string compute_collab_layer_revision(const CollabLayerDocument& layer) {
    scene::SceneDocument canonical_scene = layer.scene;
    scene::ensure_scene_entity_ids(canonical_scene);
    const std::string scene_json_text = dump_strict_json(
        scene_json_to_strict(scene::scene_to_json(canonical_scene)), 0);

    std::vector<std::string> sorted_removed = layer.removed_entities;
    std::sort(sorted_removed.begin(), sorted_removed.end());
    sorted_removed.erase(std::unique(sorted_removed.begin(), sorted_removed.end()), sorted_removed.end());

    assets::Sha256Hasher h;
    h.update("stratum.collab.layer.v1");
    h.update_u8(0u);
    h.update_u32_le(layer.schema_version);
    h.update_length_prefixed(layer.cell_id);
    h.update_length_prefixed(layer.layer_name);
    h.update_u32_le(static_cast<uint32_t>(layer.layer_priority));
    h.update_u8(layer.active ? 1u : 0u);
    h.update_u8(layer.override_settings ? 1u : 0u);
    h.update_length_prefixed(layer.base_cell_path);
    h.update_u64_le(static_cast<uint64_t>(sorted_removed.size()));
    for (const std::string& r : sorted_removed) {
        h.update_length_prefixed(r);
    }
    h.update_length_prefixed(scene_json_text);
    return "sha256:" + h.finalize_hex();
}

Status validate_collab_layer(const CollabLayerDocument& layer) {
    if (layer.schema_version != kCollabLayerSchemaVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unsupported .stlayer schema_version: " + std::to_string(layer.schema_version)));
    }
    if (!is_valid_collab_segment(layer.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stlayer cell_id: '" + layer.cell_id + "'"));
    }
    if (!is_valid_collab_segment(layer.layer_name)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stlayer layer_name: '" + layer.layer_name + "'"));
    }
    if (layer.layer_priority < kMinLayerPriority || layer.layer_priority > kMaxLayerPriority) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Out-of-range .stlayer layer_priority"));
    }
    if (!layer.base_cell_path.empty() && !is_safe_collab_relative_path(layer.base_cell_path)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Unsafe .stlayer base_cell_path (must be safe relative POSIX path): '" +
                                              layer.base_cell_path + "'"));
    }
    if (!is_valid_collab_segment(layer.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stlayer author_id: '" + layer.author_id + "'"));
    }
    if (!layer.session_id.empty() && !is_valid_collab_segment(layer.session_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stlayer session_id: '" + layer.session_id + "'"));
    }
    if (!layer.revision.empty() && !is_valid_sha256_revision_token(layer.revision)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid .stlayer SHA-256 revision token: '" + layer.revision + "'"));
    }
    for (const std::string& rem : layer.removed_entities) {
        if (rem.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Empty entity name in .stlayer removed_entities"));
        }
    }
    if (auto vst = scene::validate_scene(layer.scene); !vst) {
        return vst;
    }
    for (const EntityProvenance& ep : layer.provenance) {
        if (ep.entity_name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Empty entity_name in .stlayer provenance"));
        }
        if (!is_valid_collab_segment(ep.author_id) ||
            !is_valid_collab_segment(ep.layer_name) ||
            !is_valid_collab_segment(ep.cell_id)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Invalid provenance metadata segment in .stlayer"));
        }
        if (!ep.revision.empty() && !is_valid_sha256_revision_token(ep.revision)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Invalid provenance revision token in .stlayer"));
        }
        for (const FieldProvenance& fp : ep.fields) {
            if (fp.field_path.empty() || !is_valid_collab_segment(fp.author_id) ||
                !is_valid_collab_segment(fp.layer_name) || !is_valid_collab_segment(fp.cell_id)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid field provenance entry in .stlayer"));
            }
            if (!fp.revision.empty() && !is_valid_sha256_revision_token(fp.revision)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid field provenance revision token in .stlayer"));
            }
        }
    }
    return {};
}

std::string serialize_stlayer_json(const CollabLayerDocument& layer, int indent) {
    StrictJson root = make_sjson_object();
    root.set("schema_version", make_sjson_u64(layer.schema_version));
    root.set("cell_id", make_sjson_string(layer.cell_id));
    root.set("layer_name", make_sjson_string(layer.layer_name));
    root.set("layer_priority", make_sjson_i64(layer.layer_priority));
    root.set("active", make_sjson_bool(layer.active));
    root.set("override_settings", make_sjson_bool(layer.override_settings));
    root.set("base_cell_path", make_sjson_string(layer.base_cell_path));
    root.set("author_id", make_sjson_string(layer.author_id));
    root.set("session_id", make_sjson_string(layer.session_id));
    root.set("updated_epoch_ms", make_sjson_u64(layer.updated_epoch_ms));
    const std::string rev = layer.revision.empty() ? compute_collab_layer_revision(layer) : layer.revision;
    root.set("revision", make_sjson_string(rev));

    StrictJson rem_arr = make_sjson_array();
    std::vector<std::string> sorted_rem = layer.removed_entities;
    std::sort(sorted_rem.begin(), sorted_rem.end());
    sorted_rem.erase(std::unique(sorted_rem.begin(), sorted_rem.end()), sorted_rem.end());
    for (const std::string& r : sorted_rem) {
        rem_arr.aval.push_back(make_sjson_string(r));
    }
    root.set("removed_entities", std::move(rem_arr));

    root.set("scene", scene_json_to_strict(scene::scene_to_json(layer.scene)));

    StrictJson prov_arr = make_sjson_array();
    std::vector<const EntityProvenance*> sorted_prov;
    sorted_prov.reserve(layer.provenance.size());
    for (const EntityProvenance& ep : layer.provenance) sorted_prov.push_back(&ep);
    std::sort(sorted_prov.begin(), sorted_prov.end(),
              [](const EntityProvenance* a, const EntityProvenance* b) {
                  return a->entity_name < b->entity_name;
              });
    for (const EntityProvenance* ep : sorted_prov) {
        StrictJson pj = make_sjson_object();
        pj.set("entity_name", make_sjson_string(ep->entity_name));
        pj.set("author_id", make_sjson_string(ep->author_id));
        pj.set("layer_name", make_sjson_string(ep->layer_name));
        pj.set("cell_id", make_sjson_string(ep->cell_id));
        pj.set("revision", make_sjson_string(ep->revision));
        pj.set("updated_epoch_ms", make_sjson_u64(ep->updated_epoch_ms));
        StrictJson farr = make_sjson_array();
        for (const FieldProvenance& fp : ep->fields) {
            StrictJson fj = make_sjson_object();
            fj.set("field_path", make_sjson_string(fp.field_path));
            fj.set("author_id", make_sjson_string(fp.author_id));
            fj.set("layer_name", make_sjson_string(fp.layer_name));
            fj.set("cell_id", make_sjson_string(fp.cell_id));
            fj.set("revision", make_sjson_string(fp.revision));
            fj.set("updated_epoch_ms", make_sjson_u64(fp.updated_epoch_ms));
            farr.aval.push_back(std::move(fj));
        }
        pj.set("fields", std::move(farr));
        prov_arr.aval.push_back(std::move(pj));
    }
    root.set("provenance", std::move(prov_arr));
    return dump_strict_json(root, indent);
}

Result<CollabLayerDocument> parse_stlayer_json(std::string_view json_text) {
    StrictCollabJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) return std::unexpected(root_res.error());
    const StrictJson& root = *root_res;

    if (auto st = verify_allowed_keys(
            root,
            {"schema_version", "cell_id", "layer_name", "layer_priority", "active",
             "override_settings", "base_cell_path", "author_id", "session_id",
             "updated_epoch_ms", "revision", "removed_entities", "scene", "provenance"},
            ".stlayer root"); !st) {
        return std::unexpected(st.error());
    }

    CollabLayerDocument layer{};
    auto sv = require_exact_u32(root, "schema_version", ".stlayer");
    if (!sv) return std::unexpected(sv.error());
    layer.schema_version = *sv;

    auto cid = require_string(root, "cell_id", ".stlayer");
    if (!cid) return std::unexpected(cid.error());
    layer.cell_id = std::move(*cid);

    auto lname = require_string(root, "layer_name", ".stlayer");
    if (!lname) return std::unexpected(lname.error());
    layer.layer_name = std::move(*lname);

    auto prio = require_exact_i32(root, "layer_priority", ".stlayer");
    if (!prio) return std::unexpected(prio.error());
    layer.layer_priority = *prio;

    auto act = require_bool(root, "active", ".stlayer");
    if (!act) return std::unexpected(act.error());
    layer.active = *act;

    if (const StrictJson* os = root.find("override_settings")) {
        if (os->kind != StrictJson::Kind::Bool) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'override_settings' must be boolean"));
        }
        layer.override_settings = os->bval;
    }

    if (const StrictJson* bcp = root.find("base_cell_path")) {
        if (bcp->kind != StrictJson::Kind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'base_cell_path' must be string"));
        }
        layer.base_cell_path = bcp->sval;
    }

    auto auth = require_string(root, "author_id", ".stlayer");
    if (!auth) return std::unexpected(auth.error());
    layer.author_id = std::move(*auth);

    if (const StrictJson* sid = root.find("session_id")) {
        if (sid->kind != StrictJson::Kind::String) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'session_id' must be string"));
        }
        layer.session_id = sid->sval;
    }

    auto ts = require_exact_u64(root, "updated_epoch_ms", ".stlayer");
    if (!ts) return std::unexpected(ts.error());
    layer.updated_epoch_ms = *ts;

    auto rev = require_string(root, "revision", ".stlayer");
    if (!rev) return std::unexpected(rev.error());
    layer.revision = std::move(*rev);

    if (const StrictJson* rem = root.find("removed_entities")) {
        if (rem->kind != StrictJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'removed_entities' must be array"));
        }
        layer.removed_entities.reserve(rem->aval.size());
        for (const StrictJson& elem : rem->aval) {
            if (elem.kind != StrictJson::Kind::String || elem.sval.empty()) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Invalid entry in removed_entities"));
            }
            layer.removed_entities.push_back(elem.sval);
        }
    }

    const StrictJson* scene_s = root.find("scene");
    if (!scene_s || scene_s->kind != StrictJson::Kind::Object) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing or invalid 'scene' object in .stlayer"));
    }
    auto scene_jv = strict_to_scene_json(*scene_s);
    if (!scene_jv) return std::unexpected(scene_jv.error());
    auto scene_doc = scene::scene_from_json(*scene_jv);
    if (!scene_doc) return std::unexpected(scene_doc.error());
    layer.scene = std::move(*scene_doc);
    scene::ensure_scene_entity_ids(layer.scene);

    if (const StrictJson* prov = root.find("provenance")) {
        if (prov->kind != StrictJson::Kind::Array) {
            return std::unexpected(make_error(ErrorCode::ParseError, "'provenance' must be array"));
        }
        layer.provenance.reserve(prov->aval.size());
        for (const StrictJson& pj : prov->aval) {
            if (auto st = verify_allowed_keys(
                    pj,
                    {"entity_name", "author_id", "layer_name", "cell_id",
                     "revision", "updated_epoch_ms", "fields"},
                    ".stlayer provenance entry"); !st) {
                return std::unexpected(st.error());
            }
            EntityProvenance ep{};
            auto en = require_string(pj, "entity_name", "provenance");
            auto pa = require_string(pj, "author_id", "provenance");
            auto pl = require_string(pj, "layer_name", "provenance");
            auto pc = require_string(pj, "cell_id", "provenance");
            auto pr = require_string(pj, "revision", "provenance");
            auto pt = require_exact_u64(pj, "updated_epoch_ms", "provenance");
            if (!en) return std::unexpected(en.error());
            if (!pa) return std::unexpected(pa.error());
            if (!pl) return std::unexpected(pl.error());
            if (!pc) return std::unexpected(pc.error());
            if (!pr) return std::unexpected(pr.error());
            if (!pt) return std::unexpected(pt.error());
            ep.entity_name = std::move(*en);
            ep.author_id = std::move(*pa);
            ep.layer_name = std::move(*pl);
            ep.cell_id = std::move(*pc);
            ep.revision = std::move(*pr);
            ep.updated_epoch_ms = *pt;

            if (const StrictJson* flds = pj.find("fields")) {
                if (flds->kind != StrictJson::Kind::Array) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "provenance 'fields' must be array"));
                }
                ep.fields.reserve(flds->aval.size());
                for (const StrictJson& fj : flds->aval) {
                    if (auto st = verify_allowed_keys(
                            fj,
                            {"field_path", "author_id", "layer_name", "cell_id",
                             "revision", "updated_epoch_ms"},
                            ".stlayer field provenance"); !st) {
                        return std::unexpected(st.error());
                    }
                    FieldProvenance fp{};
                    auto fpath = require_string(fj, "field_path", "field_provenance");
                    auto fa = require_string(fj, "author_id", "field_provenance");
                    auto fl = require_string(fj, "layer_name", "field_provenance");
                    auto fc = require_string(fj, "cell_id", "field_provenance");
                    auto fr = require_string(fj, "revision", "field_provenance");
                    auto ft = require_exact_u64(fj, "updated_epoch_ms", "field_provenance");
                    if (!fpath) return std::unexpected(fpath.error());
                    if (!fa) return std::unexpected(fa.error());
                    if (!fl) return std::unexpected(fl.error());
                    if (!fc) return std::unexpected(fc.error());
                    if (!fr) return std::unexpected(fr.error());
                    if (!ft) return std::unexpected(ft.error());
                    fp.field_path = std::move(*fpath);
                    fp.author_id = std::move(*fa);
                    fp.layer_name = std::move(*fl);
                    fp.cell_id = std::move(*fc);
                    fp.revision = std::move(*fr);
                    fp.updated_epoch_ms = *ft;
                    ep.fields.push_back(std::move(fp));
                }
            }
            layer.provenance.push_back(std::move(ep));
        }
    }

    if (auto vst = validate_collab_layer(layer); !vst) {
        return std::unexpected(vst.error());
    }
    return layer;
}

Status save_stlayer_atomic(const fs::path& path, const CollabLayerDocument& layer) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty path for save_stlayer_atomic"));
    }
    if (auto vst = validate_collab_layer(layer); !vst) {
        return vst;
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating .stlayer parent dir: " + ec.message()));
        }
    }
    const std::string text = serialize_stlayer_json(layer, 2) + "\n";
    return core::os_write_file_atomic_durable(path, text, "stlayer");
}

Result<CollabLayerDocument> load_stlayer(const fs::path& path) {
    auto bytes = read_file_bounded(path);
    if (!bytes) return std::unexpected(bytes.error());
    return parse_stlayer_json(*bytes);
}

Status validate_collab_lease(const CollabLease& lease) {
    if (lease.schema_version != kCollabLeaseSchemaVersion) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unsupported .stlease schema_version"));
    }
    if (!is_valid_collab_segment(lease.lease_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease_id"));
    }
    if (!is_valid_collab_segment(lease.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease cell_id"));
    }
    if (lease.scope == LeaseScope::CellLayer) {
        if (!is_valid_collab_segment(lease.layer_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "CellLayer lease requires valid layer_name"));
        }
        if (!lease.entity_name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "CellLayer lease must not set entity_name"));
        }
    } else {
        if (!is_valid_collab_segment(lease.entity_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity lease requires valid entity_name"));
        }
        if (!lease.layer_name.empty() && !is_valid_collab_segment(lease.layer_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid Entity lease layer_name"));
        }
    }
    if (!is_valid_collab_segment(lease.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease author_id"));
    }
    if (!lease.session_id.empty() && !is_valid_collab_segment(lease.session_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease session_id"));
    }
    if (lease.ttl_ms < kMinLeaseTtlMs || lease.ttl_ms > kMaxLeaseTtlMs) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Lease ttl_ms out of allowed range [100, 86400000]"));
    }
    return {};
}

std::string serialize_stlease_json(const CollabLease& lease, int indent) {
    StrictJson root = make_sjson_object();
    root.set("schema_version", make_sjson_u64(lease.schema_version));
    root.set("lease_id", make_sjson_string(lease.lease_id));
    root.set("scope", make_sjson_string(std::string(lease_scope_to_string(lease.scope))));
    root.set("cell_id", make_sjson_string(lease.cell_id));
    root.set("layer_name", make_sjson_string(lease.layer_name));
    root.set("entity_name", make_sjson_string(lease.entity_name));
    root.set("author_id", make_sjson_string(lease.author_id));
    root.set("session_id", make_sjson_string(lease.session_id));
    root.set("holder_pid", make_sjson_u64(lease.holder_pid));
    root.set("holder_host", make_sjson_string(lease.holder_host));
    root.set("acquired_epoch_ms", make_sjson_u64(lease.acquired_epoch_ms));
    root.set("renewed_epoch_ms", make_sjson_u64(lease.renewed_epoch_ms));
    root.set("expires_epoch_ms", make_sjson_u64(lease.expires_epoch_ms));
    root.set("ttl_ms", make_sjson_u64(lease.ttl_ms));
    root.set("hold_kernel_lock", make_sjson_bool(lease.hold_kernel_lock));
    return dump_strict_json(root, indent);
}

Result<CollabLease> parse_stlease_json(std::string_view json_text) {
    StrictCollabJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) return std::unexpected(root_res.error());
    const StrictJson& root = *root_res;

    if (auto st = verify_allowed_keys(
            root,
            {"schema_version", "lease_id", "scope", "cell_id", "layer_name", "entity_name",
             "author_id", "session_id", "holder_pid", "holder_host",
             "acquired_epoch_ms", "renewed_epoch_ms", "expires_epoch_ms",
             "ttl_ms", "hold_kernel_lock"},
            ".stlease"); !st) {
        return std::unexpected(st.error());
    }

    CollabLease lease{};
    auto sv = require_exact_u32(root, "schema_version", ".stlease");
    auto lid = require_string(root, "lease_id", ".stlease");
    auto scp = require_string(root, "scope", ".stlease");
    auto cid = require_string(root, "cell_id", ".stlease");
    auto ln = require_string(root, "layer_name", ".stlease");
    auto en = require_string(root, "entity_name", ".stlease");
    auto auth = require_string(root, "author_id", ".stlease");
    auto sid = require_string(root, "session_id", ".stlease");
    auto pid = require_exact_u64(root, "holder_pid", ".stlease");
    auto host = require_string(root, "holder_host", ".stlease");
    auto acq = require_exact_u64(root, "acquired_epoch_ms", ".stlease");
    auto ren = require_exact_u64(root, "renewed_epoch_ms", ".stlease");
    auto exp = require_exact_u64(root, "expires_epoch_ms", ".stlease");
    auto ttl = require_exact_u64(root, "ttl_ms", ".stlease");
    auto hkl = require_bool(root, "hold_kernel_lock", ".stlease");

    if (!sv) return std::unexpected(sv.error());
    if (!lid) return std::unexpected(lid.error());
    if (!scp) return std::unexpected(scp.error());
    if (!cid) return std::unexpected(cid.error());
    if (!ln) return std::unexpected(ln.error());
    if (!en) return std::unexpected(en.error());
    if (!auth) return std::unexpected(auth.error());
    if (!sid) return std::unexpected(sid.error());
    if (!pid) return std::unexpected(pid.error());
    if (!host) return std::unexpected(host.error());
    if (!acq) return std::unexpected(acq.error());
    if (!ren) return std::unexpected(ren.error());
    if (!exp) return std::unexpected(exp.error());
    if (!ttl) return std::unexpected(ttl.error());
    if (!hkl) return std::unexpected(hkl.error());

    LeaseScope parsed_scope = LeaseScope::CellLayer;
    if (!parse_lease_scope(*scp, parsed_scope)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid lease scope: " + *scp));
    }

    lease.schema_version = *sv;
    lease.lease_id = std::move(*lid);
    lease.scope = parsed_scope;
    lease.cell_id = std::move(*cid);
    lease.layer_name = std::move(*ln);
    lease.entity_name = std::move(*en);
    lease.author_id = std::move(*auth);
    lease.session_id = std::move(*sid);
    lease.holder_pid = *pid;
    lease.holder_host = std::move(*host);
    lease.acquired_epoch_ms = *acq;
    lease.renewed_epoch_ms = *ren;
    lease.expires_epoch_ms = *exp;
    lease.ttl_ms = *ttl;
    lease.hold_kernel_lock = *hkl;

    if (auto vst = validate_collab_lease(lease); !vst) {
        return std::unexpected(vst.error());
    }
    return lease;
}

// ============================================================================
// Collaborative World Init & Inspect
// ============================================================================

Result<CollabWorldInfo> init_collab_world(const fs::path& world_dir,
                                          const CollabWorldInitOptions& options) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!is_safe_collab_relative_path(options.layers_subdir) ||
        options.leases_subdir.empty() ||
        options.leases_subdir.find('/') != std::string::npos ||
        options.leases_subdir.find('\\') != std::string::npos ||
        options.leases_subdir == "." || options.leases_subdir == "..") {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid CollabWorldInitOptions subdirectory names"));
    }

    if (options.create_default_layers_dir) {
        if (auto vst = verify_contained_file_path(world_dir, options.layers_subdir); !vst) {
            return std::unexpected(vst.error());
        }
    }
    if (auto vst = verify_contained_file_path(world_dir, options.leases_subdir); !vst) {
        return std::unexpected(vst.error());
    }

    std::error_code ec;
    if (options.create_default_layers_dir) {
        fs::create_directories(world_dir / options.layers_subdir, ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating layers dir: " + ec.message()));
        }
    }
    fs::create_directories(world_dir / options.leases_subdir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating leases dir: " + ec.message()));
    }

    if (auto st = upsert_world_manifest_collab_entry(world_dir, nullptr, &options); !st) {
        return std::unexpected(st.error());
    }
    return inspect_collab_world(world_dir);
}

Result<CollabWorldInfo> inspect_collab_world(const fs::path& world_dir) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }

    CollabWorldInfo info{};
    info.world_dir = world_dir;
    info.world_manifest_path = world_dir / "world.stworld";
    info.partition_manifest_path = world_dir / "world.stpartition";

    std::error_code ec;
    if (fs::is_regular_file(info.partition_manifest_path, ec) && !ec) {
        auto mres = scene::load_world_partition(info.partition_manifest_path);
        if (!mres) return std::unexpected(mres.error());
        info.world_name = mres->name;
        info.cell_ids.reserve(mres->cells.size());
        for (const scene::WorldCellDesc& c : mres->cells) {
            info.cell_ids.push_back(std::format("cell_{}_{}", c.coord.x, c.coord.z));
        }
        std::sort(info.cell_ids.begin(), info.cell_ids.end());
    }

    const fs::path layers_root = world_dir / info.layers_subdir;
    if (fs::exists(layers_root, ec) && !ec && fs::is_directory(layers_root, ec) && !ec) {
        const fs::file_status lrst = fs::symlink_status(layers_root, ec);
        if (!ec && !fs::is_symlink(lrst)) {
            for (fs::directory_iterator cit(layers_root, ec), cend; !ec && cit != cend; cit.increment(ec)) {
                std::error_code tec;
                const fs::file_status cst = fs::symlink_status(cit->path(), tec);
                if (tec || fs::is_symlink(cst) || !fs::is_directory(cst)) continue;
                const std::string cid = cit->path().filename().string();
                if (!is_valid_collab_segment(cid)) continue;

                for (fs::directory_iterator lit(cit->path(), tec), lend; !tec && lit != lend; lit.increment(tec)) {
                    const fs::path lp = lit->path();
                    if (lp.extension() != ".stlayer") continue;
                    const fs::file_status lst = fs::symlink_status(lp, tec);
                    if (tec || fs::is_symlink(lst) || !fs::is_regular_file(lst)) continue;
                    auto ldoc = load_stlayer(lp);
                    if (!ldoc) continue;
                    CollabLayerSummary sum{};
                    sum.cell_id = ldoc->cell_id;
                    sum.layer_name = ldoc->layer_name;
                    sum.layer_path = layer_rel_path_for(ldoc->cell_id, ldoc->layer_name);
                    sum.layer_priority = ldoc->layer_priority;
                    sum.active = ldoc->active;
                    sum.revision = ldoc->revision;
                    sum.author_id = ldoc->author_id;
                    sum.updated_epoch_ms = ldoc->updated_epoch_ms;
                    sum.entity_count = static_cast<uint32_t>(ldoc->scene.entities.size());
                    sum.removed_entity_count = static_cast<uint32_t>(ldoc->removed_entities.size());
                    info.layers.push_back(std::move(sum));
                }
            }
        }
    }

    std::sort(info.layers.begin(), info.layers.end(),
              [](const CollabLayerSummary& a, const CollabLayerSummary& b) {
                  return std::tie(a.cell_id, a.layer_priority, a.layer_name) <
                         std::tie(b.cell_id, b.layer_priority, b.layer_name);
              });
    return info;
}

// ============================================================================
// Fine-Grained Kernel-Backed Lock Leases (CellLayer & Entity Scopes)
// ============================================================================

Result<CollabLease> acquire_lease(const fs::path& world_dir,
                                  const AcquireLeaseRequest& request,
                                  LeaseConflictInfo* out_conflict) {
    if (out_conflict) *out_conflict = LeaseConflictInfo{};
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!is_valid_collab_segment(request.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid cell_id for lease"));
    }
    if (!is_valid_collab_segment(request.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid author_id for lease"));
    }
    if (!request.session_id.empty() && !is_valid_collab_segment(request.session_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid session_id for lease"));
    }
    if (request.scope == LeaseScope::CellLayer) {
        if (!is_valid_collab_segment(request.layer_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "CellLayer lease requires valid layer_name"));
        }
        if (!request.entity_name.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "CellLayer lease must not specify entity_name"));
        }
    } else {
        if (!is_valid_collab_segment(request.entity_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Entity lease requires valid entity_name"));
        }
        if (!request.layer_name.empty() && !is_valid_collab_segment(request.layer_name)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid layer_name for Entity lease"));
        }
    }
    if (request.ttl_ms < kMinLeaseTtlMs || request.ttl_ms > kMaxLeaseTtlMs) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Lease ttl_ms must be in [100, 86400000]"));
    }

    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, request.cell_id); !vst) {
        return std::unexpected(vst.error());
    }
    const fs::path leases_dir = world_dir / ".stratum_leases";
    std::error_code ec;
    fs::create_directories(leases_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating .stratum_leases dir: " + ec.message()));
    }

    // Per-cell short coordination lock ONLY during atomic overlap check + lease file acquisition!
    // Distinct cells NEVER block each other, and this lock is released immediately on return.
    scene::SceneLockOptions coord_opts{};
    coord_opts.timeout_ms = 5000u;
    auto cell_coord_lock = scene::SceneFileLock::acquire(
        cell_lease_coord_lock_path(world_dir, request.cell_id), coord_opts);
    if (!cell_coord_lock) {
        return std::unexpected(cell_coord_lock.error());
    }

    auto existing_res = scan_lease_files_locked(world_dir, request.cell_id);
    if (!existing_res) return std::unexpected(existing_res.error());

    const uint64_t now_ms = collab_now_epoch_ms();
    CollabLease probe_new{};
    probe_new.scope = request.scope;
    probe_new.cell_id = request.cell_id;
    probe_new.layer_name = request.layer_name;
    probe_new.entity_name = request.entity_name;

    std::optional<CollabLease> reentrant_lease;
    for (const auto& [lpath, ex] : *existing_res) {
        if (!leases_overlap(ex, probe_new)) continue;
        if (!ex.is_active) {
            // Reclaim genuinely expired dead-owner lease file cleanly
            inproc_lease_registry().remove_by_file_key(canonical_path_key(lpath));
            std::error_code rm_ec;
            fs::remove(lpath, rm_ec);
            continue;
        }
        const bool same_owner = (ex.author_id == request.author_id) &&
                                !request.session_id.empty() &&
                                (ex.session_id == request.session_id) &&
                                is_same_exact_lease_target(ex, request);
        if (same_owner) {
            reentrant_lease = ex;
            continue;
        }
        const std::string reason = (ex.scope != request.scope)
            ? std::format("Overlapping {} lease held by '{}' ({})",
                          lease_scope_to_string(ex.scope), ex.author_id, ex.lease_id)
            : std::format("Lease already held by '{}' ({})", ex.author_id, ex.lease_id);
        if (out_conflict) {
            *out_conflict = make_lease_conflict(ex, reason);
        }
        return std::unexpected(make_error(ErrorCode::Conflict, reason));
    }

    const std::string rel_lease_file = ".stratum_leases/" +
        lease_filename_for(request.scope, request.cell_id, request.layer_name, request.entity_name);
    if (auto vst = verify_contained_file_path(world_dir, rel_lease_file); !vst) {
        return std::unexpected(vst.error());
    }
    const fs::path lease_path = world_dir / fs::path(rel_lease_file);

    CollabLease lease{};
    lease.schema_version = kCollabLeaseSchemaVersion;
    lease.lease_id = reentrant_lease ? reentrant_lease->lease_id
                                     : generate_lease_id(request.cell_id, request.author_id);
    lease.scope = request.scope;
    lease.cell_id = request.cell_id;
    lease.layer_name = request.layer_name;
    lease.entity_name = request.entity_name;
    lease.author_id = request.author_id;
    lease.session_id = request.session_id;
    lease.holder_pid = core::os_pid();
    lease.holder_host = core::os_hostname();
    lease.acquired_epoch_ms = reentrant_lease ? reentrant_lease->acquired_epoch_ms : now_ms;
    lease.renewed_epoch_ms = now_ms;
    lease.ttl_ms = request.ttl_ms;
    lease.expires_epoch_ms = now_ms + request.ttl_ms;
    lease.hold_kernel_lock = request.hold_kernel_lock;
    lease.is_expired = false;
    lease.owner_alive = true;
    lease.is_active = true;

    const std::string payload = serialize_stlease_json(lease, 2) + "\n";

    if (reentrant_lease && inproc_lease_registry().has_file_key(canonical_path_key(lease_path))) {
        if (!inproc_lease_registry().rewrite_held_fd(lease.lease_id, payload)) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed renewing held lease payload"));
        }
        inproc_lease_registry().update_lease_metadata(lease.lease_id, lease);
        return lease;
    }

    bool busy_conflict = false;
    auto handle_res = open_and_lock_lease_file(
        world_dir, lease_path, lease, payload, request.hold_kernel_lock, busy_conflict);
    if (!handle_res) {
        if (busy_conflict) {
            if (auto bytes = read_lease_file_shared(lease_path, 65536u)) {
                if (auto holder = parse_stlease_json(*bytes)) {
                    if (out_conflict) {
                        *out_conflict = make_lease_conflict(
                            *holder,
                            std::format("Kernel-locked lease held by '{}' ({})",
                                        holder->author_id, holder->lease_id));
                    }
                }
            }
        }
        return std::unexpected(handle_res.error());
    }

    if (request.hold_kernel_lock) {
        inproc_lease_registry().insert_or_replace(std::move(*handle_res));
    }
    return lease;
}

Result<CollabLease> renew_lease(const fs::path& world_dir, const RenewLeaseRequest& request) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!is_valid_collab_segment(request.lease_id) || !is_valid_collab_segment(request.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease_id or author_id for renew_lease"));
    }
    if (request.ttl_ms < kMinLeaseTtlMs || request.ttl_ms > kMaxLeaseTtlMs) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Lease ttl_ms out of range [100, 86400000]"));
    }
    if (!request.cell_id.empty() && !is_valid_collab_segment(request.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid cell_id hint for renew_lease"));
    }

    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, request.cell_id); !vst) {
        return std::unexpected(vst.error());
    }

    std::string target_cell = request.cell_id;
    if (target_cell.empty()) {
        auto all_res = scan_lease_files_locked(world_dir, {});
        if (!all_res) return std::unexpected(all_res.error());
        for (const auto& [_, l] : *all_res) {
            if (l.lease_id == request.lease_id) {
                target_cell = l.cell_id;
                break;
            }
        }
        if (target_cell.empty()) {
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Lease not found: " + request.lease_id));
        }
    }

    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, target_cell); !vst) {
        return std::unexpected(vst.error());
    }

    scene::SceneLockOptions coord_opts{};
    coord_opts.timeout_ms = 5000u;
    auto cell_coord_lock = scene::SceneFileLock::acquire(
        cell_lease_coord_lock_path(world_dir, target_cell), coord_opts);
    if (!cell_coord_lock) {
        return std::unexpected(cell_coord_lock.error());
    }

    auto existing_res = scan_lease_files_locked(world_dir, target_cell);
    if (!existing_res) return std::unexpected(existing_res.error());

    for (auto& [lpath, l] : *existing_res) {
        if (l.lease_id != request.lease_id) continue;
        if (l.author_id != request.author_id) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Cannot renew lease '{}' owned by '{}'", request.lease_id, l.author_id)));
        }
        if (!l.is_active) {
            return std::unexpected(make_error(ErrorCode::Conflict,
                                              "Lease '" + request.lease_id + "' has expired and is no longer active"));
        }
        const bool inproc_held = inproc_lease_registry().has_file_key(canonical_path_key(lpath));
        if (l.hold_kernel_lock && !inproc_held) {
            // Never replace the inode of a kernel-locked lease held by another process (would orphan its flock!)
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                "Cannot renew kernel-locked lease '" + request.lease_id +
                    "' from a different process; owner process must renew its own lease"));
        }
        const uint64_t now_ms = collab_now_epoch_ms();
        l.renewed_epoch_ms = now_ms;
        l.ttl_ms = request.ttl_ms;
        l.expires_epoch_ms = now_ms + request.ttl_ms;
        l.is_expired = false;
        l.is_active = true;

        const std::string payload = serialize_stlease_json(l, 2) + "\n";
        if (inproc_held) {
            if (!inproc_lease_registry().rewrite_held_fd(l.lease_id, payload)) {
                return std::unexpected(make_error(ErrorCode::IoError, "Failed rewriting held lease file"));
            }
            inproc_lease_registry().update_lease_metadata(l.lease_id, l);
        } else {
            if (auto wst = core::os_write_file_atomic_durable(lpath, payload, "stlease"); !wst) {
                return std::unexpected(wst.error());
            }
        }
        return l;
    }

    return std::unexpected(make_error(ErrorCode::NotFound, "Lease not found: " + request.lease_id));
}

Status release_lease(const fs::path& world_dir, const ReleaseLeaseRequest& request) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return st;
    }
    if (!is_valid_collab_segment(request.lease_id) || !is_valid_collab_segment(request.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease_id or author_id for release_lease"));
    }
    if (!request.cell_id.empty() && !is_valid_collab_segment(request.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid cell_id hint for release_lease"));
    }
    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, request.cell_id); !vst) {
        return vst;
    }

    const bool had_cell_hint = !request.cell_id.empty();
    std::string target_cell = request.cell_id;
    if (target_cell.empty()) {
        auto all_res = scan_lease_files_locked(world_dir, {});
        if (!all_res) return std::unexpected(all_res.error());
        for (const auto& [_, l] : *all_res) {
            if (l.lease_id == request.lease_id) {
                target_cell = l.cell_id;
                break;
            }
        }
        if (target_cell.empty()) {
            // Only clean up an orphaned in-process handle if this caller is its verified owner
            inproc_lease_registry().remove_by_lease_id_if_owner(request.lease_id, request.author_id);
            return std::unexpected(make_error(ErrorCode::NotFound, "Lease not found: " + request.lease_id));
        }
    }

    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, target_cell); !vst) {
        return vst;
    }

    scene::SceneLockOptions coord_opts{};
    coord_opts.timeout_ms = 5000u;
    auto cell_coord_lock = scene::SceneFileLock::acquire(
        cell_lease_coord_lock_path(world_dir, target_cell), coord_opts);
    if (!cell_coord_lock) {
        return std::unexpected(cell_coord_lock.error());
    }

    auto existing_res = scan_lease_files_locked(world_dir, target_cell);
    if (!existing_res) return std::unexpected(existing_res.error());

    for (const auto& [lpath, l] : *existing_res) {
        if (l.lease_id != request.lease_id) continue;
        if (l.author_id != request.author_id) {
            return std::unexpected(make_error(
                ErrorCode::Conflict,
                std::format("Cannot release lease '{}' owned by '{}'", request.lease_id, l.author_id)));
        }
        // On POSIX unlink before closing held fd; on Windows close held fd then remove (all while holding cell_coord_lock!).
#if defined(_WIN32)
        inproc_lease_registry().remove_by_lease_id_if_owner(request.lease_id, request.author_id);
        std::error_code rm_ec;
        fs::remove(lpath, rm_ec);
#else
        std::error_code rm_ec;
        fs::remove(lpath, rm_ec);
        inproc_lease_registry().remove_by_lease_id_if_owner(request.lease_id, request.author_id);
#endif
        return {};
    }

    // Never evict an active handle in another cell when a caller passed a wrong cell_id hint!
    if (!had_cell_hint) {
        inproc_lease_registry().remove_by_lease_id_if_owner(request.lease_id, request.author_id);
    }
    return std::unexpected(make_error(ErrorCode::NotFound, "Lease not found: " + request.lease_id));
}

Result<std::vector<CollabLease>> list_leases(const fs::path& world_dir,
                                             const ListLeasesFilter& filter) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!filter.cell_id.empty() && !is_valid_collab_segment(filter.cell_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid cell_id filter"));
    }
    if (!filter.layer_name.empty() && !is_valid_collab_segment(filter.layer_name)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid layer_name filter"));
    }
    if (!filter.author_id.empty() && !is_valid_collab_segment(filter.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid author_id filter"));
    }
    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, filter.cell_id); !vst) {
        return std::unexpected(vst.error());
    }

    // Serialize cell-filtered scans with cell_coord_lock when .stratum_leases exists so readers never see truncated writes
    std::optional<scene::SceneFileLock> cell_coord_lock;
    std::error_code lec;
    if (!filter.cell_id.empty() && fs::is_directory(world_dir / ".stratum_leases", lec) && !lec) {
        scene::SceneLockOptions coord_opts{};
        coord_opts.timeout_ms = 5000u;
        auto lk = scene::SceneFileLock::acquire(
            cell_lease_coord_lock_path(world_dir, filter.cell_id), coord_opts);
        if (!lk) return std::unexpected(lk.error());
        cell_coord_lock = std::move(*lk);
    }

    auto scanned = scan_lease_files_locked(world_dir, filter.cell_id);
    if (!scanned) return std::unexpected(scanned.error());

    std::vector<CollabLease> out;
    out.reserve(scanned->size());
    for (auto& [_, l] : *scanned) {
        if (!filter.layer_name.empty() && l.layer_name != filter.layer_name) continue;
        if (!filter.author_id.empty() && l.author_id != filter.author_id) continue;
        if (filter.active_only && !l.is_active) continue;
        out.push_back(std::move(l));
    }
    return out;
}

void release_all_inproc_lease_handles(const fs::path& world_dir) noexcept {
    const std::string key = world_dir.empty() ? std::string{} : canonical_path_key(world_dir);
    inproc_lease_registry().release_all(key);
}

// ============================================================================
// Multi-Author Concurrent Layer Commit, 3-Way Merge & Dry-Run Check
// ============================================================================

namespace {

std::unordered_set<std::string> compute_touched_entities_delta(
    const CollabLayerDocument* existing_layer,
    const scene::SceneDocument& target_scene,
    const std::vector<std::string>& target_removed,
    const std::vector<std::string>& request_removed) {
    std::unordered_set<std::string> touched;
    std::unordered_set<std::string_view> target_names;
    target_names.reserve(target_scene.entities.size());

    // Added or modified entities relative to existing_layer
    for (const scene::SceneEntity& e : target_scene.entities) {
        target_names.insert(e.name);
        const scene::SceneEntity* prev = existing_layer
            ? find_entity_by_name(existing_layer->scene, e.name)
            : nullptr;
        if (prev == nullptr || *prev != e) {
            touched.insert(e.name);
        }
    }
    // Deleted / omitted entities that existed in existing_layer but are absent from target_scene!
    if (existing_layer != nullptr) {
        for (const scene::SceneEntity& prev_e : existing_layer->scene.entities) {
            if (!target_names.contains(prev_e.name)) {
                touched.insert(prev_e.name);
            }
        }
    }
    for (const std::string& rem : request_removed) {
        touched.insert(rem);
    }
    if (existing_layer != nullptr) {
        std::unordered_set<std::string_view> prev_rem(
            existing_layer->removed_entities.begin(), existing_layer->removed_entities.end());
        for (const std::string& rem : target_removed) {
            if (!prev_rem.contains(rem)) touched.insert(rem);
        }
    } else {
        for (const std::string& rem : target_removed) {
            touched.insert(rem);
        }
    }
    return touched;
}

Status check_commit_leases_against_cell(const fs::path& world_dir,
                                        const CommitLayerRequest& request,
                                        const std::unordered_set<std::string>* touched_entities,
                                        LeaseConflictInfo* out_conflict) {
    if (auto vst = verify_leases_dir_and_coord_safe(world_dir, request.cell_id); !vst) {
        return vst;
    }

    // Strictly acyclic lock order: caller holds layer_lock, we acquire short cell_coord_lock here
    // (lease operations acquire ONLY cell_coord_lock and never layer_lock), eliminating TOCTOU
    // against concurrent lease writes/truncations across OS processes!
    std::optional<scene::SceneFileLock> cell_coord_lock;
    std::error_code lec;
    if (fs::is_directory(world_dir / ".stratum_leases", lec) && !lec) {
        scene::SceneLockOptions coord_opts{};
        coord_opts.timeout_ms = 5000u;
        auto lk = scene::SceneFileLock::acquire(
            cell_lease_coord_lock_path(world_dir, request.cell_id), coord_opts);
        if (!lk) return std::unexpected(lk.error());
        cell_coord_lock = std::move(*lk);
    }

    auto scanned = scan_lease_files_locked(world_dir, request.cell_id);
    if (!scanned) return std::unexpected(scanned.error());

    bool explicit_lease_verified = request.lease_id.empty();

    for (const auto& [_, l] : *scanned) {
        if (!l.is_active) continue;
        if (!request.lease_id.empty() && l.lease_id == request.lease_id) {
            if (l.author_id != request.author_id) {
                if (out_conflict) {
                    *out_conflict = make_lease_conflict(
                        l, std::format("Lease '{}' is held by '{}', not '{}'",
                                       l.lease_id, l.author_id, request.author_id));
                }
                return std::unexpected(make_error(ErrorCode::Conflict, "Lease belongs to another author"));
            }
            if (!l.session_id.empty() && !request.session_id.empty() && l.session_id != request.session_id) {
                if (out_conflict) {
                    *out_conflict = make_lease_conflict(
                        l, std::format("Lease '{}' belongs to session '{}', not '{}'",
                                       l.lease_id, l.session_id, request.session_id));
                }
                return std::unexpected(make_error(ErrorCode::Conflict, "Lease belongs to another session"));
            }
            if (l.scope == LeaseScope::CellLayer && l.layer_name != request.layer_name) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Supplied lease_id does not cover layer '" + request.layer_name + "'"));
            }
            if (l.scope == LeaseScope::Entity && !l.layer_name.empty() && l.layer_name != request.layer_name) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Supplied entity lease_id does not cover layer '" + request.layer_name + "'"));
            }
            explicit_lease_verified = true;
            continue;
        }

        // Enforce (author_id, session_id) exclusivity: another author OR another session of the same author
        // cannot bypass an active exclusive lease without presenting its matching lease_id/session_id!
        const bool same_owner_session = (l.author_id == request.author_id) &&
                                        (l.session_id == request.session_id);
        if (same_owner_session) continue;

        if (l.scope == LeaseScope::CellLayer && l.layer_name == request.layer_name) {
            const std::string msg = std::format(
                "Layer '{}/{}' is leased by '{}' (session='{}', lease='{}')",
                request.cell_id, request.layer_name, l.author_id, l.session_id, l.lease_id);
            if (out_conflict) *out_conflict = make_lease_conflict(l, msg);
            return std::unexpected(make_error(ErrorCode::Conflict, msg));
        }
        if (touched_entities != nullptr &&
            l.scope == LeaseScope::Entity &&
            (l.layer_name.empty() || l.layer_name == request.layer_name) &&
            touched_entities->contains(l.entity_name)) {
            const std::string msg = std::format(
                "Entity '{}' in '{}/{}' is leased by '{}' (session='{}', lease='{}')",
                l.entity_name, request.cell_id, request.layer_name, l.author_id, l.session_id, l.lease_id);
            if (out_conflict) *out_conflict = make_lease_conflict(l, msg);
            return std::unexpected(make_error(ErrorCode::Conflict, msg));
        }
    }

    if (!explicit_lease_verified) {
        return std::unexpected(make_error(ErrorCode::Conflict,
                                          "Supplied lease_id '" + request.lease_id + "' is not active for cell '" +
                                              request.cell_id + "'"));
    }
    return {};
}

struct PreparedLayerMerge {
    scene::SceneDocument final_scene{};
    std::vector<std::string> final_removed;
    std::vector<EntityProvenance> provenance;
    std::vector<CollabFieldConflict> unresolved_conflicts;
    uint32_t resolved_conflict_count = 0u;
    bool merged = false;
    std::string final_revision;
};

Result<PreparedLayerMerge> run_layer_merge_and_resolve(
    const fs::path& world_dir,
    const CommitLayerRequest& request,
    const CollabLayerDocument* disk_layer,
    uint64_t now_ms,
    int32_t effective_priority,
    const std::string& base_cell_rel) {
    PreparedLayerMerge out{};

    scene::SceneDocument local_doc = request.scene;
    if (local_doc.name.empty() || local_doc.name == "Untitled") {
        local_doc.name = std::format("{}_{}", request.cell_id, request.layer_name);
    }
    scene::ensure_scene_entity_ids(local_doc);
    if (auto vst = scene::validate_scene(local_doc); !vst) {
        return std::unexpected(vst.error());
    }

    // Fast path: no disk conflict (new layer, exact revision match, or ForceReplace)
    const bool need_3way = (disk_layer != nullptr) &&
        (request.policy == CollabCommitPolicy::Merge3Way) &&
        ((request.condition.precondition == scene::SceneWritePrecondition::MustBeAbsent) ||
         (request.condition.precondition == scene::SceneWritePrecondition::ExpectedRevision &&
          disk_layer->revision != request.condition.expected_revision));

    scene::SceneDocument base_doc{};
    std::unordered_map<std::string, ConflictResolutionChoice> resolved_choice_map;

    if (!need_3way) {
        if (request.base_scene.has_value()) {
            base_doc = *request.base_scene;
        } else if (disk_layer != nullptr && request.condition.precondition == scene::SceneWritePrecondition::ExpectedRevision &&
                   disk_layer->revision == request.condition.expected_revision) {
            base_doc = disk_layer->scene;
        }
        out.final_scene = std::move(local_doc);
        out.final_removed = request.removed_entities;
        std::sort(out.final_removed.begin(), out.final_removed.end());
        out.final_removed.erase(std::unique(out.final_removed.begin(), out.final_removed.end()),
                                out.final_removed.end());
        out.merged = false;
    } else {
        out.merged = true;
        if (request.base_scene.has_value()) {
            base_doc = *request.base_scene;
        } else if (request.condition.precondition == scene::SceneWritePrecondition::ExpectedRevision &&
                   !request.condition.expected_revision.empty()) {
            auto hist = load_archived_layer_revision(
                world_dir, request.cell_id, request.layer_name, request.condition.expected_revision);
            if (!hist) {
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    "Unable to load base revision '" + request.condition.expected_revision +
                        "' for 3-way merge: " + hist.error().message));
            }
            base_doc = std::move(hist->scene);
        }
        scene::ensure_scene_entity_ids(base_doc);

        scene::SceneMergeResult mr = scene::merge_scene_documents(base_doc, local_doc, disk_layer->scene);
        out.final_scene = std::move(mr.merged_doc);

        // Union removed_entities cleanly from local + remote (excluding entities re-added in final_scene)
        std::set<std::string> rem_set(request.removed_entities.begin(), request.removed_entities.end());
        for (const std::string& rr : disk_layer->removed_entities) rem_set.insert(rr);
        for (const scene::SceneEntity& fe : out.final_scene.entities) rem_set.erase(fe.name);
        out.final_removed.assign(rem_set.begin(), rem_set.end());

        // Map explicit caller resolutions by (entity_name, field_path)
        std::unordered_map<std::string, const CollabConflictResolution*> res_lookup;
        for (const CollabConflictResolution& r : request.resolutions) {
            res_lookup.insert_or_assign(r.entity_name + "|" + r.field_path, &r);
        }

        for (const scene::SceneMergeConflict& sc : mr.conflicts) {
            const std::string key = sc.entity_name + "|" + sc.field;
            auto rit = res_lookup.find(key);
            if (rit == res_lookup.end()) {
                // Also support wildcard entity resolution (field_path == "*" or empty)
                rit = res_lookup.find(sc.entity_name + "|*");
            }
            if (rit != res_lookup.end()) {
                const CollabConflictResolution& chosen = *(rit->second);
                Status ast{};
                if (chosen.choice == ConflictResolutionChoice::AcceptLocal) {
                    ast = apply_source_choice_to_merged(out.final_scene, local_doc, sc.entity_name, sc.field);
                } else if (chosen.choice == ConflictResolutionChoice::AcceptRemote) {
                    ast = apply_source_choice_to_merged(out.final_scene, disk_layer->scene, sc.entity_name, sc.field);
                } else {
                    CollabConflictResolution specific = chosen;
                    specific.entity_name = sc.entity_name;
                    specific.field_path = sc.field;
                    ast = apply_manual_override_value(out.final_scene, specific);
                }
                if (!ast) return std::unexpected(ast.error());
                resolved_choice_map.insert_or_assign(key, chosen.choice);
                ++out.resolved_conflict_count;
            } else {
                CollabFieldConflict cf{};
                cf.entity_name = sc.entity_name;
                cf.field_path = sc.field;
                cf.base_value = sc.base_value;
                cf.local_author = request.author_id;
                cf.local_value = sc.local_value;
                cf.remote_author = lookup_remote_author(*disk_layer, sc.entity_name, sc.field);
                cf.remote_value = sc.remote_value;
                out.unresolved_conflicts.push_back(std::move(cf));
            }
        }
    }

    scene::ensure_scene_entity_ids(out.final_scene);
    if (auto vst = scene::validate_scene(out.final_scene); !vst) {
        return std::unexpected(vst.error());
    }

    CollabLayerDocument rev_probe{};
    rev_probe.schema_version = kCollabLayerSchemaVersion;
    rev_probe.cell_id = request.cell_id;
    rev_probe.layer_name = request.layer_name;
    rev_probe.layer_priority = effective_priority;
    rev_probe.active = request.active;
    rev_probe.override_settings = request.override_settings;
    rev_probe.base_cell_path = base_cell_rel;
    rev_probe.removed_entities = out.final_removed;
    rev_probe.scene = out.final_scene;
    out.final_revision = compute_collab_layer_revision(rev_probe);

    // For provenance attribution, use `local_doc` (pre-merge local edits) against `base_doc` + `disk_layer`
    out.provenance = build_merged_provenance(
        base_doc,
        request.scene,
        disk_layer,
        out.final_scene,
        request.cell_id,
        request.layer_name,
        request.author_id,
        out.final_revision,
        now_ms,
        resolved_choice_map);

    return out;
}

} // namespace

Result<CommitLayerResult> commit_layer(const fs::path& world_dir,
                                       const CommitLayerRequest& request,
                                       CommitConflictInfo* out_conflict) {
    if (out_conflict) *out_conflict = CommitConflictInfo{};
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!is_valid_collab_segment(request.cell_id) ||
        !is_valid_collab_segment(request.layer_name) ||
        !is_valid_collab_segment(request.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid cell_id, layer_name, or author_id in commit_layer"));
    }
    if (!request.session_id.empty() && !is_valid_collab_segment(request.session_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid session_id in commit_layer"));
    }
    if (!request.lease_id.empty() && !is_valid_collab_segment(request.lease_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid lease_id in commit_layer"));
    }
    if (request.has_explicit_priority &&
        (request.layer_priority < kMinLayerPriority || request.layer_priority > kMaxLayerPriority)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Out-of-range layer_priority"));
    }

    auto cell_base = resolve_cell_base_scene(world_dir, request.cell_id);
    if (!cell_base) return std::unexpected(cell_base.error());
    const std::string base_cell_rel = cell_base->first;

    const std::string rel_layer = layer_rel_path_for(request.cell_id, request.layer_name);
    if (auto vst = verify_contained_file_path(world_dir, rel_layer); !vst) {
        return std::unexpected(vst.error());
    }
    if (auto vst_lk = verify_contained_file_path(world_dir, rel_layer + ".lock"); !vst_lk) {
        return std::unexpected(vst_lk.error());
    }
    const fs::path abs_layer = world_dir / fs::path(rel_layer);

    // Fine-grained per-(cell_id, layer_name) advisory kernel lock ONLY!
    // Distinct cells or distinct layers within the same cell commit in parallel with 0 contention.
    scene::SceneLockOptions lopts{};
    lopts.timeout_ms = 5000u;
    auto layer_lock = scene::SceneFileLock::acquire(abs_layer, lopts);
    if (!layer_lock) {
        return std::unexpected(layer_lock.error());
    }

    std::optional<CollabLayerDocument> disk_layer;
    std::error_code ec;
    if (fs::exists(abs_layer, ec) && !ec) {
        auto loaded = load_stlayer(abs_layer);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        disk_layer = std::move(*loaded);
    }

    // Pre-check CellLayer leases & explicit lease_id ownership under cell_coord_lock before merge
    {
        LeaseConflictInfo lcf{};
        auto lst = check_commit_leases_against_cell(world_dir, request, nullptr, &lcf);
        if (!lst) {
            if (lst.error().code == ErrorCode::Conflict && out_conflict) {
                out_conflict->is_lease_conflict = true;
                out_conflict->lease_conflict = std::move(lcf);
            }
            return std::unexpected(lst.error());
        }
    }

    // Evaluate optimistic precondition (MustBeAbsent / ExpectedRevision / ForceReplace)
    if (request.policy != CollabCommitPolicy::ForceReplace) {
        if (request.condition.precondition == scene::SceneWritePrecondition::MustBeAbsent) {
            if (disk_layer.has_value() && request.policy == CollabCommitPolicy::FailOnConflict) {
                if (out_conflict) {
                    out_conflict->is_revision_conflict = true;
                    out_conflict->revision_conflict.expected_revision = "<absent>";
                    out_conflict->revision_conflict.actual_revision = disk_layer->revision;
                    out_conflict->revision_conflict.target_already_exists = true;
                }
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("Layer '{}/{}' already exists at revision {} (MustBeAbsent)",
                                request.cell_id, request.layer_name, disk_layer->revision)));
            }
        } else if (request.condition.precondition == scene::SceneWritePrecondition::ExpectedRevision) {
            if (!is_valid_sha256_revision_token(request.condition.expected_revision)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "ExpectedRevision requires canonical 'sha256:<64-hex>' token"));
            }
            if (!disk_layer.has_value()) {
                if (out_conflict) {
                    out_conflict->is_revision_conflict = true;
                    out_conflict->revision_conflict.expected_revision = request.condition.expected_revision;
                    out_conflict->revision_conflict.actual_revision.clear();
                    out_conflict->revision_conflict.target_already_exists = false;
                }
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("Layer '{}/{}' missing on disk (expected revision {})",
                                request.cell_id, request.layer_name, request.condition.expected_revision)));
            }
            if (disk_layer->revision != request.condition.expected_revision &&
                request.policy == CollabCommitPolicy::FailOnConflict) {
                if (out_conflict) {
                    out_conflict->is_revision_conflict = true;
                    out_conflict->revision_conflict.expected_revision = request.condition.expected_revision;
                    out_conflict->revision_conflict.actual_revision = disk_layer->revision;
                    out_conflict->revision_conflict.target_already_exists = true;
                }
                return std::unexpected(make_error(
                    ErrorCode::Conflict,
                    std::format("Layer '{}/{}' revision mismatch: expected {}, actual {}",
                                request.cell_id, request.layer_name,
                                request.condition.expected_revision, disk_layer->revision)));
            }
        }
    }

    const int32_t eff_priority = request.has_explicit_priority
        ? request.layer_priority
        : (disk_layer ? disk_layer->layer_priority : default_collab_layer_priority(request.layer_name));
    const uint64_t now_ms = collab_now_epoch_ms();

    auto merged_res = run_layer_merge_and_resolve(
        world_dir, request, disk_layer ? &(*disk_layer) : nullptr,
        now_ms, eff_priority, base_cell_rel);
    if (!merged_res) {
        return std::unexpected(merged_res.error());
    }

    if (!merged_res->unresolved_conflicts.empty()) {
        if (out_conflict) {
            out_conflict->is_merge_conflict = true;
            out_conflict->revision_conflict.expected_revision =
                (request.condition.precondition == scene::SceneWritePrecondition::MustBeAbsent)
                    ? "<absent>"
                    : request.condition.expected_revision;
            out_conflict->revision_conflict.actual_revision = disk_layer ? disk_layer->revision : "";
            out_conflict->revision_conflict.target_already_exists = disk_layer.has_value();
            out_conflict->field_conflicts = merged_res->unresolved_conflicts;
        }
        return std::unexpected(make_error(
            ErrorCode::Conflict,
            std::format("3-way merge conflict on '{}/{}' ({} unresolved field conflict(s))",
                        request.cell_id, request.layer_name, merged_res->unresolved_conflicts.size())));
    }

    // Authoritative post-merge lease check against the exact symmetric entity delta
    // (added, modified, OR deleted/omitted entities + removed_entities) under cell_coord_lock!
    {
        const std::unordered_set<std::string> final_touched = compute_touched_entities_delta(
            disk_layer ? &(*disk_layer) : nullptr,
            merged_res->final_scene,
            merged_res->final_removed,
            request.removed_entities);
        LeaseConflictInfo lcf{};
        auto lst = check_commit_leases_against_cell(world_dir, request, &final_touched, &lcf);
        if (!lst) {
            if (lst.error().code == ErrorCode::Conflict && out_conflict) {
                out_conflict->is_lease_conflict = true;
                out_conflict->lease_conflict = std::move(lcf);
            }
            return std::unexpected(lst.error());
        }
    }

    CollabLayerDocument next_layer{};
    next_layer.schema_version = kCollabLayerSchemaVersion;
    next_layer.cell_id = request.cell_id;
    next_layer.layer_name = request.layer_name;
    next_layer.layer_priority = eff_priority;
    next_layer.active = request.active;
    next_layer.override_settings = request.override_settings;
    next_layer.base_cell_path = base_cell_rel;
    next_layer.author_id = request.author_id;
    next_layer.session_id = request.session_id;
    next_layer.updated_epoch_ms = now_ms;
    next_layer.revision = merged_res->final_revision;
    next_layer.removed_entities = std::move(merged_res->final_removed);
    next_layer.scene = std::move(merged_res->final_scene);
    next_layer.provenance = std::move(merged_res->provenance);

    if (auto sst = save_stlayer_atomic(abs_layer, next_layer); !sst) {
        return std::unexpected(sst.error());
    }
    if (auto hst = archive_layer_revision(world_dir, next_layer); !hst) {
        return std::unexpected(hst.error());
    }

    // Release per-layer lock BEFORE short manifest index upsert so lock ordering is strictly acyclic.
    layer_lock->unlock();

    CollabLayerSummary summary{};
    summary.cell_id = next_layer.cell_id;
    summary.layer_name = next_layer.layer_name;
    summary.layer_path = rel_layer;
    summary.layer_priority = next_layer.layer_priority;
    summary.active = next_layer.active;
    summary.revision = next_layer.revision;
    summary.author_id = next_layer.author_id;
    summary.updated_epoch_ms = next_layer.updated_epoch_ms;
    summary.entity_count = static_cast<uint32_t>(next_layer.scene.entities.size());
    summary.removed_entity_count = static_cast<uint32_t>(next_layer.removed_entities.size());
    if (auto mst = upsert_world_manifest_collab_entry(world_dir, &summary, nullptr); !mst) {
        return std::unexpected(mst.error());
    }

    CommitLayerResult result{};
    result.previous_revision = disk_layer ? disk_layer->revision : std::string{};
    result.layer = std::move(next_layer);
    result.layer_abs_path = abs_layer;
    result.layer_rel_path = rel_layer;
    result.merged = merged_res->merged;
    result.resolved_conflict_count = merged_res->resolved_conflict_count;
    return result;
}

Result<LayerMergeCheckResult> check_layer_merge(const fs::path& world_dir,
                                                const CommitLayerRequest& request) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    if (!is_valid_collab_segment(request.cell_id) ||
        !is_valid_collab_segment(request.layer_name) ||
        !is_valid_collab_segment(request.author_id)) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Invalid cell_id, layer_name, or author_id for check_layer_merge"));
    }

    auto cell_base = resolve_cell_base_scene(world_dir, request.cell_id);
    if (!cell_base) return std::unexpected(cell_base.error());

    const std::string rel_layer = layer_rel_path_for(request.cell_id, request.layer_name);
    if (auto vst = verify_contained_file_path(world_dir, rel_layer); !vst) {
        return std::unexpected(vst.error());
    }
    const fs::path abs_layer = world_dir / fs::path(rel_layer);

    std::optional<CollabLayerDocument> disk_layer;
    std::error_code ec;
    if (fs::exists(abs_layer, ec) && !ec) {
        auto loaded = load_stlayer(abs_layer);
        if (!loaded) return std::unexpected(loaded.error());
        disk_layer = std::move(*loaded);
    }

    CommitLayerRequest dry = request;
    dry.policy = CollabCommitPolicy::Merge3Way;
    const int32_t eff_priority = dry.has_explicit_priority
        ? dry.layer_priority
        : (disk_layer ? disk_layer->layer_priority : default_collab_layer_priority(dry.layer_name));

    auto merged_res = run_layer_merge_and_resolve(
        world_dir, dry, disk_layer ? &(*disk_layer) : nullptr,
        collab_now_epoch_ms(), eff_priority, cell_base->first);
    if (!merged_res) return std::unexpected(merged_res.error());

    LayerMergeCheckResult out{};
    out.clean = merged_res->unresolved_conflicts.empty();
    out.remote_exists = disk_layer.has_value();
    out.base_revision = (dry.condition.precondition == scene::SceneWritePrecondition::ExpectedRevision)
        ? dry.condition.expected_revision
        : std::string{};
    out.remote_revision = disk_layer ? disk_layer->revision : std::string{};
    out.merged_scene = std::move(merged_res->final_scene);
    out.merged_provenance = std::move(merged_res->provenance);
    out.conflicts = std::move(merged_res->unresolved_conflicts);
    return out;
}

// ============================================================================
// Deterministic Cell Composition (Base Cell + Ordered Active .stlayer Overrides)
// ============================================================================

bool cell_has_collab_layers(const fs::path& world_dir, std::string_view cell_id) noexcept {
    if (world_dir.empty() || !is_valid_collab_segment(cell_id)) return false;
    std::error_code ec;
    const fs::path cell_layers_dir = world_dir / "layers" / std::string(cell_id);
    const fs::file_status st = fs::symlink_status(cell_layers_dir, ec);
    if (ec || fs::is_symlink(st) || !fs::is_directory(st)) return false;
    size_t count = 0u;
    for (fs::directory_iterator it(cell_layers_dir, ec), end; !ec && it != end && count < kMaxCollabLayersPerCell;
         it.increment(ec), ++count) {
        if (it->path().extension() == ".stlayer") {
            return true;
        }
    }
    return false;
}

Result<ComposedCellScene> compose_cell_scene(const fs::path& world_dir, std::string_view cell_id) {
    if (auto st = verify_world_dir_safe(world_dir); !st) {
        return std::unexpected(st.error());
    }
    auto cell_base = resolve_cell_base_scene(world_dir, cell_id);
    if (!cell_base) return std::unexpected(cell_base.error());
    const fs::path& base_abs = cell_base->second;
    const fs::path cell_base_dir = base_abs.parent_path();

    auto base_doc_res = scene::load_stscene(base_abs);
    if (!base_doc_res) return std::unexpected(base_doc_res.error());
    scene::SceneDocument composed = std::move(*base_doc_res);
    if (auto mst = scene::migrate_scene_document(composed); !mst) {
        return std::unexpected(mst.error());
    }
    scene::ensure_scene_entity_ids(composed);

    auto base_sha = assets::sha256_file_hex(base_abs);
    const std::string base_rev = base_sha ? ("sha256:" + *base_sha) : std::string{};

    ComposedCellScene out{};
    out.cell_id = std::string(cell_id);
    out.cell_base_dir = cell_base_dir;

    for (const scene::SceneEntity& be : composed.entities) {
        EntityProvenance ep{};
        ep.entity_name = be.name;
        ep.author_id = "base";
        ep.layer_name = "base";
        ep.cell_id = out.cell_id;
        ep.revision = base_rev;
        ep.updated_epoch_ms = 0ULL;
        out.entity_provenance.emplace(be.name, std::move(ep));
    }

    // Discover & load all .stlayer files under <world_dir>/layers/<cell_id>/
    std::vector<std::pair<fs::path, CollabLayerDocument>> active_layers;
    const fs::path cell_layers_dir = world_dir / "layers" / out.cell_id;
    std::error_code ec;
    if (fs::exists(cell_layers_dir, ec) && !ec) {
        const fs::file_status dst = fs::symlink_status(cell_layers_dir, ec);
        if (ec || fs::is_symlink(dst) || !fs::is_directory(dst)) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Invalid or symlinked cell layers directory for '" + out.cell_id + "'"));
        }
        size_t scanned = 0u;
        for (fs::directory_iterator it(cell_layers_dir, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path lp = it->path();
            if (lp.extension() != ".stlayer") continue;
            if (++scanned > kMaxCollabLayersPerCell) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Cell exceeds maximum layer count (" +
                                                      std::to_string(kMaxCollabLayersPerCell) + ")"));
            }
            const std::string rel_l = "layers/" + out.cell_id + "/" + lp.filename().string();
            if (auto vst = verify_contained_file_path(world_dir, rel_l); !vst) {
                return std::unexpected(vst.error());
            }
            auto loaded = load_stlayer(lp);
            if (!loaded) return std::unexpected(loaded.error());
            if (loaded->cell_id != out.cell_id) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Layer '{}' cell_id mismatch: expected '{}', got '{}'",
                                rel_l, out.cell_id, loaded->cell_id)));
            }
            if (!loaded->active) continue;
            active_layers.emplace_back(lp.parent_path(), std::move(*loaded));
        }
    }

    // Deterministic order: layer_priority ASC, then layer_name ASC (higher priority overrides lower!)
    std::sort(active_layers.begin(), active_layers.end(),
              [](const auto& a, const auto& b) {
                  return std::tie(a.second.layer_priority, a.second.layer_name) <
                         std::tie(b.second.layer_priority, b.second.layer_name);
              });

    for (const auto& [layer_dir, layer] : active_layers) {
        out.applied_layers.push_back(layer.layer_name);

        // 1. Apply explicit entity removals
        if (!layer.removed_entities.empty()) {
            std::unordered_set<std::string> rm_set(layer.removed_entities.begin(), layer.removed_entities.end());
            composed.entities.erase(
                std::remove_if(composed.entities.begin(), composed.entities.end(),
                               [&](const scene::SceneEntity& e) { return rm_set.contains(e.name); }),
                composed.entities.end());
            for (const std::string& rn : rm_set) {
                out.entity_provenance.erase(rn);
            }
        }

        // 2. Apply settings override if requested
        if (layer.override_settings) {
            composed.settings = layer.scene.settings;
        }

        // 3. Merge cameras by name
        for (const scene::SceneCamera& lc : layer.scene.cameras) {
            auto it = std::find_if(composed.cameras.begin(), composed.cameras.end(),
                                   [&](const scene::SceneCamera& c) { return c.name == lc.name; });
            if (it != composed.cameras.end()) *it = lc;
            else composed.cameras.push_back(lc);
        }

        // 4. Merge lights by name
        for (const scene::SceneLight& ll : layer.scene.lights) {
            auto it = std::find_if(composed.lights.begin(), composed.lights.end(),
                                   [&](const scene::SceneLight& l) { return l.name == ll.name; });
            if (it != composed.lights.end()) *it = ll;
            else composed.lights.push_back(ll);
        }

        // 5. Merge prefab instances by name
        for (const scene::ScenePrefabInstance& lpi : layer.scene.prefab_instances) {
            scene::ScenePrefabInstance rebased = lpi;
            if (!rebased.prefab_uri.empty()) {
                rebased.prefab_uri = rebase_layer_uri_for_cell(
                    rebased.prefab_uri, world_dir, layer_dir, cell_base_dir);
            }
            auto it = std::find_if(composed.prefab_instances.begin(), composed.prefab_instances.end(),
                                   [&](const scene::ScenePrefabInstance& p) { return p.name == rebased.name; });
            if (it != composed.prefab_instances.end()) *it = std::move(rebased);
            else composed.prefab_instances.push_back(std::move(rebased));
        }

        // 6. Merge entities by name + update per-entity / per-field provenance
        std::unordered_map<std::string_view, const EntityProvenance*> layer_prov_idx;
        for (const EntityProvenance& ep : layer.provenance) {
            layer_prov_idx.emplace(ep.entity_name, &ep);
        }

        for (const scene::SceneEntity& le : layer.scene.entities) {
            scene::SceneEntity rebased = le;
            rebase_entity_uris_for_cell(rebased, world_dir, layer_dir, cell_base_dir);
            scene::SceneEntity* existing = find_entity_by_name_mut(composed, rebased.name);
            if (existing != nullptr) {
                *existing = std::move(rebased);
            } else {
                composed.entities.push_back(std::move(rebased));
            }

            if (auto pit = layer_prov_idx.find(le.name); pit != layer_prov_idx.end()) {
                out.entity_provenance.insert_or_assign(le.name, *(pit->second));
            } else {
                EntityProvenance ep{};
                ep.entity_name = le.name;
                ep.author_id = layer.author_id;
                ep.layer_name = layer.layer_name;
                ep.cell_id = out.cell_id;
                ep.revision = layer.revision;
                ep.updated_epoch_ms = layer.updated_epoch_ms;
                out.entity_provenance.insert_or_assign(le.name, std::move(ep));
            }
        }
    }

    scene::ensure_scene_entity_ids(composed);
    if (auto vst = scene::validate_scene(composed); !vst) {
        return std::unexpected(vst.error());
    }

    const std::string canonical_text = dump_strict_json(
        scene_json_to_strict(scene::scene_to_json(composed)), 0);
    out.composed_revision = "sha256:" + assets::sha256_hex(canonical_text);
    out.scene = std::move(composed);
    return out;
}

// ============================================================================
// JSON Summary Helpers (CLI & MCP)
// ============================================================================

scene::JsonValue collab_lease_to_json(const CollabLease& lease) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("lease_id", lease.lease_id);
    j.set("scope", std::string(lease_scope_to_string(lease.scope)));
    j.set("cell_id", lease.cell_id);
    j.set("layer_name", lease.layer_name);
    j.set("entity_name", lease.entity_name);
    j.set("author_id", lease.author_id);
    j.set("session_id", lease.session_id);
    j.set("holder_pid", std::to_string(lease.holder_pid));
    j.set("holder_host", lease.holder_host);
    j.set("acquired_epoch_ms", std::to_string(lease.acquired_epoch_ms));
    j.set("renewed_epoch_ms", std::to_string(lease.renewed_epoch_ms));
    j.set("expires_epoch_ms", std::to_string(lease.expires_epoch_ms));
    j.set("ttl_ms", std::to_string(lease.ttl_ms));
    j.set("hold_kernel_lock", lease.hold_kernel_lock);
    j.set("is_expired", lease.is_expired);
    j.set("owner_alive", lease.owner_alive);
    j.set("is_active", lease.is_active);
    return j;
}

scene::JsonValue lease_conflict_to_json(const LeaseConflictInfo& conflict) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("holder_author_id", conflict.holder_author_id);
    j.set("holder_session_id", conflict.holder_session_id);
    j.set("lease_id", conflict.lease_id);
    j.set("scope", std::string(lease_scope_to_string(conflict.scope)));
    j.set("cell_id", conflict.cell_id);
    j.set("layer_name", conflict.layer_name);
    j.set("entity_name", conflict.entity_name);
    j.set("holder_pid", std::to_string(conflict.holder_pid));
    j.set("expires_epoch_ms", std::to_string(conflict.expires_epoch_ms));
    j.set("reason", conflict.reason);
    return j;
}

scene::JsonValue collab_field_conflict_to_json(const CollabFieldConflict& conflict) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("entity_name", conflict.entity_name);
    j.set("field_path", conflict.field_path);
    j.set("base_value", conflict.base_value);
    j.set("local_author", conflict.local_author);
    j.set("local_value", conflict.local_value);
    j.set("remote_author", conflict.remote_author);
    j.set("remote_value", conflict.remote_value);
    return j;
}

scene::JsonValue entity_provenance_to_json(const EntityProvenance& prov) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("entity_name", prov.entity_name);
    j.set("author_id", prov.author_id);
    j.set("layer_name", prov.layer_name);
    j.set("cell_id", prov.cell_id);
    j.set("revision", prov.revision);
    j.set("updated_epoch_ms", std::to_string(prov.updated_epoch_ms));
    scene::JsonValue farr = scene::JsonValue::make_array();
    for (const FieldProvenance& fp : prov.fields) {
        scene::JsonValue fj = scene::JsonValue::make_object();
        fj.set("field_path", fp.field_path);
        fj.set("author_id", fp.author_id);
        fj.set("layer_name", fp.layer_name);
        fj.set("cell_id", fp.cell_id);
        fj.set("revision", fp.revision);
        fj.set("updated_epoch_ms", std::to_string(fp.updated_epoch_ms));
        farr.push_back(std::move(fj));
    }
    j.set("fields", std::move(farr));
    return j;
}

} // namespace stratum::world
