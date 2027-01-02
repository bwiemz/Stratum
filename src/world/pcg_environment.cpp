#include "stratum/world/pcg_environment.hpp"

#include "stratum/assets/dependency_graph.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/charconv.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::world {

namespace {

inline constexpr double kMaxExactJsonUint64 = 9007199254740992.0; // 2^53

// Self-contained deterministic PCG32 (XSH-RR) PRNG — bit-identical across compilers & OSes.
struct PcgRng {
    uint64_t state = 0x853c49e6748fea9bULL;
    uint64_t inc = 0xda3e39cb94b95bdbULL;

    void seed(uint64_t initstate, uint64_t initseq = 1ULL) noexcept {
        state = 0ULL;
        inc = (initseq << 1u) | 1ULL;
        (void)next_u32();
        state += initstate;
        (void)next_u32();
    }

    [[nodiscard]] uint32_t next_u32() noexcept {
        const uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        const uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    [[nodiscard]] float next_f32() noexcept {
        return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] float next_range(float lo, float hi) noexcept {
        return lo + (hi - lo) * next_f32();
    }

    [[nodiscard]] uint32_t next_bounded(uint32_t bound) noexcept {
        if (bound <= 1u) return 0u;
        const uint32_t threshold = (0u - bound) % bound;
        for (uint32_t iter = 0u; iter < 64u; ++iter) {
            const uint32_t r = next_u32();
            if (r >= threshold) return r % bound;
        }
        return next_u32() % bound;
    }
};

[[nodiscard]] inline bool is_finite_f(float v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] inline bool is_finite_f2(Float2 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

[[nodiscard]] inline bool is_finite_f4(Float4 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

[[nodiscard]] bool is_safe_pcg_identifier(std::string_view s) noexcept {
    if (s.empty() || s.size() > 128u) return false;
    if (s == "." || s == ".." || s.find("..") != std::string_view::npos) return false;
    for (char c : s) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (uc < 0x20u || uc == 0x7Fu || c == '/' || c == '\\' || c == ':') {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool is_safe_pcg_path_segment(std::string_view s) noexcept {
    if (!is_safe_pcg_identifier(s)) return false;
    if (s.front() == ' ' || s.back() == ' ' || s.back() == '.') return false;
    return true;
}

// Files of a world: relative to its `.stpcg` file, unless they name something that is not a file there.
[[nodiscard]] bool is_pcg_file_uri(std::string_view uri) noexcept {
    return uri.find("://") == std::string_view::npos;
}

[[nodiscard]] bool is_safe_pcg_asset_uri(std::string_view uri) noexcept {
    return is_pcg_file_uri(uri) ? scene::is_safe_partition_relative_path(uri)
                                : (uri.starts_with("proc://") || uri.starts_with("asset://") || uri.starts_with("tex://"));
}

[[nodiscard]] inline float smoothstep5(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * c * (c * (c * 6.0f - 15.0f) + 10.0f);
}

[[nodiscard]] inline float smoothstep3(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

[[nodiscard]] inline float lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

[[nodiscard]] inline uint32_t hash2d_u32(int32_t ix, int32_t iz, uint64_t seed_val) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(ix)) * 374761393ULL) ^
                 (static_cast<uint64_t>(static_cast<uint32_t>(iz)) * 668265263ULL) ^
                 (seed_val * 1442695040888963407ULL);
    h ^= (h >> 30u);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27u);
    h *= 0x94d049bb133111ebULL;
    h ^= (h >> 31u);
    return static_cast<uint32_t>(h & 0xFFFFFFFFULL);
}

[[nodiscard]] inline float hash2d_unit(int32_t ix, int32_t iz, uint64_t seed_val) noexcept {
    return static_cast<float>(hash2d_u32(ix, iz, seed_val) & 0x00FFFFFFu) * (1.0f / 16777215.0f);
}

[[nodiscard]] float value_noise_2d(float x, float z, uint64_t seed_val) noexcept {
    if (!std::isfinite(x) || !std::isfinite(z)) return 0.5f;
    constexpr float kPeriod = 524288.0f;
    const float wx = std::remainder(x, kPeriod);
    const float wz = std::remainder(z, kPeriod);
    const float fx = std::floor(wx);
    const float fz = std::floor(wz);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iz = static_cast<int32_t>(fz);
    const float u = smoothstep5(wx - fx);
    const float v = smoothstep5(wz - fz);

    const float v00 = hash2d_unit(ix, iz, seed_val);
    const float v10 = hash2d_unit(ix + 1, iz, seed_val);
    const float v01 = hash2d_unit(ix, iz + 1, seed_val);
    const float v11 = hash2d_unit(ix + 1, iz + 1, seed_val);

    return lerpf(lerpf(v00, v10, u), lerpf(v01, v11, u), v);
}

[[nodiscard]] float fbm_2d(float x,
                           float z,
                           uint32_t octaves,
                           float lacunarity,
                           float gain,
                           uint64_t seed_val) noexcept {
    float sum = 0.0f;
    float amp = 1.0f;
    float amp_sum = 0.0f;
    float freq = 1.0f;
    const uint32_t clamped_oct = std::clamp(octaves, 1u, 10u);
    for (uint32_t o = 0u; o < clamped_oct; ++o) {
        sum += value_noise_2d(x * freq, z * freq, seed_val + static_cast<uint64_t>(o) * 1013ULL) * amp;
        amp_sum += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return (amp_sum > 1e-8f) ? (sum / amp_sum) : 0.5f;
}

[[nodiscard]] float ridged_2d(float x,
                              float z,
                              uint32_t octaves,
                              float lacunarity,
                              float gain,
                              uint64_t seed_val) noexcept {
    float sum = 0.0f;
    float amp = 1.0f;
    float amp_sum = 0.0f;
    float freq = 1.0f;
    float weight = 1.0f;
    const uint32_t clamped_oct = std::clamp(octaves, 1u, 10u);
    for (uint32_t o = 0u; o < clamped_oct; ++o) {
        const float n = value_noise_2d(x * freq, z * freq, seed_val + static_cast<uint64_t>(o) * 2027ULL);
        float r = 1.0f - std::abs(2.0f * n - 1.0f);
        r = r * r * weight;
        weight = std::clamp(r * 1.85f, 0.15f, 1.0f);
        sum += r * amp;
        amp_sum += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return (amp_sum > 1e-8f) ? std::clamp(sum / amp_sum, 0.0f, 1.0f) : 0.0f;
}

[[nodiscard]] inline uint8_t safe_u8_01(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(std::lround(static_cast<double>(v) * 255.0));
}

[[nodiscard]] inline uint32_t pack_rgba8(float r, float g, float b, float a = 1.0f) noexcept {
    return static_cast<uint32_t>(safe_u8_01(r)) |
           (static_cast<uint32_t>(safe_u8_01(g)) << 8u) |
           (static_cast<uint32_t>(safe_u8_01(b)) << 16u) |
           (static_cast<uint32_t>(safe_u8_01(a)) << 24u);
}

[[nodiscard]] Quat build_slope_aligned_rotation(Vec3 terrain_normal,
                                                float align_weight,
                                                float yaw_rad) noexcept {
    const Quat yaw_q = Quat::from_axis_angle(Vec3::unit_y(), yaw_rad);
    const float w = std::isfinite(align_weight) ? std::clamp(align_weight, 0.0f, 1.0f) : 0.0f;
    if (w <= 1e-5f) return yaw_q;
    const float l2 = length_sq(terrain_normal);
    if (!std::isfinite(l2) || l2 <= 1e-8f) return yaw_q;
    const Vec3 n = terrain_normal * (1.0f / std::sqrt(l2));
    const float d = std::clamp(dot(Vec3::unit_y(), n), -1.0f, 1.0f);
    if (d >= 0.99999f) return yaw_q;
    Quat tilt = Quat::identity();
    if (d <= -0.99999f) {
        tilt = Quat::from_axis_angle(Vec3::unit_x(), kPi * w);
    } else {
        const Vec3 axis = normalize(cross(Vec3::unit_y(), n));
        tilt = Quat::from_axis_angle(axis, std::acos(d) * w);
    }
    return normalize(tilt * yaw_q);
}

[[nodiscard]] Quat make_look_at_quat_local(Float3 pos, Float3 target) noexcept {
    const Vec3 diff = Vec3(target) - Vec3(pos);
    const float l2 = length_sq(diff);
    if (!std::isfinite(l2) || l2 <= 1e-8f) {
        return Quat::identity();
    }
    const Vec3 fwd = diff * (1.0f / std::sqrt(l2));
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    const Vec3 z = -fwd;
    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;
    const float tr = m00 + m11 + m22;
    Quat q{};
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return normalize(q);
}

[[nodiscard]] Float2 catmull_rom_2d(Float2 p0, Float2 p1, Float2 p2, Float2 p3, float t) noexcept {
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float x = 0.5f * ((2.0f * p1.x) +
                            (-p0.x + p2.x) * t +
                            (2.0f * p0.x - 5.0f * p1.x + 4.0f * p2.x - p3.x) * t2 +
                            (-p0.x + 3.0f * p1.x - 3.0f * p2.x + p3.x) * t3);
    const float y = 0.5f * ((2.0f * p1.y) +
                            (-p0.y + p2.y) * t +
                            (2.0f * p0.y - 5.0f * p1.y + 4.0f * p2.y - p3.y) * t2 +
                            (-p0.y + 3.0f * p1.y - 3.0f * p2.y + p3.y) * t3);
    return Float2{x, y};
}

[[nodiscard]] float dist_point_to_segment_xz(Float2 p, Float2 a, Float2 b, float& out_t) noexcept {
    const float abx = b.x - a.x;
    const float abz = b.y - a.y;
    const float len2 = abx * abx + abz * abz;
    if (len2 <= 1e-10f) {
        out_t = 0.0f;
        const float dx = p.x - a.x;
        const float dz = p.y - a.y;
        return std::sqrt(dx * dx + dz * dz);
    }
    const float t = std::clamp(((p.x - a.x) * abx + (p.y - a.y) * abz) / len2, 0.0f, 1.0f);
    out_t = t;
    const float qx = a.x + abx * t;
    const float qz = a.y + abz * t;
    const float dx = p.x - qx;
    const float dz = p.y - qz;
    return std::sqrt(dx * dx + dz * dz);
}

[[nodiscard]] float min_dist_to_polyline_xz(Float2 p, const std::vector<Float3>& pts) noexcept {
    if (pts.empty()) return 1e30f;
    if (pts.size() == 1u) {
        const float dx = p.x - pts[0].x;
        const float dz = p.y - pts[0].z;
        return std::sqrt(dx * dx + dz * dz);
    }
    float best = 1e30f;
    for (size_t i = 0u; i + 1u < pts.size(); ++i) {
        float seg_t = 0.0f;
        const float d = dist_point_to_segment_xz(
            p, Float2{pts[i].x, pts[i].z}, Float2{pts[i + 1u].x, pts[i + 1u].z}, seg_t);
        if (d < best) best = d;
    }
    return best;
}

// Distance on the ground between a polyline and a rectangle that is turned by yaw_rad about +Y; 0 if they touch.
[[nodiscard]] float min_dist_rect_to_polyline_xz(Float2 center, float yaw_rad, Float2 half,
                                                 const std::vector<Float3>& pts) noexcept {
    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);
    const auto to_local = [&](const Float3& p) noexcept {
        const float dx = p.x - center.x;
        const float dz = p.z - center.y;
        return Float2{dx * c - dz * s, dx * s + dz * c};
    };
    const auto point_to_rect = [&](Float2 p) noexcept {
        return std::hypot(std::max(0.0f, std::abs(p.x) - half.x), std::max(0.0f, std::abs(p.y) - half.y));
    };
    // Cuts the part of the segment that lies between the two sides of one axis; false if nothing is left.
    const auto clip = [](float from, float dir, float h, float& t0, float& t1) noexcept {
        if (std::abs(dir) < 1e-9f) return std::abs(from) <= h;
        const float u = (-h - from) / dir;
        const float v = (h - from) / dir;
        t0 = std::max(t0, std::min(u, v));
        t1 = std::min(t1, std::max(u, v));
        return t0 <= t1;
    };
    float best = 1e30f;
    for (size_t i = 0u; i < pts.size(); ++i) {
        const Float2 a = to_local(pts[i]);
        best = std::min(best, point_to_rect(a));
        if (i + 1u >= pts.size()) break;
        const Float2 b = to_local(pts[i + 1u]);
        float t0 = 0.0f;
        float t1 = 1.0f;
        if (clip(a.x, b.x - a.x, half.x, t0, t1) && clip(a.y, b.y - a.y, half.y, t0, t1)) return 0.0f;
        for (const Float2 corner : {Float2{-half.x, -half.y}, Float2{half.x, -half.y},
                                    Float2{-half.x, half.y}, Float2{half.x, half.y}}) {
            float seg_t = 0.0f;
            best = std::min(best, dist_point_to_segment_xz(corner, a, b, seg_t));
        }
    }
    return best;
}

// Canonical little-endian byte mixers for FNV-1a + SHA-256 content hashing.
void mix_u8(uint64_t& h, assets::Sha256Hasher* sha, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnv1a64Prime;
    if (sha) sha->update(&v, 1u);
}

void mix_u32(uint64_t& h, assets::Sha256Hasher* sha, uint32_t v) noexcept {
    uint8_t buf[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8u) & 0xFFu),
        static_cast<uint8_t>((v >> 16u) & 0xFFu),
        static_cast<uint8_t>((v >> 24u) & 0xFFu),
    };
    for (uint8_t b : buf) {
        h ^= static_cast<uint64_t>(b);
        h *= kFnv1a64Prime;
    }
    if (sha) sha->update(buf, sizeof(buf));
}

void mix_u64(uint64_t& h, assets::Sha256Hasher* sha, uint64_t v) noexcept {
    uint8_t buf[8]{};
    for (unsigned i = 0u; i < 8u; ++i) {
        buf[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
        h ^= static_cast<uint64_t>(buf[i]);
        h *= kFnv1a64Prime;
    }
    if (sha) sha->update(buf, sizeof(buf));
}

void mix_f32(uint64_t& h, assets::Sha256Hasher* sha, float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) {
        v = 0.0f;
    }
    mix_u32(h, sha, std::bit_cast<uint32_t>(v));
}

void mix_str(uint64_t& h, assets::Sha256Hasher* sha, std::string_view sv) noexcept {
    mix_u32(h, sha, static_cast<uint32_t>(sv.size()));
    for (char c : sv) {
        mix_u8(h, sha, static_cast<uint8_t>(static_cast<unsigned char>(c)));
    }
}

Status write_text_atomic(const std::filesystem::path& dst, std::string_view text) {
    if (dst.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty output path"));
    }
    if (dst.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create directory for " + dst.string() + ": " + ec.message()));
        }
    }

    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp = dst;
    tmp += ".tmp." + std::to_string(core::os_pid()) + "." +
           std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open temp file: " + tmp.string()));
        }
        ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write temp file: " + tmp.string()));
        }
    }

    Status rep = core::os_atomic_replace_file(tmp, dst);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return rep;
    }
    return {};
}

// ============================================================================
// Strict JSON parser for `.stpcg` (rejects duplicate keys, unknown keys, NaN/Inf, overflows)
// ============================================================================

class StrictPcgJsonParser {
public:
    static constexpr uint32_t kMaxDepth = 64u;

    explicit StrictPcgJsonParser(std::string_view src) noexcept : src_(src) {}

    [[nodiscard]] Result<scene::JsonValue> parse() {
        if (src_.size() > kMaxPcgJsonBytes) {
            return std::unexpected(make_error(ErrorCode::ValidationError, ".stpcg JSON exceeds maximum size limit"));
        }
        skip_ws();
        auto val = parse_value();
        if (!val) return val;
        skip_ws();
        if (pos_ < src_.size()) {
            return fail("Unexpected trailing character");
        }
        return val;
    }

private:
    [[nodiscard]] char peek() const noexcept { return (pos_ < src_.size()) ? src_[pos_] : '\0'; }

    char advance() noexcept {
        const char c = src_[pos_++];
        if (c == '\n') {
            ++line_;
            col_ = 1u;
        } else {
            ++col_;
        }
        return c;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                advance();
            } else {
                break;
            }
        }
    }

    [[nodiscard]] std::unexpected<Error> fail(std::string_view msg) const {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            std::format(".stpcg JSON error at line {}, col {}: {}", line_, col_, msg)));
    }

    [[nodiscard]] Result<scene::JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) return fail("Unexpected end of input");
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto s = parse_string();
            if (!s) return std::unexpected(s.error());
            return scene::JsonValue(std::move(*s));
        }
        if (c == 't' && src_.substr(pos_).starts_with("true")) {
            for (int i = 0; i < 4; ++i) advance();
            return scene::JsonValue(true);
        }
        if (c == 'f' && src_.substr(pos_).starts_with("false")) {
            for (int i = 0; i < 5; ++i) advance();
            return scene::JsonValue(false);
        }
        if (c == 'n' && src_.substr(pos_).starts_with("null")) {
            for (int i = 0; i < 4; ++i) advance();
            return scene::JsonValue(nullptr);
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return fail("Unexpected token");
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

    [[nodiscard]] Result<uint32_t> parse_hex4() {
        if (pos_ + 4u > src_.size()) return fail("Incomplete \\uXXXX escape");
        uint32_t val = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = advance();
            val <<= 4u;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return fail("Invalid hex digit in \\uXXXX escape");
        }
        return val;
    }

    [[nodiscard]] Result<std::string> parse_string() {
        if (peek() != '"') return fail("Expected '\"'");
        advance();
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char uc = static_cast<unsigned char>(peek());
            if (uc == '"') {
                advance();
                return out;
            }
            if (uc < 0x20u) return fail("Unescaped control character in string");
            if (uc == '\\') {
                advance();
                if (pos_ >= src_.size()) return fail("Unterminated escape sequence");
                const char esc = advance();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        auto cp1 = parse_hex4();
                        if (!cp1) return std::unexpected(cp1.error());
                        uint32_t cp = *cp1;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1u] == 'u') {
                                advance();
                                advance();
                                auto cp2 = parse_hex4();
                                if (!cp2) return std::unexpected(cp2.error());
                                if (*cp2 < 0xDC00u || *cp2 > 0xDFFFu) return fail("Invalid low surrogate");
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (*cp2 - 0xDC00u));
                            } else {
                                return fail("Unpaired high surrogate");
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return fail("Unpaired low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return fail("Invalid escape character");
                }
            } else {
                out.push_back(advance());
            }
        }
        return fail("Unterminated string literal");
    }

    [[nodiscard]] Result<scene::JsonValue> parse_number() {
        const size_t start = pos_;
        if (peek() == '-') advance();
        if (pos_ >= src_.size()) return fail("Incomplete number");
        if (peek() == '0') {
            advance();
            if (pos_ < src_.size() && peek() >= '0' && peek() <= '9') {
                return fail("Leading zeros not allowed in JSON numbers");
            }
        } else if (peek() >= '1' && peek() <= '9') {
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        } else {
            return fail("Expected digit in number");
        }
        if (pos_ < src_.size() && peek() == '.') {
            advance();
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') {
                return fail("Expected digit after decimal point");
            }
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        }
        if (pos_ < src_.size() && (peek() == 'e' || peek() == 'E')) {
            advance();
            if (pos_ < src_.size() && (peek() == '+' || peek() == '-')) advance();
            if (pos_ >= src_.size() || peek() < '0' || peek() > '9') {
                return fail("Expected digit in exponent");
            }
            while (pos_ < src_.size() && peek() >= '0' && peek() <= '9') advance();
        }
        const std::string_view token = src_.substr(start, pos_ - start);
        double parsed = 0.0;
        const auto res = core::from_chars_fp(token.data(), token.data() + token.size(), parsed);
        if (res.ec != std::errc{} || res.ptr != token.data() + token.size() || !std::isfinite(parsed)) {
            return fail("Invalid or out-of-range numeric literal");
        }
        return scene::JsonValue(parsed);
    }

    [[nodiscard]] Result<scene::JsonValue> parse_array() {
        if (++depth_ > kMaxDepth) return fail("Maximum JSON nesting depth exceeded");
        advance(); // '['
        scene::JsonValue arr = scene::JsonValue::make_array();
        skip_ws();
        if (peek() == ']') {
            advance();
            --depth_;
            return arr;
        }
        while (pos_ < src_.size()) {
            auto elem = parse_value();
            if (!elem) return elem;
            arr.array_val.push_back(std::move(*elem));
            skip_ws();
            if (peek() == ',') {
                advance();
                skip_ws();
                if (peek() == ']') return fail("Trailing comma in array");
                continue;
            }
            if (peek() == ']') {
                advance();
                --depth_;
                return arr;
            }
            return fail("Expected ',' or ']' in array");
        }
        return fail("Unterminated array");
    }

    [[nodiscard]] Result<scene::JsonValue> parse_object() {
        if (++depth_ > kMaxDepth) return fail("Maximum JSON nesting depth exceeded");
        advance(); // '{'
        scene::JsonValue obj = scene::JsonValue::make_object();
        std::unordered_set<std::string> seen_keys;
        skip_ws();
        if (peek() == '}') {
            advance();
            --depth_;
            return obj;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            if (peek() != '"') return fail("Expected string key in object");
            auto key = parse_string();
            if (!key) return std::unexpected(key.error());
            if (!seen_keys.insert(*key).second) {
                return fail("Duplicate JSON key: '" + *key + "'");
            }
            skip_ws();
            if (peek() != ':') return fail("Expected ':' after object key");
            advance();
            auto val = parse_value();
            if (!val) return val;
            obj.object_val.emplace_back(std::move(*key), std::move(*val));
            skip_ws();
            if (peek() == ',') {
                advance();
                skip_ws();
                if (peek() == '}') return fail("Trailing comma in object");
                continue;
            }
            if (peek() == '}') {
                advance();
                --depth_;
                return obj;
            }
            return fail("Expected ',' or '}' in object");
        }
        return fail("Unterminated object");
    }

    std::string_view src_;
    size_t pos_ = 0u;
    uint32_t line_ = 1u;
    uint32_t col_ = 1u;
    uint32_t depth_ = 0u;
};

[[nodiscard]] Status reject_unknown_keys(const scene::JsonValue& obj,
                                         std::string_view ctx,
                                         std::initializer_list<std::string_view> allowed) {
    if (!obj.is_object()) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::string(ctx) + " must be a JSON object"));
    }
    for (const auto& [k, _] : obj.object_val) {
        bool ok = false;
        for (std::string_view a : allowed) {
            if (k == a) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Unknown key '{}' in .stpcg {}", k, ctx)));
        }
    }
    return {};
}

[[nodiscard]] Status read_f32_strict(const scene::JsonValue& v, std::string_view field, float& out) {
    if (!v.is_number() || !std::isfinite(v.number_val)) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Invalid float for '{}'", field)));
    }
    const double d = v.number_val;
    if (d < -static_cast<double>(std::numeric_limits<float>::max()) ||
        d > static_cast<double>(std::numeric_limits<float>::max())) {
        return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Float overflow for '{}'", field)));
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Non-finite float for '{}'", field)));
    }
    out = f;
    return {};
}

[[nodiscard]] Status read_u32_strict(const scene::JsonValue& v, std::string_view field, uint32_t& out) {
    if (!v.is_number() || !std::isfinite(v.number_val)) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Invalid integer for '{}'", field)));
    }
    const double d = v.number_val;
    const double r = std::round(d);
    if (d < 0.0 || std::abs(d - r) > 1e-9 || r > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
        return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Out-of-range uint32 for '{}'", field)));
    }
    out = static_cast<uint32_t>(r);
    return {};
}

[[nodiscard]] Status read_u64_strict(const scene::JsonValue& v, std::string_view field, uint64_t& out) {
    if (v.is_string()) {
        const std::string& s = v.string_val;
        if (s.empty() || s[0] == '-') {
            return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid uint64 string for '{}'", field)));
        }
        uint64_t parsed = 0ULL;
        const auto res = std::from_chars(s.data(), s.data() + s.size(), parsed, 10);
        if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Invalid uint64 string for '{}'", field)));
        }
        out = parsed;
        return {};
    }
    if (!v.is_number() || !std::isfinite(v.number_val)) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Invalid uint64 for '{}'", field)));
    }
    const double d = v.number_val;
    const double r = std::round(d);
    if (d < 0.0 || std::abs(d - r) > 1e-9 || r > kMaxExactJsonUint64) {
        return std::unexpected(make_error(ErrorCode::ValidationError, std::format("Out-of-range uint64 for '{}'", field)));
    }
    out = static_cast<uint64_t>(r);
    return {};
}

[[nodiscard]] Status read_bool_strict(const scene::JsonValue& v, std::string_view field, bool& out) {
    if (!v.is_bool()) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Expected boolean for '{}'", field)));
    }
    out = v.bool_val;
    return {};
}

[[nodiscard]] Status read_str_strict(const scene::JsonValue& v, std::string_view field, std::string& out) {
    if (!v.is_string()) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Expected string for '{}'", field)));
    }
    out = v.string_val;
    return {};
}

[[nodiscard]] Status read_f2_strict(const scene::JsonValue& v, std::string_view field, Float2& out) {
    if (!v.is_array() || v.array_val.size() != 2u) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Expected [x, z] array for '{}'", field)));
    }
    if (auto st = read_f32_strict(v.array_val[0], field, out.x); !st) return st;
    return read_f32_strict(v.array_val[1], field, out.y);
}

[[nodiscard]] Status read_f3_strict(const scene::JsonValue& v, std::string_view field, Float3& out) {
    if (!v.is_array() || v.array_val.size() != 3u) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::string(field) + " must be a [x, y, z] array"));
    }
    if (auto st = read_f32_strict(v.array_val[0], field, out.x); !st) return st;
    if (auto st = read_f32_strict(v.array_val[1], field, out.y); !st) return st;
    return read_f32_strict(v.array_val[2], field, out.z);
}

[[nodiscard]] Status read_f4_strict(const scene::JsonValue& v, std::string_view field, Float4& out) {
    if (!v.is_array() || v.array_val.size() != 4u) {
        return std::unexpected(make_error(ErrorCode::ParseError, std::format("Expected [r,g,b,a] array for '{}'", field)));
    }
    if (auto st = read_f32_strict(v.array_val[0], field, out.x); !st) return st;
    if (auto st = read_f32_strict(v.array_val[1], field, out.y); !st) return st;
    if (auto st = read_f32_strict(v.array_val[2], field, out.z); !st) return st;
    return read_f32_strict(v.array_val[3], field, out.w);
}

[[nodiscard]] scene::JsonValue f2_json(Float2 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    return a;
}

[[nodiscard]] scene::JsonValue f3_json(Float3 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    return a;
}

[[nodiscard]] scene::JsonValue f4_json(Float4 v) {
    scene::JsonValue a = scene::JsonValue::make_array();
    a.push_back(static_cast<double>(v.x));
    a.push_back(static_cast<double>(v.y));
    a.push_back(static_cast<double>(v.z));
    a.push_back(static_cast<double>(v.w));
    return a;
}

// ============================================================================
// Stage 1: Multi-biome macro terrain synthesis
// ============================================================================

struct BiomeFieldSample {
    std::array<float, kBiomeCount> weights{};
    BiomeType dominant = BiomeType::TemperateForest;
    float height_m = 0.0f;
    Float4 splat{1.0f, 0.0f, 0.0f, 0.0f};
};

[[nodiscard]] BiomeFieldSample evaluate_macro_biome_vertex(
    float wx,
    float wz,
    const PcgEnvironmentSpec& spec,
    float rot_cos,
    float rot_sin) noexcept {
    BiomeFieldSample out{};
    const float half_w = spec.world_size_m * 0.5f;
    const float nx = std::clamp(wx / std::max(1.0f, half_w), -1.0f, 1.0f);
    const float nz = std::clamp(wz / std::max(1.0f, half_w), -1.0f, 1.0f);

    // Seed-rotated continental coordinates so every seed shifts geography while keeping all 5 biomes rich
    const float cu = nx * rot_cos - nz * rot_sin;
    const float cv = nx * rot_sin + nz * rot_cos;

    // Domain warp scaled sensibly for both 4x4 km and compact demo worlds
    const float eff_warp = std::min(spec.macro.warp_strength_m, spec.world_size_m * 0.09f);
    const float warp_freq = spec.macro.base_frequency * 0.75f;
    const float dwx = (fbm_2d(wx * warp_freq, wz * warp_freq, 3u, 2.0f, 0.5f, spec.seed ^ 0x11A5BULL) - 0.5f) * 2.0f * eff_warp;
    const float dwz = (fbm_2d(wx * warp_freq + 31.7f, wz * warp_freq - 19.3f, 3u, 2.0f, 0.5f, spec.seed ^ 0x77C3DULL) - 0.5f) * 2.0f * eff_warp;
    const float sx = wx + dwx;
    const float sz = wz + dwz;

    const float fbm_n = fbm_2d(sx * spec.macro.base_frequency,
                               sz * spec.macro.base_frequency,
                               spec.macro.octaves,
                               spec.macro.lacunarity,
                               spec.macro.gain,
                               spec.seed ^ 0x9E3779B97F4A7C15ULL);
    const float ridge_n = ridged_2d(sx * spec.macro.base_frequency * 1.15f,
                                    sz * spec.macro.base_frequency * 1.15f,
                                    spec.macro.octaves,
                                    spec.macro.lacunarity,
                                    spec.macro.gain,
                                    spec.seed ^ 0xD1B54A32D192ED03ULL);

    // Climate fields: temperature [0..1], moisture [0..1]
    const float temp_n = fbm_2d(sx * spec.macro.temperature_scale,
                                sz * spec.macro.temperature_scale,
                                3u, 2.0f, 0.5f, spec.seed ^ 0x3C6EF372FE94F82AULL);
    const float moist_n = fbm_2d(sx * spec.macro.moisture_scale + 11.4f,
                                 sz * spec.macro.moisture_scale - 7.9f,
                                 3u, 2.0f, 0.5f, spec.seed ^ 0xA54FF53A5F1D36F1ULL);

    const float temp = std::clamp(0.50f + 0.42f * cu + 0.28f * (temp_n - 0.5f), 0.0f, 1.0f);
    const float moist = std::clamp(0.50f + 0.42f * cv + 0.28f * (moist_n - 0.5f), 0.0f, 1.0f);

    // Macro continental landforms ensuring distinct alpine spine, coastal basin, valley trough, arid mesa, temperate forest
    const float mountain_mask = smoothstep3(((-cu - 0.12f) * 0.75f + (0.45f - cv) * 0.45f + (ridge_n - 0.45f) * 0.55f + 0.35f));
    const float wetland_mask = smoothstep3(((cv - 0.28f) * 0.95f + (moist - 0.50f) * 0.75f - mountain_mask * 0.7f));
    const float valley_band = std::exp(-std::pow((cu + 0.25f * cv + 0.18f * (fbm_n - 0.5f)) / 0.28f, 2.0f));
    const float mesa_mask = smoothstep3(((temp - 0.54f) * 2.4f) * ((0.56f - moist) * 2.2f + 0.35f) * (1.0f - wetland_mask));

    // Smooth continuous biome weights across all 5 biomes
    float w_alpine = std::pow(std::clamp(mountain_mask * (0.55f + 0.75f * ridge_n) * (1.15f - 0.65f * temp), 0.0f, 1.0f), 1.6f);
    float w_wetland = std::pow(std::clamp(wetland_mask * (0.55f + 0.70f * moist), 0.0f, 1.0f), 1.4f);
    float w_mesa = std::pow(std::clamp(mesa_mask * (0.65f + 0.55f * temp) * (1.10f - moist), 0.0f, 1.0f), 1.3f);
    float w_valley = std::pow(std::clamp(valley_band * (0.50f + 0.65f * moist) * (1.0f - 0.75f * w_alpine) * (1.0f - 0.65f * w_wetland), 0.0f, 1.0f), 1.2f);
    float w_forest = std::max(0.08f, (1.0f - 0.65f * w_alpine) * (1.0f - 0.65f * w_mesa) * (1.0f - 0.70f * w_wetland) * (0.45f + 0.40f * moist) * (0.55f + 0.35f * (1.0f - std::abs(temp - 0.5f) * 1.4f)));

    // Normalize smooth biome weights
    const float w_sum = w_alpine + w_forest + w_valley + w_mesa + w_wetland;
    const float inv_w = (w_sum > 1e-6f) ? (1.0f / w_sum) : 1.0f;
    out.weights[static_cast<size_t>(BiomeType::AlpinePeak)] = w_alpine * inv_w;
    out.weights[static_cast<size_t>(BiomeType::TemperateForest)] = w_forest * inv_w;
    out.weights[static_cast<size_t>(BiomeType::RiverValley)] = w_valley * inv_w;
    out.weights[static_cast<size_t>(BiomeType::AridMesa)] = w_mesa * inv_w;
    out.weights[static_cast<size_t>(BiomeType::CoastalWetland)] = w_wetland * inv_w;

    // Biome-specific elevation synthesis blended smoothly by biome weights
    const float base_blend = lerpf(fbm_n, ridge_n, spec.macro.ridge_weight);
    const float h_alpine = (0.54f + 0.46f * ridge_n) * spec.height_scale_m;
    const float h_forest = (0.20f + 0.30f * base_blend) * spec.height_scale_m;
    const float h_valley = (0.10f + 0.14f * fbm_n) * spec.height_scale_m;
    // Terraced mesa strata for AridMesa
    const float mesa_raw = 0.24f + 0.36f * fbm_n;
    const float strata = std::floor(mesa_raw * 6.0f) / 6.0f;
    const float strata_frac = smoothstep3((mesa_raw * 6.0f - std::floor(mesa_raw * 6.0f)) * 2.2f);
    const float h_mesa = (strata + (strata_frac / 6.0f) * 0.85f) * spec.height_scale_m;
    const float h_wetland = std::max(0.5f, spec.macro.sea_level_m * (0.35f + 0.65f * fbm_n));

    out.height_m =
        out.weights[0] * h_alpine +
        out.weights[1] * h_forest +
        out.weights[2] * h_valley +
        out.weights[3] * h_mesa +
        out.weights[4] * h_wetland;

    // Refine dominant biome classification using final altitude thresholds
    if (out.height_m >= spec.macro.alpine_altitude_m && out.weights[0] >= 0.25f) {
        out.dominant = BiomeType::AlpinePeak;
    } else if (out.height_m <= spec.macro.sea_level_m * 1.15f && out.weights[4] >= 0.22f) {
        out.dominant = BiomeType::CoastalWetland;
    } else {
        size_t best_b = 1u;
        float best_w = -1.0f;
        for (size_t b = 0u; b < kBiomeCount; ++b) {
            if (out.weights[b] > best_w) {
                best_w = out.weights[b];
                best_b = b;
            }
        }
        out.dominant = static_cast<BiomeType>(best_b);
    }

    // 4-channel PBR splatmap from smooth biome weights:
    //   R (0): Grass / Forest Floor
    //   G (1): Dirt / Arid Mesa Sand / Road
    //   B (2): Alpine Rock / Cliff / Riverbed
    //   A (3): Alpine Snow / Pale Limestone
    const float snow_elev = smoothstep3((out.height_m - spec.macro.alpine_altitude_m * 0.88f) /
                                        std::max(10.0f, spec.height_scale_m * 0.22f));
    float s_grass = out.weights[1] * 0.88f + out.weights[2] * 0.72f + out.weights[4] * 0.62f;
    float s_dirt  = out.weights[3] * 0.82f + out.weights[4] * 0.28f + out.weights[2] * 0.16f + out.weights[1] * 0.10f;
    float s_rock  = out.weights[0] * (0.72f - 0.35f * snow_elev) + out.weights[3] * 0.18f + out.weights[2] * 0.12f + out.weights[4] * 0.10f;
    float s_snow  = out.weights[0] * (0.28f + 0.65f * snow_elev);

    const float s_sum = s_grass + s_dirt + s_rock + s_snow;
    const float inv_s = (s_sum > 1e-6f) ? (1.0f / s_sum) : 1.0f;
    out.splat = Float4{s_grass * inv_s, s_dirt * inv_s, s_rock * inv_s, s_snow * inv_s};
    return out;
}

void write_normalized_splat(terrain::TerrainData& td, uint32_t x, uint32_t z, Float4 w) noexcept {
    const float r = std::isfinite(w.x) ? std::max(0.0f, w.x) : 0.0f;
    const float g = std::isfinite(w.y) ? std::max(0.0f, w.y) : 0.0f;
    const float b = std::isfinite(w.z) ? std::max(0.0f, w.z) : 0.0f;
    const float a = std::isfinite(w.w) ? std::max(0.0f, w.w) : 0.0f;
    const float sum = r + g + b + a;
    if (sum <= 1e-6f) {
        td.set_splat_rgba8(x, z, 255u, 0u, 0u, 0u);
        return;
    }
    const float inv = 1.0f / sum;
    uint8_t rb = safe_u8_01(r * inv);
    uint8_t gb = safe_u8_01(g * inv);
    uint8_t bb = safe_u8_01(b * inv);
    uint8_t ab = safe_u8_01(a * inv);
    terrain::TerrainData::normalize_splat_rgba8(rb, gb, bb, ab);
    td.set_splat_rgba8(x, z, rb, gb, bb, ab);
}

// ============================================================================
// Stage 2: Hydraulic & Thermal Erosion
// ============================================================================

struct BrushTap {
    int32_t dx = 0;
    int32_t dz = 0;
    float weight = 0.0f;
};

[[nodiscard]] std::vector<BrushTap> build_erosion_brush(uint32_t radius) {
    std::vector<BrushTap> taps;
    const int32_t r = static_cast<int32_t>(std::min(radius, 6u));
    float wsum = 0.0f;
    for (int32_t dz = -r; dz <= r; ++dz) {
        for (int32_t dx = -r; dx <= r; ++dx) {
            const float dist = std::sqrt(static_cast<float>(dx * dx + dz * dz));
            if (dist <= static_cast<float>(r) + 0.01f) {
                const float w = std::max(0.0f, 1.0f - dist / std::max(1.0f, static_cast<float>(r) + 0.5f));
                taps.push_back(BrushTap{dx, dz, w});
                wsum += w;
            }
        }
    }
    if (wsum > 1e-6f) {
        for (BrushTap& tap : taps) tap.weight /= wsum;
    } else {
        taps.assign(1u, BrushTap{0, 0, 1.0f});
    }
    return taps;
}

ErosionStats run_hydraulic_and_thermal_erosion(terrain::TerrainData& td,
                                               const ErosionSpec& cfg,
                                               uint64_t world_seed) {
    ErosionStats stats{};
    stats.enabled = cfg.enabled;
    if (!cfg.enabled || !td.is_valid()) {
        return stats;
    }

    const uint32_t w = td.width();
    const uint32_t d = td.depth();
    auto& heights = td.heights();
    const size_t total_verts = heights.size();
    std::vector<float> before_h(heights.begin(), heights.end());

    const float cell_size = 0.5f * (td.cell_size_x() + td.cell_size_z());
    const double cell_area = static_cast<double>(td.cell_size_x()) * static_cast<double>(td.cell_size_z());
    const std::vector<BrushTap> brush = build_erosion_brush(cfg.erosion_brush_radius);

    auto sample_hg = [&](float px, float pz, float& out_h, float& out_gx, float& out_gz) noexcept {
        const uint32_t ix = std::min(static_cast<uint32_t>(std::max(0.0f, px)), w - 2u);
        const uint32_t iz = std::min(static_cast<uint32_t>(std::max(0.0f, pz)), d - 2u);
        const float u = std::clamp(px - static_cast<float>(ix), 0.0f, 1.0f);
        const float v = std::clamp(pz - static_cast<float>(iz), 0.0f, 1.0f);

        const float h00 = heights[static_cast<size_t>(iz) * w + ix];
        const float h10 = heights[static_cast<size_t>(iz) * w + (ix + 1u)];
        const float h01 = heights[static_cast<size_t>(iz + 1u) * w + ix];
        const float h11 = heights[static_cast<size_t>(iz + 1u) * w + (ix + 1u)];

        out_gx = (h10 - h00) * (1.0f - v) + (h11 - h01) * v;
        out_gz = (h01 - h00) * (1.0f - u) + (h11 - h10) * u;
        out_h = h00 * (1.0f - u) * (1.0f - v) +
                h10 * u * (1.0f - v) +
                h01 * (1.0f - u) * v +
                h11 * u * v;
    };

    PcgRng rng;
    rng.seed(world_seed ^ 0xE205104E205104ULL, 7u);

    const uint32_t droplets = std::min(cfg.hydraulic_droplets, kMaxPcgErosionIterations);
    const uint32_t max_steps = std::clamp(cfg.max_droplet_steps, 1u, 256u);
    const float max_px = static_cast<float>(w - 2u) - 0.001f;
    const float max_pz = static_cast<float>(d - 2u) - 0.001f;

    for (uint32_t di = 0u; di < droplets; ++di) {
        float px = rng.next_range(1.0f, max_px);
        float pz = rng.next_range(1.0f, max_pz);
        float dir_x = 0.0f;
        float dir_z = 0.0f;
        float speed = 1.0f;
        float water = 1.0f;
        float sediment = 0.0f;

        for (uint32_t step = 0u; step < max_steps; ++step) {
            const uint32_t ix = std::min(static_cast<uint32_t>(px), w - 2u);
            const uint32_t iz = std::min(static_cast<uint32_t>(pz), d - 2u);
            const float u = std::clamp(px - static_cast<float>(ix), 0.0f, 1.0f);
            const float v = std::clamp(pz - static_cast<float>(iz), 0.0f, 1.0f);

            float h_old = 0.0f, gx = 0.0f, gz = 0.0f;
            sample_hg(px, pz, h_old, gx, gz);

            dir_x = dir_x * cfg.inertia - gx * (1.0f - cfg.inertia);
            dir_z = dir_z * cfg.inertia - gz * (1.0f - cfg.inertia);
            const float dlen = std::hypot(dir_x, dir_z);
            if (!std::isfinite(dlen) || dlen <= 1e-6f) {
                const float ang = rng.next_range(0.0f, kTwoPi);
                dir_x = std::cos(ang);
                dir_z = std::sin(ang);
            } else {
                dir_x /= dlen;
                dir_z /= dlen;
            }

            const float nx = px + dir_x;
            const float nz = pz + dir_z;
            if (!std::isfinite(nx) || !std::isfinite(nz) ||
                nx < 1.0f || nx >= max_px || nz < 1.0f || nz >= max_pz) {
                break;
            }

            float h_new = 0.0f, ngx = 0.0f, ngz = 0.0f;
            sample_hg(nx, nz, h_new, ngx, ngz);
            const float dh = h_new - h_old;

            const float cap = std::max(-dh * speed * water * cfg.sediment_capacity_factor,
                                       cfg.min_sediment_capacity);

            if (sediment > cap || dh > 0.0f) {
                const float dep = (dh > 0.0f)
                    ? std::min(dh, sediment)
                    : (sediment - cap) * cfg.deposit_speed;
                if (std::isfinite(dep) && dep > 0.0f) {
                    sediment -= dep;
                    heights[static_cast<size_t>(iz) * w + ix] += dep * (1.0f - u) * (1.0f - v);
                    heights[static_cast<size_t>(iz) * w + (ix + 1u)] += dep * u * (1.0f - v);
                    heights[static_cast<size_t>(iz + 1u) * w + ix] += dep * (1.0f - u) * v;
                    heights[static_cast<size_t>(iz + 1u) * w + (ix + 1u)] += dep * u * v;
                    stats.total_deposited_volume_m3 += static_cast<double>(dep) * cell_area;
                }
            } else {
                const float erode = std::min((cap - sediment) * cfg.erode_speed, std::max(0.0f, -dh));
                if (std::isfinite(erode) && erode > 0.0f) {
                    float applied = 0.0f;
                    for (const BrushTap& tap : brush) {
                        const int32_t tx = static_cast<int32_t>(ix) + tap.dx;
                        const int32_t tz = static_cast<int32_t>(iz) + tap.dz;
                        if (tx < 1 || tx >= static_cast<int32_t>(w) - 1 ||
                            tz < 1 || tz >= static_cast<int32_t>(d) - 1) {
                            continue;
                        }
                        const size_t tidx = static_cast<size_t>(tz) * w + static_cast<size_t>(tx);
                        const float delta = std::min(erode * tap.weight, std::max(0.0f, heights[tidx]));
                        heights[tidx] -= delta;
                        applied += delta;
                    }
                    sediment += applied;
                    stats.total_eroded_volume_m3 += static_cast<double>(applied) * cell_area;
                }
            }

            speed = std::sqrt(std::max(0.01f, speed * speed + std::max(-dh, 0.0f) * cfg.gravity));
            water *= (1.0f - cfg.evaporate_speed);
            px = nx;
            pz = nz;
            if (!std::isfinite(water) || water < 1e-4f) break;
        }
    }
    stats.hydraulic_droplets_executed = droplets;

    // Thermal erosion (talus-angle relaxation)
    const uint32_t thermal_iters = std::min(cfg.thermal_iterations, kMaxPcgThermalIterations);
    if (thermal_iters > 0u) {
        const float talus_ortho = std::tan(radians(cfg.talus_angle_deg)) * cell_size;
        const float talus_diag = talus_ortho * 1.41421356f;
        constexpr int32_t kDx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
        constexpr int32_t kDz[8] = {0, 0, -1, 1, -1, -1, 1, 1};
        std::vector<float> delta_buf(total_verts, 0.0f);

        for (uint32_t it = 0u; it < thermal_iters; ++it) {
            std::fill(delta_buf.begin(), delta_buf.end(), 0.0f);
            for (uint32_t z = 1u; z + 1u < d; ++z) {
                for (uint32_t x = 1u; x + 1u < w; ++x) {
                    const size_t idx = static_cast<size_t>(z) * w + x;
                    const float hc = heights[idx];
                    float max_excess = 0.0f;
                    float total_excess = 0.0f;
                    float excess[8]{};
                    for (int n = 0; n < 8; ++n) {
                        const size_t nidx = static_cast<size_t>(static_cast<int32_t>(z) + kDz[n]) * w +
                                            static_cast<size_t>(static_cast<int32_t>(x) + kDx[n]);
                        const float diff = hc - heights[nidx];
                        const float limit = (n < 4) ? talus_ortho : talus_diag;
                        if (diff > limit) {
                            const float ex = diff - limit;
                            excess[n] = ex;
                            total_excess += ex;
                            if (ex > max_excess) max_excess = ex;
                        }
                    }
                    if (total_excess > 1e-6f) {
                        const float transfer = cfg.thermal_rate * 0.5f * max_excess;
                        delta_buf[idx] -= transfer;
                        const float scale = transfer / total_excess;
                        for (int n = 0; n < 8; ++n) {
                            if (excess[n] > 0.0f) {
                                const size_t nidx = static_cast<size_t>(static_cast<int32_t>(z) + kDz[n]) * w +
                                                    static_cast<size_t>(static_cast<int32_t>(x) + kDx[n]);
                                delta_buf[nidx] += excess[n] * scale;
                            }
                        }
                        stats.total_eroded_volume_m3 += static_cast<double>(transfer) * cell_area;
                        stats.total_deposited_volume_m3 += static_cast<double>(transfer) * cell_area;
                    }
                }
            }
            for (size_t i = 0u; i < total_verts; ++i) {
                const float next_h = heights[i] + delta_buf[i];
                heights[i] = std::isfinite(next_h) ? std::max(0.0f, next_h) : heights[i];
            }
        }
        stats.thermal_iterations_executed = thermal_iters;
    }

    // Measure exact pre/post height delta & reinforce cliff rock splat on newly eroded steep slopes
    double sum_abs = 0.0;
    double max_abs = 0.0;
    double sum_signed = 0.0;
    for (size_t i = 0u; i < total_verts; ++i) {
        if (!std::isfinite(heights[i])) heights[i] = before_h[i];
        const double diff = static_cast<double>(heights[i]) - static_cast<double>(before_h[i]);
        const double ad = std::abs(diff);
        sum_abs += ad;
        sum_signed += diff;
        if (ad > max_abs) max_abs = ad;
    }
    stats.mean_abs_height_delta_m = (total_verts > 0u) ? (sum_abs / static_cast<double>(total_verts)) : 0.0;
    stats.max_abs_height_delta_m = max_abs;
    stats.sediment_delta_m = (total_verts > 0u) ? (std::abs(sum_signed) / static_cast<double>(total_verts) + stats.mean_abs_height_delta_m) : 0.0;

    td.recompute_bounds();

    // Blend cliff rock splat onto steep eroded gullies/slopes
    for (uint32_t z = 0u; z < d; ++z) {
        for (uint32_t x = 0u; x < w; ++x) {
            const Vec3 nrm = td.vertex_normal(x, z);
            const float slope_deg = degrees(std::acos(std::clamp(nrm.y, -1.0f, 1.0f)));
            if (slope_deg > 26.0f) {
                const float rock_t = smoothstep3((slope_deg - 26.0f) / 18.0f) * 0.72f;
                Float4 sp = td.splat_at(x, z);
                sp.x *= (1.0f - rock_t);
                sp.y *= (1.0f - rock_t * 0.6f);
                sp.z += rock_t * 0.9f;
                sp.w *= (1.0f - rock_t * 0.5f);
                write_normalized_splat(td, x, z, sp);
            }
        }
    }
    return stats;
}

// ============================================================================
// Stage 3A: Road & River Catmull-Rom Spline Carving
// ============================================================================

CarvedSplineResult carve_single_spline(const SplineCarveSpec& sp,
                                       terrain::TerrainData& td,
                                       std::vector<BiomeType>& biome_map,
                                       std::vector<uint8_t>& exclusion_mask) {
    CarvedSplineResult res{};
    res.name = sp.name;
    res.kind = sp.kind;
    res.half_width_m = sp.half_width_m;
    res.blend_width_m = sp.blend_width_m;
    res.exclusion_margin_m = sp.exclusion_margin_m;

    const auto& cps = sp.control_points_xz;
    if (cps.size() < 2u || !td.is_valid()) return res;

    const uint32_t segs = static_cast<uint32_t>(cps.size() - 1u);
    const uint32_t sps = std::clamp(sp.samples_per_segment, 4u, 128u);
    std::vector<Float2> poly_xz;
    poly_xz.reserve(static_cast<size_t>(segs) * sps + 1u);

    for (uint32_t s = 0u; s < segs; ++s) {
        const Float2 p0 = (s > 0u) ? cps[s - 1u] : Float2{2.0f * cps[0].x - cps[1].x, 2.0f * cps[0].y - cps[1].y};
        const Float2 p1 = cps[s];
        const Float2 p2 = cps[s + 1u];
        const Float2 p3 = (s + 2u < cps.size())
            ? cps[s + 2u]
            : Float2{2.0f * cps[s + 1u].x - cps[s].x, 2.0f * cps[s + 1u].y - cps[s].y};
        const uint32_t end_k = (s + 1u == segs) ? sps : (sps - 1u);
        for (uint32_t k = 0u; k <= end_k; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(sps);
            poly_xz.push_back(catmull_rom_2d(p0, p1, p2, p3, t));
        }
    }

    // Sample terrain heights along polyline and smooth elevation grade
    std::vector<float> target_h(poly_xz.size(), 0.0f);
    for (size_t i = 0u; i < poly_xz.size(); ++i) {
        target_h[i] = td.sample_height(poly_xz[i].x, poly_xz[i].y);
    }

    const uint32_t smooth_passes = (sp.kind == SplineKind::Road) ? 14u : 8u;
    std::vector<float> tmp_h(target_h.size(), 0.0f);
    for (uint32_t pass = 0u; pass < smooth_passes; ++pass) {
        tmp_h[0] = target_h[0];
        tmp_h.back() = target_h.back();
        for (size_t i = 1u; i + 1u < target_h.size(); ++i) {
            tmp_h[i] = 0.25f * target_h[i - 1u] + 0.50f * target_h[i] + 0.25f * target_h[i + 1u];
        }
        target_h.swap(tmp_h);
    }

    if (sp.kind == SplineKind::River) {
        // River flows monotonically downhill from higher end to lower end, depressed by carve_depth_m
        const bool forward_downhill = (target_h.front() >= target_h.back());
        if (forward_downhill) {
            float running = target_h.front();
            for (size_t i = 0u; i < target_h.size(); ++i) {
                running = std::min(running, target_h[i]);
                target_h[i] = std::max(0.25f, running - sp.carve_depth_m);
            }
        } else {
            float running = target_h.back();
            for (size_t i = target_h.size(); i-- > 0u;) {
                running = std::min(running, target_h[i]);
                target_h[i] = std::max(0.25f, running - sp.carve_depth_m);
            }
        }
    } else if (sp.carve_depth_m > 0.0f) {
        for (float& hv : target_h) {
            hv = std::max(0.25f, hv - sp.carve_depth_m);
        }
    }

    res.sampled_points.reserve(poly_xz.size());
    float total_len = 0.0f;
    for (size_t i = 0u; i < poly_xz.size(); ++i) {
        res.sampled_points.push_back(Float3{poly_xz[i].x, target_h[i], poly_xz[i].y});
        if (i > 0u) {
            total_len += std::hypot(poly_xz[i].x - poly_xz[i - 1u].x,
                                    poly_xz[i].y - poly_xz[i - 1u].y);
        }
    }
    res.length_m = total_len;

    const uint32_t w = td.width();
    const uint32_t d = td.depth();
    const float cell_size = std::max(td.cell_size_x(), td.cell_size_z());
    const float influence_r = sp.half_width_m + sp.blend_width_m;
    const float excl_r = sp.half_width_m + sp.exclusion_margin_m + cell_size * 0.75f;
    const float scan_r = std::max(influence_r, excl_r);

    // Track per-vertex minimum distance & closest spline elevation (bounded local strip per segment)
    std::vector<float> min_dist(static_cast<size_t>(w) * d, 1e30f);
    std::vector<float> closest_h(static_cast<size_t>(w) * d, 0.0f);

    const Float3 org = td.origin();
    const float inv_cx = 1.0f / std::max(1e-5f, td.cell_size_x());
    const float inv_cz = 1.0f / std::max(1e-5f, td.cell_size_z());

    for (size_t i = 0u; i + 1u < res.sampled_points.size(); ++i) {
        const Float3 a = res.sampled_points[i];
        const Float3 b = res.sampled_points[i + 1u];
        const float min_wx = std::min(a.x, b.x) - scan_r;
        const float max_wx = std::max(a.x, b.x) + scan_r;
        const float min_wz = std::min(a.z, b.z) - scan_r;
        const float max_wz = std::max(a.z, b.z) + scan_r;

        const int32_t ix0 = std::clamp(static_cast<int32_t>(std::floor((min_wx - org.x) * inv_cx)), 0, static_cast<int32_t>(w) - 1);
        const int32_t ix1 = std::clamp(static_cast<int32_t>(std::ceil((max_wx - org.x) * inv_cx)), 0, static_cast<int32_t>(w) - 1);
        const int32_t iz0 = std::clamp(static_cast<int32_t>(std::floor((min_wz - org.z) * inv_cz)), 0, static_cast<int32_t>(d) - 1);
        const int32_t iz1 = std::clamp(static_cast<int32_t>(std::ceil((max_wz - org.z) * inv_cz)), 0, static_cast<int32_t>(d) - 1);

        for (int32_t iz = iz0; iz <= iz1; ++iz) {
            const float wz = org.z + static_cast<float>(iz) * td.cell_size_z();
            for (int32_t ix = ix0; ix <= ix1; ++ix) {
                const float wx = org.x + static_cast<float>(ix) * td.cell_size_x();
                float seg_t = 0.0f;
                const float dist = dist_point_to_segment_xz(
                    Float2{wx, wz}, Float2{a.x, a.z}, Float2{b.x, b.z}, seg_t);
                const size_t idx = static_cast<size_t>(iz) * w + static_cast<size_t>(ix);
                if (dist < min_dist[idx]) {
                    min_dist[idx] = dist;
                    closest_h[idx] = lerpf(a.y, b.y, seg_t);
                }
            }
        }
    }

    const uint8_t mask_bit = (sp.kind == SplineKind::River)
        ? static_cast<uint8_t>(ExclusionMaskBit::River)
        : static_cast<uint8_t>(ExclusionMaskBit::Road);

    for (uint32_t iz = 0u; iz < d; ++iz) {
        for (uint32_t ix = 0u; ix < w; ++ix) {
            const size_t idx = static_cast<size_t>(iz) * w + ix;
            const float dist = min_dist[idx];
            if (dist > scan_r) continue;

            if (dist <= excl_r) {
                exclusion_mask[idx] |= mask_bit;
            }

            if (dist <= influence_r) {
                float blend = 0.0f;
                if (dist <= sp.half_width_m) {
                    blend = 1.0f;
                } else if (sp.blend_width_m > 1e-4f) {
                    blend = 1.0f - smoothstep5((dist - sp.half_width_m) / sp.blend_width_m);
                }
                const float cur_h = td.height_at(ix, iz);
                float desired_h = closest_h[idx];
                if (sp.kind == SplineKind::River && dist <= sp.half_width_m && sp.carve_depth_m > 0.0f) {
                    const float u_bank = dist / std::max(0.1f, sp.half_width_m);
                    desired_h += sp.carve_depth_m * 0.35f * (u_bank * u_bank);
                }
                td.set_height_at(ix, iz, std::max(0.0f, lerpf(cur_h, desired_h, blend)));

                // Paint road or riverbed splatmap channels
                Float4 splat = td.splat_at(ix, iz);
                const float paint_t = (dist <= sp.half_width_m)
                    ? 0.92f
                    : (1.0f - smoothstep3((dist - sp.half_width_m) / std::max(1.0f, sp.blend_width_m * 0.65f))) * 0.65f;
                if (sp.kind == SplineKind::Road) {
                    // Packed warm dirt/gravel roadbed (channel 1 + subtle channel 2 stone)
                    splat.x = lerpf(splat.x, 0.04f, paint_t);
                    splat.y = lerpf(splat.y, 0.78f, paint_t);
                    splat.z = lerpf(splat.z, 0.18f, paint_t);
                    splat.w = lerpf(splat.w, 0.00f, paint_t);
                } else {
                    // Wet rocky riverbed + lush river valley banks
                    splat.x = lerpf(splat.x, (dist <= sp.half_width_m) ? 0.08f : 0.68f, paint_t);
                    splat.y = lerpf(splat.y, (dist <= sp.half_width_m) ? 0.24f : 0.18f, paint_t);
                    splat.z = lerpf(splat.z, (dist <= sp.half_width_m) ? 0.68f : 0.14f, paint_t);
                    splat.w = lerpf(splat.w, 0.00f, paint_t);
                    if (dist <= sp.half_width_m + sp.blend_width_m * 0.65f) {
                        biome_map[idx] = BiomeType::RiverValley;
                    }
                }
                write_normalized_splat(td, ix, iz, splat);
            }
        }
    }

    return res;
}

// ============================================================================
// Stage 3B: Settlement Plateau Flattening & Deterministic Layout
// ============================================================================

SettlementResult carve_and_layout_settlement(const SettlementSpec& s,
                                             const std::vector<CarvedSplineResult>& splines,
                                             terrain::TerrainData& td,
                                             std::vector<uint8_t>& exclusion_mask,
                                             uint64_t world_seed) {
    SettlementResult res{};
    res.name = s.name;
    res.center_xz = s.center_xz;
    res.radius_m = s.radius_m;
    res.blend_margin_m = s.blend_margin_m;
    res.exclusion_margin_m = s.exclusion_margin_m;
    res.plaza_radius_m = s.plaza_radius_m;

    const uint32_t w = td.width();
    const uint32_t d = td.depth();
    const Float3 org = td.origin();
    const float cell_size = std::max(td.cell_size_x(), td.cell_size_z());

    // Determine plateau elevation (median of inner samples unless explicit)
    float plat_h = s.target_elevation_m;
    if (!s.use_explicit_elevation) {
        std::vector<float> samples;
        const float sample_r = std::max(cell_size, s.radius_m * 0.5f);
        const int32_t ix0 = std::clamp(static_cast<int32_t>(std::floor((s.center_xz.x - sample_r - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
        const int32_t ix1 = std::clamp(static_cast<int32_t>(std::ceil((s.center_xz.x + sample_r - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
        const int32_t iz0 = std::clamp(static_cast<int32_t>(std::floor((s.center_xz.y - sample_r - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);
        const int32_t iz1 = std::clamp(static_cast<int32_t>(std::ceil((s.center_xz.y + sample_r - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);
        for (int32_t iz = iz0; iz <= iz1; ++iz) {
            const float wz = org.z + static_cast<float>(iz) * td.cell_size_z();
            for (int32_t ix = ix0; ix <= ix1; ++ix) {
                const float wx = org.x + static_cast<float>(ix) * td.cell_size_x();
                if (std::hypot(wx - s.center_xz.x, wz - s.center_xz.y) <= sample_r) {
                    samples.push_back(td.height_at(static_cast<uint32_t>(ix), static_cast<uint32_t>(iz)));
                }
            }
        }
        if (samples.empty()) {
            plat_h = td.sample_height(s.center_xz.x, s.center_xz.y);
        } else {
            std::sort(samples.begin(), samples.end());
            plat_h = samples[samples.size() / 2u];
        }
    }
    if (!std::isfinite(plat_h)) plat_h = 20.0f;
    res.plateau_elevation_m = plat_h;

    // Flat interior extends past radius_m by 1.75 * cell_size so EVERY triangle & vertex normal
    // inside d <= radius_m has exact 0.0 deg slope (strictly < 2 deg!).
    const float flat_r = s.radius_m + cell_size * 1.75f;
    const float outer_r = flat_r + s.blend_margin_m;
    const float excl_r = s.radius_m + s.exclusion_margin_m + cell_size * 0.75f;
    const float scan_r = std::max(outer_r, excl_r);

    const int32_t ix0 = std::clamp(static_cast<int32_t>(std::floor((s.center_xz.x - scan_r - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
    const int32_t ix1 = std::clamp(static_cast<int32_t>(std::ceil((s.center_xz.x + scan_r - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
    const int32_t iz0 = std::clamp(static_cast<int32_t>(std::floor((s.center_xz.y - scan_r - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);
    const int32_t iz1 = std::clamp(static_cast<int32_t>(std::ceil((s.center_xz.y + scan_r - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);

    for (int32_t iz = iz0; iz <= iz1; ++iz) {
        const float wz = org.z + static_cast<float>(iz) * td.cell_size_z();
        for (int32_t ix = ix0; ix <= ix1; ++ix) {
            const float wx = org.x + static_cast<float>(ix) * td.cell_size_x();
            const float dist = std::hypot(wx - s.center_xz.x, wz - s.center_xz.y);
            if (dist > scan_r) continue;

            const size_t idx = static_cast<size_t>(iz) * w + static_cast<size_t>(ix);
            if (dist <= excl_r) {
                exclusion_mask[idx] |= static_cast<uint8_t>(ExclusionMaskBit::SettlementInterior);
            }
            if (dist <= s.plaza_radius_m + cell_size * 0.5f) {
                exclusion_mask[idx] |= static_cast<uint8_t>(ExclusionMaskBit::SettlementPlaza);
            }

            if (dist <= flat_r) {
                td.set_height_at(static_cast<uint32_t>(ix), static_cast<uint32_t>(iz), plat_h);
            } else if (dist <= outer_r) {
                const float u = (dist - flat_r) / std::max(1.0f, s.blend_margin_m);
                const float cur_h = td.height_at(static_cast<uint32_t>(ix), static_cast<uint32_t>(iz));
                td.set_height_at(static_cast<uint32_t>(ix), static_cast<uint32_t>(iz),
                                 lerpf(plat_h, cur_h, smoothstep5(u)));
            }

            // Paint town plaza stone & ring roadway splats
            if (dist <= s.plaza_radius_m) {
                write_normalized_splat(td, static_cast<uint32_t>(ix), static_cast<uint32_t>(iz),
                                       Float4{0.02f, 0.28f, 0.70f, 0.0f});
            } else if (dist <= s.plaza_radius_m + s.ring_road_width_m) {
                write_normalized_splat(td, static_cast<uint32_t>(ix), static_cast<uint32_t>(iz),
                                       Float4{0.05f, 0.70f, 0.25f, 0.0f});
            } else if (dist <= s.radius_m) {
                Float4 sp = td.splat_at(static_cast<uint32_t>(ix), static_cast<uint32_t>(iz));
                sp.x = lerpf(sp.x, 0.28f, 0.55f);
                sp.y = lerpf(sp.y, 0.52f, 0.55f);
                sp.z = lerpf(sp.z, 0.20f, 0.55f);
                sp.w = lerpf(sp.w, 0.00f, 0.55f);
                write_normalized_splat(td, static_cast<uint32_t>(ix), static_cast<uint32_t>(iz), sp);
            }
        }
    }

    // Measure actual interior max slope across dense verification grid inside d <= radius_m
    float max_slope = 0.0f;
    const uint32_t probe_n = 24u;
    for (uint32_t pz = 0u; pz <= probe_n; ++pz) {
        for (uint32_t px = 0u; px <= probe_n; ++px) {
            const float ox = -s.radius_m + (2.0f * s.radius_m * static_cast<float>(px)) / static_cast<float>(probe_n);
            const float oz = -s.radius_m + (2.0f * s.radius_m * static_cast<float>(pz)) / static_cast<float>(probe_n);
            if (std::hypot(ox, oz) > s.radius_m) continue;
            const float wx = s.center_xz.x + ox;
            const float wz = s.center_xz.y + oz;
            if (!td.contains_local_xz(wx, wz)) continue;
            const Vec3 tn = td.sample_triangle_normal_local(wx, wz);
            const Vec3 vn = td.sample_normal_local(wx, wz);
            const float sd_t = degrees(std::acos(std::clamp(tn.y, -1.0f, 1.0f)));
            const float sd_v = degrees(std::acos(std::clamp(vn.y, -1.0f, 1.0f)));
            max_slope = std::max(max_slope, std::max(sd_t, sd_v));
        }
    }
    res.max_interior_slope_deg = max_slope;

    // Deterministic Town Layout
    PcgRng rng;
    rng.seed(world_seed ^ fnv1a_64(s.name) ^ static_cast<uint64_t>(s.seed_offset) * 0x9E3779B9ULL, 31u);

    struct Footprint {
        float x = 0.0f;
        float z = 0.0f;
        float r = 0.0f;
    };
    std::vector<Footprint> occupied;

    auto overlaps_road = [&](float wx, float wz, float pad) noexcept -> bool {
        for (const CarvedSplineResult& csr : splines) {
            if (csr.kind == SplineKind::Road) {
                if (min_dist_to_polyline_xz(Float2{wx, wz}, csr.sampled_points) <= csr.half_width_m + pad) {
                    return true;
                }
            }
        }
        return false;
    };

    // Like overlaps_road, for the real outline of a piece instead of a circle around its centre
    auto outline_on_road = [&](float wx, float wz, float yaw_rad, float size_x, float size_z) noexcept -> bool {
        return std::any_of(splines.begin(), splines.end(), [&](const CarvedSplineResult& csr) {
            return csr.kind == SplineKind::Road &&
                   min_dist_rect_to_polyline_xz(Float2{wx, wz}, yaw_rad, Float2{size_x * 0.5f, size_z * 0.5f},
                                                csr.sampled_points) <= csr.half_width_m + 0.25f;
        });
    };

    auto overlaps_occupied = [&](float wx, float wz, float r) noexcept -> bool {
        for (const Footprint& fp : occupied) {
            if (std::hypot(wx - fp.x, wz - fp.z) < (fp.r + r + 1.5f)) {
                return true;
            }
        }
        return false;
    };

    auto stamp_building_mask = [&](float wx, float wz, float br) noexcept {
        const int32_t bx0 = std::clamp(static_cast<int32_t>(std::floor((wx - br - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
        const int32_t bx1 = std::clamp(static_cast<int32_t>(std::ceil((wx + br - org.x) / td.cell_size_x())), 0, static_cast<int32_t>(w) - 1);
        const int32_t bz0 = std::clamp(static_cast<int32_t>(std::floor((wz - br - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);
        const int32_t bz1 = std::clamp(static_cast<int32_t>(std::ceil((wz + br - org.z) / td.cell_size_z())), 0, static_cast<int32_t>(d) - 1);
        for (int32_t bz = bz0; bz <= bz1; ++bz) {
            for (int32_t bx = bx0; bx <= bx1; ++bx) {
                exclusion_mask[static_cast<size_t>(bz) * w + static_cast<size_t>(bx)] |=
                    static_cast<uint8_t>(ExclusionMaskBit::SettlementBuilding);
            }
        }
    };

    // The model for the n-th piece of a kind, if the town has a kit with one. Several take turns.
    auto kit_piece = [&](SettlementSlotKind kind, uint32_t n) noexcept -> const SettlementKitPiece* {
        const auto is_kind = [kind](const SettlementKitPiece& p) noexcept { return p.kind == kind; };
        const auto total = static_cast<uint32_t>(std::count_if(s.kit.begin(), s.kit.end(), is_kind));
        if (total == 0u) return nullptr;
        uint32_t skip = n % total;
        for (const SettlementKitPiece& p : s.kit) {
            if (is_kind(p) && skip-- == 0u) return &p;
        }
        return nullptr;
    };
    // Gives a slot a model of the given size, standing on the town's ground.
    auto use_piece = [&](SettlementSlot& slot, const SettlementKitPiece& piece, Float3 size) {
        slot.prefab_uri = piece.prefab;
        slot.prefab_size = piece.size;
        slot.size = size;
        slot.position.y = plat_h + size.y * 0.5f;
    };
    const auto scaled = [](Float3 size, float by) noexcept { return Float3{size.x * by, size.y * by, size.z * by}; };
    // Small towns get smaller models, like they get smaller boxes.
    const float town_scale = std::clamp(s.radius_m / 30.0f, 0.35f, 1.0f);

    // 1. Plaza Center monument/well
    {
        SettlementSlot plaza{};
        plaza.name = s.name + "_PlazaCenter";
        plaza.kind = SettlementSlotKind::PlazaCenter;
        plaza.position = Float3{s.center_xz.x, plat_h + 1.25f, s.center_xz.y};
        plaza.size = Float3{3.6f, 2.5f, 3.6f};
        plaza.mesh_uri = "proc://cylinder";
        plaza.albedo = Float4{0.62f, 0.60f, 0.56f, 1.0f};
        plaza.roughness = 0.72f;
        if (const SettlementKitPiece* piece = kit_piece(SettlementSlotKind::PlazaCenter, 0u)) {
            use_piece(plaza, *piece, scaled(piece->size, town_scale));
        }
        occupied.push_back(Footprint{s.center_xz.x, s.center_xz.y,
                                     std::max(3.2f, 0.55f * std::hypot(plaza.size.x, plaza.size.z))});
        res.slots.push_back(std::move(plaza));
    }

    // 2. Town Hall overlooking the plaza (UB-safe clamping for all valid radius_m >= 5m)
    {
        const float hall_r_max = std::max(1.5f, s.radius_m * 0.72f);
        const float hall_r_min = std::min(1.5f, hall_r_max);
        const float hall_r_pref = s.plaza_radius_m + s.ring_road_width_m + std::min(8.5f, s.radius_m * 0.22f);
        const float hall_r = std::clamp(hall_r_pref, hall_r_min, hall_r_max);
        const float hx = s.center_xz.x;
        const float hz = s.center_xz.y - hall_r;
        const SettlementKitPiece* piece = kit_piece(SettlementSlotKind::TownHall, 0u);
        const Float3 hall_sz = scaled(piece ? piece->size : Float3{12.0f, 8.5f, 9.0f}, town_scale);
        SettlementSlot hall{};
        hall.name = s.name + "_TownHall";
        hall.kind = SettlementSlotKind::TownHall;
        hall.position = Float3{hx, plat_h + hall_sz.y * 0.5f, hz};
        hall.yaw_rad = 0.0f;
        hall.size = hall_sz;
        hall.mesh_uri = "proc://cube";
        hall.albedo = Float4{0.72f, 0.66f, 0.56f, 1.0f};
        hall.roughness = 0.74f;
        if (piece) use_piece(hall, *piece, hall_sz);
        res.slots.push_back(std::move(hall));
        const float hall_reach = std::max(8.0f * town_scale, 0.55f * std::hypot(hall_sz.x, hall_sz.z));
        occupied.push_back(Footprint{hx, hz, hall_reach});
        stamp_building_mask(hx, hz, hall_reach + 0.5f * town_scale);
    }

    // 3. Houses & Market Stalls arranged around concentric rings outside the ring road
    const float r_hi = std::max(2.0f, s.radius_m - std::min(10.0f, s.radius_m * 0.25f));
    const float r_lo = std::min(std::max(1.5f, s.plaza_radius_m * 0.55f), r_hi);
    const float inner_ring = std::clamp(s.plaza_radius_m + s.ring_road_width_m + std::min(7.5f, s.radius_m * 0.20f), r_lo, r_hi);
    const float outer_ring = std::max(inner_ring, r_hi);
    const float bldg_scale = std::clamp(s.radius_m / 24.0f, 0.40f, 1.0f);
    uint32_t placed_buildings = 0u;
    uint32_t placed_stalls = 0u;
    bool stalls_fit = true;
    for (uint32_t attempt = 0u; placed_buildings < s.building_count; ++attempt) {
        if (attempt >= s.building_count * 12u) {
            // Out of attempts. If a stall without a place on the plaza used them up, go on with houses only.
            if (!stalls_fit || placed_buildings % 4u != 3u) break;
            stalls_fit = false;
            attempt = 0u;
        }
        const bool is_stall = stalls_fit && (placed_buildings % 4u == 3u);
        const float ring_t = (attempt < s.building_count * 6u) ? 0.15f : 0.75f;
        const float raw_rad = is_stall
            ? (s.plaza_radius_m * 0.68f)
            : (lerpf(inner_ring, outer_ring, ring_t) + rng.next_range(-3.0f * bldg_scale, 3.0f * bldg_scale));
        const float rad = std::clamp(raw_rad, r_lo, r_hi);
        const float ang = (static_cast<float>(attempt) * 2.3999632f) + rng.next_range(-0.12f, 0.12f);
        const float bx = s.center_xz.x + std::cos(ang) * rad;
        const float bz = s.center_xz.y + std::sin(ang) * rad;
        float bw = (is_stall ? rng.next_range(3.0f, 4.2f) : rng.next_range(5.5f, 8.5f)) * bldg_scale;
        float bh = (is_stall ? rng.next_range(2.6f, 3.2f) : rng.next_range(4.2f, 7.2f)) * bldg_scale;
        float bd = (is_stall ? rng.next_range(2.6f, 3.4f) : rng.next_range(5.0f, 7.5f)) * bldg_scale;
        const SettlementSlotKind kind = is_stall ? SettlementSlotKind::MarketStall : SettlementSlotKind::House;
        const SettlementKitPiece* piece = kit_piece(kind, is_stall ? placed_stalls : placed_buildings - placed_stalls);
        if (piece) { // a model keeps its proportions, and its doors a size people fit through
            const float smallest = is_stall ? 3.0f : 5.5f;
            const float largest = is_stall ? 4.2f : 8.5f;
            const float vary = 0.94f + 0.12f * (bw / bldg_scale - smallest) / (largest - smallest);
            const Float3 size = scaled(piece->size, bldg_scale * vary);
            bw = size.x;
            bh = size.y;
            bd = size.z;
        }
        const float fp_r = 0.55f * std::hypot(bw, bd);

        if (overlaps_occupied(bx, bz, fp_r)) continue;
        const float yaw = std::atan2(s.center_xz.x - bx, s.center_xz.y - bz); // the front faces the plaza
        if (!is_stall && outline_on_road(bx, bz, yaw, bw, bd)) continue;

        SettlementSlot slot{};
        slot.name = std::format("{}_{}_{}", s.name, is_stall ? "Market" : "House", placed_buildings);
        slot.kind = kind;
        slot.position = Float3{bx, plat_h + bh * 0.5f, bz};
        slot.yaw_rad = yaw;
        slot.size = Float3{bw, bh, bd};
        slot.mesh_uri = "proc://cube";
        slot.albedo = is_stall
            ? Float4{0.68f, 0.34f, 0.22f, 1.0f}
            : Float4{rng.next_range(0.56f, 0.74f), rng.next_range(0.48f, 0.64f), rng.next_range(0.38f, 0.52f), 1.0f};
        slot.roughness = 0.80f;
        if (piece) use_piece(slot, *piece, Float3{bw, bh, bd});
        res.slots.push_back(std::move(slot));
        occupied.push_back(Footprint{bx, bz, fp_r});
        stamp_building_mask(bx, bz, fp_r + 1.5f);
        ++placed_buildings;
        if (is_stall) ++placed_stalls;
    }

    // 4. Town wall: a closed ring of straight pieces that opens only where a road passes. Each opening gets a tower on
    // either side and a gate that spans the road. Towers also stand at the quarters of the ring.
    if (s.wall_segment_count > 0u) {
        const float wall_r_hi = std::max(2.0f, s.radius_m - std::min(4.5f, s.radius_m * 0.15f));
        const float wall_r = std::min(std::max(s.plaza_radius_m + 1.0f, wall_r_hi), s.radius_m - 0.5f);
        // A wall model keeps about its own length and sets the number of pieces. With fewer than eight the straight walls
        // would cut off parts of the town.
        const SettlementKitPiece* wall_model = kit_piece(SettlementSlotKind::WallSegment, 0u);
        const SettlementKitPiece* tower_model = kit_piece(SettlementSlotKind::Watchtower, 0u);
        const uint32_t ring_pieces = std::clamp(
            wall_model ? static_cast<uint32_t>(std::lround(kTwoPi * wall_r / (wall_model->size.z * town_scale)))
                       : s.wall_segment_count,
            8u, 256u);
        const float piece_arc = kTwoPi / static_cast<float>(ring_pieces);
        const float tower_w = tower_model ? std::max(tower_model->size.x, tower_model->size.z) * town_scale
                                          : std::min(4.2f, std::max(1.0f, 0.6f * piece_arc * wall_r));
        const float tower_h = std::max(6.5f, 9.0f * tower_w / 4.2f);
        constexpr float kWallHeight = 4.2f;
        constexpr float kGateHeight = 2.2f;

        uint32_t towers = 0u;
        uint32_t walls = 0u;
        uint32_t gates = 0u;
        // Places a piece whose long side follows the ring at angle `ang`, `radius` away from the centre.
        auto add_ring_piece = [&](SettlementSlotKind kind, std::string_view label, uint32_t& count, float ang,
                                  float radius, float center_y, Float3 size, Float4 albedo) {
            SettlementSlot ws{};
            ws.name = std::format("{}_{}_{}", s.name, label, count);
            ws.kind = kind;
            ws.position = Float3{s.center_xz.x + std::cos(ang) * radius, center_y,
                                 s.center_xz.y + std::sin(ang) * radius};
            ws.yaw_rad = -ang; // turning about +Y by -ang lays the piece's x axis along the line from the centre
            ws.size = size;
            ws.mesh_uri = "proc://cube";
            ws.albedo = albedo;
            ws.roughness = 0.82f;
            if (const SettlementKitPiece* piece = kit_piece(kind, count)) {
                // Only the length of a wall or gate is fitted to its place.
                Float3 own = scaled(piece->size, town_scale);
                if (kind != SettlementSlotKind::Watchtower) own.z = size.z;
                use_piece(ws, *piece, own);
            }
            stamp_building_mask(ws.position.x, ws.position.z, 0.5f * std::max(size.x, size.z) + 1.5f);
            res.slots.push_back(std::move(ws));
            ++count;
        };
        auto add_tower = [&](float ang) {
            add_ring_piece(SettlementSlotKind::Watchtower, "Watchtower", towers, ang, wall_r, plat_h + tower_h * 0.5f,
                           Float3{tower_w, tower_h, tower_w}, Float4{0.48f, 0.49f, 0.52f, 1.0f});
        };
        // Fills the arc from a0 to a1 with equal wall pieces.
        auto add_walls = [&](float a0, float a1, bool whole_ring) {
            const uint32_t n = std::max(1u, static_cast<uint32_t>(std::ceil((a1 - a0) / piece_arc - 0.25f)));
            const float step = (a1 - a0) / static_cast<float>(n);
            const uint32_t tower_every = std::max(2u, ring_pieces / 4u);
            for (uint32_t k = 0u; k < n; ++k) {
                const float from = a0 + step * static_cast<float>(k);
                if (k % tower_every == 0u && (k > 0u || whole_ring)) add_tower(from);
                // The extra length closes the wedge between two pieces on the outside of the ring.
                const SettlementKitPiece* piece = kit_piece(SettlementSlotKind::WallSegment, walls);
                const float thickness = piece ? piece->size.x * town_scale : 1.8f;
                const float length = 2.0f * wall_r * std::sin(step * 0.5f) + thickness * std::tan(step * 0.5f);
                add_ring_piece(SettlementSlotKind::WallSegment, "Wall", walls, from + step * 0.5f,
                               wall_r * std::cos(step * 0.5f), plat_h + kWallHeight * 0.5f,
                               Float3{thickness, kWallHeight, length}, Float4{0.54f, 0.52f, 0.48f, 1.0f});
            }
        };

        // Find the stretches of the ring where a road is in the way, about every half metre.
        const int32_t probes = std::max(64, static_cast<int32_t>(std::ceil(kTwoPi * wall_r / 0.5f)));
        const float probe_arc = kTwoPi / static_cast<float>(probes);
        const auto at = [&](int32_t i) noexcept { return static_cast<size_t>((i % probes + probes) % probes); };
        std::vector<uint8_t> road_here(static_cast<size_t>(probes), 0u);
        for (int32_t i = 0; i < probes; ++i) {
            const float ang = probe_arc * static_cast<float>(i);
            for (const float across : {-0.5f, 0.0f, 0.5f}) {
                const float r = wall_r + across * (tower_w + 0.5f);
                if (overlaps_road(s.center_xz.x + std::cos(ang) * r, s.center_xz.y + std::sin(ang) * r, 0.75f)) {
                    road_here[at(i)] = 1u;
                }
            }
        }
        // A free stretch too short for its two towers becomes part of the opening.
        const int32_t shortest = static_cast<int32_t>(std::ceil(2.5f * tower_w / (probe_arc * wall_r)));
        const int32_t first_road = static_cast<int32_t>(
            std::find(road_here.begin(), road_here.end(), uint8_t{1u}) - road_here.begin());
        for (int32_t i = first_road; i < first_road + probes && first_road < probes;) {
            int32_t end = i;
            while (end < first_road + probes && road_here[at(end)] == 0u) ++end;
            if (end > i && end - i < shortest) {
                for (int32_t k = i; k < end; ++k) road_here[at(k)] = 1u;
            }
            i = std::max(end, i + 1);
        }

        if (first_road == probes) {
            add_walls(0.0f, kTwoPi, true);
        } else {
            const float tower_arc = 0.5f * tower_w / wall_r;
            // Walk once around, starting at a probe with a road whose predecessor is free (or anywhere if none is).
            int32_t start = first_road;
            while (start > first_road - probes && road_here[at(start - 1)] != 0u) --start;
            for (int32_t i = start; i < start + probes;) {
                int32_t road_end = i;
                while (road_end < start + probes && road_here[at(road_end)] != 0u) ++road_end;
                if (road_end - i >= probes) break; // the road covers the whole ring: no wall at all
                int32_t free_end = road_end;
                while (free_end < start + probes && road_here[at(free_end)] == 0u) ++free_end;

                const float gate_from = probe_arc * static_cast<float>(i - 1) - tower_arc;
                const float gate_to = probe_arc * static_cast<float>(road_end) + tower_arc;
                const float next_gate = probe_arc * static_cast<float>(free_end - 1) - tower_arc;
                const float half_opening = 0.5f * (gate_to - gate_from);
                const float span = 2.0f * wall_r * std::sin(std::min(half_opening, 0.5f * kPi));
                add_tower(gate_from);
                add_tower(gate_to);
                if (half_opening < 0.5f * kPi && span <= 60.0f) { // otherwise a road runs along the wall
                    add_ring_piece(SettlementSlotKind::Gate, "Gate", gates, 0.5f * (gate_from + gate_to),
                                   wall_r * std::cos(half_opening), plat_h + tower_h - kGateHeight * 0.5f,
                                   Float3{0.7f * tower_w, kGateHeight, span}, Float4{0.46f, 0.36f, 0.26f, 1.0f});
                }
                add_walls(gate_to, next_gate, false);
                i = free_end;
            }
        }
    }

    // 5. Town Lanterns around plaza & ring roadway
    if (s.lantern_count > 0u) {
        const float lan_r_hi = std::max(1.5f, s.radius_m - 1.5f);
        const float lan_r = std::clamp(s.plaza_radius_m + 1.5f, std::min(1.5f, lan_r_hi), lan_r_hi);
        for (uint32_t li = 0u; li < s.lantern_count; ++li) {
            const float ang = (kTwoPi * static_cast<float>(li)) / static_cast<float>(s.lantern_count);
            const float lx = s.center_xz.x + std::cos(ang) * lan_r;
            const float lz = s.center_xz.y + std::sin(ang) * lan_r;
            SettlementSlot lan{};
            lan.name = std::format("{}_Lantern_{}", s.name, li);
            lan.kind = SettlementSlotKind::Lantern;
            lan.position = Float3{lx, plat_h + 1.8f, lz};
            lan.yaw_rad = ang;
            lan.size = Float3{0.45f, 3.6f, 0.45f};
            lan.mesh_uri = "proc://cylinder";
            lan.albedo = Float4{0.98f, 0.82f, 0.42f, 1.0f};
            lan.roughness = 0.35f;
            lan.emissive = 2.4f;
            lan.emissive_color = Float3{1.0f, 0.78f, 0.35f};
            if (const SettlementKitPiece* piece = kit_piece(SettlementSlotKind::Lantern, li)) {
                use_piece(lan, *piece, scaled(piece->size, town_scale));
                lan.yaw_rad = std::atan2(s.center_xz.x - lx, s.center_xz.y - lz); // its arm reaches over the plaza
            }
            res.slots.push_back(std::move(lan));
        }
    }

    // 6. NPC Spawn Anchors on walkable plaza/ring roadway outside buildings
    if (s.npc_spawn_count > 0u) {
        const float npc_r_hi = std::max(1.5f, s.radius_m - 1.5f);
        const float npc_r = std::clamp(s.plaza_radius_m + s.ring_road_width_m * 0.45f, std::min(1.5f, npc_r_hi), npc_r_hi);
        uint32_t placed_npcs = 0u;
        for (uint32_t ni = 0u; ni < s.npc_spawn_count * 4u && placed_npcs < s.npc_spawn_count; ++ni) {
            const float ang = (kTwoPi * static_cast<float>(ni)) / static_cast<float>(std::max(1u, s.npc_spawn_count)) + 0.25f;
            const float nx = s.center_xz.x + std::cos(ang) * npc_r;
            const float nz = s.center_xz.y + std::sin(ang) * npc_r;
            if (overlaps_occupied(nx, nz, 1.0f)) continue;
            SettlementSlot npc{};
            npc.name = std::format("{}_NpcSpawn_{}", s.name, placed_npcs);
            npc.kind = SettlementSlotKind::NpcSpawn;
            npc.position = Float3{nx, plat_h + 0.9f, nz};
            npc.yaw_rad = std::atan2(s.center_xz.x - nx, s.center_xz.y - nz);
            npc.size = Float3{0.6f, 1.8f, 0.6f};
            npc.mesh_uri = "proc://capsule";
            npc.albedo = Float4{0.28f, 0.56f, 0.78f, 1.0f};
            npc.roughness = 0.62f;
            res.slots.push_back(std::move(npc));
            ++placed_npcs;
        }
    }

    return res;
}

// ============================================================================
// Stage 4: Biome-Driven Spatial-Hash Bridson Poisson-Disc Scatter
// ============================================================================

struct SpatialCellKey {
    int32_t gx = 0;
    int32_t gz = 0;
    bool operator==(const SpatialCellKey&) const = default;
};

struct SpatialCellKeyHash {
    [[nodiscard]] size_t operator()(const SpatialCellKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.gx)) << 32u) |
                     static_cast<uint64_t>(static_cast<uint32_t>(k.gz));
        h ^= (h >> 33u);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33u);
        return static_cast<size_t>(h);
    }
};

[[nodiscard]] bool biome_allowed(const ScatterRuleSpec& rule, BiomeType b) noexcept {
    if (rule.allowed_biomes.empty()) return true;
    for (BiomeType ab : rule.allowed_biomes) {
        if (ab == b) return true;
    }
    return false;
}

void run_poisson_scatter(PcgEnvironmentResult& env) {
    const PcgEnvironmentSpec& spec = env.spec;
    const terrain::TerrainData& td = *env.terrain;
    auto fd = std::make_shared<terrain::FoliageData>();

    const float half_w = spec.world_size_m * 0.5f;
    const float margin = std::min(4.0f, spec.world_size_m * 0.01f);
    const float min_wx = -half_w + margin;
    const float max_wx = half_w - margin;
    const float min_wz = -half_w + margin;
    const float max_wz = half_w - margin;

    uint64_t uid_counter = 1ULL;
    uint32_t total_emitted = 0u;

    for (size_t ri = 0u; ri < spec.scatter_rules.size(); ++ri) {
        const ScatterRuleSpec& rule = spec.scatter_rules[ri];
        terrain::FoliageLayerDesc ldesc{};
        ldesc.name = rule.name;
        ldesc.mesh_uri = rule.mesh_uri;
        ldesc.albedo_tex_uri = rule.albedo_tex_uri;
        ldesc.albedo = rule.albedo;
        ldesc.roughness = rule.roughness;
        ldesc.metallic = rule.metallic;
        ldesc.placement_mode = terrain::FoliagePlacementMode::PoissonDisk;
        ldesc.min_spacing_m = rule.min_spacing_m;
        ldesc.density_scale = rule.density;
        ldesc.min_height = rule.min_height_m;
        ldesc.max_height = rule.max_height_m;
        ldesc.max_slope_deg = rule.max_slope_deg;
        ldesc.min_scale = rule.min_scale;
        ldesc.max_scale = rule.max_scale;
        ldesc.align_to_normal_weight = rule.align_to_normal;
        ldesc.wind_strength = rule.wind_strength;
        ldesc.wind_frequency = rule.wind_frequency;
        ldesc.cull_distance_m = rule.cull_distance_m;
        ldesc.seed = static_cast<uint32_t>((spec.seed ^ (static_cast<uint64_t>(ri) * 2654435761ULL) ^ rule.seed_offset) & 0xFFFFFFFFULL);
        ldesc.max_instances = rule.max_instances;
        ldesc.cast_shadows = rule.cast_shadows;
        ldesc.double_sided = rule.double_sided;
        ldesc.visible = true;

        auto& flayer = fd->add_layer(std::move(ldesc));
        const uint32_t rule_cap = std::min(rule.max_instances,
                                           (total_emitted < kMaxPcgTotalScatterInstances)
                                               ? (kMaxPcgTotalScatterInstances - total_emitted)
                                               : 0u);
        if (rule_cap == 0u) continue;

        PcgRng rng;
        rng.seed(spec.seed ^ fnv1a_64(rule.name) ^ (static_cast<uint64_t>(ri + 1u) * 0x9E3779B97F4A7C15ULL) ^ rule.seed_offset,
                 static_cast<uint64_t>(ri + 11u));

        const float min_r = std::max(0.25f, rule.min_spacing_m);
        const float min_r2 = min_r * min_r;
        const float cell_sz = min_r * 0.70710678f; // r / sqrt(2)
        const float inv_cell = 1.0f / cell_sz;

        std::unordered_map<SpatialCellKey, std::vector<uint32_t>, SpatialCellKeyHash> grid;
        std::vector<Float2> accepted_xz;
        accepted_xz.reserve(std::min<uint32_t>(rule_cap, 4096u));

        auto to_cell = [&](float x, float z) noexcept -> SpatialCellKey {
            return SpatialCellKey{
                static_cast<int32_t>(std::floor((x + half_w) * inv_cell)),
                static_cast<int32_t>(std::floor((z + half_w) * inv_cell))
            };
        };

        auto spacing_ok = [&](float x, float z) noexcept -> bool {
            const SpatialCellKey ck = to_cell(x, z);
            for (int32_t dz = -2; dz <= 2; ++dz) {
                for (int32_t dx = -2; dx <= 2; ++dx) {
                    auto it = grid.find(SpatialCellKey{ck.gx + dx, ck.gz + dz});
                    if (it == grid.end()) continue;
                    for (uint32_t idx : it->second) {
                        const float ox = accepted_xz[idx].x - x;
                        const float oz = accepted_xz[idx].y - z;
                        if (ox * ox + oz * oz < min_r2) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        auto emit_instance = [&](float wx, float wz, float wy, Vec3 nrm, BiomeType biome) {
            const uint32_t local_idx = static_cast<uint32_t>(accepted_xz.size());
            accepted_xz.push_back(Float2{wx, wz});
            grid[to_cell(wx, wz)].push_back(local_idx);

            const float yaw = rng.next_range(0.0f, kTwoPi);
            const Quat rot = build_slope_aligned_rotation(nrm, rule.align_to_normal, yaw);
            const float sc = rng.next_range(rule.min_scale, rule.max_scale);
            const float wp = rng.next_range(0.0f, kTwoPi);
            const float shade = rng.next_range(0.84f, 1.08f);
            const float warm = rng.next_range(-0.04f, 0.05f);
            const uint32_t col = pack_rgba8(
                std::clamp(shade + warm, 0.0f, 1.0f),
                std::clamp(shade, 0.0f, 1.0f),
                std::clamp(shade - warm * 0.5f, 0.0f, 1.0f),
                1.0f);
            const uint64_t uid = uid_counter++;

            PcgScatterInstance psi{};
            psi.rule_index = static_cast<uint32_t>(ri);
            psi.category = rule.category;
            psi.biome = biome;
            psi.position = Float3{wx, wy, wz};
            psi.rotation = rot;
            psi.scale = sc;
            psi.wind_phase = wp;
            psi.color_rgba8 = col;
            psi.instance_uid = uid;
            env.scatter_instances.push_back(psi);

            terrain::FoliageInstance fi{};
            fi.position = psi.position;
            fi.rotation = psi.rotation;
            fi.scale = psi.scale;
            fi.wind_phase = psi.wind_phase;
            fi.color_rgba8 = psi.color_rgba8;
            fi.layer_index = static_cast<uint32_t>(ri);
            fi.instance_uid = uid;
            flayer.instances.push_back(fi);

            ++env.scatter_counts_by_category[static_cast<size_t>(rule.category)];
            ++total_emitted;
        };

        if (rule.category == ScatterCategory::RoadsideLantern) {
            // Place roadside lanterns cleanly along road shoulders outside roadbed, rivers, and settlements
            for (const CarvedSplineResult& csr : env.carved_splines) {
                if (csr.kind != SplineKind::Road || csr.sampled_points.size() < 2u) continue;
                float accum = min_r * 0.5f;
                bool side_right = true;
                for (size_t pi = 1u; pi < csr.sampled_points.size() && accepted_xz.size() < rule_cap; ++pi) {
                    const Float3 a = csr.sampled_points[pi - 1u];
                    const Float3 b = csr.sampled_points[pi];
                    const float seg_len = std::hypot(b.x - a.x, b.z - a.z);
                    if (seg_len <= 1e-4f) continue;
                    accum += seg_len;
                    if (accum < min_r) continue;
                    accum = 0.0f;
                    const float tx = (b.x - a.x) / seg_len;
                    const float tz = (b.z - a.z) / seg_len;
                    const float nx = side_right ? -tz : tz;
                    const float nz = side_right ? tx : -tx;
                    side_right = !side_right;

                    const float offset = csr.half_width_m + csr.exclusion_margin_m + 1.5f;
                    const float wx = b.x + nx * offset;
                    const float wz = b.z + nz * offset;
                    if (wx < min_wx || wx > max_wx || wz < min_wz || wz > max_wz) continue;
                    if (rule.respect_exclusion_mask && env.is_point_strictly_excluded(wx, wz, true)) continue;
                    if (!spacing_ok(wx, wz)) continue;
                    const float wy = td.sample_height(wx, wz);
                    if (!std::isfinite(wy) || wy < rule.min_height_m || wy > rule.max_height_m) continue;
                    const Vec3 nrm = td.sample_normal(wx, wz);
                    const float sdeg = degrees(std::acos(std::clamp(nrm.y, -1.0f, 1.0f)));
                    if (sdeg < rule.min_slope_deg || sdeg > rule.max_slope_deg) continue;
                    emit_instance(wx, wz, wy, nrm, env.biome_at_world(wx, wz));
                }
            }
            continue;
        }

        // Standard multi-seed Bridson Poisson-disc sampler with strict biome/slope/height/exclusion/noise filtering
        auto try_candidate = [&](float wx, float wz, bool& out_accepted) {
            out_accepted = false;
            if (accepted_xz.size() >= rule_cap) return;
            if (wx < min_wx || wx > max_wx || wz < min_wz || wz > max_wz) return;
            if (rule.respect_exclusion_mask && env.is_point_strictly_excluded(wx, wz, false)) return;
            const BiomeType biome = env.biome_at_world(wx, wz);
            if (!biome_allowed(rule, biome)) return;
            const float wy = td.sample_height(wx, wz);
            if (!std::isfinite(wy) || wy < rule.min_height_m || wy > rule.max_height_m) return;
            const Vec3 nrm = td.sample_normal(wx, wz);
            const float slope_deg = degrees(std::acos(std::clamp(nrm.y, -1.0f, 1.0f)));
            if (slope_deg < rule.min_slope_deg || slope_deg > rule.max_slope_deg) return;
            if (rule.density_noise_freq > 1e-6f && rule.density_noise_threshold > 0.0f) {
                const float dn = fbm_2d(wx * rule.density_noise_freq, wz * rule.density_noise_freq,
                                        3u, 2.0f, 0.5f, spec.seed ^ (static_cast<uint64_t>(ri) * 7919ULL) ^ 0x55AA1234ULL);
                if (dn < rule.density_noise_threshold) return;
            }
            if (rule.density < 0.9999f && rng.next_f32() > rule.density) return;
            if (!spacing_ok(wx, wz)) return;

            emit_instance(wx, wz, wy, nrm, biome);
            out_accepted = true;
        };

        const float seed_step = std::max(min_r * 1.6f, spec.world_size_m / 64.0f);
        const uint32_t seed_cols = std::clamp(static_cast<uint32_t>(std::ceil(spec.world_size_m / seed_step)), 4u, 64u);
        const float actual_step = spec.world_size_m / static_cast<float>(seed_cols);

        std::vector<uint32_t> active;
        active.reserve(512u);
        const uint32_t max_bridson_pops = std::min<uint32_t>(rule_cap * 4u + 1024u, 200000u);
        uint32_t total_pops = 0u;

        for (uint32_t sz = 0u; sz < seed_cols && accepted_xz.size() < rule_cap && total_pops < max_bridson_pops; ++sz) {
            for (uint32_t sx = 0u; sx < seed_cols && accepted_xz.size() < rule_cap && total_pops < max_bridson_pops; ++sx) {
                const float cand_x = -half_w + (static_cast<float>(sx) + rng.next_range(0.15f, 0.85f)) * actual_step;
                const float cand_z = -half_w + (static_cast<float>(sz) + rng.next_range(0.15f, 0.85f)) * actual_step;
                bool ok = false;
                try_candidate(cand_x, cand_z, ok);
                if (!ok) continue;

                active.push_back(static_cast<uint32_t>(accepted_xz.size() - 1u));
                while (!active.empty() && accepted_xz.size() < rule_cap && total_pops < max_bridson_pops) {
                    ++total_pops;
                    const uint32_t pick = rng.next_bounded(static_cast<uint32_t>(active.size()));
                    const Float2 base = accepted_xz[active[pick]];
                    bool spawned = false;
                    constexpr uint32_t kBridsonTrials = 16u;
                    for (uint32_t k = 0u; k < kBridsonTrials && accepted_xz.size() < rule_cap; ++k) {
                        const float ang = rng.next_range(0.0f, kTwoPi);
                        const float dist = rng.next_range(min_r, min_r * 2.0f);
                        bool cok = false;
                        try_candidate(base.x + std::cos(ang) * dist, base.y + std::sin(ang) * dist, cok);
                        if (cok) {
                            active.push_back(static_cast<uint32_t>(accepted_xz.size() - 1u));
                            spawned = true;
                            break;
                        }
                    }
                    if (!spawned) {
                        active[pick] = active.back();
                        active.pop_back();
                    }
                }
            }
        }
    }

    fd->sync_next_uid();
    fd->bump_revision();
    env.foliage = std::move(fd);

    // Self-audit zero exclusion violations across all generated scatter instances
    uint32_t violations = 0u;
    for (const PcgScatterInstance& inst : env.scatter_instances) {
        const ScatterRuleSpec& rule = env.spec.scatter_rules[inst.rule_index];
        if (!rule.respect_exclusion_mask) continue;
        const bool allow_edge = (inst.category == ScatterCategory::RoadsideLantern);
        if (env.is_point_strictly_excluded(inst.position.x, inst.position.z, allow_edge)) {
            ++violations;
        }
    }
    env.excluded_scatter_violations = violations;
}

// ============================================================================
// Stage 5: Canonical FNV-1a + SHA-256 Content Hashing
// ============================================================================

PcgContentHashes compute_pcg_content_hashes(const PcgEnvironmentResult& env) {
    PcgContentHashes out{};
    assets::Sha256Hasher sha;

    // 1. Heightmap hash
    uint64_t h_height = kFnv1a64OffsetBasis;
    if (env.terrain && env.terrain->is_valid()) {
        mix_u32(h_height, &sha, env.terrain->width());
        mix_u32(h_height, &sha, env.terrain->depth());
        mix_f32(h_height, &sha, env.terrain->world_size_x());
        mix_f32(h_height, &sha, env.terrain->world_size_z());
        for (float v : env.terrain->heights()) {
            mix_f32(h_height, &sha, v);
        }
    }
    out.heightmap_fnv1a = h_height;

    // 2. Splatmap hash
    uint64_t h_splat = kFnv1a64OffsetBasis;
    if (env.terrain && env.terrain->is_valid()) {
        const auto& sp = env.terrain->splat();
        mix_u32(h_splat, &sha, static_cast<uint32_t>(sp.size()));
        if (!sp.empty()) {
            h_splat = hash_bytes(sp.data(), sp.size(), h_splat);
            sha.update(sp.data(), sp.size());
        }
    }
    out.splatmap_fnv1a = h_splat;

    // 3. Biome map hash
    uint64_t h_biome = kFnv1a64OffsetBasis;
    mix_u32(h_biome, &sha, static_cast<uint32_t>(env.biome_map.size()));
    for (BiomeType b : env.biome_map) {
        mix_u8(h_biome, &sha, static_cast<uint8_t>(b));
    }
    out.biome_map_fnv1a = h_biome;

    // 4. Exclusion mask hash
    uint64_t h_excl = kFnv1a64OffsetBasis;
    mix_u32(h_excl, &sha, static_cast<uint32_t>(env.exclusion_mask.size()));
    if (!env.exclusion_mask.empty()) {
        h_excl = hash_bytes(env.exclusion_mask.data(), env.exclusion_mask.size(), h_excl);
        sha.update(env.exclusion_mask.data(), env.exclusion_mask.size());
    }
    out.exclusion_mask_fnv1a = h_excl;

    // 5. Settlements hash
    uint64_t h_sett = kFnv1a64OffsetBasis;
    mix_u32(h_sett, &sha, static_cast<uint32_t>(env.settlements.size()));
    for (const SettlementResult& sr : env.settlements) {
        mix_str(h_sett, &sha, sr.name);
        mix_f32(h_sett, &sha, sr.center_xz.x);
        mix_f32(h_sett, &sha, sr.center_xz.y);
        mix_f32(h_sett, &sha, sr.plateau_elevation_m);
        mix_u32(h_sett, &sha, static_cast<uint32_t>(sr.slots.size()));
        for (const SettlementSlot& sl : sr.slots) {
            mix_str(h_sett, &sha, sl.name);
            mix_u8(h_sett, &sha, static_cast<uint8_t>(sl.kind));
            mix_f32(h_sett, &sha, sl.position.x);
            mix_f32(h_sett, &sha, sl.position.y);
            mix_f32(h_sett, &sha, sl.position.z);
            mix_f32(h_sett, &sha, sl.yaw_rad);
            mix_f32(h_sett, &sha, sl.size.x);
            mix_f32(h_sett, &sha, sl.size.y);
            mix_f32(h_sett, &sha, sl.size.z);
            mix_str(h_sett, &sha, sl.prefab_uri);
        }
    }
    out.settlements_fnv1a = h_sett;

    // 6. Scatter instances hash
    uint64_t h_scat = kFnv1a64OffsetBasis;
    mix_u32(h_scat, &sha, static_cast<uint32_t>(env.scatter_instances.size()));
    for (const PcgScatterInstance& inst : env.scatter_instances) {
        mix_u32(h_scat, &sha, inst.rule_index);
        mix_u8(h_scat, &sha, static_cast<uint8_t>(inst.category));
        mix_u8(h_scat, &sha, static_cast<uint8_t>(inst.biome));
        mix_f32(h_scat, &sha, inst.position.x);
        mix_f32(h_scat, &sha, inst.position.y);
        mix_f32(h_scat, &sha, inst.position.z);
        mix_f32(h_scat, &sha, inst.rotation.x);
        mix_f32(h_scat, &sha, inst.rotation.y);
        mix_f32(h_scat, &sha, inst.rotation.z);
        mix_f32(h_scat, &sha, inst.rotation.w);
        mix_f32(h_scat, &sha, inst.scale);
        mix_u32(h_scat, &sha, inst.color_rgba8);
        mix_u64(h_scat, &sha, inst.instance_uid);
    }
    out.scatter_fnv1a = h_scat;

    uint64_t comb = kFnv1a64OffsetBasis;
    mix_u64(comb, nullptr, h_height);
    mix_u64(comb, nullptr, h_splat);
    mix_u64(comb, nullptr, h_biome);
    mix_u64(comb, nullptr, h_excl);
    mix_u64(comb, nullptr, h_sett);
    mix_u64(comb, nullptr, h_scat);
    out.combined_fnv1a = comb;
    out.combined_sha256 = sha.finalize_hex();
    return out;
}

[[nodiscard]] std::array<terrain::TerrainLayerDesc, 4> make_pcg_terrain_layers() {
    std::array<terrain::TerrainLayerDesc, 4> l{};
    l[0] = terrain::TerrainLayerDesc{"LushGrass",   Float3{0.22f, 0.44f, 0.17f}, 0.88f, 0.00f, 18.0f, "", 0u};
    l[1] = terrain::TerrainLayerDesc{"DirtMesa",    Float3{0.58f, 0.43f, 0.27f}, 0.90f, 0.00f, 16.0f, "", 0u};
    l[2] = terrain::TerrainLayerDesc{"AlpineRock",  Float3{0.39f, 0.40f, 0.44f}, 0.78f, 0.04f, 14.0f, "", 0u};
    l[3] = terrain::TerrainLayerDesc{"AlpineSnow",  Float3{0.89f, 0.92f, 0.96f}, 0.56f, 0.00f, 14.0f, "", 0u};
    return l;
}

// The layers with the pictures of `ground` on a piece of land `size_m` wide. A whole number of tiles fits on it, so that
// neighbouring cells of a baked world meet without a seam.
[[nodiscard]] std::array<terrain::TerrainLayerDesc, 4> make_pcg_terrain_layers(
    const std::vector<GroundTextureSpec>& ground, float size_m) {
    std::array<terrain::TerrainLayerDesc, 4> l = make_pcg_terrain_layers();
    for (const GroundTextureSpec& g : ground) {
        terrain::TerrainLayerDesc& layer = l[static_cast<size_t>(g.kind)];
        layer.albedo = g.tint;
        layer.roughness = g.roughness;
        layer.metallic = 0.0f;
        layer.tiling = std::max(1.0f, std::round(size_m / g.tile_m));
        layer.albedo_tex = g.albedo_tex_uri;
    }
    return l;
}

} // namespace

// ============================================================================
// Public Enum Helpers
// ============================================================================

std::string_view biome_type_to_string(BiomeType b) noexcept {
    switch (b) {
        case BiomeType::AlpinePeak:      return "alpine_peak";
        case BiomeType::TemperateForest: return "temperate_forest";
        case BiomeType::RiverValley:     return "river_valley";
        case BiomeType::AridMesa:        return "arid_mesa";
        case BiomeType::CoastalWetland:  return "coastal_wetland";
    }
    return "temperate_forest";
}

bool parse_biome_type(std::string_view s, BiomeType& out) noexcept {
    if (s == "alpine_peak")      { out = BiomeType::AlpinePeak; return true; }
    if (s == "temperate_forest") { out = BiomeType::TemperateForest; return true; }
    if (s == "river_valley")     { out = BiomeType::RiverValley; return true; }
    if (s == "arid_mesa")        { out = BiomeType::AridMesa; return true; }
    if (s == "coastal_wetland")  { out = BiomeType::CoastalWetland; return true; }
    return false;
}

std::string_view spline_kind_to_string(SplineKind k) noexcept {
    switch (k) {
        case SplineKind::Road:  return "road";
        case SplineKind::River: return "river";
    }
    return "road";
}

bool parse_spline_kind(std::string_view s, SplineKind& out) noexcept {
    if (s == "road")  { out = SplineKind::Road; return true; }
    if (s == "river") { out = SplineKind::River; return true; }
    return false;
}

std::string_view settlement_slot_kind_to_string(SettlementSlotKind k) noexcept {
    switch (k) {
        case SettlementSlotKind::TownHall:    return "town_hall";
        case SettlementSlotKind::House:       return "house";
        case SettlementSlotKind::MarketStall: return "market_stall";
        case SettlementSlotKind::Watchtower:  return "watchtower";
        case SettlementSlotKind::WallSegment: return "wall_segment";
        case SettlementSlotKind::Lantern:     return "lantern";
        case SettlementSlotKind::NpcSpawn:    return "npc_spawn";
        case SettlementSlotKind::PlazaCenter: return "plaza_center";
        case SettlementSlotKind::Gate:        return "gate";
    }
    return "house";
}

bool parse_settlement_slot_kind(std::string_view s, SettlementSlotKind& out) noexcept {
    for (const SettlementSlotKind k : {SettlementSlotKind::TownHall, SettlementSlotKind::House,
                                       SettlementSlotKind::MarketStall, SettlementSlotKind::Watchtower,
                                       SettlementSlotKind::WallSegment, SettlementSlotKind::Lantern,
                                       SettlementSlotKind::NpcSpawn, SettlementSlotKind::PlazaCenter,
                                       SettlementSlotKind::Gate}) {
        if (settlement_slot_kind_to_string(k) == s) {
            out = k;
            return true;
        }
    }
    return false;
}

std::string_view ground_kind_to_string(GroundKind k) noexcept {
    switch (k) {
        case GroundKind::Grass: return "grass";
        case GroundKind::Dirt:  return "dirt";
        case GroundKind::Rock:  return "rock";
        case GroundKind::Snow:  return "snow";
    }
    return "unknown";
}

bool parse_ground_kind(std::string_view s, GroundKind& out) noexcept {
    for (const GroundKind k : {GroundKind::Grass, GroundKind::Dirt, GroundKind::Rock, GroundKind::Snow}) {
        if (ground_kind_to_string(k) == s) {
            out = k;
            return true;
        }
    }
    return false;
}

std::string_view scatter_category_to_string(ScatterCategory c) noexcept {
    switch (c) {
        case ScatterCategory::Tree:            return "tree";
        case ScatterCategory::Boulder:         return "boulder";
        case ScatterCategory::CliffProp:       return "cliff_prop";
        case ScatterCategory::GrassCluster:    return "grass_cluster";
        case ScatterCategory::Ruin:            return "ruin";
        case ScatterCategory::RoadsideLantern: return "roadside_lantern";
    }
    return "tree";
}

bool parse_scatter_category(std::string_view s, ScatterCategory& out) noexcept {
    if (s == "tree")             { out = ScatterCategory::Tree; return true; }
    if (s == "boulder")          { out = ScatterCategory::Boulder; return true; }
    if (s == "cliff_prop")       { out = ScatterCategory::CliffProp; return true; }
    if (s == "grass_cluster")    { out = ScatterCategory::GrassCluster; return true; }
    if (s == "ruin")             { out = ScatterCategory::Ruin; return true; }
    if (s == "roadside_lantern") { out = ScatterCategory::RoadsideLantern; return true; }
    return false;
}

// ============================================================================
// PcgEnvironmentResult Spatial Queries
// ============================================================================

BiomeType PcgEnvironmentResult::biome_at_world(float wx, float wz) const noexcept {
    if (!terrain || !terrain->is_valid() || biome_map.empty() || !std::isfinite(wx) || !std::isfinite(wz)) {
        return BiomeType::TemperateForest;
    }
    const Float3 org = terrain->origin();
    const float fx = std::clamp((wx - org.x) / terrain->cell_size_x(), 0.0f, static_cast<float>(terrain->width() - 1u));
    const float fz = std::clamp((wz - org.z) / terrain->cell_size_z(), 0.0f, static_cast<float>(terrain->depth() - 1u));
    const uint32_t ix = std::min(static_cast<uint32_t>(std::lround(fx)), terrain->width() - 1u);
    const uint32_t iz = std::min(static_cast<uint32_t>(std::lround(fz)), terrain->depth() - 1u);
    return biome_map[static_cast<size_t>(iz) * terrain->width() + ix];
}

uint8_t PcgEnvironmentResult::exclusion_at_world(float wx, float wz) const noexcept {
    if (!terrain || !terrain->is_valid() || exclusion_mask.empty() || !std::isfinite(wx) || !std::isfinite(wz)) {
        return 0u;
    }
    const Float3 org = terrain->origin();
    const float fx = std::clamp((wx - org.x) / terrain->cell_size_x(), 0.0f, static_cast<float>(terrain->width() - 1u));
    const float fz = std::clamp((wz - org.z) / terrain->cell_size_z(), 0.0f, static_cast<float>(terrain->depth() - 1u));
    const uint32_t ix0 = std::min(static_cast<uint32_t>(fx), terrain->width() - 2u);
    const uint32_t iz0 = std::min(static_cast<uint32_t>(fz), terrain->depth() - 2u);
    const uint32_t w = terrain->width();
    // Conservative OR across the enclosing 2x2 cell corners prevents leaking across cell boundaries
    return static_cast<uint8_t>(
        exclusion_mask[static_cast<size_t>(iz0) * w + ix0] |
        exclusion_mask[static_cast<size_t>(iz0) * w + (ix0 + 1u)] |
        exclusion_mask[static_cast<size_t>(iz0 + 1u) * w + ix0] |
        exclusion_mask[static_cast<size_t>(iz0 + 1u) * w + (ix0 + 1u)]);
}

bool PcgEnvironmentResult::is_point_strictly_excluded(float wx, float wz, bool allow_roadside_edge) const noexcept {
    if (!std::isfinite(wx) || !std::isfinite(wz)) return true;

    // 1. Exact analytic check against all settlements
    for (const SettlementResult& sr : settlements) {
        if (std::hypot(wx - sr.center_xz.x, wz - sr.center_xz.y) <= sr.radius_m + sr.exclusion_margin_m) {
            return true;
        }
    }

    // 2. Exact analytic check against all carved roads & rivers
    for (const CarvedSplineResult& csr : carved_splines) {
        const float margin = (allow_roadside_edge && csr.kind == SplineKind::Road)
            ? csr.half_width_m
            : (csr.half_width_m + csr.exclusion_margin_m);
        if (min_dist_to_polyline_xz(Float2{wx, wz}, csr.sampled_points) <= margin) {
            return true;
        }
    }

    // 3. Raster exclusion mask check
    const uint8_t mask = exclusion_at_world(wx, wz);
    const uint8_t forbidden = allow_roadside_edge
        ? static_cast<uint8_t>(kStrictExclusionMask & ~static_cast<uint8_t>(ExclusionMaskBit::Road))
        : kStrictExclusionMask;
    return (mask & forbidden) != 0u;
}

// ============================================================================
// Built-In Presets (4x4km & Demo)
// ============================================================================

PcgEnvironmentSpec make_pcg_preset_4x4km(uint64_t seed) {
    PcgEnvironmentSpec spec{};
    spec.schema_version = kPcgEnvironmentSchemaVersion;
    spec.name = "Stratum_4x4km_Highlands";
    spec.seed = seed;
    spec.world_size_m = 4000.0f;
    spec.resolution = 513u;
    spec.height_scale_m = 240.0f;

    spec.macro.octaves = 6u;
    spec.macro.base_frequency = 0.00075f;
    spec.macro.lacunarity = 2.05f;
    spec.macro.gain = 0.50f;
    spec.macro.ridge_weight = 0.38f;
    spec.macro.warp_strength_m = 180.0f;
    spec.macro.temperature_scale = 0.00045f;
    spec.macro.moisture_scale = 0.00050f;
    spec.macro.sea_level_m = 18.0f;
    spec.macro.alpine_altitude_m = 148.0f;

    spec.erosion.enabled = true;
    spec.erosion.hydraulic_droplets = 40000u;
    spec.erosion.max_droplet_steps = 48u;
    spec.erosion.erosion_brush_radius = 2u;
    spec.erosion.thermal_iterations = 24u;
    spec.erosion.talus_angle_deg = 36.0f;
    spec.erosion.thermal_rate = 0.45f;

    // Winding River carving valley across 4x4 km
    {
        SplineCarveSpec river{};
        river.name = "AetherRiver";
        river.kind = SplineKind::River;
        river.control_points_xz = {
            Float2{-1750.0f, -1100.0f},
            Float2{-980.0f,  -620.0f},
            Float2{-260.0f,  -120.0f},
            Float2{ 180.0f,   260.0f},
            Float2{ 620.0f,   920.0f},
            Float2{1450.0f,  1650.0f},
        };
        river.half_width_m = 22.0f;
        river.blend_width_m = 34.0f;
        river.carve_depth_m = 8.0f;
        river.exclusion_margin_m = 8.0f;
        river.samples_per_segment = 24u;
        spec.splines.push_back(std::move(river));
    }

    // Highway connecting Town 1 (Riverwatch) <-> Town 2 (MesaOutpost)
    {
        SplineCarveSpec road{};
        road.name = "KingsHighway";
        road.kind = SplineKind::Road;
        road.control_points_xz = {
            Float2{-1350.0f, -720.0f},
            Float2{ -680.0f, -420.0f},
            Float2{ -120.0f,  -80.0f},
            Float2{  320.0f,  160.0f},
            Float2{  720.0f,  480.0f},
            Float2{ 1420.0f,  840.0f},
        };
        road.half_width_m = 8.0f;
        road.blend_width_m = 16.0f;
        road.carve_depth_m = 0.0f;
        road.exclusion_margin_m = 5.0f;
        road.samples_per_segment = 24u;
        road.place_roadside_lanterns = true;
        road.lantern_spacing_m = 140.0f;
        spec.splines.push_back(std::move(road));
    }

    // Secondary highland trail climbing north
    {
        SplineCarveSpec trail{};
        trail.name = "HighlandTrail";
        trail.kind = SplineKind::Road;
        trail.control_points_xz = {
            Float2{-680.0f,  -420.0f},
            Float2{-840.0f,    60.0f},
            Float2{-1020.0f,  580.0f},
            Float2{-1240.0f, 1180.0f},
        };
        trail.half_width_m = 6.0f;
        trail.blend_width_m = 12.0f;
        trail.carve_depth_m = 0.0f;
        trail.exclusion_margin_m = 4.0f;
        trail.samples_per_segment = 20u;
        spec.splines.push_back(std::move(trail));
    }

    // 2 Populated Towns on 4x4 km world
    {
        SettlementSpec t1{};
        t1.name = "Riverwatch";
        t1.center_xz = Float2{-680.0f, -420.0f};
        t1.radius_m = 95.0f;
        t1.blend_margin_m = 42.0f;
        t1.exclusion_margin_m = 8.0f;
        t1.plaza_radius_m = 24.0f;
        t1.ring_road_width_m = 9.0f;
        t1.building_count = 16u;
        t1.wall_segment_count = 16u;
        t1.lantern_count = 12u;
        t1.npc_spawn_count = 10u;
        t1.seed_offset = 101u;
        spec.settlements.push_back(std::move(t1));

        SettlementSpec t2{};
        t2.name = "MesaOutpost";
        t2.center_xz = Float2{720.0f, 480.0f};
        t2.radius_m = 85.0f;
        t2.blend_margin_m = 38.0f;
        t2.exclusion_margin_m = 8.0f;
        t2.plaza_radius_m = 20.0f;
        t2.ring_road_width_m = 8.0f;
        t2.building_count = 14u;
        t2.wall_segment_count = 14u;
        t2.lantern_count = 10u;
        t2.npc_spawn_count = 8u;
        t2.seed_offset = 202u;
        spec.settlements.push_back(std::move(t2));
    }

    // Biome-driven scatter rules covering all 6 categories
    {
        ScatterRuleSpec trees{};
        trees.name = "PineTrees";
        trees.category = ScatterCategory::Tree;
        trees.mesh_uri = "proc://pine_tree";
        trees.albedo = Float4{0.16f, 0.36f, 0.14f, 1.0f};
        trees.roughness = 0.82f;
        trees.allowed_biomes = {BiomeType::TemperateForest, BiomeType::RiverValley, BiomeType::CoastalWetland};
        trees.min_height_m = 4.0f;
        trees.max_height_m = 165.0f;
        trees.min_slope_deg = 0.0f;
        trees.max_slope_deg = 30.0f;
        trees.min_spacing_m = 28.0f;
        trees.density = 0.88f;
        trees.density_noise_freq = 0.0025f;
        trees.density_noise_threshold = 0.25f;
        trees.min_scale = 1.6f;
        trees.max_scale = 2.8f;
        trees.align_to_normal = 0.20f;
        trees.wind_strength = 0.12f;
        trees.cull_distance_m = 650.0f;
        trees.max_instances = 9000u;
        trees.seed_offset = 1u;
        spec.scatter_rules.push_back(std::move(trees));

        ScatterRuleSpec boulders{};
        boulders.name = "Boulders";
        boulders.category = ScatterCategory::Boulder;
        boulders.mesh_uri = "proc://sphere";
        boulders.albedo = Float4{0.44f, 0.43f, 0.41f, 1.0f};
        boulders.roughness = 0.86f;
        boulders.allowed_biomes = {BiomeType::AlpinePeak, BiomeType::AridMesa, BiomeType::TemperateForest};
        boulders.min_slope_deg = 2.0f;
        boulders.max_slope_deg = 42.0f;
        boulders.min_spacing_m = 52.0f;
        boulders.density = 0.72f;
        boulders.density_noise_freq = 0.003f;
        boulders.density_noise_threshold = 0.30f;
        boulders.min_scale = 1.2f;
        boulders.max_scale = 3.2f;
        boulders.align_to_normal = 0.65f;
        boulders.wind_strength = 0.0f;
        boulders.cull_distance_m = 500.0f;
        boulders.max_instances = 2400u;
        boulders.seed_offset = 2u;
        spec.scatter_rules.push_back(std::move(boulders));

        ScatterRuleSpec cliffs{};
        cliffs.name = "CliffSpires";
        cliffs.category = ScatterCategory::CliffProp;
        cliffs.mesh_uri = "proc://monolith";
        cliffs.albedo = Float4{0.36f, 0.37f, 0.41f, 1.0f};
        cliffs.roughness = 0.80f;
        cliffs.allowed_biomes = {BiomeType::AlpinePeak, BiomeType::AridMesa};
        cliffs.min_slope_deg = 16.0f;
        cliffs.max_slope_deg = 70.0f;
        cliffs.min_spacing_m = 70.0f;
        cliffs.density = 0.65f;
        cliffs.density_noise_freq = 0.002f;
        cliffs.density_noise_threshold = 0.20f;
        cliffs.min_scale = 1.5f;
        cliffs.max_scale = 3.0f;
        cliffs.align_to_normal = 0.35f;
        cliffs.wind_strength = 0.0f;
        cliffs.cull_distance_m = 750.0f;
        cliffs.max_instances = 1000u;
        cliffs.seed_offset = 3u;
        spec.scatter_rules.push_back(std::move(cliffs));

        ScatterRuleSpec grass{};
        grass.name = "GrassClusters";
        grass.category = ScatterCategory::GrassCluster;
        grass.mesh_uri = "proc://grass_tuft";
        grass.albedo = Float4{0.24f, 0.50f, 0.17f, 1.0f};
        grass.roughness = 0.78f;
        grass.allowed_biomes = {BiomeType::TemperateForest, BiomeType::RiverValley, BiomeType::CoastalWetland};
        grass.min_height_m = 2.0f;
        grass.max_height_m = 135.0f;
        grass.min_slope_deg = 0.0f;
        grass.max_slope_deg = 28.0f;
        grass.min_spacing_m = 24.0f;
        grass.density = 0.85f;
        grass.density_noise_freq = 0.004f;
        grass.density_noise_threshold = 0.22f;
        grass.min_scale = 1.0f;
        grass.max_scale = 1.8f;
        grass.align_to_normal = 0.65f;
        grass.wind_strength = 0.22f;
        grass.wind_frequency = 1.8f;
        grass.cull_distance_m = 260.0f;
        grass.max_instances = 10000u;
        grass.seed_offset = 4u;
        spec.scatter_rules.push_back(std::move(grass));

        ScatterRuleSpec ruins{};
        ruins.name = "AncientRuins";
        ruins.category = ScatterCategory::Ruin;
        ruins.mesh_uri = "proc://cube";
        ruins.albedo = Float4{0.58f, 0.54f, 0.46f, 1.0f};
        ruins.roughness = 0.84f;
        ruins.allowed_biomes = {BiomeType::AridMesa, BiomeType::TemperateForest, BiomeType::AlpinePeak};
        ruins.min_slope_deg = 0.0f;
        ruins.max_slope_deg = 20.0f;
        ruins.min_spacing_m = 180.0f;
        ruins.density = 0.55f;
        ruins.density_noise_freq = 0.0015f;
        ruins.density_noise_threshold = 0.35f;
        ruins.min_scale = 2.4f;
        ruins.max_scale = 4.5f;
        ruins.align_to_normal = 0.15f;
        ruins.wind_strength = 0.0f;
        ruins.cull_distance_m = 800.0f;
        ruins.max_instances = 240u;
        ruins.seed_offset = 5u;
        spec.scatter_rules.push_back(std::move(ruins));

        ScatterRuleSpec lanterns{};
        lanterns.name = "RoadsideLanterns";
        lanterns.category = ScatterCategory::RoadsideLantern;
        lanterns.mesh_uri = "proc://cylinder";
        lanterns.albedo = Float4{0.96f, 0.78f, 0.36f, 1.0f};
        lanterns.roughness = 0.35f;
        lanterns.min_spacing_m = 110.0f;
        lanterns.density = 1.0f;
        lanterns.density_noise_freq = 0.0f;
        lanterns.density_noise_threshold = 0.0f;
        lanterns.min_scale = 1.1f;
        lanterns.max_scale = 1.3f;
        lanterns.align_to_normal = 0.0f;
        lanterns.wind_strength = 0.0f;
        lanterns.cull_distance_m = 450.0f;
        lanterns.max_instances = 300u;
        lanterns.seed_offset = 6u;
        spec.scatter_rules.push_back(std::move(lanterns));
    }

    spec.partition.cells_x = 4u;
    spec.partition.cells_z = 4u;
    spec.partition.load_radius_m = 1150.0f;
    spec.partition.unload_radius_m = 1400.0f;
    spec.partition.hlod_radius_m = 2600.0f;
    spec.partition.max_commits_per_frame = 2u;
    spec.partition.tile_resolution = 0u;
    spec.partition.generate_hlod = true;
    return spec;
}

PcgEnvironmentSpec make_pcg_preset_demo(uint64_t seed) {
    PcgEnvironmentSpec spec{};
    spec.schema_version = kPcgEnvironmentSchemaVersion;
    spec.name = "Stratum_Demo_Valley";
    spec.seed = seed;
    spec.world_size_m = 320.0f;
    spec.resolution = 129u;
    spec.height_scale_m = 54.0f;

    spec.macro.octaves = 5u;
    spec.macro.base_frequency = 0.0085f;
    spec.macro.lacunarity = 2.05f;
    spec.macro.gain = 0.50f;
    spec.macro.ridge_weight = 0.36f;
    spec.macro.warp_strength_m = 18.0f;
    spec.macro.temperature_scale = 0.0045f;
    spec.macro.moisture_scale = 0.0050f;
    spec.macro.sea_level_m = 5.0f;
    spec.macro.alpine_altitude_m = 32.0f;

    spec.erosion.enabled = true;
    spec.erosion.hydraulic_droplets = 8000u;
    spec.erosion.max_droplet_steps = 40u;
    spec.erosion.erosion_brush_radius = 2u;
    spec.erosion.thermal_iterations = 16u;
    spec.erosion.talus_angle_deg = 34.0f;
    spec.erosion.thermal_rate = 0.45f;

    {
        SplineCarveSpec river{};
        river.name = "DemoRiver";
        river.kind = SplineKind::River;
        river.control_points_xz = {
            Float2{-145.0f, -95.0f},
            Float2{ -55.0f, -35.0f},
            Float2{  25.0f,  15.0f},
            Float2{  95.0f,  85.0f},
            Float2{ 148.0f, 130.0f},
        };
        river.half_width_m = 6.5f;
        river.blend_width_m = 10.0f;
        river.carve_depth_m = 3.2f;
        river.exclusion_margin_m = 2.5f;
        river.samples_per_segment = 20u;
        spec.splines.push_back(std::move(river));

        SplineCarveSpec road{};
        road.name = "DemoRoad";
        road.kind = SplineKind::Road;
        road.control_points_xz = {
            Float2{-140.0f,  75.0f},
            Float2{ -48.0f,  24.0f},
            Float2{  18.0f, -12.0f},
            Float2{  85.0f, -42.0f},
            Float2{ 142.0f, -80.0f},
        };
        road.half_width_m = 3.5f;
        road.blend_width_m = 6.5f;
        road.carve_depth_m = 0.0f;
        road.exclusion_margin_m = 2.0f;
        road.samples_per_segment = 20u;
        road.place_roadside_lanterns = true;
        road.lantern_spacing_m = 28.0f;
        spec.splines.push_back(std::move(road));
    }

    {
        SettlementSpec town{};
        town.name = "Havenstead";
        town.center_xz = Float2{-42.0f, 22.0f};
        town.radius_m = 30.0f;
        town.blend_margin_m = 14.0f;
        town.exclusion_margin_m = 3.0f;
        town.plaza_radius_m = 8.5f;
        town.ring_road_width_m = 4.0f;
        town.building_count = 10u;
        town.wall_segment_count = 12u;
        town.lantern_count = 8u;
        town.npc_spawn_count = 6u;
        town.seed_offset = 77u;
        spec.settlements.push_back(std::move(town));
    }

    {
        ScatterRuleSpec trees{};
        trees.name = "DemoPines";
        trees.category = ScatterCategory::Tree;
        trees.mesh_uri = "proc://pine_tree";
        trees.albedo = Float4{0.17f, 0.39f, 0.14f, 1.0f};
        trees.roughness = 0.80f;
        trees.allowed_biomes = {BiomeType::TemperateForest, BiomeType::RiverValley, BiomeType::CoastalWetland};
        trees.min_slope_deg = 0.0f;
        trees.max_slope_deg = 32.0f;
        trees.min_spacing_m = 7.5f;
        trees.density = 0.90f;
        trees.density_noise_freq = 0.02f;
        trees.density_noise_threshold = 0.18f;
        trees.min_scale = 1.0f;
        trees.max_scale = 1.9f;
        trees.align_to_normal = 0.20f;
        trees.wind_strength = 0.14f;
        trees.cull_distance_m = 350.0f;
        trees.max_instances = 1600u;
        trees.seed_offset = 1u;
        spec.scatter_rules.push_back(std::move(trees));

        ScatterRuleSpec boulders{};
        boulders.name = "DemoBoulders";
        boulders.category = ScatterCategory::Boulder;
        boulders.mesh_uri = "proc://sphere";
        boulders.albedo = Float4{0.46f, 0.44f, 0.42f, 1.0f};
        boulders.roughness = 0.86f;
        boulders.allowed_biomes = {BiomeType::AlpinePeak, BiomeType::AridMesa, BiomeType::TemperateForest};
        boulders.min_slope_deg = 0.0f;
        boulders.max_slope_deg = 45.0f;
        boulders.min_spacing_m = 13.0f;
        boulders.density = 0.78f;
        boulders.density_noise_freq = 0.02f;
        boulders.density_noise_threshold = 0.22f;
        boulders.min_scale = 0.7f;
        boulders.max_scale = 1.8f;
        boulders.align_to_normal = 0.65f;
        boulders.wind_strength = 0.0f;
        boulders.cull_distance_m = 300.0f;
        boulders.max_instances = 400u;
        boulders.seed_offset = 2u;
        spec.scatter_rules.push_back(std::move(boulders));

        ScatterRuleSpec grass{};
        grass.name = "DemoGrass";
        grass.category = ScatterCategory::GrassCluster;
        grass.mesh_uri = "proc://grass_tuft";
        grass.albedo = Float4{0.25f, 0.52f, 0.18f, 1.0f};
        grass.roughness = 0.78f;
        grass.allowed_biomes = {BiomeType::TemperateForest, BiomeType::RiverValley, BiomeType::CoastalWetland};
        grass.min_slope_deg = 0.0f;
        grass.max_slope_deg = 30.0f;
        grass.min_spacing_m = 5.5f;
        grass.density = 0.88f;
        grass.density_noise_freq = 0.025f;
        grass.density_noise_threshold = 0.15f;
        grass.min_scale = 0.9f;
        grass.max_scale = 1.5f;
        grass.align_to_normal = 0.65f;
        grass.wind_strength = 0.22f;
        grass.wind_frequency = 1.8f;
        grass.cull_distance_m = 250.0f;
        grass.max_instances = 2400u;
        grass.seed_offset = 3u;
        spec.scatter_rules.push_back(std::move(grass));

        ScatterRuleSpec ruins{};
        ruins.name = "DemoRuins";
        ruins.category = ScatterCategory::Ruin;
        ruins.mesh_uri = "proc://cube";
        ruins.albedo = Float4{0.60f, 0.56f, 0.48f, 1.0f};
        ruins.roughness = 0.82f;
        ruins.allowed_biomes = {BiomeType::AridMesa, BiomeType::AlpinePeak, BiomeType::TemperateForest};
        ruins.min_slope_deg = 0.0f;
        ruins.max_slope_deg = 24.0f;
        ruins.min_spacing_m = 36.0f;
        ruins.density = 0.65f;
        ruins.density_noise_freq = 0.015f;
        ruins.density_noise_threshold = 0.20f;
        ruins.min_scale = 1.4f;
        ruins.max_scale = 2.6f;
        ruins.align_to_normal = 0.15f;
        ruins.wind_strength = 0.0f;
        ruins.cull_distance_m = 350.0f;
        ruins.max_instances = 40u;
        ruins.seed_offset = 4u;
        spec.scatter_rules.push_back(std::move(ruins));

        ScatterRuleSpec lanterns{};
        lanterns.name = "DemoRoadLanterns";
        lanterns.category = ScatterCategory::RoadsideLantern;
        lanterns.mesh_uri = "proc://cylinder";
        lanterns.albedo = Float4{0.98f, 0.82f, 0.38f, 1.0f};
        lanterns.roughness = 0.32f;
        lanterns.min_spacing_m = 26.0f;
        lanterns.density = 1.0f;
        lanterns.density_noise_freq = 0.0f;
        lanterns.density_noise_threshold = 0.0f;
        lanterns.min_scale = 0.8f;
        lanterns.max_scale = 1.0f;
        lanterns.align_to_normal = 0.0f;
        lanterns.wind_strength = 0.0f;
        lanterns.cull_distance_m = 300.0f;
        lanterns.max_instances = 64u;
        lanterns.seed_offset = 5u;
        spec.scatter_rules.push_back(std::move(lanterns));
    }

    spec.partition.cells_x = 2u;
    spec.partition.cells_z = 2u;
    spec.partition.load_radius_m = 220.0f;
    spec.partition.unload_radius_m = 280.0f;
    spec.partition.hlod_radius_m = 520.0f;
    spec.partition.max_commits_per_frame = 2u;
    spec.partition.tile_resolution = 0u;
    spec.partition.generate_hlod = true;
    return spec;
}

// ============================================================================
// Validation & Strict `.stpcg` JSON Codec
// ============================================================================

Status validate_pcg_spec(const PcgEnvironmentSpec& spec) {
    if (spec.schema_version != kPcgEnvironmentSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported .stpcg schema_version {} (expected {})",
                        spec.schema_version, kPcgEnvironmentSchemaVersion)));
    }
    if (!is_safe_pcg_identifier(spec.name)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg name"));
    }
    if (!is_finite_f(spec.world_size_m) || spec.world_size_m < kMinPcgWorldSizeM || spec.world_size_m > kMaxPcgWorldSizeM) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("world_size_m must be finite in [{}, {}]", kMinPcgWorldSizeM, kMaxPcgWorldSizeM)));
    }
    if (spec.resolution < kMinPcgGridResolution || spec.resolution > kMaxPcgGridResolution) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("resolution must be in [{}, {}]", kMinPcgGridResolution, kMaxPcgGridResolution)));
    }
    if (!is_finite_f(spec.height_scale_m) || spec.height_scale_m < kMinPcgHeightScaleM || spec.height_scale_m > kMaxPcgHeightScaleM) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("height_scale_m must be finite in [{}, {}]", kMinPcgHeightScaleM, kMaxPcgHeightScaleM)));
    }

    // Macro terrain parameters
    const TerrainMacroSpec& m = spec.macro;
    if (m.octaves < 1u || m.octaves > 10u ||
        !is_finite_f(m.base_frequency) || m.base_frequency <= 0.0f || m.base_frequency > 10.0f ||
        !is_finite_f(m.lacunarity) || m.lacunarity < 1.1f || m.lacunarity > 4.0f ||
        !is_finite_f(m.gain) || m.gain < 0.1f || m.gain > 0.9f ||
        !is_finite_f(m.ridge_weight) || m.ridge_weight < 0.0f || m.ridge_weight > 1.0f ||
        !is_finite_f(m.warp_strength_m) || m.warp_strength_m < 0.0f || m.warp_strength_m > spec.world_size_m ||
        !is_finite_f(m.temperature_scale) || m.temperature_scale <= 0.0f || m.temperature_scale > 10.0f ||
        !is_finite_f(m.moisture_scale) || m.moisture_scale <= 0.0f || m.moisture_scale > 10.0f ||
        !is_finite_f(m.sea_level_m) || m.sea_level_m < 0.0f ||
        !is_finite_f(m.alpine_altitude_m) || m.alpine_altitude_m <= m.sea_level_m) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg macro terrain parameters"));
    }

    // Erosion parameters
    const ErosionSpec& er = spec.erosion;
    if (er.hydraulic_droplets > kMaxPcgErosionIterations ||
        er.max_droplet_steps < 1u || er.max_droplet_steps > 256u ||
        !is_finite_f(er.inertia) || er.inertia < 0.0f || er.inertia >= 1.0f ||
        !is_finite_f(er.sediment_capacity_factor) || er.sediment_capacity_factor <= 0.0f || er.sediment_capacity_factor > 100.0f ||
        !is_finite_f(er.min_sediment_capacity) || er.min_sediment_capacity < 0.0f || er.min_sediment_capacity > 10.0f ||
        !is_finite_f(er.erode_speed) || er.erode_speed <= 0.0f || er.erode_speed > 1.0f ||
        !is_finite_f(er.deposit_speed) || er.deposit_speed <= 0.0f || er.deposit_speed > 1.0f ||
        !is_finite_f(er.evaporate_speed) || er.evaporate_speed <= 0.0f || er.evaporate_speed > 1.0f ||
        !is_finite_f(er.gravity) || er.gravity <= 0.0f || er.gravity > 100.0f ||
        er.erosion_brush_radius > 6u ||
        er.thermal_iterations > kMaxPcgThermalIterations ||
        !is_finite_f(er.talus_angle_deg) || er.talus_angle_deg < 5.0f || er.talus_angle_deg > 85.0f ||
        !is_finite_f(er.thermal_rate) || er.thermal_rate <= 0.0f || er.thermal_rate > 1.0f) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg erosion parameters"));
    }

    // Splines
    if (spec.splines.size() > kMaxPcgSplines) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many .stpcg splines"));
    }
    const float coord_limit = spec.world_size_m * 2.0f;
    for (const SplineCarveSpec& sp : spec.splines) {
        if (!is_safe_pcg_identifier(sp.name) || sp.control_points_xz.size() < 2u ||
            sp.control_points_xz.size() > kMaxPcgSplineControlPoints ||
            !is_finite_f(sp.half_width_m) || sp.half_width_m <= 0.0f || sp.half_width_m > spec.world_size_m * 0.25f ||
            !is_finite_f(sp.blend_width_m) || sp.blend_width_m < 0.0f || sp.blend_width_m > spec.world_size_m * 0.25f ||
            !is_finite_f(sp.carve_depth_m) || sp.carve_depth_m < 0.0f || sp.carve_depth_m > spec.height_scale_m ||
            !is_finite_f(sp.exclusion_margin_m) || sp.exclusion_margin_m < 0.0f || sp.exclusion_margin_m > spec.world_size_m * 0.25f ||
            sp.samples_per_segment < 4u || sp.samples_per_segment > 128u ||
            !is_finite_f(sp.lantern_spacing_m) || sp.lantern_spacing_m <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg spline: " + sp.name));
        }
        for (size_t ci = 0u; ci < sp.control_points_xz.size(); ++ci) {
            const Float2 cp = sp.control_points_xz[ci];
            if (!is_finite_f2(cp) || std::abs(cp.x) > coord_limit || std::abs(cp.y) > coord_limit) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Out-of-bounds spline control point in: " + sp.name));
            }
            if (ci > 0u) {
                const Float2 prev = sp.control_points_xz[ci - 1u];
                if (std::hypot(cp.x - prev.x, cp.y - prev.y) <= 1e-3f) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Duplicate consecutive spline control points in: " + sp.name));
                }
            }
        }
    }

    // Settlements
    if (spec.settlements.size() > kMaxPcgSettlements) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many .stpcg settlements"));
    }
    const float half_w = spec.world_size_m * 0.5f;
    std::unordered_set<std::string_view> settlement_names;
    for (size_t si = 0u; si < spec.settlements.size(); ++si) {
        const SettlementSpec& s = spec.settlements[si];
        if (!is_safe_pcg_identifier(s.name) || !is_finite_f2(s.center_xz) ||
            !is_finite_f(s.radius_m) || s.radius_m < 5.0f || s.radius_m > spec.world_size_m * 0.40f ||
            (std::abs(s.center_xz.x) + s.radius_m) > half_w ||
            (std::abs(s.center_xz.y) + s.radius_m) > half_w ||
            !is_finite_f(s.blend_margin_m) || s.blend_margin_m < 1.0f || s.blend_margin_m > spec.world_size_m * 0.40f ||
            !is_finite_f(s.exclusion_margin_m) || s.exclusion_margin_m < 0.0f || s.exclusion_margin_m > spec.world_size_m * 0.25f ||
            !is_finite_f(s.plaza_radius_m) || s.plaza_radius_m < 0.0f || s.plaza_radius_m >= s.radius_m * 0.85f ||
            !is_finite_f(s.ring_road_width_m) || s.ring_road_width_m < 0.0f ||
            (s.plaza_radius_m + s.ring_road_width_m) >= s.radius_m ||
            !is_finite_f(s.target_elevation_m) ||
            s.building_count > 128u || s.wall_segment_count > 128u ||
            s.lantern_count > 64u || s.npc_spawn_count > 64u) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg settlement: " + s.name));
        }
        if (s.kit.size() > kMaxPcgKitPieces) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Too many kit pieces in settlement: " + s.name));
        }
        for (const SettlementKitPiece& piece : s.kit) {
            const auto side_ok = [](float v) noexcept { return is_finite_f(v) && v >= 0.05f && v <= 200.0f; };
            if (piece.kind == SettlementSlotKind::NpcSpawn ||
                !scene::is_safe_partition_relative_path(piece.prefab) || !piece.prefab.ends_with(".stprefab") ||
                !side_ok(piece.size.x) || !side_ok(piece.size.y) || !side_ok(piece.size.z)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Invalid kit piece '{}' ({}) in settlement '{}': a kit piece needs a .stprefab path relative "
                                "to the .stpcg file and a size between 0.05 and 200 m", piece.prefab,
                                settlement_slot_kind_to_string(piece.kind), s.name)));
            }
        }
        if (!settlement_names.insert(s.name).second) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Duplicate .stpcg settlement name: " + s.name));
        }
        for (size_t sj = 0u; sj < si; ++sj) {
            const SettlementSpec& prev = spec.settlements[sj];
            const float center_dist = std::hypot(s.center_xz.x - prev.center_xz.x, s.center_xz.y - prev.center_xz.y);
            if (center_dist < (s.radius_m + prev.radius_m)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Overlapping .stpcg settlements '{}' and '{}'", prev.name, s.name)));
            }
        }
    }

    // Scatter rules
    if (spec.scatter_rules.size() > kMaxPcgScatterRules) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Too many .stpcg scatter rules"));
    }
    uint64_t sum_max_instances = 0ULL;
    for (const ScatterRuleSpec& r : spec.scatter_rules) {
        if (!is_safe_pcg_identifier(r.name) || !is_safe_pcg_asset_uri(r.mesh_uri) ||
            (!r.albedo_tex_uri.empty() && !is_safe_pcg_asset_uri(r.albedo_tex_uri)) ||
            !is_finite_f4(r.albedo) ||
            !is_finite_f(r.roughness) || r.roughness < 0.0f || r.roughness > 1.0f ||
            !is_finite_f(r.metallic) || r.metallic < 0.0f || r.metallic > 1.0f ||
            !is_finite_f(r.min_height_m) || !is_finite_f(r.max_height_m) || r.min_height_m > r.max_height_m ||
            !is_finite_f(r.min_slope_deg) || !is_finite_f(r.max_slope_deg) ||
            r.min_slope_deg < 0.0f || r.max_slope_deg > 90.0f || r.min_slope_deg > r.max_slope_deg ||
            !is_finite_f(r.min_spacing_m) || r.min_spacing_m < 0.25f || r.min_spacing_m > spec.world_size_m ||
            !is_finite_f(r.density) || r.density <= 0.0f || r.density > 1.0f ||
            !is_finite_f(r.density_noise_freq) || r.density_noise_freq < 0.0f || r.density_noise_freq > 10.0f ||
            !is_finite_f(r.density_noise_threshold) || r.density_noise_threshold < 0.0f || r.density_noise_threshold > 1.0f ||
            !is_finite_f(r.min_scale) || !is_finite_f(r.max_scale) || r.min_scale <= 0.0f || r.min_scale > r.max_scale || r.max_scale > 100.0f ||
            !is_finite_f(r.align_to_normal) || r.align_to_normal < 0.0f || r.align_to_normal > 1.0f ||
            !is_finite_f(r.wind_strength) || r.wind_strength < 0.0f || r.wind_strength > 5.0f ||
            !is_finite_f(r.wind_frequency) || r.wind_frequency < 0.0f || r.wind_frequency > 20.0f ||
            !is_finite_f(r.cull_distance_m) || r.cull_distance_m <= 0.0f ||
            r.max_instances == 0u || r.max_instances > kMaxPcgTotalScatterInstances) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg scatter rule: " + r.name));
        }
        sum_max_instances += r.max_instances;
        if (sum_max_instances > kMaxPcgTotalScatterInstances) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Combined scatter max_instances exceeds global cap"));
        }
    }

    // Ground pictures
    for (size_t gi = 0u; gi < spec.ground.size(); ++gi) {
        const GroundTextureSpec& g = spec.ground[gi];
        const auto tint_ok = [](float v) noexcept { return is_finite_f(v) && v >= 0.0f && v <= 1.0f; };
        if (static_cast<size_t>(g.kind) >= 4u || !is_safe_pcg_asset_uri(g.albedo_tex_uri) ||
            !is_pcg_file_uri(g.albedo_tex_uri) || !is_finite_f(g.tile_m) || g.tile_m < 0.25f || g.tile_m > 1000.0f ||
            !tint_ok(g.tint.x) || !tint_ok(g.tint.y) || !tint_ok(g.tint.z) || !tint_ok(g.roughness)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("Invalid ground picture '{}' ({}): it needs a texture path relative to the .stpcg file, tile_m "
                            "between 0.25 and 1000, and tint and roughness between 0 and 1", g.albedo_tex_uri,
                            ground_kind_to_string(g.kind))));
        }
        for (size_t gj = 0u; gj < gi; ++gj) {
            if (spec.ground[gj].kind == g.kind) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Two ground pictures for '{}'", ground_kind_to_string(g.kind))));
            }
        }
    }

    // Partition bake settings
    const PartitionBakeSpec& pb = spec.partition;
    if (pb.cells_x < 1u || pb.cells_x > kMaxPcgGridCellsPerAxis ||
        pb.cells_z < 1u || pb.cells_z > kMaxPcgGridCellsPerAxis ||
        pb.cells_x != pb.cells_z || // WorldPartitionGrid uses square cells (cell_size_m)
        !is_finite_f(pb.load_radius_m) || pb.load_radius_m <= 0.0f ||
        !is_finite_f(pb.unload_radius_m) || pb.unload_radius_m < pb.load_radius_m ||
        !is_finite_f(pb.hlod_radius_m) || (pb.hlod_radius_m != 0.0f && pb.hlod_radius_m < pb.unload_radius_m) ||
        pb.max_commits_per_frame < 1u || pb.max_commits_per_frame > 64u ||
        (pb.tile_resolution != 0u && (pb.tile_resolution < kMinPcgGridResolution || pb.tile_resolution > 513u))) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid .stpcg partition settings"));
    }

    return {};
}

Result<PcgEnvironmentSpec> parse_stpcg_json(std::string_view json_text) {
    StrictPcgJsonParser parser(json_text);
    auto root_res = parser.parse();
    if (!root_res) return std::unexpected(root_res.error());
    const scene::JsonValue& root = *root_res;

    if (auto st = reject_unknown_keys(root, "root", {
            "schema_version", "name", "seed", "world_size_m", "resolution", "height_scale_m",
            "macro", "erosion", "splines", "settlements", "scatter_rules", "ground", "partition"}); !st) {
        return std::unexpected(st.error());
    }

    PcgEnvironmentSpec spec{};
    if (const auto* v = root.find("schema_version")) {
        if (auto st = read_u32_strict(*v, "schema_version", spec.schema_version); !st) return std::unexpected(st.error());
    } else {
        return std::unexpected(make_error(ErrorCode::ParseError, "Missing required 'schema_version' in .stpcg"));
    }
    if (const auto* v = root.find("name")) {
        if (auto st = read_str_strict(*v, "name", spec.name); !st) return std::unexpected(st.error());
    }
    if (const auto* v = root.find("seed")) {
        if (auto st = read_u64_strict(*v, "seed", spec.seed); !st) return std::unexpected(st.error());
    }
    if (const auto* v = root.find("world_size_m")) {
        if (auto st = read_f32_strict(*v, "world_size_m", spec.world_size_m); !st) return std::unexpected(st.error());
    }
    if (const auto* v = root.find("resolution")) {
        if (auto st = read_u32_strict(*v, "resolution", spec.resolution); !st) return std::unexpected(st.error());
    }
    if (const auto* v = root.find("height_scale_m")) {
        if (auto st = read_f32_strict(*v, "height_scale_m", spec.height_scale_m); !st) return std::unexpected(st.error());
    }

    if (const auto* mv = root.find("macro")) {
        if (auto st = reject_unknown_keys(*mv, "macro", {
                "octaves", "base_frequency", "lacunarity", "gain", "ridge_weight",
                "warp_strength_m", "temperature_scale", "moisture_scale",
                "sea_level_m", "alpine_altitude_m"}); !st) {
            return std::unexpected(st.error());
        }
        if (const auto* f = mv->find("octaves"))           { if (auto st = read_u32_strict(*f, "macro.octaves", spec.macro.octaves); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("base_frequency"))    { if (auto st = read_f32_strict(*f, "macro.base_frequency", spec.macro.base_frequency); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("lacunarity"))        { if (auto st = read_f32_strict(*f, "macro.lacunarity", spec.macro.lacunarity); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("gain"))              { if (auto st = read_f32_strict(*f, "macro.gain", spec.macro.gain); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("ridge_weight"))      { if (auto st = read_f32_strict(*f, "macro.ridge_weight", spec.macro.ridge_weight); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("warp_strength_m"))   { if (auto st = read_f32_strict(*f, "macro.warp_strength_m", spec.macro.warp_strength_m); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("temperature_scale")) { if (auto st = read_f32_strict(*f, "macro.temperature_scale", spec.macro.temperature_scale); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("moisture_scale"))    { if (auto st = read_f32_strict(*f, "macro.moisture_scale", spec.macro.moisture_scale); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("sea_level_m"))       { if (auto st = read_f32_strict(*f, "macro.sea_level_m", spec.macro.sea_level_m); !st) return std::unexpected(st.error()); }
        if (const auto* f = mv->find("alpine_altitude_m")) { if (auto st = read_f32_strict(*f, "macro.alpine_altitude_m", spec.macro.alpine_altitude_m); !st) return std::unexpected(st.error()); }
    }

    if (const auto* ev = root.find("erosion")) {
        if (auto st = reject_unknown_keys(*ev, "erosion", {
                "enabled", "hydraulic_droplets", "max_droplet_steps", "inertia",
                "sediment_capacity_factor", "min_sediment_capacity", "erode_speed",
                "deposit_speed", "evaporate_speed", "gravity", "erosion_brush_radius",
                "thermal_iterations", "talus_angle_deg", "thermal_rate"}); !st) {
            return std::unexpected(st.error());
        }
        if (const auto* f = ev->find("enabled"))                  { if (auto st = read_bool_strict(*f, "erosion.enabled", spec.erosion.enabled); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("hydraulic_droplets"))       { if (auto st = read_u32_strict(*f, "erosion.hydraulic_droplets", spec.erosion.hydraulic_droplets); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("max_droplet_steps"))        { if (auto st = read_u32_strict(*f, "erosion.max_droplet_steps", spec.erosion.max_droplet_steps); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("inertia"))                  { if (auto st = read_f32_strict(*f, "erosion.inertia", spec.erosion.inertia); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("sediment_capacity_factor")) { if (auto st = read_f32_strict(*f, "erosion.sediment_capacity_factor", spec.erosion.sediment_capacity_factor); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("min_sediment_capacity"))    { if (auto st = read_f32_strict(*f, "erosion.min_sediment_capacity", spec.erosion.min_sediment_capacity); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("erode_speed"))              { if (auto st = read_f32_strict(*f, "erosion.erode_speed", spec.erosion.erode_speed); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("deposit_speed"))            { if (auto st = read_f32_strict(*f, "erosion.deposit_speed", spec.erosion.deposit_speed); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("evaporate_speed"))          { if (auto st = read_f32_strict(*f, "erosion.evaporate_speed", spec.erosion.evaporate_speed); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("gravity"))                  { if (auto st = read_f32_strict(*f, "erosion.gravity", spec.erosion.gravity); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("erosion_brush_radius"))     { if (auto st = read_u32_strict(*f, "erosion.erosion_brush_radius", spec.erosion.erosion_brush_radius); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("thermal_iterations"))       { if (auto st = read_u32_strict(*f, "erosion.thermal_iterations", spec.erosion.thermal_iterations); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("talus_angle_deg"))          { if (auto st = read_f32_strict(*f, "erosion.talus_angle_deg", spec.erosion.talus_angle_deg); !st) return std::unexpected(st.error()); }
        if (const auto* f = ev->find("thermal_rate"))             { if (auto st = read_f32_strict(*f, "erosion.thermal_rate", spec.erosion.thermal_rate); !st) return std::unexpected(st.error()); }
    }

    if (const auto* sv = root.find("splines")) {
        if (!sv->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "'splines' must be a JSON array"));
        if (sv->array_val.size() > kMaxPcgSplines) return std::unexpected(make_error(ErrorCode::ValidationError, "Too many splines"));
        for (const scene::JsonValue& sj : sv->array_val) {
            if (auto st = reject_unknown_keys(sj, "splines[]", {
                    "name", "kind", "control_points_xz", "half_width_m", "blend_width_m",
                    "carve_depth_m", "exclusion_margin_m", "samples_per_segment",
                    "place_roadside_lanterns", "lantern_spacing_m"}); !st) {
                return std::unexpected(st.error());
            }
            SplineCarveSpec sp{};
            if (const auto* f = sj.find("name")) { if (auto st = read_str_strict(*f, "spline.name", sp.name); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("kind")) {
                std::string ks;
                if (auto st = read_str_strict(*f, "spline.kind", ks); !st) return std::unexpected(st.error());
                if (!parse_spline_kind(ks, sp.kind)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid spline.kind: " + ks));
                }
            }
            if (const auto* f = sj.find("control_points_xz")) {
                if (!f->is_array() || f->array_val.size() > kMaxPcgSplineControlPoints) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid spline.control_points_xz"));
                }
                for (const scene::JsonValue& cpj : f->array_val) {
                    Float2 cp{};
                    if (auto st = read_f2_strict(cpj, "spline.control_points_xz[]", cp); !st) return std::unexpected(st.error());
                    sp.control_points_xz.push_back(cp);
                }
            }
            if (const auto* f = sj.find("half_width_m"))            { if (auto st = read_f32_strict(*f, "spline.half_width_m", sp.half_width_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("blend_width_m"))           { if (auto st = read_f32_strict(*f, "spline.blend_width_m", sp.blend_width_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("carve_depth_m"))           { if (auto st = read_f32_strict(*f, "spline.carve_depth_m", sp.carve_depth_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("exclusion_margin_m"))      { if (auto st = read_f32_strict(*f, "spline.exclusion_margin_m", sp.exclusion_margin_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("samples_per_segment"))     { if (auto st = read_u32_strict(*f, "spline.samples_per_segment", sp.samples_per_segment); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("place_roadside_lanterns")) { if (auto st = read_bool_strict(*f, "spline.place_roadside_lanterns", sp.place_roadside_lanterns); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("lantern_spacing_m"))       { if (auto st = read_f32_strict(*f, "spline.lantern_spacing_m", sp.lantern_spacing_m); !st) return std::unexpected(st.error()); }
            spec.splines.push_back(std::move(sp));
        }
    }

    if (const auto* stv = root.find("settlements")) {
        if (!stv->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "'settlements' must be a JSON array"));
        if (stv->array_val.size() > kMaxPcgSettlements) return std::unexpected(make_error(ErrorCode::ValidationError, "Too many settlements"));
        for (const scene::JsonValue& sj : stv->array_val) {
            if (auto st = reject_unknown_keys(sj, "settlements[]", {
                    "name", "center_xz", "radius_m", "blend_margin_m", "exclusion_margin_m",
                    "plaza_radius_m", "ring_road_width_m", "use_explicit_elevation",
                    "target_elevation_m", "building_count", "wall_segment_count",
                    "lantern_count", "npc_spawn_count", "seed_offset", "kit"}); !st) {
                return std::unexpected(st.error());
            }
            SettlementSpec s{};
            if (const auto* kit = sj.find("kit")) {
                if (!kit->is_array()) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "'settlement.kit' must be a JSON array"));
                }
                for (const scene::JsonValue& pj : kit->array_val) {
                    if (auto st = reject_unknown_keys(pj, "settlement.kit[]", {"kind", "prefab", "size"}); !st) {
                        return std::unexpected(st.error());
                    }
                    SettlementKitPiece piece{};
                    std::string kind;
                    const auto* kj = pj.find("kind");
                    const auto* fj = pj.find("prefab");
                    const auto* zj = pj.find("size");
                    if (!kj || !fj || !zj || !zj->is_array() || zj->array_val.size() != 3u) {
                        return std::unexpected(make_error(
                            ErrorCode::ParseError, "'settlement.kit[]' needs a kind, a prefab and a size of three numbers"));
                    }
                    if (auto st = read_str_strict(*kj, "settlement.kit[].kind", kind); !st) return std::unexpected(st.error());
                    if (!parse_settlement_slot_kind(kind, piece.kind)) {
                        return std::unexpected(make_error(ErrorCode::ParseError, "Unknown settlement.kit[].kind: " + kind));
                    }
                    if (auto st = read_str_strict(*fj, "settlement.kit[].prefab", piece.prefab); !st) {
                        return std::unexpected(st.error());
                    }
                    const std::array<float*, 3u> sides{&piece.size.x, &piece.size.y, &piece.size.z};
                    for (size_t i = 0u; i < sides.size(); ++i) {
                        if (auto st = read_f32_strict(zj->array_val[i], "settlement.kit[].size", *sides[i]); !st) {
                            return std::unexpected(st.error());
                        }
                    }
                    s.kit.push_back(std::move(piece));
                }
            }
            if (const auto* f = sj.find("name"))                   { if (auto st = read_str_strict(*f, "settlement.name", s.name); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("center_xz"))              { if (auto st = read_f2_strict(*f, "settlement.center_xz", s.center_xz); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("radius_m"))               { if (auto st = read_f32_strict(*f, "settlement.radius_m", s.radius_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("blend_margin_m"))         { if (auto st = read_f32_strict(*f, "settlement.blend_margin_m", s.blend_margin_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("exclusion_margin_m"))     { if (auto st = read_f32_strict(*f, "settlement.exclusion_margin_m", s.exclusion_margin_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("plaza_radius_m"))         { if (auto st = read_f32_strict(*f, "settlement.plaza_radius_m", s.plaza_radius_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("ring_road_width_m"))      { if (auto st = read_f32_strict(*f, "settlement.ring_road_width_m", s.ring_road_width_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("use_explicit_elevation")) { if (auto st = read_bool_strict(*f, "settlement.use_explicit_elevation", s.use_explicit_elevation); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("target_elevation_m"))     { if (auto st = read_f32_strict(*f, "settlement.target_elevation_m", s.target_elevation_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("building_count"))         { if (auto st = read_u32_strict(*f, "settlement.building_count", s.building_count); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("wall_segment_count"))     { if (auto st = read_u32_strict(*f, "settlement.wall_segment_count", s.wall_segment_count); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("lantern_count"))          { if (auto st = read_u32_strict(*f, "settlement.lantern_count", s.lantern_count); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("npc_spawn_count"))        { if (auto st = read_u32_strict(*f, "settlement.npc_spawn_count", s.npc_spawn_count); !st) return std::unexpected(st.error()); }
            if (const auto* f = sj.find("seed_offset"))            { if (auto st = read_u32_strict(*f, "settlement.seed_offset", s.seed_offset); !st) return std::unexpected(st.error()); }
            spec.settlements.push_back(std::move(s));
        }
    }

    if (const auto* gv = root.find("ground")) {
        if (!gv->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "'ground' must be a JSON array"));
        if (gv->array_val.size() > 4u) return std::unexpected(make_error(ErrorCode::ValidationError, "Too many entries in 'ground'"));
        for (const scene::JsonValue& gj : gv->array_val) {
            if (auto st = reject_unknown_keys(gj, "ground[]", {"kind", "albedo_tex_uri", "tile_m", "tint", "roughness"}); !st) {
                return std::unexpected(st.error());
            }
            GroundTextureSpec g{};
            std::string kind;
            const auto* kf = gj.find("kind");
            if (!kf) return std::unexpected(make_error(ErrorCode::ParseError, "An entry of 'ground' has no 'kind'"));
            if (auto st = read_str_strict(*kf, "ground.kind", kind); !st) return std::unexpected(st.error());
            if (!parse_ground_kind(kind, g.kind)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Invalid ground.kind '" + kind + "' (grass, dirt, rock or snow)"));
            }
            if (const auto* f = gj.find("albedo_tex_uri")) { if (auto st = read_str_strict(*f, "ground.albedo_tex_uri", g.albedo_tex_uri); !st) return std::unexpected(st.error()); }
            if (const auto* f = gj.find("tile_m"))         { if (auto st = read_f32_strict(*f, "ground.tile_m", g.tile_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = gj.find("tint"))           { if (auto st = read_f3_strict(*f, "ground.tint", g.tint); !st) return std::unexpected(st.error()); }
            if (const auto* f = gj.find("roughness"))      { if (auto st = read_f32_strict(*f, "ground.roughness", g.roughness); !st) return std::unexpected(st.error()); }
            spec.ground.push_back(std::move(g));
        }
    }

    if (const auto* srv = root.find("scatter_rules")) {
        if (!srv->is_array()) return std::unexpected(make_error(ErrorCode::ParseError, "'scatter_rules' must be a JSON array"));
        if (srv->array_val.size() > kMaxPcgScatterRules) return std::unexpected(make_error(ErrorCode::ValidationError, "Too many scatter_rules"));
        for (const scene::JsonValue& rj : srv->array_val) {
            if (auto st = reject_unknown_keys(rj, "scatter_rules[]", {
                    "name", "category", "mesh_uri", "albedo_tex_uri", "albedo", "roughness", "metallic",
                    "allowed_biomes", "min_height_m", "max_height_m", "min_slope_deg", "max_slope_deg",
                    "min_spacing_m", "density", "density_noise_freq", "density_noise_threshold",
                    "min_scale", "max_scale", "align_to_normal", "wind_strength", "wind_frequency",
                    "cull_distance_m", "max_instances", "cast_shadows", "double_sided",
                    "respect_exclusion_mask", "seed_offset"}); !st) {
                return std::unexpected(st.error());
            }
            ScatterRuleSpec r{};
            if (const auto* f = rj.find("name"))     { if (auto st = read_str_strict(*f, "scatter.name", r.name); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("category")) {
                std::string cs;
                if (auto st = read_str_strict(*f, "scatter.category", cs); !st) return std::unexpected(st.error());
                if (!parse_scatter_category(cs, r.category)) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid scatter.category: " + cs));
                }
            }
            if (const auto* f = rj.find("mesh_uri"))  { if (auto st = read_str_strict(*f, "scatter.mesh_uri", r.mesh_uri); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("albedo_tex_uri")) { if (auto st = read_str_strict(*f, "scatter.albedo_tex_uri", r.albedo_tex_uri); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("albedo"))    { if (auto st = read_f4_strict(*f, "scatter.albedo", r.albedo); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("roughness")) { if (auto st = read_f32_strict(*f, "scatter.roughness", r.roughness); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("metallic"))  { if (auto st = read_f32_strict(*f, "scatter.metallic", r.metallic); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("allowed_biomes")) {
                if (!f->is_array() || f->array_val.size() > 16u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid scatter.allowed_biomes"));
                }
                for (const scene::JsonValue& bj : f->array_val) {
                    std::string bs;
                    if (auto st = read_str_strict(bj, "scatter.allowed_biomes[]", bs); !st) return std::unexpected(st.error());
                    BiomeType bt{};
                    if (!parse_biome_type(bs, bt)) {
                        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid biome name: " + bs));
                    }
                    r.allowed_biomes.push_back(bt);
                }
            }
            if (const auto* f = rj.find("min_height_m"))            { if (auto st = read_f32_strict(*f, "scatter.min_height_m", r.min_height_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("max_height_m"))            { if (auto st = read_f32_strict(*f, "scatter.max_height_m", r.max_height_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("min_slope_deg"))           { if (auto st = read_f32_strict(*f, "scatter.min_slope_deg", r.min_slope_deg); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("max_slope_deg"))           { if (auto st = read_f32_strict(*f, "scatter.max_slope_deg", r.max_slope_deg); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("min_spacing_m"))           { if (auto st = read_f32_strict(*f, "scatter.min_spacing_m", r.min_spacing_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("density"))                 { if (auto st = read_f32_strict(*f, "scatter.density", r.density); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("density_noise_freq"))      { if (auto st = read_f32_strict(*f, "scatter.density_noise_freq", r.density_noise_freq); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("density_noise_threshold")) { if (auto st = read_f32_strict(*f, "scatter.density_noise_threshold", r.density_noise_threshold); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("min_scale"))               { if (auto st = read_f32_strict(*f, "scatter.min_scale", r.min_scale); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("max_scale"))               { if (auto st = read_f32_strict(*f, "scatter.max_scale", r.max_scale); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("align_to_normal"))         { if (auto st = read_f32_strict(*f, "scatter.align_to_normal", r.align_to_normal); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("wind_strength"))           { if (auto st = read_f32_strict(*f, "scatter.wind_strength", r.wind_strength); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("wind_frequency"))          { if (auto st = read_f32_strict(*f, "scatter.wind_frequency", r.wind_frequency); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("cull_distance_m"))         { if (auto st = read_f32_strict(*f, "scatter.cull_distance_m", r.cull_distance_m); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("max_instances"))           { if (auto st = read_u32_strict(*f, "scatter.max_instances", r.max_instances); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("cast_shadows"))            { if (auto st = read_bool_strict(*f, "scatter.cast_shadows", r.cast_shadows); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("double_sided"))            { if (auto st = read_bool_strict(*f, "scatter.double_sided", r.double_sided); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("respect_exclusion_mask"))  { if (auto st = read_bool_strict(*f, "scatter.respect_exclusion_mask", r.respect_exclusion_mask); !st) return std::unexpected(st.error()); }
            if (const auto* f = rj.find("seed_offset"))             { if (auto st = read_u32_strict(*f, "scatter.seed_offset", r.seed_offset); !st) return std::unexpected(st.error()); }
            spec.scatter_rules.push_back(std::move(r));
        }
    }

    if (const auto* pv = root.find("partition")) {
        if (auto st = reject_unknown_keys(*pv, "partition", {
                "cells_x", "cells_z", "load_radius_m", "unload_radius_m",
                "hlod_radius_m", "max_commits_per_frame", "tile_resolution", "generate_hlod"}); !st) {
            return std::unexpected(st.error());
        }
        if (const auto* f = pv->find("cells_x"))               { if (auto st = read_u32_strict(*f, "partition.cells_x", spec.partition.cells_x); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("cells_z"))               { if (auto st = read_u32_strict(*f, "partition.cells_z", spec.partition.cells_z); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("load_radius_m"))         { if (auto st = read_f32_strict(*f, "partition.load_radius_m", spec.partition.load_radius_m); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("unload_radius_m"))       { if (auto st = read_f32_strict(*f, "partition.unload_radius_m", spec.partition.unload_radius_m); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("hlod_radius_m"))         { if (auto st = read_f32_strict(*f, "partition.hlod_radius_m", spec.partition.hlod_radius_m); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("max_commits_per_frame")) { if (auto st = read_u32_strict(*f, "partition.max_commits_per_frame", spec.partition.max_commits_per_frame); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("tile_resolution"))       { if (auto st = read_u32_strict(*f, "partition.tile_resolution", spec.partition.tile_resolution); !st) return std::unexpected(st.error()); }
        if (const auto* f = pv->find("generate_hlod"))         { if (auto st = read_bool_strict(*f, "partition.generate_hlod", spec.partition.generate_hlod); !st) return std::unexpected(st.error()); }
    }

    if (auto vst = validate_pcg_spec(spec); !vst) {
        return std::unexpected(vst.error());
    }
    return spec;
}

Result<PcgEnvironmentSpec> load_stpcg(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed to open .stpcg file: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz <= 0 || static_cast<size_t>(sz) > kMaxPcgJsonBytes) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stpcg file size: " + path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\0');
    if (!ifs.read(text.data(), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to read .stpcg file: " + path.string()));
    }
    return parse_stpcg_json(text);
}

std::string serialize_stpcg_json(const PcgEnvironmentSpec& spec, int indent) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("schema_version", static_cast<uint64_t>(spec.schema_version));
    root.set("name", spec.name);
    if (spec.seed <= 9007199254740992ULL) {
        root.set("seed", spec.seed);
    } else {
        root.set("seed", std::to_string(spec.seed));
    }
    root.set("world_size_m", static_cast<double>(spec.world_size_m));
    root.set("resolution", static_cast<uint64_t>(spec.resolution));
    root.set("height_scale_m", static_cast<double>(spec.height_scale_m));

    scene::JsonValue mj = scene::JsonValue::make_object();
    mj.set("octaves", static_cast<uint64_t>(spec.macro.octaves));
    mj.set("base_frequency", static_cast<double>(spec.macro.base_frequency));
    mj.set("lacunarity", static_cast<double>(spec.macro.lacunarity));
    mj.set("gain", static_cast<double>(spec.macro.gain));
    mj.set("ridge_weight", static_cast<double>(spec.macro.ridge_weight));
    mj.set("warp_strength_m", static_cast<double>(spec.macro.warp_strength_m));
    mj.set("temperature_scale", static_cast<double>(spec.macro.temperature_scale));
    mj.set("moisture_scale", static_cast<double>(spec.macro.moisture_scale));
    mj.set("sea_level_m", static_cast<double>(spec.macro.sea_level_m));
    mj.set("alpine_altitude_m", static_cast<double>(spec.macro.alpine_altitude_m));
    root.set("macro", std::move(mj));

    scene::JsonValue ej = scene::JsonValue::make_object();
    ej.set("enabled", spec.erosion.enabled);
    ej.set("hydraulic_droplets", static_cast<uint64_t>(spec.erosion.hydraulic_droplets));
    ej.set("max_droplet_steps", static_cast<uint64_t>(spec.erosion.max_droplet_steps));
    ej.set("inertia", static_cast<double>(spec.erosion.inertia));
    ej.set("sediment_capacity_factor", static_cast<double>(spec.erosion.sediment_capacity_factor));
    ej.set("min_sediment_capacity", static_cast<double>(spec.erosion.min_sediment_capacity));
    ej.set("erode_speed", static_cast<double>(spec.erosion.erode_speed));
    ej.set("deposit_speed", static_cast<double>(spec.erosion.deposit_speed));
    ej.set("evaporate_speed", static_cast<double>(spec.erosion.evaporate_speed));
    ej.set("gravity", static_cast<double>(spec.erosion.gravity));
    ej.set("erosion_brush_radius", static_cast<uint64_t>(spec.erosion.erosion_brush_radius));
    ej.set("thermal_iterations", static_cast<uint64_t>(spec.erosion.thermal_iterations));
    ej.set("talus_angle_deg", static_cast<double>(spec.erosion.talus_angle_deg));
    ej.set("thermal_rate", static_cast<double>(spec.erosion.thermal_rate));
    root.set("erosion", std::move(ej));

    scene::JsonValue sarr = scene::JsonValue::make_array();
    for (const SplineCarveSpec& sp : spec.splines) {
        scene::JsonValue sj = scene::JsonValue::make_object();
        sj.set("name", sp.name);
        sj.set("kind", std::string(spline_kind_to_string(sp.kind)));
        scene::JsonValue cpa = scene::JsonValue::make_array();
        for (Float2 cp : sp.control_points_xz) cpa.push_back(f2_json(cp));
        sj.set("control_points_xz", std::move(cpa));
        sj.set("half_width_m", static_cast<double>(sp.half_width_m));
        sj.set("blend_width_m", static_cast<double>(sp.blend_width_m));
        sj.set("carve_depth_m", static_cast<double>(sp.carve_depth_m));
        sj.set("exclusion_margin_m", static_cast<double>(sp.exclusion_margin_m));
        sj.set("samples_per_segment", static_cast<uint64_t>(sp.samples_per_segment));
        sj.set("place_roadside_lanterns", sp.place_roadside_lanterns);
        sj.set("lantern_spacing_m", static_cast<double>(sp.lantern_spacing_m));
        sarr.push_back(std::move(sj));
    }
    root.set("splines", std::move(sarr));

    scene::JsonValue starr = scene::JsonValue::make_array();
    for (const SettlementSpec& s : spec.settlements) {
        scene::JsonValue sj = scene::JsonValue::make_object();
        sj.set("name", s.name);
        sj.set("center_xz", f2_json(s.center_xz));
        sj.set("radius_m", static_cast<double>(s.radius_m));
        sj.set("blend_margin_m", static_cast<double>(s.blend_margin_m));
        sj.set("exclusion_margin_m", static_cast<double>(s.exclusion_margin_m));
        sj.set("plaza_radius_m", static_cast<double>(s.plaza_radius_m));
        sj.set("ring_road_width_m", static_cast<double>(s.ring_road_width_m));
        sj.set("use_explicit_elevation", s.use_explicit_elevation);
        sj.set("target_elevation_m", static_cast<double>(s.target_elevation_m));
        sj.set("building_count", static_cast<uint64_t>(s.building_count));
        sj.set("wall_segment_count", static_cast<uint64_t>(s.wall_segment_count));
        sj.set("lantern_count", static_cast<uint64_t>(s.lantern_count));
        sj.set("npc_spawn_count", static_cast<uint64_t>(s.npc_spawn_count));
        sj.set("seed_offset", static_cast<uint64_t>(s.seed_offset));
        if (!s.kit.empty()) {
            scene::JsonValue kit = scene::JsonValue::make_array();
            for (const SettlementKitPiece& piece : s.kit) {
                scene::JsonValue pj = scene::JsonValue::make_object();
                pj.set("kind", std::string(settlement_slot_kind_to_string(piece.kind)));
                pj.set("prefab", piece.prefab);
                scene::JsonValue size = scene::JsonValue::make_array();
                for (const float side : {piece.size.x, piece.size.y, piece.size.z}) {
                    size.push_back(scene::JsonValue(static_cast<double>(side)));
                }
                pj.set("size", std::move(size));
                kit.push_back(std::move(pj));
            }
            sj.set("kit", std::move(kit));
        }
        starr.push_back(std::move(sj));
    }
    root.set("settlements", std::move(starr));

    scene::JsonValue rarr = scene::JsonValue::make_array();
    for (const ScatterRuleSpec& r : spec.scatter_rules) {
        scene::JsonValue rj = scene::JsonValue::make_object();
        rj.set("name", r.name);
        rj.set("category", std::string(scatter_category_to_string(r.category)));
        rj.set("mesh_uri", r.mesh_uri);
        if (!r.albedo_tex_uri.empty()) rj.set("albedo_tex_uri", r.albedo_tex_uri);
        rj.set("albedo", f4_json(r.albedo));
        rj.set("roughness", static_cast<double>(r.roughness));
        rj.set("metallic", static_cast<double>(r.metallic));
        scene::JsonValue ba = scene::JsonValue::make_array();
        for (BiomeType bt : r.allowed_biomes) ba.push_back(std::string(biome_type_to_string(bt)));
        rj.set("allowed_biomes", std::move(ba));
        rj.set("min_height_m", static_cast<double>(r.min_height_m));
        rj.set("max_height_m", static_cast<double>(r.max_height_m));
        rj.set("min_slope_deg", static_cast<double>(r.min_slope_deg));
        rj.set("max_slope_deg", static_cast<double>(r.max_slope_deg));
        rj.set("min_spacing_m", static_cast<double>(r.min_spacing_m));
        rj.set("density", static_cast<double>(r.density));
        rj.set("density_noise_freq", static_cast<double>(r.density_noise_freq));
        rj.set("density_noise_threshold", static_cast<double>(r.density_noise_threshold));
        rj.set("min_scale", static_cast<double>(r.min_scale));
        rj.set("max_scale", static_cast<double>(r.max_scale));
        rj.set("align_to_normal", static_cast<double>(r.align_to_normal));
        rj.set("wind_strength", static_cast<double>(r.wind_strength));
        rj.set("wind_frequency", static_cast<double>(r.wind_frequency));
        rj.set("cull_distance_m", static_cast<double>(r.cull_distance_m));
        rj.set("max_instances", static_cast<uint64_t>(r.max_instances));
        rj.set("cast_shadows", r.cast_shadows);
        rj.set("double_sided", r.double_sided);
        rj.set("respect_exclusion_mask", r.respect_exclusion_mask);
        rj.set("seed_offset", static_cast<uint64_t>(r.seed_offset));
        rarr.push_back(std::move(rj));
    }
    root.set("scatter_rules", std::move(rarr));

    if (!spec.ground.empty()) {
        scene::JsonValue garr = scene::JsonValue::make_array();
        for (const GroundTextureSpec& g : spec.ground) {
            scene::JsonValue gj = scene::JsonValue::make_object();
            gj.set("kind", std::string(ground_kind_to_string(g.kind)));
            gj.set("albedo_tex_uri", g.albedo_tex_uri);
            gj.set("tile_m", static_cast<double>(g.tile_m));
            gj.set("tint", f3_json(g.tint));
            gj.set("roughness", static_cast<double>(g.roughness));
            garr.push_back(std::move(gj));
        }
        root.set("ground", std::move(garr));
    }

    scene::JsonValue pj = scene::JsonValue::make_object();
    pj.set("cells_x", static_cast<uint64_t>(spec.partition.cells_x));
    pj.set("cells_z", static_cast<uint64_t>(spec.partition.cells_z));
    pj.set("load_radius_m", static_cast<double>(spec.partition.load_radius_m));
    pj.set("unload_radius_m", static_cast<double>(spec.partition.unload_radius_m));
    pj.set("hlod_radius_m", static_cast<double>(spec.partition.hlod_radius_m));
    pj.set("max_commits_per_frame", static_cast<uint64_t>(spec.partition.max_commits_per_frame));
    pj.set("tile_resolution", static_cast<uint64_t>(spec.partition.tile_resolution));
    pj.set("generate_hlod", spec.partition.generate_hlod);
    root.set("partition", std::move(pj));

    return scene::dump_json(root, indent);
}

Status save_stpcg(const std::filesystem::path& path, const PcgEnvironmentSpec& spec) {
    if (auto vst = validate_pcg_spec(spec); !vst) return vst;
    return write_text_atomic(path, serialize_stpcg_json(spec, 2));
}

// ============================================================================
// Main Deterministic 4-Stage Environment Pipeline
// ============================================================================

Result<PcgEnvironmentResult> generate_pcg_environment(const PcgEnvironmentSpec& spec) {
    if (auto vst = validate_pcg_spec(spec); !vst) {
        return std::unexpected(vst.error());
    }

    PcgEnvironmentResult env{};
    env.spec = spec;
    env.terrain = std::make_shared<terrain::TerrainData>();
    if (auto st = env.terrain->create_flat(spec.resolution, spec.resolution,
                                           spec.world_size_m, spec.world_size_m,
                                           0.0f, spec.height_scale_m); !st) {
        return std::unexpected(st.error());
    }
    env.terrain->layers() = make_pcg_terrain_layers(spec.ground, spec.world_size_m);

    const uint32_t res = spec.resolution;
    const size_t total_verts = static_cast<size_t>(res) * res;
    env.biome_map.assign(total_verts, BiomeType::TemperateForest);
    env.exclusion_mask.assign(total_verts, 0u);

    // Stage 1: Multi-biome macro terrain synthesis
    PcgRng macro_rng;
    macro_rng.seed(spec.seed ^ 0x42A1B10EULL, 3u);
    const float climate_angle = macro_rng.next_range(0.0f, kTwoPi);
    const float rot_cos = std::cos(climate_angle);
    const float rot_sin = std::sin(climate_angle);

    const Float3 org = env.terrain->origin();
    const float cx_step = env.terrain->cell_size_x();
    const float cz_step = env.terrain->cell_size_z();

    for (uint32_t iz = 0u; iz < res; ++iz) {
        const float wz = org.z + static_cast<float>(iz) * cz_step;
        for (uint32_t ix = 0u; ix < res; ++ix) {
            const float wx = org.x + static_cast<float>(ix) * cx_step;
            const BiomeFieldSample bs = evaluate_macro_biome_vertex(wx, wz, spec, rot_cos, rot_sin);
            const size_t idx = static_cast<size_t>(iz) * res + ix;
            env.terrain->heights()[idx] = std::isfinite(bs.height_m) ? std::max(0.0f, bs.height_m) : 0.0f;
            env.biome_map[idx] = bs.dominant;
            write_normalized_splat(*env.terrain, ix, iz, bs.splat);
        }
    }
    env.terrain->recompute_bounds();

    // Stage 2: Hydraulic & Thermal Erosion
    env.erosion_stats = run_hydraulic_and_thermal_erosion(*env.terrain, spec.erosion, spec.seed);

    // Stage 3A: Road & River Spline Carving
    env.carved_splines.reserve(spec.splines.size());
    for (const SplineCarveSpec& sp : spec.splines) {
        CarvedSplineResult csr = carve_single_spline(sp, *env.terrain, env.biome_map, env.exclusion_mask);
        if (csr.kind == SplineKind::Road) {
            env.carved_road_length_m += static_cast<double>(csr.length_m);
            ++env.road_count;
        } else {
            env.carved_river_length_m += static_cast<double>(csr.length_m);
            ++env.river_count;
        }
        env.carved_splines.push_back(std::move(csr));
    }

    // Stage 3B: Settlement Plateau Flattening & Town Layout
    env.settlements.reserve(spec.settlements.size());
    for (const SettlementSpec& s : spec.settlements) {
        SettlementResult sr = carve_and_layout_settlement(s, env.carved_splines, *env.terrain, env.exclusion_mask, spec.seed);
        env.total_settlement_slots += static_cast<uint32_t>(sr.slots.size());
        env.max_settlement_interior_slope_deg = std::max(env.max_settlement_interior_slope_deg, sr.max_interior_slope_deg);
        env.settlements.push_back(std::move(sr));
    }

    // Finalize terrain bounds & biome distribution stats
    env.terrain->recompute_bounds();
    env.terrain->bump_revision();

    std::array<uint64_t, kBiomeCount> b_counts{};
    for (BiomeType b : env.biome_map) {
        ++b_counts[static_cast<size_t>(b)];
    }
    env.biome_count_present = 0u;
    for (size_t b = 0u; b < kBiomeCount; ++b) {
        env.biome_percentages[b] = (total_verts > 0u)
            ? (100.0 * static_cast<double>(b_counts[b]) / static_cast<double>(total_verts))
            : 0.0;
        if (b_counts[b] > 0ULL) ++env.biome_count_present;
    }

    // Stage 4: Biome-Driven Poisson-Disc Scatter with Strict Exclusion Masks
    run_poisson_scatter(env);

    // Stage 5: Canonical FNV-1a + SHA-256 Content Hashes
    env.hashes = compute_pcg_content_hashes(env);
    return env;
}

// ============================================================================
// Stage 5: World Partition Streaming Cell Bake
// ============================================================================

namespace {

// The model of a town piece in its place. `to_asset_dir` leads from the scene's folder to the world's.
[[nodiscard]] scene::ScenePrefabInstance kit_instance(const std::string& world_name, const SettlementSlot& slot,
                                                      std::string_view to_asset_dir) {
    scene::ScenePrefabInstance pi{};
    pi.instance_id = scene::EntityId::from_path(world_name, slot.name);
    pi.name = slot.name;
    pi.prefab_uri = std::string(to_asset_dir) + slot.prefab_uri;
    pi.pos = Float3{slot.position.x, slot.position.y - slot.size.y * 0.5f, slot.position.z};
    pi.rot = Float3{0.0f, degrees(slot.yaw_rad), 0.0f};
    pi.scale = Float3{slot.size.x / slot.prefab_size.x, slot.size.y / slot.prefab_size.y,
                      slot.size.z / slot.prefab_size.z};
    return pi;
}

// Copies a file of a world, and every file it refers to, from one folder to another under the same relative path.
// `done` holds the paths that are already there.
[[nodiscard]] Status copy_with_references(const std::filesystem::path& from, const std::filesystem::path& to,
                                          const std::string& rel, std::unordered_set<std::string>& done) {
    if (!done.insert(rel).second) return {};
    if (!scene::is_safe_partition_relative_path(rel)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "World asset is outside its folder: " + rel));
    }
    std::error_code ec;
    const std::filesystem::path src = from / rel;
    const std::filesystem::path dst = to / rel;
    if (!std::filesystem::is_regular_file(src, ec)) {
        return std::unexpected(make_error(ErrorCode::IoError, "World asset not found: " + src.generic_string()));
    }
    if (!std::filesystem::equivalent(src, dst, ec)) {
        std::filesystem::create_directories(dst.parent_path(), ec);
        for (const std::string_view sidecar : {"", ".stmeta"}) { // a .stmeta says how its file is to be read
            std::filesystem::path s = src;
            std::filesystem::path d = dst;
            s += sidecar;
            d += sidecar;
            if (!sidecar.empty() && !std::filesystem::is_regular_file(s, ec)) continue;
            std::filesystem::copy_file(s, d, std::filesystem::copy_options::overwrite_existing, ec);
            if (ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError, std::format("Failed to copy world asset {}: {}", rel, ec.message())));
            }
        }
    }
    auto refs = assets::extract_asset_file_references(src);
    if (!refs) return std::unexpected(refs.error());
    for (const assets::AssetDependencyEdge& ref : *refs) {
        if (ref.raw_uri.starts_with("asset://")) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{} names {}; the files of a world must refer to each other by relative path", rel, ref.raw_uri)));
        }
        if (ref.raw_uri.empty() || !is_pcg_file_uri(ref.raw_uri)) continue;
        const std::filesystem::path next = (std::filesystem::path(rel).parent_path() / ref.raw_uri).lexically_normal();
        if (auto st = copy_with_references(from, to, next.generic_string(), done); !st) return st;
    }
    return {};
}

// The land of one cell as a coarse mesh around the middle of the cell, which the streamer shows while the cell itself is
// too far away to be loaded. Its edges hang down a little, because the cells next to it can be drawn in full detail.
assets::MeshData make_distant_land(const terrain::TerrainData& land, float x0, float z0, float cell_size_m) {
    constexpr uint32_t kQuads = 32u;
    constexpr uint32_t kRow = kQuads + 1u;
    const float step = cell_size_m / static_cast<float>(kQuads);
    const float half = cell_size_m * 0.5f;
    assets::MeshData mesh;
    mesh.vertices.reserve(size_t{kRow} * kRow + size_t{8u} * kRow);
    mesh.indices.reserve(size_t{6u} * kQuads * (kQuads + 4u));

    const auto add_vertex = [&](uint32_t ix, uint32_t iz, float drop) {
        const float lx = static_cast<float>(ix) * step;
        const float lz = static_cast<float>(iz) * step;
        const float wx = x0 + lx;
        const float wz = z0 + lz;
        // The slope between the neighbouring vertices: the finest slope would make single vertices flash
        const Vec3 normal = normalize(Vec3(land.sample_height(wx - step, wz) - land.sample_height(wx + step, wz), 2.0f * step,
                                           land.sample_height(wx, wz - step) - land.sample_height(wx, wz + step)));
        const Vec3 tangent = normalize(Vec3(normal.y, -normal.x, 0.0f));
        mesh.vertices.push_back(assets::pack_vertex(
            Float3{lx - half, land.sample_height(wx, wz) - drop, lz - half}, Float3(normal), Float3(tangent),
            Float2{lx / cell_size_m, lz / cell_size_m}));
        return static_cast<uint32_t>(mesh.vertices.size() - 1u);
    };
    const auto add_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        mesh.indices.insert(mesh.indices.end(), {a, b, c, a, c, d});
    };

    for (uint32_t iz = 0u; iz < kRow; ++iz) {
        for (uint32_t ix = 0u; ix < kRow; ++ix) {
            (void)add_vertex(ix, iz, 0.0f);
        }
    }
    for (uint32_t iz = 0u; iz < kQuads; ++iz) {
        for (uint32_t ix = 0u; ix < kQuads; ++ix) {
            const uint32_t a = iz * kRow + ix;
            add_quad(a, a + kRow, a + kRow + 1u, a + 1u);
        }
    }
    for (uint32_t k = 0u; k < kQuads; ++k) { // walking round the cell with the land on the left
        for (const auto& [ax, az, bx, bz] : {std::array{k, kQuads, k + 1u, kQuads}, std::array{kQuads, k + 1u, kQuads, k},
                                             std::array{k + 1u, 0u, k, 0u}, std::array{0u, k, 0u, k + 1u}}) {
            const uint32_t low_a = add_vertex(ax, az, step);
            const uint32_t low_b = add_vertex(bx, bz, step);
            add_quad(az * kRow + ax, low_a, low_b, bz * kRow + bx);
        }
    }
    assets::compute_mesh_bounds(mesh);
    return mesh;
}

} // namespace

Result<PcgBakeResult> bake_pcg_streaming_cells(const PcgEnvironmentResult& env,
                                               const std::filesystem::path& out_dir,
                                               const PcgBakeOptions& options) {
    if (!env.terrain || !env.terrain->is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot bake invalid PcgEnvironmentResult"));
    }
    if (out_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty output directory for PCG streaming bake"));
    }
    if (!is_safe_pcg_path_segment(options.world_manifest_filename) ||
        !is_safe_pcg_path_segment(options.partition_manifest_filename) ||
        !is_safe_pcg_path_segment(options.base_scene_filename) ||
        !is_safe_pcg_path_segment(options.spec_filename) ||
        !is_safe_pcg_path_segment(options.cells_subdir) ||
        !is_safe_pcg_path_segment(options.tiles_subdir) ||
        options.cells_subdir == options.tiles_subdir ||
        options.world_manifest_filename == options.partition_manifest_filename ||
        options.world_manifest_filename == options.base_scene_filename ||
        options.partition_manifest_filename == options.base_scene_filename) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unsafe or colliding PcgBakeOptions path segment"));
    }

    const PcgEnvironmentSpec& spec = env.spec;
    const PartitionBakeSpec& pb = spec.partition;
    const uint32_t cells_x = pb.cells_x;
    const uint32_t cells_z = pb.cells_z;
    const float half_w = spec.world_size_m * 0.5f;
    const float cell_size_m = spec.world_size_m / static_cast<float>(cells_x);

    std::error_code ec;
    const std::filesystem::path cells_dir = out_dir / options.cells_subdir;
    const std::filesystem::path tiles_dir = out_dir / options.tiles_subdir;
    std::filesystem::create_directories(cells_dir, ec);
    if (ec) return std::unexpected(make_error(ErrorCode::IoError, "Failed to create cells directory: " + ec.message()));
    std::filesystem::create_directories(tiles_dir, ec);
    if (ec) return std::unexpected(make_error(ErrorCode::IoError, "Failed to create tiles directory: " + ec.message()));

    PcgBakeResult bake{};
    bake.out_dir = out_dir;
    bake.world_manifest_path = out_dir / options.world_manifest_filename;
    bake.partition_manifest_path = out_dir / options.partition_manifest_filename;
    bake.base_scene_path = out_dir / options.base_scene_filename;
    bake.spec_path = out_dir / options.spec_filename;

    // Bring along the models the towns and the scattered things use
    {
        std::unordered_set<std::string> copied;
        for (const SettlementSpec& s : spec.settlements) {
            for (const SettlementKitPiece& piece : s.kit) {
                if (auto st = copy_with_references(options.asset_dir, out_dir, piece.prefab, copied); !st) {
                    return std::unexpected(st.error());
                }
            }
        }
        for (const ScatterRuleSpec& r : spec.scatter_rules) {
            for (const std::string& uri : {r.mesh_uri, r.albedo_tex_uri}) {
                if (uri.empty() || !is_pcg_file_uri(uri)) continue;
                if (auto st = copy_with_references(options.asset_dir, out_dir, uri, copied); !st) {
                    return std::unexpected(st.error());
                }
            }
        }
        for (const GroundTextureSpec& g : spec.ground) {
            if (auto st = copy_with_references(options.asset_dir, out_dir, g.albedo_tex_uri, copied); !st) {
                return std::unexpected(st.error());
            }
        }
        bake.copied_asset_files = static_cast<uint32_t>(copied.size());
    }

    // Determine tile grid resolution (exact vertex slice when divisible AND >= kMinPcgGridResolution, else clean resample)
    const uint32_t global_res = env.terrain->width();
    const bool exact_slice = (pb.tile_resolution == 0u) &&
                             (((global_res - 1u) % cells_x) == 0u) &&
                             (((global_res - 1u) % cells_z) == 0u) &&
                             (((global_res - 1u) / cells_x + 1u) >= kMinPcgGridResolution);
    const uint32_t tile_res = exact_slice
        ? ((global_res - 1u) / cells_x + 1u)
        : ((pb.tile_resolution >= kMinPcgGridResolution) ? pb.tile_resolution : 65u);

    // Base scene with scenic camera, sun light, and sky/atmosphere
    {
        scene::SceneDocument base_doc{};
        base_doc.name = spec.name + "_Base";
        base_doc.settings.ambient = Float3{0.18f, 0.21f, 0.26f};
        base_doc.settings.fog_density = 0.00045f;
        base_doc.settings.fog_height_falloff = 0.025f;
        base_doc.settings.fog_start = 25.0f;
        base_doc.settings.fog_color = Float3{0.62f, 0.72f, 0.85f};

        Float3 cam_target{0.0f, env.terrain->sample_height(0.0f, 0.0f), 0.0f};
        if (!env.settlements.empty()) {
            const auto& s0 = env.settlements[0];
            cam_target = Float3{s0.center_xz.x, s0.plateau_elevation_m + 3.0f, s0.center_xz.y};
        }
        const float cam_dist = std::min(spec.world_size_m * 0.25f, 110.0f);
        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = Float3{cam_target.x + cam_dist * 0.75f, cam_target.y + cam_dist * 0.42f, cam_target.z + cam_dist * 0.75f};
        cam.look_at = cam_target;
        cam.fov = 55.0f;
        cam.near_z = 0.25f;
        cam.far_z = std::max(1200.0f, spec.world_size_m * 1.25f);
        cam.primary = true;
        base_doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = Float3{-0.42f, -0.78f, -0.46f};
        sun.color = Float3{1.0f, 0.96f, 0.88f};
        sun.intensity = 3.6f;
        sun.cast_shadows = true;
        base_doc.lights.push_back(sun);

        scene::SceneEntity atmo{};
        atmo.name = "WorldAtmosphere";
        atmo.id = scene::EntityId::from_path(spec.name, "WorldAtmosphere");
        scene::SceneAtmosphere sa{};
        sa.sun_elevation_deg = 44.0f;
        sa.sun_azimuth_deg = 220.0f;
        sa.aerial_perspective_strength = 0.75f;
        sa.enabled = true;
        atmo.atmosphere = sa;
        base_doc.entities.push_back(std::move(atmo));

        if (auto st = scene::save_stscene(bake.base_scene_path, base_doc); !st) {
            return std::unexpected(st.error());
        }
    }

    // Prepare WorldPartitionManifest
    scene::WorldPartitionManifest manifest{};
    manifest.schema_version = scene::kCurrentWorldPartitionVersion;
    manifest.name = spec.name;
    manifest.base_scene_path = options.base_scene_filename;
    manifest.grid.cell_size_m = cell_size_m;
    manifest.grid.load_radius_m = pb.load_radius_m;
    manifest.grid.unload_radius_m = pb.unload_radius_m;
    manifest.grid.hlod_radius_m = pb.hlod_radius_m;
    manifest.grid.origin_xz = Float2{-half_w, -half_w};
    manifest.grid.max_commits_per_frame = pb.max_commits_per_frame;

    auto cell_index_for_xz = [&](float wx, float wz) noexcept -> std::pair<uint32_t, uint32_t> {
        const uint32_t cx = std::min(static_cast<uint32_t>(std::max(0.0f, std::floor((wx + half_w) / cell_size_m))), cells_x - 1u);
        const uint32_t cz = std::min(static_cast<uint32_t>(std::max(0.0f, std::floor((wz + half_w) / cell_size_m))), cells_z - 1u);
        return {cx, cz};
    };

    // Bucket scatter instances and settlement slots into owning cells
    const size_t total_cells = static_cast<size_t>(cells_x) * cells_z;
    std::vector<std::vector<const SettlementSlot*>> cell_slots(total_cells);
    for (const SettlementResult& sr : env.settlements) {
        for (const SettlementSlot& sl : sr.slots) {
            const auto [cx, cz] = cell_index_for_xz(sl.position.x, sl.position.z);
            cell_slots[static_cast<size_t>(cz) * cells_x + cx].push_back(&sl);
        }
    }

    std::vector<std::vector<const PcgScatterInstance*>> cell_scatter(total_cells);
    for (const PcgScatterInstance& inst : env.scatter_instances) {
        const auto [cx, cz] = cell_index_for_xz(inst.position.x, inst.position.z);
        cell_scatter[static_cast<size_t>(cz) * cells_x + cx].push_back(&inst);
    }

    for (uint32_t cz = 0u; cz < cells_z; ++cz) {
        for (uint32_t cx = 0u; cx < cells_x; ++cx) {
            const size_t cidx = static_cast<size_t>(cz) * cells_x + cx;
            const float x0 = -half_w + static_cast<float>(cx) * cell_size_m;
            const float z0 = -half_w + static_cast<float>(cz) * cell_size_m;
            const float x1 = x0 + cell_size_m;
            const float z1 = z0 + cell_size_m;
            const float center_x = 0.5f * (x0 + x1);
            const float center_z = 0.5f * (z0 + z1);

            // 1. Build & save exact `.stheight` tile
            terrain::TerrainData tile_td;
            if (auto st = tile_td.create_flat(tile_res, tile_res, cell_size_m, cell_size_m, 0.0f, spec.height_scale_m); !st) {
                return std::unexpected(st.error());
            }
            tile_td.layers() = make_pcg_terrain_layers(); // the pictures are in the cell's scene, next to their paths

            double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
            const uint32_t slice_step = exact_slice ? (tile_res - 1u) : 0u;
            for (uint32_t tz = 0u; tz < tile_res; ++tz) {
                for (uint32_t tx = 0u; tx < tile_res; ++tx) {
                    float h = 0.0f;
                    Float4 sp{};
                    if (exact_slice) {
                        const uint32_t gx = cx * slice_step + tx;
                        const uint32_t gz = cz * slice_step + tz;
                        h = env.terrain->height_at(gx, gz);
                        sp = env.terrain->splat_at(gx, gz);
                    } else {
                        const float wx = x0 + (cell_size_m * static_cast<float>(tx)) / static_cast<float>(tile_res - 1u);
                        const float wz = z0 + (cell_size_m * static_cast<float>(tz)) / static_cast<float>(tile_res - 1u);
                        h = env.terrain->sample_height(wx, wz);
                        sp = env.terrain->sample_splat(wx, wz);
                    }
                    tile_td.heights()[static_cast<size_t>(tz) * tile_res + tx] = h;
                    write_normalized_splat(tile_td, tx, tz, sp);

                    // Accumulate average albedo for HLOD proxy
                    const auto& ls = tile_td.layers();
                    sum_r += static_cast<double>(sp.x * ls[0].albedo.x + sp.y * ls[1].albedo.x + sp.z * ls[2].albedo.x + sp.w * ls[3].albedo.x);
                    sum_g += static_cast<double>(sp.x * ls[0].albedo.y + sp.y * ls[1].albedo.y + sp.z * ls[2].albedo.y + sp.w * ls[3].albedo.y);
                    sum_b += static_cast<double>(sp.x * ls[0].albedo.z + sp.y * ls[1].albedo.z + sp.z * ls[2].albedo.z + sp.w * ls[3].albedo.z);
                }
            }
            tile_td.recompute_bounds();
            tile_td.bump_revision();

            const std::string tile_hm_name = std::format("terrain_{}_{}.stheight", cx, cz);
            const std::filesystem::path tile_hm_abs = tiles_dir / tile_hm_name;
            if (auto st = tile_td.save_stheight(tile_hm_abs); !st) {
                return std::unexpected(st.error());
            }

            // 2. Build & save exact `.stfoliage` tile for scatter instances inside this cell
            std::string tile_fl_rel;
            const auto& c_scat = cell_scatter[cidx];
            if (!c_scat.empty() && env.foliage) {
                terrain::FoliageData tile_fd;
                for (const auto& src_layer : env.foliage->layers()) {
                    terrain::FoliageLayerDesc desc = src_layer.desc;
                    for (std::string* uri : {&desc.mesh_uri, &desc.albedo_tex_uri}) { // as seen from the cell's folder
                        if (!uri->empty() && is_pcg_file_uri(*uri)) uri->insert(0u, "../");
                    }
                    (void)tile_fd.add_layer(desc);
                }
                for (const PcgScatterInstance* pi : c_scat) {
                    if (pi->rule_index >= tile_fd.layers().size()) continue;
                    terrain::FoliageInstance fi{};
                    fi.position = pi->position;
                    fi.rotation = pi->rotation;
                    fi.scale = pi->scale;
                    fi.wind_phase = pi->wind_phase;
                    fi.color_rgba8 = pi->color_rgba8;
                    fi.layer_index = pi->rule_index;
                    fi.instance_uid = pi->instance_uid;
                    tile_fd.layers()[pi->rule_index].instances.push_back(fi);
                }
                tile_fd.sync_next_uid();
                const std::string tile_fl_name = std::format("foliage_{}_{}.stfoliage", cx, cz);
                if (auto st = tile_fd.save_stfoliage(tiles_dir / tile_fl_name); !st) {
                    return std::unexpected(st.error());
                }
                tile_fl_rel = "../" + options.tiles_subdir + "/" + tile_fl_name;
                bake.total_baked_foliage_instances += static_cast<uint32_t>(c_scat.size());
            }

            // 3. Build per-cell `.stscene`
            scene::SceneDocument cell_doc{};
            cell_doc.name = std::format("{}_Cell_{}_{}", spec.name, cx, cz);

            const std::string terrain_ent_name = std::format("CellTerrain_{}_{}", cx, cz);
            {
                scene::SceneEntity te{};
                te.name = terrain_ent_name;
                te.id = scene::EntityId::from_path(spec.name, terrain_ent_name);
                te.pos = Float3{center_x, 0.0f, center_z};
                scene::SceneTerrain tr{};
                tr.heightmap_uri = "../" + options.tiles_subdir + "/" + tile_hm_name;
                tr.width = tile_res;
                tr.depth = tile_res;
                tr.world_size_x = cell_size_m;
                tr.world_size_z = cell_size_m;
                tr.height_scale = spec.height_scale_m;
                const auto look = make_pcg_terrain_layers(spec.ground, cell_size_m);
                for (uint32_t li = 0u; li < 4u; ++li) {
                    tr.layer_albedo[li] = look[li].albedo;
                    tr.layer_roughness[li] = look[li].roughness;
                    tr.layer_metallic[li] = look[li].metallic;
                    tr.layer_tiling[li] = look[li].tiling;
                    if (!look[li].albedo_tex.empty()) tr.layer_albedo_uri[li] = "../" + look[li].albedo_tex;
                }
                tr.lod_max_depth = 3u;
                tr.leaf_grid_cells = 16u;
                tr.lod_distance_scale = 2.0f;
                tr.skirt_depth = 1.25f;
                tr.visible = true;
                tr.cast_shadows = true;
                tr.enable_collider = true;
                te.terrain = std::move(tr);
                cell_doc.entities.push_back(std::move(te));
            }

            if (!tile_fl_rel.empty()) {
                scene::SceneEntity fe{};
                fe.name = std::format("CellFoliage_{}_{}", cx, cz);
                fe.id = scene::EntityId::from_path(spec.name, fe.name);
                scene::SceneFoliage fl{};
                fl.foliage_uri = tile_fl_rel;
                fl.terrain_entity = terrain_ent_name;
                fl.visible = true;
                fl.cast_shadows = true;
                fl.global_wind_strength = 1.0f;
                fl.global_cull_scale = 1.0f;
                fe.foliage = std::move(fl);
                cell_doc.entities.push_back(std::move(fe));
            }

            for (const SettlementSlot* sl : cell_slots[cidx]) {
                if (!sl->prefab_uri.empty()) {
                    cell_doc.prefab_instances.push_back(kit_instance(spec.name, *sl, "../"));
                    continue;
                }
                scene::SceneEntity se{};
                se.name = sl->name;
                se.id = scene::EntityId::from_path(spec.name, sl->name);
                se.pos = sl->position;
                se.rot = Float3{0.0f, degrees(sl->yaw_rad), 0.0f};
                se.scale = sl->size;
                se.mesh = sl->mesh_uri;
                scene::SceneMaterial sm{};
                sm.albedo = sl->albedo;
                sm.roughness = sl->roughness;
                sm.metallic = sl->metallic;
                sm.emissive = sl->emissive;
                sm.emissive_color = sl->emissive_color;
                se.material = sm;
                cell_doc.entities.push_back(std::move(se));
            }

            const std::string cell_rel = options.cells_subdir + "/" + std::format("cell_{}_{}.stscene", cx, cz);
            if (auto st = scene::save_stscene(out_dir / cell_rel, cell_doc); !st) {
                return std::unexpected(st.error());
            }

            const double inv_n = 1.0 / static_cast<double>(std::max<size_t>(1u, static_cast<size_t>(tile_res) * tile_res));
            scene::WorldCellDesc wcd{};
            wcd.coord = scene::GridCoord{static_cast<int32_t>(cx), static_cast<int32_t>(cz)};
            wcd.scene_path = cell_rel;
            wcd.world_bounds = AABB{Vec3(x0, tile_td.min_height(), z0), Vec3(x1, tile_td.max_height() + 12.0f, z1)};
            wcd.entity_count = static_cast<uint32_t>(cell_doc.entities.size() + cell_doc.prefab_instances.size());
            wcd.always_loaded = false;
            wcd.hlod.enabled = pb.generate_hlod;
            if (pb.generate_hlod) {
                const std::string far_name = std::format("distant_{}_{}.stmesh", cx, cz);
                if (auto st = assets::save_stmesh(tiles_dir / far_name, make_distant_land(*env.terrain, x0, z0, cell_size_m)); !st) {
                    return std::unexpected(st.error());
                }
                wcd.hlod.mesh_uri = options.tiles_subdir + "/" + far_name;
            }
            wcd.hlod.center = Float3{center_x, 0.0f, center_z};
            wcd.hlod.scale = Float3{1.0f, 1.0f, 1.0f};
            wcd.hlod.albedo = Float4{
                static_cast<float>(sum_r * inv_n),
                static_cast<float>(sum_g * inv_n),
                static_cast<float>(sum_b * inv_n),
                1.0f
            };
            wcd.hlod.roughness = 0.88f;
            wcd.hlod.metallic = 0.0f;
            wcd.hlod.bounds = wcd.world_bounds;

            bake.total_baked_entities += wcd.entity_count;
            manifest.cells.push_back(std::move(wcd));
        }
    }

    if (auto vst = scene::validate_world_partition(manifest); !vst) {
        return std::unexpected(vst.error());
    }
    if (auto pst = scene::save_world_partition(bake.partition_manifest_path, manifest); !pst) {
        return std::unexpected(pst.error());
    }
    if (options.write_spec_copy) {
        if (auto sst = save_stpcg(bake.spec_path, spec); !sst) {
            return std::unexpected(sst.error());
        }
    }

    bake.partition_manifest = std::move(manifest);
    bake.baked_cell_count = static_cast<uint32_t>(bake.partition_manifest.cells.size());

    // Write `.stworld` manifest JSON tying partition + spec + metrics + hashes together (100% relative & relocatable)
    scene::JsonValue world_j = pcg_result_to_summary_json(env, &bake, "");
    world_j.set("schema_version", static_cast<uint64_t>(kPcgEnvironmentSchemaVersion));
    world_j.set("partition_manifest", options.partition_manifest_filename);
    world_j.set("base_scene", options.base_scene_filename);
    world_j.set("partition_manifest_path", options.partition_manifest_filename);
    world_j.set("world_manifest_path", options.world_manifest_filename);
    if (options.write_spec_copy) {
        world_j.set("pcg_spec", options.spec_filename);
    }
    if (auto wst = write_text_atomic(bake.world_manifest_path, scene::dump_json(world_j, 2)); !wst) {
        return std::unexpected(wst.error());
    }

    return bake;
}

// ============================================================================
// Direct In-Memory ECS World Builder for Live Vulkan Rendering
// ============================================================================

Status populate_pcg_world_for_render(const PcgEnvironmentResult& env,
                                     ecs::World& world,
                                     assets::AssetRegistry& assets,
                                     Float3 camera_pos,
                                     Float3 camera_look_at,
                                     float camera_far_z,
                                     const std::filesystem::path& asset_dir) {
    if (!env.terrain || !env.terrain->is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid PCG environment for rendering"));
    }

    // Primary camera
    {
        const ecs::Entity cam = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("PcgMainCamera");
        world.add_component(cam, nc);
        ecs::TransformComponent tf{};
        tf.position = camera_pos;
        tf.rotation = make_look_at_quat_local(camera_pos, camera_look_at);
        tf.dirty = true;
        world.add_component(cam, tf);
        ecs::CameraComponent cc{};
        cc.fov_y_deg = 55.0f;
        cc.near_z = 0.25f;
        cc.far_z = std::max(500.0f, camera_far_z);
        cc.primary = true;
        world.add_component(cam, cc);
    }

    // Directional sun with shadows
    {
        const ecs::Entity sun = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("PcgSun");
        world.add_component(sun, nc);
        ecs::TransformComponent tf{};
        tf.dirty = true;
        world.add_component(sun, tf);
        ecs::DirectionalLightComponent dl{};
        dl.direction = normalize(Vec3(-0.42f, -0.78f, -0.46f)).to_float3();
        dl.color = Float3{1.0f, 0.96f, 0.88f};
        dl.intensity = 3.6f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }

    // Sky atmosphere + height fog
    {
        const ecs::Entity env_ent = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("PcgAtmosphere");
        world.add_component(env_ent, nc);
        ecs::TransformComponent tf{};
        tf.dirty = true;
        world.add_component(env_ent, tf);
        ecs::EnvironmentComponent ec{};
        ec.ibl_intensity = 1.1f;
        ec.fog_density = 0.00045f;
        ec.fog_height_falloff = 0.03f;
        ec.fog_start = 30.0f;
        ec.fog_color = Float3{0.62f, 0.72f, 0.86f};
        world.add_component(env_ent, ec);

        ecs::AtmosphereComponent ac{};
        ac.sun_elevation_deg = 44.0f;
        ac.sun_azimuth_deg = 220.0f;
        ac.aerial_perspective_strength = 0.75f;
        ac.enabled = true;
        world.add_component(env_ent, ac);
    }

    // Landscape + Foliage entity
    {
        const ecs::Entity land = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("PcgLandscape");
        world.add_component(land, nc);
        ecs::TransformComponent tf{};
        tf.position = Float3{0.0f, 0.0f, 0.0f};
        tf.dirty = true;
        world.add_component(land, tf);

        ecs::TerrainComponent tc{};
        tc.width = env.terrain->width();
        tc.depth = env.terrain->depth();
        tc.world_size_x = env.terrain->world_size_x();
        tc.world_size_z = env.terrain->world_size_z();
        tc.height_scale = env.terrain->height_scale();
        for (uint32_t i = 0u; i < 4u; ++i) {
            tc.layer_albedo[i] = env.terrain->layers()[i].albedo;
            tc.layer_roughness[i] = env.terrain->layers()[i].roughness;
            tc.layer_metallic[i] = env.terrain->layers()[i].metallic;
            tc.layer_tiling[i] = env.terrain->layers()[i].tiling;
            if (const std::string& picture = env.terrain->layers()[i].albedo_tex; !picture.empty()) {
                auto tid = assets.load_texture(picture, asset_dir, true);
                if (!tid) return std::unexpected(tid.error());
                tc.layer_albedo_uri[i] = picture;
                tc.layer_albedo_tex_id[i] = *tid;
            }
        }
        tc.lod_max_depth = 4u;
        tc.leaf_grid_cells = 16u;
        tc.lod_distance_scale = 2.0f;
        tc.skirt_depth = 1.25f;
        tc.visible = true;
        tc.cast_shadows = true;
        tc.enable_collider = false;
        tc.terrain_data = env.terrain->clone();
        world.add_component(land, std::move(tc));

        if (env.foliage && env.foliage->total_instance_count() > 0u) {
            auto fd = env.foliage->clone();
            for (auto& layer : fd->layers()) {
                if (!layer.desc.mesh_uri.empty()) {
                    auto mid = assets.load_mesh(layer.desc.mesh_uri, asset_dir);
                    if (!mid) return std::unexpected(mid.error());
                    layer.desc.mesh_asset_id = *mid;
                }
                if (!layer.desc.albedo_tex_uri.empty()) {
                    auto tid = assets.load_texture(layer.desc.albedo_tex_uri, asset_dir, true);
                    if (!tid) return std::unexpected(tid.error());
                    layer.desc.albedo_tex_id = *tid;
                }
            }
            ecs::FoliageComponent fc{};
            fc.terrain_entity_name = "PcgLandscape";
            fc.visible = true;
            fc.cast_shadows = true;
            fc.global_wind_strength = 1.0f;
            fc.global_cull_scale = 1.0f;
            fc.foliage_data = std::move(fd);
            world.add_component(land, std::move(fc));
        }
    }

    // Settlement building / wall / watchtower / lantern / NPC anchor entities
    scene::SceneDocument models{}; // town pieces that have a model
    for (const SettlementResult& sr : env.settlements) {
        for (const SettlementSlot& sl : sr.slots) {
            if (!sl.prefab_uri.empty()) {
                models.prefab_instances.push_back(kit_instance(env.spec.name, sl, ""));
                continue;
            }
            auto mid = assets.load_mesh(sl.mesh_uri);
            if (!mid) return std::unexpected(mid.error());
            const ecs::Entity e = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name(sl.name);
            world.add_component(e, nc);
            ecs::TransformComponent tf{};
            tf.position = sl.position;
            tf.rotation = Quat::from_axis_angle(Vec3::unit_y(), sl.yaw_rad);
            tf.scale = sl.size;
            tf.dirty = true;
            world.add_component(e, tf);

            ecs::MeshRendererComponent mr{};
            mr.mesh_asset_id = *mid;
            if (const assets::MeshData* md = assets.get_mesh(*mid)) {
                mr.bounds_min = md->aabb_min;
                mr.bounds_max = md->aabb_max;
            }
            mr.visible = true;
            world.add_component(e, mr);

            ecs::MaterialComponent mc{};
            mc.base_color = sl.albedo;
            mc.roughness = sl.roughness;
            mc.metallic = sl.metallic;
            mc.emissive = sl.emissive;
            mc.emissive_color = sl.emissive_color;
            world.add_component(e, mc);
        }
    }
    if (!models.prefab_instances.empty()) {
        auto placed = scene::instantiate_scene(models, world, assets, asset_dir);
        if (!placed) return std::unexpected(placed.error());
        // This world has its own sky and fog; the ones of the helper scene must not compete with them.
        if (placed->environment != ecs::Entity::null()) world.destroy_entity(placed->environment);
    }

    ecs::propagate_transforms(world);
    return {};
}

// ============================================================================
// Structured JSON Summary Export (CLI & .stworld Manifest)
// ============================================================================

scene::JsonValue pcg_result_to_summary_json(const PcgEnvironmentResult& env,
                                            const PcgBakeResult* bake,
                                            std::string_view preset_name) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("ok", true);
    root.set("name", env.spec.name);
    if (!preset_name.empty()) {
        root.set("preset", std::string(preset_name));
    }
    if (env.spec.seed <= 9007199254740992ULL) {
        root.set("seed", env.spec.seed);
    }
    root.set("seed_u64", std::to_string(env.spec.seed));
    root.set("world_size_m", static_cast<double>(env.spec.world_size_m));
    root.set("resolution", static_cast<uint64_t>(env.spec.resolution));
    root.set("height_scale_m", static_cast<double>(env.spec.height_scale_m));
    if (env.terrain && env.terrain->is_valid()) {
        root.set("min_height_m", static_cast<double>(env.terrain->min_height()));
        root.set("max_height_m", static_cast<double>(env.terrain->max_height()));
    }

    scene::JsonValue biomes = scene::JsonValue::make_object();
    for (size_t b = 0u; b < kBiomeCount; ++b) {
        biomes.set(biome_type_to_string(static_cast<BiomeType>(b)), env.biome_percentages[b]);
    }
    root.set("biomes", std::move(biomes));
    root.set("biome_count_present", static_cast<uint64_t>(env.biome_count_present));

    scene::JsonValue er = scene::JsonValue::make_object();
    er.set("enabled", env.erosion_stats.enabled);
    er.set("hydraulic_droplets", static_cast<uint64_t>(env.erosion_stats.hydraulic_droplets_executed));
    er.set("thermal_iterations", static_cast<uint64_t>(env.erosion_stats.thermal_iterations_executed));
    er.set("total_eroded_volume_m3", env.erosion_stats.total_eroded_volume_m3);
    er.set("total_deposited_volume_m3", env.erosion_stats.total_deposited_volume_m3);
    er.set("sediment_delta_m", env.erosion_stats.sediment_delta_m);
    er.set("mean_abs_height_delta_m", env.erosion_stats.mean_abs_height_delta_m);
    er.set("max_abs_height_delta_m", env.erosion_stats.max_abs_height_delta_m);
    root.set("erosion", std::move(er));

    scene::JsonValue sp = scene::JsonValue::make_object();
    sp.set("road_count", static_cast<uint64_t>(env.road_count));
    sp.set("river_count", static_cast<uint64_t>(env.river_count));
    sp.set("carved_road_length_m", env.carved_road_length_m);
    sp.set("carved_river_length_m", env.carved_river_length_m);
    root.set("splines", std::move(sp));

    scene::JsonValue st = scene::JsonValue::make_object();
    st.set("count", static_cast<uint64_t>(env.settlements.size()));
    st.set("total_slots", static_cast<uint64_t>(env.total_settlement_slots));
    st.set("max_interior_slope_deg", static_cast<double>(env.max_settlement_interior_slope_deg));
    scene::JsonValue sitems = scene::JsonValue::make_array();
    for (const SettlementResult& sr : env.settlements) {
        scene::JsonValue sj = scene::JsonValue::make_object();
        sj.set("name", sr.name);
        sj.set("center_xz", f2_json(sr.center_xz));
        sj.set("radius_m", static_cast<double>(sr.radius_m));
        sj.set("elevation_m", static_cast<double>(sr.plateau_elevation_m));
        sj.set("max_interior_slope_deg", static_cast<double>(sr.max_interior_slope_deg));
        sj.set("slot_count", static_cast<uint64_t>(sr.slots.size()));
        sitems.push_back(std::move(sj));
    }
    st.set("items", std::move(sitems));
    root.set("settlements", std::move(st));

    scene::JsonValue sc = scene::JsonValue::make_object();
    sc.set("total_instances", static_cast<uint64_t>(env.scatter_instances.size()));
    sc.set("rule_count", static_cast<uint64_t>(env.spec.scatter_rules.size()));
    sc.set("excluded_violations", static_cast<uint64_t>(env.excluded_scatter_violations));
    scene::JsonValue by_cat = scene::JsonValue::make_object();
    for (size_t c = 0u; c < env.scatter_counts_by_category.size(); ++c) {
        by_cat.set(scatter_category_to_string(static_cast<ScatterCategory>(c)),
                   static_cast<uint64_t>(env.scatter_counts_by_category[c]));
    }
    sc.set("by_category", std::move(by_cat));
    root.set("scatter", std::move(sc));

    root.set("baked_cells", static_cast<uint64_t>(bake ? bake->baked_cell_count : 0u));
    if (bake) {
        root.set("baked_entities", static_cast<uint64_t>(bake->total_baked_entities));
        root.set("baked_foliage_instances", static_cast<uint64_t>(bake->total_baked_foliage_instances));
        root.set("partition_manifest_path", bake->partition_manifest_path.generic_string());
        root.set("world_manifest_path", bake->world_manifest_path.generic_string());
    }

    const std::string comb_hex = std::format("0x{:016x}", env.hashes.combined_fnv1a);
    root.set("content_hash", comb_hex);
    root.set("content_sha256", env.hashes.combined_sha256);

    scene::JsonValue hj = scene::JsonValue::make_object();
    hj.set("heightmap_fnv1a", std::format("0x{:016x}", env.hashes.heightmap_fnv1a));
    hj.set("splatmap_fnv1a", std::format("0x{:016x}", env.hashes.splatmap_fnv1a));
    hj.set("biome_map_fnv1a", std::format("0x{:016x}", env.hashes.biome_map_fnv1a));
    hj.set("exclusion_mask_fnv1a", std::format("0x{:016x}", env.hashes.exclusion_mask_fnv1a));
    hj.set("settlements_fnv1a", std::format("0x{:016x}", env.hashes.settlements_fnv1a));
    hj.set("scatter_fnv1a", std::format("0x{:016x}", env.hashes.scatter_fnv1a));
    hj.set("combined_fnv1a", comb_hex);
    hj.set("combined_sha256", env.hashes.combined_sha256);
    root.set("hashes", std::move(hj));

    return root;
}

} // namespace stratum::world
