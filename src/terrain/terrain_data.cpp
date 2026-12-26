#include "stratum/terrain/terrain_data.hpp"

#include "stratum/assets/texture.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace stratum::terrain {

namespace {

inline constexpr uint32_t kMaxGridDim = 4096u;
inline constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime = 1099511628211ULL;

void fnv_mix_bytes(uint64_t& h, const void* ptr, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
}

uint32_t hash2d(int32_t ix, int32_t iz, uint32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u ^
                 static_cast<uint32_t>(iz) * 668265263u ^
                 seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float hash2d_unit(int32_t ix, int32_t iz, uint32_t seed) noexcept {
    return static_cast<float>(hash2d(ix, iz, seed) & 0x00FFFFFFu) * (1.0f / 16777215.0f);
}

float fade_quintic(float t) noexcept {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

float smoothstep01(float t) noexcept {
    const float c = std::clamp(t, 0.0f, 1.0f);
    return c * c * (3.0f - 2.0f * c);
}

float value_noise_2d(float x, float z, uint32_t seed) noexcept {
    if (!std::isfinite(x) || !std::isfinite(z)) return 0.5f;
    // Wrap into a bounded periodic domain so float->int32 casts never overflow under UBSan.
    constexpr float kNoisePeriod = 1048576.0f;
    const float wx = std::remainder(x, kNoisePeriod);
    const float wz = std::remainder(z, kNoisePeriod);
    const float fx = std::floor(wx);
    const float fz = std::floor(wz);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iz = static_cast<int32_t>(fz);
    const float u = fade_quintic(wx - fx);
    const float v = fade_quintic(wz - fz);

    const float v00 = hash2d_unit(ix, iz, seed);
    const float v10 = hash2d_unit(ix + 1, iz, seed);
    const float v01 = hash2d_unit(ix, iz + 1, seed);
    const float v11 = hash2d_unit(ix + 1, iz + 1, seed);

    const float a = v00 + u * (v10 - v00);
    const float b = v01 + u * (v11 - v01);
    return a + v * (b - a);
}

float fbm_ridged_2d(float x, float z, const TerrainProceduralParams& p) noexcept {
    if (!std::isfinite(x) || !std::isfinite(z)) return 0.0f;
    const uint32_t octaves = std::clamp(p.octaves, 1u, 10u);
    const float freq0 = std::isfinite(p.frequency) ? std::clamp(p.frequency, 1e-5f, 1e3f) : 0.04f;
    const float lac = std::isfinite(p.lacunarity) ? std::clamp(p.lacunarity, 1.1f, 4.0f) : 2.0f;
    const float gain = std::isfinite(p.gain) ? std::clamp(p.gain, 0.1f, 0.9f) : 0.5f;
    const float ridge_w = std::isfinite(p.ridge_weight) ? std::clamp(p.ridge_weight, 0.0f, 1.0f) : 0.0f;

    float sum_fbm = 0.0f;
    float sum_ridge = 0.0f;
    float amp = 1.0f;
    float amp_sum = 0.0f;
    float freq = freq0;

    for (uint32_t o = 0u; o < octaves; ++o) {
        const float n = value_noise_2d(x * freq, z * freq, p.seed + o * 1013u);
        const float r = 1.0f - std::abs(2.0f * n - 1.0f);
        sum_fbm += n * amp;
        sum_ridge += (r * r) * amp;
        amp_sum += amp;
        freq *= lac;
        amp *= gain;
    }

    if (amp_sum <= 1e-8f) return 0.0f;
    const float fbm = sum_fbm / amp_sum;
    const float ridge = sum_ridge / amp_sum;
    return fbm * (1.0f - ridge_w) + ridge * ridge_w;
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t* data, size_t size, size_t& cursor, T& out) noexcept {
    if (cursor > size || (size - cursor) < sizeof(T)) {
        return false;
    }
    std::memcpy(&out, data + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

void append_string(std::vector<uint8_t>& buf, const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(std::min<size_t>(s.size(), 1024u));
    append_pod(buf, len);
    if (len > 0u) {
        const size_t off = buf.size();
        buf.resize(off + len);
        std::memcpy(buf.data() + off, s.data(), len);
    }
}

bool read_string(const uint8_t* data, size_t size, size_t& cursor, std::string& out) {
    uint32_t len = 0u;
    if (!read_pod(data, size, cursor, len) || len > 1024u) {
        return false;
    }
    if (cursor > size || (size - cursor) < static_cast<size_t>(len)) {
        return false;
    }
    out.assign(reinterpret_cast<const char*>(data + cursor), len);
    cursor += len;
    return true;
}

std::string lower_ext(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return ext;
}

} // namespace

std::array<TerrainLayerDesc, kMaxTerrainLayers> TerrainData::default_layers() {
    std::array<TerrainLayerDesc, kMaxTerrainLayers> l{};
    l[0] = TerrainLayerDesc{"Grass", Float3{0.24f, 0.42f, 0.18f}, 0.88f, 0.0f, 14.0f, "", 0u};
    l[1] = TerrainLayerDesc{"Dirt",  Float3{0.42f, 0.31f, 0.20f}, 0.90f, 0.0f, 12.0f, "", 0u};
    l[2] = TerrainLayerDesc{"Rock",  Float3{0.40f, 0.41f, 0.44f}, 0.78f, 0.05f, 10.0f, "", 0u};
    l[3] = TerrainLayerDesc{"Snow",  Float3{0.88f, 0.91f, 0.95f}, 0.58f, 0.0f, 10.0f, "", 0u};
    return l;
}

TerrainData::TerrainData() : layers_(default_layers()) {}

void TerrainData::clear() noexcept {
    width_ = 0u;
    depth_ = 0u;
    min_height_ = 0.0f;
    max_height_ = 0.0f;
    detail::TerrainVector<float>().swap(heights_);
    detail::TerrainVector<uint8_t>().swap(splat_);
    ++revision_;
}

Status TerrainData::create_flat(uint32_t width,
                                uint32_t depth,
                                float world_size_x,
                                float world_size_z,
                                float base_height,
                                float height_scale) {
    if (width < 2u || depth < 2u || width > kMaxGridDim || depth > kMaxGridDim) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Terrain dimensions must be in [2, 4096]"));
    }
    if (!std::isfinite(world_size_x) || world_size_x <= 1e-3f ||
        !std::isfinite(world_size_z) || world_size_z <= 1e-3f ||
        !std::isfinite(base_height) || !std::isfinite(height_scale) || height_scale <= 0.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid terrain world size or height scale"));
    }

    size_t count = 0u;
    size_t splat_bytes = 0u;
    if (!core::checked_mul(static_cast<size_t>(width), static_cast<size_t>(depth), count) ||
        !core::checked_mul(count, size_t{4u}, splat_bytes)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Terrain size overflow"));
    }

    width_ = width;
    depth_ = depth;
    world_size_x_ = world_size_x;
    world_size_z_ = world_size_z;
    height_scale_ = height_scale;
    origin_ = Float3{-world_size_x * 0.5f, 0.0f, -world_size_z * 0.5f};

    heights_.assign(count, base_height);
    splat_.assign(splat_bytes, 0u);
    for (size_t i = 0u; i < count; ++i) {
        splat_[i * 4u + 0u] = 255u;
    }

    min_height_ = base_height;
    max_height_ = base_height;
    ++revision_;
    return {};
}

Status TerrainData::generate_procedural(uint32_t width,
                                        uint32_t depth,
                                        float world_size_x,
                                        float world_size_z,
                                        float height_scale,
                                        const TerrainProceduralParams& params,
                                        const TerrainAutoSplatParams& splat_params) {
    if (params.octaves < 1u || params.octaves > 10u ||
        !std::isfinite(params.frequency) || params.frequency <= 0.0f ||
        !std::isfinite(params.lacunarity) || params.lacunarity <= 0.0f ||
        !std::isfinite(params.gain) || params.gain < 0.0f ||
        !std::isfinite(params.ridge_weight) || params.ridge_weight < 0.0f || params.ridge_weight > 1.0f ||
        !std::isfinite(params.flat_center_radius) || params.flat_center_radius < 0.0f ||
        !std::isfinite(params.flat_center_blend) || params.flat_center_blend < 0.0f ||
        !std::isfinite(params.flat_center_height) ||
        !std::isfinite(params.flat_center_xz.x) || !std::isfinite(params.flat_center_xz.y) ||
        !std::isfinite(splat_params.rock_slope_deg) ||
        !std::isfinite(splat_params.snow_height_frac) ||
        !std::isfinite(splat_params.dirt_height_frac)) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Invalid non-finite or out-of-range TerrainProceduralParams"));
    }
    if (auto st = create_flat(width, depth, world_size_x, world_size_z, 0.0f, height_scale); !st) {
        return st;
    }

    const float dx = cell_size_x();
    const float dz = cell_size_z();
    const bool has_flat_center = params.flat_center_radius > 0.0f;
    const float flat_r0 = std::max(0.0f, params.flat_center_radius);
    const float flat_blend = std::max(1e-3f, params.flat_center_blend);

    for (uint32_t z = 0u; z < depth_; ++z) {
        const float lz = origin_.z + static_cast<float>(z) * dz;
        for (uint32_t x = 0u; x < width_; ++x) {
            const float lx = origin_.x + static_cast<float>(x) * dx;
            const float raw01 = fbm_ridged_2d(lx, lz, params);
            float h = raw01 * height_scale_;

            if (has_flat_center) {
                const float ox = lx - params.flat_center_xz.x;
                const float oz = lz - params.flat_center_xz.y;
                const float dist = std::sqrt(ox * ox + oz * oz);
                if (dist <= flat_r0) {
                    h = params.flat_center_height;
                } else if (dist < flat_r0 + flat_blend) {
                    const float t = smoothstep01((dist - flat_r0) / flat_blend);
                    h = params.flat_center_height + t * (h - params.flat_center_height);
                }
            }

            heights_[static_cast<size_t>(z) * width_ + x] = h;
        }
    }

    recompute_bounds();
    auto_splat_by_height_and_slope(splat_params);
    ++revision_;
    return {};
}

void TerrainData::normalize_splat_rgba8(uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) noexcept {
    const uint32_t sum = static_cast<uint32_t>(r) + static_cast<uint32_t>(g) +
                         static_cast<uint32_t>(b) + static_cast<uint32_t>(a);
    if (sum == 255u) return;
    if (sum == 0u) {
        r = 255u;
        g = 0u;
        b = 0u;
        a = 0u;
        return;
    }
    uint32_t vals[4]{
        (static_cast<uint32_t>(r) * 255u + sum / 2u) / sum,
        (static_cast<uint32_t>(g) * 255u + sum / 2u) / sum,
        (static_cast<uint32_t>(b) * 255u + sum / 2u) / sum,
        (static_cast<uint32_t>(a) * 255u + sum / 2u) / sum
    };
    const uint32_t new_sum = vals[0] + vals[1] + vals[2] + vals[3];
    uint32_t max_i = 0u;
    for (uint32_t i = 1u; i < 4u; ++i) {
        if (vals[i] > vals[max_i]) max_i = i;
    }
    if (new_sum < 255u) {
        vals[max_i] += (255u - new_sum);
    } else if (new_sum > 255u) {
        const uint32_t diff = new_sum - 255u;
        vals[max_i] = (vals[max_i] > diff) ? (vals[max_i] - diff) : 0u;
    }
    r = static_cast<uint8_t>(vals[0]);
    g = static_cast<uint8_t>(vals[1]);
    b = static_cast<uint8_t>(vals[2]);
    a = static_cast<uint8_t>(vals[3]);
}

void TerrainData::auto_splat_by_height_and_slope(const TerrainAutoSplatParams& params) {
    if (!is_valid()) return;
    recompute_bounds();
    const float h_span = std::max(1e-3f, max_height_ - min_height_);
    const float rock_cos = std::cos(std::clamp(params.rock_slope_deg, 5.0f, 85.0f) * (kPi / 180.0f));
    const float snow_f = std::clamp(params.snow_height_frac, 0.1f, 0.99f);
    const float dirt_f = std::clamp(params.dirt_height_frac, 0.0f, 0.9f);

    for (uint32_t z = 0u; z < depth_; ++z) {
        for (uint32_t x = 0u; x < width_; ++x) {
            const float h = height_at(x, z);
            const float hf = std::clamp((h - min_height_) / h_span, 0.0f, 1.0f);
            const Vec3 n = vertex_normal(x, z);

            // Steep slopes -> Rock (layer 2)
            const float rock_w = smoothstep01((rock_cos + 0.08f - n.y) / 0.18f);
            // High elevation (gentle-to-moderate slope) -> Snow (layer 3)
            const float snow_w = smoothstep01((hf - snow_f) / std::max(0.08f, 1.0f - snow_f)) *
                                 (1.0f - rock_w * 0.7f);
            // Mid/low transitions -> Dirt (layer 1) vs Grass (layer 0)
            const float rem = std::max(0.0f, 1.0f - rock_w - snow_w);
            const float dirt_blend = smoothstep01((hf - dirt_f) / 0.35f) * 0.55f +
                                     smoothstep01((0.96f - n.y) / 0.14f) * 0.45f;
            const float dirt_w = rem * std::clamp(dirt_blend, 0.0f, 1.0f);
            const float grass_w = std::max(0.0f, rem - dirt_w);

            set_splat_weights(x, z, Float4{grass_w, dirt_w, rock_w, snow_w});
        }
    }
}

void TerrainData::recompute_bounds() noexcept {
    if (heights_.empty()) {
        min_height_ = 0.0f;
        max_height_ = 0.0f;
        return;
    }
    float mn = heights_[0];
    float mx = heights_[0];
    for (float h : heights_) {
        if (h < mn) mn = h;
        if (h > mx) mx = h;
    }
    min_height_ = mn;
    max_height_ = mx;
}

AABB TerrainData::local_bounds() const noexcept {
    if (!is_valid()) return AABB::empty();
    return AABB{
        Vec3(origin_.x, origin_.y + min_height_, origin_.z),
        Vec3(origin_.x + world_size_x_, origin_.y + max_height_, origin_.z + world_size_z_)
    };
}

AABB TerrainData::world_bounds(Vec3 entity_offset) const noexcept {
    if (!is_valid()) return AABB::empty();
    const AABB lb = local_bounds();
    return AABB{lb.min + entity_offset, lb.max + entity_offset};
}

float TerrainData::height_at(uint32_t x, uint32_t z) const noexcept {
    if (!is_valid()) return 0.0f;
    const uint32_t cx = std::min(x, width_ - 1u);
    const uint32_t cz = std::min(z, depth_ - 1u);
    return heights_[static_cast<size_t>(cz) * width_ + cx];
}

void TerrainData::set_height_at(uint32_t x, uint32_t z, float h) noexcept {
    if (!is_valid() || x >= width_ || z >= depth_ || !std::isfinite(h)) return;
    heights_[static_cast<size_t>(z) * width_ + x] = h;
    if (h < min_height_) min_height_ = h;
    if (h > max_height_) max_height_ = h;
}

Vec3 TerrainData::vertex_local_pos(uint32_t x, uint32_t z) const noexcept {
    const uint32_t cx = std::min(x, (width_ > 0u) ? (width_ - 1u) : 0u);
    const uint32_t cz = std::min(z, (depth_ > 0u) ? (depth_ - 1u) : 0u);
    return Vec3(
        origin_.x + static_cast<float>(cx) * cell_size_x(),
        origin_.y + height_at(cx, cz),
        origin_.z + static_cast<float>(cz) * cell_size_z()
    );
}

Vec3 TerrainData::vertex_world_pos(uint32_t x, uint32_t z, Vec3 entity_offset) const noexcept {
    return vertex_local_pos(x, z) + entity_offset;
}

Vec3 TerrainData::vertex_normal(uint32_t x, uint32_t z) const noexcept {
    if (!is_valid()) return Vec3::unit_y();
    const uint32_t cx = std::min(x, width_ - 1u);
    const uint32_t cz = std::min(z, depth_ - 1u);
    const uint32_t xm = (cx > 0u) ? (cx - 1u) : 0u;
    const uint32_t xp = std::min(cx + 1u, width_ - 1u);
    const uint32_t zm = (cz > 0u) ? (cz - 1u) : 0u;
    const uint32_t zp = std::min(cz + 1u, depth_ - 1u);

    const float dx_span = std::max(1e-5f, static_cast<float>(xp - xm) * cell_size_x());
    const float dz_span = std::max(1e-5f, static_cast<float>(zp - zm) * cell_size_z());
    const float dhdx = (height_at(xp, cz) - height_at(xm, cz)) / dx_span;
    const float dhdz = (height_at(cx, zp) - height_at(cx, zm)) / dz_span;
    return normalize(Vec3(-dhdx, 1.0f, -dhdz));
}

bool TerrainData::contains_local_xz(float lx, float lz) const noexcept {
    if (!is_valid() || !std::isfinite(lx) || !std::isfinite(lz)) return false;
    return lx >= origin_.x && lx <= (origin_.x + world_size_x_) &&
           lz >= origin_.z && lz <= (origin_.z + world_size_z_);
}

float TerrainData::sample_height_local(float lx, float lz) const noexcept {
    if (!is_valid() || !std::isfinite(lx) || !std::isfinite(lz)) return is_valid() ? origin_.y : 0.0f;
    const float fx = std::clamp((lx - origin_.x) / cell_size_x(),
                                0.0f, static_cast<float>(width_ - 1u));
    const float fz = std::clamp((lz - origin_.z) / cell_size_z(),
                                0.0f, static_cast<float>(depth_ - 1u));
    const uint32_t ix = std::min(static_cast<uint32_t>(fx), width_ - 2u);
    const uint32_t iz = std::min(static_cast<uint32_t>(fz), depth_ - 2u);
    const float u = std::clamp(fx - static_cast<float>(ix), 0.0f, 1.0f);
    const float v = std::clamp(fz - static_cast<float>(iz), 0.0f, 1.0f);

    const float h00 = height_at(ix, iz);
    const float h10 = height_at(ix + 1u, iz);
    const float h01 = height_at(ix, iz + 1u);
    const float h11 = height_at(ix + 1u, iz + 1u);

    // Exact diagonal split p00--p11:
    //   Tri A (u <= v): (p00, p01, p11)
    //   Tri B (u >  v): (p00, p11, p10)
    const float h = (u <= v)
        ? (h00 + u * (h11 - h01) + v * (h01 - h00))
        : (h00 + u * (h10 - h00) + v * (h11 - h10));
    return origin_.y + h;
}

float TerrainData::sample_height(float wx, float wz, Vec3 entity_offset) const noexcept {
    if (!std::isfinite(wx) || !std::isfinite(wz) ||
        !std::isfinite(entity_offset.x) || !std::isfinite(entity_offset.y) || !std::isfinite(entity_offset.z)) {
        return is_valid() ? origin_.y : 0.0f;
    }
    return entity_offset.y + sample_height_local(wx - entity_offset.x, wz - entity_offset.z);
}

Vec3 TerrainData::sample_triangle_normal_local(float lx, float lz) const noexcept {
    if (!is_valid() || !std::isfinite(lx) || !std::isfinite(lz)) return Vec3::unit_y();
    const float fx = std::clamp((lx - origin_.x) / cell_size_x(),
                                0.0f, static_cast<float>(width_ - 1u));
    const float fz = std::clamp((lz - origin_.z) / cell_size_z(),
                                0.0f, static_cast<float>(depth_ - 1u));
    const uint32_t ix = std::min(static_cast<uint32_t>(fx), width_ - 2u);
    const uint32_t iz = std::min(static_cast<uint32_t>(fz), depth_ - 2u);
    const float u = std::clamp(fx - static_cast<float>(ix), 0.0f, 1.0f);
    const float v = std::clamp(fz - static_cast<float>(iz), 0.0f, 1.0f);

    const Vec3 p00 = vertex_local_pos(ix, iz);
    const Vec3 p10 = vertex_local_pos(ix + 1u, iz);
    const Vec3 p01 = vertex_local_pos(ix, iz + 1u);
    const Vec3 p11 = vertex_local_pos(ix + 1u, iz + 1u);

    const Vec3 n = (u <= v)
        ? cross(p01 - p00, p11 - p00)
        : cross(p11 - p00, p10 - p00);
    const float l2 = length_sq(n);
    return (l2 > 1e-12f) ? (n * (1.0f / std::sqrt(l2))) : Vec3::unit_y();
}

Vec3 TerrainData::sample_normal_local(float lx, float lz) const noexcept {
    if (!is_valid() || !std::isfinite(lx) || !std::isfinite(lz)) return Vec3::unit_y();
    const float fx = std::clamp((lx - origin_.x) / cell_size_x(),
                                0.0f, static_cast<float>(width_ - 1u));
    const float fz = std::clamp((lz - origin_.z) / cell_size_z(),
                                0.0f, static_cast<float>(depth_ - 1u));
    const uint32_t ix = std::min(static_cast<uint32_t>(fx), width_ - 2u);
    const uint32_t iz = std::min(static_cast<uint32_t>(fz), depth_ - 2u);
    const float u = std::clamp(fx - static_cast<float>(ix), 0.0f, 1.0f);
    const float v = std::clamp(fz - static_cast<float>(iz), 0.0f, 1.0f);

    const Vec3 n00 = vertex_normal(ix, iz);
    const Vec3 n10 = vertex_normal(ix + 1u, iz);
    const Vec3 n01 = vertex_normal(ix, iz + 1u);
    const Vec3 n11 = vertex_normal(ix + 1u, iz + 1u);

    const Vec3 n = (u <= v)
        ? (n00 + (n11 - n01) * u + (n01 - n00) * v)
        : (n00 + (n10 - n00) * u + (n11 - n10) * v);
    const float l2 = length_sq(n);
    return (l2 > 1e-12f) ? (n * (1.0f / std::sqrt(l2))) : Vec3::unit_y();
}

Vec3 TerrainData::sample_normal(float wx, float wz, Vec3 entity_offset) const noexcept {
    return sample_normal_local(wx - entity_offset.x, wz - entity_offset.z);
}

Float4 TerrainData::splat_at(uint32_t x, uint32_t z) const noexcept {
    if (!is_valid()) return Float4{1.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t cx = std::min(x, width_ - 1u);
    const uint32_t cz = std::min(z, depth_ - 1u);
    const size_t base = (static_cast<size_t>(cz) * width_ + cx) * 4u;
    constexpr float kInv255 = 1.0f / 255.0f;
    return Float4{
        static_cast<float>(splat_[base + 0u]) * kInv255,
        static_cast<float>(splat_[base + 1u]) * kInv255,
        static_cast<float>(splat_[base + 2u]) * kInv255,
        static_cast<float>(splat_[base + 3u]) * kInv255
    };
}

void TerrainData::set_splat_weights(uint32_t x, uint32_t z, Float4 weights) noexcept {
    if (!is_valid() || x >= width_ || z >= depth_) return;
    const float w0 = std::isfinite(weights.x) ? std::max(0.0f, weights.x) : 0.0f;
    const float w1 = std::isfinite(weights.y) ? std::max(0.0f, weights.y) : 0.0f;
    const float w2 = std::isfinite(weights.z) ? std::max(0.0f, weights.z) : 0.0f;
    const float w3 = std::isfinite(weights.w) ? std::max(0.0f, weights.w) : 0.0f;
    const float sum = w0 + w1 + w2 + w3;
    uint8_t r = 255u, g = 0u, b = 0u, a = 0u;
    if (sum > 1e-6f) {
        const float inv = 255.0f / sum;
        r = static_cast<uint8_t>(std::clamp(std::lround(w0 * inv), 0L, 255L));
        g = static_cast<uint8_t>(std::clamp(std::lround(w1 * inv), 0L, 255L));
        b = static_cast<uint8_t>(std::clamp(std::lround(w2 * inv), 0L, 255L));
        a = static_cast<uint8_t>(std::clamp(std::lround(w3 * inv), 0L, 255L));
        normalize_splat_rgba8(r, g, b, a);
    }
    const size_t base = (static_cast<size_t>(z) * width_ + x) * 4u;
    splat_[base + 0u] = r;
    splat_[base + 1u] = g;
    splat_[base + 2u] = b;
    splat_[base + 3u] = a;
}

void TerrainData::set_splat_rgba8(uint32_t x, uint32_t z, uint8_t r, uint8_t g, uint8_t b, uint8_t a) noexcept {
    if (!is_valid() || x >= width_ || z >= depth_) return;
    normalize_splat_rgba8(r, g, b, a);
    const size_t base = (static_cast<size_t>(z) * width_ + x) * 4u;
    splat_[base + 0u] = r;
    splat_[base + 1u] = g;
    splat_[base + 2u] = b;
    splat_[base + 3u] = a;
}

Float4 TerrainData::sample_splat_local(float lx, float lz) const noexcept {
    if (!is_valid() || !std::isfinite(lx) || !std::isfinite(lz)) return Float4{1.0f, 0.0f, 0.0f, 0.0f};
    const float fx = std::clamp((lx - origin_.x) / cell_size_x(),
                                0.0f, static_cast<float>(width_ - 1u));
    const float fz = std::clamp((lz - origin_.z) / cell_size_z(),
                                0.0f, static_cast<float>(depth_ - 1u));
    const uint32_t ix = std::min(static_cast<uint32_t>(fx), width_ - 2u);
    const uint32_t iz = std::min(static_cast<uint32_t>(fz), depth_ - 2u);
    const float u = std::clamp(fx - static_cast<float>(ix), 0.0f, 1.0f);
    const float v = std::clamp(fz - static_cast<float>(iz), 0.0f, 1.0f);

    const Float4 s00 = splat_at(ix, iz);
    const Float4 s10 = splat_at(ix + 1u, iz);
    const Float4 s01 = splat_at(ix, iz + 1u);
    const Float4 s11 = splat_at(ix + 1u, iz + 1u);

    auto interp = [u, v](float c00, float c10, float c01, float c11) noexcept {
        return (u <= v)
            ? (c00 + u * (c11 - c01) + v * (c01 - c00))
            : (c00 + u * (c10 - c00) + v * (c11 - c10));
    };
    Float4 out{
        interp(s00.x, s10.x, s01.x, s11.x),
        interp(s00.y, s10.y, s01.y, s11.y),
        interp(s00.z, s10.z, s01.z, s11.z),
        interp(s00.w, s10.w, s01.w, s11.w)
    };
    const float sum = out.x + out.y + out.z + out.w;
    if (sum > 1e-6f) {
        const float inv = 1.0f / sum;
        out.x *= inv;
        out.y *= inv;
        out.z *= inv;
        out.w *= inv;
    } else {
        out = Float4{1.0f, 0.0f, 0.0f, 0.0f};
    }
    return out;
}

uint64_t TerrainData::compute_checksum() const noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_bytes(h, &width_, sizeof(width_));
    fnv_mix_bytes(h, &depth_, sizeof(depth_));
    fnv_mix_bytes(h, &world_size_x_, sizeof(world_size_x_));
    fnv_mix_bytes(h, &world_size_z_, sizeof(world_size_z_));
    fnv_mix_bytes(h, &height_scale_, sizeof(height_scale_));
    fnv_mix_bytes(h, &origin_, sizeof(origin_));
    if (!heights_.empty()) {
        fnv_mix_bytes(h, heights_.data(), heights_.size() * sizeof(float));
    }
    if (!splat_.empty()) {
        fnv_mix_bytes(h, splat_.data(), splat_.size());
    }
    return h;
}

std::shared_ptr<TerrainData> TerrainData::clone() const {
    return std::make_shared<TerrainData>(*this);
}

Status TerrainData::save_stheight(const std::filesystem::path& path) const {
    if (!is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot save empty TerrainData"));
    }
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty .stheight output path"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed to create .stheight parent directory: " + ec.message()));
        }
    }

    std::vector<uint8_t> payload;
    payload.reserve(256u + heights_.size() * sizeof(float) + splat_.size());

    append_pod(payload, kStHeightMagic);
    append_pod(payload, kStHeightVersion);
    append_pod(payload, width_);
    append_pod(payload, depth_);
    append_pod(payload, world_size_x_);
    append_pod(payload, world_size_z_);
    append_pod(payload, height_scale_);
    append_pod(payload, origin_);

    for (const TerrainLayerDesc& l : layers_) {
        append_string(payload, l.name);
        append_pod(payload, l.albedo);
        append_pod(payload, l.roughness);
        append_pod(payload, l.metallic);
        append_pod(payload, l.tiling);
        append_string(payload, l.albedo_tex);
    }

    const size_t h_bytes = heights_.size() * sizeof(float);
    const size_t h_off = payload.size();
    payload.resize(h_off + h_bytes);
    std::memcpy(payload.data() + h_off, heights_.data(), h_bytes);

    const size_t s_off = payload.size();
    payload.resize(s_off + splat_.size());
    std::memcpy(payload.data() + s_off, splat_.data(), splat_.size());

    uint64_t checksum = kFnvOffset;
    fnv_mix_bytes(checksum, payload.data(), payload.size());
    append_pod(payload, checksum);

    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(core::os_pid()) + "." +
                std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open .stheight temp file"));
        }
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write .stheight temp file"));
        }
    }

    Status rep = core::os_atomic_replace_file(tmp_path, path);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return rep;
    }
    return {};
}

Result<TerrainData> TerrainData::load_stheight(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to open .stheight: " + path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 48 || sz > 256LL * 1024LL * 1024LL) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stheight file size"));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to read .stheight file"));
    }

    // Verify trailing FNV-1a 64-bit checksum
    const size_t body_len = bytes.size() - sizeof(uint64_t);
    uint64_t stored_checksum = 0u;
    std::memcpy(&stored_checksum, bytes.data() + body_len, sizeof(uint64_t));
    uint64_t calc_checksum = kFnvOffset;
    fnv_mix_bytes(calc_checksum, bytes.data(), body_len);
    if (stored_checksum != calc_checksum) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stheight checksum mismatch"));
    }

    size_t cur = 0u;
    uint32_t magic = 0u, ver = 0u, w = 0u, d = 0u;
    float wsx = 0.0f, wsz = 0.0f, hscale = 0.0f;
    Float3 org{};
    if (!read_pod(bytes.data(), body_len, cur, magic) || magic != kStHeightMagic ||
        !read_pod(bytes.data(), body_len, cur, ver) || ver != kStHeightVersion ||
        !read_pod(bytes.data(), body_len, cur, w) ||
        !read_pod(bytes.data(), body_len, cur, d) ||
        !read_pod(bytes.data(), body_len, cur, wsx) ||
        !read_pod(bytes.data(), body_len, cur, wsz) ||
        !read_pod(bytes.data(), body_len, cur, hscale) ||
        !read_pod(bytes.data(), body_len, cur, org)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stheight header"));
    }

    if (!std::isfinite(org.x) || !std::isfinite(org.y) || !std::isfinite(org.z)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid non-finite .stheight origin"));
    }

    TerrainData out;
    if (auto st = out.create_flat(w, d, wsx, wsz, 0.0f, hscale); !st) {
        return std::unexpected(st.error());
    }
    out.origin_ = org;

    for (TerrainLayerDesc& l : out.layers_) {
        if (!read_string(bytes.data(), body_len, cur, l.name) ||
            !read_pod(bytes.data(), body_len, cur, l.albedo) ||
            !read_pod(bytes.data(), body_len, cur, l.roughness) ||
            !read_pod(bytes.data(), body_len, cur, l.metallic) ||
            !read_pod(bytes.data(), body_len, cur, l.tiling) ||
            !read_string(bytes.data(), body_len, cur, l.albedo_tex)) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stheight layer table"));
        }
        if (!std::isfinite(l.albedo.x) || !std::isfinite(l.albedo.y) || !std::isfinite(l.albedo.z) ||
            !std::isfinite(l.roughness) || l.roughness < 0.0f || l.roughness > 1.0f ||
            !std::isfinite(l.metallic) || l.metallic < 0.0f || l.metallic > 1.0f ||
            !std::isfinite(l.tiling) || l.tiling <= 0.0f) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stheight layer PBR values"));
        }
    }

    const size_t h_bytes = out.heights_.size() * sizeof(float);
    const size_t s_bytes = out.splat_.size();
    if (cur > body_len || (body_len - cur) != (h_bytes + s_bytes)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stheight payload"));
    }

    std::memcpy(out.heights_.data(), bytes.data() + cur, h_bytes);
    cur += h_bytes;
    std::memcpy(out.splat_.data(), bytes.data() + cur, s_bytes);

    for (float& h : out.heights_) {
        if (!std::isfinite(h)) h = 0.0f;
    }
    const size_t count = static_cast<size_t>(w) * d;
    for (size_t i = 0u; i < count; ++i) {
        normalize_splat_rgba8(out.splat_[i * 4u + 0u],
                              out.splat_[i * 4u + 1u],
                              out.splat_[i * 4u + 2u],
                              out.splat_[i * 4u + 3u]);
    }
    out.recompute_bounds();
    out.bump_revision();
    return out;
}

Result<TerrainData> TerrainData::load_heightmap_image(const std::filesystem::path& path,
                                                      float world_size_x,
                                                      float world_size_z,
                                                      float height_scale,
                                                      const TerrainAutoSplatParams& splat_params) {
    const std::string ext = lower_ext(path);
    if (ext == ".stheight") {
        return load_stheight(path);
    }

    Result<assets::TextureData> img_res = std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported heightmap format"));
    if (ext == ".png") {
        img_res = assets::load_png(path, false);
    } else if (ext == ".ppm") {
        img_res = assets::load_ppm(path, false);
    } else if (ext == ".tga") {
        img_res = assets::load_tga(path, false);
    } else {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Unsupported heightmap extension (expected .stheight, .png, .ppm, .tga): " + path.string()));
    }
    if (!img_res) {
        return std::unexpected(img_res.error());
    }

    const assets::TextureData& tex = *img_res;
    if (tex.width < 2u || tex.height < 2u || tex.rgba8.size() < static_cast<size_t>(tex.width) * tex.height * 4u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid heightmap image dimensions"));
    }

    TerrainData out;
    if (auto st = out.create_flat(tex.width, tex.height, world_size_x, world_size_z, 0.0f, height_scale); !st) {
        return std::unexpected(st.error());
    }

    constexpr float kInv255 = 1.0f / 255.0f;
    const size_t count = static_cast<size_t>(tex.width) * tex.height;
    for (size_t i = 0u; i < count; ++i) {
        // Luminance from RGB (exact R for grayscale images)
        const float r = static_cast<float>(tex.rgba8[i * 4u + 0u]) * kInv255;
        const float g = static_cast<float>(tex.rgba8[i * 4u + 1u]) * kInv255;
        const float b = static_cast<float>(tex.rgba8[i * 4u + 2u]) * kInv255;
        const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
        out.heights_[i] = lum * height_scale;
    }

    out.recompute_bounds();
    out.auto_splat_by_height_and_slope(splat_params);
    out.bump_revision();
    return out;
}

Status TerrainData::save_heightmap_ppm(const std::filesystem::path& path) const {
    if (!is_valid()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot export empty TerrainData"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const float denom = std::max(1e-5f, height_scale_);
    std::string header = "P6\n" + std::to_string(width_) + " " + std::to_string(depth_) + "\n255\n";
    std::vector<uint8_t> buf;
    buf.reserve(header.size() + static_cast<size_t>(width_) * depth_ * 3u);
    buf.insert(buf.end(), header.begin(), header.end());

    const size_t count = static_cast<size_t>(width_) * depth_;
    for (size_t i = 0u; i < count; ++i) {
        const float norm = std::clamp(heights_[i] / denom, 0.0f, 1.0f);
        const uint8_t v = static_cast<uint8_t>(std::clamp(std::lround(norm * 255.0f), 0L, 255L));
        buf.push_back(v);
        buf.push_back(v);
        buf.push_back(v);
    }

    static std::atomic<uint64_t> ppm_seq{0u};
    std::filesystem::path tmp_path = path;
    tmp_path += ".tmp." + std::to_string(core::os_pid()) + "." +
                std::to_string(ppm_seq.fetch_add(1u, std::memory_order_relaxed));
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open PPM temp file"));
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to write PPM heightmap"));
        }
    }
    Status rep = core::os_atomic_replace_file(tmp_path, path);
    if (!rep) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return rep;
    }
    return {};
}

} // namespace stratum::terrain
