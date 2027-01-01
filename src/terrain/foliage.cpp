#include "stratum/terrain/foliage.hpp"

#include "stratum/core/os.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace stratum::terrain {

namespace {

// Self-contained deterministic PCG32 (XSH-RR) PRNG — bit-identical across compilers & platforms.
struct Pcg32 {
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

    // Uniform float in [0.0f, 1.0f)
    [[nodiscard]] float next_f32() noexcept {
        return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f);
    }

    // Uniform float in [lo, hi]
    [[nodiscard]] float next_range(float lo, float hi) noexcept {
        return lo + (hi - lo) * next_f32();
    }

    [[nodiscard]] uint32_t next_bounded(uint32_t bound) noexcept {
        if (bound <= 1u) return 0u;
        const uint32_t threshold = (0u - bound) % bound;
        for (;;) {
            const uint32_t r = next_u32();
            if (r >= threshold) return r % bound;
        }
    }
};

[[nodiscard]] inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline int32_t safe_floor_i32(double v, int32_t lo, int32_t hi) noexcept {
    if (!std::isfinite(v)) return lo;
    const double floored = std::floor(v);
    if (floored <= static_cast<double>(lo)) return lo;
    if (floored >= static_cast<double>(hi)) return hi;
    return static_cast<int32_t>(floored);
}

[[nodiscard]] inline uint8_t safe_u8_from_01(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(std::lround(static_cast<double>(v) * 255.0));
}

[[nodiscard]] inline uint32_t pack_tint_rgba8(float r, float g, float b, float a = 1.0f) noexcept {
    const uint32_t rb = static_cast<uint32_t>(safe_u8_from_01(r));
    const uint32_t gb = static_cast<uint32_t>(safe_u8_from_01(g));
    const uint32_t bb = static_cast<uint32_t>(safe_u8_from_01(b));
    const uint32_t ab = static_cast<uint32_t>(safe_u8_from_01(a));
    return rb | (gb << 8u) | (bb << 16u) | (ab << 24u);
}

[[nodiscard]] Quat build_foliage_rotation(Vec3 terrain_normal,
                                          float align_weight,
                                          float yaw_rad) noexcept {
    const Quat yaw_q = Quat::from_axis_angle(Vec3::unit_y(), yaw_rad);
    const float w = std::isfinite(align_weight) ? std::clamp(align_weight, 0.0f, 1.0f) : 0.0f;
    if (w <= 1e-5f || !is_finite_vec3(terrain_normal)) {
        return yaw_q;
    }
    const float nlen_sq = length_sq(terrain_normal);
    if (nlen_sq <= 1e-8f) {
        return yaw_q;
    }
    const Vec3 n = terrain_normal * (1.0f / std::sqrt(nlen_sq));
    const Vec3 up = Vec3::unit_y();
    const float d = std::clamp(dot(up, n), -1.0f, 1.0f);
    if (d >= 0.99999f) {
        return yaw_q;
    }
    Quat tilt = Quat::identity();
    if (d <= -0.99999f) {
        tilt = Quat::from_axis_angle(Vec3::unit_x(), kPi * w);
    } else {
        const Vec3 axis = normalize(cross(up, n));
        const float angle = std::acos(d) * w;
        tilt = Quat::from_axis_angle(axis, angle);
    }
    return normalize(tilt * yaw_q);
}

struct SanitizedLayerParams {
    bool valid = false;
    float min_spacing = 1.5f;
    float density_scale = 1.0f;
    float min_height = -10000.0f;
    float max_height = 10000.0f;
    float min_normal_y = 0.0f;
    int32_t splat_layer = -1;
    float min_splat_weight = 0.35f;
    float min_scale = 0.8f;
    float max_scale = 1.25f;
    float align_weight = 0.5f;
    uint32_t max_instances = 16384u;
};

[[nodiscard]] SanitizedLayerParams sanitize_layer_params(const FoliageLayerDesc& desc) noexcept {
    SanitizedLayerParams sp{};
    if (!std::isfinite(desc.min_spacing_m) || desc.min_spacing_m <= 0.0f) return sp;
    if (!std::isfinite(desc.density_scale) || desc.density_scale <= 0.0f) return sp;
    if (!std::isfinite(desc.min_height) || !std::isfinite(desc.max_height) ||
        desc.min_height > desc.max_height) return sp;
    if (!std::isfinite(desc.max_slope_deg) || desc.max_slope_deg < 0.0f) return sp;
    if (!std::isfinite(desc.min_scale) || !std::isfinite(desc.max_scale) ||
        desc.min_scale <= 0.0f || desc.max_scale <= 0.0f) return sp;
    if (!std::isfinite(desc.cull_distance_m) || desc.cull_distance_m <= 0.0f) return sp;
    if (desc.max_instances == 0u) return sp;

    sp.min_spacing = std::clamp(desc.min_spacing_m, 0.05f, 10000.0f);
    sp.density_scale = std::clamp(desc.density_scale, 0.001f, 4.0f);
    sp.min_height = desc.min_height;
    sp.max_height = desc.max_height;
    const float slope_deg = std::clamp(desc.max_slope_deg, 0.0f, 90.0f);
    sp.min_normal_y = std::cos(radians(slope_deg));
    sp.splat_layer = (desc.splat_layer_index >= 0 && desc.splat_layer_index < 4)
        ? desc.splat_layer_index
        : -1;
    sp.min_splat_weight = std::isfinite(desc.min_splat_weight)
        ? std::clamp(desc.min_splat_weight, 0.0f, 1.0f)
        : 0.0f;
    sp.min_scale = std::min(desc.min_scale, desc.max_scale);
    sp.max_scale = std::max(desc.min_scale, desc.max_scale);
    sp.align_weight = std::isfinite(desc.align_to_normal_weight)
        ? std::clamp(desc.align_to_normal_weight, 0.0f, 1.0f)
        : 0.0f;
    sp.max_instances = std::min<uint32_t>(desc.max_instances, 262144u);
    sp.valid = true;
    return sp;
}

[[nodiscard]] bool passes_terrain_filters(const FoliageLayerDesc& desc,
                                          const SanitizedLayerParams& sp,
                                          const TerrainData& terrain,
                                          Vec3 terrain_entity_pos,
                                          float wx,
                                          float wz,
                                          Pcg32& rng,
                                          bool apply_density_thinning,
                                          float& out_wy,
                                          Vec3& out_normal) noexcept {
    const float lx = wx - terrain_entity_pos.x;
    const float lz = wz - terrain_entity_pos.z;
    if (!terrain.contains_local_xz(lx, lz)) {
        return false;
    }

    const float wy = terrain.sample_height(wx, wz, terrain_entity_pos);
    if (!std::isfinite(wy) || wy < sp.min_height || wy > sp.max_height) {
        return false;
    }

    for (const FoliageExclusionBox& box : desc.exclusion_boxes) {
        if (box.contains(wx, wy, wz)) {
            return false;
        }
    }

    const Vec3 nrm = terrain.sample_normal(wx, wz, terrain_entity_pos);
    if (!is_finite_vec3(nrm)) {
        return false;
    }
    const float nlen_sq = length_sq(nrm);
    const Vec3 unit_n = (nlen_sq > 1e-8f) ? (nrm * (1.0f / std::sqrt(nlen_sq))) : Vec3::unit_y();
    // Slope filter: cos(slope) == unit_n.y >= cos(max_slope_deg) - tiny epsilon
    if (unit_n.y < sp.min_normal_y - 1e-5f) {
        return false;
    }

    if (sp.splat_layer >= 0) {
        const Float4 sw = terrain.sample_splat(wx, wz, terrain_entity_pos);
        const float ch[4] = {sw.x, sw.y, sw.z, sw.w};
        if (ch[sp.splat_layer] < sp.min_splat_weight) {
            return false;
        }
    }

    float prob = 1.0f;
    if (desc.density_map.is_valid()) {
        const Float3 org = terrain.origin();
        const float u = (terrain.world_size_x() > 1e-5f)
            ? std::clamp((lx - org.x) / terrain.world_size_x(), 0.0f, 1.0f)
            : 0.0f;
        const float v = (terrain.world_size_z() > 1e-5f)
            ? std::clamp((lz - org.z) / terrain.world_size_z(), 0.0f, 1.0f)
            : 0.0f;
        const float dm = desc.density_map.sample(u, v);
        if (dm <= 1e-5f) return false;
        prob *= dm;
    }
    if (apply_density_thinning && sp.density_scale < 1.0f) {
        prob *= sp.density_scale;
    }
    if (prob < 1.0f) {
        if (rng.next_f32() > prob) {
            return false;
        }
    }

    out_wy = wy;
    out_normal = unit_n;
    return true;
}

[[nodiscard]] FoliageInstance make_foliage_instance(Vec3 world_pos,
                                                    Vec3 normal,
                                                    const SanitizedLayerParams& sp,
                                                    uint32_t layer_index,
                                                    Pcg32& rng,
                                                    uint64_t uid) noexcept {
    FoliageInstance inst{};
    inst.position = world_pos.to_float3();
    const float yaw = rng.next_range(0.0f, kTwoPi);
    inst.rotation = build_foliage_rotation(normal, sp.align_weight, yaw);
    inst.scale = rng.next_range(sp.min_scale, sp.max_scale);
    inst.wind_phase = rng.next_range(0.0f, kTwoPi);
    // Subtle deterministic natural tint variation per instance
    const float shade = rng.next_range(0.84f, 1.08f);
    const float warm = rng.next_range(-0.04f, 0.05f);
    inst.color_rgba8 = pack_tint_rgba8(
        std::clamp(shade + warm, 0.0f, 1.0f),
        std::clamp(shade, 0.0f, 1.0f),
        std::clamp(shade - warm * 0.6f, 0.0f, 1.0f),
        1.0f);
    inst.layer_index = layer_index;
    inst.instance_uid = uid;
    return inst;
}

struct Point2D {
    float x = 0.0f;
    float z = 0.0f;
};

void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void write_i32_le(std::vector<uint8_t>& buf, int32_t v) {
    write_u32_le(buf, static_cast<uint32_t>(v));
}

void write_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    write_u32_le(buf, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    write_u32_le(buf, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFULL));
}

void write_f32_le(std::vector<uint8_t>& buf, float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u32_le(buf, bits);
}

void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(std::min<size_t>(s.size(), 65535u));
    write_u32_le(buf, len);
    buf.insert(buf.end(),
               reinterpret_cast<const uint8_t*>(s.data()),
               reinterpret_cast<const uint8_t*>(s.data()) + len);
}

struct ByteReader {
    const uint8_t* data = nullptr;
    size_t size = 0u;
    size_t pos = 0u;

    [[nodiscard]] bool read_u32(uint32_t& out) noexcept {
        if (pos + 4u > size) return false;
        out = static_cast<uint32_t>(data[pos]) |
              (static_cast<uint32_t>(data[pos + 1u]) << 8u) |
              (static_cast<uint32_t>(data[pos + 2u]) << 16u) |
              (static_cast<uint32_t>(data[pos + 3u]) << 24u);
        pos += 4u;
        return true;
    }

    [[nodiscard]] bool read_i32(int32_t& out) noexcept {
        uint32_t u = 0u;
        if (!read_u32(u)) return false;
        out = static_cast<int32_t>(u);
        return true;
    }

    [[nodiscard]] bool read_u64(uint64_t& out) noexcept {
        uint32_t lo = 0u, hi = 0u;
        if (!read_u32(lo) || !read_u32(hi)) return false;
        out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        return true;
    }

    [[nodiscard]] bool read_f32(float& out) noexcept {
        uint32_t bits = 0u;
        if (!read_u32(bits)) return false;
        std::memcpy(&out, &bits, sizeof(out));
        return std::isfinite(out);
    }

    [[nodiscard]] bool read_str(std::string& out) {
        uint32_t len = 0u;
        if (!read_u32(len) || len > 65535u || pos + len > size) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
};

[[nodiscard]] uint64_t fnv1a_bytes(const uint8_t* ptr, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

float FoliageDensityMap::sample(float u, float v) const noexcept {
    if (!is_valid() || !std::isfinite(u) || !std::isfinite(v)) {
        return 0.0f;
    }
    const float cu = std::clamp(u, 0.0f, 1.0f);
    const float cv = std::clamp(v, 0.0f, 1.0f);
    if (width == 1u && height == 1u) {
        const float val = values[0];
        return std::isfinite(val) ? std::clamp(val, 0.0f, 1.0f) : 0.0f;
    }
    const double fx = static_cast<double>(cu) * static_cast<double>(width - 1u);
    const double fz = static_cast<double>(cv) * static_cast<double>(height - 1u);
    const int32_t x0 = safe_floor_i32(fx, 0, static_cast<int32_t>(width - 1u));
    const int32_t z0 = safe_floor_i32(fz, 0, static_cast<int32_t>(height - 1u));
    const int32_t x1 = std::min<int32_t>(x0 + 1, static_cast<int32_t>(width - 1u));
    const int32_t z1 = std::min<int32_t>(z0 + 1, static_cast<int32_t>(height - 1u));
    const float tx = static_cast<float>(fx - static_cast<double>(x0));
    const float tz = static_cast<float>(fz - static_cast<double>(z0));

    auto at = [&](int32_t ix, int32_t iz) noexcept -> float {
        const float raw = values[static_cast<size_t>(iz) * static_cast<size_t>(width) +
                                 static_cast<size_t>(ix)];
        return std::isfinite(raw) ? std::clamp(raw, 0.0f, 1.0f) : 0.0f;
    };
    const float v00 = at(x0, z0);
    const float v10 = at(x1, z0);
    const float v01 = at(x0, z1);
    const float v11 = at(x1, z1);
    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return std::clamp(a + (b - a) * tz, 0.0f, 1.0f);
}

Mat4 FoliageInstance::model_matrix() const noexcept {
    const float s = (std::isfinite(scale) && scale > 0.0f) ? scale : 1.0f;
    return Mat4::trs(Vec3(position), normalize(rotation), Vec3(s, s, s));
}

void FoliageInstance::write_rows3x4(float rows[12]) const noexcept {
    const Mat4 m = model_matrix();
    rows[0]  = m.cols[0].x; rows[1]  = m.cols[1].x; rows[2]  = m.cols[2].x; rows[3]  = m.cols[3].x;
    rows[4]  = m.cols[0].y; rows[5]  = m.cols[1].y; rows[6]  = m.cols[2].y; rows[7]  = m.cols[3].y;
    rows[8]  = m.cols[0].z; rows[9]  = m.cols[1].z; rows[10] = m.cols[2].z; rows[11] = m.cols[3].z;
}

void FoliageData::clear() noexcept {
    for (auto& l : layers_) {
        detail::TerrainVector<FoliageInstance>().swap(l.instances);
        l.desc.density_map.clear();
    }
    layers_.clear();
    revision_ = 1u;
    next_uid_ = 1u;
}

std::shared_ptr<FoliageData> FoliageData::clone() const {
    return std::make_shared<FoliageData>(*this);
}

size_t FoliageData::total_instance_count() const noexcept {
    size_t total = 0u;
    for (const auto& l : layers_) {
        total += l.instances.size();
    }
    return total;
}

FoliageLayerInstances& FoliageData::add_layer(FoliageLayerDesc desc) {
    FoliageLayerInstances entry{};
    entry.desc = std::move(desc);
    layers_.push_back(std::move(entry));
    ++revision_;
    return layers_.back();
}

void FoliageData::sync_next_uid() noexcept {
    uint64_t mx = 0u;
    for (const auto& l : layers_) {
        for (const auto& inst : l.instances) {
            if (inst.instance_uid > mx) mx = inst.instance_uid;
        }
    }
    if (next_uid_ <= mx) {
        next_uid_ = mx + 1u;
    }
}

uint64_t FoliageData::compute_checksum() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    auto mix_f32 = [&](float f) noexcept {
        uint32_t bits = 0u;
        std::memcpy(&bits, &f, sizeof(bits));
        mix_u64(bits);
    };
    mix_u64(static_cast<uint64_t>(layers_.size()));
    for (const auto& l : layers_) {
        mix_u64(static_cast<uint64_t>(l.instances.size()));
        for (const auto& inst : l.instances) {
            mix_f32(inst.position.x);
            mix_f32(inst.position.y);
            mix_f32(inst.position.z);
            mix_f32(inst.rotation.x);
            mix_f32(inst.rotation.y);
            mix_f32(inst.rotation.z);
            mix_f32(inst.rotation.w);
            mix_f32(inst.scale);
            mix_f32(inst.wind_phase);
            mix_u64(inst.color_rgba8);
            mix_u64(inst.layer_index);
            mix_u64(inst.instance_uid);
        }
    }
    return h;
}

Status FoliageData::save_stfoliage(const std::filesystem::path& path) const {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty .stfoliage path"));
    }
    std::vector<uint8_t> payload;
    payload.reserve(256u + total_instance_count() * 52u);

    write_u32_le(payload, kStFoliageMagic);
    write_u32_le(payload, kStFoliageVersion);
    write_u32_le(payload, static_cast<uint32_t>(layers_.size()));
    write_u64_le(payload, next_uid_);

    for (const auto& layer : layers_) {
        const FoliageLayerDesc& d = layer.desc;
        write_str(payload, d.name);
        write_str(payload, d.mesh_uri);
        write_str(payload, d.albedo_tex_uri);
        write_f32_le(payload, d.albedo.x);
        write_f32_le(payload, d.albedo.y);
        write_f32_le(payload, d.albedo.z);
        write_f32_le(payload, d.albedo.w);
        write_f32_le(payload, d.roughness);
        write_f32_le(payload, d.metallic);
        write_f32_le(payload, d.alpha_cutoff);
        write_u32_le(payload, static_cast<uint32_t>(d.placement_mode));
        write_f32_le(payload, d.min_spacing_m);
        write_f32_le(payload, d.density_scale);
        write_f32_le(payload, d.min_height);
        write_f32_le(payload, d.max_height);
        write_f32_le(payload, d.max_slope_deg);
        write_i32_le(payload, d.splat_layer_index);
        write_f32_le(payload, d.min_splat_weight);
        write_f32_le(payload, d.min_scale);
        write_f32_le(payload, d.max_scale);
        write_f32_le(payload, d.align_to_normal_weight);
        write_f32_le(payload, d.wind_strength);
        write_f32_le(payload, d.wind_frequency);
        write_f32_le(payload, d.cull_distance_m);
        write_u32_le(payload, d.seed);
        write_u32_le(payload, d.max_instances);
        const uint32_t flags = (d.cast_shadows ? 1u : 0u) |
                               (d.double_sided ? 2u : 0u) |
                               (d.visible ? 4u : 0u);
        write_u32_le(payload, flags);

        write_u32_le(payload, static_cast<uint32_t>(d.exclusion_boxes.size()));
        for (const auto& b : d.exclusion_boxes) {
            write_f32_le(payload, b.min.x);
            write_f32_le(payload, b.min.y);
            write_f32_le(payload, b.min.z);
            write_f32_le(payload, b.max.x);
            write_f32_le(payload, b.max.y);
            write_f32_le(payload, b.max.z);
        }

        if (d.density_map.is_valid()) {
            write_u32_le(payload, d.density_map.width);
            write_u32_le(payload, d.density_map.height);
            for (float dv : d.density_map.values) {
                write_f32_le(payload, dv);
            }
        } else {
            write_u32_le(payload, 0u);
            write_u32_le(payload, 0u);
        }

        write_u32_le(payload, static_cast<uint32_t>(layer.instances.size()));
        for (const auto& inst : layer.instances) {
            write_f32_le(payload, inst.position.x);
            write_f32_le(payload, inst.position.y);
            write_f32_le(payload, inst.position.z);
            write_f32_le(payload, inst.rotation.x);
            write_f32_le(payload, inst.rotation.y);
            write_f32_le(payload, inst.rotation.z);
            write_f32_le(payload, inst.rotation.w);
            write_f32_le(payload, inst.scale);
            write_f32_le(payload, inst.wind_phase);
            write_u32_le(payload, inst.color_rgba8);
            write_u32_le(payload, inst.layer_index);
            write_u64_le(payload, inst.instance_uid);
        }
    }

    const uint64_t checksum = fnv1a_bytes(payload.data(), payload.size());
    write_u64_le(payload, checksum);

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    const std::filesystem::path tmp = path.parent_path() / (path.filename().string() + ".tmp");
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open .stfoliage for write: " + tmp.string()));
        }
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
        if (!ofs.good()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing .stfoliage: " + tmp.string()));
        }
    }
    if (auto st = core::os_atomic_replace_file(tmp, path); !st) {
        std::filesystem::remove(tmp, ec);
        return st;
    }
    return {};
}

Result<FoliageData> FoliageData::load_stfoliage(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Could not open .stfoliage: " + path.string()));
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize < 28 || fsize > 128LL * 1024LL * 1024LL) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stfoliage file size"));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!ifs) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed reading .stfoliage"));
    }

    const size_t body_len = raw.size() - 8u;
    ByteReader chk_r{raw.data() + body_len, 8u, 0u};
    uint64_t stored_chk = 0u;
    if (!chk_r.read_u64(stored_chk) || stored_chk != fnv1a_bytes(raw.data(), body_len)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stfoliage checksum mismatch"));
    }

    ByteReader r{raw.data(), body_len, 0u};
    uint32_t magic = 0u, version = 0u, layer_cnt = 0u;
    uint64_t next_uid = 1u;
    if (!r.read_u32(magic) || magic != kStFoliageMagic ||
        !r.read_u32(version) || version != kStFoliageVersion ||
        !r.read_u32(layer_cnt) || layer_cnt > 1024u ||
        !r.read_u64(next_uid)) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stfoliage header"));
    }
    // Minimum serialized layer record is > 112 bytes; reject truncated header bombs before reserving.
    if (static_cast<size_t>(layer_cnt) > (r.size - r.pos) / 64u) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stfoliage layer count"));
    }

    FoliageData out;
    out.next_uid_ = next_uid;
    out.layers_.reserve(layer_cnt);

    for (uint32_t li = 0u; li < layer_cnt; ++li) {
        FoliageLayerInstances layer{};
        FoliageLayerDesc& d = layer.desc;
        uint32_t pmode = 0u, flags = 0u, ex_cnt = 0u, inst_cnt = 0u;
        if (!r.read_str(d.name) || !r.read_str(d.mesh_uri) || !r.read_str(d.albedo_tex_uri) ||
            !r.read_f32(d.albedo.x) || !r.read_f32(d.albedo.y) ||
            !r.read_f32(d.albedo.z) || !r.read_f32(d.albedo.w) ||
            !r.read_f32(d.roughness) || !r.read_f32(d.metallic) || !r.read_f32(d.alpha_cutoff) ||
            !r.read_u32(pmode) || pmode > 1u ||
            !r.read_f32(d.min_spacing_m) || !r.read_f32(d.density_scale) ||
            !r.read_f32(d.min_height) || !r.read_f32(d.max_height) ||
            !r.read_f32(d.max_slope_deg) || !r.read_i32(d.splat_layer_index) ||
            !r.read_f32(d.min_splat_weight) || !r.read_f32(d.min_scale) || !r.read_f32(d.max_scale) ||
            !r.read_f32(d.align_to_normal_weight) || !r.read_f32(d.wind_strength) ||
            !r.read_f32(d.wind_frequency) || !r.read_f32(d.cull_distance_m) ||
            !r.read_u32(d.seed) || !r.read_u32(d.max_instances) || !r.read_u32(flags) ||
            !r.read_u32(ex_cnt) || ex_cnt > 4096u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stfoliage layer descriptor"));
        }
        d.placement_mode = static_cast<FoliagePlacementMode>(pmode);
        d.cast_shadows = (flags & 1u) != 0u;
        d.double_sided = (flags & 2u) != 0u;
        d.visible = (flags & 4u) != 0u;

        if (static_cast<size_t>(ex_cnt) > (r.size - r.pos) / 24u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Truncated .stfoliage exclusion boxes"));
        }
        d.exclusion_boxes.resize(ex_cnt);
        for (uint32_t eb = 0u; eb < ex_cnt; ++eb) {
            auto& b = d.exclusion_boxes[eb];
            if (!r.read_f32(b.min.x) || !r.read_f32(b.min.y) || !r.read_f32(b.min.z) ||
                !r.read_f32(b.max.x) || !r.read_f32(b.max.y) || !r.read_f32(b.max.z)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stfoliage exclusion box"));
            }
        }

        uint32_t dm_w = 0u, dm_h = 0u;
        if (!r.read_u32(dm_w) || !r.read_u32(dm_h) || dm_w > 4096u || dm_h > 4096u ||
            ((dm_w == 0u) != (dm_h == 0u))) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid .stfoliage density map dimensions"));
        }
        if (dm_w > 0u && dm_h > 0u) {
            const size_t dm_count = static_cast<size_t>(dm_w) * static_cast<size_t>(dm_h);
            if (dm_count > 16777216u || dm_count > (r.size - r.pos) / 4u) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Truncated or oversized .stfoliage density map"));
            }
            d.density_map.width = dm_w;
            d.density_map.height = dm_h;
            d.density_map.values.resize(dm_count);
            for (size_t di = 0u; di < dm_count; ++di) {
                if (!r.read_f32(d.density_map.values[di])) {
                    return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stfoliage density map sample"));
                }
            }
        }

        if (!r.read_u32(inst_cnt) || inst_cnt > 1048576u ||
            static_cast<size_t>(inst_cnt) > (r.size - r.pos) / 52u) {
            return std::unexpected(make_error(ErrorCode::ParseError, "Invalid or truncated .stfoliage instance count"));
        }
        layer.instances.resize(inst_cnt);
        for (uint32_t ii = 0u; ii < inst_cnt; ++ii) {
            auto& inst = layer.instances[ii];
            if (!r.read_f32(inst.position.x) || !r.read_f32(inst.position.y) || !r.read_f32(inst.position.z) ||
                !r.read_f32(inst.rotation.x) || !r.read_f32(inst.rotation.y) ||
                !r.read_f32(inst.rotation.z) || !r.read_f32(inst.rotation.w) ||
                !r.read_f32(inst.scale) || !r.read_f32(inst.wind_phase) ||
                !r.read_u32(inst.color_rgba8) || !r.read_u32(inst.layer_index) ||
                !r.read_u64(inst.instance_uid)) {
                return std::unexpected(make_error(ErrorCode::ParseError, "Corrupt .stfoliage instance entry"));
            }
            const float qlen_sq = inst.rotation.x * inst.rotation.x +
                                  inst.rotation.y * inst.rotation.y +
                                  inst.rotation.z * inst.rotation.z +
                                  inst.rotation.w * inst.rotation.w;
            if (!std::isfinite(qlen_sq) || qlen_sq <= 1e-8f) {
                inst.rotation = Quat::identity();
            } else if (std::abs(qlen_sq - 1.0f) > 1e-4f) {
                inst.rotation = normalize(inst.rotation);
            }
        }
        out.layers_.push_back(std::move(layer));
    }

    if (r.pos != r.size) {
        return std::unexpected(make_error(ErrorCode::ParseError, "Unexpected trailing bytes in .stfoliage payload"));
    }

    out.sync_next_uid();
    return out;
}

void generate_foliage_layer(const FoliageLayerDesc& desc,
                            const TerrainData& terrain,
                            Vec3 terrain_entity_pos,
                            uint32_t layer_index,
                            detail::TerrainVector<FoliageInstance>& out_instances,
                            uint64_t* next_uid) {
    out_instances.clear();
    if (!terrain.is_valid() || !is_finite_vec3(terrain_entity_pos)) {
        return;
    }

    const SanitizedLayerParams sp = sanitize_layer_params(desc);
    if (!sp.valid) {
        return;
    }

    const float wx_size = terrain.world_size_x();
    const float wz_size = terrain.world_size_z();
    if (!std::isfinite(wx_size) || !std::isfinite(wz_size) || wx_size <= 1e-4f || wz_size <= 1e-4f) {
        return;
    }

    const Float3 local_org = terrain.origin();
    if (!std::isfinite(local_org.x) || !std::isfinite(local_org.z)) {
        return;
    }
    const double world_min_x = static_cast<double>(terrain_entity_pos.x) + static_cast<double>(local_org.x);
    const double world_min_z = static_cast<double>(terrain_entity_pos.z) + static_cast<double>(local_org.z);

    uint64_t local_uid = (next_uid != nullptr) ? *next_uid : 1u;
    Pcg32 rng{};
    const uint64_t seed_mix = (static_cast<uint64_t>(desc.seed) << 32u) ^
                              (static_cast<uint64_t>(layer_index) * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A5u);
    rng.seed(seed_mix, static_cast<uint64_t>(layer_index) * 2u + 1u);

    if (desc.placement_mode == FoliagePlacementMode::JitteredGrid) {
        // Jittered-grid scatter: deterministic step >= min_spacing_m when density_scale <= 1.0
        const double step = std::max(0.1,
            static_cast<double>(sp.min_spacing) / std::sqrt(static_cast<double>(std::max(sp.density_scale, 0.05f))));
        const int32_t nx = std::min<int32_t>(1024, std::max<int32_t>(1, safe_floor_i32(static_cast<double>(wx_size) / step, 1, 1024)));
        const int32_t nz = std::min<int32_t>(1024, std::max<int32_t>(1, safe_floor_i32(static_cast<double>(wz_size) / step, 1, 1024)));
        const double actual_dx = static_cast<double>(wx_size) / static_cast<double>(nx);
        const double actual_dz = static_cast<double>(wz_size) / static_cast<double>(nz);

        out_instances.reserve(std::min<size_t>(static_cast<size_t>(nx) * static_cast<size_t>(nz), sp.max_instances));

        for (int32_t iz = 0; iz < nz && out_instances.size() < sp.max_instances; ++iz) {
            for (int32_t ix = 0; ix < nx && out_instances.size() < sp.max_instances; ++ix) {
                const float jx = rng.next_range(0.08f, 0.92f);
                const float jz = rng.next_range(0.08f, 0.92f);
                const float wx = static_cast<float>(world_min_x + (static_cast<double>(ix) + static_cast<double>(jx)) * actual_dx);
                const float wz = static_cast<float>(world_min_z + (static_cast<double>(iz) + static_cast<double>(jz)) * actual_dz);

                float wy = 0.0f;
                Vec3 nrm = Vec3::unit_y();
                if (passes_terrain_filters(desc, sp, terrain, terrain_entity_pos, wx, wz, rng, false, wy, nrm)) {
                    out_instances.push_back(
                        make_foliage_instance(Vec3(wx, wy, wz), nrm, sp, layer_index, rng, local_uid++));
                }
            }
        }
        if (next_uid != nullptr) *next_uid = local_uid;
        return;
    }

    // Deterministic Bridson 2D Poisson-Disk Sampling (strict dist >= min_spacing_m invariant!)
    constexpr int32_t kMaxGridDim = 1024;
    const double inv_sqrt2 = 0.7071067811865475;
    // Slight epsilon pad ensures float-rounded XZ distances satisfy dist >= min_spacing_m strictly.
    double r = static_cast<double>(sp.min_spacing) * 1.00001;
    double cell = r * inv_sqrt2;

    const double max_domain = std::max(static_cast<double>(wx_size), static_cast<double>(wz_size));
    if (max_domain / cell > static_cast<double>(kMaxGridDim - 1)) {
        cell = max_domain / static_cast<double>(kMaxGridDim - 1);
        r = std::max(r, cell / inv_sqrt2);
    }

    const int32_t grid_w = std::clamp(safe_floor_i32(static_cast<double>(wx_size) / cell, 0, kMaxGridDim - 1) + 1, 1, kMaxGridDim);
    const int32_t grid_h = std::clamp(safe_floor_i32(static_cast<double>(wz_size) / cell, 0, kMaxGridDim - 1) + 1, 1, kMaxGridDim);

    const uint32_t kAttempts = (sp.density_scale > 1.0f)
        ? std::min<uint32_t>(48u, 30u + static_cast<uint32_t>((sp.density_scale - 1.0f) * 6.0f))
        : 30u;
    const size_t max_raw_points = std::min<size_t>(
        std::max<size_t>(static_cast<size_t>(sp.max_instances) * 6u, 65536u),
        262144u);

    detail::TerrainVector<int32_t> grid;
    grid.assign(static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h), -1);
    detail::TerrainVector<Point2D> points;
    detail::TerrainVector<int32_t> active;

    const double r_sq = r * r;
    auto insert_point = [&](float px, float pz) {
        const int32_t gx = safe_floor_i32(static_cast<double>(px) / cell, 0, grid_w - 1);
        const int32_t gz = safe_floor_i32(static_cast<double>(pz) / cell, 0, grid_h - 1);
        const int32_t pid = static_cast<int32_t>(points.size());
        points.push_back(Point2D{px, pz});
        active.push_back(pid);
        grid[static_cast<size_t>(gz) * static_cast<size_t>(grid_w) + static_cast<size_t>(gx)] = pid;
    };

    auto is_far_enough = [&](float cx, float cz) noexcept -> bool {
        if (cx < 0.0f || cz < 0.0f || cx > wx_size || cz > wz_size) return false;
        const int32_t gx = safe_floor_i32(static_cast<double>(cx) / cell, 0, grid_w - 1);
        const int32_t gz = safe_floor_i32(static_cast<double>(cz) / cell, 0, grid_h - 1);
        const int32_t x0 = std::max<int32_t>(0, gx - 2);
        const int32_t x1 = std::min<int32_t>(grid_w - 1, gx + 2);
        const int32_t z0 = std::max<int32_t>(0, gz - 2);
        const int32_t z1 = std::min<int32_t>(grid_h - 1, gz + 2);
        for (int32_t iz = z0; iz <= z1; ++iz) {
            const size_t row_off = static_cast<size_t>(iz) * static_cast<size_t>(grid_w);
            for (int32_t ix = x0; ix <= x1; ++ix) {
                const int32_t ni = grid[row_off + static_cast<size_t>(ix)];
                if (ni < 0) continue;
                const Point2D& np = points[static_cast<size_t>(ni)];
                const double dx = static_cast<double>(cx) - static_cast<double>(np.x);
                const double dz = static_cast<double>(cz) - static_cast<double>(np.z);
                if (dx * dx + dz * dz < r_sq) {
                    return false;
                }
            }
        }
        return true;
    };

    // Initial deterministic seed point inside domain [0, wx_size] x [0, wz_size].
    // Sequence RNG draws explicitly (matching GCC's right-to-left argument order)
    // so Bridson scatter and visual goldens are bit-identical across GCC, Clang, and MSVC.
    const float init_z = rng.next_f32() * wz_size;
    const float init_x = rng.next_f32() * wx_size;
    insert_point(init_x, init_z);

    while (!active.empty() && points.size() < max_raw_points) {
        const uint32_t aidx = rng.next_bounded(static_cast<uint32_t>(active.size()));
        const Point2D origin_pt = points[static_cast<size_t>(active[aidx])];
        bool accepted = false;
        for (uint32_t attempt = 0u; attempt < kAttempts; ++attempt) {
            const double angle = static_cast<double>(rng.next_f32()) * static_cast<double>(kTwoPi);
            // Uniform area distribution in annulus [r, 2r]
            const double rad = r * std::sqrt(1.0 + 3.0 * static_cast<double>(rng.next_f32()));
            const float cx = static_cast<float>(static_cast<double>(origin_pt.x) + rad * std::cos(angle));
            const float cz = static_cast<float>(static_cast<double>(origin_pt.z) + rad * std::sin(angle));
            if (is_far_enough(cx, cz)) {
                insert_point(cx, cz);
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            active[aidx] = active.back();
            active.pop_back();
        }
    }

    // Evaluate each Bridson point against terrain height, slope, splatmap, density map & exclusion boxes.
    // Because every accepted instance is a subset of `points`, exact dist >= min_spacing_m is preserved!
    out_instances.reserve(std::min<size_t>(points.size(), sp.max_instances));
    for (const Point2D& pt : points) {
        if (out_instances.size() >= sp.max_instances) break;
        const float wx = static_cast<float>(world_min_x + static_cast<double>(pt.x));
        const float wz = static_cast<float>(world_min_z + static_cast<double>(pt.z));
        float wy = 0.0f;
        Vec3 nrm = Vec3::unit_y();
        if (passes_terrain_filters(desc, sp, terrain, terrain_entity_pos, wx, wz, rng, true, wy, nrm)) {
            out_instances.push_back(
                make_foliage_instance(Vec3(wx, wy, wz), nrm, sp, layer_index, rng, local_uid++));
        }
    }

    if (next_uid != nullptr) {
        *next_uid = local_uid;
    }
}

void regenerate_foliage(FoliageData& foliage,
                        const TerrainData& terrain,
                        Vec3 terrain_entity_pos) {
    uint64_t uid_cursor = 1u;
    auto& layers = foliage.layers();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(layers.size()); ++i) {
        generate_foliage_layer(layers[i].desc, terrain, terrain_entity_pos, i, layers[i].instances, &uid_cursor);
    }
    foliage.sync_next_uid();
    foliage.bump_revision();
}

bool apply_foliage_brush(FoliageData& foliage,
                         const TerrainData* terrain,
                         Vec3 terrain_entity_pos,
                         Vec3 world_hit_pos,
                         const FoliageBrushParams& params,
                         FoliageBrushDelta* out_delta) {
    if (out_delta) out_delta->clear();
    if (!is_finite_vec3(world_hit_pos) || !is_finite_vec3(terrain_entity_pos)) {
        return false;
    }
    if (!std::isfinite(params.radius) || params.radius <= 1e-4f) {
        return false;
    }
    if (params.layer_index >= foliage.layer_count()) {
        return false;
    }

    FoliageLayerInstances& layer = foliage.layers()[params.layer_index];
    const float radius = std::clamp(params.radius, 0.05f, 500.0f);
    const double radius_sq = static_cast<double>(radius) * static_cast<double>(radius);

    if (params.mode == FoliageBrushMode::Erase) {
        FoliageBrushDelta local_delta{};
        local_delta.layer_index = params.layer_index;

        detail::TerrainVector<FoliageInstance> kept;
        kept.reserve(layer.instances.size());
        for (const FoliageInstance& inst : layer.instances) {
            const double dx = static_cast<double>(inst.position.x) - static_cast<double>(world_hit_pos.x);
            const double dz = static_cast<double>(inst.position.z) - static_cast<double>(world_hit_pos.z);
            if (dx * dx + dz * dz <= radius_sq) {
                local_delta.removed.push_back(inst);
            } else {
                kept.push_back(inst);
            }
        }

        if (local_delta.removed.empty()) {
            return false;
        }
        layer.instances.swap(kept);
        foliage.bump_revision();
        if (out_delta) {
            *out_delta = std::move(local_delta);
        }
        return true;
    }

    // FoliageBrushMode::Paint — Poisson-spaced placement aligned to terrain inside brush disk
    FoliageLayerDesc eff_desc = layer.desc;
    if (std::isfinite(params.min_spacing_override) && params.min_spacing_override > 0.0f) {
        eff_desc.min_spacing_m = params.min_spacing_override;
    }
    if (std::isfinite(params.density_scale) && params.density_scale > 0.0f) {
        eff_desc.density_scale = params.density_scale;
    }
    const SanitizedLayerParams sp = sanitize_layer_params(eff_desc);
    if (!sp.valid) {
        return false;
    }
    if (layer.instances.size() >= sp.max_instances) {
        return false;
    }

    const double spacing = static_cast<double>(sp.min_spacing) * 1.00001;
    const double spacing_sq = spacing * spacing;
    const double area = static_cast<double>(kPi) * radius_sq;
    const double est_cap = (area / std::max(0.01, spacing_sq)) * static_cast<double>(std::clamp(sp.density_scale, 0.1f, 4.0f));
    const uint32_t max_new = static_cast<uint32_t>(std::clamp(
        std::ceil(est_cap), 1.0,
        static_cast<double>(std::min<size_t>(256u, sp.max_instances - layer.instances.size()))));
    const uint32_t attempts = std::min<uint32_t>(max_new * 16u, 4096u);

    Pcg32 rng{};
    uint32_t hx_bits = 0u, hz_bits = 0u;
    std::memcpy(&hx_bits, &world_hit_pos.x, sizeof(hx_bits));
    std::memcpy(&hz_bits, &world_hit_pos.z, sizeof(hz_bits));
    const uint64_t seed_val = (static_cast<uint64_t>(params.stroke_seed) << 32u) ^
                              (static_cast<uint64_t>(hx_bits) * 0x9E3779B97F4A7C15ULL) ^
                              (static_cast<uint64_t>(hz_bits) * 0xBF58476D1CE4E5B9ULL) ^
                              static_cast<uint64_t>(params.layer_index + 1u);
    rng.seed(seed_val, static_cast<uint64_t>(params.stroke_seed) * 2u + 1u);

    // Collect existing nearby instances once for fast O(k) spacing check
    detail::TerrainVector<Point2D> nearby;
    const double check_r = static_cast<double>(radius) + spacing;
    const double check_r_sq = check_r * check_r;
    for (const FoliageInstance& inst : layer.instances) {
        const double dx = static_cast<double>(inst.position.x) - static_cast<double>(world_hit_pos.x);
        const double dz = static_cast<double>(inst.position.z) - static_cast<double>(world_hit_pos.z);
        if (dx * dx + dz * dz <= check_r_sq) {
            nearby.push_back(Point2D{inst.position.x, inst.position.z});
        }
    }

    FoliageBrushDelta local_delta{};
    local_delta.layer_index = params.layer_index;
    foliage.sync_next_uid();

    for (uint32_t a = 0u; a < attempts && local_delta.added.size() < max_new; ++a) {
        const double angle = static_cast<double>(rng.next_f32()) * static_cast<double>(kTwoPi);
        const double rad = static_cast<double>(radius) * std::sqrt(static_cast<double>(rng.next_f32()));
        const float wx = static_cast<float>(static_cast<double>(world_hit_pos.x) + rad * std::cos(angle));
        const float wz = static_cast<float>(static_cast<double>(world_hit_pos.z) + rad * std::sin(angle));

        bool too_close = false;
        for (const Point2D& np : nearby) {
            const double dx = static_cast<double>(wx) - static_cast<double>(np.x);
            const double dz = static_cast<double>(wz) - static_cast<double>(np.z);
            if (dx * dx + dz * dz < spacing_sq) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;

        float wy = world_hit_pos.y;
        Vec3 nrm = Vec3::unit_y();
        if (terrain != nullptr && terrain->is_valid()) {
            if (params.respect_layer_filters) {
                if (!passes_terrain_filters(eff_desc, sp, *terrain, terrain_entity_pos, wx, wz, rng, false, wy, nrm)) {
                    continue;
                }
            } else {
                const float lx = wx - terrain_entity_pos.x;
                const float lz = wz - terrain_entity_pos.z;
                if (!terrain->contains_local_xz(lx, lz)) continue;
                wy = terrain->sample_height(wx, wz, terrain_entity_pos);
                nrm = terrain->sample_normal(wx, wz, terrain_entity_pos);
                if (!std::isfinite(wy) || !is_finite_vec3(nrm)) continue;
            }
        }

        const FoliageInstance inst = make_foliage_instance(
            Vec3(wx, wy, wz), nrm, sp, params.layer_index, rng, foliage.next_uid());
        nearby.push_back(Point2D{wx, wz});
        layer.instances.push_back(inst);
        local_delta.added.push_back(inst);
    }

    if (local_delta.added.empty()) {
        return false;
    }

    foliage.bump_revision();
    if (out_delta) {
        *out_delta = std::move(local_delta);
    }
    return true;
}

void apply_foliage_delta(FoliageData& foliage,
                         const FoliageBrushDelta& delta,
                         bool use_after) {
    if (delta.empty() || delta.layer_index >= foliage.layer_count()) {
        return;
    }

    FoliageLayerInstances& layer = foliage.layers()[delta.layer_index];
    const auto& to_remove = use_after ? delta.removed : delta.added;
    const auto& to_add = use_after ? delta.added : delta.removed;

    if (!to_remove.empty()) {
        std::unordered_set<uint64_t> rem_uids;
        rem_uids.reserve(to_remove.size());
        for (const FoliageInstance& inst : to_remove) {
            rem_uids.insert(inst.instance_uid);
        }
        detail::TerrainVector<FoliageInstance> kept;
        kept.reserve(layer.instances.size());
        for (const FoliageInstance& inst : layer.instances) {
            if (rem_uids.find(inst.instance_uid) == rem_uids.end()) {
                kept.push_back(inst);
            }
        }
        layer.instances.swap(kept);
    }

    if (!to_add.empty()) {
        std::unordered_set<uint64_t> existing_uids;
        existing_uids.reserve(layer.instances.size() + to_add.size());
        for (const FoliageInstance& inst : layer.instances) {
            existing_uids.insert(inst.instance_uid);
        }
        layer.instances.reserve(layer.instances.size() + to_add.size());
        for (const FoliageInstance& inst : to_add) {
            if (existing_uids.insert(inst.instance_uid).second) {
                layer.instances.push_back(inst);
            }
        }
    }

    // Keep deterministic canonical order by instance_uid so Undo/Redo restores exact byte equality!
    std::sort(layer.instances.begin(), layer.instances.end(),
              [](const FoliageInstance& a, const FoliageInstance& b) noexcept {
                  return a.instance_uid < b.instance_uid;
              });

    foliage.sync_next_uid();
    foliage.bump_revision();
}

void merge_foliage_deltas(FoliageBrushDelta& base, const FoliageBrushDelta& next) {
    if (next.empty() || base.layer_index != next.layer_index) {
        return;
    }

    // If `next.removed` deletes something that was added earlier in `base.added`, cancel both out.
    if (!next.removed.empty()) {
        std::unordered_set<uint64_t> next_rem_uids;
        next_rem_uids.reserve(next.removed.size());
        for (const auto& inst : next.removed) {
            next_rem_uids.insert(inst.instance_uid);
        }

        std::unordered_set<uint64_t> cancelled_uids;
        detail::TerrainVector<FoliageInstance> kept_added;
        kept_added.reserve(base.added.size());
        for (const auto& inst : base.added) {
            if (next_rem_uids.find(inst.instance_uid) != next_rem_uids.end()) {
                cancelled_uids.insert(inst.instance_uid);
            } else {
                kept_added.push_back(inst);
            }
        }
        base.added.swap(kept_added);

        for (const auto& inst : next.removed) {
            if (cancelled_uids.find(inst.instance_uid) == cancelled_uids.end()) {
                base.removed.push_back(inst);
            }
        }
    }

    if (!next.added.empty()) {
        base.added.reserve(base.added.size() + next.added.size());
        for (const auto& inst : next.added) {
            base.added.push_back(inst);
        }
    }
}

namespace {

bool can_bend(const FoliageBendInteract& st) noexcept {
    return std::isfinite(st.pos.x) && std::isfinite(st.pos.y) && std::isfinite(st.pos.z) &&
           std::isfinite(st.radius) && st.radius > 1e-4f &&
           std::isfinite(st.strength) && st.strength > 1e-5f;
}

} // namespace

FoliageBendArea foliage_bend_area(std::span<const FoliageBendInteract> stamps) noexcept {
    FoliageBendArea area{};
    bool empty = true;
    for (const FoliageBendInteract& st : stamps) {
        if (!can_bend(st)) continue;
        // A little wider than the radius, so that rounding far from the origin never leaves out a plant at the edge
        const float reach = st.radius * 1.001f + 1e-5f * std::max(std::abs(st.pos.x), std::abs(st.pos.z));
        area.min_x = empty ? st.pos.x - reach : std::min(area.min_x, st.pos.x - reach);
        area.max_x = empty ? st.pos.x + reach : std::max(area.max_x, st.pos.x + reach);
        area.min_z = empty ? st.pos.z - reach : std::min(area.min_z, st.pos.z - reach);
        area.max_z = empty ? st.pos.z + reach : std::max(area.max_z, st.pos.z + reach);
        empty = false;
    }
    return area;
}

Vec3 evaluate_foliage_bend_vector(Vec3 world_pos,
                                  std::span<const FoliageBendInteract> stamps) noexcept {
    if (!is_finite_vec3(world_pos) || stamps.empty()) {
        return Vec3::zero();
    }
    float accum_x = 0.0f;
    float accum_z = 0.0f;
    for (const FoliageBendInteract& st : stamps) {
        if (!can_bend(st)) {
            continue;
        }
        const float dx = world_pos.x - st.pos.x;
        const float dy = world_pos.y - st.pos.y;
        const float dz = world_pos.z - st.pos.z;
        const float r = st.radius;
        if (std::abs(dy) > std::max(r * 1.5f, 2.5f)) {
            continue;
        }
        const float dist_xz_sq = dx * dx + dz * dz;
        const float r_sq = r * r;
        if (dist_xz_sq >= r_sq) {
            continue;
        }
        const float dist_xz = std::sqrt(dist_xz_sq);
        const float t = 1.0f - (dist_xz / r);
        const float falloff = t * t * std::clamp(st.strength, 0.0f, 2.0f);

        float rad_x = 0.0f;
        float rad_z = 0.0f;
        if (dist_xz > 1e-4f) {
            const float inv_d = 1.0f / dist_xz;
            rad_x = dx * inv_d;
            rad_z = dz * inv_d;
        }

        float dir_x = 0.0f;
        float dir_z = 0.0f;
        bool has_dir = false;
        if (std::isfinite(st.dir.x) && std::isfinite(st.dir.z)) {
            const float dlen_sq = st.dir.x * st.dir.x + st.dir.z * st.dir.z;
            if (dlen_sq > 1e-6f) {
                const float inv_dl = 1.0f / std::sqrt(dlen_sq);
                dir_x = st.dir.x * inv_dl;
                dir_z = st.dir.z * inv_dl;
                has_dir = true;
            }
        }

        float push_x = rad_x;
        float push_z = rad_z;
        if (has_dir) {
            if (dist_xz > 1e-4f) {
                push_x = rad_x * 0.45f + dir_x * 0.55f;
                push_z = rad_z * 0.45f + dir_z * 0.55f;
            } else {
                push_x = dir_x;
                push_z = dir_z;
            }
        } else if (dist_xz <= 1e-4f) {
            push_x = 1.0f;
            push_z = 0.0f;
        }

        const float plen_sq = push_x * push_x + push_z * push_z;
        if (plen_sq > 1e-6f) {
            const float inv_pl = 1.0f / std::sqrt(plen_sq);
            accum_x += push_x * inv_pl * falloff;
            accum_z += push_z * inv_pl * falloff;
        }
    }

    const float mag_sq = accum_x * accum_x + accum_z * accum_z;
    if (!std::isfinite(mag_sq) || mag_sq <= 1e-8f) {
        return Vec3::zero();
    }
    const float mag = std::sqrt(mag_sq);
    constexpr float kMaxBendMag = 1.35f;
    if (mag > kMaxBendMag) {
        const float s = kMaxBendMag / mag;
        accum_x *= s;
        accum_z *= s;
    }
    const float clamped_mag = std::min(mag, kMaxBendMag);
    const float droop_y = -0.35f * clamped_mag * clamped_mag;
    return Vec3(accum_x, droop_y, accum_z);
}

bool apply_foliage_bend_to_instance(FoliageInstance& inst,
                                    std::span<const FoliageBendInteract> stamps) noexcept {
    if (stamps.empty()) {
        return false;
    }
    const Vec3 bend = evaluate_foliage_bend_vector(Vec3(inst.position), stamps);
    const float horiz_sq = bend.x * bend.x + bend.z * bend.z;
    if (horiz_sq <= 1e-8f) {
        return false;
    }
    const float horiz_mag = std::sqrt(horiz_sq);
    const float inv_h = 1.0f / horiz_mag;
    const Vec3 push_dir(bend.x * inv_h, 0.0f, bend.z * inv_h);
    // Tilt axis = cross(Up, push_dir) rotates +Y smoothly toward push_dir around pinned root
    const Vec3 axis(push_dir.z, 0.0f, -push_dir.x);
    const float tilt_angle = std::clamp(horiz_mag * 0.92f, 0.0f, 1.28f); // up to ~73 degrees
    const Quat bend_rot = Quat::from_axis_angle(axis, tilt_angle);
    inst.rotation = normalize(bend_rot * inst.rotation);
    return true;
}

} // namespace stratum::terrain
