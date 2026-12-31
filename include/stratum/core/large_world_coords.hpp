#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"

#include <cmath>
#include <compare>
#include <cstdint>

namespace stratum {

// Safe world coordinate magnitude bound (+/-10,000 km along each axis).
// At +/-1e7 m, IEEE-754 double still provides ~1.86 nm ULP precision,
// whereas float32 degrades to ~1.0 m ULP (and ~7.81 mm at +/-100 km).
inline constexpr double kMaxWorldCoordMeters = 1.0e7;
inline constexpr double kDefaultSectorSizeMeters = 512.0;
inline constexpr double kDefaultRebaseThresholdMeters = 512.0;
inline constexpr double kMinSectorSizeMeters = 16.0;
inline constexpr double kMaxSectorSizeMeters = 65536.0;
// Sub-millimeter wire quantization scale for sector-local offsets: 1 / 65536 m (~0.01526 mm step, <= 0.00763 mm error).
inline constexpr double kLwcWireLocalQuantScale = 65536.0;

struct WorldCoord3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr WorldCoord3() noexcept = default;
    constexpr explicit WorldCoord3(double s) noexcept : x(s), y(s), z(s) {}
    constexpr WorldCoord3(double x_, double y_, double z_) noexcept : x(x_), y(y_), z(z_) {}
    constexpr explicit WorldCoord3(Vec3 v) noexcept
        : x(static_cast<double>(v.x)), y(static_cast<double>(v.y)), z(static_cast<double>(v.z)) {}
    constexpr explicit WorldCoord3(Float3 f) noexcept
        : x(static_cast<double>(f.x)), y(static_cast<double>(f.y)), z(static_cast<double>(f.z)) {}

    [[nodiscard]] static constexpr WorldCoord3 zero() noexcept { return WorldCoord3(0.0, 0.0, 0.0); }
    [[nodiscard]] static constexpr WorldCoord3 from_vec3(Vec3 v) noexcept { return WorldCoord3(v); }
    [[nodiscard]] static constexpr WorldCoord3 from_float3(Float3 f) noexcept { return WorldCoord3(f); }

    [[nodiscard]] constexpr double& operator[](int i) noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }
    [[nodiscard]] constexpr double operator[](int i) const noexcept {
        return i == 0 ? x : (i == 1 ? y : z);
    }

    [[nodiscard]] constexpr WorldCoord3 operator-() const noexcept {
        return WorldCoord3(-x, -y, -z);
    }

    constexpr WorldCoord3& operator+=(const WorldCoord3& rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }

    constexpr WorldCoord3& operator-=(const WorldCoord3& rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }

    constexpr WorldCoord3& operator*=(double s) noexcept {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    constexpr WorldCoord3& operator/=(double s) noexcept {
        const double inv = 1.0 / s;
        x *= inv;
        y *= inv;
        z *= inv;
        return *this;
    }

    [[nodiscard]] constexpr bool operator==(const WorldCoord3& rhs) const noexcept {
        return x == rhs.x && y == rhs.y && z == rhs.z;
    }

    [[nodiscard]] inline bool is_finite() const noexcept {
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
    }

    [[nodiscard]] inline bool is_within_bounds(double max_abs_m = kMaxWorldCoordMeters) const noexcept {
        if (!is_finite() || !std::isfinite(max_abs_m) || max_abs_m <= 0.0) {
            return false;
        }
        return std::abs(x) <= max_abs_m &&
               std::abs(y) <= max_abs_m &&
               std::abs(z) <= max_abs_m;
    }

    [[nodiscard]] constexpr double length_sq() const noexcept {
        return x * x + y * y + z * z;
    }

    [[nodiscard]] inline double length() const noexcept {
        return std::sqrt(length_sq());
    }

    [[nodiscard]] constexpr double distance_sq(const WorldCoord3& other) const noexcept {
        const double dx = x - other.x;
        const double dy = y - other.y;
        const double dz = z - other.z;
        return dx * dx + dy * dy + dz * dz;
    }

    [[nodiscard]] inline double distance(const WorldCoord3& other) const noexcept {
        return std::sqrt(distance_sq(other));
    }

    [[nodiscard]] constexpr Vec3 to_vec3_lossy() const noexcept {
        return Vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
    }

    [[nodiscard]] constexpr Float3 to_float3_lossy() const noexcept {
        return Float3{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
    }
};
static_assert(sizeof(WorldCoord3) == 24);

[[nodiscard]] constexpr WorldCoord3 operator+(WorldCoord3 a, const WorldCoord3& b) noexcept {
    a += b;
    return a;
}

[[nodiscard]] constexpr WorldCoord3 operator-(WorldCoord3 a, const WorldCoord3& b) noexcept {
    a -= b;
    return a;
}

[[nodiscard]] constexpr WorldCoord3 operator*(WorldCoord3 a, double s) noexcept {
    a *= s;
    return a;
}

[[nodiscard]] constexpr WorldCoord3 operator*(double s, WorldCoord3 a) noexcept {
    a *= s;
    return a;
}

[[nodiscard]] constexpr WorldCoord3 operator/(WorldCoord3 a, double s) noexcept {
    a /= s;
    return a;
}

[[nodiscard]] constexpr double dot(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr double distance_sq(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    return a.distance_sq(b);
}

[[nodiscard]] inline double distance(const WorldCoord3& a, const WorldCoord3& b) noexcept {
    return a.distance(b);
}

// Exact IEEE-754 float32 / float64 ULP spacing (in meters) at magnitude |coord_m|.
// Returns NaN if coord_m is non-finite.
[[nodiscard]] double float32_precision_ulp_m(double coord_m) noexcept;
[[nodiscard]] double float64_precision_ulp_m(double coord_m) noexcept;

struct SectorCoord3 {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    constexpr bool operator==(const SectorCoord3&) const = default;
    constexpr auto operator<=>(const SectorCoord3&) const = default;
};

struct WorldOriginConfig {
    double sector_size_m = kDefaultSectorSizeMeters;
    double rebase_threshold_m = kDefaultRebaseThresholdMeters;
    bool rebase_y = true;
    bool auto_rebase_enabled = true;
    double max_world_coord_m = kMaxWorldCoordMeters;

    constexpr bool operator==(const WorldOriginConfig&) const = default;
};

struct WorldOriginState {
    WorldCoord3 origin_world_m{0.0, 0.0, 0.0};
    int64_t sector_x = 0;
    int64_t sector_y = 0;
    int64_t sector_z = 0;
    double sector_size_m = kDefaultSectorSizeMeters;
    double rebase_threshold_m = kDefaultRebaseThresholdMeters;
    uint64_t rebase_count = 0ULL;
    // Cumulative sum of all world-space origin deltas applied across rebases.
    WorldCoord3 rebase_delta_world_m{0.0, 0.0, 0.0};
    // Delta of the most recent rebase in world space (new_origin - old_origin).
    WorldCoord3 last_rebase_delta_world_m{0.0, 0.0, 0.0};
    bool rebase_y = true;
    bool auto_rebase_enabled = true;

    [[nodiscard]] constexpr SectorCoord3 sector() const noexcept {
        return SectorCoord3{sector_x, sector_y, sector_z};
    }

    [[nodiscard]] constexpr bool is_default_origin() const noexcept {
        return origin_world_m.x == 0.0 && origin_world_m.y == 0.0 && origin_world_m.z == 0.0 &&
               sector_x == 0 && sector_y == 0 && sector_z == 0 &&
               rebase_count == 0ULL &&
               rebase_delta_world_m.x == 0.0 && rebase_delta_world_m.y == 0.0 && rebase_delta_world_m.z == 0.0;
    }

    constexpr bool operator==(const WorldOriginState& o) const noexcept {
        return origin_world_m == o.origin_world_m &&
               sector_x == o.sector_x &&
               sector_y == o.sector_y &&
               sector_z == o.sector_z &&
               sector_size_m == o.sector_size_m &&
               rebase_threshold_m == o.rebase_threshold_m &&
               rebase_count == o.rebase_count &&
               rebase_delta_world_m == o.rebase_delta_world_m &&
               rebase_y == o.rebase_y &&
               auto_rebase_enabled == o.auto_rebase_enabled;
    }
};

struct WorldOriginRebaseEvent {
    WorldCoord3 old_origin_world_m{0.0, 0.0, 0.0};
    WorldCoord3 new_origin_world_m{0.0, 0.0, 0.0};
    // World-space shift of the floating origin: new_origin - old_origin.
    WorldCoord3 delta_world_m{0.0, 0.0, 0.0};
    // Local-space translation applied to live objects: -delta_world_m.
    Vec3 local_shift{0.0f, 0.0f, 0.0f};
    SectorCoord3 old_sector{};
    SectorCoord3 new_sector{};
    uint64_t rebase_count = 0ULL;
};

// Wire-friendly sector + sub-millimeter local quantization for Large-World Coordinates.
// Preserves < 0.008 mm precision across the full +/-10,000 km world range.
struct SectorQuantizedCoord {
    int32_t sector_x = 0;
    int32_t sector_y = 0;
    int32_t sector_z = 0;
    uint32_t local_q_x = 0u;
    uint32_t local_q_y = 0u;
    uint32_t local_q_z = 0u;

    constexpr bool operator==(const SectorQuantizedCoord&) const = default;
};

[[nodiscard]] Status validate_world_coord(const WorldCoord3& coord,
                                          double max_abs_m = kMaxWorldCoordMeters);
[[nodiscard]] Status validate_world_origin_config(const WorldOriginConfig& cfg);
[[nodiscard]] Status validate_world_origin_state(const WorldOriginState& state,
                                                 double max_abs_m = kMaxWorldCoordMeters);

[[nodiscard]] WorldOriginState make_world_origin_state(const WorldOriginConfig& cfg) noexcept;

[[nodiscard]] SectorCoord3 world_to_sector(const WorldCoord3& world_pos,
                                           double sector_size_m = kDefaultSectorSizeMeters) noexcept;
[[nodiscard]] WorldCoord3 sector_to_origin_world(const SectorCoord3& sector,
                                                 double sector_size_m = kDefaultSectorSizeMeters) noexcept;

// Checks hysteresis against `state.rebase_threshold_m`. If `focus_local` exceeds the threshold
// on any enabled axis, returns true and writes the snapped sector-aligned target origin.
[[nodiscard]] bool should_rebase_world_origin(const WorldOriginState& state,
                                              Vec3 focus_local,
                                              WorldCoord3& out_new_origin_world_m,
                                              double max_abs_m = kMaxWorldCoordMeters) noexcept;

// Exact double-precision conversions between world space and floating-origin local space.
[[nodiscard]] Vec3 world_to_local(const WorldCoord3& world_pos,
                                  const WorldCoord3& origin_world_m) noexcept;
[[nodiscard]] Vec3 world_to_local(const WorldCoord3& world_pos,
                                  const WorldOriginState& origin) noexcept;

[[nodiscard]] WorldCoord3 local_to_world(Vec3 local_pos,
                                         const WorldCoord3& origin_world_m) noexcept;
[[nodiscard]] WorldCoord3 local_to_world(Vec3 local_pos,
                                         const WorldOriginState& origin) noexcept;

// Camera-relative GPU transform construction: subtracts double-precision camera world position
// BEFORE narrowing translation to float32, preventing vertex jitter and shadow shimmer even at +/-100 km.
[[nodiscard]] Mat4 camera_relative_world_matrix(const WorldCoord3& entity_world,
                                                Quat rotation,
                                                Vec3 scale,
                                                const WorldCoord3& cam_world) noexcept;

[[nodiscard]] Mat4 camera_relative_view_matrix(Vec3 cam_fwd, Vec3 cam_up) noexcept;

[[nodiscard]] Mat4 camera_relative_light_view_matrix(const WorldCoord3& shadow_focus_world,
                                                     const WorldCoord3& cam_world,
                                                     Vec3 sun_dir,
                                                     float pullback_m,
                                                     Vec3 light_up) noexcept;

// Sector-quantized LWC wire encoding/decoding (sub-millimeter accuracy across +/-10,000 km).
[[nodiscard]] Status encode_sector_quantized_coord(const WorldCoord3& world_pos,
                                                   SectorQuantizedCoord& out,
                                                   double sector_size_m = kDefaultSectorSizeMeters,
                                                   double max_abs_m = kMaxWorldCoordMeters) noexcept;

[[nodiscard]] Status decode_sector_quantized_coord(const SectorQuantizedCoord& q,
                                                   WorldCoord3& out_world_pos,
                                                   double sector_size_m = kDefaultSectorSizeMeters,
                                                   double max_abs_m = kMaxWorldCoordMeters) noexcept;

} // namespace stratum

namespace stratum::core {
using stratum::SectorCoord3;
using stratum::SectorQuantizedCoord;
using stratum::WorldCoord3;
using stratum::WorldOriginConfig;
using stratum::WorldOriginRebaseEvent;
using stratum::WorldOriginState;
using stratum::camera_relative_light_view_matrix;
using stratum::camera_relative_view_matrix;
using stratum::camera_relative_world_matrix;
using stratum::decode_sector_quantized_coord;
using stratum::encode_sector_quantized_coord;
using stratum::float32_precision_ulp_m;
using stratum::float64_precision_ulp_m;
using stratum::kDefaultRebaseThresholdMeters;
using stratum::kDefaultSectorSizeMeters;
using stratum::kLwcWireLocalQuantScale;
using stratum::kMaxSectorSizeMeters;
using stratum::kMaxWorldCoordMeters;
using stratum::kMinSectorSizeMeters;
using stratum::local_to_world;
using stratum::make_world_origin_state;
using stratum::sector_to_origin_world;
using stratum::should_rebase_world_origin;
using stratum::validate_world_coord;
using stratum::validate_world_origin_config;
using stratum::validate_world_origin_state;
using stratum::world_to_local;
using stratum::world_to_sector;
} // namespace stratum::core
