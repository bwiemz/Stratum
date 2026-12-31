#include "stratum/core/large_world_coords.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace stratum {

double float32_precision_ulp_m(double coord_m) noexcept {
    if (!std::isfinite(coord_m)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double mag = std::abs(coord_m);
    if (mag >= static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<double>::infinity();
    }
    const float f = static_cast<float>(mag);
    const float next_f = std::nextafter(f, std::numeric_limits<float>::infinity());
    return static_cast<double>(next_f) - static_cast<double>(f);
}

double float64_precision_ulp_m(double coord_m) noexcept {
    if (!std::isfinite(coord_m)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double mag = std::abs(coord_m);
    const double next_d = std::nextafter(mag, std::numeric_limits<double>::infinity());
    return next_d - mag;
}

Status validate_world_coord(const WorldCoord3& coord, double max_abs_m) {
    if (!std::isfinite(max_abs_m) || max_abs_m <= 0.0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid max_abs_m world coordinate bound"));
    }
    if (!coord.is_finite()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "WorldCoord3 contains NaN or Inf"));
    }
    if (!coord.is_within_bounds(max_abs_m)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("WorldCoord3 ({:.3f}, {:.3f}, {:.3f}) exceeds +/-{:.1f} m safe limit",
                        coord.x, coord.y, coord.z, max_abs_m)));
    }
    return {};
}

Status validate_world_origin_config(const WorldOriginConfig& cfg) {
    if (!std::isfinite(cfg.sector_size_m) ||
        cfg.sector_size_m < kMinSectorSizeMeters ||
        cfg.sector_size_m > kMaxSectorSizeMeters) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginConfig sector_size_m out of range [16, 65536]"));
    }
    if (!std::isfinite(cfg.max_world_coord_m) ||
        cfg.max_world_coord_m <= 0.0 ||
        cfg.max_world_coord_m > kMaxWorldCoordMeters) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginConfig max_world_coord_m out of range (0, 1e7]"));
    }
    if (!std::isfinite(cfg.rebase_threshold_m) ||
        cfg.rebase_threshold_m <= 0.0 ||
        cfg.rebase_threshold_m > cfg.max_world_coord_m) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginConfig rebase_threshold_m out of valid range"));
    }
    return {};
}

Status validate_world_origin_state(const WorldOriginState& state, double max_abs_m) {
    if (!std::isfinite(max_abs_m) || max_abs_m <= 0.0 || max_abs_m > kMaxWorldCoordMeters) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid world coordinate bound"));
    }
    if (auto st = validate_world_coord(state.origin_world_m, max_abs_m); !st) {
        return st;
    }
    if (!std::isfinite(state.sector_size_m) ||
        state.sector_size_m < kMinSectorSizeMeters ||
        state.sector_size_m > kMaxSectorSizeMeters) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginState sector_size_m out of valid range [16, 65536]"));
    }
    if (!std::isfinite(state.rebase_threshold_m) ||
        state.rebase_threshold_m <= 0.0 ||
        state.rebase_threshold_m > max_abs_m) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginState rebase_threshold_m out of valid range"));
    }
    if (!state.rebase_delta_world_m.is_finite() ||
        !state.rebase_delta_world_m.is_within_bounds(max_abs_m * 100.0)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginState rebase_delta_world_m contains non-finite or out-of-bounds value"));
    }
    if (!state.last_rebase_delta_world_m.is_finite() ||
        !state.last_rebase_delta_world_m.is_within_bounds(max_abs_m * 2.0)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginState last_rebase_delta_world_m contains non-finite or out-of-bounds value"));
    }
    const int64_t max_sector = static_cast<int64_t>(std::ceil(max_abs_m / state.sector_size_m)) + 2;
    if (state.sector_x < -max_sector || state.sector_x > max_sector ||
        state.sector_y < -max_sector || state.sector_y > max_sector ||
        state.sector_z < -max_sector || state.sector_z > max_sector) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "WorldOriginState sector coordinate exceeds safe bounds"));
    }
    return {};
}

WorldOriginState make_world_origin_state(const WorldOriginConfig& cfg) noexcept {
    WorldOriginState s{};
    s.sector_size_m = (std::isfinite(cfg.sector_size_m) &&
                       cfg.sector_size_m >= kMinSectorSizeMeters &&
                       cfg.sector_size_m <= kMaxSectorSizeMeters)
        ? cfg.sector_size_m
        : kDefaultSectorSizeMeters;
    s.rebase_threshold_m = (std::isfinite(cfg.rebase_threshold_m) &&
                            cfg.rebase_threshold_m > 0.0 &&
                            cfg.rebase_threshold_m <= kMaxWorldCoordMeters)
        ? cfg.rebase_threshold_m
        : kDefaultRebaseThresholdMeters;
    s.rebase_y = cfg.rebase_y;
    s.auto_rebase_enabled = cfg.auto_rebase_enabled;
    return s;
}

SectorCoord3 world_to_sector(const WorldCoord3& world_pos, double sector_size_m) noexcept {
    const double sz = (std::isfinite(sector_size_m) && sector_size_m > 0.0)
        ? sector_size_m
        : kDefaultSectorSizeMeters;
    auto axis_sector = [sz](double v) noexcept -> int64_t {
        if (!std::isfinite(v)) return 0;
        const double clamped = std::clamp(v, -kMaxWorldCoordMeters, kMaxWorldCoordMeters);
        return static_cast<int64_t>(std::llround(std::floor(clamped / sz + 0.5)));
    };
    return SectorCoord3{
        axis_sector(world_pos.x),
        axis_sector(world_pos.y),
        axis_sector(world_pos.z)
    };
}

WorldCoord3 sector_to_origin_world(const SectorCoord3& sector, double sector_size_m) noexcept {
    const double sz = (std::isfinite(sector_size_m) && sector_size_m > 0.0)
        ? sector_size_m
        : kDefaultSectorSizeMeters;
    return WorldCoord3{
        static_cast<double>(sector.x) * sz,
        static_cast<double>(sector.y) * sz,
        static_cast<double>(sector.z) * sz
    };
}

bool should_rebase_world_origin(const WorldOriginState& state,
                                Vec3 focus_local,
                                WorldCoord3& out_new_origin_world_m,
                                double max_abs_m) noexcept {
    if (!state.auto_rebase_enabled) {
        return false;
    }
    if (!std::isfinite(focus_local.x) || !std::isfinite(focus_local.y) || !std::isfinite(focus_local.z)) {
        return false;
    }
    const double thresh = (std::isfinite(state.rebase_threshold_m) && state.rebase_threshold_m > 0.0)
        ? state.rebase_threshold_m
        : kDefaultRebaseThresholdMeters;
    const double sz = (std::isfinite(state.sector_size_m) && state.sector_size_m >= kMinSectorSizeMeters)
        ? state.sector_size_m
        : kDefaultSectorSizeMeters;

    const double ax = std::abs(static_cast<double>(focus_local.x));
    const double ay = state.rebase_y ? std::abs(static_cast<double>(focus_local.y)) : 0.0;
    const double az = std::abs(static_cast<double>(focus_local.z));
    if (ax < thresh && ay < thresh && az < thresh) {
        return false;
    }

    const WorldCoord3 focus_world = local_to_world(focus_local, state.origin_world_m);
    if (!focus_world.is_within_bounds(max_abs_m)) {
        return false;
    }

    SectorCoord3 target_sec = world_to_sector(focus_world, sz);
    if (!state.rebase_y) {
        target_sec.y = state.sector_y;
    }
    WorldCoord3 target_origin = sector_to_origin_world(target_sec, sz);
    if (!state.rebase_y) {
        target_origin.y = state.origin_world_m.y;
    }
    if (!target_origin.is_within_bounds(max_abs_m)) {
        return false;
    }
    if (target_origin == state.origin_world_m) {
        return false;
    }
    out_new_origin_world_m = target_origin;
    return true;
}

Vec3 world_to_local(const WorldCoord3& world_pos, const WorldCoord3& origin_world_m) noexcept {
    return Vec3(
        static_cast<float>(world_pos.x - origin_world_m.x),
        static_cast<float>(world_pos.y - origin_world_m.y),
        static_cast<float>(world_pos.z - origin_world_m.z)
    );
}

Vec3 world_to_local(const WorldCoord3& world_pos, const WorldOriginState& origin) noexcept {
    return world_to_local(world_pos, origin.origin_world_m);
}

WorldCoord3 local_to_world(Vec3 local_pos, const WorldCoord3& origin_world_m) noexcept {
    return WorldCoord3{
        origin_world_m.x + static_cast<double>(local_pos.x),
        origin_world_m.y + static_cast<double>(local_pos.y),
        origin_world_m.z + static_cast<double>(local_pos.z)
    };
}

WorldCoord3 local_to_world(Vec3 local_pos, const WorldOriginState& origin) noexcept {
    return local_to_world(local_pos, origin.origin_world_m);
}

Mat4 camera_relative_world_matrix(const WorldCoord3& entity_world,
                                  Quat rotation,
                                  Vec3 scale,
                                  const WorldCoord3& cam_world) noexcept {
    // Subtract double-precision world coordinates BEFORE narrowing to float32!
    const Vec3 rel_pos(
        static_cast<float>(entity_world.x - cam_world.x),
        static_cast<float>(entity_world.y - cam_world.y),
        static_cast<float>(entity_world.z - cam_world.z)
    );
    return Mat4::trs(rel_pos, rotation, scale);
}

Mat4 camera_relative_view_matrix(Vec3 cam_fwd, Vec3 cam_up) noexcept {
    return Mat4::look_at(Vec3::zero(), cam_fwd, cam_up);
}

Mat4 camera_relative_light_view_matrix(const WorldCoord3& shadow_focus_world,
                                       const WorldCoord3& cam_world,
                                       Vec3 sun_dir,
                                       float pullback_m,
                                       Vec3 light_up) noexcept {
    const Vec3 rel_focus(
        static_cast<float>(shadow_focus_world.x - cam_world.x),
        static_cast<float>(shadow_focus_world.y - cam_world.y),
        static_cast<float>(shadow_focus_world.z - cam_world.z)
    );
    return Mat4::look_at(rel_focus - sun_dir * pullback_m, rel_focus, light_up);
}

Status encode_sector_quantized_coord(const WorldCoord3& world_pos,
                                     SectorQuantizedCoord& out,
                                     double sector_size_m,
                                     double max_abs_m) noexcept {
    if (!std::isfinite(sector_size_m) ||
        sector_size_m < kMinSectorSizeMeters ||
        sector_size_m > kMaxSectorSizeMeters) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid sector_size_m for LWC quantization"));
    }
    if (!world_pos.is_within_bounds(max_abs_m)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "WorldCoord3 out of bounds or non-finite"));
    }

    const uint64_t max_q = static_cast<uint64_t>(std::llround(sector_size_m * kLwcWireLocalQuantScale));
    auto encode_axis = [&](double v, int32_t& out_sec, uint32_t& out_q) noexcept {
        int64_t sec = static_cast<int64_t>(std::floor(v / sector_size_m));
        double local = v - static_cast<double>(sec) * sector_size_m;
        if (local < 0.0) {
            local += sector_size_m;
            --sec;
        }
        int64_t q = static_cast<int64_t>(std::llround(local * kLwcWireLocalQuantScale));
        if (q >= static_cast<int64_t>(max_q)) {
            q -= static_cast<int64_t>(max_q);
            ++sec;
        }
        if (q < 0) {
            q = 0;
        }
        out_sec = static_cast<int32_t>(sec);
        out_q = static_cast<uint32_t>(q);
    };

    encode_axis(world_pos.x, out.sector_x, out.local_q_x);
    encode_axis(world_pos.y, out.sector_y, out.local_q_y);
    encode_axis(world_pos.z, out.sector_z, out.local_q_z);
    return {};
}

Status decode_sector_quantized_coord(const SectorQuantizedCoord& q,
                                     WorldCoord3& out_world_pos,
                                     double sector_size_m,
                                     double max_abs_m) noexcept {
    if (!std::isfinite(sector_size_m) ||
        sector_size_m < kMinSectorSizeMeters ||
        sector_size_m > kMaxSectorSizeMeters) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid sector_size_m for LWC decoding"));
    }
    const uint64_t max_q = static_cast<uint64_t>(std::llround(sector_size_m * kLwcWireLocalQuantScale));
    if (static_cast<uint64_t>(q.local_q_x) >= max_q ||
        static_cast<uint64_t>(q.local_q_y) >= max_q ||
        static_cast<uint64_t>(q.local_q_z) >= max_q) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Quantized LWC local coordinate out of sector range"));
    }
    const int64_t max_sector = static_cast<int64_t>(std::ceil(max_abs_m / sector_size_m)) + 2;
    if (static_cast<int64_t>(q.sector_x) < -max_sector || static_cast<int64_t>(q.sector_x) > max_sector ||
        static_cast<int64_t>(q.sector_y) < -max_sector || static_cast<int64_t>(q.sector_y) > max_sector ||
        static_cast<int64_t>(q.sector_z) < -max_sector || static_cast<int64_t>(q.sector_z) > max_sector) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Quantized LWC sector coordinate out of bounds"));
    }

    const WorldCoord3 decoded{
        static_cast<double>(q.sector_x) * sector_size_m + static_cast<double>(q.local_q_x) / kLwcWireLocalQuantScale,
        static_cast<double>(q.sector_y) * sector_size_m + static_cast<double>(q.local_q_y) / kLwcWireLocalQuantScale,
        static_cast<double>(q.sector_z) * sector_size_m + static_cast<double>(q.local_q_z) / kLwcWireLocalQuantScale
    };
    if (!decoded.is_within_bounds(max_abs_m)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Decoded LWC WorldCoord3 exceeds safe limit"));
    }
    out_world_pos = decoded;
    return {};
}

} // namespace stratum
