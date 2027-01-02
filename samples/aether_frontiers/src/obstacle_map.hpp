#pragma once

// Everything that a person cannot walk through: buildings, walls, tree trunks and rocks, as upright boxes and
// cylinders. Looking up a position only touches the shapes near it, so the whole 4x4 km world fits in one map.

#include "stratum/core/large_world_coords.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace frontiers {

using stratum::WorldCoord3;

class ObstacleMap {
public:
    // The box is turned by yaw around the vertical axis, like an entity with the same rotation.
    size_t add_box(double x, double z, double half_x, double half_z, double yaw, double top) {
        return add(Shape{.x = x, .z = z, .half_x = half_x, .half_z = half_z, .sin = std::sin(yaw),
                         .cos = std::cos(yaw), .top = top, .round = false, .solid = true},
                   std::hypot(half_x, half_z));
    }

    size_t add_cylinder(double x, double z, double radius, double top) {
        return add(Shape{.x = x, .z = z, .half_x = radius, .half_z = radius, .top = top, .round = true, .solid = true},
                   radius);
    }

    void set_solid(size_t index, bool solid) { shapes_[index].solid = solid; }

    [[nodiscard]] size_t size() const noexcept { return shapes_.size(); }

    // Moves a body of the given radius. Returns the target, pushed out of everything that it would stand in.
    [[nodiscard]] WorldCoord3 slide(const WorldCoord3& from, const WorldCoord3& to, double radius) const {
        WorldCoord3 p = to;
        for (int pass = 0; pass < 4; ++pass) {
            if (!push_out(p, radius)) return p;
        }
        // Wedged between several shapes: stay, unless that is no better.
        WorldCoord3 start = from;
        return push_out(start, radius) ? p : from;
    }

    // How much of the way from a to b is free, from 0 to 1. Things lower than the line do not block it.
    [[nodiscard]] double free_fraction(const WorldCoord3& a, const WorldCoord3& b, double radius) const {
        const double length = std::sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) + (b.z - a.z) * (b.z - a.z));
        const int steps = std::max(1, static_cast<int>(std::ceil(length / kLineStep)));
        for (int i = 1; i <= steps; ++i) {
            const double t = static_cast<double>(i) / steps;
            const WorldCoord3 p(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
            if (blocked(p, radius)) return static_cast<double>(i - 1) / steps;
        }
        return 1.0;
    }

private:
    struct Shape {
        double x = 0.0;
        double z = 0.0;
        double half_x = 0.0; // the radius of a cylinder
        double half_z = 0.0;
        double sin = 0.0;
        double cos = 1.0;
        double top = 0.0; // height of the upper side above sea level
        bool round = false;
        bool solid = false;
    };

    static constexpr double kCellSize = 16.0;
    static constexpr double kMargin = 2.0; // largest radius of a body, plus the distance it can be pushed
    static constexpr double kLineStep = 0.25;

    [[nodiscard]] static int32_t cell(double v) noexcept { return static_cast<int32_t>(std::floor(v / kCellSize)); }

    [[nodiscard]] static uint64_t key(int32_t cx, int32_t cz) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 32u) | static_cast<uint32_t>(cz);
    }

    size_t add(const Shape& s, double reach) {
        const size_t index = shapes_.size();
        shapes_.push_back(s);
        reach += kMargin;
        for (int32_t cx = cell(s.x - reach); cx <= cell(s.x + reach); ++cx) {
            for (int32_t cz = cell(s.z - reach); cz <= cell(s.z + reach); ++cz) {
                cells_[key(cx, cz)].push_back(static_cast<uint32_t>(index));
            }
        }
        return index;
    }

    // The shortest way out of a shape, in world axes. Returns false if the body does not touch it.
    [[nodiscard]] static bool way_out(const Shape& s, double x, double z, double radius, double& out_x, double& out_z) {
        const double dx = x - s.x;
        const double dz = z - s.z;
        if (s.round) {
            const double d = std::sqrt(dx * dx + dz * dz);
            const double depth = s.half_x + radius - d;
            if (depth <= kTouch) return false;
            out_x = d > 1e-6 ? dx / d * depth : depth;
            out_z = d > 1e-6 ? dz / d * depth : 0.0;
            return true;
        }
        // Into the axes of the box
        const double lx = dx * s.cos - dz * s.sin;
        const double lz = dx * s.sin + dz * s.cos;
        const double nx = std::clamp(lx, -s.half_x, s.half_x);
        const double nz = std::clamp(lz, -s.half_z, s.half_z);
        double ox = 0.0;
        double oz = 0.0;
        if (nx == lx && nz == lz) { // the centre is inside: leave through the closest side
            const double to_x = s.half_x - std::abs(lx) + radius;
            const double to_z = s.half_z - std::abs(lz) + radius;
            if (to_x < to_z) ox = lx < 0.0 ? -to_x : to_x;
            else oz = lz < 0.0 ? -to_z : to_z;
        } else {
            const double ex = lx - nx;
            const double ez = lz - nz;
            const double d = std::sqrt(ex * ex + ez * ez);
            const double depth = radius - d;
            if (depth <= kTouch) return false;
            ox = ex / d * depth;
            oz = ez / d * depth;
        }
        out_x = ox * s.cos + oz * s.sin;
        out_z = -ox * s.sin + oz * s.cos;
        return true;
    }

    // Returns true if something had to be pushed away from.
    bool push_out(WorldCoord3& p, double radius) const {
        const auto found = cells_.find(key(cell(p.x), cell(p.z)));
        if (found == cells_.end()) return false;
        bool pushed = false;
        for (const uint32_t index : found->second) {
            double ox = 0.0;
            double oz = 0.0;
            if (!shapes_[index].solid || !way_out(shapes_[index], p.x, p.z, radius, ox, oz)) continue;
            p.x += ox;
            p.z += oz;
            pushed = true;
        }
        return pushed;
    }

    [[nodiscard]] bool blocked(const WorldCoord3& p, double radius) const {
        const auto found = cells_.find(key(cell(p.x), cell(p.z)));
        if (found == cells_.end()) return false;
        return std::ranges::any_of(found->second, [&](uint32_t index) {
            const Shape& s = shapes_[index];
            double ox = 0.0;
            double oz = 0.0;
            return s.solid && p.y < s.top + radius && way_out(s, p.x, p.z, radius, ox, oz);
        });
    }

    static constexpr double kTouch = 1e-6; // standing against something is not standing in it

    std::vector<Shape> shapes_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> cells_;
};

} // namespace frontiers
