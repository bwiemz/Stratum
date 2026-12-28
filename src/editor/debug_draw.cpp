#include "stratum/editor/debug_draw.hpp"

#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>

namespace stratum::editor {

namespace {

[[nodiscard]] inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_finite_quat(Quat q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

[[nodiscard]] inline Vec3 safe_normalize_or(Vec3 v, Vec3 fallback) noexcept {
    const float len_sq = length_sq(v);
    if (!std::isfinite(len_sq) || len_sq <= 1e-10f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(len_sq));
}

void build_ortho_basis(Vec3 axis, Vec3& out_u, Vec3& out_v) noexcept {
    const Vec3 n = safe_normalize_or(axis, Vec3::unit_y());
    const Vec3 ref = (std::abs(dot(n, Vec3::unit_y())) > 0.95f) ? Vec3::unit_x() : Vec3::unit_y();
    out_u = safe_normalize_or(cross(n, ref), Vec3::unit_x());
    out_v = cross(n, out_u);
}

[[nodiscard]] Vec3 extract_world_pos(const ecs::TransformComponent& tf) noexcept {
    const Vec3 wm_pos(tf.world_matrix.cols[3].x, tf.world_matrix.cols[3].y, tf.world_matrix.cols[3].z);
    const Vec3 local_pos(tf.position);
    if (is_finite_vec3(wm_pos) &&
        (length_sq(wm_pos) > 1e-12f || length_sq(local_pos) <= 1e-12f)) {
        return wm_pos;
    }
    return local_pos;
}

[[nodiscard]] Quat extract_world_rot(const ecs::TransformComponent& tf) noexcept {
    if (!is_finite_quat(tf.rotation)) {
        return Quat::identity();
    }
    const float l2 = tf.rotation.x * tf.rotation.x + tf.rotation.y * tf.rotation.y +
                     tf.rotation.z * tf.rotation.z + tf.rotation.w * tf.rotation.w;
    if (l2 <= 1e-10f) {
        return Quat::identity();
    }
    return normalize(tf.rotation);
}

void add_circle_in_plane(DebugDrawBatch& batch,
                         Vec3 center,
                         Vec3 u,
                         Vec3 v,
                         float radius,
                         uint32_t segments,
                         uint32_t color,
                         bool xray) {
    if (!is_finite_vec3(center) || !std::isfinite(radius) || radius <= 1e-5f) {
        return;
    }
    const uint32_t segs = std::clamp(segments, 6u, 64u);
    const float step = kTwoPi / static_cast<float>(segs);
    Vec3 prev = center + u * radius;
    for (uint32_t i = 1u; i <= segs; ++i) {
        const float a = static_cast<float>(i) * step;
        const Vec3 next = center + (u * std::cos(a) + v * std::sin(a)) * radius;
        batch.add_line(prev, next, color, xray);
        prev = next;
    }
}

void add_arc_in_plane(DebugDrawBatch& batch,
                      Vec3 center,
                      Vec3 u,
                      Vec3 v,
                      float radius,
                      float start_angle,
                      float end_angle,
                      uint32_t segments,
                      uint32_t color,
                      bool xray) {
    if (!is_finite_vec3(center) || !std::isfinite(radius) || radius <= 1e-5f) {
        return;
    }
    const uint32_t segs = std::clamp(segments, 4u, 32u);
    const float span = end_angle - start_angle;
    Vec3 prev = center + (u * std::cos(start_angle) + v * std::sin(start_angle)) * radius;
    for (uint32_t i = 1u; i <= segs; ++i) {
        const float a = start_angle + span * (static_cast<float>(i) / static_cast<float>(segs));
        const Vec3 next = center + (u * std::cos(a) + v * std::sin(a)) * radius;
        batch.add_line(prev, next, color, xray);
        prev = next;
    }
}

void add_cross_marker(DebugDrawBatch& batch, Vec3 center, float half_len, uint32_t color, bool xray) {
    batch.add_line(center - Vec3(half_len, 0.0f, 0.0f), center + Vec3(half_len, 0.0f, 0.0f), color, xray);
    batch.add_line(center - Vec3(0.0f, half_len, 0.0f), center + Vec3(0.0f, half_len, 0.0f), color, xray);
    batch.add_line(center - Vec3(0.0f, 0.0f, half_len), center + Vec3(0.0f, 0.0f, half_len), color, xray);
}

void add_diamond_marker(DebugDrawBatch& batch, Vec3 center, float r, uint32_t color, bool xray) {
    const Vec3 px = center + Vec3(r, 0.0f, 0.0f);
    const Vec3 nx = center - Vec3(r, 0.0f, 0.0f);
    const Vec3 py = center + Vec3(0.0f, r, 0.0f);
    const Vec3 ny = center - Vec3(0.0f, r, 0.0f);
    const Vec3 pz = center + Vec3(0.0f, 0.0f, r);
    const Vec3 nz = center - Vec3(0.0f, 0.0f, r);

    // Equator + top/bottom octahedron ribs
    batch.add_line(px, pz, color, xray);
    batch.add_line(pz, nx, color, xray);
    batch.add_line(nx, nz, color, xray);
    batch.add_line(nz, px, color, xray);
    batch.add_line(py, px, color, xray);
    batch.add_line(py, nx, color, xray);
    batch.add_line(py, pz, color, xray);
    batch.add_line(py, nz, color, xray);
    batch.add_line(ny, px, color, xray);
    batch.add_line(ny, nx, color, xray);
    batch.add_line(ny, pz, color, xray);
    batch.add_line(ny, nz, color, xray);
}

} // namespace

std::optional<DebugOverlayFlags> parse_debug_overlay_flag(std::string_view sv) {
    std::string lower;
    lower.reserve(sv.size());
    for (char c : sv) {
        if (c == '-' || c == ' ') {
            lower.push_back('_');
        } else {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (lower == "physics" || lower == "colliders" || lower == "physics_colliders") {
        return DebugOverlayFlags::PhysicsColliders;
    }
    if (lower == "nav" || lower == "navmesh" || lower == "crowd" || lower == "nav_and_crowd" || lower == "navmesh_and_crowd") {
        return DebugOverlayFlags::NavMeshAndCrowd;
    }
    if (lower == "ai" || lower == "perception" || lower == "ai_perception") {
        return DebugOverlayFlags::AiPerception;
    }
    if (lower == "lights" || lower == "light_bounds" || lower == "light") {
        return DebugOverlayFlags::LightBounds;
    }
    if (lower == "ddgi" || lower == "probes" || lower == "ddgi_probes") {
        return DebugOverlayFlags::DdgiProbes;
    }
    if (lower == "cells" || lower == "partition" || lower == "world_partition" || lower == "world_partition_cells") {
        return DebugOverlayFlags::WorldPartitionCells;
    }
    if (lower == "all") {
        return DebugOverlayFlags::All;
    }
    if (lower == "none") {
        return DebugOverlayFlags::None;
    }
    return std::nullopt;
}

std::string_view debug_overlay_flag_name(DebugOverlayFlags bit) noexcept {
    switch (bit) {
        case DebugOverlayFlags::PhysicsColliders:    return "physics";
        case DebugOverlayFlags::NavMeshAndCrowd:     return "nav";
        case DebugOverlayFlags::AiPerception:        return "ai";
        case DebugOverlayFlags::LightBounds:         return "lights";
        case DebugOverlayFlags::DdgiProbes:          return "ddgi";
        case DebugOverlayFlags::WorldPartitionCells: return "cells";
        case DebugOverlayFlags::All:                 return "all";
        case DebugOverlayFlags::None:                break;
    }
    return "none";
}

void DebugDrawBatch::clear() noexcept {
    depth_verts_.clear();
    xray_verts_.clear();
    stats_ = DebugDrawStats{};
}

void DebugDrawBatch::release_memory() noexcept {
    clear();
    depth_verts_.shrink_to_fit();
    xray_verts_.shrink_to_fit();
}

void DebugDrawBatch::reserve(size_t depth_lines, size_t xray_lines) {
    depth_verts_.reserve(depth_lines * 2u);
    xray_verts_.reserve(xray_lines * 2u);
}

DebugDrawStats DebugDrawBatch::stats() const noexcept {
    DebugDrawStats out = stats_;
    out.depth_lines = depth_verts_.size() / 2u;
    out.xray_lines = xray_verts_.size() / 2u;
    out.total_vertices = depth_verts_.size() + xray_verts_.size();
    return out;
}

void DebugDrawBatch::add_line(Vec3 a, Vec3 b, uint32_t color, bool xray) {
    if (!is_finite_vec3(a) || !is_finite_vec3(b)) {
        return;
    }
    auto& dst = xray ? xray_verts_ : depth_verts_;
    dst.push_back(DebugLineVertex{a.x, a.y, a.z, color});
    dst.push_back(DebugLineVertex{b.x, b.y, b.z, color});
}

void DebugDrawBatch::add_aabb(Vec3 min_p, Vec3 max_p, uint32_t color, bool xray) {
    if (!is_finite_vec3(min_p) || !is_finite_vec3(max_p)) {
        return;
    }
    const Vec3 lo(std::min(min_p.x, max_p.x), std::min(min_p.y, max_p.y), std::min(min_p.z, max_p.z));
    const Vec3 hi(std::max(min_p.x, max_p.x), std::max(min_p.y, max_p.y), std::max(min_p.z, max_p.z));

    const Vec3 c000(lo.x, lo.y, lo.z);
    const Vec3 c100(hi.x, lo.y, lo.z);
    const Vec3 c110(hi.x, hi.y, lo.z);
    const Vec3 c010(lo.x, hi.y, lo.z);
    const Vec3 c001(lo.x, lo.y, hi.z);
    const Vec3 c101(hi.x, lo.y, hi.z);
    const Vec3 c111(hi.x, hi.y, hi.z);
    const Vec3 c011(lo.x, hi.y, hi.z);

    // Bottom face
    add_line(c000, c100, color, xray);
    add_line(c100, c101, color, xray);
    add_line(c101, c001, color, xray);
    add_line(c001, c000, color, xray);
    // Top face
    add_line(c010, c110, color, xray);
    add_line(c110, c111, color, xray);
    add_line(c111, c011, color, xray);
    add_line(c011, c010, color, xray);
    // Vertical edges
    add_line(c000, c010, color, xray);
    add_line(c100, c110, color, xray);
    add_line(c101, c111, color, xray);
    add_line(c001, c011, color, xray);
}

void DebugDrawBatch::add_obb(Vec3 center, Vec3 half_extents, Quat rotation, uint32_t color, bool xray) {
    if (!is_finite_vec3(center) || !is_finite_vec3(half_extents) || !is_finite_quat(rotation)) {
        return;
    }
    const Quat q = normalize(rotation);
    const Vec3 ax = q.rotate(Vec3::unit_x()) * std::abs(half_extents.x);
    const Vec3 ay = q.rotate(Vec3::unit_y()) * std::abs(half_extents.y);
    const Vec3 az = q.rotate(Vec3::unit_z()) * std::abs(half_extents.z);

    const Vec3 c000 = center - ax - ay - az;
    const Vec3 c100 = center + ax - ay - az;
    const Vec3 c110 = center + ax + ay - az;
    const Vec3 c010 = center - ax + ay - az;
    const Vec3 c001 = center - ax - ay + az;
    const Vec3 c101 = center + ax - ay + az;
    const Vec3 c111 = center + ax + ay + az;
    const Vec3 c011 = center - ax + ay + az;

    add_line(c000, c100, color, xray);
    add_line(c100, c101, color, xray);
    add_line(c101, c001, color, xray);
    add_line(c001, c000, color, xray);

    add_line(c010, c110, color, xray);
    add_line(c110, c111, color, xray);
    add_line(c111, c011, color, xray);
    add_line(c011, c010, color, xray);

    add_line(c000, c010, color, xray);
    add_line(c100, c110, color, xray);
    add_line(c101, c111, color, xray);
    add_line(c001, c011, color, xray);
}

void DebugDrawBatch::add_sphere(Vec3 center, float radius, uint32_t color, uint32_t segments, bool xray) {
    if (!is_finite_vec3(center) || !std::isfinite(radius) || radius <= 1e-5f) {
        return;
    }
    add_circle_in_plane(*this, center, Vec3::unit_x(), Vec3::unit_y(), radius, segments, color, xray);
    add_circle_in_plane(*this, center, Vec3::unit_x(), Vec3::unit_z(), radius, segments, color, xray);
    add_circle_in_plane(*this, center, Vec3::unit_y(), Vec3::unit_z(), radius, segments, color, xray);
}

void DebugDrawBatch::add_capsule(Vec3 center,
                                 float radius,
                                 float half_height,
                                 Quat rotation,
                                 uint32_t color,
                                 uint32_t segments,
                                 bool xray) {
    if (!is_finite_vec3(center) || !std::isfinite(radius) || !std::isfinite(half_height) ||
        radius <= 1e-5f || !is_finite_quat(rotation)) {
        return;
    }
    const float hh = std::max(0.0f, half_height);
    const Quat q = normalize(rotation);
    const Vec3 ax = q.rotate(Vec3::unit_x());
    const Vec3 ay = q.rotate(Vec3::unit_y());
    const Vec3 az = q.rotate(Vec3::unit_z());

    const Vec3 top = center + ay * hh;
    const Vec3 bot = center - ay * hh;

    // Top and bottom cylinder equator rings
    add_circle_in_plane(*this, top, ax, az, radius, segments, color, xray);
    add_circle_in_plane(*this, bot, ax, az, radius, segments, color, xray);

    // 4 vertical cylinder side struts
    add_line(top + ax * radius, bot + ax * radius, color, xray);
    add_line(top - ax * radius, bot - ax * radius, color, xray);
    add_line(top + az * radius, bot + az * radius, color, xray);
    add_line(top - az * radius, bot - az * radius, color, xray);

    // Top and bottom hemisphere meridian arcs in XY and ZY planes
    const uint32_t arc_segs = std::max(4u, segments / 2u);
    add_arc_in_plane(*this, top, ax, ay, radius, 0.0f, kPi, arc_segs, color, xray);
    add_arc_in_plane(*this, top, az, ay, radius, 0.0f, kPi, arc_segs, color, xray);
    add_arc_in_plane(*this, bot, ax, -ay, radius, 0.0f, kPi, arc_segs, color, xray);
    add_arc_in_plane(*this, bot, az, -ay, radius, 0.0f, kPi, arc_segs, color, xray);
}

void DebugDrawBatch::add_cone(Vec3 apex,
                              Vec3 direction,
                              float range,
                              float half_angle_rad,
                              uint32_t color,
                              uint32_t segments,
                              bool xray) {
    if (!is_finite_vec3(apex) || !is_finite_vec3(direction) ||
        !std::isfinite(range) || range <= 1e-4f ||
        !std::isfinite(half_angle_rad) || half_angle_rad <= 1e-4f) {
        return;
    }
    const float clamped_half = std::clamp(half_angle_rad, 1e-3f, 1.48f); // < 85 deg
    const Vec3 dir = safe_normalize_or(direction, Vec3(0.0f, 0.0f, 1.0f));
    Vec3 u, v;
    build_ortho_basis(dir, u, v);

    const float base_r = range * std::tan(clamped_half);
    const Vec3 base_center = apex + dir * range;

    add_circle_in_plane(*this, base_center, u, v, base_r, segments, color, xray);

    const uint32_t ribs = 8u;
    for (uint32_t i = 0u; i < ribs; ++i) {
        const float a = (static_cast<float>(i) / static_cast<float>(ribs)) * kTwoPi;
        const Vec3 rim = base_center + (u * std::cos(a) + v * std::sin(a)) * base_r;
        add_line(apex, rim, color, xray);
    }
}

void DebugDrawBatch::add_frustum(const Mat4& inv_view_proj, uint32_t color, bool xray) {
    // Vulkan NDC corners: x in [-1, 1], y in [-1, 1], z in [0, 1]
    static constexpr Vec4 kNdcCorners[8] = {
        {-1.0f, -1.0f, 0.0f, 1.0f}, // 0: near BL
        { 1.0f, -1.0f, 0.0f, 1.0f}, // 1: near BR
        { 1.0f,  1.0f, 0.0f, 1.0f}, // 2: near TR
        {-1.0f,  1.0f, 0.0f, 1.0f}, // 3: near TL
        {-1.0f, -1.0f, 1.0f, 1.0f}, // 4: far BL
        { 1.0f, -1.0f, 1.0f, 1.0f}, // 5: far BR
        { 1.0f,  1.0f, 1.0f, 1.0f}, // 6: far TR
        {-1.0f,  1.0f, 1.0f, 1.0f}, // 7: far TL
    };

    std::array<Vec3, 8> corners{};
    for (size_t i = 0u; i < 8u; ++i) {
        const Vec4 p = inv_view_proj * kNdcCorners[i];
        if (!std::isfinite(p.w) || std::abs(p.w) < 1e-6f) {
            return;
        }
        const Vec3 w(p.x / p.w, p.y / p.w, p.z / p.w);
        if (!is_finite_vec3(w)) {
            return;
        }
        corners[i] = w;
    }

    // Near plane
    add_line(corners[0], corners[1], color, xray);
    add_line(corners[1], corners[2], color, xray);
    add_line(corners[2], corners[3], color, xray);
    add_line(corners[3], corners[0], color, xray);
    // Far plane
    add_line(corners[4], corners[5], color, xray);
    add_line(corners[5], corners[6], color, xray);
    add_line(corners[6], corners[7], color, xray);
    add_line(corners[7], corners[4], color, xray);
    // Connecting edges
    add_line(corners[0], corners[4], color, xray);
    add_line(corners[1], corners[5], color, xray);
    add_line(corners[2], corners[6], color, xray);
    add_line(corners[3], corners[7], color, xray);
}

void DebugDrawBatch::add_arrow(Vec3 from, Vec3 to, uint32_t color, float head_scale, bool xray) {
    if (!is_finite_vec3(from) || !is_finite_vec3(to)) {
        return;
    }
    const Vec3 delta = to - from;
    const float len = length(delta);
    if (!std::isfinite(len) || len <= 1e-5f) {
        return;
    }
    add_line(from, to, color, xray);

    const Vec3 dir = delta * (1.0f / len);
    Vec3 u, v;
    build_ortho_basis(dir, u, v);
    const float hs = std::clamp(head_scale, 0.05f, 0.45f) * len;
    const Vec3 base = to - dir * hs;
    const float r = hs * 0.45f;
    add_line(to, base + u * r, color, xray);
    add_line(to, base - u * r, color, xray);
    add_line(to, base + v * r, color, xray);
    add_line(to, base - v * r, color, xray);
}

void DebugDrawBatch::add_grid(Vec3 center,
                              float half_extent,
                              float step,
                              uint32_t color,
                              uint32_t axis_color,
                              bool xray) {
    if (!is_finite_vec3(center) || !std::isfinite(half_extent) || !std::isfinite(step) ||
        half_extent <= 0.0f || step <= 1e-4f) {
        return;
    }
    const int32_t count = std::min<int32_t>(128, static_cast<int32_t>(std::floor(half_extent / step)));
    const float ext = static_cast<float>(count) * step;
    const uint32_t ax_col = (axis_color != 0u) ? axis_color : color;
    for (int32_t i = -count; i <= count; ++i) {
        const float o = static_cast<float>(i) * step;
        const uint32_t c = (i == 0) ? ax_col : color;
        add_line(center + Vec3(o, 0.0f, -ext), center + Vec3(o, 0.0f, ext), c, xray);
        add_line(center + Vec3(-ext, 0.0f, o), center + Vec3(ext, 0.0f, o), c, xray);
    }
}

void DebugDrawBatch::append_physics_colliders(const ecs::World* world,
                                              const physics::PhysicsWorld* physics,
                                              bool include_aabbs,
                                              bool include_contacts) {
    const uint32_t col_static    = pack_debug_rgba(64, 210, 220, 220);
    const uint32_t col_dynamic   = pack_debug_rgba(78, 245, 115, 240);
    const uint32_t col_sleeping  = pack_debug_rgba(120, 155, 190, 190);
    const uint32_t col_kinematic = pack_debug_rgba(95, 175, 255, 235);
    const uint32_t col_trigger   = pack_debug_rgba(255, 190, 55, 235);
    const uint32_t col_aabb      = pack_debug_rgba(245, 245, 140, 110);
    const uint32_t col_contact   = pack_debug_rgba(255, 65, 185, 255);
    const uint32_t col_cc        = pack_debug_rgba(145, 255, 85, 245);

    bool drew_any_physics_body = false;
    if (physics != nullptr) {
        std::vector<physics::PhysicsWorld::BodyDebugInfo> bodies;
        physics->collect_debug_bodies(bodies);
        for (const auto& b : bodies) {
            drew_any_physics_body = true;
            uint32_t col = col_dynamic;
            if (b.is_trigger) {
                col = col_trigger;
            } else if (b.type == ecs::BodyType::Static) {
                col = col_static;
            } else if (b.type == ecs::BodyType::Kinematic) {
                col = col_kinematic;
            } else if (b.sleeping) {
                col = col_sleeping;
            }

            const physics::ColliderShape shape = physics->body_collider(b.handle);
            switch (shape.type) {
                case ecs::ShapeType::Box:
                    add_obb(b.position, shape.half_extents, b.rotation, col, false);
                    break;
                case ecs::ShapeType::Sphere:
                    add_sphere(b.position, shape.radius, col, 16u, false);
                    break;
                case ecs::ShapeType::Capsule:
                    add_capsule(b.position, shape.radius, shape.half_height, b.rotation, col, 14u, false);
                    break;
                case ecs::ShapeType::Plane: {
                    const Vec3 n = safe_normalize_or(shape.plane_normal, Vec3::unit_y());
                    const Vec3 center = n * shape.plane_offset;
                    add_grid(center, 10.0f, 2.0f, col, pack_debug_rgba(110, 240, 250, 230), false);
                    add_arrow(center, center + n * 1.5f, col, 0.25f, false);
                    break;
                }
                case ecs::ShapeType::Heightfield:
                    add_aabb(b.aabb_min, b.aabb_max, col, false);
                    break;
            }
            if (include_aabbs && shape.type != ecs::ShapeType::Plane && shape.type != ecs::ShapeType::Heightfield) {
                add_aabb(b.aabb_min, b.aabb_max, col_aabb, false);
            }
            ++stats_.physics_primitives;
        }

        if (include_contacts) {
            for (const physics::ContactEvent& ev : physics->last_step_events()) {
                if (ev.type == physics::ContactEventType::Exit) {
                    continue;
                }
                const uint32_t cc = ev.is_trigger ? col_trigger : col_contact;
                add_cross_marker(*this, ev.point, 0.14f, cc, true);
                const Vec3 n = safe_normalize_or(ev.normal, Vec3::unit_y());
                add_arrow(ev.point, ev.point + n * 0.65f, cc, 0.28f, true);
                ++stats_.physics_primitives;
            }
        }
    }

    if (world != nullptr) {
        // CharacterController capsules (may not own a PhysicsWorld rigid body)
        world->each<ecs::TransformComponent, ecs::CharacterControllerComponent>(
            [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::CharacterControllerComponent& cc) {
                const Vec3 pos = extract_world_pos(tf);
                const Quat rot = extract_world_rot(tf);
                add_capsule(pos, cc.radius, cc.half_height, rot, col_cc, 14u, false);
                if (cc.grounded) {
                    const Vec3 gn = safe_normalize_or(Vec3(cc.ground_normal), Vec3::unit_y());
                    add_arrow(pos - Vec3(0.0f, cc.half_height + cc.radius, 0.0f),
                              pos - Vec3(0.0f, cc.half_height + cc.radius, 0.0f) + gn * 0.55f,
                              col_cc, 0.28f, true);
                }
                ++stats_.physics_primitives;
            });

        // Fallback when PhysicsWorld is null or empty (e.g., pure ECS edit inspection)
        if (!drew_any_physics_body) {
            world->each<ecs::TransformComponent, ecs::ColliderDescComponent>(
                [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::ColliderDescComponent& cd) {
                    const Vec3 pos = extract_world_pos(tf);
                    const Quat rot = extract_world_rot(tf);
                    uint32_t col = col_static;
                    if (cd.is_trigger) {
                        col = col_trigger;
                    } else if (const auto* rb = world->get<ecs::RigidBodyDescComponent>(e)) {
                        if (rb->type == ecs::BodyType::Dynamic) col = col_dynamic;
                        else if (rb->type == ecs::BodyType::Kinematic) col = col_kinematic;
                    }
                    switch (cd.shape) {
                        case ecs::ShapeType::Box:
                            add_obb(pos, Vec3(cd.half_extents), rot, col, false);
                            break;
                        case ecs::ShapeType::Sphere:
                            add_sphere(pos, cd.radius, col, 16u, false);
                            break;
                        case ecs::ShapeType::Capsule:
                            add_capsule(pos, cd.radius, cd.half_height, rot, col, 14u, false);
                            break;
                        case ecs::ShapeType::Plane: {
                            const Vec3 n = safe_normalize_or(Vec3(cd.plane_normal), Vec3::unit_y());
                            const Vec3 c = n * cd.plane_offset;
                            add_grid(c, 10.0f, 2.0f, col, col, false);
                            break;
                        }
                        case ecs::ShapeType::Heightfield:
                            add_aabb(pos - Vec3(1.0f), pos + Vec3(1.0f), col, false);
                            break;
                    }
                    ++stats_.physics_primitives;
                });
        }
    }
}

void DebugDrawBatch::append_nav_and_crowd(const nav::NavMesh* navmesh,
                                          const nav::CrowdManager* crowd,
                                          const ecs::World* world) {
    const uint32_t col_poly    = pack_debug_rgba(48, 220, 255, 220);
    const uint32_t col_portal  = pack_debug_rgba(70, 245, 175, 195);
    const uint32_t col_link    = pack_debug_rgba(255, 195, 50, 250);
    const uint32_t col_link_off = pack_debug_rgba(140, 140, 150, 165);
    const uint32_t col_agent   = pack_debug_rgba(255, 235, 85, 245);
    const uint32_t col_vel     = pack_debug_rgba(80, 255, 130, 255);
    const uint32_t col_path    = pack_debug_rgba(255, 145, 55, 245);
    const uint32_t col_obst    = pack_debug_rgba(245, 85, 95, 225);

    const Vec3 lift(0.0f, 0.05f, 0.0f);

    if (navmesh != nullptr && navmesh->is_built()) {
        for (const nav::NavTile& tile : navmesh->tiles()) {
            for (const nav::NavPoly& poly : tile.polys) {
                for (uint32_t i = 0u; i < 4u; ++i) {
                    add_line(poly.verts[i] + lift, poly.verts[(i + 1u) & 3u] + lift, col_poly, false);
                }
                for (const nav::NavPortalEdge& pe : poly.portals) {
                    add_line(pe.left + lift * 1.4f, pe.right + lift * 1.4f, col_portal, false);
                }
                ++stats_.nav_primitives;
            }
        }
        for (const nav::OffMeshLink& link : navmesh->off_mesh_links()) {
            const uint32_t lc = link.enabled ? col_link : col_link_off;
            const Vec3 mid = (link.start + link.end) * 0.5f + Vec3(0.0f, 0.65f, 0.0f);
            add_line(link.start + lift, mid, lc, true);
            add_arrow(mid, link.end + lift, lc, 0.22f, true);
            if (link.bidirectional) {
                add_arrow(mid, link.start + lift, lc, 0.22f, true);
            }
            ++stats_.nav_primitives;
        }
    }

    bool drew_crowd = false;
    if (crowd != nullptr) {
        const uint32_t max_ag = crowd->max_agents();
        for (uint32_t h = 0u; h < max_ag; ++h) {
            const nav::CrowdAgent* ag = crowd->get_agent(h);
            if (!ag || !ag->active) {
                continue;
            }
            drew_crowd = true;
            const float half_h = std::max(0.1f, ag->params.height * 0.5f - ag->params.radius);
            const Vec3 center = ag->position + Vec3(0.0f, ag->params.height * 0.5f, 0.0f);
            add_capsule(center, ag->params.radius, half_h, Quat::identity(), col_agent, 12u, false);

            if (length_sq(ag->velocity) > 1e-4f) {
                add_arrow(center, center + ag->velocity * 0.6f, col_vel, 0.25f, true);
            }
            if (ag->has_target) {
                add_cross_marker(*this, ag->target + lift, 0.22f, col_path, true);
                if (!ag->path.waypoints.empty()) {
                    Vec3 prev = ag->position + lift * 2.0f;
                    for (size_t wi = ag->waypoint_index; wi < ag->path.waypoints.size(); ++wi) {
                        const Vec3 wp = ag->path.waypoints[wi].position + lift * 2.0f;
                        add_line(prev, wp, col_path, true);
                        prev = wp;
                    }
                } else {
                    add_line(ag->position + lift * 2.0f, ag->target + lift * 2.0f, col_path, true);
                }
            }
            ++stats_.nav_primitives;
        }
    }

    if (world != nullptr) {
        if (!drew_crowd) {
            world->each<ecs::TransformComponent, ecs::NavAgentComponent>(
                [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::NavAgentComponent& na) {
                    if (!na.enabled) return;
                    const Vec3 pos = extract_world_pos(tf);
                    const float half_h = std::max(0.1f, na.height * 0.5f - na.radius);
                    add_capsule(pos + Vec3(0.0f, na.height * 0.5f, 0.0f),
                                na.radius, half_h, Quat::identity(), col_agent, 12u, false);
                    if (na.has_target) {
                        add_arrow(pos + lift * 2.0f, Vec3(na.target) + lift * 2.0f, col_path, 0.15f, true);
                    }
                    ++stats_.nav_primitives;
                });
        }
        world->each<ecs::TransformComponent, ecs::NavObstacleComponent>(
            [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::NavObstacleComponent& ob) {
                if (!ob.carve) return;
                const Vec3 pos = extract_world_pos(tf);
                const Quat rot = extract_world_rot(tf);
                if (ob.shape == 0u) {
                    add_obb(pos, Vec3(ob.half_extents), rot, col_obst, false);
                } else {
                    const float hh = std::max(0.05f, ob.height * 0.5f);
                    add_circle_in_plane(*this, pos + Vec3(0.0f, hh, 0.0f), Vec3::unit_x(), Vec3::unit_z(), ob.radius, 14u, col_obst, false);
                    add_circle_in_plane(*this, pos - Vec3(0.0f, hh, 0.0f), Vec3::unit_x(), Vec3::unit_z(), ob.radius, 14u, col_obst, false);
                }
                ++stats_.nav_primitives;
            });
    }
}

void DebugDrawBatch::append_ai_perception(const ecs::World& world,
                                          const ai::AiSystem* ai_system) {
    const uint32_t col_calm    = pack_debug_rgba(75, 225, 130, 225);
    const uint32_t col_memory  = pack_debug_rgba(255, 180, 48, 235);
    const uint32_t col_alert   = pack_debug_rgba(255, 65, 65, 250);
    const uint32_t col_hearing = pack_debug_rgba(120, 185, 255, 180);
    const uint32_t col_patrol  = pack_debug_rgba(190, 145, 255, 220);

    world.each<ecs::TransformComponent, ecs::AiAgentComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::AiAgentComponent& ai_c) {
            if (!ai_c.enabled) {
                return;
            }
            const Vec3 pos = extract_world_pos(tf);
            const Quat rot = extract_world_rot(tf);
            const Vec3 eye = pos + Vec3(0.0f, ai_c.eye_height, 0.0f);

            Vec3 fwd = rot.rotate(Vec3(0.0f, 0.0f, 1.0f));
            uint32_t cone_col = col_calm;
            std::optional<ai::PerceivedStimulus> threat;

            if (ai_system != nullptr) {
                if (const ai::AiAgentRuntime* rt = ai_system->get_agent(e)) {
                    fwd = safe_normalize_or(rt->facing, fwd);
                }
                threat = ai_system->perception().highest_threat(e);
                if (threat.has_value()) {
                    cone_col = threat->currently_sensed ? col_alert : col_memory;
                }
            }
            fwd = safe_normalize_or(fwd, Vec3(0.0f, 0.0f, 1.0f));

            // Sight FOV cone
            const float half_fov_rad = std::clamp(ai_c.fov_deg, 5.0f, 170.0f) * 0.5f * (kPi / 180.0f);
            if (ai_c.sight_range > 0.05f) {
                add_cone(eye, fwd, ai_c.sight_range, half_fov_rad, cone_col, 16u, false);
                add_arrow(eye, eye + fwd * std::min(ai_c.sight_range, 2.5f), cone_col, 0.22f, true);
            }

            // Hearing range ring on ground plane
            if (ai_c.hearing_range > 0.05f) {
                add_circle_in_plane(*this, pos + Vec3(0.0f, 0.08f, 0.0f),
                                    Vec3::unit_x(), Vec3::unit_z(),
                                    ai_c.hearing_range, 24u, col_hearing, false);
            }

            // Patrol segment
            if (ai_c.has_patrol) {
                const Vec3 pa = Vec3(ai_c.patrol_a) + Vec3(0.0f, 0.12f, 0.0f);
                const Vec3 pb = Vec3(ai_c.patrol_b) + Vec3(0.0f, 0.12f, 0.0f);
                add_line(pa, pb, col_patrol, true);
                add_cross_marker(*this, pa, 0.2f, col_patrol, true);
                add_cross_marker(*this, pb, 0.2f, col_patrol, true);
            }

            // Active / remembered threat line
            if (threat.has_value()) {
                add_arrow(eye, threat->last_known_pos + Vec3(0.0f, 0.5f, 0.0f), cone_col, 0.16f, true);
                add_diamond_marker(*this, threat->last_known_pos + Vec3(0.0f, 0.5f, 0.0f), 0.22f, cone_col, true);
            }

            ++stats_.ai_primitives;
        });
}

void DebugDrawBatch::append_light_bounds(const ecs::World& world) {
    // 1. Point lights (range sphere + center cross)
    world.each<ecs::TransformComponent, ecs::PointLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::PointLightComponent& pl) {
            const Vec3 pos = extract_world_pos(tf);
            const uint32_t col = pack_debug_color(Float4{
                std::clamp(pl.color.x, 0.25f, 1.0f),
                std::clamp(pl.color.y, 0.25f, 1.0f),
                std::clamp(pl.color.z, 0.25f, 1.0f),
                0.90f
            });
            add_sphere(pos, std::max(0.1f, pl.range), col, 20u, false);
            add_cross_marker(*this, pos, 0.25f, col, true);
            ++stats_.light_primitives;
        });

    // 2. Spot lights (outer + inner cones)
    world.each<ecs::TransformComponent, ecs::SpotLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::SpotLightComponent& sl) {
            const Vec3 pos = extract_world_pos(tf);
            const Quat rot = extract_world_rot(tf);
            const Vec3 dir = safe_normalize_or(rot.rotate(Vec3(sl.direction)), Vec3(0.0f, -1.0f, 0.0f));
            const uint32_t outer_col = pack_debug_color(Float4{
                std::clamp(sl.color.x, 0.25f, 1.0f),
                std::clamp(sl.color.y, 0.25f, 1.0f),
                std::clamp(sl.color.z, 0.25f, 1.0f),
                0.92f
            });
            const uint32_t inner_col = pack_debug_rgba(255, 245, 165, 180);
            const float range = std::max(0.25f, sl.range);
            const float outer_rad = std::clamp(sl.outer_cone_deg, 1.0f, 84.0f) * (kPi / 180.0f);
            const float inner_rad = std::clamp(sl.inner_cone_deg, 0.5f, sl.outer_cone_deg) * (kPi / 180.0f);
            add_cone(pos, dir, range, outer_rad, outer_col, 16u, false);
            if (inner_rad + 0.02f < outer_rad) {
                add_cone(pos, dir, range * 0.95f, inner_rad, inner_col, 12u, false);
            }
            add_cross_marker(*this, pos, 0.22f, outer_col, true);
            ++stats_.light_primitives;
        });

    // 3. Area lights (quad + normal arrow)
    world.each<ecs::TransformComponent, ecs::AreaLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::AreaLightComponent& al) {
            const Vec3 pos = extract_world_pos(tf);
            const Quat rot = extract_world_rot(tf);
            const Vec3 r = safe_normalize_or(rot.rotate(Vec3(al.right)), Vec3::unit_x()) * (al.width * 0.5f);
            const Vec3 u = safe_normalize_or(rot.rotate(Vec3(al.up)), Vec3::unit_y()) * (al.height * 0.5f);
            const Vec3 n = safe_normalize_or(cross(r, u), Vec3::unit_z());
            const uint32_t col = pack_debug_color(Float4{
                std::clamp(al.color.x, 0.3f, 1.0f),
                std::clamp(al.color.y, 0.3f, 1.0f),
                std::clamp(al.color.z, 0.3f, 1.0f),
                0.95f
            });
            add_line(pos - r - u, pos + r - u, col, false);
            add_line(pos + r - u, pos + r + u, col, false);
            add_line(pos + r + u, pos - r + u, col, false);
            add_line(pos - r + u, pos - r - u, col, false);
            add_arrow(pos, pos + n * std::min(al.range * 0.25f, 2.0f), col, 0.25f, false);
            ++stats_.light_primitives;
        });

    // 4. Directional lights (sun direction ray cluster)
    world.each<ecs::DirectionalLightComponent>(
        [&](ecs::Entity e, const ecs::DirectionalLightComponent& dl) {
            Vec3 origin(0.0f, 6.0f, 0.0f);
            if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
                const Vec3 p = extract_world_pos(*tf);
                if (length_sq(p) > 1e-6f) {
                    origin = p;
                }
            }
            const Vec3 dir = safe_normalize_or(Vec3(dl.direction), Vec3(-0.4f, -1.0f, -0.3f));
            Vec3 u, v;
            build_ortho_basis(dir, u, v);
            const uint32_t col = pack_debug_rgba(255, 232, 110, 245);
            add_arrow(origin, origin + dir * 3.5f, col, 0.22f, true);
            add_arrow(origin + u * 0.7f, origin + u * 0.7f + dir * 3.0f, col, 0.2f, true);
            add_arrow(origin - u * 0.7f, origin - u * 0.7f + dir * 3.0f, col, 0.2f, true);
            add_arrow(origin + v * 0.7f, origin + v * 0.7f + dir * 3.0f, col, 0.2f, true);
            add_arrow(origin - v * 0.7f, origin - v * 0.7f + dir * 3.0f, col, 0.2f, true);
            ++stats_.light_primitives;
        });

    // 5. Camera frustums (clamped visualization far distance so frustum stays crisp in viewport)
    const uint32_t col_cam_primary = pack_debug_rgba(240, 245, 255, 210);
    const uint32_t col_cam_other   = pack_debug_rgba(145, 215, 255, 235);
    world.each<ecs::TransformComponent, ecs::CameraComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::CameraComponent& cam) {
            const Vec3 pos = extract_world_pos(tf);
            const Quat rot = extract_world_rot(tf);
            const Vec3 fwd = safe_normalize_or(rot.rotate(Vec3(0.0f, 0.0f, -1.0f)), Vec3(0.0f, 0.0f, -1.0f));
            const Vec3 up = safe_normalize_or(rot.rotate(Vec3(0.0f, 1.0f, 0.0f)), Vec3::unit_y());
            const float fov_rad = std::clamp(cam.fov_y_deg, 10.0f, 150.0f) * (kPi / 180.0f);
            const float near_d = std::max(0.05f, cam.near_z);
            const float far_d = std::clamp(cam.far_z, near_d + 0.5f, 18.0f);
            const Mat4 view = Mat4::look_at(pos, pos + fwd, up);
            const Mat4 proj = Mat4::perspective_vk(fov_rad, 16.0f / 9.0f, near_d, far_d);
            const Mat4 inv_vp = (proj * view).inverse();
            add_frustum(inv_vp, cam.primary ? col_cam_primary : col_cam_other, false);
            ++stats_.light_primitives;
        });
}

void DebugDrawBatch::append_ddgi_probes(const render::DdgiVolumeConfig& cfg, bool ddgi_active) {
    const Vec3 vmin(cfg.volume_min);
    const Vec3 vmax(cfg.volume_max);
    if (!is_finite_vec3(vmin) || !is_finite_vec3(vmax)) {
        return;
    }

    const uint32_t col_vol = ddgi_active
        ? pack_debug_rgba(80, 245, 225, 235)
        : pack_debug_rgba(160, 175, 200, 185);
    add_aabb(vmin, vmax, col_vol, false);

    const uint32_t cx = std::clamp(cfg.probe_count_x, 1u, render::kDdgiMaxProbesPerAxis);
    const uint32_t cy = std::clamp(cfg.probe_count_y, 1u, render::kDdgiMaxProbesPerAxis);
    const uint32_t cz = std::clamp(cfg.probe_count_z, 1u, render::kDdgiMaxProbesPerAxis);

    const Vec3 extent(
        std::max(0.01f, vmax.x - vmin.x),
        std::max(0.01f, vmax.y - vmin.y),
        std::max(0.01f, vmax.z - vmin.z));
    const Vec3 spacing(
        (cx > 1u) ? (extent.x / static_cast<float>(cx - 1u)) : extent.x,
        (cy > 1u) ? (extent.y / static_cast<float>(cy - 1u)) : extent.y,
        (cz > 1u) ? (extent.z / static_cast<float>(cz - 1u)) : extent.z);

    // Keep total probe markers bounded for interactive framerate even on dense 32x32x32 volumes
    const uint32_t total = cx * cy * cz;
    const uint32_t stride = (total > 2048u) ? 2u : 1u;
    const float marker_r = std::clamp(std::min({spacing.x, spacing.y, spacing.z}) * 0.08f, 0.06f, 0.28f);

    for (uint32_t y = 0u; y < cy; y += stride) {
        const float ty = (cy > 1u) ? (static_cast<float>(y) / static_cast<float>(cy - 1u)) : 0.5f;
        for (uint32_t z = 0u; z < cz; z += stride) {
            const float tz = (cz > 1u) ? (static_cast<float>(z) / static_cast<float>(cz - 1u)) : 0.5f;
            for (uint32_t x = 0u; x < cx; x += stride) {
                const float tx = (cx > 1u) ? (static_cast<float>(x) / static_cast<float>(cx - 1u)) : 0.5f;
                const Vec3 p(
                    vmin.x + static_cast<float>(x) * spacing.x,
                    vmin.y + static_cast<float>(y) * spacing.y,
                    vmin.z + static_cast<float>(z) * spacing.z);
                const uint32_t pcol = ddgi_active
                    ? pack_debug_color(Float4{0.35f + 0.60f * tx, 0.55f + 0.40f * ty, 0.85f - 0.35f * tz, 0.92f})
                    : pack_debug_rgba(145, 195, 225, 190);
                add_diamond_marker(*this, p, marker_r, pcol, false);
                ++stats_.ddgi_primitives;
            }
        }
    }
}

void DebugDrawBatch::append_world_partition_cells(const runtime::WorldStreamer* streamer,
                                                  const scene::WorldPartitionManifest* fallback_manifest) {
    const uint32_t col_loaded   = pack_debug_rgba(65, 240, 115, 245);
    const uint32_t col_loading  = pack_debug_rgba(255, 215, 60, 245);
    const uint32_t col_hlod     = pack_debug_rgba(70, 185, 255, 220);
    const uint32_t col_unloaded = pack_debug_rgba(195, 95, 95, 175);
    const uint32_t col_source   = pack_debug_rgba(255, 130, 245, 250);

    const scene::WorldPartitionManifest* manifest =
        (streamer != nullptr && streamer->is_initialized()) ? &streamer->manifest() : fallback_manifest;
    if (manifest == nullptr) {
        return;
    }

    const scene::WorldPartitionGrid grid(manifest->grid);
    for (const scene::WorldCellDesc& cell : manifest->cells) {
        runtime::CellStreamState st = runtime::CellStreamState::Unloaded;
        if (streamer != nullptr && streamer->is_initialized()) {
            st = streamer->cell_state(cell.coord);
        } else if (cell.always_loaded) {
            st = runtime::CellStreamState::Loaded;
        }

        uint32_t col = col_unloaded;
        bool xray = false;
        switch (st) {
            case runtime::CellStreamState::Loaded:   col = col_loaded;   xray = true;  break;
            case runtime::CellStreamState::Loading:  col = col_loading;  xray = true;  break;
            case runtime::CellStreamState::HlodOnly: col = col_hlod;     xray = false; break;
            case runtime::CellStreamState::Unloaded: col = col_unloaded; xray = false; break;
        }

        AABB box = cell.world_bounds;
        const bool box_valid = (box.min.x <= box.max.x) && (box.min.y <= box.max.y) && (box.min.z <= box.max.z);
        if (!box_valid || length_sq(box.max - box.min) < 1e-4f) {
            box = grid.cell_bounds_xz(cell.coord, 0.0f, 8.0f);
        } else if (box.max.y - box.min.y < 0.25f) {
            box.max.y = box.min.y + 4.0f;
        }
        add_aabb(box.min, box.max, col, xray);
        ++stats_.cell_primitives;
    }

    if (streamer != nullptr && streamer->is_initialized()) {
        for (const scene::StreamingSource& src : streamer->sources()) {
            if (!src.enabled) continue;
            add_diamond_marker(*this, src.position + Vec3(0.0f, 0.5f, 0.0f), 0.45f, col_source, true);
            const float load_r = manifest->grid.load_radius_m * std::max(0.05f, src.radius_scale);
            const float unload_r = manifest->grid.unload_radius_m * std::max(0.05f, src.radius_scale);
            add_circle_in_plane(*this, Vec3(src.position.x, 0.15f, src.position.z),
                                Vec3::unit_x(), Vec3::unit_z(), load_r, 32u, col_loaded, false);
            add_circle_in_plane(*this, Vec3(src.position.x, 0.15f, src.position.z),
                                Vec3::unit_x(), Vec3::unit_z(), unload_r, 32u, col_loading, false);
            ++stats_.cell_primitives;
        }
    }
}

void DebugDrawBatch::populate(DebugOverlayFlags flags, const DebugOverlayContext& ctx) {
    clear();
    if (flags == DebugOverlayFlags::None) {
        return;
    }
    if (has_overlay(flags, DebugOverlayFlags::PhysicsColliders)) {
        append_physics_colliders(ctx.world, ctx.physics, ctx.include_physics_aabbs, ctx.include_physics_contacts);
    }
    if (has_overlay(flags, DebugOverlayFlags::NavMeshAndCrowd)) {
        append_nav_and_crowd(ctx.navmesh, ctx.crowd, ctx.world);
    }
    if (has_overlay(flags, DebugOverlayFlags::AiPerception) && ctx.world != nullptr) {
        append_ai_perception(*ctx.world, ctx.ai_system);
    }
    if (has_overlay(flags, DebugOverlayFlags::LightBounds) && ctx.world != nullptr) {
        append_light_bounds(*ctx.world);
    }
    if (has_overlay(flags, DebugOverlayFlags::DdgiProbes)) {
        const render::DdgiVolumeConfig default_cfg{};
        append_ddgi_probes(ctx.ddgi_config ? *ctx.ddgi_config : default_cfg, ctx.ddgi_active);
    }
    if (has_overlay(flags, DebugOverlayFlags::WorldPartitionCells)) {
        append_world_partition_cells(ctx.world_streamer, ctx.partition_manifest);
    }
}

} // namespace stratum::editor
