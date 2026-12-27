#include "stratum/physics/narrowphase.hpp"
#include "stratum/physics/heightfield.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stratum::physics {

namespace {

Vec3 safe_normalize(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float len_sq = length_sq(v);
    if (len_sq <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(len_sq));
}

void flip_manifold(ContactManifold& m) noexcept {
    m.normal = -m.normal;
    for (uint32_t i = 0; i < m.point_count; ++i) {
        std::swap(m.points[i].point_a, m.points[i].point_b);
    }
}

void compute_basis(Vec3 n, Vec3& out_t1, Vec3& out_t2) noexcept {
    if (std::abs(n.x) < 0.57735f) {
        out_t1 = safe_normalize(cross(n, Vec3::unit_x()), Vec3::unit_y());
    } else {
        out_t1 = safe_normalize(cross(n, Vec3::unit_y()), Vec3::unit_z());
    }
    out_t2 = cross(n, out_t1);
}

SupportPoint support_minkowski(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                               const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                               Vec3 dir) noexcept {
    const Vec3 wa = support_world(a, pos_a, rot_a, dir);
    const Vec3 wb = support_world(b, pos_b, rot_b, -dir);
    return SupportPoint{wa - wb, wa, wb};
}

// --- Box-Box SAT & Sutherland-Hodgman Clipping Helpers ---

void box_axes(Quat rot, Vec3 axes[3]) noexcept {
    const Mat4 m = rot.to_mat4();
    axes[0] = safe_normalize(m.cols[0].xyz(), Vec3::unit_x());
    axes[1] = safe_normalize(m.cols[1].xyz(), Vec3::unit_y());
    axes[2] = safe_normalize(m.cols[2].xyz(), Vec3::unit_z());
}

// Clips polygon against half-space dot(plane_normal, p) <= plane_dist
uint32_t clip_poly_plane(const Vec3* in_pts, uint32_t in_count,
                         Vec3* out_pts, Vec3 plane_normal, float plane_dist) noexcept {
    if (in_count == 0) {
        return 0;
    }
    uint32_t out_count = 0;
    Vec3 prev = in_pts[in_count - 1];
    float prev_d = dot(plane_normal, prev) - plane_dist;

    for (uint32_t i = 0; i < in_count; ++i) {
        const Vec3 cur = in_pts[i];
        const float cur_d = dot(plane_normal, cur) - plane_dist;
        const bool prev_in = prev_d <= 1e-5f;
        const bool cur_in = cur_d <= 1e-5f;

        if (cur_in != prev_in) {
            const float denom = prev_d - cur_d;
            const float t = (std::abs(denom) > 1e-12f) ? std::clamp(prev_d / denom, 0.0f, 1.0f) : 0.0f;
            if (out_count < 16) {
                out_pts[out_count++] = lerp(prev, cur, t);
            }
        }
        if (cur_in && out_count < 16) {
            out_pts[out_count++] = cur;
        }
        prev = cur;
        prev_d = cur_d;
    }
    return out_count;
}

void reduce_contacts_to_4(const ContactPoint* pts, uint32_t count, Vec3 normal,
                          ContactManifold& out) noexcept {
    if (count <= kMaxManifoldPoints) {
        out.point_count = count;
        for (uint32_t i = 0; i < count; ++i) {
            out.points[i] = pts[i];
        }
        return;
    }

    // 1. Deepest point
    uint32_t idx0 = 0;
    for (uint32_t i = 1; i < count; ++i) {
        if (pts[i].penetration > pts[idx0].penetration) {
            idx0 = i;
        }
    }

    // 2. Farthest from idx0
    uint32_t idx1 = (idx0 == 0) ? 1 : 0;
    float max_d2 = -1.0f;
    for (uint32_t i = 0; i < count; ++i) {
        if (i == idx0) continue;
        const float d2 = length_sq(pts[i].position - pts[idx0].position);
        if (d2 > max_d2) {
            max_d2 = d2;
            idx1 = i;
        }
    }

    // 3. Maximize triangle area (idx0, idx1, idx2) along normal
    uint32_t idx2 = 0;
    float best_area = -1.0f;
    for (uint32_t i = 0; i < count; ++i) {
        if (i == idx0 || i == idx1) continue;
        const Vec3 c = cross(pts[idx0].position - pts[i].position,
                             pts[idx1].position - pts[i].position);
        const float area = std::abs(dot(c, normal));
        if (area > best_area) {
            best_area = area;
            idx2 = i;
        }
    }

    // 4. Maximize 4th point distance / signed area outside (idx0, idx1, idx2)
    uint32_t idx3 = 0;
    float best_area4 = -1.0f;
    for (uint32_t i = 0; i < count; ++i) {
        if (i == idx0 || i == idx1 || i == idx2) continue;
        const float a01 = std::abs(dot(cross(pts[idx0].position - pts[i].position,
                                             pts[idx1].position - pts[i].position), normal));
        const float a12 = std::abs(dot(cross(pts[idx1].position - pts[i].position,
                                             pts[idx2].position - pts[i].position), normal));
        const float a20 = std::abs(dot(cross(pts[idx2].position - pts[i].position,
                                             pts[idx0].position - pts[i].position), normal));
        const float score = a01 + a12 + a20;
        if (score > best_area4) {
            best_area4 = score;
            idx3 = i;
        }
    }

    out.point_count = 4;
    out.points[0] = pts[idx0];
    out.points[1] = pts[idx1];
    out.points[2] = pts[idx2];
    out.points[3] = pts[idx3];
}

void closest_points_segments(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
                             Vec3& out_c1, Vec3& out_c2) noexcept {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);

    float s = 0.0f;
    float t = 0.0f;
    if (a <= 1e-12f && e <= 1e-12f) {
        out_c1 = p1;
        out_c2 = p2;
        return;
    }
    if (a <= 1e-12f) {
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= 1e-12f) {
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            s = (denom != 0.0f) ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    out_c1 = p1 + d1 * s;
    out_c2 = p2 + d2 * t;
}

// --- GJK Simplex Update ---

bool gjk_update_simplex(GjkSimplex& s, Vec3& dir) noexcept {
    if (s.count == 2) {
        const Vec3 A = s.pts[1].p;
        const Vec3 B = s.pts[0].p;
        const Vec3 AB = B - A;
        const Vec3 AO = -A;
        if (dot(AB, AO) > 0.0f) {
            const Vec3 perp = cross(AB, AO);
            if (length_sq(perp) <= 1e-12f) {
                // Origin lies directly on segment AB
                return true;
            }
            dir = cross(perp, AB);
        } else {
            s.pts[0] = s.pts[1];
            s.count = 1;
            dir = AO;
        }
        return false;
    }

    if (s.count == 3) {
        const Vec3 A = s.pts[2].p;
        const Vec3 B = s.pts[1].p;
        const Vec3 C = s.pts[0].p;
        const Vec3 AB = B - A;
        const Vec3 AC = C - A;
        const Vec3 AO = -A;
        const Vec3 ABC = cross(AB, AC);

        if (length_sq(ABC) <= 1e-16f) {
            // Degenerate triangle: fall back to line check
            s.count = 2;
            s.pts[0] = s.pts[1];
            s.pts[1] = s.pts[2];
            return gjk_update_simplex(s, dir);
        }

        if (dot(cross(ABC, AC), AO) > 0.0f) {
            if (dot(AC, AO) > 0.0f) {
                s.pts[1] = s.pts[2];
                s.count = 2;
                dir = cross(cross(AC, AO), AC);
                if (length_sq(dir) <= 1e-16f) {
                    return true;
                }
            } else {
                s.pts[0] = s.pts[1];
                s.pts[1] = s.pts[2];
                s.count = 2;
                return gjk_update_simplex(s, dir);
            }
        } else if (dot(cross(AB, ABC), AO) > 0.0f) {
            s.pts[0] = s.pts[1];
            s.pts[1] = s.pts[2];
            s.count = 2;
            return gjk_update_simplex(s, dir);
        } else {
            const float d_abc = dot(ABC, AO);
            if (std::abs(d_abc) <= 1e-7f) {
                // Origin is coplanar inside triangle ABC
                return true;
            }
            if (d_abc > 0.0f) {
                dir = ABC;
            } else {
                std::swap(s.pts[0], s.pts[1]);
                dir = -ABC;
            }
        }
        return false;
    }

    if (s.count == 4) {
        const Vec3 A = s.pts[3].p;
        const Vec3 B = s.pts[2].p;
        const Vec3 C = s.pts[1].p;
        const Vec3 D = s.pts[0].p;
        const Vec3 AO = -A;

        auto face_outward = [&](Vec3 p0, Vec3 p1, Vec3 p2, Vec3 opposite) -> Vec3 {
            Vec3 n = cross(p1 - p0, p2 - p0);
            if (dot(n, opposite - p0) > 0.0f) {
                n = -n;
            }
            return n;
        };

        const Vec3 n_abc = face_outward(A, B, C, D);
        const Vec3 n_acd = face_outward(A, C, D, B);
        const Vec3 n_adb = face_outward(A, D, B, C);

        if (dot(n_abc, AO) > 0.0f) {
            s.pts[0] = s.pts[1]; // C
            s.pts[1] = s.pts[2]; // B
            s.pts[2] = s.pts[3]; // A
            s.count = 3;
            return gjk_update_simplex(s, dir);
        }
        if (dot(n_acd, AO) > 0.0f) {
            // Keep D, C, A (pts[0] is already D, pts[1] is already C)
            s.pts[2] = s.pts[3]; // A
            s.count = 3;
            return gjk_update_simplex(s, dir);
        }
        if (dot(n_adb, AO) > 0.0f) {
            // Keep B, D, A
            s.pts[1] = s.pts[2]; // B
            s.pts[2] = s.pts[3]; // A
            s.count = 3;
            return gjk_update_simplex(s, dir);
        }
        return true;
    }

    return false;
}

Vec3 barycentric_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const Vec3 v0 = b - a;
    const Vec3 v1 = c - a;
    const Vec3 v2 = p - a;
    const float d00 = dot(v0, v0);
    const float d01 = dot(v0, v1);
    const float d11 = dot(v1, v1);
    const float d20 = dot(v2, v0);
    const float d21 = dot(v2, v1);
    const float denom = d00 * d11 - d01 * d01;
    if (std::abs(denom) <= 1e-16f) {
        return Vec3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
    }
    const float v = std::clamp((d11 * d20 - d01 * d21) / denom, 0.0f, 1.0f);
    const float w = std::clamp((d00 * d21 - d01 * d20) / denom, 0.0f, 1.0f);
    const float u = std::clamp(1.0f - v - w, 0.0f, 1.0f);
    const float sum = u + v + w;
    return (sum > 1e-12f) ? Vec3(u, v, w) / sum : Vec3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
}

} // namespace

AABB compute_shape_aabb(const ColliderShape& shape, Vec3 pos, Quat rot) noexcept {
    switch (shape.type) {
    case ecs::ShapeType::Sphere: {
        const Vec3 r(std::max(shape.radius, 0.0f));
        return AABB{pos - r, pos + r};
    }
    case ecs::ShapeType::Box: {
        const Mat4 m = rot.to_mat4();
        const Vec3 c0 = abs(m.cols[0].xyz()) * shape.half_extents.x;
        const Vec3 c1 = abs(m.cols[1].xyz()) * shape.half_extents.y;
        const Vec3 c2 = abs(m.cols[2].xyz()) * shape.half_extents.z;
        const Vec3 he = c0 + c1 + c2;
        return AABB{pos - he, pos + he};
    }
    case ecs::ShapeType::Capsule: {
        const Vec3 axis = rot.rotate(Vec3::unit_y());
        const Vec3 p0 = pos - axis * shape.half_height;
        const Vec3 p1 = pos + axis * shape.half_height;
        const Vec3 r(std::max(shape.radius, 0.0f));
        return AABB{min(p0, p1) - r, max(p0, p1) + r};
    }
    case ecs::ShapeType::Heightfield:
        return shape.heightfield ? compute_heightfield_aabb(*shape.heightfield, pos) : AABB::empty();
    case ecs::ShapeType::Plane:
    default:
        return AABB::empty();
    }
}

void compute_world_plane(const ColliderShape& plane, Vec3 pos, Quat rot,
                         Vec3& out_normal, float& out_d) noexcept {
    out_normal = safe_normalize(rot.rotate(plane.plane_normal), Vec3::unit_y());
    out_d = dot(out_normal, pos) + plane.plane_offset;
}

Vec3 support_world(const ColliderShape& shape, Vec3 pos, Quat rot, Vec3 dir_world) noexcept {
    const Vec3 d = safe_normalize(dir_world, Vec3::unit_x());
    switch (shape.type) {
    case ecs::ShapeType::Sphere:
        return pos + d * shape.radius;
    case ecs::ShapeType::Box: {
        const Vec3 dir_local = rot.conjugate().rotate(d);
        const Vec3 s(
            dir_local.x >= 0.0f ? shape.half_extents.x : -shape.half_extents.x,
            dir_local.y >= 0.0f ? shape.half_extents.y : -shape.half_extents.y,
            dir_local.z >= 0.0f ? shape.half_extents.z : -shape.half_extents.z
        );
        return pos + rot.rotate(s);
    }
    case ecs::ShapeType::Capsule: {
        const Vec3 axis = rot.rotate(Vec3::unit_y());
        const float proj = dot(axis, d);
        const Vec3 tip = (proj >= 0.0f) ? (pos + axis * shape.half_height)
                                        : (pos - axis * shape.half_height);
        return tip + d * shape.radius;
    }
    case ecs::ShapeType::Plane:
    default:
        return pos;
    }
}

bool collide_sphere_sphere(const ColliderShape& a, Vec3 pos_a,
                           const ColliderShape& b, Vec3 pos_b,
                           ContactManifold& out_manifold) noexcept {
    const Vec3 diff = pos_b - pos_a;
    const float dist_sq = length_sq(diff);
    const float sum_r = a.radius + b.radius;
    if (dist_sq > sum_r * sum_r) {
        return false;
    }

    const float dist = std::sqrt(dist_sq);
    const Vec3 n = (dist > 1e-6f) ? (diff / dist) : Vec3::unit_y();
    const float pen = sum_r - dist;
    const Vec3 pa = pos_a + n * a.radius;
    const Vec3 pb = pos_b - n * b.radius;

    out_manifold.normal = n;
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_sphere_box(const ColliderShape& sphere, Vec3 pos_s,
                        const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                        ContactManifold& out_manifold) noexcept {
    const Quat inv_rot = rot_b.conjugate();
    const Vec3 local_c = inv_rot.rotate(pos_s - pos_b);
    const Vec3 he = box.half_extents;
    const Vec3 closest_local = clamp(local_c, -he, he);
    const Vec3 diff_local = local_c - closest_local;
    const float dist_sq = length_sq(diff_local);

    if (dist_sq > sphere.radius * sphere.radius) {
        return false;
    }

    Vec3 n_local;
    Vec3 point_b_local = closest_local;
    float pen = 0.0f;

    if (dist_sq > 1e-12f) {
        const float dist = std::sqrt(dist_sq);
        // Normal points from Sphere A -> Box B
        n_local = -diff_local / dist;
        pen = sphere.radius - dist;
    } else {
        // Sphere center is inside box: find nearest face
        const float dx = he.x - std::abs(local_c.x);
        const float dy = he.y - std::abs(local_c.y);
        const float dz = he.z - std::abs(local_c.z);
        if (dx <= dy && dx <= dz) {
            const float sx = (local_c.x >= 0.0f) ? 1.0f : -1.0f;
            n_local = Vec3(-sx, 0.0f, 0.0f);
            point_b_local.x = sx * he.x;
            pen = sphere.radius + dx;
        } else if (dy <= dz) {
            const float sy = (local_c.y >= 0.0f) ? 1.0f : -1.0f;
            n_local = Vec3(0.0f, -sy, 0.0f);
            point_b_local.y = sy * he.y;
            pen = sphere.radius + dy;
        } else {
            const float sz = (local_c.z >= 0.0f) ? 1.0f : -1.0f;
            n_local = Vec3(0.0f, 0.0f, -sz);
            point_b_local.z = sz * he.z;
            pen = sphere.radius + dz;
        }
    }

    const Vec3 n_world = safe_normalize(rot_b.rotate(n_local), Vec3::unit_y());
    const Vec3 pb = pos_b + rot_b.rotate(point_b_local);
    const Vec3 pa = pos_s + n_world * sphere.radius;

    out_manifold.normal = n_world;
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_sphere_plane(const ColliderShape& sphere, Vec3 pos_s,
                          const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                          ContactManifold& out_manifold) noexcept {
    Vec3 pn;
    float pd = 0.0f;
    compute_world_plane(plane, pos_p, rot_p, pn, pd);

    const float dist = dot(pn, pos_s) - pd;
    if (dist >= sphere.radius) {
        return false;
    }

    const float pen = sphere.radius - dist;
    const Vec3 pa = pos_s - pn * sphere.radius;
    const Vec3 pb = pos_s - pn * dist;

    out_manifold.normal = -pn; // Sphere A -> Plane B
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_box_plane(const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                       const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                       ContactManifold& out_manifold) noexcept {
    Vec3 pn;
    float pd = 0.0f;
    compute_world_plane(plane, pos_p, rot_p, pn, pd);

    const Vec3 he = box.half_extents;
    std::array<ContactPoint, 8> candidates{};
    uint32_t cand_count = 0;

    for (uint32_t i = 0; i < 8; ++i) {
        const Vec3 local_c(
            (i & 1u) ? he.x : -he.x,
            (i & 2u) ? he.y : -he.y,
            (i & 4u) ? he.z : -he.z
        );
        const Vec3 wc = pos_b + rot_b.rotate(local_c);
        const float d = dot(pn, wc) - pd;
        if (d < 0.0f) {
            const Vec3 pb = wc - pn * d;
            candidates[cand_count++] = ContactPoint{
                .position = (wc + pb) * 0.5f,
                .point_a = wc,
                .point_b = pb,
                .penetration = -d,
                .feature_id = i,
            };
        }
    }

    if (cand_count == 0) {
        return false;
    }

    out_manifold.normal = -pn; // Box A -> Plane B
    reduce_contacts_to_4(candidates.data(), cand_count, out_manifold.normal, out_manifold);
    return true;
}

bool collide_capsule_plane(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                           const ColliderShape& plane, Vec3 pos_p, Quat rot_p,
                           ContactManifold& out_manifold) noexcept {
    Vec3 pn;
    float pd = 0.0f;
    compute_world_plane(plane, pos_p, rot_p, pn, pd);

    const Vec3 axis = rot_c.rotate(Vec3::unit_y());
    const Vec3 ends[2]{
        pos_c - axis * cap.half_height,
        pos_c + axis * cap.half_height,
    };

    out_manifold.normal = -pn;
    out_manifold.point_count = 0;

    for (uint32_t i = 0; i < 2; ++i) {
        const float dist = dot(pn, ends[i]) - pd;
        if (dist < cap.radius) {
            const float pen = cap.radius - dist;
            const Vec3 pa = ends[i] - pn * cap.radius;
            const Vec3 pb = ends[i] - pn * dist;
            out_manifold.points[out_manifold.point_count++] = ContactPoint{
                .position = (pa + pb) * 0.5f,
                .point_a = pa,
                .point_b = pb,
                .penetration = pen,
                .feature_id = i,
            };
        }
    }
    return out_manifold.point_count > 0;
}

bool collide_box_box(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                     const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                     ContactManifold& out_manifold) noexcept {
    Vec3 axes_a[3];
    Vec3 axes_b[3];
    box_axes(rot_a, axes_a);
    box_axes(rot_b, axes_b);

    const Vec3 d = pos_b - pos_a;
    const Vec3 he_a = a.half_extents;
    const Vec3 he_b = b.half_extents;

    const float t[3]{dot(d, axes_a[0]), dot(d, axes_a[1]), dot(d, axes_a[2])};

    float R[3][3];
    float absR[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const float r = dot(axes_a[i], axes_b[j]);
            R[i][j] = r;
            absR[i][j] = std::abs(r);
        }
    }

    int best_axis = -1;
    float min_pen = std::numeric_limits<float>::max();
    Vec3 best_n = Vec3::unit_y();

    // 3 face axes of A (ids 0..2)
    for (int i = 0; i < 3; ++i) {
        const float ra = he_a[i];
        const float rb = he_b.x * absR[i][0] + he_b.y * absR[i][1] + he_b.z * absR[i][2];
        const float pen = (ra + rb) - std::abs(t[i]);
        if (pen <= 0.0f) {
            return false;
        }
        if (pen < min_pen) {
            min_pen = pen;
            best_axis = i;
            best_n = (t[i] >= 0.0f) ? axes_a[i] : -axes_a[i];
        }
    }

    // 3 face axes of B (ids 3..5)
    for (int j = 0; j < 3; ++j) {
        const float ra = he_a.x * absR[0][j] + he_a.y * absR[1][j] + he_a.z * absR[2][j];
        const float rb = he_b[j];
        const float proj = t[0] * R[0][j] + t[1] * R[1][j] + t[2] * R[2][j];
        const float pen = (ra + rb) - std::abs(proj);
        if (pen <= 0.0f) {
            return false;
        }
        if (pen < min_pen) {
            min_pen = pen;
            best_axis = 3 + j;
            best_n = (proj >= 0.0f) ? axes_b[j] : -axes_b[j];
        }
    }

    // 9 edge-edge axes A_i x B_j (ids 6..14); favor face axes slightly to prevent jitter
    for (int i = 0; i < 3; ++i) {
        const int i1 = (i + 1) % 3;
        const int i2 = (i + 2) % 3;
        for (int j = 0; j < 3; ++j) {
            const float len_sq = R[i1][j] * R[i1][j] + R[i2][j] * R[i2][j];
            if (len_sq <= 1e-8f) {
                continue;
            }
            const int j1 = (j + 1) % 3;
            const int j2 = (j + 2) % 3;
            const float ra_u = he_a[i1] * absR[i2][j] + he_a[i2] * absR[i1][j];
            const float rb_u = he_b[j1] * absR[i][j2] + he_b[j2] * absR[i][j1];
            const float proj_u = t[i2] * R[i1][j] - t[i1] * R[i2][j];
            const float pen_u = (ra_u + rb_u) - std::abs(proj_u);
            if (pen_u <= 0.0f) {
                return false;
            }
            if ((pen_u * 1.02f) * (pen_u * 1.02f) < (min_pen * min_pen) * len_sq) {
                const float inv_len = 1.0f / std::sqrt(len_sq);
                min_pen = pen_u * inv_len;
                best_axis = 6 + i * 3 + j;
                Vec3 n = cross(axes_a[i], axes_b[j]) * inv_len;
                if (proj_u < 0.0f) {
                    n = -n;
                }
                best_n = n;
            }
        }
    }

    if (best_axis < 0) {
        return false;
    }

    out_manifold.normal = best_n;

    // Edge-edge contact
    if (best_axis >= 6) {
        const int edge_a = (best_axis - 6) / 3;
        const int edge_b = (best_axis - 6) % 3;

        auto supporting_edge = [](Vec3 pos, const Vec3 axes[3], Vec3 he, Vec3 dir, int edge_axis,
                                  Vec3& out_p0, Vec3& out_p1) {
            Vec3 center = pos;
            for (int k = 0; k < 3; ++k) {
                if (k == edge_axis) continue;
                const float s = (dot(axes[k], dir) >= 0.0f) ? he[k] : -he[k];
                center += axes[k] * s;
            }
            out_p0 = center - axes[edge_axis] * he[edge_axis];
            out_p1 = center + axes[edge_axis] * he[edge_axis];
        };

        Vec3 a0, a1, b0, b1;
        supporting_edge(pos_a, axes_a, he_a, best_n, edge_a, a0, a1);
        supporting_edge(pos_b, axes_b, he_b, -best_n, edge_b, b0, b1);

        Vec3 ca, cb;
        closest_points_segments(a0, a1, b0, b1, ca, cb);

        out_manifold.point_count = 1;
        out_manifold.points[0] = ContactPoint{
            .position = (ca + cb) * 0.5f,
            .point_a = ca,
            .point_b = cb,
            .penetration = min_pen,
            .feature_id = static_cast<uint32_t>(best_axis),
        };
        return true;
    }

    // Face-face / face-vertex contact: Sutherland-Hodgman clipping
    const bool ref_is_a = (best_axis < 3);
    const int ref_idx = ref_is_a ? best_axis : (best_axis - 3);
    const Vec3 ref_pos = ref_is_a ? pos_a : pos_b;
    const Vec3 inc_pos = ref_is_a ? pos_b : pos_a;
    const Vec3* ref_axes = ref_is_a ? axes_a : axes_b;
    const Vec3* inc_axes = ref_is_a ? axes_b : axes_a;
    const Vec3 ref_he = ref_is_a ? he_a : he_b;
    const Vec3 inc_he = ref_is_a ? he_b : he_a;

    // Outward normal of reference face pointing toward incident box
    const Vec3 ref_n = ref_is_a ? best_n : -best_n;

    // Find incident face whose outward normal is most anti-parallel to ref_n
    int inc_idx = 0;
    float min_dot = std::numeric_limits<float>::max();
    float inc_sign = 1.0f;
    for (int i = 0; i < 3; ++i) {
        const float dp = dot(inc_axes[i], ref_n);
        if (dp < min_dot) {
            min_dot = dp;
            inc_idx = i;
            inc_sign = 1.0f;
        }
        if (-dp < min_dot) {
            min_dot = -dp;
            inc_idx = i;
            inc_sign = -1.0f;
        }
    }

    const int u_axis = (inc_idx + 1) % 3;
    const int v_axis = (inc_idx + 2) % 3;
    const Vec3 inc_center = inc_pos + inc_axes[inc_idx] * (inc_sign * inc_he[inc_idx]);
    const Vec3 u_vec = inc_axes[u_axis] * inc_he[u_axis];
    const Vec3 v_vec = inc_axes[v_axis] * inc_he[v_axis];

    Vec3 poly_a[16];
    Vec3 poly_b[16];
    poly_a[0] = inc_center + u_vec + v_vec;
    poly_a[1] = inc_center - u_vec + v_vec;
    poly_a[2] = inc_center - u_vec - v_vec;
    poly_a[3] = inc_center + u_vec - v_vec;
    uint32_t poly_count = 4;

    // Clip incident quad against the 4 side planes of the reference face
    const int r_u = (ref_idx + 1) % 3;
    const int r_v = (ref_idx + 2) % 3;
    const Vec3 ref_center = ref_pos + ref_n * ref_he[ref_idx];

    const struct SidePlane {
        Vec3 normal;
        float dist;
    } sides[4]{
        { ref_axes[r_u],  dot(ref_axes[r_u], ref_pos) + ref_he[r_u]},
        {-ref_axes[r_u], -dot(ref_axes[r_u], ref_pos) + ref_he[r_u]},
        { ref_axes[r_v],  dot(ref_axes[r_v], ref_pos) + ref_he[r_v]},
        {-ref_axes[r_v], -dot(ref_axes[r_v], ref_pos) + ref_he[r_v]},
    };

    Vec3* src = poly_a;
    Vec3* dst = poly_b;
    for (int s = 0; s < 4; ++s) {
        poly_count = clip_poly_plane(src, poly_count, dst, sides[s].normal, sides[s].dist);
        std::swap(src, dst);
        if (poly_count == 0) {
            return false;
        }
    }

    const float ref_plane_d = dot(ref_n, ref_center);
    ContactPoint clipped_pts[16];
    uint32_t clipped_count = 0;

    for (uint32_t i = 0; i < poly_count; ++i) {
        const float signed_dist = dot(ref_n, src[i]) - ref_plane_d;
        if (signed_dist <= 1e-4f) {
            const float pen = std::max(-signed_dist, 0.0f);
            const Vec3 proj_on_ref = src[i] - ref_n * signed_dist;
            const Vec3 pa = ref_is_a ? proj_on_ref : src[i];
            const Vec3 pb = ref_is_a ? src[i] : proj_on_ref;
            clipped_pts[clipped_count++] = ContactPoint{
                .position = (pa + pb) * 0.5f,
                .point_a = pa,
                .point_b = pb,
                .penetration = pen,
                .feature_id = (static_cast<uint32_t>(best_axis) << 8u) |
                              (static_cast<uint32_t>(inc_idx) << 4u) | i,
            };
        }
    }

    if (clipped_count == 0) {
        return false;
    }

    reduce_contacts_to_4(clipped_pts, clipped_count, out_manifold.normal, out_manifold);
    return out_manifold.point_count > 0;
}

bool gjk_intersect(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                   const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                   GjkSimplex& out_simplex) noexcept {
    Vec3 dir = pos_b - pos_a;
    if (length_sq(dir) <= 1e-12f) {
        dir = Vec3::unit_x();
    }

    out_simplex.count = 0;
    const SupportPoint first = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, dir);
    out_simplex.pts[0] = first;
    out_simplex.count = 1;

    if (length_sq(first.p) <= 1e-12f) {
        return true;
    }

    dir = -first.p;

    for (uint32_t iter = 0; iter < 64; ++iter) {
        if (length_sq(dir) <= 1e-16f) {
            return true;
        }
        const SupportPoint pt = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, dir);
        if (dot(pt.p, dir) < 0.0f) {
            return false; // Origin lies outside Minkowski difference
        }

        // Guard duplicate vertices causing cycling
        bool duplicate = false;
        for (uint32_t i = 0; i < out_simplex.count; ++i) {
            if (length_sq(pt.p - out_simplex.pts[i].p) <= 1e-12f) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            return false;
        }

        out_simplex.pts[out_simplex.count++] = pt;
        if (gjk_update_simplex(out_simplex, dir)) {
            return true;
        }
    }
    return false;
}

bool epa_penetration(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                     const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                     const GjkSimplex& simplex,
                     ContactManifold& out_manifold) noexcept {
    constexpr uint32_t kMaxVerts = 192;
    constexpr uint32_t kMaxFaces = 384;
    constexpr uint32_t kMaxEdges = 192;
    constexpr uint32_t kMaxIters = 128;
    constexpr float kConvergeTol = 1e-4f;

    std::array<SupportPoint, kMaxVerts> verts{};
    uint32_t vert_count = 0;
    for (uint32_t i = 0; i < simplex.count && vert_count < kMaxVerts; ++i) {
        verts[vert_count++] = simplex.pts[i];
    }

    auto add_unique_vert = [&](Vec3 d) -> bool {
        if (vert_count >= kMaxVerts) {
            return false;
        }
        const SupportPoint pt = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, d);
        for (uint32_t i = 0; i < vert_count; ++i) {
            if (length_sq(verts[i].p - pt.p) <= 1e-10f) {
                return false;
            }
        }
        verts[vert_count++] = pt;
        return true;
    };

    // Expand degenerate 1/2/3-point simplex into a non-degenerate tetrahedron
    if (vert_count == 0) {
        return false;
    }
    if (vert_count == 1) {
        static const Vec3 dirs[6]{
            Vec3(1, 0, 0), Vec3(-1, 0, 0),
            Vec3(0, 1, 0), Vec3(0, -1, 0),
            Vec3(0, 0, 1), Vec3(0, 0, -1),
        };
        for (const Vec3& d : dirs) {
            if (vert_count >= 2) break;
            add_unique_vert(d);
        }
    }
    if (vert_count == 2) {
        const Vec3 ab = verts[1].p - verts[0].p;
        Vec3 t1, t2;
        compute_basis(safe_normalize(ab, Vec3::unit_x()), t1, t2);
        const Vec3 cand[4]{t1, -t1, t2, -t2};
        for (const Vec3& d : cand) {
            const SupportPoint pt = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, d);
            if (length_sq(cross(ab, pt.p - verts[0].p)) > 1e-10f) {
                verts[vert_count++] = pt;
                break;
            }
        }
    }
    if (vert_count == 3) {
        const Vec3 n = safe_normalize(cross(verts[1].p - verts[0].p, verts[2].p - verts[0].p));
        const SupportPoint p_pos = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, n);
        if (std::abs(dot(n, p_pos.p - verts[0].p)) > 1e-5f) {
            verts[vert_count++] = p_pos;
        } else {
            const SupportPoint p_neg = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, -n);
            if (std::abs(dot(n, p_neg.p - verts[0].p)) > 1e-5f) {
                verts[vert_count++] = p_neg;
            }
        }
    }
    if (vert_count < 4) {
        return false;
    }

    const Vec3 interior = (verts[0].p + verts[1].p + verts[2].p + verts[3].p) * 0.25f;

    struct Face {
        uint32_t i0, i1, i2;
        Vec3 normal;
        float dist;
    };

    auto make_face = [&](uint32_t i0, uint32_t i1, uint32_t i2, Vec3 ref_inside) -> Face {
        Face f{i0, i1, i2, Vec3::zero(), 0.0f};
        Vec3 n = cross(verts[i1].p - verts[i0].p, verts[i2].p - verts[i0].p);
        if (dot(n, verts[i0].p - ref_inside) < 0.0f) {
            std::swap(f.i1, f.i2);
            n = -n;
        }
        f.normal = safe_normalize(n, Vec3::unit_y());
        f.dist = dot(f.normal, verts[f.i0].p);
        return f;
    };

    std::array<Face, kMaxFaces> faces{};
    uint32_t face_count = 0;
    faces[face_count++] = make_face(0, 1, 2, interior);
    faces[face_count++] = make_face(0, 2, 3, interior);
    faces[face_count++] = make_face(0, 3, 1, interior);
    faces[face_count++] = make_face(1, 3, 2, interior);

    struct Edge {
        uint32_t u, v;
    };
    std::array<Edge, kMaxEdges> edges{};
    std::array<Face, kMaxFaces> surviving{};

    bool have_ub = false;
    float best_ub_sdist = std::numeric_limits<float>::max();
    Face best_ub_face{};
    SupportPoint best_ub_w{};

    bool exact_face_converged = false;
    Face exact_face{};

    for (uint32_t iter = 0; iter < kMaxIters; ++iter) {
        uint32_t best_idx = 0;
        float best_dist = faces[0].dist;
        for (uint32_t i = 1; i < face_count; ++i) {
            if (faces[i].dist < best_dist) {
                best_dist = faces[i].dist;
                best_idx = i;
            }
        }

        const Face best_face = faces[best_idx];
        const SupportPoint w = support_minkowski(a, pos_a, rot_a, b, pos_b, rot_b, best_face.normal);
        const float support_dist = dot(w.p, best_face.normal);

        // Track global tightest upper bound: min_f(f.dist) <= true_pen <= min_seen(support_dist).
        if (support_dist < best_ub_sdist) {
            best_ub_sdist = support_dist;
            best_ub_face = best_face;
            best_ub_w = w;
            have_ub = true;
        }

        if (support_dist - best_face.dist < kConvergeTol) {
            exact_face = best_face;
            exact_face_converged = true;
            break;
        }
        if (best_ub_sdist - best_face.dist < kConvergeTol || vert_count >= kMaxVerts) {
            break;
        }

        bool dup = false;
        for (uint32_t i = 0; i < vert_count; ++i) {
            if (length_sq(verts[i].p - w.p) <= 1e-10f) {
                dup = true;
                break;
            }
        }
        if (dup) {
            break;
        }

        const uint32_t new_v_idx = vert_count;
        verts[vert_count++] = w;

        uint32_t edge_count = 0;
        uint32_t surviving_count = 0;
        bool edge_overflow = false;

        for (uint32_t fi = 0; fi < face_count; ++fi) {
            const Face& f = faces[fi];
            if (dot(f.normal, w.p - verts[f.i0].p) > 1e-6f) {
                const Edge tri_edges[3]{{f.i0, f.i1}, {f.i1, f.i2}, {f.i2, f.i0}};
                for (const Edge& e : tri_edges) {
                    bool cancelled = false;
                    for (uint32_t k = 0; k < edge_count; ++k) {
                        if (edges[k].u == e.v && edges[k].v == e.u) {
                            edges[k] = edges[--edge_count];
                            cancelled = true;
                            break;
                        }
                    }
                    if (!cancelled) {
                        if (edge_count >= kMaxEdges) {
                            edge_overflow = true;
                            break;
                        }
                        edges[edge_count++] = e;
                    }
                }
                if (edge_overflow) {
                    break;
                }
            } else {
                surviving[surviving_count++] = f;
            }
        }

        if (edge_overflow || edge_count == 0 || surviving_count == 0 ||
            surviving_count + edge_count > kMaxFaces) {
            --vert_count;
            break;
        }

        for (uint32_t i = 0; i < surviving_count; ++i) {
            faces[i] = surviving[i];
        }
        face_count = surviving_count;
        for (uint32_t i = 0; i < edge_count; ++i) {
            faces[face_count++] = make_face(edges[i].u, edges[i].v, new_v_idx, interior);
        }
    }

    auto extract_barycentric = [&](const Face& f, Vec3& out_pa, Vec3& out_pb) noexcept {
        const Vec3 proj = f.normal * f.dist;
        const SupportPoint& v0 = verts[f.i0];
        const SupportPoint& v1 = verts[f.i1];
        const SupportPoint& v2 = verts[f.i2];
        const Vec3 bary = barycentric_triangle(proj, v0.p, v1.p, v2.p);
        out_pa = v0.a * bary.x + v1.a * bary.y + v2.a * bary.z;
        out_pb = v0.b * bary.x + v1.b * bary.y + v2.b * bary.z;
    };

    Vec3 out_normal = Vec3::unit_y();
    float pen = 0.0f;
    Vec3 pa = Vec3::zero();
    Vec3 pb = Vec3::zero();

    if (exact_face_converged) {
        out_normal = exact_face.normal;
        pen = std::max(exact_face.dist, 0.0f);
        extract_barycentric(exact_face, pa, pb);
    } else if (have_ub) {
        out_normal = best_ub_face.normal;
        pen = std::max(best_ub_sdist, 0.0f);
        if (best_ub_sdist - best_ub_face.dist > 1e-3f) {
            pa = best_ub_w.a;
            pb = best_ub_w.b;
        } else {
            extract_barycentric(best_ub_face, pa, pb);
        }
    } else {
        uint32_t best_idx = 0;
        for (uint32_t i = 1; i < face_count; ++i) {
            if (faces[i].dist < faces[best_idx].dist) {
                best_idx = i;
            }
        }
        const Face& win = faces[best_idx];
        out_normal = win.normal;
        pen = std::max(win.dist, 0.0f);
        extract_barycentric(win, pa, pb);
    }

    out_manifold.normal = out_normal;
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_gjk_epa(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                     const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                     ContactManifold& out_manifold) noexcept {
    GjkSimplex simplex;
    if (!gjk_intersect(a, pos_a, rot_a, b, pos_b, rot_b, simplex)) {
        return false;
    }
    return epa_penetration(a, pos_a, rot_a, b, pos_b, rot_b, simplex, out_manifold);
}

bool collide_capsule_sphere(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                            const ColliderShape& sphere, Vec3 pos_s,
                            ContactManifold& out_manifold) noexcept {
    const Vec3 axis = safe_normalize(rot_c.rotate(Vec3::unit_y()), Vec3::unit_y());
    const float s = std::clamp(dot(pos_s - pos_c, axis), -cap.half_height, cap.half_height);
    const Vec3 closest = pos_c + axis * s;

    const Vec3 diff = pos_s - closest;
    const float dist_sq = length_sq(diff);
    const float sum_r = cap.radius + sphere.radius;
    if (dist_sq > sum_r * sum_r) {
        return false;
    }

    const float dist = std::sqrt(dist_sq);
    Vec3 n = Vec3::unit_y();
    if (dist > 1e-6f) {
        n = diff / dist;
    } else {
        // Sphere center lies on capsule centerline: pick minimum-escape normal perpendicular to axis.
        Vec3 t1, t2;
        compute_basis(axis, t1, t2);
        n = t1;
    }
    const float pen = sum_r - dist;
    const Vec3 pa = closest + n * cap.radius;
    const Vec3 pb = pos_s - n * sphere.radius;

    out_manifold.normal = n;
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_capsule_capsule(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                             const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                             ContactManifold& out_manifold) noexcept {
    const Vec3 axis_a = rot_a.rotate(Vec3::unit_y());
    const Vec3 axis_b = rot_b.rotate(Vec3::unit_y());
    const Vec3 a0 = pos_a - axis_a * a.half_height;
    const Vec3 a1 = pos_a + axis_a * a.half_height;
    const Vec3 b0 = pos_b - axis_b * b.half_height;
    const Vec3 b1 = pos_b + axis_b * b.half_height;

    Vec3 ca, cb;
    closest_points_segments(a0, a1, b0, b1, ca, cb);

    const Vec3 diff = cb - ca;
    const float dist_sq = length_sq(diff);
    const float sum_r = a.radius + b.radius;
    if (dist_sq > sum_r * sum_r) {
        return false;
    }

    const float dist = std::sqrt(dist_sq);
    const Vec3 n = (dist > 1e-6f) ? (diff / dist) : safe_normalize(pos_b - pos_a, Vec3::unit_y());
    const float pen = sum_r - dist;
    const Vec3 pa = ca + n * a.radius;
    const Vec3 pb = cb - n * b.radius;

    out_manifold.normal = n;
    out_manifold.point_count = 1;
    out_manifold.points[0] = ContactPoint{
        .position = (pa + pb) * 0.5f,
        .point_a = pa,
        .point_b = pb,
        .penetration = pen,
        .feature_id = 0,
    };
    return true;
}

bool collide_capsule_box(const ColliderShape& cap, Vec3 pos_c, Quat rot_c,
                         const ColliderShape& box, Vec3 pos_b, Quat rot_b,
                         ContactManifold& out_manifold) noexcept {
    const Quat inv_bx = rot_b.conjugate();
    const Vec3 cap_axis_w = rot_c.rotate(Vec3::unit_y());
    const Vec3 wp0 = pos_c - cap_axis_w * cap.half_height;
    const Vec3 wp1 = pos_c + cap_axis_w * cap.half_height;

    const Vec3 lp0 = inv_bx.rotate(wp0 - pos_b);
    const Vec3 lp1 = inv_bx.rotate(wp1 - pos_b);
    const Vec3 d = lp1 - lp0;
    const Vec3 he = box.half_extents;

    auto eval_seg_box = [&](float t, Vec3& out_seg, Vec3& out_box) -> float {
        out_seg = lp0 + d * t;
        out_box = clamp(out_seg, -he, he);
        return length_sq(out_seg - out_box);
    };

    // Collect breakpoints in [0, 1] where S(t) crosses box face planes
    float ts[8];
    uint32_t tc = 0;
    ts[tc++] = 0.0f;
    ts[tc++] = 1.0f;
    for (int i = 0; i < 3; ++i) {
        if (std::abs(d[i]) > 1e-8f) {
            const float inv_d = 1.0f / d[i];
            const float t_lo = (-he[i] - lp0[i]) * inv_d;
            const float t_hi = ( he[i] - lp0[i]) * inv_d;
            if (t_lo > 1e-6f && t_lo < 1.0f - 1e-6f) ts[tc++] = t_lo;
            if (t_hi > 1e-6f && t_hi < 1.0f - 1e-6f) ts[tc++] = t_hi;
        }
    }
    for (uint32_t i = 1; i < tc; ++i) {
        const float key = ts[i];
        uint32_t j = i;
        while (j > 0 && ts[j - 1] > key) {
            ts[j] = ts[j - 1];
            --j;
        }
        ts[j] = key;
    }

    float best_t = 0.0f;
    Vec3 best_seg, best_box;
    float best_d2 = eval_seg_box(0.0f, best_seg, best_box);

    {
        Vec3 s1, b1;
        const float d2_1 = eval_seg_box(1.0f, s1, b1);
        if (d2_1 < best_d2) {
            best_d2 = d2_1;
            best_t = 1.0f;
            best_seg = s1;
            best_box = b1;
        }
    }

    for (uint32_t k = 0; k + 1 < tc; ++k) {
        const float t0 = ts[k];
        const float t1 = ts[k + 1];
        if (t1 - t0 <= 1e-6f) continue;

        const float t_mid = 0.5f * (t0 + t1);
        const Vec3 p_mid = lp0 + d * t_mid;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = 0; i < 3; ++i) {
            if (p_mid[i] < -he[i]) {
                num += (lp0[i] + he[i]) * d[i];
                den += d[i] * d[i];
            } else if (p_mid[i] > he[i]) {
                num += (lp0[i] - he[i]) * d[i];
                den += d[i] * d[i];
            }
        }
        const float t_cand = (den > 1e-12f) ? std::clamp(-num / den, t0, t1) : t_mid;
        Vec3 sc, bc;
        const float d2 = eval_seg_box(t_cand, sc, bc);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_t = t_cand;
            best_seg = sc;
            best_box = bc;
        }
    }

    if (best_d2 > cap.radius * cap.radius) {
        return false;
    }

    if (best_d2 > 1e-10f) {
        const float dist = std::sqrt(best_d2);
        const Vec3 n_local = (best_box - best_seg) / dist; // Capsule -> Box
        const Vec3 n_world = safe_normalize(rot_b.rotate(n_local), Vec3::unit_y());
        const Vec3 w_seg = wp0 + (wp1 - wp0) * best_t;
        const Vec3 pa = w_seg + n_world * cap.radius;
        const Vec3 pb = pos_b + rot_b.rotate(best_box);
        const float pen = cap.radius - dist;

        out_manifold.normal = n_world;
        out_manifold.point_count = 1;
        out_manifold.points[0] = ContactPoint{
            .position = (pa + pb) * 0.5f,
            .point_a = pa,
            .point_b = pb,
            .penetration = pen,
            .feature_id = 0,
        };
    } else {
        // Capsule centerline intersects interior of box: exact GJK + EPA fallback
        if (!collide_gjk_epa(cap, pos_c, rot_c, box, pos_b, rot_b, out_manifold)) {
            return false;
        }
    }

    // Augment horizontal Capsule-Box contact with 2-point support along capsule segment
    if (std::abs(dot(cap_axis_w, out_manifold.normal)) <= 0.15f) {
        const Vec3 c_ends[2]{wp0, wp1};
        ContactPoint extra[2]{};
        uint32_t count = 0;
        for (uint32_t i = 0; i < 2; ++i) {
            const Vec3 lc = inv_bx.rotate(c_ends[i] - pos_b);
            const Vec3 clamped = clamp(lc, -he, he);
            const Vec3 wb = pos_b + rot_b.rotate(clamped);
            const Vec3 diff = wb - c_ends[i];
            const float proj = dot(diff, out_manifold.normal);
            const Vec3 wa = c_ends[i] + out_manifold.normal * cap.radius;
            const float pen = cap.radius - proj;
            if (pen > -0.002f &&
                length_sq(wb - (c_ends[i] + out_manifold.normal * proj)) <= cap.radius * cap.radius * 1.1f) {
                extra[count++] = ContactPoint{
                    .position = (wa + wb) * 0.5f,
                    .point_a = wa,
                    .point_b = wb,
                    .penetration = std::max(pen, 0.0f),
                    .feature_id = i,
                };
            }
        }
        if (count == 2) {
            out_manifold.point_count = 2;
            out_manifold.points[0] = extra[0];
            out_manifold.points[1] = extra[1];
        }
    }

    return true;
}

bool compute_contact_manifold(const ColliderShape& a, Vec3 pos_a, Quat rot_a,
                              const ColliderShape& b, Vec3 pos_b, Quat rot_b,
                              ContactManifold& out_manifold) noexcept {
    // Handle Plane combinations first (Plane-Plane has no dynamic collision)
    if (a.type == ecs::ShapeType::Plane && b.type == ecs::ShapeType::Plane) {
        return false;
    }
    if (b.type == ecs::ShapeType::Plane) {
        switch (a.type) {
        case ecs::ShapeType::Sphere:
            return collide_sphere_plane(a, pos_a, b, pos_b, rot_b, out_manifold);
        case ecs::ShapeType::Box:
            return collide_box_plane(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
        case ecs::ShapeType::Capsule:
            return collide_capsule_plane(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
        default:
            return false;
        }
    }
    if (a.type == ecs::ShapeType::Plane) {
        if (compute_contact_manifold(b, pos_b, rot_b, a, pos_a, rot_a, out_manifold)) {
            flip_manifold(out_manifold);
            return true;
        }
        return false;
    }

    // Handle Heightfield combinations (Heightfield-Heightfield has no dynamic collision)
    if (a.type == ecs::ShapeType::Heightfield && b.type == ecs::ShapeType::Heightfield) {
        return false;
    }
    if (b.type == ecs::ShapeType::Heightfield) {
        if (!b.heightfield || !b.heightfield->is_valid()) return false;
        switch (a.type) {
        case ecs::ShapeType::Sphere:
            return collide_sphere_heightfield(a, pos_a, *b.heightfield, pos_b, out_manifold);
        case ecs::ShapeType::Box:
            return collide_box_heightfield(a, pos_a, rot_a, *b.heightfield, pos_b, out_manifold);
        case ecs::ShapeType::Capsule:
            return collide_capsule_heightfield(a, pos_a, rot_a, *b.heightfield, pos_b, out_manifold);
        default:
            return false;
        }
    }
    if (a.type == ecs::ShapeType::Heightfield) {
        if (compute_contact_manifold(b, pos_b, rot_b, a, pos_a, rot_a, out_manifold)) {
            flip_manifold(out_manifold);
            return true;
        }
        return false;
    }

    // Analytic fast paths for all finite convex shape pairs
    if (a.type == ecs::ShapeType::Sphere && b.type == ecs::ShapeType::Sphere) {
        return collide_sphere_sphere(a, pos_a, b, pos_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Sphere && b.type == ecs::ShapeType::Box) {
        return collide_sphere_box(a, pos_a, b, pos_b, rot_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Box && b.type == ecs::ShapeType::Sphere) {
        if (collide_sphere_box(b, pos_b, a, pos_a, rot_a, out_manifold)) {
            flip_manifold(out_manifold);
            return true;
        }
        return false;
    }
    if (a.type == ecs::ShapeType::Box && b.type == ecs::ShapeType::Box) {
        return collide_box_box(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Capsule && b.type == ecs::ShapeType::Sphere) {
        return collide_capsule_sphere(a, pos_a, rot_a, b, pos_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Sphere && b.type == ecs::ShapeType::Capsule) {
        if (collide_capsule_sphere(b, pos_b, rot_b, a, pos_a, out_manifold)) {
            flip_manifold(out_manifold);
            return true;
        }
        return false;
    }
    if (a.type == ecs::ShapeType::Capsule && b.type == ecs::ShapeType::Capsule) {
        return collide_capsule_capsule(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Capsule && b.type == ecs::ShapeType::Box) {
        return collide_capsule_box(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
    }
    if (a.type == ecs::ShapeType::Box && b.type == ecs::ShapeType::Capsule) {
        if (collide_capsule_box(b, pos_b, rot_b, a, pos_a, rot_a, out_manifold)) {
            flip_manifold(out_manifold);
            return true;
        }
        return false;
    }

    return collide_gjk_epa(a, pos_a, rot_a, b, pos_b, rot_b, out_manifold);
}

} // namespace stratum::physics
