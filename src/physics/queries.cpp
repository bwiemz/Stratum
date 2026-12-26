#include "stratum/physics/queries.hpp"
#include "stratum/physics/heightfield.hpp"
#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stratum::physics {

namespace {

Vec3 safe_norm(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

bool passes_filter(const PhysicsWorld& world,
                   const PhysicsWorld::QueryBodyView& view,
                   const QueryFilter& filter) noexcept {
    if (view.handle == filter.ignore_body || view.handle == filter.ignore_body_secondary) {
        return false;
    }
    if (view.is_trigger && !filter.include_triggers) {
        return false;
    }
    if ((view.collision_layer & filter.layer_mask) == 0u) {
        return false;
    }
    if (filter.query_layer != 0u && (filter.query_layer & view.collision_mask) == 0u) {
        return false;
    }
    if (filter.ignore_static && view.type == ecs::BodyType::Static) {
        return false;
    }
    if (filter.ignore_dynamic && view.type == ecs::BodyType::Dynamic) {
        return false;
    }
    if (filter.ignore_kinematic && view.type == ecs::BodyType::Kinematic) {
        return false;
    }
    if (filter.respect_joint_non_colliding && filter.ignore_body != kInvalidBody &&
        world.are_joint_non_colliding_handles(filter.ignore_body, view.handle)) {
        return false;
    }
    return true;
}

bool ray_sphere_q(Vec3 origin, Vec3 dir, float max_t, Vec3 center, float radius,
                  float& out_t, Vec3& out_normal) noexcept {
    const Vec3 m = origin - center;
    const float b = dot(m, dir);
    const float c = dot(m, m) - radius * radius;
    if (c > 0.0f && b > 0.0f) {
        return false;
    }
    const float disc = b * b - c;
    if (disc < 0.0f) {
        return false;
    }
    float t = -b - std::sqrt(disc);
    if (t < 0.0f) {
        t = 0.0f;
    }
    if (t > max_t) {
        return false;
    }
    out_t = t;
    out_normal = safe_norm((origin + dir * t) - center, -dir);
    return true;
}

bool ray_box_q(Vec3 origin, Vec3 dir, float max_t, Vec3 center, Quat rot, Vec3 he,
               float& out_t, Vec3& out_normal) noexcept {
    const Quat inv_rot = rot.conjugate();
    const Vec3 lo = inv_rot.rotate(origin - center);
    const Vec3 ld = inv_rot.rotate(dir);

    float tmin = 0.0f;
    float tmax = max_t;
    int hit_axis = -1;
    float hit_sign = 1.0f;

    for (int i = 0; i < 3; ++i) {
        const float o = lo[i];
        const float d = ld[i];
        if (std::abs(d) <= 1e-12f) {
            if (o < -he[i] || o > he[i]) {
                return false;
            }
        } else {
            const float inv_d = 1.0f / d;
            float t1 = (-he[i] - o) * inv_d;
            float t2 = (he[i] - o) * inv_d;
            float s1 = -1.0f;
            if (t1 > t2) {
                std::swap(t1, t2);
                s1 = 1.0f;
            }
            if (t1 > tmin) {
                tmin = t1;
                hit_axis = i;
                hit_sign = s1;
            }
            tmax = std::min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }

    if (tmin < 0.0f || tmin > max_t) {
        return false;
    }

    Vec3 n_local(0.0f, 0.0f, 0.0f);
    if (hit_axis >= 0) {
        n_local[hit_axis] = hit_sign;
    } else {
        float min_d = std::numeric_limits<float>::max();
        for (int i = 0; i < 3; ++i) {
            const float dist = he[i] - std::abs(lo[i]);
            if (dist < min_d) {
                min_d = dist;
                n_local = Vec3(0.0f, 0.0f, 0.0f);
                n_local[i] = (lo[i] >= 0.0f) ? 1.0f : -1.0f;
            }
        }
    }
    out_t = tmin;
    out_normal = safe_norm(rot.rotate(n_local), -dir);
    return true;
}

bool ray_capsule_q(Vec3 origin, Vec3 dir, float max_t, Vec3 center, Quat rot,
                   float radius, float half_height,
                   float& out_t, Vec3& out_normal) noexcept {
    const Quat inv_rot = rot.conjugate();
    const Vec3 lo = inv_rot.rotate(origin - center);
    const Vec3 ld = inv_rot.rotate(dir);

    float best_t = max_t + 1.0f;
    Vec3 best_n_local = Vec3::unit_y();
    bool hit = false;

    const float a = ld.x * ld.x + ld.z * ld.z;
    const float b = lo.x * ld.x + lo.z * ld.z;
    const float c = lo.x * lo.x + lo.z * lo.z - radius * radius;
    if (a > 1e-12f) {
        const float disc = b * b - a * c;
        if (disc >= 0.0f) {
            const float t = (-b - std::sqrt(disc)) / a;
            if (t >= 0.0f && t <= max_t && t < best_t) {
                const float y_hit = lo.y + ld.y * t;
                if (std::abs(y_hit) <= half_height) {
                    best_t = t;
                    best_n_local = safe_norm(Vec3(lo.x + ld.x * t, 0.0f, lo.z + ld.z * t));
                    hit = true;
                }
            }
        }
    }

    for (int cap = 0; cap < 2; ++cap) {
        const float cy = (cap == 0) ? -half_height : half_height;
        float ct = 0.0f;
        Vec3 cn;
        if (ray_sphere_q(lo, ld, std::min(max_t, best_t), Vec3(0.0f, cy, 0.0f), radius, ct, cn)) {
            if (ct < best_t) {
                best_t = ct;
                best_n_local = cn;
                hit = true;
            }
        }
    }

    if (!hit) {
        return false;
    }
    out_t = best_t;
    out_normal = safe_norm(rot.rotate(best_n_local), -dir);
    return true;
}

// --- Exact Closest-Point on Simplex (1..4 vertices) for GJK Raycast ---

struct SweepSupport {
    Vec3 p{0.0f, 0.0f, 0.0f}; // b - a in Minkowski difference C = B - A0
    Vec3 a{0.0f, 0.0f, 0.0f}; // witness on moving shape A0
    Vec3 b{0.0f, 0.0f, 0.0f}; // witness on target shape B
};

struct SweepSimplex {
    SweepSupport pts[4]{};
    uint32_t count = 0;
};

SweepSupport support_a_minus_b(const ColliderShape& shape_a, Vec3 pos_a, Quat rot_a,
                               const ColliderShape& shape_b, Vec3 pos_b, Quat rot_b,
                               Vec3 dir) noexcept {
    const Vec3 wa = support_world(shape_a, pos_a, rot_a, dir);
    const Vec3 wb = support_world(shape_b, pos_b, rot_b, -dir);
    return SweepSupport{wa - wb, wa, wb};
}

Vec3 closest_point_on_simplex(SweepSimplex& s, Vec3 p, float out_w[4]) noexcept;

// Exact GJK closest-point distance between two convex shapes A and B.
// Returns true if separated (out_dist > 0, out_normal points outward from B toward A),
// or false if overlapping/touching (out_dist == 0).
bool gjk_distance(const ColliderShape& shape_a, Vec3 pos_a, Quat rot_a,
                  const ColliderShape& shape_b, Vec3 pos_b, Quat rot_b,
                  float& out_dist, Vec3& out_point_a, Vec3& out_point_b, Vec3& out_normal) noexcept {
    Vec3 init_dir = pos_b - pos_a;
    if (length_sq(init_dir) <= 1e-12f) {
        init_dir = Vec3::unit_x();
    }

    SweepSimplex simplex{};
    simplex.pts[0] = support_a_minus_b(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, init_dir);
    simplex.count = 1;
    float weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
    Vec3 y = simplex.pts[0].p;

    constexpr int kMaxGjkIters = 24;
    for (int iter = 0; iter < kMaxGjkIters; ++iter) {
        const float d2 = length_sq(y);
        if (d2 <= 1e-12f) {
            out_dist = 0.0f;
            return false;
        }

        const Vec3 search_dir = -y;
        const SweepSupport p = support_a_minus_b(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, search_dir);

        // Frank-Wolfe duality gap: y·(y - p) >= 0; strictly relative to d2 so small distances never exit early
        const float gap = d2 - dot(y, p.p);
        if (gap <= 1e-5f * d2) {
            break;
        }

        bool dup = false;
        for (uint32_t i = 0; i < simplex.count; ++i) {
            if (length_sq(simplex.pts[i].p - p.p) <= 1e-10f) {
                dup = true;
                break;
            }
        }
        if (dup) {
            break;
        }

        if (simplex.count < 4) {
            simplex.pts[simplex.count++] = p;
        } else {
            break;
        }

        y = closest_point_on_simplex(simplex, Vec3::zero(), weights);
        if (simplex.count == 4 && length_sq(y) <= 1e-10f) {
            out_dist = 0.0f;
            return false;
        }
    }

    const float d2 = length_sq(y);
    if (d2 <= 1e-12f) {
        out_dist = 0.0f;
        return false;
    }

    out_dist = std::sqrt(d2);
    out_normal = y * (1.0f / out_dist); // Points from B toward A (outward normal of B)
    Vec3 pa = Vec3::zero();
    Vec3 pb = Vec3::zero();
    for (uint32_t i = 0; i < simplex.count; ++i) {
        pa += simplex.pts[i].a * weights[i];
        pb += simplex.pts[i].b * weights[i];
    }
    out_point_a = pa;
    out_point_b = pb;
    return true;
}

Vec3 closest_point_segment(const SweepSupport& sa, const SweepSupport& sb,
                           Vec3 p, SweepSimplex& out_s, float out_w[4]) noexcept {
    const Vec3 a = sa.p;
    const Vec3 b = sb.p;
    const Vec3 ab = b - a;
    const double ab_len_sq =
        static_cast<double>(ab.x) * ab.x +
        static_cast<double>(ab.y) * ab.y +
        static_cast<double>(ab.z) * ab.z;
    if (ab_len_sq <= 1e-18) {
        out_s.pts[0] = sa;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return a;
    }
    const Vec3 ap = p - a;
    const double dot_ap_ab =
        static_cast<double>(ap.x) * ab.x +
        static_cast<double>(ap.y) * ab.y +
        static_cast<double>(ap.z) * ab.z;
    const double t = dot_ap_ab / ab_len_sq;
    if (t <= 0.0) {
        out_s.pts[0] = sa;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return a;
    }
    if (t >= 1.0) {
        out_s.pts[0] = sb;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return b;
    }
    const float tf = static_cast<float>(t);
    out_s.pts[0] = sa;
    out_s.pts[1] = sb;
    out_s.count = 2;
    out_w[0] = 1.0f - tf;
    out_w[1] = tf;
    return a + ab * tf;
}

Vec3 closest_point_triangle_edges_fallback(const SweepSupport& sa, const SweepSupport& sb,
                                           const SweepSupport& sc, Vec3 p,
                                           SweepSimplex& out_s, float out_w[4]) noexcept {
    SweepSimplex s0{}, s1{}, s2{};
    float w0[4]{}, w1[4]{}, w2[4]{};
    const Vec3 q0 = closest_point_segment(sa, sb, p, s0, w0);
    const Vec3 q1 = closest_point_segment(sb, sc, p, s1, w1);
    const Vec3 q2 = closest_point_segment(sc, sa, p, s2, w2);

    const float d0 = length_sq(p - q0);
    const float d1 = length_sq(p - q1);
    const float d2 = length_sq(p - q2);

    if (d0 <= d1 && d0 <= d2) {
        out_s = s0;
        for (int i = 0; i < 4; ++i) out_w[i] = w0[i];
        return q0;
    }
    if (d1 <= d2) {
        out_s = s1;
        for (int i = 0; i < 4; ++i) out_w[i] = w1[i];
        return q1;
    }
    out_s = s2;
    for (int i = 0; i < 4; ++i) out_w[i] = w2[i];
    return q2;
}

Vec3 closest_point_triangle(const SweepSupport& sa, const SweepSupport& sb, const SweepSupport& sc,
                            Vec3 p, SweepSimplex& out_s, float out_w[4]) noexcept {
    auto dot_d = [](Vec3 u, Vec3 v) noexcept -> double {
        return static_cast<double>(u.x) * v.x +
               static_cast<double>(u.y) * v.y +
               static_cast<double>(u.z) * v.z;
    };

    const Vec3 a = sa.p;
    const Vec3 b = sb.p;
    const Vec3 c = sc.p;
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;

    // Guard degenerate / nearly collinear triangles so Voronoi determinants never suffer cancellation
    const Vec3 tri_n = cross(ab, ac);
    const double area2_sq = dot_d(tri_n, tri_n);
    const double scale_sq = std::max(1.0, dot_d(ab, ab) * dot_d(ac, ac));
    if (area2_sq <= 1e-12 * scale_sq) {
        return closest_point_triangle_edges_fallback(sa, sb, sc, p, out_s, out_w);
    }

    const Vec3 ap = p - a;
    const double d1 = dot_d(ab, ap);
    const double d2 = dot_d(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        out_s.pts[0] = sa;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return a;
    }

    const Vec3 bp = p - b;
    const double d3 = dot_d(ab, bp);
    const double d4 = dot_d(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        out_s.pts[0] = sb;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return b;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const float v = (denom > 1e-15) ? static_cast<float>(d1 / denom) : 0.0f;
        out_s.pts[0] = sa;
        out_s.pts[1] = sb;
        out_s.count = 2;
        out_w[0] = 1.0f - v;
        out_w[1] = v;
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const double d5 = dot_d(ab, cp);
    const double d6 = dot_d(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        out_s.pts[0] = sc;
        out_s.count = 1;
        out_w[0] = 1.0f;
        return c;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const float w = (denom > 1e-15) ? static_cast<float>(d2 / denom) : 0.0f;
        out_s.pts[0] = sa;
        out_s.pts[1] = sc;
        out_s.count = 2;
        out_w[0] = 1.0f - w;
        out_w[1] = w;
        return a + ac * w;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double num = d4 - d3;
        const double denom = num + (d5 - d6);
        const float w = (denom > 1e-15) ? static_cast<float>(num / denom) : 0.0f;
        out_s.pts[0] = sb;
        out_s.pts[1] = sc;
        out_s.count = 2;
        out_w[0] = 1.0f - w;
        out_w[1] = w;
        return b + (c - b) * w;
    }

    const double sum = va + vb + vc;
    if (sum <= 1e-15 || va < -1e-12 || vb < -1e-12 || vc < -1e-12) {
        return closest_point_triangle_edges_fallback(sa, sb, sc, p, out_s, out_w);
    }
    const double inv_sum = 1.0 / sum;
    const float v = static_cast<float>(std::clamp(vb * inv_sum, 0.0, 1.0));
    const float w = static_cast<float>(std::clamp(vc * inv_sum, 0.0, 1.0));
    const float u = std::max(0.0f, 1.0f - v - w);
    out_s.pts[0] = sa;
    out_s.pts[1] = sb;
    out_s.pts[2] = sc;
    out_s.count = 3;
    out_w[0] = u;
    out_w[1] = v;
    out_w[2] = w;
    return a * u + b * v + c * w;
}

Vec3 closest_point_on_simplex(SweepSimplex& s, Vec3 p, float out_w[4]) noexcept {
    if (s.count == 1) {
        out_w[0] = 1.0f;
        return s.pts[0].p;
    }

    if (s.count == 2) {
        const SweepSupport sa = s.pts[0];
        const SweepSupport sb = s.pts[1];
        return closest_point_segment(sa, sb, p, s, out_w);
    }

    if (s.count == 3) {
        const SweepSupport sa = s.pts[0];
        const SweepSupport sb = s.pts[1];
        const SweepSupport sc = s.pts[2];
        return closest_point_triangle(sa, sb, sc, p, s, out_w);
    }

    // 4-vertex tetrahedron
    const SweepSupport sa = s.pts[0];
    const SweepSupport sb = s.pts[1];
    const SweepSupport sc = s.pts[2];
    const SweepSupport sd = s.pts[3];

    auto point_outside_face = [](Vec3 q, Vec3 p0, Vec3 p1, Vec3 p2, Vec3 opp) noexcept -> bool {
        const double ux = static_cast<double>(p1.x) - p0.x;
        const double uy = static_cast<double>(p1.y) - p0.y;
        const double uz = static_cast<double>(p1.z) - p0.z;
        const double vx = static_cast<double>(p2.x) - p0.x;
        const double vy = static_cast<double>(p2.y) - p0.y;
        const double vz = static_cast<double>(p2.z) - p0.z;
        const double nx = uy * vz - uz * vy;
        const double ny = uz * vx - ux * vz;
        const double nz = ux * vy - uy * vx;
        const double opp_side = nx * (static_cast<double>(opp.x) - p0.x) +
                                ny * (static_cast<double>(opp.y) - p0.y) +
                                nz * (static_cast<double>(opp.z) - p0.z);
        const double q_side = nx * (static_cast<double>(q.x) - p0.x) +
                              ny * (static_cast<double>(q.y) - p0.y) +
                              nz * (static_cast<double>(q.z) - p0.z);
        const double n_len_sq = nx * nx + ny * ny + nz * nz;
        if (n_len_sq <= 1e-24 || std::abs(opp_side) <= 1e-12 * std::sqrt(n_len_sq)) {
            return true; // Degenerate tetrahedron: always reduce to face
        }
        return (q_side * opp_side) < 0.0;
    };

    float best_d2 = std::numeric_limits<float>::max();
    Vec3 best_q = p;
    SweepSimplex best_s = s;
    float best_w[4]{0.25f, 0.25f, 0.25f, 0.25f};
    bool outside_any = false;

    const SweepSupport faces[4][3] = {
        {sa, sb, sc},
        {sa, sc, sd},
        {sa, sd, sb},
        {sb, sd, sc}
    };
    const Vec3 opps[4] = {sd.p, sb.p, sc.p, sa.p};

    for (int f = 0; f < 4; ++f) {
        if (point_outside_face(p, faces[f][0].p, faces[f][1].p, faces[f][2].p, opps[f])) {
            outside_any = true;
            SweepSimplex cand_s{};
            float cand_w[4]{};
            const Vec3 q = closest_point_triangle(faces[f][0], faces[f][1], faces[f][2], p, cand_s, cand_w);
            const float d2 = length_sq(p - q);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_q = q;
                best_s = cand_s;
                for (int k = 0; k < 4; ++k) best_w[k] = cand_w[k];
            }
        }
    }

    if (outside_any) {
        s = best_s;
        for (int k = 0; k < 4; ++k) out_w[k] = best_w[k];
        return best_q;
    }

    // Point p lies inside the tetrahedron: compute exact barycentric coordinates for witness reconstruction
    const Vec3 v0 = sb.p - sa.p;
    const Vec3 v1 = sc.p - sa.p;
    const Vec3 v2 = sd.p - sa.p;
    const float det = dot(v0, cross(v1, v2));
    if (std::abs(det) > 1e-12f) {
        const float inv_det = 1.0f / det;
        const Vec3 vp = p - sa.p;
        const float wb = std::clamp(dot(vp, cross(v1, v2)) * inv_det, 0.0f, 1.0f);
        const float wc = std::clamp(dot(v0, cross(vp, v2)) * inv_det, 0.0f, 1.0f);
        const float wd = std::clamp(dot(v0, cross(v1, vp)) * inv_det, 0.0f, 1.0f);
        const float wa = std::clamp(1.0f - wb - wc - wd, 0.0f, 1.0f);
        const float sum = wa + wb + wc + wd;
        const float inv_s = (sum > 1e-12f) ? (1.0f / sum) : 0.25f;
        out_w[0] = wa * inv_s;
        out_w[1] = wb * inv_s;
        out_w[2] = wc * inv_s;
        out_w[3] = wd * inv_s;
    } else {
        out_w[0] = out_w[1] = out_w[2] = out_w[3] = 0.25f;
    }
    return p;
}

template <typename HitVec>
void overlap_shape_impl(const PhysicsWorld& world,
                        const ColliderShape& shape,
                        Vec3 pos,
                        Quat rot,
                        const QueryFilter& filter,
                        HitVec& out_hits) {
    out_hits.clear();
    const Quat norm_rot = rot.normalized();
    const bool query_is_plane = (shape.type == ecs::ShapeType::Plane);
    const AABB query_aabb = query_is_plane
        ? AABB{Vec3(-1e18f), Vec3(1e18f)}
        : compute_shape_aabb(shape, pos, norm_rot);

    auto test_slot = [&](uint32_t slot_idx) {
        PhysicsWorld::QueryBodyView view{};
        if (!world.query_body_by_slot(slot_idx, view)) {
            return;
        }
        if (!passes_filter(world, view, filter)) {
            return;
        }
        if (!query_is_plane && view.collider.type != ecs::ShapeType::Plane) {
            if (!query_aabb.intersects(view.tight_aabb)) {
                return;
            }
        }
        ContactManifold cm{};
        if (!compute_contact_manifold(shape, pos, norm_rot,
                                      view.collider, view.position, view.rotation, cm)) {
            return;
        }
        uint32_t best_pi = 0;
        for (uint32_t pi = 1; pi < cm.point_count; ++pi) {
            if (cm.points[pi].penetration > cm.points[best_pi].penetration) {
                best_pi = pi;
            }
        }
        OverlapHit hit{};
        hit.body_handle = view.handle;
        hit.entity = view.entity;
        // Flip normal so it points outward from hit body toward query shape
        hit.normal = safe_norm(-cm.normal);
        hit.point = cm.points[best_pi].point_b;
        hit.penetration = cm.points[best_pi].penetration;
        hit.is_trigger = view.is_trigger;
        out_hits.push_back(hit);
    };

    world.bvh().query_aabb(query_aabb, [&](uint32_t slot_idx) {
        test_slot(slot_idx);
        return true;
    });

    if (!query_is_plane) {
        for (uint32_t p_slot : world.plane_slot_indices()) {
            test_slot(p_slot);
        }
    }

    std::sort(out_hits.begin(), out_hits.end(),
              [](const OverlapHit& a, const OverlapHit& b) noexcept {
                  return a.body_handle < b.body_handle;
              });
}

} // namespace

bool sweep_shape_against_shape(const ColliderShape& moving_shape,
                               Vec3 start_pos,
                               Quat moving_rot,
                               Vec3 unit_dir,
                               float max_dist,
                               const ColliderShape& target_shape,
                               Vec3 target_pos,
                               Quat target_rot,
                               float max_toi,
                               float& out_toi,
                               Vec3& out_point,
                               Vec3& out_normal,
                               bool& out_started_overlapping) noexcept {
    if (max_dist <= 1e-8f || max_toi < 0.0f ||
        moving_shape.type == ecs::ShapeType::Plane ||
        moving_shape.type == ecs::ShapeType::Heightfield) {
        return false;
    }

    const Quat norm_mrot = moving_rot.normalized();
    const Quat norm_trot = target_rot.normalized();

    // 0. Exact convex sweep against Heightfield
    if (target_shape.type == ecs::ShapeType::Heightfield) {
        if (!target_shape.heightfield || !target_shape.heightfield->is_valid()) {
            return false;
        }
        return sweep_shape_against_heightfield(
            moving_shape, start_pos, norm_mrot, unit_dir, max_dist,
            *target_shape.heightfield, target_pos, max_toi,
            out_toi, out_point, out_normal, out_started_overlapping);
    }

    // 1. Analytic exact sweep against infinite plane
    if (target_shape.type == ecs::ShapeType::Plane) {
        Vec3 pn;
        float pd = 0.0f;
        compute_world_plane(target_shape, target_pos, norm_trot, pn, pd);
        const Vec3 sup = support_world(moving_shape, start_pos, norm_mrot, -pn);
        const float signed_dist = dot(pn, sup) - pd;
        const float denom = dot(pn, unit_dir);

        if (signed_dist < -2e-4f) {
            out_started_overlapping = true;
            out_toi = 0.0f;
            out_normal = pn;
            out_point = sup - pn * signed_dist;
            return true;
        }
        if (signed_dist <= 2e-4f) {
            if (denom < -1e-6f) {
                out_started_overlapping = false;
                out_toi = 0.0f;
                out_normal = pn;
                out_point = sup;
                return true;
            }
            return false;
        }
        if (denom >= -1e-8f) {
            return false;
        }
        const float dist = signed_dist / (-denom);
        const float toi = dist / max_dist;
        if (toi < 0.0f || toi > max_toi) {
            return false;
        }
        out_started_overlapping = false;
        out_toi = toi;
        out_normal = pn;
        out_point = sup + unit_dir * dist;
        return true;
    }

    // 2. Analytic fast path for Sphere vs Sphere
    if (moving_shape.type == ecs::ShapeType::Sphere && target_shape.type == ecs::ShapeType::Sphere) {
        const float r_sum = std::max(moving_shape.radius, 0.0f) + std::max(target_shape.radius, 0.0f);
        const Vec3 m = start_pos - target_pos;
        const float c = dot(m, m) - r_sum * r_sum;
        const float b = dot(m, unit_dir);
        if (c < 0.0f) {
            const float dist_centers = std::sqrt(std::max(dot(m, m), 0.0f));
            const float pen = r_sum - dist_centers;
            const Vec3 out_n = safe_norm(m, -unit_dir);
            if (pen <= 2e-4f && dot(out_n, unit_dir) > 1e-4f) {
                return false;
            }
            out_started_overlapping = (pen > 2e-4f);
            out_toi = 0.0f;
            out_normal = out_n;
            out_point = target_pos + out_n * target_shape.radius;
            return true;
        }
        if (b >= 0.0f) {
            return false;
        }
        const float disc = b * b - c;
        if (disc < 0.0f) {
            return false;
        }
        const float dist = -b - std::sqrt(disc);
        if (dist < 0.0f) {
            return false;
        }
        const float toi = dist / max_dist;
        if (toi > max_toi) {
            return false;
        }
        const Vec3 hit_center = start_pos + unit_dir * dist;
        const Vec3 out_n = safe_norm(hit_center - target_pos, -unit_dir);
        out_started_overlapping = false;
        out_toi = toi;
        out_normal = out_n;
        out_point = target_pos + out_n * target_shape.radius;
        return true;
    }

    // 3. Initial overlap check via narrowphase
    {
        ContactManifold cm{};
        if (compute_contact_manifold(moving_shape, start_pos, norm_mrot,
                                     target_shape, target_pos, norm_trot, cm)) {
            uint32_t best_pi = 0;
            for (uint32_t pi = 1; pi < cm.point_count; ++pi) {
                if (cm.points[pi].penetration > cm.points[best_pi].penetration) {
                    best_pi = pi;
                }
            }
            const float pen = cm.points[best_pi].penetration;
            const Vec3 out_n = safe_norm(-cm.normal, -unit_dir);
            if (pen > 2e-4f || dot(out_n, unit_dir) <= 1e-4f) {
                out_started_overlapping = (pen > 2e-4f);
                out_toi = 0.0f;
                out_normal = out_n;
                out_point = cm.points[best_pi].point_b;
                return true;
            }
            // Grazing touch moving strictly away -> no sweep collision
            return false;
        }
    }

    // 4. Exact GJK Distance + Bilateral Conservative Advancement (<= 24 iters, tol 1e-4f)
    // Mathematically guaranteed lower-bound advancement (zero thin-wall overshoot, exact flat-face convergence).
    float t = 0.0f;
    const float max_d = max_dist * max_toi;
    Vec3 last_normal = safe_norm(-unit_dir);
    Vec3 last_point_b = target_pos;
    bool have_hit_info = false;

    constexpr float kTol = 1e-4f;
    constexpr int kMaxCaIters = 24;

    for (int ca = 0; ca < kMaxCaIters; ++ca) {
        const Vec3 cur_pos = start_pos + unit_dir * t;
        float dist = 0.0f;
        Vec3 pt_a{};
        Vec3 pt_b{};
        Vec3 sep_n{};
        const bool separated = gjk_distance(moving_shape, cur_pos, norm_mrot,
                                            target_shape, target_pos, norm_trot,
                                            dist, pt_a, pt_b, sep_n);
        if (!separated || dist <= kTol) {
            out_started_overlapping = false;
            out_toi = std::clamp(t / max_dist, 0.0f, max_toi);
            if (separated && dist > 1e-6f) {
                out_normal = sep_n;
                out_point = pt_b;
            } else if (have_hit_info) {
                out_normal = last_normal;
                out_point = last_point_b;
            } else {
                ContactManifold cm{};
                if (compute_contact_manifold(moving_shape, cur_pos + unit_dir * 1e-3f, norm_mrot,
                                             target_shape, target_pos, norm_trot, cm)) {
                    out_normal = safe_norm(-cm.normal, -unit_dir);
                    out_point = cm.points[0].point_b;
                } else {
                    out_normal = safe_norm(-unit_dir);
                    out_point = pt_b;
                }
            }
            return true;
        }

        last_normal = sep_n;
        last_point_b = pt_b;
        have_hit_info = true;

        // sep_n points from target B toward moving A; closing speed is -dot(sep_n, unit_dir)
        const float vn = dot(sep_n, unit_dir);
        if (vn >= -1e-7f) {
            // Moving parallel or away from exact separating plane -> guaranteed miss
            return false;
        }

        const float advance = dist / (-vn);
        if (t + advance > max_d + 1e-5f) {
            return false;
        }
        t = std::min(t + advance, max_d);
    }

    // Final distance check after max CA iterations
    {
        const Vec3 cur_pos = start_pos + unit_dir * t;
        float dist = 0.0f;
        Vec3 pt_a{};
        Vec3 pt_b{};
        Vec3 sep_n{};
        const bool separated = gjk_distance(moving_shape, cur_pos, norm_mrot,
                                            target_shape, target_pos, norm_trot,
                                            dist, pt_a, pt_b, sep_n);
        if (!separated || dist <= 5.0f * kTol) {
            out_started_overlapping = false;
            out_toi = std::clamp(t / max_dist, 0.0f, max_toi);
            out_normal = (separated && dist > 1e-6f) ? sep_n : last_normal;
            out_point = (separated && dist > 1e-6f) ? pt_b : last_point_b;
            return true;
        }
    }
    return false;
}

void overlap_shape(const PhysicsWorld& world,
                   const ColliderShape& shape,
                   Vec3 pos,
                   Quat rot,
                   const QueryFilter& filter,
                   std::vector<OverlapHit>& out_hits) {
    overlap_shape_impl(world, shape, pos, rot, filter, out_hits);
}

void overlap_shape(const PhysicsWorld& world,
                   const ColliderShape& shape,
                   Vec3 pos,
                   Quat rot,
                   const QueryFilter& filter,
                   detail::PhysicsVector<OverlapHit>& out_hits) {
    overlap_shape_impl(world, shape, pos, rot, filter, out_hits);
}

SweepHit sweep_shape(const PhysicsWorld& world,
                     const ColliderShape& shape,
                     Vec3 start_pos,
                     Quat rot,
                     Vec3 dir,
                     float max_dist,
                     const QueryFilter& filter) {
    SweepHit best{};
    const float dir_len_sq = length_sq(dir);
    if (dir_len_sq <= 1e-16f || max_dist <= 0.0f || !std::isfinite(max_dist) ||
        shape.type == ecs::ShapeType::Plane || shape.type == ecs::ShapeType::Heightfield) {
        return best;
    }

    const Vec3 unit_dir = dir * (1.0f / std::sqrt(dir_len_sq));
    const Quat norm_rot = rot.normalized();
    const AABB start_aabb = compute_shape_aabb(shape, start_pos, norm_rot);
    const AABB end_aabb = compute_shape_aabb(shape, start_pos + unit_dir * max_dist, norm_rot);
    AABB swept_aabb = start_aabb;
    swept_aabb.merge(end_aabb);
    swept_aabb.expand(1e-3f);

    float best_toi = 1.0f;

    auto test_slot = [&](uint32_t slot_idx) {
        PhysicsWorld::QueryBodyView view{};
        if (!world.query_body_by_slot(slot_idx, view)) {
            return;
        }
        if (!passes_filter(world, view, filter)) {
            return;
        }
        if (view.collider.type != ecs::ShapeType::Plane && !swept_aabb.intersects(view.tight_aabb)) {
            return;
        }

        float toi = 1.0f;
        Vec3 hit_pt{};
        Vec3 hit_n{};
        bool started_ov = false;
        if (sweep_shape_against_shape(shape, start_pos, norm_rot, unit_dir, max_dist,
                                      view.collider, view.position, view.rotation,
                                      best_toi, toi, hit_pt, hit_n, started_ov)) {
            const bool strictly_closer = !best.hit || (toi < best_toi - 1e-6f);
            const bool tie_break = best.hit && (std::abs(toi - best_toi) <= 1e-6f) &&
                                   (view.handle < best.body_handle);
            if (strictly_closer || tie_break) {
                best_toi = toi;
                best.hit = true;
                best.toi = toi;
                best.distance = toi * max_dist;
                best.point = hit_pt;
                best.normal = hit_n;
                best.body_handle = view.handle;
                best.entity = view.entity;
                best.started_overlapping = started_ov;
                best.is_trigger = view.is_trigger;
            }
        }
    };

    world.bvh().query_aabb(swept_aabb, [&](uint32_t slot_idx) {
        test_slot(slot_idx);
        return true;
    });

    for (uint32_t p_slot : world.plane_slot_indices()) {
        test_slot(p_slot);
    }

    return best;
}

RaycastHit raycast_filtered(const PhysicsWorld& world,
                            Vec3 origin,
                            Vec3 dir,
                            float max_dist,
                            const QueryFilter& filter) {
    RaycastHit best{};
    const float dir_len_sq = length_sq(dir);
    if (dir_len_sq <= 1e-16f || max_dist <= 0.0f || !std::isfinite(max_dist)) {
        return best;
    }

    const Vec3 unit_dir = dir * (1.0f / std::sqrt(dir_len_sq));
    float best_t = max_dist;

    world.bvh().raycast(origin, unit_dir, max_dist, [&](uint32_t slot_idx, float cur_max_t) -> float {
        PhysicsWorld::QueryBodyView view{};
        if (!world.query_body_by_slot(slot_idx, view) || !passes_filter(world, view, filter)) {
            return cur_max_t;
        }
        float t = 0.0f;
        Vec3 n{};
        bool hit = false;
        switch (view.collider.type) {
        case ecs::ShapeType::Sphere:
            hit = ray_sphere_q(origin, unit_dir, cur_max_t, view.position, view.collider.radius, t, n);
            break;
        case ecs::ShapeType::Box:
            hit = ray_box_q(origin, unit_dir, cur_max_t, view.position, view.rotation,
                            view.collider.half_extents, t, n);
            break;
        case ecs::ShapeType::Capsule:
            hit = ray_capsule_q(origin, unit_dir, cur_max_t, view.position, view.rotation,
                                view.collider.radius, view.collider.half_height, t, n);
            break;
        case ecs::ShapeType::Heightfield:
            if (view.collider.heightfield && view.collider.heightfield->is_valid()) {
                Vec3 hp{};
                hit = raycast_heightfield(origin, unit_dir, cur_max_t,
                                          *view.collider.heightfield, view.position,
                                          t, hp, n);
            }
            break;
        default:
            break;
        }

        if (hit) {
            const bool closer = !best.hit || (t < best_t - 1e-6f) ||
                                (std::abs(t - best_t) <= 1e-6f && view.handle < best.body_handle);
            if (closer) {
                best_t = t;
                best.hit = true;
                best.body_handle = view.handle;
                best.entity = view.entity;
                best.distance = t;
                best.point = origin + unit_dir * t;
                best.normal = n;
                best.is_trigger = view.is_trigger;
                return t;
            }
        }
        return cur_max_t;
    });

    for (uint32_t p_slot : world.plane_slot_indices()) {
        PhysicsWorld::QueryBodyView view{};
        if (!world.query_body_by_slot(p_slot, view) || !passes_filter(world, view, filter)) {
            continue;
        }
        Vec3 pn{};
        float pd = 0.0f;
        compute_world_plane(view.collider, view.position, view.rotation, pn, pd);
        const float denom = dot(pn, unit_dir);
        if (std::abs(denom) <= 1e-6f) {
            continue;
        }
        const float t = (pd - dot(pn, origin)) / denom;
        if (t >= 0.0f && t <= best_t) {
            const bool closer = !best.hit || (t < best_t - 1e-6f) ||
                                (std::abs(t - best_t) <= 1e-6f && view.handle < best.body_handle);
            if (closer) {
                best_t = t;
                best.hit = true;
                best.body_handle = view.handle;
                best.entity = view.entity;
                best.distance = t;
                best.point = origin + unit_dir * t;
                best.normal = (denom < 0.0f) ? pn : -pn;
                best.is_trigger = view.is_trigger;
            }
        }
    }

    return best;
}

} // namespace stratum::physics
