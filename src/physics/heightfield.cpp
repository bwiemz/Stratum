#include "stratum/physics/heightfield.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace stratum::physics {

namespace {

bool hf_finite(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

Vec3 hf_safe_norm(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) return fallback;
    return v * (1.0f / std::sqrt(l2));
}

// Exact closest point on triangle (a, b, c) to point p (Ericson, Real-Time Collision Detection).
Vec3 closest_point_on_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / std::max(1e-20f, d1 - d3);
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / std::max(1e-20f, d2 - d6);
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / std::max(1e-20f, (d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const float denom = 1.0f / std::max(1e-20f, va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

Vec3 closest_point_on_segment(Vec3 p, Vec3 s0, Vec3 s1) noexcept {
    const Vec3 d = s1 - s0;
    const float l2 = length_sq(d);
    if (l2 <= 1e-20f) return s0;
    const float t = std::clamp(dot(p - s0, d) / l2, 0.0f, 1.0f);
    return s0 + d * t;
}

void closest_points_seg_seg(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2, Vec3& out_c1, Vec3& out_c2) noexcept {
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
            if (denom > 1e-12f) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            }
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

bool ray_triangle_mt(Vec3 origin, Vec3 dir, float max_t, Vec3 a, Vec3 b, Vec3 c,
                     float& out_t, Vec3& out_n) noexcept {
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 pvec = cross(dir, e2);
    const float det = dot(e1, pvec);
    if (std::abs(det) <= 1e-10f) return false;
    const float inv_det = 1.0f / det;
    const Vec3 tvec = origin - a;
    const float u = dot(tvec, pvec) * inv_det;
    if (u < -1e-5f || u > 1.0f + 1e-5f) return false;
    const Vec3 qvec = cross(tvec, e1);
    const float v = dot(dir, qvec) * inv_det;
    if (v < -1e-5f || (u + v) > 1.0f + 1e-5f) return false;
    const float t = dot(e2, qvec) * inv_det;
    if (t < 0.0f || t > max_t) return false;
    out_t = t;
    const Vec3 n = hf_safe_norm(cross(e1, e2), Vec3::unit_y());
    out_n = (n.y >= 0.0f) ? n : -n;
    return true;
}

void closest_points_segment_triangle(Vec3 s0, Vec3 s1, Vec3 a, Vec3 b, Vec3 c,
                                     Vec3& out_seg, Vec3& out_tri) noexcept {
    // First check if segment pierces triangle interior
    const Vec3 seg_vec = s1 - s0;
    const float seg_len = length(seg_vec);
    if (seg_len > 1e-7f) {
        float hit_t = 0.0f;
        Vec3 hit_n{};
        if (ray_triangle_mt(s0, seg_vec * (1.0f / seg_len), seg_len, a, b, c, hit_t, hit_n)) {
            const Vec3 p = s0 + seg_vec * (hit_t / seg_len);
            out_seg = p;
            out_tri = p;
            return;
        }
    }

    float best_d2 = std::numeric_limits<float>::max();
    auto consider = [&](Vec3 ps, Vec3 pt) noexcept {
        const float d2 = length_sq(ps - pt);
        if (d2 < best_d2) {
            best_d2 = d2;
            out_seg = ps;
            out_tri = pt;
        }
    };

    // 1. Segment endpoints vs triangle
    consider(s0, closest_point_on_triangle(s0, a, b, c));
    consider(s1, closest_point_on_triangle(s1, a, b, c));

    // 2. Triangle edges vs segment
    Vec3 c1{}, c2{};
    closest_points_seg_seg(s0, s1, a, b, c1, c2);
    consider(c1, c2);
    closest_points_seg_seg(s0, s1, b, c, c1, c2);
    consider(c1, c2);
    closest_points_seg_seg(s0, s1, c, a, c1, c2);
    consider(c1, c2);

    // 3. Triangle vertices vs segment
    consider(closest_point_on_segment(a, s0, s1), a);
    consider(closest_point_on_segment(b, s0, s1), b);
    consider(closest_point_on_segment(c, s0, s1), c);
}

bool point_in_triangle_xz(float px, float pz, Vec3 a, Vec3 b, Vec3 c) noexcept {
    const float d1 = (px - b.x) * (a.z - b.z) - (a.x - b.x) * (pz - b.z);
    const float d2 = (px - c.x) * (b.z - c.z) - (b.x - c.x) * (pz - c.z);
    const float d3 = (px - a.x) * (c.z - a.z) - (c.x - a.x) * (pz - a.z);
    const bool has_neg = (d1 < -1e-4f) || (d2 < -1e-4f) || (d3 < -1e-4f);
    const bool has_pos = (d1 > 1e-4f) || (d2 > 1e-4f) || (d3 > 1e-4f);
    return !(has_neg && has_pos);
}

void cell_range_for_aabb(const terrain::TerrainData& hf,
                         Vec3 pos_hf,
                         const AABB& world_box,
                         uint32_t& out_ix0,
                         uint32_t& out_ix1,
                         uint32_t& out_iz0,
                         uint32_t& out_iz1,
                         bool& out_valid) noexcept {
    out_valid = false;
    if (!hf.is_valid() || !hf_finite(world_box.min) || !hf_finite(world_box.max) || !hf_finite(pos_hf)) return;
    const Float3 org = hf.origin();
    const float dx = hf.cell_size_x();
    const float dz = hf.cell_size_z();
    const float lmin_x = world_box.min.x - pos_hf.x;
    const float lmax_x = world_box.max.x - pos_hf.x;
    const float lmin_z = world_box.min.z - pos_hf.z;
    const float lmax_z = world_box.max.z - pos_hf.z;

    if (lmax_x < org.x || lmin_x > org.x + hf.world_size_x() ||
        lmax_z < org.z || lmin_z > org.z + hf.world_size_z()) {
        return;
    }

    const int32_t max_cx = static_cast<int32_t>(hf.width() - 2u);
    const int32_t max_cz = static_cast<int32_t>(hf.depth() - 2u);
    const float fmax_cx = static_cast<float>(max_cx);
    const float fmax_cz = static_cast<float>(max_cz);
    const float gx0 = std::clamp(std::floor((lmin_x - org.x) / dx), 0.0f, fmax_cx);
    const float gx1 = std::clamp(std::floor((lmax_x - org.x) / dx), 0.0f, fmax_cx);
    const float gz0 = std::clamp(std::floor((lmin_z - org.z) / dz), 0.0f, fmax_cz);
    const float gz1 = std::clamp(std::floor((lmax_z - org.z) / dz), 0.0f, fmax_cz);
    if (!std::isfinite(gx0) || !std::isfinite(gx1) || !std::isfinite(gz0) || !std::isfinite(gz1)) return;
    const int32_t ix0 = static_cast<int32_t>(gx0);
    const int32_t ix1 = static_cast<int32_t>(gx1);
    const int32_t iz0 = static_cast<int32_t>(gz0);
    const int32_t iz1 = static_cast<int32_t>(gz1);
    if (ix1 < ix0 || iz1 < iz0) return;

    out_ix0 = static_cast<uint32_t>(ix0);
    out_ix1 = static_cast<uint32_t>(ix1);
    out_iz0 = static_cast<uint32_t>(iz0);
    out_iz1 = static_cast<uint32_t>(iz1);
    out_valid = true;
}

void push_best_contact(ContactManifold& m, const ContactPoint& cp, Vec3 outward_n,
                       float& best_pen, Vec3& best_n) noexcept {
    if (cp.penetration > best_pen) {
        best_pen = cp.penetration;
        best_n = outward_n;
    }
    if (m.point_count < kMaxManifoldPoints) {
        // Avoid near-duplicate contacts
        for (uint32_t i = 0u; i < m.point_count; ++i) {
            if (length_sq(m.points[i].position - cp.position) < 1e-4f) {
                if (cp.penetration > m.points[i].penetration) {
                    m.points[i] = cp;
                }
                return;
            }
        }
        m.points[m.point_count++] = cp;
        return;
    }
    uint32_t shallow_i = 0u;
    for (uint32_t i = 1u; i < kMaxManifoldPoints; ++i) {
        if (m.points[i].penetration < m.points[shallow_i].penetration) {
            shallow_i = i;
        }
    }
    if (cp.penetration > m.points[shallow_i].penetration) {
        m.points[shallow_i] = cp;
    }
}

// Triangle convex support for Box-vs-Triangle GJK distance (used in Box sweep against heightfield)
Vec3 support_triangle(Vec3 a, Vec3 b, Vec3 c, Vec3 dir) noexcept {
    const float da = dot(a, dir);
    const float db = dot(b, dir);
    const float dc = dot(c, dir);
    if (da >= db && da >= dc) return a;
    if (db >= dc) return b;
    return c;
}

// Exact GJK distance between a convex ColliderShape (Sphere/Box/Capsule) and a single triangle (a,b,c).
// Returns true if separated (with exact distance, closest points, and normal pointing tri -> shape).
bool shape_triangle_distance(const ColliderShape& shape,
                             Vec3 pos,
                             Quat rot,
                             Vec3 a,
                             Vec3 b,
                             Vec3 c,
                             float& out_dist,
                             Vec3& out_pt_shape,
                             Vec3& out_pt_tri,
                             Vec3& out_sep_n) noexcept {
    if (shape.type == ecs::ShapeType::Sphere) {
        const Vec3 q = closest_point_on_triangle(pos, a, b, c);
        const Vec3 diff = pos - q;
        const float d = length(diff);
        if (d <= shape.radius) return false;
        const Vec3 n = hf_safe_norm(diff, Vec3::unit_y());
        out_dist = d - shape.radius;
        out_pt_tri = q;
        out_pt_shape = pos - n * shape.radius;
        out_sep_n = n;
        return true;
    }
    if (shape.type == ecs::ShapeType::Capsule) {
        const Vec3 axis = hf_safe_norm(rot.rotate(Vec3::unit_y()), Vec3::unit_y());
        const Vec3 s0 = pos - axis * shape.half_height;
        const Vec3 s1 = pos + axis * shape.half_height;
        Vec3 ps{}, pt{};
        closest_points_segment_triangle(s0, s1, a, b, c, ps, pt);
        const Vec3 diff = ps - pt;
        const float d = length(diff);
        if (d <= shape.radius) return false;
        const Vec3 n = hf_safe_norm(diff, Vec3::unit_y());
        out_dist = d - shape.radius;
        out_pt_tri = pt;
        out_pt_shape = ps - n * shape.radius;
        out_sep_n = n;
        return true;
    }

    // General GJK distance for Box (or any convex) vs Triangle (a, b, c)
    struct Sup {
        Vec3 p{};
        Vec3 sa{};
        Vec3 sb{};
    };
    auto get_sup = [&](Vec3 dir) noexcept -> Sup {
        const Vec3 wa = support_world(shape, pos, rot, dir);
        const Vec3 wb = support_triangle(a, b, c, -dir);
        return Sup{wa - wb, wa, wb};
    };

    const Vec3 tri_center = (a + b + c) * (1.0f / 3.0f);
    Vec3 dir = pos - tri_center;
    if (length_sq(dir) <= 1e-10f) dir = Vec3::unit_y();

    Sup simp[4]{};
    uint32_t count = 1u;
    simp[0] = get_sup(-dir);

    auto closest_simplex = [&](Vec3& out_v, Vec3& out_wa, Vec3& out_wb) noexcept {
        if (count == 1u) {
            out_v = simp[0].p;
            out_wa = simp[0].sa;
            out_wb = simp[0].sb;
            return;
        }
        if (count == 2u) {
            const Vec3 ab = simp[1].p - simp[0].p;
            const float l2 = length_sq(ab);
            const float t = (l2 > 1e-16f) ? std::clamp(-dot(simp[0].p, ab) / l2, 0.0f, 1.0f) : 0.0f;
            if (t <= 1e-6f) {
                count = 1u;
                out_v = simp[0].p;
                out_wa = simp[0].sa;
                out_wb = simp[0].sb;
            } else if (t >= 1.0f - 1e-6f) {
                simp[0] = simp[1];
                count = 1u;
                out_v = simp[0].p;
                out_wa = simp[0].sa;
                out_wb = simp[0].sb;
            } else {
                out_v = lerp(simp[0].p, simp[1].p, t);
                out_wa = lerp(simp[0].sa, simp[1].sa, t);
                out_wb = lerp(simp[0].sb, simp[1].sb, t);
            }
            return;
        }
        if (count == 3u) {
            const Vec3 q = closest_point_on_triangle(Vec3::zero(), simp[0].p, simp[1].p, simp[2].p);
            const Vec3 v0 = simp[1].p - simp[0].p;
            const Vec3 v1 = simp[2].p - simp[0].p;
            const Vec3 v2 = q - simp[0].p;
            const float d00 = dot(v0, v0);
            const float d01 = dot(v0, v1);
            const float d11 = dot(v1, v1);
            const float d20 = dot(v2, v0);
            const float d21 = dot(v2, v1);
            const float denom = d00 * d11 - d01 * d01;
            float bv = 0.0f, bw = 0.0f;
            if (std::abs(denom) > 1e-14f) {
                bv = std::clamp((d11 * d20 - d01 * d21) / denom, 0.0f, 1.0f);
                bw = std::clamp((d00 * d21 - d01 * d20) / denom, 0.0f, 1.0f);
            }
            const float bu = std::max(0.0f, 1.0f - bv - bw);
            const float sum = bu + bv + bw;
            const float inv = (sum > 1e-12f) ? (1.0f / sum) : (1.0f / 3.0f);
            out_v = q;
            out_wa = (simp[0].sa * bu + simp[1].sa * bv + simp[2].sa * bw) * inv;
            out_wb = (simp[0].sb * bu + simp[1].sb * bv + simp[2].sb * bw) * inv;
            return;
        }
        // Tetrahedron: reduce to closest face
        static constexpr int kFaces[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}};
        float best_f2 = std::numeric_limits<float>::max();
        int best_f = 0;
        for (int f = 0; f < 4; ++f) {
            const Vec3 q = closest_point_on_triangle(Vec3::zero(),
                                                     simp[kFaces[f][0]].p,
                                                     simp[kFaces[f][1]].p,
                                                     simp[kFaces[f][2]].p);
            const float f2 = length_sq(q);
            if (f2 < best_f2) {
                best_f2 = f2;
                best_f = f;
            }
        }
        Sup f0 = simp[kFaces[best_f][0]];
        Sup f1 = simp[kFaces[best_f][1]];
        Sup f2 = simp[kFaces[best_f][2]];
        simp[0] = f0;
        simp[1] = f1;
        simp[2] = f2;
        count = 3u;
        const Vec3 q = closest_point_on_triangle(Vec3::zero(), simp[0].p, simp[1].p, simp[2].p);
        out_v = q;
        out_wa = simp[0].sa;
        out_wb = simp[0].sb;
    };

    for (int iter = 0; iter < 16; ++iter) {
        Vec3 v{}, wa{}, wb{};
        closest_simplex(v, wa, wb);
        const float d2 = length_sq(v);
        if (d2 <= 1e-10f) return false;

        const Sup s = get_sup(-v);
        const float progress = dot(v, v) - dot(v, s.p);
        if (progress <= 1e-5f * std::sqrt(d2) + 1e-7f) {
            out_dist = std::sqrt(d2);
            out_pt_shape = wa;
            out_pt_tri = wb;
            out_sep_n = v * (1.0f / out_dist);
            return true;
        }
        if (count < 4u) {
            simp[count++] = s;
        } else {
            simp[3] = s;
        }
    }

    Vec3 v{}, wa{}, wb{};
    closest_simplex(v, wa, wb);
    const float d2 = length_sq(v);
    if (d2 <= 1e-10f) return false;
    out_dist = std::sqrt(d2);
    out_pt_shape = wa;
    out_pt_tri = wb;
    out_sep_n = v * (1.0f / out_dist);
    return true;
}

// Single-triangle Box vs Triangle SAT overlap check (returns true if penetrating along an upward-compatible normal)
bool collide_box_triangle(const ColliderShape& box,
                          Vec3 pos_b,
                          Quat rot_b,
                          Vec3 a,
                          Vec3 b,
                          Vec3 c,
                          Vec3& out_n_from_tri,
                          float& out_pen,
                          Vec3& out_pt_tri,
                          Vec3& out_pt_box) noexcept {
    const Vec3 tri_n = hf_safe_norm(cross(b - a, c - a), Vec3::unit_y());
    const Mat4 rm = rot_b.to_mat4();
    const Vec3 axes[3] = {
        hf_safe_norm(rm.cols[0].xyz(), Vec3::unit_x()),
        hf_safe_norm(rm.cols[1].xyz(), Vec3::unit_y()),
        hf_safe_norm(rm.cols[2].xyz(), Vec3::unit_z())
    };
    const Vec3 he = box.half_extents;

    auto project_box = [&](Vec3 axis, float& mn, float& mx) noexcept {
        const float center = dot(pos_b, axis);
        const float r = std::abs(dot(axes[0], axis)) * he.x +
                        std::abs(dot(axes[1], axis)) * he.y +
                        std::abs(dot(axes[2], axis)) * he.z;
        mn = center - r;
        mx = center + r;
    };
    auto project_tri = [&](Vec3 axis, float& mn, float& mx) noexcept {
        const float p0 = dot(a, axis);
        const float p1 = dot(b, axis);
        const float p2 = dot(c, axis);
        mn = std::min({p0, p1, p2});
        mx = std::max({p0, p1, p2});
    };

    float min_pen = std::numeric_limits<float>::max();
    Vec3 best_axis = tri_n;

    auto test_axis = [&](Vec3 raw_axis) noexcept -> bool {
        const float l2 = length_sq(raw_axis);
        if (l2 <= 1e-10f) return true;
        Vec3 axis = raw_axis * (1.0f / std::sqrt(l2));
        float bmin = 0.0f, bmax = 0.0f, tmin = 0.0f, tmax = 0.0f;
        project_box(axis, bmin, bmax);
        project_tri(axis, tmin, tmax);
        if (bmax < tmin || tmax < bmin) return false;
        const float ov1 = tmax - bmin; // push box along +axis
        const float ov2 = bmax - tmin; // push box along -axis
        float pen = ov1;
        if (ov2 < ov1) {
            pen = ov2;
            axis = -axis;
        }
        // Reject downward-pushing normals for heightfields (one-sided terrain surface)
        if (dot(axis, tri_n) < 0.05f) {
            // Still check separation (already overlapped), but prefer upward separating axes
            return true;
        }
        if (pen < min_pen) {
            min_pen = pen;
            best_axis = axis;
        }
        return true;
    };

    // 1. Triangle face normal
    if (!test_axis(tri_n)) return false;
    // 2. Box face axes
    for (int i = 0; i < 3; ++i) {
        if (!test_axis(axes[i])) return false;
    }
    // 3. 9 edge-edge cross products
    const Vec3 edges[3] = {b - a, c - b, a - c};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!test_axis(cross(axes[i], edges[j]))) return false;
        }
    }

    if (min_pen == std::numeric_limits<float>::max()) {
        // Fallback: use triangle face normal overlap
        float bmin = 0.0f, bmax = 0.0f, tmin = 0.0f, tmax = 0.0f;
        project_box(tri_n, bmin, bmax);
        project_tri(tri_n, tmin, tmax);
        min_pen = tmax - bmin;
        best_axis = tri_n;
    }
    if (min_pen <= 0.0f) return false;

    // Witness point: deepest support of box along -best_axis
    const Vec3 box_sup = support_world(box, pos_b, rot_b, -best_axis);
    const Vec3 tri_pt = closest_point_on_triangle(box_sup, a, b, c);
    out_n_from_tri = best_axis;
    out_pen = min_pen;
    out_pt_box = box_sup;
    out_pt_tri = tri_pt;
    return true;
}

} // namespace

AABB compute_heightfield_aabb(const terrain::TerrainData& hf, Vec3 pos_hf) noexcept {
    if (!hf.is_valid()) return AABB::empty();
    AABB b = hf.world_bounds(pos_hf);
    // Guarantee non-zero Y thickness for flat terrains so BVH & AABB intersection never degenerates
    b.min.y -= 0.05f;
    b.max.y += 0.05f;
    return b;
}

bool collide_sphere_heightfield(const ColliderShape& sphere,
                                Vec3 pos_s,
                                const terrain::TerrainData& hf,
                                Vec3 pos_hf,
                                ContactManifold& out_manifold) noexcept {
    out_manifold = ContactManifold{};
    if (!hf.is_valid() || !hf_finite(pos_s) || !hf_finite(pos_hf) || !std::isfinite(sphere.radius)) return false;
    const float r = std::max(sphere.radius, 0.0f);
    const AABB s_box{pos_s - Vec3(r), pos_s + Vec3(r)};
    uint32_t ix0 = 0u, ix1 = 0u, iz0 = 0u, iz1 = 0u;
    bool valid = false;
    cell_range_for_aabb(hf, pos_hf, s_box, ix0, ix1, iz0, iz1, valid);
    if (!valid) return false;

    float best_pen = -1.0f;
    Vec3 best_outward_n = Vec3::unit_y();

    auto test_tri = [&](Vec3 a, Vec3 b, Vec3 c, uint32_t feat) noexcept {
        const Vec3 tri_n = hf_safe_norm(cross(b - a, c - a), Vec3::unit_y());
        const Vec3 q = closest_point_on_triangle(pos_s, a, b, c);
        const Vec3 diff = pos_s - q;
        const float d2 = length_sq(diff);
        if (d2 < r * r) {
            const float d = std::sqrt(d2);
            const float signed_side = dot(pos_s - a, tri_n);
            // Guard against underside false contacts unless center is near surface
            if (signed_side < -std::max(r, 0.35f)) return;
            Vec3 outward_n = (d > 1e-6f && signed_side >= 0.0f) ? (diff * (1.0f / d)) : tri_n;
            if (outward_n.y < 0.0f) outward_n = tri_n;
            const float pen = (signed_side >= 0.0f) ? (r - d) : (r - signed_side);
            if (pen <= 0.0f) return;
            ContactPoint cp{};
            cp.point_b = q;
            cp.point_a = pos_s - outward_n * r;
            cp.position = (cp.point_a + cp.point_b) * 0.5f;
            cp.penetration = pen;
            cp.feature_id = feat;
            push_best_contact(out_manifold, cp, outward_n, best_pen, best_outward_n);
            return;
        }
        // Thin-sheet sub-surface fallback if sphere center dipped slightly under triangle inside XZ footprint
        if (point_in_triangle_xz(pos_s.x, pos_s.z, a, b, c)) {
            const float signed_side = dot(pos_s - a, tri_n);
            if (signed_side < 0.0f && signed_side > -std::max(r * 2.0f, 0.5f)) {
                const float pen = r - signed_side;
                ContactPoint cp{};
                cp.point_b = pos_s - tri_n * signed_side;
                cp.point_a = pos_s - tri_n * r;
                cp.position = cp.point_b;
                cp.penetration = pen;
                cp.feature_id = feat;
                push_best_contact(out_manifold, cp, tri_n, best_pen, best_outward_n);
            }
        }
    };

    for (uint32_t iz = iz0; iz <= iz1; ++iz) {
        for (uint32_t ix = ix0; ix <= ix1; ++ix) {
            const Vec3 p00 = hf.vertex_world_pos(ix, iz, pos_hf);
            const Vec3 p10 = hf.vertex_world_pos(ix + 1u, iz, pos_hf);
            const Vec3 p01 = hf.vertex_world_pos(ix, iz + 1u, pos_hf);
            const Vec3 p11 = hf.vertex_world_pos(ix + 1u, iz + 1u, pos_hf);
            const uint32_t base_feat = (iz * hf.width() + ix) * 2u;
            test_tri(p00, p01, p11, base_feat);
            test_tri(p00, p11, p10, base_feat + 1u);
        }
    }

    if (out_manifold.point_count == 0u) return false;
    // Normal points from A (sphere) toward B (heightfield)
    out_manifold.normal = -hf_safe_norm(best_outward_n, Vec3::unit_y());
    return true;
}

bool collide_capsule_heightfield(const ColliderShape& cap,
                                 Vec3 pos_c,
                                 Quat rot_c,
                                 const terrain::TerrainData& hf,
                                 Vec3 pos_hf,
                                 ContactManifold& out_manifold) noexcept {
    out_manifold = ContactManifold{};
    if (!hf.is_valid() || !hf_finite(pos_c) || !hf_finite(pos_hf) ||
        !std::isfinite(cap.radius) || !std::isfinite(cap.half_height)) return false;
    const float r = std::max(cap.radius, 0.0f);
    const AABB c_box = compute_shape_aabb(cap, pos_c, rot_c.normalized());
    uint32_t ix0 = 0u, ix1 = 0u, iz0 = 0u, iz1 = 0u;
    bool valid = false;
    cell_range_for_aabb(hf, pos_hf, c_box, ix0, ix1, iz0, iz1, valid);
    if (!valid) return false;

    const Vec3 axis = hf_safe_norm(rot_c.normalized().rotate(Vec3::unit_y()), Vec3::unit_y());
    const Vec3 s0 = pos_c - axis * cap.half_height;
    const Vec3 s1 = pos_c + axis * cap.half_height;

    float best_pen = -1.0f;
    Vec3 best_outward_n = Vec3::unit_y();

    auto test_tri = [&](Vec3 a, Vec3 b, Vec3 c, uint32_t feat) noexcept {
        const Vec3 tri_n = hf_safe_norm(cross(b - a, c - a), Vec3::unit_y());
        Vec3 ps{}, pt{};
        closest_points_segment_triangle(s0, s1, a, b, c, ps, pt);
        const Vec3 diff = ps - pt;
        const float d2 = length_sq(diff);
        if (d2 < r * r) {
            const float d = std::sqrt(d2);
            const float signed_side = dot(ps - a, tri_n);
            if (signed_side < -std::max(r + cap.half_height, 0.5f)) return;
            Vec3 outward_n = (d > 1e-6f && signed_side >= 0.0f) ? (diff * (1.0f / d)) : tri_n;
            if (outward_n.y < 0.0f) outward_n = tri_n;
            const float pen = (signed_side >= 0.0f) ? (r - d) : (r - signed_side);
            if (pen <= 0.0f) return;
            ContactPoint cp{};
            cp.point_b = pt;
            cp.point_a = ps - outward_n * r;
            cp.position = (cp.point_a + cp.point_b) * 0.5f;
            cp.penetration = pen;
            cp.feature_id = feat;
            push_best_contact(out_manifold, cp, outward_n, best_pen, best_outward_n);
            return;
        }
        // Check lower capsule endpoint for thin-sheet sub-surface penetration
        const Vec3 low_end = (s0.y <= s1.y) ? s0 : s1;
        if (point_in_triangle_xz(low_end.x, low_end.z, a, b, c)) {
            const float signed_side = dot(low_end - a, tri_n);
            if (signed_side < 0.0f && signed_side > -std::max(r * 2.0f + cap.half_height, 0.6f)) {
                const float pen = r - signed_side;
                ContactPoint cp{};
                cp.point_b = low_end - tri_n * signed_side;
                cp.point_a = low_end - tri_n * r;
                cp.position = cp.point_b;
                cp.penetration = pen;
                cp.feature_id = feat;
                push_best_contact(out_manifold, cp, tri_n, best_pen, best_outward_n);
            }
        }
    };

    for (uint32_t iz = iz0; iz <= iz1; ++iz) {
        for (uint32_t ix = ix0; ix <= ix1; ++ix) {
            const Vec3 p00 = hf.vertex_world_pos(ix, iz, pos_hf);
            const Vec3 p10 = hf.vertex_world_pos(ix + 1u, iz, pos_hf);
            const Vec3 p01 = hf.vertex_world_pos(ix, iz + 1u, pos_hf);
            const Vec3 p11 = hf.vertex_world_pos(ix + 1u, iz + 1u, pos_hf);
            const uint32_t base_feat = (iz * hf.width() + ix) * 2u;
            test_tri(p00, p01, p11, base_feat);
            test_tri(p00, p11, p10, base_feat + 1u);
        }
    }

    if (out_manifold.point_count == 0u) return false;
    out_manifold.normal = -hf_safe_norm(best_outward_n, Vec3::unit_y());
    return true;
}

bool collide_box_heightfield(const ColliderShape& box,
                             Vec3 pos_b,
                             Quat rot_b,
                             const terrain::TerrainData& hf,
                             Vec3 pos_hf,
                             ContactManifold& out_manifold) noexcept {
    out_manifold = ContactManifold{};
    if (!hf.is_valid() || !hf_finite(pos_b) || !hf_finite(pos_hf) || !hf_finite(box.half_extents)) return false;
    const Quat nr = rot_b.normalized();
    const AABB b_box = compute_shape_aabb(box, pos_b, nr);
    uint32_t ix0 = 0u, ix1 = 0u, iz0 = 0u, iz1 = 0u;
    bool valid = false;
    cell_range_for_aabb(hf, pos_hf, b_box, ix0, ix1, iz0, iz1, valid);
    if (!valid) return false;

    const Mat4 rm = nr.to_mat4();
    const Vec3 ax = rm.cols[0].xyz() * box.half_extents.x;
    const Vec3 ay = rm.cols[1].xyz() * box.half_extents.y;
    const Vec3 az = rm.cols[2].xyz() * box.half_extents.z;
    Vec3 corners[8]{};
    int ci = 0;
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                corners[ci++] = pos_b + ax * static_cast<float>(sx) +
                                ay * static_cast<float>(sy) +
                                az * static_cast<float>(sz);
            }
        }
    }

    float best_pen = -1.0f;
    Vec3 best_outward_n = Vec3::unit_y();
    const float max_sub = std::max(length(box.half_extents) * 2.0f, 0.5f);

    // 1. Direct corner-against-heightfield surface contacts (stable 4-corner support on flat/sloped ground)
    for (int i = 0; i < 8; ++i) {
        const Vec3 c = corners[i];
        const float lx = c.x - pos_hf.x;
        const float lz = c.z - pos_hf.z;
        if (!hf.contains_local_xz(lx, lz)) continue;
        const float surf_y = pos_hf.y + hf.sample_height_local(lx, lz);
        const float depth_y = surf_y - c.y;
        if (depth_y > 0.0f && depth_y <= max_sub) {
            const Vec3 tn = hf.sample_triangle_normal_local(lx, lz);
            const float pen = depth_y * std::max(tn.y, 0.2f);
            ContactPoint cp{};
            cp.point_a = c;
            cp.point_b = Vec3(c.x, surf_y, c.z);
            cp.position = (cp.point_a + cp.point_b) * 0.5f;
            cp.penetration = pen;
            cp.feature_id = 0x80000000u | static_cast<uint32_t>(i);
            push_best_contact(out_manifold, cp, tn, best_pen, best_outward_n);
        }
    }

    // 2. Exact SAT against overlapped triangles (handles ridge/peak hitting middle of box bottom face!)
    for (uint32_t iz = iz0; iz <= iz1; ++iz) {
        for (uint32_t ix = ix0; ix <= ix1; ++ix) {
            const Vec3 p00 = hf.vertex_world_pos(ix, iz, pos_hf);
            const Vec3 p10 = hf.vertex_world_pos(ix + 1u, iz, pos_hf);
            const Vec3 p01 = hf.vertex_world_pos(ix, iz + 1u, pos_hf);
            const Vec3 p11 = hf.vertex_world_pos(ix + 1u, iz + 1u, pos_hf);
            const float tmax_y = std::max({p00.y, p10.y, p01.y, p11.y});
            const float tmin_y = std::min({p00.y, p10.y, p01.y, p11.y});
            if (b_box.min.y > tmax_y || b_box.max.y < tmin_y) continue;

            const Vec3 tris[2][3] = {{p00, p01, p11}, {p00, p11, p10}};
            const uint32_t base_feat = (iz * hf.width() + ix) * 2u;
            for (uint32_t t = 0u; t < 2u; ++t) {
                Vec3 n_out{}, pt_tri{}, pt_box{};
                float pen = 0.0f;
                if (collide_box_triangle(box, pos_b, nr, tris[t][0], tris[t][1], tris[t][2],
                                         n_out, pen, pt_tri, pt_box)) {
                    ContactPoint cp{};
                    cp.point_a = pt_box;
                    cp.point_b = pt_tri;
                    cp.position = (pt_box + pt_tri) * 0.5f;
                    cp.penetration = pen;
                    cp.feature_id = base_feat + t;
                    push_best_contact(out_manifold, cp, n_out, best_pen, best_outward_n);
                }
            }
        }
    }

    if (out_manifold.point_count == 0u) return false;
    out_manifold.normal = -hf_safe_norm(best_outward_n, Vec3::unit_y());
    return true;
}

bool raycast_heightfield(Vec3 origin,
                         Vec3 unit_dir,
                         float max_dist,
                         const terrain::TerrainData& hf,
                         Vec3 pos_hf,
                         float& out_dist,
                         Vec3& out_point,
                         Vec3& out_normal) noexcept {
    if (!hf.is_valid() || !hf_finite(origin) || !hf_finite(unit_dir) || !hf_finite(pos_hf) ||
        !std::isfinite(max_dist) || max_dist <= 0.0f) return false;

    const AABB wb = compute_heightfield_aabb(hf, pos_hf);
    float t_min = 0.0f;
    float t_max = max_dist;
    for (int axis = 0; axis < 3; ++axis) {
        const float d = unit_dir[axis];
        const float o = origin[axis];
        const float bmin = wb.min[axis];
        const float bmax = wb.max[axis];
        if (std::abs(d) <= 1e-8f) {
            if (o < bmin || o > bmax) return false;
        } else {
            float t0 = (bmin - o) / d;
            float t1 = (bmax - o) / d;
            if (t0 > t1) std::swap(t0, t1);
            t_min = std::max(t_min, t0);
            t_max = std::min(t_max, t1);
            if (t_min > t_max) return false;
        }
    }

    const Float3 org = hf.origin();
    const float dx = hf.cell_size_x();
    const float dz = hf.cell_size_z();
    const int32_t cells_x = static_cast<int32_t>(hf.width() - 1u);
    const int32_t cells_z = static_cast<int32_t>(hf.depth() - 1u);

    auto test_cell = [&](int32_t ix, int32_t iz, float& best_t, Vec3& best_n) noexcept -> bool {
        if (ix < 0 || ix >= cells_x || iz < 0 || iz >= cells_z) return false;
        const uint32_t ux = static_cast<uint32_t>(ix);
        const uint32_t uz = static_cast<uint32_t>(iz);
        const Vec3 p00 = hf.vertex_world_pos(ux, uz, pos_hf);
        const Vec3 p10 = hf.vertex_world_pos(ux + 1u, uz, pos_hf);
        const Vec3 p01 = hf.vertex_world_pos(ux, uz + 1u, pos_hf);
        const Vec3 p11 = hf.vertex_world_pos(ux + 1u, uz + 1u, pos_hf);
        bool hit_any = false;
        float t = 0.0f;
        Vec3 n{};
        if (ray_triangle_mt(origin, unit_dir, best_t, p00, p01, p11, t, n)) {
            best_t = t;
            best_n = n;
            hit_any = true;
        }
        if (ray_triangle_mt(origin, unit_dir, best_t, p00, p11, p10, t, n)) {
            best_t = t;
            best_n = n;
            hit_any = true;
        }
        return hit_any;
    };

    const Vec3 p_enter = origin + unit_dir * t_min;
    const float gx = std::clamp(std::floor((p_enter.x - pos_hf.x - org.x) / dx),
                                0.0f, static_cast<float>(cells_x - 1));
    const float gz = std::clamp(std::floor((p_enter.z - pos_hf.z - org.z) / dz),
                                0.0f, static_cast<float>(cells_z - 1));
    if (!std::isfinite(gx) || !std::isfinite(gz)) return false;
    int32_t ix = static_cast<int32_t>(gx);
    int32_t iz = static_cast<int32_t>(gz);

    float best_t = t_max;
    Vec3 best_n = Vec3::unit_y();
    bool hit = false;

    // Vertical ray fast path
    if (std::abs(unit_dir.x) <= 1e-7f && std::abs(unit_dir.z) <= 1e-7f) {
        if (test_cell(ix, iz, best_t, best_n)) {
            out_dist = best_t;
            out_point = origin + unit_dir * best_t;
            out_normal = best_n;
            return true;
        }
        return false;
    }

    // 2D Amanatides-Woo grid DDA
    const int32_t step_x = (unit_dir.x > 0.0f) ? 1 : ((unit_dir.x < 0.0f) ? -1 : 0);
    const int32_t step_z = (unit_dir.z > 0.0f) ? 1 : ((unit_dir.z < 0.0f) ? -1 : 0);

    const float next_bx = pos_hf.x + org.x + static_cast<float>(ix + (step_x > 0 ? 1 : 0)) * dx;
    const float next_bz = pos_hf.z + org.z + static_cast<float>(iz + (step_z > 0 ? 1 : 0)) * dz;

    float t_max_x = (step_x != 0) ? ((next_bx - origin.x) / unit_dir.x) : std::numeric_limits<float>::max();
    float t_max_z = (step_z != 0) ? ((next_bz - origin.z) / unit_dir.z) : std::numeric_limits<float>::max();
    const float t_delta_x = (step_x != 0) ? std::abs(dx / unit_dir.x) : std::numeric_limits<float>::max();
    const float t_delta_z = (step_z != 0) ? std::abs(dz / unit_dir.z) : std::numeric_limits<float>::max();

    const int32_t max_steps = cells_x + cells_z + 4;
    for (int32_t step = 0; step < max_steps; ++step) {
        if (test_cell(ix, iz, best_t, best_n)) {
            hit = true;
            // Early exit once DDA has passed best_t
            if (std::min(t_max_x, t_max_z) >= best_t) {
                break;
            }
        }
        if (t_max_x < t_max_z) {
            if (t_max_x > best_t) break;
            ix += step_x;
            t_max_x += t_delta_x;
        } else {
            if (t_max_z > best_t) break;
            iz += step_z;
            t_max_z += t_delta_z;
        }
        if (ix < 0 || ix >= cells_x || iz < 0 || iz >= cells_z) break;
    }

    if (!hit) return false;
    out_dist = best_t;
    out_point = origin + unit_dir * best_t;
    out_normal = best_n;
    return true;
}

bool sweep_shape_against_heightfield(const ColliderShape& moving_shape,
                                     Vec3 start_pos,
                                     Quat moving_rot,
                                     Vec3 unit_dir,
                                     float max_dist,
                                     const terrain::TerrainData& hf,
                                     Vec3 pos_hf,
                                     float max_toi,
                                     float& out_toi,
                                     Vec3& out_point,
                                     Vec3& out_normal,
                                     bool& out_started_overlapping) noexcept {
    if (!hf.is_valid() || !hf_finite(start_pos) || !hf_finite(unit_dir) || !hf_finite(pos_hf) ||
        !std::isfinite(max_dist) || !std::isfinite(max_toi) || max_dist <= 1e-8f || max_toi < 0.0f) return false;
    if (moving_shape.type == ecs::ShapeType::Plane || moving_shape.type == ecs::ShapeType::Heightfield) {
        return false;
    }

    const Quat norm_rot = moving_rot.normalized();

    // 1. Check initial overlap at t = 0
    {
        ContactManifold cm{};
        bool ov = false;
        switch (moving_shape.type) {
            case ecs::ShapeType::Sphere:
                ov = collide_sphere_heightfield(moving_shape, start_pos, hf, pos_hf, cm);
                break;
            case ecs::ShapeType::Capsule:
                ov = collide_capsule_heightfield(moving_shape, start_pos, norm_rot, hf, pos_hf, cm);
                break;
            case ecs::ShapeType::Box:
                ov = collide_box_heightfield(moving_shape, start_pos, norm_rot, hf, pos_hf, cm);
                break;
            default:
                break;
        }
        if (ov && cm.point_count > 0u) {
            uint32_t best_pi = 0u;
            for (uint32_t pi = 1u; pi < cm.point_count; ++pi) {
                if (cm.points[pi].penetration > cm.points[best_pi].penetration) best_pi = pi;
            }
            const float pen = cm.points[best_pi].penetration;
            const Vec3 out_n = hf_safe_norm(-cm.normal, Vec3::unit_y());
            if (pen > 2e-4f || dot(out_n, unit_dir) <= 1e-4f) {
                out_started_overlapping = (pen > 2e-4f);
                out_toi = 0.0f;
                out_normal = out_n;
                out_point = cm.points[best_pi].point_b;
                return true;
            }
            // Grazing touch moving strictly away -> continue testing downstream triangles
        }
    }

    // 2. Sweep against overlapped cells using exact per-triangle Conservative Advancement
    const float sweep_len = max_dist * max_toi;
    const AABB a0 = compute_shape_aabb(moving_shape, start_pos, norm_rot);
    const AABB a1 = compute_shape_aabb(moving_shape, start_pos + unit_dir * sweep_len, norm_rot);
    AABB swept = a0;
    swept.merge(a1);
    swept.expand(1e-3f);

    uint32_t ix0 = 0u, ix1 = 0u, iz0 = 0u, iz1 = 0u;
    bool valid = false;
    cell_range_for_aabb(hf, pos_hf, swept, ix0, ix1, iz0, iz1, valid);
    if (!valid) return false;

    float best_toi = max_toi;
    Vec3 best_pt{};
    Vec3 best_n = Vec3::unit_y();
    bool hit_any = false;

    constexpr float kTol = 1e-4f;
    constexpr int kMaxCa = 16;

    auto sweep_tri = [&](Vec3 a, Vec3 b, Vec3 c) noexcept {
        const float tmax_y = std::max({a.y, b.y, c.y});
        const float tmin_y = std::min({a.y, b.y, c.y});
        if (swept.min.y > tmax_y || swept.max.y < tmin_y) return;

        float t = 0.0f;
        const float limit_d = max_dist * best_toi;
        Vec3 last_n = hf_safe_norm(cross(b - a, c - a), Vec3::unit_y());
        Vec3 last_pt = (a + b + c) * (1.0f / 3.0f);
        bool have_info = false;

        for (int ca = 0; ca < kMaxCa; ++ca) {
            const Vec3 cur_pos = start_pos + unit_dir * t;
            float dist = 0.0f;
            Vec3 ps{}, pt{}, sep_n{};
            const bool sep = shape_triangle_distance(moving_shape, cur_pos, norm_rot, a, b, c,
                                                     dist, ps, pt, sep_n);
            if (!sep || dist <= kTol) {
                const float toi = std::clamp(t / max_dist, 0.0f, best_toi);
                const Vec3 cand_n = (sep && dist > 1e-6f) ? sep_n : (have_info ? last_n : hf_safe_norm(cross(b - a, c - a), Vec3::unit_y()));
                // Ignore grazing hits moving away
                if (toi <= 1e-6f && dot(cand_n, unit_dir) > 1e-4f) return;
                if (!hit_any || toi < best_toi) {
                    hit_any = true;
                    best_toi = toi;
                    best_n = (cand_n.y >= -0.05f) ? cand_n : hf_safe_norm(cross(b - a, c - a), Vec3::unit_y());
                    best_pt = (sep && dist > 1e-6f) ? pt : last_pt;
                }
                return;
            }
            last_n = sep_n;
            last_pt = pt;
            have_info = true;

            const float vn = dot(sep_n, unit_dir);
            if (vn >= -1e-7f) return;
            const float adv = dist / (-vn);
            if (t + adv > limit_d + 1e-5f) return;
            t = std::min(t + adv, limit_d);
        }

        // Final check after CA iterations
        const Vec3 cur_pos = start_pos + unit_dir * t;
        float dist = 0.0f;
        Vec3 ps{}, pt{}, sep_n{};
        const bool sep = shape_triangle_distance(moving_shape, cur_pos, norm_rot, a, b, c,
                                                 dist, ps, pt, sep_n);
        if (!sep || dist <= 5.0f * kTol) {
            const float toi = std::clamp(t / max_dist, 0.0f, best_toi);
            if (!hit_any || toi < best_toi) {
                hit_any = true;
                best_toi = toi;
                best_n = (sep && dist > 1e-6f) ? sep_n : last_n;
                best_pt = (sep && dist > 1e-6f) ? pt : last_pt;
            }
        }
    };

    for (uint32_t iz = iz0; iz <= iz1; ++iz) {
        for (uint32_t ix = ix0; ix <= ix1; ++ix) {
            const Vec3 p00 = hf.vertex_world_pos(ix, iz, pos_hf);
            const Vec3 p10 = hf.vertex_world_pos(ix + 1u, iz, pos_hf);
            const Vec3 p01 = hf.vertex_world_pos(ix, iz + 1u, pos_hf);
            const Vec3 p11 = hf.vertex_world_pos(ix + 1u, iz + 1u, pos_hf);
            sweep_tri(p00, p01, p11);
            sweep_tri(p00, p11, p10);
        }
    }

    if (!hit_any) return false;
    out_started_overlapping = false;
    out_toi = best_toi;
    out_point = best_pt;
    out_normal = best_n;
    return true;
}

} // namespace stratum::physics
