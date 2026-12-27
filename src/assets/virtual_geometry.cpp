#include "stratum/assets/virtual_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::assets {

namespace {

struct PosKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;
    constexpr bool operator==(const PosKey&) const = default;
};

struct PosKeyHash {
    size_t operator()(const PosKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](int64_t v) {
            h ^= static_cast<uint64_t>(v);
            h *= 1099511628211ULL;
        };
        mix(k.x);
        mix(k.y);
        mix(k.z);
        return static_cast<size_t>(h);
    }
};

PosKey make_pos_key(const float p[3]) noexcept {
    constexpr double kScale = 10000.0;
    return PosKey{
        static_cast<int64_t>(std::llround(static_cast<double>(p[0]) * kScale)),
        static_cast<int64_t>(std::llround(static_cast<double>(p[1]) * kScale)),
        static_cast<int64_t>(std::llround(static_cast<double>(p[2]) * kScale)),
    };
}

struct DirPosEdge {
    PosKey a;
    PosKey b;
    constexpr bool operator==(const DirPosEdge&) const = default;
};

struct DirPosEdgeHash {
    size_t operator()(const DirPosEdge& e) const noexcept {
        const PosKeyHash ph{};
        const uint64_t ha = static_cast<uint64_t>(ph(e.a));
        const uint64_t hb = static_cast<uint64_t>(ph(e.b));
        return static_cast<size_t>(ha ^ (hb * 0x9E3779B97F4A7C15ULL + 0x9E3779B9u + (ha << 6) + (ha >> 2)));
    }
};

uint64_t make_undirected_edge_key(uint32_t a, uint32_t b) noexcept {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

uint32_t expand_bits_10(uint32_t v) noexcept {
    v &= 0x3FFu;
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

uint32_t morton_3d_10bit(uint32_t x, uint32_t y, uint32_t z) noexcept {
    return (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z);
}

uint32_t quantize_morton(Vec3 p, Vec3 bmin, Vec3 extent) noexcept {
    const float nx = std::clamp((p.x - bmin.x) / extent.x, 0.0f, 0.9999f);
    const float ny = std::clamp((p.y - bmin.y) / extent.y, 0.0f, 0.9999f);
    const float nz = std::clamp((p.z - bmin.z) / extent.z, 0.0f, 0.9999f);
    return morton_3d_10bit(
        static_cast<uint32_t>(nx * 1023.0f),
        static_cast<uint32_t>(ny * 1023.0f),
        static_cast<uint32_t>(nz * 1023.0f));
}

struct Tri {
    uint32_t v[3]{0u, 0u, 0u};
};

// Symmetric 4x4 Quadric Error Metric in double precision.
struct Quadric {
    double m[10]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    void add_plane(double a, double b, double c, double d, double weight = 1.0) noexcept {
        m[0] += weight * a * a;
        m[1] += weight * a * b;
        m[2] += weight * a * c;
        m[3] += weight * a * d;
        m[4] += weight * b * b;
        m[5] += weight * b * c;
        m[6] += weight * b * d;
        m[7] += weight * c * c;
        m[8] += weight * c * d;
        m[9] += weight * d * d;
    }

    Quadric& operator+=(const Quadric& rhs) noexcept {
        for (int i = 0; i < 10; ++i) m[i] += rhs.m[i];
        return *this;
    }

    [[nodiscard]] Quadric operator+(const Quadric& rhs) const noexcept {
        Quadric r = *this;
        r += rhs;
        return r;
    }

    [[nodiscard]] double evaluate(double x, double y, double z) const noexcept {
        const double v =
            m[0] * x * x + 2.0 * m[1] * x * y + 2.0 * m[2] * x * z + 2.0 * m[3] * x +
            m[4] * y * y + 2.0 * m[5] * y * z + 2.0 * m[6] * y +
            m[7] * z * z + 2.0 * m[8] * z + m[9];
        return (v > 0.0) ? v : 0.0;
    }

    [[nodiscard]] bool solve_optimal(double& out_x, double& out_y, double& out_z) const noexcept {
        const double a00 = m[0], a01 = m[1], a02 = m[2];
        const double a11 = m[4], a12 = m[5], a22 = m[7];
        const double b0 = -m[3], b1 = -m[6], b2 = -m[8];

        const double c00 = a11 * a22 - a12 * a12;
        const double c01 = a02 * a12 - a01 * a22;
        const double c02 = a01 * a12 - a02 * a11;
        const double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (std::abs(det) <= 1e-10) {
            return false;
        }
        const double inv_det = 1.0 / det;
        const double c11 = a00 * a22 - a02 * a02;
        const double c12 = a01 * a02 - a00 * a12;
        const double c22 = a00 * a11 - a01 * a01;

        out_x = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
        out_y = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
        out_z = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;
        return std::isfinite(out_x) && std::isfinite(out_y) && std::isfinite(out_z);
    }
};

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3d sub3(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3d cross3(Vec3d a, Vec3d b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double dot3(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
double len_sq3(Vec3d a) noexcept { return dot3(a, a); }

Float3 safe_norm_f3(Vec3 v, Float3 fallback = {0.0f, 1.0f, 0.0f}) noexcept {
    const float lsq = length_sq(v);
    if (lsq <= 1e-20f || !std::isfinite(lsq)) return fallback;
    const float inv = 1.0f / std::sqrt(lsq);
    return Float3{v.x * inv, v.y * inv, v.z * inv};
}

void compute_sphere_from_verts(const std::vector<PackedVertex>& verts,
                               const std::vector<uint32_t>& vert_ids,
                               float out_sphere[4]) noexcept {
    if (vert_ids.empty()) {
        out_sphere[0] = out_sphere[1] = out_sphere[2] = out_sphere[3] = 0.0f;
        return;
    }
    Vec3 vmin(std::numeric_limits<float>::max());
    Vec3 vmax(std::numeric_limits<float>::lowest());
    for (uint32_t vi : vert_ids) {
        const PackedVertex& pv = verts[vi];
        const Vec3 p(pv.pos[0], pv.pos[1], pv.pos[2]);
        vmin = min(vmin, p);
        vmax = max(vmax, p);
    }
    const Vec3 c = (vmin + vmax) * 0.5f;
    float max_r2 = 0.0f;
    for (uint32_t vi : vert_ids) {
        const PackedVertex& pv = verts[vi];
        const Vec3 p(pv.pos[0], pv.pos[1], pv.pos[2]);
        max_r2 = std::max(max_r2, length_sq(p - c));
    }
    out_sphere[0] = c.x;
    out_sphere[1] = c.y;
    out_sphere[2] = c.z;
    out_sphere[3] = std::sqrt(max_r2);
}

void compute_enclosing_sphere(const std::vector<Float4>& spheres, float out_sphere[4]) noexcept {
    if (spheres.empty()) {
        out_sphere[0] = out_sphere[1] = out_sphere[2] = out_sphere[3] = 0.0f;
        return;
    }
    Vec3 emin(std::numeric_limits<float>::max());
    Vec3 emax(std::numeric_limits<float>::lowest());
    for (const Float4& s : spheres) {
        const Vec3 c(s.x, s.y, s.z);
        const Vec3 r(s.w, s.w, s.w);
        emin = min(emin, c - r);
        emax = max(emax, c + r);
    }
    const Vec3 center = (emin + emax) * 0.5f;
    float rad = 0.0f;
    for (const Float4& s : spheres) {
        const Vec3 c(s.x, s.y, s.z);
        const float d = length(c - center) + s.w;
        rad = std::max(rad, d);
    }
    // Small epsilon guarantees strict mathematical containment after float rounding.
    rad += std::max(rad * 1e-5f, 1e-6f);
    out_sphere[0] = center.x;
    out_sphere[1] = center.y;
    out_sphere[2] = center.z;
    out_sphere[3] = rad;
}

void compute_normal_cone(const std::vector<PackedVertex>& verts,
                         const std::vector<Tri>& tris,
                         int8_t out_axis[3],
                         int8_t& out_cutoff) noexcept {
    std::vector<Vec3> face_normals;
    face_normals.reserve(tris.size());
    Vec3 avg = Vec3::zero();
    for (const Tri& t : tris) {
        const Vec3 p0(verts[t.v[0]].pos[0], verts[t.v[0]].pos[1], verts[t.v[0]].pos[2]);
        const Vec3 p1(verts[t.v[1]].pos[0], verts[t.v[1]].pos[1], verts[t.v[1]].pos[2]);
        const Vec3 p2(verts[t.v[2]].pos[0], verts[t.v[2]].pos[1], verts[t.v[2]].pos[2]);
        const Vec3 fn = cross(p1 - p0, p2 - p0);
        if (length_sq(fn) > 1e-16f) {
            const Vec3 n = normalize(fn);
            face_normals.push_back(n);
            avg += n;
        }
    }
    if (face_normals.empty() || length_sq(avg) <= 1e-12f) {
        out_axis[0] = 0;
        out_axis[1] = 127;
        out_axis[2] = 0;
        out_cutoff = 127;
        return;
    }
    const Vec3 axis = normalize(avg);
    float min_dot = 1.0f;
    for (const Vec3& fn : face_normals) {
        min_dot = std::min(min_dot, dot(fn, axis));
    }
    out_axis[0] = static_cast<int8_t>(std::clamp(std::lround(axis.x * 127.0f), -127L, 127L));
    out_axis[1] = static_cast<int8_t>(std::clamp(std::lround(axis.y * 127.0f), -127L, 127L));
    out_axis[2] = static_cast<int8_t>(std::clamp(std::lround(axis.z * 127.0f), -127L, 127L));
    if (min_dot <= 0.1f) {
        out_cutoff = 127;
    } else {
        const float sin_alpha = std::sqrt(std::max(0.0f, 1.0f - min_dot * min_dot));
        const int q = static_cast<int>(std::ceil(sin_alpha * 127.0f));
        out_cutoff = static_cast<int8_t>(std::clamp(q, -127, 126));
    }
}

// Partitions a triangle list into compact spatial clusters (<= max_verts, <= max_tris)
// via greedy shared-vertex adjacency growth to minimize cluster boundary perimeters.
std::vector<uint32_t> partition_triangles_into_clusters(
    ClusterDag& dag,
    const std::vector<Tri>& tris,
    uint32_t lod_level,
    uint32_t source_group_id,
    float lod_error,
    const float* override_lod_sphere,
    uint32_t max_verts,
    uint32_t max_tris,
    Vec3 mesh_bmin,
    Vec3 mesh_extent) {

    std::vector<uint32_t> created_cluster_ids;
    if (tris.empty()) {
        return created_cluster_ids;
    }

    const uint32_t tri_count = static_cast<uint32_t>(tris.size());
    std::vector<Vec3> centroids(tri_count);
    std::vector<uint32_t> morton_order(tri_count);
    std::vector<uint32_t> morton_codes(tri_count);

    for (uint32_t t = 0u; t < tri_count; ++t) {
        const PackedVertex& v0 = dag.vertices[tris[t].v[0]];
        const PackedVertex& v1 = dag.vertices[tris[t].v[1]];
        const PackedVertex& v2 = dag.vertices[tris[t].v[2]];
        const Vec3 c(
            (v0.pos[0] + v1.pos[0] + v2.pos[0]) / 3.0f,
            (v0.pos[1] + v1.pos[1] + v2.pos[1]) / 3.0f,
            (v0.pos[2] + v1.pos[2] + v2.pos[2]) / 3.0f);
        centroids[t] = c;
        morton_codes[t] = quantize_morton(c, mesh_bmin, mesh_extent);
        morton_order[t] = t;
    }
    std::sort(morton_order.begin(), morton_order.end(), [&](uint32_t a, uint32_t b) {
        return morton_codes[a] < morton_codes[b];
    });

    // Build vertex -> incident triangles adjacency for fast frontier expansion
    std::unordered_map<uint32_t, std::vector<uint32_t>> vert_to_tris;
    vert_to_tris.reserve(tri_count * 2u);
    for (uint32_t t = 0u; t < tri_count; ++t) {
        for (int k = 0; k < 3; ++k) {
            vert_to_tris[tris[t].v[k]].push_back(t);
        }
    }

    std::vector<uint8_t> assigned(tri_count, 0u);
    std::vector<uint32_t> vert_stamp(dag.vertices.size(), 0u);
    std::vector<uint32_t> tri_in_frontier_stamp(tri_count, 0u);
    uint32_t cur_stamp = 1u;

    std::vector<uint32_t> cur_verts;
    std::vector<Tri> cur_tris;
    std::vector<uint32_t> frontier;
    cur_verts.reserve(max_verts);
    cur_tris.reserve(max_tris);
    frontier.reserve(256u);

    auto emit_cluster = [&]() {
        if (cur_tris.empty()) return;

        DagCluster cl{};
        cl.vertex_offset = static_cast<uint32_t>(dag.cluster_vertices.size());
        cl.triangle_offset = static_cast<uint32_t>(dag.cluster_triangles.size());
        cl.index_offset = static_cast<uint32_t>(dag.flat_indices.size());
        cl.vertex_count = static_cast<uint32_t>(cur_verts.size());
        cl.triangle_count = static_cast<uint32_t>(cur_tris.size());
        cl.lod_level = lod_level;
        cl.source_group_id = source_group_id;
        cl.parent_group_id = UINT32_MAX;
        cl.lod_error = lod_error;
        cl.parent_error = kVgeoRootParentError;

        std::unordered_map<uint32_t, uint8_t> g2l;
        g2l.reserve(cur_verts.size() * 2u);
        for (uint32_t i = 0u; i < static_cast<uint32_t>(cur_verts.size()); ++i) {
            g2l.emplace(cur_verts[i], static_cast<uint8_t>(i));
            dag.cluster_vertices.push_back(cur_verts[i]);
        }

        for (const Tri& t : cur_tris) {
            const uint32_t l0 = static_cast<uint32_t>(g2l[t.v[0]]);
            const uint32_t l1 = static_cast<uint32_t>(g2l[t.v[1]]);
            const uint32_t l2 = static_cast<uint32_t>(g2l[t.v[2]]);
            dag.cluster_triangles.push_back(l0 | (l1 << 8u) | (l2 << 16u));
            dag.flat_indices.push_back(t.v[0]);
            dag.flat_indices.push_back(t.v[1]);
            dag.flat_indices.push_back(t.v[2]);
        }

        compute_sphere_from_verts(dag.vertices, cur_verts, cl.bounds_sphere);
        if (override_lod_sphere != nullptr) {
            std::memcpy(cl.lod_sphere, override_lod_sphere, sizeof(cl.lod_sphere));
        } else {
            std::memcpy(cl.lod_sphere, cl.bounds_sphere, sizeof(cl.lod_sphere));
        }
        std::memcpy(cl.parent_sphere, cl.lod_sphere, sizeof(cl.parent_sphere));
        compute_normal_cone(dag.vertices, cur_tris, cl.cone_axis, cl.cone_cutoff);

        const uint32_t cid = static_cast<uint32_t>(dag.clusters.size());
        dag.clusters.push_back(cl);
        created_cluster_ids.push_back(cid);

        cur_verts.clear();
        cur_tris.clear();
        frontier.clear();
    };

    size_t seed_cursor = 0u;
    uint32_t remaining = tri_count;

    while (remaining > 0u) {
        while (seed_cursor < morton_order.size() && assigned[morton_order[seed_cursor]] != 0u) {
            ++seed_cursor;
        }
        if (seed_cursor >= morton_order.size()) {
            break;
        }

        ++cur_stamp;
        cur_verts.clear();
        cur_tris.clear();
        frontier.clear();

        auto add_tri_to_cluster = [&](uint32_t t_idx, Vec3& centroid_sum) {
            assigned[t_idx] = 1u;
            --remaining;
            cur_tris.push_back(tris[t_idx]);
            centroid_sum += centroids[t_idx];
            for (int k = 0; k < 3; ++k) {
                const uint32_t gv = tris[t_idx].v[k];
                if (vert_stamp[gv] != cur_stamp) {
                    vert_stamp[gv] = cur_stamp;
                    cur_verts.push_back(gv);
                    const auto it = vert_to_tris.find(gv);
                    if (it != vert_to_tris.end()) {
                        for (uint32_t nb : it->second) {
                            if (assigned[nb] == 0u && tri_in_frontier_stamp[nb] != cur_stamp) {
                                tri_in_frontier_stamp[nb] = cur_stamp;
                                frontier.push_back(nb);
                            }
                        }
                    }
                }
            }
        };

        Vec3 centroid_sum = Vec3::zero();
        add_tri_to_cluster(morton_order[seed_cursor], centroid_sum);

        while (cur_tris.size() < max_tris && remaining > 0u) {
            const Vec3 cur_center = centroid_sum * (1.0f / static_cast<float>(cur_tris.size()));
            uint32_t best_t = UINT32_MAX;
            float best_score = -std::numeric_limits<float>::infinity();

            // Compact frontier while scoring candidates
            size_t write_idx = 0u;
            for (size_t fi = 0u; fi < frontier.size(); ++fi) {
                const uint32_t cand = frontier[fi];
                if (assigned[cand] != 0u) {
                    continue;
                }
                frontier[write_idx++] = cand;

                uint32_t new_v = 0u;
                uint32_t shared_v = 0u;
                for (int k = 0; k < 3; ++k) {
                    if (vert_stamp[tris[cand].v[k]] == cur_stamp) {
                        ++shared_v;
                    } else {
                        ++new_v;
                    }
                }
                if (cur_verts.size() + new_v > max_verts) {
                    continue;
                }
                const float d2 = length_sq(centroids[cand] - cur_center);
                const float score = static_cast<float>(shared_v) * 100.0f - d2;
                if (score > best_score) {
                    best_score = score;
                    best_t = cand;
                }
            }
            frontier.resize(write_idx);

            if (best_t == UINT32_MAX) {
                // Frontier exhausted (hard normal crease or disconnected island): pull nearby
                // Morton-ordered triangles that fit the vertex budget so hard-edged meshes pack tightly.
                uint32_t scanned = 0u;
                for (size_t sc = seed_cursor; sc < morton_order.size() && scanned < 64u; ++sc) {
                    const uint32_t cand = morton_order[sc];
                    if (assigned[cand] != 0u) continue;
                    ++scanned;
                    uint32_t new_v = 0u;
                    for (int k = 0; k < 3; ++k) {
                        if (vert_stamp[tris[cand].v[k]] != cur_stamp) ++new_v;
                    }
                    if (cur_verts.size() + new_v <= max_verts) {
                        best_t = cand;
                        break;
                    }
                }
                if (best_t == UINT32_MAX) {
                    break;
                }
            }

            add_tri_to_cluster(best_t, centroid_sum);
        }

        emit_cluster();
    }

    return created_cluster_ids;
}

struct GroupSimplifyResult {
    std::vector<Tri> tris;
    float max_error = 0.0f;
    uint32_t locked_vertices = 0u;
    uint32_t collapses_applied = 0u;
};

// Boundary-locked QEM edge-collapse simplifier operating on a local group patch.
// Strict topological link condition + locked group boundary preservation guarantees
// zero cracks across arbitrary mixed-LOD DAG cuts.
GroupSimplifyResult simplify_group_boundary_locked_qem(
    ClusterDag& dag,
    const std::vector<Tri>& in_tris,
    const std::unordered_set<PosKey, PosKeyHash>& external_boundary_pos,
    bool lock_internal_uv_seams,
    uint32_t target_tris) {

    GroupSimplifyResult out{};
    if (in_tris.empty() || target_tris >= static_cast<uint32_t>(in_tris.size())) {
        out.tris = in_tris;
        return out;
    }

    struct LocalVert {
        Vec3d pos{};
        Vec3 normal{};
        Vec3 tangent{};
        Float2 uv{};
        uint32_t global_idx = 0u;
        uint32_t version = 0u;
        bool locked = false;
        bool open_border = false;
        bool moved = false;
        bool alive = true;
        Quadric q{};
        std::vector<uint32_t> tris;
    };

    struct LocalTri {
        uint32_t v[3]{0u, 0u, 0u};
        bool alive = true;
    };

    // Build compact local vertex & triangle index space
    std::unordered_map<uint32_t, uint32_t> g2l;
    g2l.reserve(in_tris.size() * 2u);
    std::vector<LocalVert> verts;
    std::vector<LocalTri> tris;
    tris.reserve(in_tris.size());

    std::unordered_map<PosKey, uint32_t, PosKeyHash> pos_vert_count;
    pos_vert_count.reserve(in_tris.size() * 2u);

    auto get_local_v = [&](uint32_t gv) -> uint32_t {
        auto [it, inserted] = g2l.emplace(gv, static_cast<uint32_t>(verts.size()));
        if (inserted) {
            const PackedVertex& pv = dag.vertices[gv];
            LocalVert lv{};
            lv.pos = {static_cast<double>(pv.pos[0]),
                      static_cast<double>(pv.pos[1]),
                      static_cast<double>(pv.pos[2])};
            const Float3 n = decode_oct_snorm16x2(pv.normal_oct);
            const Float3 t = decode_oct_snorm16x2(pv.tangent_oct);
            lv.normal = Vec3(n);
            lv.tangent = Vec3(t);
            lv.uv = Float2{f16_to_float(pv.uv[0]), f16_to_float(pv.uv[1])};
            lv.global_idx = gv;
            const PosKey pk = make_pos_key(pv.pos);
            if (external_boundary_pos.contains(pk)) {
                lv.locked = true;
            }
            pos_vert_count[pk] += 1u;
            verts.push_back(std::move(lv));
        }
        return it->second;
    };

    for (const Tri& t : in_tris) {
        const uint32_t a = get_local_v(t.v[0]);
        const uint32_t b = get_local_v(t.v[1]);
        const uint32_t c = get_local_v(t.v[2]);
        if (a == b || b == c || c == a) continue;
        const uint32_t tid = static_cast<uint32_t>(tris.size());
        tris.push_back(LocalTri{{a, b, c}, true});
        verts[a].tris.push_back(tid);
        verts[b].tris.push_back(tid);
        verts[c].tris.push_back(tid);
    }

    const uint32_t vcount = static_cast<uint32_t>(verts.size());
    uint32_t alive_tris = static_cast<uint32_t>(tris.size());
    if (alive_tris <= target_tris) {
        out.tris = in_tris;
        return out;
    }

    // Lock UV-seam twins inside intermediate groups so seams never split across cuts
    if (lock_internal_uv_seams) {
        for (LocalVert& lv : verts) {
            const PosKey pk = make_pos_key(dag.vertices[lv.global_idx].pos);
            auto it = pos_vert_count.find(pk);
            if (it != pos_vert_count.end() && it->second > 1u) {
                lv.locked = true;
            }
        }
    }

    // Detect open patch edges (incident_count == 1) and accumulate plane quadrics
    std::unordered_map<uint64_t, uint32_t> edge_tri_count;
    edge_tri_count.reserve(tris.size() * 3u);

    for (uint32_t tid = 0u; tid < static_cast<uint32_t>(tris.size()); ++tid) {
        const LocalTri& t = tris[tid];
        const Vec3d p0 = verts[t.v[0]].pos;
        const Vec3d p1 = verts[t.v[1]].pos;
        const Vec3d p2 = verts[t.v[2]].pos;
        const Vec3d fn = cross3(sub3(p1, p0), sub3(p2, p0));
        const double len = std::sqrt(len_sq3(fn));
        if (len > 1e-14) {
            const double inv_len = 1.0 / len;
            const double nx = fn.x * inv_len;
            const double ny = fn.y * inv_len;
            const double nz = fn.z * inv_len;
            const double d = -(nx * p0.x + ny * p0.y + nz * p0.z);
            for (int k = 0; k < 3; ++k) {
                verts[t.v[k]].q.add_plane(nx, ny, nz, d, 1.0);
            }
        }
        edge_tri_count[make_undirected_edge_key(t.v[0], t.v[1])] += 1u;
        edge_tri_count[make_undirected_edge_key(t.v[1], t.v[2])] += 1u;
        edge_tri_count[make_undirected_edge_key(t.v[2], t.v[0])] += 1u;
    }

    // Mark open border vertices & add perpendicular border-preservation planes
    for (const LocalTri& t : tris) {
        const Vec3d p0 = verts[t.v[0]].pos;
        const Vec3d p1 = verts[t.v[1]].pos;
        const Vec3d p2 = verts[t.v[2]].pos;
        const Vec3d fn = cross3(sub3(p1, p0), sub3(p2, p0));
        const double flen = std::sqrt(len_sq3(fn));
        if (flen <= 1e-14) continue;
        const Vec3d n{fn.x / flen, fn.y / flen, fn.z / flen};

        for (int k = 0; k < 3; ++k) {
            const uint32_t u = t.v[k];
            const uint32_t v = t.v[(k + 1) % 3];
            const uint64_t ek = make_undirected_edge_key(u, v);
            if (edge_tri_count[ek] == 1u) {
                verts[u].open_border = true;
                verts[v].open_border = true;
                const Vec3d edge = sub3(verts[v].pos, verts[u].pos);
                const Vec3d bn = cross3(edge, n);
                const double blen = std::sqrt(len_sq3(bn));
                if (blen > 1e-14) {
                    const double bnx = bn.x / blen;
                    const double bny = bn.y / blen;
                    const double bnz = bn.z / blen;
                    const double bd = -(bnx * verts[u].pos.x + bny * verts[u].pos.y + bnz * verts[u].pos.z);
                    verts[u].q.add_plane(bnx, bny, bnz, bd, 64.0);
                    verts[v].q.add_plane(bnx, bny, bnz, bd, 64.0);
                }
            }
        }
    }

    for (const LocalVert& lv : verts) {
        if (lv.locked) {
            ++out.locked_vertices;
        }
    }

    struct EdgeCandidate {
        double cost = 0.0;
        uint32_t keep = 0u;
        uint32_t rm = 0u;
        uint32_t ver_keep = 0u;
        uint32_t ver_rm = 0u;
        Vec3d target{};
        float interp_t = 0.0f; // 0 = keep, 1 = rm
        bool operator>(const EdgeCandidate& rhs) const noexcept { return cost > rhs.cost; }
    };

    std::priority_queue<EdgeCandidate, std::vector<EdgeCandidate>, std::greater<EdgeCandidate>> heap;

    auto evaluate_and_push_edge = [&](uint32_t a, uint32_t b) {
        if (a == b || !verts[a].alive || !verts[b].alive) return;
        const LocalVert& va = verts[a];
        const LocalVert& vb = verts[b];
        if (va.locked && vb.locked) return;

        // Prevent pulling an unlocked open-mesh border vertex into an interior vertex
        bool a_pinned = va.locked || (va.open_border && !vb.open_border);
        bool b_pinned = vb.locked || (vb.open_border && !va.open_border);
        if (a_pinned && b_pinned) return;

        const Quadric qsum = va.q + vb.q;
        EdgeCandidate cand{};

        if (a_pinned) {
            cand.keep = a;
            cand.rm = b;
            cand.target = va.pos;
            cand.interp_t = 0.0f;
            cand.cost = qsum.evaluate(va.pos.x, va.pos.y, va.pos.z);
        } else if (b_pinned) {
            cand.keep = b;
            cand.rm = a;
            cand.target = vb.pos;
            cand.interp_t = 0.0f;
            cand.cost = qsum.evaluate(vb.pos.x, vb.pos.y, vb.pos.z);
        } else {
            cand.keep = a;
            cand.rm = b;
            const Vec3d mid{
                0.5 * (va.pos.x + vb.pos.x),
                0.5 * (va.pos.y + vb.pos.y),
                0.5 * (va.pos.z + vb.pos.z)
            };
            const double edge_len = std::sqrt(len_sq3(sub3(vb.pos, va.pos)));

            Vec3d best_p = mid;
            double best_cost = qsum.evaluate(mid.x, mid.y, mid.z);
            float best_t = 0.5f;

            const double ca = qsum.evaluate(va.pos.x, va.pos.y, va.pos.z);
            if (ca < best_cost) {
                best_cost = ca;
                best_p = va.pos;
                best_t = 0.0f;
            }
            const double cb = qsum.evaluate(vb.pos.x, vb.pos.y, vb.pos.z);
            if (cb < best_cost) {
                best_cost = cb;
                best_p = vb.pos;
                best_t = 1.0f;
            }

            double ox = 0.0, oy = 0.0, oz = 0.0;
            if (qsum.solve_optimal(ox, oy, oz)) {
                const Vec3d opt{ox, oy, oz};
                const double dist_mid = std::sqrt(len_sq3(sub3(opt, mid)));
                if (dist_mid <= edge_len * 1.5 + 1e-4) {
                    const double co = qsum.evaluate(ox, oy, oz);
                    if (co < best_cost) {
                        best_cost = co;
                        best_p = opt;
                        const Vec3d ab = sub3(vb.pos, va.pos);
                        const double ab2 = len_sq3(ab);
                        best_t = (ab2 > 1e-18)
                            ? static_cast<float>(std::clamp(dot3(sub3(opt, va.pos), ab) / ab2, 0.0, 1.0))
                            : 0.5f;
                    }
                }
            }
            cand.target = best_p;
            cand.cost = best_cost;
            cand.interp_t = best_t;
        }

        cand.ver_keep = verts[cand.keep].version;
        cand.ver_rm = verts[cand.rm].version;
        heap.push(cand);
    };

    // Push all initial unique edges
    for (const auto& [ek, cnt] : edge_tri_count) {
        (void)cnt;
        const uint32_t u = static_cast<uint32_t>(ek >> 32u);
        const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
        evaluate_and_push_edge(u, v);
    }

    std::vector<uint32_t> n_keep;
    std::vector<uint32_t> n_rm;
    n_keep.reserve(32u);
    n_rm.reserve(32u);

    double max_collapse_cost = 0.0;

    while (alive_tris > target_tris && !heap.empty()) {
        const EdgeCandidate cand = heap.top();
        heap.pop();

        const uint32_t keep = cand.keep;
        const uint32_t rm = cand.rm;
        if (!verts[keep].alive || !verts[rm].alive) continue;
        if (verts[keep].version != cand.ver_keep || verts[rm].version != cand.ver_rm) continue;
        if (verts[rm].locked) continue;

        // Topological link condition check: common neighbors must match shared triangles exactly.
        n_keep.clear();
        n_rm.clear();
        uint32_t shared_tris = 0u;

        for (uint32_t tid : verts[keep].tris) {
            if (!tris[tid].alive) continue;
            const LocalTri& t = tris[tid];
            bool has_rm = false;
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = t.v[k];
                if (vi == rm) has_rm = true;
                if (vi != keep && vi != rm) {
                    if (std::find(n_keep.begin(), n_keep.end(), vi) == n_keep.end()) {
                        n_keep.push_back(vi);
                    }
                }
            }
            if (has_rm) ++shared_tris;
        }
        if (shared_tris == 0u) continue;

        for (uint32_t tid : verts[rm].tris) {
            if (!tris[tid].alive) continue;
            const LocalTri& t = tris[tid];
            for (int k = 0; k < 3; ++k) {
                const uint32_t vi = t.v[k];
                if (vi != keep && vi != rm) {
                    if (std::find(n_rm.begin(), n_rm.end(), vi) == n_rm.end()) {
                        n_rm.push_back(vi);
                    }
                }
            }
        }

        uint32_t common_neighbors = 0u;
        for (uint32_t nk : n_keep) {
            if (std::find(n_rm.begin(), n_rm.end(), nk) != n_rm.end()) {
                ++common_neighbors;
            }
        }
        if (common_neighbors != shared_tris) {
            continue;
        }

        // Prevent tetrahedron collapse / duplicate triangles & check normal flips
        bool geometric_ok = true;
        auto check_tri_after_move = [&](uint32_t tid, uint32_t moving_v) -> bool {
            const LocalTri& t = tris[tid];
            Vec3d op[3]{verts[t.v[0]].pos, verts[t.v[1]].pos, verts[t.v[2]].pos};
            Vec3d np[3]{op[0], op[1], op[2]};
            for (int k = 0; k < 3; ++k) {
                if (t.v[k] == moving_v) np[k] = cand.target;
            }
            const Vec3d on = cross3(sub3(op[1], op[0]), sub3(op[2], op[0]));
            const Vec3d nn = cross3(sub3(np[1], np[0]), sub3(np[2], np[0]));
            const double olen2 = len_sq3(on);
            const double nlen2 = len_sq3(nn);
            if (nlen2 <= 1e-18) return false;
            if (olen2 > 1e-18) {
                const double cos_ang = dot3(on, nn) / std::sqrt(olen2 * nlen2);
                if (cos_ang < 0.25) return false;
            }
            return true;
        };

        // Verify no moving triangle from `rm` duplicates an existing triangle at `keep`
        for (uint32_t tid : verts[rm].tris) {
            if (!tris[tid].alive) continue;
            const LocalTri& t = tris[tid];
            if (t.v[0] == keep || t.v[1] == keep || t.v[2] == keep) continue;
            if (!check_tri_after_move(tid, rm)) {
                geometric_ok = false;
                break;
            }
            uint32_t o0 = (t.v[0] == rm) ? t.v[1] : t.v[0];
            uint32_t o1 = (t.v[0] == rm) ? t.v[2] : ((t.v[1] == rm) ? t.v[2] : t.v[1]);
            if (o0 > o1) std::swap(o0, o1);
            for (uint32_t ktid : verts[keep].tris) {
                if (!tris[ktid].alive) continue;
                const LocalTri& kt = tris[ktid];
                if (kt.v[0] == rm || kt.v[1] == rm || kt.v[2] == rm) continue;
                uint32_t k0 = (kt.v[0] == keep) ? kt.v[1] : kt.v[0];
                uint32_t k1 = (kt.v[0] == keep) ? kt.v[2] : ((kt.v[1] == keep) ? kt.v[2] : kt.v[1]);
                if (k0 > k1) std::swap(k0, k1);
                if (k0 == o0 && k1 == o1) {
                    geometric_ok = false;
                    break;
                }
            }
            if (!geometric_ok) break;
        }
        if (!geometric_ok) continue;

        if (!verts[keep].locked) {
            for (uint32_t tid : verts[keep].tris) {
                if (!tris[tid].alive) continue;
                const LocalTri& t = tris[tid];
                if (t.v[0] == rm || t.v[1] == rm || t.v[2] == rm) continue;
                if (!check_tri_after_move(tid, keep)) {
                    geometric_ok = false;
                    break;
                }
            }
            if (!geometric_ok) continue;
        }

        // Apply collapse: rm -> keep
        if (!verts[keep].locked) {
            const float it = cand.interp_t;
            verts[keep].pos = cand.target;
            verts[keep].normal = normalize(verts[keep].normal * (1.0f - it) + verts[rm].normal * it);
            verts[keep].tangent = normalize(verts[keep].tangent * (1.0f - it) + verts[rm].tangent * it);
            verts[keep].uv.x = verts[keep].uv.x * (1.0f - it) + verts[rm].uv.x * it;
            verts[keep].uv.y = verts[keep].uv.y * (1.0f - it) + verts[rm].uv.y * it;
            verts[keep].moved = true;
        }
        verts[keep].q += verts[rm].q;
        verts[keep].open_border = verts[keep].open_border || verts[rm].open_border;
        verts[keep].version += 1u;
        verts[rm].alive = false;
        verts[rm].version += 1u;

        // Rewire triangles incident to rm
        for (uint32_t tid : verts[rm].tris) {
            if (!tris[tid].alive) continue;
            LocalTri& t = tris[tid];
            if (t.v[0] == keep || t.v[1] == keep || t.v[2] == keep) {
                t.alive = false;
                if (alive_tris > 0u) --alive_tris;
            } else {
                for (int k = 0; k < 3; ++k) {
                    if (t.v[k] == rm) t.v[k] = keep;
                }
                verts[keep].tris.push_back(tid);
            }
        }
        verts[rm].tris.clear();

        // Compact dead triangle refs on keep & re-evaluate incident edges
        {
            auto& kt = verts[keep].tris;
            kt.erase(std::remove_if(kt.begin(), kt.end(),
                                    [&](uint32_t tid) { return !tris[tid].alive; }),
                     kt.end());
            std::vector<uint32_t> updated_neighbors;
            updated_neighbors.reserve(kt.size() * 2u);
            for (uint32_t tid : kt) {
                for (int k = 0; k < 3; ++k) {
                    const uint32_t nb = tris[tid].v[k];
                    if (nb != keep && verts[nb].alive &&
                        std::find(updated_neighbors.begin(), updated_neighbors.end(), nb) == updated_neighbors.end()) {
                        updated_neighbors.push_back(nb);
                    }
                }
            }
            for (uint32_t nb : updated_neighbors) {
                evaluate_and_push_edge(keep, nb);
            }
        }

        max_collapse_cost = std::max(max_collapse_cost, cand.cost);
        ++out.collapses_applied;
    }

    // Materialize moved interior vertices into dag.vertices; keep untouched & locked vertices exact.
    std::vector<uint32_t> final_global_idx(vcount, 0u);
    for (uint32_t lv_i = 0u; lv_i < vcount; ++lv_i) {
        const LocalVert& lv = verts[lv_i];
        if (!lv.alive) continue;
        if (lv.moved && !lv.locked) {
            const Float3 pos{
                static_cast<float>(lv.pos.x),
                static_cast<float>(lv.pos.y),
                static_cast<float>(lv.pos.z)
            };
            const Float3 n = safe_norm_f3(lv.normal, {0.0f, 1.0f, 0.0f});
            Vec3 t = lv.tangent - Vec3(n) * dot(Vec3(n), lv.tangent);
            const Float3 tf = safe_norm_f3(t, {1.0f, 0.0f, 0.0f});
            final_global_idx[lv_i] = static_cast<uint32_t>(dag.vertices.size());
            dag.vertices.push_back(pack_vertex(pos, n, tf, lv.uv));
        } else {
            final_global_idx[lv_i] = lv.global_idx;
        }
    }

    out.tris.reserve(alive_tris);
    for (const LocalTri& t : tris) {
        if (!t.alive) continue;
        const uint32_t g0 = final_global_idx[t.v[0]];
        const uint32_t g1 = final_global_idx[t.v[1]];
        const uint32_t g2 = final_global_idx[t.v[2]];
        if (g0 != g1 && g1 != g2 && g2 != g0) {
            out.tris.push_back(Tri{{g0, g1, g2}});
        }
    }
    out.max_error = static_cast<float>(std::sqrt(std::max(0.0, max_collapse_cost)));
    return out;
}

uint64_t fnv1a_64_update(uint64_t hash, const void* data, size_t byte_len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < byte_len; ++i) {
        hash ^= static_cast<uint64_t>(bytes[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t compute_dag_payload_checksum(const ClusterDag& dag) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto feed = [&](const auto& vec) {
        if (!vec.empty()) {
            h = fnv1a_64_update(h, vec.data(), vec.size() * sizeof(vec[0]));
        }
    };
    feed(dag.vertices);
    feed(dag.clusters);
    feed(dag.groups);
    feed(dag.group_input_clusters);
    feed(dag.group_output_clusters);
    feed(dag.cluster_vertices);
    feed(dag.cluster_triangles);
    feed(dag.flat_indices);
    return h;
}

} // namespace

float project_cluster_error_px(const float sphere[4],
                               float error,
                               const Mat4& model,
                               float max_scale,
                               Vec3 camera_pos,
                               float proj_scale_px,
                               float near_z) noexcept {
    if (error <= 0.0f) {
        return 0.0f;
    }
    if (error >= kVgeoRootParentError * 0.5f) {
        return kVgeoRootParentError;
    }
    const Vec4 wp = model * Vec4(sphere[0], sphere[1], sphere[2], 1.0f);
    const Vec3 world_center(wp.x, wp.y, wp.z);
    const float world_radius = std::max(0.0f, sphere[3] * max_scale);
    const float world_error = error * max_scale;
    const float dist = std::max(length(camera_pos - world_center) - world_radius, std::max(near_z, 1e-4f));
    return (world_error * proj_scale_px) / dist;
}

bool cluster_selected_for_cut(const DagCluster& cluster,
                              const Mat4& model,
                              float max_scale,
                              Vec3 camera_pos,
                              float proj_scale_px,
                              float error_threshold_px,
                              float near_z) noexcept {
    const float thresh = std::max(0.0f, error_threshold_px);
    const float self_err = project_cluster_error_px(
        cluster.lod_sphere, cluster.lod_error, model, max_scale, camera_pos, proj_scale_px, near_z);
    if (self_err > thresh) {
        return false;
    }
    if (cluster.parent_error >= kVgeoRootParentError * 0.5f) {
        return true;
    }
    const float par_err = project_cluster_error_px(
        cluster.parent_sphere, cluster.parent_error, model, max_scale, camera_pos, proj_scale_px, near_z);
    return par_err > thresh;
}

std::vector<uint32_t> evaluate_dag_cut(const ClusterDag& dag,
                                       const Mat4& model,
                                       Vec3 camera_pos,
                                       float proj_scale_px,
                                       float error_threshold_px,
                                       float near_z) {
    std::vector<uint32_t> active;
    if (dag.clusters.empty()) {
        return active;
    }
    const float sx = length(model.cols[0].xyz());
    const float sy = length(model.cols[1].xyz());
    const float sz = length(model.cols[2].xyz());
    const float max_scale = std::max({sx, sy, sz, 1e-5f});

    active.reserve(dag.leaf_cluster_count);
    for (uint32_t cid = 0u; cid < static_cast<uint32_t>(dag.clusters.size()); ++cid) {
        if (cluster_selected_for_cut(dag.clusters[cid], model, max_scale,
                                     camera_pos, proj_scale_px, error_threshold_px, near_z)) {
            active.push_back(cid);
        }
    }
    return active;
}

DagCutValidationResult validate_watertight_cut(const ClusterDag& dag,
                                               std::span<const uint32_t> active_cluster_ids) {
    DagCutValidationResult res{};
    if (dag.clusters.empty()) {
        res.diagnostic = "Empty ClusterDag";
        return res;
    }

    const uint32_t ccount = static_cast<uint32_t>(dag.clusters.size());
    std::vector<uint32_t> active_flag(ccount, 0u);
    for (uint32_t cid : active_cluster_ids) {
        if (cid >= ccount) {
            res.diagnostic = "Out-of-range cluster ID in cut";
            return res;
        }
        active_flag[cid] += 1u;
        if (active_flag[cid] > 1u) {
            res.diagnostic = "Duplicate cluster ID in cut";
            return res;
        }
    }
    res.active_cluster_count = static_cast<uint32_t>(active_cluster_ids.size());

    // Propagate coverage top-down through groups (highest LOD -> LOD 0).
    std::vector<uint32_t> total_cov(ccount, 0u);
    for (uint32_t cid = 0u; cid < ccount; ++cid) {
        if (dag.clusters[cid].parent_group_id == UINT32_MAX) {
            total_cov[cid] = active_flag[cid];
        }
    }

    for (size_t gi = dag.groups.size(); gi > 0u; --gi) {
        const ClusterGroup& g = dag.groups[gi - 1u];
        if (g.output_count == 0u) {
            ++res.inconsistent_group_count;
            continue;
        }
        uint32_t min_out = UINT32_MAX;
        uint32_t max_out = 0u;
        for (uint32_t oi = 0u; oi < g.output_count; ++oi) {
            const uint32_t out_cid = dag.group_output_clusters[g.output_offset + oi];
            min_out = std::min(min_out, total_cov[out_cid]);
            max_out = std::max(max_out, total_cov[out_cid]);
        }
        if (min_out != max_out || max_out > 1u) {
            ++res.inconsistent_group_count;
        }
        const uint32_t group_cov = max_out;
        for (uint32_t ii = 0u; ii < g.input_count; ++ii) {
            const uint32_t in_cid = dag.group_input_clusters[g.input_offset + ii];
            total_cov[in_cid] = active_flag[in_cid] + group_cov;
        }
    }

    for (uint32_t cid = 0u; cid < ccount; ++cid) {
        if (dag.clusters[cid].source_group_id == UINT32_MAX) {
            if (total_cov[cid] == 0u) {
                ++res.uncovered_leaf_count;
            } else if (total_cov[cid] > 1u) {
                ++res.double_covered_leaf_count;
            }
        }
    }

    // Count unmatched directed half-edges across all active cut triangles (by quantized 3D position)
    std::unordered_map<DirPosEdge, int32_t, DirPosEdgeHash> half_edge_balance;
    half_edge_balance.reserve(active_cluster_ids.size() * 192u);

    for (uint32_t cid : active_cluster_ids) {
        const DagCluster& cl = dag.clusters[cid];
        res.active_triangle_count += cl.triangle_count;
        for (uint32_t ti = 0u; ti < cl.triangle_count; ++ti) {
            const uint32_t i0 = dag.flat_indices[cl.index_offset + ti * 3u + 0u];
            const uint32_t i1 = dag.flat_indices[cl.index_offset + ti * 3u + 1u];
            const uint32_t i2 = dag.flat_indices[cl.index_offset + ti * 3u + 2u];
            const PosKey p[3] = {
                make_pos_key(dag.vertices[i0].pos),
                make_pos_key(dag.vertices[i1].pos),
                make_pos_key(dag.vertices[i2].pos),
            };
            for (int k = 0; k < 3; ++k) {
                const PosKey& a = p[k];
                const PosKey& b = p[(k + 1) % 3];
                if (a == b) continue;
                const DirPosEdge fwd{a, b};
                const DirPosEdge rev{b, a};
                auto rit = half_edge_balance.find(rev);
                if (rit != half_edge_balance.end() && rit->second > 0) {
                    rit->second -= 1;
                } else {
                    half_edge_balance[fwd] += 1;
                }
            }
        }
    }

    uint32_t open_edges = 0u;
    for (const auto& [e, count] : half_edge_balance) {
        (void)e;
        if (count > 0) {
            open_edges += static_cast<uint32_t>(count);
        }
    }
    res.open_boundary_edge_count = open_edges;

    res.valid = (res.uncovered_leaf_count == 0u &&
                 res.double_covered_leaf_count == 0u &&
                 res.inconsistent_group_count == 0u);
    if (!res.valid) {
        res.diagnostic = "Watertight cut invariant violated: uncovered=" +
                         std::to_string(res.uncovered_leaf_count) +
                         ", double_covered=" + std::to_string(res.double_covered_leaf_count) +
                         ", inconsistent_groups=" + std::to_string(res.inconsistent_group_count);
    }
    return res;
}

ClusterDag build_cluster_dag(const MeshData& mesh, const ClusterDagBuildConfig& cfg) {
    ClusterDag dag{};
    if (mesh.vertices.empty() || mesh.indices.size() < 3u) {
        return dag;
    }

    const uint32_t max_verts = std::clamp(cfg.max_cluster_vertices, 12u, kVgeoMaxClusterVertices);
    const uint32_t max_tris = std::clamp(cfg.max_cluster_triangles, 4u, kVgeoMaxClusterTriangles);
    const uint32_t target_group_size = std::clamp(cfg.target_group_size, 2u, 8u);
    const uint32_t max_levels = std::clamp(cfg.max_lod_levels, 1u, kVgeoMaxDagLevels);
    const float target_ratio = std::clamp(cfg.simplify_target_ratio, 0.25f, 0.85f);

    MeshData bounded = mesh;
    if (bounded.aabb_min == bounded.aabb_max) {
        compute_mesh_bounds(bounded);
    }

    dag.vertices = bounded.vertices;
    dag.aabb_min = bounded.aabb_min;
    dag.aabb_max = bounded.aabb_max;
    dag.bounding_sphere = bounded.bounding_sphere;

    const Vec3 bmin(bounded.aabb_min);
    const Vec3 bmax(bounded.aabb_max);
    const Vec3 extent = max(bmax - bmin, Vec3(1e-5f));

    const uint32_t base_vcount = static_cast<uint32_t>(dag.vertices.size());
    std::vector<Tri> lod0_tris;
    lod0_tris.reserve(bounded.indices.size() / 3u);
    for (size_t i = 0u; i + 2u < bounded.indices.size(); i += 3u) {
        const uint32_t i0 = bounded.indices[i + 0u];
        const uint32_t i1 = bounded.indices[i + 1u];
        const uint32_t i2 = bounded.indices[i + 2u];
        if (i0 < base_vcount && i1 < base_vcount && i2 < base_vcount &&
            i0 != i1 && i1 != i2 && i2 != i0) {
            lod0_tris.push_back(Tri{{i0, i1, i2}});
        }
    }
    if (lod0_tris.empty()) {
        return dag;
    }

    // Level 0 leaf clusters
    std::vector<uint32_t> cur_level = partition_triangles_into_clusters(
        dag, lod0_tris, 0u, UINT32_MAX, 0.0f, nullptr, max_verts, max_tris, bmin, extent);
    dag.leaf_cluster_count = static_cast<uint32_t>(cur_level.size());
    dag.lod_count = 1u;

    auto extract_cluster_tris = [&](uint32_t cid, std::vector<Tri>& out_tris) {
        const DagCluster& cl = dag.clusters[cid];
        for (uint32_t ti = 0u; ti < cl.triangle_count; ++ti) {
            out_tris.push_back(Tri{{
                dag.flat_indices[cl.index_offset + ti * 3u + 0u],
                dag.flat_indices[cl.index_offset + ti * 3u + 1u],
                dag.flat_indices[cl.index_offset + ti * 3u + 2u],
            }});
        }
    };

    // Bottom-up hierarchical DAG construction
    for (uint32_t level = 0u; level + 1u < max_levels && cur_level.size() > 1u; ++level) {
        const uint32_t n = static_cast<uint32_t>(cur_level.size());

        // Build per-cluster quantized vertex sets to measure shared boundaries between clusters
        std::unordered_map<PosKey, std::vector<uint32_t>, PosKeyHash> pos_to_local_clusters;
        pos_to_local_clusters.reserve(static_cast<size_t>(n) * 48u);

        for (uint32_t li = 0u; li < n; ++li) {
            const DagCluster& cl = dag.clusters[cur_level[li]];
            std::unordered_set<PosKey, PosKeyHash> seen_in_cl;
            seen_in_cl.reserve(cl.vertex_count * 2u);
            for (uint32_t vi = 0u; vi < cl.vertex_count; ++vi) {
                const uint32_t gv = dag.cluster_vertices[cl.vertex_offset + vi];
                const PosKey pk = make_pos_key(dag.vertices[gv].pos);
                if (seen_in_cl.insert(pk).second) {
                    pos_to_local_clusters[pk].push_back(li);
                }
            }
        }

        // Cluster-to-cluster adjacency weights (number of shared boundary vertices)
        std::vector<std::unordered_map<uint32_t, uint32_t>> adj(n);
        for (const auto& [pk, clist] : pos_to_local_clusters) {
            (void)pk;
            if (clist.size() < 2u || clist.size() > 16u) continue;
            for (size_t a = 0u; a < clist.size(); ++a) {
                for (size_t b = a + 1u; b < clist.size(); ++b) {
                    adj[clist[a]][clist[b]] += 1u;
                    adj[clist[b]][clist[a]] += 1u;
                }
            }
        }

        // Order seeds spatially by Morton code
        std::vector<uint32_t> order(n);
        std::vector<uint32_t> cl_morton(n);
        for (uint32_t li = 0u; li < n; ++li) {
            const DagCluster& cl = dag.clusters[cur_level[li]];
            cl_morton[li] = quantize_morton(
                Vec3(cl.bounds_sphere[0], cl.bounds_sphere[1], cl.bounds_sphere[2]), bmin, extent);
            order[li] = li;
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return cl_morton[a] < cl_morton[b];
        });

        // Partition clusters at `level` into disjoint spatial groups of size ~target_group_size
        std::vector<std::vector<uint32_t>> raw_groups;
        if (n <= target_group_size) {
            // Final root convergence group: merge all remaining clusters with zero external locks
            std::vector<uint32_t> all(n);
            for (uint32_t li = 0u; li < n; ++li) all[li] = li;
            raw_groups.push_back(std::move(all));
        } else {
            std::vector<uint8_t> grouped(n, 0u);
            for (uint32_t seed : order) {
                if (grouped[seed] != 0u) continue;
                std::vector<uint32_t> grp;
                grp.reserve(target_group_size);
                grp.push_back(seed);
                grouped[seed] = 1u;

                while (grp.size() < target_group_size) {
                    uint32_t best_nb = UINT32_MAX;
                    double best_score = -1.0;

                    // Prefer neighbors with maximum shared boundary weight with the current group
                    std::unordered_map<uint32_t, uint32_t> cand_weights;
                    for (uint32_t member : grp) {
                        for (const auto& [nb, w] : adj[member]) {
                            if (grouped[nb] == 0u) {
                                cand_weights[nb] += w;
                            }
                        }
                    }

                    Vec3 g_center = Vec3::zero();
                    for (uint32_t member : grp) {
                        const DagCluster& cl = dag.clusters[cur_level[member]];
                        g_center += Vec3(cl.bounds_sphere[0], cl.bounds_sphere[1], cl.bounds_sphere[2]);
                    }
                    g_center = g_center * (1.0f / static_cast<float>(grp.size()));

                    for (const auto& [nb, w] : cand_weights) {
                        const DagCluster& ncl = dag.clusters[cur_level[nb]];
                        const float d = length(Vec3(ncl.bounds_sphere[0], ncl.bounds_sphere[1], ncl.bounds_sphere[2]) - g_center);
                        const double sc = static_cast<double>(w) * 100.0 - static_cast<double>(d);
                        if (best_nb == UINT32_MAX || sc > best_score) {
                            best_score = sc;
                            best_nb = nb;
                        }
                    }
                    if (best_nb == UINT32_MAX) {
                        // Fallback: nearest unassigned cluster spatially
                        float best_d2 = std::numeric_limits<float>::max();
                        for (uint32_t li = 0u; li < n; ++li) {
                            if (grouped[li] != 0u) continue;
                            const DagCluster& ncl = dag.clusters[cur_level[li]];
                            const float d2 = length_sq(Vec3(ncl.bounds_sphere[0], ncl.bounds_sphere[1], ncl.bounds_sphere[2]) - g_center);
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best_nb = li;
                            }
                        }
                    }
                    if (best_nb == UINT32_MAX) break;
                    grp.push_back(best_nb);
                    grouped[best_nb] = 1u;
                }
                raw_groups.push_back(std::move(grp));
            }

            // Merge any trailing singleton group into an adjacent/nearest existing group
            if (raw_groups.size() > 1u && raw_groups.back().size() == 1u) {
                const uint32_t lone = raw_groups.back()[0];
                raw_groups.pop_back();
                size_t best_g = 0u;
                uint32_t best_w = 0u;
                for (size_t gi = 0u; gi < raw_groups.size(); ++gi) {
                    uint32_t w = 0u;
                    for (uint32_t m : raw_groups[gi]) {
                        auto it = adj[lone].find(m);
                        if (it != adj[lone].end()) w += it->second;
                    }
                    if (w > best_w) {
                        best_w = w;
                        best_g = gi;
                    }
                }
                raw_groups[best_g].push_back(lone);
            }
        }

        // Determine cluster -> group assignment and global group-boundary positions
        std::vector<uint32_t> local_to_group(n, 0u);
        for (uint32_t gi = 0u; gi < static_cast<uint32_t>(raw_groups.size()); ++gi) {
            for (uint32_t li : raw_groups[gi]) {
                local_to_group[li] = gi;
            }
        }

        std::unordered_set<PosKey, PosKeyHash> group_boundary_pos;
        if (raw_groups.size() > 1u) {
            group_boundary_pos.reserve(pos_to_local_clusters.size() / 4u + 16u);
            for (const auto& [pk, clist] : pos_to_local_clusters) {
                if (clist.size() < 2u) continue;
                const uint32_t g0 = local_to_group[clist[0]];
                for (size_t i = 1u; i < clist.size(); ++i) {
                    if (local_to_group[clist[i]] != g0) {
                        group_boundary_pos.insert(pk);
                        break;
                    }
                }
            }
        }

        const bool is_final_single_group = (raw_groups.size() == 1u);
        const size_t saved_clusters_size = dag.clusters.size();
        const size_t saved_groups_size = dag.groups.size();
        const size_t saved_gin_size = dag.group_input_clusters.size();
        const size_t saved_gout_size = dag.group_output_clusters.size();
        const size_t saved_cverts_size = dag.cluster_vertices.size();
        const size_t saved_ctris_size = dag.cluster_triangles.size();
        const size_t saved_flat_size = dag.flat_indices.size();
        const size_t saved_verts_size = dag.vertices.size();

        std::vector<uint32_t> next_level;
        next_level.reserve(cur_level.size() / 2u + 4u);

        for (const std::vector<uint32_t>& grp : raw_groups) {
            std::vector<Tri> merged_tris;
            std::vector<Float4> input_spheres;
            input_spheres.reserve(grp.size() * 2u);
            float max_child_err = 0.0f;

            for (uint32_t li : grp) {
                const uint32_t cid = cur_level[li];
                const DagCluster& cl = dag.clusters[cid];
                extract_cluster_tris(cid, merged_tris);
                input_spheres.push_back(Float4{
                    cl.bounds_sphere[0], cl.bounds_sphere[1], cl.bounds_sphere[2], cl.bounds_sphere[3]});
                input_spheres.push_back(Float4{
                    cl.lod_sphere[0], cl.lod_sphere[1], cl.lod_sphere[2], cl.lod_sphere[3]});
                max_child_err = std::max(max_child_err, cl.lod_error);
            }

            const uint32_t target_tris = is_final_single_group
                ? std::min<uint32_t>(max_tris, std::max<uint32_t>(12u, static_cast<uint32_t>(
                      std::lround(static_cast<float>(merged_tris.size()) * target_ratio))))
                : std::max<uint32_t>(4u, static_cast<uint32_t>(
                      std::lround(static_cast<float>(merged_tris.size()) * target_ratio)));

            const GroupSimplifyResult simp = simplify_group_boundary_locked_qem(
                dag, merged_tris, group_boundary_pos, !is_final_single_group, target_tris);

            float group_sphere[4]{};
            compute_enclosing_sphere(input_spheres, group_sphere);
            const float min_step = std::max(group_sphere[3] * 1e-4f, 1e-5f);
            const float group_error = std::max(simp.max_error, max_child_err + min_step);

            const uint32_t group_id = static_cast<uint32_t>(dag.groups.size());
            ClusterGroup cg{};
            cg.lod_level = level;
            cg.error = group_error;
            std::memcpy(cg.sphere, group_sphere, sizeof(cg.sphere));
            cg.input_offset = static_cast<uint32_t>(dag.group_input_clusters.size());
            cg.input_count = static_cast<uint32_t>(grp.size());
            cg.locked_boundary_vertices = simp.locked_vertices;

            for (uint32_t li : grp) {
                const uint32_t cid = cur_level[li];
                dag.group_input_clusters.push_back(cid);
                dag.clusters[cid].parent_group_id = group_id;
                dag.clusters[cid].parent_error = group_error;
                std::memcpy(dag.clusters[cid].parent_sphere, group_sphere, sizeof(group_sphere));
            }

            std::vector<uint32_t> out_cids = partition_triangles_into_clusters(
                dag, simp.tris, level + 1u, group_id, group_error, group_sphere,
                max_verts, max_tris, bmin, extent);

            cg.output_offset = static_cast<uint32_t>(dag.group_output_clusters.size());
            cg.output_count = static_cast<uint32_t>(out_cids.size());
            for (uint32_t ocid : out_cids) {
                dag.group_output_clusters.push_back(ocid);
                next_level.push_back(ocid);
            }
            dag.groups.push_back(cg);
        }

        if (next_level.empty() || next_level.size() >= cur_level.size()) {
            // Roll back stalled level and leave cur_level as clean root clusters
            dag.clusters.resize(saved_clusters_size);
            dag.groups.resize(saved_groups_size);
            dag.group_input_clusters.resize(saved_gin_size);
            dag.group_output_clusters.resize(saved_gout_size);
            dag.cluster_vertices.resize(saved_cverts_size);
            dag.cluster_triangles.resize(saved_ctris_size);
            dag.flat_indices.resize(saved_flat_size);
            dag.vertices.resize(saved_verts_size);
            for (uint32_t cid : cur_level) {
                dag.clusters[cid].parent_group_id = UINT32_MAX;
                dag.clusters[cid].parent_error = kVgeoRootParentError;
                std::memcpy(dag.clusters[cid].parent_sphere,
                            dag.clusters[cid].lod_sphere,
                            sizeof(dag.clusters[cid].parent_sphere));
            }
            break;
        }

        cur_level = std::move(next_level);
        dag.lod_count = level + 2u;
    }

    dag.root_cluster_count = static_cast<uint32_t>(cur_level.size());
    return dag;
}

Status save_stvgeo(const std::filesystem::path& path, const ClusterDag& dag) {
    if (dag.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Cannot save empty ClusterDag"));
    }

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open .stvgeo for writing: " + path.string()));
    }

    StVgeoHeader hdr{};
    hdr.magic = kStVgeoMagic;
    hdr.version = kStVgeoVersion;
    hdr.vertex_count = static_cast<uint32_t>(dag.vertices.size());
    hdr.cluster_count = static_cast<uint32_t>(dag.clusters.size());
    hdr.group_count = static_cast<uint32_t>(dag.groups.size());
    hdr.group_input_count = static_cast<uint32_t>(dag.group_input_clusters.size());
    hdr.group_output_count = static_cast<uint32_t>(dag.group_output_clusters.size());
    hdr.cluster_vertex_count = static_cast<uint32_t>(dag.cluster_vertices.size());
    hdr.cluster_triangle_count = static_cast<uint32_t>(dag.cluster_triangles.size());
    hdr.flat_index_count = static_cast<uint32_t>(dag.flat_indices.size());
    hdr.lod_count = dag.lod_count;
    hdr.leaf_cluster_count = dag.leaf_cluster_count;
    hdr.root_cluster_count = dag.root_cluster_count;
    hdr.payload_checksum = compute_dag_payload_checksum(dag);
    hdr.aabb_min[0] = dag.aabb_min.x;
    hdr.aabb_min[1] = dag.aabb_min.y;
    hdr.aabb_min[2] = dag.aabb_min.z;
    hdr.aabb_max[0] = dag.aabb_max.x;
    hdr.aabb_max[1] = dag.aabb_max.y;
    hdr.aabb_max[2] = dag.aabb_max.z;
    hdr.bounding_sphere[0] = dag.bounding_sphere.x;
    hdr.bounding_sphere[1] = dag.bounding_sphere.y;
    hdr.bounding_sphere[2] = dag.bounding_sphere.z;
    hdr.bounding_sphere[3] = dag.bounding_sphere.w;

    auto write_vec = [&](const auto& vec) -> bool {
        if (vec.empty()) return true;
        f.write(reinterpret_cast<const char*>(vec.data()),
                static_cast<std::streamsize>(vec.size() * sizeof(vec[0])));
        return f.good();
    };

    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    const bool ok = f.good() &&
                    write_vec(dag.vertices) &&
                    write_vec(dag.clusters) &&
                    write_vec(dag.groups) &&
                    write_vec(dag.group_input_clusters) &&
                    write_vec(dag.group_output_clusters) &&
                    write_vec(dag.cluster_vertices) &&
                    write_vec(dag.cluster_triangles) &&
                    write_vec(dag.flat_indices);
    if (!ok) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed while writing .stvgeo: " + path.string()));
    }
    return {};
}

Result<ClusterDag> load_stvgeo(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to open .stvgeo: " + path.string()));
    }

    StVgeoHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f.good()) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Truncated .stvgeo header: " + path.string()));
    }
    if (hdr.magic != kStVgeoMagic) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Invalid .stvgeo magic: " + path.string()));
    }
    if (hdr.version != kStVgeoVersion) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "Unsupported .stvgeo version: " + std::to_string(hdr.version)));
    }
    if (hdr.cluster_count == 0u || hdr.vertex_count == 0u) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Empty .stvgeo payload: " + path.string()));
    }

    ClusterDag dag{};
    dag.vertices.resize(hdr.vertex_count);
    dag.clusters.resize(hdr.cluster_count);
    dag.groups.resize(hdr.group_count);
    dag.group_input_clusters.resize(hdr.group_input_count);
    dag.group_output_clusters.resize(hdr.group_output_count);
    dag.cluster_vertices.resize(hdr.cluster_vertex_count);
    dag.cluster_triangles.resize(hdr.cluster_triangle_count);
    dag.flat_indices.resize(hdr.flat_index_count);

    auto read_vec = [&](auto& vec) -> bool {
        if (vec.empty()) return true;
        f.read(reinterpret_cast<char*>(vec.data()),
               static_cast<std::streamsize>(vec.size() * sizeof(vec[0])));
        return f.good();
    };

    const bool ok = read_vec(dag.vertices) &&
                    read_vec(dag.clusters) &&
                    read_vec(dag.groups) &&
                    read_vec(dag.group_input_clusters) &&
                    read_vec(dag.group_output_clusters) &&
                    read_vec(dag.cluster_vertices) &&
                    read_vec(dag.cluster_triangles) &&
                    read_vec(dag.flat_indices);
    if (!ok) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Truncated .stvgeo body: " + path.string()));
    }

    const uint64_t actual_checksum = compute_dag_payload_checksum(dag);
    if (actual_checksum != hdr.payload_checksum) {
        return std::unexpected(make_error(ErrorCode::ParseError,
                                          "Corrupt .stvgeo payload checksum mismatch: " + path.string()));
    }

    // Validate cluster/group index bounds so corrupt files cannot cause OOB access
    for (const DagCluster& cl : dag.clusters) {
        if (cl.vertex_count > kVgeoMaxClusterVertices ||
            cl.triangle_count > kVgeoMaxClusterTriangles ||
            static_cast<uint64_t>(cl.vertex_offset) + cl.vertex_count > dag.cluster_vertices.size() ||
            static_cast<uint64_t>(cl.triangle_offset) + cl.triangle_count > dag.cluster_triangles.size() ||
            static_cast<uint64_t>(cl.index_offset) + static_cast<uint64_t>(cl.triangle_count) * 3u > dag.flat_indices.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Out-of-bounds cluster slice in .stvgeo"));
        }
    }
    for (const ClusterGroup& cg : dag.groups) {
        if (static_cast<uint64_t>(cg.input_offset) + cg.input_count > dag.group_input_clusters.size() ||
            static_cast<uint64_t>(cg.output_offset) + cg.output_count > dag.group_output_clusters.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError,
                                              "Out-of-bounds group slice in .stvgeo"));
        }
    }

    dag.aabb_min = {hdr.aabb_min[0], hdr.aabb_min[1], hdr.aabb_min[2]};
    dag.aabb_max = {hdr.aabb_max[0], hdr.aabb_max[1], hdr.aabb_max[2]};
    dag.bounding_sphere = {hdr.bounding_sphere[0], hdr.bounding_sphere[1],
                           hdr.bounding_sphere[2], hdr.bounding_sphere[3]};
    dag.lod_count = hdr.lod_count;
    dag.leaf_cluster_count = hdr.leaf_cluster_count;
    dag.root_cluster_count = hdr.root_cluster_count;
    return dag;
}

} // namespace stratum::assets
