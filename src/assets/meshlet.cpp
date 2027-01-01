#include "stratum/assets/meshlet.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::assets {

namespace {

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

struct Triangle {
    uint32_t i[3]{};
};

constexpr uint32_t kMaxGridRes = 64u;

Vec3 vertex_pos(const PackedVertex& v) noexcept {
    return {v.pos[0], v.pos[1], v.pos[2]};
}

Vec3 unit_or_zero(Vec3 v) noexcept {
    const float len = length(v);
    return len > 1e-12f ? v * (1.0f / len) : Vec3(0.0f, 0.0f, 0.0f);
}

struct SimplifiedMesh {
    std::vector<Triangle> triangles;
    float old_area = 0.0f;
    float new_area = 0.0f;
    float misfit_area = 0.0f; // where the normals face away from the surface, because no vertex there suits it

    // Thin bars and boards get crushed when the grid is coarser than they are. That costs more than it saves.
    [[nodiscard]] bool looks_like_the_original() const noexcept {
        return new_area > 0.85f * old_area && new_area < 1.15f * old_area && misfit_area < 0.05f * new_area;
    }
};

// Moves the corners of every grid cell to one place, the outermost corner of that cell, so that the outline stays. The
// result uses only vertices of `mesh`. Several vertices can share that place, one for each face that meets there; every
// triangle takes the ones that suit it, because the normal and the picture of a neighbouring face would show as a dark
// or smeared patch.
SimplifiedMesh simplify_spatial_clustering(const MeshData& mesh, const std::vector<Triangle>& src_tris, uint32_t grid_res) {
    if (src_tris.empty()) {
        return {};
    }
    const Vec3 bmin(mesh.aabb_min);
    const Vec3 bmax(mesh.aabb_max);
    const Vec3 extent = max(bmax - bmin, Vec3(1e-5f));
    const float g = static_cast<float>(std::clamp(grid_res, 2u, kMaxGridRes));

    struct Cell {
        uint32_t anchor = 0;
        float outwardness = -1.0f;
        std::vector<uint32_t> at_anchor; // the vertices in the same place as `anchor`
    };
    std::unordered_map<uint64_t, uint32_t> cell_ids;
    cell_ids.reserve(mesh.vertices.size());
    std::vector<Cell> cells;
    std::vector<uint32_t> cell_of(mesh.vertices.size(), 0);

    for (uint32_t vi = 0; vi < static_cast<uint32_t>(mesh.vertices.size()); ++vi) {
        const PackedVertex& pv = mesh.vertices[vi];
        const float nx = std::clamp((pv.pos[0] - bmin.x) / extent.x, 0.0f, 0.9999f);
        const float ny = std::clamp((pv.pos[1] - bmin.y) / extent.y, 0.0f, 0.9999f);
        const float nz = std::clamp((pv.pos[2] - bmin.z) / extent.z, 0.0f, 0.9999f);
        const uint64_t key = (static_cast<uint64_t>(nx * g) << 40) |
                             (static_cast<uint64_t>(ny * g) << 20) |
                             static_cast<uint64_t>(nz * g);
        const auto [it, inserted] = cell_ids.emplace(key, static_cast<uint32_t>(cells.size()));
        if (inserted) {
            cells.emplace_back();
        }
        cell_of[vi] = it->second;
        Cell& cell = cells[it->second];
        const float outwardness = std::abs(nx - 0.5f) + std::abs(ny - 0.5f) + std::abs(nz - 0.5f);
        if (outwardness > cell.outwardness) {
            cell.anchor = vi;
            cell.outwardness = outwardness;
        }
    }
    for (uint32_t vi = 0; vi < static_cast<uint32_t>(mesh.vertices.size()); ++vi) {
        Cell& cell = cells[cell_of[vi]];
        const PackedVertex& anchor = mesh.vertices[cell.anchor];
        if (std::equal(std::begin(anchor.pos), std::end(anchor.pos), std::begin(mesh.vertices[vi].pos))) {
            cell.at_anchor.push_back(vi);
        }
    }

    // The vertex at the anchor of `from`'s cell whose normal is closest to `wanted`; among equals, the one whose place in
    // the picture is closest to the old one.
    const auto pick_vertex = [&](uint32_t from, Vec3 wanted) {
        const Cell& cell = cells[cell_of[from]];
        if (cell.at_anchor.size() == 1) {
            return cell.at_anchor.front();
        }
        float best_match = -2.0f;
        for (const uint32_t vi : cell.at_anchor) {
            best_match = std::max(best_match, dot(Vec3(decode_oct_snorm16x2(mesh.vertices[vi].normal_oct)), wanted));
        }
        const float u = f16_to_float(mesh.vertices[from].uv[0]);
        const float v = f16_to_float(mesh.vertices[from].uv[1]);
        uint32_t best = cell.anchor;
        float best_distance = std::numeric_limits<float>::max();
        for (const uint32_t vi : cell.at_anchor) {
            const PackedVertex& cand = mesh.vertices[vi];
            if (dot(Vec3(decode_oct_snorm16x2(cand.normal_oct)), wanted) < best_match - 0.05f) {
                continue;
            }
            const float distance = std::abs(f16_to_float(cand.uv[0]) - u) + std::abs(f16_to_float(cand.uv[1]) - v);
            if (distance < best_distance) {
                best = vi;
                best_distance = distance;
            }
        }
        return best;
    };

    SimplifiedMesh out;
    out.triangles.reserve(src_tris.size());
    std::unordered_set<uint64_t> seen; // three cells in winding order: the two sides of a sheet are two triangles
    seen.reserve(src_tris.size());
    constexpr uint32_t kCellBits = 21;
    static_assert(uint64_t{kMaxGridRes} * kMaxGridRes * kMaxGridRes <= (uint64_t{1} << kCellBits));
    const auto twice_normal = [&](uint32_t a, uint32_t b, uint32_t c) {
        const Vec3 pa = vertex_pos(mesh.vertices[a]);
        return cross(vertex_pos(mesh.vertices[b]) - pa, vertex_pos(mesh.vertices[c]) - pa);
    };

    for (const Triangle& t : src_tris) {
        const Vec3 old_cross = twice_normal(t.i[0], t.i[1], t.i[2]);
        out.old_area += length(old_cross) * 0.5f;
        std::array<uint32_t, 3> corner_cells{cell_of[t.i[0]], cell_of[t.i[1]], cell_of[t.i[2]]};
        if (corner_cells[0] == corner_cells[1] || corner_cells[1] == corner_cells[2] || corner_cells[2] == corner_cells[0]) {
            continue;
        }
        const Vec3 new_cross = twice_normal(
            cells[corner_cells[0]].anchor, cells[corner_cells[1]].anchor, cells[corner_cells[2]].anchor);
        const Vec3 old_normal = unit_or_zero(old_cross);
        const Vec3 new_normal = unit_or_zero(new_cross);
        if (dot(new_normal, new_normal) < 0.5f || dot(old_normal, new_normal) < 0.0f) {
            continue; // squeezed flat or folded over
        }
        std::rotate(corner_cells.begin(), std::min_element(corner_cells.begin(), corner_cells.end()), corner_cells.end());
        if (!seen.insert((uint64_t{corner_cells[0]} << (2 * kCellBits)) | (uint64_t{corner_cells[1]} << kCellBits) |
                         corner_cells[2]).second) {
            continue;
        }
        const float new_area = length(new_cross) * 0.5f;
        out.new_area += new_area;
        Triangle moved{};
        for (size_t k = 0; k < 3; ++k) {
            // The shading normal turns along with the surface: on a hard-edged model it becomes the new face normal.
            const Vec3 shading(decode_oct_snorm16x2(mesh.vertices[t.i[k]].normal_oct));
            const Vec3 wanted = unit_or_zero(shading + new_normal - old_normal);
            moved.i[k] = pick_vertex(t.i[k], wanted);
            if (dot(Vec3(decode_oct_snorm16x2(mesh.vertices[moved.i[k]].normal_oct)), wanted) < 0.5f) {
                out.misfit_area += new_area / 3.0f;
            }
        }
        out.triangles.push_back(moved);
    }
    return out;
}

std::vector<Triangle> build_lod_triangles(const MeshData& mesh,
                                          const std::vector<Triangle>& base_tris,
                                          size_t target_tris) {
    // One meshlet is one draw however few triangles it holds, so a small mesh would lose quality and gain nothing.
    if (base_tris.size() <= kMaxMeshletTriangles || target_tris >= base_tris.size()) {
        return base_tris;
    }

    uint32_t lo = 2;
    uint32_t hi = kMaxGridRes;
    std::vector<Triangle> best = base_tris; // stays when no coarser mesh looks like the original
    size_t best_diff = base_tris.size() - target_tris;

    while (lo <= hi) {
        const uint32_t mid = (lo + hi) / 2;
        SimplifiedMesh cand = simplify_spatial_clustering(mesh, base_tris, mid);
        const size_t count = cand.triangles.size();
        if (!cand.looks_like_the_original()) {
            lo = mid + 1;
            continue;
        }
        const size_t diff = (count > target_tris) ? (count - target_tris) : (target_tris - count);
        if (diff < best_diff) {
            best_diff = diff;
            best = std::move(cand.triangles);
        }
        if (count == target_tris) {
            break;
        }
        if (count < target_tris) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

void cluster_lod_into_meshlets(const MeshData& mesh,
                                 const std::vector<Triangle>& tris_in,
                                 uint16_t lod_level,
                                 float screen_threshold,
                                 MeshletBuildResult& out) {
    MeshLodInfo& lod_info = out.lods[lod_level];
    lod_info.meshlet_offset = static_cast<uint32_t>(out.meshlets.size());
    lod_info.index_offset = static_cast<uint32_t>(out.indices.size());
    lod_info.screen_threshold = screen_threshold;

    if (tris_in.empty()) {
        lod_info.meshlet_count = 0;
        lod_info.index_count = 0;
        return;
    }

    // Sort triangles spatially by 3D Morton code of centroids
    const Vec3 bmin(mesh.aabb_min);
    const Vec3 bmax(mesh.aabb_max);
    const Vec3 extent = max(bmax - bmin, Vec3(1e-5f));

    struct SortTri {
        uint32_t code;
        Triangle tri;
    };
    std::vector<SortTri> sorted;
    sorted.reserve(tris_in.size());
    for (const Triangle& t : tris_in) {
        const PackedVertex& v0 = mesh.vertices[t.i[0]];
        const PackedVertex& v1 = mesh.vertices[t.i[1]];
        const PackedVertex& v2 = mesh.vertices[t.i[2]];
        const float cx = (v0.pos[0] + v1.pos[0] + v2.pos[0]) / 3.0f;
        const float cy = (v0.pos[1] + v1.pos[1] + v2.pos[1]) / 3.0f;
        const float cz = (v0.pos[2] + v1.pos[2] + v2.pos[2]) / 3.0f;
        const uint32_t qx = static_cast<uint32_t>(std::clamp((cx - bmin.x) / extent.x, 0.0f, 0.9999f) * 1023.0f);
        const uint32_t qy = static_cast<uint32_t>(std::clamp((cy - bmin.y) / extent.y, 0.0f, 0.9999f) * 1023.0f);
        const uint32_t qz = static_cast<uint32_t>(std::clamp((cz - bmin.z) / extent.z, 0.0f, 0.9999f) * 1023.0f);
        sorted.push_back(SortTri{morton_3d_10bit(qx, qy, qz), t});
    }
    std::sort(sorted.begin(), sorted.end(), [](const SortTri& a, const SortTri& b) {
        return a.code < b.code;
    });

    std::vector<uint32_t> cur_verts;
    std::vector<Triangle> cur_tris;
    cur_verts.reserve(kMaxMeshletVertices);
    cur_tris.reserve(kMaxMeshletTriangles);

    auto flush_meshlet = [&]() {
        if (cur_tris.empty()) return;

        MeshletDesc md{};
        md.vertex_offset = static_cast<uint32_t>(out.meshlet_vertices.size());
        md.triangle_offset = static_cast<uint32_t>(out.indices.size());
        md.vertex_count = static_cast<uint8_t>(cur_verts.size());
        md.triangle_count = static_cast<uint8_t>(cur_tris.size());
        md.lod_level = lod_level;

        out.meshlet_vertices.insert(out.meshlet_vertices.end(), cur_verts.begin(), cur_verts.end());
        for (const Triangle& t : cur_tris) {
            out.indices.push_back(t.i[0]);
            out.indices.push_back(t.i[1]);
            out.indices.push_back(t.i[2]);
        }

        // Compute tight bounding sphere over unique vertices
        Vec3 vmin(std::numeric_limits<float>::max());
        Vec3 vmax(std::numeric_limits<float>::lowest());
        for (uint32_t vi : cur_verts) {
            const PackedVertex& pv = mesh.vertices[vi];
            const Vec3 p(pv.pos[0], pv.pos[1], pv.pos[2]);
            vmin = min(vmin, p);
            vmax = max(vmax, p);
        }
        const Vec3 center = (vmin + vmax) * 0.5f;
        float max_r2 = 0.0f;
        for (uint32_t vi : cur_verts) {
            const PackedVertex& pv = mesh.vertices[vi];
            const Vec3 p(pv.pos[0], pv.pos[1], pv.pos[2]);
            max_r2 = std::max(max_r2, length_sq(p - center));
        }
        md.sphere[0] = center.x;
        md.sphere[1] = center.y;
        md.sphere[2] = center.z;
        md.sphere[3] = std::sqrt(max_r2);

        // Compute normal cone across meshlet faces
        std::vector<Vec3> face_normals;
        face_normals.reserve(cur_tris.size());
        Vec3 avg_n = Vec3::zero();
        for (const Triangle& t : cur_tris) {
            const Vec3 p0(mesh.vertices[t.i[0]].pos[0], mesh.vertices[t.i[0]].pos[1], mesh.vertices[t.i[0]].pos[2]);
            const Vec3 p1(mesh.vertices[t.i[1]].pos[0], mesh.vertices[t.i[1]].pos[1], mesh.vertices[t.i[1]].pos[2]);
            const Vec3 p2(mesh.vertices[t.i[2]].pos[0], mesh.vertices[t.i[2]].pos[1], mesh.vertices[t.i[2]].pos[2]);
            const Vec3 fn = cross(p1 - p0, p2 - p0);
            if (length_sq(fn) > 1e-16f) {
                const Vec3 n = normalize(fn);
                face_normals.push_back(n);
                avg_n += n;
            }
        }

        if (face_normals.empty() || length_sq(avg_n) <= 1e-12f) {
            md.cone_axis[0] = 0;
            md.cone_axis[1] = 127;
            md.cone_axis[2] = 0;
            md.cone_cutoff = 127;
        } else {
            const Vec3 axis = normalize(avg_n);
            float min_dot = 1.0f;
            for (const Vec3& fn : face_normals) {
                min_dot = std::min(min_dot, dot(fn, axis));
            }
            md.cone_axis[0] = static_cast<int8_t>(std::clamp(std::lround(axis.x * 127.0f), -127L, 127L));
            md.cone_axis[1] = static_cast<int8_t>(std::clamp(std::lround(axis.y * 127.0f), -127L, 127L));
            md.cone_axis[2] = static_cast<int8_t>(std::clamp(std::lround(axis.z * 127.0f), -127L, 127L));
            if (min_dot <= 0.1f) {
                md.cone_cutoff = 127;
            } else {
                const float sin_alpha = std::sqrt(std::max(0.0f, 1.0f - min_dot * min_dot));
                const int q = static_cast<int>(std::ceil(sin_alpha * 127.0f));
                md.cone_cutoff = static_cast<int8_t>(std::clamp(q, -127, 126));
            }
        }

        out.meshlets.push_back(md);
        cur_verts.clear();
        cur_tris.clear();
    };

    for (const SortTri& st : sorted) {
        const Triangle& t = st.tri;
        uint32_t new_verts[3]{};
        uint32_t new_count = 0;
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = t.i[k];
            bool found = false;
            for (uint32_t ev : cur_verts) {
                if (ev == v) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                for (uint32_t j = 0; j < new_count; ++j) {
                    if (new_verts[j] == v) {
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                new_verts[new_count++] = v;
            }
        }

        if (cur_tris.size() >= kMaxMeshletTriangles ||
            cur_verts.size() + new_count > kMaxMeshletVertices) {
            flush_meshlet();
            // Recompute unique vertices for this triangle on fresh meshlet
            new_count = 0;
            for (int k = 0; k < 3; ++k) {
                const uint32_t v = t.i[k];
                bool found = false;
                for (uint32_t j = 0; j < new_count; ++j) {
                    if (new_verts[j] == v) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    new_verts[new_count++] = v;
                }
            }
        }

        for (uint32_t j = 0; j < new_count; ++j) {
            cur_verts.push_back(new_verts[j]);
        }
        cur_tris.push_back(t);
    }

    flush_meshlet();

    lod_info.meshlet_count = static_cast<uint32_t>(out.meshlets.size()) - lod_info.meshlet_offset;
    lod_info.index_count = static_cast<uint32_t>(out.indices.size()) - lod_info.index_offset;
}

} // namespace

MeshletBuildResult build_mesh_lods_and_meshlets(const MeshData& mesh) {
    MeshletBuildResult res{};
    if (mesh.vertices.empty() || mesh.indices.size() < 3) {
        return res;
    }

    const uint32_t vcount = static_cast<uint32_t>(mesh.vertices.size());
    std::vector<Triangle> lod0_tris;
    lod0_tris.reserve(mesh.indices.size() / 3);
    for (size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        const uint32_t i0 = mesh.indices[i];
        const uint32_t i1 = mesh.indices[i + 1];
        const uint32_t i2 = mesh.indices[i + 2];
        if (i0 < vcount && i1 < vcount && i2 < vcount && i0 != i1 && i1 != i2 && i2 != i0) {
            lod0_tris.push_back(Triangle{{i0, i1, i2}});
        }
    }
    if (lod0_tris.empty()) {
        return res;
    }

    MeshData bounded = mesh;
    if (bounded.aabb_min == bounded.aabb_max) {
        compute_mesh_bounds(bounded);
    }

    const size_t target_lod1 = std::max<size_t>(1, lod0_tris.size() / 2);
    const size_t target_lod2 = std::max<size_t>(1, lod0_tris.size() / 4);

    // Both start from the full mesh: a copy of a copy would add up the errors of both steps.
    const std::vector<Triangle> lod1_tris = build_lod_triangles(bounded, lod0_tris, target_lod1);
    std::vector<Triangle> lod2_tris = build_lod_triangles(bounded, lod0_tris, target_lod2);
    if (lod2_tris.size() > lod1_tris.size()) {
        lod2_tris = lod1_tris;
    }

    cluster_lod_into_meshlets(bounded, lod0_tris, 0, 0.18f, res);
    cluster_lod_into_meshlets(bounded, lod1_tris, 1, 0.06f, res);
    cluster_lod_into_meshlets(bounded, lod2_tris, 2, 0.0f, res);

    return res;
}

} // namespace stratum::assets
