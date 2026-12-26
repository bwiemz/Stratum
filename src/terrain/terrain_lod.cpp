#include "stratum/terrain/terrain_lod.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace stratum::terrain {

namespace {

float dist_point_to_aabb(Vec3 p, const AABB& box) noexcept {
    const float dx = std::max({box.min.x - p.x, 0.0f, p.x - box.max.x});
    const float dy = std::max({box.min.y - p.y, 0.0f, p.y - box.max.y});
    const float dz = std::max({box.min.z - p.z, 0.0f, p.z - box.max.z});
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool ranges_overlap_strict(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) noexcept {
    return (a0 < b1) && (b0 < a1);
}

} // namespace

void TerrainQuadtree::clear() noexcept {
    detail::TerrainVector<QuadNode>().swap(nodes_);
    max_tree_depth_ = 0u;
    built_revision_ = 0u;
}

float TerrainQuadtree::compute_node_geometric_error(const TerrainData& data,
                                                    uint32_t x0,
                                                    uint32_t z0,
                                                    uint32_t size_x,
                                                    uint32_t size_z,
                                                    uint32_t stride) const noexcept {
    if (stride <= 1u) return 0.0f;
    float max_err = 0.0f;
    const uint32_t x1 = std::min(x0 + size_x, data.width() - 1u);
    const uint32_t z1 = std::min(z0 + size_z, data.depth() - 1u);

    for (uint32_t cz = z0; cz < z1; cz += stride) {
        const uint32_t nz = std::min(cz + stride, z1);
        const float dz_inv = (nz > cz) ? (1.0f / static_cast<float>(nz - cz)) : 0.0f;
        for (uint32_t cx = x0; cx < x1; cx += stride) {
            const uint32_t nx = std::min(cx + stride, x1);
            const float dx_inv = (nx > cx) ? (1.0f / static_cast<float>(nx - cx)) : 0.0f;

            const float h00 = data.height_at(cx, cz);
            const float h10 = data.height_at(nx, cz);
            const float h01 = data.height_at(cx, nz);
            const float h11 = data.height_at(nx, nz);

            for (uint32_t z = cz; z <= nz; ++z) {
                const float v = static_cast<float>(z - cz) * dz_inv;
                for (uint32_t x = cx; x <= nx; ++x) {
                    const float u = static_cast<float>(x - cx) * dx_inv;
                    const float approx = (u <= v)
                        ? (h00 + u * (h11 - h01) + v * (h01 - h00))
                        : (h00 + u * (h10 - h00) + v * (h11 - h10));
                    const float err = std::abs(data.height_at(x, z) - approx);
                    if (err > max_err) max_err = err;
                }
            }
        }
    }
    return max_err;
}

int32_t TerrainQuadtree::build_node(const TerrainData& data,
                                    uint32_t x0,
                                    uint32_t z0,
                                    uint32_t size_x,
                                    uint32_t size_z,
                                    uint32_t depth_from_root) {
    const int32_t idx = static_cast<int32_t>(nodes_.size());
    nodes_.push_back(QuadNode{});

    const uint32_t lod_level = (depth_from_root < max_tree_depth_)
        ? (max_tree_depth_ - depth_from_root)
        : 0u;
    const uint32_t x1 = std::min(x0 + size_x, data.width() - 1u);
    const uint32_t z1 = std::min(z0 + size_z, data.depth() - 1u);

    float min_y = data.height_at(x0, z0);
    float max_y = min_y;
    for (uint32_t z = z0; z <= z1; ++z) {
        for (uint32_t x = x0; x <= x1; ++x) {
            const float h = data.height_at(x, z);
            if (h < min_y) min_y = h;
            if (h > max_y) max_y = h;
        }
    }

    const Float3 org = data.origin();
    const float dx = data.cell_size_x();
    const float dz = data.cell_size_z();
    const AABB box{
        Vec3(org.x + static_cast<float>(x0) * dx, org.y + min_y, org.z + static_cast<float>(z0) * dz),
        Vec3(org.x + static_cast<float>(x1) * dx, org.y + max_y, org.z + static_cast<float>(z1) * dz)
    };

    const uint32_t stride = 1u << lod_level;
    const float geom_err = compute_node_geometric_error(data, x0, z0, size_x, size_z, stride);

    nodes_[static_cast<size_t>(idx)].x0 = x0;
    nodes_[static_cast<size_t>(idx)].z0 = z0;
    nodes_[static_cast<size_t>(idx)].size_x = x1 - x0;
    nodes_[static_cast<size_t>(idx)].size_z = z1 - z0;
    nodes_[static_cast<size_t>(idx)].lod_level = lod_level;
    nodes_[static_cast<size_t>(idx)].geometric_error = geom_err;
    nodes_[static_cast<size_t>(idx)].local_aabb = box;

    if (lod_level > 0u) {
        // Align every split coordinate strictly to parent stride (2^lod_level) so that
        // every child at (lod_level - 1) has x0/z0 (and any interior split boundary) aligned
        // to its coarse neighbor's stride (2 * child_stride). This guarantees 100% phase-locked
        // edge stitching with < 1e-4m border continuity on BOTH POT and NPOT grids.
        const uint32_t split_align = stride; // == 1u << lod_level
        auto pick_aligned_split = [&](uint32_t lo, uint32_t hi, uint32_t& out_mid) noexcept -> bool {
            if (hi <= lo + split_align) return false;
            const uint32_t raw_mid = lo + (hi - lo) / 2u;
            uint32_t m = ((raw_mid + split_align / 2u) / split_align) * split_align;
            if (m <= lo) m = (lo / split_align + 1u) * split_align;
            if (m >= hi) m = ((hi - 1u) / split_align) * split_align;
            if (m > lo && m < hi) {
                out_mid = m;
                return true;
            }
            return false;
        };

        uint32_t mid_x = 0u;
        uint32_t mid_z = 0u;
        const bool want_spatial = ((x1 - x0) > config_.leaf_grid_cells) || ((z1 - z0) > config_.leaf_grid_cells);
        const bool can_split_x = want_spatial && pick_aligned_split(x0, x1, mid_x);
        const bool can_split_z = want_spatial && pick_aligned_split(z0, z1, mid_z);

        int32_t ch[4] = {-1, -1, -1, -1};
        if (can_split_x && can_split_z) {
            ch[0] = build_node(data, x0, z0, mid_x - x0, mid_z - z0, depth_from_root + 1u);
            ch[1] = build_node(data, mid_x, z0, x1 - mid_x, mid_z - z0, depth_from_root + 1u);
            ch[2] = build_node(data, x0, mid_z, mid_x - x0, z1 - mid_z, depth_from_root + 1u);
            ch[3] = build_node(data, mid_x, mid_z, x1 - mid_x, z1 - mid_z, depth_from_root + 1u);
        } else if (can_split_x) {
            ch[0] = build_node(data, x0, z0, mid_x - x0, z1 - z0, depth_from_root + 1u);
            ch[1] = build_node(data, mid_x, z0, x1 - mid_x, z1 - z0, depth_from_root + 1u);
        } else if (can_split_z) {
            ch[0] = build_node(data, x0, z0, x1 - x0, mid_z - z0, depth_from_root + 1u);
            ch[1] = build_node(data, x0, mid_z, x1 - x0, z1 - mid_z, depth_from_root + 1u);
        } else {
            // Single-child LOD refinement guarantees every leaf reaches lod_level == 0 so
            // 2:1 neighbor balancing always converges even on narrow/NPOT border patches.
            ch[0] = build_node(data, x0, z0, x1 - x0, z1 - z0, depth_from_root + 1u);
        }

        QuadNode& self = nodes_[static_cast<size_t>(idx)];
        for (int c = 0; c < 4; ++c) {
            self.children[c] = ch[c];
        }
    }

    return idx;
}

void TerrainQuadtree::build(const TerrainData& data, const TerrainLodConfig& cfg) {
    clear();
    if (!data.is_valid()) return;

    config_ = cfg;
    config_.max_lod_levels = std::clamp(cfg.max_lod_levels, 1u, 6u);
    config_.leaf_grid_cells = std::max(4u, cfg.leaf_grid_cells);
    config_.lod_distance_scale = std::max(0.25f, cfg.lod_distance_scale);
    config_.geometric_error_threshold = std::max(0.0f, cfg.geometric_error_threshold);
    config_.skirt_depth = std::max(0.0f, cfg.skirt_depth);

    const uint32_t cells_x = data.width() - 1u;
    const uint32_t cells_z = data.depth() - 1u;
    const uint32_t max_cells = std::max(cells_x, cells_z);

    uint32_t depth_levels = 0u;
    uint32_t cur = max_cells;
    while (cur > config_.leaf_grid_cells && (depth_levels + 1u) < config_.max_lod_levels) {
        cur = (cur + 1u) / 2u;
        ++depth_levels;
    }
    max_tree_depth_ = depth_levels;

    (void)build_node(data, 0u, 0u, cells_x, cells_z, 0u);
    built_revision_ = data.revision();
}

void TerrainQuadtree::select_recursive(int32_t node_idx,
                                       Vec3 cam_pos,
                                       const Frustum* frustum,
                                       std::vector<int32_t>& out_selected_nodes) const {
    if (node_idx < 0 || static_cast<size_t>(node_idx) >= nodes_.size()) return;
    const QuadNode& node = nodes_[static_cast<size_t>(node_idx)];

    if (frustum != nullptr && config_.enable_frustum_culling) {
        const AABB padded{
            node.local_aabb.min - Vec3(0.0f, config_.skirt_depth + 0.5f, 0.0f),
            node.local_aabb.max + Vec3(0.0f, 0.5f, 0.0f)
        };
        if (!frustum->intersects_aabb(padded)) {
            return;
        }
    }

    const bool has_children = (node.children[0] >= 0);
    if (!has_children) {
        out_selected_nodes.push_back(node_idx);
        return;
    }

    const Vec3 extent = node.local_aabb.max - node.local_aabb.min;
    const float diag_xz = std::sqrt(extent.x * extent.x + extent.z * extent.z);
    const float split_dist = diag_xz * config_.lod_distance_scale;
    const float dist = dist_point_to_aabb(cam_pos, node.local_aabb);

    const bool high_error = (config_.geometric_error_threshold > 0.0f) &&
                            (node.geometric_error > config_.geometric_error_threshold) &&
                            (dist < split_dist * 1.45f);

    if (dist < split_dist || high_error) {
        for (int c = 0; c < 4; ++c) {
            if (node.children[c] >= 0) {
                select_recursive(node.children[c], cam_pos, frustum, out_selected_nodes);
            }
        }
    } else {
        out_selected_nodes.push_back(node_idx);
    }
}

TerrainLodSelectionStats TerrainQuadtree::select_chunks(
    Vec3 camera_local_pos,
    std::vector<TerrainChunkDesc>& out_chunks,
    const Frustum* local_frustum) const {
    out_chunks.clear();
    TerrainLodSelectionStats stats{};
    if (nodes_.empty()) return stats;
    if (!std::isfinite(camera_local_pos.x) || !std::isfinite(camera_local_pos.y) || !std::isfinite(camera_local_pos.z)) {
        camera_local_pos = Vec3::zero();
    }

    std::vector<int32_t> selected;
    selected.reserve(64u);
    select_recursive(0, camera_local_pos, local_frustum, selected);

    // Enforce 2:1 LOD balance across neighboring chunks so adjacent chunks never differ by > 1 LOD.
    bool split_any = true;
    int balance_guard = 0;
    while (split_any && balance_guard < 8) {
        split_any = false;
        ++balance_guard;
        std::vector<int32_t> next_selected;
        next_selected.reserve(selected.size() + 16u);

        for (size_t i = 0u; i < selected.size(); ++i) {
            const QuadNode& a = nodes_[static_cast<size_t>(selected[i])];
            bool must_split = false;
            if (a.children[0] >= 0 && a.lod_level >= 2u) {
                const uint32_t ax0 = a.x0;
                const uint32_t ax1 = a.x0 + a.size_x;
                const uint32_t az0 = a.z0;
                const uint32_t az1 = a.z0 + a.size_z;
                for (size_t j = 0u; j < selected.size(); ++j) {
                    if (i == j) continue;
                    const QuadNode& b = nodes_[static_cast<size_t>(selected[j])];
                    if (b.lod_level + 1u >= a.lod_level) continue;
                    const uint32_t bx0 = b.x0;
                    const uint32_t bx1 = b.x0 + b.size_x;
                    const uint32_t bz0 = b.z0;
                    const uint32_t bz1 = b.z0 + b.size_z;
                    const bool adj_x = (ax1 == bx0 || bx1 == ax0) && ranges_overlap_strict(az0, az1, bz0, bz1);
                    const bool adj_z = (az1 == bz0 || bz1 == az0) && ranges_overlap_strict(ax0, ax1, bx0, bx1);
                    if (adj_x || adj_z) {
                        must_split = true;
                        break;
                    }
                }
            }
            if (must_split) {
                split_any = true;
                for (int c = 0; c < 4; ++c) {
                    if (a.children[c] >= 0) next_selected.push_back(a.children[c]);
                }
            } else {
                next_selected.push_back(selected[i]);
            }
        }
        selected.swap(next_selected);
    }

    out_chunks.reserve(selected.size());
    for (int32_t nidx : selected) {
        const QuadNode& n = nodes_[static_cast<size_t>(nidx)];
        TerrainChunkDesc d{};
        d.x0 = n.x0;
        d.z0 = n.z0;
        d.size_x = n.size_x;
        d.size_z = n.size_z;
        d.lod_level = n.lod_level;
        d.stride = 1u << n.lod_level;
        d.stitch_mask = 0u;
        d.geometric_error = n.geometric_error;
        d.local_aabb = n.local_aabb;
        out_chunks.push_back(d);
    }

    // Compute exact stitch_mask for every chunk border facing a coarser neighbor
    uint32_t min_lod = UINT32_MAX;
    uint32_t max_lod = 0u;
    uint32_t lod_bitmask = 0u;
    uint32_t stitched_count = 0u;

    for (size_t i = 0u; i < out_chunks.size(); ++i) {
        TerrainChunkDesc& a = out_chunks[i];
        const uint32_t ax0 = a.x0;
        const uint32_t ax1 = a.x0 + a.size_x;
        const uint32_t az0 = a.z0;
        const uint32_t az1 = a.z0 + a.size_z;

        for (size_t j = 0u; j < out_chunks.size(); ++j) {
            if (i == j) continue;
            const TerrainChunkDesc& b = out_chunks[j];
            if (b.lod_level <= a.lod_level) continue;
            const uint32_t bx0 = b.x0;
            const uint32_t bx1 = b.x0 + b.size_x;
            const uint32_t bz0 = b.z0;
            const uint32_t bz1 = b.z0 + b.size_z;

            if (bx1 == ax0 && ranges_overlap_strict(az0, az1, bz0, bz1)) {
                a.stitch_mask |= kStitchNegX;
            }
            if (ax1 == bx0 && ranges_overlap_strict(az0, az1, bz0, bz1)) {
                a.stitch_mask |= kStitchPosX;
            }
            if (bz1 == az0 && ranges_overlap_strict(ax0, ax1, bx0, bx1)) {
                a.stitch_mask |= kStitchNegZ;
            }
            if (az1 == bz0 && ranges_overlap_strict(ax0, ax1, bx0, bx1)) {
                a.stitch_mask |= kStitchPosZ;
            }
        }

        if (a.stitch_mask != 0u) ++stitched_count;
        if (a.lod_level < min_lod) min_lod = a.lod_level;
        if (a.lod_level > max_lod) max_lod = a.lod_level;
        if (a.lod_level < 32u) lod_bitmask |= (1u << a.lod_level);
    }

    uint32_t distinct = 0u;
    for (uint32_t b = 0u; b < 32u; ++b) {
        if ((lod_bitmask & (1u << b)) != 0u) ++distinct;
    }

    stats.chunk_count = static_cast<uint32_t>(out_chunks.size());
    stats.min_lod = out_chunks.empty() ? 0u : min_lod;
    stats.max_lod = out_chunks.empty() ? 0u : max_lod;
    stats.distinct_lod_count = distinct;
    stats.stitched_chunks = stitched_count;
    return stats;
}

void TerrainQuadtree::build_chunk_mesh(const TerrainData& data,
                                       const TerrainChunkDesc& chunk,
                                       float skirt_depth,
                                       TerrainChunkMesh& out_mesh) {
    out_mesh.vertices.clear();
    out_mesh.indices.clear();
    out_mesh.desc = chunk;
    out_mesh.surface_vertex_count = 0u;
    out_mesh.surface_index_count = 0u;
    if (!data.is_valid() || chunk.size_x == 0u || chunk.size_z == 0u) return;

    const uint32_t stride = std::max(1u, chunk.stride);
    const uint32_t x1 = std::min(chunk.x0 + chunk.size_x, data.width() - 1u);
    const uint32_t z1 = std::min(chunk.z0 + chunk.size_z, data.depth() - 1u);

    std::vector<uint32_t> xs;
    std::vector<uint32_t> zs;
    for (uint32_t x = chunk.x0; x < x1; x += stride) xs.push_back(x);
    xs.push_back(x1);
    for (uint32_t z = chunk.z0; z < z1; z += stride) zs.push_back(z);
    zs.push_back(z1);

    const uint32_t nx = static_cast<uint32_t>(xs.size());
    const uint32_t nz = static_cast<uint32_t>(zs.size());
    if (nx < 2u || nz < 2u) return;

    const float inv_w = 1.0f / static_cast<float>(data.width() - 1u);
    const float inv_d = 1.0f / static_cast<float>(data.depth() - 1u);

    out_mesh.vertices.reserve(static_cast<size_t>(nx) * nz + (nx + nz) * 2u);
    out_mesh.indices.reserve(static_cast<size_t>(nx - 1u) * (nz - 1u) * 6u + (nx + nz - 2u) * 12u);

    // 1. Surface grid vertices
    for (uint32_t gz = 0u; gz < nz; ++gz) {
        const uint32_t tz = zs[gz];
        for (uint32_t gx = 0u; gx < nx; ++gx) {
            const uint32_t tx = xs[gx];
            const Vec3 pos = data.vertex_local_pos(tx, tz);
            const Vec3 nrm = data.vertex_normal(tx, tz);
            const Float4 sp = data.splat_at(tx, tz);
            TerrainVertex v{};
            v.position = Float3{pos.x, pos.y, pos.z};
            v.normal = Float3{nrm.x, nrm.y, nrm.z};
            v.uv = Float2{static_cast<float>(tx) * inv_w, static_cast<float>(tz) * inv_d};
            v.splat = sp;
            out_mesh.vertices.push_back(v);
        }
    }
    out_mesh.surface_vertex_count = static_cast<uint32_t>(out_mesh.vertices.size());

    // 2. Crack-free edge stitching: snap odd border vertices onto exact linear segment between even neighbors
    auto stitch_vertex = [&](uint32_t dst_idx, uint32_t a_idx, uint32_t b_idx, bool along_x) {
        const TerrainVertex& va = out_mesh.vertices[a_idx];
        const TerrainVertex& vb = out_mesh.vertices[b_idx];
        TerrainVertex& vd = out_mesh.vertices[dst_idx];
        const float span = along_x ? (vb.position.x - va.position.x) : (vb.position.z - va.position.z);
        const float off = along_x ? (vd.position.x - va.position.x) : (vd.position.z - va.position.z);
        const float t = (std::abs(span) > 1e-6f) ? std::clamp(off / span, 0.0f, 1.0f) : 0.5f;
        const float omt = 1.0f - t;
        vd.position.y = omt * va.position.y + t * vb.position.y;
        const Vec3 mn = normalize(Vec3(va.normal) * omt + Vec3(vb.normal) * t);
        vd.normal = Float3{mn.x, mn.y, mn.z};
        vd.splat = Float4{
            omt * va.splat.x + t * vb.splat.x,
            omt * va.splat.y + t * vb.splat.y,
            omt * va.splat.z + t * vb.splat.z,
            omt * va.splat.w + t * vb.splat.w
        };
    };

    if ((chunk.stitch_mask & kStitchNegZ) != 0u && nx >= 3u) {
        for (uint32_t gx = 1u; gx + 1u < nx; gx += 2u) {
            stitch_vertex(gx, gx - 1u, gx + 1u, true);
        }
    }
    if ((chunk.stitch_mask & kStitchPosZ) != 0u && nx >= 3u) {
        const uint32_t row = (nz - 1u) * nx;
        for (uint32_t gx = 1u; gx + 1u < nx; gx += 2u) {
            stitch_vertex(row + gx, row + gx - 1u, row + gx + 1u, true);
        }
    }
    if ((chunk.stitch_mask & kStitchNegX) != 0u && nz >= 3u) {
        for (uint32_t gz = 1u; gz + 1u < nz; gz += 2u) {
            stitch_vertex(gz * nx, (gz - 1u) * nx, (gz + 1u) * nx, false);
        }
    }
    if ((chunk.stitch_mask & kStitchPosX) != 0u && nz >= 3u) {
        const uint32_t col = nx - 1u;
        for (uint32_t gz = 1u; gz + 1u < nz; gz += 2u) {
            stitch_vertex(gz * nx + col, (gz - 1u) * nx + col, (gz + 1u) * nx + col, false);
        }
    }

    // 3. Surface indices (matching exact TerrainData diagonal split: (p00,p01,p11) & (p00,p11,p10), CCW +Y)
    for (uint32_t gz = 0u; gz + 1u < nz; ++gz) {
        for (uint32_t gx = 0u; gx + 1u < nx; ++gx) {
            const uint32_t i00 = gz * nx + gx;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = (gz + 1u) * nx + gx;
            const uint32_t i11 = i01 + 1u;

            out_mesh.indices.push_back(i00);
            out_mesh.indices.push_back(i01);
            out_mesh.indices.push_back(i11);

            out_mesh.indices.push_back(i00);
            out_mesh.indices.push_back(i11);
            out_mesh.indices.push_back(i10);
        }
    }
    out_mesh.surface_index_count = static_cast<uint32_t>(out_mesh.indices.size());

    // 4. Perimeter downward skirts (zero cracks/pinholes even at extreme grazing angles)
    if (skirt_depth > 1e-4f) {
        auto add_skirt_strip = [&](const std::vector<uint32_t>& edge_indices, bool flip_winding) {
            if (edge_indices.size() < 2u) return;
            const uint32_t skirt_base = static_cast<uint32_t>(out_mesh.vertices.size());
            for (uint32_t idx : edge_indices) {
                TerrainVertex sv = out_mesh.vertices[idx];
                sv.position.y -= skirt_depth;
                out_mesh.vertices.push_back(sv);
            }
            for (size_t i = 0u; i + 1u < edge_indices.size(); ++i) {
                const uint32_t t0 = edge_indices[i];
                const uint32_t t1 = edge_indices[i + 1u];
                const uint32_t b0 = skirt_base + static_cast<uint32_t>(i);
                const uint32_t b1 = skirt_base + static_cast<uint32_t>(i + 1u);
                if (!flip_winding) {
                    out_mesh.indices.push_back(t0);
                    out_mesh.indices.push_back(t1);
                    out_mesh.indices.push_back(b1);
                    out_mesh.indices.push_back(t0);
                    out_mesh.indices.push_back(b1);
                    out_mesh.indices.push_back(b0);
                } else {
                    out_mesh.indices.push_back(t0);
                    out_mesh.indices.push_back(b1);
                    out_mesh.indices.push_back(t1);
                    out_mesh.indices.push_back(t0);
                    out_mesh.indices.push_back(b0);
                    out_mesh.indices.push_back(b1);
                }
            }
        };

        std::vector<uint32_t> edge;
        // -Z edge (gz == 0, gx: 0..nx-1) -> outward normal -Z
        edge.resize(nx);
        for (uint32_t gx = 0u; gx < nx; ++gx) edge[gx] = gx;
        add_skirt_strip(edge, false);

        // +Z edge (gz == nz-1, gx: 0..nx-1) -> outward normal +Z
        for (uint32_t gx = 0u; gx < nx; ++gx) edge[gx] = (nz - 1u) * nx + gx;
        add_skirt_strip(edge, true);

        // -X edge (gx == 0, gz: 0..nz-1) -> outward normal -X
        edge.resize(nz);
        for (uint32_t gz = 0u; gz < nz; ++gz) edge[gz] = gz * nx;
        add_skirt_strip(edge, true);

        // +X edge (gx == nx-1, gz: 0..nz-1) -> outward normal +X
        for (uint32_t gz = 0u; gz < nz; ++gz) edge[gz] = gz * nx + (nx - 1u);
        add_skirt_strip(edge, false);
    }
}

} // namespace stratum::terrain
