#include "stratum/animation/blend_space.hpp"
#include "stratum/animation/blending.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace stratum::animation {

namespace {

double cross2d(double ax, double ay, double bx, double by, double cx, double cy) noexcept {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

// Returns true if point (px, py) lies strictly inside (or on) the circumcircle of CCW triangle (a, b, c).
bool in_circumcircle(double ax, double ay,
                     double bx, double by,
                     double cx, double cy,
                     double px, double py) noexcept {
    // Ensure positive orientation so determinant sign is consistent
    if (cross2d(ax, ay, bx, by, cx, cy) < 0.0) {
        std::swap(bx, cx);
        std::swap(by, cy);
    }
    const double adx = ax - px;
    const double ady = ay - py;
    const double bdx = bx - px;
    const double bdy = by - py;
    const double cdx = cx - px;
    const double cdy = cy - py;

    const double alift = adx * adx + ady * ady;
    const double blift = bdx * bdx + bdy * bdy;
    const double clift = cdx * cdx + cdy * cdy;

    const double det =
        adx * (bdy * clift - cdy * blift) -
        ady * (bdx * clift - cdx * blift) +
        alift * (bdx * cdy - cdx * bdy);
    return det > 1e-12;
}

bool compute_barycentric(double px, double py,
                         double ax, double ay,
                         double bx, double by,
                         double cx, double cy,
                         double& out_u, double& out_v, double& out_w) noexcept {
    const double v0x = bx - ax, v0y = by - ay;
    const double v1x = cx - ax, v1y = cy - ay;
    const double v2x = px - ax, v2y = py - ay;
    const double denom = v0x * v1y - v1x * v0y;
    if (std::abs(denom) <= 1e-12) {
        return false;
    }
    const double inv = 1.0 / denom;
    const double v = (v2x * v1y - v1x * v2y) * inv;
    const double w = (v0x * v2y - v2x * v0y) * inv;
    const double u = 1.0 - v - w;
    out_u = u;
    out_v = v;
    out_w = w;
    return true;
}

double closest_point_on_segment_t(double px, double py,
                                  double ax, double ay,
                                  double bx, double by,
                                  double& out_dist_sq) noexcept {
    const double abx = bx - ax;
    const double aby = by - ay;
    const double len2 = abx * abx + aby * aby;
    double t = 0.0;
    if (len2 > 1e-12) {
        t = std::clamp(((px - ax) * abx + (py - ay) * aby) / len2, 0.0, 1.0);
    }
    const double qx = ax + abx * t;
    const double qy = ay + aby * t;
    const double dx = px - qx;
    const double dy = py - qy;
    out_dist_sq = dx * dx + dy * dy;
    return t;
}

void blend_weighted_clips(std::span<const BlendWeight> weights,
                          float normalized_phase,
                          bool looping,
                          const Skeleton& skel,
                          std::span<const AnimationClip> clips,
                          std::span<PoseTrs> out_pose,
                          std::span<float> out_morph_weights) {
    if (weights.empty()) {
        skel.fill_rest_pose(out_pose);
        return;
    }

    const size_t n_joints = out_pose.size();
    const size_t n_morph = out_morph_weights.size();

    std::vector<PoseTrs> sample_pose(n_joints);
    std::vector<PoseTrs> accum_pose(n_joints);
    std::vector<float> sample_morph(n_morph, 0.0f);
    std::vector<float> accum_morph(n_morph, 0.0f);
    if (n_morph > 0) {
        std::copy(out_morph_weights.begin(), out_morph_weights.end(), accum_morph.begin());
    }

    float accum_w = 0.0f;
    for (const BlendWeight& bw : weights) {
        if (bw.weight <= 1e-6f) {
            continue;
        }
        skel.fill_rest_pose(sample_pose);
        if (n_morph > 0) {
            std::copy(out_morph_weights.begin(), out_morph_weights.end(), sample_morph.begin());
        }
        if (bw.clip_index < clips.size()) {
            const AnimationClip& clip = clips[bw.clip_index];
            const float t = normalized_phase * std::max(clip.duration_sec, 0.0f);
            clip.sample_pose(t, looping, sample_pose);
            if (n_morph > 0) {
                clip.sample_morph_weights(t, looping, sample_morph);
            }
        }

        if (accum_w <= 1e-6f) {
            accum_pose = sample_pose;
            if (n_morph > 0) {
                accum_morph = sample_morph;
            }
            accum_w = bw.weight;
        } else {
            const float new_w = accum_w + bw.weight;
            const float alpha = bw.weight / new_w;
            blend_poses(accum_pose, sample_pose, alpha, accum_pose);
            if (n_morph > 0) {
                blend_morph_weights(accum_morph, sample_morph, alpha, accum_morph);
            }
            accum_w = new_w;
        }
    }

    if (accum_w > 1e-6f) {
        std::copy(accum_pose.begin(), accum_pose.end(), out_pose.begin());
        if (n_morph > 0) {
            std::copy(accum_morph.begin(), accum_morph.end(), out_morph_weights.begin());
        }
    } else {
        skel.fill_rest_pose(out_pose);
    }
}

void collect_blendspace_events(std::span<const BlendWeight> weights,
                               float prev_phase,
                               float curr_phase,
                               bool looping,
                               std::span<const AnimationClip> clips,
                               std::vector<FiredAnimEvent>* out_events,
                               ecs::Entity entity,
                               uint32_t layer_index,
                               float event_weight_threshold) {
    if (!out_events || weights.empty() || curr_phase <= prev_phase) {
        return;
    }

    // Track dominant sample so if no sample crosses threshold (e.g., 3-way equal split 0.33),
    // the highest-weight clip still delivers events cleanly.
    uint32_t dominant_idx = 0;
    float dominant_w = -1.0f;
    for (uint32_t i = 0; i < static_cast<uint32_t>(weights.size()); ++i) {
        if (weights[i].weight > dominant_w) {
            dominant_w = weights[i].weight;
            dominant_idx = i;
        }
    }

    std::vector<const AnimEvent*> clip_events;
    for (uint32_t i = 0; i < static_cast<uint32_t>(weights.size()); ++i) {
        const BlendWeight& bw = weights[i];
        if (bw.weight < event_weight_threshold && i != dominant_idx) {
            continue;
        }
        if (bw.clip_index >= clips.size()) {
            continue;
        }
        const AnimationClip& clip = clips[bw.clip_index];
        if (clip.events.empty() || clip.duration_sec <= 1e-7f) {
            continue;
        }
        clip_events.clear();
        clip.collect_events(prev_phase * clip.duration_sec,
                            curr_phase * clip.duration_sec,
                            looping,
                            clip_events);
        for (const AnimEvent* ev : clip_events) {
            out_events->push_back(FiredAnimEvent{
                entity,
                bw.clip_index,
                layer_index,
                ev->time_sec,
                ev->param,
                ev->name
            });
        }
    }
}

} // namespace

// ============================================================================
// BlendSpace1D
// ============================================================================

void BlendSpace1D::clear() noexcept {
    samples_.clear();
    normalized_phase_ = 0.0f;
}

void BlendSpace1D::add_sample(BlendSample1D sample) {
    samples_.push_back(sample);
    sort_samples();
}

void BlendSpace1D::sort_samples() noexcept {
    std::stable_sort(samples_.begin(), samples_.end(),
                     [](const BlendSample1D& a, const BlendSample1D& b) noexcept {
                         return a.position < b.position;
                     });
}

void BlendSpace1D::evaluate_weights(float param, std::vector<BlendWeight>& out_weights) const {
    out_weights.clear();
    if (samples_.empty()) {
        return;
    }
    if (!std::isfinite(param)) {
        param = samples_.front().position;
    }
    if (samples_.size() == 1 || param <= samples_.front().position) {
        const BlendSample1D& s = samples_.front();
        out_weights.push_back(BlendWeight{0u, s.clip_index, 1.0f, s.speed});
        return;
    }
    if (param >= samples_.back().position) {
        const uint32_t last = static_cast<uint32_t>(samples_.size() - 1);
        const BlendSample1D& s = samples_.back();
        out_weights.push_back(BlendWeight{last, s.clip_index, 1.0f, s.speed});
        return;
    }

    auto it = std::upper_bound(
        samples_.begin(), samples_.end(), param,
        [](float p, const BlendSample1D& s) noexcept { return p < s.position; });
    if (it == samples_.begin()) {
        out_weights.push_back(BlendWeight{0u, samples_.front().clip_index, 1.0f, samples_.front().speed});
        return;
    }
    if (it == samples_.end()) {
        const uint32_t last = static_cast<uint32_t>(samples_.size() - 1);
        out_weights.push_back(BlendWeight{last, samples_.back().clip_index, 1.0f, samples_.back().speed});
        return;
    }

    const uint32_t i1 = static_cast<uint32_t>(it - samples_.begin());
    const uint32_t i0 = i1 - 1u;
    const BlendSample1D& s0 = samples_[i0];
    const BlendSample1D& s1 = samples_[i1];
    const float span = s1.position - s0.position;
    if (span <= 1e-6f) {
        out_weights.push_back(BlendWeight{i0, s0.clip_index, 1.0f, s0.speed});
        return;
    }

    const float w1 = std::clamp((param - s0.position) / span, 0.0f, 1.0f);
    const float w0 = 1.0f - w1;
    if (w0 > 1e-6f) {
        out_weights.push_back(BlendWeight{i0, s0.clip_index, w0, s0.speed});
    }
    if (w1 > 1e-6f) {
        out_weights.push_back(BlendWeight{i1, s1.clip_index, w1, s1.speed});
    }
}

float BlendSpace1D::compute_effective_duration(std::span<const BlendWeight> weights,
                                               std::span<const AnimationClip> clips) const noexcept {
    float eff = 0.0f;
    float wsum = 0.0f;
    for (const BlendWeight& bw : weights) {
        if (bw.weight <= 1e-6f || bw.clip_index >= clips.size()) {
            continue;
        }
        const float dur = clips[bw.clip_index].duration_sec;
        const float spd = std::max(std::abs(bw.speed), 1e-4f);
        if (dur > 1e-6f) {
            eff += bw.weight * (dur / spd);
            wsum += bw.weight;
        }
    }
    return (wsum > 1e-6f) ? (eff / wsum) : 1.0f;
}

void BlendSpace1D::sample(float param,
                          float normalized_phase,
                          bool looping,
                          const Skeleton& skel,
                          std::span<const AnimationClip> clips,
                          std::span<PoseTrs> out_pose,
                          std::span<float> out_morph_weights) const {
    std::vector<BlendWeight> weights;
    evaluate_weights(param, weights);
    blend_weighted_clips(weights, normalized_phase, looping, skel, clips, out_pose, out_morph_weights);
}

void BlendSpace1D::step(float dt,
                        float param,
                        bool looping,
                        const Skeleton& skel,
                        std::span<const AnimationClip> clips,
                        std::span<PoseTrs> out_pose,
                        std::span<float> out_morph_weights,
                        std::vector<FiredAnimEvent>* out_events,
                        ecs::Entity entity,
                        uint32_t layer_index,
                        float event_weight_threshold) {
    std::vector<BlendWeight> weights;
    evaluate_weights(param, weights);

    const float safe_dt = std::max(dt, 0.0f);
    const float eff_dur = compute_effective_duration(weights, clips);
    const float prev_phase = normalized_phase_;
    const float next_phase_raw = prev_phase + ((eff_dur > 1e-6f) ? (safe_dt / eff_dur) : 0.0f);

    if (looping) {
        float wrapped = std::fmod(next_phase_raw, 1.0f);
        if (wrapped < 0.0f) wrapped += 1.0f;
        normalized_phase_ = wrapped;
    } else {
        normalized_phase_ = std::clamp(next_phase_raw, 0.0f, 1.0f);
    }

    collect_blendspace_events(weights, prev_phase, next_phase_raw, looping, clips,
                              out_events, entity, layer_index, event_weight_threshold);
    blend_weighted_clips(weights, normalized_phase_, looping, skel, clips, out_pose, out_morph_weights);
}

// ============================================================================
// BlendSpace2D
// ============================================================================

void BlendSpace2D::clear() noexcept {
    samples_.clear();
    triangles_.clear();
    normalized_phase_ = 0.0f;
}

void BlendSpace2D::add_sample(BlendSample2D sample) {
    samples_.push_back(sample);
    rebuild_triangulation();
}

void BlendSpace2D::rebuild_triangulation() {
    triangles_.clear();
    const uint32_t n = static_cast<uint32_t>(samples_.size());
    if (n < 3u) {
        return;
    }

    // Build point list in double precision + 3 super-triangle vertices
    double min_x = std::numeric_limits<double>::max();
    double min_y = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();
    struct Pt2 { double x; double y; };
    std::vector<Pt2> pts;
    pts.reserve(n + 3u);
    for (const BlendSample2D& s : samples_) {
        const double px = static_cast<double>(s.position.x);
        const double py = static_cast<double>(s.position.y);
        min_x = std::min(min_x, px);
        min_y = std::min(min_y, py);
        max_x = std::max(max_x, px);
        max_y = std::max(max_y, py);
        pts.push_back({px, py});
    }

    const double dx = std::max(max_x - min_x, 1.0);
    const double dy = std::max(max_y - min_y, 1.0);
    const double delta = std::max(dx, dy) * 20.0;
    const double mid_x = 0.5 * (min_x + max_x);
    const double mid_y = 0.5 * (min_y + max_y);

    const uint32_t st0 = n;
    const uint32_t st1 = n + 1u;
    const uint32_t st2 = n + 2u;
    pts.push_back({mid_x - delta, mid_y - delta});
    pts.push_back({mid_x + delta, mid_y - delta});
    pts.push_back({mid_x, mid_y + delta * 1.5});

    std::vector<BlendTriangle> tris;
    tris.push_back(BlendTriangle{st0, st1, st2});

    struct Edge { uint32_t a, b; };
    std::vector<BlendTriangle> bad_tris;
    std::vector<Edge> polygon;

    for (uint32_t pi = 0; pi < n; ++pi) {
        // Skip exact duplicate sample coordinates so Bowyer-Watson never generates zero-area triangles
        bool duplicate = false;
        for (uint32_t prev = 0; prev < pi; ++prev) {
            const double ddx = pts[pi].x - pts[prev].x;
            const double ddy = pts[pi].y - pts[prev].y;
            if (ddx * ddx + ddy * ddy <= 1e-10) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }

        bad_tris.clear();
        for (const BlendTriangle& t : tris) {
            if (in_circumcircle(pts[t.i0].x, pts[t.i0].y,
                                pts[t.i1].x, pts[t.i1].y,
                                pts[t.i2].x, pts[t.i2].y,
                                pts[pi].x, pts[pi].y)) {
                bad_tris.push_back(t);
            }
        }

        polygon.clear();
        auto add_boundary_edge = [&](uint32_t a, uint32_t b, size_t self_idx) {
            bool shared = false;
            for (size_t j = 0; j < bad_tris.size(); ++j) {
                if (j == self_idx) continue;
                const BlendTriangle& ot = bad_tris[j];
                const std::array<Edge, 3> oedges = {{{ot.i0, ot.i1}, {ot.i1, ot.i2}, {ot.i2, ot.i0}}};
                for (const Edge& oe : oedges) {
                    if ((oe.a == a && oe.b == b) || (oe.a == b && oe.b == a)) {
                        shared = true;
                        break;
                    }
                }
                if (shared) break;
            }
            if (!shared) {
                polygon.push_back(Edge{a, b});
            }
        };

        for (size_t i = 0; i < bad_tris.size(); ++i) {
            const BlendTriangle& bt = bad_tris[i];
            add_boundary_edge(bt.i0, bt.i1, i);
            add_boundary_edge(bt.i1, bt.i2, i);
            add_boundary_edge(bt.i2, bt.i0, i);
        }

        // Remove bad triangles from tris
        std::erase_if(tris, [&](const BlendTriangle& t) {
            for (const BlendTriangle& bt : bad_tris) {
                if (t.i0 == bt.i0 && t.i1 == bt.i1 && t.i2 == bt.i2) {
                    return true;
                }
            }
            return false;
        });

        // Re-triangulate cavity
        for (const Edge& e : polygon) {
            BlendTriangle nt{e.a, e.b, pi};
            if (cross2d(pts[nt.i0].x, pts[nt.i0].y,
                        pts[nt.i1].x, pts[nt.i1].y,
                        pts[nt.i2].x, pts[nt.i2].y) < 0.0) {
                std::swap(nt.i1, nt.i2);
            }
            tris.push_back(nt);
        }
    }

    // Discard any triangle referencing a super-triangle vertex or degenerate zero-area triangle
    for (const BlendTriangle& t : tris) {
        if (t.i0 >= n || t.i1 >= n || t.i2 >= n) {
            continue;
        }
        const double area2 = std::abs(cross2d(pts[t.i0].x, pts[t.i0].y,
                                              pts[t.i1].x, pts[t.i1].y,
                                              pts[t.i2].x, pts[t.i2].y));
        if (area2 > 1e-9) {
            triangles_.push_back(t);
        }
    }
}

void BlendSpace2D::evaluate_weights(Float2 param, std::vector<BlendWeight>& out_weights) const {
    out_weights.clear();
    const uint32_t n = static_cast<uint32_t>(samples_.size());
    if (n == 0u) {
        return;
    }
    const double px = std::isfinite(param.x) ? static_cast<double>(param.x) : 0.0;
    const double py = std::isfinite(param.y) ? static_cast<double>(param.y) : 0.0;

    if (n == 1u) {
        out_weights.push_back(BlendWeight{0u, samples_[0].clip_index, 1.0f, samples_[0].speed});
        return;
    }

    // 1. Check interior of any Delaunay triangle
    constexpr double kEps = 1e-5;
    for (const BlendTriangle& t : triangles_) {
        const Float2& a = samples_[t.i0].position;
        const Float2& b = samples_[t.i1].position;
        const Float2& c = samples_[t.i2].position;
        double u = 0.0, v = 0.0, w = 0.0;
        if (compute_barycentric(px, py, a.x, a.y, b.x, b.y, c.x, c.y, u, v, w)) {
            if (u >= -kEps && v >= -kEps && w >= -kEps) {
                u = std::max(0.0, u);
                v = std::max(0.0, v);
                w = std::max(0.0, w);
                const double sum = u + v + w;
                if (sum > 1e-12) {
                    u /= sum;
                    v /= sum;
                    w /= sum;
                    if (u > 1e-6) out_weights.push_back(BlendWeight{t.i0, samples_[t.i0].clip_index, static_cast<float>(u), samples_[t.i0].speed});
                    if (v > 1e-6) out_weights.push_back(BlendWeight{t.i1, samples_[t.i1].clip_index, static_cast<float>(v), samples_[t.i1].speed});
                    if (w > 1e-6) out_weights.push_back(BlendWeight{t.i2, samples_[t.i2].clip_index, static_cast<float>(w), samples_[t.i2].speed});
                    return;
                }
            }
        }
    }

    // 2. Outside hull (or collinear / 2-sample fallback): project onto nearest edge
    double best_dist_sq = std::numeric_limits<double>::max();
    uint32_t best_a = 0;
    uint32_t best_b = 0;
    double best_t = 0.0;

    auto test_edge = [&](uint32_t ia, uint32_t ib) {
        double d2 = 0.0;
        const double t = closest_point_on_segment_t(
            px, py,
            samples_[ia].position.x, samples_[ia].position.y,
            samples_[ib].position.x, samples_[ib].position.y,
            d2);
        if (d2 < best_dist_sq) {
            best_dist_sq = d2;
            best_a = ia;
            best_b = ib;
            best_t = t;
        }
    };

    if (!triangles_.empty()) {
        for (const BlendTriangle& t : triangles_) {
            test_edge(t.i0, t.i1);
            test_edge(t.i1, t.i2);
            test_edge(t.i2, t.i0);
        }
    } else {
        // 2-sample or strictly collinear samples: project onto principal axis, sort along it,
        // and test only adjacent sorted pairs so interior samples are never skipped.
        double max_d2 = 0.0;
        uint32_t end_a = 0u;
        uint32_t end_b = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = i + 1u; j < n; ++j) {
                const double ddx = static_cast<double>(samples_[j].position.x) - static_cast<double>(samples_[i].position.x);
                const double ddy = static_cast<double>(samples_[j].position.y) - static_cast<double>(samples_[i].position.y);
                const double d2 = ddx * ddx + ddy * ddy;
                if (d2 > max_d2) {
                    max_d2 = d2;
                    end_a = i;
                    end_b = j;
                }
            }
        }
        if (max_d2 <= 1e-12) {
            out_weights.push_back(BlendWeight{0u, samples_[0].clip_index, 1.0f, samples_[0].speed});
            return;
        }
        const double inv_len = 1.0 / std::sqrt(max_d2);
        const double ox = static_cast<double>(samples_[end_a].position.x);
        const double oy = static_cast<double>(samples_[end_a].position.y);
        const double ax = (static_cast<double>(samples_[end_b].position.x) - ox) * inv_len;
        const double ay = (static_cast<double>(samples_[end_b].position.y) - oy) * inv_len;

        std::vector<std::pair<double, uint32_t>> sorted;
        sorted.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            const double proj = (static_cast<double>(samples_[i].position.x) - ox) * ax +
                                (static_cast<double>(samples_[i].position.y) - oy) * ay;
            sorted.emplace_back(proj, i);
        }
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const auto& lhs, const auto& rhs) noexcept { return lhs.first < rhs.first; });

        for (size_t k = 0; k + 1u < sorted.size(); ++k) {
            test_edge(sorted[k].second, sorted[k + 1u].second);
        }
    }

    const float wb = static_cast<float>(std::clamp(best_t, 0.0, 1.0));
    const float wa = 1.0f - wb;
    if (best_a == best_b || wb <= 1e-6f) {
        out_weights.push_back(BlendWeight{best_a, samples_[best_a].clip_index, 1.0f, samples_[best_a].speed});
    } else if (wa <= 1e-6f) {
        out_weights.push_back(BlendWeight{best_b, samples_[best_b].clip_index, 1.0f, samples_[best_b].speed});
    } else {
        out_weights.push_back(BlendWeight{best_a, samples_[best_a].clip_index, wa, samples_[best_a].speed});
        out_weights.push_back(BlendWeight{best_b, samples_[best_b].clip_index, wb, samples_[best_b].speed});
    }
}

float BlendSpace2D::compute_effective_duration(std::span<const BlendWeight> weights,
                                               std::span<const AnimationClip> clips) const noexcept {
    float eff = 0.0f;
    float wsum = 0.0f;
    for (const BlendWeight& bw : weights) {
        if (bw.weight <= 1e-6f || bw.clip_index >= clips.size()) {
            continue;
        }
        const float dur = clips[bw.clip_index].duration_sec;
        const float spd = std::max(std::abs(bw.speed), 1e-4f);
        if (dur > 1e-6f) {
            eff += bw.weight * (dur / spd);
            wsum += bw.weight;
        }
    }
    return (wsum > 1e-6f) ? (eff / wsum) : 1.0f;
}

void BlendSpace2D::sample(Float2 param,
                          float normalized_phase,
                          bool looping,
                          const Skeleton& skel,
                          std::span<const AnimationClip> clips,
                          std::span<PoseTrs> out_pose,
                          std::span<float> out_morph_weights) const {
    std::vector<BlendWeight> weights;
    evaluate_weights(param, weights);
    blend_weighted_clips(weights, normalized_phase, looping, skel, clips, out_pose, out_morph_weights);
}

void BlendSpace2D::step(float dt,
                        Float2 param,
                        bool looping,
                        const Skeleton& skel,
                        std::span<const AnimationClip> clips,
                        std::span<PoseTrs> out_pose,
                        std::span<float> out_morph_weights,
                        std::vector<FiredAnimEvent>* out_events,
                        ecs::Entity entity,
                        uint32_t layer_index,
                        float event_weight_threshold) {
    std::vector<BlendWeight> weights;
    evaluate_weights(param, weights);

    const float safe_dt = std::max(dt, 0.0f);
    const float eff_dur = compute_effective_duration(weights, clips);
    const float prev_phase = normalized_phase_;
    const float next_phase_raw = prev_phase + ((eff_dur > 1e-6f) ? (safe_dt / eff_dur) : 0.0f);

    if (looping) {
        float wrapped = std::fmod(next_phase_raw, 1.0f);
        if (wrapped < 0.0f) wrapped += 1.0f;
        normalized_phase_ = wrapped;
    } else {
        normalized_phase_ = std::clamp(next_phase_raw, 0.0f, 1.0f);
    }

    collect_blendspace_events(weights, prev_phase, next_phase_raw, looping, clips,
                              out_events, entity, layer_index, event_weight_threshold);
    blend_weighted_clips(weights, normalized_phase_, looping, skel, clips, out_pose, out_morph_weights);
}

} // namespace stratum::animation
