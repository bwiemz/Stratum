#include "stratum/physics/hair_sim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>

namespace stratum::physics {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr float kMaxHairSpeed = 45.0f;
constexpr float kMaxWindAccel = 180.0f;

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (unsigned s = 0u; s < 32u; s += 8u) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (unsigned s = 0u; s < 64u; s += 8u) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_f32(uint64_t& h, float v) noexcept {
    const float c = (v == 0.0f) ? 0.0f : v;
    fnv_mix_u32(h, std::bit_cast<uint32_t>(c));
}

inline uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline float hash_01(uint32_t x) noexcept {
    return static_cast<float>(hash_u32(x) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline Vec3 safe_normalize_v3(Vec3 v, Vec3 fallback) noexcept {
    const float l2 = length_sq(v);
    if (!std::isfinite(l2) || l2 <= 1e-12f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

inline Vec3 catmull_rom(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float t) noexcept {
    const float t2 = t * t;
    const float t3 = t2 * t;
    return (p1 * 2.0f +
            (p2 - p0) * t +
            (p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3) * t2 +
            (-p0 + p1 * 3.0f - p2 * 3.0f + p3) * t3) * 0.5f;
}

inline Mat4 resolve_entity_world_matrix(const ecs::World& world, ecs::Entity e) noexcept {
    if (!e.is_valid() || !world.is_alive(e)) {
        return Mat4::identity();
    }
    if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
        return tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
    }
    return Mat4::identity();
}

inline ecs::Entity find_entity_by_name(const ecs::World& world, std::string_view target_name) noexcept {
    if (target_name.empty()) {
        return ecs::Entity::null();
    }
    ecs::Entity found = ecs::Entity::null();
    world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
        if (!found.is_valid() && nc.view() == target_name) {
            found = e;
        }
    });
    return found;
}

inline void resolve_point_colliders(Vec3& p,
                                    Vec3 prev_p,
                                    float hair_friction,
                                    std::span<const ClothCollider> colliders) noexcept {
    for (const ClothCollider& col : colliders) {
        const float eff_r = col.radius + col.margin;
        const float mu = std::clamp(col.friction * hair_friction, 0.0f, 1.0f);
        bool hit = false;
        Vec3 nrm(0.0f, 1.0f, 0.0f);
        float pen = 0.0f;

        if (col.type == ClothColliderType::Sphere) {
            const Vec3 c(col.center_a);
            const Vec3 d = p - c;
            const float dist = length(d);
            if (dist < eff_r) {
                hit = true;
                nrm = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 1.0f, 0.0f);
                pen = eff_r - dist;
                p = c + nrm * eff_r;
            }
        } else if (col.type == ClothColliderType::Capsule) {
            const Vec3 a(col.center_a);
            const Vec3 b(col.center_b);
            const Vec3 ab = b - a;
            const float ab_l2 = length_sq(ab);
            const float t = (ab_l2 > 1e-10f)
                ? std::clamp(dot(p - a, ab) / ab_l2, 0.0f, 1.0f)
                : 0.0f;
            const Vec3 closest = a + ab * t;
            const Vec3 d = p - closest;
            const float dist = length(d);
            if (dist < eff_r) {
                hit = true;
                nrm = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 1.0f, 0.0f);
                pen = eff_r - dist;
                p = closest + nrm * eff_r;
            }
        } else if (col.type == ClothColliderType::Plane) {
            const Vec3 pn = safe_normalize_v3(Vec3(col.normal), Vec3(0.0f, 1.0f, 0.0f));
            const float sd = dot(p, pn) - col.plane_offset;
            if (sd < col.margin) {
                hit = true;
                nrm = pn;
                pen = col.margin - sd;
                p = p + pn * pen;
            }
        }

        if (hit && mu > 0.0f) {
            const Vec3 disp = p - prev_p;
            const Vec3 disp_tan = disp - nrm * dot(disp, nrm);
            const float tl = length(disp_tan);
            if (tl > 1e-7f) {
                const float max_f = mu * pen;
                const float sc = (tl <= max_f) ? 1.0f : (max_f / tl);
                p = p - disp_tan * sc;
            }
        }
    }
}

} // namespace

Vec3 evaluate_hair_wind(Vec3 world_pos,
                        float sim_time,
                        uint32_t strand_index,
                        Vec3 base_wind,
                        float turbulence) noexcept {
    if (turbulence <= 1e-6f) {
        return base_wind;
    }
    const float phase = static_cast<float>(strand_index) * 0.6180339f;
    const float wx = std::sin(sim_time * 3.1f + world_pos.x * 1.4f + phase) +
                     0.45f * std::cos(sim_time * 6.2f + world_pos.y * 1.9f - phase * 0.7f);
    const float wy = 0.28f * std::sin(sim_time * 3.9f + world_pos.z * 1.6f + phase * 1.3f);
    const float wz = std::cos(sim_time * 2.6f - world_pos.x * 1.1f + phase * 0.9f) +
                     0.40f * std::sin(sim_time * 5.4f + world_pos.y * 1.5f);
    return base_wind + Vec3(wx, wy, wz) * turbulence;
}

void HairSim::clear() noexcept {
    positions_.clear();
    prev_positions_.clear();
    prev_frame_positions_.clear();
    velocities_.clear();
    rest_local_positions_.clear();
    rest_seg_lengths_.clear();
    rest_bend_lengths_.clear();
    rest_arc_lengths_.clear();
    guide_count_ = 0u;
    points_per_strand_ = 0u;
    sim_time_ = 0.0f;
    step_count_ = 0u;
}

void HairSim::init_scalp_cap(const HairSimDesc& desc, const Mat4& initial_scalp_world) {
    desc_ = desc;
    desc_.guide_strand_count = std::clamp(desc_.guide_strand_count, 1u, 1024u);
    desc_.points_per_strand = std::clamp(desc_.points_per_strand, 3u, kMaxPointsPerStrand);
    desc_.child_strands_per_guide = std::clamp(desc_.child_strands_per_guide, 1u, 16u);
    desc_.spline_subdivisions = std::clamp(desc_.spline_subdivisions, 1u, 4u);
    desc_.strand_length = std::max(desc_.strand_length, 0.05f);
    desc_.scalp_radius = std::max(desc_.scalp_radius, 0.03f);

    const uint32_t gcount = desc_.guide_strand_count;
    std::vector<Float3> local_roots(gcount);
    std::vector<Float3> local_dirs(gcount);

    // Golden-angle Fibonacci distribution over the upper/back scalp crown hemisphere so strands
    // start strictly outside the scalp sphere and sweep cleanly back/down away from the face.
    constexpr float kGoldenAngle = 2.399963229728653f;
    for (uint32_t s = 0u; s < gcount; ++s) {
        const float u = (static_cast<float>(s) + 0.5f) / static_cast<float>(gcount);
        // Polar angle from crown (0.10 rad) down to upper-back/sides (1.05 rad)
        const float theta = 0.10f + u * 0.95f;
        const float phi = static_cast<float>(s) * kGoldenAngle + hash_01(desc_.seed ^ (s * 2654435761u)) * 0.25f;
        const float sin_t = std::sin(theta);
        const float cos_t = std::cos(theta);
        const float x = sin_t * std::cos(phi);
        const float y = std::max(cos_t, 0.18f);
        // Bias roots to the rear/crown (-Z) so no strand begins across the front face
        const float z = std::min(sin_t * std::sin(phi) - 0.35f, 0.12f);
        const Vec3 radial = safe_normalize_v3(Vec3(x, y, z), Vec3(0.0f, 0.85f, -0.52f));
        const Vec3 root = radial * desc_.scalp_radius;

        // Initial growth sweeps outward & backward from the crown before draping downward,
        // preventing segments from plunging into the scalp/head collider on tick 1.
        const Vec3 growth = safe_normalize_v3(
            Vec3(radial.x * 0.65f, -0.45f + radial.y * 0.25f, std::min(radial.z * 0.65f - 0.58f, -0.35f)),
            Vec3(0.0f, -0.55f, -0.83f));

        local_roots[s] = root.to_float3();
        local_dirs[s] = growth.to_float3();
    }

    init_from_guides(desc_, local_roots, local_dirs, initial_scalp_world);
}

void HairSim::init_from_guides(const HairSimDesc& desc,
                               std::span<const Float3> local_roots,
                               std::span<const Float3> local_dirs,
                               const Mat4& initial_scalp_world) {
    clear();
    desc_ = desc;
    guide_count_ = static_cast<uint32_t>(std::min<size_t>(local_roots.size(), 1024u));
    points_per_strand_ = std::clamp(desc_.points_per_strand, 3u, kMaxPointsPerStrand);
    desc_.guide_strand_count = guide_count_;
    desc_.points_per_strand = points_per_strand_;
    desc_.child_strands_per_guide = std::clamp(desc_.child_strands_per_guide, 1u, 16u);
    desc_.spline_subdivisions = std::clamp(desc_.spline_subdivisions, 1u, 4u);
    desc_.strand_length = std::max(desc_.strand_length, 0.05f);

    if (guide_count_ == 0u) {
        return;
    }

    const size_t total = static_cast<size_t>(guide_count_) * points_per_strand_;
    positions_.resize(total);
    prev_positions_.resize(total);
    prev_frame_positions_.resize(total);
    velocities_.assign(total, Float3{0.0f, 0.0f, 0.0f});
    rest_local_positions_.resize(total);
    rest_seg_lengths_.assign(total, 0.0f);
    rest_bend_lengths_.assign(total, 0.0f);
    rest_arc_lengths_.assign(total, 0.0f);

    const float base_seg = desc_.strand_length / static_cast<float>(points_per_strand_ - 1u);

    for (uint32_t s = 0u; s < guide_count_; ++s) {
        const Vec3 root_l(local_roots[s]);
        const Vec3 dir_l = (s < local_dirs.size())
            ? safe_normalize_v3(Vec3(local_dirs[s]), Vec3(0.0f, -1.0f, 0.0f))
            : Vec3(0.0f, -1.0f, 0.0f);
        // Subtle natural length variation per guide strand (0.85x .. 1.15x)
        const float len_var = 0.85f + 0.30f * hash_01((desc_.seed + 17u) ^ (s * 747796405u));
        const float seg_len = base_seg * len_var;
        const size_t base = static_cast<size_t>(s) * points_per_strand_;

        Vec3 cur_l = root_l;
        float arc = 0.0f;
        for (uint32_t k = 0u; k < points_per_strand_; ++k) {
            if (k > 0u) {
                const float frac = static_cast<float>(k) / static_cast<float>(points_per_strand_ - 1u);
                // Natural parabolic drape curve from scalp root into gravity direction
                const Vec3 seg_dir = safe_normalize_v3(
                    dir_l * (1.0f - 0.45f * frac) + Vec3(0.0f, -0.55f * frac, -0.18f * frac),
                    Vec3(0.0f, -1.0f, 0.0f));
                cur_l += seg_dir * seg_len;
                arc += seg_len;
            }
            rest_local_positions_[base + k] = cur_l.to_float3();
            rest_seg_lengths_[base + k] = (k > 0u) ? seg_len : 0.0f;
            rest_arc_lengths_[base + k] = arc;
            const Vec3 wp = initial_scalp_world.transform_point(cur_l);
            positions_[base + k] = wp.to_float3();
            prev_positions_[base + k] = wp.to_float3();
            prev_frame_positions_[base + k] = wp.to_float3();
        }

        for (uint32_t k = 1u; k + 1u < points_per_strand_; ++k) {
            const Vec3 p_prev(rest_local_positions_[base + k - 1u]);
            const Vec3 p_next(rest_local_positions_[base + k + 1u]);
            rest_bend_lengths_[base + k] = length(p_next - p_prev);
        }
    }
}

void HairSim::resolve_initial_colliders(std::span<const ClothCollider> colliders) noexcept {
    if (positions_.empty() || points_per_strand_ < 2u || colliders.empty()) {
        return;
    }
    const uint32_t P = points_per_strand_;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        for (uint32_t s = 0u; s < guide_count_; ++s) {
            const size_t base = static_cast<size_t>(s) * P;
            for (uint32_t k = 1u; k < P; ++k) {
                Vec3 p(positions_[base + k]);
                for (const ClothCollider& col : colliders) {
                    const float eff_r = col.radius + col.margin + 0.005f;
                    if (col.type == ClothColliderType::Sphere) {
                        const Vec3 c(col.center_a);
                        const Vec3 d = p - c;
                        const float dist = length(d);
                        if (dist < eff_r) {
                            const Vec3 nrm = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 0.4f, -0.92f);
                            p = c + nrm * eff_r;
                        }
                    } else if (col.type == ClothColliderType::Capsule) {
                        const Vec3 a(col.center_a);
                        const Vec3 b(col.center_b);
                        const Vec3 ab = b - a;
                        const float ab2 = length_sq(ab);
                        const float t = (ab2 > 1e-10f) ? std::clamp(dot(p - a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
                        const Vec3 closest = a + ab * t;
                        const Vec3 d = p - closest;
                        const float dist = length(d);
                        if (dist < eff_r) {
                            const Vec3 nrm = (dist > 1e-6f) ? (d * (1.0f / dist)) : Vec3(0.0f, 0.4f, -0.92f);
                            p = closest + nrm * eff_r;
                        }
                    } else if (col.type == ClothColliderType::Plane) {
                        const Vec3 nrm = safe_normalize_v3(Vec3(col.normal), Vec3(0.0f, 1.0f, 0.0f));
                        const float sd = dot(p, nrm) - col.plane_offset;
                        if (sd < col.margin) {
                            p = p + nrm * (col.margin - sd);
                        }
                    }
                }
                // Re-enforce rest segment length from parent point k-1
                const Vec3 p_prev(positions_[base + k - 1u]);
                const float rest_l = rest_seg_lengths_[base + k];
                const Vec3 seg = p - p_prev;
                const float seg_l = length(seg);
                if (seg_l > 1e-6f && rest_l > 1e-6f) {
                    p = p_prev + seg * (rest_l / seg_l);
                }
                positions_[base + k] = p.to_float3();
            }
        }
    }
    prev_positions_ = positions_;
    prev_frame_positions_ = positions_;
    std::fill(velocities_.begin(), velocities_.end(), Float3{0.0f, 0.0f, 0.0f});
}

void HairSim::step(float dt,
                   const Mat4& scalp_world_matrix,
                   std::span<const ClothCollider> colliders) {
    if (positions_.empty() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }

    // Record start-of-step positions for exact motion-vector velocity output
    prev_frame_positions_ = positions_;

    const float clamped_dt = std::min(dt, 0.05f);
    const uint32_t substeps = std::clamp(desc_.substeps, 1u, 16u);
    const uint32_t iters = std::clamp(desc_.solver_iterations, 1u, 16u);
    const float h = clamped_dt / static_cast<float>(substeps);
    const float inv_h = 1.0f / h;
    const float inv_h2 = inv_h * inv_h;
    const float damp = std::exp(-std::max(desc_.damping, 0.0f) * h * 60.0f);

    const Vec3 grav(desc_.gravity);
    const Vec3 base_wind(desc_.wind_velocity);
    const float turb = std::max(desc_.wind_turbulence, 0.0f);
    const float alpha_s = std::max(desc_.stretch_compliance, 0.0f) * inv_h2;
    const float alpha_b = std::max(desc_.bend_compliance, 0.0f) * inv_h2;
    const float lra_mul = std::max(desc_.lra_max_stretch, 1.0f);

    const uint32_t P = points_per_strand_;
    float lambda_stretch[kMaxPointsPerStrand]{};
    float lambda_bend[kMaxPointsPerStrand]{};

    for (uint32_t sub = 0u; sub < substeps; ++sub) {
        sim_time_ += h;

        for (uint32_t s = 0u; s < guide_count_; ++s) {
            const size_t base = static_cast<size_t>(s) * P;

            // 1. Pin root to live animated scalp bone transform
            const Vec3 root_world = scalp_world_matrix.transform_point(Vec3(rest_local_positions_[base]));
            prev_positions_[base] = positions_[base];
            positions_[base] = root_world.to_float3();
            velocities_[base] = Float3{0.0f, 0.0f, 0.0f};

            // 2. Predict dynamic strand nodes with gravity + wind turbulence + Cosserat rest bias
            for (uint32_t k = 1u; k < P; ++k) {
                const size_t idx = base + k;
                const Vec3 pk(positions_[idx]);
                prev_positions_[idx] = positions_[idx];

                const Vec3 wind = evaluate_hair_wind(pk, sim_time_, s, base_wind, turb);
                const Vec3 vk(velocities_[idx]);
                Vec3 aero = (wind - vk) * 1.85f;
                const float alen = length(aero);
                if (!std::isfinite(alen)) {
                    aero = Vec3::zero();
                } else if (alen > kMaxWindAccel) {
                    aero = aero * (kMaxWindAccel / alen);
                }

                Vec3 v_new = (vk + (grav + aero) * h) * damp;
                const float sp = length(v_new);
                if (!std::isfinite(sp)) {
                    v_new = Vec3::zero();
                } else if (sp > kMaxHairSpeed) {
                    v_new = v_new * (kMaxHairSpeed / sp);
                }
                velocities_[idx] = v_new.to_float3();
                positions_[idx] = (pk + v_new * h).to_float3();
                lambda_stretch[k] = 0.0f;
                lambda_bend[k] = 0.0f;
            }

            // 3. XPBD stretch + Cosserat/LRA bend + head/shoulder capsule collision iterations
            for (uint32_t it = 0u; it < iters; ++it) {
                // Distance stretch constraints along strand (root-to-tip Gauss-Seidel)
                for (uint32_t k = 0u; k + 1u < P; ++k) {
                    const size_t i0 = base + k;
                    const size_t i1 = base + k + 1u;
                    const float w0 = (k == 0u) ? 0.0f : 1.0f;
                    const float w1 = 1.0f;
                    const Vec3 p0(positions_[i0]);
                    const Vec3 p1(positions_[i1]);
                    const Vec3 diff = p1 - p0;
                    const float dist = length(diff);
                    if (dist <= 1e-7f) continue;

                    const float L0 = rest_seg_lengths_[i1];
                    const float C = dist - L0;
                    const float dl = (-C - alpha_s * lambda_stretch[k + 1u]) / (w0 + w1 + alpha_s);
                    lambda_stretch[k + 1u] += dl;
                    const Vec3 corr = diff * (dl / dist);
                    if (w0 > 0.0f) {
                        positions_[i0] = (p0 - corr * w0).to_float3();
                    }
                    positions_[i1] = (p1 + corr * w1).to_float3();
                }

                // 2-hop XPBD bend constraints (k-1 <-> k+1) preserving natural strand stiffness
                for (uint32_t k = 1u; k + 1u < P; ++k) {
                    const size_t i0 = base + k - 1u;
                    const size_t i2 = base + k + 1u;
                    const float w0 = (k == 1u) ? 0.0f : 1.0f;
                    const float w2 = 1.0f;
                    const Vec3 p0(positions_[i0]);
                    const Vec3 p2(positions_[i2]);
                    const Vec3 diff = p2 - p0;
                    const float dist = length(diff);
                    if (dist <= 1e-7f) continue;

                    const float L_bend = rest_bend_lengths_[base + k];
                    const float C = dist - L_bend;
                    const float dl = (-C - alpha_b * lambda_bend[k]) / (w0 + w2 + alpha_b);
                    lambda_bend[k] += dl;
                    const Vec3 corr = diff * (dl / dist);
                    if (w0 > 0.0f) {
                        positions_[i0] = (p0 - corr * w0).to_float3();
                    }
                    positions_[i2] = (p2 + corr * w2).to_float3();
                }

                // Cosserat root-frame stiffness: gently bias near-root nodes toward transformed rest pose
                // so hair emerges smoothly from scalp follicles rather than collapsing vertically at root!
                const float root_stiff = 1.0f / (1.0f + alpha_b * 18.0f);
                for (uint32_t k = 1u; k < std::min(P, 4u); ++k) {
                    const float falloff = (1.0f - static_cast<float>(k) / 4.0f) * 0.22f * root_stiff;
                    const Vec3 rest_w = scalp_world_matrix.transform_point(Vec3(rest_local_positions_[base + k]));
                    const Vec3 cur(positions_[base + k]);
                    positions_[base + k] = (cur + (rest_w - cur) * falloff).to_float3();
                }

                // Long-Range Attachment (LRA) clamp from root + capsule/sphere collisions
                for (uint32_t k = 1u; k < P; ++k) {
                    const size_t idx = base + k;
                    Vec3 p(positions_[idx]);
                    const Vec3 from_root = p - root_world;
                    const float rdist = length(from_root);
                    const float max_arc = rest_arc_lengths_[idx] * lra_mul;
                    if (rdist > max_arc && rdist > 1e-6f) {
                        p = root_world + from_root * (max_arc / rdist);
                    }
                    if (!colliders.empty()) {
                        resolve_point_colliders(p, Vec3(prev_positions_[idx]), desc_.friction, colliders);
                    }
                    positions_[idx] = p.to_float3();
                }
            }

            // 4. Derive XPBD velocities
            for (uint32_t k = 1u; k < P; ++k) {
                const size_t idx = base + k;
                Vec3 v = (Vec3(positions_[idx]) - Vec3(prev_positions_[idx])) * inv_h;
                const float sp = length(v);
                if (!std::isfinite(sp)) {
                    positions_[idx] = prev_positions_[idx];
                    v = Vec3::zero();
                } else if (sp > kMaxHairSpeed) {
                    v = v * (kMaxHairSpeed / sp);
                }
                velocities_[idx] = v.to_float3();
            }
        }
    }

    ++step_count_;
}

void HairSim::interpolate_child_strands(std::vector<HairRibbonVertex>& out_vertices) const {
    out_vertices.resize(total_ribbon_vertices());
    interpolate_child_strands(std::span<HairRibbonVertex>(out_vertices.data(), out_vertices.size()));
}

void HairSim::interpolate_child_strands(std::span<HairRibbonVertex> out_vertices) const noexcept {
    const uint32_t P = points_per_strand_;
    const uint32_t subdiv = std::max(desc_.spline_subdivisions, 1u);
    const uint32_t children_per = std::max(desc_.child_strands_per_guide, 1u);
    const uint32_t out_pts = interpolated_points_per_strand();
    const size_t needed = static_cast<size_t>(guide_count_) * children_per * out_pts;
    if (P < 2u || guide_count_ == 0u || out_vertices.size() < needed) {
        return;
    }

    constexpr float kGoldenAngle = 2.399963229728653f;
    const float w_root = std::max(desc_.root_width, 0.001f);
    const float w_tip = std::max(desc_.tip_width, 0.0005f);

    for (uint32_t g = 0u; g < guide_count_; ++g) {
        const size_t gbase = static_cast<size_t>(g) * P;
        // Build stable orthonormal basis around guide root tangent for consistent child clumping
        const Vec3 g_t0 = safe_normalize_v3(
            Vec3(positions_[gbase + 1u]) - Vec3(positions_[gbase]),
            Vec3(0.0f, -1.0f, 0.0f));
        const Vec3 ref = (std::abs(g_t0.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
        const Vec3 b1 = safe_normalize_v3(cross(ref, g_t0), Vec3(1.0f, 0.0f, 0.0f));
        const Vec3 b2 = cross(g_t0, b1);

        for (uint32_t c = 0u; c < children_per; ++c) {
            const uint32_t child_global = g * children_per + c;
            const float seed01 = hash_01(desc_.seed ^ (child_global * 2654435761u));
            const float ang = static_cast<float>(c) * kGoldenAngle + seed01 * 1.2f;
            const float rad_frac = (c == 0u) ? 0.0f : std::sqrt((static_cast<float>(c) + 0.5f) / static_cast<float>(children_per));
            const Vec3 clump_dir = b1 * std::cos(ang) + b2 * std::sin(ang);
            const float clump_r = desc_.clump_radius * rad_frac;
            const size_t obase = static_cast<size_t>(child_global) * out_pts;

            for (uint32_t oi = 0u; oi < out_pts; ++oi) {
                const uint32_t seg = std::min(oi / subdiv, P - 2u);
                const float local_u = (oi == out_pts - 1u)
                    ? 1.0f
                    : static_cast<float>(oi - seg * subdiv) / static_cast<float>(subdiv);
                const float t_global = static_cast<float>(oi) / static_cast<float>(out_pts - 1u);

                const uint32_t k0 = (seg > 0u) ? (seg - 1u) : 0u;
                const uint32_t k1 = seg;
                const uint32_t k2 = seg + 1u;
                const uint32_t k3 = std::min(seg + 2u, P - 1u);

                Vec3 curr_p = catmull_rom(
                    Vec3(positions_[gbase + k0]), Vec3(positions_[gbase + k1]),
                    Vec3(positions_[gbase + k2]), Vec3(positions_[gbase + k3]), local_u);
                Vec3 prev_p = catmull_rom(
                    Vec3(prev_frame_positions_[gbase + k0]), Vec3(prev_frame_positions_[gbase + k1]),
                    Vec3(prev_frame_positions_[gbase + k2]), Vec3(prev_frame_positions_[gbase + k3]), local_u);

                // Clump tapers smoothly from scalp root toward lock tip + subtle wave frizz
                const float clump_env = 0.65f + 0.35f * (1.0f - t_global * 0.55f);
                const float frizz = desc_.frizz_amplitude * t_global *
                                    std::sin(t_global * 14.0f + seed01 * 6.283185f);
                const Vec3 offset = clump_dir * (clump_r * clump_env + frizz);
                curr_p += offset;
                prev_p += offset;

                const float half_w = 0.5f * (w_root + (w_tip - w_root) * std::pow(t_global, 0.75f));

                HairRibbonVertex& rv = out_vertices[obase + oi];
                rv.curr_pos_width = Float4{curr_p.x, curr_p.y, curr_p.z, half_w};
                rv.prev_pos_t = Float4{prev_p.x, prev_p.y, prev_p.z, t_global};
                rv.tangent_seed = Float4{0.0f, -1.0f, 0.0f, seed01};
            }

            // Compute smooth central-difference unit tangents along the interpolated curve
            for (uint32_t oi = 0u; oi < out_pts; ++oi) {
                const uint32_t prev_i = (oi > 0u) ? (oi - 1u) : 0u;
                const uint32_t next_i = std::min(oi + 1u, out_pts - 1u);
                const Float4& a = out_vertices[obase + prev_i].curr_pos_width;
                const Float4& b = out_vertices[obase + next_i].curr_pos_width;
                const Vec3 tan = safe_normalize_v3(
                    Vec3(b.x - a.x, b.y - a.y, b.z - a.z),
                    Vec3(0.0f, -1.0f, 0.0f));
                out_vertices[obase + oi].tangent_seed.x = tan.x;
                out_vertices[obase + oi].tangent_seed.y = tan.y;
                out_vertices[obase + oi].tangent_seed.z = tan.z;
            }
        }
    }
}

uint64_t HairSim::compute_state_hash() const noexcept {
    uint64_t h = kFnvOffset;
    fnv_mix_u32(h, guide_count_);
    fnv_mix_u32(h, points_per_strand_);
    fnv_mix_f32(h, sim_time_);
    fnv_mix_u64(h, step_count_);
    for (size_t i = 0u; i < positions_.size(); ++i) {
        fnv_mix_f32(h, positions_[i].x);
        fnv_mix_f32(h, positions_[i].y);
        fnv_mix_f32(h, positions_[i].z);
        fnv_mix_f32(h, velocities_[i].x);
        fnv_mix_f32(h, velocities_[i].y);
        fnv_mix_f32(h, velocities_[i].z);
    }
    return h;
}

HairSimSnapshot HairSim::capture_snapshot() const {
    HairSimSnapshot snap{};
    snap.positions.assign(positions_.begin(), positions_.end());
    snap.prev_positions.assign(prev_positions_.begin(), prev_positions_.end());
    snap.prev_frame_positions.assign(prev_frame_positions_.begin(), prev_frame_positions_.end());
    snap.velocities.assign(velocities_.begin(), velocities_.end());
    snap.sim_time = sim_time_;
    snap.step_count = step_count_;
    return snap;
}

bool HairSim::restore_snapshot(const HairSimSnapshot& snap) {
    if (positions_.empty() ||
        snap.positions.size() != positions_.size() ||
        snap.prev_positions.size() != prev_positions_.size() ||
        snap.velocities.size() != velocities_.size()) {
        return false;
    }
    if (!snap.prev_frame_positions.empty() &&
        snap.prev_frame_positions.size() != prev_frame_positions_.size()) {
        return false;
    }
    if (!std::isfinite(snap.sim_time) || snap.sim_time < 0.0f) {
        return false;
    }
    auto finite_f3 = [](const Float3& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    for (size_t i = 0u; i < positions_.size(); ++i) {
        if (!finite_f3(snap.positions[i]) ||
            !finite_f3(snap.prev_positions[i]) ||
            !finite_f3(snap.velocities[i])) {
            return false;
        }
    }
    for (const Float3& pfp : snap.prev_frame_positions) {
        if (!finite_f3(pfp)) {
            return false;
        }
    }

    for (size_t i = 0u; i < positions_.size(); ++i) {
        positions_[i] = snap.positions[i];
        prev_positions_[i] = snap.prev_positions[i];
        prev_frame_positions_[i] = (i < snap.prev_frame_positions.size())
            ? snap.prev_frame_positions[i]
            : snap.prev_positions[i];
        velocities_[i] = snap.velocities[i];
    }
    sim_time_ = snap.sim_time;
    step_count_ = snap.step_count;
    return true;
}

HairSimStats HairSim::stats() const noexcept {
    HairSimStats st{};
    st.guide_strand_count = guide_count_;
    st.points_per_strand = points_per_strand_;
    st.total_child_strands = total_child_strands();
    st.interpolated_points_per_strand = interpolated_points_per_strand();
    st.total_ribbon_vertices = total_ribbon_vertices();

    for (uint32_t s = 0u; s < guide_count_; ++s) {
        const size_t base = static_cast<size_t>(s) * points_per_strand_;
        for (uint32_t k = 0u; k < points_per_strand_; ++k) {
            const Float3& p = positions_[base + k];
            const Float3& v = velocities_[base + k];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                st.has_non_finite = true;
            }
            if (k > 0u) {
                st.kinetic_energy += 0.5f * 0.002f * length_sq(Vec3(v));
                const float L0 = rest_seg_lengths_[base + k];
                if (L0 > 1e-6f) {
                    const float d = length(Vec3(p) - Vec3(positions_[base + k - 1u]));
                    st.max_segment_strain = std::max(st.max_segment_strain, std::abs(d - L0) / L0);
                }
            }
        }
    }
    return st;
}

HairSimDesc hair_desc_from_component(const ecs::HairComponent& comp,
                                     Vec3 world_gravity,
                                     uint64_t session_rng_seed) noexcept {
    HairSimDesc d{};
    d.guide_strand_count = std::clamp(comp.guide_strand_count, 1u, 1024u);
    d.points_per_strand = std::clamp(comp.points_per_strand, 3u, HairSim::kMaxPointsPerStrand);
    d.child_strands_per_guide = std::clamp(comp.child_strands_per_guide, 1u, 16u);
    d.spline_subdivisions = std::clamp(comp.spline_subdivisions, 1u, 4u);
    d.strand_length = std::max(comp.strand_length, 0.05f);
    d.root_width = std::max(comp.root_width, 0.001f);
    d.tip_width = std::max(comp.tip_width, 0.0005f);
    d.scalp_radius = std::max(comp.scalp_radius, 0.03f);
    d.clump_radius = std::max(comp.clump_radius, 0.0f);
    d.frizz_amplitude = std::max(comp.frizz_amplitude, 0.0f);
    d.gravity = (world_gravity * comp.gravity_scale).to_float3();
    d.wind_velocity = comp.wind_velocity;
    d.wind_turbulence = comp.wind_turbulence;
    d.stretch_compliance = comp.stretch_compliance;
    d.bend_compliance = comp.bend_compliance;
    d.lra_max_stretch = comp.lra_max_stretch;
    d.damping = comp.damping;
    d.friction = comp.friction;
    d.substeps = std::clamp(comp.substeps, 1u, 16u);
    d.solver_iterations = std::clamp(comp.solver_iterations, 1u, 16u);
    const uint32_t seed_mix = (session_rng_seed != 0ULL)
        ? static_cast<uint32_t>((session_rng_seed ^ (session_rng_seed >> 32u)) * 0x9E3779B9ULL)
        : 0u;
    d.seed = comp.seed ^ seed_mix;
    return d;
}

HairSim& ensure_hair_sim(ecs::HairComponent& comp,
                         const Mat4& scalp_world_matrix,
                         uint64_t session_rng_seed) {
    HairSim* sim = get_hair_sim(comp);
    if (!sim || !sim->is_initialized()) {
        auto ptr = std::make_shared<HairSim>();
        const HairSimDesc desc = hair_desc_from_component(comp, Vec3(0.0f, -9.81f, 0.0f), session_rng_seed);
        ptr->init_scalp_cap(desc, scalp_world_matrix);
        comp.hair_sim = ptr;
        return *ptr;
    }
    return *sim;
}

HairSim* get_hair_sim(ecs::HairComponent& comp) noexcept {
    return static_cast<HairSim*>(comp.hair_sim.get());
}

const HairSim* get_hair_sim(const ecs::HairComponent& comp) noexcept {
    return static_cast<const HairSim*>(comp.hair_sim.get());
}

Mat4 resolve_hair_scalp_matrix(const ecs::World& world,
                               ecs::Entity hair_entity,
                               const ecs::HairComponent& comp,
                               const BoneMatrixLookupFn& bone_lookup,
                               const BoneIndexLookupFn& bone_index_lookup) {
    ecs::Entity skel_ent = ecs::Entity::null();
    if (!comp.skeleton_entity_name.empty()) {
        skel_ent = find_entity_by_name(world, comp.skeleton_entity_name);
    } else if (world.has<ecs::SkinnedMeshComponent>(hair_entity)) {
        skel_ent = hair_entity;
    } else if (const auto* hc = world.get<ecs::HierarchyComponent>(hair_entity);
               hc && hc->parent.is_valid() && world.has<ecs::SkinnedMeshComponent>(hc->parent)) {
        skel_ent = hc->parent;
    }

    if (skel_ent.is_valid() && !comp.scalp_bone_name.empty() && bone_lookup && bone_index_lookup) {
        const int32_t j_idx = bone_index_lookup(skel_ent, comp.scalp_bone_name);
        std::vector<Mat4> bone_mats;
        if (j_idx >= 0 && bone_lookup(skel_ent, bone_mats) &&
            static_cast<size_t>(j_idx) < bone_mats.size()) {
            return bone_mats[static_cast<size_t>(j_idx)] * Mat4::translate(Vec3(comp.scalp_offset));
        }
    }

    const Mat4 base_wm = skel_ent.is_valid()
        ? resolve_entity_world_matrix(world, skel_ent)
        : resolve_entity_world_matrix(world, hair_entity);
    return base_wm * Mat4::translate(Vec3(comp.scalp_offset));
}

void collect_hair_colliders_for_entity(const ecs::World&,
                                       ecs::Entity,
                                       const ecs::HairComponent& comp,
                                       const Mat4& scalp_world_matrix,
                                       std::vector<ClothCollider>& out_colliders) {
    out_colliders.clear();
    if (comp.has_head_capsule) {
        const Vec3 ha = scalp_world_matrix.transform_point(Vec3(comp.head_capsule_a));
        const Vec3 hb = scalp_world_matrix.transform_point(Vec3(comp.head_capsule_b));
        out_colliders.push_back(ClothCollider::make_capsule(
            ha.to_float3(), hb.to_float3(), std::max(comp.head_capsule_radius, 0.02f), comp.friction, 0.01f));
    }
    if (comp.has_shoulder_capsule) {
        const Vec3 sa = scalp_world_matrix.transform_point(Vec3(comp.shoulder_capsule_a));
        const Vec3 sb = scalp_world_matrix.transform_point(Vec3(comp.shoulder_capsule_b));
        out_colliders.push_back(ClothCollider::make_capsule(
            sa.to_float3(), sb.to_float3(), std::max(comp.shoulder_capsule_radius, 0.02f), comp.friction, 0.015f));
    }
}

void step_world_hair(ecs::World& world,
                     float fixed_dt,
                     Vec3 world_gravity,
                     const BoneMatrixLookupFn& bone_lookup,
                     const BoneIndexLookupFn& bone_index_lookup,
                     uint64_t session_rng_seed) {
    if (!std::isfinite(fixed_dt) || fixed_dt <= 0.0f) {
        return;
    }

    std::vector<ClothCollider> colliders;
    std::vector<ecs::Entity> hair_entities;
    world.each<ecs::HairComponent>([&](ecs::Entity e, const ecs::HairComponent& hc) {
        if (hc.enabled) {
            hair_entities.push_back(e);
        }
    });

    std::sort(hair_entities.begin(), hair_entities.end(),
              [&](ecs::Entity a, ecs::Entity b) noexcept {
                  const auto* pa = world.get<ecs::PersistentIdComponent>(a);
                  const auto* pb = world.get<ecs::PersistentIdComponent>(b);
                  const bool a_pid = (pa != nullptr && pa->is_valid());
                  const bool b_pid = (pb != nullptr && pb->is_valid());
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (pa->hi != pb->hi) return pa->hi < pb->hi;
                      if (pa->lo != pb->lo) return pa->lo < pb->lo;
                  }
                  const auto* na = world.get<ecs::NameComponent>(a);
                  const auto* nb = world.get<ecs::NameComponent>(b);
                  const bool a_nm = (na != nullptr && !na->view().empty());
                  const bool b_nm = (nb != nullptr && !nb->view().empty());
                  if (a_nm != b_nm) return a_nm;
                  if (a_nm && na->view() != nb->view()) return na->view() < nb->view();
                  return (a.index != b.index) ? (a.index < b.index) : (a.generation < b.generation);
              });

    for (ecs::Entity e : hair_entities) {
        auto* hc = world.get<ecs::HairComponent>(e);
        if (!hc || !hc->enabled) continue;

        const Mat4 scalp_wm = resolve_hair_scalp_matrix(world, e, *hc, bone_lookup, bone_index_lookup);
        const bool was_uninit = (get_hair_sim(*hc) == nullptr || !get_hair_sim(*hc)->is_initialized());
        HairSim& sim = ensure_hair_sim(*hc, scalp_wm, session_rng_seed);
        sim.set_desc(hair_desc_from_component(*hc, world_gravity, session_rng_seed));

        collect_hair_colliders_for_entity(world, e, *hc, scalp_wm, colliders);
        if (was_uninit && sim.step_count() == 0u) {
            sim.resolve_initial_colliders(colliders);
        }
        sim.step(fixed_dt, scalp_wm, colliders);
    }
}

} // namespace stratum::physics
