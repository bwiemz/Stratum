#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/vfx_graph.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <string_view>

namespace stratum::particles {

namespace {

constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;

inline void fnv_mix_u8(uint64_t& h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
}

inline void fnv_mix_u32(uint64_t& h, uint32_t v) noexcept {
    for (int s = 0; s < 32; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_u64(uint64_t& h, uint64_t v) noexcept {
    for (int s = 0; s < 64; s += 8) {
        fnv_mix_u8(h, static_cast<uint8_t>((v >> s) & 0xFFu));
    }
}

inline void fnv_mix_f32(uint64_t& h, float v) noexcept {
    if (v == 0.0f) v = 0.0f;
    fnv_mix_u32(h, std::bit_cast<uint32_t>(v));
}

inline Float4 lerp_f4(const Float4& a, const Float4& b, float t) noexcept {
    return Float4{
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t
    };
}

inline Vec3 safe_normalize(Vec3 v, Vec3 fallback) noexcept {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        return fallback;
    }
    const float ls = length_sq(v);
    if (std::isfinite(ls) && ls > 1e-12f) {
        return v * (1.0f / std::sqrt(ls));
    }
    return fallback;
}

inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool is_finite_mat4(const Mat4& m) noexcept {
    for (int c = 0; c < 4; ++c) {
        if (!std::isfinite(m.cols[c].x) || !std::isfinite(m.cols[c].y) ||
            !std::isfinite(m.cols[c].z) || !std::isfinite(m.cols[c].w)) {
            return false;
        }
    }
    return true;
}

inline Vec3 sanitize_pos(Float3 p) noexcept {
    return Vec3(
        std::isfinite(p.x) ? std::clamp(p.x, -1.0e7f, 1.0e7f) : 0.0f,
        std::isfinite(p.y) ? std::clamp(p.y, -1.0e7f, 1.0e7f) : 0.0f,
        std::isfinite(p.z) ? std::clamp(p.z, -1.0e7f, 1.0e7f) : 0.0f
    );
}

inline Vec3 sanitize_scale(Float3 s) noexcept {
    return Vec3(
        std::isfinite(s.x) ? std::clamp(s.x, -1.0e4f, 1.0e4f) : 1.0f,
        std::isfinite(s.y) ? std::clamp(s.y, -1.0e4f, 1.0e4f) : 1.0f,
        std::isfinite(s.z) ? std::clamp(s.z, -1.0e4f, 1.0e4f) : 1.0f
    );
}

inline Quat sanitize_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return Quat::identity();
    }
    const float ls = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!std::isfinite(ls) || ls <= 1e-24f) {
        return Quat::identity();
    }
    const float inv = 1.0f / std::sqrt(ls);
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

inline Quat extract_rotation_from_mat4(const Mat4& m) noexcept {
    if (!is_finite_mat4(m)) {
        return Quat::identity();
    }
    Vec3 c0 = m.cols[0].xyz();
    Vec3 c1 = m.cols[1].xyz();
    Vec3 c2 = m.cols[2].xyz();
    const float l0 = length_sq(c0);
    const float l1 = length_sq(c1);
    const float l2 = length_sq(c2);
    if (!std::isfinite(l0) || !std::isfinite(l1) || !std::isfinite(l2) ||
        l0 <= 1e-18f || l1 <= 1e-18f || l2 <= 1e-18f) {
        return Quat::identity();
    }
    c0 = c0 * (1.0f / std::sqrt(l0));
    c1 = c1 * (1.0f / std::sqrt(l1));
    c2 = c2 * (1.0f / std::sqrt(l2));

    // Ensure proper right-handed orthonormal basis (handle negative scales / shear cleanly)
    if (dot(cross(c0, c1), c2) < 0.0f) {
        c2 = -c2;
    }
    c2 = safe_normalize(cross(c0, c1), Vec3(0.0f, 0.0f, 1.0f));
    c1 = safe_normalize(cross(c2, c0), Vec3(0.0f, 1.0f, 0.0f));

    // Matrix entries m(row, col) = cols[col][row]
    const float m00 = c0.x, m01 = c1.x, m02 = c2.x;
    const float m10 = c0.y, m11 = c1.y, m12 = c2.y;
    const float m20 = c0.z, m21 = c1.z, m22 = c2.z;

    const float tr = m00 + m11 + m22;
    Quat q = Quat::identity();
    if (tr > 0.0f) {
        const float s = 2.0f * std::sqrt(std::max(0.0f, tr + 1.0f));
        if (s > 1e-12f) {
            q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
        }
    } else if (m00 > m11 && m00 > m22) {
        const float s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + m00 - m11 - m22));
        if (s > 1e-12f) {
            q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
        }
    } else if (m11 > m22) {
        const float s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + m11 - m00 - m22));
        if (s > 1e-12f) {
            q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
        }
    } else {
        const float s = 2.0f * std::sqrt(std::max(0.0f, 1.0f + m22 - m00 - m11));
        if (s > 1e-12f) {
            q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
        }
    }
    return sanitize_quat(q);
}

inline Vec3 perturb_direction(Vec3 base_dir, float max_angle_rad, uint32_t& rng) noexcept {
    if (max_angle_rad <= 1e-5f) {
        return base_dir;
    }
    Vec3 right, up, fwd;
    ParticleSystemCpu::build_basis(base_dir, right, up, fwd);
    const float u1 = pcg_unorm(rng);
    const float u2 = pcg_unorm(rng);
    const float cos_max = std::cos(max_angle_rad);
    const float cos_theta = 1.0f + u1 * (cos_max - 1.0f);
    const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = kTwoPi * u2;
    return safe_normalize(
        fwd * cos_theta + (right * std::cos(phi) + up * std::sin(phi)) * sin_theta,
        fwd);
}

inline Vec3 sample_uniform_sphere_dir(uint32_t& rng) noexcept {
    const float u = pcg_unorm(rng);
    const float v = pcg_unorm(rng);
    const float z = 1.0f - 2.0f * u;
    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = kTwoPi * v;
    return Vec3(r * std::cos(phi), z, r * std::sin(phi));
}

} // namespace

// ============================================================================
// RibbonTrail
// ============================================================================

void RibbonTrail::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (RibbonPoint& pt : points_) {
        pt.position += local_shift;
    }
}

void RibbonTrail::update_age_only(float dt) {
    if (!std::isfinite(dt) || dt <= 0.0f || points_.empty()) {
        return;
    }
    for (RibbonPoint& pt : points_) {
        pt.age += dt;
    }
    size_t expired = 0u;
    while (expired < points_.size() &&
           (!std::isfinite(points_[expired].age) || points_[expired].age >= points_[expired].max_age)) {
        ++expired;
    }
    if (expired > 0u) {
        points_.erase(points_.begin(), points_.begin() + static_cast<std::ptrdiff_t>(expired));
    }
}

void RibbonTrail::record_point(Vec3 world_pos, const RibbonTrailConfig& cfg) {
    if (!cfg.enabled || !is_finite_vec3(world_pos)) {
        return;
    }
    const uint32_t max_pts = std::clamp(cfg.max_points, 2u, kMaxRibbonPoints);
    const float min_d = std::isfinite(cfg.min_vertex_distance) ? std::max(0.001f, cfg.min_vertex_distance) : 0.05f;
    const float life = std::isfinite(cfg.lifetime_sec) ? std::clamp(cfg.lifetime_sec, 0.02f, 3600.0f) : 0.65f;

    if (points_.empty()) {
        points_.push_back(RibbonPoint{world_pos, 0.0f, life});
        return;
    }
    const float dist = length(world_pos - points_.back().position);
    if (std::isfinite(dist) && dist >= min_d) {
        points_.push_back(RibbonPoint{world_pos, 0.0f, life});
        if (points_.size() > max_pts) {
            const size_t excess = points_.size() - max_pts;
            points_.erase(points_.begin(), points_.begin() + static_cast<std::ptrdiff_t>(excess));
        }
    }
}

void RibbonTrail::step(Vec3 world_pos, float dt, const RibbonTrailConfig& cfg) {
    update_age_only(dt);
    if (cfg.enabled) {
        record_point(world_pos, cfg);
    }
}

void RibbonTrail::build_mesh(Vec3 camera_pos,
                             const RibbonTrailConfig& cfg,
                             ParticleVec<RibbonVertex>& out_verts,
                             ParticleVec<uint32_t>& out_indices) const {
    const size_t n = points_.size();
    if (!cfg.enabled || n < 2u) {
        return;
    }

    const uint32_t base_vtx = static_cast<uint32_t>(out_verts.size());
    const float inv_n = 1.0f / static_cast<float>(n - 1u);
    const uint32_t blend_u = (cfg.blend_mode == ParticleBlendMode::AlphaBlend) ? 1u : 0u;

    for (size_t i = 0u; i < n; ++i) {
        const RibbonPoint& pt = points_[i];
        // u = 0 at newest head (i = n - 1), u = 1 at oldest tail (i = 0)
        const float u = 1.0f - static_cast<float>(i) * inv_n;

        Vec3 tangent;
        if (i == 0u) {
            tangent = points_[1].position - points_[0].position;
        } else if (i + 1u == n) {
            tangent = points_[n - 1u].position - points_[n - 2u].position;
        } else {
            tangent = points_[i + 1u].position - points_[i - 1u].position;
        }
        tangent = safe_normalize(tangent, Vec3(1.0f, 0.0f, 0.0f));

        const Vec3 safe_cam = is_finite_vec3(camera_pos) ? camera_pos : (pt.position + Vec3(0.0f, 0.0f, 1.0f));
        const Vec3 to_cam = safe_normalize(safe_cam - pt.position, Vec3(0.0f, 0.0f, 1.0f));
        Vec3 side = cross(tangent, to_cam);
        if (length_sq(side) < 1e-10f) {
            side = cross(tangent, Vec3(0.0f, 1.0f, 0.0f));
        }
        side = safe_normalize(side, Vec3(1.0f, 0.0f, 0.0f));

        const float life_frac = std::isfinite(pt.age)
            ? std::clamp(1.0f - pt.age / std::max(pt.max_age, 1e-5f), 0.0f, 1.0f)
            : 0.0f;
        const float w_start = std::isfinite(cfg.width_start) ? std::max(0.0f, cfg.width_start) : 0.22f;
        const float w_end = std::isfinite(cfg.width_end) ? std::max(0.0f, cfg.width_end) : 0.02f;
        const float width = (w_start + (w_end - w_start) * u) * (0.25f + 0.75f * life_frac);
        const float half_w = 0.5f * std::max(0.0f, width);

        Float4 col = lerp_f4(cfg.color_start, cfg.color_end, u);
        col.w *= life_frac;
        const float soft_fade = std::isfinite(cfg.soft_fade_dist) ? std::max(0.0f, cfg.soft_fade_dist) : 0.35f;

        const Vec3 p_left = pt.position - side * half_w;
        const Vec3 p_right = pt.position + side * half_w;

        out_verts.push_back(RibbonVertex{
            p_left.to_float3(), u, col, 0.0f, soft_fade, blend_u, 0u
        });
        out_verts.push_back(RibbonVertex{
            p_right.to_float3(), u, col, 1.0f, soft_fade, blend_u, 0u
        });
    }

    for (size_t i = 0u; i + 1u < n; ++i) {
        const uint32_t b = base_vtx + static_cast<uint32_t>(i * 2u);
        out_indices.push_back(b + 0u);
        out_indices.push_back(b + 1u);
        out_indices.push_back(b + 2u);
        out_indices.push_back(b + 2u);
        out_indices.push_back(b + 1u);
        out_indices.push_back(b + 3u);
    }
}

// ============================================================================
// ParticleSystemCpu
// ============================================================================

ParticleSystemCpu::VfxGraphBinding::VfxGraphBinding() = default;
ParticleSystemCpu::VfxGraphBinding::~VfxGraphBinding() = default;
ParticleSystemCpu::VfxGraphBinding::VfxGraphBinding(VfxGraphBinding&&) noexcept = default;
ParticleSystemCpu::VfxGraphBinding& ParticleSystemCpu::VfxGraphBinding::operator=(VfxGraphBinding&&) noexcept = default;

ParticleSystemCpu::ParticleSystemCpu() = default;

ParticleSystemCpu::~ParticleSystemCpu() {
    clear();
}

ParticleSystemCpu::ParticleSystemCpu(ParticleSystemCpu&&) noexcept = default;
ParticleSystemCpu& ParticleSystemCpu::operator=(ParticleSystemCpu&&) noexcept = default;

void ParticleSystemCpu::clear() noexcept {
    for (EmitterRuntime& em : emitters_) {
        em.particles.clear();
        em.pending_bursts.clear();
        em.ribbon.clear();
    }
    emitters_.clear();
    pre_sync_entity_bursts_.clear();
    pre_sync_name_bursts_.clear();
    vfx_graphs_.clear();
}

Vec3 ParticleSystemCpu::sanitize_gravity(Vec3 world_gravity) noexcept {
    return Vec3(
        std::isfinite(world_gravity.x) ? std::clamp(world_gravity.x, -1.0e4f, 1.0e4f) : 0.0f,
        std::isfinite(world_gravity.y) ? std::clamp(world_gravity.y, -1.0e4f, 1.0e4f) : 0.0f,
        std::isfinite(world_gravity.z) ? std::clamp(world_gravity.z, -1.0e4f, 1.0e4f) : 0.0f
    );
}

void ParticleSystemCpu::extract_world_transform(const ecs::World& world,
                                                ecs::Entity entity,
                                                const ecs::TransformComponent& tf,
                                                Mat4& out_world_mat,
                                                Vec3& out_world_pos,
                                                Quat& out_world_rot) noexcept {
    Mat4 m = Mat4::identity();
    if (!tf.dirty && is_finite_mat4(tf.world_matrix)) {
        m = tf.world_matrix;
    } else {
        // Compose local TRS and walk HierarchyComponent::parent chain (cycle-guarded)
        // so parented transforms work even if called prior to world.update_transforms().
        m = Mat4::trs(sanitize_pos(tf.position), sanitize_quat(tf.rotation), sanitize_scale(tf.scale));
        ecs::Entity cur = entity;
        for (uint32_t depth = 0u; depth < 64u; ++depth) {
            const auto* hc = world.get<ecs::HierarchyComponent>(cur);
            if (!hc || !hc->parent.is_valid() || !world.is_alive(hc->parent)) {
                break;
            }
            const auto* ptf = world.get<ecs::TransformComponent>(hc->parent);
            if (!ptf) {
                break;
            }
            if (!ptf->dirty && is_finite_mat4(ptf->world_matrix)) {
                m = ptf->world_matrix * m;
                break;
            }
            const Mat4 pm = Mat4::trs(sanitize_pos(ptf->position), sanitize_quat(ptf->rotation), sanitize_scale(ptf->scale));
            m = pm * m;
            cur = hc->parent;
        }
    }

    if (!is_finite_mat4(m)) {
        m = Mat4::identity();
    }
    const Vec3 raw_pos = m.cols[3].xyz();
    if (!is_finite_vec3(raw_pos) ||
        std::abs(raw_pos.x) > 1.0e7f || std::abs(raw_pos.y) > 1.0e7f || std::abs(raw_pos.z) > 1.0e7f) {
        const Vec3 clamped_pos(
            std::isfinite(raw_pos.x) ? std::clamp(raw_pos.x, -1.0e7f, 1.0e7f) : 0.0f,
            std::isfinite(raw_pos.y) ? std::clamp(raw_pos.y, -1.0e7f, 1.0e7f) : 0.0f,
            std::isfinite(raw_pos.z) ? std::clamp(raw_pos.z, -1.0e7f, 1.0e7f) : 0.0f
        );
        m.cols[3] = Vec4(clamped_pos, 1.0f);
    }

    out_world_mat = m;
    out_world_pos = m.cols[3].xyz();
    out_world_rot = extract_rotation_from_mat4(m);
}

void ParticleSystemCpu::build_basis(Vec3 dir, Vec3& out_right, Vec3& out_up, Vec3& out_fwd) noexcept {
    out_fwd = safe_normalize(dir, Vec3(0.0f, 1.0f, 0.0f));
    const Vec3 ref = (std::abs(out_fwd.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    out_right = safe_normalize(cross(ref, out_fwd), Vec3(1.0f, 0.0f, 0.0f));
    out_up = cross(out_fwd, out_right);
}

void ParticleSystemCpu::sync_from_ecs(const ecs::World& world) {
    struct FoundEmitter {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        std::string name;
        ParticleEmitterDesc desc{};
        Mat4 world_mat{Mat4::identity()};
        Vec3 world_pos{0.0f, 0.0f, 0.0f};
        Quat world_rot{Quat::identity()};
    };

    std::vector<FoundEmitter> found;
    world.each<ecs::TransformComponent, ecs::ParticleEmitterComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::ParticleEmitterComponent& pec) {
            FoundEmitter fe{};
            fe.entity = e;
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
                fe.pid_hi = pid->hi;
                fe.pid_lo = pid->lo;
            }
            if (const auto* nc = world.get<ecs::NameComponent>(e)) {
                fe.name = std::string(nc->view());
                if (fe.pid_hi == 0ULL && fe.pid_lo == 0ULL && !fe.name.empty()) {
                    derive_dynamic_persistent_id(fe.name, fe.pid_hi, fe.pid_lo);
                }
            }
            fe.desc = ParticleEmitterDesc::from_component(pec);
            extract_world_transform(world, e, tf, fe.world_mat, fe.world_pos, fe.world_rot);
            found.push_back(std::move(fe));
        });

    std::sort(found.begin(), found.end(), [](const FoundEmitter& a, const FoundEmitter& b) {
        const bool a_pid = (a.pid_hi != 0ULL || a.pid_lo != 0ULL);
        const bool b_pid = (b.pid_hi != 0ULL || b.pid_lo != 0ULL);
        if (a_pid != b_pid) return a_pid;
        if (a_pid) {
            if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
            if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
        }
        if (a.name != b.name) return a.name < b.name;
        return a.entity.packed() < b.entity.packed();
    });

    // Remove emitters no longer present in ECS
    for (size_t i = emitters_.size(); i > 0u; --i) {
        const ecs::Entity ent = emitters_[i - 1u].entity;
        const bool still_exists = std::any_of(found.begin(), found.end(), [&](const FoundEmitter& f) {
            return f.entity == ent;
        });
        if (!still_exists) {
            emitters_.erase(emitters_.begin() + static_cast<std::ptrdiff_t>(i - 1u));
        }
    }

    // Add or update existing emitters in deterministic order
    for (const FoundEmitter& fe : found) {
        EmitterRuntime* existing = nullptr;
        for (EmitterRuntime& em : emitters_) {
            if (em.entity == fe.entity) {
                existing = &em;
                break;
            }
        }

        const uint32_t want_parents = std::clamp(fe.desc.max_particles, 1u, kMaxParticlesPerEmitter);
        const uint32_t want_sub_slots =
            (fe.desc.sub_emitter.trigger != SubEmitterTrigger::None &&
             fe.desc.sub_emitter.target_emitter_name.empty())
                ? std::clamp(fe.desc.sub_emitter.emit_count, 1u, kMaxSubSlotsPerParent)
                : 0u;
        const size_t want_total = static_cast<size_t>(want_parents) * (1u + want_sub_slots);

        if (!existing) {
            EmitterRuntime em{};
            em.entity = fe.entity;
            em.pid_hi = fe.pid_hi;
            em.pid_lo = fe.pid_lo;
            em.entity_name = fe.name;
            em.desc = fe.desc;
            em.world_matrix = fe.world_mat;
            em.world_pos = fe.world_pos;
            em.world_rot = fe.world_rot;
            em.parent_cap = want_parents;
            em.sub_slots = want_sub_slots;
            em.particles.resize(want_total);
            emitters_.push_back(std::move(em));
        } else {
            existing->pid_hi = fe.pid_hi;
            existing->pid_lo = fe.pid_lo;
            existing->entity_name = fe.name;
            existing->desc = fe.desc;
            existing->world_matrix = fe.world_mat;
            existing->world_pos = fe.world_pos;
            existing->world_rot = fe.world_rot;
            if (existing->parent_cap != want_parents ||
                existing->sub_slots != want_sub_slots ||
                existing->particles.size() != want_total ||
                (want_parents > 0u && existing->ring_cursor >= want_parents) ||
                (want_parents == 0u && existing->ring_cursor != 0u) ||
                existing->alive_count > want_total) {
                existing->parent_cap = want_parents;
                existing->sub_slots = want_sub_slots;
                existing->ring_cursor = 0u;
                existing->particles.assign(want_total, GpuParticle{});
                existing->alive_count = 0u;
            }
        }
    }

    std::sort(emitters_.begin(), emitters_.end(), [](const EmitterRuntime& a, const EmitterRuntime& b) {
        const bool a_pid = (a.pid_hi != 0ULL || a.pid_lo != 0ULL);
        const bool b_pid = (b.pid_hi != 0ULL || b.pid_lo != 0ULL);
        if (a_pid != b_pid) return a_pid;
        if (a_pid) {
            if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
            if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
        }
        if (a.entity_name != b.entity_name) return a.entity_name < b.entity_name;
        return a.entity.packed() < b.entity.packed();
    });

    // Deliver any bursts queued before an entity was first synced from ECS (and prune dead entities)
    if (!pre_sync_entity_bursts_.empty()) {
        ParticleVec<std::pair<ecs::Entity, PendingBurst>> remaining;
        for (const auto& [ent, burst] : pre_sync_entity_bursts_) {
            bool delivered = false;
            for (EmitterRuntime& em : emitters_) {
                if (em.entity == ent) {
                    em.pending_bursts.push_back(burst);
                    delivered = true;
                    break;
                }
            }
            if (!delivered && world.is_alive(ent)) {
                remaining.push_back({ent, burst});
            }
        }
        pre_sync_entity_bursts_.swap(remaining);
    }
    if (!pre_sync_name_bursts_.empty()) {
        ParticleVec<std::pair<std::string, PendingBurst>> remaining;
        for (auto& [ename, burst] : pre_sync_name_bursts_) {
            bool delivered = false;
            for (EmitterRuntime& em : emitters_) {
                if (em.entity_name == ename) {
                    em.pending_bursts.push_back(burst);
                    delivered = true;
                    break;
                }
            }
            if (!delivered) {
                remaining.push_back({std::move(ename), burst});
            }
        }
        pre_sync_name_bursts_.swap(remaining);
    }
}

bool ParticleSystemCpu::trigger_burst(ecs::Entity entity,
                                      uint32_t count,
                                      std::optional<Vec3> override_world_pos) {
    if (count == 0u || !entity.is_valid()) return false;
    PendingBurst b{};
    b.count = count;
    if (override_world_pos.has_value() && is_finite_vec3(*override_world_pos)) {
        b.has_override_pos = true;
        b.override_pos = *override_world_pos;
    }
    for (EmitterRuntime& em : emitters_) {
        if (em.entity == entity) {
            em.pending_bursts.push_back(b);
            return true;
        }
    }
    pre_sync_entity_bursts_.push_back({entity, b});
    return true;
}

bool ParticleSystemCpu::trigger_burst_by_name(std::string_view entity_name,
                                              uint32_t count,
                                              std::optional<Vec3> override_world_pos) {
    if (count == 0u || entity_name.empty()) return false;
    PendingBurst b{};
    b.count = count;
    if (override_world_pos.has_value() && is_finite_vec3(*override_world_pos)) {
        b.has_override_pos = true;
        b.override_pos = *override_world_pos;
    }
    for (EmitterRuntime& em : emitters_) {
        if (em.entity_name == entity_name) {
            em.pending_bursts.push_back(b);
            return true;
        }
    }
    pre_sync_name_bursts_.push_back({std::string(entity_name), b});
    return true;
}

void ParticleSystemCpu::spawn_inline_sub_particles(EmitterRuntime& em,
                                                   uint32_t parent_slot,
                                                   Vec3 origin,
                                                   uint32_t event_seed) {
    if (em.sub_slots == 0u) {
        return;
    }
    const SubEmitterConfig& sub = em.desc.sub_emitter;
    const uint32_t base = em.parent_cap + parent_slot * em.sub_slots;

    for (uint32_t c = 0u; c < em.sub_slots; ++c) {
        uint32_t rng = pcg_hash(event_seed ^ (c * 2654435761u + 0xA511E9B3u));
        const Vec3 dir = sample_uniform_sphere_dir(rng);
        const float spd = pcg_range(rng, sub.speed_min, sub.speed_max);
        const float life = pcg_range(rng, sub.lifetime_min, sub.lifetime_max);

        GpuParticle& cp = em.particles[base + c];
        cp.pos_age = Float4{origin.x, origin.y, origin.z, 0.0f};
        cp.vel_lifetime = Float4{dir.x * spd, dir.y * spd, dir.z * spd, life};
        cp.color = sub.color_start;
        cp.size_rot_ang_flags = Float4{sub.size_start, pcg_range(rng, 0.0f, kTwoPi), 0.0f, 1.0f};
        ++em.sub_emits;
    }
}

void ParticleSystemCpu::spawn_parent_particle(
    EmitterRuntime& em,
    uint32_t slot,
    uint32_t spawn_ordinal,
    std::optional<Vec3> override_pos,
    ParticleVec<std::pair<std::string, PendingBurst>>& deferred_target_bursts) {
    const ParticleEmitterDesc& d = em.desc;
    const uint32_t session_seed_mix = (session_rng_seed_ != 0ULL)
        ? static_cast<uint32_t>((session_rng_seed_ ^ (session_rng_seed_ >> 32u)) * 0x9E3779B9ULL)
        : 0u;
    const uint32_t effective_seed = d.seed ^ session_seed_mix;
    uint32_t rng = pcg_hash(effective_seed ^ (spawn_ordinal * 0x9E3779B9u) ^ (slot * 1664525u + 1013904223u));

    const Vec3 base_dir = safe_normalize(Vec3(d.emit_direction), Vec3(0.0f, 1.0f, 0.0f));
    Vec3 local_pos = Vec3::zero();
    Vec3 local_dir = base_dir;

    switch (d.shape) {
        case EmitterShape::Point: {
            local_pos = Vec3::zero();
            local_dir = perturb_direction(base_dir, radians(d.spread_deg), rng);
            break;
        }
        case EmitterShape::Sphere: {
            const Vec3 sdir = sample_uniform_sphere_dir(rng);
            const float rad = d.shape_radius * std::cbrt(pcg_unorm(rng));
            local_pos = sdir * rad;
            local_dir = sdir;
            break;
        }
        case EmitterShape::Cone: {
            Vec3 right, up, fwd;
            build_basis(base_dir, right, up, fwd);
            const float r = d.shape_radius * std::sqrt(pcg_unorm(rng));
            const float theta = kTwoPi * pcg_unorm(rng);
            local_pos = right * (r * std::cos(theta)) + up * (r * std::sin(theta));
            local_dir = perturb_direction(fwd, radians(d.cone_angle_deg), rng);
            break;
        }
        case EmitterShape::Box: {
            const float rx = pcg_unorm(rng) * 2.0f - 1.0f;
            const float ry = pcg_unorm(rng) * 2.0f - 1.0f;
            const float rz = pcg_unorm(rng) * 2.0f - 1.0f;
            local_pos = Vec3(rx * d.box_extents.x, ry * d.box_extents.y, rz * d.box_extents.z);
            local_dir = perturb_direction(base_dir, radians(d.spread_deg), rng);
            break;
        }
        case EmitterShape::Circle: {
            Vec3 right, up, fwd;
            build_basis(base_dir, right, up, fwd);
            const float r = d.shape_radius * std::sqrt(pcg_unorm(rng));
            const float theta = kTwoPi * pcg_unorm(rng);
            local_pos = right * (r * std::cos(theta)) + up * (r * std::sin(theta));
            local_dir = perturb_direction(fwd, radians(d.spread_deg), rng);
            break;
        }
    }

    const float spd = pcg_range(rng, d.speed_min, d.speed_max);
    const float life = pcg_range(rng, d.lifetime_min, d.lifetime_max);
    const float ang_vel = pcg_range(rng, d.angular_vel_min, d.angular_vel_max);
    const float init_rot = pcg_range(rng, 0.0f, kTwoPi);

    Vec3 spawn_pos = local_pos;
    Vec3 spawn_vel = local_dir * spd;
    if (d.space == ParticleSpace::World) {
        const Vec3 base_origin = override_pos.has_value() ? *override_pos : em.world_pos;
        spawn_pos = base_origin + em.world_rot.rotate(local_pos);
        spawn_vel = em.world_rot.rotate(spawn_vel);
    }

    GpuParticle& p = em.particles[slot];
    p.pos_age = Float4{spawn_pos.x, spawn_pos.y, spawn_pos.z, 0.0f};
    p.vel_lifetime = Float4{spawn_vel.x, spawn_vel.y, spawn_vel.z, life};
    p.color = d.color_curve.evaluate(0.0f);
    p.size_rot_ang_flags = Float4{d.size_curve.evaluate(0.0f), init_rot, ang_vel, 0.0f};

    if (d.sub_emitter.trigger == SubEmitterTrigger::OnBirth) {
        if (d.sub_emitter.target_emitter_name.empty()) {
            spawn_inline_sub_particles(em, slot, spawn_pos,
                                       effective_seed ^ (spawn_ordinal * 0x85EBCA6Bu) ^ (em.tick_index * 17u));
        } else {
            const Vec3 world_origin = (d.space == ParticleSpace::Local)
                ? (em.world_matrix * Vec4(spawn_pos, 1.0f)).xyz()
                : spawn_pos;
            deferred_target_bursts.push_back({
                d.sub_emitter.target_emitter_name,
                PendingBurst{d.sub_emitter.emit_count, true, world_origin}
            });
            em.sub_emits += d.sub_emitter.emit_count;
        }
    }
}

void ParticleSystemCpu::step_emitter(
    EmitterRuntime& em,
    float dt,
    Vec3 world_gravity,
    ParticleVec<std::pair<std::string, PendingBurst>>& deferred_target_bursts) {
    const ParticleEmitterDesc& d = em.desc;
    const SubEmitterConfig& sub = d.sub_emitter;

    const uint64_t required_slots =
        static_cast<uint64_t>(em.parent_cap) * (1ULL + static_cast<uint64_t>(em.sub_slots));
    if (em.parent_cap == 0u || required_slots > em.particles.size()) {
        return;
    }
    if (em.ring_cursor >= em.parent_cap) {
        em.ring_cursor %= em.parent_cap;
    }

    // 1. Update ribbon trail (tracks entity world position even if spawn_rate == 0)
    if (d.enabled && d.ribbon.enabled) {
        em.ribbon.step(em.world_pos, dt, d.ribbon);
    } else {
        em.ribbon.update_age_only(dt);
    }

    // 2. Determine total spawns for this tick (continuous rate + periodic burst + queued bursts)
    uint32_t continuous_and_periodic = 0u;
    if (d.enabled) {
        if (d.spawn_rate > 0.0f) {
            const double accum = static_cast<double>(em.spawn_accum) +
                                 static_cast<double>(d.spawn_rate) * static_cast<double>(dt);
            const double whole_d = std::floor(accum);
            const double clamped_whole = std::min(whole_d, static_cast<double>(em.parent_cap));
            const uint32_t whole = static_cast<uint32_t>(clamped_whole);
            em.spawn_accum = static_cast<float>(std::clamp(accum - whole_d, 0.0, 1.0));
            continuous_and_periodic = std::min(em.parent_cap, continuous_and_periodic + whole);
        }
        if (d.burst_count > 0u) {
            if (!em.initial_burst_done) {
                continuous_and_periodic = std::min(em.parent_cap, continuous_and_periodic + std::min(d.burst_count, em.parent_cap));
                em.initial_burst_done = true;
                em.burst_timer = 0.0f;
            } else if (d.looping && d.burst_interval > 1e-5f) {
                const double next_t = static_cast<double>(em.burst_timer) + static_cast<double>(dt);
                const double interval = static_cast<double>(d.burst_interval);
                if (next_t >= interval) {
                    const double cycles = std::floor(next_t / interval);
                    const double add_d = std::min(cycles * static_cast<double>(d.burst_count),
                                                  static_cast<double>(em.parent_cap));
                    continuous_and_periodic = std::min(em.parent_cap, continuous_and_periodic + static_cast<uint32_t>(add_d));
                    em.burst_timer = static_cast<float>(std::fmod(next_t, interval));
                } else {
                    em.burst_timer = static_cast<float>(next_t);
                }
            }
        }
    }

    // Pull any pending manual/sub-emitter bursts (disabled emitters ignore spawns for CPU/GPU parity)
    ParticleVec<PendingBurst> active_bursts;
    active_bursts.swap(em.pending_bursts);
    if (!d.enabled) {
        active_bursts.clear();
    }

    // 3. Advance existing inline child sub-particles first (exact parity with shaders/particles.comp)
    const Vec3 sub_grav = world_gravity * sub.gravity_scale;
    const double sub_damp_d = std::max(0.0, 1.0 - static_cast<double>(sub.drag) * static_cast<double>(dt));
    const float sub_damp = static_cast<float>(sub_damp_d);
    if (em.sub_slots > 0u) {
        const size_t sub_begin = em.parent_cap;
        const size_t sub_end = em.particles.size();
        for (size_t i = sub_begin; i < sub_end; ++i) {
            GpuParticle& cp = em.particles[i];
            if (cp.vel_lifetime.w <= 0.0f) continue;
            const double new_age_d = static_cast<double>(cp.pos_age.w) + static_cast<double>(dt);
            if (!std::isfinite(new_age_d) || new_age_d >= static_cast<double>(cp.vel_lifetime.w)) {
                cp.vel_lifetime.w = 0.0f;
                cp.color.w = 0.0f;
                cp.size_rot_ang_flags.x = 0.0f;
                continue;
            }
            const float new_age = static_cast<float>(new_age_d);
            Vec3 vel(cp.vel_lifetime.x, cp.vel_lifetime.y, cp.vel_lifetime.z);
            vel = (vel + sub_grav * dt) * sub_damp;
            Vec3 pos(cp.pos_age.x, cp.pos_age.y, cp.pos_age.z);
            pos += vel * dt;
            if (!is_finite_vec3(vel) || !is_finite_vec3(pos)) {
                cp.vel_lifetime.w = 0.0f;
                cp.color.w = 0.0f;
                cp.size_rot_ang_flags.x = 0.0f;
                continue;
            }

            const float t = std::clamp(new_age / cp.vel_lifetime.w, 0.0f, 1.0f);
            cp.pos_age = Float4{pos.x, pos.y, pos.z, new_age};
            cp.vel_lifetime.x = vel.x;
            cp.vel_lifetime.y = vel.y;
            cp.vel_lifetime.z = vel.z;
            cp.color = lerp_f4(sub.color_start, sub.color_end, t);
            cp.size_rot_ang_flags.x = std::max(0.0f, sub.size_start + (sub.size_end - sub.size_start) * t);
        }
    }

    // 4. Advance existing parent particles (skipping those that will be overwritten by this tick's spawns)
    uint32_t total_spawns_this_tick = continuous_and_periodic;
    for (const PendingBurst& pb : active_bursts) {
        total_spawns_this_tick = sat_add_u32(total_spawns_this_tick, pb.count);
    }
    const uint32_t capped_spawns = std::min(total_spawns_this_tick, em.parent_cap);

    const Vec3 parent_grav = world_gravity * d.gravity_scale;
    const double parent_damp_d = std::max(0.0, 1.0 - static_cast<double>(d.drag) * static_cast<double>(dt));
    const float parent_damp = static_cast<float>(parent_damp_d);

    for (uint32_t slot = 0u; slot < em.parent_cap; ++slot) {
        const uint32_t rel = (slot + em.parent_cap - em.ring_cursor) % em.parent_cap;
        if (rel < capped_spawns) {
            continue; // Will be freshly spawned below
        }
        GpuParticle& p = em.particles[slot];
        if (p.vel_lifetime.w <= 0.0f) {
            continue;
        }
        const double new_age_d = static_cast<double>(p.pos_age.w) + static_cast<double>(dt);
        if (!std::isfinite(new_age_d) || new_age_d >= static_cast<double>(p.vel_lifetime.w)) {
            const Vec3 death_pos(p.pos_age.x, p.pos_age.y, p.pos_age.z);
            p.vel_lifetime.w = 0.0f;
            p.color.w = 0.0f;
            p.size_rot_ang_flags.x = 0.0f;

            if (sub.trigger == SubEmitterTrigger::OnDeath && is_finite_vec3(death_pos)) {
                if (sub.target_emitter_name.empty()) {
                    const uint32_t session_seed_mix = (session_rng_seed_ != 0ULL)
                        ? static_cast<uint32_t>((session_rng_seed_ ^ (session_rng_seed_ >> 32u)) * 0x9E3779B9ULL)
                        : 0u;
                    spawn_inline_sub_particles(em, slot, death_pos,
                                               (d.seed ^ session_seed_mix) ^ (slot * 0x27D4EB2Du) ^ (em.tick_index * 0x9E3779B9u));
                } else {
                    const Vec3 world_origin = (d.space == ParticleSpace::Local)
                        ? (em.world_matrix * Vec4(death_pos, 1.0f)).xyz()
                        : death_pos;
                    if (is_finite_vec3(world_origin)) {
                        deferred_target_bursts.push_back({
                            sub.target_emitter_name,
                            PendingBurst{sub.emit_count, true, world_origin}
                        });
                        em.sub_emits += sub.emit_count;
                    }
                }
            }
            continue;
        }

        const float new_age = static_cast<float>(new_age_d);
        Vec3 vel(p.vel_lifetime.x, p.vel_lifetime.y, p.vel_lifetime.z);
        vel = (vel + parent_grav * dt) * parent_damp;
        Vec3 pos(p.pos_age.x, p.pos_age.y, p.pos_age.z);
        pos += vel * dt;
        if (!is_finite_vec3(vel) || !is_finite_vec3(pos)) {
            p.vel_lifetime.w = 0.0f;
            p.color.w = 0.0f;
            p.size_rot_ang_flags.x = 0.0f;
            continue;
        }

        const float t = std::clamp(new_age / p.vel_lifetime.w, 0.0f, 1.0f);
        p.pos_age = Float4{pos.x, pos.y, pos.z, new_age};
        p.vel_lifetime.x = vel.x;
        p.vel_lifetime.y = vel.y;
        p.vel_lifetime.z = vel.z;
        p.color = d.color_curve.evaluate(t);
        p.size_rot_ang_flags.x = d.size_curve.evaluate(t);
        const float next_rot = p.size_rot_ang_flags.y + p.size_rot_ang_flags.z * dt;
        p.size_rot_ang_flags.y = std::isfinite(next_rot) ? next_rot : 0.0f;
    }

    // 5. Spawn new parent particles into deterministic ring slots
    uint32_t spawned_now = 0u;
    const uint32_t normal_spawns = std::min(continuous_and_periodic, capped_spawns);
    for (uint32_t i = 0u; i < normal_spawns; ++i) {
        const uint32_t slot = (em.ring_cursor + spawned_now) % em.parent_cap;
        const uint32_t ordinal = static_cast<uint32_t>(em.total_spawned + spawned_now);
        spawn_parent_particle(em, slot, ordinal, std::nullopt, deferred_target_bursts);
        ++spawned_now;
    }
    for (const PendingBurst& pb : active_bursts) {
        for (uint32_t i = 0u; i < pb.count && spawned_now < capped_spawns; ++i) {
            const uint32_t slot = (em.ring_cursor + spawned_now) % em.parent_cap;
            const uint32_t ordinal = static_cast<uint32_t>(em.total_spawned + spawned_now);
            const std::optional<Vec3> ov = pb.has_override_pos
                ? std::optional<Vec3>(pb.override_pos)
                : std::nullopt;
            spawn_parent_particle(em, slot, ordinal, ov, deferred_target_bursts);
            ++spawned_now;
        }
    }

    em.ring_cursor = (em.ring_cursor + spawned_now) % em.parent_cap;
    em.total_spawned += spawned_now;
    ++em.tick_index;

    uint32_t alive = 0u;
    for (const GpuParticle& p : em.particles) {
        if (p.is_alive()) ++alive;
    }
    em.alive_count = alive;
}

void ParticleSystemCpu::step(const ecs::World& world,
                             float dt,
                             Vec3 world_gravity,
                             const VfxCollisionQuery* collision_query) {
    STRATUM_PROFILE_CAT("ParticleSystemCpu::step", "particles");
    sync_from_ecs(world);
    if (!std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    const Vec3 safe_gravity = sanitize_gravity(world_gravity);

    ParticleVec<std::pair<std::string, PendingBurst>> deferred_target_bursts;
    for (EmitterRuntime& em : emitters_) {
        step_emitter(em, dt, safe_gravity, deferred_target_bursts);
    }

    // Deliver any cross-emitter named sub-emitter bursts to their targets immediately
    // (skipping disabled target emitters for CPU/GPU parity)
    for (const auto& [target_name, burst] : deferred_target_bursts) {
        for (EmitterRuntime& target : emitters_) {
            if (target.entity_name == target_name) {
                if (!target.desc.enabled) {
                    break;
                }
                const uint32_t n = std::min(burst.count, target.parent_cap);
                ParticleVec<std::pair<std::string, PendingBurst>> no_recurse;
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint32_t slot = (target.ring_cursor + i) % target.parent_cap;
                    const uint32_t ordinal = static_cast<uint32_t>(target.total_spawned + i);
                    const std::optional<Vec3> ov = burst.has_override_pos
                        ? std::optional<Vec3>(burst.override_pos)
                        : std::nullopt;
                    spawn_parent_particle(target, slot, ordinal, ov, no_recurse);
                }
                target.ring_cursor = (target.ring_cursor + n) % target.parent_cap;
                target.total_spawned += n;
                uint32_t alive = 0u;
                for (const GpuParticle& p : target.particles) {
                    if (p.is_alive()) ++alive;
                }
                target.alive_count = alive;
                break;
            }
        }
    }

    // Advance attached multi-stage .stvfx graphs in canonical order
    if (!vfx_graphs_.empty()) {
        for (size_t i = vfx_graphs_.size(); i > 0u; --i) {
            VfxGraphBinding& b = vfx_graphs_[i - 1u];
            if (!b.graph || (b.entity.is_valid() && !world.is_alive(b.entity))) {
                vfx_graphs_.erase(vfx_graphs_.begin() + static_cast<std::ptrdiff_t>(i - 1u));
            } else if (b.entity.is_valid()) {
                if (const auto* pid = world.get<ecs::PersistentIdComponent>(b.entity); pid && pid->is_valid()) {
                    b.pid_hi = pid->hi;
                    b.pid_lo = pid->lo;
                }
                if (const auto* nc = world.get<ecs::NameComponent>(b.entity); nc && !nc->view().empty()) {
                    b.entity_name = std::string(nc->view());
                }
                if (b.pid_hi == 0ULL && b.pid_lo == 0ULL && !b.entity_name.empty()) {
                    derive_dynamic_persistent_id(b.entity_name, b.pid_hi, b.pid_lo);
                }
            }
        }
        std::sort(vfx_graphs_.begin(), vfx_graphs_.end(),
                  [](const VfxGraphBinding& a, const VfxGraphBinding& b) {
                      if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                      if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      if (a.entity_name != b.entity_name) return a.entity_name < b.entity_name;
                      return a.entity.packed() < b.entity.packed();
                  });
        for (VfxGraphBinding& b : vfx_graphs_) {
            if (b.entity.is_valid() && world.is_alive(b.entity)) {
                if (const auto* tf = world.get<ecs::TransformComponent>(b.entity)) {
                    Mat4 wm{Mat4::identity()};
                    Vec3 wp = Vec3::zero();
                    Quat wr = Quat::identity();
                    extract_world_transform(world, b.entity, *tf, wm, wp, wr);
                    b.graph->set_origin(wp, wr);
                }
            }
            b.graph->step(dt, safe_gravity, collision_query);
        }
    }
}

Status ParticleSystemCpu::attach_vfx_graph(ecs::Entity entity, VfxAsset asset, std::string source_uri) {
    auto inst = std::make_unique<VfxGraphInstance>();
    if (auto st = inst->init(std::move(asset)); !st) {
        return st;
    }
    for (VfxGraphBinding& b : vfx_graphs_) {
        if (b.entity == entity) {
            b.source_uri = std::move(source_uri);
            b.graph = std::move(inst);
            return {};
        }
    }
    VfxGraphBinding binding{};
    binding.entity = entity;
    binding.source_uri = std::move(source_uri);
    binding.graph = std::move(inst);
    vfx_graphs_.push_back(std::move(binding));
    return {};
}

bool ParticleSystemCpu::detach_vfx_graph(ecs::Entity entity) noexcept {
    for (size_t i = 0u; i < vfx_graphs_.size(); ++i) {
        if (vfx_graphs_[i].entity == entity) {
            vfx_graphs_.erase(vfx_graphs_.begin() + static_cast<std::ptrdiff_t>(i));
            return true;
        }
    }
    return false;
}

Status ParticleSystemCpu::reload_vfx_graph_from_json(ecs::Entity entity,
                                                     std::string_view json_text,
                                                     std::string* out_error) {
    VfxGraphInstance* g = find_vfx_graph(entity);
    if (!g) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No .stvfx graph attached to entity"));
    }
    return g->reload_from_json(json_text, out_error);
}

Status ParticleSystemCpu::reload_vfx_graph_from_file(ecs::Entity entity,
                                                     const std::filesystem::path& path,
                                                     std::string* out_error) {
    VfxGraphInstance* g = find_vfx_graph(entity);
    if (!g) {
        return std::unexpected(make_error(ErrorCode::NotFound, "No .stvfx graph attached to entity"));
    }
    return g->reload_from_file(path, out_error);
}

VfxGraphInstance* ParticleSystemCpu::find_vfx_graph(ecs::Entity entity) noexcept {
    for (VfxGraphBinding& b : vfx_graphs_) {
        if (b.entity == entity) return b.graph.get();
    }
    return nullptr;
}

const VfxGraphInstance* ParticleSystemCpu::find_vfx_graph(ecs::Entity entity) const noexcept {
    for (const VfxGraphBinding& b : vfx_graphs_) {
        if (b.entity == entity) return b.graph.get();
    }
    return nullptr;
}

void ParticleSystemCpu::build_vfx_render_data(Vec3 camera_pos,
                                              ParticleRenderData& out_particles,
                                              ParticleVec<VfxMeshParticleInstance>& out_meshes,
                                              bool clear_outputs) const {
    if (clear_outputs) {
        out_particles.clear();
        out_meshes.clear();
    }
    for (const VfxGraphBinding& b : vfx_graphs_) {
        if (b.graph) {
            b.graph->build_render_data(camera_pos, out_particles, out_meshes, false);
        }
    }
}

void ParticleSystemCpu::build_render_data(Vec3 camera_pos, ParticleRenderData& out) const {
    out.clear();

    struct AlphaSortItem {
        GpuParticle particle;
        float dist_sq = 0.0f;
    };
    ParticleVec<AlphaSortItem> alpha_items;

    for (const EmitterRuntime& em : emitters_) {
        if (!em.desc.enabled) continue;
        const bool local = (em.desc.space == ParticleSpace::Local);
        const bool is_alpha = (em.desc.blend_mode == ParticleBlendMode::AlphaBlend);

        for (const GpuParticle& raw : em.particles) {
            if (!raw.is_alive() || raw.size_rot_ang_flags.x <= 0.0f || raw.color.w <= 0.001f) {
                continue;
            }
            GpuParticle gp = raw;
            if (local) {
                const Vec3 wp = (em.world_matrix * Vec4(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z, 1.0f)).xyz();
                gp.pos_age.x = wp.x;
                gp.pos_age.y = wp.y;
                gp.pos_age.z = wp.z;
            }
            if (is_alpha) {
                const Vec3 p(gp.pos_age.x, gp.pos_age.y, gp.pos_age.z);
                alpha_items.push_back(AlphaSortItem{gp, length_sq(p - camera_pos)});
            } else {
                out.additive_billboards.push_back(gp);
            }
        }
    }

    std::stable_sort(alpha_items.begin(), alpha_items.end(),
                     [](const AlphaSortItem& a, const AlphaSortItem& b) {
                         return a.dist_sq > b.dist_sq;
                     });
    out.alpha_billboards.reserve(alpha_items.size());
    for (const AlphaSortItem& item : alpha_items) {
        out.alpha_billboards.push_back(item.particle);
    }

    build_ribbon_meshes(camera_pos,
                        out.additive_ribbon_verts, out.additive_ribbon_indices,
                        out.alpha_ribbon_verts, out.alpha_ribbon_indices);
}

void ParticleSystemCpu::build_ribbon_meshes(Vec3 camera_pos,
                                            ParticleVec<RibbonVertex>& out_add_verts,
                                            ParticleVec<uint32_t>& out_add_indices,
                                            ParticleVec<RibbonVertex>& out_alpha_verts,
                                            ParticleVec<uint32_t>& out_alpha_indices) const {
    out_add_verts.clear();
    out_add_indices.clear();
    out_alpha_verts.clear();
    out_alpha_indices.clear();

    for (const EmitterRuntime& em : emitters_) {
        if (!em.desc.enabled || !em.desc.ribbon.enabled) continue;
        if (em.desc.ribbon.blend_mode == ParticleBlendMode::AlphaBlend) {
            em.ribbon.build_mesh(camera_pos, em.desc.ribbon, out_alpha_verts, out_alpha_indices);
        } else {
            em.ribbon.build_mesh(camera_pos, em.desc.ribbon, out_add_verts, out_add_indices);
        }
    }
}

ParticleSystemStats ParticleSystemCpu::stats() const noexcept {
    ParticleSystemStats s{};
    s.emitter_count = static_cast<uint32_t>(emitters_.size());
    for (const EmitterRuntime& em : emitters_) {
        s.particles_alive += em.alive_count;
        s.total_spawned += em.total_spawned;
        s.sub_emits += em.sub_emits;
        if (em.desc.ribbon.enabled && em.ribbon.point_count() >= 2u) {
            ++s.active_ribbons;
            s.ribbon_points += em.ribbon.point_count();
            s.ribbon_verts += em.ribbon.vertex_count();
        }
    }
    return s;
}

uint64_t ParticleSystemCpu::compute_state_hash(const ecs::World* world) const noexcept {
    uint64_t h = kFnv1a64OffsetBasis;
    auto mix_str = [&](std::string_view sv) noexcept {
        fnv_mix_u64(h, static_cast<uint64_t>(sv.size()));
        for (char c : sv) {
            fnv_mix_u8(h, static_cast<uint8_t>(c));
        }
    };
    auto mix_burst = [&](const PendingBurst& pb) noexcept {
        fnv_mix_u32(h, pb.count);
        fnv_mix_u8(h, pb.has_override_pos ? 1u : 0u);
        if (pb.has_override_pos) {
            fnv_mix_f32(h, pb.override_pos.x);
            fnv_mix_f32(h, pb.override_pos.y);
            fnv_mix_f32(h, pb.override_pos.z);
        }
    };

    try {
        struct EmitterOrder {
            size_t idx = 0u;
            uint64_t pid_hi = 0ULL;
            uint64_t pid_lo = 0ULL;
            std::string_view name;
        };
        std::vector<EmitterOrder> ordered;
        ordered.reserve(emitters_.size());
        for (size_t i = 0u; i < emitters_.size(); ++i) {
            const EmitterRuntime& em = emitters_[i];
            EmitterOrder eo{};
            eo.idx = i;
            eo.pid_hi = em.pid_hi;
            eo.pid_lo = em.pid_lo;
            eo.name = em.entity_name;
            if (world != nullptr && em.entity.is_valid() && world->is_alive(em.entity)) {
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(em.entity); pid && pid->is_valid()) {
                    eo.pid_hi = pid->hi;
                    eo.pid_lo = pid->lo;
                }
                if (const auto* nc = world->get<ecs::NameComponent>(em.entity); nc && !nc->view().empty()) {
                    eo.name = nc->view();
                }
            }
            if (eo.pid_hi == 0ULL && eo.pid_lo == 0ULL && !eo.name.empty()) {
                derive_dynamic_persistent_id(eo.name, eo.pid_hi, eo.pid_lo);
            }
            ordered.push_back(eo);
        }
        std::sort(ordered.begin(), ordered.end(),
                  [](const EmitterOrder& a, const EmitterOrder& b) noexcept {
                      const bool a_pid = (a.pid_hi != 0ULL || a.pid_lo != 0ULL);
                      const bool b_pid = (b.pid_hi != 0ULL || b.pid_lo != 0ULL);
                      if (a_pid != b_pid) return a_pid;
                      if (a_pid) {
                          if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                          if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                      }
                      if (a.name != b.name) return a.name < b.name;
                      return a.idx < b.idx;
                  });

        fnv_mix_u64(h, session_rng_seed_);
        fnv_mix_u64(h, static_cast<uint64_t>(ordered.size()));
        for (const EmitterOrder& eo : ordered) {
            const EmitterRuntime& em = emitters_[eo.idx];
            const bool has_pid = (eo.pid_hi != 0ULL || eo.pid_lo != 0ULL);
            fnv_mix_u8(h, has_pid ? 1u : 0u);
            if (has_pid) {
                fnv_mix_u64(h, eo.pid_hi);
                fnv_mix_u64(h, eo.pid_lo);
            } else {
                mix_str(eo.name);
            }
            fnv_mix_u64(h, em.total_spawned);
            fnv_mix_u64(h, em.sub_emits);
            fnv_mix_u32(h, em.alive_count);
            fnv_mix_u32(h, em.ring_cursor);
            fnv_mix_u32(h, em.tick_index);
            fnv_mix_f32(h, em.spawn_accum);
            fnv_mix_f32(h, em.burst_timer);
            fnv_mix_u8(h, em.initial_burst_done ? 1u : 0u);
            fnv_mix_u32(h, static_cast<uint32_t>(em.pending_bursts.size()));
            for (const PendingBurst& pb : em.pending_bursts) {
                mix_burst(pb);
            }
            for (const GpuParticle& p : em.particles) {
                fnv_mix_u8(h, p.is_alive() ? 1u : 0u);
                if (p.is_alive()) {
                    fnv_mix_f32(h, p.pos_age.x);
                    fnv_mix_f32(h, p.pos_age.y);
                    fnv_mix_f32(h, p.pos_age.z);
                    fnv_mix_f32(h, p.pos_age.w);
                    fnv_mix_f32(h, p.vel_lifetime.x);
                    fnv_mix_f32(h, p.vel_lifetime.y);
                    fnv_mix_f32(h, p.vel_lifetime.z);
                    fnv_mix_f32(h, p.vel_lifetime.w);
                    fnv_mix_f32(h, p.color.x);
                    fnv_mix_f32(h, p.color.y);
                    fnv_mix_f32(h, p.color.z);
                    fnv_mix_f32(h, p.color.w);
                    fnv_mix_f32(h, p.size_rot_ang_flags.x);
                    fnv_mix_f32(h, p.size_rot_ang_flags.y);
                    fnv_mix_f32(h, p.size_rot_ang_flags.z);
                    fnv_mix_f32(h, p.size_rot_ang_flags.w);
                }
            }
            fnv_mix_u32(h, em.ribbon.point_count());
            for (const RibbonPoint& rp : em.ribbon.points()) {
                fnv_mix_f32(h, rp.position.x);
                fnv_mix_f32(h, rp.position.y);
                fnv_mix_f32(h, rp.position.z);
                fnv_mix_f32(h, rp.age);
                fnv_mix_f32(h, rp.max_age);
            }
        }

        fnv_mix_u32(h, static_cast<uint32_t>(pre_sync_entity_bursts_.size()));
        for (const auto& [ent, pb] : pre_sync_entity_bursts_) {
            if (world != nullptr && ent.is_valid() && world->is_alive(ent)) {
                if (const auto* pid = world->get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                    fnv_mix_u64(h, pid->hi);
                    fnv_mix_u64(h, pid->lo);
                } else if (const auto* nc = world->get<ecs::NameComponent>(ent)) {
                    mix_str(nc->view());
                } else {
                    fnv_mix_u64(h, ent.packed());
                }
            } else {
                fnv_mix_u64(h, ent.packed());
            }
            mix_burst(pb);
        }
        fnv_mix_u32(h, static_cast<uint32_t>(pre_sync_name_bursts_.size()));
        for (const auto& [nm, pb] : pre_sync_name_bursts_) {
            mix_str(nm);
            mix_burst(pb);
        }
        if (!vfx_graphs_.empty()) {
            fnv_mix_u32(h, static_cast<uint32_t>(vfx_graphs_.size()));
            for (const VfxGraphBinding& b : vfx_graphs_) {
                if (b.graph) {
                    fnv_mix_u64(h, b.graph->compute_state_hash());
                }
            }
        }
    } catch (...) {
    }
    return h;
}

const EmitterRuntime* ParticleSystemCpu::find_emitter(ecs::Entity entity) const noexcept {
    for (const EmitterRuntime& em : emitters_) {
        if (em.entity == entity) return &em;
    }
    return nullptr;
}

const EmitterRuntime* ParticleSystemCpu::find_emitter_by_name(std::string_view name) const noexcept {
    for (const EmitterRuntime& em : emitters_) {
        if (em.entity_name == name) return &em;
    }
    return nullptr;
}

ParticleSystemSnapshot ParticleSystemCpu::capture_snapshot(const ecs::World& world) const {
    ParticleSystemSnapshot snap{};
    snap.emitters.reserve(emitters_.size());
    for (const EmitterRuntime& em : emitters_) {
        ParticleSystemSnapshot::SavedEmitter se{};
        se.runtime = em;
        if (em.entity.is_valid() && world.is_alive(em.entity)) {
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(em.entity); pid && pid->is_valid()) {
                se.pid_hi = pid->hi;
                se.pid_lo = pid->lo;
            }
        }
        snap.emitters.push_back(std::move(se));
    }
    snap.pre_sync_entity_bursts.reserve(pre_sync_entity_bursts_.size());
    for (const auto& [ent, pb] : pre_sync_entity_bursts_) {
        ParticleSystemSnapshot::SavedEntityBurst sb{};
        sb.entity = ent;
        sb.burst = pb;
        if (ent.is_valid() && world.is_alive(ent)) {
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(ent); pid && pid->is_valid()) {
                sb.pid_hi = pid->hi;
                sb.pid_lo = pid->lo;
            }
        }
        snap.pre_sync_entity_bursts.push_back(std::move(sb));
    }
    snap.pre_sync_name_bursts = pre_sync_name_bursts_;
    snap.vfx_graphs.reserve(vfx_graphs_.size());
    for (const VfxGraphBinding& b : vfx_graphs_) {
        if (!b.graph) continue;
        ParticleSystemSnapshot::SavedVfxGraph sg{};
        sg.entity = b.entity;
        sg.pid_hi = b.pid_hi;
        sg.pid_lo = b.pid_lo;
        sg.entity_name = b.entity_name;
        sg.source_uri = b.source_uri;
        if (b.entity.is_valid() && world.is_alive(b.entity)) {
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(b.entity); pid && pid->is_valid()) {
                sg.pid_hi = pid->hi;
                sg.pid_lo = pid->lo;
            }
            if (const auto* nc = world.get<ecs::NameComponent>(b.entity); nc && !nc->view().empty()) {
                sg.entity_name = std::string(nc->view());
            }
        }
        sg.graph_snapshot = std::make_shared<VfxGraphInstance::Snapshot>(b.graph->capture_snapshot());
        snap.vfx_graphs.push_back(std::move(sg));
    }
    snap.session_rng_seed = session_rng_seed_;
    return snap;
}

void ParticleSystemCpu::restore_snapshot(const ParticleSystemSnapshot& snap, const ecs::World& world) {
    clear();
    session_rng_seed_ = snap.session_rng_seed;

    auto resolve_entity = [&](ecs::Entity orig, uint64_t pid_hi, uint64_t pid_lo, std::string_view name) -> ecs::Entity {
        if (orig.is_valid() && world.is_alive(orig)) {
            if (pid_hi == 0u && pid_lo == 0u) {
                return orig;
            }
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(orig);
                pid && pid->hi == pid_hi && pid->lo == pid_lo) {
                return orig;
            }
        }
        if (pid_hi != 0u || pid_lo != 0u) {
            ecs::Entity found = ecs::Entity::null();
            world.each<ecs::PersistentIdComponent>([&](ecs::Entity e, const ecs::PersistentIdComponent& pid) {
                if (!found.is_valid() && pid.hi == pid_hi && pid.lo == pid_lo) {
                    found = e;
                }
            });
            if (found.is_valid()) {
                return found;
            }
        }
        if (!name.empty()) {
            ecs::Entity found = ecs::Entity::null();
            world.each<ecs::NameComponent>([&](ecs::Entity e, const ecs::NameComponent& nc) {
                if (!found.is_valid() && nc.view() == name) {
                    found = e;
                }
            });
            if (found.is_valid()) {
                return found;
            }
        }
        return orig;
    };

    emitters_.reserve(snap.emitters.size());
    for (const auto& se : snap.emitters) {
        EmitterRuntime em = se.runtime;
        em.pid_hi = se.pid_hi;
        em.pid_lo = se.pid_lo;
        em.entity = resolve_entity(se.runtime.entity, se.pid_hi, se.pid_lo, se.runtime.entity_name);

        // Defensively sanitize particle storage invariants against hostile/corrupt snapshots.
        em.sub_slots = std::min(em.sub_slots, kMaxSubSlotsPerParent);
        const uint64_t expected_slots =
            static_cast<uint64_t>(em.parent_cap) * (1ULL + static_cast<uint64_t>(em.sub_slots));
        if (em.parent_cap > kMaxParticlesPerEmitter ||
            expected_slots != static_cast<uint64_t>(em.particles.size())) {
            const uint32_t stride = 1u + em.sub_slots;
            const uint32_t safe_parents = std::min<uint32_t>(
                static_cast<uint32_t>(em.particles.size() / stride), kMaxParticlesPerEmitter);
            em.parent_cap = safe_parents;
            em.particles.resize(static_cast<size_t>(safe_parents) * stride);
        }
        em.ring_cursor = (em.parent_cap > 0u) ? (em.ring_cursor % em.parent_cap) : 0u;
        em.alive_count = std::min<uint32_t>(em.alive_count, static_cast<uint32_t>(em.particles.size()));

        // Sync descriptor, transform, and canonical identity from ECS without wiping restored particles.
        if (em.entity.is_valid() && world.is_alive(em.entity)) {
            if (const auto* pec = world.get<ecs::ParticleEmitterComponent>(em.entity)) {
                em.desc = ParticleEmitterDesc::from_component(*pec);
            }
            if (const auto* tf = world.get<ecs::TransformComponent>(em.entity)) {
                extract_world_transform(world, em.entity, *tf, em.world_matrix, em.world_pos, em.world_rot);
            }
            if (const auto* pid = world.get<ecs::PersistentIdComponent>(em.entity); pid && pid->is_valid()) {
                em.pid_hi = pid->hi;
                em.pid_lo = pid->lo;
            }
            if (const auto* nc = world.get<ecs::NameComponent>(em.entity); nc && !nc->view().empty()) {
                em.entity_name = std::string(nc->view());
            }
        }
        if (em.pid_hi == 0ULL && em.pid_lo == 0ULL && !em.entity_name.empty()) {
            derive_dynamic_persistent_id(em.entity_name, em.pid_hi, em.pid_lo);
        }
        emitters_.push_back(std::move(em));
    }
    pre_sync_entity_bursts_.reserve(snap.pre_sync_entity_bursts.size());
    for (const auto& sb : snap.pre_sync_entity_bursts) {
        const ecs::Entity resolved = resolve_entity(sb.entity, sb.pid_hi, sb.pid_lo, {});
        pre_sync_entity_bursts_.emplace_back(resolved, sb.burst);
    }
    pre_sync_name_bursts_ = snap.pre_sync_name_bursts;
    vfx_graphs_.reserve(snap.vfx_graphs.size());
    for (const auto& sg : snap.vfx_graphs) {
        if (!sg.graph_snapshot) continue;
        VfxGraphBinding b{};
        b.entity = resolve_entity(sg.entity, sg.pid_hi, sg.pid_lo, sg.entity_name);
        b.pid_hi = sg.pid_hi;
        b.pid_lo = sg.pid_lo;
        b.entity_name = sg.entity_name;
        b.source_uri = sg.source_uri;
        b.graph = std::make_unique<VfxGraphInstance>();
        b.graph->restore_snapshot(*std::static_pointer_cast<const VfxGraphInstance::Snapshot>(sg.graph_snapshot));
        vfx_graphs_.push_back(std::move(b));
    }
}

void ParticleSystemCpu::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    for (EmitterRuntime& em : emitters_) {
        em.world_pos += local_shift;
        em.world_matrix.cols[3].x += local_shift.x;
        em.world_matrix.cols[3].y += local_shift.y;
        em.world_matrix.cols[3].z += local_shift.z;
        if (em.desc.space == ParticleSpace::World) {
            for (GpuParticle& p : em.particles) {
                if (p.vel_lifetime.w > 0.0f && p.pos_age.w < p.vel_lifetime.w) {
                    p.pos_age.x += local_shift.x;
                    p.pos_age.y += local_shift.y;
                    p.pos_age.z += local_shift.z;
                }
            }
        }
        for (PendingBurst& b : em.pending_bursts) {
            if (b.has_override_pos) {
                b.override_pos += local_shift;
            }
        }
        em.ribbon.rebase_origin(local_shift);
    }
    for (auto& [_, b] : pre_sync_entity_bursts_) {
        if (b.has_override_pos) {
            b.override_pos += local_shift;
        }
    }
    for (auto& [_, b] : pre_sync_name_bursts_) {
        if (b.has_override_pos) {
            b.override_pos += local_shift;
        }
    }
    for (VfxGraphBinding& b : vfx_graphs_) {
        if (b.graph) {
            b.graph->rebase_origin(local_shift);
        }
    }
}

} // namespace stratum::particles
