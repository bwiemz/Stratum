#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>

namespace stratum::physics {

namespace {

struct F3 {
    float x, y, z;
};

inline F3 to_f3(Vec3 v) noexcept { return F3{v.x, v.y, v.z}; }
inline Vec3 to_v3(F3 v) noexcept { return Vec3(v.x, v.y, v.z); }
inline F3 f3_add(F3 a, F3 b) noexcept { return F3{a.x + b.x, a.y + b.y, a.z + b.z}; }
inline F3 f3_sub(F3 a, F3 b) noexcept { return F3{a.x - b.x, a.y - b.y, a.z - b.z}; }
inline F3 f3_mul(F3 a, float s) noexcept { return F3{a.x * s, a.y * s, a.z * s}; }
inline float f3_dot(F3 a, F3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline F3 f3_cross(F3 a, F3 b) noexcept {
    return F3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
inline F3 f3_mat3_mul(const F3 cols[3], F3 v) noexcept {
    return F3{
        cols[0].x * v.x + cols[1].x * v.y + cols[2].x * v.z,
        cols[0].y * v.x + cols[1].y * v.y + cols[2].y * v.z,
        cols[0].z * v.x + cols[1].z * v.y + cols[2].z * v.z
    };
}

Vec3 safe_norm(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

void orthonormal_basis(Vec3 n, Vec3& out_t1, Vec3& out_t2) noexcept {
    if (std::abs(n.x) < 0.57735f) {
        out_t1 = safe_norm(cross(n, Vec3::unit_x()), Vec3::unit_y());
    } else {
        out_t1 = safe_norm(cross(n, Vec3::unit_y()), Vec3::unit_z());
    }
    out_t2 = cross(n, out_t1);
}

Quat integrate_orientation(Quat q, Vec3 w, float dt) noexcept {
    const float w_len = length(w);
    const float theta = w_len * dt;
    if (theta > 1e-7f) {
        const Vec3 axis = w / w_len;
        const Quat dq = Quat::from_axis_angle(axis, theta);
        return (dq * q).normalized();
    }
    const Quat dq(w.x * 0.5f * dt, w.y * 0.5f * dt, w.z * 0.5f * dt, 1.0f);
    return (dq * q).normalized();
}

bool ray_sphere(Vec3 origin, Vec3 dir, float max_t, Vec3 center, float radius,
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
        t = 0.0f; // Ray starts inside sphere
    }
    if (t > max_t) {
        return false;
    }
    out_t = t;
    const Vec3 hit_p = origin + dir * t;
    out_normal = safe_norm(hit_p - center, -dir);
    return true;
}

bool ray_box(Vec3 origin, Vec3 dir, float max_t, Vec3 center, Quat rot, Vec3 he,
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
        // Ray origin is inside box: pick nearest face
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

bool ray_capsule(Vec3 origin, Vec3 dir, float max_t, Vec3 center, Quat rot,
                 float radius, float half_height,
                 float& out_t, Vec3& out_normal) noexcept {
    const Quat inv_rot = rot.conjugate();
    const Vec3 lo = inv_rot.rotate(origin - center);
    const Vec3 ld = inv_rot.rotate(dir);

    float best_t = max_t + 1.0f;
    Vec3 best_n_local = Vec3::unit_y();
    bool hit = false;

    // 1. Finite cylinder body: x^2 + z^2 = radius^2, |y| <= half_height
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

    // 2. Top & bottom hemisphere caps
    for (int cap = 0; cap < 2; ++cap) {
        const float cy = (cap == 0) ? -half_height : half_height;
        const Vec3 cap_c(0.0f, cy, 0.0f);
        float ct = 0.0f;
        Vec3 cn;
        if (ray_sphere(lo, ld, std::min(max_t, best_t), cap_c, radius, ct, cn)) {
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

} // namespace

PhysicsWorld::PhysicsWorld() = default;

void PhysicsWorld::FlatManifoldCache::ensure_capacity(size_t min_entries) {
    const size_t min_buckets = std::max<size_t>(256, min_entries * 2 + 16);
    if (occ.size() >= min_buckets) {
        return;
    }
    size_t new_cap = 256;
    while (new_cap < min_buckets) {
        new_cap *= 2;
    }
    occ.assign(new_cap, 0);
    entries.resize(new_cap);
    count = 0;
}

void PhysicsWorld::FlatManifoldCache::reset_fast() noexcept {
    if (!occ.empty()) {
        std::fill(occ.begin(), occ.end(), uint8_t{0});
    }
    count = 0;
}

void PhysicsWorld::FlatManifoldCache::clear_all() noexcept {
    occ.clear();
    entries.clear();
    count = 0;
}

const PhysicsWorld::CachedManifold* PhysicsWorld::FlatManifoldCache::find(uint64_t key) const noexcept {
    if (count == 0 || occ.empty()) {
        return nullptr;
    }
    const size_t mask = occ.size() - 1;
    size_t idx = static_cast<size_t>(hash_key(key)) & mask;
    for (size_t probe = 0; probe < occ.size(); ++probe) {
        if (occ[idx] == 0) {
            return nullptr;
        }
        if (entries[idx].key == key) {
            return &entries[idx].value;
        }
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

void PhysicsWorld::FlatManifoldCache::insert_no_grow(uint64_t key, const CachedManifold& val) noexcept {
    const size_t mask = occ.size() - 1;
    size_t idx = static_cast<size_t>(hash_key(key)) & mask;
    while (occ[idx] != 0) {
        if (entries[idx].key == key || entries[idx].key == UINT64_MAX) {
            entries[idx].key = key;
            entries[idx].value = val;
            return;
        }
        idx = (idx + 1) & mask;
    }
    occ[idx] = 1;
    entries[idx].key = key;
    entries[idx].value = val;
    ++count;
}

void PhysicsWorld::FlatManifoldCache::insert(uint64_t key, const CachedManifold& val) {
    if (static_cast<size_t>(count + 1) * 2 >= occ.size()) {
        detail::PhysicsVector<uint8_t> old_occ = std::move(occ);
        detail::PhysicsVector<Entry> old_entries = std::move(entries);
        const size_t new_cap = std::max<size_t>(256, old_occ.size() * 2);
        occ.assign(new_cap, 0);
        entries.resize(new_cap);
        count = 0;
        for (size_t i = 0; i < old_occ.size(); ++i) {
            if (old_occ[i] == 1 && old_entries[i].key != UINT64_MAX) {
                insert_no_grow(old_entries[i].key, old_entries[i].value);
            }
        }
    }
    insert_no_grow(key, val);
}

void PhysicsWorld::FlatManifoldCache::invalidate_body(uint32_t body_idx) noexcept {
    if (count == 0) {
        return;
    }
    for (size_t i = 0; i < occ.size(); ++i) {
        if (occ[i] == 1 && entries[i].key != UINT64_MAX) {
            const uint32_t a = static_cast<uint32_t>(entries[i].key >> 32);
            const uint32_t b = static_cast<uint32_t>(entries[i].key & 0xFFFFFFFFu);
            if (a == body_idx || b == body_idx) {
                entries[i].key = UINT64_MAX;
            }
        }
    }
}

int32_t PhysicsWorld::resolve_index(uint32_t handle) const noexcept {
    if (handle == UINT32_MAX) {
        return -1;
    }
    const uint32_t idx = handle & kIndexMask;
    const uint32_t gen = handle >> kIndexBits;
    if (idx >= slots_.size()) {
        return -1;
    }
    const BodySlot& slot = slots_[idx];
    if (!slot.alive || slot.generation != gen) {
        return -1;
    }
    return static_cast<int32_t>(idx);
}

void PhysicsWorld::compute_mass_properties(Body& b) noexcept {
    if (b.type != ecs::BodyType::Dynamic || b.collider.type == ecs::ShapeType::Plane || b.mass <= 0.0f) {
        b.inv_mass = 0.0f;
        b.inertia_local = Vec3::zero();
        b.inv_inertia_local = Vec3::zero();
        b.inv_inertia_world = Mat3::zero();
        b.inertia_world = Mat3::zero();
        return;
    }

    const float m = std::max(b.mass, 1e-4f);
    b.inv_mass = 1.0f / m;

    Vec3 I(1.0f, 1.0f, 1.0f);
    switch (b.collider.type) {
    case ecs::ShapeType::Sphere: {
        const float r = std::max(b.collider.radius, 1e-3f);
        const float v = 0.4f * m * r * r;
        I = Vec3(v, v, v);
        break;
    }
    case ecs::ShapeType::Box: {
        const float hx = std::max(b.collider.half_extents.x, 1e-3f);
        const float hy = std::max(b.collider.half_extents.y, 1e-3f);
        const float hz = std::max(b.collider.half_extents.z, 1e-3f);
        const float k = m / 3.0f;
        I = Vec3(k * (hy * hy + hz * hz),
                 k * (hx * hx + hz * hz),
                 k * (hx * hx + hy * hy));
        break;
    }
    case ecs::ShapeType::Capsule: {
        const float r = std::max(b.collider.radius, 1e-3f);
        const float h = std::max(2.0f * b.collider.half_height, 0.0f);
        const float vol_cyl = kPi * r * r * h;
        const float vol_sph = (4.0f / 3.0f) * kPi * r * r * r;
        const float vol_tot = std::max(vol_cyl + vol_sph, 1e-6f);
        const float m_cyl = m * (vol_cyl / vol_tot);
        const float m_sph = m * (vol_sph / vol_tot);

        const float iy = 0.5f * m_cyl * r * r + 0.4f * m_sph * r * r;
        const float hh = b.collider.half_height;
        const float ix_cyl = m_cyl * ((r * r) * 0.25f + (h * h) / 12.0f);
        const float ix_sph = m_sph * (0.4f * r * r + hh * hh + 0.75f * r * hh);
        const float ix = ix_cyl + ix_sph;
        I = Vec3(ix, iy, ix);
        break;
    }
    default:
        break;
    }

    b.inertia_local = I;
    b.inv_inertia_local = Vec3(
        I.x > 1e-8f ? 1.0f / I.x : 0.0f,
        I.y > 1e-8f ? 1.0f / I.y : 0.0f,
        I.z > 1e-8f ? 1.0f / I.z : 0.0f
    );
    update_world_inertia(b);
}

void PhysicsWorld::update_world_inertia(Body& b) noexcept {
    if (b.type != ecs::BodyType::Dynamic || b.inv_mass == 0.0f) {
        b.inv_inertia_world = Mat3::zero();
        b.inertia_world = Mat3::zero();
        return;
    }

    if (b.collider.type == ecs::ShapeType::Sphere) {
        b.inv_inertia_world = Mat3{{
            Vec3(b.inv_inertia_local.x, 0.0f, 0.0f),
            Vec3(0.0f, b.inv_inertia_local.y, 0.0f),
            Vec3(0.0f, 0.0f, b.inv_inertia_local.z)
        }};
        b.inertia_world = Mat3{{
            Vec3(b.inertia_local.x, 0.0f, 0.0f),
            Vec3(0.0f, b.inertia_local.y, 0.0f),
            Vec3(0.0f, 0.0f, b.inertia_local.z)
        }};
        return;
    }

    // R * diag(d) * R^T
    const Mat4 r = b.rotation.to_mat4();
    const Vec3 c0 = r.cols[0].xyz();
    const Vec3 c1 = r.cols[1].xyz();
    const Vec3 c2 = r.cols[2].xyz();

    // Row i of R is (c0[i], c1[i], c2[i])
    auto build_sym = [&](Vec3 d) -> Mat3 {
        Mat3 out;
        for (int col = 0; col < 3; ++col) {
            const float x = c0[col] * d.x;
            const float y = c1[col] * d.y;
            const float z = c2[col] * d.z;
            out.cols[col] = Vec3(
                c0.x * x + c1.x * y + c2.x * z,
                c0.y * x + c1.y * y + c2.y * z,
                c0.z * x + c1.z * y + c2.z * z
            );
        }
        return out;
    };

    b.inv_inertia_world = build_sym(b.inv_inertia_local);
    b.inertia_world = build_sym(b.inertia_local);
}

uint32_t PhysicsWorld::create_body(const BodyDesc& desc) {
    uint32_t idx = 0;
    if (!free_indices_.empty()) {
        idx = free_indices_.back();
        free_indices_.pop_back();
    } else {
        idx = static_cast<uint32_t>(slots_.size());
        slots_.push_back(BodySlot{});
    }

    BodySlot& slot = slots_[idx];
    slot.alive = true;
    if (slot.generation == 0 || slot.generation > kMaxGeneration) {
        slot.generation = 1;
    }

    Body& b = slot.body;
    b = Body{};
    b.type = desc.type;
    b.collider = desc.collider;
    b.position = desc.position;
    b.rotation = desc.rotation.normalized();
    b.linear_velocity = (desc.type == ecs::BodyType::Static) ? Vec3::zero() : desc.linear_velocity;
    b.angular_velocity = (desc.type == ecs::BodyType::Static) ? Vec3::zero() : desc.angular_velocity;
    b.mass = desc.mass;
    b.restitution = std::clamp(desc.restitution, 0.0f, 1.0f);
    b.friction = std::max(desc.friction, 0.0f);
    b.linear_damping = std::max(desc.linear_damping, 0.0f);
    b.angular_damping = std::max(desc.angular_damping, 0.0f);
    b.entity = desc.entity;
    b.sleeping = (desc.type == ecs::BodyType::Static);
    b.sleep_timer = 0.0f;

    compute_mass_properties(b);

    if (b.collider.type == ecs::ShapeType::Plane) {
        b.bvh_node = -1;
        b.tight_aabb = AABB::empty();
        plane_indices_.push_back(idx);
    } else {
        b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
        b.bvh_node = bvh_.insert(idx, b.tight_aabb);
    }

    ++stats_.body_count;
    if (b.type == ecs::BodyType::Dynamic) {
        ++stats_.awake_count;
    }
    return pack_handle(idx, slot.generation);
}

void PhysicsWorld::destroy_body(uint32_t handle) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    BodySlot& slot = slots_[idx];
    const Body old = slot.body;

    if (old.collider.type == ecs::ShapeType::Plane) {
        for (size_t i = 0; i < plane_indices_.size(); ++i) {
            if (plane_indices_[i] == idx) {
                plane_indices_[i] = plane_indices_.back();
                plane_indices_.pop_back();
                break;
            }
        }
        wake_bodies_near_plane(old.collider, old.position, old.rotation);
    } else {
        if (old.bvh_node >= 0) {
            bvh_.remove(old.bvh_node);
        }
        AABB wake_box = old.tight_aabb;
        wake_box.expand(0.15f);
        wake_bodies_in_aabb(wake_box);
    }

    // Purge cached manifolds referencing idx
    cache_prev_.invalidate_body(idx);

    slot.alive = false;
    slot.body = Body{};
    slot.generation = (slot.generation >= kMaxGeneration) ? 1u : (slot.generation + 1u);
    free_indices_.push_back(idx);
    if (stats_.body_count > 0) {
        --stats_.body_count;
    }
    if (old.type == ecs::BodyType::Dynamic) {
        if (old.sleeping) {
            if (stats_.sleeping_count > 0) --stats_.sleeping_count;
        } else {
            if (stats_.awake_count > 0) --stats_.awake_count;
        }
    }
}

bool PhysicsWorld::is_valid_body(uint32_t handle) const noexcept {
    return resolve_index(handle) >= 0;
}

void PhysicsWorld::wake_index(uint32_t idx) {
    if (idx >= slots_.size() || !slots_[idx].alive) {
        return;
    }
    Body& root_b = slots_[idx].body;
    if (root_b.type != ecs::BodyType::Dynamic) {
        return;
    }
    if (!root_b.sleeping) {
        root_b.sleep_timer = 0.0f;
        return;
    }

    wake_queue_.clear();
    wake_visited_.assign(slots_.size(), 0);
    wake_queue_.push_back(idx);
    wake_visited_[idx] = 1;

    size_t head = 0;
    while (head < wake_queue_.size()) {
        const uint32_t cur = wake_queue_[head++];
        Body& cb = slots_[cur].body;
        if (cb.type != ecs::BodyType::Dynamic) {
            continue;
        }
        cb.sleeping = false;
        cb.sleep_timer = 0.0f;

        if (cb.collider.type != ecs::ShapeType::Plane) {
            AABB q = cb.tight_aabb;
            q.expand(0.06f);
            query_scratch_.clear();
            bvh_.query_aabb(q, [&](uint32_t neighbor) {
                if (neighbor < slots_.size() && !wake_visited_[neighbor] &&
                    slots_[neighbor].alive && slots_[neighbor].body.type == ecs::BodyType::Dynamic &&
                    slots_[neighbor].body.sleeping) {
                    wake_visited_[neighbor] = 1;
                    wake_queue_.push_back(neighbor);
                }
                return true;
            });
        }
    }
}

void PhysicsWorld::wake_bodies_in_aabb(const AABB& aabb) {
    query_scratch_.clear();
    bvh_.query_aabb(aabb, [&](uint32_t uid) {
        if (uid < slots_.size() && slots_[uid].alive &&
            slots_[uid].body.type == ecs::BodyType::Dynamic &&
            slots_[uid].body.sleeping) {
            query_scratch_.push_back(uid);
        }
        return true;
    });
    for (uint32_t uid : query_scratch_) {
        wake_index(uid);
    }
}

void PhysicsWorld::wake_bodies_near_plane(const ColliderShape& plane, Vec3 pos, Quat rot) {
    Vec3 pn;
    float pd = 0.0f;
    compute_world_plane(plane, pos, rot, pn, pd);

    for (uint32_t i = 0; i < static_cast<uint32_t>(slots_.size()); ++i) {
        if (!slots_[i].alive) continue;
        const Body& b = slots_[i].body;
        if (b.type != ecs::BodyType::Dynamic || !b.sleeping) continue;
        // Check if body's AABB is near or below the plane
        const Vec3 c = b.tight_aabb.center();
        const Vec3 e = b.tight_aabb.extents();
        const float r = dot(abs(pn), e) + 0.15f;
        const float dist = dot(pn, c) - pd;
        if (dist <= r) {
            wake_index(i);
        }
    }
}

void PhysicsWorld::set_body_transform(uint32_t handle, Vec3 position, Quat rotation) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    const Vec3 disp = position - b.position;
    const Quat norm_rot = rotation.normalized();

    if (b.collider.type == ecs::ShapeType::Plane) {
        wake_bodies_near_plane(b.collider, b.position, b.rotation);
        b.position = position;
        b.rotation = norm_rot;
        wake_bodies_near_plane(b.collider, b.position, b.rotation);
        return;
    }

    const AABB old_aabb = b.tight_aabb;
    b.position = position;
    b.rotation = norm_rot;
    b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
    update_world_inertia(b);

    if (b.bvh_node >= 0) {
        bvh_.update(b.bvh_node, b.tight_aabb, disp);
    }

    if (b.type == ecs::BodyType::Dynamic) {
        wake_index(idx);
    } else {
        AABB wake_box = old_aabb;
        wake_box.merge(b.tight_aabb);
        wake_box.expand(0.15f);
        wake_bodies_in_aabb(wake_box);
    }
}

void PhysicsWorld::apply_force(uint32_t handle, Vec3 force) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    if (b.type != ecs::BodyType::Dynamic) return;
    if (in_fixed_step_) {
        b.step_force += force;
    } else {
        b.frame_force += force;
        if (!b.has_frame_force) {
            b.has_frame_force = true;
            frame_force_indices_.push_back(idx);
        }
    }
    if (length_sq(force) > 0.0f) {
        wake_index(idx);
    }
}

void PhysicsWorld::apply_torque(uint32_t handle, Vec3 torque) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    if (b.type != ecs::BodyType::Dynamic) return;
    if (in_fixed_step_) {
        b.step_torque += torque;
    } else {
        b.frame_torque += torque;
        if (!b.has_frame_force) {
            b.has_frame_force = true;
            frame_force_indices_.push_back(idx);
        }
    }
    if (length_sq(torque) > 0.0f) {
        wake_index(idx);
    }
}

void PhysicsWorld::clear_forces(uint32_t handle) noexcept {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    Body& b = slots_[static_cast<uint32_t>(idx_i)].body;
    b.frame_force = Vec3::zero();
    b.frame_torque = Vec3::zero();
    b.step_force = Vec3::zero();
    b.step_torque = Vec3::zero();
}

void PhysicsWorld::apply_impulse(uint32_t handle, Vec3 impulse) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    Body& b = slots_[static_cast<uint32_t>(idx_i)].body;
    if (b.type != ecs::BodyType::Dynamic) return;
    b.linear_velocity += impulse * b.inv_mass;
    if (length_sq(impulse) > 0.0f) {
        wake_index(static_cast<uint32_t>(idx_i));
    }
}

void PhysicsWorld::apply_impulse_at_point(uint32_t handle, Vec3 impulse, Vec3 world_point) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    Body& b = slots_[static_cast<uint32_t>(idx_i)].body;
    if (b.type != ecs::BodyType::Dynamic) return;
    b.linear_velocity += impulse * b.inv_mass;
    b.angular_velocity += b.inv_inertia_world * cross(world_point - b.position, impulse);
    if (length_sq(impulse) > 0.0f) {
        wake_index(static_cast<uint32_t>(idx_i));
    }
}

void PhysicsWorld::set_linear_velocity(uint32_t handle, Vec3 vel) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    Body& b = slots_[static_cast<uint32_t>(idx_i)].body;
    if (b.type == ecs::BodyType::Static) return;
    b.linear_velocity = vel;
    if (b.type == ecs::BodyType::Dynamic && length_sq(vel) > 0.0f) {
        wake_index(static_cast<uint32_t>(idx_i));
    }
}

void PhysicsWorld::set_angular_velocity(uint32_t handle, Vec3 vel) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    Body& b = slots_[static_cast<uint32_t>(idx_i)].body;
    if (b.type == ecs::BodyType::Static) return;
    b.angular_velocity = vel;
    if (b.type == ecs::BodyType::Dynamic && length_sq(vel) > 0.0f) {
        wake_index(static_cast<uint32_t>(idx_i));
    }
}

void PhysicsWorld::wake_body(uint32_t handle) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    wake_index(static_cast<uint32_t>(idx_i));
}

Vec3 PhysicsWorld::body_position(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.position : Vec3::zero();
}

Quat PhysicsWorld::body_rotation(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.rotation : Quat::identity();
}

Vec3 PhysicsWorld::body_linear_velocity(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.linear_velocity : Vec3::zero();
}

Vec3 PhysicsWorld::body_angular_velocity(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.angular_velocity : Vec3::zero();
}

bool PhysicsWorld::is_sleeping(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.sleeping : false;
}

RaycastHit PhysicsWorld::raycast(Vec3 origin, Vec3 dir, float max_dist) const {
    RaycastHit best;
    const float dir_len_sq = length_sq(dir);
    if (dir_len_sq <= 1e-16f || max_dist <= 0.0f) {
        return best;
    }
    const Vec3 unit_dir = dir * (1.0f / std::sqrt(dir_len_sq));
    float best_t = max_dist;

    // 1. Test finite colliders via DynamicBvh
    bvh_.raycast(origin, unit_dir, max_dist, [&](uint32_t idx, float cur_max_t) -> float {
        if (idx >= slots_.size() || !slots_[idx].alive) {
            return cur_max_t;
        }
        const BodySlot& slot = slots_[idx];
        const Body& b = slot.body;
        float t = 0.0f;
        Vec3 n;
        bool hit = false;

        switch (b.collider.type) {
        case ecs::ShapeType::Sphere:
            hit = ray_sphere(origin, unit_dir, cur_max_t, b.position, b.collider.radius, t, n);
            break;
        case ecs::ShapeType::Box:
            hit = ray_box(origin, unit_dir, cur_max_t, b.position, b.rotation, b.collider.half_extents, t, n);
            break;
        case ecs::ShapeType::Capsule:
            hit = ray_capsule(origin, unit_dir, cur_max_t, b.position, b.rotation,
                              b.collider.radius, b.collider.half_height, t, n);
            break;
        default:
            break;
        }

        if (hit && t < best_t) {
            best_t = t;
            best.hit = true;
            best.body_handle = pack_handle(idx, slot.generation);
            best.entity = b.entity;
            best.distance = t;
            best.point = origin + unit_dir * t;
            best.normal = n;
            return t;
        }
        return cur_max_t;
    });

    // 2. Test infinite planes outside DynamicBvh
    for (uint32_t idx : plane_indices_) {
        if (idx >= slots_.size() || !slots_[idx].alive) {
            continue;
        }
        const BodySlot& slot = slots_[idx];
        const Body& b = slot.body;
        Vec3 pn;
        float pd = 0.0f;
        compute_world_plane(b.collider, b.position, b.rotation, pn, pd);

        const float denom = dot(pn, unit_dir);
        if (std::abs(denom) <= 1e-6f) {
            continue;
        }
        const float t = (pd - dot(pn, origin)) / denom;
        if (t >= 0.0f && t < best_t) {
            best_t = t;
            best.hit = true;
            best.body_handle = pack_handle(idx, slot.generation);
            best.entity = b.entity;
            best.distance = t;
            best.point = origin + unit_dir * t;
            best.normal = (denom < 0.0f) ? pn : -pn;
        }
    }

    return best;
}

PhysicsWorld::StepFrameScope::StepFrameScope(PhysicsWorld* w, float dt) noexcept
    : world(w) {
    start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count();
    if (!std::isfinite(dt) || dt <= 0.0f) {
        active = false;
        return;
    }
    const double max_dt = kFixedTimestepSec * static_cast<double>(kMaxSubsteps);
    world->accumulator_ += std::min(static_cast<double>(dt), max_dt);
    active = true;
}

PhysicsWorld::StepFrameScope::~StepFrameScope() noexcept {
    if (!world) {
        return;
    }
    if (active && substeps == kMaxSubsteps && world->accumulator_ >= kFixedTimestepSec) {
        world->accumulator_ = 0.0;
    }
    world->clear_frame_forces();
    world->stats_.last_substeps = substeps;
    if (active) {
        const int64_t end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
        world->stats_.step_ms = static_cast<float>(end_ns - start_ns) * 1e-6f;
    } else {
        world->stats_.step_ms = 0.0f;
    }
}

bool PhysicsWorld::try_begin_substep(uint32_t substeps_so_far) noexcept {
    if (substeps_so_far >= kMaxSubsteps || accumulator_ + kAccumulatorEpsilon < kFixedTimestepSec) {
        return false;
    }
    accumulator_ -= kFixedTimestepSec;
    return true;
}

void PhysicsWorld::clear_frame_forces() noexcept {
    for (uint32_t idx : frame_force_indices_) {
        if (idx < slots_.size() && slots_[idx].alive) {
            Body& b = slots_[idx].body;
            b.frame_force = Vec3::zero();
            b.frame_torque = Vec3::zero();
            b.has_frame_force = false;
        }
    }
    frame_force_indices_.clear();
}

void PhysicsWorld::clear_step_forces() noexcept {
    for (BodySlot& slot : slots_) {
        if (slot.alive) {
            slot.body.step_force = Vec3::zero();
            slot.body.step_torque = Vec3::zero();
        }
    }
}

float PhysicsWorld::interpolation_alpha() const noexcept {
    return static_cast<float>(std::clamp(accumulator_ / kFixedTimestepSec, 0.0, 1.0));
}

uint32_t PhysicsWorld::step(float dt) {
    return step(dt, [](float) noexcept {}, [](float) noexcept {});
}

void PhysicsWorld::step_fixed(float dt) {
    step_fixed_keep_frame_forces(dt);
    clear_frame_forces();
}

void PhysicsWorld::step_fixed_keep_frame_forces(float dt) {
    if (!std::isfinite(dt) || dt <= 0.0f) {
        clear_step_forces();
        stats_.last_substeps = 0;
        stats_.step_ms = 0.0f;
        return;
    }
    const auto t_start = std::chrono::steady_clock::now();
    step_substep(dt);
    const auto t_end = std::chrono::steady_clock::now();
    stats_.last_substeps = 1;
    stats_.step_ms = std::chrono::duration<float, std::milli>(t_end - t_start).count();
}

void PhysicsWorld::clear_pending_frame_forces() noexcept {
    clear_frame_forces();
}

void PhysicsWorld::step_substep(float dt) {
    const uint32_t slot_count = static_cast<uint32_t>(slots_.size());
    awake_dynamic_indices_.clear();
    active_manifolds_.clear();
    active_points_.clear();
    solver_vels_.resize(slot_count);
    solver_pseudos_.resize(slot_count);

    uint32_t total_alive = 0;
    uint32_t sleeping_cnt = 0;

    // 1. Collect awake dynamic bodies, move kinematic bodies, integrate forces/gravity
    for (uint32_t i = 0; i < slot_count; ++i) {
        if (!slots_[i].alive) {
            continue;
        }
        ++total_alive;
        Body& b = slots_[i].body;

        if (b.type == ecs::BodyType::Static) {
            solver_vels_[i] = SolverVel{};
            solver_pseudos_[i] = SolverPseudo{};
            continue;
        }

        if (b.type == ecs::BodyType::Kinematic) {
            const bool moving = length_sq(b.linear_velocity) > 1e-10f ||
                                length_sq(b.angular_velocity) > 1e-10f;
            if (moving) {
                const AABB old_aabb = b.tight_aabb;
                const Vec3 disp = b.linear_velocity * dt;
                b.position += disp;
                b.rotation = integrate_orientation(b.rotation, b.angular_velocity, dt);
                if (b.collider.type == ecs::ShapeType::Plane) {
                    wake_bodies_near_plane(b.collider, b.position, b.rotation);
                } else {
                    b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
                    if (b.bvh_node >= 0) {
                        bvh_.update(b.bvh_node, b.tight_aabb, disp);
                    }
                    AABB wake_box = old_aabb;
                    wake_box.merge(b.tight_aabb);
                    wake_box.expand(0.15f);
                    wake_bodies_in_aabb(wake_box);
                }
            }
            solver_vels_[i] = SolverVel{b.linear_velocity, b.angular_velocity};
            solver_pseudos_[i] = SolverPseudo{};
            continue;
        }

        // Dynamic body
        if (b.sleeping) {
            b.step_force = Vec3::zero();
            b.step_torque = Vec3::zero();
            solver_vels_[i] = SolverVel{};
            solver_pseudos_[i] = SolverPseudo{};
            ++sleeping_cnt;
            continue;
        }

        update_world_inertia(b);

        // Semi-implicit Euler velocity update: v += (g + F/m)*dt, w += I^-1(tau - w x (Iw))*dt
        const Vec3 total_force = b.frame_force + b.step_force;
        const Vec3 total_torque = b.frame_torque + b.step_torque;
        b.linear_velocity += (gravity_ + total_force * b.inv_mass) * dt;
        const Vec3 gyro = cross(b.angular_velocity, b.inertia_world * b.angular_velocity);
        const Vec3 dw = b.inv_inertia_world * (total_torque - gyro) * dt;
        if (length_sq(total_torque) <= 1e-12f) {
            const Vec3 next_w = b.angular_velocity + dw;
            const float w2 = length_sq(b.angular_velocity);
            if (length_sq(next_w) <= w2 * 1.05f + 1e-6f) {
                b.angular_velocity = next_w;
            }
        } else {
            b.angular_velocity += dw;
        }

        b.linear_velocity *= std::clamp(1.0f - b.linear_damping * dt, 0.0f, 1.0f);
        b.angular_velocity *= std::clamp(1.0f - b.angular_damping * dt, 0.0f, 1.0f);
        b.step_force = Vec3::zero();
        b.step_torque = Vec3::zero();

        solver_vels_[i] = SolverVel{b.linear_velocity, b.angular_velocity};
        solver_pseudos_[i] = SolverPseudo{};
        awake_dynamic_indices_.push_back(i);
    }

    // 2. Broadphase + Narrowphase
    processed_awake_.assign(slot_count, 0);

    // Precompute world plane normals/offsets once per substep
    plane_infos_.clear();
    for (uint32_t p_idx : plane_indices_) {
        if (p_idx < slot_count && slots_[p_idx].alive) {
            const Body& pb = slots_[p_idx].body;
            PlaneInfo info{};
            info.idx = p_idx;
            compute_world_plane(pb.collider, pb.position, pb.rotation, info.normal, info.d);
            plane_infos_.push_back(info);
        }
    }

    auto process_pair = [&](uint32_t a_idx, uint32_t b_idx) {
        if (a_idx == b_idx) {
            return;
        }
        uint32_t ia = a_idx;
        uint32_t ib = b_idx;
        if (ia > ib) {
            std::swap(ia, ib);
        }

        Body& ba = slots_[ia].body;
        Body& bb = slots_[ib].body;
        if (ba.type != ecs::BodyType::Dynamic && bb.type != ecs::BodyType::Dynamic) {
            return;
        }
        if (ba.sleeping && bb.sleeping) {
            return;
        }

        // Fast tight-AABB early-out for bounded shapes (avoids narrowphase on fat-AABB slack)
        if (ba.collider.type != ecs::ShapeType::Plane && bb.collider.type != ecs::ShapeType::Plane) {
            if (!ba.tight_aabb.intersects(bb.tight_aabb)) {
                return;
            }
        }

        ContactManifold cm{};
        if (!compute_contact_manifold(ba.collider, ba.position, ba.rotation,
                                      bb.collider, bb.position, bb.rotation, cm)) {
            return;
        }

        // Wake sleeping dynamic partner on contact with awake body or moving kinematic
        if (ba.type == ecs::BodyType::Dynamic && ba.sleeping) {
            const bool wake_partner = (bb.type == ecs::BodyType::Dynamic && !bb.sleeping) ||
                                      (bb.type == ecs::BodyType::Kinematic &&
                                       (length_sq(bb.linear_velocity) > 1e-10f ||
                                        length_sq(bb.angular_velocity) > 1e-10f));
            if (wake_partner) {
                wake_index(ia);
                awake_dynamic_indices_.push_back(ia);
                update_world_inertia(ba);
                if (sleeping_cnt > 0) --sleeping_cnt;
            }
        }
        if (bb.type == ecs::BodyType::Dynamic && bb.sleeping) {
            const bool wake_partner = (ba.type == ecs::BodyType::Dynamic && !ba.sleeping) ||
                                      (ba.type == ecs::BodyType::Kinematic &&
                                       (length_sq(ba.linear_velocity) > 1e-10f ||
                                        length_sq(ba.angular_velocity) > 1e-10f));
            if (wake_partner) {
                wake_index(ib);
                awake_dynamic_indices_.push_back(ib);
                update_world_inertia(bb);
                if (sleeping_cnt > 0) --sleeping_cnt;
            }
        }

        SolverManifold sm{};
        sm.idx_a = ia;
        sm.idx_b = ib;
        sm.point_offset = static_cast<uint32_t>(active_points_.size());
        sm.point_count = cm.point_count;
        sm.inv_mass_a = ba.inv_mass;
        sm.inv_mass_b = bb.inv_mass;
        sm.friction = std::sqrt(std::max(ba.friction, 0.0f) * std::max(bb.friction, 0.0f));
        sm.normal = safe_norm(cm.normal);
        orthonormal_basis(sm.normal, sm.t1, sm.t2);

        const float restitution = std::max(ba.restitution, bb.restitution);
        const CachedManifold* cached = cache_prev_.find(pair_key(ia, ib));
        if (cached && dot(cached->normal, sm.normal) <= 0.85f) {
            cached = nullptr;
        }

        constexpr float kSlop = 0.002f;
        const float sum_inv_m = ba.inv_mass + bb.inv_mass;
        const SolverVel& sva = solver_vels_[ia];
        const SolverVel& svb = solver_vels_[ib];
        const F3 n_f = to_f3(sm.normal);
        const F3 t1_f = to_f3(sm.t1);
        const F3 t2_f = to_f3(sm.t2);
        const F3 pos_a = to_f3(ba.position);
        const F3 pos_b = to_f3(bb.position);
        const F3 va_f = to_f3(sva.v);
        const F3 wa_f = to_f3(sva.w);
        const F3 vb_f = to_f3(svb.v);
        const F3 wb_f = to_f3(svb.w);
        const F3 inv_ia[3]{to_f3(ba.inv_inertia_world.cols[0]), to_f3(ba.inv_inertia_world.cols[1]), to_f3(ba.inv_inertia_world.cols[2])};
        const F3 inv_ib[3]{to_f3(bb.inv_inertia_world.cols[0]), to_f3(bb.inv_inertia_world.cols[1]), to_f3(bb.inv_inertia_world.cols[2])};

        for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
            const ContactPoint& cp = cm.points[pi];
            SolverPoint sp{};
            const F3 ra = f3_sub(to_f3(cp.point_a), pos_a);
            const F3 rb = f3_sub(to_f3(cp.point_b), pos_b);
            sp.r_a = to_v3(ra);
            sp.r_b = to_v3(rb);
            sp.penetration = cp.penetration;
            if (cp.penetration > kSlop) {
                sm.needs_pos_solve = true;
            }
            sp.feature_id = cp.feature_id;

            const F3 rxa_n = f3_cross(ra, n_f);
            const F3 rxb_n = f3_cross(rb, n_f);
            const F3 ian = f3_mat3_mul(inv_ia, rxa_n);
            const F3 ibn = f3_mat3_mul(inv_ib, rxb_n);
            sp.i_a_n = to_v3(ian);
            sp.i_b_n = to_v3(ibn);
            const float kn = sum_inv_m + f3_dot(rxa_n, ian) + f3_dot(rxb_n, ibn);
            sp.eff_mass_n = (kn > 1e-9f) ? (1.0f / kn) : 0.0f;

            const F3 rxa_t1 = f3_cross(ra, t1_f);
            const F3 rxb_t1 = f3_cross(rb, t1_f);
            const F3 iat1 = f3_mat3_mul(inv_ia, rxa_t1);
            const F3 ibt1 = f3_mat3_mul(inv_ib, rxb_t1);
            sp.i_a_t1 = to_v3(iat1);
            sp.i_b_t1 = to_v3(ibt1);
            const float kt1 = sum_inv_m + f3_dot(rxa_t1, iat1) + f3_dot(rxb_t1, ibt1);
            sp.eff_mass_t1 = (kt1 > 1e-9f) ? (1.0f / kt1) : 0.0f;

            const F3 rxa_t2 = f3_cross(ra, t2_f);
            const F3 rxb_t2 = f3_cross(rb, t2_f);
            const F3 iat2 = f3_mat3_mul(inv_ia, rxa_t2);
            const F3 ibt2 = f3_mat3_mul(inv_ib, rxb_t2);
            sp.i_a_t2 = to_v3(iat2);
            sp.i_b_t2 = to_v3(ibt2);
            const float kt2 = sum_inv_m + f3_dot(rxa_t2, iat2) + f3_dot(rxb_t2, ibt2);
            sp.eff_mass_t2 = (kt2 > 1e-9f) ? (1.0f / kt2) : 0.0f;

            const F3 v_rel = f3_sub(f3_add(vb_f, f3_cross(wb_f, rb)), f3_add(va_f, f3_cross(wa_f, ra)));
            const float vn = f3_dot(v_rel, n_f);
            sp.restitution_bias = (vn < -1.0f) ? (-restitution * vn) : 0.0f;

            if (cached) {
                int best_ci = -1;
                float best_d2 = 0.04f * 0.04f;
                const F3 cp_pos = to_f3(cp.position);
                for (uint32_t ci = 0; ci < cached->point_count; ++ci) {
                    if (cached->points[ci].feature_id == sp.feature_id &&
                        (sp.feature_id != 0 || (sm.point_count == 1 && cached->point_count == 1))) {
                        best_ci = static_cast<int>(ci);
                        break;
                    }
                    const F3 diff = f3_sub(to_f3(cached->points[ci].position), cp_pos);
                    const float d2 = f3_dot(diff, diff);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_ci = static_cast<int>(ci);
                    }
                }
                if (best_ci >= 0) {
                    const auto& old_p = cached->points[best_ci];
                    sp.normal_impulse = old_p.normal_impulse;
                    const F3 old_t_vec = f3_add(f3_mul(to_f3(cached->t1), old_p.tangent_impulse[0]),
                                                f3_mul(to_f3(cached->t2), old_p.tangent_impulse[1]));
                    sp.tangent_impulse[0] = f3_dot(old_t_vec, t1_f);
                    sp.tangent_impulse[1] = f3_dot(old_t_vec, t2_f);
                }
            }

            active_points_.push_back(sp);
        }

        active_manifolds_.push_back(sm);
    };

    // Iterate over awake dynamic bodies (note awake_dynamic_indices_ may grow if sleeping bodies wake)
    for (size_t ai = 0; ai < awake_dynamic_indices_.size(); ++ai) {
        const uint32_t idx = awake_dynamic_indices_[ai];
        if (processed_awake_[idx]) {
            continue;
        }
        processed_awake_[idx] = 1;
        const Body& b = slots_[idx].body;
        const AABB query_box = b.tight_aabb;

        bvh_.query_aabb(query_box, [&](uint32_t other) {
            if (other != idx && other < slot_count && slots_[other].alive && !processed_awake_[other]) {
                process_pair(idx, other);
            }
            return true;
        });

        // Test against all static/kinematic planes outside DynamicBvh with fast AABB-plane early-out
        const Vec3 box_c = query_box.center();
        const Vec3 box_e = query_box.extents();
        for (const PlaneInfo& pi : plane_infos_) {
            const float r = dot(abs(pi.normal), box_e);
            if (dot(pi.normal, box_c) - pi.d <= r) {
                process_pair(idx, pi.idx);
            }
        }
    }

    SolverVel* const vels = solver_vels_.data();
    SolverPseudo* const pseudos = solver_pseudos_.data();
    SolverPoint* const pts = active_points_.data();

    // 3. Warm-start impulses
    for (const SolverManifold& sm : active_manifolds_) {
        SolverVel& va_s = vels[sm.idx_a];
        SolverVel& vb_s = vels[sm.idx_b];
        const F3 n = to_f3(sm.normal);
        const F3 t1 = to_f3(sm.t1);
        const F3 t2 = to_f3(sm.t2);
        F3 va = to_f3(va_s.v), wa = to_f3(va_s.w);
        F3 vb = to_f3(vb_s.v), wb = to_f3(vb_s.w);
        for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
            const SolverPoint& sp = pts[sm.point_offset + pi];
            const F3 imp = f3_add(f3_mul(n, sp.normal_impulse),
                                  f3_add(f3_mul(t1, sp.tangent_impulse[0]), f3_mul(t2, sp.tangent_impulse[1])));
            va = f3_sub(va, f3_mul(imp, sm.inv_mass_a));
            wa = f3_sub(wa, f3_add(f3_mul(to_f3(sp.i_a_n), sp.normal_impulse),
                                   f3_add(f3_mul(to_f3(sp.i_a_t1), sp.tangent_impulse[0]),
                                          f3_mul(to_f3(sp.i_a_t2), sp.tangent_impulse[1]))));
            vb = f3_add(vb, f3_mul(imp, sm.inv_mass_b));
            wb = f3_add(wb, f3_add(f3_mul(to_f3(sp.i_b_n), sp.normal_impulse),
                                   f3_add(f3_mul(to_f3(sp.i_b_t1), sp.tangent_impulse[0]),
                                          f3_mul(to_f3(sp.i_b_t2), sp.tangent_impulse[1]))));
        }
        va_s.v = to_v3(va); va_s.w = to_v3(wa);
        vb_s.v = to_v3(vb); vb_s.w = to_v3(wb);
    }

    // 4. Sequential Impulse velocity solver (8 iterations)
    for (uint32_t iter = 0; iter < kVelocityIterations; ++iter) {
        for (const SolverManifold& sm : active_manifolds_) {
            SolverVel& va_s = vels[sm.idx_a];
            SolverVel& vb_s = vels[sm.idx_b];
            const float inv_ma = sm.inv_mass_a;
            const float inv_mb = sm.inv_mass_b;
            const float mu = sm.friction;
            const F3 n = to_f3(sm.normal);
            const F3 t1 = to_f3(sm.t1);
            const F3 t2 = to_f3(sm.t2);

            F3 va = to_f3(va_s.v);
            F3 wa = to_f3(va_s.w);
            F3 vb = to_f3(vb_s.v);
            F3 wb = to_f3(vb_s.w);
            SolverPoint* const mpts = pts + sm.point_offset;
            const uint32_t pc = sm.point_count;

            for (uint32_t pi = 0; pi < pc; ++pi) {
                SolverPoint& sp = mpts[pi];
                const F3 ra = to_f3(sp.r_a);
                const F3 rb = to_f3(sp.r_b);

                // Normal impulse
                {
                    const F3 v_rel = f3_sub(f3_add(vb, f3_cross(wb, rb)), f3_add(va, f3_cross(wa, ra)));
                    const float vn = f3_dot(v_rel, n);
                    const float lambda_n = sp.eff_mass_n * (-(vn - sp.restitution_bias));
                    const float old_jn = sp.normal_impulse;
                    const float new_jn = (old_jn + lambda_n > 0.0f) ? (old_jn + lambda_n) : 0.0f;
                    sp.normal_impulse = new_jn;
                    const float djn = new_jn - old_jn;

                    const F3 imp = f3_mul(n, djn);
                    const F3 ian = to_f3(sp.i_a_n);
                    const F3 ibn = to_f3(sp.i_b_n);
                    va = f3_sub(va, f3_mul(imp, inv_ma));
                    wa = f3_sub(wa, f3_mul(ian, djn));
                    vb = f3_add(vb, f3_mul(imp, inv_mb));
                    wb = f3_add(wb, f3_mul(ibn, djn));
                }

                // Isotropic Coulomb friction
                if (mu > 0.0f) {
                    const F3 v_rel = f3_sub(f3_add(vb, f3_cross(wb, rb)), f3_add(va, f3_cross(wa, ra)));
                    const float vt1 = f3_dot(v_rel, t1);
                    const float vt2 = f3_dot(v_rel, t2);

                    float new_jt1 = sp.tangent_impulse[0] + sp.eff_mass_t1 * (-vt1);
                    float new_jt2 = sp.tangent_impulse[1] + sp.eff_mass_t2 * (-vt2);

                    const float max_f = mu * sp.normal_impulse;
                    const float len_sq = new_jt1 * new_jt1 + new_jt2 * new_jt2;
                    if (len_sq > max_f * max_f) {
                        const float s = (len_sq > 1e-16f) ? (max_f / std::sqrt(len_sq)) : 0.0f;
                        new_jt1 *= s;
                        new_jt2 *= s;
                    }

                    const float djt1 = new_jt1 - sp.tangent_impulse[0];
                    const float djt2 = new_jt2 - sp.tangent_impulse[1];
                    sp.tangent_impulse[0] = new_jt1;
                    sp.tangent_impulse[1] = new_jt2;

                    const F3 fimp = f3_add(f3_mul(t1, djt1), f3_mul(t2, djt2));
                    const F3 iat1 = to_f3(sp.i_a_t1);
                    const F3 iat2 = to_f3(sp.i_a_t2);
                    const F3 ibt1 = to_f3(sp.i_b_t1);
                    const F3 ibt2 = to_f3(sp.i_b_t2);
                    va = f3_sub(va, f3_mul(fimp, inv_ma));
                    wa = f3_sub(wa, f3_add(f3_mul(iat1, djt1), f3_mul(iat2, djt2)));
                    vb = f3_add(vb, f3_mul(fimp, inv_mb));
                    wb = f3_add(wb, f3_add(f3_mul(ibt1, djt1), f3_mul(ibt2, djt2)));
                }
            }

            va_s.v = to_v3(va);
            va_s.w = to_v3(wa);
            vb_s.v = to_v3(vb);
            vb_s.w = to_v3(wb);
        }
    }

    // 5. Split-impulse position solver (3 iterations)
    constexpr float kSlop = 0.002f;
    constexpr float kBaumgarte = 0.35f;
    const float baum_over_dt = kBaumgarte / dt;
    for (uint32_t iter = 0; iter < kPositionIterations; ++iter) {
        for (const SolverManifold& sm : active_manifolds_) {
            if (!sm.needs_pos_solve) {
                continue;
            }
            SolverPseudo& pa_s = pseudos[sm.idx_a];
            SolverPseudo& pb_s = pseudos[sm.idx_b];
            const float inv_ma = sm.inv_mass_a;
            const float inv_mb = sm.inv_mass_b;
            const F3 n = to_f3(sm.normal);
            F3 pva = to_f3(pa_s.pv);
            F3 pwa = to_f3(pa_s.pw);
            F3 pvb = to_f3(pb_s.pv);
            F3 pwb = to_f3(pb_s.pw);
            SolverPoint* const mpts = pts + sm.point_offset;
            const uint32_t pc = sm.point_count;

            for (uint32_t pi = 0; pi < pc; ++pi) {
                SolverPoint& sp = mpts[pi];
                const float pen_error = sp.penetration - kSlop;
                if (pen_error <= 0.0f) {
                    continue;
                }
                const F3 ra = to_f3(sp.r_a);
                const F3 rb = to_f3(sp.r_b);
                const F3 p_rel = f3_sub(f3_add(pvb, f3_cross(pwb, rb)), f3_add(pva, f3_cross(pwa, ra)));
                const float pvn = f3_dot(p_rel, n);
                const float bias = -baum_over_dt * pen_error;
                const float lambda_p = sp.eff_mass_n * (-pvn - bias);
                const float old_jp = sp.pseudo_impulse;
                const float new_jp = (old_jp + lambda_p > 0.0f) ? (old_jp + lambda_p) : 0.0f;
                sp.pseudo_impulse = new_jp;
                const float djp = new_jp - old_jp;

                const F3 imp = f3_mul(n, djp);
                pva = f3_sub(pva, f3_mul(imp, inv_ma));
                pwa = f3_sub(pwa, f3_mul(to_f3(sp.i_a_n), djp));
                pvb = f3_add(pvb, f3_mul(imp, inv_mb));
                pwb = f3_add(pwb, f3_mul(to_f3(sp.i_b_n), djp));
            }

            pa_s.pv = to_v3(pva);
            pa_s.pw = to_v3(pwa);
            pb_s.pv = to_v3(pvb);
            pb_s.pw = to_v3(pwb);
        }
    }

    // 6. Integrate positions & orientations, update BVH
    for (uint32_t idx : awake_dynamic_indices_) {
        Body& b = slots_[idx].body;
        const SolverVel& sv = vels[idx];
        const SolverPseudo& sp = pseudos[idx];
        b.linear_velocity = sv.v;
        b.angular_velocity = sv.w;
        const Vec3 total_v = sv.v + sp.pv;
        const Vec3 total_w = sv.w + sp.pw;
        const Vec3 disp = total_v * dt;

        b.position += disp;
        b.rotation = integrate_orientation(b.rotation, total_w, dt);

        update_world_inertia(b);
        b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
        if (b.bvh_node >= 0) {
            bvh_.update(b.bvh_node, b.tight_aabb, disp);
        }
        b.dirty_to_ecs = true;
    }

    // 7. Persist contact cache for warm starting next step (flat O(1) swap, zero heap allocs)
    cache_curr_.ensure_capacity(active_manifolds_.size());
    cache_curr_.reset_fast();
    const uint32_t contact_point_total = static_cast<uint32_t>(active_points_.size());
    for (const SolverManifold& sm : active_manifolds_) {
        const Body& ba = slots_[sm.idx_a].body;
        const Body& bb = slots_[sm.idx_b].body;
        CachedManifold cm{};
        cm.normal = sm.normal;
        cm.t1 = sm.t1;
        cm.t2 = sm.t2;
        cm.point_count = sm.point_count;
        for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
            const SolverPoint& sp = pts[sm.point_offset + pi];
            cm.points[pi].position = (ba.position + sp.r_a + bb.position + sp.r_b) * 0.5f;
            cm.points[pi].feature_id = sp.feature_id;
            cm.points[pi].normal_impulse = sp.normal_impulse;
            cm.points[pi].tangent_impulse[0] = sp.tangent_impulse[0];
            cm.points[pi].tangent_impulse[1] = sp.tangent_impulse[1];
        }
        cache_curr_.insert(pair_key(sm.idx_a, sm.idx_b), cm);
    }
    std::swap(cache_prev_, cache_curr_);

    // 8. Build sleeping islands & transition calm islands to sleep
    build_islands_and_sleep(dt);

    // Refresh stats
    uint32_t awake_cnt = 0;
    uint32_t final_sleep_cnt = 0;
    for (uint32_t i = 0; i < slot_count; ++i) {
        if (!slots_[i].alive) continue;
        const Body& b = slots_[i].body;
        if (b.type == ecs::BodyType::Dynamic) {
            if (b.sleeping) {
                ++final_sleep_cnt;
            } else {
                ++awake_cnt;
            }
        }
    }
    stats_.body_count = total_alive;
    stats_.awake_count = awake_cnt;
    stats_.sleeping_count = final_sleep_cnt;
    stats_.active_contacts = contact_point_total;
}

void PhysicsWorld::build_islands_and_sleep(float dt) {
    const uint32_t slot_count = static_cast<uint32_t>(slots_.size());
    if (awake_dynamic_indices_.empty()) {
        stats_.island_count = 0;
        return;
    }

    uf_parent_.resize(slot_count);
    island_min_timer_.resize(slot_count);
    island_has_awake_.assign(slot_count, 0);

    const float lin_thresh_sq = kSleepLinearThreshold * kSleepLinearThreshold;
    const float ang_thresh_sq = kSleepAngularThreshold * kSleepAngularThreshold;

    for (uint32_t idx : awake_dynamic_indices_) {
        Body& b = slots_[idx].body;
        uf_parent_[idx] = idx;
        island_has_awake_[idx] = 1;

        if (length_sq(b.linear_velocity) < lin_thresh_sq &&
            length_sq(b.angular_velocity) < ang_thresh_sq) {
            b.sleep_timer += dt;
        } else {
            b.sleep_timer = 0.0f;
        }
        island_min_timer_[idx] = b.sleep_timer;
    }

    auto uf_find = [&](uint32_t x) -> uint32_t {
        while (uf_parent_[x] != x) {
            uf_parent_[x] = uf_parent_[uf_parent_[x]];
            x = uf_parent_[x];
        }
        return x;
    };

    auto uf_unite = [&](uint32_t a, uint32_t b) {
        const uint32_t ra = uf_find(a);
        const uint32_t rb = uf_find(b);
        if (ra != rb) {
            uf_parent_[rb] = ra;
            island_min_timer_[ra] = std::min(island_min_timer_[ra], island_min_timer_[rb]);
        }
    };

    for (const SolverManifold& sm : active_manifolds_) {
        const Body& ba = slots_[sm.idx_a].body;
        const Body& bb = slots_[sm.idx_b].body;
        if (ba.type == ecs::BodyType::Dynamic && !ba.sleeping &&
            bb.type == ecs::BodyType::Dynamic && !bb.sleeping) {
            uf_unite(sm.idx_a, sm.idx_b);
        }
    }

    uint32_t island_cnt = 0;
    for (uint32_t idx : awake_dynamic_indices_) {
        const uint32_t root = uf_find(idx);
        if (root == idx) {
            ++island_cnt;
        }
        if (island_min_timer_[root] >= kSleepTimeThreshold) {
            Body& b = slots_[idx].body;
            b.sleeping = true;
            b.linear_velocity = Vec3::zero();
            b.angular_velocity = Vec3::zero();
            b.step_force = Vec3::zero();
            b.step_torque = Vec3::zero();
            b.dirty_to_ecs = true;
        }
    }
    stats_.island_count = island_cnt;
}

void PhysicsWorld::sync_from_ecs(ecs::World& world) {
    ++sync_epoch_;
    const uint64_t epoch = sync_epoch_;

    world.each_chunk<ecs::TransformComponent, ecs::RigidBodyDescComponent, ecs::ColliderDescComponent>(
        [&](std::span<ecs::Entity> entities,
            std::span<ecs::TransformComponent> tfs,
            std::span<ecs::RigidBodyDescComponent> rbs,
            std::span<const ecs::ColliderDescComponent> cols) {
            for (size_t i = 0; i < entities.size(); ++i) {
                const ecs::Entity e = entities[i];
                ecs::TransformComponent& tf = tfs[i];
                ecs::RigidBodyDescComponent& rb = rbs[i];
                const ecs::ColliderDescComponent& col = cols[i];

                const ColliderShape shape = ColliderShape::from_desc(col);
                const Vec3 ecs_pos(tf.position);
                const Quat ecs_rot = tf.rotation.normalized();
                const Vec3 ecs_lin_v(rb.linear_velocity);
                const Vec3 ecs_ang_v(rb.angular_velocity);

                int32_t idx = resolve_index(rb.body_handle);
                if (idx >= 0 && slots_[static_cast<uint32_t>(idx)].body.entity != e) {
                    idx = -1;
                }

                if (idx < 0) {
                    BodyDesc desc{};
                    desc.type = rb.type;
                    desc.collider = shape;
                    desc.position = ecs_pos;
                    desc.rotation = ecs_rot;
                    desc.mass = rb.mass;
                    desc.restitution = rb.restitution;
                    desc.friction = rb.friction;
                    desc.linear_damping = rb.linear_damping;
                    desc.angular_damping = rb.angular_damping;
                    desc.linear_velocity = ecs_lin_v;
                    desc.angular_velocity = ecs_ang_v;
                    desc.entity = e;

                    rb.body_handle = create_body(desc);
                    idx = resolve_index(rb.body_handle);
                    Body& b = slots_[static_cast<uint32_t>(idx)].body;
                    b.sync_epoch = epoch;
                    b.last_synced_pos = tf.position;
                    b.last_synced_rot = tf.rotation;
                    b.last_synced_lin_vel = rb.linear_velocity;
                    b.last_synced_ang_vel = rb.angular_velocity;
                    continue;
                }

                Body& b = slots_[static_cast<uint32_t>(idx)].body;
                b.sync_epoch = epoch;

                // Update collider shape if edited in ECS
                const bool shape_changed =
                    (b.collider.type != shape.type) ||
                    (b.collider.half_extents != shape.half_extents) ||
                    (b.collider.radius != shape.radius) ||
                    (b.collider.half_height != shape.half_height) ||
                    (b.collider.plane_normal != shape.plane_normal) ||
                    (b.collider.plane_offset != shape.plane_offset);
                if (shape_changed) {
                    const bool was_plane = (b.collider.type == ecs::ShapeType::Plane);
                    const bool is_plane = (shape.type == ecs::ShapeType::Plane);
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    if (was_plane && !is_plane) {
                        for (size_t pi = 0; pi < plane_indices_.size(); ++pi) {
                            if (plane_indices_[pi] == uid) {
                                plane_indices_[pi] = plane_indices_.back();
                                plane_indices_.pop_back();
                                break;
                            }
                        }
                        b.collider = shape;
                        b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
                        b.bvh_node = bvh_.insert(uid, b.tight_aabb);
                    } else if (!was_plane && is_plane) {
                        if (b.bvh_node >= 0) {
                            bvh_.remove(b.bvh_node);
                            b.bvh_node = -1;
                        }
                        b.collider = shape;
                        b.tight_aabb = AABB::empty();
                        plane_indices_.push_back(uid);
                    } else {
                        b.collider = shape;
                        if (!is_plane) {
                            b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
                            if (b.bvh_node >= 0) {
                                bvh_.update(b.bvh_node, b.tight_aabb);
                            }
                        }
                    }
                    compute_mass_properties(b);
                    if (b.type == ecs::BodyType::Dynamic) {
                        wake_index(uid);
                    }
                }

                // Update material/type parameters if changed
                if (b.type != rb.type || b.mass != rb.mass) {
                    b.type = rb.type;
                    b.mass = rb.mass;
                    compute_mass_properties(b);
                    if (b.type == ecs::BodyType::Dynamic) {
                        wake_index(static_cast<uint32_t>(idx));
                    }
                }
                b.restitution = std::clamp(rb.restitution, 0.0f, 1.0f);
                b.friction = std::max(rb.friction, 0.0f);
                b.linear_damping = std::max(rb.linear_damping, 0.0f);
                b.angular_damping = std::max(rb.angular_damping, 0.0f);

                const bool tf_changed = (tf.position != b.last_synced_pos) ||
                                        (tf.rotation != b.last_synced_rot);
                const bool vel_changed = (rb.linear_velocity != b.last_synced_lin_vel) ||
                                         (rb.angular_velocity != b.last_synced_ang_vel);

                if (b.type == ecs::BodyType::Kinematic || b.type == ecs::BodyType::Static) {
                    if (tf_changed) {
                        set_body_transform(rb.body_handle, ecs_pos, ecs_rot);
                        b.last_synced_pos = tf.position;
                        b.last_synced_rot = tf.rotation;
                    }
                    if (b.type == ecs::BodyType::Kinematic && vel_changed) {
                        b.linear_velocity = ecs_lin_v;
                        b.angular_velocity = ecs_ang_v;
                        b.last_synced_lin_vel = rb.linear_velocity;
                        b.last_synced_ang_vel = rb.angular_velocity;
                    }
                } else {
                    if (tf_changed) {
                        set_body_transform(rb.body_handle, ecs_pos, ecs_rot);
                        b.last_synced_pos = tf.position;
                        b.last_synced_rot = tf.rotation;
                    }
                    if (vel_changed) {
                        b.linear_velocity = ecs_lin_v;
                        b.angular_velocity = ecs_ang_v;
                        wake_index(static_cast<uint32_t>(idx));
                        b.last_synced_lin_vel = rb.linear_velocity;
                        b.last_synced_ang_vel = rb.angular_velocity;
                    }
                }
            }
        });

    // Destroy bodies whose ECS entity was destroyed or lost physics components
    for (uint32_t i = 0; i < static_cast<uint32_t>(slots_.size()); ++i) {
        const BodySlot& slot = slots_[i];
        if (!slot.alive) {
            continue;
        }
        const Body& b = slot.body;
        if (b.entity.is_valid() && b.sync_epoch != epoch) {
            destroy_body(pack_handle(i, slot.generation));
        }
    }
}

void PhysicsWorld::sync_to_ecs(ecs::World& world) {
    world.each_chunk<ecs::TransformComponent, ecs::RigidBodyDescComponent>(
        [&](std::span<ecs::Entity> entities,
            std::span<ecs::TransformComponent> tfs,
            std::span<ecs::RigidBodyDescComponent> rbs) {
            for (size_t i = 0; i < entities.size(); ++i) {
                const int32_t idx = resolve_index(rbs[i].body_handle);
                if (idx < 0) {
                    continue;
                }
                Body& b = slots_[static_cast<uint32_t>(idx)].body;
                if (b.entity != entities[i] || b.type != ecs::BodyType::Dynamic || !b.dirty_to_ecs) {
                    continue;
                }

                tfs[i].position = b.position.to_float3();
                tfs[i].rotation = b.rotation;
                tfs[i].dirty = true;
                b.last_synced_pos = tfs[i].position;
                b.last_synced_rot = tfs[i].rotation;

                rbs[i].linear_velocity = b.linear_velocity.to_float3();
                rbs[i].angular_velocity = b.angular_velocity.to_float3();
                b.last_synced_lin_vel = rbs[i].linear_velocity;
                b.last_synced_ang_vel = rbs[i].angular_velocity;
                b.dirty_to_ecs = false;
            }
        });
}

void PhysicsWorld::clear() noexcept {
    bvh_.clear();
    slots_.clear();
    free_indices_.clear();
    plane_indices_.clear();
    frame_force_indices_.clear();
    active_manifolds_.clear();
    active_points_.clear();
    solver_vels_.clear();
    solver_pseudos_.clear();
    cache_prev_.clear_all();
    cache_curr_.clear_all();
    awake_dynamic_indices_.clear();
    plane_infos_.clear();
    query_scratch_.clear();
    wake_queue_.clear();
    wake_visited_.clear();
    uf_parent_.clear();
    island_min_timer_.clear();
    island_has_awake_.clear();
    processed_awake_.clear();
    accumulator_ = 0.0;
    sync_epoch_ = 0;
    in_fixed_step_ = false;
    stats_ = PhysicsStats{};
}

uint64_t PhysicsWorld::compute_state_hash() const noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_u8 = [&](uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (int s = 0; s < 32; s += 8) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };
    auto mix_f32 = [&](float v) noexcept {
        if (v == 0.0f) {
            v = 0.0f; // Canonicalize -0.0f -> +0.0f
        }
        mix_u32(std::bit_cast<uint32_t>(v));
    };
    auto mix_vec3 = [&](Vec3 v) noexcept {
        mix_f32(v.x);
        mix_f32(v.y);
        mix_f32(v.z);
    };
    auto mix_quat = [&](Quat q) noexcept {
        mix_f32(q.x);
        mix_f32(q.y);
        mix_f32(q.z);
        mix_f32(q.w);
    };

    mix_vec3(gravity_);
    uint32_t alive_count = 0;
    for (const BodySlot& s : slots_) {
        if (s.alive) {
            ++alive_count;
        }
    }
    mix_u32(alive_count);

    for (uint32_t i = 0; i < slots_.size(); ++i) {
        const BodySlot& slot = slots_[i];
        if (!slot.alive) {
            continue;
        }
        const Body& b = slot.body;
        mix_u32(i);
        mix_u8(static_cast<uint8_t>(b.type));
        mix_vec3(b.position);
        mix_quat(b.rotation);
        mix_vec3(b.linear_velocity);
        mix_vec3(b.angular_velocity);
        mix_u8(b.sleeping ? 1u : 0u);
    }
    return h;
}

} // namespace stratum::physics
