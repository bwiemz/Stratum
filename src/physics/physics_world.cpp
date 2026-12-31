#include "stratum/physics/physics_world.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/profiler.hpp"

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

float min_shape_radius(const ColliderShape& s) noexcept {
    switch (s.type) {
    case ecs::ShapeType::Sphere:
        return std::max(s.radius, 1e-4f);
    case ecs::ShapeType::Capsule:
        return std::max(s.radius, 1e-4f);
    case ecs::ShapeType::Box:
        return std::max(std::min({s.half_extents.x, s.half_extents.y, s.half_extents.z}), 1e-4f);
    default:
        return 1.0f;
    }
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
    if (b.type != ecs::BodyType::Dynamic ||
        b.collider.type == ecs::ShapeType::Plane ||
        b.collider.type == ecs::ShapeType::Heightfield ||
        b.mass <= 0.0f) {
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
        ++recycled_body_count_;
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
    b.type = (desc.collider.type == ecs::ShapeType::Heightfield) ? ecs::BodyType::Static : desc.type;
    b.collider = desc.collider;
    b.position = desc.position;
    b.rotation = desc.rotation.normalized();
    b.linear_velocity = (b.type == ecs::BodyType::Static) ? Vec3::zero() : desc.linear_velocity;
    b.angular_velocity = (b.type == ecs::BodyType::Static) ? Vec3::zero() : desc.angular_velocity;
    b.mass = desc.mass;
    b.restitution = std::clamp(desc.restitution, 0.0f, 1.0f);
    b.friction = std::max(desc.friction, 0.0f);
    b.linear_damping = std::max(desc.linear_damping, 0.0f);
    b.angular_damping = std::max(desc.angular_damping, 0.0f);
    b.collision_layer = desc.collision_layer;
    b.collision_mask = desc.collision_mask;
    b.is_trigger = desc.is_trigger;
    b.enable_ccd = desc.enable_ccd;
    b.entity = desc.entity;
    b.sleeping = (b.type == ecs::BodyType::Static);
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

void PhysicsWorld::refresh_heightfield_body(BodyHandle handle, const AABB* dirty_world_aabb) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    if (b.collider.type != ecs::ShapeType::Heightfield) return;

    const AABB old_box = b.tight_aabb;
    b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
    if (b.bvh_node >= 0) {
        bvh_.update(b.bvh_node, b.tight_aabb);
    }
    cache_prev_.invalidate_body(idx);

    if (dirty_world_aabb != nullptr && !dirty_world_aabb->is_empty()) {
        AABB wake = *dirty_world_aabb;
        wake.expand(0.25f);
        wake_bodies_in_aabb(wake);
    } else {
        AABB wake = old_box;
        wake.merge(b.tight_aabb);
        wake.expand(0.25f);
        wake_bodies_in_aabb(wake);
    }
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

    // Destroy any joints attached to this body
    destroy_joints_for_body(idx);

    // Purge cached manifolds referencing idx
    cache_prev_.invalidate_body(idx);

    // Move any active contact/trigger pairs referencing this body into pending Exit events
    if (!prev_active_pairs_.empty()) {
        size_t write = 0;
        for (size_t i = 0; i < prev_active_pairs_.size(); ++i) {
            const ActivePairRecord& rec = prev_active_pairs_[i];
            if (rec.handle_a == handle || rec.handle_b == handle) {
                ContactEvent ev{};
                ev.type = ContactEventType::Exit;
                ev.body_a = rec.handle_a;
                ev.body_b = rec.handle_b;
                ev.entity_a = rec.entity_a;
                ev.entity_b = rec.entity_b;
                ev.normal = rec.normal;
                ev.point = rec.point;
                ev.impulse = 0.0f;
                ev.is_trigger = rec.is_trigger;
                pending_destroy_exits_.push_back(ev);
            } else {
                if (write != i) {
                    prev_active_pairs_[write] = rec;
                }
                ++write;
            }
        }
        prev_active_pairs_.resize(write);
    }

    slot.alive = false;
    slot.body = Body{};
    if (slot.generation >= kMaxGeneration) {
        slot.generation = 1u;
        ++generation_wrap_count_;
    } else {
        ++slot.generation;
    }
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
    } else if (!b.is_trigger) {
        AABB wake_box = old_aabb;
        wake_box.merge(b.tight_aabb);
        wake_box.expand(0.15f);
        wake_bodies_in_aabb(wake_box);
    }
}

void PhysicsWorld::wake_body_or_neighbors(uint32_t idx) {
    if (idx >= slots_.size() || !slots_[idx].alive) {
        return;
    }
    const Body& b = slots_[idx].body;
    if (b.type == ecs::BodyType::Dynamic) {
        wake_index(idx);
    } else if (b.collider.type == ecs::ShapeType::Plane) {
        wake_bodies_near_plane(b.collider, b.position, b.rotation);
    } else {
        AABB wake_box = b.tight_aabb;
        wake_box.expand(0.15f);
        wake_bodies_in_aabb(wake_box);
    }
}

void PhysicsWorld::set_collision_filter(BodyHandle handle, uint32_t layer, uint32_t mask) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    if (b.collision_layer == layer && b.collision_mask == mask) {
        return;
    }
    b.collision_layer = layer;
    b.collision_mask = mask;
    cache_prev_.invalidate_body(idx);
    wake_body_or_neighbors(idx);
}

void PhysicsWorld::set_is_trigger(BodyHandle handle, bool is_trigger) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    const uint32_t idx = static_cast<uint32_t>(idx_i);
    Body& b = slots_[idx].body;
    if (b.is_trigger == is_trigger) {
        return;
    }
    b.is_trigger = is_trigger;
    cache_prev_.invalidate_body(idx);
    wake_body_or_neighbors(idx);
}

void PhysicsWorld::set_enable_ccd(BodyHandle handle, bool enable_ccd) {
    const int32_t idx_i = resolve_index(handle);
    if (idx_i < 0) return;
    slots_[static_cast<uint32_t>(idx_i)].body.enable_ccd = enable_ccd;
}

uint32_t PhysicsWorld::body_collision_layer(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.collision_layer : 0u;
}

uint32_t PhysicsWorld::body_collision_mask(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.collision_mask : 0u;
}

bool PhysicsWorld::body_is_trigger(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.is_trigger : false;
}

bool PhysicsWorld::body_ccd_enabled(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.enable_ccd : false;
}

ecs::BodyType PhysicsWorld::body_type(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.type : ecs::BodyType::Static;
}

ColliderShape PhysicsWorld::body_collider(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.collider : ColliderShape{};
}

ecs::Entity PhysicsWorld::body_entity(BodyHandle handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.entity : ecs::Entity::null();
}

void PhysicsWorld::dispatch_external_trigger_event(const ContactEvent& ev) const {
    if (trigger_callback_) {
        trigger_callback_(ev);
    }
}

bool PhysicsWorld::query_body_by_slot(uint32_t slot_idx, QueryBodyView& out) const noexcept {
    if (slot_idx >= slots_.size()) {
        return false;
    }
    const BodySlot& slot = slots_[slot_idx];
    if (!slot.alive) {
        return false;
    }
    const Body& b = slot.body;
    out.handle = pack_handle(slot_idx, slot.generation);
    out.type = b.type;
    out.collider = b.collider;
    out.position = b.position;
    out.rotation = b.rotation;
    out.tight_aabb = b.tight_aabb;
    out.collision_layer = b.collision_layer;
    out.collision_mask = b.collision_mask;
    out.is_trigger = b.is_trigger;
    out.entity = b.entity;
    return true;
}

void PhysicsWorld::collect_debug_bodies(std::vector<BodyDebugInfo>& out) const {
    out.clear();
    out.reserve(stats_.body_count);
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        const BodySlot& slot = slots_[i];
        if (!slot.alive) continue;
        const Body& b = slot.body;
        BodyDebugInfo info{};
        info.handle = pack_handle(i, slot.generation);
        info.entity = b.entity;
        info.type = b.type;
        info.shape_type = b.collider.type;
        info.position = b.position;
        info.rotation = b.rotation;
        info.linear_velocity = b.linear_velocity;
        info.angular_velocity = b.angular_velocity;
        info.aabb_min = b.tight_aabb.min;
        info.aabb_max = b.tight_aabb.max;
        info.mass = b.mass;
        info.collision_layer = b.collision_layer;
        info.collision_mask = b.collision_mask;
        info.sleeping = b.sleeping;
        info.is_trigger = b.is_trigger;
        info.enable_ccd = b.enable_ccd;
        out.push_back(info);
    }
}

void PhysicsWorld::collect_debug_joints(std::vector<JointDebugInfo>& out) const {
    out.clear();
    out.reserve(stats_.joint_count);
    for (uint32_t i = 0; i < joint_slots_.size(); ++i) {
        const JointSlot& slot = joint_slots_[i];
        if (!slot.alive) continue;
        const JointRecord& jr = slot.joint;
        JointDebugInfo info{};
        info.handle = pack_handle(i, slot.generation);
        info.type = jr.desc.type;
        info.body_a = jr.desc.body_a;
        info.body_b = jr.desc.body_b;
        info.broken = jr.broken;
        info.enable_limits = jr.desc.enable_limits;
        info.enable_motor = jr.desc.enable_motor;
        info.break_force = jr.desc.break_force;
        out.push_back(info);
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

float PhysicsWorld::body_sleep_timer(uint32_t handle) const noexcept {
    const int32_t idx = resolve_index(handle);
    return (idx >= 0) ? slots_[static_cast<uint32_t>(idx)].body.sleep_timer : 0.0f;
}

void PhysicsWorld::set_body_sleep_state(BodyHandle handle, bool sleeping, float sleep_timer) noexcept {
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    Body& b = slots_[static_cast<uint32_t>(idx)].body;
    if (b.type == ecs::BodyType::Static) {
        b.sleeping = true;
        b.sleep_timer = 0.0f;
        return;
    }
    if (b.type == ecs::BodyType::Kinematic) {
        b.sleeping = false;
        b.sleep_timer = 0.0f;
        return;
    }
    const bool was_sleeping = b.sleeping;
    b.sleeping = sleeping;
    b.sleep_timer = std::isfinite(sleep_timer) ? std::max(sleep_timer, 0.0f) : 0.0f;
    if (was_sleeping != sleeping) {
        if (sleeping) {
            if (stats_.awake_count > 0) --stats_.awake_count;
            ++stats_.sleeping_count;
            b.linear_velocity = Vec3::zero();
            b.angular_velocity = Vec3::zero();
        } else {
            if (stats_.sleeping_count > 0) --stats_.sleeping_count;
            ++stats_.awake_count;
        }
    }
}

void PhysicsWorld::restore_body_state(BodyHandle handle,
                                      Vec3 position,
                                      Quat rotation,
                                      Vec3 linear_velocity,
                                      Vec3 angular_velocity,
                                      bool sleeping,
                                      float sleep_timer) noexcept {
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    Body& b = slots_[static_cast<uint32_t>(idx)].body;
    b.position = position;
    {
        const float n2 = rotation.x * rotation.x + rotation.y * rotation.y +
                         rotation.z * rotation.z + rotation.w * rotation.w;
        if (!std::isfinite(n2) || n2 < 1e-12f) {
            b.rotation = Quat::identity();
        } else if (std::abs(n2 - 1.0f) > 1e-3f) {
            b.rotation = rotation.normalized();
        } else {
            b.rotation = rotation;
        }
    }
    b.step_force = Vec3::zero();
    b.step_torque = Vec3::zero();
    b.frame_force = Vec3::zero();
    b.frame_torque = Vec3::zero();
    b.has_frame_force = false;

    if (b.type == ecs::BodyType::Static) {
        b.linear_velocity = Vec3::zero();
        b.angular_velocity = Vec3::zero();
        b.sleeping = true;
        b.sleep_timer = 0.0f;
    } else if (b.type == ecs::BodyType::Kinematic) {
        b.linear_velocity = linear_velocity;
        b.angular_velocity = angular_velocity;
        b.sleeping = false;
        b.sleep_timer = 0.0f;
    } else {
        const bool was_sleeping = b.sleeping;
        b.sleeping = sleeping;
        b.sleep_timer = std::isfinite(sleep_timer) ? std::max(sleep_timer, 0.0f) : 0.0f;
        if (was_sleeping != sleeping) {
            if (sleeping) {
                if (stats_.awake_count > 0) --stats_.awake_count;
                ++stats_.sleeping_count;
            } else {
                if (stats_.sleeping_count > 0) --stats_.sleeping_count;
                ++stats_.awake_count;
            }
        }
        b.linear_velocity = sleeping ? Vec3::zero() : linear_velocity;
        b.angular_velocity = sleeping ? Vec3::zero() : angular_velocity;
    }

    b.last_synced_pos = b.position.to_float3();
    b.last_synced_rot = b.rotation;
    b.last_synced_lin_vel = b.linear_velocity.to_float3();
    b.last_synced_ang_vel = b.angular_velocity.to_float3();
    b.dirty_to_ecs = false;

    update_world_inertia(b);
    if (b.collider.type != ecs::ShapeType::Plane) {
        b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
        if (b.bvh_node >= 0) {
            bvh_.update(b.bvh_node, b.tight_aabb);
        }
    }
}

PhysicsWorld::PendingBodyForceSnapshot PhysicsWorld::capture_body_forces(BodyHandle handle) const noexcept {
    PendingBodyForceSnapshot out{};
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return out;
    }
    const Body& b = slots_[static_cast<uint32_t>(idx)].body;
    out.step_force = b.step_force;
    out.step_torque = b.step_torque;
    out.frame_force = b.frame_force;
    out.frame_torque = b.frame_torque;
    out.has_frame_force = b.has_frame_force;
    return out;
}

void PhysicsWorld::restore_body_forces(BodyHandle handle, const PendingBodyForceSnapshot& forces) noexcept {
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    Body& b = slots_[static_cast<uint32_t>(idx)].body;
    b.step_force = forces.step_force;
    b.step_torque = forces.step_torque;
    b.frame_force = forces.frame_force;
    b.frame_torque = forces.frame_torque;
    b.has_frame_force = forces.has_frame_force;
}

void PhysicsWorld::export_warm_start_cache(std::vector<WarmStartManifoldSnapshot>& out) const {
    out.clear();
    if (cache_prev_.count == 0 || cache_prev_.occ.empty()) {
        return;
    }
    for (size_t i = 0; i < cache_prev_.occ.size(); ++i) {
        if (cache_prev_.occ[i] != 1) {
            continue;
        }
        const uint64_t key = cache_prev_.entries[i].key;
        if (key == UINT64_MAX) {
            continue;
        }
        const uint32_t idx_a = static_cast<uint32_t>(key >> 32u);
        const uint32_t idx_b = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        if (idx_a >= slots_.size() || idx_b >= slots_.size() ||
            !slots_[idx_a].alive || !slots_[idx_b].alive) {
            continue;
        }
        const CachedManifold& cm = cache_prev_.entries[i].value;
        if (cm.point_count == 0 || cm.point_count > kMaxManifoldPoints) {
            continue;
        }
        WarmStartManifoldSnapshot snap{};
        snap.body_a = pack_handle(idx_a, slots_[idx_a].generation);
        snap.body_b = pack_handle(idx_b, slots_[idx_b].generation);
        snap.normal = cm.normal;
        snap.t1 = cm.t1;
        snap.t2 = cm.t2;
        snap.point_count = cm.point_count;
        for (uint32_t pi = 0; pi < cm.point_count; ++pi) {
            snap.points[pi].position = cm.points[pi].position;
            snap.points[pi].feature_id = cm.points[pi].feature_id;
            snap.points[pi].normal_impulse = cm.points[pi].normal_impulse;
            snap.points[pi].tangent_impulse[0] = cm.points[pi].tangent_impulse[0];
            snap.points[pi].tangent_impulse[1] = cm.points[pi].tangent_impulse[1];
        }
        out.push_back(snap);
    }
}

void PhysicsWorld::import_warm_start_cache(std::span<const WarmStartManifoldSnapshot> manifolds) {
    cache_prev_.reset_fast();
    cache_curr_.reset_fast();
    if (manifolds.empty()) {
        return;
    }
    cache_prev_.ensure_capacity(manifolds.size());
    for (const WarmStartManifoldSnapshot& snap : manifolds) {
        const int32_t ia = resolve_index(snap.body_a);
        const int32_t ib = resolve_index(snap.body_b);
        if (ia < 0 || ib < 0 || ia == ib) {
            continue;
        }
        if (snap.point_count == 0 || snap.point_count > kMaxManifoldPoints) {
            continue;
        }
        // Canonical pair orientation is always (min(ia, ib) -> max(ia, ib)); if slots swapped
        // across despawn/respawn, negate normal and tangent basis to preserve impulse direction!
        const float dir_sign = (ia > ib) ? -1.0f : 1.0f;
        CachedManifold cm{};
        cm.normal = snap.normal * dir_sign;
        cm.t1 = snap.t1 * dir_sign;
        cm.t2 = snap.t2 * dir_sign;
        cm.point_count = snap.point_count;
        for (uint32_t pi = 0; pi < snap.point_count; ++pi) {
            cm.points[pi].position = snap.points[pi].position;
            cm.points[pi].feature_id = snap.points[pi].feature_id;
            cm.points[pi].normal_impulse = snap.points[pi].normal_impulse;
            cm.points[pi].tangent_impulse[0] = snap.points[pi].tangent_impulse[0];
            cm.points[pi].tangent_impulse[1] = snap.points[pi].tangent_impulse[1];
        }
        cache_prev_.insert(pair_key(static_cast<uint32_t>(ia), static_cast<uint32_t>(ib)), cm);
    }
}

void PhysicsWorld::set_body_persistent_id(BodyHandle handle,
                                          uint64_t pid_hi,
                                          uint64_t pid_lo,
                                          uint64_t name_hash) noexcept {
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    Body& b = slots_[static_cast<uint32_t>(idx)].body;
    b.persistent_id_hi = pid_hi;
    b.persistent_id_lo = pid_lo;
    b.name_hash = name_hash;
}

void PhysicsWorld::export_active_pairs(std::vector<ActivePairSnapshot>& out) const {
    out.clear();
    out.reserve(prev_active_pairs_.size());
    for (const ActivePairRecord& rec : prev_active_pairs_) {
        if (!is_valid_body(rec.handle_a) || !is_valid_body(rec.handle_b)) {
            continue;
        }
        ActivePairSnapshot s{};
        s.body_a = rec.handle_a;
        s.body_b = rec.handle_b;
        s.normal = rec.normal;
        s.point = rec.point;
        s.impulse = rec.impulse;
        s.is_trigger = rec.is_trigger;
        out.push_back(s);
    }
}

void PhysicsWorld::import_active_pairs(std::span<const ActivePairSnapshot> pairs) {
    prev_active_pairs_.clear();
    curr_active_pairs_.clear();
    pending_destroy_exits_.clear();
    last_step_events_.clear();
    if (pairs.empty()) {
        return;
    }
    prev_active_pairs_.reserve(pairs.size());
    for (const ActivePairSnapshot& s : pairs) {
        const int32_t ia_i = resolve_index(s.body_a);
        const int32_t ib_i = resolve_index(s.body_b);
        if (ia_i < 0 || ib_i < 0 || ia_i == ib_i) {
            continue;
        }
        uint32_t ia = static_cast<uint32_t>(ia_i);
        uint32_t ib = static_cast<uint32_t>(ib_i);
        float dir_sign = 1.0f;
        if (ia > ib) {
            std::swap(ia, ib);
            dir_sign = -1.0f;
        }
        ActivePairRecord rec{};
        rec.key = pair_key(ia, ib);
        rec.handle_a = pack_handle(ia, slots_[ia].generation);
        rec.handle_b = pack_handle(ib, slots_[ib].generation);
        rec.entity_a = slots_[ia].body.entity;
        rec.entity_b = slots_[ib].body.entity;
        rec.normal = s.normal * dir_sign;
        rec.point = s.point;
        rec.impulse = s.impulse;
        rec.is_trigger = s.is_trigger;
        prev_active_pairs_.push_back(rec);
    }
    auto pair_less = [](const ActivePairRecord& a, const ActivePairRecord& b) noexcept {
        if (a.key != b.key) return a.key < b.key;
        if (a.is_trigger != b.is_trigger) return !a.is_trigger && b.is_trigger;
        if (a.handle_a != b.handle_a) return a.handle_a < b.handle_a;
        return a.handle_b < b.handle_b;
    };
    std::sort(prev_active_pairs_.begin(), prev_active_pairs_.end(), pair_less);
    if (prev_active_pairs_.size() > 1u) {
        size_t write = 0u;
        for (size_t i = 1u; i < prev_active_pairs_.size(); ++i) {
            if (prev_active_pairs_[i].key == prev_active_pairs_[write].key &&
                prev_active_pairs_[i].is_trigger == prev_active_pairs_[write].is_trigger &&
                prev_active_pairs_[i].handle_a == prev_active_pairs_[write].handle_a &&
                prev_active_pairs_[i].handle_b == prev_active_pairs_[write].handle_b) {
                continue;
            }
            ++write;
            if (write != i) {
                prev_active_pairs_[write] = prev_active_pairs_[i];
            }
        }
        prev_active_pairs_.resize(write + 1u);
    }
}

void PhysicsWorld::export_joints(std::vector<JointStateSnapshot>& out) const {
    out.clear();
    out.reserve(stats_.joint_count);
    for (uint32_t j = 0u; j < joint_slots_.size(); ++j) {
        const JointSlot& js = joint_slots_[j];
        if (!js.alive) {
            continue;
        }
        const JointRecord& jr = js.joint;
        JointStateSnapshot snap{};
        snap.desc = jr.desc;
        snap.desc.body_a = (jr.idx_a != UINT32_MAX && jr.idx_a < slots_.size() && slots_[jr.idx_a].alive)
            ? pack_handle(jr.idx_a, slots_[jr.idx_a].generation)
            : kInvalidBody;
        snap.desc.body_b = (jr.idx_b != UINT32_MAX && jr.idx_b < slots_.size() && slots_[jr.idx_b].alive)
            ? pack_handle(jr.idx_b, slots_[jr.idx_b].generation)
            : kInvalidBody;
        snap.q_ref = jr.q_ref;
        snap.rest_length = jr.rest_length;
        snap.broken = jr.broken;
        for (int k = 0; k < 3; ++k) {
            snap.lambda_lin[k] = jr.lambda_lin[k];
            snap.lambda_ang[k] = jr.lambda_ang[k];
        }
        snap.lambda_limit = jr.lambda_limit;
        snap.lambda_motor = jr.lambda_motor;
        out.push_back(snap);
    }
}

void PhysicsWorld::clear_joints() noexcept {
    joint_slots_.clear();
    free_joint_indices_.clear();
    active_joint_indices_.clear();
    active_joint_rows_.clear();
    stats_.joint_count = 0u;
}

void PhysicsWorld::import_joints(std::span<const JointStateSnapshot> joints) {
    clear_joints();
    if (joints.empty()) {
        return;
    }
    for (const JointStateSnapshot& snap : joints) {
        auto preserve_q = [](Quat q) noexcept {
            const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
            if (!std::isfinite(n2) || n2 < 1e-12f) return Quat::identity();
            return (std::abs(n2 - 1.0f) > 1e-3f) ? q.normalized() : q;
        };
        const Quat restored_q = preserve_q(snap.q_ref);
        JointDesc d = snap.desc;
        d.use_current_relative_rotation = false;
        d.reference_rotation = restored_q;
        d.rest_length = snap.rest_length;
        // Never wake bodies during snapshot restoration: preserves sleeping bodies,
        // touching sleeping BVH neighbors, awake_count/sleeping_count stats, and
        // settling bodies' sleep_timer bit-for-bit.
        const JointHandle jh = create_joint_internal(d, /*wake_bodies=*/false);
        const int32_t jidx = resolve_joint_index(jh);
        if (jidx < 0) {
            continue;
        }
        JointRecord& jr = joint_slots_[static_cast<uint32_t>(jidx)].joint;
        jr.q_ref = restored_q;
        jr.rest_length = snap.rest_length;
        jr.broken = snap.broken;
        for (int k = 0; k < 3; ++k) {
            jr.lambda_lin[k] = snap.lambda_lin[k];
            jr.lambda_ang[k] = snap.lambda_ang[k];
        }
        jr.lambda_limit = snap.lambda_limit;
        jr.lambda_motor = snap.lambda_motor;
    }
}

void PhysicsWorld::clear_contact_cache() noexcept {
    cache_prev_.reset_fast();
    cache_curr_.reset_fast();
    prev_active_pairs_.clear();
    curr_active_pairs_.clear();
    pending_destroy_exits_.clear();
    last_step_events_.clear();
}

void PhysicsWorld::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }

    for (BodySlot& slot : slots_) {
        if (!slot.alive) {
            continue;
        }
        Body& b = slot.body;
        b.position += local_shift;
        b.last_synced_pos = Float3{
            b.last_synced_pos.x + local_shift.x,
            b.last_synced_pos.y + local_shift.y,
            b.last_synced_pos.z + local_shift.z
        };
        if (b.collider.type != ecs::ShapeType::Plane && !b.tight_aabb.is_empty()) {
            b.tight_aabb.min += local_shift;
            b.tight_aabb.max += local_shift;
        }
    }

    bvh_.rebase_origin(local_shift);

    for (JointSlot& js : joint_slots_) {
        if (!js.alive) {
            continue;
        }
        // Static world-anchored joints (body_b == kInvalidBody) store their world anchor in local_anchor_b.
        if (js.joint.idx_b == UINT32_MAX) {
            js.joint.desc.local_anchor_b += local_shift;
        }
    }

    for (size_t i = 0u; i < cache_prev_.occ.size(); ++i) {
        if (cache_prev_.occ[i] == 0u) {
            continue;
        }
        CachedManifold& m = cache_prev_.entries[i].value;
        const uint32_t cnt = std::min(m.point_count, kMaxManifoldPoints);
        for (uint32_t p = 0u; p < cnt; ++p) {
            m.points[p].position += local_shift;
        }
    }

    for (ActivePairRecord& rec : prev_active_pairs_) {
        rec.point += local_shift;
    }
    for (ContactEvent& ev : last_step_events_) {
        ev.point += local_shift;
    }
}

RaycastHit PhysicsWorld::raycast(Vec3 origin, Vec3 dir, float max_dist) const {
    QueryFilter filter{};
    filter.include_triggers = true; // Preserve backward-compatible default raycast behavior
    return raycast_filtered(*this, origin, dir, max_dist, filter);
}

RaycastHit PhysicsWorld::raycast(Vec3 origin, Vec3 dir, float max_dist, const QueryFilter& filter) const {
    return raycast_filtered(*this, origin, dir, max_dist, filter);
}

void PhysicsWorld::overlap_shape(const ColliderShape& shape, Vec3 pos, Quat rot,
                                 const QueryFilter& filter, std::vector<OverlapHit>& out_hits) const {
    stratum::physics::overlap_shape(*this, shape, pos, rot, filter, out_hits);
}

void PhysicsWorld::overlap_shape(const ColliderShape& shape, Vec3 pos, Quat rot,
                                 const QueryFilter& filter, detail::PhysicsVector<OverlapHit>& out_hits) const {
    stratum::physics::overlap_shape(*this, shape, pos, rot, filter, out_hits);
}

SweepHit PhysicsWorld::sweep_shape(const ColliderShape& shape, Vec3 start_pos, Quat rot,
                                   Vec3 dir, float max_dist, const QueryFilter& filter) const {
    return stratum::physics::sweep_shape(*this, shape, start_pos, rot, dir, max_dist, filter);
}

PhysicsWorld::StepFrameScope::StepFrameScope(PhysicsWorld* w, float dt) noexcept
    : world(w) {
    start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count();
    world->in_step_frame_scope_ = true;
    world->last_step_events_.clear();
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
    world->in_step_frame_scope_ = false;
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
    STRATUM_PROFILE_CAT("PhysicsWorld::step_fixed", "physics");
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
    if (!in_step_frame_scope_) {
        last_step_events_.clear();
    }
    const size_t event_begin_idx = last_step_events_.size();

    const uint32_t slot_count = static_cast<uint32_t>(slots_.size());
    awake_dynamic_indices_.clear();
    kinematic_indices_.clear();
    active_manifolds_.clear();
    active_points_.clear();
    curr_active_pairs_.clear();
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
            kinematic_indices_.push_back(i);
            const bool moving = length_sq(b.linear_velocity) > 1e-10f ||
                                length_sq(b.angular_velocity) > 1e-10f;
            if (moving) {
                const AABB old_aabb = b.tight_aabb;
                const Vec3 disp = b.linear_velocity * dt;
                b.position += disp;
                b.rotation = integrate_orientation(b.rotation, b.angular_velocity, dt);
                b.dirty_to_ecs = true;
                if (b.collider.type == ecs::ShapeType::Plane) {
                    if (!b.is_trigger) {
                        wake_bodies_near_plane(b.collider, b.position, b.rotation);
                    }
                } else {
                    b.tight_aabb = compute_shape_aabb(b.collider, b.position, b.rotation);
                    if (b.bvh_node >= 0) {
                        bvh_.update(b.bvh_node, b.tight_aabb, disp);
                    }
                    if (!b.is_trigger) {
                        AABB wake_box = old_aabb;
                        wake_box.merge(b.tight_aabb);
                        wake_box.expand(0.15f);
                        wake_bodies_in_aabb(wake_box);
                    }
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

    auto process_pair = [&](uint32_t a_idx, uint32_t b_idx, bool trigger_only) {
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
        const bool pair_is_trigger = ba.is_trigger || bb.is_trigger;

        if (trigger_only && !pair_is_trigger) {
            return;
        }
        if (!pair_is_trigger) {
            if (ba.type != ecs::BodyType::Dynamic && bb.type != ecs::BodyType::Dynamic) {
                return;
            }
            if (ba.sleeping && bb.sleeping) {
                return;
            }
        } else {
            // Triggers ignore static-static pairs
            if (ba.type == ecs::BodyType::Static && bb.type == ecs::BodyType::Static) {
                return;
            }
        }

        // Collision layer/mask pair filter
        if (!layers_compatible(ba.collision_layer, ba.collision_mask,
                               bb.collision_layer, bb.collision_mask)) {
            return;
        }

        // Skip non-colliding joint pairs for solid contacts
        if (!pair_is_trigger && are_joint_non_colliding(ia, ib)) {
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

        const Vec3 contact_normal = safe_norm(cm.normal);
        const Vec3 contact_point = (cm.point_count > 0) ? cm.points[0].position : (ba.position + bb.position) * 0.5f;

        ActivePairRecord rec{};
        rec.key = pair_key(ia, ib);
        rec.handle_a = pack_handle(ia, slots_[ia].generation);
        rec.handle_b = pack_handle(ib, slots_[ib].generation);
        rec.entity_a = ba.entity;
        rec.entity_b = bb.entity;
        rec.normal = contact_normal;
        rec.point = contact_point;
        rec.impulse = 0.0f;
        rec.is_trigger = pair_is_trigger;
        const uint32_t pair_rec_idx = static_cast<uint32_t>(curr_active_pairs_.size());
        curr_active_pairs_.push_back(rec);

        // Triggers emit overlap events ONLY — no contact impulse, no position solve, no waking.
        if (pair_is_trigger) {
            return;
        }

        // Wake sleeping dynamic partner on solid contact with awake body or moving kinematic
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
        sm.pair_record_idx = pair_rec_idx;
        sm.inv_mass_a = ba.inv_mass;
        sm.inv_mass_b = bb.inv_mass;
        sm.friction = std::sqrt(std::max(ba.friction, 0.0f) * std::max(bb.friction, 0.0f));
        sm.normal = contact_normal;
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
                    const auto& old_p = cached->points[static_cast<size_t>(best_ci)];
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
                process_pair(idx, other, false);
            }
            return true;
        });

        // Test against all static/kinematic planes outside DynamicBvh with fast AABB-plane early-out
        const Vec3 box_c = query_box.center();
        const Vec3 box_e = query_box.extents();
        for (const PlaneInfo& pi : plane_infos_) {
            const float r = dot(abs(pi.normal), box_e);
            if (dot(pi.normal, box_c) - pi.d <= r) {
                process_pair(idx, pi.idx, false);
            }
        }
    }

    // Iterate over kinematic bodies for trigger overlaps (e.g. Kinematic vs Static/Sleeping triggers)
    for (uint32_t k_idx : kinematic_indices_) {
        const Body& kb = slots_[k_idx].body;
        if (kb.collider.type == ecs::ShapeType::Plane) {
            continue;
        }
        const AABB query_box = kb.tight_aabb;
        bvh_.query_aabb(query_box, [&](uint32_t other) {
            if (other == k_idx || other >= slot_count || !slots_[other].alive) {
                return true;
            }
            if (processed_awake_[other]) {
                return true; // Already tested by awake dynamic pass
            }
            if (slots_[other].body.type == ecs::BodyType::Kinematic && other < k_idx) {
                return true; // Avoid duplicate kinematic-kinematic pair
            }
            process_pair(k_idx, other, true);
            return true;
        });

        const Vec3 box_c = query_box.center();
        const Vec3 box_e = query_box.extents();
        for (const PlaneInfo& pi : plane_infos_) {
            if (pi.idx == k_idx) continue;
            const float r = dot(abs(pi.normal), box_e);
            if (dot(pi.normal, box_c) - pi.d <= r) {
                process_pair(k_idx, pi.idx, true);
            }
        }
    }

    // 2a. Canonicalize solver ordering independent of DynamicBVH tree layout or wake sequence:
    //     - Sort `awake_dynamic_indices_` canonically so integration/CCD/island order is invariant
    //     - Sort `active_manifolds_` canonically by `(idx_a, idx_b)` (using persistent identity
    //       when available) before warm-start, 8 velocity iterations, and 3 position iterations!
    auto body_canon_less = [&](uint32_t a, uint32_t b) noexcept {
        const Body& ba = slots_[a].body;
        const Body& bb = slots_[b].body;
        const bool a_has_pid = (ba.persistent_id_hi != 0ULL || ba.persistent_id_lo != 0ULL);
        const bool b_has_pid = (bb.persistent_id_hi != 0ULL || bb.persistent_id_lo != 0ULL);
        if (a_has_pid != b_has_pid) return a_has_pid;
        if (a_has_pid) {
            if (ba.persistent_id_hi != bb.persistent_id_hi) return ba.persistent_id_hi < bb.persistent_id_hi;
            if (ba.persistent_id_lo != bb.persistent_id_lo) return ba.persistent_id_lo < bb.persistent_id_lo;
        }
        const bool a_has_nm = (ba.name_hash != 0ULL);
        const bool b_has_nm = (bb.name_hash != 0ULL);
        if (a_has_nm != b_has_nm) return a_has_nm;
        if (a_has_nm && ba.name_hash != bb.name_hash) return ba.name_hash < bb.name_hash;
        // ECS-less canonical tie-breaker (invariant to body creation/slot order):
        // Static first, then shape type, then bottom-up position (y, x, z), then inverse mass.
        if (ba.type != bb.type) return static_cast<uint8_t>(ba.type) < static_cast<uint8_t>(bb.type);
        if (ba.collider.type != bb.collider.type) {
            return static_cast<uint8_t>(ba.collider.type) < static_cast<uint8_t>(bb.collider.type);
        }
        if (ba.position.y != bb.position.y) return ba.position.y < bb.position.y;
        if (ba.position.x != bb.position.x) return ba.position.x < bb.position.x;
        if (ba.position.z != bb.position.z) return ba.position.z < bb.position.z;
        if (ba.inv_mass != bb.inv_mass) return ba.inv_mass < bb.inv_mass;
        return a < b;
    };

    if (awake_dynamic_indices_.size() > 1u) {
        std::sort(awake_dynamic_indices_.begin(), awake_dynamic_indices_.end(), body_canon_less);
        size_t w = 0u;
        for (size_t r = 1u; r < awake_dynamic_indices_.size(); ++r) {
            if (awake_dynamic_indices_[r] != awake_dynamic_indices_[w]) {
                awake_dynamic_indices_[++w] = awake_dynamic_indices_[r];
            }
        }
        awake_dynamic_indices_.resize(w + 1u);
    }

    if (active_manifolds_.size() > 1u) {
        std::sort(active_manifolds_.begin(), active_manifolds_.end(),
                  [&](const SolverManifold& lhs, const SolverManifold& rhs) noexcept {
                      uint32_t la = lhs.idx_a;
                      uint32_t lb = lhs.idx_b;
                      if (body_canon_less(lb, la)) std::swap(la, lb);
                      uint32_t ra = rhs.idx_a;
                      uint32_t rb = rhs.idx_b;
                      if (body_canon_less(rb, ra)) std::swap(ra, rb);
                      if (la != ra) return body_canon_less(la, ra);
                      if (lb != rb) return body_canon_less(lb, rb);
                      if (lhs.idx_a != rhs.idx_a) return lhs.idx_a < rhs.idx_a;
                      return lhs.idx_b < rhs.idx_b;
                  });
    }

    // 2b. Prepare joints & wake joined bodies before velocity solving
    prepare_joints(dt);

    SolverVel* const vels = solver_vels_.data();
    SolverPseudo* const pseudos = solver_pseudos_.data();
    SolverPoint* const pts = active_points_.data();

    // 3. Warm-start impulses (contacts + joints)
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
    warm_start_joints();

    // 4. Sequential Impulse velocity solver (8 iterations: contacts + joints)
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

        solve_joints_velocity();
    }

    // Check joint breakage after final velocity iteration
    evaluate_joint_breakage(dt);

    // Record solved normal impulse totals onto contact event pair records
    for (const SolverManifold& sm : active_manifolds_) {
        if (sm.pair_record_idx < curr_active_pairs_.size()) {
            float total_n_imp = 0.0f;
            for (uint32_t pi = 0; pi < sm.point_count; ++pi) {
                total_n_imp += pts[sm.point_offset + pi].normal_impulse;
            }
            curr_active_pairs_[sm.pair_record_idx].impulse = total_n_imp;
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

    // 6. Integrate positions & orientations (with Swept CCD for fast CCD-enabled bodies), update BVH
    for (uint32_t idx : awake_dynamic_indices_) {
        Body& b = slots_[idx].body;
        const SolverVel& sv = vels[idx];
        const SolverPseudo& sp = pseudos[idx];
        b.linear_velocity = sv.v;
        b.angular_velocity = sv.w;
        const Vec3 total_v = sv.v + sp.pv;
        const Vec3 total_w = sv.w + sp.pw;
        Vec3 disp = total_v * dt;

        if (b.enable_ccd && !b.is_trigger && b.collider.type != ecs::ShapeType::Plane) {
            const float disp_len = length(disp);
            const float min_r = min_shape_radius(b.collider);
            if (disp_len > 0.5f * min_r) {
                const Vec3 unit_dir = disp / disp_len;
                QueryFilter ccd_filter{};
                ccd_filter.layer_mask = b.collision_mask;
                ccd_filter.query_layer = b.collision_layer;
                ccd_filter.ignore_body = pack_handle(idx, slots_[idx].generation);
                ccd_filter.include_triggers = false;
                ccd_filter.respect_joint_non_colliding = true;

                const SweepHit hit = sweep_shape(b.collider, b.position, b.rotation,
                                                 unit_dir, disp_len, ccd_filter);
                if (hit.hit && !hit.started_overlapping) {
                    const int32_t hit_idx_i = resolve_index(hit.body_handle);
                    if (hit_idx_i >= 0) {
                        const uint32_t hit_idx = static_cast<uint32_t>(hit_idx_i);
                        Body& other = slots_[hit_idx].body;
                        const float safe_d = std::max(0.0f, hit.distance - 1e-3f);
                        disp = unit_dir * safe_d;

                        // Resolve impact impulse along outward normal of hit body
                        const Vec3 n = safe_norm(hit.normal, -unit_dir);
                        const Vec3 v_rel = b.linear_velocity - other.linear_velocity;
                        const float vn = dot(v_rel, n);
                        float imp_mag = 0.0f;
                        if (vn < 0.0f) {
                            const float e = std::max(b.restitution, other.restitution);
                            const float inv_m_sum = b.inv_mass + other.inv_mass;
                            if (inv_m_sum > 1e-12f) {
                                imp_mag = -(1.0f + e) * vn / inv_m_sum;
                                b.linear_velocity += n * (imp_mag * b.inv_mass);
                                if (other.type == ecs::BodyType::Dynamic) {
                                    wake_index(hit_idx);
                                    other.linear_velocity -= n * (imp_mag * other.inv_mass);
                                    if (hit_idx < solver_vels_.size()) {
                                        vels[hit_idx].v = other.linear_velocity;
                                    }
                                    other.dirty_to_ecs = true;
                                }

                                // Tangential friction impulse
                                const Vec3 vt = (b.linear_velocity - other.linear_velocity) -
                                                n * dot(b.linear_velocity - other.linear_velocity, n);
                                const float vt_len = length(vt);
                                const float mu = std::sqrt(std::max(b.friction, 0.0f) *
                                                           std::max(other.friction, 0.0f));
                                if (vt_len > 1e-5f && mu > 0.0f) {
                                    const Vec3 t_dir = vt / vt_len;
                                    const float jt = std::min(vt_len / inv_m_sum, mu * imp_mag);
                                    b.linear_velocity -= t_dir * (jt * b.inv_mass);
                                    if (other.type == ecs::BodyType::Dynamic) {
                                        other.linear_velocity += t_dir * (jt * other.inv_mass);
                                        if (hit_idx < solver_vels_.size()) {
                                            vels[hit_idx].v = other.linear_velocity;
                                        }
                                    }
                                }
                            }
                        }

                        // Record CCD contact event pair
                        const uint32_t ia = std::min(idx, hit_idx);
                        const uint32_t ib = std::max(idx, hit_idx);
                        const uint64_t key = pair_key(ia, ib);
                        bool updated = false;
                        for (ActivePairRecord& rec : curr_active_pairs_) {
                            if (rec.key == key && !rec.is_trigger) {
                                rec.impulse += imp_mag;
                                updated = true;
                                break;
                            }
                        }
                        if (!updated) {
                            ActivePairRecord rec{};
                            rec.key = key;
                            rec.handle_a = pack_handle(ia, slots_[ia].generation);
                            rec.handle_b = pack_handle(ib, slots_[ib].generation);
                            rec.entity_a = slots_[ia].body.entity;
                            rec.entity_b = slots_[ib].body.entity;
                            // Normal points from ia toward ib
                            rec.normal = (ia == idx) ? -n : n;
                            rec.point = hit.point;
                            rec.impulse = imp_mag;
                            rec.is_trigger = false;
                            curr_active_pairs_.push_back(rec);
                        }
                    }
                }
            }
        }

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

    // 9. Preserve surviving sleeping/static active pairs, emit Enter/Stay/Exit events, fire callbacks
    finalize_contact_events_and_callbacks(event_begin_idx);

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
    uint32_t trigger_pair_cnt = 0;
    for (const ActivePairRecord& rec : prev_active_pairs_) {
        if (rec.is_trigger) {
            ++trigger_pair_cnt;
        }
    }
    stats_.body_count = total_alive;
    stats_.awake_count = awake_cnt;
    stats_.sleeping_count = final_sleep_cnt;
    stats_.active_contacts = contact_point_total;
    stats_.active_triggers = trigger_pair_cnt;
}

void PhysicsWorld::finalize_contact_events_and_callbacks(size_t event_begin_idx) {
    // Sort & deduplicate curr_active_pairs_ by (key, is_trigger)
    auto pair_less = [](const ActivePairRecord& a, const ActivePairRecord& b) noexcept {
        if (a.key != b.key) return a.key < b.key;
        if (a.is_trigger != b.is_trigger) return !a.is_trigger && b.is_trigger;
        if (a.handle_a != b.handle_a) return a.handle_a < b.handle_a;
        return a.handle_b < b.handle_b;
    };

    std::sort(curr_active_pairs_.begin(), curr_active_pairs_.end(), pair_less);
    if (curr_active_pairs_.size() > 1) {
        size_t write = 0;
        for (size_t i = 1; i < curr_active_pairs_.size(); ++i) {
            if (curr_active_pairs_[i].key == curr_active_pairs_[write].key &&
                curr_active_pairs_[i].is_trigger == curr_active_pairs_[write].is_trigger &&
                curr_active_pairs_[i].handle_a == curr_active_pairs_[write].handle_a &&
                curr_active_pairs_[i].handle_b == curr_active_pairs_[write].handle_b) {
                curr_active_pairs_[write].impulse =
                    std::max(curr_active_pairs_[write].impulse, curr_active_pairs_[i].impulse);
            } else {
                ++write;
                if (write != i) {
                    curr_active_pairs_[write] = curr_active_pairs_[i];
                }
            }
        }
        curr_active_pairs_.resize(write + 1);
    }

    // Re-verify any previously active pair that wasn't visited this substep (e.g. sleeping bodies
    // still resting on the floor or sitting inside a trigger volume) so they emit Stay instead of Exit.
    const size_t initial_curr_size = curr_active_pairs_.size();
    bool appended_sleeping = false;
    for (const ActivePairRecord& prev : prev_active_pairs_) {
        const int32_t ia_i = resolve_index(prev.handle_a);
        const int32_t ib_i = resolve_index(prev.handle_b);
        if (ia_i < 0 || ib_i < 0) {
            continue;
        }
        const uint32_t ia = static_cast<uint32_t>(ia_i);
        const uint32_t ib = static_cast<uint32_t>(ib_i);
        const Body& ba = slots_[ia].body;
        const Body& bb = slots_[ib].body;
        const bool pair_is_trigger = ba.is_trigger || bb.is_trigger;
        if (pair_is_trigger != prev.is_trigger) {
            continue;
        }
        // Only check pairs where neither body was an awake dynamic body (awake pairs were already tested)
        if ((ia < processed_awake_.size() && processed_awake_[ia]) ||
            (ib < processed_awake_.size() && processed_awake_[ib])) {
            continue;
        }
        // Check if already in curr_active_pairs_
        const auto it = std::lower_bound(
            curr_active_pairs_.begin(),
            curr_active_pairs_.begin() + static_cast<std::ptrdiff_t>(initial_curr_size),
            prev, pair_less);
        if (it != curr_active_pairs_.begin() + static_cast<std::ptrdiff_t>(initial_curr_size) &&
            it->key == prev.key && it->is_trigger == prev.is_trigger &&
            it->handle_a == prev.handle_a && it->handle_b == prev.handle_b) {
            continue;
        }
        if (!layers_compatible(ba.collision_layer, ba.collision_mask,
                               bb.collision_layer, bb.collision_mask)) {
            continue;
        }
        if (!pair_is_trigger && are_joint_non_colliding(ia, ib)) {
            continue;
        }

        const bool both_stationary =
            (ba.type == ecs::BodyType::Static || (ba.type == ecs::BodyType::Dynamic && ba.sleeping)) &&
            (bb.type == ecs::BodyType::Static || (bb.type == ecs::BodyType::Dynamic && bb.sleeping));

        bool still_touching = false;
        Vec3 keep_normal = prev.normal;
        Vec3 keep_point = prev.point;

        if (both_stationary) {
            // Stationary sleeping/static pair: allow tiny contact-slop tolerance (1 cm) so a resting
            // body transitioning to sleep does not spuriously emit Exit due to position-solver slop.
            constexpr float kSleepSlop = 0.01f;
            if (ba.collider.type != ecs::ShapeType::Plane && bb.collider.type != ecs::ShapeType::Plane) {
                AABB ea = ba.tight_aabb;
                ea.expand(kSleepSlop);
                still_touching = ea.intersects(bb.tight_aabb);
            } else if (ba.collider.type == ecs::ShapeType::Plane && bb.collider.type != ecs::ShapeType::Plane) {
                Vec3 pn{};
                float pd = 0.0f;
                compute_world_plane(ba.collider, ba.position, ba.rotation, pn, pd);
                const float r = dot(abs(pn), bb.tight_aabb.extents()) + kSleepSlop;
                still_touching = (dot(pn, bb.tight_aabb.center()) - pd <= r);
            } else if (bb.collider.type == ecs::ShapeType::Plane && ba.collider.type != ecs::ShapeType::Plane) {
                Vec3 pn{};
                float pd = 0.0f;
                compute_world_plane(bb.collider, bb.position, bb.rotation, pn, pd);
                const float r = dot(abs(pn), ba.tight_aabb.extents()) + kSleepSlop;
                still_touching = (dot(pn, ba.tight_aabb.center()) - pd <= r);
            }
        } else {
            if (ba.collider.type != ecs::ShapeType::Plane && bb.collider.type != ecs::ShapeType::Plane) {
                if (!ba.tight_aabb.intersects(bb.tight_aabb)) {
                    continue;
                }
            }
            ContactManifold cm{};
            if (compute_contact_manifold(ba.collider, ba.position, ba.rotation,
                                          bb.collider, bb.position, bb.rotation, cm)) {
                still_touching = true;
                keep_normal = safe_norm(cm.normal);
                keep_point = (cm.point_count > 0) ? cm.points[0].position : prev.point;
            }
        }

        if (!still_touching) {
            continue;
        }
        ActivePairRecord keep = prev;
        keep.normal = keep_normal;
        keep.point = keep_point;
        keep.impulse = 0.0f;
        curr_active_pairs_.push_back(keep);
        appended_sleeping = true;
    }

    if (appended_sleeping) {
        std::sort(curr_active_pairs_.begin(), curr_active_pairs_.end(), pair_less);
    }

    // Drain any destroy_body Exit events deterministically first
    if (!pending_destroy_exits_.empty()) {
        std::sort(pending_destroy_exits_.begin(), pending_destroy_exits_.end(),
                  [](const ContactEvent& a, const ContactEvent& b) noexcept {
                      if (a.body_a != b.body_a) return a.body_a < b.body_a;
                      if (a.body_b != b.body_b) return a.body_b < b.body_b;
                      return !a.is_trigger && b.is_trigger;
                  });
        for (const ContactEvent& ev : pending_destroy_exits_) {
            last_step_events_.push_back(ev);
        }
        pending_destroy_exits_.clear();
    }

    auto emit_pair_event = [&](ContactEventType type, const ActivePairRecord& rec) {
        ContactEvent ev{};
        ev.type = type;
        ev.body_a = rec.handle_a;
        ev.body_b = rec.handle_b;
        ev.entity_a = rec.entity_a;
        ev.entity_b = rec.entity_b;
        ev.normal = rec.normal;
        ev.point = rec.point;
        ev.impulse = (type == ContactEventType::Exit) ? 0.0f : rec.impulse;
        ev.is_trigger = rec.is_trigger;
        last_step_events_.push_back(ev);
    };

    // O(N + M) sorted diff between prev_active_pairs_ and curr_active_pairs_
    size_t pi = 0;
    size_t ci = 0;
    while (pi < prev_active_pairs_.size() && ci < curr_active_pairs_.size()) {
        const ActivePairRecord& p = prev_active_pairs_[pi];
        const ActivePairRecord& c = curr_active_pairs_[ci];
        if (pair_less(p, c)) {
            emit_pair_event(ContactEventType::Exit, p);
            ++pi;
        } else if (pair_less(c, p)) {
            emit_pair_event(ContactEventType::Enter, c);
            ++ci;
        } else {
            emit_pair_event(ContactEventType::Stay, c);
            ++pi;
            ++ci;
        }
    }
    while (pi < prev_active_pairs_.size()) {
        emit_pair_event(ContactEventType::Exit, prev_active_pairs_[pi++]);
    }
    while (ci < curr_active_pairs_.size()) {
        emit_pair_event(ContactEventType::Enter, curr_active_pairs_[ci++]);
    }

    std::swap(prev_active_pairs_, curr_active_pairs_);

    // Fire optional user callbacks by value so callbacks may safely mutate the world
    if (collision_callback_ || trigger_callback_) {
        const size_t event_end_idx = last_step_events_.size();
        for (size_t ei = event_begin_idx; ei < event_end_idx; ++ei) {
            const ContactEvent ev = last_step_events_[ei];
            if (ev.is_trigger) {
                if (trigger_callback_) {
                    trigger_callback_(ev);
                }
            } else {
                if (collision_callback_) {
                    collision_callback_(ev);
                }
            }
        }
    }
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

    // Unite bodies coupled by unbroken joints and prevent sleeping while a motor is actively driving
    for (uint32_t j_idx : active_joint_indices_) {
        const JointRecord& jr = joint_slots_[j_idx].joint;
        if (jr.broken) {
            continue;
        }
        const bool active_motor = jr.desc.enable_motor &&
                                  std::abs(jr.desc.motor_target_velocity) > 1e-4f &&
                                  jr.desc.max_motor_force > 0.0f;
        const bool a_awake = (jr.idx_a != UINT32_MAX && jr.idx_a < slot_count && island_has_awake_[jr.idx_a]);
        const bool b_awake = (jr.idx_b != UINT32_MAX && jr.idx_b < slot_count && island_has_awake_[jr.idx_b]);
        if (a_awake && b_awake) {
            uf_unite(jr.idx_a, jr.idx_b);
        }
        if (active_motor) {
            if (a_awake) {
                slots_[jr.idx_a].body.sleep_timer = 0.0f;
                island_min_timer_[uf_find(jr.idx_a)] = 0.0f;
            }
            if (b_awake) {
                slots_[jr.idx_b].body.sleep_timer = 0.0f;
                island_min_timer_[uf_find(jr.idx_b)] = 0.0f;
            }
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

    auto extract_identity = [&](ecs::Entity e, uint64_t& out_hi, uint64_t& out_lo, uint64_t& out_nh) noexcept {
        out_hi = 0ULL;
        out_lo = 0ULL;
        out_nh = 0ULL;
        if (const auto* pid = world.get<ecs::PersistentIdComponent>(e); pid && pid->is_valid()) {
            out_hi = pid->hi;
            out_lo = pid->lo;
        }
        if (const auto* nc = world.get<ecs::NameComponent>(e); nc && !nc->view().empty()) {
            if (out_hi == 0ULL && out_lo == 0ULL) {
                derive_dynamic_persistent_id(nc->view(), out_hi, out_lo);
            }
            uint64_t h = 14695981039346656037ULL;
            for (char ch : nc->view()) {
                h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
                h *= 1099511628211ULL;
            }
            out_nh = (h == 0ULL) ? 1ULL : h;
        }
    };

    struct PendingBodySync {
        ecs::Entity entity = ecs::Entity::null();
        uint64_t pid_hi = 0ULL;
        uint64_t pid_lo = 0ULL;
        uint64_t name_hash = 0ULL;
    };
    std::vector<PendingBodySync> sync_order;
    sync_order.reserve(world.alive_count());
    world.each<ecs::TransformComponent, ecs::RigidBodyDescComponent, ecs::ColliderDescComponent>(
        [&](ecs::Entity e,
            const ecs::TransformComponent&,
            const ecs::RigidBodyDescComponent&,
            const ecs::ColliderDescComponent&) {
            PendingBodySync item{};
            item.entity = e;
            extract_identity(e, item.pid_hi, item.pid_lo, item.name_hash);
            sync_order.push_back(item);
        });
    std::sort(sync_order.begin(), sync_order.end(),
              [](const PendingBodySync& a, const PendingBodySync& b) noexcept {
                  const bool a_pid = (a.pid_hi != 0ULL || a.pid_lo != 0ULL);
                  const bool b_pid = (b.pid_hi != 0ULL || b.pid_lo != 0ULL);
                  if (a_pid != b_pid) return a_pid;
                  if (a_pid) {
                      if (a.pid_hi != b.pid_hi) return a.pid_hi < b.pid_hi;
                      if (a.pid_lo != b.pid_lo) return a.pid_lo < b.pid_lo;
                  }
                  if (a.name_hash != b.name_hash) return a.name_hash < b.name_hash;
                  if (a.entity.index != b.entity.index) return a.entity.index < b.entity.index;
                  return a.entity.generation < b.entity.generation;
              });

    for (const PendingBodySync& item : sync_order) {
        const ecs::Entity e = item.entity;
        auto* tf_p = world.get<ecs::TransformComponent>(e);
        auto* rb_p = world.get<ecs::RigidBodyDescComponent>(e);
        const auto* col_p = world.get<ecs::ColliderDescComponent>(e);
        if (!tf_p || !rb_p || !col_p) continue;
        ecs::TransformComponent& tf = *tf_p;
        ecs::RigidBodyDescComponent& rb = *rb_p;
        const ecs::ColliderDescComponent& col = *col_p;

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
            desc.collision_layer = col.collision_layer;
            desc.collision_mask = col.collision_mask;
            desc.is_trigger = col.is_trigger;
            desc.enable_ccd = col.enable_ccd;
            desc.entity = e;

            rb.body_handle = create_body(desc);
            idx = resolve_index(rb.body_handle);
            Body& b = slots_[static_cast<uint32_t>(idx)].body;
            b.persistent_id_hi = item.pid_hi;
            b.persistent_id_lo = item.pid_lo;
            b.name_hash = item.name_hash;
            b.sync_epoch = epoch;
            b.last_synced_pos = tf.position;
            b.last_synced_rot = tf.rotation;
            b.last_synced_lin_vel = rb.linear_velocity;
            b.last_synced_ang_vel = rb.angular_velocity;
            continue;
        }

        Body& b = slots_[static_cast<uint32_t>(idx)].body;
        b.persistent_id_hi = item.pid_hi;
        b.persistent_id_lo = item.pid_lo;
        b.name_hash = item.name_hash;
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
            const uint32_t uid = static_cast<uint32_t>(idx);
            wake_body_or_neighbors(uid);
            const bool was_plane = (b.collider.type == ecs::ShapeType::Plane);
            const bool is_plane = (shape.type == ecs::ShapeType::Plane);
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
            cache_prev_.invalidate_body(uid);
            wake_body_or_neighbors(uid);
        }

        // Update material/type parameters if changed
        if (b.type != rb.type || b.mass != rb.mass) {
            b.type = rb.type;
            b.mass = rb.mass;
            compute_mass_properties(b);
            wake_body_or_neighbors(static_cast<uint32_t>(idx));
        }
        b.restitution = std::clamp(rb.restitution, 0.0f, 1.0f);
        b.friction = std::max(rb.friction, 0.0f);
        b.linear_damping = std::max(rb.linear_damping, 0.0f);
        b.angular_damping = std::max(rb.angular_damping, 0.0f);
        if (b.collision_layer != col.collision_layer ||
            b.collision_mask != col.collision_mask ||
            b.is_trigger != col.is_trigger ||
            b.enable_ccd != col.enable_ccd) {
            const bool filter_or_trigger_changed =
                (b.collision_layer != col.collision_layer) ||
                (b.collision_mask != col.collision_mask) ||
                (b.is_trigger != col.is_trigger);
            b.collision_layer = col.collision_layer;
            b.collision_mask = col.collision_mask;
            b.is_trigger = col.is_trigger;
            b.enable_ccd = col.enable_ccd;
            if (filter_or_trigger_changed) {
                cache_prev_.invalidate_body(static_cast<uint32_t>(idx));
                wake_body_or_neighbors(static_cast<uint32_t>(idx));
            }
        }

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

    // Sync TerrainComponent heightfield colliders (static 1-BVH-node heightfield bodies)
    world.each<ecs::TransformComponent, ecs::TerrainComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, ecs::TerrainComponent& tc) {
            auto hf = terrain::terrain_data_from_component(tc);
            if (!tc.enable_collider || !hf || !hf->is_valid()) {
                if (tc.physics_body_handle != UINT32_MAX) {
                    destroy_body(tc.physics_body_handle);
                    tc.physics_body_handle = UINT32_MAX;
                    tc.synced_physics_revision = 0u;
                }
                return;
            }

            uint64_t t_hi = 0ULL, t_lo = 0ULL, t_nh = 0ULL;
            extract_identity(e, t_hi, t_lo, t_nh);

            const Vec3 ecs_pos(tf.position);
            int32_t idx = resolve_index(tc.physics_body_handle);
            if (idx >= 0 && slots_[static_cast<uint32_t>(idx)].body.entity != e) {
                idx = -1;
            }

            if (idx < 0) {
                BodyDesc desc{};
                desc.type = ecs::BodyType::Static;
                desc.collider = ColliderShape::heightfield_shape(hf);
                desc.position = ecs_pos;
                desc.rotation = Quat::identity();
                desc.mass = 0.0f;
                desc.restitution = 0.15f;
                desc.friction = 0.75f;
                desc.collision_layer = 1u;
                desc.collision_mask = 0xFFFFFFFFu;
                desc.entity = e;

                tc.physics_body_handle = create_body(desc);
                tc.synced_physics_revision = hf->revision();
                idx = resolve_index(tc.physics_body_handle);
                Body& b = slots_[static_cast<uint32_t>(idx)].body;
                b.persistent_id_hi = t_hi;
                b.persistent_id_lo = t_lo;
                b.name_hash = t_nh;
                b.sync_epoch = epoch;
                b.last_synced_pos = tf.position;
                b.last_synced_rot = Quat::identity();
                return;
            }

            Body& b = slots_[static_cast<uint32_t>(idx)].body;
            b.persistent_id_hi = t_hi;
            b.persistent_id_lo = t_lo;
            b.name_hash = t_nh;
            b.sync_epoch = epoch;

            bool needs_refresh = (b.collider.heightfield.get() != hf.get()) ||
                                 (tc.synced_physics_revision != hf->revision());
            if (b.collider.heightfield.get() != hf.get()) {
                b.collider = ColliderShape::heightfield_shape(hf);
            }
            if (tf.position != b.last_synced_pos) {
                set_body_transform(tc.physics_body_handle, ecs_pos, Quat::identity());
                b.last_synced_pos = tf.position;
            }
            if (needs_refresh) {
                refresh_heightfield_body(tc.physics_body_handle, nullptr);
                tc.synced_physics_revision = hf->revision();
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
                if (b.entity != entities[i] ||
                    (b.type != ecs::BodyType::Dynamic && b.type != ecs::BodyType::Kinematic) ||
                    !b.dirty_to_ecs) {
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
    joint_slots_.clear();
    free_joint_indices_.clear();
    active_joint_indices_.clear();
    active_joint_rows_.clear();
    active_manifolds_.clear();
    active_points_.clear();
    solver_vels_.clear();
    solver_pseudos_.clear();
    cache_prev_.clear_all();
    cache_curr_.clear_all();
    prev_active_pairs_.clear();
    curr_active_pairs_.clear();
    pending_destroy_exits_.clear();
    last_step_events_.clear();
    collision_callback_ = {};
    trigger_callback_ = {};
    awake_dynamic_indices_.clear();
    kinematic_indices_.clear();
    plane_infos_.clear();
    query_scratch_.clear();
    wake_queue_.clear();
    wake_visited_.clear();
    uf_parent_.clear();
    island_min_timer_.clear();
    island_has_awake_.clear();
    processed_awake_.clear();
    recycled_body_count_ = 0ULL;
    generation_wrap_count_ = 0ULL;
    accumulator_ = 0.0;
    set_rng_seed(0ULL);
    sync_epoch_ = 0;
    in_fixed_step_ = false;
    in_step_frame_scope_ = false;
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

    auto mix_u64 = [&](uint64_t v) noexcept {
        for (unsigned s = 0u; s < 64u; s += 8u) {
            mix_u8(static_cast<uint8_t>((v >> s) & 0xFFu));
        }
    };

    mix_vec3(gravity_);

    // Canonical persistent-identity sorting and hashing (slot-index independent when
    // PersistentIdComponent or NameComponent is bound; falls back to slot index for ECS-less tests).
    struct BodyKey {
        uint8_t kind = 2u; // 0 = persistent_id, 1 = name_hash, 2 = slot_index
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint32_t slot = 0u;
    };
    auto make_body_key = [&](uint32_t idx) noexcept -> BodyKey {
        BodyKey bk{};
        bk.slot = idx;
        if (idx < slots_.size() && slots_[idx].alive) {
            const Body& b = slots_[idx].body;
            if (b.persistent_id_hi != 0ULL || b.persistent_id_lo != 0ULL) {
                bk.kind = 0u;
                bk.k0 = b.persistent_id_hi;
                bk.k1 = b.persistent_id_lo;
            } else if (b.name_hash != 0ULL) {
                bk.kind = 1u;
                bk.k0 = b.name_hash;
            } else {
                bk.kind = 2u;
                bk.k0 = idx;
            }
        } else {
            bk.kind = 3u;
            bk.k0 = idx;
        }
        return bk;
    };
    auto key_less = [](const BodyKey& a, const BodyKey& b) noexcept {
        if (a.kind != b.kind) return a.kind < b.kind;
        if (a.k0 != b.k0) return a.k0 < b.k0;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        return a.slot < b.slot;
    };
    auto mix_body_key = [&](const BodyKey& bk) noexcept {
        mix_u8(bk.kind);
        mix_u64(bk.k0);
        if (bk.kind == 0u) {
            mix_u64(bk.k1);
        }
    };

    try {
        std::vector<BodyKey> alive_bodies;
        alive_bodies.reserve(slots_.size());
        for (uint32_t i = 0u; i < static_cast<uint32_t>(slots_.size()); ++i) {
            if (slots_[i].alive) {
                alive_bodies.push_back(make_body_key(i));
            }
        }
        std::sort(alive_bodies.begin(), alive_bodies.end(), key_less);

        mix_u32(static_cast<uint32_t>(alive_bodies.size()));
        for (const BodyKey& bk : alive_bodies) {
            const Body& b = slots_[bk.slot].body;
            mix_body_key(bk);
            mix_u8(static_cast<uint8_t>(b.type));
            mix_vec3(b.position);
            mix_quat(b.rotation);
            mix_vec3(b.linear_velocity);
            mix_vec3(b.angular_velocity);
            mix_u8(b.sleeping ? 1u : 0u);
            mix_f32(b.sleep_timer);
            if (b.collider.type == ecs::ShapeType::Heightfield && b.collider.heightfield) {
                mix_u32(b.collider.heightfield->width());
                mix_u32(b.collider.heightfield->depth());
                mix_u64(b.collider.heightfield->revision());
            }
        }

        struct JointHashItem {
            BodyKey ka{};
            BodyKey kb{};
            uint8_t type = 0u;
            uint32_t slot = 0u;
        };
        std::vector<JointHashItem> alive_joints;
        alive_joints.reserve(joint_slots_.size());
        for (uint32_t j = 0u; j < static_cast<uint32_t>(joint_slots_.size()); ++j) {
            const JointSlot& js = joint_slots_[j];
            if (!js.alive) continue;
            JointHashItem ji{};
            ji.ka = make_body_key(js.joint.idx_a);
            ji.kb = make_body_key(js.joint.idx_b);
            ji.type = static_cast<uint8_t>(js.joint.desc.type);
            ji.slot = j;
            alive_joints.push_back(ji);
        }
        std::sort(alive_joints.begin(), alive_joints.end(),
                  [&](const JointHashItem& a, const JointHashItem& b) noexcept {
                      if (key_less(a.ka, b.ka)) return true;
                      if (key_less(b.ka, a.ka)) return false;
                      if (key_less(a.kb, b.kb)) return true;
                      if (key_less(b.kb, a.kb)) return false;
                      if (a.type != b.type) return a.type < b.type;
                      return a.slot < b.slot;
                  });

        mix_u32(static_cast<uint32_t>(alive_joints.size()));
        for (const JointHashItem& ji : alive_joints) {
            const JointRecord& jr = joint_slots_[ji.slot].joint;
            mix_body_key(ji.ka);
            mix_body_key(ji.kb);
            mix_u8(ji.type);
            mix_u8(jr.broken ? 1u : 0u);
            mix_f32(jr.rest_length);
            mix_quat(jr.q_ref);
            for (int k = 0; k < 3; ++k) {
                mix_f32(jr.lambda_lin[k]);
                mix_f32(jr.lambda_ang[k]);
            }
            mix_f32(jr.lambda_limit);
            mix_f32(jr.lambda_motor);
        }
    } catch (...) {
    }
    return h;
}

} // namespace stratum::physics
