#include "stratum/network/lag_compensation.hpp"

#include "stratum/ecs/components.hpp"
#include "stratum/physics/physics_world.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stratum::network {

namespace {

Vec3 safe_normalize(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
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
        t = 0.0f;
    }
    if (t > max_t) {
        return false;
    }
    out_t = t;
    out_normal = safe_normalize((origin + dir * t) - center, -dir);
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
    out_normal = safe_normalize(rot.rotate(n_local), -dir);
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
                    best_n_local = safe_normalize(Vec3(lo.x + ld.x * t, 0.0f, lo.z + ld.z * t));
                    hit = true;
                }
            }
        }
    }

    for (int cap = 0; cap < 2; ++cap) {
        const float cy = (cap == 0) ? -half_height : half_height;
        float ct = 0.0f;
        Vec3 cn;
        if (ray_sphere(lo, ld, std::min(max_t, best_t), Vec3(0.0f, cy, 0.0f), radius, ct, cn)) {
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
    out_normal = safe_normalize(rot.rotate(best_n_local), -dir);
    return true;
}

bool ray_plane(Vec3 origin, Vec3 dir, float max_t, const physics::ColliderShape& shape,
               Vec3 pos, Quat rot, float& out_t, Vec3& out_normal) noexcept {
    Vec3 n;
    float d = 0.0f;
    physics::compute_world_plane(shape, pos, rot, n, d);
    const float denom = dot(n, dir);
    if (std::abs(denom) <= 1e-8f) {
        return false;
    }
    const float t = (d - dot(n, origin)) / denom;
    if (t < 0.0f || t > max_t) {
        return false;
    }
    out_t = t;
    out_normal = (denom < 0.0f) ? n : -n;
    return true;
}

bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_finite_quat(Quat q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

bool is_finite_collider(const physics::ColliderShape& shape) noexcept {
    switch (shape.type) {
        case ecs::ShapeType::Sphere:
            return std::isfinite(shape.radius) && shape.radius >= 0.0f;
        case ecs::ShapeType::Box:
            return is_finite_vec3(shape.half_extents) &&
                   shape.half_extents.x >= 0.0f && shape.half_extents.y >= 0.0f && shape.half_extents.z >= 0.0f;
        case ecs::ShapeType::Capsule:
            return std::isfinite(shape.radius) && shape.radius >= 0.0f &&
                   std::isfinite(shape.half_height) && shape.half_height >= 0.0f;
        case ecs::ShapeType::Plane:
            return is_finite_vec3(shape.plane_normal) && std::isfinite(shape.plane_offset);
        case ecs::ShapeType::Heightfield:
            return true;
    }
    return false;
}

bool ray_shape(Vec3 origin, Vec3 dir, float max_t,
               const physics::ColliderShape& shape, Vec3 pos, Quat rot,
               float inflate_radius,
               float& out_t, Vec3& out_normal) noexcept {
    if (!is_finite_vec3(origin) || !is_finite_vec3(dir) || !is_finite_vec3(pos) ||
        !is_finite_quat(rot) || !std::isfinite(max_t) || !std::isfinite(inflate_radius) ||
        !is_finite_collider(shape)) {
        return false;
    }
    const float pad = std::max(0.0f, inflate_radius);
    bool hit = false;
    switch (shape.type) {
        case ecs::ShapeType::Sphere:
            hit = ray_sphere(origin, dir, max_t, pos, shape.radius + pad, out_t, out_normal);
            break;
        case ecs::ShapeType::Box:
            hit = ray_box(origin, dir, max_t, pos, rot,
                          Vec3(shape.half_extents.x + pad,
                               shape.half_extents.y + pad,
                               shape.half_extents.z + pad),
                          out_t, out_normal);
            break;
        case ecs::ShapeType::Capsule:
            hit = ray_capsule(origin, dir, max_t, pos, rot,
                              shape.radius + pad, shape.half_height, out_t, out_normal);
            break;
        case ecs::ShapeType::Plane:
            hit = ray_plane(origin, dir, max_t, shape, pos, rot, out_t, out_normal);
            break;
        case ecs::ShapeType::Heightfield:
            hit = false;
            break;
    }
    if (!hit || !std::isfinite(out_t) || out_t < 0.0f || out_t > max_t || !is_finite_vec3(out_normal)) {
        return false;
    }
    return true;
}

} // namespace

// --- EntityHistoryRing ---

void LagCompensationHistory::EntityHistoryRing::push(const HistoricalPose& pose) noexcept {
    samples[head] = pose;
    head = (head + 1u) % kHistoryCapacity;
    if (count < kHistoryCapacity) {
        ++count;
    }
}

const HistoricalPose& LagCompensationHistory::EntityHistoryRing::at_chronological(size_t idx) const noexcept {
    const size_t oldest = (count == kHistoryCapacity) ? head : 0u;
    return samples[(oldest + idx) % kHistoryCapacity];
}

// --- LagCompensationHistory ---

LagCompensationHistory::LagCompensationHistory(double max_rewind_sec) noexcept
    : max_rewind_sec_(std::max(0.0, max_rewind_sec)) {}

LagCompensationHistory::~LagCompensationHistory() {
    clear();
}

void LagCompensationHistory::set_max_rewind_sec(double sec) noexcept {
    max_rewind_sec_ = std::max(0.0, sec);
}

void LagCompensationHistory::clear() noexcept {
    tracks_.clear();
}

void LagCompensationHistory::remove_entity(uint32_t net_id) {
    tracks_.erase(net_id);
}

size_t LagCompensationHistory::entity_sample_count(uint32_t net_id) const noexcept {
    auto it = tracks_.find(net_id);
    return (it != tracks_.end()) ? it->second.count : 0u;
}

void LagCompensationHistory::record_entity_pose(uint32_t net_id,
                                                uint32_t server_tick,
                                                double server_time_sec,
                                                Float3 position,
                                                Quat rotation,
                                                Float3 velocity,
                                                const physics::ColliderShape& collider,
                                                ecs::Entity entity,
                                                physics::BodyHandle physics_body,
                                                uint32_t collision_layer) {
    if (!std::isfinite(server_time_sec) ||
        !is_finite_vec3(Vec3(position)) ||
        !is_finite_quat(rotation) ||
        !is_finite_vec3(Vec3(velocity)) ||
        !is_finite_collider(collider)) {
        return;
    }
    HistoricalPose pose{};
    pose.server_tick = server_tick;
    pose.timestamp_sec = server_time_sec;
    pose.position = position;
    pose.rotation = rotation.normalized();
    if (!is_finite_quat(pose.rotation)) {
        pose.rotation = Quat::identity();
    }
    pose.velocity = velocity;
    pose.collider = collider;
    pose.physics_body = physics_body;
    pose.entity = entity;
    pose.collision_layer = collision_layer;
    pose.active = true;
    tracks_[net_id].push(pose);
}

void LagCompensationHistory::record_world(uint32_t server_tick,
                                          double server_time_sec,
                                          const ecs::World& world,
                                          const physics::PhysicsWorld* physics) {
    world.each<ecs::NetworkIdentityComponent, ecs::TransformComponent>(
        [&](ecs::Entity e, const ecs::NetworkIdentityComponent& nid, const ecs::TransformComponent& tf) {
            if (!nid.replicated || nid.net_id == 0u) {
                return;
            }
            Float3 pos = tf.position;
            Quat rot = tf.rotation;
            Float3 vel{0.0f, 0.0f, 0.0f};
            physics::ColliderShape shape = physics::ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f));
            physics::BodyHandle body_handle = physics::kInvalidBody;
            uint32_t layer = 1u;

            if (const auto* col = world.get<ecs::ColliderDescComponent>(e)) {
                shape = physics::ColliderShape::from_desc(*col);
                layer = col->collision_layer;
            }
            if (physics != nullptr) {
                if (const auto* rb = world.get<ecs::RigidBodyDescComponent>(e)) {
                    if (physics->is_valid_body(rb->body_handle)) {
                        body_handle = rb->body_handle;
                        pos = physics->body_position(body_handle).to_float3();
                        rot = physics->body_rotation(body_handle);
                        vel = physics->body_linear_velocity(body_handle).to_float3();
                        shape = physics->body_collider(body_handle);
                        layer = physics->body_collision_layer(body_handle);
                    }
                }
            }

            record_entity_pose(nid.net_id, server_tick, server_time_sec,
                               pos, rot, vel, shape, e, body_handle, layer);
        });
}

bool LagCompensationHistory::sample_pose(uint32_t net_id,
                                         double target_time_sec,
                                         HistoricalPose& out_pose) const noexcept {
    if (!std::isfinite(target_time_sec)) {
        return false;
    }
    auto it = tracks_.find(net_id);
    if (it == tracks_.end() || it->second.count == 0u) {
        return false;
    }
    const EntityHistoryRing& ring = it->second;
    const HistoricalPose& first = ring.at_chronological(0u);
    if (ring.count == 1u || target_time_sec <= first.timestamp_sec) {
        out_pose = first;
        return true;
    }
    const HistoricalPose& last = ring.at_chronological(ring.count - 1u);
    if (target_time_sec >= last.timestamp_sec) {
        out_pose = last;
        return true;
    }

    // Binary search over chronological ring [0, ring.count - 1]
    size_t lo = 0;
    size_t hi = ring.count - 1u;
    while (lo + 1u < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        if (ring.at_chronological(mid).timestamp_sec <= target_time_sec) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    const HistoricalPose& a = ring.at_chronological(lo);
    const HistoricalPose& b = ring.at_chronological(hi);
    const double span = b.timestamp_sec - a.timestamp_sec;
    const float alpha = (span > 1e-9)
                            ? static_cast<float>(std::clamp((target_time_sec - a.timestamp_sec) / span, 0.0, 1.0))
                            : 1.0f;

    out_pose = b;
    out_pose.active = a.active && b.active;
    out_pose.timestamp_sec = target_time_sec;
    out_pose.position = Float3{
        a.position.x + (b.position.x - a.position.x) * alpha,
        a.position.y + (b.position.y - a.position.y) * alpha,
        a.position.z + (b.position.z - a.position.z) * alpha
    };
    out_pose.rotation = Quat::slerp(a.rotation, b.rotation, alpha).normalized();
    out_pose.velocity = Float3{
        a.velocity.x + (b.velocity.x - a.velocity.x) * alpha,
        a.velocity.y + (b.velocity.y - a.velocity.y) * alpha,
        a.velocity.z + (b.velocity.z - a.velocity.z) * alpha
    };
    return true;
}

bool LagCompensationHistory::sample_pose_strict(uint32_t net_id,
                                                double target_time_sec,
                                                HistoricalPose& out_pose) const noexcept {
    if (!std::isfinite(target_time_sec)) {
        return false;
    }
    auto it = tracks_.find(net_id);
    if (it == tracks_.end() || it->second.count == 0u) {
        return false;
    }
    const EntityHistoryRing& ring = it->second;
    const HistoricalPose& first = ring.at_chronological(0u);
    const HistoricalPose& last = ring.at_chronological(ring.count - 1u);
    constexpr double kEps = 1e-5;
    if (target_time_sec < first.timestamp_sec - kEps || target_time_sec > last.timestamp_sec + kEps) {
        return false;
    }
    return sample_pose(net_id, std::clamp(target_time_sec, first.timestamp_sec, last.timestamp_sec), out_pose);
}

bool LagCompensationHistory::is_tracked_body(physics::BodyHandle body) const noexcept {
    if (body == physics::kInvalidBody) {
        return false;
    }
    for (const auto& kv : tracks_) {
        if (kv.second.count > 0u) {
            const HistoricalPose& latest = kv.second.at_chronological(kv.second.count - 1u);
            if (latest.physics_body == body) {
                return true;
            }
        }
    }
    return false;
}

LagCompRaycastResult LagCompensationHistory::rewind_and_raycast(
    Vec3 origin,
    Vec3 direction,
    float max_dist,
    double server_time_sec,
    double client_rtt_sec,
    const physics::PhysicsWorld* physics,
    uint32_t ignore_net_id,
    const physics::QueryFilter& filter,
    double interp_delay_sec) const {
    LagCompRaycastResult res{};
    if (!is_finite_vec3(origin) || !is_finite_vec3(direction) ||
        !std::isfinite(max_dist) || !std::isfinite(server_time_sec) ||
        !std::isfinite(client_rtt_sec) || !std::isfinite(interp_delay_sec)) {
        return res;
    }
    res.requested_time_sec = server_time_sec;
    const double safe_rtt = std::max(0.0, client_rtt_sec);
    const double safe_interp = std::max(0.0, interp_delay_sec);
    res.clamped_rtt_sec = std::clamp(safe_rtt, 0.0, max_rewind_sec_ * 2.0);
    const double half_rtt = res.clamped_rtt_sec * 0.5;
    const double total_rewind = std::clamp(half_rtt + safe_interp, 0.0, max_rewind_sec_);
    res.clamped_interp_delay_sec = std::max(0.0, total_rewind - half_rtt);
    res.rewound_time_sec = server_time_sec - total_rewind;

    const float dir_len_sq = length_sq(direction);
    if (dir_len_sq <= 1e-12f || max_dist <= 0.0f) {
        return res;
    }
    const Vec3 unit_dir = direction * (1.0f / std::sqrt(dir_len_sq));

    float best_t = max_dist + 1.0f;

    // 1. Check untracked static world geometry in PhysicsWorld (zero mutation!).
    if (physics != nullptr && !filter.ignore_static) {
        physics::QueryFilter static_filter = filter;
        static_filter.ignore_dynamic = true;
        static_filter.ignore_kinematic = true;
        const physics::RaycastHit world_hit = physics->raycast(origin, unit_dir, max_dist, static_filter);
        if (world_hit.hit && !is_tracked_body(world_hit.body_handle)) {
            best_t = world_hit.distance;
            res.hit = true;
            res.hit_world_geometry = true;
            res.body_handle = world_hit.body_handle;
            res.entity = world_hit.entity;
            res.point = world_hit.point;
            res.normal = world_hit.normal;
            res.distance = world_hit.distance;
        }
    }

    // 2. Deterministically test all tracked historical poses (sorted by net_id for strict tie-breaking).
    NetworkVector<uint32_t> sorted_ids;
    sorted_ids.reserve(tracks_.size());
    for (const auto& kv : tracks_) {
        if (kv.first != ignore_net_id && kv.second.count > 0u) {
            sorted_ids.push_back(kv.first);
        }
    }
    std::sort(sorted_ids.begin(), sorted_ids.end());

    for (uint32_t net_id : sorted_ids) {
        HistoricalPose pose{};
        if (!sample_pose(net_id, res.rewound_time_sec, pose) || !pose.active) {
            continue;
        }
        if (pose.physics_body != physics::kInvalidBody &&
            (pose.physics_body == filter.ignore_body || pose.physics_body == filter.ignore_body_secondary)) {
            continue;
        }
        if ((pose.collision_layer & filter.layer_mask) == 0u) {
            continue;
        }

        const float query_max_t = res.hit ? best_t : max_dist;
        float hit_t = 0.0f;
        Vec3 hit_n = Vec3::unit_y();
        if (ray_shape(origin, unit_dir, query_max_t,
                      pose.collider, Vec3(pose.position), pose.rotation, 0.0f,
                      hit_t, hit_n)) {
            if (!res.hit || hit_t < best_t - 1e-6f) {
                best_t = hit_t;
                res.hit = true;
                res.hit_world_geometry = false;
                res.net_id = net_id;
                res.entity = pose.entity;
                res.body_handle = pose.physics_body;
                res.point = origin + unit_dir * hit_t;
                res.normal = hit_n;
                res.distance = hit_t;
                res.target_rewound_position = pose.position;
                res.target_rewound_rotation = pose.rotation;
            }
        }
    }

    return res;
}

LagCompHitResult LagCompensationHistory::verify_lag_compensated_hit(
    const LagCompHitRequest& req,
    const physics::PhysicsWorld* physics) const {
    LagCompHitResult out{};
    out.reject_reason = LagCompRejectReason::InvalidInput;

    // 1. Strict finite & geometric bounds validation
    if (!is_finite_vec3(req.origin) || !is_finite_vec3(req.direction) ||
        !std::isfinite(req.max_dist) || !std::isfinite(req.hit_radius) ||
        !std::isfinite(req.server_time_sec) || !std::isfinite(req.tick_dt_sec) ||
        !std::isfinite(req.shot_time_sec) || !std::isfinite(req.client_rtt_sec) ||
        !std::isfinite(req.interp_delay_sec)) {
        return out;
    }
    const float dir_len_sq = length_sq(req.direction);
    if (dir_len_sq <= 1e-12f || req.max_dist <= 0.0f || req.hit_radius < 0.0f ||
        req.tick_dt_sec <= 0.0 || req.server_time_sec < 0.0 ||
        req.client_rtt_sec < 0.0 || req.interp_delay_sec < 0.0) {
        return out;
    }

    const double raw_max_ticks = max_rewind_sec_ / req.tick_dt_sec;
    const double clamped_max_ticks = std::clamp(
        std::isfinite(raw_max_ticks) ? raw_max_ticks : static_cast<double>(kHistoryCapacity),
        1.0, static_cast<double>(kHistoryCapacity));
    const uint32_t derived_max_ticks = static_cast<uint32_t>(std::lround(clamped_max_ticks));
    const uint32_t effective_max_ticks = (req.max_rewind_ticks > 0u)
                                             ? std::min<uint32_t>(req.max_rewind_ticks, static_cast<uint32_t>(kHistoryCapacity))
                                             : derived_max_ticks;
    const double effective_max_rewind_sec = std::min(
        max_rewind_sec_,
        static_cast<double>(effective_max_ticks) * req.tick_dt_sec + 1e-6);

    auto safe_delta_ticks = [&](double rewind_s) noexcept -> uint32_t {
        const double q = rewind_s / req.tick_dt_sec;
        const double max_d = static_cast<double>(req.current_server_tick);
        if (!std::isfinite(q) || q >= max_d) {
            return req.current_server_tick;
        }
        if (q <= 0.0) {
            return 0u;
        }
        return static_cast<uint32_t>(std::lround(q));
    };

    constexpr double kFutureEps = 1e-5;
    double target_time_sec = req.server_time_sec;
    uint32_t target_tick = req.current_server_tick;

    // 2. Validate & compute compensated timestamp / tick (strictly rejecting future & expired)
    if (req.use_shot_tick) {
        if (req.shot_tick > req.current_server_tick) {
            out.reject_reason = LagCompRejectReason::FutureTimestamp;
            return out;
        }
        const uint32_t delta_ticks = req.current_server_tick - req.shot_tick;
        if (delta_ticks > effective_max_ticks) {
            out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
            return out;
        }
        target_tick = req.shot_tick;
        const double rewind_sec = static_cast<double>(delta_ticks) * req.tick_dt_sec;
        if (rewind_sec > effective_max_rewind_sec + 1e-6) {
            out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
            return out;
        }
        target_time_sec = req.server_time_sec - rewind_sec;
    } else if (req.use_shot_time) {
        if (req.shot_time_sec > req.server_time_sec + kFutureEps) {
            out.reject_reason = LagCompRejectReason::FutureTimestamp;
            return out;
        }
        const double rewind_sec = req.server_time_sec - req.shot_time_sec;
        if (rewind_sec > effective_max_rewind_sec + 1e-6) {
            out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
            return out;
        }
        target_time_sec = req.shot_time_sec;
        const uint32_t dticks = safe_delta_ticks(rewind_sec);
        target_tick = (req.current_server_tick >= dticks) ? (req.current_server_tick - dticks) : 0u;
    } else {
        const double rewind_sec = req.client_rtt_sec * 0.5 + req.interp_delay_sec;
        if (rewind_sec > effective_max_rewind_sec + 1e-6) {
            out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
            return out;
        }
        target_time_sec = req.server_time_sec - rewind_sec;
        const uint32_t dticks = safe_delta_ticks(rewind_sec);
        target_tick = (req.current_server_tick >= dticks) ? (req.current_server_tick - dticks) : 0u;
    }

    if (target_time_sec < -kFutureEps) {
        out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
        return out;
    }

    out.valid_request = true;
    out.rewound_tick = target_tick;
    out.rewound_time_sec = target_time_sec;
    out.rewind_delta_sec = std::max(0.0, req.server_time_sec - target_time_sec);

    const Vec3 unit_dir = req.direction * (1.0f / std::sqrt(dir_len_sq));
    float best_t = req.max_dist + 1.0f;
    bool hit_world = false;

    // 3. Check static world geometry occlusion (zero mutation of live PhysicsWorld).
    // When hit_radius > 0, ALSO sweep a sphere of radius hit_radius so swept shots cannot punch through thin walls!
    if (physics != nullptr && !req.filter.ignore_static) {
        physics::QueryFilter static_filter = req.filter;
        static_filter.ignore_dynamic = true;
        static_filter.ignore_kinematic = true;
        const physics::RaycastHit world_hit = physics->raycast(req.origin, unit_dir, req.max_dist, static_filter);
        if (world_hit.hit && !is_tracked_body(world_hit.body_handle)) {
            best_t = world_hit.distance;
            hit_world = true;
            out.point = world_hit.point;
            out.normal = world_hit.normal;
            out.distance = world_hit.distance;
        }
        if (req.hit_radius > 0.0f) {
            const physics::SweepHit sweep_hit = physics->sweep_shape(
                physics::ColliderShape::sphere(req.hit_radius),
                req.origin, Quat::identity(), unit_dir, req.max_dist, static_filter);
            if (sweep_hit.hit && !is_tracked_body(sweep_hit.body_handle) &&
                (!hit_world || sweep_hit.distance < best_t)) {
                best_t = sweep_hit.distance;
                hit_world = true;
                out.point = sweep_hit.point;
                out.normal = sweep_hit.normal;
                out.distance = sweep_hit.distance;
            }
        }
    }

    // 4. Test tracked entity history deterministically (sorted by net_id)
    NetworkVector<uint32_t> sorted_ids;
    if (req.expected_target_net_id != 0u) {
        if (req.expected_target_net_id != req.shooter_net_id &&
            tracks_.find(req.expected_target_net_id) != tracks_.end()) {
            sorted_ids.push_back(req.expected_target_net_id);
        }
    } else {
        sorted_ids.reserve(tracks_.size());
        for (const auto& kv : tracks_) {
            if (kv.first != req.shooter_net_id && kv.second.count > 0u) {
                sorted_ids.push_back(kv.first);
            }
        }
        std::sort(sorted_ids.begin(), sorted_ids.end());
    }

    bool any_in_window = false;
    bool any_expired = false;
    bool entity_hit = false;

    for (uint32_t net_id : sorted_ids) {
        auto tit = tracks_.find(net_id);
        if (tit == tracks_.end() || tit->second.count == 0u) {
            continue;
        }
        const HistoricalPose& oldest = tit->second.at_chronological(0u);
        if (target_time_sec < oldest.timestamp_sec - 1e-5) {
            // Only flag ExpiredTimestamp when the ring actually evicted older history;
            // an entity spawned after target_time_sec simply did not exist yet (valid Miss).
            if (tit->second.count >= kHistoryCapacity) {
                any_expired = true;
            }
            continue;
        }
        HistoricalPose pose{};
        if (!sample_pose_strict(net_id, target_time_sec, pose) || !pose.active) {
            continue;
        }
        any_in_window = true;

        if (pose.physics_body != physics::kInvalidBody &&
            (pose.physics_body == req.filter.ignore_body ||
             pose.physics_body == req.filter.ignore_body_secondary)) {
            continue;
        }
        if ((pose.collision_layer & req.filter.layer_mask) == 0u) {
            continue;
        }

        const float query_max_t = (entity_hit || hit_world) ? best_t : req.max_dist;
        float hit_t = 0.0f;
        Vec3 hit_n = Vec3::unit_y();
        if (ray_shape(req.origin, unit_dir, query_max_t,
                      pose.collider, Vec3(pose.position), pose.rotation, req.hit_radius,
                      hit_t, hit_n)) {
            if ((!entity_hit && !hit_world) || hit_t < best_t - 1e-6f) {
                best_t = hit_t;
                entity_hit = true;
                hit_world = false;
                out.hit = true;
                out.reject_reason = LagCompRejectReason::None;
                out.hit_net_id = net_id;
                out.distance = hit_t;
                out.point = req.origin + unit_dir * hit_t;
                out.normal = hit_n;
                out.target_rewound_position = pose.position;
                out.target_rewound_rotation = pose.rotation;
            }
        }
    }

    if (entity_hit) {
        return out;
    }
    if (!any_in_window && any_expired) {
        out.valid_request = false;
        out.reject_reason = LagCompRejectReason::ExpiredTimestamp;
        return out;
    }
    out.reject_reason = hit_world ? LagCompRejectReason::OccludedByWorld : LagCompRejectReason::Miss;
    return out;
}

} // namespace stratum::network
