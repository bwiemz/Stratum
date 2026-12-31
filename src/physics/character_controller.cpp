#include "stratum/physics/character_controller.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::physics {

namespace {

Vec3 safe_norm_cc(Vec3 v, Vec3 fallback = Vec3::unit_y()) noexcept {
    const float l2 = length_sq(v);
    if (l2 <= 1e-20f) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(l2));
}

bool is_ceiling_normal(Vec3 n) noexcept {
    return n.y <= -0.5f;
}

} // namespace

CharacterController::CharacterController(const CharacterControllerDesc& desc, Vec3 start_pos)
    : position_(start_pos) {
    configure(desc);
}

void CharacterController::configure(const CharacterControllerDesc& desc) {
    desc_ = desc;
    desc_.radius = std::max(desc_.radius, 0.05f);
    desc_.half_height = std::max(desc_.half_height, 0.0f);
    desc_.max_slope_deg = std::clamp(desc_.max_slope_deg, 1.0f, 89.0f);
    desc_.step_height = std::max(desc_.step_height, 0.0f);
    desc_.skin_width = std::clamp(desc_.skin_width, 1e-3f, desc_.radius * 0.25f);
    desc_.ground_snap_distance = std::max(desc_.ground_snap_distance, 0.0f);
    min_walkable_ny_ = std::cos(desc_.max_slope_deg * (kPi / 180.0f));
}

void CharacterController::set_position(Vec3 pos) noexcept {
    position_ = pos;
    has_last_ground_pose_ = false;
}

void CharacterController::rebase_origin(Vec3 local_shift) noexcept {
    if (!std::isfinite(local_shift.x) || !std::isfinite(local_shift.y) || !std::isfinite(local_shift.z)) {
        return;
    }
    if (local_shift.x == 0.0f && local_shift.y == 0.0f && local_shift.z == 0.0f) {
        return;
    }
    position_ += local_shift;
    if (has_last_ground_pose_) {
        last_ground_pos_ += local_shift;
    }
    for (ActiveTrigger& at : prev_triggers_) {
        at.point += local_shift;
    }
    for (ContactEvent& ev : last_trigger_events_) {
        ev.point += local_shift;
    }
}

void CharacterController::reset_state() noexcept {
    velocity_ = Vec3::zero();
    grounded_ = false;
    hit_ceiling_ = false;
    hit_wall_ = false;
    stepped_up_ = false;
    ground_normal_ = Vec3::unit_y();
    ground_body_ = kInvalidBody;
    ground_entity_ = ecs::Entity::null();
    has_last_ground_pose_ = false;
    prev_triggers_.clear();
    curr_triggers_.clear();
    last_trigger_events_.clear();
}

CharacterController::StateSnapshot CharacterController::capture_snapshot() const {
    StateSnapshot snap{};
    snap.position = position_;
    snap.yaw = yaw_;
    snap.velocity = velocity_;
    snap.grounded = grounded_;
    snap.hit_ceiling = hit_ceiling_;
    snap.hit_wall = hit_wall_;
    snap.stepped_up = stepped_up_;
    snap.ground_normal = ground_normal_;
    snap.ground_body = ground_body_;
    snap.ground_entity = ground_entity_;
    snap.last_ground_pos = last_ground_pos_;
    snap.last_ground_rot = last_ground_rot_;
    snap.has_last_ground_pose = has_last_ground_pose_;
    snap.prev_triggers.reserve(prev_triggers_.size());
    for (const ActiveTrigger& at : prev_triggers_) {
        snap.prev_triggers.push_back(ActiveTriggerSnapshot{
            at.body, at.entity, at.normal, at.point
        });
    }
    return snap;
}

void CharacterController::restore_snapshot(const StateSnapshot& snap) {
    position_ = snap.position;
    yaw_ = snap.yaw;
    velocity_ = snap.velocity;
    grounded_ = snap.grounded;
    hit_ceiling_ = snap.hit_ceiling;
    hit_wall_ = snap.hit_wall;
    stepped_up_ = snap.stepped_up;
    ground_normal_ = snap.ground_normal;
    ground_body_ = snap.ground_body;
    ground_entity_ = snap.ground_entity;
    last_ground_pos_ = snap.last_ground_pos;
    last_ground_rot_ = snap.last_ground_rot;
    has_last_ground_pose_ = snap.has_last_ground_pose;
    prev_triggers_.clear();
    curr_triggers_.clear();
    last_trigger_events_.clear();
    prev_triggers_.reserve(snap.prev_triggers.size());
    for (const ActiveTriggerSnapshot& ts : snap.prev_triggers) {
        if (ts.body == kInvalidBody) continue;
        prev_triggers_.push_back(ActiveTrigger{ts.body, ts.entity, ts.normal, ts.point});
    }
    std::sort(prev_triggers_.begin(), prev_triggers_.end(),
              [](const ActiveTrigger& a, const ActiveTrigger& b) noexcept {
                  return a.body < b.body;
              });
}

QueryFilter CharacterController::make_solid_filter(BodyHandle extra_ignore) const noexcept {
    QueryFilter f{};
    f.layer_mask = desc_.collision_mask;
    f.query_layer = desc_.collision_layer;
    f.ignore_body = proxy_body_;
    f.ignore_body_secondary = extra_ignore;
    f.include_triggers = false;
    return f;
}

bool CharacterController::is_walkable_normal(Vec3 n) const noexcept {
    return n.y >= (min_walkable_ny_ - 1e-4f);
}

bool CharacterController::is_walkable_surface(const PhysicsWorld& world,
                                              const SweepHit& hit,
                                              Vec3 probe_dir_xz,
                                              const QueryFilter& filter,
                                              Vec3& out_surface_normal) const {
    if (is_walkable_normal(hit.normal)) {
        out_surface_normal = hit.normal;
        return true;
    }
    // When a capsule's rounded hemisphere rests on a sharp stair lip, the contact normal
    // tilts radially even though the tread surface right past the lip is horizontal.
    // Probe 2 cm inward onto the tread with a short downward ray to verify the true surface normal.
    if (hit.normal.y > 0.05f) {
        Vec3 inward = probe_dir_xz;
        if (length_sq(inward) <= 1e-8f) {
            inward = Vec3(-hit.normal.x, 0.0f, -hit.normal.z);
        }
        if (length_sq(inward) > 1e-8f) {
            inward = safe_norm_cc(inward, Vec3::unit_x());
            const Vec3 ray_origin = hit.point + inward * 0.02f + Vec3(0.0f, 0.08f, 0.0f);
            const RaycastHit rh = raycast_filtered(world, ray_origin, Vec3(0.0f, -1.0f, 0.0f), 0.16f, filter);
            if (rh.hit && rh.body_handle == hit.body_handle && is_walkable_normal(rh.normal)) {
                out_surface_normal = rh.normal;
                return true;
            }
        }
    }
    out_surface_normal = hit.normal;
    return false;
}

void CharacterController::depenetrate(const PhysicsWorld& world, const QueryFilter& filter, int max_iters) {
    const ColliderShape cap = ColliderShape::capsule(desc_.radius, desc_.half_height);
    for (int iter = 0; iter < max_iters; ++iter) {
        overlap_shape(world, cap, position_, Quat::identity(), filter, overlap_scratch_);
        if (overlap_scratch_.empty()) {
            break;
        }
        bool moved = false;
        // Resolve deepest overlap first for stability
        size_t best_i = 0;
        for (size_t i = 1; i < overlap_scratch_.size(); ++i) {
            if (overlap_scratch_[i].penetration > overlap_scratch_[best_i].penetration) {
                best_i = i;
            }
        }
        const OverlapHit& h = overlap_scratch_[best_i];
        if (h.penetration > 1e-4f) {
            position_ += h.normal * (h.penetration + desc_.skin_width * 0.25f);
            if (is_ceiling_normal(h.normal)) {
                hit_ceiling_ = true;
            }
            moved = true;
        }
        if (!moved) {
            break;
        }
    }
}

bool CharacterController::try_step_up(const PhysicsWorld& world,
                                      Vec3 horiz_rem,
                                      const QueryFilter& filter,
                                      Vec3& out_consumed_horiz) {
    out_consumed_horiz = Vec3::zero();
    const float h_len = length(horiz_rem);
    if (desc_.step_height <= 1e-4f || h_len <= 1e-4f) {
        return false;
    }

    const ColliderShape cap = ColliderShape::capsule(desc_.radius, desc_.half_height);
    const float skin = desc_.skin_width;
    const Vec3 h_dir = horiz_rem / h_len;

    // 1. Upward clearance sweep by up to step_height
    const SweepHit up_hit = sweep_shape(world, cap, position_, Quat::identity(),
                                        Vec3(0.0f, 1.0f, 0.0f), desc_.step_height + skin, filter);
    float up_dist = desc_.step_height;
    if (up_hit.hit) {
        if (up_hit.started_overlapping) {
            return false;
        }
        up_dist = std::max(0.0f, up_hit.distance - skin);
    }
    if (up_dist <= 1e-3f) {
        return false;
    }
    const Vec3 elevated_pos = position_ + Vec3(0.0f, up_dist, 0.0f);

    // 2. Forward sweep at elevated height
    const float probe_fwd = std::max(h_len, skin * 1.5f);
    const SweepHit fwd_hit = sweep_shape(world, cap, elevated_pos, Quat::identity(),
                                         h_dir, probe_fwd + skin, filter);
    float clear_fwd = probe_fwd;
    if (fwd_hit.hit) {
        if (fwd_hit.started_overlapping || fwd_hit.distance <= skin + 1e-3f) {
            // Obstacle is taller than step_height (or ceiling-blocked)
            return false;
        }
        clear_fwd = std::max(0.0f, fwd_hit.distance - skin);
    }
    const float actual_fwd = std::min(clear_fwd, h_len);
    if (actual_fwd <= 1e-4f) {
        return false;
    }
    const Vec3 fwd_pos = elevated_pos + h_dir * actual_fwd;

    // 3. Downward landing sweep to find the step tread
    const SweepHit down_hit = sweep_shape(world, cap, fwd_pos, Quat::identity(),
                                          Vec3(0.0f, -1.0f, 0.0f), up_dist + skin * 2.0f, filter);
    if (!down_hit.hit || down_hit.started_overlapping) {
        return false;
    }

    // Verify tread surface is genuinely walkable (handling rounded capsule-lip overhang)
    Vec3 tread_normal = down_hit.normal;
    if (!is_walkable_surface(world, down_hit, h_dir, filter, tread_normal)) {
        return false;
    }

    const float drop = std::max(0.0f, down_hit.distance - skin);
    const Vec3 land_pos = fwd_pos + Vec3(0.0f, -drop, 0.0f);
    const float climbed_y = land_pos.y - position_.y;
    if (climbed_y <= 1e-4f || climbed_y > desc_.step_height + 2e-3f) {
        return false;
    }

    // Also verify true tread elevation does not exceed step_height (for tall ledges touched at edge)
    const float current_foot_y = position_.y - capsule_bottom_offset();
    const Vec3 tread_ray_origin = down_hit.point + h_dir * 0.02f + Vec3(0.0f, desc_.step_height + 0.1f, 0.0f);
    const RaycastHit tread_ray = raycast_filtered(world, tread_ray_origin, Vec3(0.0f, -1.0f, 0.0f),
                                                  desc_.step_height + 0.25f, filter);
    if (tread_ray.hit && tread_ray.body_handle == down_hit.body_handle) {
        const float tread_rise = tread_ray.point.y - current_foot_y;
        if (tread_rise > desc_.step_height + 0.02f) {
            return false;
        }
    }

    // Sanity check: no solid overlap at landing pose
    overlap_shape(world, cap, land_pos, Quat::identity(), filter, overlap_scratch_);
    for (const OverlapHit& ov : overlap_scratch_) {
        if (ov.penetration > skin * 0.75f) {
            return false;
        }
    }

    position_ = land_pos;
    stepped_up_ = true;
    grounded_ = true;
    ground_normal_ = tread_normal;
    ground_body_ = down_hit.body_handle;
    ground_entity_ = down_hit.entity;
    out_consumed_horiz = h_dir * actual_fwd;
    return true;
}

void CharacterController::update_triggers(const PhysicsWorld& world) {
    last_trigger_events_.clear();
    curr_triggers_.clear();

    const ColliderShape cap = ColliderShape::capsule(desc_.radius, desc_.half_height);
    QueryFilter tf{};
    tf.layer_mask = desc_.collision_mask;
    tf.query_layer = desc_.collision_layer;
    tf.ignore_body = proxy_body_;
    tf.include_triggers = true;

    overlap_shape(world, cap, position_, Quat::identity(), tf, overlap_scratch_);
    for (const OverlapHit& hit : overlap_scratch_) {
        if (!hit.is_trigger) {
            continue;
        }
        ActiveTrigger at{};
        at.body = hit.body_handle;
        at.entity = hit.entity;
        at.normal = hit.normal;
        at.point = hit.point;
        curr_triggers_.push_back(at);
    }

    std::sort(curr_triggers_.begin(), curr_triggers_.end(),
              [](const ActiveTrigger& a, const ActiveTrigger& b) noexcept {
                  return a.body < b.body;
              });

    auto emit = [&](ContactEventType type, const ActiveTrigger& at) {
        ContactEvent ev{};
        ev.type = type;
        ev.body_a = proxy_body_;
        ev.body_b = at.body;
        ev.entity_a = desc_.entity;
        ev.entity_b = at.entity;
        ev.normal = at.normal;
        ev.point = at.point;
        ev.impulse = 0.0f;
        ev.is_trigger = true;
        last_trigger_events_.push_back(ev);
    };

    size_t pi = 0;
    size_t ci = 0;
    while (pi < prev_triggers_.size() && ci < curr_triggers_.size()) {
        if (prev_triggers_[pi].body < curr_triggers_[ci].body) {
            emit(ContactEventType::Exit, prev_triggers_[pi]);
            ++pi;
        } else if (curr_triggers_[ci].body < prev_triggers_[pi].body) {
            emit(ContactEventType::Enter, curr_triggers_[ci]);
            ++ci;
        } else {
            emit(ContactEventType::Stay, curr_triggers_[ci]);
            ++pi;
            ++ci;
        }
    }
    while (pi < prev_triggers_.size()) {
        emit(ContactEventType::Exit, prev_triggers_[pi++]);
    }
    while (ci < curr_triggers_.size()) {
        emit(ContactEventType::Enter, curr_triggers_[ci++]);
    }

    std::swap(prev_triggers_, curr_triggers_);

    // Fire callbacks by value (reentrant-safe)
    const size_t n = last_trigger_events_.size();
    for (size_t i = 0; i < n; ++i) {
        const ContactEvent ev = last_trigger_events_[i];
        if (trigger_callback_) {
            trigger_callback_(ev);
        }
        // Forward to PhysicsWorld trigger callback when no proxy body handles it inside step_substep
        if (proxy_body_ == kInvalidBody) {
            world.dispatch_external_trigger_event(ev);
        }
    }
}

CharacterMoveResult CharacterController::move(PhysicsWorld& world, Vec3 desired_vel, float dt) {
    CharacterMoveResult result{};
    if (!std::isfinite(dt) || dt <= 0.0f) {
        result.final_pos = position_;
        result.actual_vel = Vec3::zero();
        result.grounded = grounded_;
        result.hit_ceiling = hit_ceiling_;
        result.hit_wall = hit_wall_;
        result.stepped_up = stepped_up_;
        result.ground_normal = ground_normal_;
        result.ground_body = ground_body_;
        result.ground_entity = ground_entity_;
        return result;
    }

    const Vec3 initial_pos = position_;
    const bool was_grounded = grounded_;
    const ColliderShape cap = ColliderShape::capsule(desc_.radius, desc_.half_height);
    const float skin = desc_.skin_width;

    hit_ceiling_ = false;
    hit_wall_ = false;
    stepped_up_ = false;
    float platform_yaw_delta = 0.0f;

    // -------------------------------------------------------------------------
    // Phase 1: Moving-platform carry (inherits ground body translation + rotation/yaw)
    // -------------------------------------------------------------------------
    if (was_grounded && has_last_ground_pose_ && world.is_valid_body(ground_body_)) {
        const Vec3 cur_pos = world.body_position(ground_body_);
        const Quat cur_rot = world.body_rotation(ground_body_);
        const Quat dq = (cur_rot * last_ground_rot_.conjugate()).normalized();
        const Vec3 carried_pos = cur_pos + dq.rotate(position_ - last_ground_pos_);
        const Vec3 carry_delta = carried_pos - position_;

        const Vec3 fwd_rot = dq.rotate(Vec3(0.0f, 0.0f, 1.0f));
        platform_yaw_delta = std::atan2(fwd_rot.x, fwd_rot.z);
        yaw_ += platform_yaw_delta;

        const float carry_len = length(carry_delta);
        if (carry_len > 1e-6f) {
            const Vec3 carry_dir = carry_delta / carry_len;
            const QueryFilter carry_filter = make_solid_filter(ground_body_);
            const SweepHit chit = sweep_shape(world, cap, position_, Quat::identity(),
                                              carry_dir, carry_len + skin, carry_filter);
            if (chit.hit && !chit.started_overlapping) {
                const float safe_d = std::max(0.0f, chit.distance - skin);
                position_ += carry_dir * safe_d;
                if (is_ceiling_normal(chit.normal)) {
                    hit_ceiling_ = true;
                }
            } else if (!chit.hit) {
                position_ += carry_delta;
            }
        }
    }

    const QueryFilter solid_filter = make_solid_filter();

    // -------------------------------------------------------------------------
    // Phase 2: Initial overlap recovery
    // -------------------------------------------------------------------------
    depenetrate(world, solid_filter, 4);

    // -------------------------------------------------------------------------
    // Phase 3: 4-iteration Collide-and-Slide with Step Climbing & Slope Handling
    // -------------------------------------------------------------------------
    Vec3 remaining = desired_vel * dt;
    Vec3 working_vel = desired_vel;

    // On walkable ground (and not jumping), prevent gravity from causing downhill drift
    // and project uphill horizontal motion cleanly onto the slope plane.
    if (was_grounded && is_walkable_normal(ground_normal_) && remaining.y <= 0.0f) {
        const Vec3 horiz(remaining.x, 0.0f, remaining.z);
        const float horiz_len = length(horiz);
        if (horiz_len > 1e-6f && ground_normal_.y > 0.1f) {
            const float slope_y = -(ground_normal_.x * horiz.x + ground_normal_.z * horiz.z) / ground_normal_.y;
            if (slope_y > 0.0f) {
                // Uphill on a walkable slope: follow the slope plane preserving horizontal travel speed
                Vec3 uphill(horiz.x, slope_y, horiz.z);
                uphill = safe_norm_cc(uphill) * horiz_len;
                remaining = uphill;
            } else {
                // Flat or downhill on walkable slope: move horizontally and let Phase 4 ground-snap
                remaining = horiz;
            }
        } else {
            // Standing still on walkable slope: cancel gravity slip
            remaining = Vec3::zero();
        }
    }

    Vec3 hit_planes[4]{};
    int plane_count = 0;

    for (int iter = 0; iter < 4; ++iter) {
        const float dist = length(remaining);
        if (dist <= 1e-5f) {
            break;
        }
        const Vec3 dir = remaining / dist;
        const SweepHit hit = sweep_shape(world, cap, position_, Quat::identity(),
                                         dir, dist + skin, solid_filter);
        if (!hit.hit) {
            position_ += remaining;
            break;
        }

        if (hit.started_overlapping) {
            position_ += hit.normal * (skin * 0.5f);
            const float vn = dot(remaining, hit.normal);
            if (vn < 0.0f) {
                remaining -= hit.normal * vn;
            }
            continue;
        }

        const float move_dist = std::max(0.0f, hit.distance - skin);
        position_ += dir * move_dist;
        const float rem_len = std::max(0.0f, dist - move_dist);
        Vec3 leftover = dir * rem_len;

        if (is_ceiling_normal(hit.normal)) {
            hit_ceiling_ = true;
            if (working_vel.y > 0.0f) {
                working_vel.y = 0.0f;
            }
        }

        // Check whether this hit is a step/wall candidate when grounded
        const bool walkable_hit = is_walkable_normal(hit.normal);
        const bool ceiling_hit = is_ceiling_normal(hit.normal);
        if (!walkable_hit && !ceiling_hit && (was_grounded || grounded_)) {
            const Vec3 horiz_rem(leftover.x, 0.0f, leftover.z);
            Vec3 consumed_h = Vec3::zero();
            if (try_step_up(world, horiz_rem, solid_filter, consumed_h)) {
                remaining = Vec3(horiz_rem.x - consumed_h.x,
                                 std::max(0.0f, leftover.y),
                                 horiz_rem.z - consumed_h.z);
                continue;
            }
        }

        if (!walkable_hit && !ceiling_hit) {
            hit_wall_ = true;
        }

        // Determine effective slide plane normal:
        // On a steep unwalkable slope (0 < n.y < min_walkable_ny), forbid climbing upward
        // by verticalizing the blocking plane when projection would produce upward motion,
        // while allowing smooth downhill sliding when gravity pulls down.
        Vec3 slide_n = hit.normal;
        if (!walkable_hit && !ceiling_hit && hit.normal.y > 1e-4f) {
            const float vn_test = dot(leftover, hit.normal);
            const Vec3 test_slide = (vn_test < 0.0f) ? (leftover - hit.normal * vn_test) : leftover;
            if (test_slide.y > 1e-5f && desired_vel.y <= 0.1f) {
                const Vec3 wall_xz(hit.normal.x, 0.0f, hit.normal.z);
                if (length_sq(wall_xz) > 1e-8f) {
                    slide_n = safe_norm_cc(wall_xz);
                }
            }
        }

        // Clip working velocity against slide plane
        const float wvn = dot(working_vel, slide_n);
        if (wvn < 0.0f) {
            working_vel -= slide_n * wvn;
        }

        // Multi-plane crease projection
        if (plane_count < 4) {
            hit_planes[plane_count++] = slide_n;
        }

        if (plane_count == 1) {
            const float vn = dot(leftover, hit_planes[0]);
            if (vn < 0.0f) {
                leftover -= hit_planes[0] * vn;
            }
            remaining = leftover;
        } else if (plane_count == 2) {
            // Project onto newest plane; if that pushes into plane 0, project along crease line
            float vn = dot(leftover, hit_planes[1]);
            if (vn < 0.0f) {
                leftover -= hit_planes[1] * vn;
            }
            if (dot(leftover, hit_planes[0]) < -1e-5f) {
                const Vec3 crease = cross(hit_planes[0], hit_planes[1]);
                const float c_len_sq = length_sq(crease);
                if (c_len_sq > 1e-8f) {
                    const Vec3 c_dir = crease * (1.0f / std::sqrt(c_len_sq));
                    leftover = c_dir * dot(leftover, c_dir);
                } else {
                    leftover = Vec3::zero();
                }
            }
            remaining = leftover;
        } else {
            // 3+ planes: project iteratively and stop if wedged
            for (int p = 0; p < plane_count; ++p) {
                const float vn = dot(leftover, hit_planes[p]);
                if (vn < 0.0f) {
                    leftover -= hit_planes[p] * vn;
                }
            }
            bool blocked = false;
            for (int p = 0; p < plane_count; ++p) {
                if (dot(leftover, hit_planes[p]) < -1e-4f) {
                    blocked = true;
                    break;
                }
            }
            remaining = blocked ? Vec3::zero() : leftover;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Final Depenetration, Ground Probe / Snap, Platform Track, Triggers
    // -------------------------------------------------------------------------
    depenetrate(world, solid_filter, 2);

    const bool jumping_up = (desired_vel.y > 0.25f) && !stepped_up_ && !hit_ceiling_;
    if (jumping_up) {
        grounded_ = false;
        ground_normal_ = Vec3::unit_y();
        ground_body_ = kInvalidBody;
        ground_entity_ = ecs::Entity::null();
    } else {
        const bool allow_snap = was_grounded && desired_vel.y <= 0.05f;
        const float probe_dist = allow_snap
            ? (desc_.ground_snap_distance + skin * 2.0f)
            : (skin * 2.5f);

        const SweepHit ghit = sweep_shape(world, cap, position_, Quat::identity(),
                                          Vec3(0.0f, -1.0f, 0.0f), probe_dist, solid_filter);
        Vec3 surface_n = ghit.normal;
        const Vec3 move_dir_xz(desired_vel.x, 0.0f, desired_vel.z);
        if (ghit.hit && is_walkable_surface(world, ghit, move_dir_xz, solid_filter, surface_n)) {
            if (allow_snap && !ghit.started_overlapping) {
                const float snap_d = std::max(0.0f, ghit.distance - skin);
                if (snap_d > 1e-5f && snap_d <= desc_.ground_snap_distance + 1e-4f) {
                    position_.y -= snap_d;
                }
            }
            grounded_ = true;
            ground_normal_ = surface_n;
            ground_body_ = ghit.body_handle;
            ground_entity_ = ghit.entity;
            if (working_vel.y < 0.0f) {
                working_vel.y = 0.0f;
            }
        } else {
            grounded_ = false;
            ground_normal_ = ghit.hit ? ghit.normal : Vec3::unit_y();
            ground_body_ = kInvalidBody;
            ground_entity_ = ecs::Entity::null();
        }
    }

    // Update moving-platform reference pose for next frame
    if (grounded_ && world.is_valid_body(ground_body_)) {
        last_ground_pos_ = world.body_position(ground_body_);
        last_ground_rot_ = world.body_rotation(ground_body_);
        has_last_ground_pose_ = true;
    } else {
        has_last_ground_pose_ = false;
    }

    // Sync optional kinematic proxy body in PhysicsWorld
    if (proxy_body_ != kInvalidBody && world.is_valid_body(proxy_body_)) {
        world.set_body_transform(proxy_body_, position_, Quat::from_axis_angle(Vec3::unit_y(), yaw_));
    }

    // Update non-blocking trigger overlaps
    update_triggers(world);

    velocity_ = (position_ - initial_pos) / dt;

    result.final_pos = position_;
    result.actual_vel = velocity_;
    result.grounded = grounded_;
    result.hit_ceiling = hit_ceiling_;
    result.hit_wall = hit_wall_;
    result.stepped_up = stepped_up_;
    result.ground_normal = ground_normal_;
    result.ground_body = ground_body_;
    result.ground_entity = ground_entity_;
    result.platform_yaw_delta = platform_yaw_delta;
    return result;
}

void CharacterController::sync_to_ecs(ecs::TransformComponent& tf,
                                      ecs::CharacterControllerComponent& cc) const noexcept {
    tf.position = position_.to_float3();
    tf.rotation = Quat::from_axis_angle(Vec3::unit_y(), yaw_);
    tf.dirty = true;
    cc.velocity = velocity_.to_float3();
    cc.ground_normal = ground_normal_.to_float3();
    cc.ground_body = ground_body_;
    cc.ground_entity = ground_entity_;
    cc.grounded = grounded_;
    cc.hit_ceiling = hit_ceiling_;
    cc.hit_wall = hit_wall_;
    cc.stepped_up = stepped_up_;
}

} // namespace stratum::physics
