#include "stratum/editor/editor_viewport.hpp"
#include "stratum/ecs/components.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stratum::editor {

namespace {

Quat quat_from_basis(Vec3 col0, Vec3 col1, Vec3 col2) noexcept {
    const float m00 = col0.x, m01 = col1.x, m02 = col2.x;
    const float m10 = col0.y, m11 = col1.y, m12 = col2.y;
    const float m20 = col0.z, m21 = col1.z, m22 = col2.z;

    const float trace = m00 + m11 + m22;
    Quat q;
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q.w = (m21 - m12) / s;
        q.x = 0.25f * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25f * s;
        q.z = (m12 + m21) / s;
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

bool intersect_ray_aabb(Vec3 origin, Vec3 dir, Vec3 bmin, Vec3 bmax, float& out_t) noexcept {
    float tmin = 0.0f;
    float tmax = std::numeric_limits<float>::max();

    for (int axis = 0; axis < 3; ++axis) {
        const float o = origin[axis];
        const float d = dir[axis];
        const float lo = bmin[axis];
        const float hi = bmax[axis];

        if (std::abs(d) < 1e-8f) {
            if (o < lo || o > hi) {
                return false;
            }
        } else {
            const float inv_d = 1.0f / d;
            float t1 = (lo - o) * inv_d;
            float t2 = (hi - o) * inv_d;
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }

    out_t = tmin;
    return tmax >= 0.0f;
}

} // namespace

void EditorViewport::sync_from_scene_camera(const scene::SceneCamera& cam) noexcept {
    target = Vec3(cam.look_at);
    const Vec3 delta = Vec3(cam.pos) - target;
    const float len = length(delta);
    if (len > 1e-4f) {
        distance = len;
        const Vec3 dir = delta / len;
        pitch = std::clamp(std::asin(std::clamp(dir.y, -1.0f, 1.0f)),
                           -kHalfPi + 0.02f, kHalfPi - 0.02f);
        yaw = std::atan2(dir.x, dir.z);
    } else {
        distance = 10.0f;
        yaw = 0.45f;
        pitch = 0.35f;
    }
    fov_y_deg = std::clamp(cam.fov, 10.0f, 170.0f);
    near_z = std::max(cam.near_z, 0.01f);
    far_z = std::max(cam.far_z, near_z + 1.0f);
}

void EditorViewport::sync_to_camera_entity(ecs::World& world, ecs::Entity cam_entity) const {
    if (!world.is_alive(cam_entity)) {
        return;
    }
    if (auto* tf = world.get<ecs::TransformComponent>(cam_entity)) {
        tf->position = camera_position().to_float3();
        tf->rotation = camera_rotation();
        tf->scale = Float3{1.0f, 1.0f, 1.0f};
        tf->world_matrix = Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(1.0f));
        tf->dirty = false;
    }
    if (auto* cc = world.get<ecs::CameraComponent>(cam_entity)) {
        cc->fov_y_deg = fov_y_deg;
        cc->near_z = near_z;
        cc->far_z = far_z;
    }
}

Vec3 EditorViewport::camera_position() const noexcept {
    const float cp = std::cos(pitch);
    const float sp = std::sin(pitch);
    const float cy = std::cos(yaw);
    const float sy = std::sin(yaw);
    const Vec3 offset(cp * sy * distance, sp * distance, cp * cy * distance);
    return target + offset;
}

Vec3 EditorViewport::camera_forward() const noexcept {
    const Vec3 dir = target - camera_position();
    if (length_sq(dir) < 1e-12f) {
        return Vec3(0.0f, 0.0f, -1.0f);
    }
    return normalize(dir);
}

Vec3 EditorViewport::camera_right() const noexcept {
    const Vec3 f = camera_forward();
    Vec3 r = cross(f, Vec3::unit_y());
    if (length_sq(r) < 1e-12f) {
        r = Vec3::unit_x();
    }
    return normalize(r);
}

Vec3 EditorViewport::camera_up() const noexcept {
    return normalize(cross(camera_right(), camera_forward()));
}

Quat EditorViewport::camera_rotation() const noexcept {
    const Vec3 f = camera_forward();
    const Vec3 r = camera_right();
    const Vec3 u = cross(r, f);
    return quat_from_basis(r, u, -f);
}

Mat4 EditorViewport::view_matrix() const noexcept {
    const Vec3 eye = camera_position();
    return Mat4::look_at(eye, eye + camera_forward(), camera_up());
}

Mat4 EditorViewport::proj_matrix(uint32_t vp_w, uint32_t vp_h) const noexcept {
    const float w = static_cast<float>(std::max(1u, vp_w));
    const float h = static_cast<float>(std::max(1u, vp_h));
    return Mat4::perspective_vk(radians(fov_y_deg), w / h, near_z, far_z);
}

Mat4 EditorViewport::view_proj_matrix(uint32_t vp_w, uint32_t vp_h) const noexcept {
    return proj_matrix(vp_w, vp_h) * view_matrix();
}

void EditorViewport::update(const platform::InputSystem& input,
                            float dt,
                            bool viewport_hovered,
                            bool block_input) noexcept {
    const Float2 mpos = input.mouse_position();
    float dx = input.axis(platform::AxisId::LookX);
    float dy = input.axis(platform::AxisId::LookY);
    if (std::abs(dx) < 1e-6f && std::abs(dy) < 1e-6f && has_prev_mouse_) {
        dx = mpos.x - prev_mouse_.x;
        dy = mpos.y - prev_mouse_.y;
    }
    prev_mouse_ = mpos;
    has_prev_mouse_ = true;

    if (block_input) {
        return;
    }

    const bool rmb = input.is_mouse_button_pressed(3);
    const bool mmb = input.is_mouse_button_pressed(2);
    const float zoom = input.axis(platform::AxisId::Zoom);

    if (viewport_hovered && std::abs(zoom) > 1e-4f) {
        distance = std::clamp(distance - zoom * zoom_sensitivity * std::max(1.0f, distance * 0.1f),
                              0.5f, 250.0f);
    }

    if (viewport_hovered && rmb) {
        yaw -= dx * orbit_sensitivity;
        pitch = std::clamp(pitch + dy * orbit_sensitivity, -kHalfPi + 0.02f, kHalfPi - 0.02f);

        // WASD fly navigation while right-mouse is held or Fly mode is active
        const float move_x = input.axis(platform::AxisId::MoveX);
        const float move_y = input.axis(platform::AxisId::MoveY);
        const float speed = fly_speed * (input.is_pressed(platform::ActionId::Boost) ? 2.5f : 1.0f) * dt;
        if (std::abs(move_x) > 1e-4f || std::abs(move_y) > 1e-4f) {
            const Vec3 delta = (camera_forward() * move_y + camera_right() * move_x) * speed;
            target += delta;
        }
    } else if (viewport_hovered && mmb) {
        const float scale = pan_sensitivity * std::max(1.0f, distance * 0.12f);
        target -= camera_right() * (dx * scale);
        target += camera_up() * (dy * scale);
    } else if (mode == CameraMode::Fly && viewport_hovered) {
        const float move_x = input.axis(platform::AxisId::MoveX);
        const float move_y = input.axis(platform::AxisId::MoveY);
        const float speed = fly_speed * (input.is_pressed(platform::ActionId::Boost) ? 2.5f : 1.0f) * dt;
        if (std::abs(move_x) > 1e-4f || std::abs(move_y) > 1e-4f) {
            target += (camera_forward() * move_y + camera_right() * move_x) * speed;
        }
    }
}

Ray EditorViewport::screen_to_ray(float px, float py, uint32_t vp_w, uint32_t vp_h) const noexcept {
    const float w = static_cast<float>(std::max(1u, vp_w));
    const float h = static_cast<float>(std::max(1u, vp_h));
    const float ndc_x = (px / w) * 2.0f - 1.0f;
    const float ndc_y = (py / h) * 2.0f - 1.0f;

    const Mat4 inv_vp = view_proj_matrix(vp_w, vp_h).inverse();
    const Vec4 near_h = inv_vp * Vec4(ndc_x, ndc_y, 0.0f, 1.0f);
    const Vec4 far_h = inv_vp * Vec4(ndc_x, ndc_y, 1.0f, 1.0f);

    const Vec3 near_w = (std::abs(near_h.w) > 1e-8f) ? (near_h.xyz() / near_h.w) : camera_position();
    const Vec3 far_w = (std::abs(far_h.w) > 1e-8f) ? (far_h.xyz() / far_h.w) : (near_w + camera_forward());

    const Vec3 eye = camera_position();
    Vec3 dir = far_w - near_w;
    if (length_sq(dir) < 1e-12f) {
        dir = camera_forward();
    } else {
        dir = normalize(dir);
    }
    return Ray{eye, dir};
}

PickResult EditorViewport::pick_entity(const ecs::World& world, const Ray& ray) const {
    PickResult best{};
    float best_t = std::numeric_limits<float>::max();

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) {
                return;
            }
            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                : tf.world_matrix;
            const Mat4 inv_wm = wm.inverse();

            const Vec3 local_origin = inv_wm.transform_point(ray.origin);
            const Vec3 local_dir = inv_wm.transform_vector(ray.direction);

            Vec3 bmin(mr.bounds_min);
            Vec3 bmax(mr.bounds_max);
            if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) {
                bmin = Vec3(-0.5f, -0.5f, -0.5f);
                bmax = Vec3(0.5f, 0.5f, 0.5f);
            }
            for (int a = 0; a < 3; ++a) {
                if (bmax[a] - bmin[a] < 0.02f) {
                    const float mid = 0.5f * (bmin[a] + bmax[a]);
                    bmin[a] = mid - 0.01f;
                    bmax[a] = mid + 0.01f;
                }
            }

            float t = 0.0f;
            if (intersect_ray_aabb(local_origin, local_dir, bmin, bmax, t)) {
                if (t >= 0.0f && t < best_t) {
                    best_t = t;
                    best.hit = true;
                    best.entity = e;
                    best.point = ray.origin + ray.direction * t;
                    best.distance = t;
                }
            }
        });

    return best;
}

PickResult EditorViewport::pick_entity(const ecs::World& world,
                                       float px,
                                       float py,
                                       uint32_t vp_w,
                                       uint32_t vp_h) const {
    return pick_entity(world, screen_to_ray(px, py, vp_w, vp_h));
}

std::vector<ecs::Entity> EditorViewport::pick_entities_in_rect(
    const ecs::World& world,
    float x0,
    float y0,
    float x1,
    float y1,
    uint32_t vp_w,
    uint32_t vp_h) const {
    const float rmin_x = std::min(x0, x1);
    const float rmax_x = std::max(x0, x1);
    const float rmin_y = std::min(y0, y1);
    const float rmax_y = std::max(y0, y1);
    const float w = static_cast<float>(std::max(1u, vp_w));
    const float h = static_cast<float>(std::max(1u, vp_h));
    const Mat4 vp = view_proj_matrix(vp_w, vp_h);

    std::vector<ecs::Entity> hits;
    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) {
                return;
            }
            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                : tf.world_matrix;

            Vec3 bmin(mr.bounds_min);
            Vec3 bmax(mr.bounds_max);
            if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) {
                bmin = Vec3(-0.5f, -0.5f, -0.5f);
                bmax = Vec3(0.5f, 0.5f, 0.5f);
            }

            float smin_x = std::numeric_limits<float>::max();
            float smax_x = std::numeric_limits<float>::lowest();
            float smin_y = std::numeric_limits<float>::max();
            float smax_y = std::numeric_limits<float>::lowest();
            bool any_in_front = false;

            for (int c = 0; c < 8; ++c) {
                const Vec3 lc(
                    (c & 1) ? bmax.x : bmin.x,
                    (c & 2) ? bmax.y : bmin.y,
                    (c & 4) ? bmax.z : bmin.z);
                const Vec3 wp = wm.transform_point(lc);
                const Vec4 clip = vp * Vec4(wp, 1.0f);
                if (clip.w <= 1e-5f) {
                    continue;
                }
                const float ndc_x = clip.x / clip.w;
                const float ndc_y = clip.y / clip.w;
                const float ndc_z = clip.z / clip.w;
                if (ndc_z < -0.1f || ndc_z > 1.1f) {
                    continue;
                }
                const float sx = (ndc_x * 0.5f + 0.5f) * w;
                const float sy = (ndc_y * 0.5f + 0.5f) * h;
                smin_x = std::min(smin_x, sx);
                smax_x = std::max(smax_x, sx);
                smin_y = std::min(smin_y, sy);
                smax_y = std::max(smax_y, sy);
                any_in_front = true;
            }

            if (any_in_front &&
                smax_x >= rmin_x && smin_x <= rmax_x &&
                smax_y >= rmin_y && smin_y <= rmax_y) {
                hits.push_back(e);
            }
        });

    return hits;
}

} // namespace stratum::editor
