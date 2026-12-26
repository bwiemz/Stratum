#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <vector>

namespace stratum::editor {

struct Ray {
    Vec3 origin{0.0f, 0.0f, 0.0f};
    Vec3 direction{0.0f, 0.0f, -1.0f};
};

struct PickResult {
    bool hit = false;
    ecs::Entity entity = ecs::Entity::null();
    float distance = 0.0f;
    Vec3 point{0.0f, 0.0f, 0.0f};
};

enum class CameraMode : uint8_t {
    Orbit = 0,
    Fly = 1
};

class EditorViewport {
public:
    float yaw = 0.45f;
    float pitch = 0.35f;
    float distance = 14.0f;
    Vec3 target{0.0f, 0.0f, 0.0f};
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;

    float orbit_sensitivity = 0.005f;
    float pan_sensitivity = 0.01f;
    float fly_speed = 8.0f;
    float zoom_sensitivity = 1.2f;
    CameraMode mode = CameraMode::Orbit;

    void sync_from_scene_camera(const scene::SceneCamera& cam) noexcept;
    void sync_to_camera_entity(ecs::World& world, ecs::Entity cam_entity) const;

    void update(const platform::InputSystem& input,
                float dt,
                bool viewport_hovered,
                bool block_input) noexcept;

    [[nodiscard]] Vec3 camera_position() const noexcept;
    [[nodiscard]] Vec3 camera_forward() const noexcept;
    [[nodiscard]] Vec3 camera_right() const noexcept;
    [[nodiscard]] Vec3 camera_up() const noexcept;
    [[nodiscard]] Quat camera_rotation() const noexcept;

    [[nodiscard]] Mat4 view_matrix() const noexcept;
    [[nodiscard]] Mat4 proj_matrix(uint32_t vp_w, uint32_t vp_h) const noexcept;
    [[nodiscard]] Mat4 view_proj_matrix(uint32_t vp_w, uint32_t vp_h) const noexcept;

    [[nodiscard]] Ray screen_to_ray(float px, float py, uint32_t vp_w, uint32_t vp_h) const noexcept;

    [[nodiscard]] PickResult pick_entity(const ecs::World& world, const Ray& ray) const;
    [[nodiscard]] PickResult pick_entity(const ecs::World& world,
                                         float px,
                                         float py,
                                         uint32_t vp_w,
                                         uint32_t vp_h) const;

    // Projects entity world AABBs into screen space and returns all visible entities
    // intersecting the pixel rectangle [x0, x1] x [y0, y1].
    [[nodiscard]] std::vector<ecs::Entity> pick_entities_in_rect(
        const ecs::World& world,
        float x0,
        float y0,
        float x1,
        float y1,
        uint32_t vp_w,
        uint32_t vp_h) const;

private:
    Float2 prev_mouse_{0.0f, 0.0f};
    bool has_prev_mouse_ = false;
};

} // namespace stratum::editor
