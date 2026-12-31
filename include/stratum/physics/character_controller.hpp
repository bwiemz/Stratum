#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/physics/bvh.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/physics/queries.hpp"

#include <cstdint>
#include <span>

namespace stratum::physics {

struct CharacterControllerDesc {
    float radius = 0.35f;
    float half_height = 0.55f;
    float max_slope_deg = 45.0f;
    float step_height = 0.35f;
    float skin_width = 0.02f;
    float ground_snap_distance = 0.08f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    ecs::Entity entity = ecs::Entity::null();

    [[nodiscard]] static CharacterControllerDesc from_component(
        const ecs::CharacterControllerComponent& c,
        ecs::Entity entity = ecs::Entity::null()) noexcept {
        CharacterControllerDesc d{};
        d.radius = c.radius;
        d.half_height = c.half_height;
        d.max_slope_deg = c.max_slope_deg;
        d.step_height = c.step_height;
        d.skin_width = c.skin_width;
        d.collision_layer = c.collision_layer;
        d.collision_mask = c.collision_mask;
        d.entity = entity;
        return d;
    }
};

struct CharacterMoveResult {
    Vec3 final_pos{0.0f, 0.0f, 0.0f};
    Vec3 actual_vel{0.0f, 0.0f, 0.0f};
    bool grounded = false;
    bool hit_ceiling = false;
    bool hit_wall = false;
    bool stepped_up = false;
    Vec3 ground_normal{0.0f, 1.0f, 0.0f};
    BodyHandle ground_body = kInvalidBody;
    ecs::Entity ground_entity = ecs::Entity::null();
    float platform_yaw_delta = 0.0f;
};

// Kinematic swept capsule character controller with moving-platform carry,
// 4-iteration collide-and-slide, stair step-up validation, walkable vs steep slope handling,
// ceiling detection, depenetration, and non-blocking trigger volume Enter/Stay/Exit tracking.
class CharacterController {
public:
    CharacterController() = default;
    explicit CharacterController(const CharacterControllerDesc& desc, Vec3 start_pos = Vec3::zero());

    void configure(const CharacterControllerDesc& desc);
    void set_position(Vec3 pos) noexcept;
    void rebase_origin(Vec3 local_shift) noexcept;
    void set_yaw(float yaw_rad) noexcept { yaw_ = yaw_rad; }

    // Optional kinematic proxy body handle in PhysicsWorld to ignore during sweeps and keep synced.
    void set_proxy_body(BodyHandle body) noexcept { proxy_body_ = body; }
    [[nodiscard]] BodyHandle proxy_body() const noexcept { return proxy_body_; }

    void set_trigger_callback(TriggerCallback cb) noexcept { trigger_callback_ = std::move(cb); }

    // Advances the character capsule through `world` by `desired_vel` over fixed step `dt`.
    [[nodiscard]] CharacterMoveResult move(PhysicsWorld& world, Vec3 desired_vel, float dt);

    // Alias for move() matching step-oriented callers.
    [[nodiscard]] CharacterMoveResult step(PhysicsWorld& world, Vec3 desired_vel, float dt) {
        return move(world, desired_vel, dt);
    }

    // Copies current controller state back into ECS Transform + CharacterControllerComponent.
    void sync_to_ecs(ecs::TransformComponent& tf, ecs::CharacterControllerComponent& cc) const noexcept;

    [[nodiscard]] const CharacterControllerDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] Vec3 position() const noexcept { return position_; }
    [[nodiscard]] float yaw() const noexcept { return yaw_; }
    [[nodiscard]] Vec3 velocity() const noexcept { return velocity_; }
    [[nodiscard]] bool is_grounded() const noexcept { return grounded_; }
    [[nodiscard]] bool hit_ceiling() const noexcept { return hit_ceiling_; }
    [[nodiscard]] bool hit_wall() const noexcept { return hit_wall_; }
    [[nodiscard]] bool stepped_up() const noexcept { return stepped_up_; }
    [[nodiscard]] Vec3 ground_normal() const noexcept { return ground_normal_; }
    [[nodiscard]] BodyHandle ground_body() const noexcept { return ground_body_; }
    [[nodiscard]] ecs::Entity ground_entity() const noexcept { return ground_entity_; }
    [[nodiscard]] float capsule_bottom_offset() const noexcept {
        return desc_.half_height + desc_.radius;
    }

    [[nodiscard]] std::span<const ContactEvent> last_trigger_events() const noexcept {
        return std::span<const ContactEvent>(last_trigger_events_.data(), last_trigger_events_.size());
    }

    void reset_state() noexcept;

    struct ActiveTriggerSnapshot {
        BodyHandle body = kInvalidBody;
        ecs::Entity entity = ecs::Entity::null();
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 point{0.0f, 0.0f, 0.0f};
    };

    struct StateSnapshot {
        Vec3 position{0.0f, 0.0f, 0.0f};
        float yaw = 0.0f;
        Vec3 velocity{0.0f, 0.0f, 0.0f};
        bool grounded = false;
        bool hit_ceiling = false;
        bool hit_wall = false;
        bool stepped_up = false;
        Vec3 ground_normal{0.0f, 1.0f, 0.0f};
        BodyHandle ground_body = kInvalidBody;
        ecs::Entity ground_entity = ecs::Entity::null();
        Vec3 last_ground_pos{0.0f, 0.0f, 0.0f};
        Quat last_ground_rot{Quat::identity()};
        bool has_last_ground_pose = false;
        std::vector<ActiveTriggerSnapshot> prev_triggers;
    };

    [[nodiscard]] StateSnapshot capture_snapshot() const;
    void restore_snapshot(const StateSnapshot& snap);

private:
    struct ActiveTrigger {
        BodyHandle body = kInvalidBody;
        ecs::Entity entity = ecs::Entity::null();
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 point{0.0f, 0.0f, 0.0f};
    };

    [[nodiscard]] QueryFilter make_solid_filter(BodyHandle extra_ignore = kInvalidBody) const noexcept;
    [[nodiscard]] bool is_walkable_normal(Vec3 n) const noexcept;
    [[nodiscard]] bool is_walkable_surface(const PhysicsWorld& world,
                                           const SweepHit& hit,
                                           Vec3 probe_dir_xz,
                                           const QueryFilter& filter,
                                           Vec3& out_surface_normal) const;
    void depenetrate(const PhysicsWorld& world, const QueryFilter& filter, int max_iters);
    bool try_step_up(const PhysicsWorld& world,
                     Vec3 horiz_rem,
                     const QueryFilter& filter,
                     Vec3& out_consumed_horiz);
    void update_triggers(const PhysicsWorld& world);

    CharacterControllerDesc desc_{};
    float min_walkable_ny_ = 0.70710678f;

    Vec3 position_{0.0f, 0.0f, 0.0f};
    float yaw_ = 0.0f;
    Vec3 velocity_{0.0f, 0.0f, 0.0f};
    bool grounded_ = false;
    bool hit_ceiling_ = false;
    bool hit_wall_ = false;
    bool stepped_up_ = false;
    Vec3 ground_normal_{0.0f, 1.0f, 0.0f};
    BodyHandle ground_body_ = kInvalidBody;
    ecs::Entity ground_entity_ = ecs::Entity::null();
    BodyHandle proxy_body_ = kInvalidBody;

    // Moving-platform carry tracking
    Vec3 last_ground_pos_{0.0f, 0.0f, 0.0f};
    Quat last_ground_rot_{Quat::identity()};
    bool has_last_ground_pose_ = false;

    // Trigger overlap tracking (all MemoryTag::Physics)
    detail::PhysicsVector<OverlapHit> overlap_scratch_;
    detail::PhysicsVector<ActiveTrigger> prev_triggers_;
    detail::PhysicsVector<ActiveTrigger> curr_triggers_;
    detail::PhysicsVector<ContactEvent> last_trigger_events_;
    TriggerCallback trigger_callback_{};
};

} // namespace stratum::physics
