#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/protocol.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/physics/queries.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace stratum::physics {
class PhysicsWorld;
}

namespace stratum::network {

struct HistoricalPose {
    uint32_t server_tick = 0;
    double timestamp_sec = 0.0;
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 velocity{0.0f, 0.0f, 0.0f};
    physics::ColliderShape collider{physics::ColliderShape::box(Vec3(0.5f, 0.5f, 0.5f))};
    physics::BodyHandle physics_body = physics::kInvalidBody;
    ecs::Entity entity = ecs::Entity::null();
    uint32_t collision_layer = 1u;
    bool active = true;
};

struct LagCompRaycastResult {
    bool hit = false;
    bool hit_world_geometry = false;
    uint32_t net_id = 0;
    ecs::Entity entity = ecs::Entity::null();
    physics::BodyHandle body_handle = physics::kInvalidBody;
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float distance = 0.0f;
    double requested_time_sec = 0.0;
    double rewound_time_sec = 0.0;
    double clamped_rtt_sec = 0.0;
    double clamped_interp_delay_sec = 0.0;
    Float3 target_rewound_position{0.0f, 0.0f, 0.0f};
    Quat target_rewound_rotation{Quat::identity()};
};

enum class LagCompRejectReason : uint8_t {
    None = 0,
    InvalidInput = 1,
    FutureTimestamp = 2,
    ExpiredTimestamp = 3,
    OccludedByWorld = 4,
    Miss = 5
};

struct LagCompHitRequest {
    Vec3 origin{0.0f, 0.0f, 0.0f};
    Vec3 direction{0.0f, 0.0f, 1.0f};
    float max_dist = 100.0f;
    float hit_radius = 0.0f; // 0 = exact raycast; >0 = swept-sphere / inflated hit check
    uint32_t shooter_net_id = 0;
    uint32_t expected_target_net_id = 0; // 0 = any tracked target
    bool use_shot_tick = false;
    uint32_t shot_tick = 0;
    uint32_t current_server_tick = 0;
    double tick_dt_sec = 0.05;
    bool use_shot_time = false;
    double shot_time_sec = 0.0;
    double server_time_sec = 0.0;
    double client_rtt_sec = 0.0;
    double interp_delay_sec = 0.0;
    uint32_t max_rewind_ticks = 0; // 0 = derive from max_rewind_sec / tick_dt_sec (clamped <= kHistoryCapacity)
    physics::QueryFilter filter{};
};

struct LagCompHitResult {
    bool valid_request = false;
    bool hit = false;
    LagCompRejectReason reject_reason = LagCompRejectReason::None;
    uint32_t hit_net_id = 0;
    uint32_t rewound_tick = 0;
    double rewound_time_sec = 0.0;
    double rewind_delta_sec = 0.0;
    float distance = 0.0f;
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Float3 target_rewound_position{0.0f, 0.0f, 0.0f};
    Quat target_rewound_rotation{Quat::identity()};
};

class LagCompensationHistory {
public:
    static constexpr size_t kHistoryCapacity = 64u;

    explicit LagCompensationHistory(double max_rewind_sec = 0.5) noexcept;
    ~LagCompensationHistory();

    LagCompensationHistory(const LagCompensationHistory&) = delete;
    LagCompensationHistory& operator=(const LagCompensationHistory&) = delete;
    LagCompensationHistory(LagCompensationHistory&&) noexcept = default;
    LagCompensationHistory& operator=(LagCompensationHistory&&) noexcept = default;

    void set_max_rewind_sec(double sec) noexcept;
    [[nodiscard]] double max_rewind_sec() const noexcept { return max_rewind_sec_; }

    void record_entity_pose(uint32_t net_id,
                            uint32_t server_tick,
                            double server_time_sec,
                            Float3 position,
                            Quat rotation,
                            Float3 velocity,
                            const physics::ColliderShape& collider,
                            ecs::Entity entity = ecs::Entity::null(),
                            physics::BodyHandle physics_body = physics::kInvalidBody,
                            uint32_t collision_layer = 1u);

    void record_world(uint32_t server_tick,
                      double server_time_sec,
                      const ecs::World& world,
                      const physics::PhysicsWorld* physics = nullptr);

    void remove_entity(uint32_t net_id);
    void clear() noexcept;

    [[nodiscard]] size_t tracked_entity_count() const noexcept { return tracks_.size(); }
    [[nodiscard]] size_t entity_sample_count(uint32_t net_id) const noexcept;

    [[nodiscard]] bool sample_pose(uint32_t net_id,
                                   double target_time_sec,
                                   HistoricalPose& out_pose) const noexcept;

    // Strict pose sampling: rejects NaN/Inf and timestamps outside the recorded history window.
    [[nodiscard]] bool sample_pose_strict(uint32_t net_id,
                                          double target_time_sec,
                                          HistoricalPose& out_pose) const noexcept;

    // Authoritative server-side hit validation supporting raycast & swept-sphere hit checks at the
    // shooter's compensated server tick or timestamp, strictly rejecting NaN/Inf/future/expired inputs.
    [[nodiscard]] LagCompHitResult verify_lag_compensated_hit(
        const LagCompHitRequest& req,
        const physics::PhysicsWorld* physics = nullptr) const;

    // Rewinds historical poses to (server_time_sec - clamp(client_rtt_sec*0.5 + interp_delay_sec, 0, max_rewind_sec))
    // and executes a deterministic raycast against historical collider shapes + optional static
    // world occlusion in PhysicsWorld without mutating live world state.
    [[nodiscard]] LagCompRaycastResult rewind_and_raycast(
        Vec3 origin,
        Vec3 direction,
        float max_dist,
        double server_time_sec,
        double client_rtt_sec,
        const physics::PhysicsWorld* physics = nullptr,
        uint32_t ignore_net_id = 0,
        const physics::QueryFilter& filter = {},
        double interp_delay_sec = 0.0) const;

private:
    struct EntityHistoryRing {
        std::array<HistoricalPose, kHistoryCapacity> samples{};
        size_t head = 0;  // Next write index
        size_t count = 0; // Valid sample count <= kHistoryCapacity

        void push(const HistoricalPose& pose) noexcept;
        [[nodiscard]] const HistoricalPose& at_chronological(size_t idx) const noexcept;
    };

    using TrackMap = std::unordered_map<
        uint32_t,
        EntityHistoryRing,
        std::hash<uint32_t>,
        std::equal_to<uint32_t>,
        NetworkAllocator<std::pair<const uint32_t, EntityHistoryRing>>>;

    [[nodiscard]] bool is_tracked_body(physics::BodyHandle body) const noexcept;

    double max_rewind_sec_ = 0.5;
    TrackMap tracks_;
};

} // namespace stratum::network
