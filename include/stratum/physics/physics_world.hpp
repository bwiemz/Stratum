#pragma once

#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/bvh.hpp"
#include "stratum/physics/joints.hpp"
#include "stratum/physics/narrowphase.hpp"
#include "stratum/physics/queries.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace stratum::physics {

struct BodyDesc {
    ecs::BodyType type = ecs::BodyType::Dynamic;
    ColliderShape collider{};
    Vec3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    float mass = 1.0f;
    float restitution = 0.2f;
    float friction = 0.6f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    Vec3 linear_velocity{0.0f, 0.0f, 0.0f};
    Vec3 angular_velocity{0.0f, 0.0f, 0.0f};
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    bool is_trigger = false;
    bool enable_ccd = false;
    ecs::Entity entity = ecs::Entity::null();
};

enum class ContactEventType : uint8_t {
    Enter = 0,
    Stay = 1,
    Exit = 2
};

struct ContactEvent {
    ContactEventType type = ContactEventType::Enter;
    BodyHandle body_a = kInvalidBody;
    BodyHandle body_b = kInvalidBody;
    ecs::Entity entity_a = ecs::Entity::null();
    ecs::Entity entity_b = ecs::Entity::null();
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 point{0.0f, 0.0f, 0.0f};
    float impulse = 0.0f;
    bool is_trigger = false;
};

using CollisionCallback = std::function<void(const ContactEvent&)>;
using TriggerCallback = std::function<void(const ContactEvent&)>;

struct PhysicsStats {
    uint32_t body_count = 0;
    uint32_t awake_count = 0;
    uint32_t sleeping_count = 0;
    uint32_t active_contacts = 0;
    uint32_t active_triggers = 0;
    uint32_t joint_count = 0;
    uint32_t island_count = 0;
    uint32_t last_substeps = 0;
    float step_ms = 0.0f;
};

class PhysicsWorld {
public:
    static constexpr float kFixedTimestep = 1.0f / 60.0f;
    static constexpr double kFixedTimestepSec = 1.0 / 60.0;
    static constexpr uint32_t kMaxSubsteps = 4;
    static constexpr uint32_t kVelocityIterations = 8;
    static constexpr uint32_t kPositionIterations = 3;
    static constexpr float kSleepLinearThreshold = 0.05f;
    static constexpr float kSleepAngularThreshold = 0.05f;
    static constexpr float kSleepTimeThreshold = 0.5f;

    PhysicsWorld();
    ~PhysicsWorld() = default;

    PhysicsWorld(const PhysicsWorld&) = delete;
    PhysicsWorld& operator=(const PhysicsWorld&) = delete;
    PhysicsWorld(PhysicsWorld&&) noexcept = default;
    PhysicsWorld& operator=(PhysicsWorld&&) noexcept = default;

    void set_gravity(Vec3 g) noexcept { gravity_ = g; }
    [[nodiscard]] Vec3 gravity() const noexcept { return gravity_; }

    // Deterministic session RNG seed wiring (resets internal PCG state cleanly on load/replay).
    void set_rng_seed(uint64_t seed) noexcept {
        rng_seed_ = seed;
        rng_state_ = (seed != 0ULL) ? (seed ^ 0x9E3779B97F4A7C15ULL) : 0x853C49E6748FEA9BULL;
    }
    [[nodiscard]] uint64_t rng_seed() const noexcept { return rng_seed_; }
    [[nodiscard]] uint64_t rng_state() const noexcept { return rng_state_; }
    void restore_rng_state(uint64_t seed, uint64_t state) noexcept {
        rng_seed_ = seed;
        rng_state_ = state;
    }
    [[nodiscard]] uint32_t next_rng_u32() noexcept {
        uint64_t old = rng_state_;
        rng_state_ = old * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    // Associates optional persistent identity metadata with a body for canonical ordering/hashing.
    void set_body_persistent_id(BodyHandle handle, uint64_t pid_hi, uint64_t pid_lo, uint64_t name_hash = 0ULL) noexcept;

    [[nodiscard]] BodyHandle create_body(const BodyDesc& desc);
    void destroy_body(BodyHandle handle);
    [[nodiscard]] bool is_valid_body(BodyHandle handle) const noexcept;

    void set_body_transform(BodyHandle handle, Vec3 position, Quat rotation);

    // Refreshes a Heightfield body's BVH AABB, invalidates cached contacts, and wakes sleeping
    // bodies overlapping `dirty_world_aabb` (or full terrain bounds if null) after live sculpting.
    void refresh_heightfield_body(BodyHandle handle, const AABB* dirty_world_aabb = nullptr);

    // Collision filtering, triggers, and CCD configuration
    void set_collision_filter(BodyHandle handle, uint32_t layer, uint32_t mask);
    void set_is_trigger(BodyHandle handle, bool is_trigger);
    void set_enable_ccd(BodyHandle handle, bool enable_ccd);

    [[nodiscard]] uint32_t body_collision_layer(BodyHandle handle) const noexcept;
    [[nodiscard]] uint32_t body_collision_mask(BodyHandle handle) const noexcept;
    [[nodiscard]] bool body_is_trigger(BodyHandle handle) const noexcept;
    [[nodiscard]] bool body_ccd_enabled(BodyHandle handle) const noexcept;
    [[nodiscard]] ecs::BodyType body_type(BodyHandle handle) const noexcept;
    [[nodiscard]] ColliderShape body_collider(BodyHandle handle) const noexcept;
    [[nodiscard]] ecs::Entity body_entity(BodyHandle handle) const noexcept;

    [[nodiscard]] static constexpr bool layers_compatible(
        uint32_t layer_a, uint32_t mask_a,
        uint32_t layer_b, uint32_t mask_b) noexcept {
        return ((layer_a & mask_b) != 0u) && ((layer_b & mask_a) != 0u);
    }

    // Optional callbacks fired deterministically after each substep (non-trigger vs trigger).
    void set_collision_callback(CollisionCallback cb) noexcept { collision_callback_ = std::move(cb); }
    void set_trigger_callback(TriggerCallback cb) noexcept { trigger_callback_ = std::move(cb); }

    // Dispatches an external trigger event (e.g. from CharacterController without a proxy body)
    // to the registered TriggerCallback.
    void dispatch_external_trigger_event(const ContactEvent& ev) const;

    // Events emitted during the most recent step() / step_fixed() call (Enter/Stay/Exit).
    [[nodiscard]] std::span<const ContactEvent> last_step_events() const noexcept {
        return std::span<const ContactEvent>(last_step_events_.data(), last_step_events_.size());
    }

    // Joints / Constraints API
    [[nodiscard]] JointHandle create_joint(const JointDesc& desc);
    void destroy_joint(JointHandle handle);
    [[nodiscard]] bool is_valid_joint(JointHandle handle) const noexcept;
    [[nodiscard]] bool is_joint_broken(JointHandle handle) const noexcept;
    [[nodiscard]] uint32_t joint_count() const noexcept { return stats_.joint_count; }
    void set_joint_motor(JointHandle handle, bool enable, float target_velocity, float max_force);
    void set_joint_limits(JointHandle handle, bool enable, float lower, float upper);

    // Applies a continuous force (Newtons) or torque (N*m) to a dynamic body.
    // - Inside a step(dt, on_fixed_step) callback: applies to that single fixed substep
    //   and is cleared after that substep integrates.
    // - Outside a callback before step(dt): acts across every fixed substep executed by
    //   that step(dt) call and is cleared when step(dt) finishes (even if 0 substeps run),
    //   preventing frame-rate-dependent force loss or over-accumulation.
    void apply_force(BodyHandle handle, Vec3 force);
    void apply_torque(BodyHandle handle, Vec3 torque);
    void clear_forces(BodyHandle handle) noexcept;

    // Applies an instantaneous momentum impulse (N*s), immediately modifying velocity
    // independent of dt. Intended for one-shot discrete events (jumps, impacts, launches).
    void apply_impulse(BodyHandle handle, Vec3 impulse);
    void apply_impulse_at_point(BodyHandle handle, Vec3 impulse, Vec3 world_point);
    void set_linear_velocity(BodyHandle handle, Vec3 vel);
    void set_angular_velocity(BodyHandle handle, Vec3 vel);
    void wake_body(BodyHandle handle);

    [[nodiscard]] Vec3 body_position(BodyHandle handle) const noexcept;
    [[nodiscard]] Quat body_rotation(BodyHandle handle) const noexcept;
    [[nodiscard]] Vec3 body_linear_velocity(BodyHandle handle) const noexcept;
    [[nodiscard]] Vec3 body_angular_velocity(BodyHandle handle) const noexcept;
    [[nodiscard]] bool is_sleeping(BodyHandle handle) const noexcept;
    [[nodiscard]] float body_sleep_timer(BodyHandle handle) const noexcept;

    // Exact snapshot/restore helpers for Rank 19 Save-Game deterministic state restoration.
    struct WarmStartPointSnapshot {
        Vec3 position{0.0f, 0.0f, 0.0f};
        uint32_t feature_id = 0;
        float normal_impulse = 0.0f;
        float tangent_impulse[2]{0.0f, 0.0f};
    };

    struct WarmStartManifoldSnapshot {
        BodyHandle body_a = kInvalidBody;
        BodyHandle body_b = kInvalidBody;
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 t1{1.0f, 0.0f, 0.0f};
        Vec3 t2{0.0f, 0.0f, 1.0f};
        uint32_t point_count = 0;
        std::array<WarmStartPointSnapshot, kMaxManifoldPoints> points{};
    };

    struct PendingBodyForceSnapshot {
        Vec3 step_force{0.0f, 0.0f, 0.0f};
        Vec3 step_torque{0.0f, 0.0f, 0.0f};
        Vec3 frame_force{0.0f, 0.0f, 0.0f};
        Vec3 frame_torque{0.0f, 0.0f, 0.0f};
        bool has_frame_force = false;
    };

    struct ActivePairSnapshot {
        BodyHandle body_a = kInvalidBody;
        BodyHandle body_b = kInvalidBody;
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 point{0.0f, 0.0f, 0.0f};
        float impulse = 0.0f;
        bool is_trigger = false;
    };

    struct JointStateSnapshot {
        JointDesc desc{};
        Quat q_ref{Quat::identity()};
        float rest_length = 0.0f;
        bool broken = false;
        float lambda_lin[3]{0.0f, 0.0f, 0.0f};
        float lambda_ang[3]{0.0f, 0.0f, 0.0f};
        float lambda_limit = 0.0f;
        float lambda_motor = 0.0f;
    };

    void set_body_sleep_state(BodyHandle handle, bool sleeping, float sleep_timer = 0.0f) noexcept;
    void restore_body_state(BodyHandle handle,
                            Vec3 position,
                            Quat rotation,
                            Vec3 linear_velocity,
                            Vec3 angular_velocity,
                            bool sleeping,
                            float sleep_timer) noexcept;
    [[nodiscard]] PendingBodyForceSnapshot capture_body_forces(BodyHandle handle) const noexcept;
    void restore_body_forces(BodyHandle handle, const PendingBodyForceSnapshot& forces) noexcept;
    void export_warm_start_cache(std::vector<WarmStartManifoldSnapshot>& out) const;
    void import_warm_start_cache(std::span<const WarmStartManifoldSnapshot> manifolds);
    void export_active_pairs(std::vector<ActivePairSnapshot>& out) const;
    void import_active_pairs(std::span<const ActivePairSnapshot> pairs);
    void export_joints(std::vector<JointStateSnapshot>& out) const;
    void import_joints(std::span<const JointStateSnapshot> joints);
    void clear_joints() noexcept;
    void clear_contact_cache() noexcept;

    // Spatial queries (raycast, filtered raycast, shape overlap, shape sweep)
    [[nodiscard]] RaycastHit raycast(Vec3 origin, Vec3 dir, float max_dist) const;
    [[nodiscard]] RaycastHit raycast(Vec3 origin, Vec3 dir, float max_dist, const QueryFilter& filter) const;
    void overlap_shape(const ColliderShape& shape, Vec3 pos, Quat rot,
                       const QueryFilter& filter, std::vector<OverlapHit>& out_hits) const;
    void overlap_shape(const ColliderShape& shape, Vec3 pos, Quat rot,
                       const QueryFilter& filter, detail::PhysicsVector<OverlapHit>& out_hits) const;
    [[nodiscard]] SweepHit sweep_shape(const ColliderShape& shape, Vec3 start_pos, Quat rot,
                                       Vec3 dir, float max_dist, const QueryFilter& filter = {}) const;

    // Advances simulation by frame delta `dt` (seconds) in fixed `kFixedTimestep` substeps
    // (clamped to `kMaxSubsteps` per call for spiral-of-death safety).
    // Returns the number of fixed substeps executed.
    uint32_t step(float dt);

    // Advances simulation by frame delta `dt`, invoking `on_fixed_step(kFixedTimestep)`
    // immediately before each fixed substep so gameplay controls, forces, and scripts run
    // strictly on the fixed simulation step. Returns the number of substeps executed.
    template <typename PreStepFn>
        requires std::invocable<PreStepFn&, float>
    uint32_t step(float dt, PreStepFn&& on_fixed_step) {
        return step(dt, std::forward<PreStepFn>(on_fixed_step), [](float) noexcept {});
    }

    // Advances simulation by frame delta `dt`, invoking `on_pre_step(kFixedTimestep)` before
    // each fixed substep and `on_post_step(kFixedTimestep)` immediately after each substep.
    // Returns the number of fixed substeps executed.
    template <typename PreStepFn, typename PostStepFn>
        requires std::invocable<PreStepFn&, float> && std::invocable<PostStepFn&, float>
    uint32_t step(float dt, PreStepFn&& on_pre_step, PostStepFn&& on_post_step);

    // Executes a single fixed simulation step directly without consulting or modifying
    // the frame-time accumulator.
    void step_fixed(float dt = kFixedTimestep);

    // Executes a single fixed simulation step driven by an external fixed-step clock:
    // routes apply_force/apply_torque calls inside `on_pre_step` to per-substep forces
    // (cleared after this substep) while keeping pre-frame forces intact across multiple
    // substeps until `clear_pending_frame_forces()` is called at the end of the frame.
    template <typename PreStepFn>
        requires std::invocable<PreStepFn&, float>
    void step_fixed_with_callback(float dt, PreStepFn&& on_pre_step);

    // Clears any pending pre-frame forces/torques after an external fixed-step loop finishes
    // (must be called once per rendered frame even if 0 substeps executed).
    void clear_pending_frame_forces() noexcept;

    [[nodiscard]] double accumulator() const noexcept { return accumulator_ > 0.0 ? accumulator_ : 0.0; }
    [[nodiscard]] float interpolation_alpha() const noexcept;
    void reset_accumulator() noexcept { accumulator_ = 0.0; }

    void sync_from_ecs(ecs::World& world);
    void sync_to_ecs(ecs::World& world);

    void clear() noexcept;

    // Atomically translates all rigid bodies, BVH nodes, world-anchored joints, and cached
    // warm-start contacts by `local_shift` without waking sleeping bodies or altering solver topology.
    void rebase_origin(Vec3 local_shift) noexcept;

    // Deterministic 64-bit FNV-1a hash over gravity, alive physics bodies,
    // and joints for replay checkpoint verification.
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    [[nodiscard]] PhysicsStats stats() const noexcept { return stats_; }
    [[nodiscard]] uint32_t slot_capacity() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    [[nodiscard]] uint64_t recycled_body_count() const noexcept { return recycled_body_count_; }
    [[nodiscard]] uint64_t generation_wrap_count() const noexcept { return generation_wrap_count_; }
    [[nodiscard]] const DynamicBvh& bvh() const noexcept { return bvh_; }
    [[nodiscard]] size_t plane_count() const noexcept { return plane_indices_.size(); }

    // Internal read-only snapshot used by queries.cpp (kept out of normal user code).
    struct QueryBodyView {
        BodyHandle handle = kInvalidBody;
        ecs::BodyType type = ecs::BodyType::Static;
        ColliderShape collider{};
        Vec3 position{0.0f, 0.0f, 0.0f};
        Quat rotation{Quat::identity()};
        AABB tight_aabb = AABB::empty();
        uint32_t collision_layer = 1u;
        uint32_t collision_mask = 0xFFFFFFFFu;
        bool is_trigger = false;
        ecs::Entity entity = ecs::Entity::null();
    };

    [[nodiscard]] bool query_body_by_slot(uint32_t slot_idx, QueryBodyView& out) const noexcept;
    [[nodiscard]] bool are_joint_non_colliding_handles(BodyHandle a, BodyHandle b) const noexcept;
    [[nodiscard]] std::span<const uint32_t> plane_slot_indices() const noexcept {
        return std::span<const uint32_t>(plane_indices_.data(), plane_indices_.size());
    }

    // Read-only debug snapshots for diagnostics / physics.debug tooling.
    struct BodyDebugInfo {
        BodyHandle handle = kInvalidBody;
        ecs::Entity entity = ecs::Entity::null();
        ecs::BodyType type = ecs::BodyType::Static;
        ecs::ShapeType shape_type = ecs::ShapeType::Box;
        Vec3 position{0.0f, 0.0f, 0.0f};
        Quat rotation{Quat::identity()};
        Vec3 linear_velocity{0.0f, 0.0f, 0.0f};
        Vec3 angular_velocity{0.0f, 0.0f, 0.0f};
        Vec3 aabb_min{0.0f, 0.0f, 0.0f};
        Vec3 aabb_max{0.0f, 0.0f, 0.0f};
        float mass = 0.0f;
        uint32_t collision_layer = 1u;
        uint32_t collision_mask = 0xFFFFFFFFu;
        bool sleeping = false;
        bool is_trigger = false;
        bool enable_ccd = false;
    };

    struct JointDebugInfo {
        JointHandle handle = kInvalidJoint;
        JointType type = JointType::Fixed;
        BodyHandle body_a = kInvalidBody;
        BodyHandle body_b = kInvalidBody;
        bool broken = false;
        bool enable_limits = false;
        bool enable_motor = false;
        float break_force = 0.0f;
    };

    void collect_debug_bodies(std::vector<BodyDebugInfo>& out) const;
    void collect_debug_joints(std::vector<JointDebugInfo>& out) const;

private:
    struct Mat3 {
        Vec3 cols[3]{
            Vec3(1.0f, 0.0f, 0.0f),
            Vec3(0.0f, 1.0f, 0.0f),
            Vec3(0.0f, 0.0f, 1.0f)
        };

        [[nodiscard]] static Mat3 zero() noexcept {
            return Mat3{{Vec3::zero(), Vec3::zero(), Vec3::zero()}};
        }

        [[nodiscard]] Vec3 operator*(Vec3 v) const noexcept {
            return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z;
        }
    };

    struct Body {
        ecs::BodyType type = ecs::BodyType::Dynamic;
        ColliderShape collider{};
        Vec3 position{0.0f, 0.0f, 0.0f};
        Quat rotation{Quat::identity()};
        Vec3 linear_velocity{0.0f, 0.0f, 0.0f};
        Vec3 angular_velocity{0.0f, 0.0f, 0.0f};
        Vec3 frame_force{0.0f, 0.0f, 0.0f};
        Vec3 frame_torque{0.0f, 0.0f, 0.0f};
        Vec3 step_force{0.0f, 0.0f, 0.0f};
        Vec3 step_torque{0.0f, 0.0f, 0.0f};
        bool has_frame_force = false;

        float mass = 1.0f;
        float inv_mass = 1.0f;
        Vec3 inertia_local{1.0f, 1.0f, 1.0f};
        Vec3 inv_inertia_local{1.0f, 1.0f, 1.0f};
        Mat3 inv_inertia_world = Mat3::zero();
        Mat3 inertia_world = Mat3::zero();

        float restitution = 0.2f;
        float friction = 0.6f;
        float linear_damping = 0.05f;
        float angular_damping = 0.05f;

        uint32_t collision_layer = 1u;
        uint32_t collision_mask = 0xFFFFFFFFu;
        bool is_trigger = false;
        bool enable_ccd = false;

        int32_t bvh_node = -1;
        AABB tight_aabb = AABB::empty();
        bool sleeping = false;
        float sleep_timer = 0.0f;
        bool dirty_to_ecs = false;

        ecs::Entity entity = ecs::Entity::null();
        uint64_t persistent_id_hi = 0ULL;
        uint64_t persistent_id_lo = 0ULL;
        uint64_t name_hash = 0ULL;
        uint64_t sync_epoch = 0;
        Float3 last_synced_pos{0.0f, 0.0f, 0.0f};
        Quat last_synced_rot{Quat::identity()};
        Float3 last_synced_lin_vel{0.0f, 0.0f, 0.0f};
        Float3 last_synced_ang_vel{0.0f, 0.0f, 0.0f};
    };

    struct BodySlot {
        Body body{};
        uint32_t generation = 1;
        bool alive = false;
    };

    struct SolverPoint {
        Vec3 r_a{0.0f, 0.0f, 0.0f};
        Vec3 r_b{0.0f, 0.0f, 0.0f};
        Vec3 i_a_n{0.0f, 0.0f, 0.0f};
        Vec3 i_b_n{0.0f, 0.0f, 0.0f};
        Vec3 i_a_t1{0.0f, 0.0f, 0.0f};
        Vec3 i_b_t1{0.0f, 0.0f, 0.0f};
        Vec3 i_a_t2{0.0f, 0.0f, 0.0f};
        Vec3 i_b_t2{0.0f, 0.0f, 0.0f};
        float penetration = 0.0f;
        float eff_mass_n = 0.0f;
        float eff_mass_t1 = 0.0f;
        float eff_mass_t2 = 0.0f;
        float restitution_bias = 0.0f;
        float normal_impulse = 0.0f;
        float tangent_impulse[2]{0.0f, 0.0f};
        float pseudo_impulse = 0.0f;
        uint32_t feature_id = 0;
    };

    struct SolverVel {
        Vec3 v{0.0f, 0.0f, 0.0f};
        Vec3 w{0.0f, 0.0f, 0.0f};
    };

    struct SolverPseudo {
        Vec3 pv{0.0f, 0.0f, 0.0f};
        Vec3 pw{0.0f, 0.0f, 0.0f};
    };

    struct SolverManifold {
        uint32_t idx_a = 0;
        uint32_t idx_b = 0;
        uint32_t point_offset = 0;
        uint32_t point_count = 0;
        uint32_t pair_record_idx = UINT32_MAX;
        float inv_mass_a = 0.0f;
        float inv_mass_b = 0.0f;
        float friction = 0.5f;
        bool needs_pos_solve = false;
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 t1{1.0f, 0.0f, 0.0f};
        Vec3 t2{0.0f, 0.0f, 1.0f};
    };

    struct CachedPoint {
        Vec3 position{0.0f, 0.0f, 0.0f};
        uint32_t feature_id = 0;
        float normal_impulse = 0.0f;
        float tangent_impulse[2]{0.0f, 0.0f};
    };

    struct CachedManifold {
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 t1{1.0f, 0.0f, 0.0f};
        Vec3 t2{0.0f, 0.0f, 1.0f};
        uint32_t point_count = 0;
        std::array<CachedPoint, kMaxManifoldPoints> points{};
    };

    struct FlatManifoldCache {
        struct Entry {
            uint64_t key = 0;
            CachedManifold value{};
        };

        detail::PhysicsVector<uint8_t> occ;
        detail::PhysicsVector<Entry> entries;
        uint32_t count = 0;

        [[nodiscard]] static uint64_t hash_key(uint64_t k) noexcept {
            k ^= k >> 30;
            k *= 0xbf58476d1ce4e5b9ULL;
            k ^= k >> 27;
            k *= 0x94d049bb133111ebULL;
            k ^= k >> 31;
            return k;
        }

        void ensure_capacity(size_t min_entries);
        void reset_fast() noexcept;
        void clear_all() noexcept;
        [[nodiscard]] const CachedManifold* find(uint64_t key) const noexcept;
        void insert(uint64_t key, const CachedManifold& val);
        void invalidate_body(uint32_t body_idx) noexcept;

    private:
        void insert_no_grow(uint64_t key, const CachedManifold& val) noexcept;
    };

    struct ActivePairRecord {
        uint64_t key = 0;
        BodyHandle handle_a = kInvalidBody;
        BodyHandle handle_b = kInvalidBody;
        ecs::Entity entity_a = ecs::Entity::null();
        ecs::Entity entity_b = ecs::Entity::null();
        Vec3 normal{0.0f, 1.0f, 0.0f};
        Vec3 point{0.0f, 0.0f, 0.0f};
        float impulse = 0.0f;
        bool is_trigger = false;
    };

    struct JointRow {
        Vec3 dir{0.0f, 0.0f, 0.0f};
        Vec3 r_a{0.0f, 0.0f, 0.0f};
        Vec3 r_b{0.0f, 0.0f, 0.0f};
        Vec3 i_a_ang{0.0f, 0.0f, 0.0f};
        Vec3 i_b_ang{0.0f, 0.0f, 0.0f};
        float eff_mass = 0.0f;
        float bias = 0.0f;
        float gamma = 0.0f;
        float min_lambda = -1e30f;
        float max_lambda = 1e30f;
        float* lambda_ptr = nullptr;
        bool is_angular = false;
        bool counts_for_break = true;
    };

    struct JointRecord {
        JointDesc desc{};
        uint32_t idx_a = UINT32_MAX;
        uint32_t idx_b = UINT32_MAX; // UINT32_MAX => static world anchor
        Quat q_ref{Quat::identity()};
        float rest_length = 0.0f;
        bool broken = false;

        // Warm-start accumulated impulses
        float lambda_lin[3]{0.0f, 0.0f, 0.0f};
        float lambda_ang[3]{0.0f, 0.0f, 0.0f};
        float lambda_limit = 0.0f;
        float lambda_motor = 0.0f;

        // Prepared rows for the current substep (up to 8 rows per joint)
        uint32_t row_offset = 0;
        uint32_t row_count = 0;
    };

    struct JointSlot {
        JointRecord joint{};
        uint32_t generation = 1;
        bool alive = false;
    };

    struct PlaneInfo {
        uint32_t idx = 0;
        Vec3 normal{0.0f, 1.0f, 0.0f};
        float d = 0.0f;
    };

    static constexpr uint32_t kIndexBits = 22u;
    static constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1u;
    static constexpr uint32_t kMaxGeneration = (1u << (32u - kIndexBits)) - 2u;

    [[nodiscard]] static uint32_t pack_handle(uint32_t index, uint32_t gen) noexcept {
        return (gen << kIndexBits) | (index & kIndexMask);
    }

    struct StepFrameScope {
        PhysicsWorld* world = nullptr;
        int64_t start_ns = 0;
        uint32_t substeps = 0;
        bool active = false;

        StepFrameScope(PhysicsWorld* w, float dt) noexcept;
        ~StepFrameScope() noexcept;
        StepFrameScope(const StepFrameScope&) = delete;
        StepFrameScope& operator=(const StepFrameScope&) = delete;
    };

    static constexpr double kAccumulatorEpsilon = 1e-6;

    [[nodiscard]] int32_t resolve_index(BodyHandle handle) const noexcept;
    [[nodiscard]] int32_t resolve_joint_index(JointHandle handle) const noexcept;
    [[nodiscard]] bool are_joint_non_colliding(uint32_t ia, uint32_t ib) const noexcept;
    void destroy_joints_for_body(uint32_t body_idx) noexcept;
    void prepare_joints(float dt);
    void warm_start_joints();
    void solve_joints_velocity();
    void evaluate_joint_breakage(float dt);

    void compute_mass_properties(Body& b) noexcept;
    void update_world_inertia(Body& b) noexcept;
    [[nodiscard]] JointHandle create_joint_internal(const JointDesc& desc, bool wake_bodies);
    void wake_index(uint32_t idx);
    void wake_body_or_neighbors(uint32_t idx);
    void wake_bodies_in_aabb(const AABB& aabb);
    void wake_bodies_near_plane(const ColliderShape& plane, Vec3 pos, Quat rot);
    [[nodiscard]] bool try_begin_substep(uint32_t substeps_so_far) noexcept;
    void clear_frame_forces() noexcept;
    void clear_step_forces() noexcept;
    void step_fixed_keep_frame_forces(float dt);
    void step_substep(float dt);
    void build_islands_and_sleep(float dt);
    void finalize_contact_events_and_callbacks(size_t event_begin_idx);

    [[nodiscard]] static uint64_t pair_key(uint32_t a, uint32_t b) noexcept {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
    }

    Vec3 gravity_{0.0f, -9.81f, 0.0f};
    double accumulator_ = 0.0;
    uint64_t rng_seed_ = 0ULL;
    uint64_t rng_state_ = 0x853C49E6748FEA9BULL;
    uint64_t sync_epoch_ = 0;
    bool in_fixed_step_ = false;
    bool in_step_frame_scope_ = false;

    DynamicBvh bvh_;
    detail::PhysicsVector<BodySlot> slots_;
    detail::PhysicsVector<uint32_t> free_indices_;
    detail::PhysicsVector<uint32_t> plane_indices_;
    detail::PhysicsVector<uint32_t> frame_force_indices_;

    detail::PhysicsVector<JointSlot> joint_slots_;
    detail::PhysicsVector<uint32_t> free_joint_indices_;
    detail::PhysicsVector<uint32_t> active_joint_indices_;
    detail::PhysicsVector<JointRow> active_joint_rows_;

    detail::PhysicsVector<SolverManifold> active_manifolds_;
    detail::PhysicsVector<SolverPoint> active_points_;
    detail::PhysicsVector<SolverVel> solver_vels_;
    detail::PhysicsVector<SolverPseudo> solver_pseudos_;
    FlatManifoldCache cache_prev_;
    FlatManifoldCache cache_curr_;

    // Deterministic contact & trigger event tracking (all MemoryTag::Physics)
    detail::PhysicsVector<ActivePairRecord> prev_active_pairs_;
    detail::PhysicsVector<ActivePairRecord> curr_active_pairs_;
    detail::PhysicsVector<ContactEvent> pending_destroy_exits_;
    detail::PhysicsVector<ContactEvent> last_step_events_;
    CollisionCallback collision_callback_{};
    TriggerCallback trigger_callback_{};

    // Scratch buffers reused across substeps to avoid per-step heap churn
    detail::PhysicsVector<uint32_t> awake_dynamic_indices_;
    detail::PhysicsVector<uint32_t> kinematic_indices_;
    detail::PhysicsVector<PlaneInfo> plane_infos_;
    detail::PhysicsVector<uint32_t> query_scratch_;
    detail::PhysicsVector<uint32_t> wake_queue_;
    detail::PhysicsVector<uint8_t> wake_visited_;
    detail::PhysicsVector<uint32_t> uf_parent_;
    detail::PhysicsVector<float> island_min_timer_;
    detail::PhysicsVector<uint8_t> island_has_awake_;
    detail::PhysicsVector<uint8_t> processed_awake_;

    PhysicsStats stats_{};
    uint64_t recycled_body_count_ = 0ULL;
    uint64_t generation_wrap_count_ = 0ULL;
};

template <typename PreStepFn, typename PostStepFn>
    requires std::invocable<PreStepFn&, float> && std::invocable<PostStepFn&, float>
uint32_t PhysicsWorld::step(float dt, PreStepFn&& on_pre_step, PostStepFn&& on_post_step) {
    StepFrameScope scope(this, dt);
    if (!scope.active) {
        return 0;
    }

    while (try_begin_substep(scope.substeps)) {
        {
            struct FixedStepGuard {
                PhysicsWorld* w;
                explicit FixedStepGuard(PhysicsWorld* world) noexcept : w(world) {
                    w->in_fixed_step_ = true;
                }
                ~FixedStepGuard() noexcept {
                    w->in_fixed_step_ = false;
                }
            } guard(this);
            on_pre_step(kFixedTimestep);
        }
        step_substep(kFixedTimestep);
        ++scope.substeps;
        on_post_step(kFixedTimestep);
    }

    return scope.substeps;
}

template <typename PreStepFn>
    requires std::invocable<PreStepFn&, float>
void PhysicsWorld::step_fixed_with_callback(float dt, PreStepFn&& on_pre_step) {
    {
        struct FixedStepGuard {
            PhysicsWorld* w;
            explicit FixedStepGuard(PhysicsWorld* world) noexcept : w(world) {
                w->in_fixed_step_ = true;
            }
            ~FixedStepGuard() noexcept {
                w->in_fixed_step_ = false;
            }
        } guard(this);
        on_pre_step(dt);
    }
    step_fixed_keep_frame_forces(dt);
}

} // namespace stratum::physics
