#pragma once

#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/bvh.hpp"
#include "stratum/physics/cloth_sim.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::physics {

struct HairSimDesc {
    uint32_t guide_strand_count = 48u;
    uint32_t points_per_strand = 10u;       // [3 .. 32]
    uint32_t child_strands_per_guide = 4u;  // [1 .. 16]
    uint32_t spline_subdivisions = 2u;      // [1 .. 4] Catmull-Rom subdivisions per segment

    float strand_length = 0.58f;
    float root_width = 0.018f;
    float tip_width = 0.0025f;
    float scalp_radius = 0.21f;
    float clump_radius = 0.024f;
    float frizz_amplitude = 0.005f;

    Float3 gravity{0.0f, -9.81f, 0.0f};
    Float3 wind_velocity{2.4f, 0.12f, 0.55f};
    float wind_turbulence = 0.70f;

    float stretch_compliance = 1e-6f;
    float bend_compliance = 4e-4f;
    float lra_max_stretch = 1.02f;
    float damping = 0.03f;
    float friction = 0.35f;

    uint32_t substeps = 4u;
    uint32_t solver_iterations = 4u;
    uint32_t seed = 3101u;
};

// GPU-compatible interpolated hair ribbon vertex (matches shaders/hair_sim.comp & hair_strand.vert).
struct alignas(16) HairRibbonVertex {
    Float4 curr_pos_width{0.0f, 0.0f, 0.0f, 0.01f}; // xyz = current world pos, w = half ribbon width
    Float4 prev_pos_t{0.0f, 0.0f, 0.0f, 0.0f};      // xyz = previous-frame world pos, w = t in [0..1]
    Float4 tangent_seed{0.0f, -1.0f, 0.0f, 0.5f};   // xyz = unit strand tangent, w = per-strand variation [0..1]
};
static_assert(sizeof(HairRibbonVertex) == 48);
static_assert(alignof(HairRibbonVertex) == 16);

struct HairSimSnapshot {
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> prev_frame_positions;
    std::vector<Float3> velocities;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
};

struct HairSimStats {
    uint32_t guide_strand_count = 0u;
    uint32_t points_per_strand = 0u;
    uint32_t total_child_strands = 0u;
    uint32_t interpolated_points_per_strand = 0u;
    uint32_t total_ribbon_vertices = 0u;
    float kinetic_energy = 0.0f;
    float max_segment_strain = 0.0f;
    bool has_non_finite = false;
};

// Deterministic wind turbulence field shared between CPU HairSim and shaders/hair_sim.comp.
[[nodiscard]] Vec3 evaluate_hair_wind(Vec3 world_pos,
                                      float sim_time,
                                      uint32_t strand_index,
                                      Vec3 base_wind,
                                      float turbulence) noexcept;

// Pure-CPU deterministic XPBD hair guide-strand solver + Catmull-Rom child-strand interpolator.
// Uses MemoryTag::Physics allocations exclusively (0 Vulkan/SDL3 deps, 0 leaks on destruction).
class HairSim {
public:
    static constexpr uint32_t kMaxPointsPerStrand = 32u;

    HairSim() = default;
    ~HairSim() = default;

    HairSim(const HairSim&) = default;
    HairSim& operator=(const HairSim&) = default;
    HairSim(HairSim&&) noexcept = default;
    HairSim& operator=(HairSim&&) noexcept = default;

    // Procedurally generates scalp-dome guide strands attached to `initial_scalp_world`.
    void init_scalp_cap(const HairSimDesc& desc, const Mat4& initial_scalp_world = Mat4::identity());

    // Initializes guide strands from explicit local-space root positions and initial growth directions.
    void init_from_guides(const HairSimDesc& desc,
                          std::span<const Float3> local_roots,
                          std::span<const Float3> local_dirs,
                          const Mat4& initial_scalp_world = Mat4::identity());

    void clear() noexcept;

    void set_desc(const HairSimDesc& desc) noexcept { desc_ = desc; }
    [[nodiscard]] const HairSimDesc& desc() const noexcept { return desc_; }

    // Projects initial guide strand points strictly outside initial colliders and resets
    // previous positions / velocities so tick 1 starts in collision-free equilibrium (zero pop).
    void resolve_initial_colliders(std::span<const ClothCollider> colliders) noexcept;

    // Advances hair guide strands deterministically by `dt` seconds with live scalp bone transform
    // and head/shoulder capsule/sphere colliders.
    void step(float dt,
              const Mat4& scalp_world_matrix,
              std::span<const ClothCollider> colliders = {});

    // Evaluates smooth Catmull-Rom cubic splines across all child strands around each guide strand,
    // populating `out_vertices` (`total_child_strands() * interpolated_points_per_strand()`).
    void interpolate_child_strands(std::vector<HairRibbonVertex>& out_vertices) const;
    void interpolate_child_strands(std::span<HairRibbonVertex> out_vertices) const noexcept;

    // Deterministic 64-bit FNV-1a state hash for replay verification.
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    // Lossless snapshot capture & restoration for Rank 19 Save-Game integration.
    [[nodiscard]] HairSimSnapshot capture_snapshot() const;
    bool restore_snapshot(const HairSimSnapshot& snap);

    [[nodiscard]] bool is_initialized() const noexcept { return !positions_.empty(); }
    [[nodiscard]] uint32_t guide_strand_count() const noexcept { return guide_count_; }
    [[nodiscard]] uint32_t points_per_strand() const noexcept { return points_per_strand_; }
    [[nodiscard]] uint32_t total_guide_points() const noexcept { return guide_count_ * points_per_strand_; }
    [[nodiscard]] uint32_t total_child_strands() const noexcept {
        return guide_count_ * std::max(desc_.child_strands_per_guide, 1u);
    }
    [[nodiscard]] uint32_t interpolated_points_per_strand() const noexcept {
        return (points_per_strand_ > 1u)
            ? ((points_per_strand_ - 1u) * std::max(desc_.spline_subdivisions, 1u) + 1u)
            : 0u;
    }
    [[nodiscard]] uint32_t total_ribbon_vertices() const noexcept {
        return total_child_strands() * interpolated_points_per_strand();
    }

    [[nodiscard]] std::span<const Float3> positions() const noexcept {
        return {positions_.data(), positions_.size()};
    }
    [[nodiscard]] std::span<const Float3> prev_positions() const noexcept {
        return {prev_positions_.data(), prev_positions_.size()};
    }
    [[nodiscard]] std::span<const Float3> prev_frame_positions() const noexcept {
        return {prev_frame_positions_.data(), prev_frame_positions_.size()};
    }
    [[nodiscard]] std::span<const Float3> velocities() const noexcept {
        return {velocities_.data(), velocities_.size()};
    }
    [[nodiscard]] std::span<const Float3> rest_local_positions() const noexcept {
        return {rest_local_positions_.data(), rest_local_positions_.size()};
    }
    [[nodiscard]] std::span<const float> rest_segment_lengths() const noexcept {
        return {rest_seg_lengths_.data(), rest_seg_lengths_.size()};
    }
    [[nodiscard]] std::span<const float> rest_bend_lengths() const noexcept {
        return {rest_bend_lengths_.data(), rest_bend_lengths_.size()};
    }
    [[nodiscard]] float sim_time() const noexcept { return sim_time_; }
    [[nodiscard]] uint64_t step_count() const noexcept { return step_count_; }
    [[nodiscard]] HairSimStats stats() const noexcept;

private:
    HairSimDesc desc_{};
    uint32_t guide_count_ = 0u;
    uint32_t points_per_strand_ = 0u;

    detail::PhysicsVector<Float3> positions_;
    detail::PhysicsVector<Float3> prev_positions_;
    detail::PhysicsVector<Float3> prev_frame_positions_;
    detail::PhysicsVector<Float3> velocities_;
    detail::PhysicsVector<Float3> rest_local_positions_; // Local to scalp bone
    detail::PhysicsVector<float> rest_seg_lengths_;      // [guide * points]
    detail::PhysicsVector<float> rest_bend_lengths_;     // [guide * points] (distance k-1 <-> k+1)
    detail::PhysicsVector<float> rest_arc_lengths_;      // [guide * points] (cumulative from root)

    float sim_time_ = 0.0f;
    uint64_t step_count_ = 0u;
};

[[nodiscard]] HairSim& ensure_hair_sim(ecs::HairComponent& comp,
                                       const Mat4& scalp_world_matrix,
                                       uint64_t session_rng_seed = 0ULL);
[[nodiscard]] HairSim* get_hair_sim(ecs::HairComponent& comp) noexcept;
[[nodiscard]] const HairSim* get_hair_sim(const ecs::HairComponent& comp) noexcept;

[[nodiscard]] HairSimDesc hair_desc_from_component(const ecs::HairComponent& comp,
                                                   Vec3 world_gravity,
                                                   uint64_t session_rng_seed = 0ULL) noexcept;

// Resolves the live world-space scalp matrix (from linked skeleton bone or entity transform).
[[nodiscard]] Mat4 resolve_hair_scalp_matrix(const ecs::World& world,
                                             ecs::Entity hair_entity,
                                             const ecs::HairComponent& comp,
                                             const BoneMatrixLookupFn& bone_lookup = {},
                                             const BoneIndexLookupFn& bone_index_lookup = {});

// Collects live world-space head & shoulder colliders for a HairComponent.
void collect_hair_colliders_for_entity(const ecs::World& world,
                                       ecs::Entity hair_entity,
                                       const ecs::HairComponent& comp,
                                       const Mat4& scalp_world_matrix,
                                       std::vector<ClothCollider>& out_colliders);

// Steps all active HairComponent entities in `world` deterministically by `fixed_dt`.
void step_world_hair(ecs::World& world,
                     float fixed_dt,
                     Vec3 world_gravity,
                     const BoneMatrixLookupFn& bone_lookup = {},
                     const BoneIndexLookupFn& bone_index_lookup = {},
                     uint64_t session_rng_seed = 0ULL);

} // namespace stratum::physics
