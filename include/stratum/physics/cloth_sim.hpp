#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/bvh.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace stratum::physics {

class PhysicsWorld;

enum class ClothColliderType : uint8_t {
    Sphere = 0,
    Capsule = 1,
    Plane = 2
};

struct ClothCollider {
    ClothColliderType type = ClothColliderType::Sphere;
    Float3 center_a{0.0f, 0.0f, 0.0f}; // Sphere center or capsule endpoint A
    Float3 center_b{0.0f, 1.0f, 0.0f}; // Capsule endpoint B
    Float3 normal{0.0f, 1.0f, 0.0f};   // Plane unit normal
    float radius = 0.5f;               // Sphere/capsule radius
    float plane_offset = 0.0f;         // Plane distance along normal: dot(p, n) = offset
    float friction = 0.45f;
    float margin = 0.015f;

    [[nodiscard]] static ClothCollider make_sphere(Float3 center, float radius, float friction = 0.45f, float margin = 0.015f) noexcept {
        ClothCollider c{};
        c.type = ClothColliderType::Sphere;
        c.center_a = center;
        c.radius = radius;
        c.friction = friction;
        c.margin = margin;
        return c;
    }

    [[nodiscard]] static ClothCollider make_capsule(Float3 a, Float3 b, float radius, float friction = 0.45f, float margin = 0.015f) noexcept {
        ClothCollider c{};
        c.type = ClothColliderType::Capsule;
        c.center_a = a;
        c.center_b = b;
        c.radius = radius;
        c.friction = friction;
        c.margin = margin;
        return c;
    }

    [[nodiscard]] static ClothCollider make_plane(Float3 normal, float offset = 0.0f, float friction = 0.5f, float margin = 0.01f) noexcept {
        ClothCollider c{};
        c.type = ClothColliderType::Plane;
        c.normal = normal;
        c.plane_offset = offset;
        c.friction = friction;
        c.margin = margin;
        return c;
    }

    constexpr bool operator==(const ClothCollider&) const = default;
};

struct ClothBonePin {
    uint32_t vertex_index = 0u;
    uint32_t bone_index = 0u;
    Float3 local_offset{0.0f, 0.0f, 0.0f};

    constexpr bool operator==(const ClothBonePin&) const = default;
};

struct ClothStretchConstraint {
    uint32_t i0 = 0u;
    uint32_t i1 = 0u;
    float rest_length = 0.0f;
    float compliance = 1e-5f;
    float lambda = 0.0f;
    uint8_t active = 1u;
    uint8_t is_shear = 0u;
};

// Dihedral bend constraint across shared interior edge (i0, i1) with opposite vertices (i2, i3).
struct ClothBendConstraint {
    uint32_t i0 = 0u;
    uint32_t i1 = 0u;
    uint32_t i2 = 0u;
    uint32_t i3 = 0u;
    float rest_angle = 0.0f;
    float compliance = 2e-3f;
    float lambda = 0.0f;
    uint8_t active = 1u;
};

// Long-range attachment (tether) constraint from a pinned anchor to a free vertex.
struct ClothTetherConstraint {
    uint32_t anchor_index = 0u;
    uint32_t vertex_index = 0u;
    float max_distance = 0.0f;
};

struct ClothTriangle {
    uint32_t i0 = 0u;
    uint32_t i1 = 0u;
    uint32_t i2 = 0u;
    uint8_t torn = 0u;
};

struct ClothColorBatch {
    uint32_t offset = 0u;
    uint32_t count = 0u;
};

enum class ClothPinMode : uint8_t {
    TopEdge = 0,
    TopCorners = 1,
    LeftEdge = 2,
    CapeShoulders = 3,
    None = 4
};

struct ClothSimDesc {
    uint32_t cols = 12u;
    uint32_t rows = 16u;
    float width = 1.2f;
    float height = 1.8f;
    float bottom_width = 1.2f; // For tapered capes (bottom_width > width)
    ClothPinMode pin_mode = ClothPinMode::TopEdge;

    Float3 gravity{0.0f, -9.81f, 0.0f};
    Float3 wind_velocity{3.2f, 0.15f, 0.6f};
    float wind_turbulence = 0.65f;
    float drag_coeff = 0.35f;
    float lift_coeff = 0.22f;

    float stretch_compliance = 1e-5f;
    float shear_compliance = 4e-5f;
    float bend_compliance = 2e-3f;
    float tether_max_stretch = 1.04f;
    float damping = 0.02f;
    float friction = 0.45f;
    float half_thickness = 0.0025f;

    uint32_t substeps = 4u;
    uint32_t solver_iterations = 4u;

    bool enable_self_collision = true;
    float self_collision_thickness = 0.03f;

    bool enable_tearing = false;
    float tear_strain_threshold = 1.85f;
};

struct ClothSimSnapshot {
    std::vector<Float3> positions;
    std::vector<Float3> prev_positions;
    std::vector<Float3> velocities;
    std::vector<float> inv_masses;
    std::vector<uint8_t> stretch_active;
    std::vector<uint8_t> bend_active;
    std::vector<uint8_t> tri_torn;
    std::vector<ClothBonePin> bone_pins;
    float sim_time = 0.0f;
    uint64_t step_count = 0u;
    uint32_t torn_edge_count = 0u;
    uint32_t torn_triangle_count = 0u;
};

struct ClothSimStats {
    uint32_t vertex_count = 0u;
    uint32_t triangle_count = 0u;
    uint32_t stretch_constraint_count = 0u;
    uint32_t bend_constraint_count = 0u;
    uint32_t tether_constraint_count = 0u;
    uint32_t pinned_count = 0u;
    uint32_t self_collision_pairs_last_step = 0u;
    uint32_t torn_edge_count = 0u;
    uint32_t torn_triangle_count = 0u;
    float kinetic_energy = 0.0f;
    float max_stretch_strain = 0.0f;
    bool has_non_finite = false;
};

// Deterministic wind field shared between CPU ClothSim and shaders/cloth_sim.comp.
[[nodiscard]] Vec3 evaluate_cloth_wind(Vec3 world_pos,
                                       float sim_time,
                                       Vec3 base_wind,
                                       float turbulence) noexcept;

// Pure-CPU deterministic Extended Position-Based Dynamics (XPBD) cloth solver.
// Uses MemoryTag::Physics allocations exclusively (0 Vulkan/SDL3 deps, 0 leaks on destruction).
class ClothSim {
public:
    ClothSim() = default;
    ~ClothSim() = default;

    ClothSim(const ClothSim&) = default;
    ClothSim& operator=(const ClothSim&) = default;
    ClothSim(ClothSim&&) noexcept = default;
    ClothSim& operator=(ClothSim&&) noexcept = default;

    // Builds a structured rectangular banner/flag or tapered cape grid in world space
    // transformed by `initial_world_matrix`.
    void init_grid(const ClothSimDesc& desc, const Mat4& initial_world_matrix = Mat4::identity());

    // Builds cloth directly from an arbitrary triangle mesh.
    void init_from_mesh(const ClothSimDesc& desc,
                        std::span<const Float3> world_positions,
                        std::span<const Float2> uvs,
                        std::span<const uint32_t> triangle_indices,
                        std::span<const float> inv_masses);

    void clear() noexcept;

    void set_desc(const ClothSimDesc& desc) noexcept { desc_ = desc; }
    [[nodiscard]] const ClothSimDesc& desc() const noexcept { return desc_; }

    // Pinning and live skinned bone attachments (pulled from Rank 21 AnimationSystem).
    void set_pin(uint32_t vertex_index, bool pinned, Float3 world_pos);
    void set_pin_world_position(uint32_t vertex_index, Float3 world_pos) noexcept;
    void clear_bone_pins() noexcept { bone_pins_.clear(); }
    void add_bone_pin(uint32_t vertex_index, uint32_t bone_index, Float3 local_offset);
    void attach_pinned_vertices_to_bone(uint32_t bone_index, const Mat4& bone_world_matrix);

    // Advances the cloth simulation deterministically by `dt` seconds.
    void step(float dt,
              std::span<const ClothCollider> colliders = {},
              std::span<const Mat4> bone_world_matrices = {});

    // Recomputes area-weighted smooth vertex normals and tangents from active triangles.
    void recompute_normals() noexcept;

    // Generates a two-sided render MeshData (front + back surfaces with physical half-thickness)
    // in entity-local space via `inv_entity_world`.
    [[nodiscard]] assets::MeshData build_render_mesh_data(
        const Mat4& inv_entity_world = Mat4::identity()) const;

    // Packs deformed two-sided vertices (`2 * vertex_count()`) in-place into `out_vertices`
    // transformed into entity-local space via `inv_entity_world`.
    void pack_render_vertices(std::span<assets::PackedVertex> out_vertices,
                              const Mat4& inv_entity_world = Mat4::identity(),
                              Float4* out_local_bounding_sphere = nullptr) const noexcept;

    // Deterministic 64-bit FNV-1a state hash for replay verification.
    [[nodiscard]] uint64_t compute_state_hash() const noexcept;

    // Lossless snapshot capture & restoration for Rank 19 Save-Game integration.
    [[nodiscard]] ClothSimSnapshot capture_snapshot() const;
    bool restore_snapshot(const ClothSimSnapshot& snap);

    // Read-only accessors (also consumed by GPU ClothHairRenderer upload/parity).
    [[nodiscard]] bool is_initialized() const noexcept { return !positions_.empty(); }
    [[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(positions_.size()); }
    [[nodiscard]] uint32_t triangle_count() const noexcept { return static_cast<uint32_t>(triangles_.size()); }
    [[nodiscard]] uint32_t render_vertex_count() const noexcept {
        return desc_.enable_tearing ? (triangle_count() * 6u) : (vertex_count() * 2u);
    }
    [[nodiscard]] uint32_t render_index_count() const noexcept { return triangle_count() * 6u; }

    [[nodiscard]] std::span<const Float3> positions() const noexcept {
        return {positions_.data(), positions_.size()};
    }
    [[nodiscard]] std::span<const Float3> prev_positions() const noexcept {
        return {prev_positions_.data(), prev_positions_.size()};
    }
    [[nodiscard]] std::span<const Float3> velocities() const noexcept {
        return {velocities_.data(), velocities_.size()};
    }
    [[nodiscard]] std::span<const Float3> normals() const noexcept {
        return {normals_.data(), normals_.size()};
    }
    [[nodiscard]] std::span<const Float3> tangents() const noexcept {
        return {tangents_.data(), tangents_.size()};
    }
    [[nodiscard]] std::span<const Float2> uvs() const noexcept {
        return {uvs_.data(), uvs_.size()};
    }
    [[nodiscard]] std::span<const float> inv_masses() const noexcept {
        return {inv_masses_.data(), inv_masses_.size()};
    }
    [[nodiscard]] std::span<const ClothTriangle> triangles() const noexcept {
        return {triangles_.data(), triangles_.size()};
    }
    [[nodiscard]] std::span<const ClothStretchConstraint> stretch_constraints() const noexcept {
        return {stretch_constraints_.data(), stretch_constraints_.size()};
    }
    [[nodiscard]] std::span<const ClothBendConstraint> bend_constraints() const noexcept {
        return {bend_constraints_.data(), bend_constraints_.size()};
    }
    [[nodiscard]] std::span<const ClothTetherConstraint> tether_constraints() const noexcept {
        return {tether_constraints_.data(), tether_constraints_.size()};
    }
    [[nodiscard]] std::span<const ClothColorBatch> stretch_color_batches() const noexcept {
        return {stretch_batches_.data(), stretch_batches_.size()};
    }
    [[nodiscard]] std::span<const ClothColorBatch> bend_color_batches() const noexcept {
        return {bend_batches_.data(), bend_batches_.size()};
    }
    [[nodiscard]] std::span<const ClothBonePin> bone_pins() const noexcept {
        return {bone_pins_.data(), bone_pins_.size()};
    }
    [[nodiscard]] std::span<const uint32_t> vertex_tri_offsets() const noexcept {
        return {vtx_tri_offsets_.data(), vtx_tri_offsets_.size()};
    }
    [[nodiscard]] std::span<const uint32_t> vertex_tri_indices() const noexcept {
        return {vtx_tri_indices_.data(), vtx_tri_indices_.size()};
    }
    [[nodiscard]] float sim_time() const noexcept { return sim_time_; }
    [[nodiscard]] uint64_t step_count() const noexcept { return step_count_; }
    [[nodiscard]] ClothSimStats stats() const noexcept;

private:
    void build_topology_and_constraints();
    void build_constraint_colors();
    void build_tether_constraints();
    void build_adjacency_and_incident_tris();

    void apply_aerodynamic_forces(float h);
    void solve_stretch_constraints(float h);
    void solve_bend_constraints(float h);
    void solve_tether_constraints();
    void solve_colliders(std::span<const ClothCollider> colliders);
    void solve_self_collisions();
    void evaluate_tearing();
    [[nodiscard]] bool are_topological_neighbors(uint32_t a, uint32_t b) const noexcept;

    ClothSimDesc desc_{};
    detail::PhysicsVector<Float3> positions_;
    detail::PhysicsVector<Float3> prev_positions_;
    detail::PhysicsVector<Float3> velocities_;
    detail::PhysicsVector<Float3> normals_;
    detail::PhysicsVector<Float3> tangents_;
    detail::PhysicsVector<Float3> pin_targets_;
    detail::PhysicsVector<Float2> uvs_;
    detail::PhysicsVector<float> inv_masses_;
    detail::PhysicsVector<float> orig_inv_masses_;

    detail::PhysicsVector<ClothTriangle> triangles_;
    detail::PhysicsVector<ClothStretchConstraint> stretch_constraints_;
    detail::PhysicsVector<ClothBendConstraint> bend_constraints_;
    detail::PhysicsVector<ClothTetherConstraint> tether_constraints_;
    detail::PhysicsVector<ClothColorBatch> stretch_batches_;
    detail::PhysicsVector<ClothColorBatch> bend_batches_;
    detail::PhysicsVector<ClothBonePin> bone_pins_;

    // Sorted 1-ring topological adjacency for fast self-collision exclusion
    detail::PhysicsVector<uint32_t> adj_offsets_;
    detail::PhysicsVector<uint32_t> adj_neighbors_;

    // Precomputed incident triangle indices per vertex for deterministic normal recomputation
    detail::PhysicsVector<uint32_t> vtx_tri_offsets_;
    detail::PhysicsVector<uint32_t> vtx_tri_indices_;

    // Persistent spatial-hash scratch tables (zero per-step heap churn)
    detail::PhysicsVector<uint32_t> sh_cell_counts_;
    detail::PhysicsVector<uint32_t> sh_cell_starts_;
    detail::PhysicsVector<uint32_t> sh_cell_cursors_;
    detail::PhysicsVector<uint32_t> sh_sorted_verts_;
    detail::PhysicsVector<uint32_t> sh_vert_hashes_;

    float sim_time_ = 0.0f;
    uint64_t step_count_ = 0u;
    uint32_t self_collision_pairs_last_step_ = 0u;
    uint32_t torn_edge_count_ = 0u;
    uint32_t torn_triangle_count_ = 0u;
};

// Helper to create/sync a ClothSim inside `ClothComponent::cloth_sim` (type-erased shared_ptr<void>).
[[nodiscard]] ClothSim& ensure_cloth_sim(ecs::ClothComponent& comp,
                                         const Mat4& entity_world_matrix);
[[nodiscard]] ClothSim* get_cloth_sim(ecs::ClothComponent& comp) noexcept;
[[nodiscard]] const ClothSim* get_cloth_sim(const ecs::ClothComponent& comp) noexcept;

// Builds a ClothSimDesc directly from an ECS ClothComponent.
[[nodiscard]] ClothSimDesc cloth_desc_from_component(const ecs::ClothComponent& comp,
                                                     Vec3 world_gravity) noexcept;

// Collects live world-space ClothColliders relevant to an entity (ground plane, body capsule,
// and nearby PhysicsWorld sphere/capsule bodies).
void collect_cloth_colliders_for_entity(const ecs::World& world,
                                        ecs::Entity cloth_entity,
                                        const ecs::ClothComponent& comp,
                                        const PhysicsWorld* physics_world,
                                        std::vector<ClothCollider>& out_colliders);

// Callback returning world-space joint matrices for a skinned entity (e.g. from AnimationSystem).
using BoneMatrixLookupFn = std::function<bool(ecs::Entity skeleton_entity,
                                              std::vector<Mat4>& out_world_matrices)>;
using BoneIndexLookupFn = std::function<int32_t(ecs::Entity skeleton_entity,
                                                std::string_view bone_name)>;

// Steps all active ClothComponent entities in `world` deterministically by `fixed_dt`.
void step_world_cloth(ecs::World& world,
                      const PhysicsWorld* physics_world,
                      float fixed_dt,
                      Vec3 world_gravity,
                      const BoneMatrixLookupFn& bone_lookup = {},
                      const BoneIndexLookupFn& bone_index_lookup = {});

} // namespace stratum::physics
