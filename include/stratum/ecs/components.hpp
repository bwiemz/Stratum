#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace stratum::ecs {

struct PersistentIdComponent {
    uint64_t hi = 0;
    uint64_t lo = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return hi != 0 || lo != 0;
    }

    constexpr bool operator==(const PersistentIdComponent&) const = default;
};
static_assert(sizeof(PersistentIdComponent) == 16);
static_assert(std::is_trivially_copyable_v<PersistentIdComponent>);

struct NameComponent {
    char name[64]{};

    [[nodiscard]] std::string_view view() const noexcept {
        const size_t len = strnlen(name, sizeof(name));
        return std::string_view(name, len);
    }

    void set_name(std::string_view sv) noexcept {
        const size_t n = std::min(sv.size(), sizeof(name) - 1);
        if (n > 0) {
            std::memcpy(name, sv.data(), n);
        }
        std::memset(name + n, 0, sizeof(name) - n);
    }
};

struct TransformComponent {
    Float3 position{0.0f, 0.0f, 0.0f};
    Quat rotation{Quat::identity()};
    Float3 scale{1.0f, 1.0f, 1.0f};
    Mat4 world_matrix{Mat4::identity()};
    bool dirty = true;
};

struct HierarchyComponent {
    Entity parent = Entity::null();
    Entity first_child = Entity::null();
    Entity next_sibling = Entity::null();
};

enum class AlphaMode : uint8_t {
    Opaque = 0,
    Mask = 1,
    Blend = 2
};

struct MaterialComponent {
    Float4 base_color{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float emissive = 0.0f;
    uint32_t flags = 0;
    uint64_t albedo_tex_id = 0;
    uint64_t normal_tex_id = 0;
    uint64_t orm_tex_id = 0;
    uint64_t emissive_tex_id = 0;
    // Rank 11 PBR material extensions (backward-compatible defaults)
    float clearcoat = 0.0f;
    float clearcoat_roughness = 0.1f;
    float sheen = 0.0f;
    Float3 sheen_color{1.0f, 1.0f, 1.0f};
    float subsurface = 0.0f;
    Float3 subsurface_color{1.0f, 0.35f, 0.25f};
    uint8_t alpha_mode = 0u; // 0=Opaque, 1=Mask, 2=Blend
    float alpha_cutoff = 0.5f;
};

struct MeshRendererComponent {
    uint64_t mesh_asset_id = 0;
    Float3 bounds_min{0.0f, 0.0f, 0.0f};
    Float3 bounds_max{0.0f, 0.0f, 0.0f};
    bool visible = true;
    uint32_t lod_bias = 0;
    bool cast_shadows = true;
};

struct SkinnedMeshComponent {
    uint64_t skeleton_asset_id = 0;
    uint32_t active_clip_index = 0;
    float time_sec = 0.0f;
    float speed = 1.0f;
    bool playing = true;
    bool looping = true;
    uint32_t palette_offset = 0;
    uint32_t bone_count = 0;
    uint32_t state_machine_id = UINT32_MAX;
};

struct AudioSourceComponent {
    uint64_t clip_id = 0;
    float volume = 1.0f;
    float pitch = 1.0f;
    float min_distance = 1.0f;
    float max_distance = 50.0f;
    bool looping = false;
    bool spatial = true;
    bool playing = false;
    bool streamed = false;
    uint32_t voice_handle = UINT32_MAX;
};

struct AudioListenerComponent {
    float gain = 1.0f;
    bool primary = true;
};

struct ScriptComponent {
    uint64_t script_id = 0;
    uint32_t instance_handle = UINT32_MAX;
    bool enabled = true;
};

struct NetworkIdentityComponent {
    uint32_t net_id = 0;
    uint32_t owner_client_id = 0;
    float interest_radius = 100.0f;
    uint8_t authority = 0;
    bool replicated = true;
    uint32_t dirty_mask = 0;
};

struct CameraComponent {
    float fov_y_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool primary = true;
};

struct DirectionalLightComponent {
    Float3 direction{-0.4f, -1.0f, -0.3f};
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 3.0f;
    bool cast_shadows = true;
};

struct PointLightComponent {
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 10.0f;
    float range = 12.0f;
    bool cast_shadows = false;
};

struct SpotLightComponent {
    Float3 direction{0.0f, -1.0f, 0.0f};
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 15.0f;
    float range = 16.0f;
    float inner_cone_deg = 20.0f;
    float outer_cone_deg = 35.0f;
    bool cast_shadows = false;
};

struct AreaLightComponent {
    Float3 color{1.0f, 1.0f, 1.0f};
    Float3 right{1.0f, 0.0f, 0.0f};
    Float3 up{0.0f, 1.0f, 0.0f};
    float intensity = 10.0f;
    float width = 2.0f;
    float height = 1.0f;
    float range = 14.0f;
};

struct EnvironmentComponent {
    std::string sky_hdr_uri;
    float ibl_intensity = 1.0f;
    float fog_density = 0.0f;
    float fog_height_falloff = 0.15f;
    float fog_start = 0.0f;
    Float3 fog_color{0.55f, 0.65f, 0.78f};
};

enum class BodyType : uint8_t {
    Static = 0,
    Dynamic = 1,
    Kinematic = 2
};

enum class ShapeType : uint8_t {
    Sphere = 0,
    Box = 1,
    Capsule = 2,
    Plane = 3
};

struct RigidBodyDescComponent {
    BodyType type = BodyType::Dynamic;
    float mass = 1.0f;
    float restitution = 0.2f;
    float friction = 0.6f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    Float3 linear_velocity{0.0f, 0.0f, 0.0f};
    Float3 angular_velocity{0.0f, 0.0f, 0.0f};
    uint32_t body_handle = UINT32_MAX;
};

struct ColliderDescComponent {
    ShapeType shape = ShapeType::Box;
    Float3 half_extents{0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    Float3 plane_normal{0.0f, 1.0f, 0.0f};
    float plane_offset = 0.0f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    bool is_trigger = false;
    bool enable_ccd = false;
};

struct CharacterControllerComponent {
    float radius = 0.35f;
    float half_height = 0.55f;
    float max_slope_deg = 45.0f;
    float step_height = 0.35f;
    float skin_width = 0.02f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    Float3 velocity{0.0f, 0.0f, 0.0f};
    Float3 ground_normal{0.0f, 1.0f, 0.0f};
    uint32_t ground_body = UINT32_MAX;
    Entity ground_entity = Entity::null();
    bool grounded = false;
    bool hit_ceiling = false;
    bool hit_wall = false;
    bool stepped_up = false;
};

struct NavAgentComponent {
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    Float3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    bool enabled = true;
    uint32_t agent_handle = UINT32_MAX;
};

struct NavObstacleComponent {
    uint8_t shape = 0u; // 0=Box, 1=Cylinder
    Float3 half_extents{0.5f, 1.0f, 0.5f};
    float radius = 0.5f;
    float height = 2.0f;
    bool carve = true;
    uint32_t obstacle_handle = UINT32_MAX;
};

// Cleanly attaches `child` under `parent` (creating HierarchyComponent if needed),
// unlinking from any previous parent first and preventing self-parenting.
void attach_child(World& world, Entity child, Entity parent);

// Cleanly detaches `e` from its parent's sibling list and clears parent pointers
// on all of `e`'s direct children so no dangling Entity links remain.
void unlink_hierarchy(World& world, Entity e);

// Propagates local TransformComponent TRS -> world_matrix across hierarchies.
// Checks is_alive() on all HierarchyComponent links and guards against cycles.
void propagate_transforms(World& world);

} // namespace stratum::ecs
