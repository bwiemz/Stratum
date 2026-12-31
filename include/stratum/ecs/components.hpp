#pragma once

#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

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

// Optional double-precision canonical world coordinate for camera-relative GPU rendering
// and floating-origin tracking at +/-2 km .. +/-10,000 km.
struct WorldCoordComponent {
    WorldCoord3 position{0.0, 0.0, 0.0};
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
    // Rank 20 Visual Material Graph custom shader pipeline ID (0 = standard PBR pipeline)
    uint64_t custom_material_id = 0u;
    // Rank 28 Virtual Texturing asset ID (0 = standard texture path)
    uint64_t virtual_tex_id = 0u;
    // Full RGB emissive chromaticity factor ([0,0,0] = legacy albedo-tinted emissive)
    Float3 emissive_color{0.0f, 0.0f, 0.0f};
    // Rank 11 P2: Per-entity runtime .stmat v2 parameter overrides (updated via GPU SSBO without shader recompile)
    std::vector<std::pair<std::string, Float4>> param_overrides{};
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
    bool force_history_reset = false;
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
    Plane = 3,
    Heightfield = 4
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

struct ParticleEmitterComponent {
    uint32_t seed = 1337u;
    uint32_t max_particles = 256u;
    float spawn_rate = 24.0f;
    uint32_t burst_count = 0u;
    float burst_interval = 0.0f;
    float lifetime_min = 0.6f;
    float lifetime_max = 1.4f;
    uint8_t shape = 0u; // 0=Point, 1=Sphere, 2=Cone, 3=Box, 4=Circle
    float shape_radius = 0.35f;
    float cone_angle_deg = 25.0f;
    Float3 box_extents{0.5f, 0.5f, 0.5f};
    Float3 emit_direction{0.0f, 1.0f, 0.0f};
    float speed_min = 1.0f;
    float speed_max = 2.5f;
    float spread_deg = 15.0f;
    float gravity_scale = 0.0f;
    float drag = 0.25f;
    float angular_vel_min = -1.5f;
    float angular_vel_max = 1.5f;
    uint8_t space = 0u;      // 0=World, 1=Local
    uint8_t blend_mode = 0u; // 0=Additive, 1=AlphaBlend
    float soft_fade_dist = 0.4f;

    Float4 color_keys[4]{
        {1.0f, 0.92f, 0.65f, 1.0f},
        {1.0f, 0.48f, 0.12f, 0.85f},
        {0.65f, 0.16f, 0.04f, 0.35f},
        {0.20f, 0.05f, 0.02f, 0.0f}
    };
    float color_times[4]{0.0f, 0.35f, 0.72f, 1.0f};
    uint32_t color_key_count = 4u;

    float size_keys[4]{0.16f, 0.28f, 0.18f, 0.04f};
    float size_times[4]{0.0f, 0.25f, 0.70f, 1.0f};
    uint32_t size_key_count = 4u;

    // Sub-emitter configuration (0=None, 1=OnDeath, 2=OnBirth)
    uint8_t sub_emitter_trigger = 0u;
    uint32_t sub_emitter_count = 3u;
    float sub_emitter_speed_min = 1.2f;
    float sub_emitter_speed_max = 3.0f;
    float sub_emitter_lifetime_min = 0.25f;
    float sub_emitter_lifetime_max = 0.55f;
    float sub_emitter_size_start = 0.10f;
    float sub_emitter_size_end = 0.01f;
    Float4 sub_emitter_color_start{1.0f, 0.88f, 0.42f, 1.0f};
    Float4 sub_emitter_color_end{1.0f, 0.22f, 0.02f, 0.0f};
    float sub_emitter_gravity_scale = 0.6f;
    float sub_emitter_drag = 0.4f;
    std::string sub_emitter_target;

    // Ribbon trail configuration
    bool ribbon_enabled = false;
    uint32_t ribbon_max_points = 32u;
    float ribbon_lifetime = 0.65f;
    float ribbon_min_dist = 0.05f;
    float ribbon_width_start = 0.22f;
    float ribbon_width_end = 0.02f;
    Float4 ribbon_color_start{1.0f, 0.78f, 0.25f, 0.95f};
    Float4 ribbon_color_end{0.95f, 0.32f, 0.05f, 0.0f};

    std::string texture_uri;
    std::string vfx_uri;
    uint64_t texture_asset_id = 0u;
    bool looping = true;
    bool enabled = true;
    bool use_gpu_compute = true;
};

struct TerrainComponent {
    std::string heightmap_uri; // Optional .stheight / .png / .ppm; empty => procedural FBM
    uint32_t width = 65u;
    uint32_t depth = 65u;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
    float height_scale = 12.0f;

    // Deterministic procedural landscape parameters (used when heightmap_uri is empty)
    uint32_t procedural_seed = 1337u;
    uint32_t procedural_octaves = 5u;
    float procedural_frequency = 0.035f;
    float procedural_lacunarity = 2.05f;
    float procedural_gain = 0.5f;
    float procedural_ridge = 0.25f;
    float flat_center_radius = 0.0f;
    float flat_center_blend = 0.0f;
    float flat_center_height = 0.0f;
    Float2 flat_center_xz{0.0f, 0.0f};

    // Auto-splat weights by slope/height
    float rock_slope_deg = 32.0f;
    float snow_height_frac = 0.72f;
    float dirt_height_frac = 0.25f;

    // 4-layer splatmap PBR material definitions (Grass, Dirt, Rock, Snow defaults)
    std::array<Float3, 4> layer_albedo{
        Float3{0.24f, 0.42f, 0.18f},
        Float3{0.42f, 0.31f, 0.20f},
        Float3{0.40f, 0.41f, 0.44f},
        Float3{0.88f, 0.91f, 0.95f}
    };
    std::array<float, 4> layer_roughness{0.88f, 0.90f, 0.78f, 0.58f};
    std::array<float, 4> layer_metallic{0.0f, 0.0f, 0.05f, 0.0f};
    std::array<float, 4> layer_tiling{14.0f, 12.0f, 10.0f, 10.0f};
    std::array<std::string, 4> layer_albedo_uri{};
    std::array<uint64_t, 4> layer_albedo_tex_id{0u, 0u, 0u, 0u};

    // CDLOD quadtree settings
    uint32_t lod_max_depth = 4u;
    uint32_t leaf_grid_cells = 16u;
    float lod_distance_scale = 2.0f;
    float geometric_error_threshold = 0.08f;
    float skirt_depth = 0.75f;

    bool visible = true;
    bool cast_shadows = true;
    bool enable_collider = true;

    // Type-erased owning pointer to terrain::TerrainData (keeps stratum_ecs dependency-free).
    // Control block invokes ~TerrainData() automatically on World::clear() / destroy().
    std::shared_ptr<void> terrain_data{};
    uint32_t physics_body_handle = UINT32_MAX;
    uint64_t synced_physics_revision = 0u;
};

struct FoliageComponent {
    std::string foliage_uri;         // Optional pre-baked .stfoliage; empty => procedural layers
    std::string terrain_entity_name; // Optional; empty binds to same entity's terrain or first terrain in world
    bool visible = true;
    bool cast_shadows = true;
    float global_wind_strength = 1.0f;
    float global_cull_scale = 1.0f;

    // Type-erased owning pointer to terrain::FoliageData (keeps stratum_ecs dependency-free).
    // Control block invokes ~FoliageData() automatically on World::clear() / destroy().
    std::shared_ptr<void> foliage_data{};
    uint64_t source_desc_hash = 0u;
};

struct AiAgentComponent {
    uint64_t bt_asset_id = 0u;
    float sight_range = 16.0f;
    float fov_deg = 110.0f;
    float eye_height = 1.4f;
    float hearing_range = 18.0f;
    float hearing_threshold = 0.2f;
    float memory_duration_sec = 6.0f;
    uint32_t los_collision_mask = 1u;
    uint32_t team_id = 1u;
    Float3 patrol_a{0.0f, 0.0f, 0.0f};
    Float3 patrol_b{0.0f, 0.0f, 0.0f};
    bool has_patrol = false;
    bool enabled = true;
};

struct ClothComponent {
    // Procedural grid / cape layout (used when initializing ClothSim on first sync)
    uint32_t cols = 12u;
    uint32_t rows = 16u;
    float width = 1.2f;
    float height = 1.8f;
    float bottom_width = 1.2f;
    uint8_t pin_mode = 0u; // 0=TopEdge, 1=TopCorners, 2=LeftEdge, 3=CapeShoulders, 4=None

    // XPBD physics parameters
    float stretch_compliance = 1e-5f;
    float shear_compliance = 4e-5f;
    float bend_compliance = 2e-3f;
    float tether_max_stretch = 1.04f;
    float damping = 0.02f;
    float drag_coeff = 0.35f;
    float lift_coeff = 0.22f;
    Float3 wind_velocity{3.2f, 0.15f, 0.6f};
    float wind_turbulence = 0.65f;
    float gravity_scale = 1.0f;
    float friction = 0.45f;
    float half_thickness = 0.0025f;
    uint32_t substeps = 4u;
    uint32_t solver_iterations = 4u;

    // Self-collision & optional tearing
    bool enable_self_collision = true;
    float self_collision_thickness = 0.03f;
    bool enable_tearing = false;
    float tear_strain_threshold = 1.85f;

    // Skinned bone attachment (Rank 21 AnimationSystem)
    std::string skeleton_entity_name; // Empty => same entity or parent entity
    std::string attach_bone_name;     // Empty => entity transform only
    Float3 attach_offset{0.0f, 0.0f, 0.0f};

    // Colliders (ground plane, optional body capsule, nearby physics bodies)
    bool collide_with_physics_world = true;
    bool collide_with_ground = true;
    float ground_y = 0.0f;
    bool has_body_capsule = false;
    std::string capsule_entity_name;
    Float3 capsule_a{0.0f, 0.35f, 0.0f};
    Float3 capsule_b{0.0f, 1.35f, 0.0f};
    float capsule_radius = 0.35f;

    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;

    // Type-erased owning pointer to physics::ClothSim (keeps stratum_ecs dependency-free).
    // Control block invokes ~ClothSim() automatically on World::clear() / destroy().
    std::shared_ptr<void> cloth_sim{};
    uint64_t config_revision = 0u;
    uint64_t gpu_state_revision = 0u;
};

struct HairComponent {
    uint32_t guide_strand_count = 48u;
    uint32_t points_per_strand = 10u;
    uint32_t child_strands_per_guide = 4u;
    uint32_t spline_subdivisions = 2u;

    float strand_length = 0.58f;
    float root_width = 0.018f;
    float tip_width = 0.0025f;
    float scalp_radius = 0.21f;
    float clump_radius = 0.024f;
    float frizz_amplitude = 0.005f;

    // XPBD strand solver parameters
    float stretch_compliance = 1e-6f;
    float bend_compliance = 4e-4f;
    float lra_max_stretch = 1.02f;
    float damping = 0.03f;
    float friction = 0.35f;
    Float3 wind_velocity{2.4f, 0.12f, 0.55f};
    float wind_turbulence = 0.70f;
    float gravity_scale = 1.0f;
    uint32_t substeps = 4u;
    uint32_t solver_iterations = 4u;
    uint32_t seed = 3101u;

    // Marschner / Kajiya-Kay dual-lobe anisotropic shading parameters
    Float3 root_color{0.16f, 0.07f, 0.03f};
    Float3 tip_color{0.44f, 0.21f, 0.08f};
    float roughness = 0.32f;
    float azimuthal_roughness = 0.35f;
    float shift_deg = -6.0f;
    float specular_intensity = 1.35f;
    float secondary_specular_intensity = 0.90f;
    float transmission_intensity = 0.55f;
    float root_ao = 0.35f;

    // Scalp bone attachment (Rank 21 AnimationSystem)
    std::string skeleton_entity_name;
    std::string scalp_bone_name;
    Float3 scalp_offset{0.0f, 0.0f, 0.0f};

    // Head & shoulder collision capsules (in scalp/entity local coordinates)
    bool has_head_capsule = true;
    Float3 head_capsule_a{0.0f, -0.04f, 0.0f};
    Float3 head_capsule_b{0.0f,  0.04f, 0.0f};
    float head_capsule_radius = 0.19f;
    bool has_shoulder_capsule = false;
    Float3 shoulder_capsule_a{-0.28f, -0.30f, 0.0f};
    Float3 shoulder_capsule_b{ 0.28f, -0.30f, 0.0f};
    float shoulder_capsule_radius = 0.18f;

    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;

    // Type-erased owning pointer to physics::HairSim (keeps stratum_ecs dependency-free).
    // Control block invokes ~HairSim() automatically on World::clear() / destroy().
    std::shared_ptr<void> hair_sim{};
    uint64_t config_revision = 0u;
    uint64_t gpu_state_revision = 0u;
};

// Rank 32 Hillaire (2020) Physical Sky-Atmosphere LUT parameters (trivially copyable POD).
struct AtmosphereComponent {
    float planet_radius_km = 6360.0f;
    float atmosphere_height_km = 100.0f;
    Float3 rayleigh_scattering_km{5.802e-3f, 13.558e-3f, 33.100e-3f};
    float rayleigh_scale_height_km = 8.0f;
    float mie_scattering_km = 3.996e-3f;
    float mie_absorption_km = 0.440e-3f;
    float mie_scale_height_km = 1.2f;
    float mie_anisotropy = 0.80f;
    Float3 ozone_absorption_km{0.650e-3f, 1.881e-3f, 0.085e-3f};
    float ozone_center_altitude_km = 25.0f;
    float ozone_half_width_km = 15.0f;
    Float3 ground_albedo{0.30f, 0.30f, 0.30f};
    float sun_angular_radius_deg = 0.545f;
    float sun_illuminance = 16.0f;
    float aerial_perspective_strength = 1.0f;
    float multi_scattering_factor = 1.0f;
    float aerial_max_distance_km = 32.0f;
    float sun_elevation_deg = 42.0f;
    float sun_azimuth_deg = 215.0f;
    bool drive_directional_sun = false; // If true, sun_elevation/azimuth drive scene DirectionalLightComponent
    bool enabled = true;
};

// Rank 32 Temporal Multi-Scattering Volumetric Cloud Layer parameters (trivially copyable POD).
struct VolumetricCloudComponent {
    float altitude_bottom_m = 1400.0f;
    float altitude_top_m = 4000.0f;
    float coverage = 0.52f;
    float density = 0.042f;
    float silver_lining_g0 = 0.78f;
    float silver_lining_g1 = -0.32f;
    float phase_blend = 0.68f;
    float powder_strength = 0.82f;
    float multi_scatter_atten = 0.50f;
    float multi_scatter_contrib = 0.55f;
    float multi_scatter_eccen = 0.50f;
    Float3 wind_velocity{18.0f, 0.0f, 9.0f};
    float shadow_strength = 0.65f;
    float shape_scale = 1.0f;
    float detail_scale = 4.0f;
    float weather_scale = 1.0f;
    float temporal_blend = 0.90f;
    uint32_t noise_seed = 1337u;
    bool enabled = true;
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
