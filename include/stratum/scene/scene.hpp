#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/reflection.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene_migration.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stratum::scene {

struct SceneSettings {
    Float3 gravity{0.0f, -9.81f, 0.0f};
    Float3 ambient{0.08f, 0.10f, 0.14f};
    // Rank 11 IBL & Exponential Height Fog settings (backward-compatible defaults)
    std::string sky_hdr;
    float ibl_intensity = 1.0f;
    float fog_density = 0.0f;
    float fog_height_falloff = 0.15f;
    float fog_start = 0.0f;
    Float3 fog_color{0.55f, 0.65f, 0.78f};
    // Rank 24 optional intro cinematic sequence URI (.stseq)
    std::string intro_sequence;

    bool operator==(const SceneSettings&) const = default;
};

struct SceneCamera {
    std::string name = "MainCamera";
    Float3 pos{0.0f, 5.0f, 12.0f};
    Float3 look_at{0.0f, 0.0f, 0.0f};
    float fov = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;
    bool primary = true;

    bool operator==(const SceneCamera&) const = default;
};

struct SceneLight {
    std::string name = "Sun";
    std::string type = "directional";
    Float3 dir{-0.4f, -1.0f, -0.3f};
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 3.0f;
    float range = 0.0f;
    float inner_cone_deg = 0.0f;
    float outer_cone_deg = 45.0f;
    Float2 size{2.0f, 1.0f};
    Float3 right{1.0f, 0.0f, 0.0f};
    Float3 up{0.0f, 1.0f, 0.0f};
    bool cast_shadows = true; // default true for directional, overridden to false on point/spot/area unless specified

    bool operator==(const SceneLight&) const = default;
};

struct SceneMaterial {
    Float4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float emissive = 0.0f;
    uint32_t flags = 0;
    std::string albedo_tex;
    std::string normal_tex;
    std::string orm_tex;
    std::string emissive_tex;
    // Rank 28 Virtual Texture URI (.stvt or vt://...)
    std::string virtual_tex;
    // Rank 11 PBR material extensions
    float clearcoat = 0.0f;
    float clearcoat_roughness = 0.1f;
    float sheen = 0.0f;
    Float3 sheen_color{1.0f, 1.0f, 1.0f};
    float subsurface = 0.0f;
    Float3 subsurface_color{1.0f, 0.35f, 0.25f};
    uint8_t alpha_mode = 0u; // 0=Opaque, 1=Mask, 2=Blend
    float alpha_cutoff = 0.5f;
    // Full RGB emissive chromaticity factor ([0,0,0] = legacy albedo-tinted emissive)
    Float3 emissive_color{0.0f, 0.0f, 0.0f};

    bool operator==(const SceneMaterial&) const = default;
};

struct SceneSkeleton {
    std::string uri{};
    uint32_t clip = 0;
    float speed = 1.0f;
    bool playing = true;
    bool looping = true;
    std::string anim_graph_uri{};

    bool operator==(const SceneSkeleton&) const = default;
};

struct SceneAudio {
    std::string uri;
    float volume = 1.0f;
    float pitch = 1.0f;
    float min_distance = 1.0f;
    float max_distance = 50.0f;
    bool looping = false;
    bool spatial = true;
    bool playing = true;
    bool streamed = false;

    bool operator==(const SceneAudio&) const = default;
};

struct SceneScript {
    std::string uri;
    std::string kind;
    bool enabled = true;

    bool operator==(const SceneScript&) const = default;
};

struct SceneNetwork {
    uint32_t net_id = 0;
    uint32_t owner_client_id = 0;
    float interest_radius = 100.0f;
    uint8_t authority = 0;
    bool replicated = true;

    constexpr bool operator==(const SceneNetwork&) const = default;
};

struct ScenePhysics {
    ecs::BodyType body = ecs::BodyType::Dynamic;
    float mass = 1.0f;
    float restitution = 0.2f;
    float friction = 0.6f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    ecs::ShapeType shape = ecs::ShapeType::Box;
    Float3 half_extents{0.5f, 0.5f, 0.5f};
    float radius = 0.5f;
    float half_height = 0.5f;
    Float3 plane_normal{0.0f, 1.0f, 0.0f};
    float plane_offset = 0.0f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;
    bool is_trigger = false;
    bool enable_ccd = false;

    constexpr bool operator==(const ScenePhysics&) const = default;
};

struct SceneCharacterController {
    float radius = 0.35f;
    float half_height = 0.55f;
    float max_slope_deg = 45.0f;
    float step_height = 0.35f;
    float skin_width = 0.02f;
    uint32_t collision_layer = 1u;
    uint32_t collision_mask = 0xFFFFFFFFu;

    constexpr bool operator==(const SceneCharacterController&) const = default;
};

struct SceneNavAgent {
    float radius = 0.35f;
    float height = 1.8f;
    float max_speed = 3.5f;
    float max_acceleration = 14.0f;
    Float3 target{0.0f, 0.0f, 0.0f};
    bool has_target = false;
    bool enabled = true;

    constexpr bool operator==(const SceneNavAgent&) const = default;
};

struct SceneNavObstacle {
    uint8_t shape = 0u; // 0=Box, 1=Cylinder
    Float3 half_extents{0.5f, 1.0f, 0.5f};
    float radius = 0.5f;
    float height = 2.0f;
    bool carve = true;

    constexpr bool operator==(const SceneNavObstacle&) const = default;
};

struct SceneParticleEmitter {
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

    std::array<Float4, 4> color_keys{
        Float4{1.0f, 0.92f, 0.65f, 1.0f},
        Float4{1.0f, 0.48f, 0.12f, 0.85f},
        Float4{0.65f, 0.16f, 0.04f, 0.35f},
        Float4{0.20f, 0.05f, 0.02f, 0.0f}
    };
    std::array<float, 4> color_times{0.0f, 0.35f, 0.72f, 1.0f};
    uint32_t color_key_count = 4u;

    std::array<float, 4> size_keys{0.16f, 0.28f, 0.18f, 0.04f};
    std::array<float, 4> size_times{0.0f, 0.25f, 0.70f, 1.0f};
    uint32_t size_key_count = 4u;

    uint8_t sub_emitter_trigger = 0u; // 0=None, 1=OnDeath, 2=OnBirth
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
    bool looping = true;
    bool enabled = true;
    bool use_gpu_compute = true;

    bool operator==(const SceneParticleEmitter&) const = default;
};

struct SceneTerrain {
    std::string heightmap_uri;
    uint32_t width = 65u;
    uint32_t depth = 65u;
    float world_size_x = 64.0f;
    float world_size_z = 64.0f;
    float height_scale = 12.0f;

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

    float rock_slope_deg = 32.0f;
    float snow_height_frac = 0.72f;
    float dirt_height_frac = 0.25f;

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

    uint32_t lod_max_depth = 4u;
    uint32_t leaf_grid_cells = 16u;
    float lod_distance_scale = 2.0f;
    float geometric_error_threshold = 0.08f;
    float skirt_depth = 0.75f;

    bool visible = true;
    bool cast_shadows = true;
    bool enable_collider = true;

    bool operator==(const SceneTerrain&) const = default;
};

struct SceneFoliageExclusionBox {
    Float3 min{0.0f, 0.0f, 0.0f};
    Float3 max{0.0f, 0.0f, 0.0f};

    bool operator==(const SceneFoliageExclusionBox&) const = default;
};

struct SceneFoliageLayer {
    std::string name = "Grass";
    std::string mesh = "proc://grass_tuft";
    Float4 albedo{0.24f, 0.50f, 0.17f, 1.0f};
    float roughness = 0.78f;
    float metallic = 0.0f;
    float alpha_cutoff = 0.5f;
    std::string albedo_tex;
    uint8_t placement_mode = 0u; // 0=PoissonDisk, 1=JitteredGrid
    float min_spacing = 1.5f;
    float density_scale = 1.0f;
    float min_height = -10000.0f;
    float max_height = 10000.0f;
    float max_slope_deg = 35.0f;
    int32_t splat_layer = -1; // -1 = any, 0..3 = specific splat channel
    float min_splat_weight = 0.35f;
    float min_scale = 0.8f;
    float max_scale = 1.25f;
    float align_to_normal = 0.5f;
    float wind_strength = 0.18f;
    float wind_frequency = 1.6f;
    float cull_distance = 90.0f;
    uint32_t seed = 1337u;
    uint32_t max_instances = 16384u;
    bool cast_shadows = true;
    bool double_sided = true;
    bool visible = true;
    std::vector<SceneFoliageExclusionBox> exclusion_boxes;
    uint32_t density_map_width = 0u;
    uint32_t density_map_height = 0u;
    std::vector<float> density_map_values;

    bool operator==(const SceneFoliageLayer&) const = default;
};

struct SceneFoliage {
    std::string foliage_uri;
    std::string terrain_entity;
    bool visible = true;
    bool cast_shadows = true;
    float global_wind_strength = 1.0f;
    float global_cull_scale = 1.0f;
    std::vector<SceneFoliageLayer> layers;

    bool operator==(const SceneFoliage&) const = default;
};

struct SceneAiAgent {
    std::string behavior_tree_uri{};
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

    bool operator==(const SceneAiAgent&) const = default;
};

struct SceneCloth {
    uint32_t cols = 12u;
    uint32_t rows = 16u;
    float width = 1.2f;
    float height = 1.8f;
    float bottom_width = 1.2f;
    uint8_t pin_mode = 0u; // 0=top_edge, 1=top_corners, 2=left_edge, 3=cape_shoulders, 4=none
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
    bool enable_self_collision = true;
    float self_collision_thickness = 0.03f;
    bool enable_tearing = false;
    float tear_strain_threshold = 1.85f;
    std::string skeleton_entity;
    std::string attach_bone;
    Float3 attach_offset{0.0f, 0.0f, 0.0f};
    bool collide_with_physics_world = true;
    bool collide_with_ground = true;
    float ground_y = 0.0f;
    bool has_body_capsule = false;
    std::string capsule_entity;
    Float3 capsule_a{0.0f, 0.35f, 0.0f};
    Float3 capsule_b{0.0f, 1.35f, 0.0f};
    float capsule_radius = 0.35f;
    bool use_gpu_compute = true;
    bool visible = true;
    bool cast_shadows = true;
    bool enabled = true;

    bool operator==(const SceneCloth&) const = default;
};

struct SceneHair {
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
    Float3 root_color{0.16f, 0.07f, 0.03f};
    Float3 tip_color{0.44f, 0.21f, 0.08f};
    float roughness = 0.32f;
    float azimuthal_roughness = 0.35f;
    float shift_deg = -6.0f;
    float specular_intensity = 1.35f;
    float secondary_specular_intensity = 0.90f;
    float transmission_intensity = 0.55f;
    float root_ao = 0.35f;
    std::string skeleton_entity;
    std::string scalp_bone;
    Float3 scalp_offset{0.0f, 0.0f, 0.0f};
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

    bool operator==(const SceneHair&) const = default;
};

struct SceneAtmosphere {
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
    bool drive_directional_sun = false;
    bool enabled = true;

    bool operator==(const SceneAtmosphere&) const = default;
};

struct SceneVolumetricClouds {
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

    bool operator==(const SceneVolumetricClouds&) const = default;
};

struct SceneEntity {
    EntityId id{};
    std::string name;
    std::string parent;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 rot{0.0f, 0.0f, 0.0f}; // Euler XYZ in degrees
    Float3 scale{1.0f, 1.0f, 1.0f};
    std::string mesh;
    std::string material_graph_uri;
    bool visible = true;
    std::optional<SceneMaterial> material;
    std::optional<ScenePhysics> physics;
    std::optional<SceneCharacterController> character_controller;
    std::optional<SceneNavAgent> nav_agent;
    std::optional<SceneNavObstacle> nav_obstacle;
    std::optional<SceneParticleEmitter> particle_emitter;
    std::optional<SceneTerrain> terrain;
    std::optional<SceneFoliage> foliage;
    std::optional<SceneSkeleton> skeleton;
    std::optional<SceneAudio> audio;
    std::optional<SceneScript> script;
    std::optional<SceneNetwork> network;
    std::optional<SceneAiAgent> ai_agent;
    std::optional<SceneCloth> cloth;
    std::optional<SceneHair> hair;
    std::optional<SceneAtmosphere> atmosphere;
    std::optional<SceneVolumetricClouds> volumetric_clouds;
    // Reflected custom / plugin component property bags keyed by canonical component name (sorted).
    std::vector<std::pair<std::string, JsonValue>> custom_components;

    [[nodiscard]] const JsonValue* find_custom_component(std::string_view comp_name) const noexcept {
        for (const auto& [k, v] : custom_components) {
            if (k == comp_name) return &v;
        }
        return nullptr;
    }

    [[nodiscard]] JsonValue* find_custom_component(std::string_view comp_name) noexcept {
        for (auto& [k, v] : custom_components) {
            if (k == comp_name) return &v;
        }
        return nullptr;
    }

    void set_custom_component(std::string comp_name, JsonValue obj) {
        for (auto& [k, v] : custom_components) {
            if (k == comp_name) {
                v = std::move(obj);
                return;
            }
        }
        custom_components.emplace_back(std::move(comp_name), std::move(obj));
        std::sort(custom_components.begin(), custom_components.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    bool remove_custom_component(std::string_view comp_name) noexcept {
        for (auto it = custom_components.begin(); it != custom_components.end(); ++it) {
            if (it->first == comp_name) {
                custom_components.erase(it);
                return true;
            }
        }
        return false;
    }

    bool operator==(const SceneEntity&) const = default;
};

struct PrefabOverride {
    EntityId target_local_id{};
    std::string target_path;
    std::string field_path;
    JsonValue value{};
    bool remove_component = false;

    bool operator==(const PrefabOverride&) const = default;
};

struct ScenePrefabInstance {
    EntityId instance_id{};
    std::string name;
    std::string prefab_uri;
    std::string parent;
    Float3 pos{0.0f, 0.0f, 0.0f};
    Float3 rot{0.0f, 0.0f, 0.0f};
    Float3 scale{1.0f, 1.0f, 1.0f};
    std::vector<PrefabOverride> overrides;

    bool operator==(const ScenePrefabInstance&) const = default;
};

struct SceneDocument {
    uint32_t schema_version = kCurrentSceneSchemaVersion;
    std::string name = "Untitled";
    SceneSettings settings;
    std::vector<SceneCamera> cameras;
    std::vector<SceneLight> lights;
    std::vector<SceneEntity> entities;
    std::vector<ScenePrefabInstance> prefab_instances;

    bool operator==(const SceneDocument&) const = default;
};

struct SceneResourceBinding {
    ecs::Entity entity = ecs::Entity::null();
    std::string uri;
    std::string extra;
    float param = 1.0f;
    bool flag = false;
};

struct EntityMap {
    std::unordered_map<std::string, ecs::Entity> entities;
    std::unordered_map<EntityId, ecs::Entity> by_id;
    std::unordered_map<std::string, ecs::Entity> cameras;
    std::unordered_map<std::string, ecs::Entity> lights;
    ecs::Entity environment = ecs::Entity::null();
    std::vector<SceneResourceBinding> skeleton_bindings;
    std::vector<SceneResourceBinding> audio_bindings;
    std::vector<SceneResourceBinding> script_bindings;
    std::vector<SceneResourceBinding> material_graph_bindings;
    std::vector<SceneResourceBinding> anim_graph_bindings;
    std::vector<SceneResourceBinding> ai_agent_bindings;
};

[[nodiscard]] Result<SceneDocument> parse_stscene(std::string_view src);
[[nodiscard]] Result<SceneDocument> load_stscene(const std::filesystem::path& path);
[[nodiscard]] std::string format_stscene(const SceneDocument& doc);
[[nodiscard]] Status save_stscene(const std::filesystem::path& path, const SceneDocument& doc);

[[nodiscard]] Result<SceneDocument> scene_from_json(const JsonValue& json);
[[nodiscard]] JsonValue scene_to_json(const SceneDocument& doc);

[[nodiscard]] Status validate_scene(const SceneDocument& doc);

[[nodiscard]] Result<EntityMap> instantiate_scene(const SceneDocument& doc,
                                                  ecs::World& world,
                                                  assets::AssetRegistry& registry,
                                                  const std::filesystem::path& base_dir = {});

// Collects all live mesh and texture asset IDs referenced by MeshRendererComponent and MaterialComponent.
void collect_world_asset_refs(const ecs::World& world,
                              std::unordered_set<uint64_t>& out_meshes,
                              std::unordered_set<uint64_t>& out_textures);

// Extracts all non-virtual external asset URIs referenced by a SceneDocument or .stscene file.
[[nodiscard]] std::vector<std::string> extract_scene_dependencies(const SceneDocument& doc);
[[nodiscard]] Result<std::vector<std::string>> extract_scene_dependencies(const std::filesystem::path& scene_path);

// --- Rank 11 Reflection Bridge (ECS TypeRegistry <-> SceneDocument / JsonValue) ---

[[nodiscard]] JsonValue property_value_to_json(const ecs::PropertyValue& val,
                                               const ecs::PropertyMeta* meta = nullptr);

[[nodiscard]] Result<ecs::PropertyValue> property_value_from_json(
    const JsonValue& j,
    ecs::PropertyType expected_type,
    const ecs::PropertyMeta* meta = nullptr);

[[nodiscard]] JsonValue component_desc_to_schema_json(const ecs::ComponentTypeDesc& desc);

[[nodiscard]] bool entity_has_reflected_component(const SceneEntity& entity,
                                                  std::string_view component_name) noexcept;

// Returns true iff `component_name.property_name` is writable AND genuinely backed by
// SceneEntity persistence (false for read-only fields, runtime-only asset/velocity IDs,
// NameComponent, and document-level Camera/Light components).
[[nodiscard]] bool is_entity_reflected_property_writable(std::string_view component_name,
                                                         std::string_view property_name) noexcept;

[[nodiscard]] Status attach_entity_reflected_component(SceneEntity& entity,
                                                       std::string_view component_name);

[[nodiscard]] Status remove_entity_reflected_component(SceneEntity& entity,
                                                       std::string_view component_name);

[[nodiscard]] Result<JsonValue> get_entity_reflected_property(const SceneEntity& entity,
                                                              std::string_view component_name,
                                                              std::string_view property_name);

[[nodiscard]] Status set_entity_reflected_property(
    SceneEntity& entity,
    std::string_view component_name,
    std::string_view property_name,
    const JsonValue& value,
    ecs::RangePolicy range_policy = ecs::RangePolicy::Reject);

[[nodiscard]] Status reset_entity_reflected_property(SceneEntity& entity,
                                                     std::string_view component_name,
                                                     std::string_view property_name);

[[nodiscard]] Status reset_entity_reflected_component(SceneEntity& entity,
                                                      std::string_view component_name);

[[nodiscard]] Result<JsonValue> serialize_entity_reflected_component(
    const SceneEntity& entity,
    std::string_view component_name,
    bool include_read_only = true);

[[nodiscard]] Status apply_reflected_component_json(
    SceneEntity& entity,
    std::string_view component_name,
    const JsonValue& props_obj,
    ecs::RangePolicy range_policy = ecs::RangePolicy::Reject);

[[nodiscard]] Result<JsonValue> get_world_component_property_json(
    const ecs::World& world,
    ecs::Entity entity,
    std::string_view component_name,
    std::string_view property_name);

[[nodiscard]] Status set_world_component_property_json(
    ecs::World& world,
    ecs::Entity entity,
    std::string_view component_name,
    std::string_view property_name,
    const JsonValue& value,
    ecs::RangePolicy range_policy = ecs::RangePolicy::Clamp);

[[nodiscard]] Result<JsonValue> inspect_world_entity_reflected_components(
    const ecs::World& world,
    ecs::Entity entity,
    bool include_read_only = true);

} // namespace stratum::scene
