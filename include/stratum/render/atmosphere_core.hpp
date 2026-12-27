#pragma once

#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"

#include <cstdint>

namespace stratum::render {

// Hillaire (2020) Production Sky-Atmosphere LUT dimensions.
inline constexpr uint32_t kAtmoTransmittanceWidth = 256u;
inline constexpr uint32_t kAtmoTransmittanceHeight = 64u;
inline constexpr uint32_t kAtmoMultiScatterSize = 32u;
inline constexpr uint32_t kAtmoSkyViewWidth = 192u;
inline constexpr uint32_t kAtmoSkyViewHeight = 108u;
inline constexpr uint32_t kAtmoAerialWidth = 32u;
inline constexpr uint32_t kAtmoAerialHeight = 32u;
inline constexpr uint32_t kAtmoAerialDepth = 32u;

// Procedural volumetric cloud 3D noise & weather map dimensions.
inline constexpr uint32_t kCloudBaseNoiseSize = 128u;
inline constexpr uint32_t kCloudDetailNoiseSize = 32u;
inline constexpr uint32_t kCloudWeatherMapSize = 256u;
inline constexpr uint32_t kCloudShadowMapSize = 256u;

// Physical sky-atmosphere parameters (all radii/heights in km, scattering/absorption in 1/km).
// Defaults follow Sebastien Hillaire (EGSR 2020) Table 1 Earth atmosphere model.
struct AtmosphereParams {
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

    [[nodiscard]] constexpr float top_radius_km() const noexcept {
        return planet_radius_km + atmosphere_height_km;
    }

    constexpr bool operator==(const AtmosphereParams&) const = default;
};

// Volumetric cloud layer & multi-scattering shading parameters.
struct VolumetricCloudParams {
    float altitude_bottom_m = 1400.0f;
    float altitude_top_m = 4000.0f;
    float coverage = 0.52f;                 // [0..1] (0=clear, ~0.52=cumulus, ~0.88+=overcast)
    float density = 0.042f;                 // Extinction multiplier (1/m)
    float silver_lining_g0 = 0.78f;         // Primary forward Mie lobe eccentricity
    float silver_lining_g1 = -0.32f;        // Back-scatter lobe eccentricity
    float phase_blend = 0.68f;              // Weight between g0 and g1
    float powder_strength = 0.82f;          // Beer-Powder dark-edge sugar effect
    float multi_scatter_atten = 0.50f;      // Octave attenuation (a)
    float multi_scatter_contrib = 0.55f;    // Octave luminance contribution (b)
    float multi_scatter_eccen = 0.50f;      // Octave phase eccentricity attenuation (c)
    Float3 wind_velocity{18.0f, 0.0f, 9.0f};
    float shadow_strength = 0.65f;          // Ground/terrain cloud shadow attenuation strength
    float shape_scale = 1.0f;
    float detail_scale = 4.0f;
    float weather_scale = 1.0f;
    float temporal_blend = 0.90f;           // History blend weight for temporal reprojection
    uint32_t noise_seed = 1337u;
    bool enabled = true;

    constexpr bool operator==(const VolumetricCloudParams&) const = default;
};

struct MediumDensitySample {
    float rayleigh = 0.0f;
    float mie = 0.0f;
    float ozone = 0.0f;
};

// Physically derived sun + sky + cloud ambient lighting for synchronizing Renderer/IBL/DDGI.
struct PhysicalSkyLighting {
    Float3 sun_transmittance{1.0f, 1.0f, 1.0f};
    Float3 sun_color{1.0f, 0.96f, 0.90f};
    float sun_intensity = 3.0f;
    Float3 zenith_radiance{0.18f, 0.36f, 0.78f};
    Float3 horizon_radiance{0.58f, 0.68f, 0.84f};
    Float3 ambient_color{0.14f, 0.17f, 0.24f};
    float cloud_sun_attenuation = 1.0f;
};

[[nodiscard]] AtmosphereParams atmosphere_params_from_component(const ecs::AtmosphereComponent& c) noexcept;
[[nodiscard]] VolumetricCloudParams cloud_params_from_component(const ecs::VolumetricCloudComponent& c) noexcept;

// Computes Stratum DirectionalLightComponent::direction (points FROM sun TO world, y < 0 when above horizon)
// from solar elevation (deg, 0=horizon, 90=zenith, negative=below horizon) and azimuth (deg, 0=+Z, 90=+X).
[[nodiscard]] Vec3 sun_direction_from_angles(float elevation_deg, float azimuth_deg) noexcept;

// Inverse of sun_direction_from_angles: extracts solar elevation & azimuth in degrees from light direction.
void solar_angles_from_direction(Vec3 light_direction,
                                 float& out_elevation_deg,
                                 float& out_azimuth_deg) noexcept;

// Analytic ray-sphere intersection against a sphere centered at origin of radius `radius`.
// Returns nearest non-negative distance t >= 0, or -1.0f if missed.
[[nodiscard]] float ray_sphere_intersect_nearest(Vec3 ro, Vec3 rd, float radius) noexcept;

// Returns true if ray hits sphere of radius `radius`, outputting sorted [t0, t1] (may be negative).
[[nodiscard]] bool ray_sphere_intersect_pair(Vec3 ro,
                                             Vec3 rd,
                                             float radius,
                                             float& out_t0,
                                             float& out_t1) noexcept;

// Evaluates physical Rayleigh, Mie, and Ozone (tent profile) normalized densities at `altitude_km`.
[[nodiscard]] MediumDensitySample evaluate_medium_density(float altitude_km,
                                                          const AtmosphereParams& params) noexcept;

// Hillaire (2020) Transmittance LUT parameterization <-> (radius_km, cos_zenith).
[[nodiscard]] Float2 transmittance_uv_from_rmu(float r_km,
                                               float mu,
                                               const AtmosphereParams& params) noexcept;
void rmu_from_transmittance_uv(Float2 uv,
                               const AtmosphereParams& params,
                               float& out_r_km,
                               float& out_mu) noexcept;

// Hillaire (2020) non-linear Sky-View LUT parameterization (high resolution near horizon).
[[nodiscard]] Float2 skyview_uv_from_angles(float view_zenith_cos,
                                            float light_view_azimuth_rad,
                                            float r_km,
                                            const AtmosphereParams& params) noexcept;

// Numerical optical depth and transmittance exp(-tau) along ray from `altitude_km` at zenith cosine `cos_zenith`
// to top of atmosphere (returns 0 if ray intersects planet below horizon).
[[nodiscard]] Vec3 compute_optical_depth_to_space(float altitude_km,
                                                  float cos_zenith,
                                                  const AtmosphereParams& params,
                                                  uint32_t integration_steps = 40u) noexcept;
[[nodiscard]] Vec3 compute_transmittance_to_space(float altitude_km,
                                                  float cos_zenith,
                                                  const AtmosphereParams& params,
                                                  uint32_t integration_steps = 40u) noexcept;

// Normalized phase functions (each integrates to 1.0 over the full 4*pi steradian sphere).
[[nodiscard]] float rayleigh_phase(float cos_theta) noexcept;
[[nodiscard]] float henyey_greenstein_phase(float cos_theta, float g) noexcept;
[[nodiscard]] float dual_lobe_hg_phase(float cos_theta,
                                       float g0,
                                       float g1,
                                       float blend) noexcept;

// Volumetric cloud Beer-Lambert + Beer-Powder multi-scattering energy helpers (bounded in [0, 1]).
[[nodiscard]] float beer_powder_transmittance(float optical_depth,
                                              float cos_theta,
                                              float powder_strength) noexcept;
[[nodiscard]] float multi_scatter_cloud_energy(float optical_depth,
                                               float cos_theta,
                                               const VolumetricCloudParams& params) noexcept;

// Pure-CPU single + approximate multi-scattering sky radiance reference evaluator.
// `view_dir` points from camera into sky; `sun_to_sky_dir` points from world TOWARD the sun (-light_dir).
[[nodiscard]] Vec3 evaluate_sky_radiance_cpu(Vec3 view_dir,
                                             Vec3 sun_to_sky_dir,
                                             float camera_altitude_km,
                                             const AtmosphereParams& params,
                                             uint32_t steps = 24u) noexcept;

// Derives physically-consistent directional sun color, intensity, zenith/horizon sky radiance,
// and ambient IBL tint from the active atmosphere & optional cloud layer.
[[nodiscard]] PhysicalSkyLighting compute_physical_sun_and_sky_lighting(
    Vec3 light_direction,
    float base_sun_intensity,
    const AtmosphereParams& atmo,
    const VolumetricCloudParams* clouds = nullptr) noexcept;

} // namespace stratum::render
