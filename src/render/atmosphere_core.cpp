#include "stratum/render/atmosphere_core.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace stratum::render {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;
constexpr float kFourPi = 4.0f * kPi;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

[[nodiscard]] inline float safe_sqrt(float x) noexcept {
    return std::sqrt(std::max(x, 0.0f));
}

[[nodiscard]] inline Vec3 exp_vec3(Vec3 v) noexcept {
    return Vec3(std::exp(v.x), std::exp(v.y), std::exp(v.z));
}

} // namespace

AtmosphereParams atmosphere_params_from_component(const ecs::AtmosphereComponent& c) noexcept {
    AtmosphereParams p{};
    p.planet_radius_km = std::clamp(c.planet_radius_km, 100.0f, 100000.0f);
    p.atmosphere_height_km = std::clamp(c.atmosphere_height_km, 10.0f, 500.0f);
    p.rayleigh_scattering_km = Float3{
        std::max(c.rayleigh_scattering_km.x, 0.0f),
        std::max(c.rayleigh_scattering_km.y, 0.0f),
        std::max(c.rayleigh_scattering_km.z, 0.0f),
    };
    p.rayleigh_scale_height_km = std::clamp(c.rayleigh_scale_height_km, 0.5f, 50.0f);
    p.mie_scattering_km = std::max(c.mie_scattering_km, 0.0f);
    p.mie_absorption_km = std::max(c.mie_absorption_km, 0.0f);
    p.mie_scale_height_km = std::clamp(c.mie_scale_height_km, 0.1f, 20.0f);
    p.mie_anisotropy = std::clamp(c.mie_anisotropy, -0.95f, 0.95f);
    p.ozone_absorption_km = Float3{
        std::max(c.ozone_absorption_km.x, 0.0f),
        std::max(c.ozone_absorption_km.y, 0.0f),
        std::max(c.ozone_absorption_km.z, 0.0f),
    };
    p.ozone_center_altitude_km = std::clamp(c.ozone_center_altitude_km, 1.0f, p.atmosphere_height_km);
    p.ozone_half_width_km = std::clamp(c.ozone_half_width_km, 0.5f, p.atmosphere_height_km);
    p.ground_albedo = Float3{
        std::clamp(c.ground_albedo.x, 0.0f, 1.0f),
        std::clamp(c.ground_albedo.y, 0.0f, 1.0f),
        std::clamp(c.ground_albedo.z, 0.0f, 1.0f),
    };
    p.sun_angular_radius_deg = std::clamp(c.sun_angular_radius_deg, 0.1f, 5.0f);
    p.sun_illuminance = std::clamp(c.sun_illuminance, 0.1f, 100.0f);
    p.aerial_perspective_strength = std::clamp(c.aerial_perspective_strength, 0.0f, 4.0f);
    p.multi_scattering_factor = std::clamp(c.multi_scattering_factor, 0.0f, 4.0f);
    p.aerial_max_distance_km = std::clamp(c.aerial_max_distance_km, 1.0f, 200.0f);
    return p;
}

VolumetricCloudParams cloud_params_from_component(const ecs::VolumetricCloudComponent& c) noexcept {
    VolumetricCloudParams p{};
    p.altitude_bottom_m = std::clamp(c.altitude_bottom_m, 100.0f, 20000.0f);
    p.altitude_top_m = std::clamp(c.altitude_top_m, p.altitude_bottom_m + 200.0f, 30000.0f);
    p.coverage = std::clamp(c.coverage, 0.0f, 1.0f);
    p.density = std::clamp(c.density, 0.001f, 0.5f);
    p.silver_lining_g0 = std::clamp(c.silver_lining_g0, 0.0f, 0.95f);
    p.silver_lining_g1 = std::clamp(c.silver_lining_g1, -0.85f, 0.0f);
    p.phase_blend = std::clamp(c.phase_blend, 0.0f, 1.0f);
    p.powder_strength = std::clamp(c.powder_strength, 0.0f, 1.5f);
    p.multi_scatter_atten = std::clamp(c.multi_scatter_atten, 0.1f, 0.95f);
    p.multi_scatter_contrib = std::clamp(c.multi_scatter_contrib, 0.1f, 0.95f);
    p.multi_scatter_eccen = std::clamp(c.multi_scatter_eccen, 0.1f, 0.95f);
    p.wind_velocity = c.wind_velocity;
    p.shadow_strength = std::clamp(c.shadow_strength, 0.0f, 1.0f);
    p.shape_scale = std::clamp(c.shape_scale, 0.1f, 8.0f);
    p.detail_scale = std::clamp(c.detail_scale, 0.5f, 16.0f);
    p.weather_scale = std::clamp(c.weather_scale, 0.1f, 8.0f);
    p.temporal_blend = std::clamp(c.temporal_blend, 0.0f, 0.96f);
    p.noise_seed = c.noise_seed;
    p.enabled = c.enabled;
    return p;
}

Vec3 sun_direction_from_angles(float elevation_deg, float azimuth_deg) noexcept {
    const float el = std::clamp(elevation_deg, -89.9f, 89.9f) * kDegToRad;
    const float az = azimuth_deg * kDegToRad;
    const float cos_el = std::cos(el);
    // Vector pointing FROM world TOWARD sun
    const Vec3 to_sun(cos_el * std::sin(az), std::sin(el), cos_el * std::cos(az));
    // Stratum DirectionalLightComponent::direction points FROM sun TO world
    return normalize(-to_sun);
}

void solar_angles_from_direction(Vec3 light_direction,
                                 float& out_elevation_deg,
                                 float& out_azimuth_deg) noexcept {
    const float len2 = length_sq(light_direction);
    const Vec3 to_sun = (len2 > 1e-10f) ? normalize(-light_direction) : normalize(Vec3(0.4f, 1.0f, 0.3f));
    out_elevation_deg = std::asin(std::clamp(to_sun.y, -1.0f, 1.0f)) * kRadToDeg;
    out_azimuth_deg = std::atan2(to_sun.x, to_sun.z) * kRadToDeg;
}

bool ray_sphere_intersect_pair(Vec3 ro,
                               Vec3 rd,
                               float radius,
                               float& out_t0,
                               float& out_t1) noexcept {
    const float b = dot(ro, rd);
    const float c = dot(ro, ro) - radius * radius;
    const float disc = b * b - c;
    if (disc < 0.0f) {
        out_t0 = -1.0f;
        out_t1 = -1.0f;
        return false;
    }
    const float sd = std::sqrt(disc);
    out_t0 = -b - sd;
    out_t1 = -b + sd;
    return true;
}

float ray_sphere_intersect_nearest(Vec3 ro, Vec3 rd, float radius) noexcept {
    float t0 = -1.0f;
    float t1 = -1.0f;
    if (!ray_sphere_intersect_pair(ro, rd, radius, t0, t1)) {
        return -1.0f;
    }
    if (t1 < 0.0f) {
        return -1.0f;
    }
    return (t0 >= 0.0f) ? t0 : t1;
}

MediumDensitySample evaluate_medium_density(float altitude_km,
                                            const AtmosphereParams& params) noexcept {
    const float h = std::max(altitude_km, 0.0f);
    MediumDensitySample s{};
    s.rayleigh = std::exp(-h / std::max(params.rayleigh_scale_height_km, 1e-3f));
    s.mie = std::exp(-h / std::max(params.mie_scale_height_km, 1e-3f));
    const float oz_dist = std::abs(h - params.ozone_center_altitude_km) /
                          std::max(params.ozone_half_width_km, 1e-3f);
    s.ozone = std::max(0.0f, 1.0f - oz_dist);
    return s;
}

Float2 transmittance_uv_from_rmu(float r_km,
                                 float mu,
                                 const AtmosphereParams& params) noexcept {
    const float rb = params.planet_radius_km;
    const float rt = params.top_radius_km();
    const float r = std::clamp(r_km, rb, rt);
    const float m = std::clamp(mu, -1.0f, 1.0f);

    const float H = safe_sqrt(rt * rt - rb * rb);
    const float rho = safe_sqrt(r * r - rb * rb);
    const float disc = r * r * (m * m - 1.0f) + rt * rt;
    const float d = std::max(0.0f, -r * m + safe_sqrt(disc));

    const float d_min = rt - r;
    const float d_max = rho + H;
    const float x_mu = (d_max > d_min + 1e-6f) ? ((d - d_min) / (d_max - d_min)) : 0.0f;
    const float x_r = (H > 1e-6f) ? (rho / H) : 0.0f;

    return Float2{std::clamp(x_mu, 0.0f, 1.0f), std::clamp(x_r, 0.0f, 1.0f)};
}

void rmu_from_transmittance_uv(Float2 uv,
                               const AtmosphereParams& params,
                               float& out_r_km,
                               float& out_mu) noexcept {
    const float rb = params.planet_radius_km;
    const float rt = params.top_radius_km();
    const float u = std::clamp(uv.x, 0.0f, 1.0f);
    const float v = std::clamp(uv.y, 0.0f, 1.0f);

    const float H = safe_sqrt(rt * rt - rb * rb);
    const float rho = H * v;
    const float r = safe_sqrt(rho * rho + rb * rb);

    const float d_min = rt - r;
    const float d_max = rho + H;
    const float d = d_min + u * (d_max - d_min);
    const float mu = (d <= 1e-6f)
        ? 1.0f
        : ((H * H - rho * rho - d * d) / (2.0f * r * d));

    out_r_km = std::clamp(r, rb, rt);
    out_mu = std::clamp(mu, -1.0f, 1.0f);
}

Float2 skyview_uv_from_angles(float view_zenith_cos,
                              float light_view_azimuth_rad,
                              float r_km,
                              const AtmosphereParams& params) noexcept {
    const float rb = params.planet_radius_km;
    const float r = std::max(r_km, rb + 1e-4f);
    const float horizon_nadir = std::acos(std::clamp(safe_sqrt(r * r - rb * rb) / r, -1.0f, 1.0f));
    const float view_zenith_rad = std::acos(std::clamp(view_zenith_cos, -1.0f, 1.0f));
    const float horizon_zenith = kPi - horizon_nadir;

    float v = 0.0f;
    if (view_zenith_rad < horizon_zenith) {
        const float coord = std::clamp(1.0f - view_zenith_rad / std::max(horizon_zenith, 1e-5f), 0.0f, 1.0f);
        v = 0.5f - 0.5f * safe_sqrt(coord);
    } else {
        const float coord = std::clamp(
            (view_zenith_rad - horizon_zenith) / std::max(kPi - horizon_zenith, 1e-5f), 0.0f, 1.0f);
        v = 0.5f + 0.5f * safe_sqrt(coord);
    }

    float az = std::fmod(light_view_azimuth_rad, 2.0f * kPi);
    if (az < 0.0f) az += 2.0f * kPi;
    const float u = az / (2.0f * kPi);
    return Float2{std::clamp(u, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f)};
}

Vec3 compute_optical_depth_to_space(float altitude_km,
                                    float cos_zenith,
                                    const AtmosphereParams& params,
                                    uint32_t integration_steps) noexcept {
    const float rb = params.planet_radius_km;
    const float rt = params.top_radius_km();
    const float r = std::clamp(rb + std::max(altitude_km, 0.0f), rb + 1e-4f, rt - 1e-4f);
    const float mu = std::clamp(cos_zenith, -1.0f, 1.0f);

    const Vec3 ro(0.0f, r, 0.0f);
    const Vec3 rd(safe_sqrt(1.0f - mu * mu), mu, 0.0f);

    // Check ground intersection
    const float t_ground = ray_sphere_intersect_nearest(ro, rd, rb);
    const float t_top = ray_sphere_intersect_nearest(ro, rd, rt);
    if (t_top <= 0.0f || (t_ground >= 0.0f && t_ground < t_top)) {
        return Vec3(1e6f, 1e6f, 1e6f);
    }

    const uint32_t steps = std::clamp(integration_steps, 4u, 256u);
    const float dt = t_top / static_cast<float>(steps);

    const Vec3 rayleigh_ext(params.rayleigh_scattering_km);
    const float mie_ext_s = params.mie_scattering_km + params.mie_absorption_km;
    const Vec3 mie_ext(mie_ext_s, mie_ext_s, mie_ext_s);
    const Vec3 ozone_ext(params.ozone_absorption_km);

    Vec3 tau = Vec3::zero();
    for (uint32_t i = 0u; i < steps; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) * dt;
        const Vec3 p = ro + rd * t;
        const float alt = length(p) - rb;
        const MediumDensitySample d = evaluate_medium_density(alt, params);
        const Vec3 sigma_t = rayleigh_ext * d.rayleigh + mie_ext * d.mie + ozone_ext * d.ozone;
        tau += sigma_t * dt;
    }
    return tau;
}

Vec3 compute_transmittance_to_space(float altitude_km,
                                    float cos_zenith,
                                    const AtmosphereParams& params,
                                    uint32_t integration_steps) noexcept {
    const Vec3 tau = compute_optical_depth_to_space(altitude_km, cos_zenith, params, integration_steps);
    return Vec3(
        std::clamp(std::exp(-tau.x), 0.0f, 1.0f),
        std::clamp(std::exp(-tau.y), 0.0f, 1.0f),
        std::clamp(std::exp(-tau.z), 0.0f, 1.0f));
}

float rayleigh_phase(float cos_theta) noexcept {
    const float c = std::clamp(cos_theta, -1.0f, 1.0f);
    return (3.0f / (16.0f * kPi)) * (1.0f + c * c);
}

float henyey_greenstein_phase(float cos_theta, float g) noexcept {
    const float c = std::clamp(cos_theta, -1.0f, 1.0f);
    const float gc = std::clamp(g, -0.99f, 0.99f);
    const float g2 = gc * gc;
    const float denom = std::max(1.0f + g2 - 2.0f * gc * c, 1e-5f);
    return (1.0f - g2) / (kFourPi * denom * std::sqrt(denom));
}

float dual_lobe_hg_phase(float cos_theta, float g0, float g1, float blend) noexcept {
    const float w = std::clamp(blend, 0.0f, 1.0f);
    return w * henyey_greenstein_phase(cos_theta, g0) +
           (1.0f - w) * henyey_greenstein_phase(cos_theta, g1);
}

float beer_powder_transmittance(float optical_depth,
                                float cos_theta,
                                float powder_strength) noexcept {
    const float tau = std::max(optical_depth, 0.0f);
    const float beer = std::exp(-tau);
    const float powder = 1.0f - std::clamp(powder_strength, 0.0f, 1.0f) * std::exp(-2.0f * tau);
    // Blend powder effect strongest when looking away from sun (dark sugar edges), softer in forward silver lining
    const float forward_t = std::clamp(cos_theta * 0.5f + 0.5f, 0.0f, 1.0f);
    const float factor = 1.0f + (powder - 1.0f) * (1.0f - 0.65f * forward_t);
    return std::clamp(beer * std::max(factor, 0.0f), 0.0f, 1.0f);
}

float multi_scatter_cloud_energy(float optical_depth,
                                 float cos_theta,
                                 const VolumetricCloudParams& params) noexcept {
    const float tau = std::max(optical_depth, 0.0f);
    float total = 0.0f;
    float weight_sum = 0.0f;
    float a_pow = 1.0f;
    float b_pow = 1.0f;
    float c_pow = 1.0f;
    for (uint32_t oct = 0u; oct < 4u; ++oct) {
        const float ph = dual_lobe_hg_phase(
            cos_theta,
            params.silver_lining_g0 * c_pow,
            params.silver_lining_g1 * c_pow,
            params.phase_blend);
        const float ph_gain = std::clamp(ph * kFourPi, 0.0f, 4.5f);
        const float tr = (oct == 0u)
            ? beer_powder_transmittance(tau * a_pow, cos_theta, params.powder_strength)
            : std::exp(-tau * a_pow);
        total += b_pow * ph_gain * tr;
        weight_sum += b_pow;
        a_pow *= params.multi_scatter_atten;
        b_pow *= params.multi_scatter_contrib;
        c_pow *= params.multi_scatter_eccen;
    }
    return std::max(total / std::max(weight_sum, 1e-5f), 0.0f);
}

Vec3 evaluate_sky_radiance_cpu(Vec3 view_dir,
                               Vec3 sun_to_sky_dir,
                               float camera_altitude_km,
                               const AtmosphereParams& params,
                               uint32_t steps) noexcept {
    const Vec3 vd = (length_sq(view_dir) > 1e-10f) ? normalize(view_dir) : Vec3(0.0f, 1.0f, 0.0f);
    const Vec3 sd = (length_sq(sun_to_sky_dir) > 1e-10f) ? normalize(sun_to_sky_dir) : Vec3(0.0f, 1.0f, 0.0f);

    const float rb = params.planet_radius_km;
    const float rt = params.top_radius_km();
    const float r0 = std::clamp(rb + std::max(camera_altitude_km, 0.002f), rb + 1e-3f, rt - 1e-3f);
    const Vec3 ro(0.0f, r0, 0.0f);

    const float t_top = ray_sphere_intersect_nearest(ro, vd, rt);
    if (t_top <= 0.0f) {
        return Vec3::zero();
    }
    const float t_ground = ray_sphere_intersect_nearest(ro, vd, rb);
    const float t_max = (t_ground >= 0.0f && t_ground < t_top) ? t_ground : t_top;

    const uint32_t n = std::clamp(steps, 6u, 128u);
    const float dt = t_max / static_cast<float>(n);

    const Vec3 ray_s(params.rayleigh_scattering_km);
    const Vec3 mie_s(params.mie_scattering_km, params.mie_scattering_km, params.mie_scattering_km);
    const float mie_e = params.mie_scattering_km + params.mie_absorption_km;
    const Vec3 mie_ext(mie_e, mie_e, mie_e);
    const Vec3 oz_ext(params.ozone_absorption_km);

    const float cos_theta = dot(vd, sd);
    const float p_ray = rayleigh_phase(cos_theta);
    const float p_mie = henyey_greenstein_phase(cos_theta, params.mie_anisotropy);

    Vec3 luminance = Vec3::zero();
    Vec3 throughput(1.0f, 1.0f, 1.0f);

    for (uint32_t i = 0u; i < n; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) * dt;
        const Vec3 pos = ro + vd * t;
        const float r = length(pos);
        const float alt = std::max(r - rb, 0.0f);
        const Vec3 up = pos * (1.0f / std::max(r, 1e-4f));
        const float sun_zenith_cos = dot(up, sd);

        const MediumDensitySample d = evaluate_medium_density(alt, params);
        const Vec3 sigma_s_ray = ray_s * d.rayleigh;
        const Vec3 sigma_s_mie = mie_s * d.mie;
        const Vec3 sigma_s = sigma_s_ray + sigma_s_mie;
        const Vec3 sigma_t = sigma_s_ray + mie_ext * d.mie + oz_ext * d.ozone;

        const Vec3 sun_trans = compute_transmittance_to_space(alt, sun_zenith_cos, params, 16u);
        const float earth_shadow = (ray_sphere_intersect_nearest(pos, sd, rb) >= 0.0f) ? 0.0f : 1.0f;

        // First-order in-scattering + isotropic multi-scattering approximation (Hillaire 2020)
        const Vec3 single_s = (sigma_s_ray * p_ray + sigma_s_mie * p_mie) * (sun_trans * earth_shadow);
        const float ms_sun = std::clamp(sun_zenith_cos * 0.5f + 0.5f, 0.0f, 1.0f);
        const Vec3 ms_s = sigma_s * (params.multi_scattering_factor * 0.12f * ms_sun / kFourPi);
        const Vec3 S = (single_s + ms_s) * params.sun_illuminance;

        const Vec3 seg_trans = exp_vec3(-sigma_t * dt);
        const Vec3 safe_ext(std::max(sigma_t.x, 1e-7f),
                            std::max(sigma_t.y, 1e-7f),
                            std::max(sigma_t.z, 1e-7f));
        const Vec3 s_int(
            S.x * (1.0f - seg_trans.x) / safe_ext.x,
            S.y * (1.0f - seg_trans.y) / safe_ext.y,
            S.z * (1.0f - seg_trans.z) / safe_ext.z);

        luminance += Vec3(throughput.x * s_int.x, throughput.y * s_int.y, throughput.z * s_int.z);
        throughput = Vec3(throughput.x * seg_trans.x, throughput.y * seg_trans.y, throughput.z * seg_trans.z);
    }

    return luminance;
}

PhysicalSkyLighting compute_physical_sun_and_sky_lighting(
    Vec3 light_direction,
    float base_sun_intensity,
    const AtmosphereParams& atmo,
    const VolumetricCloudParams* clouds) noexcept {
    PhysicalSkyLighting out{};
    const Vec3 to_sun = (length_sq(light_direction) > 1e-10f)
        ? normalize(-light_direction)
        : normalize(Vec3(0.4f, 1.0f, 0.3f));

    const float sun_cos = to_sun.y;
    // Smooth twilight roll-off around horizon so sunset glows warm and night fades smoothly
    const float horizon_fade = std::clamp((sun_cos + 0.06f) / 0.14f, 0.0f, 1.0f);
    const Vec3 trans = compute_transmittance_to_space(0.05f, std::max(sun_cos, 0.005f), atmo, 32u);
    out.sun_transmittance = (trans * horizon_fade).to_float3();

    // Normalize solar color tint so noon stays crisp sunlight while low elevation reddens naturally
    const float max_c = std::max({trans.x, trans.y, trans.z, 1e-4f});
    const Vec3 tint = trans * (1.0f / max_c);
    out.sun_color = Float3{
        std::clamp(tint.x, 0.05f, 1.0f),
        std::clamp(tint.y, 0.02f, 1.0f),
        std::clamp(tint.z, 0.01f, 1.0f),
    };

    float cloud_atten = 1.0f;
    if (clouds && clouds->enabled) {
        // Dense overcast coverage attenuates direct sun while lifting diffuse sky bounce
        const float overcast = std::clamp((clouds->coverage - 0.35f) / 0.65f, 0.0f, 1.0f);
        cloud_atten = 1.0f - overcast * clouds->shadow_strength * 0.72f;
    }
    out.cloud_sun_attenuation = std::clamp(cloud_atten, 0.15f, 1.0f);

    const float lum_trans = 0.2126f * trans.x + 0.7152f * trans.y + 0.0722f * trans.z;
    out.sun_intensity = std::max(0.0f, base_sun_intensity) *
                        horizon_fade *
                        std::clamp(0.25f + 0.95f * lum_trans, 0.08f, 1.15f) *
                        out.cloud_sun_attenuation;

    const Vec3 horiz_dir = normalize(Vec3(to_sun.x, 0.08f, to_sun.z));
    const Vec3 zenith = evaluate_sky_radiance_cpu(Vec3(0.0f, 1.0f, 0.0f), to_sun, 0.05f, atmo, 16u);
    const Vec3 horizon = evaluate_sky_radiance_cpu(horiz_dir, to_sun, 0.05f, atmo, 16u);
    out.zenith_radiance = zenith.to_float3();
    out.horizon_radiance = horizon.to_float3();

    // Map sky hemisphere radiance into physically balanced Stratum ambient IBL range (exposure = 1.0)
    const Vec3 hemi = (zenith * 0.65f + horizon * 0.35f) * 0.032f;
    const float overcast_lift = (clouds && clouds->enabled) ? (1.0f + clouds->coverage * 0.16f) : 1.0f;
    out.ambient_color = Float3{
        std::clamp(hemi.x * overcast_lift + 0.025f, 0.025f, 0.24f),
        std::clamp(hemi.y * overcast_lift + 0.028f, 0.028f, 0.24f),
        std::clamp(hemi.z * overcast_lift + 0.035f, 0.035f, 0.28f),
    };
    return out;
}

} // namespace stratum::render
