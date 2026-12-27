#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/render/atmosphere_core.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/sequence.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdio>

namespace {

using namespace stratum;
using namespace stratum::render;

STRATUM_TEST(rank32_atmosphere_transmittance_and_sunset_reddening) {
    AtmosphereParams params{};

    // Transmittance must stay in [0, 1] and increase monotonically as ray tilts from horizon toward zenith
    const Vec3 t_zenith = compute_transmittance_to_space(0.01f, 1.0f, params, 48u);
    const Vec3 t_mid = compute_transmittance_to_space(0.01f, 0.5f, params, 48u);
    const Vec3 t_low = compute_transmittance_to_space(0.01f, 0.08f, params, 48u);
    const Vec3 t_horizon = compute_transmittance_to_space(0.01f, 0.01f, params, 48u);
    const Vec3 t_ground = compute_transmittance_to_space(0.01f, -0.5f, params, 48u);

    for (const Vec3& t : {t_zenith, t_mid, t_low, t_horizon}) {
        STRATUM_EXPECT_TRUE(std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z));
        STRATUM_EXPECT_TRUE(t.x >= 0.0f && t.x <= 1.0f);
        STRATUM_EXPECT_TRUE(t.y >= 0.0f && t.y <= 1.0f);
        STRATUM_EXPECT_TRUE(t.z >= 0.0f && t.z <= 1.0f);
    }
    STRATUM_EXPECT_TRUE(t_zenith.x > t_mid.x && t_mid.x > t_low.x && t_low.x > t_horizon.x);
    STRATUM_EXPECT_TRUE(t_zenith.z > t_mid.z && t_mid.z > t_low.z && t_low.z > t_horizon.z);
    // Below-horizon ray hits planet -> zero transmittance
    STRATUM_EXPECT_TRUE(t_ground.x < 1e-4f && t_ground.y < 1e-4f && t_ground.z < 1e-4f);

    // Rayleigh scattering attenuates blue far more strongly than red near the horizon (physical sunset reddening!)
    const float zenith_rb = t_zenith.x / std::max(t_zenith.z, 1e-5f);
    const float sunset_rb = t_low.x / std::max(t_low.z, 1e-5f);
    STRATUM_EXPECT_TRUE(t_zenith.z > 0.65f);
    STRATUM_EXPECT_TRUE(sunset_rb > zenith_rb * 2.5f);

    // Transmittance UV <-> (r, mu) roundtrip consistency
    const float r_test = params.planet_radius_km + 12.0f;
    const float mu_test = 0.25f;
    const Float2 uv = transmittance_uv_from_rmu(r_test, mu_test, params);
    float r_rt = 0.0f, mu_rt = 0.0f;
    rmu_from_transmittance_uv(uv, params, r_rt, mu_rt);
    STRATUM_EXPECT_TRUE(std::abs(r_rt - r_test) < 0.05f);
    STRATUM_EXPECT_TRUE(std::abs(mu_rt - mu_test) < 1e-3f);

    // Higher altitude has strictly higher transmittance for the same zenith angle
    const Vec3 t_high_alt = compute_transmittance_to_space(15.0f, 0.2f, params, 48u);
    const Vec3 t_sea_lvl = compute_transmittance_to_space(0.01f, 0.2f, params, 48u);
    STRATUM_EXPECT_TRUE(t_high_alt.z > t_sea_lvl.z * 1.25f);
}

STRATUM_TEST(rank32_phase_functions_energy_conservation_and_beer_powder) {
    // Numerical midpoint sphere integral: int_{-1}^{1} 2*pi * P(cos_theta) d(cos_theta) == 1.0
    const int kSamples = 4096;
    const double dmu = 2.0 / static_cast<double>(kSamples);
    const double two_pi = 2.0 * 3.14159265358979323846;

    double int_rayleigh = 0.0;
    double int_hg_pos = 0.0;
    double int_hg_neg = 0.0;
    double int_dual = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        const float mu = static_cast<float>(-1.0 + (static_cast<double>(i) + 0.5) * dmu);
        int_rayleigh += two_pi * static_cast<double>(rayleigh_phase(mu)) * dmu;
        int_hg_pos += two_pi * static_cast<double>(henyey_greenstein_phase(mu, 0.78f)) * dmu;
        int_hg_neg += two_pi * static_cast<double>(henyey_greenstein_phase(mu, -0.35f)) * dmu;
        int_dual += two_pi * static_cast<double>(dual_lobe_hg_phase(mu, 0.78f, -0.32f, 0.68f)) * dmu;
    }

    STRATUM_EXPECT_TRUE(std::abs(int_rayleigh - 1.0) < 1e-3);
    STRATUM_EXPECT_TRUE(std::abs(int_hg_pos - 1.0) < 2e-3);
    STRATUM_EXPECT_TRUE(std::abs(int_hg_neg - 1.0) < 1e-3);
    STRATUM_EXPECT_TRUE(std::abs(int_dual - 1.0) < 2e-3);

    // Forward silver-lining peak strictly exceeds side/back scattering
    STRATUM_EXPECT_TRUE(dual_lobe_hg_phase(0.98f, 0.78f, -0.32f, 0.68f) >
                        dual_lobe_hg_phase(0.0f, 0.78f, -0.32f, 0.68f) * 5.0f);

    // Beer-Powder stays strictly bounded in [0, 1]; multi-scattering stays finite, non-negative,
    // peaks strongly in forward silver lining, and penetrates deeper than single Beer-Lambert
    VolumetricCloudParams cp{};
    for (float od : {0.0f, 0.05f, 0.4f, 1.5f, 6.0f, 25.0f}) {
        for (float ct : {-0.9f, 0.0f, 0.85f, 0.99f}) {
            const float bp = beer_powder_transmittance(od, ct, cp.powder_strength);
            const float ms = multi_scatter_cloud_energy(od, ct, cp);
            STRATUM_EXPECT_TRUE(std::isfinite(bp) && bp >= 0.0f && bp <= 1.0f);
            STRATUM_EXPECT_TRUE(std::isfinite(ms) && ms >= 0.0f && ms <= 5.0f);
        }
    }
    // Forward silver-lining peak exceeds side-scattering at equal optical depth
    STRATUM_EXPECT_TRUE(multi_scatter_cloud_energy(1.0f, 0.98f, cp) >
                        multi_scatter_cloud_energy(1.0f, 0.0f, cp) * 2.0f);
    // Multi-scattering delivers strictly more light deep inside thick clouds than single Beer-Lambert
    const float deep_od = 4.0f;
    const float single_beer = std::exp(-deep_od);
    const float ms_deep = multi_scatter_cloud_energy(deep_od, 0.3f, cp);
    STRATUM_EXPECT_TRUE(ms_deep > single_beer * 1.5f);
}

STRATUM_TEST(rank32_solar_angles_sky_radiance_and_lighting_sync) {
    // Roundtrip elevation & azimuth
    const Vec3 sun_noon = sun_direction_from_angles(58.0f, 35.0f);
    STRATUM_EXPECT_TRUE(sun_noon.y < 0.0f); // Stratum light dir points FROM sun TO world
    float el = 0.0f, az = 0.0f;
    solar_angles_from_direction(sun_noon, el, az);
    STRATUM_EXPECT_TRUE(std::abs(el - 58.0f) < 1e-2f);
    STRATUM_EXPECT_TRUE(std::abs(az - 35.0f) < 1e-2f);

    // Pure-CPU sky radiance comparison: Noon vs Golden-Hour Sunset
    AtmosphereParams ap{};
    const Vec3 to_sun_noon = normalize(-sun_direction_from_angles(55.0f, 0.0f));
    const Vec3 to_sun_sunset = normalize(-sun_direction_from_angles(3.5f, 0.0f));

    const Vec3 sky_noon_zenith = evaluate_sky_radiance_cpu(Vec3(0.0f, 1.0f, 0.0f), to_sun_noon, 0.01f, ap, 24u);
    const Vec3 sky_sunset_horiz = evaluate_sky_radiance_cpu(normalize(Vec3(0.0f, 0.08f, 0.996f)), to_sun_sunset, 0.01f, ap, 24u);

    // Noon zenith is dominantly blue (B > R)
    STRATUM_EXPECT_TRUE(sky_noon_zenith.z > sky_noon_zenith.x * 1.35f);
    // Golden-hour sunset horizon toward sun is strongly warm (R > B)
    STRATUM_EXPECT_TRUE(sky_sunset_horiz.x > sky_sunset_horiz.z * 1.4f);

    // Physical lighting sync: Noon vs Sunset vs Overcast
    VolumetricCloudParams clear_clouds{};
    clear_clouds.coverage = 0.10f;
    VolumetricCloudParams overcast_clouds{};
    overcast_clouds.coverage = 0.94f;

    const PhysicalSkyLighting lit_noon = compute_physical_sun_and_sky_lighting(
        sun_direction_from_angles(55.0f, 0.0f), 3.0f, ap, &clear_clouds);
    const PhysicalSkyLighting lit_sunset = compute_physical_sun_and_sky_lighting(
        sun_direction_from_angles(3.5f, 0.0f), 3.0f, ap, &clear_clouds);
    const PhysicalSkyLighting lit_overcast = compute_physical_sun_and_sky_lighting(
        sun_direction_from_angles(55.0f, 0.0f), 3.0f, ap, &overcast_clouds);

    STRATUM_EXPECT_TRUE(lit_noon.sun_intensity > lit_sunset.sun_intensity);
    STRATUM_EXPECT_TRUE(lit_noon.sun_intensity > lit_overcast.sun_intensity * 1.25f);
    STRATUM_EXPECT_TRUE(lit_overcast.cloud_sun_attenuation < lit_noon.cloud_sun_attenuation);
    // Sunset sun tint is much warmer (higher R/B ratio) than Noon
    const float noon_sun_rb = lit_noon.sun_color.x / std::max(lit_noon.sun_color.z, 1e-4f);
    const float sunset_sun_rb = lit_sunset.sun_color.x / std::max(lit_sunset.sun_color.z, 1e-4f);
    STRATUM_EXPECT_TRUE(sunset_sun_rb > noon_sun_rb * 1.5f);
}

STRATUM_TEST(rank32_scene_and_sequence_atmosphere_roundtrip) {
    // 1. .stscene DSL & JSON roundtrip for atmosphere + volumetric_clouds + ECS instantiation
    const char* scene_src = R"(
scene "SkyCitadel" {
  version: 2
  settings {
    ambient: [0.12, 0.14, 0.18]
  }
  light "Sun" {
    type: directional
    dir: [-0.3, -0.8, -0.4]
    color: [1.0, 0.96, 0.90]
    intensity: 3.0
  }
  entity "SkyRig" {
    pos: [0, 0, 0]
    atmosphere: {
      sun_elevation_deg: 12.5
      sun_azimuth_deg: 42.0
      rayleigh_scale_height_km: 8.2
      mie_anisotropy: 0.82
      sun_illuminance: 18.5
      aerial_perspective_strength: 1.2
      drive_directional_sun: true
    }
    volumetric_clouds: {
      altitude_bottom_m: 1200.0
      altitude_top_m: 3800.0
      coverage: 0.64
      density: 0.048
      wind_velocity: [22.0, 0.0, 11.0]
      shadow_strength: 0.78
      noise_seed: 4242
    }
  }
}
)";
    auto parsed = scene::parse_stscene(scene_src);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (!parsed) return;
    STRATUM_EXPECT_TRUE(scene::validate_scene(*parsed).has_value());
    STRATUM_EXPECT_EQ(parsed->entities.size(), 1u);
    STRATUM_EXPECT_TRUE(parsed->entities[0].atmosphere.has_value());
    STRATUM_EXPECT_TRUE(parsed->entities[0].volumetric_clouds.has_value());

    const std::string formatted = scene::format_stscene(*parsed);
    auto reparsed_dsl = scene::parse_stscene(formatted);
    STRATUM_EXPECT_TRUE(reparsed_dsl.has_value());
    if (!reparsed_dsl) return;
    STRATUM_EXPECT_TRUE(std::abs(reparsed_dsl->entities[0].atmosphere->sun_elevation_deg - 12.5f) < 1e-3f);
    STRATUM_EXPECT_TRUE(std::abs(reparsed_dsl->entities[0].volumetric_clouds->coverage - 0.64f) < 1e-3f);
    STRATUM_EXPECT_EQ(reparsed_dsl->entities[0].volumetric_clouds->noise_seed, 4242u);

    const scene::JsonValue jv = scene::scene_to_json(*parsed);
    auto reparsed_json = scene::scene_from_json(jv);
    STRATUM_EXPECT_TRUE(reparsed_json.has_value());
    if (!reparsed_json) return;
    STRATUM_EXPECT_TRUE(reparsed_json->entities[0].atmosphere.has_value());
    STRATUM_EXPECT_TRUE(reparsed_json->entities[0].volumetric_clouds.has_value());
    STRATUM_EXPECT_TRUE(std::abs(reparsed_json->entities[0].atmosphere->sun_azimuth_deg - 42.0f) < 1e-3f);
    STRATUM_EXPECT_TRUE(std::abs(reparsed_json->entities[0].volumetric_clouds->shadow_strength - 0.78f) < 1e-3f);

    {
        ecs::World world;
        assets::AssetRegistry reg;
        auto emap_res = scene::instantiate_scene(*parsed, world, reg);
        STRATUM_EXPECT_TRUE(emap_res.has_value());
        if (!emap_res) return;
        const ecs::Entity sky_e = emap_res->entities.at("SkyRig");
        const auto* ac = world.get<ecs::AtmosphereComponent>(sky_e);
        const auto* vc = world.get<ecs::VolumetricCloudComponent>(sky_e);
        STRATUM_EXPECT_TRUE(ac != nullptr && vc != nullptr);
        STRATUM_EXPECT_TRUE(std::abs(ac->sun_elevation_deg - 12.5f) < 1e-3f);
        STRATUM_EXPECT_TRUE(std::abs(vc->coverage - 0.64f) < 1e-3f);
    }

    // 2. Rank 24 .stseq AtmosphereTrack DSL & JSON roundtrip + pure-CPU evaluation
    const char* seq_src = R"(
sequence "TimeOfDay" {
  version: 1
  duration: 10.0
  atmosphere_track "SkyRig" {
    key { time: 0.0, sun_elevation: 6.0, sun_azimuth: 20.0, cloud_coverage: 0.35, cloud_wind: [12, 0, 4], aerial_perspective: 1.0, easing: linear }
    key { time: 10.0, sun_elevation: 56.0, sun_azimuth: 80.0, cloud_coverage: 0.85, cloud_wind: [28, 0, 12], aerial_perspective: 1.5, easing: linear }
  }
}
)";
    auto seq_res = scene::parse_stseq(seq_src);
    STRATUM_EXPECT_TRUE(seq_res.has_value());
    if (!seq_res) return;
    STRATUM_EXPECT_TRUE(scene::validate_sequence(*seq_res).has_value());
    STRATUM_EXPECT_EQ(seq_res->atmosphere_tracks.size(), 1u);

    const std::string seq_fmt = scene::format_stseq(*seq_res);
    auto seq_rt = scene::parse_stseq(seq_fmt);
    STRATUM_EXPECT_TRUE(seq_rt.has_value());
    STRATUM_EXPECT_EQ(seq_rt->atmosphere_tracks.size(), 1u);

    const scene::JsonValue seq_jv = scene::sequence_to_json(*seq_res);
    auto seq_jrt = scene::sequence_from_json(seq_jv);
    STRATUM_EXPECT_TRUE(seq_jrt.has_value());
    STRATUM_EXPECT_EQ(seq_jrt->atmosphere_tracks.size(), 1u);
    STRATUM_EXPECT_TRUE(std::abs(seq_jrt->atmosphere_tracks[0].keys[1].cloud_coverage - 0.85f) < 1e-3f);

    const auto mid = scene::evaluate_atmosphere_track(seq_res->atmosphere_tracks[0], 5.0f);
    STRATUM_EXPECT_TRUE(mid.has_value());
    STRATUM_EXPECT_TRUE(std::abs(mid->sun_elevation_deg - 31.0f) < 1e-2f);
    STRATUM_EXPECT_TRUE(std::abs(mid->sun_azimuth_deg - 50.0f) < 1e-2f);
    STRATUM_EXPECT_TRUE(std::abs(mid->cloud_coverage - 0.60f) < 1e-2f);
    STRATUM_EXPECT_TRUE(std::abs(mid->cloud_wind.x - 20.0f) < 1e-2f);
    STRATUM_EXPECT_TRUE(std::abs(mid->aerial_perspective_strength - 1.25f) < 1e-2f);

    // 3. Save-game auxiliary filter: dynamically spawned sky/cloud entity without PersistentIdComponent
    //    is not serialized as a hollow stub and is NOT despawned on restore_save_state().
    {
        ecs::World sw;
        const ecs::Entity hero = sw.create_entity();
        ecs::NameComponent hnc{}; hnc.set_name("Hero");
        sw.add_component(hero, hnc);
        sw.add_component(hero, ecs::PersistentIdComponent{1u, 42u});
        sw.add_component(hero, ecs::TransformComponent{.position = {1.0f, 2.0f, 3.0f}});

        const ecs::Entity dyn_sky = sw.create_entity();
        ecs::NameComponent snc{}; snc.set_name("CitadelSky");
        sw.add_component(dyn_sky, snc);
        sw.add_component(dyn_sky, ecs::TransformComponent{});
        sw.add_component(dyn_sky, ecs::AtmosphereComponent{.sun_elevation_deg = 18.0f});
        sw.add_component(dyn_sky, ecs::VolumetricCloudComponent{.coverage = 0.62f});

        scene::SaveCaptureContext sctx{};
        auto cap = scene::capture_save_state(sw, sctx);
        STRATUM_EXPECT_TRUE(cap.has_value());
        if (!cap) return;
        STRATUM_EXPECT_EQ(cap->entities.size(), 1u);

        auto rest = scene::restore_save_state(*cap, sw);
        STRATUM_EXPECT_TRUE(rest.has_value());
        if (!rest) return;
        STRATUM_EXPECT_EQ(rest->entities_despawned, 0u);
        STRATUM_EXPECT_TRUE(sw.is_alive(dyn_sky));
        STRATUM_EXPECT_TRUE(sw.has<ecs::AtmosphereComponent>(dyn_sky));
        STRATUM_EXPECT_TRUE(sw.has<ecs::VolumetricCloudComponent>(dyn_sky));
    }
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_atmosphere_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
