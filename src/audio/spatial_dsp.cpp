#include "stratum/audio/spatial_dsp.hpp"

#include <algorithm>
#include <cmath>

namespace stratum::audio {

namespace {

[[nodiscard]] inline float compute_lp_alpha(float cutoff_hz, uint32_t sample_rate) noexcept {
    const float sr = static_cast<float>(std::max(sample_rate, 8000u));
    const float fc = std::clamp(cutoff_hz, 50.0f, 0.45f * sr);
    return 1.0f - std::exp(-kTwoPi * fc / sr);
}

[[nodiscard]] inline bool is_finite_vec3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline Vec3 safe_unit(Vec3 v, Vec3 fallback) noexcept {
    if (!is_finite_vec3(v)) {
        return fallback;
    }
    const float lsq = length_sq(v);
    if (lsq <= 1e-12f || !std::isfinite(lsq)) {
        return fallback;
    }
    return v * (1.0f / std::sqrt(lsq));
}

} // namespace

SpatialParams compute_spatial_gains(Vec3 listener_pos,
                                    Vec3 listener_fwd,
                                    Vec3 listener_up,
                                    Vec3 listener_vel,
                                    Vec3 source_pos,
                                    Vec3 source_vel,
                                    float min_dist,
                                    float max_dist,
                                    uint32_t sample_rate) noexcept {
    SpatialParams out{};
    const uint32_t sr = std::max(sample_rate, 8000u);

    // Guard against NaN/Inf inputs so non-finite positions/velocities/bounds never poison DSP
    if (!is_finite_vec3(listener_pos) || !is_finite_vec3(source_pos)) {
        out.attenuation = 0.0f;
        out.left_gain = 0.0f;
        out.right_gain = 0.0f;
        out.doppler_pitch = 1.0f;
        return out;
    }

    const float raw_min = std::isfinite(min_dist) ? min_dist : 1.0f;
    const float safe_min = std::max(raw_min, 1e-4f);
    const float raw_max = std::isfinite(max_dist) ? max_dist : std::max(50.0f, safe_min + 1.0f);
    const float safe_max = std::max(raw_max, safe_min + 1e-4f);

    const Vec3 safe_listener_vel = is_finite_vec3(listener_vel) ? listener_vel : Vec3::zero();
    const Vec3 safe_source_vel = is_finite_vec3(source_vel) ? source_vel : Vec3::zero();

    const Vec3 delta = source_pos - listener_pos;
    const float dist = length(delta);
    if (!std::isfinite(dist)) {
        out.attenuation = 0.0f;
        out.left_gain = 0.0f;
        out.right_gain = 0.0f;
        out.doppler_pitch = 1.0f;
        return out;
    }
    out.distance = dist;

    // 1. Inverse-clamped distance attenuation tapering smoothly to 0 at max_dist
    if (dist >= safe_max) {
        out.attenuation = 0.0f;
    } else {
        const float clamped_dist = std::max(dist, safe_min);
        const float inv_clamped = safe_min / clamped_dist;
        const float t = std::clamp((dist - safe_min) / (safe_max - safe_min), 0.0f, 1.0f);
        const float smooth_taper = 1.0f - t * t;
        out.attenuation = inv_clamped * smooth_taper;
    }

    // 2. Doppler radial relative velocity pitch factor
    if (dist > 1e-5f) {
        // Sound propagation unit ray: source -> listener
        const Vec3 u_sl = (listener_pos - source_pos) * (1.0f / dist);
        const float v_l_rel = std::clamp(dot(safe_listener_vel, u_sl), -300.0f, 300.0f);
        const float v_s_rel = std::clamp(dot(safe_source_vel, u_sl), -300.0f, 300.0f);
        const float ratio = (kSpeedOfSound - v_l_rel) / (kSpeedOfSound - v_s_rel);
        out.doppler_pitch = std::isfinite(ratio) ? std::clamp(ratio, 0.5f, 2.0f) : 1.0f;
    } else {
        out.doppler_pitch = 1.0f;
    }

    // 3. Listener orthonormal basis
    const Vec3 fwd = safe_unit(listener_fwd, Vec3(0.0f, 0.0f, -1.0f));
    const Vec3 up_in = safe_unit(listener_up, Vec3(0.0f, 1.0f, 0.0f));
    Vec3 right_raw = cross(fwd, up_in);
    if (length_sq(right_raw) <= 1e-8f) {
        const Vec3 fallback_up = (std::abs(fwd.y) < 0.9f) ? Vec3(0.0f, 1.0f, 0.0f)
                                                            : Vec3(1.0f, 0.0f, 0.0f);
        right_raw = cross(fwd, fallback_up);
    }
    const Vec3 right = safe_unit(right_raw, Vec3(1.0f, 0.0f, 0.0f));
    const Vec3 up = safe_unit(cross(right, fwd), Vec3(0.0f, 1.0f, 0.0f));

    // 4. Azimuth & elevation projections
    float lat = 0.0f;
    float elev = 0.0f;
    if (dist > 1e-5f) {
        const Vec3 dir_ls = delta * (1.0f / dist);
        lat = std::clamp(dot(dir_ls, right), -1.0f, 1.0f);
        elev = std::clamp(dot(dir_ls, up), -1.0f, 1.0f);
    }
    out.azimuth_sin = lat;
    out.elevation_sin = elev;

    // 5. HRTF Woodworth spherical-head ITD
    const float theta = std::asin(std::abs(lat));
    const float itd_sec = (kHeadRadiusMeters / kSpeedOfSound) * (theta + std::sin(theta));
    const float max_delay = static_cast<float>(BinauralVoiceDsp::kDelayLineSize - 2u);
    const float itd_samples = std::clamp(itd_sec * static_cast<float>(sr), 0.0f, max_delay);
    if (lat >= 0.0f) {
        out.itd_right_samples = 0.0f;
        out.itd_left_samples = itd_samples;
    } else {
        out.itd_left_samples = 0.0f;
        out.itd_right_samples = itd_samples;
    }

    // 6. ILD panning + contralateral head-shadow 1-pole low-pass
    const float pan_r = 0.5f * (1.0f + lat);
    const float pan_l = 1.0f - pan_r;
    out.left_gain = out.attenuation * (0.28f + 0.72f * std::sqrt(pan_l));
    out.right_gain = out.attenuation * (0.28f + 0.72f * std::sqrt(pan_r));

    const float fc_ipsi = std::min(18000.0f, 0.45f * static_cast<float>(sr));
    const float fc_contra = std::clamp(18000.0f - 16000.0f * std::abs(lat), 1800.0f, fc_ipsi);
    if (lat >= 0.0f) {
        out.ild_right_lp_alpha = compute_lp_alpha(fc_ipsi, sr);
        out.ild_left_lp_alpha = compute_lp_alpha(fc_contra, sr);
    } else {
        out.ild_left_lp_alpha = compute_lp_alpha(fc_ipsi, sr);
        out.ild_right_lp_alpha = compute_lp_alpha(fc_contra, sr);
    }

    // 7. Elevation pinna filter cue
    const float fc_elev = (elev >= 0.0f) ? (18000.0f - 4000.0f * elev)
                                         : (18000.0f + 13500.0f * elev);
    out.elevation_lp_alpha = compute_lp_alpha(std::clamp(fc_elev, 2500.0f, fc_ipsi), sr);

    return out;
}

void BinauralVoiceDsp::reset() noexcept {
    delay_l_.fill(0.0f);
    delay_r_.fill(0.0f);
    write_idx_ = 0;
    ild_lp_l_ = 0.0f;
    ild_lp_r_ = 0.0f;
    pinna_lp_l_ = 0.0f;
    pinna_lp_r_ = 0.0f;
}

void BinauralVoiceDsp::process_sample(float in_l,
                                      float in_r,
                                      const SpatialParams& params,
                                      float& out_l,
                                      float& out_r) noexcept {
    const float safe_in_l = std::isfinite(in_l) ? in_l : 0.0f;
    const float safe_in_r = std::isfinite(in_r) ? in_r : 0.0f;
    delay_l_[write_idx_] = safe_in_l;
    delay_r_[write_idx_] = safe_in_r;

    const auto read_frac = [this](const std::array<float, kDelayLineSize>& buf,
                                  float delay_samples) noexcept -> float {
        const float clamped = std::clamp(delay_samples, 0.0f,
                                         static_cast<float>(kDelayLineSize - 2u));
        const uint32_t d0 = static_cast<uint32_t>(clamped);
        const float frac = clamped - static_cast<float>(d0);
        const uint32_t idx0 = (write_idx_ - d0) & kDelayLineMask;
        const uint32_t idx1 = (write_idx_ - (d0 + 1u)) & kDelayLineMask;
        return buf[idx0] * (1.0f - frac) + buf[idx1] * frac;
    };

    const float dl = read_frac(delay_l_, params.itd_left_samples);
    const float dr = read_frac(delay_r_, params.itd_right_samples);
    write_idx_ = (write_idx_ + 1u) & kDelayLineMask;

    ild_lp_l_ += params.ild_left_lp_alpha * (dl - ild_lp_l_);
    ild_lp_r_ += params.ild_right_lp_alpha * (dr - ild_lp_r_);

    pinna_lp_l_ += params.elevation_lp_alpha * (ild_lp_l_ - pinna_lp_l_);
    pinna_lp_r_ += params.elevation_lp_alpha * (ild_lp_r_ - pinna_lp_r_);

    out_l = pinna_lp_l_ * params.left_gain;
    out_r = pinna_lp_r_ * params.right_gain;
}

} // namespace stratum::audio
