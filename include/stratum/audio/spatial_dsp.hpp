#pragma once

#include "stratum/audio/audio_types.hpp"
#include "stratum/core/math.hpp"

#include <array>
#include <cstdint>

namespace stratum::audio {

struct SpatialParams {
    float distance = 0.0f;
    float attenuation = 1.0f;
    float left_gain = 1.0f;
    float right_gain = 1.0f;
    float doppler_pitch = 1.0f;
    float itd_left_samples = 0.0f;
    float itd_right_samples = 0.0f;
    float ild_left_lp_alpha = 1.0f;
    float ild_right_lp_alpha = 1.0f;
    float elevation_lp_alpha = 1.0f;
    float azimuth_sin = 0.0f;
    float elevation_sin = 0.0f;
};

[[nodiscard]] SpatialParams compute_spatial_gains(
    Vec3 listener_pos,
    Vec3 listener_fwd,
    Vec3 listener_up,
    Vec3 listener_vel,
    Vec3 source_pos,
    Vec3 source_vel,
    float min_dist,
    float max_dist,
    uint32_t sample_rate = kCanonicalSampleRate) noexcept;

class BinauralVoiceDsp {
public:
    static constexpr uint32_t kDelayLineSize = 128u;
    static constexpr uint32_t kDelayLineMask = kDelayLineSize - 1u;

    BinauralVoiceDsp() noexcept { reset(); }

    void reset() noexcept;

    void process_sample(float in_l,
                        float in_r,
                        const SpatialParams& params,
                        float& out_l,
                        float& out_r) noexcept;

private:
    std::array<float, kDelayLineSize> delay_l_{};
    std::array<float, kDelayLineSize> delay_r_{};
    uint32_t write_idx_ = 0;
    float ild_lp_l_ = 0.0f;
    float ild_lp_r_ = 0.0f;
    float pinna_lp_l_ = 0.0f;
    float pinna_lp_r_ = 0.0f;
};

} // namespace stratum::audio
