#pragma once

#include "stratum/core/error.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/sequence.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace stratum::runtime {

struct SequenceExportConfig {
    std::filesystem::path scene_path;
    std::filesystem::path sequence_path;
    std::optional<scene::SequenceDocument> sequence_doc;
    std::filesystem::path out_dir;

    uint32_t fps = 24u;
    float start_sec = 0.0f;
    float end_sec = -1.0f; // < 0 => sequence duration_sec
    uint32_t max_frames = 0u; // 0 => unlimited (export full [start_sec..end_sec])

    uint32_t width = 1280u;
    uint32_t height = 720u;
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    rhi::VkDeviceSelection device_selection{};
    bool nextgen = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    bool enable_cloth_hair = false;
    bool enable_validation = false;
    bool require_validation = false;
    bool enable_sync_validation = false;

    uint32_t warmup_frames = 2u;
    bool write_manifest = true;
    uint64_t rng_seed = 0ULL;
    std::vector<std::filesystem::path> plugin_paths;
};

struct SequenceExportFrameRecord {
    uint32_t frame_index = 1u; // 1-based matching frame_000001.png
    float time_sec = 0.0f;
    std::string timecode;
    std::string filename;
    uint64_t rgba_fnv1a64 = 0ULL;
    uint64_t state_hash = 0ULL;
    uint32_t active_subtitles = 0u;
};

struct SequenceExportReport {
    std::string scene_name;
    std::string sequence_name;
    std::string backend_name;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t fps = 24u;
    uint32_t warmup_frames = 0u;
    float start_sec = 0.0f;
    float end_sec = 0.0f;
    uint64_t sequence_hash = 0ULL;
    uint64_t combined_frames_hash = 0ULL;
    std::filesystem::path out_dir;
    std::filesystem::path manifest_path;
    std::vector<SequenceExportFrameRecord> frames;
};

// Deterministic offline frame-accurate cinematic sequence exporter.
// Emits frame_000001.png .. frame_NNNNNN.png (with full PostFX, DOF, fade, letterbox,
// animated .stmat MaterialParam overrides, AnimBlend, and UiContext/UiRenderer subtitles)
// plus an optional deterministic per-frame hash manifest JSON.
[[nodiscard]] Result<SequenceExportReport> export_sequence_frames(const SequenceExportConfig& config);

[[nodiscard]] scene::JsonValue sequence_export_report_to_json(const SequenceExportReport& report);

} // namespace stratum::runtime
