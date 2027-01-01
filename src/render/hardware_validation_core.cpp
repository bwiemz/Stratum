#include "stratum/render/hardware_validation.hpp"
#include "hardware_validation_scenes.hpp"

#include "stratum/animation/animation_cpu.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/visual_regression.hpp"
#include "stratum/ui/ui_context.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stratum::render {

namespace {

constexpr double kIdenticalPsnrCap = 999.0;

double round6(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::round(v * 1000000.0) / 1000000.0;
}

double rgb_luma(double r, double g, double b) noexcept {
    return 0.299 * r + 0.587 * g + 0.114 * b;
}

std::string sanitize_filename_token(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        const bool ok = (ch >= 'a' && ch <= 'z') ||
                        (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') ||
                        ch == '_' || ch == '-';
        out.push_back(ok ? ch : '_');
    }
    if (out.empty()) {
        out = "unnamed";
    }
    return out;
}

bool env_flag_on(const char* name) noexcept {
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') {
        return false;
    }
    const std::string_view sv(val);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" || sv == "yes" || sv == "YES";
}

// Strict JSON parsing helpers
bool read_req_string(const scene::JsonValue& obj, std::string_view key, std::string& out, std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_string()) {
        err = "Missing or non-string field '" + std::string(key) + "'";
        return false;
    }
    out = v->string_val;
    return true;
}

bool read_req_bool(const scene::JsonValue& obj, std::string_view key, bool& out, std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_bool()) {
        err = "Missing or non-boolean field '" + std::string(key) + "'";
        return false;
    }
    out = v->bool_val;
    return true;
}

bool read_req_double(const scene::JsonValue& obj, std::string_view key, double& out, std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) {
        err = "Missing or non-finite numeric field '" + std::string(key) + "'";
        return false;
    }
    out = v->number_val;
    return true;
}

bool read_req_u64(const scene::JsonValue& obj, std::string_view key, uint64_t& out, std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0) {
        err = "Missing or invalid unsigned integer field '" + std::string(key) + "'";
        return false;
    }
    const double rounded = std::floor(v->number_val);
    if (std::abs(v->number_val - rounded) > 1e-9 || rounded > 9007199254740991.0) {
        err = "Non-integer or out-of-range unsigned integer field '" + std::string(key) + "'";
        return false;
    }
    out = static_cast<uint64_t>(rounded);
    return true;
}

bool read_req_u32(const scene::JsonValue& obj, std::string_view key, uint32_t& out, std::string& err) {
    uint64_t tmp = 0ULL;
    if (!read_req_u64(obj, key, tmp, err)) {
        return false;
    }
    if (tmp > static_cast<uint64_t>(UINT32_MAX)) {
        err = "Field '" + std::string(key) + "' exceeds uint32_t range";
        return false;
    }
    out = static_cast<uint32_t>(tmp);
    return true;
}

bool read_req_u8(const scene::JsonValue& obj, std::string_view key, uint8_t& out, std::string& err) {
    uint64_t tmp = 0ULL;
    if (!read_req_u64(obj, key, tmp, err)) {
        return false;
    }
    if (tmp > 255ULL) {
        err = "Field '" + std::string(key) + "' exceeds uint8_t range";
        return false;
    }
    out = static_cast<uint8_t>(tmp);
    return true;
}

bool read_req_i32(const scene::JsonValue& obj, std::string_view key, int32_t& out, std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || !std::isfinite(v->number_val)) {
        err = "Missing or non-numeric signed integer field '" + std::string(key) + "'";
        return false;
    }
    const double rounded = std::trunc(v->number_val);
    if (std::abs(v->number_val - rounded) > 1e-9 ||
        rounded < static_cast<double>(INT32_MIN) ||
        rounded > static_cast<double>(INT32_MAX)) {
        err = "Invalid int32_t field '" + std::string(key) + "'";
        return false;
    }
    out = static_cast<int32_t>(rounded);
    return true;
}

bool read_req_string_array(const scene::JsonValue& obj,
                           std::string_view key,
                           std::vector<std::string>& out,
                           std::string& err) {
    const auto* v = obj.find(key);
    if (!v || !v->is_array()) {
        err = "Missing or non-array field '" + std::string(key) + "'";
        return false;
    }
    out.clear();
    out.reserve(v->array_val.size());
    for (const auto& item : v->array_val) {
        if (!item.is_string()) {
            err = "Non-string element in array '" + std::string(key) + "'";
            return false;
        }
        out.push_back(item.string_val);
    }
    return true;
}

scene::JsonValue string_vec_to_json(const std::vector<std::string>& items) {
    scene::JsonValue arr = scene::JsonValue::make_array();
    arr.array_val.reserve(items.size());
    for (const std::string& item : items) {
        arr.push_back(item);
    }
    return arr;
}

scene::JsonValue pixel_stats_to_json(const PixelIntegrityStats& ps) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("width", ps.width);
    j.set("height", ps.height);
    j.set("pixel_count", ps.pixel_count);
    j.set("hdr_checked", ps.hdr_checked);
    j.set("nan_sample_count", ps.nan_sample_count);
    j.set("inf_sample_count", ps.inf_sample_count);
    j.set("negative_hdr_sample_count", ps.negative_hdr_sample_count);
    j.set("hdr_max_channel", round6(ps.hdr_max_channel));
    j.set("min_luma", round6(ps.min_luma));
    j.set("max_luma", round6(ps.max_luma));
    j.set("mean_luma", round6(ps.mean_luma));
    j.set("luma_stddev", round6(ps.luma_stddev));
    j.set("dynamic_range", round6(ps.dynamic_range));
    j.set("unique_luma_levels", ps.unique_luma_levels);
    j.set("min_channel", static_cast<uint32_t>(ps.min_channel));
    j.set("max_channel", static_cast<uint32_t>(ps.max_channel));
    j.set("is_black_frame", ps.is_black_frame);
    j.set("is_uniform_frame", ps.is_uniform_frame);
    j.set("passed", ps.passed);
    j.set("failure_reason", ps.failure_reason);
    return j;
}

bool parse_pixel_stats(const scene::JsonValue& j, PixelIntegrityStats& out, std::string& err) {
    if (!j.is_object()) {
        err = "Expected object for pixel integrity stats";
        return false;
    }
    return read_req_u32(j, "width", out.width, err) &&
           read_req_u32(j, "height", out.height, err) &&
           read_req_u64(j, "pixel_count", out.pixel_count, err) &&
           read_req_bool(j, "hdr_checked", out.hdr_checked, err) &&
           read_req_u64(j, "nan_sample_count", out.nan_sample_count, err) &&
           read_req_u64(j, "inf_sample_count", out.inf_sample_count, err) &&
           read_req_u64(j, "negative_hdr_sample_count", out.negative_hdr_sample_count, err) &&
           read_req_double(j, "hdr_max_channel", out.hdr_max_channel, err) &&
           read_req_double(j, "min_luma", out.min_luma, err) &&
           read_req_double(j, "max_luma", out.max_luma, err) &&
           read_req_double(j, "mean_luma", out.mean_luma, err) &&
           read_req_double(j, "luma_stddev", out.luma_stddev, err) &&
           read_req_double(j, "dynamic_range", out.dynamic_range, err) &&
           read_req_u32(j, "unique_luma_levels", out.unique_luma_levels, err) &&
           read_req_u8(j, "min_channel", out.min_channel, err) &&
           read_req_u8(j, "max_channel", out.max_channel, err) &&
           read_req_bool(j, "is_black_frame", out.is_black_frame, err) &&
           read_req_bool(j, "is_uniform_frame", out.is_uniform_frame, err) &&
           read_req_bool(j, "passed", out.passed, err) &&
           read_req_string(j, "failure_reason", out.failure_reason, err);
}

scene::JsonValue parity_metrics_to_json(const ImageParityMetrics& pm) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("dimensions_match", pm.dimensions_match);
    j.set("width_a", pm.width_a);
    j.set("height_a", pm.height_a);
    j.set("width_b", pm.width_b);
    j.set("height_b", pm.height_b);
    j.set("psnr_db", round6(std::isfinite(pm.psnr_db) ? pm.psnr_db : kIdenticalPsnrCap));
    j.set("ssim", round6(pm.ssim));
    j.set("mae", round6(pm.mae));
    j.set("rmse", round6(pm.rmse));
    j.set("max_channel_diff", static_cast<uint32_t>(pm.max_channel_diff));
    j.set("channel_threshold", static_cast<uint32_t>(pm.channel_threshold));
    j.set("pct_pixels_over_threshold", round6(pm.pct_pixels_over_threshold));
    return j;
}

bool parse_parity_metrics(const scene::JsonValue& j, ImageParityMetrics& out, std::string& err) {
    if (!j.is_object()) {
        err = "Expected object for image parity metrics";
        return false;
    }
    return read_req_bool(j, "dimensions_match", out.dimensions_match, err) &&
           read_req_u32(j, "width_a", out.width_a, err) &&
           read_req_u32(j, "height_a", out.height_a, err) &&
           read_req_u32(j, "width_b", out.width_b, err) &&
           read_req_u32(j, "height_b", out.height_b, err) &&
           read_req_double(j, "psnr_db", out.psnr_db, err) &&
           read_req_double(j, "ssim", out.ssim, err) &&
           read_req_double(j, "mae", out.mae, err) &&
           read_req_double(j, "rmse", out.rmse, err) &&
           read_req_u8(j, "max_channel_diff", out.max_channel_diff, err) &&
           read_req_u8(j, "channel_threshold", out.channel_threshold, err) &&
           read_req_double(j, "pct_pixels_over_threshold", out.pct_pixels_over_threshold, err);
}

scene::JsonValue validation_probe_to_json(const ValidationLayerProbeInfo& vp) {
    scene::JsonValue j = scene::JsonValue::make_object();
    j.set("validation_layer_available", vp.validation_layer_available);
    j.set("sync_validation_available", vp.sync_validation_available);
    j.set("best_practices_available", vp.best_practices_available);
    j.set("gpu_assisted_available", vp.gpu_assisted_available);
    j.set("validation_layer_description", vp.validation_layer_description);
    j.set("validation_spec_version", vp.validation_spec_version);
    j.set("validation_impl_version", vp.validation_impl_version);
    j.set("best_practices_probed", vp.best_practices_probed);
    j.set("best_practices_active", vp.best_practices_active);
    j.set("best_practices_warnings", vp.best_practices_warnings);
    j.set("best_practices_errors", vp.best_practices_errors);
    j.set("best_practices_detail", vp.best_practices_detail);
    j.set("gpu_assisted_probed", vp.gpu_assisted_probed);
    j.set("gpu_assisted_active", vp.gpu_assisted_active);
    j.set("gpu_assisted_warnings", vp.gpu_assisted_warnings);
    j.set("gpu_assisted_errors", vp.gpu_assisted_errors);
    j.set("gpu_assisted_detail", vp.gpu_assisted_detail);
    return j;
}

// Reports written before this part existed do not have it.
bool parse_upscaler_evidence(const scene::JsonValue& j, rhi::UpscalerEvidence& out, std::string& err) {
    for (const auto& part : rhi::kUpscalerEvidenceParts) {
        rhi::CheckResult& r = out.*part.result;
        const auto* item = j.find(part.name);
        const auto* state = item ? item->find("state") : nullptr;
        const auto* detail = item ? item->find("detail") : nullptr;
        if (!state || !state->is_string() || !rhi::parse_check_state(state->string_val, r.state) || !detail ||
            !detail->is_string()) {
            err = "Invalid 'upscaler_evidence." + std::string(part.name) + "'";
            return false;
        }
        r.detail = detail->string_val;
    }
    return true;
}

bool parse_validation_probe(const scene::JsonValue& j, ValidationLayerProbeInfo& out, std::string& err) {
    if (!j.is_object()) {
        err = "Expected object for validation_probe";
        return false;
    }
    return read_req_bool(j, "validation_layer_available", out.validation_layer_available, err) &&
           read_req_bool(j, "sync_validation_available", out.sync_validation_available, err) &&
           read_req_bool(j, "best_practices_available", out.best_practices_available, err) &&
           read_req_bool(j, "gpu_assisted_available", out.gpu_assisted_available, err) &&
           read_req_string(j, "validation_layer_description", out.validation_layer_description, err) &&
           read_req_u32(j, "validation_spec_version", out.validation_spec_version, err) &&
           read_req_u32(j, "validation_impl_version", out.validation_impl_version, err) &&
           read_req_bool(j, "best_practices_probed", out.best_practices_probed, err) &&
           read_req_bool(j, "best_practices_active", out.best_practices_active, err) &&
           read_req_u64(j, "best_practices_warnings", out.best_practices_warnings, err) &&
           read_req_u64(j, "best_practices_errors", out.best_practices_errors, err) &&
           read_req_string(j, "best_practices_detail", out.best_practices_detail, err) &&
           read_req_bool(j, "gpu_assisted_probed", out.gpu_assisted_probed, err) &&
           read_req_bool(j, "gpu_assisted_active", out.gpu_assisted_active, err) &&
           read_req_u64(j, "gpu_assisted_warnings", out.gpu_assisted_warnings, err) &&
           read_req_u64(j, "gpu_assisted_errors", out.gpu_assisted_errors, err) &&
           read_req_string(j, "gpu_assisted_detail", out.gpu_assisted_detail, err);
}

bool is_valid_backend_name(std::string_view name) noexcept {
    return name == "all" || name == "vulkan" || name == "opengl" || name == "software";
}

void build_rhi_ui_overlay_arrays(const ui::UiContext& ui_ctx,
                                 std::vector<rhi::RhiUiVertex>& out_verts,
                                 std::vector<uint32_t>& out_indices,
                                 std::vector<rhi::RhiUiDrawCmd>& out_cmds,
                                 rhi::RhiUiOverlayData& out_data) {
    out_verts.clear();
    out_indices.clear();
    out_cmds.clear();

    const ui::UiDrawList& dl = ui_ctx.draw_list();
    out_verts.reserve(dl.vertices().size());
    for (const ui::UiVertex& v : dl.vertices()) {
        rhi::RhiUiVertex rv{};
        rv.pos[0] = v.pos[0];
        rv.pos[1] = v.pos[1];
        rv.uv[0] = v.uv[0];
        rv.uv[1] = v.uv[1];
        rv.color = v.color;
        rv.flags = v.flags;
        out_verts.push_back(rv);
    }
    out_indices.assign(dl.indices().begin(), dl.indices().end());
    out_cmds.reserve(dl.commands().size());
    for (const ui::UiDrawCmd& c : dl.commands()) {
        rhi::RhiUiDrawCmd rc{};
        rc.index_offset = c.index_offset;
        rc.index_count = c.index_count;
        rc.clip_x = c.clip_rect.x;
        rc.clip_y = c.clip_rect.y;
        rc.clip_w = c.clip_rect.w;
        rc.clip_h = c.clip_rect.h;
        rc.texture_id = c.texture_id;
        rc.is_sdf = c.is_sdf;
        out_cmds.push_back(rc);
    }
    out_data.vertices = out_verts;
    out_data.indices = out_indices;
    out_data.commands = out_cmds;
    out_data.sdf_atlas_r8 = ui_ctx.font().sdf_r8();
    out_data.sdf_width = ui_ctx.font().width();
    out_data.sdf_height = ui_ctx.font().height();
}

} // namespace

// ============================================================================
// Canonical Feature Registry
// ============================================================================

std::vector<std::string_view> canonical_hardware_validation_features() {
    return {
        kValFeaturePbrCsm,
        kValFeatureSkinnedIk,
        kValFeatureDdgiAtmo,
        kValFeatureVgeoVt,
        kValFeatureRayTracing,
        kValFeatureClothHairPostFx,
        kValFeatureCustomMatUi,
        kValFeatureAetherCitadel,
        kValFeatureSolarisVanguard
    };
}

bool is_valid_hardware_validation_feature(std::string_view feature_id) noexcept {
    return feature_id == kValFeaturePbrCsm ||
           feature_id == kValFeatureSkinnedIk ||
           feature_id == kValFeatureDdgiAtmo ||
           feature_id == kValFeatureVgeoVt ||
           feature_id == kValFeatureRayTracing ||
           feature_id == kValFeatureClothHairPostFx ||
           feature_id == kValFeatureCustomMatUi ||
           feature_id == kValFeatureAetherCitadel ||
           feature_id == kValFeatureSolarisVanguard;
}

std::string_view hardware_validation_feature_display_name(std::string_view feature_id) noexcept {
    if (feature_id == kValFeaturePbrCsm) return "PBR Bindless + TBN/ORM/Emissive + 3-Cascade CSM Shadows";
    if (feature_id == kValFeatureSkinnedIk) return "Skinned Skeletal Animation + Procedural IK";
    if (feature_id == kValFeatureDdgiAtmo) return "Next-Gen DDGI + Volumetric Clouds & Atmospheric Scattering";
    if (feature_id == kValFeatureVgeoVt) return "Virtualized Geometry (Meshlets/Compute) + Virtual Texturing";
    if (feature_id == kValFeatureRayTracing) return "Hardware Ray Tracing vs DDGI/SSR Fallback";
    if (feature_id == kValFeatureClothHairPostFx) return "Cloth/Hair + Particles + Post-FX & Upscaler Recovery";
    if (feature_id == kValFeatureCustomMatUi) return "Custom .stmat v2 Shaders + Runtime UI Overlay";
    if (feature_id == kValFeatureAetherCitadel) return "Demo Scene: Aether Citadel (--p3-all)";
    if (feature_id == kValFeatureSolarisVanguard) return "Demo Scene: Solaris Vanguard (Orbital Bastion)";
    return "Unknown Feature";
}

// ============================================================================
// Pure-CPU Pixel Integrity & Image Comparison Utilities
// ============================================================================

PixelIntegrityStats analyze_rgba8_pixels(std::span<const uint8_t> rgba8,
                                         uint32_t width,
                                         uint32_t height,
                                         const PixelIntegrityThresholds& thresholds) noexcept {
    PixelIntegrityStats stats{};
    stats.width = width;
    stats.height = height;

    const uint64_t expected_pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (width == 0u || height == 0u || rgba8.size() != static_cast<size_t>(expected_pixels * 4ULL)) {
        stats.passed = false;
        stats.failure_reason = "Invalid or empty RGBA8 framebuffer dimensions/payload";
        return stats;
    }

    stats.pixel_count = expected_pixels;
    double min_l = 255.0;
    double max_l = 0.0;
    double sum_l = 0.0;
    double sum_sq_l = 0.0;
    uint8_t min_ch = 255u;
    uint8_t max_ch = 0u;
    std::array<bool, 256> seen_luma{};
    uint32_t unique_count = 0u;

    for (uint64_t p = 0ULL; p < expected_pixels; ++p) {
        const size_t off = static_cast<size_t>(p) * 4u;
        const uint8_t r = rgba8[off + 0u];
        const uint8_t g = rgba8[off + 1u];
        const uint8_t b = rgba8[off + 2u];
        min_ch = std::min({min_ch, r, g, b});
        max_ch = std::max({max_ch, r, g, b});
        const double luma = rgb_luma(static_cast<double>(r), static_cast<double>(g), static_cast<double>(b));
        min_l = std::min(min_l, luma);
        max_l = std::max(max_l, luma);
        sum_l += luma;
        sum_sq_l += luma * luma;
        const uint32_t bucket = static_cast<uint32_t>(std::clamp(std::lround(luma), 0L, 255L));
        if (!seen_luma[bucket]) {
            seen_luma[bucket] = true;
            ++unique_count;
        }
    }

    const double inv_n = 1.0 / static_cast<double>(expected_pixels);
    const double mean_l = sum_l * inv_n;
    const double variance = std::max(0.0, (sum_sq_l * inv_n) - (mean_l * mean_l));

    stats.min_luma = round6(min_l);
    stats.max_luma = round6(max_l);
    stats.mean_luma = round6(mean_l);
    stats.luma_stddev = round6(std::sqrt(variance));
    stats.dynamic_range = round6(max_l - min_l);
    stats.unique_luma_levels = unique_count;
    stats.min_channel = min_ch;
    stats.max_channel = max_ch;
    stats.is_black_frame = (mean_l < thresholds.min_mean_luma);
    stats.is_uniform_frame = (stats.luma_stddev < thresholds.min_luma_stddev) ||
                             (stats.dynamic_range < thresholds.min_dynamic_range) ||
                             (stats.unique_luma_levels < thresholds.min_unique_luma_levels);

    std::vector<std::string> reasons;
    if (stats.is_black_frame) {
        reasons.push_back(std::format("Black frame detected (mean_luma={:.2f} < {:.2f})",
                                      stats.mean_luma, thresholds.min_mean_luma));
    }
    if (mean_l > thresholds.max_mean_luma) {
        reasons.push_back(std::format("Blown-out white frame detected (mean_luma={:.2f} > {:.2f})",
                                      stats.mean_luma, thresholds.max_mean_luma));
    }
    if (stats.is_uniform_frame) {
        reasons.push_back(std::format("Uniform/flat frame detected (stddev={:.2f}, range={:.2f}, unique={})",
                                      stats.luma_stddev, stats.dynamic_range, stats.unique_luma_levels));
    }
    stats.passed = reasons.empty();
    if (!reasons.empty()) {
        for (size_t i = 0u; i < reasons.size(); ++i) {
            if (i > 0u) stats.failure_reason += "; ";
            stats.failure_reason += reasons[i];
        }
    }
    return stats;
}

PixelIntegrityStats analyze_rgba32f_pixels(std::span<const float> rgba32f,
                                           uint32_t width,
                                           uint32_t height,
                                           const PixelIntegrityThresholds& thresholds) noexcept {
    PixelIntegrityStats stats{};
    stats.width = width;
    stats.height = height;
    stats.hdr_checked = true;

    const uint64_t expected_pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (width == 0u || height == 0u || rgba32f.size() != static_cast<size_t>(expected_pixels * 4ULL)) {
        stats.passed = false;
        stats.failure_reason = "Invalid or empty RGBA32F HDR framebuffer dimensions/payload";
        return stats;
    }

    stats.pixel_count = expected_pixels;
    double min_l = 255.0;
    double max_l = 0.0;
    double sum_l = 0.0;
    double sum_sq_l = 0.0;
    double hdr_peak = 0.0;
    uint64_t finite_pixels = 0ULL;
    uint8_t min_ch = 255u;
    uint8_t max_ch = 0u;
    std::array<bool, 256> seen_luma{};
    uint32_t unique_count = 0u;

    for (uint64_t p = 0ULL; p < expected_pixels; ++p) {
        const size_t off = static_cast<size_t>(p) * 4u;
        bool pixel_finite = true;
        for (size_t ch = 0u; ch < 4u; ++ch) {
            const float sample = rgba32f[off + ch];
            if (std::isnan(sample)) {
                ++stats.nan_sample_count;
                pixel_finite = false;
            } else if (std::isinf(sample)) {
                ++stats.inf_sample_count;
                pixel_finite = false;
            } else {
                if (ch < 3u) {
                    if (sample < -1e-4f) {
                        ++stats.negative_hdr_sample_count;
                    }
                    hdr_peak = std::max(hdr_peak, static_cast<double>(sample));
                }
            }
        }
        if (!pixel_finite) {
            continue;
        }
        ++finite_pixels;
        // Tonemap Reinhard->sRGB proxy purely for luminance/dynamic range stats when called standalone
        const auto map_u8 = [](float v) noexcept -> uint8_t {
            const float clamped = std::max(0.0f, v);
            const float tm = clamped / (1.0f + clamped);
            const float srgb = std::pow(std::clamp(tm, 0.0f, 1.0f), 1.0f / 2.2f);
            return static_cast<uint8_t>(std::clamp(std::lround(srgb * 255.0f), 0L, 255L));
        };
        const uint8_t r8 = map_u8(rgba32f[off + 0u]);
        const uint8_t g8 = map_u8(rgba32f[off + 1u]);
        const uint8_t b8 = map_u8(rgba32f[off + 2u]);
        min_ch = std::min({min_ch, r8, g8, b8});
        max_ch = std::max({max_ch, r8, g8, b8});
        const double luma = rgb_luma(static_cast<double>(r8), static_cast<double>(g8), static_cast<double>(b8));
        min_l = std::min(min_l, luma);
        max_l = std::max(max_l, luma);
        sum_l += luma;
        sum_sq_l += luma * luma;
        const uint32_t bucket = static_cast<uint32_t>(std::clamp(std::lround(luma), 0L, 255L));
        if (!seen_luma[bucket]) {
            seen_luma[bucket] = true;
            ++unique_count;
        }
    }

    stats.hdr_max_channel = round6(hdr_peak);
    if (finite_pixels > 0ULL) {
        const double inv_n = 1.0 / static_cast<double>(finite_pixels);
        const double mean_l = sum_l * inv_n;
        const double variance = std::max(0.0, (sum_sq_l * inv_n) - (mean_l * mean_l));
        stats.min_luma = round6(min_l);
        stats.max_luma = round6(max_l);
        stats.mean_luma = round6(mean_l);
        stats.luma_stddev = round6(std::sqrt(variance));
        stats.dynamic_range = round6(max_l - min_l);
        stats.unique_luma_levels = unique_count;
        stats.min_channel = min_ch;
        stats.max_channel = max_ch;
        stats.is_black_frame = (mean_l < thresholds.min_mean_luma);
        stats.is_uniform_frame = (stats.luma_stddev < thresholds.min_luma_stddev) ||
                                 (stats.dynamic_range < thresholds.min_dynamic_range) ||
                                 (stats.unique_luma_levels < thresholds.min_unique_luma_levels);
    } else {
        stats.is_black_frame = true;
        stats.is_uniform_frame = true;
    }

    std::vector<std::string> reasons;
    if (!thresholds.allow_nan_inf && stats.nan_sample_count > 0ULL) {
        reasons.push_back(std::format("HDR NaN samples detected ({})", stats.nan_sample_count));
    }
    if (!thresholds.allow_nan_inf && stats.inf_sample_count > 0ULL) {
        reasons.push_back(std::format("HDR Inf samples detected ({})", stats.inf_sample_count));
    }
    if (stats.is_black_frame) {
        reasons.push_back(std::format("HDR black frame detected (mean_luma={:.2f} < {:.2f})",
                                      stats.mean_luma, thresholds.min_mean_luma));
    }
    if (stats.is_uniform_frame) {
        reasons.push_back(std::format("HDR uniform frame detected (stddev={:.2f}, range={:.2f})",
                                      stats.luma_stddev, stats.dynamic_range));
    }
    stats.passed = reasons.empty();
    for (size_t i = 0u; i < reasons.size(); ++i) {
        if (i > 0u) stats.failure_reason += "; ";
        stats.failure_reason += reasons[i];
    }
    return stats;
}

PixelIntegrityStats combine_ldr_and_hdr_integrity(const PixelIntegrityStats& ldr_stats,
                                                  const PixelIntegrityStats& hdr_stats,
                                                  const PixelIntegrityThresholds& thresholds) noexcept {
    PixelIntegrityStats merged = ldr_stats;
    merged.hdr_checked = hdr_stats.hdr_checked;
    merged.nan_sample_count = hdr_stats.nan_sample_count;
    merged.inf_sample_count = hdr_stats.inf_sample_count;
    merged.negative_hdr_sample_count = hdr_stats.negative_hdr_sample_count;
    merged.hdr_max_channel = hdr_stats.hdr_max_channel;

    std::vector<std::string> reasons;
    if (!ldr_stats.passed && !ldr_stats.failure_reason.empty()) {
        reasons.push_back(ldr_stats.failure_reason);
    }
    if (!thresholds.allow_nan_inf && merged.nan_sample_count > 0ULL) {
        reasons.push_back(std::format("HDR NaN samples detected ({})", merged.nan_sample_count));
    }
    if (!thresholds.allow_nan_inf && merged.inf_sample_count > 0ULL) {
        reasons.push_back(std::format("HDR Inf samples detected ({})", merged.inf_sample_count));
    }
    merged.passed = reasons.empty();
    merged.failure_reason.clear();
    for (size_t i = 0u; i < reasons.size(); ++i) {
        if (i > 0u) merged.failure_reason += "; ";
        merged.failure_reason += reasons[i];
    }
    return merged;
}

ImageParityMetrics compare_rgba8_images(std::span<const uint8_t> rgba8_a,
                                        uint32_t width_a,
                                        uint32_t height_a,
                                        std::span<const uint8_t> rgba8_b,
                                        uint32_t width_b,
                                        uint32_t height_b,
                                        uint8_t channel_threshold) noexcept {
    ImageParityMetrics m{};
    m.width_a = width_a;
    m.height_a = height_a;
    m.width_b = width_b;
    m.height_b = height_b;
    m.channel_threshold = channel_threshold;

    const uint64_t px_a = static_cast<uint64_t>(width_a) * static_cast<uint64_t>(height_a);
    const uint64_t px_b = static_cast<uint64_t>(width_b) * static_cast<uint64_t>(height_b);
    if (width_a == 0u || height_a == 0u || width_a != width_b || height_a != height_b ||
        rgba8_a.size() != static_cast<size_t>(px_a * 4ULL) ||
        rgba8_b.size() != static_cast<size_t>(px_b * 4ULL)) {
        m.dimensions_match = false;
        return m;
    }

    m.dimensions_match = true;
    const size_t pixel_count = static_cast<size_t>(px_a);
    const size_t sample_count = pixel_count * 3u;

    uint64_t sum_abs = 0ULL;
    uint64_t sum_sq = 0ULL;
    uint8_t max_diff = 0u;
    uint64_t pixels_over = 0ULL;

    for (size_t p = 0u; p < pixel_count; ++p) {
        const size_t o = p * 4u;
        uint8_t pmax = 0u;
        for (size_t c = 0u; c < 3u; ++c) {
            const int d = std::abs(static_cast<int>(rgba8_a[o + c]) - static_cast<int>(rgba8_b[o + c]));
            const auto du = static_cast<uint8_t>(d);
            sum_abs += static_cast<uint64_t>(du);
            sum_sq += static_cast<uint64_t>(du) * static_cast<uint64_t>(du);
            pmax = std::max(pmax, du);
        }
        max_diff = std::max(max_diff, pmax);
        if (pmax > channel_threshold) {
            ++pixels_over;
        }
    }

    const double mse = static_cast<double>(sum_sq) / static_cast<double>(sample_count);
    m.mae = round6(static_cast<double>(sum_abs) / static_cast<double>(sample_count));
    m.rmse = round6(std::sqrt(mse));
    m.max_channel_diff = max_diff;
    m.pct_pixels_over_threshold = round6((static_cast<double>(pixels_over) * 100.0) / static_cast<double>(pixel_count));
    m.psnr_db = (mse == 0.0)
        ? kIdenticalPsnrCap
        : round6(std::min(kIdenticalPsnrCap, 10.0 * std::log10((255.0 * 255.0) / mse)));

    // Standard 8x8 luminance block SSIM (Wang et al. 2004)
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr uint32_t kBlock = 8u;

    double ssim_sum = 0.0;
    uint64_t block_count = 0ULL;
    for (uint32_t by = 0u; by < height_a; by += kBlock) {
        const uint32_t y_end = std::min(by + kBlock, height_a);
        for (uint32_t bx = 0u; bx < width_a; bx += kBlock) {
            const uint32_t x_end = std::min(bx + kBlock, width_a);
            const uint32_t n = (y_end - by) * (x_end - bx);
            double sum_x = 0.0;
            double sum_y = 0.0;
            for (uint32_t y = by; y < y_end; ++y) {
                for (uint32_t x = bx; x < x_end; ++x) {
                    const size_t o = (static_cast<size_t>(y) * width_a + x) * 4u;
                    sum_x += rgb_luma(rgba8_a[o], rgba8_a[o + 1u], rgba8_a[o + 2u]);
                    sum_y += rgb_luma(rgba8_b[o], rgba8_b[o + 1u], rgba8_b[o + 2u]);
                }
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            const double mu_x = sum_x * inv_n;
            const double mu_y = sum_y * inv_n;

            double var_x = 0.0;
            double var_y = 0.0;
            double cov_xy = 0.0;
            for (uint32_t y = by; y < y_end; ++y) {
                for (uint32_t x = bx; x < x_end; ++x) {
                    const size_t o = (static_cast<size_t>(y) * width_a + x) * 4u;
                    const double dx = rgb_luma(rgba8_a[o], rgba8_a[o + 1u], rgba8_a[o + 2u]) - mu_x;
                    const double dy = rgb_luma(rgba8_b[o], rgba8_b[o + 1u], rgba8_b[o + 2u]) - mu_y;
                    var_x += dx * dx;
                    var_y += dy * dy;
                    cov_xy += dx * dy;
                }
            }
            var_x *= inv_n;
            var_y *= inv_n;
            cov_xy *= inv_n;

            const double num = (2.0 * mu_x * mu_y + kC1) * (2.0 * cov_xy + kC2);
            const double den = (mu_x * mu_x + mu_y * mu_y + kC1) * (var_x + var_y + kC2);
            ssim_sum += (den > 0.0) ? (num / den) : 1.0;
            ++block_count;
        }
    }

    m.ssim = (sum_abs == 0ULL)
        ? 1.0
        : round6((block_count > 0ULL) ? (ssim_sum / static_cast<double>(block_count)) : 0.0);
    return m;
}

CrossGpuParityFeatureResult evaluate_cross_gpu_feature_parity(
    std::string_view feature_id,
    std::span<const uint8_t> rgba8_a,
    uint32_t width_a,
    uint32_t height_a,
    std::span<const uint8_t> rgba8_b,
    uint32_t width_b,
    uint32_t height_b,
    bool is_capability_divergent,
    double min_psnr_db,
    double min_ssim,
    uint8_t channel_threshold,
    std::string_view note) {
    CrossGpuParityFeatureResult res{};
    res.feature_id = std::string(feature_id);
    res.is_capability_divergent = is_capability_divergent;
    res.min_psnr_db = round6(min_psnr_db);
    res.min_ssim = round6(min_ssim);
    res.note = std::string(note);
    res.metrics = compare_rgba8_images(rgba8_a, width_a, height_a,
                                       rgba8_b, width_b, height_b,
                                       channel_threshold);

    if (!res.metrics.dimensions_match) {
        res.passed = false;
        res.failure_reason = std::format("Dimension mismatch: {}x{} vs {}x{}",
                                         width_a, height_a, width_b, height_b);
        return res;
    }

    std::vector<std::string> reasons;
    if (res.metrics.psnr_db < res.min_psnr_db) {
        reasons.push_back(std::format("PSNR {:.2f} dB < {:.2f} dB",
                                      res.metrics.psnr_db, res.min_psnr_db));
    }
    if (res.metrics.ssim < res.min_ssim) {
        reasons.push_back(std::format("SSIM {:.4f} < {:.4f}",
                                      res.metrics.ssim, res.min_ssim));
    }
    res.passed = reasons.empty();
    for (size_t i = 0u; i < reasons.size(); ++i) {
        if (i > 0u) res.failure_reason += "; ";
        res.failure_reason += reasons[i];
    }
    return res;
}

// ============================================================================
// Deterministic JSON Serialization & Strict Validation Parser
// ============================================================================

scene::JsonValue to_json_value(const HardwareRenderValidationReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("schema_version", report.schema_version);
    root.set("requested_backend", report.requested_backend);
    root.set("all_gpus_requested", report.all_gpus_requested);
    root.set("sync_validation_requested", report.sync_validation_requested);
    root.set("strict_mode", report.strict_mode);
    root.set("cpu_only_build", report.cpu_only_build);
    root.set("width", report.width);
    root.set("height", report.height);
    root.set("total_devices", report.total_devices);
    root.set("passed_devices", report.passed_devices);
    root.set("failed_devices", report.failed_devices);
    root.set("total_feature_runs", report.total_feature_runs);
    root.set("passed_feature_runs", report.passed_feature_runs);
    root.set("failed_feature_runs", report.failed_feature_runs);
    root.set("total_vk_validation_errors", report.total_vk_validation_errors);
    root.set("total_vk_sync_errors", report.total_vk_sync_errors);
    root.set("total_vk_validation_warnings", report.total_vk_validation_warnings);
    root.set("leaked_bytes_after_teardown", report.leaked_bytes_after_teardown);
    root.set("passed", report.passed);

    scene::JsonValue devices_arr = scene::JsonValue::make_array();
    for (const HardwareDeviceValidationResult& d : report.devices) {
        scene::JsonValue dj = scene::JsonValue::make_object();
        dj.set("device_id", d.device_id);
        dj.set("backend", d.backend);
        dj.set("gpu_index", d.gpu_index);
        dj.set("device_name", d.device_name);
        dj.set("vendor_id", d.vendor_id);
        dj.set("vendor_name", d.vendor_name);
        dj.set("driver_name", d.driver_name);
        dj.set("driver_info", d.driver_info);
        dj.set("api_version", d.api_version);
        dj.set("dedicated_vram_bytes", d.dedicated_vram_bytes);
        dj.set("hardware_accelerated", d.hardware_accelerated);
        dj.set("vk_validation_enabled", d.vk_validation_enabled);
        dj.set("vk_sync_validation_enabled", d.vk_sync_validation_enabled);
        dj.set("total_vk_validation_errors", d.total_vk_validation_errors);
        dj.set("total_vk_sync_errors", d.total_vk_sync_errors);
        dj.set("total_vk_validation_warnings", d.total_vk_validation_warnings);
        dj.set("leaked_bytes_after_teardown", d.leaked_bytes_after_teardown);
        dj.set("passed_features", d.passed_features);
        dj.set("failed_features", d.failed_features);
        dj.set("passed", d.passed);
        dj.set("validation_probe", validation_probe_to_json(d.validation_probe));
        if (auto evidence = scene::parse_json(rhi::to_json(d.upscaler_evidence, 0))) {
            dj.set("upscaler_evidence", std::move(*evidence));
        }
        dj.set("active_hardware_features", string_vec_to_json(d.active_hardware_features));
        dj.set("fallback_hardware_features", string_vec_to_json(d.fallback_hardware_features));

        scene::JsonValue feat_arr = scene::JsonValue::make_array();
        for (const FeatureValidationResult& f : d.features) {
            scene::JsonValue fj = scene::JsonValue::make_object();
            fj.set("feature_id", f.feature_id);
            fj.set("display_name", f.display_name);
            fj.set("executed", f.executed);
            fj.set("passed", f.passed);
            fj.set("hardware_path_active", f.hardware_path_active);
            fj.set("fallback_path_active", f.fallback_path_active);
            fj.set("active_path", f.active_path);
            fj.set("detail", f.detail);
            fj.set("frames_rendered", f.frames_rendered);
            fj.set("render_ms", round6(f.render_ms));
            fj.set("pixels", pixel_stats_to_json(f.pixels));
            fj.set("vk_validation_errors", f.vk_validation_errors);
            fj.set("vk_sync_errors", f.vk_sync_errors);
            fj.set("vk_validation_warnings", f.vk_validation_warnings);
            fj.set("leaked_bytes_after_pass", f.leaked_bytes_after_pass);
            fj.set("capture_path", f.capture_path);
            fj.set("failure_reasons", string_vec_to_json(f.failure_reasons));
            feat_arr.push_back(std::move(fj));
        }
        dj.set("features", std::move(feat_arr));
        dj.set("failure_reasons", string_vec_to_json(d.failure_reasons));
        devices_arr.push_back(std::move(dj));
    }
    root.set("devices", std::move(devices_arr));

    scene::JsonValue parity_arr = scene::JsonValue::make_array();
    for (const CrossGpuParityResult& p : report.cross_gpu_parity) {
        scene::JsonValue pj = scene::JsonValue::make_object();
        pj.set("device_a_id", p.device_a_id);
        pj.set("device_a_name", p.device_a_name);
        pj.set("device_b_id", p.device_b_id);
        pj.set("device_b_name", p.device_b_name);
        pj.set("avg_psnr_db", round6(p.avg_psnr_db));
        pj.set("min_psnr_db", round6(p.min_psnr_db));
        pj.set("avg_ssim", round6(p.avg_ssim));
        pj.set("min_ssim", round6(p.min_ssim));
        pj.set("passed_features", p.passed_features);
        pj.set("failed_features", p.failed_features);
        pj.set("passed", p.passed);

        scene::JsonValue pf_arr = scene::JsonValue::make_array();
        for (const CrossGpuParityFeatureResult& pf : p.features) {
            scene::JsonValue pfj = scene::JsonValue::make_object();
            pfj.set("feature_id", pf.feature_id);
            pfj.set("metrics", parity_metrics_to_json(pf.metrics));
            pfj.set("min_psnr_db", round6(pf.min_psnr_db));
            pfj.set("min_ssim", round6(pf.min_ssim));
            pfj.set("is_capability_divergent", pf.is_capability_divergent);
            pfj.set("passed", pf.passed);
            pfj.set("diff_path", pf.diff_path);
            pfj.set("note", pf.note);
            pfj.set("failure_reason", pf.failure_reason);
            pf_arr.push_back(std::move(pfj));
        }
        pj.set("features", std::move(pf_arr));
        pj.set("failure_reasons", string_vec_to_json(p.failure_reasons));
        parity_arr.push_back(std::move(pj));
    }
    root.set("cross_gpu_parity", std::move(parity_arr));
    root.set("failure_reasons", string_vec_to_json(report.failure_reasons));
    return root;
}

std::string to_json(const HardwareRenderValidationReport& report, int indent) {
    return scene::dump_json(to_json_value(report), indent);
}

Status write_hardware_validation_report_json(const std::filesystem::path& out_path,
                                             const HardwareRenderValidationReport& report) {
    if (out_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty report output path"));
    }
    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating report directory: " + ec.message()));
        }
    }
    const std::string payload = to_json(report, 2);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed opening report file: " + out_path.string()));
    }
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.put('\n');
    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed writing report file: " + out_path.string()));
    }
    return {};
}

Result<HardwareRenderValidationReport> parse_hardware_validation_report_json(std::string_view json_text) {
    auto parsed = scene::parse_json(json_text);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    if (!parsed->is_object()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Hardware validation report JSON root must be an object"));
    }

    const scene::JsonValue& root = *parsed;
    HardwareRenderValidationReport rep{};
    std::string err;

    if (!read_req_u32(root, "schema_version", rep.schema_version, err) ||
        !read_req_string(root, "requested_backend", rep.requested_backend, err) ||
        !read_req_bool(root, "all_gpus_requested", rep.all_gpus_requested, err) ||
        !read_req_bool(root, "sync_validation_requested", rep.sync_validation_requested, err) ||
        !read_req_bool(root, "strict_mode", rep.strict_mode, err) ||
        !read_req_bool(root, "cpu_only_build", rep.cpu_only_build, err) ||
        !read_req_u32(root, "width", rep.width, err) ||
        !read_req_u32(root, "height", rep.height, err) ||
        !read_req_u32(root, "total_devices", rep.total_devices, err) ||
        !read_req_u32(root, "passed_devices", rep.passed_devices, err) ||
        !read_req_u32(root, "failed_devices", rep.failed_devices, err) ||
        !read_req_u32(root, "total_feature_runs", rep.total_feature_runs, err) ||
        !read_req_u32(root, "passed_feature_runs", rep.passed_feature_runs, err) ||
        !read_req_u32(root, "failed_feature_runs", rep.failed_feature_runs, err) ||
        !read_req_u64(root, "total_vk_validation_errors", rep.total_vk_validation_errors, err) ||
        !read_req_u64(root, "total_vk_sync_errors", rep.total_vk_sync_errors, err) ||
        !read_req_u64(root, "total_vk_validation_warnings", rep.total_vk_validation_warnings, err) ||
        !read_req_u64(root, "leaked_bytes_after_teardown", rep.leaked_bytes_after_teardown, err) ||
        !read_req_bool(root, "passed", rep.passed, err) ||
        !read_req_string_array(root, "failure_reasons", rep.failure_reasons, err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }

    if (rep.schema_version != kHardwareValidationSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Unsupported hardware validation schema_version {} (expected {})",
                        rep.schema_version, kHardwareValidationSchemaVersion)));
    }
    if (!is_valid_backend_name(rep.requested_backend)) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid requested_backend: " + rep.requested_backend));
    }

    const auto* devs_val = root.find("devices");
    if (!devs_val || !devs_val->is_array()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or non-array 'devices'"));
    }
    rep.devices.reserve(devs_val->array_val.size());
    for (const scene::JsonValue& dj : devs_val->array_val) {
        if (!dj.is_object()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Device entry must be an object"));
        }
        HardwareDeviceValidationResult d{};
        if (!read_req_string(dj, "device_id", d.device_id, err) ||
            !read_req_string(dj, "backend", d.backend, err) ||
            !read_req_i32(dj, "gpu_index", d.gpu_index, err) ||
            !read_req_string(dj, "device_name", d.device_name, err) ||
            !read_req_u32(dj, "vendor_id", d.vendor_id, err) ||
            !read_req_string(dj, "vendor_name", d.vendor_name, err) ||
            !read_req_string(dj, "driver_name", d.driver_name, err) ||
            !read_req_string(dj, "driver_info", d.driver_info, err) ||
            !read_req_string(dj, "api_version", d.api_version, err) ||
            !read_req_u64(dj, "dedicated_vram_bytes", d.dedicated_vram_bytes, err) ||
            !read_req_bool(dj, "hardware_accelerated", d.hardware_accelerated, err) ||
            !read_req_bool(dj, "vk_validation_enabled", d.vk_validation_enabled, err) ||
            !read_req_bool(dj, "vk_sync_validation_enabled", d.vk_sync_validation_enabled, err) ||
            !read_req_u64(dj, "total_vk_validation_errors", d.total_vk_validation_errors, err) ||
            !read_req_u64(dj, "total_vk_sync_errors", d.total_vk_sync_errors, err) ||
            !read_req_u64(dj, "total_vk_validation_warnings", d.total_vk_validation_warnings, err) ||
            !read_req_u64(dj, "leaked_bytes_after_teardown", d.leaked_bytes_after_teardown, err) ||
            !read_req_u32(dj, "passed_features", d.passed_features, err) ||
            !read_req_u32(dj, "failed_features", d.failed_features, err) ||
            !read_req_bool(dj, "passed", d.passed, err) ||
            !read_req_string_array(dj, "active_hardware_features", d.active_hardware_features, err) ||
            !read_req_string_array(dj, "fallback_hardware_features", d.fallback_hardware_features, err) ||
            !read_req_string_array(dj, "failure_reasons", d.failure_reasons, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if (d.backend != "vulkan" && d.backend != "opengl" && d.backend != "software") {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid device backend: " + d.backend));
        }
        const auto* vp_val = dj.find("validation_probe");
        if (!vp_val || !parse_validation_probe(*vp_val, d.validation_probe, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if (const auto* ue = dj.find("upscaler_evidence"); ue && !parse_upscaler_evidence(*ue, d.upscaler_evidence, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        const auto* feats_val = dj.find("features");
        if (!feats_val || !feats_val->is_array()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or non-array device 'features'"));
        }
        d.features.reserve(feats_val->array_val.size());
        for (const scene::JsonValue& fj : feats_val->array_val) {
            if (!fj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Feature entry must be an object"));
            }
            FeatureValidationResult f{};
            if (!read_req_string(fj, "feature_id", f.feature_id, err) ||
                !read_req_string(fj, "display_name", f.display_name, err) ||
                !read_req_bool(fj, "executed", f.executed, err) ||
                !read_req_bool(fj, "passed", f.passed, err) ||
                !read_req_bool(fj, "hardware_path_active", f.hardware_path_active, err) ||
                !read_req_bool(fj, "fallback_path_active", f.fallback_path_active, err) ||
                !read_req_string(fj, "active_path", f.active_path, err) ||
                !read_req_string(fj, "detail", f.detail, err) ||
                !read_req_u32(fj, "frames_rendered", f.frames_rendered, err) ||
                !read_req_double(fj, "render_ms", f.render_ms, err) ||
                !read_req_u64(fj, "vk_validation_errors", f.vk_validation_errors, err) ||
                !read_req_u64(fj, "vk_sync_errors", f.vk_sync_errors, err) ||
                !read_req_u64(fj, "vk_validation_warnings", f.vk_validation_warnings, err) ||
                !read_req_u64(fj, "leaked_bytes_after_pass", f.leaked_bytes_after_pass, err) ||
                !read_req_string(fj, "capture_path", f.capture_path, err) ||
                !read_req_string_array(fj, "failure_reasons", f.failure_reasons, err)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, err));
            }
            if (!is_valid_hardware_validation_feature(f.feature_id)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Unknown feature_id in report: " + f.feature_id));
            }
            const auto* px_val = fj.find("pixels");
            if (!px_val || !parse_pixel_stats(*px_val, f.pixels, err)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, err));
            }
            d.features.push_back(std::move(f));
        }
        uint32_t actual_dev_feat_passed = 0u;
        uint32_t actual_dev_feat_failed = 0u;
        for (const auto& f_chk : d.features) {
            if (f_chk.passed) ++actual_dev_feat_passed;
            else ++actual_dev_feat_failed;
        }
        if (d.passed_features + d.failed_features != static_cast<uint32_t>(d.features.size()) ||
            d.passed_features != actual_dev_feat_passed ||
            d.failed_features != actual_dev_feat_failed) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Device passed_features / failed_features do not match features"));
        }
        rep.devices.push_back(std::move(d));
    }

    uint32_t sum_dev_passed = 0u;
    uint32_t sum_dev_failed = 0u;
    uint32_t sum_feat_total = 0u;
    uint32_t sum_feat_passed = 0u;
    uint32_t sum_feat_failed = 0u;
    for (const auto& d_chk : rep.devices) {
        if (d_chk.passed) ++sum_dev_passed;
        else ++sum_dev_failed;
        sum_feat_total += static_cast<uint32_t>(d_chk.features.size());
        sum_feat_passed += d_chk.passed_features;
        sum_feat_failed += d_chk.failed_features;
    }
    if (rep.total_devices != static_cast<uint32_t>(rep.devices.size()) ||
        rep.passed_devices + rep.failed_devices != rep.total_devices ||
        rep.passed_devices != sum_dev_passed ||
        rep.failed_devices != sum_dev_failed) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Report device summary counts are inconsistent"));
    }
    if (rep.passed_feature_runs + rep.failed_feature_runs != rep.total_feature_runs ||
        rep.total_feature_runs != sum_feat_total ||
        rep.passed_feature_runs != sum_feat_passed ||
        rep.failed_feature_runs != sum_feat_failed) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "Report feature summary counts do not match device totals"));
    }

    const auto* parity_val = root.find("cross_gpu_parity");
    if (!parity_val || !parity_val->is_array()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or non-array 'cross_gpu_parity'"));
    }
    rep.cross_gpu_parity.reserve(parity_val->array_val.size());
    for (const scene::JsonValue& pj : parity_val->array_val) {
        if (!pj.is_object()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Cross-GPU parity entry must be an object"));
        }
        CrossGpuParityResult p{};
        if (!read_req_string(pj, "device_a_id", p.device_a_id, err) ||
            !read_req_string(pj, "device_a_name", p.device_a_name, err) ||
            !read_req_string(pj, "device_b_id", p.device_b_id, err) ||
            !read_req_string(pj, "device_b_name", p.device_b_name, err) ||
            !read_req_double(pj, "avg_psnr_db", p.avg_psnr_db, err) ||
            !read_req_double(pj, "min_psnr_db", p.min_psnr_db, err) ||
            !read_req_double(pj, "avg_ssim", p.avg_ssim, err) ||
            !read_req_double(pj, "min_ssim", p.min_ssim, err) ||
            !read_req_u32(pj, "passed_features", p.passed_features, err) ||
            !read_req_u32(pj, "failed_features", p.failed_features, err) ||
            !read_req_bool(pj, "passed", p.passed, err) ||
            !read_req_string_array(pj, "failure_reasons", p.failure_reasons, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        const auto* pf_arr = pj.find("features");
        if (!pf_arr || !pf_arr->is_array()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Missing or non-array parity 'features'"));
        }
        p.features.reserve(pf_arr->array_val.size());
        for (const scene::JsonValue& pfj : pf_arr->array_val) {
            if (!pfj.is_object()) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Parity feature entry must be an object"));
            }
            CrossGpuParityFeatureResult pf{};
            if (!read_req_string(pfj, "feature_id", pf.feature_id, err) ||
                !read_req_double(pfj, "min_psnr_db", pf.min_psnr_db, err) ||
                !read_req_double(pfj, "min_ssim", pf.min_ssim, err) ||
                !read_req_bool(pfj, "is_capability_divergent", pf.is_capability_divergent, err) ||
                !read_req_bool(pfj, "passed", pf.passed, err) ||
                !read_req_string(pfj, "diff_path", pf.diff_path, err) ||
                !read_req_string(pfj, "note", pf.note, err) ||
                !read_req_string(pfj, "failure_reason", pf.failure_reason, err)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, err));
            }
            if (!is_valid_hardware_validation_feature(pf.feature_id)) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                                                  "Unknown feature_id in cross_gpu_parity: " + pf.feature_id));
            }
            const auto* m_val = pfj.find("metrics");
            if (!m_val || !parse_parity_metrics(*m_val, pf.metrics, err)) {
                return std::unexpected(make_error(ErrorCode::ValidationError, err));
            }
            p.features.push_back(std::move(pf));
        }
        uint32_t actual_pf_passed = 0u;
        uint32_t actual_pf_failed = 0u;
        for (const auto& pf_chk : p.features) {
            if (pf_chk.passed) ++actual_pf_passed;
            else ++actual_pf_failed;
        }
        if (p.passed_features + p.failed_features != static_cast<uint32_t>(p.features.size()) ||
            p.passed_features != actual_pf_passed ||
            p.failed_features != actual_pf_failed) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              "Parity passed_features / failed_features do not match features"));
        }
        rep.cross_gpu_parity.push_back(std::move(p));
    }

    return rep;
}

// ============================================================================
// Shared Deterministic Scene Builders & Helpers (hwval_detail)
// ============================================================================

namespace hwval_detail {

Quat look_at_quat(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    const float len = fwd.length();
    if (len <= 1e-6f) {
        return Quat::identity();
    }
    fwd = fwd * (1.0f / len);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    const Vec3 z = -fwd;

    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;
    const float tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

PbrTextureBundle register_procedural_pbr_textures(assets::AssetRegistry& assets) {
    constexpr uint32_t kDim = 64u;
    assets::TextureData albedo{};
    albedo.width = kDim;
    albedo.height = kDim;
    albedo.srgb = true;
    albedo.rgba8.resize(static_cast<size_t>(kDim) * kDim * 4u);

    assets::TextureData normal{};
    normal.width = kDim;
    normal.height = kDim;
    normal.srgb = false;
    normal.rgba8.resize(static_cast<size_t>(kDim) * kDim * 4u);

    assets::TextureData orm{};
    orm.width = kDim;
    orm.height = kDim;
    orm.srgb = false;
    orm.rgba8.resize(static_cast<size_t>(kDim) * kDim * 4u);

    assets::TextureData emissive{};
    emissive.width = kDim;
    emissive.height = kDim;
    emissive.srgb = true;
    emissive.rgba8.resize(static_cast<size_t>(kDim) * kDim * 4u);

    for (uint32_t y = 0u; y < kDim; ++y) {
        for (uint32_t x = 0u; x < kDim; ++x) {
            const size_t o = (static_cast<size_t>(y) * kDim + x) * 4u;
            const bool tile = (((x / 8u) + (y / 8u)) & 1u) != 0u;
            const bool seam = (x % 8u == 0u) || (y % 8u == 0u);
            albedo.rgba8[o + 0u] = seam ? 60u : (tile ? 210u : 120u);
            albedo.rgba8[o + 1u] = seam ? 65u : (tile ? 175u : 155u);
            albedo.rgba8[o + 2u] = seam ? 72u : (tile ? 115u : 210u);
            albedo.rgba8[o + 3u] = 255u;

            // Beveled tangent-space normal map
            const float fx = (static_cast<float>(x % 8u) - 3.5f) / 4.0f;
            const float fy = (static_cast<float>(y % 8u) - 3.5f) / 4.0f;
            Vec3 nrm = normalize(Vec3(fx * 0.45f, fy * 0.45f, 1.0f));
            normal.rgba8[o + 0u] = static_cast<uint8_t>(std::clamp(std::lround((nrm.x * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normal.rgba8[o + 1u] = static_cast<uint8_t>(std::clamp(std::lround((nrm.y * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normal.rgba8[o + 2u] = static_cast<uint8_t>(std::clamp(std::lround((nrm.z * 0.5f + 0.5f) * 255.0f), 0L, 255L));
            normal.rgba8[o + 3u] = 255u;

            // ORM: R=AO, G=Roughness, B=Metallic
            orm.rgba8[o + 0u] = seam ? 140u : 245u;
            orm.rgba8[o + 1u] = tile ? 70u : 185u;
            orm.rgba8[o + 2u] = tile ? 210u : 35u;
            orm.rgba8[o + 3u] = 255u;

            // Emissive rune lines
            const bool glow = ((x % 16u) == 7u && (y % 16u) >= 3u && (y % 16u) <= 12u) ||
                              ((y % 16u) == 7u && (x % 16u) >= 3u && (x % 16u) <= 12u);
            emissive.rgba8[o + 0u] = glow ? 45u : 0u;
            emissive.rgba8[o + 1u] = glow ? 215u : 0u;
            emissive.rgba8[o + 2u] = glow ? 255u : 0u;
            emissive.rgba8[o + 3u] = 255u;
        }
    }

    PbrTextureBundle b{};
    b.albedo_id = assets.register_texture("hwval://pbr_albedo", std::move(albedo));
    b.normal_id = assets.register_texture("hwval://pbr_normal", std::move(normal));
    b.orm_id = assets.register_texture("hwval://pbr_orm", std::move(orm));
    b.emissive_id = assets.register_texture("hwval://pbr_emissive", std::move(emissive));
    return b;
}

void build_pbr_csm_scene(ecs::World& world, assets::AssetRegistry& assets) {
    const PbrTextureBundle tex = register_procedural_pbr_textures(assets);
    const uint64_t plane_id = assets.register_mesh("hwval://pbr_plane", assets::make_plane_mesh(28.0f, 8u));
    const uint64_t sphere_id = assets.register_mesh("hwval://pbr_sphere", assets::make_sphere_mesh(20u, 32u));
    const uint64_t cube_id = assets.register_mesh("hwval://pbr_cube", assets::make_cube_mesh());
    const uint64_t cyl_id = assets.register_mesh("hwval://pbr_cyl", assets::make_cylinder_mesh(0.55f, 2.8f, 24u));

    // Camera
    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 3.6f, 8.6f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 0.9f, -0.5f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 220.0f, true});
    }

    // Shadow-casting directional sun (3-cascade CSM)
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.48f, -0.82f, -0.32f};
        dl.color = {1.0f, 0.94f, 0.84f};
        dl.intensity = 3.4f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }

    // Point light
    {
        const ecs::Entity pl = world.create_entity();
        world.add_component(pl, ecs::TransformComponent{.position = {-2.8f, 2.6f, 2.4f}, .dirty = true});
        ecs::PointLightComponent plc{};
        plc.color = {0.25f, 0.72f, 1.0f};
        plc.intensity = 16.0f;
        plc.range = 16.0f;
        plc.cast_shadows = true;
        world.add_component(pl, plc);
    }

    // Spot light
    {
        const ecs::Entity sp = world.create_entity();
        world.add_component(sp, ecs::TransformComponent{.position = {3.2f, 4.4f, 2.2f}, .dirty = true});
        ecs::SpotLightComponent slc{};
        slc.direction = {-0.45f, -0.85f, -0.25f};
        slc.color = {1.0f, 0.65f, 0.25f};
        slc.intensity = 22.0f;
        slc.range = 18.0f;
        slc.inner_cone_deg = 18.0f;
        slc.outer_cone_deg = 38.0f;
        slc.cast_shadows = true;
        world.add_component(sp, slc);
    }

    // Ground plane with normal/ORM maps
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.72f, 0.74f, 0.78f, 1.0f};
        mat.roughness = 0.65f;
        mat.metallic = 0.12f;
        mat.albedo_tex_id = tex.albedo_id;
        mat.normal_tex_id = tex.normal_id;
        mat.orm_tex_id = tex.orm_id;
        world.add_component(g, mat);
    }

    // Textured metallic PBR sphere
    {
        const ecs::Entity s1 = world.create_entity();
        world.add_component(s1, ecs::TransformComponent{.position = {0.0f, 1.35f, 0.0f}, .scale = {1.25f, 1.25f, 1.25f}, .dirty = true});
        world.add_component(s1, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.95f, 0.85f, 0.65f, 1.0f};
        mat.metallic = 0.85f;
        mat.roughness = 0.22f;
        mat.albedo_tex_id = tex.albedo_id;
        mat.normal_tex_id = tex.normal_id;
        mat.orm_tex_id = tex.orm_id;
        mat.emissive_tex_id = tex.emissive_id;
        mat.emissive = 1.25f;
        world.add_component(s1, mat);
    }

    // Tall shadow-casting pillars at near/mid/far CSM cascade ranges
    const std::array<Float3, 3> pillar_pos = {
        Float3{-2.6f, 1.4f, 1.2f},
        Float3{ 2.5f, 1.4f, -1.8f},
        Float3{-1.2f, 1.4f, -6.5f}
    };
    const std::array<Float4, 3> pillar_col = {
        Float4{0.85f, 0.34f, 0.24f, 1.0f},
        Float4{0.26f, 0.72f, 0.45f, 1.0f},
        Float4{0.35f, 0.52f, 0.88f, 1.0f}
    };
    for (size_t i = 0u; i < pillar_pos.size(); ++i) {
        const ecs::Entity p = world.create_entity();
        world.add_component(p, ecs::TransformComponent{.position = pillar_pos[i], .dirty = true});
        world.add_component(p, ecs::MeshRendererComponent{.mesh_asset_id = cyl_id, .visible = true, .cast_shadows = true});
        ecs::MaterialComponent mat{};
        mat.base_color = pillar_col[i];
        mat.metallic = 0.25f + 0.2f * static_cast<float>(i);
        mat.roughness = 0.38f;
        mat.normal_tex_id = tex.normal_id;
        world.add_component(p, mat);
    }

    // Emissive accent cube
    {
        const ecs::Entity cb = world.create_entity();
        world.add_component(cb, ecs::TransformComponent{.position = {2.4f, 0.85f, 1.5f}, .scale = {1.1f, 1.1f, 1.1f}, .dirty = true});
        world.add_component(cb, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.18f, 0.82f, 0.96f, 1.0f};
        mat.roughness = 0.28f;
        mat.metallic = 0.35f;
        mat.emissive_tex_id = tex.emissive_id;
        mat.emissive = 1.8f;
        world.add_component(cb, mat);
    }

    ecs::propagate_transforms(world);
}

SkinnedIkSceneSetup build_skinned_ik_scene(ecs::World& world, assets::AssetRegistry& assets) {
    SkinnedIkSceneSetup setup{};

    // Build a 4-joint articulated character chain (Pelvis -> Torso -> UpperArm -> Forearm -> Hand)
    animation::Skeleton& skel = setup.skinned_asset.skeleton;
    skel.name = "HwValArticulatedRig";
    const std::array<std::pair<const char*, Float3>, 5> joint_defs = {{
        {"Root",     Float3{0.0f, 0.0f, 0.0f}},
        {"Spine",    Float3{0.0f, 0.9f, 0.0f}},
        {"Shoulder", Float3{0.0f, 0.8f, 0.0f}},
        {"Elbow",    Float3{0.85f, 0.0f, 0.0f}},
        {"Hand",     Float3{0.85f, 0.0f, 0.0f}},
    }};

    std::vector<Mat4> bind_globals(joint_defs.size(), Mat4::identity());
    for (size_t i = 0u; i < joint_defs.size(); ++i) {
        animation::Joint j{};
        j.name = joint_defs[i].first;
        j.parent_index = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
        j.rest_pos = joint_defs[i].second;
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        const Mat4 local_m = Mat4::translate(Vec3(j.rest_pos));
        bind_globals[i] = (i == 0u) ? local_m : (bind_globals[i - 1u] * local_m);
        j.inverse_bind_matrix = bind_globals[i].inverse();
        skel.joints.push_back(std::move(j));
    }

    // Build a tall rigged column + arm mesh covering the 5 joints with smooth skin weights
    assets::MeshData rest_mesh{};
    const assets::MeshData torso_part = assets::make_capsule_mesh(0.36f, 0.72f, 16u, 6u);
    const assets::MeshData arm_part = assets::make_capsule_mesh(0.20f, 0.75f, 12u, 5u);

    auto append_rigged_part = [&](const assets::MeshData& part,
                                  const Mat4& xform,
                                  uint16_t j0,
                                  uint16_t j1,
                                  bool along_x) {
        const uint32_t base_v = static_cast<uint32_t>(rest_mesh.vertices.size());
        for (const assets::PackedVertex& pv : part.vertices) {
            const Vec4 wp = xform * Vec4(pv.pos[0], pv.pos[1], pv.pos[2], 1.0f);
            assets::PackedVertex out_v = pv;
            out_v.pos[0] = wp.x;
            out_v.pos[1] = wp.y;
            out_v.pos[2] = wp.z;
            rest_mesh.vertices.push_back(out_v);

            animation::SkinnedVertex sv{};
            sv.base = out_v;
            const float blend_t = along_x
                ? std::clamp(wp.x / 1.70f, 0.0f, 1.0f)
                : std::clamp(wp.y / 1.70f, 0.0f, 1.0f);
            sv.joints[0] = j0;
            sv.joints[1] = j1;
            sv.weights[0] = 1.0f - blend_t;
            sv.weights[1] = blend_t;
            sv.weights[2] = 0.0f;
            sv.weights[3] = 0.0f;
            setup.skinned_asset.skinned_vertices.push_back(sv);
        }
        for (uint32_t idx : part.indices) {
            rest_mesh.indices.push_back(base_v + idx);
        }
    };

    append_rigged_part(torso_part, Mat4::translate(Vec3(0.0f, 0.95f, 0.0f)), 0u, 2u, false);
    const Mat4 arm_rot = Mat4::translate(Vec3(0.85f, 1.70f, 0.0f)) *
                         Mat4::rotate(Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), -1.5707963f));
    append_rigged_part(arm_part, arm_rot, 2u, 4u, true);
    assets::compute_mesh_bounds(rest_mesh);
    setup.skinned_asset.rest_mesh = rest_mesh;

    // Looping sway animation clip on Spine & Shoulder
    animation::AnimationClip clip{};
    clip.name = "HwValSway";
    clip.duration_sec = 1.2f;
    {
        animation::JointTrack tr{};
        tr.joint_index = 1u;
        tr.rotations = {
            {0.0f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), -0.22f), {}, {}},
            {0.6f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f),  0.22f), {}, {}},
            {1.2f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), -0.22f), {}, {}}
        };
        clip.tracks.push_back(std::move(tr));
    }
    clip.sort_and_finalize();
    setup.skinned_asset.clips.push_back(std::move(clip));

    // Procedural Two-Bone IK target on Shoulder(2) -> Elbow(3) -> Hand(4)
    setup.ik_params.root_joint = 2u;
    setup.ik_params.mid_joint = 3u;
    setup.ik_params.end_joint = 4u;
    setup.ik_params.target_pos = Vec3(1.15f, 2.25f, 0.45f);
    setup.ik_params.pole_target = Vec3(0.6f, 2.4f, -1.0f);
    setup.ik_params.use_pole_target = true;
    setup.ik_params.weight = 1.0f;

    // Camera & lighting
    const uint64_t plane_id = assets.register_mesh("hwval://ik_plane", assets::make_plane_mesh(18.0f, 6u));
    const uint64_t target_sphere_id = assets.register_mesh("hwval://ik_target", assets::make_sphere_mesh(12u, 20u));
    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.5f, 2.3f, 5.4f};
        tf.rotation = look_at_quat(tf.position, {0.4f, 1.35f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{50.0f, 0.1f, 160.0f, true});
    }
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.35f, -0.88f, -0.32f};
        dl.color = {1.0f, 0.96f, 0.90f};
        dl.intensity = 3.2f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        world.add_component(g, ecs::MaterialComponent{.base_color = {0.36f, 0.40f, 0.46f, 1.0f}, .metallic = 0.05f, .roughness = 0.72f});
    }
    // Visual marker at IK target
    {
        const ecs::Entity tgt = world.create_entity();
        world.add_component(tgt, ecs::TransformComponent{.position = {1.15f, 2.25f, 0.45f}, .scale = {0.22f, 0.22f, 0.22f}, .dirty = true});
        world.add_component(tgt, ecs::MeshRendererComponent{.mesh_asset_id = target_sphere_id, .visible = true, .cast_shadows = false});
        world.add_component(tgt, ecs::MaterialComponent{.base_color = {0.20f, 0.95f, 0.55f, 1.0f}, .roughness = 0.25f, .emissive = 2.0f});
    }

    // Rigged character entity (MeshRenderer + SkinnedMesh will be wired once registered with AnimationSystem)
    setup.character_entity = world.create_entity();
    world.add_component(setup.character_entity, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
    world.add_component(setup.character_entity, ecs::MaterialComponent{
        .base_color = {0.82f, 0.48f, 0.24f, 1.0f},
        .metallic = 0.28f,
        .roughness = 0.36f
    });

    ecs::propagate_transforms(world);
    return setup;
}

void build_ddgi_atmosphere_scene(ecs::World& world, assets::AssetRegistry& assets) {
    const uint64_t plane_id = assets.register_mesh("hwval://ddgi_plane", assets::make_plane_mesh(36.0f, 8u));
    const uint64_t cube_id = assets.register_mesh("hwval://ddgi_cube", assets::make_cube_mesh());
    const uint64_t sphere_id = assets.register_mesh("hwval://ddgi_sphere", assets::make_sphere_mesh(20u, 32u));

    // Camera pitched slightly upward to showcase both sunlit DDGI bounce courtyard AND sky/clouds
    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 2.2f, 8.8f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 2.8f, -4.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{58.0f, 0.1f, 350.0f, true});
    }
    // Golden-hour sun
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.62f, -0.34f, -0.71f};
        dl.color = {1.0f, 0.86f, 0.68f};
        dl.intensity = 3.8f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    // Courtyard ground
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        world.add_component(g, ecs::MaterialComponent{.base_color = {0.58f, 0.56f, 0.52f, 1.0f}, .metallic = 0.02f, .roughness = 0.78f});
    }
    // Colored bounce walls for DDGI diffuse color bleeding
    {
        const ecs::Entity wl = world.create_entity();
        world.add_component(wl, ecs::TransformComponent{.position = {-3.6f, 1.6f, 0.0f}, .scale = {0.5f, 3.2f, 5.2f}, .dirty = true});
        world.add_component(wl, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        world.add_component(wl, ecs::MaterialComponent{.base_color = {0.88f, 0.22f, 0.16f, 1.0f}, .roughness = 0.75f});
    }
    {
        const ecs::Entity wr = world.create_entity();
        world.add_component(wr, ecs::TransformComponent{.position = {3.6f, 1.6f, 0.0f}, .scale = {0.5f, 3.2f, 5.2f}, .dirty = true});
        world.add_component(wr, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        world.add_component(wr, ecs::MaterialComponent{.base_color = {0.16f, 0.52f, 0.90f, 1.0f}, .roughness = 0.75f});
    }
    // White diffuse hero sphere catching multi-bounce GI
    {
        const ecs::Entity sp = world.create_entity();
        world.add_component(sp, ecs::TransformComponent{.position = {0.0f, 1.45f, 0.4f}, .scale = {1.3f, 1.3f, 1.3f}, .dirty = true});
        world.add_component(sp, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        world.add_component(sp, ecs::MaterialComponent{.base_color = {0.86f, 0.86f, 0.88f, 1.0f}, .metallic = 0.05f, .roughness = 0.65f});
    }

    ecs::propagate_transforms(world);
}

void build_vgeo_vt_scene(ecs::World& world,
                         assets::AssetRegistry& assets,
                         uint64_t& out_vt_asset_id) {
    out_vt_asset_id = kValidationVtAssetId;
    const uint64_t plane_id = assets.register_mesh("hwval://vgeo_plane", assets::make_plane_mesh(24.0f, 8u));
    // Sculpted high-tessellation monolith (>2,000 tris -> triggers VGeo cluster DAG on Vulkan)
    const uint64_t monolith_id = assets.register_mesh(
        "hwval://vgeo_monolith",
        assets::make_sculpted_monolith_mesh(32u, 32u, 0.85f, 3.4f));
    const uint64_t sphere_id = assets.register_mesh(
        "hwval://vgeo_sphere",
        assets::make_sphere_mesh(24u, 36u));

    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 3.1f, 7.6f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 1.4f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 200.0f, true});
    }
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.42f, -0.88f, -0.30f};
        dl.color = {1.0f, 0.96f, 0.88f};
        dl.intensity = 3.3f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    // Ground plane bound to 8K Virtual Texture asset ID
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.52f, 0.54f, 0.58f, 1.0f};
        mat.roughness = 0.62f;
        mat.metallic = 0.08f;
        mat.virtual_tex_id = out_vt_asset_id;
        world.add_component(g, mat);
    }
    // Central VGeo sculpted monolith
    {
        const ecs::Entity m = world.create_entity();
        world.add_component(m, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(m, ecs::MeshRendererComponent{.mesh_asset_id = monolith_id, .visible = true, .cast_shadows = true});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.78f, 0.66f, 0.44f, 1.0f};
        mat.metallic = 0.45f;
        mat.roughness = 0.34f;
        mat.virtual_tex_id = out_vt_asset_id;
        world.add_component(m, mat);
    }
    // Flanking VGeo spheres
    {
        const ecs::Entity s_left = world.create_entity();
        world.add_component(s_left, ecs::TransformComponent{.position = {-2.5f, 1.15f, 0.8f}, .scale = {1.05f, 1.05f, 1.05f}, .dirty = true});
        world.add_component(s_left, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        world.add_component(s_left, ecs::MaterialComponent{.base_color = {0.28f, 0.68f, 0.88f, 1.0f}, .metallic = 0.55f, .roughness = 0.28f});

        const ecs::Entity s_right = world.create_entity();
        world.add_component(s_right, ecs::TransformComponent{.position = {2.5f, 1.15f, -0.6f}, .scale = {1.05f, 1.05f, 1.05f}, .dirty = true});
        world.add_component(s_right, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        world.add_component(s_right, ecs::MaterialComponent{.base_color = {0.86f, 0.36f, 0.28f, 1.0f}, .metallic = 0.35f, .roughness = 0.32f});
    }

    ecs::propagate_transforms(world);
}

void build_ray_tracing_scene(ecs::World& world, assets::AssetRegistry& assets) {
    const uint64_t plane_id = assets.register_mesh("hwval://rt_plane", assets::make_plane_mesh(24.0f, 8u));
    const uint64_t sphere_id = assets.register_mesh("hwval://rt_sphere", assets::make_sphere_mesh(24u, 36u));
    const uint64_t cube_id = assets.register_mesh("hwval://rt_cube", assets::make_cube_mesh());

    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 2.7f, 6.8f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 1.1f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 180.0f, true});
    }
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.45f, -0.82f, -0.35f};
        dl.color = {1.0f, 0.95f, 0.88f};
        dl.intensity = 3.2f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    // Glossy floor
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        world.add_component(g, ecs::MaterialComponent{.base_color = {0.26f, 0.30f, 0.36f, 1.0f}, .metallic = 0.65f, .roughness = 0.18f});
    }
    // Mirror chrome hero sphere
    {
        const ecs::Entity sp = world.create_entity();
        world.add_component(sp, ecs::TransformComponent{.position = {0.0f, 1.35f, 0.0f}, .scale = {1.3f, 1.3f, 1.3f}, .dirty = true});
        world.add_component(sp, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        world.add_component(sp, ecs::MaterialComponent{.base_color = {0.94f, 0.82f, 0.50f, 1.0f}, .metallic = 0.95f, .roughness = 0.08f});
    }
    // Emissive color pillars for RT reflections & GI bounce
    {
        const ecs::Entity c1 = world.create_entity();
        world.add_component(c1, ecs::TransformComponent{.position = {-2.4f, 1.2f, 0.6f}, .scale = {0.75f, 2.4f, 0.75f}, .dirty = true});
        world.add_component(c1, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        world.add_component(c1, ecs::MaterialComponent{.base_color = {0.14f, 0.84f, 1.0f, 1.0f}, .roughness = 0.25f, .emissive = 1.9f});

        const ecs::Entity c2 = world.create_entity();
        world.add_component(c2, ecs::TransformComponent{.position = {2.4f, 1.2f, -0.5f}, .scale = {0.75f, 2.4f, 0.75f}, .dirty = true});
        world.add_component(c2, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        world.add_component(c2, ecs::MaterialComponent{.base_color = {1.0f, 0.42f, 0.16f, 1.0f}, .roughness = 0.25f, .emissive = 1.9f});
    }

    ecs::propagate_transforms(world);
}

ClothHairPostFxSceneHandles build_cloth_hair_postfx_scene(ecs::World& world,
                                                          assets::AssetRegistry& assets,
                                                          bool enable_gpu_cloth_hair) {
    ClothHairPostFxSceneHandles handles{};
    const uint64_t plane_id = assets.register_mesh("hwval://ch_plane", assets::make_plane_mesh(24.0f, 8u));
    const uint64_t sphere_id = assets.register_mesh("hwval://ch_sphere", assets::make_sphere_mesh(20u, 32u));
    const uint64_t cube_id = assets.register_mesh("hwval://ch_cube", assets::make_cube_mesh());

    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 2.4f, 6.4f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 1.45f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 180.0f, true});
    }
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.38f, -0.86f, -0.34f};
        dl.color = {1.0f, 0.94f, 0.86f};
        dl.intensity = 3.2f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        world.add_component(g, ecs::MaterialComponent{.base_color = {0.34f, 0.37f, 0.42f, 1.0f}, .metallic = 0.08f, .roughness = 0.68f});
    }

    // Cloth banner entity
    {
        handles.cloth_entity = world.create_entity();
        const Mat4 cloth_wm = Mat4::translate(Vec3(-1.45f, 2.75f, 0.0f));
        world.add_component(handles.cloth_entity, ecs::TransformComponent{.position = {-1.45f, 2.75f, 0.0f}, .dirty = true});
        ecs::ClothComponent ccomp{};
        ccomp.cols = 8u;
        ccomp.rows = 10u;
        ccomp.width = 1.25f;
        ccomp.height = 1.65f;
        ccomp.bottom_width = 1.25f;
        ccomp.pin_mode = 0u;
        ccomp.wind_velocity = {2.8f, 0.2f, 0.65f};
        ccomp.wind_turbulence = 0.55f;
        ccomp.collide_with_physics_world = false;
        ccomp.collide_with_ground = true;
        ccomp.ground_y = 0.0f;
        ccomp.use_gpu_compute = enable_gpu_cloth_hair;
        physics::ClothSim& sim = physics::ensure_cloth_sim(ccomp, cloth_wm);
        const assets::MeshData cloth_mesh = sim.build_render_mesh_data(cloth_wm.inverse());
        const uint64_t cloth_mesh_id = assets.register_mesh("hwval://cloth_banner", cloth_mesh);
        world.add_component(handles.cloth_entity, ccomp);
        world.add_component(handles.cloth_entity, ecs::MeshRendererComponent{
            .mesh_asset_id = cloth_mesh_id,
            .bounds_min = cloth_mesh.aabb_min,
            .bounds_max = cloth_mesh.aabb_max,
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(handles.cloth_entity, ecs::MaterialComponent{
            .base_color = {0.88f, 0.16f, 0.20f, 1.0f},
            .metallic = 0.0f,
            .roughness = 0.68f,
            .sheen = 0.75f
        });
    }

    // Hair strand entity
    {
        handles.hair_entity = world.create_entity();
        const Mat4 hair_wm = Mat4::translate(Vec3(1.15f, 1.85f, 0.0f));
        world.add_component(handles.hair_entity, ecs::TransformComponent{.position = {1.15f, 1.85f, 0.0f}, .dirty = true});
        ecs::HairComponent hcomp{};
        hcomp.guide_strand_count = 32u;
        hcomp.points_per_strand = 8u;
        hcomp.child_strands_per_guide = 4u;
        hcomp.spline_subdivisions = 2u;
        hcomp.strand_length = 0.72f;
        hcomp.root_width = 0.030f;
        hcomp.tip_width = 0.008f;
        hcomp.scalp_radius = 0.26f;
        hcomp.wind_velocity = {2.2f, 0.10f, 0.45f};
        hcomp.wind_turbulence = 0.55f;
        hcomp.root_color = {0.24f, 0.09f, 0.04f};
        hcomp.tip_color = {0.86f, 0.48f, 0.14f};
        hcomp.use_gpu_compute = enable_gpu_cloth_hair;
        (void)physics::ensure_hair_sim(hcomp, hair_wm);
        world.add_component(handles.hair_entity, hcomp);
    }

    // Emissive particle fountain + Bloom beacon
    {
        handles.emitter_entity = world.create_entity();
        world.add_component(handles.emitter_entity, ecs::TransformComponent{.position = {0.0f, 0.7f, 0.4f}, .dirty = true});
        ecs::ParticleEmitterComponent pe{};
        pe.seed = 2026u;
        pe.max_particles = 128u;
        pe.spawn_rate = 60.0f;
        pe.burst_count = 48u;
        pe.lifetime_min = 0.8f;
        pe.lifetime_max = 1.6f;
        pe.shape = 2u; // Cone
        pe.shape_radius = 0.25f;
        pe.emit_direction = {0.0f, 1.0f, 0.0f};
        pe.speed_min = 1.2f;
        pe.speed_max = 2.8f;
        world.add_component(handles.emitter_entity, pe);
    }

    // Foreground focal sphere + background emissive cubes for Bokeh DOF + Bloom + SSAO
    {
        const ecs::Entity fg = world.create_entity();
        world.add_component(fg, ecs::TransformComponent{.position = {0.0f, 1.0f, 1.8f}, .scale = {0.75f, 0.75f, 0.75f}, .dirty = true});
        world.add_component(fg, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        world.add_component(fg, ecs::MaterialComponent{.base_color = {0.92f, 0.78f, 0.36f, 1.0f}, .metallic = 0.75f, .roughness = 0.22f});

        const ecs::Entity bg = world.create_entity();
        world.add_component(bg, ecs::TransformComponent{.position = {0.1f, 1.5f, -4.5f}, .scale = {1.2f, 2.2f, 1.2f}, .dirty = true});
        world.add_component(bg, ecs::MeshRendererComponent{.mesh_asset_id = cube_id, .visible = true, .cast_shadows = true});
        world.add_component(bg, ecs::MaterialComponent{.base_color = {0.25f, 0.85f, 1.0f, 1.0f}, .roughness = 0.25f, .emissive = 2.4f});
    }

    ecs::propagate_transforms(world);
    return handles;
}

scene::MaterialGraph build_validation_stmat_v2_graph() {
    scene::MaterialGraph g{};
    g.version = scene::kCurrentMaterialGraphVersion;
    g.name = "HwValProceduralV2";
    g.alpha_mode = 0u;
    g.alpha_cutoff = 0.5f;

    scene::MaterialNode n1{}; n1.id = 1u; n1.kind = scene::MaterialNodeKind::Time; n1.name = "Time";
    scene::MaterialNode n2{}; n2.id = 2u; n2.kind = scene::MaterialNodeKind::UvPanner; n2.name = "UvPan";
    n2.vec2_val = {0.12f, 0.08f}; n2.vec2_val2 = {2.0f, 2.0f};
    scene::MaterialNode n3{}; n3.id = 3u; n3.kind = scene::MaterialNodeKind::FbmNoise; n3.name = "Fbm";
    n3.float_val = 4.0f; n3.float_val2 = 2.0f; n3.float_val3 = 0.5f; n3.noise_octaves = 4u;
    scene::MaterialNode n4{}; n4.id = 4u; n4.kind = scene::MaterialNodeKind::VoronoiNoise; n4.name = "Voronoi";
    n4.float_val = 5.0f; n4.float_val2 = 0.85f;
    scene::MaterialNode n5{}; n5.id = 5u; n5.kind = scene::MaterialNodeKind::Smoothstep; n5.name = "Smooth";
    n5.float_val = 0.25f; n5.float_val2 = 0.78f;
    scene::MaterialNode n6{}; n6.id = 6u; n6.kind = scene::MaterialNodeKind::ColorParam; n6.name = "PrimaryTint";
    n6.param_name = "PrimaryTint"; n6.vec4_val = {0.14f, 0.72f, 0.98f, 1.0f};
    scene::MaterialNode n7{}; n7.id = 7u; n7.kind = scene::MaterialNodeKind::ColorParam; n7.name = "AccentTint";
    n7.param_name = "AccentTint"; n7.vec4_val = {0.98f, 0.58f, 0.16f, 1.0f};
    scene::MaterialNode n8{}; n8.id = 8u; n8.kind = scene::MaterialNodeKind::Lerp; n8.name = "BaseMix";
    scene::MaterialNode n9{}; n9.id = 9u; n9.kind = scene::MaterialNodeKind::Fresnel; n9.name = "RimFresnel";
    n9.float_val = 2.2f; n9.float_val2 = 0.10f;
    scene::MaterialNode n10{}; n10.id = 10u; n10.kind = scene::MaterialNodeKind::ScalarParam; n10.name = "EmissiveGain";
    n10.param_name = "EmissiveGain"; n10.float_val = 0.95f;
    scene::MaterialNode n11{}; n11.id = 11u; n11.kind = scene::MaterialNodeKind::Math; n11.name = "EmissiveMul";
    n11.math_op = scene::MaterialMathOp::Mul;
    scene::MaterialNode n12{}; n12.id = 12u; n12.kind = scene::MaterialNodeKind::MasterPBR; n12.name = "Master";
    n12.master_metallic = 0.35f;
    n12.master_roughness = 0.24f;
    n12.master_clearcoat = 0.85f;
    n12.master_clearcoat_roughness = 0.08f;
    n12.master_sheen = 0.32f;
    n12.master_subsurface = 0.25f;

    g.nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12};
    g.links = {
        {1u, "time",  2u,  "time"},
        {2u, "uv",    3u,  "uv"},
        {2u, "uv",    4u,  "uv"},
        {3u, "value", 5u,  "x"},
        {6u, "rgb",   8u,  "a"},
        {7u, "rgb",   8u,  "b"},
        {5u, "out",   8u,  "t"},
        {8u, "out",   12u, "BaseColor"},
        {9u, "value", 11u, "a"},
        {10u,"value", 11u, "b"},
        {11u,"out",   12u, "Emissive"}
    };
    return g;
}

CustomMatSceneHandles build_custom_mat_ui_scene(ecs::World& world, assets::AssetRegistry& assets) {
    CustomMatSceneHandles handles{};
    const uint64_t plane_id = assets.register_mesh("hwval://stmat_plane", assets::make_plane_mesh(20.0f, 6u));
    const uint64_t sphere_id = assets.register_mesh("hwval://stmat_sphere", assets::make_sphere_mesh(24u, 36u));

    {
        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent tf{};
        tf.position = {0.0f, 2.2f, 5.8f};
        tf.rotation = look_at_quat(tf.position, {0.0f, 1.15f, 0.0f});
        tf.dirty = true;
        world.add_component(cam, tf);
        world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 160.0f, true});
    }
    {
        const ecs::Entity sun = world.create_entity();
        ecs::DirectionalLightComponent dl{};
        dl.direction = {-0.40f, -0.86f, -0.32f};
        dl.color = {1.0f, 0.96f, 0.90f};
        dl.intensity = 3.2f;
        dl.cast_shadows = true;
        world.add_component(sun, dl);
    }
    {
        const ecs::Entity g = world.create_entity();
        world.add_component(g, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .dirty = true});
        world.add_component(g, ecs::MeshRendererComponent{.mesh_asset_id = plane_id, .visible = true, .cast_shadows = false});
        world.add_component(g, ecs::MaterialComponent{.base_color = {0.28f, 0.32f, 0.38f, 1.0f}, .metallic = 0.10f, .roughness = 0.65f});
    }
    {
        handles.hero_entity = world.create_entity();
        world.add_component(handles.hero_entity, ecs::TransformComponent{.position = {0.0f, 1.35f, 0.0f}, .scale = {1.35f, 1.35f, 1.35f}, .dirty = true});
        world.add_component(handles.hero_entity, ecs::MeshRendererComponent{.mesh_asset_id = sphere_id, .visible = true, .cast_shadows = true});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.25f, 0.72f, 0.96f, 1.0f};
        mat.metallic = 0.35f;
        mat.roughness = 0.24f;
        mat.clearcoat = 0.85f;
        mat.param_overrides = {
            {"PrimaryTint", Float4{0.14f, 0.76f, 0.98f, 1.0f}},
            {"EmissiveGain", Float4{0.85f, 0.0f, 0.0f, 0.0f}}
        };
        world.add_component(handles.hero_entity, mat);
    }

    ecs::propagate_transforms(world);
    return handles;
}

std::filesystem::path discover_project_root(const std::filesystem::path& explicit_root) {
    std::error_code ec;
    auto is_repo_root = [&](const std::filesystem::path& dir) -> bool {
        if (dir.empty()) return false;
        return std::filesystem::is_regular_file(
                   dir / "samples" / "aether_citadel" / "scenes" / "level1_courtyard.stscene", ec) &&
               !ec;
    };

    if (!explicit_root.empty() && is_repo_root(explicit_root)) {
        return std::filesystem::weakly_canonical(explicit_root, ec);
    }

    // Walk up from current working directory
    std::filesystem::path cur = std::filesystem::current_path(ec);
    for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
        if (is_repo_root(cur)) {
            return std::filesystem::weakly_canonical(cur, ec);
        }
        if (cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }

    // Walk up from executable path
    std::filesystem::path exe_dir = core::os_executable_path().parent_path();
    for (int depth = 0; depth < 6 && !exe_dir.empty(); ++depth) {
        if (is_repo_root(exe_dir)) {
            return std::filesystem::weakly_canonical(exe_dir, ec);
        }
        if (exe_dir == exe_dir.parent_path()) break;
        exe_dir = exe_dir.parent_path();
    }

    return explicit_root.empty() ? std::filesystem::current_path(ec) : explicit_root;
}

std::filesystem::path resolve_demo_scene_path(const std::filesystem::path& project_root,
                                              std::string_view relative_scene_path) {
    std::error_code ec;
    const std::filesystem::path candidate = project_root / relative_scene_path;
    if (std::filesystem::is_regular_file(candidate, ec) && !ec) {
        return candidate;
    }
    return {};
}

std::vector<std::filesystem::path> discover_demo_plugins(
    const std::filesystem::path& project_root,
    std::string_view game_name,
    std::span<const std::filesystem::path> extra_plugins) {
    std::vector<std::filesystem::path> found;
    const std::string ext(core::os_shared_library_extension());
    std::error_code ec;

    auto add_if_match = [&](const std::filesystem::path& p, std::string_view stem_substr) {
        if (p.empty() || !std::filesystem::is_regular_file(p, ec) || ec) return;
        if (p.extension() != ext) return;
        if (!stem_substr.empty() && p.filename().string().find(stem_substr) == std::string::npos) return;
        const auto fname = p.filename();
        const bool dup = std::any_of(found.begin(), found.end(), [&](const std::filesystem::path& ex) {
            return ex == p || ex.filename() == fname;
        });
        if (!dup) {
            found.push_back(p);
        }
    };

    auto scan_dir = [&](const std::filesystem::path& dir, std::string_view stem_substr) {
        if (dir.empty() || !std::filesystem::is_directory(dir, ec) || ec) return;
        std::vector<std::filesystem::path> entries;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec)) {
                entries.push_back(entry.path());
            }
        }
        std::sort(entries.begin(), entries.end());
        for (const auto& e : entries) {
            add_if_match(e, stem_substr);
        }
    };

    // Match explicit user-supplied plugins first
    const std::string_view token = (game_name == "aether_citadel") ? "aether" : "solaris";
    for (const auto& ep : extra_plugins) {
        add_if_match(ep, token);
    }

    // Search relative to current executable build tree (e.g. build/src/cli/stratum or build/tests/render/test_*)
    std::filesystem::path probe = core::os_executable_path().parent_path();
    for (int up = 0; up < 5 && !probe.empty(); ++up) {
        scan_dir(probe / "samples" / game_name / "plugins", token);
        scan_dir(probe / "samples" / game_name, token);
        scan_dir(probe / "tests" / "render", token);
        scan_dir(probe, token);
        if (!found.empty() || probe == probe.parent_path()) {
            break;
        }
        probe = probe.parent_path();
    }

    // Fallback: search under project_root / build and samples/<game>/plugins
    if (found.empty() && !project_root.empty()) {
        scan_dir(project_root / "samples" / game_name / "plugins", token);
        scan_dir(project_root / "build" / "samples" / game_name / "plugins", token);
        scan_dir(project_root / "build" / "tests" / "render", token);
    }

    return found;
}

Result<std::vector<std::string>> resolve_requested_features(const std::vector<std::string>& feature_filter) {
    if (feature_filter.empty()) {
        const auto all = canonical_hardware_validation_features();
        std::vector<std::string> out;
        out.reserve(all.size());
        for (std::string_view f : all) {
            out.emplace_back(f);
        }
        return out;
    }

    std::vector<std::string> out;
    out.reserve(feature_filter.size());
    for (const std::string& raw : feature_filter) {
        if (!is_valid_hardware_validation_feature(raw)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                "Unknown hardware validation feature: '" + raw + "'"));
        }
        if (std::find(out.begin(), out.end(), raw) == out.end()) {
            out.push_back(raw);
        }
    }
    return out;
}

Result<std::filesystem::path> save_rgba8_capture_png(const std::filesystem::path& captures_dir,
                                                     std::string_view device_tag,
                                                     std::string_view feature_id,
                                                     std::span<const uint8_t> rgba8,
                                                     uint32_t width,
                                                     uint32_t height) {
    auto ppm = test::ppm_from_rgba8(rgba8, width, height);
    if (!ppm) {
        return std::unexpected(ppm.error());
    }
    std::error_code ec;
    std::filesystem::create_directories(captures_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating captures directory: " + ec.message()));
    }
    const std::filesystem::path out_path = captures_dir /
        (sanitize_filename_token(device_tag) + "_" + sanitize_filename_token(feature_id) + ".png");
    if (auto st = test::save_visual_image(out_path, *ppm); !st) {
        return std::unexpected(st.error());
    }
    return out_path;
}

Result<std::filesystem::path> save_cross_gpu_diff_png(const std::filesystem::path& captures_dir,
                                                      std::string_view pair_tag,
                                                      std::string_view feature_id,
                                                      std::span<const uint8_t> rgba8_a,
                                                      std::span<const uint8_t> rgba8_b,
                                                      uint32_t width,
                                                      uint32_t height) {
    auto ppm_a = test::ppm_from_rgba8(rgba8_a, width, height);
    if (!ppm_a) return std::unexpected(ppm_a.error());
    auto ppm_b = test::ppm_from_rgba8(rgba8_b, width, height);
    if (!ppm_b) return std::unexpected(ppm_b.error());
    auto side = test::generate_side_by_side_comparison(*ppm_a, *ppm_b, 4u);
    if (!side) return std::unexpected(side.error());
    std::error_code ec;
    std::filesystem::create_directories(captures_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed creating captures directory: " + ec.message()));
    }
    const std::filesystem::path out_path = captures_dir /
        ("parity_" + sanitize_filename_token(pair_tag) + "_" + sanitize_filename_token(feature_id) + ".png");
    if (auto st = test::save_visual_image(out_path, *side); !st) {
        return std::unexpected(st.error());
    }
    return out_path;
}

void finalize_report_summary(HardwareRenderValidationReport& report,
                             uint64_t baseline_live_bytes) noexcept {
    report.total_devices = static_cast<uint32_t>(report.devices.size());
    report.passed_devices = 0u;
    report.failed_devices = 0u;
    report.total_feature_runs = 0u;
    report.passed_feature_runs = 0u;
    report.failed_feature_runs = 0u;
    report.total_vk_validation_errors = 0ULL;
    report.total_vk_sync_errors = 0ULL;
    report.total_vk_validation_warnings = 0ULL;

    for (const HardwareDeviceValidationResult& dev : report.devices) {
        if (dev.passed) {
            ++report.passed_devices;
        } else {
            ++report.failed_devices;
        }
        report.total_feature_runs += static_cast<uint32_t>(dev.features.size());
        report.passed_feature_runs += dev.passed_features;
        report.failed_feature_runs += dev.failed_features;
        report.total_vk_validation_errors += dev.total_vk_validation_errors;
        report.total_vk_sync_errors += dev.total_vk_sync_errors;
        report.total_vk_validation_warnings += dev.total_vk_validation_warnings;
    }

    const uint64_t after_bytes = MemoryTracker::total_live_bytes();
    report.leaked_bytes_after_teardown = (after_bytes > baseline_live_bytes)
        ? (after_bytes - baseline_live_bytes)
        : 0ULL;

    if (report.leaked_bytes_after_teardown > 0ULL) {
        report.failure_reasons.push_back(std::format(
            "Memory leak detected after validation teardown ({} leaked bytes)",
            report.leaked_bytes_after_teardown));
    }

    bool parity_ok = true;
    for (const CrossGpuParityResult& p : report.cross_gpu_parity) {
        if (!p.passed) {
            parity_ok = false;
            report.failure_reasons.push_back(std::format(
                "Cross-GPU parity failed between {} and {} (min_psnr={:.2f} dB, min_ssim={:.4f})",
                p.device_a_id, p.device_b_id, p.min_psnr_db, p.min_ssim));
        }
    }

    report.passed = (report.total_devices > 0u) &&
                    (report.failed_devices == 0u) &&
                    (report.failed_feature_runs == 0u) &&
                    (report.total_vk_validation_errors == 0ULL) &&
                    (report.total_vk_sync_errors == 0ULL) &&
                    (report.leaked_bytes_after_teardown == 0ULL) &&
                    parity_ok &&
                    report.failure_reasons.empty();
}

} // namespace hwval_detail

// ============================================================================
// Pure-CPU Software RHI Validation Runner (Zero Vulkan/GL/SDL3 Dependencies)
// ============================================================================

Result<HardwareRenderValidationReport> run_software_hardware_validation(
    const HardwareRenderValidationConfig& config) {
    const uint64_t baseline_bytes = MemoryTracker::total_live_bytes();
    auto features_res = hwval_detail::resolve_requested_features(config.feature_filter);
    if (!features_res) {
        return std::unexpected(features_res.error());
    }
    const std::vector<std::string>& feature_ids = *features_res;

    const uint32_t w = std::clamp(config.width, 64u, 1920u);
    const uint32_t h = std::clamp(config.height, 64u, 1080u);
    const std::filesystem::path project_root = hwval_detail::discover_project_root(config.project_root);

    HardwareRenderValidationReport report{};
    report.schema_version = kHardwareValidationSchemaVersion;
    report.requested_backend = config.backend.empty() ? std::string("software") : config.backend;
    report.all_gpus_requested = config.all_gpus;
    report.sync_validation_requested = config.sync_validation || env_flag_on("STRATUM_VK_SYNC_VALIDATION");
    report.strict_mode = config.strict;
#if defined(STRATUM_NO_VULKAN)
    report.cpu_only_build = true;
#else
    report.cpu_only_build = false;
#endif
    report.width = w;
    report.height = h;

    HardwareDeviceValidationResult dev{};
    const rhi::RhiCapabilities sw_caps = rhi::SoftwareRhiBackend::static_capabilities();
    dev.device_id = "software";
    dev.backend = "software";
    dev.gpu_index = -1;
    dev.device_name = sw_caps.device_name;
    dev.vendor_id = 0u;
    dev.vendor_name = "Stratum CPU";
    dev.driver_name = "SoftwareRhiBackend";
    dev.driver_info = sw_caps.driver_info;
    dev.api_version = sw_caps.api_version;
    dev.dedicated_vram_bytes = 0ULL;
    dev.hardware_accelerated = false;
    dev.vk_validation_enabled = false;
    dev.vk_sync_validation_enabled = false;
    dev.validation_probe.best_practices_detail = "N/A on pure-CPU Software RHI backend";
    dev.validation_probe.gpu_assisted_detail = "N/A on pure-CPU Software RHI backend";

    const rhi::HardwareFeatureReport sw_hfr = rhi::make_non_vulkan_feature_report(
        "software", "Pure-CPU deterministic SoftwareRhiBackend");
    dev.active_hardware_features = sw_hfr.active_feature_names();
    dev.fallback_hardware_features = sw_hfr.fallback_feature_names();
    dev.upscaler_evidence = sw_hfr.upscaler_evidence;
    dev.upscaler_evidence.simulated_recovery = check_upscaler_recovery_logic();

    for (const std::string& fid : feature_ids) {
        const uint64_t pass_baseline = MemoryTracker::total_live_bytes();
        const auto t0 = std::chrono::steady_clock::now();

        FeatureValidationResult fr{};
        fr.feature_id = fid;
        fr.display_name = std::string(hardware_validation_feature_display_name(fid));
        fr.executed = true;
        fr.hardware_path_active = false;
        fr.fallback_path_active = true;
        fr.active_path = "software_rhi";

        std::vector<uint8_t> rgba8;
        uint32_t rw = 0u;
        uint32_t rh = 0u;

        {
            ecs::World world;
            assets::AssetRegistry assets_reg;
            assets::AssetDatabase asset_db;
            bool using_db = false;
            plugin::PluginManager pm;
            animation::AnimationSystemCpu anim_cpu;
            particles::ParticleSystemCpu particle_cpu;
            ui::UiContext ui_ctx;
            std::vector<rhi::RhiUiVertex> ui_verts;
            std::vector<uint32_t> ui_indices;
            std::vector<rhi::RhiUiDrawCmd> ui_cmds;
            rhi::RhiUiOverlayData ui_overlay_data{};
            bool has_ui_overlay = false;
            std::vector<rhi::RhiSkinnedVertex> skinned_rhi_verts;
            std::vector<uint32_t> skinned_rhi_indices;
            std::vector<Mat4> skinned_rhi_bones;
            rhi::RhiSkinnedMeshOverlay skinned_overlay{};
            bool has_skinned_overlay = false;
            std::vector<rhi::RhiParticleBillboard> particle_billboards;
            rhi::CinematicPostParams cine_post{};
            rhi::RhiDeviceConfig rcfg{};
            rcfg.preferred_backend = rhi::RhiBackendKind::Software;
            rcfg.headless = true;
            rcfg.width = w;
            rcfg.height = h;
            rcfg.shadow_map_size = 512u;
            rcfg.enable_pbr_maps = true;

            bool setup_ok = true;
            if (fid == kValFeaturePbrCsm) {
                hwval_detail::build_pbr_csm_scene(world, assets_reg);
                fr.detail = "Software PBR + TBN normal/ORM/emissive + directional shadow map";
            } else if (fid == kValFeatureSkinnedIk) {
                hwval_detail::SkinnedIkSceneSetup sk = hwval_detail::build_skinned_ik_scene(world, assets_reg);
                const uint64_t aid = anim_cpu.register_skinned_asset("hwval://rig", sk.skinned_asset, &assets_reg);
                const uint64_t rest_mesh_id = assets_reg.register_mesh("hwval://rig_mesh", sk.skinned_asset.rest_mesh);
                world.add_component(sk.character_entity, ecs::MeshRendererComponent{
                    .mesh_asset_id = rest_mesh_id,
                    .bounds_min = sk.skinned_asset.rest_mesh.aabb_min,
                    .bounds_max = sk.skinned_asset.rest_mesh.aabb_max,
                    .visible = true,
                    .cast_shadows = true
                });
                ecs::SkinnedMeshComponent smc{};
                smc.skeleton_asset_id = aid;
                smc.active_clip_index = 0u;
                smc.bone_count = sk.skinned_asset.skeleton.joint_count();
                smc.playing = true;
                smc.looping = true;
                world.add_component(sk.character_entity, smc);
                (void)anim_cpu.bind_entity(sk.character_entity, aid);
                const size_t ik_idx = anim_cpu.add_two_bone_ik(sk.character_entity, sk.ik_params);
                for (int step = 0; step < 6; ++step) {
                    anim_cpu.update(world, 1.0f / 60.0f);
                }
                const animation::TwoBoneIkResult ik_res = anim_cpu.last_two_bone_ik_result(sk.character_entity, ik_idx);
                if (!ik_res.valid) {
                    fr.failure_reasons.push_back("Two-bone procedural IK solver failed to converge");
                    setup_ok = false;
                }
                const auto skin_mats = anim_cpu.entity_skin_matrices(sk.character_entity);
                if (skin_mats.empty()) {
                    fr.failure_reasons.push_back("Skinned character skin matrix palette is empty");
                    setup_ok = false;
                } else {
                    skinned_rhi_bones.assign(skin_mats.begin(), skin_mats.end());
                    skinned_rhi_verts.reserve(sk.skinned_asset.skinned_vertices.size());
                    for (const animation::SkinnedVertex& sv : sk.skinned_asset.skinned_vertices) {
                        rhi::RhiSkinnedVertex rv{};
                        rv.pos[0] = sv.base.pos[0]; rv.pos[1] = sv.base.pos[1]; rv.pos[2] = sv.base.pos[2];
                        const Float3 nrm = assets::decode_oct_snorm16x2(sv.base.normal_oct);
                        const Float3 tan = assets::decode_oct_snorm16x2(sv.base.tangent_oct);
                        rv.normal[0] = nrm.x; rv.normal[1] = nrm.y; rv.normal[2] = nrm.z;
                        rv.tangent[0] = tan.x; rv.tangent[1] = tan.y; rv.tangent[2] = tan.z;
                        rv.uv[0] = assets::f16_to_float(sv.base.uv[0]);
                        rv.uv[1] = assets::f16_to_float(sv.base.uv[1]);
                        for (int k = 0; k < 4; ++k) {
                            rv.joints[k] = sv.joints[k];
                            rv.weights[k] = sv.weights[k];
                        }
                        skinned_rhi_verts.push_back(rv);
                    }
                    skinned_rhi_indices = sk.skinned_asset.rest_mesh.indices;
                    skinned_overlay.entity_packed_id = sk.character_entity.packed();
                    skinned_overlay.rest_vertices = skinned_rhi_verts;
                    skinned_overlay.indices = skinned_rhi_indices;
                    skinned_overlay.bone_matrices = skinned_rhi_bones;
                    has_skinned_overlay = true;
                }
                fr.active_path = "software_lbs_skinning+two_bone_ik";
                fr.detail = std::format("4-bone CPU LBS skinning + TwoBoneIK (err={:.4f})", ik_res.final_error);
            } else if (fid == kValFeatureDdgiAtmo) {
                hwval_detail::build_ddgi_atmosphere_scene(world, assets_reg);
                rcfg.enable_atmosphere = true;
                fr.active_path = "software_analytical_sky_fallback";
                fr.detail = "Software analytical sky dome + direct/ambient GI fallback";
            } else if (fid == kValFeatureVgeoVt) {
                uint64_t vt_id = 0ULL;
                hwval_detail::build_vgeo_vt_scene(world, assets_reg, vt_id);
                fr.active_path = "software_standard_mesh_fallback";
                fr.detail = "Software rasterizer fallback for sculpted monolith + VT scene";
            } else if (fid == kValFeatureRayTracing) {
                hwval_detail::build_ray_tracing_scene(world, assets_reg);
                fr.active_path = "software_pbr_fallback";
                fr.detail = "Software PBR reflection/shadow fallback (HW RT unavailable on CPU)";
            } else if (fid == kValFeatureClothHairPostFx) {
                const auto ch = hwval_detail::build_cloth_hair_postfx_scene(world, assets_reg, false);
                if (auto* cc = world.get<ecs::ClothComponent>(ch.cloth_entity)) {
                    if (physics::ClothSim* csim = physics::get_cloth_sim(*cc)) {
                        for (int s = 0; s < 4; ++s) {
                            csim->step(1.0f / 60.0f);
                        }
                        const Mat4 wm = world.get<ecs::TransformComponent>(ch.cloth_entity)->world_matrix;
                        const assets::MeshData updated = csim->build_render_mesh_data(wm.inverse());
                        if (auto* mr = world.get<ecs::MeshRendererComponent>(ch.cloth_entity)) {
                            mr->mesh_asset_id = assets_reg.register_mesh("hwval://cloth_stepped", updated);
                        }
                    }
                }
                if (auto* hc = world.get<ecs::HairComponent>(ch.hair_entity)) {
                    if (physics::HairSim* hsim = physics::get_hair_sim(*hc)) {
                        const Mat4 hair_wm = world.get<ecs::TransformComponent>(ch.hair_entity)->world_matrix;
                        for (int s = 0; s < 4; ++s) {
                            hsim->step(1.0f / 60.0f, hair_wm, {});
                        }
                    }
                }
                particle_cpu.sync_from_ecs(world);
                particle_cpu.trigger_burst(ch.emitter_entity, 40u);
                for (int s = 0; s < 4; ++s) {
                    particle_cpu.step(world, 1.0f / 60.0f, Vec3(0.0f, -2.5f, 0.0f));
                }
                particles::ParticleRenderData prd{};
                particle_cpu.build_render_data(Vec3(0.0f, 2.4f, 6.4f), prd);
                particle_billboards.reserve(prd.additive_billboards.size() + prd.alpha_billboards.size());
                for (const auto& gp : prd.additive_billboards) {
                    rhi::RhiParticleBillboard bb{};
                    bb.position = Float3{gp.pos_age.x, gp.pos_age.y, gp.pos_age.z};
                    bb.size = std::max(0.08f, gp.size_rot_ang_flags.x);
                    bb.color = gp.color;
                    bb.rotation_rad = gp.size_rot_ang_flags.y;
                    bb.additive = true;
                    particle_billboards.push_back(bb);
                }
                for (const auto& gp : prd.alpha_billboards) {
                    rhi::RhiParticleBillboard bb{};
                    bb.position = Float3{gp.pos_age.x, gp.pos_age.y, gp.pos_age.z};
                    bb.size = std::max(0.08f, gp.size_rot_ang_flags.x);
                    bb.color = gp.color;
                    bb.rotation_rad = gp.size_rot_ang_flags.y;
                    bb.additive = false;
                    particle_billboards.push_back(bb);
                }
                rcfg.enable_bloom = true;
                rcfg.bloom_intensity = 0.45f;
                cine_post.active = true;
                cine_post.exposure = 1.05f;
                cine_post.dof_focus_dist = 4.6f;
                cine_post.dof_aperture = 3.2f;
                cine_post.dof_focal_length = 50.0f;
                fr.active_path = "software_cloth_hair_particles_bloom_dof";
                fr.detail = std::format("CPU XPBD Cloth+Hair + {} particles + Bloom + Bokeh DOF",
                                        particle_billboards.size());
            } else if (fid == kValFeatureCustomMatUi) {
                const scene::MaterialGraph g = hwval_detail::build_validation_stmat_v2_graph();
                auto comp = scene::compile_material_graph(g);
                if (!comp) {
                    fr.failure_reasons.push_back("Custom .stmat v2 CPU graph compile failed: " + comp.error().message);
                    setup_ok = false;
                }
                const auto handles = hwval_detail::build_custom_mat_ui_scene(world, assets_reg);
                if (comp) {
                    if (auto* mc = world.get<ecs::MaterialComponent>(handles.hero_entity)) {
                        mc->base_color = comp->baked_material.albedo;
                        mc->metallic = comp->baked_material.metallic;
                        mc->roughness = comp->baked_material.roughness;
                    }
                }
                if (auto ust = test::populate_golden_ui_overlay(ui_ctx, w, h, "STRATUM HW VALIDATION"); !ust) {
                    fr.failure_reasons.push_back("UI overlay init failed: " + ust.error().message);
                    setup_ok = false;
                } else {
                    build_rhi_ui_overlay_arrays(ui_ctx, ui_verts, ui_indices, ui_cmds, ui_overlay_data);
                    has_ui_overlay = true;
                }
                fr.active_path = "software_stmat_v2_baked+ui_overlay";
                fr.detail = "Validated .stmat v2 codegen + Software baked PBR + SDF UI overlay";
            } else if (fid == kValFeatureAetherCitadel || fid == kValFeatureSolarisVanguard) {
                const bool is_aether = (fid == kValFeatureAetherCitadel);
                const std::string_view rel_scene = is_aether
                    ? "samples/aether_citadel/scenes/level1_courtyard.stscene"
                    : "samples/solaris_vanguard/scenes/orbital_bastion.stscene";
                const std::string_view game_name = is_aether ? "aether_citadel" : "solaris_vanguard";
                const std::filesystem::path scene_path = hwval_detail::resolve_demo_scene_path(project_root, rel_scene);
                if (scene_path.empty()) {
                    fr.failure_reasons.push_back("Demo scene not found: " + std::string(rel_scene));
                    setup_ok = false;
                } else {
                    const auto plugins = hwval_detail::discover_demo_plugins(project_root, game_name, config.plugin_paths);
                    for (const auto& pp : plugins) {
                        if (auto pres = pm.load_plugin(pp); !pres) {
                            fr.failure_reasons.push_back("Plugin load failed (" + pp.string() + "): " + pres.error().message);
                            setup_ok = false;
                            break;
                        }
                    }
                    if (setup_ok) {
                        auto doc_res = scene::load_stscene(scene_path);
                        if (!doc_res) {
                            fr.failure_reasons.push_back("Failed loading demo scene: " + doc_res.error().message);
                            setup_ok = false;
                        } else {
                            const std::filesystem::path base_dir = scene_path.parent_path();
                            const std::filesystem::path scan_root = (base_dir.filename() == "scenes" && base_dir.has_parent_path())
                                ? base_dir.parent_path()
                                : base_dir;
                            if (asset_db.scan(scan_root, false)) {
                                assets_reg.set_asset_database(&asset_db);
                                using_db = true;
                            }
                            rcfg.ambient_color = doc_res->settings.ambient;
                            auto staged = scene::StagedScene::stage_document(*doc_res, assets_reg, base_dir, true);
                            if (!staged) {
                                fr.failure_reasons.push_back("Failed staging demo scene: " + staged.error().message);
                                setup_ok = false;
                            } else if (auto commit = staged->commit_instantiate(world); !commit) {
                                staged->rollback();
                                fr.failure_reasons.push_back("Failed instantiating demo scene: " + commit.error().message);
                                setup_ok = false;
                            } else {
                                ecs::propagate_transforms(world);
                                fr.active_path = is_aether ? "software_aether_citadel" : "software_solaris_vanguard";
                                fr.detail = std::format("Loaded real demo scene '{}' (plugins={})",
                                                        scene_path.filename().string(), plugins.size());
                            }
                        }
                    }
                }
            }

            if (setup_ok) {
                rhi::SoftwareRhiBackend sw;
                if (auto st = sw.init(rcfg); !st) {
                    fr.failure_reasons.push_back("SoftwareRhiBackend init failed: " + st.error().message);
                } else {
                    if (has_skinned_overlay) {
                        sw.set_skinned_meshes(std::span<const rhi::RhiSkinnedMeshOverlay>(&skinned_overlay, 1u));
                    }
                    if (!particle_billboards.empty()) {
                        sw.set_particles(particle_billboards);
                    }
                    if (cine_post.active) {
                        sw.set_cinematic_post_params(cine_post);
                    }
                    if (has_ui_overlay) {
                        sw.set_ui_overlay(&ui_overlay_data);
                    }
                    auto rres = sw.render_world(world, assets_reg);
                    if (!rres) {
                        fr.failure_reasons.push_back("Software render_world failed: " + rres.error().message);
                    } else {
                        fr.frames_rendered = 1u;
                        if (auto rb = sw.readback_rgba8(rgba8, rw, rh); !rb) {
                            fr.failure_reasons.push_back("Software readback_rgba8 failed: " + rb.error().message);
                        }
                    }
                    sw.shutdown();
                }
            }

            ui_ctx.shutdown();
            anim_cpu.shutdown();
            if (using_db) {
                assets_reg.set_asset_database(nullptr);
            }
            pm.unload_all();
        }

        const auto t1 = std::chrono::steady_clock::now();
        fr.render_ms = round6(std::chrono::duration<double, std::milli>(t1 - t0).count());

        if (!rgba8.empty()) {
            fr.pixels = analyze_rgba8_pixels(rgba8, rw, rh, config.pixel_thresholds);
            if (!fr.pixels.passed) {
                fr.failure_reasons.push_back("Pixel integrity failed: " + fr.pixels.failure_reason);
            }
            if (!config.save_captures_dir.empty()) {
                if (auto cap = hwval_detail::save_rgba8_capture_png(
                        config.save_captures_dir, dev.device_id, fid, rgba8, rw, rh)) {
                    fr.capture_path = cap->string();
                }
            }
        } else if (fr.failure_reasons.empty()) {
            fr.failure_reasons.push_back("Software backend produced no image readback");
        }

        const uint64_t pass_after = MemoryTracker::total_live_bytes();
        fr.leaked_bytes_after_pass = (pass_after > pass_baseline) ? (pass_after - pass_baseline) : 0ULL;
        if (fr.leaked_bytes_after_pass > 0ULL) {
            fr.failure_reasons.push_back(std::format(
                "Memory leak after Software feature pass '{}': {} bytes",
                fid, fr.leaked_bytes_after_pass));
        }

        fr.passed = fr.failure_reasons.empty();
        if (fr.passed) {
            ++dev.passed_features;
        } else {
            ++dev.failed_features;
        }
        dev.features.push_back(std::move(fr));
    }

    const uint64_t dev_after = MemoryTracker::total_live_bytes();
    dev.leaked_bytes_after_teardown = (dev_after > baseline_bytes) ? (dev_after - baseline_bytes) : 0ULL;
    if (dev.leaked_bytes_after_teardown > 0ULL) {
        dev.failure_reasons.push_back(std::format(
            "Memory leak after Software device teardown: {} bytes",
            dev.leaked_bytes_after_teardown));
    }
    dev.passed = (dev.failed_features == 0u) &&
                 (!dev.features.empty()) &&
                 (dev.leaked_bytes_after_teardown == 0ULL) &&
                 dev.failure_reasons.empty();

    report.devices.push_back(std::move(dev));
    hwval_detail::finalize_report_summary(report, baseline_bytes);
    return report;
}

#if defined(STRATUM_NO_VULKAN)
Result<HardwareRenderValidationReport> run_hardware_render_validation(
    const HardwareRenderValidationConfig& config) {
    if (!config.gpu_selection.is_empty()) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Vulkan GPU selector '" + config.gpu_selection.describe() +
                "' is unavailable in CPU-only build (STRATUM_NO_VULKAN=1)"));
    }
    if (config.sync_validation || config.require_validation ||
        config.enable_best_practices || config.enable_gpu_assisted) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Vulkan validation options (--sync-validation/--best-practices/--gpu-assisted) "
            "are unavailable in CPU-only build (STRATUM_NO_VULKAN=1)"));
    }
    if (config.backend == "vulkan" || config.backend == "opengl") {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            "Requested backend '" + config.backend +
                "' is unavailable in CPU-only build (STRATUM_NO_VULKAN=1); use 'software' or 'all'"));
    }
    if (config.backend != "software" && config.backend != "all" && !config.backend.empty()) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Unknown hardware validation backend: '" + config.backend +
                "' (expected all|vulkan|opengl|software)"));
    }
    return run_software_hardware_validation(config);
}

Result<rhi::UpscalerEvidence> verify_upscaler_on_gpu(const rhi::VkDeviceSelection&) {
    const rhi::CheckResult no_gpu{rhi::CheckState::Unavailable, "this build has no GPU support"};
    return rhi::UpscalerEvidence{check_upscaler_recovery_logic(), no_gpu, no_gpu, no_gpu};
}
#endif

} // namespace stratum::render
