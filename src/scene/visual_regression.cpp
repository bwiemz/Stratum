#include "stratum/test/visual_regression.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace stratum::test {

namespace {

double safe_json_psnr(double psnr_db) noexcept {
    if (!std::isfinite(psnr_db)) {
        return (psnr_db > 0.0) ? 999.0 : 0.0;
    }
    return psnr_db;
}

double safe_json_double(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

double compute_luma(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return 0.299 * static_cast<double>(r) +
           0.587 * static_cast<double>(g) +
           0.114 * static_cast<double>(b);
}

void thermal_heatmap_rgb(double t, uint8_t& out_r, uint8_t& out_g, uint8_t& out_b) noexcept {
    const double clamped = std::clamp(t, 0.0, 1.0);
    struct Stop {
        double pos;
        double r;
        double g;
        double b;
    };
    static constexpr std::array<Stop, 5> kStops = {{
        {0.00,  32.0,  48.0, 180.0},
        {0.25, 172.0,  32.0, 204.0},
        {0.55, 242.0,  38.0,  38.0},
        {0.80, 255.0, 168.0,  16.0},
        {1.00, 255.0, 255.0, 192.0},
    }};
    for (size_t i = 0u; i + 1u < kStops.size(); ++i) {
        if (clamped <= kStops[i + 1u].pos || i + 2u == kStops.size()) {
            const double span = std::max(1e-9, kStops[i + 1u].pos - kStops[i].pos);
            const double u = std::clamp((clamped - kStops[i].pos) / span, 0.0, 1.0);
            const double r = kStops[i].r + (kStops[i + 1u].r - kStops[i].r) * u;
            const double g = kStops[i].g + (kStops[i + 1u].g - kStops[i].g) * u;
            const double b = kStops[i].b + (kStops[i + 1u].b - kStops[i].b) * u;
            out_r = static_cast<uint8_t>(std::clamp(std::lround(r), 0L, 255L));
            out_g = static_cast<uint8_t>(std::clamp(std::lround(g), 0L, 255L));
            out_b = static_cast<uint8_t>(std::clamp(std::lround(b), 0L, 255L));
            return;
        }
    }
    out_r = 255u;
    out_g = 255u;
    out_b = 192u;
}

void set_pixel(PpmImage& img, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) noexcept {
    if (x >= img.width || y >= img.height) {
        return;
    }
    const size_t off = (static_cast<size_t>(y) * img.width + x) * 3u;
    img.rgb[off + 0u] = r;
    img.rgb[off + 1u] = g;
    img.rgb[off + 2u] = b;
}

void draw_rect_outline(PpmImage& img,
                       uint32_t rx,
                       uint32_t ry,
                       uint32_t rw,
                       uint32_t rh,
                       uint8_t r,
                       uint8_t g,
                       uint8_t b) noexcept {
    if (rw == 0u || rh == 0u || rx >= img.width || ry >= img.height) {
        return;
    }
    const uint32_t max_w_span = img.width - 1u - rx;
    const uint32_t max_h_span = img.height - 1u - ry;
    const uint32_t x1 = rx + std::min(rw - 1u, max_w_span);
    const uint32_t y1 = ry + std::min(rh - 1u, max_h_span);
    for (uint32_t x = rx; x <= x1; ++x) {
        set_pixel(img, x, ry, r, g, b);
        set_pixel(img, x, y1, r, g, b);
    }
    for (uint32_t y = ry; y <= y1; ++y) {
        set_pixel(img, rx, y, r, g, b);
        set_pixel(img, x1, y, r, g, b);
    }
}

// Minimal 5x7 uppercase/digit bitmap glyphs for crisp header labels ("ACTUAL", "GOLDEN", "DIFF 4X").
std::array<uint8_t, 7> mini_glyph_5x7(char c) noexcept {
    switch (c) {
        case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
        case 'D': return {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E};
        case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
        case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
        case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
        case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
        case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
        case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
        case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case '2': return {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F};
        case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
        case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
        case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
        case '6': return {0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E};
        case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
        case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
        case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E};
        default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    }
}

void draw_mini_text(PpmImage& img,
                    uint32_t x0,
                    uint32_t y0,
                    std::string_view text,
                    uint8_t r,
                    uint8_t g,
                    uint8_t b) noexcept {
    uint32_t cx = x0;
    for (char ch : text) {
        const auto rows = mini_glyph_5x7(ch);
        for (uint32_t row = 0u; row < 7u; ++row) {
            for (uint32_t col = 0u; col < 5u; ++col) {
                if ((rows[row] & static_cast<uint8_t>(1u << (4u - col))) != 0u) {
                    set_pixel(img, cx + col, y0 + row, r, g, b);
                }
            }
        }
        cx += 6u;
    }
}

bool read_json_double(const scene::JsonValue& obj, std::string_view key, double& out) noexcept {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    out = v->number_val;
    return true;
}

bool read_json_u32(const scene::JsonValue& obj, std::string_view key, uint32_t& out) noexcept {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || v->number_val < 0.0) return false;
    out = static_cast<uint32_t>(v->number_val);
    return true;
}

bool read_json_u64(const scene::JsonValue& obj, std::string_view key, uint64_t& out) noexcept {
    const auto* v = obj.find(key);
    if (!v || !v->is_number() || v->number_val < 0.0) return false;
    out = static_cast<uint64_t>(v->number_val);
    return true;
}

bool read_json_bool(const scene::JsonValue& obj, std::string_view key, bool& out) noexcept {
    const auto* v = obj.find(key);
    if (!v || !v->is_bool()) return false;
    out = v->bool_val;
    return true;
}

bool read_json_string(const scene::JsonValue& obj, std::string_view key, std::string& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_string()) return false;
    out = v->string_val;
    return true;
}

bool read_json_float3(const scene::JsonValue& obj, std::string_view key, Float3& out) noexcept {
    const auto* v = obj.find(key);
    if (!v || !v->is_array() || v->array_val.size() != 3u) return false;
    for (size_t i = 0u; i < 3u; ++i) {
        if (!v->array_val[i].is_number()) return false;
    }
    out = Float3{
        static_cast<float>(v->array_val[0].number_val),
        static_cast<float>(v->array_val[1].number_val),
        static_cast<float>(v->array_val[2].number_val)
    };
    return true;
}

scene::JsonValue float3_to_json(Float3 v) {
    scene::JsonValue arr = scene::JsonValue::make_array();
    arr.push_back(static_cast<double>(v.x));
    arr.push_back(static_cast<double>(v.y));
    arr.push_back(static_cast<double>(v.z));
    return arr;
}

VisualThresholds parse_thresholds(const scene::JsonValue& obj, const VisualThresholds& defaults) noexcept {
    VisualThresholds t = defaults;
    (void)read_json_double(obj, "min_psnr_db", t.min_psnr_db);
    (void)read_json_double(obj, "min_ssim", t.min_ssim);
    (void)read_json_double(obj, "max_rmse", t.max_rmse);
    (void)read_json_u32(obj, "max_channel_delta", t.max_channel_delta);
    uint32_t out_ch = t.outlier_channel_threshold;
    if (read_json_u32(obj, "outlier_channel_threshold", out_ch)) {
        t.outlier_channel_threshold = static_cast<uint8_t>(std::min(out_ch, 255u));
    }
    (void)read_json_double(obj, "max_outlier_pixel_fraction", t.max_outlier_pixel_fraction);
    (void)read_json_double(obj, "min_mean_luma", t.min_mean_luma);
    return t;
}

scene::JsonValue thresholds_to_json(const VisualThresholds& t) {
    scene::JsonValue obj = scene::JsonValue::make_object();
    obj.set("min_psnr_db", t.min_psnr_db);
    obj.set("min_ssim", t.min_ssim);
    obj.set("max_rmse", t.max_rmse);
    obj.set("max_channel_delta", t.max_channel_delta);
    obj.set("outlier_channel_threshold", static_cast<uint32_t>(t.outlier_channel_threshold));
    obj.set("max_outlier_pixel_fraction", t.max_outlier_pixel_fraction);
    obj.set("min_mean_luma", t.min_mean_luma);
    return obj;
}

std::string sanitize_artifact_token(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        const unsigned char u = static_cast<unsigned char>(c);
        const bool ok = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                        (u >= '0' && u <= '9') || c == '_' || c == '-';
        out.push_back(ok ? c : '_');
    }
    return out.empty() ? std::string("case") : out;
}

scene::SceneEntity make_mesh_entity(std::string name,
                                    Float3 pos,
                                    Float3 scale,
                                    std::string mesh_uri,
                                    scene::SceneMaterial mat,
                                    Float3 rot_deg = {0.0f, 0.0f, 0.0f}) {
    scene::SceneEntity e{};
    e.name = std::move(name);
    e.pos = pos;
    e.rot = rot_deg;
    e.scale = scale;
    e.mesh = std::move(mesh_uri);
    e.material = std::move(mat);
    return e;
}

void apply_camera_override(scene::SceneDocument& doc,
                           const std::optional<GoldenCameraOverride>& cam_override) {
    if (!cam_override.has_value()) {
        return;
    }
    if (doc.cameras.empty()) {
        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.primary = true;
        doc.cameras.push_back(cam);
    }
    scene::SceneCamera* primary = &doc.cameras[0];
    for (scene::SceneCamera& c : doc.cameras) {
        if (c.primary) {
            primary = &c;
            break;
        }
    }
    primary->pos = cam_override->pos;
    primary->look_at = cam_override->look_at;
    primary->fov = cam_override->fov;
    primary->near_z = cam_override->near_z;
    primary->far_z = cam_override->far_z;
}

} // namespace

Result<PpmImage> ppm_from_rgba8(std::span<const uint8_t> rgba8,
                                uint32_t width,
                                uint32_t height) {
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Zero image dimensions"));
    }
    const size_t px_count = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (rgba8.size() < px_count * 4u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Truncated RGBA8 pixel buffer"));
    }
    PpmImage img{};
    img.width = width;
    img.height = height;
    img.rgb.resize(px_count * 3u);
    for (size_t i = 0u; i < px_count; ++i) {
        img.rgb[i * 3u + 0u] = rgba8[i * 4u + 0u];
        img.rgb[i * 3u + 1u] = rgba8[i * 4u + 1u];
        img.rgb[i * 3u + 2u] = rgba8[i * 4u + 2u];
    }
    return img;
}

VisualMetrics compute_visual_metrics(const PpmImage& actual,
                                     const PpmImage& golden,
                                     uint8_t outlier_channel_threshold,
                                     const std::optional<RoiRect>& roi) noexcept {
    VisualMetrics m{};
    m.actual_width = actual.width;
    m.actual_height = actual.height;
    m.golden_width = golden.width;
    m.golden_height = golden.height;
    m.outlier_channel_threshold = outlier_channel_threshold;

    const size_t expected_a = static_cast<size_t>(actual.width) * static_cast<size_t>(actual.height) * 3u;
    const size_t expected_g = static_cast<size_t>(golden.width) * static_cast<size_t>(golden.height) * 3u;
    if (actual.width == 0u || actual.height == 0u ||
        actual.width != golden.width || actual.height != golden.height ||
        actual.rgb.size() != expected_a || golden.rgb.size() != expected_g) {
        m.dimensions_match = false;
        return m;
    }

    uint32_t x0 = 0u;
    uint32_t y0 = 0u;
    uint32_t rw = actual.width;
    uint32_t rh = actual.height;
    if (roi.has_value()) {
        if (roi->width == 0u || roi->height == 0u ||
            roi->x >= actual.width || roi->y >= actual.height ||
            roi->width > actual.width - roi->x ||
            roi->height > actual.height - roi->y) {
            m.dimensions_match = false;
            return m;
        }
        x0 = roi->x;
        y0 = roi->y;
        rw = roi->width;
        rh = roi->height;
    }

    m.dimensions_match = true;
    const uint64_t pixel_count = static_cast<uint64_t>(rw) * static_cast<uint64_t>(rh);
    const uint64_t sample_count = pixel_count * 3ULL;
    m.pixel_count = pixel_count;

    uint64_t sum_abs = 0ULL;
    uint64_t sum_sq = 0ULL;
    uint8_t max_delta = 0u;
    uint64_t outlier_count = 0ULL;
    double luma_actual_sum = 0.0;
    double luma_golden_sum = 0.0;

    for (uint32_t py = y0; py < y0 + rh; ++py) {
        for (uint32_t px = x0; px < x0 + rw; ++px) {
            const size_t off = (static_cast<size_t>(py) * actual.width + px) * 3u;
            uint8_t px_max = 0u;
            for (size_t c = 0u; c < 3u; ++c) {
                const int diff = std::abs(static_cast<int>(actual.rgb[off + c]) -
                                          static_cast<int>(golden.rgb[off + c]));
                const auto du = static_cast<uint8_t>(diff);
                sum_abs += static_cast<uint64_t>(du);
                sum_sq += static_cast<uint64_t>(du) * static_cast<uint64_t>(du);
                px_max = std::max(px_max, du);
            }
            max_delta = std::max(max_delta, px_max);
            if (px_max > outlier_channel_threshold) {
                ++outlier_count;
            }
            luma_actual_sum += compute_luma(actual.rgb[off], actual.rgb[off + 1u], actual.rgb[off + 2u]);
            luma_golden_sum += compute_luma(golden.rgb[off], golden.rgb[off + 1u], golden.rgb[off + 2u]);
        }
    }

    const double mse = static_cast<double>(sum_sq) / static_cast<double>(sample_count);
    m.mae = static_cast<double>(sum_abs) / static_cast<double>(sample_count);
    m.rmse = std::sqrt(mse);
    m.max_channel_delta = max_delta;
    m.outlier_pixel_count = outlier_count;
    m.outlier_pixel_fraction = static_cast<double>(outlier_count) / static_cast<double>(pixel_count);
    m.mean_luma_actual = luma_actual_sum / static_cast<double>(pixel_count);
    m.mean_luma_golden = luma_golden_sum / static_cast<double>(pixel_count);
    m.psnr_db = (mse == 0.0)
        ? std::numeric_limits<double>::infinity()
        : (10.0 * std::log10((255.0 * 255.0) / mse));

    // Wang et al. (2004) 8x8 luminance-contrast-structure SSIM window average clamped to [0, 1].
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr uint32_t kBlock = 8u;

    double ssim_sum = 0.0;
    uint64_t block_count = 0ULL;
    for (uint32_t by = y0; by < y0 + rh; by += kBlock) {
        const uint32_t y_end = std::min(by + kBlock, y0 + rh);
        for (uint32_t bx = x0; bx < x0 + rw; bx += kBlock) {
            const uint32_t x_end = std::min(bx + kBlock, x0 + rw);
            const uint32_t n = (y_end - by) * (x_end - bx);
            double sum_x = 0.0;
            double sum_y = 0.0;
            for (uint32_t py = by; py < y_end; ++py) {
                for (uint32_t px = bx; px < x_end; ++px) {
                    const size_t off = (static_cast<size_t>(py) * actual.width + px) * 3u;
                    sum_x += compute_luma(actual.rgb[off], actual.rgb[off + 1u], actual.rgb[off + 2u]);
                    sum_y += compute_luma(golden.rgb[off], golden.rgb[off + 1u], golden.rgb[off + 2u]);
                }
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            const double mu_x = sum_x * inv_n;
            const double mu_y = sum_y * inv_n;

            double var_x = 0.0;
            double var_y = 0.0;
            double cov_xy = 0.0;
            for (uint32_t py = by; py < y_end; ++py) {
                for (uint32_t px = bx; px < x_end; ++px) {
                    const size_t off = (static_cast<size_t>(py) * actual.width + px) * 3u;
                    const double dx = compute_luma(actual.rgb[off], actual.rgb[off + 1u], actual.rgb[off + 2u]) - mu_x;
                    const double dy = compute_luma(golden.rgb[off], golden.rgb[off + 1u], golden.rgb[off + 2u]) - mu_y;
                    var_x += dx * dx;
                    var_y += dy * dy;
                    cov_xy += dx * dy;
                }
            }
            var_x = std::max(0.0, var_x * inv_n);
            var_y = std::max(0.0, var_y * inv_n);
            cov_xy *= inv_n;

            const double lum = (2.0 * mu_x * mu_y + kC1) / (mu_x * mu_x + mu_y * mu_y + kC1);
            const double cs = (2.0 * cov_xy + kC2) / (var_x + var_y + kC2);
            ssim_sum += lum * cs;
            ++block_count;
        }
    }

    if (sum_abs == 0ULL) {
        m.ssim = 1.0;
    } else if (block_count > 0ULL) {
        m.ssim = std::clamp(ssim_sum / static_cast<double>(block_count), 0.0, 1.0);
    } else {
        m.ssim = 0.0;
    }
    return m;
}

Result<PpmImage> generate_diff_heatmap(const PpmImage& actual,
                                       const PpmImage& golden,
                                       uint32_t amplify,
                                       std::span<const RoiEvalResult> rois) {
    if (actual.width == 0u || actual.height == 0u ||
        golden.width == 0u || golden.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty image for diff heatmap"));
    }

    const uint32_t w = std::max(actual.width, golden.width);
    const uint32_t h = std::max(actual.height, golden.height);
    const uint32_t gain = std::max<uint32_t>(amplify, 1u);

    PpmImage out{};
    out.width = w;
    out.height = h;
    out.rgb.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0u);

    for (uint32_t py = 0u; py < h; ++py) {
        for (uint32_t px = 0u; px < w; ++px) {
            const bool in_a = (px < actual.width && py < actual.height);
            const bool in_g = (px < golden.width && py < golden.height);
            if (!in_a || !in_g) {
                set_pixel(out, px, py, 220u, 32u, 220u); // size mismatch indicator
                continue;
            }
            const size_t off_a = (static_cast<size_t>(py) * actual.width + px) * 3u;
            const size_t off_g = (static_cast<size_t>(py) * golden.width + px) * 3u;
            const uint32_t dr = static_cast<uint32_t>(
                std::abs(static_cast<int>(actual.rgb[off_a + 0u]) - static_cast<int>(golden.rgb[off_g + 0u])));
            const uint32_t dg = static_cast<uint32_t>(
                std::abs(static_cast<int>(actual.rgb[off_a + 1u]) - static_cast<int>(golden.rgb[off_g + 1u])));
            const uint32_t db = static_cast<uint32_t>(
                std::abs(static_cast<int>(actual.rgb[off_a + 2u]) - static_cast<int>(golden.rgb[off_g + 2u])));
            const uint32_t peak = std::max({dr, dg, db});
            if (peak == 0u) {
                const double luma = compute_luma(golden.rgb[off_g], golden.rgb[off_g + 1u], golden.rgb[off_g + 2u]);
                const auto bg = static_cast<uint8_t>(std::clamp(std::lround(luma * 0.22), 0L, 255L));
                set_pixel(out, px, py, bg, bg, bg);
            } else {
                const double norm = std::min(1.0, (static_cast<double>(peak) * static_cast<double>(gain)) / 255.0);
                uint8_t hr = 0u, hg = 0u, hb = 0u;
                thermal_heatmap_rgb(norm, hr, hg, hb);
                set_pixel(out, px, py, hr, hg, hb);
            }
        }
    }

    for (const RoiEvalResult& rr : rois) {
        if (rr.passed) {
            draw_rect_outline(out, rr.rect.x, rr.rect.y, rr.rect.width, rr.rect.height, 48u, 230u, 130u);
        } else {
            draw_rect_outline(out, rr.rect.x, rr.rect.y, rr.rect.width, rr.rect.height, 255u, 64u, 64u);
        }
    }
    return out;
}

Result<PpmImage> generate_side_by_side_comparison(const PpmImage& actual,
                                                 const PpmImage& golden,
                                                 uint32_t amplify,
                                                 std::span<const RoiEvalResult> rois) {
    auto heat_res = generate_diff_heatmap(actual, golden, amplify, rois);
    if (!heat_res) {
        return std::unexpected(heat_res.error());
    }
    const PpmImage& heatmap = *heat_res;

    constexpr uint32_t kHeaderH = 16u;
    constexpr uint32_t kGap = 2u;
    const uint32_t panel_w = heatmap.width;
    const uint32_t panel_h = heatmap.height;
    const uint32_t total_w = panel_w * 3u + kGap * 2u;
    const uint32_t total_h = panel_h + kHeaderH;

    PpmImage out{};
    out.width = total_w;
    out.height = total_h;
    out.rgb.assign(static_cast<size_t>(total_w) * static_cast<size_t>(total_h) * 3u, 18u);

    // Header bar background + color-coded accent bars + crisp labels
    for (uint32_t y = 0u; y < kHeaderH; ++y) {
        for (uint32_t x = 0u; x < total_w; ++x) {
            set_pixel(out, x, y, 22u, 26u, 34u);
        }
    }
    const uint32_t x_actual = 0u;
    const uint32_t x_golden = panel_w + kGap;
    const uint32_t x_diff = (panel_w + kGap) * 2u;

    for (uint32_t x = 0u; x < panel_w; ++x) {
        set_pixel(out, x_actual + x, 0u, 56u, 196u, 255u);
        set_pixel(out, x_actual + x, 1u, 56u, 196u, 255u);
        set_pixel(out, x_golden + x, 0u, 64u, 224u, 136u);
        set_pixel(out, x_golden + x, 1u, 64u, 224u, 136u);
        set_pixel(out, x_diff + x, 0u, 255u, 112u, 48u);
        set_pixel(out, x_diff + x, 1u, 255u, 112u, 48u);
    }

    const uint32_t clamped_gain = std::clamp<uint32_t>(amplify, 1u, 32u);
    const std::string diff_label = std::format("DIFF {}X", clamped_gain);
    draw_mini_text(out, x_actual + 6u, 5u, "ACTUAL", 220u, 240u, 255u);
    draw_mini_text(out, x_golden + 6u, 5u, "GOLDEN", 210u, 255u, 225u);
    draw_mini_text(out, x_diff + 6u, 5u, diff_label, 255u, 220u, 190u);

    // Vertical separators
    for (uint32_t y = 0u; y < total_h; ++y) {
        for (uint32_t g = 0u; g < kGap; ++g) {
            set_pixel(out, panel_w + g, y, 52u, 58u, 72u);
            set_pixel(out, panel_w * 2u + kGap + g, y, 52u, 58u, 72u);
        }
    }

    auto blit_panel = [&](const PpmImage& src, uint32_t dst_x0) {
        for (uint32_t py = 0u; py < src.height && py < panel_h; ++py) {
            for (uint32_t px = 0u; px < src.width && px < panel_w; ++px) {
                const size_t soff = (static_cast<size_t>(py) * src.width + px) * 3u;
                set_pixel(out, dst_x0 + px, kHeaderH + py,
                          src.rgb[soff + 0u], src.rgb[soff + 1u], src.rgb[soff + 2u]);
            }
        }
    };

    blit_panel(actual, x_actual);
    blit_panel(golden, x_golden);
    blit_panel(heatmap, x_diff);
    return out;
}

Result<VisualDiffArtifactPaths> write_visual_diff_artifacts(
    const std::filesystem::path& diff_dir,
    std::string_view case_name,
    std::string_view backend,
    const PpmImage& actual,
    const PpmImage& golden,
    uint32_t amplify,
    std::span<const RoiEvalResult> rois) {
    if (diff_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "diff_dir cannot be empty"));
    }
    std::error_code ec;
    std::filesystem::create_directories(diff_dir, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to create diff_dir '" + diff_dir.string() + "': " + ec.message()));
    }

    const std::string stem = sanitize_artifact_token(case_name) + "_" + sanitize_artifact_token(backend);
    VisualDiffArtifactPaths paths{};
    paths.actual_path = diff_dir / (stem + "_actual.ppm");
    paths.diff_path = diff_dir / (stem + "_diff.ppm");
    paths.heatmap_path = diff_dir / (stem + "_heatmap.ppm");

    if (auto st = save_ppm(paths.actual_path, actual); !st) {
        return std::unexpected(st.error());
    }
    auto sbs = generate_side_by_side_comparison(actual, golden, amplify, rois);
    if (!sbs) {
        return std::unexpected(sbs.error());
    }
    if (auto st = save_ppm(paths.diff_path, *sbs); !st) {
        return std::unexpected(st.error());
    }
    auto heat = generate_diff_heatmap(actual, golden, amplify, rois);
    if (!heat) {
        return std::unexpected(heat.error());
    }
    if (auto st = save_ppm(paths.heatmap_path, *heat); !st) {
        return std::unexpected(st.error());
    }
    return paths;
}

std::filesystem::path resolve_golden_image_path(const GoldenCaseSpec& spec,
                                                const std::filesystem::path& manifest_dir,
                                                std::string_view backend_name) {
    std::filesystem::path gp;
    if (backend_name == "vulkan" && !spec.vulkan_golden_path.empty()) {
        gp = spec.vulkan_golden_path;
    } else if (backend_name == "opengl" && !spec.opengl_golden_path.empty()) {
        gp = spec.opengl_golden_path;
    } else {
        gp = spec.golden_path;
    }
    if (gp.empty()) {
        const std::string subdir = (backend_name == "vulkan" || backend_name == "opengl")
            ? std::string(backend_name)
            : std::string("software");
        gp = std::filesystem::path(subdir) / (sanitize_artifact_token(spec.name) + ".ppm");
    }
    if (gp.is_relative() && !manifest_dir.empty()) {
        return manifest_dir / gp;
    }
    return gp;
}

VisualCaseResult evaluate_visual_case(const GoldenCaseSpec& spec,
                                      const std::filesystem::path& manifest_dir,
                                      std::string_view backend_name,
                                      const PpmImage& actual,
                                      const VisualEvalOptions& opts,
                                      uint64_t vk_validation_errors,
                                      uint64_t vk_sync_errors,
                                      uint64_t vk_validation_warnings,
                                      bool vk_validation_enabled,
                                      bool vk_sync_validation_enabled,
                                      const PpmImage* second_frame_for_consistency) {
    VisualCaseResult res{};
    res.name = spec.name;
    res.backend = std::string(backend_name);
    res.width = actual.width;
    res.height = actual.height;
    res.vk_validation_errors = vk_validation_errors;
    res.vk_sync_errors = vk_sync_errors;
    res.vk_validation_warnings = vk_validation_warnings;
    res.vk_validation_enabled = vk_validation_enabled;
    res.vk_sync_validation_enabled = vk_sync_validation_enabled;

    const std::filesystem::path golden_path = resolve_golden_image_path(spec, manifest_dir, backend_name);
    res.golden_path = golden_path.string();

    if (opts.update_golden) {
        if (auto st = save_ppm(golden_path, actual); !st) {
            res.failure_reasons.push_back("Failed to write golden PPM: " + st.error().message);
        } else {
            res.updated_golden = true;
        }
    }

    PpmImage golden{};
    auto golden_res = load_ppm(golden_path);
    if (!golden_res) {
        res.failure_reasons.push_back("Failed to load golden PPM '" + golden_path.string() +
                                      "': " + golden_res.error().message);
    } else {
        golden = std::move(*golden_res);
    }

    const bool use_vk_native = (backend_name == "vulkan") && !spec.vulkan_golden_path.empty();
    const VisualThresholds& thresh = use_vk_native
        ? spec.vulkan_thresholds
        : (opts.use_gpu_thresholds ? spec.gpu_thresholds : spec.thresholds);

    if (golden.width > 0u && golden.height > 0u) {
        res.metrics = compute_visual_metrics(actual, golden, thresh.outlier_channel_threshold, std::nullopt);
        if (!res.metrics.dimensions_match) {
            res.failure_reasons.push_back(std::format(
                "Dimension mismatch: actual={}x{} vs golden={}x{}",
                res.metrics.actual_width, res.metrics.actual_height,
                res.metrics.golden_width, res.metrics.golden_height));
        } else {
            if (res.metrics.mean_luma_actual < thresh.min_mean_luma) {
                res.failure_reasons.push_back(std::format(
                    "Rendered frame appears dark/blank (mean_luma={:.3f} < min {:.3f})",
                    res.metrics.mean_luma_actual, thresh.min_mean_luma));
            }
            if (res.metrics.psnr_db < thresh.min_psnr_db) {
                res.failure_reasons.push_back(std::format(
                    "PSNR {:.2f} dB < min {:.2f} dB", res.metrics.psnr_db, thresh.min_psnr_db));
            }
            if (res.metrics.ssim < thresh.min_ssim) {
                res.failure_reasons.push_back(std::format(
                    "SSIM {:.5f} < min {:.5f}", res.metrics.ssim, thresh.min_ssim));
            }
            if (res.metrics.rmse > thresh.max_rmse) {
                res.failure_reasons.push_back(std::format(
                    "RMSE {:.3f} > max {:.3f}", res.metrics.rmse, thresh.max_rmse));
            }
            if (static_cast<uint32_t>(res.metrics.max_channel_delta) > thresh.max_channel_delta) {
                res.failure_reasons.push_back(std::format(
                    "max_channel_delta {} > max {}",
                    static_cast<uint32_t>(res.metrics.max_channel_delta), thresh.max_channel_delta));
            }
            if (res.metrics.outlier_pixel_fraction > thresh.max_outlier_pixel_fraction) {
                res.failure_reasons.push_back(std::format(
                    "outlier_pixel_fraction {:.5f} > max {:.5f} (channel_thresh={})",
                    res.metrics.outlier_pixel_fraction,
                    thresh.max_outlier_pixel_fraction,
                    static_cast<uint32_t>(thresh.outlier_channel_threshold)));
            }

            // Evaluate Region-of-Interest (ROI) bounding boxes
            for (const RoiRect& roi : spec.rois) {
                RoiEvalResult rr{};
                rr.name = roi.name;
                rr.rect = roi;
                rr.metrics = compute_visual_metrics(actual, golden, thresh.outlier_channel_threshold, roi);

                const double roi_min_psnr = (roi.min_psnr_db >= 0.0) ? roi.min_psnr_db : thresh.min_psnr_db;
                const double roi_min_ssim = (roi.min_ssim >= 0.0) ? roi.min_ssim : thresh.min_ssim;
                const double roi_max_rmse = (roi.max_rmse >= 0.0) ? roi.max_rmse : thresh.max_rmse;
                const uint32_t roi_max_delta = (roi.max_channel_delta >= 0)
                    ? static_cast<uint32_t>(roi.max_channel_delta)
                    : thresh.max_channel_delta;

                if (!rr.metrics.dimensions_match) {
                    rr.passed = false;
                    rr.failure_reason = std::format("ROI '{}' out of bounds ({},{} {}x{})",
                                                    roi.name, roi.x, roi.y, roi.width, roi.height);
                } else if (rr.metrics.psnr_db < roi_min_psnr) {
                    rr.passed = false;
                    rr.failure_reason = std::format("ROI '{}' PSNR {:.2f} dB < {:.2f} dB",
                                                    roi.name, rr.metrics.psnr_db, roi_min_psnr);
                } else if (rr.metrics.ssim < roi_min_ssim) {
                    rr.passed = false;
                    rr.failure_reason = std::format("ROI '{}' SSIM {:.5f} < {:.5f}",
                                                    roi.name, rr.metrics.ssim, roi_min_ssim);
                } else if (rr.metrics.rmse > roi_max_rmse) {
                    rr.passed = false;
                    rr.failure_reason = std::format("ROI '{}' RMSE {:.3f} > {:.3f}",
                                                    roi.name, rr.metrics.rmse, roi_max_rmse);
                } else if (static_cast<uint32_t>(rr.metrics.max_channel_delta) > roi_max_delta) {
                    rr.passed = false;
                    rr.failure_reason = std::format("ROI '{}' max_channel_delta {} > {}",
                                                    roi.name,
                                                    static_cast<uint32_t>(rr.metrics.max_channel_delta),
                                                    roi_max_delta);
                } else {
                    rr.passed = true;
                }

                if (!rr.passed) {
                    res.failure_reasons.push_back(rr.failure_reason);
                }
                res.roi_results.push_back(std::move(rr));
            }
        }
    }

    // Optional deterministic self-consistency check (e.g. two independent frames on GPU)
    if (second_frame_for_consistency != nullptr) {
        res.self_consistency_checked = true;
        res.self_consistency_metrics = compute_visual_metrics(
            actual, *second_frame_for_consistency, 2u, std::nullopt);
        res.self_consistency_passed =
            res.self_consistency_metrics.dimensions_match &&
            res.self_consistency_metrics.ssim >= 0.995 &&
            res.self_consistency_metrics.psnr_db >= 42.0 &&
            res.self_consistency_metrics.rmse <= 2.0;
        if (!res.self_consistency_passed) {
            res.failure_reasons.push_back(std::format(
                "Non-deterministic GPU render detected between repeated frames (psnr={:.2f} dB, ssim={:.5f}, rmse={:.3f})",
                res.self_consistency_metrics.psnr_db,
                res.self_consistency_metrics.ssim,
                res.self_consistency_metrics.rmse));
        }
    }

    if (vk_validation_errors > 0ULL) {
        res.failure_reasons.push_back(std::format(
            "Vulkan validation reported {} error(s)", vk_validation_errors));
    }
    if (vk_sync_errors > 0ULL) {
        res.failure_reasons.push_back(std::format(
            "Vulkan synchronization validation reported {} error(s)", vk_sync_errors));
    }

    res.passed = res.failure_reasons.empty();

    const bool write_diffs = !opts.diff_dir.empty() && (!res.passed || opts.always_write_diffs);
    if (write_diffs && actual.width > 0u && actual.height > 0u) {
        const PpmImage& ref_for_diff = (golden.width > 0u && golden.height > 0u) ? golden : actual;
        if (auto art = write_visual_diff_artifacts(
                opts.diff_dir, spec.name, backend_name, actual, ref_for_diff,
                opts.diff_amplify, res.roi_results)) {
            res.actual_path = art->actual_path.string();
            res.diff_path = art->diff_path.string();
            res.heatmap_path = art->heatmap_path.string();
        }
    }
    return res;
}

Result<GoldenManifest> load_golden_manifest(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open golden manifest: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    auto parsed = scene::parse_json(ss.str());
    if (!parsed || !parsed->is_object()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            parsed ? "Golden manifest root must be a JSON object" : parsed.error().message));
    }

    GoldenManifest m{};
    (void)read_json_u32(*parsed, "version", m.version);
    (void)read_json_string(*parsed, "description", m.description);

    const auto* cases_val = parsed->find("cases");
    if (!cases_val || !cases_val->is_array()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Golden manifest missing required 'cases' array"));
    }

    for (const scene::JsonValue& item : cases_val->array_val) {
        if (!item.is_object()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Golden manifest case entry must be an object"));
        }
        GoldenCaseSpec spec{};
        if (!read_json_string(item, "name", spec.name) || spec.name.empty()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Golden manifest case missing non-empty 'name'"));
        }
        (void)read_json_string(item, "scene_type", spec.scene_type);
        (void)read_json_string(item, "scene_id", spec.scene_id);
        (void)read_json_string(item, "scene_path", spec.scene_path);
        (void)read_json_u64(item, "seed", spec.seed);
        (void)read_json_u32(item, "width", spec.width);
        (void)read_json_u32(item, "height", spec.height);
        (void)read_json_u32(item, "frames", spec.frames);
        (void)read_json_string(item, "backend", spec.backend);
        (void)read_json_bool(item, "enable_ui_overlay", spec.enable_ui_overlay);
        (void)read_json_bool(item, "enable_nextgen", spec.enable_nextgen);
        (void)read_json_string(item, "golden_path", spec.golden_path);
        (void)read_json_string(item, "vulkan_golden_path", spec.vulkan_golden_path);
        (void)read_json_string(item, "opengl_golden_path", spec.opengl_golden_path);

        if (spec.width == 0u || spec.height == 0u) {
            return std::unexpected(make_error(
                ErrorCode::ParseError, "Golden case '" + spec.name + "' has zero dimensions"));
        }
        spec.frames = std::max<uint32_t>(spec.frames, 1u);

        if (const auto* cam_v = item.find("camera"); cam_v && cam_v->is_object()) {
            GoldenCameraOverride cam{};
            (void)read_json_float3(*cam_v, "pos", cam.pos);
            (void)read_json_float3(*cam_v, "look_at", cam.look_at);
            double d = 0.0;
            if (read_json_double(*cam_v, "fov", d)) cam.fov = static_cast<float>(d);
            if (read_json_double(*cam_v, "near", d)) cam.near_z = static_cast<float>(d);
            if (read_json_double(*cam_v, "far", d)) cam.far_z = static_cast<float>(d);
            spec.camera = cam;
        }

        // Support both flat top-level thresholds and nested threshold objects
        spec.thresholds = parse_thresholds(item, spec.thresholds);
        if (const auto* tv = item.find("thresholds"); tv && tv->is_object()) {
            spec.thresholds = parse_thresholds(*tv, spec.thresholds);
        }
        if (const auto* vtv = item.find("vulkan_thresholds"); vtv && vtv->is_object()) {
            spec.vulkan_thresholds = parse_thresholds(*vtv, spec.vulkan_thresholds);
        }
        if (const auto* gtv = item.find("gpu_thresholds"); gtv && gtv->is_object()) {
            spec.gpu_thresholds = parse_thresholds(*gtv, spec.gpu_thresholds);
        }

        if (const auto* rois_v = item.find("rois"); rois_v && rois_v->is_array()) {
            for (const scene::JsonValue& rv : rois_v->array_val) {
                if (!rv.is_object()) continue;
                RoiRect r{};
                (void)read_json_string(rv, "name", r.name);
                (void)read_json_u32(rv, "x", r.x);
                (void)read_json_u32(rv, "y", r.y);
                (void)read_json_u32(rv, "width", r.width);
                (void)read_json_u32(rv, "height", r.height);
                (void)read_json_double(rv, "min_psnr_db", r.min_psnr_db);
                (void)read_json_double(rv, "min_ssim", r.min_ssim);
                (void)read_json_double(rv, "max_rmse", r.max_rmse);
                double md = -1.0;
                if (read_json_double(rv, "max_channel_delta", md)) {
                    r.max_channel_delta = static_cast<int32_t>(md);
                }
                spec.rois.push_back(std::move(r));
            }
        }

        m.cases.push_back(std::move(spec));
    }

    return m;
}

Status save_golden_manifest(const std::filesystem::path& path, const GoldenManifest& manifest) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("version", manifest.version);
    root.set("description", manifest.description);

    scene::JsonValue cases_arr = scene::JsonValue::make_array();
    for (const GoldenCaseSpec& spec : manifest.cases) {
        scene::JsonValue c = scene::JsonValue::make_object();
        c.set("name", spec.name);
        c.set("scene_type", spec.scene_type);
        if (!spec.scene_id.empty()) c.set("scene_id", spec.scene_id);
        if (!spec.scene_path.empty()) c.set("scene_path", spec.scene_path);
        c.set("seed", spec.seed);
        c.set("width", spec.width);
        c.set("height", spec.height);
        c.set("frames", spec.frames);
        c.set("backend", spec.backend);
        c.set("enable_ui_overlay", spec.enable_ui_overlay);
        c.set("enable_nextgen", spec.enable_nextgen);
        c.set("golden_path", spec.golden_path);
        if (!spec.vulkan_golden_path.empty()) c.set("vulkan_golden_path", spec.vulkan_golden_path);
        if (!spec.opengl_golden_path.empty()) c.set("opengl_golden_path", spec.opengl_golden_path);
        c.set("min_psnr_db", spec.thresholds.min_psnr_db);
        c.set("min_ssim", spec.thresholds.min_ssim);
        c.set("max_rmse", spec.thresholds.max_rmse);
        c.set("max_channel_delta", spec.thresholds.max_channel_delta);
        if (spec.camera.has_value()) {
            scene::JsonValue cam = scene::JsonValue::make_object();
            cam.set("pos", float3_to_json(spec.camera->pos));
            cam.set("look_at", float3_to_json(spec.camera->look_at));
            cam.set("fov", static_cast<double>(spec.camera->fov));
            cam.set("near", static_cast<double>(spec.camera->near_z));
            cam.set("far", static_cast<double>(spec.camera->far_z));
            c.set("camera", std::move(cam));
        }
        c.set("thresholds", thresholds_to_json(spec.thresholds));
        c.set("vulkan_thresholds", thresholds_to_json(spec.vulkan_thresholds));
        c.set("gpu_thresholds", thresholds_to_json(spec.gpu_thresholds));
        if (!spec.rois.empty()) {
            scene::JsonValue rois = scene::JsonValue::make_array();
            for (const RoiRect& r : spec.rois) {
                scene::JsonValue rj = scene::JsonValue::make_object();
                rj.set("name", r.name);
                rj.set("x", r.x);
                rj.set("y", r.y);
                rj.set("width", r.width);
                rj.set("height", r.height);
                if (r.min_psnr_db >= 0.0) rj.set("min_psnr_db", r.min_psnr_db);
                if (r.min_ssim >= 0.0) rj.set("min_ssim", r.min_ssim);
                if (r.max_rmse >= 0.0) rj.set("max_rmse", r.max_rmse);
                if (r.max_channel_delta >= 0) rj.set("max_channel_delta", r.max_channel_delta);
                rois.push_back(std::move(rj));
            }
            c.set("rois", std::move(rois));
        }
        cases_arr.push_back(std::move(c));
    }
    root.set("cases", std::move(cases_arr));

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open golden manifest output path: " + path.string()));
    }
    const std::string text = scene::dump_json(root, 2) + "\n";
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed writing golden manifest: " + path.string()));
    }
    return {};
}

scene::JsonValue visual_report_to_json(const VisualTestReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("manifest_path", report.manifest_path);
    root.set("backend", report.backend);
    root.set("sync_validation_requested", report.sync_validation_requested);
    root.set("update_golden", report.update_golden);
    root.set("total_cases", report.total_cases);
    root.set("passed_cases", report.passed_cases);
    root.set("failed_cases", report.failed_cases);
    root.set("total_vk_validation_errors", report.total_vk_validation_errors);
    root.set("total_vk_sync_errors", report.total_vk_sync_errors);
    root.set("leaked_bytes_after_teardown", report.leaked_bytes_after_teardown);
    root.set("passed", report.passed);

    scene::JsonValue cases = scene::JsonValue::make_array();
    for (const VisualCaseResult& cr : report.cases) {
        scene::JsonValue cj = scene::JsonValue::make_object();
        cj.set("name", cr.name);
        cj.set("backend", cr.backend);
        cj.set("width", cr.width);
        cj.set("height", cr.height);
        cj.set("psnr_db", safe_json_psnr(cr.metrics.psnr_db));
        cj.set("exact_match", std::isinf(cr.metrics.psnr_db) && cr.metrics.psnr_db > 0.0);
        cj.set("ssim", safe_json_double(cr.metrics.ssim));
        cj.set("rmse", safe_json_double(cr.metrics.rmse));
        cj.set("mae", safe_json_double(cr.metrics.mae));
        cj.set("max_channel_delta", static_cast<uint32_t>(cr.metrics.max_channel_delta));
        cj.set("outlier_pixel_fraction", safe_json_double(cr.metrics.outlier_pixel_fraction));
        cj.set("mean_luma_actual", safe_json_double(cr.metrics.mean_luma_actual));
        cj.set("mean_luma_golden", safe_json_double(cr.metrics.mean_luma_golden));
        cj.set("vk_validation_errors", cr.vk_validation_errors);
        cj.set("vk_sync_errors", cr.vk_sync_errors);
        cj.set("vk_validation_warnings", cr.vk_validation_warnings);
        cj.set("vk_validation_enabled", cr.vk_validation_enabled);
        cj.set("vk_sync_validation_enabled", cr.vk_sync_validation_enabled);
        cj.set("self_consistency_checked", cr.self_consistency_checked);
        cj.set("self_consistency_passed", cr.self_consistency_passed);
        if (cr.self_consistency_checked) {
            cj.set("self_consistency_psnr_db", safe_json_psnr(cr.self_consistency_metrics.psnr_db));
            cj.set("self_consistency_ssim", safe_json_double(cr.self_consistency_metrics.ssim));
        }
        cj.set("updated_golden", cr.updated_golden);
        cj.set("passed", cr.passed);
        cj.set("diff_path", cr.diff_path);
        cj.set("actual_path", cr.actual_path);
        cj.set("golden_path", cr.golden_path);
        cj.set("heatmap_path", cr.heatmap_path);

        scene::JsonValue rois = scene::JsonValue::make_array();
        for (const RoiEvalResult& rr : cr.roi_results) {
            scene::JsonValue rj = scene::JsonValue::make_object();
            rj.set("name", rr.name);
            rj.set("x", rr.rect.x);
            rj.set("y", rr.rect.y);
            rj.set("width", rr.rect.width);
            rj.set("height", rr.rect.height);
            rj.set("psnr_db", safe_json_psnr(rr.metrics.psnr_db));
            rj.set("ssim", safe_json_double(rr.metrics.ssim));
            rj.set("rmse", safe_json_double(rr.metrics.rmse));
            rj.set("max_channel_delta", static_cast<uint32_t>(rr.metrics.max_channel_delta));
            rj.set("passed", rr.passed);
            rj.set("failure_reason", rr.failure_reason);
            rois.push_back(std::move(rj));
        }
        cj.set("rois", std::move(rois));

        scene::JsonValue fails = scene::JsonValue::make_array();
        for (const std::string& r : cr.failure_reasons) {
            fails.push_back(r);
        }
        cj.set("failure_reasons", std::move(fails));
        cases.push_back(std::move(cj));
    }
    root.set("cases", std::move(cases));
    return root;
}

std::string format_visual_report_json(const VisualTestReport& report, int indent) {
    return scene::dump_json(visual_report_to_json(report), indent);
}

Status write_visual_report_json(const std::filesystem::path& path,
                                const VisualTestReport& report) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open visual JSON report path: " + path.string()));
    }
    const std::string text = format_visual_report_json(report, 2) + "\n";
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed writing visual JSON report: " + path.string()));
    }
    return {};
}

Result<scene::SceneDocument> build_golden_scene_document(
    std::string_view scene_id,
    uint64_t seed,
    const std::optional<GoldenCameraOverride>& camera_override) {
    scene::SceneDocument doc{};
    doc.schema_version = scene::kCurrentSceneSchemaVersion;

    if (scene_id == "pbr_materials_shadows") {
        doc.name = "Golden_PBR_Materials_Shadows";
        doc.settings.ambient = Float3{0.12f, 0.14f, 0.18f};

        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = Float3{0.0f, 3.6f, 8.2f};
        cam.look_at = Float3{0.0f, 1.0f, 0.0f};
        cam.fov = 48.0f;
        cam.near_z = 0.1f;
        cam.far_z = 120.0f;
        cam.primary = true;
        doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = Float3{-0.55f, -1.0f, -0.45f};
        sun.color = Float3{1.0f, 0.96f, 0.88f};
        sun.intensity = 3.2f;
        sun.cast_shadows = true;
        doc.lights.push_back(sun);

        // Checkerboard ground plane
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.92f, 0.94f, 0.96f, 1.0f};
            m.metallic = 0.04f;
            m.roughness = 0.56f;
            m.albedo_tex = "tex://checker";
            doc.entities.push_back(make_mesh_entity(
                "CheckerFloor", {0.0f, 0.0f, 0.0f}, {16.0f, 1.0f, 16.0f}, "proc://plane", m));
        }
        // Back architectural wall catching shadows
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.44f, 0.48f, 0.56f, 1.0f};
            m.metallic = 0.06f;
            m.roughness = 0.68f;
            doc.entities.push_back(make_mesh_entity(
                "ShadowBackdropWall", {0.0f, 1.9f, -3.4f}, {8.5f, 3.8f, 0.5f}, "proc://cube", m));
        }
        // Matte terracotta sphere
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.84f, 0.28f, 0.18f, 1.0f};
            m.metallic = 0.04f;
            m.roughness = 0.78f;
            doc.entities.push_back(make_mesh_entity(
                "TerracottaSphere", {-2.5f, 0.95f, 0.2f}, {1.85f, 1.85f, 1.85f}, "proc://sphere", m));
        }
        // Polished gold metallic sphere
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.98f, 0.78f, 0.24f, 1.0f};
            m.metallic = 0.92f;
            m.roughness = 0.18f;
            doc.entities.push_back(make_mesh_entity(
                "GoldSphere", {-0.75f, 0.95f, -0.35f}, {1.85f, 1.85f, 1.85f}, "proc://sphere", m));
        }
        // Brushed cobalt rotated monolith cube
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.18f, 0.46f, 0.90f, 1.0f};
            m.metallic = 0.62f;
            m.roughness = 0.30f;
            doc.entities.push_back(make_mesh_entity(
                "CobaltPillar", {0.95f, 1.0f, 0.15f}, {1.35f, 2.0f, 1.35f}, "proc://cube", m, {0.0f, 28.0f, 0.0f}));
        }
        // Satin emerald sphere
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.16f, 0.74f, 0.38f, 1.0f};
            m.metallic = 0.12f;
            m.roughness = 0.26f;
            doc.entities.push_back(make_mesh_entity(
                "EmeraldSphere", {2.65f, 0.95f, -0.15f}, {1.85f, 1.85f, 1.85f}, "proc://sphere", m));
        }
    } else if (scene_id == "clustered_lights_emissive_glass") {
        doc.name = "Golden_Clustered_Lights_Emissive_Glass";
        doc.settings.ambient = Float3{0.05f, 0.06f, 0.10f};

        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = Float3{0.0f, 2.9f, 8.6f};
        cam.look_at = Float3{0.0f, 1.35f, -0.4f};
        cam.fov = 50.0f;
        cam.near_z = 0.1f;
        cam.far_z = 120.0f;
        cam.primary = true;
        doc.cameras.push_back(cam);

        scene::SceneLight moon{};
        moon.name = "MoonKey";
        moon.type = "directional";
        moon.dir = Float3{0.25f, -1.0f, -0.35f};
        moon.color = Float3{0.58f, 0.70f, 0.96f};
        moon.intensity = 0.65f;
        moon.cast_shadows = true;
        doc.lights.push_back(moon);

        scene::SceneLight warm_pt{};
        warm_pt.name = "WarmBeaconLight";
        warm_pt.type = "point";
        warm_pt.pos = Float3{-3.0f, 2.4f, 1.4f};
        warm_pt.color = Float3{1.0f, 0.44f, 0.12f};
        warm_pt.intensity = 20.0f;
        warm_pt.range = 15.0f;
        warm_pt.cast_shadows = false;
        doc.lights.push_back(warm_pt);

        scene::SceneLight cyan_pt{};
        cyan_pt.name = "CyanBeaconLight";
        cyan_pt.type = "point";
        cyan_pt.pos = Float3{3.0f, 2.4f, 1.4f};
        cyan_pt.color = Float3{0.12f, 0.84f, 1.0f};
        cyan_pt.intensity = 20.0f;
        cyan_pt.range = 15.0f;
        cyan_pt.cast_shadows = false;
        doc.lights.push_back(cyan_pt);

        scene::SceneLight spot{};
        spot.name = "EmeraldSpot";
        spot.type = "spot";
        spot.pos = Float3{0.0f, 5.2f, 1.2f};
        spot.dir = Float3{0.0f, -0.92f, -0.39f};
        spot.color = Float3{0.24f, 1.0f, 0.48f};
        spot.intensity = 24.0f;
        spot.range = 16.0f;
        spot.inner_cone_deg = 14.0f;
        spot.outer_cone_deg = 34.0f;
        spot.cast_shadows = false;
        doc.lights.push_back(spot);

        // Dark gallery floor & back chamber wall
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.24f, 0.26f, 0.30f, 1.0f};
            m.metallic = 0.08f;
            m.roughness = 0.52f;
            doc.entities.push_back(make_mesh_entity(
                "GalleryFloor", {0.0f, 0.0f, 0.0f}, {16.0f, 1.0f, 16.0f}, "proc://plane", m));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.34f, 0.36f, 0.42f, 1.0f};
            m.metallic = 0.05f;
            m.roughness = 0.72f;
            doc.entities.push_back(make_mesh_entity(
                "GalleryBackWall", {0.0f, 2.2f, -3.5f}, {11.0f, 4.4f, 0.5f}, "proc://cube", m));
        }
        // Glowing warm & cyan emissive orbs on pedestals
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{1.0f, 0.52f, 0.14f, 1.0f};
            m.roughness = 0.25f;
            m.emissive = 2.6f;
            doc.entities.push_back(make_mesh_entity(
                "AmberEmissiveOrb", {-2.8f, 1.4f, -0.8f}, {1.35f, 1.35f, 1.35f}, "proc://sphere", m));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.14f, 0.86f, 1.0f, 1.0f};
            m.roughness = 0.25f;
            m.emissive = 2.6f;
            doc.entities.push_back(make_mesh_entity(
                "CyanEmissiveOrb", {2.8f, 1.4f, -0.8f}, {1.35f, 1.35f, 1.35f}, "proc://sphere", m));
        }
        // Center illuminated marble plinth
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.86f, 0.88f, 0.92f, 1.0f};
            m.metallic = 0.12f;
            m.roughness = 0.36f;
            doc.entities.push_back(make_mesh_entity(
                "CenterMarblePillar", {0.0f, 1.25f, -1.2f}, {1.4f, 2.5f, 1.4f}, "proc://cube", m, {0.0f, 22.0f, 0.0f}));
        }
        // Translucent tinted glass panels (AlphaMode::Blend == 2)
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.22f, 0.74f, 1.0f, 0.42f};
            m.metallic = 0.10f;
            m.roughness = 0.10f;
            m.alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend);
            doc.entities.push_back(make_mesh_entity(
                "AzureGlassPane", {-1.1f, 1.45f, 2.1f}, {2.4f, 2.5f, 0.12f}, "proc://cube", m));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{1.0f, 0.26f, 0.44f, 0.42f};
            m.metallic = 0.10f;
            m.roughness = 0.10f;
            m.alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend);
            doc.entities.push_back(make_mesh_entity(
                "RubyGlassPane", {1.5f, 1.45f, 2.3f}, {2.0f, 2.3f, 0.12f}, "proc://cube", m));
        }
    } else if (scene_id == "terrain_foliage") {
        doc.name = "Golden_Terrain_Foliage";
        doc.settings.ambient = Float3{0.14f, 0.18f, 0.24f};
        doc.settings.fog_density = 0.012f;
        doc.settings.fog_height_falloff = 0.14f;
        doc.settings.fog_start = 10.0f;
        doc.settings.fog_color = Float3{0.56f, 0.68f, 0.86f};

        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = Float3{0.0f, 9.5f, 21.0f};
        cam.look_at = Float3{0.0f, 3.2f, -4.0f};
        cam.fov = 52.0f;
        cam.near_z = 0.1f;
        cam.far_z = 220.0f;
        cam.primary = true;
        doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = Float3{-0.45f, -1.0f, -0.35f};
        sun.color = Float3{1.0f, 0.95f, 0.86f};
        sun.intensity = 3.1f;
        sun.cast_shadows = true;
        doc.lights.push_back(sun);

        scene::SceneEntity terrain_ent{};
        terrain_ent.name = "AlpineTerrain";
        terrain_ent.pos = Float3{0.0f, 0.0f, -4.0f};

        scene::SceneTerrain terr{};
        terr.width = 65u;
        terr.depth = 65u;
        terr.world_size_x = 64.0f;
        terr.world_size_z = 64.0f;
        terr.height_scale = 10.5f;
        terr.procedural_seed = static_cast<uint32_t>(seed != 0ULL ? seed : 9031ULL);
        terr.procedural_octaves = 5u;
        terr.procedural_frequency = 0.045f;
        terr.procedural_lacunarity = 2.05f;
        terr.procedural_gain = 0.50f;
        terr.procedural_ridge = 0.35f;
        terr.flat_center_radius = 6.5f;
        terr.flat_center_blend = 6.5f;
        terr.flat_center_height = 0.6f;
        terr.rock_slope_deg = 24.0f;
        terr.snow_height_frac = 0.80f;
        terr.dirt_height_frac = 0.34f;
        terr.layer_albedo = {
            Float3{0.18f, 0.48f, 0.16f},
            Float3{0.48f, 0.34f, 0.20f},
            Float3{0.42f, 0.44f, 0.48f},
            Float3{0.92f, 0.95f, 0.99f}
        };
        terr.enable_collider = false;

        scene::SceneFoliage fol{};
        fol.visible = true;
        fol.cast_shadows = true;
        fol.global_wind_strength = 0.0f; // deterministic static pose for golden comparison
        {
            scene::SceneFoliageLayer grass{};
            grass.name = "MeadowGrass";
            grass.mesh = "proc://grass_tuft";
            grass.albedo = Float4{0.22f, 0.56f, 0.18f, 1.0f};
            grass.min_spacing = 1.6f;
            grass.splat_layer = 0;
            grass.min_splat_weight = 0.25f;
            grass.wind_strength = 0.0f;
            grass.seed = static_cast<uint32_t>(terr.procedural_seed + 11u);
            grass.max_instances = 1024u;
            fol.layers.push_back(std::move(grass));

            scene::SceneFoliageLayer pines{};
            pines.name = "AlpinePines";
            pines.mesh = "proc://pine_tree";
            pines.albedo = Float4{0.14f, 0.38f, 0.16f, 1.0f};
            pines.min_spacing = 4.5f;
            pines.splat_layer = 0;
            pines.min_splat_weight = 0.20f;
            pines.wind_strength = 0.0f;
            pines.seed = static_cast<uint32_t>(terr.procedural_seed + 23u);
            pines.max_instances = 256u;
            fol.layers.push_back(std::move(pines));
        }

        // Sample procedural heightfield to place deterministic hero trees visible across ALL backends
        ecs::TerrainComponent tc_sample{};
        tc_sample.width = terr.width;
        tc_sample.depth = terr.depth;
        tc_sample.world_size_x = terr.world_size_x;
        tc_sample.world_size_z = terr.world_size_z;
        tc_sample.height_scale = terr.height_scale;
        tc_sample.procedural_seed = terr.procedural_seed;
        tc_sample.procedural_octaves = terr.procedural_octaves;
        tc_sample.procedural_frequency = terr.procedural_frequency;
        tc_sample.procedural_lacunarity = terr.procedural_lacunarity;
        tc_sample.procedural_gain = terr.procedural_gain;
        tc_sample.procedural_ridge = terr.procedural_ridge;
        tc_sample.flat_center_radius = terr.flat_center_radius;
        tc_sample.flat_center_blend = terr.flat_center_blend;
        tc_sample.flat_center_height = terr.flat_center_height;
        auto td = terrain::terrain_data_from_component(tc_sample);

        terrain_ent.terrain = std::move(terr);
        terrain_ent.foliage = std::move(fol);
        doc.entities.push_back(std::move(terrain_ent));

        struct TreePlacement {
            const char* name;
            float x;
            float z;
            float scale;
            bool is_shrub;
        };
        static constexpr std::array<TreePlacement, 7> kTrees = {{
            {"HeroPine_NW", -7.5f, -3.5f, 1.85f, false},
            {"HeroPine_N",  -2.2f, -6.5f, 2.10f, false},
            {"HeroPine_NE",  6.8f, -4.2f, 1.95f, false},
            {"HeroPine_W",  -5.4f,  3.2f, 1.65f, false},
            {"HeroPine_E",   5.8f,  2.6f, 1.75f, false},
            {"HeroShrub_1", -1.8f,  4.4f, 1.30f, true},
            {"HeroShrub_2",  2.4f,  3.8f, 1.25f, true},
        }};
        for (const TreePlacement& tp : kTrees) {
            float y = 0.5f;
            if (td && td->is_valid()) {
                y = td->sample_height_local(tp.x, tp.z - (-4.0f));
            }
            scene::SceneMaterial m{};
            m.albedo = tp.is_shrub ? Float4{0.28f, 0.52f, 0.18f, 1.0f} : Float4{0.14f, 0.40f, 0.16f, 1.0f};
            m.roughness = 0.80f;
            m.metallic = 0.0f;
            doc.entities.push_back(make_mesh_entity(
                tp.name,
                Float3{tp.x, y, tp.z},
                Float3{tp.scale, tp.scale, tp.scale},
                tp.is_shrub ? "proc://shrub" : "proc://pine_tree",
                m));
        }
    } else if (scene_id == "ui_overlay") {
        doc.name = "Golden_UI_Overlay";
        doc.settings.ambient = Float3{0.10f, 0.13f, 0.19f};

        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = Float3{0.0f, 3.2f, 7.6f};
        cam.look_at = Float3{0.0f, 1.1f, 0.0f};
        cam.fov = 48.0f;
        cam.near_z = 0.1f;
        cam.far_z = 120.0f;
        cam.primary = true;
        doc.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = Float3{-0.40f, -1.0f, -0.35f};
        sun.color = Float3{1.0f, 0.96f, 0.92f};
        sun.intensity = 2.8f;
        sun.cast_shadows = true;
        doc.lights.push_back(sun);

        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.26f, 0.30f, 0.38f, 1.0f};
            m.roughness = 0.58f;
            m.albedo_tex = "tex://checker";
            doc.entities.push_back(make_mesh_entity(
                "BackdropFloor", {0.0f, 0.0f, 0.0f}, {14.0f, 1.0f, 14.0f}, "proc://plane", m));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.20f, 0.82f, 1.0f, 1.0f};
            m.metallic = 0.45f;
            m.roughness = 0.22f;
            m.emissive = 0.55f;
            doc.entities.push_back(make_mesh_entity(
                "CenterOrb", {0.0f, 1.1f, 0.0f}, {1.8f, 1.8f, 1.8f}, "proc://sphere", m));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.88f, 0.48f, 0.18f, 1.0f};
            m.metallic = 0.30f;
            m.roughness = 0.38f;
            doc.entities.push_back(make_mesh_entity(
                "LeftColumn", {-2.4f, 0.9f, -0.8f}, {1.1f, 1.8f, 1.1f}, "proc://cube", m, {0.0f, 18.0f, 0.0f}));
        }
        {
            scene::SceneMaterial m{};
            m.albedo = Float4{0.34f, 0.64f, 0.94f, 1.0f};
            m.metallic = 0.30f;
            m.roughness = 0.38f;
            doc.entities.push_back(make_mesh_entity(
                "RightColumn", {2.4f, 0.9f, -0.8f}, {1.1f, 1.8f, 1.1f}, "proc://cube", m, {0.0f, -18.0f, 0.0f}));
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Unknown procedural golden scene_id: '" + std::string(scene_id) + "'"));
    }

    apply_camera_override(doc, camera_override);
    return doc;
}

Status resolve_golden_case_scene(const GoldenCaseSpec& spec,
                                 const std::filesystem::path& manifest_dir,
                                 scene::SceneDocument& out_doc,
                                 std::filesystem::path& out_base_dir) {
    if (spec.scene_type == "file" || (!spec.scene_path.empty() && spec.scene_id.empty())) {
        std::filesystem::path candidate(spec.scene_path);
        std::error_code ec;
        if (candidate.is_relative()) {
            // Search: cwd -> manifest_dir -> manifest_dir/.. -> manifest_dir/../..
            if (!std::filesystem::exists(candidate, ec)) {
                std::filesystem::path probe = manifest_dir;
                for (int up = 0; up < 5 && !probe.empty(); ++up) {
                    const std::filesystem::path joined = probe / candidate;
                    if (std::filesystem::exists(joined, ec)) {
                        candidate = joined;
                        break;
                    }
                    if (probe == probe.parent_path()) break;
                    probe = probe.parent_path();
                }
            }
        }
        auto loaded = scene::load_stscene(candidate);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        out_doc = std::move(*loaded);
        apply_camera_override(out_doc, spec.camera);
        out_base_dir = candidate.parent_path();
        return {};
    }

    const std::string_view sid = !spec.scene_id.empty() ? std::string_view(spec.scene_id)
                                                        : std::string_view(spec.name);
    auto built = build_golden_scene_document(sid, spec.seed, spec.camera);
    if (!built) {
        return std::unexpected(built.error());
    }
    out_doc = std::move(*built);
    out_base_dir = manifest_dir;
    return {};
}

} // namespace stratum::test
