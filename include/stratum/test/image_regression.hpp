#pragma once

#include "stratum/core/error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::test {

struct PpmImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;
};

struct ImageCompareMetrics {
    bool dimensions_match = false;
    uint32_t actual_width = 0;
    uint32_t actual_height = 0;
    uint32_t reference_width = 0;
    uint32_t reference_height = 0;
    double mae = 0.0;
    double mse = 0.0;
    double psnr_db = 0.0;
    double ssim = 0.0;
    uint8_t max_channel_diff = 0;
    double pct_pixels_over_threshold = 0.0;
};

struct ImageRegressionThresholds {
    double min_ssim = 0.99;
    double min_psnr_db = 35.0;
    double max_mae = 2.0;
    uint8_t channel_threshold = 2u;
    double max_pct_pixels_over_threshold = 1.0;
};

namespace detail {

inline bool read_ppm_token(std::ifstream& ifs, std::string& out) {
    out.clear();
    char ch = 0;
    while (ifs.get(ch)) {
        if (ch == '#') {
            while (ifs.get(ch) && ch != '\n') {}
            continue;
        }
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
            out.push_back(ch);
            break;
        }
    }
    if (out.empty()) {
        return false;
    }
    while (ifs.peek() != std::ifstream::traits_type::eof()) {
        const int next = ifs.peek();
        if (next == ' ' || next == '\t' || next == '\r' || next == '\n' || next == '#') {
            break;
        }
        ifs.get(ch);
        out.push_back(ch);
    }
    return true;
}

inline double pixel_luma(const uint8_t* rgb) noexcept {
    return 0.299 * static_cast<double>(rgb[0]) +
           0.587 * static_cast<double>(rgb[1]) +
           0.114 * static_cast<double>(rgb[2]);
}

inline bool is_update_golden_enabled() noexcept {
    const char* v = std::getenv("STRATUM_UPDATE_GOLDEN");
    if (!v || v[0] == '\0') {
        return false;
    }
    const std::string_view sv(v);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "ON" || sv == "on";
}

} // namespace detail

[[nodiscard]] inline Result<PpmImage> load_ppm(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open PPM file: " + path.string()));
    }

    std::string magic, tok_w, tok_h, tok_max;
    if (!detail::read_ppm_token(ifs, magic) ||
        !detail::read_ppm_token(ifs, tok_w) ||
        !detail::read_ppm_token(ifs, tok_h) ||
        !detail::read_ppm_token(ifs, tok_max)) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid PPM header: " + path.string()));
    }
    if (magic != "P6") {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Unsupported PPM magic '" + magic + "' (expected P6)"));
    }

    // Consume the single whitespace separator after maxval per Netpbm P6 specification
    char sep = 0;
    if (!ifs.get(sep) || (sep != ' ' && sep != '\t' && sep != '\r' && sep != '\n')) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Missing whitespace separator after PPM header"));
    }

    auto parse_strict_u64 = [](const std::string& tok, uint64_t& out) noexcept -> bool {
        if (tok.empty()) return false;
        uint64_t v = 0ULL;
        for (char c : tok) {
            if (c < '0' || c > '9') return false;
            const uint64_t digit = static_cast<uint64_t>(c - '0');
            if (v > (UINT64_MAX - digit) / 10ULL) return false;
            v = v * 10ULL + digit;
        }
        out = v;
        return true;
    };

    uint64_t w = 0, h = 0, maxval = 0;
    if (!parse_strict_u64(tok_w, w) ||
        !parse_strict_u64(tok_h, h) ||
        !parse_strict_u64(tok_max, maxval)) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid numeric dimensions in PPM header"));
    }

    constexpr uint64_t kMaxPpmDim = 16384ULL;
    constexpr uint64_t kMaxPpmRgbaBytes = 256ULL * 1024ULL * 1024ULL;
    if (w == 0 || h == 0 || w > kMaxPpmDim || h > kMaxPpmDim || maxval != 255u) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid PPM dimensions or maxval (expected 255)"));
    }
    if (w * h > kMaxPpmRgbaBytes / 4ULL) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "PPM image exceeds 256 MiB pixel budget"));
    }

    const size_t expected_bytes = static_cast<size_t>(w * h * 3ULL);
    const std::streampos data_pos = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    const std::streampos end_pos = ifs.tellg();
    if (data_pos < 0 || end_pos < data_pos ||
        static_cast<uint64_t>(end_pos - data_pos) < static_cast<uint64_t>(expected_bytes)) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Truncated PPM pixel payload: " + path.string()));
    }
    ifs.seekg(data_pos, std::ios::beg);

    PpmImage img{};
    img.width = static_cast<uint32_t>(w);
    img.height = static_cast<uint32_t>(h);
    img.rgb.resize(expected_bytes);

    ifs.read(reinterpret_cast<char*>(img.rgb.data()), static_cast<std::streamsize>(expected_bytes));
    if (static_cast<size_t>(ifs.gcount()) != expected_bytes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Truncated PPM pixel payload: " + path.string()));
    }
    return img;
}

[[nodiscard]] inline Status save_ppm(const std::filesystem::path& path, const PpmImage& img) {
    if (img.width == 0 || img.height == 0 ||
        img.rgb.size() != static_cast<size_t>(img.width) * img.height * 3u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid PpmImage payload"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open PPM output path: " + path.string()));
    }
    const std::string hdr = std::format("P6\n{} {}\n255\n", img.width, img.height);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    ofs.write(reinterpret_cast<const char*>(img.rgb.data()),
              static_cast<std::streamsize>(img.rgb.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed writing PPM file: " + path.string()));
    }
    return {};
}

[[nodiscard]] inline ImageCompareMetrics compare_images(const PpmImage& actual,
                                                        const PpmImage& reference,
                                                        uint8_t channel_threshold = 2u) noexcept {
    ImageCompareMetrics m{};
    m.actual_width = actual.width;
    m.actual_height = actual.height;
    m.reference_width = reference.width;
    m.reference_height = reference.height;

    if (actual.width == 0 || actual.height == 0 ||
        actual.width != reference.width || actual.height != reference.height ||
        actual.rgb.size() != reference.rgb.size()) {
        m.dimensions_match = false;
        return m;
    }

    m.dimensions_match = true;
    const size_t pixel_count = static_cast<size_t>(actual.width) * actual.height;
    const size_t sample_count = pixel_count * 3u;

    uint64_t sum_abs = 0;
    uint64_t sum_sq = 0;
    uint8_t max_diff = 0;
    size_t pixels_over = 0;

    for (size_t p = 0; p < pixel_count; ++p) {
        const size_t o = p * 3u;
        uint8_t pixel_max = 0;
        for (size_t c = 0; c < 3u; ++c) {
            const int d = std::abs(static_cast<int>(actual.rgb[o + c]) -
                                   static_cast<int>(reference.rgb[o + c]));
            const auto du = static_cast<uint8_t>(d);
            sum_abs += static_cast<uint64_t>(du);
            sum_sq += static_cast<uint64_t>(du) * static_cast<uint64_t>(du);
            pixel_max = std::max(pixel_max, du);
        }
        max_diff = std::max(max_diff, pixel_max);
        if (pixel_max > channel_threshold) {
            ++pixels_over;
        }
    }

    m.mae = static_cast<double>(sum_abs) / static_cast<double>(sample_count);
    m.mse = static_cast<double>(sum_sq) / static_cast<double>(sample_count);
    m.max_channel_diff = max_diff;
    m.pct_pixels_over_threshold =
        (static_cast<double>(pixels_over) * 100.0) / static_cast<double>(pixel_count);
    m.psnr_db = (m.mse == 0.0)
        ? std::numeric_limits<double>::infinity()
        : (10.0 * std::log10((255.0 * 255.0) / m.mse));

    // Standard 8x8 luminance block SSIM (Wang et al. 2004 constants C1, C2)
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr uint32_t kBlock = 8u;

    double ssim_sum = 0.0;
    uint64_t block_count = 0;

    for (uint32_t by = 0; by < actual.height; by += kBlock) {
        const uint32_t y_end = std::min(by + kBlock, actual.height);
        for (uint32_t bx = 0; bx < actual.width; bx += kBlock) {
            const uint32_t x_end = std::min(bx + kBlock, actual.width);
            const uint32_t n = (y_end - by) * (x_end - bx);
            double sum_x = 0.0;
            double sum_y = 0.0;
            for (uint32_t y = by; y < y_end; ++y) {
                for (uint32_t x = bx; x < x_end; ++x) {
                    const size_t o = (static_cast<size_t>(y) * actual.width + x) * 3u;
                    sum_x += detail::pixel_luma(&actual.rgb[o]);
                    sum_y += detail::pixel_luma(&reference.rgb[o]);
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
                    const size_t o = (static_cast<size_t>(y) * actual.width + x) * 3u;
                    const double dx = detail::pixel_luma(&actual.rgb[o]) - mu_x;
                    const double dy = detail::pixel_luma(&reference.rgb[o]) - mu_y;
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

    m.ssim = (block_count > 0) ? (ssim_sum / static_cast<double>(block_count)) : 0.0;
    if (sum_abs == 0) {
        m.ssim = 1.0;
    }
    return m;
}

[[nodiscard]] inline Result<ImageCompareMetrics> compare_ppm(
    const std::filesystem::path& actual_path,
    const std::filesystem::path& reference_path,
    uint8_t channel_threshold = 2u) {
    auto a = load_ppm(actual_path);
    if (!a) {
        return std::unexpected(a.error());
    }
    auto r = load_ppm(reference_path);
    if (!r) {
        return std::unexpected(r.error());
    }
    return compare_images(*a, *r, channel_threshold);
}

[[nodiscard]] inline Status write_diff_ppm(const std::filesystem::path& out_path,
                                           const PpmImage& actual,
                                           const PpmImage& reference,
                                           uint32_t amplify = 4u) {
    if (actual.width == 0 || actual.height == 0 ||
        actual.width != reference.width || actual.height != reference.height) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument, "Cannot write visual diff PPM for mismatched image sizes"));
    }

    PpmImage diff{};
    diff.width = actual.width;
    diff.height = actual.height;
    diff.rgb.resize(actual.rgb.size(), 0u);

    const uint32_t gain = std::max<uint32_t>(amplify, 1u);
    const size_t pixel_count = static_cast<size_t>(actual.width) * actual.height;
    for (size_t p = 0; p < pixel_count; ++p) {
        const size_t o = p * 3u;
        const uint32_t dr = static_cast<uint32_t>(
            std::abs(static_cast<int>(actual.rgb[o]) - static_cast<int>(reference.rgb[o])));
        const uint32_t dg = static_cast<uint32_t>(
            std::abs(static_cast<int>(actual.rgb[o + 1]) - static_cast<int>(reference.rgb[o + 1])));
        const uint32_t db = static_cast<uint32_t>(
            std::abs(static_cast<int>(actual.rgb[o + 2]) - static_cast<int>(reference.rgb[o + 2])));
        const uint32_t peak = std::max({dr, dg, db});
        if (peak == 0) {
            // Dimmed grayscale context so mismatched pixels pop clearly
            const uint8_t bg = static_cast<uint8_t>(detail::pixel_luma(&reference.rgb[o]) * 0.25);
            diff.rgb[o] = bg;
            diff.rgb[o + 1] = bg;
            diff.rgb[o + 2] = bg;
        } else {
            diff.rgb[o] = static_cast<uint8_t>(std::min<uint32_t>(255u, peak * gain));
            diff.rgb[o + 1] = static_cast<uint8_t>(std::min<uint32_t>(255u, dg * gain));
            diff.rgb[o + 2] = static_cast<uint8_t>(std::min<uint32_t>(255u, db * gain));
        }
    }

    return save_ppm(out_path, diff);
}

[[nodiscard]] inline Result<ImageCompareMetrics> check_ppm_regression(
    const std::filesystem::path& actual_path,
    const std::filesystem::path& golden_path,
    const ImageRegressionThresholds& thresholds = {},
    const std::filesystem::path& diff_out_path = {}) {
    if (detail::is_update_golden_enabled()) {
        std::error_code ec;
        if (golden_path.has_parent_path()) {
            std::filesystem::create_directories(golden_path.parent_path(), ec);
        }
        std::filesystem::copy_file(
            actual_path, golden_path, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to update golden PPM: " + ec.message()));
        }
    }

    auto actual = load_ppm(actual_path);
    if (!actual) {
        return std::unexpected(actual.error());
    }
    auto golden = load_ppm(golden_path);
    if (!golden) {
        return std::unexpected(golden.error());
    }

    const ImageCompareMetrics m = compare_images(*actual, *golden, thresholds.channel_threshold);
    const bool ok =
        m.dimensions_match &&
        m.ssim >= thresholds.min_ssim &&
        m.psnr_db >= thresholds.min_psnr_db &&
        m.mae <= thresholds.max_mae &&
        m.pct_pixels_over_threshold <= thresholds.max_pct_pixels_over_threshold;

    if (!ok) {
        if (!diff_out_path.empty() && m.dimensions_match) {
            (void)write_diff_ppm(diff_out_path, *actual, *golden);
        }
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Image regression failed (dims={}x{} vs {}x{}, ssim={:.5f} [min {:.5f}], "
                        "psnr={:.2f} dB [min {:.2f}], mae={:.3f} [max {:.3f}], max_diff={}, over={:.2f}%)",
                        m.actual_width, m.actual_height, m.reference_width, m.reference_height,
                        m.ssim, thresholds.min_ssim,
                        m.psnr_db, thresholds.min_psnr_db,
                        m.mae, thresholds.max_mae,
                        m.max_channel_diff, m.pct_pixels_over_threshold)));
    }
    return m;
}

} // namespace stratum::test
