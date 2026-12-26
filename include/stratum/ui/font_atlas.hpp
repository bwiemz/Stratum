#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ui/ui_types.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::ui {

enum class UiTextAlignH : uint8_t {
    Left = 0,
    Center = 1,
    Right = 2,
};

enum class UiTextAlignV : uint8_t {
    Top = 0,
    Center = 1,
    Bottom = 2,
};

struct GlyphMetrics {
    char codepoint = 0;
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 0.0f;
    float v1 = 0.0f;
    // Normalized in em units (1.0 em == requested font_size_px)
    float width_em = 0.0f;
    float height_em = 0.0f;
    float bearing_x_em = 0.0f;
    float bearing_y_em = 0.0f;
    float advance_em = 0.6f;
    bool has_ink = false;
};

struct TextMeasurement {
    float width = 0.0f;
    float height = 0.0f;
    uint32_t line_count = 0;
};

struct WrappedTextLine {
    std::string text;
    float width = 0.0f;
};

// Procedural MIT Signed-Distance-Field (SDF) font atlas covering ASCII 32..126.
// Uses exact 2D Euclidean Distance Transform (Felzenszwalb-Huttenlocher O(W*H)) over
// upsampled glyphs for crisp resolution-independent text from 720p to 4K+.
class FontAtlas {
public:
    static constexpr uint32_t kFirstChar = 32u;
    static constexpr uint32_t kLastChar = 126u;
    static constexpr uint32_t kGlyphCount = kLastChar - kFirstChar + 1u;

    FontAtlas() = default;
    ~FontAtlas() { clear(); }

    FontAtlas(const FontAtlas&) = delete;
    FontAtlas& operator=(const FontAtlas&) = delete;
    FontAtlas(FontAtlas&& other) noexcept;
    FontAtlas& operator=(FontAtlas&& other) noexcept;

    // Builds the procedural SDF atlas (`cell_size` >= 16, `spread_px` >= 2).
    [[nodiscard]] Status build_default_sdf(uint32_t cell_size = 32u, float spread_px = 5.0f);
    void clear() noexcept;

    [[nodiscard]] bool is_built() const noexcept { return built_; }
    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t cell_size() const noexcept { return cell_size_; }
    [[nodiscard]] float spread_px() const noexcept { return spread_px_; }
    [[nodiscard]] float line_height_em() const noexcept { return line_height_em_; }

    // Single-channel 8-bit SDF pixels (128 = edge, >128 inside, <128 outside).
    [[nodiscard]] std::span<const uint8_t> sdf_r8() const noexcept { return sdf_r8_; }

    // Expanded RGBA8 copy (R=G=B=A=sdf) suitable for direct R8G8B8A8_UNORM GPU upload.
    [[nodiscard]] std::vector<uint8_t> to_rgba8() const;

    [[nodiscard]] const GlyphMetrics& glyph(char c) const noexcept;
    [[nodiscard]] float kerning_em(char prev, char next) const noexcept;

    [[nodiscard]] std::vector<WrappedTextLine> wrap_text(std::string_view text,
                                                         float font_size_px,
                                                         float max_width_px = 0.0f) const;

    [[nodiscard]] TextMeasurement measure_text(std::string_view text,
                                               float font_size_px,
                                               float max_width_px = 0.0f,
                                               float line_spacing = 1.2f) const;

    void emit_text_quads(UiDrawList& draw_list,
                         std::string_view text,
                         const UiRect& bounds,
                         float font_size_px,
                         const UiColor& color,
                         UiTextAlignH align_h,
                         UiTextAlignV align_v,
                         bool wrap,
                         const UiRect& clip_rect,
                         int32_t z_order = 0,
                         float line_spacing = 1.2f) const;

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t cell_size_ = 32u;
    float spread_px_ = 5.0f;
    float line_height_em_ = 1.0f;
    bool built_ = false;
    std::array<GlyphMetrics, kGlyphCount> glyphs_{};
    std::vector<uint8_t> sdf_r8_;
    uint64_t tracked_bytes_ = 0;
};

} // namespace stratum::ui
