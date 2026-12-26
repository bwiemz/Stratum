#pragma once

#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace stratum::ui {

struct UiNodeId {
    uint32_t index = 0;
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool is_valid() const noexcept { return generation != 0; }
    [[nodiscard]] constexpr uint64_t packed() const noexcept {
        return (static_cast<uint64_t>(generation) << 32) | static_cast<uint64_t>(index);
    }
    constexpr bool operator==(const UiNodeId&) const = default;
    constexpr auto operator<=>(const UiNodeId&) const = default;
};

struct UiRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    [[nodiscard]] constexpr float right() const noexcept { return x + w; }
    [[nodiscard]] constexpr float bottom() const noexcept { return y + h; }
    [[nodiscard]] constexpr Float2 center() const noexcept { return {x + w * 0.5f, y + h * 0.5f}; }
    [[nodiscard]] constexpr bool empty() const noexcept { return w <= 0.0f || h <= 0.0f; }

    [[nodiscard]] constexpr bool contains(float px, float py) const noexcept {
        return px >= x && px < right() && py >= y && py < bottom();
    }

    [[nodiscard]] constexpr UiRect intersect(const UiRect& o) const noexcept {
        const float x0 = std::max(x, o.x);
        const float y0 = std::max(y, o.y);
        const float x1 = std::min(right(), o.right());
        const float y1 = std::min(bottom(), o.bottom());
        return UiRect{x0, y0, std::max(0.0f, x1 - x0), std::max(0.0f, y1 - y0)};
    }

    constexpr bool operator==(const UiRect&) const = default;
};

struct UiEdges {
    float left = 0.0f;
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;

    [[nodiscard]] static constexpr UiEdges all(float v) noexcept { return {v, v, v, v}; }
    [[nodiscard]] static constexpr UiEdges symmetric(float h, float v) noexcept { return {h, v, h, v}; }
    [[nodiscard]] constexpr float horizontal() const noexcept { return left + right; }
    [[nodiscard]] constexpr float vertical() const noexcept { return top + bottom; }
    constexpr bool operator==(const UiEdges&) const = default;
};

struct UiColor {
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;

    [[nodiscard]] static constexpr UiColor white() noexcept { return {1.0f, 1.0f, 1.0f, 1.0f}; }
    [[nodiscard]] static constexpr UiColor black() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }
    [[nodiscard]] static constexpr UiColor transparent() noexcept { return {0.0f, 0.0f, 0.0f, 0.0f}; }

    [[nodiscard]] static constexpr UiColor from_rgba8(uint8_t cr, uint8_t cg, uint8_t cb, uint8_t ca = 255u) noexcept {
        return {
            static_cast<float>(cr) / 255.0f,
            static_cast<float>(cg) / 255.0f,
            static_cast<float>(cb) / 255.0f,
            static_cast<float>(ca) / 255.0f
        };
    }

    [[nodiscard]] uint32_t pack_rgba8() const noexcept {
        auto to_u8 = [](float v) noexcept -> uint32_t {
            const float c = std::clamp(std::isfinite(v) ? v : 0.0f, 0.0f, 1.0f);
            return static_cast<uint32_t>(std::lround(c * 255.0f));
        };
        return to_u8(r) | (to_u8(g) << 8u) | (to_u8(b) << 16u) | (to_u8(a) << 24u);
    }

    [[nodiscard]] constexpr UiColor with_alpha_mul(float factor) const noexcept {
        return {r, g, b, std::clamp(a * factor, 0.0f, 1.0f)};
    }

    [[nodiscard]] static constexpr UiColor lerp(const UiColor& x, const UiColor& y, float t) noexcept {
        return {
            x.r + (y.r - x.r) * t,
            x.g + (y.g - x.g) * t,
            x.b + (y.b - x.b) * t,
            x.a + (y.a - x.a) * t
        };
    }

    constexpr bool operator==(const UiColor&) const = default;
};

// Vertex shading flags matching shaders/runtime_ui.{vert,frag}
inline constexpr uint32_t kUiFlagSolid    = 0u;
inline constexpr uint32_t kUiFlagTextured = 1u;
inline constexpr uint32_t kUiFlagSdfGlyph = 2u;

struct alignas(4) UiVertex {
    float pos[2]{0.0f, 0.0f};
    float uv[2]{0.0f, 0.0f};
    uint32_t color = 0xFFFFFFFFu;
    uint32_t flags = kUiFlagSolid;

    constexpr bool operator==(const UiVertex&) const = default;
};
static_assert(sizeof(UiVertex) == 24);

struct UiDrawCmd {
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
    UiRect clip_rect{};
    uint64_t texture_id = 0;
    bool is_sdf = false;
    int32_t z_order = 0;
};

// Tracked CPU draw list emitted per frame (zero GPU deps; inspected directly in CPU tests
// or uploaded by UiRenderer on Vulkan).
class UiDrawList {
public:
    UiDrawList() = default;
    ~UiDrawList() { clear(); }

    UiDrawList(const UiDrawList&) = delete;
    UiDrawList& operator=(const UiDrawList&) = delete;
    UiDrawList(UiDrawList&& other) noexcept;
    UiDrawList& operator=(UiDrawList&& other) noexcept;

    void clear() noexcept;
    void sync_tracked_memory() noexcept;

    void push_quad(const UiRect& rect,
                   const Float4& uv_rect,
                   uint32_t color_rgba8,
                   uint32_t flags,
                   const UiRect& clip_rect,
                   uint64_t texture_id = 0,
                   int32_t z_order = 0);

    void push_solid_rect(const UiRect& rect,
                         const UiColor& color,
                         const UiRect& clip_rect,
                         int32_t z_order = 0);

    void push_rect_border(const UiRect& rect,
                          float thickness,
                          const UiColor& color,
                          const UiRect& clip_rect,
                          int32_t z_order = 0);

    [[nodiscard]] const std::vector<UiVertex>& vertices() const noexcept { return vertices_; }
    [[nodiscard]] const std::vector<uint32_t>& indices() const noexcept { return indices_; }
    [[nodiscard]] const std::vector<UiDrawCmd>& commands() const noexcept { return commands_; }
    [[nodiscard]] bool empty() const noexcept { return indices_.empty(); }
    [[nodiscard]] uint64_t tracked_bytes() const noexcept { return tracked_bytes_; }

private:
    std::vector<UiVertex> vertices_;
    std::vector<uint32_t> indices_;
    std::vector<UiDrawCmd> commands_;
    uint64_t tracked_bytes_ = 0;
};

} // namespace stratum::ui

namespace std {
template <>
struct hash<stratum::ui::UiNodeId> {
    size_t operator()(const stratum::ui::UiNodeId& id) const noexcept {
        return std::hash<uint64_t>{}(id.packed());
    }
};
} // namespace std
