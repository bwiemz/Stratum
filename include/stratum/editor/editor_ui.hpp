#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::editor {

[[nodiscard]] constexpr uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
    return (static_cast<uint32_t>(a) << 24) |
           (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(g) << 8) |
           static_cast<uint32_t>(r);
}

struct UiRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    [[nodiscard]] constexpr bool contains(float px, float py) const noexcept {
        return px >= x && px <= (x + w) && py >= y && py <= (y + h);
    }
};

struct UiVertex {
    float x = 0.0f;
    float y = 0.0f;
    float u = -1.0f;
    float v = -1.0f;
    uint32_t color = 0xFFFFFFFFu;
};
static_assert(sizeof(UiVertex) == 20);

struct UiDrawBatch {
    VkRect2D scissor{};
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
};

class UiCanvas {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kAtlasWidth = 128;
    static constexpr uint32_t kAtlasHeight = 64;

    UiCanvas() = default;
    ~UiCanvas();

    UiCanvas(const UiCanvas&) = delete;
    UiCanvas& operator=(const UiCanvas&) = delete;

    [[nodiscard]] Status init(rhi::VkContext* ctx, VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM);
    void shutdown() noexcept;

    void begin_frame(uint32_t width,
                     uint32_t height,
                     const platform::InputSystem& input,
                     platform::PlatformWindow* window = nullptr);
    void end_frame();
    [[nodiscard]] Status render(const render::OverlayRenderContext& ctx, uint32_t frame_slot = 0);

    // 2D drawing primitives
    void add_rect_filled(float x, float y, float w, float h, uint32_t color);
    void add_rect_border(float x, float y, float w, float h, float thickness, uint32_t color);
    void add_line(float x0, float y0, float x1, float y1, float thickness, uint32_t color);
    void add_text(float x, float y, std::string_view text, uint32_t color, float scale = 1.0f);

    // Optional live RGBA8 preview image thumbnail (for Frame Debugger pass attachment inspection)
    [[nodiscard]] Status set_preview_texture(const uint8_t* rgba8, uint32_t width, uint32_t height);
    void clear_preview_texture() noexcept;
    [[nodiscard]] bool has_preview_texture() const noexcept { return has_preview_tex_; }
    [[nodiscard]] uint32_t preview_texture_width() const noexcept { return preview_tex_w_; }
    [[nodiscard]] uint32_t preview_texture_height() const noexcept { return preview_tex_h_; }
    void add_preview_image(float x, float y, float w, float h, uint32_t tint = 0xFFFFFFFFu);

    void push_clip_rect(float x, float y, float w, float h);
    void pop_clip_rect();

    // Immediate-mode widgets
    void begin_panel(std::string_view title,
                     float x,
                     float y,
                     float w,
                     float h,
                     uint32_t bg_color = pack_rgba(24, 27, 34, 232));
    void end_panel();

    void begin_scroll_region(std::string_view id,
                             float x,
                             float y,
                             float w,
                             float h,
                             float& scroll_y,
                             float content_height);
    void end_scroll_region();

    [[nodiscard]] bool button(std::string_view id,
                              std::string_view label,
                              float x,
                              float y,
                              float w,
                              float h,
                              bool active_highlight = false);

    [[nodiscard]] bool checkbox(std::string_view id,
                                std::string_view label,
                                float x,
                                float y,
                                float w,
                                float h,
                                bool& value);

    [[nodiscard]] bool slider_float(std::string_view id,
                                    std::string_view label,
                                    float x,
                                    float y,
                                    float w,
                                    float h,
                                    float& value,
                                    float min_v,
                                    float max_v);

    [[nodiscard]] bool drag_float(std::string_view id,
                                  std::string_view label,
                                  float x,
                                  float y,
                                  float w,
                                  float h,
                                  float& value,
                                  float speed,
                                  float min_v,
                                  float max_v);

    [[nodiscard]] bool text_input(std::string_view id,
                                  std::string_view label,
                                  float x,
                                  float y,
                                  float w,
                                  float h,
                                  std::string& text);

    [[nodiscard]] bool tree_row(std::string_view id,
                                std::string_view label,
                                uint32_t depth,
                                bool selected,
                                bool has_children,
                                bool& expanded,
                                float x,
                                float y,
                                float w,
                                float h);

    void register_blocker_rect(float x, float y, float w, float h);

    [[nodiscard]] bool wants_mouse() const noexcept { return wants_mouse_; }
    [[nodiscard]] bool wants_keyboard() const noexcept { return focused_text_id_ != 0; }
    [[nodiscard]] uint64_t hovered_id() const noexcept { return hovered_id_; }
    [[nodiscard]] uint64_t active_id() const noexcept { return active_id_; }
    [[nodiscard]] uint64_t focused_text_id() const noexcept { return focused_text_id_; }
    [[nodiscard]] size_t vertex_count() const noexcept { return vertices_.size(); }
    [[nodiscard]] size_t index_count() const noexcept { return indices_.size(); }
    [[nodiscard]] size_t batch_count() const noexcept { return batches_.size(); }
    [[nodiscard]] const std::vector<UiVertex>& vertices() const noexcept { return vertices_; }
    [[nodiscard]] const std::vector<UiRect>& blocker_rects() const noexcept { return blocker_rects_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

private:
    struct FrameBuffers {
        rhi::GpuBuffer vtx_buf{};
        rhi::GpuBuffer idx_buf{};
        size_t vtx_capacity = 0;
        size_t idx_capacity = 0;
    };

    [[nodiscard]] Status ensure_pipeline(VkFormat color_format);
    [[nodiscard]] Status ensure_frame_buffers(FrameBuffers& fb, size_t vtx_count, size_t idx_count);
    void update_current_batch_scissor();
    void push_quad(float x0, float y0, float x1, float y1,
                   float u0, float v0, float u1, float v1, uint32_t color);
    [[nodiscard]] bool is_clipped_mouse() const noexcept;
    [[nodiscard]] static uint64_t hash_widget_id(std::string_view id) noexcept;

    rhi::VkContext* ctx_ = nullptr;
    VkFormat pipeline_color_format_ = VK_FORMAT_UNDEFINED;

    rhi::GpuImage font_atlas_{};
    rhi::GpuImage preview_tex_{};
    VkSampler font_sampler_ = VK_NULL_HANDLE;
    VkSampler preview_sampler_ = VK_NULL_HANDLE;
    bool has_preview_tex_ = false;
    uint32_t preview_tex_w_ = 0u;
    uint32_t preview_tex_h_ = 0u;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    std::array<FrameBuffers, kMaxFramesInFlight> frame_buffers_{};

    // CPU draw lists (tracked under MemoryTag::Editor via manual capacity buffers)
    std::vector<UiVertex> vertices_;
    std::vector<uint32_t> indices_;
    std::vector<UiDrawBatch> batches_;
    std::vector<VkRect2D> clip_stack_;
    std::vector<UiRect> blocker_rects_;
    uint64_t tracked_cpu_bytes_ = 0;

    // Input & interaction state
    uint32_t viewport_w_ = 1280;
    uint32_t viewport_h_ = 720;
    Float2 mouse_pos_{0.0f, 0.0f};
    Float2 prev_mouse_pos_{0.0f, 0.0f};
    bool mouse_down_ = false;
    bool mouse_just_pressed_ = false;
    bool mouse_just_released_ = false;
    float wheel_delta_ = 0.0f;
    std::string frame_text_input_;
    platform::PlatformWindow* active_window_ = nullptr;

    uint64_t hovered_id_ = 0;
    uint64_t active_id_ = 0;
    uint64_t focused_text_id_ = 0;
    float drag_start_val_ = 0.0f;
    float drag_start_mouse_x_ = 0.0f;
    bool wants_mouse_ = false;
    bool text_input_requested_this_frame_ = false;
    bool text_input_enabled_ = false;
    bool initialized_ = false;
};

} // namespace stratum::editor
