#pragma once

#include "stratum/core/error.hpp"
#include "stratum/platform/input.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stratum::platform {

struct WindowDesc {
    std::string title = "Stratum";
    uint32_t width = 1280;
    uint32_t height = 720;
    bool headless = false;
    bool resizable = true;
    bool opengl = false;
    bool high_dpi = true;
    float dpi_scale = 1.0f;
};

// Note: Intentionally excludes <SDL3/SDL_vulkan.h> and any Vk* types from the
// public header so M4's self-contained vk_abi.hpp never collides with SDL typedefs.
class PlatformWindow {
public:
    PlatformWindow() = default;
    ~PlatformWindow();

    PlatformWindow(const PlatformWindow&) = delete;
    PlatformWindow& operator=(const PlatformWindow&) = delete;
    PlatformWindow(PlatformWindow&& other) noexcept;
    PlatformWindow& operator=(PlatformWindow&& other) noexcept;

    [[nodiscard]] Status init(const WindowDesc& desc);
    void shutdown() noexcept;

    void poll_events(InputSystem& input);
    void set_text_input_enabled(bool enabled) noexcept;

    // Hides the cursor and keeps it in the window, so that the mouse can turn a camera without reaching an edge.
    // LookX and LookY keep reporting its movement. Does nothing in a headless window.
    void set_mouse_captured(bool captured) noexcept;
    [[nodiscard]] bool is_mouse_captured() const noexcept { return mouse_captured_; }

    [[nodiscard]] std::vector<const char*> get_vulkan_instance_extensions() const;
    [[nodiscard]] bool create_vulkan_surface(void* vk_instance, uint64_t* out_surface_handle) const;

    // Optional SDL3 OpenGL Core 4.6 windowed context helpers (no GL headers exposed here).
    [[nodiscard]] void* create_gl_context() const;
    void destroy_gl_context(void* gl_context) const noexcept;
    [[nodiscard]] bool make_gl_current(void* gl_context) const noexcept;
    void swap_gl_buffers() const noexcept;
    [[nodiscard]] static void* get_gl_proc_address(const char* proc_name) noexcept;
    [[nodiscard]] bool is_opengl() const noexcept { return opengl_; }

    [[nodiscard]] bool should_close() const noexcept { return should_close_; }
    void request_close() noexcept { should_close_ = true; }

    [[nodiscard]] uint32_t width() const noexcept { return width_; }
    [[nodiscard]] uint32_t height() const noexcept { return height_; }
    [[nodiscard]] uint32_t logical_width() const noexcept { return width_; }
    [[nodiscard]] uint32_t logical_height() const noexcept { return height_; }
    [[nodiscard]] uint32_t physical_width() const noexcept { return physical_width_; }
    [[nodiscard]] uint32_t physical_height() const noexcept { return physical_height_; }
    [[nodiscard]] float dpi_scale() const noexcept { return dpi_scale_; }
    void set_headless_dpi_scale(float scale) noexcept;
    [[nodiscard]] bool is_headless() const noexcept { return headless_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool was_resized() const noexcept { return resized_; }
    void clear_resized() noexcept { resized_ = false; }

private:
    void* window_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t physical_width_ = 0;
    uint32_t physical_height_ = 0;
    float dpi_scale_ = 1.0f;
    bool headless_ = false;
    bool opengl_ = false;
    bool initialized_ = false;
    bool sdl_video_acquired_ = false;
    bool sdl_gamepad_acquired_ = false;
    bool should_close_ = false;
    bool resized_ = false;
    bool mouse_captured_ = false;
    std::vector<void*> open_gamepads_;
};

} // namespace stratum::platform
