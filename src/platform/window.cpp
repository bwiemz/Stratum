#include "stratum/platform/window.hpp"

#ifndef STRATUM_NO_SDL3
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif

#include <atomic>
#include <bit>
#include <utility>

namespace stratum::platform {

#ifndef STRATUM_NO_SDL3
namespace {
std::atomic<uint32_t> g_sdl_video_refcount{0};
} // namespace
#endif

PlatformWindow::~PlatformWindow() {
    shutdown();
}

PlatformWindow::PlatformWindow(PlatformWindow&& other) noexcept
    : window_(std::exchange(other.window_, nullptr)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      headless_(std::exchange(other.headless_, false)),
      opengl_(std::exchange(other.opengl_, false)),
      initialized_(std::exchange(other.initialized_, false)),
      sdl_video_acquired_(std::exchange(other.sdl_video_acquired_, false)),
      should_close_(std::exchange(other.should_close_, false)),
      resized_(std::exchange(other.resized_, false)) {}

PlatformWindow& PlatformWindow::operator=(PlatformWindow&& other) noexcept {
    if (this != &other) {
        shutdown();
        window_ = std::exchange(other.window_, nullptr);
        width_ = std::exchange(other.width_, 0);
        height_ = std::exchange(other.height_, 0);
        headless_ = std::exchange(other.headless_, false);
        opengl_ = std::exchange(other.opengl_, false);
        initialized_ = std::exchange(other.initialized_, false);
        sdl_video_acquired_ = std::exchange(other.sdl_video_acquired_, false);
        should_close_ = std::exchange(other.should_close_, false);
        resized_ = std::exchange(other.resized_, false);
    }
    return *this;
}

Status PlatformWindow::init(const WindowDesc& desc) {
    shutdown();

    if (desc.width == 0 || desc.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Window dimensions must be non-zero"));
    }

    width_ = desc.width;
    height_ = desc.height;
    headless_ = desc.headless;
    opengl_ = desc.opengl;
    should_close_ = false;
    resized_ = false;

    if (headless_) {
        initialized_ = true;
        return {};
    }

#ifdef STRATUM_NO_SDL3
    shutdown();
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Windowed mode is unavailable when built with STRATUM_NO_SDL3"));
#else
    if (g_sdl_video_refcount.fetch_add(1, std::memory_order_acq_rel) == 0) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
            g_sdl_video_refcount.fetch_sub(1, std::memory_order_acq_rel);
            return std::unexpected(make_error(ErrorCode::Internal,
                                              std::string("SDL_InitSubSystem(VIDEO) failed: ") +
                                              SDL_GetError()));
        }
    }
    sdl_video_acquired_ = true;

    SDL_WindowFlags flags = desc.opengl ? SDL_WINDOW_OPENGL : SDL_WINDOW_VULKAN;
    if (desc.resizable) {
        flags |= SDL_WINDOW_RESIZABLE;
    }
    if (desc.opengl) {
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    }

    SDL_Window* win = SDL_CreateWindow(desc.title.c_str(),
                                       static_cast<int>(desc.width),
                                       static_cast<int>(desc.height),
                                       flags);
    if (!win) {
        std::string err = SDL_GetError();
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal,
                                          "SDL_CreateWindow failed: " + err));
    }

    window_ = win;
    initialized_ = true;
    return {};
#endif
}

void PlatformWindow::shutdown() noexcept {
#ifndef STRATUM_NO_SDL3
    if (window_) {
        SDL_DestroyWindow(static_cast<SDL_Window*>(window_));
        window_ = nullptr;
    }
    if (sdl_video_acquired_) {
        if (g_sdl_video_refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            SDL_QuitSubSystem(SDL_INIT_VIDEO);
            if (SDL_WasInit(0) == 0) {
                SDL_Quit();
            }
        }
        sdl_video_acquired_ = false;
    }
#else
    window_ = nullptr;
    sdl_video_acquired_ = false;
#endif
    initialized_ = false;
    headless_ = false;
    opengl_ = false;
    width_ = 0;
    height_ = 0;
    should_close_ = false;
    resized_ = false;
}

void PlatformWindow::poll_events(InputSystem& input) {
    if (headless_ || !initialized_) {
        return;
    }

#ifdef STRATUM_NO_SDL3
    (void)input;
#else
    SDL_Event ev{};
    while (SDL_PollEvent(&ev)) {
        switch (ev.type) {
            case SDL_EVENT_QUIT:
                should_close_ = true;
                input.on_quit_requested();
                break;
            case SDL_EVENT_WINDOW_RESIZED:
                if (ev.window.data1 > 0 && ev.window.data2 > 0) {
                    width_ = static_cast<uint32_t>(ev.window.data1);
                    height_ = static_cast<uint32_t>(ev.window.data2);
                    resized_ = true;
                }
                break;
            case SDL_EVENT_KEY_DOWN: {
                uint8_t mods = KeyMod_None;
                if ((ev.key.mod & SDL_KMOD_CTRL) != 0) mods |= KeyMod_Ctrl;
                if ((ev.key.mod & SDL_KMOD_SHIFT) != 0) mods |= KeyMod_Shift;
                if ((ev.key.mod & SDL_KMOD_ALT) != 0) mods |= KeyMod_Alt;
                input.on_sdl_key(static_cast<int>(ev.key.scancode), true, ev.key.repeat, mods);
                break;
            }
            case SDL_EVENT_KEY_UP: {
                uint8_t mods = KeyMod_None;
                if ((ev.key.mod & SDL_KMOD_CTRL) != 0) mods |= KeyMod_Ctrl;
                if ((ev.key.mod & SDL_KMOD_SHIFT) != 0) mods |= KeyMod_Shift;
                if ((ev.key.mod & SDL_KMOD_ALT) != 0) mods |= KeyMod_Alt;
                input.on_sdl_key(static_cast<int>(ev.key.scancode), false, false, mods);
                break;
            }
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                input.on_sdl_mouse_button(ev.button.button, true);
                break;
            case SDL_EVENT_MOUSE_BUTTON_UP:
                input.on_sdl_mouse_button(ev.button.button, false);
                break;
            case SDL_EVENT_MOUSE_MOTION:
                input.on_sdl_mouse_motion(ev.motion.xrel, ev.motion.yrel, ev.motion.x, ev.motion.y);
                break;
            case SDL_EVENT_MOUSE_WHEEL:
                input.on_sdl_mouse_wheel(ev.wheel.y);
                break;
            case SDL_EVENT_TEXT_INPUT:
                input.on_sdl_text_input(ev.text.text);
                break;
            default:
                break;
        }
    }

    if (input.is_pressed(ActionId::Quit)) {
        should_close_ = true;
    }
#endif
}

void PlatformWindow::set_text_input_enabled(bool enabled) noexcept {
    if (headless_ || !initialized_ || !window_) {
        return;
    }
#ifdef STRATUM_NO_SDL3
    (void)enabled;
#else
    auto* win = static_cast<SDL_Window*>(window_);
    if (enabled) {
        SDL_StartTextInput(win);
    } else {
        SDL_StopTextInput(win);
    }
#endif
}

std::vector<const char*> PlatformWindow::get_vulkan_instance_extensions() const {
    std::vector<const char*> result;
    if (headless_ || !initialized_ || !window_) {
        return result;
    }
#ifndef STRATUM_NO_SDL3
    Uint32 count = 0;
    const char* const* exts = SDL_Vulkan_GetInstanceExtensions(&count);
    if (!exts || count == 0) {
        return result;
    }
    result.reserve(count);
    for (Uint32 i = 0; i < count; ++i) {
        result.push_back(exts[i]);
    }
#endif
    return result;
}

bool PlatformWindow::create_vulkan_surface(void* vk_instance,
                                           uint64_t* out_surface_handle) const {
    if (headless_ || !initialized_ || !window_ || !vk_instance || !out_surface_handle) {
        return false;
    }
#ifdef STRATUM_NO_SDL3
    return false;
#else
    auto instance = static_cast<VkInstance>(vk_instance);
    VkSurfaceKHR surface{};
    if (!SDL_Vulkan_CreateSurface(static_cast<SDL_Window*>(window_), instance, nullptr, &surface)) {
        return false;
    }
    static_assert(sizeof(VkSurfaceKHR) == sizeof(uint64_t));
    *out_surface_handle = std::bit_cast<uint64_t>(surface);
    return true;
#endif
}

void* PlatformWindow::create_gl_context() const {
    if (headless_ || !initialized_ || !window_ || !opengl_) {
        return nullptr;
    }
#ifdef STRATUM_NO_SDL3
    return nullptr;
#else
    return static_cast<void*>(SDL_GL_CreateContext(static_cast<SDL_Window*>(window_)));
#endif
}

void PlatformWindow::destroy_gl_context(void* gl_context) const noexcept {
    if (!gl_context) {
        return;
    }
#ifdef STRATUM_NO_SDL3
    (void)gl_context;
#else
    SDL_GL_DestroyContext(static_cast<SDL_GLContext>(gl_context));
#endif
}

bool PlatformWindow::make_gl_current(void* gl_context) const noexcept {
    if (headless_ || !initialized_ || !window_) {
        return false;
    }
#ifdef STRATUM_NO_SDL3
    (void)gl_context;
    return false;
#else
    return SDL_GL_MakeCurrent(static_cast<SDL_Window*>(window_),
                              static_cast<SDL_GLContext>(gl_context));
#endif
}

void PlatformWindow::swap_gl_buffers() const noexcept {
    if (headless_ || !initialized_ || !window_ || !opengl_) {
        return;
    }
#ifndef STRATUM_NO_SDL3
    SDL_GL_SwapWindow(static_cast<SDL_Window*>(window_));
#endif
}

void* PlatformWindow::get_gl_proc_address(const char* proc_name) noexcept {
    if (!proc_name) {
        return nullptr;
    }
#ifdef STRATUM_NO_SDL3
    return nullptr;
#else
    return reinterpret_cast<void*>(SDL_GL_GetProcAddress(proc_name));
#endif
}

} // namespace stratum::platform
