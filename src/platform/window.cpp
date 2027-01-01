#include "stratum/platform/window.hpp"

#ifndef STRATUM_NO_SDL3
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <utility>

namespace stratum::platform {

#ifndef STRATUM_NO_SDL3
namespace {
std::atomic<uint32_t> g_sdl_video_refcount{0};
std::atomic<uint32_t> g_sdl_gamepad_refcount{0};
} // namespace
#endif

PlatformWindow::~PlatformWindow() {
    shutdown();
}

PlatformWindow::PlatformWindow(PlatformWindow&& other) noexcept
    : window_(std::exchange(other.window_, nullptr)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      physical_width_(std::exchange(other.physical_width_, 0)),
      physical_height_(std::exchange(other.physical_height_, 0)),
      dpi_scale_(std::exchange(other.dpi_scale_, 1.0f)),
      headless_(std::exchange(other.headless_, false)),
      opengl_(std::exchange(other.opengl_, false)),
      initialized_(std::exchange(other.initialized_, false)),
      sdl_video_acquired_(std::exchange(other.sdl_video_acquired_, false)),
      sdl_gamepad_acquired_(std::exchange(other.sdl_gamepad_acquired_, false)),
      should_close_(std::exchange(other.should_close_, false)),
      resized_(std::exchange(other.resized_, false)),
      mouse_captured_(std::exchange(other.mouse_captured_, false)),
      open_gamepads_(std::move(other.open_gamepads_)) {}

PlatformWindow& PlatformWindow::operator=(PlatformWindow&& other) noexcept {
    if (this != &other) {
        shutdown();
        window_ = std::exchange(other.window_, nullptr);
        width_ = std::exchange(other.width_, 0);
        height_ = std::exchange(other.height_, 0);
        physical_width_ = std::exchange(other.physical_width_, 0);
        physical_height_ = std::exchange(other.physical_height_, 0);
        dpi_scale_ = std::exchange(other.dpi_scale_, 1.0f);
        headless_ = std::exchange(other.headless_, false);
        opengl_ = std::exchange(other.opengl_, false);
        initialized_ = std::exchange(other.initialized_, false);
        sdl_video_acquired_ = std::exchange(other.sdl_video_acquired_, false);
        sdl_gamepad_acquired_ = std::exchange(other.sdl_gamepad_acquired_, false);
        should_close_ = std::exchange(other.should_close_, false);
        resized_ = std::exchange(other.resized_, false);
        mouse_captured_ = std::exchange(other.mouse_captured_, false);
        open_gamepads_ = std::move(other.open_gamepads_);
    }
    return *this;
}

void PlatformWindow::set_headless_dpi_scale(float scale) noexcept {
    const float clamped = (std::isfinite(scale) && scale >= 0.5f && scale <= 4.0f) ? scale : 1.0f;
    dpi_scale_ = clamped;
    physical_width_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(width_) * dpi_scale_)));
    physical_height_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(height_) * dpi_scale_)));
}

Status PlatformWindow::init(const WindowDesc& desc) {
    shutdown();

    if (desc.width == 0 || desc.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "Window dimensions must be non-zero"));
    }

    width_ = desc.width;
    height_ = desc.height;
    dpi_scale_ = (std::isfinite(desc.dpi_scale) && desc.dpi_scale >= 0.5f && desc.dpi_scale <= 4.0f)
        ? desc.dpi_scale
        : 1.0f;
    physical_width_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(width_) * dpi_scale_)));
    physical_height_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(height_) * dpi_scale_)));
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

    // Optional non-fatal gamepad subsystem initialization
    if (g_sdl_gamepad_refcount.fetch_add(1, std::memory_order_acq_rel) == 0) {
        if (SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
            sdl_gamepad_acquired_ = true;
        } else {
            g_sdl_gamepad_refcount.fetch_sub(1, std::memory_order_acq_rel);
        }
    } else {
        sdl_gamepad_acquired_ = true;
    }

    SDL_WindowFlags flags = desc.opengl ? SDL_WINDOW_OPENGL : SDL_WINDOW_VULKAN;
    if (desc.resizable) {
        flags |= SDL_WINDOW_RESIZABLE;
    }
    if (desc.high_dpi) {
        flags |= SDL_WINDOW_HIGH_PIXEL_DENSITY;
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
    int px_w = 0, px_h = 0;
    if (SDL_GetWindowSizeInPixels(win, &px_w, &px_h) && px_w > 0 && px_h > 0) {
        physical_width_ = static_cast<uint32_t>(px_w);
        physical_height_ = static_cast<uint32_t>(px_h);
    }
    const float density = SDL_GetWindowPixelDensity(win);
    const float scale = SDL_GetWindowDisplayScale(win);
    const float chosen = (density > 0.0f) ? density : ((scale > 0.0f) ? scale : 1.0f);
    if (std::isfinite(chosen) && chosen >= 0.5f && chosen <= 4.0f) {
        dpi_scale_ = chosen;
    }

    if (sdl_gamepad_acquired_) {
        int count = 0;
        if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
            for (int i = 0; i < count; ++i) {
                if (SDL_Gamepad* gp = SDL_OpenGamepad(ids[i])) {
                    open_gamepads_.push_back(gp);
                }
            }
            SDL_free(ids);
        }
    }

    initialized_ = true;
    return {};
#endif
}

void PlatformWindow::shutdown() noexcept {
    mouse_captured_ = false;
#ifndef STRATUM_NO_SDL3
    for (void* gp : open_gamepads_) {
        if (gp) {
            SDL_CloseGamepad(static_cast<SDL_Gamepad*>(gp));
        }
    }
    open_gamepads_.clear();
    if (window_) {
        SDL_DestroyWindow(static_cast<SDL_Window*>(window_));
        window_ = nullptr;
    }
    if (sdl_gamepad_acquired_) {
        if (g_sdl_gamepad_refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
        }
        sdl_gamepad_acquired_ = false;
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
    open_gamepads_.clear();
    window_ = nullptr;
    sdl_video_acquired_ = false;
    sdl_gamepad_acquired_ = false;
#endif
    initialized_ = false;
    headless_ = false;
    opengl_ = false;
    width_ = 0;
    height_ = 0;
    physical_width_ = 0;
    physical_height_ = 0;
    dpi_scale_ = 1.0f;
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
                    int px_w = 0, px_h = 0;
                    if (window_ && SDL_GetWindowSizeInPixels(static_cast<SDL_Window*>(window_), &px_w, &px_h) &&
                        px_w > 0 && px_h > 0) {
                        physical_width_ = static_cast<uint32_t>(px_w);
                        physical_height_ = static_cast<uint32_t>(px_h);
                    } else {
                        physical_width_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(width_) * dpi_scale_)));
                        physical_height_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<float>(height_) * dpi_scale_)));
                    }
                    resized_ = true;
                }
                break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                if (ev.window.data1 > 0 && ev.window.data2 > 0) {
                    physical_width_ = static_cast<uint32_t>(ev.window.data1);
                    physical_height_ = static_cast<uint32_t>(ev.window.data2);
                    if (width_ > 0u) {
                        const float ratio = static_cast<float>(physical_width_) / static_cast<float>(width_);
                        if (std::isfinite(ratio) && ratio >= 0.5f && ratio <= 4.0f) {
                            dpi_scale_ = ratio;
                        }
                    }
                    resized_ = true;
                }
                break;
            case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
                if (window_) {
                    const float density = SDL_GetWindowPixelDensity(static_cast<SDL_Window*>(window_));
                    const float scale = SDL_GetWindowDisplayScale(static_cast<SDL_Window*>(window_));
                    const float chosen = (density > 0.0f) ? density : scale;
                    if (std::isfinite(chosen) && chosen >= 0.5f && chosen <= 4.0f) {
                        dpi_scale_ = chosen;
                    }
                }
                break;
            case SDL_EVENT_FINGER_DOWN:
                input.on_sdl_finger_down(static_cast<uint64_t>(ev.tfinger.fingerID),
                                         ev.tfinger.x, ev.tfinger.y, ev.tfinger.pressure);
                break;
            case SDL_EVENT_FINGER_MOTION:
                input.on_sdl_finger_motion(static_cast<uint64_t>(ev.tfinger.fingerID),
                                           ev.tfinger.x, ev.tfinger.y,
                                           ev.tfinger.dx, ev.tfinger.dy, ev.tfinger.pressure);
                break;
            case SDL_EVENT_FINGER_UP:
            case SDL_EVENT_FINGER_CANCELED:
                input.on_sdl_finger_up(static_cast<uint64_t>(ev.tfinger.fingerID),
                                       ev.tfinger.x, ev.tfinger.y);
                break;
            case SDL_EVENT_GAMEPAD_ADDED: {
                bool already_open = false;
                for (void* p : open_gamepads_) {
                    auto* existing = static_cast<SDL_Gamepad*>(p);
                    if (existing && SDL_GetGamepadID(existing) == ev.gdevice.which) {
                        already_open = true;
                        break;
                    }
                }
                if (!already_open) {
                    if (SDL_Gamepad* gp = SDL_OpenGamepad(ev.gdevice.which)) {
                        open_gamepads_.push_back(gp);
                    }
                }
                input.on_sdl_gamepad_added(static_cast<uint32_t>(ev.gdevice.which));
                break;
            }
            case SDL_EVENT_GAMEPAD_REMOVED: {
                for (auto it = open_gamepads_.begin(); it != open_gamepads_.end(); ++it) {
                    auto* gp = static_cast<SDL_Gamepad*>(*it);
                    if (gp && SDL_GetGamepadID(gp) == ev.gdevice.which) {
                        SDL_CloseGamepad(gp);
                        open_gamepads_.erase(it);
                        break;
                    }
                }
                input.on_sdl_gamepad_removed(static_cast<uint32_t>(ev.gdevice.which));
                break;
            }
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
                input.on_sdl_gamepad_button(static_cast<uint32_t>(ev.gbutton.which),
                                            ev.gbutton.button, true);
                break;
            case SDL_EVENT_GAMEPAD_BUTTON_UP:
                input.on_sdl_gamepad_button(static_cast<uint32_t>(ev.gbutton.which),
                                            ev.gbutton.button, false);
                break;
            case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                input.on_sdl_gamepad_axis(static_cast<uint32_t>(ev.gaxis.which),
                                          ev.gaxis.axis, ev.gaxis.value);
                break;
            case SDL_EVENT_WILL_ENTER_BACKGROUND:
            case SDL_EVENT_DID_ENTER_BACKGROUND:
                input.on_sdl_lifecycle(AppLifecycleEvent::Background);
                break;
            case SDL_EVENT_WILL_ENTER_FOREGROUND:
            case SDL_EVENT_DID_ENTER_FOREGROUND:
                input.on_sdl_lifecycle(AppLifecycleEvent::Foreground);
                break;
            case SDL_EVENT_LOW_MEMORY:
                input.on_sdl_lifecycle(AppLifecycleEvent::LowMemory);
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

void PlatformWindow::set_mouse_captured(bool captured) noexcept {
    if (headless_ || !initialized_ || !window_ || captured == mouse_captured_) {
        return;
    }
#ifndef STRATUM_NO_SDL3
    if (SDL_SetWindowRelativeMouseMode(static_cast<SDL_Window*>(window_), captured)) {
        mouse_captured_ = captured;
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
