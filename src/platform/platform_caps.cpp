#include "stratum/platform/platform_caps.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <thread>

#if !defined(STRATUM_NO_SDL3) && !defined(__EMSCRIPTEN__)
#include <SDL3/SDL.h>
#endif

#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<TargetConditionals.h>)
#include <TargetConditionals.h>
#endif
#endif

namespace stratum::platform {

namespace {

bool eq_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

bool detect_headless_environment(PlatformTarget target) noexcept {
    if (target == PlatformTarget::WebAssembly) {
        return false;
    }
#if defined(_WIN32) || defined(__APPLE__)
    (void)target;
    return false;
#else
    if (target != PlatformTarget::Linux) {
        return false;
    }
    const char* disp = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    const bool has_x11 = (disp != nullptr && disp[0] != '\0');
    const bool has_wl = (wayland != nullptr && wayland[0] != '\0');
    return !has_x11 && !has_wl;
#endif
}

float query_host_dpi_scale(PlatformTarget target) noexcept {
    if (target == PlatformTarget::iOS || target == PlatformTarget::Android) {
        return 2.0f;
    }
    if (const char* env_scale = std::getenv("STRATUM_DPI_SCALE"); env_scale && env_scale[0] != '\0') {
        char* end = nullptr;
        const float parsed = std::strtof(env_scale, &end);
        if (end && *end == '\0' && parsed >= 0.5f && parsed <= 4.0f) {
            return parsed;
        }
    }
#if !defined(STRATUM_NO_SDL3) && !defined(__EMSCRIPTEN__)
    if (!detect_headless_environment(target) && SDL_WasInit(SDL_INIT_VIDEO) != 0) {
        const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
        if (primary != 0) {
            const float scale = SDL_GetDisplayContentScale(primary);
            if (scale >= 0.5f && scale <= 4.0f) {
                return scale;
            }
        }
    }
#endif
    return 1.0f;
}

} // namespace

bool parse_platform_target(std::string_view text, PlatformTarget& out) noexcept {
    if (eq_icase(text, "linux")) {
        out = PlatformTarget::Linux;
        return true;
    }
    if (eq_icase(text, "windows") || eq_icase(text, "win32")) {
        out = PlatformTarget::Windows;
        return true;
    }
    if (eq_icase(text, "macos") || eq_icase(text, "darwin") || eq_icase(text, "osx")) {
        out = PlatformTarget::MacOS;
        return true;
    }
    if (eq_icase(text, "android")) {
        out = PlatformTarget::Android;
        return true;
    }
    if (eq_icase(text, "ios")) {
        out = PlatformTarget::iOS;
        return true;
    }
    if (eq_icase(text, "wasm") || eq_icase(text, "webassembly") || eq_icase(text, "emscripten")) {
        out = PlatformTarget::WebAssembly;
        return true;
    }
    return false;
}

PlatformTarget current_platform_target() noexcept {
#if defined(__EMSCRIPTEN__) || defined(__wasm__) || defined(STRATUM_TARGET_WASM)
    return PlatformTarget::WebAssembly;
#elif defined(__ANDROID__) || defined(STRATUM_TARGET_ANDROID)
    return PlatformTarget::Android;
#elif defined(STRATUM_TARGET_IOS)
    return PlatformTarget::iOS;
#elif defined(__APPLE__)
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    return PlatformTarget::iOS;
#else
    return PlatformTarget::MacOS;
#endif
#elif defined(_WIN32)
    return PlatformTarget::Windows;
#else
    return PlatformTarget::Linux;
#endif
}

std::string_view current_cpu_arch() noexcept {
#if defined(__wasm64__)
    return "wasm64";
#elif defined(__wasm32__) || defined(__EMSCRIPTEN__)
    return "wasm32";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm32";
#elif defined(__riscv)
    return "riscv64";
#else
    return "unknown";
#endif
}

std::string_view recommended_backend_name(PlatformTarget target) noexcept {
    switch (target) {
        case PlatformTarget::Linux:
        case PlatformTarget::Windows:
        case PlatformTarget::Android:
            return "vulkan";
        case PlatformTarget::MacOS:
        case PlatformTarget::iOS:
            return "metal";
        case PlatformTarget::WebAssembly:
            return "webgpu";
    }
    return "software";
}

bool platform_supports_backend(PlatformTarget target, std::string_view backend_name) noexcept {
    if (eq_icase(backend_name, "auto") || eq_icase(backend_name, "software") ||
        eq_icase(backend_name, "sw") || eq_icase(backend_name, "cpu")) {
        return true;
    }
    const bool is_wgpu = eq_icase(backend_name, "webgpu") || eq_icase(backend_name, "wgpu");
    switch (target) {
        case PlatformTarget::Linux:
            return eq_icase(backend_name, "vulkan") || eq_icase(backend_name, "vk") ||
                   eq_icase(backend_name, "opengl") || eq_icase(backend_name, "gl") ||
                   is_wgpu;
        case PlatformTarget::Windows:
            return eq_icase(backend_name, "vulkan") || eq_icase(backend_name, "vk") ||
                   eq_icase(backend_name, "d3d12") || eq_icase(backend_name, "dx12") ||
                   eq_icase(backend_name, "direct3d12") ||
                   eq_icase(backend_name, "opengl") || eq_icase(backend_name, "gl") ||
                   is_wgpu;
        case PlatformTarget::MacOS:
            return eq_icase(backend_name, "metal") || eq_icase(backend_name, "mtl") ||
                   eq_icase(backend_name, "vulkan") || eq_icase(backend_name, "vk") ||
                   eq_icase(backend_name, "opengl") || eq_icase(backend_name, "gl") ||
                   is_wgpu;
        case PlatformTarget::Android:
            return eq_icase(backend_name, "vulkan") || eq_icase(backend_name, "vk") ||
                   eq_icase(backend_name, "opengl") || eq_icase(backend_name, "gl");
        case PlatformTarget::iOS:
            return eq_icase(backend_name, "metal") || eq_icase(backend_name, "mtl");
        case PlatformTarget::WebAssembly:
            return is_wgpu;
    }
    return false;
}

PlatformCapabilities query_platform_capabilities_for(PlatformTarget target) {
    PlatformCapabilities caps{};
    caps.target = target;
    caps.arch = std::string(current_cpu_arch());
    caps.recommended_backend = std::string(recommended_backend_name(target));

    const unsigned hw_cores = std::thread::hardware_concurrency();
    caps.logical_cpu_cores = std::max<uint32_t>(1u, static_cast<uint32_t>(hw_cores));
    caps.is_mobile = (target == PlatformTarget::Android || target == PlatformTarget::iOS);
    caps.is_web = (target == PlatformTarget::WebAssembly);
    caps.has_touch = caps.is_mobile;
    caps.has_mouse_keyboard = !caps.is_mobile;
    caps.has_gamepad = true;
    caps.supports_dynamic_libraries = !caps.is_web && target != PlatformTarget::iOS;
    caps.supports_multithreading = !caps.is_web;
    caps.is_headless_env = detect_headless_environment(target);
    caps.dpi_scale = query_host_dpi_scale(target);

#if !defined(STRATUM_NO_SDL3) && !defined(__EMSCRIPTEN__)
    if (target == current_platform_target() && SDL_WasInit(SDL_INIT_GAMEPAD) != 0) {
        int gp_count = 0;
        if (SDL_JoystickID* ids = SDL_GetGamepads(&gp_count)) {
            caps.has_gamepad = (gp_count > 0);
            SDL_free(ids);
        }
    }
#endif

    return caps;
}

PlatformCapabilities query_platform_capabilities() {
    return query_platform_capabilities_for(current_platform_target());
}

} // namespace stratum::platform
