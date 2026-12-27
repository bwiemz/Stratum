#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace stratum::platform {

enum class PlatformTarget : uint8_t {
    Linux = 0,
    Windows = 1,
    MacOS = 2,
    Android = 3,
    iOS = 4,
    WebAssembly = 5
};

struct PlatformCapabilities {
    PlatformTarget target = PlatformTarget::Linux;
    std::string arch;
    float dpi_scale = 1.0f;
    bool has_touch = false;
    bool has_gamepad = false;
    bool has_mouse_keyboard = true;
    bool is_mobile = false;
    bool is_web = false;
    bool is_headless_env = false;
    bool supports_multithreading = true;
    bool supports_dynamic_libraries = true;
    uint32_t logical_cpu_cores = 1u;
    std::string recommended_backend;
};

[[nodiscard]] constexpr std::string_view to_string(PlatformTarget target) noexcept {
    switch (target) {
        case PlatformTarget::Linux: return "linux";
        case PlatformTarget::Windows: return "windows";
        case PlatformTarget::MacOS: return "macos";
        case PlatformTarget::Android: return "android";
        case PlatformTarget::iOS: return "ios";
        case PlatformTarget::WebAssembly: return "wasm";
    }
    return "unknown";
}

[[nodiscard]] bool parse_platform_target(std::string_view text, PlatformTarget& out) noexcept;

[[nodiscard]] PlatformTarget current_platform_target() noexcept;
[[nodiscard]] std::string_view current_cpu_arch() noexcept;
[[nodiscard]] std::string_view recommended_backend_name(PlatformTarget target) noexcept;
[[nodiscard]] bool platform_supports_backend(PlatformTarget target, std::string_view backend_name) noexcept;

[[nodiscard]] PlatformCapabilities query_platform_capabilities();
[[nodiscard]] PlatformCapabilities query_platform_capabilities_for(PlatformTarget target);

} // namespace stratum::platform
