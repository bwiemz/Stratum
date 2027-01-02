#pragma once

#include "stratum/rhi/vk_loader.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace stratum::test {

inline std::string env_or_empty(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string{};
}

// True when the Khronos validation layer can be loaded. If the Vulkan loader does not find one by itself, this points it
// at the copy shipped with the Android emulator, when that is installed. `layer_dir` receives the folder in use, or
// stays empty for a system-wide install.
inline bool ensure_validation_layer(bool need_sync_validation = false, std::string* layer_dir = nullptr) {
    const auto usable = [need_sync_validation] {
        const rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available && (avail.sync_validation_available || !need_sync_validation);
    };
    const auto report_dir = [layer_dir] {
        if (layer_dir == nullptr) return;
        *layer_dir = env_or_empty("VK_ADD_LAYER_PATH");
        if (layer_dir->empty()) *layer_dir = env_or_empty("VK_LAYER_PATH");
    };
    if (layer_dir != nullptr) layer_dir->clear();
    if (usable()) {
        report_dir();
        return true;
    }
#if !defined(_WIN32)
    const std::string home = env_or_empty("HOME");
    for (const std::string& sdk : {env_or_empty("ANDROID_HOME"), env_or_empty("ANDROID_SDK_ROOT"),
                                   home.empty() ? std::string{} : home + "/Android/Sdk"}) {
        if (sdk.empty()) continue;
        const std::filesystem::path dir = std::filesystem::path(sdk) / "emulator/lib64/vulkan/layers";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(dir / "VkLayer_khronos_validation.json", ec)) continue;
        (void)::setenv("VK_ADD_LAYER_PATH", dir.c_str(), 1);
        if (env_or_empty("VK_LAYER_PATH").empty()) (void)::setenv("VK_LAYER_PATH", dir.c_str(), 1);
        if (usable()) {
            report_dir();
            return true;
        }
    }
#endif
    return false;
}

} // namespace stratum::test
