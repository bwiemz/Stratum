#pragma once

#include "stratum/mcp/authoring_api.hpp"

#include <memory>

namespace stratum::mcp {

// Creates the headless Vulkan GPU backend (render.capture + GPU profiler.capture)
// available in full builds (when STRATUM_NO_VULKAN is not enabled).
[[nodiscard]] std::unique_ptr<IMcpGpuBackend> create_vulkan_mcp_backend();

} // namespace stratum::mcp
