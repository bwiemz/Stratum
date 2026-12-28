#pragma once

#include "stratum/core/error.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

enum class ShaderSearchSource : uint8_t {
    None = 0,
    EnvOverride,          // Explicit STRATUM_SHADER_DIR environment variable
    ExecutableLocal,      // <exe_dir>/shaders
    InstallShareRelative, // <exe_dir>/../share/stratum/shaders or <exe_dir>/../../share/stratum/shaders
    WorkingDirRelative,   // <cwd>/shaders
    BuildTreeFallback     // Optional caller-provided fallback directory
};

[[nodiscard]] constexpr std::string_view to_string(ShaderSearchSource source) noexcept {
    switch (source) {
        case ShaderSearchSource::None: return "none";
        case ShaderSearchSource::EnvOverride: return "env_override";
        case ShaderSearchSource::ExecutableLocal: return "executable_local";
        case ShaderSearchSource::InstallShareRelative: return "install_share_relative";
        case ShaderSearchSource::WorkingDirRelative: return "working_dir_relative";
        case ShaderSearchSource::BuildTreeFallback: return "build_tree_fallback";
    }
    return "none";
}

struct ShaderDiscoveryOptions {
    // Override executable path (when empty, queries core::os_executable_path()).
    std::filesystem::path executable_path;
    // Override current working directory (when empty, queries std::filesystem::current_path()).
    std::filesystem::path working_dir;
    // When true, uses `env_shader_dir_override` instead of std::getenv("STRATUM_SHADER_DIR").
    bool use_env_override = false;
    std::string env_shader_dir_override;
    // Optional caller-supplied fallback checked ONLY if priority 1..3 do not match.
    // The engine itself never hardcodes build/source tree paths.
    std::filesystem::path fallback_dir;
};

struct ShaderDirResolution {
    std::filesystem::path directory;
    ShaderSearchSource source = ShaderSearchSource::None;
    std::vector<std::filesystem::path> searched_paths;
};

// Discovers the runtime compiled-shader (.spv) directory in strict relocatable priority order:
//   1. STRATUM_SHADER_DIR environment variable (if set & exists)
//   2. Executable-relative: <exe_dir>/shaders, <exe_dir>/../share/stratum/shaders,
//                           <exe_dir>/../../share/stratum/shaders
//   3. CWD-relative: <cwd>/shaders
//   4. Optional caller-provided fallback_dir (only if 1..3 did not find a valid shader dir)
// When `required_filename` is non-empty, accepts a candidate only if that file exists inside it.
// Otherwise, when `require_spv_files` is true, accepts a candidate only if it contains at least one `.spv` file.
[[nodiscard]] ShaderDirResolution resolve_shader_directory(
    const ShaderDiscoveryOptions& opts = {},
    std::string_view required_filename = {},
    bool require_spv_files = true);

// Resolves a specific compiled shader filename (e.g., "pbr.vert.spv") using the relocatable priority order above.
[[nodiscard]] Result<std::filesystem::path> resolve_shader_file(
    std::string_view shader_filename,
    const ShaderDiscoveryOptions& opts = {});

// Loads a SPIR-V binary (.spv) file from disk and validates 4-byte alignment + SPIR-V magic (0x07230203).
[[nodiscard]] Result<std::vector<uint32_t>> load_spirv_binary(
    const std::filesystem::path& spv_path);

// Resolves `shader_filename` via `resolve_shader_file()` and loads its validated SPIR-V words.
// Returns ErrorCode::NotFound if no external .spv file exists on disk.
[[nodiscard]] Result<std::vector<uint32_t>> load_runtime_shader_spirv(
    std::string_view shader_filename,
    const ShaderDiscoveryOptions& opts = {});

} // namespace stratum::rhi
