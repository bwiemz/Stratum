#pragma once

#include "stratum/core/error.hpp"
#include "stratum/scene/json.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::scene {

enum class DeployIssueSeverity : uint8_t {
    Info = 0,
    Warning = 1,
    Error = 2
};

[[nodiscard]] constexpr std::string_view to_string(DeployIssueSeverity severity) noexcept {
    switch (severity) {
        case DeployIssueSeverity::Info:    return "info";
        case DeployIssueSeverity::Warning: return "warning";
        case DeployIssueSeverity::Error:   return "error";
    }
    return "error";
}

struct DeployVerifyIssue {
    DeployIssueSeverity severity = DeployIssueSeverity::Error;
    std::string category; // "manifest"|"checksum"|"path"|"launcher"|"dynamic_deps"|"plugin_abi"|"smoke_launch"|"binary"|"shader"
    std::string path;
    std::string message;
};

struct DeployVerifyOptions {
    std::filesystem::path bundle_dir;
    std::string target_platform = "auto"; // "auto" | "linux" | "windows" | "macos" | "all"
    bool check_checksums = true;
    bool check_launchers = true;
    bool check_dynamic_deps = true;
    bool smoke_launch = false;
    bool relocate_before_smoke = false;
    uint32_t smoke_frames = 10u;
    std::string smoke_backend = "auto"; // "auto" | "vulkan" | "opengl" | "software"
    std::vector<std::string> extra_args;
    std::vector<std::string> forbidden_path_substrings;
    bool require_nonblank_ppm = true;
};

struct DeployVerifyReport {
    bool passed = false;
    uint32_t checks_total = 0u;
    uint32_t checks_passed = 0u;
    std::string bundle_dir;
    std::string relocated_dir;
    std::string target_platform;
    uint32_t assets_verified = 0u;
    uint32_t shaders_verified = 0u;
    uint32_t plugins_verified = 0u;
    uint32_t launchers_verified = 0u;
    uint32_t binaries_verified = 0u;
    int smoke_exit_code = -1;
    uint64_t smoke_live_bytes = 0ULL;
    bool smoke_executed = false;
    bool smoke_ppm_verified = false;
    std::string smoke_output;
    std::vector<DeployVerifyIssue> issues;
};

// Pure-CPU RFC 6234 SHA-256 & FNV-1a64 file/buffer checksum utilities.
[[nodiscard]] std::string compute_sha256_hex(const void* data, size_t size);
[[nodiscard]] Result<std::string> compute_file_sha256_hex(const std::filesystem::path& path);
[[nodiscard]] Result<uint64_t> compute_file_fnv1a64(const std::filesystem::path& path);

// Strict relative POSIX path validation helper (rejects absolute paths, Windows drives, backslashes, `..` traversal).
[[nodiscard]] bool is_safe_bundle_relative_path(std::string_view rel_path) noexcept;

// Runs the 4-stage standalone deployment verification audit:
//   1. Manifest & Checksum Audit (manifest.json, main_scene, assets, shaders, plugins, binaries, launchers)
//   2. Cross-Platform Launcher Audit (run.sh, run.bat, run.command / .app bundle)
//   3. Dynamic Dependency & Plugin ABI Audit (ELF RPATH/RUNPATH, ldd/otool, PE check, STRATUM_PLUGIN_API_VERSION)
//   4. Optional Relocated Smoke Launch (isolated copy + unrelated CWD + exit 0 + live_bytes==0 + non-blank PPM)
[[nodiscard]] DeployVerifyReport verify_deployment_bundle(const DeployVerifyOptions& opts);
[[nodiscard]] DeployVerifyReport verify_deployment_bundle(const std::filesystem::path& bundle_dir,
                                                          DeployVerifyOptions opts = {});

// Structured RFC-8259 JSON serialization of a DeployVerifyReport.
[[nodiscard]] JsonValue deploy_verify_report_to_json(const DeployVerifyReport& report);
[[nodiscard]] std::string format_deploy_verify_report_json(const DeployVerifyReport& report, int indent = 2);

} // namespace stratum::scene
