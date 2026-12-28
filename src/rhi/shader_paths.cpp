#include "stratum/rhi/shader_paths.hpp"
#include "stratum/core/os.hpp"

#include <cstdlib>
#include <fstream>
#include <system_error>
#include <utility>

namespace stratum::rhi {

namespace {

constexpr uint32_t kSpirvMagicWord = 0x07230203u;

bool directory_has_spv(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        return false;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            break;
        }
        std::error_code file_ec;
        if (entry.is_regular_file(file_ec) && !file_ec && entry.path().extension() == ".spv") {
            return true;
        }
    }
    return false;
}

bool candidate_matches(const std::filesystem::path& dir,
                       std::string_view required_filename,
                       bool require_spv_files) {
    std::error_code ec;
    if (dir.empty() || !std::filesystem::is_directory(dir, ec) || ec) {
        return false;
    }
    if (!required_filename.empty()) {
        const std::filesystem::path target = dir / required_filename;
        return std::filesystem::is_regular_file(target, ec) && !ec;
    }
    if (require_spv_files) {
        return directory_has_spv(dir);
    }
    return true;
}

std::filesystem::path normalize_candidate(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::path norm = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !norm.empty()) {
        return norm;
    }
    return p.lexically_normal();
}

} // namespace

ShaderDirResolution resolve_shader_directory(const ShaderDiscoveryOptions& opts,
                                             std::string_view required_filename,
                                             bool require_spv_files) {
    ShaderDirResolution res{};

    auto try_candidate = [&](const std::filesystem::path& raw_dir, ShaderSearchSource source) -> bool {
        if (raw_dir.empty()) {
            return false;
        }
        const std::filesystem::path dir = raw_dir.lexically_normal();
        res.searched_paths.push_back(dir);
        if (candidate_matches(dir, required_filename, require_spv_files)) {
            res.directory = normalize_candidate(dir);
            res.source = source;
            return true;
        }
        return false;
    };

    // Priority 1: Explicit STRATUM_SHADER_DIR environment variable (or unit-test override)
    if (opts.use_env_override) {
        if (!opts.env_shader_dir_override.empty() &&
            try_candidate(std::filesystem::path(opts.env_shader_dir_override),
                          ShaderSearchSource::EnvOverride)) {
            return res;
        }
    } else if (const char* env_dir = std::getenv("STRATUM_SHADER_DIR");
               env_dir != nullptr && env_dir[0] != '\0') {
        if (try_candidate(std::filesystem::path(env_dir), ShaderSearchSource::EnvOverride)) {
            return res;
        }
    }

    // Priority 2: Executable-relative paths
    const std::filesystem::path exe_path =
        opts.executable_path.empty() ? core::os_executable_path() : opts.executable_path;
    if (!exe_path.empty() && exe_path.has_parent_path()) {
        const std::filesystem::path exe_dir = exe_path.parent_path();
        if (try_candidate(exe_dir / "shaders", ShaderSearchSource::ExecutableLocal)) {
            return res;
        }
        if (exe_dir.has_parent_path()) {
            const std::filesystem::path parent1 = exe_dir.parent_path();
            if (try_candidate(parent1 / "shaders", ShaderSearchSource::ExecutableLocal)) {
                return res;
            }
            if (try_candidate(parent1 / "share" / "stratum" / "shaders",
                              ShaderSearchSource::InstallShareRelative)) {
                return res;
            }
            if (parent1.has_parent_path()) {
                const std::filesystem::path parent2 = parent1.parent_path();
                if (try_candidate(parent2 / "share" / "stratum" / "shaders",
                                  ShaderSearchSource::InstallShareRelative)) {
                    return res;
                }
            }
        }
    }

    // Priority 3: Working-directory relative (`./shaders`)
    std::error_code cwd_ec;
    const std::filesystem::path cwd =
        opts.working_dir.empty() ? std::filesystem::current_path(cwd_ec) : opts.working_dir;
    if (!cwd_ec && !cwd.empty()) {
        if (try_candidate(cwd / "shaders", ShaderSearchSource::WorkingDirRelative)) {
            return res;
        }
    }

    // Priority 4: Optional caller-provided build-tree fallback
    if (!opts.fallback_dir.empty()) {
        if (try_candidate(opts.fallback_dir, ShaderSearchSource::BuildTreeFallback)) {
            return res;
        }
    }

    return res;
}

Result<std::filesystem::path> resolve_shader_file(std::string_view shader_filename,
                                                  const ShaderDiscoveryOptions& opts) {
    if (shader_filename.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "resolve_shader_file: empty filename"));
    }
    const ShaderDirResolution dir_res = resolve_shader_directory(opts, shader_filename, true);
    if (dir_res.directory.empty()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Compiled shader not found in relocatable search paths: " + std::string(shader_filename)));
    }
    return dir_res.directory / shader_filename;
}

Result<std::vector<uint32_t>> load_spirv_binary(const std::filesystem::path& spv_path) {
    if (spv_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "load_spirv_binary: empty path"));
    }
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "Failed to open SPIR-V binary: " + spv_path.string()));
    }
    const std::streamoff file_size = ifs.tellg();
    if (file_size < 20 || (file_size % 4) != 0) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Invalid SPIR-V binary size (must be >= 20 bytes and 4-byte aligned): " + spv_path.string()));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(file_size) / sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(file_size));
    if (!ifs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed reading SPIR-V binary: " + spv_path.string()));
    }
    if (words[0] != kSpirvMagicWord) {
        return std::unexpected(make_error(
            ErrorCode::ParseError,
            "Invalid SPIR-V magic word in: " + spv_path.string()));
    }
    return words;
}

Result<std::vector<uint32_t>> load_runtime_shader_spirv(std::string_view shader_filename,
                                                        const ShaderDiscoveryOptions& opts) {
    auto path_res = resolve_shader_file(shader_filename, opts);
    if (!path_res) {
        return std::unexpected(path_res.error());
    }
    return load_spirv_binary(*path_res);
}

} // namespace stratum::rhi
