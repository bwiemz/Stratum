#pragma once

#include "stratum/core/error.hpp"

#include <concepts>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifndef STRATUM_EXPORT
    #if defined(_WIN32)
        #define STRATUM_EXPORT __declspec(dllexport)
    #else
        #define STRATUM_EXPORT __attribute__((visibility("default")))
    #endif
#endif

namespace stratum::core {

// Portable, compiler-agnostic overflow-checked unsigned arithmetic (GCC/Clang/MSVC).
template <std::unsigned_integral T>
[[nodiscard]] constexpr bool checked_add(T a, T b, T& out) noexcept {
    if (b > std::numeric_limits<T>::max() - a) {
        return false;
    }
    out = static_cast<T>(a + b);
    return true;
}

template <std::unsigned_integral T>
[[nodiscard]] constexpr bool checked_mul(T a, T b, T& out) noexcept {
    if (a != 0 && b > std::numeric_limits<T>::max() / a) {
        return false;
    }
    out = static_cast<T>(a * b);
    return true;
}

[[nodiscard]] constexpr std::string_view os_platform_name() noexcept {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#else
    return "linux";
#endif
}

[[nodiscard]] constexpr std::string_view os_shared_library_extension() noexcept {
#if defined(_WIN32)
    return ".dll";
#elif defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

[[nodiscard]] constexpr bool os_is_shared_library_extension(std::string_view ext) noexcept {
    auto eq_icase = [](std::string_view a, std::string_view b) constexpr noexcept {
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
    };
    return eq_icase(ext, ".so") || eq_icase(ext, ".dll") || eq_icase(ext, ".dylib");
}

[[nodiscard]] constexpr std::string_view os_executable_extension() noexcept {
#if defined(_WIN32)
    return ".exe";
#else
    return "";
#endif
}

// Dynamic shared library loading (dlopen/dlsym/dlclose on POSIX, LoadLibraryW/GetProcAddress/FreeLibrary on Win32).
[[nodiscard]] Result<void*> os_load_library(const std::filesystem::path& path);
[[nodiscard]] Result<void*> os_get_symbol(void* lib_handle, std::string_view symbol_name);
void os_unload_library(void* lib_handle) noexcept;

// Atomically replaces `dst_path` with `tmp_path` (POSIX rename + parent directory fsync
// vs Win32 MoveFileExW(REPLACE_EXISTING | WRITE_THROUGH)).
[[nodiscard]] Status os_atomic_replace_file(const std::filesystem::path& tmp_path,
                                            const std::filesystem::path& dst_path);

// Syncs a directory's metadata to durable storage (POSIX fsync(dir_fd); no-op on Win32).
[[nodiscard]] Status os_sync_directory(const std::filesystem::path& dir_path);

// Writes `bytes` to a collision-proof exclusive temporary file in `dst_path`'s parent directory,
// flushes file data to durable storage (`fsync` on POSIX / `FlushFileBuffers` on Win32),
// and atomically replaces `dst_path` (with parent-directory `fsync` on POSIX).
// Cleans up the temporary file automatically on any failure.
[[nodiscard]] Status os_write_file_atomic_durable(const std::filesystem::path& dst_path,
                                                  std::string_view bytes,
                                                  std::string_view tmp_tag = "tmp");

// Returns current process ID (getpid on POSIX, GetCurrentProcessId on Win32).
[[nodiscard]] uint64_t os_pid() noexcept;

// Returns current host name (gethostname on POSIX, GetComputerNameA on Win32).
[[nodiscard]] std::string os_hostname();

// Returns absolute path to the currently running executable (read_symlink("/proc/self/exe") vs GetModuleFileNameW).
[[nodiscard]] std::filesystem::path os_executable_path();

// std::filesystem::weakly_canonical for a file that another process may delete at any moment, such as a lock file.
// The standard function fails with "not found" if the file disappears during the call; this one resolves the path
// as that of a missing file.
[[nodiscard]] std::filesystem::path os_weakly_canonical(const std::filesystem::path& path, std::error_code& ec);

// Returns a writable temporary directory.
[[nodiscard]] std::filesystem::path os_temp_dir();

// Switches stdin and stdout to binary mode on Windows so Content-Length framing is never corrupted by CRLF translation.
void os_set_stdio_binary() noexcept;

// Marks a script file executable on POSIX (no-op on Windows).
[[nodiscard]] Status os_set_executable_permission(const std::filesystem::path& path);

// Spawns a child process directly (no shell interpolation) and returns its exit code.
// Captures combined stdout/stderr into `out_output` if non-null.
// When `working_dir` is non-empty, executes the child with `working_dir` as its CWD.
[[nodiscard]] Result<int> os_run_process(const std::filesystem::path& executable,
                                         const std::vector<std::string>& args,
                                         std::string* out_output = nullptr,
                                         const std::filesystem::path& working_dir = {});

// Searches PATH (and optional extra candidate paths) for an executable binary.
[[nodiscard]] std::filesystem::path os_find_executable(std::string_view name);

} // namespace stratum::core
