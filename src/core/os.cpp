#include "stratum/core/os.hpp"

#include <cstdint>
#include <string>
#include <system_error>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <fcntl.h>
    #include <io.h>
    #include <stdio.h>
    #include <windows.h>
#else
    #include <dlfcn.h>
    #include <unistd.h>
#endif

namespace stratum::core {

#if defined(_WIN32)

namespace {

std::string format_win32_error(DWORD err_code) {
    if (err_code == 0) {
        return "no error";
    }
    LPSTR msg_buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD len = ::FormatMessageA(flags, nullptr, err_code, 0, reinterpret_cast<LPSTR>(&msg_buf), 0, nullptr);
    std::string out;
    if (len > 0 && msg_buf != nullptr) {
        out.assign(msg_buf, len);
        while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) {
            out.pop_back();
        }
        ::LocalFree(msg_buf);
    } else {
        out = "Win32 error " + std::to_string(static_cast<unsigned long>(err_code));
    }
    return out;
}

} // namespace

Result<void*> os_load_library(const std::filesystem::path& path) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_load_library: empty path"));
    }
    const std::wstring wpath = path.wstring();
    HMODULE mod = ::LoadLibraryW(wpath.c_str());
    if (!mod) {
        const DWORD err = ::GetLastError();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "LoadLibraryW failed for '" + path.string() + "': " + format_win32_error(err)));
    }
    return reinterpret_cast<void*>(mod);
}

Result<void*> os_get_symbol(void* lib_handle, std::string_view symbol_name) {
    if (!lib_handle || symbol_name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_get_symbol: invalid handle or symbol"));
    }
    std::string name(symbol_name);
    FARPROC proc = ::GetProcAddress(reinterpret_cast<HMODULE>(lib_handle), name.c_str());
    if (!proc) {
        const DWORD err = ::GetLastError();
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "GetProcAddress failed for '" + name + "': " + format_win32_error(err)));
    }
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(proc));
}

void os_unload_library(void* lib_handle) noexcept {
    if (lib_handle) {
        ::FreeLibrary(reinterpret_cast<HMODULE>(lib_handle));
    }
}

Status os_atomic_replace_file(const std::filesystem::path& tmp_path,
                              const std::filesystem::path& dst_path) {
    const std::wstring wtmp = tmp_path.wstring();
    const std::wstring wdst = dst_path.wstring();
    if (!::MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = ::GetLastError();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "MoveFileExW failed replacing '" + dst_path.string() + "': " + format_win32_error(err)));
    }
    return {};
}

uint64_t os_pid() noexcept {
    return static_cast<uint64_t>(::GetCurrentProcessId());
}

std::filesystem::path os_executable_path() {
    std::wstring buf(512u, L'\0');
    for (;;) {
        const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) {
            return {};
        }
        if (n < buf.size() - 1u) {
            buf.resize(n);
            return std::filesystem::path(buf);
        }
        if (buf.size() >= 32768u) {
            return {};
        }
        buf.resize(buf.size() * 2u, L'\0');
    }
}

std::filesystem::path os_temp_dir() {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    return ec ? std::filesystem::path(".") : dir;
}

void os_set_stdio_binary() noexcept {
    (void)::_setmode(::_fileno(stdin), _O_BINARY);
    (void)::_setmode(::_fileno(stdout), _O_BINARY);
}

Status os_set_executable_permission(const std::filesystem::path& /*path*/) {
    return {};
}

#else

Result<void*> os_load_library(const std::filesystem::path& path) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_load_library: empty path"));
    }
    ::dlerror();
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* err = ::dlerror();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "dlopen failed for '" + path.string() + "': " + (err ? err : "unknown error")));
    }
    return handle;
}

Result<void*> os_get_symbol(void* lib_handle, std::string_view symbol_name) {
    if (!lib_handle || symbol_name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_get_symbol: invalid handle or symbol"));
    }
    std::string name(symbol_name);
    ::dlerror();
    void* sym = ::dlsym(lib_handle, name.c_str());
    const char* err = ::dlerror();
    if (!sym || err != nullptr) {
        return std::unexpected(make_error(
            ErrorCode::NotFound,
            "dlsym failed for '" + name + "'" + (err ? (std::string(": ") + err) : std::string{})));
    }
    return sym;
}

void os_unload_library(void* lib_handle) noexcept {
    if (lib_handle) {
        ::dlclose(lib_handle);
    }
}

Status os_atomic_replace_file(const std::filesystem::path& tmp_path,
                              const std::filesystem::path& dst_path) {
    std::error_code ec;
    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Atomic rename failed replacing '" + dst_path.string() + "': " + ec.message()));
    }
    return {};
}

uint64_t os_pid() noexcept {
    return static_cast<uint64_t>(::getpid());
}

std::filesystem::path os_executable_path() {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) {
        return {};
    }
    return exe;
}

std::filesystem::path os_temp_dir() {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (!ec && !dir.empty()) {
        return dir;
    }
    return std::filesystem::path("/tmp");
}

void os_set_stdio_binary() noexcept {
    // POSIX streams are binary by default; no CRLF translation occurs.
}

Status os_set_executable_permission(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::permissions(
        path,
        std::filesystem::perms::owner_exec |
        std::filesystem::perms::group_exec |
        std::filesystem::perms::others_exec,
        std::filesystem::perm_options::add,
        ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed setting executable permission on '" + path.string() + "': " + ec.message()));
    }
    return {};
}

#endif

} // namespace stratum::core
