#include "stratum/core/os.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__APPLE__) && defined(__has_include)
    #if __has_include(<TargetConditionals.h>)
        #include <TargetConditionals.h>
    #endif
#endif

#if defined(__EMSCRIPTEN__) || defined(__wasm__) || defined(STRATUM_TARGET_WASM)
    #define STRATUM_OS_WASM 1
#else
    #define STRATUM_OS_WASM 0
#endif

#if defined(STRATUM_TARGET_IOS) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    #define STRATUM_OS_IOS 1
#else
    #define STRATUM_OS_IOS 0
#endif

#if defined(__ANDROID__) || defined(STRATUM_TARGET_ANDROID)
    #define STRATUM_OS_ANDROID 1
#else
    #define STRATUM_OS_ANDROID 0
#endif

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
    #include <cerrno>
    #if !STRATUM_OS_WASM && !STRATUM_OS_IOS
        #include <dlfcn.h>
    #endif
    #include <fcntl.h>
    #if defined(__APPLE__) && !STRATUM_OS_WASM
        #include <mach-o/dyld.h>
    #endif
    #if !STRATUM_OS_WASM && !STRATUM_OS_IOS
        #include <sys/wait.h>
    #endif
    #include <unistd.h>
#endif

namespace stratum::core {

std::filesystem::path os_weakly_canonical(const std::filesystem::path& path, std::error_code& ec) {
    constexpr int kMaxTries = 32;
    for (int i = 0; i < kMaxTries; ++i) {
        std::filesystem::path resolved = std::filesystem::weakly_canonical(path, ec);
        // libstdc++ can also return an empty path without an error.
        bool vanished = ec == std::errc::no_such_file_or_directory || (!ec && resolved.empty() && !path.empty());
#if defined(_WIN32)
        // Opening a file whose deletion is pending is denied. NTFS names a file that is deleted while it is open as an
        // entry of its deleted-files folder, and the call then succeeds with that path.
        vanished = vanished || ec == std::errc::permission_denied ||
                   resolved.native().find(L"\\$Extend\\$Deleted\\") != std::wstring::npos;
#endif
        if (!vanished) {
            return resolved;
        }
    }
    if (!ec) {
        ec = std::make_error_code(std::errc::no_such_file_or_directory);
    }
    return {};
}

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

namespace {

// Win32 accepts paths of 260 characters or more only in this form. A temporary file needs it although its target does
// not: its name is that of the target plus about 40 characters.
std::wstring extended_length_path(const std::filesystem::path& path) {
    const std::wstring plain = path.wstring();
    const DWORD size = ::GetFullPathNameW(plain.c_str(), 0u, nullptr, nullptr);
    if (size == 0u) {
        return plain;
    }
    std::wstring full(size, L'\0');
    const DWORD length = ::GetFullPathNameW(plain.c_str(), size, full.data(), nullptr);
    if (length == 0u || length >= size) {
        return plain;
    }
    full.resize(length);
    if (full.starts_with(L"\\\\?\\") || full.starts_with(L"\\\\.\\")) {
        return full;
    }
    return full.starts_with(L"\\\\") ? L"\\\\?\\UNC" + full.substr(1u) : L"\\\\?\\" + full;
}

} // namespace

Status os_atomic_replace_file(const std::filesystem::path& tmp_path,
                              const std::filesystem::path& dst_path) {
    const std::wstring wtmp = extended_length_path(tmp_path);
    const std::wstring wdst = dst_path.wstring();
    DWORD last_err = 0;
    // The replacement is refused as long as someone has the target open, for example to read it.
    constexpr ULONGLONG kMaxWaitMs = 1000u;
    const ULONGLONG start_ms = ::GetTickCount64();
    for (int attempt = 0; attempt == 0 || ::GetTickCount64() - start_ms < kMaxWaitMs; ++attempt) {
        if (::MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return {};
        }
        last_err = ::GetLastError();
        if (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_ACCESS_DENIED) {
            break;
        }
        const DWORD attributes = ::GetFileAttributesW(wdst.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES &&
            (attributes & (FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_DIRECTORY)) != 0u) {
            break; // waiting does not help
        }
        ::Sleep(static_cast<DWORD>(attempt < 5 ? 1 : 4));
    }
    return std::unexpected(make_error(
        ErrorCode::IoError,
        "MoveFileExW failed replacing '" + dst_path.string() + "': " + format_win32_error(last_err)));
}

Status os_sync_directory(const std::filesystem::path& /*dir_path*/) {
    // Win32 MoveFileExW(..., MOVEFILE_WRITE_THROUGH) handles directory metadata durability.
    return {};
}

Status os_write_file_atomic_durable(const std::filesystem::path& dst_path,
                                    std::string_view bytes,
                                    std::string_view tmp_tag) {
    if (dst_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_write_file_atomic_durable: empty path"));
    }
    {
        std::error_code ec;
        if (std::filesystem::exists(dst_path, ec) && !ec &&
            std::filesystem::is_directory(dst_path, ec) && !ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target path is a directory: " + dst_path.string()));
        }
    }
    if (dst_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create parent directory for '" + dst_path.string() + "': " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_atomic_write_seq{0u};
    const uint64_t pid = os_pid();
    const uint64_t tid_hash = static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::string_view tag = tmp_tag.empty() ? std::string_view("tmp") : tmp_tag;

    std::filesystem::path tmp_path;
    HANDLE h = INVALID_HANDLE_VALUE;
    DWORD last_err = 0;
    for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
        const uint64_t seq = s_atomic_write_seq.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t nonce = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()) ^ (tid_hash << 1u) ^ seq;
        tmp_path = dst_path;
        tmp_path += std::format(".{}.{}.{:x}.{}.{:x}", tag, pid, tid_hash & 0xFFFFFFFFULL, seq, nonce & 0xFFFFFFFFULL);
        const std::wstring wtmp = extended_length_path(tmp_path);
        h = ::CreateFileW(
            wtmp.c_str(),
            GENERIC_WRITE,
            0,
            nullptr,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            break;
        }
        last_err = ::GetLastError();
        if (last_err != ERROR_FILE_EXISTS && last_err != ERROR_ALREADY_EXISTS) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "CreateFileW failed for temp file '" + tmp_path.string() + "': " + format_win32_error(last_err)));
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed creating unique temp file for '" + dst_path.string() + "': " + format_win32_error(last_err)));
    }

    struct WinTempCleanup {
        std::filesystem::path p;
        HANDLE handle = INVALID_HANDLE_VALUE;
        bool remove_on_exit = true;

        ~WinTempCleanup() noexcept {
            if (handle != INVALID_HANDLE_VALUE) {
                ::CloseHandle(handle);
                handle = INVALID_HANDLE_VALUE;
            }
            if (remove_on_exit && !p.empty()) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    } cleanup{extended_length_path(tmp_path), h, true};

    size_t offset = 0u;
    while (offset < bytes.size()) {
        const size_t remaining = bytes.size() - offset;
        const DWORD chunk = remaining > static_cast<size_t>(std::numeric_limits<DWORD>::max())
            ? std::numeric_limits<DWORD>::max()
            : static_cast<DWORD>(remaining);
        DWORD written = 0u;
        if (!::WriteFile(cleanup.handle, bytes.data() + offset, chunk, &written, nullptr) || written == 0u) {
            const DWORD err = ::GetLastError();
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "WriteFile failed for temp file '" + tmp_path.string() + "': " + format_win32_error(err)));
        }
        offset += static_cast<size_t>(written);
    }

    if (!::FlushFileBuffers(cleanup.handle)) {
        const DWORD err = ::GetLastError();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "FlushFileBuffers failed for temp file '" + tmp_path.string() + "': " + format_win32_error(err)));
    }

    if (!::CloseHandle(cleanup.handle)) {
        const DWORD err = ::GetLastError();
        cleanup.handle = INVALID_HANDLE_VALUE;
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "CloseHandle failed for temp file '" + tmp_path.string() + "': " + format_win32_error(err)));
    }
    cleanup.handle = INVALID_HANDLE_VALUE;

    if (auto st = os_atomic_replace_file(tmp_path, dst_path); !st) {
        return st;
    }
    cleanup.remove_on_exit = false;
    return {};
}

uint64_t os_pid() noexcept {
    return static_cast<uint64_t>(::GetCurrentProcessId());
}

std::string os_hostname() {
    char buf[256]{};
    DWORD len = static_cast<DWORD>(sizeof(buf));
    if (::GetComputerNameA(buf, &len) && len > 0u) {
        return std::string(buf, static_cast<size_t>(len));
    }
    return "unknown";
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

namespace {

std::wstring utf8_to_wstring(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int src_len = (utf8.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        ? std::numeric_limits<int>::max()
        : static_cast<int>(utf8.size());
    const int needed = ::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), src_len, nullptr, 0);
    if (needed <= 0) {
        std::wstring fallback;
        fallback.reserve(utf8.size());
        for (char ch : utf8) {
            fallback.push_back(static_cast<wchar_t>(static_cast<unsigned char>(ch)));
        }
        return fallback;
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    (void)::MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), src_len, out.data(), needed);
    return out;
}

std::wstring quote_win32_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out;
    out.push_back(L'"');
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
        } else if (c == L'"') {
            out.append(backslashes * 2u + 1u, L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            out.append(backslashes, L'\\');
            out.push_back(c);
            backslashes = 0;
        }
    }
    out.append(backslashes * 2u, L'\\');
    out.push_back(L'"');
    return out;
}

} // namespace

Result<int> os_run_process(const std::filesystem::path& executable,
                           const std::vector<std::string>& args,
                           std::string* out_output,
                           const std::filesystem::path& working_dir) {
    if (out_output) {
        out_output->clear();
    }
    if (executable.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_run_process: empty executable"));
    }

    std::wstring cmdline = quote_win32_arg(executable.wstring());
    for (const std::string& a : args) {
        cmdline.push_back(L' ');
        cmdline += quote_win32_arg(utf8_to_wstring(a));
    }
    const std::wstring wworkdir = working_dir.empty() ? std::wstring{} : working_dir.wstring();

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE pipe_read = nullptr;
    HANDLE pipe_write = nullptr;
    if (!::CreatePipe(&pipe_read, &pipe_write, &sa, 0)) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "CreatePipe failed: " + format_win32_error(::GetLastError())));
    }
    (void)::SetHandleInformation(pipe_read, HANDLE_FLAG_INHERIT, 0);

    HANDLE nul_input = ::CreateFileW(
        L"NUL",
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        &sa,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = pipe_write;
    si.hStdError = pipe_write;
    si.hStdInput = (nul_input != INVALID_HANDLE_VALUE) ? nul_input : nullptr;

    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back(L'\0');

    const BOOL ok = ::CreateProcessW(
        nullptr,
        mutable_cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW,
        nullptr,
        wworkdir.empty() ? nullptr : wworkdir.c_str(),
        &si,
        &pi);
    ::CloseHandle(pipe_write);
    if (nul_input != INVALID_HANDLE_VALUE) {
        ::CloseHandle(nul_input);
    }

    if (!ok) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(pipe_read);
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "CreateProcessW failed for '" + executable.string() + "': " + format_win32_error(err)));
    }

    char buf[4096];
    DWORD bytes_read = 0;
    while (::ReadFile(pipe_read, buf, sizeof(buf), &bytes_read, nullptr) && bytes_read > 0) {
        if (out_output && out_output->size() < 262144u) {
            out_output->append(buf, bytes_read);
        }
    }
    ::CloseHandle(pipe_read);

    ::WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    (void)::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}

std::filesystem::path os_find_executable(std::string_view name) {
    if (name.empty()) {
        return {};
    }
    const std::wstring wname = utf8_to_wstring(name);
    std::filesystem::path direct(wname);
    std::error_code ec;
    if (direct.has_parent_path() && std::filesystem::is_regular_file(direct, ec) && !ec) {
        return direct;
    }
    std::wstring buf(512u, L'\0');
    DWORD n = ::SearchPathW(nullptr, wname.c_str(), L".exe", static_cast<DWORD>(buf.size()), buf.data(), nullptr);
    if (n >= buf.size() && n <= 32768u) {
        buf.resize(n + 1u, L'\0');
        n = ::SearchPathW(nullptr, wname.c_str(), L".exe", static_cast<DWORD>(buf.size()), buf.data(), nullptr);
    }
    if (n > 0 && n < buf.size()) {
        buf.resize(n);
        return std::filesystem::path(buf);
    }
    return {};
}

#else

Result<void*> os_load_library(const std::filesystem::path& path) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_load_library: empty path"));
    }
#if STRATUM_OS_WASM
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "os_load_library is unsupported on WebAssembly target: " + path.string()));
#elif STRATUM_OS_IOS
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "os_load_library is restricted on Apple iOS target: " + path.string()));
#else
    ::dlerror();
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* err = ::dlerror();
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "dlopen failed for '" + path.string() + "': " + (err ? err : "unknown error")));
    }
    return handle;
#endif
}

Result<void*> os_get_symbol(void* lib_handle, std::string_view symbol_name) {
    if (!lib_handle || symbol_name.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_get_symbol: invalid handle or symbol"));
    }
#if STRATUM_OS_WASM || STRATUM_OS_IOS
    (void)lib_handle;
    (void)symbol_name;
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "os_get_symbol is unsupported on WebAssembly/iOS targets"));
#else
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
#endif
}

void os_unload_library(void* lib_handle) noexcept {
#if STRATUM_OS_WASM || STRATUM_OS_IOS
    (void)lib_handle;
#else
    if (lib_handle) {
        ::dlclose(lib_handle);
    }
#endif
}

Status os_sync_directory(const std::filesystem::path& dir_path) {
    const std::filesystem::path target = dir_path.empty() ? std::filesystem::path(".") : dir_path;
    int flags = O_RDONLY | O_CLOEXEC;
#if defined(O_DIRECTORY)
    flags |= O_DIRECTORY;
#endif
    int fd = -1;
    do {
        fd = ::open(target.c_str(), flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        const int err = errno;
        if (err == EINVAL || err == EROFS || err == EACCES || err == EPERM || err == ENOTSUP) {
            return {};
        }
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "open() failed syncing directory '" + target.string() + "': " +
                std::error_code(err, std::generic_category()).message()));
    }

    int rc = 0;
    do {
        rc = ::fsync(fd);
    } while (rc < 0 && errno == EINTR);
    const int sync_err = (rc < 0) ? errno : 0;
    ::close(fd);
    if (rc < 0 && sync_err != EINVAL && sync_err != EROFS && sync_err != EBADF && sync_err != ENOTSUP) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "fsync() failed on directory '" + target.string() + "': " +
                std::error_code(sync_err, std::generic_category()).message()));
    }
    return {};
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
    const std::filesystem::path parent = dst_path.has_parent_path()
        ? dst_path.parent_path()
        : std::filesystem::path(".");
    if (auto sync_st = os_sync_directory(parent); !sync_st) {
        return sync_st;
    }
    return {};
}

Status os_write_file_atomic_durable(const std::filesystem::path& dst_path,
                                    std::string_view bytes,
                                    std::string_view tmp_tag) {
    if (dst_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_write_file_atomic_durable: empty path"));
    }
    {
        std::error_code ec;
        if (std::filesystem::exists(dst_path, ec) && !ec &&
            std::filesystem::is_directory(dst_path, ec) && !ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Target path is a directory: " + dst_path.string()));
        }
    }
    if (dst_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dst_path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create parent directory for '" + dst_path.string() + "': " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_atomic_write_seq{0u};
    const uint64_t pid = os_pid();
    const uint64_t tid_hash = static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const std::string_view tag = tmp_tag.empty() ? std::string_view("tmp") : tmp_tag;

    std::filesystem::path tmp_path;
    int fd = -1;
    int last_err = 0;
    for (uint32_t attempt = 0u; attempt < 32u; ++attempt) {
        const uint64_t seq = s_atomic_write_seq.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t nonce = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()) ^ (tid_hash << 1u) ^ seq;
        tmp_path = dst_path;
        tmp_path += std::format(".{}.{}.{:x}.{}.{:x}", tag, pid, tid_hash & 0xFFFFFFFFULL, seq, nonce & 0xFFFFFFFFULL);
        do {
            fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0644);
        } while (fd < 0 && errno == EINTR);
        if (fd >= 0) {
            break;
        }
        last_err = errno;
        if (last_err != EEXIST) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "open(O_CREAT|O_EXCL) failed for temp file '" + tmp_path.string() + "': " +
                    std::error_code(last_err, std::generic_category()).message()));
        }
    }
    if (fd < 0) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed creating unique temp file for '" + dst_path.string() + "': " +
                std::error_code(last_err, std::generic_category()).message()));
    }

    struct PosixTempCleanup {
        std::filesystem::path p;
        int file_fd = -1;
        bool remove_on_exit = true;

        ~PosixTempCleanup() noexcept {
            if (file_fd >= 0) {
                ::close(file_fd);
                file_fd = -1;
            }
            if (remove_on_exit && !p.empty()) {
                std::error_code ec;
                std::filesystem::remove(p, ec);
            }
        }
    } cleanup{tmp_path, fd, true};

    size_t written_total = 0u;
    while (written_total < bytes.size()) {
        const ssize_t n = ::write(cleanup.file_fd, bytes.data() + written_total, bytes.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            const int err = errno;
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "write() failed for temp file '" + tmp_path.string() + "': " +
                    std::error_code(err, std::generic_category()).message()));
        }
        if (n == 0) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Short zero write to temp file '" + tmp_path.string() + "'"));
        }
        written_total += static_cast<size_t>(n);
    }

    int sync_rc = 0;
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    sync_rc = ::fcntl(cleanup.file_fd, F_FULLFSYNC);
    if (sync_rc < 0) {
        do {
            sync_rc = ::fsync(cleanup.file_fd);
        } while (sync_rc < 0 && errno == EINTR);
    }
#else
    do {
        sync_rc = ::fsync(cleanup.file_fd);
    } while (sync_rc < 0 && errno == EINTR);
#endif
    if (sync_rc < 0) {
        const int err = errno;
        if (err != EINVAL && err != EROFS && err != ENOTSUP) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "fsync() failed for temp file '" + tmp_path.string() + "': " +
                    std::error_code(err, std::generic_category()).message()));
        }
    }

    const int close_rc = ::close(cleanup.file_fd);
    cleanup.file_fd = -1;
    if (close_rc < 0 && errno != EINTR) {
        const int err = errno;
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "close() failed for temp file '" + tmp_path.string() + "': " +
                std::error_code(err, std::generic_category()).message()));
    }

    if (auto st = os_atomic_replace_file(tmp_path, dst_path); !st) {
        return st;
    }
    cleanup.remove_on_exit = false;
    return {};
}

uint64_t os_pid() noexcept {
#if STRATUM_OS_WASM
    return 1ULL;
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

std::string os_hostname() {
#if STRATUM_OS_WASM
    return "wasm";
#else
    char buf[256]{};
    if (::gethostname(buf, sizeof(buf) - 1u) == 0) {
        buf[sizeof(buf) - 1u] = '\0';
        if (buf[0] != '\0') {
            return std::string(buf);
        }
    }
#if STRATUM_OS_ANDROID
    return "android";
#elif STRATUM_OS_IOS
    return "ios";
#else
    return "unknown";
#endif
#endif
}

std::filesystem::path os_executable_path() {
#if STRATUM_OS_WASM
    return {};
#elif defined(__APPLE__)
    uint32_t size = 1024u;
    std::vector<char> buf(static_cast<size_t>(size), '\0');
    if (::_NSGetExecutablePath(buf.data(), &size) != 0) {
        if (size == 0u || size > 65536u) {
            return {};
        }
        buf.assign(static_cast<size_t>(size) + 1u, '\0');
        if (::_NSGetExecutablePath(buf.data(), &size) != 0) {
            return {};
        }
    }
    buf.back() = '\0';
    std::filesystem::path raw(buf.data());
    std::error_code ec;
    std::filesystem::path resolved = std::filesystem::canonical(raw, ec);
    if (!ec && !resolved.empty()) {
        return resolved;
    }
    ec.clear();
    resolved = std::filesystem::weakly_canonical(raw, ec);
    return (!ec && !resolved.empty()) ? resolved : raw.lexically_normal();
#elif STRATUM_OS_IOS
    return {};
#elif STRATUM_OS_ANDROID
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || exe.empty()) {
        return {};
    }
    return exe;
#else
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) {
        return {};
    }
    return exe;
#endif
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

Result<int> os_run_process(const std::filesystem::path& executable,
                           const std::vector<std::string>& args,
                           std::string* out_output,
                           const std::filesystem::path& working_dir) {
    if (out_output) {
        out_output->clear();
    }
    if (executable.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "os_run_process: empty executable"));
    }
#if STRATUM_OS_WASM || STRATUM_OS_IOS
    (void)args;
    (void)working_dir;
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "os_run_process (fork/exec) is unsupported on WebAssembly/iOS targets"));
#else
    int pipe_fds[2]{-1, -1};
    if (::pipe(pipe_fds) != 0) {
        return std::unexpected(make_error(ErrorCode::IoError, "pipe() failed in os_run_process"));
    }

    const std::string exe_str = executable.string();
    const std::string workdir_str = working_dir.empty() ? std::string{} : working_dir.string();
    std::vector<std::string> argv_storage;
    argv_storage.reserve(args.size() + 1u);
    argv_storage.push_back(exe_str);
    for (const std::string& a : args) {
        argv_storage.push_back(a);
    }
    std::vector<char*> argv_ptrs;
    argv_ptrs.reserve(argv_storage.size() + 1u);
    for (std::string& s : argv_storage) {
        argv_ptrs.push_back(s.data());
    }
    argv_ptrs.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        return std::unexpected(make_error(ErrorCode::IoError, "fork() failed in os_run_process"));
    }

    if (pid == 0) {
        ::close(pipe_fds[0]);
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        (void)::dup2(pipe_fds[1], STDOUT_FILENO);
        (void)::dup2(pipe_fds[1], STDERR_FILENO);
        ::close(pipe_fds[1]);
        if (!workdir_str.empty() && ::chdir(workdir_str.c_str()) != 0) {
            ::_exit(126);
        }
        ::execvp(exe_str.c_str(), argv_ptrs.data());
        ::_exit(127);
    }

    ::close(pipe_fds[1]);
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(pipe_fds[0], buf, sizeof(buf));
        if (n > 0) {
            if (out_output && out_output->size() < 262144u) {
                out_output->append(buf, static_cast<size_t>(n));
            }
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(pipe_fds[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return std::unexpected(make_error(ErrorCode::IoError, "waitpid() failed in os_run_process"));
        }
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return -1;
#endif
}

std::filesystem::path os_find_executable(std::string_view name) {
    if (name.empty()) {
        return {};
    }
#if STRATUM_OS_WASM || STRATUM_OS_IOS
    return {};
#else
    std::filesystem::path direct(name);
    std::error_code ec;
    if (direct.has_parent_path()) {
        if (std::filesystem::is_regular_file(direct, ec) && !ec &&
            ::access(direct.c_str(), X_OK) == 0) {
            return direct;
        }
        return {};
    }
    const char* path_env = std::getenv("PATH");
    if (path_env != nullptr) {
        std::string_view pv(path_env);
        size_t pos = 0;
        while (pos <= pv.size()) {
            const size_t colon = pv.find(':', pos);
            const std::string_view dir = (colon == std::string_view::npos)
                ? pv.substr(pos)
                : pv.substr(pos, colon - pos);
            if (!dir.empty()) {
                const std::filesystem::path cand = std::filesystem::path(dir) / direct;
                if (std::filesystem::is_regular_file(cand, ec) && !ec &&
                    ::access(cand.c_str(), X_OK) == 0) {
                    return cand;
                }
            }
            if (colon == std::string_view::npos) {
                break;
            }
            pos = colon + 1u;
        }
    }
    const std::filesystem::path usr_bin = std::filesystem::path("/usr/bin") / direct;
    if (std::filesystem::is_regular_file(usr_bin, ec) && !ec &&
        ::access(usr_bin.c_str(), X_OK) == 0) {
        return usr_bin;
    }
    return {};
#endif
}

#endif

} // namespace stratum::core
