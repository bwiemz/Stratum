#include "stratum/core/os.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <system_error>
#include <vector>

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
    #include <dlfcn.h>
    #include <fcntl.h>
    #include <sys/wait.h>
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
    DWORD last_err = 0;
    for (int attempt = 0; attempt < 25; ++attempt) {
        if (::MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return {};
        }
        last_err = ::GetLastError();
        if (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_ACCESS_DENIED) {
            break;
        }
        ::Sleep(static_cast<DWORD>(attempt < 5 ? 1 : 4));
    }
    return std::unexpected(make_error(
        ErrorCode::IoError,
        "MoveFileExW failed replacing '" + dst_path.string() + "': " + format_win32_error(last_err)));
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

namespace {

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
        cmdline += quote_win32_arg(std::filesystem::path(a).wstring());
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

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = pipe_write;
    si.hStdError = pipe_write;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);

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
    std::filesystem::path direct(name);
    std::error_code ec;
    if (direct.has_parent_path() && std::filesystem::is_regular_file(direct, ec) && !ec) {
        return direct;
    }
    std::wstring wname = direct.wstring();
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
}

std::filesystem::path os_find_executable(std::string_view name) {
    if (name.empty()) {
        return {};
    }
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
}

#endif

} // namespace stratum::core
