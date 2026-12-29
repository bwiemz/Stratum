#include "stratum/platform/stats.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <psapi.h>
#elif defined(__APPLE__)
    #include <mach/mach.h>
    #include <sys/resource.h>
#endif

namespace stratum::platform {

#if !defined(_WIN32) && !defined(__APPLE__)
namespace {

bool parse_kb_line(std::string_view line, std::string_view prefix, uint64_t& out_bytes) noexcept {
    if (!line.starts_with(prefix)) {
        return false;
    }
    size_t i = prefix.size();
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
        ++i;
    }
    if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) {
        return false;
    }
    uint64_t kb = 0;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
        kb = kb * 10 + static_cast<uint64_t>(line[i] - '0');
        ++i;
    }
    out_bytes = kb * 1024ULL;
    return true;
}

} // namespace
#endif

ProcessMemoryStats query_process_memory() {
    ProcessMemoryStats stats;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = static_cast<DWORD>(sizeof(pmc));
    if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                               static_cast<DWORD>(sizeof(pmc)))) {
        stats.rss_bytes = static_cast<uint64_t>(pmc.WorkingSetSize);
        stats.peak_rss_bytes = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
        stats.virtual_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
    }
    return stats;
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                    reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        stats.rss_bytes = static_cast<uint64_t>(info.resident_size);
        stats.peak_rss_bytes = static_cast<uint64_t>(info.resident_size_max);
        stats.virtual_bytes = static_cast<uint64_t>(info.virtual_size);
    }
    if (stats.rss_bytes == 0u || stats.peak_rss_bytes == 0u) {
        struct rusage ru{};
        if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
            const uint64_t max_bytes = static_cast<uint64_t>(ru.ru_maxrss);
            if (stats.peak_rss_bytes == 0u) stats.peak_rss_bytes = max_bytes;
            if (stats.rss_bytes == 0u) stats.rss_bytes = max_bytes;
        }
    }
    return stats;
#else
    std::ifstream file("/proc/self/status");
    if (!file.is_open()) {
        return stats;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (parse_kb_line(line, "VmRSS:", stats.rss_bytes)) {
            continue;
        }
        if (parse_kb_line(line, "VmHWM:", stats.peak_rss_bytes)) {
            continue;
        }
        if (parse_kb_line(line, "VmSize:", stats.virtual_bytes)) {
            continue;
        }
    }
    return stats;
#endif
}

} // namespace stratum::platform
