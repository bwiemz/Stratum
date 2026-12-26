#include "stratum/platform/stats.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

namespace stratum::platform {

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

ProcessMemoryStats query_process_memory() {
    ProcessMemoryStats stats;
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
}

} // namespace stratum::platform
