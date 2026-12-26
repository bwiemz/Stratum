#pragma once

#include <cstdint>

namespace stratum::platform {

struct ProcessMemoryStats {
    uint64_t rss_bytes = 0;
    uint64_t peak_rss_bytes = 0;
    uint64_t virtual_bytes = 0;
};

[[nodiscard]] ProcessMemoryStats query_process_memory();

} // namespace stratum::platform
