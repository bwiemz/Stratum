#include "stratum/bench/benchmark_suite.hpp"
#include "stratum/core/log.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --scene <empty|dense|physics|nextgen|all>   Workload to run (default: all)\n"
              << "  --frames <N>                        Timed frames per scene (default: 300)\n"
              << "  --warmup <W>                        Warmup frames per scene (default: 60)\n"
              << "  --width <W>                         Render width (default: 1280)\n"
              << "  --height <H>                        Render height (default: 720)\n"
              << "  --json <path>                       Write JSON benchmark report to <path>\n"
              << "  --help                              Show this help message\n";
}

bool parse_u32(std::string_view s, uint32_t& out) noexcept {
    if (s.empty()) return false;
    uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) {
        return false;
    }
    out = val;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    stratum::bench::BenchConfig cfg{};
    std::filesystem::path json_path;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need_val = [&](std::string_view flag) -> std::string_view {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << '\n';
                return {};
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--scene") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            cfg.scene = std::string(v);
        } else if (arg == "--frames") {
            const auto v = need_val(arg);
            if (v.empty() || !parse_u32(v, cfg.frames) || cfg.frames == 0) {
                std::cerr << "Invalid --frames value\n";
                return 2;
            }
        } else if (arg == "--warmup") {
            const auto v = need_val(arg);
            if (v.empty() || !parse_u32(v, cfg.warmup)) {
                std::cerr << "Invalid --warmup value\n";
                return 2;
            }
        } else if (arg == "--width") {
            const auto v = need_val(arg);
            if (v.empty() || !parse_u32(v, cfg.width) || cfg.width == 0) {
                std::cerr << "Invalid --width value\n";
                return 2;
            }
        } else if (arg == "--height") {
            const auto v = need_val(arg);
            if (v.empty() || !parse_u32(v, cfg.height) || cfg.height == 0) {
                std::cerr << "Invalid --height value\n";
                return 2;
            }
        } else if (arg == "--json") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            json_path = std::filesystem::path(v);
        } else {
            std::cerr << "Unknown option: " << arg << '\n';
            print_usage(argv[0]);
            return 2;
        }
    }

    auto res = stratum::bench::run_benchmarks(cfg);
    if (!res) {
        std::cerr << "Benchmark failed: " << res.error().message << '\n';
        return 1;
    }

    std::cout << stratum::bench::format_bench_summary(*res);

    if (!json_path.empty()) {
        if (json_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(json_path.parent_path(), ec);
        }
        std::ofstream ofs(json_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            std::cerr << "Failed to open JSON output path: " << json_path << '\n';
            return 1;
        }
        const std::string json_str = stratum::bench::format_bench_json(*res);
        ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
        if (!ofs.good()) {
            std::cerr << "Failed writing JSON output: " << json_path << '\n';
            return 1;
        }
        std::cout << "Wrote JSON benchmark report to: " << json_path << '\n';
    }

    if (!res->all_teardowns_clean) {
        std::cerr << "Memory leak detected after benchmark teardown!\n";
        return 1;
    }
    return 0;
}
