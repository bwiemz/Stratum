#include "stratum/bench/benchmark_suite.hpp"
#include "stratum/bench/perf_regression.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/perf_budget.hpp"
#include "stratum/rhi/feature_report.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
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
              << "  --gpu <sel>                         Vulkan GPU selector (0, 1, nvidia, amd, discrete, integrated, name)\n"
              << "  --json [path]                       Emit JSON report to stdout or write to <path>\n"
              << "  --write-report <path>               Write hardware budget / benchmark JSON report to <path>\n"
              << "  --check-budget                      Enforce hardware-specific regression budgets (non-zero on violation)\n"
              << "  --budget-dir <dir>                  Directory of hardware budget JSON profiles (implies --check-budget)\n"
              << "  --budget-file <path>                Explicit hardware budget JSON profile file (implies --check-budget)\n"
              << "  --save-baseline <path>              Save measured performance baseline JSON\n"
              << "  --baseline <path>                   Compare measured run against baseline JSON\n"
              << "  --max-frame-ratio <R>               Max allowed frame/CPU/physics ratio (default: 1.25)\n"
              << "  --max-mem-ratio <R>                 Max allowed RSS/VRAM ratio (default: 1.25)\n"
              << "  --max-regression-pct <P>            Max allowed regression percent for both frame & mem\n"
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

bool parse_f64(std::string_view s, double& out) noexcept {
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    const double val = std::strtod(tmp.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

std::string escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    stratum::bench::BenchConfig cfg{};
    std::filesystem::path json_path;
    std::filesystem::path write_report_path;
    std::filesystem::path baseline_path;
    std::filesystem::path save_baseline_path;
    std::filesystem::path budget_dir;
    std::filesystem::path budget_file;
    bool json_stdout = false;
    bool check_budget = false;
    stratum::bench::PerfRegressionThresholds perf_thresh{};
    bool frame_ratio_set = false;
    bool mem_ratio_set = false;

    for (int j = 1; j < argc; ++j) {
        if (std::string_view(argv[j]) == "--json") {
            if (j + 1 >= argc || argv[j + 1][0] == '\0' || argv[j + 1][0] == '-') {
                json_stdout = true;
            }
        }
    }
    if (json_stdout) {
        stratum::set_log_stderr_only(true);
    }

    auto emit_bench_error = [&](const std::string& msg, stratum::ErrorCode code, int rc) -> int {
        if (json_stdout) {
            std::cout << "{\n"
                      << "  \"ok\": false,\n"
                      << "  \"passed\": false,\n"
                      << "  \"error_code\": \"" << escape_json_string(stratum::to_string(code)) << "\",\n"
                      << "  \"error\": \"" << escape_json_string(msg) << "\"\n"
                      << "}\n";
        }
        std::cerr << msg << '\n';
        return rc;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto need_val = [&](std::string_view flag) -> std::string_view {
            if (i + 1 >= argc) {
                (void)emit_bench_error(
                    "Missing value for " + std::string(flag),
                    stratum::ErrorCode::InvalidArgument, 2);
                return {};
            }
            if (argv[i + 1][0] == '\0') {
                (void)emit_bench_error(
                    "Empty value for " + std::string(flag),
                    stratum::ErrorCode::InvalidArgument, 2);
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
            if (v.empty()) return 2;
            if (!parse_u32(v, cfg.frames) || cfg.frames == 0) {
                return emit_bench_error("Invalid --frames value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--warmup") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            if (!parse_u32(v, cfg.warmup)) {
                return emit_bench_error("Invalid --warmup value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--width") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            if (!parse_u32(v, cfg.width) || cfg.width == 0) {
                return emit_bench_error("Invalid --width value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--height") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            if (!parse_u32(v, cfg.height) || cfg.height == 0) {
                return emit_bench_error("Invalid --height value", stratum::ErrorCode::InvalidArgument, 2);
            }
        } else if (arg == "--gpu") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            auto sel = stratum::rhi::parse_vk_device_selection(v);
            if (!sel) {
                return emit_bench_error(
                    "Invalid --gpu selector '" + std::string(v) + "': " + sel.error().message,
                    stratum::ErrorCode::InvalidArgument, 2);
            }
            cfg.device_selection = std::move(*sel);
        } else if (arg == "--json") {
            if (i + 1 < argc && argv[i + 1][0] != '\0' && argv[i + 1][0] != '-') {
                json_path = std::filesystem::path(argv[++i]);
            } else {
                json_stdout = true;
            }
        } else if (arg == "--write-report") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            write_report_path = std::filesystem::path(v);
        } else if (arg == "--check-budget") {
            check_budget = true;
        } else if (arg == "--budget-dir") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            budget_dir = std::filesystem::path(v);
            check_budget = true;
        } else if (arg == "--budget-file") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            budget_file = std::filesystem::path(v);
            check_budget = true;
        } else if (arg == "--baseline") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            baseline_path = std::filesystem::path(v);
        } else if (arg == "--save-baseline") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            save_baseline_path = std::filesystem::path(v);
        } else if (arg == "--max-frame-ratio") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            double r = 0.0;
            if (!parse_f64(v, r) || r <= 0.0) {
                return emit_bench_error("Invalid --max-frame-ratio value", stratum::ErrorCode::InvalidArgument, 2);
            }
            perf_thresh.max_frame_ratio = r;
            frame_ratio_set = true;
        } else if (arg == "--max-mem-ratio") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            double r = 0.0;
            if (!parse_f64(v, r) || r <= 0.0) {
                return emit_bench_error("Invalid --max-mem-ratio value", stratum::ErrorCode::InvalidArgument, 2);
            }
            perf_thresh.max_mem_ratio = r;
            mem_ratio_set = true;
        } else if (arg == "--max-regression-pct") {
            const auto v = need_val(arg);
            if (v.empty()) return 2;
            double pct = 0.0;
            if (!parse_f64(v, pct) || pct < 0.0) {
                return emit_bench_error("Invalid --max-regression-pct value", stratum::ErrorCode::InvalidArgument, 2);
            }
            const double ratio = 1.0 + pct / 100.0;
            if (!frame_ratio_set) perf_thresh.max_frame_ratio = ratio;
            if (!mem_ratio_set) perf_thresh.max_mem_ratio = ratio;
        } else {
            if (!json_stdout) {
                print_usage(argv[0]);
            }
            return emit_bench_error(
                "Unknown option: " + std::string(arg),
                stratum::ErrorCode::InvalidArgument, 2);
        }
    }

    if (!budget_file.empty() && !budget_dir.empty()) {
        return emit_bench_error(
            "Specify either --budget-file or --budget-dir, not both",
            stratum::ErrorCode::InvalidArgument, 2);
    }

    // Pre-validate budget files before running GPU benchmarks so invalid paths fail fast.
    std::optional<stratum::core::PerfBudgetProfile> explicit_budget_profile;
    std::vector<stratum::core::PerfBudgetProfile> budget_profiles;
    if (check_budget) {
        if (!budget_file.empty()) {
            auto pres = stratum::core::load_perf_budget_profile(budget_file);
            if (!pres) {
                return emit_bench_error(
                    "Failed loading budget file '" + budget_file.string() + "': " + pres.error().message,
                    pres.error().code, 1);
            }
            explicit_budget_profile = std::move(*pres);
        } else {
            const std::filesystem::path resolved_dir =
                budget_dir.empty() ? stratum::core::resolve_default_budget_dir() : budget_dir;
            if (resolved_dir.empty()) {
                return emit_bench_error(
                    "Failed locating default hardware budget directory (pass --budget-dir or --budget-file)",
                    stratum::ErrorCode::NotFound, 1);
            }
            auto dres = stratum::core::load_perf_budget_profiles_dir(resolved_dir);
            if (!dres) {
                return emit_bench_error(
                    "Failed loading budget profiles from '" + resolved_dir.string() + "': " + dres.error().message,
                    dres.error().code, 1);
            }
            budget_profiles = std::move(*dres);
        }
    }

    auto res = stratum::bench::run_benchmarks(cfg);
    if (!res) {
        return emit_bench_error(
            "Benchmark failed: " + res.error().message,
            res.error().code, 1);
    }

    std::optional<stratum::core::PerfBudgetReport> budget_report;
    if (check_budget) {
        const auto hw = stratum::bench::make_bench_hardware_fingerprint(*res);
        const auto samples = stratum::bench::make_bench_budget_samples(*res);
        if (explicit_budget_profile.has_value()) {
            budget_report = stratum::core::evaluate_perf_budget(hw, *explicit_budget_profile, samples);
        } else {
            budget_report = stratum::core::evaluate_perf_budgets(hw, budget_profiles, samples);
        }
    }

    const stratum::core::PerfBudgetReport* budget_ptr = budget_report ? &(*budget_report) : nullptr;
    if (json_stdout) {
        std::cout << stratum::bench::format_bench_json(*res, budget_ptr) << '\n';
    } else {
        std::cout << stratum::bench::format_bench_summary(*res);
        if (budget_report) {
            std::cout << stratum::core::format_perf_budget_report_summary(*budget_report);
        }
    }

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
        const std::string json_str = stratum::bench::format_bench_json(*res, budget_ptr);
        ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
        if (!ofs.good()) {
            std::cerr << "Failed writing JSON output: " << json_path << '\n';
            return 1;
        }
        if (!json_stdout) {
            std::cout << "Wrote JSON benchmark report to: " << json_path << '\n';
        }
    }

    if (!write_report_path.empty()) {
        if (budget_report) {
            if (auto st = stratum::core::write_perf_budget_report_json(write_report_path, *budget_report); !st) {
                std::cerr << "Failed writing budget report: " << st.error().message << '\n';
                return 1;
            }
        } else {
            if (write_report_path.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(write_report_path.parent_path(), ec);
            }
            std::ofstream ofs(write_report_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                std::cerr << "Failed to open report output path: " << write_report_path << '\n';
                return 1;
            }
            const std::string json_str = stratum::bench::format_bench_json(*res, nullptr);
            ofs.write(json_str.data(), static_cast<std::streamsize>(json_str.size()));
            if (!ofs.good()) {
                std::cerr << "Failed writing report output: " << write_report_path << '\n';
                return 1;
            }
        }
        if (!json_stdout) {
            std::cout << "Wrote report to: " << write_report_path << '\n';
        }
    }

    if (!res->all_teardowns_clean) {
        std::cerr << "Memory leak detected after benchmark teardown!\n";
        return 1;
    }

    if (budget_report && !budget_report->passed) {
        return 1;
    }

    if (!baseline_path.empty()) {
        auto base_res = stratum::bench::load_perf_baseline(baseline_path);
        if (!base_res) {
            std::cerr << "Failed loading baseline: " << base_res.error().message << '\n';
            return 1;
        }
        const auto report = stratum::bench::evaluate_perf_regression(*res, *base_res, perf_thresh);
        if (!json_stdout) {
            std::cout << stratum::bench::format_perf_regression_report(report);
        } else if (!report.passed || !report.scenes_without_baseline.empty()) {
            std::cerr << stratum::bench::format_perf_regression_report(report);
        }
        if (!report.passed) {
            return 1;
        }
    }

    // Saved last: a run that failed a check must not become the baseline, and with the same path for both options
    // the comparison has to read the old file first.
    if (!save_baseline_path.empty()) {
        if (auto st = stratum::bench::save_perf_baseline(save_baseline_path, *res); !st) {
            std::cerr << "Failed saving baseline: " << st.error().message << '\n';
            return 1;
        }
        if (!json_stdout) {
            std::cout << "Saved performance baseline to: " << save_baseline_path << '\n';
        }
    }

    return 0;
}
