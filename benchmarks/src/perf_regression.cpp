#include "stratum/bench/perf_regression.hpp"

#include "stratum/core/perf_budget.hpp"
#include "stratum/scene/json.hpp"

#include <cmath>
#include <format>
#include <fstream>
#include <sstream>
#include <string>

namespace stratum::bench {

namespace {

double read_number(const stratum::scene::JsonValue& obj, const char* key, double fallback = 0.0) {
    const auto* v = obj.find(key);
    if (v && v->is_number() && std::isfinite(v->number_val)) {
        return v->number_val;
    }
    return fallback;
}

ScenePerfBaseline parse_scene_entry(const std::string& name, const stratum::scene::JsonValue& obj) {
    ScenePerfBaseline s{};
    s.name = name;
    s.avg_frame_ms = read_number(obj, "avg_frame_ms");
    s.p95_frame_ms = read_number(obj, "p95_frame_ms");
    s.cpu_ms = read_number(obj, "cpu_ms");
    s.physics_ms = read_number(obj, "physics_ms");
    s.steady_rss_mb = read_number(obj, "steady_rss_mb");
    s.peak_vram_mb = read_number(obj, "peak_vram_mb");
    return s;
}

} // namespace

Status save_perf_baseline(const std::filesystem::path& path, const BenchSuiteResult& suite) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Baseline path is empty"));
    }
    for (const SceneBenchResult& s : suite.scenes) {
        if (s.measured_frames < core::kMinPerfBudgetMeasuredFrames) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("Scene '{}' has {} measured frames; a baseline needs at least {}",
                            s.name, s.measured_frames, core::kMinPerfBudgetMeasuredFrames)));
        }
        if (!(s.avg_frame_ms > 0.0) || !(s.p95_frame_ms > 0.0) || !(s.cpu_ms > 0.0)) {
            return std::unexpected(make_error(
                ErrorCode::InvalidArgument,
                std::format("Scene '{}' has no measured frame or CPU time to use as a baseline", s.name)));
        }
    }

    using stratum::scene::JsonValue;
    JsonValue root = JsonValue::make_object();
    root.set("version", 1u);
    root.set("gpu_name", suite.gpu_name);

    JsonValue scenes_obj = JsonValue::make_object();
    for (const SceneBenchResult& s : suite.scenes) {
        JsonValue sj = JsonValue::make_object();
        sj.set("avg_frame_ms", s.avg_frame_ms);
        sj.set("p95_frame_ms", s.p95_frame_ms);
        sj.set("cpu_ms", s.cpu_ms);
        sj.set("physics_ms", s.physics_ms);
        sj.set("steady_rss_mb", s.steady_rss_mb);
        sj.set("peak_vram_mb", s.peak_vram_mb);
        scenes_obj.set(s.name, std::move(sj));
    }
    root.set("scenes", std::move(scenes_obj));

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to create directory for baseline '" + path.string() + "': " + ec.message()));
        }
    }

    const std::string text = stratum::scene::dump_json(root, 2) + "\n";
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to open baseline output path: " + path.string()));
    }
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed writing baseline file: " + path.string()));
    }
    return {};
}

Result<PerfBaseline> load_perf_baseline(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Performance baseline not found: " + path.string()));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    auto jres = stratum::scene::parse_json(ss.str());
    if (!jres) {
        return std::unexpected(jres.error());
    }
    if (!jres->is_object()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance baseline root must be a JSON object"));
    }

    PerfBaseline out{};
    if (const auto* ver = jres->find("version"); ver && ver->is_number()) {
        out.version = static_cast<uint32_t>(ver->number_val);
    }
    if (const auto* gpu = jres->find("gpu_name"); gpu && gpu->is_string()) {
        out.gpu_name = gpu->string_val;
    }

    const auto* scenes = jres->find("scenes");
    if (!scenes) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance baseline missing 'scenes' field"));
    }

    if (scenes->is_object()) {
        for (const auto& [name, val] : scenes->object_val) {
            if (val.is_object()) {
                out.scenes.emplace(name, parse_scene_entry(name, val));
            }
        }
    } else if (scenes->is_array()) {
        for (const auto& elem : scenes->array_val) {
            if (!elem.is_object()) continue;
            const auto* n = elem.find("name");
            if (n && n->is_string() && !n->string_val.empty()) {
                out.scenes.emplace(n->string_val, parse_scene_entry(n->string_val, elem));
            }
        }
    } else {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance baseline 'scenes' must be an object or array"));
    }

    if (out.scenes.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Performance baseline contains zero scenes"));
    }
    return out;
}

PerfRegressionReport evaluate_perf_regression(const BenchSuiteResult& suite,
                                              const PerfBaseline& baseline,
                                              const PerfRegressionThresholds& thresholds) {
    PerfRegressionReport report{};

    auto check_metric = [&](const std::string& scene_name,
                            const char* metric,
                            double actual,
                            double base,
                            double max_ratio) {
        if (base <= 0.0 || max_ratio <= 0.0) {
            return;
        }
        const double limit = base * max_ratio;
        if (actual > limit) {
            report.passed = false;
            report.violations.push_back(PerfViolation{
                scene_name,
                metric,
                actual,
                base,
                limit,
                actual / base
            });
        }
    };

    // For metrics that are never 0 when they were measured. A baseline may leave out any but the average frame time.
    auto check_measured = [&](const std::string& scene_name,
                              const char* metric,
                              double actual,
                              double base,
                              double max_ratio,
                              bool baseline_required = false) {
        if ((base > 0.0 && !(actual > 0.0)) || (baseline_required && !(base > 0.0))) {
            report.passed = false;
            report.violations.push_back(PerfViolation{
                scene_name, metric, actual, base, 0.0, 0.0, PerfViolationKind::Unmeasured});
            return;
        }
        check_metric(scene_name, metric, actual, base, max_ratio);
    };

    for (const SceneBenchResult& s : suite.scenes) {
        if (thresholds.require_clean_teardown && s.live_bytes_after_teardown != 0ULL) {
            report.passed = false;
            report.violations.push_back(PerfViolation{
                s.name,
                "live_bytes_after_teardown",
                static_cast<double>(s.live_bytes_after_teardown),
                0.0,
                0.0,
                0.0
            });
        }

        const auto it = baseline.scenes.find(s.name);
        if (it == baseline.scenes.end()) {
            report.scenes_without_baseline.push_back(s.name);
            continue;
        }
        ++report.scenes_checked;
        const ScenePerfBaseline& b = it->second;

        if (s.measured_frames < core::kMinPerfBudgetMeasuredFrames) {
            report.passed = false;
            report.violations.push_back(PerfViolation{
                s.name,
                "measured_frames",
                static_cast<double>(s.measured_frames),
                0.0,
                static_cast<double>(core::kMinPerfBudgetMeasuredFrames),
                0.0,
                PerfViolationKind::TooFewSamples
            });
        } else {
            check_measured(s.name, "avg_frame_ms", s.avg_frame_ms, b.avg_frame_ms, thresholds.max_frame_ratio, true);
            check_measured(s.name, "p95_frame_ms", s.p95_frame_ms, b.p95_frame_ms, thresholds.max_frame_ratio);
            check_measured(s.name, "cpu_ms", s.cpu_ms, b.cpu_ms, thresholds.max_frame_ratio);
            if (b.physics_ms > 0.05) {
                check_measured(s.name, "physics_ms", s.physics_ms, b.physics_ms, thresholds.max_frame_ratio);
            }
        }
        check_measured(s.name, "steady_rss_mb", s.steady_rss_mb, b.steady_rss_mb, thresholds.max_mem_ratio);
        check_metric(s.name, "peak_vram_mb", s.peak_vram_mb, b.peak_vram_mb, thresholds.max_mem_ratio);
    }

    if (report.scenes_checked == 0) {
        report.passed = false;
        report.violations.push_back(PerfViolation{
            "(suite)",
            "no_matching_baseline_scenes",
            0.0,
            0.0,
            0.0,
            0.0
        });
    }

    return report;
}

std::string format_perf_regression_report(const PerfRegressionReport& report) {
    std::ostringstream out;
    out << std::format(
        "\n=== Performance Regression Gate: {} ({} scene(s) checked, {} violation(s)) ===\n",
        report.passed ? "PASS" : "FAIL",
        report.scenes_checked,
        report.violations.size());
    for (const std::string& scene : report.scenes_without_baseline) {
        out << std::format("  [NOT CHECKED] {} has no entry in the baseline\n", scene);
    }
    for (const PerfViolation& v : report.violations) {
        if (v.kind == PerfViolationKind::TooFewSamples) {
            out << std::format("  [FAIL] {}.{} actual={:.0f} < required={:.0f}; timings were not compared\n",
                               v.scene, v.metric, v.actual, v.limit);
            continue;
        }
        if (v.kind == PerfViolationKind::Unmeasured) {
            out << std::format("  [FAIL] {}.{} was not measured (actual={:.3f}, baseline={:.3f})\n",
                               v.scene, v.metric, v.actual, v.baseline);
            continue;
        }
        out << std::format(
            "  [FAIL] {}.{} actual={:.3f} > limit={:.3f} (baseline={:.3f}, ratio={:.2f}x)\n",
            v.scene, v.metric, v.actual, v.limit, v.baseline, v.ratio);
    }
    return out.str();
}

} // namespace stratum::bench
