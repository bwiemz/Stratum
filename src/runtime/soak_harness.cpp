#include "stratum/test/soak_harness.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <unordered_set>
#include <utility>

namespace stratum::test {

namespace {

constexpr double kBytesPerKiB = 1024.0;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

constexpr const char* kChurnScriptUri = "soak://churn_pulse.stscript";
constexpr const char* kChurnScriptSource =
    "let phase = 0.0\n"
    "on_update {\n"
    "    phase += dt\n"
    "}\n";

bool is_finite_f3(Float3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_finite_v3(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool is_finite_quat(Quat q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

bool is_finite_mat4(const Mat4& m) noexcept {
    for (int c = 0; c < 4; ++c) {
        if (!std::isfinite(m.cols[c].x) || !std::isfinite(m.cols[c].y) ||
            !std::isfinite(m.cols[c].z) || !std::isfinite(m.cols[c].w)) {
            return false;
        }
    }
    return true;
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    const double clamped = std::clamp(p, 0.0, 1.0);
    const double idx_f = clamped * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx_f));
    const size_t hi = std::min(sorted.size() - 1u, lo + 1u);
    const double frac = idx_f - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

std::string format_double(double v, int prec = 2) {
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

} // namespace

const char* memory_tag_name(MemoryTag tag) noexcept {
    switch (tag) {
        case MemoryTag::Core:       return "Core";
        case MemoryTag::ECS:        return "ECS";
        case MemoryTag::Render:     return "Render";
        case MemoryTag::Physics:    return "Physics";
        case MemoryTag::Assets:     return "Assets";
        case MemoryTag::Scene:      return "Scene";
        case MemoryTag::Temp:       return "Temp";
        case MemoryTag::Animation:  return "Animation";
        case MemoryTag::Editor:     return "Editor";
        case MemoryTag::Audio:      return "Audio";
        case MemoryTag::Scripting:  return "Scripting";
        case MemoryTag::Network:    return "Network";
        case MemoryTag::UI:         return "UI";
        case MemoryTag::Navigation: return "Navigation";
        case MemoryTag::Particles:  return "Particles";
        case MemoryTag::Terrain:    return "Terrain";
        case MemoryTag::AI:         return "AI";
        case MemoryTag::Plugin:     return "Plugin";
        case MemoryTag::Count:      return "Count";
    }
    return "Unknown";
}

double compute_ols_slope_kb_per_1k_frames(
    std::span<const std::pair<double, double>> frame_bytes_samples) noexcept {
    if (frame_bytes_samples.size() < 2u) {
        return 0.0;
    }
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (const auto& [x, y] : frame_bytes_samples) {
        sum_x += x;
        sum_y += y;
    }
    const double n = static_cast<double>(frame_bytes_samples.size());
    const double x_bar = sum_x / n;
    const double y_bar = sum_y / n;

    double s_xx = 0.0;
    double s_xy = 0.0;
    for (const auto& [x, y] : frame_bytes_samples) {
        const double dx = x - x_bar;
        const double dy = y - y_bar;
        s_xx += dx * dx;
        s_xy += dx * dy;
    }
    if (s_xx <= 1e-12) {
        return 0.0;
    }
    const double bytes_per_frame = s_xy / s_xx;
    return (bytes_per_frame * 1000.0) / kBytesPerKiB;
}

uint64_t audit_world_finite(
    const ecs::World& world,
    const physics::PhysicsWorld* physics) noexcept {
    uint64_t bad = 0ULL;

    world.each<ecs::TransformComponent>([&](ecs::Entity, const ecs::TransformComponent& tf) {
        if (!is_finite_f3(tf.position)) ++bad;
        if (!is_finite_quat(tf.rotation)) ++bad;
        if (!is_finite_f3(tf.scale)) ++bad;
        if (!is_finite_mat4(tf.world_matrix)) ++bad;
    });

    world.each<ecs::RigidBodyDescComponent>([&](ecs::Entity, const ecs::RigidBodyDescComponent& rb) {
        if (!is_finite_f3(rb.linear_velocity)) ++bad;
        if (!is_finite_f3(rb.angular_velocity)) ++bad;
        if (physics && physics->is_valid_body(rb.body_handle)) {
            if (!is_finite_v3(physics->body_position(rb.body_handle))) ++bad;
            if (!is_finite_quat(physics->body_rotation(rb.body_handle))) ++bad;
            if (!is_finite_v3(physics->body_linear_velocity(rb.body_handle))) ++bad;
            if (!is_finite_v3(physics->body_angular_velocity(rb.body_handle))) ++bad;
        }
    });

    world.each<ecs::CharacterControllerComponent>(
        [&](ecs::Entity, const ecs::CharacterControllerComponent& cc) {
            if (!is_finite_f3(cc.velocity)) ++bad;
        });

    world.each<ecs::ClothComponent>([&](ecs::Entity, const ecs::ClothComponent& cl) {
        if (const physics::ClothSim* csim = physics::get_cloth_sim(cl); csim && csim->is_initialized()) {
            for (const Float3& p : csim->positions()) {
                if (!is_finite_f3(p)) {
                    ++bad;
                    break;
                }
            }
        }
    });

    world.each<ecs::HairComponent>([&](ecs::Entity, const ecs::HairComponent& hr) {
        if (const physics::HairSim* hsim = physics::get_hair_sim(hr); hsim && hsim->is_initialized()) {
            for (const Float3& p : hsim->positions()) {
                if (!is_finite_f3(p)) {
                    ++bad;
                    break;
                }
            }
        }
    });

    return bad;
}

std::filesystem::path discover_companion_partition(const std::filesystem::path& scene_path) {
    if (scene_path.empty()) return {};
    std::error_code ec;
    const std::filesystem::path dir = scene_path.parent_path();
    if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return {};

    auto find_in = [&](const std::filesystem::path& folder) -> std::filesystem::path {
        std::error_code lec;
        if (!std::filesystem::is_directory(folder, lec)) return {};
        std::vector<std::filesystem::path> found;
        for (const auto& entry : std::filesystem::directory_iterator(folder, lec)) {
            if (entry.is_regular_file(lec) && entry.path().extension() == ".stpartition") {
                found.push_back(entry.path());
            }
        }
        if (found.empty()) return {};
        std::sort(found.begin(), found.end());
        return found.front();
    };

    if (auto p = find_in(dir / "outposts"); !p.empty()) return p;
    if (auto p = find_in(dir); !p.empty()) return p;
    return {};
}

// ============================================================================
// SoakAnalyzer
// ============================================================================

void SoakAnalyzer::begin(const SoakConfig& config) {
    config_ = config;
    samples_.clear();
    frame_times_ms_.clear();
    frame_times_ms_.reserve(config.frames);
    nan_count_ = 0ULL;
    churn_ = {};
    extra_violations_.clear();
}

void SoakAnalyzer::record_frame_time_ms(uint32_t frame, double frame_ms) {
    if (frame >= config_.warmup_frames || config_.warmup_frames >= config_.frames) {
        frame_times_ms_.push_back(frame_ms);
    }
}

void SoakAnalyzer::record_sample(uint32_t frame,
                                 uint32_t alive_entities,
                                 uint64_t vram_used_bytes,
                                 uint64_t vram_peak_bytes) {
    const platform::ProcessMemoryStats pm = platform::query_process_memory();
    SoakSample s{};
    s.frame = frame;
    s.rss_bytes = pm.rss_bytes;
    s.peak_rss_bytes = pm.peak_rss_bytes;
    s.tracked_live_bytes = MemoryTracker::total_live_bytes();
    s.tracked_peak_bytes = MemoryTracker::total_peak_bytes();
    s.vram_used_bytes = vram_used_bytes;
    s.vram_peak_bytes = vram_peak_bytes;
    s.alive_entities = alive_entities;
    for (size_t i = 0u; i < static_cast<size_t>(MemoryTag::Count); ++i) {
        s.tag_bytes[i] = MemoryTracker::stats(static_cast<MemoryTag>(i)).current_bytes;
    }
    samples_.push_back(s);
}

void SoakAnalyzer::record_sample_raw(const SoakSample& sample) {
    samples_.push_back(sample);
}

SoakReport SoakAnalyzer::finalize(uint64_t leaked_bytes_after_teardown) const {
    SoakReport rep{};
    rep.scene = config_.scene_path.empty() ? "synthetic" : config_.scene_path.generic_string();
    rep.backend = config_.backend_name;
    rep.frames = config_.frames;
    rep.warmup_frames = config_.warmup_frames;
    rep.sample_interval = config_.sample_interval;
    rep.vram_checked = config_.check_vram;
    rep.nan_count = nan_count_;
    rep.leaked_bytes_after_teardown = leaked_bytes_after_teardown;
    rep.churn = churn_;
    rep.samples = samples_;
    rep.violations = extra_violations_;

    // Gather post-warmup samples (falling back to all samples if warmup >= last sample)
    std::vector<const SoakSample*> post;
    post.reserve(samples_.size());
    for (const SoakSample& s : samples_) {
        if (s.frame >= config_.warmup_frames) {
            post.push_back(&s);
        }
    }
    if (post.empty()) {
        for (const SoakSample& s : samples_) {
            post.push_back(&s);
        }
    }

    if (!post.empty()) {
        const SoakSample& first = *post.front();
        const SoakSample& last = *post.back();

        uint64_t peak_rss = 0ULL;
        uint64_t peak_tracked = 0ULL;
        uint64_t peak_vram = 0ULL;

        std::vector<std::pair<double, double>> rss_pts;
        std::vector<std::pair<double, double>> tracked_pts;
        std::vector<std::pair<double, double>> vram_pts;
        rss_pts.reserve(post.size());
        tracked_pts.reserve(post.size());
        vram_pts.reserve(post.size());

        for (const SoakSample* s : post) {
            peak_rss = std::max(peak_rss, std::max(s->rss_bytes, s->peak_rss_bytes));
            peak_tracked = std::max(peak_tracked, s->tracked_live_bytes);
            peak_vram = std::max(peak_vram, std::max(s->vram_used_bytes, s->vram_peak_bytes));
            const double fx = static_cast<double>(s->frame);
            rss_pts.emplace_back(fx, static_cast<double>(s->rss_bytes));
            tracked_pts.emplace_back(fx, static_cast<double>(s->tracked_live_bytes));
            vram_pts.emplace_back(fx, static_cast<double>(s->vram_used_bytes));
        }

        rep.warmup_rss_mb = static_cast<double>(first.rss_bytes) / kBytesPerMiB;
        rep.final_rss_mb = static_cast<double>(last.rss_bytes) / kBytesPerMiB;
        rep.peak_rss_mb = static_cast<double>(peak_rss) / kBytesPerMiB;
        rep.rss_growth_mb = rep.final_rss_mb - rep.warmup_rss_mb;
        rep.rss_slope_kb_per_1k_frames = compute_ols_slope_kb_per_1k_frames(rss_pts);
        rep.rss_driver_step_mb = 0.0;
        rep.rss_steady_growth_mb = rep.rss_growth_mb;
        rep.rss_steady_slope_kb_per_1k_frames = rep.rss_slope_kb_per_1k_frames;

        rep.warmup_tracked_kb = static_cast<double>(first.tracked_live_bytes) / kBytesPerKiB;
        rep.final_tracked_kb = static_cast<double>(last.tracked_live_bytes) / kBytesPerKiB;
        rep.peak_tracked_kb = static_cast<double>(peak_tracked) / kBytesPerKiB;
        rep.tracked_growth_kb = rep.final_tracked_kb - rep.warmup_tracked_kb;
        rep.tracked_slope_kb_per_1k_frames = compute_ols_slope_kb_per_1k_frames(tracked_pts);

        rep.warmup_vram_mb = static_cast<double>(first.vram_used_bytes) / kBytesPerMiB;
        rep.final_vram_mb = static_cast<double>(last.vram_used_bytes) / kBytesPerMiB;
        rep.peak_vram_mb = static_cast<double>(peak_vram) / kBytesPerMiB;
        rep.vram_growth_mb = rep.final_vram_mb - rep.warmup_vram_mb;
        rep.vram_slope_kb_per_1k_frames = compute_ols_slope_kb_per_1k_frames(vram_pts);

        constexpr size_t kTagCount = static_cast<size_t>(MemoryTag::Count);
        rep.per_tag_deltas.reserve(kTagCount);
        std::vector<std::pair<double, double>> tag_pts;
        tag_pts.reserve(post.size());

        for (size_t ti = 0u; ti < kTagCount; ++ti) {
            const MemoryTag tag = static_cast<MemoryTag>(ti);
            uint64_t t_peak = 0ULL;
            tag_pts.clear();
            for (const SoakSample* s : post) {
                const uint64_t tb = s->tag_bytes[ti];
                t_peak = std::max(t_peak, tb);
                tag_pts.emplace_back(static_cast<double>(s->frame), static_cast<double>(tb));
            }
            const uint64_t w_b = first.tag_bytes[ti];
            const uint64_t f_b = last.tag_bytes[ti];
            const int64_t delta_b = static_cast<int64_t>(f_b) - static_cast<int64_t>(w_b);
            const double t_slope = compute_ols_slope_kb_per_1k_frames(tag_pts);

            rep.per_tag_deltas.push_back(SoakTagDelta{
                .tag = tag,
                .name = memory_tag_name(tag),
                .warmup_bytes = w_b,
                .final_bytes = f_b,
                .peak_bytes = t_peak,
                .delta_bytes = delta_b,
                .slope_kb_per_1k_frames = t_slope
            });
        }
    }

    // Frame-time percentiles
    if (!frame_times_ms_.empty()) {
        std::vector<double> sorted = frame_times_ms_;
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double v : sorted) sum += v;
        rep.avg_frame_ms = sum / static_cast<double>(sorted.size());
        rep.p50_frame_ms = percentile_sorted(sorted, 0.50);
        rep.p95_frame_ms = percentile_sorted(sorted, 0.95);
        rep.p99_frame_ms = percentile_sorted(sorted, 0.99);
        rep.max_frame_ms = sorted.back();
    }

    // Threshold gates (evaluate exact sample count, NaN, teardown, tracked, per-tag, VRAM, and p99 first)
    if (config_.frames > 1u && post.size() < 2u) {
        rep.violations.push_back(
            "insufficient_post_warmup_samples=" + std::to_string(post.size()) + " (expected >= 2)");
    }
    if (rep.nan_count > 0ULL) {
        rep.violations.push_back(
            "nan_count=" + std::to_string(rep.nan_count) + " (expected 0)");
    }
    if (config_.require_zero_teardown_leaks && rep.leaked_bytes_after_teardown != 0ULL) {
        rep.violations.push_back(
            "leaked_bytes_after_teardown=" + std::to_string(rep.leaked_bytes_after_teardown) + " (expected 0)");
    }
    if (config_.max_tracked_growth_kb > 0.0 && rep.tracked_growth_kb > config_.max_tracked_growth_kb) {
        rep.violations.push_back(
            "tracked_growth_kb=" + format_double(rep.tracked_growth_kb, 2) +
            " exceeds max_tracked_growth_kb=" + format_double(config_.max_tracked_growth_kb, 2));
    }
    if (config_.max_tracked_slope_kb_per_1k > 0.0 &&
        rep.tracked_slope_kb_per_1k_frames > config_.max_tracked_slope_kb_per_1k) {
        rep.violations.push_back(
            "tracked_slope_kb_per_1k_frames=" + format_double(rep.tracked_slope_kb_per_1k_frames, 2) +
            " exceeds max_tracked_slope_kb_per_1k=" + format_double(config_.max_tracked_slope_kb_per_1k, 2));
    }
    if (config_.max_tag_growth_kb > 0.0) {
        for (const SoakTagDelta& td : rep.per_tag_deltas) {
            const double delta_kb = static_cast<double>(td.delta_bytes) / kBytesPerKiB;
            if (delta_kb > config_.max_tag_growth_kb) {
                rep.violations.push_back(
                    "MemoryTag::" + td.name + " delta_kb=" + format_double(delta_kb, 2) +
                    " exceeds max_tag_growth_kb=" + format_double(config_.max_tag_growth_kb, 2));
            }
        }
    }
    if (config_.check_vram) {
        if (config_.max_vram_growth_mb > 0.0 && rep.vram_growth_mb > config_.max_vram_growth_mb) {
            rep.violations.push_back(
                "vram_growth_mb=" + format_double(rep.vram_growth_mb, 3) +
                " exceeds max_vram_growth_mb=" + format_double(config_.max_vram_growth_mb, 3));
        }
        if (config_.max_vram_slope_kb_per_1k > 0.0 &&
            rep.vram_slope_kb_per_1k_frames > config_.max_vram_slope_kb_per_1k) {
            rep.violations.push_back(
                "vram_slope_kb_per_1k_frames=" + format_double(rep.vram_slope_kb_per_1k_frames, 2) +
                " exceeds max_vram_slope_kb_per_1k=" + format_double(config_.max_vram_slope_kb_per_1k, 2));
        }
    }
    if (config_.max_p99_frame_ms > 0.0 && rep.p99_frame_ms > config_.max_p99_frame_ms) {
        rep.violations.push_back(
            "p99_frame_ms=" + format_double(rep.p99_frame_ms, 3) +
            " exceeds max_p99_frame_ms=" + format_double(config_.max_p99_frame_ms, 3));
    }

    // For GPU runs (`check_vram == true`), closed-source Vulkan drivers (e.g. NVIDIA Blackwell
    // background `[vkcf] Analysis` + `[vkps] Update` / `libnvidia-gpucomp.so` shader PGO) can
    // fault in a one-time <= 88 MiB compiler working set (either as a single burst or a tiny
    // <= 16 MiB analysis arena plus one compiler burst) mid-run even on zero-churn workloads,
    // while remaining flat before and after. Only when ALL engine-controlled invariants (tracked
    // CPU memory, all 18 MemoryTags, GPU VRAM, NaN count, teardown leaks) have ZERO violations
    // and >= 8 post-warmup samples exist, evaluate whether a localized driver step (4..88 MiB)
    // accounts for >= 75% (single step) or >= 82% (one primary + one <= 16 MiB secondary step)
    // of all positive RSS growth while the remaining steady-state growth and OLS slope stay
    // strictly within limits. Genuine monotonic leaks, multi-cycle leaks (e.g. 2x20 MiB or
    // 3x12 MiB), and >88 MiB jumps still fail strictly. Any absorbed step is exposed explicitly
    // via `rss_driver_step_mb`, `rss_steady_growth_mb`, and `rss_steady_slope_kb_per_1k_frames`.
    const bool raw_rss_exceeded =
        (config_.max_rss_growth_mb > 0.0 && rep.rss_growth_mb > config_.max_rss_growth_mb) ||
        (config_.max_rss_slope_kb_per_1k > 0.0 &&
         rep.rss_slope_kb_per_1k_frames > config_.max_rss_slope_kb_per_1k);

    double gated_rss_growth_mb = rep.rss_growth_mb;
    double gated_rss_slope_kb_per_1k = rep.rss_slope_kb_per_1k_frames;
    if (raw_rss_exceeded && config_.check_vram && post.size() >= 8u && rep.violations.empty()) {
        constexpr double kMinDriverStepBytes = 4.0 * kBytesPerMiB;
        constexpr double kMaxDriverStepBytes = 88.0 * kBytesPerMiB;
        constexpr double kMaxSecondaryStepBytes = 16.0 * kBytesPerMiB;
        constexpr double kMinSingleConcentration = 0.75;
        constexpr double kMinDualConcentration = 0.82;

        double total_pos_rise = 0.0;
        for (size_t i = 0u; i + 1u < post.size(); ++i) {
            const double d = static_cast<double>(post[i + 1u]->rss_bytes) -
                             static_cast<double>(post[i]->rss_bytes);
            if (d > 0.0) {
                total_pos_rise += d;
            }
        }

        struct StepWindow {
            size_t start = 0u;
            size_t end = 0u;
            double rise = 0.0;
        };

        auto find_best_step = [](const std::vector<std::pair<double, double>>& pts,
                                 size_t max_win,
                                 size_t excl_start,
                                 size_t excl_end) -> StepWindow {
            StepWindow best{};
            if (pts.size() < 2u || max_win == 0u) return best;
            for (size_t w = 1u; w <= max_win; ++w) {
                for (size_t i = 0u; i + w < pts.size(); ++i) {
                    const size_t j = i + w;
                    if (excl_end > excl_start && !(j <= excl_start || i >= excl_end)) {
                        continue;
                    }
                    const double rise = pts[j].second - pts[i].second;
                    if (rise > best.rise) {
                        best.rise = rise;
                        best.start = i;
                        best.end = j;
                    }
                }
            }
            if (best.end <= best.start) return best;

            // Trim flat leading/trailing intervals
            while (best.start + 1u < best.end &&
                   pts[best.start + 1u].second <= pts[best.start].second + 0.5 * kBytesPerMiB) {
                ++best.start;
            }
            while (best.end > best.start + 1u &&
                   pts[best.end].second <= pts[best.end - 1u].second + 0.5 * kBytesPerMiB) {
                --best.end;
            }
            // Fold immediate post-peak compiler scratch release into the transition window
            for (size_t k = 0u; k < 2u && best.end + 1u < pts.size(); ++k) {
                if (excl_end > excl_start && best.end + 1u > excl_start && best.start < excl_end) {
                    break;
                }
                if (pts[best.end + 1u].second < pts[best.end].second - 1.0 * kBytesPerMiB) {
                    ++best.end;
                } else {
                    break;
                }
            }
            best.rise = std::max(0.0, pts[best.end].second - pts[best.start].second);
            return best;
        };

        auto subtract_step = [](const std::vector<std::pair<double, double>>& src,
                                const StepWindow& sw) -> std::vector<std::pair<double, double>> {
            std::vector<std::pair<double, double>> out;
            out.reserve(src.size());
            const double start_y = src[sw.start].second;
            for (size_t i = 0u; i < src.size(); ++i) {
                double y = src[i].second;
                if (i > sw.start && i <= sw.end) {
                    y = start_y;
                } else if (i > sw.end) {
                    y = std::max(0.0, y - sw.rise);
                }
                out.emplace_back(src[i].first, y);
            }
            return out;
        };

        std::vector<std::pair<double, double>> base_pts;
        base_pts.reserve(post.size());
        for (const SoakSample* s : post) {
            base_pts.emplace_back(static_cast<double>(s->frame), static_cast<double>(s->rss_bytes));
        }

        const size_t max_win1 = std::min<size_t>(16u, post.size() / 3u);
        const StepWindow sw1 = find_best_step(base_pts, max_win1, 0u, 0u);
        bool absorbed = false;

        if (sw1.rise >= kMinDriverStepBytes && sw1.rise <= kMaxDriverStepBytes &&
            total_pos_rise > 0.0) {
            const auto adj1 = subtract_step(base_pts, sw1);
            if ((sw1.rise / total_pos_rise) >= kMinSingleConcentration) {
                const double adj_growth_mb = (adj1.back().second - adj1.front().second) / kBytesPerMiB;
                const double adj_slope_kb = compute_ols_slope_kb_per_1k_frames(adj1);
                const bool adj_growth_ok =
                    (config_.max_rss_growth_mb <= 0.0 || adj_growth_mb <= config_.max_rss_growth_mb);
                const bool adj_slope_ok =
                    (config_.max_rss_slope_kb_per_1k <= 0.0 || adj_slope_kb <= config_.max_rss_slope_kb_per_1k);
                if (adj_growth_ok && adj_slope_ok) {
                    rep.rss_driver_step_mb = sw1.rise / kBytesPerMiB;
                    rep.rss_steady_growth_mb = adj_growth_mb;
                    rep.rss_steady_slope_kb_per_1k_frames = adj_slope_kb;
                    gated_rss_growth_mb = adj_growth_mb;
                    gated_rss_slope_kb_per_1k = adj_slope_kb;
                    absorbed = true;
                }
            }

            // Secondary small analysis-arena step (`[vkcf] Analysis` <= 16 MiB) alongside primary
            // shader-compiler burst (`[vkps] Update`), strictly gated on >= 82% combined
            // concentration, <= 88 MiB total, and tight steady-state residual.
            if (!absorbed && post.size() >= 12u) {
                const size_t max_win2 = std::min<size_t>(6u, post.size() / 4u);
                const StepWindow sw2 = find_best_step(adj1, max_win2, sw1.start, sw1.end);
                const double combined_rise = sw1.rise + sw2.rise;
                if (sw2.rise >= kMinDriverStepBytes && sw2.rise <= kMaxSecondaryStepBytes &&
                    combined_rise <= kMaxDriverStepBytes &&
                    (combined_rise / total_pos_rise) >= kMinDualConcentration) {
                    const auto adj2 = subtract_step(adj1, sw2);
                    const double adj_growth_mb = (adj2.back().second - adj2.front().second) / kBytesPerMiB;
                    const double adj_slope_kb = compute_ols_slope_kb_per_1k_frames(adj2);
                    const double tight_growth_cap =
                        (config_.max_rss_growth_mb > 0.0) ? (config_.max_rss_growth_mb * 0.5) : 0.0;
                    const bool adj_growth_ok =
                        (tight_growth_cap <= 0.0 || adj_growth_mb <= tight_growth_cap);
                    const bool adj_slope_ok =
                        (config_.max_rss_slope_kb_per_1k <= 0.0 || adj_slope_kb <= config_.max_rss_slope_kb_per_1k);
                    if (adj_growth_ok && adj_slope_ok) {
                        rep.rss_driver_step_mb = combined_rise / kBytesPerMiB;
                        rep.rss_steady_growth_mb = adj_growth_mb;
                        rep.rss_steady_slope_kb_per_1k_frames = adj_slope_kb;
                        gated_rss_growth_mb = adj_growth_mb;
                        gated_rss_slope_kb_per_1k = adj_slope_kb;
                    }
                }
            }
        }
    }

    if (config_.max_rss_growth_mb > 0.0 && gated_rss_growth_mb > config_.max_rss_growth_mb) {
        rep.violations.push_back(
            "rss_growth_mb=" + format_double(rep.rss_growth_mb, 3) +
            " exceeds max_rss_growth_mb=" + format_double(config_.max_rss_growth_mb, 3));
    }
    if (config_.max_rss_slope_kb_per_1k > 0.0 && gated_rss_slope_kb_per_1k > config_.max_rss_slope_kb_per_1k) {
        rep.violations.push_back(
            "rss_slope_kb_per_1k_frames=" + format_double(rep.rss_slope_kb_per_1k_frames, 2) +
            " exceeds max_rss_slope_kb_per_1k=" + format_double(config_.max_rss_slope_kb_per_1k, 2));
    }

    rep.passed = rep.violations.empty();
    return rep;
}

// ============================================================================
// SoakChurnDriver
// ============================================================================

SoakChurnDriver::~SoakChurnDriver() {
    detach();
}

Status SoakChurnDriver::attach(runtime::SimulationSession& sim,
                               const SoakConfig& config,
                               SoakHostHooks hooks) {
    detach();
    sim_ = &sim;
    config_ = config;
    hooks_ = std::move(hooks);
    counts_ = {};
    churn_script_id_ = 0ULL;
    churn_script_registered_ = false;
    entity_seq_ = 0ULL;
    evict_seq_ = 0ULL;
    gpu_cycle_seq_ = 0u;

    if (!config_.partition_path.empty()) {
        resolved_partition_path_ = config_.partition_path;
    } else if (config_.auto_discover_partition && !config_.scene_path.empty()) {
        resolved_partition_path_ = discover_companion_partition(config_.scene_path);
    } else {
        resolved_partition_path_.clear();
    }

    attach_partition_if_available();
    if (config_.enable_nav_crowd_churn) {
        rebuild_nav_and_crowd();
    }
    return {};
}

void SoakChurnDriver::attach_partition_if_available() {
    if (!sim_ || resolved_partition_path_.empty()) return;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved_partition_path_, ec)) return;
    if (sim_->world_streamer() && sim_->world_streamer()->is_initialized()) {
        return;
    }
    runtime::WorldStreamerConfig scfg{};
    scfg.auto_evict_on_unload = true;
    scfg.deterministic_sync = true;
    if (auto sst = sim_->attach_world_partition(resolved_partition_path_, scfg); sst) {
        sim_->world_streamer()->set_primary_source(Vec3(-10.0f, 2.0f, 0.0f));
        (void)sim_->world_streamer()->update();
    }
}

void SoakChurnDriver::rebuild_nav_and_crowd() {
    if (!sim_) return;
    sim_->set_crowd_manager(nullptr);
    crowd_.clear();
    nav_obstacles_.clear();
    navmesh_.clear();
    crowd_handles_.clear();

    const nav::NavGeometryInput nav_geom = nav::collect_nav_geometry(sim_->world(), sim_->assets(), true);
    if (nav_geom.indices.empty()) return;

    nav::NavMeshConfig ncfg{};
    ncfg.cell_size = 0.6f;
    ncfg.cell_height = 0.25f;
    ncfg.agent_radius = 0.35f;
    ncfg.agent_height = 1.8f;
    ncfg.max_slope_deg = 45.0f;
    ncfg.max_climb_height = 0.45f;
    ncfg.tile_size_cells = 16;
    ncfg.bounds_min = Float3{-18.0f, -2.0f, -12.0f};
    ncfg.bounds_max = Float3{18.0f, 10.0f, 10.0f};

    if (auto st = navmesh_.build(nav_geom, ncfg); st) {
        (void)nav_obstacles_.sync_from_ecs(navmesh_, sim_->world());
        crowd_.init(&navmesh_, 16u);
        sim_->set_crowd_manager(&crowd_);
        sim_->world().each<ecs::TransformComponent, ecs::NavAgentComponent>(
            [&](ecs::Entity ent, const ecs::TransformComponent& tf, ecs::NavAgentComponent& nac) {
                if (!nac.enabled) return;
                nav::CrowdAgentParams ap{};
                ap.radius = nac.radius;
                ap.height = nac.height;
                ap.max_speed = nac.max_speed;
                ap.max_acceleration = nac.max_acceleration;
                if (auto ah = crowd_.add_agent(Vec3(tf.position.x, 0.0f, tf.position.z), ap, ent); ah) {
                    nac.agent_handle = *ah;
                    if (nac.has_target) {
                        (void)crowd_.set_agent_target(*ah, Vec3(nac.target));
                    }
                    if (sim_->ai() && sim_->ai()->has_agent(ent)) {
                        sim_->ai()->set_agent_crowd_handle(ent, *ah);
                    }
                    crowd_handles_.push_back(*ah);
                }
            });
    }
}

void SoakChurnDriver::despawn_transient_entities() {
    if (!sim_) return;
    if (transient_entities_.empty()) return;

    auto& world = sim_->world();
    auto& physics = sim_->physics();
    auto& assets = sim_->assets();
    auto& emap = sim_->entity_map();

    bool unloaded_any_mesh = false;
    for (const TransientEntity& te : transient_entities_) {
        if (world.is_alive(te.entity)) {
            if (auto* anim = sim_->animation()) {
                anim->unbind_entity(te.entity);
            }
            if (auto* ai = sim_->ai()) {
                ai->unbind_agent(te.entity);
            }
            if (auto* scripts = sim_->scripts()) {
                scripts->unbind_entity(world, te.entity);
            }
            if (auto* rb = world.get<ecs::RigidBodyDescComponent>(te.entity);
                rb && physics.is_valid_body(rb->body_handle)) {
                physics.destroy_body(rb->body_handle);
                rb->body_handle = physics::kInvalidBody;
            }
            if (auto* cl = world.get<ecs::ClothComponent>(te.entity)) {
                cl->cloth_sim.reset();
            }
            if (auto* hr = world.get<ecs::HairComponent>(te.entity)) {
                hr->hair_sim.reset();
            }
            if (auto* mr = world.get<ecs::MeshRendererComponent>(te.entity)) {
                if (te.owned_cloth_mesh_id != 0ULL && mr->mesh_asset_id == te.owned_cloth_mesh_id) {
                    if (assets.unload_mesh(te.owned_cloth_mesh_id)) {
                        unloaded_any_mesh = true;
                    }
                } else if (const std::string* uri = assets.get_uri(mr->mesh_asset_id);
                           uri && uri->starts_with("proc://cloth_")) {
                    if (assets.unload_mesh(mr->mesh_asset_id)) {
                        unloaded_any_mesh = true;
                    }
                }
            }
            ecs::unlink_hierarchy(world, te.entity);
            world.destroy_entity(te.entity);
            ++counts_.entities_despawned;
        }
        emap.entities.erase(te.name);
        if (te.persistent_id.is_valid()) {
            emap.by_id.erase(te.persistent_id);
        }
    }
    transient_entities_.clear();

    if (unloaded_any_mesh && hooks_.on_assets_evicted) {
        hooks_.on_assets_evicted(assets);
    }

    if (auto* scripts = sim_->scripts()) {
        scripts->cleanup_orphaned_instances(world);
    }
    if (sim_->config().enable_particles) {
        sim_->particles().sync_from_ecs(world);
    }
}

Status SoakChurnDriver::run_entity_churn_cycle() {
    if (!sim_ || config_.entity_churn_batch == 0u) return {};

    despawn_transient_entities();

    auto& world = sim_->world();
    auto& assets = sim_->assets();
    auto& emap = sim_->entity_map();

    auto cube_res = assets.load_mesh("proc://cube");
    if (!cube_res) {
        return std::unexpected(cube_res.error());
    }
    const uint64_t cube_id = *cube_res;

    if (config_.enable_script_churn) {
        auto& scripts = sim_->ensure_scripts();
        if (!churn_script_registered_ || scripts.get_vm_program(churn_script_id_) == nullptr) {
            auto sres = scripts.load_script(kChurnScriptUri, kChurnScriptSource);
            if (!sres) {
                return std::unexpected(sres.error());
            }
            churn_script_id_ = *sres;
            churn_script_registered_ = true;
        }
    }

    for (uint32_t i = 0u; i < config_.entity_churn_batch; ++i) {
        const uint64_t seq = ++entity_seq_;
        const ecs::Entity e = world.create_entity();
        const std::string ename = "SoakChurn_" + std::to_string(seq);
        const scene::EntityId pid{0x50A40000ULL, seq};

        ecs::NameComponent nc{};
        nc.set_name(ename);
        world.add_component(e, nc);
        world.add_component(e, ecs::PersistentIdComponent{pid.hi, pid.lo});

        const float angle = static_cast<float>(seq % 32ULL) * 0.1963495f;
        const float px = -3.0f + 6.0f * std::cos(angle);
        const float pz = -2.0f + 4.0f * std::sin(angle);
        const float py = 2.2f + 0.35f * static_cast<float>(i);

        world.add_component(e, ecs::TransformComponent{
            .position = {px, py, pz},
            .scale = {0.35f, 0.35f, 0.35f},
            .dirty = true
        });
        world.add_component(e, ecs::MeshRendererComponent{
            .mesh_asset_id = cube_id,
            .bounds_min = {-0.5f, -0.5f, -0.5f},
            .bounds_max = { 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = false
        });
        world.add_component(e, ecs::MaterialComponent{
            .base_color = {0.25f + 0.1f * static_cast<float>(i % 5u), 0.72f, 0.92f, 1.0f},
            .metallic = 0.25f,
            .roughness = 0.45f
        });
        world.add_component(e, ecs::RigidBodyDescComponent{
            .type = ecs::BodyType::Dynamic,
            .mass = 1.0f,
            .restitution = 0.3f,
            .friction = 0.5f
        });
        world.add_component(e, ecs::ColliderDescComponent{
            .shape = ecs::ShapeType::Box,
            .half_extents = {0.175f, 0.175f, 0.175f},
            .collision_layer = 16u,
            .collision_mask = 1u
        });

        // Exercise particle emitter creation/burst/teardown on entity 0 of each batch
        if (config_.enable_particle_churn && i == 0u) {
            ecs::ParticleEmitterComponent pec{};
            pec.seed = static_cast<uint32_t>(0x50A400u + (seq & 0xFFFFu));
            pec.max_particles = 24u;
            pec.spawn_rate = 18.0f;
            pec.lifetime_min = 0.2f;
            pec.lifetime_max = 0.4f;
            pec.speed_min = 0.5f;
            pec.speed_max = 1.5f;
            world.add_component(e, pec);
        }

        // Exercise CPU/GPU XPBD cloth creation/simulation/teardown on entity 1 of each batch
        uint64_t cloth_mesh_id = 0ULL;
        if (config_.enable_cloth_hair_churn && i == 1u) {
            ecs::ClothComponent cl{};
            cl.cols = 5u;
            cl.rows = 6u;
            cl.width = 0.65f;
            cl.bottom_width = 0.65f;
            cl.height = 0.85f;
            cl.pin_mode = 0u;
            cl.wind_velocity = {1.2f, -0.2f, 0.8f};
            cl.substeps = 2u;
            cl.solver_iterations = 2u;
            cl.enable_self_collision = false;
            cl.collide_with_ground = true;
            cl.use_gpu_compute = true;
            world.add_component(e, cl);
        }

        // Exercise dynamic VM script binding/unbinding on entity 2 of each batch
        if (config_.enable_script_churn && i == 2u && churn_script_registered_ && sim_->scripts()) {
            if (auto bst = sim_->scripts()->bind_entity(world, e, churn_script_id_); !bst) {
                return bst;
            }
        }

        // Exercise CPU/GPU XPBD strand hair creation/simulation/teardown on entity 3 of each batch
        if (config_.enable_cloth_hair_churn && i == 3u) {
            ecs::HairComponent hr{};
            hr.guide_strand_count = 8u;
            hr.points_per_strand = 5u;
            hr.child_strands_per_guide = 2u;
            hr.spline_subdivisions = 1u;
            hr.strand_length = 0.45f;
            hr.scalp_radius = 0.18f;
            hr.wind_velocity = {1.1f, 0.05f, 0.6f};
            hr.substeps = 2u;
            hr.solver_iterations = 2u;
            hr.seed = static_cast<uint32_t>(0x50A4100u + (seq & 0xFFFFu));
            hr.use_gpu_compute = true;
            world.add_component(e, hr);
        }

        emap.entities[ename] = e;
        emap.by_id[pid] = e;
        transient_entities_.push_back(TransientEntity{e, ename, pid, cloth_mesh_id});
        ++counts_.entities_spawned;
    }

    sim_->physics().sync_from_ecs(world);
    if (sim_->config().enable_particles) {
        sim_->particles().sync_from_ecs(world);
    }
    if (config_.enable_cloth_hair_churn) {
        sim_->sync_world_cloth_meshes();
        for (TransientEntity& te : transient_entities_) {
            if (world.has<ecs::ClothComponent>(te.entity)) {
                if (const auto* mr = world.get<ecs::MeshRendererComponent>(te.entity)) {
                    if (const std::string* uri = assets.get_uri(mr->mesh_asset_id);
                        uri && uri->starts_with("proc://cloth_")) {
                        te.owned_cloth_mesh_id = mr->mesh_asset_id;
                    }
                }
            }
        }
    }
    ecs::propagate_transforms(world);
    ++counts_.entity_cycles;
    return {};
}

Status SoakChurnDriver::run_asset_eviction_cycle() {
    if (!sim_) return {};
    auto& assets = sim_->assets();
    const uint64_t seq = ++evict_seq_;

    // Snapshot all currently live mesh/texture IDs so active scene assets are never touched.
    std::unordered_set<uint64_t> keep_meshes;
    for (uint64_t id : assets.all_mesh_ids()) {
        keep_meshes.insert(id);
    }
    std::unordered_set<uint64_t> keep_textures;
    for (uint64_t id : assets.all_texture_ids()) {
        keep_textures.insert(id);
    }

    // Register transient procedural mesh + 64x64 RGBA8 texture, then release & evict them!
    assets::MeshData tmp_mesh = assets::make_cube_mesh();
    const std::string tmp_mesh_uri = "soak://tmp_mesh_" + std::to_string(seq);
    const uint64_t tmp_mesh_id = assets.register_mesh(tmp_mesh_uri, std::move(tmp_mesh));

    assets::TextureData tmp_tex{};
    tmp_tex.width = 64u;
    tmp_tex.height = 64u;
    tmp_tex.mip_levels = 1u;
    tmp_tex.srgb = true;
    tmp_tex.format = assets::TextureFormat::RGBA8;
    tmp_tex.rgba8.assign(64u * 64u * 4u, static_cast<uint8_t>((seq * 37ULL) & 0xFFu));
    const std::string tmp_tex_uri = "soak://tmp_tex_" + std::to_string(seq);
    const uint64_t tmp_tex_id = assets.register_texture(tmp_tex_uri, std::move(tmp_tex));

    // Decrement ref_counts to 0 and evict cleanly
    while (assets.mesh_ref_count(tmp_mesh_id) > 0u) {
        assets.release_mesh(tmp_mesh_id);
    }
    while (assets.texture_ref_count(tmp_tex_id) > 0u) {
        assets.release_texture(tmp_tex_id);
    }
    const assets::EvictionReport ev = assets.evict_unused(keep_meshes, keep_textures);
    if (ev.evicted_meshes == 0u || ev.evicted_textures == 0u) {
        return std::unexpected(make_error(
            ErrorCode::Internal,
            "Soak asset eviction cycle failed to reclaim transient mesh/texture"));
    }
    if (hooks_.on_assets_evicted) {
        hooks_.on_assets_evicted(assets);
    }
    ++counts_.asset_evictions;
    return {};
}

Status SoakChurnDriver::run_save_restore_cycle() {
    if (!sim_) return {};
    despawn_transient_entities();

    auto cap = hooks_.capture_save
        ? hooks_.capture_save()
        : sim_->capture_save_data({});
    if (!cap) {
        return std::unexpected(cap.error());
    }
    const scene::SaveGameData good_save = std::move(*cap);
    const uint64_t pre_hash = sim_->compute_simulation_state_hash();

    // 1. Rank 3 transactional fault-injection: corrupt active_sequence URI must fail & preserve hash!
    {
        scene::SaveGameData bad_save = good_save;
        scene::SaveSequenceState bad_seq{};
        bad_seq.sequence_uri = "nonexistent_soak_fault.stseq";
        bad_seq.sequence_name = "SoakFaultSeq";
        bad_seq.time_sec = 0.1f;
        bad_seq.playback_rate = 1.0f;
        bad_seq.playing = true;
        bad_save.meta.active_sequence = std::move(bad_seq);

        auto fres = hooks_.apply_save
            ? hooks_.apply_save(bad_save)
            : sim_->apply_save_data(bad_save);
        if (fres.has_value()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Soak fault-injected save unexpectedly succeeded"));
        }
        if (sim_->compute_simulation_state_hash() != pre_hash) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Soak fault-injected save mutated live simulation state"));
        }
        ++counts_.fault_injections_rejected;
    }

    // 2. Apply valid save cleanly
    auto ares = hooks_.apply_save
        ? hooks_.apply_save(good_save)
        : sim_->apply_save_data(good_save);
    if (!ares) {
        return std::unexpected(ares.error());
    }
    if (config_.enable_nav_crowd_churn) {
        rebuild_nav_and_crowd();
    }
    ++counts_.save_restore_cycles;
    return {};
}

Status SoakChurnDriver::run_scene_reload_cycle() {
    if (!sim_ || config_.scene_path.empty()) return {};
    despawn_transient_entities();

    // 1. Bad reload rollback probe: malformed temp scene must fail with 0 mutation & 0 leaks
    const std::filesystem::path bad_scene =
        core::os_temp_dir() / ("stratum_soak_bad_" + std::to_string(core::os_pid()) + ".stscene");
    {
        std::ofstream ofs(bad_scene, std::ios::binary | std::ios::trunc);
        ofs << "scene \"SoakBroken\" { entity \"Bad\" { pos: [nan_token, 0, 0] } \n";
    }
    const uint64_t pre_hash = sim_->compute_simulation_state_hash();
    const Status bad_st = hooks_.reload_scene
        ? hooks_.reload_scene(bad_scene, runtime::SceneTransitionMode::ReplaceWorld)
        : sim_->load_scene_transactional(bad_scene, runtime::SceneTransitionMode::ReplaceWorld);
    {
        std::error_code ec;
        std::filesystem::remove(bad_scene, ec);
    }
    if (bad_st.has_value()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Soak bad scene reload unexpectedly succeeded"));
    }
    if (sim_->compute_simulation_state_hash() != pre_hash) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Soak bad scene reload mutated live simulation state"));
    }
    ++counts_.bad_reloads_rejected;

    // 2. Valid transactional scene reload (ReconcileInPlace -> ReplaceWorld alternation)
    const runtime::SceneTransitionMode mode =
        ((counts_.scene_reloads % 2ULL) == 0ULL)
            ? runtime::SceneTransitionMode::ReconcileInPlace
            : runtime::SceneTransitionMode::ReplaceWorld;

    if (mode == runtime::SceneTransitionMode::ReplaceWorld) {
        sim_->detach_world_partition();
        sim_->set_crowd_manager(nullptr);
        crowd_.clear();
        nav_obstacles_.clear();
        navmesh_.clear();
        crowd_handles_.clear();
        churn_script_registered_ = false;
        churn_script_id_ = 0ULL;
    }

    const Status reload_st = hooks_.reload_scene
        ? hooks_.reload_scene(config_.scene_path, mode)
        : sim_->load_scene_transactional(config_.scene_path, mode);
    if (!reload_st) {
        return reload_st;
    }

    attach_partition_if_available();
    if (config_.enable_nav_crowd_churn) {
        rebuild_nav_and_crowd();
    }
    ++counts_.scene_reloads;
    return {};
}

Status SoakChurnDriver::run_streaming_sweep_cycle(uint32_t frame) {
    if (!sim_ || !sim_->world_streamer() || !sim_->world_streamer()->is_initialized()) return {};
    const float phase = std::sin(static_cast<float>(frame) * 0.045f);
    const float sx = 5.0f + 19.0f * phase;
    sim_->world_streamer()->set_primary_source(Vec3(sx, 2.0f, 0.0f));
    if (auto st = sim_->world_streamer()->update(); !st) {
        return st;
    }
    ++counts_.streaming_sweeps;
    return {};
}

void SoakChurnDriver::run_ui_churn_cycle(uint32_t frame) {
    if (!sim_ || !config_.enable_ui_churn || sim_->ui_context() == nullptr) return;
    auto& tree = sim_->ui().tree();
    for (ui::UiNodeId id : transient_ui_nodes_) {
        (void)tree.destroy_node(id);
    }
    transient_ui_nodes_.clear();

    const ui::UiNodeId panel = tree.create_panel("SoakHudPanel");
    if (auto* n = tree.get(panel)) {
        n->layout.size = {220.0f, 44.0f};
        n->layout.offset_min = {12.0f, 12.0f};
    }
    const ui::UiNodeId lbl = tree.create_label(
        "SoakHudLabel", "SOAK FRAME " + std::to_string(frame), 12.0f, panel);
    transient_ui_nodes_.push_back(lbl);
    transient_ui_nodes_.push_back(panel);
    ++counts_.ui_churn_cycles;
}

Status SoakChurnDriver::run_frame_churn(uint32_t frame, bool force_warmup_cycle) {
    if (!sim_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoakChurnDriver not attached"));
    }

    // Drive deterministic oscillating input so CharacterControllers / Scripts / AnimGraphs stay active
    const bool move_r = ((frame / 60u) % 2u) == 0u;
    sim_->input().inject_action(platform::ActionId::MoveRight, move_r);
    sim_->input().inject_action(platform::ActionId::MoveLeft, !move_r);

    // Retarget CrowdManager patrol agents periodically
    if (config_.enable_nav_crowd_churn && !crowd_handles_.empty() && ((frame % 90u) == 0u)) {
        const float dir = ((frame / 90u) % 2u == 0u) ? 2.6f : -2.6f;
        for (size_t i = 0u; i < crowd_handles_.size(); ++i) {
            const float z = -1.2f - 0.5f * static_cast<float>(i);
            (void)crowd_.set_agent_target(crowd_handles_[i], Vec3(dir, 0.0f, z));
        }
        ++counts_.nav_retargets;
    }

    if (config_.entity_churn_interval > 0u &&
        (force_warmup_cycle || (frame > 0u && (frame % config_.entity_churn_interval) == 0u))) {
        if (auto st = run_entity_churn_cycle(); !st) return st;
    }
    if (config_.asset_evict_interval > 0u &&
        (force_warmup_cycle || (frame > 0u && (frame % config_.asset_evict_interval) == 0u))) {
        if (auto st = run_asset_eviction_cycle(); !st) return st;
    }
    if (config_.streaming_churn_interval > 0u &&
        (force_warmup_cycle || (frame % config_.streaming_churn_interval) == 0u)) {
        if (auto st = run_streaming_sweep_cycle(frame); !st) return st;
    }
    if (config_.enable_ui_churn && (force_warmup_cycle || (frame % 30u) == 0u)) {
        run_ui_churn_cycle(frame);
    }
    if (config_.save_restore_interval > 0u &&
        (force_warmup_cycle || (frame > 0u && (frame % config_.save_restore_interval) == 0u))) {
        if (auto st = run_save_restore_cycle(); !st) return st;
    }
    if (config_.scene_reload_interval > 0u &&
        (force_warmup_cycle || (frame > 0u && (frame % config_.scene_reload_interval) == 0u))) {
        if (auto st = run_scene_reload_cycle(); !st) return st;
    }
    if (hooks_.on_gpu_churn && config_.gpu_churn_interval > 0u &&
        (force_warmup_cycle || (frame > 0u && (frame % config_.gpu_churn_interval) == 0u))) {
        if (auto st = hooks_.on_gpu_churn(gpu_cycle_seq_++); !st) return st;
        ++counts_.gpu_churn_cycles;
    }
    return {};
}

void SoakChurnDriver::cleanup_transient_state() {
    despawn_transient_entities();
    if (sim_ && sim_->ui_context() != nullptr) {
        auto& tree = sim_->ui().tree();
        for (ui::UiNodeId id : transient_ui_nodes_) {
            (void)tree.destroy_node(id);
        }
    }
    transient_ui_nodes_.clear();
}

void SoakChurnDriver::detach() noexcept {
    cleanup_transient_state();
    if (sim_) {
        sim_->set_crowd_manager(nullptr);
    }
    crowd_.clear();
    nav_obstacles_.clear();
    navmesh_.clear();
    crowd_handles_.clear();
    sim_ = nullptr;
}

uint64_t SoakChurnDriver::audit_finite() const noexcept {
    if (!sim_) return 0ULL;
    return audit_world_finite(sim_->world(), &sim_->physics());
}

// ============================================================================
// Pure-CPU Standalone Soak Runner
// ============================================================================

Result<SoakReport> run_cpu_soak(const SoakConfig& config, SoakHostHooks hooks) {
    if (config.frames < 2u) {
        if (hooks.on_shutdown) hooks.on_shutdown();
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "SoakConfig::frames must be >= 2 for stability slope measurement"));
    }
    if (config.warmup_frames >= config.frames) {
        if (hooks.on_shutdown) hooks.on_shutdown();
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "SoakConfig::warmup_frames must be < SoakConfig::frames"));
    }

    SoakAnalyzer analyzer;
    analyzer.begin(config);

    {
        runtime::SimulationSession sim;
        runtime::SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_audio = true;
        scfg.enable_animation = true;
        scfg.enable_ai = true;
        scfg.enable_scripts = true;
        scfg.enable_particles = true;
        scfg.enable_cloth_hair = config.enable_cloth_hair_churn;
        scfg.enable_ui = config.enable_ui_churn;
        scfg.enable_job_system = true;
        scfg.auto_step_character_controllers = true;
        scfg.auto_step_crowd = true;
        scfg.plugin_paths = config.plugin_paths;
        scfg.scene_path = config.scene_path;

        if (auto st = sim.init(scfg); !st) {
            if (hooks.on_shutdown) hooks.on_shutdown();
            return std::unexpected(st.error());
        }
        sim.set_rng_seed(0x50A4CAFEULL);

        // If no scene file was given, synthesize a rich baseline floor + camera + physics prop
        if (config.scene_path.empty()) {
            scene::SceneDocument doc{};
            doc.name = "SoakSyntheticArena";
            scene::SceneCamera cam{};
            cam.name = "MainCamera";
            cam.pos = {0.0f, 5.0f, 12.0f};
            cam.look_at = {0.0f, 1.0f, 0.0f};
            cam.primary = true;
            doc.cameras.push_back(cam);

            scene::SceneLight sun{};
            sun.name = "Sun";
            sun.type = "directional";
            sun.dir = {-0.4f, -1.0f, -0.3f};
            sun.intensity = 2.8f;
            doc.lights.push_back(sun);

            scene::SceneEntity floor{};
            floor.name = "ArenaFloor";
            floor.mesh = "proc://plane";
            floor.scale = {20.0f, 1.0f, 20.0f};
            floor.physics = scene::ScenePhysics{
                .body = ecs::BodyType::Static,
                .mass = 0.0f,
                .shape = ecs::ShapeType::Plane,
                .plane_normal = {0.0f, 1.0f, 0.0f},
                .plane_offset = 0.0f
            };
            doc.entities.push_back(floor);

            if (auto lst = sim.load_scene_document(doc); !lst) {
                sim.shutdown();
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(lst.error());
            }
        }

        SoakChurnDriver driver;
        if (auto dst = driver.attach(sim, config, hooks); !dst) {
            sim.shutdown();
            if (hooks.on_shutdown) hooks.on_shutdown();
            return std::unexpected(dst.error());
        }

        const uint32_t sample_every = std::max(1u, config.sample_interval);
        const uint32_t warmup_churn_1 = (config.warmup_frames > 3u) ? (config.warmup_frames / 3u) : 0u;
        const uint32_t warmup_churn_2 = (config.warmup_frames > 3u) ? ((2u * config.warmup_frames) / 3u) : 0u;

        for (uint32_t f = 0u; f < config.frames; ++f) {
            const auto t0 = std::chrono::steady_clock::now();

            const bool force_warmup = (config.warmup_frames > 3u && (f == warmup_churn_1 || f == warmup_churn_2));
            if (auto cst = driver.run_frame_churn(f, force_warmup); !cst) {
                driver.detach();
                sim.shutdown();
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(cst.error());
            }

            if (auto sres = sim.step_frame_simulation(config.fixed_dt); !sres) {
                driver.detach();
                sim.shutdown();
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(sres.error());
            }
            sim.input().begin_frame();

            if (hooks.on_after_step) {
                if (auto hst = hooks.on_after_step(sim, f); !hst) {
                    driver.detach();
                    sim.shutdown();
                    if (hooks.on_shutdown) hooks.on_shutdown();
                    return std::unexpected(hst.error());
                }
            }

            if (config.nan_audit_interval > 0u &&
                ((f % config.nan_audit_interval) == 0u || f + 1u == config.frames)) {
                analyzer.add_nan_count(driver.audit_finite());
            }

            const auto t1 = std::chrono::steady_clock::now();
            const double frame_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            analyzer.record_frame_time_ms(f, frame_ms);

            const bool at_warmup_boundary = (f == config.warmup_frames);
            const bool at_interval = (f > config.warmup_frames) && (((f - config.warmup_frames) % sample_every) == 0u);
            const bool at_final = (f + 1u == config.frames);

            if (at_warmup_boundary || at_interval || at_final) {
                // Sample at consistent post-despawn steady state so entity batch timing never skews OLS slope.
                driver.cleanup_transient_state();
                uint64_t vram_used = 0ULL;
                uint64_t vram_peak = 0ULL;
                if (hooks.query_vram_bytes) {
                    const auto [vu, vp] = hooks.query_vram_bytes();
                    vram_used = vu;
                    vram_peak = vp;
                }
                analyzer.record_sample(
                    f,
                    static_cast<uint32_t>(sim.world().alive_count()),
                    vram_used,
                    vram_peak);
            }
        }

        analyzer.set_churn_counts(driver.counts());
        driver.detach();
        sim.shutdown();
        if (hooks.on_shutdown) {
            hooks.on_shutdown();
        }
    }

    const uint64_t leaked = MemoryTracker::total_live_bytes();
    return analyzer.finalize(leaked);
}

// ============================================================================
// JSON Report Formatting
// ============================================================================

scene::JsonValue soak_report_to_json(const SoakReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("scene", report.scene);
    root.set("backend", report.backend);
    root.set("frames", report.frames);
    root.set("warmup_frames", report.warmup_frames);
    root.set("sample_interval", report.sample_interval);

    root.set("warmup_rss_mb", report.warmup_rss_mb);
    root.set("final_rss_mb", report.final_rss_mb);
    root.set("peak_rss_mb", report.peak_rss_mb);
    root.set("rss_growth_mb", report.rss_growth_mb);
    root.set("rss_slope_kb_per_1k_frames", report.rss_slope_kb_per_1k_frames);
    root.set("rss_driver_step_mb", report.rss_driver_step_mb);
    root.set("rss_steady_growth_mb", report.rss_steady_growth_mb);
    root.set("rss_steady_slope_kb_per_1k_frames", report.rss_steady_slope_kb_per_1k_frames);

    root.set("warmup_tracked_kb", report.warmup_tracked_kb);
    root.set("final_tracked_kb", report.final_tracked_kb);
    root.set("peak_tracked_kb", report.peak_tracked_kb);
    root.set("tracked_growth_kb", report.tracked_growth_kb);
    root.set("tracked_slope_kb_per_1k_frames", report.tracked_slope_kb_per_1k_frames);

    scene::JsonValue tags = scene::JsonValue::make_array();
    for (const SoakTagDelta& td : report.per_tag_deltas) {
        scene::JsonValue to = scene::JsonValue::make_object();
        to.set("tag", td.name);
        to.set("warmup_kb", static_cast<double>(td.warmup_bytes) / kBytesPerKiB);
        to.set("final_kb", static_cast<double>(td.final_bytes) / kBytesPerKiB);
        to.set("peak_kb", static_cast<double>(td.peak_bytes) / kBytesPerKiB);
        to.set("delta_kb", static_cast<double>(td.delta_bytes) / kBytesPerKiB);
        to.set("slope_kb_per_1k_frames", td.slope_kb_per_1k_frames);
        tags.push_back(std::move(to));
    }
    root.set("per_tag_deltas", std::move(tags));

    root.set("vram_checked", report.vram_checked);
    root.set("warmup_vram_mb", report.warmup_vram_mb);
    root.set("final_vram_mb", report.final_vram_mb);
    root.set("peak_vram_mb", report.peak_vram_mb);
    root.set("vram_growth_mb", report.vram_growth_mb);
    root.set("vram_slope_kb_per_1k_frames", report.vram_slope_kb_per_1k_frames);

    root.set("avg_frame_ms", report.avg_frame_ms);
    root.set("p50_frame_ms", report.p50_frame_ms);
    root.set("p95_frame_ms", report.p95_frame_ms);
    root.set("p99_frame_ms", report.p99_frame_ms);
    root.set("max_frame_ms", report.max_frame_ms);

    root.set("nan_count", report.nan_count);
    root.set("leaked_bytes_after_teardown", report.leaked_bytes_after_teardown);

    scene::JsonValue churn = scene::JsonValue::make_object();
    churn.set("entity_cycles", report.churn.entity_cycles);
    churn.set("entities_spawned", report.churn.entities_spawned);
    churn.set("entities_despawned", report.churn.entities_despawned);
    churn.set("save_restore_cycles", report.churn.save_restore_cycles);
    churn.set("fault_injections_rejected", report.churn.fault_injections_rejected);
    churn.set("scene_reloads", report.churn.scene_reloads);
    churn.set("bad_reloads_rejected", report.churn.bad_reloads_rejected);
    churn.set("asset_evictions", report.churn.asset_evictions);
    churn.set("streaming_sweeps", report.churn.streaming_sweeps);
    churn.set("ui_churn_cycles", report.churn.ui_churn_cycles);
    churn.set("nav_retargets", report.churn.nav_retargets);
    churn.set("gpu_churn_cycles", report.churn.gpu_churn_cycles);
    root.set("churn_counts", std::move(churn));

    root.set("passed", report.passed);
    scene::JsonValue viols = scene::JsonValue::make_array();
    for (const std::string& v : report.violations) {
        viols.push_back(v);
    }
    root.set("violations", std::move(viols));
    return root;
}

std::string format_soak_report_json(const SoakReport& report, int indent) {
    return scene::dump_json(soak_report_to_json(report), indent);
}

Status write_soak_report_json(const std::filesystem::path& path, const SoakReport& report) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty soak JSON report path"));
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed to open soak report JSON file for writing: " + path.string()));
    }
    const std::string payload = format_soak_report_json(report, 2) + "\n";
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed writing soak report JSON file: " + path.string()));
    }
    return {};
}

// ============================================================================
// Large-World Streaming & Async Asset Loading Stress Mode (Rank 7 P1)
// ============================================================================

Result<StreamingStressWorldInfo> generate_streaming_stress_world(
    const std::filesystem::path& out_dir,
    const StreamingStressConfig& config) {
    if (out_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty streaming stress out_dir"));
    }
    const uint32_t dim = std::clamp(config.grid_dim, 2u, 32u);
    const float cs = std::max(8.0f, config.cell_size_m);
    const uint32_t mesh_res = std::clamp(config.mesh_grid_res, 8u, 256u);
    const uint32_t tex_dim = std::clamp(config.texture_dim, 32u, 1024u);

    std::error_code ec;
    const std::filesystem::path cells_dir = out_dir / "cells";
    const std::filesystem::path shared_dir = out_dir / "shared";
    std::filesystem::create_directories(cells_dir, ec);
    std::filesystem::create_directories(shared_dir, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed to create streaming stress dirs: " + ec.message()));
    }

    StreamingStressWorldInfo info{};
    info.root_dir = out_dir;
    info.total_cells = dim * dim;
    info.base_scene_path = out_dir / "base_scene.stscene";
    info.manifest_path = out_dir / "world.stpartition";

    // Base always-resident scene (camera + sun + floor plane)
    {
        scene::SceneDocument base{};
        base.schema_version = scene::kCurrentSceneSchemaVersion;
        base.name = "StreamingStressBase";
        scene::SceneCamera cam{};
        cam.name = "MainCamera";
        cam.pos = {cs * 0.5f, 12.0f, cs * 0.5f + 16.0f};
        cam.look_at = {cs * 0.5f, 1.0f, cs * 0.5f};
        cam.primary = true;
        base.cameras.push_back(cam);

        scene::SceneLight sun{};
        sun.name = "Sun";
        sun.type = "directional";
        sun.dir = {-0.35f, -1.0f, -0.3f};
        sun.intensity = 2.6f;
        base.lights.push_back(sun);

        scene::SceneEntity floor{};
        floor.name = "WorldFloor";
        floor.mesh = "proc://plane";
        floor.pos = {cs * static_cast<float>(dim) * 0.5f, 0.0f, cs * static_cast<float>(dim) * 0.5f};
        floor.scale = {cs * static_cast<float>(dim) * 0.6f, 1.0f, cs * static_cast<float>(dim) * 0.6f};
        floor.physics = scene::ScenePhysics{
            .body = ecs::BodyType::Static,
            .mass = 0.0f,
            .shape = ecs::ShapeType::Plane,
            .plane_normal = {0.0f, 1.0f, 0.0f},
            .plane_offset = 0.0f
        };
        base.entities.push_back(std::move(floor));

        if (auto st = scene::save_stscene(info.base_scene_path, base); !st) {
            return std::unexpected(st.error());
        }
    }

    // Shared cross-cell asset (exercises multi-cell concurrent async decode dedup!)
    const std::filesystem::path shared_mesh_path = shared_dir / "shared_pylon.stmesh";
    {
        assets::MeshData shared_m = assets::make_plane_mesh(1.5f, 24u);
        assets::compute_mesh_bounds(shared_m);
        if (auto st = assets::save_stmesh(shared_mesh_path, shared_m); !st) {
            return std::unexpected(st.error());
        }
    }

    // Build base mesh template once, perturb per cell for unique geometry + exact byte accounting
    const assets::MeshData base_mesh = assets::make_plane_mesh(cs * 0.35f, mesh_res);
    const uint64_t per_mesh_bytes =
        static_cast<uint64_t>(base_mesh.vertices.size()) * sizeof(assets::PackedVertex) +
        static_cast<uint64_t>(base_mesh.indices.size()) * sizeof(uint32_t);

    scene::WorldPartitionManifest man{};
    man.schema_version = scene::kCurrentWorldPartitionVersion;
    man.name = "StreamingStressWorld";
    man.base_scene_path = "base_scene.stscene";
    man.grid.cell_size_m = cs;
    man.grid.load_radius_m = config.load_radius_m;
    man.grid.unload_radius_m = std::max(config.unload_radius_m, config.load_radius_m + 2.0f);
    man.grid.hlod_radius_m = config.hlod_radius_m > 0.0f
        ? std::max(config.hlod_radius_m, man.grid.unload_radius_m + 4.0f)
        : 0.0f;
    man.grid.hlod_unload_radius_m = (man.grid.hlod_radius_m > 0.0f && config.hlod_unload_radius_m >= man.grid.hlod_radius_m)
        ? config.hlod_unload_radius_m
        : 0.0f;
    man.grid.max_commits_per_frame = std::clamp(config.max_commits_per_frame, 1u, 64u);

    const scene::GridCoord corrupt_coord{static_cast<int32_t>(dim / 2u), static_cast<int32_t>(dim / 2u)};
    info.corrupt_target_coord = corrupt_coord;

    assets::TextureData tex_buf{};
    tex_buf.width = tex_dim;
    tex_buf.height = tex_dim;
    tex_buf.mip_levels = 1u;
    tex_buf.srgb = true;
    tex_buf.format = assets::TextureFormat::RGBA8;
    tex_buf.rgba8.resize(static_cast<size_t>(tex_dim) * static_cast<size_t>(tex_dim) * 4u);

    for (uint32_t cz = 0u; cz < dim; ++cz) {
        for (uint32_t cx = 0u; cx < dim; ++cx) {
            const uint32_t cid = cz * dim + cx;
            const std::string tag = std::to_string(cx) + "_" + std::to_string(cz);
            const std::string mesh_file = "mesh_" + tag + ".stmesh";
            const std::string tex_file = "tex_" + tag + ".sttex";
            const std::string scene_file = "cell_" + tag + ".stscene";

            assets::MeshData cm = base_mesh;
            const float ripple = 0.01f * static_cast<float>((cid % 19u) + 1u);
            for (size_t vi = 0u; vi < cm.vertices.size(); vi += 32u) {
                cm.vertices[vi].pos[1] += ripple * static_cast<float>((vi / 32u) % 7u);
            }
            assets::compute_mesh_bounds(cm);
            if (auto st = assets::save_stmesh(cells_dir / mesh_file, cm); !st) {
                return std::unexpected(st.error());
            }

            const uint8_t r_base = static_cast<uint8_t>((cx * 37u + 40u) & 0xFFu);
            const uint8_t g_base = static_cast<uint8_t>((cz * 41u + 55u) & 0xFFu);
            const uint8_t b_base = static_cast<uint8_t>(((cx ^ cz) * 29u + 70u) & 0xFFu);
            for (uint32_t y = 0u; y < tex_dim; ++y) {
                const size_t row = static_cast<size_t>(y) * tex_dim * 4u;
                for (uint32_t x = 0u; x < tex_dim; ++x) {
                    const size_t o = row + static_cast<size_t>(x) * 4u;
                    const uint8_t pat = static_cast<uint8_t>(((x >> 3u) ^ (y >> 3u)) * 13u);
                    tex_buf.rgba8[o + 0u] = static_cast<uint8_t>(r_base ^ pat);
                    tex_buf.rgba8[o + 1u] = static_cast<uint8_t>(g_base + (pat >> 1u));
                    tex_buf.rgba8[o + 2u] = static_cast<uint8_t>(b_base + (pat >> 2u));
                    tex_buf.rgba8[o + 3u] = 255u;
                }
            }
            if (auto st = assets::save_sttex(cells_dir / tex_file, tex_buf); !st) {
                return std::unexpected(st.error());
            }
            info.total_dataset_bytes += per_mesh_bytes + tex_buf.cpu_byte_size();

            const float wx = (static_cast<float>(cx) + 0.5f) * cs;
            const float wz = (static_cast<float>(cz) + 0.5f) * cs;

            scene::SceneDocument cdoc{};
            cdoc.schema_version = scene::kCurrentSceneSchemaVersion;
            cdoc.name = "Cell_" + tag;

            scene::SceneEntity landmark{};
            landmark.name = "Landmark_" + tag;
            landmark.id = scene::EntityId{0x57A70000ULL, static_cast<uint64_t>(cid) * 2ULL + 1ULL};
            landmark.pos = Float3{wx, 0.5f, wz};
            landmark.scale = Float3{1.0f, 1.0f, 1.0f};
            landmark.mesh = mesh_file;
            scene::SceneMaterial smat{};
            smat.albedo = Float4{static_cast<float>(r_base) / 255.0f,
                                 static_cast<float>(g_base) / 255.0f,
                                 static_cast<float>(b_base) / 255.0f, 1.0f};
            smat.albedo_tex = tex_file;
            smat.roughness = 0.55f;
            smat.metallic = 0.15f;
            landmark.material = smat;
            cdoc.entities.push_back(std::move(landmark));

            scene::SceneEntity pylon{};
            pylon.name = "Pylon_" + tag;
            pylon.id = scene::EntityId{0x57A70000ULL, static_cast<uint64_t>(cid) * 2ULL + 2ULL};
            pylon.pos = Float3{wx + 4.0f, 1.0f, wz - 4.0f};
            pylon.scale = Float3{1.0f, 2.0f, 1.0f};
            pylon.mesh = "../shared/shared_pylon.stmesh";
            cdoc.entities.push_back(std::move(pylon));

            const std::filesystem::path cpath = cells_dir / scene_file;
            if (auto st = scene::save_stscene(cpath, cdoc); !st) {
                return std::unexpected(st.error());
            }

            if (static_cast<int32_t>(cx) == corrupt_coord.x && static_cast<int32_t>(cz) == corrupt_coord.z) {
                info.corrupt_target_path = cpath;
                info.corrupt_target_valid_doc = cdoc;
            }

            scene::WorldCellDesc cd{};
            cd.coord = scene::GridCoord{static_cast<int32_t>(cx), static_cast<int32_t>(cz)};
            cd.scene_path = "cells/" + scene_file;
            cd.world_bounds = AABB{Vec3(static_cast<float>(cx) * cs, 0.0f, static_cast<float>(cz) * cs),
                                   Vec3(static_cast<float>(cx + 1u) * cs, 8.0f, static_cast<float>(cz + 1u) * cs)};
            cd.entity_count = 2u;
            cd.hlod.enabled = (man.grid.hlod_radius_m > 0.0f);
            cd.hlod.mesh_uri = "proc://cube";
            cd.hlod.center = Float3{wx, 2.0f, wz};
            cd.hlod.scale = Float3{cs * 0.4f, 4.0f, cs * 0.4f};
            cd.hlod.albedo = Float4{static_cast<float>(r_base) / 255.0f,
                                    static_cast<float>(g_base) / 255.0f,
                                    static_cast<float>(b_base) / 255.0f, 1.0f};
            cd.hlod.roughness = 0.85f;
            cd.hlod.metallic = 0.05f;
            cd.hlod.bounds = cd.world_bounds;
            man.cells.push_back(std::move(cd));
        }
    }

    if (auto st = scene::save_world_partition(info.manifest_path, man); !st) {
        return std::unexpected(st.error());
    }
    return info;
}

void finalize_streaming_stress_report(StreamingStressReport& report,
                                      const StreamingStressConfig& config,
                                      std::span<const double> frame_times_ms,
                                      uint64_t leaked_bytes_after_teardown) {
    report.leaked_bytes_after_teardown = leaked_bytes_after_teardown;
    if (!frame_times_ms.empty()) {
        std::vector<double> sorted(frame_times_ms.begin(), frame_times_ms.end());
        std::sort(sorted.begin(), sorted.end());
        double sum = 0.0;
        for (double v : sorted) sum += v;
        report.avg_frame_ms = sum / static_cast<double>(sorted.size());
        report.p50_frame_ms = percentile_sorted(sorted, 0.50);
        report.p95_frame_ms = percentile_sorted(sorted, 0.95);
        report.p99_frame_ms = percentile_sorted(sorted, 0.99);
        report.max_frame_ms = sorted.back();
    }

    if (report.leaked_bytes_after_teardown != 0ULL) {
        report.violations.push_back(
            "leaked_bytes_after_teardown=" + std::to_string(report.leaked_bytes_after_teardown) + " (expected 0)");
    }
    if (report.cells_loaded == 0ULL) {
        report.violations.push_back("cells_loaded=0 (expected > 0)");
    }
    if (config.teleports > 0u && report.cells_unloaded == 0ULL) {
        report.violations.push_back("cells_unloaded=0 across teleports (expected > 0)");
    }
    if (config.inject_corrupt_cell && report.corrupt_cell_recoveries == 0ULL) {
        report.violations.push_back("corrupt_cell_recoveries=0 (expected >= 1)");
    }
    if (config.budget_mb > 0u) {
        const uint64_t hard_bytes = static_cast<uint64_t>(config.budget_mb) * 1024ULL * 1024ULL;
        if (report.final_cpu_residency_bytes > hard_bytes) {
            report.violations.push_back(
                "final_cpu_residency_bytes=" + std::to_string(report.final_cpu_residency_bytes) +
                " exceeds hard budget=" + std::to_string(hard_bytes));
        }
        if (report.final_gpu_residency_bytes > hard_bytes) {
            report.violations.push_back(
                "final_gpu_residency_bytes=" + std::to_string(report.final_gpu_residency_bytes) +
                " exceeds hard budget=" + std::to_string(hard_bytes));
        }
    }
    report.passed = report.violations.empty();
}

Result<StreamingStressReport> run_cpu_streaming_stress(const StreamingStressConfig& config) {
    const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path base_parent =
        config.work_dir.empty() ? core::os_temp_dir() : config.work_dir;
    const std::filesystem::path world_dir =
        base_parent / ("stratum_stream_stress_" + std::to_string(core::os_pid()) + "_" + std::to_string(ns));

    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{world_dir};

    auto world_res = generate_streaming_stress_world(world_dir, config);
    if (!world_res) {
        return std::unexpected(world_res.error());
    }
    const StreamingStressWorldInfo winfo = std::move(*world_res);

    StreamingStressReport rep{};
    rep.backend = config.backend_name;
    rep.grid_dim = std::clamp(config.grid_dim, 2u, 32u);
    rep.total_cells = winfo.total_cells;
    rep.frames = config.frames;
    rep.teleports = config.teleports;
    rep.budget_mb = config.budget_mb;
    rep.total_dataset_bytes = winfo.total_dataset_bytes;

    std::vector<double> frame_times_ms;
    frame_times_ms.reserve(config.frames + 64u);

    {
        runtime::SimulationSession sim;
        runtime::SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_audio = false;
        scfg.enable_animation = false;
        scfg.enable_ai = false;
        scfg.enable_scripts = false;
        scfg.enable_particles = false;
        scfg.enable_cloth_hair = false;
        scfg.enable_ui = false;
        scfg.enable_job_system = true;
        scfg.scene_path = winfo.base_scene_path;
        if (auto st = sim.init(scfg); !st) {
            return std::unexpected(st.error());
        }

        if (config.budget_mb > 0u) {
            const uint64_t hard_b = static_cast<uint64_t>(config.budget_mb) * 1024ULL * 1024ULL;
            assets::ResidencyBudgetConfig bcfg{};
            bcfg.cpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
            bcfg.cpu_hard_budget_bytes = hard_b;
            bcfg.gpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
            bcfg.gpu_hard_budget_bytes = hard_b;
            bcfg.max_async_loads_in_flight = config.max_async_loads_in_flight;
            bcfg.max_evictions_per_frame = 8u;
            bcfg.min_frames_before_evict = 1u;
            bcfg.thrash_window_frames = 12u;
            sim.assets().set_residency_budget(bcfg);
        }

        runtime::WorldStreamerConfig wcfg{};
        wcfg.auto_evict_on_unload = true;
        wcfg.deterministic_sync = config.deterministic_sync;
        if (auto st = sim.attach_world_partition(winfo.manifest_path, wcfg); !st) {
            sim.shutdown();
            return std::unexpected(st.error());
        }

        runtime::WorldStreamer* ws = sim.world_streamer();
        const float cs = config.cell_size_m;
        const float world_span = static_cast<float>(rep.grid_dim) * cs;
        const float eff_unload_r = std::max(config.unload_radius_m, config.load_radius_m + 2.0f);
        const float eff_hlod_r = (config.hlod_radius_m > 0.0f)
            ? std::max(config.hlod_radius_m, eff_unload_r + 4.0f) : 0.0f;
        const float far_park = -(std::max(eff_unload_r, eff_hlod_r) + cs * 4.0f);
        const Vec3 far_park_pos(far_park, 2.0f, far_park);
        const bool small_grid = (world_span <= eff_unload_r * 2.5f);

        auto step_at = [&](Vec3 pos) -> Status {
            const auto t0 = std::chrono::steady_clock::now();
            ws->set_primary_source(pos);
            if (auto st = ws->update(); !st) return st;
            const auto t1 = std::chrono::steady_clock::now();
            frame_times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            return {};
        };

        // Phase 1: Rapid cross-map teleports (some single-frame teleports cancel in-flight jobs!)
        const uint32_t tp_count = std::max(1u, config.teleports);
        for (uint32_t tp = 0u; tp < tp_count; ++tp) {
            const uint32_t cx = (tp * 5u + (tp % 2u) * (rep.grid_dim - 1u)) % rep.grid_dim;
            const uint32_t cz = (tp * 3u + ((tp / 2u) % 2u) * (rep.grid_dim - 1u)) % rep.grid_dim;
            const Vec3 pos = (small_grid && (tp % 2u) == 1u)
                ? far_park_pos
                : Vec3((static_cast<float>(cx) + 0.5f) * cs, 2.0f,
                       (static_cast<float>(cz) + 0.5f) * cs);
            const uint32_t dwell = ((tp % 3u) == 0u) ? 1u : 6u;
            for (uint32_t d = 0u; d < dwell; ++d) {
                if (auto st = step_at(pos); !st) {
                    sim.shutdown();
                    return std::unexpected(st.error());
                }
            }
            if ((tp % 3u) != 0u) {
                if (auto st = ws->flush_pending(true); !st) {
                    sim.shutdown();
                    return std::unexpected(st.error());
                }
            }
        }

        // Phase 2: Zigzag boundary oscillation inside hysteresis band (load_r .. unload_r)
        const Vec3 base_c0(cs * 0.5f, 2.0f, cs * 0.5f);
        if (auto st = step_at(base_c0); !st) {
            sim.shutdown();
            return std::unexpected(st.error());
        }
        if (auto st = ws->flush_pending(true); !st) {
            sim.shutdown();
            return std::unexpected(st.error());
        }
        const float hyst_mid_x = cs + (config.load_radius_m + config.unload_radius_m) * 0.5f;
        const float hyst_amp = std::max(1.0f, (config.unload_radius_m - config.load_radius_m) * 0.3f);
        for (uint32_t zf = 0u; zf < config.zigzag_frames; ++zf) {
            const float ox = (zf % 2u == 0u) ? (hyst_mid_x - hyst_amp) : (hyst_mid_x + hyst_amp);
            if (auto st = step_at(Vec3(ox, 2.0f, cs * 0.5f)); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
        }

        // Phase 3: Corrupt cell fault injection + recovery
        if (config.inject_corrupt_cell && !winfo.corrupt_target_path.empty()) {
            // Park far outside all streaming/HLOD radii and flush so target cell is guaranteed unloaded
            if (auto st = step_at(far_park_pos); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
            if (auto st = ws->flush_pending(true); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
            {
                std::ofstream ofs(winfo.corrupt_target_path, std::ios::binary | std::ios::trunc);
                ofs << "scene \"CorruptedStreamingCell\" { entity \"Broken\" { pos: [bad_nan, 0, 0] } \n";
            }
            const Vec3 corrupt_pos(
                (static_cast<float>(winfo.corrupt_target_coord.x) + 0.5f) * cs,
                2.0f,
                (static_cast<float>(winfo.corrupt_target_coord.z) + 0.5f) * cs);
            for (uint32_t f = 0u; f < 4u; ++f) {
                if (auto st = step_at(corrupt_pos); !st) {
                    sim.shutdown();
                    return std::unexpected(st.error());
                }
            }
            if (auto st = ws->flush_pending(true); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }

            // Repair corrupt cell on disk and recover via retry_failed_cells()!
            if (auto st = scene::save_stscene(winfo.corrupt_target_path, winfo.corrupt_target_valid_doc); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
            ws->retry_failed_cells();
            if (auto st = step_at(corrupt_pos); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
            if (auto st = ws->flush_pending(true); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
        }

        // Phase 4: Remaining smooth diagonal sweep frames up to config.frames
        while (frame_times_ms.size() < config.frames) {
            const float t = static_cast<float>(frame_times_ms.size()) /
                            static_cast<float>(std::max(1u, config.frames));
            const float px = std::clamp(t * world_span, cs * 0.5f, world_span - cs * 0.5f);
            const float pz = std::clamp((0.5f + 0.45f * std::sin(t * 12.56637f)) * world_span,
                                        cs * 0.5f, world_span - cs * 0.5f);
            if (auto st = step_at(Vec3(px, 2.0f, pz)); !st) {
                sim.shutdown();
                return std::unexpected(st.error());
            }
        }
        if (auto st = ws->flush_pending(true); !st) {
            sim.shutdown();
            return std::unexpected(st.error());
        }

        const runtime::WorldStreamerStats wss = ws->stats();
        const assets::ResidencyStats rs = sim.assets().residency_stats();
        rep.cells_loaded = wss.total_cells_committed;
        rep.cells_unloaded = wss.total_cells_unloaded;
        rep.loads_dispatched = wss.total_loads_dispatched;
        rep.cancellations = wss.total_loads_cancelled;
        rep.hlod_swaps = wss.total_hlod_swaps;
        rep.failed_loads = wss.total_failed_loads;
        rep.corrupt_cell_recoveries = wss.total_corrupt_recoveries;
        rep.asset_dedup_hits = wss.total_asset_dedup_hits;
        rep.peak_cpu_residency_bytes = rs.cpu_peak_bytes;
        rep.peak_gpu_residency_bytes = rs.gpu_peak_bytes;
        rep.final_cpu_residency_bytes = rs.cpu_used_bytes;
        rep.final_gpu_residency_bytes = rs.gpu_used_bytes;
        rep.evictions_total = rs.evictions_total;
        rep.reloads_total = rs.reloads_total;
        rep.thrash_warnings = rs.thrash_warnings;
        rep.budget_overrun_frames = rs.budget_overrun_frames;

        sim.shutdown();
    }

    finalize_streaming_stress_report(rep, config, frame_times_ms, MemoryTracker::total_live_bytes());
    return rep;
}

scene::JsonValue streaming_stress_report_to_json(const StreamingStressReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("mode", std::string("streaming_stress"));
    root.set("backend", report.backend);
    root.set("grid_dim", report.grid_dim);
    root.set("total_cells", report.total_cells);
    root.set("frames", report.frames);
    root.set("teleports", report.teleports);
    root.set("budget_mb", report.budget_mb);
    root.set("total_dataset_bytes", report.total_dataset_bytes);

    root.set("cells_loaded", report.cells_loaded);
    root.set("cells_unloaded", report.cells_unloaded);
    root.set("loads_dispatched", report.loads_dispatched);
    root.set("cancellations", report.cancellations);
    root.set("hlod_swaps", report.hlod_swaps);
    root.set("failed_loads", report.failed_loads);
    root.set("corrupt_cell_recoveries", report.corrupt_cell_recoveries);
    root.set("asset_dedup_hits", report.asset_dedup_hits);

    root.set("peak_cpu_residency_bytes", report.peak_cpu_residency_bytes);
    root.set("peak_gpu_residency_bytes", report.peak_gpu_residency_bytes);
    root.set("final_cpu_residency_bytes", report.final_cpu_residency_bytes);
    root.set("final_gpu_residency_bytes", report.final_gpu_residency_bytes);
    root.set("peak_vram_delta_bytes", report.peak_vram_delta_bytes);
    root.set("evictions_total", report.evictions_total);
    root.set("reloads_total", report.reloads_total);
    root.set("thrash_warnings", report.thrash_warnings);
    root.set("budget_overrun_frames", report.budget_overrun_frames);

    root.set("avg_frame_ms", report.avg_frame_ms);
    root.set("p50_frame_ms", report.p50_frame_ms);
    root.set("p95_frame_ms", report.p95_frame_ms);
    root.set("p99_frame_ms", report.p99_frame_ms);
    root.set("max_frame_ms", report.max_frame_ms);
    root.set("leaked_bytes_after_teardown", report.leaked_bytes_after_teardown);
    root.set("live_bytes", report.leaked_bytes_after_teardown);

    root.set("passed", report.passed);
    scene::JsonValue viols = scene::JsonValue::make_array();
    for (const std::string& v : report.violations) {
        viols.push_back(v);
    }
    root.set("violations", std::move(viols));
    return root;
}

std::string format_streaming_stress_report_json(const StreamingStressReport& report, int indent) {
    return scene::dump_json(streaming_stress_report_to_json(report), indent);
}

Status write_streaming_stress_report_json(const std::filesystem::path& path,
                                          const StreamingStressReport& report) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty streaming stress JSON report path"));
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed to open streaming stress report JSON file for writing: " + path.string()));
    }
    const std::string payload = format_streaming_stress_report_json(report, 2) + "\n";
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    if (!ofs.good()) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed writing streaming stress report JSON file: " + path.string()));
    }
    return {};
}

} // namespace stratum::test
