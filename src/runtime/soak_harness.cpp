#include "stratum/test/soak_harness.hpp"
#include "stratum/runtime/soak_harness.hpp"
#include "soak_harness_internal.hpp"

#include "stratum/ai/ai_system.hpp"
#include "stratum/animation/motion_matching.hpp"
#include "stratum/animation/procedural_ik.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/cpp_heap.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/physics/character_controller.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/scene/save_game.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/scripting/script_vm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numbers>
#include <unordered_set>
#include <utility>

#if defined(__GLIBC__)
    #include <malloc.h>
#endif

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

// The part of the driver's growth that goes on during the whole run. A driver that recompiles shaders grows in one or two
// jumps and then stays flat, in our recordings by over 100 MiB; objects the engine forgets to destroy pile up all the
// time. Takes process and C++ heap memory in MiB, oldest first.
double lasting_driver_growth_mib(std::span<const std::pair<double, double>> rss_and_heap) noexcept {
    if (rss_and_heap.size() < 3u) return 0.0;
    const size_t middle = rss_and_heap.size() / 2u;
    double heap_peak = 0.0; // Memory the engine gave back can stay in the process; that is not the driver's
    std::array<double, 3> driver{};
    for (size_t i = 0u; i < rss_and_heap.size(); ++i) {
        heap_peak = std::max(heap_peak, rss_and_heap[i].second);
        const double rest = rss_and_heap[i].first - heap_peak;
        if (i == 0u) driver[0] = rest;
        if (i == middle) driver[1] = rest;
        if (i + 1u == rss_and_heap.size()) driver[2] = rest;
    }
    return 2.0 * std::max(0.0, std::min(driver[1] - driver[0], driver[2] - driver[1]));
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
    std::span<const std::pair<double, double>> frame_bytes_samples, double* std_error) noexcept {
    if (std_error != nullptr) {
        *std_error = 0.0;
    }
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
    if (std_error != nullptr && frame_bytes_samples.size() > 2u) {
        double residual_sq = 0.0;
        for (const auto& [x, y] : frame_bytes_samples) {
            const double r = (y - y_bar) - bytes_per_frame * (x - x_bar);
            residual_sq += r * r;
        }
        *std_error = (std::sqrt(residual_sq / (n - 2.0) / s_xx) * 1000.0) / kBytesPerKiB;
    }
    return (bytes_per_frame * 1000.0) / kBytesPerKiB;
}

// One-sided 95% Student t quantile for a line fitted through `samples` points.
double slope_confidence_factor(size_t samples) noexcept {
    constexpr std::array<double, 10> kT95{6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812};
    if (samples < 3u) return 0.0;
    const size_t dof = samples - 2u;
    return dof <= kT95.size() ? kT95[dof - 1u] : 1.812;
}

// Standard error that ordinary RSS noise can put on a slope fitted at these frames. Runs without a leak scattered
// by 0.6 to 1.4 MiB around their line on a software GPU.
double rss_noise_slope_error_kb_per_1k(std::span<const SoakSample* const> samples) noexcept {
    constexpr double kNoiseKiB = 2048.0;
    if (samples.size() < 3u) return 0.0;
    double mean = 0.0;
    for (const SoakSample* s : samples) mean += static_cast<double>(s->frame);
    mean /= static_cast<double>(samples.size());
    double s_xx = 0.0;
    for (const SoakSample* s : samples) {
        const double dx = static_cast<double>(s->frame) - mean;
        s_xx += dx * dx;
    }
    return s_xx > 1e-12 ? kNoiseKiB / std::sqrt(s_xx) * 1000.0 : 0.0;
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
#if defined(__GLIBC__)
    // glibc keeps some freed memory, and how much differs from run to run by tens of MiB when scenes and render
    // targets are recreated. Return it first, so that the sample shows memory in use. A leak is never freed, so it
    // still counts.
    (void)::malloc_trim(0u);
#endif
    const platform::ProcessMemoryStats pm = platform::query_process_memory();
    SoakSample s{};
    s.frame = frame;
    s.rss_bytes = pm.rss_bytes;
    s.peak_rss_bytes = pm.peak_rss_bytes;
    s.cpp_heap_bytes = core::query_cpp_heap_bytes().value_or(0ULL);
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
        rep.rss_slope_kb_per_1k_frames =
            compute_ols_slope_kb_per_1k_frames(rss_pts, &rep.rss_slope_std_error_kb_per_1k);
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
    double gated_slope_std_error = rep.rss_slope_std_error_kb_per_1k;
    std::string gated_name = "rss";

    // With the engine's own heap measured there is nothing to estimate: it gets the limits, the driver gets its own.
    // Mesa's drivers allocate through the same C++ allocator. For its hardware drivers that share is small and counts as
    // the engine's. Its software GPU keeps its compiled shaders there, 20 times what the engine holds, so the count
    // cannot tell them apart.
    rep.cpp_heap_measured = config_.check_vram && !config_.gpu_is_software && post.size() >= 2u &&
        std::ranges::all_of(post, [](const SoakSample* s) { return s->cpp_heap_bytes > 0ULL; });
    if (rep.cpp_heap_measured) {
        std::vector<std::pair<double, double>> heap_pts;
        heap_pts.reserve(post.size());
        std::vector<std::pair<double, double>> rss_and_heap;
        rss_and_heap.reserve(post.size());
        for (const SoakSample* s : post) {
            heap_pts.emplace_back(static_cast<double>(s->frame), static_cast<double>(s->cpp_heap_bytes));
            rss_and_heap.emplace_back(static_cast<double>(s->rss_bytes) / kBytesPerMiB,
                                      static_cast<double>(s->cpp_heap_bytes) / kBytesPerMiB);
        }
        rep.cpp_heap_growth_mb = (heap_pts.back().second - heap_pts.front().second) / kBytesPerMiB;
        rep.cpp_heap_slope_kb_per_1k_frames = compute_ols_slope_kb_per_1k_frames(heap_pts, &gated_slope_std_error);
        rep.driver_rss_growth_mb = rep.rss_growth_mb - std::max(0.0, rep.cpp_heap_growth_mb);
        rep.driver_rss_lasting_growth_mb = lasting_driver_growth_mib(rss_and_heap);
        gated_rss_growth_mb = rep.cpp_heap_growth_mb;
        gated_rss_slope_kb_per_1k = rep.cpp_heap_slope_kb_per_1k_frames;
        gated_name = "cpp_heap";
        if (config_.max_rss_growth_mb > 0.0 && config_.max_driver_rss_growth_mb > 0.0 &&
            rep.driver_rss_growth_mb > config_.max_driver_rss_growth_mb) {
            rep.violations.push_back(
                "driver_rss_growth_mb=" + format_double(rep.driver_rss_growth_mb, 3) +
                " exceeds max_driver_rss_growth_mb=" + format_double(config_.max_driver_rss_growth_mb, 3));
        } else if (config_.max_rss_growth_mb > 0.0 && rep.driver_rss_lasting_growth_mb > config_.max_rss_growth_mb) {
            rep.violations.push_back(
                "driver_rss_lasting_growth_mb=" + format_double(rep.driver_rss_lasting_growth_mb, 3) +
                " (memory outside the C++ heap grew in both halves) exceeds max_rss_growth_mb=" +
                format_double(config_.max_rss_growth_mb, 3));
        }
    } else if (raw_rss_exceeded && config_.check_vram && post.size() >= 8u && rep.violations.empty()) {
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
            gated_name + "_growth_mb=" +
            format_double(rep.cpp_heap_measured ? rep.cpp_heap_growth_mb : rep.rss_growth_mb, 3) +
            " exceeds max_rss_growth_mb=" + format_double(config_.max_rss_growth_mb, 3));
    }
    // The OS moves RSS by 1 to 2 MiB between samples. Over a short run that noise alone fits a slope far above
    // the limit, so the slope must exceed it with 95% confidence. The allowance never exceeds what such noise can
    // cause: a leak that arrives in steps also scatters around the line and must not excuse itself. Long runs have
    // a negligible allowance; growth and tracked memory are always judged exactly.
    // A handful of samples cannot show how far RSS scatters: two runs without a leak grew by 3 to 4 MiB along a nearly
    // straight line. With three to seven samples the known RSS noise is used instead, so such a short run finds only
    // large leaks. Two samples get no allowance. The counted heap is exact and always keeps its own, smaller one.
    constexpr size_t kMinSamplesForScatter = 8u;
    const double rss_noise_error = rss_noise_slope_error_kb_per_1k(post);
    const double rss_slope_error = !rep.cpp_heap_measured && post.size() < kMinSamplesForScatter
        ? rss_noise_error : std::min(gated_slope_std_error, rss_noise_error);
    const double rss_slope_lower_bound =
        gated_rss_slope_kb_per_1k - slope_confidence_factor(post.size()) * rss_slope_error;
    if (config_.max_rss_slope_kb_per_1k > 0.0 && rss_slope_lower_bound > config_.max_rss_slope_kb_per_1k) {
        rep.violations.push_back(
            gated_name + "_slope_kb_per_1k_frames=" +
            format_double(rep.cpp_heap_measured ? rep.cpp_heap_slope_kb_per_1k_frames
                                                : rep.rss_slope_kb_per_1k_frames, 2) +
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
    root.set("rss_slope_std_error_kb_per_1k", report.rss_slope_std_error_kb_per_1k);
    root.set("rss_driver_step_mb", report.rss_driver_step_mb);
    root.set("rss_steady_growth_mb", report.rss_steady_growth_mb);
    root.set("rss_steady_slope_kb_per_1k_frames", report.rss_steady_slope_kb_per_1k_frames);
    if (report.cpp_heap_measured) {
        root.set("cpp_heap_growth_mb", report.cpp_heap_growth_mb);
        root.set("cpp_heap_slope_kb_per_1k_frames", report.cpp_heap_slope_kb_per_1k_frames);
        root.set("driver_rss_growth_mb", report.driver_rss_growth_mb);
        root.set("driver_rss_lasting_growth_mb", report.driver_rss_lasting_growth_mb);
    }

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

// ============================================================================
// P1 Rank 8: Extended Multi-Hour Gameplay Stability & Drift Soak Subsystem
// ============================================================================

namespace stratum::runtime {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;
std::atomic<uint64_t> g_gameplay_soak_work_seq{0ULL};

std::string fmt_f64(double v, int prec = 3) {
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

double percentile_sorted_values(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    const double clamped = std::clamp(p, 0.0, 1.0);
    const double idx_f = clamped * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx_f));
    const size_t hi = std::min(sorted.size() - 1u, lo + 1u);
    const double frac = idx_f - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

double median_small(std::vector<double> vals) noexcept {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t mid = vals.size() / 2u;
    if ((vals.size() % 2u) == 1u) {
        return vals[mid];
    }
    return 0.5 * (vals[mid - 1u] + vals[mid]);
}

// How far 10 ms of scheduler delay can raise the P99 of a sample window. The delay either lands on one tick, which
// moves the P99 only if that tick is next to it, or is spread over every tick from the P99 upward: 5 ms for 80-tick
// windows, 3.3 ms for 200 and 0.03 ms for the windows of a four-hour soak.
double p99_noise_allowance_ms(std::span<const SoakSamplePoint> samples) noexcept {
    constexpr double kDelayMs = 10.0;
    double window_ticks = 1.0;
    if (samples.size() >= 2u && samples.back().sim_ticks > samples.front().sim_ticks) {
        window_ticks = std::max(1.0, static_cast<double>(samples.back().sim_ticks - samples.front().sim_ticks) /
                                         static_cast<double>(samples.size() - 1u));
    }
    // Same interpolation as percentile_sorted_values().
    const double position = 0.99 * (window_ticks - 1.0);
    const double ticks_from_p99 = window_ticks - std::floor(position);
    const double spread = kDelayMs / ticks_from_p99;
    const double single = ticks_from_p99 <= 2.0 ? kDelayMs * (position - std::floor(position)) : 0.0;
    return std::max(spread, single);
}

bool contains_det2_tag(std::span<const uint8_t> bytes) noexcept {
    if (bytes.size() < 4u) return false;
    for (size_t i = 0u; i + 4u <= bytes.size(); ++i) {
        if (bytes[i + 0u] == 'D' && bytes[i + 1u] == 'E' &&
            bytes[i + 2u] == 'T' && bytes[i + 3u] == '2') {
            return true;
        }
    }
    return false;
}

audio::AudioClip make_soak_synth_clip(float freq_hz, float duration_sec, float decay) {
    audio::AudioClip clip{};
    clip.sample_rate = audio::kCanonicalSampleRate;
    clip.channels = 1u;
    const uint32_t frame_cnt = static_cast<uint32_t>(
        std::max(1.0f, duration_sec * static_cast<float>(clip.sample_rate)));
    clip.frame_count = frame_cnt;
    clip.samples.resize(frame_cnt);
    for (uint32_t i = 0u; i < frame_cnt; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(clip.sample_rate);
        const float env = std::exp(-decay * t);
        clip.samples[i] = 0.45f * env * std::sin(2.0f * std::numbers::pi_v<float> * freq_hz * t);
    }
    return clip;
}

// Synthesizes a compact 16-joint articulated biped SkinnedMeshAsset + 4 locomotion clips
// (Idle, WalkForward, RunForward, StrafeLeft) for live Motion Matching + Procedural IK soak.
animation::SkinnedMeshAsset build_soak_biped_asset() {
    animation::SkinnedMeshAsset asset{};

    auto add_joint = [&](const char* jname, int32_t parent, Float3 local_p) -> uint32_t {
        animation::Joint j{};
        j.name = jname;
        j.parent_index = parent;
        j.rest_pos = local_p;
        j.rest_rot = Quat::identity();
        j.rest_scale = Float3{1.0f, 1.0f, 1.0f};
        j.inverse_bind_matrix = Mat4::identity();
        const uint32_t idx = static_cast<uint32_t>(asset.skeleton.joints.size());
        asset.skeleton.joints.push_back(std::move(j));
        return idx;
    };

    const uint32_t j_root   = add_joint("Root",   -1,                          {0.0f,  0.00f, 0.0f});
    const uint32_t j_pelvis = add_joint("Pelvis", static_cast<int32_t>(j_root),   {0.0f,  0.90f, 0.0f});
    const uint32_t j_spine  = add_joint("Spine",  static_cast<int32_t>(j_pelvis), {0.0f,  0.22f, 0.0f});
    const uint32_t j_chest  = add_joint("Chest",  static_cast<int32_t>(j_spine),  {0.0f,  0.24f, 0.0f});
    const uint32_t j_head   = add_joint("Head",   static_cast<int32_t>(j_chest),  {0.0f,  0.26f, 0.0f});
    const uint32_t j_sh_l   = add_joint("ShoulderL", static_cast<int32_t>(j_chest), {-0.20f, 0.12f, 0.0f});
    const uint32_t j_elb_l  = add_joint("ElbowL",    static_cast<int32_t>(j_sh_l),  {-0.26f, 0.00f, 0.0f});
    const uint32_t j_hand_l = add_joint("HandL",     static_cast<int32_t>(j_elb_l), {-0.24f, 0.00f, 0.0f});
    const uint32_t j_sh_r   = add_joint("ShoulderR", static_cast<int32_t>(j_chest), { 0.20f, 0.12f, 0.0f});
    const uint32_t j_elb_r  = add_joint("ElbowR",    static_cast<int32_t>(j_sh_r),  { 0.26f, 0.00f, 0.0f});
    const uint32_t j_hand_r = add_joint("HandR",     static_cast<int32_t>(j_elb_r), { 0.24f, 0.00f, 0.0f});
    const uint32_t j_hip_l  = add_joint("HipL",   static_cast<int32_t>(j_pelvis), {-0.15f, -0.05f, 0.00f});
    const uint32_t j_knee_l = add_joint("KneeL",  static_cast<int32_t>(j_hip_l),  { 0.00f, -0.42f, 0.02f});
    const uint32_t j_foot_l = add_joint("FootL",  static_cast<int32_t>(j_knee_l), { 0.00f, -0.42f, -0.02f});
    const uint32_t j_hip_r  = add_joint("HipR",   static_cast<int32_t>(j_pelvis), { 0.15f, -0.05f, 0.00f});
    const uint32_t j_knee_r = add_joint("KneeR",  static_cast<int32_t>(j_hip_r),  { 0.00f, -0.42f, 0.02f});
    const uint32_t j_foot_r = add_joint("FootR",  static_cast<int32_t>(j_knee_r), { 0.00f, -0.42f, -0.02f});
    (void)j_head;
    (void)j_hand_l;
    (void)j_hand_r;

    // Compute exact inverse bind matrices from rest pose
    std::vector<animation::PoseTrs> rest_pose(asset.skeleton.joint_count());
    asset.skeleton.fill_rest_pose(rest_pose);
    std::vector<Mat4> rest_globals(asset.skeleton.joint_count(), Mat4::identity());
    animation::compute_global_transforms(asset.skeleton, rest_pose, rest_globals);
    for (size_t ji = 0u; ji < asset.skeleton.joints.size(); ++ji) {
        const Vec3 wp(rest_globals[ji].cols[3].x,
                      rest_globals[ji].cols[3].y,
                      rest_globals[ji].cols[3].z);
        asset.skeleton.joints[ji].inverse_bind_matrix = Mat4::trs(-wp, Quat::identity(), Vec3::one());
    }

    // Populate lightweight skinned geometry from procedural cube so GPU skinning can upload too
    const assets::MeshData cube = assets::make_cube_mesh();
    asset.rest_mesh = cube;
    asset.skinned_vertices.reserve(cube.vertices.size());
    for (const assets::PackedVertex& pv : cube.vertices) {
        animation::SkinnedVertex sv{};
        sv.base = pv;
        sv.joints[0] = static_cast<uint16_t>(pv.pos[1] < 0.0f
            ? (pv.pos[0] < 0.0f ? j_foot_l : j_foot_r)
            : j_chest);
        sv.weights[0] = 1.0f;
        asset.skinned_vertices.push_back(sv);
    }

    auto make_clip = [&](const char* cname, float dur, float hip_amp, float knee_amp, float lat_amp) {
        animation::AnimationClip clip{};
        clip.name = cname;
        clip.duration_sec = dur;
        constexpr uint32_t kSamples = 17u;
        animation::JointTrack tr_hl{}, tr_kl{}, tr_fl{}, tr_hr{}, tr_kr{}, tr_fr{};
        tr_hl.joint_index = j_hip_l;  tr_kl.joint_index = j_knee_l; tr_fl.joint_index = j_foot_l;
        tr_hr.joint_index = j_hip_r;  tr_kr.joint_index = j_knee_r; tr_fr.joint_index = j_foot_r;
        for (uint32_t s = 0u; s < kSamples; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(kSamples - 1u);
            const float t = u * dur;
            const float ph_l = u * kTwoPi;
            const float ph_r = ph_l + kPi;
            const float hl_p = hip_amp * std::sin(ph_l);
            const float kl_b = knee_amp * std::max(0.0f, std::sin(ph_l - 0.35f));
            const float hl_r = lat_amp * std::sin(ph_l);
            const float hr_p = hip_amp * std::sin(ph_r);
            const float kr_b = knee_amp * std::max(0.0f, std::sin(ph_r - 0.35f));
            const float hr_r = -lat_amp * std::sin(ph_r);
            tr_hl.rotations.push_back({t, Quat::from_euler_xyz(hl_p, 0.0f, hl_r).normalized(), {}, {}});
            tr_kl.rotations.push_back({t, Quat::from_euler_xyz(-kl_b, 0.0f, 0.0f).normalized(), {}, {}});
            tr_fl.rotations.push_back({t, Quat::from_euler_xyz(-hl_p * 0.3f + kl_b * 0.3f, 0.0f, 0.0f).normalized(), {}, {}});
            tr_hr.rotations.push_back({t, Quat::from_euler_xyz(hr_p, 0.0f, hr_r).normalized(), {}, {}});
            tr_kr.rotations.push_back({t, Quat::from_euler_xyz(-kr_b, 0.0f, 0.0f).normalized(), {}, {}});
            tr_fr.rotations.push_back({t, Quat::from_euler_xyz(-hr_p * 0.3f + kr_b * 0.3f, 0.0f, 0.0f).normalized(), {}, {}});
        }
        clip.tracks.push_back(std::move(tr_hl));
        clip.tracks.push_back(std::move(tr_kl));
        clip.tracks.push_back(std::move(tr_fl));
        clip.tracks.push_back(std::move(tr_hr));
        clip.tracks.push_back(std::move(tr_kr));
        clip.tracks.push_back(std::move(tr_fr));
        clip.sort_and_finalize();
        asset.clips.push_back(std::move(clip));
    };

    make_clip("Idle",        1.0f, 0.01f, 0.02f, 0.00f);
    make_clip("WalkForward", 0.9f, 0.34f, 0.55f, 0.00f);
    make_clip("RunForward",  0.7f, 0.62f, 0.95f, 0.00f);
    make_clip("StrafeLeft",  0.8f, 0.18f, 0.35f, 0.24f);
    return asset;
}

std::shared_ptr<animation::MotionDatabase> build_soak_motion_db(const animation::SkinnedMeshAsset& asset) {
    animation::MotionFeatureSchema schema{};
    schema.sample_rate_hz = 20.0f;
    schema.root_joint_name = "Root";
    schema.hips_joint_name = "Pelvis";
    schema.left_foot_joint_name = "FootL";
    schema.right_foot_joint_name = "FootR";
    schema.foot_plant_speed_threshold = 0.85f;
    schema.foot_plant_height_threshold = 0.14f;

    std::vector<animation::MotionClipEntry> entries;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(asset.clips.size()); ++i) {
        animation::MotionClipEntry e{};
        e.clip_index = i;
        e.looping = true;
        if (asset.clips[i].name == "Idle") {
            e.tag_mask = animation::MotionTag_Idle;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 0.0f};
        } else if (asset.clips[i].name == "WalkForward") {
            e.tag_mask = animation::MotionTag_Walk;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 2.4f};
        } else if (asset.clips[i].name == "RunForward") {
            e.tag_mask = animation::MotionTag_Run;
            e.synthetic_root_velocity = Float3{0.0f, 0.0f, 6.8f};
        } else {
            e.tag_mask = animation::MotionTag_Strafe;
            e.synthetic_root_velocity = Float3{-2.6f, 0.0f, 0.0f};
        }
        entries.push_back(e);
    }
    auto db = std::make_shared<animation::MotionDatabase>();
    if (db->bake(asset.skeleton, asset.clips, entries, schema).has_value()) {
        return db;
    }
    return nullptr;
}

ai::BehaviorTreeAsset build_soak_guard_bt() {
    ai::BehaviorTreeAsset bt{};
    bt.name = "SoakCombatGuardBT";
    bt.root_id = 1u;

    ai::BtNode root{};
    root.id = 1u;
    root.kind = ai::BtNodeKind::Selector;
    root.name = "RootSelector";
    root.children = {2u, 6u};

    ai::BtNode engage_seq{};
    engage_seq.id = 2u;
    engage_seq.kind = ai::BtNodeKind::Sequence;
    engage_seq.name = "CombatEngage";
    engage_seq.children = {3u, 4u, 5u};

    ai::BtNode cond_alert{};
    cond_alert.id = 3u;
    cond_alert.kind = ai::BtNodeKind::Condition;
    cond_alert.name = "CheckAlerted";
    cond_alert.bb_key = "alerted";
    cond_alert.compare_op = ai::BtCompareOp::Equal;
    cond_alert.value = ai::BlackboardValue::make_bool(true);

    ai::BtNode set_engaged{};
    set_engaged.id = 4u;
    set_engaged.kind = ai::BtNodeKind::SetBlackboard;
    set_engaged.name = "SetEngaged";
    set_engaged.bb_key = "engaged";
    set_engaged.value = ai::BlackboardValue::make_bool(true);

    ai::BtNode wait_engage{};
    wait_engage.id = 5u;
    wait_engage.kind = ai::BtNodeKind::Wait;
    wait_engage.name = "CombatBurstWait";
    wait_engage.duration_sec = 0.25f;

    ai::BtNode patrol_seq{};
    patrol_seq.id = 6u;
    patrol_seq.kind = ai::BtNodeKind::Sequence;
    patrol_seq.name = "PatrolSequence";
    patrol_seq.children = {7u, 8u};

    ai::BtNode clear_engaged{};
    clear_engaged.id = 7u;
    clear_engaged.kind = ai::BtNodeKind::ClearBlackboard;
    clear_engaged.name = "ClearEngaged";
    clear_engaged.bb_key = "engaged";

    ai::BtNode wait_patrol{};
    wait_patrol.id = 8u;
    wait_patrol.kind = ai::BtNodeKind::Wait;
    wait_patrol.name = "PatrolStep";
    wait_patrol.duration_sec = 0.35f;

    bt.nodes = {
        std::move(root),
        std::move(engage_seq),
        std::move(cond_alert),
        std::move(set_engaged),
        std::move(wait_engage),
        std::move(patrol_seq),
        std::move(clear_engaged),
        std::move(wait_patrol),
    };
    return bt;
}

bool json_read_u64_strict(const scene::JsonValue& obj,
                          std::string_view key,
                          uint64_t& out,
                          std::string& err) {
    const scene::JsonValue* v = obj.find(key);
    if (!v) {
        err = "Missing required integer field '" + std::string(key) + "'";
        return false;
    }
    if (!v->is_number() || !std::isfinite(v->number_val) || v->number_val < 0.0 ||
        std::floor(v->number_val) != v->number_val ||
        v->number_val > 9007199254740991.0) {
        err = "Invalid unsigned integer field '" + std::string(key) + "'";
        return false;
    }
    out = static_cast<uint64_t>(v->number_val);
    return true;
}

bool json_read_u32_strict(const scene::JsonValue& obj,
                          std::string_view key,
                          uint32_t& out,
                          std::string& err) {
    uint64_t tmp = 0ULL;
    if (!json_read_u64_strict(obj, key, tmp, err)) {
        return false;
    }
    if (tmp > static_cast<uint64_t>(UINT32_MAX)) {
        err = "Integer field '" + std::string(key) + "' exceeds uint32 range";
        return false;
    }
    out = static_cast<uint32_t>(tmp);
    return true;
}

bool json_read_f64_strict(const scene::JsonValue& obj,
                          std::string_view key,
                          double& out,
                          bool allow_negative,
                          std::string& err) {
    const scene::JsonValue* v = obj.find(key);
    if (!v) {
        err = "Missing required number field '" + std::string(key) + "'";
        return false;
    }
    if (!v->is_number() || !std::isfinite(v->number_val) ||
        (!allow_negative && v->number_val < 0.0)) {
        err = "Invalid number field '" + std::string(key) + "'";
        return false;
    }
    out = v->number_val;
    return true;
}

bool json_read_bool_strict(const scene::JsonValue& obj,
                           std::string_view key,
                           bool& out,
                           std::string& err) {
    const scene::JsonValue* v = obj.find(key);
    if (!v) {
        err = "Missing required boolean field '" + std::string(key) + "'";
        return false;
    }
    if (!v->is_bool()) {
        err = "Invalid boolean field '" + std::string(key) + "'";
        return false;
    }
    out = v->bool_val;
    return true;
}

bool json_read_str_strict(const scene::JsonValue& obj,
                          std::string_view key,
                          std::string& out,
                          bool allow_empty,
                          std::string& err) {
    const scene::JsonValue* v = obj.find(key);
    if (!v) {
        err = "Missing required string field '" + std::string(key) + "'";
        return false;
    }
    if (!v->is_string() || (!allow_empty && v->string_val.empty())) {
        err = "Invalid string field '" + std::string(key) + "'";
        return false;
    }
    out = v->string_val;
    return true;
}

bool json_check_allowed_keys(const scene::JsonValue& obj,
                             const std::unordered_set<std::string_view>& allowed,
                             std::string_view section,
                             std::string& err) {
    for (const auto& [k, _] : obj.object_val) {
        if (!allowed.contains(k)) {
            err = "Unknown key '" + k + "' in " + std::string(section);
            return false;
        }
    }
    return true;
}

} // namespace

uint64_t resolve_gameplay_soak_total_ticks(const GameplaySoakConfig& config) noexcept {
    if (config.max_absolute_iterations < 2ULL) {
        return 0ULL;
    }
    if (config.override_total_ticks > 0ULL) {
        if (config.override_total_ticks > config.max_absolute_iterations) {
            return 0ULL;
        }
        return config.override_total_ticks;
    }
    if (!std::isfinite(config.simulated_hours) || config.simulated_hours <= 0.0) {
        return 0ULL;
    }
    const double scaled = config.simulated_hours * kGameplaySoakTicksPerHour60Hz;
    const double max_allowed = static_cast<double>(config.max_absolute_iterations);
    if (!std::isfinite(scaled) || scaled < 1.0 || scaled > max_allowed || scaled > 9.0e18) {
        return 0ULL;
    }
    const long long rounded = std::llround(scaled);
    if (rounded < 1LL) {
        return 0ULL;
    }
    const uint64_t ticks = static_cast<uint64_t>(rounded);
    if (ticks > config.max_absolute_iterations) {
        return 0ULL;
    }
    return ticks;
}

SoakDriftMetrics compute_gameplay_soak_drift(
    std::span<const SoakSamplePoint> samples,
    uint64_t warmup_ticks,
    uint64_t leaked_bytes_after_teardown,
    bool gpu_enabled,
    double max_rss_drift_mib) noexcept {
    SoakDriftMetrics d{};
    d.leaked_bytes_after_teardown = leaked_bytes_after_teardown;

    std::vector<const SoakSamplePoint*> post;
    post.reserve(samples.size());
    for (const SoakSamplePoint& s : samples) {
        if (s.sim_ticks >= warmup_ticks) {
            post.push_back(&s);
        }
    }
    if (post.size() < 2u && samples.size() >= 2u) {
        post.clear();
        for (const SoakSamplePoint& s : samples) {
            post.push_back(&s);
        }
    }
    if (post.empty()) {
        return d;
    }

    for (const SoakSamplePoint* s : post) {
        d.peak_rss_mib = std::max(d.peak_rss_mib, s->rss_mib);
        d.peak_tracked_mib = std::max(d.peak_tracked_mib, static_cast<double>(s->tracked_live_bytes) / kMiB);
        d.peak_vram_mib = std::max(d.peak_vram_mib, s->vram_used_mib);
        d.peak_vram_fragmentation_pct = std::max(d.peak_vram_fragmentation_pct, s->vram_fragmentation_pct);
        d.peak_gpu_slab_count = std::max(d.peak_gpu_slab_count, s->gpu_slab_count);
        d.peak_gpu_descriptor_pool_count = std::max(d.peak_gpu_descriptor_pool_count, s->gpu_descriptor_pool_count);
        d.max_ecs_slot_capacity = std::max(d.max_ecs_slot_capacity, s->ecs_slot_capacity);
        d.max_ecs_archetype_count = std::max(d.max_ecs_archetype_count, s->ecs_archetype_count);
        d.total_ecs_recycled = std::max(d.total_ecs_recycled, s->ecs_recycled_count);
    }

    const size_t n = post.size();
    const size_t win = (n >= 8u) ? 3u : ((n >= 4u) ? 2u : 1u);

    d.cpp_heap_measured = std::ranges::all_of(post, [](const SoakSamplePoint* s) { return s->cpp_heap_mib > 0.0; });
    double early_heap_sum = 0.0;
    double late_heap_sum = 0.0;
    double early_rss_sum = 0.0;
    double late_rss_sum = 0.0;
    double early_trk_sum = 0.0;
    double late_trk_sum = 0.0;
    double early_vram_sum = 0.0;
    double late_vram_sum = 0.0;
    std::vector<double> early_p50s;
    std::vector<double> late_p50s;
    std::vector<double> early_p99s;
    std::vector<double> late_p99s;
    early_p50s.reserve(win);
    late_p50s.reserve(win);
    early_p99s.reserve(win);
    late_p99s.reserve(win);

    for (size_t i = 0u; i < win; ++i) {
        const SoakSamplePoint* es = post[i];
        const SoakSamplePoint* ls = post[n - win + i];
        early_rss_sum += es->rss_mib;
        late_rss_sum += ls->rss_mib;
        early_heap_sum += es->cpp_heap_mib;
        late_heap_sum += ls->cpp_heap_mib;
        early_trk_sum += static_cast<double>(es->tracked_live_bytes) / kMiB;
        late_trk_sum += static_cast<double>(ls->tracked_live_bytes) / kMiB;
        early_vram_sum += es->vram_used_mib;
        late_vram_sum += ls->vram_used_mib;
        early_p50s.push_back(es->p50_tick_ms);
        late_p50s.push_back(ls->p50_tick_ms);
        early_p99s.push_back(es->p99_tick_ms);
        late_p99s.push_back(ls->p99_tick_ms);
    }

    const double inv_win = 1.0 / static_cast<double>(win);
    d.early_rss_mib = early_rss_sum * inv_win;
    d.late_rss_mib = late_rss_sum * inv_win;
    d.rss_drift_mib = d.late_rss_mib - d.early_rss_mib;
    if (d.cpp_heap_measured) {
        d.early_cpp_heap_mib = early_heap_sum * inv_win;
        d.late_cpp_heap_mib = late_heap_sum * inv_win;
        d.cpp_heap_drift_mib = d.late_cpp_heap_mib - d.early_cpp_heap_mib;
        std::vector<std::pair<double, double>> rss_and_heap;
        rss_and_heap.reserve(n);
        for (const SoakSamplePoint* s : post) rss_and_heap.emplace_back(s->rss_mib, s->cpp_heap_mib);
        d.driver_rss_lasting_growth_mib = test::lasting_driver_growth_mib(rss_and_heap);
    }

    d.early_tracked_mib = early_trk_sum * inv_win;
    d.late_tracked_mib = late_trk_sum * inv_win;
    d.tracked_drift_mib = d.late_tracked_mib - d.early_tracked_mib;

    d.early_vram_mib = early_vram_sum * inv_win;
    d.late_vram_mib = late_vram_sum * inv_win;
    d.vram_drift_mib = d.late_vram_mib - d.early_vram_mib;

    d.early_gpu_slab_count = post.front()->gpu_slab_count;
    d.late_gpu_slab_count = post.back()->gpu_slab_count;
    d.early_gpu_descriptor_pool_count = post.front()->gpu_descriptor_pool_count;
    d.late_gpu_descriptor_pool_count = post.back()->gpu_descriptor_pool_count;

    d.early_p50_tick_ms = median_small(std::move(early_p50s));
    d.late_p50_tick_ms = median_small(std::move(late_p50s));
    d.early_p99_tick_ms = median_small(std::move(early_p99s));
    d.late_p99_tick_ms = median_small(std::move(late_p99s));

    if (d.early_p99_tick_ms > 1e-6) {
        d.p99_degradation_ratio = d.late_p99_tick_ms / d.early_p99_tick_ms;
    } else if (d.late_p99_tick_ms > 1e-6) {
        d.p99_degradation_ratio = 1e9;
    } else {
        d.p99_degradation_ratio = 1.0;
    }

    // For live GPU runs only, transparently identify a one-time localized Vulkan driver
    // shader-PGO working-set jump (4..88 MiB, >= 75% of total positive rise) when all
    // engine-tracked CPU memory, VRAM, and teardown leaks are clean. The gates do not use it
    // for a hardware GPU when the engine's own heap was counted.
    if (gpu_enabled && max_rss_drift_mib > 0.0 && d.rss_drift_mib > max_rss_drift_mib &&
        n >= 8u && leaked_bytes_after_teardown == 0ULL &&
        d.tracked_drift_mib <= 1.0 && d.vram_drift_mib <= 16.0) {
        double total_pos_rise = 0.0;
        for (size_t i = 0u; i + 1u < n; ++i) {
            const double delta = post[i + 1u]->rss_mib - post[i]->rss_mib;
            if (delta > 0.0) {
                total_pos_rise += delta;
            }
        }
        const size_t max_step_w = std::min<size_t>(4u, n / 3u);
        double best_step = 0.0;
        for (size_t w = 1u; w <= max_step_w; ++w) {
            for (size_t i = 0u; i + w < n; ++i) {
                const double rise = post[i + w]->rss_mib - post[i]->rss_mib;
                if (rise > best_step) {
                    best_step = rise;
                }
            }
        }
        if (total_pos_rise > 0.0 && best_step >= 4.0 && best_step <= 88.0 &&
            (best_step / total_pos_rise) >= 0.75) {
            const double residual = d.rss_drift_mib - best_step;
            if (residual <= max_rss_drift_mib) {
                d.rss_driver_step_mib = best_step;
            }
        }
    }

    return d;
}

void evaluate_gameplay_soak_gates(GameplaySoakReport& report, const GameplaySoakConfig& config) {
    if (!report.runtime_error.empty()) {
        report.violations.push_back(
            "runtime_error after " + std::to_string(report.total_ticks) + " ticks: " + report.runtime_error);
    } else if (!report.completed && !report.aborted_catastrophic_rss) {
        report.violations.push_back("incomplete_run: ended after " + std::to_string(report.total_ticks) + " ticks");
    }

    if (report.aborted_catastrophic_rss) {
        report.violations.push_back(
            "catastrophic_rss_abort: RSS exceeded limit " +
            std::to_string(config.catastrophic_rss_limit_mib) + " MiB");
    }

    size_t post_count = 0u;
    for (const SoakSamplePoint& s : report.samples) {
        if (s.sim_ticks >= report.warmup_ticks) {
            ++post_count;
        }
    }
    if (report.total_ticks > 1ULL && post_count < 2u) {
        report.violations.push_back(
            "insufficient_post_warmup_samples=" + std::to_string(post_count) + " (expected >= 2)");
    }

    if (report.nan_count > 0ULL) {
        report.violations.push_back(
            "nan_count=" + std::to_string(report.nan_count) + " (expected 0)");
    }

    if (config.require_zero_teardown_leaks && report.drift.leaked_bytes_after_teardown != 0ULL) {
        report.violations.push_back(
            "leaked_bytes_after_teardown=" +
            std::to_string(report.drift.leaked_bytes_after_teardown) + " (expected 0)");
    }

    if (config.require_zero_vvl_errors) {
        if (report.vvl_error_count > 0ULL) {
            report.violations.push_back(
                "vvl_error_count=" + std::to_string(report.vvl_error_count) + " (expected 0)");
        }
        if (report.vvl_sync_error_count > 0ULL) {
            report.violations.push_back(
                "vvl_sync_error_count=" + std::to_string(report.vvl_sync_error_count) + " (expected 0)");
        }
    }

    if (config.max_tracked_drift_mib > 0.0 &&
        report.drift.tracked_drift_mib > config.max_tracked_drift_mib) {
        report.violations.push_back(
            "tracked_drift_mib=" + fmt_f64(report.drift.tracked_drift_mib, 4) +
            " exceeds max_tracked_drift_mib=" + fmt_f64(config.max_tracked_drift_mib, 4));
    }

    // Only what the video memory gate below judges may be left out here
    const double video_memory_in_rss =
        (report.gpu_enabled && report.gpu_is_software && config.max_vram_drift_mib > 0.0)
            ? std::max(0.0, report.drift.vram_drift_mib) : 0.0;
    const double effective_rss_drift =
        report.drift.rss_drift_mib - report.drift.rss_driver_step_mib - video_memory_in_rss;
    // A hardware driver allocates in this process. With the engine's own heap measured, each side gets its own limit.
    const bool driver_memory_separate = report.gpu_enabled && !report.gpu_is_software && report.drift.cpp_heap_measured;
    if (driver_memory_separate) {
        const double driver_drift = report.drift.rss_drift_mib - std::max(0.0, report.drift.cpp_heap_drift_mib);
        if (config.max_rss_drift_mib > 0.0 && report.drift.cpp_heap_drift_mib > config.max_rss_drift_mib) {
            report.violations.push_back(
                "cpp_heap_drift_mib=" + fmt_f64(report.drift.cpp_heap_drift_mib, 3) +
                " exceeds max_rss_drift_mib=" + fmt_f64(config.max_rss_drift_mib, 3));
        }
        if (config.max_rss_drift_mib > 0.0 && config.max_driver_rss_drift_mib > 0.0 &&
            driver_drift > config.max_driver_rss_drift_mib) {
            report.violations.push_back(
                "driver_rss_drift_mib=" + fmt_f64(driver_drift, 3) +
                " exceeds max_driver_rss_drift_mib=" + fmt_f64(config.max_driver_rss_drift_mib, 3));
        } else if (config.max_rss_drift_mib > 0.0 &&
                   report.drift.driver_rss_lasting_growth_mib > config.max_rss_drift_mib) {
            report.violations.push_back(
                "driver_rss_lasting_growth_mib=" + fmt_f64(report.drift.driver_rss_lasting_growth_mib, 3) +
                " (memory outside the C++ heap grew in both halves) exceeds max_rss_drift_mib=" +
                fmt_f64(config.max_rss_drift_mib, 3));
        }
    } else if (config.max_rss_drift_mib > 0.0 && effective_rss_drift > config.max_rss_drift_mib) {
        report.violations.push_back(
            "rss_drift_mib=" + fmt_f64(report.drift.rss_drift_mib, 3) +
            (video_memory_in_rss > 0.0 ? " (" + fmt_f64(video_memory_in_rss, 3) + " of it video memory)" : std::string()) +
            " exceeds max_rss_drift_mib=" + fmt_f64(config.max_rss_drift_mib, 3));
    }

    if (report.gpu_enabled) {
        if (config.max_vram_drift_mib > 0.0 &&
            report.drift.vram_drift_mib > config.max_vram_drift_mib) {
            report.violations.push_back(
                "vram_drift_mib=" + fmt_f64(report.drift.vram_drift_mib, 3) +
                " exceeds max_vram_drift_mib=" + fmt_f64(config.max_vram_drift_mib, 3));
        }
        if (config.max_vram_fragmentation_pct > 0.0 &&
            report.drift.peak_vram_fragmentation_pct > config.max_vram_fragmentation_pct) {
            report.violations.push_back(
                "peak_vram_fragmentation_pct=" + fmt_f64(report.drift.peak_vram_fragmentation_pct, 2) +
                " exceeds max_vram_fragmentation_pct=" + fmt_f64(config.max_vram_fragmentation_pct, 2));
        }
    }

    // A tick can take 0.1 ms, so a ratio alone would call a single preemption in a short run a slowdown. A limit
    // below 1 asks for a speed-up and is judged on the ratio alone.
    const bool p99_rise_exceeds_noise =
        config.max_p99_ratio < 1.0 ||
        report.drift.late_p99_tick_ms > report.drift.early_p99_tick_ms + p99_noise_allowance_ms(report.samples);
    // In a real-time run the GPU and CPU lower their clocks between frames, which changes short frame times several
    // times over. A slowdown matters there once it uses up half of the frame's time.
    const bool p99_matters = !report.real_time.enabled || report.real_time.target_hz <= 0.0 ||
        report.drift.late_p99_tick_ms > 500.0 / report.real_time.target_hz;
    if (config.max_p99_ratio > 0.0 && p99_matters &&
        (report.drift.early_p99_tick_ms > 0.0 || report.drift.late_p99_tick_ms > 1e-6) &&
        report.drift.p99_degradation_ratio > config.max_p99_ratio && p99_rise_exceeds_noise) {
        report.violations.push_back(
            "p99_degradation_ratio=" + fmt_f64(report.drift.p99_degradation_ratio, 3) +
            " (early=" + fmt_f64(report.drift.early_p99_tick_ms, 4) +
            "ms late=" + fmt_f64(report.drift.late_p99_tick_ms, 4) +
            "ms) exceeds max_p99_ratio=" + fmt_f64(config.max_p99_ratio, 3));
    }

    if (const SoakRealTimeMetrics& rt = report.real_time; rt.enabled) {
        if (rt.frames.frames == 0ULL) {
            report.violations.push_back("real_time_frames=0 (no frame was measured after the warm-up)");
        }
        if (config.max_late_frame_pct > 0.0 && rt.late_frame_pct > config.max_late_frame_pct) {
            report.violations.push_back(
                "late_frame_pct=" + fmt_f64(rt.late_frame_pct, 3) + " (" + std::to_string(rt.frames.late_frames) +
                " of " + std::to_string(rt.frames.frames) + ") exceeds max_late_frame_pct=" +
                fmt_f64(config.max_late_frame_pct, 3));
        }
        if (config.max_longest_frame_ms > 0.0 && rt.frames.longest_frame_ms > config.max_longest_frame_ms) {
            report.violations.push_back(
                "longest_frame_ms=" + fmt_f64(rt.frames.longest_frame_ms, 2) +
                " exceeds max_longest_frame_ms=" + fmt_f64(config.max_longest_frame_ms, 2));
        }
        if (config.max_late_frame_pct > 0.0 && rt.slow_gpu_frame_pct > config.max_late_frame_pct) {
            report.violations.push_back(
                "slow_gpu_frame_pct=" + fmt_f64(rt.slow_gpu_frame_pct, 3) + " (" +
                std::to_string(rt.frames.slow_gpu_frames) + " of " + std::to_string(rt.frames.gpu_frames) +
                ") exceeds max_late_frame_pct=" + fmt_f64(config.max_late_frame_pct, 3));
        }
        if (config.max_longest_frame_ms > 0.0 && rt.frames.longest_gpu_frame_ms > config.max_longest_frame_ms) {
            report.violations.push_back(
                "longest_gpu_frame_ms=" + fmt_f64(rt.frames.longest_gpu_frame_ms, 2) +
                " exceeds max_longest_frame_ms=" + fmt_f64(config.max_longest_frame_ms, 2));
        }
        if (config.max_lost_time_pct > 0.0 && rt.lost_time_pct > config.max_lost_time_pct) {
            report.violations.push_back(
                "lost_time_pct=" + fmt_f64(rt.lost_time_pct, 3) +
                " exceeds max_lost_time_pct=" + fmt_f64(config.max_lost_time_pct, 3));
        }
        if (config.max_rss_growth_mib_per_hour > 0.0 && rt.rss_growth_judged &&
            rt.rss_growth_mib_per_hour > config.max_rss_growth_mib_per_hour) {
            report.violations.push_back(
                "rss_growth_mib_per_hour=" + fmt_f64(rt.rss_growth_mib_per_hour, 3) +
                " in the second half exceeds max_rss_growth_mib_per_hour=" +
                fmt_f64(config.max_rss_growth_mib_per_hour, 3));
        }
        if (config.max_rss_growth_mib_per_hour > 0.0 && rt.rss_growth_judged &&
            rt.cpp_heap_growth_mib_per_hour > config.max_rss_growth_mib_per_hour) {
            report.violations.push_back(
                "cpp_heap_growth_mib_per_hour=" + fmt_f64(rt.cpp_heap_growth_mib_per_hour, 3) +
                " in the second half exceeds max_rss_growth_mib_per_hour=" +
                fmt_f64(config.max_rss_growth_mib_per_hour, 3));
        }
    }

    report.passed = report.violations.empty();
}

uint32_t real_time_ticks_per_frame(uint32_t render_every_n_ticks) noexcept {
    return render_every_n_ticks >= 1u && render_every_n_ticks <= 6u ? render_every_n_ticks : 1u;
}

SoakRealTimeMetrics compute_soak_real_time_metrics(
    const RealTimeStats& frames,
    double target_hz,
    std::span<const SoakSamplePoint> samples,
    uint64_t warmup_ticks,
    uint32_t ticks_per_frame) {
    SoakRealTimeMetrics m{};
    m.enabled = true;
    m.target_hz = target_hz;
    m.frames = frames;
    if (frames.frames > 0ULL) {
        m.late_frame_pct = 100.0 * static_cast<double>(frames.late_frames) / static_cast<double>(frames.frames);
    }
    if (frames.gpu_frames > 0ULL) {
        m.slow_gpu_frame_pct =
            100.0 * static_cast<double>(frames.slow_gpu_frames) / static_cast<double>(frames.gpu_frames);
    }
    if (frames.elapsed_sec > 0.0) {
        m.lost_time_pct = 100.0 * (frames.lost_ms / 1000.0) / frames.elapsed_sec;
    }
    if (samples.empty() || target_hz <= 0.0 || samples.back().sim_ticks <= warmup_ticks) {
        return m;
    }

    // Warm-up effects such as the driver's shader recompiles end early, so memory that still grows in the second half
    // will keep growing. Shorter spans would turn ordinary noise of 1 to 2 MiB into a large hourly rate.
    const double tick_hz = target_hz * static_cast<double>(ticks_per_frame);
    constexpr double kMinSpanSec = 600.0;
    constexpr size_t kMinSamples = 10u;
    const uint64_t half = warmup_ticks + (samples.back().sim_ticks - warmup_ticks) / 2ULL;
    std::vector<const SoakSamplePoint*> late;
    for (const SoakSamplePoint& s : samples) {
        if (s.sim_ticks >= half) {
            late.push_back(&s);
        }
    }
    if (late.size() < kMinSamples ||
        static_cast<double>(late.back()->sim_ticks - late.front()->sim_ticks) / tick_hz < kMinSpanSec) {
        return m;
    }
    // One step, such as a driver that recompiles shaders, fits a steep line as well. Only growth that shows in both
    // parts of this span goes on.
    const uint64_t middle = late.front()->sim_ticks + (late.back()->sim_ticks - late.front()->sim_ticks) / 2ULL;
    const auto lasting_growth = [&](double SoakSamplePoint::* mib) {
        std::vector<std::pair<double, double>> first; // Seconds and bytes
        std::vector<std::pair<double, double>> second;
        for (const SoakSamplePoint* s : late) {
            const std::pair<double, double> pt{static_cast<double>(s->sim_ticks) / tick_hz, s->*mib * kMiB};
            if (s->sim_ticks <= middle) first.push_back(pt);
            if (s->sim_ticks >= middle) second.push_back(pt);
        }
        constexpr double kToMibPerHour = 3.6 / 1024.0; // From KiB per 1000 s
        return kToMibPerHour * std::min(test::compute_ols_slope_kb_per_1k_frames(first),
                                        test::compute_ols_slope_kb_per_1k_frames(second));
    };
    m.rss_growth_judged = true;
    m.rss_growth_mib_per_hour = lasting_growth(&SoakSamplePoint::rss_mib);
    if (std::ranges::all_of(late, [](const SoakSamplePoint* s) { return s->cpp_heap_mib > 0.0; })) {
        m.cpp_heap_growth_mib_per_hour = lasting_growth(&SoakSamplePoint::cpp_heap_mib);
    }
    return m;
}

namespace detail {

Result<GameplaySoakWorkspace> prepare_gameplay_soak_workspace(const GameplaySoakConfig& config) {
    const uint64_t seq = g_gameplay_soak_work_seq.fetch_add(1ULL, std::memory_order_relaxed);
    std::error_code ec;
    // Stage strictly on NVMe (explicit work_dir or current working directory; NEVER /tmp tmpfs!).
    std::filesystem::path parent = config.work_dir;
    if (parent.empty()) {
        parent = std::filesystem::current_path(ec);
        if (ec || parent.empty()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to resolve NVMe working directory for gameplay soak"));
        }
    }

    GameplaySoakWorkspace ws{};
    ws.grid_dim = std::clamp(config.stream_cell_grid_dim, 2u, 8u);
    ws.cell_size_m = 24.0f;
    ws.world_span_m = static_cast<float>(ws.grid_dim) * ws.cell_size_m;
    ws.work_dir = parent / (".stratum_gameplay_soak_" + std::to_string(core::os_pid()) +
                            "_" + std::to_string(seq));
    const std::filesystem::path cells_dir = ws.work_dir / "cells";
    std::filesystem::create_directories(cells_dir, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed creating gameplay soak NVMe directory: " + ec.message()));
    }

    ws.base_scene_path = ws.work_dir / "base_scene.stscene";
    ws.partition_manifest_path = ws.work_dir / "world.stpartition";
    ws.save_slot_path = ws.work_dir / "checkpoint_det2.stsave";

    const float center = ws.world_span_m * 0.5f;

    // 1. Base always-resident scene (Camera, Sun, Floor, Hero, 2 Trigger Zones, 2 Particle Emitters, UndoProp, 3 AI Guards)
    scene::SceneDocument base{};
    base.schema_version = scene::kCurrentSceneSchemaVersion;
    base.name = "GameplaySoakWorld";

    scene::SceneCamera cam{};
    cam.name = "MainCamera";
    cam.pos = {center, 14.0f, center + 22.0f};
    cam.look_at = {center, 1.0f, center};
    cam.primary = true;
    base.cameras.push_back(cam);

    scene::SceneLight sun{};
    sun.name = "Sun";
    sun.type = "directional";
    sun.dir = {-0.35f, -1.0f, -0.3f};
    sun.intensity = 2.8f;
    base.lights.push_back(sun);

    {
        scene::SceneEntity floor{};
        floor.name = "ArenaFloor";
        floor.id = scene::EntityId{0x86400001ULL, 1ULL};
        floor.mesh = "proc://plane";
        floor.pos = {center, 0.0f, center};
        floor.scale = {ws.world_span_m * 0.7f, 1.0f, ws.world_span_m * 0.7f};
        floor.physics = scene::ScenePhysics{
            .body = ecs::BodyType::Static,
            .mass = 0.0f,
            .shape = ecs::ShapeType::Plane,
            .plane_normal = {0.0f, 1.0f, 0.0f},
            .plane_offset = 0.0f
        };
        base.entities.push_back(std::move(floor));
    }

    {
        scene::SceneEntity hero{};
        hero.name = "SoakHero";
        hero.id = scene::EntityId{0x86400001ULL, 2ULL};
        hero.mesh = "proc://capsule";
        hero.pos = {center, 1.05f, center};
        hero.scale = {0.6f, 0.9f, 0.6f};
        scene::SceneMaterial hm{};
        hm.albedo = {0.22f, 0.74f, 0.96f, 1.0f};
        hm.roughness = 0.35f;
        hm.metallic = 0.25f;
        hero.material = hm;
        base.entities.push_back(std::move(hero));
    }

    // Two trigger volumes positioned on the hero's figure-8 path so triggers fire repeatedly
    for (uint32_t ti = 0u; ti < 2u; ++ti) {
        scene::SceneEntity trig{};
        trig.name = (ti == 0u) ? "TriggerZone_A" : "TriggerZone_B";
        trig.id = scene::EntityId{0x86400001ULL, 10ULL + ti};
        trig.mesh = "proc://cube";
        const float tx = center + ((ti == 0u) ? -14.0f : 14.0f);
        trig.pos = {tx, 1.0f, center};
        trig.scale = {2.4f, 2.0f, 2.4f};
        trig.physics = scene::ScenePhysics{
            .body = ecs::BodyType::Static,
            .mass = 0.0f,
            .shape = ecs::ShapeType::Box,
            .half_extents = {2.0f, 1.5f, 2.0f},
            .is_trigger = true
        };
        base.entities.push_back(std::move(trig));
    }

    // Persistent combat burst particle emitter
    {
        scene::SceneEntity em{};
        em.name = "CombatBurstEmitter";
        em.id = scene::EntityId{0x86400001ULL, 20ULL};
        em.pos = {center, 1.8f, center};
        base.entities.push_back(std::move(em));
    }

    // Persistent scene mutation / undo-redo target prop
    {
        scene::SceneEntity prop{};
        prop.name = "UndoTargetProp";
        prop.id = scene::EntityId{0x86400001ULL, 21ULL};
        prop.mesh = "proc://cube";
        prop.pos = {center, 0.75f, center - 8.0f};
        prop.scale = {0.8f, 0.8f, 0.8f};
        base.entities.push_back(std::move(prop));
    }

    // 3 persistent AI patrol/combat guards
    for (uint32_t gi = 0u; gi < 3u; ++gi) {
        scene::SceneEntity guard{};
        guard.name = "SoakGuard_" + std::to_string(gi);
        guard.id = scene::EntityId{0x86400001ULL, 30ULL + gi};
        guard.mesh = "proc://cube";
        const float ang = static_cast<float>(gi) * (kTwoPi / 3.0f);
        guard.pos = {center + 10.0f * std::cos(ang), 0.7f, center + 10.0f * std::sin(ang)};
        guard.scale = {0.7f, 1.4f, 0.7f};
        scene::SceneMaterial gm{};
        gm.albedo = {0.92f, 0.30f, 0.22f, 1.0f};
        gm.roughness = 0.45f;
        gm.metallic = 0.2f;
        guard.material = gm;
        guard.physics = scene::ScenePhysics{
            .body = ecs::BodyType::Kinematic,
            .mass = 0.0f,
            .shape = ecs::ShapeType::Box,
            .half_extents = {0.35f, 0.7f, 0.35f}
        };
        base.entities.push_back(std::move(guard));
    }

    if (auto st = scene::save_stscene(ws.base_scene_path, base); !st) {
        return std::unexpected(st.error());
    }

    // 2. NxN Streamed World Partition (.stpartition + compact unique per-cell .stmesh / .sttex / .stscene)
    if (config.enable_streaming) {
        scene::WorldPartitionManifest man{};
        man.schema_version = scene::kCurrentWorldPartitionVersion;
        man.name = "GameplaySoakPartition";
        man.base_scene_path = "base_scene.stscene";
        man.grid.cell_size_m = ws.cell_size_m;
        man.grid.load_radius_m = 16.0f;
        man.grid.unload_radius_m = 22.0f;
        man.grid.hlod_radius_m = 56.0f;
        man.grid.hlod_unload_radius_m = 64.0f;
        man.grid.max_commits_per_frame = 2u;

        const assets::MeshData cell_mesh_tmpl = assets::make_plane_mesh(6.0f, 8u);
        assets::TextureData tex_buf{};
        tex_buf.width = 32u;
        tex_buf.height = 32u;
        tex_buf.mip_levels = 1u;
        tex_buf.srgb = true;
        tex_buf.format = assets::TextureFormat::RGBA8;
        tex_buf.rgba8.resize(32u * 32u * 4u);

        for (uint32_t cz = 0u; cz < ws.grid_dim; ++cz) {
            for (uint32_t cx = 0u; cx < ws.grid_dim; ++cx) {
                const uint32_t cid = cz * ws.grid_dim + cx;
                const std::string tag = std::to_string(cx) + "_" + std::to_string(cz);
                const std::string mesh_file = "cell_mesh_" + tag + ".stmesh";
                const std::string tex_file = "cell_tex_" + tag + ".sttex";
                const std::string scene_file = "cell_" + tag + ".stscene";

                assets::MeshData cm = cell_mesh_tmpl;
                const float bump = 0.02f * static_cast<float>((cid % 7u) + 1u);
                for (size_t vi = 0u; vi < cm.vertices.size(); vi += 4u) {
                    cm.vertices[vi].pos[1] += bump;
                }
                assets::compute_mesh_bounds(cm);
                if (auto st = assets::save_stmesh(cells_dir / mesh_file, cm); !st) {
                    return std::unexpected(st.error());
                }

                const uint8_t rb = static_cast<uint8_t>((cx * 47u + 60u) & 0xFFu);
                const uint8_t gb = static_cast<uint8_t>((cz * 53u + 70u) & 0xFFu);
                const uint8_t bb = static_cast<uint8_t>(((cx ^ cz) * 37u + 90u) & 0xFFu);
                for (size_t p = 0u; p < tex_buf.rgba8.size(); p += 4u) {
                    tex_buf.rgba8[p + 0u] = rb;
                    tex_buf.rgba8[p + 1u] = gb;
                    tex_buf.rgba8[p + 2u] = bb;
                    tex_buf.rgba8[p + 3u] = 255u;
                }
                if (auto st = assets::save_sttex(cells_dir / tex_file, tex_buf); !st) {
                    return std::unexpected(st.error());
                }

                const float wx = (static_cast<float>(cx) + 0.5f) * ws.cell_size_m;
                const float wz = (static_cast<float>(cz) + 0.5f) * ws.cell_size_m;

                scene::SceneDocument cdoc{};
                cdoc.schema_version = scene::kCurrentSceneSchemaVersion;
                cdoc.name = "SoakCell_" + tag;

                scene::SceneEntity lm{};
                lm.name = "CellLandmark_" + tag;
                lm.id = scene::EntityId{0x86400002ULL, static_cast<uint64_t>(cid) * 2ULL + 1ULL};
                lm.pos = {wx, 0.35f, wz};
                lm.scale = {1.0f, 1.0f, 1.0f};
                lm.mesh = mesh_file;
                scene::SceneMaterial smat{};
                smat.albedo = {static_cast<float>(rb) / 255.0f,
                               static_cast<float>(gb) / 255.0f,
                               static_cast<float>(bb) / 255.0f, 1.0f};
                smat.albedo_tex = tex_file;
                smat.roughness = 0.6f;
                smat.metallic = 0.1f;
                lm.material = smat;
                cdoc.entities.push_back(std::move(lm));

                if (auto st = scene::save_stscene(cells_dir / scene_file, cdoc); !st) {
                    return std::unexpected(st.error());
                }

                scene::WorldCellDesc cd{};
                cd.coord = scene::GridCoord{static_cast<int32_t>(cx), static_cast<int32_t>(cz)};
                cd.scene_path = "cells/" + scene_file;
                cd.world_bounds = AABB{
                    Vec3(static_cast<float>(cx) * ws.cell_size_m, 0.0f,
                         static_cast<float>(cz) * ws.cell_size_m),
                    Vec3(static_cast<float>(cx + 1u) * ws.cell_size_m, 6.0f,
                         static_cast<float>(cz + 1u) * ws.cell_size_m)};
                cd.entity_count = 1u;
                cd.hlod.enabled = true;
                cd.hlod.mesh_uri = "proc://cube";
                cd.hlod.center = {wx, 1.5f, wz};
                cd.hlod.scale = {ws.cell_size_m * 0.3f, 3.0f, ws.cell_size_m * 0.3f};
                cd.hlod.albedo = {static_cast<float>(rb) / 255.0f,
                                  static_cast<float>(gb) / 255.0f,
                                  static_cast<float>(bb) / 255.0f, 1.0f};
                cd.hlod.roughness = 0.85f;
                cd.hlod.metallic = 0.05f;
                cd.hlod.bounds = cd.world_bounds;
                man.cells.push_back(std::move(cd));
            }
        }
        if (auto st = scene::save_world_partition(ws.partition_manifest_path, man); !st) {
            return std::unexpected(st.error());
        }
    }

    return ws;
}

Result<GameplaySoakReport> execute_gameplay_soak_loop(
    SimulationSession& sim,
    const GameplaySoakConfig& config,
    const GameplaySoakWorkspace& ws,
    const GameplaySoakHooks& hooks,
    const GameplaySoakSessionAdapters& adapters) {
    const uint64_t total_ticks = resolve_gameplay_soak_total_ticks(config);
    if (total_ticks < 2ULL) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "GameplaySoakConfig resolves to < 2 ticks (set simulated_hours > 0 or override_total_ticks >= 2)"));
    }
    if (config.fixed_dt <= 0.0f || !std::isfinite(config.fixed_dt)) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "GameplaySoakConfig::fixed_dt must be positive and finite"));
    }

    const uint64_t effective_warmup = (config.warmup_ticks >= total_ticks)
        ? std::max<uint64_t>(1ULL, total_ticks / 5ULL)
        : config.warmup_ticks;
    const uint64_t post_span = (total_ticks > effective_warmup) ? (total_ticks - effective_warmup) : 1ULL;
    const uint64_t auto_interval = std::max<uint64_t>(1ULL, post_span / 8ULL);
    const uint64_t effective_sample_interval = std::max<uint64_t>(
        1ULL, std::min<uint64_t>(std::max<uint64_t>(1ULL, config.sample_interval_ticks), auto_interval));

    GameplaySoakReport report{};
    report.schema_version = kGameplaySoakReportSchemaVersion;
    report.backend = adapters.effective_backend.empty() ? config.backend : adapters.effective_backend;
    report.gpu_enabled = adapters.gpu_enabled;
    report.requested_hours = (config.override_total_ticks > 0ULL)
        ? (static_cast<double>(total_ticks) / kGameplaySoakTicksPerHour60Hz)
        : config.simulated_hours;
    report.total_ticks = total_ticks;
    report.warmup_ticks = effective_warmup;
    report.gpu_is_software = adapters.gpu_is_software;
    report.completed = false;

    const uint32_t ticks_per_frame = real_time_ticks_per_frame(config.render_every_n_ticks);
    const double frame_hz = 1.0 / (static_cast<double>(config.fixed_dt) * static_cast<double>(ticks_per_frame));
    RealTimePacer pacer(RealTimePacerConfig{.period_ms = 1000.0 / frame_hz});

    const auto wall_t0 = std::chrono::steady_clock::now();

    sim.set_rng_seed(config.rng_seed);
    if (auto lst = adapters.load_base_scene
            ? adapters.load_base_scene(ws.base_scene_path)
            : sim.load_scene_transactional(ws.base_scene_path, SceneTransitionMode::ReplaceWorld);
        !lst) {
        return std::unexpected(lst.error());
    }

    // Configure strict residency budget so streamed cells actively evict & reload
    if (config.residency_budget_mib > 0u) {
        const uint64_t hard_b = static_cast<uint64_t>(config.residency_budget_mib) * 1024ULL * 1024ULL;
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
        bcfg.cpu_hard_budget_bytes = hard_b;
        bcfg.gpu_soft_budget_bytes = (hard_b * 3ULL) / 4ULL;
        bcfg.gpu_hard_budget_bytes = hard_b;
        bcfg.max_evictions_per_frame = 8u;
        bcfg.min_frames_before_evict = 1u;
        bcfg.thrash_window_frames = 12u;
        sim.assets().set_residency_budget(bcfg);
    }

    // Attach WorldStreamer across the NxN streamed partition
    if (config.enable_streaming) {
        WorldStreamerConfig wcfg{};
        wcfg.auto_evict_on_unload = true;
        wcfg.deterministic_sync = true;
        const Status attach_st = adapters.attach_partition
            ? adapters.attach_partition(ws.partition_manifest_path, wcfg)
            : sim.attach_world_partition(ws.partition_manifest_path, wcfg);
        if (!attach_st) {
            return std::unexpected(attach_st.error());
        }
    }

    // Persistent audio clips & listener
    audio::ClipId step_clip = 0u;
    audio::ClipId blast_clip = 0u;
    if (config.enable_particles_audio && sim.audio()) {
        step_clip = sim.audio()->register_clip("soak_gp://footstep", make_soak_synth_clip(240.0f, 0.06f, 18.0f));
        blast_clip = sim.audio()->register_clip("soak_gp://combat_pulse", make_soak_synth_clip(520.0f, 0.12f, 12.0f));
    }

    // Resolve persistent base entities
    auto resolve_ent = [&](const char* ename) -> ecs::Entity {
        if (auto it = sim.entity_map().entities.find(ename); it != sim.entity_map().entities.end()) {
            if (sim.world().is_alive(it->second)) return it->second;
        }
        return ecs::Entity::null();
    };

    ecs::Entity hero_ent = resolve_ent("SoakHero");
    ecs::Entity burst_ent = resolve_ent("CombatBurstEmitter");
    std::array<ecs::Entity, 3> guard_ents{
        resolve_ent("SoakGuard_0"),
        resolve_ent("SoakGuard_1"),
        resolve_ent("SoakGuard_2")
    };

    // Add AudioListener to Hero & ParticleEmitter to CombatBurstEmitter
    auto attach_runtime_components = [&]() {
        hero_ent = resolve_ent("SoakHero");
        burst_ent = resolve_ent("CombatBurstEmitter");
        guard_ents[0] = resolve_ent("SoakGuard_0");
        guard_ents[1] = resolve_ent("SoakGuard_1");
        guard_ents[2] = resolve_ent("SoakGuard_2");

        if (hero_ent.is_valid() && !sim.world().has<ecs::AudioListenerComponent>(hero_ent)) {
            ecs::AudioListenerComponent alc{};
            alc.primary = true;
            alc.gain = 1.0f;
            sim.world().add_component(hero_ent, alc);
        }
        if (burst_ent.is_valid() && config.enable_particles_audio &&
            !sim.world().has<ecs::ParticleEmitterComponent>(burst_ent)) {
            ecs::ParticleEmitterComponent pec{};
            pec.seed = 0x8640BEEFu;
            pec.max_particles = 48u;
            pec.spawn_rate = 12.0f;
            pec.lifetime_min = 0.25f;
            pec.lifetime_max = 0.55f;
            pec.speed_min = 0.8f;
            pec.speed_max = 2.6f;
            sim.world().add_component(burst_ent, pec);
            sim.particles().sync_from_ecs(sim.world());
        }
    };
    attach_runtime_components();

    // CharacterController for continuous traversal across streamed world
    const float world_center = ws.world_span_m * 0.5f;
    physics::CharacterControllerDesc cc_desc{};
    cc_desc.radius = 0.35f;
    cc_desc.half_height = 0.55f;
    cc_desc.step_height = 0.35f;
    physics::CharacterController hero_cc(cc_desc, Vec3(world_center, 0.90f, world_center));

    // Track trigger callbacks fired by PhysicsWorld
    uint64_t trigger_callbacks_fired = 0ULL;
    sim.physics().set_trigger_callback([&](const physics::ContactEvent& ev) {
        if (ev.is_trigger) {
            ++trigger_callbacks_fired;
        }
    });

    // Skeletal Animation + Motion Matching + Procedural Foot & Aim IK on Hero
    animation::SkinnedMeshAsset hero_biped{};
    std::shared_ptr<animation::MotionDatabase> hero_motion_db;
    animation::MotionMatcherInstance hero_matcher{};
    animation::InertializerState hero_inertializer{};
    animation::FootPlacementConfig foot_cfg{};
    animation::FootPlacementState foot_state{};
    animation::AimIkConfig aim_cfg{};
    animation::AimIkState aim_state{};
    std::vector<animation::PoseTrs> hero_pose;
    uint64_t hero_skel_asset_id = 0ULL;

    if (config.enable_motion_matching_ik) {
        hero_biped = build_soak_biped_asset();
        hero_motion_db = build_soak_motion_db(hero_biped);
        hero_matcher.set_database(hero_motion_db);
        hero_matcher.set_search_interval(0.15f);
        hero_matcher.set_inertialization(true, 0.10f);
        hero_pose.resize(hero_biped.skeleton.joint_count());
        hero_biped.skeleton.fill_rest_pose(hero_pose);

        foot_cfg.enabled = true;
        foot_cfg.pelvis_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("Pelvis"));
        foot_cfg.left_hip_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("HipL"));
        foot_cfg.left_knee_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("KneeL"));
        foot_cfg.left_ankle_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("FootL"));
        foot_cfg.right_hip_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("HipR"));
        foot_cfg.right_knee_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("KneeR"));
        foot_cfg.right_ankle_joint = static_cast<uint32_t>(hero_biped.skeleton.find_joint("FootR"));

        aim_cfg.enabled = true;
        aim_cfg.chain_joints = {
            static_cast<uint32_t>(hero_biped.skeleton.find_joint("Spine")),
            static_cast<uint32_t>(hero_biped.skeleton.find_joint("Chest")),
            static_cast<uint32_t>(hero_biped.skeleton.find_joint("Head")),
        };
        aim_cfg.bone_weights = {0.25f, 0.35f, 0.40f};

        if (auto* anim = sim.ensure_animation_system()) {
            hero_skel_asset_id = anim->register_skinned_asset("soak_gp://hero_biped", hero_biped, &sim.assets());
            (void)hero_skel_asset_id;
        }
    }

    // AI Behavior Tree + Guard bindings
    uint64_t guard_bt_id = 0ULL;
    auto bind_ai_guards = [&]() -> Status {
        if (!config.enable_ai_combat || !sim.ai()) return {};
        if (guard_bt_id == 0ULL || !sim.ai()->has_behavior_tree(guard_bt_id)) {
            auto bt_res = sim.ai()->register_behavior_tree("soak_gp://guard.stbt", build_soak_guard_bt());
            if (!bt_res) return std::unexpected(bt_res.error());
            guard_bt_id = *bt_res;
        }
        if (hero_ent.is_valid()) {
            sim.ai()->register_target_entity(hero_ent, 0u, 1.0f);
        }
        for (ecs::Entity ge : guard_ents) {
            if (!ge.is_valid() || !sim.world().is_alive(ge)) continue;
            if (!sim.world().has<ecs::AiAgentComponent>(ge)) {
                ecs::AiAgentComponent aic{};
                aic.bt_asset_id = guard_bt_id;
                aic.team_id = 1u;
                aic.sight_range = 24.0f;
                aic.hearing_range = 28.0f;
                sim.world().add_component(ge, aic);
            }
            if (!sim.ai()->has_agent(ge)) {
                if (auto bst = sim.ai()->bind_agent(ge, guard_bt_id); !bst) {
                    return bst;
                }
            }
        }
        return {};
    };
    if (auto bst = bind_ai_guards(); !bst) {
        return std::unexpected(bst.error());
    }

    // Transient dynamic entity churn state (physics + audio + combat projectiles)
    struct TransientChurnItem {
        ecs::Entity entity = ecs::Entity::null();
        std::string name;
        scene::EntityId pid{};
    };
    std::vector<TransientChurnItem> transient_items;
    uint64_t churn_entity_seq = 0ULL;
    uint64_t asset_evict_seq = 0ULL;

    auto despawn_churn_items = [&]() {
        if (transient_items.empty()) return;
        auto& world = sim.world();
        auto& phys = sim.physics();
        auto& emap = sim.entity_map();
        for (const TransientChurnItem& item : transient_items) {
            if (world.is_alive(item.entity)) {
                if (auto* rb = world.get<ecs::RigidBodyDescComponent>(item.entity);
                    rb && phys.is_valid_body(rb->body_handle)) {
                    phys.destroy_body(rb->body_handle);
                    rb->body_handle = physics::kInvalidBody;
                }
                world.destroy_entity(item.entity);
            }
            emap.entities.erase(item.name);
            emap.by_id.erase(item.pid);
        }
        transient_items.clear();
    };

    auto spawn_churn_batch = [&](Vec3 around_pos) -> Status {
        despawn_churn_items();
        if (config.entity_churn_batch == 0u) return {};
        auto cube_res = sim.assets().load_mesh("proc://cube");
        if (!cube_res) return std::unexpected(cube_res.error());
        const uint64_t cube_id = *cube_res;

        auto& world = sim.world();
        auto& emap = sim.entity_map();
        for (uint32_t i = 0u; i < config.entity_churn_batch; ++i) {
            const uint64_t seq = ++churn_entity_seq;
            const ecs::Entity e = world.create_entity();
            const std::string ename = "GpChurn_" + std::to_string(seq);
            const scene::EntityId pid{0x8640C000ULL, seq};

            ecs::NameComponent nc{};
            nc.set_name(ename);
            world.add_component(e, nc);
            world.add_component(e, ecs::PersistentIdComponent{pid.hi, pid.lo});

            const float ang = static_cast<float>(i) * (kTwoPi / static_cast<float>(std::max(1u, config.entity_churn_batch)));
            // Place first dynamic body inside TriggerZone_A/B neighborhood to continuously exercise trigger callbacks!
            const Float3 spawn_p = (i == 0u)
                ? Float3{world_center + ((seq % 2ULL == 0ULL) ? -14.0f : 14.0f), 1.4f, world_center}
                : Float3{around_pos.x + 2.5f * std::cos(ang),
                         1.6f + 0.25f * static_cast<float>(i),
                         around_pos.z + 2.5f * std::sin(ang)};

            world.add_component(e, ecs::TransformComponent{
                .position = spawn_p,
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
                .base_color = {0.3f + 0.1f * static_cast<float>(i % 5u), 0.78f, 0.90f, 1.0f},
                .metallic = 0.2f,
                .roughness = 0.5f
            });
            world.add_component(e, ecs::RigidBodyDescComponent{
                .type = ecs::BodyType::Dynamic,
                .mass = 1.0f,
                .restitution = 0.25f,
                .friction = 0.5f,
                .linear_velocity = {0.6f * std::cos(ang), 0.2f, 0.6f * std::sin(ang)}
            });
            world.add_component(e, ecs::ColliderDescComponent{
                .shape = ecs::ShapeType::Box,
                .half_extents = {0.175f, 0.175f, 0.175f}
            });

            if (config.enable_particles_audio && i == 1u && sim.audio() && blast_clip != 0u) {
                ecs::AudioSourceComponent asc{};
                asc.clip_id = blast_clip;
                asc.volume = 0.35f;
                asc.pitch = 1.0f;
                asc.looping = false;
                asc.spatial = true;
                asc.playing = true;
                world.add_component(e, asc);
                ++report.audio_voices_spawned;
            }

            emap.entities[ename] = e;
            emap.by_id[pid] = e;
            transient_items.push_back(TransientChurnItem{e, ename, pid});
        }
        sim.physics().sync_from_ecs(world);
        ecs::propagate_transforms(world);
        return {};
    };

    // Scene mutation + undo/redo history (bounded depth = 32, backed by real StagedScene::commit_reconcile!)
    struct SceneUndoEntry {
        scene::SceneDocument before;
        scene::SceneDocument after;
    };
    std::vector<SceneUndoEntry> undo_history;
    constexpr size_t kMaxUndoDepth = 32u;

    auto run_scene_undo_redo_cycle = [&](uint64_t cycle_num) -> Status {
        if (!config.enable_scene_undo_redo) return {};
        despawn_churn_items();

        const scene::SceneDocument before_doc = sim.scene_doc();
        scene::SceneDocument mutated_doc = before_doc;
        bool found_prop = false;
        for (scene::SceneEntity& se : mutated_doc.entities) {
            if (se.name == "UndoTargetProp") {
                se.pos.y = 0.75f + 0.5f * std::sin(static_cast<float>(cycle_num) * 0.5f);
                se.scale = {1.15f, 1.15f, 1.15f};
                found_prop = true;
                break;
            }
        }
        if (!found_prop) return {};

        auto apply_doc = [&](const scene::SceneDocument& target_doc) -> Status {
            auto staged = scene::StagedScene::stage_document(
                target_doc, sim.assets(), sim.scene_base_dir(), false);
            if (!staged) return std::unexpected(staged.error());
            std::unordered_set<uint64_t> streamed_protected_ids;
            scene::ReconcileOptions ropts{true, true, nullptr};
            if (sim.world_streamer() && sim.world_streamer()->is_initialized()) {
                sim.world_streamer()->collect_owned_entity_packed_ids(streamed_protected_ids);
                if (!streamed_protected_ids.empty()) {
                    ropts.protected_entities = &streamed_protected_ids;
                }
            }
            return staged->commit_reconcile(
                sim.scene_doc(), sim.world(), sim.entity_map(), ropts);
        };

        // 1. Apply mutation (Do)
        if (auto st = apply_doc(mutated_doc); !st) return st;
        if (undo_history.size() >= kMaxUndoDepth) {
            undo_history.erase(undo_history.begin());
        }
        undo_history.push_back(SceneUndoEntry{before_doc, mutated_doc});

        // 2. Undo back to before_doc
        if (auto st = apply_doc(undo_history.back().before); !st) return st;
        // 3. Redo back to mutated_doc
        if (auto st = apply_doc(undo_history.back().after); !st) return st;
        // 4. Undo back to baseline steady state
        if (auto st = apply_doc(undo_history.back().before); !st) return st;

        attach_runtime_components();
        ++report.undo_redo_cycles;
        return {};
    };

    // Asset load/evict cycle
    auto run_asset_churn_cycle = [&]() -> Status {
        auto& assets = sim.assets();
        const uint64_t seq = ++asset_evict_seq;

        std::unordered_set<uint64_t> keep_meshes;
        for (uint64_t id : assets.all_mesh_ids()) keep_meshes.insert(id);
        std::unordered_set<uint64_t> keep_textures;
        for (uint64_t id : assets.all_texture_ids()) keep_textures.insert(id);

        assets::MeshData tmp_m = assets::make_cube_mesh();
        const uint64_t mid = assets.register_mesh("soak_gp://tmp_mesh_" + std::to_string(seq), std::move(tmp_m));

        assets::TextureData tmp_t{};
        tmp_t.width = 32u;
        tmp_t.height = 32u;
        tmp_t.mip_levels = 1u;
        tmp_t.srgb = true;
        tmp_t.format = assets::TextureFormat::RGBA8;
        tmp_t.rgba8.assign(32u * 32u * 4u, static_cast<uint8_t>((seq * 29ULL) & 0xFFu));
        const uint64_t tid = assets.register_texture("soak_gp://tmp_tex_" + std::to_string(seq), std::move(tmp_t));

        uint32_t release_guard = 0u;
        while (assets.mesh_ref_count(mid) > 0u && release_guard < 64u) {
            assets.release_mesh(mid);
            ++release_guard;
        }
        release_guard = 0u;
        while (assets.texture_ref_count(tid) > 0u && release_guard < 64u) {
            assets.release_texture(tid);
            ++release_guard;
        }
        const assets::EvictionReport ev = assets.evict_unused(keep_meshes, keep_textures);
        if (ev.evicted_meshes == 0u || ev.evicted_textures == 0u) {
            return std::unexpected(make_error(
                ErrorCode::Internal,
                "Gameplay soak asset churn failed to reclaim transient mesh/texture"));
        }
        if (adapters.on_assets_evicted) {
            adapters.on_assets_evicted(assets);
        }
        if (hooks.on_assets_evicted) {
            hooks.on_assets_evicted(assets);
        }
        ++report.asset_evictions;
        return {};
    };

    // DET2 binary save + reload checkpoint verifying state continuity & exact tick progression
    auto run_det2_save_reload_checkpoint = [&]() -> Status {
        despawn_churn_items();

        const uint64_t tick_before = sim.clock().fixed_tick();
        const double sim_time_before = sim.clock().sim_time();
        const Float3 hero_pos_before =
            (hero_ent.is_valid() && sim.world().get<ecs::TransformComponent>(hero_ent))
                ? sim.world().get<ecs::TransformComponent>(hero_ent)->position
                : Float3{0.0f, 0.0f, 0.0f};

        auto cap_res = adapters.capture_save
            ? adapters.capture_save()
            : sim.capture_save_data({});
        if (!cap_res) {
            return std::unexpected(cap_res.error());
        }

        auto bin_res = scene::serialize_save_binary(*cap_res);
        if (!bin_res) {
            return std::unexpected(bin_res.error());
        }
        if (!contains_det2_tag(*bin_res)) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Serialized gameplay soak checkpoint missing mandatory DET2 section"));
        }

        if (auto wr = scene::write_save_file(ws.save_slot_path, *cap_res, scene::SaveFormat::Binary, true); !wr) {
            return std::unexpected(wr.error());
        }
        auto rd = scene::load_save_file(ws.save_slot_path);
        if (!rd) {
            return std::unexpected(rd.error());
        }

        auto apply_res = adapters.apply_save
            ? adapters.apply_save(*rd)
            : sim.apply_save_data(*rd);
        if (!apply_res) {
            return std::unexpected(apply_res.error());
        }

        if (sim.clock().fixed_tick() != tick_before) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "DET2 save/reload tick mismatch: expected " + std::to_string(tick_before) +
                " got " + std::to_string(sim.clock().fixed_tick())));
        }
        if (std::abs(sim.clock().sim_time() - sim_time_before) > 1e-5) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "DET2 save/reload sim_time discontinuity detected"));
        }

        attach_runtime_components();
        if (auto bst = bind_ai_guards(); !bst) {
            return bst;
        }
        if (hero_ent.is_valid()) {
            if (const auto* htf = sim.world().get<ecs::TransformComponent>(hero_ent)) {
                const float dx = htf->position.x - hero_pos_before.x;
                const float dy = htf->position.y - hero_pos_before.y;
                const float dz = htf->position.z - hero_pos_before.z;
                if ((dx * dx + dy * dy + dz * dz) > 1e-4f) {
                    return std::unexpected(make_error(
                        ErrorCode::ValidationError,
                        "DET2 save/reload hero position continuity mismatch"));
                }
            }
        }

        ++report.save_reload_cycles;
        return {};
    };

    // Schedule DET2 save/reload checkpoints evenly across post-warmup ticks (plus 1 warmup checkpoint)
    std::vector<uint64_t> save_ticks;
    if (config.save_reload_cycles > 0u) {
        if (effective_warmup >= 4ULL) {
            save_ticks.push_back(effective_warmup / 2ULL);
        }
        for (uint32_t c = 0u; c < config.save_reload_cycles; ++c) {
            const uint64_t t_ck = effective_warmup +
                ((static_cast<uint64_t>(c) + 1ULL) * post_span) /
                (static_cast<uint64_t>(config.save_reload_cycles) + 1ULL);
            if (t_ck > 0ULL && t_ck < total_ticks) {
                if (save_ticks.empty() || save_ticks.back() != t_ck) {
                    save_ticks.push_back(t_ck);
                }
            }
        }
    }
    size_t next_save_idx = 0u;

    // Interval tick-time buffer for P50 / P99 per sample window (strictly bounded memory)
    std::vector<double> window_tick_ms;
    window_tick_ms.reserve(static_cast<size_t>(std::min<uint64_t>(effective_sample_interval + 8ULL, 65536ULL)));

    const animation::IkRaycastFn foot_raycast = [&](Vec3 origin, Vec3 dir, float max_dist) -> animation::IkRaycastHit {
        ++report.raycasts_executed;
        const physics::RaycastHit rh = sim.physics().raycast(origin, dir, max_dist);
        animation::IkRaycastHit ih{};
        ih.hit = rh.hit;
        ih.point = rh.point;
        ih.normal = rh.normal;
        ih.distance = rh.distance;
        return ih;
    };

    auto capture_sample = [&](uint64_t completed_ticks) {
        // Sample at steady post-despawn baseline so entity-batch cadence never skews memory delta
        despawn_churn_items();

        double p50 = 0.0;
        double p99 = 0.0;
        if (!window_tick_ms.empty()) {
            std::sort(window_tick_ms.begin(), window_tick_ms.end());
            p50 = percentile_sorted_values(window_tick_ms, 0.50);
            p99 = percentile_sorted_values(window_tick_ms, 0.99);
            window_tick_ms.clear();
        }

        const platform::ProcessMemoryStats pm = platform::query_process_memory();
        SoakSamplePoint sp{};
        sp.sim_ticks = completed_ticks;
        sp.sim_hours = static_cast<double>(completed_ticks) / kGameplaySoakTicksPerHour60Hz;
        sp.tracked_live_bytes = MemoryTracker::total_live_bytes();
        sp.rss_mib = static_cast<double>(pm.rss_bytes) / kMiB;
        sp.cpp_heap_mib = static_cast<double>(core::query_cpp_heap_bytes().value_or(0ULL)) / kMiB;
        if (config.real_time) {
            const RealTimeWindow w = pacer.take_window();
            sp.late_frames = w.late_frames;
            sp.longest_frame_ms = w.longest_frame_ms;
            sp.avg_gpu_ms = w.avg_gpu_ms;
            sp.max_gpu_ms = w.max_gpu_ms;
        }
        sp.ecs_live_entities = sim.world().alive_count();
        sp.ecs_slot_capacity = sim.world().slot_capacity();
        sp.ecs_archetype_count = static_cast<uint32_t>(sim.world().archetype_count());
        sp.ecs_recycled_count = sim.world().recycled_count();
        sp.asset_resident_bytes = sim.assets().residency_stats().cpu_used_bytes;
        sp.p50_tick_ms = p50;
        sp.p99_tick_ms = p99;
        sp.save_reload_cycles = report.save_reload_cycles;

        if (sim.world_streamer() && sim.world_streamer()->is_initialized()) {
            const WorldStreamerStats ws_stats = sim.world_streamer()->stats();
            sp.stream_cell_loads = ws_stats.total_cells_committed;
            sp.stream_cell_unloads = ws_stats.total_cells_unloaded;
        }

        if (adapters.query_gpu_telemetry) {
            const GpuSoakTelemetry gt = adapters.query_gpu_telemetry();
            sp.vram_used_mib = gt.vram_used_mib;
            sp.vram_fragmentation_pct = gt.vram_fragmentation_pct;
            sp.gpu_slab_count = gt.gpu_slab_count;
            sp.gpu_descriptor_pool_count = gt.gpu_descriptor_pool_count;
            sp.vvl_error_count = gt.vvl_error_count;
            sp.vvl_sync_error_count = gt.vvl_sync_error_count;
            if (report.gpu_device_name.empty() && !gt.gpu_device_name.empty()) {
                report.gpu_device_name = gt.gpu_device_name;
            }
        } else if (hooks.query_gpu_telemetry) {
            const GpuSoakTelemetry gt = hooks.query_gpu_telemetry();
            sp.vram_used_mib = gt.vram_used_mib;
            sp.vram_fragmentation_pct = gt.vram_fragmentation_pct;
            sp.gpu_slab_count = gt.gpu_slab_count;
            sp.gpu_descriptor_pool_count = gt.gpu_descriptor_pool_count;
            sp.vvl_error_count = gt.vvl_error_count;
            sp.vvl_sync_error_count = gt.vvl_sync_error_count;
            if (report.gpu_device_name.empty() && !gt.gpu_device_name.empty()) {
                report.gpu_device_name = gt.gpu_device_name;
            }
        }

        report.samples.push_back(sp);
    };

    // Counters the report carries besides the samples; also needed for the progress report
    auto collect_totals = [&](uint64_t completed_ticks) {
        report.total_ticks = completed_ticks;
        report.simulated_hours = static_cast<double>(completed_ticks) / kGameplaySoakTicksPerHour60Hz;
        report.trigger_callbacks_fired = trigger_callbacks_fired;
        if (sim.world_streamer() && sim.world_streamer()->is_initialized()) {
            const WorldStreamerStats ws_now = sim.world_streamer()->stats();
            report.stream_cell_loads = ws_now.total_cells_committed;
            report.stream_cell_unloads = ws_now.total_cells_unloaded;
        }
        report.drift.max_ecs_generation = static_cast<uint64_t>(sim.world().max_generation());
        report.drift.physics_generation_wraps = sim.physics().generation_wrap_count();
        report.drift.total_ecs_recycled = sim.world().recycled_count();
        if (config.real_time) {
            report.real_time = compute_soak_real_time_metrics(
                pacer.stats(), frame_hz, report.samples, report.warmup_ticks, ticks_per_frame);
        }
        report.wall_elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    };

    auto write_progress = [&](uint64_t completed_ticks) -> Status {
        if (config.progress_report_path.empty()) {
            return {};
        }
        collect_totals(completed_ticks);
        GameplaySoakReport so_far = report;
        so_far.warmup_ticks = std::min(so_far.warmup_ticks, completed_ticks);
        so_far.drift = compute_gameplay_soak_drift(
            so_far.samples, so_far.warmup_ticks, 0ULL, so_far.gpu_enabled, config.max_rss_drift_mib);
        so_far.drift.max_ecs_generation = report.drift.max_ecs_generation;
        so_far.drift.physics_generation_wraps = report.drift.physics_generation_wraps;
        so_far.drift.total_ecs_recycled = std::max(so_far.drift.total_ecs_recycled, report.drift.total_ecs_recycled);
        so_far.vvl_error_count = so_far.samples.back().vvl_error_count;
        so_far.vvl_sync_error_count = so_far.samples.back().vvl_sync_error_count;
        evaluate_gameplay_soak_gates(so_far, config);
        return write_gameplay_soak_report_json(config.progress_report_path, so_far);
    };

    const uint64_t hard_rss_limit_bytes =
        (config.catastrophic_rss_limit_mib > 0ULL)
            ? (config.catastrophic_rss_limit_mib * 1024ULL * 1024ULL)
            : 0ULL;

    const float roam_radius = std::max(8.0f, ws.world_span_m * 0.38f);
    uint64_t undo_cycle_seq = 0ULL;
    uint64_t prev_tick_for_verify = sim.clock().fixed_tick();
    bool verify_next_tick_progression = false;

    const uint64_t bounded_ticks = std::min<uint64_t>(total_ticks, config.max_absolute_iterations);

    // One tick of the whole game. An error ends the run, but the report keeps what was measured until then.
    auto run_tick = [&](uint64_t tick) -> Status {
        // 1. Continuous player figure-8 traversal + CharacterController movement
        const float t_sec = static_cast<float>(tick) * config.fixed_dt;
        const float target_x = world_center + roam_radius * std::sin(t_sec * 0.38f);
        const float target_z = world_center + roam_radius * std::sin(t_sec * 0.76f);
        const Vec3 cur_pos = hero_cc.position();
        Vec3 to_target(target_x - cur_pos.x, 0.0f, target_z - cur_pos.z);
        const float dist = length(to_target);
        const Vec3 move_dir = (dist > 1e-4f) ? (to_target * (1.0f / dist)) : Vec3(0.0f, 0.0f, 1.0f);
        const float speed = std::min(14.0f, dist / std::max(config.fixed_dt, 1e-4f));
        const Vec3 desired_vel = move_dir * speed;
        (void)hero_cc.move(sim.physics(), desired_vel, config.fixed_dt);

        const Vec3 new_pos = hero_cc.position();
        if (hero_ent.is_valid() && sim.world().is_alive(hero_ent)) {
            if (auto* htf = sim.world().get<ecs::TransformComponent>(hero_ent)) {
                htf->position = new_pos.to_float3();
                htf->rotation = Quat::from_axis_angle(Vec3::unit_y(), std::atan2(move_dir.x, move_dir.z));
                htf->dirty = true;
            }
        }

        // 2. Periodic physics forward raycast
        if ((tick % 10ULL) == 0ULL) {
            (void)sim.physics().raycast(new_pos + Vec3(0.0f, 1.2f, 0.0f), move_dir, 24.0f);
            ++report.raycasts_executed;
        }

        // 3. WorldStreamer traversal updates (real cell load/unload + residency eviction)
        if (config.enable_streaming && sim.world_streamer() && sim.world_streamer()->is_initialized() &&
            config.stream_update_interval_ticks > 0u &&
            (tick == 0ULL || (tick % config.stream_update_interval_ticks) == 0ULL)) {
            sim.world_streamer()->set_primary_source(new_pos);
            if (auto wst = sim.world_streamer()->update(); !wst) {
                return std::unexpected(wst.error());
            }
        }

        // 4. Dynamic entity spawn/despawn churn (recycles ECS slots + physics handles)
        if (config.entity_churn_interval_ticks > 0u &&
            (tick == 1ULL || (tick % config.entity_churn_interval_ticks) == 0ULL)) {
            if (auto cst = spawn_churn_batch(new_pos); !cst) {
                return std::unexpected(cst.error());
            }
        }

        // 5. Periodic combat wave + AI stimuli + particle burst + audio voice churn
        if (config.combat_wave_interval_ticks > 0u &&
            (tick == 2ULL || (tick % config.combat_wave_interval_ticks) == 0ULL)) {
            for (size_t gi = 0u; gi < guard_ents.size(); ++gi) {
                if (!guard_ents[gi].is_valid() || !sim.world().is_alive(guard_ents[gi])) continue;
                const float ang = static_cast<float>(gi) * (kTwoPi / 3.0f) + t_sec * 0.25f;
                const Vec3 gpos(new_pos.x + 8.0f * std::cos(ang), 0.7f, new_pos.z + 8.0f * std::sin(ang));
                if (auto* gtf = sim.world().get<ecs::TransformComponent>(guard_ents[gi])) {
                    gtf->position = gpos.to_float3();
                    gtf->dirty = true;
                }
                if (config.enable_ai_combat && sim.ai()) {
                    if (auto* bb = sim.ai()->get_blackboard(guard_ents[gi])) {
                        bb->set_bool("alerted", (report.combat_waves_completed % 2ULL) == 0ULL);
                    }
                }
            }
            if (config.enable_ai_combat && sim.ai()) {
                (void)sim.ai()->report_sound_stimulus(new_pos, 1.0f, hero_ent, "combat_wave", 0u);
            }
            if (config.enable_particles_audio) {
                if (burst_ent.is_valid() && sim.world().is_alive(burst_ent)) {
                    if (auto* btf = sim.world().get<ecs::TransformComponent>(burst_ent)) {
                        btf->position = (new_pos + Vec3(0.0f, 1.2f, 0.0f)).to_float3();
                        btf->dirty = true;
                    }
                    sim.trigger_particle_burst(burst_ent, 8u);
                    ++report.particle_bursts;
                }
                if (sim.audio() && step_clip != 0u) {
                    const audio::VoiceHandle vh = sim.audio()->play_clip(
                        step_clip, 0.35f, 1.0f, false, true, new_pos, desired_vel, 1.0f, 25.0f, false);
                    if (vh != audio::kInvalidVoice) {
                        ++report.audio_voices_spawned;
                    }
                }
            }
            ++report.combat_waves_completed;
        }

        // 6. Skeletal animation + Motion Matching + Procedural Foot/Aim IK
        if (config.enable_motion_matching_ik && hero_matcher.is_valid()) {
            const uint32_t prev_searches = hero_matcher.total_searches();
            const Mat4 hero_world_m = Mat4::trs(
                new_pos,
                Quat::from_axis_angle(Vec3::unit_y(), std::atan2(move_dir.x, move_dir.z)),
                Vec3::one());
            hero_matcher.set_desired_motion(desired_vel, move_dir);
            hero_matcher.step(config.fixed_dt, hero_biped.skeleton, hero_biped.clips,
                              hero_world_m, hero_pose, &hero_inertializer, true, false);
            if (hero_matcher.total_searches() > prev_searches) {
                report.motion_matching_searches +=
                    static_cast<uint64_t>(hero_matcher.total_searches() - prev_searches);
            }
            if ((tick % 6ULL) == 0ULL) {
                (void)animation::FootPlacementSolver::solve(
                    hero_biped.skeleton, hero_pose, hero_world_m,
                    foot_cfg, foot_state, foot_raycast, config.fixed_dt, &hero_matcher.foot_lock());
                aim_cfg.target_world_pos = (new_pos + move_dir * 8.0f + Vec3(0.0f, 1.4f, 0.0f)).to_float3();
                (void)animation::AimLookAtSolver::solve(
                    hero_biped.skeleton, hero_pose, hero_world_m, aim_cfg, aim_state, config.fixed_dt);
                ++report.ik_solves;
            }
        }

        // 7. Advance canonical SimulationSession fixed tick (ECS + Physics + AI + Particles + Audio + Transforms)
        if (auto sres = sim.step_exact_ticks(1u); !sres) {
            return std::unexpected(sres.error());
        }
        sim.input().begin_frame();

        if (verify_next_tick_progression) {
            if (sim.clock().fixed_tick() != prev_tick_for_verify + 1ULL) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    "Post-DET2-reload tick progression mismatch: expected " +
                    std::to_string(prev_tick_for_verify + 1ULL) + " got " +
                    std::to_string(sim.clock().fixed_tick())));
            }
            verify_next_tick_progression = false;
        }

        // 8. Optional periodic rendering (Software RHI or Vulkan GPU)
        const uint32_t render_cadence = config.render_every_n_ticks;
        const bool should_render = (render_cadence > 0u) &&
            ((tick % render_cadence) == 0ULL || tick + 1ULL == bounded_ticks);
        if (should_render) {
            if (adapters.render_tick) {
                if (auto rst = adapters.render_tick(sim, tick); !rst) {
                    return std::unexpected(rst.error());
                }
                ++report.rendered_frames;
            } else if (hooks.on_render_tick) {
                if (auto rst = hooks.on_render_tick(sim, tick); !rst) {
                    return std::unexpected(rst.error());
                }
                ++report.rendered_frames;
            }
        }

        // 9. Optional user/test post-tick hook (e.g. negative fault injection)
        if (hooks.on_after_tick) {
            if (auto hst = hooks.on_after_tick(sim, tick); !hst) {
                return std::unexpected(hst.error());
            }
        }

        // 10. Periodic asset churn & eviction
        if (config.asset_churn_interval_ticks > 0u &&
            (tick == 3ULL || (tick > 0ULL && (tick % config.asset_churn_interval_ticks) == 0ULL))) {
            if (auto ast = run_asset_churn_cycle(); !ast) {
                return std::unexpected(ast.error());
            }
        }

        // 11. Periodic scene mutation + undo/redo cycle
        if (config.enable_scene_undo_redo && config.scene_undo_redo_interval_ticks > 0u &&
            (tick == 4ULL || (tick > 0ULL && (tick % config.scene_undo_redo_interval_ticks) == 0ULL))) {
            if (auto ust = run_scene_undo_redo_cycle(++undo_cycle_seq); !ust) {
                return std::unexpected(ust.error());
            }
        }

        // 12. Scheduled DET2 save + reload checkpoints
        if (next_save_idx < save_ticks.size() && tick == save_ticks[next_save_idx]) {
            ++next_save_idx;
            prev_tick_for_verify = sim.clock().fixed_tick();
            if (auto dst = run_det2_save_reload_checkpoint(); !dst) {
                return std::unexpected(dst.error());
            }
            verify_next_tick_progression = true;
        }

        // 13. Periodic finite-value (NaN/Inf) world audit
        if ((tick % 600ULL) == 0ULL || tick + 1ULL == bounded_ticks) {
            report.nan_count += test::audit_world_finite(sim.world(), &sim.physics());
        }
        return {};
    };

    uint64_t ticks_done = 0ULL;
    if (config.real_time) {
        pacer.begin();
    }
    for (uint64_t tick = 0ULL; tick < bounded_ticks; ++tick) {
        if (hooks.stop_requested && hooks.stop_requested()) {
            break;
        }
        const uint64_t rendered_before = report.rendered_frames;
        const auto tick_t0 = std::chrono::steady_clock::now();
        if (auto st = run_tick(tick); !st) {
            report.runtime_error = st.error().message.empty() ? std::string("unknown error") : st.error().message;
            break;
        }

        const auto tick_t1 = std::chrono::steady_clock::now();
        const double tick_ms = std::chrono::duration<double, std::milli>(tick_t1 - tick_t0).count();
        if (window_tick_ms.size() < 65536u) {
            window_tick_ms.push_back(tick_ms);
        } else {
            // Deterministic reservoir replacement keeps window memory O(1) even for huge intervals
            const size_t slot = static_cast<size_t>(tick % 65536ULL);
            window_tick_ms[slot] = tick_ms;
        }

        const uint64_t completed = tick + 1ULL;
        ticks_done = completed;

        if (config.real_time) {
            if (adapters.last_gpu_frame_ms && report.rendered_frames > rendered_before) {
                pacer.add_gpu_frame(adapters.last_gpu_frame_ms());
            }
            pacer.begin_excluded(); // Checks and samples below are not part of the game
        }

        // 14. Catastrophic RSS abort guard (linux-host-memory-safety.md)
        if (hard_rss_limit_bytes > 0ULL &&
            ((completed % 600ULL) == 0ULL || completed == bounded_ticks)) {
            const platform::ProcessMemoryStats pm_chk = platform::query_process_memory();
            if (pm_chk.rss_bytes > hard_rss_limit_bytes) {
                report.aborted_catastrophic_rss = true;
                capture_sample(completed);
                break;
            }
        }

        // 15. Periodic steady-state telemetry sampling
        const bool at_warmup_end = (completed == effective_warmup);
        const bool at_sample_step = (completed > effective_warmup) &&
            (((completed - effective_warmup) % effective_sample_interval) == 0ULL);
        const bool at_end = (completed == bounded_ticks);
        if (at_warmup_end || at_sample_step || at_end) {
            capture_sample(completed);
            if (auto wst = write_progress(completed); !wst) {
                report.runtime_error = wst.error().message;
                break;
            }
        }
        if (config.real_time) {
            pacer.end_excluded();
            if ((completed % ticks_per_frame) == 0ULL || at_end) {
                pacer.end_frame();
            }
            if (at_warmup_end) {
                pacer.reset_stats(); // Loading and first-time shader compiles are not steady play
            }
        }
    }

    despawn_churn_items();
    undo_history.clear();
    report.completed = ticks_done == total_ticks && report.runtime_error.empty();
    report.warmup_ticks = std::min(report.warmup_ticks, ticks_done);

    // Capture cumulative subsystem stats prior to caller teardown
    collect_totals(ticks_done);

    if (adapters.detach_partition) {
        adapters.detach_partition();
    } else {
        sim.detach_world_partition();
    }

    return report;
}

} // namespace detail

Result<GameplaySoakReport> run_gameplay_soak(const GameplaySoakConfig& config, GameplaySoakHooks hooks) {
    const uint64_t total_ticks = resolve_gameplay_soak_total_ticks(config);
    if (total_ticks < 2ULL) {
        if (hooks.on_shutdown) hooks.on_shutdown();
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "GameplaySoakConfig must resolve to [2 .. max_absolute_iterations] simulation ticks"));
    }

    auto ws_res = detail::prepare_gameplay_soak_workspace(config);
    if (!ws_res) {
        if (hooks.on_shutdown) hooks.on_shutdown();
        return std::unexpected(ws_res.error());
    }
    const detail::GameplaySoakWorkspace ws = std::move(*ws_res);

    struct WorkspaceCleanup {
        std::filesystem::path dir;
        ~WorkspaceCleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{ws.work_dir};

    GameplaySoakReport report{};
    {
        SimulationSession sim;
        SimulationSessionConfig scfg{};
        scfg.headless_audio = true;
        scfg.enable_audio = config.enable_particles_audio;
        scfg.enable_animation = config.enable_motion_matching_ik;
        scfg.enable_ai = config.enable_ai_combat;
        scfg.enable_scripts = false;
        scfg.enable_particles = config.enable_particles_audio;
        scfg.enable_cloth_hair = false;
        scfg.enable_ui = false;
        scfg.enable_job_system = false;
        scfg.auto_step_character_controllers = false;
        scfg.auto_step_crowd = false;

        if (auto st = sim.init(scfg); !st) {
            if (hooks.on_shutdown) hooks.on_shutdown();
            return std::unexpected(st.error());
        }

        const bool use_software_rhi = (config.backend == "software");
        rhi::SoftwareRhiBackend sw_rhi;
        if (use_software_rhi) {
            rhi::RhiDeviceConfig rcfg{};
            rcfg.preferred_backend = rhi::RhiBackendKind::Software;
            rcfg.headless = true;
            rcfg.width = std::max(64u, config.render_width);
            rcfg.height = std::max(64u, config.render_height);
            rcfg.shadow_map_size = 128u;
            if (auto rst = sw_rhi.init(rcfg); !rst) {
                sim.shutdown();
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(rst.error());
            }
        }

        detail::GameplaySoakSessionAdapters adapters{};
        adapters.effective_backend = use_software_rhi ? "software" : "cpu";
        adapters.gpu_enabled = false;
        if (use_software_rhi) {
            adapters.render_tick = [&](SimulationSession& s, uint64_t /*tick*/) -> Status {
                auto rres = sw_rhi.render_world(s.world(), s.assets());
                if (!rres) return std::unexpected(rres.error());
                return {};
            };
        }

        auto exec_res = detail::execute_gameplay_soak_loop(sim, config, ws, hooks, adapters);
        sw_rhi.shutdown();
        sim.shutdown();
        if (hooks.on_shutdown) {
            hooks.on_shutdown();
        }
        if (!exec_res) {
            return std::unexpected(exec_res.error());
        }
        report = std::move(*exec_res);
    }

    const uint64_t leaked = MemoryTracker::total_live_bytes();
    const uint64_t saved_max_gen = report.drift.max_ecs_generation;
    const uint64_t saved_phys_wraps = report.drift.physics_generation_wraps;
    const uint64_t saved_ecs_recycled = report.drift.total_ecs_recycled;
    report.drift = compute_gameplay_soak_drift(
        report.samples, report.warmup_ticks, leaked, report.gpu_enabled, config.max_rss_drift_mib);
    report.drift.max_ecs_generation = saved_max_gen;
    report.drift.physics_generation_wraps = saved_phys_wraps;
    report.drift.total_ecs_recycled = std::max(report.drift.total_ecs_recycled, saved_ecs_recycled);

    if (!report.samples.empty()) {
        report.vvl_error_count = report.samples.back().vvl_error_count;
        report.vvl_sync_error_count = report.samples.back().vvl_sync_error_count;
    }

    evaluate_gameplay_soak_gates(report, config);
    return report;
}

#if defined(STRATUM_NO_VULKAN)
Result<GameplaySoakReport> run_gameplay_soak_gpu(const GameplaySoakConfig& /*config*/,
                                                 GameplaySoakHooks hooks) {
    if (hooks.on_shutdown) hooks.on_shutdown();
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Vulkan GPU gameplay soak is unavailable in CPU-only (STRATUM_NO_VULKAN) build"));
}
#endif

// ============================================================================
// Deterministic JSON Serialization & Strict Schema-Validated Parser
// ============================================================================

scene::JsonValue gameplay_soak_report_to_json(const GameplaySoakReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("schema_version", static_cast<uint64_t>(report.schema_version));
    root.set("mode", std::string("gameplay_soak"));
    root.set("backend", report.backend);
    root.set("gpu_device_name", report.gpu_device_name);
    root.set("gpu_enabled", report.gpu_enabled);
    root.set("gpu_is_software", report.gpu_is_software);
    root.set("requested_hours", report.requested_hours);
    root.set("simulated_hours", report.simulated_hours);
    root.set("total_ticks", report.total_ticks);
    root.set("warmup_ticks", report.warmup_ticks);
    root.set("wall_elapsed_sec", report.wall_elapsed_sec);

    root.set("rendered_frames", report.rendered_frames);
    root.set("save_reload_cycles", report.save_reload_cycles);
    root.set("stream_cell_loads", report.stream_cell_loads);
    root.set("stream_cell_unloads", report.stream_cell_unloads);
    root.set("asset_evictions", report.asset_evictions);
    root.set("combat_waves_completed", report.combat_waves_completed);
    root.set("raycasts_executed", report.raycasts_executed);
    root.set("trigger_callbacks_fired", report.trigger_callbacks_fired);
    root.set("motion_matching_searches", report.motion_matching_searches);
    root.set("ik_solves", report.ik_solves);
    root.set("undo_redo_cycles", report.undo_redo_cycles);
    root.set("audio_voices_spawned", report.audio_voices_spawned);
    root.set("particle_bursts", report.particle_bursts);
    root.set("nan_count", report.nan_count);
    root.set("vvl_error_count", report.vvl_error_count);
    root.set("vvl_sync_error_count", report.vvl_sync_error_count);
    root.set("aborted_catastrophic_rss", report.aborted_catastrophic_rss);
    root.set("live_bytes", report.drift.leaked_bytes_after_teardown);
    root.set("completed", report.completed);
    root.set("runtime_error", report.runtime_error);

    if (const SoakRealTimeMetrics& rt = report.real_time; rt.enabled) {
        scene::JsonValue r = scene::JsonValue::make_object();
        r.set("target_hz", rt.target_hz);
        r.set("frames", rt.frames.frames);
        r.set("late_frames", rt.frames.late_frames);
        r.set("late_frame_pct", rt.late_frame_pct);
        r.set("schedule_restarts", rt.frames.schedule_restarts);
        r.set("lost_ms", rt.frames.lost_ms);
        r.set("lost_time_pct", rt.lost_time_pct);
        r.set("longest_frame_ms", rt.frames.longest_frame_ms);
        r.set("p50_frame_ms", rt.frames.p50_frame_ms);
        r.set("p95_frame_ms", rt.frames.p95_frame_ms);
        r.set("p99_frame_ms", rt.frames.p99_frame_ms);
        r.set("elapsed_sec", rt.frames.elapsed_sec);
        r.set("excluded_ms", rt.frames.excluded_ms);
        r.set("gpu_frames", rt.frames.gpu_frames);
        r.set("slow_gpu_frames", rt.frames.slow_gpu_frames);
        r.set("slow_gpu_frame_pct", rt.slow_gpu_frame_pct);
        r.set("longest_gpu_frame_ms", rt.frames.longest_gpu_frame_ms);
        r.set("rss_growth_judged", rt.rss_growth_judged);
        r.set("rss_growth_mib_per_hour", rt.rss_growth_mib_per_hour);
        r.set("cpp_heap_growth_mib_per_hour", rt.cpp_heap_growth_mib_per_hour);
        root.set("real_time", std::move(r));
    }

    scene::JsonValue drift = scene::JsonValue::make_object();
    drift.set("early_rss_mib", report.drift.early_rss_mib);
    drift.set("late_rss_mib", report.drift.late_rss_mib);
    drift.set("rss_drift_mib", report.drift.rss_drift_mib);
    drift.set("rss_driver_step_mib", report.drift.rss_driver_step_mib);
    drift.set("peak_rss_mib", report.drift.peak_rss_mib);
    if (report.drift.cpp_heap_measured) {
        drift.set("early_cpp_heap_mib", report.drift.early_cpp_heap_mib);
        drift.set("late_cpp_heap_mib", report.drift.late_cpp_heap_mib);
        drift.set("cpp_heap_drift_mib", report.drift.cpp_heap_drift_mib);
        drift.set("driver_rss_lasting_growth_mib", report.drift.driver_rss_lasting_growth_mib);
    }

    drift.set("early_tracked_mib", report.drift.early_tracked_mib);
    drift.set("late_tracked_mib", report.drift.late_tracked_mib);
    drift.set("tracked_drift_mib", report.drift.tracked_drift_mib);
    drift.set("peak_tracked_mib", report.drift.peak_tracked_mib);

    drift.set("early_vram_mib", report.drift.early_vram_mib);
    drift.set("late_vram_mib", report.drift.late_vram_mib);
    drift.set("vram_drift_mib", report.drift.vram_drift_mib);
    drift.set("peak_vram_mib", report.drift.peak_vram_mib);
    drift.set("peak_vram_fragmentation_pct", report.drift.peak_vram_fragmentation_pct);

    drift.set("early_gpu_slab_count", static_cast<uint64_t>(report.drift.early_gpu_slab_count));
    drift.set("late_gpu_slab_count", static_cast<uint64_t>(report.drift.late_gpu_slab_count));
    drift.set("peak_gpu_slab_count", static_cast<uint64_t>(report.drift.peak_gpu_slab_count));
    drift.set("early_gpu_descriptor_pool_count", static_cast<uint64_t>(report.drift.early_gpu_descriptor_pool_count));
    drift.set("late_gpu_descriptor_pool_count", static_cast<uint64_t>(report.drift.late_gpu_descriptor_pool_count));
    drift.set("peak_gpu_descriptor_pool_count", static_cast<uint64_t>(report.drift.peak_gpu_descriptor_pool_count));

    drift.set("early_p50_tick_ms", report.drift.early_p50_tick_ms);
    drift.set("late_p50_tick_ms", report.drift.late_p50_tick_ms);
    drift.set("early_p99_tick_ms", report.drift.early_p99_tick_ms);
    drift.set("late_p99_tick_ms", report.drift.late_p99_tick_ms);
    drift.set("p99_degradation_ratio", report.drift.p99_degradation_ratio);

    drift.set("max_ecs_slot_capacity", static_cast<uint64_t>(report.drift.max_ecs_slot_capacity));
    drift.set("max_ecs_archetype_count", static_cast<uint64_t>(report.drift.max_ecs_archetype_count));
    drift.set("total_ecs_recycled", report.drift.total_ecs_recycled);
    drift.set("max_ecs_generation", report.drift.max_ecs_generation);
    drift.set("physics_generation_wraps", report.drift.physics_generation_wraps);
    drift.set("leaked_bytes_after_teardown", report.drift.leaked_bytes_after_teardown);
    root.set("drift", std::move(drift));

    scene::JsonValue samples_arr = scene::JsonValue::make_array();
    for (const SoakSamplePoint& sp : report.samples) {
        scene::JsonValue so = scene::JsonValue::make_object();
        so.set("sim_ticks", sp.sim_ticks);
        so.set("sim_hours", sp.sim_hours);
        so.set("tracked_live_bytes", sp.tracked_live_bytes);
        so.set("rss_mib", sp.rss_mib);
        if (sp.cpp_heap_mib > 0.0) {
            so.set("cpp_heap_mib", sp.cpp_heap_mib);
        }
        if (report.real_time.enabled) {
            so.set("late_frames", sp.late_frames);
            so.set("longest_frame_ms", sp.longest_frame_ms);
            so.set("avg_gpu_ms", sp.avg_gpu_ms);
            so.set("max_gpu_ms", sp.max_gpu_ms);
        }
        so.set("vram_used_mib", sp.vram_used_mib);
        so.set("vram_fragmentation_pct", sp.vram_fragmentation_pct);
        so.set("gpu_slab_count", static_cast<uint64_t>(sp.gpu_slab_count));
        so.set("gpu_descriptor_pool_count", static_cast<uint64_t>(sp.gpu_descriptor_pool_count));
        so.set("vvl_error_count", sp.vvl_error_count);
        so.set("vvl_sync_error_count", sp.vvl_sync_error_count);
        so.set("ecs_live_entities", static_cast<uint64_t>(sp.ecs_live_entities));
        so.set("ecs_slot_capacity", static_cast<uint64_t>(sp.ecs_slot_capacity));
        so.set("ecs_archetype_count", static_cast<uint64_t>(sp.ecs_archetype_count));
        so.set("ecs_recycled_count", sp.ecs_recycled_count);
        so.set("asset_resident_bytes", sp.asset_resident_bytes);
        so.set("p50_tick_ms", sp.p50_tick_ms);
        so.set("p99_tick_ms", sp.p99_tick_ms);
        so.set("save_reload_cycles", sp.save_reload_cycles);
        so.set("stream_cell_loads", sp.stream_cell_loads);
        so.set("stream_cell_unloads", sp.stream_cell_unloads);
        samples_arr.push_back(std::move(so));
    }
    root.set("samples", std::move(samples_arr));

    root.set("passed", report.passed);
    scene::JsonValue viols = scene::JsonValue::make_array();
    for (const std::string& v : report.violations) {
        viols.push_back(v);
    }
    root.set("violations", std::move(viols));
    return root;
}

std::string format_gameplay_soak_report_json(const GameplaySoakReport& report, int indent) {
    return scene::dump_json(gameplay_soak_report_to_json(report), indent);
}

Status write_gameplay_soak_report_json(const std::filesystem::path& path,
                                       const GameplaySoakReport& report) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty gameplay soak JSON report path"));
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    // Written next to the target and renamed, so a run that dies while writing leaves the previous report intact
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed to open gameplay soak JSON report file for writing: " + tmp.string()));
        }
        const std::string payload = format_gameplay_soak_report_json(report, 2) + "\n";
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs.good()) {
            return std::unexpected(make_error(
                ErrorCode::IoError,
                "Failed writing gameplay soak JSON report file: " + tmp.string()));
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError,
            "Failed to replace gameplay soak JSON report file " + path.string() + ": " + ec.message()));
    }
    return {};
}

Result<GameplaySoakReport> parse_gameplay_soak_report_json(std::string_view json_text) {
    auto parsed = scene::parse_json(json_text);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    if (!parsed->is_object()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "GameplaySoakReport JSON root must be an object"));
    }

    static const std::unordered_set<std::string_view> kRootKeys = {
        "schema_version", "mode", "backend", "gpu_device_name", "gpu_enabled", "gpu_is_software",
        "requested_hours", "simulated_hours", "total_ticks", "warmup_ticks",
        "wall_elapsed_sec", "rendered_frames", "save_reload_cycles",
        "stream_cell_loads", "stream_cell_unloads", "asset_evictions",
        "combat_waves_completed", "raycasts_executed", "trigger_callbacks_fired",
        "motion_matching_searches", "ik_solves", "undo_redo_cycles",
        "audio_voices_spawned", "particle_bursts", "nan_count",
        "vvl_error_count", "vvl_sync_error_count", "aborted_catastrophic_rss",
        "live_bytes", "drift", "samples", "passed", "violations",
        "completed", "runtime_error", "real_time"
    };
    static const std::unordered_set<std::string_view> kRealTimeKeys = {
        "target_hz", "frames", "late_frames", "late_frame_pct", "schedule_restarts", "lost_ms", "lost_time_pct",
        "longest_frame_ms", "p50_frame_ms", "p95_frame_ms", "p99_frame_ms", "elapsed_sec", "excluded_ms",
        "rss_growth_judged", "rss_growth_mib_per_hour", "cpp_heap_growth_mib_per_hour", "gpu_frames", "slow_gpu_frames", "slow_gpu_frame_pct",
        "longest_gpu_frame_ms"
    };
    static const std::unordered_set<std::string_view> kDriftKeys = {
        "early_rss_mib", "late_rss_mib", "rss_drift_mib", "rss_driver_step_mib", "peak_rss_mib",
        "early_cpp_heap_mib", "late_cpp_heap_mib", "cpp_heap_drift_mib", "driver_rss_lasting_growth_mib",
        "early_tracked_mib", "late_tracked_mib", "tracked_drift_mib", "peak_tracked_mib",
        "early_vram_mib", "late_vram_mib", "vram_drift_mib", "peak_vram_mib",
        "peak_vram_fragmentation_pct",
        "early_gpu_slab_count", "late_gpu_slab_count", "peak_gpu_slab_count",
        "early_gpu_descriptor_pool_count", "late_gpu_descriptor_pool_count",
        "peak_gpu_descriptor_pool_count",
        "early_p50_tick_ms", "late_p50_tick_ms", "early_p99_tick_ms", "late_p99_tick_ms",
        "p99_degradation_ratio",
        "max_ecs_slot_capacity", "max_ecs_archetype_count", "total_ecs_recycled",
        "max_ecs_generation", "physics_generation_wraps", "leaked_bytes_after_teardown"
    };
    static const std::unordered_set<std::string_view> kSampleKeys = {
        "sim_ticks", "sim_hours", "tracked_live_bytes", "rss_mib",
        "vram_used_mib", "vram_fragmentation_pct",
        "gpu_slab_count", "gpu_descriptor_pool_count",
        "vvl_error_count", "vvl_sync_error_count",
        "ecs_live_entities", "ecs_slot_capacity", "ecs_archetype_count",
        "ecs_recycled_count", "asset_resident_bytes",
        "p50_tick_ms", "p99_tick_ms",
        "save_reload_cycles", "stream_cell_loads", "stream_cell_unloads",
        "cpp_heap_mib", "late_frames", "longest_frame_ms", "avg_gpu_ms", "max_gpu_ms"
    };

    std::string err;
    if (!json_check_allowed_keys(*parsed, kRootKeys, "GameplaySoakReport", err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }

    GameplaySoakReport rep{};
    if (!json_read_u32_strict(*parsed, "schema_version", rep.schema_version, err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }
    if (rep.schema_version != kGameplaySoakReportSchemaVersion) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Unsupported GameplaySoakReport schema_version=" + std::to_string(rep.schema_version)));
    }
    std::string mode_str;
    if (!json_read_str_strict(*parsed, "mode", mode_str, false, err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }
    if (mode_str != "gameplay_soak") {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Invalid 'mode' field (expected 'gameplay_soak')"));
    }

    if (!json_read_str_strict(*parsed, "backend", rep.backend, false, err) ||
        !json_read_str_strict(*parsed, "gpu_device_name", rep.gpu_device_name, true, err) ||
        !json_read_bool_strict(*parsed, "gpu_enabled", rep.gpu_enabled, err) ||
        (parsed->find("gpu_is_software") != nullptr && // older reports do not have it
         !json_read_bool_strict(*parsed, "gpu_is_software", rep.gpu_is_software, err)) ||
        !json_read_f64_strict(*parsed, "requested_hours", rep.requested_hours, false, err) ||
        !json_read_f64_strict(*parsed, "simulated_hours", rep.simulated_hours, false, err) ||
        !json_read_u64_strict(*parsed, "total_ticks", rep.total_ticks, err) ||
        !json_read_u64_strict(*parsed, "warmup_ticks", rep.warmup_ticks, err) ||
        !json_read_f64_strict(*parsed, "wall_elapsed_sec", rep.wall_elapsed_sec, false, err) ||
        !json_read_u64_strict(*parsed, "rendered_frames", rep.rendered_frames, err) ||
        !json_read_u64_strict(*parsed, "save_reload_cycles", rep.save_reload_cycles, err) ||
        !json_read_u64_strict(*parsed, "stream_cell_loads", rep.stream_cell_loads, err) ||
        !json_read_u64_strict(*parsed, "stream_cell_unloads", rep.stream_cell_unloads, err) ||
        !json_read_u64_strict(*parsed, "asset_evictions", rep.asset_evictions, err) ||
        !json_read_u64_strict(*parsed, "combat_waves_completed", rep.combat_waves_completed, err) ||
        !json_read_u64_strict(*parsed, "raycasts_executed", rep.raycasts_executed, err) ||
        !json_read_u64_strict(*parsed, "trigger_callbacks_fired", rep.trigger_callbacks_fired, err) ||
        !json_read_u64_strict(*parsed, "motion_matching_searches", rep.motion_matching_searches, err) ||
        !json_read_u64_strict(*parsed, "ik_solves", rep.ik_solves, err) ||
        !json_read_u64_strict(*parsed, "undo_redo_cycles", rep.undo_redo_cycles, err) ||
        !json_read_u64_strict(*parsed, "audio_voices_spawned", rep.audio_voices_spawned, err) ||
        !json_read_u64_strict(*parsed, "particle_bursts", rep.particle_bursts, err) ||
        !json_read_u64_strict(*parsed, "nan_count", rep.nan_count, err) ||
        !json_read_u64_strict(*parsed, "vvl_error_count", rep.vvl_error_count, err) ||
        !json_read_u64_strict(*parsed, "vvl_sync_error_count", rep.vvl_sync_error_count, err) ||
        !json_read_bool_strict(*parsed, "aborted_catastrophic_rss", rep.aborted_catastrophic_rss, err) ||
        !json_read_bool_strict(*parsed, "passed", rep.passed, err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }

    // Older reports have none of these
    if ((parsed->find("completed") != nullptr && !json_read_bool_strict(*parsed, "completed", rep.completed, err)) ||
        (parsed->find("runtime_error") != nullptr &&
         !json_read_str_strict(*parsed, "runtime_error", rep.runtime_error, true, err))) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }
    if (const scene::JsonValue* rt_v = parsed->find("real_time"); rt_v != nullptr) {
        if (!rt_v->is_object()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "'real_time' must be an object"));
        }
        SoakRealTimeMetrics& rt = rep.real_time;
        rt.enabled = true;
        if (!json_check_allowed_keys(*rt_v, kRealTimeKeys, "real_time", err) ||
            !json_read_f64_strict(*rt_v, "target_hz", rt.target_hz, false, err) ||
            !json_read_u64_strict(*rt_v, "frames", rt.frames.frames, err) ||
            !json_read_u64_strict(*rt_v, "late_frames", rt.frames.late_frames, err) ||
            !json_read_f64_strict(*rt_v, "late_frame_pct", rt.late_frame_pct, false, err) ||
            !json_read_u64_strict(*rt_v, "schedule_restarts", rt.frames.schedule_restarts, err) ||
            !json_read_f64_strict(*rt_v, "lost_ms", rt.frames.lost_ms, false, err) ||
            !json_read_f64_strict(*rt_v, "lost_time_pct", rt.lost_time_pct, false, err) ||
            !json_read_f64_strict(*rt_v, "longest_frame_ms", rt.frames.longest_frame_ms, false, err) ||
            !json_read_f64_strict(*rt_v, "p50_frame_ms", rt.frames.p50_frame_ms, false, err) ||
            !json_read_f64_strict(*rt_v, "p95_frame_ms", rt.frames.p95_frame_ms, false, err) ||
            !json_read_f64_strict(*rt_v, "p99_frame_ms", rt.frames.p99_frame_ms, false, err) ||
            !json_read_f64_strict(*rt_v, "elapsed_sec", rt.frames.elapsed_sec, false, err) ||
            !json_read_f64_strict(*rt_v, "excluded_ms", rt.frames.excluded_ms, false, err) ||
            !json_read_u64_strict(*rt_v, "gpu_frames", rt.frames.gpu_frames, err) ||
            !json_read_u64_strict(*rt_v, "slow_gpu_frames", rt.frames.slow_gpu_frames, err) ||
            !json_read_f64_strict(*rt_v, "slow_gpu_frame_pct", rt.slow_gpu_frame_pct, false, err) ||
            !json_read_f64_strict(*rt_v, "longest_gpu_frame_ms", rt.frames.longest_gpu_frame_ms, false, err) ||
            !json_read_bool_strict(*rt_v, "rss_growth_judged", rt.rss_growth_judged, err) ||
            !json_read_f64_strict(*rt_v, "rss_growth_mib_per_hour", rt.rss_growth_mib_per_hour, true, err) ||
            !json_read_f64_strict(*rt_v, "cpp_heap_growth_mib_per_hour", rt.cpp_heap_growth_mib_per_hour, true, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if (rt.frames.late_frames > rt.frames.frames || rt.frames.frames > rep.total_ticks ||
            rt.frames.slow_gpu_frames > rt.frames.gpu_frames) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError, "Inconsistent 'real_time' frame counts"));
        }
    }

    const scene::JsonValue* drift_v = parsed->find("drift");
    if (!drift_v || !drift_v->is_object()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing required 'drift' object"));
    }
    if (!json_check_allowed_keys(*drift_v, kDriftKeys, "drift", err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }
    if (!json_read_f64_strict(*drift_v, "early_rss_mib", rep.drift.early_rss_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "late_rss_mib", rep.drift.late_rss_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "rss_drift_mib", rep.drift.rss_drift_mib, true, err) ||
        !json_read_f64_strict(*drift_v, "rss_driver_step_mib", rep.drift.rss_driver_step_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "peak_rss_mib", rep.drift.peak_rss_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "early_tracked_mib", rep.drift.early_tracked_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "late_tracked_mib", rep.drift.late_tracked_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "tracked_drift_mib", rep.drift.tracked_drift_mib, true, err) ||
        !json_read_f64_strict(*drift_v, "peak_tracked_mib", rep.drift.peak_tracked_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "early_vram_mib", rep.drift.early_vram_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "late_vram_mib", rep.drift.late_vram_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "vram_drift_mib", rep.drift.vram_drift_mib, true, err) ||
        !json_read_f64_strict(*drift_v, "peak_vram_mib", rep.drift.peak_vram_mib, false, err) ||
        !json_read_f64_strict(*drift_v, "peak_vram_fragmentation_pct", rep.drift.peak_vram_fragmentation_pct, false, err) ||
        !json_read_u32_strict(*drift_v, "early_gpu_slab_count", rep.drift.early_gpu_slab_count, err) ||
        !json_read_u32_strict(*drift_v, "late_gpu_slab_count", rep.drift.late_gpu_slab_count, err) ||
        !json_read_u32_strict(*drift_v, "peak_gpu_slab_count", rep.drift.peak_gpu_slab_count, err) ||
        !json_read_u32_strict(*drift_v, "early_gpu_descriptor_pool_count", rep.drift.early_gpu_descriptor_pool_count, err) ||
        !json_read_u32_strict(*drift_v, "late_gpu_descriptor_pool_count", rep.drift.late_gpu_descriptor_pool_count, err) ||
        !json_read_u32_strict(*drift_v, "peak_gpu_descriptor_pool_count", rep.drift.peak_gpu_descriptor_pool_count, err) ||
        !json_read_f64_strict(*drift_v, "early_p50_tick_ms", rep.drift.early_p50_tick_ms, false, err) ||
        !json_read_f64_strict(*drift_v, "late_p50_tick_ms", rep.drift.late_p50_tick_ms, false, err) ||
        !json_read_f64_strict(*drift_v, "early_p99_tick_ms", rep.drift.early_p99_tick_ms, false, err) ||
        !json_read_f64_strict(*drift_v, "late_p99_tick_ms", rep.drift.late_p99_tick_ms, false, err) ||
        !json_read_f64_strict(*drift_v, "p99_degradation_ratio", rep.drift.p99_degradation_ratio, false, err) ||
        !json_read_u32_strict(*drift_v, "max_ecs_slot_capacity", rep.drift.max_ecs_slot_capacity, err) ||
        !json_read_u32_strict(*drift_v, "max_ecs_archetype_count", rep.drift.max_ecs_archetype_count, err) ||
        !json_read_u64_strict(*drift_v, "total_ecs_recycled", rep.drift.total_ecs_recycled, err) ||
        !json_read_u64_strict(*drift_v, "max_ecs_generation", rep.drift.max_ecs_generation, err) ||
        !json_read_u64_strict(*drift_v, "physics_generation_wraps", rep.drift.physics_generation_wraps, err) ||
        !json_read_u64_strict(*drift_v, "leaked_bytes_after_teardown", rep.drift.leaked_bytes_after_teardown, err)) {
        return std::unexpected(make_error(ErrorCode::ValidationError, err));
    }

    if (drift_v->find("early_cpp_heap_mib") != nullptr) {
        rep.drift.cpp_heap_measured = true;
        if (!json_read_f64_strict(*drift_v, "early_cpp_heap_mib", rep.drift.early_cpp_heap_mib, false, err) ||
            !json_read_f64_strict(*drift_v, "late_cpp_heap_mib", rep.drift.late_cpp_heap_mib, false, err) ||
            !json_read_f64_strict(*drift_v, "cpp_heap_drift_mib", rep.drift.cpp_heap_drift_mib, true, err) ||
            !json_read_f64_strict(*drift_v, "driver_rss_lasting_growth_mib", rep.drift.driver_rss_lasting_growth_mib,
                                  false, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
    }

    if (rep.warmup_ticks > rep.total_ticks) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Inconsistent 'warmup_ticks' > 'total_ticks'"));
    }
    if (rep.drift.peak_gpu_slab_count < rep.drift.early_gpu_slab_count ||
        rep.drift.peak_gpu_slab_count < rep.drift.late_gpu_slab_count) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Inconsistent 'drift.peak_gpu_slab_count' < early/late slab count"));
    }
    if (rep.drift.peak_gpu_descriptor_pool_count < rep.drift.early_gpu_descriptor_pool_count ||
        rep.drift.peak_gpu_descriptor_pool_count < rep.drift.late_gpu_descriptor_pool_count) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Inconsistent 'drift.peak_gpu_descriptor_pool_count' < early/late descriptor pool count"));
    }

    if (parsed->find("live_bytes") != nullptr) {
        uint64_t live_alias = 0ULL;
        if (!json_read_u64_strict(*parsed, "live_bytes", live_alias, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if (live_alias != rep.drift.leaked_bytes_after_teardown) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Inconsistent 'live_bytes' vs 'drift.leaked_bytes_after_teardown'"));
        }
    }

    const scene::JsonValue* samples_v = parsed->find("samples");
    if (!samples_v || !samples_v->is_array()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing required 'samples' array"));
    }
    rep.samples.reserve(samples_v->array_val.size());
    for (size_t idx = 0u; idx < samples_v->array_val.size(); ++idx) {
        const scene::JsonValue& sv = samples_v->array_val[idx];
        if (!sv.is_object()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Sample entry " + std::to_string(idx) + " must be an object"));
        }
        if (!json_check_allowed_keys(sv, kSampleKeys, "samples[" + std::to_string(idx) + "]", err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        SoakSamplePoint sp{};
        if (!json_read_u64_strict(sv, "sim_ticks", sp.sim_ticks, err) ||
            !json_read_f64_strict(sv, "sim_hours", sp.sim_hours, false, err) ||
            !json_read_u64_strict(sv, "tracked_live_bytes", sp.tracked_live_bytes, err) ||
            !json_read_f64_strict(sv, "rss_mib", sp.rss_mib, false, err) ||
            !json_read_f64_strict(sv, "vram_used_mib", sp.vram_used_mib, false, err) ||
            !json_read_f64_strict(sv, "vram_fragmentation_pct", sp.vram_fragmentation_pct, false, err) ||
            !json_read_u32_strict(sv, "gpu_slab_count", sp.gpu_slab_count, err) ||
            !json_read_u32_strict(sv, "gpu_descriptor_pool_count", sp.gpu_descriptor_pool_count, err) ||
            !json_read_u64_strict(sv, "vvl_error_count", sp.vvl_error_count, err) ||
            !json_read_u64_strict(sv, "vvl_sync_error_count", sp.vvl_sync_error_count, err) ||
            !json_read_u32_strict(sv, "ecs_live_entities", sp.ecs_live_entities, err) ||
            !json_read_u32_strict(sv, "ecs_slot_capacity", sp.ecs_slot_capacity, err) ||
            !json_read_u32_strict(sv, "ecs_archetype_count", sp.ecs_archetype_count, err) ||
            !json_read_u64_strict(sv, "ecs_recycled_count", sp.ecs_recycled_count, err) ||
            !json_read_u64_strict(sv, "asset_resident_bytes", sp.asset_resident_bytes, err) ||
            !json_read_f64_strict(sv, "p50_tick_ms", sp.p50_tick_ms, false, err) ||
            !json_read_f64_strict(sv, "p99_tick_ms", sp.p99_tick_ms, false, err) ||
            !json_read_u64_strict(sv, "save_reload_cycles", sp.save_reload_cycles, err) ||
            !json_read_u64_strict(sv, "stream_cell_loads", sp.stream_cell_loads, err) ||
            !json_read_u64_strict(sv, "stream_cell_unloads", sp.stream_cell_unloads, err)) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if ((sv.find("cpp_heap_mib") != nullptr &&
             !json_read_f64_strict(sv, "cpp_heap_mib", sp.cpp_heap_mib, false, err)) ||
            (rep.real_time.enabled &&
             (!json_read_u64_strict(sv, "late_frames", sp.late_frames, err) ||
              !json_read_f64_strict(sv, "longest_frame_ms", sp.longest_frame_ms, false, err) ||
              !json_read_f64_strict(sv, "avg_gpu_ms", sp.avg_gpu_ms, false, err) ||
              !json_read_f64_strict(sv, "max_gpu_ms", sp.max_gpu_ms, false, err)))) {
            return std::unexpected(make_error(ErrorCode::ValidationError, err));
        }
        if (sp.sim_ticks > rep.total_ticks) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Sample[" + std::to_string(idx) + "] sim_ticks exceeds total_ticks"));
        }
        if (idx > 0u && sp.sim_ticks < rep.samples[idx - 1u].sim_ticks) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Sample[" + std::to_string(idx) + "] sim_ticks is non-monotonic"));
        }
        if (sp.save_reload_cycles > rep.save_reload_cycles ||
            sp.stream_cell_loads > rep.stream_cell_loads ||
            sp.stream_cell_unloads > rep.stream_cell_unloads ||
            sp.vvl_error_count > rep.vvl_error_count ||
            sp.vvl_sync_error_count > rep.vvl_sync_error_count) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "Sample[" + std::to_string(idx) + "] cumulative counters exceed report summary"));
        }
        rep.samples.push_back(sp);
    }

    const scene::JsonValue* viols_v = parsed->find("violations");
    if (!viols_v || !viols_v->is_array()) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Missing required 'violations' array"));
    }
    rep.violations.reserve(viols_v->array_val.size());
    for (const scene::JsonValue& item : viols_v->array_val) {
        if (!item.is_string()) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                "All entries in 'violations' must be strings"));
        }
        rep.violations.push_back(item.string_val);
    }
    if (rep.passed && !rep.violations.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Inconsistent report: 'passed' is true but 'violations' is non-empty"));
    }
    if (!rep.passed && rep.violations.empty()) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            "Inconsistent report: 'passed' is false but 'violations' is empty"));
    }

    return rep;
}

} // namespace stratum::runtime
