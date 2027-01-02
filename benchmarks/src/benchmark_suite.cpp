#include "stratum/bench/benchmark_suite.hpp"

#include "stratum/animation/animation_system.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/audio/audio_system.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/physics_world.hpp"
#include "stratum/platform/input.hpp"
#include "stratum/platform/stats.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scripting/script_system.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace stratum::bench {

namespace {

constexpr double kBytesPerMiB = 1024.0 * 1024.0;

struct BenchOrbitTag {
    Vec3 base_pos{};
    float phase = 0.0f;
    float spin_speed = 1.0f;
    float orbit_amp = 0.4f;
};

struct PredefinedTargetBudgetSpec {
    double target_frame_ms = 0.0;
    double target_ram_mb = 0.0;
    double target_vram_mb = 0.0;
    double projected_nextgen_frame_ms = 0.0;
    double projected_nextgen_ram_mb = 0.0;
    double projected_nextgen_vram_mb = 0.0;
};

struct MeasuredSameHostUe59Spec {
    const char* variant_label = "";
    double ue59_avg_frame_ms = 0.0;
    double ue59_gpu_ms = 0.0;
    double ue59_rss_mb = 0.0;
    double ue59_vram_mib = 0.0;
    const char* alt_variant_label = "";
    double ue59_alt_avg_frame_ms = 0.0;
};

struct GpuDeviceMeta {
    std::string gpu_name;
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t device_index = 0u;
    uint32_t api_version = 0u;
    float timestamp_period_ns = 0.0f;
};

constexpr uint32_t kMeasuredUe59HostVendorId = 0x10DEu;
constexpr uint32_t kMeasuredUe59HostDeviceId = 0x2C31u;
constexpr const char* kMeasuredUe59EngineVersion = "Unreal Engine 5.9.0-preview-2 (base /home/brandon/UE5.9-src)";
constexpr const char* kMeasuredUe59ReferenceHost = "AMD Ryzen 7 9800X3D + NVIDIA RTX PRO 4500 Blackwell (1280x720 Vulkan)";
constexpr const char* kMeasuredUe59RecordedDate = "2026-12-27 (commit 01c7157)";

Quat look_at_rotation(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    if (length_sq(fwd) <= 1e-12f) {
        return Quat::identity();
    }
    fwd = normalize(fwd);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.999f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_up = cross(right, fwd);
    const Vec3 z = -fwd;

    const float m00 = right.x, m01 = cam_up.x, m02 = z.x;
    const float m10 = right.y, m11 = cam_up.y, m12 = z.y;
    const float m20 = right.z, m21 = cam_up.z, m22 = z.z;

    const float tr = m00 + m11 + m22;
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = Quat((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = std::sqrt(1.0f + m00 - m11 - m22) * 2.0f;
        q = Quat(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    } else if (m11 > m22) {
        const float s = std::sqrt(1.0f + m11 - m00 - m22) * 2.0f;
        q = Quat((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
    } else {
        const float s = std::sqrt(1.0f + m22 - m00 - m11) * 2.0f;
        q = Quat((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
    }
    return q.normalized();
}

ecs::Entity spawn_camera(ecs::World& world, Float3 pos, Float3 target, float fov_deg, float far_z) {
    ecs::Entity e = world.create_entity();
    ecs::NameComponent nc;
    nc.set_name("MainCamera");
    world.add_component(e, nc);

    ecs::TransformComponent tf;
    tf.position = pos;
    tf.rotation = look_at_rotation(pos, target);
    tf.scale = {1.0f, 1.0f, 1.0f};
    tf.dirty = true;
    world.add_component(e, tf);

    ecs::CameraComponent cc;
    cc.fov_y_deg = fov_deg;
    cc.near_z = 0.1f;
    cc.far_z = far_z;
    cc.primary = true;
    world.add_component(e, cc);
    return e;
}

ecs::Entity spawn_sun(ecs::World& world, Float3 dir, Float3 color, float intensity) {
    ecs::Entity e = world.create_entity();
    ecs::NameComponent nc;
    nc.set_name("Sun");
    world.add_component(e, nc);

    ecs::TransformComponent tf;
    tf.dirty = true;
    world.add_component(e, tf);

    ecs::DirectionalLightComponent lc;
    lc.direction = normalize(Vec3(dir)).to_float3();
    lc.color = color;
    lc.intensity = intensity;
    world.add_component(e, lc);
    return e;
}

ecs::Entity spawn_mesh_entity(ecs::World& world,
                              const assets::AssetRegistry& assets,
                              uint64_t mesh_id,
                              Float3 pos,
                              Quat rot,
                              Float3 scale,
                              Float4 albedo,
                              float metallic,
                              float roughness,
                              float emissive = 0.0f) {
    ecs::Entity e = world.create_entity();
    ecs::TransformComponent tf;
    tf.position = pos;
    tf.rotation = rot;
    tf.scale = scale;
    tf.dirty = true;
    world.add_component(e, tf);

    ecs::MeshRendererComponent mr;
    mr.mesh_asset_id = mesh_id;
    if (const assets::MeshData* md = assets.get_mesh(mesh_id)) {
        mr.bounds_min = md->aabb_min;
        mr.bounds_max = md->aabb_max;
    }
    mr.visible = true;
    world.add_component(e, mr);

    ecs::MaterialComponent mc;
    mc.base_color = albedo;
    mc.metallic = metallic;
    mc.roughness = roughness;
    mc.emissive = emissive;
    world.add_component(e, mc);
    return e;
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void populate_reference_comparisons(SceneBenchResult& res,
                                    const PredefinedTargetBudgetSpec& target,
                                    const MeasuredSameHostUe59Spec& ue59,
                                    uint32_t vendor_id,
                                    uint32_t device_id,
                                    uint32_t width,
                                    uint32_t height) {
    PredefinedTargetBudget& pb = res.predefined_target_budget;
    pb.target_frame_ms = target.target_frame_ms;
    pb.target_ram_mb = target.target_ram_mb;
    pb.target_vram_mb = target.target_vram_mb;
    pb.projected_nextgen_frame_ms = target.projected_nextgen_frame_ms;
    pb.projected_nextgen_ram_mb = target.projected_nextgen_ram_mb;
    pb.projected_nextgen_vram_mb = target.projected_nextgen_vram_mb;

    if (res.avg_frame_ms > 0.0) {
        pb.ratio_vs_target_frame = pb.target_frame_ms / res.avg_frame_ms;
        pb.ratio_vs_projected_frame = pb.projected_nextgen_frame_ms / res.avg_frame_ms;
    }
    if (pb.target_ram_mb > 0.0) {
        pb.ram_ratio_vs_target = res.steady_rss_mb / pb.target_ram_mb;
    }
    if (pb.target_vram_mb > 0.0) {
        pb.vram_ratio_vs_target = res.steady_vram_mb / pb.target_vram_mb;
        pb.vram_driver_ratio_vs_target = res.steady_vram_driver_mb / pb.target_vram_mb;
    }
    if (pb.projected_nextgen_ram_mb > 0.0) {
        pb.ram_ratio_vs_projected = res.steady_rss_mb / pb.projected_nextgen_ram_mb;
    }
    if (pb.projected_nextgen_vram_mb > 0.0) {
        pb.vram_ratio_vs_projected = res.steady_vram_mb / pb.projected_nextgen_vram_mb;
    }

    pb.passes_speed_target = (pb.ratio_vs_target_frame >= 2.0) && (pb.ratio_vs_projected_frame >= 2.0);
    pb.passes_memory_target =
        (pb.ram_ratio_vs_target <= 0.5) && (pb.ram_ratio_vs_projected <= 0.5) &&
        (pb.vram_ratio_vs_target <= 0.5) && (pb.vram_ratio_vs_projected <= 0.5);

    res.passes_speed_target = pb.passes_speed_target;
    res.passes_memory_target = pb.passes_memory_target;

    MeasuredSameHostUe59& m = res.measured_same_host_ue59;
    m.same_host_hardware_match =
        (vendor_id == kMeasuredUe59HostVendorId && device_id == kMeasuredUe59HostDeviceId &&
         width == 1280u && height == 720u);
    m.engine_version = kMeasuredUe59EngineVersion;
    m.reference_host = kMeasuredUe59ReferenceHost;
    m.recorded_date = kMeasuredUe59RecordedDate;
    m.variant_label = ue59.variant_label ? ue59.variant_label : "";
    m.ue59_avg_frame_ms = ue59.ue59_avg_frame_ms;
    m.ue59_gpu_ms = ue59.ue59_gpu_ms;
    m.ue59_rss_mb = ue59.ue59_rss_mb;
    m.ue59_vram_mib = ue59.ue59_vram_mib;
    m.alt_variant_label = ue59.alt_variant_label ? ue59.alt_variant_label : "";
    m.ue59_alt_avg_frame_ms = ue59.ue59_alt_avg_frame_ms;

    if (m.same_host_hardware_match) {
        if (res.avg_frame_ms > 0.0 && m.ue59_avg_frame_ms > 0.0) {
            m.measured_speedup_vs_ue59 = m.ue59_avg_frame_ms / res.avg_frame_ms;
        }
        if (res.avg_frame_ms > 0.0 && m.ue59_alt_avg_frame_ms > 0.0) {
            m.measured_speedup_vs_ue59_alt = m.ue59_alt_avg_frame_ms / res.avg_frame_ms;
        }
        if (m.ue59_rss_mb > 0.0) {
            m.measured_ram_ratio_vs_ue59 = res.steady_rss_mb / m.ue59_rss_mb;
        }
        if (m.ue59_vram_mib > 0.0) {
            const double vram_for_ratio =
                (res.steady_vram_driver_mb > 0.0) ? res.steady_vram_driver_mb : res.steady_vram_mb;
            m.measured_vram_ratio_vs_ue59 = vram_for_ratio / m.ue59_vram_mib;
        }
    }
}

template <typename UpdateFn>
Result<SceneBenchResult> execute_workload(const BenchConfig& cfg,
                                          std::string name,
                                          std::string description,
                                          ecs::World& world,
                                          assets::AssetRegistry& assets,
                                          uint32_t mesh_instance_count,
                                          uint32_t physics_body_count,
                                          const PredefinedTargetBudgetSpec& target_budget,
                                          const MeasuredSameHostUe59Spec& measured_ue59,
                                          const GpuDeviceMeta& gpu_meta,
                                          render::Renderer& renderer,
                                          UpdateFn&& update_fn) {
    SceneBenchResult res{};
    res.name = std::move(name);
    res.description = std::move(description);
    res.entity_count = world.alive_count();
    res.mesh_instance_count = mesh_instance_count;
    res.physics_body_count = physics_body_count;
    res.warmup_frames = cfg.warmup;
    res.width = cfg.width;
    res.height = cfg.height;

    // Warmup phase (primes 2-frames-in-flight GPU timestamp ring + slab allocators + physics)
    for (uint32_t f = 0; f < cfg.warmup; ++f) {
        double phys_ms_unused = 0.0;
        update_fn(f, phys_ms_unused);
        auto r = renderer.render_world(world, assets);
        if (!r) {
            return std::unexpected(r.error());
        }
    }

    std::vector<double> frame_times_ms;
    frame_times_ms.reserve(cfg.frames);
    std::vector<double> cpu_times_ms;
    cpu_times_ms.reserve(cfg.frames);
    std::vector<double> gpu_times_ms;
    gpu_times_ms.reserve(cfg.frames);

    double sum_cpu_ms = 0.0;
    double sum_cpu_record_ms = 0.0;
    double sum_physics_ms = 0.0;

    double sum_gpu_ms = 0.0;
    double sum_gpu_cull_ms = 0.0;
    double sum_gpu_shadow_ms = 0.0;
    double sum_gpu_pbr_ms = 0.0;
    double sum_gpu_ssao_ms = 0.0;
    double sum_gpu_gi_ms = 0.0;
    double sum_gpu_bloom_ms = 0.0;
    double sum_gpu_taa_ms = 0.0;
    double sum_gpu_tonemap_ms = 0.0;
    uint64_t sum_main_draws = 0;
    uint64_t sum_shadow_draws = 0;
    uint64_t sum_meshlet_draws = 0;
    uint32_t gpu_sample_count = 0;

    double sum_rss_mb = 0.0;
    double max_peak_rss_mb = 0.0;

    double sum_vram_used_mb = 0.0;
    double max_vram_peak_mb = 0.0;
    double sum_vram_alloc_mb = 0.0;
    double sum_vram_driver_mb = 0.0;
    double max_vram_driver_mb = 0.0;
    double last_vram_budget_mb = 0.0;

    // Timed measurement loop: ZERO dump_ppm, ZERO vkQueueWaitIdle stalls!
    for (uint32_t f = 0; f < cfg.frames; ++f) {
        const auto t_frame_start = std::chrono::steady_clock::now();

        double frame_phys_ms = 0.0;
        update_fn(cfg.warmup + f, frame_phys_ms);
        const auto t_after_update = std::chrono::steady_clock::now();
        const double update_ms =
            std::chrono::duration<double, std::milli>(t_after_update - t_frame_start).count();

        auto r = renderer.render_world(world, assets);
        if (!r) {
            return std::unexpected(r.error());
        }

        const auto t_frame_end = std::chrono::steady_clock::now();
        const double wall_ms =
            std::chrono::duration<double, std::milli>(t_frame_end - t_frame_start).count();
        frame_times_ms.push_back(wall_ms);

        sum_cpu_record_ms += static_cast<double>(r->cpu_record_ms);
        sum_physics_ms += frame_phys_ms;
        const double frame_cpu_ms = std::min(wall_ms, update_ms + static_cast<double>(r->cpu_record_ms));
        sum_cpu_ms += frame_cpu_ms;
        cpu_times_ms.push_back(frame_cpu_ms);

        if (r->total_gpu_ms > 0.0f) {
            gpu_times_ms.push_back(static_cast<double>(r->total_gpu_ms));
            sum_gpu_ms += static_cast<double>(r->total_gpu_ms);
            sum_gpu_cull_ms += static_cast<double>(r->cull_ms);
            sum_gpu_shadow_ms += static_cast<double>(r->shadow_ms);
            sum_gpu_pbr_ms += static_cast<double>(r->pbr_ms);
            sum_gpu_ssao_ms += static_cast<double>(r->ssao_ms);
            sum_gpu_gi_ms += static_cast<double>(r->gi_ms);
            sum_gpu_bloom_ms += static_cast<double>(r->bloom_ms);
            sum_gpu_taa_ms += static_cast<double>(r->taa_ms);
            sum_gpu_tonemap_ms += static_cast<double>(r->tonemap_ms);
            sum_main_draws += r->main_visible_draws;
            sum_shadow_draws += r->shadow_visible_draws;
            sum_meshlet_draws += r->meshlet_visible_draws;
            ++gpu_sample_count;
        }

        // Sample RAM & VRAM every 15 frames (plus first & last frame) to avoid /proc read overhead
        if (f == 0 || f + 1 == cfg.frames || (f % 15u) == 0u) {
            const platform::ProcessMemoryStats pm = platform::query_process_memory();
            const double rss_mb = static_cast<double>(pm.rss_bytes) / kBytesPerMiB;
            const double peak_rss_mb = static_cast<double>(pm.peak_rss_bytes) / kBytesPerMiB;
            sum_rss_mb += rss_mb;
            max_peak_rss_mb = std::max(max_peak_rss_mb, std::max(rss_mb, peak_rss_mb));

            const rhi::VramStats vs = renderer.vram_stats();
            const double v_used = static_cast<double>(vs.tracked_used_bytes) / kBytesPerMiB;
            const double v_peak = static_cast<double>(vs.tracked_peak_bytes) / kBytesPerMiB;
            const double v_alloc = static_cast<double>(vs.tracked_allocated_bytes) / kBytesPerMiB;
            const double v_drv = static_cast<double>(vs.driver_usage_bytes) / kBytesPerMiB;
            const double v_bud = static_cast<double>(vs.driver_budget_bytes) / kBytesPerMiB;
            sum_vram_used_mb += v_used;
            max_vram_peak_mb = std::max(max_vram_peak_mb, v_peak);
            sum_vram_alloc_mb += v_alloc;
            sum_vram_driver_mb += v_drv;
            max_vram_driver_mb = std::max(max_vram_driver_mb, v_drv);
            last_vram_budget_mb = v_bud;
        }
    }

    // Outside timed loop: flush last frame for final GPU timestamp check if needed
    render::FrameStats flushed{};
    if (auto fl = renderer.flush_and_readback_stats(flushed); !fl) {
        return std::unexpected(fl.error());
    }
    if (gpu_sample_count == 0 && flushed.total_gpu_ms > 0.0f) {
        gpu_times_ms.push_back(static_cast<double>(flushed.total_gpu_ms));
        sum_gpu_ms = flushed.total_gpu_ms;
        sum_gpu_cull_ms = flushed.cull_ms;
        sum_gpu_shadow_ms = flushed.shadow_ms;
        sum_gpu_pbr_ms = flushed.pbr_ms;
        sum_gpu_ssao_ms = flushed.ssao_ms;
        sum_gpu_gi_ms = flushed.gi_ms;
        sum_gpu_bloom_ms = flushed.bloom_ms;
        sum_gpu_taa_ms = flushed.taa_ms;
        sum_gpu_tonemap_ms = flushed.tonemap_ms;
        sum_main_draws = flushed.main_visible_draws;
        sum_shadow_draws = flushed.shadow_visible_draws;
        sum_meshlet_draws = flushed.meshlet_visible_draws;
        gpu_sample_count = 1;
    }

    const uint32_t mem_samples = [&]() {
        uint32_t cnt = 0;
        for (uint32_t f = 0; f < cfg.frames; ++f) {
            if (f == 0 || f + 1 == cfg.frames || (f % 15u) == 0u) {
                ++cnt;
            }
        }
        return std::max<uint32_t>(cnt, 1u);
    }();

    if (frame_times_ms.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Benchmark measured zero frames"));
    }
    res.measured_frames = static_cast<uint32_t>(frame_times_ms.size());
    res.measured_gpu_frames = gpu_sample_count;
    const double n_frames = static_cast<double>(frame_times_ms.size());
    const double total_ms = std::accumulate(frame_times_ms.begin(), frame_times_ms.end(), 0.0);
    std::vector<double> sorted = frame_times_ms;
    std::sort(sorted.begin(), sorted.end());

    res.avg_frame_ms = total_ms / n_frames;
    res.min_frame_ms = sorted.front();
    res.max_frame_ms = sorted.back();
    res.p50_frame_ms = percentile_sorted(sorted, 0.50);
    res.p95_frame_ms = percentile_sorted(sorted, 0.95);
    res.p99_frame_ms = percentile_sorted(sorted, 0.99);
    res.fps = (res.avg_frame_ms > 0.0) ? (1000.0 / res.avg_frame_ms) : 0.0;

    res.cpu_ms = sum_cpu_ms / n_frames;
    if (!cpu_times_ms.empty()) {
        std::sort(cpu_times_ms.begin(), cpu_times_ms.end());
        res.p50_cpu_ms = percentile_sorted(cpu_times_ms, 0.50);
        res.p95_cpu_ms = percentile_sorted(cpu_times_ms, 0.95);
        res.p99_cpu_ms = percentile_sorted(cpu_times_ms, 0.99);
    }
    res.cpu_record_ms = sum_cpu_record_ms / n_frames;
    res.physics_ms = sum_physics_ms / n_frames;

    if (gpu_sample_count > 0) {
        const double g_cnt = static_cast<double>(gpu_sample_count);
        res.gpu_ms = sum_gpu_ms / g_cnt;
        if (!gpu_times_ms.empty()) {
            std::sort(gpu_times_ms.begin(), gpu_times_ms.end());
            res.p50_gpu_ms = percentile_sorted(gpu_times_ms, 0.50);
            res.p95_gpu_ms = percentile_sorted(gpu_times_ms, 0.95);
            res.p99_gpu_ms = percentile_sorted(gpu_times_ms, 0.99);
        }
        res.gpu_cull_ms = sum_gpu_cull_ms / g_cnt;
        res.gpu_shadow_ms = sum_gpu_shadow_ms / g_cnt;
        res.gpu_pbr_ms = sum_gpu_pbr_ms / g_cnt;
        res.gpu_ssao_ms = sum_gpu_ssao_ms / g_cnt;
        res.gpu_gi_ms = sum_gpu_gi_ms / g_cnt;
        res.gpu_bloom_ms = sum_gpu_bloom_ms / g_cnt;
        res.gpu_taa_ms = sum_gpu_taa_ms / g_cnt;
        res.gpu_tonemap_ms = sum_gpu_tonemap_ms / g_cnt;
        res.avg_main_draws = static_cast<uint32_t>(sum_main_draws / gpu_sample_count);
        res.avg_shadow_draws = static_cast<uint32_t>(sum_shadow_draws / gpu_sample_count);
        res.avg_meshlet_draws = static_cast<uint32_t>(sum_meshlet_draws / gpu_sample_count);
    }

    res.steady_rss_mb = sum_rss_mb / static_cast<double>(mem_samples);
    res.peak_rss_mb = max_peak_rss_mb;

    res.steady_vram_mb = sum_vram_used_mb / static_cast<double>(mem_samples);
    res.peak_vram_mb = max_vram_peak_mb;
    res.steady_vram_alloc_mb = sum_vram_alloc_mb / static_cast<double>(mem_samples);
    res.steady_vram_driver_mb = sum_vram_driver_mb / static_cast<double>(mem_samples);
    res.peak_vram_driver_mb = max_vram_driver_mb;
    res.vram_driver_budget_mb = last_vram_budget_mb;

    populate_reference_comparisons(
        res, target_budget, measured_ue59, gpu_meta.vendor_id, gpu_meta.device_id,
        cfg.width, cfg.height);
    return res;
}

render::RendererConfig make_renderer_config(const BenchConfig& cfg) {
    render::RendererConfig rcfg{};
    rcfg.headless = true;
    rcfg.width = cfg.width;
    rcfg.height = cfg.height;
    rcfg.enable_validation = false;
    rcfg.device_selection = cfg.device_selection;
    rcfg.shadow_map_size = 2048;
    rcfg.exposure = 1.0f;
    rcfg.shadow_ortho_half_extent = 45.0f;
    rcfg.shadow_bias = 0.0025f;
    rcfg.ambient_color = {0.10f, 0.13f, 0.18f};
    return rcfg;
}

GpuDeviceMeta capture_gpu_meta(const render::Renderer& renderer) {
    GpuDeviceMeta m{};
    const auto& props = renderer.context().device_properties();
    m.gpu_name = props.deviceName;
    m.vendor_id = props.vendorID;
    m.device_id = props.deviceID;
    m.device_index = renderer.context().selected_device_index();
    m.api_version = props.apiVersion;
    m.timestamp_period_ns = renderer.context().timestamp_period_ns();
    return m;
}

Result<SceneBenchResult> run_empty_scene(const BenchConfig& cfg, GpuDeviceMeta& out_meta) {
    SceneBenchResult out{};
    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto plane_id = assets.load_mesh("proc://plane");
        if (!plane_id) return std::unexpected(plane_id.error());

        spawn_camera(world, {0.0f, 6.0f, 15.0f}, {0.0f, 0.0f, 0.0f}, 60.0f, 500.0f);
        spawn_sun(world, {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f);
        spawn_mesh_entity(world, assets, *plane_id,
                          {0.0f, 0.0f, 0.0f}, Quat::identity(), {40.0f, 1.0f, 40.0f},
                          {0.35f, 0.38f, 0.42f, 1.0f}, 0.0f, 0.85f);

        ecs::propagate_transforms(world);

        render::Renderer renderer;
        if (auto st = renderer.init(make_renderer_config(cfg)); !st) {
            return std::unexpected(st.error());
        }
        out_meta = capture_gpu_meta(renderer);

        constexpr PredefinedTargetBudgetSpec kEmptyTarget{
            .target_frame_ms = 4.20,
            .target_ram_mb = 1650.0,
            .target_vram_mb = 820.0,
            .projected_nextgen_frame_ms = 3.00,
            .projected_nextgen_ram_mb = 1350.0,
            .projected_nextgen_vram_mb = 680.0
        };
        constexpr MeasuredSameHostUe59Spec kEmptyMeasuredUe59{
            .variant_label = "Matched Baseline PBR",
            .ue59_avg_frame_ms = 0.870,
            .ue59_gpu_ms = 0.344,
            .ue59_rss_mb = 3319.3,
            .ue59_vram_mib = 678.0,
            .alt_variant_label = "UE 5.9 Default (Lumen+VSM+TSR)",
            .ue59_alt_avg_frame_ms = 1.206
        };

        auto res = execute_workload(
            cfg,
            "empty",
            "Empty / Minimal Scene (1 floor plane, 1 sun light, 1 camera)",
            world, assets, 1u, 0u, kEmptyTarget, kEmptyMeasuredUe59, out_meta, renderer,
            [](uint32_t, double&) {});
        if (!res) {
            renderer.shutdown();
            return std::unexpected(res.error());
        }
        out = std::move(*res);
        renderer.shutdown();
    }
    out.live_bytes_after_teardown = MemoryTracker::total_live_bytes();
    return out;
}

Result<SceneBenchResult> run_dense_scene(const BenchConfig& cfg, GpuDeviceMeta& out_meta) {
    SceneBenchResult out{};
    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto cyl_id = assets.load_mesh("proc://cylinder");
        if (!plane_id) return std::unexpected(plane_id.error());
        if (!cube_id) return std::unexpected(cube_id.error());
        if (!sphere_id) return std::unexpected(sphere_id.error());
        if (!cyl_id) return std::unexpected(cyl_id.error());

        const uint64_t mesh_ids[3] = {*cube_id, *sphere_id, *cyl_id};

        spawn_camera(world, {0.0f, 16.0f, 28.0f}, {0.0f, 5.0f, -15.0f}, 60.0f, 500.0f);
        spawn_sun(world, {-0.45f, -1.0f, -0.35f}, {1.0f, 0.96f, 0.92f}, 3.6f);

        // Floor plane
        spawn_mesh_entity(world, assets, *plane_id,
                          {0.0f, -1.5f, -10.0f}, Quat::identity(), {140.0f, 1.0f, 140.0f},
                          {0.22f, 0.25f, 0.29f, 1.0f}, 0.1f, 0.8f);

        // 36 x 28 x 10 = 10,080 dynamic PBR mesh instances (+ 1 floor = 10,081 instances)
        // Spread across X[-63, 63], Y[0.5, 23], Z[-72, 42] so ~50% lie in main frustum and others
        // test shadow-only / full frustum culling in cull.comp.
        constexpr int kNx = 36;
        constexpr int kNz = 28;
        constexpr int kNy = 10;
        constexpr uint32_t kDynamicCount = static_cast<uint32_t>(kNx * kNz * kNy);

        Xoroshiro128Plus rng(0x57A70B3C4D10080ULL);
        uint32_t idx = 0;
        for (int iy = 0; iy < kNy; ++iy) {
            for (int iz = 0; iz < kNz; ++iz) {
                for (int ix = 0; ix < kNx; ++ix) {
                    const float x = (static_cast<float>(ix) - 0.5f * (kNx - 1)) * 3.6f;
                    const float z = -15.0f + (static_cast<float>(iz) - 0.5f * (kNz - 1)) * 4.2f;
                    const float y = 0.8f + static_cast<float>(iy) * 2.4f;

                    const Float3 p{x, y, z};
                    const float s = rng.range_f32(0.55f, 1.15f);
                    const Float4 albedo{
                        rng.range_f32(0.15f, 0.95f),
                        rng.range_f32(0.15f, 0.95f),
                        rng.range_f32(0.15f, 0.95f),
                        1.0f
                    };
                    const float metallic = (idx % 3 == 0) ? rng.range_f32(0.65f, 0.95f)
                                                          : rng.range_f32(0.0f, 0.25f);
                    const float roughness = rng.range_f32(0.15f, 0.85f);
                    const float emissive = (idx % 37 == 0) ? 1.5f : 0.0f;

                    const uint64_t mid = mesh_ids[idx % 3];
                    const ecs::Entity e = spawn_mesh_entity(
                        world, assets, mid, p, Quat::identity(), {s, s, s},
                        albedo, metallic, roughness, emissive);

                    BenchOrbitTag tag{};
                    tag.base_pos = Vec3(p);
                    tag.phase = rng.range_f32(0.0f, kTwoPi);
                    tag.spin_speed = rng.range_f32(0.6f, 2.2f);
                    tag.orbit_amp = rng.range_f32(0.15f, 0.45f);
                    world.add_component(e, tag);
                    ++idx;
                }
            }
        }

        ecs::propagate_transforms(world);

        render::Renderer renderer;
        if (auto st = renderer.init(make_renderer_config(cfg)); !st) {
            return std::unexpected(st.error());
        }
        out_meta = capture_gpu_meta(renderer);

        constexpr PredefinedTargetBudgetSpec kDenseTarget{
            .target_frame_ms = 18.50,
            .target_ram_mb = 2850.0,
            .target_vram_mb = 1550.0,
            .projected_nextgen_frame_ms = 12.00,
            .projected_nextgen_ram_mb = 2200.0,
            .projected_nextgen_vram_mb = 1200.0
        };
        constexpr MeasuredSameHostUe59Spec kDenseMeasuredUe59{
            .variant_label = "10,081 Individual Components (1:1)",
            .ue59_avg_frame_ms = 13.497,
            .ue59_gpu_ms = 1.501,
            .ue59_rss_mb = 3608.5,
            .ue59_vram_mib = 750.0,
            .alt_variant_label = "Batched ISM (3 ISMs)",
            .ue59_alt_avg_frame_ms = 1.273
        };

        auto res = execute_workload(
            cfg,
            "dense",
            "High-Density Multi-Object PBR Scene (10,081 mesh instances, dynamic transforms, GPU culling + shadows + PBR + ACES)",
            world, assets, kDynamicCount + 1u, 0u, kDenseTarget, kDenseMeasuredUe59, out_meta, renderer,
            [&](uint32_t frame_idx, double&) {
                const float t = static_cast<float>(frame_idx) * (1.0f / 60.0f);
                world.each_chunk<ecs::TransformComponent, BenchOrbitTag>(
                    [t](std::span<ecs::Entity>,
                        std::span<ecs::TransformComponent> tfs,
                        std::span<const BenchOrbitTag> tags) {
                        for (size_t i = 0; i < tfs.size(); ++i) {
                            const BenchOrbitTag& tag = tags[i];
                            const float ang = tag.phase + t * tag.spin_speed;
                            tfs[i].position = Float3{
                                tag.base_pos.x + std::cos(ang) * tag.orbit_amp,
                                tag.base_pos.y + std::sin(ang) * tag.orbit_amp,
                                tag.base_pos.z
                            };
                            tfs[i].rotation = Quat::from_euler_xyz(ang * 0.5f, ang, 0.0f);
                            tfs[i].dirty = true;
                        }
                    });
                ecs::propagate_transforms(world);
            });
        if (!res) {
            renderer.shutdown();
            return std::unexpected(res.error());
        }
        out = std::move(*res);
        renderer.shutdown();
    }
    out.live_bytes_after_teardown = MemoryTracker::total_live_bytes();
    return out;
}

Result<SceneBenchResult> run_physics_scene(const BenchConfig& cfg, GpuDeviceMeta& out_meta) {
    SceneBenchResult out{};
    {
        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(0.0f, -9.81f, 0.0f));

        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto capsule_id = assets.load_mesh("proc://capsule");
        if (!plane_id) return std::unexpected(plane_id.error());
        if (!cube_id) return std::unexpected(cube_id.error());
        if (!sphere_id) return std::unexpected(sphere_id.error());
        if (!capsule_id) return std::unexpected(capsule_id.error());

        spawn_camera(world, {0.0f, 22.0f, 44.0f}, {0.0f, 2.0f, 0.0f}, 60.0f, 500.0f);
        spawn_sun(world, {-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f);

        // Static ground plane + visual floor
        {
            ecs::Entity floor = spawn_mesh_entity(
                world, assets, *plane_id,
                {0.0f, 0.0f, 0.0f}, Quat::identity(), {76.0f, 1.0f, 52.0f},
                {0.28f, 0.30f, 0.34f, 1.0f}, 0.0f, 0.85f);
            ecs::RigidBodyDescComponent rb;
            rb.type = ecs::BodyType::Static;
            rb.mass = 0.0f;
            rb.restitution = 0.1f;
            rb.friction = 0.7f;
            world.add_component(floor, rb);

            ecs::ColliderDescComponent col;
            col.shape = ecs::ShapeType::Plane;
            col.plane_normal = {0.0f, 1.0f, 0.0f};
            col.plane_offset = 0.0f;
            world.add_component(floor, col);
        }

        // 4 static arena containment walls (72m x 48m interior)
        struct WallDef { Float3 pos; Float3 scale; };
        const WallDef walls[4] = {
            {{  0.0f, 5.0f, -24.5f}, {74.0f, 10.0f, 1.0f}},
            {{  0.0f, 5.0f,  24.5f}, {74.0f, 10.0f, 1.0f}},
            {{-36.5f, 5.0f,   0.0f}, { 1.0f, 10.0f, 48.0f}},
            {{ 36.5f, 5.0f,   0.0f}, { 1.0f, 10.0f, 48.0f}},
        };
        for (const WallDef& w : walls) {
            ecs::Entity wall = spawn_mesh_entity(
                world, assets, *cube_id,
                w.pos, Quat::identity(), w.scale,
                {0.38f, 0.42f, 0.48f, 1.0f}, 0.2f, 0.65f);
            ecs::RigidBodyDescComponent rb;
            rb.type = ecs::BodyType::Static;
            rb.mass = 0.0f;
            rb.restitution = 0.2f;
            rb.friction = 0.6f;
            world.add_component(wall, rb);

            ecs::ColliderDescComponent col;
            col.shape = ecs::ShapeType::Box;
            col.half_extents = {w.scale.x * 0.5f, w.scale.y * 0.5f, w.scale.z * 0.5f};
            world.add_component(wall, col);
        }

        // 32 x 16 x 4 = 2,048 dynamic rigid bodies (1,024 boxes + 512 spheres + 512 capsules)
        // Arranged across a 72m x 48m bounded arena: box columns stack 4-high while spheres
        // and capsules fall, collide, roll, and settle into sleeping islands.
        constexpr int kGx = 32;
        constexpr int kGz = 16;
        constexpr int kGy = 4;
        constexpr uint32_t kDynamicBodies = static_cast<uint32_t>(kGx * kGz * kGy);
        constexpr uint32_t kTotalBodies = kDynamicBodies + 5u;

        Xoroshiro128Plus rng(0x94151C502048ULL);
        for (int iy = 0; iy < kGy; ++iy) {
            for (int iz = 0; iz < kGz; ++iz) {
                for (int ix = 0; ix < kGx; ++ix) {
                    const uint32_t col_kind = static_cast<uint32_t>((ix + iz) % 4);
                    // Columns 0 & 1 are 4-high box stacks; column 2 is spheres; column 3 is capsules
                    const uint32_t kind = (col_kind <= 1u) ? 0u : (col_kind == 2u ? 1u : 2u);

                    const float x = (static_cast<float>(ix) - 0.5f * (kGx - 1)) * 2.15f + rng.range_f32(-0.04f, 0.04f);
                    const float z = (static_cast<float>(iz) - 0.5f * (kGz - 1)) * 2.60f + rng.range_f32(-0.04f, 0.04f);
                    const float y_step = (kind == 0u) ? 0.95f : 1.15f;
                    const float y = 0.9f + static_cast<float>(iy) * y_step;

                    const Quat rot = (kind == 0u)
                        ? Quat::from_euler_xyz(0.0f, rng.range_f32(-0.12f, 0.12f), 0.0f)
                        : Quat::from_euler_xyz(
                              rng.range_f32(-0.15f, 0.15f),
                              rng.range_f32(0.0f, kTwoPi),
                              rng.range_f32(-0.15f, 0.15f));

                    uint64_t mid = *cube_id;
                    Float3 scale{0.8f, 0.8f, 0.8f};
                    ecs::ColliderDescComponent col;
                    if (kind == 0u) {
                        mid = *cube_id;
                        scale = {0.8f, 0.8f, 0.8f};
                        col.shape = ecs::ShapeType::Box;
                        col.half_extents = {0.4f, 0.4f, 0.4f};
                    } else if (kind == 1u) {
                        mid = *sphere_id;
                        scale = {0.8f, 0.8f, 0.8f};
                        col.shape = ecs::ShapeType::Sphere;
                        col.radius = 0.4f;
                    } else {
                        mid = *capsule_id;
                        scale = {0.64f, 0.64f, 0.64f};
                        col.shape = ecs::ShapeType::Capsule;
                        col.radius = 0.32f;
                        col.half_height = 0.32f;
                    }

                    const Float4 albedo{
                        rng.range_f32(0.20f, 0.95f),
                        rng.range_f32(0.20f, 0.95f),
                        rng.range_f32(0.20f, 0.95f),
                        1.0f
                    };
                    const ecs::Entity e = spawn_mesh_entity(
                        world, assets, mid, {x, y, z}, rot, scale,
                        albedo,
                        (kind == 1u) ? 0.75f : 0.1f,
                        rng.range_f32(0.25f, 0.75f));

                    ecs::RigidBodyDescComponent rb;
                    rb.type = ecs::BodyType::Dynamic;
                    rb.mass = 1.0f;
                    rb.restitution = 0.08f;
                    rb.friction = 0.75f;
                    rb.linear_damping = 0.18f;
                    rb.angular_damping = 0.30f;
                    rb.linear_velocity = {rng.range_f32(-0.12f, 0.12f), 0.0f, rng.range_f32(-0.12f, 0.12f)};
                    world.add_component(e, rb);
                    world.add_component(e, col);
                }
            }
        }

        ecs::propagate_transforms(world);
        physics.sync_from_ecs(world);

        render::Renderer renderer;
        if (auto st = renderer.init(make_renderer_config(cfg)); !st) {
            return std::unexpected(st.error());
        }
        out_meta = capture_gpu_meta(renderer);

        constexpr PredefinedTargetBudgetSpec kPhysicsTarget{
            .target_frame_ms = 24.00,
            .target_ram_mb = 2550.0,
            .target_vram_mb = 1280.0,
            .projected_nextgen_frame_ms = 16.00,
            .projected_nextgen_ram_mb = 2000.0,
            .projected_nextgen_vram_mb = 1020.0
        };
        constexpr MeasuredSameHostUe59Spec kPhysicsMeasuredUe59{
            .variant_label = "2,048 Chaos Bodies (60 Hz)",
            .ue59_avg_frame_ms = 9.333,
            .ue59_gpu_ms = 0.803,
            .ue59_rss_mb = 3460.5,
            .ue59_vram_mib = 742.7,
            .alt_variant_label = "",
            .ue59_alt_avg_frame_ms = 0.0
        };

        auto res = execute_workload(
            cfg,
            "physics",
            "Physics + Render Stress Scene (2,048 dynamic rigid bodies + 5 static arena colliders + PBR rendering)",
            world, assets, kTotalBodies, kTotalBodies, kPhysicsTarget, kPhysicsMeasuredUe59, out_meta, renderer,
            [&](uint32_t frame_idx, double& out_phys_ms) {
                const auto p0 = std::chrono::steady_clock::now();
                // Periodically re-drop 64 bodies across the arena so continuous
                // collisions and sleeping-island wake cycles remain active throughout the run.
                if (frame_idx > 0 && (frame_idx % 90u) == 0u) {
                    uint32_t n = 0;
                    world.each<ecs::RigidBodyDescComponent>(
                        [&](ecs::Entity, ecs::RigidBodyDescComponent& rb) {
                            if (rb.type == ecs::BodyType::Dynamic && (n % 32u) == ((frame_idx / 90u) % 32u)) {
                                rb.linear_velocity = {0.0f, 5.5f, 0.0f};
                            }
                            ++n;
                        });
                }
                physics.sync_from_ecs(world);
                physics.step(physics::PhysicsWorld::kFixedTimestep);
                physics.sync_to_ecs(world);
                ecs::propagate_transforms(world);
                const auto p1 = std::chrono::steady_clock::now();
                out_phys_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
            });
        if (!res) {
            renderer.shutdown();
            return std::unexpected(res.error());
        }
        out = std::move(*res);
        renderer.shutdown();
        physics.clear();
        world.clear();
        assets.clear();
    }
    out.live_bytes_after_teardown = MemoryTracker::total_live_bytes();
    return out;
}

animation::SkinnedMeshAsset make_bench_skinned_asset() {
    animation::SkinnedMeshAsset asset{};
    asset.rest_mesh = assets::make_capsule_mesh(0.35f, 0.7f, 12, 6);

    animation::Joint root{};
    root.name = "Root";
    root.parent_index = -1;
    root.rest_pos = {0.0f, -0.5f, 0.0f};
    root.inverse_bind_matrix = Mat4::trs(Vec3(0.0f, 0.5f, 0.0f), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));

    animation::Joint upper{};
    upper.name = "Upper";
    upper.parent_index = 0;
    upper.rest_pos = {0.0f, 1.0f, 0.0f};
    upper.inverse_bind_matrix = Mat4::trs(Vec3(0.0f, -0.5f, 0.0f), Quat::identity(), Vec3(1.0f, 1.0f, 1.0f));

    asset.skeleton.name = "BenchRig";
    asset.skeleton.joints.push_back(std::move(root));
    asset.skeleton.joints.push_back(std::move(upper));

    asset.skinned_vertices.reserve(asset.rest_mesh.vertices.size());
    for (const auto& pv : asset.rest_mesh.vertices) {
        animation::SkinnedVertex sv{};
        sv.base = pv;
        const float t = std::clamp((pv.pos[1] + 0.7f) / 1.4f, 0.0f, 1.0f);
        sv.joints[0] = 0;
        sv.joints[1] = 1;
        sv.weights[0] = 1.0f - t;
        sv.weights[1] = t;
        asset.skinned_vertices.push_back(sv);
    }

    animation::AnimationClip clip{};
    clip.name = "Sway";
    clip.duration_sec = 2.0f;
    animation::JointTrack tr{};
    tr.joint_index = 1;
    tr.rotations.push_back({0.0f, Quat::identity()});
    tr.rotations.push_back({0.5f, Quat::from_axis_angle(Vec3::unit_z(), 0.45f)});
    tr.rotations.push_back({1.0f, Quat::identity()});
    tr.rotations.push_back({1.5f, Quat::from_axis_angle(Vec3::unit_z(), -0.45f)});
    tr.rotations.push_back({2.0f, Quat::identity()});
    clip.tracks.push_back(std::move(tr));
    clip.sort_and_finalize();
    asset.clips.push_back(std::move(clip));
    return asset;
}

Result<SceneBenchResult> run_nextgen_scene(const BenchConfig& cfg, GpuDeviceMeta& out_meta) {
    SceneBenchResult out{};
    {
        ecs::World world;
        assets::AssetRegistry assets;
        physics::PhysicsWorld physics;
        physics.set_gravity(Vec3(0.0f, -9.81f, 0.0f));
        platform::InputSystem input;

        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto torus_id = assets.load_mesh("proc://torus");
        if (!plane_id) return std::unexpected(plane_id.error());
        if (!cube_id) return std::unexpected(cube_id.error());
        if (!sphere_id) return std::unexpected(sphere_id.error());
        if (!torus_id) return std::unexpected(torus_id.error());

        auto checker_tex = assets.load_texture("tex://checker", {}, true);
        auto brick_norm = assets.load_texture("tex://brick_normal", {}, false);
        auto grid_orm = assets.load_texture("tex://grid_orm", {}, false);
        if (!checker_tex) return std::unexpected(checker_tex.error());
        if (!brick_norm) return std::unexpected(brick_norm.error());
        if (!grid_orm) return std::unexpected(grid_orm.error());

        const ecs::Entity cam = spawn_camera(
            world, {0.0f, 14.0f, 26.0f}, {0.0f, 2.0f, -8.0f}, 60.0f, 500.0f);
        world.add_component(cam, ecs::AudioListenerComponent{});
        spawn_sun(world, {-0.45f, -1.0f, -0.35f}, {1.0f, 0.96f, 0.90f}, 3.8f);

        // Textured floor plane
        {
            const ecs::Entity floor = spawn_mesh_entity(
                world, assets, *plane_id,
                {0.0f, -1.0f, -8.0f}, Quat::identity(), {120.0f, 1.0f, 120.0f},
                {0.85f, 0.85f, 0.88f, 1.0f}, 0.25f, 0.45f);
            if (auto* mc = world.get<ecs::MaterialComponent>(floor)) {
                mc->albedo_tex_id = *checker_tex;
                mc->normal_tex_id = *brick_norm;
                mc->orm_tex_id = *grid_orm;
            }
        }

        // 24 x 16 x 3 = 1,152 multi-LOD textured PBR instances spanning near/mid/far depths
        const uint64_t mesh_ids[3] = {*cube_id, *sphere_id, *torus_id};
        Xoroshiro128Plus rng(0x4E45585447454EULL);
        uint32_t mesh_instances = 1u;
        constexpr int kNx = 24;
        constexpr int kNz = 16;
        constexpr int kNy = 3;
        for (int iy = 0; iy < kNy; ++iy) {
            for (int iz = 0; iz < kNz; ++iz) {
                for (int ix = 0; ix < kNx; ++ix) {
                    const float x = (static_cast<float>(ix) - 0.5f * (kNx - 1)) * 3.2f;
                    const float z = -12.0f + (static_cast<float>(iz) - 0.5f * (kNz - 1)) * 3.6f;
                    const float y = 0.6f + static_cast<float>(iy) * 2.2f;
                    const float s = rng.range_f32(0.55f, 1.05f);
                    const uint32_t idx = static_cast<uint32_t>((iy * kNz + iz) * kNx + ix);
                    const ecs::Entity e = spawn_mesh_entity(
                        world, assets, mesh_ids[idx % 3],
                        {x, y, z}, Quat::identity(), {s, s, s},
                        {rng.range_f32(0.3f, 0.95f), rng.range_f32(0.3f, 0.95f), rng.range_f32(0.3f, 0.95f), 1.0f},
                        (idx % 2 == 0) ? 0.75f : 0.15f,
                        rng.range_f32(0.12f, 0.65f),
                        (idx % 29 == 0) ? 2.2f : 0.0f);
                    if (auto* mc = world.get<ecs::MaterialComponent>(e)) {
                        if ((idx % 3) == 0) mc->albedo_tex_id = *checker_tex;
                        if ((idx % 2) == 0) mc->normal_tex_id = *brick_norm;
                        mc->orm_tex_id = *grid_orm;
                    }
                    ++mesh_instances;
                }
            }
        }

        // ScriptSystem + 32 scripted dynamic entities
        scripting::ScriptSystem scripts;
        auto scr_id_res = scripts.load_script(
            "bench_nextgen_orbit",
            "let t = 0.0\n"
            "on_update {\n"
            "  t += dt\n"
            "  add_pos(0.0, 0.15 * dt, 0.0)\n"
            "}\n");
        if (!scr_id_res) return std::unexpected(scr_id_res.error());
        const uint64_t scr_id = *scr_id_res;

        for (uint32_t i = 0; i < 32; ++i) {
            const float x = (static_cast<float>(i % 8u) - 3.5f) * 2.8f;
            const float z = -4.0f + static_cast<float>(i / 8u) * 3.0f;
            const ecs::Entity e = spawn_mesh_entity(
                world, assets, *sphere_id,
                {x, 1.5f, z}, Quat::identity(), {0.7f, 0.7f, 0.7f},
                {0.25f, 0.85f, 0.95f, 1.0f}, 0.85f, 0.18f, 1.4f);
            if (auto st = scripts.bind_entity(world, e, scr_id); !st) {
                return std::unexpected(st.error());
            }
            ++mesh_instances;
        }

        // AudioSystem (headless) + 16 spatial 3D audio sources
        audio::AudioSystem audio;
        if (auto st = audio.init(audio::AudioConfig{.headless = true}); !st) {
            return std::unexpected(st.error());
        }
        auto sine_clip = audio.load_clip("audio://sine/220");
        auto pulse_clip = audio.load_clip("audio://pulse/110");
        if (!sine_clip) return std::unexpected(sine_clip.error());
        if (!pulse_clip) return std::unexpected(pulse_clip.error());

        for (uint32_t i = 0; i < 16; ++i) {
            const ecs::Entity e = world.create_entity();
            ecs::TransformComponent tf{};
            tf.position = {(static_cast<float>(i % 4u) - 1.5f) * 6.0f, 1.5f, -6.0f + static_cast<float>(i / 4u) * 4.0f};
            tf.dirty = true;
            world.add_component(e, tf);

            ecs::AudioSourceComponent asc{};
            asc.clip_id = (i & 1u) ? *pulse_clip : *sine_clip;
            asc.volume = 0.25f;
            asc.min_distance = 1.5f;
            asc.max_distance = 45.0f;
            asc.looping = true;
            asc.spatial = true;
            asc.playing = true;
            world.add_component(e, asc);
        }

        // Renderer with full Next-Gen stack enabled
        render::Renderer renderer;
        render::RendererConfig rcfg = make_renderer_config(cfg);
        rcfg.enable_nextgen_defaults();
        if (auto st = renderer.init(rcfg); !st) {
            audio.shutdown();
            scripts.clear();
            return std::unexpected(st.error());
        }
        out_meta = capture_gpu_meta(renderer);

        // AnimationSystem + 16 GPU-skinned entities
        animation::AnimationSystem anim;
        if (auto st = anim.init(renderer); !st) {
            renderer.shutdown();
            audio.shutdown();
            scripts.clear();
            return std::unexpected(st.error());
        }
        const uint64_t skel_id = anim.register_skinned_asset(
            "proc://bench_skinned_capsule", make_bench_skinned_asset(), &assets);
        const assets::MeshData* skel_mesh = assets.get_mesh(skel_id);

        for (uint32_t i = 0; i < 16; ++i) {
            const ecs::Entity e = spawn_mesh_entity(
                world, assets, skel_id,
                {(static_cast<float>(i % 8u) - 3.5f) * 2.4f, 0.5f, 3.0f + static_cast<float>(i / 8u) * 2.5f},
                Quat::identity(), {1.0f, 1.0f, 1.0f},
                {0.92f, 0.45f, 0.22f, 1.0f}, 0.35f, 0.32f);
            if (auto* mr = world.get<ecs::MeshRendererComponent>(e); mr && skel_mesh) {
                mr->bounds_min = skel_mesh->aabb_min;
                mr->bounds_max = skel_mesh->aabb_max;
            }
            ecs::SkinnedMeshComponent sk{};
            sk.skeleton_asset_id = skel_id;
            sk.active_clip_index = 0;
            sk.time_sec = static_cast<float>(i) * 0.125f;
            sk.speed = 1.0f;
            sk.playing = true;
            sk.looping = true;
            world.add_component(e, sk);
            ++mesh_instances;
        }
        anim.register_with_renderer(renderer, &world);

        ecs::propagate_transforms(world);

        constexpr PredefinedTargetBudgetSpec kNextGenTarget{
            .target_frame_ms = 28.00,
            .target_ram_mb = 3400.0,
            .target_vram_mb = 2100.0,
            .projected_nextgen_frame_ms = 18.00,
            .projected_nextgen_ram_mb = 2600.0,
            .projected_nextgen_vram_mb = 1650.0
        };
        constexpr MeasuredSameHostUe59Spec kNextGenMeasuredUe59{
            .variant_label = "Full Stack (Lumen+VSM+TSR+Skin+Audio)",
            .ue59_avg_frame_ms = 1.701,
            .ue59_gpu_ms = 1.539,
            .ue59_rss_mb = 3387.7,
            .ue59_vram_mib = 1273.0,
            .alt_variant_label = "",
            .ue59_alt_avg_frame_ms = 0.0
        };

        std::vector<float> audio_mix_buf(256u * 2u, 0.0f);
        constexpr float kDt = 1.0f / 60.0f;

        auto res = execute_workload(
            cfg,
            "nextgen",
            "Phase 2 Next-Gen Full Stack (bindless PBR textures + meshlet LODs + GI/SSR + SSAO + bloom + TAA + GPU skinning + 3D spatial audio + scripting)",
            world, assets, mesh_instances, 0u, kNextGenTarget, kNextGenMeasuredUe59, out_meta, renderer,
            [&](uint32_t, double&) {
                input.begin_frame();
                scripts.update(world, physics, input, &audio, kDt);
                anim.update(world, kDt);
                ecs::propagate_transforms(world);
                audio.update(world, kDt);
                audio.render_frames(audio_mix_buf, 256u);
            });
        if (!res) {
            anim.detach_renderer();
            anim.shutdown();
            renderer.shutdown();
            audio.shutdown();
            scripts.clear();
            return std::unexpected(res.error());
        }
        out = std::move(*res);

        anim.detach_renderer();
        anim.shutdown();
        renderer.shutdown();
        audio.shutdown();
        scripts.clear();
        physics.clear();
        world.clear();
        assets.clear();
    }
    out.live_bytes_after_teardown = MemoryTracker::total_live_bytes();
    return out;
}

} // namespace

Result<BenchSuiteResult> run_benchmarks(const BenchConfig& config) {
    if (config.frames == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Benchmark frames must be > 0"));
    }
    if (config.width == 0 || config.height == 0) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Benchmark resolution must be non-zero"));
    }

    const bool do_empty = (config.scene == "all" || config.scene == "empty");
    const bool do_dense = (config.scene == "all" || config.scene == "dense");
    const bool do_physics = (config.scene == "all" || config.scene == "physics");
    const bool do_nextgen = (config.scene == "all" || config.scene == "nextgen");
    if (!do_empty && !do_dense && !do_physics && !do_nextgen) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            "Unknown benchmark scene '" + config.scene + "' (expected empty|dense|physics|nextgen|all)"));
    }

    BenchSuiteResult suite{};
    suite.config = config;
    suite.backend = "vulkan";
    GpuDeviceMeta gpu_meta{};

    auto append_scene = [&](Result<SceneBenchResult> r) -> Status {
        if (!r) return std::unexpected(r.error());
        if (r->live_bytes_after_teardown != 0ULL) {
            suite.all_teardowns_clean = false;
        }
        if (!r->passes_speed_target || !r->passes_memory_target) {
            suite.all_targets_met = false;
        }
        suite.scenes.push_back(std::move(*r));
        return {};
    };

    if (do_empty) {
        if (auto st = append_scene(run_empty_scene(config, gpu_meta)); !st) {
            return std::unexpected(st.error());
        }
    }
    if (do_dense) {
        if (auto st = append_scene(run_dense_scene(config, gpu_meta)); !st) {
            return std::unexpected(st.error());
        }
    }
    if (do_physics) {
        if (auto st = append_scene(run_physics_scene(config, gpu_meta)); !st) {
            return std::unexpected(st.error());
        }
    }
    if (do_nextgen) {
        if (auto st = append_scene(run_nextgen_scene(config, gpu_meta)); !st) {
            return std::unexpected(st.error());
        }
    }

    suite.gpu_name = std::move(gpu_meta.gpu_name);
    suite.gpu_vendor_id = gpu_meta.vendor_id;
    suite.gpu_device_id = gpu_meta.device_id;
    suite.gpu_device_index = gpu_meta.device_index;
    suite.vulkan_api_version = gpu_meta.api_version;
    suite.timestamp_period_ns = gpu_meta.timestamp_period_ns;

    return suite;
}

core::HardwareFingerprint make_bench_hardware_fingerprint(const BenchSuiteResult& result) {
    return core::make_host_hardware_fingerprint(
        result.backend.empty() ? "vulkan" : result.backend,
        result.gpu_vendor_id,
        result.gpu_device_id,
        result.gpu_name);
}

std::vector<core::PerfBudgetSample> make_bench_budget_samples(const BenchSuiteResult& result) {
    std::vector<core::PerfBudgetSample> samples;
    samples.reserve(result.scenes.size());
    for (const SceneBenchResult& s : result.scenes) {
        core::PerfBudgetSample item{};
        item.scene = s.name;
        item.measured_frames = s.measured_frames;
        item.measured_gpu_frames = s.measured_gpu_frames;
        item.avg_frame_ms = s.avg_frame_ms;
        item.p50_frame_ms = s.p50_frame_ms;
        item.p95_frame_ms = s.p95_frame_ms;
        item.p99_frame_ms = s.p99_frame_ms;
        item.avg_cpu_ms = s.cpu_ms;
        item.p50_cpu_ms = s.p50_cpu_ms;
        item.p95_cpu_ms = s.p95_cpu_ms;
        item.p99_cpu_ms = s.p99_cpu_ms;
        item.avg_gpu_ms = s.gpu_ms;
        item.p50_gpu_ms = s.p50_gpu_ms;
        item.p95_gpu_ms = s.p95_gpu_ms;
        item.p99_gpu_ms = s.p99_gpu_ms;
        item.peak_ram_mib = s.peak_rss_mb;
        item.peak_vram_mib = s.peak_vram_mb;
        item.draw_calls = s.avg_main_draws + s.avg_shadow_draws;
        item.live_bytes_after_teardown = s.live_bytes_after_teardown;
        samples.push_back(std::move(item));
    }
    return samples;
}

std::string format_bench_json(const BenchSuiteResult& result,
                              const core::PerfBudgetReport* budget_report) {
    using stratum::scene::JsonValue;

    const core::HardwareFingerprint fp = make_bench_hardware_fingerprint(result);

    JsonValue root = JsonValue::make_object();
    root.set("engine", "Stratum");
    root.set("gpu_name", result.gpu_name);
    root.set("gpu_vendor_id", result.gpu_vendor_id);
    root.set("gpu_vendor_id_hex", core::format_hex_u32(result.gpu_vendor_id));
    root.set("gpu_device_id", result.gpu_device_id);
    root.set("gpu_device_id_hex", core::format_hex_u32(result.gpu_device_id));
    root.set("gpu_device_index", result.gpu_device_index);
    root.set("backend", fp.backend);
    root.set("cpu_arch", fp.cpu_arch);
    root.set("build_type", fp.build_type);
    root.set("vulkan_api_version", result.vulkan_api_version);
    root.set("timestamp_period_ns", result.timestamp_period_ns);
    root.set("all_teardowns_clean", result.all_teardowns_clean);
    root.set("all_targets_met", result.all_targets_met);

    JsonValue cfg = JsonValue::make_object();
    cfg.set("scene", result.config.scene);
    cfg.set("frames", result.config.frames);
    cfg.set("warmup", result.config.warmup);
    cfg.set("width", result.config.width);
    cfg.set("height", result.config.height);
    if (!result.config.device_selection.is_empty()) {
        cfg.set("gpu_selector", result.config.device_selection.describe());
    }
    root.set("config", std::move(cfg));

    JsonValue scenes_arr = JsonValue::make_array();
    for (const SceneBenchResult& s : result.scenes) {
        JsonValue sj = JsonValue::make_object();
        sj.set("name", s.name);
        sj.set("description", s.description);
        sj.set("entity_count", s.entity_count);
        sj.set("mesh_instance_count", s.mesh_instance_count);
        sj.set("physics_body_count", s.physics_body_count);
        sj.set("warmup_frames", s.warmup_frames);
        sj.set("measured_frames", s.measured_frames);
        sj.set("measured_gpu_frames", s.measured_gpu_frames);
        sj.set("width", s.width);
        sj.set("height", s.height);

        sj.set("avg_frame_ms", s.avg_frame_ms);
        sj.set("p50_frame_ms", s.p50_frame_ms);
        sj.set("p95_frame_ms", s.p95_frame_ms);
        sj.set("p99_frame_ms", s.p99_frame_ms);
        sj.set("min_frame_ms", s.min_frame_ms);
        sj.set("max_frame_ms", s.max_frame_ms);
        sj.set("fps", s.fps);

        sj.set("cpu_ms", s.cpu_ms);
        sj.set("p50_cpu_ms", s.p50_cpu_ms);
        sj.set("p95_cpu_ms", s.p95_cpu_ms);
        sj.set("p99_cpu_ms", s.p99_cpu_ms);
        sj.set("cpu_record_ms", s.cpu_record_ms);
        sj.set("physics_ms", s.physics_ms);
        sj.set("gpu_ms", s.gpu_ms);
        sj.set("p50_gpu_ms", s.p50_gpu_ms);
        sj.set("p95_gpu_ms", s.p95_gpu_ms);
        sj.set("p99_gpu_ms", s.p99_gpu_ms);
        sj.set("gpu_cull_ms", s.gpu_cull_ms);
        sj.set("gpu_shadow_ms", s.gpu_shadow_ms);
        sj.set("gpu_pbr_ms", s.gpu_pbr_ms);
        sj.set("gpu_ssao_ms", s.gpu_ssao_ms);
        sj.set("gpu_gi_ms", s.gpu_gi_ms);
        sj.set("gpu_bloom_ms", s.gpu_bloom_ms);
        sj.set("gpu_taa_ms", s.gpu_taa_ms);
        sj.set("gpu_tonemap_ms", s.gpu_tonemap_ms);
        sj.set("avg_main_draws", s.avg_main_draws);
        sj.set("avg_shadow_draws", s.avg_shadow_draws);
        sj.set("avg_meshlet_draws", s.avg_meshlet_draws);

        sj.set("steady_rss_mb", s.steady_rss_mb);
        sj.set("peak_rss_mb", s.peak_rss_mb);
        sj.set("steady_vram_mb", s.steady_vram_mb);
        sj.set("peak_vram_mb", s.peak_vram_mb);
        sj.set("steady_vram_tracked_used_mb", s.steady_vram_mb);
        sj.set("peak_vram_tracked_mb", s.peak_vram_mb);
        sj.set("steady_vram_tracked_alloc_mb", s.steady_vram_alloc_mb);
        sj.set("steady_vram_driver_mb", s.steady_vram_driver_mb);
        sj.set("peak_vram_driver_mb", s.peak_vram_driver_mb);
        sj.set("vram_driver_budget_mb", s.vram_driver_budget_mb);
        sj.set("live_bytes_after_teardown", s.live_bytes_after_teardown);

        {
            const PredefinedTargetBudget& pb = s.predefined_target_budget;
            JsonValue ptb = JsonValue::make_object();
            ptb.set("is_measured", false);
            ptb.set("label", "Predefined Synthetic Target Budget (NOT a measured UE 5.9 comparison)");
            ptb.set("target_frame_ms", pb.target_frame_ms);
            ptb.set("target_ram_mb", pb.target_ram_mb);
            ptb.set("target_vram_mb", pb.target_vram_mb);
            ptb.set("projected_nextgen_frame_ms", pb.projected_nextgen_frame_ms);
            ptb.set("projected_nextgen_ram_mb", pb.projected_nextgen_ram_mb);
            ptb.set("projected_nextgen_vram_mb", pb.projected_nextgen_vram_mb);
            ptb.set("ratio_vs_target_frame", pb.ratio_vs_target_frame);
            ptb.set("ratio_vs_projected_frame", pb.ratio_vs_projected_frame);
            ptb.set("ram_ratio_vs_target", pb.ram_ratio_vs_target);
            ptb.set("vram_ratio_vs_target", pb.vram_ratio_vs_target);
            ptb.set("vram_driver_ratio_vs_target", pb.vram_driver_ratio_vs_target);
            ptb.set("ram_ratio_vs_projected", pb.ram_ratio_vs_projected);
            ptb.set("vram_ratio_vs_projected", pb.vram_ratio_vs_projected);
            ptb.set("passes_speed_target", pb.passes_speed_target);
            ptb.set("passes_memory_target", pb.passes_memory_target);
            sj.set("predefined_target_budget", std::move(ptb));
        }

        {
            const MeasuredSameHostUe59& m = s.measured_same_host_ue59;
            JsonValue mj = JsonValue::make_object();
            mj.set("is_measured", true);
            mj.set("same_host_hardware_match", m.same_host_hardware_match);
            mj.set("engine_version", m.engine_version);
            mj.set("reference_host", m.reference_host);
            mj.set("recorded_date", m.recorded_date);
            mj.set("variant_label", m.variant_label);
            mj.set("ue59_avg_frame_ms", m.ue59_avg_frame_ms);
            mj.set("ue59_gpu_ms", m.ue59_gpu_ms);
            mj.set("ue59_rss_mb", m.ue59_rss_mb);
            mj.set("ue59_vram_mib", m.ue59_vram_mib);
            if (!m.alt_variant_label.empty()) {
                mj.set("alt_variant_label", m.alt_variant_label);
                mj.set("ue59_alt_avg_frame_ms", m.ue59_alt_avg_frame_ms);
            }
            if (m.same_host_hardware_match) {
                mj.set("measured_speedup_vs_ue59", m.measured_speedup_vs_ue59);
                if (m.measured_speedup_vs_ue59_alt > 0.0) {
                    mj.set("measured_speedup_vs_ue59_alt", m.measured_speedup_vs_ue59_alt);
                }
                mj.set("measured_ram_ratio_vs_ue59", m.measured_ram_ratio_vs_ue59);
                mj.set("measured_vram_ratio_vs_ue59", m.measured_vram_ratio_vs_ue59);
            }
            sj.set("measured_same_host_ue59", std::move(mj));
        }

        {
            JsonValue cmp = JsonValue::make_object();
            cmp.set("source", "predefined_target_budget");
            cmp.set("is_measured_ue59", false);
            cmp.set("passes_speed_target", s.passes_speed_target);
            cmp.set("passes_memory_target", s.passes_memory_target);
            sj.set("comparison", std::move(cmp));
        }

        scenes_arr.push_back(std::move(sj));
    }
    root.set("scenes", std::move(scenes_arr));

    if (budget_report != nullptr) {
        if (auto parsed_br = stratum::scene::parse_json(
                core::format_perf_budget_report_json(*budget_report))) {
            root.set("hardware_budget", std::move(*parsed_br));
        }
    }

    return stratum::scene::dump_json(root, 2);
}

std::string format_bench_summary(const BenchSuiteResult& result) {
    std::ostringstream out;
    out << std::format(
        "=== Stratum Benchmark Suite ===\n"
        "GPU[{}]: {} ({}:{}) | Resolution: {}x{} | Warmup: {} | Measured Frames: {}\n\n",
        result.gpu_device_index,
        result.gpu_name.empty() ? "Unknown" : result.gpu_name,
        core::format_hex_u32(result.gpu_vendor_id),
        core::format_hex_u32(result.gpu_device_id),
        result.config.width, result.config.height,
        result.config.warmup, result.config.frames);

    out << std::format(
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8} {:>9} {:>9} {:>9} {:>10} {:>10}\n",
        "Scene", "Avg(ms)", "P50(ms)", "P95(ms)", "P99(ms)", "FPS",
        "CPU(ms)", "GPU(ms)", "RSS(MB)", "PkRSS", "VRAM(MB)", "PkVRAM", "DrvVRAM");
    out << std::string(126, '-') << '\n';

    for (const SceneBenchResult& s : result.scenes) {
        out << std::format(
            "{:<10} {:>9.3f} {:>9.3f} {:>9.3f} {:>9.3f} {:>9.1f} {:>8.3f} {:>8.3f} {:>9.2f} {:>9.2f} {:>9.2f} {:>10.2f} {:>10.2f}\n",
            s.name, s.avg_frame_ms, s.p50_frame_ms, s.p95_frame_ms, s.p99_frame_ms,
            s.fps, s.cpu_ms, s.gpu_ms,
            s.steady_rss_mb, s.peak_rss_mb,
            s.steady_vram_mb, s.peak_vram_mb, s.steady_vram_driver_mb);
    }

    out << "\n=== Predefined Synthetic Target Budget Reference (Non-Measured Thresholds) ===\n";
    out << std::format(
        "{:<10} {:>11} {:>11} {:>10} {:>10} {:>10} {:>10} {:>8}\n",
        "Scene", "Ratio/Tgt", "Ratio/Proj", "RAM/Tgt", "RAM/Proj", "VRM/Tgt", "VRM/Proj", "Status");
    out << std::string(88, '-') << '\n';

    for (const SceneBenchResult& s : result.scenes) {
        const PredefinedTargetBudget& pb = s.predefined_target_budget;
        const bool ok = pb.passes_speed_target && pb.passes_memory_target && (s.live_bytes_after_teardown == 0ULL);
        out << std::format(
            "{:<10} {:>10.2f}x {:>10.2f}x {:>9.3f}x {:>9.3f}x {:>9.3f}x {:>9.3f}x {:>8}\n",
            s.name,
            pb.ratio_vs_target_frame, pb.ratio_vs_projected_frame,
            pb.ram_ratio_vs_target, pb.ram_ratio_vs_projected,
            pb.vram_ratio_vs_target, pb.vram_ratio_vs_projected,
            ok ? "PASS" : "FAIL");
    }

    const bool same_host =
        !result.scenes.empty() && result.scenes[0].measured_same_host_ue59.same_host_hardware_match;
    out << "\n=== Measured Same-Host Base UE 5.9.0-preview-2 Reference (" << kMeasuredUe59RecordedDate << ") ===\n";
    if (!same_host) {
        out << "Note: Active GPU/resolution (" << (result.gpu_name.empty() ? "Unknown" : result.gpu_name)
            << ", " << result.config.width << "x" << result.config.height
            << ") differs from the 1280x720 UE 5.9 reference host (" << kMeasuredUe59ReferenceHost
            << "); cross-GPU/cross-resolution speedup ratios are intentionally omitted.\n";
    } else {
        out << std::format(
            "{:<10} {:>11} {:>11} {:>10} {:>10} {:>10}  {}\n",
            "Scene", "Stratum", "UE5.9(ms)", "Speedup", "RAM/UE5.9", "VRM/UE5.9", "UE 5.9 Variant");
        out << std::string(96, '-') << '\n';
        for (const SceneBenchResult& s : result.scenes) {
            const MeasuredSameHostUe59& m = s.measured_same_host_ue59;
            out << std::format(
                "{:<10} {:>9.3f}ms {:>9.3f}ms {:>9.2f}x {:>9.3f}x {:>9.3f}x  {}\n",
                s.name,
                s.avg_frame_ms,
                m.ue59_avg_frame_ms,
                m.measured_speedup_vs_ue59,
                m.measured_ram_ratio_vs_ue59,
                m.measured_vram_ratio_vs_ue59,
                m.variant_label);
            if (!m.alt_variant_label.empty() && m.ue59_alt_avg_frame_ms > 0.0) {
                out << std::format(
                    "{:<10} {:>9.3f}ms {:>9.3f}ms {:>9.2f}x {:>10} {:>10}  {}\n",
                    "",
                    s.avg_frame_ms,
                    m.ue59_alt_avg_frame_ms,
                    m.measured_speedup_vs_ue59_alt,
                    "-", "-",
                    m.alt_variant_label);
            }
        }
    }

    out << std::format(
        "\nTeardown MemoryTracker check: {} | Predefined target thresholds: {}\n",
        result.all_teardowns_clean ? "CLEAN (0 live bytes)" : "LEAK DETECTED",
        result.all_targets_met ? "ALL PASS" : "NOT MET (use --check-budget for hardware-specific gates)");
    return out.str();
}

} // namespace stratum::bench
