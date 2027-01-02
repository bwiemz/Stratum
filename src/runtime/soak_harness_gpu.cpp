#include "stratum/runtime/soak_harness.hpp"
#include "soak_harness_internal.hpp"

#include "stratum/animation/animation_system.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/runtime/engine_runtime.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace stratum::runtime {

namespace {

constexpr double kMiBGpu = 1024.0 * 1024.0;

bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

} // namespace

Result<GameplaySoakReport> run_gameplay_soak_gpu(const GameplaySoakConfig& config,
                                                 GameplaySoakHooks hooks) {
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
    uint64_t post_teardown_vvl_errors = 0ULL;
    uint64_t post_teardown_sync_errors = 0ULL;
    std::string gpu_device_name;

    {
        bool gpu_is_software = false;
        EngineRuntime rt;
        RuntimeConfig rcfg{};
        rcfg.headless = true;
        rcfg.enable_renderer = true;
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.width = std::max(64u, config.render_width);
        rcfg.height = std::max(64u, config.render_height);
        rcfg.enable_audio = config.enable_particles_audio;
        rcfg.headless_audio = true;
        rcfg.enable_animation = config.enable_motion_matching_ik;
        rcfg.enable_ai = config.enable_ai_combat;
        rcfg.enable_scripts = false;
        rcfg.enable_particles = config.enable_particles_audio;
        rcfg.enable_cloth_hair = false;
        rcfg.enable_ui = false;
        rcfg.enable_job_system = false;
        rcfg.auto_step_character_controllers = false;
        rcfg.auto_step_crowd = false;
        rcfg.defer_input_begin_frame = true;

        // Honor explicit GPU selector, device index, or STRATUM_VK_DEVICE environment variable
        if (!config.gpu_selector.empty()) {
            auto parsed = rhi::parse_vk_device_selection(config.gpu_selector);
            if (!parsed) {
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(parsed.error());
            }
            rcfg.device_selection = *parsed;
        } else if (config.gpu_device_index >= 0) {
            auto parsed = rhi::parse_vk_device_selection(std::to_string(config.gpu_device_index));
            if (!parsed) {
                if (hooks.on_shutdown) hooks.on_shutdown();
                return std::unexpected(parsed.error());
            }
            rcfg.device_selection = *parsed;
        }

        if (env_flag_enabled("STRATUM_REQUIRE_VK_VALIDATION")) {
            rcfg.enable_validation = true;
            rcfg.require_validation = true;
        }
        if (env_flag_enabled("STRATUM_VK_SYNC_VALIDATION")) {
            rcfg.enable_validation = true;
            rcfg.enable_sync_validation = true;
        }

        if (auto ist = rt.init(rcfg); !ist) {
            if (hooks.on_shutdown) hooks.on_shutdown();
            return std::unexpected(ist.error());
        }

        if (rt.renderer().is_initialized() && rt.renderer().context().is_initialized()) {
            gpu_device_name = rt.renderer().context().device_properties().deviceName;
            gpu_is_software = rt.renderer().context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        }

        detail::GameplaySoakSessionAdapters adapters{};
        adapters.effective_backend = rt.renderer().is_initialized()
            ? std::string(rt.renderer().active_backend_name())
            : std::string("vulkan");
        adapters.gpu_enabled = true;
        adapters.gpu_is_software = gpu_is_software;

        adapters.load_base_scene = [&](const std::filesystem::path& sp) -> Status {
            return rt.load_scene_transactional(sp, SceneTransitionMode::ReplaceWorld);
        };
        adapters.attach_partition = [&](const std::filesystem::path& mp,
                                        const WorldStreamerConfig& wcfg) -> Status {
            return rt.attach_world_partition(mp, wcfg);
        };
        adapters.detach_partition = [&]() { rt.detach_world_partition(); };
        adapters.capture_save = [&]() { return rt.capture_save_data({}); };
        adapters.apply_save = [&](const scene::SaveGameData& s) { return rt.apply_save_data(s); };
        adapters.on_assets_evicted = [&](const assets::AssetRegistry& reg) {
            if (rt.renderer().is_initialized()) {
                (void)rt.renderer().defer_evict_unused_textures(reg);
                (void)rt.renderer().defer_evict_unused_meshes(reg);
                (void)rt.renderer().flush_deferred_evictions(false);
            }
        };
        adapters.render_tick = [&](SimulationSession& s, uint64_t /*tick*/) -> Status {
            if (!rt.renderer().is_initialized()) return {};
            if (config.enable_particles_audio) {
                rt.renderer().set_particle_step_params(
                    1u, config.fixed_dt, s.physics().gravity(), &s.particles());
            }
            auto fres = rt.renderer().render_world(s.world(), s.assets());
            if (!fres) return std::unexpected(fres.error());
            (void)rt.renderer().flush_deferred_evictions(false);
            rt.renderer().sync_residency_gpu_usage(s.assets());
            return {};
        };
        adapters.last_gpu_frame_ms = [&]() -> double {
            return rt.renderer().is_initialized()
                ? static_cast<double>(rt.renderer().last_frame_stats().total_gpu_ms) : 0.0;
        };
        adapters.query_gpu_telemetry = [&]() -> GpuSoakTelemetry {
            GpuSoakTelemetry gt{};
            gt.gpu_device_name = gpu_device_name;
            if (!rt.renderer().is_initialized()) return gt;
            render::FrameStats fs{};
            (void)rt.flush_and_readback_stats(fs);
            (void)rt.renderer().flush_deferred_evictions(true);
            const rhi::VramStats vs = rt.renderer().vram_stats();
            gt.vram_used_mib = static_cast<double>(vs.tracked_used_bytes) / kMiBGpu;
            gt.vram_fragmentation_pct = rt.renderer().gpu_fragmentation_pct();
            gt.gpu_slab_count = rt.renderer().gpu_slab_count();
            uint32_t pools = rt.renderer().descriptor_pool_count();
            if (const auto* anim = rt.animation(); anim && anim->gpu_skinning().is_initialized()) {
                pools += anim->gpu_skinning().descriptor_pool_count();
            }
            gt.gpu_descriptor_pool_count = pools;
            if (rt.renderer().context().is_initialized()) {
                gt.vvl_error_count = rt.renderer().context().validation_error_count();
                gt.vvl_sync_error_count = rt.renderer().context().validation_sync_error_count();
            }
            return gt;
        };

        auto exec_res = detail::execute_gameplay_soak_loop(
            rt.sim_session(), config, ws, hooks, adapters);

        // Flush GPU and tear down cleanly, then inspect post-teardown validation counts
        rt.shutdown();
        const auto vrep = rt.renderer().context().validation_report();
        post_teardown_vvl_errors = vrep.error_count;
        post_teardown_sync_errors = vrep.sync_error_count;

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
        report.samples, report.warmup_ticks, leaked, true, config.max_rss_drift_mib);
    report.drift.max_ecs_generation = saved_max_gen;
    report.drift.physics_generation_wraps = saved_phys_wraps;
    report.drift.total_ecs_recycled = std::max(report.drift.total_ecs_recycled, saved_ecs_recycled);

    if (report.gpu_device_name.empty()) {
        report.gpu_device_name = gpu_device_name;
    }
    report.vvl_error_count = std::max(report.vvl_error_count, post_teardown_vvl_errors);
    report.vvl_sync_error_count = std::max(report.vvl_sync_error_count, post_teardown_sync_errors);
    if (!report.samples.empty()) {
        report.vvl_error_count = std::max(report.vvl_error_count, report.samples.back().vvl_error_count);
        report.vvl_sync_error_count = std::max(report.vvl_sync_error_count, report.samples.back().vvl_sync_error_count);
    }

    evaluate_gameplay_soak_gates(report, config);
    return report;
}

} // namespace stratum::runtime
