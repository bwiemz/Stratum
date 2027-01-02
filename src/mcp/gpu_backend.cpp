#include "stratum/mcp/gpu_backend.hpp"

#include "stratum/assets/mesh.hpp"
#include "stratum/core/profiler.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/ui/ui_renderer.hpp"

#include <chrono>
#include <cmath>
#include <vector>

namespace stratum::mcp {

namespace {

Quat make_look_at_quat(Float3 pos, Float3 target) noexcept {
    Vec3 fwd = Vec3(target) - Vec3(pos);
    const float len = fwd.length();
    if (len <= 1e-6f) {
        return Quat::identity();
    }
    fwd = fwd * (1.0f / len);
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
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
    return normalize(q);
}

class CameraOverrideGuard {
public:
    CameraOverrideGuard(ecs::World& world) noexcept : world_(world) {}

    ~CameraOverrideGuard() noexcept {
        if (temp_cam_.is_valid() && world_.is_alive(temp_cam_)) {
            world_.destroy_entity(temp_cam_);
        }
        for (const auto& [e, prev_primary] : saved_primaries_) {
            if (auto* cam = world_.get<ecs::CameraComponent>(e)) {
                cam->primary = prev_primary;
            }
        }
        ecs::propagate_transforms(world_);
    }

    Result<std::string> apply(const scene::SceneDocument& doc, const RenderCaptureRequest& req) {
        // Save all existing camera primary flags
        world_.each<ecs::CameraComponent>([&](ecs::Entity e, ecs::CameraComponent& c) {
            saved_primaries_.emplace_back(e, c.primary);
        });

        if (req.has_custom_pose) {
            for (const auto& [e, _] : saved_primaries_) {
                if (auto* c = world_.get<ecs::CameraComponent>(e)) c->primary = false;
            }
            temp_cam_ = world_.create_entity();
            ecs::TransformComponent tf{};
            tf.position = req.pos;
            tf.rotation = make_look_at_quat(req.pos, req.look_at);
            tf.dirty = true;
            world_.add_component(temp_cam_, tf);
            world_.add_component(temp_cam_, ecs::CameraComponent{req.fov, req.near_z, req.far_z, true});
            ecs::propagate_transforms(world_);
            return "<custom>";
        }

        if (!req.camera_name.empty()) {
            // Find matching camera entity by NameComponent
            ecs::Entity found = ecs::Entity::null();
            world_.each<ecs::CameraComponent>([&](ecs::Entity e, ecs::CameraComponent&) {
                if (const auto* nc = world_.get<ecs::NameComponent>(e); nc && nc->name == req.camera_name) {
                    found = e;
                }
            });
            if (found.is_valid()) {
                for (const auto& [e, _] : saved_primaries_) {
                    if (auto* c = world_.get<ecs::CameraComponent>(e)) c->primary = (e == found);
                }
                ecs::propagate_transforms(world_);
                return req.camera_name;
            }
            // Fallback: check SceneDocument cameras in case camera wasn't instantiated yet
            for (const auto& sc : doc.cameras) {
                if (sc.name == req.camera_name) {
                    for (const auto& [e, _] : saved_primaries_) {
                        if (auto* c = world_.get<ecs::CameraComponent>(e)) c->primary = false;
                    }
                    temp_cam_ = world_.create_entity();
                    ecs::TransformComponent tf{};
                    tf.position = sc.pos;
                    tf.rotation = make_look_at_quat(sc.pos, sc.look_at);
                    tf.dirty = true;
                    world_.add_component(temp_cam_, tf);
                    world_.add_component(temp_cam_, ecs::CameraComponent{sc.fov, sc.near_z, sc.far_z, true});
                    ecs::propagate_transforms(world_);
                    return sc.name;
                }
            }
            return std::unexpected(make_error(ErrorCode::NotFound,
                                              "Camera not found: " + req.camera_name));
        }

        // Ensure at least one camera exists so capture never fails on an empty scene
        if (saved_primaries_.empty()) {
            temp_cam_ = world_.create_entity();
            ecs::TransformComponent tf{};
            tf.position = {0.0f, 3.0f, 8.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 0.0f, 0.0f});
            tf.dirty = true;
            world_.add_component(temp_cam_, tf);
            world_.add_component(temp_cam_, ecs::CameraComponent{60.0f, 0.1f, 500.0f, true});
            ecs::propagate_transforms(world_);
            return "<default>";
        }

        for (const auto& [e, was_primary] : saved_primaries_) {
            if (was_primary) {
                if (const auto* nc = world_.get<ecs::NameComponent>(e)) {
                    return nc->name;
                }
                return "PrimaryCamera";
            }
        }
        // Fallback when cameras exist in the world but none had primary=true
        const ecs::Entity first_cam = saved_primaries_.front().first;
        if (auto* c = world_.get<ecs::CameraComponent>(first_cam)) {
            c->primary = true;
        }
        if (const auto* nc = world_.get<ecs::NameComponent>(first_cam)) {
            return nc->name;
        }
        return "PrimaryCamera";
    }

private:
    ecs::World& world_;
    std::vector<std::pair<ecs::Entity, bool>> saved_primaries_;
    ecs::Entity temp_cam_ = ecs::Entity::null();
};

bool scene_uses_advanced_lighting(const scene::SceneDocument& doc, const ecs::World& world) noexcept {
    bool adv = doc.settings.fog_density > 0.0f ||
               !doc.settings.sky_hdr.empty() ||
               std::abs(doc.settings.ibl_intensity - 1.0f) > 1e-5f;
    if (!adv) {
        world.each<ecs::PointLightComponent>([&](ecs::Entity, const ecs::PointLightComponent&) { adv = true; });
    }
    if (!adv) {
        world.each<ecs::SpotLightComponent>([&](ecs::Entity, const ecs::SpotLightComponent&) { adv = true; });
    }
    if (!adv) {
        world.each<ecs::AreaLightComponent>([&](ecs::Entity, const ecs::AreaLightComponent&) { adv = true; });
    }
    if (!adv) {
        world.each<ecs::EnvironmentComponent>([&](ecs::Entity, const ecs::EnvironmentComponent& env) {
            if (env.fog_density > 0.0f || !env.sky_hdr_uri.empty() || std::abs(env.ibl_intensity - 1.0f) > 1e-5f) {
                adv = true;
            }
        });
    }
    if (!adv) {
        world.each<ecs::MaterialComponent>([&](ecs::Entity, const ecs::MaterialComponent& mc) {
            if (mc.clearcoat > 0.0f || mc.sheen > 0.0f || mc.subsurface > 0.0f ||
                mc.alpha_mode != static_cast<uint8_t>(ecs::AlphaMode::Opaque)) {
                adv = true;
            }
        });
    }
    return adv;
}

class VulkanMcpBackend final : public IMcpGpuBackend {
public:
    Result<RenderCaptureResponse> capture_render(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        const RenderCaptureRequest& req) override {
        if (req.out_path.empty()) {
            return std::unexpected(make_error(ErrorCode::InvalidArgument, "render.capture requires 'out_path'"));
        }
        const uint32_t w = std::clamp(req.width, 16u, 4096u);
        const uint32_t h = std::clamp(req.height, 16u, 4096u);

        CameraOverrideGuard cam_guard(world);
        auto cam_res = cam_guard.apply(doc, req);
        if (!cam_res) {
            return std::unexpected(cam_res.error());
        }
        const std::string camera_used = std::move(*cam_res);

        const bool auto_adv = scene_uses_advanced_lighting(doc, world);
        render::RendererConfig rcfg = req.nextgen
            ? render::RendererConfig::nextgen_defaults()
            : render::RendererConfig{};
        if (req.nextgen || auto_adv) {
            rcfg.enable_advanced_lighting = true;
        }
        rcfg.headless = true;
        rcfg.width = w;
        rcfg.height = h;
        rcfg.enable_validation = false;
        rcfg.enable_taa = false; // Deterministic static capture

        render::Renderer renderer;
        if (auto st = renderer.init(rcfg); !st) {
            return std::unexpected(st.error());
        }

        const rhi::DebugViewMode prev_view_mode = renderer.debug_view_mode();
        renderer.set_debug_view_mode(req.debug_view);

        editor::DebugDrawBatch debug_batch{};
        uint32_t debug_overlay_lines = 0u;
        if (req.debug_overlays != editor::DebugOverlayFlags::None) {
            editor::DebugOverlayContext dctx{};
            dctx.world = &world;
            dctx.physics = req.debug_physics;
            dctx.navmesh = req.debug_navmesh;
            dctx.crowd = req.debug_crowd;
            dctx.ai_system = req.debug_ai;
            dctx.ddgi_config = &renderer.config().ddgi_config;
            dctx.ddgi_active = renderer.ddgi_gpu_stats().active;
            dctx.world_streamer = req.debug_world_streamer;
            debug_batch.populate(req.debug_overlays, dctx);
            debug_overlay_lines = static_cast<uint32_t>(debug_batch.total_line_count());
            renderer.set_debug_lines(debug_batch.depth_vertices(), debug_batch.xray_vertices());
        }

        ui::UiRenderer ui_ren;
        uint32_t ov_handle = 0u;
        bool has_ui_overlay = false;
        struct UiOverlayBind {
            ui::UiRenderer* ren;
            const ui::UiDrawList* dl;
            uint32_t frame;
        } ui_bind{&ui_ren, nullptr, 0u};

        if (ui_ctx && ui_ctx->is_initialized()) {
            ui_ctx->layout_and_build(w, h);
            if (!ui_ctx->draw_list().empty()) {
                auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer.context());
                if (auto st = ui_ren.init(vk_ctx, ui_ctx->font()); !st) {
                    renderer.shutdown();
                    return std::unexpected(st.error());
                }
                if (auto st = ui_ren.prepare_textures(ui_ctx->draw_list(), &assets); !st) {
                    ui_ren.shutdown();
                    renderer.shutdown();
                    return std::unexpected(st.error());
                }
                ui_bind.dl = &ui_ctx->draw_list();
                ov_handle = renderer.add_overlay_callback(
                    [](const render::OverlayRenderContext& ctx, void* ud) {
                        auto* b = static_cast<UiOverlayBind*>(ud);
                        if (b && b->ren && b->dl) {
                            (void)b->ren->render(ctx, *b->dl, b->frame++);
                        }
                    },
                    &ui_bind, 0);
                has_ui_overlay = (ov_handle != 0u);
            }
        }

        const uint32_t warmup_frames = req.nextgen ? 2u : 1u;
        Status render_st{};
        for (uint32_t f = 0; f < warmup_frames; ++f) {
            auto rres = renderer.render_world(world, assets);
            if (!rres) {
                render_st = std::unexpected(rres.error());
                break;
            }
        }
        if (render_st) {
            if (req.out_path.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(req.out_path.parent_path(), ec);
            }
            render_st = renderer.dump_ppm(req.out_path);
        }

        if (ov_handle != 0u) {
            renderer.remove_overlay_callback(ov_handle);
        }
        renderer.clear_debug_lines();
        renderer.set_debug_view_mode(prev_view_mode);
        debug_batch.release_memory();
        ui_ren.shutdown();
        renderer.shutdown();

        if (!render_st) {
            return std::unexpected(render_st.error());
        }

        RenderCaptureResponse resp{};
        resp.output_path = req.out_path;
        resp.width = w;
        resp.height = h;
        resp.camera_used = camera_used;
        resp.debug_view_used = std::string(rhi::debug_view_mode_name(req.debug_view));
        resp.debug_overlay_lines = debug_overlay_lines;
        resp.has_ui_overlay = has_ui_overlay;

        if (!req.reference_path.empty()) {
            auto cmp = test::compare_ppm(req.out_path, req.reference_path);
            if (!cmp) {
                return std::unexpected(cmp.error());
            }
            resp.has_diff = true;
            resp.dimensions_match = cmp->dimensions_match;
            resp.ssim = cmp->ssim;
            resp.psnr_db = cmp->psnr_db;
            resp.mae = cmp->mae;
            resp.max_channel_diff = cmp->max_channel_diff;

            if (!req.diff_out_path.empty() && cmp->dimensions_match) {
                auto a_img = test::load_ppm(req.out_path);
                auto r_img = test::load_ppm(req.reference_path);
                if (a_img && r_img) {
                    (void)test::write_diff_ppm(req.diff_out_path, *a_img, *r_img);
                }
            }
        }

        return resp;
    }

    Result<GpuProfileSample> profile_frames(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        uint32_t frames,
        uint32_t width,
        uint32_t height,
        bool nextgen) override {
        const uint32_t w = std::clamp(width, 16u, 4096u);
        const uint32_t h = std::clamp(height, 16u, 4096u);
        const uint32_t n = std::clamp(frames, 1u, 300u);

        // Ensure at least one camera exists even on empty scenes (restored cleanly on exit).
        CameraOverrideGuard cam_guard(world);
        RenderCaptureRequest def_req{};
        if (auto cam_st = cam_guard.apply(doc, def_req); !cam_st) {
            return std::unexpected(cam_st.error());
        }

        const bool auto_adv = scene_uses_advanced_lighting(doc, world);
        render::RendererConfig rcfg = nextgen
            ? render::RendererConfig::nextgen_defaults()
            : render::RendererConfig{};
        if (nextgen || auto_adv) {
            rcfg.enable_advanced_lighting = true;
        }
        rcfg.headless = true;
        rcfg.width = w;
        rcfg.height = h;
        rcfg.enable_validation = false;

        render::Renderer renderer;
        if (auto st = renderer.init(rcfg); !st) {
            return std::unexpected(st.error());
        }

        ui::UiRenderer ui_ren;
        uint32_t ov_handle = 0u;
        struct UiOverlayBind {
            ui::UiRenderer* ren;
            const ui::UiDrawList* dl;
            uint32_t frame;
        } ui_bind{&ui_ren, nullptr, 0u};

        if (ui_ctx && ui_ctx->is_initialized()) {
            ui_ctx->layout_and_build(w, h);
            if (!ui_ctx->draw_list().empty()) {
                auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer.context());
                if (ui_ren.init(vk_ctx, ui_ctx->font()) &&
                    ui_ren.prepare_textures(ui_ctx->draw_list(), &assets)) {
                    ui_bind.dl = &ui_ctx->draw_list();
                    ov_handle = renderer.add_overlay_callback(
                        [](const render::OverlayRenderContext& ctx, void* ud) {
                            auto* b = static_cast<UiOverlayBind*>(ud);
                            if (b && b->ren && b->dl) {
                                (void)b->ren->render(ctx, *b->dl, b->frame++);
                            }
                        },
                        &ui_bind, 0);
                }
            }
        }

        auto pct_sorted = [](const std::vector<double>& sorted, double p) noexcept -> double {
            if (sorted.empty()) return 0.0;
            if (sorted.size() == 1u) return sorted[0];
            const double idx = p * static_cast<double>(sorted.size() - 1u);
            const size_t lo = static_cast<size_t>(std::floor(idx));
            const size_t hi = std::min(lo + 1u, sorted.size() - 1u);
            const double frac = idx - static_cast<double>(lo);
            return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
        };

        std::vector<double> frame_times_ms;
        frame_times_ms.reserve(n);
        std::vector<double> gpu_times_ms;
        gpu_times_ms.reserve(n);
        std::vector<double> cpu_times_ms;
        cpu_times_ms.reserve(n);
        double sum_cpu_ms = 0.0;

        const auto t0 = std::chrono::steady_clock::now();
        render::FrameStats last_stats{};
        const bool prof_on = core::Profiler::is_enabled();
        for (uint32_t i = 0; i < n; ++i) {
            const auto f0 = std::chrono::steady_clock::now();
            if (prof_on) core::Profiler::begin_frame();
            {
                STRATUM_PROFILE_CAT("McpProfileFrame", "mcp");
                auto rres = renderer.render_world(world, assets);
                if (!rres) {
                    if (prof_on) core::Profiler::end_frame();
                    if (ov_handle != 0u) renderer.remove_overlay_callback(ov_handle);
                    ui_ren.shutdown();
                    renderer.shutdown();
                    return std::unexpected(rres.error());
                }
                last_stats = *rres;
            }
            if (prof_on) core::Profiler::end_frame();
            const auto f1 = std::chrono::steady_clock::now();
            const double fms = std::chrono::duration<double, std::milli>(f1 - f0).count();
            frame_times_ms.push_back(fms);
            const double cpu_ms = std::min(fms, static_cast<double>(last_stats.cpu_record_ms));
            cpu_times_ms.push_back(cpu_ms);
            sum_cpu_ms += cpu_ms;
            if (last_stats.total_gpu_ms > 0.0f) {
                gpu_times_ms.push_back(static_cast<double>(last_stats.total_gpu_ms));
            }
        }
        (void)renderer.flush_and_readback_stats(last_stats);
        if (gpu_times_ms.empty() && last_stats.total_gpu_ms > 0.0f) {
            gpu_times_ms.push_back(static_cast<double>(last_stats.total_gpu_ms));
        }
        renderer.sync_residency_gpu_usage(assets);
        const auto t1 = std::chrono::steady_clock::now();

        const auto& dev_props = renderer.context().device_properties();
        const uint32_t dev_vendor_id = dev_props.vendorID;
        const uint32_t dev_device_id = dev_props.deviceID;
        const std::string dev_name = dev_props.deviceName;

        const rhi::VramStats vram = renderer.vram_stats();
        const rhi::PipelineCacheStats pc_stats = renderer.pipeline_cache_stats();
        const rhi::PipelineHitchStats ph_stats = renderer.pipeline_hitch_stats();
        if (ov_handle != 0u) {
            renderer.remove_overlay_callback(ov_handle);
        }
        ui_ren.shutdown();
        renderer.shutdown();

        std::sort(frame_times_ms.begin(), frame_times_ms.end());
        std::sort(cpu_times_ms.begin(), cpu_times_ms.end());
        std::sort(gpu_times_ms.begin(), gpu_times_ms.end());

        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        GpuProfileSample sample{};
        sample.gpu_active = true;
        sample.frames = static_cast<uint32_t>(frame_times_ms.size());
        sample.measured_gpu_frames = static_cast<uint32_t>(gpu_times_ms.size());
        sample.avg_frame_ms = total_ms / static_cast<double>(n);
        sample.p50_frame_ms = pct_sorted(frame_times_ms, 0.50);
        sample.p95_frame_ms = pct_sorted(frame_times_ms, 0.95);
        sample.p99_frame_ms = pct_sorted(frame_times_ms, 0.99);
        sample.avg_cpu_ms = sum_cpu_ms / static_cast<double>(n);
        sample.p50_cpu_ms = pct_sorted(cpu_times_ms, 0.50);
        sample.p95_cpu_ms = pct_sorted(cpu_times_ms, 0.95);
        sample.p99_cpu_ms = pct_sorted(cpu_times_ms, 0.99);
        sample.avg_gpu_ms = static_cast<double>(last_stats.total_gpu_ms);
        if (!gpu_times_ms.empty()) {
            double gsum = 0.0;
            for (double g : gpu_times_ms) gsum += g;
            sample.avg_gpu_ms = gsum / static_cast<double>(gpu_times_ms.size());
            sample.p50_gpu_ms = pct_sorted(gpu_times_ms, 0.50);
            sample.p95_gpu_ms = pct_sorted(gpu_times_ms, 0.95);
            sample.p99_gpu_ms = pct_sorted(gpu_times_ms, 0.99);
        }
        sample.main_draws = last_stats.main_visible_draws;
        sample.shadow_draws = last_stats.shadow_visible_draws;
        sample.vram_used_bytes = vram.tracked_used_bytes;
        sample.peak_vram_bytes = vram.tracked_peak_bytes;
        sample.vram_budget_bytes = vram.driver_budget_bytes;
        sample.pipeline_cache_warm = pc_stats.warm_loaded;
        sample.pipeline_cache_bytes = std::max(
            last_stats.pipeline_cache_bytes,
            std::max(pc_stats.loaded_bytes, pc_stats.live_bytes));
        sample.pipeline_cache_warm_load_ms = pc_stats.warm_load_ms;
        sample.pipeline_cache_rebuilt = pc_stats.corrupt_or_mismatched_rebuilt;
        sample.pipeline_hitch = ph_stats;
        sample.vendor_id = dev_vendor_id;
        sample.device_id = dev_device_id;
        sample.device_name = dev_name;
        sample.backend = "vulkan";
        return sample;
    }

    Result<rhi::HardwareFeatureReport> query_capabilities(
        const RenderCapabilitiesRequest& req) override {
        render::RendererConfig rcfg{};
        if (req.p3_all) {
            rcfg.enable_p3_defaults();
        } else if (req.nextgen || req.probe_frames > 0u) {
            rcfg.enable_nextgen_defaults();
        }
        if (req.probe_frames > 0u) {
            rcfg.enable_upscaling = true;
        }
        rcfg.upscaler_circuit_breaker_threshold = std::max(req.upscaler_circuit_breaker_threshold, 1u);
        rcfg.backend = rhi::RhiBackendKind::Vulkan;
        rcfg.headless = true;
        rcfg.width = (req.probe_frames > 0u) ? 128u : 64u;
        rcfg.height = (req.probe_frames > 0u) ? 128u : 64u;
        rcfg.device_selection = req.device_selection;
        rcfg.prefer_mesh_shaders = req.prefer_mesh_shaders;
        rcfg.enable_validation = req.enable_sync_validation;
        rcfg.require_validation = req.enable_sync_validation;
        rcfg.enable_sync_validation = req.enable_sync_validation;
        // Read-only probe: avoid mutating STRATUM_CACHE_DIR during MCP capability inspection.
        rcfg.enable_pipeline_cache = false;
        if (!req.upscaler_backend.empty()) {
            render::UpscalerBackend parsed_up = render::UpscalerBackend::Auto;
            if (!render::parse_upscaler_backend(req.upscaler_backend, parsed_up)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Unknown render.capabilities 'upscaler_backend': " + req.upscaler_backend));
            }
            rcfg.upscaler_backend = parsed_up;
        }
        if (!req.upscaler_quality.empty()) {
            render::UpscalerQuality parsed_q = render::UpscalerQuality::Quality;
            if (!render::parse_upscaler_quality(req.upscaler_quality, parsed_q)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Unknown render.capabilities 'upscaler_quality': " + req.upscaler_quality));
            }
            rcfg.upscaler_quality = parsed_q;
        }

        render::Renderer renderer;
        if (req.plugin_manager) {
            renderer.set_plugin_manager(req.plugin_manager);
        }
        if (auto st = renderer.init(rcfg); !st) {
            return std::unexpected(st.error());
        }
        if (req.probe_frames > 0u) {
            ecs::World probe_world;
            assets::AssetRegistry probe_assets;
            const uint64_t cube_id = probe_assets.register_mesh("proc://cap_probe_cube", assets::make_cube_mesh());
            const ecs::Entity cam = probe_world.create_entity();
            probe_world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 1.5f, 4.0f},
                .rotation = Quat::from_euler_xyz(-0.25f, 0.0f, 0.0f),
                .scale = {1.0f, 1.0f, 1.0f}
            });
            probe_world.add_component(cam, ecs::CameraComponent{
                .fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 100.0f, .primary = true
            });
            const ecs::Entity sun = probe_world.create_entity();
            probe_world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.4f, -0.8f, -0.4f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 2.8f,
                .cast_shadows = false
            });
            const ecs::Entity box = probe_world.create_entity();
            probe_world.add_component(box, ecs::TransformComponent{
                .position = {0.0f, 0.5f, 0.0f},
                .scale = {1.2f, 1.2f, 1.2f}
            });
            probe_world.add_component(box, ecs::MeshRendererComponent{
                .mesh_asset_id = cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true, .cast_shadows = false
            });
            probe_world.add_component(box, ecs::MaterialComponent{
                .base_color = {0.75f, 0.55f, 0.35f, 1.0f},
                .metallic = 0.1f, .roughness = 0.45f
            });
            ecs::propagate_transforms(probe_world);
            const uint32_t nframes = std::min(req.probe_frames, 16u);
            for (uint32_t f = 0u; f < nframes; ++f) {
                if (auto rres = renderer.render_world(probe_world, probe_assets); !rres) {
                    renderer.shutdown();
                    return std::unexpected(rres.error());
                }
            }
            render::FrameStats fstats{};
            if (auto fst = renderer.flush_and_readback_stats(fstats); !fst) {
                renderer.shutdown();
                return std::unexpected(fst.error());
            }
        }
        rhi::HardwareFeatureReport report = renderer.hardware_feature_report();
        if (!rcfg.enable_upscaling && renderer.context().is_initialized()) {
            render::UpscalerCreateDesc udesc{};
            udesc.render_width = 64u;
            udesc.render_height = 64u;
            udesc.display_width = 64u;
            udesc.display_height = 64u;
            udesc.quality = rcfg.upscaler_quality;
            auto update_ur = [&](std::string_view name, bool lib_found, bool payload, bool hw_sup, std::string_view detail) {
                for (auto& ur : report.upscalers) {
                    if (ur.name == name) {
                        ur.runtime_library_found = lib_found;
                        ur.sdk_payload_present = payload;
                        ur.hardware_supported = hw_sup;
                        ur.active_path = hw_sup ? "ready" : "unavailable";
                        if (!detail.empty()) ur.reason = std::string(detail);
                        return;
                    }
                }
            };
            if (auto dlss = render::create_dlss_ngx_upscaler()) {
                (void)dlss->init(renderer.context(), udesc);
                report.upscaler_ngx_detected = dlss->runtime_detected();
                report.upscaler_dlss_supported = dlss->hardware_supported();
                update_ur("dlss", dlss->runtime_detected(), dlss->sdk_payload_present(),
                          dlss->hardware_supported(), dlss->probe_detail());
                dlss->shutdown();
            }
            if (auto fsr = render::create_fsr_dynamic_upscaler()) {
                (void)fsr->init(renderer.context(), udesc);
                report.upscaler_fsr_detected = fsr->runtime_detected();
                report.upscaler_fsr_supported = fsr->hardware_supported();
                update_ur("fsr", fsr->runtime_detected(), fsr->sdk_payload_present(),
                          fsr->hardware_supported(), fsr->probe_detail());
                fsr->shutdown();
            }
            if (auto xess = render::create_xess_dynamic_upscaler()) {
                (void)xess->init(renderer.context(), udesc);
                report.upscaler_xess_detected = xess->runtime_detected();
                report.upscaler_xess_supported = xess->hardware_supported();
                update_ur("xess", xess->runtime_detected(), xess->sdk_payload_present(),
                          xess->hardware_supported(), xess->probe_detail());
                xess->shutdown();
            }
        }
        renderer.shutdown();
        return report;
    }

    Result<core::FrameDebugCapture> capture_frame_debug(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        const FrameDebugMcpRequest& req) override {
        const uint32_t w = std::clamp(req.width, 16u, 4096u);
        const uint32_t h = std::clamp(req.height, 16u, 4096u);

        CameraOverrideGuard cam_guard(world);
        RenderCaptureRequest def_req{};
        if (auto cam_st = cam_guard.apply(doc, def_req); !cam_st) {
            return std::unexpected(cam_st.error());
        }

        const bool auto_adv = scene_uses_advanced_lighting(doc, world);
        render::RendererConfig rcfg{};
        if (req.p3_all) {
            rcfg.enable_p3_defaults();
        } else if (req.nextgen || req.enable_upscaling || !req.upscaler_backend.empty()) {
            rcfg.enable_nextgen_defaults();
        }
        if (req.nextgen || req.p3_all || req.enable_upscaling || auto_adv) {
            rcfg.enable_advanced_lighting = true;
        }
        if (req.enable_upscaling || !req.upscaler_backend.empty()) {
            rcfg.enable_upscaling = true;
        }
        if (!req.upscaler_backend.empty()) {
            render::UpscalerBackend parsed_up = render::UpscalerBackend::Auto;
            if (!render::parse_upscaler_backend(req.upscaler_backend, parsed_up)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Unknown profiler.frame_capture 'upscaler_backend': " + req.upscaler_backend));
            }
            rcfg.upscaler_backend = parsed_up;
        }
        if (!req.upscaler_quality.empty()) {
            render::UpscalerQuality parsed_q = render::UpscalerQuality::Quality;
            if (!render::parse_upscaler_quality(req.upscaler_quality, parsed_q)) {
                return std::unexpected(make_error(
                    ErrorCode::InvalidArgument,
                    "Unknown profiler.frame_capture 'upscaler_quality': " + req.upscaler_quality));
            }
            rcfg.upscaler_quality = parsed_q;
        }
        rcfg.upscaler_circuit_breaker_threshold = std::max(req.upscaler_circuit_breaker_threshold, 1u);
        rcfg.headless = true;
        rcfg.width = w;
        rcfg.height = h;
        rcfg.device_selection = req.device_selection;
        rcfg.enable_validation = false;

        render::Renderer renderer;
        if (req.plugin_manager) {
            renderer.set_plugin_manager(req.plugin_manager);
        }
        if (auto st = renderer.init(rcfg); !st) {
            return std::unexpected(st.error());
        }

        ui::UiRenderer ui_ren;
        uint32_t ov_handle = 0u;
        struct UiOverlayBind {
            ui::UiRenderer* ren;
            const ui::UiDrawList* dl;
            uint32_t frame;
        } ui_bind{&ui_ren, nullptr, 0u};

        if (ui_ctx && ui_ctx->is_initialized()) {
            ui_ctx->layout_and_build(w, h);
            if (!ui_ctx->draw_list().empty()) {
                auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer.context());
                if (ui_ren.init(vk_ctx, ui_ctx->font()) &&
                    ui_ren.prepare_textures(ui_ctx->draw_list(), &assets)) {
                    ui_bind.dl = &ui_ctx->draw_list();
                    ov_handle = renderer.add_overlay_callback(
                        [](const render::OverlayRenderContext& ctx, void* ud) {
                            auto* b = static_cast<UiOverlayBind*>(ud);
                            if (b && b->ren && b->dl) {
                                (void)b->ren->render(ctx, *b->dl, b->frame++);
                            }
                        },
                        &ui_bind, 0);
                }
            }
        }

        // Warmup frames so textures/meshes/residency (and optional upscaler pre-fault frames) run before capturing
        const uint32_t warmups = std::min(req.warmup_frames, 16u);
        for (uint32_t wf = 0u; wf < warmups; ++wf) {
            if (auto wr = renderer.render_world(world, assets); !wr) {
                if (ov_handle != 0u) renderer.remove_overlay_callback(ov_handle);
                ui_ren.shutdown();
                renderer.shutdown();
                return std::unexpected(wr.error());
            }
        }

        const bool prof_on = core::Profiler::is_enabled();
        if (prof_on) core::Profiler::begin_frame();
        renderer.request_frame_debug_capture(req.capture_opts);
        {
            STRATUM_PROFILE_CAT("McpFrameDebugCapture", "mcp");
            if (auto rres = renderer.render_world(world, assets); !rres) {
                if (prof_on) core::Profiler::end_frame();
                if (ov_handle != 0u) renderer.remove_overlay_callback(ov_handle);
                ui_ren.shutdown();
                renderer.shutdown();
                return std::unexpected(rres.error());
            }
        }
        if (prof_on) core::Profiler::end_frame();

        renderer.sync_residency_gpu_usage(assets);
        core::FrameDebugCapture cap{};
        Status fst = renderer.finalize_frame_debug_capture(cap, &assets);
        if (ov_handle != 0u) {
            renderer.remove_overlay_callback(ov_handle);
        }
        ui_ren.shutdown();
        renderer.shutdown();
        if (!fst) {
            return std::unexpected(fst.error());
        }
        return cap;
    }

    Result<core::MemoryDebugSnapshot> capture_gpu_memory_snapshot(
        const scene::SceneDocument& doc,
        ecs::World& world,
        assets::AssetRegistry& assets,
        ui::UiContext* ui_ctx,
        uint32_t width,
        uint32_t height,
        bool nextgen,
        const rhi::VkDeviceSelection& device_selection,
        std::string_view label) override {
        FrameDebugMcpRequest req{};
        req.width = width;
        req.height = height;
        req.nextgen = nextgen;
        req.device_selection = device_selection;
        req.capture_opts.include_cpu_flame_graph = false;
        req.capture_opts.include_memory_snapshot = true;
        req.capture_opts.capture_pass_previews = false;
        auto cap_res = capture_frame_debug(doc, world, assets, ui_ctx, req);
        if (!cap_res) {
            return std::unexpected(cap_res.error());
        }
        core::MemoryDebugSnapshot snap = std::move(cap_res->memory);
        snap.label = std::string(label);
        return snap;
    }

    Result<render::HardwareRenderValidationReport> validate_hardware(
        const render::HardwareRenderValidationConfig& config) override {
        return render::run_hardware_render_validation(config);
    }
};

} // namespace

std::unique_ptr<IMcpGpuBackend> create_vulkan_mcp_backend() {
    return std::make_unique<VulkanMcpBackend>();
}

} // namespace stratum::mcp
