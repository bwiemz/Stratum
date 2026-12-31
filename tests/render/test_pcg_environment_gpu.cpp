#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/world/pcg_environment.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::render;
using namespace stratum::world;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const fs::path base(STRATUM_BINARY_DIR);
#else
        const fs::path base = fs::current_path(ec);
#endif
        path = base / std::format("tmp_{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

bool ensure_host_vvl_layer_path() {
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available) {
        return true;
    }
    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    const fs::path manifest = fs::path(kHostVvlDir) / "VkLayer_khronos_validation.json";
    if (fs::is_regular_file(manifest, ec) && !ec) {
#if !defined(_WIN32)
        setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
#endif
        avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available;
    }
    return false;
}

struct ImageMetrics {
    uint64_t non_finite_count = 0ULL;
    uint64_t non_black_pixels = 0ULL;
    double mean_luma = 0.0;
    double luma_stddev = 0.0;
};

ImageMetrics analyze_hdr_rgba32f(const std::vector<float>& rgba32f) noexcept {
    ImageMetrics m{};
    const size_t n = rgba32f.size() / 4u;
    if (n == 0u) return m;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float r = rgba32f[i * 4u + 0u];
        const float g = rgba32f[i * 4u + 1u];
        const float b = rgba32f[i * 4u + 2u];
        const float a = rgba32f[i * 4u + 3u];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || !std::isfinite(a)) {
            ++m.non_finite_count;
            continue;
        }
        const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum > 1e-4) ++m.non_black_pixels;
        sum += lum;
        sum_sq += lum * lum;
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    m.mean_luma = sum * inv_n;
    m.luma_stddev = std::sqrt(std::max(0.0, sum_sq * inv_n - m.mean_luma * m.mean_luma));
    return m;
}

ImageMetrics analyze_ldr_rgba8(const std::vector<uint8_t>& rgba8) noexcept {
    ImageMetrics m{};
    const size_t n = rgba8.size() / 4u;
    if (n == 0u) return m;
    double sum = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double r = static_cast<double>(rgba8[i * 4u + 0u]);
        const double g = static_cast<double>(rgba8[i * 4u + 1u]);
        const double b = static_cast<double>(rgba8[i * 4u + 2u]);
        const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum > 2.0) ++m.non_black_pixels;
        sum += lum;
        sum_sq += lum * lum;
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    m.mean_luma = sum * inv_n;
    m.luma_stddev = std::sqrt(std::max(0.0, sum_sq * inv_n - m.mean_luma * m.mean_luma));
    return m;
}

STRATUM_TEST(pcg_multibiome_live_vulkan_render) {
    TempDirGuard tmp("pcg_gpu_direct");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    const fs::path ppm_full_a = tmp.path / "pcg_full_a.ppm";
    const fs::path ppm_full_b = tmp.path / "pcg_full_b.ppm";
    const fs::path ppm_no_fol = tmp.path / "pcg_no_foliage.ppm";
    const fs::path ppm_no_ter = tmp.path / "pcg_no_terrain.ppm";

    {
        const PcgEnvironmentSpec spec = make_pcg_preset_demo(42015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;

        const SettlementResult& town = env_res->settlements[0];
        const Float3 look_at{town.center_xz.x + 16.0f, town.plateau_elevation_m + 3.0f, town.center_xz.y - 10.0f};
        const Float3 cam_pos{town.center_xz.x + 76.0f, town.plateau_elevation_m + 36.0f, town.center_xz.y + 68.0f};

        ecs::World world;
        assets::AssetRegistry assets;
        STRATUM_EXPECT_TRUE(populate_pcg_world_for_render(*env_res, world, assets, cam_pos, look_at, 1200.0f).has_value());

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 640u;
        cfg.height = 360u;
        cfg.enable_validation = true;
        cfg.require_validation = vvl_avail;
        cfg.enable_sync_validation = vvl_avail;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        // Frame 1: Full PCG world (terrain + splatmap + settlement + foliage + shadows + atmosphere)
        renderer.set_shader_time(0.0f);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        FrameStats fstats{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fstats).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_full_a).has_value());

        const TerrainGpuStats tstats = renderer.terrain_gpu_stats();
        const FoliageGpuStats flstats = renderer.foliage_gpu_stats();
        STRATUM_EXPECT_EQ(tstats.terrain_count, 1u);
        STRATUM_EXPECT_TRUE(tstats.active_chunks >= 4u);
        STRATUM_EXPECT_TRUE(tstats.total_triangles > 200u);
        STRATUM_EXPECT_TRUE(flstats.total_instances > 100u);
        STRATUM_EXPECT_TRUE(flstats.visible_instances > 20u);
        STRATUM_EXPECT_TRUE(flstats.shadow_visible_instances > 0u);

        // HDR + LDR readback verification (0 NaN/Inf, non-black, meaningful contrast)
        std::vector<float> hdr_px;
        uint32_t hw = 0u, hh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr_px, hw, hh).has_value());
        STRATUM_EXPECT_EQ(hw, 640u);
        STRATUM_EXPECT_EQ(hh, 360u);
        const ImageMetrics hm = analyze_hdr_rgba32f(hdr_px);
        STRATUM_EXPECT_EQ(hm.non_finite_count, 0ULL);
        STRATUM_EXPECT_TRUE(hm.non_black_pixels > static_cast<uint64_t>(hw) * hh / 2u);
        STRATUM_EXPECT_TRUE(hm.mean_luma > 0.02);

        std::vector<uint8_t> ldr_px;
        uint32_t lw = 0u, lh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(ldr_px, lw, lh).has_value());
        STRATUM_EXPECT_EQ(lw, 640u);
        STRATUM_EXPECT_EQ(lh, 360u);
        const ImageMetrics lm = analyze_ldr_rgba8(ldr_px);
        STRATUM_EXPECT_TRUE(lm.non_black_pixels > static_cast<uint64_t>(lw) * lh / 2u);
        STRATUM_EXPECT_TRUE(lm.mean_luma > 15.0 && lm.mean_luma < 245.0);
        STRATUM_EXPECT_TRUE(lm.luma_stddev > 8.0);

        // Frame 2: Repeat determinism at t=0.0s
        renderer.set_shader_time(0.0f);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_full_b).has_value());

        // Frame 3: Toggle foliage off -> visible A/B pixel delta!
        world.each<ecs::FoliageComponent>([](ecs::Entity, ecs::FoliageComponent& fc) { fc.visible = false; });
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_fol).has_value());

        // Frame 4: Toggle terrain off -> large A/B pixel delta!
        world.each<ecs::FoliageComponent>([](ecs::Entity, ecs::FoliageComponent& fc) { fc.visible = true; });
        world.each<ecs::TerrainComponent>([](ecs::Entity, ecs::TerrainComponent& tc) { tc.visible = false; });
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_ter).has_value());

        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    auto cmp_det = stratum::test::compare_ppm(ppm_full_a, ppm_full_b);
    STRATUM_EXPECT_TRUE(cmp_det.has_value());
    if (cmp_det) {
        STRATUM_EXPECT_NEAR(cmp_det->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_det->max_channel_diff, 0u);
    }

    auto cmp_fol = stratum::test::compare_ppm(ppm_full_a, ppm_no_fol);
    STRATUM_EXPECT_TRUE(cmp_fol.has_value());
    if (cmp_fol) {
        STRATUM_EXPECT_TRUE(cmp_fol->max_channel_diff > 10u);
        STRATUM_EXPECT_TRUE(cmp_fol->ssim < 0.999);
    }

    auto cmp_ter = stratum::test::compare_ppm(ppm_full_a, ppm_no_ter);
    STRATUM_EXPECT_TRUE(cmp_ter.has_value());
    if (cmp_ter) {
        STRATUM_EXPECT_TRUE(cmp_ter->ssim < 0.92);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(pcg_baked_streaming_cells_vulkan_render) {
    TempDirGuard tmp("pcg_gpu_stream");
    const bool vvl_avail = ensure_host_vvl_layer_path();

    {
        const PcgEnvironmentSpec spec = make_pcg_preset_demo(77015ULL);
        auto env_res = generate_pcg_environment(spec);
        STRATUM_EXPECT_TRUE(env_res.has_value());
        if (!env_res) return;

        auto bake_res = bake_pcg_streaming_cells(*env_res, tmp.path / "baked_world");
        STRATUM_EXPECT_TRUE(bake_res.has_value());
        if (!bake_res) return;
        STRATUM_EXPECT_EQ(bake_res->baked_cell_count, 4u);

        runtime::SimulationSession session;
        runtime::SimulationSessionConfig scfg{};
        scfg.enable_audio = false;
        scfg.enable_scripts = false;
        STRATUM_EXPECT_TRUE(session.init(scfg).has_value());

        runtime::WorldStreamerConfig wcfg{};
        wcfg.deterministic_sync = true;
        wcfg.max_commits_per_frame_override = 4u;
        STRATUM_EXPECT_TRUE(session.load_world_partition(bake_res->partition_manifest_path, wcfg).has_value());

        const SettlementResult& town = env_res->settlements[0];
        session.world_streamer()->set_primary_source(Vec3(town.center_xz.x, town.plateau_elevation_m + 5.0f, town.center_xz.y));
        STRATUM_EXPECT_TRUE(session.step_exact_ticks(6u).has_value());
        STRATUM_EXPECT_TRUE(session.world_streamer()->flush_pending(true).has_value());
        STRATUM_EXPECT_TRUE(session.world_streamer()->stats().loaded_cells >= 2u);
        STRATUM_EXPECT_EQ(session.world_streamer()->stats().failed_cells, 0u);

        // Render the streamed World Partition cells live through Vulkan Renderer under VVL + SyncVal!
        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 480u;
        cfg.height = 270u;
        cfg.enable_validation = true;
        cfg.require_validation = vvl_avail;
        cfg.enable_sync_validation = vvl_avail;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        renderer.set_shader_time(0.25f);
        STRATUM_EXPECT_TRUE(renderer.render_world(session.world(), session.assets()).has_value());
        FrameStats fs_out{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_out).has_value());

        STRATUM_EXPECT_TRUE(renderer.terrain_gpu_stats().terrain_count >= 2u);
        STRATUM_EXPECT_TRUE(renderer.terrain_gpu_stats().active_chunks >= 4u);
        STRATUM_EXPECT_TRUE(renderer.foliage_gpu_stats().total_instances > 100u);
        STRATUM_EXPECT_TRUE(renderer.foliage_gpu_stats().visible_instances > 10u);

        std::vector<float> hdr_px;
        uint32_t hw = 0u, hh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_hdr_rgba32f(hdr_px, hw, hh).has_value());
        const ImageMetrics hm = analyze_hdr_rgba32f(hdr_px);
        STRATUM_EXPECT_EQ(hm.non_finite_count, 0ULL);
        STRATUM_EXPECT_TRUE(hm.mean_luma > 0.02);

        std::vector<uint8_t> ldr_px;
        uint32_t lw = 0u, lh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(ldr_px, lw, lh).has_value());
        const ImageMetrics lm = analyze_ldr_rgba8(ldr_px);
        STRATUM_EXPECT_TRUE(lm.non_black_pixels > static_cast<uint64_t>(lw) * lh / 2u);
        STRATUM_EXPECT_TRUE(lm.luma_stddev > 6.0);

        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
        session.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

} // namespace

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_pcg_environment_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
