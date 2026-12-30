#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/mcp/gpu_backend.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/render/upscaler.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/render/upscaler_vendor_abi.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace stratum;
using namespace stratum::render;

namespace {

// Ensures Khronos VVL 1.4.350 layer path is discoverable on host hardware.
bool ensure_host_vvl_layer_path() {
    rhi::VulkanLayerAvailability avail = rhi::probe_vulkan_validation_layers();
    if (avail.validation_layer_available && avail.sync_validation_available) {
        return true;
    }
#if !defined(_WIN32)
    static constexpr const char* kHostVvlDir = "/home/brandon/Android/Sdk/emulator/lib64/vulkan/layers";
    std::error_code ec;
    if (std::filesystem::is_regular_file(
            std::filesystem::path(kHostVvlDir) / "VkLayer_khronos_validation.json", ec) && !ec) {
        setenv("VK_ADD_LAYER_PATH", kHostVvlDir, 1);
        if (!std::getenv("VK_LAYER_PATH") || std::getenv("VK_LAYER_PATH")[0] == '\0') {
            setenv("VK_LAYER_PATH", kHostVvlDir, 1);
        }
        avail = rhi::probe_vulkan_validation_layers();
        return avail.validation_layer_available && avail.sync_validation_available;
    }
#endif
    return avail.validation_layer_available;
}

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        const std::filesystem::path base(STRATUM_BINARY_DIR);
#else
        const std::filesystem::path base = std::filesystem::current_path(ec);
#endif
        dir = base / ("tmp_upscaler_gpu_" + std::string(tag) + "_" + std::to_string(core::os_pid()));
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

std::vector<uint8_t> rgba8_to_rgb24(const std::vector<uint8_t>& rgba) {
    const size_t n = rgba.size() / 4u;
    std::vector<uint8_t> rgb(n * 3u);
    for (size_t i = 0u; i < n; ++i) {
        rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    return rgb;
}

bool is_non_blank_rgba8(const std::vector<uint8_t>& rgba) {
    if (rgba.size() < 4u) return false;
    uint8_t min_v = 255u, max_v = 0u;
    for (size_t i = 0u; i < rgba.size(); i += 4u) {
        for (size_t c = 0u; c < 3u; ++c) {
            min_v = std::min(min_v, rgba[i + c]);
            max_v = std::max(max_v, rgba[i + c]);
        }
    }
    return (static_cast<int>(max_v) - static_cast<int>(min_v)) >= 8;
}

double compute_rgba_mae(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double sum = 0.0;
    const size_t n = a.size() / 4u;
    for (size_t i = 0u; i < n; ++i) {
        sum += std::abs(static_cast<double>(a[i * 4u + 0u]) - static_cast<double>(b[i * 4u + 0u]));
        sum += std::abs(static_cast<double>(a[i * 4u + 1u]) - static_cast<double>(b[i * 4u + 1u]));
        sum += std::abs(static_cast<double>(a[i * 4u + 2u]) - static_cast<double>(b[i * 4u + 2u]));
    }
    return sum / static_cast<double>(n * 3u);
}

void maybe_dump_png(const std::filesystem::path& dump_dir,
                    const char* filename,
                    const std::vector<uint8_t>& rgba,
                    uint32_t w,
                    uint32_t h) {
    if (dump_dir.empty() || rgba.size() != static_cast<size_t>(w) * h * 4u) return;
    std::error_code ec;
    std::filesystem::create_directories(dump_dir, ec);
    assets::TextureData td{};
    td.width = w;
    td.height = h;
    td.mip_levels = 1u;
    td.srgb = true;
    td.format = assets::TextureFormat::RGBA8;
    td.rgba8 = rgba;
    (void)assets::save_png(dump_dir / filename, td);
}

struct UpscalerSceneHandles {
    uint64_t cube_id = 0u;
    uint64_t sphere_id = 0u;
    uint64_t checker_tex_id = 0u;
    ecs::Entity camera{};
    ecs::Entity moving_glass{};
    ecs::Entity particle_ent{};
    ecs::Entity emissive_orb{};
};

// High-frequency textured checkerboard + thin diagonal bars + emissive crystal +
// translucent glass + GPU particles for rigorous upscaler sharpness & anti-ghosting tests.
UpscalerSceneHandles build_upscaler_test_scene(ecs::World& world, assets::AssetRegistry& assets) {
    UpscalerSceneHandles h{};
    h.cube_id = assets.register_mesh("proc://up_cube", assets::make_cube_mesh());
    STRATUM_EXPECT_TRUE(h.cube_id != 0u);

    h.sphere_id = assets.register_mesh("proc://up_sphere", assets::make_sphere_mesh(16u, 24u));
    STRATUM_EXPECT_TRUE(h.sphere_id != 0u);

    // Sharp 256x256 high-frequency multi-scale checkerboard + pinstripe texture (exercises mip-LOD bias!)
    assets::TextureData tex{};
    tex.width = 256u;
    tex.height = 256u;
    tex.mip_levels = assets::compute_mip_levels(256u, 256u);
    tex.srgb = true;
    tex.format = assets::TextureFormat::RGBA8;
    tex.rgba8.resize(256u * 256u * 4u);
    for (uint32_t y = 0u; y < 256u; ++y) {
        for (uint32_t x = 0u; x < 256u; ++x) {
            const bool fine = (((x / 4u) + (y / 4u)) & 1u) == 0u;
            const bool coarse = (((x / 32u) + (y / 32u)) & 1u) == 0u;
            const bool stripe = (x % 8u) == 0u || (y % 8u) == 0u;
            const size_t idx = (static_cast<size_t>(y) * 256u + x) * 4u;
            uint8_t r = fine ? 225u : 38u;
            uint8_t g = coarse ? (fine ? 210u : 55u) : (fine ? 150u : 35u);
            uint8_t b = fine ? 195u : 68u;
            if (stripe) {
                r = 250u; g = 185u; b = 45u;
            }
            tex.rgba8[idx + 0u] = r;
            tex.rgba8[idx + 1u] = g;
            tex.rgba8[idx + 2u] = b;
            tex.rgba8[idx + 3u] = 255u;
        }
    }
    h.checker_tex_id = assets.register_texture("proc://up_hifreq_checker", std::move(tex));
    STRATUM_EXPECT_TRUE(h.checker_tex_id != 0u);

    // Camera
    h.camera = world.create_entity();
    world.add_component(h.camera, ecs::TransformComponent{
        .position = {0.0f, 2.3f, 8.2f},
        .rotation = Quat::from_euler_xyz(-0.14f, 0.0f, 0.0f),
        .scale = {1.0f, 1.0f, 1.0f}
    });
    world.add_component(h.camera, ecs::CameraComponent{
        .fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 120.0f, .primary = true
    });

    // Sun + environment
    const ecs::Entity sun = world.create_entity();
    world.add_component(sun, ecs::DirectionalLightComponent{
        .direction = {-0.38f, -0.85f, -0.36f},
        .color = {1.0f, 0.96f, 0.90f},
        .intensity = 3.2f,
        .cast_shadows = true
    });
    ecs::EnvironmentComponent env{};
    env.ibl_intensity = 0.75f;
    env.fog_density = 0.0f;
    env.fog_color = {0.08f, 0.11f, 0.18f};
    world.add_component(sun, env);

    // Ground plane with high-frequency texture
    const ecs::Entity floor = world.create_entity();
    world.add_component(floor, ecs::TransformComponent{
        .position = {0.0f, -0.1f, 0.0f},
        .scale = {18.0f, 0.2f, 18.0f}
    });
    world.add_component(floor, ecs::MeshRendererComponent{
        .mesh_asset_id = h.cube_id,
        .bounds_min = {-0.5f, -0.5f, -0.5f},
        .bounds_max = { 0.5f,  0.5f,  0.5f},
        .visible = true, .cast_shadows = false
    });
    world.add_component(floor, ecs::MaterialComponent{
        .base_color = {0.85f, 0.85f, 0.88f, 1.0f},
        .metallic = 0.05f, .roughness = 0.65f,
        .albedo_tex_id = h.checker_tex_id
    });

    // Back wall with high-frequency checkerboard & pinstripes
    const ecs::Entity wall = world.create_entity();
    world.add_component(wall, ecs::TransformComponent{
        .position = {0.0f, 2.4f, -2.6f},
        .scale = {9.0f, 4.8f, 0.25f}
    });
    world.add_component(wall, ecs::MeshRendererComponent{
        .mesh_asset_id = h.cube_id,
        .bounds_min = {-0.5f, -0.5f, -0.5f},
        .bounds_max = { 0.5f,  0.5f,  0.5f},
        .visible = true, .cast_shadows = true
    });
    world.add_component(wall, ecs::MaterialComponent{
        .base_color = {1.0f, 1.0f, 1.0f, 1.0f},
        .metallic = 0.08f, .roughness = 0.45f,
        .albedo_tex_id = h.checker_tex_id
    });

    // Thin vertical & diagonal metallic bars (severe aliasing torture test for bilinear vs TSR!)
    for (int i = -6; i <= 6; ++i) {
        const ecs::Entity bar = world.create_entity();
        world.add_component(bar, ecs::TransformComponent{
            .position = {static_cast<float>(i) * 0.42f, 1.7f, -0.6f},
            .rotation = Quat::from_euler_xyz(0.0f, 0.0f, (i % 2 == 0) ? 0.16f : -0.16f),
            .scale = {0.055f, 3.2f, 0.08f}
        });
        world.add_component(bar, ecs::MeshRendererComponent{
            .mesh_asset_id = h.cube_id,
            .bounds_min = {-0.5f, -0.5f, -0.5f},
            .bounds_max = { 0.5f,  0.5f,  0.5f},
            .visible = true, .cast_shadows = true
        });
        world.add_component(bar, ecs::MaterialComponent{
            .base_color = {0.92f, 0.88f, 0.80f, 1.0f},
            .metallic = 0.90f, .roughness = 0.22f
        });
    }

    // Glowing emissive sphere (writes strong ReactiveMask!)
    h.emissive_orb = world.create_entity();
    world.add_component(h.emissive_orb, ecs::TransformComponent{
        .position = {-2.2f, 1.6f, 1.4f},
        .scale = {1.05f, 1.05f, 1.05f}
    });
    world.add_component(h.emissive_orb, ecs::MeshRendererComponent{
        .mesh_asset_id = h.sphere_id,
        .bounds_min = {-0.5f, -0.5f, -0.5f},
        .bounds_max = { 0.5f,  0.5f,  0.5f},
        .visible = true, .cast_shadows = false
    });
    {
        ecs::MaterialComponent em_mat{};
        em_mat.base_color = {1.0f, 0.42f, 0.08f, 1.0f};
        em_mat.metallic = 0.0f;
        em_mat.roughness = 0.25f;
        em_mat.emissive = 3.8f;
        em_mat.emissive_color = {1.0f, 0.36f, 0.08f};
        world.add_component(h.emissive_orb, em_mat);
    }

    // Translucent glass panel (writes BOTH ReactiveMask and TransparencyMask!)
    h.moving_glass = world.create_entity();
    world.add_component(h.moving_glass, ecs::TransformComponent{
        .position = {1.8f, 1.65f, 1.9f},
        .scale = {1.45f, 1.75f, 0.12f}
    });
    world.add_component(h.moving_glass, ecs::MeshRendererComponent{
        .mesh_asset_id = h.cube_id,
        .bounds_min = {-0.5f, -0.5f, -0.5f},
        .bounds_max = { 0.5f,  0.5f,  0.5f},
        .visible = true, .cast_shadows = false
    });
    {
        ecs::MaterialComponent gl_mat{};
        gl_mat.base_color = {0.18f, 0.85f, 0.98f, 0.48f};
        gl_mat.metallic = 0.05f;
        gl_mat.roughness = 0.12f;
        gl_mat.emissive = 0.65f;
        gl_mat.emissive_color = {0.22f, 0.82f, 1.0f};
        gl_mat.alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend);
        world.add_component(h.moving_glass, gl_mat);
    }

    // GPU Particle emitter (writes ReactiveMask + TransparencyMask!)
    h.particle_ent = world.create_entity();
    world.add_component(h.particle_ent, ecs::TransformComponent{
        .position = {0.1f, 1.4f, 2.2f}
    });
    ecs::ParticleEmitterComponent pe{};
    pe.max_particles = 128u;
    pe.spawn_rate = 60.0f;
    pe.burst_count = 32u;
    pe.burst_interval = 0.5f;
    pe.shape = 1u;
    pe.shape_radius = 0.45f;
    pe.speed_min = 0.6f;
    pe.speed_max = 1.6f;
    pe.size_keys[0] = 0.28f;
    pe.size_keys[1] = 0.34f;
    pe.size_keys[2] = 0.22f;
    pe.size_keys[3] = 0.08f;
    world.add_component(h.particle_ent, pe);

    ecs::propagate_transforms(world);
    return h;
}

// ============================================================================
// Live-Vulkan Mock ABI Dispatch Hooks (execute real vkCmdBlitImage w/ Sync2!)
// ============================================================================
struct LiveVkMockContext {
    const rhi::VkDispatchTable* vk = nullptr;
    uint32_t dlss_evals = 0u;
    uint32_t fsr_evals = 0u;
    uint32_t xess_evals = 0u;
    uint32_t last_reset = 0u;
    bool saw_all_images = false;
    int handle_storage = 777;
};

LiveVkMockContext* g_live_vk_mock = nullptr;

void record_sync2_blit_color_to_output(VkCommandBuffer cmd,
                                       VkImage src_img, uint32_t sw, uint32_t sh,
                                       VkImage dst_img, uint32_t dw, uint32_t dh) {
    if (!g_live_vk_mock || !g_live_vk_mock->vk || !cmd || !src_img || !dst_img) return;
    const auto& vk = *g_live_vk_mock->vk;

    VkImageMemoryBarrier2 pre[2]{};
    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    pre[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    pre[0].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    pre[0].dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    pre[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[0].image = src_img;
    pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    pre[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    pre[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    pre[1].dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    pre[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    pre[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    pre[1].image = dst_img;
    pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep_pre{};
    dep_pre.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep_pre.imageMemoryBarrierCount = 2u;
    dep_pre.pImageMemoryBarriers = pre;
    vk.cmd_pipeline_barrier2(cmd, &dep_pre);

    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.srcOffsets[0] = {0, 0, 0};
    region.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    region.dstOffsets[0] = {0, 0, 0};
    region.dstOffsets[1] = {static_cast<int32_t>(dw), static_cast<int32_t>(dh), 1};
    vk.cmd_blit_image(cmd,
                      src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      dst_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      1u, &region, VK_FILTER_LINEAR);

    VkImageMemoryBarrier2 post[2]{};
    post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    post[0].srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    post[0].srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    post[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    post[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[0].image = src_img;
    post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    post[1].srcStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
    post[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    post[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    post[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    post[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    post[1].image = dst_img;
    post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

    VkDependencyInfo dep_post{};
    dep_post.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep_post.imageMemoryBarrierCount = 2u;
    dep_post.pImageMemoryBarriers = post;
    vk.cmd_pipeline_barrier2(cmd, &dep_post);
}

struct LiveNgxBag final : public rhi::ngx::NgxParameter {
    std::unordered_map<std::string, unsigned long long> u64s;
    std::unordered_map<std::string, float> f32s;
    std::unordered_map<std::string, double> f64s;
    std::unordered_map<std::string, unsigned int> u32s;
    std::unordered_map<std::string, int> i32s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d11Resource*> d3d11s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d12Resource*> d3d12s;
    std::unordered_map<std::string, void*> ptrs;
    void Set(const char* n, unsigned long long v) override { u64s[n] = v; }
    void Set(const char* n, float v) override { f32s[n] = v; }
    void Set(const char* n, double v) override { f64s[n] = v; }
    void Set(const char* n, unsigned int v) override { u32s[n] = v; }
    void Set(const char* n, int v) override { i32s[n] = v; }
    void Set(const char* n, rhi::ngx::NgxD3d11Resource* v) override { d3d11s[n] = v; }
    void Set(const char* n, rhi::ngx::NgxD3d12Resource* v) override { d3d12s[n] = v; }
    void Set(const char* n, void* v) override { ptrs[n] = v; }
    rhi::ngx::NgxResult Get(const char* n, unsigned long long* o) const override {
        auto it = u64s.find(n); if (it == u64s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, float* o) const override {
        auto it = f32s.find(n); if (it == f32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, double* o) const override {
        auto it = f64s.find(n); if (it == f64s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, unsigned int* o) const override {
        auto it = u32s.find(n); if (it == u32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, int* o) const override {
        auto it = i32s.find(n); if (it == i32s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, rhi::ngx::NgxD3d11Resource** o) const override {
        auto it = d3d11s.find(n); if (it == d3d11s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, rhi::ngx::NgxD3d12Resource** o) const override {
        auto it = d3d12s.find(n); if (it == d3d12s.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* n, void** o) const override {
        auto it = ptrs.find(n); if (it == ptrs.end()) return rhi::ngx::kNgxFailInvalidParameter; *o = it->second; return rhi::ngx::kNgxSuccess;
    }
    void Reset() override {
        u64s.clear(); f32s.clear(); f64s.clear(); u32s.clear(); i32s.clear();
        d3d11s.clear(); d3d12s.clear(); ptrs.clear();
    }
};

DlssTestDispatchHook make_live_dlss_hook() {
    DlssTestDispatchHook h{};
    h.label = "live-gpu-mock-dlss";
    h.payload_present = true;
    h.allow_non_nvidia_vendor = true;
    h.table.required_extensions = [](unsigned int* ic, const char*** ie, unsigned int* dc, const char*** de) {
        if (ic) *ic = 0u;
        if (ie) *ie = nullptr;
        if (dc) *dc = 0u;
        if (de) *de = nullptr;
        return rhi::ngx::kNgxSuccess;
    };
    h.table.init_ext2 = [](unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                           PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, uint32_t,
                           const rhi::ngx::NgxFeatureCommonInfo*) { return rhi::ngx::kNgxSuccess; };
    h.table.shutdown1 = [](VkDevice) { return rhi::ngx::kNgxSuccess; };
    h.table.get_capability_parameters = [](rhi::ngx::NgxParameter** out_p) {
        auto* b = new LiveNgxBag();
        b->Set(rhi::ngx::kNgxParamSuperSamplingAvailable, 1);
        *out_p = b;
        return rhi::ngx::kNgxSuccess;
    };
    h.table.allocate_parameters = [](rhi::ngx::NgxParameter** out_p) {
        *out_p = new LiveNgxBag();
        return rhi::ngx::kNgxSuccess;
    };
    h.table.destroy_parameters = [](rhi::ngx::NgxParameter* p) {
        delete static_cast<LiveNgxBag*>(p);
        return rhi::ngx::kNgxSuccess;
    };
    h.table.create_feature1 = [](VkDevice, VkCommandBuffer, uint32_t, rhi::ngx::NgxParameter*, rhi::ngx::NgxHandle** out_h) {
        *out_h = reinterpret_cast<rhi::ngx::NgxHandle*>(&g_live_vk_mock->handle_storage);
        return rhi::ngx::kNgxSuccess;
    };
    h.table.release_feature = [](rhi::ngx::NgxHandle*) { return rhi::ngx::kNgxSuccess; };
    h.table.evaluate_feature = [](VkCommandBuffer cmd, const rhi::ngx::NgxHandle*,
                                  const rhi::ngx::NgxParameter* p, void*) {
        if (!p || !g_live_vk_mock) return rhi::ngx::kNgxFailInvalidParameter;
        ++g_live_vk_mock->dlss_evals;
        void *c = nullptr, *o = nullptr, *d = nullptr, *mv = nullptr, *re = nullptr, *tr = nullptr, *ex = nullptr;
        (void)p->Get(rhi::ngx::kNgxParamColor, &c);
        (void)p->Get(rhi::ngx::kNgxParamOutput, &o);
        (void)p->Get(rhi::ngx::kNgxParamDepth, &d);
        (void)p->Get(rhi::ngx::kNgxParamMotionVectors, &mv);
        (void)p->Get(rhi::ngx::kNgxParamReactiveMask, &re);
        (void)p->Get(rhi::ngx::kNgxParamTransparencyMask, &tr);
        (void)p->Get(rhi::ngx::kNgxParamExposureTexture, &ex);
        int rst = 0;
        (void)p->Get(rhi::ngx::kNgxParamReset, &rst);
        g_live_vk_mock->last_reset = static_cast<uint32_t>(rst);
        if (c && o && d && mv && re && tr && ex) {
            const auto* cr = static_cast<const rhi::ngx::NgxResourceVk*>(c);
            const auto* or_ = static_cast<const rhi::ngx::NgxResourceVk*>(o);
            g_live_vk_mock->saw_all_images =
                (cr->resource.image_view_info.image != VK_NULL_HANDLE &&
                 or_->resource.image_view_info.image != VK_NULL_HANDLE);
            record_sync2_blit_color_to_output(
                cmd,
                cr->resource.image_view_info.image,
                cr->resource.image_view_info.width,
                cr->resource.image_view_info.height,
                or_->resource.image_view_info.image,
                or_->resource.image_view_info.width,
                or_->resource.image_view_info.height);
        }
        return rhi::ngx::kNgxSuccess;
    };
    return h;
}

FsrTestDispatchHook make_live_fsr_hook() {
    FsrTestDispatchHook h{};
    h.label = "live-gpu-mock-fsr3";
    h.table.is_fsr3 = true;
    h.table.get_scratch_memory_size_vk = [](VkPhysicalDevice, size_t) -> size_t { return 2048u; };
    h.table.get_interface_vk = [](rhi::ffx::FfxInterface* o, void*, void*, size_t, size_t) {
        if (o) o->opaque[0] = 1u;
        return rhi::ffx::kFfxOk;
    };
    h.table.get_resource_vk = [](void* img, rhi::ffx::FfxResourceDescription d, const wchar_t*, uint32_t st) {
        rhi::ffx::FfxResource r{};
        r.resource = img;
        r.description = d;
        r.state = st;
        return r;
    };
    h.table.context_create = [](rhi::ffx::FfxUpscalerContext* c, const rhi::ffx::FfxFsr3UpscalerContextDescription*) {
        if (c) c->data[0] = 1u;
        return rhi::ffx::kFfxOk;
    };
    h.table.context_destroy = [](rhi::ffx::FfxUpscalerContext* c) {
        if (c) c->data[0] = 0u;
        return rhi::ffx::kFfxOk;
    };
    h.table.context_dispatch = [](rhi::ffx::FfxUpscalerContext*,
                                  const rhi::ffx::FfxFsr3UpscalerDispatchDescription* d) {
        if (!d || !g_live_vk_mock) return rhi::ffx::kFfxErrorInvalidPointer;
        ++g_live_vk_mock->fsr_evals;
        g_live_vk_mock->last_reset = d->reset ? 1u : 0u;
        g_live_vk_mock->saw_all_images =
            (d->color.resource != nullptr && d->depth.resource != nullptr &&
             d->motion_vectors.resource != nullptr && d->reactive.resource != nullptr &&
             d->transparency_and_composition.resource != nullptr && d->exposure.resource != nullptr &&
             d->output.resource != nullptr);
        const VkImage src_img = reinterpret_cast<VkImage>(d->color.resource);
        const VkImage dst_img = reinterpret_cast<VkImage>(d->output.resource);
        record_sync2_blit_color_to_output(
            static_cast<VkCommandBuffer>(d->command_list),
            src_img, d->render_size.width, d->render_size.height,
            dst_img, d->upscale_size.width, d->upscale_size.height);
        return rhi::ffx::kFfxOk;
    };
    return h;
}

XessTestDispatchHook make_live_xess_hook() {
    XessTestDispatchHook h{};
    h.label = "live-gpu-mock-xess";
    h.table.get_version = [](rhi::xess::XessVersion* v) {
        if (v) *v = {1u, 3u, 1u, 0u};
        return rhi::xess::kXessResultSuccess;
    };
    h.table.create_context = [](VkInstance, VkPhysicalDevice, VkDevice, rhi::xess::XessContextHandle** o) {
        *o = reinterpret_cast<rhi::xess::XessContextHandle*>(&g_live_vk_mock->handle_storage);
        return rhi::xess::kXessResultSuccess;
    };
    h.table.get_optimal_input_resolution = [](rhi::xess::XessContextHandle*, const rhi::xess::Xess2d* out,
                                              uint32_t, rhi::xess::Xess2d* opt, rhi::xess::Xess2d*, rhi::xess::Xess2d*) {
        if (opt && out) { opt->x = (out->x * 2u) / 3u; opt->y = (out->y * 2u) / 3u; }
        return rhi::xess::kXessResultSuccess;
    };
    h.table.init = [](rhi::xess::XessContextHandle*, const rhi::xess::XessVkInitParams*) {
        return rhi::xess::kXessResultSuccess;
    };
    h.table.destroy_context = [](rhi::xess::XessContextHandle*) { return rhi::xess::kXessResultSuccess; };
    h.table.execute = [](rhi::xess::XessContextHandle*, VkCommandBuffer cmd,
                         const rhi::xess::XessVkExecuteParams* p) {
        if (!p || !g_live_vk_mock) return rhi::xess::kXessResultErrorInvalidArgument;
        ++g_live_vk_mock->xess_evals;
        g_live_vk_mock->last_reset = p->reset_history;
        g_live_vk_mock->saw_all_images =
            (p->color_texture.image != VK_NULL_HANDLE &&
             p->depth_texture.image != VK_NULL_HANDLE &&
             p->velocity_texture.image != VK_NULL_HANDLE &&
             p->responsive_pixel_mask_texture.image != VK_NULL_HANDLE &&
             p->exposure_scale_texture.image != VK_NULL_HANDLE &&
             p->output_texture.image != VK_NULL_HANDLE);
        record_sync2_blit_color_to_output(
            cmd,
            p->color_texture.image, p->input_width, p->input_height,
            p->output_texture.image, p->output_texture.width, p->output_texture.height);
        return rhi::xess::kXessResultSuccess;
    };
    return h;
}

int run_process_capture(const std::vector<std::string>& args,
                        std::string* out_combined) {
    if (args.empty()) return -1;
    if (out_combined) out_combined->clear();
    const std::filesystem::path exe(args.front());
    std::vector<std::string> child_args(args.begin() + 1, args.end());
    auto res = core::os_run_process(exe, child_args, out_combined);
    if (!res) {
        return -1;
    }
    return *res;
}

std::string extract_json_object_payload(std::string_view combined) {
    size_t start = std::string_view::npos;
    if (!combined.empty() && combined.front() == '{') {
        start = 0u;
    } else {
        const size_t nl_brace = combined.find("\n{");
        if (nl_brace != std::string_view::npos) {
            start = nl_brace + 1u;
        } else {
            start = combined.find('{');
        }
    }
    const size_t end = combined.rfind('}');
    if (start == std::string_view::npos || end == std::string_view::npos || end < start) {
        return {};
    }
    return std::string(combined.substr(start, end - start + 1u));
}

std::vector<rhi::VulkanDeviceSummary> select_target_gpus() {
    auto enum_res = rhi::enumerate_vulkan_devices();
    std::vector<rhi::VulkanDeviceSummary> out;
    if (!enum_res) return out;
    for (const auto& d : *enum_res) {
        if (d.hardware_accelerated) {
            out.push_back(d);
        }
    }
    if (out.empty() && !enum_res->empty()) {
        out.push_back(enum_res->front()); // CI Lavapipe fallback
    }
    return out;
}

} // namespace

// ============================================================================
// Test 1: Multi-GPU (GPU0 NVIDIA + GPU1 AMD RADV, or CI Lavapipe) VVL + SyncVal
// All 6 Quality Modes + All 4 Requested Backends + Live Mock-ABI GPU Dispatch!
// ============================================================================
STRATUM_TEST(upscaler_gpu_multi_gpu_all_presets_backends_and_live_mock_abi) {
    const bool vvl_ready = ensure_host_vvl_layer_path();
    const auto gpus = select_target_gpus();
    STRATUM_EXPECT_FALSE(gpus.empty());

    const std::array<UpscalerQuality, 6> kAllQualities = {
        UpscalerQuality::NativeAA,
        UpscalerQuality::UltraQuality,
        UpscalerQuality::Quality,
        UpscalerQuality::Balanced,
        UpscalerQuality::Performance,
        UpscalerQuality::UltraPerformance
    };
    const std::array<UpscalerBackend, 4> kAllBackends = {
        UpscalerBackend::NativeTsr,
        UpscalerBackend::Dlss,
        UpscalerBackend::Fsr,
        UpscalerBackend::Xess
    };

    for (const auto& gpu : gpus) {
        std::printf("  [UpscalerGPU] Testing GPU[%u] %s (vendor=0x%04X, VVL+SyncVal=%s)\n",
                    gpu.index, gpu.device_name.c_str(), gpu.vendor_id,
                    vvl_ready ? "ON" : "OFF");
        {
            ecs::World world;
            assets::AssetRegistry assets;
            (void)build_upscaler_test_scene(world, assets);

            RendererConfig cfg = RendererConfig::nextgen_defaults();
            cfg.headless = true;
            cfg.width = 640u;
            cfg.height = 360u;
            cfg.device_selection.gpu_index = gpu.index;
            cfg.enable_validation = vvl_ready;
            cfg.require_validation = vvl_ready;
            cfg.enable_sync_validation = vvl_ready;
            cfg.enable_pipeline_cache = false;
            cfg.enable_particles = true;
            cfg.enable_upscaling = true;
            cfg.upscaler_backend = UpscalerBackend::NativeTsr;
            cfg.upscaler_quality = UpscalerQuality::Quality;
            cfg.upscaler_sharpness = 0.35f;

            Renderer renderer;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            // 1A. All 6 Quality Modes: exact render dimensions, spec mip-LOD bias, jitter phase count
            for (UpscalerQuality q : kAllQualities) {
                cfg.upscaler_backend = UpscalerBackend::NativeTsr;
                cfg.upscaler_quality = q;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                const UpscalerResolution expected = compute_upscaler_resolution(640u, 360u, q);
                STRATUM_EXPECT_EQ(renderer.render_width(), expected.render_width);
                STRATUM_EXPECT_EQ(renderer.render_height(), expected.render_height);
                for (uint32_t f = 0u; f < 3u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                const UpscalerStats ust = renderer.upscaler_stats();
                STRATUM_EXPECT_TRUE(ust.active);
                STRATUM_EXPECT_EQ(ust.render_width, expected.render_width);
                STRATUM_EXPECT_EQ(ust.render_height, expected.render_height);
                STRATUM_EXPECT_NEAR(ust.mip_lod_bias, expected.mip_lod_bias, 1e-4f);
                STRATUM_EXPECT_EQ(ust.jitter_phase_count, expected.jitter_phase_count);
                std::vector<uint8_t> rgba;
                uint32_t w = 0u, h = 0u;
                STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba, w, h).has_value());
                STRATUM_EXPECT_EQ(w, 640u);
                STRATUM_EXPECT_EQ(h, 360u);
                STRATUM_EXPECT_TRUE(is_non_blank_rgba8(rgba));
            }

            // 1B. All 4 Requested Backends (natural host probe + honest HardwareFeatureReport + clean fallback)
            cfg.upscaler_quality = UpscalerQuality::Quality;
            bool baseline_dlss_runtime = false;
            bool baseline_fsr_runtime = false;
            bool baseline_xess_runtime = false;
            bool have_baseline_runtimes = false;
            for (UpscalerBackend b : kAllBackends) {
                cfg.upscaler_backend = b;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                for (uint32_t f = 0u; f < 2u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                const rhi::HardwareFeatureReport rep = renderer.hardware_feature_report();
                STRATUM_EXPECT_EQ(rep.features.size(), 13u);
                STRATUM_EXPECT_EQ(rep.upscalers.size(), 4u);
                const auto* dlss_u = rep.find_upscaler("dlss");
                const auto* fsr_u = rep.find_upscaler("fsr");
                const auto* xess_u = rep.find_upscaler("xess");
                const auto* tsr_u = rep.find_upscaler("native_tsr");
                STRATUM_EXPECT_TRUE(dlss_u != nullptr && fsr_u != nullptr &&
                                    xess_u != nullptr && tsr_u != nullptr);
                // Vendor runtime_library_found must stay consistent & honest regardless of requested backend
                if (!have_baseline_runtimes) {
                    baseline_dlss_runtime = dlss_u->runtime_library_found;
                    baseline_fsr_runtime = fsr_u->runtime_library_found;
                    baseline_xess_runtime = xess_u->runtime_library_found;
                    have_baseline_runtimes = true;
                } else {
                    STRATUM_EXPECT_EQ(dlss_u->runtime_library_found, baseline_dlss_runtime);
                    STRATUM_EXPECT_EQ(fsr_u->runtime_library_found, baseline_fsr_runtime);
                    STRATUM_EXPECT_EQ(xess_u->runtime_library_found, baseline_xess_runtime);
                }
                STRATUM_EXPECT_FALSE(dlss_u->reason.empty());
                STRATUM_EXPECT_FALSE(fsr_u->reason.empty());
                STRATUM_EXPECT_FALSE(xess_u->reason.empty());
                STRATUM_EXPECT_EQ(rep.upscaler_requested, std::string(upscaler_backend_name(b)));
                STRATUM_EXPECT_EQ(rep.upscaler_quality, std::string("quality"));
                STRATUM_EXPECT_TRUE(rep.upscaler_render_width < rep.upscaler_display_width);
                STRATUM_EXPECT_TRUE(rep.upscaler_mip_lod_bias < 0.0f);
                STRATUM_EXPECT_TRUE(rep.upscaler_jitter_phase_count >= 16u);
            }

            // 1C. Live Vulkan GPU Mock-ABI Dispatch Verification for DLSS, FSR 3, and Intel XeSS!
            // Executes real vkCmdBlitImage with Sync2 barriers on the live VkCommandBuffer under VVL+SyncVal!
            LiveVkMockContext mock_ctx{};
            mock_ctx.vk = &renderer.context().vk();
            g_live_vk_mock = &mock_ctx;

            {
                ScopedDlssTestHook guard(make_live_dlss_hook());
                cfg.upscaler_backend = UpscalerBackend::Dlss;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                const UpscalerStats ust = renderer.upscaler_stats();
                STRATUM_EXPECT_EQ(ust.active_backend, UpscalerBackend::Dlss);
                STRATUM_EXPECT_FALSE(ust.used_fallback);
                STRATUM_EXPECT_TRUE(mock_ctx.dlss_evals >= 2u);
                STRATUM_EXPECT_TRUE(mock_ctx.saw_all_images);
                const auto rep = renderer.hardware_feature_report();
                const auto* dlss_r = rep.find_upscaler("dlss");
                STRATUM_EXPECT_TRUE(dlss_r != nullptr && dlss_r->active && dlss_r->hardware_supported);
            }
            {
                mock_ctx.saw_all_images = false;
                ScopedFsrTestHook guard(make_live_fsr_hook());
                cfg.upscaler_backend = UpscalerBackend::Fsr;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                const UpscalerStats ust = renderer.upscaler_stats();
                STRATUM_EXPECT_EQ(ust.active_backend, UpscalerBackend::Fsr);
                STRATUM_EXPECT_FALSE(ust.used_fallback);
                STRATUM_EXPECT_TRUE(mock_ctx.fsr_evals >= 2u);
                STRATUM_EXPECT_TRUE(mock_ctx.saw_all_images);
                const auto rep = renderer.hardware_feature_report();
                const auto* fsr_r = rep.find_upscaler("fsr");
                STRATUM_EXPECT_TRUE(fsr_r != nullptr && fsr_r->active && fsr_r->hardware_supported);
            }
            {
                mock_ctx.saw_all_images = false;
                ScopedXessTestHook guard(make_live_xess_hook());
                cfg.upscaler_backend = UpscalerBackend::Xess;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                const UpscalerStats ust = renderer.upscaler_stats();
                STRATUM_EXPECT_EQ(ust.active_backend, UpscalerBackend::Xess);
                STRATUM_EXPECT_FALSE(ust.used_fallback);
                STRATUM_EXPECT_TRUE(mock_ctx.xess_evals >= 2u);
                STRATUM_EXPECT_TRUE(mock_ctx.saw_all_images);
                const auto rep = renderer.hardware_feature_report();
                const auto* xess_r = rep.find_upscaler("xess");
                STRATUM_EXPECT_TRUE(xess_r != nullptr && xess_r->active && xess_r->hardware_supported);
            }
            g_live_vk_mock = nullptr;

            // Switch back to NativeTsr cleanly before shutdown so teardown never touches mock hooks
            cfg.upscaler_backend = UpscalerBackend::NativeTsr;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            if (renderer.context().validation_enabled()) {
                STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
                STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
            }
            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 2: PSNR/SSIM/Sharpness Superiority, Reactive & Transparency Masks,
// Anti-Ghosting on Moving Transparents/Particles, Camera-Cut Reset & PNG Dump
// ============================================================================
STRATUM_TEST(upscaler_gpu_quality_psnr_reactive_antighosting_and_camera_cut) {
    const bool vvl_ready = ensure_host_vvl_layer_path();
    const char* dump_env = std::getenv("STRATUM_UPSCALER_DUMP_DIR");
    const std::filesystem::path dump_dir = (dump_env && dump_env[0] != '\0')
        ? std::filesystem::path(dump_env)
        : std::filesystem::path{};

    {
        ecs::World world;
        assets::AssetRegistry assets;
        const UpscalerSceneHandles sc = build_upscaler_test_scene(world, assets);

        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.width = 1280u;
        cfg.height = 720u;
        cfg.enable_validation = vvl_ready;
        cfg.require_validation = vvl_ready;
        cfg.enable_sync_validation = vvl_ready;
        cfg.enable_pipeline_cache = false;
        cfg.enable_taa = false;
        cfg.enable_particles = true;
        cfg.enable_upscaling = false;

        Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        // 2A. Native 1280x720 reference (advance particles 6 ticks so they are live in-frame)
        std::vector<uint8_t> nat_rgba;
        uint32_t rw = 0u, rh = 0u;
        for (uint32_t f = 0u; f < 6u; ++f) {
            renderer.set_particle_step_params(1u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(nat_rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, 1280u);
        STRATUM_EXPECT_EQ(rh, 720u);
        maybe_dump_png(dump_dir, "native_720p.png", nat_rgba, rw, rh);

        // Freeze particles at exact same state (0 steps) for fair PSNR/SSIM comparison across upscalers!
        // 2B. Performance 0.5x Bilinear baseline
        cfg.enable_upscaling = true;
        cfg.upscaler_backend = UpscalerBackend::NativeTsr;
        cfg.upscaler_quality = UpscalerQuality::Performance;
        cfg.upscaler_bilinear_only = true;
        STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
        for (uint32_t f = 0u; f < 2u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> bil_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(bil_rgba, rw, rh).has_value());
        maybe_dump_png(dump_dir, "bilinear_perf.png", bil_rgba, rw, rh);

        // 2C. Performance 0.5x NativeTSR (sharpness = 0.0 vs 0.65)
        cfg.upscaler_bilinear_only = false;
        cfg.upscaler_sharpness = 0.0f;
        STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
        for (uint32_t f = 0u; f < 20u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> perf_nosharp_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(perf_nosharp_rgba, rw, rh).has_value());

        cfg.upscaler_sharpness = 0.55f;
        STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
        for (uint32_t f = 0u; f < 20u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> perf_tsr_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(perf_tsr_rgba, rw, rh).has_value());
        maybe_dump_png(dump_dir, "tsr_performance.png", perf_tsr_rgba, rw, rh);

        // 2D. Quality 0.67x NativeTSR + RCAS
        cfg.upscaler_quality = UpscalerQuality::Quality;
        cfg.upscaler_sharpness = 0.35f;
        STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
        for (uint32_t f = 0u; f < 18u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> qual_tsr_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(qual_tsr_rgba, rw, rh).has_value());
        maybe_dump_png(dump_dir, "tsr_quality.png", qual_tsr_rgba, rw, rh);

        // Compute PSNR, SSIM, and Laplacian sharpness
        const auto nat_rgb = rgba8_to_rgb24(nat_rgba);
        const auto bil_rgb = rgba8_to_rgb24(bil_rgba);
        const auto perf_nosharp_rgb = rgba8_to_rgb24(perf_nosharp_rgba);
        const auto perf_tsr_rgb = rgba8_to_rgb24(perf_tsr_rgba);
        const auto qual_tsr_rgb = rgba8_to_rgb24(qual_tsr_rgba);

        const double psnr_bil = compute_rgb_psnr_db(nat_rgb, bil_rgb);
        const double psnr_perf = compute_rgb_psnr_db(nat_rgb, perf_tsr_rgb);
        const double psnr_qual = compute_rgb_psnr_db(nat_rgb, qual_tsr_rgb);
        const double ssim_bil = compute_rgb_ssim(nat_rgb, bil_rgb, 1280u, 720u);
        const double ssim_perf = compute_rgb_ssim(nat_rgb, perf_tsr_rgb, 1280u, 720u);
        const double ssim_qual = compute_rgb_ssim(nat_rgb, qual_tsr_rgb, 1280u, 720u);
        const double sharp_nosharp = compute_rgb_laplacian_sharpness(perf_nosharp_rgb, 1280u, 720u);
        const double sharp_rcas = compute_rgb_laplacian_sharpness(perf_tsr_rgb, 1280u, 720u);

        std::printf("  [UpscalerGPU] 720p Metrics | Bilinear: PSNR=%.2fdB SSIM=%.4f | Perf TSR+RCAS: PSNR=%.2fdB SSIM=%.4f | "
                    "Quality TSR+RCAS: PSNR=%.2fdB SSIM=%.4f | Sharpness RCAS 0.0->0.55: %.1f -> %.1f\n",
                    psnr_bil, ssim_bil, psnr_perf, ssim_perf, psnr_qual, ssim_qual, sharp_nosharp, sharp_rcas);

        STRATUM_EXPECT_TRUE(psnr_perf > psnr_bil + 1.0);
        STRATUM_EXPECT_TRUE(psnr_qual > psnr_bil + 2.0);
        STRATUM_EXPECT_TRUE(ssim_perf > ssim_bil);
        STRATUM_EXPECT_TRUE(ssim_qual > ssim_bil);
        STRATUM_EXPECT_TRUE(sharp_rcas > sharp_nosharp * 1.03);

        // 2E. Inspect real GPU ReactiveMask + TransparencyMask attachments & DebugViewMode::ReactiveMask!
        std::vector<uint8_t> react_prev, transp_prev;
        uint32_t mw = 0u, mh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_attachment_preview_rgba8("ReactiveMask", 1280u, react_prev, mw, mh).has_value());
        STRATUM_EXPECT_TRUE(is_non_blank_rgba8(react_prev));
        maybe_dump_png(dump_dir, "reactive_mask_raw.png", react_prev, mw, mh);

        STRATUM_EXPECT_TRUE(renderer.readback_attachment_preview_rgba8("TransparencyMask", 1280u, transp_prev, mw, mh).has_value());
        STRATUM_EXPECT_TRUE(is_non_blank_rgba8(transp_prev));
        maybe_dump_png(dump_dir, "transparency_mask_raw.png", transp_prev, mw, mh);

        renderer.set_debug_view_mode(rhi::DebugViewMode::ReactiveMask);
        renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        std::vector<uint8_t> react_view_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(react_view_rgba, rw, rh).has_value());
        STRATUM_EXPECT_TRUE(is_non_blank_rgba8(react_view_rgba));
        STRATUM_EXPECT_TRUE(compute_rgba_mae(qual_tsr_rgba, react_view_rgba) > 4.0);
        maybe_dump_png(dump_dir, "reactive_mask_view.png", react_view_rgba, rw, rh);
        renderer.set_debug_view_mode(rhi::DebugViewMode::Lit);

        // 2F. Reactive-Mask Anti-Ghosting on rapidly moving translucent glass panel + particle emitter
        // Move glass & particles rapidly across the scene and verify the vacated region recovers cleanly!
        auto* glass_tf = world.get<ecs::TransformComponent>(sc.moving_glass);
        auto* part_tf = world.get<ecs::TransformComponent>(sc.particle_ent);
        STRATUM_EXPECT_TRUE(glass_tf != nullptr && part_tf != nullptr);
        // Capture clean reference with glass/particles moved far out of frame
        glass_tf->position = Float3{25.0f, 1.65f, 1.9f};
        glass_tf->dirty = true;
        part_tf->position = Float3{25.0f, 1.4f, 2.2f};
        part_tf->dirty = true;
        ecs::propagate_transforms(world);
        renderer.reset_upscaler_history();
        for (uint32_t f = 0u; f < 6u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> clean_bg_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(clean_bg_rgba, rw, rh).has_value());

        // Now place glass at center, converge 6 frames, then sweep it rapidly right by 3.5 units over 2 frames
        glass_tf->position = Float3{0.0f, 1.65f, 2.1f};
        glass_tf->dirty = true;
        ecs::propagate_transforms(world);
        for (uint32_t f = 0u; f < 6u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        glass_tf->position = Float3{4.2f, 1.65f, 2.1f};
        glass_tf->dirty = true;
        ecs::propagate_transforms(world);
        for (uint32_t f = 0u; f < 2u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> after_move_rgba;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(after_move_rgba, rw, rh).has_value());
        // Measure wake residual MAE in central vacated box [540..740, 260..460] vs clean background
        double wake_err = 0.0;
        uint64_t wake_cnt = 0ULL;
        for (uint32_t y = 260u; y < 460u; ++y) {
            for (uint32_t x = 540u; x < 740u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 1280u + x) * 4u;
                for (size_t c = 0u; c < 3u; ++c) {
                    wake_err += std::abs(static_cast<double>(after_move_rgba[idx + c]) -
                                         static_cast<double>(clean_bg_rgba[idx + c]));
                }
                wake_cnt += 3ULL;
            }
        }
        const double wake_mae = wake_err / static_cast<double>(wake_cnt);
        std::printf("  [UpscalerGPU] Translucent wake anti-ghosting residual MAE=%.2f (threshold < 18.0)\n", wake_mae);
        STRATUM_EXPECT_TRUE(wake_mae < 18.0);

        // 2G. Camera-Cut / Teleport & FOV-Jump 1-Frame History Reset (zero ghost frames!)
        const uint64_t cuts_before = renderer.upscaler_stats().camera_cut_reset_count;
        auto* cam_tf = world.get<ecs::TransformComponent>(sc.camera);
        auto* cam_cc = world.get<ecs::CameraComponent>(sc.camera);
        STRATUM_EXPECT_TRUE(cam_tf != nullptr && cam_cc != nullptr);

        // Teleport camera 20m away looking at completely different angle -> must trigger automatic history reset!
        cam_tf->position = Float3{22.0f, 3.5f, 8.2f};
        cam_tf->rotation = Quat::from_euler_xyz(-0.10f, 0.85f, 0.0f);
        cam_tf->dirty = true;
        ecs::propagate_transforms(world);
        renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        std::vector<uint8_t> cut_frame0;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(cut_frame0, rw, rh).has_value());
        const uint64_t cuts_after_tp = renderer.upscaler_stats().camera_cut_reset_count;
        STRATUM_EXPECT_TRUE(cuts_after_tp > cuts_before);

        // Render settled reference at the teleport destination and compare frame 0 vs settled (must have zero ghost bleed!)
        for (uint32_t f = 0u; f < 6u; ++f) {
            renderer.set_particle_step_params(0u, 1.0f / 60.0f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        std::vector<uint8_t> cut_settled;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(cut_settled, rw, rh).has_value());
        const double cut_mae = compute_rgba_mae(cut_frame0, cut_settled);
        std::printf("  [UpscalerGPU] Camera-cut 1st-frame vs settled MAE=%.2f (resets %llu->%llu)\n",
                    cut_mae,
                    static_cast<unsigned long long>(cuts_before),
                    static_cast<unsigned long long>(cuts_after_tp));
        STRATUM_EXPECT_TRUE(cut_mae < 6.0);

        // Explicit CameraComponent::force_history_reset + FOV jump detection
        cam_cc->fov_y_deg = 85.0f;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        const uint64_t cuts_after_fov = renderer.upscaler_stats().camera_cut_reset_count;
        STRATUM_EXPECT_TRUE(cuts_after_fov > cuts_after_tp);

        cam_cc->force_history_reset = true;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        const uint64_t cuts_after_force = renderer.upscaler_stats().camera_cut_reset_count;
        STRATUM_EXPECT_TRUE(cuts_after_force > cuts_after_fov);

        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }
        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// Test 3: CLI `stratum info --json`, MCP `render.capabilities`, and Live Games
// (`aether_citadel` & `solaris_vanguard` with --upscaler auto --upscaler-quality quality)
// ============================================================================
STRATUM_TEST(upscaler_gpu_cli_mcp_and_live_games_integration) {
    // 3A. MCP render.capabilities reports all 4 upscalers honestly
    {
        mcp::AuthoringSession session;
        session.set_gpu_backend(mcp::create_vulkan_mcp_backend());

        scene::JsonValue args = scene::JsonValue::make_object();
        args.set("p3_all", true);
        args.set("upscaler_backend", "xess");
        args.set("upscaler_quality", "balanced");
        auto res = session.call_tool("render.capabilities", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        const auto* hfr = res->find("hardware_feature_report");
        STRATUM_EXPECT_TRUE(hfr != nullptr && hfr->is_object());
        const auto* ups = hfr->find("upscalers");
        STRATUM_EXPECT_TRUE(ups != nullptr && ups->is_array() && ups->array_val.size() == 4u);
        const auto* uq = hfr->find("upscaler_quality");
        STRATUM_EXPECT_TRUE(uq != nullptr && uq->is_string() && uq->string_val == "balanced");
        session.set_gpu_backend(nullptr);
    }

    // 3B. `stratum info --json` exposes all 4 upscalers in upscaler_probe.upscalers
#if defined(STRATUM_CLI_PATH)
    {
        std::string combined_out;
        const int rc = run_process_capture({STRATUM_CLI_PATH, "info", "--json"}, &combined_out);
        STRATUM_EXPECT_EQ(rc, 0);
        const std::string json_payload = extract_json_object_payload(combined_out);
        auto parsed = scene::parse_json(json_payload);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        const auto* up = parsed->find("upscaler_probe");
        STRATUM_EXPECT_TRUE(up != nullptr && up->is_object());
        const auto* arr = up->find("upscalers");
        STRATUM_EXPECT_TRUE(arr != nullptr && arr->is_array() && arr->array_val.size() == 4u);
    }
#endif

    // 3C. Live Aether Citadel (--p3-all --upscaler auto --upscaler-quality quality --verify-completion)
#if defined(STRATUM_AETHER_CITADEL_PATH)
    {
        TempDirGuard tmp("aether");
        const std::filesystem::path rep_path = tmp.dir / "aether_upscaler.json";
        std::string combined_out;
        const int rc = run_process_capture({
            STRATUM_AETHER_CITADEL_PATH,
            "--headless", "--p3-all",
            "--upscaler", "auto",
            "--upscaler-quality", "quality",
            "--upscaler-sharpness", "0.45",
            "--width", "640", "--height", "360",
            "--verify-completion",
            "--json-report", rep_path.string()
        }, &combined_out);
        if (rc != 0) {
            std::fprintf(stderr, "aether_citadel failed rc=%d\noutput:\n%s\n", rc, combined_out.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);
        std::ifstream ifs(rep_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value());
        const auto* passed = parsed->find("passed");
        STRATUM_EXPECT_TRUE(passed != nullptr && passed->is_bool() && passed->bool_val);
        const auto* up = parsed->find("upscaler");
        STRATUM_EXPECT_TRUE(up != nullptr && up->is_object());
        STRATUM_EXPECT_TRUE(up->find("enabled") && up->find("enabled")->bool_val);
        STRATUM_EXPECT_EQ(up->find("quality")->string_val, std::string("quality"));
        STRATUM_EXPECT_TRUE(up->find("render_width")->number_val < up->find("display_width")->number_val);
        STRATUM_EXPECT_TRUE(up->find("mip_lod_bias")->number_val < 0.0);
        STRATUM_EXPECT_TRUE(up->find("jitter_phase_count")->number_val >= 16.0);
    }
#endif

    // 3D. Live Solaris Vanguard (--p3-all --upscaler auto --upscaler-quality quality --verify-completion)
#if defined(STRATUM_SOLARIS_VANGUARD_PATH)
    {
        TempDirGuard tmp("solaris");
        const std::filesystem::path rep_path = tmp.dir / "solaris_upscaler.json";
        std::string combined_out;
        const int rc = run_process_capture({
            STRATUM_SOLARIS_VANGUARD_PATH,
            "--headless", "--p3-all",
            "--upscaler", "auto",
            "--upscaler-quality", "quality",
            "--upscaler-sharpness", "0.45",
            "--width", "640", "--height", "360",
            "--verify-completion",
            "--json-report", rep_path.string()
        }, &combined_out);
        if (rc != 0) {
            std::fprintf(stderr, "solaris_vanguard failed rc=%d\noutput:\n%s\n", rc, combined_out.c_str());
        }
        STRATUM_EXPECT_EQ(rc, 0);
        std::ifstream ifs(rep_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        auto parsed = scene::parse_json(ss.str());
        STRATUM_EXPECT_TRUE(parsed.has_value());
        const auto* passed = parsed->find("passed");
        STRATUM_EXPECT_TRUE(passed != nullptr && passed->is_bool() && passed->bool_val);
        const auto* up = parsed->find("upscaler");
        STRATUM_EXPECT_TRUE(up != nullptr && up->is_object());
        STRATUM_EXPECT_TRUE(up->find("enabled") && up->find("enabled")->bool_val);
        STRATUM_EXPECT_EQ(up->find("quality")->string_val, std::string("quality"));
        STRATUM_EXPECT_TRUE(up->find("render_width")->number_val < up->find("display_width")->number_val);
        STRATUM_EXPECT_TRUE(up->find("mip_lod_bias")->number_val < 0.0);
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_upscaler_gpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
