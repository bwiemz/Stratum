#include "stratum/animation/animation_system.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/meshlet.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/assets/virtual_texture.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/render/render_graph.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/render/rt_core.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/ui/ui_renderer.hpp"
#if defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#include "stratum/test/image_regression.hpp"
#include "stratum/test/test_harness.hpp"
#include "stratum/test/visual_regression.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <cstring>
#include <filesystem>
#include <fstream>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <string>
#include <unordered_set>
#include <vector>

using namespace stratum;
using namespace stratum::render;
using namespace stratum::rhi;

namespace {

bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

Quat make_look_at_quat(Float3 pos, Float3 target) {
    Vec3 fwd = normalize(Vec3(target) - Vec3(pos));
    Vec3 up(0.0f, 1.0f, 0.0f);
    if (std::abs(dot(fwd, up)) > 0.99f) {
        up = Vec3(0.0f, 0.0f, -1.0f);
    }
    Vec3 right = normalize(cross(fwd, up));
    Vec3 cam_up = cross(right, fwd);
    // Rotation whose +X = right, +Y = cam_up, +Z = -fwd
    Vec3 z = -fwd;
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

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static uint64_t seq = 0;
        path = std::filesystem::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) +
                "_" + std::to_string(++seq));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

uint32_t crc32_ieee(std::span<const uint8_t> data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (uint8_t b : data) {
        crc ^= b;
        for (int i = 0; i < 8; ++i) {
            const uint32_t mask = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ mask;
        }
    }
    return ~crc;
}

uint32_t adler32_calc(std::span<const uint8_t> data) {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    for (uint8_t b : data) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_png_chunk(std::vector<uint8_t>& out, const char type[4], std::span<const uint8_t> data) {
    push_be32(out, static_cast<uint32_t>(data.size()));
    const size_t crc_start = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data.begin(), data.end());
    const uint32_t crc = crc32_ieee(std::span<const uint8_t>(out.data() + crc_start, 4 + data.size()));
    push_be32(out, crc);
}

std::vector<uint8_t> build_stored_rgba_png(uint32_t w, uint32_t h, std::span<const uint8_t> rgba) {
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(6); // RGBA
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    push_png_chunk(png, "IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1u + w * 4u));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0); // filter None
        const size_t row_off = static_cast<size_t>(y) * w * 4u;
        raw.insert(raw.end(),
                   rgba.begin() + static_cast<std::ptrdiff_t>(row_off),
                   rgba.begin() + static_cast<std::ptrdiff_t>(row_off + w * 4u));
    }

    std::vector<uint8_t> zlib;
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    zlib.push_back(0x01); // BFINAL=1, BTYPE=00 (stored)
    const uint16_t raw_len = static_cast<uint16_t>(raw.size());
    const uint16_t nlen = static_cast<uint16_t>(~raw_len);
    zlib.push_back(static_cast<uint8_t>(raw_len & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((raw_len >> 8) & 0xFFu));
    zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
    zlib.insert(zlib.end(), raw.begin(), raw.end());
    push_be32(zlib, adler32_calc(raw));
    push_png_chunk(png, "IDAT", zlib);
    push_png_chunk(png, "IEND", {});
    return png;
}

std::vector<uint8_t> read_ppm_verify_nonuniform(const std::filesystem::path& ppm_path,
                                                uint32_t expected_w,
                                                uint32_t expected_h) {
    std::ifstream ifs(ppm_path, std::ios::binary);
    STRATUM_EXPECT_TRUE(ifs.is_open());
    if (!ifs.is_open()) {
        return {};
    }
    std::string magic;
    uint32_t pw = 0, ph = 0, pmax = 0;
    ifs >> magic >> pw >> ph >> pmax;
    char nl = 0;
    ifs.get(nl);
    STRATUM_EXPECT_EQ(magic, std::string("P6"));
    STRATUM_EXPECT_EQ(pw, expected_w);
    STRATUM_EXPECT_EQ(ph, expected_h);
    STRATUM_EXPECT_EQ(pmax, 255u);

    std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3u);
    ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), pixels.size());

    std::unordered_set<uint32_t> unique_colors;
    for (size_t i = 0; i + 2 < pixels.size(); i += 3) {
        const uint32_t rgb = (static_cast<uint32_t>(pixels[i]) << 16) |
                             (static_cast<uint32_t>(pixels[i + 1]) << 8) |
                             static_cast<uint32_t>(pixels[i + 2]);
        unique_colors.insert(rgb);
        if (unique_colors.size() > 64) break;
    }
    STRATUM_EXPECT_TRUE(unique_colors.size() > 32);
    return pixels;
}

} // namespace

STRATUM_TEST(vk_abi_and_gpu_structs_layout) {
    STRATUM_EXPECT_EQ(sizeof(VkDrawIndexedIndirectCommand), 20u);
    STRATUM_EXPECT_EQ(sizeof(VkImageMemoryBarrier2), 96u);
    STRATUM_EXPECT_EQ(sizeof(VkRenderingInfo), 72u);
    STRATUM_EXPECT_EQ(sizeof(VkPhysicalDeviceMemoryBudgetPropertiesEXT), 272u);
    STRATUM_EXPECT_EQ(sizeof(GpuInstanceData), 64u);
    STRATUM_EXPECT_EQ(sizeof(GpuMeshDesc), 32u);
    STRATUM_EXPECT_EQ(sizeof(GpuMeshLodDesc), 112u);
    STRATUM_EXPECT_EQ(sizeof(GpuMaterialData), 96u);
    STRATUM_EXPECT_EQ(sizeof(GpuLightData), 96u);
    STRATUM_EXPECT_EQ(sizeof(GpuClusterHeader), 16u);
    STRATUM_EXPECT_EQ(sizeof(ClusterAabb), 32u);
    STRATUM_EXPECT_EQ(sizeof(assets::MeshletDesc), 32u);
    STRATUM_EXPECT_EQ(sizeof(assets::MeshLodInfo), 32u);
    STRATUM_EXPECT_EQ(sizeof(assets::StTexHeader), 24u);
}

STRATUM_TEST(render_graph_culling_and_transient_aliasing) {
    RenderGraph rg;

    RGImageDesc desc_a{};
    desc_a.name = "TransientA";
    desc_a.width = 512;
    desc_a.height = 512;
    desc_a.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    const RGImageHandle img_a = rg.create_image(desc_a);

    RGImageDesc desc_b = desc_a;
    desc_b.name = "TransientB";
    const RGImageHandle img_b = rg.create_image(desc_b);

    RGImageDesc desc_c = desc_a;
    desc_c.name = "TransientC";
    const RGImageHandle img_c = rg.create_image(desc_c);

    RGImageDesc desc_dead = desc_a;
    desc_dead.name = "UnusedTransient";
    const RGImageHandle img_dead = rg.create_image(desc_dead);

    RGImageDesc desc_out = desc_a;
    desc_out.name = "FinalOut";
    desc_out.format = VK_FORMAT_R8G8B8A8_UNORM;
    const RGImageHandle img_out = rg.create_image(desc_out);
    rg.mark_output(img_out);

    rg.add_compute_pass(
        "Pass0_WriteA",
        [&](RGPassBuilder& b) { b.write(img_a, RGUsage::StorageWrite); },
        nullptr);

    rg.add_graphics_pass(
        "DeadPass_Unused",
        [&](RGPassBuilder& b) { b.write(img_dead, RGUsage::ColorAttachment); },
        nullptr);

    rg.add_compute_pass(
        "Pass1_A_to_B",
        [&](RGPassBuilder& b) {
            b.read(img_a, RGUsage::ShaderRead);
            b.write(img_b, RGUsage::StorageWrite);
        },
        nullptr);

    rg.add_compute_pass(
        "Pass2_B_to_C",
        [&](RGPassBuilder& b) {
            b.read(img_b, RGUsage::ShaderRead);
            b.write(img_c, RGUsage::StorageWrite);
        },
        nullptr);

    rg.add_compute_pass(
        "Pass3_C_to_Out",
        [&](RGPassBuilder& b) {
            b.read(img_c, RGUsage::ShaderRead);
            b.write(img_out, RGUsage::StorageWrite);
        },
        nullptr);

    auto st = rg.compile(nullptr);
    STRATUM_EXPECT_TRUE(st.has_value());
    STRATUM_EXPECT_EQ(rg.total_pass_count(), 5u);
    STRATUM_EXPECT_EQ(rg.compiled_pass_count(), 4u);
    STRATUM_EXPECT_EQ(rg.culled_pass_count(), 1u);
    STRATUM_EXPECT_TRUE(rg.is_pass_culled("DeadPass_Unused"));
    STRATUM_EXPECT_FALSE(rg.is_pass_culled("Pass0_WriteA"));
    STRATUM_EXPECT_FALSE(rg.image_lifetime(img_dead).alive);
    STRATUM_EXPECT_TRUE(rg.image_lifetime(img_a).alive);
    STRATUM_EXPECT_EQ(rg.image_lifetime(img_a).first_pass, 0u);
    STRATUM_EXPECT_EQ(rg.image_lifetime(img_a).last_pass, 1u);
    STRATUM_EXPECT_EQ(rg.image_lifetime(img_c).first_pass, 2u);
    STRATUM_EXPECT_EQ(rg.image_lifetime(img_c).last_pass, 3u);

    // img_a [0,1] and img_c [2,3] do not overlap -> must alias and save memory!
    STRATUM_EXPECT_TRUE(rg.alias_savings_bytes() > 0ULL);
    STRATUM_EXPECT_TRUE(rg.total_aliased_bytes() < rg.total_unaliased_bytes());
}

STRATUM_TEST(render_graph_live_vulkan_aliasing) {
    VkContext ctx;
    VkContextConfig cfg{};
    cfg.enable_validation = false;
    cfg.enable_surface = false;
    cfg.initial_slab_bytes = 2ULL * 1024ULL * 1024ULL;
    cfg.slab_bytes = 4ULL * 1024ULL * 1024ULL;

    auto init_st = ctx.init(cfg);
    STRATUM_EXPECT_TRUE(init_st.has_value());

    RenderGraph rg;
    RGImageDesc d{};
    d.width = 256;
    d.height = 256;
    d.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    d.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    d.aspect = VK_IMAGE_ASPECT_COLOR_BIT;

    d.name = "LiveA";
    const RGImageHandle a = rg.create_image(d);
    d.name = "LiveB";
    const RGImageHandle b = rg.create_image(d);
    d.name = "LiveC";
    const RGImageHandle c = rg.create_image(d);
    rg.mark_output(c);

    rg.add_compute_pass("P0", [&](RGPassBuilder& pb) { pb.write(a, RGUsage::StorageWrite); }, nullptr);
    rg.add_compute_pass("P1", [&](RGPassBuilder& pb) {
        pb.read(a, RGUsage::ShaderRead);
        pb.write(b, RGUsage::StorageWrite);
    }, nullptr);
    rg.add_compute_pass("P2", [&](RGPassBuilder& pb) {
        pb.read(b, RGUsage::ShaderRead);
        pb.write(c, RGUsage::StorageWrite);
    }, nullptr);

    auto comp_st = rg.compile(&ctx);
    STRATUM_EXPECT_TRUE(comp_st.has_value());
    STRATUM_EXPECT_NE(rg.get_image(a), VK_NULL_HANDLE);
    STRATUM_EXPECT_NE(rg.get_image_view(c), VK_NULL_HANDLE);
    STRATUM_EXPECT_TRUE(rg.alias_savings_bytes() > 0ULL);

    rg.reset(&ctx);
    ctx.shutdown();
}

STRATUM_TEST(headless_gpu_driven_pbr_shadow_tonemap_and_cull) {
    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(plane_id.has_value());

        // Camera at (0, 4, 12) looking at (0, 1, 0)
        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = {0.0f, 4.0f, 12.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 1.0f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});
        }

        // Directional sun
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.5f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
        }

        auto spawn_obj = [&](uint64_t mesh_id, Float3 pos, Float3 scale, Float4 albedo, float metallic, float roughness) {
            ecs::Entity e = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = pos;
            tf.scale = scale;
            world.add_component(e, tf);
            ecs::MeshRendererComponent mr;
            mr.mesh_asset_id = mesh_id;
            mr.visible = true;
            world.add_component(e, mr);
            ecs::MaterialComponent mc;
            mc.base_color = albedo;
            mc.metallic = metallic;
            mc.roughness = roughness;
            world.add_component(e, mc);
        };

        // 4 objects visible to both main camera and shadow map:
        spawn_obj(*plane_id,  {0.0f, 0.0f, 0.0f},   {20.0f, 1.0f, 20.0f}, {0.4f, 0.45f, 0.5f, 1.0f}, 0.0f, 0.8f);
        spawn_obj(*cube_id,   {-1.5f, 1.0f, 0.0f},  {1.5f, 1.5f, 1.5f},  {0.9f, 0.25f, 0.15f, 1.0f}, 0.1f, 0.35f);
        spawn_obj(*sphere_id, {1.5f, 1.2f, 0.5f},   {1.5f, 1.5f, 1.5f},  {0.15f, 0.65f, 0.95f, 1.0f}, 0.85f, 0.2f);
        spawn_obj(*cube_id,   {0.0f, 0.5f, -3.0f},  {1.2f, 1.0f, 1.2f},  {0.25f, 0.85f, 0.35f, 1.0f}, 0.2f, 0.5f);

        // 1 off-camera shadow caster: behind camera at (0, 2, 16) -> outside camera frustum, INSIDE light ortho frustum!
        spawn_obj(*cube_id,   {0.0f, 2.0f, 16.0f},  {1.0f, 1.0f, 1.0f},  {0.8f, 0.8f, 0.2f, 1.0f}, 0.0f, 0.5f);

        // 1 far-away object: outside BOTH camera and shadow frustums!
        spawn_obj(*cube_id,   {500.0f, 0.0f, 500.0f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, 0.0f, 0.5f);

        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.enable_validation = true; // Should gracefully skip if layer is missing

        auto init_st = renderer.init(cfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());

        FrameStats stats{};
        for (int i = 0; i < 4; ++i) {
            auto res = renderer.render_world(world, assets);
            STRATUM_EXPECT_TRUE(res.has_value());
            stats = *res;
        }

        // Verify non-stalling readback already populated GPU stats by frame 3/4
        STRATUM_EXPECT_TRUE(stats.total_gpu_ms > 0.0f);
        STRATUM_EXPECT_EQ(stats.main_visible_draws, 4u);
        STRATUM_EXPECT_EQ(stats.shadow_visible_draws, 5u);

        // Flush final frame timestamps & draw counts
        auto flush_st = renderer.flush_and_readback_stats(stats);
        STRATUM_EXPECT_TRUE(flush_st.has_value());

        STRATUM_EXPECT_EQ(stats.total_instances, 6u);
        STRATUM_EXPECT_EQ(stats.main_visible_draws, 4u);
        STRATUM_EXPECT_EQ(stats.shadow_visible_draws, 5u);
        STRATUM_EXPECT_TRUE(stats.total_gpu_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats.pbr_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats.tonemap_ms > 0.0f);

        const VramStats vram = renderer.vram_stats();
        STRATUM_EXPECT_TRUE(vram.tracked_allocated_bytes > 0ULL);
        STRATUM_EXPECT_TRUE(vram.tracked_used_bytes > 0ULL);
        STRATUM_EXPECT_TRUE(vram.tracked_peak_bytes >= vram.tracked_used_bytes);

        const std::filesystem::path ppm_path = std::filesystem::temp_directory_path() / "stratum_test_render.ppm";
        auto ppm_st = renderer.dump_ppm(ppm_path);
        STRATUM_EXPECT_TRUE(ppm_st.has_value());

        // Verify PPM format and non-constant RGB pixels
        {
            std::ifstream ifs(ppm_path, std::ios::binary);
            STRATUM_EXPECT_TRUE(ifs.is_open());
            std::string magic;
            uint32_t pw = 0, ph = 0, pmax = 0;
            ifs >> magic >> pw >> ph >> pmax;
            char nl = 0;
            ifs.get(nl);
            STRATUM_EXPECT_EQ(magic, std::string("P6"));
            STRATUM_EXPECT_EQ(pw, 320u);
            STRATUM_EXPECT_EQ(ph, 240u);
            STRATUM_EXPECT_EQ(pmax, 255u);

            std::vector<uint8_t> pixels(static_cast<size_t>(pw) * ph * 3);
            ifs.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
            STRATUM_EXPECT_EQ(static_cast<size_t>(ifs.gcount()), pixels.size());

            std::unordered_set<uint32_t> unique_colors;
            for (size_t i = 0; i < pixels.size(); i += 3) {
                const uint32_t rgb = (static_cast<uint32_t>(pixels[i]) << 16) |
                                     (static_cast<uint32_t>(pixels[i + 1]) << 8) |
                                     static_cast<uint32_t>(pixels[i + 2]);
                unique_colors.insert(rgb);
                if (unique_colors.size() > 64) break;
            }
            STRATUM_EXPECT_TRUE(unique_colors.size() > 32);
        }
        std::filesystem::remove(ppm_path);

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(render_graph_war_ordering_and_culling) {
    RenderGraph rg;

    const RGBufferHandle shared_buf = rg.import_buffer("SharedBuf", VK_NULL_HANDLE, 1024);
    RGBufferDesc aux_desc{};
    aux_desc.name = "AuxBuf";
    aux_desc.size = 512;
    const RGBufferHandle aux_buf = rg.create_buffer(aux_desc);
    rg.mark_output(shared_buf);

    std::vector<int> exec_order;

    // Pass 0: writes aux_buf
    rg.add_compute_pass(
        "ProducerAux",
        [&](RGPassBuilder& b) { b.write(aux_buf, RGUsage::StorageWrite); },
        [&](VkCommandBuffer, const RenderGraph&) { exec_order.push_back(0); });

    // Pass 1: reads shared_buf (initial contents) and aux_buf -> must stay alive & run BEFORE OverwriteShared
    rg.add_compute_pass(
        "ReadShared",
        [&](RGPassBuilder& b) {
            b.read(aux_buf, RGUsage::StorageRead);
            b.read(shared_buf, RGUsage::StorageRead);
        },
        [&](VkCommandBuffer, const RenderGraph&) { exec_order.push_back(1); });

    // Pass 2: overwrites shared_buf (marked output) -> WAR dependency on Pass 1
    rg.add_compute_pass(
        "OverwriteShared",
        [&](RGPassBuilder& b) { b.write(shared_buf, RGUsage::StorageWrite); },
        [&](VkCommandBuffer, const RenderGraph&) { exec_order.push_back(2); });

    auto st = rg.compile(nullptr);
    STRATUM_EXPECT_TRUE(st.has_value());
    STRATUM_EXPECT_EQ(rg.compiled_pass_count(), 3u);
    STRATUM_EXPECT_EQ(rg.culled_pass_count(), 0u);
    STRATUM_EXPECT_FALSE(rg.is_pass_culled("ProducerAux"));
    STRATUM_EXPECT_FALSE(rg.is_pass_culled("ReadShared"));
    STRATUM_EXPECT_FALSE(rg.is_pass_culled("OverwriteShared"));

    rhi::VkDispatchTable dummy_vk{};
    rg.execute(VK_NULL_HANDLE, dummy_vk);
    STRATUM_EXPECT_EQ(exec_order.size(), 3u);
    if (exec_order.size() == 3u) {
        STRATUM_EXPECT_EQ(exec_order[0], 0);
        STRATUM_EXPECT_EQ(exec_order[1], 1);
        STRATUM_EXPECT_EQ(exec_order[2], 2);
    }
}

STRATUM_TEST(texture_decoding_and_meshlet_lod_generation) {
    TempDirGuard tmp("render_tex_meshlet");

    {
        // 1. Procedural textures
        const char* proc_uris[] = {
            "tex://white", "tex://flat_normal", "tex://default_orm",
            "tex://checker", "tex://grid_orm", "tex://brick_normal"
        };
        for (const char* uri : proc_uris) {
            auto tex = assets::generate_procedural_texture(uri);
            STRATUM_EXPECT_TRUE(tex.has_value());
            if (tex) {
                STRATUM_EXPECT_TRUE(tex->width > 0u && tex->height > 0u);
                STRATUM_EXPECT_EQ(tex->rgba8.size(), static_cast<size_t>(tex->width) * tex->height * 4u);
            }
        }

        // 2. .sttex save/load roundtrip
        auto checker = assets::generate_procedural_texture("tex://checker");
        STRATUM_EXPECT_TRUE(checker.has_value());
        const auto sttex_path = tmp.path / "checker.sttex";
        STRATUM_EXPECT_TRUE(assets::save_sttex(sttex_path, *checker).has_value());
        auto sttex_back = assets::load_sttex(sttex_path);
        STRATUM_EXPECT_TRUE(sttex_back.has_value());
        if (sttex_back) {
            STRATUM_EXPECT_EQ(sttex_back->width, checker->width);
            STRATUM_EXPECT_EQ(sttex_back->height, checker->height);
            STRATUM_EXPECT_TRUE(sttex_back->rgba8 == checker->rgba8);
        }

        // 3. PPM (P6) decode
        const std::string ppm_hdr = "P6\n2 2\n255\n";
        std::vector<uint8_t> ppm_bytes(ppm_hdr.begin(), ppm_hdr.end());
        const std::array<uint8_t, 12> ppm_rgb = {
            255, 0, 0,    0, 255, 0,
            0, 0, 255,    255, 255, 255
        };
        ppm_bytes.insert(ppm_bytes.end(), ppm_rgb.begin(), ppm_rgb.end());
        auto ppm_tex = assets::parse_ppm(ppm_bytes);
        STRATUM_EXPECT_TRUE(ppm_tex.has_value());
        if (ppm_tex) {
            STRATUM_EXPECT_EQ(ppm_tex->width, 2u);
            STRATUM_EXPECT_EQ(ppm_tex->height, 2u);
            STRATUM_EXPECT_EQ(ppm_tex->rgba8[0], 255u);
            STRATUM_EXPECT_EQ(ppm_tex->rgba8[3], 255u);
            STRATUM_EXPECT_EQ(ppm_tex->rgba8[5], 255u);
        }

        // 4. TGA (2x2 uncompressed 32-bit BGRA, top-left origin) decode
        std::vector<uint8_t> tga(18u + 16u, 0u);
        tga[2] = 2;    // uncompressed true-color
        tga[12] = 2;   // width = 2
        tga[14] = 2;   // height = 2
        tga[16] = 32;  // 32 bpp
        tga[17] = 0x20; // top-left origin
        // Pixel (0,0) BGRA = (10, 20, 200, 255) -> RGBA (200, 20, 10, 255)
        tga[18] = 10; tga[19] = 20; tga[20] = 200; tga[21] = 255;
        auto tga_tex = assets::parse_tga(tga);
        STRATUM_EXPECT_TRUE(tga_tex.has_value());
        if (tga_tex) {
            STRATUM_EXPECT_EQ(tga_tex->width, 2u);
            STRATUM_EXPECT_EQ(tga_tex->height, 2u);
            STRATUM_EXPECT_EQ(tga_tex->rgba8[0], 200u);
            STRATUM_EXPECT_EQ(tga_tex->rgba8[1], 20u);
            STRATUM_EXPECT_EQ(tga_tex->rgba8[2], 10u);
            STRATUM_EXPECT_EQ(tga_tex->rgba8[3], 255u);
        }

        // 5. Valid programmatic PNG decode + file load via AssetRegistry
        const std::vector<uint8_t> png_rgba = {
            250, 10, 20, 255,   10, 240, 30, 255,
            20, 30, 230, 255,   255, 255, 0, 255
        };
        const std::vector<uint8_t> valid_png = build_stored_rgba_png(2u, 2u, png_rgba);
        auto png_tex = assets::parse_png(valid_png);
        STRATUM_EXPECT_TRUE(png_tex.has_value());
        if (png_tex) {
            STRATUM_EXPECT_EQ(png_tex->width, 2u);
            STRATUM_EXPECT_EQ(png_tex->height, 2u);
            STRATUM_EXPECT_TRUE(png_tex->rgba8 == png_rgba);
        }

        const auto png_path = tmp.path / "test_2x2.png";
        {
            std::ofstream ofs(png_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(valid_png.data()),
                      static_cast<std::streamsize>(valid_png.size()));
        }

        assets::AssetRegistry reg;
        auto tex_id = reg.load_texture("test_2x2.png", tmp.path);
        STRATUM_EXPECT_TRUE(tex_id.has_value());
        STRATUM_EXPECT_EQ(reg.texture_count(), 1u);
        STRATUM_EXPECT_TRUE(reg.tracked_bytes() > 0u);

        // 6. Malformed & OOB PNG rejection returning ErrorCode::ParseError
        auto expect_png_parse_err = [](std::span<const uint8_t> bad) {
            auto r = assets::parse_png(bad);
            STRATUM_EXPECT_FALSE(r.has_value());
            if (!r) {
                STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
            }
        };
        // Truncated
        expect_png_parse_err(std::span<const uint8_t>(valid_png.data(), 12));
        // Bad signature
        auto bad_sig = valid_png;
        bad_sig[0] = 0x00;
        expect_png_parse_err(bad_sig);
        // Huge overflow dimensions in IHDR
        auto oob_dims = valid_png;
        oob_dims[16] = 0x7F; oob_dims[17] = 0xFF; oob_dims[18] = 0xFF; oob_dims[19] = 0xFF;
        expect_png_parse_err(oob_dims);
        // OOB chunk length
        auto oob_chunk = valid_png;
        oob_chunk[8] = 0x7F;
        expect_png_parse_err(oob_chunk);

        // 7. build_mesh_lods_and_meshlets (3 LODs, <=64 verts / <=124 tris per meshlet)
        const char* mesh_uris[] = {"proc://sphere", "proc://torus"};
        for (const char* uri : mesh_uris) {
            auto mres = assets::generate_procedural_mesh(uri);
            STRATUM_EXPECT_TRUE(mres.has_value());
            if (mres) {
                const assets::MeshletBuildResult mb = assets::build_mesh_lods_and_meshlets(*mres);
                STRATUM_EXPECT_TRUE(!mb.meshlets.empty());
                for (uint32_t l = 0; l < assets::kMaxMeshLods; ++l) {
                    STRATUM_EXPECT_TRUE(mb.lods[l].meshlet_count > 0u);
                    STRATUM_EXPECT_TRUE(mb.lods[l].index_count > 0u);
                }
                STRATUM_EXPECT_TRUE(mb.lods[0].index_count >= mb.lods[1].index_count);
                STRATUM_EXPECT_TRUE(mb.lods[1].index_count >= mb.lods[2].index_count);
                for (const assets::MeshletDesc& md : mb.meshlets) {
                    STRATUM_EXPECT_TRUE(md.vertex_count > 0u && md.vertex_count <= assets::kMaxMeshletVertices);
                    STRATUM_EXPECT_TRUE(md.triangle_count > 0u && md.triangle_count <= assets::kMaxMeshletTriangles);
                    STRATUM_EXPECT_TRUE(md.sphere[3] > 0.0f);
                    STRATUM_EXPECT_TRUE(md.lod_level < assets::kMaxMeshLods);
                }
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(nextgen_bindless_pbr_meshlet_lods_gi_ssr_post_and_hooks) {
    TempDirGuard tmp("render_nextgen");

    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto plane_id = assets.load_mesh("proc://plane");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto cube_id = assets.load_mesh("proc://cube");
        STRATUM_EXPECT_TRUE(plane_id.has_value() && sphere_id.has_value() && cube_id.has_value());

        auto tex_albedo = assets.load_texture("tex://checker", {}, true);
        auto tex_normal = assets.load_texture("tex://brick_normal", {}, false);
        auto tex_orm = assets.load_texture("tex://grid_orm", {}, false);
        STRATUM_EXPECT_TRUE(tex_albedo.has_value() && tex_normal.has_value() && tex_orm.has_value());

        // Camera at (0, 2.5, 6.0) looking toward (0, 0.8, 0)
        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = {0.0f, 2.5f, 6.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 0.8f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 300.0f, true});
        }
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
        }

        auto spawn_obj = [&](uint64_t mesh_id, Float3 pos, Float3 scale, Float4 albedo, float metallic, float roughness) {
            ecs::Entity e = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = pos;
            tf.scale = scale;
            world.add_component(e, tf);
            ecs::MeshRendererComponent mr;
            mr.mesh_asset_id = mesh_id;
            mr.visible = true;
            world.add_component(e, mr);
            ecs::MaterialComponent mc;
            mc.base_color = albedo;
            mc.metallic = metallic;
            mc.roughness = roughness;
            world.add_component(e, mc);
            return e;
        };

        // Ground plane + close glossy/textured sphere (LOD0) + close cube (LOD0) + far sphere (LOD2)
        spawn_obj(*plane_id, {0.0f, 0.0f, 0.0f}, {20.0f, 1.0f, 20.0f}, {0.35f, 0.38f, 0.42f, 1.0f}, 0.2f, 0.25f);
        const ecs::Entity close_sphere = spawn_obj(*sphere_id, {-1.1f, 1.0f, 1.8f}, {1.2f, 1.2f, 1.2f}, {0.9f, 0.9f, 0.9f, 1.0f}, 0.1f, 0.35f);
        const ecs::Entity close_cube = spawn_obj(*cube_id, {1.2f, 0.9f, 1.5f}, {1.2f, 1.2f, 1.2f}, {0.85f, 0.85f, 0.85f, 1.0f}, 0.85f, 0.15f);
        // Far sphere at distance ~45m inside view frustum -> screen_radius < 0.06 -> selects LOD2
        spawn_obj(*sphere_id, {0.0f, 1.0f, -40.0f}, {1.0f, 1.0f, 1.0f}, {0.2f, 0.7f, 0.95f, 1.0f}, 0.3f, 0.4f);

        // Unrendered entity for testing skinning slice allocation without corrupting rendered geometry
        const ecs::Entity unrendered_skin_ent = world.create_entity();
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        struct HookState {
            Renderer* renderer = nullptr;
            uint64_t entity_packed = 0;
            uint64_t base_mesh_id = 0;
            uint32_t skin_calls = 0;
            uint32_t overlay_calls = 0;
            bool slice_valid = false;
            bool overlay_valid = false;
        } hook_state{&renderer, unrendered_skin_ent.packed(), *cube_id};

        renderer.set_skinning_callback([](const SkinningDispatchContext& ctx, void* ud) {
            auto* st = static_cast<HookState*>(ud);
            ++st->skin_calls;
            if (ctx.cmd != VK_NULL_HANDLE && ctx.vk != nullptr) {
                auto slice = st->renderer->allocate_skinned_mesh_instance(
                    st->entity_packed, st->base_mesh_id, 24u);
                if (slice && slice->vertex_buffer != VK_NULL_HANDLE && slice->gpu_mesh_id > 0u) {
                    st->slice_valid = true;
                }
            }
        }, &hook_state);

        renderer.set_overlay_callback([](const OverlayRenderContext& ctx, void* ud) {
            auto* st = static_cast<HookState*>(ud);
            ++st->overlay_calls;
            if (ctx.cmd != VK_NULL_HANDLE && ctx.target_view != VK_NULL_HANDLE &&
                ctx.width == 320u && ctx.height == 240u) {
                st->overlay_valid = true;
            }
        }, &hook_state);

        // Pass 1: Untextured Next-Gen render
        for (int i = 0; i < 4; ++i) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats stats_untex{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(stats_untex).has_value());

        const auto ppm_untex = tmp.path / "nextgen_untex.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_untex).has_value());
        const std::vector<uint8_t> pixels_untex = read_ppm_verify_nonuniform(ppm_untex, 320, 240);

        // Pass 2: Attach bindless PBR textures (baseColor, normal, ORM) & render again
        if (auto* mc = world.get<ecs::MaterialComponent>(close_sphere)) {
            mc->albedo_tex_id = *tex_albedo;
            mc->normal_tex_id = *tex_normal;
            mc->orm_tex_id = *tex_orm;
        }
        if (auto* mc = world.get<ecs::MaterialComponent>(close_cube)) {
            mc->albedo_tex_id = *tex_albedo;
            mc->normal_tex_id = *tex_normal;
            mc->orm_tex_id = *tex_orm;
        }

        for (int i = 0; i < 4; ++i) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats stats_tex{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(stats_tex).has_value());

        const auto ppm_tex = tmp.path / "nextgen_tex.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_tex).has_value());
        const std::vector<uint8_t> pixels_tex = read_ppm_verify_nonuniform(ppm_tex, 320, 240);

        // Bindless textures produce distinct output vs untextured materials
        STRATUM_EXPECT_TRUE(pixels_tex != pixels_untex);

        // Meshlet + multi-LOD culling & Next-Gen stats
        STRATUM_EXPECT_TRUE(stats_tex.meshlet_visible_draws > 0u);
        STRATUM_EXPECT_TRUE(stats_tex.lod_draw_counts[0] > 0u);
        STRATUM_EXPECT_TRUE((stats_tex.lod_draw_counts[1] + stats_tex.lod_draw_counts[2]) > 0u);
        STRATUM_EXPECT_TRUE(stats_tex.total_gpu_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.pbr_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.gi_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.ssao_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.bloom_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.taa_ms > 0.0f);
        STRATUM_EXPECT_TRUE(stats_tex.tonemap_ms > 0.0f);

        // RenderGraph transient aliasing savings on Next-Gen graph
        STRATUM_EXPECT_TRUE(renderer.last_render_graph_alias_savings_bytes() > 0ULL);

        // Skinning & Overlay hooks invoked cleanly
        STRATUM_EXPECT_EQ(hook_state.skin_calls, 8u);
        STRATUM_EXPECT_EQ(hook_state.overlay_calls, 8u);
        STRATUM_EXPECT_TRUE(hook_state.slice_valid);
        STRATUM_EXPECT_TRUE(hook_state.overlay_valid);

        // Dynamic config switch back to baseline mode works cleanly without leaks
        RendererConfig base_cfg{};
        base_cfg.headless = true;
        base_cfg.width = 320;
        base_cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.set_config(base_cfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(regression_ppm_integer_overflow_and_nextgen_capacity_growth) {
    TempDirGuard tmp("render_reg_ng");

    // 1. parse_ppm overflow, negative, trailing garbage, and huge maxval rejection
    const char* bad_ppms[] = {
        "P6\n4294967297 1\n255\n\x01\x02\x03",
        "P6\n-5 2\n255\n\x01\x02\x03",
        "P6\n1abc 2\n255\n\x01\x02\x03",
        "P6\n1 1\n4294967551\n\x01\x02\x03",
    };
    for (const char* raw : bad_ppms) {
        const std::vector<uint8_t> bytes(raw, raw + std::strlen(raw));
        auto r = assets::parse_ppm(bytes);
        STRATUM_EXPECT_FALSE(r.has_value());
        if (!r) {
            STRATUM_EXPECT_EQ(r.error().code, ErrorCode::ParseError);
        }
    }

    // 2. Toggle enable_meshlets false -> true after adding new mesh, and grow > 64 instances
    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto cube_id = assets.load_mesh("proc://cube");
        auto plane_id = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(cube_id.has_value() && plane_id.has_value());

        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = {0.0f, 6.0f, 18.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 0.5f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 300.0f, true});
        }
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
        }
        {
            ecs::Entity ground = world.create_entity();
            world.add_component(ground, ecs::TransformComponent{.position = {0.0f, -0.5f, 0.0f}, .scale = {30.0f, 1.0f, 30.0f}});
            world.add_component(ground, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true});
            world.add_component(ground, ecs::MaterialComponent{.base_color = {0.35f, 0.4f, 0.45f, 1.0f}, .metallic = 0.1f, .roughness = 0.5f});
        }
        {
            ecs::Entity first_cube = world.create_entity();
            world.add_component(first_cube, ecs::TransformComponent{.position = {0.0f, 0.5f, 0.0f}});
            world.add_component(first_cube, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true});
            world.add_component(first_cube, ecs::MaterialComponent{.base_color = {0.9f, 0.3f, 0.2f, 1.0f}, .metallic = 0.2f, .roughness = 0.35f});
        }
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        cfg.enable_meshlets = false;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        // Add new mesh + > 64 instances while switching to Next-Gen mode (meshlets = true)
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        for (int i = 0; i < 72; ++i) {
            const int gx = i % 9 - 4;
            const int gz = i / 9 - 4;
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{
                .position = {static_cast<float>(gx) * 1.4f, 0.6f, static_cast<float>(gz) * 1.4f},
                .scale = {0.6f, 0.6f, 0.6f}});
            world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true});
            world.add_component(e, ecs::MaterialComponent{.base_color = {0.2f, 0.7f, 0.9f, 1.0f}, .metallic = 0.4f, .roughness = 0.3f});
        }
        ecs::propagate_transforms(world);

        RendererConfig ng_cfg = RendererConfig::nextgen_defaults();
        ng_cfg.headless = true;
        ng_cfg.width = 320;
        ng_cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.set_config(ng_cfg).has_value());

        for (int f = 0; f < 4; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats stats{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(stats).has_value());
        STRATUM_EXPECT_EQ(stats.total_instances, 74u);
        STRATUM_EXPECT_TRUE(stats.meshlet_visible_draws > 0u);
        STRATUM_EXPECT_TRUE(renderer.last_render_graph_alias_savings_bytes() > 0ULL);

        const auto ppm_path = tmp.path / "reg_ng_grow.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_path).has_value());
        (void)read_ppm_verify_nonuniform(ppm_path, 320u, 240u);

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(bindless_srgb_and_linear_same_texture_render) {
    TempDirGuard tmp("render_srgb_linear_05");
    {
        const auto dir_a = tmp.path / "dir_a";
        const auto dir_b = tmp.path / "dir_b";
        std::filesystem::create_directories(dir_a);
        std::filesystem::create_directories(dir_b);

        const std::vector<uint8_t> rgba_a = {
            230, 120, 40, 255,   210, 140, 50, 255,
            200, 110, 35, 255,   240, 150, 60, 255
        };
        const std::vector<uint8_t> rgba_b = {
            128, 128, 255, 255,  128, 128, 255, 255,
            128, 128, 255, 255,  128, 128, 255, 255
        };
        auto write_bin = [](const std::filesystem::path& p, const std::vector<uint8_t>& b) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        };
        write_bin(dir_a / "tex.png", build_stored_rgba_png(2u, 2u, rgba_a));
        write_bin(dir_b / "tex.png", build_stored_rgba_png(2u, 2u, rgba_b));

        ecs::World world;
        assets::AssetRegistry assets;
        auto cube_id = assets.load_mesh("proc://cube");
        auto plane_id = assets.load_mesh("proc://plane");
        auto albedo_id = assets.load_texture("tex.png", dir_a, true);
        auto orm_id = assets.load_texture("tex.png", dir_a, false);
        auto normal_id = assets.load_texture("tex.png", dir_b, false);
        STRATUM_EXPECT_TRUE(cube_id && plane_id && albedo_id && orm_id && normal_id);
        STRATUM_EXPECT_NE(*albedo_id, *orm_id);
        STRATUM_EXPECT_NE(*albedo_id, *normal_id);
        STRATUM_EXPECT_NE(*orm_id, *normal_id);
        STRATUM_EXPECT_TRUE(assets.get_texture(*albedo_id)->srgb);
        STRATUM_EXPECT_FALSE(assets.get_texture(*orm_id)->srgb);
        STRATUM_EXPECT_FALSE(assets.get_texture(*normal_id)->srgb);

        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = {0.0f, 2.5f, 6.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 0.5f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});
        }
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
        }
        {
            ecs::Entity ground = world.create_entity();
            world.add_component(ground, ecs::TransformComponent{.position = {0.0f, -0.5f, 0.0f}, .scale = {20.0f, 1.0f, 20.0f}});
            world.add_component(ground, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true});
            world.add_component(ground, ecs::MaterialComponent{.base_color = {0.35f, 0.4f, 0.45f, 1.0f}, .metallic = 0.1f, .roughness = 0.6f});
        }
        {
            ecs::Entity crate = world.create_entity();
            world.add_component(crate, ecs::TransformComponent{.position = {0.0f, 0.6f, 0.0f}, .scale = {1.4f, 1.4f, 1.4f}});
            world.add_component(crate, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true});
            ecs::MaterialComponent mat{};
            mat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
            mat.roughness = 0.5f;
            mat.metallic = 0.2f;
            mat.albedo_tex_id = *albedo_id;
            mat.orm_tex_id = *orm_id;
            mat.normal_tex_id = *normal_id;
            world.add_component(crate, mat);
        }
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }

        const auto ppm_path = tmp.path / "dual_srgb_linear.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_path).has_value());
        (void)read_ppm_verify_nonuniform(ppm_path, 320u, 240u);
        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank3_bc1_bc3_bc5_vulkan_upload_eviction_and_slot_reuse) {
    TempDirGuard tmp("render_rank3_bc");

    {
        auto checker_res = assets::generate_procedural_texture("tex://checker");
        auto normal_res = assets::generate_procedural_texture("tex://brick_normal");
        STRATUM_EXPECT_TRUE(checker_res.has_value() && normal_res.has_value());

        assets::TextureImportSettings s_bc1{};
        s_bc1.srgb = true;
        s_bc1.generate_mipmaps = true;
        s_bc1.compression = assets::TextureCompression::BC1;

        assets::TextureImportSettings s_bc3{};
        s_bc3.srgb = true;
        s_bc3.generate_mipmaps = true;
        s_bc3.compression = assets::TextureCompression::BC3;

        assets::TextureImportSettings s_bc5{};
        s_bc5.srgb = false;
        s_bc5.generate_mipmaps = true;
        s_bc5.is_normal_map = true;
        s_bc5.compression = assets::TextureCompression::BC5;

        auto tex_bc1 = assets::compress_texture_mipchain(*checker_res, s_bc1);
        auto tex_bc3 = assets::compress_texture_mipchain(*checker_res, s_bc3);
        auto tex_bc5 = assets::compress_texture_mipchain(*normal_res, s_bc5);
        STRATUM_EXPECT_TRUE(tex_bc1 && tex_bc3 && tex_bc5);

        const std::filesystem::path p_bc1 = tmp.path / "albedo_bc1.sttex";
        const std::filesystem::path p_bc3 = tmp.path / "emissive_bc3.sttex";
        const std::filesystem::path p_bc5 = tmp.path / "normal_bc5.sttex";
        STRATUM_EXPECT_TRUE(assets::save_sttex(p_bc1, *tex_bc1).has_value());
        STRATUM_EXPECT_TRUE(assets::save_sttex(p_bc3, *tex_bc3).has_value());
        STRATUM_EXPECT_TRUE(assets::save_sttex(p_bc5, *tex_bc5).has_value());

        ecs::World world;
        assets::AssetRegistry reg;
        auto cube_id = reg.load_mesh("proc://cube");
        auto plane_id = reg.load_mesh("proc://plane");
        auto id_bc1 = reg.load_texture("albedo_bc1.sttex", tmp.path, true);
        auto id_bc3 = reg.load_texture("emissive_bc3.sttex", tmp.path, true);
        auto id_bc5 = reg.load_texture("normal_bc5.sttex", tmp.path, false);
        STRATUM_EXPECT_TRUE(cube_id && plane_id && id_bc1 && id_bc3 && id_bc5);

        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf;
            tf.position = {0.0f, 2.5f, 6.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 0.5f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});
        }
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});
        }
        {
            ecs::Entity ground = world.create_entity();
            world.add_component(ground, ecs::TransformComponent{.position = {0.0f, -0.5f, 0.0f}, .scale = {20.0f, 1.0f, 20.0f}});
            world.add_component(ground, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true});
            world.add_component(ground, ecs::MaterialComponent{.base_color = {0.35f, 0.4f, 0.45f, 1.0f}, .metallic = 0.1f, .roughness = 0.6f});
        }
        ecs::Entity crate = world.create_entity();
        {
            world.add_component(crate, ecs::TransformComponent{.position = {0.0f, 0.6f, 0.0f}, .scale = {1.5f, 1.5f, 1.5f}});
            world.add_component(crate, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true});
            ecs::MaterialComponent mat{};
            mat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
            mat.roughness = 0.45f;
            mat.metallic = 0.15f;
            mat.emissive = 0.25f;
            mat.albedo_tex_id = *id_bc1;
            mat.emissive_tex_id = *id_bc3;
            mat.normal_tex_id = *id_bc5;
            world.add_component(crate, mat);
        }
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        }
        STRATUM_EXPECT_EQ(renderer.uploaded_texture_count(), 3u);

        if (renderer.context().has_texture_compression_bc()) {
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc1), VK_FORMAT_BC1_RGBA_SRGB_BLOCK);
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc3), VK_FORMAT_BC3_SRGB_BLOCK);
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc5), VK_FORMAT_BC5_UNORM_BLOCK);
        } else {
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc1), VK_FORMAT_R8G8B8A8_SRGB);
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc3), VK_FORMAT_R8G8B8A8_SRGB);
            STRATUM_EXPECT_EQ(renderer.texture_gpu_format(*id_bc5), VK_FORMAT_R8G8B8A8_UNORM);
        }

        const auto ppm_bc = tmp.path / "bc_nextgen.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_bc).has_value());
        (void)read_ppm_verify_nonuniform(ppm_bc, 320u, 240u);

        // Live invalidation & slot reuse
        const auto orig_bc3_slot = renderer.texture_bindless_slot(*id_bc3);
        STRATUM_EXPECT_TRUE(orig_bc3_slot.has_value());
        STRATUM_EXPECT_TRUE(renderer.invalidate_texture(*id_bc3));
        STRATUM_EXPECT_EQ(renderer.uploaded_texture_count(), 2u);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        STRATUM_EXPECT_EQ(renderer.uploaded_texture_count(), 3u);
        STRATUM_EXPECT_EQ(renderer.texture_bindless_slot(*id_bc3), orig_bc3_slot);

        // Unbind & evict BC1 + BC3 from CPU AssetRegistry + GPU Renderer -> slots recycled!
        const uint64_t vram_before_evict = renderer.vram_stats().tracked_used_bytes;
        const auto freed_slot_a = renderer.texture_bindless_slot(*id_bc1);
        const auto freed_slot_b = renderer.texture_bindless_slot(*id_bc3);
        STRATUM_EXPECT_TRUE(freed_slot_a.has_value() && freed_slot_b.has_value());

        if (auto* mat = world.get<ecs::MaterialComponent>(crate)) {
            mat->albedo_tex_id = 0;
            mat->emissive_tex_id = 0;
        }
        const auto ev_cpu = reg.evict_unused({*cube_id, *plane_id}, {*id_bc5});
        STRATUM_EXPECT_EQ(ev_cpu.evicted_textures, 2u);
        const uint32_t ev_gpu = renderer.evict_unused_textures(reg);
        STRATUM_EXPECT_EQ(ev_gpu, 2u);
        STRATUM_EXPECT_EQ(renderer.uploaded_texture_count(), 1u);
        STRATUM_EXPECT_TRUE(renderer.vram_stats().tracked_used_bytes < vram_before_evict);

        // Upload brand-new texture -> MUST reuse one of the recycled bindless slots!
        auto fresh_id = reg.load_texture("tex://grid_orm", {}, false);
        STRATUM_EXPECT_TRUE(fresh_id.has_value());
        if (auto* mat = world.get<ecs::MaterialComponent>(crate)) {
            mat->orm_tex_id = *fresh_id;
        }
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        const auto reused_slot = renderer.texture_bindless_slot(*fresh_id);
        STRATUM_EXPECT_TRUE(reused_slot.has_value());
        STRATUM_EXPECT_TRUE(*reused_slot == *freed_slot_a || *reused_slot == *freed_slot_b);

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_vulkan_validation_layer_clean_render) {
    TempDirGuard tmp("render_rank4_val");
    const char* req_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_requires_val = req_env != nullptr && std::string_view(req_env) == "1";

    bool validation_installed = false;
    {
        ecs::World world;
        assets::AssetRegistry reg;
        auto cube_id = reg.load_mesh("proc://cube");
        auto plane_id = reg.load_mesh("proc://plane");
        auto tex_id = reg.load_texture("tex://checker", {}, true);
        STRATUM_EXPECT_TRUE(cube_id && plane_id && tex_id);

        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent cam_tf{};
        cam_tf.position = {0.0f, 2.5f, 6.0f};
        cam_tf.rotation = make_look_at_quat(cam_tf.position, {0.0f, 0.5f, 0.0f});
        world.add_component(cam, cam_tf);
        world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});

        ecs::Entity crate = world.create_entity();
        world.add_component(crate, ecs::TransformComponent{.position = {0.0f, 0.6f, 0.0f}, .scale = {1.4f, 1.4f, 1.4f}});
        world.add_component(crate, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true});
        ecs::MaterialComponent mat{};
        mat.base_color = {0.9f, 0.35f, 0.25f, 1.0f};
        mat.albedo_tex_id = *tex_id;
        world.add_component(crate, mat);
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.enable_validation = true;
        cfg.width = 256;
        cfg.height = 192;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        validation_installed = renderer.context().validation_enabled();
        if (env_requires_val) {
            STRATUM_EXPECT_TRUE(validation_installed);
        }

        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        }
        FrameStats st{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(st).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_TRUE(renderer.context().check_validation_errors().has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(tmp.path / "val_clean.ppm").has_value());
        renderer.shutdown();
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
    }

    // When validation layers are absent on the host, require_validation = true MUST fail cleanly.
    if (!validation_installed) {
        VkContext strict_ctx;
        VkContextConfig strict_cfg{};
        strict_cfg.enable_validation = true;
        strict_cfg.require_validation = true;
        auto res = strict_ctx.init(strict_cfg);
        STRATUM_EXPECT_FALSE(res.has_value());
        STRATUM_EXPECT_EQ(res.error().code, ErrorCode::Unsupported);
        strict_ctx.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank4_image_regression_repeat_determinism_and_visual_diff) {
    TempDirGuard tmp("render_rank4_img");

    bool is_sw_vk = false;
    auto render_scene_img = [&](bool use_texture, Float4 color) -> stratum::test::PpmImage {
        ecs::World world;
        assets::AssetRegistry reg;
        auto cube_id = reg.load_mesh("proc://cube");
        auto plane_id = reg.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(cube_id && plane_id);
        uint64_t tex_id = 0;
        if (use_texture) {
            auto t = reg.load_texture("tex://checker", {}, true);
            STRATUM_EXPECT_TRUE(t.has_value());
            tex_id = *t;
        }

        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent cam_tf{};
        cam_tf.position = {0.0f, 2.2f, 5.2f};
        cam_tf.rotation = make_look_at_quat(cam_tf.position, {0.0f, 0.5f, 0.0f});
        world.add_component(cam, cam_tf);
        world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});

        ecs::Entity ground = world.create_entity();
        world.add_component(ground, ecs::TransformComponent{.position = {0.0f, -0.5f, 0.0f}, .scale = {20.0f, 1.0f, 20.0f}});
        world.add_component(ground, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true});
        world.add_component(ground, ecs::MaterialComponent{.base_color = {0.35f, 0.4f, 0.45f, 1.0f}, .metallic = 0.1f, .roughness = 0.6f});

        ecs::Entity crate = world.create_entity();
        world.add_component(crate, ecs::TransformComponent{.position = {0.0f, 0.6f, 0.0f}, .scale = {1.6f, 1.6f, 1.6f}});
        world.add_component(crate, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true});
        ecs::MaterialComponent mat{};
        mat.base_color = color;
        mat.roughness = 0.45f;
        mat.metallic = 0.15f;
        mat.albedo_tex_id = tex_id;
        world.add_component(crate, mat);
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg = RendererConfig::nextgen_defaults();
        cfg.headless = true;
        cfg.enable_taa = false; // Deterministic single-frame static render
        cfg.width = 320;
        cfg.height = 240;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        is_sw_vk = (renderer.context().device_properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
        for (int f = 0; f < 3; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        }
        std::vector<uint8_t> rgba8;
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(rgba8, rw, rh).has_value());
        renderer.shutdown();
        auto img_res = stratum::test::ppm_from_rgba8(rgba8, rw, rh);
        STRATUM_EXPECT_TRUE(img_res.has_value());
        return img_res ? std::move(*img_res) : stratum::test::PpmImage{};
    };

    const stratum::test::PpmImage img_a = render_scene_img(true, {1.0f, 1.0f, 1.0f, 1.0f});
    const stratum::test::PpmImage img_b = render_scene_img(true, {1.0f, 1.0f, 1.0f, 1.0f});
    const stratum::test::PpmImage img_changed = render_scene_img(false, {0.1f, 0.85f, 0.25f, 1.0f});

    // 1. Repeat-render determinism: SSIM == 1.0, MAE == 0.0, max_channel_diff == 0
    const auto same_m = stratum::test::compare_images(img_a, img_b);
    STRATUM_EXPECT_TRUE(same_m.dimensions_match);
    STRATUM_EXPECT_NEAR(same_m.ssim, 1.0, 1e-9);
    STRATUM_EXPECT_NEAR(same_m.mae, 0.0, 1e-9);
    STRATUM_EXPECT_EQ(same_m.max_channel_diff, 0u);
    STRATUM_EXPECT_TRUE(std::isinf(same_m.psnr_db));

    // 2. Assert against real checked-in golden baseline (tests/golden/vulkan/rank4_render_crate.png)
    std::filesystem::path golden_dir = std::filesystem::path("tests") / "golden";
#if defined(STRATUM_SOURCE_DIR)
    {
        const std::filesystem::path from_src = std::filesystem::path(STRATUM_SOURCE_DIR) / "tests" / "golden";
        std::error_code ec;
        if (std::filesystem::exists(from_src, ec)) {
            golden_dir = from_src;
        }
    }
#endif

    stratum::test::GoldenCaseSpec crate_spec{};
    crate_spec.name = "rank4_render_crate";
    crate_spec.width = 320u;
    crate_spec.height = 240u;
    crate_spec.golden_path = "vulkan/rank4_render_crate.png";
    crate_spec.vulkan_golden_path = "vulkan/rank4_render_crate.png";
    crate_spec.vulkan_thresholds = {
        .min_psnr_db = 36.0,
        .min_ssim = 0.990,
        .max_rmse = 4.2,
        .max_channel_delta = 144u,
        .outlier_channel_threshold = 6u,
        .max_outlier_pixel_fraction = 0.02,
        .min_mean_luma = 12.0
    };
    crate_spec.vulkan_software_thresholds = {
        .min_psnr_db = 28.0,
        .min_ssim = 0.960,
        .max_rmse = 10.0,
        .max_channel_delta = 180u,
        .outlier_channel_threshold = 8u,
        .max_outlier_pixel_fraction = 0.05,
        .min_mean_luma = 12.0
    };
    crate_spec.rois.push_back(stratum::test::RoiRect{"crate_center", 80u, 48u, 160u, 144u});

    stratum::test::VisualEvalOptions pos_opts{};
    pos_opts.use_gpu_thresholds = true;
    pos_opts.is_software_vulkan = is_sw_vk;
    pos_opts.update_golden = stratum::test::detail::is_update_golden_enabled();

    const stratum::test::VisualCaseResult pos_res = stratum::test::evaluate_visual_case(
        crate_spec, golden_dir, "vulkan", img_a, pos_opts, 0ULL, 0ULL, 0ULL, false, false, &img_b);
    if (!pos_res.passed) {
        for (const std::string& r : pos_res.failure_reasons) {
            std::fprintf(stderr, "  [rank4_render_crate golden fail] %s\n", r.c_str());
        }
    }
    STRATUM_EXPECT_TRUE(pos_res.passed);
    STRATUM_EXPECT_TRUE(pos_res.self_consistency_passed);
    STRATUM_EXPECT_EQ(pos_res.roi_results.size(), 1u);
    STRATUM_EXPECT_TRUE(pos_res.roi_results[0].passed);

    // 3. Injected visual regression MUST strictly FAIL and generate thermal heatmap + side-by-side diff
    stratum::test::VisualEvalOptions neg_opts{};
    neg_opts.diff_dir = tmp.path / "diffs";
    neg_opts.use_gpu_thresholds = true;
    neg_opts.is_software_vulkan = is_sw_vk;
    neg_opts.diff_amplify = 4u;

    const stratum::test::VisualCaseResult neg_res = stratum::test::evaluate_visual_case(
        crate_spec, golden_dir, "vulkan", img_changed, neg_opts);
    STRATUM_EXPECT_FALSE(neg_res.passed);
    STRATUM_EXPECT_TRUE(neg_res.metrics.ssim < 0.99);
    STRATUM_EXPECT_TRUE(neg_res.metrics.max_channel_delta > 20u);
    STRATUM_EXPECT_TRUE(!neg_res.roi_results.empty() && !neg_res.roi_results[0].passed);
    STRATUM_EXPECT_TRUE(!neg_res.diff_path.empty() && std::filesystem::exists(neg_res.diff_path));
    STRATUM_EXPECT_TRUE(!neg_res.heatmap_path.empty() && std::filesystem::exists(neg_res.heatmap_path));

    auto loaded_diff = stratum::test::load_ppm(neg_res.diff_path);
    STRATUM_EXPECT_TRUE(loaded_diff.has_value());
    if (loaded_diff) {
        STRATUM_EXPECT_EQ(loaded_diff->width, 320u * 3u + 4u);
        STRATUM_EXPECT_EQ(loaded_diff->height, 240u + 16u);
    }
    auto loaded_heat = stratum::test::load_ppm(neg_res.heatmap_path);
    STRATUM_EXPECT_TRUE(loaded_heat.has_value());
    if (loaded_heat) {
        STRATUM_EXPECT_EQ(loaded_heat->width, 320u);
        STRATUM_EXPECT_EQ(loaded_heat->height, 240u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(runtime_ui_vulkan_overlay_sdf_nineslice_texture_scissor_and_determinism) {
    TempDirGuard tmp("render_runtime_ui");
    const auto ppm_no_ui = tmp.path / "no_ui.ppm";
    const auto ppm_ui_a  = tmp.path / "ui_a.ppm";
    const auto ppm_ui_b  = tmp.path / "ui_b.ppm";

    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto cube_id = assets.load_mesh("proc://cube");
        auto plane_id = assets.load_mesh("proc://plane");
        auto checker_tex = assets.load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(cube_id.has_value() && plane_id.has_value() && checker_tex.has_value());

        const ecs::Entity cam = world.create_entity();
        ecs::TransformComponent cam_tf{};
        cam_tf.position = {0.0f, 2.2f, 5.0f};
        cam_tf.rotation = make_look_at_quat(cam_tf.position, {0.0f, 0.8f, 0.0f});
        world.add_component(cam, cam_tf);
        world.add_component(cam, ecs::CameraComponent{60.0f, 0.1f, 200.0f, true});

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 3.5f});

        const ecs::Entity cube = world.create_entity();
        ecs::TransformComponent cube_tf{};
        cube_tf.position = {0.0f, 0.8f, 0.0f};
        cube_tf.scale = {1.2f, 1.2f, 1.2f};
        world.add_component(cube, cube_tf);
        world.add_component(cube, ecs::MeshRendererComponent{*cube_id, {-0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}, true});
        world.add_component(cube, ecs::MaterialComponent{{0.3f, 0.55f, 0.85f, 1.0f}, 0.2f, 0.4f, 0.0f, 0u});
        ecs::propagate_transforms(world);

        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 640;
        cfg.height = 480;
        cfg.enable_validation = false;
        cfg.enable_bindless_textures = true;

        Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        // 1. Baseline 3D render WITHOUT UI
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_ui).has_value());

        // 2. Build Runtime UI HUD: NineSlice + textured Image + ProgressBar + SDF Label + Scissor Clip!
        ui::UiContext ui_ctx;
        STRATUM_EXPECT_TRUE(ui_ctx.init().has_value());
        ui_ctx.scaler().reference_resolution = {640.0f, 480.0f};
        ui_ctx.scaler().mode = ui::ScaleMode::ConstantPixel;

        ui::UiNineSlice ns{};
        ns.border_px = {12.0f, 12.0f, 12.0f, 12.0f};
        ns.border_uv = {0.25f, 0.25f, 0.25f, 0.25f};
        ns.texture_id = *checker_tex;
        ns.tint = ui::UiColor::from_rgba8(220, 230, 245, 235);
        const ui::UiNodeId hud_frame = ui_ctx.tree().create_nineslice("HudFrame", ns);
        if (auto* n = ui_ctx.tree().get(hud_frame)) {
            n->layout.offset_min = {16.0f, 16.0f};
            n->layout.size = {280.0f, 130.0f};
            n->layout.padding = ui::UiEdges::all(14.0f);
            n->layout.flex_direction = ui::FlexDirection::Column;
            n->layout.gap = 8.0f;
        }

        const ui::UiNodeId title = ui_ctx.tree().create_label("HudTitle", "STRATUM HUD 100", 20.0f, hud_frame);
        ui_ctx.tree().get(title)->style.text_color = ui::UiColor::from_rgba8(255, 240, 120, 255);

        const ui::UiNodeId hp = ui_ctx.tree().create_progress_bar("HealthBar", 0.75f, hud_frame);
        if (auto* n = ui_ctx.tree().get(hp)) {
            n->layout.size = {240.0f, 24.0f};
            n->style.fill_color = ui::UiColor::from_rgba8(40, 220, 95, 255);
            n->text = "75 / 100";
            n->font_size = 14.0f;
        }

        const ui::UiNodeId badge = ui_ctx.tree().create_image("Badge", *checker_tex);
        if (auto* n = ui_ctx.tree().get(badge)) {
            n->layout.anchor_min = {1.0f, 0.0f};
            n->layout.anchor_max = {1.0f, 0.0f};
            n->layout.pivot = {1.0f, 0.0f};
            n->layout.offset_min = {-16.0f, 16.0f};
            n->layout.size = {72.0f, 72.0f};
            n->tint = ui::UiColor::from_rgba8(255, 180, 70, 255);
        }

        // Clipped container testing GPU vkCmdSetScissor
        const ui::UiNodeId clip_box = ui_ctx.tree().create_panel("ClipBox");
        if (auto* n = ui_ctx.tree().get(clip_box)) {
            n->layout.offset_min = {16.0f, 380.0f};
            n->layout.size = {120.0f, 60.0f};
            n->layout.clip_children = true;
        }
        const ui::UiNodeId big_child = ui_ctx.tree().create_panel("BigChild", clip_box);
        if (auto* n = ui_ctx.tree().get(big_child)) {
            n->layout.offset_min = {0.0f, 0.0f};
            n->layout.size = {500.0f, 200.0f}; // overflows ClipBox -> clipped by vkCmdSetScissor!
            n->style.bg_color = ui::UiColor::from_rgba8(230, 50, 90, 255);
        }

        ui_ctx.layout_and_build(640u, 480u);
        STRATUM_EXPECT_FALSE(ui_ctx.draw_list().empty());

        ui::UiRenderer ui_ren;
        auto* vk_ctx = const_cast<rhi::VkContext*>(&renderer.context());
        STRATUM_EXPECT_TRUE(ui_ren.init(vk_ctx, ui_ctx.font()).has_value());
        STRATUM_EXPECT_TRUE(ui_ren.prepare_textures(ui_ctx.draw_list(), &assets).has_value());
        STRATUM_EXPECT_EQ(ui_ren.cached_texture_count(), 1u);

        struct UiOverlayPayload {
            ui::UiRenderer* ren;
            const ui::UiDrawList* dl;
            uint32_t frame;
            std::vector<int>* order_log;
        } payload{&ui_ren, &ui_ctx.draw_list(), 0u, nullptr};

        std::vector<int> overlay_order;
        payload.order_log = &overlay_order;

        const uint32_t ov_handle = renderer.add_overlay_callback(
            [](const OverlayRenderContext& ctx, void* ud) {
                auto* p = static_cast<UiOverlayPayload*>(ud);
                if (p->order_log) p->order_log->push_back(0);
                (void)p->ren->render(ctx, *p->dl, p->frame++);
            },
            &payload, 0);
        STRATUM_EXPECT_TRUE(ov_handle != 0u);

        // Verify multi-overlay ordering: legacy set_overlay_callback (order=100) runs AFTER order=0,
        // and clearing legacy callback does NOT remove add_overlay_callback entries!
        renderer.set_overlay_callback(
            [](const OverlayRenderContext&, void* ud) {
                static_cast<std::vector<int>*>(ud)->push_back(100);
            },
            &overlay_order);

        // Render twice to verify UI compositing + repeat-render determinism + ordered multi-overlay
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_EQ(overlay_order.size(), 2u);
        STRATUM_EXPECT_EQ(overlay_order[0], 0);
        STRATUM_EXPECT_EQ(overlay_order[1], 100);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_ui_a).has_value());

        renderer.set_overlay_callback(nullptr, nullptr);
        overlay_order.clear();

        // Also verify invalidate_texture recycles descriptor set cleanly on re-prepare!
        STRATUM_EXPECT_TRUE(ui_ren.invalidate_texture(*checker_tex));
        STRATUM_EXPECT_EQ(ui_ren.cached_texture_count(), 0u);
        STRATUM_EXPECT_TRUE(ui_ren.prepare_textures(ui_ctx.draw_list(), &assets).has_value());
        STRATUM_EXPECT_EQ(ui_ren.cached_texture_count(), 1u);

        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_EQ(overlay_order.size(), 1u);
        STRATUM_EXPECT_EQ(overlay_order[0], 0);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_ui_b).has_value());

        // Cleanup GPU UI resources BEFORE Renderer::shutdown()
        renderer.remove_overlay_callback(ov_handle);
        ui_ren.shutdown();
        ui_ctx.shutdown();
        renderer.shutdown();
    }

    auto cmp_vs_no_ui = stratum::test::compare_ppm(ppm_ui_a, ppm_no_ui);
    STRATUM_EXPECT_TRUE(cmp_vs_no_ui.has_value());
    STRATUM_EXPECT_TRUE(cmp_vs_no_ui->dimensions_match);
    STRATUM_EXPECT_TRUE(cmp_vs_no_ui->ssim < 0.98); // HUD clearly composited over 3D scene!

    auto cmp_repeat = stratum::test::compare_ppm(ppm_ui_a, ppm_ui_b);
    STRATUM_EXPECT_TRUE(cmp_repeat.has_value());
    STRATUM_EXPECT_NEAR(cmp_repeat->ssim, 1.0, 1e-9);
    STRATUM_EXPECT_EQ(cmp_repeat->max_channel_diff, 0u);

    // Verify ClipBox scissor clipped BigChild: pixel at (300, 410) outside ClipBox must match no_ui!
    auto img_no_ui = stratum::test::load_ppm(ppm_no_ui);
    auto img_ui = stratum::test::load_ppm(ppm_ui_a);
    STRATUM_EXPECT_TRUE(img_no_ui.has_value() && img_ui.has_value());
    if (img_no_ui && img_ui) {
        const size_t outside_idx = (410u * 640u + 300u) * 3u;
        STRATUM_EXPECT_EQ(img_ui->rgb[outside_idx + 0], img_no_ui->rgb[outside_idx + 0]);
        STRATUM_EXPECT_EQ(img_ui->rgb[outside_idx + 1], img_no_ui->rgb[outside_idx + 1]);
        STRATUM_EXPECT_EQ(img_ui->rgb[outside_idx + 2], img_no_ui->rgb[outside_idx + 2]);
        // Inside ClipBox at (60, 410) MUST be red/pink from BigChild!
        const size_t inside_idx = (410u * 640u + 60u) * 3u;
        STRATUM_EXPECT_TRUE(img_ui->rgb[inside_idx + 0] > 180u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::UI).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_advanced_lighting_csm_clustered_ibl_materials_transparent_and_fog) {
    TempDirGuard tmp("render_rank11_lighting");
    const auto ppm_sun_only = tmp.path / "r11_sun_only.ppm";
    const auto ppm_full_a = tmp.path / "r11_full_a.ppm";
    const auto ppm_full_b = tmp.path / "r11_full_b.ppm";
    const auto ppm_no_fog = tmp.path / "r11_no_fog.ppm";

    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(plane_id && cube_id && sphere_id);

        // Alpha-mask cutout texture (checker with alpha 0 vs 255)
        std::vector<uint8_t> cutout_rgba(16u * 16u * 4u, 255u);
        for (uint32_t y = 0; y < 16u; ++y) {
            for (uint32_t x = 0; x < 16u; ++x) {
                const bool hole = (((x / 4u) + (y / 4u)) & 1u) != 0u;
                const size_t idx = (y * 16u + x) * 4u;
                cutout_rgba[idx + 0] = 60u;
                cutout_rgba[idx + 1] = 220u;
                cutout_rgba[idx + 2] = 95u;
                cutout_rgba[idx + 3] = hole ? 0u : 255u;
            }
        }
        const auto cutout_png = tmp.path / "cutout.png";
        {
            const auto png_bytes = build_stored_rgba_png(16u, 16u, cutout_rgba);
            std::ofstream ofs(cutout_png, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
        }
        auto cutout_tex = assets.load_texture(cutout_png.string(), {}, true);
        STRATUM_EXPECT_TRUE(cutout_tex.has_value());

        // Camera
        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf{};
            tf.position = {0.0f, 3.2f, 9.5f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 1.0f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{58.0f, 0.1f, 200.0f, true});
        }

        // Directional sun (4-cascade CSM)
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.45f, -1.0f, -0.35f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 2.6f,
                .cast_shadows = true
            });
        }

        // Floor + background shadow receiver wall
        {
            ecs::Entity floor = world.create_entity();
            world.add_component(floor, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {36.0f, 1.0f, 36.0f}});
            world.add_component(floor, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true, .cast_shadows = false});
            world.add_component(floor, ecs::MaterialComponent{.base_color = {0.35f, 0.37f, 0.42f, 1.0f}, .metallic = 0.05f, .roughness = 0.65f});

            ecs::Entity back_wall = world.create_entity();
            world.add_component(back_wall, ecs::TransformComponent{.position = {0.0f, 3.0f, -8.0f}, .scale = {18.0f, 6.0f, 0.5f}});
            world.add_component(back_wall, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true});
            world.add_component(back_wall, ecs::MaterialComponent{.base_color = {0.42f, 0.44f, 0.48f, 1.0f}, .metallic = 0.1f, .roughness = 0.55f});
        }

        // Clearcoat sphere (left)
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {-3.0f, 1.1f, 0.5f}, .scale = {1.35f, 1.35f, 1.35f}});
            world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = true});
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {0.75f, 0.12f, 0.15f, 1.0f}, .metallic = 0.7f, .roughness = 0.35f,
                .clearcoat = 1.0f, .clearcoat_roughness = 0.06f});
        }
        // Sheen velvet sphere (center-left)
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {-1.0f, 1.1f, 0.0f}, .scale = {1.3f, 1.3f, 1.3f}});
            world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = true});
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {0.22f, 0.12f, 0.45f, 1.0f}, .metallic = 0.0f, .roughness = 0.85f,
                .sheen = 1.0f, .sheen_color = {0.95f, 0.72f, 1.0f}});
        }
        // Subsurface sphere (center-right)
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {1.2f, 1.1f, 0.0f}, .scale = {1.3f, 1.3f, 1.3f}});
            world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = true});
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {0.92f, 0.74f, 0.60f, 1.0f}, .metallic = 0.0f, .roughness = 0.42f,
                .subsurface = 0.9f, .subsurface_color = {1.0f, 0.25f, 0.12f}});
        }
        // Alpha-mask cutout cube (right)
        {
            ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = {3.2f, 1.1f, 0.8f}, .scale = {1.4f, 1.4f, 1.4f}});
            world.add_component(e, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true});
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {1.0f, 1.0f, 1.0f, 1.0f}, .metallic = 0.0f, .roughness = 0.5f,
                .albedo_tex_id = *cutout_tex,
                .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Mask), .alpha_cutoff = 0.5f});
        }
        // Two overlapping sorted transparent glass panels (back red, front cyan)
        {
            ecs::Entity glass_back = world.create_entity();
            world.add_component(glass_back, ecs::TransformComponent{.position = {-0.4f, 1.3f, 2.2f}, .scale = {2.2f, 1.8f, 0.12f}});
            world.add_component(glass_back, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = false});
            world.add_component(glass_back, ecs::MaterialComponent{
                .base_color = {0.95f, 0.25f, 0.2f, 0.42f}, .metallic = 0.0f, .roughness = 0.08f,
                .clearcoat = 1.0f, .clearcoat_roughness = 0.05f,
                .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend)});

            ecs::Entity glass_front = world.create_entity();
            world.add_component(glass_front, ecs::TransformComponent{.position = {0.4f, 1.3f, 3.6f}, .scale = {2.2f, 1.8f, 0.12f}});
            world.add_component(glass_front, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = false});
            world.add_component(glass_front, ecs::MaterialComponent{
                .base_color = {0.15f, 0.78f, 1.0f, 0.45f}, .metallic = 0.0f, .roughness = 0.08f,
                .clearcoat = 1.0f, .clearcoat_roughness = 0.05f,
                .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend)});
        }

        // Local lights: shadow-casting point + non-shadow point + shadow-casting spot + rectangular area light
        {
            ecs::Entity pt1 = world.create_entity();
            world.add_component(pt1, ecs::TransformComponent{.position = {-2.2f, 2.6f, 2.2f}});
            world.add_component(pt1, ecs::PointLightComponent{
                .color = {1.0f, 0.55f, 0.18f}, .intensity = 18.0f, .range = 16.0f, .cast_shadows = true});

            ecs::Entity pt2 = world.create_entity();
            world.add_component(pt2, ecs::TransformComponent{.position = {2.8f, 2.2f, 2.5f}});
            world.add_component(pt2, ecs::PointLightComponent{
                .color = {0.2f, 0.75f, 1.0f}, .intensity = 14.0f, .range = 14.0f, .cast_shadows = false});

            ecs::Entity sp = world.create_entity();
            world.add_component(sp, ecs::TransformComponent{.position = {0.0f, 5.2f, 1.5f}});
            world.add_component(sp, ecs::SpotLightComponent{
                .direction = {0.0f, -0.95f, -0.3f}, .color = {0.35f, 1.0f, 0.45f},
                .intensity = 24.0f, .range = 20.0f, .inner_cone_deg = 16.0f, .outer_cone_deg = 32.0f,
                .cast_shadows = true});

            ecs::Entity ar = world.create_entity();
            world.add_component(ar, ecs::TransformComponent{.position = {0.0f, 3.6f, -3.5f}});
            world.add_component(ar, ecs::AreaLightComponent{
                .color = {1.0f, 0.85f, 0.95f}, .right = {1.0f, 0.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f},
                .intensity = 12.0f, .width = 4.0f, .height = 1.6f, .range = 18.0f});
        }

        // Environment with IBL + exponential height fog
        ecs::Entity env_ent = world.create_entity();
        world.add_component(env_ent, ecs::EnvironmentComponent{
            .sky_hdr_uri = "proc://sky_day",
            .ibl_intensity = 1.25f,
            .fog_density = 0.045f,
            .fog_height_falloff = 0.16f,
            .fog_start = 1.5f,
            .fog_color = {0.52f, 0.66f, 0.84f}
        });
        ecs::propagate_transforms(world);

        // 1. Sun-only baseline capture (enable_advanced_lighting = false)
        {
            Renderer renderer;
            RendererConfig base_cfg{};
            base_cfg.headless = true;
            base_cfg.width = 480;
            base_cfg.height = 270;
            base_cfg.enable_bindless_textures = true;
            base_cfg.enable_advanced_lighting = false;
            STRATUM_EXPECT_TRUE(renderer.init(base_cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_sun_only).has_value());
            renderer.shutdown();
        }

        // 2. Full Rank 11 lighting + CSM + Local Shadow Atlas + IBL + Materials + Transparent + Fog
        {
            Renderer renderer;
            RendererConfig adv_cfg{};
            adv_cfg.headless = true;
            adv_cfg.width = 480;
            adv_cfg.height = 270;
            adv_cfg.enable_validation = true; // Verify 0 Vulkan validation errors across all Rank 11 passes!
            adv_cfg.enable_bindless_textures = true;
            adv_cfg.enable_advanced_lighting = true;
            STRATUM_EXPECT_TRUE(renderer.init(adv_cfg).has_value());

            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_full_a).has_value());

            // Second frame with identical world -> exact repeat determinism!
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_full_b).has_value());

            // Disable height fog and re-render to verify exponential height fog visual contribution
            world.get<ecs::EnvironmentComponent>(env_ent)->fog_density = 0.0f;
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_fog).has_value());

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }
    }

    (void)read_ppm_verify_nonuniform(ppm_sun_only, 480u, 270u);
    (void)read_ppm_verify_nonuniform(ppm_full_a, 480u, 270u);
    (void)read_ppm_verify_nonuniform(ppm_no_fog, 480u, 270u);

    auto cmp_vs_sun = stratum::test::compare_ppm(ppm_full_a, ppm_sun_only);
    STRATUM_EXPECT_TRUE(cmp_vs_sun.has_value());
    STRATUM_EXPECT_TRUE(cmp_vs_sun->dimensions_match);
    STRATUM_EXPECT_TRUE(cmp_vs_sun->ssim < 0.95);

    auto cmp_repeat = stratum::test::compare_ppm(ppm_full_a, ppm_full_b);
    STRATUM_EXPECT_TRUE(cmp_repeat.has_value());
    STRATUM_EXPECT_NEAR(cmp_repeat->ssim, 1.0, 1e-9);
    STRATUM_EXPECT_EQ(cmp_repeat->max_channel_diff, 0u);

    auto cmp_fog = stratum::test::compare_ppm(ppm_full_a, ppm_no_fog);
    STRATUM_EXPECT_TRUE(cmp_fog.has_value());
    STRATUM_EXPECT_TRUE(cmp_fog->ssim < 0.99);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank11_directional_cast_shadows_false_and_antiparallel_view_light) {
    TempDirGuard tmp("render_rank11_shadow_off");
    const auto ppm_base_on = tmp.path / "base_shadow_on.ppm";
    const auto ppm_base_off = tmp.path / "base_shadow_off.ppm";
    const auto ppm_adv_on = tmp.path / "adv_shadow_on.ppm";
    const auto ppm_adv_off = tmp.path / "adv_shadow_off.ppm";

    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(plane_id && cube_id && sphere_id);

        // Camera along +Z looking straight at origin (view direction = +Z on center pixel)
        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf{};
            tf.position = {0.0f, 3.0f, 8.0f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 1.0f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 150.0f, true});
        }

        // Directional sun casting a clear shadow across the bright floor
        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.6f, -0.8f, -0.2f},
            .color = {1.0f, 0.98f, 0.94f},
            .intensity = 3.5f,
            .cast_shadows = true
        });

        // Bright matte floor so sun shadow contrast is large and unmistakable
        {
            ecs::Entity floor = world.create_entity();
            world.add_component(floor, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {24.0f, 1.0f, 24.0f}});
            world.add_component(floor, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true, .cast_shadows = false});
            world.add_component(floor, ecs::MaterialComponent{.base_color = {0.75f, 0.75f, 0.78f, 1.0f}, .metallic = 0.0f, .roughness = 0.8f});
        }

        // Tall shadow caster cube offset to the left so its dark shadow stretches across center floor
        {
            ecs::Entity blocker = world.create_entity();
            world.add_component(blocker, ecs::TransformComponent{.position = {-2.0f, 1.8f, 0.0f}, .scale = {2.2f, 3.6f, 2.2f}});
            world.add_component(blocker, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true});
            world.add_component(blocker, ecs::MaterialComponent{.base_color = {0.25f, 0.35f, 0.55f, 1.0f}, .metallic = 0.1f, .roughness = 0.5f});
        }

        // Sphere directly on the camera-to-light axis for exact anti-parallel V == -L grazing test,
        // plus a transparent velvet glass panel exercising local_shadow_atlas + Charlie sheen in pbr_transparent.frag
        {
            ecs::Entity orb = world.create_entity();
            world.add_component(orb, ecs::TransformComponent{.position = {0.0f, 1.0f, 0.0f}, .scale = {1.1f, 1.1f, 1.1f}});
            world.add_component(orb, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = true});
            world.add_component(orb, ecs::MaterialComponent{
                .base_color = {0.7f, 0.25f, 0.2f, 1.0f}, .metallic = 0.1f, .roughness = 0.4f,
                .sheen = 0.6f, .sheen_color = {1.0f, 0.9f, 0.95f}});

            // Point light placed directly behind the orb along the exact camera->orb line so V == -L!
            ecs::Entity anti_pt = world.create_entity();
            world.add_component(anti_pt, ecs::TransformComponent{.position = {0.0f, -1.0f, -8.0f}});
            world.add_component(anti_pt, ecs::PointLightComponent{
                .color = {1.0f, 0.8f, 0.4f}, .intensity = 20.0f, .range = 24.0f, .cast_shadows = true});

            // Transparent sheen panel in front of the scene
            ecs::Entity veil = world.create_entity();
            world.add_component(veil, ecs::TransformComponent{.position = {2.2f, 1.3f, 2.5f}, .scale = {1.8f, 1.8f, 0.1f}});
            world.add_component(veil, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = false});
            world.add_component(veil, ecs::MaterialComponent{
                .base_color = {0.2f, 0.65f, 0.95f, 0.45f}, .metallic = 0.0f, .roughness = 0.35f,
                .sheen = 0.85f, .sheen_color = {0.9f, 0.95f, 1.0f},
                .alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend)});
        }

        ecs::propagate_transforms(world);

        // 1. Baseline PBR (enable_advanced_lighting = false): toggle DirectionalLightComponent::cast_shadows
        {
            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320;
            cfg.height = 180;
            cfg.enable_validation = true;
            cfg.enable_advanced_lighting = false;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            world.get<ecs::DirectionalLightComponent>(sun)->cast_shadows = true;
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_base_on).has_value());

            world.get<ecs::DirectionalLightComponent>(sun)->cast_shadows = false;
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_base_off).has_value());

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 2. Advanced Lighting (enable_advanced_lighting = true): toggle DirectionalLightComponent::cast_shadows
        {
            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320;
            cfg.height = 180;
            cfg.enable_validation = true;
            cfg.enable_advanced_lighting = true;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            world.get<ecs::DirectionalLightComponent>(sun)->cast_shadows = true;
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_adv_on).has_value());

            world.get<ecs::DirectionalLightComponent>(sun)->cast_shadows = false;
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_adv_off).has_value());

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }
    }

    auto mean_luma = [](const std::filesystem::path& p) -> double {
        auto img = stratum::test::load_ppm(p);
        STRATUM_EXPECT_TRUE(img.has_value());
        if (!img || img->rgb.empty()) return 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < img->rgb.size(); i += 3u) {
            sum += 0.2126 * img->rgb[i] + 0.7152 * img->rgb[i + 1] + 0.0722 * img->rgb[i + 2];
        }
        return sum / static_cast<double>(img->width * img->height);
    };

    // Turning sun cast_shadows off MUST visibly brighten both baseline and advanced lighting frames!
    auto cmp_base = stratum::test::compare_ppm(ppm_base_on, ppm_base_off);
    STRATUM_EXPECT_TRUE(cmp_base.has_value());
    STRATUM_EXPECT_TRUE(cmp_base->mae > 0.5);
    STRATUM_EXPECT_TRUE(mean_luma(ppm_base_off) > mean_luma(ppm_base_on) + 0.5);

    auto cmp_adv = stratum::test::compare_ppm(ppm_adv_on, ppm_adv_off);
    STRATUM_EXPECT_TRUE(cmp_adv.has_value());
    STRATUM_EXPECT_TRUE(cmp_adv->mae > 0.5);
    STRATUM_EXPECT_TRUE(mean_luma(ppm_adv_off) > mean_luma(ppm_adv_on) + 0.5);

    // Center sphere pixel (where V == -L on the back silhouette) must be valid non-NaN lit output
    auto adv_img = stratum::test::load_ppm(ppm_adv_on);
    STRATUM_EXPECT_TRUE(adv_img.has_value());
    if (adv_img) {
        const size_t center = (90u * 320u + 160u) * 3u;
        const uint32_t rgb_sum = adv_img->rgb[center] + adv_img->rgb[center + 1] + adv_img->rgb[center + 2];
        STRATUM_EXPECT_TRUE(rgb_sum > 10u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank15_gpu_compute_particles_soft_depth_fade_and_ribbons) {
    TempDirGuard tmp("render_rank15_particles");
    const auto ppm_on_a = tmp.path / "r15_on_a.ppm";
    const auto ppm_on_b = tmp.path / "r15_on_b.ppm";
    const auto ppm_off = tmp.path / "r15_off.ppm";
    const auto ppm_hard_depth = tmp.path / "r15_hard_depth.ppm";
    const auto ppm_soft_depth = tmp.path / "r15_soft_depth.ppm";

    auto build_vfx_scene = [&](ecs::World& world,
                               assets::AssetRegistry& assets,
                               ecs::Entity& out_orb,
                               ecs::Entity& out_fire,
                               float soft_fade_dist) {
        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(plane_id && cube_id && sphere_id);

        // Camera
        {
            ecs::Entity cam = world.create_entity();
            ecs::TransformComponent tf{};
            tf.position = {0.0f, 2.4f, 7.5f};
            tf.rotation = make_look_at_quat(tf.position, {0.0f, 1.3f, 0.0f});
            world.add_component(cam, tf);
            world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 150.0f, true});
        }
        // Directional Sun
        {
            ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{{-0.4f, -1.0f, -0.3f}, {1.0f, 0.96f, 0.9f}, 2.8f});
        }
        // Floor + intersecting back wall right behind the emitters (tests soft depth-fade!)
        {
            ecs::Entity floor = world.create_entity();
            world.add_component(floor, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {20.0f, 1.0f, 20.0f}});
            world.add_component(floor, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .visible = true, .cast_shadows = false});
            world.add_component(floor, ecs::MaterialComponent{.base_color = {0.20f, 0.22f, 0.26f, 1.0f}, .roughness = 0.7f});

            ecs::Entity wall = world.create_entity();
            world.add_component(wall, ecs::TransformComponent{.position = {0.0f, 1.8f, -0.35f}, .scale = {8.0f, 3.6f, 0.4f}});
            world.add_component(wall, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true});
            world.add_component(wall, ecs::MaterialComponent{.base_color = {0.25f, 0.28f, 0.34f, 1.0f}, .roughness = 0.65f});
        }

        // Additive fire/ember cone emitter with OnDeath spark sub-emitter intersecting near wall
        {
            ecs::Entity fire = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name("FireCone");
            world.add_component(fire, nc);
            world.add_component(fire, ecs::TransformComponent{.position = {-1.8f, 0.8f, 0.2f}});
            ecs::ParticleEmitterComponent pec{};
            pec.seed = 404u;
            pec.max_particles = 128u;
            pec.spawn_rate = 60.0f;
            pec.burst_count = 24u;
            pec.lifetime_min = 0.25f;
            pec.lifetime_max = 0.42f;
            pec.shape = static_cast<uint8_t>(particles::EmitterShape::Cone);
            pec.shape_radius = 0.35f;
            pec.cone_angle_deg = 25.0f;
            pec.emit_direction = {0.0f, 1.0f, 0.0f};
            pec.speed_min = 1.6f;
            pec.speed_max = 3.2f;
            pec.gravity_scale = -0.2f;
            pec.drag = 0.3f;
            pec.blend_mode = static_cast<uint8_t>(particles::ParticleBlendMode::Additive);
            pec.soft_fade_dist = soft_fade_dist;
            pec.size_keys[0] = 0.45f;
            pec.size_keys[1] = 0.75f;
            pec.size_keys[2] = 0.45f;
            pec.size_keys[3] = 0.10f;
            pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnDeath);
            pec.sub_emitter_count = 3u;
            pec.sub_emitter_lifetime_min = 0.25f;
            pec.sub_emitter_lifetime_max = 0.45f;
            pec.sub_emitter_size_start = 0.24f;
            pec.sub_emitter_size_end = 0.04f;
            world.add_component(fire, pec);
            out_fire = fire;
        }

        // AlphaBlend smoke sphere emitter
        {
            ecs::Entity smoke = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name("SmokePlume");
            world.add_component(smoke, nc);
            world.add_component(smoke, ecs::TransformComponent{.position = {1.8f, 1.2f, 0.35f}});
            ecs::ParticleEmitterComponent pec{};
            pec.seed = 505u;
            pec.max_particles = 96u;
            pec.spawn_rate = 35.0f;
            pec.burst_count = 16u;
            pec.lifetime_min = 0.6f;
            pec.lifetime_max = 1.0f;
            pec.shape = static_cast<uint8_t>(particles::EmitterShape::Sphere);
            pec.shape_radius = 0.55f;
            pec.speed_min = 0.4f;
            pec.speed_max = 1.1f;
            pec.gravity_scale = -0.15f;
            pec.drag = 0.6f;
            pec.blend_mode = static_cast<uint8_t>(particles::ParticleBlendMode::AlphaBlend);
            pec.soft_fade_dist = soft_fade_dist;
            pec.color_keys[0] = {0.75f, 0.82f, 0.95f, 0.85f};
            pec.color_keys[1] = {0.55f, 0.65f, 0.82f, 0.65f};
            pec.color_keys[2] = {0.35f, 0.42f, 0.55f, 0.30f};
            pec.color_keys[3] = {0.20f, 0.25f, 0.35f, 0.0f};
            pec.size_keys[0] = 0.55f;
            pec.size_keys[1] = 0.90f;
            pec.size_keys[2] = 1.15f;
            pec.size_keys[3] = 0.70f;
            world.add_component(smoke, pec);
        }

        // Moving orb with glowing RibbonTrail sweeping across the center of the viewport
        {
            ecs::Entity orb = world.create_entity();
            ecs::NameComponent nc{};
            nc.set_name("TrailOrb");
            world.add_component(orb, nc);
            world.add_component(orb, ecs::TransformComponent{.position = {-2.2f, 1.5f, 1.4f}, .scale = {0.35f, 0.35f, 0.35f}});
            world.add_component(orb, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = false});
            world.add_component(orb, ecs::MaterialComponent{.base_color = {1.0f, 0.85f, 0.25f, 1.0f}, .emissive = 1.5f});
            ecs::ParticleEmitterComponent pec{};
            pec.seed = 606u;
            pec.max_particles = 32u;
            pec.spawn_rate = 12.0f;
            pec.lifetime_min = 0.35f;
            pec.lifetime_max = 0.6f;
            pec.shape = static_cast<uint8_t>(particles::EmitterShape::Point);
            pec.speed_min = 0.3f;
            pec.speed_max = 0.8f;
            pec.blend_mode = static_cast<uint8_t>(particles::ParticleBlendMode::Additive);
            pec.soft_fade_dist = soft_fade_dist;
            pec.ribbon_enabled = true;
            pec.ribbon_max_points = 40u;
            pec.ribbon_lifetime = 1.0f;
            pec.ribbon_min_dist = 0.04f;
            pec.ribbon_width_start = 0.55f;
            pec.ribbon_width_end = 0.08f;
            pec.ribbon_color_start = {0.25f, 0.95f, 1.0f, 1.0f};
            pec.ribbon_color_end = {0.15f, 0.35f, 1.0f, 0.0f};
            world.add_component(orb, pec);
            out_orb = orb;
        }
        ecs::propagate_transforms(world);
    };

    auto run_vfx_pass = [&](const std::filesystem::path& out_ppm,
                            bool enable_particles,
                            float soft_fade_dist,
                            ParticleGpuStats& out_gpu_stats) {
        ecs::World world;
        assets::AssetRegistry assets;
        ecs::Entity orb = ecs::Entity::null();
        ecs::Entity fire = ecs::Entity::null();
        build_vfx_scene(world, assets, orb, fire, soft_fade_dist);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 480;
        cfg.height = 270;
        cfg.enable_validation = true;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = true;
        cfg.enable_particles = enable_particles;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        constexpr int kSteps = 32;
        for (int f = 0; f < kSteps; ++f) {
            const float u = static_cast<float>(f) / static_cast<float>(kSteps - 1);
            if (auto* tf = world.get<ecs::TransformComponent>(orb)) {
                tf->position = {-2.2f + u * 4.4f, 1.4f + std::sin(u * 4.2f) * 0.8f, 1.3f};
                tf->dirty = true;
            }
            ecs::propagate_transforms(world);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }

        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        out_gpu_stats = renderer.particle_gpu_stats();
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(out_ppm).has_value());
        renderer.shutdown();
    };

    ParticleGpuStats stats_a{}, stats_b{}, stats_off{}, stats_hard{}, stats_soft{};
    run_vfx_pass(ppm_on_a, true, 0.65f, stats_a);
    run_vfx_pass(ppm_on_b, true, 0.65f, stats_b);
    run_vfx_pass(ppm_off, false, 0.65f, stats_off);
    run_vfx_pass(ppm_hard_depth, true, 0.0f, stats_hard);
    run_vfx_pass(ppm_soft_depth, true, 2.5f, stats_soft);

    // GPU compute simulation verified live & producing OnDeath sub-emits + ribbons
    STRATUM_EXPECT_TRUE(stats_a.gpu_particles_alive > 20u);
    STRATUM_EXPECT_TRUE(stats_a.gpu_sub_emits_total > 10ULL);
    STRATUM_EXPECT_TRUE(stats_a.ribbon_verts >= 16u);
    STRATUM_EXPECT_EQ(stats_a.gpu_particles_alive, stats_b.gpu_particles_alive);

    // Visual distinction vs particles disabled (SSIM < 0.99)
    auto cmp_off = stratum::test::compare_ppm(ppm_on_a, ppm_off);
    STRATUM_EXPECT_TRUE(cmp_off.has_value());
    STRATUM_EXPECT_TRUE(cmp_off->dimensions_match);
    STRATUM_EXPECT_TRUE(cmp_off->ssim < 0.99);

    // Bit-exact repeat determinism across runs (SSIM == 1.0, max_channel_diff == 0)
    auto cmp_rep = stratum::test::compare_ppm(ppm_on_a, ppm_on_b);
    STRATUM_EXPECT_TRUE(cmp_rep.has_value());
    STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
    STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);

    // Soft depth-fade near intersecting wall produces smoother/distinct output vs hard intersection (soft_fade_dist=0)
    auto cmp_soft = stratum::test::compare_ppm(ppm_hard_depth, ppm_soft_depth);
    STRATUM_EXPECT_TRUE(cmp_soft.has_value());
    STRATUM_EXPECT_TRUE(cmp_soft->mae > 0.1);

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank15_gpu_regression_parent_rot_inflight_stats_cross_target_and_burst_parity) {
    // 1. In-flight stats drain parity: 10 frames x 1 parent/tick x 3 OnBirth children == 30 sub-emits (no dropped slot!)
    {
        ecs::World world;
        assets::AssetRegistry assets;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{.position = {0.0f, 2.0f, 8.0f}});
        world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 100.0f, true});

        const ecs::Entity em = world.create_entity();
        ecs::NameComponent nc{};
        nc.set_name("OnBirthCounter");
        world.add_component(em, nc);
        world.add_component(em, ecs::TransformComponent{.position = {0.0f, 1.5f, 0.0f}});
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 777u;
        pec.max_particles = 32u;
        pec.spawn_rate = 60.0f; // 1 parent per 1/60s tick
        pec.lifetime_min = 2.0f;
        pec.lifetime_max = 2.0f;
        pec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnBirth);
        pec.sub_emitter_count = 3u;
        pec.sub_emitter_lifetime_min = 2.0f;
        pec.sub_emitter_lifetime_max = 2.0f;
        world.add_component(em, pec);
        ecs::propagate_transforms(world);

        particles::ParticleSystemCpu cpu_ref;
        for (int i = 0; i < 10; ++i) {
            cpu_ref.step(world, 1.0f / 60.0f);
        }
        STRATUM_EXPECT_EQ(cpu_ref.stats().sub_emits, 30ULL);
        cpu_ref.clear();

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 256;
        cfg.height = 144;
        cfg.enable_validation = true;
        cfg.enable_particles = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        for (int i = 0; i < 10; ++i) {
            renderer.set_particle_step_params(1u, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        const ParticleGpuStats gs = renderer.particle_gpu_stats();
        STRATUM_EXPECT_EQ(gs.gpu_sub_emits_total, 30ULL);
        STRATUM_EXPECT_EQ(gs.gpu_particles_alive, 40u);
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    // 2. Cross-emitter sub_emitter_target + use_gpu_compute=false render & stats parity on GPU
    {
        const auto dir = core::os_temp_dir() / ("stratum_rank15_reg_" + std::to_string(core::os_pid()));
        std::filesystem::create_directories(dir);
        const auto ppm_on = dir / "cross_on.ppm";
        const auto ppm_off = dir / "cross_off.ppm";

        auto run_cross = [&](const std::filesystem::path& out_ppm, bool enable_particles, ParticleGpuStats& out_gs) {
            ecs::World world;
            assets::AssetRegistry assets;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{.position = {0.0f, 1.5f, 6.0f}});
            world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 100.0f, true});

            const ecs::Entity parent_em = world.create_entity();
            ecs::NameComponent pnc{};
            pnc.set_name("SourceEmitter");
            world.add_component(parent_em, pnc);
            world.add_component(parent_em, ecs::TransformComponent{.position = {0.0f, 1.5f, 0.0f}});
            ecs::ParticleEmitterComponent ppec{};
            ppec.seed = 11u;
            ppec.max_particles = 16u;
            ppec.spawn_rate = 0.0f;
            ppec.burst_count = 8u;
            ppec.lifetime_min = 0.01f;
            ppec.lifetime_max = 0.01f;
            ppec.sub_emitter_trigger = static_cast<uint8_t>(particles::SubEmitterTrigger::OnDeath);
            ppec.sub_emitter_count = 4u;
            ppec.sub_emitter_target = "TargetSparks";
            world.add_component(parent_em, ppec);

            const ecs::Entity target_em = world.create_entity();
            ecs::NameComponent tnc{};
            tnc.set_name("TargetSparks");
            world.add_component(target_em, tnc);
            world.add_component(target_em, ecs::TransformComponent{.position = {0.0f, 1.5f, 0.0f}});
            ecs::ParticleEmitterComponent tpec{};
            tpec.seed = 22u;
            tpec.max_particles = 64u;
            tpec.spawn_rate = 0.0f;
            tpec.burst_count = 0u;
            tpec.lifetime_min = 2.0f;
            tpec.lifetime_max = 2.0f;
            for (int k = 0; k < 4; ++k) {
                tpec.size_keys[k] = 0.8f;
                tpec.color_keys[k] = Float4{1.0f, 0.85f, 0.15f, 1.0f};
            }
            world.add_component(target_em, tpec);

            // Also verify explicit use_gpu_compute = false emitter renders and reports exact alive count
            const ecs::Entity cpu_em = world.create_entity();
            ecs::NameComponent cnc{};
            cnc.set_name("CpuOnlyEmitter");
            world.add_component(cpu_em, cnc);
            world.add_component(cpu_em, ecs::TransformComponent{.position = {-1.2f, 1.5f, 0.0f}});
            ecs::ParticleEmitterComponent cpec{};
            cpec.seed = 33u;
            cpec.max_particles = 16u;
            cpec.spawn_rate = 0.0f;
            cpec.burst_count = 12u;
            cpec.lifetime_min = 2.0f;
            cpec.lifetime_max = 2.0f;
            cpec.use_gpu_compute = false;
            for (int k = 0; k < 4; ++k) {
                cpec.size_keys[k] = 0.6f;
            }
            world.add_component(cpu_em, cpec);
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 256;
            cfg.height = 144;
            cfg.enable_validation = true;
            cfg.enable_particles = enable_particles;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
            for (int f = 0; f < 3; ++f) {
                renderer.set_particle_step_params(1u, 0.02f, Vec3::zero(), nullptr);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            out_gs = renderer.particle_gpu_stats();
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(out_ppm).has_value());
            renderer.shutdown();
        };

        ParticleGpuStats gs_on{}, gs_off{};
        run_cross(ppm_on, true, gs_on);
        run_cross(ppm_off, false, gs_off);
        // 32 alive in TargetSparks (8 OnDeath * 4) + 12 alive in CpuOnlyEmitter = 44 alive, 32 sub-emits
        STRATUM_EXPECT_EQ(gs_on.gpu_particles_alive, 44u);
        STRATUM_EXPECT_EQ(gs_on.gpu_sub_emits_total, 32ULL);
        auto cmp = stratum::test::compare_ppm(ppm_on, ppm_off);
        STRATUM_EXPECT_TRUE(cmp.has_value());
        STRATUM_EXPECT_TRUE(cmp->ssim < 0.99);

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // 3. Parented rotated GPU emitter + disabled-emitter burst ignore + uint32 burst saturation
    {
        const auto dir = core::os_temp_dir() / ("stratum_rank15_rot_" + std::to_string(core::os_pid()));
        std::filesystem::create_directories(dir);
        const auto ppm_rot = dir / "parent_rot.ppm";

        ecs::World world;
        assets::AssetRegistry assets;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{.position = {0.0f, 0.0f, 6.0f}});
        world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 100.0f, true});

        // Parent rotated +90 deg Z -> local +Y emit_direction rotates to world -X (left side of frame)
        const ecs::Entity parent = world.create_entity();
        world.add_component(parent, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 0.0f},
            .rotation = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), radians(90.0f))
        });
        const ecs::Entity child = world.create_entity();
        ecs::NameComponent cnc{};
        cnc.set_name("RotGpuChild");
        world.add_component(child, cnc);
        world.add_component(child, ecs::TransformComponent{});
        ecs::ParticleEmitterComponent pec{};
        pec.seed = 99u;
        pec.max_particles = 16u;
        pec.spawn_rate = 0.0f;
        pec.burst_count = 0u;
        pec.lifetime_min = 3.0f;
        pec.lifetime_max = 3.0f;
        pec.shape = static_cast<uint8_t>(particles::EmitterShape::Point);
        pec.emit_direction = {0.0f, 1.0f, 0.0f};
        pec.speed_min = 5.0f;
        pec.speed_max = 5.0f;
        pec.spread_deg = 0.0f;
        pec.gravity_scale = 0.0f;
        pec.drag = 0.0f;
        for (int k = 0; k < 4; ++k) {
            pec.size_keys[k] = 1.6f;
            pec.color_keys[k] = Float4{1.0f, 0.9f, 0.1f, 1.0f};
        }
        world.add_component(child, pec);
        ecs::attach_child(world, child, parent);

        const ecs::Entity dis = world.create_entity();
        ecs::NameComponent dnc{};
        dnc.set_name("DisabledGpu");
        world.add_component(dis, dnc);
        world.add_component(dis, ecs::TransformComponent{});
        ecs::ParticleEmitterComponent dpec = pec;
        dpec.enabled = false;
        world.add_component(dis, dpec);
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 256;
        cfg.height = 144;
        cfg.enable_validation = true;
        cfg.enable_particles = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        // Saturate burst count (0xFFFFFFFFu + 1u -> 16 alive) and burst disabled emitter (-> 0 alive)
        renderer.trigger_particle_burst(child, 0xFFFFFFFFu);
        renderer.trigger_particle_burst(child, 1u);
        renderer.trigger_particle_burst(dis, 10u);

        for (int f = 0; f < 5; ++f) {
            renderer.set_particle_step_params(1u, 0.1f, Vec3::zero(), nullptr);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        STRATUM_EXPECT_EQ(renderer.particle_gpu_stats().gpu_particles_alive, 16u);
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_rot).has_value());
        renderer.shutdown();

        // Inspect dumped PPM: left-center quadrant (where -X particles flew to x = -2.0 -> u ~ 0.32, v = 0.5)
        // must be substantially brighter than both right-center and top-center (where +Y bug would fly).
        std::ifstream ifs(ppm_rot, std::ios::binary);
        STRATUM_EXPECT_TRUE(ifs.is_open());
        std::string magic;
        int w = 0, h = 0, maxv = 0;
        ifs >> magic >> w >> h >> maxv;
        ifs.get();
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
        ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        auto avg_luma_rect = [&](int x0, int y0, int x1, int y1) -> double {
            double sum = 0.0;
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
                    sum += static_cast<double>(rgb[idx]) + static_cast<double>(rgb[idx + 1u]) + static_cast<double>(rgb[idx + 2u]);
                    ++cnt;
                }
            }
            return (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
        };
        const double left_mid = avg_luma_rect(w / 8, h / 3, (w * 3) / 8, (h * 2) / 3);
        const double right_mid = avg_luma_rect((w * 5) / 8, h / 3, (w * 7) / 8, (h * 2) / 3);
        const double top_mid = avg_luma_rect((w * 3) / 8, h / 12, (w * 5) / 8, h / 3);
        STRATUM_EXPECT_TRUE(left_mid > right_mid + 30.0);
        STRATUM_EXPECT_TRUE(left_mid > top_mid + 30.0);

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Particles).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank17_vulkan_cdlod_terrain_splatmap_csm_and_fog) {
    const auto dir = core::os_temp_dir() / ("stratum_rank17_terrain_" + std::to_string(core::os_pid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const auto ppm_on_a = dir / "terrain_on_a.ppm";
    const auto ppm_on_b = dir / "terrain_on_b.ppm";
    const auto ppm_off = dir / "terrain_off.ppm";

    {
        ecs::World world;
        assets::AssetRegistry assets;

        auto tex_id = assets.load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(tex_id.has_value());

        ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {-22.0f, 10.0f, 24.0f},
            .rotation = Quat::from_axis_angle(Vec3::unit_y(), radians(-38.0f)) *
                        Quat::from_axis_angle(Vec3::unit_x(), radians(-20.0f))
        });
        world.add_component(cam, ecs::CameraComponent{.fov_y_deg = 58.0f, .near_z = 0.1f, .far_z = 300.0f, .primary = true});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -1.0f, -0.35f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 3.2f,
            .cast_shadows = true
        });

        ecs::Entity pt = world.create_entity();
        world.add_component(pt, ecs::TransformComponent{.position = {0.0f, 8.0f, 0.0f}});
        world.add_component(pt, ecs::PointLightComponent{
            .color = {1.0f, 0.55f, 0.22f}, .intensity = 28.0f, .range = 30.0f, .cast_shadows = false
        });

        ecs::Entity env = world.create_entity();
        world.add_component(env, ecs::EnvironmentComponent{
            .sky_hdr_uri = "proc://sky_day",
            .ibl_intensity = 1.15f,
            .fog_density = 0.018f,
            .fog_height_falloff = 0.12f,
            .fog_start = 4.0f,
            .fog_color = {0.50f, 0.64f, 0.82f}
        });

        // Procedural 4-layer splatmap CDLOD terrain (zero mesh entities -> verifies terrain-only viewport/scissor!)
        auto td = std::make_shared<terrain::TerrainData>();
        terrain::TerrainProceduralParams pp{};
        pp.seed = 1717u;
        pp.octaves = 5u;
        pp.frequency = 0.055f;
        pp.ridge_weight = 0.40f;
        STRATUM_EXPECT_TRUE(td->generate_procedural(65u, 65u, 80.0f, 80.0f, 14.0f, pp).has_value());

        ecs::Entity tent = world.create_entity();
        world.add_component(tent, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}});
        ecs::TerrainComponent tc{};
        tc.width = 65u;
        tc.depth = 65u;
        tc.world_size_x = 80.0f;
        tc.world_size_z = 80.0f;
        tc.height_scale = 14.0f;
        tc.lod_max_depth = 4u;
        tc.leaf_grid_cells = 8u;
        tc.lod_distance_scale = 1.25f;
        tc.skirt_depth = 0.8f;
        tc.layer_albedo_tex_id[0] = tex_id ? *tex_id : 0u;
        tc.terrain_data = td;
        world.add_component(tent, std::move(tc));
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 384;
        cfg.height = 216;
        cfg.enable_validation = true;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_on_a).has_value());

        const TerrainGpuStats tstats = renderer.terrain_gpu_stats();
        STRATUM_EXPECT_EQ(tstats.terrain_count, 1u);
        STRATUM_EXPECT_TRUE(tstats.active_chunks >= 4u);
        STRATUM_EXPECT_TRUE(tstats.active_lod_levels >= 2u);
        STRATUM_EXPECT_TRUE(tstats.total_triangles > 100u);

        // Repeat determinism check
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_on_b).has_value());

        // Toggle terrain off for A/B visual difference check
        world.get<ecs::TerrainComponent>(tent)->visible = false;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_off).has_value());
        STRATUM_EXPECT_EQ(renderer.terrain_gpu_stats().active_chunks, 0u);

        // Regression #2: Repeated reset_terrains() (>128 cycles) must recycle descriptor sets without
        // exhausting desc_pool_ (VK_ERROR_OUT_OF_POOL_MEMORY) and without deadlocking fences!
        world.get<ecs::TerrainComponent>(tent)->visible = true;
        for (uint32_t cyc = 0u; cyc < 140u; ++cyc) {
            renderer.reset_terrains();
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_EQ(renderer.terrain_gpu_stats().terrain_count, 1u);

        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    auto cmp_det = stratum::test::compare_ppm(ppm_on_a, ppm_on_b);
    STRATUM_EXPECT_TRUE(cmp_det.has_value());
    if (cmp_det) {
        STRATUM_EXPECT_NEAR(cmp_det->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_det->max_channel_diff, 0u);
    }

    auto cmp_ab = stratum::test::compare_ppm(ppm_on_a, ppm_off);
    STRATUM_EXPECT_TRUE(cmp_ab.has_value());
    if (cmp_ab) {
        STRATUM_EXPECT_TRUE(cmp_ab->dimensions_match);
        STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.95);
    }

    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::stats(MemoryTag::Terrain).current_bytes, 0ULL);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank20_custom_material_pipeline_fresnel_time_and_hot_reload) {
    if (scene::find_glslc_executable().empty()) {
        std::printf("  [skip] glslc not found on PATH\n");
        return;
    }

    const std::filesystem::path dir = core::os_temp_dir() / "stratum_test_rank20_custom_mat";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    const std::filesystem::path ppm_default = dir / "default.ppm";
    const std::filesystem::path ppm_t0 = dir / "custom_t0.ppm";
    const std::filesystem::path ppm_t1 = dir / "custom_t1.ppm";
    const std::filesystem::path ppm_hot = dir / "custom_hot.ppm";
    const std::filesystem::path ppm_blend = dir / "custom_blend.ppm";

    // Build custom Fresnel + UVPan + Time + Lerp + TextureSample material graph
    auto make_custom_graph = [](Float4 core_col, Float4 rim_col, float emissive_gain, uint8_t alpha_mode) {
        scene::MaterialGraph g{};
        g.name = "Rank20GpuTest";
        g.alpha_mode = alpha_mode;
        g.alpha_cutoff = 0.5f;

        scene::MaterialNode n_time{};
        n_time.id = 1u; n_time.kind = scene::MaterialNodeKind::Time; n_time.name = "Time";

        scene::MaterialNode n_pan{};
        n_pan.id = 2u; n_pan.kind = scene::MaterialNodeKind::UVPan; n_pan.name = "Pan";
        n_pan.vec2_val = {0.75f, 0.35f}; n_pan.vec2_val2 = {2.0f, 2.0f};

        scene::MaterialNode n_tex{};
        n_tex.id = 3u; n_tex.kind = scene::MaterialNodeKind::TextureSample; n_tex.name = "Tex";
        n_tex.texture_uri = "tex://checker"; n_tex.texture_srgb = true;

        scene::MaterialNode n_c0{};
        n_c0.id = 4u; n_c0.kind = scene::MaterialNodeKind::ConstantColor; n_c0.name = "Core";
        n_c0.vec4_val = core_col;

        scene::MaterialNode n_c1{};
        n_c1.id = 5u; n_c1.kind = scene::MaterialNodeKind::ConstantColor; n_c1.name = "Rim";
        n_c1.vec4_val = rim_col;

        scene::MaterialNode n_fr{};
        n_fr.id = 6u; n_fr.kind = scene::MaterialNodeKind::Fresnel; n_fr.name = "Fresnel";
        n_fr.float_val = 2.2f; n_fr.float_val2 = 0.12f;

        scene::MaterialNode n_lerp{};
        n_lerp.id = 7u; n_lerp.kind = scene::MaterialNodeKind::Lerp; n_lerp.name = "Lerp";

        scene::MaterialNode n_pulse{};
        n_pulse.id = 8u; n_pulse.kind = scene::MaterialNodeKind::Math; n_pulse.name = "Pulse";
        n_pulse.math_op = scene::MaterialMathOp::Add; n_pulse.float_val2 = emissive_gain;

        scene::MaterialNode n_mul{};
        n_mul.id = 9u; n_mul.kind = scene::MaterialNodeKind::Math; n_mul.name = "TexMul";
        n_mul.math_op = scene::MaterialMathOp::Mul;

        scene::MaterialNode n_em{};
        n_em.id = 10u; n_em.kind = scene::MaterialNodeKind::Math; n_em.name = "EmissiveScale";
        n_em.math_op = scene::MaterialMathOp::Mul;

        scene::MaterialNode n_master{};
        n_master.id = 11u; n_master.kind = scene::MaterialNodeKind::MasterPBR; n_master.name = "Master";
        n_master.master_metallic = 0.15f;
        n_master.master_roughness = 0.18f;
        n_master.master_clearcoat = 1.0f;
        n_master.master_opacity = (alpha_mode == 2u) ? 0.45f : 1.0f;

        g.nodes = {n_time, n_pan, n_tex, n_c0, n_c1, n_fr, n_lerp, n_pulse, n_mul, n_em, n_master};
        g.links = {
            {1u, "time", 2u, "time"},
            {2u, "uv", 3u, "uv"},
            {4u, "rgb", 7u, "a"},
            {5u, "rgb", 7u, "b"},
            {6u, "value", 7u, "t"},
            {7u, "out", 11u, "BaseColor"},
            {1u, "sin_time", 8u, "a"},
            {3u, "rgb", 9u, "a"},
            {8u, "out", 9u, "b"},
            {9u, "out", 10u, "a"},
            {7u, "out", 10u, "b"},
            {10u, "out", 11u, "Emissive"},
        };
        return g;
    };

    {
        assets::AssetRegistry assets;
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        auto checker_id = assets.load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(checker_id.has_value());

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 1.2f, 3.6f},
            .rotation = make_look_at_quat({0.0f, 1.2f, 3.6f}, {0.0f, 1.0f, 0.0f})
        });
        world.add_component(cam, ecs::CameraComponent{.fov_y_deg = 52.0f, .near_z = 0.1f, .far_z = 80.0f, .primary = true});

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.35f, -0.9f, -0.3f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 2.8f,
            .cast_shadows = true
        });

        const ecs::Entity floor = world.create_entity();
        world.add_component(floor, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {8.0f, 1.0f, 8.0f}});
        world.add_component(floor, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id});
        world.add_component(floor, ecs::MaterialComponent{.base_color = {0.25f, 0.28f, 0.32f, 1.0f}, .roughness = 0.7f});

        const ecs::Entity orb = world.create_entity();
        world.add_component(orb, ecs::TransformComponent{.position = {0.0f, 1.05f, 0.0f}, .scale = {1.6f, 1.6f, 1.6f}});
        world.add_component(orb, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id});
        world.add_component(orb, ecs::MaterialComponent{
            .base_color = {0.55f, 0.55f, 0.55f, 1.0f},
            .metallic = 0.1f,
            .roughness = 0.45f,
            .albedo_tex_id = *checker_id
        });
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 180;
        cfg.enable_validation = true;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = true;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        // 1. Baseline default PBR render
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_default).has_value());
        STRATUM_EXPECT_EQ(renderer.custom_material_count(), 0u);
        STRATUM_EXPECT_EQ(renderer.last_frame_stats().custom_material_draws, 0u);

        // 2. Compile & register cyan Fresnel+Time+UVPan custom shader
        const scene::MaterialGraph g_cyan = make_custom_graph(
            {0.04f, 0.14f, 0.55f, 1.0f}, {0.10f, 0.72f, 0.95f, 1.0f}, 0.5f, 0u);
        scene::MaterialCompileOptions copts{};
        copts.bindless_textures = renderer.bindless_textures_active();
        auto comp_cyan = scene::compile_material_graph(g_cyan, copts);
        STRATUM_EXPECT_TRUE(comp_cyan.has_value());
        auto spv_cyan = scene::compile_material_glsl_to_spv(comp_cyan->glsl_fragment_source, "cyan.frag");
        STRATUM_EXPECT_TRUE(spv_cyan.has_value());

        const uint64_t mat_id = comp_cyan->graph_hash;
        STRATUM_EXPECT_TRUE(renderer.register_custom_material_spv(mat_id, *spv_cyan, false).has_value());
        STRATUM_EXPECT_TRUE(renderer.has_custom_material(mat_id));
        STRATUM_EXPECT_EQ(renderer.custom_material_count(), 1u);

        world.get<ecs::MaterialComponent>(orb)->custom_material_id = mat_id;
        renderer.set_shader_time(0.0f);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_t0).has_value());
        STRATUM_EXPECT_EQ(renderer.last_frame_stats().custom_material_draws, 1u);
        STRATUM_EXPECT_EQ(renderer.last_frame_stats().custom_material_pipelines, 1u);

        // 3. Advance shader time t=0.0 -> t=1.5s to verify animated Time + UVPan shader output delta
        renderer.set_shader_time(1.5f);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_t1).has_value());

        // 4. Live hot-recompile swap under the SAME material_id (cyan -> bright golden-amber glow)
        const scene::MaterialGraph g_hot = make_custom_graph(
            {1.0f, 0.72f, 0.08f, 1.0f}, {1.0f, 0.95f, 0.45f, 1.0f}, 3.2f, 0u);
        auto comp_hot = scene::compile_material_graph(g_hot, copts);
        STRATUM_EXPECT_TRUE(comp_hot.has_value());
        auto spv_hot = scene::compile_material_glsl_to_spv(comp_hot->glsl_fragment_source, "hot.frag");
        STRATUM_EXPECT_TRUE(spv_hot.has_value());
        STRATUM_EXPECT_TRUE(renderer.register_custom_material_spv(mat_id, *spv_hot, false).has_value());
        STRATUM_EXPECT_EQ(renderer.custom_material_count(), 1u); // Replaced in-place cleanly!
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hot).has_value());

        // 5. Alpha-blended custom material pass (1 color attachment)
        const scene::MaterialGraph g_blend = make_custom_graph(
            {0.15f, 0.85f, 0.45f, 0.45f}, {0.45f, 1.0f, 0.75f, 0.45f}, 0.8f, 2u);
        auto comp_blend = scene::compile_material_graph(g_blend, copts);
        STRATUM_EXPECT_TRUE(comp_blend.has_value());
        auto spv_blend = scene::compile_material_glsl_to_spv(comp_blend->glsl_fragment_source, "blend.frag");
        STRATUM_EXPECT_TRUE(spv_blend.has_value());
        const uint64_t blend_id = comp_blend->graph_hash;
        STRATUM_EXPECT_TRUE(renderer.register_custom_material_spv(blend_id, *spv_blend, true).has_value());
        world.get<ecs::MaterialComponent>(orb)->custom_material_id = blend_id;
        world.get<ecs::MaterialComponent>(orb)->alpha_mode = 2u;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_blend).has_value());
        STRATUM_EXPECT_EQ(renderer.last_frame_stats().custom_material_draws, 1u);

        // 6. Regression #1a: Opaque 3-MRT custom pipeline with entity alpha_mode=Blend MUST NOT trigger
        //    Vulkan VUID-vkCmdDrawIndexed-colorAttachmentCount-06179 mismatch!
        world.get<ecs::MaterialComponent>(orb)->custom_material_id = mat_id;
        world.get<ecs::MaterialComponent>(orb)->alpha_mode = 2u; // Blend mode on opaque pipeline
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

        // Unregister and verify zero Vulkan validation errors & clean teardown
        renderer.unregister_custom_material(blend_id);
        STRATUM_EXPECT_EQ(renderer.custom_material_count(), 1u);
        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    // 7. Regression #1b: Baseline directional shadow pass (enable_advanced_lighting=false) MUST cast
    //    shadows from custom opaque materials!
    {
        const std::filesystem::path ppm_shad_on = dir / "base_shadow_on.ppm";
        const std::filesystem::path ppm_shad_off = dir / "base_shadow_off.ppm";

        assets::AssetRegistry assets;
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(plane_id.has_value());

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 3.2f, 4.2f},
            .rotation = make_look_at_quat({0.0f, 3.2f, 4.2f}, {0.4f, 0.2f, 0.0f})
        });
        world.add_component(cam, ecs::CameraComponent{.fov_y_deg = 52.0f, .near_z = 0.1f, .far_z = 80.0f, .primary = true});

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -0.85f, -0.25f},
            .color = {1.0f, 0.98f, 0.94f},
            .intensity = 3.2f,
            .cast_shadows = true
        });

        const ecs::Entity floor = world.create_entity();
        world.add_component(floor, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}, .scale = {10.0f, 1.0f, 10.0f}});
        world.add_component(floor, ecs::MeshRendererComponent{.mesh_asset_id = *plane_id, .cast_shadows = false});
        world.add_component(floor, ecs::MaterialComponent{.base_color = {0.82f, 0.82f, 0.82f, 1.0f}, .roughness = 0.85f});

        const ecs::Entity caster = world.create_entity();
        world.add_component(caster, ecs::TransformComponent{.position = {-0.6f, 1.4f, 0.0f}, .scale = {1.35f, 1.35f, 1.35f}});
        world.add_component(caster, ecs::MeshRendererComponent{.mesh_asset_id = *sphere_id, .cast_shadows = true});
        world.add_component(caster, ecs::MaterialComponent{.base_color = {0.25f, 0.65f, 0.95f, 1.0f}, .roughness = 0.35f});
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 320;
        cfg.height = 180;
        cfg.enable_validation = true;
        cfg.enable_bindless_textures = true;
        cfg.enable_advanced_lighting = false; // Baseline single directional shadow map path!
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        const scene::MaterialGraph g_op = make_custom_graph(
            {0.10f, 0.45f, 0.85f, 1.0f}, {0.35f, 0.85f, 1.0f, 1.0f}, 0.2f, 0u);
        scene::MaterialCompileOptions copts{};
        copts.bindless_textures = renderer.bindless_textures_active();
        auto comp_op = scene::compile_material_graph(g_op, copts);
        STRATUM_EXPECT_TRUE(comp_op.has_value());
        auto spv_op = scene::compile_material_glsl_to_spv(comp_op->glsl_fragment_source, "base_shad.frag");
        STRATUM_EXPECT_TRUE(spv_op.has_value());
        STRATUM_EXPECT_TRUE(renderer.register_custom_material_spv(comp_op->graph_hash, *spv_op, false).has_value());

        world.get<ecs::MaterialComponent>(caster)->custom_material_id = comp_op->graph_hash;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_shad_on).has_value());

        world.get<ecs::MeshRendererComponent>(caster)->cast_shadows = false;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_shad_off).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();

        auto cmp_shad = stratum::test::compare_ppm(ppm_shad_on, ppm_shad_off);
        STRATUM_EXPECT_TRUE(cmp_shad.has_value());
        if (cmp_shad) {
            STRATUM_EXPECT_TRUE(cmp_shad->max_channel_diff > 10u);
        }
    }

    auto cmp_def_t0 = stratum::test::compare_ppm(ppm_default, ppm_t0);
    STRATUM_EXPECT_TRUE(cmp_def_t0.has_value());
    if (cmp_def_t0) {
        STRATUM_EXPECT_TRUE(cmp_def_t0->ssim < 0.98);
    }

    auto cmp_t0_t1 = stratum::test::compare_ppm(ppm_t0, ppm_t1);
    STRATUM_EXPECT_TRUE(cmp_t0_t1.has_value());
    if (cmp_t0_t1) {
        STRATUM_EXPECT_TRUE(cmp_t0_t1->ssim < 0.999);
        STRATUM_EXPECT_TRUE(cmp_t0_t1->max_channel_diff > 5u);
    }

    auto cmp_t1_hot = stratum::test::compare_ppm(ppm_t1, ppm_hot);
    STRATUM_EXPECT_TRUE(cmp_t1_hot.has_value());
    if (cmp_t1_hot) {
        STRATUM_EXPECT_TRUE(cmp_t1_hot->ssim < 0.98);
    }

    auto cmp_hot_blend = stratum::test::compare_ppm(ppm_hot, ppm_blend);
    STRATUM_EXPECT_TRUE(cmp_hot_blend.has_value());
    if (cmp_hot_blend) {
        STRATUM_EXPECT_TRUE(cmp_hot_blend->ssim < 0.98);
    }

    std::filesystem::remove_all(dir, ec);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank23_foliage_gpu_indirect_cull_distance_and_wind_sway) {
    TempDirGuard tmp("render_rank23_foliage");
    const auto ppm_t0 = tmp.path / "foliage_t0.ppm";
    const auto ppm_t0_rep = tmp.path / "foliage_t0_rep.ppm";
    const auto ppm_t1 = tmp.path / "foliage_t1.ppm";
    const auto ppm_off = tmp.path / "foliage_off.ppm";
    const auto ppm_base = tmp.path / "foliage_base.ppm";

    {
        assets::AssetRegistry assets;
        auto grass_id = assets.load_mesh("proc://grass_tuft");
        auto pine_id = assets.load_mesh("proc://pine_tree");
        STRATUM_EXPECT_TRUE(grass_id && pine_id);

        // Alpha-mask cutout foliage texture (bottom half opaque, top half checkered cutout)
        assets::TextureData alpha_tex{};
        alpha_tex.width = 16u;
        alpha_tex.height = 16u;
        alpha_tex.srgb = true;
        alpha_tex.rgba8.resize(16u * 16u * 4u, 255u);
        for (uint32_t y = 0u; y < 16u; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                const size_t off = (static_cast<size_t>(y) * 16u + x) * 4u;
                const bool hole = (y > 8u) && (((x + y) & 1u) == 0u);
                alpha_tex.rgba8[off + 0u] = 220u;
                alpha_tex.rgba8[off + 1u] = 255u;
                alpha_tex.rgba8[off + 2u] = 180u;
                alpha_tex.rgba8[off + 3u] = hole ? 20u : 255u;
            }
        }
        const uint64_t alpha_tex_id = assets.register_texture("tex://foliage_cutout", std::move(alpha_tex));

        // Procedural terrain + >1000 deterministic Poisson-disk foliage instances across 2 layers
        auto td = std::make_shared<terrain::TerrainData>();
        terrain::TerrainProceduralParams pp{};
        pp.seed = 2323u;
        pp.octaves = 4u;
        pp.frequency = 0.04f;
        STRATUM_EXPECT_TRUE(td->generate_procedural(65u, 65u, 64.0f, 64.0f, 6.0f, pp).has_value());

        auto fd = std::make_shared<terrain::FoliageData>();
        {
            terrain::FoliageLayerDesc grass{};
            grass.name = "Grass";
            grass.mesh_uri = "proc://grass_tuft";
            grass.mesh_asset_id = *grass_id;
            grass.albedo = {0.22f, 0.58f, 0.16f, 1.0f};
            grass.roughness = 0.72f;
            grass.alpha_cutoff = 0.5f;
            grass.albedo_tex_id = alpha_tex_id;
            grass.min_spacing_m = 1.25f;
            grass.max_slope_deg = 60.0f;
            grass.min_scale = 1.0f;
            grass.max_scale = 1.6f;
            grass.wind_strength = 0.55f;
            grass.wind_frequency = 2.4f;
            grass.cull_distance_m = 45.0f;
            grass.seed = 101u;
            (void)fd->add_layer(grass);

            terrain::FoliageLayerDesc pines{};
            pines.name = "Pines";
            pines.mesh_uri = "proc://pine_tree";
            pines.mesh_asset_id = *pine_id;
            pines.albedo = {0.14f, 0.38f, 0.15f, 1.0f};
            pines.roughness = 0.80f;
            pines.alpha_cutoff = 0.0f;
            pines.min_spacing_m = 4.2f;
            pines.max_slope_deg = 50.0f;
            pines.min_scale = 0.9f;
            pines.max_scale = 1.4f;
            pines.wind_strength = 0.25f;
            pines.wind_frequency = 1.5f;
            pines.cull_distance_m = 45.0f;
            pines.seed = 202u;
            (void)fd->add_layer(pines);
        }
        terrain::regenerate_foliage(*fd, *td, Vec3::zero());
        STRATUM_EXPECT_TRUE(fd->total_instance_count() > 1000u);

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        const Float3 near_cam_pos{0.0f, 6.0f, 14.0f};
        world.add_component(cam, ecs::TransformComponent{
            .position = near_cam_pos,
            .rotation = make_look_at_quat(near_cam_pos, {0.0f, 2.5f, -4.0f})
        });
        world.add_component(cam, ecs::CameraComponent{56.0f, 0.1f, 400.0f, true});

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -0.95f, -0.35f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 3.0f,
            .cast_shadows = true
        });
        const ecs::Entity pt = world.create_entity();
        world.add_component(pt, ecs::TransformComponent{.position = {0.0f, 5.0f, 6.0f}});
        world.add_component(pt, ecs::PointLightComponent{.color = {1.0f, 0.72f, 0.35f}, .intensity = 18.0f, .range = 20.0f});

        const ecs::Entity env = world.create_entity();
        world.add_component(env, ecs::EnvironmentComponent{
            .sky_hdr_uri = "proc://sky_day",
            .ibl_intensity = 1.1f,
            .fog_density = 0.015f,
            .fog_height_falloff = 0.12f,
            .fog_start = 4.0f,
            .fog_color = {0.52f, 0.64f, 0.80f}
        });

        const ecs::Entity land = world.create_entity();
        world.add_component(land, ecs::TransformComponent{.position = {0.0f, 0.0f, 0.0f}});
        ecs::TerrainComponent tc{};
        tc.terrain_data = td;
        world.add_component(land, tc);
        ecs::FoliageComponent fc{};
        fc.foliage_data = fd;
        fc.visible = true;
        fc.cast_shadows = true;
        world.add_component(land, fc);
        ecs::propagate_transforms(world);

        // 1. Advanced Lighting (CSM + Clustered Local Lights + IBL + Fog) + Validation ON
        {
            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 480;
            cfg.height = 270;
            cfg.enable_validation = true;
            cfg.enable_bindless_textures = true;
            cfg.enable_advanced_lighting = true;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            // Frame at t = 0.0s
            renderer.set_shader_time(0.0f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            FrameStats fs{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_t0).has_value());

            const FoliageGpuStats st0 = renderer.foliage_gpu_stats();
            STRATUM_EXPECT_EQ(st0.layer_count, 2u);
            STRATUM_EXPECT_EQ(st0.total_instances, static_cast<uint32_t>(fd->total_instance_count()));
            STRATUM_EXPECT_TRUE(st0.visible_instances > 100u);
            STRATUM_EXPECT_TRUE(st0.visible_instances <= st0.total_instances);
            STRATUM_EXPECT_TRUE(st0.shadow_visible_instances > 0u);

            // Repeat at t = 0.0s -> exact repeat determinism (ssim == 1.0, max_diff == 0)!
            renderer.set_shader_time(0.0f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_t0_rep).has_value());

            // Advance wind clock to t = 1.0s -> visible wind vertex sway delta!
            renderer.set_shader_time(1.0f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_t1).has_value());

            // GPU distance culling verification: move camera far beyond cull_distance_m (45m) -> 0 visible!
            world.get<ecs::TransformComponent>(cam)->position = {0.0f, 18.0f, 160.0f};
            world.get<ecs::TransformComponent>(cam)->rotation = make_look_at_quat({0.0f, 18.0f, 160.0f}, {0.0f, 0.0f, 0.0f});
            world.get<ecs::TransformComponent>(cam)->dirty = true;
            ecs::propagate_transforms(world);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            const FoliageGpuStats st_far = renderer.foliage_gpu_stats();
            STRATUM_EXPECT_EQ(st_far.visible_instances, 0u);
            STRATUM_EXPECT_EQ(st_far.shadow_visible_instances, 0u);

            // Restore camera and toggle foliage off for A/B visual comparison
            world.get<ecs::TransformComponent>(cam)->position = near_cam_pos;
            world.get<ecs::TransformComponent>(cam)->rotation = make_look_at_quat(near_cam_pos, {0.0f, 2.5f, -4.0f});
            world.get<ecs::TransformComponent>(cam)->dirty = true;
            world.get<ecs::FoliageComponent>(land)->visible = false;
            ecs::propagate_transforms(world);
            renderer.set_shader_time(0.0f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_off).has_value());

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 2. Baseline 1-attachment PBR path (enable_advanced_lighting = false) + Validation ON
        {
            world.get<ecs::FoliageComponent>(land)->visible = true;
            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320;
            cfg.height = 180;
            cfg.enable_validation = true;
            cfg.enable_advanced_lighting = false;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
            renderer.set_shader_time(0.5f);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            FrameStats fs{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.foliage_gpu_stats().visible_instances > 50u);
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_base).has_value());
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 3. Regressions #1/#2/#5: double_sided=false backface discard, outward pine lighting
        //    (front-lit luma > back-lit luma), and hostile NaN/Inf GPU sanitization (0 validation errors!)
        {
            const auto ppm_ds_off = tmp.path / "foliage_ds_off.ppm";
            const auto ppm_ds_on = tmp.path / "foliage_ds_on.ppm";
            const auto ppm_front_lit = tmp.path / "foliage_front_lit.ppm";
            const auto ppm_back_lit = tmp.path / "foliage_back_lit.ppm";

            auto mean_ppm_luma = [](const std::filesystem::path& p) -> double {
                std::ifstream ifs(p, std::ios::binary);
                std::string magic;
                uint32_t w = 0u, h = 0u, mv = 0u;
                ifs >> magic >> w >> h >> mv;
                ifs.get();
                std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u);
                ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
                double sum = 0.0;
                for (size_t i = 0u; i + 2u < rgb.size(); i += 3u) {
                    sum += 0.2126 * rgb[i] + 0.7152 * rgb[i + 1u] + 0.0722 * rgb[i + 2u];
                }
                return sum / static_cast<double>(std::max<size_t>(1u, static_cast<size_t>(w) * h));
            };

            assets::AssetRegistry r_assets;
            auto plane_id = r_assets.load_mesh("proc://plane");
            auto pine_id_r = r_assets.load_mesh("proc://pine_tree");
            STRATUM_EXPECT_TRUE(plane_id && pine_id_r);

            ecs::World rw;
            const ecs::Entity rcam = rw.create_entity();
            rw.add_component(rcam, ecs::TransformComponent{
                .position = {0.0f, 2.0f, 5.5f},
                .rotation = make_look_at_quat({0.0f, 2.0f, 5.5f}, {0.0f, 2.0f, 0.0f})
            });
            rw.add_component(rcam, ecs::CameraComponent{52.0f, 0.1f, 100.0f, true});
            const ecs::Entity rsun = rw.create_entity();
            rw.add_component(rsun, ecs::DirectionalLightComponent{
                .direction = {0.0f, -0.25f, -0.97f}, // front-lighting from camera side!
                .color = {1.0f, 1.0f, 1.0f},
                .intensity = 3.5f,
                .cast_shadows = false
            });

            // 3a. Back-facing vertical plane (normal pointing -Z away from camera at +Z)
            const ecs::Entity f_ent = rw.create_entity();
            auto rfd = std::make_shared<terrain::FoliageData>();
            {
                terrain::FoliageLayerDesc l{};
                l.name = "BackfaceQuad";
                l.mesh_asset_id = *plane_id;
                l.albedo = {0.15f, 0.90f, 0.25f, 1.0f};
                l.alpha_cutoff = 0.0f;
                l.wind_strength = 0.0f;
                l.cull_distance_m = 50.0f;
                l.double_sided = false;
                auto& li = rfd->add_layer(l);
                terrain::FoliageInstance inst{};
                inst.position = {0.0f, 2.0f, 0.0f};
                // proc://plane normal is +Y; rotate -90 deg around X -> normal points -Z (away from +Z camera!)
                inst.rotation = Quat::from_axis_angle(Vec3::unit_x(), -kHalfPi);
                inst.scale = 3.5f;
                inst.layer_index = 0u;
                inst.instance_uid = 1u;
                li.instances.push_back(inst);
            }
            ecs::FoliageComponent rfc{};
            rfc.visible = true;
            rfc.cast_shadows = false;
            rfc.foliage_data = rfd;
            rw.add_component(f_ent, std::move(rfc));
            ecs::propagate_transforms(rw);

            Renderer r;
            RendererConfig rcfg{};
            rcfg.headless = true;
            rcfg.width = 256;
            rcfg.height = 144;
            rcfg.enable_validation = true;
            rcfg.enable_advanced_lighting = true;
            STRATUM_EXPECT_TRUE(r.init(rcfg).has_value());

            STRATUM_EXPECT_TRUE(r.render_world(rw, r_assets).has_value());
            STRATUM_EXPECT_TRUE(r.dump_ppm(ppm_ds_off).has_value());

            rfd->layers()[0].desc.double_sided = true;
            rfd->bump_revision();
            STRATUM_EXPECT_TRUE(r.render_world(rw, r_assets).has_value());
            STRATUM_EXPECT_TRUE(r.dump_ppm(ppm_ds_on).has_value());

            auto cmp_ds = stratum::test::compare_ppm(ppm_ds_off, ppm_ds_on);
            STRATUM_EXPECT_TRUE(cmp_ds.has_value());
            if (cmp_ds) {
                STRATUM_EXPECT_TRUE(cmp_ds->ssim < 0.95);
                STRATUM_EXPECT_TRUE(cmp_ds->max_channel_diff > 40u);
            }

            // 3b. Single-sided outward pine lighting: front-lit > back-lit mean luma!
            rfd->layers()[0].desc.mesh_asset_id = *pine_id_r;
            rfd->layers()[0].desc.double_sided = false;
            rfd->layers()[0].instances[0].position = {0.0f, 0.0f, 0.0f};
            rfd->layers()[0].instances[0].rotation = Quat::identity();
            rfd->layers()[0].instances[0].scale = 1.0f;
            rfd->bump_revision();
            STRATUM_EXPECT_TRUE(r.render_world(rw, r_assets).has_value());
            STRATUM_EXPECT_TRUE(r.dump_ppm(ppm_front_lit).has_value());

            rw.get<ecs::DirectionalLightComponent>(rsun)->direction = {0.0f, -0.25f, 0.97f}; // back-lit!
            STRATUM_EXPECT_TRUE(r.render_world(rw, r_assets).has_value());
            STRATUM_EXPECT_TRUE(r.dump_ppm(ppm_back_lit).has_value());
            STRATUM_EXPECT_TRUE(mean_ppm_luma(ppm_front_lit) > mean_ppm_luma(ppm_back_lit) + 1.0);

            // 3c. Hostile NaN/Inf GPU sanitization on layer + instance fields -> 0 validation errors, clean render!
            const float kNan = std::numeric_limits<float>::quiet_NaN();
            const float kInf = std::numeric_limits<float>::infinity();
            rfd->layers()[0].desc.albedo = {kNan, kInf, -kInf, kNan};
            rfd->layers()[0].desc.roughness = kNan;
            rfd->layers()[0].desc.metallic = kInf;
            rfd->layers()[0].desc.wind_strength = kInf;
            rfd->layers()[0].desc.wind_frequency = kNan;
            rfd->layers()[0].desc.cull_distance_m = kInf;
            terrain::FoliageInstance bad_inst{};
            bad_inst.position = {kNan, 0.0f, kInf};
            bad_inst.rotation = Quat{kNan, 0.0f, 0.0f, 0.0f};
            bad_inst.scale = kInf;
            bad_inst.wind_phase = kNan;
            bad_inst.instance_uid = 2u;
            rfd->layers()[0].instances.push_back(bad_inst);
            rfd->bump_revision();
            STRATUM_EXPECT_TRUE(r.render_world(rw, r_assets).has_value());
            FrameStats rfs{};
            STRATUM_EXPECT_TRUE(r.flush_and_readback_stats(rfs).has_value());
            STRATUM_EXPECT_EQ(r.foliage_gpu_stats().total_instances, 1u); // NaN/Inf instance skipped!
            STRATUM_EXPECT_EQ(r.context().validation_error_count(), 0ULL);
            r.shutdown();
        }
    }

    auto cmp_rep = stratum::test::compare_ppm(ppm_t0, ppm_t0_rep);
    STRATUM_EXPECT_TRUE(cmp_rep.has_value());
    if (cmp_rep) {
        STRATUM_EXPECT_NEAR(cmp_rep->ssim, 1.0, 1e-9);
        STRATUM_EXPECT_EQ(cmp_rep->max_channel_diff, 0u);
    }

    auto cmp_wind = stratum::test::compare_ppm(ppm_t0, ppm_t1);
    STRATUM_EXPECT_TRUE(cmp_wind.has_value());
    if (cmp_wind) {
        STRATUM_EXPECT_TRUE(cmp_wind->ssim < 0.999);
        STRATUM_EXPECT_TRUE(cmp_wind->max_channel_diff > 5u);
    }

    auto cmp_ab = stratum::test::compare_ppm(ppm_t0, ppm_off);
    STRATUM_EXPECT_TRUE(cmp_ab.has_value());
    if (cmp_ab) {
        STRATUM_EXPECT_TRUE(cmp_ab->ssim < 0.95);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank26_voxel_card_ddgi_bounce_occlusion_and_moving_blocker) {
    TempDirGuard tmp("rank26_ddgi");
    const auto ppm_off = tmp.path / "ddgi_off.ppm";
    const auto ppm_on = tmp.path / "ddgi_on.ppm";
    const auto ppm_occluded = tmp.path / "ddgi_occluded.ppm";
    const auto ppm_non_emissive_lit = tmp.path / "ddgi_non_emissive_lit.ppm";
    const auto ppm_non_emissive_dark = tmp.path / "ddgi_non_emissive_dark.ppm";
    const auto ppm_csm_lit = tmp.path / "ddgi_csm_lit.ppm";
    const auto ppm_csm_shadowed = tmp.path / "ddgi_csm_shadowed.ppm";

    struct RgbMean {
        double r = 0.0;
        double g = 0.0;
        double b = 0.0;
    };
    auto read_roi_rgb = [](const std::filesystem::path& p,
                           uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) -> RgbMean {
        std::ifstream ifs(p, std::ios::binary);
        std::string magic;
        uint32_t w = 0u, h = 0u, mv = 0u;
        ifs >> magic >> w >> h >> mv;
        ifs.get();
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3u);
        ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        RgbMean m{};
        uint64_t cnt = 0u;
        for (uint32_t y = y0; y < std::min(y1, h); ++y) {
            for (uint32_t x = x0; x < std::min(x1, w); ++x) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                m.r += rgb[idx + 0u];
                m.g += rgb[idx + 1u];
                m.b += rgb[idx + 2u];
                ++cnt;
            }
        }
        if (cnt > 0u) {
            m.r /= static_cast<double>(cnt);
            m.g /= static_cast<double>(cnt);
            m.b /= static_cast<double>(cnt);
        }
        return m;
    };

    {
        assets::AssetRegistry assets;
        auto cube_id = assets.load_mesh("proc://cube");
        auto grass_id = assets.load_mesh("proc://grass_tuft");
        STRATUM_EXPECT_TRUE(cube_id.has_value() && grass_id.has_value());

        ecs::World world;
        // Camera looking straight down -Z into the dual-chamber Cornell rig
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 2.2f, 5.5f},
            .rotation = make_look_at_quat({0.0f, 2.2f, 5.5f}, {0.0f, 2.2f, -3.5f})
        });
        world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 80.0f, true});

        // Rank 11 CSM Directional Sun (shining down onto canopy; shadowed inside both chambers)
        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {0.0f, -1.0f, 0.0f},
            .color = {1.0f, 1.0f, 1.0f},
            .intensity = 2.5f,
            .cast_shadows = true
        });

        // Environment with ibl_intensity = 0 so 100% of indirect illumination comes from DDGI
        const ecs::Entity env = world.create_entity();
        world.add_component(env, ecs::EnvironmentComponent{
            .sky_hdr_uri = "",
            .ibl_intensity = 0.0f,
            .fog_density = 0.0f
        });

        // Short-range clustered red point light hugging the red left wall in Chamber A
        // (illuminates the red wall without directly reaching the back wall sample ROI)
        const ecs::Entity red_pt = world.create_entity();
        world.add_component(red_pt, ecs::TransformComponent{.position = {-3.8f, 2.2f, -1.0f}});
        world.add_component(red_pt, ecs::PointLightComponent{
            .color = {1.0f, 0.15f, 0.10f},
            .intensity = 14.0f,
            .range = 2.2f,
            .cast_shadows = false
        });

        auto add_box = [&](Float3 pos, Float3 scale, Float3 albedo, float emissive = 0.0f) -> ecs::Entity {
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = pos, .scale = scale});
            world.add_component(e, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = {0.5f, 0.5f, 0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {albedo.x, albedo.y, albedo.z, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.85f,
                .emissive = emissive
            });
            return e;
        };

        // Neutral matte back wall spanning both Chamber A (left) and Chamber B (right)
        (void)add_box({0.0f, 2.2f, -3.8f}, {9.6f, 4.4f, 0.4f}, {0.88f, 0.88f, 0.88f});
        // Opaque central divider wall at x = 0 separating Chamber A & Chamber B
        (void)add_box({0.0f, 2.2f, -1.8f}, {0.6f, 4.6f, 4.2f}, {0.82f, 0.82f, 0.82f});
        // Vivid red emissive + point-lit left wall in Chamber A
        const ecs::Entity red_wall = add_box({-4.5f, 2.2f, -1.8f}, {0.6f, 4.4f, 4.0f}, {0.98f, 0.06f, 0.05f}, 5.5f);
        // Unlit neutral right wall in Chamber B
        (void)add_box({4.5f, 2.2f, -1.8f}, {0.6f, 4.4f, 4.0f}, {0.75f, 0.75f, 0.75f});
        // Opaque canopy roof blocking overhead sun from directly illuminating the back wall
        const ecs::Entity canopy = add_box({0.0f, 4.5f, -1.8f}, {10.0f, 0.5f, 4.4f}, {0.80f, 0.80f, 0.80f});
        // Neutral floor
        (void)add_box({0.0f, -0.15f, -1.8f}, {10.0f, 0.3f, 4.4f}, {0.80f, 0.80f, 0.80f});
        // Moving opaque occluder (initially parked outside DDGI volume)
        const ecs::Entity mover = add_box({0.0f, 20.0f, 0.0f}, {0.5f, 4.2f, 3.8f}, {0.04f, 0.04f, 0.04f});

        ecs::propagate_transforms(world);

        DdgiVolumeConfig dcfg{};
        dcfg.volume_min = {-6.0f, -0.5f, -5.0f};
        dcfg.volume_max = {6.0f, 5.5f, 3.0f};
        dcfg.probe_count_x = 12u;
        dcfg.probe_count_y = 6u;
        dcfg.probe_count_z = 8u;
        dcfg.hysteresis = 0.72f;
        dcfg.irradiance_intensity = 1.25f;
        dcfg.sky_intensity = 0.0f;
        dcfg.normal_bias = 0.18f;
        dcfg.view_bias = 0.10f;
        dcfg.visibility_sharpness = 32.0f;
        dcfg.enable_relocation = true;
        dcfg.enable_multi_bounce = true;

        RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 256;
        rcfg.height = 144;
        rcfg.enable_validation = true;
        rcfg.ambient_color = {0.0f, 0.0f, 0.0f};
        rcfg.enable_advanced_lighting = true;
        rcfg.enable_ddgi = false;
        rcfg.ddgi_config = dcfg;

        Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        // 1. Baseline with DDGI OFF: shadowed neutral Chamber A & B back walls are dark
        for (uint32_t f = 0u; f < 2u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_off).has_value());
        const RgbMean off_a = read_roi_rgb(ppm_off, 88u, 60u, 110u, 84u);
        STRATUM_EXPECT_TRUE(off_a.r < 6.0);

        // 2. Enable DDGI at runtime and converge 12 frames
        rcfg.enable_ddgi = true;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        for (uint32_t f = 0u; f < 12u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().active);
        STRATUM_EXPECT_EQ(renderer.ddgi_gpu_stats().probe_count, 12u * 6u * 8u);
        STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().voxelized_triangles > 0u);
        STRATUM_EXPECT_TRUE(fs.ddgi_ms >= 0.0f);

        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_on).has_value());
        const RgbMean on_a = read_roi_rgb(ppm_on, 88u, 60u, 110u, 84u);
        const RgbMean on_b = read_roi_rgb(ppm_on, 146u, 60u, 168u, 84u);

        // Verify strong measurable red indirect bounce on Chamber A neutral wall
        STRATUM_EXPECT_TRUE(on_a.r > off_a.r + 25.0);
        STRATUM_EXPECT_TRUE(on_a.r > on_a.g + 20.0);
        STRATUM_EXPECT_TRUE(on_a.r > on_a.b + 20.0);

        // Verify zero light leak behind opaque central divider into Chamber B
        STRATUM_EXPECT_TRUE(on_b.r < on_a.r * 0.15);
        STRATUM_EXPECT_TRUE(on_b.r < 12.0);

        // 3. Slide moving opaque occluder directly in front of the red emissive wall ->
        //    indirect shadow shifts measurably within 8 frames!
        if (auto* mtf = world.get<ecs::TransformComponent>(mover)) {
            mtf->position = {-3.2f, 2.2f, -1.8f};
            mtf->dirty = true;
        }
        ecs::propagate_transforms(world);

        for (uint32_t f = 0u; f < 8u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_occluded).has_value());
        const RgbMean occ_a = read_roi_rgb(ppm_occluded, 88u, 60u, 110u, 84u);
        STRATUM_EXPECT_TRUE(occ_a.r < on_a.r * 0.55);

        // 3b. Non-emissive (emissive == 0.0f) live clustered local light bounce test:
        //     verifies gi_voxelize.comp::evaluate_surface_radiance() injects live local lights!
        if (auto* mtf = world.get<ecs::TransformComponent>(mover)) {
            mtf->position = {0.0f, 20.0f, 0.0f};
            mtf->dirty = true;
        }
        if (auto* rmat = world.get<ecs::MaterialComponent>(red_wall)) {
            rmat->emissive = 0.0f; // strictly non-emissive red diffuser
        }
        if (auto* pl = world.get<ecs::PointLightComponent>(red_pt)) {
            pl->color = {1.0f, 0.95f, 0.95f};
            pl->intensity = 42.0f;
            pl->range = 2.2f; // reaches red_wall at dist 0.4m, zero direct reach to back wall ROI (dist 3.28m)
        }
        ecs::propagate_transforms(world);
        renderer.reset_ddgi();
        for (uint32_t f = 0u; f < 10u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_non_emissive_lit).has_value());
        const RgbMean ne_lit_a = read_roi_rgb(ppm_non_emissive_lit, 88u, 60u, 110u, 84u);
        const RgbMean ne_lit_b = read_roi_rgb(ppm_non_emissive_lit, 146u, 60u, 168u, 84u);
        STRATUM_EXPECT_TRUE(ne_lit_a.r > off_a.r + 18.0);
        STRATUM_EXPECT_TRUE(ne_lit_a.r > ne_lit_a.g + 12.0);
        STRATUM_EXPECT_TRUE(ne_lit_a.r > ne_lit_a.b + 12.0);
        STRATUM_EXPECT_TRUE(ne_lit_b.r < ne_lit_a.r * 0.15);

        // Extinguish clustered light & sun while emissive == 0 -> indirect bounce collapses to dark
        if (auto* pl = world.get<ecs::PointLightComponent>(red_pt)) {
            pl->intensity = 0.0f;
        }
        if (auto* dl = world.get<ecs::DirectionalLightComponent>(sun)) {
            dl->intensity = 0.0f;
        }
        for (uint32_t f = 0u; f < 10u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_non_emissive_dark).has_value());
        const RgbMean ne_dark_a = read_roi_rgb(ppm_non_emissive_dark, 88u, 60u, 110u, 84u);
        STRATUM_EXPECT_TRUE(ne_dark_a.r < ne_lit_a.r * 0.25);

        // 3c. Non-emissive live CSM sun bounce & CSM shadow occlusion test:
        //     Angle sun toward the +X face of red_wall (back wall normal +Z faces AWAY from sun L=(-0.8,0.6,0)
        //     -> 0 direct sun on back wall!). Compare unshadowed vs canopy-shadowed red wall!
        if (auto* dl = world.get<ecs::DirectionalLightComponent>(sun)) {
            dl->direction = {-0.84f, -0.52f, 0.15f}; // L_sun=(+0.84,+0.52,-0.15): hits red_wall +X, 0 direct on back wall (+Z)
            dl->color = {1.0f, 1.0f, 1.0f};
            dl->intensity = 8.0f;
            dl->cast_shadows = true;
        }
        if (auto* ctf = world.get<ecs::TransformComponent>(canopy)) {
            ctf->position = {0.0f, 20.0f, 0.0f}; // open sky above red_wall -> unshadowed sun bounce!
            ctf->dirty = true;
        }
        ecs::propagate_transforms(world);
        renderer.reset_ddgi();
        for (uint32_t f = 0u; f < 10u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_csm_lit).has_value());
        const RgbMean csm_lit_a = read_roi_rgb(ppm_csm_lit, 88u, 60u, 110u, 84u);
        STRATUM_EXPECT_TRUE(csm_lit_a.r > ne_dark_a.r + 15.0);
        STRATUM_EXPECT_TRUE(csm_lit_a.r > csm_lit_a.g + 10.0);

        // Now move canopy back over red_wall + extend west to cast a live CSM shadow across red_wall!
        if (auto* ctf = world.get<ecs::TransformComponent>(canopy)) {
            ctf->position = {-2.0f, 4.5f, -1.8f};
            ctf->scale = {14.0f, 0.5f, 6.0f};
            ctf->dirty = true;
        }
        ecs::propagate_transforms(world);
        for (uint32_t f = 0u; f < 10u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_csm_shadowed).has_value());
        const RgbMean csm_sh_a = read_roi_rgb(ppm_csm_shadowed, 88u, 60u, 110u, 84u);
        STRATUM_EXPECT_TRUE(csm_sh_a.r < csm_lit_a.r * 0.65);

        // 4. Chain with Terrain + Foliage + runtime DDGI toggle OFF/ON -> 0 validation errors!
        const ecs::Entity t_ent = world.create_entity();
        auto td = std::make_shared<terrain::TerrainData>();
        STRATUM_EXPECT_TRUE(td->generate_procedural(17u, 17u, 16.0f, 16.0f, 2.0f).has_value());
        ecs::TerrainComponent tc{};
        tc.terrain_data = td;
        tc.visible = true;
        tc.cast_shadows = false;
        world.add_component(t_ent, ecs::TransformComponent{.position = {0.0f, -2.5f, -4.0f}});
        world.add_component(t_ent, std::move(tc));

        const ecs::Entity f_ent = world.create_entity();
        auto fd = std::make_shared<terrain::FoliageData>();
        terrain::FoliageLayerDesc fl{};
        fl.name = "DdgiGrass";
        fl.mesh_asset_id = *grass_id;
        fl.albedo = {0.25f, 0.65f, 0.20f, 1.0f};
        fl.cull_distance_m = 40.0f;
        fl.double_sided = true;
        auto& fl_ref = fd->add_layer(fl);
        terrain::FoliageInstance fi{};
        fi.position = {-1.8f, 0.0f, -2.2f};
        fi.scale = 1.0f;
        fi.layer_index = 0u;
        fi.instance_uid = 1u;
        fl_ref.instances.push_back(fi);
        ecs::FoliageComponent fc{};
        fc.visible = true;
        fc.cast_shadows = false;
        fc.foliage_data = fd;
        world.add_component(f_ent, std::move(fc));
        ecs::propagate_transforms(world);

        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        rcfg.enable_ddgi = false;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        rcfg.enable_ddgi = true;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank27_virtualized_geometry_mesh_shader_parity_hiz_and_ddgi) {
    TempDirGuard tmp("stratum_test_rank27_vgeo");
    const std::filesystem::path ppm_mesh_shader = tmp.path / "vgeo_mesh_shader.ppm";
    const std::filesystem::path ppm_indirect = tmp.path / "vgeo_indirect.ppm";
    const std::filesystem::path ppm_no_ddgi = tmp.path / "vgeo_no_ddgi.ppm";
    const std::filesystem::path ppm_with_ddgi = tmp.path / "vgeo_with_ddgi.ppm";
    const std::filesystem::path ppm_occluded = tmp.path / "vgeo_occluded.ppm";
    const std::filesystem::path ppm_disoccluded = tmp.path / "vgeo_disoccluded.ppm";

    auto read_ppm_bytes = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) -> std::vector<uint8_t> {
        std::ifstream ifs(p, std::ios::binary);
        std::string magic;
        uint32_t maxv = 0u;
        ifs >> magic >> out_w >> out_h >> maxv;
        ifs.get();
        std::vector<uint8_t> data(static_cast<size_t>(out_w) * out_h * 3u);
        ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        return data;
    };

    auto compute_psnr_db = [&](const std::filesystem::path& a_path, const std::filesystem::path& b_path) -> double {
        uint32_t wa = 0u, ha = 0u, wb = 0u, hb = 0u;
        const std::vector<uint8_t> a = read_ppm_bytes(a_path, wa, ha);
        const std::vector<uint8_t> b = read_ppm_bytes(b_path, wb, hb);
        if (wa == 0u || wa != wb || ha != hb || a.size() != b.size()) return 0.0;
        double mse = 0.0;
        for (size_t i = 0u; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            mse += d * d;
        }
        mse /= static_cast<double>(a.size());
        if (mse <= 1e-12) return 100.0;
        return 10.0 * std::log10((255.0 * 255.0) / mse);
    };

    auto read_roi_rgb = [&](const std::filesystem::path& p,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) -> std::array<double, 3> {
        uint32_t w = 0u, h = 0u;
        const std::vector<uint8_t> data = read_ppm_bytes(p, w, h);
        if (w == 0u || h == 0u) return {0.0, 0.0, 0.0};
        double sr = 0.0, sg = 0.0, sb = 0.0;
        uint64_t n = 0u;
        for (uint32_t y = y0; y < std::min(y1, h); ++y) {
            for (uint32_t x = x0; x < std::min(x1, w); ++x) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
                sr += data[idx + 0u];
                sg += data[idx + 1u];
                sb += data[idx + 2u];
                ++n;
            }
        }
        if (n == 0u) return {0.0, 0.0, 0.0};
        return {sr / static_cast<double>(n), sg / static_cast<double>(n), sb / static_cast<double>(n)};
    };

    {
        assets::AssetRegistry assets;
        auto cube_id = assets.load_mesh("proc://cube");
        auto mono_id = assets.load_mesh("proc://monolith");
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(mono_id.has_value());

        ecs::World world;

        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 2.2f, 6.2f},
            .rotation = Quat::identity()
        });
        world.add_component(cam, ecs::CameraComponent{
            .fov_y_deg = 55.0f,
            .near_z = 0.1f,
            .far_z = 220.0f,
            .primary = true
        });

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -0.82f, -0.36f},
            .color = {1.0f, 0.97f, 0.92f},
            .intensity = 2.6f,
            .cast_shadows = true
        });

        auto add_box = [&](Float3 pos, Float3 scale, Float3 albedo, float emissive = 0.0f) {
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{.position = pos, .scale = scale});
            world.add_component(e, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(e, ecs::MaterialComponent{
                .base_color = {albedo.x, albedo.y, albedo.z, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.80f,
                .emissive = emissive
            });
            return e;
        };

        // Ground floor + vivid red emissive side wall for Rank 26 DDGI chaining
        (void)add_box({0.0f, -0.25f, -10.0f}, {32.0f, 0.5f, 60.0f}, {0.42f, 0.44f, 0.48f});
        const ecs::Entity red_bounce_wall = add_box({-3.6f, 2.2f, 0.0f}, {0.5f, 4.4f, 4.0f}, {0.98f, 0.06f, 0.05f}, 6.0f);
        // Opaque occluder wall (initially parked out of view above camera)
        const ecs::Entity occluder_wall = add_box({0.0f, 30.0f, 2.8f}, {10.0f, 6.0f, 0.4f}, {0.15f, 0.18f, 0.22f});

        // High-poly 51,520-tri sculpted monolith in foreground
        const ecs::Entity near_mono = world.create_entity();
        world.add_component(near_mono, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 0.0f},
            .scale = {1.0f, 1.0f, 1.0f}
        });
        world.add_component(near_mono, ecs::MeshRendererComponent{
            .mesh_asset_id = *mono_id,
            .bounds_min = {-1.0f, 0.0f, -1.0f},
            .bounds_max = { 1.0f, 4.4f,  1.0f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(near_mono, ecs::MaterialComponent{
            .base_color = {0.86f, 0.86f, 0.86f, 1.0f},
            .metallic = 0.05f,
            .roughness = 0.72f,
            .emissive = 0.0f
        });
        ecs::propagate_transforms(world);

        DdgiVolumeConfig dcfg{};
        dcfg.volume_min = {-6.0f, -0.5f, -5.0f};
        dcfg.volume_max = { 6.0f,  5.5f,  4.0f};
        dcfg.probe_count_x = 10u;
        dcfg.probe_count_y = 6u;
        dcfg.probe_count_z = 8u;
        dcfg.hysteresis = 0.70f;
        dcfg.irradiance_intensity = 1.35f;
        dcfg.sky_intensity = 0.0f;

        RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 320u;
        rcfg.height = 180u;
        rcfg.enable_validation = true;
        rcfg.ambient_color = {0.02f, 0.02f, 0.03f};
        rcfg.enable_advanced_lighting = true;
        rcfg.enable_ddgi = true;
        rcfg.ddgi_config = dcfg;
        rcfg.enable_virtual_geometry = true;
        rcfg.prefer_mesh_shaders = true;
        rcfg.vgeo_error_threshold_px = 1.5f;
        rcfg.vgeo_min_mesh_triangles = 256u;

        // 1. Native VK_EXT_mesh_shader vs Indirect Fallback parity with deterministic lighting (CSM + lights)
        rcfg.enable_ddgi = false;
        Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        for (uint32_t f = 0u; f < 3u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs_ms{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_ms).has_value());
        const VGeoGpuStats ms_stats = renderer.vgeo_gpu_stats();
        STRATUM_EXPECT_TRUE(ms_stats.active);
        STRATUM_EXPECT_TRUE(ms_stats.registered_meshes >= 1u);
        STRATUM_EXPECT_TRUE(ms_stats.drawn_clusters > 0u);
        STRATUM_EXPECT_TRUE(ms_stats.drawn_triangles > 0u);
        STRATUM_EXPECT_TRUE(ms_stats.hiz_mip_count >= 8u);
        STRATUM_EXPECT_TRUE(fs_ms.vgeo_ms >= 0.0f);
        if (renderer.context().has_mesh_shader()) {
            STRATUM_EXPECT_TRUE(ms_stats.using_mesh_shaders);
            STRATUM_EXPECT_TRUE(fs_ms.vgeo_mesh_shader_active);
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_mesh_shader).has_value());
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_ddgi).has_value());
        const uint32_t near_drawn_tris = ms_stats.drawn_triangles;

        // 2. Switch to universal Indirect Fallback (`prefer_mesh_shaders = false`) & verify PSNR >= 40 dB!
        rcfg.prefer_mesh_shaders = false;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        for (uint32_t f = 0u; f < 3u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs_ind{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_ind).has_value());
        STRATUM_EXPECT_TRUE(!renderer.vgeo_gpu_stats().using_mesh_shaders);
        STRATUM_EXPECT_TRUE(renderer.vgeo_gpu_stats().drawn_clusters > 0u);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_indirect).has_value());

        const double parity_psnr = compute_psnr_db(ppm_mesh_shader, ppm_indirect);
        std::printf("  [Rank27] MeshShader vs IndirectFallback PSNR = %.2f dB (ms_tris=%u, ind_tris=%u)\n",
                    parity_psnr, near_drawn_tris, renderer.vgeo_gpu_stats().drawn_triangles);
        STRATUM_EXPECT_TRUE(parity_psnr >= 40.0);

        // 3. Restore native mesh-shader path & chain with Rank 26 DDGI -> verify colored indirect bounce onto VGeo monolith!
        rcfg.prefer_mesh_shaders = true;
        rcfg.enable_ddgi = true;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        for (uint32_t f = 0u; f < 10u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_with_ddgi).has_value());
        const auto mono_on = read_roi_rgb(ppm_with_ddgi, 136u, 58u, 176u, 118u);
        const auto mono_off = read_roi_rgb(ppm_no_ddgi, 136u, 58u, 176u, 118u);
        // Red emissive wall bounces measurable red indirect light onto the neutral sculpted monolith
        STRATUM_EXPECT_TRUE((mono_on[0] - mono_on[2]) > (mono_off[0] - mono_off[2]) + 10.0);

        // Hide red wall cleanly for Hi-Z & LOD tests
        if (auto* rtf = world.get<ecs::TransformComponent>(red_bounce_wall)) {
            rtf->position = {-30.0f, 20.0f, 0.0f};
            rtf->dirty = true;
        }

        // 4. Verify dynamic LOD scaling with distance (move monolith far -> far fewer triangles drawn)
        if (auto* mtf = world.get<ecs::TransformComponent>(near_mono)) {
            mtf->position = {0.0f, 0.0f, -75.0f};
            mtf->dirty = true;
        }
        ecs::propagate_transforms(world);
        for (uint32_t f = 0u; f < 3u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs_far{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_far).has_value());
        const uint32_t far_drawn_tris = renderer.vgeo_gpu_stats().drawn_triangles;
        STRATUM_EXPECT_TRUE(far_drawn_tris > 0u);
        STRATUM_EXPECT_TRUE(near_drawn_tris > far_drawn_tris * 2u);

        // 5. Hi-Z Two-Pass Occlusion: return monolith to foreground & slide opaque wall in front!
        if (auto* mtf = world.get<ecs::TransformComponent>(near_mono)) {
            mtf->position = {0.0f, 0.0f, 0.0f};
            mtf->dirty = true;
        }
        if (auto* otf = world.get<ecs::TransformComponent>(occluder_wall)) {
            otf->position = {0.0f, 2.2f, 2.8f};
            otf->dirty = true;
        }
        ecs::propagate_transforms(world);

        for (uint32_t f = 0u; f < 4u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        }
        FrameStats fs_occ{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_occ).has_value());
        const VGeoGpuStats occ_stats = renderer.vgeo_gpu_stats();
        STRATUM_EXPECT_TRUE(occ_stats.cut_selected_clusters > 0u);
        // Must cull >= 70% of front-facing/cut clusters behind the opaque occluder wall
        const uint32_t post_frustum_cone =
            (occ_stats.cut_selected_clusters > occ_stats.frustum_culled_clusters + occ_stats.cone_culled_clusters)
                ? (occ_stats.cut_selected_clusters - occ_stats.frustum_culled_clusters - occ_stats.cone_culled_clusters)
                : 1u;
        STRATUM_EXPECT_TRUE(occ_stats.hiz_occluded_clusters * 100u >= post_frustum_cone * 70u);
        STRATUM_EXPECT_TRUE(occ_stats.drawn_clusters * 100u <= post_frustum_cone * 30u);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_occluded).has_value());

        // 6. Phase 2 Disocclusion Retry: suddenly remove wall -> monolith recovers on the EXACT SAME frame!
        if (auto* otf = world.get<ecs::TransformComponent>(occluder_wall)) {
            otf->position = {0.0f, 30.0f, 2.8f};
            otf->dirty = true;
        }
        ecs::propagate_transforms(world);

        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        FrameStats fs_dis{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_dis).has_value());
        const VGeoGpuStats dis_stats = renderer.vgeo_gpu_stats();
        STRATUM_EXPECT_TRUE(dis_stats.phase2_visible_clusters > 0u);
        STRATUM_EXPECT_TRUE(dis_stats.drawn_clusters > 0u);
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_disoccluded).has_value());
        // Verify monolith pixels immediately reappeared on that single frame (not dark occluder wall)
        const double dis_vs_occ_psnr = compute_psnr_db(ppm_occluded, ppm_disoccluded);
        STRATUM_EXPECT_TRUE(dis_vs_occ_psnr < 25.0);

        // 7. Regression: toggling DDGI OFF while VGeo stays ON must NOT tear down VGeo DAG pool
        const uint32_t vgeo_meshes_before = renderer.vgeo_gpu_stats().registered_meshes;
        const uint32_t vgeo_clusters_before = renderer.vgeo_gpu_stats().total_dag_clusters;
        STRATUM_EXPECT_TRUE(vgeo_meshes_before >= 1u);
        STRATUM_EXPECT_TRUE(vgeo_clusters_before > 0u);

        rcfg.enable_ddgi = false;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        STRATUM_EXPECT_EQ(renderer.vgeo_gpu_stats().registered_meshes, vgeo_meshes_before);
        STRATUM_EXPECT_EQ(renderer.vgeo_gpu_stats().total_dag_clusters, vgeo_clusters_before);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        // 8. Runtime VGeo toggle OFF/ON + zero Vulkan validation errors
        rcfg.enable_virtual_geometry = false;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        rcfg.enable_virtual_geometry = true;
        STRATUM_EXPECT_TRUE(renderer.set_config(rcfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_dis).has_value());
        STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank28_virtual_texturing_8k_budget_seams_and_streaming) {
    using namespace stratum::render;
    using namespace stratum::assets;
    using namespace stratum::rhi;

    struct TempDir {
        std::filesystem::path path;
        TempDir() {
            path = std::filesystem::temp_directory_path() / "stratum_test_rank28_vt";
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            std::filesystem::create_directories(path, ec);
        }
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } tmp;

    const auto ppm_cold = tmp.path / "vt_cold_frame0.ppm";
    const auto ppm_warm = tmp.path / "vt_warm_seam.ppm";
    const auto ppm_cut_b = tmp.path / "vt_cut_b.ppm";
    const auto ppm_chained = tmp.path / "vt_chained_p3.ppm";

    auto load_ppm_rgb = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) {
        std::ifstream ifs(p, std::ios::binary);
        std::string magic;
        uint32_t mv = 0u;
        ifs >> magic >> out_w >> out_h >> mv;
        ifs.get();
        std::vector<uint8_t> rgb(static_cast<size_t>(out_w) * out_h * 3u);
        ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        return rgb;
    };

    auto roi_mean_luma = [&](const std::filesystem::path& p, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        uint32_t w = 0u, h = 0u;
        const auto rgb = load_ppm_rgb(p, w, h);
        double sum = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t y = y0; y < std::min(y1, h); ++y) {
            for (uint32_t x = x0; x < std::min(x1, w); ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 3u;
                sum += 0.2126 * rgb[off] + 0.7152 * rgb[off + 1u] + 0.0722 * rgb[off + 2u];
                ++cnt;
            }
        }
        return cnt > 0u ? (sum / static_cast<double>(cnt)) : 0.0;
    };

    {
        AssetRegistry assets;
        auto plane_id = assets.load_mesh("proc://plane");
        auto mono_id = assets.load_mesh("proc://monolith");
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(mono_id.has_value());

        const uint64_t vt_seam_id = AssetRegistry::compute_asset_id("vt://precision_8k_seam");
        const uint64_t vt_stone_id = AssetRegistry::compute_asset_id("vt://citadel_stone_8k");
        const uint64_t vt_terrain_id = AssetRegistry::compute_asset_id("vt://terrain_biome_8k");

        // 1. Measure baseline VRAM with VT OFF vs VT ON (8K = 256 MiB virtual inside strict <= 16 MiB budget!)
        uint64_t baseline_used_bytes = 0ULL;
        {
            Renderer base_r;
            RendererConfig bcfg{};
            bcfg.headless = true;
            bcfg.width = 320u;
            bcfg.height = 180u;
            bcfg.enable_validation = true;
            bcfg.enable_bindless_textures = true;
            bcfg.enable_advanced_lighting = true;
            bcfg.enable_virtual_texturing = false;
            STRATUM_EXPECT_TRUE(base_r.init(bcfg).has_value());
            baseline_used_bytes = base_r.vram_stats().tracked_used_bytes;
            base_r.shutdown();
        }

        // 2. 8K Seam Continuity + Cold-to-Warm High-Res Mip Streaming Verification
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            // Overhead close-up centered directly over UV u = 0.5 (exact tile seam between tile 31 & tile 32!)
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 1.35f, 0.001f},
                .rotation = make_look_at_quat({0.0f, 1.35f, 0.001f}, {0.0f, 0.0f, 0.0f})
            });
            world.add_component(cam, ecs::CameraComponent{52.0f, 0.05f, 100.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {0.0f, -1.0f, -0.05f},
                .color = {1.0f, 1.0f, 1.0f},
                .intensity = 2.6f,
                .cast_shadows = false
            });

            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {24.0f, 1.0f, 24.0f},
                .dirty = true
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            ecs::MaterialComponent fmat{};
            fmat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
            fmat.roughness = 0.90f;
            fmat.metallic = 0.0f;
            fmat.virtual_tex_id = vt_seam_id;
            world.add_component(floor_ent, fmat);
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_bindless_textures = true;
            cfg.enable_advanced_lighting = true;
            cfg.enable_virtual_texturing = true;
            cfg.vt_max_physical_vram_bytes = 16ULL * 1024ULL * 1024ULL;
            cfg.vt_max_uploads_per_frame = 12u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            ProceduralVirtualTextureSource seam_src{};
            seam_src.virtual_width = 8192u;
            seam_src.virtual_height = 8192u;
            seam_src.pattern = ProceduralVtPattern::PrecisionSeamGrid;
            seam_src.wrap_mode = VirtualTextureWrapMode::Repeat;
            auto slot_res = renderer.register_procedural_virtual_texture(vt_seam_id, seam_src, 1.0f);
            STRATUM_EXPECT_TRUE(slot_res.has_value());

            const VtGpuStats st_init = renderer.vt_gpu_stats();
            STRATUM_EXPECT_EQ(st_init.virtual_footprint_bytes, 256ULL * 1024ULL * 1024ULL);
            STRATUM_EXPECT_TRUE(st_init.physical_atlas_bytes <= 16ULL * 1024ULL * 1024ULL);
            STRATUM_EXPECT_TRUE(st_init.total_vt_vram_bytes <= 16ULL * 1024ULL * 1024ULL);
            if (renderer.context().has_sparse_residency_image2d()) {
                STRATUM_EXPECT_TRUE(st_init.sparse_hardware_verified);
                STRATUM_EXPECT_TRUE(st_init.sparse_granularity_x > 0u);
                STRATUM_EXPECT_TRUE(st_init.sparse_granularity_y > 0u);
            }
            const uint64_t vt_used_bytes = renderer.vram_stats().tracked_used_bytes;
            const uint64_t vt_delta_bytes =
                (vt_used_bytes > baseline_used_bytes) ? (vt_used_bytes - baseline_used_bytes) : 0ULL;
            STRATUM_EXPECT_TRUE(vt_delta_bytes <= 16ULL * 1024ULL * 1024ULL);

            // Frame 0 (cold): coarsest mip 6 fallback MUST render cleanly (non-black!)
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_cold).has_value());
            STRATUM_EXPECT_TRUE(roi_mean_luma(ppm_cold, 40u, 30u, 280u, 150u) > 35.0);

            // Warm up 14 frames so 1/16 rotating feedback streams high-res mip 0/1 tiles across the seam!
            for (uint32_t f = 0u; f < 14u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_warm{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_warm).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_warm).has_value());

            const VtGpuStats st_warm = renderer.vt_gpu_stats();
            // Calling flush_and_readback_stats() repeatedly MUST NOT double-count total_feedback_tiles!
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_warm).has_value());
            STRATUM_EXPECT_EQ(renderer.vt_gpu_stats().total_feedback_tiles, st_warm.total_feedback_tiles);
            std::printf("  [Rank28] 8K VT (256 MiB virtual): atlas=%.2f MiB, total_vt=%.2f MiB, vram_delta=%.2f MiB, "
                        "resident=%u/%u, streamed=%llu, finest_mip=%u, sparse_hw=%s (%ux%u)\n",
                        static_cast<double>(st_warm.physical_atlas_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(st_warm.total_vt_vram_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(vt_delta_bytes) / (1024.0 * 1024.0),
                        st_warm.resident_tiles, st_warm.max_physical_tiles,
                        static_cast<unsigned long long>(st_warm.total_streamed_tiles),
                        st_warm.finest_resident_mip,
                        st_warm.sparse_hardware_verified ? "verified" : "fallback",
                        st_warm.sparse_granularity_x, st_warm.sparse_granularity_y);
            STRATUM_EXPECT_TRUE(st_warm.total_feedback_tiles > 0u);
            STRATUM_EXPECT_TRUE(st_warm.total_streamed_tiles >= 5u);
            STRATUM_EXPECT_TRUE(st_warm.finest_resident_mip <= 2u);
            STRATUM_EXPECT_TRUE(st_warm.resident_tiles <= st_warm.max_physical_tiles);

            // Verify zero seam discontinuity right across the vertical tile boundary x = W/2 (u = 0.5)!
            uint32_t w = 0u, h = 0u;
            const auto rgb = load_ppm_rgb(ppm_warm, w, h);
            double seam_diff_sum = 0.0;
            double interior_diff_sum = 0.0;
            uint32_t rows = 0u;
            const uint32_t cx = w / 2u;
            for (uint32_t y = 40u; y < h - 40u; ++y) {
                auto col_diff = [&](uint32_t x_a, uint32_t x_b) {
                    const size_t oa = (static_cast<size_t>(y) * w + x_a) * 3u;
                    const size_t ob = (static_cast<size_t>(y) * w + x_b) * 3u;
                    return (std::abs(static_cast<int>(rgb[oa]) - static_cast<int>(rgb[ob])) +
                            std::abs(static_cast<int>(rgb[oa + 1u]) - static_cast<int>(rgb[ob + 1u])) +
                            std::abs(static_cast<int>(rgb[oa + 2u]) - static_cast<int>(rgb[ob + 2u]))) / 3.0;
                };
                seam_diff_sum += col_diff(cx - 1u, cx);
                interior_diff_sum += 0.5 * (col_diff(cx - 5u, cx - 4u) + col_diff(cx + 4u, cx + 5u));
                ++rows;
            }
            const double mean_seam_diff = seam_diff_sum / static_cast<double>(std::max(1u, rows));
            const double mean_int_diff = interior_diff_sum / static_cast<double>(std::max(1u, rows));
            std::printf("  [Rank28] Tile Seam Continuity at u=0.5: seam_diff=%.2f, interior_diff=%.2f\n",
                        mean_seam_diff, mean_int_diff);
            STRATUM_EXPECT_TRUE(mean_seam_diff <= mean_int_diff * 2.5 + 4.0);

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 3. Tight Budget (2 MiB) Camera-Cut Streaming & LRU Eviction Test
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {-6.0f, 1.2f, -6.0f},
                .rotation = make_look_at_quat({-6.0f, 1.2f, -6.0f}, {-6.0f, 0.0f, -6.01f})
            });
            world.add_component(cam, ecs::CameraComponent{58.0f, 0.05f, 100.0f, true});
            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.2f, -1.0f, -0.2f},
                .color = {1.0f, 0.98f, 0.94f},
                .intensity = 2.8f,
                .cast_shadows = false
            });
            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {28.0f, 1.0f, 28.0f},
                .dirty = true
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            ecs::MaterialComponent fmat{};
            fmat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
            fmat.roughness = 0.72f;
            fmat.virtual_tex_id = vt_stone_id;
            world.add_component(floor_ent, fmat);
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_bindless_textures = true;
            cfg.enable_advanced_lighting = true;
            cfg.enable_virtual_texturing = true;
            cfg.vt_max_physical_vram_bytes = 2ULL * 1024ULL * 1024ULL; // tight 2 MiB budget forces LRU eviction!
            cfg.vt_max_uploads_per_frame = 6u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            assets::ProceduralVirtualTextureSource stone_src{};
            stone_src.virtual_width = 8192u;
            stone_src.virtual_height = 8192u;
            stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_stone_id, stone_src, 1.0f).has_value());

            // View A: stream tiles in region (-6, -6)
            for (uint32_t f = 0u; f < 10u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }

            // Camera Cut to View B (+6, +6) and pan across surface to force full cache turnover & LRU eviction!
            for (uint32_t f = 0u; f < 18u; ++f) {
                const float ox = 4.0f + static_cast<float>(f) * 0.45f;
                const float oz = 4.0f + static_cast<float>(f % 5u) * 0.65f;
                if (auto* ctf = world.get<ecs::TransformComponent>(cam)) {
                    ctf->position = {ox, 1.15f, oz};
                    ctf->rotation = make_look_at_quat({ox, 1.15f, oz}, {ox, 0.0f, oz - 0.01f});
                    ctf->dirty = true;
                }
                ecs::propagate_transforms(world);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_cut{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_cut).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_cut_b).has_value());

            const VtGpuStats st_cut = renderer.vt_gpu_stats();
            std::printf("  [Rank28] Tight-Budget Camera Cut: resident=%u/%u, streamed=%llu, evicted=%llu, luma=%.1f\n",
                        st_cut.resident_tiles, st_cut.max_physical_tiles,
                        static_cast<unsigned long long>(st_cut.total_streamed_tiles),
                        static_cast<unsigned long long>(st_cut.total_evicted_tiles),
                        roi_mean_luma(ppm_cut_b, 40u, 30u, 280u, 150u));
            STRATUM_EXPECT_TRUE(st_cut.resident_tiles <= st_cut.max_physical_tiles);
            STRATUM_EXPECT_TRUE(st_cut.total_evicted_tiles > 0u);
            STRATUM_EXPECT_TRUE(st_cut.total_streamed_tiles > st_cut.max_physical_tiles);
            STRATUM_EXPECT_TRUE(roi_mean_luma(ppm_cut_b, 40u, 30u, 280u, 150u) > 25.0);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 4. Full Chained P3 Scene: Rank 28 VT (8K Floor + 8K Terrain + 8K VGeo Monolith)
        //    + Rank 27 VGeo + Rank 26 DDGI + Rank 17 Terrain + Rank 11 CSM/Lights + Runtime Toggle!
        {
            auto td = std::make_shared<terrain::TerrainData>();
            terrain::TerrainProceduralParams tparams{};
            tparams.flat_center_radius = 6.0f;
            tparams.flat_center_blend = 4.0f;
            tparams.flat_center_height = -0.15f;
            STRATUM_EXPECT_TRUE(td->generate_procedural(33u, 33u, 48.0f, 48.0f, 5.0f, tparams).has_value());

            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 3.4f, 8.2f},
                .rotation = make_look_at_quat({0.0f, 3.4f, 8.2f}, {0.0f, 1.2f, -2.0f})
            });
            world.add_component(cam, ecs::CameraComponent{54.0f, 0.1f, 200.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.45f, -0.95f, -0.35f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 3.0f,
                .cast_shadows = true
            });

            const ecs::Entity land = world.create_entity();
            world.add_component(land, ecs::TransformComponent{.position = {0.0f, 0.0f, -4.0f}});
            ecs::TerrainComponent tc{};
            tc.terrain_data = td;
            world.add_component(land, tc);

            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {12.0f, 1.0f, 12.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            ecs::MaterialComponent fmat{};
            fmat.base_color = {0.95f, 0.95f, 0.95f, 1.0f};
            fmat.roughness = 0.65f;
            fmat.virtual_tex_id = vt_stone_id;
            world.add_component(floor_ent, fmat);

            const ecs::Entity mono = world.create_entity();
            world.add_component(mono, ecs::TransformComponent{
                .position = {0.0f, 0.0f, -1.5f},
                .scale = {0.85f, 0.85f, 0.85f}
            });
            world.add_component(mono, ecs::MeshRendererComponent{
                .mesh_asset_id = *mono_id,
                .bounds_min = {-1.0f, 0.0f, -1.0f},
                .bounds_max = { 1.0f, 4.4f,  1.0f},
                .visible = true,
                .cast_shadows = true
            });
            ecs::MaterialComponent mmat{};
            mmat.base_color = {0.92f, 0.92f, 0.94f, 1.0f};
            mmat.roughness = 0.50f;
            mmat.virtual_tex_id = vt_stone_id;
            world.add_component(mono, mmat);
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg = RendererConfig::p3_defaults();
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_taa = false;
            cfg.enable_ssao = false;
            cfg.enable_ssr = false;
            cfg.enable_bloom = false;
            cfg.ddgi_config.probe_count_x = 6u;
            cfg.ddgi_config.probe_count_y = 4u;
            cfg.ddgi_config.probe_count_z = 6u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            assets::ProceduralVirtualTextureSource stone_src{};
            stone_src.virtual_width = 8192u;
            stone_src.virtual_height = 8192u;
            stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_stone_id, stone_src, 1.0f).has_value());

            ProceduralVirtualTextureSource terrain_src{};
            terrain_src.virtual_width = 8192u;
            terrain_src.virtual_height = 8192u;
            terrain_src.pattern = ProceduralVtPattern::TerrainBiomeDetail;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_terrain_id, terrain_src, 2.0f).has_value());
            renderer.set_terrain_virtual_texture(vt_terrain_id, 2.0f, 0.75f);

            for (uint32_t f = 0u; f < 8u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_chain{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_chained).has_value());

            const VtGpuStats st_chain = renderer.vt_gpu_stats();
            STRATUM_EXPECT_EQ(st_chain.registered_textures, 2u);
            STRATUM_EXPECT_TRUE(st_chain.total_vt_vram_bytes <= 16ULL * 1024ULL * 1024ULL);
            STRATUM_EXPECT_TRUE(st_chain.total_streamed_tiles >= 4u);
            STRATUM_EXPECT_TRUE(renderer.vgeo_gpu_stats().drawn_clusters > 0u);
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            STRATUM_EXPECT_TRUE(renderer.terrain_gpu_stats().active_chunks > 0u);

            // Runtime toggle VT OFF -> ON must NOT disrupt VGeo or DDGI!
            const uint32_t vgeo_meshes_before = renderer.vgeo_gpu_stats().registered_meshes;
            const uint32_t ddgi_probes_before = renderer.ddgi_gpu_stats().probe_count;
            cfg.enable_virtual_texturing = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.vgeo_gpu_stats().registered_meshes, vgeo_meshes_before);
            STRATUM_EXPECT_EQ(renderer.ddgi_gpu_stats().probe_count, ddgi_probes_before);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            cfg.enable_virtual_texturing = true;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_stone_id, stone_src, 1.0f).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());

            // 5. Dynamic set_config() VT budget & upload-cap reconfiguration (16 MiB -> 4 MiB -> 16 MiB)
            //    + 5 simultaneous 16384x16384 VTs verifying per-slot page-table staging finishes with ZERO livelock!
            const uint32_t tiles_at_16m = renderer.vt_gpu_stats().max_physical_tiles;
            cfg.vt_max_physical_vram_bytes = 4ULL * 1024ULL * 1024ULL;
            cfg.vt_max_uploads_per_frame = 4u;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.vt_gpu_stats().max_physical_tiles < tiles_at_16m);
            STRATUM_EXPECT_EQ(renderer.vt_gpu_stats().registered_textures, 1u);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            cfg.vt_max_physical_vram_bytes = 16ULL * 1024ULL * 1024ULL;
            cfg.vt_max_uploads_per_frame = 14u;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.vt_gpu_stats().max_physical_tiles > 100u);
            STRATUM_EXPECT_EQ(renderer.vt_gpu_stats().registered_textures, 1u);

            // Register 5 simultaneous 16384x16384 VTs (5 * 87.38 KiB = 437 KiB > 256 KiB per-frame PT staging)
            for (uint64_t k = 0u; k < 5u; ++k) {
                ProceduralVirtualTextureSource vt16k{};
                vt16k.virtual_width = 16384u;
                vt16k.virtual_height = 16384u;
                vt16k.pattern = ProceduralVtPattern::PrecisionSeamGrid;
                vt16k.seed = static_cast<uint32_t>(100u + k);
                STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(
                    0x2800A000ULL + k, vt16k, 1.0f).has_value());
            }
            STRATUM_EXPECT_EQ(renderer.vt_gpu_stats().registered_textures, 6u);
            for (uint32_t f = 0u; f < 6u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            STRATUM_EXPECT_EQ(renderer.vt_gpu_stats().dirty_page_tables, 0u);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank29_hardware_ray_tracing_shadows_reflections_refit_and_ddgi) {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "stratum_test_rank29_rt";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    struct CleanupGuard {
        std::filesystem::path dir;
        ~CleanupGuard() {
            std::error_code cec;
            std::filesystem::remove_all(dir, cec);
        }
    } cleanup{tmp_dir};

    auto load_ppm_rgb = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) {
        std::vector<uint8_t> rgb;
        std::ifstream f(p, std::ios::binary);
        std::string magic;
        uint32_t maxv = 0u;
        f >> magic >> out_w >> out_h >> maxv;
        f.get();
        rgb.resize(static_cast<size_t>(out_w) * out_h * 3u);
        f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        return rgb;
    };
    auto roi_mean_rgb = [&](const std::filesystem::path& p, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        uint32_t w = 0u, h = 0u;
        const auto rgb = load_ppm_rgb(p, w, h);
        double sr = 0.0, sg = 0.0, sb = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t y = y0; y < std::min(y1, h); ++y) {
            for (uint32_t x = x0; x < std::min(x1, w); ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 3u;
                sr += rgb[off + 0u];
                sg += rgb[off + 1u];
                sb += rgb[off + 2u];
                ++cnt;
            }
        }
        const double inv = cnt > 0u ? (1.0 / static_cast<double>(cnt)) : 0.0;
        return std::array<double, 3>{sr * inv, sg * inv, sb * inv};
    };
    auto roi_mean_luma = [&](const std::filesystem::path& p, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        const auto c = roi_mean_rgb(p, x0, y0, x1, y1);
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    };

    {
        assets::AssetRegistry assets;
        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto mono_id = assets.load_mesh("proc://monolith");
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(mono_id.has_value());

        // --------------------------------------------------------------------
        // 1. Off-screen Hardware RT Reflection (vkCmdTraceRaysKHR + SBT) vs SSR
        //    A vivid magenta arch sits strictly BEHIND the camera (+Z > cam_z).
        //    A vertical mirror monolith facing +Z reflects it in RT mode, while
        //    SSR (--no-rt) has zero screen-space pixels behind the camera!
        // --------------------------------------------------------------------
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 2.0f, 5.0f},
                .rotation = make_look_at_quat({0.0f, 2.0f, 5.0f}, {0.0f, 2.0f, -2.0f})
            });
            world.add_component(cam, ecs::CameraComponent{54.0f, 0.1f, 200.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.35f, -0.95f, -0.35f},
                .color = {1.0f, 0.96f, 0.92f},
                .intensity = 2.4f,
                .cast_shadows = true
            });

            // Floor
            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_ent, ecs::MaterialComponent{
                .base_color = {0.22f, 0.24f, 0.28f, 1.0f},
                .metallic = 0.15f,
                .roughness = 0.06f
            });

            // Vertical Mirror Wall directly in front of camera facing +Z
            const ecs::Entity mirror_ent = world.create_entity();
            world.add_component(mirror_ent, ecs::TransformComponent{
                .position = {0.0f, 2.0f, -2.0f},
                .scale = {6.0f, 3.8f, 0.25f}
            });
            world.add_component(mirror_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(mirror_ent, ecs::MaterialComponent{
                .base_color = {0.14f, 0.14f, 0.16f, 1.0f},
                .metallic = 0.95f,
                .roughness = 0.03f
            });

            // Bright Emissive Magenta Portal Arch STRICTLY BEHIND THE CAMERA (z = +11.5 > cam_z = 5.0)!
            const ecs::Entity arch_ent = world.create_entity();
            world.add_component(arch_ent, ecs::TransformComponent{
                .position = {0.0f, 2.4f, 11.5f},
                .scale = {9.0f, 5.2f, 0.5f}
            });
            world.add_component(arch_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(arch_ent, ecs::MaterialComponent{
                .base_color = {1.0f, 0.04f, 0.72f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.4f,
                .emissive = 2.4f
            });
            ecs::propagate_transforms(world);

            const std::filesystem::path ppm_rt_on = tmp_dir / "refl_rt_on.ppm";
            const std::filesystem::path ppm_rt_off = tmp_dir / "refl_rt_off.ppm";

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_advanced_lighting = true;
            cfg.enable_ssr = true;
            cfg.enable_taa = false;
            cfg.enable_ssao = false;
            cfg.enable_bloom = false;
            cfg.enable_ray_tracing = true;
            cfg.rt_shadows = true;
            cfg.rt_reflections = true;
            cfg.rt_gi = false;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
            // Before any frame executes RT passes, rt_gpu_stats().active must be false
            STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().active);

            const VkContext& ctx = renderer.context();
            const bool require_hw_rt = env_flag_enabled("STRATUM_REQUIRE_HW_RT");
            const bool has_hw_rt = ctx.has_acceleration_structure() &&
                                   ctx.has_ray_query() &&
                                   ctx.has_ray_tracing_pipeline();
            if (require_hw_rt) {
                STRATUM_EXPECT_TRUE(ctx.has_acceleration_structure());
                STRATUM_EXPECT_TRUE(ctx.has_ray_query());
                STRATUM_EXPECT_TRUE(ctx.has_ray_tracing_pipeline());
            }
            if (has_hw_rt) {
                STRATUM_EXPECT_TRUE(ctx.acceleration_structure_properties().minAccelerationStructureScratchOffsetAlignment > 0u);
                STRATUM_EXPECT_TRUE(ctx.ray_tracing_pipeline_properties().shaderGroupHandleSize > 0u);
                STRATUM_EXPECT_TRUE(ctx.ray_tracing_pipeline_properties().shaderGroupBaseAlignment > 0u);
            }

            for (uint32_t f = 0u; f < 3u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_on{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_on).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_rt_on).has_value());

            const RtGpuStats st_on = renderer.rt_gpu_stats();
            if (has_hw_rt) {
                STRATUM_EXPECT_TRUE(st_on.active);
                STRATUM_EXPECT_TRUE(st_on.rt_shadows_active);
                STRATUM_EXPECT_TRUE(st_on.rt_reflections_active);
                STRATUM_EXPECT_TRUE(st_on.blas_count >= 2u);
                STRATUM_EXPECT_TRUE(st_on.tlas_instances >= 3u);
                STRATUM_EXPECT_TRUE(st_on.sbt_bytes > 0ULL);
                STRATUM_EXPECT_TRUE(fs_on.rt_active);
                STRATUM_EXPECT_TRUE(fs_on.rt_blas_count >= 2u);
                STRATUM_EXPECT_TRUE(fs_on.rt_tlas_instances >= 3u);
                STRATUM_EXPECT_TRUE(fs_on.rt_ms >= 0.0f);
            } else {
                STRATUM_EXPECT_FALSE(st_on.active);
                STRATUM_EXPECT_FALSE(st_on.rt_shadows_active);
                STRATUM_EXPECT_FALSE(st_on.rt_reflections_active);
                STRATUM_EXPECT_FALSE(fs_on.rt_active);
            }

            // Toggle RT OFF -> SSR fallback on exact same world!
            cfg.enable_ray_tracing = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_off{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_off).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_rt_off).has_value());
            STRATUM_EXPECT_FALSE(fs_off.rt_active);

            const auto rgb_on = roi_mean_rgb(ppm_rt_on, 110u, 55u, 210u, 115u);
            const auto rgb_off = roi_mean_rgb(ppm_rt_off, 110u, 55u, 210u, 115u);
            const double magenta_on = rgb_on[0] - rgb_on[1];
            const double magenta_off = rgb_off[0] - rgb_off[1];
            std::printf("  [Rank29] Off-screen Reflection (Behind-Camera Arch, hw_rt=%s): "
                        "RT=(%.1f,%.1f,%.1f) vs SSR=(%.1f,%.1f,%.1f), sbt=%lluB, blas=%u, tlas=%u, rt_ms=%.3f\n",
                        has_hw_rt ? "yes" : "fallback",
                        rgb_on[0], rgb_on[1], rgb_on[2],
                        rgb_off[0], rgb_off[1], rgb_off[2],
                        static_cast<unsigned long long>(st_on.sbt_bytes),
                        st_on.blas_count, st_on.tlas_instances, static_cast<double>(fs_on.rt_ms));
            if (has_hw_rt) {
                STRATUM_EXPECT_TRUE(rgb_on[0] > 110.0);
                STRATUM_EXPECT_TRUE(rgb_on[2] > 90.0);
                STRATUM_EXPECT_TRUE(magenta_on > 55.0);
                STRATUM_EXPECT_TRUE(magenta_on > magenta_off + 50.0);
            } else {
                STRATUM_EXPECT_TRUE(roi_mean_luma(ppm_rt_on, 0u, 0u, 320u, 180u) > 5.0);
            }
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // --------------------------------------------------------------------
        // 2. RT Soft Shadow Penumbra (Hard vs Soft Gradient) &
        //    Dynamic BLAS UPDATE_KHR Refit (Moving Vertex Positions In-Place)
        // --------------------------------------------------------------------
        {
            auto make_blocker_mesh = [](float x_shift) {
                assets::MeshData md{};
                const Float3 n{0.0f, 1.0f, 0.0f};
                const Float3 t{1.0f, 0.0f, 0.0f};
                const float x0 = -1.1f + x_shift;
                const float x1 =  0.5f + x_shift;
                const float y = 2.6f;
                const float z0 = -2.2f;
                const float z1 =  2.2f;
                md.vertices = {
                    assets::pack_vertex({x0, y, z0}, n, t, {0.0f, 0.0f}),
                    assets::pack_vertex({x0, y, z1}, n, t, {0.0f, 1.0f}),
                    assets::pack_vertex({x1, y, z1}, n, t, {1.0f, 1.0f}),
                    assets::pack_vertex({x1, y, z0}, n, t, {1.0f, 0.0f}),
                    // Thin bottom face so blocker is double-sided under backface culling too
                    assets::pack_vertex({x0, y - 0.08f, z0}, {0.0f, -1.0f, 0.0f}, t, {0.0f, 0.0f}),
                    assets::pack_vertex({x1, y - 0.08f, z0}, {0.0f, -1.0f, 0.0f}, t, {1.0f, 0.0f}),
                    assets::pack_vertex({x1, y - 0.08f, z1}, {0.0f, -1.0f, 0.0f}, t, {1.0f, 1.0f}),
                    assets::pack_vertex({x0, y - 0.08f, z1}, {0.0f, -1.0f, 0.0f}, t, {0.0f, 1.0f}),
                };
                md.indices = {0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u, 4u, 6u, 7u};
                assets::compute_mesh_bounds(md);
                return md;
            };

            const uint64_t dyn_mesh_id = assets.register_mesh("proc://rt_dyn_blocker", make_blocker_mesh(0.0f));

            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 5.0f, 6.2f},
                .rotation = make_look_at_quat({0.0f, 5.0f, 6.2f}, {0.0f, 0.0f, 0.0f})
            });
            world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 150.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {0.0f, -1.0f, -0.02f},
                .color = {1.0f, 0.98f, 0.95f},
                .intensity = 3.2f,
                .cast_shadows = true
            });

            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {18.0f, 1.0f, 18.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_ent, ecs::MaterialComponent{
                .base_color = {0.88f, 0.88f, 0.88f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.85f
            });

            const ecs::Entity blocker_ent = world.create_entity();
            world.add_component(blocker_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f}
            });
            world.add_component(blocker_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = dyn_mesh_id,
                .bounds_min = {-4.0f, 0.0f, -4.0f},
                .bounds_max = { 4.0f, 4.0f,  4.0f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(blocker_ent, ecs::MaterialComponent{
                .base_color = {0.4f, 0.4f, 0.45f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.8f
            });
            ecs::propagate_transforms(world);

            const std::filesystem::path ppm_hard = tmp_dir / "shadow_hard.ppm";
            const std::filesystem::path ppm_soft = tmp_dir / "shadow_soft.ppm";
            const std::filesystem::path ppm_refit = tmp_dir / "shadow_refit.ppm";

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_advanced_lighting = true;
            cfg.enable_taa = false;
            cfg.enable_ssao = false;
            cfg.enable_ssr = false;
            cfg.enable_bloom = false;
            cfg.enable_ray_tracing = true;
            cfg.rt_shadows = true;
            cfg.rt_reflections = false;
            cfg.rt_gi = false;
            cfg.rt_config.shadow_samples = 8u;
            cfg.rt_config.sun_angular_radius_rad = 0.0f; // Hard baseline first
            cfg.rt_config.denoise_iterations = 0u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            const bool require_hw_rt = env_flag_enabled("STRATUM_REQUIRE_HW_RT");
            const bool has_rt_shadows = renderer.context().has_acceleration_structure() &&
                                        renderer.context().has_ray_query();
            if (require_hw_rt) {
                STRATUM_EXPECT_TRUE(has_rt_shadows);
            }

            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            FrameStats fs_sh{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_sh).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hard).has_value());

            // Now enable wide soft penumbra + À-Trous denoise!
            cfg.rt_config.sun_angular_radius_rad = 0.11f;
            cfg.rt_config.shadow_samples = 12u;
            cfg.rt_config.denoise_iterations = 3u;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_sh).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_soft).has_value());

            // Measure horizontal shadow profile across the floor (y = 110..135)
            auto count_penumbra_pixels = [&](const std::filesystem::path& p, double& out_umbra, double& out_lit) {
                uint32_t w = 0u, h = 0u;
                const auto rgb = load_ppm_rgb(p, w, h);
                out_umbra = roi_mean_luma(p, 130u, 112u, 160u, 132u);
                out_lit = roi_mean_luma(p, 245u, 112u, 290u, 132u);
                const double lo = out_umbra + 0.15 * (out_lit - out_umbra);
                const double hi = out_lit - 0.15 * (out_lit - out_umbra);
                uint32_t mid = 0u;
                for (uint32_t y = 112u; y < 132u; ++y) {
                    for (uint32_t x = 140u; x < 245u; ++x) {
                        const size_t off = (static_cast<size_t>(y) * w + x) * 3u;
                        const double l = 0.2126 * rgb[off] + 0.7152 * rgb[off + 1u] + 0.0722 * rgb[off + 2u];
                        if (l > lo && l < hi) ++mid;
                    }
                }
                return mid;
            };

            double hard_umbra = 0.0, hard_lit = 0.0;
            double soft_umbra = 0.0, soft_lit = 0.0;
            const uint32_t hard_mid = count_penumbra_pixels(ppm_hard, hard_umbra, hard_lit);
            const uint32_t soft_mid = count_penumbra_pixels(ppm_soft, soft_umbra, soft_lit);
            std::printf("  [Rank29] RT Soft Shadows (hw_rt=%s): hard(umbra=%.1f, lit=%.1f, mid_px=%u) vs "
                        "soft(umbra=%.1f, lit=%.1f, mid_px=%u)\n",
                        has_rt_shadows ? "yes" : "fallback",
                        hard_umbra, hard_lit, hard_mid, soft_umbra, soft_lit, soft_mid);
            STRATUM_EXPECT_TRUE(hard_lit > hard_umbra + 55.0);
            STRATUM_EXPECT_TRUE(soft_lit > soft_umbra + 55.0);
            if (has_rt_shadows) {
                STRATUM_EXPECT_TRUE(soft_mid > hard_mid + 30u);
            }

            // Dynamic BLAS UPDATE_KHR Refit:
            // Step 1 transitions blocker to ALLOW_UPDATE dynamic BLAS;
            // Step 2 shifts vertices by +2.4 in X and executes in-place GPU UPDATE_KHR refit!
            const assets::MeshData shifted_a = make_blocker_mesh(0.2f);
            STRATUM_EXPECT_TRUE(renderer.update_dynamic_mesh_vertices(dyn_mesh_id, shifted_a.vertices).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            const double left_before = roi_mean_luma(ppm_soft, 125u, 112u, 155u, 132u);
            const double right_before = roi_mean_luma(ppm_soft, 210u, 112u, 240u, 132u);

            const assets::MeshData shifted_b = make_blocker_mesh(2.3f);
            STRATUM_EXPECT_TRUE(renderer.update_dynamic_mesh_vertices(dyn_mesh_id, shifted_b.vertices).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_sh).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_refit).has_value());

            const RtGpuStats st_refit = renderer.rt_gpu_stats();
            const double left_after = roi_mean_luma(ppm_refit, 125u, 112u, 155u, 132u);
            const double right_after = roi_mean_luma(ppm_refit, 210u, 112u, 240u, 132u);
            std::printf("  [Rank29] Dynamic BLAS UPDATE_KHR Refit: refits=%u, dyn_blases=%u, "
                        "left(%.1f->%.1f), right(%.1f->%.1f)\n",
                        st_refit.blas_refits_last_frame, st_refit.dynamic_blas_count,
                        left_before, left_after, right_before, right_after);
            if (has_rt_shadows) {
                STRATUM_EXPECT_TRUE(st_refit.dynamic_blas_count >= 1u);
                STRATUM_EXPECT_TRUE(st_refit.blas_refits_last_frame >= 1u);
            } else {
                STRATUM_EXPECT_FALSE(st_refit.active);
            }
            STRATUM_EXPECT_TRUE(left_after > left_before + 40.0);
            STRATUM_EXPECT_TRUE(right_before > right_after + 40.0);

            // cast_shadows = false parity: disabling cast_shadows on the blocker must eliminate its RT shadow
            // completely (matching CSM parity), while it remains in TLAS for primary reflection/GI rays!
            if (auto* bmr = world.get<ecs::MeshRendererComponent>(blocker_ent)) {
                bmr->cast_shadows = false;
            }
            const std::filesystem::path ppm_no_shadow = tmp_dir / "shadow_cast_false.ppm";
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_sh).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_no_shadow).has_value());
            const double right_noshadow = roi_mean_luma(ppm_no_shadow, 210u, 112u, 240u, 132u);
            std::printf("  [Rank29] cast_shadows=false Parity: right_luma shadowed=%.1f -> cast_shadows=false=%.1f\n",
                        right_after, right_noshadow);
            STRATUM_EXPECT_TRUE(right_noshadow > right_after + 45.0);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // --------------------------------------------------------------------
        // 3. Full Chained P3 Scene: Rank 29 RT (Shadows + Reflections + RT-DDGI)
        //    + Rank 26 DDGI + Rank 27 VGeo + Rank 28 8K VT + Dynamic Toggles!
        // --------------------------------------------------------------------
        {
            const uint64_t vt_id = assets::AssetRegistry::compute_asset_id("vt://rank29_chained_floor_8k");
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 3.0f, 8.2f},
                .rotation = make_look_at_quat({0.0f, 3.0f, 8.2f}, {0.0f, 1.4f, -2.0f})
            });
            world.add_component(cam, ecs::CameraComponent{54.0f, 0.1f, 200.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.45f, -0.95f, -0.30f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 2.8f,
                .cast_shadows = true
            });

            // 8K VT glossy floor
            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            ecs::MaterialComponent fmat{};
            fmat.base_color = {0.92f, 0.92f, 0.94f, 1.0f};
            fmat.roughness = 0.16f;
            fmat.metallic = 0.10f;
            fmat.virtual_tex_id = vt_id;
            world.add_component(floor_ent, fmat);

            // Bright crimson emissive wall for RT-DDGI colored bounce
            const ecs::Entity red_wall = world.create_entity();
            world.add_component(red_wall, ecs::TransformComponent{
                .position = {-3.8f, 2.0f, -2.0f},
                .scale = {0.4f, 4.0f, 4.5f}
            });
            world.add_component(red_wall, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(red_wall, ecs::MaterialComponent{
                .base_color = {0.98f, 0.08f, 0.06f, 1.0f},
                .roughness = 0.7f,
                .emissive = 3.2f
            });

            // Neutral receiver backdrop wall
            const ecs::Entity neutral_wall = world.create_entity();
            world.add_component(neutral_wall, ecs::TransformComponent{
                .position = {0.0f, 2.0f, -4.4f},
                .scale = {8.0f, 4.0f, 0.4f}
            });
            world.add_component(neutral_wall, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(neutral_wall, ecs::MaterialComponent{
                .base_color = {0.88f, 0.88f, 0.88f, 1.0f},
                .roughness = 0.82f
            });

            // Rank 27 VGeo sculpted monolith
            const ecs::Entity mono = world.create_entity();
            world.add_component(mono, ecs::TransformComponent{
                .position = {1.4f, 0.0f, -1.2f},
                .scale = {0.75f, 0.75f, 0.75f}
            });
            world.add_component(mono, ecs::MeshRendererComponent{
                .mesh_asset_id = *mono_id,
                .bounds_min = {-1.0f, 0.0f, -1.0f},
                .bounds_max = { 1.0f, 4.4f,  1.0f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(mono, ecs::MaterialComponent{
                .base_color = {0.85f, 0.86f, 0.90f, 1.0f},
                .metallic = 0.25f,
                .roughness = 0.18f
            });
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg = RendererConfig::p3_defaults();
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_taa = false;
            cfg.enable_ssao = false;
            cfg.enable_bloom = false;
            cfg.ddgi_config.probe_count_x = 6u;
            cfg.ddgi_config.probe_count_y = 4u;
            cfg.ddgi_config.probe_count_z = 6u;
            cfg.ddgi_config.volume_min = {-6.0f, 0.0f, -6.0f};
            cfg.ddgi_config.volume_max = { 6.0f, 5.5f,  6.0f};
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            assets::ProceduralVirtualTextureSource stone_src{};
            stone_src.virtual_width = 8192u;
            stone_src.virtual_height = 8192u;
            stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_id, stone_src, 1.0f).has_value());

            for (uint32_t f = 0u; f < 10u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_chain{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            const std::filesystem::path ppm_chain = tmp_dir / "p3_chained.ppm";
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_chain).has_value());

            const bool require_hw_rt = env_flag_enabled("STRATUM_REQUIRE_HW_RT");
            const bool has_rt_q = renderer.context().has_acceleration_structure() &&
                                  renderer.context().has_ray_query();
            const bool has_rt_p = renderer.context().has_acceleration_structure() &&
                                  renderer.context().has_ray_tracing_pipeline();
            const bool has_rt_any = has_rt_q || has_rt_p;
            if (require_hw_rt) {
                STRATUM_EXPECT_TRUE(has_rt_q && has_rt_p);
            }

            const RtGpuStats st_chain = renderer.rt_gpu_stats();
            const auto wall_rgb = roi_mean_rgb(ppm_chain, 95u, 45u, 150u, 95u);
            std::printf("  [Rank29] Chained P3 (RT+RT-DDGI+VGeo+VT, hw_rt=%s): rt_gi=%s, blas=%u, tlas=%u, "
                        "vgeo_clusters=%u, vt_streamed=%llu, wall_rgb=(%.1f,%.1f,%.1f)\n",
                        (has_rt_q && has_rt_p) ? "yes" : "fallback",
                        st_chain.rt_gi_active ? "true" : "false",
                        st_chain.blas_count, st_chain.tlas_instances,
                        renderer.vgeo_gpu_stats().drawn_clusters,
                        static_cast<unsigned long long>(renderer.vt_gpu_stats().total_streamed_tiles),
                        wall_rgb[0], wall_rgb[1], wall_rgb[2]);

            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            STRATUM_EXPECT_TRUE(renderer.vgeo_gpu_stats().drawn_clusters > 0u);
            STRATUM_EXPECT_TRUE(renderer.vt_gpu_stats().total_streamed_tiles >= 4u);
            if (has_rt_any) {
                STRATUM_EXPECT_TRUE(st_chain.active);
                STRATUM_EXPECT_TRUE(fs_chain.rt_active);
            } else {
                STRATUM_EXPECT_FALSE(st_chain.active);
                STRATUM_EXPECT_FALSE(fs_chain.rt_active);
            }
            if (has_rt_q) {
                STRATUM_EXPECT_TRUE(st_chain.rt_shadows_active);
                STRATUM_EXPECT_TRUE(st_chain.rt_gi_active);
                // RT-DDGI crimson bounce warms the neutral backdrop wall near the red emitter!
                STRATUM_EXPECT_TRUE(wall_rgb[0] > wall_rgb[2] + 8.0);
            } else {
                STRATUM_EXPECT_FALSE(st_chain.rt_shadows_active);
                STRATUM_EXPECT_FALSE(st_chain.rt_gi_active);
                // Voxel-DDGI fallback still warms the neutral backdrop wall near the red emitter!
                STRATUM_EXPECT_TRUE(wall_rgb[0] > wall_rgb[2]);
            }
            if (has_rt_p) {
                STRATUM_EXPECT_TRUE(st_chain.rt_reflections_active);
            } else {
                STRATUM_EXPECT_FALSE(st_chain.rt_reflections_active);
            }

            // Runtime dynamic toggle: RT ON -> OFF -> partial (shadows+RT-GI only) -> full ON
            cfg.enable_ray_tracing = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            STRATUM_EXPECT_FALSE(fs_chain.rt_active);
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);

            cfg.enable_ray_tracing = true;
            cfg.rt_shadows = true;
            cfg.rt_reflections = false;
            cfg.rt_gi = true;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_reflections_active);
            if (has_rt_q) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_shadows_active);
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_gi_active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_shadows_active);
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_gi_active);
            }

            cfg.rt_reflections = true;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            if (has_rt_p) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_reflections_active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_reflections_active);
            }

            // Runtime toggle DDGI OFF -> ON while RT remains active (verifies zero dangling DDGI descriptors
            // in RayTracingRenderer::fs.gi_set / bound_ddgi_* under Khronos Vulkan Validation!)
            cfg.enable_ddgi = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 3u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            if (has_rt_any) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().active);
            }
            STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_gi_active);
            STRATUM_EXPECT_EQ(renderer.ddgi_gpu_stats().probe_count, 0u);

            cfg.enable_ddgi = true;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            if (has_rt_q) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_gi_active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_gi_active);
            }
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank30_temporal_upscaling_psnr_quality_switch_ngx_and_chained_p3) {
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "stratum_test_rank30_upscale";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    struct CleanupGuard {
        std::filesystem::path dir;
        ~CleanupGuard() {
            std::error_code cec;
            std::filesystem::remove_all(dir, cec);
        }
    } cleanup{tmp_dir};

    auto load_ppm_rgb = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) {
        std::vector<uint8_t> rgb;
        std::ifstream f(p, std::ios::binary);
        std::string magic;
        uint32_t maxv = 0u;
        f >> magic >> out_w >> out_h >> maxv;
        f.get();
        rgb.resize(static_cast<size_t>(out_w) * out_h * 3u);
        f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
        return rgb;
    };
    auto roi_mean_rgb = [&](const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        double sr = 0.0, sg = 0.0, sb = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t y = y0; y < std::min(y1, h); ++y) {
            for (uint32_t x = x0; x < std::min(x1, w); ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 3u;
                sr += rgb[off + 0u];
                sg += rgb[off + 1u];
                sb += rgb[off + 2u];
                ++cnt;
            }
        }
        const double inv = cnt > 0u ? (1.0 / static_cast<double>(cnt)) : 0.0;
        return std::array<double, 3>{sr * inv, sg * inv, sb * inv};
    };

    {
        assets::AssetRegistry assets;
        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto mono_id = assets.load_mesh("proc://monolith");
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(mono_id.has_value());

        // High-frequency crisp checkerboard texture (256x256 with full mip chain) to test
        // sub-pixel temporal detail reconstruction + automatic negative mip-LOD bias!
        assets::TextureData checker{};
        checker.width = 256u;
        checker.height = 256u;
        checker.srgb = true;
        checker.rgba8.resize(256u * 256u * 4u);
        for (uint32_t y = 0u; y < 256u; ++y) {
            for (uint32_t x = 0u; x < 256u; ++x) {
                const bool dark = (((x / 8u) + (y / 8u)) & 1u) != 0u;
                const bool accent = ((x % 32u) < 2u) || ((y % 32u) < 2u);
                const size_t off = (static_cast<size_t>(y) * 256u + x) * 4u;
                checker.rgba8[off + 0u] = accent ? 235u : (dark ? 38u : 225u);
                checker.rgba8[off + 1u] = accent ? 180u : (dark ? 44u : 228u);
                checker.rgba8[off + 2u] = accent ? 40u : (dark ? 56u : 232u);
                checker.rgba8[off + 3u] = 255u;
            }
        }
        const uint64_t checker_tex_id = assets.register_texture("proc://rank30_checker_256", std::move(checker));

        // --------------------------------------------------------------------
        // 1. 640x360 -> 1280x720 (Performance 0.5x) Temporal Convergence PSNR
        //    vs Bilinear Baseline + Moving-Object Zero-Ghosting Check
        // --------------------------------------------------------------------
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 2.4f, 7.6f},
                .rotation = make_look_at_quat({0.0f, 2.4f, 7.6f}, {0.0f, 1.5f, -2.5f})
            });
            world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 200.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.40f, -0.95f, -0.35f},
                .color = {1.0f, 0.97f, 0.92f},
                .intensity = 2.8f,
                .cast_shadows = true
            });

            // High-frequency textured floor & backdrop
            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_ent, ecs::MaterialComponent{
                .base_color = {0.95f, 0.95f, 0.95f, 1.0f},
                .roughness = 0.65f,
                .albedo_tex_id = checker_tex_id
            });

            const ecs::Entity back_wall = world.create_entity();
            world.add_component(back_wall, ecs::TransformComponent{
                .position = {0.0f, 2.5f, -4.5f},
                .scale = {12.0f, 5.0f, 0.4f}
            });
            world.add_component(back_wall, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(back_wall, ecs::MaterialComponent{
                .base_color = {0.92f, 0.92f, 0.94f, 1.0f},
                .roughness = 0.7f,
                .albedo_tex_id = checker_tex_id
            });

            // Array of thin vertical architectural bars (sharp edges expose bilinear blur vs TSR reconstruction)
            for (int i = -4; i <= 4; ++i) {
                const ecs::Entity bar = world.create_entity();
                world.add_component(bar, ecs::TransformComponent{
                    .position = {static_cast<float>(i) * 0.95f, 1.8f, -1.8f},
                    .rotation = Quat::from_axis_angle(Vec3(0.0f, 0.0f, 1.0f), 0.14f),
                    .scale = {0.14f, 3.6f, 0.14f}
                });
                world.add_component(bar, ecs::MeshRendererComponent{
                    .mesh_asset_id = *cube_id,
                    .bounds_min = {-0.5f, -0.5f, -0.5f},
                    .bounds_max = { 0.5f,  0.5f,  0.5f},
                    .visible = true,
                    .cast_shadows = true
                });
                world.add_component(bar, ecs::MaterialComponent{
                    .base_color = (i & 1) ? Float4{0.92f, 0.25f, 0.15f, 1.0f} : Float4{0.12f, 0.68f, 0.92f, 1.0f},
                    .metallic = 0.2f,
                    .roughness = 0.4f
                });
            }
            ecs::propagate_transforms(world);

            const std::filesystem::path ppm_native = tmp_dir / "native_720p.ppm";
            const std::filesystem::path ppm_bilin = tmp_dir / "perf_bilinear.ppm";
            const std::filesystem::path ppm_tsr = tmp_dir / "perf_tsr.ppm";

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 1280u;
            cfg.height = 720u;
            cfg.enable_validation = true;
            cfg.enable_bindless_textures = true;
            cfg.enable_advanced_lighting = true;
            cfg.enable_taa = false;
            cfg.enable_ssao = false;
            cfg.enable_ssr = false;
            cfg.enable_bloom = false;
            cfg.enable_upscaling = false;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            // A) Native 1280x720 reference
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_FALSE(fs.upscale_active);
            STRATUM_EXPECT_EQ(renderer.render_width(), 1280u);
            STRATUM_EXPECT_EQ(renderer.render_height(), 720u);
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_native).has_value());

            // B) Performance 0.5x (640x360 -> 1280x720) Bilinear baseline
            cfg.enable_upscaling = true;
            cfg.upscaler_backend = UpscalerBackend::NativeTsr;
            cfg.upscaler_quality = UpscalerQuality::Performance;
            cfg.upscaler_bilinear_only = true;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.render_width(), 640u);
            STRATUM_EXPECT_EQ(renderer.render_height(), 360u);
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_bilin).has_value());

            // C) Performance 0.5x (640x360 -> 1280x720) NativeTSR + RCAS converged over 24 Halton frames
            cfg.upscaler_bilinear_only = false;
            cfg.upscaler_sharpness = 0.35f;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 24u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_tsr).has_value());

            const UpscalerStats ust = renderer.upscaler_stats();
            STRATUM_EXPECT_TRUE(fs.upscale_active);
            STRATUM_EXPECT_TRUE(ust.active);
            STRATUM_EXPECT_EQ(fs.render_width, 640u);
            STRATUM_EXPECT_EQ(fs.render_height, 360u);
            STRATUM_EXPECT_NEAR(ust.mip_lod_bias, -1.0f, 1e-4f);
            STRATUM_EXPECT_TRUE(fs.upscale_ms >= 0.0f);

            uint32_t nw = 0u, nh = 0u, bw = 0u, bh = 0u, tw = 0u, th = 0u;
            const auto rgb_nat = load_ppm_rgb(ppm_native, nw, nh);
            const auto rgb_bil = load_ppm_rgb(ppm_bilin, bw, bh);
            const auto rgb_tsr = load_ppm_rgb(ppm_tsr, tw, th);
            STRATUM_EXPECT_EQ(nw, 1280u);
            STRATUM_EXPECT_EQ(nh, 720u);
            STRATUM_EXPECT_EQ(bw, 1280u);
            STRATUM_EXPECT_EQ(tw, 1280u);

            const double psnr_bilin = compute_rgb_psnr_db(rgb_nat, rgb_bil);
            const double psnr_tsr = compute_rgb_psnr_db(rgb_nat, rgb_tsr);
            std::printf("  [Rank30] 640x360->1280x720 PSNR vs Native 720p: Bilinear=%.2f dB vs NativeTSR+RCAS=%.2f dB "
                        "(+%.2f dB, upscale_ms=%.3f)\n",
                        psnr_bilin, psnr_tsr, psnr_tsr - psnr_bilin, static_cast<double>(fs.upscale_ms));
            STRATUM_EXPECT_TRUE(psnr_tsr > psnr_bilin + 1.2);

            // D) Moving-object zero-ghosting check: sweep bright emissive orb across dark backdrop
            const ecs::Entity dark_bg = world.create_entity();
            world.add_component(dark_bg, ecs::TransformComponent{
                .position = {0.0f, 2.0f, 0.5f},
                .scale = {10.0f, 4.5f, 0.2f}
            });
            world.add_component(dark_bg, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(dark_bg, ecs::MaterialComponent{
                .base_color = {0.04f, 0.04f, 0.05f, 1.0f},
                .roughness = 0.9f
            });

            const ecs::Entity mover = world.create_entity();
            world.add_component(mover, ecs::TransformComponent{
                .position = {-2.2f, 2.0f, 2.2f},
                .scale = {0.7f, 0.7f, 0.7f}
            });
            world.add_component(mover, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(mover, ecs::MaterialComponent{
                .base_color = {1.0f, 0.20f, 0.05f, 1.0f},
                .roughness = 0.3f,
                .emissive = 4.0f
            });
            ecs::propagate_transforms(world);
            for (uint32_t f = 0u; f < 10u; ++f) {
                if (auto* tf = world.get<ecs::TransformComponent>(mover)) {
                    tf->position.x = -2.2f + static_cast<float>(f) * 0.45f;
                    tf->dirty = true;
                }
                ecs::propagate_transforms(world);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            const std::filesystem::path ppm_ghost = tmp_dir / "moving_ghost.ppm";
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_ghost).has_value());
            uint32_t gw = 0u, gh = 0u;
            const auto rgb_ghost = load_ppm_rgb(ppm_ghost, gw, gh);
            // Center wake (where bright red cube passed 4 frames earlier, now dark backdrop) must have zero red trail!
            const auto wake_rgb = roi_mean_rgb(rgb_ghost, gw, gh, 540u, 320u, 640u, 400u);
            std::printf("  [Rank30] Moving-Object Wake RGB (dark backdrop): (%.1f, %.1f, %.1f)\n",
                        wake_rgb[0], wake_rgb[1], wake_rgb[2]);
            STRATUM_EXPECT_TRUE(wake_rgb[0] < 70.0 && (wake_rgb[0] - wake_rgb[2]) < 15.0);

            // E) Live runtime Quality & Backend switches + Live NGX Probe on Blackwell!
            cfg.upscaler_backend = UpscalerBackend::Auto;
            cfg.upscaler_quality = UpscalerQuality::Quality;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.render_width(), 858u);
            STRATUM_EXPECT_EQ(renderer.render_height(), 482u);
            for (uint32_t f = 0u; f < 3u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            const UpscalerStats auto_st = renderer.upscaler_stats();
            std::printf("  [Rank30] Live Backend Probe (Auto): active=%s, ngx_rt=%s, fsr_rt=%s, detail='%s'\n",
                        auto_st.active_backend_name.c_str(),
                        auto_st.ngx_runtime_detected ? "yes" : "no",
                        auto_st.fsr_runtime_detected ? "yes" : "no",
                        auto_st.probe_detail.c_str());
            if (renderer.context().device_properties().vendorID == 0x10DEu) {
                STRATUM_EXPECT_TRUE(auto_st.ngx_runtime_detected);
            }
            STRATUM_EXPECT_FALSE(auto_st.probe_detail.empty());

            // Explicit DLSS & FSR fallback + NativeAA -> Off -> Quality transitions
            cfg.upscaler_backend = UpscalerBackend::Dlss;
            cfg.upscaler_quality = UpscalerQuality::Performance;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.render_width(), 640u);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            cfg.upscaler_backend = UpscalerBackend::Fsr;
            cfg.upscaler_quality = UpscalerQuality::NativeAA;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.render_width(), 1280u);
            STRATUM_EXPECT_EQ(renderer.render_height(), 720u);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

            cfg.enable_upscaling = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_FALSE(fs.upscale_active);
            STRATUM_EXPECT_FALSE(renderer.upscaling_active());

            cfg.enable_upscaling = true;
            cfg.upscaler_backend = UpscalerBackend::Auto;
            cfg.upscaler_quality = UpscalerQuality::Quality;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(fs.upscale_active);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

            // F) RCAS saturated bright HDR highlight zero-NaN regression test
            {
                const ecs::Entity sun_panel = world.create_entity();
                world.add_component(sun_panel, ecs::TransformComponent{
                    .position = {0.0f, 1.5f, 1.2f},
                    .scale = {2.5f, 2.5f, 0.2f}
                });
                world.add_component(sun_panel, ecs::MeshRendererComponent{
                    .mesh_asset_id = *cube_id,
                    .bounds_min = {-0.5f, -0.5f, -0.5f},
                    .bounds_max = { 0.5f,  0.5f,  0.5f},
                    .visible = true,
                    .cast_shadows = false
                });
                ecs::MaterialComponent hdr_mat{};
                hdr_mat.base_color = {1.0f, 1.0f, 1.0f, 1.0f};
                hdr_mat.emissive = 5000.0f;
                hdr_mat.roughness = 0.5f;
                world.add_component(sun_panel, hdr_mat);
                ecs::propagate_transforms(world);

                cfg.upscaler_sharpness = 1.0f;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                for (uint32_t f = 0u; f < 3u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
                const std::filesystem::path ppm_hdr = tmp_dir / "rcas_bright_hdr.ppm";
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hdr).has_value());
                uint32_t hw = 0u, hh = 0u;
                const auto rgb_hdr = load_ppm_rgb(ppm_hdr, hw, hh);
                const auto hdr_center = roi_mean_rgb(rgb_hdr, hw, hh, 560u, 300u, 720u, 420u);
                // NaN would turn tonemapped pixels black (0,0,0); bright saturated HDR must stay bright white!
                STRATUM_EXPECT_TRUE(hdr_center[0] > 235.0 && hdr_center[1] > 235.0 && hdr_center[2] > 235.0);
                world.destroy_entity(sun_panel);
                cfg.upscaler_sharpness = 0.35f;
            }

            // G) Live Rank 30 Plugin Upscaler Provider ABI (PluginUpscalerAdapter):
            //    priority fallthrough (200 unsupported -> 100 active), GPU evaluate(), resize, shutdown & fallback
            {
                plugin::PluginManager pm;
                STRATUM_EXPECT_TRUE(pm.load_plugin(STRATUM_UPSCALER_TEST_PLUGIN_PATH).has_value());
                renderer.set_plugin_manager(&pm);

                cfg.enable_upscaling = true;
                cfg.upscaler_backend = UpscalerBackend::Plugin;
                cfg.upscaler_quality = UpscalerQuality::Quality;
                cfg.enable_bloom = false;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());

                const UpscalerStats pst = renderer.upscaler_stats();
                STRATUM_EXPECT_TRUE(pst.plugin_provider_active);
                STRATUM_EXPECT_FALSE(pst.used_fallback);
                STRATUM_EXPECT_EQ(pst.active_backend, UpscalerBackend::Plugin);
                STRATUM_EXPECT_EQ(pst.active_backend_name, std::string("TestUpscalerActive"));

                for (uint32_t f = 0u; f < 2u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());

                const std::filesystem::path ppm_plug = tmp_dir / "plugin_upscaler.ppm";
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_plug).has_value());
                uint32_t pw = 0u, ph = 0u;
                const auto rgb_plug = load_ppm_rgb(ppm_plug, pw, ph);
                const auto plug_mean = roi_mean_rgb(rgb_plug, pw, ph, 400u, 200u, 880u, 520u);
                // Plugin evaluate() clears out_upscaled_hdr to emerald green (0.08, 0.90, 0.25) -> green dominates!
                STRATUM_EXPECT_TRUE(plug_mean[1] > plug_mean[0] + 50.0 && plug_mean[1] > plug_mean[2] + 35.0);

                // Exercise live quality resize on active plugin adapter
                cfg.upscaler_quality = UpscalerQuality::Performance;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());

                auto pstats = pm.call_mcp_tool("upscaler_test.stats", scene::JsonValue::make_object());
                STRATUM_EXPECT_TRUE(pstats.has_value());
                if (pstats) {
                    STRATUM_EXPECT_TRUE(pstats->find("valid_vk_handles")->bool_val);
                    STRATUM_EXPECT_TRUE(static_cast<uint32_t>(pstats->find("unsupported_probes")->number_val) >= 1u);
                    STRATUM_EXPECT_TRUE(static_cast<uint32_t>(pstats->find("init_count")->number_val) >= 2u);
                    STRATUM_EXPECT_TRUE(static_cast<uint32_t>(pstats->find("eval_count")->number_val) >= 3u);
                    STRATUM_EXPECT_EQ(static_cast<uint32_t>(pstats->find("last_render_w")->number_val), 640u);
                    STRATUM_EXPECT_EQ(static_cast<uint32_t>(pstats->find("last_display_w")->number_val), 1280u);
                }

                // Switch away so plugin adapter shuts down cleanly BEFORE unloading plugin DSO
                renderer.set_plugin_manager(nullptr);
                cfg.upscaler_backend = UpscalerBackend::Plugin;
                cfg.upscaler_quality = UpscalerQuality::Quality;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
                const UpscalerStats fb_st = renderer.upscaler_stats();
                STRATUM_EXPECT_FALSE(fb_st.plugin_provider_active);
                STRATUM_EXPECT_TRUE(fb_st.used_fallback);
                STRATUM_EXPECT_EQ(fb_st.active_backend, UpscalerBackend::NativeTsr);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());

                auto pstats_end = pm.call_mcp_tool("upscaler_test.stats", scene::JsonValue::make_object());
                STRATUM_EXPECT_TRUE(pstats_end.has_value());
                if (pstats_end) {
                    STRATUM_EXPECT_TRUE(static_cast<uint32_t>(pstats_end->find("shutdown_count")->number_val) >= 2u);
                }
                STRATUM_EXPECT_TRUE(pm.unload_plugin("UpscalerTestPlugin").has_value());
                STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            }

            renderer.shutdown();
        }

        // --------------------------------------------------------------------
        // 2. Full Chained P3 Scene: Ranks 26 (RT-DDGI) + 27 (VGeo) + 28 (8K VT)
        //    + 29 (Hardware RT) + 30 (Temporal Upscaling Quality 0.67x)
        // --------------------------------------------------------------------
        {
            const uint64_t vt_id = assets::AssetRegistry::compute_asset_id("vt://rank30_chained_8k");
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 3.0f, 8.2f},
                .rotation = make_look_at_quat({0.0f, 3.0f, 8.2f}, {0.0f, 1.4f, -2.0f})
            });
            world.add_component(cam, ecs::CameraComponent{54.0f, 0.1f, 200.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.45f, -0.95f, -0.30f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 2.8f,
                .cast_shadows = true
            });

            const ecs::Entity floor_ent = world.create_entity();
            world.add_component(floor_ent, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_ent, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            ecs::MaterialComponent fmat{};
            fmat.base_color = {0.94f, 0.94f, 0.96f, 1.0f};
            fmat.roughness = 0.14f;
            fmat.metallic = 0.12f;
            fmat.virtual_tex_id = vt_id;
            world.add_component(floor_ent, fmat);

            const ecs::Entity mono = world.create_entity();
            world.add_component(mono, ecs::TransformComponent{
                .position = {0.0f, 0.0f, -1.6f},
                .scale = {0.8f, 0.8f, 0.8f}
            });
            world.add_component(mono, ecs::MeshRendererComponent{
                .mesh_asset_id = *mono_id,
                .bounds_min = {-1.0f, 0.0f, -1.0f},
                .bounds_max = { 1.0f, 4.4f,  1.0f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(mono, ecs::MaterialComponent{
                .base_color = {0.86f, 0.88f, 0.92f, 1.0f},
                .metallic = 0.25f,
                .roughness = 0.18f
            });
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg = RendererConfig::p3_defaults();
            cfg.headless = true;
            cfg.width = 640u;
            cfg.height = 360u;
            cfg.enable_validation = true;
            cfg.ddgi_config.probe_count_x = 6u;
            cfg.ddgi_config.probe_count_y = 4u;
            cfg.ddgi_config.probe_count_z = 6u;
            const UpscalerResolution expected_chain_res =
                compute_upscaler_resolution(cfg.width, cfg.height, cfg.upscaler_quality);
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
            STRATUM_EXPECT_EQ(renderer.render_width(), expected_chain_res.render_width);
            STRATUM_EXPECT_EQ(renderer.render_height(), expected_chain_res.render_height);

            assets::ProceduralVirtualTextureSource stone_src{};
            stone_src.virtual_width = 8192u;
            stone_src.virtual_height = 8192u;
            stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_id, stone_src, 1.0f).has_value());

            for (uint32_t f = 0u; f < 10u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_chain{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());

            std::printf("  [Rank30] Chained P3 (DDGI+VGeo+VT+RT+Upscale): %ux%u->%ux%u, backend=%s, "
                        "vgeo=%u, vt=%llu, rt_blas=%u, rt_gi=%s, up_ms=%.3f\n",
                        fs_chain.render_width, fs_chain.render_height, cfg.width, cfg.height,
                        renderer.upscaler_stats().active_backend_name.c_str(),
                        renderer.vgeo_gpu_stats().drawn_clusters,
                        static_cast<unsigned long long>(renderer.vt_gpu_stats().total_streamed_tiles),
                        renderer.rt_gpu_stats().blas_count,
                        renderer.rt_gpu_stats().rt_gi_active ? "true" : "false",
                        static_cast<double>(fs_chain.upscale_ms));

            STRATUM_EXPECT_TRUE(fs_chain.upscale_active);
            STRATUM_EXPECT_EQ(fs_chain.render_width, expected_chain_res.render_width);
            STRATUM_EXPECT_EQ(fs_chain.render_height, expected_chain_res.render_height);
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            STRATUM_EXPECT_TRUE(renderer.vgeo_gpu_stats().drawn_clusters > 0u);
            STRATUM_EXPECT_TRUE(renderer.vt_gpu_stats().total_streamed_tiles >= 4u);
            const bool require_hw_rt = env_flag_enabled("STRATUM_REQUIRE_HW_RT");
            const bool has_rt_q = renderer.context().has_acceleration_structure() &&
                                  renderer.context().has_ray_query();
            const bool has_rt_p = renderer.context().has_acceleration_structure() &&
                                  renderer.context().has_ray_tracing_pipeline();
            if (require_hw_rt) {
                STRATUM_EXPECT_TRUE(has_rt_q && has_rt_p);
            }
            if (has_rt_q) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_shadows_active);
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_gi_active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_shadows_active);
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_gi_active);
            }
            if (has_rt_p) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().rt_reflections_active);
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().rt_reflections_active);
            }
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank31_cloth_hair_xpbd_marschner_blas_refit_and_chained_p3) {
    using namespace stratum::render;
    using namespace stratum::assets;
    using namespace stratum::physics;
    using namespace stratum::animation;

    {
        AssetRegistry assets;
        const auto plane_id = assets.load_mesh("proc://plane");
        const auto sphere_id = assets.load_mesh("proc://sphere");
        const auto cube_id = assets.load_mesh("proc://cube");
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(cube_id.has_value());

        const std::filesystem::path tmp = core::os_temp_dir();
        const auto ppm_gpu = tmp / "stratum_r31_gpu.ppm";
        const auto ppm_cpu_fb = tmp / "stratum_r31_cpu_fb.ppm";
        const auto ppm_hair_on = tmp / "stratum_r31_hair_on.ppm";
        const auto ppm_hair_noshad = tmp / "stratum_r31_hair_noshad.ppm";
        const auto ppm_hair_off = tmp / "stratum_r31_hair_off.ppm";
        const auto ppm_tear_intact = tmp / "stratum_r31_tear_intact.ppm";
        const auto ppm_tear_gpu = tmp / "stratum_r31_tear_gpu.ppm";
        const auto ppm_tear_cpu = tmp / "stratum_r31_tear_cpu.ppm";
        const auto ppm_hair_tsr_moved = tmp / "stratum_r31_hair_tsr_moved.ppm";
        struct CleanupGuard {
            std::vector<std::filesystem::path> paths;
            ~CleanupGuard() {
                std::error_code ec;
                for (const auto& p : paths) std::filesystem::remove(p, ec);
            }
        } cleanup{{ppm_gpu, ppm_cpu_fb, ppm_hair_on, ppm_hair_noshad, ppm_hair_off,
                   ppm_tear_intact, ppm_tear_gpu, ppm_tear_cpu, ppm_hair_tsr_moved}};

        auto load_ppm_rgb = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) {
            std::vector<uint8_t> rgb;
            std::ifstream f(p, std::ios::binary);
            std::string magic;
            uint32_t maxv = 0u;
            f >> magic >> out_w >> out_h >> maxv;
            f.get();
            if (!f || out_w == 0u || out_h == 0u) return rgb;
            rgb.resize(static_cast<size_t>(out_w) * out_h * 3u);
            f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
            return rgb;
        };
        auto compute_psnr_db = [&](const std::filesystem::path& a_path, const std::filesystem::path& b_path) -> double {
            uint32_t wa = 0u, ha = 0u, wb = 0u, hb = 0u;
            const auto a = load_ppm_rgb(a_path, wa, ha);
            const auto b = load_ppm_rgb(b_path, wb, hb);
            if (wa == 0u || wa != wb || ha != hb || a.size() != b.size()) return 0.0;
            double mse = 0.0;
            for (size_t i = 0u; i < a.size(); ++i) {
                const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
                mse += d * d;
            }
            mse /= static_cast<double>(a.size());
            if (mse <= 1e-12) return 100.0;
            return 10.0 * std::log10((255.0 * 255.0) / mse);
        };

        // --------------------------------------------------------------------
        // 1. GPU Compute XPBD vs CPU XPBD Parity (Cloth + Hair) & CPU Fallback
        // --------------------------------------------------------------------
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 2.0f, 5.2f},
                .rotation = make_look_at_quat({0.0f, 2.0f, 5.2f}, {0.0f, 1.8f, 0.0f})
            });
            world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 120.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.35f, -0.95f, -0.35f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 3.2f,
                .cast_shadows = true
            });

            // Bright neutral ground plane to catch hair & cloth shadows
            const ecs::Entity floor_e = world.create_entity();
            world.add_component(floor_e, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {12.0f, 1.0f, 12.0f}
            });
            world.add_component(floor_e, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_e, ecs::MaterialComponent{
                .base_color = {0.88f, 0.88f, 0.88f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.75f
            });

            // Shadow-casting local spot light to exercise LocalShadowAtlas hair shadow tiles too
            const ecs::Entity spot_e = world.create_entity();
            world.add_component(spot_e, ecs::TransformComponent{
                .position = {1.5f, 4.2f, 1.4f},
                .rotation = make_look_at_quat({1.5f, 4.2f, 1.4f}, {0.95f, 1.5f, 0.0f}),
                .dirty = true
            });
            world.add_component(spot_e, ecs::SpotLightComponent{
                .color = {1.0f, 0.94f, 0.86f},
                .intensity = 18.0f,
                .range = 16.0f,
                .inner_cone_deg = 22.0f,
                .outer_cone_deg = 42.0f,
                .cast_shadows = true
            });

            // Cloth banner entity (with GPU self-collision enabled for full CPU/GPU parity!)
            const ecs::Entity cloth_e = world.create_entity();
            const Mat4 cloth_wm = Mat4::translate(Vec3(-1.35f, 3.1f, 0.0f));
            world.add_component(cloth_e, ecs::TransformComponent{
                .position = {-1.35f, 3.1f, 0.0f},
                .dirty = true
            });
            ecs::ClothComponent ccomp{};
            ccomp.cols = 8u;
            ccomp.rows = 10u;
            ccomp.width = 1.2f;
            ccomp.height = 1.6f;
            ccomp.bottom_width = 1.2f;
            ccomp.pin_mode = 0u; // TopEdge
            ccomp.wind_velocity = {3.6f, 0.25f, 0.85f};
            ccomp.wind_turbulence = 0.7f;
            ccomp.enable_self_collision = true;
            ccomp.self_collision_thickness = 0.025f;
            ccomp.collide_with_physics_world = false;
            ccomp.collide_with_ground = true;
            ccomp.ground_y = 0.0f;
            ccomp.has_body_capsule = true;
            ccomp.capsule_a = {0.0f, -1.2f, -0.25f};
            ccomp.capsule_b = {0.0f, -0.2f, -0.25f};
            ccomp.capsule_radius = 0.28f;
            ccomp.use_gpu_compute = true;
            ClothSim& cloth_init_sim = ensure_cloth_sim(ccomp, cloth_wm);
            const assets::MeshData cloth_mesh = cloth_init_sim.build_render_mesh_data(cloth_wm.inverse());
            const uint64_t cloth_mesh_id = assets.register_mesh("proc://r31_test_cloth", cloth_mesh);
            world.add_component(cloth_e, ccomp);
            world.add_component(cloth_e, ecs::MeshRendererComponent{
                .mesh_asset_id = cloth_mesh_id,
                .bounds_min = cloth_mesh.aabb_min,
                .bounds_max = cloth_mesh.aabb_max,
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(cloth_e, ecs::MaterialComponent{
                .base_color = {0.86f, 0.14f, 0.18f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.72f,
                .sheen = 0.85f
            });

            // Hair strand entity
            const ecs::Entity hair_e = world.create_entity();
            const Mat4 hair_wm = Mat4::translate(Vec3(0.95f, 1.95f, 0.0f));
            world.add_component(hair_e, ecs::TransformComponent{
                .position = {0.95f, 1.95f, 0.0f},
                .dirty = true
            });
            ecs::HairComponent hcomp{};
            hcomp.guide_strand_count = 36u;
            hcomp.points_per_strand = 10u;
            hcomp.child_strands_per_guide = 4u;
            hcomp.spline_subdivisions = 2u;
            hcomp.strand_length = 0.78f;
            hcomp.root_width = 0.032f;
            hcomp.tip_width = 0.008f;
            hcomp.scalp_radius = 0.28f;
            hcomp.wind_velocity = {2.6f, 0.12f, 0.55f};
            hcomp.wind_turbulence = 0.65f;
            hcomp.root_color = {0.22f, 0.08f, 0.03f};
            hcomp.tip_color = {0.82f, 0.44f, 0.12f};
            hcomp.shift_deg = -7.0f;
            hcomp.specular_intensity = 1.8f;
            hcomp.secondary_specular_intensity = 1.2f;
            hcomp.transmission_intensity = 0.8f;
            hcomp.has_head_capsule = true;
            hcomp.head_capsule_a = {0.0f, -0.05f, 0.0f};
            hcomp.head_capsule_b = {0.0f,  0.05f, 0.0f};
            hcomp.head_capsule_radius = 0.24f;
            hcomp.use_gpu_compute = true;
            HairSim& hair_init_sim = ensure_hair_sim(hcomp, hair_wm);
            world.add_component(hair_e, hcomp);
            ecs::propagate_transforms(world);

            // Clone exact CPU reference simulators at t = 0
            ClothSim cpu_cloth_ref = cloth_init_sim;
            HairSim cpu_hair_ref = hair_init_sim;
            std::vector<ClothCollider> cloth_cols;
            std::vector<ClothCollider> hair_cols;
            collect_cloth_colliders_for_entity(world, cloth_e, *world.get<ecs::ClothComponent>(cloth_e), nullptr, cloth_cols);
            collect_hair_colliders_for_entity(world, hair_e, *world.get<ecs::HairComponent>(hair_e), hair_wm, hair_cols);

            Renderer renderer;
            RendererConfig rcfg = RendererConfig::nextgen_defaults();
            rcfg.headless = true;
            rcfg.width = 480u;
            rcfg.height = 320u;
            rcfg.enable_validation = true;
            rcfg.enable_cloth_hair = true;
            STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

            constexpr uint32_t kParityFrames = 20u;
            for (uint32_t f = 0u; f < kParityFrames; ++f) {
                ClothHairStepParams sp{};
                sp.fixed_steps = 1u;
                sp.fixed_dt = 1.0f / 60.0f;
                sp.world_gravity = Vec3(0.0f, -9.81f, 0.0f);
                renderer.set_cloth_hair_step_params(sp);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());

                cpu_cloth_ref.step(1.0f / 60.0f, cloth_cols);
                cpu_hair_ref.step(1.0f / 60.0f, hair_wm, hair_cols);
            }

            FrameStats fs_gpu{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_gpu).has_value());
            STRATUM_EXPECT_TRUE(fs_gpu.cloth_hair_active);
            STRATUM_EXPECT_EQ(fs_gpu.active_cloth_vertices, cpu_cloth_ref.vertex_count());
            STRATUM_EXPECT_EQ(fs_gpu.active_hair_strands, cpu_hair_ref.total_child_strands());
            STRATUM_EXPECT_TRUE(fs_gpu.cloth_hair_ms >= 0.0f);
            STRATUM_EXPECT_EQ(renderer.cloth_hair_gpu_stats().gpu_cloth_entities, 1u);
            STRATUM_EXPECT_EQ(renderer.cloth_hair_gpu_stats().gpu_hair_entities, 1u);
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_gpu).has_value());

            // Read back GPU particle/guide positions & compare against CPU reference XPBD!
            std::vector<Float3> gpu_cloth_pos;
            std::vector<Float3> gpu_hair_pos;
            STRATUM_EXPECT_TRUE(renderer.readback_cloth_positions(cloth_e, gpu_cloth_pos).has_value());
            STRATUM_EXPECT_TRUE(renderer.readback_hair_guide_positions(hair_e, gpu_hair_pos).has_value());
            STRATUM_EXPECT_EQ(gpu_cloth_pos.size(), cpu_cloth_ref.positions().size());
            STRATUM_EXPECT_EQ(gpu_hair_pos.size(), cpu_hair_ref.positions().size());

            double cloth_sq_err = 0.0;
            float cloth_max_deflect_x = 0.0f;
            for (size_t i = 0u; i < gpu_cloth_pos.size(); ++i) {
                const Vec3 d = Vec3(gpu_cloth_pos[i]) - Vec3(cpu_cloth_ref.positions()[i]);
                STRATUM_EXPECT_TRUE(std::isfinite(gpu_cloth_pos[i].x) && std::isfinite(gpu_cloth_pos[i].y));
                cloth_sq_err += static_cast<double>(length_sq(d));
                cloth_max_deflect_x = std::max(cloth_max_deflect_x, gpu_cloth_pos[i].x - (-1.35f));
            }
            const double cloth_rms = std::sqrt(cloth_sq_err / static_cast<double>(gpu_cloth_pos.size()));

            double hair_sq_err = 0.0;
            for (size_t i = 0u; i < gpu_hair_pos.size(); ++i) {
                const Vec3 d = Vec3(gpu_hair_pos[i]) - Vec3(cpu_hair_ref.positions()[i]);
                STRATUM_EXPECT_TRUE(std::isfinite(gpu_hair_pos[i].x) && std::isfinite(gpu_hair_pos[i].y));
                hair_sq_err += static_cast<double>(length_sq(d));
            }
            const double hair_rms = std::sqrt(hair_sq_err / static_cast<double>(gpu_hair_pos.size()));

            std::printf("  [Rank31] GPU vs CPU XPBD Parity: cloth_rms=%.5fm (billow_x=%.3fm), hair_rms=%.5fm, ch_ms=%.3f\n",
                        cloth_rms, static_cast<double>(cloth_max_deflect_x), hair_rms, static_cast<double>(fs_gpu.cloth_hair_ms));
            STRATUM_EXPECT_TRUE(cloth_rms < 0.015);
            STRATUM_EXPECT_TRUE(hair_rms < 0.015);
            STRATUM_EXPECT_TRUE(cloth_max_deflect_x > 0.25f);

            // Switch BOTH cloth & hair to CPU fallback upload (`use_gpu_compute = false`) with exact CPU state
            {
                auto* cc = world.get<ecs::ClothComponent>(cloth_e);
                cc->use_gpu_compute = false;
                *get_cloth_sim(*cc) = cpu_cloth_ref;
                auto* hc = world.get<ecs::HairComponent>(hair_e);
                hc->use_gpu_compute = false;
                *get_hair_sim(*hc) = cpu_hair_ref;
            }
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_cpu_fb).has_value());
            const double gpu_vs_cpu_psnr = compute_psnr_db(ppm_gpu, ppm_cpu_fb);
            std::printf("  [Rank31] GPU Compute vs CPU Fallback Visual PSNR = %.2f dB\n", gpu_vs_cpu_psnr);
            STRATUM_EXPECT_TRUE(gpu_vs_cpu_psnr > 26.0);

            // Hair Marschner rendering & shadow casting verification (hair+shadow ON vs shadow OFF vs hair OFF)
            // Move camera slightly closer to hair canopy & ground shadow region
            if (auto* ctf = world.get<ecs::TransformComponent>(cam)) {
                ctf->position = {0.95f, 2.2f, 3.2f};
                ctf->rotation = make_look_at_quat({0.95f, 2.2f, 3.2f}, {0.95f, 1.35f, 0.0f});
                ctf->dirty = true;
            }
            ecs::propagate_transforms(world);
            world.get<ecs::HairComponent>(hair_e)->cast_shadows = true;
            world.get<ecs::HairComponent>(hair_e)->visible = true;
            for (uint32_t f = 0u; f < 3u; ++f) STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hair_on).has_value());

            world.get<ecs::HairComponent>(hair_e)->cast_shadows = false;
            for (uint32_t f = 0u; f < 3u; ++f) STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hair_noshad).has_value());

            world.get<ecs::HairComponent>(hair_e)->visible = false;
            for (uint32_t f = 0u; f < 3u; ++f) STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hair_off).has_value());

            // Verify hair visibly renders (hair_on vs hair_off PSNR low) and casts measurable shadow (on vs noshad differs)
            const double hair_vis_psnr = compute_psnr_db(ppm_hair_on, ppm_hair_off);
            const double hair_shad_psnr = compute_psnr_db(ppm_hair_on, ppm_hair_noshad);
            std::printf("  [Rank31] Hair visibility PSNR(on vs off)=%.2f dB, shadow PSNR(shad vs noshad)=%.2f dB\n",
                        hair_vis_psnr, hair_shad_psnr);
            STRATUM_EXPECT_TRUE(hair_vis_psnr < 28.0);
            STRATUM_EXPECT_TRUE(hair_shad_psnr < 45.0);

            // 1b. GPU Self-Collision Separation Test (two overlapping patches separated on GPU!)
            {
                const ecs::Entity sc_e = world.create_entity();
                world.add_component(sc_e, ecs::TransformComponent{.position = {0.0f, 1.5f, 0.0f}, .dirty = true});
                ecs::ClothComponent scc{};
                scc.enable_self_collision = true;
                scc.self_collision_thickness = 0.08f;
                scc.gravity_scale = 0.0f;
                scc.wind_velocity = {0.0f, 0.0f, 0.0f};
                scc.wind_turbulence = 0.0f;
                scc.damping = 0.02f;
                scc.substeps = 2u;
                scc.solver_iterations = 2u;
                scc.collide_with_ground = false;
                scc.use_gpu_compute = true;
                auto sc_sim = std::make_shared<ClothSim>();
                ClothSimDesc scd = cloth_desc_from_component(scc, Vec3::zero());
                std::vector<Float3> ppos = {
                    {-0.2f, 1.3f, -0.01f}, {0.2f, 1.3f, -0.01f}, {0.2f, 1.7f, -0.01f}, {-0.2f, 1.7f, -0.01f},
                    {-0.2f, 1.3f,  0.01f}, {0.2f, 1.3f,  0.01f}, {0.2f, 1.7f,  0.01f}, {-0.2f, 1.7f,  0.01f},
                };
                std::vector<Float2> puv(8, Float2{0.0f, 0.0f});
                std::vector<uint32_t> pidx = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
                std::vector<float> pim(8, 1.0f);
                sc_sim->init_from_mesh(scd, ppos, puv, pidx, pim);
                scc.cloth_sim = sc_sim;
                const assets::MeshData sc_mesh = sc_sim->build_render_mesh_data(Mat4::translate(Vec3(0.0f, 1.5f, 0.0f)).inverse());
                const uint64_t sc_mid = assets.register_mesh("proc://r31_gpu_self_coll", sc_mesh);
                world.add_component(sc_e, scc);
                world.add_component(sc_e, ecs::MeshRendererComponent{.mesh_asset_id = sc_mid, .visible = true});
                ecs::propagate_transforms(world);
                for (uint32_t f = 0u; f < 10u; ++f) {
                    ClothHairStepParams sp{};
                    sp.fixed_steps = 1u;
                    sp.fixed_dt = 1.0f / 60.0f;
                    sp.world_gravity = Vec3::zero();
                    renderer.set_cloth_hair_step_params(sp);
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                std::vector<Float3> sc_gpu_pos;
                STRATUM_EXPECT_TRUE(renderer.readback_cloth_positions(sc_e, sc_gpu_pos).has_value());
                STRATUM_EXPECT_EQ(sc_gpu_pos.size(), 8u);
                float min_cross = 1e9f;
                for (uint32_t a = 0u; a < 4u; ++a) {
                    for (uint32_t b = 4u; b < 8u; ++b) {
                        min_cross = std::min(min_cross, length(Vec3(sc_gpu_pos[a]) - Vec3(sc_gpu_pos[b])));
                    }
                }
                std::printf("  [Rank31] GPU Self-Collision min cross-patch separation = %.4fm (thickness=0.080m)\n",
                            static_cast<double>(min_cross));
                STRATUM_EXPECT_TRUE(min_cross >= 0.08f * 0.85f);
                world.destroy_entity(sc_e);
            }

            // 1c. Entity Destroy/Prune/Respawn Lifecycle Test (verifies GPU buffer & descriptor pruning!)
            {
                world.destroy_entity(cloth_e);
                world.destroy_entity(hair_e);
                for (uint32_t f = 0u; f < 5u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                const auto& st_pruned = renderer.cloth_hair_gpu_stats();
                STRATUM_EXPECT_EQ(st_pruned.cached_cloth_entities, 0u);
                STRATUM_EXPECT_EQ(st_pruned.cached_hair_entities, 0u);

                // Respawn both to verify recycled descriptor sets work with 0 validation errors
                const ecs::Entity re_cloth = world.create_entity();
                world.add_component(re_cloth, ecs::TransformComponent{.position = {-0.8f, 2.6f, 0.0f}, .dirty = true});
                ecs::ClothComponent rc{};
                rc.cols = 4u; rc.rows = 4u; rc.width = 0.8f; rc.height = 0.8f; rc.use_gpu_compute = true;
                ClothSim& rcsim = ensure_cloth_sim(rc, Mat4::translate(Vec3(-0.8f, 2.6f, 0.0f)));
                const uint64_t rcmid = assets.register_mesh("proc://r31_respawn_cloth",
                    rcsim.build_render_mesh_data(Mat4::translate(Vec3(-0.8f, 2.6f, 0.0f)).inverse()));
                world.add_component(re_cloth, rc);
                world.add_component(re_cloth, ecs::MeshRendererComponent{.mesh_asset_id = rcmid, .visible = true});

                const ecs::Entity re_hair = world.create_entity();
                world.add_component(re_hair, ecs::TransformComponent{.position = {0.8f, 2.0f, 0.0f}, .dirty = true});
                ecs::HairComponent rh{};
                rh.guide_strand_count = 12u; rh.points_per_strand = 6u; rh.use_gpu_compute = true;
                (void)ensure_hair_sim(rh, Mat4::translate(Vec3(0.8f, 2.0f, 0.0f)));
                world.add_component(re_hair, rh);
                ecs::propagate_transforms(world);
                for (uint32_t f = 0u; f < 2u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                STRATUM_EXPECT_EQ(renderer.cloth_hair_gpu_stats().cached_cloth_entities, 1u);
                STRATUM_EXPECT_EQ(renderer.cloth_hair_gpu_stats().cached_hair_entities, 1u);
            }

            // 1d. Live Cloth Tearing Rendering Verification (BOTH GPU Compute AND CPU Fallback!)
            {
                ecs::World tear_w;
                const ecs::Entity tcam = tear_w.create_entity();
                tear_w.add_component(tcam, ecs::TransformComponent{
                    .position = {0.0f, 1.5f, 3.0f},
                    .rotation = make_look_at_quat({0.0f, 1.5f, 3.0f}, {0.0f, 1.5f, 0.0f})
                });
                tear_w.add_component(tcam, ecs::CameraComponent{50.0f, 0.1f, 60.0f, true});
                const ecs::Entity tsun = tear_w.create_entity();
                tear_w.add_component(tsun, ecs::DirectionalLightComponent{
                    .direction = {0.0f, -0.3f, -1.0f}, .color = {1.0f, 1.0f, 1.0f}, .intensity = 3.0f, .cast_shadows = false
                });
                // Dark backdrop directly behind cloth so any torn gap shows up as a dark cutout
                const ecs::Entity bg = tear_w.create_entity();
                tear_w.add_component(bg, ecs::TransformComponent{.position = {0.0f, 1.5f, -1.5f}, .scale = {8.0f, 6.0f, 0.2f}});
                tear_w.add_component(bg, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = false});
                tear_w.add_component(bg, ecs::MaterialComponent{.base_color = {0.02f, 0.02f, 0.04f, 1.0f}, .roughness = 0.95f});

                auto make_tear_cloth = [&](bool gpu_mode, bool pull_to_tear, const std::string& uri) {
                    const ecs::Entity te = tear_w.create_entity();
                    const Mat4 twm = Mat4::translate(Vec3(0.0f, 2.2f, 0.0f));
                    tear_w.add_component(te, ecs::TransformComponent{.position = {0.0f, 2.2f, 0.0f}, .dirty = true});
                    ecs::ClothComponent tc{};
                    tc.cols = 6u; tc.rows = 6u; tc.width = 1.6f; tc.bottom_width = 1.6f; tc.height = 1.4f;
                    tc.pin_mode = 0u;
                    tc.enable_tearing = true;
                    tc.tear_strain_threshold = 1.18f;
                    tc.stretch_compliance = 2e-3f;
                    tc.wind_velocity = {0.0f, 0.0f, 0.0f};
                    tc.wind_turbulence = 0.0f;
                    tc.collide_with_ground = false;
                    tc.use_gpu_compute = gpu_mode;
                    ClothSim& tsim = ensure_cloth_sim(tc, twm);
                    if (pull_to_tear) {
                        // Pin bottom row far below rest pose to induce stress tearing across the sheet
                        for (uint32_t c = 0u; c <= tc.cols; ++c) {
                            const uint32_t bot = tc.rows * (tc.cols + 1u) + c;
                            const Float3 p = tsim.positions()[bot];
                            tsim.set_pin(bot, true, Float3{p.x, p.y - 2.2f, p.z});
                        }
                    }
                    const assets::MeshData tmesh = tsim.build_render_mesh_data(twm.inverse());
                    const uint64_t tmid = assets.register_mesh(uri, tmesh);
                    tear_w.add_component(te, tc);
                    tear_w.add_component(te, ecs::MeshRendererComponent{.mesh_asset_id = tmid, .visible = true, .cast_shadows = false});
                    tear_w.add_component(te, ecs::MaterialComponent{.base_color = {0.95f, 0.15f, 0.15f, 1.0f}, .roughness = 0.6f});
                    return te;
                };

                auto mean_red_center = [&](const std::filesystem::path& p) -> double {
                    uint32_t w = 0u, h = 0u;
                    const auto rgb = load_ppm_rgb(p, w, h);
                    if (w == 0u || h == 0u) return 0.0;
                    double sr = 0.0; uint64_t cnt = 0u;
                    for (uint32_t y = h / 3u; y < (h * 2u) / 3u; ++y) {
                        for (uint32_t x = w / 3u; x < (w * 2u) / 3u; ++x) {
                            sr += rgb[(static_cast<size_t>(y) * w + x) * 3u];
                            ++cnt;
                        }
                    }
                    return cnt > 0u ? (sr / static_cast<double>(cnt)) : 0.0;
                };

                // Intact cloth baseline
                const ecs::Entity te_intact = make_tear_cloth(true, false, "proc://r31_tear_intact");
                ecs::propagate_transforms(tear_w);
                for (uint32_t f = 0u; f < 2u; ++f) {
                    ClothHairStepParams sp{}; sp.fixed_steps = 0u;
                    renderer.set_cloth_hair_step_params(sp);
                    STRATUM_EXPECT_TRUE(renderer.render_world(tear_w, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_tear_intact).has_value());
                const double intact_red = mean_red_center(ppm_tear_intact);
                tear_w.destroy_entity(te_intact);

                // GPU Compute live tearing
                const ecs::Entity te_gpu = make_tear_cloth(true, true, "proc://r31_tear_gpu");
                ecs::propagate_transforms(tear_w);
                for (uint32_t f = 0u; f < 10u; ++f) {
                    ClothHairStepParams sp{}; sp.fixed_steps = 1u; sp.fixed_dt = 1.0f / 60.0f;
                    renderer.set_cloth_hair_step_params(sp);
                    STRATUM_EXPECT_TRUE(renderer.render_world(tear_w, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_tear_gpu).has_value());
                const double torn_gpu_red = mean_red_center(ppm_tear_gpu);
                tear_w.destroy_entity(te_gpu);

                // CPU Fallback live tearing
                const ecs::Entity te_cpu = make_tear_cloth(false, true, "proc://r31_tear_cpu");
                ecs::propagate_transforms(tear_w);
                for (uint32_t f = 0u; f < 10u; ++f) {
                    get_cloth_sim(*tear_w.get<ecs::ClothComponent>(te_cpu))->step(1.0f / 60.0f);
                    STRATUM_EXPECT_TRUE(renderer.render_world(tear_w, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_tear_cpu).has_value());
                const double torn_cpu_red = mean_red_center(ppm_tear_cpu);

                std::printf("  [Rank31] Live Tearing Center Red: intact=%.1f -> GPU torn=%.1f, CPU torn=%.1f\n",
                            intact_red, torn_gpu_red, torn_cpu_red);
                STRATUM_EXPECT_TRUE(intact_red > 110.0);
                STRATUM_EXPECT_TRUE(torn_gpu_red < intact_red - 25.0);
                STRATUM_EXPECT_TRUE(torn_cpu_red < intact_red - 25.0);
            }

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // --------------------------------------------------------------------
        // 2. Full Chained P3 Scene: Rank 21 Skinning + Rank 26/29 RT-DDGI
        //    + Rank 29 RT Dynamic Cloth BLAS UPDATE_KHR Refit + Rank 30 Upscaling
        //    + Rank 31 Skinned-Pin Cloth Cape & Scalp-Pin Hair
        // --------------------------------------------------------------------
        {
            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 2.3f, 5.8f},
                .rotation = make_look_at_quat({0.0f, 2.3f, 5.8f}, {0.0f, 1.3f, 0.0f})
            });
            world.add_component(cam, ecs::CameraComponent{52.0f, 0.1f, 150.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.4f, -0.95f, -0.3f},
                .color = {1.0f, 0.96f, 0.90f},
                .intensity = 3.0f,
                .cast_shadows = true
            });

            // Glossy mirror floor so Rank 29 RT reflects the live billowing cloth!
            const ecs::Entity floor_e = world.create_entity();
            world.add_component(floor_e, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_e, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_e, ecs::MaterialComponent{
                .base_color = {0.26f, 0.28f, 0.34f, 1.0f},
                .metallic = 0.45f,
                .roughness = 0.06f
            });

            // Synthesize a 3-bone Rank 21 skinned character asset (Root -> Spine -> Head)
            SkinnedMeshAsset sk_asset{};
            sk_asset.skeleton.name = "HeroRig";
            Joint j0{}; j0.name = "Root";  j0.parent_index = -1; j0.rest_pos = {0.0f, 0.0f, 0.0f};
            Joint j1{}; j1.name = "Spine"; j1.parent_index = 0;  j1.rest_pos = {0.0f, 0.8f, 0.0f};
            Joint j2{}; j2.name = "Head";  j2.parent_index = 1;  j2.rest_pos = {0.0f, 0.6f, 0.0f};
            j1.inverse_bind_matrix = Mat4::translate(Vec3(0.0f, -0.8f, 0.0f));
            j2.inverse_bind_matrix = Mat4::translate(Vec3(0.0f, -1.4f, 0.0f));
            sk_asset.skeleton.joints = {j0, j1, j2};
            sk_asset.rest_mesh = make_capsule_mesh(0.30f, 0.55f, 16u, 6u);
            sk_asset.skinned_vertices.resize(sk_asset.rest_mesh.vertices.size());
            for (size_t vi = 0u; vi < sk_asset.rest_mesh.vertices.size(); ++vi) {
                SkinnedVertex sv{};
                sv.base = sk_asset.rest_mesh.vertices[vi];
                const float vy = sv.base.pos[1];
                sv.joints[0] = (vy > 0.35f) ? 2u : ((vy > -0.1f) ? 1u : 0u);
                sv.weights[0] = 1.0f;
                sk_asset.skinned_vertices[vi] = sv;
            }
            // Add sway clip on Spine & Head
            AnimationClip clip{};
            clip.name = "IdleSway";
            clip.duration_sec = 1.0f;
            JointTrack jt{};
            jt.joint_index = 1u;
            jt.rotations = {
                {0.0f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), -0.25f)},
                {0.5f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f),  0.25f)},
                {1.0f, Quat::from_axis_angle(Vec3(0.0f, 1.0f, 0.0f), -0.25f)},
            };
            clip.tracks.push_back(jt);
            sk_asset.clips.push_back(clip);

            Renderer renderer;
            RendererConfig cfg = RendererConfig::p3_defaults();
            cfg.headless = true;
            cfg.width = 640u;
            cfg.height = 360u;
            cfg.enable_validation = true;
            cfg.enable_virtual_geometry = false;
            cfg.enable_virtual_texturing = false;
            cfg.ddgi_config.probe_count_x = 6u;
            cfg.ddgi_config.probe_count_y = 4u;
            cfg.ddgi_config.probe_count_z = 6u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            AnimationSystem anim;
            STRATUM_EXPECT_TRUE(anim.init(renderer).has_value());
            const uint64_t sk_id = anim.register_skinned_asset("proc://r31_hero_rig", std::move(sk_asset), &assets);

            const ecs::Entity hero_e = world.create_entity();
            ecs::NameComponent hnc{}; hnc.set_name("Hero");
            world.add_component(hero_e, hnc);
            world.add_component(hero_e, ecs::TransformComponent{.position = {0.0f, 0.9f, 0.0f}, .dirty = true});
            world.add_component(hero_e, ecs::MeshRendererComponent{
                .mesh_asset_id = sk_id,
                .bounds_min = {-0.5f, -0.9f, -0.5f},
                .bounds_max = { 0.5f,  0.9f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(hero_e, ecs::MaterialComponent{
                .base_color = {0.25f, 0.65f, 0.95f, 1.0f},
                .metallic = 0.3f,
                .roughness = 0.3f
            });
            world.add_component(hero_e, ecs::SkinnedMeshComponent{
                .skeleton_asset_id = sk_id,
                .active_clip_index = 0u,
                .playing = true,
                .looping = true
            });
            (void)anim.bind_entity(hero_e, sk_id);
            anim.register_with_renderer(renderer, &world);

            // Skinned-bone-attached Cape + Scalp-bone-attached Hair on Hero
            const ecs::Entity cape_e = world.create_entity();
            world.add_component(cape_e, ecs::TransformComponent{.position = {0.0f, 1.7f, -0.1f}, .dirty = true});
            ecs::ClothComponent cape_c{};
            cape_c.cols = 8u; cape_c.rows = 10u; cape_c.width = 0.65f; cape_c.bottom_width = 1.0f; cape_c.height = 1.2f;
            cape_c.pin_mode = 3u; // CapeShoulders
            cape_c.skeleton_entity_name = "Hero";
            cape_c.attach_bone_name = "Spine";
            cape_c.attach_offset = {0.0f, 0.1f, -0.1f};
            cape_c.has_body_capsule = true;
            cape_c.capsule_entity_name = "Hero";
            cape_c.capsule_a = {0.0f, -0.45f, 0.0f};
            cape_c.capsule_b = {0.0f,  0.45f, 0.0f};
            cape_c.capsule_radius = 0.34f;
            cape_c.wind_velocity = {3.2f, 0.2f, -1.8f};
            cape_c.use_gpu_compute = true;
            world.add_component(cape_e, cape_c);

            const ecs::Entity hair_e = world.create_entity();
            world.add_component(hair_e, ecs::TransformComponent{.position = {0.0f, 2.3f, 0.0f}, .dirty = true});
            ecs::HairComponent hair_c{};
            hair_c.guide_strand_count = 32u; hair_c.points_per_strand = 8u;
            hair_c.child_strands_per_guide = 4u; hair_c.spline_subdivisions = 2u;
            hair_c.skeleton_entity_name = "Hero";
            hair_c.scalp_bone_name = "Head";
            hair_c.wind_velocity = {2.5f, 0.15f, -1.0f};
            hair_c.use_gpu_compute = true;
            world.add_component(hair_e, hair_c);

            ecs::propagate_transforms(world);
            auto bone_lookup = [&](ecs::Entity sk, std::vector<Mat4>& out_m) {
                return anim.compute_entity_joint_world_matrices(sk, world, out_m);
            };
            auto bone_idx_lookup = [&](ecs::Entity sk, std::string_view jn) {
                return anim.find_entity_joint_index(sk, jn);
            };

            // Initialize cape mesh from ClothSim & register in AssetRegistry
            anim.update(world, 1.0f / 60.0f);
            step_world_cloth(world, nullptr, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), bone_lookup, bone_idx_lookup);
            step_world_hair(world, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), bone_lookup, bone_idx_lookup);
            {
                const auto* cc = world.get<ecs::ClothComponent>(cape_e);
                const ClothSim* csim = get_cloth_sim(*cc);
                STRATUM_EXPECT_TRUE(csim != nullptr && !csim->bone_pins().empty());
                const Mat4 cwm = world.get<ecs::TransformComponent>(cape_e)->world_matrix;
                const assets::MeshData cm = csim->build_render_mesh_data(cwm.inverse());
                const uint64_t cmid = assets.register_mesh("proc://r31_chained_cape", cm);
                world.add_component(cape_e, ecs::MeshRendererComponent{
                    .mesh_asset_id = cmid,
                    .bounds_min = cm.aabb_min,
                    .bounds_max = cm.aabb_max,
                    .visible = true,
                    .cast_shadows = true
                });
                world.add_component(cape_e, ecs::MaterialComponent{
                    .base_color = {0.78f, 0.12f, 0.20f, 1.0f},
                    .metallic = 0.0f,
                    .roughness = 0.68f,
                    .sheen = 0.9f
                });
            }

            uint32_t max_rt_refits = 0u;
            for (uint32_t f = 0u; f < 10u; ++f) {
                if (auto* htf = world.get<ecs::TransformComponent>(hero_e)) {
                    htf->position.x = -0.8f + 0.16f * static_cast<float>(f);
                    htf->dirty = true;
                }
                if (auto* ctf = world.get<ecs::TransformComponent>(cape_e)) {
                    ctf->position.x = -0.8f + 0.16f * static_cast<float>(f);
                    ctf->dirty = true;
                }
                ecs::propagate_transforms(world);
                anim.update(world, 1.0f / 60.0f);
                step_world_cloth(world, nullptr, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), bone_lookup, bone_idx_lookup);
                step_world_hair(world, 1.0f / 60.0f, Vec3(0.0f, -9.81f, 0.0f), bone_lookup, bone_idx_lookup);

                ClothHairStepParams sp{};
                sp.fixed_steps = 1u;
                sp.fixed_dt = 1.0f / 60.0f;
                sp.world_gravity = Vec3(0.0f, -9.81f, 0.0f);
                sp.bone_lookup = bone_lookup;
                sp.bone_index_lookup = bone_idx_lookup;
                renderer.set_cloth_hair_step_params(std::move(sp));

                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                max_rt_refits = std::max(max_rt_refits, renderer.rt_gpu_stats().blas_refits_last_frame);
            }

            FrameStats fs_chain{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());

            std::printf("  [Rank31] Chained (Skin+Cloth+Hair+RT+DDGI+Upscale): cloth_v=%u, hair_s=%u, "
                        "rt_refits=%u, rt_tlas=%u, up=%ux%u->%ux%u, ch_ms=%.3f\n",
                        fs_chain.active_cloth_vertices, fs_chain.active_hair_strands,
                        max_rt_refits, renderer.rt_gpu_stats().tlas_instances,
                        fs_chain.render_width, fs_chain.render_height, cfg.width, cfg.height,
                        static_cast<double>(fs_chain.cloth_hair_ms));

            STRATUM_EXPECT_TRUE(fs_chain.cloth_hair_active);
            STRATUM_EXPECT_TRUE(fs_chain.active_cloth_vertices > 0u);
            STRATUM_EXPECT_TRUE(fs_chain.active_hair_strands > 0u);
            STRATUM_EXPECT_TRUE(fs_chain.upscale_active);
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            const bool require_hw_rt = env_flag_enabled("STRATUM_REQUIRE_HW_RT");
            const bool has_hw_rt = renderer.context().has_acceleration_structure() &&
                                   (renderer.context().has_ray_query() ||
                                    renderer.context().has_ray_tracing_pipeline());
            if (require_hw_rt) {
                STRATUM_EXPECT_TRUE(has_hw_rt);
            }
            if (has_hw_rt) {
                STRATUM_EXPECT_TRUE(renderer.rt_gpu_stats().active);
                STRATUM_EXPECT_TRUE(max_rt_refits >= 2u); // Both skinned hero AND deformed cloth BLAS refit via UPDATE_KHR!
            } else {
                STRATUM_EXPECT_FALSE(renderer.rt_gpu_stats().active);
            }

            // 2b. Verify moving hair under Rank 30 NativeTSR Upscaling produces zero ghosting in its wake
            //     (exact hair velocity output in hair_strand.frag cleanly rejects stale TSR history!)
            {
                ecs::World tsr_w;
                const ecs::Entity tcam = tsr_w.create_entity();
                tsr_w.add_component(tcam, ecs::TransformComponent{
                    .position = {0.0f, 1.8f, 4.0f},
                    .rotation = make_look_at_quat({0.0f, 1.8f, 4.0f}, {0.0f, 1.8f, 0.0f})
                });
                tsr_w.add_component(tcam, ecs::CameraComponent{50.0f, 0.1f, 60.0f, true});
                const ecs::Entity tsun = tsr_w.create_entity();
                tsr_w.add_component(tsun, ecs::DirectionalLightComponent{
                    .direction = {-0.2f, -0.6f, -0.8f}, .color = {1.0f, 0.96f, 0.90f}, .intensity = 3.2f, .cast_shadows = false
                });
                // Dark neutral wall directly behind the hair so any TSR ghosting stands out immediately
                const ecs::Entity wall = tsr_w.create_entity();
                tsr_w.add_component(wall, ecs::TransformComponent{.position = {0.0f, 1.8f, -1.2f}, .scale = {10.0f, 6.0f, 0.2f}});
                tsr_w.add_component(wall, ecs::MeshRendererComponent{.mesh_asset_id = *cube_id, .visible = true, .cast_shadows = false});
                tsr_w.add_component(wall, ecs::MaterialComponent{.base_color = {0.03f, 0.03f, 0.04f, 1.0f}, .roughness = 0.95f});

                const ecs::Entity mh_e = tsr_w.create_entity();
                tsr_w.add_component(mh_e, ecs::TransformComponent{.position = {-0.85f, 1.9f, 0.0f}, .dirty = true});
                ecs::HairComponent mhc{};
                mhc.guide_strand_count = 40u; mhc.points_per_strand = 8u; mhc.child_strands_per_guide = 5u;
                mhc.strand_length = 0.75f; mhc.root_width = 0.035f; mhc.tip_width = 0.010f; mhc.scalp_radius = 0.28f;
                mhc.root_color = {0.95f, 0.65f, 0.12f}; mhc.tip_color = {1.0f, 0.85f, 0.35f};
                mhc.specular_intensity = 2.0f; mhc.use_gpu_compute = true; mhc.cast_shadows = false;
                (void)ensure_hair_sim(mhc, Mat4::translate(Vec3(-0.85f, 1.9f, 0.0f)));
                tsr_w.add_component(mh_e, mhc);
                ecs::propagate_transforms(tsr_w);

                // Settle TSR history at x = -0.85 for 6 frames, then sweep hair across to x = +1.05
                for (uint32_t f = 0u; f < 14u; ++f) {
                    const float x = (f < 6u) ? -0.85f : (-0.85f + 0.24f * static_cast<float>(f - 5u));
                    if (auto* tf = tsr_w.get<ecs::TransformComponent>(mh_e)) {
                        tf->position.x = x;
                        tf->dirty = true;
                    }
                    ecs::propagate_transforms(tsr_w);
                    ClothHairStepParams sp{}; sp.fixed_steps = 1u; sp.fixed_dt = 1.0f / 60.0f;
                    renderer.set_cloth_hair_step_params(sp);
                    STRATUM_EXPECT_TRUE(renderer.render_world(tsr_w, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_hair_tsr_moved).has_value());
                uint32_t uw = 0u, uh = 0u;
                const auto rgb = load_ppm_rgb(ppm_hair_tsr_moved, uw, uh);
                // Sample wake ROI on the left (where bright gold hair sat before moving right)
                double wake_r = 0.0, wake_g = 0.0, wake_b = 0.0;
                uint64_t wcnt = 0u;
                for (uint32_t y = uh / 3u; y < (uh * 2u) / 3u; ++y) {
                    for (uint32_t x = uw / 6u; x < uw / 3u; ++x) {
                        const size_t off = (static_cast<size_t>(y) * uw + x) * 3u;
                        wake_r += rgb[off + 0u]; wake_g += rgb[off + 1u]; wake_b += rgb[off + 2u];
                        ++wcnt;
                    }
                }
                const double inv = wcnt > 0u ? (1.0 / static_cast<double>(wcnt)) : 0.0;
                wake_r *= inv; wake_g *= inv; wake_b *= inv;
                std::printf("  [Rank31] Moving Hair NativeTSR Wake RGB (dark backdrop): (%.1f, %.1f, %.1f)\n",
                            wake_r, wake_g, wake_b);
                // Dark backdrop stays dark (< 65) with zero bright golden ghost trail
                STRATUM_EXPECT_TRUE(wake_r < 65.0 && wake_g < 65.0 && wake_b < 65.0);
            }

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);

            anim.detach_renderer();
            anim.shutdown();
            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank32_atmosphere_luts_volumetric_clouds_occlusion_shadows_and_chained_p3) {
    struct TmpCleanup {
        std::vector<std::filesystem::path> files;
        ~TmpCleanup() {
            std::error_code ec;
            for (const auto& f : files) std::filesystem::remove(f, ec);
        }
    } cleanup;

    const auto tmp = std::filesystem::temp_directory_path();
    const auto ppm_noon = tmp / "stratum_r32_noon.ppm";
    const auto ppm_sunset = tmp / "stratum_r32_sunset.ppm";
    const auto ppm_overcast = tmp / "stratum_r32_overcast.ppm";
    const auto ppm_sh_off = tmp / "stratum_r32_shadow_off.ppm";
    const auto ppm_sh_on = tmp / "stratum_r32_shadow_on.ppm";
    const auto ppm_clouds_only = tmp / "stratum_r32_clouds_only.ppm";
    const auto ppm_chain = tmp / "stratum_r32_chained_p3.ppm";
    cleanup.files = {ppm_noon, ppm_sunset, ppm_overcast, ppm_sh_off, ppm_sh_on, ppm_clouds_only, ppm_chain};

    auto read_ppm_rgb = [](const std::filesystem::path& p, uint32_t& out_w, uint32_t& out_h) -> std::vector<uint8_t> {
        std::ifstream ifs(p, std::ios::binary);
        std::string magic;
        uint32_t w = 0u, h = 0u, maxv = 0u;
        ifs >> magic >> w >> h >> maxv;
        ifs.get();
        if (magic != "P6" || w == 0u || h == 0u || maxv != 255u) return {};
        std::vector<uint8_t> data(static_cast<size_t>(w) * h * 3u);
        ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        out_w = w;
        out_h = h;
        return data;
    };

    auto roi_mean_rgb = [&](const std::filesystem::path& p,
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) -> Vec3 {
        uint32_t w = 0u, h = 0u;
        const auto rgb = read_ppm_rgb(p, w, h);
        if (rgb.empty() || w == 0u || h == 0u) return Vec3(0.0f);
        x1 = std::min(x1, w);
        y1 = std::min(y1, h);
        double sr = 0.0, sg = 0.0, sb = 0.0;
        uint64_t cnt = 0u;
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * 3u;
                sr += rgb[off + 0u];
                sg += rgb[off + 1u];
                sb += rgb[off + 2u];
                ++cnt;
            }
        }
        if (cnt == 0u) return Vec3(0.0f);
        const float inv = static_cast<float>(1.0 / static_cast<double>(cnt));
        return Vec3(static_cast<float>(sr) * inv, static_cast<float>(sg) * inv, static_cast<float>(sb) * inv);
    };

    auto roi_luma = [&](const std::filesystem::path& p,
                        uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) -> double {
        const Vec3 c = roi_mean_rgb(p, x0, y0, x1, y1);
        return 0.2126 * static_cast<double>(c.x) + 0.7152 * static_cast<double>(c.y) + 0.0722 * static_cast<double>(c.z);
    };

    {
        assets::AssetRegistry assets;
        auto plane_id = assets.load_mesh("proc://plane");
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(plane_id.has_value() && cube_id.has_value() && sphere_id.has_value());

        // 1. Noon vs Golden-Hour Sunset vs Overcast + Foreground Citadel Tower Depth Occlusion + Cloud Shadows
        {
            ecs::World world;
            // Camera looking slightly upward across sunlit floor + central dark Citadel tower + open sky
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 3.0f, 12.0f},
                .rotation = make_look_at_quat({0.0f, 3.0f, 12.0f}, {0.0f, 5.2f, -15.0f})
            });
            world.add_component(cam, ecs::CameraComponent{58.0f, 0.1f, 400.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {0.0f, -0.8f, -0.6f},
                .color = {1.0f, 0.98f, 0.95f},
                .intensity = 3.2f,
                .cast_shadows = true
            });

            const ecs::Entity sky_e = world.create_entity();
            world.add_component(sky_e, ecs::TransformComponent{});
            ecs::AtmosphereComponent ac{};
            ac.sun_elevation_deg = 55.0f;
            ac.sun_azimuth_deg = 180.0f; // Sun in front of camera (-Z) for golden-hour & silver-lining showcase
            ac.sun_illuminance = 18.0f;
            ac.drive_directional_sun = true;
            world.add_component(sky_e, ac);

            ecs::VolumetricCloudComponent vc{};
            vc.coverage = 0.28f; // Scattered Noon cumulus so clear blue sky dominates upper sky ROI
            vc.density = 0.045f;
            vc.shadow_strength = 0.85f;
            vc.wind_velocity = {24.0f, 0.0f, 12.0f};
            world.add_component(sky_e, vc);

            // Sunlit ground courtyard floor (bottom of frame)
            const ecs::Entity floor_e = world.create_entity();
            world.add_component(floor_e, ecs::TransformComponent{
                .position = {0.0f, 0.0f, -2.0f},
                .scale = {60.0f, 1.0f, 60.0f}
            });
            world.add_component(floor_e, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            world.add_component(floor_e, ecs::MaterialComponent{
                .base_color = {0.72f, 0.72f, 0.72f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.85f
            });

            // Foreground dark Citadel tower right in center-left blocking sky & clouds behind it
            const ecs::Entity tower_e = world.create_entity();
            world.add_component(tower_e, ecs::TransformComponent{
                .position = {-3.2f, 4.5f, 1.0f},
                .scale = {2.2f, 9.0f, 2.2f}
            });
            world.add_component(tower_e, ecs::MeshRendererComponent{
                .mesh_asset_id = *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(tower_e, ecs::MaterialComponent{
                .base_color = {0.05f, 0.05f, 0.06f, 1.0f},
                .metallic = 0.0f,
                .roughness = 0.92f
            });
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg{};
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.enable_nextgen_defaults();
            cfg.enable_taa = false;
            cfg.enable_bloom = false;
            cfg.enable_atmosphere = true;
            cfg.enable_volumetric_clouds = true;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            // 1a. Noon (55 deg) with cumulus clouds
            for (uint32_t f = 0u; f < 6u; ++f) {
                renderer.set_shader_time(static_cast<float>(f) * 0.5f);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            FrameStats fs_noon{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_noon).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_noon).has_value());
            STRATUM_EXPECT_TRUE(fs_noon.atmosphere_active);
            STRATUM_EXPECT_TRUE(fs_noon.volumetric_clouds_active);
            STRATUM_EXPECT_TRUE(renderer.atmosphere_gpu_stats().noise_generated);

            // Open right-side sky ROI (avoids foreground tower on left)
            const Vec3 noon_sky = roi_mean_rgb(ppm_noon, 180u, 8u, 310u, 70u);
            // Foreground dark tower silhouette ROI (left-center where tower overlaps sky)
            const Vec3 tower_rgb = roi_mean_rgb(ppm_noon, 86u, 36u, 114u, 96u);
            const double noon_sky_luma = 0.2126 * noon_sky.x + 0.7152 * noon_sky.y + 0.0722 * noon_sky.z;
            const double tower_luma = 0.2126 * tower_rgb.x + 0.7152 * tower_rgb.y + 0.0722 * tower_rgb.z;

            // 1b. Golden-Hour Sunset (4.0 deg, sun in front of camera at horizontal center x=160, horizon y~104)
            if (auto* a = world.get<ecs::AtmosphereComponent>(sky_e)) {
                a->sun_elevation_deg = 4.0f;
            }
            if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                v->coverage = 0.45f;
            }
            renderer.reset_atmosphere_history();
            for (uint32_t f = 0u; f < 6u; ++f) {
                renderer.set_shader_time(10.0f + static_cast<float>(f) * 0.5f);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_sunset).has_value());
            // Golden-hour sunset horizon band around the sun (clear of foreground tower at x=80..120)
            const Vec3 sunset_sky = roi_mean_rgb(ppm_sunset, 132u, 72u, 250u, 102u);

            // 1c. Overcast (coverage = 0.94 at Noon)
            if (auto* a = world.get<ecs::AtmosphereComponent>(sky_e)) {
                a->sun_elevation_deg = 55.0f;
            }
            if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                v->coverage = 0.94f;
                v->density = 0.065f;
                v->shadow_strength = 0.90f;
            }
            renderer.reset_atmosphere_history();
            for (uint32_t f = 0u; f < 6u; ++f) {
                renderer.set_shader_time(20.0f + static_cast<float>(f) * 0.5f);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_overcast).has_value());
            const Vec3 overcast_sky = roi_mean_rgb(ppm_overcast, 180u, 8u, 310u, 70u);

            // 1d. Cloud Shadow Attenuation A/B on sunlit ground (look down at sunlit floor under thick cloud deck)
            if (auto* ctf = world.get<ecs::TransformComponent>(cam)) {
                ctf->position = {0.0f, 8.0f, 10.0f};
                ctf->rotation = make_look_at_quat({0.0f, 8.0f, 10.0f}, {0.0f, 0.0f, 0.0f});
                ctf->dirty = true;
            }
            ecs::propagate_transforms(world);
            if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                v->coverage = 0.95f;
                v->density = 0.08f;
                v->shadow_strength = 0.0f;
            }
            renderer.reset_atmosphere_history();
            for (uint32_t f = 0u; f < 4u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_sh_off).has_value());

            if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                v->shadow_strength = 0.92f;
            }
            renderer.reset_atmosphere_history();
            for (uint32_t f = 0u; f < 4u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_sh_on).has_value());

            const double floor_sh_off = roi_luma(ppm_sh_off, 140u, 70u, 280u, 165u);
            const double floor_sh_on = roi_luma(ppm_sh_on, 140u, 70u, 280u, 165u);

            const double noon_rb = static_cast<double>(noon_sky.x) / std::max<double>(noon_sky.z, 1.0);
            const double sunset_rb = static_cast<double>(sunset_sky.x) / std::max<double>(sunset_sky.z, 1.0);
            const double overcast_rb = static_cast<double>(overcast_sky.x) / std::max<double>(overcast_sky.z, 1.0);
            std::printf("  [Rank32] NoonSky=(%.1f,%.1f,%.1f R/B=%.2f) SunsetSky=(%.1f,%.1f,%.1f R/B=%.2f) "
                        "Overcast=(%.1f,%.1f,%.1f R/B=%.2f) TowerLuma=%.1f vs SkyLuma=%.1f "
                        "CloudShadowFloor: off=%.1f -> on=%.1f | atmo_ms=%.3f\n",
                        noon_sky.x, noon_sky.y, noon_sky.z, noon_rb,
                        sunset_sky.x, sunset_sky.y, sunset_sky.z, sunset_rb,
                        overcast_sky.x, overcast_sky.y, overcast_sky.z, overcast_rb,
                        tower_luma, noon_sky_luma, floor_sh_off, floor_sh_on,
                        static_cast<double>(fs_noon.clouds_atmo_ms));

            // Physical Noon vs Golden-Hour Sunset chromaticity & luminance assertions
            STRATUM_EXPECT_TRUE(noon_sky.z > noon_sky.x);          // Noon sky is predominantly blue
            STRATUM_EXPECT_TRUE(sunset_rb > noon_rb * 1.45);       // Sunset sky strongly red-shifted vs Noon
            STRATUM_EXPECT_TRUE(sunset_sky.x > sunset_sky.z);      // Sunset sky R > B
            // Overcast clouds brighten/desaturate blue sky toward neutral grey-white (higher R/B than clear blue)
            STRATUM_EXPECT_TRUE(overcast_rb > noon_rb * 1.08);
            // Depth-buffer occlusion: dark foreground tower cleanly occludes bright sky/clouds behind it
            STRATUM_EXPECT_TRUE(tower_luma < noon_sky_luma * 0.45);
            // Cloud shadow map measurably attenuates sunlit ground luminance
            STRATUM_EXPECT_TRUE(floor_sh_on < floor_sh_off * 0.88);

            // 1e. Runtime Toggle (on -> off -> on) + Upscaler Quality Preset Resize with 0 Sync Hazards
            cfg.enable_atmosphere = false;
            cfg.enable_volumetric_clouds = false;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_FALSE(renderer.atmosphere_active());
            for (uint32_t f = 0u; f < 2u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }

            cfg.enable_atmosphere = true;
            cfg.enable_volumetric_clouds = true;
            cfg.enable_upscaling = true;
            cfg.upscaler_quality = UpscalerQuality::Quality;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            STRATUM_EXPECT_TRUE(renderer.atmosphere_active());
            for (uint32_t f = 0u; f < 3u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }

            cfg.upscaler_quality = UpscalerQuality::Performance;
            STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());
            for (uint32_t f = 0u; f < 3u; ++f) {
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }

            // 1f. Regression: clouds-only (enable_atmosphere=false, enable_volumetric_clouds=true)
            //     must use fallback sky (0.04,0.06,0.10) instead of pitch-black and preserve
            //     semi-transparent foreground glass in front of the volumetric clouds, plus cleanly
            //     reset cloud history across clouds_on false -> true transitions.
            {
                if (auto* ctf = world.get<ecs::TransformComponent>(cam)) {
                    ctf->position = {0.0f, 3.0f, 12.0f};
                    ctf->rotation = make_look_at_quat({0.0f, 3.0f, 12.0f}, {0.0f, 5.2f, -15.0f});
                    ctf->dirty = true;
                }
                const ecs::Entity glass_e = world.create_entity();
                world.add_component(glass_e, ecs::TransformComponent{
                    .position = {2.0f, 4.6f, 4.5f},
                    .scale = {2.4f, 2.4f, 0.12f}
                });
                world.add_component(glass_e, ecs::MeshRendererComponent{
                    .mesh_asset_id = *cube_id,
                    .bounds_min = {-0.5f, -0.5f, -0.5f},
                    .bounds_max = { 0.5f,  0.5f,  0.5f},
                    .visible = true,
                    .cast_shadows = false
                });
                ecs::MaterialComponent gmat{};
                gmat.base_color = {0.95f, 0.08f, 0.08f, 0.72f};
                gmat.roughness = 0.25f;
                gmat.emissive = 1.4f;
                gmat.alpha_mode = static_cast<uint8_t>(ecs::AlphaMode::Blend);
                world.add_component(glass_e, gmat);
                ecs::propagate_transforms(world);

                cfg.enable_upscaling = false;
                cfg.enable_atmosphere = false;
                cfg.enable_volumetric_clouds = true;
                STRATUM_EXPECT_TRUE(renderer.set_config(cfg).has_value());

                // First disable clouds for 2 frames (clouds_on=false), then re-enable to test false->true reset
                if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                    v->enabled = false;
                }
                for (uint32_t f = 0u; f < 2u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                if (auto* v = world.get<ecs::VolumetricCloudComponent>(sky_e)) {
                    v->enabled = true;
                    v->coverage = 0.50f;
                    v->density = 0.045f;
                }
                for (uint32_t f = 0u; f < 4u; ++f) {
                    STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
                }
                STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_clouds_only).has_value());

                // Clear sky/cloud ROI on upper-left away from tower & glass must be non-black (>= fallback sky)
                const Vec3 co_sky = roi_mean_rgb(ppm_clouds_only, 10u, 8u, 75u, 55u);
                const double co_sky_luma = 0.2126 * co_sky.x + 0.7152 * co_sky.y + 0.0722 * co_sky.z;
                // Red semi-transparent foreground glass pane on right-center (x~200..240, y~50..85)
                const Vec3 glass_rgb = roi_mean_rgb(ppm_clouds_only, 200u, 52u, 240u, 85u);
                std::printf("  [Rank32] CloudsOnlySky=(%.1f,%.1f,%.1f luma=%.1f) FgGlass=(%.1f,%.1f,%.1f)\n",
                            co_sky.x, co_sky.y, co_sky.z, co_sky_luma,
                            glass_rgb.x, glass_rgb.y, glass_rgb.z);
                STRATUM_EXPECT_TRUE(co_sky_luma > 35.0);
                STRATUM_EXPECT_TRUE(glass_rgb.x > glass_rgb.z * 1.35f && glass_rgb.x > 130.0f);
            }

            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }

        // 2. Full Chained P3 Pipeline: Terrain (R17) + DDGI (R26) + VGeo (R27) + VT (R28) +
        //    RT (R29) + Upscaler (R30) + Cloth/Hair (R31) + Atmosphere & Volumetric Clouds (R32)
        {
            auto td = std::make_shared<terrain::TerrainData>();
            terrain::TerrainProceduralParams tparams{};
            tparams.flat_center_radius = 6.0f;
            tparams.flat_center_blend = 4.0f;
            tparams.flat_center_height = -0.15f;
            STRATUM_EXPECT_TRUE(td->generate_procedural(33u, 33u, 48.0f, 48.0f, 5.0f, tparams).has_value());

            ecs::World world;
            const ecs::Entity cam = world.create_entity();
            world.add_component(cam, ecs::TransformComponent{
                .position = {0.0f, 3.2f, 9.5f},
                .rotation = make_look_at_quat({0.0f, 3.2f, 9.5f}, {0.0f, 2.8f, -6.0f})
            });
            world.add_component(cam, ecs::CameraComponent{56.0f, 0.1f, 300.0f, true});

            const ecs::Entity sun = world.create_entity();
            world.add_component(sun, ecs::DirectionalLightComponent{
                .direction = {-0.35f, -0.70f, -0.60f},
                .color = {1.0f, 0.97f, 0.92f},
                .intensity = 3.2f,
                .cast_shadows = true
            });

            const ecs::Entity sky_e = world.create_entity();
            world.add_component(sky_e, ecs::TransformComponent{});
            ecs::AtmosphereComponent ac{};
            ac.sun_elevation_deg = 24.0f;
            ac.sun_azimuth_deg = 165.0f;
            ac.drive_directional_sun = true;
            world.add_component(sky_e, ac);
            ecs::VolumetricCloudComponent vc{};
            vc.coverage = 0.56f;
            vc.wind_velocity = {22.0f, 0.0f, 10.0f};
            world.add_component(sky_e, vc);

            const ecs::Entity land = world.create_entity();
            world.add_component(land, ecs::TransformComponent{.position = {0.0f, 0.0f, -4.0f}});
            ecs::TerrainComponent tc{};
            tc.terrain_data = td;
            world.add_component(land, tc);

            const ecs::Entity floor_e = world.create_entity();
            world.add_component(floor_e, ecs::TransformComponent{
                .position = {0.0f, 0.0f, 0.0f},
                .scale = {14.0f, 1.0f, 14.0f}
            });
            world.add_component(floor_e, ecs::MeshRendererComponent{
                .mesh_asset_id = *plane_id,
                .bounds_min = {-0.5f, -0.05f, -0.5f},
                .bounds_max = { 0.5f,  0.05f,  0.5f},
                .visible = true,
                .cast_shadows = false
            });
            const uint64_t vt_id = assets::AssetRegistry::compute_asset_id("vt://r32_chained_stone");
            ecs::MaterialComponent fmat{};
            fmat.base_color = {0.92f, 0.92f, 0.92f, 1.0f};
            fmat.roughness = 0.25f;
            fmat.metallic = 0.15f;
            fmat.virtual_tex_id = vt_id;
            world.add_component(floor_e, fmat);

            const ecs::Entity banner = world.create_entity();
            world.add_component(banner, ecs::TransformComponent{.position = {-2.2f, 3.6f, -1.5f}});
            ecs::ClothComponent cl{};
            cl.cols = 10u; cl.rows = 14u; cl.width = 1.2f; cl.height = 2.0f;
            cl.pin_mode = 0u; cl.wind_velocity = {5.5f, 0.4f, 1.2f}; cl.use_gpu_compute = true;
            (void)physics::ensure_cloth_sim(cl, Mat4::translate(Vec3(-2.2f, 3.6f, -1.5f)));
            const physics::ClothSim* csim = physics::get_cloth_sim(cl);
            STRATUM_EXPECT_TRUE(csim != nullptr);
            const assets::MeshData cmesh = csim->build_render_mesh_data(Mat4::translate(Vec3(2.2f, -3.6f, 1.5f)));
            const uint64_t cmid = assets.register_mesh("proc://r32_banner", cmesh);
            world.add_component(banner, cl);
            world.add_component(banner, ecs::MeshRendererComponent{
                .mesh_asset_id = cmid,
                .bounds_min = cmesh.aabb_min,
                .bounds_max = cmesh.aabb_max,
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(banner, ecs::MaterialComponent{
                .base_color = {0.82f, 0.14f, 0.18f, 1.0f},
                .roughness = 0.72f
            });

            const ecs::Entity hair_e = world.create_entity();
            world.add_component(hair_e, ecs::TransformComponent{.position = {2.0f, 2.2f, -1.0f}});
            ecs::HairComponent hc{};
            hc.guide_strand_count = 24u; hc.points_per_strand = 8u; hc.child_strands_per_guide = 4u;
            hc.use_gpu_compute = true;
            (void)physics::ensure_hair_sim(hc, Mat4::translate(Vec3(2.0f, 2.2f, -1.0f)));
            world.add_component(hair_e, hc);
            ecs::propagate_transforms(world);

            Renderer renderer;
            RendererConfig cfg = RendererConfig::p3_defaults();
            cfg.headless = true;
            cfg.width = 320u;
            cfg.height = 180u;
            cfg.enable_validation = true;
            cfg.ddgi_config.probe_count_x = 6u;
            cfg.ddgi_config.probe_count_y = 4u;
            cfg.ddgi_config.probe_count_z = 6u;
            STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

            assets::ProceduralVirtualTextureSource stone_src{};
            stone_src.virtual_width = 4096u;
            stone_src.virtual_height = 4096u;
            stone_src.pattern = assets::ProceduralVtPattern::CitadelStoneRunes;
            STRATUM_EXPECT_TRUE(renderer.register_procedural_virtual_texture(vt_id, stone_src, 1.0f).has_value());

            for (uint32_t f = 0u; f < 6u; ++f) {
                // Smoothly animate sun elevation & cloud wind drift across chained P3 frames
                if (auto* a = world.get<ecs::AtmosphereComponent>(sky_e)) {
                    a->sun_elevation_deg = 22.0f + static_cast<float>(f) * 3.0f;
                }
                renderer.set_shader_time(static_cast<float>(f) * 0.4f);
                ClothHairStepParams sp{};
                sp.fixed_steps = 1u;
                sp.fixed_dt = 1.0f / 60.0f;
                renderer.set_cloth_hair_step_params(sp);
                STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            }

            FrameStats fs_chain{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs_chain).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_chain).has_value());

            std::printf("  [Rank32] Chained P3 (R17..R32): atmo=%s clouds=%s up=%ux%u->%ux%u "
                        "ddgi=%u rt=%s cloth_v=%u hair_s=%u clouds_atmo_ms=%.3f\n",
                        fs_chain.atmosphere_active ? "true" : "false",
                        fs_chain.volumetric_clouds_active ? "true" : "false",
                        fs_chain.render_width, fs_chain.render_height, cfg.width, cfg.height,
                        renderer.ddgi_gpu_stats().probe_count,
                        fs_chain.rt_active ? "true" : "false",
                        fs_chain.active_cloth_vertices, fs_chain.active_hair_strands,
                        static_cast<double>(fs_chain.clouds_atmo_ms));

            STRATUM_EXPECT_TRUE(fs_chain.atmosphere_active);
            STRATUM_EXPECT_TRUE(fs_chain.volumetric_clouds_active);
            STRATUM_EXPECT_TRUE(fs_chain.upscale_active);
            STRATUM_EXPECT_TRUE(fs_chain.cloth_hair_active);
            STRATUM_EXPECT_TRUE(renderer.ddgi_gpu_stats().probe_count > 0u);
            STRATUM_EXPECT_TRUE(roi_luma(ppm_chain, 0u, 0u, 320u, 180u) > 20.0);
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            renderer.shutdown();
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(Rank35_MultiBackendRhi_VulkanOpenGLSoftwareParityAndCrossCompile) {
    // 1. Probe live hardware backends (Vulkan 1.3/1.4 + OpenGL 4.6 EGL Blackwell + Software)
    rhi::register_gpu_rhi_backends();
    const std::vector<rhi::RhiBackendInfo> backends = rhi::enumerate_rhi_backends();
    STRATUM_EXPECT_EQ(backends.size(), 6u);
    bool vk_avail = false;
    bool gl_avail = false;
    bool sw_avail = false;
    for (const auto& b : backends) {
        if (b.kind == rhi::RhiBackendKind::Vulkan) vk_avail = b.compiled_in && b.runtime_available;
        if (b.kind == rhi::RhiBackendKind::OpenGL) gl_avail = b.compiled_in && b.runtime_available;
        if (b.kind == rhi::RhiBackendKind::Software) sw_avail = b.compiled_in && b.runtime_available;
    }
    STRATUM_EXPECT_TRUE(vk_avail);
#if defined(STRATUM_ENABLE_OPENGL)
    STRATUM_EXPECT_TRUE(gl_avail);
#else
    STRATUM_EXPECT_FALSE(gl_avail);
#endif
    STRATUM_EXPECT_TRUE(sw_avail);

    {
        TempDirGuard tmp("stratum_rank35_parity");
        assets::AssetRegistry assets;
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        auto checker_id = assets.load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(checker_id.has_value());

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 2.4f, 7.5f},
            .rotation = make_look_at_quat({0.0f, 2.4f, 7.5f}, {0.0f, 1.0f, 0.0f}),
            .dirty = true
        });
        world.add_component(cam, ecs::CameraComponent{
            .fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 150.0f, .primary = true
        });

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -1.0f, -0.35f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 3.0f,
            .cast_shadows = true
        });

        const ecs::Entity floor_e = world.create_entity();
        world.add_component(floor_e, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 0.0f}, .scale = {16.0f, 1.0f, 16.0f}, .dirty = true
        });
        world.add_component(floor_e, ecs::MeshRendererComponent{
            .mesh_asset_id = *plane_id,
            .bounds_min = {-0.5f, -0.05f, -0.5f},
            .bounds_max = { 0.5f,  0.05f,  0.5f},
            .visible = true,
            .cast_shadows = false
        });
        world.add_component(floor_e, ecs::MaterialComponent{
            .base_color = {0.36f, 0.38f, 0.42f, 1.0f}, .metallic = 0.05f, .roughness = 0.70f
        });

        // Center crimson monolith
        const ecs::Entity center_cube = world.create_entity();
        world.add_component(center_cube, ecs::TransformComponent{
            .position = {0.0f, 1.1f, 0.0f}, .scale = {1.8f, 2.2f, 1.8f}, .dirty = true
        });
        world.add_component(center_cube, ecs::MeshRendererComponent{
            .mesh_asset_id = *cube_id,
            .bounds_min = {-0.5f, -0.5f, -0.5f},
            .bounds_max = { 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(center_cube, ecs::MaterialComponent{
            .base_color = {0.92f, 0.14f, 0.12f, 1.0f}, .metallic = 0.10f, .roughness = 0.42f
        });

        // Left textured cyan pillar
        const ecs::Entity left_pillar = world.create_entity();
        world.add_component(left_pillar, ecs::TransformComponent{
            .position = {-2.8f, 1.2f, -0.4f}, .scale = {1.4f, 2.4f, 1.4f}, .dirty = true
        });
        world.add_component(left_pillar, ecs::MeshRendererComponent{
            .mesh_asset_id = *cube_id,
            .bounds_min = {-0.5f, -0.5f, -0.5f},
            .bounds_max = { 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(left_pillar, ecs::MaterialComponent{
            .base_color = {0.20f, 0.85f, 0.96f, 1.0f},
            .metallic = 0.15f,
            .roughness = 0.40f,
            .albedo_tex_id = *checker_id
        });

        // Right emerald sphere
        const ecs::Entity right_sphere = world.create_entity();
        world.add_component(right_sphere, ecs::TransformComponent{
            .position = {2.1f, 1.1f, 0.3f}, .scale = {1.8f, 1.8f, 1.8f}, .dirty = true
        });
        world.add_component(right_sphere, ecs::MeshRendererComponent{
            .mesh_asset_id = *sphere_id,
            .bounds_min = {-0.5f, -0.5f, -0.5f},
            .bounds_max = { 0.5f,  0.5f,  0.5f},
            .visible = true,
            .cast_shadows = true
        });
        world.add_component(right_sphere, ecs::MaterialComponent{
            .base_color = {0.16f, 0.88f, 0.28f, 1.0f}, .metallic = 0.12f, .roughness = 0.36f
        });

        ecs::propagate_transforms(world);

        auto render_with_backend = [&](rhi::RhiBackendKind bk,
                                       const std::filesystem::path& ppm_out,
                                       std::vector<uint8_t>& out_rgba,
                                       double& out_mean_luma,
                                       double& out_center_r,
                                       double& out_center_g,
                                       double& out_center_b,
                                       double& out_right_g,
                                       double& out_right_r) {
            Renderer renderer;
            RendererConfig rcfg{};
            rcfg.backend = bk;
            rcfg.headless = true;
            rcfg.width = 320u;
            rcfg.height = 180u;
            rcfg.enable_validation = true;
            rcfg.shadow_map_size = 512u;
            STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());
            STRATUM_EXPECT_EQ(renderer.active_backend(), bk);
            for (int f = 0; f < 2; ++f) {
                auto rres = renderer.render_world(world, assets);
                STRATUM_EXPECT_TRUE(rres.has_value());
            }
            FrameStats fs{};
            STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(fs).has_value());
            STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_out).has_value());

            uint32_t rw = 0u, rh = 0u;
            STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(out_rgba, rw, rh).has_value());
            STRATUM_EXPECT_EQ(rw, 320u);
            STRATUM_EXPECT_EQ(rh, 180u);

            auto sample_roi = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                  double& r_avg, double& g_avg, double& b_avg) {
                double rs = 0.0, gs = 0.0, bs = 0.0;
                uint64_t cnt = 0u;
                for (uint32_t y = y0; y < y1; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        const size_t idx = (static_cast<size_t>(y) * rw + x) * 4u;
                        rs += out_rgba[idx + 0u];
                        gs += out_rgba[idx + 1u];
                        bs += out_rgba[idx + 2u];
                        ++cnt;
                    }
                }
                const double inv = (cnt > 0u) ? (1.0 / static_cast<double>(cnt)) : 0.0;
                r_avg = rs * inv;
                g_avg = gs * inv;
                b_avg = bs * inv;
            };

            double fr = 0.0, fg = 0.0, fb = 0.0;
            sample_roi(0u, 0u, rw, rh, fr, fg, fb);
            out_mean_luma = 0.2126 * fr + 0.7152 * fg + 0.0722 * fb;

            // Center ROI hitting the crimson monolith (x=0 -> px ~160)
            sample_roi(148u, 78u, 172u, 102u, out_center_r, out_center_g, out_center_b);
            // Right ROI hitting the emerald sphere (x=2.1 at dist=7.2 -> px ~210)
            double rb_unused = 0.0;
            sample_roi(200u, 82u, 222u, 104u, out_right_r, out_right_g, rb_unused);

            if (bk == rhi::RhiBackendKind::Vulkan) {
                STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            }
            renderer.shutdown();
        };

        std::vector<uint8_t> rgba_vk, rgba_gl, rgba_sw;
        double luma_vk = 0.0, cr_vk = 0.0, cg_vk = 0.0, cb_vk = 0.0, rg_vk = 0.0, rr_vk = 0.0;
        double luma_gl = 0.0, cr_gl = 0.0, cg_gl = 0.0, cb_gl = 0.0, rg_gl = 0.0, rr_gl = 0.0;
        double luma_sw = 0.0, cr_sw = 0.0, cg_sw = 0.0, cb_sw = 0.0, rg_sw = 0.0, rr_sw = 0.0;

        render_with_backend(rhi::RhiBackendKind::Vulkan, tmp.path / "vk.ppm",
                            rgba_vk, luma_vk, cr_vk, cg_vk, cb_vk, rg_vk, rr_vk);
#if defined(STRATUM_ENABLE_OPENGL)
        render_with_backend(rhi::RhiBackendKind::OpenGL, tmp.path / "gl.ppm",
                            rgba_gl, luma_gl, cr_gl, cg_gl, cb_gl, rg_gl, rr_gl);
#else
        rgba_gl = rgba_vk; luma_gl = luma_vk; cr_gl = cr_vk; cb_gl = cb_vk; rg_gl = rg_vk; rr_gl = rr_vk;
        (void)cg_gl;
#endif
        render_with_backend(rhi::RhiBackendKind::Software, tmp.path / "sw.ppm",
                            rgba_sw, luma_sw, cr_sw, cg_sw, cb_sw, rg_sw, rr_sw);

        std::printf("  [Rank35] 3-Way Parity: VK(luma=%.1f red=%.0f/%.0f green=%.0f/%.0f) | "
                    "GL(luma=%.1f red=%.0f/%.0f green=%.0f/%.0f) | "
                    "SW(luma=%.1f red=%.0f/%.0f green=%.0f/%.0f)\n",
                    luma_vk, cr_vk, cb_vk, rg_vk, rr_vk,
                    luma_gl, cr_gl, cb_gl, rg_gl, rr_gl,
                    luma_sw, cr_sw, cb_sw, rg_sw, rr_sw);

        // Verify all 3 backends render valid non-blank frames with consistent framing & color dominance
        STRATUM_EXPECT_TRUE(luma_vk > 25.0 && luma_gl > 25.0 && luma_sw > 25.0);
        STRATUM_EXPECT_TRUE(cr_vk > cb_vk * 2.0 && cr_gl > cb_gl * 2.0 && cr_sw > cb_sw * 2.0);
        STRATUM_EXPECT_TRUE(rg_vk > rr_vk * 1.4 && rg_gl > rr_gl * 1.4 && rg_sw > rr_sw * 1.4);

        // Verify all 3 backends agree closely on global luminance (same PBR + shadow + ACES pipeline)
        STRATUM_EXPECT_TRUE(std::abs(luma_vk - luma_gl) < 12.0);
        STRATUM_EXPECT_TRUE(std::abs(luma_gl - luma_sw) < 12.0);

        // 2. Live repeated backend switch & re-init stress + non-Vulkan DDGI / invalidate_texture safety
        {
            Renderer switcher;
            RendererConfig scfg{};
            scfg.headless = true;
            scfg.width = 160u;
            scfg.height = 90u;
            scfg.enable_validation = true;
            scfg.enable_ddgi = true;
#if defined(STRATUM_ENABLE_OPENGL)
            const std::vector<rhi::RhiBackendKind> seq = {
                rhi::RhiBackendKind::Vulkan,
                rhi::RhiBackendKind::OpenGL,
                rhi::RhiBackendKind::Software,
                rhi::RhiBackendKind::OpenGL,
                rhi::RhiBackendKind::Vulkan
            };
#else
            const std::vector<rhi::RhiBackendKind> seq = {
                rhi::RhiBackendKind::Vulkan,
                rhi::RhiBackendKind::Software,
                rhi::RhiBackendKind::Vulkan
            };
#endif
            scfg.backend = seq[0];
            STRATUM_EXPECT_TRUE(switcher.init(scfg).has_value());
            STRATUM_EXPECT_TRUE(switcher.render_world(world, assets).has_value());
            for (size_t i = 1u; i < seq.size(); ++i) {
                scfg.backend = seq[i];
                STRATUM_EXPECT_TRUE(switcher.set_config(scfg).has_value());
                STRATUM_EXPECT_EQ(switcher.active_backend(), seq[i]);
                // Must be safe (no null deref) on non-Vulkan backends even with enable_ddgi=true
                DdgiVolumeConfig dcfg{};
                dcfg.probe_count_x = 4u;
                dcfg.probe_count_y = 2u;
                dcfg.probe_count_z = 4u;
                STRATUM_EXPECT_TRUE(switcher.set_ddgi_config(dcfg).has_value());
                switcher.invalidate_texture(*checker_id);
                STRATUM_EXPECT_TRUE(switcher.render_world(world, assets).has_value());
            }
            STRATUM_EXPECT_EQ(switcher.context().validation_error_count(), 0ULL);
            switcher.shutdown();
        }

        // 3. Test VkRhiBackend adapter directly + ShaderCrossCompiler across ALL compiled .spv shaders
        //    AND live-compile EVERY Vertex/Fragment/Compute emitted GLSL 460 Core shader on Blackwell OpenGL 4.6!
        {
            auto vk_dev = rhi::create_rhi_device(rhi::RhiBackendKind::Vulkan);
            STRATUM_EXPECT_TRUE(vk_dev.has_value());
            rhi::RhiDeviceConfig dcfg{};
            dcfg.preferred_backend = rhi::RhiBackendKind::Vulkan;
            dcfg.headless = true;
            dcfg.width = 160u;
            dcfg.height = 90u;
            dcfg.enable_validation = true;
            STRATUM_EXPECT_TRUE((*vk_dev)->init(dcfg).has_value());
            STRATUM_EXPECT_TRUE((*vk_dev)->render_world(world, assets).has_value());
            (*vk_dev)->shutdown();

#if defined(STRATUM_ENABLE_OPENGL)
            rhi::GlRhiBackend gl_compiler;
            dcfg.preferred_backend = rhi::RhiBackendKind::OpenGL;
            STRATUM_EXPECT_TRUE(gl_compiler.init(dcfg).has_value());

            std::error_code ec;
            rhi::ShaderDiscoveryOptions s_opts{};
            s_opts.fallback_dir =
                core::os_executable_path().parent_path().parent_path().parent_path() / "src" / "render" / "shaders";
            const rhi::ShaderDirResolution s_res = rhi::resolve_shader_directory(s_opts, "pbr.vert.spv");
            std::filesystem::path spv_dir = s_res.directory;
            if (spv_dir.empty()) {
                spv_dir = std::filesystem::current_path() / "build" / "src" / "render" / "shaders";
            }
            STRATUM_EXPECT_TRUE(std::filesystem::exists(spv_dir, ec));

            uint32_t spv_checked = 0u;
            uint32_t gl_compiled = 0u;
            uint32_t gl_failures = 0u;
            std::vector<std::filesystem::path> spv_files;
            for (const auto& ent : std::filesystem::directory_iterator(spv_dir, ec)) {
                if (ent.is_regular_file() && ent.path().extension() == ".spv") {
                    spv_files.push_back(ent.path());
                }
            }
            std::sort(spv_files.begin(), spv_files.end());

            for (const auto& p : spv_files) {
                auto words = rhi::ShaderCrossCompiler::load_spirv_file(p);
                STRATUM_EXPECT_TRUE(words.has_value());
                auto refl = rhi::ShaderCrossCompiler::reflect_spirv(*words);
                STRATUM_EXPECT_TRUE(refl.has_value());
                for (rhi::ShaderTargetLanguage lang : {
                         rhi::ShaderTargetLanguage::HlslSm6,
                         rhi::ShaderTargetLanguage::Msl23,
                         rhi::ShaderTargetLanguage::Wgsl}) {
                    auto other_res = rhi::ShaderCrossCompiler::transpile_from_reflection(
                        *refl, rhi::ShaderCrossOptions{lang});
                    STRATUM_EXPECT_TRUE(other_res.has_value());
                    STRATUM_EXPECT_TRUE(!other_res->source.empty());
                }
                auto glsl_res = rhi::ShaderCrossCompiler::transpile_from_reflection(
                    *refl, rhi::ShaderCrossOptions{rhi::ShaderTargetLanguage::Glsl460});
                STRATUM_EXPECT_TRUE(glsl_res.has_value());
                ++spv_checked;

                const rhi::ShaderStage st = glsl_res->reflection.stage;
                if (st == rhi::ShaderStage::Vertex ||
                    st == rhi::ShaderStage::Fragment ||
                    st == rhi::ShaderStage::Compute) {
                    auto cst = gl_compiler.verify_compile_glsl(st, glsl_res->source);
                    if (!cst) {
                        ++gl_failures;
                        std::fprintf(stderr, "GL compile check failed for %s: %s\n%s\n",
                                     p.filename().string().c_str(),
                                     cst.error().message.c_str(),
                                     glsl_res->source.c_str());
                    } else {
                        ++gl_compiled;
                    }
                }
            }
            std::printf("  [Rank35] ShaderCross all-SPV audit: reflected=%u, GL460 compiled=%u, failures=%u\n",
                        spv_checked, gl_compiled, gl_failures);
            STRATUM_EXPECT_TRUE(spv_checked >= 50u);
            STRATUM_EXPECT_TRUE(gl_compiled >= 50u);
            STRATUM_EXPECT_EQ(gl_failures, 0u);
            gl_compiler.shutdown();
#endif
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_gpu_residency_tight_budget_deferred_eviction_and_restream) {
    TempDirGuard tmp("render_rank13_residency");
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const char* req_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_requires_val = req_env != nullptr && std::string_view(req_env) == "1";
    const char* sync_env = std::getenv("STRATUM_VK_SYNC_VALIDATION");
    const bool env_requires_sync = sync_env != nullptr && std::string_view(sync_env) == "1";

    // Generate 8 distinct ~4 MiB mesh+texture asset pairs on disk (32 MiB total) + 1 pinned 1 MiB hero pair
    constexpr uint32_t kPairs = 8u;
    std::vector<std::filesystem::path> mesh_paths(kPairs);
    std::vector<std::filesystem::path> tex_paths(kPairs);

    for (uint32_t i = 0; i < kPairs; ++i) {
        mesh_paths[i] = tmp.path / ("pair_mesh_" + std::to_string(i) + ".stmesh");
        tex_paths[i] = tmp.path / ("pair_tex_" + std::to_string(i) + ".sttex");

        assets::MeshData md = assets::make_plane_mesh(2.5f, 206u); // ~2.0 MiB
        for (size_t v = 0; v < md.vertices.size(); v += 128u) {
            md.vertices[v].pos[1] += 0.02f * static_cast<float>(i);
        }
        assets::compute_mesh_bounds(md);
        STRATUM_EXPECT_TRUE(assets::save_stmesh(mesh_paths[i], md).has_value());

        assets::TextureData td{};
        td.width = 1024u;
        td.height = 512u; // Exact 2.0 MiB RGBA8
        td.mip_levels = 1u;
        td.srgb = true;
        td.format = assets::TextureFormat::RGBA8;
        td.rgba8.resize(static_cast<size_t>(td.width) * td.height * 4u);
        for (uint32_t y = 0; y < td.height; ++y) {
            for (uint32_t x = 0; x < td.width; ++x) {
                const size_t o = (static_cast<size_t>(y) * td.width + x) * 4u;
                td.rgba8[o + 0] = static_cast<uint8_t>((40u + i * 28u + (x & 63u)) & 0xFFu);
                td.rgba8[o + 1] = static_cast<uint8_t>((220u - i * 22u + (y & 63u)) & 0xFFu);
                td.rgba8[o + 2] = static_cast<uint8_t>((90u + ((x ^ y) & 127u)) & 0xFFu);
                td.rgba8[o + 3] = 255u;
            }
        }
        STRATUM_EXPECT_TRUE(assets::save_sttex(tex_paths[i], td).has_value());
    }

    const std::filesystem::path hero_tex_path = tmp.path / "pinned_hero.sttex";
    {
        assets::TextureData htd{};
        htd.width = 512u;
        htd.height = 512u; // Exact 1.0 MiB RGBA8
        htd.mip_levels = 1u;
        htd.srgb = true;
        htd.format = assets::TextureFormat::RGBA8;
        htd.rgba8.assign(512u * 512u * 4u, 220u);
        STRATUM_EXPECT_TRUE(assets::save_sttex(hero_tex_path, htd).has_value());
    }

    {
        ecs::World world;
        assets::AssetRegistry reg;

        // Configure tight 8 MiB hard budget (6 MiB soft) for BOTH CPU and GPU!
        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.cpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.gpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.gpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.max_evictions_per_frame = 4u;
        bcfg.min_frames_before_evict = 1u;
        bcfg.thrash_window_frames = 10u;
        reg.set_residency_budget(bcfg);

        auto cube_id = reg.load_mesh("proc://cube");
        auto hero_tex_id = reg.load_texture(hero_tex_path.string(), {}, true);
        STRATUM_EXPECT_TRUE(cube_id && hero_tex_id);
        reg.pin_asset(*cube_id, assets::AssetKind::Mesh);
        reg.pin_asset(*hero_tex_id, assets::AssetKind::Texture);

        // Camera + Sun + Pinned Hero entity + Streaming Cell entity
        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent cam_tf{};
        cam_tf.position = {0.0f, 3.0f, 6.5f};
        cam_tf.rotation = make_look_at_quat(cam_tf.position, {0.0f, 0.3f, 0.0f});
        world.add_component(cam, cam_tf);
        world.add_component(cam, ecs::CameraComponent{});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{});

        ecs::Entity hero = world.create_entity();
        ecs::TransformComponent htf{};
        htf.position = {-2.0f, 0.6f, 0.0f};
        world.add_component(hero, htf);
        ecs::MeshRendererComponent hmr{};
        hmr.mesh_asset_id = *cube_id;
        world.add_component(hero, hmr);
        ecs::MaterialComponent hmat{};
        hmat.albedo_tex_id = *hero_tex_id;
        world.add_component(hero, hmat);

        ecs::Entity stream_ent = world.create_entity();
        ecs::TransformComponent stf{};
        stf.position = {1.2f, 0.0f, 0.0f};
        world.add_component(stream_ent, stf);
        ecs::MeshRendererComponent smr{};
        world.add_component(stream_ent, smr);
        ecs::MaterialComponent smat{};
        world.add_component(stream_ent, smat);

        render::RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 320u;
        rcfg.height = 240u;
        rcfg.enable_bindless_textures = true;
        rcfg.enable_validation = env_requires_val;
        rcfg.enable_sync_validation = env_requires_sync;

        render::Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        // Capture baseline VRAM after first frame with just pinned hero
        ecs::propagate_transforms(world);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        render::FrameStats base_fstats{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(base_fstats).has_value());
        const uint64_t baseline_vram = renderer.vram_stats().tracked_used_bytes;

        uint64_t pair0_mesh_id = 0ULL;
        uint64_t pair0_tex_id = 0ULL;
        bool saw_deferred_pending = false;
        uint64_t peak_vram_delta = 0ULL;
        uint64_t frame_num = 1ULL;

        for (uint32_t i = 0; i < kPairs; ++i) {
            auto mid = reg.load_mesh(mesh_paths[i].string());
            auto tid = reg.load_texture(tex_paths[i].string(), {}, true);
            STRATUM_EXPECT_TRUE(mid && tid);
            if (i == 0u) {
                pair0_mesh_id = *mid;
                pair0_tex_id = *tid;
            }

            world.get<ecs::MeshRendererComponent>(stream_ent)->mesh_asset_id = *mid;
            world.get<ecs::MaterialComponent>(stream_ent)->albedo_tex_id = *tid;
            reg.touch_asset(*mid, frame_num, 2.0f, 1.0f, true, assets::AssetKind::Mesh);
            reg.touch_asset(*tid, frame_num, 2.0f, 1.0f, true, assets::AssetKind::Texture);

            // Render 3 frames per step so kMaxFramesInFlight=2 overlap & deferred evictions retire cleanly!
            for (uint32_t f = 0; f < 3u; ++f) {
                ++frame_num;
                STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
                renderer.sync_residency_gpu_usage(reg);

                std::unordered_set<uint64_t> active_meshes = {*cube_id, *mid};
                std::unordered_set<uint64_t> active_textures = {*hero_tex_id, *tid};
                const auto enf = reg.enforce_residency_budget(
                    frame_num,
                    active_meshes,
                    active_textures,
                    [&](uint64_t ev_id, assets::AssetKind ev_kind) {
                        renderer.defer_evict_asset(ev_id, ev_kind);
                    });
                if ((enf.evicted_meshes > 0u || enf.evicted_textures > 0u) &&
                    renderer.pending_deferred_eviction_count() > 0u) {
                    saw_deferred_pending = true;
                }
            }

            const assets::ResidencyStats rs = reg.residency_stats();
            STRATUM_EXPECT_TRUE(rs.cpu_used_bytes <= 8ULL * kMiB);
            STRATUM_EXPECT_TRUE(rs.gpu_used_bytes <= 8ULL * kMiB);
            STRATUM_EXPECT_NE(reg.get_mesh(*cube_id), nullptr);
            STRATUM_EXPECT_NE(reg.get_texture(*hero_tex_id), nullptr);
            STRATUM_EXPECT_TRUE(renderer.texture_bindless_slot(*hero_tex_id).has_value());

            const uint64_t cur_vram = renderer.vram_stats().tracked_used_bytes;
            if (cur_vram > baseline_vram) {
                peak_vram_delta = std::max(peak_vram_delta, cur_vram - baseline_vram);
            }
        }

        // Flush remaining frames so all deferred GPU evictions finish retiring cleanly
        for (uint32_t f = 0; f < 4u; ++f) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        }
        render::FrameStats post_ev_stats{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(post_ev_stats).has_value());
        STRATUM_EXPECT_EQ(renderer.pending_deferred_eviction_count(), 0u);
        STRATUM_EXPECT_TRUE(saw_deferred_pending);
        STRATUM_EXPECT_TRUE(reg.residency_stats().evictions_total >= 12ULL);

        // Actual Vulkan VRAM growth above baseline MUST be tightly bounded (well below the 32 MiB dataset!)
        const uint64_t final_vram_delta = (renderer.vram_stats().tracked_used_bytes > baseline_vram)
            ? (renderer.vram_stats().tracked_used_bytes - baseline_vram) : 0ULL;
        STRATUM_EXPECT_TRUE(final_vram_delta <= 12ULL * kMiB);
        STRATUM_EXPECT_TRUE(peak_vram_delta < 24ULL * kMiB);

        // Pair 0 was evicted -> seamlessly re-stream on demand, re-upload to Vulkan, and re-render to PPM!
        STRATUM_EXPECT_EQ(reg.get_mesh(pair0_mesh_id), nullptr);
        STRATUM_EXPECT_EQ(reg.get_texture(pair0_tex_id), nullptr);
        auto rm0 = reg.ensure_mesh_resident(pair0_mesh_id);
        auto rt0 = reg.ensure_texture_resident(pair0_tex_id);
        STRATUM_EXPECT_TRUE(rm0 && rt0);
        STRATUM_EXPECT_EQ(*rm0, pair0_mesh_id);
        STRATUM_EXPECT_EQ(*rt0, pair0_tex_id);
        STRATUM_EXPECT_TRUE(reg.residency_stats().reloads_total >= 2ULL);

        world.get<ecs::MeshRendererComponent>(stream_ent)->mesh_asset_id = pair0_mesh_id;
        world.get<ecs::MaterialComponent>(stream_ent)->albedo_tex_id = pair0_tex_id;
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        const auto ppm_restream = tmp.path / "rank13_restream.ppm";
        STRATUM_EXPECT_TRUE(renderer.dump_ppm(ppm_restream).has_value());
        (void)read_ppm_verify_nonuniform(ppm_restream, 320u, 240u);

        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank13_gpu_continuous_1mesh_per_frame_streaming_no_compaction_starvation) {
    TempDirGuard tmp("render_rank13_continuous");
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const char* req_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_requires_val = req_env != nullptr && std::string_view(req_env) == "1";
    const char* sync_env = std::getenv("STRATUM_VK_SYNC_VALIDATION");
    const bool env_requires_sync = sync_env != nullptr && std::string_view(sync_env) == "1";

    // Build 16 distinct ~2 MiB meshes (32 MiB total) streamed continuously at 1 mesh/frame under 8 MiB GPU budget!
    constexpr uint32_t kMeshes = 16u;
    std::vector<std::filesystem::path> mesh_paths(kMeshes);
    for (uint32_t i = 0; i < kMeshes; ++i) {
        mesh_paths[i] = tmp.path / ("cont_mesh_" + std::to_string(i) + ".stmesh");
        assets::MeshData md = assets::make_plane_mesh(2.5f, 206u); // ~2.0 MiB
        for (size_t v = 0; v < md.vertices.size(); v += 128u) {
            md.vertices[v].pos[1] += 0.015f * static_cast<float>(i);
        }
        assets::compute_mesh_bounds(md);
        STRATUM_EXPECT_TRUE(assets::save_stmesh(mesh_paths[i], md).has_value());
    }

    {
        ecs::World world;
        assets::AssetRegistry reg;

        assets::ResidencyBudgetConfig bcfg{};
        bcfg.cpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.cpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.gpu_soft_budget_bytes = 6ULL * kMiB;
        bcfg.gpu_hard_budget_bytes = 8ULL * kMiB;
        bcfg.max_evictions_per_frame = 4u;
        bcfg.min_frames_before_evict = 0u;
        reg.set_residency_budget(bcfg);

        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent cam_tf{};
        cam_tf.position = {0.0f, 3.0f, 6.5f};
        cam_tf.rotation = make_look_at_quat(cam_tf.position, {0.0f, 0.3f, 0.0f});
        world.add_component(cam, cam_tf);
        world.add_component(cam, ecs::CameraComponent{});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{});

        ecs::Entity stream_ent = world.create_entity();
        world.add_component(stream_ent, ecs::TransformComponent{});
        world.add_component(stream_ent, ecs::MeshRendererComponent{});
        world.add_component(stream_ent, ecs::MaterialComponent{});

        render::RendererConfig rcfg{};
        rcfg.headless = true;
        rcfg.width = 320u;
        rcfg.height = 240u;
        rcfg.enable_bindless_textures = true;
        rcfg.enable_validation = env_requires_val;
        rcfg.enable_sync_validation = env_requires_sync;

        render::Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());

        ecs::propagate_transforms(world);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        render::FrameStats base_fs{};
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(base_fs).has_value());
        const uint64_t baseline_vram = renderer.vram_stats().tracked_used_bytes;

        uint64_t peak_gpu_asset_bytes = 0ULL;
        uint64_t peak_vram_delta = 0ULL;
        for (uint32_t i = 0; i < kMeshes; ++i) {
            const uint64_t frame_num = static_cast<uint64_t>(i + 1u);
            auto mid = reg.load_mesh(mesh_paths[i].string());
            STRATUM_EXPECT_TRUE(mid.has_value());
            world.get<ecs::MeshRendererComponent>(stream_ent)->mesh_asset_id = *mid;
            reg.touch_asset(*mid, frame_num, 2.0f, 1.0f, true, assets::AssetKind::Mesh);

            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
            renderer.sync_residency_gpu_usage(reg);

            const std::unordered_set<uint64_t> active_meshes = {*mid};
            const std::unordered_set<uint64_t> active_tex{};
            (void)reg.enforce_residency_budget(
                frame_num,
                active_meshes,
                active_tex,
                [&](uint64_t ev_id, assets::AssetKind ev_kind) {
                    renderer.defer_evict_asset(ev_id, ev_kind);
                });

            peak_gpu_asset_bytes = std::max(peak_gpu_asset_bytes, renderer.gpu_asset_memory_bytes());
            const uint64_t cur_vram = renderer.vram_stats().tracked_used_bytes;
            if (cur_vram > baseline_vram) {
                peak_vram_delta = std::max(peak_vram_delta, cur_vram - baseline_vram);
            }
            const assets::ResidencyStats rs = reg.residency_stats();
            STRATUM_EXPECT_TRUE(rs.cpu_used_bytes <= 8ULL * kMiB);
            STRATUM_EXPECT_TRUE(rs.gpu_used_bytes <= 8ULL * kMiB);
        }

        // Compaction MUST NOT starve during 1-mesh/frame continuous streaming!
        // Peak GPU asset memory & VRAM delta MUST stay tightly bounded (far below the 32 MiB dataset!)
        STRATUM_EXPECT_TRUE(peak_gpu_asset_bytes <= 18ULL * kMiB);
        STRATUM_EXPECT_TRUE(peak_vram_delta <= 18ULL * kMiB);
        STRATUM_EXPECT_TRUE(renderer.gpu_asset_memory_bytes() <= 16ULL * kMiB);
        STRATUM_EXPECT_TRUE(reg.residency_stats().evictions_total >= 12ULL);

        // Render settle frames so deferred evictions complete naturally without wait_all
        for (uint32_t s = 0; s < 5u; ++s) {
            STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        }
        STRATUM_EXPECT_EQ(renderer.pending_deferred_eviction_count(), 0u);
        STRATUM_EXPECT_TRUE(renderer.gpu_asset_memory_bytes() <= 8ULL * kMiB);

        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }

        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank15_vulkan_pipeline_cache_cold_warm_corrupt_uuid_readonly_and_material_shader_cache) {
    struct TempCacheDirGuard {
        std::filesystem::path path;
        explicit TempCacheDirGuard(std::string_view prefix) {
            static std::atomic<uint64_t> s_seq{0u};
            path = core::os_temp_dir() /
                   (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" +
                    std::to_string(s_seq.fetch_add(1u, std::memory_order_relaxed)));
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            std::filesystem::create_directories(path, ec);
        }
        ~TempCacheDirGuard() noexcept {
            std::error_code ec;
            std::filesystem::permissions(
                path, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ec);
            std::filesystem::remove_all(path, ec);
        }
    };

    const bool env_val = std::getenv("STRATUM_REQUIRE_VK_VALIDATION") != nullptr &&
                         std::string_view(std::getenv("STRATUM_REQUIRE_VK_VALIDATION")) == "1";
    const bool env_sync = std::getenv("STRATUM_VK_SYNC_VALIDATION") != nullptr &&
                          std::string_view(std::getenv("STRATUM_VK_SYNC_VALIDATION")) == "1";

    TempCacheDirGuard tmp("stratum_rank15_gpu_cache");
    const std::filesystem::path pc_dir = tmp.path / "vk_cache";
    const std::filesystem::path sc_dir = tmp.path / "shader_cache";

    auto make_scene_and_render = [&](const std::filesystem::path& cache_dir,
                                     std::vector<uint8_t>& out_rgba,
                                     rhi::PipelineCacheStats& out_init_stats,
                                     rhi::PipelineCacheStats& out_shutdown_stats,
                                     render::FrameStats& out_frame_stats,
                                     bool expect_valid_device_cache = true) {
        ecs::World world;
        assets::AssetRegistry reg;
        auto cube_id = reg.load_mesh("proc://cube");
        STRATUM_EXPECT_TRUE(cube_id.has_value());

        ecs::Entity cam = world.create_entity();
        ecs::TransformComponent ctf{};
        ctf.position = {0.0f, 2.4f, 5.2f};
        ctf.rotation = make_look_at_quat(ctf.position, {0.0f, 0.2f, 0.0f});
        world.add_component(cam, ctf);
        world.add_component(cam, ecs::CameraComponent{});

        ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{});

        ecs::Entity box = world.create_entity();
        ecs::TransformComponent btf{};
        btf.position = {0.0f, 0.5f, 0.0f};
        world.add_component(box, btf);
        ecs::MeshRendererComponent mr{};
        mr.mesh_asset_id = *cube_id;
        world.add_component(box, mr);
        ecs::MaterialComponent mat{};
        mat.base_color = {0.25f, 0.65f, 0.90f, 1.0f};
        mat.roughness = 0.35f;
        world.add_component(box, mat);

        ecs::propagate_transforms(world);

        render::RendererConfig rcfg = render::RendererConfig::nextgen_defaults();
        rcfg.headless = true;
        rcfg.width = 256u;
        rcfg.height = 192u;
        rcfg.enable_validation = env_val;
        rcfg.enable_sync_validation = env_sync;
        rcfg.pipeline_cache_dir = cache_dir;
        rcfg.enable_pipeline_cache = true;

        render::Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(rcfg).has_value());
        if (expect_valid_device_cache) {
            STRATUM_EXPECT_NE(renderer.context().pipeline_cache(), VK_NULL_HANDLE);
        }
        out_init_stats = renderer.pipeline_cache_stats();

        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, reg).has_value());
        STRATUM_EXPECT_TRUE(renderer.flush_and_readback_stats(out_frame_stats).has_value());

        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(out_rgba, rw, rh).has_value());
        STRATUM_EXPECT_EQ(rw, 256u);
        STRATUM_EXPECT_EQ(rh, 192u);

        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }

        renderer.shutdown();
        out_shutdown_stats = renderer.pipeline_cache_stats();
    };

    // 1. Cold init -> populates VkPipelineCache and atomically saves STPC file on shutdown
    std::vector<uint8_t> cold_rgba;
    rhi::PipelineCacheStats cold_init{}, cold_shutdown{};
    render::FrameStats cold_fs{};
    make_scene_and_render(pc_dir, cold_rgba, cold_init, cold_shutdown, cold_fs);

    STRATUM_EXPECT_FALSE(cold_init.warm_loaded);
    STRATUM_EXPECT_FALSE(cold_init.corrupt_or_mismatched_rebuilt);
    STRATUM_EXPECT_FALSE(cold_init.cache_path.empty());
    STRATUM_EXPECT_FALSE(cold_fs.pipeline_cache_warm);
    STRATUM_EXPECT_TRUE(cold_shutdown.saved_on_shutdown);
    STRATUM_EXPECT_TRUE(cold_shutdown.saved_bytes > 0u);
    STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(cold_shutdown.cache_path));
    STRATUM_EXPECT_TRUE(std::filesystem::file_size(cold_shutdown.cache_path) ==
                        rhi::kPipelineCacheHeaderSize + cold_shutdown.saved_bytes);

    // 2. Warm init -> loads valid STPC cache, renders identical frame, 0 VVL+SyncVal errors
    std::vector<uint8_t> warm_rgba;
    rhi::PipelineCacheStats warm_init{}, warm_shutdown{};
    render::FrameStats warm_fs{};
    make_scene_and_render(pc_dir, warm_rgba, warm_init, warm_shutdown, warm_fs);

    STRATUM_EXPECT_TRUE(warm_init.warm_loaded);
    STRATUM_EXPECT_FALSE(warm_init.corrupt_or_mismatched_rebuilt);
    STRATUM_EXPECT_EQ(warm_init.loaded_bytes, cold_shutdown.saved_bytes);
    STRATUM_EXPECT_TRUE(warm_fs.pipeline_cache_warm);
    STRATUM_EXPECT_TRUE(warm_fs.pipeline_cache_bytes >= warm_init.loaded_bytes);
    STRATUM_EXPECT_EQ(warm_rgba.size(), cold_rgba.size());
    STRATUM_EXPECT_EQ(std::memcmp(warm_rgba.data(), cold_rgba.data(), cold_rgba.size()), 0);

    // 3a. Corrupt payload byte -> detected, discarded, rebuilt cleanly with 0 VVL+SyncVal errors
    const std::filesystem::path stpc_path(cold_shutdown.cache_path);
    {
        std::fstream fs(stpc_path, std::ios::binary | std::ios::in | std::ios::out);
        STRATUM_EXPECT_TRUE(fs.is_open());
        fs.seekg(static_cast<std::streamoff>(rhi::kPipelineCacheHeaderSize + 1u));
        char byte_val = 0;
        fs.read(&byte_val, 1);
        byte_val = static_cast<char>(byte_val ^ 0xFF);
        fs.seekp(static_cast<std::streamoff>(rhi::kPipelineCacheHeaderSize + 1u));
        fs.write(&byte_val, 1);
        fs.flush();
    }

    std::vector<uint8_t> corrupt_rgba;
    rhi::PipelineCacheStats corrupt_init{}, corrupt_shutdown{};
    render::FrameStats corrupt_fs{};
    make_scene_and_render(pc_dir, corrupt_rgba, corrupt_init, corrupt_shutdown, corrupt_fs);

    STRATUM_EXPECT_FALSE(corrupt_init.warm_loaded);
    STRATUM_EXPECT_TRUE(corrupt_init.corrupt_or_mismatched_rebuilt);
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(corrupt_init.load_status),
                      static_cast<uint32_t>(rhi::PipelineCacheValidationStatus::PayloadChecksumMismatch));
    STRATUM_EXPECT_TRUE(corrupt_shutdown.saved_on_shutdown);
    STRATUM_EXPECT_TRUE(corrupt_shutdown.saved_bytes > 0u);
    STRATUM_EXPECT_EQ(std::memcmp(corrupt_rgba.data(), cold_rgba.data(), cold_rgba.size()), 0);

    // 3b. Mismatched pipelineCacheUUID header (with recomputed valid header CRC32!) -> detected & rebuilt
    {
        std::ifstream ifs(stpc_path, std::ios::binary);
        STRATUM_EXPECT_TRUE(ifs.is_open());
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
        STRATUM_EXPECT_TRUE(raw.size() > rhi::kPipelineCacheHeaderSize);
        // Flip UUID byte at offset 24 and recompute header CRC32 at offset 60..63
        raw[24u] ^= 0x5Au;
        const uint32_t new_hcrc = rhi::compute_crc32(raw.data(), 60u);
        raw[60u] = static_cast<uint8_t>(new_hcrc & 0xFFu);
        raw[61u] = static_cast<uint8_t>((new_hcrc >> 8u) & 0xFFu);
        raw[62u] = static_cast<uint8_t>((new_hcrc >> 16u) & 0xFFu);
        raw[63u] = static_cast<uint8_t>((new_hcrc >> 24u) & 0xFFu);
        std::ofstream ofs(stpc_path, std::ios::binary | std::ios::trunc);
        STRATUM_EXPECT_TRUE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }

    std::vector<uint8_t> uuid_rgba;
    rhi::PipelineCacheStats uuid_init{}, uuid_shutdown{};
    render::FrameStats uuid_fs{};
    make_scene_and_render(pc_dir, uuid_rgba, uuid_init, uuid_shutdown, uuid_fs);

    STRATUM_EXPECT_FALSE(uuid_init.warm_loaded);
    STRATUM_EXPECT_TRUE(uuid_init.corrupt_or_mismatched_rebuilt);
    STRATUM_EXPECT_EQ(static_cast<uint32_t>(uuid_init.load_status),
                      static_cast<uint32_t>(rhi::PipelineCacheValidationStatus::UuidMismatch));
    STRATUM_EXPECT_TRUE(uuid_shutdown.saved_on_shutdown);
    STRATUM_EXPECT_EQ(std::memcmp(uuid_rgba.data(), cold_rgba.data(), cold_rgba.size()), 0);

    // 4. Read-only cache directory -> init/render/shutdown succeed gracefully with read_only_skipped == true
#if !defined(_WIN32)
    if (::geteuid() != 0) {
        const std::filesystem::path ro_dir = tmp.path / "readonly_vk_cache";
        std::error_code ec;
        std::filesystem::create_directories(ro_dir, ec);
        std::filesystem::permissions(
            ro_dir,
            std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
            std::filesystem::perm_options::replace,
            ec);

        std::vector<uint8_t> ro_rgba;
        rhi::PipelineCacheStats ro_init{}, ro_shutdown{};
        render::FrameStats ro_fs{};
        make_scene_and_render(ro_dir, ro_rgba, ro_init, ro_shutdown, ro_fs);
        STRATUM_EXPECT_FALSE(ro_init.warm_loaded);
        STRATUM_EXPECT_TRUE(ro_shutdown.read_only_skipped);
        STRATUM_EXPECT_FALSE(ro_shutdown.saved_on_shutdown);

        std::filesystem::permissions(
            ro_dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
    }
#endif

    // 5. Visual Material Graph (.stmat) ShaderCache cold miss -> warm disk hit skipping glslc!
    if (!scene::find_glslc_executable().empty()) {
        scene::MaterialGraph mg = scene::make_default_material_graph("Rank15CachedMat");
        for (scene::MaterialNode& node : mg.nodes) {
            if (node.kind == scene::MaterialNodeKind::ConstantColor) {
                node.vec4_val = {0.15f, 0.85f, 0.65f, 1.0f};
            }
        }

        scene::MaterialCompileOptions copts{};
        copts.bindless_textures = true;
        copts.nextgen_outputs = true;
        auto compiled = scene::compile_material_graph(mg, copts);
        STRATUM_EXPECT_TRUE(compiled.has_value());

        rhi::ShaderCacheConfig scfg{};
        scfg.cache_dir = sc_dir;
        scfg.enable_disk_persistence = true;

        std::vector<uint32_t> spv_cold;
        {
            rhi::ShaderCache cold_sc(scfg);
            const uint64_t glslc_before = scene::material_glslc_invocation_count();
            bool cache_hit = true;
            auto spv_res = scene::compile_material_glsl_to_spv(
                compiled->glsl_fragment_source, "rank15_mat.frag", &cold_sc, &cache_hit);
            STRATUM_EXPECT_TRUE(spv_res.has_value());
            STRATUM_EXPECT_FALSE(cache_hit);
            STRATUM_EXPECT_EQ(scene::material_glslc_invocation_count(), glslc_before + 1u);
            STRATUM_EXPECT_EQ(cold_sc.stats().misses, 1u);
            STRATUM_EXPECT_EQ(cold_sc.stats().disk_writes, 1u);
            spv_cold = std::move(*spv_res);
        }

        // Fresh ShaderCache pointing at same dir -> warm disk hit, ZERO glslc invocations!
        {
            rhi::ShaderCache warm_sc(scfg);
            const uint64_t glslc_before = scene::material_glslc_invocation_count();
            bool cache_hit = false;
            auto spv_warm = scene::compile_material_glsl_to_spv(
                compiled->glsl_fragment_source, "rank15_mat.frag", &warm_sc, &cache_hit);
            STRATUM_EXPECT_TRUE(spv_warm.has_value());
            STRATUM_EXPECT_TRUE(cache_hit);
            STRATUM_EXPECT_EQ(scene::material_glslc_invocation_count(), glslc_before);
            STRATUM_EXPECT_EQ(warm_sc.stats().hits, 1u);
            STRATUM_EXPECT_EQ(warm_sc.stats().disk_loads, 1u);
            STRATUM_EXPECT_EQ(*spv_warm, spv_cold);

            // Register cached SPIR-V into live Vulkan Renderer using VkPipelineCache
            render::RendererConfig rcfg = render::RendererConfig::nextgen_defaults();
            rcfg.headless = true;
            rcfg.width = 256u;
            rcfg.height = 192u;
            rcfg.enable_validation = env_val;
            rcfg.enable_sync_validation = env_sync;
            rcfg.pipeline_cache_dir = pc_dir;
            render::Renderer ren;
            STRATUM_EXPECT_TRUE(ren.init(rcfg).has_value());
            STRATUM_EXPECT_TRUE(ren.pipeline_cache_stats().warm_loaded);
            std::vector<uint32_t> spv_to_register = *spv_warm;
            if (!ren.bindless_textures_active()) {
                const std::string fb = scene::make_non_bindless_material_glsl(compiled->glsl_fragment_source);
                auto fb_spv = scene::compile_material_glsl_to_spv(fb, "rank15_mat_fb.frag", &warm_sc);
                STRATUM_EXPECT_TRUE(fb_spv.has_value());
                spv_to_register = std::move(*fb_spv);
            }
            STRATUM_EXPECT_TRUE(ren.register_custom_material_spv(
                compiled->graph_hash, spv_to_register, compiled->alpha_blend).has_value());
            if (ren.context().validation_enabled()) {
                STRATUM_EXPECT_EQ(ren.context().validation_error_count(), 0ULL);
                STRATUM_EXPECT_EQ(ren.context().validation_sync_error_count(), 0ULL);
            }
            ren.shutdown();
        }
    }

#if defined(STRATUM_ENABLE_OPENGL)
    // 6. GlRhiBackend + ShaderCrossCompiler ShaderCache cold miss -> warm disk hit
    {
        rhi::GlRhiBackend gl_dev;
        rhi::RhiDeviceConfig gcfg{};
        gcfg.preferred_backend = rhi::RhiBackendKind::OpenGL;
        gcfg.headless = true;
        gcfg.width = 64u;
        gcfg.height = 64u;
        if (gl_dev.init(gcfg).has_value()) {
            const std::filesystem::path spv_path = rhi::resolve_shader_directory().directory / "pbr.frag.spv";
            std::error_code ec;
            if (!spv_path.empty() && std::filesystem::is_regular_file(spv_path, ec) && !ec) {
                auto words = rhi::ShaderCrossCompiler::load_spirv_file(spv_path);
                STRATUM_EXPECT_TRUE(words.has_value());
                if (words) {
                    rhi::ShaderCacheConfig gl_scfg{};
                    gl_scfg.cache_dir = tmp.path / "gl_shader_cache";
                    gl_scfg.enable_disk_persistence = true;
                    {
                        rhi::ShaderCache cold_gl_sc(gl_scfg);
                        bool hit = true;
                        STRATUM_EXPECT_TRUE(gl_dev.verify_compile_spirv(*words, &cold_gl_sc, &hit).has_value());
                        STRATUM_EXPECT_FALSE(hit);
                        STRATUM_EXPECT_EQ(cold_gl_sc.stats().misses, 1u);
                        STRATUM_EXPECT_EQ(cold_gl_sc.stats().disk_writes, 1u);
                    }
                    {
                        rhi::ShaderCache warm_gl_sc(gl_scfg);
                        bool hit = false;
                        STRATUM_EXPECT_TRUE(gl_dev.verify_compile_spirv(*words, &warm_gl_sc, &hit).has_value());
                        STRATUM_EXPECT_TRUE(hit);
                        STRATUM_EXPECT_EQ(warm_gl_sc.stats().hits, 1u);
                        STRATUM_EXPECT_EQ(warm_gl_sc.stats().disk_loads, 1u);
                    }
                }
            }
            gl_dev.shutdown();
        }
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank16_debug_view_modes_and_gpu_debug_line_overlays) {
    const bool env_val = env_flag_enabled("STRATUM_REQUIRE_VK_VALIDATION");
    const bool env_sync = env_flag_enabled("STRATUM_VK_SYNC_VALIDATION");

    auto compute_rgba_mae = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> double {
        if (a.size() != b.size() || a.empty()) return 0.0;
        double sum = 0.0;
        const size_t px_cnt = a.size() / 4u;
        for (size_t i = 0u; i < px_cnt; ++i) {
            sum += std::abs(static_cast<double>(a[i * 4u + 0u]) - static_cast<double>(b[i * 4u + 0u]));
            sum += std::abs(static_cast<double>(a[i * 4u + 1u]) - static_cast<double>(b[i * 4u + 1u]));
            sum += std::abs(static_cast<double>(a[i * 4u + 2u]) - static_cast<double>(b[i * 4u + 2u]));
        }
        return sum / static_cast<double>(px_cnt * 3u);
    };

    auto is_non_blank_variance = [](const std::vector<uint8_t>& rgba) -> bool {
        if (rgba.size() < 16u) return false;
        uint8_t min_r = 255u, max_r = 0u, min_g = 255u, max_g = 0u, min_b = 255u, max_b = 0u;
        const size_t px_cnt = rgba.size() / 4u;
        for (size_t i = 0u; i < px_cnt; ++i) {
            min_r = std::min(min_r, rgba[i * 4u + 0u]);
            max_r = std::max(max_r, rgba[i * 4u + 0u]);
            min_g = std::min(min_g, rgba[i * 4u + 1u]);
            max_g = std::max(max_g, rgba[i * 4u + 1u]);
            min_b = std::min(min_b, rgba[i * 4u + 2u]);
            max_b = std::max(max_b, rgba[i * 4u + 2u]);
        }
        return (static_cast<int>(max_r) - static_cast<int>(min_r) > 12) ||
               (static_cast<int>(max_g) - static_cast<int>(min_g) > 12) ||
               (static_cast<int>(max_b) - static_cast<int>(min_b) > 12);
    };

    for (int pass = 0; pass < 2; ++pass) {
        const bool nextgen = (pass == 1);
        assets::AssetRegistry assets;
        const auto cube_id = assets.load_mesh("proc://cube");
        const auto sphere_id = assets.load_mesh("proc://sphere");
        const auto plane_id = assets.load_mesh("proc://plane");
        STRATUM_EXPECT_TRUE(cube_id.has_value() && sphere_id.has_value() && plane_id.has_value());

        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 2.8f, 7.2f},
            .rotation = make_look_at_quat({0.0f, 2.8f, 7.2f}, {0.0f, 0.9f, -1.0f})
        });
        world.add_component(cam, ecs::CameraComponent{55.0f, 0.1f, 200.0f, true});

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.45f, -0.95f, -0.35f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 3.2f,
            .cast_shadows = true
        });

        const ecs::Entity floor_e = world.create_entity();
        world.add_component(floor_e, ecs::TransformComponent{
            .position = {0.0f, 0.0f, -6.0f},
            .scale = {28.0f, 1.0f, 36.0f}
        });
        world.add_component(floor_e, ecs::MeshRendererComponent{
            .mesh_asset_id = *plane_id,
            .bounds_min = {-0.5f, -0.05f, -0.5f},
            .bounds_max = { 0.5f,  0.05f,  0.5f},
            .visible = true,
            .cast_shadows = false
        });
        world.add_component(floor_e, ecs::MaterialComponent{
            .base_color = {0.55f, 0.58f, 0.62f, 1.0f},
            .metallic = 0.05f,
            .roughness = 0.85f
        });

        // Overlapping multi-material objects at staggered depths for Overdraw, Cascades, Roughness, Metallic
        const Float3 positions[4] = {
            {-1.8f, 1.0f,  0.8f},
            { 0.0f, 1.1f, -0.8f},
            { 1.8f, 1.0f, -2.5f},
            { 0.0f, 1.6f, -10.5f}
        };
        const Float4 albedos[4] = {
            {0.92f, 0.20f, 0.16f, 1.0f},
            {0.94f, 0.78f, 0.22f, 1.0f},
            {0.16f, 0.78f, 0.34f, 1.0f},
            {0.22f, 0.48f, 0.96f, 1.0f}
        };
        const float metallics[4] = {0.0f, 0.95f, 0.15f, 0.85f};
        const float roughnesses[4] = {0.12f, 0.28f, 0.90f, 0.45f};
        for (int i = 0; i < 4; ++i) {
            const ecs::Entity e = world.create_entity();
            world.add_component(e, ecs::TransformComponent{
                .position = positions[i],
                .scale = {1.5f, 1.5f, 1.5f}
            });
            world.add_component(e, ecs::MeshRendererComponent{
                .mesh_asset_id = (i % 2 == 0) ? *sphere_id : *cube_id,
                .bounds_min = {-0.5f, -0.5f, -0.5f},
                .bounds_max = { 0.5f,  0.5f,  0.5f},
                .visible = true,
                .cast_shadows = true
            });
            world.add_component(e, ecs::MaterialComponent{
                .base_color = albedos[i],
                .metallic = metallics[i],
                .roughness = roughnesses[i]
            });
        }
        ecs::propagate_transforms(world);

        render::RendererConfig cfg = nextgen
            ? render::RendererConfig::nextgen_defaults()
            : render::RendererConfig{};
        cfg.headless = true;
        cfg.width = 320u;
        cfg.height = 180u;
        cfg.enable_validation = env_val;
        cfg.enable_sync_validation = env_sync;
        cfg.enable_taa = false;

        render::Renderer renderer;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        if (renderer.context().has_fill_mode_non_solid()) {
            STRATUM_EXPECT_TRUE(renderer.has_hardware_wireframe());
        }

        std::array<std::vector<uint8_t>, rhi::kDebugViewModeCount> mode_frames{};
        for (uint32_t m = 0u; m < rhi::kDebugViewModeCount; ++m) {
            const auto mode = static_cast<rhi::DebugViewMode>(m);
            renderer.set_debug_view_mode(mode);
            STRATUM_EXPECT_EQ(renderer.debug_view_mode(), mode);
            STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
            uint32_t rw = 0u, rh = 0u;
            STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(mode_frames[m], rw, rh).has_value());
            STRATUM_EXPECT_EQ(rw, 320u);
            STRATUM_EXPECT_EQ(rh, 180u);
            STRATUM_EXPECT_TRUE(is_non_blank_variance(mode_frames[m]));
            if (m > 0u) {
                const double mae = compute_rgba_mae(mode_frames[0], mode_frames[m]);
                STRATUM_EXPECT_TRUE(mae > 2.0);
            }
        }

        // Key diagnostic modes must also be visually distinct from each other
        STRATUM_EXPECT_TRUE(compute_rgba_mae(
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Normals)],
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Albedo)]) > 4.0);
        STRATUM_EXPECT_TRUE(compute_rgba_mae(
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Roughness)],
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Metallic)]) > 4.0);
        STRATUM_EXPECT_TRUE(compute_rgba_mae(
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Depth)],
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::ShadowCascades)]) > 4.0);
        STRATUM_EXPECT_TRUE(compute_rgba_mae(
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Overdraw)],
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::Wireframe)]) > 4.0);
        STRATUM_EXPECT_TRUE(compute_rgba_mae(
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::MeshletClusters)],
            mode_frames[static_cast<size_t>(rhi::DebugViewMode::DdgiProbes)]) > 4.0);

        // GPU depth-tested + X-ray DebugLine pass overlays cleanly on Lit frame
        renderer.set_debug_view_mode(rhi::DebugViewMode::Lit);
        std::vector<rhi::DebugLineVertex> depth_lines;
        std::vector<rhi::DebugLineVertex> xray_lines;
        const uint32_t col_green = rhi::pack_debug_rgba(60, 255, 110, 255);
        const uint32_t col_mag = rhi::pack_debug_rgba(255, 65, 220, 255);
        for (int i = -4; i <= 4; ++i) {
            const float x = static_cast<float>(i) * 0.6f;
            depth_lines.push_back(rhi::DebugLineVertex{x, 0.1f, -4.0f, col_green});
            depth_lines.push_back(rhi::DebugLineVertex{x, 2.4f,  2.5f, col_green});
            xray_lines.push_back(rhi::DebugLineVertex{-3.0f, 0.3f + static_cast<float>(i + 4) * 0.25f, 0.0f, col_mag});
            xray_lines.push_back(rhi::DebugLineVertex{ 3.0f, 0.3f + static_cast<float>(i + 4) * 0.25f, 0.0f, col_mag});
        }
        renderer.set_debug_lines(depth_lines, xray_lines);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, assets).has_value());
        std::vector<uint8_t> overlay_rgba;
        uint32_t ow = 0u, oh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(overlay_rgba, ow, oh).has_value());
        STRATUM_EXPECT_TRUE(compute_rgba_mae(mode_frames[0], overlay_rgba) > 1.0);

        renderer.clear_debug_lines();
        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }
        renderer.shutdown();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(rank7_nextgen_frame1_velocity_and_asset_registry_aba_reuse) {
    {
        ecs::World world;
        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 1.0f, 4.0f},
            .rotation = make_look_at_quat({0.0f, 1.0f, 4.0f}, {0.0f, 0.8f, 0.0f})
        });
        world.add_component(cam, ecs::CameraComponent{
            .fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 50.0f, .primary = true
        });

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.4f, -1.0f, -0.3f},
            .color = {1.0f, 0.96f, 0.92f},
            .intensity = 2.5f,
            .cast_shadows = true
        });

        const ecs::Entity box = world.create_entity();
        world.add_component(box, ecs::TransformComponent{
            .position = {1.1f, 0.8f, -0.6f},
            .scale = {1.2f, 1.2f, 1.2f}
        });
        world.add_component(box, ecs::MeshRendererComponent{.mesh_asset_id = 0ULL});
        world.add_component(box, ecs::MaterialComponent{
            .base_color = {0.85f, 0.35f, 0.25f, 1.0f},
            .metallic = 0.1f,
            .roughness = 0.45f
        });

        // Placement-new ABA AssetRegistry storage to verify renderer never hits stale address+rev cache
        alignas(assets::AssetRegistry) unsigned char reg_storage[sizeof(assets::AssetRegistry)];
        auto* assets_a = ::new (static_cast<void*>(reg_storage)) assets::AssetRegistry();
        auto cube_id = assets_a->load_mesh("proc://cube");
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        world.get<ecs::MeshRendererComponent>(box)->mesh_asset_id = *cube_id;
        ecs::propagate_transforms(world);

        Renderer renderer;
        RendererConfig cfg{};
        cfg.headless = true;
        cfg.width = 160u;
        cfg.height = 90u;
        cfg.enable_validation = true;
        cfg.enable_advanced_lighting = true;
        cfg.enable_taa = false;
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());

        auto measure_max_velocity_delta = [&]() -> int {
            std::vector<uint8_t> vel_rgba;
            uint32_t vw = 0u, vh = 0u;
            auto st = renderer.readback_attachment_preview_rgba8("Velocity", 160u, vel_rgba, vw, vh);
            STRATUM_EXPECT_TRUE(st.has_value());
            if (!st) return 999;
            int max_dev = 0;
            for (size_t i = 0u; i + 3u < vel_rgba.size(); i += 4u) {
                const int dr = std::abs(static_cast<int>(vel_rgba[i + 0u]) - 128);
                const int dg = std::abs(static_cast<int>(vel_rgba[i + 1u]) - 128);
                const int db = static_cast<int>(vel_rgba[i + 2u]);
                max_dev = std::max({max_dev, dr, dg, db});
            }
            return max_dev;
        };

        // Frame 1: static entity MUST have zero screen-space velocity (no zero-matrix prev_t collapse!)
        STRATUM_EXPECT_TRUE(renderer.render_world(world, *assets_a).has_value());
        const int frame1_dev = measure_max_velocity_delta();
        STRATUM_EXPECT_TRUE(frame1_dev <= 2);

        // Frame 2: translate entity significantly -> MUST emit real non-zero velocity
        world.get<ecs::TransformComponent>(box)->position.x = -0.9f;
        world.get<ecs::TransformComponent>(box)->dirty = true;
        ecs::propagate_transforms(world);
        STRATUM_EXPECT_TRUE(renderer.render_world(world, *assets_a).has_value());
        const int frame2_dev = measure_max_velocity_delta();
        STRATUM_EXPECT_TRUE(frame2_dev >= 16);

        // Frame 3: static again -> velocity returns to zero
        STRATUM_EXPECT_TRUE(renderer.render_world(world, *assets_a).has_value());
        const int frame3_dev = measure_max_velocity_delta();
        STRATUM_EXPECT_TRUE(frame3_dev <= 2);

        // ABA AssetRegistry reuse at the EXACT same address with identical mesh_revision (1 load)
        const size_t uploaded_before = renderer.uploaded_mesh_count();
        std::vector<uint8_t> frame_cube;
        uint32_t rw = 0u, rh = 0u;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(frame_cube, rw, rh).has_value());

        assets_a->~AssetRegistry();
        auto* assets_b = ::new (static_cast<void*>(reg_storage)) assets::AssetRegistry();
        auto sphere_id = assets_b->load_mesh("proc://sphere");
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_NE(*sphere_id, *cube_id);
        world.get<ecs::MeshRendererComponent>(box)->mesh_asset_id = *sphere_id;
        world.get<ecs::TransformComponent>(box)->position = {0.0f, 0.8f, 0.0f};
        world.get<ecs::TransformComponent>(box)->dirty = true;
        ecs::propagate_transforms(world);

        STRATUM_EXPECT_TRUE(renderer.render_world(world, *assets_b).has_value());
        STRATUM_EXPECT_TRUE(renderer.uploaded_mesh_count() > uploaded_before);
        std::vector<uint8_t> frame_sphere;
        STRATUM_EXPECT_TRUE(renderer.readback_ldr_rgba8(frame_sphere, rw, rh).has_value());
        STRATUM_EXPECT_EQ(frame_cube.size(), frame_sphere.size());
        double diff_sum = 0.0;
        for (size_t i = 0u; i < frame_cube.size(); i += 4u) {
            diff_sum += std::abs(static_cast<double>(frame_cube[i + 0u]) - static_cast<double>(frame_sphere[i + 0u]));
            diff_sum += std::abs(static_cast<double>(frame_cube[i + 1u]) - static_cast<double>(frame_sphere[i + 1u]));
            diff_sum += std::abs(static_cast<double>(frame_cube[i + 2u]) - static_cast<double>(frame_sphere[i + 2u]));
        }
        const double mae = frame_cube.empty() ? 0.0 : (diff_sum / static_cast<double>((frame_cube.size() / 4u) * 3u));
        STRATUM_EXPECT_TRUE(mae > 2.0);

        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }
        renderer.shutdown();

        // Post-shutdown re-init Frame 1 MUST ALSO have zero velocity!
        STRATUM_EXPECT_TRUE(renderer.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(renderer.render_world(world, *assets_b).has_value());
        const int reinit_frame1_dev = measure_max_velocity_delta();
        STRATUM_EXPECT_TRUE(reinit_frame1_dev <= 2);
        if (renderer.context().validation_enabled()) {
            STRATUM_EXPECT_EQ(renderer.context().validation_error_count(), 0ULL);
            STRATUM_EXPECT_EQ(renderer.context().validation_sync_error_count(), 0ULL);
        }
        renderer.shutdown();
        assets_b->~AssetRegistry();
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
