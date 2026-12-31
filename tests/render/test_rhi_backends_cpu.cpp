#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/platform/platform_caps.hpp"
#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/rhi/metal_rhi_backend.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/test/test_harness.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::rhi;
using namespace stratum::platform;

namespace {

Quat look_at_quat(Float3 pos, Float3 target) {
    Vec3 fwd = normalize(Vec3(target) - Vec3(pos));
    Vec3 up(0.0f, 1.0f, 0.0f);
    Vec3 right = normalize(cross(fwd, up));
    Vec3 cam_up = cross(right, fwd);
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

// Helper to build minimal valid SPIR-V 1.3 binary modules for deterministic CPU-only testing.
class MiniSpvBuilder {
public:
    MiniSpvBuilder() {
        words_.push_back(ShaderCrossCompiler::kSpirvMagic);
        words_.push_back(0x00010300u); // SPIR-V 1.3
        words_.push_back(0x000D000Bu); // glslang/shaderc style generator
        words_.push_back(64u);         // id bound
        words_.push_back(0u);          // schema
    }

    void op(uint16_t opcode, std::initializer_list<uint32_t> operands) {
        const uint16_t wc = static_cast<uint16_t>(1u + operands.size());
        words_.push_back((static_cast<uint32_t>(wc) << 16u) | opcode);
        for (uint32_t w : operands) words_.push_back(w);
    }

    void op_str(uint16_t opcode, std::initializer_list<uint32_t> prefix,
                std::string_view text, std::initializer_list<uint32_t> suffix = {}) {
        const size_t str_words = (text.size() / 4u) + 1u;
        const uint16_t wc = static_cast<uint16_t>(1u + prefix.size() + str_words + suffix.size());
        words_.push_back((static_cast<uint32_t>(wc) << 16u) | opcode);
        for (uint32_t w : prefix) words_.push_back(w);
        for (size_t wi = 0u; wi < str_words; ++wi) {
            uint32_t packed = 0u;
            for (size_t b = 0u; b < 4u; ++b) {
                const size_t idx = wi * 4u + b;
                const uint8_t ch = (idx < text.size()) ? static_cast<uint8_t>(text[idx]) : 0u;
                packed |= static_cast<uint32_t>(ch) << (b * 8u);
            }
            words_.push_back(packed);
        }
        for (uint32_t w : suffix) words_.push_back(w);
    }

    [[nodiscard]] const std::vector<uint32_t>& words() const noexcept { return words_; }

private:
    std::vector<uint32_t> words_;
};

std::vector<uint32_t> make_synthetic_pbr_frag_spv() {
    MiniSpvBuilder b;
    b.op(17u, {1u}); // OpCapability Shader
    b.op_str(15u, {4u, 1u}, "main", {20u, 21u}); // OpEntryPoint Fragment %1 "main" %20 %21
    b.op_str(5u, {20u}, "in_world_pos");
    b.op_str(5u, {21u}, "out_hdr_color");
    b.op_str(5u, {22u}, "ubo");
    b.op_str(5u, {23u}, "shadow_map");
    b.op_str(5u, {24u}, "materials");
    b.op_str(5u, {25u}, "pc");
    b.op_str(5u, {14u}, "SceneUBO");
    b.op_str(6u, {14u, 0u}, "view_proj");
    b.op_str(6u, {14u, 1u}, "camera_pos");
    b.op_str(6u, {17u, 0u}, "exposure");

    // Decorations
    b.op(71u, {20u, 30u, 0u}); // Location 0
    b.op(71u, {21u, 30u, 0u}); // Location 0
    b.op(71u, {14u, 2u});      // Block
    b.op(72u, {14u, 0u, 35u, 0u});
    b.op(72u, {14u, 1u, 35u, 64u});
    b.op(71u, {22u, 34u, 0u}); // DescriptorSet 0
    b.op(71u, {22u, 33u, 0u}); // Binding 0
    b.op(71u, {23u, 34u, 0u}); // DescriptorSet 0
    b.op(71u, {23u, 33u, 4u}); // Binding 4
    b.op(71u, {16u, 2u});      // Block on SSBO
    b.op(71u, {24u, 34u, 0u}); // DescriptorSet 0
    b.op(71u, {24u, 33u, 3u}); // Binding 3
    b.op(71u, {24u, 24u});     // NonWritable (readonly)
    b.op(71u, {17u, 2u});      // Block on PushConstant
    b.op(72u, {17u, 0u, 35u, 0u});

    // Types
    b.op(22u, {10u, 32u});           // float
    b.op(23u, {11u, 10u, 3u});       // vec3
    b.op(23u, {12u, 10u, 4u});       // vec4
    b.op(24u, {13u, 12u, 4u});       // mat4
    b.op(30u, {14u, 13u, 12u});      // struct SceneUBO { mat4; vec4; }
    b.op(25u, {15u, 10u, 1u, 0u, 0u, 0u, 1u, 0u}); // OpTypeImage 2D sampled
    b.op(27u, {18u, 15u});           // OpTypeSampledImage
    b.op(29u, {19u, 12u});           // OpTypeRuntimeArray vec4
    b.op(30u, {16u, 19u});           // struct MaterialBuffer { vec4[]; }
    b.op(30u, {17u, 12u});           // struct PushConst { vec4; }

    // Pointer types & Variables
    b.op(32u, {30u, 1u, 11u});       // Input ptr vec3
    b.op(59u, {30u, 20u, 1u});
    b.op(32u, {31u, 3u, 12u});       // Output ptr vec4
    b.op(59u, {31u, 21u, 3u});
    b.op(32u, {32u, 2u, 14u});       // Uniform ptr SceneUBO
    b.op(59u, {32u, 22u, 2u});
    b.op(32u, {33u, 0u, 18u});       // UniformConstant ptr SampledImage
    b.op(59u, {33u, 23u, 0u});
    b.op(32u, {34u, 12u, 16u});      // StorageBuffer ptr MaterialBuffer
    b.op(59u, {34u, 24u, 12u});
    b.op(32u, {35u, 9u, 17u});       // PushConstant ptr PushConst
    b.op(59u, {35u, 25u, 9u});
    return b.words();
}

std::vector<uint32_t> make_synthetic_compute_spv() {
    MiniSpvBuilder b;
    b.op(17u, {1u});
    b.op_str(15u, {5u, 1u}, "main"); // GLCompute
    b.op(16u, {1u, 17u, 8u, 8u, 1u}); // LocalSize(8, 8, 1)
    b.op_str(5u, {20u}, "hdr_input");
    b.op_str(5u, {21u}, "ldr_output");
    b.op(71u, {20u, 34u, 0u});
    b.op(71u, {20u, 33u, 1u});
    b.op(71u, {21u, 34u, 0u});
    b.op(71u, {21u, 33u, 2u});
    b.op(71u, {21u, 25u}); // NonReadable (writeonly)

    b.op(22u, {10u, 32u});
    b.op(25u, {11u, 10u, 1u, 0u, 0u, 0u, 1u, 0u}); // Sampled 2D
    b.op(27u, {12u, 11u});                         // SampledImage
    b.op(25u, {13u, 10u, 1u, 0u, 0u, 0u, 2u, 4u}); // Storage 2D rgba8
    b.op(32u, {30u, 0u, 12u});
    b.op(59u, {30u, 20u, 0u});
    b.op(32u, {31u, 0u, 13u});
    b.op(59u, {31u, 21u, 0u});
    return b.words();
}

} // namespace

STRATUM_TEST(SoftwareRhiBackend_SceneRasterizationOcclusionLightingAndPpm) {
    {
        assets::AssetRegistry assets;
        auto cube_id = assets.load_mesh("proc://cube");
        auto sphere_id = assets.load_mesh("proc://sphere");
        auto plane_id = assets.load_mesh("proc://plane");
        auto tex_id = assets.load_texture("tex://checker");
        STRATUM_EXPECT_TRUE(cube_id.has_value());
        STRATUM_EXPECT_TRUE(sphere_id.has_value());
        STRATUM_EXPECT_TRUE(plane_id.has_value());
        STRATUM_EXPECT_TRUE(tex_id.has_value());

        ecs::World world;

        const ecs::Entity cam = world.create_entity();
        world.add_component(cam, ecs::TransformComponent{
            .position = {0.0f, 1.8f, 6.5f},
            .rotation = look_at_quat({0.0f, 1.8f, 6.5f}, {0.0f, 0.8f, 0.0f}),
            .dirty = true
        });
        world.add_component(cam, ecs::CameraComponent{
            .fov_y_deg = 55.0f, .near_z = 0.1f, .far_z = 120.0f, .primary = true
        });

        const ecs::Entity sun = world.create_entity();
        world.add_component(sun, ecs::DirectionalLightComponent{
            .direction = {-0.4f, -1.0f, -0.35f},
            .color = {1.0f, 0.96f, 0.90f},
            .intensity = 3.2f,
            .cast_shadows = true
        });

        const ecs::Entity pt = world.create_entity();
        world.add_component(pt, ecs::TransformComponent{.position = {2.5f, 2.5f, 2.0f}, .dirty = true});
        world.add_component(pt, ecs::PointLightComponent{
            .color = {0.3f, 0.8f, 1.0f}, .intensity = 12.0f, .range = 14.0f
        });

        const ecs::Entity floor_e = world.create_entity();
        world.add_component(floor_e, ecs::TransformComponent{
            .position = {0.0f, 0.0f, 0.0f}, .scale = {14.0f, 1.0f, 14.0f}, .dirty = true
        });
        world.add_component(floor_e, ecs::MeshRendererComponent{
            .mesh_asset_id = *plane_id, .visible = true, .cast_shadows = false
        });
        world.add_component(floor_e, ecs::MaterialComponent{
            .base_color = {0.45f, 0.45f, 0.48f, 1.0f}, .metallic = 0.0f, .roughness = 0.75f
        });

        // Foreground RED cube at z = +0.5
        const ecs::Entity red_cube = world.create_entity();
        world.add_component(red_cube, ecs::TransformComponent{
            .position = {0.0f, 1.0f, 0.5f}, .scale = {1.6f, 1.6f, 1.6f}, .dirty = true
        });
        world.add_component(red_cube, ecs::MeshRendererComponent{
            .mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true
        });
        world.add_component(red_cube, ecs::MaterialComponent{
            .base_color = {0.92f, 0.12f, 0.10f, 1.0f}, .metallic = 0.05f, .roughness = 0.45f
        });

        // Background BLUE cube directly behind red cube at z = -2.0 (must be occluded by Z-buffer!)
        const ecs::Entity blue_cube = world.create_entity();
        world.add_component(blue_cube, ecs::TransformComponent{
            .position = {0.0f, 1.0f, -2.0f}, .scale = {2.0f, 2.0f, 2.0f}, .dirty = true
        });
        world.add_component(blue_cube, ecs::MeshRendererComponent{
            .mesh_asset_id = *cube_id, .visible = true, .cast_shadows = true
        });
        world.add_component(blue_cube, ecs::MaterialComponent{
            .base_color = {0.10f, 0.25f, 0.96f, 1.0f}, .metallic = 0.05f, .roughness = 0.40f
        });

        // Textured green sphere on the right
        const ecs::Entity sphere_e = world.create_entity();
        world.add_component(sphere_e, ecs::TransformComponent{
            .position = {2.3f, 1.0f, 0.2f}, .scale = {1.3f, 1.3f, 1.3f}, .dirty = true
        });
        world.add_component(sphere_e, ecs::MeshRendererComponent{
            .mesh_asset_id = *sphere_id, .visible = true, .cast_shadows = true
        });
        world.add_component(sphere_e, ecs::MaterialComponent{
            .base_color = {0.22f, 0.88f, 0.30f, 1.0f},
            .metallic = 0.15f,
            .roughness = 0.35f,
            .albedo_tex_id = *tex_id
        });

        // Small procedural terrain ring behind the scene
        auto td = std::make_shared<terrain::TerrainData>();
        STRATUM_EXPECT_TRUE(td->create_flat(17u, 17u, 24.0f, 24.0f, -0.05f, 4.0f).has_value());
        const ecs::Entity land = world.create_entity();
        world.add_component(land, ecs::TransformComponent{.position = {0.0f, 0.0f, -14.0f}, .dirty = true});
        ecs::TerrainComponent tc{};
        tc.terrain_data = td;
        world.add_component(land, tc);

        ecs::propagate_transforms(world);

        SoftwareRhiBackend sw;
        RhiDeviceConfig cfg{};
        cfg.preferred_backend = RhiBackendKind::Software;
        cfg.headless = true;
        cfg.width = 240u;
        cfg.height = 135u;
        cfg.shadow_map_size = 256u;
        STRATUM_EXPECT_TRUE(sw.init(cfg).has_value());
        STRATUM_EXPECT_TRUE(sw.is_initialized());
        STRATUM_EXPECT_TRUE(sw.allocated_bytes() > 0u);

        auto rres = sw.render_world(world, assets);
        STRATUM_EXPECT_TRUE(rres.has_value());
        // A CPU rasterizer has no GPU time to report.
        STRATUM_EXPECT_TRUE(rres && rres->cpu_ms > 0.0f && rres->gpu_ms == 0.0f);
        STRATUM_EXPECT_TRUE(rres->visible_draws >= 4u);
        STRATUM_EXPECT_TRUE(rres->triangles_rendered >= 40u);
        STRATUM_EXPECT_TRUE(rres->shadow_draws >= 2u);

        std::vector<uint8_t> rgba_occluded;
        uint32_t out_w = 0u, out_h = 0u;
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba_occluded, out_w, out_h).has_value());
        STRATUM_EXPECT_EQ(out_w, 240u);
        STRATUM_EXPECT_EQ(out_h, 135u);

        // Center pixel must hit the foreground RED cube (R > B * 2)
        const size_t center_idx = (static_cast<size_t>(out_h / 2u) * out_w + (out_w / 2u)) * 4u;
        const uint8_t cr = rgba_occluded[center_idx + 0u];
        const uint8_t cb = rgba_occluded[center_idx + 2u];
        STRATUM_EXPECT_TRUE(cr > 90u);
        STRATUM_EXPECT_TRUE(cr > cb * 2u);

        // Hide red cube -> center pixel must now reveal the BLUE cube behind it (B > R * 2)
        world.get<ecs::MeshRendererComponent>(red_cube)->visible = false;
        STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
        std::vector<uint8_t> rgba_revealed;
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba_revealed, out_w, out_h).has_value());
        const uint8_t rr = rgba_revealed[center_idx + 0u];
        const uint8_t rb = rgba_revealed[center_idx + 2u];
        STRATUM_EXPECT_TRUE(rb > 90u);
        STRATUM_EXPECT_TRUE(rb > rr * 2u);

        // Restore red cube and verify PPM P6 output + resize
        world.get<ecs::MeshRendererComponent>(red_cube)->visible = true;
        STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());

        const std::filesystem::path ppm_path =
            core::os_temp_dir() / ("stratum_sw_rhi_" + std::to_string(core::os_pid()) + ".ppm");
        STRATUM_EXPECT_TRUE(sw.dump_ppm(ppm_path).has_value());
        {
            std::ifstream ifs(ppm_path, std::ios::binary | std::ios::ate);
            STRATUM_EXPECT_TRUE(ifs.is_open());
            const auto fsize = static_cast<size_t>(ifs.tellg());
            const std::string expected_hdr = "P6\n240 135\n255\n";
            STRATUM_EXPECT_EQ(fsize, expected_hdr.size() + 240u * 135u * 3u);
            ifs.seekg(0);
            std::string hdr(expected_hdr.size(), '\0');
            ifs.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            STRATUM_EXPECT_EQ(hdr, expected_hdr);
        }
        std::error_code ec;
        std::filesystem::remove(ppm_path, ec);

        STRATUM_EXPECT_TRUE(sw.resize(160u, 90u).has_value());
        STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba_occluded, out_w, out_h).has_value());
        STRATUM_EXPECT_EQ(out_w, 160u);
        STRATUM_EXPECT_EQ(out_h, 90u);

        // Regression test: SoftwareRhiBackend::invalidate_texture refreshes updated texture asset data
        assets::TextureData red_tex{};
        red_tex.width = 2u;
        red_tex.height = 2u;
        red_tex.srgb = true;
        red_tex.rgba8 = {
            255u, 20u, 20u, 255u,  255u, 20u, 20u, 255u,
            255u, 20u, 20u, 255u,  255u, 20u, 20u, 255u
        };
        const uint64_t dyn_tex_id = assets.register_texture("tex://sw_dyn_reload", std::move(red_tex));
        world.get<ecs::MaterialComponent>(red_cube)->base_color = {1.0f, 1.0f, 1.0f, 1.0f};
        world.get<ecs::MaterialComponent>(red_cube)->albedo_tex_id = dyn_tex_id;
        STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
        std::vector<uint8_t> rgba_tex1;
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba_tex1, out_w, out_h).has_value());
        const size_t cidx1 = (static_cast<size_t>(out_h / 2u) * out_w + (out_w / 2u)) * 4u;
        STRATUM_EXPECT_TRUE(rgba_tex1[cidx1 + 0u] > rgba_tex1[cidx1 + 2u] * 2u);

        assets::TextureData blue_tex{};
        blue_tex.width = 2u;
        blue_tex.height = 2u;
        blue_tex.srgb = true;
        blue_tex.rgba8 = {
            20u, 30u, 255u, 255u,  20u, 30u, 255u, 255u,
            20u, 30u, 255u, 255u,  20u, 30u, 255u, 255u
        };
        const uint64_t dyn_tex_id2 = assets.register_texture("tex://sw_dyn_reload", std::move(blue_tex));
        STRATUM_EXPECT_EQ(dyn_tex_id2, dyn_tex_id);
        STRATUM_EXPECT_TRUE(sw.invalidate_texture(dyn_tex_id));
        STRATUM_EXPECT_FALSE(sw.invalidate_texture(0xDEADBEEFULL));
        STRATUM_EXPECT_TRUE(sw.render_world(world, assets).has_value());
        std::vector<uint8_t> rgba_tex2;
        STRATUM_EXPECT_TRUE(sw.readback_rgba8(rgba_tex2, out_w, out_h).has_value());
        STRATUM_EXPECT_TRUE(rgba_tex2[cidx1 + 2u] > rgba_tex2[cidx1 + 0u] * 2u);

        sw.shutdown();
        STRATUM_EXPECT_EQ(sw.allocated_bytes(), 0ULL);
    }
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ShaderCrossCompiler_ReflectionAndAllFourTargetEmitters) {
    // Reject invalid SPIR-V cleanly
    const uint32_t bad_spv[5] = {0x12345678u, 0u, 0u, 0u, 0u};
    STRATUM_EXPECT_FALSE(ShaderCrossCompiler::reflect_spirv(bad_spv).has_value());

    // Synthetic PBR Fragment SPIR-V reflection + 4-target emission
    const std::vector<uint32_t> frag_spv = make_synthetic_pbr_frag_spv();
    auto frefl = ShaderCrossCompiler::reflect_spirv(frag_spv);
    STRATUM_EXPECT_TRUE(frefl.has_value());
    STRATUM_EXPECT_EQ(frefl->stage, ShaderStage::Fragment);
    STRATUM_EXPECT_EQ(frefl->entry_point, std::string("main"));
    STRATUM_EXPECT_EQ(frefl->inputs.size(), 1u);
    STRATUM_EXPECT_EQ(frefl->outputs.size(), 1u);
    STRATUM_EXPECT_EQ(frefl->bindings.size(), 3u);
    STRATUM_EXPECT_TRUE(frefl->push_constants.has_value());
    STRATUM_EXPECT_EQ(frefl->bindings[0].kind, SpirvResourceKind::UniformBuffer);
    STRATUM_EXPECT_EQ(frefl->bindings[1].kind, SpirvResourceKind::StorageBuffer);
    STRATUM_EXPECT_TRUE(frefl->bindings[1].readonly);
    STRATUM_EXPECT_EQ(frefl->bindings[2].kind, SpirvResourceKind::CombinedImageSampler);

    const ShaderTargetLanguage targets[4] = {
        ShaderTargetLanguage::Glsl460,
        ShaderTargetLanguage::HlslSm6,
        ShaderTargetLanguage::Msl23,
        ShaderTargetLanguage::Wgsl
    };
    for (ShaderTargetLanguage lang : targets) {
        ShaderCrossOptions opts{};
        opts.target = lang;
        auto res = ShaderCrossCompiler::cross_compile(frag_spv, opts);
        STRATUM_EXPECT_TRUE(res.has_value());
        STRATUM_EXPECT_EQ(res->remapped_bindings.size(), 3u);
        if (lang == ShaderTargetLanguage::Glsl460) {
            STRATUM_EXPECT_TRUE(res->source.find("#version 460 core") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("sampler2D shadow_map") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("PushConstantsBlock") != std::string::npos);
        } else if (lang == ShaderTargetLanguage::HlslSm6) {
            STRATUM_EXPECT_TRUE(res->source.find("cbuffer") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("StructuredBuffer") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("Texture2D<float4> shadow_map") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("SV_Target0") != std::string::npos);
        } else if (lang == ShaderTargetLanguage::Msl23) {
            STRATUM_EXPECT_TRUE(res->source.find("#include <metal_stdlib>") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("texture2d<float") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("[[buffer(") != std::string::npos);
        } else if (lang == ShaderTargetLanguage::Wgsl) {
            STRATUM_EXPECT_TRUE(res->source.find("@group(0) @binding(0)") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("texture_2d<f32>") != std::string::npos);
            STRATUM_EXPECT_TRUE(res->source.find("@fragment fn main") != std::string::npos);
        }
    }

    // Synthetic Compute SPIR-V
    const std::vector<uint32_t> comp_spv = make_synthetic_compute_spv();
    auto crefl = ShaderCrossCompiler::reflect_spirv(comp_spv);
    STRATUM_EXPECT_TRUE(crefl.has_value());
    STRATUM_EXPECT_EQ(crefl->stage, ShaderStage::Compute);
    STRATUM_EXPECT_EQ(crefl->local_size[0], 8u);
    STRATUM_EXPECT_EQ(crefl->local_size[1], 8u);
    STRATUM_EXPECT_EQ(crefl->local_size[2], 1u);
    STRATUM_EXPECT_EQ(crefl->bindings.size(), 2u);
    STRATUM_EXPECT_EQ(crefl->bindings[1].kind, SpirvResourceKind::StorageImage);
    auto comp_wgsl = ShaderCrossCompiler::cross_compile(comp_spv, ShaderCrossOptions{ShaderTargetLanguage::Wgsl});
    STRATUM_EXPECT_TRUE(comp_wgsl.has_value());
    STRATUM_EXPECT_TRUE(comp_wgsl->source.find("@compute @workgroup_size(8, 8, 1)") != std::string::npos);

    // Regression test: multi-set unnamed binding deduplication + r32ui storage image namespace separation
    {
        MiniSpvBuilder mb;
        mb.op(17u, {1u});
        mb.op_str(15u, {5u, 1u}, "main"); // GLCompute
        mb.op(16u, {1u, 17u, 8u, 8u, 1u});
        // Two unnamed SSBOs in different sets with same binding=0, plus an r32ui storage image + 2 samplers
        mb.op(71u, {14u, 2u});      // Block
        mb.op(71u, {20u, 34u, 0u}); // set=0, binding=0 (unnamed)
        mb.op(71u, {20u, 33u, 0u});
        mb.op(71u, {21u, 34u, 1u}); // set=1, binding=0 (unnamed)
        mb.op(71u, {21u, 33u, 0u});
        mb.op(71u, {22u, 34u, 0u}); // set=0, binding=1 sampler
        mb.op(71u, {22u, 33u, 1u});
        mb.op(71u, {23u, 34u, 0u}); // set=0, binding=2 r32ui storage image
        mb.op(71u, {23u, 33u, 2u});

        mb.op(22u, {10u, 32u});           // float
        mb.op(21u, {11u, 32u, 0u});       // uint
        mb.op(23u, {12u, 10u, 4u});       // vec4
        mb.op(29u, {13u, 12u});           // runtime array vec4
        mb.op(30u, {14u, 13u});           // struct { vec4[]; }
        mb.op(25u, {15u, 10u, 1u, 0u, 0u, 0u, 1u, 0u});  // sampled 2D float
        mb.op(27u, {16u, 15u});                          // SampledImage
        mb.op(25u, {17u, 11u, 1u, 0u, 0u, 0u, 2u, 33u}); // storage 2D uint r32ui (SpvImageFormat=33)

        mb.op(32u, {30u, 12u, 14u});
        mb.op(59u, {30u, 20u, 12u});
        mb.op(59u, {30u, 21u, 12u});
        mb.op(32u, {31u, 0u, 16u});
        mb.op(59u, {31u, 22u, 0u});
        mb.op(32u, {32u, 0u, 17u});
        mb.op(59u, {32u, 23u, 0u});

        auto mr = ShaderCrossCompiler::cross_compile(mb.words(), ShaderCrossOptions{ShaderTargetLanguage::Glsl460});
        STRATUM_EXPECT_TRUE(mr.has_value());
        STRATUM_EXPECT_TRUE(mr->source.find("set0_binding0") != std::string::npos);
        STRATUM_EXPECT_TRUE(mr->source.find("set1_binding0") != std::string::npos);
        // Storage image must use uimage2D with r32ui and independent image unit binding=0
        STRATUM_EXPECT_TRUE(mr->source.find("layout(binding = 0, r32ui) uniform uimage2D") != std::string::npos);
    }

    ShaderDiscoveryOptions shader_opts{};
#if defined(STRATUM_COMPILED_SHADERS_DIR)
    shader_opts.fallback_dir = STRATUM_COMPILED_SHADERS_DIR;
#endif
    const ShaderDirResolution shader_dir_res = resolve_shader_directory(shader_opts);
    if (!shader_dir_res.directory.empty()) {
        // When built alongside compiled Vulkan shaders, test directly against Stratum's real .spv files!
        const char* real_spvs[] = {"pbr.vert.spv", "pbr.frag.spv", "tonemap.comp.spv", "cull.comp.spv"};
        std::error_code ec;
        for (const char* fname : real_spvs) {
            const std::filesystem::path p = shader_dir_res.directory / fname;
            if (!std::filesystem::exists(p, ec)) continue;
            auto words = ShaderCrossCompiler::load_spirv_file(p);
            STRATUM_EXPECT_TRUE(words.has_value());
            auto r = ShaderCrossCompiler::reflect_spirv(*words);
            STRATUM_EXPECT_TRUE(r.has_value());
            STRATUM_EXPECT_TRUE(r->stage != ShaderStage::Unknown);
            STRATUM_EXPECT_TRUE(!r->bindings.empty());
            for (ShaderTargetLanguage lang : targets) {
                auto xc = ShaderCrossCompiler::transpile_from_reflection(*r, ShaderCrossOptions{lang});
                STRATUM_EXPECT_TRUE(xc.has_value());
                STRATUM_EXPECT_TRUE(!xc->source.empty());
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(D3d12AndMetalTranslationHelpersAndOsGuards) {
    const std::vector<uint32_t> frag_spv = make_synthetic_pbr_frag_spv();
    auto refl = ShaderCrossCompiler::reflect_spirv(frag_spv);
    STRATUM_EXPECT_TRUE(refl.has_value());

    // Direct3D 12 translation tables & plans
    STRATUM_EXPECT_EQ(to_dxgi_format(RhiPixelFormat::RGBA8_SRGB), D3d12DxgiFormat::R8G8B8A8_Unorm_Srgb);
    STRATUM_EXPECT_EQ(to_dxgi_format(RhiPixelFormat::RGBA16_FLOAT), D3d12DxgiFormat::R16G16B16A16_Float);
    STRATUM_EXPECT_EQ(to_dxgi_format(RhiPixelFormat::D32_FLOAT), D3d12DxgiFormat::D32_Float);
    STRATUM_EXPECT_EQ(to_dxgi_format(RhiPixelFormat::BC3_SRGB), D3d12DxgiFormat::BC3_Unorm_Srgb);

    auto rs = build_d3d12_root_signature_plan(*refl);
    STRATUM_EXPECT_TRUE(rs.has_value());
    STRATUM_EXPECT_TRUE(rs->valid);
    STRATUM_EXPECT_TRUE(rs->total_dwords <= D3d12RootSignaturePlan::kMaxRootSignatureDwords);
    STRATUM_EXPECT_TRUE(rs->parameters.size() == 3u); // push constants + CBV/SRV/UAV table + Sampler table

    const D3d12DescriptorHeapPlan dhp = build_d3d12_descriptor_heap_plan(*refl, 2u, 1u);
    STRATUM_EXPECT_EQ(dhp.cbv_srv_uav_count, 3u);
    STRATUM_EXPECT_EQ(dhp.sampler_count, 1u);
    STRATUM_EXPECT_EQ(dhp.rtv_count, 2u);

    const D3d12PsoDescPlan pso = build_stratum_pbr_d3d12_pso_plan(false);
    STRATUM_EXPECT_EQ(pso.vertex_stride_bytes, static_cast<uint32_t>(sizeof(assets::PackedVertex)));
    STRATUM_EXPECT_EQ(pso.input_layout.size(), 4u);
    STRATUM_EXPECT_TRUE(pso.depth_write);
    STRATUM_EXPECT_FALSE(pso.alpha_blend);

    STRATUM_EXPECT_TRUE(is_valid_d3d12_transition(
        {D3d12ResourceState::RenderTarget, D3d12ResourceState::PixelShaderResource}));
    STRATUM_EXPECT_FALSE(is_valid_d3d12_transition(
        {D3d12ResourceState::RaytracingAccelerationStructure, D3d12ResourceState::CopyDest}));

    // Metal translation tables & plans
    STRATUM_EXPECT_EQ(to_mtl_pixel_format(RhiPixelFormat::RGBA8_SRGB), MtlPixelFormat::RGBA8Unorm_sRGB);
    STRATUM_EXPECT_EQ(to_mtl_pixel_format(RhiPixelFormat::RGBA16_FLOAT), MtlPixelFormat::RGBA16Float);
    STRATUM_EXPECT_EQ(to_mtl_pixel_format(RhiPixelFormat::D32_FLOAT), MtlPixelFormat::Depth32Float);

    auto mtl_args = build_mtl_argument_binding_plan(*refl);
    STRATUM_EXPECT_TRUE(mtl_args.has_value());
    STRATUM_EXPECT_TRUE(mtl_args->valid);
    STRATUM_EXPECT_EQ(mtl_args->texture_count, 1u);
    STRATUM_EXPECT_EQ(mtl_args->sampler_count, 1u);
    STRATUM_EXPECT_TRUE(mtl_args->push_constant_buffer_index != UINT32_MAX);

    const MtlRenderPipelinePlan mtl_pipe = build_stratum_pbr_mtl_pipeline_plan(true);
    STRATUM_EXPECT_EQ(mtl_pipe.vertex_stride_bytes, static_cast<uint32_t>(sizeof(assets::PackedVertex)));
    STRATUM_EXPECT_TRUE(mtl_pipe.alpha_blend);
    STRATUM_EXPECT_FALSE(mtl_pipe.depth_write);

#if !defined(_WIN32)
    D3d12RhiBackend d3d;
    auto dst = d3d.init(RhiDeviceConfig{});
    STRATUM_EXPECT_FALSE(dst.has_value());
    STRATUM_EXPECT_EQ(dst.error().code, ErrorCode::Unsupported);
#endif
#if !defined(__APPLE__)
    MetalRhiBackend mtl;
    auto mst = mtl.init(RhiDeviceConfig{});
    STRATUM_EXPECT_FALSE(mst.has_value());
    STRATUM_EXPECT_EQ(mst.error().code, ErrorCode::Unsupported);
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(PlatformCapsAndRhiBackendRegistry) {
    const PlatformCapabilities host = query_platform_capabilities();
    STRATUM_EXPECT_TRUE(host.logical_cpu_cores >= 1u);
    STRATUM_EXPECT_TRUE(host.dpi_scale >= 0.5f && host.dpi_scale <= 4.0f);
    STRATUM_EXPECT_TRUE(!host.arch.empty());
    STRATUM_EXPECT_TRUE(!host.recommended_backend.empty());

    const PlatformCapabilities mac = query_platform_capabilities_for(PlatformTarget::MacOS);
    STRATUM_EXPECT_EQ(mac.recommended_backend, std::string("metal"));
    STRATUM_EXPECT_TRUE(platform_supports_backend(PlatformTarget::MacOS, "metal"));

    const PlatformCapabilities wasm = query_platform_capabilities_for(PlatformTarget::WebAssembly);
    STRATUM_EXPECT_TRUE(wasm.is_web);
    STRATUM_EXPECT_FALSE(wasm.supports_dynamic_libraries);
    STRATUM_EXPECT_EQ(wasm.recommended_backend, std::string("webgpu"));
    STRATUM_EXPECT_TRUE(platform_supports_backend(PlatformTarget::WebAssembly, "webgpu"));
    STRATUM_EXPECT_TRUE(platform_supports_backend(PlatformTarget::WebAssembly, "software"));

    const PlatformCapabilities android = query_platform_capabilities_for(PlatformTarget::Android);
    STRATUM_EXPECT_TRUE(android.is_mobile);
    STRATUM_EXPECT_TRUE(android.has_touch);
    STRATUM_EXPECT_EQ(android.recommended_backend, std::string("vulkan"));

    PlatformTarget parsed_pt{};
    STRATUM_EXPECT_TRUE(parse_platform_target("wasm", parsed_pt) && parsed_pt == PlatformTarget::WebAssembly);
    STRATUM_EXPECT_TRUE(parse_platform_target("macos", parsed_pt) && parsed_pt == PlatformTarget::MacOS);

    RhiBackendKind parsed_bk{};
    STRATUM_EXPECT_TRUE(parse_rhi_backend("auto", parsed_bk) && parsed_bk == RhiBackendKind::Auto);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("vulkan", parsed_bk) && parsed_bk == RhiBackendKind::Vulkan);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("opengl", parsed_bk) && parsed_bk == RhiBackendKind::OpenGL);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("d3d12", parsed_bk) && parsed_bk == RhiBackendKind::Direct3D12);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("metal", parsed_bk) && parsed_bk == RhiBackendKind::Metal);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("webgpu", parsed_bk) && parsed_bk == RhiBackendKind::WebGPU);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("wgpu", parsed_bk) && parsed_bk == RhiBackendKind::WebGPU);
    STRATUM_EXPECT_TRUE(parse_rhi_backend("software", parsed_bk) && parsed_bk == RhiBackendKind::Software);
    STRATUM_EXPECT_FALSE(parse_rhi_backend("bogus", parsed_bk));

    const std::vector<RhiBackendInfo> list = enumerate_rhi_backends();
    STRATUM_EXPECT_EQ(list.size(), 6u);
    bool found_sw = false;
    for (const auto& b : list) {
        if (b.kind == RhiBackendKind::Software) {
            found_sw = b.compiled_in && b.runtime_available;
        }
    }
    STRATUM_EXPECT_TRUE(found_sw);

    auto dev = create_rhi_device(RhiBackendKind::Software);
    STRATUM_EXPECT_TRUE(dev.has_value());
    STRATUM_EXPECT_EQ((*dev)->backend_kind(), RhiBackendKind::Software);
    dev->reset();

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_rhi_backends_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
