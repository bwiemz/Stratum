#pragma once

#include "stratum/rhi/gl_loader.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stratum::rhi {

// Live Hardware OpenGL 4.6 Core / EGL 1.5 Surfaceless RHI Backend.
// Zero link-time GL or EGL library dependencies (100% dynamic dlopen loader).
// Renders real Stratum ECS scenes (static/procedural meshes, terrain, directional shadow map,
// PBR Cook-Torrance + local lights, textures, alpha mask/blend, ACES tonemap, PPM readback).
class GlRhiBackend final : public IRhiDevice {
public:
    GlRhiBackend() = default;
    ~GlRhiBackend() override;

    GlRhiBackend(const GlRhiBackend&) = delete;
    GlRhiBackend& operator=(const GlRhiBackend&) = delete;

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::OpenGL; }
    [[nodiscard]] const RhiCapabilities& capabilities() const noexcept override { return caps_; }

    [[nodiscard]] Status init(const RhiDeviceConfig& config) override;
    void shutdown() noexcept override;
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }

    [[nodiscard]] Status resize(uint32_t width, uint32_t height) override;
    [[nodiscard]] Result<RhiFrameStats> render_world(
        const ecs::World& world,
        const assets::AssetRegistry& assets) override;
    [[nodiscard]] Status readback_rgba8(
        std::vector<uint8_t>& out_rgba8,
        uint32_t& out_width,
        uint32_t& out_height) override;
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path) override;
    [[nodiscard]] Status dump_png(const std::filesystem::path& out_path) override;

    [[nodiscard]] uint64_t allocated_bytes() const noexcept override { return tracked_cpu_bytes_; }

    void set_exposure(float exposure) noexcept { config_.exposure = exposure; }
    void set_ambient_color(Float3 ambient) noexcept { config_.ambient_color = ambient; }
    void set_bloom(bool enabled, float intensity = 0.35f) noexcept {
        config_.enable_bloom = enabled;
        config_.bloom_intensity = intensity;
    }
    void set_atmosphere_enabled(bool enabled) noexcept { config_.enable_atmosphere = enabled; }
    void set_pbr_maps_enabled(bool enabled) noexcept { config_.enable_pbr_maps = enabled; }
    void set_debug_view_mode(DebugViewMode mode) noexcept override { debug_view_mode_ = mode; }
    void set_ui_overlay(const RhiUiOverlayData* overlay) noexcept override { ui_overlay_ = overlay; }
    void set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay> skinned) noexcept override { skinned_meshes_ = skinned; }
    void set_particles(std::span<const RhiParticleBillboard> particles) noexcept override { particles_ = particles; }
    void set_cinematic_post_params(const CinematicPostParams& params) noexcept override { cinematic_post_ = params; }

    // Compiles a GLSL 460 Core shader on the live OpenGL driver to validate cross-compiled output.
    [[nodiscard]] Status verify_compile_glsl(ShaderStage stage, std::string_view glsl_source);

    // Cross-compiles SPIR-V to GLSL 460 Core via ShaderCache + ShaderCrossCompiler and validates on GL.
    [[nodiscard]] Status verify_compile_spirv(std::span<const uint32_t> spv_words,
                                              ShaderCache* cache = nullptr,
                                              bool* out_cache_hit = nullptr);

    // Invalidates cached GL mesh / texture entries after live asset reload, or evicts all
    // entries removed from AssetRegistry cleanly.
    void invalidate_mesh(uint64_t mesh_asset_id) noexcept;
    void invalidate_texture(uint64_t tex_asset_id) noexcept;
    uint32_t evict_unused_meshes(const assets::AssetRegistry& assets) noexcept;
    uint32_t evict_unused_textures(const assets::AssetRegistry& assets) noexcept;

private:
    struct GlMesh {
        gl::GLuint vao = 0u;
        gl::GLuint vbo = 0u;
        gl::GLuint ebo = 0u;
        uint32_t index_count = 0u;
        Float4 bounding_sphere{0.0f, 0.0f, 0.0f, 1.0f};
    };

    struct GlTerrainMesh {
        uint64_t revision = 0u;
        gl::GLuint vao = 0u;
        gl::GLuint vbo = 0u;
        gl::GLuint ebo = 0u;
        uint32_t index_count = 0u;
    };

    struct CachedGlLocs {
        gl::GLint shadow_light_mvp = -1;
        gl::GLint pbr_model = -1;
        gl::GLint pbr_normal_mat = -1;
        gl::GLint pbr_base_color = -1;
        gl::GLint pbr_params = -1;
        gl::GLint pbr_emissive_color = -1;
        gl::GLint pbr_tex_flags = -1;
        gl::GLint pbr_alpha_mode = -1;
        gl::GLint terrain_offset = -1;
        gl::GLint bloom_down_texel = -1;
        gl::GLint bloom_down_threshold = -1;
        gl::GLint bloom_up_texel = -1;
        gl::GLint tonemap_exposure = -1;
        gl::GLint tonemap_bloom_int = -1;
        gl::GLint tonemap_debug_mode = -1;
        gl::GLint tonemap_dof_params = -1;
        gl::GLint tonemap_fade_rgba = -1;
        gl::GLint tonemap_cine_misc = -1;
        gl::GLint particle_vp = -1;
        gl::GLint particle_cam_right = -1;
        gl::GLint particle_cam_up = -1;
        gl::GLint particle_use_tex = -1;
        gl::GLint ui_inv_viewport = -1;
    };

    [[nodiscard]] bool make_context_current() noexcept;
    [[nodiscard]] Status create_shaders();
    void destroy_shaders() noexcept;
    [[nodiscard]] Status create_framebuffers(uint32_t width, uint32_t height, uint32_t shadow_size);
    void destroy_framebuffers() noexcept;
    [[nodiscard]] Status create_default_textures();
    void destroy_cached_resources() noexcept;
    [[nodiscard]] const GlMesh* ensure_mesh(uint64_t mesh_id, const assets::AssetRegistry& assets);
    [[nodiscard]] gl::GLuint ensure_texture(uint64_t tex_id, const assets::AssetRegistry& assets, bool force_linear = false);

    RhiDeviceConfig config_{};
    RhiCapabilities caps_{};

    EglDispatchTable egl_{};
    HeadlessEglContext headless_egl_{};
    HeadlessWglContext headless_wgl_{};
    HeadlessCglContext headless_cgl_{};
    void* sdl_gl_ctx_ = nullptr;
    GlDispatchTable gl_{};

    gl::GLuint empty_vao_ = 0u;
    gl::GLuint scene_ubo_ = 0u;
    gl::GLuint default_white_tex_ = 0u;
    gl::GLuint default_normal_tex_ = 0u;
    gl::GLuint default_orm_tex_ = 0u;
    gl::GLuint default_black_tex_ = 0u;

    // Offscreen FBOs: 3-cascade CSM Shadow (GL_TEXTURE_2D_ARRAY D32F), HDR (RGBA16F + D32F),
    // 3-mip half-res Bloom (RGBA16F), LDR (RGBA8)
    static constexpr uint32_t kCsmCascades = 3u;
    static constexpr uint32_t kBloomMips = 3u;

    gl::GLuint shadow_fbo_ = 0u;
    gl::GLuint shadow_tex_ = 0u;
    uint32_t shadow_size_ = 1024u;

    gl::GLuint hdr_fbo_ = 0u;
    gl::GLuint hdr_color_tex_ = 0u;
    gl::GLuint hdr_depth_tex_ = 0u;

    gl::GLuint bloom_fbo_[kBloomMips]{0u, 0u, 0u};
    gl::GLuint bloom_tex_[kBloomMips]{0u, 0u, 0u};
    uint32_t bloom_w_[kBloomMips]{0u, 0u, 0u};
    uint32_t bloom_h_[kBloomMips]{0u, 0u, 0u};

    gl::GLuint ldr_fbo_ = 0u;
    gl::GLuint ldr_color_tex_ = 0u;

    // Shader programs + cached uniform locations (zero per-frame glGetUniformLocation!)
    gl::GLuint shadow_prog_ = 0u;
    gl::GLuint sky_prog_ = 0u;
    gl::GLuint pbr_prog_ = 0u;
    gl::GLuint terrain_prog_ = 0u;
    gl::GLuint bloom_down_prog_ = 0u;
    gl::GLuint bloom_up_prog_ = 0u;
    gl::GLuint tonemap_prog_ = 0u;
    gl::GLuint particle_prog_ = 0u;
    gl::GLuint ui_prog_ = 0u;
    CachedGlLocs locs_{};

    gl::GLuint frame_timer_query_ = 0u;

    // Dynamic GPU buffers for skinned meshes & billboard particles
    gl::GLuint skinned_vao_ = 0u;
    gl::GLuint skinned_vbo_ = 0u;
    gl::GLuint skinned_ebo_ = 0u;
    gl::GLuint particle_vao_ = 0u;
    gl::GLuint particle_vbo_ = 0u;

    // Native GPU OpenGL UI pass resources
    gl::GLuint ui_vao_ = 0u;
    gl::GLuint ui_vbo_ = 0u;
    gl::GLuint ui_ebo_ = 0u;
    gl::GLuint ui_font_tex_ = 0u;
    uint32_t ui_font_w_ = 0u;
    uint32_t ui_font_h_ = 0u;
    uint64_t ui_font_hash_ = 0ULL;
    const RhiUiOverlayData* ui_overlay_ = nullptr;
    std::span<const RhiSkinnedMeshOverlay> skinned_meshes_{};
    std::span<const RhiParticleBillboard> particles_{};
    CinematicPostParams cinematic_post_{};
    DebugViewMode debug_view_mode_ = DebugViewMode::Lit;

    std::unordered_map<uint64_t, GlMesh> meshes_;
    std::unordered_map<uint64_t, gl::GLuint> textures_;
    std::unordered_map<uint64_t, gl::GLuint> linear_textures_;
    std::unordered_map<uint64_t, GlTerrainMesh> terrains_;

    uint8_t* readback_scratch_ = nullptr;
    size_t readback_scratch_bytes_ = 0u;
    uint64_t tracked_cpu_bytes_ = 0u;
    bool initialized_ = false;
};

[[nodiscard]] RhiBackendInfo probe_opengl_backend();

} // namespace stratum::rhi
