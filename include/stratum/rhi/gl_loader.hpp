#pragma once

#include "stratum/core/error.hpp"
#include "stratum/rhi/gl_abi.hpp"

#include <string>

namespace stratum::rhi {

struct EglDispatchTable {
    gl::PFN_eglGetError get_error = nullptr;
    gl::PFN_eglGetDisplay get_display = nullptr;
    gl::PFN_eglGetPlatformDisplay get_platform_display = nullptr;
    gl::PFN_eglGetPlatformDisplayEXT get_platform_display_ext = nullptr;
    gl::PFN_eglQueryDevicesEXT query_devices_ext = nullptr;
    gl::PFN_eglInitialize initialize = nullptr;
    gl::PFN_eglTerminate terminate = nullptr;
    gl::PFN_eglQueryString query_string = nullptr;
    gl::PFN_eglBindAPI bind_api = nullptr;
    gl::PFN_eglChooseConfig choose_config = nullptr;
    gl::PFN_eglCreateContext create_context = nullptr;
    gl::PFN_eglDestroyContext destroy_context = nullptr;
    gl::PFN_eglCreatePbufferSurface create_pbuffer_surface = nullptr;
    gl::PFN_eglDestroySurface destroy_surface = nullptr;
    gl::PFN_eglMakeCurrent make_current = nullptr;
    gl::PFN_eglGetProcAddress get_proc_address = nullptr;

    [[nodiscard]] Status load();
    [[nodiscard]] bool is_loaded() const noexcept {
        return initialize != nullptr && create_context != nullptr && make_current != nullptr;
    }
};

struct GlDispatchTable {
    gl::PFN_glGetError get_error = nullptr;
    gl::PFN_glGetString get_string = nullptr;
    gl::PFN_glGetIntegerv get_integerv = nullptr;
    gl::PFN_glViewport viewport = nullptr;
    gl::PFN_glScissor scissor = nullptr;
    gl::PFN_glClearColor clear_color = nullptr;
    gl::PFN_glClearDepth clear_depth = nullptr;
    gl::PFN_glClear clear = nullptr;
    gl::PFN_glEnable enable = nullptr;
    gl::PFN_glDisable disable = nullptr;
    gl::PFN_glDepthMask depth_mask = nullptr;
    gl::PFN_glDepthFunc depth_func = nullptr;
    gl::PFN_glCullFace cull_face = nullptr;
    gl::PFN_glFrontFace front_face = nullptr;
    gl::PFN_glBlendFunc blend_func = nullptr;
    gl::PFN_glPolygonOffset polygon_offset = nullptr;
    gl::PFN_glPixelStorei pixel_storei = nullptr;
    gl::PFN_glReadPixels read_pixels = nullptr;
    gl::PFN_glFinish finish = nullptr;
    // Timer queries (optional: without them the backend reports no GPU time)
    gl::PFN_glGenQueries gen_queries = nullptr;
    gl::PFN_glDeleteQueries delete_queries = nullptr;
    gl::PFN_glBeginQuery begin_query = nullptr;
    gl::PFN_glEndQuery end_query = nullptr;
    gl::PFN_glGetQueryObjectui64v get_query_object_ui64v = nullptr;
    gl::PFN_glDrawBuffer draw_buffer = nullptr;
    gl::PFN_glReadBuffer read_buffer = nullptr;
    gl::PFN_glDrawArrays draw_arrays = nullptr;
    gl::PFN_glDrawElements draw_elements = nullptr;

    gl::PFN_glGenVertexArrays gen_vertex_arrays = nullptr;
    gl::PFN_glDeleteVertexArrays delete_vertex_arrays = nullptr;
    gl::PFN_glBindVertexArray bind_vertex_array = nullptr;

    gl::PFN_glGenBuffers gen_buffers = nullptr;
    gl::PFN_glDeleteBuffers delete_buffers = nullptr;
    gl::PFN_glBindBuffer bind_buffer = nullptr;
    gl::PFN_glBufferData buffer_data = nullptr;
    gl::PFN_glBufferSubData buffer_sub_data = nullptr;
    gl::PFN_glBindBufferBase bind_buffer_base = nullptr;

    gl::PFN_glEnableVertexAttribArray enable_vertex_attrib_array = nullptr;
    gl::PFN_glVertexAttribPointer vertex_attrib_pointer = nullptr;
    gl::PFN_glVertexAttribIPointer vertex_attrib_i_pointer = nullptr;

    gl::PFN_glGenTextures gen_textures = nullptr;
    gl::PFN_glDeleteTextures delete_textures = nullptr;
    gl::PFN_glActiveTexture active_texture = nullptr;
    gl::PFN_glBindTexture bind_texture = nullptr;
    gl::PFN_glTexImage2D tex_image_2d = nullptr;
    gl::PFN_glTexImage3D tex_image_3d = nullptr;
    gl::PFN_glTexParameteri tex_parameteri = nullptr;
    gl::PFN_glTexParameterfv tex_parameterfv = nullptr;
    gl::PFN_glGenerateMipmap generate_mipmap = nullptr;

    gl::PFN_glGenFramebuffers gen_framebuffers = nullptr;
    gl::PFN_glDeleteFramebuffers delete_framebuffers = nullptr;
    gl::PFN_glBindFramebuffer bind_framebuffer = nullptr;
    gl::PFN_glFramebufferTexture2D framebuffer_texture_2d = nullptr;
    gl::PFN_glFramebufferTextureLayer framebuffer_texture_layer = nullptr;
    gl::PFN_glCheckFramebufferStatus check_framebuffer_status = nullptr;
    gl::PFN_glBlitFramebuffer blit_framebuffer = nullptr;

    gl::PFN_glCreateShader create_shader = nullptr;
    gl::PFN_glDeleteShader delete_shader = nullptr;
    gl::PFN_glShaderSource shader_source = nullptr;
    gl::PFN_glCompileShader compile_shader = nullptr;
    gl::PFN_glGetShaderiv get_shaderiv = nullptr;
    gl::PFN_glGetShaderInfoLog get_shader_info_log = nullptr;

    gl::PFN_glCreateProgram create_program = nullptr;
    gl::PFN_glDeleteProgram delete_program = nullptr;
    gl::PFN_glAttachShader attach_shader = nullptr;
    gl::PFN_glLinkProgram link_program = nullptr;
    gl::PFN_glGetProgramiv get_programiv = nullptr;
    gl::PFN_glGetProgramInfoLog get_program_info_log = nullptr;
    gl::PFN_glUseProgram use_program = nullptr;

    gl::PFN_glGetUniformLocation get_uniform_location = nullptr;
    gl::PFN_glGetUniformBlockIndex get_uniform_block_index = nullptr;
    gl::PFN_glUniformBlockBinding uniform_block_binding = nullptr;
    gl::PFN_glUniform1i uniform_1i = nullptr;
    gl::PFN_glUniform1f uniform_1f = nullptr;
    gl::PFN_glUniform2f uniform_2f = nullptr;
    gl::PFN_glUniform3f uniform_3f = nullptr;
    gl::PFN_glUniform4f uniform_4f = nullptr;
    gl::PFN_glUniform4i uniform_4i = nullptr;
    gl::PFN_glUniformMatrix4fv uniform_matrix4fv = nullptr;
    gl::PFN_glUniformMatrix3fv uniform_matrix3fv = nullptr;

    using ProcResolverFn = void* (*)(const char* name);

    [[nodiscard]] Status load(gl::PFN_eglGetProcAddress egl_gpa = nullptr,
                              ProcResolverFn extra_resolver = nullptr);
};

// Headless EGL 1.5 Surfaceless context lifecycle helper.
class HeadlessEglContext {
public:
    HeadlessEglContext() = default;
    ~HeadlessEglContext() { shutdown(); }

    HeadlessEglContext(const HeadlessEglContext&) = delete;
    HeadlessEglContext& operator=(const HeadlessEglContext&) = delete;

    [[nodiscard]] Status init(EglDispatchTable& egl);
    void shutdown() noexcept;
    [[nodiscard]] bool make_current() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::string_view egl_version_string() const noexcept { return egl_version_; }
    [[nodiscard]] std::string_view egl_vendor_string() const noexcept { return egl_vendor_; }

private:
    EglDispatchTable* egl_ = nullptr;
    gl::EGLDisplay display_ = gl::kEglNoDisplay;
    gl::EGLContext context_ = gl::kEglNoContext;
    gl::EGLSurface surface_ = gl::kEglNoSurface;
    std::string egl_version_;
    std::string egl_vendor_;
    bool initialized_ = false;
};

// Headless Win32 WGL OpenGL 4.6 Core context (hidden dummy HWND + wglCreateContextAttribsARB).
// Zero link-time opengl32.lib dependency; returns ErrorCode::Unsupported on non-Windows hosts.
class HeadlessWglContext {
public:
    HeadlessWglContext() = default;
    ~HeadlessWglContext() { shutdown(); }

    HeadlessWglContext(const HeadlessWglContext&) = delete;
    HeadlessWglContext& operator=(const HeadlessWglContext&) = delete;

    [[nodiscard]] Status init();
    void shutdown() noexcept;
    [[nodiscard]] bool make_current() noexcept;
    [[nodiscard]] static void* get_proc_address(const char* name) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::string_view context_info() const noexcept { return info_; }

private:
    [[maybe_unused]] void* hwnd_ = nullptr;
    [[maybe_unused]] void* hdc_ = nullptr;
    [[maybe_unused]] void* hglrc_ = nullptr;
    std::string info_;
    bool initialized_ = false;
};

// Headless macOS CGL OpenGL 4.1 Core context (100% dynamic OpenGL.framework dlopen).
// Zero link-time OpenGL.framework dependency; returns ErrorCode::Unsupported on non-macOS hosts.
class HeadlessCglContext {
public:
    HeadlessCglContext() = default;
    ~HeadlessCglContext() { shutdown(); }

    HeadlessCglContext(const HeadlessCglContext&) = delete;
    HeadlessCglContext& operator=(const HeadlessCglContext&) = delete;

    [[nodiscard]] Status init();
    void shutdown() noexcept;
    [[nodiscard]] bool make_current() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] std::string_view context_info() const noexcept { return info_; }

private:
    [[maybe_unused]] void* cgl_ctx_ = nullptr;
    [[maybe_unused]] void* cgl_pix_ = nullptr;
    std::string info_;
    bool initialized_ = false;
};

} // namespace stratum::rhi
