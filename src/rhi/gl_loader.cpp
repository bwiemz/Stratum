#include "stratum/rhi/gl_loader.hpp"
#include "stratum/rhi/vk_loader.hpp"
#include "stratum/core/os.hpp"

#include <array>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

namespace stratum::rhi {

namespace {

// Process-lifetime dynamic handles for libEGL / libGL so libglvnd / NVIDIA driver
// dispatch hooks are never prematurely unmapped across repeated backend switches.
struct CachedGlLibraries {
    std::mutex mutex;
    bool egl_probed = false;
    void* egl_handle = nullptr;
    bool gl_probed = false;
    void* gl_handle = nullptr;
};

CachedGlLibraries& gl_libs() {
    static CachedGlLibraries s_libs;
    return s_libs;
}

void* acquire_egl_library() {
    auto& libs = gl_libs();
    std::lock_guard<std::mutex> lock(libs.mutex);
    if (libs.egl_probed) {
        return libs.egl_handle;
    }
    libs.egl_probed = true;
#if defined(_WIN32)
    static constexpr std::array<const char*, 2> kCands = {"libEGL.dll", "EGL.dll"};
#elif defined(__APPLE__)
    static constexpr std::array<const char*, 1> kCands = {"libEGL.dylib"};
#else
    static constexpr std::array<const char*, 2> kCands = {"libEGL.so.1", "libEGL.so"};
#endif
    for (const char* name : kCands) {
        if (auto res = core::os_load_library(name); res.has_value()) {
            libs.egl_handle = *res;
            break;
        }
    }
    return libs.egl_handle;
}

void* acquire_gl_library() {
    auto& libs = gl_libs();
    std::lock_guard<std::mutex> lock(libs.mutex);
    if (libs.gl_probed) {
        return libs.gl_handle;
    }
    libs.gl_probed = true;
#if defined(_WIN32)
    static constexpr std::array<const char*, 1> kCands = {"opengl32.dll"};
#elif defined(__APPLE__)
    static constexpr std::array<const char*, 1> kCands = {
        "/System/Library/Frameworks/OpenGL.framework/OpenGL"
    };
#else
    static constexpr std::array<const char*, 3> kCands = {
        "libOpenGL.so.0", "libGL.so.1", "libGL.so"
    };
#endif
    for (const char* name : kCands) {
        if (auto res = core::os_load_library(name); res.has_value()) {
            libs.gl_handle = *res;
            break;
        }
    }
    return libs.gl_handle;
}

template <typename Fn>
bool load_sym_from_lib(void* handle, const char* name, Fn& out) noexcept {
    out = nullptr;
    if (!handle) return false;
    auto res = core::os_get_symbol(handle, name);
    if (!res.has_value() || *res == nullptr) return false;
    void* ptr = *res;
    std::memcpy(&out, &ptr, sizeof(out));
    return out != nullptr;
}

template <typename Fn>
bool resolve_gl_proc(const char* name,
                     gl::PFN_eglGetProcAddress egl_gpa,
                     GlDispatchTable::ProcResolverFn extra_resolver,
                     void* gl_lib,
                     Fn& out,
                     std::string& missing) {
    out = nullptr;
    void* ptr = nullptr;
    if (extra_resolver) {
        ptr = extra_resolver(name);
    }
    if (!ptr && egl_gpa) {
        ptr = egl_gpa(name);
    }
    if (!ptr && gl_lib) {
        if (auto res = core::os_get_symbol(gl_lib, name); res.has_value()) {
            ptr = *res;
        }
    }
    if (!ptr) {
        missing = name;
        return false;
    }
    std::memcpy(&out, &ptr, sizeof(out));
    return out != nullptr;
}

} // namespace

Status EglDispatchTable::load() {
    void* lib = acquire_egl_library();
    if (!lib) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to dynamically load libEGL.so.1 / libEGL"));
    }

    const bool ok =
        load_sym_from_lib(lib, "eglGetError", get_error) &&
        load_sym_from_lib(lib, "eglGetDisplay", get_display) &&
        load_sym_from_lib(lib, "eglInitialize", initialize) &&
        load_sym_from_lib(lib, "eglTerminate", terminate) &&
        load_sym_from_lib(lib, "eglQueryString", query_string) &&
        load_sym_from_lib(lib, "eglBindAPI", bind_api) &&
        load_sym_from_lib(lib, "eglChooseConfig", choose_config) &&
        load_sym_from_lib(lib, "eglCreateContext", create_context) &&
        load_sym_from_lib(lib, "eglDestroyContext", destroy_context) &&
        load_sym_from_lib(lib, "eglCreatePbufferSurface", create_pbuffer_surface) &&
        load_sym_from_lib(lib, "eglDestroySurface", destroy_surface) &&
        load_sym_from_lib(lib, "eglMakeCurrent", make_current) &&
        load_sym_from_lib(lib, "eglGetProcAddress", get_proc_address);

    if (!ok) {
        return std::unexpected(make_error(ErrorCode::Internal,
                                          "Loaded libEGL is missing core EGL 1.4/1.5 symbols"));
    }

    // Optional EGL 1.5 / platform extensions
    (void)load_sym_from_lib(lib, "eglGetPlatformDisplay", get_platform_display);
    if (!get_platform_display && get_proc_address) {
        void* p = get_proc_address("eglGetPlatformDisplay");
        if (p) std::memcpy(&get_platform_display, &p, sizeof(get_platform_display));
    }
    if (get_proc_address) {
        if (void* p = get_proc_address("eglGetPlatformDisplayEXT")) {
            std::memcpy(&get_platform_display_ext, &p, sizeof(get_platform_display_ext));
        }
        if (void* p = get_proc_address("eglQueryDevicesEXT")) {
            std::memcpy(&query_devices_ext, &p, sizeof(query_devices_ext));
        }
    }

    return {};
}

Status GlDispatchTable::load(gl::PFN_eglGetProcAddress egl_gpa,
                             ProcResolverFn extra_resolver) {
    void* gl_lib = acquire_gl_library();
    if (!gl_lib && !egl_gpa && !extra_resolver) {
        return std::unexpected(make_error(ErrorCode::NotFound,
                                          "Failed to load OpenGL library or proc resolver"));
    }

    std::string missing;
    auto req = [&](const char* name, auto& fn) -> bool {
        return resolve_gl_proc(name, egl_gpa, extra_resolver, gl_lib, fn, missing);
    };

    const bool ok =
        req("glGetError", get_error) &&
        req("glGetString", get_string) &&
        req("glGetIntegerv", get_integerv) &&
        req("glViewport", viewport) &&
        req("glScissor", scissor) &&
        req("glClearColor", clear_color) &&
        req("glClearDepth", clear_depth) &&
        req("glClear", clear) &&
        req("glEnable", enable) &&
        req("glDisable", disable) &&
        req("glDepthMask", depth_mask) &&
        req("glDepthFunc", depth_func) &&
        req("glCullFace", cull_face) &&
        req("glFrontFace", front_face) &&
        req("glBlendFunc", blend_func) &&
        req("glPolygonOffset", polygon_offset) &&
        req("glPixelStorei", pixel_storei) &&
        req("glReadPixels", read_pixels) &&
        req("glFinish", finish) &&
        req("glDrawBuffer", draw_buffer) &&
        req("glReadBuffer", read_buffer) &&
        req("glDrawArrays", draw_arrays) &&
        req("glDrawElements", draw_elements) &&
        req("glGenVertexArrays", gen_vertex_arrays) &&
        req("glDeleteVertexArrays", delete_vertex_arrays) &&
        req("glBindVertexArray", bind_vertex_array) &&
        req("glGenBuffers", gen_buffers) &&
        req("glDeleteBuffers", delete_buffers) &&
        req("glBindBuffer", bind_buffer) &&
        req("glBufferData", buffer_data) &&
        req("glBufferSubData", buffer_sub_data) &&
        req("glBindBufferBase", bind_buffer_base) &&
        req("glEnableVertexAttribArray", enable_vertex_attrib_array) &&
        req("glVertexAttribPointer", vertex_attrib_pointer) &&
        req("glVertexAttribIPointer", vertex_attrib_i_pointer) &&
        req("glGenTextures", gen_textures) &&
        req("glDeleteTextures", delete_textures) &&
        req("glActiveTexture", active_texture) &&
        req("glBindTexture", bind_texture) &&
        req("glTexImage2D", tex_image_2d) &&
        req("glTexParameteri", tex_parameteri) &&
        req("glTexParameterfv", tex_parameterfv) &&
        req("glGenerateMipmap", generate_mipmap) &&
        req("glGenFramebuffers", gen_framebuffers) &&
        req("glDeleteFramebuffers", delete_framebuffers) &&
        req("glBindFramebuffer", bind_framebuffer) &&
        req("glFramebufferTexture2D", framebuffer_texture_2d) &&
        req("glCheckFramebufferStatus", check_framebuffer_status) &&
        req("glBlitFramebuffer", blit_framebuffer) &&
        req("glCreateShader", create_shader) &&
        req("glDeleteShader", delete_shader) &&
        req("glShaderSource", shader_source) &&
        req("glCompileShader", compile_shader) &&
        req("glGetShaderiv", get_shaderiv) &&
        req("glGetShaderInfoLog", get_shader_info_log) &&
        req("glCreateProgram", create_program) &&
        req("glDeleteProgram", delete_program) &&
        req("glAttachShader", attach_shader) &&
        req("glLinkProgram", link_program) &&
        req("glGetProgramiv", get_programiv) &&
        req("glGetProgramInfoLog", get_program_info_log) &&
        req("glUseProgram", use_program) &&
        req("glGetUniformLocation", get_uniform_location) &&
        req("glUniform1i", uniform_1i) &&
        req("glUniform1f", uniform_1f) &&
        req("glUniform2f", uniform_2f) &&
        req("glUniform3f", uniform_3f) &&
        req("glUniform4f", uniform_4f) &&
        req("glUniformMatrix4fv", uniform_matrix4fv) &&
        req("glUniformMatrix3fv", uniform_matrix3fv);

    if (!ok) {
        return std::unexpected(make_error(ErrorCode::Internal,
                                          "Failed to resolve OpenGL 4.6 Core symbol: " + missing));
    }
    return {};
}

Status HeadlessEglContext::init(EglDispatchTable& egl) {
    shutdown();
    egl_ = &egl;

    auto try_open_display = [&](gl::EGLDisplay candidate) -> bool {
        if (candidate == gl::kEglNoDisplay) return false;
        gl::EGLint maj = 0, min = 0;
        if (egl_->initialize(candidate, &maj, &min) == gl::kEglTrue) {
            display_ = candidate;
            return true;
        }
        return false;
    };

    // 1. Prefer EGL 1.5 Surfaceless platform (verified on NVIDIA RTX PRO 4500 Blackwell)
    if (egl_->get_platform_display) {
        (void)try_open_display(egl_->get_platform_display(
            gl::kEglPlatformSurfacelessMesa, gl::kEglDefaultDisplay, nullptr));
    }
    if (display_ == gl::kEglNoDisplay && egl_->get_platform_display_ext) {
        (void)try_open_display(egl_->get_platform_display_ext(
            gl::kEglPlatformSurfacelessMesa, gl::kEglDefaultDisplay, nullptr));
    }

    // 2. Fallback: EGL_EXT_device_enumeration -> EGL_PLATFORM_DEVICE_EXT
    if (display_ == gl::kEglNoDisplay && egl_->query_devices_ext &&
        (egl_->get_platform_display || egl_->get_platform_display_ext)) {
        gl::EGLDeviceEXT devs[8]{};
        gl::EGLint num_devs = 0;
        if (egl_->query_devices_ext(8, devs, &num_devs) == gl::kEglTrue && num_devs > 0) {
            for (gl::EGLint i = 0; i < num_devs && display_ == gl::kEglNoDisplay; ++i) {
                gl::EGLDisplay cand = egl_->get_platform_display
                    ? egl_->get_platform_display(gl::kEglPlatformDeviceExt, devs[i], nullptr)
                    : egl_->get_platform_display_ext(gl::kEglPlatformDeviceExt, devs[i], nullptr);
                (void)try_open_display(cand);
            }
        }
    }

    // 3. Final fallback: EGL_DEFAULT_DISPLAY
    if (display_ == gl::kEglNoDisplay) {
        (void)try_open_display(egl_->get_display(gl::kEglDefaultDisplay));
    }

    if (display_ == gl::kEglNoDisplay) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal,
                                          "Failed to initialize headless EGL 1.5 display"));
    }

    if (const char* v = egl_->query_string(display_, gl::kEglVersion)) egl_version_ = v;
    if (const char* v = egl_->query_string(display_, gl::kEglVendor)) egl_vendor_ = v;

    if (egl_->bind_api(gl::kEglOpenglApi) != gl::kEglTrue) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Unsupported,
                                          "EGL display does not support desktop OpenGL API"));
    }

    const char* ext_str = egl_->query_string(display_, gl::kEglExtensions);
    const std::string_view exts = ext_str ? std::string_view(ext_str) : std::string_view{};
    const bool has_no_config = (exts.find("EGL_KHR_no_config_context") != std::string_view::npos);
    const bool has_surfaceless = (exts.find("EGL_KHR_surfaceless_context") != std::string_view::npos);

    gl::EGLConfig cfg = nullptr;
    gl::EGLint num_cfg = 0;

    // On surfaceless EGL 1.5 displays, eglChooseConfig defaults EGL_SURFACE_TYPE to EGL_WINDOW_BIT,
    // which matches zero surfaceless configs unless EGL_SURFACE_TYPE is explicitly overridden (or
    // EGL_KHR_no_config_context is used directly with EGL_NO_CONFIG_KHR = nullptr).
    if (!has_no_config || !has_surfaceless) {
        const gl::EGLint pbuf_attribs[] = {
            gl::kEglSurfaceType, gl::kEglPbufferBit,
            gl::kEglRenderableType, gl::kEglOpenglBit,
            gl::kEglRedSize, 8,
            gl::kEglGreenSize, 8,
            gl::kEglBlueSize, 8,
            gl::kEglAlphaSize, 8,
            gl::kEglDepthSize, 24,
            gl::kEglNone
        };
        if (egl_->choose_config(display_, pbuf_attribs, &cfg, 1, &num_cfg) != gl::kEglTrue || num_cfg == 0) {
            const gl::EGLint min_pbuf_attribs[] = {
                gl::kEglSurfaceType, gl::kEglPbufferBit,
                gl::kEglRenderableType, gl::kEglOpenglBit,
                gl::kEglNone
            };
            if (egl_->choose_config(display_, min_pbuf_attribs, &cfg, 1, &num_cfg) != gl::kEglTrue || num_cfg == 0) {
                const gl::EGLint any_surf_attribs[] = {
                    gl::kEglSurfaceType, 0,
                    gl::kEglRenderableType, gl::kEglOpenglBit,
                    gl::kEglNone
                };
                (void)egl_->choose_config(display_, any_surf_attribs, &cfg, 1, &num_cfg);
            }
        }
        if (num_cfg == 0 && !has_no_config) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::Internal, "eglChooseConfig found no OpenGL config"));
        }
    }

    // Request OpenGL 4.6 Core (fallback cleanly to 4.5 -> 3.3 Core if needed)
    static constexpr int kVersions[3][2] = {{4, 6}, {4, 5}, {3, 3}};
    for (int i = 0; i < 3 && context_ == gl::kEglNoContext; ++i) {
        const gl::EGLint ctx_attribs[] = {
            gl::kEglContextMajorVersion, kVersions[i][0],
            gl::kEglContextMinorVersion, kVersions[i][1],
            gl::kEglContextOpenglProfileMask, gl::kEglContextOpenglCoreProfileBit,
            gl::kEglNone
        };
        context_ = egl_->create_context(display_, cfg, gl::kEglNoContext, ctx_attribs);
    }

    if (context_ == gl::kEglNoContext) {
        const gl::EGLint err = egl_->get_error();
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal,
                                          std::format("eglCreateContext (OpenGL Core) failed: 0x{:X}", err)));
    }

    // Prefer true surfaceless context (EGL_KHR_surfaceless_context); fallback to 1x1 pbuffer if needed
    if (egl_->make_current(display_, gl::kEglNoSurface, gl::kEglNoSurface, context_) != gl::kEglTrue) {
        if (cfg == nullptr) {
            const gl::EGLint pbuf_fallback[] = {
                gl::kEglSurfaceType, gl::kEglPbufferBit,
                gl::kEglRenderableType, gl::kEglOpenglBit,
                gl::kEglNone
            };
            (void)egl_->choose_config(display_, pbuf_fallback, &cfg, 1, &num_cfg);
        }
        const gl::EGLint pb_attribs[] = {
            gl::kEglWidth, 1,
            gl::kEglHeight, 1,
            gl::kEglNone
        };
        surface_ = (cfg != nullptr) ? egl_->create_pbuffer_surface(display_, cfg, pb_attribs) : gl::kEglNoSurface;
        if (surface_ == gl::kEglNoSurface ||
            egl_->make_current(display_, surface_, surface_, context_) != gl::kEglTrue) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::Internal,
                                              "eglMakeCurrent failed for both surfaceless and 1x1 pbuffer"));
        }
    }

    initialized_ = true;
    return {};
}

bool HeadlessEglContext::make_current() noexcept {
    if (!initialized_ || !egl_ || display_ == gl::kEglNoDisplay || context_ == gl::kEglNoContext) {
        return false;
    }
    return egl_->make_current(display_, surface_, surface_, context_) == gl::kEglTrue;
}

void HeadlessEglContext::shutdown() noexcept {
    if (egl_ && display_ != gl::kEglNoDisplay) {
        if (egl_->make_current) {
            (void)egl_->make_current(display_, gl::kEglNoSurface, gl::kEglNoSurface, gl::kEglNoContext);
        }
        if (context_ != gl::kEglNoContext && egl_->destroy_context) {
            (void)egl_->destroy_context(display_, context_);
        }
        if (surface_ != gl::kEglNoSurface && egl_->destroy_surface) {
            (void)egl_->destroy_surface(display_, surface_);
        }
        if (egl_->terminate) {
            VkDispatchTable::pin_driver_modules_for_sanitizer();
            (void)egl_->terminate(display_);
        }
    }
    display_ = gl::kEglNoDisplay;
    context_ = gl::kEglNoContext;
    surface_ = gl::kEglNoSurface;
    egl_ = nullptr;
    egl_version_.clear();
    egl_vendor_.clear();
    initialized_ = false;
}

} // namespace stratum::rhi
