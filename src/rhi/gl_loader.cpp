#include "stratum/rhi/gl_loader.hpp"
#include "stratum/rhi/vk_loader.hpp"
#include "stratum/core/os.hpp"

#include <array>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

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
        req("glTexImage3D", tex_image_3d) &&
        req("glTexParameteri", tex_parameteri) &&
        req("glTexParameterfv", tex_parameterfv) &&
        req("glGenerateMipmap", generate_mipmap) &&
        req("glGenFramebuffers", gen_framebuffers) &&
        req("glDeleteFramebuffers", delete_framebuffers) &&
        req("glBindFramebuffer", bind_framebuffer) &&
        req("glFramebufferTexture2D", framebuffer_texture_2d) &&
        req("glFramebufferTextureLayer", framebuffer_texture_layer) &&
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
        req("glGetUniformBlockIndex", get_uniform_block_index) &&
        req("glUniformBlockBinding", uniform_block_binding) &&
        req("glUniform1i", uniform_1i) &&
        req("glUniform1f", uniform_1f) &&
        req("glUniform2f", uniform_2f) &&
        req("glUniform3f", uniform_3f) &&
        req("glUniform4f", uniform_4f) &&
        req("glUniform4i", uniform_4i) &&
        req("glUniformMatrix4fv", uniform_matrix4fv) &&
        req("glUniformMatrix3fv", uniform_matrix3fv);

    if (!ok) {
        return std::unexpected(make_error(ErrorCode::Internal,
                                          "Failed to resolve OpenGL 4.6 Core symbol: " + missing));
    }

    std::string missing_optional;
    auto opt = [&](const char* name, auto& fn) {
        (void)resolve_gl_proc(name, egl_gpa, extra_resolver, gl_lib, fn, missing_optional);
    };
    opt("glGenQueries", gen_queries);
    opt("glDeleteQueries", delete_queries);
    opt("glBeginQuery", begin_query);
    opt("glEndQuery", end_query);
    opt("glGetQueryObjectui64v", get_query_object_ui64v);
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

// ============================================================================
// HeadlessWglContext (Win32 dynamic opengl32.dll + WGL_ARB_create_context)
// ============================================================================
#if defined(_WIN32)
namespace {
using PFN_wglCreateContext = HGLRC (WINAPI*)(HDC);
using PFN_wglDeleteContext = BOOL (WINAPI*)(HGLRC);
using PFN_wglMakeCurrent = BOOL (WINAPI*)(HDC, HGLRC);
using PFN_wglGetProcAddress = PROC (WINAPI*)(LPCSTR);
using PFN_wglCreateContextAttribsARB = HGLRC (WINAPI*)(HDC, HGLRC, const int*);

constexpr int kWglContextMajorVersionArb = 0x2091;
constexpr int kWglContextMinorVersionArb = 0x2092;
constexpr int kWglContextProfileMaskArb = 0x9126;
constexpr int kWglContextCoreProfileBitArb = 0x00000001;
} // namespace

void* HeadlessWglContext::get_proc_address(const char* name) noexcept {
    if (!name) return nullptr;
    void* gl_lib = acquire_gl_library();
    if (!gl_lib) return nullptr;
    PFN_wglGetProcAddress gpa = nullptr;
    if (load_sym_from_lib(gl_lib, "wglGetProcAddress", gpa) && gpa != nullptr) {
        PROC p = gpa(name);
        const uintptr_t pv = reinterpret_cast<uintptr_t>(p);
        if (pv != 0u && pv != 1u && pv != 2u && pv != 3u && pv != static_cast<uintptr_t>(-1)) {
            return reinterpret_cast<void*>(pv);
        }
    }
    if (auto sym = core::os_get_symbol(gl_lib, name); sym.has_value()) {
        return *sym;
    }
    return nullptr;
}

Status HeadlessWglContext::init() {
    shutdown();
    void* gl_lib = acquire_gl_library();
    if (!gl_lib) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed loading opengl32.dll for HeadlessWglContext"));
    }
    PFN_wglCreateContext fn_create = nullptr;
    PFN_wglDeleteContext fn_delete = nullptr;
    PFN_wglMakeCurrent fn_make_cur = nullptr;
    PFN_wglGetProcAddress fn_gpa = nullptr;
    if (!load_sym_from_lib(gl_lib, "wglCreateContext", fn_create) ||
        !load_sym_from_lib(gl_lib, "wglDeleteContext", fn_delete) ||
        !load_sym_from_lib(gl_lib, "wglMakeCurrent", fn_make_cur) ||
        !load_sym_from_lib(gl_lib, "wglGetProcAddress", fn_gpa)) {
        return std::unexpected(make_error(ErrorCode::Internal, "opengl32.dll missing WGL bootstrap entry points"));
    }

    HWND hwnd = ::CreateWindowExW(
        0u, L"STATIC", L"StratumHeadlessWGL", WS_POPUP,
        0, 0, 1, 1, nullptr, nullptr, ::GetModuleHandleW(nullptr), nullptr);
    if (!hwnd) {
        return std::unexpected(make_error(ErrorCode::Internal, "CreateWindowExW failed for HeadlessWglContext"));
    }
    HDC hdc = ::GetDC(hwnd);
    if (!hdc) {
        ::DestroyWindow(hwnd);
        return std::unexpected(make_error(ErrorCode::Internal, "GetDC failed for HeadlessWglContext"));
    }

    PIXELFORMATDESCRIPTOR pfd{};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    pfd.cStencilBits = 8;
    pfd.iLayerType = PFD_MAIN_PLANE;
    const int pf = ::ChoosePixelFormat(hdc, &pfd);
    if (pf == 0 || !::SetPixelFormat(hdc, pf, &pfd)) {
        ::ReleaseDC(hwnd, hdc);
        ::DestroyWindow(hwnd);
        return std::unexpected(make_error(ErrorCode::Internal, "SetPixelFormat failed for HeadlessWglContext"));
    }

    HGLRC legacy = fn_create(hdc);
    if (!legacy || !fn_make_cur(hdc, legacy)) {
        if (legacy) fn_delete(legacy);
        ::ReleaseDC(hwnd, hdc);
        ::DestroyWindow(hwnd);
        return std::unexpected(make_error(ErrorCode::Internal, "Bootstrap wglCreateContext failed"));
    }

    HGLRC core_ctx = nullptr;
    PFN_wglCreateContextAttribsARB fn_create_arb =
        reinterpret_cast<PFN_wglCreateContextAttribsARB>(fn_gpa("wglCreateContextAttribsARB"));
    if (fn_create_arb) {
        static constexpr int kVersions[3][2] = {{4, 6}, {4, 5}, {3, 3}};
        for (int i = 0; i < 3 && !core_ctx; ++i) {
            const int attribs[] = {
                kWglContextMajorVersionArb, kVersions[i][0],
                kWglContextMinorVersionArb, kVersions[i][1],
                kWglContextProfileMaskArb, kWglContextCoreProfileBitArb,
                0
            };
            core_ctx = fn_create_arb(hdc, nullptr, attribs);
        }
    }

    if (core_ctx && fn_make_cur(hdc, core_ctx)) {
        fn_delete(legacy);
        hglrc_ = core_ctx;
        info_ = "WGL Core Profile";
    } else {
        if (core_ctx) fn_delete(core_ctx);
        hglrc_ = legacy;
        info_ = "WGL Legacy Bootstrap";
    }
    hwnd_ = hwnd;
    hdc_ = hdc;
    initialized_ = true;
    return {};
}

bool HeadlessWglContext::make_current() noexcept {
    if (!initialized_ || !hdc_ || !hglrc_) return false;
    void* gl_lib = acquire_gl_library();
    PFN_wglMakeCurrent fn_make_cur = nullptr;
    if (!load_sym_from_lib(gl_lib, "wglMakeCurrent", fn_make_cur)) return false;
    return fn_make_cur(static_cast<HDC>(hdc_), static_cast<HGLRC>(hglrc_)) != FALSE;
}

void HeadlessWglContext::shutdown() noexcept {
    if (hglrc_) {
        void* gl_lib = acquire_gl_library();
        PFN_wglMakeCurrent fn_make_cur = nullptr;
        PFN_wglDeleteContext fn_delete = nullptr;
        if (load_sym_from_lib(gl_lib, "wglMakeCurrent", fn_make_cur)) {
            (void)fn_make_cur(nullptr, nullptr);
        }
        if (load_sym_from_lib(gl_lib, "wglDeleteContext", fn_delete)) {
            (void)fn_delete(static_cast<HGLRC>(hglrc_));
        }
        hglrc_ = nullptr;
    }
    if (hwnd_ && hdc_) {
        ::ReleaseDC(static_cast<HWND>(hwnd_), static_cast<HDC>(hdc_));
    }
    hdc_ = nullptr;
    if (hwnd_) {
        ::DestroyWindow(static_cast<HWND>(hwnd_));
        hwnd_ = nullptr;
    }
    info_.clear();
    initialized_ = false;
}
#else
void* HeadlessWglContext::get_proc_address(const char*) noexcept { return nullptr; }
Status HeadlessWglContext::init() {
    return std::unexpected(make_error(ErrorCode::Unsupported, "HeadlessWglContext is Windows-only"));
}
bool HeadlessWglContext::make_current() noexcept { return false; }
void HeadlessWglContext::shutdown() noexcept { initialized_ = false; }
#endif

// ============================================================================
// HeadlessCglContext (macOS dynamic OpenGL.framework CGL Core Profile)
// ============================================================================
#if defined(__APPLE__)
namespace {
using CGLPixelFormatObj = void*;
using CGLContextObj = void*;
using CGLError = int32_t;
using CGLPixelFormatAttribute = uint32_t;
constexpr CGLPixelFormatAttribute kCglPfaOpenglProfile = 99u;
constexpr CGLPixelFormatAttribute kCglPfaColorSize = 8u;
constexpr CGLPixelFormatAttribute kCglPfaDepthSize = 12u;
constexpr CGLPixelFormatAttribute kCglPfaAllowOfflineRenderers = 96u;
constexpr uint32_t kCglOgplVersion4_1Core = 0x4100u;
constexpr uint32_t kCglOgplVersion3_2Core = 0x3200u;

using PFN_CGLChoosePixelFormat = CGLError (*)(const CGLPixelFormatAttribute*, CGLPixelFormatObj*, int32_t*);
using PFN_CGLDestroyPixelFormat = CGLError (*)(CGLPixelFormatObj);
using PFN_CGLCreateContext = CGLError (*)(CGLPixelFormatObj, CGLContextObj, CGLContextObj*);
using PFN_CGLDestroyContext = CGLError (*)(CGLContextObj);
using PFN_CGLSetCurrentContext = CGLError (*)(CGLContextObj);
} // namespace

Status HeadlessCglContext::init() {
    shutdown();
    void* gl_lib = acquire_gl_library();
    if (!gl_lib) {
        return std::unexpected(make_error(ErrorCode::NotFound, "Failed loading OpenGL.framework for HeadlessCglContext"));
    }
    PFN_CGLChoosePixelFormat fn_choose = nullptr;
    PFN_CGLDestroyPixelFormat fn_destroy_pix = nullptr;
    PFN_CGLCreateContext fn_create = nullptr;
    PFN_CGLSetCurrentContext fn_set_cur = nullptr;
    if (!load_sym_from_lib(gl_lib, "CGLChoosePixelFormat", fn_choose) ||
        !load_sym_from_lib(gl_lib, "CGLDestroyPixelFormat", fn_destroy_pix) ||
        !load_sym_from_lib(gl_lib, "CGLCreateContext", fn_create) ||
        !load_sym_from_lib(gl_lib, "CGLSetCurrentContext", fn_set_cur)) {
        return std::unexpected(make_error(ErrorCode::Internal, "OpenGL.framework missing CGL symbols"));
    }

    const uint32_t profiles[2] = {kCglOgplVersion4_1Core, kCglOgplVersion3_2Core};
    CGLPixelFormatObj pix = nullptr;
    int32_t npix = 0;
    for (uint32_t prof : profiles) {
        const CGLPixelFormatAttribute attrs[] = {
            kCglPfaOpenglProfile, prof,
            kCglPfaColorSize, 24u,
            kCglPfaDepthSize, 24u,
            kCglPfaAllowOfflineRenderers,
            0u
        };
        if (fn_choose(attrs, &pix, &npix) == 0 && pix != nullptr && npix > 0) {
            break;
        }
    }
    if (!pix) {
        return std::unexpected(make_error(ErrorCode::Internal, "CGLChoosePixelFormat found no Core OpenGL pixel format"));
    }
    CGLContextObj ctx = nullptr;
    if (fn_create(pix, nullptr, &ctx) != 0 || !ctx) {
        fn_destroy_pix(pix);
        return std::unexpected(make_error(ErrorCode::Internal, "CGLCreateContext failed"));
    }
    if (fn_set_cur(ctx) != 0) {
        PFN_CGLDestroyContext fn_destroy_ctx = nullptr;
        if (load_sym_from_lib(gl_lib, "CGLDestroyContext", fn_destroy_ctx)) fn_destroy_ctx(ctx);
        fn_destroy_pix(pix);
        return std::unexpected(make_error(ErrorCode::Internal, "CGLSetCurrentContext failed"));
    }
    cgl_pix_ = pix;
    cgl_ctx_ = ctx;
    info_ = "macOS CGL Core Profile";
    initialized_ = true;
    return {};
}

bool HeadlessCglContext::make_current() noexcept {
    if (!initialized_ || !cgl_ctx_) return false;
    void* gl_lib = acquire_gl_library();
    PFN_CGLSetCurrentContext fn_set_cur = nullptr;
    if (!load_sym_from_lib(gl_lib, "CGLSetCurrentContext", fn_set_cur)) return false;
    return fn_set_cur(cgl_ctx_) == 0;
}

void HeadlessCglContext::shutdown() noexcept {
    void* gl_lib = acquire_gl_library();
    if (gl_lib) {
        if (cgl_ctx_) {
            PFN_CGLSetCurrentContext fn_set_cur = nullptr;
            PFN_CGLDestroyContext fn_destroy_ctx = nullptr;
            if (load_sym_from_lib(gl_lib, "CGLSetCurrentContext", fn_set_cur)) fn_set_cur(nullptr);
            if (load_sym_from_lib(gl_lib, "CGLDestroyContext", fn_destroy_ctx)) fn_destroy_ctx(cgl_ctx_);
        }
        if (cgl_pix_) {
            PFN_CGLDestroyPixelFormat fn_destroy_pix = nullptr;
            if (load_sym_from_lib(gl_lib, "CGLDestroyPixelFormat", fn_destroy_pix)) fn_destroy_pix(cgl_pix_);
        }
    }
    cgl_ctx_ = nullptr;
    cgl_pix_ = nullptr;
    info_.clear();
    initialized_ = false;
}
#else
Status HeadlessCglContext::init() {
    return std::unexpected(make_error(ErrorCode::Unsupported, "HeadlessCglContext is macOS-only"));
}
bool HeadlessCglContext::make_current() noexcept { return false; }
void HeadlessCglContext::shutdown() noexcept { initialized_ = false; }
#endif

} // namespace stratum::rhi
