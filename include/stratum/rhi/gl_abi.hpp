#pragma once

// Clean-room self-contained OpenGL 4.6 Core & EGL 1.5 C ABI definitions.
// Zero system <GL/gl.h> or <EGL/egl.h> headers required and zero link-time GL/EGL deps.

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define STRATUM_GL_APIENTRY __stdcall
#else
#define STRATUM_GL_APIENTRY
#endif

namespace stratum::rhi::gl {

// ============================================================================
// EGL 1.5 Clean-Room Types & Constants
// ============================================================================
using EGLBoolean = unsigned int;
using EGLenum = unsigned int;
using EGLint = int32_t;
using EGLAttrib = intptr_t;
using EGLDisplay = void*;
using EGLConfig = void*;
using EGLContext = void*;
using EGLSurface = void*;
using EGLNativeDisplayType = void*;
using EGLDeviceEXT = void*;

inline constexpr EGLBoolean kEglFalse = 0u;
inline constexpr EGLBoolean kEglTrue = 1u;
inline constexpr EGLDisplay kEglNoDisplay = nullptr;
inline constexpr EGLContext kEglNoContext = nullptr;
inline constexpr EGLSurface kEglNoSurface = nullptr;
inline constexpr EGLNativeDisplayType kEglDefaultDisplay = nullptr;

inline constexpr EGLint kEglSuccess = 0x3000;
inline constexpr EGLint kEglRedSize = 0x3024;
inline constexpr EGLint kEglGreenSize = 0x3023;
inline constexpr EGLint kEglBlueSize = 0x3022;
inline constexpr EGLint kEglAlphaSize = 0x3021;
inline constexpr EGLint kEglDepthSize = 0x3025;
inline constexpr EGLint kEglSurfaceType = 0x3033;
inline constexpr EGLint kEglNone = 0x3038;
inline constexpr EGLint kEglRenderableType = 0x3040;
inline constexpr EGLint kEglPbufferBit = 0x0001;
inline constexpr EGLint kEglOpenglBit = 0x0008;
inline constexpr EGLenum kEglOpenglApi = 0x30A2;
inline constexpr EGLint kEglVendor = 0x3053;
inline constexpr EGLint kEglVersion = 0x3054;
inline constexpr EGLint kEglExtensions = 0x3055;
inline constexpr EGLint kEglWidth = 0x3057;
inline constexpr EGLint kEglHeight = 0x3056;
inline constexpr EGLint kEglContextMajorVersion = 0x3098;
inline constexpr EGLint kEglContextMinorVersion = 0x30FB;
inline constexpr EGLint kEglContextOpenglProfileMask = 0x30FD;
inline constexpr EGLint kEglContextOpenglCoreProfileBit = 0x00000001;
inline constexpr EGLenum kEglPlatformSurfacelessMesa = 0x31DD;
inline constexpr EGLenum kEglPlatformDeviceExt = 0x313F;

using PFN_eglGetError = EGLint (STRATUM_GL_APIENTRY*)();
using PFN_eglGetDisplay = EGLDisplay (STRATUM_GL_APIENTRY*)(EGLNativeDisplayType);
using PFN_eglGetPlatformDisplay = EGLDisplay (STRATUM_GL_APIENTRY*)(EGLenum, void*, const EGLAttrib*);
using PFN_eglGetPlatformDisplayEXT = EGLDisplay (STRATUM_GL_APIENTRY*)(EGLenum, void*, const EGLint*);
using PFN_eglQueryDevicesEXT = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLint, EGLDeviceEXT*, EGLint*);
using PFN_eglInitialize = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLint*, EGLint*);
using PFN_eglTerminate = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay);
using PFN_eglQueryString = const char* (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLint);
using PFN_eglBindAPI = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLenum);
using PFN_eglChooseConfig = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay, const EGLint*, EGLConfig*, EGLint, EGLint*);
using PFN_eglCreateContext = EGLContext (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLConfig, EGLContext, const EGLint*);
using PFN_eglDestroyContext = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLContext);
using PFN_eglCreatePbufferSurface = EGLSurface (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLConfig, const EGLint*);
using PFN_eglDestroySurface = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLSurface);
using PFN_eglMakeCurrent = EGLBoolean (STRATUM_GL_APIENTRY*)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
using PFN_eglGetProcAddress = void* (STRATUM_GL_APIENTRY*)(const char*);

// ============================================================================
// OpenGL 4.6 Core Clean-Room Types & Constants
// ============================================================================
using GLenum = uint32_t;
using GLbitfield = uint32_t;
using GLuint = uint32_t;
using GLint = int32_t;
using GLsizei = int32_t;
using GLboolean = uint8_t;
using GLubyte = uint8_t;
using GLfloat = float;
using GLuint64 = uint64_t;
using GLchar = char;
using GLsizeiptr = ptrdiff_t;
using GLintptr = ptrdiff_t;

inline constexpr GLboolean kGlFalse = 0u;
inline constexpr GLboolean kGlTrue = 1u;

inline constexpr GLenum kGlNoError = 0x0000u;
inline constexpr GLbitfield kGlDepthBufferBit = 0x00000100u;
inline constexpr GLbitfield kGlColorBufferBit = 0x00004000u;

inline constexpr GLenum kGlTriangles = 0x0004u;
inline constexpr GLenum kGlLess = 0x0201u;
inline constexpr GLenum kGlLequal = 0x0203u;
inline constexpr GLenum kGlAlways = 0x0207u;

inline constexpr GLenum kGlOne = 0x0001u;
inline constexpr GLenum kGlSrcAlpha = 0x0302u;
inline constexpr GLenum kGlOneMinusSrcAlpha = 0x0303u;
inline constexpr GLenum kGlFront = 0x0404u;
inline constexpr GLenum kGlBack = 0x0405u;
inline constexpr GLenum kGlFrontAndBack = 0x0408u;
inline constexpr GLenum kGlCw = 0x0900u;
inline constexpr GLenum kGlCcw = 0x0901u;

inline constexpr GLenum kGlCullFace = 0x0B44u;
inline constexpr GLenum kGlDepthTest = 0x0B71u;
inline constexpr GLenum kGlBlend = 0x0BE2u;
inline constexpr GLenum kGlScissorTest = 0x0C11u;
inline constexpr GLenum kGlPolygonOffsetFill = 0x8037u;
inline constexpr GLenum kGlFramebufferSrgb = 0x8DB9u;

inline constexpr GLenum kGlUnpackAlignment = 0x0CF5u;
inline constexpr GLenum kGlPackAlignment = 0x0D05u;
inline constexpr GLenum kGlMaxTextureSize = 0x0D33u;

inline constexpr GLenum kGlTexture2D = 0x0DE1u;
inline constexpr GLenum kGlTexture2DArray = 0x8C1Au;
inline constexpr GLenum kGlUnsignedByte = 0x1401u;
inline constexpr GLenum kGlUnsignedInt = 0x1405u;
inline constexpr GLenum kGlFloat = 0x1406u;

inline constexpr GLenum kGlDepthComponent = 0x1902u;
inline constexpr GLenum kGlRed = 0x1903u;
inline constexpr GLenum kGlRgba = 0x1908u;
inline constexpr GLenum kGlR8 = 0x8229u;
inline constexpr GLenum kGlRgba8 = 0x8058u;
inline constexpr GLenum kGlSrgb8Alpha8 = 0x8C43u;
inline constexpr GLenum kGlRgba16f = 0x881Au;
inline constexpr GLenum kGlDepthComponent24 = 0x81A6u;
inline constexpr GLenum kGlDepthComponent32f = 0x8CACu;

inline constexpr GLenum kGlVendor = 0x1F00u;
inline constexpr GLenum kGlRenderer = 0x1F01u;
inline constexpr GLenum kGlVersion = 0x1F02u;
inline constexpr GLenum kGlShadingLanguageVersion = 0x8B8Cu;

inline constexpr GLenum kGlNearest = 0x2600u;
inline constexpr GLenum kGlLinear = 0x2601u;
inline constexpr GLenum kGlTimeElapsed = 0x88BFu;
inline constexpr GLenum kGlQueryResult = 0x8866u;
inline constexpr GLenum kGlLinearMipmapLinear = 0x2703u;
inline constexpr GLenum kGlTextureMagFilter = 0x2800u;
inline constexpr GLenum kGlTextureMinFilter = 0x2801u;
inline constexpr GLenum kGlTextureWrapS = 0x2802u;
inline constexpr GLenum kGlTextureWrapT = 0x2803u;
inline constexpr GLenum kGlTextureBorderColor = 0x1004u;
inline constexpr GLenum kGlRepeat = 0x2901u;
inline constexpr GLenum kGlClampToEdge = 0x812Fu;
inline constexpr GLenum kGlClampToBorder = 0x812Du;

inline constexpr GLenum kGlTexture0 = 0x84C0u;
inline constexpr GLenum kGlArrayBuffer = 0x8892u;
inline constexpr GLenum kGlElementArrayBuffer = 0x8893u;
inline constexpr GLenum kGlUniformBuffer = 0x8A11u;
inline constexpr GLenum kGlStaticDraw = 0x88E4u;
inline constexpr GLenum kGlDynamicDraw = 0x88E8u;

inline constexpr GLenum kGlFragmentShader = 0x8B30u;
inline constexpr GLenum kGlVertexShader = 0x8B31u;
inline constexpr GLenum kGlComputeShader = 0x91B9u;
inline constexpr GLenum kGlCompileStatus = 0x8B81u;
inline constexpr GLenum kGlLinkStatus = 0x8B82u;
inline constexpr GLenum kGlInfoLogLength = 0x8B84u;

inline constexpr GLenum kGlFramebuffer = 0x8D40u;
inline constexpr GLenum kGlReadFramebuffer = 0x8CA8u;
inline constexpr GLenum kGlDrawFramebuffer = 0x8CA9u;
inline constexpr GLenum kGlColorAttachment0 = 0x8CE0u;
inline constexpr GLenum kGlDepthAttachment = 0x8D00u;
inline constexpr GLenum kGlFramebufferComplete = 0x8CD5u;
inline constexpr GLenum kGlNone = 0u;

// OpenGL 4.6 Core Function Pointer Typedefs
using PFN_glGetError = GLenum (STRATUM_GL_APIENTRY*)();
using PFN_glGetString = const GLubyte* (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glGetIntegerv = void (STRATUM_GL_APIENTRY*)(GLenum, GLint*);
using PFN_glViewport = void (STRATUM_GL_APIENTRY*)(GLint, GLint, GLsizei, GLsizei);
using PFN_glScissor = void (STRATUM_GL_APIENTRY*)(GLint, GLint, GLsizei, GLsizei);
using PFN_glClearColor = void (STRATUM_GL_APIENTRY*)(GLfloat, GLfloat, GLfloat, GLfloat);
using PFN_glClearDepth = void (STRATUM_GL_APIENTRY*)(double);
using PFN_glClear = void (STRATUM_GL_APIENTRY*)(GLbitfield);
using PFN_glEnable = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glDisable = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glDepthMask = void (STRATUM_GL_APIENTRY*)(GLboolean);
using PFN_glDepthFunc = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glCullFace = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glFrontFace = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glBlendFunc = void (STRATUM_GL_APIENTRY*)(GLenum, GLenum);
using PFN_glPolygonOffset = void (STRATUM_GL_APIENTRY*)(GLfloat, GLfloat);
using PFN_glPixelStorei = void (STRATUM_GL_APIENTRY*)(GLenum, GLint);
using PFN_glReadPixels = void (STRATUM_GL_APIENTRY*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*);
using PFN_glFinish = void (STRATUM_GL_APIENTRY*)();
using PFN_glGenQueries = void (STRATUM_GL_APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteQueries = void (STRATUM_GL_APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBeginQuery = void (STRATUM_GL_APIENTRY*)(GLenum, GLuint);
using PFN_glEndQuery = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glGetQueryObjectui64v = void (STRATUM_GL_APIENTRY*)(GLuint, GLenum, GLuint64*);
using PFN_glDrawBuffer = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glReadBuffer = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glDrawArrays = void (STRATUM_GL_APIENTRY*)(GLenum, GLint, GLsizei);
using PFN_glDrawElements = void (STRATUM_GL_APIENTRY*)(GLenum, GLsizei, GLenum, const void*);

using PFN_glGenVertexArrays = void (STRATUM_GL_APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteVertexArrays = void (STRATUM_GL_APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindVertexArray = void (STRATUM_GL_APIENTRY*)(GLuint);

using PFN_glGenBuffers = void (STRATUM_GL_APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteBuffers = void (STRATUM_GL_APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindBuffer = void (STRATUM_GL_APIENTRY*)(GLenum, GLuint);
using PFN_glBufferData = void (STRATUM_GL_APIENTRY*)(GLenum, GLsizeiptr, const void*, GLenum);
using PFN_glBufferSubData = void (STRATUM_GL_APIENTRY*)(GLenum, GLintptr, GLsizeiptr, const void*);
using PFN_glBindBufferBase = void (STRATUM_GL_APIENTRY*)(GLenum, GLuint, GLuint);

using PFN_glEnableVertexAttribArray = void (STRATUM_GL_APIENTRY*)(GLuint);
using PFN_glVertexAttribPointer = void (STRATUM_GL_APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*);
using PFN_glVertexAttribIPointer = void (STRATUM_GL_APIENTRY*)(GLuint, GLint, GLenum, GLsizei, const void*);

using PFN_glGenTextures = void (STRATUM_GL_APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteTextures = void (STRATUM_GL_APIENTRY*)(GLsizei, const GLuint*);
using PFN_glActiveTexture = void (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glBindTexture = void (STRATUM_GL_APIENTRY*)(GLenum, GLuint);
using PFN_glTexImage2D = void (STRATUM_GL_APIENTRY*)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*);
using PFN_glTexImage3D = void (STRATUM_GL_APIENTRY*)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*);
using PFN_glTexParameteri = void (STRATUM_GL_APIENTRY*)(GLenum, GLenum, GLint);
using PFN_glTexParameterfv = void (STRATUM_GL_APIENTRY*)(GLenum, GLenum, const GLfloat*);
using PFN_glGenerateMipmap = void (STRATUM_GL_APIENTRY*)(GLenum);

using PFN_glGenFramebuffers = void (STRATUM_GL_APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteFramebuffers = void (STRATUM_GL_APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindFramebuffer = void (STRATUM_GL_APIENTRY*)(GLenum, GLuint);
using PFN_glFramebufferTexture2D = void (STRATUM_GL_APIENTRY*)(GLenum, GLenum, GLenum, GLuint, GLint);
using PFN_glFramebufferTextureLayer = void (STRATUM_GL_APIENTRY*)(GLenum, GLenum, GLuint, GLint, GLint);
using PFN_glCheckFramebufferStatus = GLenum (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glBlitFramebuffer = void (STRATUM_GL_APIENTRY*)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);

using PFN_glCreateShader = GLuint (STRATUM_GL_APIENTRY*)(GLenum);
using PFN_glDeleteShader = void (STRATUM_GL_APIENTRY*)(GLuint);
using PFN_glShaderSource = void (STRATUM_GL_APIENTRY*)(GLuint, GLsizei, const GLchar* const*, const GLint*);
using PFN_glCompileShader = void (STRATUM_GL_APIENTRY*)(GLuint);
using PFN_glGetShaderiv = void (STRATUM_GL_APIENTRY*)(GLuint, GLenum, GLint*);
using PFN_glGetShaderInfoLog = void (STRATUM_GL_APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);

using PFN_glCreateProgram = GLuint (STRATUM_GL_APIENTRY*)();
using PFN_glDeleteProgram = void (STRATUM_GL_APIENTRY*)(GLuint);
using PFN_glAttachShader = void (STRATUM_GL_APIENTRY*)(GLuint, GLuint);
using PFN_glLinkProgram = void (STRATUM_GL_APIENTRY*)(GLuint);
using PFN_glGetProgramiv = void (STRATUM_GL_APIENTRY*)(GLuint, GLenum, GLint*);
using PFN_glGetProgramInfoLog = void (STRATUM_GL_APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);
using PFN_glUseProgram = void (STRATUM_GL_APIENTRY*)(GLuint);

using PFN_glGetUniformLocation = GLint (STRATUM_GL_APIENTRY*)(GLuint, const GLchar*);
using PFN_glGetUniformBlockIndex = GLuint (STRATUM_GL_APIENTRY*)(GLuint, const GLchar*);
using PFN_glUniformBlockBinding = void (STRATUM_GL_APIENTRY*)(GLuint, GLuint, GLuint);
using PFN_glUniform1i = void (STRATUM_GL_APIENTRY*)(GLint, GLint);
using PFN_glUniform1f = void (STRATUM_GL_APIENTRY*)(GLint, GLfloat);
using PFN_glUniform2f = void (STRATUM_GL_APIENTRY*)(GLint, GLfloat, GLfloat);
using PFN_glUniform3f = void (STRATUM_GL_APIENTRY*)(GLint, GLfloat, GLfloat, GLfloat);
using PFN_glUniform4f = void (STRATUM_GL_APIENTRY*)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
using PFN_glUniform4i = void (STRATUM_GL_APIENTRY*)(GLint, GLint, GLint, GLint, GLint);
using PFN_glUniformMatrix4fv = void (STRATUM_GL_APIENTRY*)(GLint, GLsizei, GLboolean, const GLfloat*);
using PFN_glUniformMatrix3fv = void (STRATUM_GL_APIENTRY*)(GLint, GLsizei, GLboolean, const GLfloat*);

} // namespace stratum::rhi::gl
