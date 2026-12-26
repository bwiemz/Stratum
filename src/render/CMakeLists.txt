add_library(stratum_render STATIC
    ../rhi/vk_loader.cpp
    ../rhi/vk_device.cpp
    render_graph.cpp
    renderer.cpp
)

add_library(Stratum::stratum_render ALIAS stratum_render)

target_include_directories(stratum_render
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_render PUBLIC cxx_std_23)

target_link_libraries(stratum_render
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_platform
    PRIVATE
        dl
)

set(_pbr_ng_frag "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.frag")
set(_pbr_ng_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/pbr_nextgen_fallback.frag")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_pbr_ng_frag}")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(READ "${_pbr_ng_frag}" _pbr_ng_src)
string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _pbr_ng_src "${_pbr_ng_src}")
string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _pbr_ng_src "${_pbr_ng_src}")
string(REPLACE "nonuniformEXT(" "min(63u, " _pbr_ng_src "${_pbr_ng_src}")
file(WRITE "${_pbr_ng_fallback_frag}" "${_pbr_ng_src}")

stratum_compile_shaders(
    TARGET stratum_render
    SHADERS
        "${CMAKE_SOURCE_DIR}/shaders/cull.comp"
        "${CMAKE_SOURCE_DIR}/shaders/meshlet_cull.comp"
        "${CMAKE_SOURCE_DIR}/shaders/shadow.vert"
        "${CMAKE_SOURCE_DIR}/shaders/pbr.vert"
        "${CMAKE_SOURCE_DIR}/shaders/pbr.frag"
        "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.vert"
        "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.frag"
        "${_pbr_ng_fallback_frag}"
        "${CMAKE_SOURCE_DIR}/shaders/gi_probe.comp"
        "${CMAKE_SOURCE_DIR}/shaders/ssr.comp"
        "${CMAKE_SOURCE_DIR}/shaders/ssao.comp"
        "${CMAKE_SOURCE_DIR}/shaders/ssao_blur.comp"
        "${CMAKE_SOURCE_DIR}/shaders/bloom_downsample.comp"
        "${CMAKE_SOURCE_DIR}/shaders/bloom_upsample.comp"
        "${CMAKE_SOURCE_DIR}/shaders/taa.comp"
        "${CMAKE_SOURCE_DIR}/shaders/tonemap.comp"
    HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_shaders.hpp"
    NAMESPACE stratum::render::shaders
)
