add_library(stratum_lighting_core STATIC
    lighting.cpp
    gi_core.cpp
    rt_core.cpp
    upscaler_core.cpp
    upscaler_vendor_abi.cpp
    atmosphere_core.cpp
)

add_library(Stratum::stratum_lighting_core ALIAS stratum_lighting_core)

target_include_directories(stratum_lighting_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_lighting_core PUBLIC cxx_std_23)

target_link_libraries(stratum_lighting_core
    PUBLIC
        stratum_core
        stratum_ecs
)

if(NOT STRATUM_NO_VULKAN)
    set(_render_sources
        ../rhi/vk_loader.cpp
        ../rhi/vk_device.cpp
        ../rhi/vk_rt.cpp
        ../rhi/vk_rhi_backend.cpp
        render_graph.cpp
        particles.cpp
        terrain_renderer.cpp
        foliage_renderer.cpp
        ddgi_renderer.cpp
        virtual_geometry_renderer.cpp
        virtual_texture_renderer.cpp
        ray_tracing_renderer.cpp
        upscaler.cpp
        upscaler_ngx.cpp
        upscaler_fsr.cpp
        upscaler_xess.cpp
        cloth_hair_renderer.cpp
        atmosphere_renderer.cpp
        renderer.cpp
    )
    if(STRATUM_ENABLE_OPENGL)
        list(APPEND _render_sources
            ../rhi/gl_loader.cpp
            ../rhi/gl_rhi_backend.cpp
        )
    endif()

    add_library(stratum_render STATIC ${_render_sources})

    add_library(Stratum::stratum_render ALIAS stratum_render)

    if(STRATUM_ENABLE_OPENGL)
        target_compile_definitions(stratum_render PUBLIC STRATUM_ENABLE_OPENGL=1)
    endif()

    target_include_directories(stratum_render
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_render PUBLIC cxx_std_23)

    target_link_libraries(stratum_render
        PUBLIC
            stratum_core
            stratum_ecs
            stratum_assets
            stratum_platform
            stratum_rhi_core
            stratum_lighting_core
            stratum_particles_core
            stratum_terrain_core
            stratum_physics
            stratum_plugin
    )
    if(NOT WIN32)
        target_link_libraries(stratum_render PRIVATE dl)
    endif()

    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")

    set(_pbr_ng_frag "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.frag")
    set(_pbr_ng_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/pbr_nextgen_fallback.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_pbr_ng_frag}")
    file(READ "${_pbr_ng_frag}" _pbr_ng_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _pbr_ng_src "${_pbr_ng_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _pbr_ng_src "${_pbr_ng_src}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _pbr_ng_src "${_pbr_ng_src}")
    file(WRITE "${_pbr_ng_fallback_frag}" "${_pbr_ng_src}")

    set(_pbr_tr_frag "${CMAKE_SOURCE_DIR}/shaders/pbr_transparent.frag")
    set(_pbr_tr_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/pbr_transparent_fallback.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_pbr_tr_frag}")
    file(READ "${_pbr_tr_frag}" _pbr_tr_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _pbr_tr_src "${_pbr_tr_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _pbr_tr_src "${_pbr_tr_src}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _pbr_tr_src "${_pbr_tr_src}")
    file(WRITE "${_pbr_tr_fallback_frag}" "${_pbr_tr_src}")

    set(_part_bb_frag "${CMAKE_SOURCE_DIR}/shaders/particle_billboard.frag")
    set(_part_bb_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/particle_billboard_fallback.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_part_bb_frag}")
    file(READ "${_part_bb_frag}" _part_bb_src)
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _part_bb_src "${_part_bb_src}")
    string(REPLACE "bindless_textures[pc.tex_slot]" "bindless_textures[min(63u, pc.tex_slot)]" _part_bb_src "${_part_bb_src}")
    file(WRITE "${_part_bb_fallback_frag}" "${_part_bb_src}")

    set(_terrain_frag "${CMAKE_SOURCE_DIR}/shaders/terrain.frag")
    set(_terrain_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/terrain_fallback.frag")
    set(_terrain_base_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/terrain_base.frag")
    set(_terrain_base_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/terrain_base_fallback.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_terrain_frag}")
    file(READ "${_terrain_frag}" _terrain_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _terrain_fb "${_terrain_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _terrain_fb "${_terrain_fb}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _terrain_fb "${_terrain_fb}")
    file(WRITE "${_terrain_fallback_frag}" "${_terrain_fb}")

    string(REPLACE "layout(location = 1) out vec2 out_velocity;" "" _terrain_base "${_terrain_src}")
    string(REPLACE "layout(location = 2) out vec4 out_normal_roughness;" "" _terrain_base "${_terrain_base}")
    string(REPLACE "layout(location = 3) out float out_reactive;" "" _terrain_base "${_terrain_base}")
    string(REGEX REPLACE "//TERRAIN_NEXTGEN_OUTPUTS_BEGIN.*//TERRAIN_NEXTGEN_OUTPUTS_END" "" _terrain_base "${_terrain_base}")
    file(WRITE "${_terrain_base_frag}" "${_terrain_base}")

    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _terrain_base_fb "${_terrain_base}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _terrain_base_fb "${_terrain_base_fb}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _terrain_base_fb "${_terrain_base_fb}")
    file(WRITE "${_terrain_base_fallback_frag}" "${_terrain_base_fb}")

    set(_foliage_frag "${CMAKE_SOURCE_DIR}/shaders/foliage.frag")
    set(_foliage_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/foliage_fallback.frag")
    set(_foliage_base_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/foliage_base.frag")
    set(_foliage_base_fallback_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/foliage_base_fallback.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_foliage_frag}")
    file(READ "${_foliage_frag}" _foliage_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _foliage_fb "${_foliage_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _foliage_fb "${_foliage_fb}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _foliage_fb "${_foliage_fb}")
    file(WRITE "${_foliage_fallback_frag}" "${_foliage_fb}")

    string(REPLACE "layout(location = 1) out vec2 out_velocity;" "" _foliage_base "${_foliage_src}")
    string(REPLACE "layout(location = 2) out vec4 out_normal_roughness;" "" _foliage_base "${_foliage_base}")
    string(REPLACE "layout(location = 3) out float out_reactive;" "" _foliage_base "${_foliage_base}")
    string(REGEX REPLACE "//FOLIAGE_NEXTGEN_OUTPUTS_BEGIN.*//FOLIAGE_NEXTGEN_OUTPUTS_END" "" _foliage_base "${_foliage_base}")
    file(WRITE "${_foliage_base_frag}" "${_foliage_base}")

    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _foliage_base_fb "${_foliage_base}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _foliage_base_fb "${_foliage_base_fb}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _foliage_base_fb "${_foliage_base_fb}")
    file(WRITE "${_foliage_base_fallback_frag}" "${_foliage_base_fb}")

    set(_gi_vox_comp "${CMAKE_SOURCE_DIR}/shaders/gi_voxelize.comp")
    set(_gi_vox_fallback_comp "${CMAKE_CURRENT_BINARY_DIR}/generated/gi_voxelize_fallback.comp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gi_vox_comp}")
    file(READ "${_gi_vox_comp}" _gi_vox_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _gi_vox_src "${_gi_vox_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _gi_vox_src "${_gi_vox_src}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _gi_vox_src "${_gi_vox_src}")
    file(WRITE "${_gi_vox_fallback_comp}" "${_gi_vox_src}")

    set(_rt_rchit "${CMAKE_SOURCE_DIR}/shaders/rt_reflections.rchit")
    set(_rt_rchit_fallback "${CMAKE_CURRENT_BINARY_DIR}/generated/rt_reflections_fallback.rchit")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rt_rchit}")
    file(READ "${_rt_rchit}" _rt_rchit_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _rt_rchit_src "${_rt_rchit_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _rt_rchit_src "${_rt_rchit_src}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _rt_rchit_src "${_rt_rchit_src}")
    file(WRITE "${_rt_rchit_fallback}" "${_rt_rchit_src}")

    set(_rt_gi_comp "${CMAKE_SOURCE_DIR}/shaders/rt_gi_trace.comp")
    set(_rt_gi_fallback_comp "${CMAKE_CURRENT_BINARY_DIR}/generated/rt_gi_trace_fallback.comp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rt_gi_comp}")
    file(READ "${_rt_gi_comp}" _rt_gi_src)
    string(REPLACE "#extension GL_EXT_nonuniform_qualifier : require" "// non-bindless fallback" _rt_gi_src "${_rt_gi_src}")
    string(REPLACE "sampler2D bindless_textures[1024];" "sampler2D bindless_textures[64];" _rt_gi_src "${_rt_gi_src}")
    string(REPLACE "nonuniformEXT(" "min(63u, " _rt_gi_src "${_rt_gi_src}")
    file(WRITE "${_rt_gi_fallback_comp}" "${_rt_gi_src}")

    set(_hair_frag "${CMAKE_SOURCE_DIR}/shaders/hair_strand.frag")
    set(_hair_base_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/hair_strand_base.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hair_frag}")
    file(READ "${_hair_frag}" _hair_src)
    string(REPLACE "layout(location = 1) out vec2 out_velocity;" "" _hair_base "${_hair_src}")
    string(REPLACE "layout(location = 2) out vec4 out_normal_roughness;" "" _hair_base "${_hair_base}")
    string(REPLACE "layout(location = 3) out float out_reactive;" "" _hair_base "${_hair_base}")
    string(REGEX REPLACE "//HAIR_NEXTGEN_OUTPUTS_BEGIN.*//HAIR_NEXTGEN_OUTPUTS_END" "" _hair_base "${_hair_base}")
    file(WRITE "${_hair_base_frag}" "${_hair_base}")

    set(_err_fb_frag "${CMAKE_SOURCE_DIR}/shaders/pbr_error_fallback.frag")
    set(_err_fb_blend_frag "${CMAKE_CURRENT_BINARY_DIR}/generated/pbr_error_fallback_blend.frag")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_err_fb_frag}")
    file(READ "${_err_fb_frag}" _err_fb_src)
    string(REPLACE "layout(location = 1) out vec2 out_velocity;" "layout(location = 1) out float out_reactive;" _err_fb_blend "${_err_fb_src}")
    string(REPLACE "layout(location = 2) out vec4 out_normal_roughness;" "layout(location = 2) out float out_transparency;" _err_fb_blend "${_err_fb_blend}")
    string(REPLACE "layout(location = 3) out float out_reactive;" "" _err_fb_blend "${_err_fb_blend}")
    string(REGEX REPLACE "//ERR_FB_MRT_BEGIN.*//ERR_FB_MRT_END" "out_reactive = 0.5;\n    out_transparency = 0.5;" _err_fb_blend "${_err_fb_blend}")
    file(WRITE "${_err_fb_blend_frag}" "${_err_fb_blend}")

    stratum_compile_shaders(
        TARGET stratum_render
        SHADERS
            "${CMAKE_SOURCE_DIR}/shaders/cull.comp"
            "${CMAKE_SOURCE_DIR}/shaders/meshlet_cull.comp"
            "${CMAKE_SOURCE_DIR}/shaders/shadow.vert"
            "${CMAKE_SOURCE_DIR}/shaders/shadow_matrix.vert"
            "${CMAKE_SOURCE_DIR}/shaders/ibl_prefilter.comp"
            "${CMAKE_SOURCE_DIR}/shaders/light_cluster.comp"
            "${CMAKE_SOURCE_DIR}/shaders/pbr.vert"
            "${CMAKE_SOURCE_DIR}/shaders/pbr.frag"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.vert"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_nextgen.frag"
            "${_pbr_ng_fallback_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_custom.vert"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_error_fallback.frag"
            "${_err_fb_blend_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_transparent.vert"
            "${CMAKE_SOURCE_DIR}/shaders/pbr_transparent.frag"
            "${_pbr_tr_fallback_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/particles.comp"
            "${CMAKE_SOURCE_DIR}/shaders/particle_billboard.vert"
            "${CMAKE_SOURCE_DIR}/shaders/particle_billboard.frag"
            "${CMAKE_SOURCE_DIR}/shaders/particle_mesh.vert"
            "${CMAKE_SOURCE_DIR}/shaders/particle_mesh.frag"
            "${_part_bb_fallback_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/terrain.vert"
            "${CMAKE_SOURCE_DIR}/shaders/terrain.frag"
            "${_terrain_fallback_frag}"
            "${_terrain_base_frag}"
            "${_terrain_base_fallback_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/terrain_shadow.vert"
            "${CMAKE_SOURCE_DIR}/shaders/foliage_cull.comp"
            "${CMAKE_SOURCE_DIR}/shaders/foliage.vert"
            "${CMAKE_SOURCE_DIR}/shaders/foliage.frag"
            "${_foliage_fallback_frag}"
            "${_foliage_base_frag}"
            "${_foliage_base_fallback_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/foliage_shadow.vert"
            "${CMAKE_SOURCE_DIR}/shaders/gi_probe.comp"
            "${CMAKE_SOURCE_DIR}/shaders/gi_voxelize.comp"
            "${_gi_vox_fallback_comp}"
            "${CMAKE_SOURCE_DIR}/shaders/gi_trace_probes.comp"
            "${CMAKE_SOURCE_DIR}/shaders/gi_probe_update.comp"
            "${CMAKE_SOURCE_DIR}/shaders/hiz_build.comp"
            "${CMAKE_SOURCE_DIR}/shaders/vgeo_cull.comp"
            "${CMAKE_SOURCE_DIR}/shaders/vgeo.task"
            "${CMAKE_SOURCE_DIR}/shaders/vgeo.mesh"
            "${CMAKE_SOURCE_DIR}/shaders/vgeo_indirect.vert"
            "${CMAKE_SOURCE_DIR}/shaders/vt_feedback_resolve.comp"
            "${CMAKE_SOURCE_DIR}/shaders/rt_shadows.comp"
            "${CMAKE_SOURCE_DIR}/shaders/rt_denoise.comp"
            "${CMAKE_SOURCE_DIR}/shaders/rt_gi_trace.comp"
            "${_rt_gi_fallback_comp}"
            "${CMAKE_SOURCE_DIR}/shaders/rt_reflections.rgen"
            "${CMAKE_SOURCE_DIR}/shaders/rt_reflections.rmiss"
            "${CMAKE_SOURCE_DIR}/shaders/rt_reflections.rchit"
            "${_rt_rchit_fallback}"
            "${CMAKE_SOURCE_DIR}/shaders/ssr.comp"
            "${CMAKE_SOURCE_DIR}/shaders/ssao.comp"
            "${CMAKE_SOURCE_DIR}/shaders/ssao_blur.comp"
            "${CMAKE_SOURCE_DIR}/shaders/bloom_downsample.comp"
            "${CMAKE_SOURCE_DIR}/shaders/bloom_upsample.comp"
            "${CMAKE_SOURCE_DIR}/shaders/taa.comp"
            "${CMAKE_SOURCE_DIR}/shaders/upscale_prepare.comp"
            "${CMAKE_SOURCE_DIR}/shaders/upscale_accumulate.comp"
            "${CMAKE_SOURCE_DIR}/shaders/upscale_rcas.comp"
            "${CMAKE_SOURCE_DIR}/shaders/cloth_sim.comp"
            "${CMAKE_SOURCE_DIR}/shaders/hair_sim.comp"
            "${CMAKE_SOURCE_DIR}/shaders/hair_strand.vert"
            "${CMAKE_SOURCE_DIR}/shaders/hair_strand.frag"
            "${_hair_base_frag}"
            "${CMAKE_SOURCE_DIR}/shaders/hair_shadow.vert"
            "${CMAKE_SOURCE_DIR}/shaders/atmo_transmittance.comp"
            "${CMAKE_SOURCE_DIR}/shaders/atmo_multiscatter.comp"
            "${CMAKE_SOURCE_DIR}/shaders/atmo_skyview.comp"
            "${CMAKE_SOURCE_DIR}/shaders/atmo_aerial.comp"
            "${CMAKE_SOURCE_DIR}/shaders/cloud_noise.comp"
            "${CMAKE_SOURCE_DIR}/shaders/volumetric_clouds.comp"
            "${CMAKE_SOURCE_DIR}/shaders/sky_composite.comp"
            "${CMAKE_SOURCE_DIR}/shaders/debug_line.vert"
            "${CMAKE_SOURCE_DIR}/shaders/debug_line.frag"
            "${CMAKE_SOURCE_DIR}/shaders/tonemap.comp"
        HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_shaders.hpp"
        NAMESPACE stratum::render::shaders
    )
endif()
