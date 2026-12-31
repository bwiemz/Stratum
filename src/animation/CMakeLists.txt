add_library(stratum_animation_core STATIC
    anim_graph.cpp
    animation_cpu.cpp
    skeleton.cpp
    clip.cpp
    blending.cpp
    state_machine.cpp
    blend_space.cpp
    ik.cpp
    inertializer.cpp
    motion_matching.cpp
    procedural_ik.cpp
    retargeter.cpp
    control_rig.cpp
    motion_warping.cpp
    root_motion.cpp
    layers.cpp
    gltf_skin.cpp
)

add_library(Stratum::stratum_animation_core ALIAS stratum_animation_core)

target_include_directories(stratum_animation_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_animation_core PUBLIC cxx_std_23)

target_link_libraries(stratum_animation_core
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_scene
        stratum_physics
)

if(NOT STRATUM_NO_VULKAN)
    add_library(stratum_animation STATIC
        skinning_gpu.cpp
        animation_system.cpp
    )

    add_library(Stratum::stratum_animation ALIAS stratum_animation)

    target_include_directories(stratum_animation
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_animation PUBLIC cxx_std_23)

    target_link_libraries(stratum_animation
        PUBLIC
            stratum_animation_core
            stratum_render
    )

    stratum_compile_shaders(
        TARGET stratum_animation
        SHADERS
            "${CMAKE_SOURCE_DIR}/shaders/skinning.comp"
        HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_animation_shaders.hpp"
        NAMESPACE stratum::animation::shaders
    )
endif()
