add_library(stratum_animation STATIC
    skeleton.cpp
    clip.cpp
    blending.cpp
    state_machine.cpp
    gltf_skin.cpp
    skinning_gpu.cpp
    animation_system.cpp
)

add_library(Stratum::stratum_animation ALIAS stratum_animation)

target_include_directories(stratum_animation
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_animation PUBLIC cxx_std_23)

target_link_libraries(stratum_animation
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_render
)

stratum_compile_shaders(
    TARGET stratum_animation
    SHADERS
        "${CMAKE_SOURCE_DIR}/shaders/skinning.comp"
    HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_animation_shaders.hpp"
    NAMESPACE stratum::animation::shaders
)
