add_library(stratum_runtime STATIC
    fixed_step_clock.cpp
    input_buffer.cpp
    engine_runtime.cpp
)

add_library(Stratum::stratum_runtime ALIAS stratum_runtime)

target_include_directories(stratum_runtime
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_runtime PUBLIC cxx_std_23)

target_link_libraries(stratum_runtime
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_platform
        stratum_assets
        stratum_scene
        stratum_render
        stratum_physics
        stratum_animation
        stratum_audio
        stratum_scripting
        stratum_network
)
