add_library(stratum_runtime_cpu STATIC
    fixed_step_clock.cpp
    gameplay_debugger.cpp
    input_buffer.cpp
    real_time_pacer.cpp
    replay.cpp
    sequence_player.cpp
    simulation_save.cpp
    simulation_session.cpp
    soak_harness.cpp
    visual_regression_software.cpp
    world_streamer.cpp
    ../render/hardware_validation_core.cpp
)

if(STRATUM_NO_VULKAN)
    target_sources(stratum_runtime_cpu PRIVATE
        engine_runtime_cpu.cpp
        sequence_exporter.cpp
    )
endif()

add_library(Stratum::stratum_runtime_cpu ALIAS stratum_runtime_cpu)

target_include_directories(stratum_runtime_cpu
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_runtime_cpu PUBLIC cxx_std_23)

target_link_libraries(stratum_runtime_cpu
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_platform
        stratum_assets
        stratum_terrain_core
        stratum_rhi_core
        stratum_lighting_core
        stratum_physics
        stratum_scene
        stratum_particles_core
        stratum_nav
        stratum_world
        stratum_animation_core
        stratum_ai
        stratum_plugin
        stratum_audio
        stratum_scripting
        stratum_ui_core
)

if(NOT STRATUM_NO_VULKAN)
    add_library(stratum_runtime STATIC
        engine_runtime.cpp
        sequence_exporter.cpp
        soak_harness_gpu.cpp
        ../render/hardware_validation.cpp
    )

    add_library(Stratum::stratum_runtime ALIAS stratum_runtime)

    target_include_directories(stratum_runtime
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_runtime PUBLIC cxx_std_23)

    target_link_libraries(stratum_runtime
        PUBLIC
            stratum_runtime_cpu
            stratum_assets
            stratum_scene
            stratum_nav
            stratum_ai
            stratum_plugin
            stratum_particles_core
            stratum_render
            stratum_animation
            stratum_audio
            stratum_scripting
            stratum_network
            stratum_ui
    )
endif()
