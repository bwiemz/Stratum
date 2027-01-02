add_executable(test_lighting_cpu
    test_lighting_cpu.cpp
)

target_link_libraries(test_lighting_cpu
    PRIVATE
        stratum_lighting_core
        stratum_scene
        stratum_mcp_core
)

add_test(NAME test_lighting_cpu COMMAND test_lighting_cpu)

add_executable(test_gi_cpu
    test_gi_cpu.cpp
)

target_link_libraries(test_gi_cpu
    PRIVATE
        stratum_lighting_core
)

add_test(NAME test_gi_cpu COMMAND test_gi_cpu)

add_executable(test_rt_cpu
    test_rt_cpu.cpp
)

target_link_libraries(test_rt_cpu
    PRIVATE
        stratum_lighting_core
)

add_test(NAME test_rt_cpu COMMAND test_rt_cpu)

add_executable(test_upscaler_cpu
    test_upscaler_cpu.cpp
)

target_link_libraries(test_upscaler_cpu
    PRIVATE
        stratum_lighting_core
        stratum_rhi_core
)

add_test(NAME test_upscaler_cpu COMMAND test_upscaler_cpu)

add_executable(test_atmosphere_cpu
    test_atmosphere_cpu.cpp
)

target_link_libraries(test_atmosphere_cpu
    PRIVATE
        stratum_lighting_core
        stratum_scene
)

add_test(NAME test_atmosphere_cpu COMMAND test_atmosphere_cpu)

add_executable(test_pipeline_cache_cpu
    test_pipeline_cache_cpu.cpp
)

target_link_libraries(test_pipeline_cache_cpu
    PRIVATE
        stratum_rhi_core
)

add_test(NAME test_pipeline_cache_cpu COMMAND test_pipeline_cache_cpu)

add_executable(test_rhi_backends_cpu
    test_rhi_backends_cpu.cpp
)

target_link_libraries(test_rhi_backends_cpu
    PRIVATE
        stratum_rhi_core
)

if(NOT STRATUM_NO_VULKAN)
    target_compile_definitions(test_rhi_backends_cpu
        PRIVATE
            STRATUM_COMPILED_SHADERS_DIR="${CMAKE_BINARY_DIR}/src/render/shaders"
    )
    add_dependencies(test_rhi_backends_cpu stratum_render)
endif()

add_test(NAME test_rhi_backends_cpu COMMAND test_rhi_backends_cpu)

add_executable(test_visual_regression_cpu
    test_visual_regression_cpu.cpp
)

target_compile_features(test_visual_regression_cpu PRIVATE cxx_std_23)

target_link_libraries(test_visual_regression_cpu
    PRIVATE
        stratum_runtime_cpu
)

target_compile_definitions(test_visual_regression_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_visual_regression_cpu COMMAND test_visual_regression_cpu)

add_executable(test_material_shader_debug_cpu
    test_material_shader_debug_cpu.cpp
)

target_compile_features(test_material_shader_debug_cpu PRIVATE cxx_std_23)

target_link_libraries(test_material_shader_debug_cpu
    PRIVATE
        stratum_scene
        stratum_rhi_core
        stratum_mcp_core
)

target_compile_definitions(test_material_shader_debug_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_material_shader_debug_cpu stratum_cli)

add_test(NAME test_material_shader_debug_cpu COMMAND test_material_shader_debug_cpu)

add_library(solaris_frame_dbg_plugin SHARED
    "${CMAKE_SOURCE_DIR}/samples/solaris_vanguard/plugin/solaris_vanguard_plugin.cpp"
)
target_compile_features(solaris_frame_dbg_plugin PRIVATE cxx_std_23)
target_link_libraries(solaris_frame_dbg_plugin PRIVATE StratumPluginAPI)

add_executable(test_hardware_validation_cpu
    test_hardware_validation_cpu.cpp
)

target_compile_features(test_hardware_validation_cpu PRIVATE cxx_std_23)

target_link_libraries(test_hardware_validation_cpu
    PRIVATE
        stratum_runtime_cpu
        stratum_mcp_core
)

target_compile_definitions(test_hardware_validation_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_dependencies(test_hardware_validation_cpu solaris_frame_dbg_plugin)

add_test(NAME test_hardware_validation_cpu COMMAND test_hardware_validation_cpu)

if(NOT STRATUM_NO_VULKAN)
    add_executable(test_render
        test_render.cpp
    )

    target_link_libraries(test_render
        PRIVATE
            stratum_render
            stratum_scene
            stratum_ui
            stratum_animation
    )

    target_compile_definitions(test_render
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )

    add_test(NAME test_render COMMAND test_render)

    add_executable(test_visual_regression_gpu
        test_visual_regression_gpu.cpp
    )

    target_compile_features(test_visual_regression_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_visual_regression_gpu
        PRIVATE
            stratum_runtime
    )

    target_compile_definitions(test_visual_regression_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_visual_regression_gpu stratum_cli)
    if(TARGET aether_game_plugin)
        add_dependencies(test_visual_regression_gpu aether_game_plugin)
    endif()

    add_test(NAME test_visual_regression_gpu COMMAND test_visual_regression_gpu)

    add_executable(test_vulkan_hardware_validation
        test_vulkan_hardware_validation.cpp
    )

    target_compile_features(test_vulkan_hardware_validation PRIVATE cxx_std_23)

    target_link_libraries(test_vulkan_hardware_validation
        PRIVATE
            stratum_runtime
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_vulkan_hardware_validation
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_vulkan_hardware_validation stratum_cli)
    if(TARGET aether_citadel)
        target_compile_definitions(test_vulkan_hardware_validation
            PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
        )
        add_dependencies(test_vulkan_hardware_validation aether_citadel)
    endif()
    if(TARGET aether_game_plugin)
        add_dependencies(test_vulkan_hardware_validation aether_game_plugin)
    endif()

    add_test(NAME test_vulkan_hardware_validation COMMAND test_vulkan_hardware_validation)

    add_executable(test_hardware_validation_gpu
        test_hardware_validation_gpu.cpp
    )

    target_compile_features(test_hardware_validation_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_hardware_validation_gpu
        PRIVATE
            stratum_runtime
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_hardware_validation_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_hardware_validation_gpu stratum_cli solaris_frame_dbg_plugin)

    add_test(NAME test_hardware_validation_gpu COMMAND test_hardware_validation_gpu)

    add_executable(test_frame_debugger_gpu
        test_frame_debugger_gpu.cpp
    )

    target_compile_features(test_frame_debugger_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_frame_debugger_gpu
        PRIVATE
            stratum_runtime
            stratum_editor
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_frame_debugger_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
            STRATUM_SOLARIS_PLUGIN_PATH="$<TARGET_FILE:solaris_frame_dbg_plugin>"
    )

    add_dependencies(test_frame_debugger_gpu stratum_cli solaris_frame_dbg_plugin)
    if(TARGET aether_game_plugin)
        target_compile_definitions(test_frame_debugger_gpu
            PRIVATE
                STRATUM_AETHER_PLUGIN_PATH="$<TARGET_FILE:aether_game_plugin>"
        )
        add_dependencies(test_frame_debugger_gpu aether_game_plugin)
    endif()

    add_test(NAME test_frame_debugger_gpu COMMAND test_frame_debugger_gpu)

    add_executable(test_material_shader_debug_gpu
        test_material_shader_debug_gpu.cpp
    )

    target_compile_features(test_material_shader_debug_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_material_shader_debug_gpu
        PRIVATE
            stratum_runtime
            stratum_editor
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_material_shader_debug_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_material_shader_debug_gpu stratum_cli)

    add_test(NAME test_material_shader_debug_gpu COMMAND test_material_shader_debug_gpu)

    add_executable(test_pipeline_prewarm_gpu
        test_pipeline_prewarm_gpu.cpp
    )

    target_compile_features(test_pipeline_prewarm_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_pipeline_prewarm_gpu
        PRIVATE
            stratum_runtime
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_pipeline_prewarm_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_pipeline_prewarm_gpu stratum_cli)
    if(TARGET aether_citadel)
        target_compile_definitions(test_pipeline_prewarm_gpu
            PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
        )
        add_dependencies(test_pipeline_prewarm_gpu aether_citadel)
    endif()
    if(TARGET aether_game_plugin)
        target_compile_definitions(test_pipeline_prewarm_gpu
            PRIVATE
                STRATUM_AETHER_PLUGIN_PATH="$<TARGET_FILE:aether_game_plugin>"
        )
        add_dependencies(test_pipeline_prewarm_gpu aether_game_plugin)
    endif()

    add_test(NAME test_pipeline_prewarm_gpu COMMAND test_pipeline_prewarm_gpu)

    add_executable(test_cinematic_sequencer_gpu
        test_cinematic_sequencer_gpu.cpp
    )

    target_compile_features(test_cinematic_sequencer_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_cinematic_sequencer_gpu
        PRIVATE
            stratum_runtime
            stratum_editor
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_cinematic_sequencer_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_cinematic_sequencer_gpu stratum_cli)
    if(TARGET aether_game_plugin)
        add_dependencies(test_cinematic_sequencer_gpu aether_game_plugin)
    endif()

    add_test(NAME test_cinematic_sequencer_gpu COMMAND test_cinematic_sequencer_gpu)

    # Stands for an installed vendor library in test_upscaler_gpu.
    add_library(fake_xess_library SHARED
        fake_xess_library.cpp
    )
    target_include_directories(fake_xess_library PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(fake_xess_library PRIVATE cxx_std_23)

    add_executable(test_upscaler_gpu
        test_upscaler_gpu.cpp
    )

    target_compile_features(test_upscaler_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_upscaler_gpu
        PRIVATE
            stratum_runtime
            stratum_editor
            stratum_mcp
            stratum_scene
    )

    target_compile_definitions(test_upscaler_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    target_compile_definitions(test_upscaler_gpu
        PRIVATE
            STRATUM_FAKE_XESS_LIBRARY="$<TARGET_FILE:fake_xess_library>"
    )
    add_dependencies(test_upscaler_gpu stratum_cli fake_xess_library)
    if(TARGET aether_citadel)
        target_compile_definitions(test_upscaler_gpu
            PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
        )
        add_dependencies(test_upscaler_gpu aether_citadel)
    endif()
    if(TARGET aether_game_plugin)
        add_dependencies(test_upscaler_gpu aether_game_plugin)
    endif()
    if(TARGET solaris_vanguard)
        target_compile_definitions(test_upscaler_gpu
            PRIVATE
                STRATUM_SOLARIS_VANGUARD_PATH="$<TARGET_FILE:solaris_vanguard>"
        )
        add_dependencies(test_upscaler_gpu solaris_vanguard)
    endif()
    if(TARGET solaris_vanguard_plugin)
        add_dependencies(test_upscaler_gpu solaris_vanguard_plugin)
    endif()

    add_test(NAME test_upscaler_gpu COMMAND test_upscaler_gpu)

    add_executable(test_backend_maturity_gpu
        test_backend_maturity_gpu.cpp
    )

    target_compile_features(test_backend_maturity_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_backend_maturity_gpu
        PRIVATE
            stratum_render
    )

    target_compile_definitions(test_backend_maturity_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_COMPILED_SHADERS_DIR="${CMAKE_BINARY_DIR}/share/stratum/shaders"
    )

    add_dependencies(test_backend_maturity_gpu stratum_render stratum_ui stratum_animation)

    add_test(NAME test_backend_maturity_gpu COMMAND test_backend_maturity_gpu)

    add_executable(test_pcg_environment_gpu
        test_pcg_environment_gpu.cpp
    )

    target_compile_features(test_pcg_environment_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_pcg_environment_gpu
        PRIVATE
            stratum_world
            stratum_runtime
            stratum_render
    )

    target_compile_definitions(test_pcg_environment_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
    )

    add_test(NAME test_pcg_environment_gpu COMMAND test_pcg_environment_gpu)

    add_executable(test_large_world_coords_gpu
        test_large_world_coords_gpu.cpp
    )

    target_compile_features(test_large_world_coords_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_large_world_coords_gpu
        PRIVATE
            stratum_world
            stratum_runtime
            stratum_render
    )

    target_compile_definitions(test_large_world_coords_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
            STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
    )

    add_dependencies(test_large_world_coords_gpu stratum_cli)

    add_test(NAME test_large_world_coords_gpu COMMAND test_large_world_coords_gpu)

    add_executable(test_destruction_env_gpu
        test_destruction_env_gpu.cpp
    )

    target_compile_features(test_destruction_env_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_destruction_env_gpu
        PRIVATE
            stratum_world
            stratum_runtime
            stratum_render
    )

    target_compile_definitions(test_destruction_env_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
    )

    add_test(NAME test_destruction_env_gpu COMMAND test_destruction_env_gpu)

    add_executable(test_vfx_authoring_gpu
        test_vfx_authoring_gpu.cpp
    )

    target_compile_features(test_vfx_authoring_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_vfx_authoring_gpu
        PRIVATE
            stratum_particles_core
            stratum_render
            stratum_runtime
            stratum_editor
    )

    add_test(NAME test_vfx_authoring_gpu COMMAND test_vfx_authoring_gpu)
endif()
