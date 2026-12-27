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

    add_test(NAME test_render COMMAND test_render)
endif()
