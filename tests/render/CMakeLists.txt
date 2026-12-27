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
