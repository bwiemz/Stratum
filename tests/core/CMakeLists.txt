add_executable(test_core
    test_core.cpp
)

target_link_libraries(test_core PRIVATE stratum_core)

add_test(NAME test_core COMMAND test_core)

add_executable(test_profiler
    test_profiler.cpp
)

target_link_libraries(test_profiler PRIVATE stratum_core)

add_test(NAME test_profiler COMMAND test_profiler)

add_executable(test_crash_reporter
    test_crash_reporter.cpp
)

target_link_libraries(test_crash_reporter PRIVATE stratum_core stratum_scene)

add_test(NAME test_crash_reporter COMMAND test_crash_reporter)

add_executable(test_frame_debugger_cpu
    test_frame_debugger_cpu.cpp
)

target_link_libraries(test_frame_debugger_cpu
    PRIVATE
        stratum_core
        stratum_assets
        stratum_scene
)
if(STRATUM_NO_VULKAN)
    target_link_libraries(test_frame_debugger_cpu PRIVATE stratum_runtime_cpu)
else()
    target_link_libraries(test_frame_debugger_cpu PRIVATE stratum_runtime)
endif()

target_compile_definitions(test_frame_debugger_cpu
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_test(NAME test_frame_debugger_cpu COMMAND test_frame_debugger_cpu)

add_executable(test_perf_budget_cpu
    test_perf_budget_cpu.cpp
)

target_link_libraries(test_perf_budget_cpu
    PRIVATE
        stratum_core
        stratum_assets
        stratum_scene
        stratum_mcp_core
)
if(STRATUM_NO_VULKAN)
    target_link_libraries(test_perf_budget_cpu PRIVATE stratum_runtime_cpu)
else()
    target_link_libraries(test_perf_budget_cpu PRIVATE stratum_runtime)
endif()

target_compile_definitions(test_perf_budget_cpu
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_perf_budget_cpu COMMAND test_perf_budget_cpu)

add_executable(test_large_world_coords_cpu
    test_large_world_coords_cpu.cpp
)

target_compile_features(test_large_world_coords_cpu PRIVATE cxx_std_23)

target_link_libraries(test_large_world_coords_cpu
    PRIVATE
        stratum_core
        stratum_assets
        stratum_scene
        stratum_world
        stratum_network
        stratum_runtime_cpu
)

target_compile_definitions(test_large_world_coords_cpu
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_large_world_coords_cpu stratum_cli)

add_test(NAME test_large_world_coords_cpu COMMAND test_large_world_coords_cpu)

# The benchmark library needs the Vulkan renderer.
if(NOT STRATUM_NO_VULKAN)
    add_executable(test_perf_regression
        test_perf_regression.cpp
    )

    target_link_libraries(test_perf_regression PRIVATE stratum_bench_lib)

    add_test(NAME test_perf_regression COMMAND test_perf_regression)
endif()
