add_executable(test_replay
    test_replay.cpp
)

target_compile_features(test_replay PRIVATE cxx_std_23)

target_link_libraries(test_replay
    PRIVATE
        stratum_runtime_cpu
)

add_test(NAME test_replay COMMAND test_replay)

add_executable(test_simulation_parity
    test_simulation_parity.cpp
)

target_compile_features(test_simulation_parity PRIVATE cxx_std_23)

target_link_libraries(test_simulation_parity
    PRIVATE
        stratum_runtime_cpu
        stratum_mcp_core
)

target_compile_definitions(test_simulation_parity
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(TARGET sample_plugin)
    target_compile_definitions(test_simulation_parity
        PRIVATE
            STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
    )
    add_dependencies(test_simulation_parity sample_plugin)
endif()

add_test(NAME test_simulation_parity COMMAND test_simulation_parity)

add_executable(test_soak_stability
    test_soak_stability.cpp
)

target_compile_features(test_soak_stability PRIVATE cxx_std_23)

target_link_libraries(test_soak_stability
    PRIVATE
        stratum_runtime_cpu
        stratum_rhi_core
)

target_compile_definitions(test_soak_stability
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_test(NAME test_soak_stability COMMAND test_soak_stability)

add_executable(test_soak_stability_cpu
    test_soak_stability_cpu.cpp
)

target_compile_features(test_soak_stability_cpu PRIVATE cxx_std_23)

target_link_libraries(test_soak_stability_cpu
    PRIVATE
        stratum_runtime_cpu
        stratum_rhi_core
)

target_compile_definitions(test_soak_stability_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

if(TARGET stratum_cli)
    target_compile_definitions(test_soak_stability_cpu
        PRIVATE
            STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
    )
    add_dependencies(test_soak_stability_cpu stratum_cli)
endif()

stratum_count_cpp_heap(test_soak_stability_cpu)

add_test(NAME test_soak_stability_cpu COMMAND test_soak_stability_cpu)

add_executable(test_real_time_pacer
    test_real_time_pacer.cpp
)

target_compile_features(test_real_time_pacer PRIVATE cxx_std_23)

target_link_libraries(test_real_time_pacer
    PRIVATE
        stratum_runtime_cpu
)

stratum_count_cpp_heap(test_real_time_pacer)

add_test(NAME test_real_time_pacer COMMAND test_real_time_pacer)

add_executable(test_streaming_stress_cpu
    test_streaming_stress_cpu.cpp
)

target_compile_features(test_streaming_stress_cpu PRIVATE cxx_std_23)

target_link_libraries(test_streaming_stress_cpu
    PRIVATE
        stratum_runtime_cpu
        stratum_mcp_core
)

target_compile_definitions(test_streaming_stress_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_test(NAME test_streaming_stress_cpu COMMAND test_streaming_stress_cpu)

add_executable(test_gameplay_debugger_cpu
    test_gameplay_debugger_cpu.cpp
)

target_compile_features(test_gameplay_debugger_cpu PRIVATE cxx_std_23)

target_link_libraries(test_gameplay_debugger_cpu
    PRIVATE
        stratum_runtime_cpu
        stratum_mcp_core
)

target_compile_definitions(test_gameplay_debugger_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

if(TARGET stratum_cli)
    target_compile_definitions(test_gameplay_debugger_cpu
        PRIVATE
            STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
    )
    add_dependencies(test_gameplay_debugger_cpu stratum_cli)
endif()

add_test(NAME test_gameplay_debugger_cpu COMMAND test_gameplay_debugger_cpu)

if(NOT STRATUM_NO_VULKAN)
    add_executable(test_runtime
        test_runtime.cpp
    )

    add_dependencies(test_runtime
        test_module_v1
        test_module_v2
    )

    target_compile_features(test_runtime PRIVATE cxx_std_23)

    target_link_libraries(test_runtime
        PRIVATE
            stratum_runtime
    )

    target_compile_definitions(test_runtime
        PRIVATE
            STRATUM_TEST_MODULE_V1="$<TARGET_FILE:test_module_v1>"
            STRATUM_TEST_MODULE_V2="$<TARGET_FILE:test_module_v2>"
    )

    add_test(NAME test_runtime COMMAND test_runtime)

    add_executable(test_soak_stability_gpu
        test_soak_stability_gpu.cpp
    )

    target_compile_features(test_soak_stability_gpu PRIVATE cxx_std_23)

    target_link_libraries(test_soak_stability_gpu
        PRIVATE
            stratum_runtime
    )

    target_compile_definitions(test_soak_stability_gpu
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
    )

    if(TARGET stratum_cli)
        target_compile_definitions(test_soak_stability_gpu
            PRIVATE
                STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        )
        add_dependencies(test_soak_stability_gpu stratum_cli)
    endif()

    stratum_count_cpp_heap(test_soak_stability_gpu)

    add_test(NAME test_soak_stability_gpu COMMAND test_soak_stability_gpu)
endif()
