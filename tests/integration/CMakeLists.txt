add_executable(test_integration
    test_integration.cpp
)

target_compile_features(test_integration PRIVATE cxx_std_23)

target_link_libraries(test_integration
    PRIVATE
        stratum_core
        stratum_scene
        stratum_editor
        stratum_mcp
)

target_compile_definitions(test_integration
    PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_ORBITAL_FOUNDRY_BIN="$<TARGET_FILE:orbital_foundry>"
        STRATUM_DEMO_BIN="$<TARGET_FILE:stratum_demo>"
        STRATUM_BENCH_BIN="$<TARGET_FILE:stratum_bench>"
        STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_dependencies(test_integration stratum_cli orbital_foundry stratum_demo stratum_bench sample_plugin)

add_test(NAME test_integration COMMAND test_integration)
# 56 end-to-end cases that build, package and run games: about 2 minutes on a desktop GPU and 25 minutes on a hosted
# CI runner with software Vulkan. This overrides the 240 s limit of the presets and CI, which suits single suites.
set_tests_properties(test_integration PROPERTIES TIMEOUT 3600)

add_executable(test_soak_gpu
    test_soak_gpu.cpp
)

target_compile_features(test_soak_gpu PRIVATE cxx_std_23)

target_link_libraries(test_soak_gpu
    PRIVATE
        stratum_runtime
)

target_compile_definitions(test_soak_gpu
    PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_dependencies(test_soak_gpu stratum_cli)

stratum_count_cpp_heap(test_soak_gpu)

add_test(NAME test_soak_gpu COMMAND test_soak_gpu)

add_executable(test_streaming_stress_gpu
    test_streaming_stress_gpu.cpp
)

target_compile_features(test_streaming_stress_gpu PRIVATE cxx_std_23)

target_link_libraries(test_streaming_stress_gpu
    PRIVATE
        stratum_runtime
)

target_compile_definitions(test_streaming_stress_gpu
    PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_dependencies(test_streaming_stress_gpu stratum_cli)

add_test(NAME test_streaming_stress_gpu COMMAND test_streaming_stress_gpu)

add_executable(test_sdk_relocation
    test_sdk_relocation.cpp
)

target_compile_features(test_sdk_relocation PRIVATE cxx_std_23)

target_link_libraries(test_sdk_relocation
    PRIVATE
        stratum_scene
        stratum_rhi_core
)

target_compile_definitions(test_sdk_relocation
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_sdk_relocation COMMAND test_sdk_relocation)

add_executable(test_second_sdk_game
    test_second_sdk_game.cpp
)

target_compile_features(test_second_sdk_game PRIVATE cxx_std_23)

target_link_libraries(test_second_sdk_game
    PRIVATE
        stratum_scene
        stratum_rhi_core
)

target_compile_definitions(test_second_sdk_game
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_second_sdk_game COMMAND test_second_sdk_game)

add_executable(test_flagship_vertical_slice
    test_flagship_vertical_slice.cpp
)

target_compile_features(test_flagship_vertical_slice PRIVATE cxx_std_23)

target_link_libraries(test_flagship_vertical_slice
    PRIVATE
        stratum_scene
        stratum_rhi_core
        stratum_render
)

target_compile_definitions(test_flagship_vertical_slice
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_flagship_vertical_slice COMMAND test_flagship_vertical_slice)
