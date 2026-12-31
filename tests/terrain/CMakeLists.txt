add_executable(test_terrain_cpu
    test_terrain_cpu.cpp
)

target_link_libraries(test_terrain_cpu
    PRIVATE
        stratum_terrain_core
        stratum_physics
        stratum_nav
        stratum_scene
        stratum_editor_core
        stratum_mcp_core
)

add_test(NAME test_terrain_cpu COMMAND test_terrain_cpu)

add_executable(test_foliage_cpu
    test_foliage_cpu.cpp
)

target_link_libraries(test_foliage_cpu
    PRIVATE
        stratum_terrain_core
        stratum_scene
        stratum_editor_core
        stratum_mcp_core
)

add_test(NAME test_foliage_cpu COMMAND test_foliage_cpu)

add_executable(test_pcg_environment_cpu
    test_pcg_environment_cpu.cpp
)

target_compile_features(test_pcg_environment_cpu PRIVATE cxx_std_23)

target_link_libraries(test_pcg_environment_cpu
    PRIVATE
        stratum_world
        stratum_runtime_cpu
)

target_compile_definitions(test_pcg_environment_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_pcg_environment_cpu stratum_cli)

add_test(NAME test_pcg_environment_cpu COMMAND test_pcg_environment_cpu)

add_executable(test_destruction_env_cpu
    test_destruction_env_cpu.cpp
)

target_compile_features(test_destruction_env_cpu PRIVATE cxx_std_23)

target_link_libraries(test_destruction_env_cpu
    PRIVATE
        stratum_world
        stratum_runtime_cpu
)

target_compile_definitions(test_destruction_env_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_test(NAME test_destruction_env_cpu COMMAND test_destruction_env_cpu)

add_executable(test_collab_world_cpu
    test_collab_world_cpu.cpp
)

target_compile_features(test_collab_world_cpu PRIVATE cxx_std_23)

target_link_libraries(test_collab_world_cpu
    PRIVATE
        stratum_world
        stratum_runtime_cpu
        stratum_mcp_core
        stratum_assets
)

target_compile_definitions(test_collab_world_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_collab_world_cpu stratum_cli)

add_test(NAME test_collab_world_cpu COMMAND test_collab_world_cpu)
