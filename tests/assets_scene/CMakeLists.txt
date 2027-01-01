add_executable(test_assets_scene
    test_assets_scene.cpp
)

target_link_libraries(test_assets_scene
    PRIVATE
        stratum_scene_cli
)

target_compile_definitions(test_assets_scene
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
)

add_test(NAME test_assets_scene COMMAND test_assets_scene)

add_executable(test_prefabs
    test_prefabs.cpp
)

target_link_libraries(test_prefabs
    PRIVATE
        stratum_scene_cli
        stratum_editor_core
)

add_test(NAME test_prefabs COMMAND test_prefabs)

add_executable(test_gltf_import
    test_gltf_import.cpp
)

target_link_libraries(test_gltf_import
    PRIVATE
        stratum_scene_cli
)

target_compile_definitions(test_gltf_import
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_gltf_import COMMAND test_gltf_import)

add_executable(test_blender_roundtrip
    test_blender_roundtrip.cpp
)

if(STRATUM_NO_VULKAN)
    target_link_libraries(test_blender_roundtrip
        PRIVATE
            stratum_scene_cli
            stratum_animation_core
            stratum_editor_core
            stratum_mcp_core
    )
    target_compile_definitions(test_blender_roundtrip PRIVATE STRATUM_NO_VULKAN=1)
else()
    target_link_libraries(test_blender_roundtrip
        PRIVATE
            stratum_scene_cli
            stratum_animation_core
            stratum_editor
            stratum_mcp_core
    )
endif()

target_compile_definitions(test_blender_roundtrip
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_blender_roundtrip COMMAND test_blender_roundtrip)

add_executable(test_world_partition
    test_world_partition.cpp
)

target_link_libraries(test_world_partition
    PRIVATE
        stratum_runtime_cpu
        stratum_scene_cli
        stratum_mcp_core
)

add_test(NAME test_world_partition COMMAND test_world_partition)

add_executable(test_residency
    test_residency.cpp
)

target_link_libraries(test_residency
    PRIVATE
        stratum_runtime_cpu
        stratum_scene
)

add_test(NAME test_residency COMMAND test_residency)

add_executable(test_save_game
    test_save_game.cpp
)

target_link_libraries(test_save_game
    PRIVATE
        stratum_scene
)

add_test(NAME test_save_game COMMAND test_save_game)

add_executable(test_scene_revision
    test_scene_revision.cpp
)

target_link_libraries(test_scene_revision
    PRIVATE
        stratum_scene_cli
)

target_compile_definitions(test_scene_revision
    PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_dependencies(test_scene_revision stratum_cli)

add_test(NAME test_scene_revision COMMAND test_scene_revision)

add_executable(test_material_graph
    test_material_graph.cpp
)

target_link_libraries(test_material_graph
    PRIVATE
        stratum_scene_cli
        stratum_editor_core
)

add_test(NAME test_material_graph COMMAND test_material_graph)

add_executable(test_sequence
    test_sequence.cpp
)

target_link_libraries(test_sequence
    PRIVATE
        stratum_runtime_cpu
        stratum_scene_cli
        stratum_editor_core
        stratum_mcp_core
)

add_test(NAME test_sequence COMMAND test_sequence)

add_executable(test_cinematic_sequencer_cpu
    test_cinematic_sequencer_cpu.cpp
)

if(STRATUM_NO_VULKAN)
    target_link_libraries(test_cinematic_sequencer_cpu
        PRIVATE
            stratum_runtime_cpu
            stratum_scene_cli
            stratum_editor_core
            stratum_mcp_core
    )
else()
    target_link_libraries(test_cinematic_sequencer_cpu
        PRIVATE
            stratum_runtime
            stratum_scene_cli
            stratum_editor_core
            stratum_mcp_core
    )
endif()

target_compile_definitions(test_cinematic_sequencer_cpu
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_cinematic_sequencer_cpu COMMAND test_cinematic_sequencer_cpu)

add_executable(test_virtual_geometry_cpu
    test_virtual_geometry_cpu.cpp
)

target_link_libraries(test_virtual_geometry_cpu
    PRIVATE
        stratum_assets
)

add_test(NAME test_virtual_geometry_cpu COMMAND test_virtual_geometry_cpu)

add_executable(test_virtual_texture_cpu
    test_virtual_texture_cpu.cpp
)

target_link_libraries(test_virtual_texture_cpu
    PRIVATE
        stratum_assets
)

add_test(NAME test_virtual_texture_cpu COMMAND test_virtual_texture_cpu)

add_executable(test_sdk_relocation_cpu
    test_sdk_relocation_cpu.cpp
)

target_link_libraries(test_sdk_relocation_cpu
    PRIVATE
        stratum_rhi_core
)

target_compile_definitions(test_sdk_relocation_cpu
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_sdk_relocation_cpu COMMAND test_sdk_relocation_cpu)

add_executable(test_second_sdk_game_cpu
    test_second_sdk_game_cpu.cpp
)

target_link_libraries(test_second_sdk_game_cpu
    PRIVATE
        stratum_rhi_core
        stratum_scene
)

target_compile_definitions(test_second_sdk_game_cpu
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_second_sdk_game_cpu COMMAND test_second_sdk_game_cpu)

add_executable(test_flagship_vertical_slice_cpu
    test_flagship_vertical_slice_cpu.cpp
)

target_link_libraries(test_flagship_vertical_slice_cpu
    PRIVATE
        stratum_rhi_core
        stratum_scene_cli
        stratum_editor_core
        stratum_runtime_cpu
)

target_compile_definitions(test_flagship_vertical_slice_cpu
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_TEST_CMAKE_GENERATOR="${CMAKE_GENERATOR}"
        STRATUM_TEST_BUILD_CONFIG="$<CONFIG>"
)

add_test(NAME test_flagship_vertical_slice_cpu COMMAND test_flagship_vertical_slice_cpu)
# It installs the SDK, builds the game and plays it ten times. Some CI machines run unoptimized world generation three
# times slower than others and need over 180 s for the scripted part alone, so the usual limit of 240 s is too close.
set_tests_properties(test_flagship_vertical_slice_cpu PROPERTIES TIMEOUT 480)

add_executable(test_frontiers_player_mode
    test_frontiers_player_mode.cpp
)

# The test starts an EngineRuntime, which is in a different library when the GPU parts are built.
target_link_libraries(test_frontiers_player_mode
    PRIVATE
        $<IF:$<TARGET_EXISTS:stratum_runtime>,stratum_runtime,stratum_runtime_cpu>
        stratum_scene
)

add_test(NAME test_frontiers_player_mode COMMAND test_frontiers_player_mode)

add_executable(test_deploy_verification
    test_deploy_verification.cpp
)

target_link_libraries(test_deploy_verification
    PRIVATE
        stratum_scene_cli
)

target_compile_definitions(test_deploy_verification
    PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_dependencies(test_deploy_verification stratum_cli)

add_test(NAME test_deploy_verification COMMAND test_deploy_verification)

add_executable(test_asset_dependency_cook_cpu
    test_asset_dependency_cook_cpu.cpp
)

target_link_libraries(test_asset_dependency_cook_cpu
    PRIVATE
        stratum_runtime_cpu
        stratum_scene_cli
        stratum_mcp_core
)

target_compile_definitions(test_asset_dependency_cook_cpu
    PRIVATE
        STRATUM_TEST_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_test(NAME test_asset_dependency_cook_cpu COMMAND test_asset_dependency_cook_cpu)
