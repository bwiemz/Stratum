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
)

add_test(NAME test_assets_scene COMMAND test_assets_scene)
