add_executable(test_authoring_api
    test_authoring_api.cpp
)

target_compile_features(test_authoring_api PRIVATE cxx_std_23)
target_link_libraries(test_authoring_api PRIVATE stratum_mcp_core)
target_compile_definitions(test_authoring_api PRIVATE
    STRATUM_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
if(TARGET sample_plugin)
    target_compile_definitions(test_authoring_api PRIVATE
        STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
    )
    add_dependencies(test_authoring_api sample_plugin)
endif()

add_test(NAME test_authoring_api COMMAND test_authoring_api)

if(NOT STRATUM_NO_VULKAN)
    add_executable(test_mcp_server
        test_mcp_server.cpp
    )

    target_compile_features(test_mcp_server PRIVATE cxx_std_23)
    target_link_libraries(test_mcp_server
        PRIVATE
            stratum_mcp
            stratum_editor
            stratum_scene_cli
    )
    target_compile_definitions(test_mcp_server PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    if(TARGET sample_plugin)
        target_compile_definitions(test_mcp_server PRIVATE
            STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
        )
        add_dependencies(test_mcp_server sample_plugin)
    endif()
    add_dependencies(test_mcp_server stratum_cli)

    add_test(NAME test_mcp_server COMMAND test_mcp_server)
endif()
