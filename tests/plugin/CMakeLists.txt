add_library(adversarial_plugin SHARED
    adversarial_plugin.cpp
)
target_link_libraries(adversarial_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(adversarial_plugin PRIVATE cxx_std_23)

add_library(same_name_fail_plugin SHARED
    same_name_fail_plugin.cpp
)
target_link_libraries(same_name_fail_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(same_name_fail_plugin PRIVATE cxx_std_23)

add_executable(test_plugin
    test_plugin.cpp
)

target_compile_features(test_plugin PRIVATE cxx_std_23)

target_link_libraries(test_plugin
    PRIVATE
        stratum_plugin
        stratum_mcp_core
        stratum_scene_cli
        stratum_assets
        stratum_ai
        stratum_core
)

target_compile_definitions(test_plugin
    PRIVATE
        STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
        STRATUM_BAD_VERSION_PLUGIN_PATH="$<TARGET_FILE:bad_version_plugin>"
        STRATUM_FAILING_LOAD_PLUGIN_PATH="$<TARGET_FILE:failing_load_plugin>"
        STRATUM_ADVERSARIAL_PLUGIN_PATH="$<TARGET_FILE:adversarial_plugin>"
        STRATUM_SAME_NAME_FAIL_PLUGIN_PATH="$<TARGET_FILE:same_name_fail_plugin>"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

add_dependencies(test_plugin
    sample_plugin
    bad_version_plugin
    failing_load_plugin
    adversarial_plugin
    same_name_fail_plugin
)

add_test(NAME test_plugin COMMAND test_plugin)
