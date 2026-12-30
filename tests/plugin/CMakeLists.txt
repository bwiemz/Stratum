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

add_library(upscaler_test_plugin SHARED
    upscaler_test_plugin.cpp
)
target_link_libraries(upscaler_test_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(upscaler_test_plugin PRIVATE cxx_std_23)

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
        STRATUM_UPSCALER_TEST_PLUGIN_PATH="$<TARGET_FILE:upscaler_test_plugin>"
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CXX_COMPILER="${CMAKE_CXX_COMPILER}"
        STRATUM_SANITIZER_MODE="${_stratum_sanitizer}"
)

add_dependencies(test_plugin
    sample_plugin
    bad_version_plugin
    failing_load_plugin
    adversarial_plugin
    same_name_fail_plugin
    upscaler_test_plugin
)

add_test(NAME test_plugin COMMAND test_plugin)

if(TARGET test_render)
    target_compile_definitions(test_render
        PRIVATE
            STRATUM_UPSCALER_TEST_PLUGIN_PATH="$<TARGET_FILE:upscaler_test_plugin>"
    )
    add_dependencies(test_render upscaler_test_plugin)
endif()

if(TARGET test_upscaler_gpu)
    target_compile_definitions(test_upscaler_gpu
        PRIVATE
            STRATUM_UPSCALER_TEST_PLUGIN_PATH="$<TARGET_FILE:upscaler_test_plugin>"
    )
    add_dependencies(test_upscaler_gpu upscaler_test_plugin)
endif()
