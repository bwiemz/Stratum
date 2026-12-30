add_executable(test_feature_report_cpu
    test_feature_report_cpu.cpp
)

target_link_libraries(test_feature_report_cpu
    PRIVATE
        stratum_rhi_core
        stratum_scene
)

add_test(NAME test_feature_report_cpu COMMAND test_feature_report_cpu)

add_executable(test_shader_cross_validation
    test_shader_cross_validation.cpp
)

target_compile_definitions(test_shader_cross_validation
    PRIVATE
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

if(NOT STRATUM_NO_VULKAN)
    target_link_libraries(test_shader_cross_validation
        PRIVATE
            stratum_render
    )
    target_compile_definitions(test_shader_cross_validation
        PRIVATE
            STRATUM_COMPILED_SHADERS_DIR="${CMAKE_BINARY_DIR}/share/stratum/shaders"
    )
    add_dependencies(test_shader_cross_validation stratum_render stratum_ui stratum_animation)
else()
    target_link_libraries(test_shader_cross_validation
        PRIVATE
            stratum_rhi_core
    )
endif()

add_test(NAME test_shader_cross_validation COMMAND test_shader_cross_validation)

add_executable(test_backend_maturity_cpu
    test_backend_maturity_cpu.cpp
)

target_link_libraries(test_backend_maturity_cpu
    PRIVATE
        stratum_rhi_core
        stratum_runtime_cpu
        stratum_scene
)

target_compile_definitions(test_backend_maturity_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
)

add_test(NAME test_backend_maturity_cpu COMMAND test_backend_maturity_cpu)

add_executable(test_pipeline_prewarm_cpu
    test_pipeline_prewarm_cpu.cpp
)

target_compile_features(test_pipeline_prewarm_cpu PRIVATE cxx_std_23)

target_link_libraries(test_pipeline_prewarm_cpu
    PRIVATE
        stratum_rhi_core
        stratum_scene
        stratum_mcp_core
)

target_compile_definitions(test_pipeline_prewarm_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_BINARY_DIR="${CMAKE_BINARY_DIR}"
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_pipeline_prewarm_cpu stratum_cli)

add_test(NAME test_pipeline_prewarm_cpu COMMAND test_pipeline_prewarm_cpu)
