add_executable(test_editor_commands
    test_editor_commands.cpp
)

target_compile_features(test_editor_commands PRIVATE cxx_std_23)

target_link_libraries(test_editor_commands
    PRIVATE
        stratum_editor_core
)

add_test(NAME test_editor_commands COMMAND test_editor_commands)

add_executable(test_debug_draw_cpu
    test_debug_draw_cpu.cpp
)

target_compile_features(test_debug_draw_cpu PRIVATE cxx_std_23)

target_link_libraries(test_debug_draw_cpu
    PRIVATE
        stratum_editor_core
)

add_test(NAME test_debug_draw_cpu COMMAND test_debug_draw_cpu)

add_executable(test_editor_recovery_cpu
    test_editor_recovery_cpu.cpp
)

target_compile_features(test_editor_recovery_cpu PRIVATE cxx_std_23)

target_link_libraries(test_editor_recovery_cpu
    PRIVATE
        stratum_editor_core
        stratum_mcp_core
        stratum_runtime_cpu
)

target_compile_definitions(test_editor_recovery_cpu
    PRIVATE
        STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
)
add_dependencies(test_editor_recovery_cpu stratum_cli)

add_test(NAME test_editor_recovery_cpu COMMAND test_editor_recovery_cpu)

if(NOT STRATUM_NO_VULKAN)
    add_executable(test_editor
        test_editor.cpp
    )

    target_link_libraries(test_editor
        PRIVATE
            stratum_editor
    )

    target_compile_definitions(test_editor
        PRIVATE
            STRATUM_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
    )
    add_dependencies(test_editor stratum_cli)
    if(TARGET sample_plugin)
        target_compile_definitions(test_editor PRIVATE
            STRATUM_SAMPLE_PLUGIN_PATH="$<TARGET_FILE:sample_plugin>"
        )
        add_dependencies(test_editor sample_plugin)
    endif()

    add_test(NAME test_editor COMMAND test_editor)
endif()
