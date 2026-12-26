add_executable(test_ui_core
    test_ui_core.cpp
)

target_link_libraries(test_ui_core
    PRIVATE
        stratum_ui_core
)

add_test(NAME test_ui_core COMMAND test_ui_core)
