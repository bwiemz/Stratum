add_executable(test_editor
    test_editor.cpp
)

target_link_libraries(test_editor
    PRIVATE
        stratum_editor
)

add_test(NAME test_editor COMMAND test_editor)
