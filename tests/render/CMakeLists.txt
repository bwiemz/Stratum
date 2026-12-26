add_executable(test_render
    test_render.cpp
)

target_link_libraries(test_render
    PRIVATE
        stratum_render
        stratum_ui
)

add_test(NAME test_render COMMAND test_render)
