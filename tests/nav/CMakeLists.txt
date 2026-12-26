add_executable(test_nav
    test_nav.cpp
)

target_compile_features(test_nav PRIVATE cxx_std_23)

target_link_libraries(test_nav
    PRIVATE
        stratum_nav
        stratum_mcp_core
)

add_test(NAME test_nav COMMAND test_nav)
