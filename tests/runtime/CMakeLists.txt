add_executable(test_runtime
    test_runtime.cpp
)

target_compile_features(test_runtime PRIVATE cxx_std_23)

target_link_libraries(test_runtime
    PRIVATE
        stratum_runtime
)

add_test(NAME test_runtime COMMAND test_runtime)
