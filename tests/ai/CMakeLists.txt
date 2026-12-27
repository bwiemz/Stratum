add_executable(test_ai
    test_ai.cpp
)

target_link_libraries(test_ai
    PRIVATE
        stratum_ai
        stratum_scene_cli
)

target_compile_features(test_ai PRIVATE cxx_std_23)

add_test(NAME test_ai COMMAND test_ai)
