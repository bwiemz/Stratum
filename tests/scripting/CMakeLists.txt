add_library(test_module_v1 SHARED
    test_module_v1.cpp
)

target_include_directories(test_module_v1
    PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
)

target_compile_features(test_module_v1 PRIVATE cxx_std_23)

add_library(test_module_v2 SHARED
    test_module_v2.cpp
)

target_include_directories(test_module_v2
    PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
)

target_compile_features(test_module_v2 PRIVATE cxx_std_23)

add_executable(test_scripting
    test_scripting.cpp
)

add_dependencies(test_scripting
    test_module_v1
    test_module_v2
)

target_link_libraries(test_scripting
    PRIVATE
        stratum_scripting
)

target_compile_definitions(test_scripting
    PRIVATE
        STRATUM_TEST_MODULE_V1="$<TARGET_FILE:test_module_v1>"
        STRATUM_TEST_MODULE_V2="$<TARGET_FILE:test_module_v2>"
)

add_test(NAME test_scripting COMMAND test_scripting)

add_executable(test_blueprint
    test_blueprint.cpp
)

target_link_libraries(test_blueprint
    PRIVATE
        stratum_scripting
        stratum_scene
)

add_test(NAME test_blueprint COMMAND test_blueprint)
