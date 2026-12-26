add_executable(test_core
    test_core.cpp
)

target_link_libraries(test_core PRIVATE stratum_core)

add_test(NAME test_core COMMAND test_core)

add_executable(test_profiler
    test_profiler.cpp
)

target_link_libraries(test_profiler PRIVATE stratum_core)

add_test(NAME test_profiler COMMAND test_profiler)
