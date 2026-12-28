add_library(stratum_bench_lib STATIC
    src/benchmark_suite.cpp
    src/perf_regression.cpp
)

add_library(Stratum::stratum_bench_lib ALIAS stratum_bench_lib)

target_include_directories(stratum_bench_lib
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_bench_lib PUBLIC cxx_std_23)

target_link_libraries(stratum_bench_lib
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_platform
        stratum_assets
        stratum_scene
        stratum_render
        stratum_physics
        stratum_animation
        stratum_audio
        stratum_scripting
        stratum_network
)

add_executable(stratum_bench
    src/main.cpp
)

target_compile_features(stratum_bench PRIVATE cxx_std_23)
target_link_libraries(stratum_bench PRIVATE stratum_bench_lib)
