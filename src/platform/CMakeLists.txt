find_package(SDL3 REQUIRED)

add_library(stratum_platform STATIC
    input.cpp
    window.cpp
    stats.cpp
)

add_library(Stratum::stratum_platform ALIAS stratum_platform)

target_include_directories(stratum_platform
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_platform PUBLIC cxx_std_23)
target_link_libraries(stratum_platform
    PUBLIC
        stratum_core
    PRIVATE
        SDL3::SDL3
)
