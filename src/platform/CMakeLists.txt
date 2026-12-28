if(NOT STRATUM_NO_SDL3)
    find_package(SDL3 REQUIRED)
endif()

add_library(stratum_platform STATIC
    input.cpp
    window.cpp
    stats.cpp
    platform_caps.cpp
)

add_library(Stratum::stratum_platform ALIAS stratum_platform)

target_include_directories(stratum_platform
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_platform PUBLIC cxx_std_23)
target_link_libraries(stratum_platform
    PUBLIC
        stratum_core
)

if(WIN32)
    target_link_libraries(stratum_platform PRIVATE psapi)
endif()

if(STRATUM_NO_SDL3)
    target_compile_definitions(stratum_platform PRIVATE STRATUM_NO_SDL3=1)
else()
    target_link_libraries(stratum_platform PRIVATE SDL3::SDL3)
endif()
