cmake_minimum_required(VERSION 3.25)

project(Stratum VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wextra -Wpedantic)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_compile_options(-mavx2 -mfma -mf16c)
endif()

enable_testing()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/StratumShaders.cmake")
include(CMakePackageConfigHelpers)

# Conditional subdirectory discovery matching the subsystem dependency DAG
set(_stratum_subdirs
    src/core
    src/ecs
    src/platform
    src/assets
    src/scene
    src/render
    src/physics
    src/animation
    src/audio
    src/scripting
    src/network
    src/runtime
    src/editor
    src/cli
    samples/orbital_foundry
    benchmarks
    tests/core
    tests/ecs_platform
    tests/assets_scene
    tests/render
    tests/physics
    tests/animation
    tests/audio
    tests/scripting
    tests/network
    tests/runtime
    tests/editor
    tests/integration
)

foreach(_subdir IN LISTS _stratum_subdirs)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_subdir}/CMakeLists.txt")
        add_subdirectory("${_subdir}")
    endif()
endforeach()

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StratumConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/StratumConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_CURRENT_BINARY_DIR}"
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/StratumConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
