cmake_minimum_required(VERSION 3.25)

project(Stratum VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(STRATUM_HEADLESS_CPU_ONLY "Build only CPU libraries and tests (forces STRATUM_NO_VULKAN and STRATUM_NO_SDL3)" OFF)
option(STRATUM_NO_VULKAN "Disable Vulkan/GPU libraries, shaders, and GPU tests" OFF)
option(STRATUM_NO_SDL3 "Disable SDL3 windowing and audio device backend" OFF)
option(STRATUM_WERROR "Treat compiler warnings as errors" OFF)
set(STRATUM_SANITIZER "none" CACHE STRING "Sanitizer configuration: none|asan_ubsan|tsan")
set_property(CACHE STRATUM_SANITIZER PROPERTY STRINGS none asan_ubsan tsan)

if(STRATUM_HEADLESS_CPU_ONLY)
    set(STRATUM_NO_VULKAN ON)
    set(STRATUM_NO_SDL3 ON)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
if(STRATUM_WERROR)
    add_compile_options(-Werror)
endif()

string(TOLOWER "${STRATUM_SANITIZER}" _stratum_sanitizer)
if(_stratum_sanitizer STREQUAL "none" OR _stratum_sanitizer STREQUAL "")
    # No sanitizer flags
elseif(_stratum_sanitizer STREQUAL "asan_ubsan")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
    add_link_options(-fsanitize=address,undefined)
elseif(_stratum_sanitizer STREQUAL "tsan")
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=thread)
else()
    message(FATAL_ERROR "Unsupported STRATUM_SANITIZER='${STRATUM_SANITIZER}' (expected none|asan_ubsan|tsan)")
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_compile_options(-mavx2 -mfma -mf16c)
endif()

enable_testing()

if(NOT STRATUM_NO_VULKAN)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/StratumShaders.cmake")
endif()
include(CMakePackageConfigHelpers)

# Conditional subdirectory discovery matching the subsystem dependency DAG
set(_stratum_subdirs
    src/core
    src/ecs
    src/platform
    src/assets
    src/scene
    src/physics
    src/audio
    src/scripting
    src/network
    src/runtime
)

if(NOT STRATUM_NO_VULKAN)
    list(APPEND _stratum_subdirs
        src/render
        src/animation
        src/editor
        src/cli
        samples/orbital_foundry
        benchmarks
    )
    # Ensure GPU libs precede dependents (runtime/editor/cli/samples/benchmarks) in DAG order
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
    )
endif()

list(APPEND _stratum_subdirs
    tests/core
    tests/ecs_platform
    tests/assets_scene
    tests/physics
    tests/audio
    tests/scripting
    tests/network
    tests/runtime
)

if(NOT STRATUM_NO_VULKAN)
    list(APPEND _stratum_subdirs
        tests/render
        tests/animation
        tests/editor
        tests/integration
    )
endif()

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
