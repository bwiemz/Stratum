cmake_minimum_required(VERSION 3.25)

project(AetherFrontiers VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly external SDK build: MUST consume an installed or exported Stratum Engine SDK.
find_package(Stratum CONFIG REQUIRED)

if(NOT TARGET Stratum::Engine)
    message(FATAL_ERROR "AetherFrontiers requires Stratum::Engine from find_package(Stratum CONFIG REQUIRED)")
endif()
if(NOT TARGET Stratum::PluginAPI)
    message(FATAL_ERROR "AetherFrontiers requires Stratum::PluginAPI from find_package(Stratum CONFIG REQUIRED)")
endif()
if(NOT STRATUM_TARGET_WASM AND NOT STRATUM_TARGET_ANDROID AND NOT STRATUM_TARGET_IOS AND NOT TARGET Stratum::cli)
    message(FATAL_ERROR "AetherFrontiers requires Stratum::cli from find_package(Stratum CONFIG REQUIRED)")
endif()

option(FRONTIERS_WERROR "Treat compiler warnings as errors" ON)

# 1. Standalone external game plugin linking ONLY Stratum::PluginAPI (0 engine/Vulkan/SDL3 deps)
add_library(aether_frontiers_plugin SHARED
    plugin/aether_frontiers_plugin.cpp
)
target_link_libraries(aether_frontiers_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(aether_frontiers_plugin PRIVATE cxx_std_23)

# 2. Standalone playable flagship vertical slice executable linking ONLY Stratum::Engine
add_executable(aether_frontiers
    src/main.cpp
)
target_link_libraries(aether_frontiers PRIVATE Stratum::Engine)
target_compile_features(aether_frontiers PRIVATE cxx_std_23)
target_compile_definitions(aether_frontiers
    PRIVATE
        FRONTIERS_PLUGIN_FILENAME="$<TARGET_FILE_NAME:aether_frontiers_plugin>"
)

if(MSVC)
    target_compile_options(aether_frontiers_plugin PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus /fp:precise)
    target_compile_options(aether_frontiers PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus /fp:precise)
    target_compile_definitions(aether_frontiers_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
    target_compile_definitions(aether_frontiers PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
    if(FRONTIERS_WERROR)
        target_compile_options(aether_frontiers_plugin PRIVATE /WX)
        target_compile_options(aether_frontiers PRIVATE /WX)
    endif()
else()
    target_compile_options(aether_frontiers_plugin PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_compile_options(aether_frontiers PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    if(WIN32)
        target_compile_definitions(aether_frontiers_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_definitions(aether_frontiers PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(FRONTIERS_WERROR)
        target_compile_options(aether_frontiers_plugin PRIVATE -Werror)
        target_compile_options(aether_frontiers PRIVATE -Werror)
    endif()
endif()

# 3. Stage self-contained game content next to executable (CWD-independent launch; ZERO source-tree paths!)
add_custom_command(
    TARGET aether_frontiers
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/world"
        "$<TARGET_FILE_DIR:aether_frontiers>/world"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes"
        "$<TARGET_FILE_DIR:aether_frontiers>/scenes"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/materials"
        "$<TARGET_FILE_DIR:aether_frontiers>/materials"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/vfx"
        "$<TARGET_FILE_DIR:aether_frontiers>/vfx"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/ai"
        "$<TARGET_FILE_DIR:aether_frontiers>/ai"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts"
        "$<TARGET_FILE_DIR:aether_frontiers>/scripts"
    COMMENT "Staging Aether Frontiers: Shattered Horizons game assets"
)

# 4. Stage plugin, runtime SPIR-V shaders, and portable launchers using Stratum SDK CMake helpers
stratum_stage_plugin(aether_frontiers aether_frontiers_plugin)
stratum_stage_runtime_shaders(aether_frontiers)
stratum_generate_launchers(aether_frontiers)
stratum_count_cpp_heap(aether_frontiers) # for the stability tests

# 5. Optional asset validation target powered by relocated Stratum::cli
if(TARGET Stratum::cli)
    add_custom_target(frontiers_validate_assets
        COMMAND $<TARGET_FILE:Stratum::cli> validate "${CMAKE_CURRENT_SOURCE_DIR}/scenes/frontier_shrine_prop.stscene"
        COMMENT "Validating Aether Frontiers assets with Stratum::cli"
    )
endif()
