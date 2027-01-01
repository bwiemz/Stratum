cmake_minimum_required(VERSION 3.25)

project(SolarisVanguard VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly external SDK build: MUST consume an installed or exported Stratum Engine SDK.
find_package(Stratum CONFIG REQUIRED)

if(NOT TARGET Stratum::Engine)
    message(FATAL_ERROR "SolarisVanguard requires Stratum::Engine from find_package(Stratum CONFIG REQUIRED)")
endif()
if(NOT TARGET Stratum::PluginAPI)
    message(FATAL_ERROR "SolarisVanguard requires Stratum::PluginAPI from find_package(Stratum CONFIG REQUIRED)")
endif()
if(NOT STRATUM_TARGET_WASM AND NOT STRATUM_TARGET_ANDROID AND NOT STRATUM_TARGET_IOS AND NOT TARGET Stratum::cli)
    message(FATAL_ERROR "SolarisVanguard requires Stratum::cli from find_package(Stratum CONFIG REQUIRED)")
endif()

option(SOLARIS_WERROR "Treat compiler warnings as errors" ON)

# 1. Standalone external game plugin linking ONLY Stratum::PluginAPI (0 engine/Vulkan/SDL3 deps)
add_library(solaris_vanguard_plugin SHARED
    plugin/solaris_vanguard_plugin.cpp
)
target_link_libraries(solaris_vanguard_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(solaris_vanguard_plugin PRIVATE cxx_std_23)

# 2. Standalone playable game executable linking ONLY Stratum::Engine
add_executable(solaris_vanguard
    src/main.cpp
)
target_link_libraries(solaris_vanguard PRIVATE Stratum::Engine)
target_compile_features(solaris_vanguard PRIVATE cxx_std_23)
target_compile_definitions(solaris_vanguard
    PRIVATE
        SOLARIS_PLUGIN_FILENAME="$<TARGET_FILE_NAME:solaris_vanguard_plugin>"
)

if(MSVC)
    target_compile_options(solaris_vanguard_plugin PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
    target_compile_options(solaris_vanguard PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
    target_compile_definitions(solaris_vanguard_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
    target_compile_definitions(solaris_vanguard PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
    if(SOLARIS_WERROR)
        target_compile_options(solaris_vanguard_plugin PRIVATE /WX)
        target_compile_options(solaris_vanguard PRIVATE /WX)
    endif()
else()
    target_compile_options(solaris_vanguard_plugin PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(solaris_vanguard PRIVATE -Wall -Wextra -Wpedantic)
    if(WIN32)
        target_compile_definitions(solaris_vanguard_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_definitions(solaris_vanguard PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(SOLARIS_WERROR)
        target_compile_options(solaris_vanguard_plugin PRIVATE -Werror)
        target_compile_options(solaris_vanguard PRIVATE -Werror)
    endif()
endif()

# 3. Stage self-contained game content next to executable (CWD-independent launch; ZERO source-tree paths!)
add_custom_command(
    TARGET solaris_vanguard
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes"
        "$<TARGET_FILE_DIR:solaris_vanguard>/scenes"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/materials"
        "$<TARGET_FILE_DIR:solaris_vanguard>/materials"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts"
        "$<TARGET_FILE_DIR:solaris_vanguard>/scripts"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/ai"
        "$<TARGET_FILE_DIR:solaris_vanguard>/ai"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/waves"
        "$<TARGET_FILE_DIR:solaris_vanguard>/waves"
    COMMENT "Staging Solaris Vanguard: Orbital Bastion game assets"
)

# 4. Stage plugin, runtime SPIR-V shaders, and portable launchers using Stratum SDK CMake helpers
stratum_stage_plugin(solaris_vanguard solaris_vanguard_plugin)
stratum_stage_runtime_shaders(solaris_vanguard)
stratum_generate_launchers(solaris_vanguard)
stratum_count_cpp_heap(solaris_vanguard) # for the stability tests

# 5. Optional scene validation target powered by relocated Stratum::cli
if(TARGET Stratum::cli)
    add_custom_target(solaris_validate_scenes
        COMMAND $<TARGET_FILE:Stratum::cli> validate "${CMAKE_CURRENT_SOURCE_DIR}/scenes/orbital_bastion.stscene"
        COMMAND $<TARGET_FILE:Stratum::cli> validate "${CMAKE_CURRENT_SOURCE_DIR}/scenes/orbital_spire.stscene"
        COMMENT "Validating Solaris Vanguard scenes with Stratum::cli"
    )
endif()
