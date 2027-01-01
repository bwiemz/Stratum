cmake_minimum_required(VERSION 3.25)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(AetherCitadel VERSION 1.0.0 LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    # Real external standalone game built against an exported/installed Stratum Engine!
    find_package(Stratum CONFIG REQUIRED)
    set(_aether_standalone ON)
    option(AETHER_WERROR "Treat compiler warnings as errors" ON)
else()
    set(_aether_standalone OFF)
    set(AETHER_WERROR ${STRATUM_WERROR})
endif()

# Standalone external game plugin linking ONLY Stratum::PluginAPI (0 engine/SDL3/Vulkan deps!)
add_library(aether_game_plugin SHARED
    plugin/aether_game_plugin.cpp
)
target_link_libraries(aether_game_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(aether_game_plugin PRIVATE cxx_std_23)

# Standalone playable game executable linking Stratum::Engine
add_executable(aether_citadel
    src/main.cpp
)
target_link_libraries(aether_citadel PRIVATE Stratum::Engine)
target_compile_features(aether_citadel PRIVATE cxx_std_23)
stratum_count_cpp_heap(aether_citadel) # for the stability tests
target_compile_definitions(aether_citadel
    PRIVATE
        AETHER_CITADEL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        AETHER_GAME_PLUGIN_NAME="$<TARGET_FILE_NAME:aether_game_plugin>"
)

if(_aether_standalone)
    if(MSVC)
        target_compile_options(aether_game_plugin PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
        target_compile_options(aether_citadel PRIVATE /W4 /wd4324 /permissive- /utf-8 /EHsc /Zc:__cplusplus)
        target_compile_definitions(aether_game_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
        target_compile_definitions(aether_citadel PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
        if(AETHER_WERROR)
            target_compile_options(aether_game_plugin PRIVATE /WX)
            target_compile_options(aether_citadel PRIVATE /WX)
        endif()
    else()
        target_compile_options(aether_game_plugin PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(aether_citadel PRIVATE -Wall -Wextra -Wpedantic)
        if(WIN32)
            target_compile_definitions(aether_game_plugin PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
            target_compile_definitions(aether_citadel PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        endif()
        if(AETHER_WERROR)
            target_compile_options(aether_game_plugin PRIVATE -Werror)
            target_compile_options(aether_citadel PRIVATE -Werror)
        endif()
    endif()
endif()

add_dependencies(aether_citadel aether_game_plugin)

# Copy complete self-contained game content & plugin next to executable (CWD-independent launch!)
add_custom_command(
    TARGET aether_citadel
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:aether_citadel>/plugins"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes"
        "$<TARGET_FILE_DIR:aether_citadel>/scenes"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/prefabs"
        "$<TARGET_FILE_DIR:aether_citadel>/prefabs"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/materials"
        "$<TARGET_FILE_DIR:aether_citadel>/materials"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/animations"
        "$<TARGET_FILE_DIR:aether_citadel>/animations"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/ai"
        "$<TARGET_FILE_DIR:aether_citadel>/ai"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/sequences"
        "$<TARGET_FILE_DIR:aether_citadel>/sequences"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/vfx"
        "$<TARGET_FILE_DIR:aether_citadel>/vfx"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/quests"
        "$<TARGET_FILE_DIR:aether_citadel>/quests"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts"
        "$<TARGET_FILE_DIR:aether_citadel>/scripts"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/assets"
        "$<TARGET_FILE_DIR:aether_citadel>/assets"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:aether_game_plugin>"
        "$<TARGET_FILE_DIR:aether_citadel>/plugins/$<TARGET_FILE_NAME:aether_game_plugin>"
    COMMENT "Staging Aether Citadel: Relic Run standalone assets and game plugin"
)

if(NOT STRATUM_NO_VULKAN AND DEFINED Stratum_SHADER_DIR AND NOT Stratum_SHADER_DIR STREQUAL "")
    add_custom_command(
        TARGET aether_citadel
        POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:aether_citadel>/shaders"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${Stratum_SHADER_DIR}"
            "$<TARGET_FILE_DIR:aether_citadel>/shaders"
        COMMENT "Staging compiled Stratum SPIR-V shaders from ${Stratum_SHADER_DIR}"
    )
endif()

# Portable Linux/macOS run.sh (LF) & Windows run.bat (CRLF) launchers
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/run.sh"
    "#!/usr/bin/env sh\nset -e\nSCRIPT_DIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\nexec \"$SCRIPT_DIR/aether_citadel\" \"$@\"\n")
file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/run.sh"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/run.bat"
    "@echo off\r\nsetlocal\r\nset \"SCRIPT_DIR=%~dp0\"\r\n\"%SCRIPT_DIR%aether_citadel.exe\" %*\r\n")

# Rank 7 — Dedicated Automated Aether Citadel Completion CTests (ALL presets: CPU-only, Sanitizers, GPU, Windows MSVC!)
if(NOT _aether_standalone)
    if(STRATUM_NO_VULKAN)
        add_test(
            NAME aether_citadel_completion
            COMMAND aether_citadel
                --headless
                --backend software
                --width 320
                --height 180
                --sim-ticks 180
                --verify-completion
                --verify-save-reload
                --verify-pause-menu
                --multiplayer-test
                --json-report "${CMAKE_CURRENT_BINARY_DIR}/aether_citadel_completion_report.json"
                --dump-ppm "${CMAKE_CURRENT_BINARY_DIR}/aether_citadel_completion.ppm"
        )
    else()
        add_test(
            NAME aether_citadel_completion
            COMMAND aether_citadel
                --headless
                --width 640
                --height 360
                --sim-ticks 180
                --verify-completion
                --verify-save-reload
                --verify-pause-menu
                --multiplayer-test
                --json-report "${CMAKE_CURRENT_BINARY_DIR}/aether_citadel_completion_report.json"
                --dump-ppm "${CMAKE_CURRENT_BINARY_DIR}/aether_citadel_completion.ppm"
        )
    endif()

    set_tests_properties(aether_citadel_completion PROPERTIES
        ENVIRONMENT "STRATUM_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/ctest_cache_completion"
    )

    add_test(
        NAME aether_citadel_completion_negative
        COMMAND "${CMAKE_COMMAND}"
            "-DAETHER_EXE=$<TARGET_FILE:aether_citadel>"
            "-DAETHER_SRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DAETHER_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/negative_completion_check"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/verify_negative_completion.cmake"
    )
    set_tests_properties(aether_citadel_completion_negative PROPERTIES
        ENVIRONMENT "STRATUM_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/negative_completion_check/cache"
    )
endif()
