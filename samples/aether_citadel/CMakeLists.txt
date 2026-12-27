cmake_minimum_required(VERSION 3.25)
project(AetherCitadel VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Real external standalone game built against an exported/installed Stratum Engine!
find_package(Stratum CONFIG REQUIRED)

option(AETHER_WERROR "Treat compiler warnings as errors" ON)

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
target_compile_definitions(aether_citadel
    PRIVATE
        AETHER_CITADEL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        AETHER_GAME_PLUGIN_NAME="$<TARGET_FILE_NAME:aether_game_plugin>"
)

if(MSVC)
    target_compile_options(aether_game_plugin PRIVATE /W4 /permissive- /utf-8 /EHsc)
    target_compile_options(aether_citadel PRIVATE /W4 /permissive- /utf-8 /EHsc)
    if(AETHER_WERROR)
        target_compile_options(aether_game_plugin PRIVATE /WX)
        target_compile_options(aether_citadel PRIVATE /WX)
    endif()
else()
    target_compile_options(aether_game_plugin PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(aether_citadel PRIVATE -Wall -Wextra -Wpedantic)
    if(AETHER_WERROR)
        target_compile_options(aether_game_plugin PRIVATE -Werror)
        target_compile_options(aether_citadel PRIVATE -Werror)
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

# Portable Linux/macOS run.sh (LF) & Windows run.bat (CRLF) launchers
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/run.sh"
    "#!/usr/bin/env sh\nset -e\nSCRIPT_DIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\nexec \"$SCRIPT_DIR/aether_citadel\" \"$@\"\n")
file(CHMOD "${CMAKE_CURRENT_BINARY_DIR}/run.sh"
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/run.bat"
    "@echo off\r\nsetlocal\r\nset \"SCRIPT_DIR=%~dp0\"\r\n\"%SCRIPT_DIR%aether_citadel.exe\" %*\r\n")
