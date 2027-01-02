cmake_minimum_required(VERSION 3.25)

project(Stratum VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

option(STRATUM_HEADLESS_CPU_ONLY "Build only CPU libraries and tests (forces STRATUM_NO_VULKAN and STRATUM_NO_SDL3)" OFF)
option(STRATUM_NO_VULKAN "Disable Vulkan/GPU libraries, shaders, and GPU tests" OFF)
option(STRATUM_NO_SDL3 "Disable SDL3 windowing and audio device backend" OFF)
option(STRATUM_ENABLE_OPENGL "Enable dynamic OpenGL 4.6 / EGL 1.5 RHI backend (zero link-time GL deps)" ON)
option(STRATUM_ENABLE_D3D12 "Enable Direct3D 12 RHI backend (Windows only)" OFF)
option(STRATUM_ENABLE_METAL "Enable Apple Metal RHI backend (macOS/iOS only)" OFF)
option(STRATUM_ENABLE_WEBGPU "Enable WebGPU RHI backend (Emscripten/Dawn native)" OFF)
if(APPLE AND STRATUM_ENABLE_METAL)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 23)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()
option(STRATUM_TARGET_WASM "Configure Stratum for WebAssembly / Emscripten (pure CPU + WebGPU/Software RHI)" OFF)
option(STRATUM_TARGET_ANDROID "Configure Stratum for Android NDK target" OFF)
option(STRATUM_TARGET_IOS "Configure Stratum for Apple iOS target" OFF)
option(STRATUM_WERROR "Treat compiler warnings as errors" OFF)
option(STRATUM_BUILD_AETHER_CITADEL "Build Aether Citadel completion showcase & CTest" ON)
set(STRATUM_SANITIZER "none" CACHE STRING "Sanitizer configuration: none|asan_ubsan|tsan")
set_property(CACHE STRATUM_SANITIZER PROPERTY STRINGS none asan_ubsan tsan)

if(EMSCRIPTEN OR STRATUM_TARGET_WASM)
    set(STRATUM_TARGET_WASM ON)
    set(STRATUM_HEADLESS_CPU_ONLY ON)
    add_compile_definitions(STRATUM_TARGET_WASM=1)
    if(EMSCRIPTEN)
        set(STRATUM_ENABLE_WEBGPU ON)
    endif()
endif()
if(ANDROID OR STRATUM_TARGET_ANDROID)
    set(STRATUM_TARGET_ANDROID ON)
    add_compile_definitions(STRATUM_TARGET_ANDROID=1)
endif()
if(IOS OR STRATUM_TARGET_IOS)
    set(STRATUM_TARGET_IOS ON)
    add_compile_definitions(STRATUM_TARGET_IOS=1)
endif()

if(STRATUM_HEADLESS_CPU_ONLY)
    set(STRATUM_NO_VULKAN ON)
    set(STRATUM_NO_SDL3 ON)
endif()

if(MSVC)
    # /bigobj: some template-heavy files need more sections than the default object format allows
    add_compile_options(/W4 /wd4324 /bigobj /permissive- /utf-8 /EHsc /Zc:__cplusplus /fp:precise)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
    if(STRATUM_WERROR)
        add_compile_options(/WX)
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        add_compile_options(/arch:AVX2)
    endif()
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
    if(STRATUM_WERROR)
        add_compile_options(-Werror)
    endif()
    if(WIN32)
        add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT STRATUM_TARGET_WASM)
        add_compile_options(-mavx2 -mfma -mf16c)
    endif()
endif()

string(TOLOWER "${STRATUM_SANITIZER}" _stratum_sanitizer)
if(_stratum_sanitizer STREQUAL "none" OR _stratum_sanitizer STREQUAL "")
    # No sanitizer flags
elseif(_stratum_sanitizer STREQUAL "asan_ubsan")
    if(MSVC)
        add_compile_options(/fsanitize=address /Zi)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -g1)
        add_link_options(-fsanitize=address,undefined)
    endif()
elseif(_stratum_sanitizer STREQUAL "tsan")
    if(MSVC)
        message(FATAL_ERROR "STRATUM_SANITIZER=tsan is not supported with MSVC")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g1)
    add_link_options(-fsanitize=thread)
else()
    message(FATAL_ERROR "Unsupported STRATUM_SANITIZER='${STRATUM_SANITIZER}' (expected none|asan_ubsan|tsan)")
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
    src/terrain
    src/rhi
    src/scene
    src/particles
    src/render
    src/physics
    src/nav
    src/animation
    src/ai
    src/plugin
    src/audio
    src/scripting
    src/network
    src/world
    src/ui
    src/runtime
    src/editor
    src/mcp
    src/cli
    samples/sample_plugin
)

if(NOT STRATUM_NO_VULKAN)
    # Ensure GPU libs precede dependents (runtime/editor/cli/samples/benchmarks) in DAG order
    set(_stratum_subdirs
        src/core
        src/ecs
        src/platform
        src/assets
        src/terrain
        src/rhi
        src/scene
        src/world
        src/particles
        src/render
        src/physics
        src/nav
        src/animation
        src/ai
        src/plugin
        src/audio
        src/scripting
        src/network
        src/ui
        src/runtime
        src/editor
        src/mcp
        src/cli
        samples/sample_plugin
        samples/orbital_foundry
        samples/stratum_demo
        benchmarks
    )
endif()

list(APPEND _stratum_subdirs
    tests/core
    tests/ecs_platform
    tests/assets_scene
    tests/terrain
    tests/particles
    tests/rhi
    tests/render
    tests/physics
    tests/nav
    tests/animation
    tests/ai
    tests/plugin
    tests/audio
    tests/scripting
    tests/network
    tests/ui
    tests/runtime
    tests/editor
    tests/mcp
)

if(NOT STRATUM_NO_VULKAN)
    list(APPEND _stratum_subdirs
        tests/integration
    )
endif()

foreach(_subdir IN LISTS _stratum_subdirs)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_subdir}/CMakeLists.txt")
        add_subdirectory("${_subdir}")
    endif()
endforeach()

# Unified in-tree Stratum::Engine target mirroring exported StratumConfig.cmake
# so samples/aether_citadel builds identically both in-tree and out-of-tree.
add_library(StratumEngine INTERFACE)
add_library(Stratum::Engine ALIAS StratumEngine)
set_target_properties(StratumEngine PROPERTIES EXPORT_NAME Engine)
target_include_directories(StratumEngine
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
target_compile_features(StratumEngine INTERFACE cxx_std_23)
if(STRATUM_NO_VULKAN)
    target_compile_definitions(StratumEngine INTERFACE STRATUM_NO_VULKAN=1)
    target_link_libraries(StratumEngine
        INTERFACE
            stratum_runtime_cpu
            stratum_rhi_core
            stratum_lighting_core
            stratum_network
            stratum_ui_core
            stratum_scripting
            stratum_audio
            stratum_plugin
            stratum_ai
            stratum_animation_core
            stratum_world
            stratum_nav
            stratum_particles_core
            stratum_scene
            stratum_physics
            stratum_terrain_core
            stratum_assets
            stratum_platform
            stratum_ecs
            stratum_core
    )
else()
    target_link_libraries(StratumEngine
        INTERFACE
            stratum_runtime
            stratum_runtime_cpu
            stratum_rhi_core
            stratum_lighting_core
            stratum_network
            stratum_ui
            stratum_ui_core
            stratum_render
            stratum_animation
            stratum_animation_core
            stratum_scripting
            stratum_audio
            stratum_plugin
            stratum_ai
            stratum_nav
            stratum_particles_core
            stratum_world
            stratum_scene
            stratum_physics
            stratum_terrain_core
            stratum_assets
            stratum_platform
            stratum_ecs
            stratum_core
    )
endif()
if(STRATUM_NO_SDL3)
    target_compile_definitions(StratumEngine INTERFACE STRATUM_NO_SDL3=1)
endif()

if(NOT STRATUM_NO_VULKAN)
    set(Stratum_SHADER_DIR "${CMAKE_BINARY_DIR}/share/stratum/shaders")
else()
    set(Stratum_SHADER_DIR "")
endif()

if(STRATUM_BUILD_AETHER_CITADEL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/samples/aether_citadel/CMakeLists.txt")
    add_subdirectory("samples/aether_citadel")
    if(TARGET aether_game_plugin)
        foreach(_aether_dep_target IN ITEMS
            test_visual_regression_cpu
            test_visual_regression_gpu
            test_vulkan_hardware_validation
            test_hardware_validation_cpu
            test_hardware_validation_gpu
            test_soak_stability
            test_soak_stability_cpu
            test_soak_stability_gpu
            test_soak_gpu
            test_authoring_api
            test_mcp_server
            test_editor
            test_deploy_verification
            stratum_cli
        )
            if(TARGET ${_aether_dep_target})
                add_dependencies(${_aether_dep_target} aether_game_plugin)
            endif()
        endforeach()
        if(TARGET test_vulkan_hardware_validation AND TARGET aether_citadel)
            add_dependencies(test_vulkan_hardware_validation aether_citadel)
            target_compile_definitions(test_vulkan_hardware_validation PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
            )
        endif()
        if(TARGET test_upscaler_gpu AND TARGET aether_citadel)
            add_dependencies(test_upscaler_gpu aether_citadel aether_game_plugin)
            target_compile_definitions(test_upscaler_gpu PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
            )
        endif()
        if(TARGET test_pipeline_prewarm_gpu AND TARGET aether_citadel)
            add_dependencies(test_pipeline_prewarm_gpu aether_citadel aether_game_plugin)
            target_compile_definitions(test_pipeline_prewarm_gpu PRIVATE
                STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
                STRATUM_AETHER_PLUGIN_PATH="$<TARGET_FILE:aether_game_plugin>"
            )
        endif()
        foreach(_aether_soak_test IN ITEMS test_soak_stability_cpu test_soak_stability_gpu test_multiplayer_scale_load test_gameplay_debugger_cpu)
            if(TARGET ${_aether_soak_test} AND TARGET aether_citadel)
                add_dependencies(${_aether_soak_test} aether_citadel aether_game_plugin)
                target_compile_definitions(${_aether_soak_test} PRIVATE
                    STRATUM_AETHER_CITADEL_PATH="$<TARGET_FILE:aether_citadel>"
                )
            endif()
        endforeach()
        foreach(_aether_refl_test IN ITEMS test_authoring_api test_mcp_server test_editor test_editor_recovery_cpu)
            if(TARGET ${_aether_refl_test})
                add_dependencies(${_aether_refl_test} aether_game_plugin)
                target_compile_definitions(${_aether_refl_test} PRIVATE
                    STRATUM_AETHER_PLUGIN_PATH="$<TARGET_FILE:aether_game_plugin>"
                )
            endif()
        endforeach()
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/StratumInstall.cmake")
