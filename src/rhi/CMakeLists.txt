# Pure-CPU RHI core library: ZERO Vulkan, SDL3, or OpenGL link dependencies.
# Built across ALL CMake presets including cpu-only-release, sanitizers, and WebAssembly.
set(_rhi_core_sources
    pipeline_cache.cpp
    rhi_device.cpp
    shader_cache.cpp
    shader_paths.cpp
    shader_cross.cpp
    software_rhi_backend.cpp
    d3d12_rhi_backend.cpp
    metal_rhi_common.cpp
)

if(APPLE AND STRATUM_ENABLE_METAL)
    enable_language(OBJCXX)
    list(APPEND _rhi_core_sources metal_rhi_backend.mm)
endif()

add_library(stratum_rhi_core STATIC ${_rhi_core_sources})
add_library(Stratum::stratum_rhi_core ALIAS stratum_rhi_core)

target_include_directories(stratum_rhi_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_rhi_core PUBLIC cxx_std_23)

target_link_libraries(stratum_rhi_core
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_platform
        stratum_terrain_core
)

if(WIN32 AND STRATUM_ENABLE_D3D12)
    target_compile_definitions(stratum_rhi_core PUBLIC STRATUM_ENABLE_D3D12=1)
    target_link_libraries(stratum_rhi_core PRIVATE d3d12 dxgi)
endif()

if(APPLE AND STRATUM_ENABLE_METAL)
    target_compile_definitions(stratum_rhi_core PUBLIC STRATUM_ENABLE_METAL=1)
    target_link_libraries(stratum_rhi_core PRIVATE "-framework Metal" "-framework Foundation")
endif()
