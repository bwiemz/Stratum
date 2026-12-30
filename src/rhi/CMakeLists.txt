# Pure-CPU RHI core library: ZERO Vulkan, SDL3, or OpenGL link dependencies.
# Built across ALL CMake presets including cpu-only-release, sanitizers, and WebAssembly.
set(_rhi_core_sources
    backend_plan.cpp
    feature_report.cpp
    pipeline_cache.cpp
    pipeline_prewarm.cpp
    rhi_device.cpp
    shader_cache.cpp
    shader_paths.cpp
    shader_cross.cpp
    shader_inspector.cpp
    software_rhi_backend.cpp
    d3d12_rhi_backend.cpp
    metal_rhi_common.cpp
    wgpu_rhi_backend.cpp
)

if(APPLE AND STRATUM_ENABLE_METAL)
    set_source_files_properties(metal_rhi_backend.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc"
    )
    list(APPEND _rhi_core_sources metal_rhi_backend.mm)
endif()

add_library(stratum_rhi_core STATIC ${_rhi_core_sources})
add_library(Stratum::stratum_rhi_core ALIAS stratum_rhi_core)

if(APPLE AND STRATUM_ENABLE_METAL)
    set_target_properties(stratum_rhi_core PROPERTIES
        OBJCXX_STANDARD 23
        OBJCXX_STANDARD_REQUIRED ON
        OBJCXX_EXTENSIONS OFF
    )
endif()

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

if(STRATUM_ENABLE_WEBGPU)
    target_compile_definitions(stratum_rhi_core PUBLIC STRATUM_ENABLE_WEBGPU=1)
endif()

if(WIN32 AND STRATUM_ENABLE_D3D12)
    target_compile_definitions(stratum_rhi_core PUBLIC STRATUM_ENABLE_D3D12=1)
    target_link_libraries(stratum_rhi_core PRIVATE d3d12 dxgi)
endif()

if(APPLE AND STRATUM_ENABLE_METAL)
    find_library(STRATUM_METAL_FRAMEWORK Metal REQUIRED)
    find_library(STRATUM_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_compile_definitions(stratum_rhi_core PUBLIC STRATUM_ENABLE_METAL=1)
    target_link_libraries(stratum_rhi_core PRIVATE
        "${STRATUM_METAL_FRAMEWORK}"
        "${STRATUM_FOUNDATION_FRAMEWORK}"
    )
endif()
