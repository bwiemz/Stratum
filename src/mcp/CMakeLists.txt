add_library(stratum_mcp_core STATIC
    authoring_api.cpp
    mcp_server.cpp
)

add_library(Stratum::stratum_mcp_core ALIAS stratum_mcp_core)

target_include_directories(stratum_mcp_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_mcp_core PUBLIC cxx_std_23)

target_link_libraries(stratum_mcp_core
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_platform
        stratum_assets
        stratum_scene
        stratum_scene_cli
        stratum_physics
        stratum_ui_core
        stratum_runtime_cpu
        stratum_world
        stratum_editor_core
        stratum_scripting
        stratum_plugin
)

if(NOT STRATUM_NO_VULKAN)
    add_library(stratum_mcp STATIC
        gpu_backend.cpp
    )

    add_library(Stratum::stratum_mcp ALIAS stratum_mcp)

    target_include_directories(stratum_mcp
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_mcp PUBLIC cxx_std_23)

    target_link_libraries(stratum_mcp
        PUBLIC
            stratum_mcp_core
            stratum_runtime
            stratum_render
            stratum_ui
    )
endif()
