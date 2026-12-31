add_library(stratum_editor_core STATIC
    debug_draw.cpp
    editor_commands.cpp
    recovery_journal.cpp
)

add_library(Stratum::stratum_editor_core ALIAS stratum_editor_core)

target_include_directories(stratum_editor_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_editor_core PUBLIC cxx_std_23)

target_link_libraries(stratum_editor_core
    PUBLIC
        stratum_scene
        stratum_animation_core
        stratum_scripting
        stratum_lighting_core
        stratum_runtime_cpu
)

if(NOT STRATUM_NO_VULKAN)
    add_library(stratum_editor STATIC
        editor_ui.cpp
        editor_viewport.cpp
        gizmo.cpp
        node_graph_ui.cpp
        scene_sync.cpp
        editor_app.cpp
    )

    add_library(Stratum::stratum_editor ALIAS stratum_editor)

    target_include_directories(stratum_editor
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_editor PUBLIC cxx_std_23)

    target_link_libraries(stratum_editor
        PUBLIC
            stratum_editor_core
            stratum_runtime
            stratum_mcp_core
    )

    stratum_compile_shaders(
        TARGET stratum_editor
        SHADERS
            "${CMAKE_SOURCE_DIR}/shaders/editor_ui.vert"
            "${CMAKE_SOURCE_DIR}/shaders/editor_ui.frag"
            "${CMAKE_SOURCE_DIR}/shaders/editor_gizmo.vert"
            "${CMAKE_SOURCE_DIR}/shaders/editor_gizmo.frag"
        HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_editor_shaders.hpp"
        NAMESPACE stratum::editor::shaders
    )
endif()
