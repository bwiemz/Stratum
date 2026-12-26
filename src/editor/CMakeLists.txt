add_library(stratum_editor STATIC
    editor_ui.cpp
    editor_viewport.cpp
    gizmo.cpp
    scene_sync.cpp
    editor_app.cpp
)

add_library(Stratum::stratum_editor ALIAS stratum_editor)

target_include_directories(stratum_editor
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_editor PUBLIC cxx_std_23)

target_link_libraries(stratum_editor
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_scene
        stratum_platform
        stratum_render
        stratum_physics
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
