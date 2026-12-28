add_library(stratum_ui_core STATIC
    font_atlas.cpp
    ui_tree.cpp
    ui_layout.cpp
    ui_widgets.cpp
    ui_input.cpp
    ui_animator.cpp
    ui_context.cpp
)

add_library(Stratum::stratum_ui_core ALIAS stratum_ui_core)

target_include_directories(stratum_ui_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_ui_core PUBLIC cxx_std_23)

target_link_libraries(stratum_ui_core
    PUBLIC
        stratum_core
        stratum_platform
        stratum_assets
)

if(NOT STRATUM_NO_VULKAN)
    add_library(stratum_ui STATIC
        ui_renderer.cpp
    )

    add_library(Stratum::stratum_ui ALIAS stratum_ui)

    target_include_directories(stratum_ui
        PUBLIC
            "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
            "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )

    target_compile_features(stratum_ui PUBLIC cxx_std_23)

    target_link_libraries(stratum_ui
        PUBLIC
            stratum_ui_core
            stratum_render
    )

    stratum_compile_shaders(
        TARGET stratum_ui
        SHADERS
            "${CMAKE_SOURCE_DIR}/shaders/runtime_ui.vert"
            "${CMAKE_SOURCE_DIR}/shaders/runtime_ui.frag"
        HEADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated/stratum_ui_shaders.hpp"
        NAMESPACE stratum::ui::shaders
    )
endif()
