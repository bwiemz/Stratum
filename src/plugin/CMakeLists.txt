# Header-only ABI target for external & in-tree plugins (ZERO engine archive deps)
add_library(StratumPluginAPI INTERFACE)
add_library(Stratum::PluginAPI ALIAS StratumPluginAPI)
set_target_properties(StratumPluginAPI PROPERTIES EXPORT_NAME PluginAPI)

target_include_directories(StratumPluginAPI
    INTERFACE
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(StratumPluginAPI INTERFACE cxx_std_23)

if(_stratum_sanitizer STREQUAL "asan_ubsan")
    if(MSVC)
        target_compile_options(StratumPluginAPI INTERFACE /fsanitize=address)
    else()
        target_compile_options(StratumPluginAPI INTERFACE -fsanitize=address,undefined)
        target_link_options(StratumPluginAPI INTERFACE -fsanitize=address,undefined)
    endif()
elseif(_stratum_sanitizer STREQUAL "tsan")
    target_compile_options(StratumPluginAPI INTERFACE -fsanitize=thread)
    target_link_options(StratumPluginAPI INTERFACE -fsanitize=thread)
endif()

# Pure-CPU host PluginManager library (ZERO SDL3/Vulkan deps)
add_library(stratum_plugin STATIC
    plugin_manager.cpp
)

add_library(Stratum::stratum_plugin ALIAS stratum_plugin)

target_include_directories(stratum_plugin
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_plugin PUBLIC cxx_std_23)

target_link_libraries(stratum_plugin
    PUBLIC
        StratumPluginAPI
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_scene
        stratum_ai
)
