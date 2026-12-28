add_library(stratum_scripting STATIC
    script_host.cpp
    script_vm.cpp
    script_system.cpp
    blueprint_graph.cpp
    blueprint_compiler.cpp
    blueprint_debugger.cpp
)

add_library(Stratum::stratum_scripting ALIAS stratum_scripting)

target_include_directories(stratum_scripting
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_scripting PUBLIC cxx_std_23)
target_link_libraries(stratum_scripting
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_scene
        stratum_physics
        stratum_platform
        stratum_audio
)
if(NOT WIN32)
    target_link_libraries(stratum_scripting PRIVATE dl)
endif()
