add_library(stratum_world STATIC
    pcg_environment.cpp
    destruction.cpp
    collab_world.cpp
)

add_library(Stratum::stratum_world ALIAS stratum_world)

target_include_directories(stratum_world
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_world PUBLIC cxx_std_23)
target_link_libraries(stratum_world
    PUBLIC
        stratum_scene
        stratum_terrain_core
        stratum_assets
        stratum_physics
        stratum_nav
        stratum_network
        stratum_core
)
