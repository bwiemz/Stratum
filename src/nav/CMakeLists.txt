add_library(stratum_nav STATIC
    navmesh.cpp
    pathfinder.cpp
    nav_obstacle.cpp
    crowd.cpp
)

add_library(Stratum::stratum_nav ALIAS stratum_nav)

target_include_directories(stratum_nav
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_nav PUBLIC cxx_std_23)

target_link_libraries(stratum_nav
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_physics
        stratum_scene
)
