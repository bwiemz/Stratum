add_library(stratum_physics STATIC
    bvh.cpp
    narrowphase.cpp
    heightfield.cpp
    physics_world.cpp
    queries.cpp
    joints.cpp
    character_controller.cpp
    cloth_sim.cpp
    hair_sim.cpp
)

add_library(Stratum::stratum_physics ALIAS stratum_physics)

target_include_directories(stratum_physics
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_physics PUBLIC cxx_std_23)
target_link_libraries(stratum_physics
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_terrain_core
)
