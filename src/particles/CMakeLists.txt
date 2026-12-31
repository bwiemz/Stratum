add_library(stratum_particles_core STATIC
    particle_simulator.cpp
    vfx_graph.cpp
)

add_library(Stratum::stratum_particles_core ALIAS stratum_particles_core)

target_include_directories(stratum_particles_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_particles_core PUBLIC cxx_std_23)

target_link_libraries(stratum_particles_core
    PUBLIC
        stratum_core
        stratum_ecs
)
