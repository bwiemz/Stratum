add_library(stratum_ecs STATIC
    archetype.cpp
    world.cpp
    components.cpp
    reflection.cpp
    scheduler.cpp
)

add_library(Stratum::stratum_ecs ALIAS stratum_ecs)

target_include_directories(stratum_ecs
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_ecs PUBLIC cxx_std_23)
target_link_libraries(stratum_ecs PUBLIC stratum_core)
