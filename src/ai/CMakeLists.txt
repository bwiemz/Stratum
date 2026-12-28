add_library(stratum_ai STATIC
    blackboard.cpp
    behavior_tree.cpp
    perception.cpp
    ai_system.cpp
)

add_library(Stratum::stratum_ai ALIAS stratum_ai)

target_include_directories(stratum_ai
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_ai PUBLIC cxx_std_23)

target_link_libraries(stratum_ai
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_physics
        stratum_nav
        stratum_scene
        stratum_animation_core
)
