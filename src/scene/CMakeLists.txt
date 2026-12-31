add_library(stratum_scene STATIC
    deploy_verifier.cpp
    gltf_export_scene.cpp
    gltf_import.cpp
    json.cpp
    material_graph.cpp
    prefab.cpp
    save_game.cpp
    scene.cpp
    scene_builder.cpp
    scene_migration.cpp
    scene_revision.cpp
    scene_transaction.cpp
    sequence.cpp
    visual_regression.cpp
    world_partition.cpp
)

add_library(Stratum::stratum_scene ALIAS stratum_scene)

target_include_directories(stratum_scene
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_scene PUBLIC cxx_std_23)
target_link_libraries(stratum_scene
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_assets
        stratum_terrain_core
        stratum_rhi_core
)

add_library(stratum_scene_cli STATIC
    scene_cli.cpp
)

add_library(Stratum::stratum_scene_cli ALIAS stratum_scene_cli)

target_include_directories(stratum_scene_cli
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_scene_cli PUBLIC cxx_std_23)
target_link_libraries(stratum_scene_cli
    PUBLIC
        stratum_scene
        stratum_particles_core
)
