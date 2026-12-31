add_library(stratum_assets STATIC
    asset_meta.cpp
    asset_database.cpp
    dependency_graph.cpp
    asset_cooker.cpp
    gltf_export.cpp
    gltf_scene.cpp
    mesh.cpp
    meshlet.cpp
    virtual_geometry.cpp
    virtual_texture.cpp
    texture.cpp
    texture_compress.cpp
    residency_manager.cpp
    asset_registry.cpp
)

add_library(Stratum::stratum_assets ALIAS stratum_assets)

target_include_directories(stratum_assets
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_assets PUBLIC cxx_std_23)
target_link_libraries(stratum_assets PUBLIC stratum_core)
