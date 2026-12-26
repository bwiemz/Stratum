add_library(stratum_assets STATIC
    mesh.cpp
    meshlet.cpp
    texture.cpp
    asset_registry.cpp
)

add_library(Stratum::stratum_assets ALIAS stratum_assets)

target_include_directories(stratum_assets
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_assets PUBLIC cxx_std_23)
target_link_libraries(stratum_assets PUBLIC stratum_core)
