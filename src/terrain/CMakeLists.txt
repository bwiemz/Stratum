add_library(stratum_terrain_core STATIC
    terrain_data.cpp
    terrain_lod.cpp
    terrain_brush.cpp
    foliage.cpp
)

add_library(Stratum::stratum_terrain_core ALIAS stratum_terrain_core)

target_include_directories(stratum_terrain_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_terrain_core PUBLIC cxx_std_23)
target_link_libraries(stratum_terrain_core
    PUBLIC
        stratum_core
        stratum_assets
)
