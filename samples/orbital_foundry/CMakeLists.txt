add_executable(orbital_foundry
    src/main.cpp
)

target_link_libraries(orbital_foundry
    PRIVATE
        stratum_core
        stratum_ecs
        stratum_platform
        stratum_assets
        stratum_scene
        stratum_render
        stratum_physics
        stratum_animation
        stratum_audio
)

target_compile_features(orbital_foundry PRIVATE cxx_std_23)

target_compile_definitions(orbital_foundry
    PRIVATE
        STRATUM_SAMPLE_SCENE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/scenes"
)

add_custom_command(
    TARGET orbital_foundry
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:orbital_foundry>/scenes"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes/foundry.stscene"
        "$<TARGET_FILE_DIR:orbital_foundry>/scenes/foundry.stscene"
    COMMENT "Copying Orbital Foundry scene to executable directory"
)
