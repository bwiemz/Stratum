add_executable(stratum_demo
    src/main.cpp
)

target_link_libraries(stratum_demo
    PRIVATE
        stratum_runtime
)

target_compile_features(stratum_demo PRIVATE cxx_std_23)

target_compile_definitions(stratum_demo
    PRIVATE
        STRATUM_DEMO_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        STRATUM_DEMO_SAMPLE_PLUGIN_NAME="$<TARGET_FILE_NAME:sample_plugin>"
)

add_dependencies(stratum_demo sample_plugin)

add_custom_command(
    TARGET stratum_demo
    POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/scenes"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/scenes/outposts/cells"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/prefabs"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/assets"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/materials"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/animations"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/ai"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/sequences"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/scripts"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:stratum_demo>/plugins"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes/citadel.stscene"
        "$<TARGET_FILE_DIR:stratum_demo>/scenes/citadel.stscene"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes/outposts"
        "$<TARGET_FILE_DIR:stratum_demo>/scenes/outposts"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/prefabs/relic_pedestal.stprefab"
        "$<TARGET_FILE_DIR:stratum_demo>/prefabs/relic_pedestal.stprefab"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/grate_cutout.png"
        "$<TARGET_FILE_DIR:stratum_demo>/assets/grate_cutout.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/arcane_runes.png"
        "$<TARGET_FILE_DIR:stratum_demo>/assets/arcane_runes.png"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/guardian.glb"
        "$<TARGET_FILE_DIR:stratum_demo>/assets/guardian.glb"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/materials/arcane_crystal.stmat"
        "$<TARGET_FILE_DIR:stratum_demo>/materials/arcane_crystal.stmat"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/animations/guardian.stanim"
        "$<TARGET_FILE_DIR:stratum_demo>/animations/guardian.stanim"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/ai/sentinel_guard.stbt"
        "$<TARGET_FILE_DIR:stratum_demo>/ai/sentinel_guard.stbt"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/sequences/citadel_intro.stseq"
        "$<TARGET_FILE_DIR:stratum_demo>/sequences/citadel_intro.stseq"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/beacon_puzzle.stbp"
        "$<TARGET_FILE_DIR:stratum_demo>/scripts/beacon_puzzle.stbp"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:sample_plugin>"
        "$<TARGET_FILE_DIR:stratum_demo>/plugins/$<TARGET_FILE_NAME:sample_plugin>"
    COMMENT "Copying Stratum Demo scene, outposts partition, prefabs, materials, animations, AI trees, sequences, blueprints, plugins, and assets to executable directory"
)
