add_executable(stratum_cli
    main.cpp
)

set_target_properties(stratum_cli PROPERTIES
    OUTPUT_NAME stratum
)

target_compile_features(stratum_cli PRIVATE cxx_std_23)

target_link_libraries(stratum_cli
    PRIVATE
        stratum_scene_cli
        stratum_platform
        stratum_render
        stratum_physics
        stratum_animation
        stratum_audio
        stratum_scripting
        stratum_network
        stratum_editor
        stratum_bench_lib
)
