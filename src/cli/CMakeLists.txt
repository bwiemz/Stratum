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
        stratum_plugin
        stratum_runtime
        stratum_editor
        stratum_mcp
        stratum_bench_lib
)
