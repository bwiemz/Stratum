add_executable(stratum_cli
    main.cpp
)

set_target_properties(stratum_cli PROPERTIES
    OUTPUT_NAME stratum
)

target_compile_features(stratum_cli PRIVATE cxx_std_23)
stratum_count_cpp_heap(stratum_cli) # for the soak command

if(STRATUM_NO_VULKAN)
    target_compile_definitions(stratum_cli PRIVATE STRATUM_NO_VULKAN=1)
    target_link_libraries(stratum_cli
        PRIVATE
            stratum_scene_cli
            stratum_world
            stratum_plugin
            stratum_runtime_cpu
            stratum_mcp_core
            stratum_network
    )
else()
    target_link_libraries(stratum_cli
        PRIVATE
            stratum_scene_cli
            stratum_world
            stratum_plugin
            stratum_runtime
            stratum_editor
            stratum_mcp
            stratum_bench_lib
    )
endif()
