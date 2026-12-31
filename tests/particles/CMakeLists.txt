add_executable(test_particles_cpu
    test_particles_cpu.cpp
)

target_compile_features(test_particles_cpu PRIVATE cxx_std_23)

target_link_libraries(test_particles_cpu
    PRIVATE
        stratum_particles_core
        stratum_scene
        stratum_runtime_cpu
        stratum_mcp_core
)

add_test(NAME test_particles_cpu COMMAND test_particles_cpu)

add_executable(test_vfx_authoring_cpu
    test_vfx_authoring_cpu.cpp
)

target_compile_features(test_vfx_authoring_cpu PRIVATE cxx_std_23)

target_link_libraries(test_vfx_authoring_cpu
    PRIVATE
        stratum_particles_core
        stratum_physics
        stratum_assets
        stratum_scene
        stratum_runtime_cpu
        stratum_mcp_core
)

target_compile_definitions(test_vfx_authoring_cpu
    PRIVATE
        STRATUM_CLI_PATH="$<TARGET_FILE:stratum_cli>"
)

add_dependencies(test_vfx_authoring_cpu stratum_cli)

add_test(NAME test_vfx_authoring_cpu COMMAND test_vfx_authoring_cpu)
