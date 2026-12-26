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
