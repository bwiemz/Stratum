add_executable(test_terrain_cpu
    test_terrain_cpu.cpp
)

target_link_libraries(test_terrain_cpu
    PRIVATE
        stratum_terrain_core
        stratum_physics
        stratum_nav
        stratum_scene
        stratum_editor_core
        stratum_mcp_core
)

add_test(NAME test_terrain_cpu COMMAND test_terrain_cpu)
