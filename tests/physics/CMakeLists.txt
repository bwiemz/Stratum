add_executable(test_physics
    test_physics.cpp
)

target_link_libraries(test_physics
    PRIVATE
        stratum_physics
)

add_test(NAME test_physics COMMAND test_physics)

add_executable(test_gameplay_physics
    test_gameplay_physics.cpp
)

target_link_libraries(test_gameplay_physics
    PRIVATE
        stratum_physics
        stratum_scene
)

add_test(NAME test_gameplay_physics COMMAND test_gameplay_physics)

add_executable(test_cloth_hair_cpu
    test_cloth_hair_cpu.cpp
)

target_link_libraries(test_cloth_hair_cpu
    PRIVATE
        stratum_physics
        stratum_scene
)

add_test(NAME test_cloth_hair_cpu COMMAND test_cloth_hair_cpu)
