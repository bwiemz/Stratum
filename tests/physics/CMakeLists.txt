add_executable(test_physics
    test_physics.cpp
)

target_link_libraries(test_physics
    PRIVATE
        stratum_physics
)

add_test(NAME test_physics COMMAND test_physics)
