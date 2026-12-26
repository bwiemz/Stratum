add_executable(test_ecs_platform
    test_ecs_platform.cpp
)

target_link_libraries(test_ecs_platform
    PRIVATE
        stratum_ecs
        stratum_platform
)

add_test(NAME test_ecs_platform COMMAND test_ecs_platform)
