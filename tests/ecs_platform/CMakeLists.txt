add_executable(test_ecs_platform
    test_ecs_platform.cpp
)

target_link_libraries(test_ecs_platform
    PRIVATE
        stratum_ecs
        stratum_platform
)

add_test(NAME test_ecs_platform COMMAND test_ecs_platform)

add_executable(test_reflection
    test_reflection.cpp
)

target_link_libraries(test_reflection
    PRIVATE
        stratum_ecs
)

add_test(NAME test_reflection COMMAND test_reflection)

add_executable(test_scheduler
    test_scheduler.cpp
)

target_link_libraries(test_scheduler
    PRIVATE
        stratum_ecs
)

add_test(NAME test_scheduler COMMAND test_scheduler)
