add_executable(test_animation
    test_animation.cpp
)

target_link_libraries(test_animation
    PRIVATE
        stratum_animation
)

add_test(NAME test_animation COMMAND test_animation)
