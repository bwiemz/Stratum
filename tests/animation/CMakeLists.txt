add_executable(test_animation_cpu
    test_animation_cpu.cpp
)

target_compile_features(test_animation_cpu PRIVATE cxx_std_23)

target_link_libraries(test_animation_cpu
    PRIVATE
        stratum_animation_core
        stratum_physics
)

add_test(NAME test_animation_cpu COMMAND test_animation_cpu)

if(NOT STRATUM_NO_VULKAN)
    add_executable(test_animation
        test_animation.cpp
    )

    target_compile_features(test_animation PRIVATE cxx_std_23)

    target_link_libraries(test_animation
        PRIVATE
            stratum_animation
            stratum_physics
            stratum_audio
    )

    add_test(NAME test_animation COMMAND test_animation)
endif()
