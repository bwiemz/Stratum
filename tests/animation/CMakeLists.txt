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

add_executable(test_anim_graph
    test_anim_graph.cpp
)

target_compile_features(test_anim_graph PRIVATE cxx_std_23)

target_link_libraries(test_anim_graph
    PRIVATE
        stratum_animation_core
        stratum_scene_cli
        stratum_editor_core
)

add_test(NAME test_anim_graph COMMAND test_anim_graph)

add_executable(test_motion_matching_and_ik
    test_motion_matching_and_ik.cpp
)

target_compile_features(test_motion_matching_and_ik PRIVATE cxx_std_23)

target_link_libraries(test_motion_matching_and_ik
    PRIVATE
        stratum_animation_core
        stratum_physics
        stratum_runtime_cpu
)

add_test(NAME test_motion_matching_and_ik COMMAND test_motion_matching_and_ik)

add_executable(test_retarget_control_rig_cpu
    test_retarget_control_rig_cpu.cpp
)

target_compile_features(test_retarget_control_rig_cpu PRIVATE cxx_std_23)

target_link_libraries(test_retarget_control_rig_cpu
    PRIVATE
        stratum_animation_core
        stratum_physics
        stratum_runtime_cpu
)

add_test(NAME test_retarget_control_rig_cpu COMMAND test_retarget_control_rig_cpu)

add_executable(test_motion_warping_cpu
    test_motion_warping_cpu.cpp
)

target_compile_features(test_motion_warping_cpu PRIVATE cxx_std_23)

target_link_libraries(test_motion_warping_cpu
    PRIVATE
        stratum_animation_core
        stratum_physics
        stratum_runtime_cpu
)

add_test(NAME test_motion_warping_cpu COMMAND test_motion_warping_cpu)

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
