add_executable(test_feature_report_cpu
    test_feature_report_cpu.cpp
)

target_link_libraries(test_feature_report_cpu
    PRIVATE
        stratum_rhi_core
        stratum_scene
)

add_test(NAME test_feature_report_cpu COMMAND test_feature_report_cpu)
