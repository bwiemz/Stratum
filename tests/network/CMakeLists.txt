add_executable(test_network
    test_network.cpp
)

target_link_libraries(test_network
    PRIVATE
        stratum_network
)

add_test(NAME test_network COMMAND test_network)

add_executable(test_large_scale_network
    test_large_scale_network.cpp
)

target_link_libraries(test_large_scale_network
    PRIVATE
        stratum_network
)

add_test(NAME test_large_scale_network COMMAND test_large_scale_network)

add_executable(test_multiplayer_impairment
    test_multiplayer_impairment.cpp
)

target_link_libraries(test_multiplayer_impairment
    PRIVATE
        stratum_network
)

add_test(NAME test_multiplayer_impairment COMMAND test_multiplayer_impairment)

add_executable(test_multiplayer_scale_load
    test_multiplayer_scale_load.cpp
)

target_link_libraries(test_multiplayer_scale_load
    PRIVATE
        stratum_network
)

if(TARGET stratum_cli)
    add_dependencies(test_multiplayer_scale_load stratum_cli)
    target_compile_definitions(test_multiplayer_scale_load PRIVATE
        STRATUM_CLI_BIN="$<TARGET_FILE:stratum_cli>"
    )
endif()

add_test(NAME test_multiplayer_scale_load COMMAND test_multiplayer_scale_load)
