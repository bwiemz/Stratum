add_executable(test_network
    test_network.cpp
)

target_link_libraries(test_network
    PRIVATE
        stratum_network
)

add_test(NAME test_network COMMAND test_network)
