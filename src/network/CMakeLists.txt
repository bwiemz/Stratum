add_library(stratum_network STATIC
    protocol.cpp
    transport.cpp
    impairment.cpp
    interest.cpp
    replication.cpp
    prediction.cpp
    network_system.cpp
    scalable_interest.cpp
    shard.cpp
    lag_compensation.cpp
    matchmaking.cpp
    dedicated_server.cpp
    scale_load_harness.cpp
)

add_library(Stratum::stratum_network ALIAS stratum_network)

target_include_directories(stratum_network
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_network PUBLIC cxx_std_23)
target_link_libraries(stratum_network
    PUBLIC
        stratum_core
        stratum_ecs
        stratum_physics
)

if(WIN32)
    target_link_libraries(stratum_network PRIVATE ws2_32)
endif()
