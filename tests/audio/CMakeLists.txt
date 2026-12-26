add_executable(test_audio
    test_audio.cpp
)

target_link_libraries(test_audio
    PRIVATE
        stratum_audio
)

add_test(NAME test_audio COMMAND test_audio)
