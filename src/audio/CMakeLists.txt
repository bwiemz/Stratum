if(NOT STRATUM_NO_SDL3)
    find_package(SDL3 REQUIRED)
endif()

add_library(stratum_audio STATIC
    audio_mixer.cpp
    spatial_dsp.cpp
    audio_stream.cpp
    audio_device_sdl3.cpp
    audio_system.cpp
)

add_library(Stratum::stratum_audio ALIAS stratum_audio)

target_include_directories(stratum_audio
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_audio PUBLIC cxx_std_23)
target_link_libraries(stratum_audio
    PUBLIC
        stratum_core
        stratum_ecs
)
if(NOT WIN32)
    target_link_libraries(stratum_audio PRIVATE pthread)
endif()

if(STRATUM_NO_SDL3)
    target_compile_definitions(stratum_audio PRIVATE STRATUM_NO_SDL3=1)
else()
    target_link_libraries(stratum_audio PRIVATE SDL3::SDL3)
endif()
