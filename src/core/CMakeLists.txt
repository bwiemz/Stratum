add_library(stratum_core STATIC
    log.cpp
    memory.cpp
    job_system.cpp
    os.cpp
    profiler.cpp
)

add_library(Stratum::stratum_core ALIAS stratum_core)

target_include_directories(stratum_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
)

target_compile_features(stratum_core PUBLIC cxx_std_23)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    if(MSVC)
        target_compile_options(stratum_core PUBLIC /arch:AVX2)
    else()
        target_compile_options(stratum_core PUBLIC -mavx2 -mfma -mf16c)
    endif()
endif()

if(NOT WIN32)
    target_link_libraries(stratum_core PUBLIC pthread dl m)
endif()
