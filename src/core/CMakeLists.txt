add_library(stratum_core STATIC
    cpp_heap.cpp
    crash_reporter.cpp
    frame_debugger.cpp
    large_world_coords.cpp
    log.cpp
    memory.cpp
    job_system.cpp
    os.cpp
    perf_budget.cpp
    profiler.cpp
)

add_library(Stratum::stratum_core ALIAS stratum_core)

# Lets a program count the memory its C++ code holds (core/cpp_heap.hpp). It replaces the program's operator new, so
# programs opt in and the engine libraries never do it on their own.
function(stratum_count_cpp_heap target)
    target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cpp_heap_counter.cpp")
endfunction()

target_include_directories(stratum_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

target_compile_features(stratum_core PUBLIC cxx_std_23)
target_compile_definitions(stratum_core PRIVATE
    STRATUM_ENGINE_VERSION="${PROJECT_VERSION}"
    STRATUM_BUILD_CONFIG="$<IF:$<BOOL:$<CONFIG>>,$<CONFIG>,Unknown>"
)

if(STRATUM_TARGET_WASM)
    target_compile_definitions(stratum_core PUBLIC STRATUM_TARGET_WASM=1)
endif()
if(ANDROID OR STRATUM_TARGET_ANDROID)
    target_compile_definitions(stratum_core PUBLIC STRATUM_TARGET_ANDROID=1)
endif()
if(STRATUM_TARGET_IOS)
    target_compile_definitions(stratum_core PUBLIC STRATUM_TARGET_IOS=1)
endif()
if(STRATUM_NO_VULKAN)
    target_compile_definitions(stratum_core PUBLIC STRATUM_NO_VULKAN=1)
endif()
if(STRATUM_NO_SDL3)
    target_compile_definitions(stratum_core PUBLIC STRATUM_NO_SDL3=1)
endif()

if(MSVC)
    target_compile_options(stratum_core PUBLIC /fp:precise)
else()
    target_compile_options(stratum_core PUBLIC -ffp-contract=off)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND NOT STRATUM_TARGET_WASM)
    if(MSVC)
        target_compile_options(stratum_core PUBLIC /arch:AVX2)
    else()
        target_compile_options(stratum_core PUBLIC -mavx2 -mfma -mf16c)
    endif()
endif()

if(WIN32)
    target_compile_definitions(stratum_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(stratum_core PUBLIC psapi)
    # Give programs the 8 MiB stack they have on Linux. The Windows default is 1 MiB, and a debug build needs about
    # that much to parse a file with the deepest nesting the parsers accept.
    if(MSVC)
        set(_stratum_stack_option "/STACK:8388608")
    else()
        set(_stratum_stack_option "-Wl,--stack,8388608")
    endif()
    target_link_options(stratum_core INTERFACE
        "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${_stratum_stack_option}>"
    )
else()
    target_link_libraries(stratum_core PUBLIC pthread dl m)
endif()

if(_stratum_sanitizer STREQUAL "asan_ubsan")
    if(MSVC)
        target_compile_options(stratum_core INTERFACE /fsanitize=address)
    else()
        target_compile_options(stratum_core INTERFACE -fsanitize=address,undefined)
        target_link_options(stratum_core INTERFACE -fsanitize=address,undefined)
    endif()
elseif(_stratum_sanitizer STREQUAL "tsan")
    target_compile_options(stratum_core INTERFACE -fsanitize=thread)
    target_link_options(stratum_core INTERFACE -fsanitize=thread)
endif()
