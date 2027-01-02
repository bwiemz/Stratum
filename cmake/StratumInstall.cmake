# Relocatable SDK Export & Install Graph for Stratum Engine.
# Produces:
#   1. Installed relocatable SDK under ${CMAKE_INSTALL_PREFIX} (ZERO hardcoded source/build paths!)
#      - ${CMAKE_INSTALL_INCLUDEDIR}/stratum/          (public headers)
#      - ${CMAKE_INSTALL_LIBDIR}/                      (static archives)
#      - ${CMAKE_INSTALL_LIBDIR}/cmake/Stratum/        (StratumConfig.cmake, StratumConfigVersion.cmake, StratumTargets.cmake)
#      - ${CMAKE_INSTALL_DATADIR}/stratum/shaders/     (compiled SPIR-V shaders when GPU enabled)
#      - ${CMAKE_INSTALL_BINDIR}/                      (stratum, stratum_bench executables when GPU enabled)
#   2. Build-tree StratumConfig.cmake + StratumTargets.cmake in ${CMAKE_BINARY_DIR}
#      for seamless in-tree/build-tree consumption via -DCMAKE_PREFIX_PATH=<build>.

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_stratum_export_targets
    stratum_core
    stratum_ecs
    stratum_platform
    stratum_assets
    stratum_terrain_core
    stratum_rhi_core
    stratum_lighting_core
    stratum_particles_core
    stratum_scene
    stratum_world
    stratum_scene_cli
    stratum_physics
    stratum_nav
    stratum_animation_core
    stratum_ai
    StratumPluginAPI
    stratum_plugin
    stratum_audio
    stratum_scripting
    stratum_network
    stratum_ui_core
    stratum_runtime_cpu
    stratum_editor_core
    stratum_mcp_core
    StratumEngine
)

if(NOT STRATUM_NO_VULKAN)
    list(APPEND _stratum_export_targets
        stratum_render
        stratum_animation
        stratum_ui
        stratum_runtime
        stratum_editor
        stratum_mcp
        stratum_bench_lib
    )
endif()

# Filter to targets actually created in this configuration
set(_stratum_valid_export_targets "")
foreach(_t IN LISTS _stratum_export_targets)
    if(TARGET "${_t}")
        list(APPEND _stratum_valid_export_targets "${_t}")
    endif()
endforeach()

install(TARGETS ${_stratum_valid_export_targets}
    EXPORT StratumTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

# 1. Build-tree export & config (for -DCMAKE_PREFIX_PATH=<build_dir>)
export(EXPORT StratumTargets
    FILE "${CMAKE_BINARY_DIR}/StratumTargets.cmake"
    NAMESPACE Stratum::
)

set(STRATUM_CONFIG_INCLUDEDIR "${CMAKE_SOURCE_DIR}/include")
set(STRATUM_CONFIG_LIBDIR "${CMAKE_BINARY_DIR}/src")
set(STRATUM_CONFIG_BINDIR "${CMAKE_BINARY_DIR}/src/cli")
set(STRATUM_CONFIG_SHADERDIR "${CMAKE_BINARY_DIR}/share/stratum/shaders")
set(STRATUM_CONFIG_SOURCEDIR "${CMAKE_SOURCE_DIR}/src/core")

configure_package_config_file(
    "${CMAKE_SOURCE_DIR}/cmake/StratumConfig.cmake.in"
    "${CMAKE_BINARY_DIR}/StratumConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_BINARY_DIR}"
    PATH_VARS
        STRATUM_CONFIG_INCLUDEDIR
        STRATUM_CONFIG_LIBDIR
        STRATUM_CONFIG_BINDIR
        STRATUM_CONFIG_SHADERDIR
        STRATUM_CONFIG_SOURCEDIR
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

write_basic_package_version_file(
    "${CMAKE_BINARY_DIR}/StratumConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

# 2. Relocatable install-tree export & config (100% ${PACKAGE_PREFIX_DIR}-relative, ZERO hardcoded paths!)
set(_stratum_cmake_install_dir "${CMAKE_INSTALL_LIBDIR}/cmake/Stratum")

install(EXPORT StratumTargets
    FILE StratumTargets.cmake
    NAMESPACE Stratum::
    DESTINATION "${_stratum_cmake_install_dir}"
)

set(STRATUM_CONFIG_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
set(STRATUM_CONFIG_SOURCEDIR "${CMAKE_INSTALL_DATADIR}/stratum/src")
set(STRATUM_CONFIG_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
set(STRATUM_CONFIG_BINDIR "${CMAKE_INSTALL_BINDIR}")
set(STRATUM_CONFIG_SHADERDIR "${CMAKE_INSTALL_DATADIR}/stratum/shaders")

file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/cmake-install")
configure_package_config_file(
    "${CMAKE_SOURCE_DIR}/cmake/StratumConfig.cmake.in"
    "${CMAKE_BINARY_DIR}/cmake-install/StratumConfig.cmake"
    INSTALL_DESTINATION "${_stratum_cmake_install_dir}"
    PATH_VARS
        STRATUM_CONFIG_INCLUDEDIR
        STRATUM_CONFIG_LIBDIR
        STRATUM_CONFIG_BINDIR
        STRATUM_CONFIG_SHADERDIR
        STRATUM_CONFIG_SOURCEDIR
    NO_SET_AND_CHECK_MACRO
    NO_CHECK_REQUIRED_COMPONENTS_MACRO
)

install(FILES
    "${CMAKE_BINARY_DIR}/cmake-install/StratumConfig.cmake"
    "${CMAKE_BINARY_DIR}/StratumConfigVersion.cmake"
    DESTINATION "${_stratum_cmake_install_dir}"
)

# 3. Public headers
install(DIRECTORY "${CMAKE_SOURCE_DIR}/include/stratum"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

if(NOT STRATUM_NO_VULKAN AND EXISTS "${CMAKE_SOURCE_DIR}/benchmarks/include/stratum")
    install(DIRECTORY "${CMAKE_SOURCE_DIR}/benchmarks/include/stratum"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/benchmarks/budgets")
    install(DIRECTORY "${CMAKE_SOURCE_DIR}/benchmarks/budgets/"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/stratum/budgets"
        FILES_MATCHING PATTERN "*.json"
    )
endif()

# Games opt in to this source with stratum_count_cpp_heap(); no library may replace their operator new
install(FILES "${CMAKE_SOURCE_DIR}/src/core/cpp_heap_counter.cpp"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/stratum/src"
)

# 4. Compiled SPIR-V shaders (when GPU/Vulkan enabled)
if(NOT STRATUM_NO_VULKAN)
    get_property(_stratum_spv_files GLOBAL PROPERTY STRATUM_COMPILED_SPV_FILES)
    if(_stratum_spv_files)
        install(FILES ${_stratum_spv_files}
            DESTINATION "${CMAKE_INSTALL_DATADIR}/stratum/shaders"
        )
    endif()
endif()

# 5. Standalone CLI & Benchmark executables with relocatable install RPATH (zero build-tree paths)
set(_stratum_install_bins "")
if(TARGET stratum_cli)
    list(APPEND _stratum_install_bins stratum_cli)
endif()
if(TARGET stratum_bench)
    list(APPEND _stratum_install_bins stratum_bench)
endif()

if(_stratum_install_bins)
    if(APPLE)
        set_target_properties(${_stratum_install_bins} PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "@executable_path/../${CMAKE_INSTALL_LIBDIR}"
            INSTALL_RPATH_USE_LINK_PATH FALSE
        )
    elseif(NOT WIN32)
        set_target_properties(${_stratum_install_bins} PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
            INSTALL_RPATH_USE_LINK_PATH FALSE
        )
    endif()

    install(TARGETS ${_stratum_install_bins}
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

# 6. Ensure SDK relocation tests automatically depend on EVERY buildable install target
# (libraries, shaders via library deps, and CLI/bench executables) so targeted builds
# such as `cmake --build <dir> --target test_sdk_relocation_cpu` always succeed on `cmake --install`.
set(_stratum_install_build_deps "")
foreach(_dep_t IN LISTS _stratum_valid_export_targets _stratum_install_bins)
    if(TARGET "${_dep_t}")
        get_target_property(_dep_type "${_dep_t}" TYPE)
        if(NOT _dep_type STREQUAL "INTERFACE_LIBRARY")
            list(APPEND _stratum_install_build_deps "${_dep_t}")
        endif()
    endif()
endforeach()

if(_stratum_install_build_deps)
    foreach(_reloc_test IN ITEMS
        test_sdk_relocation_cpu
        test_sdk_relocation
        test_second_sdk_game_cpu
        test_second_sdk_game
        test_flagship_vertical_slice_cpu
        test_flagship_vertical_slice
    )
        if(TARGET "${_reloc_test}")
            add_dependencies("${_reloc_test}" ${_stratum_install_build_deps})
        endif()
    endforeach()
endif()
