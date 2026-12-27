# Reference Sample Plugin & ABI Negative-Test Plugins (linking ONLY StratumPluginAPI headers!)

add_library(sample_plugin SHARED
    sample_plugin.cpp
)
target_link_libraries(sample_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(sample_plugin PRIVATE cxx_std_23)

add_library(bad_version_plugin SHARED
    bad_version_plugin.cpp
)
target_link_libraries(bad_version_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(bad_version_plugin PRIVATE cxx_std_23)

add_library(failing_load_plugin SHARED
    failing_load_plugin.cpp
)
target_link_libraries(failing_load_plugin PRIVATE Stratum::PluginAPI)
target_compile_features(failing_load_plugin PRIVATE cxx_std_23)
