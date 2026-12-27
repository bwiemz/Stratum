#include "stratum/plugin/plugin_abi.hpp"

#include <cstring>

namespace {

void dummy_sys(const StratumPluginSystemContext*, void*) {}
int32_t dummy_import(StratumPluginImportContext*, void*) { return STRATUM_PLUGIN_OK; }
int32_t dummy_cli(const StratumPluginCliContext*, void*) { return STRATUM_PLUGIN_OK; }
void dummy_panel(const StratumPluginUiDrawApi*, void*) {}
int32_t dummy_mcp(StratumPluginMcpCallContext*, void*) { return STRATUM_PLUGIN_OK; }
uint8_t dummy_bt(const StratumPluginBtContext*, void*) { return STRATUM_PLUGIN_BT_SUCCESS; }
int32_t dummy_mat(StratumPluginMaterialCodegenContext*, void*) { return STRATUM_PLUGIN_OK; }

// Uses the exact same plugin name ("SamplePlugin") so reload_plugin() pre-validation passes,
// then intentionally leaks 256B via host->alloc, registers partial hooks, and fails on_load().
int32_t same_name_fail_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }

    // Intentionally NOT freed before returning error -> PluginManager must reclaim!
    void* leaked = host->alloc(ctx, 256u, 16u);
    if (leaked) {
        std::memset(leaked, 0xEE, 256u);
    }

    StratumPluginComponentDesc comp{"TempReloadComp", 8u, 4u, "{}"};
    (void)host->register_component(ctx, &comp);
    (void)host->register_system(ctx, "temp_reload_sys", STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &dummy_sys, nullptr);
    (void)host->register_asset_importer(ctx, ".sttmpreload", &dummy_import, nullptr);
    (void)host->register_cli_command(ctx, "temp-reload-cmd", "rollback me", &dummy_cli, nullptr);
    (void)host->register_editor_panel(ctx, "Temp Reload Panel", &dummy_panel, nullptr);
    (void)host->register_mcp_tool(ctx, "temp.reload", "rollback me", "{}", &dummy_mcp, nullptr);
    (void)host->register_bt_node(ctx, "TempReloadBt", &dummy_bt, nullptr);
    (void)host->register_material_node(ctx, "TempReloadMat", &dummy_mat, nullptr);

    return STRATUM_PLUGIN_ERR_INTERNAL;
}

void same_name_fail_on_unload(StratumPluginContext*) {}

const StratumPluginDesc kSameNameFailDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "SamplePlugin",
    "9.9.9-broken",
    &same_name_fail_on_load,
    &same_name_fail_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kSameNameFailDescriptor;
}
