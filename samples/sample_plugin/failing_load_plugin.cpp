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

int32_t failing_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }

    // Allocate tracked memory, register EVERY hook type, then free memory and fail on_load!
    // PluginManager MUST roll back EVERY partial registration with zero lingering hooks & zero leaks.
    void* tmp = host->alloc(ctx, 128u, 16u);
    if (tmp) {
        std::memset(tmp, 0xAB, 128u);
    }

    StratumPluginComponentDesc comp{"PartialComp", 8u, 4u, "{}"};
    (void)host->register_component(ctx, &comp);
    (void)host->register_system(ctx, "partial_sys", STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &dummy_sys, nullptr);
    (void)host->register_asset_importer(ctx, ".stpartial", &dummy_import, nullptr);
    (void)host->register_cli_command(ctx, "partial-cmd", "Should be rolled back", &dummy_cli, nullptr);
    (void)host->register_editor_panel(ctx, "Partial Panel", &dummy_panel, nullptr);
    (void)host->register_mcp_tool(ctx, "partial.tool", "Should be rolled back",
                                  "{\"type\":\"object\",\"properties\":{}}", &dummy_mcp, nullptr);
    (void)host->register_bt_node(ctx, "PartialBtLeaf", &dummy_bt, nullptr);
    (void)host->register_material_node(ctx, "PartialMatNode", &dummy_mat, nullptr);

    if (tmp) {
        host->free(ctx, tmp, 128u);
    }
    return STRATUM_PLUGIN_ERR_INTERNAL;
}

void failing_on_unload(StratumPluginContext* ctx) {
    (void)ctx;
}

const StratumPluginDesc kFailingDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "FailingLoadPlugin",
    "0.1.0",
    &failing_on_load,
    &failing_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kFailingDescriptor;
}
