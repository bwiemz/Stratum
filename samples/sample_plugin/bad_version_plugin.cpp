#include "stratum/plugin/plugin_abi.hpp"

namespace {

int32_t bad_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    (void)host;
    (void)ctx;
    return STRATUM_PLUGIN_OK;
}

void bad_on_unload(StratumPluginContext* ctx) {
    (void)ctx;
}

const StratumPluginDesc kBadDescriptor{
    999u, /* Deliberately incompatible ABI version */
    "BadVersionPlugin",
    "0.0.1",
    &bad_on_load,
    &bad_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kBadDescriptor;
}
