#include "stratum/scripting/script_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kStateMagic = 0x56315354u; // Matches v1 state wire format

struct SerializedState {
    uint32_t magic = kStateMagic;
    uint32_t counter = 0;
    float accum_dt = 0.0f;
};

struct ModuleInstanceV2 {
    const StratumScriptHostApi* host = nullptr;
    void* host_ctx = nullptr;
    uint64_t entity = STRATUM_SCRIPT_NULL_ENTITY;
    uint32_t counter = 0;
    float accum_dt = 0.0f;
};

void* v2_create(const StratumScriptHostApi* host, void* host_ctx, uint64_t entity) {
    auto* inst = new ModuleInstanceV2{};
    inst->host = host;
    inst->host_ctx = host_ctx;
    inst->entity = entity;
    return inst;
}

void v2_destroy(void* instance) {
    delete static_cast<ModuleInstanceV2*>(instance);
}

void v2_on_init(void* instance) {
    auto* inst = static_cast<ModuleInstanceV2*>(instance);
    if (!inst) return;
    inst->counter = 500u;
    if (inst->host && inst->host->log_info) {
        inst->host->log_info(inst->host_ctx, "test_module_v2 initialized");
    }
}

void v2_on_update(void* instance, float dt) {
    auto* inst = static_cast<ModuleInstanceV2*>(instance);
    if (!inst || !inst->host) return;
    inst->counter += 10u;
    inst->accum_dt += dt;

    StratumVec3 pos{0.0f, 0.0f, 0.0f};
    if (inst->host->get_position && inst->host->get_position(inst->host_ctx, inst->entity, &pos)) {
        pos.x += 5.0f * dt;
        pos.z = static_cast<float>(inst->counter);
        if (inst->host->set_position) {
            inst->host->set_position(inst->host_ctx, inst->entity, pos);
        }
    }

    if (inst->host->just_action_pressed &&
        inst->host->just_action_pressed(inst->host_ctx, "Jump")) {
        if (inst->host->apply_impulse) {
            inst->host->apply_impulse(inst->host_ctx, inst->entity, StratumVec3{0.0f, 20.0f, 0.0f});
        }
        if (inst->host->play_audio) {
            inst->host->play_audio(inst->host_ctx, "audio://pulse", 0.6f, 1.0f, false, pos);
        }
    }
}

size_t v2_serialize(void* instance, void* out_bytes, size_t capacity) {
    auto* inst = static_cast<ModuleInstanceV2*>(instance);
    if (!inst) return 0;
    const size_t needed = sizeof(SerializedState);
    if (!out_bytes || capacity < needed) {
        return needed;
    }
    SerializedState wire{};
    wire.magic = kStateMagic;
    wire.counter = inst->counter;
    wire.accum_dt = inst->accum_dt;
    std::memcpy(out_bytes, &wire, needed);
    return needed;
}

bool v2_deserialize(void* instance, const void* in_bytes, size_t len) {
    auto* inst = static_cast<ModuleInstanceV2*>(instance);
    if (!inst || !in_bytes || len != sizeof(SerializedState)) {
        return false;
    }
    SerializedState wire{};
    std::memcpy(&wire, in_bytes, sizeof(SerializedState));
    if (wire.magic != kStateMagic) {
        return false;
    }
    inst->counter = wire.counter;
    inst->accum_dt = wire.accum_dt;
    return true;
}

const StratumScriptModuleDesc kDescV2 = {
    .abi_version = STRATUM_SCRIPT_ABI_VERSION,
    .reserved = 0u,
    .module_name = "test_module_v2",
    .create_instance = &v2_create,
    .destroy_instance = &v2_destroy,
    .on_init = &v2_on_init,
    .on_update = &v2_on_update,
    .serialize_state = &v2_serialize,
    .deserialize_state = &v2_deserialize,
};

} // namespace

extern "C" STRATUM_SCRIPT_EXPORT const StratumScriptModuleDesc* stratum_script_get_descriptor(void) {
    return &kDescV2;
}
