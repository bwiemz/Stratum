#include "stratum/scripting/script_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kStateMagic = 0x56315354u; // "ST1V"

struct SerializedState {
    uint32_t magic = kStateMagic;
    uint32_t counter = 0;
    float accum_dt = 0.0f;
};

struct ModuleInstanceV1 {
    const StratumScriptHostApi* host = nullptr;
    void* host_ctx = nullptr;
    uint64_t entity = STRATUM_SCRIPT_NULL_ENTITY;
    uint32_t counter = 0;
    float accum_dt = 0.0f;
};

void* v1_create(const StratumScriptHostApi* host, void* host_ctx, uint64_t entity) {
    auto* inst = new ModuleInstanceV1{};
    inst->host = host;
    inst->host_ctx = host_ctx;
    inst->entity = entity;
    return inst;
}

void v1_destroy(void* instance) {
    delete static_cast<ModuleInstanceV1*>(instance);
}

void v1_on_init(void* instance) {
    auto* inst = static_cast<ModuleInstanceV1*>(instance);
    if (!inst) return;
    inst->counter = 100u;
    if (inst->host && inst->host->log_info) {
        inst->host->log_info(inst->host_ctx, "test_module_v1 initialized");
    }
}

void v1_on_update(void* instance, float dt) {
    auto* inst = static_cast<ModuleInstanceV1*>(instance);
    if (!inst || !inst->host) return;
    inst->counter += 1u;
    inst->accum_dt += dt;

    StratumVec3 pos{0.0f, 0.0f, 0.0f};
    if (inst->host->get_position && inst->host->get_position(inst->host_ctx, inst->entity, &pos)) {
        pos.x += 1.0f * dt;
        if (inst->host->set_position) {
            inst->host->set_position(inst->host_ctx, inst->entity, pos);
        }
    }

    if (inst->host->just_action_pressed &&
        inst->host->just_action_pressed(inst->host_ctx, "Jump")) {
        if (inst->host->apply_impulse) {
            inst->host->apply_impulse(inst->host_ctx, inst->entity, StratumVec3{0.0f, 8.0f, 0.0f});
        }
        if (inst->host->play_audio) {
            inst->host->play_audio(inst->host_ctx, "audio://sine/440", 0.5f, 1.0f, false, pos);
        }
    }
}

size_t v1_serialize(void* instance, void* out_bytes, size_t capacity) {
    auto* inst = static_cast<ModuleInstanceV1*>(instance);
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

bool v1_deserialize(void* instance, const void* in_bytes, size_t len) {
    auto* inst = static_cast<ModuleInstanceV1*>(instance);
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

const StratumScriptModuleDesc kDescV1 = {
    .abi_version = STRATUM_SCRIPT_ABI_VERSION,
    .reserved = 0u,
    .module_name = "test_module_v1",
    .create_instance = &v1_create,
    .destroy_instance = &v1_destroy,
    .on_init = &v1_on_init,
    .on_update = &v1_on_update,
    .serialize_state = &v1_serialize,
    .deserialize_state = &v1_deserialize,
};

} // namespace

extern "C" STRATUM_SCRIPT_EXPORT const StratumScriptModuleDesc* stratum_script_get_descriptor(void) {
    return &kDescV1;
}
