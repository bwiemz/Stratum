#pragma once

// Self-contained C/C++ ABI header for hot-reloadable Stratum native script modules.
// MUST NOT include any stratum_core headers or reference MemoryTracker so native .so
// modules never duplicate static globals across DSO boundaries.

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

#if defined(_WIN32)
    #define STRATUM_SCRIPT_EXPORT __declspec(dllexport)
#else
    #define STRATUM_SCRIPT_EXPORT __attribute__((visibility("default")))
#endif

#define STRATUM_SCRIPT_ABI_VERSION 1u
#define STRATUM_SCRIPT_NULL_ENTITY UINT64_C(0x00000000FFFFFFFF)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StratumVec3 {
    float x;
    float y;
    float z;
} StratumVec3;

typedef struct StratumScriptHostApi {
    uint32_t abi_version;
    uint32_t reserved;

    uint64_t (*entity_find)(void* host_ctx, const char* name);
    uint64_t (*entity_create)(void* host_ctx, const char* name);
    void (*entity_destroy)(void* host_ctx, uint64_t entity);

    bool (*get_position)(void* host_ctx, uint64_t entity, StratumVec3* out_pos);
    bool (*set_position)(void* host_ctx, uint64_t entity, StratumVec3 pos);
    bool (*apply_impulse)(void* host_ctx, uint64_t entity, StratumVec3 impulse);
    bool (*get_velocity)(void* host_ctx, uint64_t entity, StratumVec3* out_vel);

    bool (*is_action_pressed)(void* host_ctx, const char* action_name);
    bool (*just_action_pressed)(void* host_ctx, const char* action_name);
    float (*get_axis)(void* host_ctx, const char* axis_name);

    uint32_t (*play_audio)(void* host_ctx,
                           const char* clip_uri,
                           float volume,
                           float pitch,
                           bool spatial,
                           StratumVec3 pos);
    void (*log_info)(void* host_ctx, const char* message);
} StratumScriptHostApi;

typedef struct StratumScriptModuleDesc {
    uint32_t abi_version;
    uint32_t reserved;
    const char* module_name;

    // Allocates and initializes a script instance bound to `entity`.
    void* (*create_instance)(const StratumScriptHostApi* host, void* host_ctx, uint64_t entity);

    // Destroys a script instance created by `create_instance`.
    void (*destroy_instance)(void* instance);

    // Called once after initial creation (not invoked when restored via deserialize_state).
    void (*on_init)(void* instance);

    // Called once per simulation/frame tick with frame delta `dt` in seconds.
    void (*on_update)(void* instance, float dt);

    // Serializes instance state into `out_bytes` (up to `capacity` bytes).
    // Returns number of bytes written; if `out_bytes == nullptr` or `capacity < needed`,
    // returns `needed` (bytes required) without writing past `capacity`.
    size_t (*serialize_state)(void* instance, void* out_bytes, size_t capacity);

    // Restores instance state from `in_bytes` of length `len`. Returns true on success.
    bool (*deserialize_state)(void* instance, const void* in_bytes, size_t len);
} StratumScriptModuleDesc;

// Required module entry point symbol.
typedef const StratumScriptModuleDesc* (*StratumScriptGetDescriptorFn)(void);

#ifdef __cplusplus
} // extern "C"

static_assert(sizeof(StratumVec3) == 12, "StratumVec3 ABI size mismatch");
#endif
