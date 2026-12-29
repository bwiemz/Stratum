#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
    #define STRATUM_PLUGIN_EXPORT __declspec(dllexport)
    #ifndef STRATUM_EXPORT
        #define STRATUM_EXPORT __declspec(dllexport)
    #endif
#else
    #define STRATUM_PLUGIN_EXPORT __attribute__((visibility("default")))
    #ifndef STRATUM_EXPORT
        #define STRATUM_EXPORT __attribute__((visibility("default")))
    #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define STRATUM_PLUGIN_API_VERSION 1u

enum StratumPluginResultCode {
    STRATUM_PLUGIN_OK = 0,
    STRATUM_PLUGIN_ERR_INVALID_ARG = 1,
    STRATUM_PLUGIN_ERR_ALREADY_EXISTS = 2,
    STRATUM_PLUGIN_ERR_INTERNAL = 3,
    STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL = 4,
    STRATUM_PLUGIN_ERR_NOT_FOUND = 5
};

enum StratumPluginLogLevel {
    STRATUM_PLUGIN_LOG_DEBUG = 0,
    STRATUM_PLUGIN_LOG_INFO = 1,
    STRATUM_PLUGIN_LOG_WARN = 2,
    STRATUM_PLUGIN_LOG_ERROR = 3
};

enum StratumPluginPhase {
    STRATUM_PLUGIN_PHASE_FIXED_UPDATE = 0,
    STRATUM_PLUGIN_PHASE_VARIABLE_UPDATE = 1
};

/* Additive v1 schedule phases (Rank 12 ECS SystemScheduler integration) */
enum StratumPluginSchedulePhase {
    STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS  = 0,
    STRATUM_PLUGIN_SCHED_FIXED_PHYSICS      = 1,
    STRATUM_PLUGIN_SCHED_FIXED_POST_PHYSICS = 2,
    STRATUM_PLUGIN_SCHED_VARIABLE_UPDATE    = 3,
    STRATUM_PLUGIN_SCHED_RENDER_PREP        = 4
};

enum StratumPluginBtStatus {
    STRATUM_PLUGIN_BT_SUCCESS = 0,
    STRATUM_PLUGIN_BT_FAILURE = 1,
    STRATUM_PLUGIN_BT_RUNNING = 2
};

enum StratumPluginMaterialPinType {
    STRATUM_PLUGIN_MAT_PIN_FLOAT = 0,
    STRATUM_PLUGIN_MAT_PIN_VEC3 = 2
};

enum StratumPluginPropertyType {
    STRATUM_PLUGIN_PROP_BOOL = 0,
    STRATUM_PLUGIN_PROP_INT32 = 1,
    STRATUM_PLUGIN_PROP_UINT32 = 2,
    STRATUM_PLUGIN_PROP_INT64 = 3,
    STRATUM_PLUGIN_PROP_UINT64 = 4,
    STRATUM_PLUGIN_PROP_FLOAT = 5,
    STRATUM_PLUGIN_PROP_DOUBLE = 6,
    STRATUM_PLUGIN_PROP_FLOAT2 = 7,
    STRATUM_PLUGIN_PROP_FLOAT3 = 8,
    STRATUM_PLUGIN_PROP_FLOAT4 = 9,
    STRATUM_PLUGIN_PROP_QUAT = 10,
    STRATUM_PLUGIN_PROP_STRING = 11,
    STRATUM_PLUGIN_PROP_ASSET_URI = 12,
    STRATUM_PLUGIN_PROP_ENUM = 13,
    STRATUM_PLUGIN_PROP_FLAGS = 14
};

enum StratumPluginPropertyFlagBits {
    STRATUM_PLUGIN_PROP_FLAG_NONE = 0u,
    STRATUM_PLUGIN_PROP_FLAG_READ_ONLY = 1u << 0,
    STRATUM_PLUGIN_PROP_FLAG_SERIALIZABLE = 1u << 1,
    STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE = 1u << 2,
    STRATUM_PLUGIN_PROP_FLAG_REPLICATED = 1u << 3
};

/* Opaque per-plugin context handle owned by the Stratum host. */
typedef struct StratumPluginContext StratumPluginContext;

/* 1. Custom ECS Component Descriptor */
typedef struct StratumPluginComponentDesc {
    const char* name;
    uint32_t data_size;
    uint32_t data_align;
    const char* schema_json;
} StratumPluginComponentDesc;

/* 1b. Optional Declarative Property Reflection Descriptor (additive v1 extension) */
typedef struct StratumPluginPropertyDesc {
    const char* name;
    const char* display_name;
    const char* category;
    const char* tooltip;
    uint32_t type;        /* StratumPluginPropertyType */
    uint32_t offset;
    uint32_t size;
    uint32_t flags;       /* StratumPluginPropertyFlagBits */
    uint8_t has_range;
    double min_val;
    double max_val;
    double step;
    const char* enum_entries_json;   /* Optional JSON array: [{"name":"Idle","value":0},...] */
    const char* default_value_json;  /* Optional JSON value literal, e.g. "25.0", "true", "\"v1\"" */
    const char* asset_filter;
} StratumPluginPropertyDesc;

typedef struct StratumPluginComponentReflectionDesc {
    uint32_t struct_size;
    const char* component_name;
    const char* display_name;
    const char* category;
    uint32_t version;
    const StratumPluginPropertyDesc* properties;
    uint32_t property_count;
} StratumPluginComponentReflectionDesc;

/* 2. Deterministic Fixed/Variable System Callback */
typedef struct StratumPluginSystemContext {
    float dt;
    double sim_time;
    uint64_t fixed_tick;
    uint32_t entity_count;
    void* runtime_opaque;
} StratumPluginSystemContext;

typedef void (*StratumPluginSystemFn)(const StratumPluginSystemContext* sys_ctx, void* user_data);

/* 2b. Optional Dependency-Scheduled System Descriptor (additive v1 extension).
 * Legacy v1 plugins calling host->register_system() continue to default safely to
 * main_thread_only = 1 (exclusive barrier). Plugins using register_scheduled_system()
 * declare explicit component/resource read/write access sets for parallel wave scheduling. */
typedef struct StratumPluginSystemScheduleDesc {
    uint32_t struct_size;
    const char* name;
    uint32_t phase; /* StratumPluginSchedulePhase */
    StratumPluginSystemFn fn;
    void* user_data;
    const char* const* read_components;
    uint32_t read_component_count;
    const char* const* write_components;
    uint32_t write_component_count;
    const char* const* read_resources;
    uint32_t read_resource_count;
    const char* const* write_resources;
    uint32_t write_resource_count;
    const char* const* before;
    uint32_t before_count;
    const char* const* after;
    uint32_t after_count;
    uint8_t main_thread_only;
} StratumPluginSystemScheduleDesc;

/* 3. Custom Asset Importer Callback (hooks into AssetDatabase / AssetCooker) */
typedef struct StratumPluginImportContext {
    const char* source_path;
    const char* out_dir;
    const char* asset_name;
    char* out_cooked_path;
    size_t out_cooked_path_cap;
    char* out_error;
    size_t out_error_cap;
} StratumPluginImportContext;

typedef int32_t (*StratumPluginAssetImportFn)(StratumPluginImportContext* import_ctx, void* user_data);

/* 4. Custom CLI Subcommand Callback (hooks into `stratum <cmd>`) */
typedef void (*StratumPluginWriteFn)(const char* text, size_t len, void* stream_ctx);

typedef struct StratumPluginCliContext {
    int argc;
    const char* const* argv;
    StratumPluginWriteFn write_stdout;
    StratumPluginWriteFn write_stderr;
    void* stream_ctx;
} StratumPluginCliContext;

typedef int32_t (*StratumPluginCliCommandFn)(const StratumPluginCliContext* cli_ctx, void* user_data);

/* 5. Custom Editor Panel Callback (hooks into EditorApp UiCanvas) */
typedef struct StratumPluginUiDrawApi {
    uint32_t api_version;
    float x;
    float y;
    float w;
    float h;
    void* canvas_ctx;
    void (*add_rect_filled)(void* canvas_ctx, float x, float y, float w, float h, uint32_t rgba);
    void (*add_text)(void* canvas_ctx, float x, float y, const char* text, uint32_t rgba, float scale);
    int32_t (*button)(void* canvas_ctx, const char* id, const char* label, float x, float y, float w, float h);
} StratumPluginUiDrawApi;

typedef void (*StratumPluginEditorPanelFn)(const StratumPluginUiDrawApi* ui, void* user_data);

/* 6. Custom MCP Tool Callback (hooks into Rank 10 AuthoringSession & `stratum mcp`) */
typedef struct StratumPluginMcpCallContext {
    const char* tool_name;
    const char* args_json;
    char* out_json;
    size_t out_json_cap;
    size_t* out_json_len;
    char* out_error;
    size_t out_error_cap;
} StratumPluginMcpCallContext;

typedef int32_t (*StratumPluginMcpToolFn)(StratumPluginMcpCallContext* call_ctx, void* user_data);

/* 7. Custom Behavior Tree Leaf Callback (hooks into Rank 22 BtLeafRegistry) */
typedef struct StratumPluginBtContext {
    uint64_t agent_entity_packed;
    float dt;
    const char* node_name;
    const char* custom_type;
    const char* (*get_arg)(void* host_bt_ctx, const char* key);
    int32_t (*bb_set_string)(void* host_bt_ctx, const char* key, const char* value);
    int32_t (*bb_set_float)(void* host_bt_ctx, const char* key, float value);
    int32_t (*bb_set_int)(void* host_bt_ctx, const char* key, int32_t value);
    int32_t (*bb_set_bool)(void* host_bt_ctx, const char* key, int32_t value);
    int32_t (*bb_get_float)(void* host_bt_ctx, const char* key, float* out_value);
    int32_t (*bb_get_int)(void* host_bt_ctx, const char* key, int32_t* out_value);
    float* mem_f0;
    int32_t* mem_i0;
    void* host_bt_ctx;
} StratumPluginBtContext;

typedef uint8_t (*StratumPluginBtLeafFn)(const StratumPluginBtContext* bt_ctx, void* user_data);

/* 8. Custom Material Graph Node Callback (hooks into Rank 20 MaterialGraph) */
typedef struct StratumPluginMaterialCodegenContext {
    uint32_t node_id;
    const char* node_name;
    const char* custom_type;
    const char* input_a_glsl;
    const char* input_b_glsl;
    const char* input_t_glsl;
    float param_a;
    float param_b;
    float param_t;
    float cpu_a[3];
    float cpu_b[3];
    float cpu_t;
    char* out_glsl_stmt;
    size_t out_glsl_stmt_cap;
    char* out_glsl_expr;
    size_t out_glsl_expr_cap;
    uint8_t* out_pin_type;
    float out_cpu_rgb[3];
    float* out_cpu_scalar;
    char* out_error;
    size_t out_error_cap;
} StratumPluginMaterialCodegenContext;

typedef int32_t (*StratumPluginMaterialNodeFn)(StratumPluginMaterialCodegenContext* mat_ctx, void* user_data);

/* 9. Custom Temporal Upscaler Provider Callback (Rank 30 — optional additive v1 extension) */
typedef struct StratumPluginUpscalerInitDesc {
    uint32_t struct_size;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    uint32_t quality_mode;
    float sharpness;
    void* vk_instance;
    void* vk_physical_device;
    void* vk_device;
    void* vk_get_instance_proc_addr;
    void* vk_get_device_proc_addr;
} StratumPluginUpscalerInitDesc;

typedef struct StratumPluginUpscalerDispatchDesc {
    uint32_t struct_size;
    void* vk_command_buffer;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    uint32_t frame_index;
    uint32_t reset_history;
    float jitter_x_px;
    float jitter_y_px;
    float sharpness;
    float exposure;
    float near_z;
    float far_z;
    void* color_image;
    void* color_view;
    void* depth_image;
    void* depth_view;
    void* velocity_image;
    void* velocity_view;
    void* output_image;
    void* output_view;
} StratumPluginUpscalerDispatchDesc;

typedef int32_t (*StratumPluginUpscalerIsSupportedFn)(const StratumPluginUpscalerInitDesc* desc, void* user_data);
typedef int32_t (*StratumPluginUpscalerInitFn)(const StratumPluginUpscalerInitDesc* desc, void* user_data);
typedef int32_t (*StratumPluginUpscalerEvaluateFn)(const StratumPluginUpscalerDispatchDesc* desc, void* user_data);
typedef void (*StratumPluginUpscalerShutdownFn)(void* user_data);

typedef struct StratumPluginUpscalerProviderDesc {
    const char* name;
    int32_t priority;
    StratumPluginUpscalerIsSupportedFn is_supported;
    StratumPluginUpscalerInitFn init;
    StratumPluginUpscalerEvaluateFn evaluate;
    StratumPluginUpscalerShutdownFn shutdown;
    void* user_data;
} StratumPluginUpscalerProviderDesc;

/* 10. Deterministic Simulation State Hooks (additive v1 extension for save/load & replay) */
typedef void (*StratumPluginStateResetFn)(void* user_data);
typedef uint64_t (*StratumPluginStateHashFn)(void* user_data);
typedef int32_t (*StratumPluginStateSerializeFn)(uint8_t* out_buf,
                                                 size_t out_cap,
                                                 size_t* out_size,
                                                 void* user_data);
typedef int32_t (*StratumPluginStateDeserializeFn)(const uint8_t* data,
                                                   size_t size,
                                                   void* user_data);

typedef struct StratumPluginStateHooksDesc {
    uint32_t struct_size;
    StratumPluginStateResetFn reset_state;
    StratumPluginStateHashFn compute_state_hash;
    StratumPluginStateSerializeFn serialize_state;
    StratumPluginStateDeserializeFn deserialize_state;
    void* user_data;
} StratumPluginStateHooksDesc;

/* ABI-stable Host VTable passed into plugin on_load() */
typedef struct StratumPluginHost {
    uint32_t api_version;
    uint32_t struct_size;

    int32_t (*register_component)(StratumPluginContext* ctx, const StratumPluginComponentDesc* desc);
    int32_t (*register_system)(StratumPluginContext* ctx,
                               const char* name,
                               uint32_t phase,
                               StratumPluginSystemFn fn,
                               void* user_data);
    int32_t (*register_asset_importer)(StratumPluginContext* ctx,
                                       const char* extension,
                                       StratumPluginAssetImportFn fn,
                                       void* user_data);
    int32_t (*register_cli_command)(StratumPluginContext* ctx,
                                    const char* name,
                                    const char* help,
                                    StratumPluginCliCommandFn fn,
                                    void* user_data);
    int32_t (*register_editor_panel)(StratumPluginContext* ctx,
                                     const char* title,
                                     StratumPluginEditorPanelFn draw_fn,
                                     void* user_data);
    int32_t (*register_mcp_tool)(StratumPluginContext* ctx,
                                 const char* name,
                                 const char* description,
                                 const char* input_schema_json,
                                 StratumPluginMcpToolFn call_fn,
                                 void* user_data);
    int32_t (*register_bt_node)(StratumPluginContext* ctx,
                                const char* type_name,
                                StratumPluginBtLeafFn tick_fn,
                                void* user_data);
    int32_t (*register_material_node)(StratumPluginContext* ctx,
                                      const char* type_name,
                                      StratumPluginMaterialNodeFn codegen_fn,
                                      void* user_data);

    void (*log)(StratumPluginContext* ctx, uint32_t level, const char* tag, const char* message);
    void* (*alloc)(StratumPluginContext* ctx, size_t size, size_t align);
    void (*free)(StratumPluginContext* ctx, void* ptr, size_t size);

    /* Additive v1 extension (check host->struct_size >= sizeof(StratumPluginHost)) */
    int32_t (*register_upscaler_provider)(StratumPluginContext* ctx,
                                          const StratumPluginUpscalerProviderDesc* desc);

    /* Additive v1 extension (Rank 11 declarative component reflection metadata) */
    int32_t (*register_component_properties)(StratumPluginContext* ctx,
                                             const StratumPluginComponentReflectionDesc* desc);

    /* Additive v1 extension (Rank 12 dependency-scheduled plugin systems with access metadata) */
    int32_t (*register_scheduled_system)(StratumPluginContext* ctx,
                                         const StratumPluginSystemScheduleDesc* desc);

    /* Additive v1 extension (deterministic state reset/hash/save/restore hooks) */
    int32_t (*register_state_hooks)(StratumPluginContext* ctx,
                                    const StratumPluginStateHooksDesc* desc);
} StratumPluginHost;

typedef int32_t (*StratumPluginOnLoadFn)(const StratumPluginHost* host, StratumPluginContext* ctx);
typedef void (*StratumPluginOnUnloadFn)(StratumPluginContext* ctx);

/* Plugin Entry Descriptor exported via stratum_plugin_get_descriptor() */
typedef struct StratumPluginDesc {
    uint32_t api_version;
    const char* name;
    const char* version;
    StratumPluginOnLoadFn on_load;
    StratumPluginOnUnloadFn on_unload;
} StratumPluginDesc;

typedef const StratumPluginDesc* (*StratumPluginGetDescriptorFn)(void);

#ifdef __cplusplus
} /* extern "C" */
#endif
