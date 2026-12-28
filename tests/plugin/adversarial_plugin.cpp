#include "stratum/plugin/plugin_abi.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <string>

namespace {

struct AdvState {
    const StratumPluginHost* host = nullptr;
    StratumPluginContext* ctx = nullptr;
    void* valid_buf = nullptr;
    void* intentional_leak_buf = nullptr;
    bool null_ctx_alloc_rejected = false;
    bool bad_align_rejected = false;
    bool reserved_mcp_all_rejected = false;
    bool reserved_cli_all_rejected = false;
    int32_t dup_panel_rc = STRATUM_PLUGIN_OK;
    bool post_load_all_rejected = false;
    bool invalid_refl_ranges_rejected = false;
    bool invalid_refl_defaults_rejected = false;
    bool invalid_sched_sys_rejected = false;
    std::atomic<uint64_t> tick_count{0ULL};
};

AdvState* g_adv = nullptr;

void write_cstr(char* dst, size_t cap, const std::string& s) {
    if (!dst || cap == 0u) return;
    const size_t n = (s.size() < cap - 1u) ? s.size() : (cap - 1u);
    if (n > 0u) std::memcpy(dst, s.data(), n);
    dst[n] = '\0';
}

void dummy_sys(const StratumPluginSystemContext*, void*) {}
int32_t dummy_import(StratumPluginImportContext*, void*) { return STRATUM_PLUGIN_OK; }
int32_t dummy_cli(const StratumPluginCliContext*, void*) { return STRATUM_PLUGIN_OK; }
void dummy_panel(const StratumPluginUiDrawApi*, void*) {}
int32_t dummy_mcp(StratumPluginMcpCallContext*, void*) { return STRATUM_PLUGIN_OK; }
uint8_t dummy_bt(const StratumPluginBtContext*, void*) { return STRATUM_PLUGIN_BT_SUCCESS; }
int32_t dummy_mat(StratumPluginMaterialCodegenContext*, void*) { return STRATUM_PLUGIN_OK; }

// Importer that returns OK with a non-existent file path (Fix 6 regression)
int32_t import_missing_file(StratumPluginImportContext* ictx, void*) {
    if (!ictx || !ictx->out_dir || !ictx->asset_name) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    const std::filesystem::path fake =
        std::filesystem::path(ictx->out_dir) / (std::string(ictx->asset_name) + "_does_not_exist.cooked");
    write_cstr(ictx->out_cooked_path, ictx->out_cooked_path_cap, fake.string());
    return STRATUM_PLUGIN_OK;
}

// Importer that returns OK with a directory instead of a regular file (Fix 6 regression)
int32_t import_returns_dir(StratumPluginImportContext* ictx, void*) {
    if (!ictx || !ictx->out_dir) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    write_cstr(ictx->out_cooked_path, ictx->out_cooked_path_cap, ictx->out_dir);
    return STRATUM_PLUGIN_OK;
}

bool try_all_post_load_registrations(const StratumPluginHost* host, StratumPluginContext* ctx, const char* prefix) {
    if (!host || !ctx) return false;
    const std::string p(prefix);
    const std::string comp_name = p + "Comp";
    const std::string sys_name = p + "_sys";
    const std::string ext_name = "." + p + "ext";
    const std::string cli_name = p + "-cmd";
    const std::string panel_name = p + " Panel";
    const std::string mcp_name = p + ".tool";
    const std::string bt_name = p + "BtLeaf";
    const std::string mat_name = p + "MatNode";

    StratumPluginComponentDesc cdesc{comp_name.c_str(), 8u, 4u, "{}"};
    const bool r1 = host->register_component(ctx, &cdesc) != STRATUM_PLUGIN_OK;
    const bool r2 = host->register_system(ctx, sys_name.c_str(), STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &dummy_sys, nullptr) != STRATUM_PLUGIN_OK;
    const bool r3 = host->register_asset_importer(ctx, ext_name.c_str(), &dummy_import, nullptr) != STRATUM_PLUGIN_OK;
    const bool r4 = host->register_cli_command(ctx, cli_name.c_str(), "nope", &dummy_cli, nullptr) != STRATUM_PLUGIN_OK;
    const bool r5 = host->register_editor_panel(ctx, panel_name.c_str(), &dummy_panel, nullptr) != STRATUM_PLUGIN_OK;
    const bool r6 = host->register_mcp_tool(ctx, mcp_name.c_str(), "nope", "{}", &dummy_mcp, nullptr) != STRATUM_PLUGIN_OK;
    const bool r7 = host->register_bt_node(ctx, bt_name.c_str(), &dummy_bt, nullptr) != STRATUM_PLUGIN_OK;
    const bool r8 = host->register_material_node(ctx, mat_name.c_str(), &dummy_mat, nullptr) != STRATUM_PLUGIN_OK;
    return r1 && r2 && r3 && r4 && r5 && r6 && r7 && r8;
}

void adv_fixed_tick(const StratumPluginSystemContext*, void* ud) {
    auto* st = static_cast<AdvState*>(ud);
    if (!st) return;
    st->tick_count.fetch_add(1ULL, std::memory_order_relaxed);
    // Fix 2: attempt registering all 8 hooks during tick_systems (must all fail, no iterator invalidation!)
    st->post_load_all_rejected = try_all_post_load_registrations(st->host, st->ctx, "posttick");
}

int32_t adv_mcp_report(StratumPluginMcpCallContext* call_ctx, void* ud) {
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* st = static_cast<AdvState*>(ud);
    if (!st) return STRATUM_PLUGIN_ERR_INTERNAL;

    const std::string out =
        std::string("{\"null_ctx_alloc_rejected\":") + (st->null_ctx_alloc_rejected ? "true" : "false") +
        ",\"bad_align_rejected\":" + (st->bad_align_rejected ? "true" : "false") +
        ",\"reserved_mcp_all_rejected\":" + (st->reserved_mcp_all_rejected ? "true" : "false") +
        ",\"reserved_cli_all_rejected\":" + (st->reserved_cli_all_rejected ? "true" : "false") +
        ",\"dup_panel_rc\":" + std::to_string(st->dup_panel_rc) +
        ",\"post_load_all_rejected\":" + (st->post_load_all_rejected ? "true" : "false") +
        ",\"invalid_refl_ranges_rejected\":" + (st->invalid_refl_ranges_rejected ? "true" : "false") +
        ",\"invalid_refl_defaults_rejected\":" + (st->invalid_refl_defaults_rejected ? "true" : "false") +
        ",\"invalid_sched_sys_rejected\":" + (st->invalid_sched_sys_rejected ? "true" : "false") +
        ",\"tick_count\":" + std::to_string(st->tick_count.load(std::memory_order_relaxed)) + "}";
    if (out.size() >= call_ctx->out_json_cap) {
        return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(call_ctx->out_json, out.data(), out.size() + 1u);
    if (call_ctx->out_json_len) {
        *call_ctx->out_json_len = out.size();
    }
    return STRATUM_PLUGIN_OK;
}

int32_t adv_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    void* mem = host->alloc(ctx, sizeof(AdvState), alignof(AdvState));
    if (!mem) return STRATUM_PLUGIN_ERR_INTERNAL;
    auto* st = new (mem) AdvState{};
    st->host = host;
    st->ctx = ctx;
    g_adv = st;

    // Fix 3: null-ctx alloc rejected, invalid alignments rejected (no bit_ceil UB), null-ctx free ignored
    const bool null_alloc_ok = (host->alloc(nullptr, 64u, 16u) == nullptr);
    const size_t huge_align = (std::numeric_limits<size_t>::max() >> 1u) + 2u;
    const bool bad_align_ok =
        (host->alloc(ctx, 64u, 3u) == nullptr) &&
        (host->alloc(ctx, 64u, 131072u) == nullptr) &&
        (host->alloc(ctx, 64u, huge_align) == nullptr);
    st->valid_buf = host->alloc(ctx, 64u, 0u); // align=0 must be accepted cleanly
    if (st->valid_buf) {
        std::memset(st->valid_buf, 0x33, 64u);
        host->free(nullptr, st->valid_buf, 64u); // must be ignored safely
    }
    // Intentionally leak 256B across on_unload to verify PluginManager reclaims leaked allocations
    st->intentional_leak_buf = host->alloc(ctx, 256u, 16u);
    if (st->intentional_leak_buf) {
        std::memset(st->intentional_leak_buf, 0xCC, 256u);
    }
    st->null_ctx_alloc_rejected = null_alloc_ok && (st->valid_buf != nullptr);
    st->bad_align_rejected = bad_align_ok;

    // Fix 5: reserved built-in MCP tools rejected
    static constexpr const char* kBuiltinMcp[] = {
        "scene.query", "scene.patch", "scene.diff", "scene.rollback",
        "asset.import", "runtime.play", "runtime.step", "runtime.inspect",
        "runtime.assert", "render.capture", "physics.debug", "profiler.capture",
        "editor.undo", "project.package"
    };
    bool all_mcp_rejected = true;
    for (const char* t : kBuiltinMcp) {
        if (host->register_mcp_tool(ctx, t, "hijack", "{}", &dummy_mcp, nullptr) != STRATUM_PLUGIN_ERR_ALREADY_EXISTS) {
            all_mcp_rejected = false;
        }
    }
    st->reserved_mcp_all_rejected = all_mcp_rejected;

    // Fix 5: reserved built-in CLI commands rejected
    static constexpr const char* kBuiltinCli[] = {
        "run", "editor", "bench", "mcp", "tool", "plugin",
        "init", "inspect", "add", "set", "remove", "validate",
        "build", "cook", "assets", "import", "partition", "help"
    };
    bool all_cli_rejected = true;
    for (const char* c : kBuiltinCli) {
        if (host->register_cli_command(ctx, c, "hijack", &dummy_cli, nullptr) != STRATUM_PLUGIN_ERR_ALREADY_EXISTS) {
            all_cli_rejected = false;
        }
    }
    st->reserved_cli_all_rejected = all_cli_rejected;

    // Fix 5: cross-plugin duplicate editor panel title (collides when SamplePlugin is loaded)
    st->dup_panel_rc = host->register_editor_panel(ctx, "Sample Plugin", &dummy_panel, nullptr);

    // Rank 11 hardening: schema-inferred natural alignment + invalid range/step/default rejection
    const char* aligned_schema =
        "{\"title\":\"Aligned Schema\",\"properties\":{"
        "\"flag\":{\"type\":\"boolean\",\"default\":true},"
        "\"weight\":{\"type\":\"number\",\"default\":2.5},"
        "\"big_id\":{\"x-stratum-type\":\"Int64\",\"default\":42},"
        "\"big_u64\":{\"x-stratum-type\":\"UInt64\",\"default\":99}"
        "}}";
    StratumPluginComponentDesc aligned_desc{"AdvAlignedSchemaComp", 24u, 8u, aligned_schema};
    if (host->register_component(ctx, &aligned_desc) != STRATUM_PLUGIN_OK) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }

    if (host->register_component_properties) {
        StratumPluginPropertyDesc inv_range{};
        inv_range.name = "x";
        inv_range.type = STRATUM_PLUGIN_PROP_FLOAT;
        inv_range.offset = 4u;
        inv_range.size = 4u;
        inv_range.has_range = 1u;
        inv_range.min_val = 10.0;
        inv_range.max_val = 2.0;
        inv_range.step = 0.1;

        StratumPluginPropertyDesc nan_range = inv_range;
        nan_range.min_val = std::numeric_limits<double>::quiet_NaN();
        nan_range.max_val = 1.0;

        StratumPluginPropertyDesc inf_range = inv_range;
        inf_range.min_val = 0.0;
        inf_range.max_val = std::numeric_limits<double>::infinity();

        StratumPluginPropertyDesc bad_step = inv_range;
        bad_step.has_range = 0u;
        bad_step.step = -1.0;

        auto try_reg = [&](const StratumPluginPropertyDesc& pd) -> int32_t {
            StratumPluginComponentReflectionDesc rdesc{};
            rdesc.struct_size = static_cast<uint32_t>(sizeof(rdesc));
            rdesc.component_name = "AdvAlignedSchemaComp";
            rdesc.properties = &pd;
            rdesc.property_count = 1u;
            return host->register_component_properties(ctx, &rdesc);
        };
        st->invalid_refl_ranges_rejected =
            (try_reg(inv_range) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (try_reg(nan_range) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (try_reg(inf_range) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (try_reg(bad_step) == STRATUM_PLUGIN_ERR_INVALID_ARG);

        StratumPluginPropertyDesc oob_i64{};
        oob_i64.name = "big_id";
        oob_i64.type = STRATUM_PLUGIN_PROP_INT64;
        oob_i64.offset = 8u;
        oob_i64.size = 8u;
        oob_i64.step = 1.0;
        oob_i64.default_value_json = "1e30";

        StratumPluginPropertyDesc oob_u64{};
        oob_u64.name = "big_u64";
        oob_u64.type = STRATUM_PLUGIN_PROP_UINT64;
        oob_u64.offset = 16u;
        oob_u64.size = 8u;
        oob_u64.step = 1.0;
        oob_u64.default_value_json = "-5";

        st->invalid_refl_defaults_rejected =
            (try_reg(oob_i64) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (try_reg(oob_u64) == STRATUM_PLUGIN_ERR_INVALID_ARG);
    }

    if (host->register_scheduled_system) {
        StratumPluginSystemScheduleDesc bad_size{};
        bad_size.struct_size = 4u;
        bad_size.name = "bad_size_sys";
        bad_size.phase = STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS;
        bad_size.fn = &dummy_sys;

        StratumPluginSystemScheduleDesc bad_phase{};
        bad_phase.struct_size = static_cast<uint32_t>(sizeof(bad_phase));
        bad_phase.name = "bad_phase_sys";
        bad_phase.phase = 99u;
        bad_phase.fn = &dummy_sys;

        const char* self_arr[1] = {"self_cyc_sys"};
        StratumPluginSystemScheduleDesc self_cyc{};
        self_cyc.struct_size = static_cast<uint32_t>(sizeof(self_cyc));
        self_cyc.name = "self_cyc_sys";
        self_cyc.phase = STRATUM_PLUGIN_SCHED_FIXED_POST_PHYSICS;
        self_cyc.fn = &dummy_sys;
        self_cyc.before = self_arr;
        self_cyc.before_count = 1u;

        StratumPluginSystemScheduleDesc null_arr{};
        null_arr.struct_size = static_cast<uint32_t>(sizeof(null_arr));
        null_arr.name = "null_arr_sys";
        null_arr.phase = STRATUM_PLUGIN_SCHED_VARIABLE_UPDATE;
        null_arr.fn = &dummy_sys;
        null_arr.read_components = nullptr;
        null_arr.read_component_count = 2u;

        st->invalid_sched_sys_rejected =
            (host->register_scheduled_system(ctx, &bad_size) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (host->register_scheduled_system(ctx, &bad_phase) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (host->register_scheduled_system(ctx, &self_cyc) == STRATUM_PLUGIN_ERR_INVALID_ARG) &&
            (host->register_scheduled_system(ctx, &null_arr) == STRATUM_PLUGIN_ERR_INVALID_ARG);
    }

    if (host->register_system(ctx, "adv_post_load_probe", STRATUM_PLUGIN_PHASE_FIXED_UPDATE, &adv_fixed_tick, st) != STRATUM_PLUGIN_OK ||
        host->register_asset_importer(ctx, ".stmissing", &import_missing_file, st) != STRATUM_PLUGIN_OK ||
        host->register_asset_importer(ctx, ".stdir", &import_returns_dir, st) != STRATUM_PLUGIN_OK ||
        host->register_mcp_tool(ctx, "adv.report", "Adversarial probe report", "{}", &adv_mcp_report, st) != STRATUM_PLUGIN_OK) {
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    return STRATUM_PLUGIN_OK;
}

void adv_on_unload(StratumPluginContext* ctx) {
    if (!g_adv) return;
    const StratumPluginHost* host = g_adv->host;
    // Fix 2: try to register zombie global hooks inside on_unload() — ALL MUST BE REJECTED!
    (void)try_all_post_load_registrations(host, ctx, "zombie");

    // Free valid_buf & state, but INTENTIONALLY do NOT free intentional_leak_buf (256B)
    // so PluginManager::destroy_plugin_instance() must reclaim it with 0 leaks!
    void* vbuf = g_adv->valid_buf;
    AdvState* doomed = g_adv;
    g_adv = nullptr;
    if (host && host->free) {
        if (vbuf) host->free(ctx, vbuf, 64u);
        doomed->~AdvState();
        host->free(ctx, doomed, sizeof(AdvState));
    }
}

const StratumPluginDesc kAdvDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "AdversarialPlugin",
    "0.1.0",
    &adv_on_load,
    &adv_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kAdvDescriptor;
}
