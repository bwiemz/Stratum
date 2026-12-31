#include "stratum/plugin/plugin_abi.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <string_view>

namespace {

constexpr size_t kScratchBytes = 256u;

struct FrontiersHeroVanguardData {
    float vitality = 100.0f;
    float stamina = 100.0f;
    float resonance = 0.0f;
    uint32_t stance = 0u; // 0=Explore, 1=Combo, 2=ParryRiposte
    uint8_t shrine_attuned = 0u;
    char banner_code[32] = "FRONTIER-01";
};

struct FrontiersSettlementNpcData {
    int32_t town_id = 0; // 0=Riverwatch, 1=MesaOutpost
    int32_t role_id = 0; // 0=Guard, 1=Artisan, 2=Scout, 3=Raider
    float morale = 1.0f;
    uint8_t alert_active = 0u;
};

struct FrontiersShrineBeaconData {
    float charge_pct = 0.0f;
    float pulse_hz = 2.4f;
    int32_t biome_index = 3;
    uint8_t activated = 0u;
};

struct FrontiersPluginState {
    const StratumPluginHost* host = nullptr;
    void* scratch = nullptr;
    std::atomic<uint64_t> fixed_ticks{0ULL};
    std::atomic<uint64_t> combat_ticks{0ULL};
    std::atomic<uint64_t> valor_score{0ULL};
    std::atomic<uint64_t> bt_calls{0ULL};
    std::atomic<uint64_t> material_codegen_calls{0ULL};
    std::atomic<uint64_t> import_calls{0ULL};
    std::atomic<uint64_t> panel_draws{0ULL};
    std::atomic<uint64_t> cli_calls{0ULL};
};

FrontiersPluginState* g_state = nullptr;

void write_cstr(char* dst, size_t cap, const std::string& s) {
    if (!dst || cap == 0u) return;
    const size_t n = (s.size() < cap - 1u) ? s.size() : (cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, s.data(), n);
    }
    dst[n] = '\0';
}

// 1a. Scheduled parallel FixedPrePhysics system: world biome & vanguard telemetry
void frontiers_world_telemetry_system(const StratumPluginSystemContext* /*sys_ctx*/, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (!st) return;
    const uint64_t ticks = st->fixed_ticks.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    if ((ticks % 15ULL) == 0ULL) {
        st->valor_score.fetch_add(25ULL, std::memory_order_relaxed);
    }
}

// 1b. Scheduled parallel FixedPostPhysics system: combat & breach scorer
void frontiers_combat_scorer_system(const StratumPluginSystemContext* /*sys_ctx*/, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (!st) return;
    st->combat_ticks.fetch_add(1ULL, std::memory_order_relaxed);
}

// 2. Custom Behavior Tree Leaf ("FrontiersSquadFlank") executed by 64 town & raider AI agents
uint8_t frontiers_bt_squad_flank(const StratumPluginBtContext* bt_ctx, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (st) {
        st->bt_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!bt_ctx) {
        return STRATUM_PLUGIN_BT_FAILURE;
    }
    int32_t cycles = 0;
    if (bt_ctx->bb_get_int &&
        bt_ctx->bb_get_int(bt_ctx->host_bt_ctx, "frontiers_flank_cycles", &cycles) != STRATUM_PLUGIN_OK) {
        cycles = 0;
    }
    ++cycles;
    if (bt_ctx->bb_set_int) {
        (void)bt_ctx->bb_set_int(bt_ctx->host_bt_ctx, "frontiers_flank_cycles", cycles);
    }
    if (bt_ctx->bb_set_bool) {
        (void)bt_ctx->bb_set_bool(bt_ctx->host_bt_ctx, "frontiers_squad_active", 1);
    }
    if (bt_ctx->get_arg && bt_ctx->bb_set_string) {
        const char* zone = bt_ctx->get_arg(bt_ctx->host_bt_ctx, "zone");
        if (zone && zone[0] != '\0') {
            (void)bt_ctx->bb_set_string(bt_ctx->host_bt_ctx, "frontiers_zone", zone);
        }
    }
    if (bt_ctx->mem_i0) {
        *bt_ctx->mem_i0 = cycles;
    }
    return STRATUM_PLUGIN_BT_SUCCESS;
}

// 3. Custom Material Graph Node ("FrontiersAetherPulse") used by materials/aether_vanguard.stmat
int32_t frontiers_material_aether_pulse(StratumPluginMaterialCodegenContext* mat_ctx, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (st) {
        st->material_codegen_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!mat_ctx || !mat_ctx->out_glsl_expr || mat_ctx->out_glsl_expr_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const char* a_glsl = (mat_ctx->input_a_glsl && mat_ctx->input_a_glsl[0] != '\0')
        ? mat_ctx->input_a_glsl
        : "vec3(0.14, 0.72, 0.96)";
    const char* b_glsl = (mat_ctx->input_b_glsl && mat_ctx->input_b_glsl[0] != '\0')
        ? mat_ctx->input_b_glsl
        : "vec3(0.98, 0.68, 0.18)";
    const char* t_glsl = (mat_ctx->input_t_glsl && mat_ctx->input_t_glsl[0] != '\0')
        ? mat_ctx->input_t_glsl
        : "0.0";
    const float freq = (std::isfinite(mat_ctx->param_a) && mat_ctx->param_a > 0.01f)
        ? mat_ctx->param_a
        : 3.0f;
    char freq_buf[64]{};
    std::snprintf(freq_buf, sizeof(freq_buf), "%.4f", static_cast<double>(freq));

    const std::string var = "n_" + std::to_string(mat_ctx->node_id) + "_frontiers_pulse";
    const std::string stmt =
        "float " + var + " = clamp(0.28 + 0.72 * (0.5 + 0.5 * sin(u_time * " + freq_buf +
        " + (" + t_glsl + ") * 6.28318)), 0.0, 1.0);";
    if (mat_ctx->out_glsl_stmt && mat_ctx->out_glsl_stmt_cap > 0u) {
        write_cstr(mat_ctx->out_glsl_stmt, mat_ctx->out_glsl_stmt_cap, stmt);
    }

    const std::string expr = "mix(" + std::string(a_glsl) + ", " + std::string(b_glsl) + ", " + var + ")";
    write_cstr(mat_ctx->out_glsl_expr, mat_ctx->out_glsl_expr_cap, expr);

    if (mat_ctx->out_pin_type) {
        *mat_ctx->out_pin_type = STRATUM_PLUGIN_MAT_PIN_VEC3;
    }
    const float w = 0.5f + 0.5f * std::sin(mat_ctx->cpu_t * 6.28318f);
    for (int c = 0; c < 3; ++c) {
        mat_ctx->out_cpu_rgb[c] = mat_ctx->cpu_a[c] + (mat_ctx->cpu_b[c] - mat_ctx->cpu_a[c]) * w;
    }
    if (mat_ctx->out_cpu_scalar) {
        *mat_ctx->out_cpu_scalar = w;
    }
    return STRATUM_PLUGIN_OK;
}

// 4. Custom Asset Importer (".stbiome")
int32_t frontiers_import_biome(StratumPluginImportContext* ictx, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (st) {
        st->import_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ictx || !ictx->source_path || !ictx->out_dir || !ictx->asset_name) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    try {
        std::ifstream ifs(ictx->source_path, std::ios::binary);
        if (!ifs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed opening .stbiome source");
            return STRATUM_PLUGIN_ERR_NOT_FOUND;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::filesystem::path out_dir(ictx->out_dir);
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed creating cooked biome dir");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        const std::filesystem::path cooked = out_dir / (std::string(ictx->asset_name) + ".stbiome.cooked");
        std::ofstream ofs(cooked, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed writing cooked .stbiome");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        ofs << "AETHER_FRONTIERS_BIOME_COOKED_V1\n" << ss.str();
        ofs.flush();
        if (!ofs.good()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "I/O error writing cooked .stbiome");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        write_cstr(ictx->out_cooked_path, ictx->out_cooked_path_cap, cooked.string());
        return STRATUM_PLUGIN_OK;
    } catch (...) {
        write_cstr(ictx->out_error, ictx->out_error_cap, "Exception in .stbiome importer");
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
}

// 5. Custom CLI Subcommand ("frontiers-status")
int32_t frontiers_cli_status(const StratumPluginCliContext* cli_ctx, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (st) {
        st->cli_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    const char* region = (cli_ctx && cli_ctx->argc > 1 && cli_ctx->argv && cli_ctx->argv[1])
        ? cli_ctx->argv[1]
        : "shattered_horizons";
    const std::string msg =
        "AetherFrontiersPlugin OK [" + std::string(region) + "] fixed=" +
        std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL) +
        " combat=" + std::to_string(st ? st->combat_ticks.load(std::memory_order_relaxed) : 0ULL) +
        " valor=" + std::to_string(st ? st->valor_score.load(std::memory_order_relaxed) : 0ULL) + "\n";
    if (cli_ctx && cli_ctx->write_stdout && !msg.empty()) {
        cli_ctx->write_stdout(msg.data(), msg.size(), cli_ctx->stream_ctx);
    }
    return STRATUM_PLUGIN_OK;
}

// 6. Custom MCP Tool ("frontiers.telemetry")
int32_t frontiers_mcp_telemetry(StratumPluginMcpCallContext* call_ctx, void* user_data) {
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const auto* st = static_cast<const FrontiersPluginState*>(user_data);
    std::string out;
    out.reserve(360u);
    out += "{\"plugin\":\"AetherFrontiersPlugin\",\"version\":\"1.0.0\",";
    out += "\"game\":\"Aether Frontiers: Shattered Horizons\",";
    out += "\"fixed_ticks\":" + std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"combat_ticks\":" + std::to_string(st ? st->combat_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"valor_score\":" + std::to_string(st ? st->valor_score.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"bt_calls\":" + std::to_string(st ? st->bt_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"material_codegen_calls\":" +
           std::to_string(st ? st->material_codegen_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"import_calls\":" + std::to_string(st ? st->import_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"panel_draws\":" + std::to_string(st ? st->panel_draws.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"cli_calls\":" + std::to_string(st ? st->cli_calls.load(std::memory_order_relaxed) : 0ULL);
    out += "}";

    if (out.size() >= call_ctx->out_json_cap) {
        write_cstr(call_ctx->out_error, call_ctx->out_error_cap, "MCP response buffer too small");
        return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;
    }
    std::memcpy(call_ctx->out_json, out.data(), out.size() + 1u);
    if (call_ctx->out_json_len) {
        *call_ctx->out_json_len = out.size();
    }
    return STRATUM_PLUGIN_OK;
}

// 7. Custom Editor Panel ("Aether Frontiers World Map")
void frontiers_editor_panel(const StratumPluginUiDrawApi* ui, void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (st) {
        st->panel_draws.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ui || ui->api_version != STRATUM_PLUGIN_API_VERSION) {
        return;
    }
    if (ui->add_rect_filled) {
        ui->add_rect_filled(ui->canvas_ctx, ui->x, ui->y, ui->w, 24.0f, 0xFF1A2A3Au);
    }
    if (ui->add_text) {
        const std::string lbl =
            "Aether Frontiers 4x4km | Valor:" +
            std::to_string(st ? st->valor_score.load(std::memory_order_relaxed) : 0ULL) +
            " SquadBT:" + std::to_string(st ? st->bt_calls.load(std::memory_order_relaxed) : 0ULL);
        ui->add_text(ui->canvas_ctx, ui->x + 6.0f, ui->y + 5.0f, lbl.c_str(), 0xFFD6F4FFu, 1.0f);
    }
}

// 8. Deterministic State Hooks (reset / hash / serialize / deserialize)
void frontiers_reset_state(void* user_data) {
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (!st) return;
    st->fixed_ticks.store(0ULL, std::memory_order_relaxed);
    st->combat_ticks.store(0ULL, std::memory_order_relaxed);
    st->valor_score.store(0ULL, std::memory_order_relaxed);
    st->bt_calls.store(0ULL, std::memory_order_relaxed);
}

uint64_t frontiers_compute_state_hash(void* user_data) {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFULL);
            h *= kFnvPrime;
        }
    };
    const auto* st = static_cast<const FrontiersPluginState*>(user_data);
    if (!st) return h;
    mix_u64(st->fixed_ticks.load(std::memory_order_relaxed));
    mix_u64(st->combat_ticks.load(std::memory_order_relaxed));
    mix_u64(st->valor_score.load(std::memory_order_relaxed));
    mix_u64(st->bt_calls.load(std::memory_order_relaxed));
    return h;
}

int32_t frontiers_serialize_state(uint8_t* out_buf, size_t out_cap, size_t* out_size, void* user_data) {
    constexpr size_t kBlobSize = 40u;
    if (out_size) {
        *out_size = kBlobSize;
    }
    const auto* st = static_cast<const FrontiersPluginState*>(user_data);
    if (!st) return STRATUM_PLUGIN_ERR_INVALID_ARG;
    if (!out_buf || out_cap < kBlobSize) return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;

    auto write_u32_le = [](uint8_t* dst, uint32_t v) noexcept {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    auto write_u64_le = [](uint8_t* dst, uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
        }
    };
    write_u32_le(out_buf + 0u, 0x31524641u); // "AFR1"
    write_u32_le(out_buf + 4u, 1u);
    write_u64_le(out_buf + 8u, st->fixed_ticks.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 16u, st->combat_ticks.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 24u, st->valor_score.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 32u, st->bt_calls.load(std::memory_order_relaxed));
    return STRATUM_PLUGIN_OK;
}

int32_t frontiers_deserialize_state(const uint8_t* data, size_t size, void* user_data) {
    constexpr size_t kBlobSize = 40u;
    auto* st = static_cast<FrontiersPluginState*>(user_data);
    if (!st || !data || size != kBlobSize) return STRATUM_PLUGIN_ERR_INVALID_ARG;

    auto read_u32_le = [](const uint8_t* src) noexcept -> uint32_t {
        return static_cast<uint32_t>(src[0]) |
               (static_cast<uint32_t>(src[1]) << 8u) |
               (static_cast<uint32_t>(src[2]) << 16u) |
               (static_cast<uint32_t>(src[3]) << 24u);
    };
    auto read_u64_le = [](const uint8_t* src) noexcept -> uint64_t {
        uint64_t v = 0ULL;
        for (int i = 0; i < 8; ++i) {
            v |= (static_cast<uint64_t>(src[i]) << (i * 8));
        }
        return v;
    };
    if (read_u32_le(data + 0u) != 0x31524641u || read_u32_le(data + 4u) != 1u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    st->fixed_ticks.store(read_u64_le(data + 8u), std::memory_order_relaxed);
    st->combat_ticks.store(read_u64_le(data + 16u), std::memory_order_relaxed);
    st->valor_score.store(read_u64_le(data + 24u), std::memory_order_relaxed);
    st->bt_calls.store(read_u64_le(data + 32u), std::memory_order_relaxed);
    return STRATUM_PLUGIN_OK;
}

void cleanup_state(StratumPluginContext* ctx) {
    if (!g_state) return;
    const StratumPluginHost* host = g_state->host;
    void* scratch = g_state->scratch;
    FrontiersPluginState* doomed = g_state;
    g_state = nullptr;
    if (host && host->free) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        doomed->~FrontiersPluginState();
        host->free(ctx, doomed, sizeof(FrontiersPluginState));
    }
}

int32_t frontiers_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    void* mem = host->alloc(ctx, sizeof(FrontiersPluginState), alignof(FrontiersPluginState));
    void* scratch = host->alloc(ctx, kScratchBytes, 16u);
    if (!mem || !scratch) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        if (mem) host->free(ctx, mem, sizeof(FrontiersPluginState));
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    auto* st = new (mem) FrontiersPluginState{};
    st->host = host;
    st->scratch = scratch;
    std::memset(scratch, 0xAF, kScratchBytes);
    g_state = st;

    StratumPluginComponentDesc hero_comp{};
    hero_comp.name = "FrontiersHeroVanguard";
    hero_comp.data_size = static_cast<uint32_t>(sizeof(FrontiersHeroVanguardData));
    hero_comp.data_align = static_cast<uint32_t>(alignof(FrontiersHeroVanguardData));
    hero_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Frontiers Hero Vanguard\",\"x-category\":\"Aether Frontiers\","
        "\"properties\":{"
        "\"vitality\":{\"type\":\"number\",\"minimum\":0,\"maximum\":200,\"default\":100},"
        "\"stamina\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":100},"
        "\"resonance\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":0},"
        "\"stance\":{\"type\":\"string\",\"enum\":[\"Explore\",\"Combo\",\"ParryRiposte\"],\"default\":\"Explore\"},"
        "\"shrine_attuned\":{\"type\":\"boolean\",\"default\":false},"
        "\"banner_code\":{\"type\":\"string\",\"readOnly\":true,\"default\":\"FRONTIER-01\"}"
        "}}";

    StratumPluginComponentDesc npc_comp{};
    npc_comp.name = "FrontiersSettlementNpc";
    npc_comp.data_size = static_cast<uint32_t>(sizeof(FrontiersSettlementNpcData));
    npc_comp.data_align = static_cast<uint32_t>(alignof(FrontiersSettlementNpcData));
    npc_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Frontiers Settlement NPC\",\"x-category\":\"Aether Frontiers\","
        "\"properties\":{"
        "\"town_id\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":1,\"default\":0},"
        "\"role_id\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":3,\"default\":0},"
        "\"morale\":{\"type\":\"number\",\"minimum\":0,\"maximum\":1,\"default\":1},"
        "\"alert_active\":{\"type\":\"boolean\",\"default\":false}"
        "}}";

    StratumPluginComponentDesc shrine_comp{};
    shrine_comp.name = "FrontiersShrineBeacon";
    shrine_comp.data_size = static_cast<uint32_t>(sizeof(FrontiersShrineBeaconData));
    shrine_comp.data_align = static_cast<uint32_t>(alignof(FrontiersShrineBeaconData));
    shrine_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Frontiers Shrine Beacon\",\"x-category\":\"Aether Frontiers\","
        "\"properties\":{"
        "\"charge_pct\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":0},"
        "\"pulse_hz\":{\"type\":\"number\",\"minimum\":0.1,\"maximum\":12,\"default\":2.4},"
        "\"biome_index\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":4,\"default\":3},"
        "\"activated\":{\"type\":\"boolean\",\"default\":false}"
        "}}";

    if (host->register_component(ctx, &hero_comp) != STRATUM_PLUGIN_OK ||
        host->register_component(ctx, &npc_comp) != STRATUM_PLUGIN_OK ||
        host->register_component(ctx, &shrine_comp) != STRATUM_PLUGIN_OK ||
        host->register_bt_node(ctx, "FrontiersSquadFlank", &frontiers_bt_squad_flank, g_state) != STRATUM_PLUGIN_OK ||
        host->register_material_node(ctx, "FrontiersAetherPulse", &frontiers_material_aether_pulse, g_state) != STRATUM_PLUGIN_OK ||
        host->register_asset_importer(ctx, ".stbiome", &frontiers_import_biome, g_state) != STRATUM_PLUGIN_OK ||
        host->register_cli_command(ctx, "frontiers-status", "Print Aether Frontiers world telemetry",
                                   &frontiers_cli_status, g_state) != STRATUM_PLUGIN_OK ||
        host->register_mcp_tool(ctx, "frontiers.telemetry",
                                "Query Aether Frontiers: Shattered Horizons plugin telemetry",
                                "{\"type\":\"object\",\"properties\":{}}",
                                &frontiers_mcp_telemetry, g_state) != STRATUM_PLUGIN_OK ||
        host->register_editor_panel(ctx, "Aether Frontiers World Map", &frontiers_editor_panel, g_state) != STRATUM_PLUGIN_OK) {
        cleanup_state(ctx);
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }

    const size_t sched_fn_end =
        offsetof(StratumPluginHost, register_scheduled_system) + sizeof(host->register_scheduled_system);
    if (host->struct_size >= sched_fn_end && host->register_scheduled_system) {
        const char* world_res[1] = {"FrontiersPluginWorld"};
        StratumPluginSystemScheduleDesc pre_sys{};
        pre_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        pre_sys.name = "frontiers_world_telemetry";
        pre_sys.phase = STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS;
        pre_sys.fn = &frontiers_world_telemetry_system;
        pre_sys.user_data = g_state;
        pre_sys.write_resources = world_res;
        pre_sys.write_resource_count = 1u;
        pre_sys.main_thread_only = 0u;

        const char* combat_res[1] = {"FrontiersPluginCombat"};
        StratumPluginSystemScheduleDesc post_sys{};
        post_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        post_sys.name = "frontiers_combat_scorer";
        post_sys.phase = STRATUM_PLUGIN_SCHED_FIXED_POST_PHYSICS;
        post_sys.fn = &frontiers_combat_scorer_system;
        post_sys.user_data = g_state;
        post_sys.write_resources = combat_res;
        post_sys.write_resource_count = 1u;
        post_sys.main_thread_only = 0u;

        if (host->register_scheduled_system(ctx, &pre_sys) != STRATUM_PLUGIN_OK ||
            host->register_scheduled_system(ctx, &post_sys) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    const size_t refl_fn_end =
        offsetof(StratumPluginHost, register_component_properties) + sizeof(host->register_component_properties);
    if (host->struct_size >= refl_fn_end && host->register_component_properties) {
        const uint32_t kRwFlags =
            STRATUM_PLUGIN_PROP_FLAG_SERIALIZABLE | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;
        const uint32_t kRepFlags = kRwFlags | STRATUM_PLUGIN_PROP_FLAG_REPLICATED;
        const uint32_t kRoFlags =
            STRATUM_PLUGIN_PROP_FLAG_READ_ONLY | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;

        const StratumPluginPropertyDesc hero_props[6] = {
            {"vitality", "Vitality", "Combat", "Hero Vanguard vitality",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, vitality)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, 0.0, 200.0, 1.0, nullptr, "100.0", nullptr},
            {"stamina", "Stamina", "Combat", "Dodge & heavy attack stamina",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, stamina)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, 0.0, 100.0, 1.0, nullptr, "100.0", nullptr},
            {"resonance", "Resonance", "Aether", "Shrine resonance charge",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, resonance)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.0, 100.0, 1.0, nullptr, "0.0", nullptr},
            {"stance", "Combat Stance", "Combat", "Current action RPG stance",
             STRATUM_PLUGIN_PROP_ENUM, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, stance)),
             static_cast<uint32_t>(sizeof(uint32_t)), kRepFlags, 0u, 0.0, 0.0, 1.0,
             "[{\"name\":\"Explore\",\"value\":0},{\"name\":\"Combo\",\"value\":1},{\"name\":\"ParryRiposte\",\"value\":2}]",
             "\"Explore\"", nullptr},
            {"shrine_attuned", "Shrine Attuned", "World", "MesaOutpost shrine synchronized",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, shrine_attuned)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "false", nullptr},
            {"banner_code", "Banner Code", "Identity", "Vanguard expedition code",
             STRATUM_PLUGIN_PROP_STRING, static_cast<uint32_t>(offsetof(FrontiersHeroVanguardData, banner_code)),
             static_cast<uint32_t>(sizeof(FrontiersHeroVanguardData::banner_code)), kRoFlags, 0u, 0.0, 0.0, 1.0,
             nullptr, "\"FRONTIER-01\"", nullptr}
        };
        StratumPluginComponentReflectionDesc hero_refl{};
        hero_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        hero_refl.component_name = "FrontiersHeroVanguard";
        hero_refl.display_name = "Frontiers Hero Vanguard";
        hero_refl.category = "Aether Frontiers";
        hero_refl.version = 1u;
        hero_refl.properties = hero_props;
        hero_refl.property_count = 6u;

        const StratumPluginPropertyDesc npc_props[4] = {
            {"town_id", "Town ID", "Settlement", "0=Riverwatch, 1=MesaOutpost",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(FrontiersSettlementNpcData, town_id)),
             static_cast<uint32_t>(sizeof(int32_t)), kRepFlags, 1u, 0.0, 1.0, 1.0, nullptr, "0", nullptr},
            {"role_id", "Role ID", "Settlement", "0=Guard, 1=Artisan, 2=Scout, 3=Raider",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(FrontiersSettlementNpcData, role_id)),
             static_cast<uint32_t>(sizeof(int32_t)), kRepFlags, 1u, 0.0, 3.0, 1.0, nullptr, "0", nullptr},
            {"morale", "Morale", "AI", "Squad morale factor",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersSettlementNpcData, morale)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.0, 1.0, 0.05, nullptr, "1.0", nullptr},
            {"alert_active", "Alert", "AI", "Combat alert engaged",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(FrontiersSettlementNpcData, alert_active)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "false", nullptr}
        };
        StratumPluginComponentReflectionDesc npc_refl{};
        npc_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        npc_refl.component_name = "FrontiersSettlementNpc";
        npc_refl.display_name = "Frontiers Settlement NPC";
        npc_refl.category = "Aether Frontiers";
        npc_refl.version = 1u;
        npc_refl.properties = npc_props;
        npc_refl.property_count = 4u;

        const StratumPluginPropertyDesc shrine_props[4] = {
            {"charge_pct", "Charge %", "Shrine", "Activation progress percentage",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersShrineBeaconData, charge_pct)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, 0.0, 100.0, 1.0, nullptr, "0.0", nullptr},
            {"pulse_hz", "Pulse Hz", "Shrine", "Aether oscillation frequency",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(FrontiersShrineBeaconData, pulse_hz)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.1, 12.0, 0.1, nullptr, "2.4", nullptr},
            {"biome_index", "Biome Index", "World", "Target biome index [0..4]",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(FrontiersShrineBeaconData, biome_index)),
             static_cast<uint32_t>(sizeof(int32_t)), kRwFlags, 1u, 0.0, 4.0, 1.0, nullptr, "3", nullptr},
            {"activated", "Activated", "Shrine", "Shrine activated by Hero Vanguard",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(FrontiersShrineBeaconData, activated)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRepFlags, 0u, 0.0, 0.0, 1.0, nullptr, "false", nullptr}
        };
        StratumPluginComponentReflectionDesc shrine_refl{};
        shrine_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        shrine_refl.component_name = "FrontiersShrineBeacon";
        shrine_refl.display_name = "Frontiers Shrine Beacon";
        shrine_refl.category = "Aether Frontiers";
        shrine_refl.version = 1u;
        shrine_refl.properties = shrine_props;
        shrine_refl.property_count = 4u;

        if (host->register_component_properties(ctx, &hero_refl) != STRATUM_PLUGIN_OK ||
            host->register_component_properties(ctx, &npc_refl) != STRATUM_PLUGIN_OK ||
            host->register_component_properties(ctx, &shrine_refl) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    const size_t state_fn_end =
        offsetof(StratumPluginHost, register_state_hooks) + sizeof(host->register_state_hooks);
    if (host->struct_size >= state_fn_end && host->register_state_hooks) {
        StratumPluginStateHooksDesc sh{};
        sh.struct_size = static_cast<uint32_t>(sizeof(StratumPluginStateHooksDesc));
        sh.reset_state = &frontiers_reset_state;
        sh.compute_state_hash = &frontiers_compute_state_hash;
        sh.serialize_state = &frontiers_serialize_state;
        sh.deserialize_state = &frontiers_deserialize_state;
        sh.user_data = g_state;
        if (host->register_state_hooks(ctx, &sh) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    if (host->log) {
        host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "AetherFrontiersPlugin",
                  "Loaded AetherFrontiersPlugin v1.0.0 (3 reflected components + 2 parallel systems + BT/Mat/Biome/MCP)");
    }
    return STRATUM_PLUGIN_OK;
}

void frontiers_on_unload(StratumPluginContext* ctx) {
    if (g_state && g_state->host && g_state->host->log) {
        g_state->host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "AetherFrontiersPlugin",
                           "Unloading AetherFrontiersPlugin v1.0.0");
    }
    cleanup_state(ctx);
}

const StratumPluginDesc kFrontiersDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "AetherFrontiersPlugin",
    "1.0.0",
    &frontiers_on_load,
    &frontiers_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kFrontiersDescriptor;
}
