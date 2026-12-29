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

constexpr size_t kScratchBytes = 192u;

struct SolarisMechChassisData {
    float hull_integrity = 100.0f;
    float shield_energy = 100.0f;
    float weapon_heat = 0.0f;
    uint32_t chassis_mode = 0u; // 0=Standard, 1=Overdrive, 2=Bastion
    uint8_t overheated = 0u;
    char callsign[32] = "VANGUARD-07";
};

struct SolarisTurretCoreData {
    float yaw_rad = 0.0f;
    float fire_cooldown = 0.0f;
    int32_t ammo_remaining = 48;
    int32_t turret_tier = 1;
    uint8_t target_locked = 0u;
};

struct SolarisGrappleTetherData {
    float tether_length = 3.2f;
    float tension_newtons = 0.0f;
    int32_t sling_charges = 3;
    uint8_t anchored = 1u;
};

struct SolarisPluginState {
    const StratumPluginHost* host = nullptr;
    void* scratch = nullptr;
    std::atomic<uint64_t> fixed_ticks{0ULL};
    std::atomic<uint64_t> combat_ticks{0ULL};
    std::atomic<uint64_t> score_points{0ULL};
    std::atomic<uint64_t> bt_calls{0ULL};
    std::atomic<uint64_t> material_codegen_calls{0ULL};
    std::atomic<uint64_t> import_calls{0ULL};
    std::atomic<uint64_t> panel_draws{0ULL};
    std::atomic<uint64_t> cli_calls{0ULL};
};

SolarisPluginState* g_state = nullptr;

void write_cstr(char* dst, size_t cap, const std::string& s) {
    if (!dst || cap == 0u) return;
    const size_t n = (s.size() < cap - 1u) ? s.size() : (cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, s.data(), n);
    }
    dst[n] = '\0';
}

// 1a. Scheduled parallel FixedPrePhysics system: reactor telemetry ticker
void solaris_reactor_telemetry_system(const StratumPluginSystemContext* /*sys_ctx*/, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (!st) return;
    const uint64_t ticks = st->fixed_ticks.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    if ((ticks % 12ULL) == 0ULL) {
        st->score_points.fetch_add(30ULL, std::memory_order_relaxed);
    }
}

// 1b. Scheduled parallel FixedPostPhysics system: bastion combat scorer
void solaris_combat_scorer_system(const StratumPluginSystemContext* /*sys_ctx*/, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (!st) return;
    st->combat_ticks.fetch_add(1ULL, std::memory_order_relaxed);
}

// 2. Custom Behavior Tree Leaf ("SolarisFlankDirective") executed by Raider Drones
uint8_t solaris_bt_flank_directive(const StratumPluginBtContext* bt_ctx, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (st) {
        st->bt_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!bt_ctx) {
        return STRATUM_PLUGIN_BT_FAILURE;
    }
    int32_t cycles = 0;
    if (bt_ctx->bb_get_int &&
        bt_ctx->bb_get_int(bt_ctx->host_bt_ctx, "solaris_flank_cycles", &cycles) != STRATUM_PLUGIN_OK) {
        cycles = 0;
    }
    ++cycles;
    if (bt_ctx->bb_set_int) {
        (void)bt_ctx->bb_set_int(bt_ctx->host_bt_ctx, "solaris_flank_cycles", cycles);
    }
    if (bt_ctx->bb_set_bool) {
        (void)bt_ctx->bb_set_bool(bt_ctx->host_bt_ctx, "solaris_flank_active", 1);
    }
    if (bt_ctx->get_arg && bt_ctx->bb_set_string) {
        const char* lane = bt_ctx->get_arg(bt_ctx->host_bt_ctx, "lane");
        if (lane && lane[0] != '\0') {
            (void)bt_ctx->bb_set_string(bt_ctx->host_bt_ctx, "solaris_lane", lane);
        }
    }
    if (bt_ctx->mem_i0) {
        *bt_ctx->mem_i0 = cycles;
    }
    return STRATUM_PLUGIN_BT_SUCCESS;
}

// 3. Custom Material Graph Node ("SolarisShieldPulse") used by materials/solaris_shield.stmat
int32_t solaris_material_shield_pulse(StratumPluginMaterialCodegenContext* mat_ctx, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (st) {
        st->material_codegen_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!mat_ctx || !mat_ctx->out_glsl_expr || mat_ctx->out_glsl_expr_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const char* a_glsl = (mat_ctx->input_a_glsl && mat_ctx->input_a_glsl[0] != '\0')
        ? mat_ctx->input_a_glsl
        : "vec3(1.00, 0.54, 0.08)";
    const char* b_glsl = (mat_ctx->input_b_glsl && mat_ctx->input_b_glsl[0] != '\0')
        ? mat_ctx->input_b_glsl
        : "vec3(0.14, 0.92, 1.00)";
    const char* t_glsl = (mat_ctx->input_t_glsl && mat_ctx->input_t_glsl[0] != '\0')
        ? mat_ctx->input_t_glsl
        : "0.0";
    const float freq = (std::isfinite(mat_ctx->param_a) && mat_ctx->param_a > 0.01f)
        ? mat_ctx->param_a
        : 4.0f;
    char freq_buf[64]{};
    std::snprintf(freq_buf, sizeof(freq_buf), "%.4f", static_cast<double>(freq));

    const std::string var = "n_" + std::to_string(mat_ctx->node_id) + "_solaris_wave";
    const std::string stmt =
        "float " + var + " = clamp(0.35 + 0.65 * (0.5 + 0.5 * sin(u_time * " + freq_buf +
        " + (" + t_glsl + ") * 9.42477)), 0.0, 1.0);";
    if (mat_ctx->out_glsl_stmt && mat_ctx->out_glsl_stmt_cap > 0u) {
        write_cstr(mat_ctx->out_glsl_stmt, mat_ctx->out_glsl_stmt_cap, stmt);
    }

    const std::string expr = "mix(" + std::string(a_glsl) + ", " + std::string(b_glsl) + ", " + var + ")";
    write_cstr(mat_ctx->out_glsl_expr, mat_ctx->out_glsl_expr_cap, expr);

    if (mat_ctx->out_pin_type) {
        *mat_ctx->out_pin_type = STRATUM_PLUGIN_MAT_PIN_VEC3;
    }
    const float w = 0.5f + 0.5f * std::sin(mat_ctx->cpu_t * 9.42477f);
    for (int c = 0; c < 3; ++c) {
        mat_ctx->out_cpu_rgb[c] = mat_ctx->cpu_a[c] + (mat_ctx->cpu_b[c] - mat_ctx->cpu_a[c]) * w;
    }
    if (mat_ctx->out_cpu_scalar) {
        *mat_ctx->out_cpu_scalar = w;
    }
    return STRATUM_PLUGIN_OK;
}

// 4. Custom Asset Importer (".stwave")
int32_t solaris_import_wave(StratumPluginImportContext* ictx, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (st) {
        st->import_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ictx || !ictx->source_path || !ictx->out_dir || !ictx->asset_name) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    try {
        std::ifstream ifs(ictx->source_path, std::ios::binary);
        if (!ifs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed opening .stwave source");
            return STRATUM_PLUGIN_ERR_NOT_FOUND;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::filesystem::path out_dir(ictx->out_dir);
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed creating cooked wave dir");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        const std::filesystem::path cooked = out_dir / (std::string(ictx->asset_name) + ".stwave.cooked");
        std::ofstream ofs(cooked, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed writing cooked .stwave");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        ofs << "SOLARIS_WAVE_COOKED_V1\n" << ss.str();
        ofs.flush();
        if (!ofs.good()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "I/O error writing cooked .stwave");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        write_cstr(ictx->out_cooked_path, ictx->out_cooked_path_cap, cooked.string());
        return STRATUM_PLUGIN_OK;
    } catch (...) {
        write_cstr(ictx->out_error, ictx->out_error_cap, "Exception in .stwave importer");
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
}

// 5. Custom CLI Subcommand ("solaris-status")
int32_t solaris_cli_status(const StratumPluginCliContext* cli_ctx, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (st) {
        st->cli_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    const char* sector = (cli_ctx && cli_ctx->argc > 1 && cli_ctx->argv && cli_ctx->argv[1])
        ? cli_ctx->argv[1]
        : "orbital_bastion";
    const std::string msg =
        "SolarisVanguardPlugin OK [" + std::string(sector) + "] fixed=" +
        std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL) +
        " combat=" + std::to_string(st ? st->combat_ticks.load(std::memory_order_relaxed) : 0ULL) +
        " score=" + std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL) + "\n";
    if (cli_ctx && cli_ctx->write_stdout && !msg.empty()) {
        cli_ctx->write_stdout(msg.data(), msg.size(), cli_ctx->stream_ctx);
    }
    return STRATUM_PLUGIN_OK;
}

// 6. Custom MCP Tool ("solaris.telemetry")
int32_t solaris_mcp_telemetry(StratumPluginMcpCallContext* call_ctx, void* user_data) {
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const auto* st = static_cast<const SolarisPluginState*>(user_data);
    std::string out;
    out.reserve(320u);
    out += "{\"plugin\":\"SolarisVanguardPlugin\",\"version\":\"1.0.0\",";
    out += "\"game\":\"Solaris Vanguard: Orbital Bastion\",";
    out += "\"fixed_ticks\":" + std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"combat_ticks\":" + std::to_string(st ? st->combat_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"score_points\":" + std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL);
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

// 7. Custom Editor Panel ("Solaris Bastion Tactical")
void solaris_editor_panel(const StratumPluginUiDrawApi* ui, void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (st) {
        st->panel_draws.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ui || ui->api_version != STRATUM_PLUGIN_API_VERSION) {
        return;
    }
    if (ui->add_rect_filled) {
        ui->add_rect_filled(ui->canvas_ctx, ui->x, ui->y, ui->w, 24.0f, 0xFF332614u);
    }
    if (ui->add_text) {
        const std::string lbl =
            "Orbital Bastion | Score:" +
            std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL) +
            " FlankBT:" + std::to_string(st ? st->bt_calls.load(std::memory_order_relaxed) : 0ULL);
        ui->add_text(ui->canvas_ctx, ui->x + 6.0f, ui->y + 5.0f, lbl.c_str(), 0xFFFFE5A6u, 1.0f);
    }
}

// 8. Deterministic State Hooks (reset / hash / serialize / deserialize)
void solaris_reset_state(void* user_data) {
    auto* st = static_cast<SolarisPluginState*>(user_data);
    if (!st) return;
    st->fixed_ticks.store(0ULL, std::memory_order_relaxed);
    st->combat_ticks.store(0ULL, std::memory_order_relaxed);
    st->score_points.store(0ULL, std::memory_order_relaxed);
    st->bt_calls.store(0ULL, std::memory_order_relaxed);
}

uint64_t solaris_compute_state_hash(void* user_data) {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFULL);
            h *= kFnvPrime;
        }
    };
    const auto* st = static_cast<const SolarisPluginState*>(user_data);
    if (!st) return h;
    mix_u64(st->fixed_ticks.load(std::memory_order_relaxed));
    mix_u64(st->combat_ticks.load(std::memory_order_relaxed));
    mix_u64(st->score_points.load(std::memory_order_relaxed));
    mix_u64(st->bt_calls.load(std::memory_order_relaxed));
    return h;
}

int32_t solaris_serialize_state(uint8_t* out_buf, size_t out_cap, size_t* out_size, void* user_data) {
    constexpr size_t kBlobSize = 40u;
    if (out_size) {
        *out_size = kBlobSize;
    }
    const auto* st = static_cast<const SolarisPluginState*>(user_data);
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
    write_u32_le(out_buf + 0u, 0x314C4F53u); // "SOL1"
    write_u32_le(out_buf + 4u, 1u);
    write_u64_le(out_buf + 8u, st->fixed_ticks.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 16u, st->combat_ticks.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 24u, st->score_points.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 32u, st->bt_calls.load(std::memory_order_relaxed));
    return STRATUM_PLUGIN_OK;
}

int32_t solaris_deserialize_state(const uint8_t* data, size_t size, void* user_data) {
    constexpr size_t kBlobSize = 40u;
    auto* st = static_cast<SolarisPluginState*>(user_data);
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
    if (read_u32_le(data + 0u) != 0x314C4F53u || read_u32_le(data + 4u) != 1u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    st->fixed_ticks.store(read_u64_le(data + 8u), std::memory_order_relaxed);
    st->combat_ticks.store(read_u64_le(data + 16u), std::memory_order_relaxed);
    st->score_points.store(read_u64_le(data + 24u), std::memory_order_relaxed);
    st->bt_calls.store(read_u64_le(data + 32u), std::memory_order_relaxed);
    return STRATUM_PLUGIN_OK;
}

void cleanup_state(StratumPluginContext* ctx) {
    if (!g_state) return;
    const StratumPluginHost* host = g_state->host;
    void* scratch = g_state->scratch;
    SolarisPluginState* doomed = g_state;
    g_state = nullptr;
    if (host && host->free) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        doomed->~SolarisPluginState();
        host->free(ctx, doomed, sizeof(SolarisPluginState));
    }
}

int32_t solaris_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    void* mem = host->alloc(ctx, sizeof(SolarisPluginState), alignof(SolarisPluginState));
    void* scratch = host->alloc(ctx, kScratchBytes, 16u);
    if (!mem || !scratch) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        if (mem) host->free(ctx, mem, sizeof(SolarisPluginState));
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    auto* st = new (mem) SolarisPluginState{};
    st->host = host;
    st->scratch = scratch;
    std::memset(scratch, 0x5A, kScratchBytes);
    g_state = st;

    // Register 3 custom gameplay ECS components
    StratumPluginComponentDesc mech_comp{};
    mech_comp.name = "SolarisMechChassis";
    mech_comp.data_size = static_cast<uint32_t>(sizeof(SolarisMechChassisData));
    mech_comp.data_align = static_cast<uint32_t>(alignof(SolarisMechChassisData));
    mech_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Solaris Mech Chassis\",\"x-category\":\"Solaris Gameplay\","
        "\"properties\":{"
        "\"hull_integrity\":{\"type\":\"number\",\"minimum\":0,\"maximum\":200,\"default\":100},"
        "\"shield_energy\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":100},"
        "\"weapon_heat\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":0},"
        "\"chassis_mode\":{\"type\":\"string\",\"enum\":[\"Standard\",\"Overdrive\",\"Bastion\"],\"default\":\"Standard\"},"
        "\"overheated\":{\"type\":\"boolean\",\"default\":false},"
        "\"callsign\":{\"type\":\"string\",\"readOnly\":true,\"default\":\"VANGUARD-07\"}"
        "}}";

    StratumPluginComponentDesc turret_comp{};
    turret_comp.name = "SolarisTurretCore";
    turret_comp.data_size = static_cast<uint32_t>(sizeof(SolarisTurretCoreData));
    turret_comp.data_align = static_cast<uint32_t>(alignof(SolarisTurretCoreData));
    turret_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Solaris Turret Core\",\"x-category\":\"Solaris Gameplay\","
        "\"properties\":{"
        "\"yaw_rad\":{\"type\":\"number\",\"minimum\":-3.15,\"maximum\":3.15,\"default\":0},"
        "\"fire_cooldown\":{\"type\":\"number\",\"minimum\":0,\"maximum\":10,\"default\":0},"
        "\"ammo_remaining\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":250,\"default\":48},"
        "\"turret_tier\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":3,\"default\":1},"
        "\"target_locked\":{\"type\":\"boolean\",\"default\":false}"
        "}}";

    StratumPluginComponentDesc tether_comp{};
    tether_comp.name = "SolarisGrappleTether";
    tether_comp.data_size = static_cast<uint32_t>(sizeof(SolarisGrappleTetherData));
    tether_comp.data_align = static_cast<uint32_t>(alignof(SolarisGrappleTetherData));
    tether_comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Solaris Grapple Tether\",\"x-category\":\"Solaris Gameplay\","
        "\"properties\":{"
        "\"tether_length\":{\"type\":\"number\",\"minimum\":0.5,\"maximum\":16,\"default\":3.2},"
        "\"tension_newtons\":{\"type\":\"number\",\"minimum\":0,\"maximum\":5000,\"default\":0},"
        "\"sling_charges\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":10,\"default\":3},"
        "\"anchored\":{\"type\":\"boolean\",\"default\":true}"
        "}}";

    if (host->register_component(ctx, &mech_comp) != STRATUM_PLUGIN_OK ||
        host->register_component(ctx, &turret_comp) != STRATUM_PLUGIN_OK ||
        host->register_component(ctx, &tether_comp) != STRATUM_PLUGIN_OK ||
        host->register_bt_node(ctx, "SolarisFlankDirective", &solaris_bt_flank_directive, g_state) != STRATUM_PLUGIN_OK ||
        host->register_material_node(ctx, "SolarisShieldPulse", &solaris_material_shield_pulse, g_state) != STRATUM_PLUGIN_OK ||
        host->register_asset_importer(ctx, ".stwave", &solaris_import_wave, g_state) != STRATUM_PLUGIN_OK ||
        host->register_cli_command(ctx, "solaris-status", "Print Solaris Vanguard Bastion telemetry",
                                   &solaris_cli_status, g_state) != STRATUM_PLUGIN_OK ||
        host->register_mcp_tool(ctx, "solaris.telemetry",
                                "Query Solaris Vanguard: Orbital Bastion plugin telemetry",
                                "{\"type\":\"object\",\"properties\":{}}",
                                &solaris_mcp_telemetry, g_state) != STRATUM_PLUGIN_OK ||
        host->register_editor_panel(ctx, "Solaris Bastion Tactical", &solaris_editor_panel, g_state) != STRATUM_PLUGIN_OK) {
        cleanup_state(ctx);
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }

    // Register parallel dependency-scheduled systems
    const size_t sched_fn_end =
        offsetof(StratumPluginHost, register_scheduled_system) + sizeof(host->register_scheduled_system);
    if (host->struct_size >= sched_fn_end && host->register_scheduled_system) {
        const char* reactor_res[1] = {"SolarisPluginReactor"};
        StratumPluginSystemScheduleDesc pre_sys{};
        pre_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        pre_sys.name = "solaris_reactor_telemetry";
        pre_sys.phase = STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS;
        pre_sys.fn = &solaris_reactor_telemetry_system;
        pre_sys.user_data = g_state;
        pre_sys.write_resources = reactor_res;
        pre_sys.write_resource_count = 1u;
        pre_sys.main_thread_only = 0u;

        const char* combat_res[1] = {"SolarisPluginCombat"};
        StratumPluginSystemScheduleDesc post_sys{};
        post_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        post_sys.name = "solaris_combat_scorer";
        post_sys.phase = STRATUM_PLUGIN_SCHED_FIXED_POST_PHYSICS;
        post_sys.fn = &solaris_combat_scorer_system;
        post_sys.user_data = g_state;
        post_sys.write_resources = combat_res;
        post_sys.write_resource_count = 1u;
        post_sys.main_thread_only = 0u;

        if (host->register_scheduled_system(ctx, &pre_sys) != STRATUM_PLUGIN_OK ||
            host->register_scheduled_system(ctx, &post_sys) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    } else {
        if (host->register_system(ctx, "solaris_reactor_telemetry", STRATUM_PLUGIN_PHASE_FIXED_UPDATE,
                                  &solaris_reactor_telemetry_system, g_state) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    // Register full TypeRegistry declarative properties for all 3 custom components
    const size_t refl_fn_end =
        offsetof(StratumPluginHost, register_component_properties) + sizeof(host->register_component_properties);
    if (host->struct_size >= refl_fn_end && host->register_component_properties) {
        const uint32_t kRwFlags =
            STRATUM_PLUGIN_PROP_FLAG_SERIALIZABLE | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;
        const uint32_t kRepFlags = kRwFlags | STRATUM_PLUGIN_PROP_FLAG_REPLICATED;
        const uint32_t kRoFlags =
            STRATUM_PLUGIN_PROP_FLAG_READ_ONLY | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;

        const StratumPluginPropertyDesc mech_props[6] = {
            {"hull_integrity", "Hull Integrity", "Defense", "Vanguard chassis armor",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisMechChassisData, hull_integrity)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, 0.0, 200.0, 1.0, nullptr, "100.0", nullptr},
            {"shield_energy", "Shield Energy", "Defense", "Regenerative deflector shield",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisMechChassisData, shield_energy)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, 0.0, 100.0, 1.0, nullptr, "100.0", nullptr},
            {"weapon_heat", "Weapon Heat", "Thermal", "Railgun capacitor heat load",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisMechChassisData, weapon_heat)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.0, 100.0, 1.0, nullptr, "0.0", nullptr},
            {"chassis_mode", "Chassis Mode", "Tactical", "Active power distribution profile",
             STRATUM_PLUGIN_PROP_ENUM, static_cast<uint32_t>(offsetof(SolarisMechChassisData, chassis_mode)),
             static_cast<uint32_t>(sizeof(uint32_t)), kRepFlags, 0u, 0.0, 0.0, 1.0,
             "[{\"name\":\"Standard\",\"value\":0},{\"name\":\"Overdrive\",\"value\":1},{\"name\":\"Bastion\",\"value\":2}]",
             "\"Standard\"", nullptr},
            {"overheated", "Overheated", "Thermal", "Railgun thermal lock engaged",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(SolarisMechChassisData, overheated)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "false", nullptr},
            {"callsign", "Callsign", "Identity", "Orbital Vanguard unit identifier",
             STRATUM_PLUGIN_PROP_STRING, static_cast<uint32_t>(offsetof(SolarisMechChassisData, callsign)),
             static_cast<uint32_t>(sizeof(SolarisMechChassisData::callsign)), kRoFlags, 0u, 0.0, 0.0, 1.0,
             nullptr, "\"VANGUARD-07\"", nullptr}
        };
        StratumPluginComponentReflectionDesc mech_refl{};
        mech_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        mech_refl.component_name = "SolarisMechChassis";
        mech_refl.display_name = "Solaris Mech Chassis";
        mech_refl.category = "Solaris Gameplay";
        mech_refl.version = 1u;
        mech_refl.properties = mech_props;
        mech_refl.property_count = 6u;

        const StratumPluginPropertyDesc turret_props[5] = {
            {"yaw_rad", "Yaw (rad)", "Kinematics", "Hinge turret azimuth angle",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisTurretCoreData, yaw_rad)),
             static_cast<uint32_t>(sizeof(float)), kRepFlags, 1u, -3.15, 3.15, 0.05, nullptr, "0.0", nullptr},
            {"fire_cooldown", "Fire Cooldown", "Weapons", "Seconds until next salvo",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisTurretCoreData, fire_cooldown)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.0, 10.0, 0.1, nullptr, "0.0", nullptr},
            {"ammo_remaining", "Ammo", "Weapons", "Remaining tungsten slugs",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(SolarisTurretCoreData, ammo_remaining)),
             static_cast<uint32_t>(sizeof(int32_t)), kRepFlags, 1u, 0.0, 250.0, 1.0, nullptr, "48", nullptr},
            {"turret_tier", "Tier", "Upgrades", "Bastion turret upgrade tier",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(SolarisTurretCoreData, turret_tier)),
             static_cast<uint32_t>(sizeof(int32_t)), kRwFlags, 1u, 1.0, 3.0, 1.0, nullptr, "1", nullptr},
            {"target_locked", "Target Locked", "Sensors", "Whether Raider target is tracked",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(SolarisTurretCoreData, target_locked)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "false", nullptr}
        };
        StratumPluginComponentReflectionDesc turret_refl{};
        turret_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        turret_refl.component_name = "SolarisTurretCore";
        turret_refl.display_name = "Solaris Turret Core";
        turret_refl.category = "Solaris Gameplay";
        turret_refl.version = 1u;
        turret_refl.properties = turret_props;
        turret_refl.property_count = 5u;

        const StratumPluginPropertyDesc tether_props[4] = {
            {"tether_length", "Tether Length", "Physics", "DistanceJoint rest length (m)",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisGrappleTetherData, tether_length)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.5, 16.0, 0.1, nullptr, "3.2", nullptr},
            {"tension_newtons", "Tension (N)", "Physics", "Live magnetic cable tension",
             STRATUM_PLUGIN_PROP_FLOAT, static_cast<uint32_t>(offsetof(SolarisGrappleTetherData, tension_newtons)),
             static_cast<uint32_t>(sizeof(float)), kRwFlags, 1u, 0.0, 5000.0, 10.0, nullptr, "0.0", nullptr},
            {"sling_charges", "Sling Charges", "Tactical", "Remaining capacitor sling charges",
             STRATUM_PLUGIN_PROP_INT32, static_cast<uint32_t>(offsetof(SolarisGrappleTetherData, sling_charges)),
             static_cast<uint32_t>(sizeof(int32_t)), kRepFlags, 1u, 0.0, 10.0, 1.0, nullptr, "3", nullptr},
            {"anchored", "Anchored", "Physics", "DistanceJoint tether active",
             STRATUM_PLUGIN_PROP_BOOL, static_cast<uint32_t>(offsetof(SolarisGrappleTetherData, anchored)),
             static_cast<uint32_t>(sizeof(uint8_t)), kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "true", nullptr}
        };
        StratumPluginComponentReflectionDesc tether_refl{};
        tether_refl.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        tether_refl.component_name = "SolarisGrappleTether";
        tether_refl.display_name = "Solaris Grapple Tether";
        tether_refl.category = "Solaris Gameplay";
        tether_refl.version = 1u;
        tether_refl.properties = tether_props;
        tether_refl.property_count = 4u;

        if (host->register_component_properties(ctx, &mech_refl) != STRATUM_PLUGIN_OK ||
            host->register_component_properties(ctx, &turret_refl) != STRATUM_PLUGIN_OK ||
            host->register_component_properties(ctx, &tether_refl) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    // Register deterministic replay/save state hooks
    const size_t state_fn_end =
        offsetof(StratumPluginHost, register_state_hooks) + sizeof(host->register_state_hooks);
    if (host->struct_size >= state_fn_end && host->register_state_hooks) {
        StratumPluginStateHooksDesc sh{};
        sh.struct_size = static_cast<uint32_t>(sizeof(StratumPluginStateHooksDesc));
        sh.reset_state = &solaris_reset_state;
        sh.compute_state_hash = &solaris_compute_state_hash;
        sh.serialize_state = &solaris_serialize_state;
        sh.deserialize_state = &solaris_deserialize_state;
        sh.user_data = g_state;
        if (host->register_state_hooks(ctx, &sh) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    if (host->log) {
        host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "SolarisVanguardPlugin",
                  "Loaded SolarisVanguardPlugin v1.0.0 (3 reflected components + 2 parallel systems + BT/Mat/Wave/MCP)");
    }
    return STRATUM_PLUGIN_OK;
}

void solaris_on_unload(StratumPluginContext* ctx) {
    if (g_state && g_state->host && g_state->host->log) {
        g_state->host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "SolarisVanguardPlugin",
                           "Unloading SolarisVanguardPlugin v1.0.0");
    }
    cleanup_state(ctx);
}

const StratumPluginDesc kSolarisDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "SolarisVanguardPlugin",
    "1.0.0",
    &solaris_on_load,
    &solaris_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kSolarisDescriptor;
}
