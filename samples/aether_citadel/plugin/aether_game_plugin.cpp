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

struct AetherRelicChargeData {
    float charge = 25.0f;
    float max_charge = 100.0f;
    int32_t relic_tier = 1;
    uint32_t resonance_mode = 1u; // 0=Dormant, 1=Charging, 2=Overcharged
    uint8_t active = 1u;
    char relic_id[32] = "aether_relic_v1";
};

struct AetherPluginState {
    const StratumPluginHost* host = nullptr;
    void* scratch = nullptr;
    std::atomic<uint64_t> fixed_ticks{0ULL};
    std::atomic<uint64_t> variable_ticks{0ULL};
    std::atomic<uint64_t> score_points{0ULL};
    std::atomic<uint64_t> bt_calls{0ULL};
    std::atomic<uint64_t> material_codegen_calls{0ULL};
    std::atomic<uint64_t> import_calls{0ULL};
    std::atomic<uint64_t> panel_draws{0ULL};
    std::atomic<uint64_t> cli_calls{0ULL};
};

AetherPluginState* g_state = nullptr;

void write_cstr(char* dst, size_t cap, const std::string& s) {
    if (!dst || cap == 0u) return;
    const size_t n = (s.size() < cap - 1u) ? s.size() : (cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, s.data(), n);
    }
    dst[n] = '\0';
}

std::string escape_json_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char hex[7]{};
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool parse_hex4(std::string_view sv, size_t pos, uint32_t& out) {
    if (pos + 4u > sv.size()) return false;
    uint32_t v = 0u;
    for (size_t i = 0u; i < 4u; ++i) {
        const char ch = sv[pos + i];
        uint32_t d = 0u;
        if (ch >= '0' && ch <= '9') d = static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = 10u + static_cast<uint32_t>(ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10u + static_cast<uint32_t>(ch - 'A');
        else return false;
        v = (v << 4u) | d;
    }
    out = v;
    return true;
}

bool parse_json_string_at(std::string_view json, size_t& pos, std::string& out) {
    if (pos >= json.size() || json[pos] != '"') return false;
    ++pos;
    std::string decoded;
    while (pos < json.size()) {
        const char ch = json[pos++];
        if (ch == '"') {
            out = std::move(decoded);
            return true;
        }
        if (ch == '\\') {
            if (pos >= json.size()) return false;
            const char esc = json[pos++];
            switch (esc) {
                case '"':  decoded.push_back('"'); break;
                case '\\': decoded.push_back('\\'); break;
                case '/':  decoded.push_back('/'); break;
                case 'b':  decoded.push_back('\b'); break;
                case 'f':  decoded.push_back('\f'); break;
                case 'n':  decoded.push_back('\n'); break;
                case 'r':  decoded.push_back('\r'); break;
                case 't':  decoded.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(json, pos, cp)) return false;
                    pos += 4u;
                    if (cp < 0x80u) {
                        decoded.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        decoded.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                        decoded.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        decoded.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                        decoded.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                        decoded.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    decoded.push_back(esc);
                    break;
            }
        } else {
            decoded.push_back(ch);
        }
    }
    return false;
}

bool extract_json_string_field(std::string_view json, std::string_view key, std::string& out) {
    auto skip_ws = [&](size_t& p) {
        while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) {
            ++p;
        }
    };
    size_t p = 0u;
    skip_ws(p);
    if (p >= json.size() || json[p] != '{') return false;
    ++p;
    int depth = 1;
    while (p < json.size() && depth > 0) {
        skip_ws(p);
        if (p >= json.size()) break;
        const char c = json[p];
        if (c == '}') { --depth; ++p; continue; }
        if (c == '{' || c == '[') { ++depth; ++p; continue; }
        if (c == ']') { --depth; ++p; continue; }
        if (c == '"') {
            std::string tok;
            if (!parse_json_string_at(json, p, tok)) return false;
            if (depth == 1) {
                size_t q = p;
                skip_ws(q);
                if (q < json.size() && json[q] == ':') {
                    ++q;
                    skip_ws(q);
                    if (tok == key) {
                        if (q < json.size() && json[q] == '"') {
                            return parse_json_string_at(json, q, out);
                        }
                        return false;
                    }
                    p = q;
                }
            }
            continue;
        }
        ++p;
    }
    return false;
}

// 1. FixedUpdate scoring & aether resonance ticker
void aether_fixed_scoring_system(const StratumPluginSystemContext* sys_ctx, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (!st) return;
    const uint64_t ticks = st->fixed_ticks.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    // Deterministic survival/resonance bonus every 10 fixed ticks
    if (ticks % 10ULL == 0ULL) {
        st->score_points.fetch_add(25ULL, std::memory_order_relaxed);
    }
    (void)sys_ctx;
}

// 2. VariableUpdate telemetry counter
void aether_variable_system(const StratumPluginSystemContext* sys_ctx, void* user_data) {
    (void)sys_ctx;
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->variable_ticks.fetch_add(1ULL, std::memory_order_relaxed);
    }
}

// 3. Custom Behavior Tree Leaf Node ("AetherGuardScan")
uint8_t aether_bt_guard_scan(const StratumPluginBtContext* bt_ctx, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->bt_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!bt_ctx) {
        return STRATUM_PLUGIN_BT_FAILURE;
    }
    int32_t scans = 0;
    if (bt_ctx->bb_get_int && bt_ctx->bb_get_int(bt_ctx->host_bt_ctx, "aether_scan_count", &scans) != STRATUM_PLUGIN_OK) {
        scans = 0;
    }
    ++scans;
    if (bt_ctx->bb_set_int) {
        (void)bt_ctx->bb_set_int(bt_ctx->host_bt_ctx, "aether_scan_count", scans);
    }
    if (bt_ctx->bb_set_bool) {
        (void)bt_ctx->bb_set_bool(bt_ctx->host_bt_ctx, "aether_scan_active", 1);
    }
    if (bt_ctx->get_arg && bt_ctx->bb_set_string) {
        const char* sector = bt_ctx->get_arg(bt_ctx->host_bt_ctx, "sector");
        if (sector && sector[0] != '\0') {
            (void)bt_ctx->bb_set_string(bt_ctx->host_bt_ctx, "aether_sector", sector);
        }
    }
    if (bt_ctx->mem_i0) {
        *bt_ctx->mem_i0 = scans;
    }
    return STRATUM_PLUGIN_BT_SUCCESS;
}

// 4. Custom Material Graph Node ("AetherRelicGlow") used by materials/aether_relic.stmat!
int32_t aether_material_relic_glow(StratumPluginMaterialCodegenContext* mat_ctx, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->material_codegen_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!mat_ctx || !mat_ctx->out_glsl_expr || mat_ctx->out_glsl_expr_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    const char* a_glsl = (mat_ctx->input_a_glsl && mat_ctx->input_a_glsl[0] != '\0')
        ? mat_ctx->input_a_glsl
        : "vec3(0.08, 0.32, 0.88)";
    const char* b_glsl = (mat_ctx->input_b_glsl && mat_ctx->input_b_glsl[0] != '\0')
        ? mat_ctx->input_b_glsl
        : "vec3(0.32, 0.98, 1.00)";
    const char* t_glsl = (mat_ctx->input_t_glsl && mat_ctx->input_t_glsl[0] != '\0')
        ? mat_ctx->input_t_glsl
        : "0.0";
    const float freq = (std::isfinite(mat_ctx->param_a) && mat_ctx->param_a > 0.01f) ? mat_ctx->param_a : 3.0f;
    char freq_buf[64]{};
    std::snprintf(freq_buf, sizeof(freq_buf), "%.4f", static_cast<double>(freq));

    const std::string stmt =
        "float n_" + std::to_string(mat_ctx->node_id) +
        "_aether_pulse = 0.5 + 0.5 * sin(u_time * " + freq_buf + " + (" + t_glsl + ") * 6.28318);";
    if (mat_ctx->out_glsl_stmt && mat_ctx->out_glsl_stmt_cap > 0u) {
        write_cstr(mat_ctx->out_glsl_stmt, mat_ctx->out_glsl_stmt_cap, stmt);
    }

    const std::string expr =
        "mix(" + std::string(a_glsl) + ", " + std::string(b_glsl) + ", n_" +
        std::to_string(mat_ctx->node_id) + "_aether_pulse)";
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

// 5. Custom Asset Importer (".stquest")
int32_t aether_import_quest(StratumPluginImportContext* ictx, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->import_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ictx || !ictx->source_path || !ictx->out_dir || !ictx->asset_name) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    try {
        std::ifstream ifs(ictx->source_path, std::ios::binary);
        if (!ifs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed opening .stquest source");
            return STRATUM_PLUGIN_ERR_NOT_FOUND;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::filesystem::path out_dir(ictx->out_dir);
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed creating cooked quest dir");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        const std::filesystem::path cooked = out_dir / (std::string(ictx->asset_name) + ".stquest.cooked");
        std::ofstream ofs(cooked, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed creating cooked .stquest file");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        ofs << "AETHER_QUEST_COOKED_V1\n" << ss.str();
        ofs.flush();
        if (!ofs.good()) {
            write_cstr(ictx->out_error, ictx->out_error_cap, "Failed writing cooked .stquest file");
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
        write_cstr(ictx->out_cooked_path, ictx->out_cooked_path_cap, cooked.string());
        return STRATUM_PLUGIN_OK;
    } catch (...) {
        write_cstr(ictx->out_error, ictx->out_error_cap, "Exception in .stquest importer");
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
}

// 6. Custom CLI Subcommand ("aether-status")
int32_t aether_cli_status(const StratumPluginCliContext* cli_ctx, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->cli_calls.fetch_add(1ULL, std::memory_order_relaxed);
    }
    const char* tag = (cli_ctx && cli_ctx->argc > 1 && cli_ctx->argv && cli_ctx->argv[1])
        ? cli_ctx->argv[1]
        : "relic_run";
    const std::string msg =
        "AetherGamePlugin OK [" + std::string(tag) + "] ticks=" +
        std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL) +
        " score=" + std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL) + "\n";
    if (cli_ctx && cli_ctx->write_stdout && !msg.empty()) {
        cli_ctx->write_stdout(msg.data(), msg.size(), cli_ctx->stream_ctx);
    }
    return STRATUM_PLUGIN_OK;
}

// 7. Custom MCP Tool ("aether.game_state")
int32_t aether_mcp_game_state(StratumPluginMcpCallContext* call_ctx, void* user_data) {
    if (!call_ctx || !call_ctx->out_json || call_ctx->out_json_cap == 0u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    auto* st = static_cast<AetherPluginState*>(user_data);
    std::string echo = "aether_ready";
    if (call_ctx->args_json) {
        std::string parsed;
        if (extract_json_string_field(call_ctx->args_json, "echo", parsed)) {
            echo = std::move(parsed);
        }
    }
    const std::string esc = escape_json_string(echo);
    std::string out;
    out.reserve(256u + esc.size());
    out += "{\"plugin\":\"AetherGamePlugin\",\"version\":\"1.0.0\",\"game\":\"Aether Citadel: Relic Run\",\"echo\":\"";
    out += esc;
    out += "\",\"fixed_ticks\":";
    out += std::to_string(st ? st->fixed_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"variable_ticks\":";
    out += std::to_string(st ? st->variable_ticks.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"score_points\":";
    out += std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"bt_calls\":";
    out += std::to_string(st ? st->bt_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"material_codegen_calls\":";
    out += std::to_string(st ? st->material_codegen_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"import_calls\":";
    out += std::to_string(st ? st->import_calls.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"panel_draws\":";
    out += std::to_string(st ? st->panel_draws.load(std::memory_order_relaxed) : 0ULL);
    out += ",\"cli_calls\":";
    out += std::to_string(st ? st->cli_calls.load(std::memory_order_relaxed) : 0ULL);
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

// 8. Custom Editor Panel ("Aether Citadel Quest")
void aether_editor_panel(const StratumPluginUiDrawApi* ui, void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (st) {
        st->panel_draws.fetch_add(1ULL, std::memory_order_relaxed);
    }
    if (!ui || ui->api_version != STRATUM_PLUGIN_API_VERSION) {
        return;
    }
    if (ui->add_rect_filled) {
        ui->add_rect_filled(ui->canvas_ctx, ui->x, ui->y, ui->w, 24.0f, 0xFF1F3B5Cu);
    }
    if (ui->add_text) {
        const std::string lbl =
            "Relic Run | S:" +
            std::to_string(st ? st->score_points.load(std::memory_order_relaxed) : 0ULL) +
            " BT:" + std::to_string(st ? st->bt_calls.load(std::memory_order_relaxed) : 0ULL);
        ui->add_text(ui->canvas_ctx, ui->x + 6.0f, ui->y + 5.0f, lbl.c_str(), 0xFFE6F8FFu, 1.0f);
    }
    if (ui->button) {
        if (ui->button(ui->canvas_ctx, "aether_quest_bonus_btn", "Add Bonus",
                       ui->x, ui->y + 30.0f, 96.0f, 24.0f) != 0 && st) {
            st->score_points.fetch_add(100ULL, std::memory_order_relaxed);
        }
    }
}

void aether_reset_state(void* user_data) {
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (!st) return;
    st->fixed_ticks.store(0ULL, std::memory_order_relaxed);
    st->variable_ticks.store(0ULL, std::memory_order_relaxed);
    st->score_points.store(0ULL, std::memory_order_relaxed);
    st->bt_calls.store(0ULL, std::memory_order_relaxed);
}

uint64_t aether_compute_state_hash(void* user_data) {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    uint64_t h = kFnvOffset;
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFULL);
            h *= kFnvPrime;
        }
    };
    const auto* st = static_cast<const AetherPluginState*>(user_data);
    if (!st) return h;
    // Hash deterministic fixed-step simulation counters only (excluding render/UI rate counters).
    mix_u64(st->fixed_ticks.load(std::memory_order_relaxed));
    mix_u64(st->score_points.load(std::memory_order_relaxed));
    mix_u64(st->bt_calls.load(std::memory_order_relaxed));
    return h;
}

int32_t aether_serialize_state(uint8_t* out_buf, size_t out_cap, size_t* out_size, void* user_data) {
    constexpr size_t kBlobSize = 32u;
    if (out_size) {
        *out_size = kBlobSize;
    }
    const auto* st = static_cast<const AetherPluginState*>(user_data);
    if (!st) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    if (!out_buf || out_cap < kBlobSize) {
        return STRATUM_PLUGIN_ERR_BUFFER_TOO_SMALL;
    }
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
    write_u32_le(out_buf + 0u, 0x31544541u); // "AET1"
    write_u32_le(out_buf + 4u, 1u);          // version 1
    write_u64_le(out_buf + 8u, st->fixed_ticks.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 16u, st->score_points.load(std::memory_order_relaxed));
    write_u64_le(out_buf + 24u, st->bt_calls.load(std::memory_order_relaxed));
    return STRATUM_PLUGIN_OK;
}

int32_t aether_deserialize_state(const uint8_t* data, size_t size, void* user_data) {
    constexpr size_t kBlobSize = 32u;
    auto* st = static_cast<AetherPluginState*>(user_data);
    if (!st || !data || size != kBlobSize) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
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
    if (read_u32_le(data + 0u) != 0x31544541u || read_u32_le(data + 4u) != 1u) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    st->fixed_ticks.store(read_u64_le(data + 8u), std::memory_order_relaxed);
    st->score_points.store(read_u64_le(data + 16u), std::memory_order_relaxed);
    st->bt_calls.store(read_u64_le(data + 24u), std::memory_order_relaxed);
    return STRATUM_PLUGIN_OK;
}

void cleanup_state(StratumPluginContext* ctx) {
    if (!g_state) return;
    const StratumPluginHost* host = g_state->host;
    void* scratch = g_state->scratch;
    AetherPluginState* doomed = g_state;
    g_state = nullptr;
    if (host && host->free) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        doomed->~AetherPluginState();
        host->free(ctx, doomed, sizeof(AetherPluginState));
    }
}

int32_t aether_on_load(const StratumPluginHost* host, StratumPluginContext* ctx) {
    if (!host || host->api_version != STRATUM_PLUGIN_API_VERSION) {
        return STRATUM_PLUGIN_ERR_INVALID_ARG;
    }
    void* mem = host->alloc(ctx, sizeof(AetherPluginState), alignof(AetherPluginState));
    void* scratch = host->alloc(ctx, kScratchBytes, 16u);
    if (!mem || !scratch) {
        if (scratch) host->free(ctx, scratch, kScratchBytes);
        if (mem) host->free(ctx, mem, sizeof(AetherPluginState));
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }
    auto* st = new (mem) AetherPluginState{};
    st->host = host;
    st->scratch = scratch;
    std::memset(scratch, 0xA7, kScratchBytes);
    g_state = st;

    StratumPluginComponentDesc comp{};
    comp.name = "AetherRelicCharge";
    comp.data_size = static_cast<uint32_t>(sizeof(AetherRelicChargeData));
    comp.data_align = static_cast<uint32_t>(alignof(AetherRelicChargeData));
    comp.schema_json =
        "{\"type\":\"object\",\"title\":\"Aether Relic Charge\",\"x-category\":\"Aether Gameplay\","
        "\"properties\":{"
        "\"charge\":{\"type\":\"number\",\"minimum\":0,\"maximum\":100,\"default\":25,\"description\":\"Current aether resonance charge\"},"
        "\"max_charge\":{\"type\":\"number\",\"minimum\":10,\"maximum\":500,\"default\":100,\"description\":\"Maximum charge capacity\"},"
        "\"relic_tier\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":5,\"default\":1,\"description\":\"Relic resonance tier multiplier\"},"
        "\"resonance_mode\":{\"type\":\"string\",\"enum\":[\"Dormant\",\"Charging\",\"Overcharged\"],\"default\":\"Charging\",\"description\":\"Current resonance state\"},"
        "\"active\":{\"type\":\"boolean\",\"default\":true,\"description\":\"Enable relic resonance charging\"},"
        "\"relic_id\":{\"type\":\"string\",\"readOnly\":true,\"default\":\"aether_relic_v1\",\"description\":\"Immutable relic signature\"}"
        "}}";

    if (host->register_component(ctx, &comp) != STRATUM_PLUGIN_OK ||
        host->register_bt_node(ctx, "AetherGuardScan", &aether_bt_guard_scan, g_state) != STRATUM_PLUGIN_OK ||
        host->register_material_node(ctx, "AetherRelicGlow", &aether_material_relic_glow, g_state) != STRATUM_PLUGIN_OK ||
        host->register_asset_importer(ctx, ".stquest", &aether_import_quest, g_state) != STRATUM_PLUGIN_OK ||
        host->register_cli_command(ctx, "aether-status", "Print Aether Citadel game plugin telemetry",
                                   &aether_cli_status, g_state) != STRATUM_PLUGIN_OK ||
        host->register_mcp_tool(ctx, "aether.game_state",
                                "Query live Aether Citadel: Relic Run plugin score and subsystem telemetry",
                                "{\"type\":\"object\",\"properties\":{\"echo\":{\"type\":\"string\"}}}",
                                &aether_mcp_game_state, g_state) != STRATUM_PLUGIN_OK ||
        host->register_editor_panel(ctx, "Aether Citadel Quest", &aether_editor_panel, g_state) != STRATUM_PLUGIN_OK) {
        cleanup_state(ctx);
        return STRATUM_PLUGIN_ERR_INTERNAL;
    }

    // Register plugin systems with explicit Rank 12 access metadata when host supports it
    // (preserves full v1 backward compatibility with legacy register_system fallback).
    const size_t sched_fn_end =
        offsetof(StratumPluginHost, register_scheduled_system) + sizeof(host->register_scheduled_system);
    if (host->struct_size >= sched_fn_end && host->register_scheduled_system) {
        const char* score_res[1] = {"AetherPluginScore"};
        StratumPluginSystemScheduleDesc fixed_sys{};
        fixed_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        fixed_sys.name = "aether_score_ticker";
        fixed_sys.phase = STRATUM_PLUGIN_SCHED_FIXED_PRE_PHYSICS;
        fixed_sys.fn = &aether_fixed_scoring_system;
        fixed_sys.user_data = g_state;
        fixed_sys.write_resources = score_res;
        fixed_sys.write_resource_count = 1u;
        fixed_sys.main_thread_only = 0u;

        const char* telem_res[1] = {"AetherPluginTelemetry"};
        StratumPluginSystemScheduleDesc var_sys{};
        var_sys.struct_size = static_cast<uint32_t>(sizeof(StratumPluginSystemScheduleDesc));
        var_sys.name = "aether_var_telemetry";
        var_sys.phase = STRATUM_PLUGIN_SCHED_VARIABLE_UPDATE;
        var_sys.fn = &aether_variable_system;
        var_sys.user_data = g_state;
        var_sys.write_resources = telem_res;
        var_sys.write_resource_count = 1u;
        var_sys.main_thread_only = 0u;

        if (host->register_scheduled_system(ctx, &fixed_sys) != STRATUM_PLUGIN_OK ||
            host->register_scheduled_system(ctx, &var_sys) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    } else {
        if (host->register_system(ctx, "aether_score_ticker", STRATUM_PLUGIN_PHASE_FIXED_UPDATE,
                                  &aether_fixed_scoring_system, g_state) != STRATUM_PLUGIN_OK ||
            host->register_system(ctx, "aether_var_telemetry", STRATUM_PLUGIN_PHASE_VARIABLE_UPDATE,
                                  &aether_variable_system, g_state) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    // Register typed declarative reflection properties (additive v1 extension)
    const size_t refl_fn_end =
        offsetof(StratumPluginHost, register_component_properties) + sizeof(host->register_component_properties);
    if (host->struct_size >= refl_fn_end && host->register_component_properties) {
        const uint32_t kRwFlags =
            STRATUM_PLUGIN_PROP_FLAG_SERIALIZABLE | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;
        const uint32_t kRepFlags = kRwFlags | STRATUM_PLUGIN_PROP_FLAG_REPLICATED;
        const uint32_t kRoFlags =
            STRATUM_PLUGIN_PROP_FLAG_READ_ONLY | STRATUM_PLUGIN_PROP_FLAG_INSPECTABLE;

        const StratumPluginPropertyDesc props[6] = {
            {
                "charge", "Charge", "Resonance", "Current aether resonance charge level",
                STRATUM_PLUGIN_PROP_FLOAT,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, charge)),
                static_cast<uint32_t>(sizeof(float)),
                kRepFlags, 1u, 0.0, 100.0, 1.0, nullptr, "25.0", nullptr
            },
            {
                "max_charge", "Max Charge", "Resonance", "Maximum relic charge capacity",
                STRATUM_PLUGIN_PROP_FLOAT,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, max_charge)),
                static_cast<uint32_t>(sizeof(float)),
                kRwFlags, 1u, 10.0, 500.0, 5.0, nullptr, "100.0", nullptr
            },
            {
                "relic_tier", "Relic Tier", "Gameplay", "Relic tier score multiplier",
                STRATUM_PLUGIN_PROP_INT32,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, relic_tier)),
                static_cast<uint32_t>(sizeof(int32_t)),
                kRepFlags, 1u, 1.0, 5.0, 1.0, nullptr, "1", nullptr
            },
            {
                "resonance_mode", "Resonance Mode", "Resonance", "Current relic resonance state",
                STRATUM_PLUGIN_PROP_ENUM,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, resonance_mode)),
                static_cast<uint32_t>(sizeof(uint32_t)),
                kRepFlags, 0u, 0.0, 0.0, 1.0,
                "[{\"name\":\"Dormant\",\"value\":0},{\"name\":\"Charging\",\"value\":1},{\"name\":\"Overcharged\",\"value\":2}]",
                "\"Charging\"", nullptr
            },
            {
                "active", "Active", "Gameplay", "Whether relic resonance charging is enabled",
                STRATUM_PLUGIN_PROP_BOOL,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, active)),
                static_cast<uint32_t>(sizeof(uint8_t)),
                kRwFlags, 0u, 0.0, 0.0, 1.0, nullptr, "true", nullptr
            },
            {
                "relic_id", "Relic ID", "Identity", "Immutable relic signature identifier",
                STRATUM_PLUGIN_PROP_STRING,
                static_cast<uint32_t>(offsetof(AetherRelicChargeData, relic_id)),
                static_cast<uint32_t>(sizeof(AetherRelicChargeData::relic_id)),
                kRoFlags, 0u, 0.0, 0.0, 1.0, nullptr, "\"aether_relic_v1\"", nullptr
            }
        };

        StratumPluginComponentReflectionDesc rdesc{};
        rdesc.struct_size = static_cast<uint32_t>(sizeof(StratumPluginComponentReflectionDesc));
        rdesc.component_name = "AetherRelicCharge";
        rdesc.display_name = "Aether Relic Charge";
        rdesc.category = "Aether Gameplay";
        rdesc.version = 1u;
        rdesc.properties = props;
        rdesc.property_count = 6u;
        if (host->register_component_properties(ctx, &rdesc) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    // Register deterministic simulation state reset/hash/save/restore hooks
    const size_t state_fn_end =
        offsetof(StratumPluginHost, register_state_hooks) + sizeof(host->register_state_hooks);
    if (host->struct_size >= state_fn_end && host->register_state_hooks) {
        StratumPluginStateHooksDesc sh{};
        sh.struct_size = static_cast<uint32_t>(sizeof(StratumPluginStateHooksDesc));
        sh.reset_state = &aether_reset_state;
        sh.compute_state_hash = &aether_compute_state_hash;
        sh.serialize_state = &aether_serialize_state;
        sh.deserialize_state = &aether_deserialize_state;
        sh.user_data = g_state;
        if (host->register_state_hooks(ctx, &sh) != STRATUM_PLUGIN_OK) {
            cleanup_state(ctx);
            return STRATUM_PLUGIN_ERR_INTERNAL;
        }
    }

    if (host->log) {
        host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "AetherGamePlugin",
                  "Loaded AetherGamePlugin v1.0.0 (all 8 extension points active)");
    }
    return STRATUM_PLUGIN_OK;
}

void aether_on_unload(StratumPluginContext* ctx) {
    if (g_state && g_state->host && g_state->host->log) {
        g_state->host->log(ctx, STRATUM_PLUGIN_LOG_INFO, "AetherGamePlugin", "Unloading AetherGamePlugin v1.0.0");
    }
    cleanup_state(ctx);
}

const StratumPluginDesc kAetherDescriptor{
    STRATUM_PLUGIN_API_VERSION,
    "AetherGamePlugin",
    "1.0.0",
    &aether_on_load,
    &aether_on_unload
};

} // namespace

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void);

extern "C" STRATUM_PLUGIN_EXPORT const StratumPluginDesc* stratum_plugin_get_descriptor(void) {
    return &kAetherDescriptor;
}
